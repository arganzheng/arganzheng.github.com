---
layout: slides
title: "大模型推理系统揭秘：从 vLLM 看 LLM Serving 核心技术"
subtitle: "系列精华 · 十八篇正文逐篇看图，第十九篇总结与自测"
permalink: /slides/deep-dive-into-vllm.html
series: deep-dive-into-vllm
date: 2026-07-12 23:30:00 +0800
author: arganzheng
description: "大模型推理系统揭秘系列分享：从 Serving 难点与指标，到调度、KV、GPU、多卡、PD、KV 分层、模型与请求适配、硬件抽象、未来架构、源码里的请求路径和 SGLang 对照。"
theme: white
transition: slide
---

## 大模型推理系统揭秘

### 从一个生成请求，到一套推理系统

**十八篇正文 · 一条请求路径 · 一切围绕动态请求、KV 状态与 GPU 资源**

![一次请求从入口、调度、KV 到 GPU 执行的路径](/img/in-post/why-llm-serving-is-hard-request-flow.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
系列总纲：[/deep-dive-into-vllm.html](/deep-dive-into-vllm.html)。全系列以[《系列总结与通关自测》](/deep-dive-into-vllm-series-recap-and-self-test.html)收尾。主线：Serving 难点 → 指标 → 系统全景 → 文本变成 token → 调度、内存、执行（含投机解码）→ token 变回响应 → 多卡、PD 和 KV 分层 → 输入与输出的变化 → 线上调优 → 模型、硬件适配 → SGLang 对照与未来；源码落在讲到它的那一篇里（03 的四个域与调用链、07 的翻译层）。
</aside>

---

## 这个系列回答一个问题

> 一个持续生成的请求，如何在 SLO、KV 显存与 GPU 算力之间被系统持续协调？

- KV Cache 是随生成增长的状态；调度的单位是 token。
- 01–18：定义问题、建立指标、逐层拆系统并落到源码，再用第二个引擎检验分析框架。
- 目标不是最大 batch，而是在 SLO 约束下选择合适的执行规模。

<aside class="notes" markdown="1">
系列总纲：[/deep-dive-into-vllm.html](/deep-dive-into-vllm.html)。《系列总结与通关自测》：[/deep-dive-into-vllm-series-recap-and-self-test.html](/deep-dive-into-vllm-series-recap-and-self-test.html)。
</aside>

<!-- v -->

### 版本：全系列用 v0.35.0

| 相比 v0.27.1 的变化 | 涉及 |
|---|---|
| 旧的 `gpu_model_runner.py` 删除，执行代码都在 `vllm/v1/worker/gpu/` | 07 · 13 |
| 占着 KV block 的等待请求单独排队、优先调度 | 05 · 10 |
| 前缀哈希默认有固定的起始值，多实例算出同样的键 | 06 · 11 |
| ≥160 GB 显存的卡在线服务默认 `max_num_batched_tokens` 16384；H100 仍是 8192 | 05 · 16 |
| KV 池按预热后实测剩余的显存来定，`gpu_memory_utilization` 默认 1.0（NVIDIA 卡） | 06 · 16 |

<aside class="notes" markdown="1">
全系列用 vLLM v0.35.0（2026-12-08）；表里列的是相比 v0.27.1（2026-08-11）最需要注意的变化。分层架构（API Server → AsyncLLM → EngineCore → Executor → Worker）与进程间通信不变，变化集中在执行侧。完整说明见总纲「版本与硬件基线」：[/deep-dive-into-vllm.html#版本与硬件基线](/deep-dive-into-vllm.html#版本与硬件基线)。
</aside>

---

## 全景：一个问题被不断放大

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    subgraph S1["从一个实例到多个实例"]
        direction LR
        A["<b>一、问题与全景</b><br/>01 难在哪<br/>02 怎样衡量<br/>03 vLLM 整体架构"] --> B["<b>二、一个实例之内</b><br/>04 从 messages 到 token<br/>05 Scheduler<br/>06 KV Cache<br/>07 GPU 执行（上、下）<br/>08 从 token 到响应"] --> C["<b>三、往外扩</b><br/>09 Multi-GPU<br/>10 PD 分离<br/>11 KV 分层与共享"]
    end
    subgraph S2["变化、调优、对照与展望"]
        direction LR
        D["<b>四、四种变化</b><br/>12 LoRA 与多模态<br/>13 采样与结构化输出<br/>14 模型形态的扩展<br/>15 硬件形态的扩展"] --> E["<b>五、用到线上</b><br/>16 线上调优"] --> F["<b>六、对照另一个引擎</b><br/>17 vLLM 与 SGLang"] --> G["<b>七、下一站</b><br/>18 从推理引擎到<br/>AI Serving OS"]
    end
    S1 --> S2
```

<!-- v -->

### 5 个请求走完一步

![5 个请求、7 个 token 从调度到返回，走完一步](/img/in-post/deep-dive-into-vllm-one-step.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
原文：[/deep-dive-into-vllm.html#核心三篇怎样配合5-个请求走完一步](/deep-dive-into-vllm.html#核心三篇怎样配合5-个请求走完一步)。R0 刚进来，prompt 3 个 token；R1–R4 在生成，各 1 个。block 4 格（vLLM v0.35.0 默认 64）。R1 占 block 3 和 block 1，不相邻；它的新 token 在位置 6，是第 2 个 block 的第 3 格，写到 1 × 4 + 2 = 6。R0 的前两个 token 只留下 KV，不采样。
</aside>

<!-- v -->

### 一个实例里住着什么

![一个 vLLM 实例里的对象：按所在进程和显存摆放，颜色表示活多久](/img/in-post/deep-dive-into-vllm-instance-objects.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文：[/deep-dive-into-vllm.html#一个实例里住着什么](/deep-dive-into-vllm.html#一个实例里住着什么)。KV 池活到实例关闭，block 借给请求；调度结果只活一步；调度器和 Worker 靠整数 block id 对上。
</aside>

<!-- v -->

### 单机段与变化段的分界：改不改输出

| 机制 | 输出分布 | 归属 |
|---|---|---|
| 投机解码 | 不变（拒绝采样保证无损） | 07 执行效率 |
| 采样参数、结构化输出 | 改变「输出什么」 | 13 输出形态的扩展 |
| multi-LoRA、多模态 | 每个请求带进来的东西不同 | 12 请求形态的扩展 |

**变化段按粒度排：请求级（输入、输出，同一 batch 逐请求不同）→ 部署级（模型、硬件，实例启动时定下）。**

<aside class="notes" markdown="1">
01 [/why-llm-serving-is-hard.html](/why-llm-serving-is-hard.html)；02 [/how-to-measure-llm-serving.html](/how-to-measure-llm-serving.html)；03 [/vllm-architecture-overview.html](/vllm-architecture-overview.html)；04 [/messages-to-tokens-chat-template.html](/messages-to-tokens-chat-template.html)；05 [/scheduler-batch-and-fairness.html](/scheduler-batch-and-fairness.html)；06 [/kv-cache-memory-core.html](/kv-cache-memory-core.html)；07 上 [/gpu-execution-kernels-and-graphs.html](/gpu-execution-kernels-and-graphs.html)、下 [/gpu-execution-speculative-decoding.html](/gpu-execution-speculative-decoding.html)；08 [/tokens-to-response-output-parsing.html](/tokens-to-response-output-parsing.html)；09 [/multi-gpu-scaling-strategies.html](/multi-gpu-scaling-strategies.html)；10 [/prefill-decode-disaggregation.html](/prefill-decode-disaggregation.html)；11 [/tiered-and-shared-kv-cache.html](/tiered-and-shared-kv-cache.html)；12 [/request-shapes-multi-lora-and-multimodal.html](/request-shapes-multi-lora-and-multimodal.html)；13 [/output-shapes-sampling-and-structured-output.html](/output-shapes-sampling-and-structured-output.html)；14 [/model-shapes-registration-kv-specs-and-kernels.html](/model-shapes-registration-kv-specs-and-kernels.html)；15 [/hardware-shapes-platform-and-plugins.html](/hardware-shapes-platform-and-plugins.html)；16 [/tuning-from-symptoms-to-parameters.html](/tuning-from-symptoms-to-parameters.html)；17 [/vllm-vs-sglang.html](/vllm-vs-sglang.html)；18 [/from-inference-engine-to-ai-serving-os.html](/from-inference-engine-to-ai-serving-os.html)。系列总结：[/deep-dive-into-vllm-series-recap-and-self-test.html](/deep-dive-into-vllm-series-recap-and-self-test.html)。
</aside>

---

## 01 · 为什么 LLM Serving 比传统推理难

**一个请求要走几百步，走到哪一步停事先不知道；每走一步，KV 就多一格**

![一个小请求逐步执行：送进模型的 token、显存里的 KV、选出的 token](/img/in-post/why-llm-serving-is-hard-request-steps.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/why-llm-serving-is-hard.html](/why-llm-serving-is-hard.html)。第 1 步 Prefill 读完 3 个 token 的 prompt，选出「很」；之后每步只送进上一步选出的 1 个 token。第 4 步选出「结束」才知道做完了。贯穿全系列的请求：Llama-3-70B、8×H100，2050 token prompt + 300 token 输出，要做 1 次 Prefill 加 299 次 Decode。
</aside>

<!-- v -->

### KV 占的显存只增不减，直到请求结束

![显存占用随时间的变化：传统推理与一个 LLM 请求](/img/in-post/why-llm-serving-is-hard-kv-growth.svg){: style="max-height: 390px"}

**每个 token 320 KiB；这个请求结束时约 734 MiB。显存同时放得下约 550 个**

<aside class="notes" markdown="1">
原文：[/why-llm-serving-is-hard.html#三占用的显存越来越多](/why-llm-serving-is-hard.html#三占用的显存越来越多)。2 × 80 层 × 8 头 × 128 维 × 2 字节 = 320 KiB。550 个 = 每张卡 50 GiB 的 KV 池 ÷ 每个请求每张卡 92 MiB。
</aside>

<!-- v -->

### 读 prompt 卡在计算，逐个生成卡在读显存

![三种步骤的计算时间与读显存时间](/img/in-post/why-llm-serving-is-hard-compute-vs-read.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/why-llm-serving-is-hard.html#四读-prompt-和生成瓶颈正好相反](/why-llm-serving-is-hard.html#四读-prompt-和生成瓶颈正好相反)。计算按 2 × 参数量 × token 数 ÷ 989 TFLOPS，读取按权重加 KV ÷ 3.35 TB/s，都是理想下限。64 个请求共用一次权重读取，所以一步只从 5.3 ms 涨到 7.1 ms。两种步骤放在同一步时，一个 2050 token 的 prompt 会让正在生成的请求等约 38 ms。
</aside>

<!-- v -->

### 必须一起算，又不能无限加

![一步里的请求数对吞吐和每步时间的影响](/img/in-post/why-llm-serving-is-hard-batch-tradeoff.svg){: style="max-height: 400px"}

**权重可以分摊，KV 不能分摊：先定延迟目标，再看能放多少个请求**

<aside class="notes" markdown="1">
原文：[/why-llm-serving-is-hard.html#五必须一起算又不能无限加](/why-llm-serving-is-hard.html#五必须一起算又不能无限加)。每步时间 ≈（17.6 GB + 请求数 × 96 MB）÷ 3.35 TB/s。从 1 到 64，产出约 48 倍；从 64 到 512，请求数 8 倍，产出和每步时间都是 2.8 倍。假设每步不超过 10 ms，最多约 160 个；这里只算生成，没算新请求读 prompt。
</aside>

<!-- v -->

### 难点对应到后面各篇

| 难点 | 要解决的问题 | 篇 |
|---|---|---|
| 步数事先不知道 | 每一步给谁算、算几个 token | 《Scheduler》 |
| KV 越积越多 | 怎样存、怎样共用、放不下时去哪 | 《KV Cache》·《KV 分层与共享》 |
| 生成时 GPU 在等数据 | 怎样少读、少等，或一次多产出几个 token | 《GPU 执行（上）》《GPU 执行（下）》 |
| 两种步骤抢同一批卡 | 混在一起怎样切，分开了怎样交接 | 《Scheduler》·《PD 分离》 |
| 一张卡放不下权重 | 模型怎样切到多张卡 | 《Multi-GPU》 |

<aside class="notes" markdown="1">
原文：[/why-llm-serving-is-hard.html#六由此引出的问题](/why-llm-serving-is-hard.html#六由此引出的问题)。请求怎样变成 token、token 怎样变回响应，见《从 messages 到 token》和《从 token 到响应》；换模型、换硬件、换引擎见后面几段。
</aside>

---

## 02 · 如何衡量：先看一个请求等了多久

**第一个字看 TTFT，后面的字看 ITL；TPOT 是平均值，会盖住卡顿**

![一个请求的时间线：TTFT、ITL、TPOT 与 E2E](/img/in-post/how-to-measure-llm-serving-request-timeline.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文：[/how-to-measure-llm-serving.html#二一个请求等了多久](/how-to-measure-llm-serving.html#二一个请求等了多久)。TTFT 300 ms 里，排队 189 ms，读 prompt 只有 98 ms。299 个间隔里有 4 次 98 ms 的卡顿，TPOT 只从 10.7 ms 变成 11.9 ms。E2E 3849 ms。
</aside>

<!-- v -->

### 很多请求放在一起，看最慢的那几个

![均值相同的两个系统，尾部差很多](/img/in-post/how-to-measure-llm-serving-mean-vs-p99.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[/how-to-measure-llm-serving.html#三很多请求放在一起看最慢的那几个](/how-to-measure-llm-serving.html#三很多请求放在一起看最慢的那几个)。两个系统的均值都是 300 ms；系统 B 的中位数更好，P99 却是系统 A 的 5 倍。TTFT 的样本是请求，ITL 的样本是间隔，两个 P99 说的不是同一种「1%」。延迟目标（SLO）要写明指标、分位数和上限。
</aside>

<!-- v -->

### Goodput：只数按时做完的

![六个请求对两条延迟目标：Requests/s 与 Goodput](/img/in-post/how-to-measure-llm-serving-goodput.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[/how-to-measure-llm-serving.html#2-goodput只数按时做完的](/how-to-measure-llm-serving.html#2-goodput只数按时做完的)。两项都达标才计入，不能分开算达标率再相乘。吞吐上涨时 Goodput 可能下降：一步的请求从 128 加到 256，吞吐多 42%，TPOT 从 13.5 ms 变成 19.1 ms（新请求都命中前缀），目标是 15 ms 时全部越线。
</aside>

<!-- v -->

### GPU 利用率 100%，不等于算力用满

![生成与读 prompt 时的 GPU 利用率、带宽利用率与 MFU](/img/in-post/how-to-measure-llm-serving-utilization.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[/how-to-measure-llm-serving.html#1-三个利用率说的是三件事](/how-to-measure-llm-serving.html#1-三个利用率说的是三件事)。利用率只说明有 kernel 在跑。生成时带宽用了约三分之二，MFU 约一成；读 prompt 时 MFU 约四成。压测要固定四个条件：输入输出长度、到达方式、缓存冷热、请求数，并且测一组请求速率。
</aside>

---

## 03 · vLLM 设计理念与整体架构

**控制面在 CPU 上做决定，只处理元数据；数据面在 GPU 上做计算，只处理张量**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 220}}}%%
flowchart TB
    subgraph CP["控制面 · CPU · 只处理元数据"]
        direction LR
        API["<b>API Server + AsyncLLM</b><br/>文本 ↔ token id"]
        EngineCore["<b>EngineCore</b><br/>主循环"]
        Scheduler["<b>Scheduler</b><br/>每步给谁几个 token"]
        KV["<b>KVCacheManager + BlockPool</b><br/>每个请求占哪些 block"]
        API --> EngineCore --> Scheduler --> KV
    end
    subgraph DP["数据面 · GPU · 只处理张量"]
        direction LR
        Worker["<b>Worker × 8</b><br/>ModelRunner：准备输入、forward、采样"]
        Mem["<b>GPU 显存</b><br/>权重分片 · KV Cache · 激活"]
        Worker --> Mem
    end
    CP <==>|"↓ SchedulerOutput：request id、token 数、新 block id<br/>↑ ModelRunnerOutput：采样出的 token id"| DP
    classDef cp fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef dp fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    class API,EngineCore,Scheduler,KV cp
    class Worker,Mem dp
```

<aside class="notes" markdown="1">
原文：[/vllm-architecture-overview.html#2-控制面与数据面过界的是-id数量和参数](/vllm-architecture-overview.html#2-控制面与数据面过界的是-id数量和参数)。向下的 `SchedulerOutput`：第一次被调度的请求带全部 prompt token id、采样参数和 block id，已经在跑的只带新增的部分；向上的 `ModelRunnerOutput` 主要是选出的 token id。权重、KV 和中间结果都不经过 EngineCore。KVCacheManager 管的 block 只是编号、引用计数和哈希，真正的 K、V 在显存里。
</aside>

<!-- v -->

### 五条设计理念：不浪费显存和 GPU 时间，跟得上变化

| 设计理念 | 针对什么问题 | 落到架构上 |
|---|---|---|
| 像操作系统管内存那样管显存 | 按最大长度预留，大半空着 | KV 切成 block，用多少分多少，共用前缀 |
| 不让 GPU 等 CPU | CPU 的活占掉 GPU 的时间 | Frontend 单独的进程、Async Scheduling、只传增量 |
| 调度任务统一抽象成 token 数 | 每种优化各写一套调度，很难叠加 | 一个 Scheduler，输出 `{request_id: num_tokens}` |
| 控制面与数据面分离 | 决定要灵活，计算要快 | 之间只传 id 和数量 |
| 核心稳定，变化留在接口后面 | 模型、硬件、部署方式一直在变 | Executor、Platform、Plugin 等接口 |

<aside class="notes" markdown="1">
原文：[/vllm-architecture-overview.html#三设计目标与五条理念](/vllm-architecture-overview.html#三设计目标与五条理念)。前三条都要靠第四条：block 对控制面只是一个编号，两边分开才能同时干活，调度只算数量。v0.6.0 优化之前，Llama-3-8B 在单张 H100 上只有 38% 的时间在 GPU 计算。
</aside>

<!-- v -->

### 一个请求的十一步，中间一圈转 300 次

![一个请求从进门到出门](/img/in-post/vllm-request-lifecycle-whole-path.svg){: style="max-height: 600px"}

<aside class="notes" markdown="1">
原文：[/vllm-architecture-overview.html#2-处理一个请求进门循环出门](/vllm-architecture-overview.html#2-处理一个请求进门循环出门)。第 1 圈算 2050 个 token，拿到 33 个 KV block；后面每圈只算 1 个。EngineCore 把 token id 发出去就接着调度，不等文字处理。结束时归还 37 个 block，写满的 block 仍可被后来的请求命中。
</aside>

<!-- v -->

### 三类进程，互相只发消息

![三类进程和它们之间的消息](/img/in-post/vllm-architecture-overview-processes.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文：[/vllm-architecture-overview.html#1-三类进程](/vllm-architecture-overview.html#1-三类进程)。拆开的原因：文字处理占 CPU、忽快忽慢，和调度放在同一个 Python 进程里会互相等；每张 GPU 又要有自己的 CUDA 环境。调度结果写一次，每个 Worker 都读，因为 8 张卡要一起算同一批；回来只收一份，因为 8 个 Worker 选出的 token 相同。
</aside>

<!-- v -->

### 谁能看见：两道边界各削掉什么

| 边界 | 过界前有什么 | 过界后只剩什么 |
|---|---|---|
| API Server → 引擎 | 原始 messages、工具定义、文本 | 一串 token id 加采样参数 |
| 调度器 → Worker | block 对象、引用计数、block hash、队列顺序 | 整数 block id 与「这一步算几个 token」 |

**可见性边界就是进程边界：执行侧不知道前缀是否命中。**

<aside class="notes" markdown="1">
原文：[/vllm-architecture-overview.html#3-同一个请求在每一处都是不同的对象](/vllm-architecture-overview.html#3-同一个请求在每一处都是不同的对象)。文本只在 API Server 里出现。引用计数和哈希不出 EngineCore，所以 Worker 不知道前缀有没有命中，只看到「已经算过」的数一开始就大于 0。SGLang 的调度和执行在同一个进程里，这一点和 vLLM 不同，见《vLLM 与 SGLang》。
</aside>

<!-- v -->

### request_id 怎样变成显存里的一格

![R1 的 request_id 怎样变成 KV 张量里的第 6 格：EngineCore 里的 block 元数据、Worker 的 slot 表、这一步的批次](/img/in-post/gpu-execution-kernels-and-graphs-request-to-slot.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#代入一个例子从-request_id-到显存里的一格](/gpu-execution-kernels-and-graphs.html#代入一个例子从-request_id-到显存里的一格)。R1 占 block 3 和 block 1，已经算过 6 个 token。位置 6 落在它的第 2 个 block（block 1），偏移 2：1 × 4 + 2 = 6。Worker 的 slot 在请求第一次被调度时领取，结束或被抢占时归还；这一步的批次每步现拼，用完就丢。
</aside>

<!-- v -->

### Async Scheduling：GPU 算这一步，CPU 排下一步

![同步与异步调度的对照](/img/in-post/vllm-request-lifecycle-async-scheduling.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#三异步调度gpu-算这一步时cpu-排好下一步](/gpu-execution-kernels-and-graphs.html#三异步调度gpu-算这一步时cpu-排好下一步)。时间是示意。上一步选出的 token 留在 GPU 的槽位里，下一步直接取，调度器只记一个占位。前提是 CPU 比 GPU 快：vLLM v0.6.0 优化之前，Llama-3-8B 在一张 H100 上，HTTP 占 33%、调度占 29%、GPU 计算只占 38%。
</aside>

<!-- v -->

### 一次前向：Prefill 只写 KV，Decode 写 1 个、读全部

![Prefill 与 Decode 的数据流对照](/img/in-post/vllm-request-lifecycle-prefill-decode-dataflow.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#4-一次-forward-里prefill-和-decode-各怎样走](/gpu-execution-kernels-and-graphs.html#4-一次-forward-里prefill-和-decode-各怎样走)。Prefill 有 N 行 Q，K、V 是自己刚算出的；Decode 只有 1 行 q，要读出全部 L 个位置的 K、V（绿色箭头）。两边都只用最后一个位置采样。两种请求可以拼在同一步里。
</aside>

<!-- v -->

### 部署：进程怎样落到机器上

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：两机，张量并行 8 × 流水线 2：机器 1 只有 Worker
flowchart LR
    subgraph N0["机器 0 · --node-rank 0"]
        API["<b>API Server 进程</b>"]
        ECP["<b>EngineCore 进程</b><br/>Scheduler · MultiprocExecutor"]
        S0["<b>Worker 0–7</b><br/>流水线第 1 段"]
    end
    subgraph N1["机器 1 · --node-rank 1 --headless"]
        HL["<b>启动进程</b><br/>只拉起本机 Worker"]
        S1["<b>Worker 8–15</b><br/>流水线第 2 段"]
    end
    API <--> ECP
    ECP -->|"本机共享内存"| S0
    ECP -->|"跨机 ZMQ"| S1
    HL --> S1
    S0 ==>|"中间结果"| S1
    S1 -.->|"Worker 8 交回"| ECP
    classDef cp fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef dp fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    class API,ECP,HL cp
    class S0,S1 dp
```

**EngineCore 的个数 = 数据并行份数；每个带 TP × PP 个 Worker。**

<aside class="notes" markdown="1">
原文：[/vllm-architecture-overview.html#八部署视图进程怎样落到-gpu-上](/vllm-architecture-overview.html#八部署视图进程怎样落到-gpu-上)。文中按单卡、单机多卡、两机、数据并行、多 API Server 各画了一张图。单卡没有 Worker 进程，Worker 就在 EngineCore 里。Worker 8 是最后一段的第一个（16 − 8 = 8），由它交回结果。Executor 是 EngineCore 里的一个对象，换成 Ray 只换拉起 Worker 的方式。
</aside>

<!-- v -->

### 编译和打包：一个 wheel 里有什么

| 源码 | 怎样处理 | wheel 里的产物 |
|---|---|---|
| `vllm/` 下的 `.py` | 原样打包 | `vllm/` 下的 `.py` |
| `csrc/`：layernorm、量化、cache | CMake · nvcc | `_C_stable_libtorch` |
| `csrc/moe/`：topk、专家的合并与拆分 | CMake · nvcc | `_moe_C_stable_libtorch` |
| `csrc/cumem_allocator.cpp`：sleep mode 的显存分配器 | CMake | `cumem_allocator` |
| `vllm-project/flash-attention`，固定 commit | CMake · nvcc | `vllm_flash_attn/` |

**Python 源码原样打包，`csrc/` 与 FlashAttention 编译成扩展模块。**

<aside class="notes" markdown="1">
原文：[/vllm-architecture-overview.html#4-编译和打包一个-wheel-里有什么](/vllm-architecture-overview.html#4-编译和打包一个-wheel-里有什么)。三类进程装的是同一个 wheel，`_C_stable_libtorch` 在 API Server 和 EngineCore 里也会加载，真正在 GPU 上调用 kernel 的只有 Worker。Python 怎样调到这些 kernel，见 07。
</aside>

<!-- v -->

### 去哪里读源码

| 进程 | 目录 | 管什么 |
|---|---|---|
| API Server | `vllm/entrypoints/`<br/>`vllm/renderers/` | HTTP 接口、`vllm serve`<br/>套对话模板、分词 |
| API Server | `vllm/v1/engine/` | `async_llm.py`、`input_processor.py`、`output_processor.py` |
| EngineCore | `vllm/v1/engine/core.py`<br/>`vllm/v1/core/`、`vllm/v1/executor/` | 主循环<br/>Scheduler 和 KV block 管理、拉起 Worker |
| Worker | `vllm/v1/worker/gpu/model_runner.py`<br/>`vllm/model_executor/`、`vllm/models/` | 执行一步<br/>模型定义、并行线性层 |
| Worker | `vllm/v1/attention/`<br/>`csrc/` | FlashAttention、Triton 等后端<br/>CUDA / C++ kernel |

**从 `vllm/v1/engine/core.py` 的主循环读起。**

<aside class="notes" markdown="1">
原文：[/vllm-architecture-overview.html#七开发视图设计怎样落到代码仓](/vllm-architecture-overview.html#七开发视图设计怎样落到代码仓)。`vllm/v1/engine/` 分在两个进程里：`core.py` 在 EngineCore，其余多在 API Server。执行一步的代码在 `vllm/v1/worker/gpu/model_runner.py`。依赖方向从上到下，`v1/core/` 运行时不导入 Worker 和模型的代码；`vllm/models/` 放按硬件分目录的模型。
</aside>

---

## 04 · 从 messages 到 token：chat template

**引擎只认 token id；模板按模型训练时的格式拼文本**

- 消息、工具 → chat template → 文本 → token id
- 全在 API Server 进程里，不花 GPU
- 配错多半不报错：HTTP 200，内容不对

<aside class="notes" markdown="1">
原文：[/messages-to-tokens-chat-template.html](/messages-to-tokens-chat-template.html)。例子是 Qwen2.5-7B-Instruct 带一个 `get_weather` 工具，进引擎时是 232 个 token；08 接着同一个例子讲模型回的 20 个 token。chat template 是模型作者随权重发布的 Jinja 模板，vLLM 只负责找到它、套上它。
</aside>

<!-- v -->

### 5 条消息加 1 个工具，拼成 232 个 token

![请求里的内容、拼出的文本与 token 数的对应](/img/in-post/messages-to-tokens-chat-template-segments.svg){: style="max-height: 560px"}

<aside class="notes" markdown="1">
原文：[/messages-to-tokens-chat-template.html#二对话被拼成什么样](/messages-to-tokens-chat-template.html#二对话被拼成什么样)。工具段排在最前面；不带工具只有 100 个 token，工具占 132 个。工具结果放进 user 轮。最后 3 个 token 是模板补的「轮到助手说」。`<|im_start|>`、`<|im_end|>` 各是一个特殊 token。
</aside>

<!-- v -->

### 渲染流水线的七步

| 步 | 做什么 | 例子 |
|---:|---|---|
| 1 | 校验 | 带了工具而服务端没开解析，返回 400 |
| 2 | 解析消息 | 工具参数：JSON 字符串 → dict |
| 3 | 套模板 | 消息 + 工具 → 一段文本 |
| 4 | 分词 | 文本 → 232 个 token id |
| 5 | 展开图片 | 1024×1024 的图：像素张量 + 1369 个占位 |
| 6 | 写约束 | 按 `tool_choice` 写结构化输出约束 |
| 7 | 组装 | 合并停止 token |

**引擎收到 token id；有图片时再加像素张量，ViT 在 Worker 的 GPU 上跑**

<aside class="notes" markdown="1">
原文：[/messages-to-tokens-chat-template.html#三从请求到-token-要走几步](/messages-to-tokens-chat-template.html#三从请求到-token-要走几步)。原文是流程图，每步带函数名，这里改成表。找模板的顺序：`--chat-template` → vLLM 强制替换的少数模板 → processor 模板（不带 `tools` 时）→ tokenizer 模板 → vLLM 兜底文件。两种 content format 下图片占位不同：`openai` 由模板按内容顺序写，`string` 由 vLLM 写、默认放在文字前面。
</aside>

<!-- v -->

### 历史拼得和上次一样，才能接着用 KV

![同一段对话的三次请求各能复用多少 KV](/img/in-post/messages-to-tokens-chat-template-kv-reuse.svg){: style="max-height: 440px"}

**两个工具换个顺序，就只剩第 1 个 block 能用**

<aside class="notes" markdown="1">
原文：[/messages-to-tokens-chat-template.html#六拼出来的-token-能不能复用-kv](/messages-to-tokens-chat-template.html#六拼出来的-token-能不能复用-kv)。v0.35.0 默认每个 block 64 个 token，只有写满的 block 能复用。模型上一轮生成的 token 也能复用，前提是模板重新拼出来时一个 token 都不差。Qwen3 的模板会去掉最后一个用户问题之前的思考内容，那里往后都不能用；Agent 连续调用工具时中间没有新问题，思考都留着，KV 能一直接着用。
</aside>

<!-- v -->

### 模板和模型不配：多数返回 200

| 现象 | 原因 |
|---|---|
| 工具从来不被调用 | 模板里没有写入工具的部分 |
| 调用文本出现在 `content` 里 | 模板教的格式和 tool parser 认的不同 |
| 答非所问，停不下来 | 用了别的模型的标记，或停止 token 不在停止集合里 |
| 模型替用户说话 | 末尾缺少「轮到助手说」的标记 |
| 关了思考仍然思考 | 模板没有这个开关，参数被忽略 |

**用 `POST /tokenize` 看拼出来的 token**

<aside class="notes" markdown="1">
原文：[/messages-to-tokens-chat-template.html#七模板和模型不配时会怎样](/messages-to-tokens-chat-template.html#七模板和模型不配时会怎样)。例子：Llama 3 的 `<|eot_id|>` 在 Qwen2.5 词表里是 7 个普通 token。会直接报错的只有两类：服务端没开工具解析返回 400；parser 必需的 token 不在词表里，启动失败。检查三样：工具在不在、标记有没有被切碎、末尾对不对。支持工具的模板样例在 `examples/tool_chat_template_*.jinja`。
</aside>

---

## 05 · Scheduler：每一步按 token 推进请求

**每一步结合 Token Budget、请求状态与 KV 空间，决定运行哪些请求、每个请求推进多少 token。**

```mermaid
%% 图：Scheduler 的全貌：Token Budget、KV Cache、Mixed Batch
flowchart TB
    S["<b>Scheduler</b>"] --> TB["<b>Token Budget</b>"]
    TB --> E["<b>Request E</b><br/>256 · Prefill"] & F["<b>Request F</b><br/>1 · Decode"] & G["<b>Request G</b><br/>5 · Spec Decode"]
    E & F & G --> M["<b>Mixed Batch</b>"]
    classDef card fill:#ffffff,stroke:#a9b6c4,color:#243447
    classDef compute fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef memory fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    classDef request fill:#e9f4ee,stroke:#70a582,color:#1f4a37
    classDef waiting fill:#fff5e6,stroke:#d79a45,color:#5a3a0e,stroke-dasharray:5 4
    class S card
    class TB compute
    class E,F,G request
    class M memory
```

<aside class="notes" markdown="1">
原文：[/scheduler-batch-and-fairness.html](/scheduler-batch-and-fairness.html)。Continuous Batching、Chunked Prefill 与 Mixed Batch 都是同一资源调度模型的结果；KV 不够时，waiting 的请求停止接纳，running 的请求才触发抢占和重算。没有 prefill / decode 两个阶段：每一步让 `num_computed_tokens` 追上 `num_tokens_with_spec`（到现在为止已有的 token：prompt + 已生成 + 投机 token，每采样一个加 1，不是最终长度）。两者是精确等式：普通 decode 时 `num_tokens_with_spec = num_computed_tokens + 1`（上一步采出的 token 正是这一步的输入），带 k 个 draft 时是 `+ 1 + k`；默认开启的异步调度下用 `num_output_placeholders` 记已调度、结果未回的 token，`num_tokens_with_spec + num_output_placeholders = num_computed_tokens + 1`。调度循环跑在 EngineCoreProc 的主线程里，另有输入、输出两个线程收发 ZMQ 消息，见[第七章第 4 节](/scheduler-batch-and-fairness.html#4-调度循环跑在哪里enginecoreproc-的三个线程与-step)。
</aside>

<!-- v -->

### 五个请求走 7 步

![五个请求走 7 步：每一步算了谁的 token、7 个 block 归谁](/img/in-post/scheduler-batch-and-fairness-five-steps.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文：[/scheduler-batch-and-fairness.html#3-五个请求的例子](/scheduler-batch-and-fairness.html#3-五个请求的例子)。预算每步 7 个 token，池里 7 个 block、每个 4 格，每个请求生成 4 个 token。step 3 就是总纲那张「5 个请求、7 个 token」。step 4 R2 缺 block，抢占队尾的 R0；step 5 R0 重新接纳，重算 4 个 token；step 7 全部结束。
</aside>

<!-- v -->

### step 3：7 个 token 怎样分完

![step 3：预算从 7 减到 0，空闲 block 同时减少](/img/in-post/scheduler-batch-and-fairness-step3-ledger.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文：[/scheduler-batch-and-fairness.html#5-代入例子step-3-的-7-个-token-怎样分完](/scheduler-batch-and-fairness.html#5-代入例子step-3-的-7-个-token-怎样分完)。先 running 后 waiting，每行 `num_new_tokens` = `num_tokens_with_spec` − `num_computed_tokens`，再和剩余的 `token_budget` 取小；预算和空闲 block 一起减。
</aside>

<!-- v -->

### 换成 512 的 Token Budget

![schedule() 中 512 的 Token Budget 依次分给 A、B、C、D](/img/in-post/scheduler-batch-and-fairness-budget-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /scheduler-batch-and-fairness.html 四.6，原文里这张图可以逐步播放。running 循环：A 还差 400，min(400, 512) = 400，预算剩 112；B、C 各推进 1，剩 111、110。这一步没有抢占才进 waiting 循环：D 的 Prompt 300、未命中，min(300, 110) = 110，预算归零，`while … token_budget > 0` 停下。这一步 512 = 400 + 1 + 1 + 110，一个 Mixed Batch。
</aside>

<!-- v -->

### LIFO 抢占：Z 让出 block，恢复时只重算 14 个

![LIFO 抢占与重新入队：W、X、Y、Z 四个请求的队列、空闲 block 和 Z 的计数](/img/in-post/scheduler-batch-and-fairness-preempt-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /scheduler-batch-and-fairness.html 六.5，原文里这张图可以逐步播放。block = 16，空闲 5 个 block。step 1 Z Prefill 60 个 token 占 4 个 block；step 2 X 跨 block，空闲为 0；step 3 Y 跨 block 分配失败，`running.pop()` 抢占的是队尾的 Z 而不是 Y；Z 的 block 倒序归还，未满尾 block 没有 hash、插到空闲队列头，马上被 Y 拿走，3 个满 block 留在队尾；Z 的 `num_computed_tokens` 清零、放到 waiting 队头；W 完成，空闲 4 个 block。step 4 Z 的 62 个 token 命中前 48 个（上限 num_tokens − 1 = 61，按 block 对齐），只重算 14 个，空闲又归零。
</aside>

---

## 06 · KV Cache：管理增长中的状态

**`block_size`=64；2,050 token 占 33 个 block，Prefix Cache 只复用写满的 block**

![KV Cache 从 Prefill 写入、Decode 追加到完成或抢占归还的生命周期](/img/in-post/kv-cache-memory-core-kv-cache-lifecycle.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/kv-cache-memory-core.html](/kv-cache-memory-core.html)。固定大小的 block 按需分配；请求持 block table。示例中 2,000 token 前缀有 31 个写满的 block（1,984 个 token）可由后续请求复用，第二个请求只算 66 个 token。Prefix Cache 两条容易忽略的规则：命中最多到 `num_tokens − 1`（最后一个 token 要重算出 logits，按 block 对齐后是最后一整个 block，2048 token 完全一致也只命中 31 个 block）；命中的 block 若还在空闲队列（`ref_cnt == 0`），也算进本次分配的容量，容量不够时一个 block 都不 touch。驱逐：LRU，同一请求链尾先走，没写满的 block 插队首最先被分走——驱逐发生在别人申请新 block 时顺手做，没有后台回收线程。顺带一个容易看错的指标：`vllm:kv_cache_usage_perc` 是「1 − 空闲队列长度 ÷ 总 block 数」，而空闲队列里有一大半 block 还装着有用的缓存，所以「用量 70%、空闲 30%」不等于「30% 是浪费」——接纳新请求取走的正是这些仍有缓存价值的 block。命中率塌掉的五种负载：前缀开头不稳定、工作集比 KV 池大（LRU 轮转下接近零命中）、高负载、抢占与前缀无感的多实例路由、复用以整个 block 为粒度。
</aside>

<!-- v -->

### 一个 block 的一生：共用、归还、再命中

![跟着 block 1 和 block 34 走：共用只加计数，归还后 hash 还在，之后被命中或分给别人](/img/in-post/kv-cache-memory-core-block-reuse.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文：[/kv-cache-memory-core.html#4-归还与复用](/kv-cache-memory-core.html#4-归还与复用)。block_size 是 64。R1 占 block 1 到 33；R2 有 900 个 token，开头 128 个和 R1 一样，block 1、2 的 `ref_cnt` 从 1 变成 2，其余 772 个 token 新分 34 到 46。R2 结束，34 回到空闲队列，K、V 没有清掉，hash 也还在表里。之后 R3 命中就把它摘走；一直没人命中，排到队头时分给 R4，这时才删 hash。
</aside>

<!-- v -->

### Prefix Cache 走一遍：五个请求共用一段 system prompt

![五个请求走过 block_size 为 4 的 BlockPool：block table、哈希表与 free_block_queue 的逐时刻快照](/img/in-post/kv-cache-memory-core-prefix-walk-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /kv-cache-memory-core.html 四.3，原文里这张图可以逐步播放。block_size 4，可分配 block 1–8，system prompt 2 个完整 block（h1、h2）。B 命中 h1 h2，touch 后 block 1、2 的 ref_cnt 为 2；A 完成按 4 3 2 1 反序归还，没 hash 的 block 4 插到 head、带 hash 的 block 3 追加到 tail；C 命中 h1 h2 h3A，block 3 从链表里摘出，新 block 取 block 4；D 要 4 个 block 取走 6 7 8 5，取 block 5 时删掉 h3B；E 只命中 2 个 block、还要 2 个 block 而空闲为 0，`allocate_slots` 返回 None。
</aside>

<!-- v -->

### 混合 KV：滑窗组只留窗口里的 block

![同一个请求在全注意力组和滑窗组里的 block table 随时间的变化](/img/in-post/kv-cache-memory-core-hybrid-block-tables.svg){: style="max-height: 400px"}

**Gemma-3-27B 一个 32K 请求：不区分窗口 15.5 GiB → 窗口感知约 3 GiB（5.2×）**

<aside class="notes" markdown="1">
原文：[/kv-cache-memory-core.html#五混合-kv一个模型里有几种注意力](/kv-cache-memory-core.html#五混合-kv一个模型里有几种注意力)。图里 block 为 64 个 token，用 256 token 的窗口示意（Gemma-3 是 1024）。Gemma-3-27B 62 层：10 层全注意力 + 52 层滑窗 → 7 个 KV cache group（1 + 6，每个滑窗组 9 或 8 层，最多 15.38% 填充），叠在同一段显存的 10 段上；页大小统一后所有组共用一个 `BlockPool`。滑窗组把窗口外的 block 换成 `null_block` 归还；默认只在 prompt 末尾和公共前缀末尾留下可命中的一个窗口，所以几个请求共用一段前缀时，第三个请求才开始命中。稳态下全注意力组 513 个 block，每个滑窗组 17 个。15 GiB 的池：不区分窗口一个 32K 请求都放不下（0.97），窗口感知放 5 个。代价：分组填充、decode context parallel 不支持滑窗组、KV connector 要支持 HMA，否则自动关掉混合管理器。
</aside>

<!-- v -->

### KV 量化：FP8 让同一个 KV 池装两倍

| 场景（每卡约 50 GiB KV 池） | BF16 | FP8（E4M3） |
|---|---:|---:|
| 每卡 KV 池 | 20,480 个 block | 40,960 个 block |
| 2,350 token 的请求 | 553 | 1,107 → `max_num_seqs` 1,024 封顶 |
| 8K 上下文 | 160 | 320 |
| 32K 上下文 | 40 | 80 |

**每 token 每卡 40 KiB → 20 KiB：并发翻倍，decode 每步读的 KV 也减半。**

<aside class="notes" markdown="1">
原文：[/kv-cache-memory-core.html#3-kv-量化每个元素占几个字节](/kv-cache-memory-core.html#3-kv-量化每个元素占几个字节)。Llama-3-70B / 8×H100、TP8 每卡 1 个 KV 头。scale：`fp8` 按张量，每层一对 `k_scale` / `v_scale` 标量从 checkpoint 读，没有就是 1.0 并告警（风险最大）；`*_per_token_head` 写 cache 时由 kernel 动态算，scale 紧跟在每个头的 K、V 后面（多约 3%）。后端：FlashAttention 只接受 `fp8` / `fp8_e4m3`（FA3 + Hopper 或 FA4 + Blackwell），FlashInfer 还有 `fp8_e5m2`、`nvfp4`、`nvfp4_4over6`，per-token-head 只有 Triton。PD 两端 `kv_cache_dtype` 必须一致。
</aside>

---

## 07 · GPU 执行：先缩短一步，再减少步数

| 同时 decode 的请求 | 读显存 | 计算 | 通信 | 一步 |
|---:|---:|---:|---:|---:|
| 1 | 5.3 ms | 0.04 ms | 0.01 ms | 8.3 ms |
| 64 | 7.1 ms | 2.2 ms | 0.6 ms | 10.7 ms |
| 256 | 12.6 ms | 9.0 ms | 2.6 ms | 18.2 ms |

**一步 ≈ max(读显存, 计算) + 卡间通信 + 固定开销（约 3 ms）**

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#一总览一步的时间花在哪](/gpu-execution-kernels-and-graphs.html#一总览一步的时间花在哪)。估算，Llama-3-70B、8×H100、BF16。每步都要读一遍权重：每卡 17.6 GB ÷ 3.35 TB/s ≈ 5.3 ms。计算按约 50% 利用率，每个 token 约 35 µs，卡间通信约 10 µs，合起来 45 µs。Prefill 2050 token 约 95 ms，占 3%；300 步 decode 约 3200 ms，占 97%，所以多数优化针对 decode。
</aside>

<!-- v -->

### 一步里的五种浪费

| 浪费 | 对策 | prefill | decode |
|---|---|---|---|
| CPU 和 GPU 互相等 | 异步调度 | 有用 | 有用 |
| 等 CPU 发指令 | CUDA Graph | 有用，常超出档位 | 最明显 |
| 等 HBM 送数据 | FlashAttention、算子融合 | 有用 | 有用 |
| 每个数太大 | FP8、INT4 量化 | FP8 有用，INT4 没有 | 有用 |
| 步数太多 | 投机解码 | 没有 | 有用 |

**前四种缩短一步，只有投机解码减少步数**

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#1-五种浪费](/gpu-execution-kernels-and-graphs.html#1-五种浪费)。一步（step）是一个 SchedulerOutput 从排出来到处理完的全过程，分四段：调度、准备输入和 forward、采样、处理输出。同步调度时正好是一次 `EngineCore.step()`；异步时主循环是 `step_with_batch_queue()`，相邻两步会重叠。
</aside>

<!-- v -->

### forward 之前：SchedulerOutput 如何变成 GPU 张量

| 步骤 | 函数 | 5 个请求、7 个 token 时 |
|---|---|---|
| ① 更新 slot | `add_requests()`、`update_requests()` | 新请求 R0 领到空着的 slot 3 |
| ② 选执行模式 | `dispatch_cg_and_sync_dp()` | 含 prefill，用 8 个 token 的分段图 |
| ③ 拼输入 | `prepare_inputs()` | `idx_mapping` = 2、0、4、1、3 |
| ④ attention metadata | `prepare_attn()` | `slot_mapping` = 6、19、24、29、8、9、10 |

**每个请求固定占一个 slot；取数由 GPU 上的小 kernel 做**

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量)。四步：① 更新 slot（`add_requests()`、`update_requests()`，只写变化的部分）；② `dispatch_cg_and_sync_dp()` 选 CUDA Graph 或 eager；③ `prepare_inputs()` 从 slot 取数，拼成 `input_ids`、`positions`；④ `prepare_attn()` 抄出 block table，算出 `slot_mapping`。Prefix Cache 命中的那段已计入 `num_computed_tokens`，不在本轮 token 里。
</aside>

<!-- v -->

### 异步调度：连排两步，再等结果

![异步调度的三步：EngineCore 连排两步后才等结果，GPU 一步接一步不空等](/img/in-post/gpu-execution-kernels-and-graphs-async-timeline.svg){: style="max-height: 420px"}

**Scheduler 只需要知道「再算 1 个」，不需要知道是哪个 token**

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#4-提前排好下一步占位符与两步队列](/gpu-execution-kernels-and-graphs.html#4-提前排好下一步占位符与两步队列)。`num_output_placeholders` 占位，token 预算和 KV block 照样能分。`step_with_batch_queue()` 用长度为 2 的队列控制提前量。代价：请求选出结束符时，下一步已经发出去了，多算的 1 个 token 会被丢掉。结构化输出要等上一个 token，`sample_tokens()` 会晚一点发。
</aside>

<!-- v -->

### 上一步的 token 留在显存里

![三个 decode 请求连着走两步：第 N 步选出的 token 写进 slot，第 N+1 步直接取来当输入](/img/in-post/gpu-execution-kernels-and-graphs-last-token-on-gpu.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#5-token-留在-gpu下一步直接从-slot-取](/gpu-execution-kernels-and-graphs.html#5-token-留在-gpu下一步直接从-slot-取)。采样后 `post_update()` 把 token 写进请求的 slot，下一步 `prepare_inputs()` 按 slot 取出来。两步的 kernel 在同一条 stream 上，顺序不会乱。拷回 CPU 的那一份只用来判断结束、转成文字，晚到不影响下一步。
</aside>

<!-- v -->

### CUDA Graph：按档位录图，每步查表

| 这一批 | 按什么分档 | 例子 | 怎样执行 |
|---|---|---|---|
| 纯 decode | 请求数 | 5 个请求 → 8 档 | 整图（FULL），一次提交 |
| prefill 或混合 | token 总数 | 13 个 token → 16 档 | 分段图（PIECEWISE），attention 由 CPU 提交 |
| 超过最大档 512 | —— | 600 个 token | 逐个提交（eager） |

**形状和地址录死了，所以按档位录、补齐到最近的一档**

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#3-怎样用启动时按档位录好每步查表重放](/gpu-execution-kernels-and-graphs.html#3-怎样用启动时按档位录好每步查表重放)。图里的形状和地址是固定的，所以按档位录、补齐到最近的一档。decode 图按请求数分档，prefill 或混合批次按 token 总数分档。H100 默认是 1、2、4，8 到 248 每隔 8，256 到 512 每隔 16，共 51 档。key 是 `BatchExecutionDescriptor`。开了 LoRA，每一档录两张。
</aside>

<!-- v -->

### CUDA Graph 的一次 dispatch：整图、分段图、逐个提交

![CUDA Graph 的一次 dispatch：5 个 decode 请求命中整图，13 个 token 的混合批次用分段图，600 个 token 逐个提交](/img/in-post/gpu-execution-kernels-and-graphs-cudagraph-dispatch-steps.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#3-怎样用启动时按档位录好每步查表重放](/gpu-execution-kernels-and-graphs.html#3-怎样用启动时按档位录好每步查表重放)。原文里这张图可以逐步播放。5 个 decode 请求用 8 个请求的整图，后 3 格 `seq_lens` 填 0、`slot_mapping` 填 -1，只取前 5 行输出。13 个 token 的混合批次用 16 档的分段图，attention 由 CPU 逐次提交。600 超过最大档 512，逐个提交。默认模式 `FULL_AND_PIECEWISE`，80 层切成 81 段图。
</aside>

<!-- v -->

### FlashAttention：N×N 的中间矩阵不写回显存

![标准做法与 FlashAttention 的对照：哪些经过 HBM，哪些只在 SRAM](/img/in-post/gpu-execution-kernels-and-graphs-standard-vs-flash.svg){: style="max-height: 520px"}

**计算量没有减少，省的是 HBM 读写**

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#1-flashattentionnn-的中间矩阵不写回显存](/gpu-execution-kernels-and-graphs.html#1-flashattentionnn-的中间矩阵不写回显存)。S、P 两个 N×N 矩阵只在 SRAM 里一小块一小块地出现。Decode 时每个请求的 Q 只有一行，没法沿 Q 分给多个 SM，所以改成沿 K、V 切（split-KV）。
</aside>

<!-- v -->

### 线性注意力层：decode 走递归，prefill 走分块

![线性注意力的递归、并行、分块三种算法](/img/in-post/long-context-cost-linear-attention-three-forms.svg){: style="max-height: 380px"}

**每个请求只有一份固定大小的状态；prefill 2050 token 串行 33 步**

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#2-线性注意力层没有-nn-矩阵换成一条状态链](/gpu-execution-kernels-and-graphs.html#2-线性注意力层没有-nn-矩阵换成一条状态链)。Qwen3-Next 的 48 层里有 36 层是 Gated DeltaNet，一层的状态是 32 × 128 × 128，BF16 下 1 MiB，和上下文长度无关。decode 每步更新一次，prefill 每 64 个 token 一个 block。整图只覆盖纯 decode。猜错的 token 加进状态就减不掉，所以开投机解码时每个请求留 K + 1 份状态，见 [/gpu-execution-speculative-decoding.html#六kv-cachelookahead-与回退](/gpu-execution-speculative-decoding.html#六kv-cachelookahead-与回退)。
</aside>

<!-- v -->

### 编译期融合：切图的位置就是融合的边界

![一层 Llama 的 FX 节点与默认 splitting_ops 切出的段（示意）](/img/in-post/gpu-execution-kernels-and-graphs-split-fusion-boundary.svg){: style="max-height: 420px"}

**all-reduce + RMSNorm 在段内能融；RoPE + KV 写入跨切口，而且只有 AMD 才有这个融合**

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#5-切图的位置就是融合的边界](/gpu-execution-kernels-and-graphs.html#5-切图的位置就是融合的边界)。默认开编译时，RMSNorm 这类层用 PyTorch 原语写的参考实现，由 Inductor 和前后的算子合成一个 Triton kernel。vLLM 的 pass 只补编译器融不了的三类：手写算子、通信、KV 写入。例子（BF16、TP=8、H100）默认只多开 `fuse_allreduce_rms`，一步不超过 32 个 token 时生效，80 层省 160 个 kernel。
</aside>

<!-- v -->

### 量化：INT4 帮不了 prefill

| 组合 | 每卡权重 | Prefill 2050 token | 1 个请求一步 | 64 个请求一步 |
|---|---:|---:|---:|---:|
| BF16 权重 + BF16 KV | 17.6 GB | 95 ms | 8.3 ms | 10.7 ms |
| FP8 权重和激活 + BF16 KV | 8.8 GB | 59 ms | 5.7 ms | 8.1 ms |
| FP8 权重和激活 + FP8 KV | 8.8 GB | 59 ms | 5.7 ms | 7.2 ms |
| INT4 权重 + BF16 KV | 4.4 GB | 95 ms | 4.4 ms | 6.8 ms |

**INT4 权重只减少读，不减少算**

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#4-代入例子每一步快多少](/gpu-execution-kernels-and-graphs.html#4-代入例子每一步快多少)。估算，Llama-3-70B、8×H100、TP=8。W4A16 做乘法前先把权重还原成 BF16；两边都是 FP8 才能用 FP8 矩阵乘，算力是 BF16 的两倍（1979 对 989 TFLOPS）。通信和约 3 ms 的固定开销不变，所以 prefill 和 decode 都没有快一倍。精度要用自己的任务测。
</aside>

<!-- v -->

### 64 个请求的一步：从 14.7 ms 到 7.2 ms

![64 个请求的一步 decode，经过各章之后还剩多长](/img/in-post/gpu-execution-kernels-and-graphs-step-breakdown.svg){: style="max-height: 420px"}

**步数没有变：300 个 token 仍是约 300 步**

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#5-回到开头的一步经过各章之后还剩多长](/gpu-execution-kernels-and-graphs.html#5-回到开头的一步经过各章之后还剩多长)。估算。CPU 排一步按 3 ms，气泡按 1 ms。异步调度去掉前一项，CUDA Graph 去掉后一项，量化减少读显存。融合省的是小 kernel，已算在 3 ms 的固定开销里。再想快就要减少步数，由投机解码来做。
</aside>

<!-- v -->

### 投机解码：先猜 K 个，再一次验证

![Speculator、Scheduler 与 Target 在投机解码中的角色](/img/in-post/decoding-extensions-spec-decode-roles.svg){: style="max-height: 420px"}

**拒绝采样保证输出的分布不变**

<aside class="notes" markdown="1">
原文：[/gpu-execution-speculative-decoding.html](/gpu-execution-speculative-decoding.html)。一步的顺序：Scheduler 排 1 + K 个 token，target 跑一次 forward，`RejectionSampler` 决定接受几个，`Speculator.propose()` 为下一步猜 K 个，结果回到 Scheduler，按被拒的个数回退。draft 一直留在显存里，能和异步调度一起用。
</aside>

<!-- v -->

### 候选从哪来：EAGLE-3、MTP 串行，DFlash、DSpark 一次出 K 个

![串行起草跑 3 次，DFlash 和 DSpark 只跑 1 次](/img/in-post/gpu-execution-speculative-decoding-draft-ways.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文：[/gpu-execution-speculative-decoding.html#三候选从哪来串行起草一次起草不跑模型](/gpu-execution-speculative-decoding.html#三候选从哪来串行起草一次起草不跑模型)。四种都复用 target 算出来的 hidden state。EAGLE-3 要针对每个 target 训练一个小的 draft 头；MTP 是模型出厂就带的层；DFlash 一次 forward 填出 K 个空位，起草时间基本不随 K 增长；DSpark 同样一次算出 K 个位置，再用很小的 Markov head 补上相邻依赖。另外还有独立的 draft model，以及不跑模型的 n-gram 和 suffix。
</aside>

<!-- v -->

### 连着的两步：上一步末尾猜，下一步开头验证

![连着的两步里，调度、验证和起草各在什么时候](/img/in-post/gpu-execution-speculative-decoding-two-steps-timeline.svg){: style="max-height: 400px"}

**draft 留在显存，Scheduler 用 −1 占位，所以能和异步调度一起用**

<aside class="notes" markdown="1">
原文：[/gpu-execution-speculative-decoding.html#四vllm-里的一步先验证再起草](/gpu-execution-speculative-decoding.html#四vllm-里的一步先验证再起草)。第 N + 1 步在第 N 步算完之前就排好了。收到第 N 步的结果，Scheduler 才知道拒了几个，再把计数减回去。每个请求凑齐 1 + K 行，纯 decode 批次能继续用整图。
</aside>

<!-- v -->

### draft 也占 token 预算

![开投机解码前后，一步的 token 预算怎样分](/img/in-post/gpu-execution-speculative-decoding-token-budget.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[/gpu-execution-speculative-decoding.html#五schedulerdraft-也占-token-预算](/gpu-execution-speculative-decoding.html#五schedulerdraft-也占-token-预算)。预算 2048、64 个请求、K = 3：生成从 64 个变成 256 个，prompt 每步少读 192 个。预算不够时，老请求截断 draft，新请求凑不齐 1 + K 就等下一步。
</aside>

<!-- v -->

### lookahead：快到 block 边界时，多拿一个 block

![block 边界附近：为 lookahead 多拿一个 block，猜错后那个 block 接着用](/img/in-post/gpu-execution-speculative-decoding-lookahead-block.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文：[/gpu-execution-speculative-decoding.html#2-跨过-block-边界时多拿一个-block](/gpu-execution-speculative-decoding.html#2-跨过-block-边界时多拿一个-block)。draft 模型在本步 forward 之后马上要写自己的 KV，来不及等下一次调度，所以提前留格子。EAGLE-3、MTP、DSpark 留 K 格，DFlash 默认 K + 1 格，n-gram 和 suffix 是 0。
</aside>

<!-- v -->

### 投机解码在调度器里：进预算、预留 lookahead、按拒绝数回退

![连续两步的 KV 槽位（K=3）](/img/in-post/decoding-extensions-spec-kv-slots.svg){: style="max-height: 400px"}

**「KV 回滚」就是 `num_computed_tokens -= num_rejected`**

<aside class="notes" markdown="1">
原文：[/gpu-execution-speculative-decoding.html#六kv-cachelookahead-与回退](/gpu-execution-speculative-decoding.html#六kv-cachelookahead-与回退)。① draft 占 token 预算，带 K 个 draft 的请求本轮是 1 + K 个，预算不够就截断；② 分 block 时多留 `num_lookahead_tokens` 格给 draft 模型写 KV，n-gram 和 suffix 是 0；③ 按拒绝数回退，被拒的 KV 不清理，下一步直接盖掉。
</aside>

<!-- v -->

### 游标回退再覆盖：被拒的 KV 不清理

![投机解码在调度器里：draft 进预算、预留 lookahead、游标回退，下一步覆盖旧 KV](/img/in-post/gpu-execution-speculative-decoding-spec-rollback-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文：[/gpu-execution-speculative-decoding.html#六kv-cachelookahead-与回退](/gpu-execution-speculative-decoding.html#六kv-cachelookahead-与回退)。原文里这张图可以逐步播放。K = 3，已算 20 个位置：输入 s、d1、d2、d3 放在 20–23，游标到 24。d1 接受，d2 被拒并重采 r2，拒绝 2 个，游标退回 22。下一步 r2 盖掉 d2，d1′ 盖掉 d3。
</aside>

<!-- v -->

### RejectionSampler：3 个请求、9 行 logits，一次验证完

![一批 3 个请求怎样验证：从 target 的概率到写回 sampled](/img/in-post/gpu-execution-speculative-decoding-rejection-sampler-batch.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文：[/gpu-execution-speculative-decoding.html#2-跟着-9-行-logits-走一遍](/gpu-execution-speculative-decoding.html#2-跟着-9-行-logits-走一遍)。四个 kernel：统计、核对、重采、写回。`cu_num_logits` 是前缀和，记每个请求从第几行开始。没有 draft 的请求等于全部接受，走同一条路。默认的 greedy 起草下，接受的概率就是 target 给它的概率。
</aside>

<!-- v -->

### 什么时候划算：请求越多，越不划算

![同时跑的请求越多，投机解码越不划算](/img/in-post/gpu-execution-speculative-decoding-spec-payoff.svg){: style="max-height: 480px"}

**分界约 190 个 token / 步，K = 3 时约 47 个请求**

<aside class="notes" markdown="1">
原文：[/gpu-execution-speculative-decoding.html#八什么时候划算k-取多大](/gpu-execution-speculative-decoding.html#八什么时候划算k-取多大)。估算，K = 3，每步平均得到 2.5 个 token，起草每步 2 ms。32 个请求以内约快一倍；256 个请求一步从 18.2 ms 变成 51.1 ms，是原来的 2.8 倍，只换来 2.5 倍的 token。按负载调整：Dynamic K 按请求数换 K，Adaptive Verification 把验证的机会给最可能猜对的位置。
</aside>

---

## 08 · 从 token 到响应：还原与解析

**同一串 token，切成 `reasoning`、`tool_calls`、`content`**

- 先还原文本，再切思考，最后找工具调用
- 04 的模板教什么格式，这里的 tool parser 就认什么格式
- 格式写坏了救不回来；要保证，就在采样时约束

<aside class="notes" markdown="1">
原文：[/tokens-to-response-output-parsing.html](/tokens-to-response-output-parsing.html)。接着 04 的例子：Qwen2.5-7B-Instruct 带一个 `get_weather` 工具，模型回了 20 个 token，内容是一次工具调用。约束解码在 13 展开讲。
</aside>

<!-- v -->

### `output_handler()` 还原文本，每个请求一个 `generate()` 取走再解析

![一步的输出在 API Server 进程里怎样经过 output_handler() 和各请求的 generate()](/img/in-post/tokens-to-response-output-parsing-runtime.svg){: style="max-height: 440px"}

**客户端收得慢，几个 token 会合成一个 chunk 发出**

<aside class="notes" markdown="1">
原文：[/tokens-to-response-output-parsing.html#二一个-token-怎样回到客户端](/tokens-to-response-output-parsing.html#二一个-token-怎样回到客户端)。`output_handler()` 全局一个，`AsyncLLM.generate()` 每个请求一个，中间经过每个请求自己的 `RequestOutputCollector`。一个 delta 先过 reasoning parser，推理结束后再过 tool parser，合成 `DeltaMessage`。都是 CPU 工作，用 `--api-server-count` 扩。chunk 数和 token 数对不上，统计 token 要看 `usage`。
</aside>

<!-- v -->

### 从 token 到文本：不能确定的先不发

![一个字跨两个 token，以及 stop 字符串的扣留](/img/in-post/tokens-to-response-output-parsing-detokenize.svg){: style="max-height: 560px"}

<aside class="notes" markdown="1">
原文：[/tokens-to-response-output-parsing.html#三从-token-到文本](/tokens-to-response-output-parsing.html#三从-token-到文本)。扣留长度是最长的 `stop` 字符串长度减 1。`stop` 字符串在 API Server 里检查，命中后反过来通知引擎停止，GPU 可能多算一步。停止 token 由引擎判断，不进文本。
</aside>

<!-- v -->

### 切出思考：要连着 prompt 的末尾一起看

![两个模型的 prompt 末尾与输出各进哪个字段](/img/in-post/tokens-to-response-output-parsing-reasoning-boundary.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文：[/tokens-to-response-output-parsing.html#四切出思考过程](/tokens-to-response-output-parsing.html#四切出思考过程)。按 token id 找 `</think>`。从 prompt 末尾往前找，先遇到 `<think>` 说明还没结束，先遇到 `</think>` 说明已经结束。思考里写的 `<tool_call>` 不算调用。同一个 `--reasoning-parser` 在 API Server 和 EngineCore 各有一份实例，约束开始生效和 `content` 开始是同一个 token。
</aside>

<!-- v -->

### 结束标记夹在中间：一个 delta 分给两个 parser

![一个 delta 里夹着思考的结束标记时，前半段进 reasoning，后半段交给 tool parser](/img/in-post/tokens-to-response-output-parsing-reasoning-split.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[/tokens-to-response-output-parsing.html#四切出思考过程](/tokens-to-response-output-parsing.html#四切出思考过程)。投机解码一步接受几个 token，`delta_text` 是它们拼起来的文本，`</think>` 就可能夹在中间。这一步的 chunk 同时带 `reasoning` 和 `content`。从这一步起 tool parser 的累计文本从标记之后算，看不到前面的思考。
</aside>

<!-- v -->

### 流式输出一个工具调用：20 个 token

![hermes 逐个 token 处理一次工具调用](/img/in-post/tokens-to-response-output-parsing-tool-call-steps.svg){: style="max-height: 560px"}

<aside class="notes" markdown="1">
原文：[/tokens-to-response-output-parsing.html#五抠出工具调用](/tokens-to-response-output-parsing.html#五抠出工具调用)。`--enable-auto-tool-choice --tool-call-parser hermes`。函数名完整了才发；参数来多少发多少，客户端拼完才是合法 JSON。第 18 步最后一个 `}` 属于外层，不发。出现过工具调用，`finish_reason` 从 `stop` 改写成 `tool_calls`；点名函数时保持 `stop`。
</aside>

<!-- v -->

### `required` 保证格式，`strict` 才保证参数

| `tool_choice` | 会调用工具吗 | 调用格式 | 参数符合 schema | `finish_reason` |
|---|---|---|---|---|
| `auto` | 模型决定 | 不保证 | 不保证 | 有调用时 `tool_calls` |
| `auto` + `strict` | 模型决定 | 保证 | 保证 | 有调用时 `tool_calls` |
| `required` | 至少一次 | 保证 | 标了 `strict` 才保证 | `tool_calls` |
| 点名函数 | 恰好一次 | 保证 | 标了 `strict` 才保证 | **`stop`** |

**默认的 `auto` 什么都不保证，写坏了也返回 200**

<aside class="notes" markdown="1">
原文：[/tokens-to-response-output-parsing.html#六格式写坏了怎么办](/tokens-to-response-output-parsing.html#六格式写坏了怎么办)。少一个右括号时：非流式请求整段退回 `content`；流式请求已经把函数名和参数发出去了。服务端可以用 `--tool-strict-level function` 或 `parameter` 统一加约束。约束有两种写法：structural tag（模型原来的格式）和 JSON schema（tool parser 不支持前者时）。代价是约束解码：第一次要编译 grammar，每步算一张 bitmask。被 `max_tokens` 截断时仍会得到半截 JSON。
</aside>

---

## 09 · Multi-GPU：复制一份，还是切开一份

**缺什么 → 切哪一维 → 通信走哪条链路**

| 遇到的问题 | 用什么 | 怎么做 | 代价 |
|---|---|---|---|
| 装得下，要更多吞吐 | DP | 复制整份模型 | 权重存几份，前缀缓存不共享 |
| 一张卡装不下、不够快 | TP | 每一层都切开 | 每层 2 次 All-Reduce |
| 一台机器装不下 | PP | 按层分成 Stage | 单个请求不变快 |
| Expert 太多，放不下、读不过来 | EP | Expert 分到各卡 | 副本要一起走 |
| 长上下文 | CP | 按 token 切 | 每层多一次收发 |

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html](/multi-gpu-scaling-strategies.html)。先看缺什么，再决定怎么切；几种方法可以叠加。
</aside>

<!-- v -->

### 同样 8 张卡：TP8 比 DP2×TP4 多放约一半的请求

![同样 8 张卡的三种切法](/img/in-post/multi-gpu-scaling-strategies-eight-cards.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#2-同样-8-张卡三种用法差多少](/multi-gpu-scaling-strategies.html#2-同样-8-张卡三种用法差多少)。DP2×TP4 权重存两份，每卡 35.3 GB；TP8 每卡 17.6 GB。可同时放的请求约 370 对 550。想让坏一张卡时另一个副本还能服务，两个副本要各自单独起；用一条命令起的 DP，坏一个就全停。
</aside>

<!-- v -->

### DP：请求发给负载低的副本，不看前缀

![DP 怎样选副本，以及前缀缓存为什么不共享](/img/in-post/multi-gpu-scaling-strategies-dp-pick-replica.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#二dp-data-parallelism复制整份模型](/multi-gpu-scaling-strategies.html#二dp-data-parallelism复制整份模型)。基本分是排队加在跑的请求数；有排队且 KV 用掉一半以上时加分。两个用户用同一段 system prompt，分到不同副本就要各算一遍。
</aside>

<!-- v -->

### TP：Column Parallel 接 Row Parallel，中间不用传

![W₁ 按列切、W₂ 按行切的形状](/img/in-post/multi-gpu-scaling-strategies-tp-split-shapes.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#3-为什么两种切法总是成对用](/multi-gpu-scaling-strategies.html#3-为什么两种切法总是成对用)。两个矩阵切的都是 Y 的那 8 个数，所以每张卡算出的 Yᵢ 正好是自己下一步的输入。Column Parallel 的结果拼起来，Row Parallel 的结果加起来。
</aside>

<!-- v -->

### TP：两张卡合算一个小矩阵

![两张卡合算一个小矩阵：W₁ 按列切，W₂ 按行切](/img/in-post/multi-gpu-scaling-strategies-tp-two-cards.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#4-例子两张卡算一个小矩阵](/multi-gpu-scaling-strategies.html#4-例子两张卡算一个小矩阵)。W₁ 按列切、W₂ 按行切，中间的 Y 不用传。两张卡各得到一份部分和，相加才是答案，这就是 All-Reduce。
</aside>

<!-- v -->

### 一层 Transformer：两头切开，中间留在本卡

![TP=4 下的 Transformer Layer](/img/in-post/multi-gpu-scaling-strategies-tp-transformer-layer.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#5-放进一层-transformer](/multi-gpu-scaling-strategies.html#5-放进一层-transformer)。Q / K / V 和 Gate / Up Projection 用 Column Parallel；softmax、SiLU 是 GPU 本地计算；O 和 Down Projection 用 Row Parallel，各做一次 All-Reduce。
</aside>

<!-- v -->

### TP 的代价：每层 2 次 All-Reduce，80 层 160 次

![Llama-3-70B 的一层在 TP = 8 下怎样算](/img/in-post/multi-gpu-scaling-strategies-tp-layer-llama.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#5-放进一层-transformer](/multi-gpu-scaling-strategies.html#5-放进一层-transformer)。每次的数据量是 token 数 × 16 KiB：256 个请求 decode 时一次 4 MiB、每步 640 MiB。只算传输，机内 NVLink 约 2.6 ms，400 Gb/s 网卡约 23.5 ms，所以 TP 留在一台机器里。
</aside>

<!-- v -->

### 两阶段 All-Reduce：每卡传约 2(N−1)/N 份

![两阶段 All-Reduce：缩小成 TP = 4、每卡 4 段](/img/in-post/multi-gpu-scaling-strategies-two-stage-allreduce-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#6-每步要传多少](/multi-gpu-scaling-strategies.html#6-每步要传多少)。原文里这张图可以逐步播放。阶段 1 是 Reduce-Scatter，每张卡加好其中一段；阶段 2 是 All-Gather，互相取回。N = 4 时共 1.5 份，N = 8 时 1.75 份。H100、TP = 8 时，vLLM v0.35.0 按大小选实现：不超过 0.5 MiB 用 FlashInfer，到 64 MiB 用 PyTorch 的 Symmetric Memory，更大用 NCCL。
</aside>

<!-- v -->

### TP 为什么要留在一个 NVLink 域里

![两张卡的时间条：先等最慢的卡，再一起传，传完才能往下算](/img/in-post/multi-gpu-scaling-strategies-all-reduce-critical-path.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#8-为什么-tp-要留在一个-nvlink-域里](/multi-gpu-scaling-strategies.html#8-为什么-tp-要留在一个-nvlink-域里)。NVLink 域在 8 卡机器上是一台机器，在 NVL72 上是一个机柜（72 张卡，每卡单向 900 GB/s，4 MiB 约 8 µs）；EP 64 卡也不出机柜。256 个请求同时 decode，一次合并 4 MiB：机内 16 µs，跨机 147 µs，每步 160 次。假设 GPU 1 每段慢 20 µs，只画传输。
</aside>

<!-- v -->

### PP：按层分成 Stage，只在边界传 hidden_states

![PP = 4 时权重和 KV block 怎样分到四个 Stage](/img/in-post/multi-gpu-scaling-strategies-pp-kv-by-stage.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#1-按层分成-stage](/multi-gpu-scaling-strategies.html#1-按层分成-stage)。每个 Stage 存约 1/P 的权重和自己那些层的 KV cache。P 个 Stage 有 P − 1 个边界，和层数无关。最慢的 Stage 决定多久出来一个 microbatch。
</aside>

<!-- v -->

### PP：几个 microbatch 同时在路上，才填得满

![PP 同时在路上的 microbatch：只有一个时三个 Stage 空闲，四个错开后全部填满](/img/in-post/multi-gpu-scaling-strategies-pp-batches-in-flight.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#四pp-pipeline-parallelism按层分成-stage](/multi-gpu-scaling-strategies.html#四pp-pipeline-parallelism按层分成-stage)。每个 Stage 放自己那些层的权重和 KV，KV 不在 Stage 之间传。单个请求出一个 token 要走完四个 Stage，约 42 ms，TP4 是 10.5 ms；换来的是每个 microbatch 只传几次 hidden_states，可以跨机器。
</aside>

<!-- v -->

### MoE 省计算，EP 分存放和读取

![MoE 省计算，EP 分存放和读取：4 个 Token、8 个 Expert 的例子](/img/in-post/multi-gpu-scaling-strategies-moe-vs-ep.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#1-moe-的一层在算什么](/multi-gpu-scaling-strategies.html#1-moe-的一层在算什么)。MoE 是模型结构：一个 Token 只算几个 Expert，单卡上也成立。EP 是部署方式：计算总量不变，每张卡只存、只读自己那几个。DeepSeek-V3 一步 32 个 Token 时平均用到 256 个 Expert 里的约 163 个，要读约 434 GB 权重。EP 不额外占卡，用的就是 DP × TP 那些卡。
</aside>

<!-- v -->

### EP：All-Gather → 本地 Expert 计算 → Reduce-Scatter

![EP 的默认做法：All-Gather 收齐全部 Token，各算各的 Expert，再 Reduce-Scatter](/img/in-post/multi-gpu-scaling-strategies-ep-allgather.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#五ep-expert-parallelism把-expert-分到各张卡](/multi-gpu-scaling-strategies.html#五ep-expert-parallelism把-expert-分到各张卡)。H100 上默认的 allgather_reducescatter。卡多了以后浪费变大：64 张卡时每个 Token 发 63 份，All-to-All 平均 7.5 份，要换成 DeepEP 等后端。
</aside>

<!-- v -->

### 一张卡上的多个 Expert，一次 kernel 算完

![Grouped GEMM：按 Expert 排序，用一次 kernel 算完一张卡上的多个 Expert](/img/in-post/multi-gpu-scaling-strategies-grouped-gemm.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#32-一张卡上的多个-expert-怎样一起算](/multi-gpu-scaling-strategies.html#32-一张卡上的多个-expert-怎样一起算)。和上一页是同一组数：GPU 0 的部分和是 1、6、0、4。offset 记每个 Expert 从第几行开始。
</aside>

<!-- v -->

### 副本里还有 TP：先各分一份 Token，免得重复算

![副本里有 TP 时，4 张卡先各取四分之一的 Token，算完再收齐](/img/in-post/multi-gpu-scaling-strategies-ep-sequence-parallel.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#53-副本里还有-tp先各分一份免得重复算](/multi-gpu-scaling-strategies.html#53-副本里还有-tp先各分一份免得重复算)。Attention 做完 All-Reduce，同一个副本的 4 张卡手里是同样的 Token。打开 EP 且 DP、TP 都大于 1 时自动这样做，开关是 use_sequence_parallel_moe。
</aside>

<!-- v -->

### MoE 的副本要一起走每一步

![两个 MoE 副本一起走每一步，没有请求也要跑 dummy batch](/img/in-post/multi-gpu-scaling-strategies-ep-dummy-batches.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#6-moe-的副本要一起走每一步](/multi-gpu-scaling-strategies.html#6-moe-的副本要一起走每一步)。每一层的收发都要所有卡到场，没有请求的副本也要跑 dummy batch；每 16 步互问一次，都做完了才一起停。最忙的副本决定每一步的时间。
</aside>

<!-- v -->

### CP：DCP 按占比合并各卡的结果

![DCP 怎样合并两张卡的 Attention 输出](/img/in-post/multi-gpu-scaling-strategies-dcp-merge.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#六cp-context-parallelism长上下文按-token-切](/multi-gpu-scaling-strategies.html#六cp-context-parallelism长上下文按-token-切)。PCP 让几张卡分着读 prompt，每张卡最后都有完整的 KV，省时间不省显存；DCP 让几张卡分着存 KV，复用 TP 的卡。合并时先交换 softmax 的分母：20 × 2/8 + 30 × 6/8 = 27.5。vLLM v0.35.0 没有用 Ring Attention。
</aside>

<!-- v -->

### rank 布局：TP 在最内层，走最快的链路

![TP=2 × PP=2 × DP=2 在两台 4 卡机器上的 rank 布局](/img/in-post/multi-gpu-scaling-strategies-tp-pp-dp-rank-layout.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#七组合起来rank-怎样排通信走哪条链路](/multi-gpu-scaling-strategies.html#七组合起来rank-怎样排通信走哪条链路)。总卡数 = DP × PP × PCP × TP。TP 组 [0,1] [2,3] [4,5] [6,7]，每层 2 次；PP 组 [0,2] [1,3] [4,6] [5,7]，每个 microbatch 1 次；EP 组 [0,1,4,5] [2,3,6,7] 跨副本，每个 MoE 层 2 次。每个副本一个 EngineCore 和 TP × PP 个 worker。
</aside>

---

## 10 · PD 分离：先看为什么要拆

**长 prompt 不再拖慢正在生成的请求，代价是多一次交接**

![一个 2050 token 的 prompt 到来时，三种做法的每步时间与 TTFT](/img/in-post/prefill-decode-disaggregation-interference-numbers.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
原文：[/prefill-decode-disaggregation.html#二为什么要拆分共置的干扰去不掉](/prefill-decode-disaggregation.html#二为什么要拆分共置的干扰去不掉)。64 个请求正在生成，每步 10.7 ms。整段共置：一步 98 ms，卡 1 次；每步最多读 512 个 token：29 ms，连续卡 4 次，新请求的 TTFT 126 ms；分离：D 始终 10.7 ms，新请求约 119 ms。拆开以后有三个设计问题：计算如何拆、状态如何交接、系统如何协同。
</aside>

<!-- v -->

### 状态交接：匹配≠就绪，算完≠可回收

![Prefill 与 Decode 分离下的 KV 传输、执行与资源干扰时间线](/img/in-post/prefill-decode-disaggregation-overlap-timelines.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/prefill-decode-disaggregation.html#4-传输优化拓扑粒度与计算通信重叠](/prefill-decode-disaggregation.html#4-传输优化拓扑粒度与计算通信重叠)。分离后 P、D 两侧仍各自管理本地计算与内存；Connector 管状态交接，外围编排连接请求与池级资源。2050 token 的 KV 是 641 MiB：8 个 rank 共用一张 400 Gb/s 网卡要 13.4 ms，各有一张要 1.7 ms。NIXL pull 做到的是图里上半部分的跨请求重叠。
</aside>

<!-- v -->

### 一次交接的时间线：可寻址不等于可读，算完不等于可回收

![PD 分离一次 NIXL pull 交接：P 源 block、KV 传输与 D 目标 block 和请求状态的逐时刻变化](/img/in-post/prefill-decode-disaggregation-handoff-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /prefill-decode-disaggregation.html 四.1，原文里这张图可以逐步播放。prompt 40 token、block_size 16，3 个 block：P 的源 block 17 18 19 从 t1 保留到 t6；D 在 t2 分到 5 6 7、请求进入 `WAITING_FOR_REMOTE_KVS`，READ 完成（t4）才可读；`_update_waiting_for_remote_kv` 把 `num_computed_tokens` 从 40 退到 39，状态改回 `WAITING`（抢占过的改回 `PREEMPTED`），t5 重算第 40 个 token 得到首 token。t2～t6 同一份 KV 同时占两侧显存。D 迟迟不来，P 靠租约回收（默认 30 秒，D 每 5 秒发心跳续期）；租约快到期时，D 放弃读取，按加载失败处理。
</aside>

<!-- v -->

### D 接得比 P 产得慢，P 的显存很快占满

![D 的接收速度不同时，P 每张卡上待交接 KV 随时间的增长](/img/in-post/prefill-decode-disaggregation-held-kv.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文：[/prefill-decode-disaggregation.html#3-容量配比p-的生产网络的搬运与-d-的消费](/prefill-decode-disaggregation.html#3-容量配比p-的生产网络的搬运与-d-的消费)。P 每 92 ms 算完一个 2050 token 的 prompt，每秒约 10.8 个，每个在每张卡上占 80 MiB。D 停住约 1 分钟占满 50 GiB，D 每秒只接 8 个不到 4 分钟占满（没有算租约回收）。vLLM 只提供指标、KV 事件和单实例的接纳上限，池级路由和背压由外部 Proxy / Router 负责。
</aside>

<!-- v -->

### 限流不会让 D 变快，它决定积压停在哪里

![D 每秒少接 2.8 个请求时，限流与不限流各把积压放在哪里](/img/in-post/prefill-decode-disaggregation-backpressure.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文：[/prefill-decode-disaggregation.html#42-背压要传到哪里](/prefill-decode-disaggregation.html#42-背压要传到哪里)。两种情况积压一样多。停在 P 的显存里，一个请求占 641 MiB，等过租约还要重算；停在 Proxy 里只是一段文本，还可以改派给别的 D。
</aside>

<!-- v -->

### D 崩溃后：最该保存的是已生成的 token id

![D 流出 300 个 token 后崩溃，整个重来、带着输出重算、从共享缓存恢复各要算多少](/img/in-post/prefill-decode-disaggregation-recovery-three-ways.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[/prefill-decode-disaggregation.html#54-三类恢复策略](/prefill-decode-disaggregation.html#54-三类恢复策略)。prompt 2050 个 token，已流出 300 个。整个重来要一步一个重新生成；带着输出重算，是把它们当成 prompt 一次算完，快约 30 倍；从共享缓存恢复再快约 80 ms，代价是一直维护一份共享缓存。
</aside>

---

## 11 · KV 分层与共享：显存放不下的 KV 去哪里

**常驻、换出、丢弃重算：等得越久、上下文越长，换出越合算**

![三种 KV 处理策略下显存占用随时间的变化](/img/in-post/tiered-and-shared-kv-cache-strategies-hbm-timeline.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文：[/tiered-and-shared-kv-cache.html](/tiered-and-shared-kv-cache.html)。vLLM 抢占时丢弃重算；前缀被驱逐时默认丢弃，打开 `--kv-offloading-size` 后 CPU 上有一份副本。对 vLLM 来说，等工具返回就是旧请求结束、新请求带着更长的前缀再来。
</aside>

<!-- v -->

### 2000 token 的前缀：取回还是重算

| 从哪里来 | 时间 | 和重算比 |
|---|---:|---|
| CPU 内存（每卡 64 GB/s，单向） | 约 1.3 ms | 快约 70 倍 |
| 远端内存（一张 400 Gb/s 网卡，单向） | 约 13 ms | 快约 7 倍 |
| 本地 SSD（一块 7 GB/s 的盘） | 约 94 ms | 差不多 |
| 重算（8×H100，每 token 45 µs） | 约 89 ms | — |

**时间都随长度成比例增长；短前缀输在固定开销上。**

<aside class="notes" markdown="1">
原文：[/tiered-and-shared-kv-cache.html#三取回还是重算每一层要多久](/tiered-and-shared-kv-cache.html#三取回还是重算每一层要多久)。Llama-3-70B，每 token 320 KiB，2000 token 约 655 MB，每卡约 82 MB。假设固定开销 5 ms，走 RDMA 要 131 个 token 以上才合算。
</aside>

<!-- v -->

### CPU 这一层：查找表给行号，一行放一个 block

![CPU 这一层的内存：查找表给出行号，共享内存一行一个 block，两个 Worker 各搬自己那一片](/img/in-post/tiered-and-shared-kv-cache-cpu-tier-memory.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文：[/tiered-and-shared-kv-cache.html#25-cpu-这一层在内存里长什么样](/tiered-and-shared-kv-cache.html#25-cpu-这一层在内存里长什么样)。查找表在 EngineCore 里，block hash → `ChunkStatus`；共享内存放在 `/dev/shm`，EngineCore 和 Worker 映射同一块，行内按 Worker 分片。正在搬的 block `ref_cnt` 大于 0，不能淘汰。CPU 的容量要比各卡显存里的 KV 池加起来大才有用。
</aside>

<!-- v -->

### 查找：从左往右，第一个 block 哪里都没有就停

![一次前缀查找：8 个 block 分别落在 GPU 显存、CPU 内存、磁盘和未命中](/img/in-post/tiered-and-shared-kv-cache-lookup-walk.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[/tiered-and-shared-kv-cache.html#3-找从左往右逐个-block-查](/tiered-and-shared-kv-cache.html#3-找从左往右逐个-block-查)。block 写满就异步拷到 CPU，默认只存 prompt 的 block。b5 只在磁盘上，要先搬到 CPU，这期间查找返回 `None`，请求留在等待队列；从 CPU 往显存搬时请求处于 `WAITING_FOR_REMOTE_KVS`，GPU 照常算别的请求。
</aside>

<!-- v -->

### 同一个请求查了三次

![同一个请求的三次查找：每次每个 block 的结果，以及两次之间后台在做什么](/img/in-post/tiered-and-shared-kv-cache-three-lookups.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文：[/tiered-and-shared-kv-cache.html#42-例子8-个-block-的前缀查了三次](/tiered-and-shared-kv-cache.html#42-例子8-个-block-的前缀查了三次)。第 1 次：b5 到 b7 要去磁盘查，还没有答案，返回 `None`；第 2 次：查到 b5 有文件，开始往 CPU 搬，b6 没有，b5 没搬完仍返回 `None`；第 3 次：b2 到 b5 都在 CPU，返回 4 个 block，请求进入 `WAITING_FOR_REMOTE_KVS`。
</aside>

<!-- v -->

### 多个实例共用一份 KV

- 键是内容哈希；模型、block size、并行方式也一致，才读得到同一份
- 三种共享：共享文件系统 `fs`、对象存储 `obj`、点对点 `p2p`
- 路由把**排队 + 取回 + 剩余计算**加起来，选合计最小的实例
- KV 事件 `BlockStored` / `BlockRemoved` 告诉路由每个 block 在哪

<aside class="notes" markdown="1">
原文：[/tiered-and-shared-kv-cache.html#五多个实例共享一份-kv](/tiered-and-shared-kv-cache.html#五多个实例共享一份-kv)。并行度不同也想共享，两边都要开 `canonical_layout`。
</aside>

---

## 12 · 请求形态的扩展：multi-LoRA 与多模态

**8 个 rank-16 槽位静态占 1.44 GB/卡，与实际加载数无关**

![一个 kernel 按排序后的 token 索引 gather 不同 LoRA adapter 的权重行](/img/in-post/request-shapes-multi-lora-and-multimodal-lora-gather.svg){: style="max-height: 390px"}

<aside class="notes" markdown="1">
原文：[/request-shapes-multi-lora-and-multimodal.html](/request-shapes-multi-lora-and-multimodal.html)。变化段的第一篇，属于请求级变化：同一个 batch 里每个请求都可能带自己的 LoRA、带几张图片，引擎必须逐请求处理；模型类经 `SupportsLoRA` / `SupportsMultiModal` 声明能力，引擎据此启用对应路径（完整机制在《模型形态的扩展》）。LoRA FLOPs 只多约 0.3%，但每步多 640 次 kernel launch；图片贵在一直占到请求结束的 KV，不是 encoder 输出。
</aside>

<!-- v -->

### multi-LoRA kernel：行号数组、gather、shrink、expand

![multi-LoRA kernel 从行号数组到 shrink、expand（6 个 token、max_loras = 3）](/img/in-post/request-shapes-multi-lora-and-multimodal-lora-kernel-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /request-shapes-multi-lora-and-multimodal.html 第二章第 2 节，原文里这张图可以逐步播放。token_lora_mapping = [1, 1, 2, −1, −1, 1]：稳定排序得行号数组 [3, 4, 0, 1, 5, 2]；unique 得 active_lora_ids = [−1, 1, 2, −1]、num_tokens_per_lora = [2, 3, 1, 0]；前缀和 lora_token_start_loc = [0, 2, 5, 6, 0]。grid 第三维默认 max_loras + 1 = 4，lora_idx 0 和 3 读到 −1 直接 return；开 specialize_active_lora 时取不同值个数 3，向上取到捕获档位 [1, 2, 4] 里的 4。lora_idx 1 gather 第 0、1、5 行，lora_idx 2 gather 第 2 行；shrink 写 fp32 buffer（乘 scale），expand 乘 B 后加回 y，第 3、4 行只有基座 Wx。
</aside>

<!-- v -->

### adapter 在磁盘、CPU 层、GPU 槽位之间换入换出

![adapter 在磁盘、CPU LRU 与 GPU 槽位之间换入换出（max_loras = 2、max_cpu_loras = 3）](/img/in-post/request-shapes-multi-lora-and-multimodal-lora-lru-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /request-shapes-multi-lora-and-multimodal.html 第二章第 3 节，原文里这张图可以逐步播放。请求流 a；b；a,b；c；a；d。GPU 层淘汰只把 lora_index_to_id 置 None，旧权重留在槽里，到下次换入才 reset_lora 清零；adapter 仍在 CPU 层，所以步 5 的 a 只 H2D、不读盘。CPU 层淘汰才真正丢弃：步 6 先读盘校验 d（CPU 侧暂时 4 个），再淘汰最旧的 b。读盘 4 次（步 1、2、4、6），只 H2D 1 次（步 5），零拷贝 1 次（步 3）。
</aside>

<!-- v -->

### 多模态：图片 token 的 KV 成本

![占位区间、embedding 掩码、encoder 输出下标与 chunk 窗口对齐](/img/in-post/request-shapes-multi-lora-and-multimodal-placeholder-align.svg){: style="max-height: 400px"}

**一张图 encoder 输出 9–21 MiB，它占的 KV 180–428 MiB，20 倍**

<aside class="notes" markdown="1">
原文：[/request-shapes-multi-lora-and-multimodal.html](/request-shapes-multi-lora-and-multimodal.html)。图片示例 576 或 1,369 个 token；encoder 输出在图 prefill 完后就可以清掉，没被挤出之前还能复用；KV 一直占到请求结束。
</aside>

<!-- v -->

### encoder 有自己的预算：一张图要么全算，要么不算

![第 1 步图 1 用掉 576 个 encoder 预算，剩 448 个放不下图 2，r2 只算图前面的 64 个 token；第 2 步再编码图 2](/img/in-post/request-shapes-multi-lora-and-multimodal-encoder-budget.svg){: style="max-height: 440px"}

**卡住 r2 的是 encoder budget，token budget 还剩 280 个**

<aside class="notes" markdown="1">
原文：[/request-shapes-multi-lora-and-multimodal.html#3-encoder-的独立执行与预算](/request-shapes-multi-lora-and-multimodal.html#3-encoder-的独立执行与预算)。encoder 用双向注意力，一张图必须整体编码；decoder 的 prefill 可以切开。这是 Token Budget 的第一个例外。例子里两个预算都是 1024，两个请求各 680 个 token、带一张 576 token 的图。两个预算的默认值都是 `max_num_batched_tokens`，留存的那一个可以用 `--encoder-cache-size` 调。
</aside>

<!-- v -->

### prefix cache 隔离：adapter 与图片都要进 block hash

![五个请求的 prefix cache 命中情况：不加键会错误命中，加键后只复用相同的 block](/img/in-post/request-shapes-multi-lora-and-multimodal-prefix-isolation.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[/request-shapes-multi-lora-and-multimodal.html#四prefix-cache-隔离block-hash-要多加什么键](/request-shapes-multi-lora-and-multimodal.html#四prefix-cache-隔离block-hash-要多加什么键)。adapter 的名字与路径加在每个 block 上，图片哈希与偏移加在与图重叠的 block 上。漏掉键不报错，只会算出错的结果。键里没有权重内容，所以更新 adapter 要换一个新路径。
</aside>

---

## 13 · 输出形态的扩展：采样参数与结构化输出

**同一 batch 每行按自己的采样参数；历史按槽位常驻 GPU；grammar 变成每步一张 16 KB / 行的 bitmask**

![结构化输出生效的四个位置](/img/in-post/decoding-extensions-structured-output-positions.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/output-shapes-sampling-and-structured-output.html](/output-shapes-sampling-and-structured-output.html)。采样参数改分布本身、结构化输出改分布的支撑集；参数和历史写在每个请求固定的槽位里，每步只算「行 → 槽位」的映射；grammar 在调度器侧异步编译，与投机解码同开时每个 draft 位置一行掩码；TP 下每个 rank 都拿到完整 logits、各自采样，GrammarOutput 广播到所有 worker。采样器在 `vllm/v1/worker/gpu/sample/`。
</aside>

<!-- v -->

### 两类输出变化落在哪几层

| 层 | 采样参数与历史 | 结构化输出 |
|---|---|---|
| API | 校验参数 | 校验 schema、选后端 |
| Scheduler | —— | 异步编译 grammar、每步填 bitmask、推进 FSM |
| KV Cache | —— | —— |
| ModelRunner / Sampler | 参数、历史按槽位存；每行按映射取 | GPU 上按行打掩码 |
| 多卡 | TP 默认每 rank 各自采样；PP 末 stage 采样 | `GrammarOutput` 广播给所有 worker |
| PD 分离 | 参数随请求交接 | P、D 各编译一次，都落在 TTFT 上 |

<aside class="notes" markdown="1">
原文：[/output-shapes-sampling-and-structured-output.html#4-各模块要做什么](/output-shapes-sampling-and-structured-output.html#4-各模块要做什么)。KV Cache 一行是空的，这本身就是结论：输出的变化不影响状态怎么存，不同参数、不同 grammar 产生的都是普通 token，KV 与 prefix cache 不需要多一个键（对比《请求形态的扩展》：LoRA 和多模态都要往 block hash 里加 `extra_keys`）。代价：采样参数几乎为零，值得算的是 penalties 的计数表（每槽位 501 KiB，1024 个槽位 501 MiB，没人用也占）；结构化输出几乎全在 CPU 与 TTFT——编译、每步填 bitmask、FSM 推进，GPU 只有一个掩码 kernel。batch=64 全开 JSON：每步 H2D 64 × 16 KB = 1 MB。
</aside>

<!-- v -->

### 固定槽位：batch 的行变了，状态不搬

![请求增删时槽位不动，只有行到槽位的映射变化](/img/in-post/output-shapes-request-slots.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文：[/output-shapes-sampling-and-structured-output.html#1-固定槽位状态不跟着-batch-的行走](/output-shapes-sampling-and-structured-output.html#1-固定槽位状态不跟着-batch-的行走)。B、D、F 结束，槽位 4、2、0 依次还回空闲列表；G 拿到最后还回的 0，参数重写、计数清零。A、C、E 换了行号，槽位没变。这一步只上传映射 [5, 3, 1, 0]。自定义处理器的 `add_request()` 在参数没设时也要写默认值，否则会用上上一个请求的参数。
</aside>

<!-- v -->

### Sampler 流水线：整批走同一条，不拆 greedy

![Sampler 的流水线：batch 2 行、词表 6 个 token 逐段处理](/img/in-post/output-shapes-sampling-and-structured-output-sampler-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /output-shapes-sampling-and-structured-output.html 第二章第 2 节，原文里这张图可以逐步播放。r0 greedy、`logit_bias` 给 t3 加 1.5：1 + 1.5 = 2.5 超过 t1 的 2，greedy 从 t1 变成 t3。r1 的 t2 扣 presence 0.5：2.4 → 1.9；温度 0.8 后 top-k = 3 砍掉 t1、t4、t5，top-p = 0.9 再砍 t3（t0 + t2 已到 0.926）；加上 Gumbel 噪声后 t2 是 3.11，超过 t0 的 2.70，抽到 t2。r0 温度为 0，不缩放也不加噪声，取最大就是 t3，得到 [3, 2]。logprobs 默认从原始 logits 上取。
</aside>

<!-- v -->

### 异步调度：掩码要等上一步的 token 回来

![异步调度下三种情况的时间线：没有结构化请求、掩码填得完、掩码填不完](/img/in-post/output-shapes-async-bitmask-timeline.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文：[/output-shapes-sampling-and-structured-output.html#14-异步调度默认等上一步的-token-回来才能填](/output-shapes-sampling-and-structured-output.html#14-异步调度默认等上一步的-token-回来才能填)。forward 照常先发，采样推迟：取回上一步的 token、推进 FSM、填掩码，再发 `sample_tokens`。推迟的是整批，64 个请求里 1 个要 JSON，另外 63 个也一起等。
</aside>

<!-- v -->

### 投机解码下：每个 draft 位置一行 bitmask

![投机解码下沿 draft 逐行填 bitmask、rollback、再按实际输出推进](/img/in-post/output-shapes-sampling-and-structured-output-spec-bitmask-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /output-shapes-sampling-and-structured-output.html 第五章第 2 节，原文里这张图可以逐步播放。grammar `{"n": <整数>}`，已输出 `{"n":`，draft [4, 2, }]：按 S0 填 row 0（只允许数字），`accept_tokens` 假设推进到 S1、S2 填 row 1、row 2（数字和 }），推进到 S3 填 bonus 行（只允许 EOS），然后 `rollback(3)`。GPU 上接受 4、2，拒绝 }，recovered token 按 row 2 采到 7；调度器 num_accepted = 2、num_rejected = 1，`accept_tokens([4, 2, 7])` 推进到 `{"n":427`。
</aside>

<!-- v -->

### 多卡与 PD 下：谁采样、grammar 在哪编译

- **TP**：默认 logits all-gather 到每个 rank，各自采样、结果相同，只有 `output_rank` 回复<br/>`enable_batch_sharded_sampling`：请求分给各 rank，每个 rank 只采自己那几个
- **PP**：只有末 stage 采样，再把采出的 token 广播给其他 stage
- **DP**：每个 DP rank 自己的调度器编译 grammar，同一 schema 打到 4 个 rank 编译 4 次
- **PD**：P、D 两侧各编译一次 grammar；D 上编译排在 KV 拉取之前，串行

<aside class="notes" markdown="1">
原文：[/output-shapes-sampling-and-structured-output.html#六多卡与-pd-分离](/output-shapes-sampling-and-structured-output.html#六多卡与-pd-分离)。TP：`lm_head` 按词表切，`Platform.use_all_gather()` 默认 True，CUDA 平台每个 rank 都得到完整 `[num_tokens, V]`；`sample_tokens(grammar_output)` 经共享内存一次广播；各 rank 自己采是为了让下一步输入直接留在本 rank 的 GPU 上，省一次广播，前提是各 rank 的 seed 相同。例子 batch=64、TP=8：完整 bf16 logits 约 16.4 MB，默认每个 rank 收 14.4 MB、采 64 个请求；按请求分时收 1.8 MB、采 8 个。`external_launcher` 下每个 TP rank 一个调度器，异步编译会让各 rank 状态转换时刻不同而死锁，所以改同步编译。PD（NIXL toy proxy）：P 收到 `max_tokens=1` 的请求，同样等 grammar 就绪才调度、用掩码采出一个会被丢弃的 token；P 上的编译落在 $$Q_P$$，D 上的串在 $$T_{\text{handoff}}$$ 前。缓解：xgrammar 缓存让重复 schema 几乎免费；proxy 可在发往 P 的请求里去掉结构化输出参数。
</aside>

---

## 14 · 模型形态的扩展：变化落在哪一层

**模型变化按「算什么 / 状态长什么样 / 怎么算」落到模型层、运行时层、算子层**

| 模型变化 | 模型层 | 运行时层 | 算子层 |
|---|---|---|---|
| 激活、归一化 | 组合公共层 | 不动 | 缺算子时加 `CustomOp` |
| MLA | MLA attention 层 | `MLAAttentionSpec` | MLA 专用后端 |
| Mamba / 混合 | `IsHybrid` 声明 | `MambaSpec` 定长状态 | Mamba 算子 |
| MoE | 路由器 + `FusedMoEFactory` | EP 组、EPLB | fused MoE、All-to-All |
| MTP | `DeepSeekMTP` 类 | 回退 `num_computed_tokens` | `RejectionSampler` |
| 新量化 | 不改 | 只有 KV 量化要改 | `LinearMethodBase` 子类 |

<aside class="notes" markdown="1">
原文：[/model-shapes-registration-kv-specs-and-kernels.html#2-一处差异穿过哪几层](/model-shapes-registration-kv-specs-and-kernels.html#2-一处差异穿过哪几层)。四种外部变化里的第三种，进入部署级变化：模型在实例启动时就定下，引擎要在接口层把它隔离。表从上往下越来越贵：第一行停在模型层；MLA、Mamba 改了"状态长什么样"，调度器算显存的方式跟着变；MoE、MTP 改了"一步怎么执行"，牵动并行和调度。MTP 不是事务式回滚：被拒位置的 KV 留在原地，下一步覆盖；MoE 也不往 `SchedulerOutput` 加字段。《请求形态的扩展》用到的 `SupportsLoRA` / `SupportsMultiModal` 就是这里的能力声明，在两个时间点检查：启动时注册表在子进程里查类、写进 `_ModelInfo`（不支持 PP 却开 PP 启动即报错），Worker 加载后对实例做 `isinstance`（要不要包 LoRA 层、挂 EPLB）。
</aside>

<!-- v -->

### 接入链路：主进程只解析配置，Worker 才建模型

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：一个模型从 checkpoint 到第一次 forward：主进程只解析配置，Worker 进程才 import 模型、建结构、装权重
flowchart TB
    subgraph P1["引擎主进程：不 import 模型文件"]
        direction LR
        CFG["<b>ModelConfig</b><br/>读 config.json 与命令行"]
        INS["<b>inspect_model_cls</b><br/>子进程里做 Protocol 检查"]
        INFO["<b>_ModelInfo 能力位</b><br/>不支持 PP 却开 PP → 启动即报错"]
        CFG --> INS --> INFO
    end
    subgraph P2["每个 Worker 进程：建模型、装权重"]
        direction LR
        INIT["<b>initialize_model</b><br/>import 专用实现，或走 Transformers backend"]
        LW["<b>load_weights</b><br/>AutoWeightsLoader + WeightsMapper"]
        WRAP["<b>按能力包装</b><br/>isinstance：LoRA、EPLB、CUDA Graph"]
        SPEC["<b>get_kv_cache_layer_configs</b><br/>逐层收集 KV 规格"]
        INIT --> LW --> WRAP --> SPEC
    end
    P1 --> P2
```

<aside class="notes" markdown="1">
原文：[/model-shapes-registration-kv-specs-and-kernels.html#三模型层找到模型类装进权重](/model-shapes-registration-kv-specs-and-kernels.html#三模型层找到模型类装进权重)，原图每个方框还列了字段，这里只留方框标题与一句话。Worker 里在 `initialize_model` 之前是 `GPUModelRunner.load_model` → `get_model_loader`，`load_weights` 之后有加载后处理（`track_weights_loading`、`process_weights_after_loading`）。主进程按 `architectures` 查注册表，`_ModelInfo` 按源码 hash 缓存，未命中才在子进程里 import 模型类做 Protocol 检查；Worker 里 `resolve_model_cls` 才真正 import 模型文件，`load_weights` 经 `AutoWeightsLoader` + `WeightsMapper` 改名，每个参数的 `weight_loader` 切出本 rank 的一片；有参数没被加载就报错。新模型的验收阶梯 10 级，每级只加一个变量。
</aside>

<!-- v -->

### Transformers backend：接新模型先试它

![Transformers backend 把 Llama 的部件换成 vLLM 的部件](/img/in-post/model-shapes-transformers-backend.svg){: style="max-height: 400px"}

**结构用 Transformers 的，线性层、归一化和 attention 换成 vLLM 的；接得住就不用写模型文件。**

<aside class="notes" markdown="1">
原文：[/model-shapes-registration-kv-specs-and-kernels.html#1-找到模型类](/model-shapes-registration-kv-specs-and-kernels.html#1-找到模型类)。模型实现有三种来源：专用实现、按硬件分目录的实现、Transformers backend。v0.35.0 里 Llama 已经走 Transformers backend。接入新模型时先跑 `vllm serve`，不行再写模型文件并注册。
</aside>

<!-- v -->

### MLA：状态表示变了，运行时层最贵

![模型形态扩展中的 KV Cache 与 latent 表示变化](/img/in-post/model-shapes-kv-vs-latent.svg){: style="max-height: 400px"}

**MLA 每 token 存 512 维 latent + 64 维 RoPE key，`get_num_kv_heads()` 返回 1。**

<aside class="notes" markdown="1">
原文：[/model-shapes-registration-kv-specs-and-kernels.html#1-mla缓存里存的东西变了](/model-shapes-registration-kv-specs-and-kernels.html#1-mla缓存里存的东西变了)。MLA 落在三层：模型层的 `DeepseekV2MLAAttention` + `MultiHeadLatentAttentionWrapper`，运行时层的 `MLAAttentionSpec`（1 个"头" × 576 维），算子层的一族 MLA 后端，prefill、decode 两条计算路径。
</aside>

<!-- v -->

### DeepSeek V4：几个 token 合存一格，Scheduler 仍不用改

![DeepSeek V4 的几种缓存怎样写：位置 1019 在滑窗里写一格，在 CSA 层凑满一组写第 254 格，在 HCA 层不写](/img/in-post/model-shapes-registration-kv-specs-and-kernels-v4-slots.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文：[/model-shapes-registration-kv-specs-and-kernels.html#5-deepseek-v4同样三层又改了什么](/model-shapes-registration-kv-specs-and-kernels.html#5-deepseek-v4同样三层又改了什么)。V4-Flash 共 43 层：2 层只有滑窗，21 层 CSA（4 个 token 一格），20 层 HCA（128 个 token 一格）。规格沿用 `MLAAttentionSpec`，加一个 `tokens_per_state`，一层声明几种缓存。随上下文增长的部分每 token 约 3,850 字节，V3 是 70,272。block 大小固定 256，前缀命中也按 256 对齐。模型层按硬件分目录，算子层多了压缩、挑选两类 kernel。
</aside>

---

## 15 · 硬件形态的扩展：Platform 是边界，不是万能胶

**核心依赖抽象能力而非具体芯片；OOT 靠主仓库的稳定契约**

![Platform 按硬件与能力派发 Attention Backend、Worker 与算子实现](/img/in-post/hardware-abstraction-platform-dispatch.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/hardware-shapes-platform-and-plugins.html](/hardware-shapes-platform-and-plugins.html)。四种外部变化的最后一种：输入、输出、模型都还是软件侧的变化，硬件也是部署级、实例启动时定下。一次请求路径上碰到芯片的只有三处：设备（`torch.cuda`）、kernel（CUDA 实现）、通信（NCCL），默认都按 CUDA 写；Engine、Scheduler、KV Cache Manager 不关心设备。`current_platform` 在每个进程第一次访问时探测内置平台和插件，插件优先；之后 Worker 和通信靠返回类名换掉，kernel 靠 Attention Backend 选择、`import_kernels()`、`CustomOp` 和模型的平台目录分派。Platform 是硬件能力中心，不是所有底层组件的唯一父类。插件经 entry point 注册，主仓库缺扩展点的地方只能打补丁：vllm-ascend v0.35.0rc1 有 52 个补丁文件。验收：v0.35.0 的 `v1/core/` 只剩 2 行平台判断。
</aside>

<!-- v -->

### 每个进程各认一次平台，只有类名在进程间传

![昇腾机器、两张卡时的四个进程各有一份 current_platform，worker_cls 跟着 config 传到 Worker](/img/in-post/hardware-shapes-platform-and-plugins-processes.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
原文：[/hardware-shapes-platform-and-plugins.html#2-每个进程各解析一次](/hardware-shapes-platform-and-plugins.html#2-每个进程各解析一次)。API Server 的那一份回答配置问题，填好 `worker_cls`；Worker 的那一份才用在设备上，选通信实现和 attention 后端。两边环境要一致，某个 Worker 少装了插件，认出的平台就不对。除了昇腾，Gaudi、Trainium、TPU、Apple Silicon、昆仑芯、摩尔线程等也用同一个 entry point 接入，插件通常比 vLLM 晚几个版本。
</aside>

---

## 16 · 线上调优：先看碰到了哪道限制

**四道限制同时起作用，先碰到哪一道，就停在哪一道**

![一个请求碰到的四道限制，以及管每道限制的参数](/img/in-post/tuning-from-symptoms-to-parameters-limits.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文：[/tuning-from-symptoms-to-parameters.html#二一个请求会碰到四道限制](/tuning-from-symptoms-to-parameters.html#二一个请求会碰到四道限制)。入口：`max_num_queued_reqs`、`max_num_queued_tokens`，默认不限。名额：`max_num_seqs`，H100 默认 1024。每步预算：`max_num_batched_tokens`，H100 在线默认 8192。KV 池：`kv_cache_dtype`、`max_model_len`、`watermark`。去调一道没碰到的限制，什么都不会变。
</aside>

<!-- v -->

### TTFT 变差：先拆成排队和读 prompt

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 10, "rankSpacing": 36, "padding": 10}}}%%
%% 图：TTFT 变差时的排查顺序与第一个要试的参数
flowchart LR
    S{"TTFT 变差"}
    S --> T{"queue_time 与 prefill_time<br/>谁占大头？"}
    T -->|queue_time| Q{"waiting_by_reason<br/>与 KV 用量、running 数"}
    Q -->|"capacity，KV 用量 ≈ 1"| Q1["<b>KV 池不够</b><br/>kv_cache_dtype=fp8 或扩副本"]
    Q -->|"capacity，running = max_num_seqs"| Q2["<b>并发上限</b><br/>max_num_seqs ↑（先看 TPOT 余量）"]
    Q -->|"capacity，KV 与 running 都有余量"| Q4["<b>预算被长 prompt 吃光</b><br/>long_prefill_token_threshold"]
    T -->|prefill_time| P{"前缀命中率下降了？"}
    P -->|是| P1["<b>前缀没复用上</b><br/>固定前缀、KV 容量 ↑"]
    P -->|否| P2["<b>prefill 算量本身</b><br/>预算 ↑、TP ↑、PD 分离"]
```

**TTFT 先拆排队与 prefill：排队长是容量或预算，prefill 长是算得多或算得慢。**

<aside class="notes" markdown="1">
原文：[/tuning-from-symptoms-to-parameters.html#1-排查图先拆开再碰参数](/tuning-from-symptoms-to-parameters.html#1-排查图先拆开再碰参数)。排队长，说明请求还没开始算，卡在某道限制上；读 prompt 长，说明已经在算，只是要算的多或者算得慢。原文是一张图，这里按 TTFT、ITL 拆成两页。原文还有一个例子：TTFT 的 P99 从 0.8 秒涨到 3 秒，排队变长、KV 用量 0.97、请求数离上限还远，所以是 KV 池；再算平均每个请求占多少 token，发现每个请求长了 40%。
</aside>

<!-- v -->

### ITL / TPOT：先分均值和 P99

```mermaid
%% 图：ITL / TPOT 变差时的排查顺序与第一个要试的参数
flowchart LR
    S{"ITL / TPOT 变差"}
    S --> I{"均值高，还是只有 P99 高？"}
    I -->|均值| I1["<b>每步太重</b><br/>max_num_seqs ↓<br/>KV fp8、TP ↑"]
    I -->|P99| R{"抢占速率 > 0？"}
    R -->|是| R1["<b>重算式抢占</b><br/>KV 容量 ↑、watermark"]
    R -->|否| R2["<b>大 prefill 块混进 decode 步</b><br/>max_num_batched_tokens ↓<br/>或 PD 分离"]
```

**均值高是每步都重，只有 P99 高是个别步突然变重。**

<aside class="notes" markdown="1">
原文同上。均值高：请求多、上下文长，每步读的 KV 多。只有 P99 高：先看抢占次数。有抢占就是退出后重算，扩大 KV 池或设 `--watermark 0.01–0.05`；没有抢占，就是大段 prompt 和生成进了同一步，调小 `max_num_batched_tokens` 或做 PD 分离。
</aside>

<!-- v -->

### 预算调大 4 倍：吞吐多 2%，卡顿变成 3.9 倍

![两种 token 预算下，4 个新 prompt 怎样分到各步](/img/in-post/tuning-from-symptoms-to-parameters-token-budget.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[/tuning-from-symptoms-to-parameters.html#1-token-预算吞吐换卡顿](/tuning-from-symptoms-to-parameters.html#1-token-预算吞吐换卡顿)。64 个请求在生成，同时来了 4 个 2050 token 的 prompt。预算 2048：最长一次卡顿 95 ms；预算 8192：372 ms。如果一直有 prompt 在排队，Total 从 21.5k 涨到 22.0k tok/s，Output 从约 670 降到约 170。聊天类服务按 ITL 上限反推预算。
</aside>

<!-- v -->

### 名额：默认值不会替你守住延迟目标

| 一步里的请求数 | TPOT，命中前缀 | TPOT，没命中 | Output Tokens/s（命中） |
|---:|---:|---:|---:|
| 64 | 10.9 ms | 29.5 ms | 5.9k |
| 128 | 13.5 ms | 51.0 ms | 9.5k |
| 256 | 19.1 ms | 94.8 ms | 13.4k |
| 512 | 31.5 ms | 184 ms | 16.3k |

**目标 15 ms：命中前缀约 162 个，没命中只有 20 个**

<aside class="notes" markdown="1">
原文：[/tuning-from-symptoms-to-parameters.html#2-名额吞吐换每个字的速度](/tuning-from-symptoms-to-parameters.html#2-名额吞吐换每个字的速度)。Llama-3-70B、8×H100、TP=8。`max_num_seqs` 默认 1024，这个例子碰不到：约 550 个请求就装满每张卡 50 GiB 的 KV 池，那时 TPOT 约 33 ms。走一个请求就进一个，新请求要在这些步里读 prompt，命中前缀读 66 个，没命中读 2050 个。KV 用 fp8，命中时的名额从 162 变成约 210；代价在精度，要用自己的评测集确认。
</aside>

<!-- v -->

### 长 prompt 慢 4%，短问题从 1.5 秒降到 0.2 秒

![长 prompt 与短问题怎样分每一步的预算](/img/in-post/tuning-from-symptoms-to-parameters-long-prompt.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[/tuning-from-symptoms-to-parameters.html#3-长-prompt让它慢一点短的快很多](/tuning-from-symptoms-to-parameters.html#3-长-prompt让它慢一点短的快很多)。预算 8192，32768 token 的长文档先到，200 token 的短问题后到。`long_prefill_token_threshold` 设为 2048：长 prompt 从 1.51 秒变成 1.58 秒，正在生成的请求卡顿从 372 ms 降到约 100 ms。
</aside>

<!-- v -->

### 上线以后看什么：九个面板

| 面板 | 看什么 |
|---|---|
| 1 流量 | 负载有没有变，`abort` 有没有变多 |
| 2 首字延迟 | TTFT 上涨时，是不是排队在涨 |
| 3 出字速度 | ITL 的 P99 和 P50 有没有拉开 |
| 4 队列 | 等待数是不是一直不为 0 |
| 5 KV 池 | 用量接近 1，而且一直有抢占 |
| 6 前缀命中率 | 有没有突然下降 |
| 7 请求和每步的大小 | 有没有新出现的超长请求 |
| 8 入口 | 拒绝的请求有没有变多 |
| 9 效率（选看） | MFU 和带宽利用率有没有一起下降 |

<aside class="notes" markdown="1">
原文：[/tuning-from-symptoms-to-parameters.html#五上线以后看什么](/tuning-from-symptoms-to-parameters.html#五上线以后看什么)。服务端和 `vllm bench` 差四处：TTFT 不含网络；ITL 每步记一次，投机一步出 3 个 token 也只记一次；排队只算第一次；服务端没有 Goodput，要在网关或请求日志里逐个请求算。五条告警：延迟超标、容量不足、反复抢占、前缀命中率骤降、请求出错。KV 用量 95% 本身不该告警。面板 9 要加 `--enable-mfu-metrics`，数字是按模型结构估算的：生成为主时带宽约七成、MFU 约一成，是正常的；两个都低，才说明 GPU 没吃饱。
</aside>

---

## 17 · vLLM 与 SGLang：同一请求，两种状态组织

| 维度 | vLLM v0.35.0 | SGLang v1.0.1 |
|---|---|---|
| 出发点 | PagedAttention：显存碎片 → block | RadixAttention：前缀复用 → 树 |
| 调度 | 一个调度器，token 预算，无阶段 | 每 rank 一份调度器，prefill 优先 |
| KV | block hash 表（默认 64 token 一个 block）、`block_table` | 基数树（按 token）、`req_to_token` |
| 进程 | SchedulerOutput 跨进程到 WorkerProc | Scheduler 与 ModelRunner 同进程 |

**一句话：vLLM 是“一个调度器 + block”，SGLang 是“N 个相同调度器 + 树”。**

<aside class="notes" markdown="1">
原文：[/vllm-vs-sglang.html](/vllm-vs-sglang.html)。两边功能面已重叠；结构差异来自状态归属与最初要解决的问题，而非单一 benchmark 排名。差异分三类：出发点（block vs 树、一份 vs N 份调度器）和定位（网关在不在仓库里）留了下来，时间差（模型清单、投机解码与异步调度能否同用、jump-forward）几个月里就消失了。版本以正文标注的 vLLM v0.35.0 与 SGLang v1.0.1 为准。
</aside>

<!-- v -->

### SGLang：槽、`req_to_token` 与基数树

![SGLang 的 token 槽、req_to_token 与基数树：插入、命中切节点、解锁、驱逐](/img/in-post/vllm-vs-sglang-radix-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /vllm-vs-sglang.html 五.2，原文里这张图可以逐步播放。page_size = 1、12 个槽：r1 = a b c d e 未命中，分到槽 1–5 和第 4 行，prefill 后插进树（lock_ref 1）；r2 = a b c x y 命中 3 个，`_split_node` 切成 a b c 与 d e，上锁让 a b c 的 lock_ref 变 2，只为 x y 要槽 6、7，第 3 行前 3 列抄槽 1–3；r1 结束，d e 的 lock_ref 降到 0；r3 = p q r s t u 要 6 个槽、空闲只有 5 个，驱逐唯一的无锁叶子 d e，槽 4、5 接到空闲列表尾部，r3 分到槽 8–12 和 4，复用第 4 行。
</aside>

<!-- v -->

### KV 不够时：vLLM 抢占，SGLang 撤回

![12 个请求占满 KV 池：vLLM 弹出最晚来的 r12，SGLang 撤回输入最长、生成最少的 r11，并把 ratio 重新估计成 0.60](/img/in-post/vllm-vs-sglang-preempt-vs-retract.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文：[/vllm-vs-sglang.html#3-抢占-vs-撤回](/vllm-vs-sglang.html#3-抢占-vs-撤回)。vLLM 分不到 block 时从 `running` 尾部弹一个再试；SGLang 组 batch 前先检查整批，按「输出短、输入长的先退」排序，退到够用为止，并重新估计 `new_token_ratio`，下一次少收几个。
</aside>

<!-- v -->

### CPU / GPU 重叠：上一轮的 token 怎么进下一轮

![SGLang overlap scheduler 与 vLLM async_scheduling 的三轮时间线](/img/in-post/vllm-vs-sglang-overlap-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /vllm-vs-sglang.html 四.4，原文里这张图可以逐步播放。SGLang：GPU 跑第 N 轮时 CPU 处理第 N−1 轮结果、组第 N+1 轮，下一轮 `input_ids` 留空；采出的 token 按 `req_pool_idx` 写进 `FutureMap.output_tokens_buf`，下一轮 forward 入口取 `output_tokens_buf[batch.req_pool_indices]`。vLLM：调度器排第 2 步时第 1 步结果还没回来，`num_output_placeholders` 1 → 2；worker 按请求的 slot 从 GPU 上的 `last_sampled_tokens` 取出 token，拼进 `input_ids`，结果回到调度器后占位减为 1。
</aside>

---

## 18 · 下一站：从推理引擎到 AI Serving OS

**管理的对象从一个个请求，变成长期运行的任务**

![从模型执行器到 AI Serving OS 的四个阶段](/img/in-post/from-inference-engine-to-ai-serving-os-four-stages.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/from-inference-engine-to-ai-serving-os.html](/from-inference-engine-to-ai-serving-os.html)。一个 Agent 任务很像一个进程：算一段、等工具、再回来，有自己的状态，要和别的任务抢资源。今天处在第三阶段，第四阶段刚起步。
</aside>

<!-- v -->

### 操作系统的四项职责，今天做到了哪

| 职责 | 今天 | 还差 |
|---|---|---|
| 分配计算资源 | 分池、按负载扩缩、仿真搜索配置 | 上线后自动重配 |
| 管理内存（KV） | 分页、换出；KV hints 的租约 | 副本的全局放置 |
| 调度与隔离 | 按命中、负载、预测延迟选实例 | 按任务调度、按用量隔离 |
| 故障恢复与迁移 | 实例内重算；换实例接着写 | 默认都不开 |

<aside class="notes" markdown="1">
还差三处：统一的任务对象、全局的状态管理、通用的接口。多租户按 token 分：一个 4 万输入、1000 输出的请求，用量是 1000 输入、300 输出的约 26 倍。
</aside>

<!-- v -->

### 每一层今天由谁做

![AI Serving OS 的七层，以及每层今天由谁做](/img/in-post/from-inference-engine-to-ai-serving-os-layers.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
vLLM 引擎相当于单机内核；集群层由 vLLM 组织另开的项目（vLLM Router、AIBrix 等）或 llm-d、Dynamo 承担。引擎和上层之间有五个接口：KV 事件、KV 传输参数、KV hints、指标、故障恢复 API。
</aside>

---

## 同一个请求的五笔账

![同一个请求在五篇里的五笔账](/img/in-post/deep-dive-into-vllm-series-recap-five-accounts.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
系列总结第三章第 1 节：[/deep-dive-into-vllm-series-recap-and-self-test.html#1-一个请求的五笔账](/deep-dive-into-vllm-series-recap-and-self-test.html#1-一个请求的五笔账)。改一笔常会动另一笔：一步放更多请求省时间、涨显存；拆成 PD 去掉干扰、多一次交接。一步的请求 1 → 64 → 256，时间 8.3 → 10.7 → 18.2 ms，每秒产出约 120 → 6000 → 14100 token。
</aside>

---

## 两条判断贯穿十八篇

- **KV 是大多数约束的源头**：并发上限、抢占、前缀复用、Decode 带宽与 PD 交接。
- **调度单位是 token**：budget、chunk、投机 lookahead 与 encoder 预算都围绕 token 推进。

<aside class="notes" markdown="1">
系列总结：[/deep-dive-into-vllm-series-recap-and-self-test.html](/deep-dive-into-vllm-series-recap-and-self-test.html)。《系列总结与通关自测》回顾十八篇正文并提供通关自测。
</aside>

---

## 每个对象活多久：四档

| 活多久 | 有哪些对象 |
|---|---|
| **整个实例** | 权重分片、KV 池、CUDA Graph 与它的固定输入 buffer、adapter 槽位、平台对象 |
| **跨请求** | 前缀哈希表、编译好的 grammar、encoder 的输出、CPU 和磁盘上的 KV 副本 |
| **整个请求** | 请求对象与它在执行侧的镜像、输出解析器的流式状态 |
| **一步** | 调度结果、token 预算、结构化输出的掩码 |

**两个例外：KV block 按请求分配、住在实例级的池子里；PD 分离的源 block 由对端决定何时释放。**

<aside class="notes" markdown="1">
系列总结第三章第 2 节的全系列对象总表：[/deep-dive-into-vllm-series-recap-and-self-test.html#2-全系列的对象总表谁创建活在哪一侧活多久谁能看见](/deep-dive-into-vllm-series-recap-and-self-test.html#2-全系列的对象总表谁创建活在哪一侧活多久谁能看见)，共 15 行，每行写明谁创建、活在哪一侧、活多久、谁能看见。另外两条结论：显存里长期住着权重、KV 池、CUDA Graph、adapter 槽位，再给中间激活留空间，它们互相挤占，KV 池拿到的是剩下的；分页、复用、淘汰、抢占不搬动显存里的 KV 张量，真正搬数据的是 PD 分离的跨实例传输，和 KV 分层里显存与 CPU 之间的拷贝。
</aside>

---

## 常见误区

- “最大 batch 就是目标”——目标是在 SLO 下的 Goodput。
- “TTFT 等于 Prefill 时间”——TTFT 包含排队。
- “Prefix Cache 按 token 复用”——复用单位是完整 block。
- “CUDA Graph 把 forward 融成超级 kernel”——它重放 kernel 序列，主要减少 launch 开销。
- “投机解码总能加速”——batch 与 draft 负载可能抵消验证收益。
- “图片贵在 encoder”——持续驻留的图片 KV 更大。
{: .fragments}

<aside class="notes" markdown="1">
对应原文：[/how-to-measure-llm-serving.html](/how-to-measure-llm-serving.html)、[/kv-cache-memory-core.html](/kv-cache-memory-core.html)、[/gpu-execution-kernels-and-graphs.html](/gpu-execution-kernels-and-graphs.html)、[/request-shapes-multi-lora-and-multimodal.html](/request-shapes-multi-lora-and-multimodal.html)。
</aside>

---

## 下一步

- **系列总结**：[《系列总结与通关自测》](/deep-dive-into-vllm-series-recap-and-self-test.html)
- **往下**：《GPU Kernel 工程》与《通信与互联》——继续看 FlashAttention、PagedAttention、All-Reduce 与 KV 传输。
- **往旁**：《扩散模型推理 Infra》与《RL 后训练 Infra》——比较另一种 Serving 工作负载及训练中的推理引擎。
- **回看总纲**：[/deep-dive-into-vllm.html](/deep-dive-into-vllm.html)

<aside class="notes" markdown="1">
正文是 01–18；系列总结与自测是 19。所有结论与数字以对应正文为准。
</aside>
