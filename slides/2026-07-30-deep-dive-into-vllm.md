---
layout: slides
title: "大模型推理系统揭秘：从 vLLM 看 LLM Serving 核心技术"
subtitle: "系列精华 · 十八篇正文逐篇看图，第十九篇总结与自测"
permalink: /slides/deep-dive-into-vllm.html
series: deep-dive-into-vllm
date: 2026-07-30 23:30:00 +0800
author: arganzheng
description: "大模型推理系统揭秘系列分享：从 Serving 难点与指标，到调度、KV、GPU、多卡、PD、KV 分层、模型与请求适配、硬件抽象、未来架构、源码里的请求路径和 SGLang 对照。"
theme: white
transition: slide
---

## 大模型推理系统揭秘

### 从动态请求到推理操作系统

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

### 版本：六篇用 v0.35.0，其余 v0.27.1

| 两个版本之间的变化 | 涉及 |
|---|---|
| 旧的 `gpu_model_runner.py` 删除，执行代码都在 `vllm/v1/worker/gpu/` | 03 · 07 · 13 |
| 占着 KV 块的等待请求单独排队、优先调度 | 05 · 10 |
| 前缀哈希默认有固定的起始值，多实例算出同样的键 | 06 · 11 |
| ≥160 GB 显存的卡在线服务默认 `max_num_batched_tokens` 16384；H100 仍是 8192 | 05 · 14 |
| KV 池按预热后实测剩余的显存来定，`gpu_memory_utilization` 默认 1.0（NVIDIA 卡） | 06 · 14 |

<aside class="notes" markdown="1">
01、02、04、08、11、14 用 vLLM v0.35.0（2026-12-07），其余各篇用 v0.27.1（2026-08-11）。分层架构（API Server → AsyncLLM → EngineCore → Executor → Worker）与进程间通信不变，变化集中在执行侧。完整说明见总纲「版本与硬件基线」：[/deep-dive-into-vllm.html#版本与硬件基线](/deep-dive-into-vllm.html#版本与硬件基线)。
</aside>

---

## 全景：一个问题被不断放大

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    subgraph S1["从一个实例到多个实例"]
        direction LR
        A["<b>一、问题与全景</b><br/>01 难在哪<br/>02 怎样衡量<br/>03 鸟瞰 vLLM"] --> B["<b>二、一个实例之内</b><br/>04 从 messages 到 token<br/>05 Scheduler<br/>06 KV Cache<br/>07 GPU 执行<br/>08 从 token 到响应"] --> C["<b>三、往外扩</b><br/>09 Multi-GPU<br/>10 PD 分离<br/>11 KV 分层与共享"]
    end
    subgraph S2["变化、调优与对照"]
        direction LR
        D["<b>四、请求在变</b><br/>12 LoRA 与多模态<br/>13 采样与结构化输出"] --> E["<b>五、把它调好</b><br/>14 线上调优"] --> H["<b>六、模型与硬件在变</b><br/>15 模型适配<br/>16 硬件解耦"] --> F["<b>七、更大的范围</b><br/>17 对照 SGLang<br/>18 下一站"]
    end
    S1 --> S2
```

<!-- v -->

### 5 个请求走完一步

![5 个请求、7 个 token 从调度到返回，走完一步](/img/in-post/deep-dive-into-vllm-one-step.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
原文：[/deep-dive-into-vllm.html#核心三篇怎样配合5-个请求走完一步](/deep-dive-into-vllm.html#核心三篇怎样配合5-个请求走完一步)。R0 刚进来，prompt 3 个 token；R1–R4 在生成，各 1 个。块 4 格（vLLM v0.35.0 默认 64）。R1 占块 3 和块 1，不相邻；它的新 token 在位置 6，是第 2 块的第 3 格，写到 1 × 4 + 2 = 6。R0 的前两个 token 只留下 KV，不采样。
</aside>

<!-- v -->

### 一个实例里住着什么

![一个 vLLM 实例里的对象：按所在进程和显存摆放，颜色表示活多久](/img/in-post/deep-dive-into-vllm-instance-objects.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文：[/deep-dive-into-vllm.html#一个实例里住着什么](/deep-dive-into-vllm.html#一个实例里住着什么)。块池活到实例关闭，块借给请求；调度结果只活一步；调度器和 Worker 靠整数块号对上。
</aside>

<!-- v -->

### 单机段与变化段的分界：改不改输出

| 机制 | 输出分布 | 归属 |
|---|---|---|
| 投机解码 | 不变（拒绝采样保证无损） | 07 执行效率 |
| 采样参数、结构化输出 | 改变「输出什么」 | 13 输出在变 |
| multi-LoRA、多模态 | 每个请求带进来的东西不同 | 12 请求形态的扩展 |

**变化段按粒度排：请求级（输入、输出，同一 batch 逐请求不同）→ 部署级（模型、硬件，实例启动时定下）。**

<aside class="notes" markdown="1">
01 [/why-llm-serving-is-hard.html](/why-llm-serving-is-hard.html)；02 [/how-to-measure-llm-serving.html](/how-to-measure-llm-serving.html)；03 [/vllm-request-lifecycle-overview.html](/vllm-request-lifecycle-overview.html)；04 [/messages-to-tokens-chat-template.html](/messages-to-tokens-chat-template.html)；05 [/scheduler-batch-and-fairness.html](/scheduler-batch-and-fairness.html)；06 [/kv-cache-memory-core.html](/kv-cache-memory-core.html)；07 [/gpu-execution-kernels-and-graphs.html](/gpu-execution-kernels-and-graphs.html)；08 [/tokens-to-response-output-parsing.html](/tokens-to-response-output-parsing.html)；09 [/multi-gpu-scaling-strategies.html](/multi-gpu-scaling-strategies.html)；10 [/prefill-decode-disaggregation.html](/prefill-decode-disaggregation.html)；11 [/tiered-and-shared-kv-cache.html](/tiered-and-shared-kv-cache.html)；12 [/request-shapes-multi-lora-and-multimodal.html](/request-shapes-multi-lora-and-multimodal.html)；13 [/output-changes-sampling-and-structured-output.html](/output-changes-sampling-and-structured-output.html)；14 [/tuning-from-symptoms-to-parameters.html](/tuning-from-symptoms-to-parameters.html)；15 [/model-adaptation-architecture.html](/model-adaptation-architecture.html)；16 [/hardware-abstraction-and-portability.html](/hardware-abstraction-and-portability.html)；17 [/vllm-vs-sglang.html](/vllm-vs-sglang.html)；18 [/future-of-serving-infra.html](/future-of-serving-infra.html)。系列总结：[/deep-dive-into-vllm-series-recap-and-self-test.html](/deep-dive-into-vllm-series-recap-and-self-test.html)。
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
原文：[/why-llm-serving-is-hard.html#五必须一起算又不能无限加](/why-llm-serving-is-hard.html#五必须一起算又不能无限加)。每步时间 ≈（17.6 GB + 请求数 × 96 MB）÷ 3.35 TB/s。从 1 到 64，产出约 48 倍；从 64 到 512，请求数 8 倍，产出和每步时间都是 2.8 倍。假设每步不超过 10 ms，最多约 160 个。
</aside>

<!-- v -->

### 难点对应到后面各篇

| 难点 | 要解决的问题 | 篇 |
|---|---|---|
| 步数事先不知道 | 每一步给谁算、算几个 token | 《Scheduler》 |
| KV 越积越多 | 怎样存、怎样共用、放不下时去哪 | 《KV Cache》·《KV 分层与共享》 |
| 生成时 GPU 在等数据 | 怎样少读、少等，或一次多产出几个 token | 《GPU 执行》 |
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
原文：[/how-to-measure-llm-serving.html#二一个请求等了多久](/how-to-measure-llm-serving.html#二一个请求等了多久)。TTFT 300 ms 里，排队 185 ms，读 prompt 只有 102 ms。299 个间隔里有 4 次 102 ms 的卡顿，TPOT 只从 10 ms 变成 11.2 ms。E2E 3658 ms。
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
原文：[/how-to-measure-llm-serving.html#2-goodput只数按时做完的](/how-to-measure-llm-serving.html#2-goodput只数按时做完的)。两项都达标才计入，不能分开算达标率再相乘。吞吐上涨时 Goodput 可能下降：一步的请求从 128 加到 256，吞吐多 53%，TPOT 从 11.9 ms 变成 15.6 ms，目标是 15 ms 时全部越线。
</aside>

<!-- v -->

### GPU 利用率 100%，不等于算力用满

![生成与读 prompt 时的 GPU 利用率、带宽利用率与 MFU](/img/in-post/how-to-measure-llm-serving-utilization.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[/how-to-measure-llm-serving.html#1-三个利用率说的是三件事](/how-to-measure-llm-serving.html#1-三个利用率说的是三件事)。利用率只说明有 kernel 在跑。生成时带宽用了约七成，MFU 约一成；读 prompt 时 MFU 约四成。压测要固定四个条件：输入输出长度、到达方式、缓存冷热、请求数，并且测一组请求速率。
</aside>

---

## 03 · 鸟瞰 vLLM：4+1 视图落到一次请求

**控制面在 CPU 只动元数据，数据面在 GPU 只动张量；边界上只过两条消息**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 220}}}%%
flowchart TB
    subgraph CP["控制面 · CPU · 只处理元数据"]
        direction LR
        API["<b>API Server + AsyncLLM</b><br/>tokenize、流式输出"]
        EngineCore["<b>EngineCore</b><br/>step() 主循环"]
        Scheduler["<b>Scheduler</b><br/>每轮给谁几个 token"]
        KV["<b>KVCacheManager + BlockPool</b><br/>请求 → block id"]
        API --> EngineCore --> Scheduler --> KV
    end
    subgraph DP["数据面 · GPU · 只处理张量"]
        direction LR
        Worker["<b>GPU Worker × N</b><br/>ModelRunner：准备输入、前向、采样"]
        Mem["<b>GPU 显存</b><br/>权重分片 · KV Cache · 激活"]
        Worker --> Mem
    end
    CP <==>|"↓ SchedulerOutput：请求 id、token 数、新 block id<br/>↑ ModelRunnerOutput：采样出的 token id"| DP
    classDef cp fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef dp fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    class API,EngineCore,Scheduler,KV cp
    class Worker,Mem dp
```

<aside class="notes" markdown="1">
原文：[/vllm-request-lifecycle-overview.html#二逻辑视图静态系统拓扑自顶向下](/vllm-request-lifecycle-overview.html#二逻辑视图静态系统拓扑自顶向下)。向下的 `SchedulerOutput`：首次调度的请求以 `NewRequestData` 带 prompt token ids、采样参数和 block ids，已在 Worker 上的请求以 `CachedRequestData` 只带增量；向上的 `ModelRunnerOutput` 主体是 `req_ids` 与 `sampled_token_ids`，只有 `output_rank` 回传。从不过边界的是权重、激活和 KV Cache：KVCacheManager 管的「块」只是 `block_id`、`ref_cnt` 与可选哈希，是显存里 KV 张量的下标；分配、释放、前缀复用、抢占都是整数运算。收益三条：CPU 工作（如填语法 bitmask、异步调度下一轮）与 GPU 前向重叠；边界消息大小与模型大小无关；调度状态只有一份，换 Uni / Multiproc / Ray 只换中间的 Executor。Executor 不是进程，是 EngineCore 构造时创建的对象：`UniProc` 本进程直接调，`Multiproc` 经共享内存 MessageQueue 广播，`Ray` 走 actor。
</aside>

<!-- v -->

### 4+1：进程视图

**Executor 是引擎内对象：DP 定 EngineCoreProc 数、TP×PP 定 WorkerProc 数**

![进程视图：API Server、EngineCoreProc、Executor 与 WorkerProc 的职责和通信](/img/in-post/vllm-request-lifecycle-process-view.svg){: style="max-height: 390px"}

<aside class="notes" markdown="1">
原文：[/vllm-request-lifecycle-overview.html](/vllm-request-lifecycle-overview.html)。Kruchten 4+1：逻辑、开发、进程、部署/物理四个视图，加上串联它们的场景。vLLM v0.27.1：world_size=1 默认选 UniProcExecutor，Worker 在 EngineCore 进程内初始化，没有 WorkerProc；多进程模式下 Executor 进程内调度 WorkerProc。DP size 对应 EngineCoreProc 数；每个 EngineCoreProc 内按 TP×PP×PCP rank 启动 WorkerProc；EP 复用已有 rank、不新增进程。（版本提示：v0.29 起所有模型默认是 Model Runner V2，`vllm/v1/worker/gpu/`，v0.27.1 里非 MoE 的生成模型大多已默认走 V2；本页讲的是 v0.27.1 的 V1 路径。）
</aside>

<!-- v -->

### 执行层三层：Executor → Worker → ModelRunner

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
graph TB
    EX["<b>Executor</b><br/><i>执行抽象：单设备或多设备模型调用</i>"]
    EX --> W0 & W1 & WN
    subgraph W0["Worker 0 (GPU 0)"]
        direction TB
        M0["ModelRunner"] --- S0["Model Weights（分片）<br/>KV Cache"]
    end
    subgraph W1["Worker 1 (GPU 1)"]
        direction TB
        M1["ModelRunner"] --- S1["Model Weights（分片）<br/>KV Cache"]
    end
    subgraph WN["Worker N (GPU N)"]
        direction TB
        MN["ModelRunner"] --- SN["Model Weights（分片）<br/>KV Cache"]
    end
    NC["NCCL：TP all-reduce / PP 激活收发"]
    W0 & W1 & WN <-.-> NC
```

**Executor 定交给哪些 Worker，Worker 管一张卡，ModelRunner 跑完一轮。**

<aside class="notes" markdown="1">
原文：[/vllm-request-lifecycle-overview.html#24-executorworker-与-modelrunner模型执行的设备抽象](/vllm-request-lifecycle-overview.html#24-executorworker-与-modelrunner模型执行的设备抽象)。Executor：`UniProcExecutor`、`MultiprocExecutor`、`RayDistributedExecutor`、`RayExecutorV2`（继承 `MultiprocExecutor`，只把进程拉起方式换成 Ray）、`ExecutorWithExternalLauncher`——用不用 Ray 是部署方式的差异，不是执行模型的差异。Worker：初始化设备与 TP / PP 通信组、加载权重分片、测显存余量并分配 KV Cache、把 `execute_model()` 转给 ModelRunner。ModelRunner（`GPUModelRunner`）常驻一份 `InputBatch`，每轮准备输入（`_prepare_inputs()`）、前向（能用 CUDA Graph 时走捕获好的图）、采样（`sample_tokens()`）。
</aside>

<!-- v -->

### 4+1：开发视图与包依赖

![vLLM v0.27.1 的包图：运行时调用方向](/img/in-post/vllm-request-lifecycle-package-view.svg){: style="max-height: 440px"}

**实线是一条请求从入口驱动到 kernel 的调用方向，虚线是主干之外的直接依赖。**

<aside class="notes" markdown="1">
原文：[/vllm-request-lifecycle-overview.html#四开发视图模块在源码树的哪里](/vllm-request-lifecycle-overview.html#四开发视图模块在源码树的哪里)。调用方向：entrypoints → v1.engine → v1.core 与 v1.executor；v1.executor → v1.worker → model_executor（含 v1/attention）与 distributed；model_executor → csrc。import 关系并不分层：v0.27.1 里这些目录两两之间有 38 个方向存在 import，量最大的是 model_executor → distributed（270 处，并行线性层与 collective）、model_executor → v1/attention（126）、model_executor → v1/worker（83）、distributed → v1/core（61，KV connector 读调度输出），多数是引用数据结构或注册表，不是运行时反向调用。
</aside>

<!-- v -->

### 开发视图：源码与 wheel 制品

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：vLLM v0.27.1（CUDA）的源码与 wheel 制品：Python 源码原样打包，csrc 与 FlashAttention 经 CMake 编译成扩展模块
flowchart LR
    subgraph SRC["源码（vllm 仓库 + CMake 拉取的依赖）"]
        PY["<b>vllm/ 下的 .py</b><br/>entrypoints · v1 · model_executor · distributed"]
        CS["<b>csrc/libtorch_stable/</b><br/>layernorm、量化、cache、sampler、all-reduce"]
        CM["<b>csrc/libtorch_stable/moe/</b><br/>moe_align_sum · topk_softmax"]
        CA["<b>csrc/cumem_allocator.cpp</b><br/>sleep mode 的显存分配器"]
        FA["<b>vllm-project/flash-attention</b><br/>CMake FetchContent，固定 commit"]
    end
    subgraph WHL["wheel 里的制品"]
        W1["<b>vllm/ 下的 .py</b><br/>原样打包"]
        W2["<b>vllm/_C_stable_libtorch.abi3.so</b><br/>注册 torch 自定义算子"]
        W3["vllm/_moe_C_stable_libtorch.abi3.so"]
        W4["vllm/cumem_allocator.abi3.so"]
        W5["<b>vllm/vllm_flash_attn/</b><br/>_vllm_fa2_C · _vllm_fa3_C"]
    end
    PY -->|"setup.py 收集"| W1
    CS -->|"CMake · nvcc"| W2
    CM -->|"CMake · nvcc"| W3
    CA -->|"CMake"| W4
    FA -->|"CMake · nvcc"| W5
    classDef src fill:#f4f4f4,stroke:#888,color:#333
    classDef art fill:#f2eefb,stroke:#7a68a6,color:#2e2450
    class PY,CS,CM,CA,FA src
    class W1,W2,W3,W4,W5 art
```

**Python 源码原样打包；csrc 与 FlashAttention 经 CMake 编译成扩展模块。**

<aside class="notes" markdown="1">
原文同上，第四章第 2 节。CUDA 平台上是 `_C_stable_libtorch` / `_moe_C_stable_libtorch`，名字不带 `_stable_libtorch` 的 `vllm._C` 只在 ROCm 和 CPU 上构建。`vllm/platforms/cuda.py` 在模块顶层导入 `_C_stable_libtorch`，所以 API Server、EngineCoreProc 也会加载这个 .so；真正在 GPU 上调用 kernel 的只有 WorkerProc。
</aside>

<!-- v -->

### 4+1：部署视图

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：两机 TP=8 × PP=2：节点 0 跑 API Server、EngineCoreProc 和 PP stage 0，节点 1 以 --headless 只拉起 PP stage 1 的 8 个 WorkerProc
flowchart LR
    subgraph N0["节点 0 · --node-rank 0"]
        API["<b>API Server 进程</b>"]
        ECP["<b>EngineCoreProc</b><br/>Scheduler · MultiprocExecutor"]
        S0["<b>WorkerProc rank 0–7</b><br/>PP stage 0 · TP=8"]
    end
    subgraph N1["节点 1 · --node-rank 1 --headless"]
        HL["<b>headless 启动进程</b><br/>只拉起本机 Worker"]
        S1["<b>WorkerProc rank 8–15</b><br/>PP stage 1 · TP=8"]
    end
    API <--> ECP
    ECP -->|"本机共享内存"| S0
    ECP -->|"跨机 ZMQ"| S1
    HL --> S1
    S0 ==>|"PP 激活"| S1
    S1 -.->|"output_rank = 8 回传"| ECP
    classDef cp fill:#eaf2fb,stroke:#5b8fd6,color:#1d3557
    classDef dp fill:#fdf0e6,stroke:#d9822b,color:#5a2e0e
    class API,ECP,HL cp
    class S0,S1 dp
```

**两机 TP=8 × PP=2：节点 0 有完整的控制面，节点 1 只有 WorkerProc。**

<aside class="notes" markdown="1">
原文：[/vllm-request-lifecycle-overview.html#五部署物理视图进程怎样落到-gpu-和节点上](/vllm-request-lifecycle-overview.html#五部署物理视图进程怎样落到-gpu-和节点上)，文中按单卡、单机 TP=4、两机 TP×PP、单机 DP=2 × TP=2、多 API Server 各画了一张部署图。rank 按 TP 最内层编号，rank 0–7 是 PP stage 0、占满节点 0；output_rank = world_size − tp_size = 8 在节点 1。DP=2 时不指定 `--api-server-count` 默认起 2 个 API Server，另有一个 DPCoordinator 进程。EP 在既有 DP×TP rank 上执行，不额外创建进程。
</aside>

<!-- v -->

### 四个域：给源码里的每个对象定位

![核心数据对象全景图：四个域](/img/in-post/source-code-request-walkthrough-four-domains.svg){: style="max-height: 440px"}

**只有显存域跨请求共享；跨进程只传整数 `block_id`，`KVCacheBlock` 对象不出 EngineCore。**

<aside class="notes" markdown="1">
原文：[/vllm-request-lifecycle-overview.html#3-核心数据对象四个域](/vllm-request-lifecycle-overview.html#3-核心数据对象四个域)。请求域 `Request`（token ids、采样参数、状态机状态、块哈希）；调度域 `SchedulerOutput` / `ModelRunnerOutput`；显存域 `KVCacheBlock`（`block_id`、`ref_cnt`、哈希）与 Worker 侧 `BlockTable`；模型域是权重与激活。下面两页是串起它们的两把钥匙：调度器一侧、Worker 一侧各一张图。
</aside>

<!-- v -->

### 两把钥匙 · 调度器一侧

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 160}}}%%
%% 图：调度器一侧：request_id 找到 KVCacheBlock，跨进程只剩 block_id
flowchart LR
    subgraph SB["EngineCoreProc：Scheduler / KVCacheManager"]
        direction TB
        REQ["<b>Request</b><br/>• request_id、status、num_computed_tokens<br/>• output_token_ids、block_hashes"]
        R2B["<b>req_to_blocks</b><br/>request_id → list#91;KVCacheBlock#93;"]
        BLK["<b>KVCacheBlock</b><br/>block_id、ref_cnt、block_hash"]
        POOL["<b>BlockPool</b><br/>• blocks#91;block_id#93;：全部块<br/>• block hash → 块：前缀缓存表"]
    end
    SO["<b>SchedulerOutput</b><br/>• 每步一份，广播给每个 Worker<br/>• 只带 block_id 整数，不带 KVCacheBlock 对象"]
    REQ -- "request_id" --> R2B --> BLK
    BLK -- "block_id 是下标" --> POOL
    REQ -. "block_hashes 查前缀命中" .-> POOL
    R2B -- "只取出 block_id" --> SO
    classDef state fill:#e8f1ff,stroke:#3b6fb6;
    classDef msg fill:#fff4e0,stroke:#d9822b;
    classDef mem fill:#e9f7e9,stroke:#3a8a3a;
    class REQ,R2B state;
    class SO msg;
    class BLK,POOL mem;
```

<aside class="notes" markdown="1">
原文同上，第二章第 3 节第 1 点。`request_id` 经 `req_to_blocks` 找到 `KVCacheBlock` 列表；`block_id` 就是 `BlockPool.blocks` 的下标；`block_hashes` 查前缀命中。`ref_cnt` 和 `block_hash` 只在这一侧有意义（能否复用、何时释放），写进 `SchedulerOutput` 的只有新请求分到的块号与老请求新增的块号——这就是"只传 `block_id` 整数"的那一刀，所以 Prefix Cache 命中与否 Worker 完全不知情。
</aside>

<!-- v -->

### 两把钥匙 · Worker 一侧

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 160}}}%%
%% 图：Worker 一侧：block_id 落到 InputBatch 的行与 BlockTable，派生出 slot_mapping
flowchart LR
    SO2["<b>SchedulerOutput</b><br/>• 新请求：prompt token ids + block_ids<br/>• 已有请求：new_block_ids 增量"]
    subgraph WK["WorkerProc：GPUModelRunner"]
        direction TB
        CRS["<b>CachedRequestState</b><br/>• 每个请求一份<br/>• block_ids、num_computed_tokens、output_token_ids"]
        IB["<b>InputBatch 的一行</b><br/>• req_id → 行号<br/>• token_ids_cpu#91;row, :#93;"]
        BT["<b>BlockTable</b><br/>• 每个 KV cache group 一张<br/>• block_table#91;row, j#93; = block_id"]
        SM["<b>slot_mapping</b><br/>• slot = block_id × block_size + offset<br/>• 由 Triton kernel 在 GPU 上算"]
        KV["<b>KV Cache 张量（GPU HBM）</b><br/>kv_cache#91;block_id#93;#91;offset#93;"]
    end
    SO2 --> CRS
    CRS --> IB
    IB --> BT
    BT --> SM
    SM --> KV
    BT -.-> KV
    classDef state fill:#e8f1ff,stroke:#3b6fb6;
    classDef msg fill:#fff4e0,stroke:#d9822b;
    classDef mem fill:#e9f7e9,stroke:#3a8a3a;
    class CRS,IB,BT state;
    class SO2 msg;
    class SM,KV mem;
```

<aside class="notes" markdown="1">
原文同上，第二章第 3 节第 2 点。原图的边标注：`SchedulerOutput` 按请求更新增量 → `CachedRequestState` 占 `InputBatch` 一行 → 该行的块号进 `BlockTable` → 拷到 GPU 算出 `slot_mapping` → 写入新的 K、V；虚线是 attention kernel 按 `BlockTable` 的行读 KV。`CachedRequestState` 是 `Request` 的只读镜像，靠每步 `CachedRequestData` 的增量维护、从不反向同步；`InputBatch` 每个在跑的请求占一行，请求结束后尾行搬进空行，行号每步都可能变，`BlockTable` 与 token ids 跟着同步搬行——`request_id` 才是跨进程的稳定身份。`slot = block_id × block_size + offset` 由 Triton kernel 在 GPU 上算；每步的四个函数（`_update_states()`、`_prepare_inputs()`、`_build_attention_metadata()`、选图）见[《GPU 执行》第二章](/gpu-execution-kernels-and-graphs.html)。
</aside>

<!-- v -->

### 谁能看见：两道边界各削掉什么

| 边界 | 过界前有什么 | 过界后只剩什么 |
|---|---|---|
| API Server → 引擎 | 原始 messages、工具定义、文本 | 一串 token id 加采样参数 |
| 调度器 → Worker | 块对象、引用计数、块哈希、队列顺序 | 整数块号与「这一步推进几个 token」 |

**可见性边界就是进程边界：执行侧不知道前缀是否命中。**

<aside class="notes" markdown="1">
原文：[/vllm-request-lifecycle-overview.html#3-核心数据对象四个域](/vllm-request-lifecycle-overview.html#3-核心数据对象四个域)，以及第六章第 2 节的对象表（该表有一列专门写「谁能看见」）。执行侧也不知道谁刚被抢占，所以依赖这两件事的优化只能放在调度侧。两条推论：文本只在 API Server 进程里存在，EngineCoreProc 与 WorkerProc 完全不需要 tokenizer；`KVCacheBlock` 对象不出 EngineCore，Worker 只收到整数，所以 Prefix Cache 命中与否它完全不知情——它只是少收到几个要算的 token。这一条也是《vLLM 与 SGLang》里最底层那处差异的来源：SGLang 的调度器与执行同进程，调度与执行看到同一棵基数树，于是「按命中情况在执行侧做优化」这件事在 SGLang 里是可能的，在 vLLM 里不可能。

</aside>

<!-- v -->

### 控制面开销：一步 decode 里 Python 占多少

![单次 Decode 迭代：Python 控制面与 GPU 数据面](/img/in-post/source-code-request-walkthrough-decode-iteration-timeline.svg){: style="max-height: 420px"}

**schedule ~0.05 ms + prepare ~0.1 ms，对十毫秒量级的 forward 约 1%，且被流水线化。**

<aside class="notes" markdown="1">
原文：[/vllm-request-lifecycle-overview.html#1-两个面控制面与数据面的分离](/vllm-request-lifecycle-overview.html#1-两个面控制面与数据面的分离)。四个阶段：schedule（CPU）→ prepare（CPU）→ model forward（GPU，纯 decode 时一次 CUDA Graph replay）→ sample（GPU → CPU）。GPU 跑第 N 步时 CPU 已在准备第 N+1 步。图中毫秒数是估算，不是源码常量。四个阶段各落在哪些函数、一步之内谁等谁、唯一的同步点在哪，见[《GPU 执行》第二章第 3 节](/gpu-execution-kernels-and-graphs.html#3-一步之内的时序cpu-与-gpu-在哪里等谁)；EngineCore 一侧的主循环见[《Scheduler》第五章第 5 节](/scheduler-batch-and-fairness.html#5-调度循环跑在哪里enginecoreproc-的三个线程与-step)。
</aside>

<!-- v -->

### 放大：同一条生命周期，落到组件和关键方法上

![从 HTTP 请求到 GPU kernel 的时间顺序链](/img/in-post/source-code-request-walkthrough-request-to-kernel-chain.svg){: style="max-height: 440px"}

**十一步、三道边界：③ ZMQ 与 ⑤ 共享内存队列是进程边界，⑦ 是 Python → CUDA。**

<aside class="notes" markdown="1">
原文：[/vllm-request-lifecycle-overview.html#放大同一条生命周期落到组件和关键方法上](/vllm-request-lifecycle-overview.html#放大同一条生命周期落到组件和关键方法上)。① `create_chat_completion()` → ② `AsyncLLM.add_request()` + `InputProcessor` tokenize → ③ ZMQ + msgspec 进 EngineCore → ④ `Scheduler.schedule()` → ⑤ `Executor.execute_model()` 经 `rpc_broadcast_mq` 到 Worker（也是控制面与数据面的边界；单卡 `UniProcExecutor` 时退化为函数调用）→ ⑥ `GPUModelRunner` 准备张量 → ⑦ `model(input_ids, positions)` → ⑧ attention kernel → ⑨ 可选 CUDA Graph 重放 → ⑩ 采样结果 D2H → ⑪ `update_from_output()`、detokenize、SSE。三段分别活在 API Server、EngineCoreProc、WorkerProc 里，彼此只靠消息队列衔接；每个进程里常驻的循环与调用栈在机制篇：API Server 的协程见[《从 token 到响应》第二章](/tokens-to-response-output-parsing.html#二一个-token-怎样回到客户端)，EngineCoreProc 的三个线程与 `step()` 见[《Scheduler》第五章第 5 节](/scheduler-batch-and-fairness.html#5-调度循环跑在哪里enginecoreproc-的三个线程与-step)，WorkerProc 的循环与 Python 怎样调到 kernel 见[《GPU 执行》第二章](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量)。（版本提示：执行侧走的是 v0.27.1 的 V1 `GPUModelRunner`；v0.29 起调试断点要打在 `vllm/v1/worker/gpu/model_runner.py`。）
</aside>

<!-- v -->

### 4+1：token 如何穿过 Serving 栈

![Client、API Server、EngineCore 与 GPU 之间的 token 数据流](/img/in-post/vllm-request-lifecycle-token-dataflow.svg){: style="max-height: 410px"}

**跨进程传递的是请求元数据、token IDs 与调度结果，不是完整模型状态。**

<aside class="notes" markdown="1">
原文：[/vllm-request-lifecycle-overview.html](/vllm-request-lifecycle-overview.html)。文本在 API Server tokenize，进程边界上传 token IDs；采样结果返回后在 API Server detokenize。
</aside>

<!-- v -->

### 4+1：一个 token 的回程

![ModelRunner、EngineCore 主线程、输出线程、output_handler 与 SSE 的 token 回程](/img/in-post/vllm-request-lifecycle-token-return.svg){: style="max-height: 410px"}

**主线程立即回到 schedule；序列化走输出线程，detokenize 与 stop 检查在 API Server 进程。**

<aside class="notes" markdown="1">
原文：[/vllm-request-lifecycle-overview.html](/vllm-request-lifecycle-overview.html)。stop 字符命中后 abort_requests_async 回到 EngineCoreProc；RequestOutputCollector 合并 deltas，再由 generate() 发 SSE。
</aside>

<!-- v -->

### 放大到一次前向：Prefill 只写 KV，Decode 写 1 个、读全部

![Prefill 与 Decode 的数据流对照](/img/in-post/vllm-request-lifecycle-prefill-decode-dataflow.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文：[/vllm-request-lifecycle-overview.html#3-放大到一次前向prefill-与-decode-在-gpu-上各怎样走](/vllm-request-lifecycle-overview.html#3-放大到一次前向prefill-与-decode-在-gpu-上各怎样走)。Prefill 有 N 行 Q，K、V 是自己刚算出的；Decode 只有 1 行 q，要读出全部 L 个位置的 K、V（绿色箭头）。两边都只用最后一个位置采样。原文的对比表另有计算量、优化手段和 CUDA Graph 几行。vLLM 实际执行时，两种请求可以拼在同一步里。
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

### 从请求到 token 的六步

| 步 | 做什么 | 例子 |
|---:|---|---|
| 1 | 校验 | 带了工具而服务端没开解析，返回 400 |
| 2 | 整理消息 | 工具参数：JSON 字符串 → 对象 |
| 3 | 套模板 | 消息 + 工具 → 一段文本 |
| 4 | 分词 | 文本 → 232 个 token id |
| 5 | 展开图片 | 1024×1024 的图：1 个占位 → 1369 个 |
| 6 | 补齐并组装 | 输出约束、结束 token |

**引擎只收到最后那串 token id**

<aside class="notes" markdown="1">
原文：[/messages-to-tokens-chat-template.html#三从请求到-token-要走几步](/messages-to-tokens-chat-template.html#三从请求到-token-要走几步)。原文是流程图，这里改成表。找模板的顺序：`--chat-template` → vLLM 强制替换的少数模板 → processor 模板（不带 `tools` 时）→ tokenizer 模板 → vLLM 兜底文件。图片占位有两种写法：`openai` 由模板按内容顺序写，`string` 由 vLLM 写、默认放在文字前面。
</aside>

<!-- v -->

### 历史拼得和上次一样，才能接着用 KV

![同一段对话的三次请求各能复用多少 KV](/img/in-post/messages-to-tokens-chat-template-kv-reuse.svg){: style="max-height: 440px"}

**两个工具换个顺序，就只剩第 1 块能用**

<aside class="notes" markdown="1">
原文：[/messages-to-tokens-chat-template.html#五拼出来的-token-能不能复用-kv](/messages-to-tokens-chat-template.html#五拼出来的-token-能不能复用-kv)。v0.35.0 默认每块 64 个 token，只有写满的块能复用。模型上一轮生成的 token 也能复用，前提是模板重新拼出来时一个 token 都不差。Qwen3 的模板会去掉历史思考内容，那一轮生成的部分就不能用。
</aside>

<!-- v -->

### 模板和模型不配：多数返回 200

| 现象 | 原因 |
|---|---|
| 工具从来不被调用 | 模板里没有写入工具的部分 |
| 调用文本出现在 `content` 里 | 模板教的格式和解析器认的不同 |
| 答非所问，停不下来 | 用了别的模型的标记，或结束 token 没被识别 |
| 模型替用户说话 | 末尾缺少「轮到助手说」的标记 |
| 关了思考仍然思考 | 模板没有这个开关，参数被忽略 |

**用 `POST /tokenize` 看拼出来的 token**

<aside class="notes" markdown="1">
原文：[/messages-to-tokens-chat-template.html#六模板和模型不配时会怎样](/messages-to-tokens-chat-template.html#六模板和模型不配时会怎样)。例子：Llama 3 的 `<|eot_id|>` 在 Qwen2.5 词表里是 7 个普通 token。会直接报错的只有两类：服务端没开工具解析返回 400；解析器必需的 token 不在词表里，启动失败。检查三样：工具在不在、标记有没有被切碎、末尾对不对。支持工具的模板样例在 `examples/tool_chat_template_*.jinja`。
</aside>

---

## 05 · Scheduler：每轮按 token 推进请求

**每轮结合 token budget、请求状态与 KV 空间，决定运行哪些请求、每个请求推进多少 token。**

```mermaid
%% 图：Scheduler 的全貌：Token Budget、KV Cache、Mixed Batch
flowchart TB
    S["<b>Scheduler</b>"] --> TB["<b>Token Budget</b>"]
    TB --> A["<b>Request A</b><br/>256 · Prefill"] & B["<b>Request B</b><br/>1 · Decode"] & C["<b>Request C</b><br/>5 · Spec Decode"]
    A & B & C --> M["<b>Mixed Batch</b>"]
    classDef card fill:#ffffff,stroke:#a9b6c4,color:#243447
    classDef compute fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef memory fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    classDef request fill:#e9f4ee,stroke:#70a582,color:#1f4a37
    classDef waiting fill:#fff5e6,stroke:#d79a45,color:#5a3a0e,stroke-dasharray:5 4
    class S card
    class TB compute
    class A,B,C request
    class M memory
```

<aside class="notes" markdown="1">
原文：[/scheduler-batch-and-fairness.html](/scheduler-batch-and-fairness.html)。Continuous Batching、Chunked Prefill 与 Mixed Batch 都是同一资源调度模型的结果；KV 不足时按策略抢占并重算。没有 prefill / decode 两个阶段：每轮让 `num_computed_tokens` 追上 `num_tokens_with_spec`（prompt + 已生成 + 投机 token）。两者是精确等式：普通 decode 时 `num_tokens_with_spec = num_computed_tokens + 1`（上一轮采出的 token 正是这一轮的输入），带 k 个 draft 时是 `+ 1 + k`；默认开启的异步调度下用 `num_output_placeholders` 记已调度、结果未回的 token，`num_tokens_with_spec + num_output_placeholders = num_computed_tokens + 1`。调度循环跑在 EngineCoreProc 的主线程里，另有输入、输出两个线程收发 ZMQ 消息，见[第五章第 5 节](/scheduler-batch-and-fairness.html#5-调度循环跑在哪里enginecoreproc-的三个线程与-step)。
</aside>

<!-- v -->

### 一轮 512 的 Token Budget 怎样分完

![schedule() 中 512 的 Token Budget 依次分给 A、B、C、D](/img/in-post/scheduler-batch-and-fairness-budget-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /scheduler-batch-and-fairness.html 四.5，原文里这张图可以逐步播放。running 循环：A 还差 400，min(400, 512) = 400，预算剩 112；B、C 各推进 1，剩 111、110。本轮没有抢占才进 waiting 循环：D 的 Prompt 300、未命中，min(300, 110) = 110，预算归零，`while … token_budget > 0` 停下。本轮 512 = 400 + 1 + 1 + 110，一个 Mixed Batch。
</aside>

<!-- v -->

### LIFO 抢占：D 让出块，恢复时只重算 14 个

![LIFO 抢占与重新入队：A、B、C、D 四个请求的队列、空闲块和 D 的计数](/img/in-post/scheduler-batch-and-fairness-preempt-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /scheduler-batch-and-fairness.html 六.5，原文里这张图可以逐步播放。block = 16，空闲 5 块。step 1 D Prefill 60 个 token 占 4 块；step 2 B 跨块，空闲为 0；step 3 C 跨块分配失败，`running.pop()` 抢占的是队尾的 D 而不是 C；D 的块倒序归还，未满尾块没有 hash、插到空闲队列头，马上被 C 拿走，3 个满块留在队尾；D 的 `num_computed_tokens` 清零、放到 waiting 队头；A 完成，空闲 4 块。step 4 D 的 62 个 token 命中前 48 个（上限 num_tokens − 1 = 61，按块对齐），只重算 14 个，空闲又归零。
</aside>

---

## 06 · KV Cache：管理增长中的状态

**`block_size`=16；2,050 token 占 129 块，Prefix Cache 只复用满块**

![KV Cache 从 Prefill 写入、Decode 追加到完成或抢占归还的生命周期](/img/in-post/kv-cache-memory-core-kv-cache-lifecycle.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/kv-cache-memory-core.html](/kv-cache-memory-core.html)。固定大小的块按需分配；请求持 block table。示例中 2,000 token 前缀对应 125 个整块，可由后续请求复用。Prefix Cache 两条容易忽略的规则：命中最多到 `num_tokens − 1`（最后一个 token 要重算出 logits，按块对齐后是最后一整块，2048 token 完全一致也只命中 127 块）；命中的块若还在空闲队列（`ref_cnt == 0`），也算进本次分配的容量，容量不够时一块都不 touch。驱逐：LRU，同一请求链尾先走，没写满的块插队首最先被分走——驱逐发生在别人申请新块时顺手做，没有后台回收线程。顺带一个容易看错的指标：`vllm:kv_cache_usage_perc` 是「1 − 空闲队列长度 ÷ 总块数」，而空闲队列里有一大半块还装着有用的缓存，所以「用量 70%、空闲 30%」不等于「30% 是浪费」——接纳新请求取走的正是这些仍有缓存价值的块。命中率塌掉的五种负载：前缀开头不稳定、工作集比块池大（LRU 轮转下接近零命中）、高负载、抢占与前缀无感的多实例路由、整块粒度。
</aside>

<!-- v -->

### Prefix Cache 走一遍：五个请求共用一段 system prompt

![五个请求走过 block_size 为 4 的块池：块表、哈希表与 free_block_queue 的逐时刻快照](/img/in-post/kv-cache-memory-core-prefix-walk-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /kv-cache-memory-core.html 四.3，原文里这张图可以逐步播放。block_size 4，可分配块 1–8，system prompt 2 个整块（h1、h2）。B 命中 h1 h2，touch 后块 1、2 的 ref_cnt 为 2；A 完成按 4 3 2 1 反序归还，没 hash 的块 4 插到 head、带 hash 的块 3 追加到 tail；C 命中 h1 h2 h3A，块 3 从链表里摘出，新块取块 4；D 要 4 块取走 6 7 8 5，取块 5 时删掉 h3B；E 只命中 2 块、还要 2 块而空闲为 0，`allocate_slots` 返回 None。
</aside>

<!-- v -->

### 混合 KV：滑窗组只留窗口里的块

![同一个请求在全注意力组和滑窗组里的块表随时间的变化](/img/in-post/kv-cache-memory-core-hybrid-block-tables.svg){: style="max-height: 400px"}

**Gemma-3-27B 一个 32K 请求：不区分窗口 15.5 GiB → 窗口感知约 3 GiB（5.2×）**

<aside class="notes" markdown="1">
原文：[/kv-cache-memory-core.html#五混合-kv一个模型里有几种注意力](/kv-cache-memory-core.html#五混合-kv一个模型里有几种注意力)。图里用 64 token 的窗口示意（Gemma-3 是 1024）。Gemma-3-27B 62 层：10 层全注意力 + 52 层滑窗 → 7 个 KV cache group（1 + 6，每个滑窗组 9 或 8 层，最多 15.38% 填充）、10 个 `KVCacheTensor`；页大小统一后所有组共用一个 `BlockPool`。滑窗组把窗口外的块换成 `null_block` 归还，哈希保留。15 GiB 的池：不区分窗口一个 32K 请求都放不下（0.97），窗口感知放 5 个。代价：分组填充、cascade attention 用不上、KV connector 要支持 HMA，否则自动关掉混合管理器。
</aside>

<!-- v -->

### KV 量化：FP8 让同一块池装两倍

| 场景（每卡约 50 GiB KV 池） | BF16 | FP8（E4M3） |
|---|---:|---:|
| 每卡块池 | 81,920 块 | 163,840 块 |
| 2,350 token 的请求 | 557 | 1,114 → `max_num_seqs` 1,024 封顶 |
| 8K 上下文 | 160 | 320 |
| 32K 上下文 | 40 | 80 |

**每 token 每卡 40 KiB → 20 KiB：并发翻倍，decode 每步读的 KV 也减半。**

<aside class="notes" markdown="1">
原文：[/kv-cache-memory-core.html#3-kv-量化每个元素占几个字节](/kv-cache-memory-core.html#3-kv-量化每个元素占几个字节)。Llama-3-70B / 8×H100、TP8 每卡 1 个 KV 头。scale：`fp8` 按张量，每层一对 `k_scale` / `v_scale` 标量从 checkpoint 读，没有就是 1.0 并告警（风险最大）；`*_per_token_head` 写 cache 时由 kernel 动态算，scale 从 KV 池里划（多约 3%）。后端：FlashAttention 只接受 `fp8` / `fp8_e4m3`（FA3 + Hopper 或 FA4 + Blackwell），FlashInfer 还有 `fp8_e5m2`、`nvfp4`，per-token-head 只有 Triton。PD 两端 `kv_cache_dtype` 必须一致。
</aside>

---

## 07 · GPU 执行：减少等待、搬运与轮次

**Decode 权重读取下界约 5.3 ms、实测约 10 ms；decode 占总时 97%**

![标准 Attention 与 FlashAttention 的 HBM 读写和分块计算](/img/in-post/gpu-execution-kernels-and-graphs-standard-vs-flash.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html](/gpu-execution-kernels-and-graphs.html)。Prefill 2,050 token 约 92 ms；300 步 decode 约 3,000 ms，占总时间 97%。四种浪费是 CPU launch、HBM 等待、数值过胖与解码轮次过多。
</aside>

<!-- v -->

### GPU 上的四种浪费

| 浪费形态 | 症状 | 对策 |
|---|---|---|
| GPU 在等 CPU 发指令 | kernel 之间有气泡 | CUDA Graph |
| GPU 在等 HBM 送数据 | 算力闲置、访存打满 | FlashAttention、算子融合 |
| 搬的每个数太胖 | 带宽被低信息密度的数据占满 | FP8 / INT8 / INT4 量化 |
| 轮次本身太多 | 每轮只产出 1 个 token | 投机解码 |

**Prefill 2050 token ≈ 92 ms 占 3%，300 步 decode ≈ 3000 ms 占 97%——优化都冲着 Decode。**

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#一总览四种浪费与一笔账](/gpu-execution-kernels-and-graphs.html#一总览四种浪费与一笔账)。TP=8 下每卡 17.6 GB 权重、3.35 TB/s，一次 decode 的权重读取下界约 5.3 ms；加上 KV 读取、80 层 × 2 次 All-Reduce 和 kernel 开销，实测一步约 10 ms。量化与减少搬运次数正交、可叠加。
</aside>

<!-- v -->

### forward 之前：SchedulerOutput 如何变成 GPU 张量

![SchedulerOutput → GPU 输入的映射](/img/in-post/source-code-request-walkthrough-scheduler-output-to-gpu.svg){: style="max-height: 420px"}

**`slot_mapping` 说 KV 写去哪，`block_table` 说能读哪些块；整步唯一的同步点在采样结果 D2H。**

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量)。四步：① `_update_states()` 增量同步跨步常驻的 `InputBatch`；② `_prepare_inputs()` 拼 `input_ids` / `positions`、pinned buffer 异步 H2D，Triton kernel 由 block table 算 `slot_mapping`（Prefix Cache 命中的那段根本不在本轮 token 里）；③ `_build_attention_metadata()`；④ 选 FULL / PIECEWISE CUDA Graph 或 eager 并 pad。`execute_model()` 全程异步入队，同步点只有 `sample_tokens()` 里 `_bookkeeping_sync()` 的 `transfer_event.synchronize()`；async scheduling 把它也移到独立 copy stream 上。三个字段对应三处设计约束：分块存储、Prefix Cache 共享、CUDA Graph 形状固定。同一章第 3–5 节还有：一步四个阶段的源码位置与 CPU / GPU 时序、WorkerProc 的常驻循环（`worker_busy_loop`，`execute_model` 只是一个方法名）、Python 怎样经编译扩展调到 C++ / CUDA / Triton kernel。
</aside>

<!-- v -->

### CUDA Graph 的一次 dispatch：取档、查键、replay

![CUDA Graph 的一次 dispatch：取档、查键、写固定 buffer、replay，以及 PIECEWISE 和 NONE 两种退路](/img/in-post/gpu-execution-kernels-and-graphs-cudagraph-dispatch-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /gpu-execution-kernels-and-graphs.html 三.2，原文里这张图可以逐步播放。默认 max_cudagraph_capture_size = 512，共 51 档。5 个纯 decode 请求：pad[5] = 8，拼出 (8, 8, True) 命中 FULL；前 5 格写本步的值，第 5–7 格 positions、seq_lens 填 0，slot_mapping 填 -1，input_ids 留旧值；replay G8，后 3 行输出丢弃。13 token 的混合 batch 取 16 档，(16, 16, False) 不在 FULL 键里，抹掉 num_reqs 得 (16, None, False) 命中 PIECEWISE。600 token 超过 512，返回 NONE，整步 eager。
</aside>

<!-- v -->

### 线性注意力层：decode 走递归，prefill 走分块

![线性注意力的递归、并行、分块三种算法](/img/in-post/long-context-cost-linear-attention-three-forms.svg){: style="max-height: 380px"}

**Gated DeltaNet 每请求每层只存一份状态；prefill 2050 token = 33 块，串行 33 步而不是 2050 步。**

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#2-线性注意力层没有-nn-矩阵换成一条状态链](/gpu-execution-kernels-and-graphs.html#2-线性注意力层没有-nn-矩阵换成一条状态链)。Qwen3-Next 48 层里 36 层是 Gated DeltaNet，不走 softmax attention 的后端：层在 `layers/mamba/gdn/`，后端 `GDN_ATTN`，状态是 `MambaSpec` 下每请求一份 32 × 128 × 128 的 `ssm_state` 加卷积状态。decode 用递归 kernel（遗忘 → 读旧值算差额 → 秩 1 写入 → 读出），成本与上下文长度无关。prefill 用分块算子，块长 64，六个 Triton kernel 里五个按块并行，只有 `chunk_gated_delta_rule_fwd_h` 沿块串行；delta rule 让块内多解一个 64 × 64 的下三角方程组。实现按平台三选一：H100 默认 FlashInfer，Blackwell 可选 CuTe DSL，其余是随源码分发的 FLA Triton kernel。调度器的 chunked prefill 跨步续算靠写回的 `ssm_state`，不回读历史 token。FULL CUDA Graph 只覆盖 decode；autotune 在 profile run 里预热；投机解码每请求留 `num_spec + 1` 个状态槽，从 `num_accepted_tokens - 1` 号槽恢复。
</aside>

<!-- v -->

### 编译期融合：切口也是融合边界

![一层 Llama 的 FX 节点与默认 splitting_ops 切出的段（示意）](/img/in-post/gpu-execution-kernels-and-graphs-split-fusion-boundary.svg){: style="max-height: 420px"}

**pass 逐段运行：all-reduce + RMSNorm 在段内能融，RoPE + KV 写入跨切口融不了**

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#4-编译期融合开编译时由-pass-在图上换成融合-kernel](/gpu-execution-kernels-and-graphs.html#4-编译期融合开编译时由-pass-在图上换成融合-kernel)。默认 O2 下 `custom_ops` 为 `none`、RMSNorm 的 IR 优先级为 `["native"]`：图里是参考实现，Inductor 把原语融成 Triton kernel。`vllm/compilation/passes/fusion/` 的 18 个 pass 类只补 Inductor 融不了的组合——手写算子（块量化 FP8 自动打开 `quant_fp8`）、all-reduce、KV 写入；`PostGradPassManager` 在 IR lowering 之前按固定顺序跑，模式写在 IR 算子上。例子（BF16、TP=8、H100）默认只开 `AllReduceFusionPass`：FlashInfer 工作区 0.5 MiB ÷（8192 × 2 B）= 32 token，只在 `[1, 32]` 这个编译区间生效，一步少 160 个 kernel。`split_graph()` 先于 pass：默认 `splitting_ops` 是 attention 类算子加 `unified_kv_cache_update`，跨切口的 RoPE + KV 写入、attention + 量化匹配不到；打开 `fuse_attn_quant` 或序列并行会清空 `splitting_ops`、`FULL_AND_PIECEWISE` 降成 `FULL`；`use_inductor_graph_partition` 让 pass 先在整张图上跑、代码生成时再切，默认关。优化级别：O0 不编译、不录图；O1 编译 + `PIECEWISE`；O2（默认）再到 `FULL_AND_PIECEWISE`，并多开 all-reduce + RMSNorm 等融合；O3 目前与 O2 相同。`--enforce-eager` 不改级别，只把编译模式和 `cudagraph_mode` 设成 `NONE`，所以 FlashInfer autotune 仍按 O2 开着。
</aside>

<!-- v -->

### 投机解码：少跑几轮 forward

**无损：只改每步决定的位置数；batch 1、接受长度 2.5 约 2.1×，batch 128 每步慢 1.9 倍**

![Proposer、Scheduler 与 Target 在投机解码中的角色和约束](/img/in-post/decoding-extensions-spec-decode-roles.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#六能不能少跑几轮模型-投机解码](/gpu-execution-kernels-and-graphs.html#六能不能少跑几轮模型-投机解码)。投机解码用拒绝采样保证输出分布不变，所以归在执行优化；它改变每步决定的位置数（1 → 1 + K），牵动调度预算、KV lookahead 预留、回滚与 CUDA Graph。batch × (1 + K) 超过约 300 token / 步 / 卡后验证不再免费。（版本提示：Model Runner V2 有自己的一套 speculator 与拒绝采样，`vllm/v1/worker/gpu/spec_decode/`，机制相同；Medusa 在 v0.33 预发布版中已删除。）
</aside>

<!-- v -->

### 投机解码在调度器里：进预算、预留 lookahead、按接受数回滚

![连续两步的 KV 槽位（K=3）](/img/in-post/decoding-extensions-spec-kv-slots.svg){: style="max-height: 400px"}

**「KV 回滚」就是 `num_computed_tokens -= num_rejected`：被拒槽位不清理、不释放，下一步直接覆盖。**

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#4-调度器与-kvdraft-进预算预留-lookahead-槽位按接受数回滚](/gpu-execution-kernels-and-graphs.html#4-调度器与-kvdraft-进预算预留-lookahead-槽位按接受数回滚)。① draft 进 token 预算：带 K 个 draft 的请求本轮推进 1+K 个 token，预算紧时 draft 被截断；chunked prefill 中的请求不调度 draft。② `allocate_slots(..., num_lookahead_tokens)` 为 draft 模型下一步写 KV 预留槽位：EAGLE / MTP / draft model 为 K，n-gram 为 0；例子里 K=3、每卡每 token 40 KB，只预留 120 KB，代价是更早碰到 watermark。③ step 后按接受数回滚，正确性靠 `num_computed_tokens` 这个游标，prefix cache 也以它为界，脏槽位不会被命中。EAGLE / MTP 开启时 prefix cache 命中的最后一块会被主动丢掉（125 块变 124 块），留一个位置真正跑 forward 产生 hidden state。model runner 一次 forward 算 K+1 个位置，`RejectionSampler` 得到 `[batch, K+1]`，被拒位置填 -1。
</aside>

<!-- v -->

### 游标回退再覆盖：被拒的 KV 不清理

![投机解码在调度器里：draft 进预算、预留 lookahead、按接受数回滚游标，下一步覆盖脏槽位](/img/in-post/gpu-execution-kernels-and-graphs-spec-rollback-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /gpu-execution-kernels-and-graphs.html 六.4，原文里这张图可以逐步播放。K = 3，step t 之前已算 20 个位置：输入 s d1 d2 d3 放在 20–23，num_new_tokens = 4，预留 24–26，游标 20 + 4 = 24。d1 接受、d2 被拒并重采 r2：num_accepted = 2 − 1 = 1，num_rejected = 3 − 1 = 2，游标退回 22，槽位 22、23 的 KV 不清理。step t+1 输入 r2 d1' d2' d3' 放在 22–25，r2 盖掉 d2、d1' 盖掉 d3，游标 26。
</aside>

<!-- v -->

### 收益有临界点：每步约 300 token / 卡

| batch | K | 每步 token | 验证免费？ | 每步（估） |
|---:|---:|---:|---|---|
| 1 | 3 | 4 | 是 | ≈ 10 ms |
| 32 | 3 | 128 | 是 | ≈ 10–11 ms |
| 64 | 3 | 256 | 接近临界 | ≈ 12 ms |
| 128 | 3 | 512 | 否，≈ 1.7× 临界 | ≈ 17 ms |
| 128 | 0（不开） | 128 | —— | ≈ 10 ms |

**batch=128 时每步慢 1.9 倍、只换来 2.5 倍步数减少——系统吞吐反降。**

<aside class="notes" markdown="1">
原文：[/gpu-execution-kernels-and-graphs.html#7-收益与代价的量化](/gpu-execution-kernels-and-graphs.html#7-收益与代价的量化)。临界点 $$T_\text{ridge} \approx 295$$ token / 步 / 卡（989 TFLOPS 对 3.35 TB/s）；40% MFU 时还要更低。batch=1、300 个输出 token：EAGLE K=3 接受长度 2.5 → 120 步 × 12 ms ≈ 1450 ms，≈ 2.1×；接受长度 1.6 → 1.3×；n-gram 抄 RAG 原文、接受长度 3.5 → 3.5×。不该开：每步 token 已近临界、输出很短、请求需要 `min_p` / `logit_bias`（开投机时在前端被拒）、高温高熵文本。动态 K（`num_speculative_tokens_per_batch_size`）在大 batch 时降到 0，但 DP > 1 时被关掉；draft 只在最后一个 PP rank；PD 下异步拉 KV 的那一步不预留 lookahead。
</aside>

---

## 08 · 从 token 到响应：还原与解析

**同一串 token，切成 `reasoning`、`tool_calls`、`content`**

- 先还原文本，再切思考，最后找工具调用
- 04 的模板教什么格式，这里的解析器就认什么格式
- 格式写坏了救不回来；要保证，就在采样时约束

<aside class="notes" markdown="1">
原文：[/tokens-to-response-output-parsing.html](/tokens-to-response-output-parsing.html)。接着 04 的例子：Qwen2.5-7B-Instruct 带一个 `get_weather` 工具，模型回了 20 个 token，内容是一次工具调用。约束解码在 13 展开讲。
</aside>

<!-- v -->

### 一个公共协程还原文本，每个请求一个协程解析

![一步的输出在 API Server 进程里怎样经过公共协程和各请求的协程](/img/in-post/tokens-to-response-output-parsing-runtime.svg){: style="max-height: 440px"}

**客户端收得慢，几个 token 会合成一块发出**

<aside class="notes" markdown="1">
原文：[/tokens-to-response-output-parsing.html#二一个-token-怎样回到客户端](/tokens-to-response-output-parsing.html#二一个-token-怎样回到客户端)。公共协程是 `output_handler()`，每个请求的协程是 `AsyncLLM.generate()`，中间的格子是 `RequestOutputCollector`。都是 CPU 工作，用 `--api-server-count` 扩。chunk 数和 token 数对不上，统计 token 要看 `usage`。
</aside>

<!-- v -->

### 从 token 到文本：不能确定的先不发

![一个字跨两个 token，以及停止词的扣留](/img/in-post/tokens-to-response-output-parsing-detokenize.svg){: style="max-height: 560px"}

<aside class="notes" markdown="1">
原文：[/tokens-to-response-output-parsing.html#三从-token-到文本](/tokens-to-response-output-parsing.html#三从-token-到文本)。扣留长度是最长停止词的长度减 1。停止词在 API Server 里检查，命中后反过来通知引擎停止，GPU 可能多算一步。停止 token 由引擎判断，不进文本。
</aside>

<!-- v -->

### 切出思考：要连着 prompt 的末尾一起看

![两个模型的 prompt 末尾与输出各进哪个字段](/img/in-post/tokens-to-response-output-parsing-reasoning-boundary.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文：[/tokens-to-response-output-parsing.html#四切出思考过程](/tokens-to-response-output-parsing.html#四切出思考过程)。按 token id 找 `</think>`。从 prompt 末尾往前找，先遇到 `<think>` 说明还没结束，先遇到 `</think>` 说明已经结束。思考里写的 `<tool_call>` 不算调用。
</aside>

<!-- v -->

### 流式输出一个工具调用：20 个 token

![hermes 解析器逐个 token 处理一次工具调用](/img/in-post/tokens-to-response-output-parsing-tool-call-steps.svg){: style="max-height: 560px"}

<aside class="notes" markdown="1">
原文：[/tokens-to-response-output-parsing.html#五抠出工具调用](/tokens-to-response-output-parsing.html#五抠出工具调用)。`--enable-auto-tool-choice --tool-call-parser hermes`。函数名完整了才发；参数来多少发多少，客户端拼完才是合法 JSON。第 18 步最后一个 `}` 属于外层，不发。出现过工具调用，结束原因从 `stop` 改写成 `tool_calls`。
</aside>

<!-- v -->

### `required` 保证格式，`strict` 才保证参数

| `tool_choice` | 会调用工具吗 | 调用格式 | 参数符合 schema |
|---|---|---|---|
| `auto` | 模型决定 | 不保证 | 不保证 |
| `auto` + `strict` | 模型决定 | 保证 | 保证 |
| `required` | 至少一次 | 保证 | 标了 `strict` 才保证 |
| 点名函数 | 恰好一次 | 保证 | 标了 `strict` 才保证 |

**默认的 `auto` 什么都不保证，写坏了也返回 200**

<aside class="notes" markdown="1">
原文：[/tokens-to-response-output-parsing.html#六格式写坏了怎么办](/tokens-to-response-output-parsing.html#六格式写坏了怎么办)。少一个右括号时：非流式请求整段退回 `content`；流式请求已经把函数名和参数发出去了。服务端可以用 `--tool-strict-level function` 或 `parameter` 统一加约束。代价是约束解码：第一次要编译规则，每步多花一点 CPU。被 `max_tokens` 截断时仍会得到半截 JSON。
</aside>

---

## 09 · Multi-GPU：复制一份，还是切开一份

**装得下就复制（DP），装不下就切（TP / PP / EP / CP）**

| 遇到的问题 | 用什么 | 怎么做 | 代价 |
|---|---|---|---|
| 装得下，要更多吞吐 | DP | 复制整份模型 | 权重存几份，前缀缓存不共享 |
| 一张卡装不下、不够快 | TP | 每一层都切开 | 每层合并 2 次 |
| 一台机器装不下 | PP | 按层分段 | 单个请求不变快 |
| MoE 的专家太多 | EP | 专家分到各卡 | 副本要一起走 |
| 长上下文 | CP | 按 token 切 | 每层多一次收发 |

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html](/multi-gpu-scaling-strategies.html)。先看缺什么，再决定怎么切；几种方法可以叠加。
</aside>

<!-- v -->

### 同样 8 张卡：TP8 比 DP2×TP4 多放约一半的请求

![同样 8 张卡的三种切法](/img/in-post/multi-gpu-scaling-strategies-eight-cards.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#2-同样-8-张卡三种用法差多少](/multi-gpu-scaling-strategies.html#2-同样-8-张卡三种用法差多少)。DP2×TP4 权重存两份，每卡 35.3 GB；TP8 每卡 17.6 GB。可同时放的请求约 370 对 550。DP 的好处是坏一张卡另一个副本还能服务。
</aside>

<!-- v -->

### DP：请求发给负载低的副本，不看前缀

![DP 怎样选副本，以及前缀缓存为什么不共享](/img/in-post/multi-gpu-scaling-strategies-dp-pick-replica.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#二dp复制整份模型](/multi-gpu-scaling-strategies.html#二dp复制整份模型)。基本分是排队加在跑的请求数；有排队且 KV 用掉一半以上时加分。两个用户用同一段 system prompt，分到不同副本就要各算一遍。
</aside>

<!-- v -->

### TP：两张卡合算一个小矩阵

![两张卡合算一个小矩阵：W₁ 按列切，W₂ 按行切](/img/in-post/multi-gpu-scaling-strategies-tp-two-cards.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#2-两张卡算一个小矩阵](/multi-gpu-scaling-strategies.html#2-两张卡算一个小矩阵)。W₁ 按列切、W₂ 按行切，中间的 Y 不用传。两张卡各得到一份部分和，相加才是答案，这就是 all-reduce。
</aside>

<!-- v -->

### TP 的代价：每层合并 2 次，80 层 160 次

![Llama-3-70B 的一层在 TP = 8 下怎样算](/img/in-post/multi-gpu-scaling-strategies-tp-transformer-layer.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#3-放进一层-transformer](/multi-gpu-scaling-strategies.html#3-放进一层-transformer)。每次的数据量是 token 数 × 16 KiB：256 个请求 decode 时一次 4 MiB、每步 640 MiB。只算传输，机内 NVLink 约 2.6 ms，400 Gb/s 网卡约 23.5 ms，所以 TP 留在一台机器里。
</aside>

<!-- v -->

### 两阶段 all-reduce：每卡传约 2(N−1)/N 份

![两阶段 all-reduce：缩小成 TP = 4、每卡 4 段](/img/in-post/multi-gpu-scaling-strategies-two-stage-allreduce-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#4-每步要传多少](/multi-gpu-scaling-strategies.html#4-每步要传多少)。原文里这张图可以逐步播放。阶段 1 每张卡加好其中一段，阶段 2 互相取回。N = 4 时共 1.5 份，N = 8 时 1.75 份。H100、TP = 8 时，vLLM v0.35.0 按大小选实现：小于 256 KiB 用 CustomAllreduce，到 64 MiB 用 PyTorch 对称内存，更大用 NCCL。
</aside>

<!-- v -->

### PP：几批请求同时在路上，才填得满

![PP 的在途批次：只有一批时三段空闲，四批错开后全部填满](/img/in-post/multi-gpu-scaling-strategies-pp-batches-in-flight.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#四pp按层分段](/multi-gpu-scaling-strategies.html#四pp按层分段)。每段放自己那些层的权重和 KV，KV 不在段之间传。单个请求出一个 token 要走完四段，约 42 ms，TP4 是 10.5 ms；换来的是每批只传几次激活，可以跨机器。
</aside>

<!-- v -->

### EP：先收齐 token，再各算各的专家

![EP 的默认做法：收齐全部 token，各算各的专家，再相加分回去](/img/in-post/multi-gpu-scaling-strategies-ep-allgather.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#五ep把专家分到各张卡](/multi-gpu-scaling-strategies.html#五ep把专家分到各张卡)。H100 上默认的 allgather_reducescatter。卡多了以后浪费变大：64 张卡时每个 token 发 63 份，按需发送平均 7.5 份，要换成 DeepEP 等后端。
</aside>

<!-- v -->

### MoE 的副本要一起走每一步

![两个 MoE 副本一起走每一步，没有请求也要跑空批次](/img/in-post/multi-gpu-scaling-strategies-ep-dummy-batches.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#5-moe-的副本要一起走每一步](/multi-gpu-scaling-strategies.html#5-moe-的副本要一起走每一步)。每一层的收发都要所有卡到场，没有请求的副本也要跑空批次；每 16 步互问一次，都做完了才一起停。最忙的副本决定每一步的时间。
</aside>

<!-- v -->

### CP：DCP 按占比合并各卡的结果

![DCP 怎样合并两张卡的注意力结果](/img/in-post/multi-gpu-scaling-strategies-dcp-merge.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#六cp长上下文按-token-切](/multi-gpu-scaling-strategies.html#六cp长上下文按-token-切)。PCP 让几张卡分着读 prompt，每张卡最后都有完整的 KV，省时间不省显存；DCP 让几张卡分着存 KV，复用 TP 的卡。合并时先交换 softmax 的分母：20 × 2/8 + 30 × 6/8 = 27.5。vLLM v0.35.0 没有用 Ring Attention。
</aside>

<!-- v -->

### 卡的编号：TP 在最里层，走最快的链路

![TP=2 × PP=2 × DP=2 在两台 4 卡机器上的编号](/img/in-post/multi-gpu-scaling-strategies-tp-pp-dp-rank-layout.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/multi-gpu-scaling-strategies.html#七组合起来卡怎样编号通信走哪条路](/multi-gpu-scaling-strategies.html#七组合起来卡怎样编号通信走哪条路)。总卡数 = DP × PP × PCP × TP。TP 组 [0,1] [2,3] [4,5] [6,7]，每层 2 次；PP 组 [0,2] [1,3] [4,6] [5,7]，每批 1 次；EP 组 [0,1,4,5] [2,3,6,7] 跨副本，每个 MoE 层 2 次。每个副本一个 EngineCore 和 TP × PP 个 worker。
</aside>

---

## 10 · PD 分离：状态交接需要明确契约

**匹配≠就绪、算完≠可回收；分离换来配置自由与交接成本**

![Prefill 与 Decode 分离下的 KV 传输、执行与资源干扰时间线](/img/in-post/prefill-decode-disaggregation-overlap-timelines.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/prefill-decode-disaggregation.html](/prefill-decode-disaggregation.html)。分离后 P、D 两侧仍各自管理本地计算与内存；Connector 管状态交接，外围编排连接请求与池级资源。
</aside>

<!-- v -->

### 一次交接的时间线：可寻址不等于可读，算完不等于可回收

![PD 分离一次 NIXL pull 交接：P 源块、KV 传输与 D 目标块和请求状态的逐时刻变化](/img/in-post/prefill-decode-disaggregation-handoff-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /prefill-decode-disaggregation.html 三.1.3，原文里这张图可以逐步播放。prompt 40 token、block_size 16，3 块：P 的源块 17 18 19 从 t1 保留到 t6；D 在 t2 分到 5 6 7、请求进入 `WAITING_FOR_REMOTE_KVS`，READ 完成（t4）才可读；`_update_waiting_for_remote_kv` 把 `num_computed_tokens` 从 40 退到 39，状态改回 `WAITING`（抢占过的改回 `PREEMPTED`），t5 重算第 40 个 token 得到首 token。t2～t6 同一份 KV 同时占两侧显存。
</aside>

---

## 11 · KV 分层与共享：显存放不下的 KV 去哪里

**常驻、换出、丢弃重算：等得越久、上下文越长，换出越合算**

![三种 KV 处理策略下 HBM 占用随时间的变化](/img/in-post/tiered-and-shared-kv-cache-strategies-hbm-timeline.svg){: style="max-height: 420px"}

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
| 重算（8×H100，40% 利用率） | 约 89 ms | — |

**时间都随长度成比例增长；短前缀输在固定开销上。**

<aside class="notes" markdown="1">
原文：[/tiered-and-shared-kv-cache.html#三取回还是重算每一层要多久](/tiered-and-shared-kv-cache.html#三取回还是重算每一层要多久)。Llama-3-70B，每 token 320 KiB，2000 token 约 655 MB，每卡约 82 MB。假设固定开销 5 ms，走 RDMA 要 131 个 token 以上才合算。
</aside>

<!-- v -->

### 查找：从左往右，第一块哪里都没有就停

![一次前缀查找：8 块分别落在 GPU 显存、CPU 内存、磁盘和未命中](/img/in-post/tiered-and-shared-kv-cache-lookup-walk.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[/tiered-and-shared-kv-cache.html#3-找从左往右一块一块查](/tiered-and-shared-kv-cache.html#3-找从左往右一块一块查)。块写满就异步拷到 CPU，默认只存 prompt 的块。b5 只在磁盘上，要先搬到 CPU，这期间查找返回 `None`，请求留在等待队列；从 CPU 往显存搬时请求处于 `WAITING_FOR_REMOTE_KVS`，GPU 照常算别的请求。
</aside>

<!-- v -->

### 多个实例共用一份 KV

- 键是内容哈希；模型、块大小、并行方式也一致，才读得到同一份
- 三种共享：共享文件系统 `fs`、对象存储 `obj`、点对点 `p2p`
- 路由把**排队 + 取回 + 剩余计算**加起来，选合计最小的实例
- KV 事件 `BlockStored` / `BlockRemoved` 告诉路由每块在哪

<aside class="notes" markdown="1">
原文：[/tiered-and-shared-kv-cache.html#五多个实例共享一份-kv](/tiered-and-shared-kv-cache.html#五多个实例共享一份-kv)。并行度不同也想共享，两边都要开 `canonical_layout`。
</aside>

---

## 12 · 请求形态的扩展：multi-LoRA 与多模态

**8 个 rank-16 槽位静态占 1.44 GB/卡，与实际加载数无关**

![一个 kernel 按排序后的 token 索引 gather 不同 LoRA adapter 的权重行](/img/in-post/request-shapes-multi-lora-and-multimodal-lora-gather.svg){: style="max-height: 390px"}

<aside class="notes" markdown="1">
原文：[/request-shapes-multi-lora-and-multimodal.html](/request-shapes-multi-lora-and-multimodal.html)。变化段的第一篇，属于请求级变化：同一个 batch 里每个请求都可能带自己的 LoRA、带几张图片，引擎必须逐请求处理；模型类经 `SupportsLoRA` / `SupportsMultiModal` 声明能力，引擎据此启用对应路径（完整机制在《模型适配》）。LoRA FLOPs 只多 0.2%，但每步多 1,120 次 kernel launch；图片贵在持续驻留的 KV，而不是短命的 encoder 输出。
</aside>

<!-- v -->

### multi-LoRA kernel：点名单、gather、shrink、expand

![multi-LoRA kernel 从点名单元数据到 shrink、expand（6 个 token、max_loras = 3）](/img/in-post/request-shapes-multi-lora-and-multimodal-lora-kernel-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /request-shapes-multi-lora-and-multimodal.html 二.2，原文里这张图可以逐步播放。token_lora_mapping = [1, 1, 2, −1, −1, 1]：稳定排序得点名单 [3, 4, 0, 1, 5, 2]；unique 得 active_lora_ids = [−1, 1, 2, −1]、num_tokens_per_lora = [2, 3, 1, 0]；前缀和 lora_token_start_loc = [0, 2, 5, 6, 0]。grid 第三维默认 max_loras + 1 = 4，lora_idx 0 和 3 读到 −1 直接 return；开 specialize_active_lora 时取不同值个数 3，向上取到捕获档位 [1, 2, 4] 里的 4。lora_idx 1 gather 第 0、1、5 行，lora_idx 2 gather 第 2 行；shrink 写 fp32 buffer（乘 scale），expand 乘 B 后加回 y，第 3、4 行只有基座 Wx。
</aside>

<!-- v -->

### adapter 在磁盘、CPU 层、GPU 槽位之间换入换出

![adapter 在磁盘、CPU LRU 与 GPU 槽位之间换入换出（max_loras = 2、max_cpu_loras = 3）](/img/in-post/request-shapes-multi-lora-and-multimodal-lora-lru-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /request-shapes-multi-lora-and-multimodal.html 二.3，原文里这张图可以逐步播放。请求流 a；b；a,b；c；a；d。GPU 层淘汰只把 lora_index_to_id 置 None，旧权重留在槽里，到下次换入才 reset_lora 清零；adapter 仍在 CPU 层，所以步 5 的 a 只 H2D、不读盘。CPU 层淘汰才真正丢弃：步 6 先读盘校验 d（CPU 侧暂时 4 个），再淘汰最旧的 b。读盘 4 次（步 1、2、4、6），只 H2D 1 次（步 5），零拷贝 1 次（步 3）。
</aside>

<!-- v -->

### 多模态：图片 token 的 KV 成本

![占位区间、embedding 掩码、encoder 输出下标与 chunk 窗口对齐](/img/in-post/request-shapes-multi-lora-and-multimodal-placeholder-align.svg){: style="max-height: 400px"}

**一张图 encoder 输出 9–22 MB，它占的 KV 184–438 MB，约 20 倍**

<aside class="notes" markdown="1">
原文：[/request-shapes-multi-lora-and-multimodal.html](/request-shapes-multi-lora-and-multimodal.html)。图片示例 576 或 1,369 个 token；encoder 输出短命，KV 在生成期间持续驻留。
</aside>

---

## 13 · 输出在变：采样参数与结构化输出

**同一 batch 每行按自己的采样参数；grammar 变成每步一张 16 KB / 行的 bitmask**

![结构化输出生效的四个位置](/img/in-post/decoding-extensions-structured-output-positions.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/output-changes-sampling-and-structured-output.html](/output-changes-sampling-and-structured-output.html)。采样参数改分布本身、结构化输出改分布的支撑集；参数按 batch 维张量向量化，penalties 每步搬历史输出；grammar 在调度器侧异步编译，与投机解码同开时逐个 draft 位置对账；TP 下每个 rank 都拿到完整 logits、各自采样，GrammarOutput 广播到所有 worker。（版本提示：Model Runner V2 有独立采样器 `vllm/v1/worker/gpu/sample/` 和新的 logits processor 接口；结构化输出的调度器侧不变。）
</aside>

<!-- v -->

### 两类输出变化落在哪几层

| 层 | 采样语义 | 结构化输出 |
|---|---|---|
| API | 校验参数；开投机时拒绝 `min_p` / `logit_bias` | 校验 schema、选后端 |
| Scheduler | —— | 异步编译 grammar、每步填 bitmask、推进 FSM |
| KV Cache | —— | —— |
| ModelRunner / Sampler | 每请求参数按行向量化 | GPU 上按行打掩码 |
| 多卡 | TP 每 rank 各自采样；PP 末 stage 采样 | `GrammarOutput` 广播给所有 worker |
| PD 分离 | 参数随请求交接 | P、D 各编译一次，都落在 TTFT 上 |

<aside class="notes" markdown="1">
原文：[/output-changes-sampling-and-structured-output.html#5-变化落在哪几层](/output-changes-sampling-and-structured-output.html#5-变化落在哪几层)。KV Cache 一行是空的，这本身就是结论：输出语义的变化不影响状态怎么存，不同参数、不同 grammar 产生的都是普通 token，KV 与 prefix cache 不需要多一个键（对比《请求形态的扩展》：LoRA 和多模态都要往块哈希里加 `extra_keys`）。代价：采样语义几乎为零，值得算的是 penalties（每步两张 `[B, V+1]` int64 直方图 + 历史输出上传）和 `seed`；结构化输出几乎全在 CPU 与 TTFT——编译、每步填 bitmask、FSM 推进，GPU 只有一个掩码 kernel。batch=64 全开 JSON：每步 H2D 64 × 16 KB = 1 MB。
</aside>

<!-- v -->

### Sampler 流水线：先共用、再分叉、按行合流

![Sampler 的流水线：batch 2 行、词表 6 个 token 逐段处理](/img/in-post/output-changes-sampling-and-structured-output-sampler-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /output-changes-sampling-and-structured-output.html 二.2，原文里这张图可以逐步播放。r0 greedy、`logit_bias` 给 t3 加 1.5：1 + 1.5 = 2.5 超过 t1 的 2，greedy 从 t1 变成 t3，所以 bias 排在 greedy 之前。r1 的 t2 扣 presence 0.5：2.4 → 1.9；温度 0.8 后 top-k = 3 砍掉 t1、t4、t5，top-p = 0.9 再砍 t3（升序累加 0.074 ≤ 0.1）；除以 Exp(1) 噪声后 1.018 > 0.659，抽到 t2。greedy 行温度先换成 1，也被抽了一次（t0），最后 `torch.where` 按温度取 greedy，得到 [3, 2]。
</aside>

<!-- v -->

### 投机解码下：每个 draft 位置一行 bitmask

![投机解码下沿 draft 逐行填 bitmask、rollback、再按实际输出推进](/img/in-post/output-changes-sampling-and-structured-output-spec-bitmask-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /output-changes-sampling-and-structured-output.html 三.4，原文里这张图可以逐步播放。grammar `{"n": <整数>}`，已输出 `{"n":`，draft [4, 2, }]：按 S0 填 row 0（只允许数字），`accept_tokens` 假设推进到 S1、S2 填 row 1、row 2（数字和 }），推进到 S3 填 bonus 行（只允许 EOS），然后 `rollback(3)`。GPU 上接受 4、2，拒绝 }，recovered token 按 row 2 采到 7；调度器 num_accepted = 2、num_rejected = 1，`accept_tokens([4, 2, 7])` 推进到 `{"n":427`。
</aside>

<!-- v -->

### 多卡与 PD 下：谁采样、grammar 在哪编译

- **TP**：logits all-gather 到每个 rank，各 rank 用同一种子各自采样，只有 `output_rank` 回复
- **PP**：只有末 stage 采样；异步调度下把采出的 token 广播回其他 stage
- **DP**：每个 DP rank 自己的调度器编译 grammar，同一 schema 打到 4 个 rank 编译 4 次
- **PD**：P、D 两侧各编译一次 grammar；D 上编译排在 KV 拉取之前，串行

<aside class="notes" markdown="1">
原文：[/output-changes-sampling-and-structured-output.html#四多卡与-pd-分离下的适配](/output-changes-sampling-and-structured-output.html#四多卡与-pd-分离下的适配)。TP：`lm_head` 按词表切，`Platform.use_all_gather()` 默认 True，CUDA 平台每个 rank 都得到完整 `[num_tokens, V]`；`sample_tokens(grammar_output)` 经共享内存一次广播；各 rank 自己采是为了让下一步输入直接留在本 rank 的 `InputBatch`，省一次广播，前提是 `set_random_seed(model_config.seed)` 对齐随机状态。例子 batch=64、TP=8：完整 bf16 logits 约 16 MB、每卡贡献 2 MB，all-gather 在 NVLink 上几十微秒。`external_launcher` 下每个 TP rank 一个调度器，异步编译会让各 rank 状态转换时刻不同而死锁，所以改同步编译。PD（NIXL toy proxy）：P 收到 `max_tokens=1` 的请求，同样等 grammar 就绪才调度、用掩码采出一个会被丢弃的 token；P 上的编译落在 $$Q_P$$，D 上的串在 $$T_{\text{handoff}}$$ 前。缓解：xgrammar 缓存让重复 schema 几乎免费；proxy 可在发往 P 的请求里去掉结构化输出参数。
</aside>

---

## 14 · 线上调优：先看碰到了哪道限制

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

### 预算调大 4 倍：吞吐多 5%，卡顿变成 3.8 倍

![两种 token 预算下，4 个新 prompt 怎样分到各步](/img/in-post/tuning-from-symptoms-to-parameters-token-budget.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[/tuning-from-symptoms-to-parameters.html#1-token-预算吞吐换卡顿](/tuning-from-symptoms-to-parameters.html#1-token-预算吞吐换卡顿)。64 个请求在生成，同时来了 4 个 2050 token 的 prompt。预算 2048：最长一次卡顿 99 ms，Total 20.3k tok/s；预算 8192：376 ms，21.4k tok/s，Output Tokens/s 反而从 764 降到 329。聊天类服务按 ITL 上限反推预算。
</aside>

<!-- v -->

### 名额：默认值不会替你守住延迟目标

| 一步里的请求数 | TPOT | Output Tokens/s | KV 用 fp8 的 TPOT |
|---:|---:|---:|---:|
| 64 | 10.1 ms | 6.3k | 9.2 ms |
| 128 | 11.9 ms | 10.7k | 10.1 ms |
| 256 | 15.6 ms | 16.4k | 11.9 ms |
| 512 | 23.0 ms | 22.3k | 15.6 ms |

**目标 15 ms：最多约 234 个请求；KV 用 fp8，约 468 个**

<aside class="notes" markdown="1">
原文：[/tuning-from-symptoms-to-parameters.html#2-名额吞吐换每个字的速度](/tuning-from-symptoms-to-parameters.html#2-名额吞吐换每个字的速度)。Llama-3-70B、8×H100、TP=8。`max_num_seqs` 默认 1024，这个例子碰不到：约 550 个请求就装满每张卡 50 GiB 的 KV 池，那时 TPOT 约 24 ms。fp8 的代价在精度，要用自己的评测集确认。
</aside>

<!-- v -->

### 长 prompt 慢 8%，短问题从 1.5 秒降到 0.2 秒

![长 prompt 与短问题怎样分每一步的预算](/img/in-post/tuning-from-symptoms-to-parameters-long-prompt.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[/tuning-from-symptoms-to-parameters.html#3-长-prompt让它慢一点短的快很多](/tuning-from-symptoms-to-parameters.html#3-长-prompt让它慢一点短的快很多)。预算 8192，32768 token 的长文档先到，200 token 的短问题后到。`long_prefill_token_threshold` 设为 2048：长 prompt 从 1.52 秒变成 1.64 秒，正在生成的请求卡顿从 376 ms 降到约 100 ms。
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

## 15 · 模型适配：变化落在哪一层

**模型变化按「算什么 / 状态长什么样 / 怎么算」落到模型层、运行时层、算子层**

| 模型变化 | 模型层 | 运行时层 | 算子层 |
|---|---|---|---|
| 激活、归一化 | 组合公共层 | 不动 | 缺算子时加 `CustomOp` |
| MLA | MLA attention 层 | `MLAAttentionSpec` | MLA 专用后端 |
| Mamba / 混合 | `IsHybrid` 声明 | `MambaSpec` 定长状态 | mamba 算子切图 |
| MoE | `FusedMoE` + 路由 | EP 组、EPLB | fused MoE、All-to-All |
| MTP | `DeepSeekMTP` 类 | 回退 `num_computed_tokens` | `RejectionSampler` |
| 新量化 | 不改 | 只有 KV 量化要改 | `LinearMethodBase` 子类 |

<aside class="notes" markdown="1">
原文：[/model-adaptation-architecture.html#2-新模型差异如何向下游扩散](/model-adaptation-architecture.html#2-新模型差异如何向下游扩散)。四种外部变化里的第三种，进入部署级变化：模型在实例启动时就定下，引擎要在接口层把它隔离。表从上往下越来越贵：前两行停在模型层或只多一个后端选项；MLA、Mamba 改了"状态长什么样"，调度器算显存的方式跟着变；MoE、MTP 改了"一步怎么执行"，牵动并行和调度。MTP 不是事务式回滚：被拒位置的 KV 留在原地，下一步覆盖；MoE 也不往 `SchedulerOutput` 加字段。《请求形态的扩展》用到的 `SupportsLoRA` / `SupportsMultiModal` 就是这里的能力声明，在两个时间点检查：启动时注册表在子进程里查类、写进 `_ModelInfo`（不支持 PP 却开 PP 启动即报错），Worker 加载后对实例做 `isinstance`（要不要包 LoRA 层、挂 EPLB）。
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
        INIT["<b>initialize_model</b><br/>这时才 import 模型文件"]
        LW["<b>load_weights</b><br/>AutoWeightsLoader + WeightsMapper"]
        WRAP["<b>按能力包装</b><br/>isinstance：LoRA、EPLB、CUDA Graph"]
        SPEC["<b>get_kv_cache_spec</b><br/>逐层收集 KVCacheSpec"]
        INIT --> LW --> WRAP --> SPEC
    end
    P1 --> P2
```

<aside class="notes" markdown="1">
原文：[/model-adaptation-architecture.html#1-接入链路全景](/model-adaptation-architecture.html#1-接入链路全景)，原图每个方框还列了字段，这里只留方框标题与一句话。Worker 里在 `initialize_model` 之前是 `GPUModelRunner.load_model` → `get_model_loader`，`load_weights` 之后有加载后处理（`track_weights_loading`、`process_weights_after_loading`）。主进程按 `architectures` 查注册表，`_ModelInfo` 按源码 hash 缓存，未命中才在子进程里 import 模型类做 Protocol 检查；Worker 里 `resolve_model_cls` 才真正 import 模型文件，`load_weights` 经 `AutoWeightsLoader` + `WeightsMapper` 改名，每个参数的 `weight_loader` 切出本 rank 的一片；有参数没被加载就报错。新模型的验收阶梯 10 级，每级只加一个变量。
</aside>

<!-- v -->

### MLA：状态表示变了，运行时层最贵

![模型适配中的 KV Cache 与 latent 表示变化](/img/in-post/model-adaptation-kv-vs-latent.svg){: style="max-height: 400px"}

**MLA 每 token 存 512 维 latent + 64 维 RoPE key，`get_num_kv_heads()` 返回 1。**

<aside class="notes" markdown="1">
原文：[/model-adaptation-architecture.html#1-mla从注意力优化到-kv-cache-协议扩展](/model-adaptation-architecture.html#1-mla从注意力优化到-kv-cache-协议扩展)。MLA 落在三层：模型层的 `DeepseekV2MLAAttention` + `MultiHeadLatentAttentionWrapper`，运行时层的 `MLAAttentionSpec`（1 个"头" × 576 维），算子层的一族 MLA 后端，prefill、decode 两条计算路径。
</aside>

---

## 16 · 硬件解耦：Platform 是边界，不是万能胶

**核心依赖抽象能力而非具体芯片；OOT 靠主仓库的稳定契约**

![Platform 按硬件与能力派发 Attention Backend、Worker 与算子实现](/img/in-post/hardware-abstraction-platform-dispatch.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/hardware-abstraction-and-portability.html](/hardware-abstraction-and-portability.html)。四种外部变化的最后一种：输入、输出、模型都还是软件侧的变化，硬件也是部署级、实例启动时定下。Platform 是硬件能力中心，不是所有底层组件的唯一父类；Serving Core、抽象契约、平台实现、硬件运行时与 Kernel 形成多层边界。
</aside>

---

## 17 · vLLM 与 SGLang：同一请求，两种状态组织

| 维度 | vLLM v0.27.1 | SGLang v0.5.18 |
|---|---|---|
| 出发点 | PagedAttention：显存碎片 → 块 | RadixAttention：前缀复用 → 树 |
| 调度 | 一个调度器，token 预算，无阶段 | 每 rank 一份调度器，prefill 优先 |
| KV | block hash、`block_table` | RadixCache、`req_to_token` |
| 进程 | SchedulerOutput 跨进程到 WorkerProc | Scheduler 与 ModelRunner 同进程 |

**一句话：vLLM 是“一个调度器 + 块”，SGLang 是“N 个相同调度器 + 树”。**

<aside class="notes" markdown="1">
原文：[/vllm-vs-sglang.html](/vllm-vs-sglang.html)。两边功能面已重叠；结构差异来自状态归属与最初要解决的问题，而非单一 benchmark 排名。版本以正文标注的 vLLM v0.27.1 与 SGLang v0.5.18 为准。
</aside>

<!-- v -->

### SGLang：槽、`req_to_token` 与基数树

![SGLang 的 token 槽、req_to_token 与基数树：插入、命中切节点、解锁、驱逐](/img/in-post/vllm-vs-sglang-radix-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /vllm-vs-sglang.html 五.2，原文里这张图可以逐步播放。page_size = 1、12 个槽：r1 = a b c d e 未命中，分到槽 1–5 和第 4 行，prefill 后插进树（lock_ref 1）；r2 = a b c x y 命中 3 个，`_split_node` 切成 a b c 与 d e，`inc_lock_ref` 让 a b c 变 2，只为 x y 要槽 6、7，第 3 行前 3 列抄槽 1–3；r1 结束，d e 的 lock_ref 降到 0；r3 = p q r s t u 要 6 个槽、空闲只有 5 个，`evict(1)` 驱逐唯一的无锁叶子 d e，槽 4、5 接到空闲列表尾部，r3 分到槽 8–12 和 4，复用第 4 行。
</aside>

<!-- v -->

### CPU / GPU 重叠：上一轮的 token 怎么进下一轮

![SGLang overlap scheduler 与 vLLM async_scheduling 的三轮时间线](/img/in-post/vllm-vs-sglang-overlap-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /vllm-vs-sglang.html 四.4，原文里这张图可以逐步播放。SGLang：GPU 跑第 N 轮时 CPU 处理第 N−1 轮结果、组第 N+1 轮，下一轮 `input_ids` 留空；采出的 token 按 `req_pool_idx` 写进 `FutureMap.output_tokens_buf`，下一轮 forward 入口取 `output_tokens_buf[batch.req_pool_indices]`。vLLM：调度器排第 2 步时第 1 步结果还没回来，`num_output_placeholders` 1 → 2；worker 把留在 GPU 上的 `prev_sampled_token_ids` 拷进 `input_ids`，结果回到调度器后占位减为 1。
</aside>

---

## 18 · Serving 的下一站：分布式智能操作系统

**四转变：配置→自动计划、缓存→分布式状态、执行→多阶段、目标→Goodput**

![AI Serving Operating System 的计算、状态与编排层次](/img/in-post/future-of-serving-infra-ai-serving-os-layers.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文：[/future-of-serving-infra.html](/future-of-serving-infra.html)。未来系统还要管理可编排计算、可迁移状态、可恢复请求、异构资源和动态执行计划；vLLM 当前代表 Runtime 层。多阶段执行不止 PD：encoder 独立成池（交给 P 的 encoder 输出比 KV 小约 20 倍）、多模型级联与路由，每个阶段各出一份执行计划；多租户时 Goodput 里每个租户各一项 SLO。
</aside>

---

## 同一个请求的五笔账

| 篇 | 这个请求遭遇了什么 | 数字 |
|---|---|---|
| 06 | KV 切成块，125 个 system prompt 块可复用 | 147 块 / 734 MiB |
| 05 | 没有 prefill 阶段，被持续发放 token 额度 | chunk=512 分 5 段 |
| 07 | 97% 的时间花在 300 步 decode 上 | 92 ms + 3,000 ms |
| 09 | 每生成一个 token 在 8 卡间合并 | 160 次、共 2.5 MiB |
| 10 | 拆成 PD 两池，KV 跨节点搬一次 | 641 MB ≈ 13 ms |

**没有哪一个数字能单独说明问题，合在一起才是系统。**

<aside class="notes" markdown="1">
系列总结第三章第 1 节：[/deep-dive-into-vllm-series-recap-and-self-test.html#1-一个请求的五笔账与各环节耗时量级](/deep-dive-into-vllm-series-recap-and-self-test.html#1-一个请求的五笔账与各环节耗时量级)。同一节还有一张 Llama-2-7B / A100 单卡口径的各环节耗时量级表：权重读取 13.5 GB ÷ 2.0 TB/s ≈ 6.6 ms；decode 一步 batch 1 为 8–12 ms、batch 32 为 10–18 ms（不是 ×32），吞吐 ~100 → ~2,000 tok/s；ITL 稳态下约等于 TPOT，反映的是波动。
</aside>

---

## 两条判断贯穿十八篇

- **KV 是一切约束的源头**：并发上限、抢占、前缀复用、Decode 带宽与 PD 交接。
- **调度单位是 token**：budget、chunk、投机 lookahead 与 encoder 预算都围绕 token 推进。

<aside class="notes" markdown="1">
系列总结：[/deep-dive-into-vllm-series-recap-and-self-test.html](/deep-dive-into-vllm-series-recap-and-self-test.html)。《系列总结与通关自测》回顾十八篇正文并提供通关自测。
</aside>

---

## 每个对象活多久：只有三档

| 活多久 | 有哪些对象 |
|---|---|
| **整个实例** | 权重分片、KV 池、CUDA Graph 与它的固定输入 buffer、adapter 槽位、平台对象 |
| **整个请求** | 请求对象与它在执行侧的镜像、块号列表、输出解析器的流式状态 |
| **一步** | 调度结果、token 预算、输入张量与 slot_mapping、结构化输出的掩码 |

**跨档的只有两个特例：KV 块，和 PD 分离的源块。**

<aside class="notes" markdown="1">
系列总结第三章第 2 节的全系列对象总表：[/deep-dive-into-vllm-series-recap-and-self-test.html#2-全系列的对象总表谁创建活在哪一侧活多久谁能看见](/deep-dive-into-vllm-series-recap-and-self-test.html#2-全系列的对象总表谁创建活在哪一侧活多久谁能看见)。那张表按各篇的对象表合成，共 15 行，每行写明谁创建、活在哪一侧、活多久、谁能看见。两个跨档特例的细节：KV 块住在实例级的池子里，却按请求级的节奏分配与归还；PD 分离里 P 侧的源块由对端决定何时释放，比 P 侧的请求活得久。另外两条结论：显存里住着五样长期对象（权重、KV 池、CUDA Graph、adapter 槽位、激活峰值），它们互相挤占，而其中只有 KV 池是「越大越好」的，这是启动参数之间那些反直觉联动的来源；真正的 KV 张量从头到尾没动过——分页、复用、驱逐、抢占改的都是 CPU 侧那些块对象的字段和块号列表，唯一的例外是 PD 分离里跨机器的那次真实拷贝。
</aside>

---

## 常见误区

- “最大 batch 就是目标”——目标是在 SLO 下的 Goodput。
- “TTFT 等于 Prefill 时间”——TTFT 包含排队。
- “Prefix Cache 按 token 复用”——复用单位是完整块。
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
正文顺序为 01–17；系列总结与自测编号为 18。所有结论与数字以对应正文为准。
</aside>
