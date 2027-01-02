---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（16）：线上调优：从症状到参数
subtitle: "Tuning vLLM in Production: From Symptoms to Parameters"
tags: [AI, AI-Infra, Inference]
catalog: true
date: 2026-07-10
updated: 2027-01-02
---

> **更新 @2026-12-25**：本文引用的是 vLLM v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

> **版本说明**：参数名、默认值和指标名以 vLLM v0.35.0（tag `4cc0dd4`）为准。算例里的时间是估算，用来看方向和量级，上线前要在自己的负载上测一遍。

服务上线以后，常见的求助是这样的：「TTFT 突然高了，把 `max_num_seqs` 调大有用吗？」答案是看情况。如果请求在等名额，有用；如果是显存放不下，调大只会更糟。

vLLM 有上百个参数，逐个试是试不完的。好在症状和参数之间隔着的东西，前面各篇都讲过了：调度器每一步怎样分配 token，KV 占多少显存，一步为什么是这么长。本篇把它们串起来用。

> **一个指标变差了，怎样找到该动的参数？[^q0] 动了以后，代价会出现在哪里？[^q1] 上线以后看哪些指标，才能赶在用户抱怨之前发现问题？[^q2]**

## 一、总览：先定位，再动手

### 1. 本篇的主线：限制 → 定位 → 算账 → 监控

同一个症状可能来自完全不同的限制，所以要先知道系统里有哪几道限制，再从指标判断碰到了哪一道，最后才动参数。动之前先算一下代价，动完以后靠监控验收。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先认清限制，再定位、算账、监控
flowchart TB
    subgraph FIND["找到该动的参数（第二、三章）"]
        direction TB
        C2["<b>一个请求会碰到四道限制（第二章）</b><br/>• 入口、名额、每步预算、KV 池<br/>• 每个参数只管其中一道"]
        C3["<b>从症状定位到限制（第三章）</b><br/>• TTFT 先拆成排队和读 prompt<br/>• ITL 先分清均值高还是 P99 高"]
        C2 -- "知道有哪些限制，才能判断碰到了哪一道" --> C3
    end
    C4["<b>动手之前先算账（第四章）</b><br/>• 六笔账，每笔都是拿一个指标换另一个<br/>• 合起来，给一个服务定出一组参数"]
    C5["<b>上线以后看什么（第五章）</b><br/>• 九个面板、五条告警<br/>• 服务端的数和压测的数差在哪"]
    FIND -- "找到了参数，还不知道该调多少" --> C4
    C4 -- "调完要验收，之后负载还会变" --> C5
    C5 -. "指标又变差了" .-> FIND
    classDef find fill:#eef5ff,stroke:#5880b4
    classDef cost fill:#fff8e1,stroke:#f9a825
    classDef watch fill:#eff9f4,stroke:#4b9477
    class C2,C3 find
    class C4 cost
    class C5 watch
```

**说明**：

- [第二章](#二一个请求会碰到四道限制)按请求走过的路，把常用参数归到四道限制上；
- [第三章](#三从症状定位到限制)给出排查图、两个完整的排查例子和按症状分组的对照表；
- [第四章](#四动手之前先算账)用 Llama-3-70B 的例子算六笔账，最后定出一组参数；
- [第五章](#五上线以后看什么)是 `/metrics` 里的指标、看板和告警。

指标本身怎样定义、怎样压测，见[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一个请求会碰到四道限制 | 入口、名额、每步预算、KV 池<br/>常用参数与默认值 |
| 三 | 从症状定位到限制 | 排查图<br/>两个排查的例子<br/>症状对照表<br/>PD 分离部署的症状 |
| 四 | 动手之前先算账 | token 预算、并发、长 prompt、抢占、显存、入口限流<br/>合起来定一组参数 |
| 五 | 上线以后看什么 | 指标名、与压测的差别、看板、告警 |
| 六 | 本文小结 |  |
| 七 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、一个请求会碰到四道限制

### 1. 四道限制，各有各的参数

![一个请求碰到的四道限制，以及管每道限制的参数](/img/in-post/tuning-from-symptoms-to-parameters-limits.svg)

**说明**：

- **① 入口**：API Server 决定收不收。默认来者不拒，队伍可以无限长。
- **② 名额**：同时在处理的请求有上限，满了就在等待队列里排着。
- **③ 每步预算**：GPU 每一步能处理的 token 有上限。先给正在生成的请求，每个 1 个；剩下的给读 prompt 的请求（[《Scheduler》](/scheduler-batch-and-fairness.html)）。
- **④ KV 池**：每个请求的 KV 都要有地方放，而且边生成边变大（[《KV Cache》](/kv-cache-memory-core.html)）。

②、③、④ 同时起作用，先碰到哪一道，就停在哪一道。去调一道没碰到的限制，什么都不会变。

> [!NOTE] Java 经验参照：名额不等于并发
>
> `max_num_seqs` 很像线程池的最大线程数，照这个经验，调大它就能提高并发。差别在 KV 池：线程池里一个任务占一个线程，这里一个请求占多少显存取决于它有多长，而且一边跑一边涨。名额给到 1024，显存却只放得下 550 个，真正的并发就是 550。

### 2. 常用参数与默认值

| 限制 | 参数 | 默认值 | 作用 |
|---|---|---|---|
| 入口 | `--max-num-queued-reqs` | 不限 | 没做完的请求（等待的加正在处理的）达到这个数，新请求返回 503 |
| ^^ | `--max-num-queued-tokens` | 不限 | 还没读完的 prompt 达到这么多 token，新请求返回 503 |
| 名额 | `--max-num-seqs` | 70 GB 以上显存的卡 1024，其他 256 | 同时处理的请求数上限。每个请求的缓冲区和 CUDA Graph 也按它准备 |
| ^^ | `--max-num-active-seqs` | 等于 `max_num_seqs` | 只降低名额，不缩小 CUDA Graph 的档位 |
| 每步预算 | `--max-num-batched-tokens` | 在线服务：H100、H200 是 8192，160 GB 以上的卡 16384，其他 2048 | 每一步最多处理多少 token |
| ^^ | `--long-prefill-token-threshold` | 0（不限） | 一个请求每步最多读多少 prompt token |
| KV 池 | `--kv-cache-dtype` | 跟随模型 | 设成 `fp8`，每个 token 的 KV 减半 |
| ^^ | `--max-model-len` | 模型支持的长度 | 单个请求最长多少 token |
| ^^ | `--watermark` | 0 | 接新请求时，留出这个比例的空闲 block |
| ^^ | `--gpu-memory-utilization` | NVIDIA 卡上通常是 1.0 | 这个实例最多用多少显存，一般不用设，见[第四章](#5-显存怎么分默认就够好别往下调) |
| 顺序 | `--scheduling-policy` | `fcfs`，先到先得 | 设成 `priority`，按请求带的优先级排 |

Table: 按四道限制整理的常用参数（vLLM v0.35.0）

A100 虽然有 80 GB 显存，默认值按「其他」那一档走，因为实测预算太大反而降低吞吐。`--performance-mode throughput` 会把没有手动设的预算和名额都翻倍，适合离线任务。

## 三、从症状定位到限制

### 1. 排查图：先拆开，再碰参数

vLLM 把每个请求的时间分成排队、读 prompt（prefill）、生成（decode）三段，各有一个指标。下图按这几个指标往下走，方框里是第一个值得试的办法：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：延迟变差时的排查顺序与第一个要试的参数
flowchart LR
    S{"哪个指标变差？"}
    S -->|TTFT| T{"排队和读 prompt<br/>哪段变长？"}
    T -->|两段都不长| A1["<b>时间花在 API Server</b><br/>• 看套模板和分词用了多久<br/>• 调大 api_server_count"]
    T -->|排队| Q{"碰到了哪道限制？"}
    Q -->|"等待原因是 deferred"| Q0["<b>在等别的东西</b><br/>• LoRA 名额、KV 传输<br/>• 或 schema 编译"]
    Q -->|"KV 用量接近 1"| Q1["<b>KV 池放不下</b><br/>• KV 用 fp8<br/>• 或者加副本"]
    Q -->|"处理中 = max_num_seqs"| Q2["<b>名额用完了</b><br/>• TPOT 有余量就调大<br/>• 没有余量就加副本"]
    Q -->|"两样都有余量"| Q3["<b>预算被长 prompt 占满</b><br/>设 long_prefill_token_threshold"]
    T -->|读 prompt| P{"前缀命中率下降了？"}
    P -->|是| P1["<b>前缀没复用上</b><br/>• 查 prompt 开头有没有变<br/>• KV 池是不是太挤"]
    P -->|否| P2["<b>要读的 token 太多</b><br/>• 调大每步预算<br/>• 加张量并行"]
    S -->|"ITL / TPOT"| I{"均值高，还是只有 P99 高？"}
    I -->|均值高| I1["<b>每一步都慢</b><br/>• 减少名额<br/>• KV 用 fp8"]
    I -->|"只有 P99 高"| R{"有请求被抢占吗？"}
    R -->|有| R1["<b>退出后重算</b><br/>• 扩大 KV 池<br/>• 设 watermark"]
    R -->|没有| R2["<b>大段 prompt 混进了同一步</b><br/>• 调小每步预算<br/>• 或 PD 分离"]
```

**说明**：

- **TTFT 先拆成两段**，因为原因完全不同。排队长，说明请求还没开始算，卡在某道限制上；读 prompt 长，说明已经在算了，只是要算的多或者算得慢。
- **两段都不长，TTFT 却高**，时间花在请求进引擎之前。TTFT 从 API Server 收到请求、开始套模板时算起，排队时间从请求进引擎才开始算，中间差的就是套模板、分词和处理图片。`request_render_duration_seconds` 记的是这一段。
- **先看等待的原因**。`num_requests_waiting_by_reason` 分 `capacity` 和 `deferred` 两种。`deferred` 是在等 LoRA 名额、KV 传输或 schema 编译，和名额、KV 池都没有关系。
- **ITL 先分均值和 P99**。均值高，每一步都慢，原因是请求多、上下文长；只有 P99 高，是个别几步突然变慢，原因是抢占，或者有新请求的大段 prompt 挤进了同一步。

### 2. 两个例子：TTFT 变长，ITL 偶尔卡顿

两个例子里的看板数字都是假设的，用来演示怎样顺着排查图走。

#### 2.1 TTFT 从 0.8 秒涨到 3 秒

某天下午，TTFT 的 P99 从 0.8 秒涨到 3 秒。看板上的数：

| 指标 | 平时 | 现在 |
|---|---:|---:|
| 排队时间 P95 | 0.3 s | 2.4 s |
| 读 prompt 时间 P95 | 0.2 s | 0.3 s |
| 处理中的请求（上限 1024） | 300 | 380 |
| 等待中的请求 | 0 到 5 | 50 以上 |
| KV 用量 | 0.55 | 0.97 |
| 抢占次数 | 0 | 每分钟几十次 |

Table: 一次 TTFT 变差时，看板上的数

顺着排查图走：

1. **TTFT 的哪一段变长了？** 排队从 0.3 秒涨到 2.4 秒，读 prompt 只多了 0.1 秒。问题在排队。
2. **碰到了哪道限制？** 处理中的请求 380 个，离名额 1024 还远；KV 用量 0.97，而且一直有抢占。是 KV 池。
3. **为什么现在才放不下？** 从 KV 用量反推每个请求有多长：
   - KV 池：每张卡约 50 GiB ÷ 每个 token 40 KiB ≈ 131 万个 token；
   - 平时：131 万 × 55% ÷ 300 个请求 ≈ 2400 个 token；
   - 现在：131 万 × 97% ÷ 380 个请求 ≈ 3350 个 token。

   请求数只多了四分之一，**每个请求却长了 40%**。去查请求长度的分布，发现新上线的功能带了很长的上下文。
4. **先动什么？** 调大 `max_num_seqs` 没有用，名额本来就没用完。最直接的是让 KV 变小：`--kv-cache-dtype fp8`，同样的池子能放两倍的 token，但要先用自己的评测集确认精度。来不及验证，就先加副本，或者把带长上下文的功能分到单独的实例。

![平时和现在的对比：请求数离上限还远，每个请求变长，KV 池快满了](/img/in-post/tuning-from-symptoms-to-parameters-case-kv.svg)

最后还有一步：**动完以后回来看同一组数**。如果排队没有变短，说明判断错了，把参数改回去，再从第一步开始。

#### 2.2 ITL 的 P99 从 95 ms 涨到 370 ms，均值没变

有用户反映「出字的时候偶尔停一下」。看板上的数：

| 指标 | 平时 | 现在 |
|---|---:|---:|
| ITL 均值 | 14 ms | 14 ms |
| ITL 的 P99 | 95 ms | 370 ms |
| 抢占次数 | 0 | 0 |
| 处理中的请求 | 64 | 64 |
| 每步 token 数，最大的一批（`iteration_tokens_total`） | 约 2000 | 约 8200 |

Table: 一次 ITL 变差时，看板上的数

1. **均值高，还是只有 P99 高？** 只有 P99 高，说明多数步照常，少数几步特别慢。
2. **有请求被抢占吗？** 没有。剩下的可能是大段 prompt 混进了同一步。
3. **验证**：最大的那批步从约 2000 个 token 变成约 8200 个，正好是 H100 上的默认预算 8192。去查启动参数，发现换机器时漏掉了 `--max-num-batched-tokens 2048`。
4. **先动什么？** 把预算改回 2048。为什么 8192 对应 370 ms、2048 对应 95 ms，[第四章第 1 节](#1-token-预算吞吐换卡顿)会算。

这个例子里，只看 ITL 均值或 TPOT 什么都发现不了：总的活没有变多，只是挤到了少数几步里。

### 3. 症状对照表

不想走图，也可以按症状直接查。下面五张表列的都是同样四项，指标名省略了 `vllm:` 前缀。

#### 3.1 TTFT 高

| 症状 | 确认方法 | 先动什么 | 代价 |
|---|---|---|---|
| TTFT 高，名额用完 | `num_requests_running` 等于 `max_num_seqs`，KV 有余量 | `max_num_seqs` ↑ | 每步变慢，TPOT ↑ |
| TTFT 高，KV 放不下 | `kv_cache_usage_perc` 接近 1，`num_preemptions` 在涨 | `kv_cache_dtype=fp8`，或加副本 | 精度要验证；机器更多 |
| TTFT 高，读 prompt 慢 | `request_prefill_time_seconds` 变长 | `max_num_batched_tokens` ↑，或张量并行 ↑ | 同一步里生成的请求卡顿更久 |
| 短请求也要等很久 | TTFT 的 P99 远大于 P50，KV 和名额都有余量 | `long_prefill_token_threshold` 设为预算的四分之一 | 长请求自己慢约 4% |

Table: TTFT 高：症状、确认方法与先动的参数

机制见[《Scheduler》](/scheduler-batch-and-fairness.html)和[《KV Cache》](/kv-cache-memory-core.html)，加卡和加副本见[《Multi-GPU》](/multi-gpu-scaling-strategies.html)。

#### 3.2 TPOT、ITL 高，或者频繁抢占

| 症状 | 确认方法 | 先动什么 | 代价 |
|---|---|---|---|
| TPOT 均值高 | 处理中的请求多，上下文长 | `max_num_seqs` ↓，或 `kv_cache_dtype=fp8` | 吞吐 ↓，或精度要验证 |
| ITL 只有 P99 高 | 没有抢占，`iteration_tokens_total` 里有接近预算的大步 | `max_num_batched_tokens` ↓，或 PD 分离 | 新请求读得慢，TTFT ↑ |
| 抢占频繁 | `num_preemptions` 一直在涨 | `kv_cache_dtype=fp8`，`max_num_seqs` ↓，`watermark` 0.01 到 0.05 | 并发 ↓ |

Table: TPOT、ITL 高和频繁抢占：症状、确认方法与先动的参数

抢占和 `watermark` 怎样起作用，见[第四章第 4 节](#4-抢占显存不够时算过的要重算)；PD 分离见[《PD 分离》](/prefill-decode-disaggregation.html)。

#### 3.3 前缀命中率下降

先分清是哪一种：prompt 的开头变了，对不上；还是缓存的 block 被挤掉了。

| 症状 | 确认方法 | 先动什么 | 代价 |
|---|---|---|---|
| 前缀命中率下降，prompt 开头变了 | `prefix_cache_hits` ÷ `prefix_cache_queries` 下降，`kv_block_idle_before_evict_seconds` 没有变短 | 查开头是不是混进了时间戳，工具定义的顺序有没有变 | 要改上游的 prompt 模板 |
| 前缀命中率下降，缓存被挤掉了 | 命中率下降，同时 `kv_block_idle_before_evict_seconds` 变短 | 扩大 KV 池，或开 `kv_offloading_size` | 占用 CPU 内存 |

Table: 前缀命中率下降的两种原因

**说明**：

- **`kv_block_idle_before_evict_seconds` 记的是**：一个 KV block 从分配出来或最后一次命中，到被别的请求占走，隔了多久。
- **用它怎样判断**：比如同一段 system prompt 平均 60 秒来一次。这个时间从 300 秒缩短到 20 秒，说明 block 还没等到下一次就被挤掉了，要扩大 KV 池；如果还是 300 秒，block 一直都在，那就是 prompt 的开头变了。
- **它默认没有**，要加 `--kv-cache-metrics`，默认只抽查 1% 的 block。
- **有多个副本时**，还要查请求有没有按前缀分到同一个副本（[《Multi-GPU》](/multi-gpu-scaling-strategies.html#3-前缀缓存不共享)）。

把 KV 放到 CPU 内存，见[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)。

#### 3.4 用了某个功能以后变慢

| 症状 | 确认方法 | 先动什么 | 代价 |
|---|---|---|---|
| 多个 LoRA 时，部分请求等很久 | `num_requests_waiting_by_reason` 的 `deferred` 一直不为 0 | `max_loras` ↑ | adapter 占用更多显存 |
| 开了投机解码反而变慢 | `spec_decode_num_accepted_tokens` ÷ `spec_decode_num_draft_tokens` 太低，或并发很高 | 每次少猜几个；高并发的实例关掉它 | 低并发时的收益变小 |
| 用了结构化输出，首字变慢 | 只有带 schema 的请求慢，`deferred` 的等待数跟着上涨 | 复用同一个 schema，别每次请求都生成新的 | schema 不能随意变 |
| `n` 大于 1，或要了很多 `logprobs` 以后变慢 | `request_params_n` 里大于 1 的变多；`logprobs` 没有指标，要查请求日志 | 限制 `n`；用不到就不要 `logprobs`，也可以用 `max_logprobs` 限制个数 | 少几个备选答案，或少一些概率信息 |

Table: 用了某个功能以后变慢：症状、确认方法与先动的参数

**说明**：

- **结构化输出主要慢在第一次**。新的 schema 要先编译，复杂的要几十到几百毫秒，这段时间请求在等待，直接加在 TTFT 上。同一个 schema 再来，就不用重新编译了。之后每一步还要在 CPU 上标出哪些 token 合法，这类请求很多时，每一步也会变慢。
- **`n` 是翻倍的请求**。`n=4` 的一个请求，引擎会当成 4 个来跑：占 4 个名额，各自生成、各自占 KV，只有相同的 prompt 部分可以共用。用户请求数没有变，处理中的请求却多了 3 倍，原因往往在这里。
- **`logprobs` 每一步都有代价**。每生成一个 token，都要在整个词表里挑出概率最大的几个，再传回 CPU、转成文字发出去。要的个数越多，这些工作越多。

机制见[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)（LoRA）、[《GPU 执行（下）》](/gpu-execution-speculative-decoding.html)（投机解码）和[《采样与结构化输出》](/output-shapes-sampling-and-structured-output.html)。

#### 3.5 GPU 有空闲，或者流量突增

| 症状 | 确认方法 | 先动什么 | 代价 |
|---|---|---|---|
| 吞吐低，GPU 有空闲 | GPU 时间线上有空隙 | 查有没有关掉异步调度或 CUDA Graph；`api_server_count` ↑ | 占用更多 CPU |
| 突发流量时大家都超时 | `num_requests_waiting` 突然上升 | 设 `max_num_queued_tokens`，超出的返回 503；提前加副本 | 部分请求被拒绝 |

Table: 吞吐低和流量突增：症状、确认方法与先动的参数

异步调度和 CUDA Graph 见[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)，入口上限怎样设见[第四章第 6 节](#6-入口早点拒绝好过一起超时)。

### 4. PD 分离部署的症状

[《PD 分离》](/prefill-decode-disaggregation.html)把 prefill 和 decode 放到两组实例（P 和 D）上，中间多了一次 KV 交接，症状也多出一类。交接这一段的指标都以 `vllm:nixl_` 开头，表里省略了 `vllm:`：

| 症状 | 确认方法 | 先动什么 | 代价 |
|---|---|---|---|
| P 算得快，TTFT 仍高 | P 的 `request_prefill_time_seconds` 正常；D 的 `deferred` 等待数不为 0，或 `nixl_xfer_time_seconds` 变长 | 补最长的那一段：D 分不到 block 就加 D，传得慢就查网络，都正常就查 Proxy 往返和握手 | 加 D 要多用卡 |
| 网络平均带宽不高，交接很慢 | `nixl_bytes_transferred` ÷ `nixl_num_descriptors` 很小，或 `nixl_post_time_seconds` 变长 | 先减少小片段；再查网卡和 GPU 的拓扑、最慢的那几次传输 | 可能要换 KV 布局或部署位置 |
| P 的 KV 越来越满 | P 的 `kv_cache_usage_perc` 上涨，处理中的请求却没变多 | 查算完的 KV 保留了多久：D 接不过来就加 D，再查读完通知有没有送到 | 加 D 要多用卡 |
| D 在分离后仍有 ITL 尖峰 | D 的 `num_preemptions` 在涨，或 `iteration_tokens_total` 里有大步（D 在重算） | 有抢占就扩大 D 的 KV 池；有重算就查为什么加载失败 | 并发 ↓，或多用卡 |
| 命中率上升，Goodput 下降 | 各实例的 `num_requests_waiting` 差很多，请求都挤到了有缓存的那几个 | 路由时把排队长度和加载时间一起算进去 | 命中率会降一点 |
| 加载失败以后越来越堵 | `nixl_num_failed_transfers` 上涨，同时 P 或 D 的重算变多 | 限制重试次数和同时重算的请求数，确认两边都清理了取消的请求 | 少数请求直接失败 |

Table: PD 分离部署的症状、确认方法与先动的参数

同样的现象，容易下错结论：

- TTFT 高，不一定要加 P。P 已经算得快时，再加也没有用。
- 平均带宽没跑满，不等于网络没问题，可能是小片段太多，时间花在提交上。
- P 的 KV 满了，不一定是 batch 太大，多半是算完的没交出去。
- D 还有尖峰，不等于 PD 分离没用。它去掉的是别人的 prompt，抢占和重算还在。
- 命中率高，不一定更快。请求全挤到一个实例上，排队比重算还久。
- 加载失败，不要一律改成重算。重算会抢走正常请求的时间，越堵越慢。

交接这一段的指标：

| 指标（省略 `vllm:` 前缀） | 含义 |
|---|---|
| `nixl_xfer_time_seconds` | 传输时间 |
| `nixl_post_time_seconds` | 提交时间 |
| `nixl_bytes_transferred`<br/>`nixl_num_descriptors` | 传了多少字节、多少个描述符 |
| `nixl_num_failed_transfers` | 失败的传输次数 |
| `nixl_num_kv_expired_reqs` | P 上租约到期的请求 |
| `nixl_num_declined_expired_reads` | D 因为租约快到期而放弃的读取 |

Table: KV 交接这一段的指标

- **最后两个在涨**，先查 Proxy 是不是在 P 返回之后压着请求没有转给 D。
- **它们要和引擎、Proxy 的排队时间一起看**，单个传输指标不等于请求的 TTFT。

## 四、动手之前先算账

上面表里的「代价」只有一句话。下面六笔账用具体数字说明换得值不值。仍用系列的例子：Llama-3-70B，8 张 H100，每张卡 17.6 GB 权重，每个 token 的 KV 在每张卡上占 40 KiB。

一步的时间用同一个公式估，来历见[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html#11-107-ms-和-98-ms-是怎样来的)：

$$t_\text{step} \approx \max(\text{读显存},\ n \times 35\ \mu\text{s}) + n \times 10\ \mu\text{s} + 3\ \text{ms}$$

$$n$$ 是这一步送进模型的全部 token：正在生成的请求每个 1 个，加上这一步读的 prompt。记住两种情形就能口算：

- **只有生成，或者只多几十个 prompt token**：读显存比计算长。64 个请求一起生成，读显存 7.1 ms，通信 0.6 ms，固定开销 3 ms，一共 **10.7 ms**。
- **混进了大段 prompt**：计算比读显存长，35 + 10 合起来就是每个 token 45 µs，$$t_\text{step} \approx n \times 45\ \mu\text{s} + 3\ \text{ms}$$。64 个请求加一个 2050 token 的 prompt，一步约 **98 ms**。

### 1. token 预算：吞吐换卡顿

#### 1.1 预算 2048 和 8192 差多少

64 个请求正在生成，这时同时来了 4 个 2050 token 的 prompt，一共 8200 个 token 要读。`max_num_batched_tokens` 设成 2048 和 8192，会这样分：

![两种 token 预算下，4 个新 prompt 怎样分到各步](/img/in-post/tuning-from-symptoms-to-parameters-token-budget.svg)

**预算 2048**：正在生成的 64 个请求先各拿 1 个，剩下 1984 个给 prompt。

- 一步正好 2048 个 token：2048 × 45 µs + 3 ms ≈ 95 ms；
- 第一个 prompt 有 2050 个 token，一步读不完，要到第 2 步，TTFT 约 190 ms；
- 后三个在第 3、4、5 步读完，分别是 285、381、398 ms，四个平均约 314 ms。

**预算 8192**：剩下 8128 个给 prompt。

- 一步正好 8192 个 token：8192 × 45 µs + 3 ms ≈ 372 ms；
- 前三个 prompt 在第 1 步一起读完，TTFT 都是 372 ms；
- 第四个还差 72 个 token，在第 2 步读完，约 383 ms，四个平均约 375 ms。

| 指标 | 预算 2048 | 预算 8192 |
|---|---:|---:|
| 正在生成的请求，最长一次卡顿 | 95 ms | **372 ms** |
| 第一个新请求的 TTFT | 190 ms | 372 ms |
| 四个新请求的 TTFT 均值 | 314 ms | 375 ms |
| 四个 prompt 全部读完 | 398 ms | 383 ms |

Table: 4 个 2050 token 的 prompt 同时到达时，两种预算的对比

- 预算大了 4 倍，全部读完只早了 15 ms。读每个 prompt token 的成本没变，省下的只是少跑几步的固定开销。
- 卡顿却变成 3.9 倍，64 个正在看输出的人都要等 372 ms。
- 新请求的 TTFT 均值也没有变好：前 3 个挤在同一步里，要一起等到这一步结束。

如果 prompt 不是来一阵就停，而是一直有人在排队，每一步都会把预算用满：

| 一直有 prompt 排队时 | 预算 2048 | 预算 8192 |
|---|---:|---:|
| 每步多久，也就是每个字等多久 | 95 ms | **372 ms** |
| Total Tokens/s | 2048 ÷ 95 ms ≈ 21.5k | 8192 ÷ 372 ms ≈ 22.0k |
| Output Tokens/s | 64 ÷ 95 ms ≈ 670 | 64 ÷ 372 ms ≈ 170 |

Table: 一直有 prompt 在排队时，两种预算的吞吐

总吞吐只多 2%，正在生成的请求出字却慢到四分之一。

#### 1.2 按 ITL 上限反推预算

聊天这类服务，先定 ITL 的上限，再把上面的式子倒过来算。上限 100 ms、64 个请求在生成：

1. 减去固定开销：100 − 3 = 97 ms；
2. 这一步最多算多少 token：97 ms ÷ 45 µs ≈ 2155 个，已经包含正在生成的 64 个；
3. 向下取整到 2048，一步约 95 ms。

离线任务没有人在看输出，用默认值或更大。

这个估算假设每个 prompt token 的成本不变。预算小到几百时，GPU 的矩阵乘法吃不满，成本会明显上升，所以也不要设得太小。

### 2. 名额：吞吐换每个字的速度

#### 2.1 请求越多，每步越慢

一步里的请求越多，权重被分摊得越薄，吞吐越高；每个请求的 KV 都要读，每步也越慢。

**先算只生成的一步**。以 128 个请求为例，上下文按 2350 个 token 算：

1. 要读的 KV：128 × 2350 × 40 KiB ≈ 12.3 GB；
2. 读显存：(17.6 + 12.3) GB ÷ 3.35 TB/s ≈ 8.9 ms，计算 128 × 35 µs ≈ 4.5 ms 藏在里面；
3. 一步：8.9 + 128 × 10 µs + 3 ms ≈ 13.2 ms。

**再加上新请求读 prompt 的时间**。服务稳定时，走一个就进一个。每个请求生成 300 个 token，也就是待 300 步，所以平均每步有 N ÷ 300 个新请求进来。它们要读多少，取决于有没有命中前缀缓存：

- **命中**：公共前缀 2000 个 token，缓存按 64 个一个 block 来存，写满的有 31 个 block，能用 1984 个，还要读 2050 − 1984 = **66 个**。
- **没命中**：要读完整的 **2050 个**。

拿 64 个请求、没命中算一遍：平均每步有 64 ÷ 300 ≈ 0.21 个新请求。没有新请求的步是 10.7 ms，有一个的步是 98 ms，平均 10.7 + 0.21 × (98 − 10.7) ≈ 29 ms。用户看到的 TPOT 就是这个平均值，是只算生成的近三倍。

| 一步里的请求数 | 只算生成 | 命中前缀 | 没命中 | Output Tokens/s（命中） | 命中，KV 换成 fp8 |
|---:|---:|---:|---:|---:|---:|
| 64 | 10.7 ms | **10.9 ms** | 29.5 ms | 5.9k | 10.0 ms |
| 128 | 13.2 ms | **13.5 ms** | 51.0 ms | 9.5k | 11.8 ms |
| 256 | 18.2 ms | **19.1 ms** | 94.8 ms | 13.4k | 17.1 ms |
| 512 | 28.1 ms | **31.5 ms** | 184 ms | 16.3k | 31.1 ms |

Table: 请求数与 TPOT、吞吐的关系（上下文按 2350 个 token 算；同一步来几个新请求按随机到达算）

同样 64 个请求，命中和没命中差 2.7 倍，256 个时差 5 倍。**前缀命中率下降，TPOT 也会跟着变差**，不只是 TTFT。

H100 上 `max_num_seqs` 默认是 1024，这个例子里碰不到：KV 池约 50 GiB，放到约 550 个请求就满了。负载上来以后，系统会一直加到 550 个左右，那时即使都命中前缀，TPOT 也有约 33 ms。**默认值不会替你守住延迟目标**。

#### 2.2 按 TPOT 目标设名额

目标 15 ms，新请求都命中前缀，倒过来算：

1. 减去固定开销 3 ms 和读权重 5.3 ms，剩 6.7 ms 分给所有请求；
2. 每个请求每步要用：读自己的 KV 96 MB ÷ 3.35 TB/s ≈ 0.029 ms，通信 0.010 ms，再加上分摊到的新 prompt，66 ÷ 300 × 10 µs ≈ 0.002 ms，一共约 0.041 ms；
3. 6.7 ÷ 0.041 ≈ 163 个。

偶尔几个新请求撞在同一步，计算会超过读显存。按随机到达逐步平均，结果是 162 个，可以设 `--max-num-active-seqs 160`。

换一种情况，名额差得很远：

| 情况 | 15 ms 以内最多几个 | 说明 |
|---|---:|---|
| 命中前缀 | **162** | 本篇的主要例子 |
| 没命中 | 20 | 读 prompt 占掉了大部分时间 |
| PD 分离后的 D 实例 | 173 | 不读 prompt，只生成 |

Table: 同样的 TPOT 目标，三种情况下的名额

所以设名额之前，先看前缀命中率。命中率靠不住的服务，要么按低的设，要么用 PD 分离把读 prompt 挪走（[《PD 分离》](/prefill-decode-disaggregation.html)）。

多出来的请求会排队，TTFT 变长，这时该加副本，而不是把名额调回去。

#### 2.3 KV 用 fp8：容量和速度都变好，代价在精度

设成 `kv_cache_dtype=fp8`，KV 池能放的 token 翻倍，每步读的 KV 减半，同样 15 ms 的目标可以从 162 个放到约 210 个。名额没有跟着翻倍，因为通信和计算都没有减少：请求多到 256 个以后，计算已经和读显存差不多长，再减 KV 就帮不上忙了。

代价在精度：模型文件里如果没带 KV 的缩放系数，vLLM 一律按 1.0 处理，误差可能变大，上线前要用自己的评测集对一遍。

### 3. 长 prompt：让它慢一点，短的快很多

预算 8192，64 个请求正在生成。一条 32768 token 的长文档先到，一条 200 token 的短问题紧跟着到：

![长 prompt 与短问题怎样分每一步的预算](/img/in-post/tuning-from-symptoms-to-parameters-long-prompt.svg)

- **不设阈值**：长 prompt 每一步都拿走剩下的全部 8128 个 token。短问题一个也分不到，等了 4 步，到第 5 步才算完：4 × 372 + 26 ms，TTFT 约 1.5 秒。这段时间记在**排队**里，而 KV 和名额都有余量，正是排查图里「两样都有余量」的那一支。
- **阈值 2048**：长 prompt 每步最多读 2048 个，短问题在下一步就能一起算：98 + 107 ms，TTFT 约 0.2 秒。正在生成的请求，卡顿也从 372 ms 降到约 100 ms。
- **代价**：长 prompt 要走 16 步，15 × 98 + 107 ms 约 1.58 秒，比原来的 1.51 秒慢 4%。

阈值要小于预算才起作用。只有一个请求时，vLLM 不会限制它，因为没有别人在等。

如果长短请求都很多，更彻底的办法是把它们分到不同的实例。

### 4. 抢占：显存不够时，算过的要重算

#### 4.1 被抢占的请求要付出什么

正在生成的请求，每写满一个 KV block 就要再拿一个。池子空了，调度器就让一个请求退出：先到先得的策略下，退出的是最后加入的那个。它的 block 全部收回，已经算过的 token 清零，回到等待队列的最前面。block 怎样收回、又给了谁，[《Scheduler》](/scheduler-batch-and-fairness.html#4-preemptionrunning-里的请求缺-block)里有一步一步的图。这里看被抢占的请求 C 付出多少时间：

![被抢占的请求 C 经历的时间](/img/in-post/tuning-from-symptoms-to-parameters-preemption.svg)

**说明**：

- **C 要重读的不只是 prompt**。它在生成到第 250 个 token 时被抢占，再次开始时要重读 2050 + 250 = 2300 个 token，这一步约 109 ms，同一步里的其他请求也跟着卡一下。
- **用户看到的是输出突然停住**，停多久取决于要等多久才有空位。
- **前缀缓存可能找回一部分**。如果 C 原来的 block 还没有被别人占用，就不用重算；但池子已经满了，这些 block 往往很快就被拿走。

#### 4.2 一直有抢占时怎么办

偶尔抢占没关系，**一直有抢占就不正常**：GPU 在反复做同样的工作。处理的顺序是：

1. 减小 KV 或加副本，从根本上解决放不下的问题；
2. 减少名额，让进来的请求都有足够的空间长大；
3. 设 `--watermark 0.02`，接新请求时留出 2% 的空闲 block 给正在生成的请求用。这里约等于 1 GiB、2.6 万个 token，代价是并发少约 2%。

> [!NOTE] 默认打开的保护：整条 prompt 放得下才接
>
> 这个参数是 `--scheduler-reserve-full-isl`：整条 prompt 都放得下，才接这个请求。它只管 prompt，不管之后会生成多长，所以输出很长的业务仍然需要上面第 2、3 条。

### 5. 显存怎么分：默认就够好，别往下调

#### 5.1 默认：实测剩多少，全给 KV 池

vLLM 启动时先装权重，再捕获 CUDA Graph、跑一遍预热，**然后量一下实际还剩多少显存**，留出安全余量，其余全部给 KV 池。因为是实测，所以在 NVIDIA 卡上 `gpu_memory_utilization` 默认就是 1.0，不需要为了多要一点 KV 去调它。

![一张 80 GB 的 H100 上，默认和手动设 0.9 时显存怎样分](/img/in-post/tuning-from-symptoms-to-parameters-memory-split.svg)

手动设成 0.9，80 GB 里有 8 GB 不让用。权重和其他占用一点没少，这 8 GB 全从 KV 池里扣：约 50 GiB 变成约 43 GiB，能放的请求少了约 15%。

#### 5.2 同一张卡上还有别的程序时才要设

只有一种情况要设：同一张卡上还有 vLLM 看不见的东西，例如另一个实例、训练进程，或者启动以后才分配显存的组件。这时有两种设法：

- **按比例**：两个实例共用一张卡，就各设 `--gpu-memory-utilization` 0.5 以下。这个比例要装下权重、CUDA Graph 和 KV 池，KV 池最后有多大，要启动后才知道。
- **直接指定 KV 池的大小**：`--kv-cache-memory-bytes 20G`，每张卡的 KV 池就是 20 GiB，两个实例各拿多少一眼能看出来。设了它，`gpu_memory_utilization` 就不起作用，vLLM 也不再按实测的剩余显存分配，所以要自己留出余量：设大了，启动时会显存不足。

#### 5.3 从启动日志看真正的容量

启动后先看这一行：

```text title="启动日志里的 KV 池大小"
GPU KV cache size: 1,310,720 tokens, Maximum concurrency for 8,192 tokens per request: 160.00x
```

这里的数字是按每张卡 50 GiB 的 KV 池换算的，格式来自源码。`8,192` 是 `max_model_len`，`160.00x` 表示这么长的请求能同时放下 160 个。

启动失败常见两种报错：

- **`No available memory for the cache blocks`**：装完权重和预热以后，什么都不剩了。要加卡、用量化过的权重，或者减小 `max_num_seqs` 和 CUDA Graph 的档位。
- **`To serve at least one request with the model's max seq len …`**：剩下的显存放不下一条最长的请求。报错里会直接给出能支持的长度，把 `--max-model-len` 设到它以下就能启动。

#### 5.4 把最大长度设成业务需要的

`max_model_len` 本身不占显存，KV block 是用到才分的。但它决定了一个请求最多能占多少。支持 128K 上下文的模型，一条拉满的请求在每张卡上占 5 GiB，十条就占满整个池子。业务用不到这么长，就设成实际需要的长度，这是最便宜的保护。

### 6. 入口：早点拒绝，好过一起超时

前面五笔账都假设请求迟早能处理完。如果请求来得一直比处理得快，队伍会越排越长，最后所有人都超时，GPU 忙着算那些早已没人等的请求。这时应该在入口就拒绝一部分，让客户端去找别的实例。

#### 6.1 上限怎样算

`--max-num-queued-tokens` 就是用来守住 TTFT 的，按这个式子设：

$$\text{上限} = \text{TTFT 目标} \times \text{每秒能读多少 prompt token}$$

预算 2048、TTFT 目标 1 秒时：

1. 每步约 95 ms，读 1984 个 token，也就是每秒约 20000 个；
2. 上限 = 1 秒 × 20000 = 20000，大约相当于 10 个 2050 token 的请求。

还没读完的 prompt 达到这个数，新来的请求立刻返回 503。

#### 6.2 前缀命中率高时，要把上限放大

它按 prompt 的**全长**计数，不管前缀有没有命中。我们的例子里，2050 个 token 有 2000 个是公共前缀，命中以后每个请求只需要读 66 个。按 20000 设，第 11 个请求就会被拒绝，而前 10 个加起来只有 660 个 token 真的要读。命中率高的服务，要按实际命中率把上限放大，或者改用 `--max-num-queued-reqs` 按请求数限制。

### 7. 其余几个参数

- **CUDA Graph 的档位**：捕获好的图在 H100 上默认最大到 512 个 token。超过的步不用图，下发 kernel 的开销会回来。`--enforce-eager` 会完全关掉它，只用于排查问题。
- **异步调度**：CPU 准备下一步的时候，GPU 同时在算这一步。默认打开，少数情况会自动关闭，启动日志里有提示。
- **张量并行**：从 4 张卡加到 8 张，每步读权重从 10.5 ms 降到 5.3 ms，KV 池也变大；代价是每层多两次通信，而且用了两倍的卡。
- **投机解码**：请求少时能明显降低 TPOT；请求多了，GPU 没有空闲的算力去验证猜出来的 token，反而变慢。
- **`--stream-interval`**：设成 5，就每攒 5 个 token 发一次，减轻 CPU 和网络的负担。用户看到的是一小段一小段地出字，ITL 的 P99 会变差。CPU 确实是瓶颈时才用。

前四项的机制见[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)和[《Multi-GPU》](/multi-gpu-scaling-strategies.html)。

### 8. 合起来：给这个服务定一组参数

六笔账各算各的，真正上线要一次定下来。目标是：TTFT 1 秒以内，TPOT 15 ms 以内，ITL 的 P99 在 100 ms 以内。负载是 2000 个 token 的公共前缀加 50 个 token 的问题，生成 300 个，前缀基本都能命中。

#### 8.1 按什么顺序定

| 顺序 | 由哪个目标定 | 怎样算 | 结果 |
|---:|---|---|---|
| 1 | ITL 100 ms | (100 − 3) ÷ 45 µs ≈ 2155，向下取整 | `--max-num-batched-tokens 2048` |
| 2 | TPOT 15 ms | 第 2 节算出 162 个，留一点余量 | `--max-num-active-seqs 160` |
| 3 | 检查 KV 池 | 160 × 92 MiB ≈ 14 GiB，池子有 50 GiB | 放得下，不用 fp8，也不用 `watermark` |
| 4 | 业务最长用到多少 | 2350 个 token，留到 4096 | `--max-model-len 4096` |
| 5 | TTFT 1 秒 | 名额满了以后，走一个才能进一个。每秒完成 160 ÷ 14.9 ms ÷ 300 ≈ 36 个，所以最多让 36 个人排队 | `--max-num-queued-reqs 190`（160 + 36，取整） |

Table: 从延迟目标推出一组参数

- **预算要先定**，因为它决定了一步最坏有多长。偶尔有一个没命中的 prompt，也只会让一步变成 95 ms。
- **入口上限用请求数，不用 token 数**。这里拦住请求的是名额，不是读 prompt 的速度；而且 `--max-num-queued-tokens` 按全长计数，前缀命中时会拒绝得太早。
- **没有列出来的用默认值**：`gpu_memory_utilization`、CUDA Graph 档位、异步调度都不用动。最长只有 4096 个 token，也不需要 `long_prefill_token_threshold`。

```bash title="按延迟目标算出的一组启动参数"
vllm serve meta-llama/Meta-Llama-3-70B-Instruct \
  --tensor-parallel-size 8 \
  --max-num-batched-tokens 2048 \
  --max-num-active-seqs 160 \
  --max-model-len 4096 \
  --max-num-queued-reqs 190
```

这样一个实例每秒输出约 10.7k 个 token，完成约 36 个请求。

#### 8.2 前缀命不中时，哪几个数要改

假设上游改了 prompt 的开头，缓存一个都用不上，每个请求都要读 2050 个 token：

| | 命中 | 没命中 |
|---|---:|---:|
| 名额 | 160 | 20 |
| 每秒完成的请求 | 约 36 | 约 4.5 |
| `--max-num-queued-reqs` | 190 | 24 |
| 每步预算 | 2048 | 2048，不变 |

Table: 前缀命中与没命中时的两组参数

同样的目标，要用 8 倍的卡。所以[第五章](#4-五条告警)把前缀命中率骤降列为单独的一条告警。

这些数都是估算出来的，只能当压测的起点：真实的算力利用率、通信时间和请求长度都会不同。上线前用 `vllm bench` 在这组参数附近测几个点，再定最终值。

## 五、上线以后看什么

### 1. 指标在 `/metrics` 里叫什么

压测只能说明固定负载下的表现。上线以后，请求的长度、数量和前缀命中率每天都在变，要一直看服务自己报的指标。vLLM 在 `/metrics` 提供 Prometheus 格式的数据：

| 想知道什么 | 指标（省略 `vllm:` 前缀） | 说明 |
|---|---|---|
| 首字延迟 | `time_to_first_token_seconds` | 从请求进入 API Server 算起 |
| 输出稳不稳 | `inter_token_latency_seconds` | 每一步记一次 |
| 输出平均多快 | `request_time_per_output_token_seconds` | 每个请求一个数 |
| 总时长 | `e2e_request_latency_seconds` |  |
| 时间花在哪一段 | `request_queue_time_seconds`<br/>`request_prefill_time_seconds`<br/>`request_decode_time_seconds` | 排队、读 prompt、生成 |
| 进引擎之前用了多久 | `request_render_duration_seconds` | 套模板、分词和处理图片，不在上面三段里 |
| 现在有多少请求 | `num_requests_running`<br/>`num_requests_waiting_by_reason` | 等待的原因分两种：`capacity` 是碰到了限制，`deferred` 是在等 LoRA 名额、KV 传输或 schema 编译 |
| KV 池 | `kv_cache_usage_perc`<br/>`num_preemptions` | 1 表示 100%。只作为缓存留着的 block 算空闲 |
| 单个请求被抢占几次 | `request_num_preemptions` | 第一个桶里同时有 0 次和 1 次的请求 |
| 前缀命中率 | `prefix_cache_hits`<br/>`prefix_cache_queries` | 单位是 token |
| prompt 从哪来 | `prompt_tokens_by_source` | `local_compute` 是真正要算的，另外两种来自本机缓存和外部传输 |
| 每步多大 | `iteration_tokens_total` | 看预算用满了没有 |
| 请求长什么样 | `request_prompt_tokens`<br/>`request_generation_tokens`<br/>`request_params_n` | 负载变了，这里最先看出来。最后一个是每个请求要几份答案 |
| 产出 | `generation_tokens`<br/>`request_success` | 后者按结束原因分类 |
| 入口拒绝了多少 | `admission_rejections` | 按触发的是哪个上限分类 |
| 投机解码猜得准不准 | `spec_decode_num_accepted_tokens`<br/>`spec_decode_num_draft_tokens` | 前者除以后者是接受率。配置了投机解码才有 |
| 缓存的 block 能留多久 | `kv_block_idle_before_evict_seconds`<br/>`kv_block_lifetime_seconds`<br/>`kv_block_reuse_gap_seconds` | 分别是被占走前闲了多久、一共留了多久、两次命中隔多久。要加 `--kv-cache-metrics` |
| 算力和显存带宽用了多少 | `estimated_flops_per_gpu`<br/>`estimated_read_bytes_per_gpu`<br/>`estimated_write_bytes_per_gpu` | 按模型结构估算，不是硬件计数。要加 `--enable-mfu-metrics` |

Table: 常用的 vLLM 指标（v0.35.0）

计数类的指标，查询时名字后面要加 `_total`，例如 `vllm:num_preemptions_total`；直方图查分位数用 `_bucket`。没有接 Prometheus 时，服务日志也会定期打印吞吐、处理中和等待中的请求数、KV 用量和前缀命中率。

### 2. 和压测的数为什么对不上

同一个请求，`/metrics` 和 `vllm bench` 报的数不一样，差在四处：

| 指标 | 服务端怎样算 | 结果 |
|---|---|---|
| TTFT | 不包括网络，也不包括把第一个字发回去的时间 | 比压测小几毫秒。差得多，说明网络或 API Server 慢了 |
| ITL | 每一步记一次。投机解码一步出 3 个 token，也只记一次 | 样本更少 |
| 排队时间 | 只算第一次排队。被抢占后再排队，算在读 prompt 或生成那一段里 | 抢占多的时候，排队看起来正常，生成的时间却变长了 |
| Goodput | 没有 | 只能分别看每个指标的达标比例 |

Table: 服务端指标与压测口径的四处差别

服务端没有 Goodput，是因为直方图只记「每个区间有多少个样本」，不记哪个样本属于哪个请求，没法判断同一个请求是不是两项都达标。想要真正的 Goodput，得在网关或请求日志里逐个请求算。

分别看达标比例时，目标最好落在直方图的边界上。TTFT 默认的边界有 0.25、0.5、0.75、1.0 秒；ITL 和 TPOT 有 0.01、0.025、0.05、0.075、0.1 秒。TPOT 目标是 15 ms，就落在 10 和 25 之间，只能得到估计值，可以用 `--custom-histogram-buckets` 加一个边界。

### 3. 九个面板

| 面板 | 画什么 | 看什么 |
|---|---|---|
| 1 流量 | 按结束原因分的请求数、输入和输出的 token 数 | 负载有没有变。`abort` 变多，说明客户端等不及，主动断开了 |
| 2 首字延迟 | TTFT 的 P50 和 P99，叠加排队时间的 P95 | TTFT 上涨时，是不是排队在涨 |
| 3 出字速度 | ITL 的 P50 和 P99，TPOT 的 P95 | P99 和 P50 拉开，说明有个别步变慢 |
| 4 队列 | 处理中的请求数，按原因分的等待数 | 等待数一直不为 0，说明碰到了限制 |
| 5 KV 池 | KV 用量，每秒抢占次数 | 用量接近 1，而且一直有抢占 |
| 6 前缀命中率 | 命中的 token ÷ 查询的 token | 突然下降，多半是上游改了 prompt 模板 |
| 7 请求和每步的大小 | prompt 长度的 P50 和 P99，每步 token 数的分布 | 有没有新出现的超长请求，预算是不是一直用满 |
| 8 入口 | 每秒拒绝的请求数 | 拒绝变多，该加副本了 |
| 9 效率（选看） | MFU，显存带宽利用率；开了投机解码再加接受率 | 延迟没变、效率却下降，说明同样的卡做的事变少了 |

Table: 线上看板的 9 个面板

面板 2 到 5 对应排查图的几个分叉点，出问题时按这个顺序看就行。

#### 3.1 常用的查询

```text title="看板常用的 PromQL"
# TTFT 的 P99
histogram_quantile(0.99, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[5m])))
# 每秒抢占次数
rate(vllm:num_preemptions_total[5m])
# 前缀命中率
rate(vllm:prefix_cache_hits_total[5m]) / rate(vllm:prefix_cache_queries_total[5m])
# MFU：除以一张 H100 的 BF16 峰值 989 TFLOPS
rate(vllm:estimated_flops_per_gpu_total[1m]) / 989e12
# 显存带宽利用率：除以一张 H100 的 3.35 TB/s
(rate(vllm:estimated_read_bytes_per_gpu_total[1m])
  + rate(vllm:estimated_write_bytes_per_gpu_total[1m])) / 3.35e12
# 投机解码的接受率
rate(vllm:spec_decode_num_accepted_tokens_total[5m])
  / rate(vllm:spec_decode_num_draft_tokens_total[5m])
```

#### 3.2 两个利用率要合起来看

面板 9 的显存带宽利用率和 MFU 要合起来看（[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html#五gpu-用得怎么样)算过这个例子）：

| 显存带宽利用率 | MFU | 说明 |
|---|---|---|
| 高，约三分之二 | 低，约一成 | 以生成为主，正常。想更快，要减小 KV 或让更多请求一起算 |
| 低 | 高，约四成 | 以读 prompt 为主，正常 |
| 低 | 低 | GPU 没吃饱。先看请求够不够多，再查通信和 CPU |

Table: 显存带宽利用率和 MFU 合起来怎么看

这两个数是按模型结构和每步的 token 数估出来的，适合看趋势，和自己的昨天比，不适合拿去和别人的绝对值比。

### 4. 五条告警

告警要说明「用户已经受影响」或「马上会受影响」，而不是「某个资源用得多」。KV 用量 95% 本身是好事，不该告警。以 TTFT 不超过 1 秒、TPOT 不超过 50 ms 为例：

1. **延迟超标**：TTFT 的 P99 超过 1 秒，或 TPOT 的 P95 超过 50 ms，持续 5 分钟。只有这一条值得半夜叫醒人。
2. **容量不足**：原因为 `capacity` 的等待数连续 10 分钟不为 0，同时排队时间在上涨。这时就该加副本，不要等到延迟超标。
3. **反复抢占**：连续 10 分钟都有抢占，同时 KV 用量超过 0.95。
4. **前缀命中率骤降**：低于前一天同一时段的七成。先去问上游有没有改 prompt。
5. **请求出错**：`request_success` 里 `error` 不为 0，或 `abort` 的比例明显高于平时。用户等不及断开，往往比延迟告警更早出现。

## 六、本文小结

- **先认限制，再找参数**。入口、名额、每步预算、KV 池，四道限制里先碰到哪一道，就停在哪一道。调没碰到的那道，什么都不会变。
- **先拆指标，再动手**。TTFT 拆成排队和读 prompt，ITL 分清均值高还是只有 P99 高，原因就缩小到一两个。
- **每个参数都是交换**。预算从 2048 调到 8192，总吞吐多 2%，卡顿从 95 ms 变成 372 ms；一步的请求从 128 加到 256，吞吐多 42%，TPOT 从 13.5 ms 变成 19.1 ms。
- **算名额要把读 prompt 算进去**。TPOT 目标 15 ms，前缀都命中时最多约 162 个，都没命中时只有 20 个。
- **默认值不知道你的延迟目标**。H100 默认名额 1024，这个例子会一直加到 KV 池装满，TPOT 约 33 ms。
- **动完要回来看同一组数**，没有变好就改回去。

**落地顺序**：

1. 写下延迟目标：TTFT 和 TPOT 各看哪个分位数，上限多少；
2. 按 ITL 目标反推每步预算，再看前缀命中率，按 TPOT 目标反推名额；
3. 把 `max_model_len` 设成业务实际需要的长度，`gpu_memory_utilization` 不要动；
4. 设好入口上限，让过载时一部分请求尽早失败，而不是全部超时；
5. 从低到高压测一组请求速率，确认 Goodput 最高的那一点；
6. 接上九个面板和五条告警，再放流量。

## 七、自测

1. TTFT 变高，排队时间占大头；`num_requests_running` 等于 `max_num_seqs`，KV 用量 0.5。瓶颈是什么？先动什么？

   <details markdown="1"><summary>答案</summary>

   名额用完了，KV 还有一半。先看 TPOT 离目标还有多少：有余量就调大 `max_num_seqs`；没有余量，调大会让 TPOT 超标，应该加副本。

   </details>

2. 排队时间很长，但 KV 用量 0.4，处理中的请求也远没到上限。可能是什么原因？

   <details markdown="1"><summary>答案</summary>

   每步的 token 预算被长 prompt 占满了，后来的请求一个 token 也分不到。看 `iteration_tokens_total` 是不是经常接近预算，再看有没有很长的 prompt。先设 `long_prefill_token_threshold`，例如预算的四分之一。如果等待的原因是 `deferred`，那就是在等 LoRA 名额、KV 传输或 schema 编译，和预算无关。

   </details>

3. 按一步 ≈ token 总数 × 45 µs + 3 ms，64 个请求在生成。要求单次卡顿不超过 50 ms，`max_num_batched_tokens` 大约设多少？

   <details markdown="1"><summary>答案</summary>

   一步最多算 (50 − 3) ÷ 0.045 ≈ 1044 个 token，已经包含正在生成的 64 个。设 1024，卡顿约 49 ms，每步能读 960 个 prompt token。代价是长 prompt 要切成更多步，新请求的 TTFT 变长。

   </details>

4. 有人把 `gpu_memory_utilization` 从默认值改成 0.92，说是「参考了网上的推荐配置」。在 H100 上会怎样？

   <details markdown="1"><summary>答案</summary>

   KV 池变小，能同时处理的请求变少：80 GB 的 8% 约 6.4 GB，全从 KV 池里扣。v0.35.0 在 NVIDIA 卡上按预热后实测的剩余显存分配，默认是 1.0，已经留了安全余量。除非同一张卡上还有别的进程，否则不用设。

   </details>

5. KV 用量长期 0.96，抢占次数一直是 0，延迟都达标。要不要处理？

   <details markdown="1"><summary>答案</summary>

   不用。用量高而没有抢占，说明显存用得充分。可以留意请求长度有没有变长的趋势，因为余量不多，再长一点就会开始抢占。

   </details>

6. 设了 `--max-num-queued-tokens 20000` 后，GPU 很空闲，却有大量请求返回 503。每个请求 2050 个 token，其中 2000 个是公共前缀。怎么回事？

   <details markdown="1"><summary>答案</summary>

   这个上限按 prompt 全长计数，不扣除命中前缀的部分。约 10 个请求还没读完时就会触发，而它们真正要读的只有约 660 个 token。应该按命中率放大上限，或者改用 `--max-num-queued-reqs`。

   </details>

[^q0]: 先把指标拆开，再对到限制。TTFT 拆成排队和读 prompt：排队长，看碰到了哪道限制，KV 用量接近 1 是 KV 池放不下，处理中的请求等于 `max_num_seqs` 是名额用完，两样都有余量是每步预算被长 prompt 占满；读 prompt 长，先看前缀命中率有没有下降；两段都不长，查 API Server 套模板和分词。ITL 分均值和 P99：均值高是每步都慢，减少名额或让 KV 变小；只有 P99 高，有抢占就扩大 KV 池，没有抢占就调小每步预算。详见[第三章](#三从症状定位到限制)。
[^q1]: 每个参数都是拿一个指标换另一个。每步预算从 2048 调到 8192，总吞吐多 2%，最长卡顿从 95 ms 变成 372 ms。一步的请求从 128 加到 256，吞吐多 42%，TPOT 从 13.5 ms 变成 19.1 ms。给长 prompt 设阈值，它自己慢 4%，短请求的 TTFT 从 1.5 秒降到 0.2 秒。KV 用 fp8，容量和 TPOT 都变好，代价在精度。入口限流保住了 TTFT，代价是一部分请求被拒绝。详见[第四章](#四动手之前先算账)。
[^q2]: 看 TTFT、ITL、TPOT 的分位数，以及解释它们为什么变的几个数：排队时间、处理中和等待中的请求数、KV 用量和抢占次数、前缀命中率、请求长度的分布。告警只报用户会受影响的事：延迟超标、一直有请求在等容量、反复抢占、前缀命中率骤降、出错和主动断开变多。服务端没有 Goodput，要在网关或请求日志里算。详见[第五章](#五上线以后看什么)。
