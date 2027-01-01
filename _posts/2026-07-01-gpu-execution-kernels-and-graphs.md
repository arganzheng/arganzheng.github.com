---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（07）：GPU 执行：如何让每个 Token 算得更快？
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2026-12-29
date: 2026-07-01
---

> **更新 @2026-12-26**：本文引用的是 vLLM v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

> **版本说明**：文件路径、类名和函数名以 vLLM v0.35.0（tag `4cc0dd4`）为准。

[《Scheduler》](/scheduler-batch-and-fairness.html)决定这一轮算哪些 token，[《KV Cache》](/kv-cache-memory-core.html)决定它们的状态放在哪里。这一篇的问题是：

> **这些已经确定要算的 token，怎么算得更快？[^q0]**

## 一、总览：一步的时间花在哪

**一步（step）**：一个 `SchedulerOutput` 从排出来到处理完的全过程。这一批里可以同时有 prefill 和 decode。它分四段：

| 四段 | 对应的调用 | 主要在哪里做 |
|---|---|---|
| 调度 | `scheduler.schedule()` | CPU |
| 准备输入 + forward | `model_executor.execute_model()` | Worker：CPU 准备输入，GPU 算 |
| 采样 | `model_executor.sample_tokens()` | GPU |
| 处理输出 | `scheduler.update_from_output()` | CPU |

Table: 一步的四段

同步调度时，一步正好是一次 `EngineCore.step()`（见[《Scheduler》](/scheduler-batch-and-fairness.html#4-调度循环跑在哪里enginecoreproc-的三个线程与-step)）。异步调度时，主循环换成 `step_with_batch_queue()`，相邻两步会重叠，同一步的发出和收尾落在两次调用里，见[第三章](#三异步调度gpu-算这一步时cpu-排好下一步)。

### 1. 五种浪费

Prefill 一次算很多 token，GPU 的时间主要花在计算上。Decode 每个请求只算 1 个 token，真正做乘加的时间很少，大部分时间在等。两者都有可以省的地方：

| 浪费 | 症状 | 对策 | prefill | decode | 哪一章 |
|---|---|---|---|---|---|
| CPU 和 GPU **互相等** | GPU 算完一步，要等 CPU 排好下一步 | 异步调度 | 有用 | 有用 | 三 |
| GPU 在**等 CPU 发指令** | 一步之内，kernel 之间有空隙 | CUDA Graph | 有用，但 token 数常常超出档位 | 有用，效果最明显 | 四 |
| GPU 在**等 HBM 送数据** | 算力闲着，显存带宽占满 | FlashAttention、算子融合 | 有用 | 有用 | 五 |
| 搬的**每个数太大** | 带宽被用不着的精度占掉 | FP8、INT4 量化 | FP8 有用，INT4 权重没有 | 有用 | 六 |
| **步数太多** | 一步只产出 1 个 token | 投机解码 | 没有 | 有用 | 七 |

Table: 一步里的五种浪费，各自的对策对 prefill 和 decode 有没有用

### 2. 代入例子：每一步多少毫秒

#### 2.1 一步的时间怎么估

GPU 边读边算，读和算同时进行，慢的那个决定时间。多卡时每层还要把各卡的结果合起来，合完才能往下算，所以通信的时间要加上去：

$$
\text{一步的时间} \approx \max(\text{读显存},\ \text{计算}) + \text{卡间通信} + \text{固定开销}
$$

- **读显存**：每步都要把权重和参与计算的 KV 读一遍，时间 = 字节数 ÷ 带宽。
- **计算**：这一步的 token 数 × 每个 token 的计算时间。
- **卡间通信**：每层两次 all-reduce，把各卡算出的部分和加起来。传多少和 token 数成正比。单卡时没有这一项。
- **固定开销**：启动一次次 all-reduce、几百个很小的 kernel，以及 kernel 之间的空隙。和 token 数无关。

#### 2.2 例子里每一项是多少

全文用同一个例子：Llama-3-70B、BF16，8 张 H100 放在一台机器里（TP=8），一个请求最长 2350 个 token（prompt 2050、输出 300）。下面都是每张卡上的数：

| 项目 | 怎么算 | 结果 |
|---|---|---:|
| 读权重 | 706 亿个参数 × 2 字节 ÷ 8 张卡 = 17.6 GB<br/>17.6 GB ÷ 3.35 TB/s | 5.3 ms |
| 读一个请求的 KV | 2350 个 token × 40 KiB = 96 MB<br/>96 MB ÷ 3.35 TB/s | 0.03 ms |
| 算一个 token | 每个参数一次乘、一次加：706 亿 × 2 ÷ 8 = 17.6 GFLOP<br/>17.6 GFLOP ÷（989 TFLOPS × 约 50%） | 35 µs |
| 合并一个 token 的结果 | 80 层 × 2 次 = 160 次 all-reduce，每次 16 KiB，走 NVLink，不经过网卡<br/>160 × 16 KiB × 1.75 ÷ 450 GB/s | 10 µs |
| 固定开销 | 启动 160 次 all-reduce，加上小 kernel 和空隙，合在一起估 | 3 ms |

Table: 例子里每张卡上各项的时间（估算）

3.35 TB/s 和 989 TFLOPS 是 H100 的显存带宽和 BF16 算力，50% 是估的实际利用率。计算和通信都随 token 数增长，合起来每个 token 约 45 µs，其他几篇用的就是这个数。每次 all-reduce 传多少、1.75 从哪来，见[《Multi-GPU》](/multi-gpu-scaling-strategies.html#6-每步要传多少)。

#### 2.3 代入不同的并发数

以 64 个请求为例，每个请求这一步算 1 个 token：

- 读显存：（17.6 GB + 64 × 0.096 GB）÷ 3.35 TB/s = 7.1 ms；
- 计算：64 × 35 µs = 2.2 ms，比读显存短，藏在里面；
- 通信：64 × 10 µs = 0.6 ms；
- 一步：max(7.1, 2.2) + 0.6 + 3 = 10.7 ms。

1 个和 256 个请求也这样算：

| 同时 decode 的请求 | 读显存 | 计算 | 通信 | 一步 | 谁决定时间 |
|---:|---:|---:|---:|---:|---|
| 1 | 5.3 ms | 0.04 ms | 0.01 ms | 8.3 ms | 读显存，算力几乎全闲着 |
| 64 | 7.1 ms | 2.2 ms | 0.6 ms | 10.7 ms | 读显存 |
| 256 | 12.6 ms | 9.0 ms | 2.6 ms | 18.2 ms | 读显存，计算已经追上来了 |

Table: 一步 decode 的时间（估算，Llama-3-70B、8×H100、BF16；这里只有生成，没有新请求读 prompt）

**说明**：

- **5.3 ms 是读一遍权重的下限**。不管有几个请求，这份权重每步都要读一次。请求越多，摊到每个 token 上越少，所以要拼 batch。
- **64 个请求比 1 个请求只慢 2.4 ms，产出却是 64 倍**。这就是 [Continuous Batching](/scheduler-batch-and-fairness.html) 有用的原因。
- **卡间通信和固定开销合起来占了三分之一**，它们也是可以省的：第四、五章会回到这 3 ms。

#### 2.4 一个请求从头到尾：97% 的时间在 decode

prompt 2050 个 token、输出 300 个，64 个请求同时跑：

| 环节 | 估算 | 占比 |
|---|---|---:|
| Prefill 2050 个 token | 2050 × （35 + 10）µs + 3 ms ≈ 95 ms（算力跑满、不算通信时是 37 ms） | 3% |
| Decode 300 步 | 300 × 10.7 ms ≈ 3200 ms | 97% |
| 合计 | ≈ 3.3 s | |

Table: 一个请求的时间账

Prefill 再快一倍，整个请求也只快 1.5%。所以本篇的大多数手段针对 decode。

### 3. 本篇的主线：先让一步更短，再让步数更少

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先备好一步的输入，再逐段缩短一步，最后减少步数
flowchart TB
    C2["<b>forward 之前的翻译（第二章）</b><br/>• SchedulerOutput 翻译成 input_ids、slot_mapping、block table<br/>• 每个请求固定占一个 slot，跨步不搬动<br/>• 一次 forward 里 Prefill 和 Decode 各怎样走<br/>• forward 里的 kernel 从哪来"]
    T["<b>一步的时间花在哪（第一章）</b><br/>• CPU 调度、准备输入、处理输出<br/>• CPU 逐个 launch kernel<br/>• 从 HBM 读权重与 KV<br/>• 真正的乘加，多卡时还有通信"]
    subgraph CUT["让一步更短（第三到六章）"]
        direction TB
        L0["<b>削互相等待：异步调度（第三章）</b><br/>• GPU 算这一步时，CPU 已在排下一步<br/>• 采样结果留在 GPU，Scheduler 先放占位符<br/>• 代价：晚一步才知道请求结束，可能多算一步"]
        L1["<b>削 launch：CUDA Graph（第四章）</b><br/>• 上千个 kernel 录成一张图，一次提交<br/>• prefill 按 token 数分档，decode 按请求数分档<br/>• 整图、分段、eager 各在什么时候用<br/>• 代价：补齐到档位，录图占显存"]
        L2["<b>削 HBM 读写次数（第五章）</b><br/>• FlashAttention：N×N 中间矩阵不写回 HBM<br/>• 线性注意力层：每个请求只读写一份状态<br/>• 算子融合：手写 kernel 与编译期融合<br/>• 切图的位置就是融合的边界"]
        L3["<b>削每个数的字节：低精度（第六章）</b><br/>• 权重 FP8 / INT4，KV 也能量化<br/>• 读权重 5.3 ms → 2.6 ms → 1.3 ms<br/>• 代价：精度要自己验证"]
        L0 -- "CPU 与 GPU 重叠了，GPU 还要等 launch" --> L1
        L1 -- "launch 不再是瓶颈，接着等 HBM" --> L2
        L2 -- "次数减完，再减每个数的字节" --> L3
    end
    MID["<b>一步更短了，步数没有变</b><br/>• 一步仍然只产出一个 token<br/>• 300 个输出 token 还是约 300 步"]
    L4["<b>削步数：投机解码（第七章）</b><br/>• draft 猜 K 个，target 一次 forward 验证<br/>• Speculator：EAGLE-3、MTP、DSpark 等<br/>• 拒绝采样保证输出分布不变<br/>• 请求多到算力不再闲置时，收益消失"]
    T -- "先看输入怎样备好" --> C2
    C2 -- "输入备好，逐段缩短" --> L0
    L3 -- "四章都只缩短一步" --> MID
    MID -- "再省时间只能减少步数" --> L4
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef cut fill:#e3f2fd,stroke:#1565c0;
    classDef mid fill:#fff8e1,stroke:#f9a825;
    classDef last fill:#e8f5e9,stroke:#2e7d32;
    class C2,T base;
    class L0,L1,L2,L3 cut;
    class MID mid;
    class L4 last;
```

**说明**：

- **[第二章](#二forward-之前scheduleroutput-如何变成-gpu-张量)是基础**：后面几章都要用到「slot」「input_ids」「slot_mapping」这几样东西，先讲清它们是什么、从哪来。
- **[第三章](#三异步调度gpu-算这一步时cpu-排好下一步)和[第四章](#四cuda-graph上千个-kernel-一次提交)解决 CPU 拖累 GPU**。第三章管两步之间的空隙，第四章管一步之内 kernel 之间的空隙。
- **[第五章](#五减少-hbm-读写flashattention线性注意力层与算子融合)和[第六章](#六低精度让每个数更小)解决显存带宽**。流量 = 读写次数 × 每次的字节，第五章减次数，第六章减字节，可以叠加。第四章切图的位置，还决定了第五章能融合哪些算子。
- **前四种手段都不改变步数**：300 个 token 还是约 300 步。只有[第七章](#七投机解码一步产出多个-token)的投机解码能减少步数，但它要用闲着的算力，请求多了就不划算。

### 4. 一步执行里的几个对象：谁创建、活在哪一侧、活多久

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 哪一章 |
|---|---|---|---|---|
| **slot**：每个请求固定占一行，记它的 token、算到哪了、占了哪些 block | Worker 第一次见到请求时分配 | Worker 进程，CPU 和显存各一份 | 跨步常驻，请求结束才收回 | 二 |
| `input_ids`、`positions` | 每步从 slot 取数拼成 | 显存里的固定 buffer | 一步 | 二 |
| `slot_mapping`：每个 token 的 KV 写到哪一格 | 每步由 block table 算出 | 显存 | 一步 | 二 |
| attention metadata：block table、起止位置、序列长度 | 每步打包一次 | 显存 | 一步 | 二 |
| 上一步选出的 token | GPU 采样后写进 slot | 显存，同时拷一份回 CPU | 到下一步 | 三 |
| 录好的 CUDA Graph 和它读写的固定 buffer | 启动时按档位录制 | 显存 | 整个实例 | 四 |
| 权重，以及量化用的 scale | 启动时加载 | 显存 | 整个实例 | 六 |
| draft token | Speculator 在上一步末尾产出 | 显存里的 slot | 到下一步 | 七 |
| 给 draft 预留的 lookahead 位置 | Scheduler 分配 block 时多留 | 显存里的 KV block | 一步，用不上的下一步覆盖 | 七 |

Table: 一步执行里的核心对象及其生命周期

**说明**：

- **只有 slot、CUDA Graph 和权重跨步存在**，其余每步重做。所以「把 `SchedulerOutput` 翻译成张量」是每一步都要付的成本，要尽量放到 GPU 上做。
- **上一步的 token 和 draft 都留在显存里**，下一步直接用。这是第三章异步调度能成立的前提。

### 5. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | forward 之前 | `SchedulerOutput` 的字段，四步翻译成 GPU 张量<br/>forward 里的 kernel 从哪来<br/>一次 forward 里 Prefill 和 Decode 各怎样走 |
| 三 | 异步调度 | CPU 与 GPU 在哪里互相等<br/>怎样提前排好下一步，代价是什么 |
| 四 | CUDA Graph | 录图、分档、查图<br/>整图、分段、eager 各在什么时候用 |
| 五 | 减少 HBM 读写 | FlashAttention<br/>线性注意力层在 vLLM 里怎样执行<br/>手写的融合 kernel 与编译期融合 |
| 六 | 低精度 | 量化权重、激活、KV 各省什么<br/>FP8 与 INT4 在例子里快多少 |
| 七 | 投机解码 | 原理与无损性<br/>EAGLE-3、MTP、DSpark<br/>调度、KV、CUDA Graph 怎样配合<br/>什么时候划算，按负载调 K |
| 八 | 本文小结 | |
| 九 | 自测 | 10 道题 |

Table: 本文的章节安排

## 二、forward 之前：SchedulerOutput 如何变成 GPU 张量

> **调度器交出来的是「哪个请求本轮推进多少 token」，kernel 要的是「这个 token 的 KV 写到哪一格、这个请求能读哪些 block」。中间这层翻译在哪做、做了什么？[^q1]**

做翻译的是 Worker 进程里的 `GPUModelRunner.execute_model()`（`vllm/v1/worker/gpu/model_runner.py`）：

![SchedulerOutput → GPU 输入的映射](/img/in-post/source-code-request-walkthrough-scheduler-output-to-gpu.svg)

### 1. 输入：SchedulerOutput 交出来什么

`SchedulerOutput`（`vllm/v1/core/sched/output.py`）经共享内存 `MessageQueue` 广播到每个 Worker 进程，里面几乎全是 Python 的 int 和 list：

| 字段 | 类型 | 含义 |
|---|---|---|
| `scheduled_new_reqs` | `list[NewRequestData]` | 首次调度的请求：带 `prompt_token_ids`、`sampling_params`、`block_ids`、`num_computed_tokens` |
| `scheduled_cached_reqs` | `CachedRequestData` | 继续执行的请求，按列存：`req_ids`、`new_block_ids`、`num_computed_tokens` |
| `num_scheduled_tokens` | `dict[str, int]` | 每个请求本轮推进多少 token；`total_num_scheduled_tokens` 是总和 |
| `scheduled_spec_decode_tokens` | `dict[str, list[int]]` | 本轮要验证的 draft token；异步调度时先填 −1 占位 |
| `finished_req_ids` / `preempted_req_ids` | `set[str]` | 结束和被抢占的请求，Worker 据此收回 slot |

Table: SchedulerOutput 的字段

### 2. 四步翻译：从调度决策到 kernel 参数

#### 2.1 每个请求固定占一个 slot

Worker 给每个请求分一个固定的 **slot**（行号），它的状态都记在这一行：`RequestState`（`states.py`）存 token、已算个数、上一步选出的 token，`BlockTables`（`block_table.py`）存它占的 block。Worker 和 Scheduler 两边靠 `request_id`、`block_id` 对上，总的关系见[《vLLM 整体架构》](/vllm-architecture-overview.html#3-核心数据对象四个域两个-id)。

#### 2.2 每一步做的四件事

| 步骤 | 函数 | 做什么 | 细节 |
|---|---|---|---|
| ① 更新 slot | `finish_requests()`、`add_requests()`、`update_requests()`<br/>`block_tables.apply_staged_writes()` | 结束的请求收回 slot，新请求领一个，已有请求写进新的 block_id | 只写变化的部分<br/>例如 Req A 已算 256、本轮 256 个 token；Req B 在 decode，1 个；Req C 带 K 个 draft，1 + K 个 |
| ② 选执行模式 | `dispatch_cg_and_sync_dp()` | 看这一批有几个请求、几个 token，决定用哪张 CUDA Graph，还是 eager | 先选图，才知道输入要补齐到多长，见第四章 |
| ③ 拼输入 | `prepare_inputs()` | 从 slot 取数，拼成一条 `input_ids`、`positions` | CPU 只往显存拷几个小数组：`idx_mapping`（批次里第几个请求在哪个 slot）、`query_start_loc`（每个请求从第几个 token 开始）<br/>token 本身由 GPU 上的小 kernel 去 slot 里取<br/>**Prefix Cache 命中的那段已计入 `num_computed_tokens`，不在本轮 token 里** |
| ④ 准备 attention metadata | `prepare_attn()` | 告诉 kernel 每个请求能读哪些 block、新的 KV 写到哪里 | `gather_block_tables()` 按 `idx_mapping` 抄出本步的 block table<br/>`compute_slot_mappings()` 算出每个 token 的 `slot_mapping` |

Table: SchedulerOutput 到 GPU 输入的四步翻译

#### 2.3 Worker 一侧的数据结构

把四步涉及的对象画在一起，`block_id` 从 `SchedulerOutput` 一路走到 KV Cache 张量：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：Worker 一侧：block_id 落到请求的 slot，再由每步的批次派生出 slot_mapping
flowchart TB
    SO2["<b>SchedulerOutput</b><br/>• 新请求：prompt token ids + block_ids<br/>• 已有请求：new_block_ids 增量"]
    subgraph WK["WorkerProc：GPUModelRunner"]
        direction TB
        RS["<b>RequestState：每个请求一行</b><br/>• req_id_to_index：request_id → slot<br/>• all_token_ids、num_computed_tokens<br/>• last_sampled_tokens、draft_tokens"]
        BT["<b>BlockTables：同样按 slot 存</b><br/>• block_table#91;slot, j#93; = block_id<br/>• 每个 KV cache group 一张"]
        IB["<b>InputBatch：每步现拼</b><br/>• idx_mapping：批次里第几个 → 哪个 slot<br/>• input_ids、positions、query_start_loc、seq_lens"]
        SM["<b>slot_mapping</b><br/>• 每个 token 写到哪一格<br/>• = block_id × block_size + 偏移<br/>• 由 Triton kernel 在 GPU 上算"]
        KV["<b>KV Cache 张量（GPU HBM）</b><br/>• 按 block_id、偏移定位"]
    end
    SO2 -- "token、已算个数" --> RS
    SO2 -- "block_id" --> BT
    RS -- "按 idx_mapping 取数" --> IB
    BT -- "按 idx_mapping 取行" --> SM
    IB -- "每个 token 的位置" --> SM
    SM -- "写入新的 K、V" --> KV
    BT -. "attention kernel 按行读 KV" .-> KV
    classDef state fill:#e8f1ff,stroke:#3b6fb6;
    classDef msg fill:#fff4e0,stroke:#d9822b;
    classDef mem fill:#e9f7e9,stroke:#3a8a3a;
    class RS,IB,BT state;
    class SO2 msg;
    class SM,KV mem;
```

**说明**：

- **slot 在请求活着的时候不变**。其他请求结束，不会让它搬家。
- **批次的顺序每步不同**：先排带 draft 的和 decode 的请求，再排 prefill。`idx_mapping` 记着「批次里第 i 个请求在哪个 slot」，GPU 上的 kernel 靠它取数和写回。
- **名字有点像，注意区分**：slot 是请求的行号；`slot_mapping` 里的是 KV 张量的格子号。

#### 2.4 代入一个例子：从 request_id 到显存里的一格
{: id="代入一个例子从-request_id-到显存里的一格"}

用[《Scheduler》](/scheduler-batch-and-fairness.html)里的 5 个小请求看这个过程，每个 block 只放 4 个 token。R0 刚来，这一步要算 3 个 token；R1 到 R4 各算 1 个，一共 7 个。蓝色的 R1 从头跟到尾：

![R1 的 request_id 怎样变成 KV 张量里的第 6 格：EngineCore 里的 block 元数据、Worker 的 slot 表、这一步的批次](/img/in-post/gpu-execution-kernels-and-graphs-request-to-slot.svg)

**说明**：

- **EngineCore 用 request_id 查 block_id**。R1 占了 block 3 和 block 1，block_id 不必连续。
- **消息里只有整数**：R1 算 1 个 token，已经算过 6 个。这一步没给它新的 block，就不带 block_id。
- **Worker 用 request_id 查 slot**。R1 第一次来的时候领到了 slot 2，block table、已算的个数、上一个 token 都记在这一行。请求结束，slot 才还回去。
- **每步现拼一批**。从 5 个 slot 里取出 7 个 token，排成一条，用完就丢。它们的先后顺序和 slot 顺序无关，所以多记一行「来自 slot」。
- **最后算出写到哪一格**，公式是 block_id × block_size + 偏移。R1 的位置是 6，6 ÷ 4 = 1 余 2，落在它的第 2 个 block，偏移是 2。第 2 个 block 是 block 1，所以写到 1 × 4 + 2 = 6。其他请求也这样算，例如 R2 的位置 3 在 block 4，写到 4 × 4 + 3 = 19。

翻译完，**给 GPU 的**是 `input_ids`、`positions` 和 attention metadata，**从 GPU 拿回的**是 `hidden_states → logits → sampled_token_ids`。

#### 2.5 为什么需要这层翻译

原因在前两篇讲过的几个设计里：

- KV 分 block 存、不连续，所以要用 `slot_mapping` 逐个 token 给出落点；
- Prefix Cache 让几个请求共用同一个 block，所以要用 block table 说明每个请求能读哪些；
- CUDA Graph 要求形状固定，所以要在这里决定补齐到多长。

### 3. forward 里的 kernel 从哪来：Python 怎样调到 C++ / CUDA / Triton

模型文件是 Python 写的，真正在 GPU 上跑的是 kernel。中间隔着 PyTorch 的 dispatcher：它是一张表，记着「这个算子在这种设备上由哪段代码实现」（见[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)）。vLLM 有三条路把自己的 kernel 放进去：

- **C++ / CUDA 写的**：编译成 `.so`，加载时向 dispatcher 登记。`csrc/torch_bindings.cpp` 用 `STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops)` 声明算子，用 `STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops)` 挂上 CUDA 实现。Python 通过 `torch.ops._C.<算子名>` 调用，`vllm/_custom_ops.py` 再包一层同名函数。
- **Python 函数注册成算子**：attention 层的 `unified_attention_with_output` 由 `direct_register_custom_op()`（`vllm/utils/torch_utils.py`）注册成 `torch.ops.vllm.*`。它内部再去调 FlashAttention 或 Triton kernel。注册成算子以后，`torch.compile` 把它当成一个不可拆的节点，第四章的分段录图就在这种节点处切开。
- **Triton 写的**：`.py` 文件，第一次运行时编译成 GPU 代码，不进 `.so`。很多 attention 和 MoE 的 kernel 用它写。

| Python 一侧的调用 | 落到的实现 | GPU 硬件 |
|---|---|---|
| `vllm/_custom_ops.py` 的 `rms_norm()` → `torch.ops._C.rms_norm` | `csrc/layernorm_kernels.cu`，编进 `.so` | CUDA Cores |
| `torch.ops.vllm.unified_attention_with_output`（`vllm/model_executor/layers/attention/attention.py`） | Attention backend：FlashAttention、FlashInfer，或 Triton kernel（`.py`） | Tensor Cores |
| `fused_moe()`（`vllm/model_executor/layers/fused_moe/`） | `csrc/moe/` 或 Triton experts（`.py`） | Tensor Cores |
| `torch.matmul()` / 线性层 | PyTorch 自带的 cuBLAS GEMM | Tensor Cores |

Table: 从 Python 调用到 GPU 硬件的对应

这些 `.so` 怎样从 `csrc/` 编译进 wheel，见[《vLLM 整体架构》的开发视图](/vllm-architecture-overview.html#4-编译和打包一个-wheel-里有什么)。

### 4. 一次 forward 里：Prefill 和 Decode 各怎样走

前面几节讲输入怎样进 GPU。这一节看模型里面：token id 在一层 Attention 里怎样变成 Q、K、V，KV Cache 什么时候写、什么时候读。[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html#四读-prompt-和生成瓶颈正好相反)算过两种步骤的时间，原因就在下面这张图里。

#### 4.1 同一层里的数据流

图中 N 是 prompt 的 token 数，L 是走到这一步时的总 token 数，$$H$$ 是 Q 的头数，$$H_{kv}$$ 是 KV 的头数，$$d$$ 是每个头的维度：

![Prefill 与 Decode 的数据流对照](/img/in-post/vllm-request-lifecycle-prefill-decode-dataflow.svg)

**说明**：

- **Prefill 只写不读**：N 个 token 一起算出 N 行 Q、K、V，K 和 V 写进 KV Cache；注意力用的就是刚算出的这 N 行。（开头命中了 Prefix Cache 时，命中的部分不再算，直接从缓存里读。）
- **Decode 写 1 个、读 L 个**：新 token 只算出 1 行 q、k、v，k 和 v 追加进 KV Cache，再把 L 个位置全部读出来和 q 做注意力。右图的绿色箭头就是这次读取，请求越长读得越多。
- **两边都只采样 1 个 token**：Prefill 算出了 N 个位置的结果，但只有最后一个位置用来选下一个 token。

#### 4.2 逐项对比

| 维度 | Prefill | Decode | 说明 |
|---|---|---|---|
| 单步输入的 token 数 | N 个 | 每个请求 1 个 | Prefill 一次送进整段 prompt；Decode 只送进上一步刚采样出的那个 token |
| 单个请求内的并行度 | 高 | 低 | Prefill 的矩阵乘有 N 行，同时算；Decode 每步只有 1 行，下一个 token 要等这一个采样完 |
| 跨请求的并行 | 可以拼 batch | 必须拼 batch | Decode 要把很多请求各自的 1 行拼在一起，矩阵乘才够大。请求随时结束、随时加入，所以每步都重新组 batch，见[《Scheduler》](/scheduler-batch-and-fairness.html) |
| KV Cache 操作 | 写入 N 个位置 | 追加 1 个位置，读取全部 L 个 | 每个 token 的 K、V 算出来就存下，后面每个 token 做注意力时都要读 |
| 注意力的计算量 | $$O(N^2 \cdot d)$$ | $$O(L \cdot d)$$ | Prefill 是 N 个 query 对 N 个 key，Decode 是 1 个 query 对 L 个 key |
| 总计算量 | $$O(N \cdot d^2 + N^2 \cdot d)$$ | 每步 $$O(d^2 + L \cdot d)$$ | $$d^2$$ 那一项是投影和 MLP，每个 token 都要过一遍；另一项是上一行的注意力。这两行的 $$d$$ 指模型的隐藏维度，常数倍省略 |
| 典型瓶颈 | 计算 | 读显存 | 权重都要读一遍。Prefill 读一遍算 N 行，算得多；Decode 读一遍只算 1 行，还要加上 L 个位置的 KV，读得多 |
| 常见优化 | FlashAttention 分块计算、Chunked Prefill | 分页 KV、Flash-Decoding、CUDA Graph | Prefill 的难处是 N × N 的分数矩阵，分块算就不用写回显存。Decode 要从分散的块里读 KV，单条很长时再切成几段并行读。见第五章 |
| CUDA Graph 能不能用上 | 常常用不上 | 通常能用上 | CUDA Graph 要按档位提前录好，H100 上默认最大一档是 512 个 token。纯 Decode 一步的 token 数等于请求数，容易落在档内；Prefill 一步动辄几千个 token，超出后就逐个发射 kernel。见第四章 |

Table: Prefill 与 Decode 的对比

#### 4.3 代入例子：同一个请求的三步

还是 Llama-3-70B，prompt 2050 个 token，生成 300 个。每个 token 的 KV 是 320 KiB（8 张卡合计），读写的字节数都是 token 数 × 320 KiB：

| | 第 1 步：Prefill | 第 2 步：Decode | 第 300 步：Decode |
|---|---:|---:|---:|
| 输入几个 token | 2050 | 1 | 1 |
| 每个注意力头算多少对 q 和 k | 约 210 万 | 2051 | 2349 |
| 写入 KV | 641 MiB | 320 KiB | 320 KiB |
| 读出 KV | 0 | 641 MiB | 734 MiB |
| 选出几个 token | 1 | 1 | 1 |

Table: 同一个请求的三步各算多少、读写多少

**说明**：

- **算得差很多**：第 1 步的注意力有 2050 × 2051 ÷ 2 ≈ 210 万对，第 2 步只有 2051 对，差一千倍。
- **读得差不多**：第 2 步只算 1 个 token，却要把 641 MiB 的 KV 读一遍，外加一整份权重。所以一个请求单独生成很不划算，要很多请求拼在一起，分摊读权重的开销。
- **越往后读得越多**：从 641 MiB 涨到 734 MiB，因为每一步都多出 1 个 token 的 KV。

#### 4.4 vLLM 的一步里，两种混着算

上面按单个请求分开讲，vLLM 执行时不分两个阶段：同一步里，有的请求分到几百个 token（在做 Prefill），有的只分到 1 个（在做 Decode），它们拼成一条输入，一次 forward 算完。第 2 节的例子就是这样的一步：R0 做 Prefill，分到 3 个 token；R1 到 R4 做 Decode，各 1 个；7 个 token 一起算。

## 三、异步调度：GPU 算这一步时，CPU 排好下一步

> **每步结束后，CPU 要处理输出、排下一步、准备输入。这段时间 GPU 不能闲着，该怎么办？[^q2]**

### 1. 两种排法：一步的时间是相加，还是取较长的

一步里 CPU 要做的事：处理上一步的结果、`schedule()`、拼输入。GPU 要做的事：forward 和采样。两种排法，每步的时间不同：

$$
\text{同步} = T_\text{CPU} + T_\text{GPU}, \qquad \text{异步} = \max(T_\text{CPU},\ T_\text{GPU})
$$

代入 CPU 3 ms、GPU 10 ms：

![CPU 的活放在哪里做：同步时每步 13 ms、GPU 空等 3 ms，异步时每步 10 ms](/img/in-post/vllm-request-lifecycle-async-scheduling.svg)

同步时 GPU 有 23% 的时间在等。异步时只要 CPU 比 GPU 快，它用多少时间都看不出来。

要做到这一点，需要两件事：

1. 一步之内，CPU 提交完就走，不停下来等 GPU（第 2、3 节）；
2. 上一步的 token 还没出来，也能把下一步排好（第 4、5 节）。

### 2. 一步之内的时序：CPU 与 GPU 在哪里等谁

vLLM 把一步拆成 `execute_model()` 和 `sample_tokens()` 两次调用：

```mermaid
%% 图：一步之内 CPU 与 GPU 在哪里等谁：两次调用都只提交、不等待，真正的等待在输出线程里
sequenceDiagram
    participant EC as EngineCore<br/>(CPU, 单独的进程)
    participant MR as GPUModelRunner<br/>(CPU, Worker 进程)
    participant GPU as GPU 主 stream
    participant OUT as 输出线程<br/>(CPU, Worker 进程)

    EC->>MR: execute_model(SchedulerOutput)
    Note over EC: 不等结果, 接着去算 get_grammar_bitmask()
    activate MR
    MR->>MR: add_requests(), update_requests(): 更新 slot
    MR->>MR: dispatch_cg_and_sync_dp(): 选图
    MR->>GPU: prepare_inputs(): 拷几个小数组, 提交取数的 kernel
    MR->>GPU: prepare_attn(): 提交算 block table 和 slot_mapping 的 kernel
    MR->>GPU: 重放一张 CUDA Graph, 或逐个提交 kernel
    Note over MR,GPU: 以上全部只提交, 提交完就返回, GPU 往往还在算
    MR-->>EC: 返回 None, hidden_states 留在显存
    deactivate MR
    EC->>MR: sample_tokens(grammar_output)
    activate MR
    MR->>GPU: 提交采样 kernel
    MR->>GPU: AsyncOutput: 在另一条 copy stream 上把 token 拷回 CPU
    MR->>GPU: post_update(): 把新 token 写进 slot
    MR->>OUT: 交出 AsyncOutput
    deactivate MR
    GPU-->>OUT: copy_event.synchronize() 等拷贝完成
    OUT-->>EC: ModelRunnerOutput(sampled_token_ids)
    EC->>EC: update_from_output()
```

**说明**：

1. **stream 是 GPU 的任务队列**。CPU 往里提交 kernel 和拷贝，提交完就能去做别的，GPU 按顺序执行。两条 stream 互不阻塞，所以拷贝可以和下一步的计算同时进行。
2. **主线程从头到尾不等 GPU**。它提交完这一步，马上可以接下一步的 `execute_model()`。
3. **等待放在单独的输出线程里**。`async_output_busy_loop()` 等拷贝完成，再把结果发给 EngineCore。
4. **为什么拆成两次调用**：有的事要在采样之前由 CPU 做完，例如结构化输出要算出「这一步允许哪些 token」（grammar bitmask）。拆开以后，这段 CPU 时间正好和 forward 重叠。

### 3. Worker 进程的常驻循环：execute_model 只是一个方法名

消息怎样到 `GPUModelRunner` 手里？多卡时每张卡一个 WorkerProc 进程，里面跑着一个死循环 `worker_busy_loop()`（`vllm/v1/executor/multiproc_executor.py`）：

1. 从共享内存队列 `rpc_broadcast_mq` 取一条消息：方法名、参数、这次要谁回复（`output_rank`）。没有消息就停在这里等。
2. 方法名是字符串，就用 `getattr()` 找到 `Worker` 上的同名方法；是字节串，说明发来的是一个序列化的函数，还原后调用。
3. 调用它。需要回复的那个 rank 把返回值交给输出线程，其他 rank 算完就丢掉。

```text title="WorkerProc 里的调用栈"
WorkerProc（每张卡一个进程）              vllm/v1/
└─ worker_busy_loop()                     executor/multiproc_executor.py
   └─ Worker.execute_model() / sample_tokens()   worker/gpu_worker.py
      └─ GPUModelRunner                   worker/gpu/model_runner.py
         ├─ add_requests() / update_requests()   CPU：更新 slot
         ├─ prepare_inputs() / prepare_attn()    提交取数的 kernel
         ├─ run_fullgraph() / run_pw_graph() / model()   提交 forward
         ├─ sample()                             提交采样
         └─ speculator.propose()                 提交下一步的 draft（开投机时）
```

请求本身不在这个栈上，它只是 `SchedulerOutput` 里的几个数。每一步的调用栈都一样。单卡时没有 WorkerProc，EngineCore 进程直接调用 `Worker` 的方法。

### 4. 提前排好下一步：占位符与两步队列

第 1 步的 token 还没算出来，第 2 步怎么排？

**Scheduler 只需要知道「每个请求再算 1 个」，不需要知道是哪个 token**。`AsyncScheduler._update_after_schedule()` 在排完一步后，给每个请求记一个占位：

```python title="vllm/v1/core/sched/async_scheduler.py（节选）"
request.num_output_placeholders += (
    self.num_sampled_tokens_per_step + cur_num_spec_tokens
)
# Add placeholders for the new draft/spec tokens.
request.spec_token_ids = spec_token_placeholders   # [-1] * K
```

排下一步时，把占位也算进去：

$$
\text{num\_new\_tokens} = \text{已有的 token 数} + \text{占位数} - \text{num\_computed\_tokens}
$$

代入第二章的 R1（没开投机解码）。它有 7 个 token，已算 6 个：

| 时刻 | 已有的 token | 占位 | 已算过 | 该算几个 |
|---|---:|---:|---:|---:|
| 排第 N 步 | 7 | 0 | 6 | 7 + 0 − 6 = 1 |
| 排完第 N 步，结果没回来 | 7 | 1 | 7 | 7 + 1 − 7 = 1 |
| 如果等第 N 步的 token 回来再排 | 8 | 0 | 7 | 8 + 0 − 7 = 1 |

Table: R1 的占位怎样记账

第二行和第三行算出的都是 1，所以不用等第 N 步的 token 回来，就能分 token 预算和 KV block。

EngineCore 用一个长度为 2 的队列控制提前量（`step_with_batch_queue()`，参数 `async_scheduling_depth`，默认 2）：**队列没满就先排新的一步，满了才停下来等最早那步的结果**。

![异步调度的三步：EngineCore 连排两步后才等结果，GPU 一步接一步不空等](/img/in-post/gpu-execution-kernels-and-graphs-async-timeline.svg)

排得更深没有必要：GPU 手上始终有一步等着，就不会空。提前得越多，请求结束时白算的也越多。

### 5. token 留在 GPU：下一步直接从 slot 取

占位解决了 CPU 怎么排，GPU 真正计算时还是要知道上一个 token 是什么。它就在显存里：采样出来以后，`post_update()` 把它写进请求的 slot，下一步的 `prepare_inputs()` 再按 slot 取出来。

![三个 decode 请求连着走两步：第 N 步选出的 88、415、2077 写进 slot，第 N+1 步直接取来当输入](/img/in-post/gpu-execution-kernels-and-graphs-last-token-on-gpu.svg)

**说明**：

- **取和写都由 GPU 上的 kernel 做**，两步的 kernel 排在同一条 stream 上，前一步写完，后一步才会取，顺序不会乱。
- **回 CPU 的那一份只用来给用户**：判断是不是结束、转成文字、发出去。它晚一点到，不影响下一步计算。
- **slot 固定不动很重要**。如果请求会换行，CPU 排第 N+1 步时，就要先知道第 N 步之后谁搬到了哪里。

### 6. 异步调度的代价与例外

- **结束得晚一步**。第 N 步选出了结束符，第 N+1 步已经发出去了。那个请求在第 N+1 步多算的 1 个 token 会被丢掉。因为达到 `max_tokens` 而结束的不会，个数提前就知道。
- **有些步骤必须等**。结构化输出要根据上一个 token 才能算出下一步允许哪些 token。这时 `execute_model()` 照常先发出去，`sample_tokens()` 等上一步的 token 回来再发，forward 的时间仍然被用上了。
- **默认开着**。embedding 这类 pooling 模型没有「下一步」，不用它；executor 不支持时也会自动关掉。`--no-async-scheduling` 可以手动关，用来排查问题。

GPU 现在一步接一步，不再等 CPU 排队。但一步之内，上千个 kernel 还是 CPU 一个个提交的。

## 四、CUDA Graph：上千个 kernel 一次提交

### 1. 痛点：GPU 等 CPU 提交 kernel

#### 1.1 一步要提交上千个 kernel

Decode 的一步要启动**上千个** kernel。以 80 层的 Llama-3-70B 为例，一层就有：

- RMSNorm × 2、QKV 投影、RoPE、KV 写入、Attention、输出投影；
- MLP 的 GEMM × 2 和激活；
- TP=8 时再加 all-reduce × 2。

十几个 kernel × 80 层，一步上千次提交。

#### 1.2 什么时候 GPU 会空等

提交是异步的，CPU 交完就走，不等 GPU 算完。平时 CPU 跑在前面，把 GPU 的队列填满，提交的开销看不见。只有一种情况会露出来：

> **一个 kernel 在 GPU 上的执行时间，比 CPU 提交它的时间还短。这时 GPU 追上 CPU，队列空了，开始出现气泡。**

Prefill 的 kernel 动辄跑几百微秒，CPU 提交一次几微秒，GPU 追不上 CPU。Decode 里却有大量一两微秒就算完的小 kernel。

#### 1.3 用 3 个小 kernel 看气泡怎样出现

![无 CUDA Graph：Decode 阶段的 Launch-Bound 气泡](/img/in-post/gpu-execution-kernels-and-graphs-launch-bound-bubbles.svg)

**说明**：

1. 时刻 0，CPU 开始提交 K1，花了 4 μs。
2. 时刻 4，CPU 提交完 K1，立刻开始提交 K2；同一时间 GPU 拿到 K1 开始执行。
3. 时刻 5.5，GPU 只用 1.5 μs 就把 K1 算完了，去队列里找 K2，发现 K2 要到时刻 7 才提交完，只能空转 1.5 μs。
4. 时刻 7 到 9 GPU 算 K2；K3 的提交更慢，要到时刻 12 才完成，GPU 又空转 3 μs。

放大到一步。假设有 400 个这样的小 kernel，提交平均 4 μs、执行平均 1.5 μs：

- 总时间由 CPU 决定：400 × 4 = 1600 μs；
- GPU 真正干活：400 × 1.5 = 600 μs；
- GPU 空等：1600 − 600 = 1000 μs，占 62.5%。

### 2. 办法：先录一遍，之后一次重放

#### 2.1 录下来的是什么

**CUDA Graph 把一串 kernel 的提交录下来，以后用一次提交重放整串**。中间没有 CPU 参与，气泡就没有了：

![CUDA Graph：一次 Launch 重放整个 Decode 步](/img/in-post/gpu-execution-kernels-and-graphs-cuda-graph-replay.svg)

它**没有把 forward 变成一个大 kernel**：每个 kernel 还是原来那个，执行时间也不变，省的只是提交和中间的空隙。

#### 2.2 能省多少

接着上一节的例子。假设一步里所有 kernel 的执行时间加起来是 8000 μs，另有 1000 μs 是那 400 个小 kernel 之间的空等：

- 逐个提交：8000 + 1000 = 9000 μs；
- 重放一张图：一次提交约 10 μs，加上 8000 μs，共 8010 μs，省 11%。

实际省多少，看原来有多少气泡：模型越小、卡越多、请求越少，每个 kernel 越短，省得越多。

#### 2.3 三条约束：形状、地址、流程都不能变

录下来的东西是死的，所以有三条约束：

| 约束 | 原因 | vLLM 怎么满足 |
|---|---|---|
| 形状固定 | 每个 kernel 处理多少行已经写死 | 按档位各录一张，运行时补齐到最近的档位（第 3 节） |
| 地址固定 | 图里记的是指针 | 输入输出都用固定的 buffer，每步只改内容（第 3 节） |
| 中间没有 CPU 的判断 | `if`、循环次数在录制时就定了 | 形状多变的部分留在图外（第 4、5 节） |

Table: CUDA Graph 的三条约束

> [!NOTE] Java 经验参照：录下来的是地址，不是数据
>
> CUDA Graph 很像 JIT：把一段反复执行、形状稳定的代码先录（编）一次，之后直接跑这份产物，省掉每次的解释与发射开销。两处差别：
>
> - **录下来的是地址**。图里固化了每个 kernel 的参数指针，所以每一步都要把新的输入写进录制时那几块固定 buffer。JIT 编出来的代码换一组入参照样能跑，这里不行。
> - **没有自动退路**。JIT 发现假设不成立会 deopt 回解释执行；CUDA Graph 遇到没录过的形状，引擎要自己改走逐个提交的路，慢一截。所以重点在「怎么让每一步都落进录过的档位里」。

### 3. 怎样用：启动时按档位录好，每步查表重放

#### 3.1 启动时录图：每一档存一张

`CudaGraphManager`（`vllm/v1/worker/gpu/cudagraph_utils.py`）对每一个档位跑一遍假数据，把录好的图放进字典 `graphs`。字典的 key 是 `BatchExecutionDescriptor`，由这几个字段拼成：

| 字段 | 含义 |
|---|---|
| `cg_mode` | 整图还是分段，见第 4 节 |
| `num_tokens` | 这张图一共处理几个 token |
| `num_reqs` | 最多几个请求；分段图不限，填 `None` |
| `uniform_token_count` | 每个请求几个 token，只有 decode 图要填 |
| `num_active_loras` | 按几个 LoRA adapter 录的，没开 LoRA 时是 0 |

Table: BatchExecutionDescriptor 的主要字段

#### 3.2 档位怎样分

档位按两种方式数：

- **decode 图按请求数分档**：每个请求固定 1 个 token（开投机解码时是 1 + K 个），请求数定了，形状就定了。最大一档不超过 `max_num_seqs`。
- **prefill 或混合批次按 token 总数分档**：每个请求的 token 数不一样，只固定总数。

![CUDA Graph 的分档、录图与查图](/img/in-post/gpu-execution-kernels-and-graphs-cudagraph-buckets.svg)

H100 上默认是 1、2、4，然后 8 到 248 每隔 8 一档，256 到 512 每隔 16 一档，共 51 档。小的时候密、大的时候疏，是因为补齐的浪费要看比例：3 补到 4 浪费四分之一，500 补到 512 只浪费 2%。

> [!NOTE] 开了 LoRA，图的数量翻倍
>
> LoRA 是在原来的权重旁边加一份小权重，带 LoRA 的请求每层要多跑几个 kernel。图里有哪些 kernel 是录死的，所以每一档默认录两张：一张没有 LoRA，一张按最多的 adapter 数录。一批里只要有一个请求用了 LoRA，就用后一张。

#### 3.3 每一步查表

`dispatch()` 按顺序试：

1. 这一批是不是纯 decode（每个请求的 token 数都相同）？是，就按请求数找最近的 decode 图。例如 5 个请求用 8 个请求的图。
2. 不是，就按 token 总数找最近的一档。例如 13 个 token 用 16 的图。
3. 都没有，例如一步 600 个 token，超过最大的 512，就不用图，逐个提交。

{% include anim.html name="gpu-execution-kernels-and-graphs-cudagraph-dispatch-steps" title="一次 dispatch 的逐步演示：5 个 decode 请求命中 FULL 图，13 token 的混合批次用 PIECEWISE 图，600 token 走 eager（档位与 buffer 只画几档）" %}

#### 3.4 补齐的格子怎么填

各档的图共用同一组 buffer，8 档读前 8 格，16 档读前 16 格，首地址相同。5 个请求用 8 档时，后 3 格是多出来的：

![录好的图与固定输入 buffer 的关系](/img/in-post/gpu-execution-kernels-and-graphs-cudagraph-entry-buffers.svg)

**说明**：

- `seq_lens` 填 0，attention 对这一行什么也不读；`slot_mapping` 填 −1，不写 KV。
- `input_ids`、`positions` 不用清，留着上一步的旧值也没关系，算出来的结果没有人用。
- 输出也写在固定的 buffer 里，只取前 5 行。

#### 3.5 自己设档位

上面两种分档各有一组参数：

| 参数 | 管什么 |
|---|---|
| `max_prefill_cudagraph_capture_tokens`<br/>`prefill_cudagraph_capture_token_sizes` | 按 token 数分档：最大一档，或者直接列出所有档 |
| `max_decode_cudagraph_capture_requests`<br/>`decode_cudagraph_capture_request_sizes` | 按请求数分档：同上 |

Table: 控制 CUDA Graph 档位的参数

默认值随显卡变。Blackwell 数据中心卡上，按 token 数的最大一档是 8192，按请求数的可以到 `max_num_seqs`，所以大部分 prefill 也能用上图。代价是启动更慢，图占的显存更多。

### 4. 整图还是分段：五种模式

#### 4.1 两种录法：FULL 与 PIECEWISE

形状多变的地方主要是 attention：每个请求读多长的 KV 都不一样。于是有两种录法：

- **FULL**：连 attention 在内，整个 forward 录成一张图。要求 attention 的后端能接受固定形状的输入。纯 decode 每个请求只有 1 个 token，容易满足。
- **PIECEWISE**：在 attention 处切开，其余部分一段一段录，attention 由 CPU 逐次提交。混合批次用它。

#### 4.2 五种模式：两类批次各用哪种录法

`cudagraph_mode` 决定两类批次各用哪种录法（`vllm/config/compilation.py`）。后两个是组合，前一项给纯 decode，后一项给其他批次：

```python title="vllm/config/compilation.py：CUDAGraphMode"
class CUDAGraphMode(enum.Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2
    FULL_DECODE_ONLY = (FULL, NONE)
    FULL_AND_PIECEWISE = (FULL, PIECEWISE)
```

| 模式 | 纯 decode 批次 | 含 prefill 的批次 | 什么时候用 |
|---|---|---|---|
| `NONE` | 逐个提交 | 逐个提交 | 调试；attention 后端不支持 CUDA Graph |
| `PIECEWISE` | 分段 | 分段 | attention 后端不支持整图 |
| `FULL` | 整图 | 整图 | 小模型、短 prompt；要求后端支持 prefill 的整图 |
| `FULL_DECODE_ONLY` | 整图 | 逐个提交 | [PD 分离](/prefill-decode-disaggregation.html)里的 D 实例：没有 prefill，省下分段图的显存 |
| `FULL_AND_PIECEWISE`（默认） | 整图 | 分段 | 大多数模型上最快；两套图都常驻，占显存最多 |

Table: cudagraph_mode 的五种模式

#### 4.3 PIECEWISE 在一层里切在哪

PIECEWISE 落到一层 Transformer 上是这样：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：PIECEWISE CUDA Graph 落到一层 Transformer：在 KV 写入与 attention 处切开，前后两段各录成 CUDA Graph，这两个算子由 eager 调用
flowchart TB
    IN["上一层输出 hidden #91;num_tokens, hidden#93;"] --> SEG1
    subgraph SEG1["段 i：Inductor 编译 → 录成 CUDA Graph（按 num_tokens 桶固定形状）"]
        N1["RMSNorm"] --> QKV["QKV GEMM（QKVParallelLinear）"] --> ROPE["RoPE"]
    end
    SEG1 --> ATT["<b>切图算子：eager 调用</b><br/>• unified_kv_cache_update：写 paged KV<br/>• unified_attention_with_output：调 FlashAttention 等<br/>• 形状随每个请求的 seq_len 变化"]
    ATT --> SEG2
    subgraph SEG2["段 i+1：编译 → CUDA Graph"]
        OPJ["O Proj GEMM"] --> AR1["All-Reduce（TP）"] --> N2["Fused Add + RMSNorm"] --> MLP["Gate/Up GEMM → SiLU·Mul → Down GEMM"] --> AR2["All-Reduce（TP）"]
    end
    SEG2 --> NEXT["<b>下一层的段 i+2 …</b><br/>（段 i+1 与下一层的段 i+2 之间无 splitting_op，实际合为同一段）"]
    classDef graphseg fill:#e8f5e9,stroke:#1b5e20;
    classDef eager fill:#fff3e0,stroke:#e65100;
    classDef plain fill:#f5f5f5,stroke:#616161;
    class N1,QKV,ROPE,OPJ,AR1,N2,MLP,AR2 graphseg;
    class ATT eager;
    class IN,NEXT plain;
```

**说明**：

- **切图算子**是 `splitting_ops` 列表里的算子，默认是各种 attention 算子，加上 KV 写入算子 `unified_kv_cache_update`。相邻的两个切图算子归进同一段。
- 80 层的模型切成 81 段图，中间夹 80 次 attention。上一层的后半段和下一层的前半段连在一起，是同一段。
- 绿色的段里没有气泡。橙色的 attention 要由 CPU 提交，但它是一层里最耗时的 kernel，提交的开销相对很小。
- **切口也是算子融合的边界**：RoPE 和 KV 写入在切口两边，不能融成一个 kernel，见[第五章第 5 节](#5-切图的位置就是融合的边界)。

### 5. 怎样切：先编译再切，还是一边跑一边切

分段有两种实现：

| | 编译时切 | 运行时切（breakable CUDA Graph） |
|---|---|---|
| 怎么切 | `torch.compile` 先把 forward 变成一张计算图，在切图算子处切开，每段单独编译、单独录 | 直接跑一遍 Python 的 forward，边跑边录；遇到标了 `@eager_break_during_capture` 的函数，先结束当前这段，执行它，再开始录下一段 |
| 得到什么 | 每段一个编译好的函数，各自带一组图 | 一张有序的列表：重放图 1 → 调 attention → 重放图 2 → …… |
| 要不要 `torch.compile` | 要 | 不要，编译模式是 `NONE` |
| 编译期融合 | 有 | 没有，靠模型文件里手写的融合 kernel |
| 默认给谁用 | 大多数模型，包括 Llama | DeepSeek-V3.2 / V4、GLM-5、Qwen3.5 等 |

Table: PIECEWISE 的两种实现

结构复杂的模型常常已经手写好了融合 kernel，编译得不到多少好处，还要付编译的时间，也更容易出错，所以走第二种。`VLLM_USE_BREAKABLE_CUDAGRAPH` 可以手动打开或关闭。

**CUDA Graph 和 `torch.compile` 是两件事**：前者省提交，后者生成融合 kernel。只有「编译时切」这条路需要两者一起用，整图不开编译也能录。

气泡没有了，GPU 能一个接一个地跑 kernel。接下来要看的是，每个 kernel 里它有多少时间在等显存。

## 五、减少 HBM 读写：FlashAttention、线性注意力层与算子融合

GPU 的数据放在两个地方：

- **HBM**：显存，大（H100 有 80 GB），慢（3.35 TB/s）。权重和 KV 都在这里。
- **SRAM**：每个计算单元（SM）自带的片上内存，小（H100 每个 SM 256 KB），快一个数量级以上。

算得快不快，常常取决于要和 HBM 来回搬多少数据（完整的分析方法见[《GPU 为什么这样设计》](/gpu-architecture-and-roofline.html)）：

> **HBM 流量 = 搬运次数 × 每次搬运的数据量**

这一章减少次数，办法是**让中间结果留在 SRAM 里，不写回 HBM**：FlashAttention 在一个算子内部这么做，算子融合在几个算子之间这么做。下一章的量化减少每次搬的数据量。

### 1. FlashAttention：N×N 的中间矩阵不写回显存

#### 1.1 标准做法为什么慢

注意力的公式是 $$\text{softmax}(QK^\top/\sqrt{d})\,V$$。照着公式分三步算，会产生两个 N × N 的中间矩阵：打分 S 和归一化后的 P。N 是 token 数。

![Standard Attention 的三次 HBM 读写](/img/in-post/gpu-execution-kernels-and-graphs-standard-attention-hbm.svg)

S 写一次、读一次，P 也写一次、读一次，一共搬 4 遍 N × N。代入 2050 个 token、每个数 2 字节：一个头的 S 是 8.4 MB，64 个头是 538 MB，搬 4 遍是 2.2 GB。而真正要的输出只有 2050 × 8192 × 2 字节 = 34 MB。

#### 1.2 分块：每次只算一小块，用完就丢

FlashAttention 把 Q、K、V 切成小块，每次在 SRAM 里算出一小块 S，马上用掉：

![FlashAttention 的 Tiling：只在 SRAM 里出现](/img/in-post/gpu-execution-kernels-and-graphs-flash-tiling.svg)

| 留在 SRAM 里的东西 | 形状 | 说明 |
|---|---|---|
| `Q_tile` | `[Bq, d]` | 从 HBM 读入 |
| `K_tile`、`V_tile` | `[Bk, d]` | 沿 K、V 方向一块块读入 |
| `S_tile` | `[Bq, Bk]` | 算完就用掉，不写回 |
| `O_acc` | `[Bq, d]` | 累加中的输出 |
| `m`、`l` | `[Bq]` | 到目前为止每行的最大值、指数和 |

Table: FlashAttention 留在 SRAM 里的张量

#### 1.3 没看到整行，怎么做 softmax

softmax 要除以整行的和，为了不溢出还要先减去整行的最大值。分块以后，算第一块时还不知道后面有没有更大的数。办法是**先按目前的最大值算，发现更大的，就把之前的累加结果按比例缩小一次**：

```python title="FlashAttention 的循环：一个 Q_tile"
m, l, O_acc = -inf, 0, 0
for each K_tile, V_tile:                               # 沿 KV 方向
    S_tile = Q_tile @ K_tileᵀ / sqrt(d)                # 在 SRAM 里，不写回
    m_new  = max(m, rowmax(S_tile))                    # 更新每行的最大值
    P_tile = exp(S_tile - m_new)
    l      = exp(m - m_new) * l + rowsum(P_tile)       # 修正旧的和，再加新的
    O_acc  = exp(m - m_new) * O_acc + P_tile @ V_tile  # 同一个系数修正旧的输出
    m      = m_new
O = O_acc / l                                          # 最后只除一次
```

代入 1 个 query、4 个历史 token：打分是 `[1, 2, 4, 3]`，分两块算。真实的 V 每个 token 是一个向量，这里只取其中一个数，是 `[10, 20, 30, 40]`：

![一行 4 个打分分两块算 softmax：每块更新 m、l、O_acc，结果和一次算完整行相同](/img/in-post/gpu-execution-kernels-and-graphs-online-softmax.svg)

**说明**：

- **第一块只看得到 1 和 2**，就先把 2 当最大值，得到指数和 1.37、输出累加 23.7。
- **第二块出现了 4**。第一块当时减的是 2，现在应该减 4，多减的 2 就是乘以 exp(2 − 4) = 0.135。`l` 和 `O_acc` 都乘它，再加上第二块自己的。
- **最后只除一次**：47.9 ÷ 1.55 = 30.9。一次看到整行，算出来也是 30.9。这是等价的算法，不是近似。

#### 1.4 省了什么，没省什么

![Standard Attention 与 FlashAttention 的对照](/img/in-post/gpu-execution-kernels-and-graphs-standard-vs-flash.svg)

| | 标准做法 | FlashAttention |
|---|---|---|
| 额外显存 | $$O(N^2)$$，存 S 和 P | $$O(N)$$，只存 `m`、`l` |
| HBM 读写 | $$O(Nd + N^2)$$ | $$O(N^2 d^2 / M)$$，`M` 是 SRAM 的大小 |
| 计算量 | $$O(N^2 d)$$ | 一样，没有减少 |

Table: 标准做法与 FlashAttention 的对比

HBM 读写里仍有 $$N^2$$，因为每一块 Q 都要把全部 K、V 读一遍；只是前面的系数小了很多，SRAM 越大越小。推导、后续版本和训练时的反向，见[《Attention Kernel》](/attention-kernels-flashattention-and-pagedattention.html)。

#### 1.5 Decode 只有一行 Q，换个方向切

Decode 时每个请求只有 1 个新 token，Q 只有一行，没法沿 Q 切开分给多个 SM。于是沿 K、V 切：几个 SM 各扫一段历史 KV，各自得到一份 `m`、`l`、`O_acc`，最后用上面同一条规则合并。这叫 split-KV，也叫 Flash-Decoding。

> [!NOTE] 分块计算加在线累加，还用在多卡之间
>
> 同一个技巧用在三个层级上，区别是切在哪两级之间：
>
> - **SRAM 和 HBM 之间**：Q 和 K、V 都切，就是 FlashAttention。
> - **SM 和 SM 之间**：只切 K、V，就是 Flash-Decoding / split-KV。
> - **GPU 和 GPU 之间**：沿序列切，叫 Ring Attention。

#### 1.6 vLLM 怎样选 attention 的实现

同一个注意力公式，vLLM 有很多种实现，叫 attention backend，放在 `vllm/v1/attention/backends/`。启动时按显卡、数据类型、模型结构，从一张优先级表里选第一个可用的：

| 显卡 | 普通 attention | MLA（DeepSeek 一类） |
|---|---|---|
| Hopper 和更早（如 H100） | FlashAttention → FlashInfer → Triton → FlexAttention | FlashAttention MLA 优先 |
| Blackwell | FlashInfer → FlashAttention → …… | FlashInfer MLA 优先 |

Table: CUDA 平台上 attention backend 的优先级

几种实现的分工：

- **FlashAttention、FlashInfer**：手写的高性能 kernel，prefill 和 decode 都覆盖，直接读分页的 KV。
- **Triton**：用 Python 写的，容易改，也能在 AMD 显卡上跑，常作为后备。
- **其他**：AMD 有 ROCm 系列；Mamba、线性注意力这些结构各有自己的后端，下一节就是一个例子。

哪个更快和显卡、请求长短都有关系，换环境时要重新测。`--attention-backend` 可以手动指定。

### 2. 线性注意力层：没有 N×N 矩阵，换成一条状态链

> **Qwen3-Next 的 48 层里有 36 层不是 softmax attention。这些层在 vLLM 里怎样执行？[^q3]**

#### 2.1 原理：历史压成一份固定大小的状态

普通 attention 要留着每个历史 token 的 K、V，新 token 来了就把它们全部读一遍。线性注意力去掉了 softmax，于是历史可以边走边累加进一个矩阵 S，新 token 只要读写这个矩阵。Qwen3-Next 用的是其中一种，叫 Gated DeltaNet（GDN）：每来一个 token，先让旧的内容衰减一点，再写入新的，最后读出结果。

#### 2.2 同一个递推的三种算法

同一个递推有三种算法，结果相同：

![线性注意力的递归、并行、分块三种形式](/img/in-post/long-context-cost-linear-attention-three-forms.svg)

- **递归**：一个 token 一个 token 地更新状态。每步的计算量固定，但只能串行。
- **并行**：展开成矩阵乘，所有位置一起算。能并行，但计算量又回到 $$N^2$$。
- **分块**：块内用矩阵乘并行，块间只传一份状态。

公式和三种形式的推导，见[《长上下文的成本与结构手段》](/long-context-cost-and-structural-remedies.html#4-同一个算式的三种算法递归并行分块)。

#### 2.3 vLLM 里：decode 走递归，prefill 走分块

| | Decode | Prefill |
|---|---|---|
| 用哪种形式 | 递归 | 分块，每块 64 个 token |
| 为什么 | 每个请求每步只有 1 个 token，本来就没有可以并行的 | 一个个算要串行 2050 步，也用不上矩阵乘 |
| 2050 个 token | — | 33 块，串行 33 步 |
| 读写什么 | 每个请求一份状态，原地更新 | 开头读一次状态，结尾写一次 |

Table: Gated DeltaNet 层在两个阶段的算法

一个批次里两种都有时，decode 的请求排在前面，切开分别算，再拼回来。代码在 `vllm/model_executor/layers/mamba/gdn/`，后端是 `vllm/v1/attention/backends/gdn_attn.py`。

#### 2.4 一份状态有多大

Qwen3-Next 的一层，状态是 32 个头 × 128 × 128，BF16 下 1 MiB，另有一份很小的卷积状态。36 层合计约 36 MiB。它和上下文长度无关：100 个 token 是这么大，10 万个 token 也是这么大。它在 vLLM 里怎样分配，见[《KV Cache》](/kv-cache-memory-core.html)。

#### 2.5 对投机解码的影响：猜错了不能退回

普通 attention 的 KV 按 token 存，猜错的位置下次覆盖就行。状态是累加出来的，加进去的 token 减不掉。所以开投机解码时，每个请求要留 K + 1 份状态，每验证一个位置存一份：

![线性注意力层的一份状态在 prefill、decode、投机解码三种场合怎样读写](/img/in-post/gpu-execution-kernels-and-graphs-linear-state.svg)

图中最下面，K = 3，这一步的输入是 4 个 token：s 是上一步已经确定的，d1 到 d3 是猜的。d1 被接受、d2 被拒绝，最后一份「只含正确 token」的状态是第 1 份，下一步就从它接着算。投机解码的完整过程见[第七章](#七投机解码一步产出多个-token)。

#### 2.6 对 CUDA Graph 的影响：整图只覆盖纯 decode

prefill 切成几块随长度变化，形状不固定，录不成整图。PIECEWISE 模式下，这一层的核心算子和普通 attention 一样，是切图的位置。

### 3. 手写的融合 kernel：几个算子合成一个

FlashAttention 让一个算子内部的中间结果不写回 HBM。**算子融合让相邻算子之间的中间结果也不写回**。

#### 3.1 例子：三步合成一步，少搬一半

以 FP8 模型里的三个连续操作为例：加残差 → RMSNorm → 量化成 FP8。Llama-3-70B 一个 token 的 hidden 是 8192 个数，BF16 占 16 KiB，FP8 占 8 KiB：

| | 三个独立的 kernel | 融合成一个 |
|---|---|---|
| 加残差 | 读 x 和 residual（32 KiB），写新的 residual（16 KiB） | 读 x 和 residual（32 KiB） |
| RMSNorm | 读 residual（16 KiB），写结果（16 KiB） | 在寄存器里算 |
| 量化 | 读结果（16 KiB），写 FP8（8 KiB） | 写新的 residual 和 FP8（24 KiB） |
| 每个 token 读写 HBM | 104 KiB | **56 KiB** |
| 提交 kernel | 3 次 | **1 次** |

Table: 加残差、RMSNorm、量化三步融合前后的对比

读写少了将近一半，提交也少了两次。Decode 里这种小算子多，所以受益明显；prefill 的时间主要花在大矩阵乘上，受益小。融合 kernel 怎么写，见[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)的「融合：90% 之后」一章。

#### 3.2 vLLM 里有哪些

主要在 `csrc/`：

| 融合算子 | 合并了什么 | 实现 | 省了什么 |
|---|---|---|---|
| 加残差 + RMSNorm | 两步一趟读写 | `fused_add_rms_norm`（`layernorm_kernels.cu`） | residual 少读一次 |
| RMSNorm + 静态 FP8 量化 | 归一化后直接写出 FP8 | `rms_norm_static_fp8_quant`、`fused_add_rms_norm_static_fp8_quant`（`layernorm_quant_kernels.cu`） | 归一化的结果不以 BF16 写回 |
| RMSNorm + 动态量化 | 归一化 + 求每行的 scale + 量化 | `rms_norm_dynamic_per_token_quant`（`quantization/fused_kernels/`） | 同上，还省掉单独求 scale 的一遍读 |
| RoPE | 直接在 Q、K 上旋转 | `rotary_embedding`（`pos_encoding_kernels.cu`） | 不生成中间张量 |
| 合并 QKV 投影 | 三个权重拼成一个矩阵 | `QKVParallelLinear`（`layers/linear.py`），一次 GEMM | 输入只读一遍 |
| 合并 Gate / Up 投影和激活 | 两个投影拼成一次 GEMM，再用一个 kernel 算 `SiLU(gate) * up` | `MergedColumnParallelLinear` + `SiluAndMul`（`activation_kernels.cu`） | GEMM 少一次，激活和相乘不分两趟 |
| MLA 的 KV 写入 | RoPE + 拼接 + 写入 + 可选的 FP8 转换 | `concat_and_cache_mla_rope_fused`（`cache_kernels_fused.cu`） | 只给 MLA 用；普通模型用 `reshape_and_cache_flash` |
| 采样里的重算子 | 重复惩罚；逐行 top-k | `apply_repetition_penalties_`（`sampler.cu`）、`top_k_per_row`（`attention/dsa/topk/`） | 只是采样流程中的两步，完整流程见[《从 token 到响应》](/tokens-to-response-output-parsing.html) |

Table: vLLM 里手写的融合算子

### 4. 编译期融合：开编译时由 pass 在图上换成融合 kernel

> **模型文件里直接调融合 kernel，是上一节的做法。默认配置下 vLLM 会先编译模型，这时融合由谁来做？[^q4]**

#### 4.1 开编译和不开编译，融合分别由谁做

默认的编译流程有三步（完整机制见[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）：

1. **Dynamo** 执行一遍 Python，把 forward 录成一张计算图，图里的节点是一个个算子；
2. vLLM 在切图算子处把它切成段；
3. **Inductor** 编译每一段，把相邻的逐元素算子合成一个 Triton kernel。

| | 不开编译（`--enforce-eager` 或 `-O0`） | 开编译（默认） |
|---|---|---|
| RMSNorm 这类层用哪个实现 | 手写的 CUDA kernel | 用 PyTorch 原语写的参考实现 |
| 加残差 + RMSNorm 最后变成 | `fused_add_rms_norm` 一个 kernel | 由 Inductor 和前后的算子一起合成一个 Triton kernel |
| 融合由谁做 | 写模型的人 | Inductor，再加 vLLM 自己的 pass |

Table: 开不开编译时，融合由谁来做

**开编译时故意不用手写 kernel**：对编译器来说，手写 kernel 是一个看不进去的黑盒，前后的算子没法和它合并；用原语写，编译器才看得到里面，换一种量化方式也照样能融。两套实现怎样登记和切换，由 `custom_ops` 控制，不开编译时默认 `all`，开编译时默认 `none`。

#### 4.2 vLLM 自己的 pass 补编译器融不了的组合

pass 是对计算图的一次改写：找到某种形状的子图，换成另一种。vLLM 在 Inductor 生成代码之前插入自己的一组，处理三类情况：

| 编译器为什么融不了 | 例子 | 对应的 pass 开关 |
|---|---|---|
| 一边是手写算子 | 有的 FP8 模型用手写的分组量化 kernel，前面的 RMSNorm 合不进去 | `fuse_norm_quant`、`fuse_act_quant` |
| 一边是通信 | all-reduce + RMSNorm | `fuse_allreduce_rms` |
| 一边是 vLLM 私有的数据结构 | RoPE + KV 写入，编译器不懂 KV 的分页布局 | `fuse_rope_kvcache` 等，只给 AMD 显卡；MLA 另有 `fuse_rope_kvcache_cat_mla`，N 卡也能用 |

Table: vLLM 的融合 pass 补哪些空缺

#### 4.3 一个 pass 的例子：all-reduce + RMSNorm

TP=8 时，每层有两处「all-reduce → 加残差 → RMSNorm」。分开做，all-reduce 要把求和结果写回 HBM，RMSNorm 再读出来。FlashInfer 有一个 kernel 能一趟做完，pass 负责把前者换成后者：

![AllReduceFusionPass 在 FX 图上的匹配与替换（示意）](/img/in-post/gpu-execution-kernels-and-graphs-allreduce-rms-replace.svg)

```python title="vllm/compilation/passes/fusion/allreduce_rms_fusion.py：AllReduceFusedAddRMSNormPattern.register（节选）"
def pattern(residual, input, weight):
    # !ref ar-pat +4
    allreduce_output = tensor_model_parallel_all_reduce(input)
    rms, residual = vllm.ir.ops.fused_add_rms_norm(
        allreduce_output, residual, weight, self.epsilon
    )
    return rms, residual

def replacement(residual, input, weight):
    # !ref ar-rep +8
    allreduce = auto_functionalized(
        flashinfer_trtllm_fused_allreduce_norm,
        allreduce_in=input,
        residual=residual,
        rms_gamma=weight,
        rms_eps=self.epsilon,
        pattern_code=flashinfer_comm.AllReduceFusionPattern.kARResidualRMSNorm,
        **self.allreduce_params.get_trtllm_fused_allreduce_kwargs(),
    )
    return allreduce[1], allreduce[2]
```

**说明**：

- [`pattern`](#ar-pat) 是要找的样子，就是一段普通的 Python：all-reduce 后面接加残差和 RMSNorm。PyTorch 把它录成小图，再到大图里找一样的地方。
- [`replacement`](#ar-rep) 是换上去的样子。三个输入、两个输出都不变，所以图的其他部分不受影响。
- `epsilon` 是写死在模式里的常量，只登记了 1e-5 和 1e-6 两种。模型的 eps 是别的值，就匹配不上。

#### 4.4 这个 pass 只在小批次上生效

FlashInfer 的这个 kernel 要用一块预先分好的工作区，8 张 H100 时是 0.5 MiB。一个 token 的 hidden 是 16 KiB，0.5 MiB ÷ 16 KiB = 32，所以一步不超过 32 个 token 时才用。这时一层省 2 个 kernel，80 层省 160 个。

#### 4.5 默认打开哪些

优化级别用 `-O0` 到 `-O3` 选，它决定编译、录图、融合的默认值：

| 项目 | O0 | O1 | O2（默认） | O3 |
|---|---|---|---|---|
| 编译 | 不编译 | Dynamo + Inductor | 同 O1 | 同 O2 |
| `cudagraph_mode` | `NONE` | `PIECEWISE` | `FULL_AND_PIECEWISE` | 同 O2 |
| 融合 pass | 全关 | 按模型决定量化相关的几个 | 再加 `fuse_allreduce_rms` 等 | 同 O2 |
| 启动时给 FlashInfer 的 kernel 调参 | 关 | 开 | 开 | 开 |

Table: 四个优化级别的默认值

**说明**：

- `fuse_allreduce_rms` 在这些条件下打开：TP > 1，装了 FlashInfer，显卡是 Hopper 或 Blackwell 数据中心卡。
- 例子里的 Llama-3-70B BF16，默认只多开这一个，其余融合交给 Inductor 就够了。
- 启动日志里的 `Enabled custom fusions:` 一行，列出最后开了哪些。

> [!NOTE] enforce-eager 和 O0 的差别
>
> `--enforce-eager` 和 `-O0` 都不编译、不录图。差别在上表最后一行：`--enforce-eager` 不改级别，仍是 O2，启动时还会给 FlashInfer 的 kernel 调参。

### 5. 切图的位置就是融合的边界

vLLM 先切图，再逐段编译。pass 每次只看得到一段，**跨过切口的两个算子永远融不到一起**：

![一层 Llama 的 FX 节点与默认 splitting_ops 切出的段（示意）](/img/in-post/gpu-execution-kernels-and-graphs-split-fusion-boundary.svg)

**说明**：

- **all-reduce + RMSNorm 不受影响**：两处都在同一段里。
- **RoPE + KV 写入融不了**：RoPE 在切口上方，KV 写入在切口下方。这组融合只有 AMD 显卡有，默认切法下 vLLM 也把它关掉；在 H100 上，不管怎样切图都没有。
- **attention + 量化融不了**：attention 是切图算子，它输出的量化在切口另一侧。硬要打开 `fuse_attn_quant`，vLLM 就不切图了，CUDA Graph 从 `FULL_AND_PIECEWISE` 变成 `FULL`，这要求 attention 后端支持 prefill 的整图。

既要分段录图，又要跨过切口融合，可以打开 `use_inductor_graph_partition`：先在整张图上做完融合，生成代码时再按切图算子分区录图。它默认是关的。

到这里，搬运的次数减下来了，每次搬的还是 BF16，一个数 2 字节。

## 六、低精度：让每个数更小

### 1. 量化什么，各省什么

量化是用更少的位数存一个数。能量化的有三样，省的东西不同：

| | 权重 | 激活 | KV Cache |
|---|---|---|---|
| 是什么 | 模型参数 | 每层的输入和中间结果 | 每个 token 的 K、V |
| 量化后省什么 | 每步读权重的时间；显存 | 矩阵乘的计算时间 | 每步读 KV 的时间；显存 |
| 谁受益 | Decode | Prefill | Decode，尤其是并发高、上下文长的时候 |

Table: 推理量化的三类对象

名字里的 W、A 指权重和激活的位数：W4A16 是权重 4 位、激活 16 位，W8A8 是两样都 8 位。

**矩阵乘用什么精度算，取决于权重和激活两边各是什么精度**。权重是 INT4、激活是 BF16 时，kernel 先把权重还原成 BF16 再乘，所以读得少了，算得一样多。两边都是 FP8，才能用上 FP8 的矩阵乘，H100 SXM 上算力是 BF16 的两倍（1979 对 989 TFLOPS）。

> [!NOTE] H100 的 FP8 算力为什么也写成 3958 TFLOPS
>
> 3958 是稀疏口径：假设矩阵里有一半是 0，硬件跳过它们。大模型的权重是稠密的，用不上。和 BF16 的 989 比，要用稠密口径的 1979。

### 2. 权重怎么量化

位数变少，一定有误差。几种方法的区别在于怎样把误差压到影响最小的地方：

| 方法 | 格式 | 怎么减小误差 | 什么时候量化 |
|---|---|---|---|
| GPTQ | W4A16 | 逐个量化，每量化一个，就调整剩下的权重来补偿误差 | 离线，要一些校准数据 |
| AWQ | W4A16 | 找出影响大的通道，先放大再量化 | 离线，要校准数据 |
| SmoothQuant | W8A8 | 激活里有些特别大的数，把它们的一部分倍数挪到权重上 | 离线，要校准数据 |
| FP8 | W8A8 | 8 位浮点，动态范围大，大多数情况直接转就行 | 加载时或离线 |

Table: 常见的权重量化方法

算法细节见[《训练后量化》](/post-training-quantization-gptq-awq-and-rotation.html)。vLLM 只负责加载和执行，代码在 `vllm/model_executor/layers/quantization/`。

### 3. FP8：显卡直接支持的 8 位浮点

#### 3.1 8 个位怎样分

FP8 有两种排法，推理用第一种：

| 格式 | 位的分配 | 最大值 | 用途 |
|---|---|---|---|
| **E4M3** | 1 位符号 + 4 位指数 + 3 位尾数 | 448 | 权重、激活、KV |
| E5M2 | 1 位符号 + 5 位指数 + 2 位尾数 | 57344 | 训练时的梯度 |

Table: FP8 的两种排法

E4M3 多一位尾数，精度更好；范围小一些，用一个缩放系数（scale）把数值调进范围里就行。即使这样，它也只有约 1 位十进制有效数字，相邻两个能表示的数差 6%～12%。例如 1.0 后面就是 1.125，1.05 会被存成 1.0。各种浮点格式的细节见[《浮点格式、数值稳定性与混合精度》](/floating-point-formats-and-mixed-precision.html)。

> [!NOTE] Blackwell 的 4 位浮点 NVFP4
>
> Blackwell 还能直接计算 4 位浮点 NVFP4。权重和激活都是 4 位时，矩阵乘比 FP8 更快，但误差也更大。

#### 3.2 一次 FP8 矩阵乘在 vLLM 里怎样走

1. 加载时，权重除以 scale，存成 FP8；
2. 每次 forward，激活也除以自己的 scale，转成 FP8。scale 可以提前定好（静态），也可以当场按每个 token 的最大值算（动态）；
3. 用 FP8 矩阵乘，结果乘回两个 scale，得到 BF16。

第 2 步要多读写一遍激活，所以上一章把「RMSNorm + 量化」融成了一个 kernel。

### 4. 代入例子：每一步快多少

用第一章的公式算。每张卡的权重 BF16 是 17.6 GB，FP8 是 8.8 GB，INT4 是 4.4 GB，读一遍分别是 5.3、2.6、1.3 ms。

以「FP8 权重和激活 + BF16 KV」、64 个请求为例：

- 读显存：（8.8 GB + 64 × 0.096 GB）÷ 3.35 TB/s = 4.5 ms；
- 计算：FP8 的算力是 BF16 的两倍，每个 token 约 17.5 µs，64 个是 1.1 ms，藏在读显存里；
- 通信：卡之间传的仍是 BF16，64 个还是 0.6 ms；
- 一步：4.5 + 0.6 + 3 = 8.1 ms，BF16 时是 10.7 ms。

几种组合都这样算：

| 组合 | 每卡权重 | Prefill 2050 token | 1 个请求一步 | 64 个请求一步 |
|---|---:|---:|---:|---:|
| BF16 权重 + BF16 KV | 17.6 GB | 95 ms | 8.3 ms | 10.7 ms |
| FP8 权重和激活 + BF16 KV | 8.8 GB | 59 ms | 5.7 ms | 8.1 ms |
| FP8 权重和激活 + FP8 KV | 8.8 GB | 59 ms | 5.7 ms | 7.2 ms |
| INT4 权重（W4A16）+ BF16 KV | 4.4 GB | 95 ms | 4.4 ms | 6.8 ms |

Table: 几种量化组合的一步时间（估算，Llama-3-70B、8×H100、TP=8）

**说明**：

- **INT4 对 Decode 最好，对 Prefill 没有帮助**：它只减少读，不减少算。
- **FP8 两边都有好处**：Prefill 的计算减半，Decode 读权重的时间也减半。Prefill 从 95 ms 变成 59 ms，没有快一倍，因为通信没有减少。
- **请求越多，KV 量化越有用**：64 个请求时，读 BF16 的 KV 要 1.8 ms，换成 FP8 省一半。
- **一步没有快一倍**，因为通信和 3 ms 的固定开销不变。
- **省下的显存也能换吞吐**：FP8 权重每张卡省 8.8 GB，可以多放 KV，同时跑更多请求。

表里只算了时间。精度掉多少和模型、任务、校准数据都有关，**上线前要用自己的任务测一遍**，不能只看公开榜单。

到这里，一步已经压得差不多了：GPU 不用等 CPU，读写少了，每个数也小了。剩下一件事没变：300 个 token，还是要跑约 300 步。

## 七、投机解码：一步产出多个 token

前面几章让一步更短。这一章让一步多产出几个 token，从而少走几步。

### 1. 为什么可行：多算几个位置几乎不花时间

普通 decode 一步只产出 1 个 token，下一个要等这一个出来才能算：

![传统 Decode 的逐 token 串行](/img/in-post/gpu-execution-kernels-and-graphs-sequential-decode.svg)

第一章算过，1 个请求走一步，读显存 5.3 ms，计算只要 0.04 ms，算力几乎全闲着。一步里算 4 个位置，计算是 0.14 ms，还是藏在 5.3 ms 里面。

问题是后面几个 token 还不知道。投机解码的办法是**先用便宜的方法猜出来，再让大模型一次检查**。

### 2. 原理：draft 猜 K 个，target 一次验证

#### 2.1 一轮怎样走

猜的一方叫 draft，大模型叫 target。一轮这样走：

```mermaid
%% 图：Speculative Decoding 的一轮：Draft 串行猜 K 步，Target 一次前向核对，拒绝采样按位置接受或重采
sequenceDiagram
    participant D as Draft Model<br/>(小而快)
    participant T as Target Model<br/>(大而准)
    participant V as Rejection Sampling

    D->>D: 串行走 K=5 步（便宜）
    D->>T: 候选序列 [$$d_1\ d_2\ d_3\ d_4\ d_5$$]
    Note over T: 一次 Forward 同时算出<br/>所有位置的真实分布 [$$q_1 \dots q_6$$]<br/>耗时 ≈ 1 次正常 Decode 步
    T->>V: $$q_1 \dots q_6$$
    V->>V: 位置1: $$q(d_1)/p(d_1)$$ ≥ u → 接受 ✓
    V->>V: 位置2: 接受 ✓
    V->>V: 位置3: 拒绝 ✗ → 从残差分布重采样得 $$t_3'$$
    Note over V: 位置 4、5 的候选一并丢弃
    V-->>T: 本轮产出 3 个 token: $$d_1, d_2, t_3'$$
```

**说明**：

- **图中的 u 是每个位置抽的一个 0 到 1 之间的随机数**，概率比值不小于它就接受。规则怎么来的，见 2.3 节。
- **一次 target forward 产出了 3 个 token**：接受的 2 个，加上被拒位置重采的 1 个。
- **从第一个被拒的位置起，后面全部作废**，因为它们是接着一个错的 token 往下猜的。
- **全部接受时能得到 K + 1 个**：最后一个位置算出的分布，正好用来再采一个，叫 bonus token。

#### 2.2 能并行的是验证，不是生成

token 之间的依赖并没有消失：$$d_2$$ 还是要等 $$d_1$$。能并行的是验证。候选已经全写出来了，每个位置前面是什么都已知，target 就能一次算完。

> [!NOTE] Java 经验参照：先猜后验，但不是「结果一样就接受」
>
> 「先用便宜的办法猜几步，再用权威的办法核对，猜错就回滚」，这在工程里很常见：CPU 的分支预测、乐观锁的 compare-and-set。有两处差别：
>
> - **接受的判据**。乐观锁是等值判断，版本号一样就提交。投机解码按概率接受：draft 和 target 对同一个 token 给的概率不同，按两者的比值决定。
> - **回滚的粒度**。乐观锁冲突时整笔事务作废。这里只丢掉第一个被拒位置之后的部分，前面接受的连 KV 都留着。

#### 2.3 拒绝采样：保证输出的分布不变

target 不能直接收下 draft 猜的 token，否则输出就成了 draft 的风格。每个 token 要按概率接受或拒绝，这个办法叫拒绝采样。设 draft 给出的概率是 $$p(x)$$，target 的是 $$q(x)$$。对 draft 猜的 $$x^*$$：

$$P(\text{接受 } x^*) = \min\left(1, \frac{q(x^*)}{p(x^*)}\right)$$

一旦拒绝，就从「target 认为可能、draft 低估了」的那部分里重采：

$$q'(x) = \frac{\max\left(0, q(x) - p(x)\right)}{\sum_{z} \max\left(0, q(z) - p(z)\right)}$$

代入一个只有 3 个 token 的词表。先算接受的部分，再算拒绝后重采的部分，最后加起来：

| | A | B | C |
|---|---:|---:|---:|
| draft 的概率 p | 0.6 | 0.3 | 0.1 |
| target 的概率 q | 0.4 | 0.5 | 0.1 |
| 猜到它时，接受的概率 | 0.4 ÷ 0.6 = 0.67 | 1 | 1 |
| ① 猜到它并接受 | 0.6 × 0.67 = 0.4 | 0.3 × 1 = 0.3 | 0.1 × 1 = 0.1 |
| 猜到它但被拒绝，合计 0.2 | 0.6 − 0.4 = 0.2 | 0 | 0 |
| max(0, q − p) | 0 | 0.2 | 0 |
| 重采时的概率 q′，上一行除以总和 0.2 | 0 | 1 | 0 |
| ② 拒绝后重采得到，0.2 × q′ | 0 | 0.2 | 0 |
| **最后输出它的概率，① + ②** | **0.4** | **0.5** | **0.1** |

Table: 拒绝采样之后，输出的概率正好等于 target 的概率

draft 猜 A 猜多了，多出来的 0.2 在拒绝时退掉，重采时全给了被低估的 B。最后一行和 target 完全一样，所以**投机解码只改变快慢，不改变输出的分布**。temperature 为 0 时，逐个 token 都相同。严格的证明见[《投机解码：草稿、验证与收益条件》](/speculative-decoding-draft-verify-and-payoff.html#三投机解码的算法与分布等式)。

### 3. 候选从哪来：各种 Speculator

#### 3.1 常用的几种方法

负责猜的组件，在 vLLM 里叫 **Speculator**。验证、接受、更新 KV 对谁都是同一套，区别只在怎么猜：

![Speculative Decoding 的通用流程](/img/in-post/gpu-execution-kernels-and-graphs-spec-decode-flow.svg)

| 方法 | 怎么猜 | 要不要另外训练 | draft 怎么跑 | 官方给出的增益：请求少 / 请求多 |
|---|---|---|---|---|
| **EAGLE-3** | 小的 draft 头，输入是 target 内部的 feature | 要，针对每个 target 单独训练 | 串行 K 次 | 高 / 中到高 |
| **MTP** | 模型自带的多 token 预测层 | 不用，但模型出厂时要带 | 串行 K 次 | 高 / 中到高 |
| **DSpark** | 一次算出 K 个位置，再从左到右补上相邻依赖 | 要；DeepSeek-V4.1 自带 | 1 次 | — |
| Draft model | 另一个完整的小模型 | 不用，找一个同词表的小模型 | 串行 K 次 | 高 / 中 |
| n-gram | 在上文里找重复出现过的片段，接着抄 | 不用 | 不跑模型 | 低到中 / 中 |
| suffix | 同上，用后缀树找，也能查以前的输出 | 不用 | 不跑模型 | 低到中 / 中 |

Table: vLLM 里的几种 Speculator

前三种是现在的主流，都用到了 target 自己算出来的东西，和 target 结合得越来越紧：

![从独立的 draft model 到 EAGLE-3，再到模型自带的 MTP 和 DSpark](/img/in-post/gpu-execution-kernels-and-graphs-speculation-spectrum.svg)

#### 3.2 EAGLE-3：复用 target 的 feature

target 算到最后几层时，已经知道了很多关于「接下来要说什么」的信息。EAGLE 把这些中间结果（hidden state）交给一个很小的 draft 头，它只有一层左右，就能猜得比一个独立的小模型准：

![EAGLE：复用 target 的 hidden feature](/img/in-post/gpu-execution-kernels-and-graphs-eagle.svg)

#### 3.3 MTP：模型出厂就带

DeepSeek、Qwen 等模型在预训练时，多训练了几层，专门预测再往后的 token。推理时直接拿来当 draft，不用另外训练：

![MTP：训练阶段就具备的多 token 预测](/img/in-post/gpu-execution-kernels-and-graphs-mtp.svg)

#### 3.4 DSpark：一次算出 K 个位置

上面两种猜 K 个要跑 K 次，K 越大，起草越慢。DSpark 一次算出 K 个位置，再用一个很小的 Markov head 从左到右调整，让后一个 token 和前一个接得上：

![EAGLE-3、MTP 串行起草，DSpark 一次 forward 起草 K 个位置](/img/in-post/gpu-execution-kernels-and-graphs-draft-serial-parallel.svg)

各种方法的训练、接受率和候选树，见[《投机解码：草稿、接受率与树》](/speculative-decoding-drafters-acceptance-and-trees.html)。

#### 3.5 draft 自己的 KV 有多大

跑模型的 Speculator 也有 KV Cache，和 target 的分开存：

- EAGLE 头只有一层，每个 token 4 KiB。2350 个 token 约 9 MiB，和 target 的 734 MiB 比可以忽略。
- 独立的 1B 小模型，每个 token 约 32 KiB，是 target 的十分之一，要算进显存预算。

### 4. vLLM 里的一步：四个组件怎样配合

![投机解码在 vLLM 里涉及的四个组件](/img/in-post/decoding-extensions-spec-decode-roles.svg)

在代码里，每种方法是一个 Speculator 类（`vllm/v1/worker/gpu/spec_decode/`），都实现 `propose()`。EAGLE、MTP 和独立小模型共用「串行跑 K 次」的父类 `AutoRegressiveSpeculator`，n-gram 和 suffix 直接在 GPU 上查找。

一步的顺序是：**先验证上一步猜的，再为下一步猜**。

1. Scheduler 给请求排 1 + K 个 token；
2. target 跑一次 forward；
3. `RejectionSampler` 决定接受几个；
4. `Speculator.propose()` 用刚得到的 token 和 hidden state，猜下一步的 K 个，存进请求的 slot；
5. 结果回到 Scheduler，按被拒的个数回退。

draft 一直留在显存里，不回 CPU。所以它和[第三章](#三异步调度gpu-算这一步时cpu-排好下一步)的异步调度能一起用：Scheduler 用 K 个 `-1` 占位，照样提前排好下一步。

### 5. Scheduler 与 KV：draft 进预算、预留 lookahead 槽位、按拒绝数回退

#### 5.1 draft 也占 token 预算

普通 decode 一步 1 个 token，带 draft 是 1 + K 个，都从 `max_num_batched_tokens` 里扣。预算不够，就截断 draft，只验证前面几个。还在 prefill 的请求不带 draft。

#### 5.2 多留几格 KV

draft 模型自己也要写 KV，它在本步 forward 之后马上就跑，来不及等下一次调度。所以 Scheduler 分 block 时多留 `num_lookahead_tokens` 格：EAGLE、MTP、DSpark、独立小模型是 K，n-gram 和 suffix 不跑模型，是 0。例子里 K = 3、每个 token 的 KV 在每张卡上是 40 KiB，每张卡多留 3 × 40 KiB = 120 KiB。

#### 5.3 猜错了，把计数减回去

```python title="vllm/v1/core/sched/scheduler.py：update_from_output()（简化）"
num_accepted = max(len(generated_token_ids) - num_sampled, 0)
num_rejected = len(scheduled_spec_token_ids) - num_accepted
request.num_computed_tokens -= num_rejected
if request.num_output_placeholders > 0:          # 异步调度时才有占位
    request.num_output_placeholders -= num_rejected
```

常说的「KV 回滚」就是 `num_computed_tokens` 这行减法。开着异步调度时，下一步已经按「K 个都接受」排好，占了 K 个位置，所以占位的个数也要减掉被拒的。被拒的 token 写下的 KV 留在原地，不清理。`num_computed_tokens` 退回去之后，下一步就从那个位置重新写，直接盖掉：

![连续两步的 KV 槽位（K=3）](/img/in-post/decoding-extensions-spec-kv-slots.svg)

**说明**：

1. 每步的输入是 1 + K 个，不是 K 个：上一步最后选出的那个 token，它的 KV 还没写，这一步要补上。
2. 没盖掉的旧 KV 不会被别的请求读到。Prefix Cache 只缓存已经确认的部分，也以 `num_computed_tokens` 为界。

{% include anim.html name="gpu-execution-kernels-and-graphs-spec-rollback-steps" title="draft 进预算、预留 lookahead、游标回退再覆盖的逐步演示（一个请求，K = 3，N 取 20）" %}

#### 5.4 怎样尽量用上整图

[第四章](#四cuda-graph上千个-kernel-一次提交)说过，纯 decode 批次能用整图，条件是每个请求的 token 数相同。开了投机解码，就是每个请求恰好 1 + K 个。刚做完 prefill 的请求还没有 draft，vLLM 给它补上 K 个 `-1`，凑齐个数，这几个位置一定被拒绝。补的代价是多算几个位置，换来的是整个批次都能用整图。

### 6. RejectionSampler：一次 forward 之后怎样验证

#### 6.1 要取哪些位置的 logits

普通情况，每个请求只取最后一个位置。带 draft 的请求要取 1 + K 个。例如一批里 R0 带 3 个 draft，R1 在 prefill 100 个 token：

| | R0 | R1 |
|---|---|---|
| 输入 | 上一个 token、d1、d2、d3 | prompt 的 100 个 token |
| 在批次里的位置 | 0、1、2、3 | 4 到 103 |
| 取哪些位置的 logits | 0、1、2 用来验证 d1、d2、d3<br/>3 用来采 bonus | 103，采第一个输出 token |

Table: 带 draft 的请求取 1 + K 个位置的 logits

所以 logits 不再是每个请求一行，总行数 = 请求数 + draft 总数。

#### 6.2 验证的几步

1. 先按每个请求自己的采样参数处理 logits：惩罚、temperature、top-k、top-p。同一个请求的几行用同一份参数。拒绝采样以处理后的分布为准，所以结果和不开投机时一样。
2. 逐个位置算接受还是拒绝。
3. 找到第一个被拒的位置，在那里重采；全接受就采 bonus。
4. 把结果写回 slot，后面的作废。

这几步都是 GPU 上的 kernel，按请求并行。采样参数怎样处理，见[《采样与结构化输出》](/output-shapes-sampling-and-structured-output.html)。

#### 6.3 draft 的概率按多少算

接受的概率是 $$\min(1, q/p)$$，$$q$$ 从 target 的 logits 来，$$p$$ 由 `draft_sample_method` 决定：

- **`greedy`（默认）**：draft 每次选概率最大的那个。这时可以看成 draft 对它有 100% 的把握，即 $$p = 1$$，接受的概率就是 $$q$$。target 给 0.6，就有 60% 的机会接受。
- **`probabilistic`**：draft 按自己的分布随机采样，验证时用完整的比值 $$q/p$$。要多存一份 draft 的概率。

两种都不改变输出的分布。

把 R0 的 3 个 draft 按默认方式验证一遍。每个位置抽一个 0 到 1 之间的随机数 u，u 小于接受的概率就接受（表里的 q 和 u 是假设的）：

| 位置 | 核对哪个 | target 给它的概率 q | 随机数 u | 结果 |
|---:|---|---:|---:|---|
| 0 | d1 | 0.9 | 0.3 | 0.3 < 0.9，接受 |
| 1 | d2 | 0.2 | 0.6 | 0.6 > 0.2，拒绝，在这里重采出 r2 |
| 2 | d3 | — | — | 前面已经拒绝，作废 |
| 3 | bonus | — | — | 没有全部接受，不采 |

Table: R0 的 3 个 draft 怎样验证

这一步 R0 得到 2 个 token：d1 和 r2。因为 $$p$$ 全部压在 d2 上，重采时就是从 target 的分布里去掉 d2，再按比例选一个。

> [!NOTE] 其他验证方法，有的会改变输出的分布
>
> `rejection_sample_method` 默认是 `standard`，就是上面这种逐个位置验证。还可以选：
>
> - **`block`**：把 K 个 draft 当成一整块一起判断，平均能多接受一些，输出的分布仍然不变。
> - **`fly`**：target 在某个位置拿不准时，先放过不一致的 token，看后面几个是否都对得上。这样接受得更多，但**输出的分布会变**。
> - **`synthetic`**：按指定的接受率放行，只用来做性能测试。

### 7. 收益与代价：什么时候划算

#### 7.1 加速比怎么算

$$\text{加速比} = \frac{\text{每步平均得到的 token 数}}{\text{开投机后一步的时间} \div \text{不开时一步的时间}}$$

- **分子由接受率决定**。文本越容易猜，接受越多。
- **分母由请求数决定**。每个请求从算 1 个位置变成 1 + K 个，请求一多，算力就不再闲着。

#### 7.2 请求越多越不划算

代入例子，K = 3，每步平均得到 2.5 个 token，起草每步 2 ms：

![同时跑的请求越多，投机解码越不划算](/img/in-post/gpu-execution-kernels-and-graphs-spec-payoff.svg)

**说明**：

- **32 个请求以内约快一倍**：一步多出起草的 2 ms，再加不到 1 ms 的通信，得到的 token 是 2.5 倍。
- **64 个请求，还划算，但只快到 1.6 倍**：一步要算 64 × 4 = 256 个 token，计算 256 × 35 µs = 9.0 ms，超过了读显存的 7.1 ms，验证不再免费。加上通信 2.6 ms、固定开销 3 ms、起草 2 ms，一步约 16.5 ms；不开时是 10.7 ms，加速比 = 2.5 ÷（16.5 ÷ 10.7）= 1.6。
- **256 个请求，反而更慢**：一步要算 1024 个 token，计算 35.8 ms、通信 10.2 ms，一步从 18.2 ms 变成 51.1 ms，是原来的 2.8 倍，只换来 2.5 倍的 token。

分界点在计算时间等于读显存的地方。K = 3 时约 47 个请求就到了：一步 47 × 4 = 188 个 token，计算 188 × 35 µs = 6.6 ms，读显存（17.6 + 47 × 0.096）÷ 3.35 也是 6.6 ms。所以投机解码适合请求不多、在意单个请求延迟的服务。

#### 7.3 接受率的影响

还是例子里的 1 个请求、300 个 token。步数 = 300 ÷ 每步平均得到的 token 数，总时间 = 步数 × 一步的时间：

| 方法 | 每步平均得到 | 步数 | 一步 | 总时间 | 相对 |
|---|---:|---:|---:|---:|---:|
| 不开 | 1 | 300 | 8.3 ms | 2490 ms | 1.0× |
| EAGLE-3，K = 3，好猜的文本 | 2.5 | 120 | 10.3 ms | 1240 ms | 2.0× |
| EAGLE-3，K = 3，难猜的文本 | 1.6 | 188 | 10.3 ms | 1940 ms | 1.3× |
| n-gram，K = 3，大段抄原文 | 3.5 | 86 | 8.3 ms | 710 ms | 3.5× |
| n-gram，K = 3，几乎不重复 | 1.2 | 250 | 8.3 ms | 2080 ms | 1.2× |

Table: 不同接受率下的 decode 总时间（估算，1 个请求）

vLLM 会定期打印一行投机解码的指标，其中 `Per-position acceptance rate` 是从第 1 个一直接受到这个位置的比例。例如 0.81、0.61、0.41，说明猜 100 次，第 3 个位置只用上 41 次，再加第 4 个多半不值得。

#### 7.4 什么时候不该开

- 并发高、只看总吞吐；
- 输出很短，时间主要在 prefill，投机解码帮不上；
- 文本难猜，或者 temperature 很高。

### 8. 按负载调整：Dynamic K 与 Adaptive Verification

负载是变的：白天请求多，晚上请求少。固定的 K 总有一头不合适。vLLM 有两种办法：

#### 8.1 Dynamic K：按请求数换 K

`num_speculative_tokens_per_batch_size` 是一张表，每一项是「请求数从几到几，用多大的 K」：

```json
[[1, 64, 3], [65, 128, 1], [129, 512, 0]]
```

64 个请求以内猜 3 个，再多只猜 1 个，超过 128 个就不猜。同一步里所有请求用同一个 K。

#### 8.2 Adaptive Verification：把验证的机会给最可能猜对的

draft 照样猜 K 个，但不全拿去验证。target 每多验证一个位置，都要花计算，那就先验证最可能被接受的。

一个位置要被接受，前面的必须全部被接受，所以看的是连乘出来的**存活概率**。例如 R1 第 3 个位置是 0.9 × 0.9 × 0.8 = 0.65。两个请求各猜 3 个，这一步只验证 4 个：

| | 第 1 个 | 第 2 个 | 第 3 个 |
|---|---|---|---|
| R1 前面都接受时，这个位置的接受率 | 0.9 | 0.9 | 0.8 |
| R1 的存活概率 | **0.9** | **0.81** | **0.65** |
| R2 前面都接受时，这个位置的接受率 | 0.6 | 0.5 | 0.4 |
| R2 的存活概率 | **0.6** | 0.3 | 0.12 |

Table: 按存活概率挑 4 个位置去验证，加粗的是选中的

R1 三个全选，R2 只选第一个，平均多得到 0.9 + 0.81 + 0.65 + 0.6 = 2.96 个 token。平均分，每个请求验证 2 个，是 0.9 + 0.81 + 0.6 + 0.3 = 2.61 个。

- **接受率从哪来**：DSpark 自带一个输出置信度的头；其他方法用 draft 模型给这个 token 的概率来估计，再按最近实际接受了几个随时校准。
- **一步验证几个**：vLLM 启动时实测不同大小的批次各要多久，运行时挑「每毫秒得到的 token 最多」的那个数。
- **怎么开**：`enable_adaptive_verification`，默认关。它要求能用整图，不支持 LoRA 和 PP。

### 9. 多卡与 PD 分离下的约束

- **TP**：draft 的 TP 只能是 1，或者和 target 相同（`draft_tensor_parallel_size`）。
- **PP**：draft 整个放在最后一级，因为 logits 只在那里产生。
- **DP**：MoE 模型开了 DP，Dynamic K 会被关掉。各个 DP 副本要一起做专家之间的通信，K 不同，形状就对不上。
- **PD 分离**：D 实例等远端 KV 传过来的那一步不跑 forward，也就不留 lookahead 的格子，否则两边的 block 数对不上。
- **Prefix Cache**：EAGLE 和 MTP 的 draft KV 除了当前 token，还依赖后面一个 token，所以算 block 的 hash 时会多包含 1 个 token。命中的长度基本不受影响。

多卡怎样切模型见[《Multi-GPU》](/multi-gpu-scaling-strategies.html)，PD 分离见[《PD 分离》](/prefill-decode-disaggregation.html)。

## 八、本文小结

- **一步的时间 ≈ max(读显存, 计算) + 卡间通信 + 固定开销**。Llama-3-70B、8×H100、TP=8，1 个请求一步约 8.3 ms，其中读权重 5.3 ms，计算只有 0.04 ms；64 个请求约 10.7 ms。Decode 占一个请求 97% 的时间，所以多数优化针对它。
- **forward 之前要翻译**。每个请求在 Worker 里固定占一个 slot。每步更新 slot、选图、拼 `input_ids` 和 `positions`、算 block table 和 `slot_mapping`，取数大多由 GPU 上的小 kernel 做。
- **异步调度让一步的时间从「CPU + GPU」变成「两者较长的」**。Scheduler 用占位符提前排好下一步，token 留在显存里直接给下一步用；代价是请求结束会晚一步才知道。
- **CUDA Graph 把上千次提交变成一次**。形状和地址固定，所以按档位录图、补齐到最近的一档。decode 图按请求数分档，prefill 图按 token 数分档。默认纯 decode 用整图，其他批次分段，超出档位的逐个提交。
- **减少 HBM 读写，靠的是中间结果不写回**。FlashAttention 分块算，N × N 的矩阵只在 SRAM 里出现；算子融合把相邻的小算子合成一个 kernel。
- **线性注意力层每个请求只有一份固定大小的状态**。decode 逐个 token 更新，prefill 每 64 个 token 一块。
- **默认开编译时，融合由 Inductor 做**，vLLM 的 pass 只补它融不了的：手写算子、通信，以及 AMD 显卡上的 KV 写入。切图的位置就是融合的边界。
- **量化让每个数更小**。FP8 权重和激活让 prefill 的计算和 decode 读权重的时间都减半；INT4 权重只减少读，对 prefill 没有帮助。
- **投机解码用闲着的算力换更少的步数**，拒绝采样保证输出的分布不变。猜错时只把 `num_computed_tokens` 减回去。例子里 32 个请求以内约快一倍，256 个请求反而更慢。Dynamic K 和 Adaptive Verification 按负载调整猜多少、验证多少。

## 九、自测

1. Llama-3-70B、TP=8、BF16，1 个请求的一步 decode，每张卡要读多少权重？H100 上最少多久？一步约 8.3 ms，其余时间在做什么？

   <details markdown="1"><summary>答案</summary>

   每卡 17.6 GB，÷ 3.35 TB/s ≈ 5.3 ms。其余约 3 ms 是启动每层两次 all-reduce（共 160 次）和零碎的小 kernel。计算只有约 0.04 ms，和读显存同时进行，看不出来。

   </details>

2. 请求 R1 在 slot 2，它的 KV 在 block 3 和 block 1，每个 block 放 4 个 token。位置 6 的 KV 写到哪一格？R1 前面的请求结束了，slot 会变吗？

   <details markdown="1"><summary>答案</summary>

   位置 6 在第 2 个 block（6 ÷ 4 = 1 余 2），也就是 block 1，偏移 2：1 × 4 + 2 = 6，写到第 6 格。slot 不会变，请求活着的时候一直是 2。每步变的是它在批次里的顺序，用 `idx_mapping` 记录。

   </details>

3. 第 N 步的 token 还没回到 CPU，Scheduler 怎样排第 N + 1 步？GPU 计算时又从哪里拿到这个 token？

   <details markdown="1"><summary>答案</summary>

   Scheduler 只要知道每个请求再算 1 个，不用知道是哪个 token，所以用 `num_output_placeholders` 占位，照样分预算和 block。真的 token 在显存里：采样后写进请求的 slot（`last_sampled_tokens`），下一步的 kernel 按 slot 取出来，拼进 `input_ids`。

   </details>

4. CUDA Graph 为什么要按档位录？H100 上，5 个请求的纯 decode、13 个 token 的混合批次、600 个 token 的 prefill，各怎样执行？

   <details markdown="1"><summary>答案</summary>

   图里 kernel 的形状和地址是写死的，不同大小要不同的图，不可能每种都录，所以录一组档位，运行时补齐。5 个请求 → 8 个请求的整图；13 个 token → 16 档的分段图，attention 逐次提交；600 超过最大档 512，全部逐个提交。

   </details>

5. FlashAttention 省了什么，没省什么？Decode 时为什么要换一个方向切？

   <details markdown="1"><summary>答案</summary>

   省了 N × N 的 S、P 两个矩阵的显存和来回读写，它们只在 SRAM 里一小块一小块地出现。计算量没有减少。Decode 时每个请求的 Q 只有一行，没法沿 Q 分给多个 SM，所以改成沿 K、V 切，各算一段再合并（split-KV）。

   </details>

6. Qwen3-Next 的线性注意力层 prefill 2050 个 token，要串行多少步？开投机解码、K = 3 时，为什么每个请求要留 4 份状态？

   <details markdown="1"><summary>答案</summary>

   每块 64 个 token，⌈2050 ÷ 64⌉ = 33 块，块间传一份状态，串行 33 步。状态是累加出来的，猜错的 token 加进去就减不掉，所以每验证一个位置（1 + 3 = 4 个）存一份，下一步从最后一个被接受的位置接着算。

   </details>

7. 默认配置下用 8 张 H100 跑 Llama-3-70B BF16，vLLM 自己的融合 pass 打开了哪个？一步 200 个 token 时它生效吗？RoPE 和 KV 写入为什么融不了？

   <details markdown="1"><summary>答案</summary>

   打开的是 all-reduce + RMSNorm（`fuse_allreduce_rms`，要装 FlashInfer）。200 个 token 不生效：工作区 0.5 MiB ÷ 每 token 16 KiB = 32，只在不超过 32 个 token 时用。RoPE + KV 写入的融合只给 AMD 显卡，H100 上本来就没有。在 AMD 显卡上，默认切法也用不上它：RoPE 在切口之前，KV 写入本身是切图算子，pass 逐段运行，看不到切口另一边。

   </details>

8. 一个服务的瓶颈是 prefill 太慢，把权重从 BF16 换成 INT4（W4A16）有用吗？换成 FP8 呢？

   <details markdown="1"><summary>答案</summary>

   INT4 基本没用：prefill 的时间花在计算上，W4A16 做乘法前先把权重还原成 BF16，计算量不变。FP8 有用：权重和激活都是 FP8，能用 FP8 矩阵乘，算力是 BF16 的两倍，例子里 95 ms 变成 59 ms，通信那部分不变。

   </details>

9. K = 4、方法是 EAGLE-3，Scheduler 对一个 decode 请求有哪三处不同？4 个 draft 接受了 1 个，KV 怎么处理？

   <details markdown="1"><summary>答案</summary>

   预算按 1 + 4 = 5 个 token 扣；分 block 时多留 4 格 lookahead 给 draft 模型；一步结束后按拒绝数回退。接受 1 个、拒绝 3 个，`num_computed_tokens` 减 3，那 3 格的旧 KV 留着，下一步直接盖掉。

   </details>

10. K = 3、每步平均得到 2.5 个 token。8 个请求时约快一倍，256 个请求时反而变慢，为什么？有什么办法？

   <details markdown="1"><summary>答案</summary>

   8 个请求一步 32 个 token，计算 1.1 ms，藏在 5.5 ms 的读显存里，验证几乎免费，一步从 8.6 ms 变成 10.8 ms。256 个请求一步 1024 个 token，计算约 36 ms，通信约 10 ms，一步从 18.2 ms 变成 51.1 ms，是原来的 2.8 倍，超过 2.5 倍的收获。可以用 Dynamic K 在请求多时减小 K 或关掉，也可以用 Adaptive Verification 只验证最可能猜对的位置。

   </details>

[^q0]: 先看一步的时间花在哪，再逐项减少。CPU 和 GPU 互相等，用异步调度，让 CPU 在 GPU 计算时排好下一步（[第三章](#三异步调度gpu-算这一步时cpu-排好下一步)）；GPU 等 CPU 逐个提交 kernel，用 CUDA Graph 一次提交（[第四章](#四cuda-graph上千个-kernel-一次提交)）；GPU 等显存，用 FlashAttention 和算子融合减少读写次数（[第五章](#五减少-hbm-读写flashattention线性注意力层与算子融合)），用量化减少每次的字节（[第六章](#六低精度让每个数更小)）；一步只出 1 个 token，用投机解码一次验证多个（[第七章](#七投机解码一步产出多个-token)）。前四种让一步更短，最后一种让步数更少。
[^q1]: 在 Worker 进程的 `GPUModelRunner.execute_model()` 里做，分四步：按 `SchedulerOutput` 更新每个请求的 slot 和 block table；按请求数和 token 数选 CUDA Graph 或 eager；从 slot 取数，拼成 `input_ids`、`positions`；准备 attention metadata，包括 block table（能读哪些 block）和 `slot_mapping`（每个 token 的 KV 写到哪一格，= block_id × block_size + 偏移）。CPU 只传几个小数组，取数和计算由 GPU 上的 kernel 完成。详见[第二章](#二forward-之前scheduleroutput-如何变成-gpu-张量)。
[^q2]: 让 CPU 的工作和 GPU 的计算重叠。一步之内，`execute_model()` 和 `sample_tokens()` 只提交、不等待，等结果的事交给单独的输出线程。两步之间，Scheduler 不等 token 回来，用占位符先排好下一步，最多提前到两步；真正的 token 留在显存的 slot 里，GPU 自己取。这样一步的时间从 CPU + GPU 变成两者中较长的那个。代价是请求遇到结束符时，下一步已经发出，会多算 1 个丢掉。详见[第三章](#三异步调度gpu-算这一步时cpu-排好下一步)。
[^q3]: 它们不经过 softmax attention 的后端，有自己的一套。每个请求每层只有一份固定大小的状态（Qwen3-Next 是 32 × 128 × 128，BF16 下 1 MiB），和上下文长度无关。decode 每步 1 个 token，用递归形式原地更新状态；prefill 用分块形式，每 64 个 token 一块，块内用矩阵乘并行，块间传状态，2050 个 token 串行 33 步。详见[第五章第 2 节](#2-线性注意力层没有-nn-矩阵换成一条状态链)。
[^q4]: 主要由 PyTorch 的编译器 Inductor 来做：开编译时，RMSNorm 这类层改用原语写的参考实现，Inductor 把相邻的逐元素算子合成一个 Triton kernel。它融不了的，由 vLLM 自己的 pass 在图上找到并换成手写的融合 kernel：一边是手写算子的、一边是 all-reduce 的、一边是 KV 写入的。pass 在切图之后逐段运行，跨过切口的融不了。详见[第五章第 4 节](#4-编译期融合开编译时由-pass-在图上换成融合-kernel)。
