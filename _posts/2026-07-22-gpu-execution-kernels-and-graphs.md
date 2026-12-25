---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（07）：GPU 执行：如何让每个 Token 算得更快？
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2026-12-11
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.27.1（2026-08-11）发布于本文日期之后。

> **NOTE** 本文基于 vLLM v0.27.1（tag `6e448d0`, 2026-08-11）源码剖析。文中文件路径、类名和函数名均以该版本为准；vLLM 迭代很快，阅读时请以你手上的版本对照。
>
> **版本提示 @2026-11-12**：v0.29.0（2026-09-09）起，Model Runner V2（`vllm/v1/worker/gpu/`）成为所有模型的默认实现，V1 的 `GPUModelRunner`（`vllm/v1/worker/gpu_model_runner.py`）被宣布弃用，只在 V2 尚不支持的配置下作为回退；v0.27.1 里非 MoE 的生成模型大多已默认走 V2。本文第二章（`SchedulerOutput` 到 GPU 张量的翻译）、CUDA Graph 与投机解码三章的源码讲的是 V1 路径：V2 有自己的输入准备（`vllm/v1/worker/gpu/input_batch.py`、`block_table.py`、`attn_utils.py`）、CUDA Graph 管理（`cudagraph_utils.py`）、拒绝采样与整套 speculator（`vllm/v1/worker/gpu/spec_decode/`），机制与本文一致，类名和文件不同；在 v0.29 及以后的版本里调试输入准备，断点要打在 `vllm/v1/worker/gpu/model_runner.py`。Medusa 在 v0.33.0 的预发布版中已被删除。


前面几篇解决的是"这一轮算哪些 token"（Scheduler）和"它们的状态放在哪里"（KV Cache）。这一篇的问题是：

> **这些已经确定要算的 token，怎么算得更快？[^q0]**

## 一、总览：四种浪费与一笔账

### 1. 本篇的主线：一步的时间分成几段，四章各削一段

本篇按**一步 decode 的时间账**来组织。第二章先看 forward 的输入怎样从调度结果翻译出来，这层翻译决定了后面几刀能落在哪里；第三到第六章不是四种互不相干的优化，而是对同一笔时间账的四次下刀：前三章让「一步」更短，第六章让「步数」更少。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先看一步的输入怎样准备，再把一步的时间分成几段，三章削时间、一章削步数
flowchart TB
    C2["<b>forward 之前的翻译（第二章）</b><br/>• SchedulerOutput 四步翻译成模型输入<br/>• input_ids、slot_mapping、attention metadata<br/>• 一步之内 CPU 与 GPU 在哪里等谁<br/>• forward 里的 kernel 从哪来"]
    T["<b>一次 decode 步的时间由几段组成</b><br/>• CPU 发射 kernel、准备输入<br/>• 从 HBM 搬权重与 KV<br/>• 真正的乘加<br/>• 多卡时还有一次通信"]
    subgraph CUT["前三刀：让一步更短（第三到五章）"]
        direction TB
        L1["<b>削发射：CUDA Graph（第三章）</b><br/>• 一步几百个小 kernel 录成一张图，一次提交<br/>• 代价：形状要补齐到录过的档位<br/>• 超出最大档位的步只能走 eager"]
        L2["<b>削搬运：中间结果不写回 HBM（第四章）</b><br/>• FlashAttention 让分数矩阵只活在 SRAM 里<br/>• 算子融合减少中间张量往返<br/>• 开编译时 Inductor 融原语，vLLM 的 pass 补融通信与手写算子<br/>• 线性注意力换成一条状态链，没有 N×N"]
        L3["<b>削每个数的字节：低精度（第五章）</b><br/>• 权重 FP8 / INT8 / INT4，KV 也能量化<br/>• 代价：精度要自己验证<br/>• scale 从哪来决定风险有多大"]
        L1 -- "GPU 不再等 CPU，接着等 HBM" --> L2
        L2 -- "次数减完，再减每个数的字节" --> L3
    end
    MID["<b>前三刀砍完，一步更短了</b><br/>• 但一步仍然只产出一个 token<br/>• 300 个输出 token 还是要 300 步"]
    L4["<b>削步数：投机解码（第六章）</b><br/>• 一次 forward 验证 1+K 个位置<br/>• 拒绝采样保证输出分布不变，所以它是性能问题<br/>• batch 大到算力不再闲置时收益消失"]
    C2 -- "输入备好，一步的时间花在哪" --> T
    T -- "先削 CPU 发射" --> L1
    L3 -- "三刀都只缩短一步" --> MID
    MID -- "要省时间只能减少步数" --> L4
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef cut fill:#e3f2fd,stroke:#1565c0;
    classDef mid fill:#fff8e1,stroke:#f9a825;
    classDef last fill:#e8f5e9,stroke:#2e7d32;
    class C2,T base;
    class L1,L2,L3 cut;
    class MID mid;
    class L4 last;
```

**说明**：

- **forward 之前的翻译**（[第二章](#二forward-之前scheduleroutput-如何变成-gpu-张量)）：调度器只说「哪个请求推进多少 token」，ModelRunner 每步把它翻译成 kernel 要的张量；CUDA Graph 的分桶与 padding、attention metadata、投机解码一次算 K+1 个位置，都在这层翻译里决定。
- **一步的时间由几段组成**：这一步的时间分别卡在哪一段，决定了该动哪一刀——[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)的指标是判断依据，本篇是对策。
- **削发射**（[第三章](#三gpu-为什么在空转-kernel-launch-与-cuda-graph)）：decode 一步的 kernel 又多又小，CPU 发射时间可能和 GPU 执行时间同一量级；CUDA Graph 把这段压到一次提交，代价是执行形状必须落在录过的档位里。
- **削搬运**（[第四章](#四数据为什么搬不动-压缩-hbm-流量)）：decode 是 memory-bound，所以这一章全部围绕「少读写 HBM 几次」，而不是「少算几次乘加」。融合有两条来路：手写的融合 kernel，和开编译时在图上做的融合；后者只能在 CUDA Graph 切出的段内进行，所以第三章的切图方式也决定了这一章能融多少。
- **削每个数的字节**（[第五章](#五能不能少搬几个字节-低精度推理)）：和上一章同向——都在减少搬运的总字节，只是一个减次数、一个减单位大小，两者可以叠加。
- **前三刀砍完**：三刀都只作用在「一步多久」上。一个 300 token 的输出仍然要走 300 步，所以 decode 总时间的量级没变。
- **削步数**（[第六章](#六能不能少跑几轮模型-投机解码)）：唯一改变步数的机制。它和前三项正交，但只在算力有闲置时划得来——所以它是低并发实例上的优化，不是通用加速。

### 2. 一步执行里的几个对象：谁创建、活在哪一侧、活多久、谁能看见

本篇不新增对象，但它是整个系列里对象寿命差别最大的一篇——有的跟实例一样长，有的只活一步。后面各章的机制都是在下表这些对象上做取舍：

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 | 本篇章节 |
|---|---|---|---|---|---|
| 常驻的 batch 表：一行一个请求，记它的 token、算到哪了、占了哪些块 | Worker 第一次见到这个请求时加一行，之后按每步订单的增量更新 | Worker 进程的 CPU 侧，对应张量在显存 | **跨步常驻**；请求结束时删行，并把尾行搬上来填补 | 只有本 Worker 进程；行号是进程内的临时坐标 | 第二章 |
| 这一步拼出的 `input_ids` 与 `positions` | 每步现拼，经固定的 pinned buffer 异步拷到显存 | CPU pinned 内存 → 显存 | **一步** | 本步的 forward | 第二章 |
| `slot_mapping`：每个 token 的 KV 写到哪个槽 | 由块表派生，一个 Triton kernel 算出 | 显存 | **一步** | 只有写 KV cache 的那个 kernel | 第二章 |
| attention metadata：块表、各请求的起止位置、序列长度 | 每步打包一次 | 显存 | **一步** | attention 后端 | 第二章 |
| 录好的 CUDA Graph 与它那块固定输入 buffer | 启动时按若干档每步 token 数分别录制 | 显存 | 整个实例 | 每步按 token 数选一档重放；**输入必须拷进录制时那块 buffer** | 第三章 |
| 权重与量化用的 scale | 实例启动时加载 | 显存 | 整个实例 | 全部请求共享 | 第五章 |
| draft token | Proposer 在上一步末尾产出，写回调度器侧的请求对象 | CPU 侧，下一步随订单下发 | 一步到下一步 | 调度器与 Worker 都看到；异步调度下调度器拿不到，由 Worker 侧补齐 | 第六章第 4 节 |
| 为 draft 预留的 lookahead 槽位 | 调度器在分配块时按 K 多留 | 显存里的 KV 块 | 一步；被拒的位置下一步按接受数回滚 | 调度器记账，kernel 按槽位写 | 第六章第 4 节 |

Table: 一步执行里的核心对象及其生命周期

**说明**：

1. **只有常驻 batch 表、CUDA Graph 和权重是跨步存在的**，其余全是每步重建——所以第二章讲的「翻译」是每一步都要付的固定成本，这也是 CUDA Graph 之外还要把输入准备向量化的原因；
2. **CUDA Graph 依赖一块固定 buffer**：图录下来的是地址而不是数据，所以每步都得把新的输入拷到同一个地方，形状也必须补齐到录过的档位。

### 3. GPU 上的四种浪费形态

Decode 偏 memory-bound、Prefill 偏 compute-bound，但落到 GPU 上，浪费其实只有四种形态：

| 浪费形态 | 症状 | 对策 | 
|---|---|---|
| GPU 在**等 CPU 发指令** | kernel 之间有气泡 | CUDA Graph | 
| GPU 在**等 HBM 送数据** | 算力闲置、访存打满 | FlashAttention、算子融合 | 
| 搬的**每个数太胖** | 带宽被低信息密度的数据占满 | FP8 / INT8 / INT4 量化 | 
| **轮次本身太多** | 每轮只产出 1 个 token | 投机解码（不改输出分布，只改一次 forward 产出几个 token） |

Table: GPU 上的四种浪费形态


### 4. 回到前面的例子：一笔账

**回到前面的例子**（Llama-3-70B、8×H100、TP=8）：每张卡持有 17.6 GB 权重，H100 HBM 带宽 3.35 TB/s，于是**一次 decode 的权重读取下界约 5.3 ms**；加上 KV 读取、80 层 × 2 次 All-Reduce 和 kernel 开销，实测一步大约在 10 ms 量级。

| 环节 | 估算 | 占比 |
|---|---|---|
| Prefill 2050 token | ≈ 92 ms（8×H100 稠密算力 7.9 PFLOPS，按 40% MFU 估） | 3% |
| Decode 300 步 | 300 × 10 ms ≈ **3000 ms** | **97%** |
| E2E | ≈ 3.1 s | |

Table: 贯穿全文例子的一笔时间账

TTFT 只有 92 ms，而 97% 的时间花在那 300 次逐 token 的 decode 上。这解释了为什么绝大多数优化都是针对 Decode 侧的优化——Prefill 再快一倍，端到端也只省 3%。

### 5. 本文的章节安排

四种浪费都发生在 forward 里，而 forward 的输入是 ModelRunner 每一步现做的：调度器交出来的只是“哪个请求本轮推进多少 token”，kernel 要的是扁平的 `input_ids`、每个 token 的 KV 写入位置和每个请求能读的块。所以第二章先讲这层翻译和一步之内 CPU 与 GPU 谁等谁——CUDA Graph 的分桶与 padding、attention metadata、投机解码一次算 K+1 个位置，都是在这层翻译里决定的。第三到第六章再按上表的顺序，每章对付一种浪费：

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | forward 之前：SchedulerOutput 如何变成 GPU 张量 | `SchedulerOutput` 的字段<br/>`_update_states()`、`_prepare_inputs()`、attention metadata、执行模式选择四步翻译<br/>一步之内 CPU 与 GPU 在哪里等谁：`execute_model()` 与 `sample_tokens()`、唯一的同步点；Async Scheduling<br/>Worker 进程的常驻循环 `worker_busy_loop()`<br/>forward 里的 kernel 从哪来：`torch.ops._C.*` 与 `torch.ops.vllm.*` 两类注册<br/>一次 forward 里 Prefill 和 Decode 各怎样走 |
| 三 | GPU 为什么在空转？ | Kernel Launch Overhead 与 CUDA Graph 的捕获、重放 |
| 四 | 数据为什么搬不动？ | FlashAttention（Attention 后端路由、Tiling 与 Online Softmax）<br/>线性注意力层（Gated DeltaNet）：递归与分块两套算子、六个分块 kernel、prefill / decode 分派、状态读写<br/>Kernel Fusion：手写的融合 kernel<br/>编译期融合：`custom_ops` 与 IR 优先级的默认值、18 个融合 pass 与执行顺序、all-reduce + RMSNorm 的模式与替换、O2 默认开哪些、PIECEWISE 切口即融合边界 |
| 五 | 能不能少搬几个字节？ | 权重量化、FP8 推理与混合精度组合 |
| 六 | 能不能少跑几轮模型？ | 投机解码的原理与无损性<br/>Proposer 家族（Draft Model / n-gram / EAGLE / Medusa / MTP）<br/>调度器的预算、lookahead 槽位与回滚<br/>model runner 一次算 K+1 个位置与 CUDA Graph<br/>RejectionSampler<br/>收益的临界点<br/>多卡与 PD 下的约束 |
| 七 | 本文小结 |  |
| 八 | 自测 | 10 道题 |

Table: 本文的章节安排

## 二、forward 之前：SchedulerOutput 如何变成 GPU 张量

> **调度器交出来的是“哪个请求本轮推进多少 token”，kernel 要的是“这个 token 的 KV 写到哪个 slot、这个请求能读哪些块”——中间这层翻译在哪做、做了什么，又为什么不让 GPU 等？[^q1]**

[《Scheduler》](/scheduler-batch-and-fairness.html)的调度决策和本文后面四章的 GPU 执行之间，隔着这一层翻译。做翻译的是 `GPUModelRunner.execute_model()` 的前半段：`_update_states()`、`_prepare_inputs()`、`_build_attention_metadata()` 三个函数，再加一次执行模式选择。

![SchedulerOutput → GPU 输入的映射](/img/in-post/source-code-request-walkthrough-scheduler-output-to-gpu.svg)

### 1. 输入：SchedulerOutput 交出来什么

`SchedulerOutput`（`vllm/v1/core/sched/output.py`）经共享内存 `MessageQueue` 广播到每个 Worker 进程，里面全是 Python 的 int 和 list：

| 字段 | 类型 | 含义 |
|---|---|---|
| `scheduled_new_reqs` | `list[NewRequestData]` | 首次调度的请求：带 `prompt_token_ids`、`sampling_params`、`block_ids`、`num_computed_tokens` |
| `scheduled_cached_reqs` | `CachedRequestData` | 继续执行（或从抢占恢复）的请求，按列存：`req_ids`、`new_block_ids`、`num_computed_tokens` |
| `num_scheduled_tokens` | `dict[str, int]` | 每个请求本轮推进多少 token；`total_num_scheduled_tokens` 是总和 |
| `scheduled_spec_decode_tokens` | `dict[str, list[int]]` | 本轮要验证的草稿 token |
| `finished_req_ids` / `preempted_req_ids` | `set[str]` | 状态通知，Worker 据此删 `InputBatch` 的行 |

Table: SchedulerOutput 的字段

### 2. 四步翻译：从调度决策到 kernel 参数

Worker 一侧常驻一份 `InputBatch`（`vllm/v1/worker/gpu_input_batch.py`，每个在跑的请求占一行）和每个 KV cache group 一张 `BlockTable`（`vllm/v1/worker/block_table.py`）。它们和 Scheduler 进程里的对象靠 `request_id`、`block_id` 两个 id 对上，总的关系见[《鸟瞰 vLLM》](/vllm-request-lifecycle-overview.html#7-核心数据对象四个域两个-id)。每一步，Worker 把 `SchedulerOutput` 翻译成 GPU 数据结构，分四步：

| 步骤 | 函数 | 做什么 | 细节 |
|---|---|---|---|
| ① 同步 `InputBatch` | `_update_states()` | 按 `SchedulerOutput` 删掉完成 / 抢占的行、加新请求、追加新块号、更新 `num_computed_tokens`；`InputBatch` 跨步常驻，只做增量；删行留下的空洞由 `condense()` 把尾行搬进来，`BlockTable` 跟着 `move_row()` / `swap_row()` 同步搬行，所以行号每步都可能变 | Req A（已缓存 256、新推 256）→ 本轮 256 个 token<br/>Req B（decode）→ 1 个<br/>Req C（spec decode）→ 1+N 个 |
| ② 拼输入与 `slot_mapping` | `_prepare_inputs()` | numpy 把各请求本轮的 token 扁平成一条 `input_ids` / `positions`，经 pinned buffer 异步 H2D；`block_table.compute_slot_mapping()` 用 Triton kernel 由 block table 算出每个 token 的 slot | 新块从头写<br/>已有块追加到尾部<br/>**Prefix Cache 命中的那段已计入 `num_computed_tokens`，根本不在本轮 token 里** |
| ③ attention metadata | `_build_attention_metadata()` | 告诉 kernel 每个请求能读哪些块 | `block_table_tensor`、`slot_mapping`、`query_start_loc`、`seq_lens`、`max_query_len`；V1 没有 `is_prompt`，prefill 和 decode 只是 query 长度不同 |
| ④ 执行模式选择 | `_determine_batch_execution_and_padding()` → `cudagraph_dispatcher.dispatch()` | 决定 FULL / PIECEWISE CUDA Graph 还是 eager，并把 batch pad 到捕获过的尺寸 | 纯 decode 且尺寸在捕获列表内 → 整张图 replay<br/>含 prefill / 超出尺寸 → piecewise graph 或 eager |

Table: SchedulerOutput 到 GPU 输入的四步翻译

#### Worker 一侧的数据结构

把上面四步涉及的对象画在一起，`block_id` 从 `SchedulerOutput` 一路走到 KV Cache 张量：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：Worker 一侧：block_id 落到 InputBatch 的行与 BlockTable，派生出 slot_mapping
flowchart TB
    SO2["<b>SchedulerOutput</b><br/>• 新请求：prompt token ids + block_ids<br/>• 已有请求：new_block_ids 增量"]
    subgraph WK["WorkerProc：GPUModelRunner"]
        direction TB
        CRS["<b>CachedRequestState</b><br/>• 每个请求一份<br/>• block_ids、num_computed_tokens、output_token_ids"]
        IB["<b>InputBatch 的一行</b><br/>• req_id → 行号<br/>• token_ids_cpu#91;row, :#93;"]
        BT["<b>BlockTable</b><br/>• 每个 KV cache group 一张<br/>• block_table#91;row, j#93; = block_id"]
        SM["<b>slot_mapping</b><br/>• slot = block_id × block_size + offset<br/>• 由 Triton kernel 在 GPU 上算"]
        KV["<b>KV Cache 张量（GPU HBM）</b><br/>kv_cache#91;block_id#93;#91;offset#93;"]
    end
    SO2 -- "按请求更新增量" --> CRS
    CRS -- "占一行" --> IB
    IB -- "该行的块号" --> BT
    BT -- "拷到 GPU" --> SM
    SM -- "写入新的 K、V" --> KV
    BT -. "attention kernel 按行读 KV" .-> KV
    classDef state fill:#e8f1ff,stroke:#3b6fb6;
    classDef msg fill:#fff4e0,stroke:#d9822b;
    classDef mem fill:#e9f7e9,stroke:#3a8a3a;
    class CRS,IB,BT state;
    class SO2 msg;
    class SM,KV mem;
```

**说明**：

- **`CachedRequestState` 是 `Request` 的只读副本**，靠每步的增量更新，从不写回。
- **行号是临时的**。请求结束后，尾行会搬进空出来的行，`BlockTable` 和 token ids 都按行号索引，必须一起搬。跨进程的稳定身份只有 `request_id`。
- **一格的位置怎样算**：slot = block_id × block_size + 块内偏移。

#### 代入一个例子：从 request_id 到显存里的一格

用 5 个小请求看这个过程，每个 block 只放 4 个 token。R0 刚来，这一步要算 3 个 token；R1 到 R4 各算 1 个，一共 7 个。蓝色的 R1 从头跟到尾：

![R1 的 request_id 怎样变成 KV 张量里的第 6 格：EngineCore 里的 block 元数据、Worker 的 slot 表、这一步的批次](/img/in-post/vllm-request-lifecycle-request-to-slot.svg)

**说明**：

- **EngineCore 用 request_id 查 block_id**。R1 占了块 3 和块 1，block_id 不必连续。
- **消息里只有整数**：R1 算 1 个 token，已经算过 6 个。这一步没给它新块，就不带 block_id。
- **Worker 用 request_id 查 slot**。R1 第一次来的时候领到了 slot 2，block table、已算的个数、上一个 token 都记在这一行。请求结束，slot 才还回去。
- **每步现拼一批**。从 5 个 slot 里取出 7 个 token，排成一条，用完就丢。它们的先后顺序和 slot 顺序无关，所以多记一行「来自 slot」。
- **最后算出写到哪一格**。R1 的位置 6 落在它的第 2 块，也就是块 1，偏移是 2：1 × 4 + 2 = 6。

这张图按 v0.35.0 画，每个请求占一个固定的 slot，不再搬行；v0.27.1 用的是会变的行号，其余对应关系相同。

最终**给 GPU 的**是 `input_ids`、`positions`（直接传给 `model()`）和 attention metadata（经 `forward_context` 交给各层 Attention），**从 GPU 拿回的**是 `hidden_states → logits → sampled_token_ids`。

所以 `SchedulerOutput` 和 GPU 计算之间隔着的这一层不是调模型，而是把调度决策翻译成 GPU 数据结构：`slot_mapping` 告诉每个 token 的 KV 写去哪，`block_table` 告诉每个请求能读到哪些块，CUDA Graph / Eager 的选择也在这里决定。这层翻译是看懂后面 Prefill、Decode 和 Mixed Batch 执行差异的前提。

这一层为什么必须存在：`slot_mapping` 是[《KV Cache》](/kv-cache-memory-core.html)分块存储的直接产物（KV 不连续，所以必须逐 token 给出落点），`block_table` 是 Prefix Cache 共享的直接产物（多个请求可能指向同一个物理块，见《KV Cache》），而“走 Graph 还是 Eager”则是本文第三章 CUDA Graph 那个约束的落地位置（图里的形状必须固定）。

### 3. 一步之内的时序：CPU 与 GPU 在哪里等谁

一步分成四段：调度、准备输入、前向、采样。落到源码是：

1. **schedule（CPU，EngineCore 进程）**：`Scheduler.schedule()` 从 running / waiting 里按 token 预算分配本步额度，产出 `SchedulerOutput`（主循环见[《Scheduler》](/scheduler-batch-and-fairness.html#5-调度循环跑在哪里enginecoreproc-的三个线程与-step)）。
2. **prepare（CPU，Worker 进程）**：`GPUModelRunner._update_states()` 按 `SchedulerOutput` 增删 `InputBatch` 的行，`_prepare_inputs()` 拼 `input_ids` / `positions`、H2D 拷贝、算 `slot_mapping`。
3. **model forward（GPU）**：`_model_forward()` 逐层 launch kernel，纯 decode 时整张 CUDA Graph 一次 replay。
4. **sample（GPU → CPU）**：`_sample()` 采出 `sampled_token_ids`，`_bookkeeping_sync()` 拷回 CPU，打包成 `ModelRunnerOutput` 交回 Scheduler。

那张图说 CPU 准备 N+1 步时 GPU 在算 N 步，它成立的前提是**一步之内 CPU 几乎不等 GPU**。v0.27.1 把一步拆成 `execute_model()` 和 `sample_tokens()` 两次调用：

```mermaid
%% 图：一步之内 CPU 与 GPU 在哪里等谁：execute_model 与 sample_tokens 两次调用，标出异步入队与真正的同步点
sequenceDiagram
    participant EC as EngineCore.step()<br/>(EngineCore 进程)
    participant MR as GPUModelRunner<br/>(Worker 进程, CPU 侧)
    participant GPU as GPU 默认 stream

    EC->>MR: execute_model(SchedulerOutput) 经 rpc_broadcast_mq, non_block=True
    Note over EC: 拿到 future 就返回, 转去算 get_grammar_bitmask()
    activate MR
    MR->>MR: _update_states(): 增删 CachedRequestState, InputBatch.condense()
    MR->>GPU: commit_block_table(): block_table H2D (non_blocking, 先发以便重叠)
    MR->>MR: _prepare_inputs(): numpy 拼 input_ids / positions / query_start_loc / seq_lens
    MR->>GPU: copy_to_gpu(): pinned buffer → GPU (non_blocking)
    MR->>GPU: compute_slot_mapping(): Triton kernel 由 block_table 算出 slot_mapping
    MR->>GPU: _model_forward(): 逐层 launch kernel, 或 CUDA Graph 一次 replay
    MR->>GPU: compute_logits()
    Note over MR,GPU: 以上全部异步入队, CPU 提交完即返回, GPU 此时往往还在跑 forward
    MR-->>EC: 返回 None (logits 等留在 execute_model_state)
    deactivate MR
    EC->>MR: sample_tokens(grammar_output)
    activate MR
    MR->>GPU: apply_grammar_bitmask() 与 _sample(): 采样 kernel 入队
    MR->>GPU: _bookkeeping_sync(): sampled_token_ids D2H 到 pinned buffer
    GPU-->>MR: transfer_event.synchronize() — 整步唯一的 CPU 等 GPU 点
    MR->>MR: tolist() → ModelRunnerOutput(req_ids, sampled_token_ids)
    MR-->>EC: ModelRunnerOutput 经 worker_response_mq
    deactivate MR
    EC->>EC: Scheduler.update_from_output()
    Note over EC,GPU: 开启 async scheduling 时, D2H 改由 AsyncGPUModelRunnerOutput 在独立 copy stream 上做, 此处不再同步, 下一步 schedule() 不等本步的 token
```

**说明**：

1. **`execute_model()` 全程不同步。** 从 `_update_states()` 到 `compute_logits()`，CPU 做的只是填 pinned buffer、发 `non_blocking` 拷贝、launch kernel（或 replay 一张图）。`commit_block_table()` 被刻意放在 `_prepare_inputs()` 的第一行，让 block table 的 H2D 拷贝和后面的 numpy 计算重叠——源码注释明说这是一项优化（“Start copying the block table first”）。
2. **同步点只有一个，且被推到最后。** `_bookkeeping_sync()` 里的 `_to_list()` 用 `transfer_event.synchronize()` 等采样结果落到 CPU；它用 CUDA event 而不是 `tolist()` 直接触发的全 stream 同步，是为了不阻塞其他 stream 上的拷贝（比如 PD 分离时的 KV 传输）。在这个点之前，GPU 上排着的是 forward + 采样整条队列，CPU 等的时间就是 GPU 真正的计算时间。
3. **为什么拆成两次调用。** `execute_model()` 返回后、`sample_tokens()` 之前，EngineCore 有一个窗口可以做需要上一步结果的事（结构化输出的 grammar bitmask），而 GPU 此刻正在跑 forward——把 CPU 侧这段工作塞进 GPU 的空当。
4. **async scheduling 把最后那个同步点也拿掉了。** 采样结果留在 GPU，`AsyncGPUModelRunnerOutput` 在另一条 copy stream 上做 D2H，Scheduler 用占位 token 先调度下一步，等结果到达再修正。为什么要这样做，见下面。

#### 提前排好下一步：Async Scheduling

如果每次都等 GPU 算完，再由 CPU 排下一步，GPU 就会空等。两种排法，每步的时间不同：同步是 CPU 时间加 GPU 时间，异步是两者中较长的那个。代入 CPU 3 ms、GPU 10 ms：

![CPU 的活放在哪里做：同步时每步 13 ms、GPU 空等 3 ms，异步时每步 10 ms](/img/in-post/vllm-request-lifecycle-async-scheduling.svg)

第 1 步的 token 还没算出来，第 2 步怎么排？Scheduler 只需要知道「每个请求再算 1 个」，不需要知道是哪个 token。它先记一个占位，等结果回来再填。真正用到这个 token 的是 GPU，而它就留在 GPU 上的 slot 里，下一步直接取，不用先回 CPU 再过来。

代价是结束得晚一步：第 1 步如果选出了结束符，第 2 步已经发出去了，多算的那个 token 会被丢掉。

### 4. Worker 进程的常驻循环：execute_model 只是一个方法名

上面的时序图从 `GPUModelRunner` 画起。消息是怎么到它手里的，要看 WorkerProc（默认 `MultiprocExecutor` 下每个 TP / PP rank 一个进程）里常驻的那个循环——`WorkerProc.worker_busy_loop()`（`vllm/v1/executor/multiproc_executor.py`）：

1. 阻塞在 `rpc_broadcast_mq.dequeue()` 上，从共享内存环形缓冲里取出一条消息：方法名、参数和这次要谁回复（`output_rank`）。
2. 方法名是字符串时，`getattr(self.worker, method)` 反射拿到 `Worker` 上的同名方法；是字节串时，说明 EngineCore 发来的是 cloudpickle 过的函数，反序列化后绑到 `Worker` 上。
3. 调用它；本 rank 正是 `output_rank`（或者这次不指定回复者）时，`handle_output()` 把返回值放进自己的 `worker_response_mq`，其他 rank 算完就丢掉。出异常时同样只由该回复的 rank 把异常交回。

所以 `execute_model` 和 `sample_tokens` 对这个循环来说只是两个字符串；EngineCore 一侧 `collective_rpc()` 发什么名字，Worker 就调什么方法。Worker 进程里的调用栈因此很浅——循环、`Worker` 上的一个方法、再转给 `GPUModelRunner`：

```text title="WorkerProc 里的调用栈"
WorkerProc（每个 TP/PP rank 一个）           vllm/v1/worker/
└─ worker_busy_loop()                        executor/multiproc_executor.py
   └─ Worker.execute_model() / sample_tokens()   gpu_worker.py
      └─ GPUModelRunner                      gpu_model_runner.py
         ├─ _update_states()      CPU: 同步 CachedRequestState / InputBatch
         ├─ _prepare_inputs()     CPU → GPU: H2D 拷贝 + slot_mapping kernel
         ├─ _model_forward()   ┐  Python → CUDA 边界（PyTorch dispatch）
         ├─ compute_logits()   │  Attention → flash_attn / FlashInfer kernel
         ├─ _sample()          │  或整段 CUDA Graph replay
         └─ _bookkeeping_sync()┘  GPU → CPU: 整步唯一的 D2H 同步点
```

请求本身不在这个栈上：它只是 `SchedulerOutput` 里的一行，栈的形状是“死循环 + 一次方法调用”，每一步都一样。单卡时没有 WorkerProc，`UniProcExecutor` 在 EngineCore 进程里直接调 `Worker` 的方法，栈从 `Worker.execute_model()` 往下不变。

从 HTTP 请求到 GPU kernel，一共跨三道边界：API Server 到 EngineCore、EngineCore 到 Worker 是两道进程边界，后一道同时是控制面和数据面的分界，单卡时退化成一次普通的函数调用；最后一道在 `_model_forward()` 里，是 Python 和 GPU 的边界，过了这里，一步的耗时就由 kernel 决定。

### 5. forward 里的 kernel 从哪来：Python 怎样调到 C++ / CUDA / Triton

`_model_forward()` 里那一串 kernel 是 Python 调起来的，中间隔着 PyTorch 的 dispatcher。vLLM 的 CUDA 扩展模块不是用 PyBind11 绑出一组 Python 函数：`csrc/libtorch_stable/torch_bindings.cpp` 用 `STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops)` 向 dispatcher 声明算子 schema，用 `STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops)` 挂上 CUDA 实现；文件末尾的 `REGISTER_EXTENSION(_C_stable_libtorch)`（`csrc/core/registration.h`）只生成一个空的 `PyInit_` 入口，好让 `import vllm._C_stable_libtorch` 能把 `.so` 装进进程、触发注册。之后 Python 一侧通过 `torch.ops._C.<算子名>` 调用，`vllm/_custom_ops.py` 再包一层同名函数（例如 `rms_norm()` 里就是 `torch.ops._C.rms_norm(...)`）。

另一类算子用 Python 写：attention 层的 `unified_attention_with_output` 由 `direct_register_custom_op`（`vllm/utils/torch_utils.py`）注册成 `torch.ops.vllm.*`，这样 `torch.compile` 把它当成一个不可拆的节点——第三章 PIECEWISE 模式下留在图外、把图切成几段的，就是这类节点（`CompilationConfig.splitting_ops` 默认包含 `vllm::unified_attention_with_output`）；它内部再调 FlashAttention 扩展或 Triton kernel。许多算子（尤其是 Attention 和 MoE 相关）用 Triton 写，`.py` 文件在运行时 JIT 编译，不进 wheel 的 `.so`。

| Python 一侧的调用 | 落到的实现 | GPU 硬件 |
|---|---|---|
| `vllm/_custom_ops.py` 的 `rms_norm()` → `torch.ops._C.rms_norm` | `csrc/libtorch_stable/layernorm_kernels.cu`，编进 `_C_stable_libtorch.abi3.so` | CUDA Cores |
| `torch.ops.vllm.unified_attention_with_output`（`vllm/model_executor/layers/attention/attention.py`） | Attention backend：FlashAttention（`vllm_flash_attn` 扩展）或 Triton kernel（`.py`） | Tensor Cores |
| `fused_moe()`（`vllm/model_executor/layers/fused_moe/`） | `csrc/libtorch_stable/moe/`（`_moe_C_stable_libtorch`）或 Triton experts（`.py`） | Tensor Cores |
| `torch.matmul()` / 线性层 | PyTorch 自带的 cuBLAS GEMM | Tensor Cores |

Table: 从 Python 调用到 GPU 硬件的对应

这些 `.so` 怎样从 `csrc/` 编译进 wheel，见[《鸟瞰 vLLM》的开发视图](/vllm-request-lifecycle-overview.html#3-编译和打包一个-wheel-里有什么)。

### 6. 一次 forward 里：Prefill 和 Decode 各怎样走

前面几节讲输入怎样进 GPU。这一节看模型里面：token id 在一层 Attention 里怎样变成 Q、K、V，KV Cache 什么时候写、什么时候读。[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html#四读-prompt-和生成瓶颈正好相反)算过两种步骤的时间，原因就在下面这张图里。

图中 N 是 prompt 的 token 数，L 是走到这一步时的总 token 数，$$H$$ 是 Q 的头数，$$H_{kv}$$ 是 KV 的头数，$$d$$ 是每个头的维度：

![Prefill 与 Decode 的数据流对照](/img/in-post/vllm-request-lifecycle-prefill-decode-dataflow.svg)

**说明**：

- **Prefill 只写不读**：N 个 token 一起算出 N 行 Q、K、V，K 和 V 写进 KV Cache；注意力用的就是刚算出的这 N 行。（开头命中了 Prefix Cache 时，命中的部分不再算，直接从缓存里读。）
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
| 常见优化 | FlashAttention 分块计算、Chunked Prefill | 分页 KV、Flash-Decoding、CUDA Graph | Prefill 的难处是 N × N 的分数矩阵，分块算就不用写回显存。Decode 要从分散的块里读 KV，单条很长时再切成几段并行读。见第四章 |
| CUDA Graph 能不能用上 | 常常用不上 | 通常能用上 | CUDA Graph 按一步的 token 总数分档提前录好，默认最大一档不超过 512。纯 Decode 一步的 token 数等于请求数，容易落在档内；Prefill 一步动辄几千个 token，超出后就逐个发射 kernel |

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

翻译层本身不会让 GPU 空等：它的 CPU 工作全部异步入队，被 GPU 上一段 forward 盖住。真正可能让 GPU 等 CPU 的，是 `_model_forward()` 里那串 kernel launch——一步几百到上千次，单个 kernel 又短。这就是下一章的第一种浪费。

## 三、GPU 为什么在空转？—— Kernel Launch 与 CUDA Graph

第一种浪费最反直觉：**GPU 并不慢，它只是在排队等 CPU 告诉它下一步做什么。** 这个问题在 Prefill 阶段几乎看不见（单个 kernel 算得久，提交开销被淹没），却会在 Decode 阶段被放大——因为 Decode 每步的计算量太小了。

### 1. 痛点：Kernel Launch Overhead

在 Decode 阶段，每步模型 Forward 要启动**数百到上千个** CUDA Kernel，而每个 Kernel 的实际 GPU 计算时间可能只有几十微秒。数量之所以这么多，是因为它是**逐层累乘**的：以 80 层的 Llama-3-70B 为例，单层就有 RMSNorm ×2、QKV Proj、RoPE、Attention、O Proj、MLP 的三个 GEMM 与激活，TP=8 下还要再加 2 次 All-Reduce——十几个 kernel × 80 层，一步下来轻松上千。32 层的 7B 也在数百这个量级。

注意，**kernel launch 本身是异步的，CPU 提交完就返回，并不会傻等 GPU 算完。** 正常情况下 CPU 会一路往前提交，把 GPU 的任务队列填满，提交开销完全隐藏在 GPU 执行时间背后。所以真正的成立条件只有一个：

> **当单个 kernel 的 GPU 执行时间 < CPU 提交它所需的时间时，GPU 就会追上 CPU，队列被抽干，开始出现气泡。**

这就解释了为什么 CUDA Graph 基本只对 Decode 有意义：Prefill 的 kernel 动辄跑几百微秒，CPU 那点提交开销（现代 CUDA 通常 2–5 μs 量级）根本追不上；而 Decode 阶段充斥着大量只需要 1.5μs 的细碎 Kernel，几十个这样的小 Kernel 排下来，CPU 异步发射的速度就成了拖后腿的那一方。

下图画的正是这种队列被抽干、算力不饱和的最坏情形（Launch-Bound 状态）——注意它不是常态，而是 Decode 小 kernel 场景下才会退化成的样子：

![无 CUDA Graph：Decode 阶段的 Launch-Bound 气泡](/img/in-post/gpu-execution-kernels-and-graphs-launch-bound-bubbles.svg)

**说明**：

1. 时刻 0，CPU 开始提交 K1，花了 4μs。
2. 时刻 4，CPU 提交完 K1，立刻开始提交 K2；同一时间 GPU 拿到 K1 开始执行。
3. 时刻 5.5，GPU 只用 1.5μs 就把 K1 算完了，去队列里找 K2，发现 K2 要到时刻 7 才提交完，只能空转 1.5μs。
4. 时刻 7 到 9 GPU 算 K2；K3 的提交更慢，要到时刻 12 才完成，GPU 又空转 3μs。

每个 kernel 的提交时间和执行时间都不一样，但只要"提交比执行慢"，GPU 算完一个就得等下一个。按平均值算开销：一步如果有 400 个这样的小 kernel，提交平均 4μs、执行平均 1.5μs，CPU 提交总耗时 ≈ 400 × 4μs = 1600μs。GPU 比 CPU 快，整条流水线被 CPU 拉长，总时间就由 CPU 决定，约 1600μs；其中 GPU 真正干活约 600μs（37.5%），卡在气泡里约 1000μs（62.5%）。

### 2. CUDA Graph：静态执行图捕获与重放

> [!NOTE] Java 经验参照：录下来的是地址，不是数据
>
> CUDA Graph 很像 JIT：把一段反复执行、形状稳定的代码先录（编）一次，之后直接跑这份产物，省掉每次的解释与发射开销。两处差别：第一，**录下来的是地址**：图里固化了每个 kernel 的参数指针，所以每一步都必须把新的输入拷进录制时那几块固定 buffer——JIT 编出来的代码是对寄存器和栈操作，换一组入参照样能跑，这里不行。第二，**没有去优化这条退路**：JIT 发现假设不成立会 deopt 回解释执行，同一段逻辑继续正确运行；CUDA Graph 的「假设」是执行形状，形状不在录过的档位里时不是回退而是走另一条完全不同的路（eager 逐个发射），性能差一截。所以这里的工程重点不在「录得快不快」，而在「怎么让每一步都落进档位里」——这就是下文分桶与向上补齐的来源。

为了消灭上图中占 62.5% 的气泡，CUDA Graph 在模型初始化或第一轮时将一系列 Kernel Launch 录制成一个"计算图"，之后用一次 Launch 重放整个图：

![CUDA Graph：一次 Launch 重放整个 Decode 步](/img/in-post/gpu-execution-kernels-and-graphs-cuda-graph-replay.svg)

算一笔账：总执行 = 10μs（1 次 launch）+ 约 8000μs（compute）= 8010μs；对比提交开销完全暴露时的 10000μs，上界能省 20%。实测通常在 5%~15%，因为一部分提交开销本来就被隐藏了。

代价是三条约束：

- 图里 kernel 的形状必须固定，所以要对不同 Batch Size 分别预捕获；
- 内存地址必须固定，靠 placeholder tensor 复用；
- 不支持动态控制流，所以 Decode（固定模式）适用，Prefill（可变）不适用。

捕获与重放在 V1 的 `GPUModelRunner` 路径下由 `CUDAGraphWrapper`（`vllm/compilation/cuda_graph.py`）负责，"这一步用哪种模式、哪个 batch size 的图"由 `CudagraphDispatcher`（`vllm/v1/cudagraph_dispatcher.py`）在每次 forward 前决定；V2 Model Runner（`vllm/v1/worker/gpu/`）则用 `CudaGraphManager`（`cudagraph_utils.py`）承担同样职责，FULL 图存在它自己的 `graphs` 字典里；本章的类名和图以 V1 为例。"用哪种模式"由配置枚举 `CUDAGraphMode`（`vllm/config/compilation.py`）描述：

```python title="compilation.py：CUDAGraphMode 枚举"
# vllm/config/compilation.py
class CUDAGraphMode(enum.Enum):
    NONE = 0                        # 不录图，全程 eager
    PIECEWISE = 1                   # 分段录制：attention 等不兼容算子留在图外
    FULL = 2                        # 整个 forward 录成一张图（所有 batch 都用）
    FULL_DECODE_ONLY = (FULL, NONE)       # 纯 decode batch 走 FULL，混合 batch 走 eager
    FULL_AND_PIECEWISE = (FULL, PIECEWISE)  # 纯 decode 走 FULL，混合 batch 走 PIECEWISE（默认）
```

后两个是"组合模式"：元组的第一个元素给纯 decode batch 用（`decode_mode()`），第二个给含 prefill 的混合 batch 用（`mixed_mode()`）。为什么要区分？因为 decode batch 的形状只由请求数决定、可以按 batch size 分桶提前录好；而混合 batch 里每个请求的 token 数各不相同，attention 的输入形状几乎不重复，只能把 attention 留在图外、其余层分段录图。

"按 batch size 分桶提前录好"具体是怎么做的？图里 kernel 的形状是固定的，所以不可能给每一个可能的 batch 大小都录一张图；vLLM 的做法是只在一组离散的 `cudagraph_capture_sizes` 上录图，运行时把实际 batch **向上 pad** 到最近的桶：

```python title="vllm.py：cudagraph_capture_sizes 的默认生成规则"
# vllm/config/vllm.py：VllmConfig._set_cudagraph_sizes()（简化）
max_size = min(max_num_seqs * (1 + num_speculative_tokens) * 2, 512)
max_size = min(max_num_batched_tokens, max_size)  # 即 max_cudagraph_capture_size
sizes = [1, 2, 4] + list(range(8, min(max_size + 1, 256), 8)) \
        + list(range(256, max_size + 1, 16))
if max_num_batched_tokens <= max_size and max_num_batched_tokens not in sizes:
    sizes.append(max_num_batched_tokens)          # 一步的 token 上限也录一档
cudagraph_capture_sizes = sorted(set(sizes))
```

默认 `max_num_seqs` 是 256（70 GB 以上、非 A100 的卡如 H100 是 1024），不开投机时 `max_size` 都是 512，共 51 档；`max_num_batched_tokens`（默认 2048 或 8192）比 512 大，不追加。

本质上这是查字典：启动时按 key 把图录好存进去，运行时拼出同样的 key 查表、replay。

**启动时录图。** key 是 `BatchDescriptor(num_tokens, num_reqs, uniform, has_lora, num_active_loras)`。`CudagraphDispatcher.initialize_cudagraph_keys()` 对每个 capture size 生成 key：默认的 `FULL_AND_PIECEWISE` 下每个 size 至多两个——一个 FULL 给纯 decode batch（`uniform=True`，`num_reqs = size / (1 + 投机 token 数)`，只录 `num_reqs` 在 1 到 `max_num_seqs` 之间的 size），一个 PIECEWISE 给混合 batch（`num_reqs=None`，任意请求数都能用）；开了 LoRA 再按 `num_active_loras` 的取值翻倍。然后对每个 key 跑一次捕获，`CUDAGraphWrapper` 把图存进自己的 `concrete_cudagraph_entries: dict[BatchDescriptor, CUDAGraphEntry]`，FULL 图归包住整个模型的那个 wrapper。PIECEWISE 的"一张"其实是一组：模型按 attention 切成若干段，每段一个 wrapper、各录一张、存进各自的字典，replay 时逐段重放。

**运行时查表。** 每一步 `CudagraphDispatcher.dispatch(num_tokens, uniform_decode, ...)`：

1. `num_tokens` 超过 `max_cudagraph_capture_size` 直接返回 NONE，走 eager；
2. 否则用 `_bs_to_padded_graph_size[num_tokens]` 把 batch 向上取到最近的桶，比如 5 → 8；
3. 用 pad 后的 size、这一步是否纯 decode、LoRA 情况拼出 `BatchDescriptor`；
4. 先在 FULL 的 key 里找，没有再把 `num_reqs` 抹掉到 PIECEWISE 里找，都没有就 NONE；
5. 命中就取出图 `replay()`，pad 多出来的行白算一遍。

![cudagraph_capture_sizes 的分桶、录图与 dispatch](/img/in-post/gpu-execution-kernels-and-graphs-cudagraph-buckets.svg)

![CUDAGraphEntry 与固定输入 buffer 的关系](/img/in-post/gpu-execution-kernels-and-graphs-cudagraph-entry-buffers.svg)

**说明**：

- 图以纯文本、普通位置编码的模型为例；键的五个位置依次是 `num_tokens`、`num_reqs`、`uniform`、`has_lora`、`num_active_loras`，图里是 FULL 模式的两个键（无投机、无 LoRA）；
- 各档的图共用同一组 buffer：`input_ids.gpu[:8]` 与 `[:16]` 是同一段显存的切片，首地址相同，只是长度不同；
- 每一步只改 buffer 的内容，不换地址，图里录下的输入指针因此一直有效；
- 5 个请求用 8 档时，第 5–7 格是 pad：`positions` 和 `seq_lens` 填 0，`slot_mapping` 填 −1；
- `input_addresses` 只收捕获时按位置传入的张量地址：`GPUModelRunner` 用关键字参数调模型，FULL 的 entry 里是空列表；PIECEWISE 各段按位置传参，里面才有地址，`VLLM_LOGGING_LEVEL` 为 DEBUG 时在 replay 前核对。

{% include anim.html name="gpu-execution-kernels-and-graphs-cudagraph-dispatch-steps" title="一次 dispatch 的逐步演示：5 个 decode 请求命中 FULL 图，13 token 混合 batch 退到 PIECEWISE，600 token 走 NONE（capture sizes 与 buffer 只画几档）" %}

被 pad 出来的行喂的是占位 token，算完直接丢弃；换来的是任意 batch 大小都能命中一张已录好的图。桶在 8 以上按 8 步进、256 以上按 16 步进，正是因为 batch 越大，多算几行的相对开销越可以忽略；而 1、2、4 单独成桶，是因为小 batch 下 pad 一行就是 25%~100% 的浪费。`dispatch()` 最终返回的 `BatchDescriptor(num_tokens, num_reqs, uniform)` 就是查图用的 key——decode batch 带 `uniform=True` 去查 FULL 图，查不到就退化为去掉 `num_reqs` 和 `uniform` 的宽松 key 查 PIECEWISE 图，再查不到才走 eager。

| 模式 | 机制 | 适用场景（引自 `CompilationConfig.cudagraph_mode` 的 docstring） | 说明 |
|---|---|---|---|
| NONE | 不录图 | 调试；或 attention backend / 自定义算子完全不支持 CUDA Graph | 每一步都由 CPU 逐个发射 kernel，小 batch decode 下 launch 开销占比显著 |
| PIECEWISE | `torch.compile` 按 `splitting_ops`（默认是 attention 算子）把 forward 切成若干段，每段各录一张图，attention 在段间 eager 执行 | 通用；混合 batch 的默认策略 | 需要 `CompilationMode.VLLM_COMPILE` 且 `splitting_ops` 非空；一次 forward 要 replay N 段图 + N 次 eager attention |
| FULL | 整个 forward（含 attention）录成**一张图**，一次 replay | "小模型或短 prompt 负载可能有收益；很多 backend 不支持" | 要求 attention backend 支持 CUDA Graph 下的 prefill（形状必须能分桶）；对多数负载不如 FULL_AND_PIECEWISE |
| FULL_DECODE_ONLY | decode batch 走 FULL；混合 batch 不录图 | "适合 P/D 分离中的 decode 实例：prefill 不重要，可以省下 piecewise 图的显存" | 只录一套 decode 图，显存开销最小的"有图"方案 |
| FULL_AND_PIECEWISE | decode batch 走 FULL；prefill / 混合 batch 走 PIECEWISE | "对大多数模型最快，是默认值" | 常驻两套图（decode 各桶的 FULL 图 + piecewise 段图），显存开销最大 |

Table: cudagraph_mode 的几种模式

PIECEWISE 的"分段"落到一层 Transformer 上长什么样？`VllmBackend.split_graph()`（`vllm/compilation/backends.py`）拿到整个 forward 的 [FX 图](# "tip: torch.fx 的计算图：按执行顺序排好的一串节点，每个节点是一次算子调用，编译器在它上面做切分、匹配和替换")后，在每一个 `splitting_ops` 处切一刀（默认是 `_attention_ops` 里的 `vllm::unified_attention_with_output` 等，再加 KV 写入算子 `vllm::unified_kv_cache_update`：FlashAttention、FlashInfer 后端把 KV 写入拆成 attention 之前的一个单独算子，相邻的两个切图算子归入同一段），切出来的每一段交给 Inductor 编译并由 `CUDAGraphWrapper` 各录一张图；KV 写入和 attention 留在图外 eager 调用：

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

于是 80 层的模型一次 forward 要 replay 约 81 段图、eager 调用 80 次 attention（相邻两层之间没有 splitting_op，上一层的后半段与下一层的前半段是同一段）。绿色段内 kernel 之间没有 launch 气泡，橙色的 attention 因为形状不固定只能由 CPU 逐次发射——但它是一层里最"胖"的 kernel，launch 开销相对可以接受；这就是 PIECEWISE 在混合 batch 下的取舍。切口还有一个后果：融合 pass 在切开之后逐段运行，跨过切口的算子（RoPE 与 KV 写入、attention 与它输出的量化）没法融合，见[第四章第 4 节](#4-编译期融合开编译时由-pass-在图上换成融合-kernel)。FULL 模式则是把上图从头到尾（包括橙色的 attention）录成一张图，因此要求 attention backend 也能在固定形状下工作，这只对"每请求 1 个 token"的纯 decode batch 才容易满足。

澄清两个常见误解：

1. FULL 模式录的是**一张包含全部 kernel 的图**，replay 时 GPU 按图里记录的顺序执行这些 kernel——它减少的是 CPU 侧 launch 开销和 kernel 间的空隙，**不是**把 forward 融合成一个"超级 kernel"，每个 kernel 内部的执行时间一点没变。
2. CUDA Graph 与 `torch.compile` 是两个正交的轴：docstring 明说 "the cudagraph logic is generally orthogonal to the compilation logic"——PIECEWISE 依赖 piecewise 编译，但 FULL 图在不开编译时也能录。`CompilationConfig.mode`（`NONE / STOCK_TORCH_COMPILE / DYNAMO_TRACE_ONCE / VLLM_COMPILE`）管的是"要不要让 Inductor 生成融合 kernel"，`cudagraph_mode` 管的是"生成好的 kernel 序列要不要录成图"。

这组模式和[《PD 分离》](/prefill-decode-disaggregation.html)有一个自然的对应：Decode 实例里没有 prefill，全部 batch 都是"每请求一个 token"的规则形状，`FULL_DECODE_ONLY` 用最少的显存拿到全部收益（这正是 docstring 里点名的用法）；Prefill 实例里每个 batch 的形状都不一样，图的收益本来就小，`PIECEWISE` 甚至 `NONE` 都合理。

## 四、数据为什么搬不动？—— 压缩 HBM 流量

第二种浪费才是大头。GPU 的算力增长速度远快于显存带宽，于是绝大多数推理 kernel 的真实瓶颈都不是"算不完"，而是"数据喂不上"。

这一节的三种手段看起来毫不相干——换 Attention 实现、融合算子、挑后端——但它们优化的是**同一个量**：

> **HBM 流量 = 搬运次数 × 每次搬运的数据量。**

FlashAttention 和 Kernel Fusion 减少的是"搬运次数"（别让中间结果落地再读回来），下一章的量化减少的是"每次搬多少字节"。

### 1. FlashAttention

**1.1 vLLM的 Attention 后端与动态算子路由**

Attention 算子的硬件执行效率高度依赖于工作负载（Workload）形态、硬件架构及数据类型（dtype）。vLLM 在 vllm/v1/attention/backends/ 下集成了数十种 Attention 后端，并在 registry.py 中通过 Selector 机制，根据 Head Size、dtype、硬件算力以及运行时特征（Prefill / Decode / Mixed / MLA）进行动态算子路由（Kernel Selection）。

**核心后端与工业界典型的推荐基准（Benchmark Prefs）**：

* **FlashInfer (flashinfer.py)**：默认的通用全能型后端。得益于对 Ragged Batch、PagedAttention 以及 Prefill+Decode 混合批次的深度汇编级优化，在 Decode 及 Mixed 场景下吞吐领先。
* **FlashAttention (flash_attn.py)**：NVIDIA 生态的经典基准。在纯 Prefill 场景下对长 Query 具备极佳的矩阵乘法吞吐表现，并包含 flash_attn_diffkv 等衍生变体。
* **MLA 特化后端 (mla/)**：针对 DeepSeek 等模型的低秩 KV 压缩（MLA）进行算子融合与内存重排优化。包含 FlashInfer MLA、FlashMLA、CUTLASS MLA、Triton MLA 及 ROCm 架构下的 AITER Triton MLA。
* **Triton / FlexAttention (triton_attn.py, flex_attention.py)**：高可定制化后端。利用高级语言抽象，便于跨硬件平台快速移植、验证或进行非标的自定义 Mask/Attention 研发。
* **硬件特化与非标后端**：包含 AMD 生态的 ROCm 系列（rocm_attn.py 等）、CPU 降级后端，以及适配 Mamba、Linear Attention 等非 Transformer 架构的专用算子（Gated DeltaNet 见[本章第 2 节](#2-线性注意力层没有-nn-矩阵换成一条状态链)）。

**TIPS：** 业界没有绝对通用的默认后端，算子路由强绑定于具体的 vLLM 版本与底层硬件。在生产环境上线或变更 workload 形态（如从单轮 QA 转向超长多轮对话）前，必须基于目标硬件进行针对性的端到端压力测试（Profile & Benchmark）。

**1.2 FlashAttention：Tiling 与 Online-Softmax**

FlashAttention 是现代 LLM 推理的基石算子。它的核心思想是通过**分块计算（Tiling）**和 **Online Softmax**，让 N×N 的中间矩阵**根本不必在 HBM 里出现**。注意它优化的是**访存**，计算量（FLOPs）一分没少。


![Standard Attention 与 FlashAttention 的对照](/img/in-post/gpu-execution-kernels-and-graphs-standard-vs-flash.svg)

FlashAttention 内层循环做的事（完整推导见下面第 ③ 小节）：

```python title="FlashAttention 内层循环"
for each K_tile, V_tile:
    S_tile = Q_tile @ K_tileᵀ                 # SRAM 内计算
    m_new  = max(m_old, rowmax(S_tile))       # Online max
    P_tile = exp(S_tile - m_new)              # SRAM 内计算
    l_new  = exp(m_old - m_new) * l_old + rowsum(P_tile)
    O_acc  = rescale(O_acc) + P_tile @ V_tile # Online 累加
```

**说明：**

- 标准注意力会显式生成两个 N×N 大矩阵，显存和带宽压力都很大。
- FlashAttention 不保存完整中间矩阵，而是把计算拆成小块，在片上完成并立即复用。
- 它的目标不是减少 FLOPs，而是减少 HBM 读写。

**① 为什么 Standard Attention 会卡显存？**

Standard Attention的问题在于它把两个 N×N 的大矩阵实实在在地写进了 HBM：

![Standard Attention 的三次 HBM 读写](/img/in-post/gpu-execution-kernels-and-graphs-standard-attention-hbm.svg)

三步各自的代价：`Q·Kᵀ` 算出的 S 要写回 HBM 一次；softmax 要把 S 读回来，再把 P 写回去；`P·V` 又要把 P 读一次，最后把 O 写回去。O 只有 N×d，写一次就完了，真正要命的是 S、P 这两个 N×N。

总 HBM 访问 **O(N·d + N²)**，其中 N² 项的系数是 4（S 写、S 读、P 写、P 读）。更要命的是显存：N 到几千时，S、P 两个矩阵就能把显存占满。

**说明：**

- 问题不只是矩阵大，而是它们必须在 HBM 里“来回搬运”
- 当序列长度变大时，N² 级别的中间结果会迅速成为瓶颈
- 所以标准注意力的主要痛点是访存和显存，不是算力

**② FlashAttention 的 Tiling 思路**

FlashAttention 把 Q/K/V 切成 `Bq × Bk` 的小块，让中间结果**只在片上 SRAM 里出现，从不落回 HBM**（A100 每个 SM 的 L1/shared 合计 192 KB，可作 shared memory 的约 164 KB）：

![FlashAttention 的 Tiling：只在 SRAM 里出现](/img/in-post/gpu-execution-kernels-and-graphs-flash-tiling.svg)

| 驻留在 SRAM 的东西 | 形状 | 说明 |
|---|---|---|
| `Q_tile` | `[Bq, d]` | 从 HBM 加载 |
| `K_tile` / `V_tile` | `[Bk, d]` | 分块循环加载 |
| `S_tile` | `[Bq, Bk]` | **在 SRAM 中算完就用掉，不写回** |
| `O_acc` | `[Bq, d]` | 在线累加的输出 |
| `m, l` | `[Bq]` | softmax 的运行时统计量（行最大值、指数和） |

Table: FlashAttention 驻留 SRAM 的张量

**③ Online Softmax 是怎么“边算边归一化”的**

FlashAttention能够运转的关键在于**Online Softmax**，它让 softmax 不需要先看到整行就能开始累加。

softmax 看起来需要先知道一整行的最大值和总和，才能归一化。这似乎意味着必须先把完整的 S[N,N] 算出来。但 FlashAttention 用了 Online Softmax，允许它在分块过程中动态维护：

- m：当前最大值
- l：指数和
- O_acc：输出累加结果

当新块到来时，如果发现最大值变了，就把历史结果按比例重新缩放，再把新块的贡献加进去。
这样就能保证：**分块计算的结果，和一次性算完整 softmax 的结果严格等价。**

```python title="Online Softmax 的循环"
m, l, O_acc = -inf, 0, 0
for each K_tile, V_tile:                               # 沿 KV 方向循环
    S_tile = Q_tile @ K_tileᵀ                          # SRAM 内，不写回
    m_new  = max(m, rowmax(S_tile))                    # 滚动更新行最大值
    P_tile = exp(S_tile - m_new)                       # SRAM 内
    l      = exp(m - m_new) * l + rowsum(P_tile)       # 修正旧的指数和
    O_acc  = exp(m - m_new) * O_acc + P_tile @ V_tile  # 同一个系数修正旧的累加结果
    m      = m_new
O = O_acc / l                                          # 整个循环结束才做这一次除法
```

每来一个新块，就用 `exp(m_old - m_new)` 把此前累加的结果**追溯性地缩放一次**，因此它与"先看完整行再 softmax"在数学上**严格等价**，不是近似。注意归一化的除法被推迟到了循环之外——这是它能一边扫一边累加的前提。

**④ FlashAttention 到底省了什么？**

FlashAttention 的收益主要体现在两方面：

**显存：O(N²) → O(N)**
标准 Attention 需要显式保存 S[N,N] 和 P[N,N]，所以额外显存是 O(N²)。
FlashAttention 只保存当前 tile 和少量统计量，因此额外显存降到 O(N) 级别。

**访存（带宽）：O(N²) → O(N²d²/M)**
标准 Attention 里，中间矩阵要在 HBM 里反复读写。
FlashAttention 把大部分中间计算压到片上内存完成，显著降低 HBM 访问压力。

但是，FlashAttention 并没有把 HBM 访问从 O(N²) 降到 O(N·d)。论文给出的 IO 复杂度是 **O(N²d²/M)**（`M` 为可用 SRAM 大小）——**N² 这一项消不掉**，因为循环要沿一个方向走 `N/B` 次，每一次都得把另一侧的 tile 重新从 HBM 过一遍。它真正做的是把 N² 项的**系数**从 4 压到 `d²/M` 量级。

**计算复杂度并没有任何改变**
FlashAttention 并没有把注意力从 O(N²) 变成 O(N)。
它优化的是 IO 和显存占用，不是注意力本身的二次结构。

**对比 & 总结**

| 特性 | Standard Attention | FlashAttention |
|------|-------------------|----------------|
| HBM 访问 | O(N·d + N²) | **O(N²d²/M)** |
| 额外显存 | **O(N²)**（必须物化 S、P） | **O(N)**（只留 `m`、`l`） |
| 最大序列长度 | 受 N² 显存约束 | 不再受 N² 显存约束 |
| IO 效率 | 低（中间矩阵 HBM 往返） | 高（tile 在 SRAM 内复用） |
| 实现复杂度 | 简单 | 高（需要手写 CUDA kernel） |

Table: Standard Attention 与 FlashAttention 的对比

**FlashAttention 在显存上是渐进式的胜利（O(N²) → O(N)，这条无条件成立），在带宽上拿到的是一个常数倍的胜利**——倍数约为 `M/d²`，`d` 越小、SRAM 越大越划算。实测 2~4× 的加速也不只来自访存量本身，还来自少了一趟独立的 softmax kernel、以及不再被 N² 显存卡住 batch。

**⑤ 训练和推理中的差异**

- **训练时**，反向传播需要依赖注意力计算中的一些中间信息。  
  但 FlashAttention 为了节省显存，不会把完整的 `S` 和 `P` 中间矩阵保存下来。  
  因此在反向阶段，通常需要通过**重算（recompute）**来恢复这些信息，再继续求梯度。  
  也就是说，训练阶段的核心特点是 **“用计算换显存”**。

- **推理时**，模型只需要做前向计算，不需要反向传播。  
  这意味着中间结果不必长期保留，也不会带来额外的重算代价。  
  所以 FlashAttention 在推理阶段通常表现为**纯收益**：既降低显存占用，又减少访存压力。

**⑥ Serving 场景下的 Decode 优化：从 FlashAttention 到 Flash-Decoding**

在 Serving 场景里，FlashAttention 的收益不只取决于计算复杂度，更取决于**GPU 是否能被有效填满**。它的核心优势来自 query 方向上有足够多的行可以切块复用；但在 **Decode** 阶段，`query_len = 1`，因此 `Bq` 只能取 1，query 方向根本切不动。此时 kernel 会退化成对一长串历史 KV 的单行扫描，SM 大量空转，原本依赖 tiling 的效率优势也会明显减弱。

Decode 侧的办法不是继续沿 query 切，而是**把切分方向换到 KV 维度**：通过 **split-K / Flash-Decoding**，让多个 SM 各自处理一段历史 KV，先得到局部的注意力结果，再使用和 FlashAttention 完全一致的 `m`、`l` 在线 rescale 规则把这些局部结果合并起来。vLLM 中的 FlashInfer / paged decode kernel 走的就是这条路线，这也是上一节的 selector 需要根据 workload 形态做分派的原因。

**“分块计算 + 在线累加”** 其实是同一个数学技巧在不同硬件层级上的重复出现，只是切分边界不同：

| 切分位置 | 沿什么方向切 | 方案 | 
|---|---|---|
| SRAM ↔ HBM | query | FlashAttention | 
| SM ↔ SM | KV | Flash-Decoding / split-KV |
| GPU ↔ GPU | 序列 | Ring Attention | 

Table: 分块计算 + 在线累加在不同层级的重现

因此，在 Serving 场景中，FlashAttention 的关键不再只是“能不能把 attention 算得更省”，而是“在当前 workload 形态下，应该沿哪一维切块、在哪一层级做合并”。这也是为什么 Prefill、Decode、跨 GPU 长序列分别对应 FlashAttention、Flash-Decoding 和 Ring Attention。

**⑦ 版本演进与优化方向**

FlashAttention 后续版本主要是在同一套数学核心上继续做工程优化，而不是改变算法本质。

- **FlashAttention-2**
重点提升了 GPU 并行效率，把并行维度进一步扩展到序列方向，同时减少了非矩阵乘法指令的开销。

- **FlashAttention-3**
针对 Hopper 架构做了更进一步的优化，引入了 warp specialization，并支持 FP8 等更高效的低精度计算。

不过，无论是最初版本还是后续版本，FlashAttention 的核心思想都没有变：
**通过分块计算（Tiling）和在线归一化（Online Softmax），在保持结果等价的前提下，大幅降低注意力计算的显存和访存开销。**

### 2. 线性注意力层：没有 N×N 矩阵，换成一条状态链

> **Qwen3-Next 的 48 层里有 36 层不是 softmax attention。这些层在 vLLM 里走哪套 kernel，prefill 和 decode 为什么用的不是同一个？[^q2]**

上一节的后端算的都是 softmax attention。Qwen3-Next、Qwen3.5 这类混合模型的大部分层是 Gated DeltaNet（GDN，线性注意力的一种），它们不经过上一节的 selector，有自己的一套：

| 对象 | 位置 |
|---|---|
| 层 | `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` → `QwenGatedDeltaNetAttention` |
| attention metadata | `vllm/v1/attention/backends/gdn_attn.py` → `GDNAttentionBackend`（后端名 `GDN_ATTN`） |
| 状态 | [《KV Cache》](/kv-cache-memory-core.html)里的 `MambaSpec`：每个请求一份定长状态，不按 token 存 |
| kernel | `vllm/third_party/flash_linear_attention/ops/`：随 vLLM 源码分发的 flash-linear-attention（FLA）Triton 算子 |

Table: GDN 层在 vLLM 中的位置

Kimi Linear 的 KDA 层（同目录的 `kimi_gdn_linear_attn.py`）继承同一个基类 `GatedDeltaNetAttention`，分派结构相同，算子换成 `chunk_kda_with_fused_gate` 与 `fused_recurrent_kda`。下面以 Qwen3-Next 为例。

**2.1 一层存什么、一个 token 算什么**

Full attention 每层为每个 token 存一份 K、V。GDN 每层为每个请求只存两样东西，形状由 `MambaStateShapeCalculator.gated_delta_net_state_shape()` 给出：

| 状态 | 大小（Qwen3-Next，TP = 1，不开投机解码） | 内容 |
|---|---|---|
| 递归状态 `ssm_state` | `(32, 128, 128)`：32 个 value 头，每头一个 `head_v_dim × head_k_dim` 的矩阵 | 这个请求到目前为止的全部历史 |
| 卷积状态 `conv_state` | 8192 维 × 3 个 token | 层内有一个宽度为 4 的因果卷积，要用到前 3 个 token 的输入 |

Table: GDN 层的每请求状态

递归状态共 524,288 个元素，与上下文长度无关。一个 token 进来，每个头做四步。下面是 `fused_recurrent_gated_delta_rule_fwd_kernel` 循环体去掉指针运算后的样子，`S` 是这个头的状态矩阵：

```python title="GDN 递归形式：一个 token 的更新"
# !ref gdn-decay
S = S * exp(g_t)
# !ref gdn-delta
u = beta_t * (v_t - S @ k_t)
# !ref gdn-write
S = S + outer(u, k_t)
# !ref gdn-read
o_t = S @ (q_t * scale)
```

1. [遗忘](#gdn-decay)：`g_t` 是当前 token 算出的 log 衰减（`g = -exp(A_log) * softplus(a + dt_bias)`，不大于 0），整个状态乘一个 0 到 1 之间的数。
2. [读旧值、算差额](#gdn-delta)：`S @ k_t` 是状态里 `k_t` 这个方向上已经存着的 value。要写入的 `u` 是「新值减旧值」的 `beta_t` 倍（`beta = sigmoid(b)`），不是 `v_t` 本身。这一步叫 delta rule。
3. [写入](#gdn-write)：一次秩 1 更新。
4. [读出](#gdn-read)：`scale = head_k_dim ** -0.5`；`q`、`k` 先做 L2 归一化。

四步都是 128 × 128 矩阵上的逐元素运算和向量点积。decode 每个请求每步只有 1 个 token，这样算正合适：读写一份状态，成本与上下文长度无关；full attention 的 decode 要按 block table 读回全部历史 token 的 KV。

prefill 不能这样算。开头例子里 2050 token 的 prompt 要把这个循环串行执行 2050 次，每次只动一个 128 × 128 的矩阵，没有矩阵乘，Tensor Core 用不上，并行度只剩「请求数 × 头数」。

**2.2 分块形式：块内算小矩阵，块间传状态**

先去掉遗忘和 delta rule，只留加法：`S = S + outer(v_t, k_t)`，`o_t = S @ q_t`。取 4 个 token，`k`、`q` 是二维向量，`v` 是标量：

| token | `k` | `v` | `q` |
|---:|---|---:|---|
| 1 | (1, 0) | 2 | (1, 0) |
| 2 | (0, 1) | 3 | (1, 1) |
| 3 | (1, 1) | 1 | (0, 1) |
| 4 | (1, 0) | 4 | (1, 1) |

Table: 手算例使用的 4 个 token

![线性注意力的递归、并行、分块三种算法](/img/in-post/long-context-cost-linear-attention-three-forms.svg)

- **左：递归。** 状态从 (0, 0) 走 4 步到 (7, 4)，每步读出一个输出，得 2、5、4、11。
- **中：并行。** 把递归展开，$$o_t = \sum_{j \le t} (q_t^\top k_j)\,v_j$$，也就是下三角矩阵 $$\operatorname{tril}(QK^\top)$$ 乘 $$V$$。一次矩阵乘就得到同样的 4 个输出，但矩阵是 N × N——这是去掉了 softmax 的 full attention，算量回到 $$O(N^2)$$。
- **右：分块，块长 2。** 两个块各算一个 2 × 2 的块内下三角。块 2 对块 1 的全部依赖（左下角的 2 × 2 矩形）不逐项算，只读块 1 结束时的状态 (2, 3)：块间项 (3, 5) 加块内项 (1, 6)，得 (4, 11)。

所以分块形式是「块内的小矩阵乘」加「块间的一条状态链」。FLA 的 GDN 算子块长固定为 64（`ops/utils.py` 里的 `FLA_CHUNK_SIZE = 64`）：2050 token 是 $$\lceil 2050 / 64 \rceil = 33$$ 块，串行 33 步而不是 2050 步，每一步都是 64 行的矩阵乘。

**2.3 六个 kernel：五个按块并行，一个沿块串行**

加回 delta rule 后，块内多了一层依赖：写入的 `u` 依赖写入前的状态，同一块里前面 token 的写入会改变后面 token 读到的旧值。把它展开，一个块里 64 个 `u` 满足一个下三角方程组：

$$
(I + A)\,U = \operatorname{diag}(\beta)\,V - \operatorname{diag}(\beta\gamma)\,K S_0^\top,
\qquad A_{ij} = \beta_i\,\frac{\gamma_i}{\gamma_j}\,(k_i^\top k_j)\quad (i > j)
$$

其中 $$S_0$$ 是这一块开始时的状态，$$\gamma_i$$ 是块内前 $$i$$ 个 token 的累计衰减，$$A$$ 是 64 × 64 的严格下三角矩阵。所以块内要先算 $$A$$，再求 $$(I + A)^{-1}$$，才能一次得到整块的 `u`。`chunk_gated_delta_rule_fwd()`（`ops/chunk.py`）依次调六个 Triton kernel：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：chunk_gated_delta_rule_fwd 的六个 kernel
flowchart TB
    IN["<b>输入</b><br/>• q、k、v、g、beta<br/>• 2050 token = 33 块"]
    K1["<b>① chunk_local_cumsum</b><br/>块内对 g 求前缀和，得到累计衰减"]
    K2["<b>② chunk_scaled_dot_kkt_fwd</b><br/>每块算一个 64 × 64 的严格下三角 A"]
    K3["<b>③ solve_tril</b><br/>每块求 I + A 的逆"]
    K4["<b>④ recompute_w_u_fwd</b><br/>逆矩阵分别乘 k、v，得到 w、u"]
    K5["<b>⑤ chunk_gated_delta_rule_fwd_h</b><br/>• 沿块串行 33 步<br/>• 记下每块起点的状态，再推进到块末"]
    K6["<b>⑥ chunk_fwd_o</b><br/>每块的输出 = 起点状态的贡献 + 块内 64 × 64 的贡献"]
    OUT["<b>结果</b><br/>• 输出 o<br/>• 末状态写回 ssm_state"]
    IN --> K1 --> K2 --> K3 --> K4 --> K5 --> K6 --> OUT
    classDef par fill:#dbeafe,stroke:#1e3a8a,color:#111827
    classDef ser fill:#fde2c4,stroke:#9a3412,color:#111827
    class K1,K2,K3,K4,K6 par
    class K5 ser
```

蓝色的五个 kernel 把 33 个块同时铺开，橙色的 ⑤ 是唯一有跨块依赖的：

| kernel | Triton grid | 做什么 |
|---|---|---|
| ① `chunk_local_cumsum` | `(NT, B * H)`：块 × 头 | 块内对 log 衰减 `g` 求前缀和 |
| ② `chunk_scaled_dot_kkt_fwd` | `(NT, B * H)` | 用 `tl.dot` 算出 $$\beta K K^\top$$，乘上衰减，保留严格下三角 |
| ③ `solve_tril` | `(NT, B * H)` | 求 $$(I + A)^{-1}$$：64 × 64 拆成 16 × 16 的小块分别求逆再合并（`merge_16x16_to_64x64_inverse_kernel`） |
| ④ `recompute_w_u_fwd` | `(NT, B * H)` | $$w = (I + A)^{-1}\operatorname{diag}(\beta\gamma)K$$，$$u = (I + A)^{-1}\operatorname{diag}(\beta)V$$ |
| ⑤ `chunk_gated_delta_rule_fwd_h` | `(V / BV, N * H)`：没有「块」这一维 | 每个（请求，头）一条链，`for i_t in range(NT)`：<br/>把当前状态存进 `h[i_t]`<br/>`v_new = u - w @ S.T`<br/>状态乘整块的衰减，再加上 `k.T @ v_new` |
| ⑥ `chunk_fwd_o` | `(V / BV, NT, B * H)` | 每块：`q @ h[i_t].T` 加上块内下三角 $$\operatorname{tril}(QK^\top)$$ 乘 `v_new` |

Table: 分块算子的六个 kernel（NT = 块数，B * H = 请求 × 头）

⑤ 把每块起点的状态都存进了 `h`（形状 `[B, NT, H, V, K]`），⑥ 才能按块并行。这是分块形式的访存代价：2050 token 的 prompt 要临时存 33 × 32 个 128 × 128 的矩阵，BF16 下约 33 MiB，摊到每个 token 是 16 KiB，只在这一次 forward 内存在。

与上一节的 FlashAttention 对照：

| 对比项 | FlashAttention | GDN 分块算子 |
|---|---|---|
| 中间矩阵 | N × N 的分数矩阵，分 tile 算，不落 HBM | 每块 64 × 64，块与块之间不算 |
| 历史怎么进来 | 逐 tile 读回全部历史 K、V | 只读块起点的一个状态矩阵 |
| 归一化 | online softmax，维护 `m`、`l` 两个累加量 | 没有 softmax，只有衰减因子的块内前缀和 |
| 算量随序列长度 | $$O(N^2)$$ | $$O(N)$$ |
| tile / 块之间的依赖 | 只靠累加合并，可以任意顺序、任意并行 | 一条状态链，必须按顺序走 N / 64 步 |
| decode 一步 | 读 s 个 token 的 KV | 读写一份状态，与 s 无关 |

Table: FlashAttention 与 GDN 分块算子的对照

两者都把长序列切成小块、让每块落进一次矩阵乘，但切的目的不同。FlashAttention 的算量没有变，分块只为了让 N × N 的中间量不落 HBM；GDN 的块间矩形根本不算，换成一个状态，代价是多了一条不能并行的链。

**2.4 分派：prefill 走分块，decode 走递归**

`GDNAttentionMetadataBuilder.build()` 用 `split_decodes_and_prefills(m, decode_threshold=1)` 把本步的请求分成两类：本步只推进 1 个 token 的是 decode，其余是 prefill。`QwenGatedDeltaNetAttention._forward_core()` 再按 batch 的组成选算子：

| 本步 batch 的组成 | 更新递归状态的算子 | 说明 |
|---|---|---|
| 只有 decode | `fused_recurrent_gated_delta_rule_packed_decode` | `_forward_core_decode_non_spec()` 快路径，由 `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` 控制，默认开<br/>直接读卷积输出的打包张量，状态原地更新 |
| 只有 prefill | `chunk_gated_delta_rule` | 2.3 的分块算子 |
| prefill 与 decode 混在一步 | decode 部分用 `fused_sigmoid_gating_delta_rule_update`<br/>prefill 部分用 `chunk_gated_delta_rule` | batch 里 decode 排在前面，按 `num_decode_tokens` 切开分别算，输出再拼回原顺序 |
| 有投机解码的请求 | `fused_sigmoid_gating_delta_rule_update` | 一步验证 1 + K 个位置，见 2.6 |

Table: GDN 层按 batch 组成选择算子

`chunk_gated_delta_rule` 本身还有三种实现，由 `_resolve_gdn_prefill_backend()` 在启动时选定，命令行参数是 `--gdn-prefill-backend`，默认 `auto`：

| 平台 | prefill 用的实现 |
|---|---|
| CUDA，Hopper（SM90，如 H100） | FlashInfer 的 `flashinfer.gdn_prefill.chunk_gated_delta_rule`，首次运行要 JIT 编译 |
| CUDA，Blackwell（SM10.x），且 `linear_key_head_dim == 128`、CUDA runtime ≥ 13 | 默认 FlashInfer；显式指定 `cutedsl` 时用仓库内的 CuTe DSL 实现（`mamba/ops/gdn_chunk_cutedsl/`） |
| 其他 CUDA 架构与非 CUDA 平台 | Triton / FLA，即 2.3 的六个 kernel |

Table: GDN prefill 分块算子的三种实现

三种实现的入口参数相同（`q`、`k`、`v`、`g`、`beta`、`initial_state`、`cu_seqlens`），统一包在 `ChunkGatedDeltaRule` 这个 `CustomOp` 里，启动日志会打印 「Using … GDN prefill kernel」。decode 侧在 CUDA 上始终是 FLA 的 Triton 递归 kernel。ROCm 另有一条 AITER 路径（`forward_hip()` → `_forward_core_rocm()`）。

**2.5 状态读写：两层「分块」各管各的**

递归状态和卷积状态放在层的 `self.kv_cache = (conv_state, ssm_state)` 里，按块号索引。一个请求用哪一格，由它 block table 的第 0 列给出（`non_spec_state_indices_tensor = block_table_tensor[:, 0]`）：

1. prefill 开始前读入：`initial_state = ssm_state[prefill_state_indices]`。`has_initial_state = context_lens > 0`，第一次被调度的请求这一项为假，状态清零。
2. prefill 结束后写回：`ssm_state[prefill_state_indices] = last_recurrent_state`。
3. decode 在 kernel 里原地读写（`inplace_final_state=True`）。

于是一个长 prompt 身上有两层分块：

| 对比项 | 调度器的 chunked prefill | kernel 内的分块 |
|---|---|---|
| 块多大 | 由每步的 token 预算决定，一步可以是几千 token | 固定 64 |
| 块之间怎么接 | 跨调度步：上一步写回 `ssm_state`，下一步 `has_initial_state` 为真，读回来当 `initial_state` | 同一次 forward 内：kernel ⑤ 的循环 |
| 为了什么 | 不让一个长 prefill 独占 GPU（[《Scheduler》](/scheduler-batch-and-fairness.html)） | 把串行步数降到 1/64，块内用上矩阵乘 |

Table: 调度器的 chunked prefill 与 kernel 内分块的区别

Full attention 的 chunked prefill 续算时，要读回前面各步写进 KV 块的全部 token。GDN 续算只需要那一份状态，不回读任何历史 token。

**2.6 与 CUDA Graph、Triton 编译、投机解码的交互**

**1、核心是一个自定义算子，FULL 图只覆盖 decode。** `forward_cuda()` 分三段：输入投影，`torch.ops.vllm.qwen_gdn_attention_core`（因果卷积加递归状态更新），`RMSNormGated` 与输出投影。中间一段用 `direct_register_custom_op` 注册，`vllm::qwen_gdn_attention_core` 列在 `CompilationConfig._attention_ops` 里，和 `unified_attention_with_output` 一样是 PIECEWISE 图的切分点。Builder 声明 `_cudagraph_support = AttentionCGSupport.UNIFORM_BATCH`，`build_for_cudagraph_capture()` 只接受纯 decode 的 batch：prefill 的块数随 prompt 长度变，进不了 FULL 图。

**2、分块用的索引表在 CPU 上算。** 一个 batch 里各请求长度不同，kernel 需要一张「第几块属于哪个请求、是它的第几块」的表（`prepare_chunk_indices()`、`prepare_chunk_offsets()`）。Builder 用 `query_start_loc_cpu` 在 CPU 上把表算好，再 `async_tensor_h2d` 异步拷到 GPU，源码注释写明这是为了避免一次 GPU 到 CPU 的同步。这与第二章「一步只有一个同步点」是同一个约束。

**3、Triton autotune 必须在显存被占满之前跑完。** 六个分块 kernel 都带 `@triton.autotune`，以 ② 为例是 `BK`、`num_warps`、`num_stages` 各三个取值共 27 组配置，第一次调用时逐组试跑，挑最快的。vLLM 在启动时的 profile run 之后，会把剩余显存几乎全部分给 KV cache；autotune 如果拖到第一个真实请求才触发，试跑时会 OOM。所以 `_warmup_prefill_kernels()` 在 profile run 里（这时 `attn_metadata` 为 `None`）用 64 个 token 的假输入把 prefill 路径跑一遍。autotune 的结果全局缓存，只有第一个 GDN 层付这笔开销。

**4、投机解码：状态不能回滚，只能多存几份。** Full attention 拒绝 draft 时只要 `num_computed_tokens -= num_rejected`（[第六章](#4-调度器与-kvdraft-进预算预留-lookahead-槽位按接受数回滚)）：KV 按 token 存，后面的槽位作废即可。递归状态吃进 K 个 draft 之后，没有办法从里面减掉其中几个。GDN 的做法是每个请求留 `num_spec + 1` 个状态槽（`spec_state_indices_tensor = block_table_tensor[:, : num_spec + 1]`，卷积状态同样加宽 `num_spec`）：

1. 验证这一步，kernel 每算完一个位置，就把当时的状态存进对应的槽。
2. 下一步从第 `num_accepted_tokens - 1` 号槽读初始状态，也就是最后一个被接受的位置算完之后的状态。

这一步里的普通 decode 请求被归入 prefill，由分块 kernel 当作长度为 1 的序列处理，因为 `num_decodes` 与 `num_spec_decodes` 在实现里不能同时非零。

<details markdown="1">
<summary><b>📂 本节源码导航</b></summary>

| 内容 | 位置 |
|---|---|
| GDN 层：投影、卷积、分派 | `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` → `QwenGatedDeltaNetAttention.forward_cuda()`、`_forward_core()`、`_forward_core_decode_non_spec()` |
| prefill 实现的选择与包装 | 同文件 → `_resolve_gdn_prefill_backend()`、`ChunkGatedDeltaRule` |
| prefill kernel 预热 | 同文件 → `_warmup_prefill_kernels()` |
| decode / prefill / 投机的划分，索引表 | `vllm/v1/attention/backends/gdn_attn.py` → `GDNAttentionMetadataBuilder.build()`、`build_for_cudagraph_capture()` |
| 状态形状 | `vllm/model_executor/layers/mamba/mamba_utils.py` → `MambaStateShapeCalculator.gated_delta_net_state_shape()` |
| 分块算子入口 | `vllm/third_party/flash_linear_attention/ops/chunk.py` → `chunk_gated_delta_rule_fwd()` |
| 六个分块 kernel | 同目录 `cumsum.py`、`chunk_scaled_dot_kkt.py`、`solve_tril.py`、`wy_fast.py`、`chunk_delta_h.py`、`chunk_o.py` |
| 递归 kernel | 同目录 `fused_recurrent.py`、`fused_sigmoid_gating.py` |
| 块长与索引表 | 同目录 `utils.py` → `FLA_CHUNK_SIZE`；`index.py` → `prepare_chunk_indices()`、`prepare_chunk_offsets()` |
| 切图算子列表 | `vllm/config/compilation.py` → `CompilationConfig._attention_ops` |

Table: 线性注意力层源码导航

</details>

### 3. Kernel Fusion

Kernel Fusion 的核心目标，是**把原本多个相邻的算子合并到一个 kernel 里执行**，从而减少中间结果的读写开销，降低 kernel launch 次数，并提升整体吞吐效率。对于大模型推理而言，很多算子本身的计算量并不大，但它们之间频繁地在 HBM 中读写中间 tensor，会让性能很快受限于显存带宽而不是算力。因此，Kernel Fusion 本质上是在做一件和 FlashAttention 非常相似的事情：**尽量让中间结果不落到 HBM，而是在片上完成连续计算。**

**3.1 Kernel Fusion 的动机与收益**

在传统的未融合实现中，一个算子链通常会被拆成多个独立 kernel。例如以 `RMSNorm → RoPE → Residual` 为例：

| | 未融合（3 个独立 kernel） | 融合后（1 个 kernel） |
|---|---|---|
| 执行 | RMSNorm 读 x 写 temp₁ → RoPE 读 temp₁ 写 temp₂ → Residual 读 temp₂ 写 out | 读 x 一次 → norm → RoPE → 加 residual → 写 out 一次 |
| HBM 访问 | **6 次**（3 读 + 3 写） | **2 次**（1 读 + 1 写） |
| 中间 tensor | 2 个 | **0 个** |
| kernel launch | 3 次 | 1 次 |

Table: 未融合与融合后的 RMSNorm → RoPE → Residual

未融合版本的问题并不只是“多了几个算子”，而是每个算子之间都要把中间结果写回 HBM，再从 HBM 读出来继续处理。这种反复搬运数据的方式，会显著放大显存带宽压力。相比之下，融合后的 kernel 直接在一次执行过程中完成多个连续操作，只在最开始读取输入、最后写出结果，中间过程尽量留在寄存器或共享内存中，从而大幅减少内存访问。

Kernel Fusion优化带来的收益主要有三类：

1. **减少 HBM 访问**
中间 tensor 不再频繁写回显存，显著降低带宽开销。
2. **减少 kernel launch 开销**
多个小 kernel 合并成一个后，可以减少 launch 次数和调度开销。
3. **提升整体吞吐效率**
对推理场景来说，尤其是 decode 阶段，很多算子都偏轻量，launch 和访存的开销占比很高，融合后的收益往往非常明显。

注意这个收益的来源和 FlashAttention 完全一致——**都是不让中间结果去 HBM 兜一圈**，只不过 FlashAttention 作用在一个算子内部，Kernel Fusion 作用在多个算子之间。

**3.2 vLLM 中的 Kernel Fusion 实践**

在 vLLM 中，Kernel Fusion 已经被广泛用于推理链路的多个环节，尤其集中在 `csrc/libtorch_stable/` 下的 CUDA 实现中，目标就是尽可能把高频、低算力密度但高访存代价的操作合并执行。比较典型的例子：

| 融合算子 | 涉及操作 | 实现位置 | 收益 |
|----------|---------|---------|------|
| Fused Add + RMSNorm | 残差加 + RMSNorm，一次读写 | `fused_add_rms_norm`（`csrc/libtorch_stable/layernorm_kernels.cu`） | 省掉残差和的一次落地与回读 |
| RMSNorm + 静态 FP8 量化 | 归一化后直接写出 FP8 | `rms_norm_static_fp8_quant` / `fused_add_rms_norm_static_fp8_quant`（`layernorm_quant_kernels.cu`，该文件只支持 static scale） | 归一化输出不以 BF16 落地 |
| RMSNorm + 动态 per-token 量化 | 归一化 + 求每行 scale + 量化 | `rms_norm_dynamic_per_token_quant`（`csrc/libtorch_stable/quantization/fused_kernels/`） | 同上，且省掉单独求 scale 的一遍读 |
| RoPE | 对 Q、K 就地旋转 | `rotary_embedding`（`pos_encoding_kernels.cu`） | 一个 kernel 同时处理 Q 和 K，不生成中间 tensor |
| 合并 QKV 投影 | Q/K/V 三个权重拼成一个矩阵 | `QKVParallelLinear`（`vllm/model_executor/layers/linear.py`），底层一次 GEMM | 1 次 GEMM 替代 3 次，输入只读一遍 |
| 合并 Gate/Up 投影 + 激活 | gate_proj 与 up_proj 拼成一个 GEMM，再用一个 kernel 完成 `SiLU(gate) * up` | `MergedColumnParallelLinear` + `SiluAndMul`（`activation.py`，kernel 在 `csrc/libtorch_stable/activation_kernels.cu`） | GEMM 减半次数；激活与逐元素乘不分两趟 |
| Attention | `softmax(QKᵀ/√d)·V` 全程留在 SRAM，直接从 paged KV Cache 读 | FlashAttention / FlashInfer / Triton 后端 | 本节主角：中间的 N×N 矩阵不落 HBM |
| KV Cache 写入（MLA） | RoPE + 拼接 + 写 cache + 可选 FP8 转换 | `concat_and_cache_mla_rope_fused`（`cache_kernels_fused.cu`） | MLA 专用；普通模型的写入是 `reshape_and_cache_flash`（`cache_kernels.cu`），只做写入 |
| 采样中的重算子 | repetition penalty；per-row top-k | `apply_repetition_penalties_`、`top_k_per_row_*`（`sampler.cu`） | 只是采样流水线中的两个 kernel；完整流程（temperature → top-k/top-p → 采样 → logprobs）在 `vllm/v1/sample/sampler.py` 里是多阶段 PyTorch 代码，**不是**一个融合 kernel |

Table: vLLM 里的融合算子

这些融合算子覆盖了推理过程中的几个关键环节：

* 归一化阶段：如 RMSNorm 与 Residual 的融合，减少前后张量搬运；
* 位置编码阶段：如 RoPE 与维度重排的融合，避免生成临时 tensor；
* 线性投影阶段：如 QKV 合并计算，减少重复访存和 launch；
* 注意力阶段：如 FlashAttention，将 softmax 和矩阵乘法尽量做成一个高效流程；
* 采样阶段：如 top-k/top-p/temperature 一体化，减少生成端的额外开销；
* 缓存阶段：如 KV Cache 写入与量化融合，降低显存占用并提高写入效率。

vLLM 的融合并不局限于某一个单点优化，而是围绕整个推理链路进行系统性的改造。其思路是：凡是存在“中间结果写回 HBM 再继续处理”的地方，都尽量尝试融合。

### 4. 编译期融合：开编译时由 pass 在图上换成融合 kernel

> **上一节表里的融合 kernel 是模型文件直接调起来的；默认开编译时，模型文件里写的是不融合的参考实现，融合又是谁做的、在哪一步做的？[^q3]**

上一节的融合 kernel 都是手写的：`RMSNorm(x, residual)` 在不开编译时直接落到 `_C.fused_add_rms_norm`。默认配置（优化级别 O2，`CompilationMode.VLLM_COMPILE`）走的是另一条路：模型 forward 被 [Dynamo](# "tip: torch.compile 的前端：执行 Python 字节码时把张量操作录成 FX 图") 追踪成一张 FX 图，按[第三章](#2-cuda-graph静态执行图捕获与重放)的 `splitting_ops` 切成若干段，每段交给 PyTorch 的编译器 Inductor。Inductor 自己会把相邻的逐元素、规约算子生成一个 Triton kernel；vLLM 在 Inductor 的 post-grad 阶段再插一组自己的 pass，处理 Inductor 融不了的组合。下面按「图里是什么算子 → pass 按什么顺序跑 → 一个 pass 怎么匹配替换 → 默认开哪些 → 和 CUDA Graph 的切口什么关系」走一遍，例子仍是 Llama-3-70B、8×H100、TP=8。

**4.1 开编译时，图里的算子是参考实现**

vLLM 的 RMSNorm、SiluAndMul、QuantFP8、RotaryEmbedding 等层都是 `CustomOp`：每个层有一个 `forward_native`（纯 PyTorch 写的参考实现）和按平台的 `forward_cuda` 等实现，用哪一个由 `CompilationConfig.custom_ops` 决定。RMSNorm 的参考实现又调用 vLLM IR 算子 `ir.ops.fused_add_rms_norm`，这个算子有 `native`（参考实现本身）、`vllm_c`（`_C.fused_add_rms_norm`）等几个实现，按优先级表选。这两层分派的机制是[《模型适配》第四章](/model-adaptation-architecture.html#3-custom-op将性能关键路径下沉为标准算子)的内容；这里只看它们的默认值怎样随「开不开编译」翻转：

| | 不开编译（`--enforce-eager` 或 `-O0`） | 开编译（默认 O2） |
|---|---|---|
| `custom_ops` 的基调 | `all`：全部 CustomOp 走平台实现 | `none`：全部走 `forward_native` |
| RMSNorm 的 IR 优先级（CUDA） | `["vllm_c", "native"]` | `["native"]` |
| 加残差 + RMSNorm 最后变成 | 一个手写 kernel `_C.fused_add_rms_norm` | 图里一个 `vllm_ir.fused_add_rms_norm` 节点，lowering 成 PyTorch 原语，再和前后的逐元素算子一起由 Inductor 生成 Triton kernel |

Table: 开不开编译时 RMSNorm 的默认路径（vLLM v0.27.1，CUDA）

**说明**：

- `custom_ops` 的默认值在 `VllmConfig.__post_init__` 里定：用户没写 `all` / `none` 时，`backend == "inductor"` 且 `mode != NONE` 就补一个 `none`，否则补 `all`。`--enforce-eager` 把 `mode` 设成 `NONE`，于是得到 `all`；
- 单个算子用 `+名字` / `-名字` 覆盖基调，例如 `--compilation-config '{"custom_ops": ["none", "+rms_norm"]}'` 只打开 RMSNorm 的平台实现；
- 优先级表的默认值来自 `CudaPlatform.get_default_ir_op_priority()`，源码注释写的是「Native used by default when compiling, use vllm_c kernels where available when no codegen」。

**开编译时默认走参考实现，是为了让编译器拿到能融合的原语。** 手写的 `_C.fused_add_rms_norm` 对 Inductor 是一个看不进去的外部调用，它前后的逐元素算子没法和它合进一个 kernel；原语则可以，换一种量化方式、后面多一个逐元素操作，Inductor 都照样融。

参考实现也有 Inductor 融不了的地方，vLLM 的融合 pass 就补在这里。它们处理三类组合：

1. **一边是手写算子**：例如权重按块量化的 FP8 模型，vLLM 会自动在 `custom_ops` 里加 `+quant_fp8`（H100 上手写的分组量化 kernel 比 Inductor 生成的快），量化于是成了不透明的 `_C.per_token_group_fp8_quant`，只能由 pass 把「RMSNorm + 量化」整段换成手写的 `_C.rms_norm_per_block_quant`；
2. **一边是通信**：all-reduce 是集合通信，Inductor 不会把它和 RMSNorm 合成一个 kernel；
3. **一边是引擎私有的状态**：KV cache 的分页布局只有 vLLM 自己知道，RoPE 和 KV 写入的融合只能由 vLLM 来做。

**4.2 18 个 pass 类与执行顺序**

`vllm/compilation/passes/fusion/` 下除去 `__init__.py` 和放公共匹配器的 `matcher_utils.py`，有 13 个文件、18 个 pass 类，每个由 `PassConfig` 里的一个开关控制：

| 融合对象 | pass 类 | `PassConfig` 开关 | 平台 |
|---|---|---|---|
| RMSNorm + 量化 | `RMSNormQuantFusionPass`<br/>`RocmAiterRMSNormQuantFusionPass` | `fuse_norm_quant` | CUDA、XPU<br/>ROCm（AITER） |
| 激活 + 量化 | `ActivationQuantFusionPass`<br/>`RocmAiterSiluMulFp8GroupQuantFusionPass` | `fuse_act_quant` | CUDA、XPU<br/>ROCm（AITER） |
| attention + 量化 | `AttnQuantFusionPass`<br/>`MLAAttnQuantFusionPass` | `fuse_attn_quant` | CUDA、ROCm |
| all-reduce + RMSNorm | `AllReduceFusionPass`<br/>`RocmAiterAllReduceFusionPass` | `fuse_allreduce_rms` | CUDA（FlashInfer）<br/>ROCm（AITER） |
| 序列并行、通信与 GEMM 重叠 | `SequenceParallelismPass`<br/>`AsyncTPPass` | `enable_sp`<br/>`fuse_gemm_comms` | CUDA、ROCm、XPU<br/>CUDA |
| QK-Norm、RoPE、KV 写入 | `QKNormRoPEFusionPass`<br/>`QkNormRopeKvCacheFusionPass`<br/>`RopeKVCacheFusionPass`<br/>`MLARoPEKVCacheCatFusionPass` | `enable_qk_norm_rope_fusion`<br/>`fuse_qk_norm_rope_kvcache`<br/>`fuse_rope_kvcache`<br/>`fuse_rope_kvcache_cat_mla` | CUDA、ROCm、XPU<br/>ROCm<br/>ROCm<br/>CUDA、ROCm |
| 其他归一化变形 | `AddRMSNormFusionPass`<br/>`RMSNormReshapeFusionPass`<br/>`RocmAiterTritonAddRMSNormPadFusionPass`<br/>`MLADualRMSNormFusionPass` | Transformers 后端的归一化规范化<br/>同上<br/>`fuse_act_padding`<br/>`fuse_mla_dual_rms_norm` | CUDA、ROCm、XPU<br/>CUDA、ROCm、XPU<br/>ROCm<br/>ROCm |

Table: vllm/compilation/passes/fusion/ 下的 18 个 pass 类（v0.27.1）

**说明**：

- 7 个只在 ROCm 上用：类名带 `RocmAiter` 的 4 个，加上 `MLADualRMSNormFusionPass`、`QkNormRopeKvCacheFusionPass`、`RopeKVCacheFusionPass`（`PassConfig.__post_init__` 在非 ROCm 平台上把后三者的开关强制关掉）；
- `AddRMSNormFusionPass`、`RMSNormReshapeFusionPass` 只在模型走 Transformers 后端、且打开了 all-reduce、RMSNorm + 量化或 padding 融合时加入，把 Hugging Face 写法的「加残差 + RMSNorm」规范成 vLLM 的 IR 算子，好让后面的 pass 认得出。

这些 pass 由 `PostGradPassManager`（`vllm/compilation/passes/pass_manager.py`）按固定顺序装配和执行，位置在 Inductor 自带的 post-grad 优化之后、代码生成之前：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：vLLM 的融合 pass 在一段图的编译流程里的位置
flowchart TB
    D["<b>VllmBackend：Dynamo 追踪出整张 FX 图</b><br/>• 按 splitting_ops 切成若干段（split_graph）<br/>• 每段单独交给 Inductor，下面各步按段执行"]
    P0["<b>VllmIRInplaceFunctionalizationPass（pre-grad）</b><br/>• maybe_inplace 的 IR 节点换回函数式重载"]
    P1["<b>融合 pass：按 configure() 的顺序</b><br/>• NoOpElimination → 序列并行 → all-reduce + RMSNorm<br/>• RMSNorm + 量化 → 激活 + 量化<br/>• RoPE、KV 写入 → attention + 量化<br/>• 每个 pass 先问 is_applicable_for_range(编译区间)"]
    P2["<b>PostCleanupPass</b><br/>• 清掉融合留下的死节点"]
    P3["<b>VllmIRLoweringPass</b><br/>• 剩下的 vllm_ir 节点按优先级表换成实现的函数体"]
    P4["<b>UnsafeCloneEliminationPass、PostCleanupPass</b><br/>• 去掉多余的 clone 与死节点"]
    P5["<b>FixFunctionalizationPass</b><br/>• auto_functionalized 节点还原成原地调用，省拷贝"]
    I["<b>Inductor 调度与代码生成</b><br/>• 原语节点合并，生成 Triton kernel"]
    D --> P0
    P0 -- "AOTAutograd 之后" --> P1
    P1 --> P2
    P2 --> P3
    P3 --> P4
    P4 --> P5
    P5 --> I
```

**说明**：

- **融合 pass 在 `VllmIRLoweringPass` 之前**，所以模式里写的是 IR 算子 `vllm.ir.ops.fused_add_rms_norm`，匹配的是图里的 `vllm_ir` 节点，不管优先级表最后选 `native` 还是 `vllm_c`，模式都认得出这一段；匹配上的节点被换掉，lowering 就不再处理它；
- **每段图要编译几遍取决于编译区间**：`VllmConfig._set_compile_ranges()` 以 `max_num_batched_tokens` 为上界，再按需要插入断点（下一节的 all-reduce 融合就插一个），每个区间各编译一遍，pass 用 `is_applicable_for_range()` 决定在哪个区间里跑；
- `PostGradPassManager.uuid()` 把各 pass 的 `uuid()`、`PassConfig` 的哈希和编译区间拼进编译缓存键，开关一变，旧的编译结果作废。

**4.3 一个 pass 的内部：all-reduce + RMSNorm**

例子里 TP=8，一层 Transformer 有两处「all-reduce 紧跟加残差 + RMSNorm」：o_proj 的部分和 all-reduce 之后是 `post_attention_layernorm`，down_proj 的部分和 all-reduce 之后是下一层的 `input_layernorm`。不融合时每处是两个 kernel：NCCL（或 vLLM 的 custom all-reduce）把 `[T, 8192]` 的和写回 HBM，`fused_add_rms_norm` 再把它读出来。`AllReduceFusionPass` 把这一段换成 FlashInfer 的一个融合 kernel，通信、加残差、归一化一趟做完：

```python title="vllm/compilation/passes/fusion/allreduce_rms_fusion.py：AllReduceFusedAddRMSNormPattern.register（v0.27.1，节选）"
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

# !ref ar-reg +7
pm.register_replacement(
    pattern,
    replacement,
    self.get_inputs(),
    pm.fwd_only,
    pm_pass,
    extra_check=_norm_input_weight_dtype_match,
)
```

节选去掉了类型注解、`replacement` 里值为 `None` 的 `norm_out` / `quant_out` / `scale_out` 三个参数，以及紧接着注册的「只返回第一个输出」的变体（图末尾 residual 不再使用时用它）。

**说明**：

- [模式](#ar-pat)是一段普通 Python：all-reduce 之后接 IR 算子 `fused_add_rms_norm`。`register_replacement` 用 `get_inputs()` 给的几个 `(5, 16)` 的示例张量把它追踪成一个小图，再到每段 FX 图里找同构的子图；
- [替换](#ar-rep)调用 `vllm.flashinfer_trtllm_fused_allreduce_norm`。这个算子原地改写 `allreduce_in` 和 `residual`，所以包一层 `auto_functionalized` 保持图是函数式的，取出的第 1、2 项就是归一化结果和新 residual；`FixFunctionalizationPass` 最后再把它还原成原地调用；
- [注册时](#ar-reg)带 `extra_check`：输入与权重 dtype 不同（Gemma 的 fp32 gamma）就不走这个模式，交给 `AllReduceFusedAddGemmaRMSNormPattern`；
- `self.epsilon` 是模式里的**常量**：`register_patterns()` 只对 1e-5 和 1e-6 各注册一遍。Llama-3 的 `rms_norm_eps` 是 1e-5，能匹配；一个 eps 为 1e-8 的模型一个也匹配不上。

![AllReduceFusionPass 在 FX 图上的匹配与替换（示意）](/img/in-post/gpu-execution-kernels-and-graphs-allreduce-rms-replace.svg)

**说明**：

- 上方是 pass 持有的 `PatternMatcherPass` 对象，所有模式都登记在它里面；
- 左栏红框是匹配到的子图：`vllm.all_reduce` 和它后面的 `vllm_ir.fused_add_rms_norm`，两个 `getitem` 取出归一化结果和新 residual；
- 右栏绿框是替换成的子图：一个 `auto_functionalized` 节点。三个输入、两个输出都没变，图的其余部分不受影响；
- 图里省略了节点上的 `group_name`、`world_size` 等参数，所以图题标了「示意」。

**这个 pass 只在小 batch 上生效。** FlashInfer 的融合 all-reduce 用一块预先分配的工作区，大小按卡型和卡数查表：H100（SM90）、8 卡是 0.5 MiB。按 Llama-3-70B 的 hidden 8192、bf16 换算，一次最多 0.5 MiB ÷（8192 × 2 B）= 32 个 token。`_set_compile_ranges()` 于是在 32 处插一个断点，每段图按 `[1, 32]` 和 `[33, max_num_batched_tokens]` 两个区间各编译一遍；`AllReduceFusionPass.is_applicable_for_range()` 只在区间上界 ≤ 32 时返回真。结果是：每步不超过 32 个 token 的 decode 用融合 kernel，一层两处、80 层每步少 160 个 kernel；更大的 batch 和 prefill 仍是 all-reduce 与 `fused_add_rms_norm` 两个 kernel。

**4.4 默认打开哪些**

先看优化级别。它用 `-O<n>` 选，`vllm/utils/argparse_utils.py` 把 `-O3`、`-O 3`、`-O=3` 都改写成 `--optimization-level 3`；默认是 O2（`VllmConfig.optimization_level`）。`OptimizationLevel` 的注释说，级别越低启动越快，越高跑得越快。每个级别在 `vllm/config/vllm.py` 里对应一张默认值表（`OPTIMIZATION_LEVEL_TO_CONFIG`），`VllmConfig.__post_init__` 用它填用户没有显式设置的字段：

| 项目 | O0 | O1 | O2（默认） | O3 |
|---|---|---|---|---|
| 编译模式 | `NONE`：不编译 | `VLLM_COMPILE`：Dynamo + Inductor | 同 O1 | 同 O1 |
| `cudagraph_mode` | `NONE`：不录图 | `PIECEWISE` | `FULL_AND_PIECEWISE` | 同 O2 |
| `PassConfig` 的融合开关 | 全部 `False` | `fuse_norm_quant`、`fuse_act_quant` 等几个按函数判断，`fuse_allreduce_rms` 等为 `False` | 再加 `fuse_allreduce_rms`、RoPE + KV 写入等几个函数（下表） | 同 O2 |
| `enable_flashinfer_autotune`：预热时给 FlashInfer 的 kernel 调参 | `False` | `True` | `True` | `True` |

Table: 四个优化级别的默认值（vLLM v0.27.1）

**说明**：

- 编译模式不在级别表里，由 `__post_init__` 单独定：用户没指定时，级别高于 O0 就是 `VLLM_COMPILE`，否则是 `NONE`；
- O3 目前与 O2 完全相同，枚举的注释写的是「Currently the same as -O2」；
- `--enforce-eager` 不改优化级别。它在 `__post_init__` 里把编译模式和 `cudagraph_mode` 都设成 `NONE`，日志写「This is equivalent to setting -cc.mode=none -cc.cudagraph_mode=none」。所以它和 `-O0` 在「不编译、不录图」上一样；差别在级别表里的其余字段：`--enforce-eager` 时级别仍是 O2，`enable_flashinfer_autotune` 还开着，`-O0` 连它也关掉；
- 融合开关只在开编译时起作用：不编译就没有 FX 图，pass 不会跑。

`PassConfig` 的开关默认都是 `None`，O2 下由表 `OPTIMIZATION_LEVEL_02` 填值，值可以是常量，也可以是一个看配置的函数：

| 开关 | O2 的取值 | 例子：Llama-3-70B BF16、8×H100、TP=8 |
|---|---|---|
| `eliminate_noops` | 常量 `True` | 开 |
| `fuse_norm_quant` | `enable_norm_fusion`：`rms_norm` 或 `quant_fp8` 这个 CustomOp 打开，或 RMSNorm 的优先级表首项不是 `native` | 关 |
| `fuse_act_quant` | `enable_act_fusion`：`silu_and_mul` 或 `quant_fp8` 打开，或模型是 NVFP4 量化 | 关 |
| `fuse_allreduce_rms` | `enable_allreduce_rms_fusion`：TP > 1、CUDA、装了 FlashInfer、Hopper（SM90）或 Blackwell 数据中心卡（SM100 一族） | 开（装了 FlashInfer 时） |
| `fuse_attn_quant`<br/>`enable_sp`<br/>`fuse_gemm_comms` | 常量 `False`（源码里的 `IS_QUANTIZED`、`IS_DENSE` 两个占位变量，注释说目前在所有情况下都是 `False`） | 关 |
| `enable_qk_norm_rope_fusion` | 常量 `False` | 关 |
| `fuse_rope_kvcache_cat_mla` | 开了 Inductor graph partition，或 KV 写入不在 `splitting_ops` 里 | 关（默认两条都不满足，见下一节） |
| `fuse_rope_kvcache`、`fuse_qk_norm_rope_kvcache`、`fuse_act_padding`、`fuse_mla_dual_rms_norm` | 只在 ROCm（AITER）上可能为真 | 关 |

Table: O2 下各融合开关的取值（vLLM v0.27.1）

**说明**：

- `custom_ops` 和优先级表的默认值先于这张表算出，`enable_norm_fusion` / `enable_act_fusion` 看的就是它们：默认配置下 RMSNorm、量化都是原语，**交给 Inductor 就够了，不需要 pass**；
- 把例子换成权重按块量化的 FP8 模型（如 DeepSeek-V3 的 FP8 权重）：`+quant_fp8` 被自动加上，`enable_norm_fusion` 与 `enable_act_fusion` 随之为真，`RMSNormQuantFusionPass` 和 `ActivationQuantFusionPass` 打开，把量化断开的融合接回去；
- 启动日志里的 `Enabled custom fusions:` 一行列出最终打开的开关。

所以例子在默认配置下只多开一个 `AllReduceFusionPass`，其余融合由 Inductor 完成。**vLLM 的融合 pass 补的是 Inductor 的空缺，不是替代 Inductor。**

**4.5 与 CUDA Graph 的关系：切口也是融合边界**

`VllmBackend.__call__()`（`vllm/compilation/backends.py`）的顺序是：先 `configure_post_pass()` 装好 pass 管理器，再 `split_graph()` 按 `splitting_ops` 把整张 FX 图切开，最后 `PiecewiseCompileInterpreter` 把切出来的**每一段**分别交给 Inductor。融合 pass 跑在段内，看不到切口另一边的节点，**一个跨过切口的模式永远匹配不上**。

v0.27.1 默认的 `splitting_ops`（`CompilationConfig.set_splitting_ops_for_v1()`）是 13 个 attention 类算子（`_attention_ops`），再加 `vllm::unified_kv_cache_update` 与 `vllm::unified_mla_kv_cache_update`：FlashAttention、FlashInfer 等后端的 `forward_includes_kv_cache_update` 是 `False`，KV 写入是 attention 之前一个单独的算子，它带一个字符串参数，会妨碍 Inductor 复用各段的编译结果，所以也被切到图外。落到一层 Llama 上：

![一层 Llama 的 FX 节点与默认 splitting_ops 切出的段（示意）](/img/in-post/gpu-execution-kernels-and-graphs-split-fusion-boundary.svg)

**说明**：

- 两处 all-reduce + RMSNorm 都在同一段里（o_proj 到下一层 `input_layernorm` 之间没有切图算子），上一节的 pass 不受切图影响；
- RoPE 在切口上方、KV 写入在切口下方：RoPE + KV 写入的融合（`RopeKVCacheFusionPass`、`QkNormRopeKvCacheFusionPass`）跨过切口。`set_splitting_ops_for_v1()` 在默认切法下直接把这两个开关关掉并打一条警告，`fuse_rope_kvcache_cat_mla` 的默认函数也因为 KV 写入在 `splitting_ops` 里而返回假；
- attention 的输出与 o_proj 前的量化（FP8 模型才有）分在切口两侧：打开 `fuse_attn_quant` 时，`set_splitting_ops_for_attn_fusion()` 把 `splitting_ops` 设成空列表，`FULL_AND_PIECEWISE` 随之降成 `FULL`。打开序列并行（`enable_sp`）或 `fuse_gemm_comms` 也一样：这两类 pass 要看到整张图，`splitting_ops` 被清空、PIECEWISE 图没有了。

打开融合的代价因此是 CUDA Graph 的形态：没有切口，混合 batch 就没有 PIECEWISE 图可用，只能整图 FULL（attention 后端要支持）或 eager。v0.27.1 留了一条两全的路：`use_inductor_graph_partition=True` 时不在 FX 层切图，pass 在整张图上跑完、融合做完，Inductor 在代码生成时再按带 `cudagraph_unsafe` 标签的算子划分出 N+1 个分区，每个分区各套一个 CUDA Graph 包装。四个优化级别里它的默认值都是 `False`。

### 5. 小结

Kernel Fusion 和 FlashAttention 的共同点在于，它们都在解决同一个根本问题：
**把本可以在片上连续完成的计算，尽量压缩成一次执行，避免中间结果落到 HBM。**

FlashAttention 是注意力内部的“算子内融合”，Kernel Fusion 是推理系统层面的“算子间融合”，两者的最终目标都是：

* 少读少写
* 少 launch
* 少中间 tensor
* 更高吞吐、更低延迟

算子间融合在 vLLM 里有两种做法：不开编译时由模型文件直接调手写的融合 kernel；默认开编译时 CustomOp 走参考实现，由 Inductor 把原语融成 Triton kernel，vLLM 的融合 pass 只补 Inductor 融不了的组合（手写算子、通信、KV 写入），而且只能在 PIECEWISE 切出的段内匹配。

## 五、能不能少搬几个字节？—— 低精度推理

上一章在减少搬运**次数**，这一章换个方向：让每次搬运的**数据本身变小**。两者正交，可以叠加。

### 1. 推理量化的对象、收益与代价

| | 权重 (W) | 激活 (A) | KV Cache |
|---|---|---|---|
| 生命周期 | 常驻 GPU，占比最大 | 动态生成，逐层计算 | 动态增长，随序列膨胀 |
| 量化收益 | 减少显存、加速推理 | 加速 GEMM、减少带宽 | 更多并发、更长上下文 |
| 典型方法 | GPTQ / AWQ / W4A16 | W8A8 / FP8、per-token | FP8 / INT8、per-head |

Table: 推理量化的三类对象

三种量化对象不是均匀受益的。权重量化同时降低显存和 Decode 带宽压力，因为 Decode 每步都要读权重；KV Cache 量化主要受益于 Decode 的历史 KV 读取和并发数；激活量化则更直接加速 Prefill 的 GEMM。选择方案前需要先判断瓶颈在 Prefill 还是 Decode。

### 2. 权重量化方法

| 方法 | 格式 | 原理 | 量化时机 | 精度 |
|------|------|------|---------|------|
| **GPTQ** | W4A16 | 基于 Hessian 的逐层最优量化 | 离线（需校准数据） | 好 |
| **AWQ** | W4A16 | 保护显著权重通道 | 离线（需校准数据） | 更好 |
| **SmoothQuant** | W8A8 | 将激活难度转移到权重 | 离线 | 好 |
| **FP8** | W8A8 | 硬件原生 FP8 格式 | 在线/离线 | 接近 FP16 |
| **Weight-only** | W4A16/W8A16 | 只量化权重，激活保持 FP16 | 离线 | 较好 |

Table: 权重量化方法对照

以 Llama-70B 为例：

| 格式 | 权重大小 | Decode 加速 | 精度损失 |
|---|---|---|---|
| FP16 | 140 GB | 1.0×（基准） | 基准 |
| FP8 (W8A8) | 70 GB | 1.5–2.0× | 极小 |
| INT8 (W8A8) | 70 GB | 1.5–2.0× | 小 |
| INT4 (W4A16) | 35 GB | 1.8–2.5× | 中等 |

Table: Llama-70B 各量化格式的权重大小与加速

Decode 之所以能加速，有三个叠加的原因：

1. **权重从 HBM 加载的带宽直接减半**——回到第一章那笔账，batch=1 时权重读取就是 decode 耗时的大头，砍掉一半立竿见影；
2. INT4 / FP8 GEMM 能用上 Tensor Core 的特殊指令，算力更高；
3. 模型变小后可能用更少的卡装下，**连通信开销一起省了**。

### 3. FP8 推理

FP8 是 H100/H200 引入的硬件原生低精度格式，vLLM 通过 `vllm/model_executor/layers/quantization/fp8.py` 支持。

FP8 有两种排布，推理基本只用前者：

| 格式 | 位分配 | 范围 | 精度 | 用途 |
|---|---|---|---|---|
| **E4M3** | 1 符号 + 4 指数 + 3 尾数 | [-448, 448] | ~3–4 位有效数字 | **权重与激活** |
| E5M2 | 1 符号 + 5 指数 + 2 尾数 | 更大 | ~2–3 位有效数字 | 梯度，推理少用 |

Table: FP8 的两种排布

E4M3 拿指数位换尾数位，**牺牲动态范围来保精度**——推理时数值范围可以靠 scaling 控住，精度却不能省。

FP8 推理的优势：

- Tensor Core 原生支持 FP8 GEMM。H100 SXM 稠密算力 **FP8 1979 TFLOPS vs BF16 989 TFLOPS，理论 2×**（常见的 3958 TFLOPS 是"带稀疏"口径，不能拿来和稠密 BF16 比）
- 权重 + 激活 + KV Cache 全链路 FP8 → 显存减半
- Per-tensor / Per-token scaling 可按需选择精度档位

### 4. 混合精度组合与性能评测

| 组合 | 权重 | 激活 | KV Cache | 显存 | TTFT | TPOT | 质量 |
|---|---|---|---|---|---|---|---|
| FP16 全精度 | FP16 | FP16 | FP16 | 100% | 基准 | 基准 | 基准 |
| FP8 全链路 | FP8 | FP8 | FP8 | 50% | 0.7× | 0.6× | ≈ 基准 |
| W4A16 + FP16 KV | INT4 | FP16 | FP16 | 35% | 0.8× | 0.5× | 轻降 |
| W4A16 + FP8 KV | INT4 | FP16 | FP8 | 27% | 0.7× | 0.5× | 轻降 |
| FP8 W/A + FP8 KV | FP8 | FP8 | FP8 | 50% | 0.5× | 0.5× | ≈ 基准 |

Table: 混合精度组合的显存、延迟与质量

**表中数值是相对基准的比例，仅作量级示意，实际因模型和场景而异。** 三条规律：

- **TTFT 主要受权重量化影响**（Prefill 是 compute-bound，吃的是算力）
- **TPOT 同时受权重量化和 KV 量化影响**（Decode 是 memory-bound，吃的是带宽）
- **显存降低还有二阶收益**：省下的显存能换更大 batch，实际吞吐提升往往超过表里的单请求数字

**质量损失一定要用 eval benchmark 实测**（HumanEval、MMLU 等），不能靠"≈ 基准"这三个字就上生产。

## 六、能不能少跑几轮模型？—— 投机解码

前面三章都在优化"一轮怎么跑得更快"。这一章换个思路：**能不能让一轮多产出几个 token，从而少跑几轮？**

投机解码**不改变输出分布**（拒绝采样保证与直接用 Target 采样一致，greedy 下逐 token 相同），只改变"一次 Target forward 产出几个 token"。所以它和 CUDA Graph、量化一样是性能手段，归在本篇；而采样参数、结构化输出改变的是"输出什么"，放在[《输出在变》](/output-changes-sampling-and-structured-output.html)。

本章先讲原理和候选从哪来（第 1–3 节），再按 vLLM 里一步的走向讲调度器与 KV（第 4 节）、model runner（第 5 节）、拒绝采样（第 6 节），最后算账（第 7 节）并列出多卡与 PD 下的约束（第 8 节）。

### 1. Decode 的根本瓶颈

Decode 阶段的核心瓶颈是**逐 Token 串行**：每一步只生成 1 个 token，但需要完整读取模型权重和 KV Cache。GPU 算力的绝大部分处于闲置状态（低 arithmetic intensity）。

![传统 Decode 的逐 token 串行](/img/in-post/gpu-execution-kernels-and-graphs-sequential-decode.svg)

算力利用率在小 batch 下可以低到个位数百分比——绝大部分时间在等 HBM。（batch 增大后同一份权重被多个请求摊薄，利用率会显著回升，这正是 Continuous Batching 有效的根本原因；但**单个请求的延迟**并不会因此变好，这才是投机解码要解决的问题。）

### 2. 基本原理：Draft 猜、Target 验、拒绝采样保证无损

> [!NOTE] Java 经验参照：先猜后验，但不是「结果一样就接受」
>
> 「先用便宜的办法猜几步，再用权威的办法核对，猜错就回滚」——这套形状在工程里很常见：CPU 的分支预测、乐观锁的 compare-and-set、缓存的先读后校验。差别在「接受」的判据。乐观锁是等值判断：读回来的版本号一样就提交，不一样就整笔重做。投机解码不是等值判断，而是**按概率接受**：同一个位置上，草稿模型给的分布和目标模型给的分布不同，拒绝采样按两者的比值决定接受还是重采——所以接受下来的 token 序列在统计上与逐个采样完全同分布，这才是「无损」的含义，而不是「两个模型猜的一样」。另一处差别是回滚的粒度：乐观锁冲突时整笔事务作废，这里只丢掉第一个被拒位置之后的部分，前面接受的位置连 KV 都留着，代价只是白算了几个位置。

核心思想：用一个**小而快**的 Draft Model 一次性推测多个候选 token，然后用**大而准**的 Target Model 并行验证这些候选。

> **投机解码并没有消除自回归依赖。**

看到"一次 Forward 产出 5 个 token"，很容易以为 token 之间的依赖被打破、可以并行生成了。**不是的。** token 之间的因果依赖是语言模型的定义本身，谁也绕不过去。投机解码做的是另一件事：

- **依赖仍然存在**：`d₂` 的生成依然依赖 `d₁`，`d₃` 依赖 `d₂`……这个串行链条在 **Draft 模型内部**照样一步步走完，只不过 Draft 模型足够便宜，串行 5 步的代价也很小；
- **被并行化的是"验证"，不是"生成"**：Target 模型拿到 `[d₁...d₅]` 这个**已经确定的序列**之后，可以用一次 Forward 同时算出所有位置的真实概率分布——因为此时每个位置的输入前缀都已知了，不需要等上一步的输出。

所以它的本质是一次**赌注**：用便宜模型猜一条路径，再用贵模型一次性核对这条路径对不对。猜对了就白赚几个 token，猜错了就退回重来。**它省下的是 Target 模型的"轮次"，而不是语言模型的"依赖"。** 这也解释了为什么接受率一低，收益就迅速蒸发——赌输的次数太多了。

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

- **一次 Target Forward 产出了 3 个 token**，理想情况最多能到 K+1 个（K 个都接受时，最后一个位置的分布再采一个 bonus token）；
- **拒绝是"截断式"的**——位置 3 一旦被拒，后面的 4、5 全部作废，因为它们的前提已经不成立了。这也是接受率对收益影响巨大的原因；
- **输出分布严格无损**：下面的修正采样在数学上保证最终分布与直接用 Target Model 采样**完全一致**。投机解码不是近似加速，这一点和量化有本质区别。

**接受概率。** 设在某位置，Draft 与 Target 的分布分别为 $$p(x)$$ 和 $$q(x)$$。对 Draft 采出的候选 $$x^*$$，接受概率为：

$$P(\text{接受 } x^*) = \min\left(1, \frac{q(x^*)}{p(x^*)}\right)$$

- $$q(x^*) \ge p(x^*)$$：Target 比 Draft 更认可这个候选，100% 接受；
- $$q(x^*) < p(x^*)$$：Draft 高估了它，以 $$q(x^*)/p(x^*)$$ 的概率接受。

**拒绝后的残差分布。** 一旦第 $$M+1$$ 个位置被拒，链条在这里断开，Target 在这个位置从残差分布里重采一个 token：

$$q'(x) = \frac{\max\left(0, q(x) - p(x)\right)}{\sum_{z} \max\left(0, q(z) - p(z)\right)}$$

直观地说：Draft 在 $$x^*$$ 上多估的概率已经通过"拒绝"还回去了，重采时只从 Target 认为可能、而 Draft 低估了的那部分里挑。两步合起来，每个位置输出 token 的分布恰好是 $$q$$。

一次具体的对比（batch=1、K=5，数字是示意量级）：

| | 做法 | 耗时 | 产出 | 等效 TPOT |
|---|---|---|---|---|
| 普通 Decode | 5 次 Forward，每次 15 ms | 75 ms | 5 tokens | 15 ms |
| Speculative | Draft 5 步（5 ms）+ Verify 1 次（18 ms） | 23 ms | 3 tokens（接受 2 + 重采样 1） | **≈ 7.7 ms** |

Table: 普通 Decode 与投机解码的一次对比

约 **2× 加速**。注意 Verify 那 18 ms 比普通 Decode 的 15 ms 略高——因为要一次算 6 个位置而不是 1 个，计算量确实增加了，只是在 memory-bound 区间这点额外计算几乎免费。**这正是投机解码的本质：拿闲置算力去换延迟。**"几乎免费"到哪里为止，第 7 节会算出临界点。

### 3. 候选从哪来：Proposer 家族

不同方法的核心区别在于**"候选 token 如何生成"**，验证、接受 / 拒绝和 KV 更新是同一套流程：

![Speculative Decoding 的通用流程](/img/in-post/gpu-execution-kernels-and-graphs-spec-decode-flow.svg)

**分类：它们并不都是"推理技巧"。**

| 类别 | 方法 | 怎么产生候选 |
|---|---|---|
| 纯推理侧，不碰模型 | 独立 Draft Model | 另找一个小模型 |
| ^^ | N-gram | 从 prompt 里抄 |
| ^^ | Suffix Decoding | 从后缀树里抄 |
| 需要额外训练一个"头" | EAGLE | 训一个特征级 draft 头 |
| ^^ | Medusa | 训若干并行 LM 头 |
| 模型自带（Model-native） | MTP | 预训练阶段就已经有了 |

Table: 六种 speculative decoding 方法的分类：推理侧还是模型侧

由此有三种部署形态：

1. Draft Model、N-gram、Suffix 是**部署时可以选择的推理策略**；
2. EAGLE、Medusa 也在部署时启用，但要提前针对特定 Target Model 训练额外组件；
3. MTP 要求模型 checkpoint 原生包含 MTP 结构和权重——vLLM 从模型配置里读 `num_nextn_predict_layers`，MTP 权重随 checkpoint 一起加载。**MTP 不是 vLLM 在部署时给普通模型外挂的能力，而是模型本身携带的能力。**

| 方法 | 候选生成机制 | 核心原理 | 优势 | 局限 |
|---|---|---|---|---|
| **Draft Model** | 独立小模型 | 用一个更小、更快的模型自回归生成候选 | 通用、与 Target 解耦 | 需要额外模型、显存和计算 |
| **N-gram** | 历史 token 匹配 | 从已有上下文中查找重复 n-gram 并预测后续 token | 几乎零模型开销 | 依赖文本中的重复模式 |
| **Suffix Decoding** | 后缀匹配 | 利用后缀结构 / 匹配结果生成候选 | 无需额外训练模型 | 对上下文中的可匹配模式依赖较强 |
| **EAGLE** | Target Feature | 利用 Target 的内部 feature，通过轻量 Draft Head 自回归生成候选 | 不需要完整 Draft Model，额外开销较低 | 需要针对 Target 训练 EAGLE 组件 |
| **Medusa** | 多预测 Head | 在 Target 上增加多个未来 token 预测 Head，并构造候选树 | 不需要独立 Draft Model，可并行产生多个候选 | 需要训练额外 Head，并涉及 Candidate Tree / Tree Attention |
| **MTP** | MTP Layers | 利用模型原生的 Multi-Token Prediction 层生成未来 token | 模型原生支持 | 需要 checkpoint 原生支持 MTP |

Table: 候选生成方法的对比

**EAGLE：不外挂完整 Draft Model，而是外挂轻量 Draft Head。** 它利用 Target 已经算出来的内部 feature，再通过一个专门训练的轻量网络生成候选：

![EAGLE：复用 target 的 hidden feature](/img/in-post/gpu-execution-kernels-and-graphs-eagle.svg)

EAGLE Head 要针对特定 Target 训练，不能对任意模型直接通用；但相比维护一个完整的 Draft Model，它的额外参数量和计算开销小得多。

**Medusa：多个 Head 同时预测未来位置。**

![Medusa：多个 head 同时预测](/img/in-post/gpu-execution-kernels-and-graphs-medusa.svg)

每个 Head 负责一个未来位置，多个 Head 的结果组织成 **Candidate Tree**，Target 用 Tree Attention 一次验证多条候选路径——关键不只是"多几个 LM Head"，而是候选树加一次验证多条路径。

**MTP：模型原生就有 Multi-Token Prediction 能力。**

![MTP：训练阶段就具备的多 token 预测](/img/in-post/gpu-execution-kernels-and-graphs-mtp.svg)

模型在训练阶段就学习预测多个未来位置，这些 MTP 层在推理时天然可以用来出候选。从部署形态看，四种方法是 Target 与 speculative 组件逐渐融合的过程（这只是工程上的理解框架，不是算法演进顺序）：

![从“外挂程度”看四种方法](/img/in-post/gpu-execution-kernels-and-graphs-speculation-spectrum.svg)

**落到 vLLM 里。** 候选生成器统一叫 **Proposer**，实现在 `vllm/v1/spec_decode/` 下，但没有统一的抽象基类——不同 proposer 的输入根本不同（n-gram 只要 token 历史，EAGLE 要 target 的 hidden state，Medusa 要最后一层 hidden state），所以 `GPUModelRunner.propose_draft_token_ids()` 里是一段按 `speculative_config.method` 分发的代码，每种 proposer 有自己的 `propose()` 签名。按"要不要跑模型、要不要自己的 KV"分三档：

| 档 | 方法（`SpeculativeConfig.method`） | 类 / 文件 | 跑模型？ | 自己的 KV？ | `draft_probs` |
|---|---|---|---|---|---|
| 抄历史 | `ngram` | `NgramProposer`（`ngram_proposer.py`，numba 实现 `batch_propose_numba()`，`prompt_lookup_min/max` 控制 n-gram 长度） | 否，CPU | 否 | `None` |
| ^^ | `ngram_gpu` | `NgramProposerGPU`（`ngram_proposer_gpu.py`） | 否，GPU kernel | 否 | `None` |
| ^^ | `suffix` | `SuffixDecodingProposer`（`suffix_decoding.py`，调用 Arctic Inference 的 `SuffixDecodingCache`） | 否 | 否 | `None` |
| 外挂头 | `medusa` | `MedusaProposer`（`medusa.py`）：对 target 的 hidden state 过若干 head，每个 head 取 argmax | 是，但一次 forward | 否 | 无（greedy） |
| ^^ | `eagle` / `eagle3` | `EagleProposer`（`eagle.py`，只有二十来行：`SpecDecodeBaseProposer` + `pass_hidden_states_to_model=True`） | 是，串行 K 步 | **是**（一个独立的 KV cache group） | 可选 |
| ^^ | `mtp`（含 `deepseek_mtp`、`qwen3_next_mtp` 等十几种 `*_mtp` 类型） | 同 `EagleProposer`，draft 结构是模型的一部分（`vllm/model_executor/models/*_mtp.py`） | 是 | 是 | 可选 |
| ^^ | `dflash` / `dspark` / `gemma4_mtp` / `step3p5_mtp` | `DFlashProposer`、`Gemma4Proposer`、`Step3p5MTPProposer` 等变体 | 是 | 是 | —— |
| 独立模型 | `draft_model` | `DraftModelProposer`（`draft_model.py`）：`SpecDecodeBaseProposer` + `pass_hidden_states_to_model=False`；支持异构词表（`VocabMapping`） | 是，一个完整小模型 | 是 | 可选 |
| 自定义 | `custom_class` | `create_custom_proposer()`（`custom_class_proposer.py`） | —— | —— | —— |

Table: vLLM 中投机解码 proposer 的家族

MTP 在 vLLM 里复用 `EagleProposer`，这是工程抽象上的复用（候选生成与执行流程相同），**不等于 MTP 在算法上是 EAGLE 的特例**。与后面几节有关的实现细节：

- **`SpecDecodeBaseProposer`**（`llm_base_proposer.py`，近 1900 行）是 EAGLE / MTP / draft model 的公共实现：`propose()` 里 `for token_index in range(self.num_speculative_tokens - 1)` 串行跑 draft 模型；`load_model()` 处理与 target 共享 embedding / lm_head（`_maybe_share_embeddings()`、`_maybe_share_lm_head()`，draft model 子类覆写为不共享）；它持有**自己的 `CudagraphDispatcher`**，`initialize_cudagraph_keys()` 只允许 PIECEWISE（draft 侧不录 FULL 图）。
- **draft 有自己的 KV cache group**：Draft 与 Target 的 KV 不共享——Target 在验证 forward 里用自己的层为候选 token 算出自己的 KV。`SpecDecodeBaseProposer.kv_cache_gid` 在 `initialize_attn_backend()` 时找到 `is_eagle_group` 为真的那个 group；调度器在 `KVCacheManager` 构造时传入 `use_eagle`，`KVCacheCoordinator` 用它标记 `eagle_group_ids`。对 70B 的 target 来说，EAGLE 头只有一层，每 token 的 draft KV 是 `4 KB`（与 target 的一层相同），2350 token 的请求约 9 MB——相对 734 MB 的 target KV 可以忽略；但一个 16 层、8 KV head、`head_dim=64` 的独立 1B draft 模型，每 token 是 `2 × 8 × 64 × 2 B × 16 = 32 KB`，即 target 的 10%，这就得算进显存预算了。
- **`draft_probs` 有没有**决定了拒绝采样用哪条规则（第 6 节）：`draft_sample_method="probabilistic"` 时 `take_last_draft_probs()` 会把 draft 的分布留给 `RejectionSampler`；n-gram 一族天然没有分布。

整套机制在 vLLM 里落在四个对象上：

![投机解码在 vLLM 里涉及的四个组件](/img/in-post/decoding-extensions-spec-decode-roles.svg)

此外有两处约束贯穿始终：**KV**（draft 模型如果有自己的 KV，要独立的 cache group；target 侧要为尚未验证的 token 预留位置）和 **CUDA Graph**（"纯 decode batch"的形状从每请求 1 个 token 变成 `1+K` 个）。

### 4. 调度器与 KV：draft 进预算、预留 lookahead 槽位、按接受数回滚

[《Scheduler》](/scheduler-batch-and-fairness.html)讲 `schedule()` 时反复出现的 `num_tokens_with_spec`，在这里落地：

`num_tokens_with_spec = len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids)`

调度器对一个 running 请求做几件和普通 decode 不同的事（`Scheduler.schedule()`，`vllm/v1/core/sched/scheduler.py`）：

**① 把 draft 算进 token 预算。** `num_new_tokens = num_tokens_with_spec + num_output_placeholders - num_computed_tokens`，普通 decode 是 1，带 K 个 draft 就是 `1+K`。它和 prefill chunk 一样受 `token_budget` 约束，所以当预算紧张时 draft 会被**截断**：

```python title="Scheduler.schedule()：draft 进预算并可截断"
# Scheduler.schedule()（简化）
if request.spec_token_ids:
    num_scheduled_spec_tokens = (num_new_tokens + request.num_computed_tokens
                                 - request.num_tokens - request.num_output_placeholders)
    if num_scheduled_spec_tokens > 0:
        spec_token_ids = request.spec_token_ids[:num_scheduled_spec_tokens]   # 预算不够就只验证前几个
        scheduled_spec_decode_tokens[request.request_id] = spec_token_ids
    request.spec_token_ids = []     # 下一步的 draft 由 update_draft_token_ids() 重新填
```

注意 `num_scheduled_spec_tokens > 0` 这个条件：一个还在 chunked prefill 中的请求，`num_computed_tokens + num_new_tokens` 追不到 `num_tokens`，这个量 ≤ 0，**draft 在 prefill 阶段根本不会被调度**——`update_draft_token_ids()` 里对 `is_prefill_chunk` 的请求也直接丢弃 draft。投机解码只在请求进入纯 decode 后才生效。

另一条上界：`num_new_tokens ≤ max_model_len - num_computed_tokens - num_sampled_tokens_per_step`，源码注释写明 "This is necessary when using spec decoding"——验证 K 个 draft 后还要采一个 bonus，位置不能越界。

**② 给 KV 预留 lookahead 槽位。** `allocate_slots(request, num_new_tokens, num_lookahead_tokens=self.num_lookahead_tokens)`。[《KV Cache》](/kv-cache-memory-core.html)中 `allocate_slots()` 注释里那个布局图最右边的 `lookahead` 一段就是它。`num_lookahead_tokens` 在 `Scheduler.__init__` 里按方法设定：EAGLE / MTP / draft model 为 `num_spec_tokens`；DFlash 因为要多一个 query 位置是 `num_spec_tokens + 1`；n-gram 一族为 0——它们不跑模型，不需要为 draft 写 KV。为什么 draft 模型需要 lookahead？因为 draft 模型在**这一步的 forward 之后**才跑，它要为下一步的 K 个候选写自己那份 KV，位置必须现在就分好。

**回到前面的例子**：K=3，`num_lookahead_tokens=3`，每张卡每 token 40 KB，预留 120 KB；`block_size=16` 时绝大多数步骤这 3 个槽位落在当前块里，偶尔多占一块（每卡 640 KB）。对一个 734 MB 的请求来说是零头——**lookahead 的代价不在显存，而在它让 `allocate_slots()` 更早触碰 watermark**。

**③ step 之后按接受数回滚。** `update_from_output()` 里：

```python title="update_from_output()：按接受数回滚"
num_draft_tokens = len(scheduled_spec_token_ids)
num_accepted = max(len(generated_token_ids) - num_sampled, 0)   # 减掉 bonus
num_rejected = num_draft_tokens - num_accepted
request.num_computed_tokens -= num_rejected                    # 被拒的位置"当作没算过"
```

常说的"KV 回滚"，落到源码上**就是这一行减法**。vLLM 不调用任何"撤销"接口，也不释放被拒位置所在的物理块：被拒 token 占的槽位留在原地，下一步的 token 直接覆盖它们（`slot_mapping` 按 `num_computed_tokens` 算）。[《模型适配》](/model-adaptation-architecture.html)讲 DeepSeek MTP 时说的"暂存状态 vs 提交状态"，在 vLLM 里的实现就是 `num_computed_tokens` 与实际写入 KV 的位置之间的这个差。

**例子**：一个请求连续两步的 KV 槽位（K=3，第一步接受 1 个、拒绝 2 个）：

![连续两步的 KV 槽位（K=3）](/img/in-post/decoding-extensions-spec-kv-slots.svg)

**说明**：

1. `s` 这个"上一步采出的 token"在 step t 才写 KV，所以每步的输入总是 `1 + K` 个而不是 `K` 个；
2. 被拒位置的 KV 没有任何清理动作，正确性完全靠 `num_computed_tokens` 这个游标——prefix cache 的 `cache_blocks()` 也以它为界只缓存已计算的完整块，脏槽位因此不会被别的请求命中。

{% include anim.html name="gpu-execution-kernels-and-graphs-spec-rollback-steps" title="draft 进预算、预留 lookahead、游标回退再覆盖的逐步演示（一个请求，K = 3，N 取 20）" %}

同一处还调用 `make_spec_decoding_stats()` 累积 `SpecDecodingStats`（`vllm/v1/spec_decode/metrics.py`）：`num_drafts`、`num_draft_tokens`、`num_accepted_tokens`，以及**按位置**的 `num_accepted_tokens_per_pos` / `num_draft_tokens_per_pos`。它随 `SchedulerStats` 回到前端，`SpecDecodingLogging.log()` 定期打印一行：

```text
SpecDecoding metrics: Mean acceptance length: 2.71, Accepted throughput: ... tokens/s,
Drafted throughput: ... tokens/s, Accepted: N tokens, Drafted: M tokens,
Per-position acceptance rate: 0.812, 0.605, 0.412, Avg Draft acceptance rate: 61.0%
```

"Mean acceptance length" 按惯例含 bonus token（`1 + accepted / drafts`）；Prometheus 侧是 `SpecDecodingProm`。**按位置的接受率是调 K 的依据**：第 3 个位置只有 41% 时，第 4 个位置大概率不值得。

**④ draft 从哪里来、何时回到调度器。** 同步调度下，`EngineCore.post_step()` 在一步结束后 `take_draft_token_ids()` → `Scheduler.update_draft_token_ids()` 写回 `request.spec_token_ids`；异步调度下调度器提前一步跑，拿不到 draft，于是 worker 侧在 `update_draft_token_ids_in_output()` 里把 `scheduled_spec_decode_tokens` 的占位换成真实 draft，**长度不够的位置补 `-1`**，并把每个请求补了几个记进 `num_invalid_spec_tokens`——`-1` 在 `RejectionSampler` 的 kernel 里被无条件拒绝。

**⑤ 一个 prefix cache 的特例。** `HybridKVCacheCoordinator.find_longest_cache_hit()` 与 `SingleTypeKVCacheManager.find_longest_cache_hit()` 都有一个 `drop_eagle_block` 参数：EAGLE / MTP 开启时，**prefix cache 命中的最后一个块会被主动丢掉**（`hit_length -= min(alignment_tokens, block_size)`）。原因是 EAGLE 的 draft 需要 target 对"最后一个已计算 token"的 hidden state，而 prefix cache 只保留 KV、不保留 hidden state——全部命中的话就没有任何位置会真正跑 forward，draft 无从下手。所以[《KV Cache》](/kv-cache-memory-core.html)算的"125 块全部命中"在开 EAGLE 时会变成 124 块命中、重算 16 个 token。相应地 `cache_blocks()` 会多缓存一块（`num_tokens_to_cache = aligned + block_size`），让下一个请求仍能用到。

### 5. Model runner：一次 forward 算 K+1 个位置

调度器交出的 `SchedulerOutput.scheduled_spec_decode_tokens` 在 model runner 里变成 `SpecDecodeMetadata`（`vllm/v1/spec_decode/metadata.py`）。`GPUModelRunner._calc_spec_decode_metadata()` 的注释自带一个例子：

```python title="_calc_spec_decode_metadata 注释里的例子"
# Inputs:
# cu_num_scheduled_tokens:  [  4, 104, 107, 207, 209]   ← 5 个请求，本步各调度 4/100/3/100/2 个 token
# num_draft_tokens:         [  3,   0,   2,   0,   1]   ← 请求 0 带 3 个 draft，请求 1 和 3 在 prefill
# Outputs:
# cu_num_draft_tokens:      [  3,   3,   5,   5,   6]
# logits_indices:           [  0,   1,   2,   3, 103, 104, 105, 106, 206, 207, 208]
# target_logits_indices:    [  0,   1,   2,   5,   6,   9]
# bonus_logits_indices:     [  3,   4,   7,   8,  10]
```

请求 0 本步的 4 个 token 是 `[上一步采样的 token, d₁, d₂, d₃]`，forward 后需要 4 个位置的 logits——前 3 个（`target_logits_indices`）用来验证 `d₁ d₂ d₃`，第 4 个（`bonus_logits_indices`）是全部接受时的 bonus。请求 1 在 prefill，只要最后一个位置（104 → 全是 bonus）。于是 `logits_indices` 总长 `num_tokens + batch_size`，**logits 张量不再是 `[num_reqs, V]` 而是 `[num_reqs + Σ drafts, V]`**——采样一侧的 logits processor 因此不知道每一行属于哪个请求，[《输出在变》](/output-changes-sampling-and-structured-output.html)会讲这带来的限制。`draft_token_ids` 直接从 `input_ids[logits_indices][target_logits_indices + 1]` 取出来：draft 已经作为输入 token 喂进了 forward。

**这一步和 CUDA Graph 的关系。** [第三章](#2-cuda-graph静态执行图捕获与重放)讲 `FULL_AND_PIECEWISE` 时说"纯 decode batch 形状规则、可以按 batch size 分桶录图"——投机解码把"规则"的定义改了：

```python title="gpu_model_runner.py：uniform_decode_query_len"
# vllm/v1/worker/gpu_model_runner.py
self.uniform_decode_query_len = 1 + self.num_spec_tokens

@staticmethod
def _is_uniform_decode(max_num_scheduled_tokens, uniform_decode_query_len, num_tokens, num_reqs, ...):
    return (max_num_scheduled_tokens == uniform_decode_query_len
            and num_tokens == max_num_scheduled_tokens * num_reqs)
```

只有**每个请求恰好 `1+K` 个 token** 的 batch 才算 uniform decode、才走 FULL 图。`CudagraphDispatcher.initialize_cudagraph_keys()` 也据此只为 `≥ uniform_decode_query_len` 且能被它整除的 capture size 建 FULL 图的 key（第二章 key 里那个 `num_reqs = size / (1 + 投机 token 数)` 就是这么来的）。这带来两个后果：

- 上一节说的"预算不够就截断 draft"一旦发生，那个请求就只有 `1 + K'` 个 token，整个 batch 不再 uniform，退回 PIECEWISE——**投机解码对 token 预算的敏感度比普通 decode 高**；
- draft 模型自己那 K 步 forward 走 `SpecDecodeBaseProposer` 的独立 dispatcher，只有 PIECEWISE。

采样之后紧接着就是下一轮的 draft（`GPUModelRunner.sample_tokens()` 内部的 `propose_draft_token_ids()`）。默认的 "padded drafter batch" 模式下，EAGLE / draft model 直接消费 GPU 上的 `sampled_token_ids`，不等 D2H 拷贝和 CPU 侧 bookkeeping；`disable_padded_drafter_batch=True` 则退回先同步再 draft。这是投机解码在 V1 里能与异步调度共存的前提——`VllmConfig` 里限制了异步调度只支持 EAGLE / MTP 系、`ngram_gpu`、`draft_model` 和 `dspark`，且不能与 `disable_padded_drafter_batch=True` 同开。

### 6. RejectionSampler：验证的实现

`RejectionSampler`（`vllm/v1/sample/rejection_sampler.py`）的 docstring 先给了术语表：**accepted tokens**（按 draft/target 概率比接受的）、**recovered tokens**（拒绝后从残差分布采出的）、**bonus tokens**（全部接受后额外的一个，用普通 `Sampler` 采）、**output tokens = accepted + recovered + bonus**。`forward()` 分四步：

```python title="RejectionSampler.forward() 的四步"
# RejectionSampler.forward()（简化）
bonus_logits  = logits[metadata.bonus_logits_indices]            # [batch, V]
bonus_token_ids = self.sampler(bonus_logits, sampling_metadata, predict_bonus_token=True)
                                                                   # ① bonus 走完整的 Sampler：top-p、penalties 全都生效

target_logits = logits[metadata.target_logits_indices].float()   # [num_drafts, V]
target_logits = self.apply_logits_processors(target_logits, sampling_metadata, metadata)
                                                                   # ② 投机版的处理器：penalties / bad_words / min_tokens / thinking budget
target_logits = apply_sampling_constraints(target_logits, metadata.cu_num_draft_tokens, sampling_metadata)
                                                                   # ③ 温度 + top_k/top_p，参数按 draft 数 expand 到每一行

output_token_ids = rejection_sample(metadata.draft_token_ids, metadata.num_draft_tokens,
                                    metadata.max_spec_len, metadata.cu_num_draft_tokens,
                                    draft_probs, target_logits, bonus_token_ids, sampling_metadata, ...)
                                                                   # ④ 两个 Triton kernel
```

①–③ 保证 target 行用的是"和不开投机时同一个请求会看到的"那个分布——拒绝采样只有在 $$q$$ 就是该请求真正的采样分布时才无损。这几步怎么把每请求的参数展开到每个 draft 行、哪些处理器因此被禁用，属于采样参数的适配，放在[《输出在变》](/output-changes-sampling-and-structured-output.html)。

第 ④ 步 `rejection_sample()`：

- 输出缓冲 `output_token_ids = full((batch, max_spec_len + 1), PLACEHOLDER_TOKEN_ID=-1, int32)`，`MAX_SPEC_LEN = 128` 是编译期上限；
- 若 batch 里有 greedy 请求，先跑 `rejection_greedy_sample_kernel`：逐位置比较 `draft_token_id == target_argmax`，第一个不等就写 target 的 argmax 并停止，全等则补 bonus——**greedy 下投机解码严格等价于逐 token greedy**；
- 若有随机请求，`target_probs = softmax(target_logits)`，先用 `sample_recovered_tokens()` 为**每个位置**预采一个 recovered token（用第 2 节那个 `max(0, q - p)` 归一化的残差分布；用指数噪声技巧 `argmax(probs / q), q ~ Exp(1)` 代替 `torch.multinomial`，避免 CPU-GPU 同步），再跑 `rejection_random_sample_kernel`：位置 i 接受当且仅当 `draft_prob > 0 且 target_prob / draft_prob ≥ u_i`（`u_i` 由 `generate_uniform_probs()` 生成，尊重每请求的 seed）；第一个被拒的位置写入预采好的 recovered token 并停止；
- `NO_DRAFT_PROBS` 为真（n-gram 一族）时 `draft_prob = 1`，接受条件退化为 `target_prob ≥ u_i`——即按 target 自己的概率接受这个具体 token。这仍然是一个合法的采样过程（等价于把 draft 视为确定性提议），但**接受率会比有 draft 分布时低**：一个 target 概率 0.6 的 token 只有 60% 机会被接受，即使它就是 target 最想要的那个；
- 两个 kernel 都以 `batch_size` 为 grid，每个 program 顺序扫自己请求的 K 个位置——验证的并行度在请求间，不在位置间，因为位置间有"前一个被拒后面全作废"的依赖。

`SpeculativeConfig.rejection_sample_method` 默认是 `"standard"`，另有两个值：`"synthetic"` 按给定的每位置接受率随机接受（benchmark 时模拟固定接受率），`"block"` 是块验证（把 K 个 draft 作为一个整体联合验证，而不是逐个）。

`parse_output()` 把 `[batch, K+1]` 里 `-1` 之前的部分切成每请求的 token 列表，回到 `ModelRunnerOutput.sampled_token_ids`——这就是调度器 `update_from_output()` 里 `len(generated_token_ids)` 的来源。

### 7. 收益与代价的量化

第 2 节的例子是 batch=1、"验证 6 个位置比 1 个位置只多 3 ms"，这里推广到不同 batch，并给出临界点。

**"验证几乎免费"的边界在哪里？** 一步 decode 的时间约等于 `max(权重读取时间, 计算时间)`。每张卡 17.6 GB 权重、3.35 TB/s → 读取 5.3 ms；每 token 每卡的计算量约 `2 × 8.75 GFLOP`，H100 BF16 稠密 989 TFLOPS。两者相等时的 token 数：

$$T_\text{ridge} \approx \frac{989 \times 10^{12}\ \text{FLOP/s} \times 2\ \text{B/param}}{2 \times 3.35 \times 10^{12}\ \text{B/s}} \approx 295\ \text{token / 步 / 卡}$$

也就是说，**一步里 `batch × (1+K)` 超过大约 300 个 token，这一步就从 memory-bound 转入 compute-bound，多算的位置开始真金白银地花时间**（40% MFU 的话临界点还要再低一些）。

| batch | K | 每步 token 数 | 验证是否"免费" | 每步时间（估） |
|---:|---:|---:|---|---|
| 1 | 3 | 4 | 是 | ≈ 10 ms |
| 8 | 3 | 32 | 是 | ≈ 10 ms |
| 32 | 3 | 128 | 是 | ≈ 10–11 ms |
| 64 | 3 | 256 | 接近临界 | ≈ 12 ms |
| 128 | 3 | 512 | **否**，≈ 1.7× 临界 | ≈ 17 ms |
| 128 | 0（不开） | 128 | —— | ≈ 10 ms |

Table: 不同 batch 与 K 下验证是否免费

**每步的总时间**再加上 draft：EAGLE 头一层、TP=8 下每卡权重不到 0.3 GB，一次 forward 的权重读取不到 0.1 ms，但 K 步串行、每步几十个 kernel，launch 与同步开销主导，估 0.5–1 ms/步；独立 1B draft model 大约 1–2 ms/步。

**回到前面的例子**（batch=1，300 个输出 token）：

| 配置 | 步数 | 每步 | Decode 总时间 | 相对 |
|---|---:|---|---:|---|
| 不开投机 | 300 | 10 ms | 3000 ms | 1.0× |
| EAGLE，K=3，平均接受长度 2.5 | 120 | 10 + 3 × 0.7 ≈ 12 ms | ≈ 1450 ms | **≈ 2.1×** |
| EAGLE，K=3，平均接受长度 1.6（难预测的文本） | 188 | 12 ms | ≈ 2250 ms | 1.3× |
| n-gram，K=3，接受长度 1.2（几乎不重复的文本） | 250 | 10 ms（draft 在 CPU） | 2500 ms | 1.2× |
| n-gram，K=3，接受长度 3.5（RAG 抄原文） | 86 | 10 ms | 860 ms | **3.5×** |
| EAGLE，K=3，batch=128 | 每请求 120 步 | 17 + 2 ≈ 19 ms | ≈ 2280 ms | 1.3×（吞吐口径下还要再看：128 个请求同时慢了 1.9 倍） |

Table: 贯穿全文例子在不同投机配置下的 Decode 时间

**batch=128 时，投机解码把每一步拖慢 1.9 倍，只换来 2.5 倍的步数减少**——单请求延迟略好，系统吞吐反而下降（同样的 GPU 时间产出的 token 变少）。原因是额外的 draft 计算和多出来的验证位置，与其他请求竞争算力、显存带宽和执行资源；GPU 已经忙的时候，少跑几轮 Target 的收益抵不过这些开销。投机解码因此更适合 GPU 相对空闲、对 ITL 敏感的场景；吞吐优先的高并发服务要结合接受率、Draft 成本、batch size 实测。

**什么时候不该开**：

- 每步 token 数已接近或超过 $$T_\text{ridge}$$（高并发、吞吐优先）；
- 输出很短（prefill 主导，投机对 prefill 无效——第 4 节说过 draft 在 prefill 阶段根本不调度）；
- 请求普遍需要 `min_p`、`logit_bias` 或自定义 logits processor（开投机时它们被禁用，见[《输出在变》](/output-changes-sampling-and-structured-output.html)）；
- 采样温度高、文本高熵——接受率随之下降，而 draft 成本不变；
- 需要异步调度但 proposer 不在支持列表里。

`SpeculativeConfig.num_speculative_tokens_per_batch_size` 提供了一个折中：按 batch size 区间动态选 K（`build_dynamic_sd_schedule_lookup()`，`vllm/v1/spec_decode/dynamic/utils.py`），大 batch 时自动降到 0。

### 8. 多卡与 PD 下的约束

[《Multi-GPU》](/multi-gpu-scaling-strategies.html)和[《PD 分离》](/prefill-decode-disaggregation.html)没有专门讨论投机解码，v0.27.1 里与它们相关的约束有：

1. **draft 的 TP。** `SpeculativeConfig.draft_tensor_parallel_size` 只能是 1 或等于 target 的 TP（`SpeculativeConfig._verify_and_get_draft_tp()`；不设时取 target 的 TP，`mlp_speculator` 取 1）。`draft_model` 方法更严格，`DraftModelProposer._raise_if_draft_tp_mismatch()` 要求两者相等——注释给的原因是 target TP > 1、draft TP = 1 时各 rank 都在 rank 0 上编译 draft，torch.compile 缓存会互相覆盖。EAGLE 头随 target 的 TP 切开时，每卡的矩阵很小，draft 的每一步都要付 target 一层的 all-reduce，却只换来一层的计算。
2. **draft 在哪个 PP stage。** `GPUModelRunner.__init__` 只在最后一个 PP rank 上创建 `drafter`（注释："currently we put the entire draft model on the last PP rank"）——logits 只在末 stage 产生，draft 紧跟采样。
3. **动态 K 与 DP 互斥。** `VllmConfig._maybe_disable_dynamic_sd_for_data_parallel()` 在 DP > 1 时关掉 `num_speculative_tokens_per_batch_size`、退回固定 K：不同 DP rank 若选了不同 K，各 rank 的 forward 形状对不上，集合通信会死锁。
4. **PD 下的 lookahead 槽位。** D 侧异步拉取远端 KV 的那一步（`load_kv_async` 为真）不跑 forward，`Scheduler.schedule()` 里 `limit_lookahead_tokens` 把这一步的 `num_lookahead_tokens` 置 0，注释说是为了不让本地与远端的块数对不上；KV 到达、请求真正开始 decode 后再按正常规则预留。
5. **PD 下 EAGLE 的第一个 draft。** EAGLE 需要 target 对 prompt 最后一个 token 的 hidden state，而 KV Transfer 只传 KV。[《PD 分离》](/prefill-decode-disaggregation.html)走读的 NIXL toy proxy 下，D 本来就会[重算最后一个输入 token](/prefill-decode-disaggregation.html#1-一次请求的交接契约传什么何时可用何时释放)以得到采样所需的 logits，这一步的 hidden state 就在 D 上产生；和第 4 节的 `drop_eagle_block` 是同一件事——总要留一个位置真正跑 forward。

<details markdown="1">
<summary><b>📂 本章源码导航</b></summary>

**GPU 执行**

| 想看什么 | 从哪开始 |
|---|---|
| 输入翻译 | `vllm/v1/worker/gpu_model_runner.py` → `GPUModelRunner._update_states()`、`_prepare_inputs()`、`_build_attention_metadata()`、`_determine_batch_execution_and_padding()`、`_bookkeeping_sync()`；`vllm/v1/worker/block_table.py` → `BlockTable.commit_block_table()` / `compute_slot_mapping()` |
| **一轮 batch 在 GPU 上怎么跑** | `vllm/v1/worker/gpu_model_runner.py`（V1，本文主线）、`vllm/v1/worker/gpu_input_batch.py`；V2 实现在 `vllm/v1/worker/gpu/`（输入翻译见本文第二章） |
| Worker 进程的常驻循环 | `vllm/v1/executor/multiproc_executor.py` → `WorkerProc.worker_busy_loop()`、`handle_output()`；EngineCore 一侧 `MultiprocExecutor.collective_rpc()`；`vllm/v1/worker/gpu_worker.py` → `Worker.execute_model()` / `sample_tokens()` |
| C++ / CUDA 算子怎样注册给 Python | `csrc/libtorch_stable/torch_bindings.cpp`（`STABLE_TORCH_LIBRARY_FRAGMENT` / `STABLE_TORCH_LIBRARY_IMPL`）、`csrc/core/registration.h`（`REGISTER_EXTENSION`）、`vllm/_custom_ops.py`（`torch.ops._C.*` 的包装） |
| Python 写的自定义算子 | `vllm/utils/torch_utils.py` → `direct_register_custom_op()`；`vllm/model_executor/layers/attention/attention.py` → `unified_attention_with_output`；图切分点 `vllm/config/compilation.py` → `CompilationConfig.splitting_ops` |
| CUDA Graph 捕获与重放 | `vllm/v1/worker/gpu/cudagraph_utils.py`；模式枚举在 `vllm/config/compilation.py` |
| Attention 后端选择 | `vllm/v1/attention/selector.py` → `get_attn_backend()` |
| 各 Attention 后端实现 | `vllm/v1/attention/backends/`（MLA 变体在 `mla/`） |
| 融合算子（CUDA） | `csrc/libtorch_stable/` |
| 量化 | `vllm/model_executor/layers/quantization/`（FP8 见 `fp8.py`） |

Table: GPU 执行源码导航

**投机解码**

| 想看什么 | 从哪开始 |
|---|---|
| 配置与方法枚举 | `vllm/config/speculative.py` → `SpeculativeConfig`、`SpeculativeMethod`、`use_eagle()`、`num_speculative_tokens_per_batch_size`、`draft_tensor_parallel_size`（`_verify_and_get_draft_tp()`） |
| Proposer 家族 | `vllm/v1/spec_decode/`：`llm_base_proposer.py`（`SpecDecodeBaseProposer`）、`eagle.py`（`EagleProposer`，MTP 复用）、`draft_model.py`、`medusa.py`、`ngram_proposer.py`、`ngram_proposer_gpu.py`、`suffix_decoding.py`、`custom_class_proposer.py`；MTP 的 draft 结构在 `vllm/model_executor/models/*_mtp.py`（如 `deepseek_mtp.py`） |
| **调度器侧** | `vllm/v1/core/sched/scheduler.py` → `Scheduler.__init__`（`num_lookahead_tokens`）、`schedule()`（`scheduled_spec_decode_tokens`、`limit_lookahead_tokens`）、`update_from_output()`（回滚与 stats）、`update_draft_token_ids()` / `update_draft_token_ids_in_output()` |
| KV 预留 | `vllm/v1/core/kv_cache_manager.py` → `KVCacheManager.allocate_slots(num_lookahead_tokens=...)` |
| EAGLE 与 prefix cache | `vllm/v1/core/kv_cache_coordinator.py`（`eagle_group_ids`）；`vllm/v1/core/single_type_kv_cache_manager.py` → `find_longest_cache_hit(drop_eagle_block=...)` |
| **model runner 侧** | `vllm/v1/worker/gpu_model_runner.py` → `_calc_spec_decode_metadata()`、`_sample()`、`sample_tokens()`、`propose_draft_token_ids()`、`_is_uniform_decode()`、`uniform_decode_query_len` |
| 元数据 | `vllm/v1/spec_decode/metadata.py` → `SpecDecodeMetadata` |
| 拒绝采样 | `vllm/v1/sample/rejection_sampler.py` → `RejectionSampler.forward()`、`rejection_sample()`、`apply_sampling_constraints()`、`rejection_greedy_sample_kernel` / `rejection_random_sample_kernel`、`sample_recovered_tokens()` |
| 指标 | `vllm/v1/spec_decode/metrics.py` → `SpecDecodingStats`、`SpecDecodingLogging`、`SpecDecodingProm` |
| CUDA Graph 的 key | `vllm/v1/cudagraph_dispatcher.py` → `CudagraphDispatcher.initialize_cudagraph_keys(uniform_decode_query_len=...)` |
| 与异步调度 / DP 的约束 | `vllm/config/vllm.py` → `VllmConfig` 中异步调度的方法白名单、`_maybe_disable_dynamic_sd_for_data_parallel()` |

Table: 投机解码源码导航

</details>

## 七、本文小结

- 落到 GPU 上，浪费只有四种形态：等 CPU 发指令、等 HBM 送数据、搬的每个数太胖、轮次本身太多；本篇的四类手段分别对应它们。
- 在例子里（Llama-3-70B、8×H100、TP=8），一次 decode 的权重读取下界约 5.3 ms，实测一步约 10 ms；Prefill 2050 token 约 92 ms 只占 3%，300 步 decode 约 3000 ms 占 97%——所以绝大多数优化针对 Decode 侧。
- forward 之前，`GPUModelRunner` 把 `SchedulerOutput` 翻译成 GPU 数据结构：`_update_states()` 增量更新常驻的 `InputBatch`，`_prepare_inputs()` 拼出扁平的 `input_ids` / `positions` 并用 Triton kernel 算 `slot_mapping`（每个 token 的 KV 写去哪），`_build_attention_metadata()` 交出 `block_table`（每个请求能读哪些块）、`query_start_loc`、`seq_lens`，再由 dispatcher 选 CUDA Graph 还是 eager。`execute_model()` 全程异步入队，`sample_tokens()` 里 `transfer_event.synchronize()` 是一步唯一的同步点，async scheduling 连它也拿掉。
- CUDA Graph 把一步 decode 的数百到上千次 kernel 提交合并为一次图重放，消除 Kernel Launch 气泡；代价是图内形状必须固定，因此要按 batch 形态捕获、按模式（如 `FULL_DECODE_ONLY`）取舍显存与收益。
- FlashAttention 与 Kernel Fusion 优化的是同一个量——HBM 流量 = 搬运次数 × 每次搬运的数据量——前者是注意力内部的"算子内融合"（Tiling + Online Softmax，N×N 矩阵不落 HBM），后者是推理链路上的"算子间融合"；vLLM 通过 Attention Backend Selector 按硬件与 workload 路由到不同实现。
- 默认开编译（O2）时 `custom_ops` 为 `none`、RMSNorm 的 IR 优先级为 `["native"]`，模型 forward 在图里是参考实现，由 Inductor 融成 Triton kernel；`vllm/compilation/passes/fusion/` 的 18 个 pass 类只补 Inductor 融不了的组合——手写算子（块量化 FP8 自动打开的 `quant_fp8`）、通信（all-reduce + RMSNorm）、KV 写入。它们由 `PostGradPassManager` 在 IR lowering 之前按固定顺序运行，模式写在 IR 算子上；例子（TP=8、H100）默认只多开 `AllReduceFusionPass`，且只在每步不超过 32 个 token（0.5 MiB ÷ 16 KiB）的编译区间里生效。pass 在 PIECEWISE 切开之后逐段运行，跨切口的融合（RoPE + KV 写入、attention + 量化）匹配不到，要打开就得清空 `splitting_ops`、改走 FULL 图，或改用 Inductor graph partition。
- 混合模型里的线性注意力层（Qwen3-Next 的 Gated DeltaNet）不走 softmax attention 的后端：每个请求每层只存一份定长状态（32 × 128 × 128），decode 用递归 kernel 原地读写这份状态，prefill 用分块算子——块长 64，五个 kernel 按块并行，只有 `chunk_gated_delta_rule_fwd_h` 沿块串行，2050 token 是 33 步而不是 2050 步。prefill 的实现按平台三选一（H100 上默认 FlashInfer，其余回落到随源码分发的 FLA Triton kernel）；FULL CUDA Graph 只覆盖 decode；投机解码靠每请求 `num_spec + 1` 个状态槽代替回滚。
- 低精度推理让每次搬运的数据本身变小，与减少搬运次数正交、可叠加；权重量化直接减半 decode 的权重读取带宽，FP8 / INT4 还能用上 Tensor Core 的特殊指令。
- 投机解码用闲置算力换延迟，且不改变输出分布：Draft 猜 K 个、Target 一次 forward 验证，拒绝采样（接受概率 $$\min(1, q/p)$$，被拒后从 $$\max(0, q-p)$$ 的残差分布重采）保证与直接用 Target 采样一致，greedy 下逐 token 相同。候选可以抄历史（n-gram、suffix）、外挂头（EAGLE、Medusa）、模型自带（MTP）或用独立小模型；vLLM 里统称 Proposer，EAGLE / MTP / draft model 共用 `SpecDecodeBaseProposer`，有自己的 KV cache group。
- 在 vLLM 里，调度器把 `1+K` 算进 token 预算（预算紧时截断 draft，prefill 阶段不调度 draft），用 `num_lookahead_tokens` 为 draft 模型预留槽位，步后 `num_computed_tokens -= num_rejected` 就是全部的"KV 回滚"——物理槽位不清理、不释放；model runner 的 logits 变成 `[num_reqs + Σdrafts, V]`，"纯 decode batch"变成每请求 `1+K` 个 token，截断 draft 会让 batch 掉出 FULL 图；EAGLE 命中 prefix cache 时主动少算一块。
- 收益有临界点：H100 上一步约 300 个 token 是 memory-bound 与 compute-bound 的分界，`batch × (1+K)` 超过它验证就不再免费。例子里 batch=1、接受长度 2.5 时约 2.1×；batch=128 时每步慢 1.9 倍、吞吐反降。按位置的接受率（`SpecDecodingStats`）是调 K 的依据；动态 K 在 DP > 1 时被关掉，PD 下异步拉 KV 的那一步不预留 lookahead。

## 八、自测

1. Llama-3-70B TP8、BF16：一步 decode 每卡读多少权重？H100 上时间下界多少？实测约 10 ms 的另一半去哪了？

   <details markdown="1"><summary>答案</summary>

   70B × 2 B / 8 ≈ 17.5 GB，/ 3.35 TB/s ≈ 5.3 ms；另一半是 KV 读取（随 batch × 上下文增长）、每层两次 all-reduce 的 $$\alpha$$（80 层 × 2 × 十几 µs ≈ 2–3 ms）、kernel launch 气泡与小算子。

   </details>

2. CUDA Graph 为什么要“按 batch 形态捕获”？一步里哪部分不能进图、vLLM 怎么处理？

   <details markdown="1"><summary>答案</summary>

   图里的 kernel 参数（包括 tensor 形状与地址）固定，batch 大小变了就要另一张图，所以按 1、2、4、8…分桶捕获、运行时 padding 到最近的桶；attention 的序列长度每步变，用固定形状的元数据 buffer（block table、seq_lens 填满 padding）或 piecewise 编译把 attention 留在图外。

   </details>

3. residual add + RMSNorm 融合、RoPE + reshape_and_cache 融合各省了什么？为什么对 prefill 收益小？

   <details markdown="1"><summary>答案</summary>

   省中间结果在 HBM 的一写一读（每元素几个字节）与几次 launch；prefill 是 compute-bound、逐元素算子占比小，融合省的字节在总时间里不显；decode 里逐元素算子与 launch 占比大，收益明显。

   </details>

4. 投机解码 K = 4、方法是 EAGLE 时，调度器对一个 decode 请求要改哪三处？为什么要预留 lookahead 槽位，n-gram 为什么不用？

   <details markdown="1"><summary>答案</summary>

   token 预算按每请求 $$1 + K = 5$$ 计（预算紧时截断 draft）；`allocate_slots()` 额外预留 `num_lookahead_tokens = 4` 个槽位；步后 `num_computed_tokens -= num_rejected` 回滚。lookahead 是给 draft 模型用的：它在本步 forward 之后为下一步的 K 个候选写自己那份 KV，位置要提前分好；n-gram 不跑模型、不写 KV，所以是 0。

   </details>

5. H100 上一步约 300 个 token 是 memory-bound 与 compute-bound 的分界：batch 64、K = 4 时投机解码还划算吗？batch 1 呢？

   <details markdown="1"><summary>答案</summary>

   64 × 5 = 320 > 300，验证步已进入 compute-bound，每步时间随 token 数增长，步数减少的收益被抵消甚至为负（文中 batch 128、K = 3 时每步慢 1.9 倍、吞吐下降）；batch 1 时每步 5 个 token，远在 memory-bound 区，验证几乎免费，接受长度 2.5 时约 2.1×。

   </details>

6. `GPUModelRunner._update_states()` 做什么？为什么它是 `InputBatch` 持久化的关键？

   <details markdown="1"><summary>答案</summary>

   按 `SchedulerOutput` 把完成 / 抢占的请求从 `InputBatch` 移除（`condense()` 用尾部行填补空位）、新请求加入、更新每个请求的 `num_computed_tokens` 与 block table；`InputBatch` 跨步保留，所以每步只做增量更新而不是重建，LogitsProcessor 的状态也随之同步。

   </details>

7. block table 是怎么进到 attention kernel 的？decode 时 kernel 用它做什么？

   <details markdown="1"><summary>答案</summary>

   `_update_states()` 把新块号写进 `BlockTable` 的行，`_prepare_inputs()` 第一行 `commit_block_table()` 把它异步拷到 GPU，再由 `compute_slot_mapping()` 算出 `slot_mapping`（新 token 写到哪个 slot），连同 `seq_lens`、`query_start_loc` 由 `_build_attention_metadata()` 打包成 attention metadata；decode kernel 对每个请求按 block table 查 KV 块地址，逐块读 K、V 做 attention，新 K、V 按 `slot_mapping` 写入。

   </details>

8. `torch.ops._C.rms_norm` 和 `torch.ops.vllm.unified_attention_with_output` 分别是怎么注册进 PyTorch 的？attention 为什么要注册成一个自定义算子？

   <details markdown="1"><summary>答案</summary>

   前者在 C++ 里注册：`torch_bindings.cpp` 用 `STABLE_TORCH_LIBRARY_FRAGMENT` 声明 schema、`STABLE_TORCH_LIBRARY_IMPL` 挂 CUDA 实现，`import vllm._C_stable_libtorch` 装入 `.so` 时触发，Python 侧经 `_custom_ops.py` 的包装调用。后者在 Python 里用 `direct_register_custom_op` 注册成 `torch.ops.vllm.*`。注册成一个不可拆的算子，`torch.compile` 就不会把 attention 拆开追踪，PIECEWISE CUDA Graph 正好在它处切段，它内部再按 backend 调 FlashAttention 扩展或 Triton kernel。

   </details>

9. Qwen3-Next 的一个 Gated DeltaNet 层 prefill 2050 个 token：分块算子切成多少块？六个 kernel 里哪一个沿块串行，为什么其余五个可以并行？这个请求下一个调度步继续 prefill 时，状态从哪里来？

   <details markdown="1"><summary>答案</summary>

   块长 64，$$\lceil 2050 / 64 \rceil = 33$$ 块。串行的是 `chunk_gated_delta_rule_fwd_h`：每块的起点状态依赖上一块的末状态，它的 Triton grid 里没有「块」这一维，在 kernel 内用循环走 33 步，并把每块起点的状态存进 `h`。其余五个 kernel 只用到块内的 `k`、`v`、`g`、`beta`（①–④）或已经存好的 `h`（⑥），块与块互不依赖。下一步续算时，Builder 给出 `has_initial_state = context_lens > 0` 为真，层从 `ssm_state[prefill_state_indices]` 读回上一步写入的末状态作为 `initial_state`，不需要回读任何历史 token。

   </details>

10. 默认配置下用 TP=8 在 H100 上跑 Llama-3-70B BF16：`vllm/compilation/passes/fusion/` 里的 pass 打开了哪个？它在每步 200 个 token 的 batch 上生效吗？为什么 RoPE 与 KV 写入的融合在默认切图下做不了？

   <details markdown="1"><summary>答案</summary>

   只开 `AllReduceFusionPass`（`fuse_allreduce_rms` 的条件是 TP > 1、CUDA、装了 FlashInfer、SM90 / SM100；`fuse_norm_quant`、`fuse_act_quant` 因为 `custom_ops` 为 `none`、优先级首项是 `native` 而关着，`fuse_attn_quant`、`enable_sp` 在 O2 是常量 `False`）。200 个 token 不生效：H100 8 卡的融合工作区是 0.5 MiB，0.5 MiB ÷（8192 × 2 B）= 32，编译区间切成 `[1, 32]` 和 `[33, max_num_batched_tokens]`，pass 只在前一个区间里跑。RoPE 在切口之前、`vllm::unified_kv_cache_update` 是切图算子，pass 在切开之后逐段运行，模式跨两段，永远匹配不上；默认切法下 `set_splitting_ops_for_v1()` 也直接把 `fuse_rope_kvcache` 关掉。

   </details>

[^q0]: 浪费只有四种形态，对应四类手段。**等 CPU 发指令**（launch-bound）：一步 decode 有几百到上千次 kernel 提交，单个 kernel 的 GPU 时间短于 CPU 提交它的时间时 GPU 出现气泡；CUDA Graph 把整步捕获成一张图一次重放，代价是图内形状必须固定——按 batch 大小分桶捕获、padding 到桶（[第三章](#三gpu-为什么在空转-kernel-launch-与-cuda-graph)）。**等 HBM 送数据**（memory-bound）：decode 每步读全部权重与 KV，Llama-3-70B TP8 一步权重读取下界约 5.3 ms、实测约 10 ms；手段是算子融合（残差 + RMSNorm、SiLU-mul、RoPE + cache 写入合成一个 kernel）与 attention backend 的选择（[第四章](#四数据为什么搬不动-压缩-hbm-流量)）。**搬的每个数太胖**：量化——权重 INT4 / FP8 让读取字节减 2–4 倍，KV FP8 减半，对 memory-bound 的 decode 直接换成时间（[第五章](#五能不能少搬几个字节-低精度推理)）。**轮次本身太多**：投机解码让 Draft 一次猜 K 个、Target 一次 forward 验证，拒绝采样保证输出分布不变；vLLM 里 draft 进 token 预算、为 draft 模型预留 lookahead 槽位、步后回滚 `num_computed_tokens`，一步里 `batch × (1+K)` 超过约 300 个 token 后验证不再免费（[第六章](#六能不能少跑几轮模型-投机解码)）。账本：Prefill 2050 token 约 92 ms 只占 3%，300 步 decode 约 3000 ms 占 97%——所以绝大多数优化针对 Decode。
[^q1]: 在 Worker 里的 `GPUModelRunner.execute_model()` 前半段，分四步：`_update_states()` 按 `SchedulerOutput` 增删、更新常驻 `InputBatch` 的行与 block table；`_prepare_inputs()` 把各请求本轮的 token 扁平成 `input_ids` / `positions` 经 pinned buffer 异步 H2D，并用 Triton kernel 由 block table 算出每个 token 的 `slot_mapping`（Prefix Cache 命中的 token 已计入 `num_computed_tokens`，不在本轮里）；`_build_attention_metadata()` 交出 `block_table_tensor`、`slot_mapping`、`query_start_loc`、`seq_lens`；`_determine_batch_execution_and_padding()` 经 `cudagraph_dispatcher.dispatch()` 决定 FULL / PIECEWISE / eager 并 pad 到桶。GPU 不等它，是因为 `execute_model()` 里的拷贝和 kernel 全部 `non_blocking` 入队（`commit_block_table()` 还被提到最前与 numpy 计算重叠），整步唯一的 CPU 等 GPU 点是 `sample_tokens()` 里 `_bookkeeping_sync()` 的 `transfer_event.synchronize()`；开 async scheduling 后连这一点也移到独立 copy stream 上。详见[第二章](#二forward-之前scheduleroutput-如何变成-gpu-张量)。
[^q2]: 走 Gated DeltaNet 自己的一套：层在 `vllm/model_executor/layers/mamba/gdn/`，metadata 由 `GDNAttentionMetadataBuilder` 构造，状态是 `MambaSpec` 下每请求一份定长的 `ssm_state`（Qwen3-Next 为 32 × 128 × 128）加卷积状态，kernel 来自随源码分发的 flash-linear-attention。两个阶段算的是同一个递推，但算法不同：decode 每步 1 个 token，用递归 kernel 原地读写状态，成本与上下文长度无关；prefill 若用递归要串行 N 步且没有矩阵乘，所以用分块算子——块长 64，块内解一个 64 × 64 的下三角方程组并做矩阵乘，块间只传状态，2050 token 串行 33 步。prefill 的实现按平台在 FlashInfer、CuTe DSL、Triton / FLA 之间选。详见[第四章第 2 节](#2-线性注意力层没有-nn-矩阵换成一条状态链)。
[^q3]: 默认开编译时，`custom_ops` 为 `none`，RMSNorm、SiluAndMul、QuantFP8 等 CustomOp 都走 `forward_native`，RMSNorm 的 IR 优先级是 `["native"]`，所以图里是参考实现；Inductor 把这些原语和前后的逐元素算子融成 Triton kernel。Inductor 融不了的组合——一边是手写算子（块量化 FP8 模型自动加 `+quant_fp8`）、一边是 all-reduce、一边是 KV cache 写入——由 vLLM 的融合 pass 做：`PostGradPassManager` 在 Inductor 的 post-grad 阶段、IR lowering 之前按固定顺序运行 18 个 pass 类里被打开的那些，每个 pass 用 `register_replacement` 把匹配到的子图换成一个手写融合算子。这些 pass 在 PIECEWISE 切图之后逐段运行，跨过切口的模式匹配不到。详见[第四章第 4 节](#4-编译期融合开编译时由-pass-在图上换成融合-kernel)。
