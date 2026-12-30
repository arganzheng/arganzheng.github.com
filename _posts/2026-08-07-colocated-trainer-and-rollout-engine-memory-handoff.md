---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（07）：共置——训练器与推理引擎在同一组 GPU 上共存"
subtitle: "Colocation: Handing GPU Memory Back and Forth Between Trainer and Rollout Engine"
tags: [RL, verl, vLLM, FSDP, CUDA, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：按 vLLM v0.35.0、verl v0.10.0 核对。vLLM 的 KV 池默认改由可扩展 KV cache（extensible KV cache）管理，不再经过 `CuMemAllocator`：先预留虚拟地址，预热之后按实测的空闲显存定块数，`gpu_memory_utilization` 只是上限。sleep level 2 只丢模型参数，其余状态自动备份。CUDA graph 池和 NCCL 缓冲默认仍常驻，但有了让出的开关。

[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)的三种形态里，只有共置让训练器和推理引擎轮流用同一组卡，显存换手是它独有的问题。一个 32B 的模型在 8 张 H100 上做共置的 GRPO。训练时每张卡上要有 66 GB 的训练状态（16 字节 / 参数均分到 8 卡），还要跑参考模型的前向；生成时每张卡上要有 8 GB 的推理权重副本（TP = 8）加尽量大的 KV 池。两样东西加起来约 126 GB，卡只有 80 GB——所以每一步里显存要**换两次主人**：生成前训练状态搬到 CPU、推理引擎的权重与 KV 池挂回 GPU；训练前反过来。按 PCIe 的带宽算，一步两次切换搬 164 GB 左右、约 9 秒；步时间 5 分钟时是 3%。

切换只占 3%，代价在这 9 秒之外：推理引擎的 KV 池释放再建回来，里面的 prefix cache 全部作废；CUDA graph 捕获的是显存地址，地址变了图就废了——vLLM 的 sleep mode 用 CUDA 虚拟内存 API 把物理页摘下来而**保留虚拟地址**，正是为了不重捕获；训练器的 PyTorch caching allocator 与推理引擎的虚拟内存分配器在同一块 HBM 上交替，一方保留着没释放的段另一方就挂不回来，所以切换前后要 `empty_cache`、要开关 `expandable_segments`；vLLM 启动时按 `gpu_memory_utilization` 定下的 KV 池大小是一次性的，共置下这个数字通常只有 0.5，**推理引擎在共置形态下只拿到半张卡的 KV 池，decode 吞吐比独占一张卡低 10–30%**——这才是共置真正的税，而它不出现在"切换耗时"这个指标里。

这一篇的内容：

1. 把一次切换拆成每个动作：谁释放什么、走哪条链路、要几秒、留下什么隐性代价；
2. 看 vLLM 的 sleep / wake_up 与它底下的 `CuMemAllocator`、可扩展 KV cache，SGLang 的 `torch_memory_saver`、FSDP 与 Megatron 的 offload 路径各是怎样实现「让渡」的；
3. 看 verl 的 hybrid worker——`ActorRolloutRefWorker`，一个进程里同时持有训练器、参考模型与推理引擎的句柄——怎样把这些动作排成序；
4. 回答共置的适用边界：模型多大、回答多长时该换分离。

本篇的核心问题：

> **一个 32B 模型在 8 卡共置。每步开始生成前要把 16 字节/参数的训练状态搬走、把 KV 池建起来，训练前再反过来。每个动作搬多少字节、走哪条链路、要几秒？[^q0] 步时间 5 分钟时这是 2% 还是 20%？[^q1]**

版本：vLLM v0.35.0（`vllm/device_allocator/cumem.py`、`vllm/v1/worker/extensible_kv_cache.py`、`vllm/v1/worker/gpu_worker.py`）、verl v0.10.0（`verl/workers/engine_workers.py`、`verl/workers/rollout/vllm_rollout/`）、PyTorch v2.14.0 的 FSDP2。硬件按 H100 SXM：80 GB HBM3、NVLink 节点内 450 GB/s 单向、PCIe Gen5 x16 到 CPU 的拷贝按锁页（pinned）内存上实测的 25 GB/s 算（标称 64 GB/s）。25 GB/s 是这条链路的上限：verl 的 actor offload 落在可换页内存，主机侧要多一次拷贝，实际更慢，所以本篇按它算出的搬运秒数都是下限。

## 一、总览

本篇按**账 → 机制 → 代价 → 边界**组织：第二章算一张卡上两方各要多少显存、为什么放不下；第三、四章分别讲推理引擎和训练器怎样让出显存；第五到七章算代价，看得见的切换秒数、看不见的隐性代价，以及共置下的权重同步；第八章据此划出共置的适用边界。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先算显存放不下，再看两方怎样让渡，再算三类代价，最后划边界
flowchart TB
    C2["<b>显存归属的账（第二章）</b><br/>• 一张卡上的两套东西<br/>• 常驻的部分<br/>• gpu_memory_utilization 的含义"]
    subgraph YIELD["两方怎样让出显存（第三、四章）"]
        direction TB
        C3["<b>推理引擎的让渡（第三章）</b><br/>• vLLM sleep 的三个 level<br/>• 摘物理页、留虚拟地址<br/>• 唤醒后要补的事，SGLang 的做法"]
        C4["<b>训练器的让渡（第四章）</b><br/>• FSDP 与 Megatron 的 offload<br/>• 主机内存：哪些是锁页的<br/>• 谁先谁后"]
        C3 -- "推理侧让出来了，训练侧怎么让" --> C4
    end
    subgraph COST["共置的代价（第五到七章）"]
        direction TB
        C5["<b>一次切换的时间线（第五章）</b><br/>• verl 的 ActorRolloutRefWorker<br/>• 一步的显存时间线<br/>• 与步时间的比例"]
        C6["<b>隐性代价（第六章）</b><br/>• KV 池的上限<br/>• CUDA graph、prefix cache<br/>• 两个 allocator、一块 HBM"]
        C7["<b>共置下的权重同步（第七章）</b><br/>• 同卡 all-gather + CUDA IPC<br/>• 8B 到 671B 各要几秒"]
        C5 -- "切换秒数之外的代价" --> C6
        C6 -- "切换中夹着的那次同步" --> C7
    end
    C8["<b>适用边界（第八章）</b><br/>• 三条硬边界<br/>• 决策表<br/>• 何时换分离"]
    C2 -- "放不下，就得轮流让" --> C3
    C4 -- "让渡的动作排成序，各要几秒" --> C5
    C7 -- "代价扣完，还剩多少余量" --> C8
    classDef acct fill:#f5f5f5,stroke:#616161;
    classDef yield fill:#e3f2fd,stroke:#1565c0;
    classDef cost fill:#ffebee,stroke:#c62828;
    class C2,C8 acct;
    class C3,C4 yield;
    class C5,C6,C7 cost;
```

**说明**：

- **显存归属的账**：训练状态、推理权重、KV 池和常驻部分各要多少，`gpu_memory_utilization` 到底划定了什么（[第二章](#二显存归属的账)）。
- **推理引擎的让渡**：vLLM 的 sleep mode 用 CUDA 虚拟内存 API 摘下物理页、保留虚拟地址，CUDA graph 和块表都不用重建（[第三章](#三推理引擎的让渡vllm-的-sleep-mode)）。
- **训练器的让渡**：FSDP、Megatron 把参数和优化器状态 offload 到主机内存，主机内存要多少、哪些是锁页的（[第四章](#四训练器的让渡fsdp-与-megatron-的-offload)）。
- **一次切换的时间线**：verl 的 hybrid worker 把这些动作排成序，32B 8 卡一步约 9 秒，是三层代价里看得见的那一层（[第五章](#五一次切换的时间线verl-的-hybrid-worker)）。
- **隐性代价**：KV 池只有半张卡让生成慢四分之一，再加上 CUDA graph、prefix cache 和两个 allocator 的固定税（[第六章](#六隐性代价)）。
- **共置下的权重同步**：同卡同步不走网络，但几百 B 的 MoE 上 all-gather 本身成了瓶颈（[第七章](#七共置下的权重同步)）。
- **适用边界**：判据是扣掉隐性代价后 KV 池还剩不剩得下一波 rollout，模型多大、回答多长时该换分离（[第八章](#八适用边界)）。

### 1. 8 卡共置：每步搬多少字节、走哪条链路

32B（Qwen3-32B 规格，32.8B 参数）、8 卡共置、FSDP 训练、vLLM TP = 8 推理，一步里显存的两次换手：

| 换手 | 步骤 | 每卡搬运字节 | 链路 | 时间 | 隐性代价 |
|---|---|---|---|---|---|
| 训练 → 生成 | ① fp32 参数分片 + 优化器状态（Adam 两个矩）→ CPU | 49.2 GB | PCIe D2H | 2.0 s | `update_actor` 一结束就搬；需要 49.2 GB 主机内存 / 卡（可换页；梯度直接释放，不搬） |
| ^^ | ② 推理权重区域挂回 + 接收新权重（sleep level 2：不从 CPU 恢复，直接同步新权重） | 16.4 GB H2D + 8.2 GB 写入 | PCIe H2D（fp32 参数分片逐个上卡）+ NVLink all-gather + CUDA IPC 拷贝 | ~2.7 s | 全模型按 fp32 发送，131 GB 流过每张卡 |
| ^^ | ③ KV 池挂回 | ~30 GB 映射 | cuMemMap（无拷贝） | ~0.1 s | prefix cache 清空；新映射的页清零 |
| 生成 → 训练 | ④ 推理引擎 sleep(level=2) | 0（丢弃） | cuMemUnmap | ~0.1 s | 虚拟地址保留，CUDA graph 不重捕获 |
| ^^ | ⑤ fp32 参数分片 → GPU | 16.4 GB | PCIe H2D | 0.7 s | old_log_prob 前向前载入 |
| ^^ | ⑥ fp32 参数分片 → CPU | 16.4 GB | PCIe D2H | 0.7 s | old_log_prob 前向一完就搬回 |
| ^^ | ⑦ 参考模型（fp32）逐层 → GPU | 16.4 GB | PCIe H2D | 0.7 s | 每层用完就丢，不回搬 |
| ^^ | ⑧ fp32 参数分片 + 优化器状态 → GPU | 49.2 GB | PCIe H2D | 2.0 s | 只在 update_actor 前载入 |
| 合计 | | 约 164 GB | 主要是 PCIe | 约 9 s | |

Table: 32B 共置一步里显存的两次换手（verl v0.10.0 默认行为，每组内按执行顺序）

verl v0.10.0 的 FSDP 引擎默认 `model_dtype: fp32`：训练器的参数分片按 fp32 存，`MixedPrecisionPolicy(param_dtype=bf16)` 只决定 all-gather 之后按什么精度算，所以搬来搬去的分片每参数 4 字节，16 字节 / 参数拆成 fp32 参数 4 + 梯度 4 + Adam 两个矩 8。推理侧的权重副本仍是 bf16。时间一列按 25 GB/s 算，是下限。步时间 5 分钟时约 3%；8B 模型 64 卡每卡 5 GB、0.2 秒，可忽略；DeepSeek-V3 规格 256 卡每卡 105 GB、约 4 秒，对几十分钟的步也可忽略。**纯搬运时间几乎从来不是放弃共置的理由。**

真正的账在别处：

- **KV 池只有半张卡**：vLLM 按 `gpu_memory_utilization`（verl 共置默认 0.5）在启动时定下 KV 块数，之后 sleep / wake 只是同一批块的摘下挂回。8B 场景 KV 池从 56 GB 缩到 22 GB，并发从 92 降到 36，每卡 decode 吞吐从 2600 降到 1900 token/s——**生成时间多四分之一**，远超切换的秒数。开了训练侧的 param / optimizer offload 后可以把它提到 0.7–0.85，但要给训练侧的常驻部分（CUDA context、NCCL 缓冲、CUDA graph 池、碎片）留出余量。
- **常驻的东西**：CUDA graph 的显存池默认不随 sleep 让出（verl 给了 `cudagraph_capture_sizes` 让你缩小它，vLLM 有开关把它备份到 CPU，见第二章），两套 NCCL 通信器（训练器的、推理引擎的）各有缓冲，两个 allocator 各自保留的段——加起来约 5–8 GB，两个阶段都一直占着。
- **主机内存**：FSDP 的 offload 与 vLLM level 1 的 sleep 都要主机内存——8 卡 32B 每卡 65.6 GB（actor 的参数与优化器状态 49.2 GB，参考模型 16.4 GB）就是 525 GB，一台机器 1–2 TB 的内存被吃掉一半。其中锁页的只有参考模型的 131 GB，actor 的 394 GB 在可换页内存里；level 2 的 sleep 不留参数的 CPU 副本，省的是每卡 8.2 GB 的锁页内存。

### 2. 让渡的三种做法

在同一块显存上让两方轮流，只有三种做法，三个框架层各用一种：

| 做法 | 谁在用 | 保留什么 | 代价 |
|---|---|---|---|
| 搬到 CPU 再搬回（offload） | FSDP / Megatron 的训练状态；vLLM sleep level 1 的权重 | 数据 | PCIe 往返、主机内存 |
| 丢弃再重建（discard） | vLLM sleep level 2 的权重（新权重反正要来）；KV 池 | 虚拟地址 | 重建 = 重新同步 / 重新填充 |
| 不动（resident） | CUDA graph 池、NCCL 缓冲（默认）、CUDA context | 全部 | 永久占着两方都用不到的显存 |

Table: 让渡的三种做法

vLLM 的 sleep mode 做的关键一步，是让"丢弃再重建"**不改变虚拟地址**：`cuMemUnmap` 把物理页从虚拟地址上摘下、`cuMemRelease` 归还物理内存，虚拟地址空间仍然保留；`wake_up` 时 `cuMemCreate` 新的物理页再 `cuMemMap` 到**同一个地址**。于是所有持有这些地址的东西——CUDA graph、KV 块表、模型的 parameter 对象——都不用重建。[第三章](#三推理引擎的让渡vllm-的-sleep-mode)讲它。

### 3. 共置的代价分三层，只有最小的那层看得见

把上面两张表合起来看，这一篇的结论是：**共置的代价有三层，而最常被当成指标盯的那一层是最小的**。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：共置的三层代价：看得见的 9 秒、看不见的四分之一、和永久占着的那几 GB
flowchart TB
    NEED["<b>一张卡装不下两套东西（32B、8 卡）</b><br/>• 训练时每卡要 66 GB 训练状态，还要跑参考模型前向<br/>• 生成时每卡要 8 GB 推理权重，加尽量大的 KV 池<br/>• 加起来约 126 GB，卡只有 80 GB"] --> SW["<b>于是每步换两次主人</b><br/>• 生成前：训练状态搬去 CPU，权重与 KV 池挂回 GPU<br/>• 训练前：反过来<br/>• 让渡只有三种做法：搬走、丢弃重建、不动"]
    SW --> G1
    subgraph G1["三层代价"]
        direction TB
        C1["<b>第一层：看得见的 9 秒</b><br/>• 一步两次切换搬 164 GB，主要走 PCIe<br/>• 步时间 5 分钟时占 3%；8B 可忽略，671B 也只有 4 秒<br/>• <b>搬运时间几乎从来不是放弃共置的理由</b>"] ~~~ C2["<b>第二层：看不见的四分之一</b><br/>• KV 池按启动时的 gpu_memory_utilization 一次性划定，共置默认 0.5<br/>• 8B 场景 KV 池 56 → 22 GB，并发 92 → 36，decode 吞吐 2600 → 1900 token/s<br/>• <b>生成时间多四分之一，远超切换的秒数——而它不出现在「切换耗时」里</b>"] ~~~ C3["<b>第三层：永久占着的那几 GB</b><br/>• CUDA Graph 池、两套 NCCL 缓冲、两个 allocator 保留的段默认都不让<br/>• 主机内存：8 卡 32B 要停 525 GB，一台机器的内存被吃掉一半"]
    end
    G1 --> EDGE["<b>所以边界画在这里</b><br/>• 该不该共置，看的是第二、三层还剩多少余量<br/>• 模型越大、回答越长，这两层涨得越快"]
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef mid fill:#e3f2fd,stroke:#1565c0;
    classDef small fill:#e8f5e9,stroke:#2e7d32;
    classDef big fill:#ffebee,stroke:#c62828;
    classDef res fill:#fff8e1,stroke:#f9a825;
    class NEED base;
    class SW mid;
    class C1 small;
    class C2 big;
    class C3 res;
    class EDGE mid;
```

**说明**：

- **第一层**在[第五章](#五一次切换的时间线verl-的-hybrid-worker)按动作逐项算，八个动作合计约 9 秒。它之所以小，是因为真正大的那块（49 GB 训练状态）走的是 PCIe 但只搬两次，而 KV 池的 30 GB 根本不搬——只是把物理页摘下挂回。
- **第二层**是本篇真正的主题，在[第六章](#六隐性代价)。它的性质和第一层完全不同：第一层是每步付一次的固定开销，第二层是**整个生成阶段每一秒都在付**的效率折扣。
- **第三层**也在[第六章](#六隐性代价)。它的特点是两种形态都要付——分离形态下训练池和推理池各自也有 CUDA Graph 和 NCCL 缓冲——所以它不参与共置与分离的比较，但它决定了 `gpu_memory_utilization` 最多能开到多少。
- **边界**在[第八章](#八适用边界)。判据不是「切换要几秒」，而是「把第二、三层扣掉之后，KV 池还剩不剩得下一波 rollout」。

### 4. 共置下一张卡上住着什么，换手时各怎么处理

下表列出 32B、8 卡共置下一张卡上的全部东西，按「换手时怎么处理」分组。第四列——**虚拟地址保不保留**——解释了为什么「丢弃再重建」在这里不是一件昂贵的事：

| 对象 | 谁管它 | 换手时怎么处理 | 虚拟地址 / 重建代价 | 32B 8 卡每卡 |
|---|---|---|---|---|
| 训练器的 fp32 参数分片 | FSDP + PyTorch caching allocator | 搬去 CPU 再搬回 | 地址会变，但没有别的东西持有它 | 16.4 GB |
| 梯度（fp32） | 同上 | 更新完直接释放，不搬 | 下一步反向时重新分配 | 16.4 GB（峰值） |
| Adam 两个动量 | 同上 | 搬去 CPU 再搬回 | 同参数分片 | 32.8 GB |
| 推理引擎的权重副本（bf16） | vLLM 的 `CuMemAllocator`（`weights` 标签） | sleep level 2 直接丢弃，唤醒后由权重同步写入新值 | **虚拟地址保留**，模型的 parameter 对象不用重建 | 8.2 GB |
| KV 池 | `ExtensibleKVCache`（vLLM 的可扩展 KV cache） | 丢弃物理页，唤醒时 map 新的物理页到同一地址并清零 | **虚拟地址保留**，块表不用重建；但内容没了 | 约 30 GB |
| prefix cache 的哈希表与引用计数 | 推理引擎的调度侧 | 整个清空 | 要重新填充，下一波请求全是 miss | 很小 |
| CUDA Graph 的显存池 | vLLM，捕获时固定 | **不动**（默认） | 地址不变才不用重捕获——这就是 sleep mode 存在的全部理由 | 1–3 GB |
| 两套 NCCL 通信器的缓冲 | 训练器与推理引擎各一份 | **不动**（默认） | 重建通信器要全组参与，代价远超省下的显存 | 几 GB |
| CUDA context | 驱动 | **不动** | — | 每进程几百 MB |
| 主机内存里的训练状态副本（可换页） | FSDP 的 offload | 常驻 CPU，不上卡 | — | 49.2 GB（在内存里） |

Table: 共置下一张卡上的十样东西：谁管它、换手时怎么处理、虚拟地址保不保留

**结论**：

1. **换手只有三种处理方式，而真正区分代价的是第四列**。「丢弃再重建」听起来最贵，实际上在这里最便宜——因为 CUDA 虚拟内存 API 让丢弃不改变地址，上层持有地址的东西（CUDA Graph、块表、parameter 对象）一个都不用重建。
2. **内容丢了但结构还在**。KV 池重新挂回来之后地址对、块表对，只是里面的字节已经不是原来的——所以切换的代价一半是「重新填充」（prefix cache 全 miss）而不是「重新分配」。权重区域也一样：挂回来时内容未定，要等权重同步把每个参数写一遍。
3. **「不动」那三行加起来约 5–8 GB**，是两套引擎共存的固定税。它既不属于训练侧也不属于推理侧，却从 `gpu_memory_utilization` 的余量里扣——这是为什么这个参数不能按「80 GB 减去权重」去估。

> [!NOTE] Java 经验参照：把内容丢掉但保留引用
>
> sleep mode 做的事情，在 Java 里恰好做不到：引用一定指向一个活对象，`SoftReference` 被清掉之后 `get()` 返回 null，每个调用方都得判空并走重建分支。CUDA 的虚拟内存 API 在这里给的正是 Java 没有的那一层——物理页摘掉、虚拟地址留着，于是 CUDA Graph、KV 块表、模型的 parameter 对象都不知道底下的内存换过一轮，一行重建代码都不用写。代价是安全性反过来了：拿到的地址读得通，内容却是垃圾，没有任何机制会告诉你这件事，必须由业务自己记住哪些区域醒来后需要重新写入（level 2 之后漏同步一个参数，就是难查的静默错误）。

### 5. 本文的章节安排

| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | 显存归属的账 | 每张卡上两方各要多少，哪些常驻，为什么放不下 |
| 三 | 推理引擎的让渡 | vLLM sleep / wake_up 与底下的两个分配器；SGLang 的 memory saver |
| 四 | 训练器的让渡 | FSDP / Megatron 的 offload 路径，主机内存，谁先谁后 |
| 五 | 一次切换的时间线 | verl hybrid worker 的动作序列与每步的秒数 |
| 六 | 隐性代价 | KV 池上限、CUDA graph、prefix cache、碎片与两个 allocator |
| 七 | 共置下的权重同步 | 同卡同步在各个模型尺寸下要几秒 |
| 八 | 适用边界 | 模型多大、回答多长、卡多少时该换分离 |
| 九 | 小结 | 要点、速查表、下一篇 |
| 十 | 自测 | — |

Table: 本文的章节安排

## 二、显存归属的账

### 1. 一张卡上的两套东西

共置形态下一张卡在一步里先后要放下（32B、8 卡、FSDP、vLLM TP = 8）：

| 训练时 | 字节 / 卡 | 生成时 | 字节 / 卡 |
|---|---|---|---|
| ① fp32 参数分片 | 16.4 GB | ⑤ 推理权重副本（bf16，TP = 8） | 8.2 GB |
| ② 梯度分片（fp32） | 16.4 GB | ⑥ KV 池 | 尽量大：0.5 × 80 − 8.2 − 激活 ≈ 30 GB |
| ③ Adam 两个矩 | 32.8 GB | ⑦ 推理激活峰值（profiling 定） | ~2 GB |
| ④ 参考模型 fp32 分片（只前向） | 16.4 GB（整份放卡上时；verl 默认逐层从 CPU 取） | ⑧ CUDA graph 池 | 1–3 GB（常驻） |
| 激活（8K micro-batch，重计算后） | 几 GB |  |  |
| 训练器 NCCL 缓冲、allocator 保留段 | 1–3 GB（常驻） | 推理引擎 NCCL 缓冲 | ~1 GB（常驻） |
| 小计 | ~84 GB + 激活 | 小计 | ~42 GB（受 0.5 上限） |

Table: 共置形态下一张卡在训练时与生成时各要放下的东西（32B、8 卡、FSDP、vLLM TP = 8）

训练侧的 ①–④ 全放卡上就已经超过 80 GB——**32B 在 8 卡上即便不共置，FSDP 也要 offload 优化器状态**（或者用 Megatron 的分布式优化器加 TP，每卡的状态字节相同但激活更省）。加上推理侧，两侧合计约 126 GB，每一步必须换手两次。

8B 的账要宽松得多：训练侧每卡 16 GB + 4 GB（参考模型 fp32），推理侧 16 GB 权重 + KV 池，两侧**加起来放得下**——但 KV 池想要尽量大，训练的激活也要空间，实际仍然换手，只是搬的少（64 卡时每卡每步 5 GB）。

### 2. 常驻的部分

有几样东西默认谁也不让，两种形态下都占着：

- **两个 CUDA context 与两套 NCCL 通信器**：训练器的进程组（FSDP 的 all-gather / reduce-scatter）与推理引擎的进程组（TP 的 all-reduce）是独立的，各有自己的缓冲区与 channel；两套通信器在两组进程里、同一批卡上，还可能互相干扰（[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)的 hang 一类）。vLLM 有实验开关 `enable_nccl_comm_suspend`，sleep 时用 `ncclCommSuspend` 放掉推理侧这一套的缓冲、唤醒时恢复，要 NCCL 2.29.7 以上。
- **CUDA graph 池**：vLLM 默认对一组 batch size 捕获 decode 的 CUDA graph，图里引用的中间缓冲在一个专用显存池里，这个池默认**不经过 `CuMemAllocator`**、sleep 时不动。verl 的 `rollout.cudagraph_capture_sizes` 让你只捕获小 batch（如 `[1, 2, 4, 8, 16, 32]`），或者 `enforce_eager: true` 干脆不用 CUDA graph——代价是 decode 每步的 kernel 启动开销回来（8B 上每步几毫秒，与 36 毫秒的带宽时间相比是 10% 量级）。另一条路是 vLLM 的 `sleep_mode_offload_cudagraph=True`：图捕获到 cuMem 池里，sleep 时备份到 CPU、唤醒时拷回原地址，不用重捕获；代价是一份锁页内存，TP 下每个 all-reduce 多一次拷贝（官方文档给的是 batch 为 1 时 decode 慢约 3%）。
- **allocator 的保留段**：PyTorch caching allocator 释放张量时并不把显存还给驱动，只是标记为可复用；这些"reserved but not allocated"的段对另一个 allocator是黑洞。所以切换前要 `torch.cuda.empty_cache()`；verl 在 worker 初始化末尾用的是更彻底的 `aggressive_empty_cache(force_sync=True)`（gc + synchronize + empty_cache）。

### 3. `gpu_memory_utilization` 的含义

`gpu_memory_utilization × 总显存` 是引擎自己全部占用的**上限**，权重、激活、CUDA graph 池、KV 池都算在里面。KV 池的大小在启动时分三步定下来：

1. **预留地址**：按预算估一个最大块数，只预留这么长的虚拟地址，不占物理显存；
2. **预热**：加载权重、跑几次满 batch 的前向、捕获 CUDA graph，量出激活峰值和真实的常驻占用；
3. **挂物理页**：用实测值算出块数，把物理页映射到地址区间的前一段。

$$\text{KV 池} = \min(\text{预算} - \text{已用},\ \text{空闲} - \text{余量}) - \text{激活峰值}$$

代入 8B、0.5：预算 40 GB，已用是 16 GB 权重，激活峰值 2 GB，KV 池 22 GB。

**块数从此固定**——sleep 是把这些块的物理页摘掉、wake 是挂回同样多的块，不会因为训练器让出了显存而变多。所以共置下 KV 池的大小由这个比例一次定死：0.5 意味着 KV 池最多 40 GB 减权重；训练侧 offload 得越干净，这个比例就能开得越高。vLLM 独占一张卡时建议不设这个参数（默认 1.0，全按实测来）；共置不行，**训练器之后还要占多少显存，vLLM 在启动时量不到**，必须靠这个比例留出来。verl 的默认仍是 0.5。

用[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的并发公式算它对生成的影响（8B、TP = 1、$$P + \bar L / 2 = 4.6\text{K}$$、$$k_{kv} = 128$$ KiB）：

| gpu_memory_utilization | KV 池 | 并发 c | decode 步 | 每卡 token/s | 8B 推理场景生成时间 |
|---|---|---|---|---|---|
| 1.0（独占一张卡，理想） | 56 GB | 92 | 35.6 ms | 2590 | 602 s |
| 0.85 | 50 GB | 83 | 32.8 ms | 2530 | 610 s |
| 0.7 | 38 GB | 63 | 26.9 ms | 2340 | 645 s |
| 0.5（verl 默认） | 22 GB | 36 | 18.9 ms | 1900 | 745 s |

Table: gpu_memory_utilization 对 KV 池、并发与生成时间的影响（8B、TP = 1）

第一行沿用《负载画像》的口径，整张卡留 10% 不用；其余三行按上面的公式，从预算里减去权重和 2 GB 激活峰值。

从 0.5 到 0.85，生成时间差 22%——**比切换的秒数大一个量级**。这是共置形态最该调的一个参数，调的前提是训练侧确实 offload 干净、并且给常驻部分留够余量（一般 8–10 GB）。

![gpu_memory_utilization 取 0.5 与 0.85 时一张 80 GB 卡的划分（8B、TP = 1）](/img/in-post/colocated-gpu-memory-utilization-split.svg)

**说明**：

- 这个比例乘的是整张卡的总显存，不是启动时的空闲显存；引擎自己的全部占用（权重、激活峰值、KV 池）都算在这份预算里（`vllm/v1/worker/utils.py` 的 `request_memory`、`extensible_kv_cache.py` 的 `measure_kv_cache_bytes`）。
- KV 池是预算减权重、减激活峰值后剩下的：0.5 时 40 − 16 − 2 = 22 GB，0.85 时 68 − 16 − 2 = 50 GB。CUDA graph 池按捕获后的实测占用也从预算里扣，图里没有单独画。
- 预算之外的部分引擎不碰。启动时卡上的空闲显存比预算还少，引擎不报错，而是按空闲显存定一个更小的 KV 池，**之后一直这么小**——所以 hybrid worker 的 `init_model()` 末尾先做一次 `aggressive_empty_cache`，让训练器在 vLLM 启动之前把缓存的段还给驱动。
- 0.85 时预算之外只剩 12 GB，训练器这边的常驻要全部放进去，再往上开就没有余量。

## 三、推理引擎的让渡：vLLM 的 sleep mode

### 1. 三个 level

vLLM 的 `LLM.sleep(level)` / `wake_up(tags)`（v1 引擎里落在 `EngineCore.sleep` → `Worker.sleep`）：

- **level 0**：只暂停调度器（请求照收不处理），显存不动；—— 换权重前"停一下"用
- **level 1**：权重拷到 CPU（pinned），KV 池丢弃；—— 醒来后还要用原来权重的场景（LoRA 的 base、MTP 草稿模型）
- **level 2**：模型参数与 KV 都丢弃，加载模型时分配的其他东西（buffer、普通属性、指针表）拷到 CPU；—— 参数马上要被新的覆盖：RL 共置的默认

verl 的 hybrid 模式默认 **level 2**（`_sleep_hybrid()`）：新权重反正要从训练器来，level 1 的 CPU 副本是白搬 8 GB、白占 8 GB pinned 内存。下面几种情况退回 level 1（`_resolve_sleep_level()`），共同点是**醒来后的同步补不齐被丢掉的参数**：

1. LoRA 只更新 adapter，base 权重不动，丢了没人补（设 `lora.resync_base=True`、每步重发 base 时可以用 level 2）；
2. MTP 的草稿模型由 vLLM 自己初始化，权重同步不保证覆盖它；
3. `vllm_sparse_nccl` 后端只发变化的元素，要在原来的权重上改；
4. NPU 上 vllm-ascend 低于 0.30。

### 2. 两个分配器：物理页摘下、虚拟地址不动

普通的 `cudaMalloc` 把虚拟地址与物理页一次分好，`cudaFree` 一起收回。vLLM 的 sleep mode 换成 CUDA 的**虚拟内存管理 API**（`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap` / `cuMemUnmap` / `cuMemRelease`），把两步拆开。权重和 KV 池各由一个分配器管，用的是同一套 API：

- **权重：`CuMemAllocator`**（`vllm/device_allocator/cumem.py`）。它用 PyTorch 的 `CUDAPluggableAllocator` 接进 `torch.cuda.MemPool`，在 `with allocator.use_memory_pool(tag="weights")` 的上下文里分配的所有张量都经它之手，并带一个标签。每次底层分配记一条：虚拟地址 → handle、标签、CPU 副本。
- **KV 池：`ExtensibleKVCache`**（`vllm/v1/worker/extensible_kv_cache.py`）。一次预留整段虚拟地址，物理页按 2 MiB 起的粒度映射到前 `num_committed_blocks` 个块。启动时块数能"预热完再定"，靠的就是它。

sleep 时权重这边按标签和 level 决定备份还是丢弃，KV 这边只丢；两边都 unmap：

```python title="gpu_worker.py、cumem.py、extensible_kv_cache.py：摘下与挂回（节选）"
# gpu_worker.py：Worker.sleep
        discardable = (
            self._discardable_parameters(self.model_runner.model)
            if level == 2
            else set()
        )
        ...
        if extensible_kv_cache is not None:
            extensible_kv_cache.release_physical()
        self.sleep_mode_backend.suspend(discardable)

# cumem.py：CuMemAllocator._put_to_sleep，对每条分配调一次
        if offload:
            if data.cpu_backup_tensor is None:
                data.cpu_backup_tensor = self._create_cpu_backup(data.handle[1])
            cpu_ptr = data.cpu_backup_tensor.data_ptr()
            self._copy(ptr, cpu_ptr, data.handle[1])
        ...
        try:
            self._unmap_and_release(data.handle)
        finally:
            data.is_asleep = True

# extensible_kv_cache.py：ExtensibleKVCache.recommit，唤醒时调
        num_blocks = self.num_committed_blocks
        self.num_committed_blocks = 0
        self.commit(num_blocks)
```

- `discardable` 是模型参数的地址集合，只在 level 2 时非空。`CuMemBackend.suspend` 要求备份 `weights`、`runtime`、`cudagraph` 三个标签的分配，但**只装着参数**的那些跳过备份、直接丢弃；level 1 时没有可跳过的，全部备份。
- `commit` 映射的新物理页先清零，块数和睡前一样多。

`wake_up(tags=["weights"])` 与 `wake_up(tags=["kv_cache"])` 可以**分开唤醒**——verl 的权重同步就利用了这一点：先只挂回权重区域、把新权重写进去、再挂回 KV 池，中间这段时间 KV 池的物理内存空着，留给训练器 all-gather 权重用。只唤醒一部分时调度器保持暂停，两部分都回来才恢复调度。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 430}}}%%
%% 图：weights 与 kv_cache 两个区域在一步里的映射状态（hybrid 模式，sleep level 2）
flowchart TB
    G["<b>生成中</b><br/>• weights：虚拟地址 + 物理页（8 GB）<br/>• kv_cache：虚拟地址 + 物理页（~30 GB）"]
    S["<b>sleep(level=2)</b><br/>• 两个区域都 cuMemUnmap + cuMemRelease<br/>• 物理页还给驱动，虚拟地址仍预留<br/>• 训练器拿到这 38 GB 物理显存"]
    W["<b>wake_up(tags=[weights])</b><br/>• weights：cuMemCreate + cuMemMap 回原地址，内容未定<br/>• kv_cache：仍只有虚拟地址<br/>• 训练器 all-gather 参数，经 IPC 写进 weights"]
    K["<b>wake_up(tags=[kv_cache])</b><br/>• kv_cache：新物理页映射回原地址并清零<br/>• reset_prefix_cache"]
    P["<b>持有这些地址的对象不用重建</b><br/>• CUDA graph<br/>• model.parameters()<br/>• KV 块表"]
    G --> S --> W --> K -- "下一步生成" --> G
    P -.- W
    P -.- K
```

因为 `ptr` 不变，三样东西得以幸存：

- **CUDA graph**：捕获时记下的是权重与中间缓冲的地址，地址不变图仍有效——这是 vLLM 官方文档里 sleep mode 的第一个设计目标，也是 RL 共置每步不用重新 warm up 几十秒的原因。
- **模型对象**：`model.parameters()` 的每个张量的 `data_ptr()` 不变，`load_weights` 直接往里写。verl 默认设 `VLLM_RELOAD_MODE=direct`，重载时也写进原来的存储，不换地址。
- **KV 块表**：块的地址不变，调度器不用重建元数据；但**块里的内容已经不是原来的**——所以要 `reset_prefix_cache()`。

![CuMemAllocator 与 ExtensibleKVCache 的记录、虚拟地址区间与物理页：睡眠前后](/img/in-post/colocated-trainer-rollout-cumem-mapping.svg)

**说明**：

- 权重一侧只画了一条装参数的记录；实际上一次底层分配一条，键就是 `cuMemAddressReserve` 返回的虚拟地址，`sleep()` / `wake_up()` 遍历全部记录。KV 一侧只有一段地址，`_handles` 记着映射进去的每一块物理页。
- ② 与 ③：两段地址都被摘掉物理页，差别只在 CPU 内存里留下什么——level 1 是整块权重的 `cpu_backup_tensor`，level 2 只有不含参数的那些分配（buffer 等）的副本。
- ④：`_create_and_map` 用原来的 `handle` 把新物理页映射回 `0xA…`；参数没有 `cpu_backup_tensor`，所以内容未定，等权重同步写入。`0xB…` 仍然没有物理页，但 `num_committed_blocks` 还在，下次 `recommit` 就按这个数挂回。

### 3. 唤醒后要补的两件事

地址和非参数状态由 vLLM 自己恢复，新映射的 KV 页也已清零，剩下两件事要调用方做：

1. **每个参数都要重新写一遍**。level 2 之后参数内容未定，权重同步漏掉一个就是难查的静默错误（见[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html#4-权重之外的权重)的「权重之外的权重」一节）。由参数算出来的张量（例如量化的派生表）保留的是旧值，要等重载结束时重算。训练中不变、也不想重发的参数，用 `sleep_preserve_parameter_names` 列出来，level 2 会给它们留 CPU 副本。
2. **prefix cache 要重置**。`sleep()` 在 level 1 以上会先中断请求、清空 prefix cache；verl 在每次 `wake_up()` 之后再调一次 `reset_prefix_cache()`，保证旧权重算出的块不会被命中。

### 4. SGLang：`torch_memory_saver`

SGLang 走同一条路，实现方式不同：`torch_memory_saver` 是一个 `LD_PRELOAD` 库，在 `with memory_saver.region(tag=...)` 上下文内**拦截 `cudaMalloc`**，底下同样换成 `cuMemCreate + cuMemMap`；`pause(tag)` / `resume(tag)` 对应 vLLM 的 sleep / wake_up。verl 的 SGLang 路径调用 `release_memory_occupation()` / `resume_memory_occupation(tags=["weights"] | ["kv_cache"])`，slime 也是这两个接口（`slime/ray/rollout.py` 的 `offload()` / `onload(tags)`）。机制层面两者一致：**按标签分区、物理页摘挂、虚拟地址不动**，这是两个推理引擎为 RL 共置提供的核心接口。

## 四、训练器的让渡：FSDP 与 Megatron 的 offload

### 1. FSDP 一侧

训练器让出的是 ①–④：参数分片、梯度、优化器状态、参考模型。verl 用两对函数搬前两类（`verl/utils/fsdp_utils.py`），梯度不搬：

- **offload_fsdp_model_to_cpu / load_fsdp_model_to_gpu**：fp32 参数分片（FSDP1 flat_param；FSDP2 逐 DTensor）
- **offload_fsdp_optimizer / load_fsdp_optimizer**：Adam 状态（参数本身就是 fp32，没有另一份主参数）
- **梯度**：optimizer step 之后由 `optimizer_zero_grad()` 直接释放

对应配置 `actor.fsdp_config.param_offload` / `optimizer_offload`（默认 `false`；共置的大模型配方几乎都开）。`TrainingWorker.to(device, model, optimizer, grad)` 是统一入口。v0.10.0 里它由 `train_mode()` / `eval_mode()` 两个上下文进出时自动调（`BaseEngineCtx._context_switch`）；调用方不传 `disable_auto_offload`，每次进出都搬：

- **old_log_prob**：actor 进 `eval_mode` 时参数 H2D 16.4 GB，出来时 D2H 16.4 GB
- **ref 前向**：ref 是 `forward_only`，固定走 FSDP2 `CPUOffloadPolicy`，前向时逐层 H2D，共 16.4 GB（`model_dtype` 同样默认 fp32），用完就丢；它的 `to()` 直接返回，不回搬
- **update_actor**：进 `train_mode` 时参数 + 优化器 H2D 49.2 GB；出来时先 `zero_grad` 释放梯度，再 D2H 49.2 GB
- **update_weights**：参数已经在 CPU。FSDP2 的 `get_per_tensor_param()` 逐参数 `.to(device).full_tensor()`，16.4 GB 的 fp32 分片逐个 H2D；后面那句 `to("cpu")` 什么也不搬

优化器状态**只在 `update_actor` 期间在卡上**——这是把 32B 塞进 8 卡的关键：前向阶段（old_log_prob、ref）只需要参数分片（fp32 存储，all-gather 后按 bf16 算）与激活，32.8 GB 的优化器状态可以留在 CPU。代价是每步多一对 32.8 GB 的往返（按 25 GB/s 至少 2.6 秒），以及主机内存。

FSDP2 的 `CPUOffloadPolicy` 是另一条路：由 FSDP 自己在每次 all-gather 前从 CPU 取、用完就丢，参数常驻 CPU。它把"搬"摊进了训练的每一层，每层的 all-gather 前多一次 H2D；对共置的好处是训练器在 GPU 上的常驻几乎为零，代价是训练 MFU 掉几个点。verl 对它做了兼容（`_uses_fsdp2_cpu_offload_policy`）：actor 默认走显式 offload，ref 因为只前向，固定用它（`CPUOffloadPolicy(pin_memory=True)`）。

### 2. 主机内存：哪些是锁页的

让出的东西停在主机内存里。8 卡 32B 共置的一台机器上，这笔账分两类（verl v0.10.0、vLLM v0.35.0）：

| 停在主机内存里的东西 | 大小 | 内存类型 | 出处 |
|---|---|---|---|
| actor 的参数分片 + 优化器状态：8 卡 × (16.4 + 32.8) GB | 394 GB | 可换页 | `verl/utils/fsdp_utils.py` 的 `offload_fsdp2_model_to_cpu`（`model.to("cpu", non_blocking=False)`）与 `offload_fsdp_optimizer`（`.to("cpu", non_blocking=True)`） |
| 参考模型（fp32）：8 卡 × 16.4 GB | 131 GB | 锁页 | FSDP2 的 `CPUOffloadPolicy(pin_memory=True)` |
| vLLM sleep level 1 的权重备份（若用，bf16）：8 × 8.2 GB | 66 GB | 锁页 | `CuMemAllocator` 的 `cpu_backup_tensor`；level 2 不备份参数，只剩 buffer 等非参数状态 |
| checkpoint engine 的 CPU 缓冲（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)） | 几到几十 GB | 看后端 |  |

Table: 8 卡 32B 共置一台机器的主机内存账：525 GB 里锁页的只有 131 GB

**说明**：

- **容量**：前两行合计 525 GB。一台 8 卡 H100 机器通常 1–2 TB 内存，要给它留出这一块。70B 在 8 卡上 16N = 1.1 TB 的训练状态，主机内存本身就放不下——这已经是共置的硬边界（第八章）。
- **速度**：25 GB/s 是锁页内存上 PCIe 拷贝的上限。可换页内存的 D2H / H2D 要在主机侧多一次拷贝，只有几 GB/s，所以 actor 那 49.2 GB 一对往返按 25 GB/s 算出的 2.0 s × 2 是下限；参考模型的逐层 H2D 走的是锁页内存。
- **锁页的限制**：锁页的 131 GB（用 level 1 时 197 GB）在 Linux 上受 `ulimit -l` 限制。
- **NUMA**：8 张卡挂在两个 socket 上，主机侧的缓冲落在哪个 NUMA 节点，决定 PCIe 拷贝走不走 <span class="inline-tip" data-tip="Ultra Path Interconnect，Intel 多路 CPU 之间的互联">UPI</span>。

![8 卡 32B 共置的一台机器：主机内存里停着的东西（可换页与锁页）与每张卡的换手搬运](/img/in-post/colocated-trainer-rollout-host-memory.svg)

**说明**：

- 主机内存的两根横条是 8 卡合计。生成段三样都停在主机：8 ×（32.8 + 16.4 + 16.4）= 525 GB，其中 actor 的 394 GB 在可换页内存里，锁页的只有参考模型的 131 GB。
- 训练段（`update_actor` 中）参数与优化器状态在卡上，主机空出 8 × 49.2 = 394 GB；参考模型的 131 GB 一直留在主机，前向时逐层取上卡。
- 箭头是每张卡的量，编号同「32B 共置一步里显存的两次换手」表：⑤–⑧ 是生成 → 训练，①② 是训练 → 生成。
- 一步里每张卡从主机上卡 98.4 GB（16.4 + 16.4 + 16.4 + 49.2），从卡回主机 65.6 GB（16.4 + 49.2），合计 164 GB。
- 虚线的权重备份在锁页内存里，只在 vLLM sleep level 1 时有；level 2 不留这一份。

### 3. Megatron 一侧

Megatron 的训练状态按 TP / PP / DP 切分，分布式优化器（`use_distributed_optimizer`）把 fp32 主参数与 Adam 状态按 DP 均分。verl 的 Megatron 引擎有对应的 `offload_megatron_model_to_cpu` / `offload_megatron_optimizer` / `offload_megatron_copy_params`，多了一样要搬的东西：分布式优化器持有的**参数的 fp32 副本**（`copy_params`）。字节数与 FSDP 相同（都是 16N 均分），搬运方式同为 PCIe。差别在并行布局：Megatron 一侧是 TP × PP 的分片，推理引擎一侧是 TP（可能不同度）× DP 的分片，权重同步的布局映射复杂得多——[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)。

### 4. 谁先谁后

一张 80 GB 的卡上，训练 → 生成的顺序不能错：

1. **训练器**：optimizer step 完成，退出 `train_mode`——`zero_grad` 释放梯度
2. **训练器**：同一个退出里 fp32 参数 + 优化器状态 D2H（49.2 GB）——之后卡上只剩训练器的常驻部分和推理引擎的常驻部分
3. **训练器**：empty_cache——把 caching allocator 保留的段真正还给驱动
4. **推理引擎**：wake_up(tags=["weights"])——8.2 GB 的权重区域挂回（空的）
5. **训练器**：参数分片逐个 H2D → all-gather → IPC → 推理引擎写入——卡上同时有推理权重 8.2 GB + 一个参数的完整张量 + 一个 bucket
6. **训练器**：`to("cpu")`——参数早在 CPU 上，什么也不搬；再 synchronize + empty_cache 一次，然后所有训练 rank 过一次 `barrier`
7. **推理引擎**：wake_up(tags=["kv_cache"])——最后挂 KV 池，因为它要"尽量大"
8. **推理引擎**：reset_prefix_cache

峰值由第 2、4、7 步的先后决定：训练器先把 49.2 GB 全部让出，再挂权重区域同步，最后才挂 KV 池——KV 池是最大的一块，必须等其他都让出来。第 6 步的 `barrier` 也是为它：唤醒由一个 rank 发起，却会在全部卡上挂回 KV 池，只确认自己这张卡清空了不够，别的卡还没让完就会 OOM。这是 v0.10.0 默认配置下 `update_actor` 加 `ActorRolloutRefWorker.update_weights()` 的顺序（第五章）。

对照：调用方给 `train_mini_batch` 传 `disable_auto_offload=True` 时，`train_mode` 退出不搬，fp32 参数分片留在卡上。这时是另一个顺序：优化器状态先手动 D2H（32.8 GB）→ 挂权重区域 → 直接拿卡上的参数 all-gather 同步（不用 H2D）→ `update_weights()` 第 3 步的 `to("cpu")` 才真把 16.4 GB fp32 参数 D2H → 挂 KV 池。`update_weights()` 里那句 offload 是为这种用法留的。

## 五、一次切换的时间线：verl 的 hybrid worker

### 1. `ActorRolloutRefWorker`

共置形态在 verl 里的具体形状是一个 worker 类同时持有三样东西——训练器、参考模型、推理引擎，外加一个管权重同步的 checkpoint engine：

| 成员 | 类型 | 说明 |
|---|---|---|
| `self.actor` | `TrainingWorker` | FSDP / Megatron 引擎 + 优化器 |
| `self.ref` | `TrainingWorker` | 同一引擎，只前向；LoRA 时与 actor 共用 base |
| `self.rollout` | `ServerAdapter`（vLLM / SGLang 各一个） | 推理引擎的句柄（server 模式下是对独立 server 进程的引用） |
| `self.checkpoint_engine` | `ColocatedCheckpointEngine`（naive 后端） | 共置默认后端；naive 时 `update_weights()` 不经过它，训练器直接经同卡的 CUDA IPC 把权重交给推理进程 |

Table: ActorRolloutRefWorker 持有的成员

![一张卡上的 hybrid worker 进程与 vLLM 的 WorkerProc 进程：对象、分配器与所指的显存](/img/in-post/colocated-trainer-rollout-hybrid-worker-process.svg)

**说明**：

- 一张卡上有两个进程：verl 的 hybrid worker（`ActorRolloutRefWorker`）和 vLLM 的 `WorkerProc`。`self.rollout` 是 `ServerAdapter`，只持有 `vLLMHttpServer` 这个 Ray actor 的句柄，推理模型不在 hybrid worker 进程里。
- 两个进程各有一个 PyTorch 缓存分配器；`CuMemAllocator`（管权重）和 `ExtensibleKVCache`（管 KV 池）只在 `WorkerProc` 里。
- `self.actor` 的参数分片与优化器状态让出时搬到主机的可换页内存，梯度直接释放；`self.ref` 走 `CPUOffloadPolicy(pin_memory=True)`，整份常驻主机的锁页内存，前向时一层一层取上卡。
- 两个 CUDA context、两套 NCCL 缓冲不归任何一个分配器，换手时不动。
- 右列四组不会同时放满：训练段用最上面一组，生成段用最下面两组。

`sync` 模式下（`trainer_sync.py`）控制器在两个钩子调它：样本取够后 `sleep_replicas()`，训练完 `update_weights()`。后者展开就是第四章第 4 节的序列（`engine_workers.py`，节选）：

```python title="engine_workers.py：update_weights() 的序列（naive 路径，略去 LoRA 与日志）"
        set_expandable_segments(False)
        get_torch_device().empty_cache()
        ...
        # 1. resume rollout memory (weights were released during sleep)
        if resume_weights:
            await self.rollout.resume(tags=["weights"])

        # 2. determine if we need a base weight sync (adapter path only)
        per_tensor_param, peft_config = self.actor.engine.get_per_tensor_param(
            layered_summon=self.layered_summon, base_sync_done=True
        )
        ...
        # 3. sync weights: For SGLang, we need base first (when needed), then adapter/merged
        await self.rollout.update_weights(
            per_tensor_param, peft_config=peft_config, base_sync_done=True, global_steps=global_steps
        )

        # 3. offload model to cpu
        if self.actor.engine.is_param_offload_enabled:
            self.actor.engine.to("cpu", model=True, optimizer=False, grad=False)
        get_torch_device().synchronize()
        get_torch_device().empty_cache()

        # 4. resume kv_cache
        if self.config.rollout.free_cache_engine:
            await asyncio.to_thread(torch.distributed.barrier)
            await self.rollout.resume(tags=["kv_cache"])
        ...
        set_expandable_segments(True)
```

`get_per_tensor_param()` 返回的是生成器，参数在第 3 步发送时才逐个上卡、all-gather。

`rollout.resume(tags)` 落到 vLLM server 的 `wake_up(tags)`，后者调 `engine.wake_up(tags)` 再重置 prefix cache（外挂 KV 存储是一起清空还是靠 `cache_salt` 隔开，由 `external_kv_cache_invalidation` 决定，默认清空）；`rollout.release()` 落到 `engine.sleep(level=2)`（hybrid）。注意 verl 用的是 `engine.wake_up()` 而不是 `collective_rpc("wake_up")`：前者经 DP 协调器广播到全部 EngineCore 进程，后者只到一个 DP 分片内的 TP worker——DP > 1 时用错了会有一半实例的权重没释放、训练反向时 OOM（代码注释里记着这个坑）。

### 2. 一步的显存时间线

把第二章的字节与本章的顺序合起来，32B、8 卡、一步（`sync` 模式）：

| 顺序 | 谁 | 做什么 | 字节 / 时间 |
|---|---|---|---|
| 1 | 推理引擎 | 生成中：权重 8.2 GB + KV 池 30 GB 在卡上 | |
| 2 | 推理引擎 | 长尾结束 → `sleep(level=2)`：unmap 权重 + KV | ~0.1 s |
| 3 | 主机 → 训练器 | 进 `eval_mode`：参数分片 H2D | 16.4 GB，0.7 s |
| 4 | 训练器 | `old_log_prob` 前向（fp32 分片，all-gather 后按 bf16 算） | |
| 5 | 训练器 → 主机 | 出 `eval_mode`：参数分片 D2H | 16.4 GB，0.7 s |
| 6 | 主机 → 训练器 | ref 前向：`CPUOffloadPolicy` 逐层 H2D，用完就丢 | 16.4 GB，0.7 s |
| 7 | 主机 → 训练器 | 进 `train_mode`：参数分片 + 优化器状态 H2D | 49.2 GB，2.0 s |
| 8 | 训练器 | `update_actor`：前向 + 反向 + step | |
| 9 | 训练器 → 主机 | 出 `train_mode`：`zero_grad` 释放梯度，参数 + 优化器状态 D2H | 49.2 GB，2.0 s |
| 10 | 训练器 | `empty_cache`；`expandable_segments` off | |
| 11 | 推理引擎 | `wake_up(["weights"])`：cuMemMap 8.2 GB 空区域 | |
| 12 | 主机 → 训练器 → 推理引擎 | 逐参数分片 H2D → all-gather（NVLink）→ IPC bucket → `load_weights` | 16.4 GB H2D，~2.7 s |
| 13 | 训练器 | `to("cpu")`：参数已在 CPU，不搬；`empty_cache`；全部 rank `barrier` | |
| 14 | 推理引擎 | `wake_up(["kv_cache"])`：cuMemMap 30 GB；`reset_prefix_cache` | |
| 15 | 推理引擎 | 下一步生成开始 | |

Table: 共置一步的显存时间线（verl v0.10.0 默认）：推理引擎 sleep 让出显存，训练器搬入参数与优化器状态做更新，再唤醒引擎同步权重

{% include anim.html name="colocated-trainer-and-rollout-engine-memory-handoff-step-timeline" title="一张卡的 HBM 与主机内存在共置一步里的逐步演示（32B、8 卡，每卡真实字节数）" %}

**说明**：

- 每行一个动作，只画这一刻变了的格子。左六列是这张卡的 HBM，右两列是主机内存里本卡的那份。
- 0xA…、0xB… 两列从头到尾是同一段虚拟地址：第 2 行摘下物理页（虚线框），第 9、14 行把新物理页映射回来，第 12 行 `load_weights` 往同一个地址里写。
- 训练器这边的搬运全走 PCIe：进出 `eval_mode` 各 16.4 GB，ref 逐层 16.4 GB，进出 `train_mode` 各 49.2 GB，同步时 fp32 分片再上卡 16.4 GB，合计 164 GB。

把这张表按阶段画成一张卡上的显存占用（常驻与激活的高度是示意量级）：

![32B、8 卡共置：一张卡在一步各阶段的显存占用](/img/in-post/colocated-trainer-rollout-memory-per-phase.svg)

**说明**：

1. update_actor 那一列贴着 80 GB：fp32 参数、梯度各 16.4 GB，Adam 状态一项就是 32.8 GB，所以 32B 在 8 卡上必须开 `optimizer_offload`，让它只在这一段上卡。
2. 生成那一列上面空着三十多 GB：训练器已经全部让出，但 KV 池的块数在启动时按 `gpu_memory_utilization = 0.5` 的上限定死，空出来的显存推理引擎用不上。这一块空白就是第六章第 1 节说的共置真实代价。

搬运合计约 9 秒，其中 4 秒是进出 `train_mode` 那一对 49.2 GB 的往返（Adam 状态占 2.6 秒）。三个可以省的地方：

- **优化器状态不 offload**：如果卡放得下（8B、70B 在 64 卡以上），关掉 `optimizer_offload`，省 2.6 秒——但 32B 在 8 卡上放不下，没有选择。
- **ref 与 actor 共用 base**：LoRA 训练时 ref 就是 base 权重，不用单独一份；全参训练下 ref 每步 16.4 GB 的逐层 H2D 可以改成常驻（若放得下）或与 old_log_prob 前向合并调度。
- **重叠**：D2H 可以与前一段计算重叠（用独立 stream、非阻塞拷贝），vLLM 的 `wake_up(["weights"])` 可以与优化器状态的 D2H 重叠——verl 目前是顺序执行的，代码里有 TODO。

### 3. 与步时间的比例

| 场景 | 切换搬运 / 卡 | 时间 | 步时间（同步共置） | 占比 |
|---|---|---|---|---|
| 8B 推理，64 卡 | 5 GB | 0.2 s | 810 s | 0.02% |
| 32B 推理，8 卡，opt offload | 164 GB | 9 s | 约 300 s（小 B） | 3% |
| 32B 推理，64 卡，无 opt offload | 12 GB | 0.5 s | 2400 s | 0.02% |
| DeepSeek-V3 规格，256 卡 | 105 GB | 4.2 s | 650 s | 0.6% |
| 8B 对话，16 卡 | 20 GB | 0.8 s | 111 s | 0.7% |

Table: 各场景的切换搬运量、时间与占步时间的比例

**没有一行超过 3%**。切换的搬运时间在任何合理配置下都不是瓶颈；把它压到 0 也换不回多少墙钟。共置的代价在下一章。

## 六、隐性代价

### 1. KV 池的上限

第二章第 3 节算过：`gpu_memory_utilization` 从 0.5 到 0.85，8B 场景的生成时间从 745 秒降到 610 秒。这个参数在共置下能开多大，取决于生成阶段卡上还剩什么：

- **常驻（训练器侧）**：CUDA context ~0.5 GB · NCCL 缓冲 ~1 GB · caching allocator 残余 ~1–2 GB
- **常驻（推理侧）**：CUDA graph 池 1–3 GB · NCCL 缓冲 ~1 GB
- **若 param_offload 关**：fp32 参数分片 16.4 GB（32B/8 卡）或 4 GB（8B/8 卡）
- **若 optimizer_offload 关**：+32.8 GB （32B/8 卡）或 8 GB（8B/8 卡）

留在卡上的越多，比例越低：

$$\text{上限} \approx 1 - \frac{\text{训练侧留在卡上的参数与优化器状态} + \text{常驻与余量（约 8 GB）}}{80}$$

按这个式子估算，实际的边界要自己试：

| 训练侧让出了什么 | 32B / 8 卡 | 8B / 8 卡 | 8B / 64 卡 |
|---|---|---|---|
| param 与 optimizer 两个 offload 都开 | 0.85 | 0.85 | 0.85 |
| 只开 param offload（Adam 状态留在卡上） | 0.5 | 0.8 | 0.85 |
| 都不开 | 0.2–0.3 | 0.75 | 0.85 |

Table: 训练侧让出多少，决定推理侧的 `gpu_memory_utilization` 能开到多少

**这是共置形态里对墙钟影响最大的一个旋钮**，值得在 8 卡上逐档试、看 `timing_s/gen` 与 OOM 的边界。

> [!NOTE] Java 经验参照：两个 JVM 抢同一台机器的内存
>
> 一张卡上的两个进程各有一个 allocator（训练器进程的 PyTorch caching allocator、`WorkerProc` 进程里 vLLM 的虚拟内存分配器），互不知情——这和一台机器上跑两个 JVM 是同一个局面。JVM 做完 GC 后堆里空了，已提交的内存却不一定还给操作系统，另一个进程照样申请不到；caching allocator 释放张量后保留着段，也是这样。差别在出错时能不能看懂：这里报的是 CUDA OOM，报在来申请的那个进程里，栈往往指向一个无关的 kernel，占着显存的那个进程没有任何异常，而且**没有任何一方会替你回收对方的段**——所以切换前后得显式 `empty_cache`、开关 `expandable_segments`，把「归还」写成代码里的一步。

### 2. CUDA graph

vLLM 在启动时按 `cudagraph_capture_sizes`（默认从 1 到 `max_num_seqs` 的一组 batch size）为 decode 捕获 CUDA graph，捕获本身几十秒到一两分钟（第一次生成前的 warm up）。有了 sleep mode 的地址保持，**sleep / wake 不需要重捕获**——这是共置每步只花几秒而不是几分钟的前提。代价是图的中间缓冲池常驻显存（默认不随 sleep 让出），大 batch 的图占得多；`cudagraph_capture_sizes: [1, 2, 4, 8, 16, 32]` 一类的配置把池压到 1 GB 以下，代价是并发超过 32 的 decode 步走 eager 模式——而 RL rollout 的并发几乎总是超过 32。所以实际的取舍是：**要么给 CUDA graph 池留 2–3 GB、要么接受高并发下 decode 变慢 10% 左右**。`enforce_eager: true` 是后者的极端。

### 3. prefix cache

权重换了，KV 里的内容全部作废，`reset_prefix_cache()` 是必须的。它的代价在两处：

- **同一 prompt 的 $$G$$ 条回答共享 prompt 的 KV**——这是 GRPO 里 prefix cache 的主要用处（[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)算过它省显存不省 FLOP）。一步之内不受影响，因为 reset 只在步边界。
- **部分 rollout**（`colocate_async` 模式）：被中断的序列在新权重下续接时，已生成的前半段必须**重新 prefill**——它的 KV 是旧权重算的，不能用。一条 8K 长的序列被中断，续接时先付 8K token 的 prefill（$$2N \times 8\text{K}$$），是 0.13 PFLOP（peta floating point operations，10^15 次浮点运算），一次同步中断 300 条就是 39 PFLOP，8 张 H100 上约 10 秒。它是部分 rollout 的固有开销，[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)再算。

### 4. 两个 allocator、一块 HBM

两个分配器各在哪个进程里、各管卡上的哪几块，见「一张卡上的 hybrid worker 进程与 vLLM 的 WorkerProc 进程：对象、分配器与所指的显存」一图（[第五章第 1 节](#1-actorrolloutrefworker)）。

训练器用 PyTorch 的 caching allocator，推理引擎的权重用 `CuMemAllocator`、KV 池用 `ExtensibleKVCache`，底下都是 cuMem 接口（vLLM 自己的激活仍走 caching allocator）。两者在同一块物理显存上交替，问题有三个：

- **保留段**：caching allocator 释放的段不还给驱动，`wake_up` 时 `cuMemCreate` 拿不到物理页就 OOM——所以唤醒前要 `empty_cache`。
- **`expandable_segments`**：PyTorch 的这个选项让 caching allocator 用 `cuMemMap` 把段按需扩展，对变长序列的训练能显著减少碎片；但它与 vLLM 各自用 cuMem 接口映射同一张卡的物理页，verl 的做法是**唤醒推理引擎前关掉、挂回 KV 池后再开**（`set_expandable_segments(False/True)`），让两套 cuMem 操作不在同一时段进行。
- **碎片**：训练一步的变长 micro-batch 让 caching allocator 留下大小不一的空洞；一步之后 `empty_cache` 归零，所以碎片不跨步累积，但**一步之内**训练的峰值要按"有碎片"估——这是 32B/8 卡这种贴着边跑的配置常见的 OOM 来源：第 1 步能过、第 37 步因为回答变长了不能过。

### 5. 隐性代价的合计

| 代价 | 体现在哪 | 量级（8B 推理场景） |
|---|---|---|
| KV 池上限 0.5 | 生成时间 | +24%（745 vs 602 s） |
| CUDA graph 池常驻 | KV 池再小 1–3 GB | +2–5% 生成时间 |
| prefix cache 重置 | 部分 rollout 的重 prefill | 300 条 8K 约 39 PFLOP / 步 |
| 两个 allocator | OOM 风险、empty_cache 的同步 | 每步几百 ms + 排障成本 |
| 主机内存 | 容量、NUMA | 32B/8 卡 525 GB（其中锁页 131 GB） |
| 切换搬运 | 墙钟 | 0.2–9 s / 步，约 3% 以内 |

Table: 隐性代价的合计

**排在最前面的是 KV 池上限**，它不是切换的代价，是"两方常驻的东西加起来"的代价。

## 七、共置下的权重同步

共置下训练器与推理引擎在同一张卡上，新权重不走网络：训练器逐参数 all-gather 成完整张量，装进 bucket（默认 2048 MB），经 CUDA IPC 交给同卡的推理 worker。这条同卡的路径（all-gather + CUDA IPC 分桶）见[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html#3-同一张卡cuda-ipc)的「CUDA IPC（同卡）」一节，这里只算它在共置下的代价。

verl 的 bucket 按训练器参数的 dtype 原样发送（`BucketedWeightSender` 的注释：不在这里强转 bf16，由推理侧 `load_weights` 按需转换），默认 fp32 下字节数是 bf16 的两倍：8B 场景全模型 32 GB，all-gather + IPC 约 0.6 秒；32B 131 GB，约 2 秒；DeepSeek-V3 规格 1.34 TB bf16 要几十秒——这时 all-gather 本身成了瓶颈（每卡接收 1.3 TB 的 31/32），MoE 的专家权重要再按 EP 布局 gather 再重切（这层布局映射[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)讲过）。共置的"同步在卡内"这个优点，在几百 B 的 MoE 上打了折扣。

## 八、适用边界

### 1. 三条硬边界

- **放得下**：训练侧的峰值（参数 + 梯度 + 优化器状态 + 激活）与推理侧的常驻部分同时在一张卡上时不能超过 80 GB，训练状态可以 offload 但主机内存要放得下。经验公式：$$16N / n_{train} + \text{激活} \le 70$$ GB，且 $$16N \le$$ 主机内存的一半。70B 要 ≥ 16 卡（每卡 70 GB）实际 ≥ 32 卡；DeepSeek-V3 规格 671B 要 ≥ 256 卡且训练侧 FP8。
- **两侧的并行配置能共存**：推理引擎的 TP 度与训练器的 TP × PP 在同一组卡上各建进程组，卡数必须相同；推理侧想用 EP × DP 而训练侧是 TP × PP × EP 时，EP 度不同要在权重同步里重切——可以做，但每一步都做。
- **长尾占比**：共置的长尾浪费是全部卡 × 长尾时间（[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)），$$f > 0.4$$ 时应至少换 `colocate_async`。

### 2. 一张决策表

| 模型 | 卡数 | 训练侧 offload | gpu_memory_utilization | 结论 |
|---|---|---|---|---|
| 8B | 8–64 | 不需要 | 0.75（8 卡）– 0.85（64 卡） | 共置，几乎无税 |
| 32B | 8 | param + optimizer | 0.8 | 共置可行，切换约 9 s / 步，显存贴着边 |
| 32B | 64 | 不需要 | 0.8 | 共置，与 8B 同 |
| 70B | 8 | — | — | 放不下（训练状态 141 GB / 卡） |
| 70B | 32–64 | param（optimizer 可不开） | 0.7 | 共置可行；TP 度两侧都要 ≥ 2 |
| DeepSeek-V3 | 256+ | FP8 训练 + EP | 0.7 | 共置能跑，但同步几十秒、EP 重切每步做——多数团队分离 |

Table: 一张决策表

### 3. 何时换分离

共置该换分离的信号，按出现顺序：

1. `gpu_memory_utilization` 开不到 0.7 且 `timing_s/gen` 占步时间七成以上——KV 池上限在拖生成；
2. 步与步之间 OOM 时有时无——两个 allocator 的碎片贴着边；
3. 长尾（最长回答 vs 平均回答）占生成时间四成以上——先试 `colocate_async`，不够再分离；
4. 训练侧想换 Megatron 的 TP × PP × EP、推理侧想用不同的 EP 度——布局每步重切的代价开始接近同步本身；
5. 卡数到 128 以上——共置的长尾浪费按卡数放大，分离的配比与跨机同步开销不随卡数变。

分离不是免费的：它要跨机同步权重（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)）、要定配比（[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)）、要接受至少一步的 off-policy（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）。但它把本篇的全部问题——显存归属、KV 池上限、两个 allocator、主机内存——**一次性消掉**：推理引擎独占自己的卡，`gpu_memory_utilization` 可以开到 0.9 以上（verl 用 `standalone_gpu_memory_utilization` 单独设，给权重传输的缓冲留一点），CUDA graph 常驻无所谓，训练器的 offload 只为放下自己。

## 九、本文小结

### 1. 要点回顾

- 共置形态下一张卡在一步里换两次主人：训练时 16N 均分的训练状态 + 参考模型，生成时推理权重副本 + KV 池；32B/8 卡两侧合计约 126 GB，必须换手。
- 让渡有三种做法：**搬到 CPU**（FSDP / Megatron 的 offload、vLLM sleep level 1 的权重）、**丢弃再重建**（vLLM level 2 的权重、KV 池——新权重反正要来）、**不动**（CUDA graph 池、NCCL 缓冲、CUDA context；前两样 vLLM 有开关可以让，默认不开）。
- vLLM 用 CUDA 虚拟内存 API 把物理页摘下而**保留虚拟地址**（权重归 `CuMemAllocator`，KV 池归 `ExtensibleKVCache`），所以 CUDA graph、模型对象、KV 块表都不用重建；权重与 KV 池两个区域能分开唤醒——verl 先挂权重、同步、offload 训练器参数、最后挂 KV 池。SGLang 的 `torch_memory_saver` 同一机制。
- 切换的搬运时间在任何合理配置下 **< 3%**（32B/8 卡按 25 GB/s 的链路上限约 9 秒，其中 4 秒是进出 `train_mode` 的 49.2 GB 往返；actor 的 offload 落在可换页内存，实际比这慢），不是共置的真实代价。
- 真实代价是**常驻部分挤掉的 KV 池**：`gpu_memory_utilization` 0.5 让 8B 的生成时间多四分之一；训练侧 offload 干净、CUDA graph 只捕获小 batch，可以开到 0.8–0.85——这是共置最值得调的旋钮。
- 其余隐性代价：prefix cache 每步重置（部分 rollout 要重 prefill 已生成部分）、两个 allocator 的保留段与 `expandable_segments` 冲突（`empty_cache`、开关切换）、主机内存（32B/8 卡 525 GB，其中锁页的只有参考模型的 131 GB）。
- 共置下权重同步走同卡：逐参数 all-gather → 2048 MB bucket → CUDA IPC → 推理 worker 取 TP 分片；峰值一个 bucket 加一个完整参数，按 verl 默认的 fp32 发送 8B 0.6 秒、32B 2 秒、几百 B 的 MoE 几十秒。
- 边界：放得下（$$16N / n \le 70$$ GB 且主机内存够）、两侧并行配置能共存、长尾占比 < 0.4；卡数上百后共置的长尾浪费按卡数放大，该分离。

### 2. 速查表

| 项 | 公式 / 做法 | 本篇的数字 |
|---|---|---|
| 切换字节 / 卡 | verl 默认训练器参数 fp32（4 字节 / 参数）<br/>生成 → 训练：4N/n × 2（old_log_prob 前后）+ 4N/n（ref 逐层）+ 12N/n（若 optimizer offload；否则 4N/n）<br/>训练 → 生成：12N/n（或 4N/n）D2H + 4N/n（同步时逐片 H2D） | 合计 40N/n（optimizer offload；否则 24N/n）：32B/8 卡 164 GB |
| 切换时间 | 字节 / 25 GB/s（PCIe 锁页内存的上限，算出的是下限） | 8B/64 卡 0.2 s · 32B/8 卡 9 s · V3/256 卡 4.2 s |
| KV 池 | gpu_memory_utilization × M − 推理权重 − 激活峰值 − CUDA graph 池（预热后实测）；块数启动时定死 | 8B、0.5：22 GB |
| 并发 c | KV 池 / ((P + L̄/2) k_kv) | 0.5 → 0.85 让 8B 生成时间 745 → 610 s |
| sleep level | 2（参数丢弃、其余备份，RL 默认）· 1（权重备份到 CPU：LoRA、MTP、稀疏增量）· 0（只停调度） |  |
| wake 顺序 | 训练器在 update_actor 退出时已全部 offload → weights → 同步权重 → kv_cache → reset_prefix_cache | `disable_auto_offload=True` 时：同步完再 offload 训练器参数 |
| 同步（共置） | all-gather（NVLink）+ 2048 MB bucket × CUDA IPC；峰值 1 bucket + 一个完整参数 | 4N（fp32 发送）/ 卡内带宽 ≈ 8B 0.6 s |
| 主机内存 | n_卡 × 每卡 offload 字节；锁页的只有参考模型（和 level 1 的权重备份） | 32B/8 卡 525 GB，其中锁页 131 GB |

Table: 共置形态的速查表

### 3. 下一篇

显存换手只有共置才有；只有异步才有的问题是样本过期。本篇的边界里有一条"长尾占比超过四成就换 `colocate_async`"：训练器不再等最长的那条回答，被中断的序列在新权重下续接，进入训练的样本就不全是当前权重生成的了。《异步与 off-policy》讨论这件事：

> **同步的墙拆掉之后，进入训练的样本在哪几处偏离了当前策略？为了量出并修正每一处，系统要多记什么、多算什么，各付多少代价？**

《异步与 off-policy》——把同步的墙拆掉之后要补什么。

**实践建议**：在 8 卡上用 verl 的 `sync` 模式跑一个 7B–32B 的 GRPO，打开 `VERL_LOGGING_LEVEL=DEBUG` 看 `log_gpu_memory_usage` 在 "Before resume weights / After update_weights / After resume kv_cache" 三个点的输出，与第二章的账对一遍；然后把 `gpu_memory_utilization` 从 0.5 逐档提到 OOM 的边界，记录每档的 `timing_s/gen`——这条曲线就是你这个配置下共置的真实代价。

## 十、自测

1. 32B、8 卡共置，训练 → 生成的切换搬多少字节 / 卡、走什么链路、多久？5 分钟一步时占比多少？

   <details markdown="1"><summary>答案</summary>

   verl 默认训练器参数是 fp32。优化器状态也 offload 时，`update_actor` 一结束参数 + 优化器状态 $$12N/8 \approx 49$$ GB D2H（梯度直接释放），同步时 fp32 参数分片再逐片 H2D 16.4 GB，走 PCIe，按锁页内存 25 GB/s 的上限算至少 2.6 秒（actor 的 offload 在可换页内存，实际更慢），加 NVLink all-gather + IPC 约 2 秒。生成 → 训练还有 old_log_prob 前后各 16.4 GB、ref 逐层 16.4 GB、update_actor 前 49.2 GB。整步约 164 GB、9 秒（4 秒是进出 `train_mode` 那一对往返），占 300 秒的 3%。

   </details>

2. vLLM sleep level 0 / 1 / 2 各做什么？RL 默认用哪个、为什么？

   <details markdown="1"><summary>答案</summary>

   0：只停调度、显存不动；1：权重备份到 CPU、KV 丢弃（LoRA、MTP 头这类同步不覆盖的部分需要）；2：模型参数与 KV 丢弃，buffer 等非参数状态备份到 CPU（新参数反正每步要同步进来，不必备份）——RL 默认 level 2。

   </details>

3. vLLM 的 sleep 为什么要“保留虚拟地址、只摘物理页”？如果直接 `del` 模型重建会怎样？

   <details markdown="1"><summary>答案</summary>

   CUDA graph 里烧的是虚拟地址、KV 块表存的是地址、模型对象持有 tensor——地址不变就都不用重建；重建要重新 profile、重捕获几十张 CUDA graph、重建块表，几十秒到分钟级，且碎片风险。SGLang 的 `torch_memory_saver` 同理。

   </details>

4. `gpu_memory_utilization` 从 0.5 调到 0.85，8B 的生成时间怎么变？什么条件下能开这么高？

   <details markdown="1"><summary>答案</summary>

   KV 池扩大近两倍、并发 $$c$$ 翻倍、波数减半，生成时间 745 → 610 秒；条件：训练侧状态 offload 干净（生成期间几乎不占显存）、CUDA graph 只捕获小 batch（graph 池小）、NCCL 缓冲与激活峰值留够。

   </details>

5. 共置形态的边界条件是什么？超出后该怎么办？

   <details markdown="1"><summary>答案</summary>

   训练状态放得下：$$16N/n \le 70$$ GB 且主机内存够（32B / 8 卡要 525 GB，其中锁页 131 GB）；两侧并行配置能在同一组卡上共存；长尾占比 < 0.4（否则训练器等长尾的浪费太大）；卡数上百后长尾浪费按卡数放大——该转分离 / 异步。

   </details>

[^q0]: 32B / 8 卡：训练时每卡持有 $$16N/8 \approx 66$$ GB 的训练状态（verl 默认 fp32 参数 4 + 梯度 4 + Adam 8 字节 / 参数）加参考模型；生成时要放推理权重副本（TP8 每卡 8 GB）+ KV 池，两侧合计约 126 GB，必须换手。训练 → 生成：`update_actor` 一结束，参数和优化器状态一起 offload 到主机的可换页内存（$$12N/n$$，梯度直接释放；优化器不 offload 时只有 $$4N/n$$），同步时参数再逐片 H2D $$4N/n$$；生成 → 训练：old_log_prob 前后参数各搬一次 $$4N/n$$、ref 逐层 H2D $$4N/n$$、update_actor 前载入 $$12N/n$$。一步合计 $$40N/n \approx 164$$ GB，按 PCIe 锁页内存 25 GB/s 的上限算，加上同步约 **9 秒**（其中 4 秒是进出 `train_mode` 的往返；可换页内存实际更慢，这是下限）。让渡的三种做法：搬到 CPU（FSDP / Megatron offload、vLLM sleep level 1 的权重）、丢弃再重建（level 2 的权重、KV 池）、不动（CUDA graph 池、NCCL 缓冲）；vLLM 的 sleep mode 摘掉物理页但保留虚拟地址，所以 CUDA graph、模型对象、KV 块表都不用重建。详见[第二](#二显存归属的账)至[五章](#五一次切换的时间线verl-的-hybrid-worker)。
[^q1]: 约 **3%**——切换不是共置的真实代价。真实代价是常驻部分挤掉的 KV 池：`gpu_memory_utilization` 0.5 让 8B 的生成时间多四分之一（745 → 610 秒是 0.5 → 0.85 的差）；训练侧 offload 干净、CUDA graph 只捕获小 batch 时可以开到 0.8–0.85，是共置最值得调的旋钮。其余隐性代价：prefix cache 每步重置、两个 allocator 的保留段冲突。详见[第六章](#六隐性代价)、[第八章](#八适用边界)。
