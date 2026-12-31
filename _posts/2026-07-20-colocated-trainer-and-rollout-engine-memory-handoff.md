---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（07）：共置——训练器与推理引擎在同一组 GPU 上共存"
subtitle: "Colocation: Handing GPU Memory Back and Forth Between Trainer and Rollout Engine"
tags: [RL, verl, vLLM, FSDP, CUDA, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-07-20
---

> **更新 @2026-12-30**：按 vLLM v0.35.0、verl v0.10.0 核对。vLLM 的 KV 池默认改由可扩展 KV cache（extensible KV cache）管理，不再经过 `CuMemAllocator`：先预留虚拟地址，预热之后按实测的空闲显存定块数，`gpu_memory_utilization` 只是上限。sleep level 2 只丢模型参数，其余状态自动备份。CUDA graph 池和 NCCL 缓冲默认仍常驻，但有了让出的开关。

[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)的几种排法里，只有共置让训练器和推理引擎轮流用同一组卡，显存换手是它独有的问题。

以一个 32B 的模型在 8 张 H100 上做 GRPO 为例。训练时每张卡要放 66 GB 的训练状态（16 字节 / 参数，均分到 8 卡），还要跑参考模型的前向；生成时每张卡要放 8 GB 的推理权重，再加尽量大的 KV 池。两样加起来约 126 GB，卡只有 80 GB，所以每一步里显存要**换两次主人**。

换手本身不贵：一步两次切换搬 164 GB 左右，约 9 秒，步时间 5 分钟时占 3%。贵的是另一件事：两方都有一些东西留在卡上不走，推理引擎只能拿到一部分显存做 KV 池，**整个生成阶段都因此变慢**，而「切换耗时」这个指标里看不到它。

本篇的核心问题：

> **一个 32B 模型在 8 卡共置。每步开始生成前要把 16 字节/参数的训练状态搬走、把 KV 池建起来，训练前再反过来。每个动作搬多少字节、走哪条链路、要几秒？[^q0] 步时间 5 分钟时这是 2% 还是 20%？[^q1]**

版本：vLLM v0.35.0（`vllm/device_allocator/cumem.py`、`vllm/v1/worker/extensible_kv_cache.py`、`vllm/v1/worker/gpu_worker.py`）、verl v0.10.0（`verl/workers/engine_workers.py`、`verl/workers/rollout/vllm_rollout/`）、PyTorch v2.14.0 的 FSDP2。硬件按 H100 SXM：80 GB HBM3、NVLink 节点内 450 GB/s 单向、PCIe Gen5 x16 到 CPU 的拷贝按锁页（pinned）内存上实测的 25 GB/s 算（标称 64 GB/s）。25 GB/s 是这条链路的上限：verl 的 actor offload 落在可换页内存，主机侧要多一次拷贝，实际更慢，所以本篇按它算出的搬运秒数都是下限。

## 一、总览

本篇按**账 → 机制 → 代价 → 边界**组织：第二章算一张卡上两方各要多少显存、为什么放不下；第三、四章分别讲推理引擎和训练器怎样让出显存；第五、六章算代价，先算看得见的切换秒数，再算切换之外的代价；第七章据此划出共置的适用边界。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先算显存放不下，再看两方怎样让渡，再算两类代价，最后划边界
flowchart TB
    C2["<b>显存归属的账（第二章）</b><br/>• 一张卡上的两套东西，换手时各怎么处理<br/>• 哪些东西一直占着<br/>• gpu_memory_utilization 的含义"]
    subgraph YIELD["两方怎样让出显存（第三、四章）"]
        direction TB
        C3["<b>推理引擎的让渡（第三章）</b><br/>• 为什么不能直接 free<br/>• 摘物理页、留虚拟地址<br/>• 三个 sleep level，唤醒后要补的事"]
        C4["<b>训练器的让渡（第四章）</b><br/>• FSDP 与 Megatron 的 offload<br/>• 主机内存：哪些是锁页的"]
        C3 -- "推理侧让出来了，训练侧怎么让" --> C4
    end
    subgraph COST["共置的代价（第五、六章）"]
        direction TB
        C5["<b>一次切换的时间线（第五章）</b><br/>• verl 的 ActorRolloutRefWorker<br/>• 一步的 14 个动作与先后的理由<br/>• 占步时间几成，夹在中间的权重同步"]
        C6["<b>隐性代价（第六章）</b><br/>• KV 池能开到多少<br/>• CUDA graph、prefix cache<br/>• 两个 allocator、一块 HBM"]
        C5 -- "切换秒数之外的代价" --> C6
    end
    C7["<b>适用边界（第七章）</b><br/>• 三条硬边界<br/>• 决策表<br/>• 何时换分离"]
    C2 -- "放不下，就得轮流让" --> C3
    C4 -- "让渡的动作排成序，各要几秒" --> C5
    C6 -- "代价扣完，还剩多少余量" --> C7
    classDef acct fill:#f5f5f5,stroke:#616161;
    classDef yield fill:#e3f2fd,stroke:#1565c0;
    classDef cost fill:#ffebee,stroke:#c62828;
    class C2,C7 acct;
    class C3,C4 yield;
    class C5,C6 cost;
```

**说明**：

- **显存归属的账**：训练状态、推理权重、KV 池和常驻部分各要多少，`gpu_memory_utilization` 到底划定了什么（[第二章](#二显存归属的账)）。
- **推理引擎的让渡**：vLLM 的 sleep mode 摘下物理页、保留虚拟地址，CUDA graph 和 KV 块表都不用重建（[第三章](#三推理引擎的让渡vllm-的-sleep-mode)）。
- **训练器的让渡**：FSDP、Megatron 把参数和优化器状态搬到主机内存，主机内存要多少、哪些是锁页的（[第四章](#四训练器的让渡fsdp-与-megatron-的-offload)）。
- **一次切换的时间线**：verl 的 hybrid worker 把这些动作排成序，32B、8 卡一步约 9 秒（[第五章](#五一次切换的时间线verl-的-hybrid-worker)）。
- **隐性代价**：KV 池变小让生成慢四分之一，再加上 CUDA graph、prefix cache 和两个 allocator 带来的固定开销（[第六章](#六隐性代价)）。
- **适用边界**：扣掉这些代价后 KV 池还剩多少，模型多大、回答多长时该换分离（[第七章](#七适用边界)）。

### 1. 8 卡共置：每步搬多少字节、走哪条链路

32B（Qwen3-32B 规格，32.8B 参数）、8 卡共置、FSDP 训练、vLLM TP = 8 推理，一步里显存的两次换手如下。编号是一步里 14 个动作的序号，[第五章第 2 节](#2-一步的-14-个动作与先后的理由)的动画用同一套，不搬数据的动作这里略去：

| 换手 | 动作 | 每卡搬运字节 | 链路 | 时间 | 说明 |
|---|---|---|---|---|---|
| 生成 → 训练 | 2 推理引擎睡眠，权重与 KV 池丢弃 | 0（丢弃） | 解除映射 | ~0.1 s | 虚拟地址保留，CUDA graph 不重捕获 |
| ^^ | 3 fp32 参数分片 → GPU | 16.4 GB | PCIe H2D | 0.7 s | 算旧策略概率（old_log_prob）前载入 |
| ^^ | 4 fp32 参数分片 → CPU | 16.4 GB | PCIe D2H | 0.7 s | 算完就搬回 |
| ^^ | 5 参考模型（fp32）逐层 → GPU | 16.4 GB | PCIe H2D | 0.7 s | 每层用完就丢，不回搬 |
| ^^ | 6 fp32 参数分片 + Adam 两个矩 → GPU | 49.2 GB | PCIe H2D | 2.0 s | 只在更新参数前载入 |
| 训练 → 生成 | 8 fp32 参数分片 + Adam 两个矩 → CPU | 49.2 GB | PCIe D2H | 2.0 s | 更新一结束就搬；需要 49.2 GB 主机内存 / 卡；梯度直接释放，不搬 |
| ^^ | 9–12 推理权重区域挂回，写入新权重 | 16.4 GB H2D + 8.2 GB 写入 | PCIe H2D（参数分片逐个上卡）+ NVLink all-gather + CUDA IPC 拷贝 | ~2.7 s | 全模型按 fp32 发送，131 GB 流过每张卡 |
| ^^ | 14 KV 池挂回 | ~30 GB 映射 | cuMemMap（无拷贝） | ~0.1 s | 新映射的页清零，prefix cache 清空 |
| 合计 | | 约 164 GB | 主要是 PCIe | 约 9 s | |

Table: 32B 共置一步里显存的两次换手（verl v0.10.0 默认行为）

**说明**：

- **为什么按 4 字节 / 参数搬**：verl v0.10.0 的 FSDP 引擎默认 `model_dtype: fp32`，参数分片按 fp32 存，`MixedPrecisionPolicy(param_dtype=bf16)` 只决定 all-gather 之后按什么精度算。16 字节 / 参数拆成 fp32 参数 4 + 梯度 4 + Adam 两个矩 8。推理侧的权重副本仍是 bf16。
- **占比**：步时间 5 分钟时约 3%；8B 模型 64 卡每卡 5 GB、0.2 秒；DeepSeek-V3 规格 256 卡每卡 105 GB、约 4 秒，对十几分钟的步也可忽略。**纯搬运时间几乎从来不是放弃共置的理由**，切换之外的代价见[第六章](#六隐性代价)。

### 2. 本文的章节安排

| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | 显存归属的账 | 每张卡上两方各要多少，哪些常驻，为什么放不下 |
| 三 | 推理引擎的让渡 | 为什么要保留虚拟地址；三个 sleep level；SGLang 的做法 |
| 四 | 训练器的让渡 | FSDP / Megatron 什么时候把什么搬上搬下，主机内存要多少 |
| 五 | 一次切换的时间线 | verl hybrid worker 的动作序列、先后的理由与每步的秒数 |
| 六 | 隐性代价 | KV 池能开到多少，CUDA graph、prefix cache、两个 allocator |
| 七 | 适用边界 | 模型多大、回答多长、卡多少时该换分离 |
| 八 | 小结 | 要点、速查表、落地顺序 |
| 九 | 自测 | — |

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

8B 的账要宽松得多：训练侧每卡 16 GB + 4 GB（参考模型 fp32），推理侧 16 GB 权重 + KV 池，两侧**加起来放得下**——但 KV 池想要尽量大，训练的激活也要空间，所以仍然换手，只是搬得少（64 卡时每卡每步 5 GB）。

### 2. 十样东西，换手时各怎么处理

在同一块显存上让两方轮流，只有三种做法：

| 做法 | 谁在用 | 保留什么 | 代价 |
|---|---|---|---|
| 搬到 CPU 再搬回（offload） | FSDP / Megatron 的训练状态；vLLM sleep level 1 的权重 | 数据 | PCIe 往返、主机内存 |
| 丢弃再重建（discard） | vLLM sleep level 2 的权重（新权重反正要来）；KV 池 | 虚拟地址 | 重建 = 重新同步 / 重新填充 |
| 不动（resident） | CUDA graph 池、NCCL 缓冲（默认）、CUDA context | 全部 | 永久占着两方都用不到的显存 |

Table: 让渡的三种做法

把上一节两列里的东西逐样展开，按「换手时怎么处理」排列。第四列「虚拟地址保不保留」决定了重建的代价：

| 对象 | 谁管它 | 换手时怎么处理 | 虚拟地址 / 重建代价 | 32B 8 卡每卡 |
|---|---|---|---|---|
| 训练器的 fp32 参数分片 | FSDP + PyTorch caching allocator | 搬去 CPU 再搬回 | 地址会变，但没有别的东西持有它 | 16.4 GB |
| 梯度（fp32） | 同上 | 更新完直接释放，不搬 | 下一步反向时重新分配 | 16.4 GB（峰值） |
| Adam 两个动量 | 同上 | 搬去 CPU 再搬回 | 同参数分片 | 32.8 GB |
| 推理引擎的权重副本（bf16） | vLLM 的 `CuMemAllocator`（`weights` 标签） | sleep level 2 直接丢弃，唤醒后由权重同步写入新值 | **虚拟地址保留**，模型的 parameter 对象不用重建 | 8.2 GB |
| KV 池 | `ExtensibleKVCache`（vLLM 的可扩展 KV cache） | 丢弃物理页，唤醒时 map 新的物理页到同一地址并清零 | **虚拟地址保留**，块表不用重建；但内容没了 | 约 30 GB |
| prefix cache 的哈希表与引用计数 | 推理引擎的调度侧 | 整个清空 | 要重新填充，下一波请求全是 miss | 很小 |
| CUDA graph 的显存池 | vLLM，捕获时固定 | **不动**（默认） | 地址不变才不用重捕获 | 1–3 GB |
| 两套 NCCL 通信器的缓冲 | 训练器与推理引擎各一份 | **不动**（默认） | 重建通信器要全组参与，代价远超省下的显存 | 几 GB |
| CUDA context | 驱动 | **不动** | — | 每进程几百 MB |
| 主机内存里的训练状态副本（可换页） | FSDP 的 offload | 常驻 CPU，不上卡 | — | 49.2 GB（在内存里） |

Table: 共置下一张卡上的十样东西：谁管它、换手时怎么处理、虚拟地址保不保留

**说明**：

1. **「丢弃再重建」在这里最便宜**。vLLM 用 CUDA 虚拟内存 API 分配这两块，丢弃时地址不变，记着地址的东西（CUDA graph、块表、parameter 对象）一个都不用重建。[第三章](#三推理引擎的让渡vllm-的-sleep-mode)讲它怎样做到。
2. **内容丢了但结构还在**。KV 池重新挂回来之后地址对、块表对，只是里面的字节已经不是原来的——要付的是重新填充（prefix cache 全部未命中），不是重新分配。权重区域也一样：挂回来时内容未定，要等权重同步把每个参数写一遍。
3. **「不动」那三行加起来约 5–8 GB**，两套引擎共存就要一直付。它既不属于训练侧也不属于推理侧，却从 KV 池能用的显存里扣，所以 `gpu_memory_utilization` 不能按「80 GB 减去权重」去估。

> [!NOTE] Java 经验参照：把内容丢掉但保留引用
>
> sleep mode 做的事情，在 Java 里恰好做不到：引用一定指向一个活对象，`SoftReference` 被清掉之后 `get()` 返回 null，每个调用方都得判空并走重建分支。CUDA 的虚拟内存 API 在这里给的正是 Java 没有的那一层——物理页摘掉、虚拟地址留着，于是 CUDA graph、KV 块表、模型的 parameter 对象都不知道底下的内存换过一轮，一行重建代码都不用写。代价是安全性反过来了：拿到的地址读得通，内容却是垃圾，没有任何机制会告诉你这件事，必须由业务自己记住哪些区域醒来后需要重新写入（level 2 之后漏同步一个参数，就是难查的静默错误）。

### 3. 常驻的部分：哪些能让，哪些让不掉

有几样东西默认谁也不让，生成和训练两个阶段都占着，加起来约 5–8 GB：

- **两个 CUDA context 与两套 NCCL 通信器**：训练器的进程组（FSDP 的 all-gather / reduce-scatter）与推理引擎的进程组（TP 的 all-reduce）是独立的，各有自己的缓冲区与 channel；两套通信器在两组进程里、同一批卡上，还可能互相干扰（[《可观测与排障》](/rl-observability-and-troubleshooting-detect-locate-recover.html)的 hang 一类）。vLLM 有实验开关 `enable_nccl_comm_suspend`，sleep 时用 `ncclCommSuspend` 放掉推理侧这一套的缓冲、唤醒时恢复，要 NCCL 2.29.7 以上。
- **CUDA graph 池**：vLLM 默认对一组 batch size 捕获 decode 的 CUDA graph，图里引用的中间缓冲在一个专用显存池里，这个池 sleep 时默认不动。verl 的 `rollout.cudagraph_capture_sizes` 让你只捕获小 batch（如 `[1, 2, 4, 8, 16, 32]`），或者 `enforce_eager: true` 干脆不用 CUDA graph——代价是 decode 每步的 kernel 启动开销回来（8B 上每步几毫秒，与 36 毫秒的带宽时间相比是 10% 量级）。另一条路是 vLLM 的 `sleep_mode_offload_cudagraph=True`：图的缓冲池 sleep 时备份到 CPU、唤醒时拷回原地址，不用重捕获；代价是一份锁页内存，TP 下每个 all-reduce 多一次拷贝（官方文档给的是 batch 为 1 时 decode 慢约 3%）。
- **allocator 的保留段**：PyTorch caching allocator 释放张量时并不把显存还给驱动，只是标记为可复用；这些「保留但没在用」的段，另一个 allocator 拿不到（[第六章第 4 节](#4-两个-allocator一块-hbm)画了一个例子）。所以切换前要 `torch.cuda.empty_cache()`；verl 在 worker 初始化末尾用的是更彻底的 `aggressive_empty_cache(force_sync=True)`（gc + synchronize + empty_cache）。

把开关列在一起：

| 常驻的东西 | 默认 | 有没有开关 |
|---|---|---|
| CUDA context | 占着 | 普通 sleep 没有；实验性的 checkpoint executor 能让，见[第三章第 6 节](#6-常驻部分也能让出去实验特性) |
| 推理侧 NCCL 缓冲 | 占着 | `enable_nccl_comm_suspend`（实验） |
| 训练侧 NCCL 缓冲 | 占着 | 没有 |
| CUDA graph 池 | 占着 | 少捕获：`cudagraph_capture_sizes`、`enforce_eager`；让出：`sleep_mode_offload_cudagraph` |
| allocator 保留段 | 占着 | `torch.cuda.empty_cache()` |

Table: 常驻的东西哪些有开关可以让

### 4. `gpu_memory_utilization` 的含义

`gpu_memory_utilization × 总显存` 是引擎自己全部占用的**上限**，权重、激活、CUDA graph 池、KV 池都算在里面。KV 池的大小在启动时分三步定下来：

1. **预留地址**：按预算估一个最大块数，只预留这么长的虚拟地址，不占物理显存；
2. **预热**：加载权重、跑几次满 batch 的前向、捕获 CUDA graph，量出激活峰值和真实的常驻占用；
3. **挂物理页**：用实测值算出块数，把物理页映射到地址区间的前一段。

$$\text{KV 池} = \min(\text{预算} - \text{已用},\ \text{空闲} - \text{余量}) - \text{激活峰值}$$

- **预算 − 已用**：比例划定的上限，减去权重和其他常驻；
- **空闲 − 余量**：物理上还拿得到的显存。余量取 1 GiB 和 0.75 倍激活峰值里大的那个（`extensible_kv_cache.py` 的 `KV_CACHE_MARGIN_FLOOR_BYTES`、`KV_CACHE_MARGIN_FRACTION`），只防物理显存不够，不从预算里扣。

代入 8B、0.5：预算 40 GB，已用是 16 GB 权重，激活峰值 2 GB，KV 池 40 − 16 − 2 = 22 GB。这时卡上还空着三四十 GB，起作用的是左边那一项。

**块数从此固定**：sleep 把这些块的物理页摘掉，wake 挂回同样多的块，不会因为训练器让出了显存而变多。所以共置下 KV 池的大小由这个比例一次定死。vLLM 独占一张卡时建议不设这个参数（默认 1.0，全按实测来）；共置不行，**训练器之后还要占多少显存，vLLM 在启动时量不到**，必须靠这个比例留出来。verl 的默认仍是 0.5。

用[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的并发公式算它对生成的影响（8B、TP = 1、$$P + \bar L / 2 = 4.6\text{K}$$、$$k_{kv} = 128$$ KiB）：

| gpu_memory_utilization | 预算 − 权重 − 激活 | KV 池 | 并发 c | decode 步 | 每卡 token/s | 8B 推理场景生成时间 |
|---|---|---|---|---|---|---|
| 独占一张卡（留 10%） | 80 × 0.9 − 16 | 56 GB | 92 | 35.6 ms | 2590 | 602 s |
| 0.85 | 68 − 16 − 2 | 50 GB | 83 | 32.8 ms | 2530 | 610 s |
| 0.7 | 56 − 16 − 2 | 38 GB | 63 | 26.9 ms | 2340 | 645 s |
| 0.5（verl 默认） | 40 − 16 − 2 | 22 GB | 36 | 18.9 ms | 1900 | 745 s |

Table: gpu_memory_utilization 对 KV 池、并发与生成时间的影响（8B、TP = 1）

第一行沿用《负载画像》的口径：整张卡留 10% 不用，激活峰值也算在这 10% 里。其余三行按本节的公式。如果把 1.0 也代进本节公式，是 80 − 16 − 2 = 62 GB、约 102 条，只是上限，实际还要扣余量和 CUDA graph 池。

从 0.5 到 0.85，生成时间从 745 秒降到 610 秒，差 135 秒，**比切换的秒数大一个量级**。能开到多高，取决于训练侧在生成期间还留多少东西在卡上，[第六章第 1 节](#1-kv-池能开到多少)按模型和卡数算。

![gpu_memory_utilization 取 0.5 与 0.85 时一张 80 GB 卡的划分（8B、TP = 1）](/img/in-post/colocated-gpu-memory-utilization-split.svg)

**说明**：

- 这个比例乘的是整张卡的总显存，不是启动时的空闲显存；引擎自己的全部占用（权重、激活峰值、KV 池）都算在这份预算里（`vllm/v1/worker/utils.py` 的 `request_memory`、`extensible_kv_cache.py` 的 `measure_kv_cache_bytes`）。
- KV 池是预算减权重、减激活峰值后剩下的：0.5 时 40 − 16 − 2 = 22 GB，0.85 时 68 − 16 − 2 = 50 GB。CUDA graph 池按捕获后的实测占用也从预算里扣，图里没有单独画。
- 预算之外的部分引擎不碰。启动时卡上的空闲显存比预算还少，引擎不报错，而是按空闲显存定一个更小的 KV 池，**之后一直这么小**——所以 hybrid worker 的 `init_model()` 末尾先做一次 `aggressive_empty_cache`，让训练器在 vLLM 启动之前把缓存的段还给驱动。
- 0.85 时预算之外只剩 12 GB，训练器这边的常驻要全部放进去，再往上开就没有余量。

## 三、推理引擎的让渡：vLLM 的 sleep mode

### 1. 谁记着显存地址：为什么不能直接 free

推理引擎启动时做了三件事，每一件都把显存地址记了下来：

| 记着地址的东西 | 记的是什么 | 地址变了要付什么 |
|---|---|---|
| CUDA graph | 每个 kernel 的输入、输出地址，捕获时写死在图的节点里 | 重新捕获几十张图，几十秒到一两分钟 |
| 模型的 parameter 对象 | 每个张量的 `data_ptr()` | 重新建模型对象 |
| KV 块表 | 第 i 块在 KV 池里的位置 | 重新建块表 |

Table: 推理引擎里谁记着显存地址

先说明 **CUDA graph** 是什么：decode 每一步要启动几百个 kernel，CPU 逐个下发要几毫秒。vLLM 在启动时把这一串 kernel 连同参数录下来，之后一次调用就整串重放。录的时候参数已经定死，其中就有权重和缓冲区的地址。

![CUDA graph 的节点记着捕获时的地址，地址变了就失效](/img/in-post/colocated-graph-node-address.svg)

**说明**：

- ② 就是「直接 free，用的时候再 malloc」。权重换了地方，图里写的还是 `0xA000`，重放时读到别的数据，或者直接报非法地址。要继续用只能重新捕获，每步都付一次几十秒。
- ③ 是 sleep mode 要达到的效果：物理显存确实还出去过一次，地址却没变，图不用动。

### 2. 虚拟地址与物理页分开管

程序拿到的「显存地址」是**虚拟地址**，背后真正存数据的是**物理页**，两者之间有一张映射表。普通的 `cudaMalloc` 把两样一次分好，`cudaFree` 一起收回；CUDA 另有一套虚拟内存管理 API（名字都以 `cuMem` 开头），把它们拆成独立的步骤：

![两种分配方式：释放再拿回显存后，地址变不变](/img/in-post/colocated-va-and-pages.svg)

| 时刻 | 调用 | 虚拟地址 | 物理页 |
|---|---|---|---|
| 分配 | `cuMemAddressReserve` → `cuMemCreate` → `cuMemMap` | 预留 0xA000 | 建页 P1，映射到 0xA000 |
| 睡眠 | `cuMemUnmap` → `cuMemRelease` | 仍然预留 | P1 还给驱动，训练器可以用 |
| 唤醒 | `cuMemCreate` → `cuMemMap` | 还是 0xA000 | 建新页 P7，映射到 0xA000 |

Table: sleep mode 用到的 cuMem 调用

vLLM 里权重和 KV 池各由一个分配器管，用的是同一套 API：

- **权重：`CuMemAllocator`**（`vllm/device_allocator/cumem.py`）。它用 PyTorch 的 `CUDAPluggableAllocator` 接进 `torch.cuda.MemPool`，在 `with allocator.use_memory_pool(tag="weights")` 的上下文里分配的所有张量都经它之手，并带一个标签。每次底层分配记一条：虚拟地址 → handle、标签、CPU 副本。
- **KV 池：`ExtensibleKVCache`**（`vllm/v1/worker/extensible_kv_cache.py`）。一次预留整段虚拟地址，物理页按 2 MiB 起的粒度映射到前 `num_committed_blocks` 个块。所以块数可以等预热完再定。

睡眠和唤醒做的事可以写成几行：

```python title="睡眠与唤醒的伪代码"
def sleep(level):
    for a in weight_allocations:            # 每次底层分配一条记录
        if not (level == 2 and a.only_params):
            a.cpu_copy = copy_to_cpu(a)     # level 1 全备份；level 2 只备份 buffer 等非参数
        unmap_and_release(a.pages)          # 物理页还给驱动，a.ptr 仍预留
    unmap_and_release(kv_pool.pages)        # KV 只丢，不备份

def wake_up(tag):
    new_pages = create_pages(size_of(tag))  # 大小和睡前一样
    map_to(old_ptr(tag), new_pages)         # 映射回原来的虚拟地址
    restore_cpu_copy_if_any(tag)            # 有备份就拷回；KV 池的新页清零
```

![CuMemAllocator 与 ExtensibleKVCache 的记录、虚拟地址区间与物理页：睡眠前后](/img/in-post/colocated-trainer-rollout-cumem-mapping.svg)

**说明**：

- 权重一侧只画了一条装参数的记录；实际上一次底层分配一条，键就是 `cuMemAddressReserve` 返回的虚拟地址，`sleep()` / `wake_up()` 遍历全部记录。KV 一侧只有一段地址，`_handles` 记着映射进去的每一块物理页。
- ② 与 ③：两段地址都被摘掉物理页，差别只在 CPU 内存里留下什么——level 1 是整块权重的 `cpu_backup_tensor`，level 2 只有不含参数的那些分配（buffer 等）的副本。
- ④：`_create_and_map` 用原来的 `handle` 把新物理页映射回 `0xA…`；参数没有 `cpu_backup_tensor`，所以内容未定，等权重同步写入。`0xB…` 仍然没有物理页，但 `num_committed_blocks` 还在，下次 `recommit` 就按这个数挂回。

> [!NOTE] 源码里对应的地方
>
> - `Worker.sleep`（`gpu_worker.py`）：level 2 时先用 `_discardable_parameters(model)` 收集模型参数的地址，得到集合 `discardable`；再调 `extensible_kv_cache.release_physical()` 放掉 KV 池的物理页，调 `sleep_mode_backend.suspend(discardable)` 处理权重。level 1 时 `discardable` 是空集，所以全部备份。
> - `CuMemBackend.suspend`：要求备份 `weights`、`runtime`、`cudagraph` 三个标签的分配，但**只装着参数**的那些跳过备份、直接丢弃。
> - `CuMemAllocator._put_to_sleep`：对每条分配调一次，需要备份就 `_create_cpu_backup` 再 `_copy`，然后 `_unmap_and_release(data.handle)`、`is_asleep = True`。
> - `ExtensibleKVCache.recommit`：唤醒时调，把 `num_committed_blocks` 清零后按原数 `commit(num_blocks)`；`commit` 映射的新物理页先清零。

权重和 KV 池可以**分开唤醒**：`wake_up(tags=["weights"])` 与 `wake_up(tags=["kv_cache"])`。verl 的权重同步就利用了这一点：先只挂回权重区域，把新权重写进去，再挂回 KV 池；中间这段时间 KV 池的物理内存空着，留给训练器 all-gather 权重用。只唤醒一部分时调度器保持暂停，两部分都回来才恢复调度。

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

**说明**：地址不变，上一节的三样东西就都能接着用。

- **CUDA graph**：图仍有效，不用每步重新预热几十秒。
- **模型对象**：`model.parameters()` 的每个张量的 `data_ptr()` 不变，`load_weights` 直接往里写。verl 默认设 `VLLM_RELOAD_MODE=direct`，重载时也写进原来的存储，不换地址。
- **KV 块表**：块的地址不变，调度器不用重建元数据；但**块里的内容已经不是原来的**——所以要 `reset_prefix_cache()`。

### 3. 三个 sleep level

三个 level 的差别只在「数据留不留、留在哪」，摘物理页、留虚拟地址的做法是一样的。vLLM 的 `LLM.sleep(level)`（v1 引擎里落在 `EngineCore.sleep` → `Worker.sleep`）：

| level | 权重 | KV 池 | 什么时候用 |
|---|---|---|---|
| 0 | 不动 | 不动 | 只暂停调度器（请求照收不处理），换权重前停一下 |
| 1 | 拷到 CPU 的锁页内存 | 丢弃 | 醒来后还要用原来的权重：LoRA 的 base、MTP 草稿模型 |
| 2 | 模型参数丢弃；加载模型时分配的其他东西（buffer、普通属性、指针表）拷到 CPU | 丢弃 | 参数马上要被新的覆盖：RL 共置的默认 |

Table: vLLM 的三个 sleep level

verl 的 hybrid 模式默认 **level 2**（`_sleep_hybrid()`）：新权重反正要从训练器来，level 1 会白搬 8 GB、白占 8 GB 锁页内存。下面几种情况退回 level 1（`_resolve_sleep_level()`），共同点是**醒来后的同步补不齐被丢掉的参数**：

1. LoRA 只更新 adapter，base 权重不动，丢了没人补（设 `lora.resync_base=True`、每步重发 base 时可以用 level 2）；
2. MTP 的草稿模型由 vLLM 自己初始化，权重同步不保证覆盖它；
3. `vllm_sparse_nccl` 后端只发变化的元素，要在原来的权重上改；
4. NPU 上 vllm-ascend 低于 0.30。

### 4. 唤醒后要补的两件事

地址和非参数状态由 vLLM 自己恢复，新映射的 KV 页也已清零，剩下两件事要调用方做：

1. **每个参数都要重新写一遍**。level 2 之后参数内容未定，权重同步漏掉一个就是难查的静默错误（见[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html#4-权重之外的权重)的「权重之外的权重」一节）。由参数算出来的张量（例如量化的派生表）保留的是旧值，要等重载结束时重算。训练中不变、也不想重发的参数，用 `sleep_preserve_parameter_names` 列出来，level 2 会给它们留 CPU 副本。
2. **prefix cache 要重置**。`sleep()` 在 level 1 以上会先中断请求、清空 prefix cache；verl 在每次 `wake_up()` 之后再调一次 `reset_prefix_cache()`，保证旧权重算出的块不会被命中。

### 5. SGLang：`torch_memory_saver`

SGLang 走同一条路，实现方式不同：`torch_memory_saver` 是一个 `LD_PRELOAD` 库，在 `with memory_saver.region(tag=...)` 上下文内**拦截 `cudaMalloc`**，底下同样换成 `cuMemCreate + cuMemMap`；`pause(tag)` / `resume(tag)` 对应 vLLM 的 sleep / wake_up。verl 的 SGLang 路径调用 `release_memory_occupation()` / `resume_memory_occupation(tags=["weights"] | ["kv_cache"])`，slime 也是这两个接口（`slime/ray/rollout.py` 的 `offload()` / `onload(tags)`）。机制层面两者一致：**按标签分区、物理页摘挂、虚拟地址不动**。

### 6. 常驻部分也能让出去（实验特性）

sleep mode 只管自己分配的那些显存。CUDA context、捕获好的图对象、通信库的缓冲都不在里面，睡着以后仍然占着卡。vLLM v0.35.0 带了一个实验性的 `CUDACheckpointExecutor`，在普通的 level 1 sleep 之后，再用 NVIDIA 驱动的 checkpoint API 把整个 worker 进程剩下的 CUDA 状态搬到主机：

```python title="CUDACheckpointExecutor 的用法（vLLM 文档）"
llm = LLM(
    "Qwen/Qwen3-0.6B",
    enable_sleep_mode=True,
    distributed_executor_backend=(
        "vllm.v1.executor.cuda_checkpoint_executor.CUDACheckpointExecutor"
    ),
)
llm.sleep(level=1)
llm.wake_up()
```

- **效果**：vLLM 团队 2026 年 12 月的[博客](https://vllm.ai/blog/2026-12-07-sleep-whole-gpu)在 GB300 上测 DeepSeek-V4.1-Flash：level 1 睡眠后最忙的一张卡还剩 16,730 MiB，加上 checkpoint 只剩 3 MiB；睡眠 3–6 秒，唤醒 4–7 秒，CUDA graph 不用重捕获。这组数用的是开发版加还没合并的 PR，不是 v0.35.0 本身的结果。
- **限制**：默认关闭；只支持 Linux + NVIDIA 驱动、单机的张量并行（1、2、4 卡测过），不支持 PP、DP、EP；TP 大于 1 时要 NCCL 2.29.7 以上，并打开 `enable_nccl_comm_suspend=True`、`disable_custom_all_reduce=True`；**拒绝 sleep level 2**。

verl 的共置默认用 level 2，并且固定用多进程 executor，所以 v0.10.0 还接不上它。本篇后面的账仍按「常驻部分不让」来算。

## 四、训练器的让渡：FSDP 与 Megatron 的 offload

### 1. FSDP 一侧

训练器要让出四样：参数分片、优化器状态、梯度、参考模型。前两样搬到主机内存（`verl/utils/fsdp_utils.py`），梯度不搬：

- **参数分片**（fp32）：`offload_fsdp_model_to_cpu` / `load_fsdp_model_to_gpu`；FSDP1 搬 flat_param，FSDP2 逐个 DTensor 搬
- **优化器状态**：`offload_fsdp_optimizer` / `load_fsdp_optimizer`，搬 Adam 的两个矩（参数本身就是 fp32，没有另一份主参数）
- **梯度**：optimizer step 之后由 `optimizer_zero_grad()` 直接释放
- **参考模型**：不走这两对函数，见本节末尾的 `CPUOffloadPolicy`

配置是 `actor.fsdp_config.param_offload` / `optimizer_offload`，默认 `false`，共置的大模型配方几乎都开。两个都开时，各阶段要什么、什么时候搬：

| 阶段 | 要用什么 | 什么时候上卡 | 什么时候回主机 |
|---|---|---|---|
| 旧策略概率（old_log_prob） | 参数分片 | 进 `eval_mode`：16.4 GB | 出 `eval_mode`：16.4 GB |
| 参考模型前向 | 参考模型的参数 | 前向时逐层取，共 16.4 GB | 不回搬，用完就丢 |
| 更新参数（update_actor） | 参数分片 + Adam + 梯度 | 进 `train_mode`：49.2 GB | 出 `train_mode`：先 `zero_grad` 释放梯度，再搬 49.2 GB |
| 同步权重（update_weights） | 参数分片 | 逐个参数上卡再 all-gather，共 16.4 GB | 不回搬，主机里那份一直都在 |

Table: 两个 offload 都开时，训练器各阶段搬什么（32B、8 卡，每卡）

**说明**：

- **谁来调**：统一入口是 `TrainingWorker.to(device, model, optimizer, grad)`，由 `train_mode()` / `eval_mode()` 两个上下文在进出时自动调（`BaseEngineCtx._context_switch`）。调用方不传 `disable_auto_offload` 时，每次进出都搬。
- **优化器状态只在更新参数时上卡**：32B 能塞进 8 卡靠的就是这一点。前向阶段只需要参数分片（fp32 存储，all-gather 后按 bf16 算）与激活，32.8 GB 的 Adam 状态可以留在 CPU。代价是每步多一对 32.8 GB 的往返（按 25 GB/s 至少 2.6 秒），以及主机内存。
- **同步权重时**：FSDP2 的 `get_per_tensor_param()` 逐参数 `.to(device).full_tensor()`；之后那句 `to("cpu")` 什么也不搬，因为参数在出 `train_mode` 时已经回主机了。
- **参考模型**：ref 是 `forward_only`，它的 `to()` 直接返回，走的是下面这条路。`model_dtype` 同样默认 fp32。

FSDP2 的 `CPUOffloadPolicy` 是另一条路：由 FSDP 自己在每次 all-gather 前从 CPU 取、用完就丢，参数常驻 CPU。好处是训练器在 GPU 上几乎不常驻；代价是每层的 all-gather 前多一次 H2D，用在训练上 MFU 会掉几个点。verl 对它做了兼容（`_uses_fsdp2_cpu_offload_policy`）：actor 默认走显式 offload，ref 因为只前向，固定用它（`CPUOffloadPolicy(pin_memory=True)`）。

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

- **容量**：前两行合计 525 GB。一台 8 卡 H100 机器通常 1–2 TB 内存，要给它留出这一块。70B 在 8 卡上 16N = 1.1 TB 的训练状态，主机内存本身就放不下——这已经是共置的硬边界（[第七章](#七适用边界)）。
- **速度**：25 GB/s 是锁页内存上 PCIe 拷贝的上限。可换页内存的 D2H / H2D 要在主机侧多一次拷贝，只有几 GB/s，所以 actor 那 49.2 GB 一对往返按 25 GB/s 算出的 2.0 s × 2 是下限；参考模型的逐层 H2D 走的是锁页内存。
- **锁页的限制**：锁页的 131 GB（用 level 1 时 197 GB）在 Linux 上受 `ulimit -l` 限制。
- **NUMA**：8 张卡挂在两个 socket 上，主机侧的缓冲落在哪个 NUMA 节点，决定 PCIe 拷贝走不走 <span class="inline-tip" data-tip="Ultra Path Interconnect，Intel 多路 CPU 之间的互联">UPI</span>。

![8 卡 32B 共置的一台机器：主机内存里停着的东西（可换页与锁页）与每张卡的换手搬运](/img/in-post/colocated-trainer-rollout-host-memory.svg)

**说明**：

- 主机内存的两根横条是 8 卡合计。生成段三样都停在主机：8 ×（32.8 + 16.4 + 16.4）= 525 GB，其中 actor 的 394 GB 在可换页内存里，锁页的只有参考模型的 131 GB。
- 训练段（`update_actor` 中）参数与优化器状态在卡上，主机空出 8 × 49.2 = 394 GB；参考模型的 131 GB 一直留在主机，前向时逐层取上卡。
- 箭头是每张卡的量，编号与总览里两次换手的表相同：③–⑥ 是生成 → 训练，⑧、⑩ 是训练 → 生成。
- 一步里每张卡从主机上卡 98.4 GB（16.4 + 16.4 + 16.4 + 49.2），从卡回主机 65.6 GB（16.4 + 49.2），合计 164 GB。
- 虚线的权重备份在锁页内存里，只在 vLLM sleep level 1 时有；level 2 不留这一份。

### 3. Megatron 一侧

Megatron 的训练状态按 TP / PP / DP 切分，分布式优化器（`use_distributed_optimizer`）把 fp32 主参数与 Adam 状态按 DP 均分。verl 的 Megatron 引擎有对应的 `offload_megatron_model_to_cpu` / `offload_megatron_optimizer` / `offload_megatron_copy_params`，多了一样要搬的东西：分布式优化器持有的**参数的 fp32 副本**（`copy_params`）。字节数与 FSDP 相同（都是 16N 均分），搬运方式同为 PCIe。差别在并行布局：Megatron 一侧是 TP × PP 的分片，推理引擎一侧是 TP（可能不同度）× DP 的分片，权重同步的布局映射复杂得多——[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)。

## 五、一次切换的时间线：verl 的 hybrid worker

### 1. `ActorRolloutRefWorker`

共置在 verl 里落成一个 worker 类 `ActorRolloutRefWorker`，每张卡一个进程（下文叫 hybrid worker）。它持有训练器、参考模型、推理引擎的句柄，外加一个管权重同步的 checkpoint engine：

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

`sync` 模式下（`trainer_sync.py`）控制器在两个钩子调它：样本取够后 `sleep_replicas()`，训练完 `update_weights()`。后者展开如下（`engine_workers.py`，节选）：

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

`rollout.resume(tags)` 落到 vLLM server 的 `wake_up(tags)`，后者调 `engine.wake_up(tags)` 再重置 prefix cache（外挂 KV 存储是一起清空还是靠 `cache_salt` 隔开，由 `external_kv_cache_invalidation` 决定，默认清空）；`rollout.release()` 落到 `engine.sleep(level=2)`（hybrid）。

> [!NOTE] DP > 1 时别用错唤醒接口
>
> verl 用的是 `engine.wake_up()`，不是 `collective_rpc("wake_up")`。前者经 DP 协调器广播到全部 EngineCore 进程，后者只到一个 DP 分片内的 TP worker。DP > 1 时用了后者，会有一部分实例没有睡或没有醒，训练反向时 OOM；verl 的代码注释里记着这个问题。

### 2. 一步的 14 个动作与先后的理由

把第三、四章的动作按 `sync` 模式的执行顺序排好（32B、8 卡，每卡）：

| 序号 | 谁 | 做什么 | 字节 / 时间 |
|---|---|---|---|
| 1 | 推理引擎 | 生成中：权重 8.2 GB + KV 池约 30 GB 在卡上 | |
| 2 | 推理引擎 | 最长的回答写完 → `sleep(level=2)`：权重与 KV 池的物理页都摘下 | ~0.1 s |
| 3 | 主机 → 训练器 | 进 `eval_mode`：参数分片上卡，算 `old_log_prob` | 16.4 GB，0.7 s |
| 4 | 训练器 → 主机 | 出 `eval_mode`：参数分片回主机 | 16.4 GB，0.7 s |
| 5 | 主机 → 训练器 | 参考模型前向：逐层上卡，用完就丢 | 16.4 GB，0.7 s |
| 6 | 主机 → 训练器 | 进 `train_mode`：参数分片 + 优化器状态上卡 | 49.2 GB，2.0 s |
| 7 | 训练器 | `update_actor`：前向 + 反向 + optimizer step | |
| 8 | 训练器 → 主机 | 出 `train_mode`：`zero_grad` 释放梯度，参数 + 优化器状态回主机；随后关 `expandable_segments`、`empty_cache` | 49.2 GB，2.0 s |
| 9 | 推理引擎 | `wake_up(["weights"])`：给权重区域挂上 8.2 GB 新物理页，内容未定 | |
| 10 | 主机 → 训练器 | 参数分片逐个上卡，all-gather（NVLink）成完整张量 | 16.4 GB |
| 11 | 训练器 → 推理引擎 | 完整张量装进 bucket，经 CUDA IPC 交给同卡的推理进程 | |
| 12 | 推理引擎 | `load_weights`：取自己的 TP 分片，写进原来的地址 | 9–12 合计 ~2.7 s |
| 13 | 训练器 | `to("cpu")`：参数已在主机，不搬；`empty_cache`；全部 rank 过一次 `barrier` | |
| 14 | 推理引擎 | `wake_up(["kv_cache"])`：给 KV 池挂上约 30 GB；`reset_prefix_cache`；下一步生成开始 | ~0.1 s |

Table: 共置一步的 14 个动作（verl v0.10.0 默认）

{% include anim.html name="colocated-trainer-and-rollout-engine-memory-handoff-step-timeline" title="一张卡的 HBM 与主机内存在共置一步里的逐步演示（32B、8 卡，每卡真实字节数）" %}

**说明**：

- 每行一个动作，只画这一刻变了的格子。左六列是这张卡的 HBM，右两列是主机内存里本卡的那份。
- 0xA…、0xB… 两列从头到尾是同一段虚拟地址：第 2 行摘下物理页（虚线框），第 9、14 行把新物理页映射回来，第 12 行 `load_weights` 往同一个地址里写。
- 训练器这边的搬运全走 PCIe：进出 `eval_mode` 各 16.4 GB，ref 逐层 16.4 GB，进出 `train_mode` 各 49.2 GB，同步时 fp32 分片再上卡 16.4 GB，合计 164 GB。

**训练 → 生成这一侧（8–14）的顺序不能换**，理由有三条：

1. **先让训练器出去，再挂权重**（8 在 9 之前）。训练器的 49.2 GB 先全部让出，还要 `empty_cache` 把 caching allocator 保留的段真正还给驱动，后面挂物理页才拿得到显存。
2. **KV 池最后挂**（14 在 12 之后）。同步权重时卡上同时有推理权重 8.2 GB、一个参数的完整张量和一个 bucket；KV 池是最大的一块，要等其他都让出来。
3. **挂 KV 池之前全体等一次**（13 的 `barrier`）。唤醒由一个 rank 发起，却会在全部卡上挂回 KV 池；只确认自己这张卡清空了不够，别的卡还没让完就会 OOM。

> [!NOTE] 关掉自动 offload 时的另一种顺序
>
> 调用方给 `train_mini_batch` 传 `disable_auto_offload=True` 时，退出 `train_mode` 不搬，fp32 参数分片留在卡上。顺序变成：优化器状态先手动搬回主机（32.8 GB）→ 挂权重区域 → 直接拿卡上的参数 all-gather 同步，不用再上卡 → 第 13 步的 `to("cpu")` 把 16.4 GB 参数搬回主机 → 挂 KV 池。`update_weights()` 里那句 offload 是为这种用法留的。

按阶段看一张卡上的显存占用（常驻与激活的高度是示意量级）：

![32B、8 卡共置：一张卡在一步各阶段的显存占用](/img/in-post/colocated-trainer-rollout-memory-per-phase.svg)

**说明**：

1. update_actor 那一列贴着 80 GB：fp32 参数、梯度各 16.4 GB，Adam 状态一项就是 32.8 GB，所以 32B 在 8 卡上必须开 `optimizer_offload`，让它只在这一段上卡。
2. 生成那一列上面空着三十多 GB：训练器已经全部让出，但 KV 池的块数在启动时按 `gpu_memory_utilization = 0.5` 的上限定死，空出来的显存推理引擎用不上。这一块空白就是[第六章](#六隐性代价)要算的代价。

9 秒里有 4 秒是进出 `train_mode` 那一对 49.2 GB 的往返，其中 Adam 状态占 2.6 秒。三个可以省的地方：

- **优化器状态不 offload**：如果卡放得下（8B、70B 在 64 卡以上），关掉 `optimizer_offload`，省 2.6 秒——但 32B 在 8 卡上放不下，没有选择。
- **ref 与 actor 共用 base**：LoRA 训练时 ref 就是 base 权重，不用单独一份；全参训练下 ref 每步 16.4 GB 的逐层 H2D 可以改成常驻（若放得下）或与 old_log_prob 前向合并调度。
- **重叠**：D2H 可以与前一段计算重叠（用独立 stream、非阻塞拷贝），vLLM 的 `wake_up(["weights"])` 可以与优化器状态的 D2H 重叠——verl 目前是顺序执行的，代码里有 TODO。

### 3. 与步时间的比例

| 场景 | 切换搬运 / 卡 | 时间 | 步时间（同步共置） | 占比 |
|---|---|---|---|---|
| 8B 推理，64 卡 | 5 GB | 0.2 s | 810 s | 0.02% |
| 32B 推理，8 卡，opt offload | 164 GB | 9 s | 约 300 s（小 B） | 3% |
| 32B 推理，64 卡，无 opt offload | 12 GB | 0.5 s | 2400 s | 0.02% |
| DeepSeek-V3 规格，256 卡 | 105 GB | 4.2 s | 1002 s | 0.4% |
| 8B 对话，16 卡 | 20 GB | 0.8 s | 112 s | 0.7% |

Table: 各场景的切换搬运量、时间与占步时间的比例

**没有一行超过 3%**，把切换的搬运时间压到 0 也换不回多少墙钟。

和[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html#三字节账四份显存与放不下的-kv)的切换表对照时注意口径：那里只算一趟，16 字节 / 参数的训练状态加 bf16 的参考模型，8B 是 2.5 GB；这里按 verl 的默认行为，一步里每次进出都算，参考模型也是 fp32，8B 是 5 GB。两种口径下占比都可以忽略。

### 4. 夹在中间的权重同步（10–12）

共置下训练器与推理引擎在同一张卡上，新权重不走网络：训练器逐参数 all-gather 成完整张量，装进 bucket（默认 2048 MB），经 CUDA IPC 交给同卡的推理 worker。机制见[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html#3-同一张卡cuda-ipc)的「CUDA IPC」一节，这里只算它在共置下要几秒。

verl 的 bucket 按训练器参数的 dtype 原样发送（`BucketedWeightSender` 的注释：不在这里强转 bf16，由推理侧 `load_weights` 按需转换），默认 fp32 下字节数是 bf16 的两倍：

| 模型 | 流过每张卡的字节 | all-gather + IPC |
|---|---|---|
| 8B（fp32） | 32 GB | 约 0.6 秒 |
| 32B（fp32） | 131 GB | 约 2 秒 |
| DeepSeek-V3 规格（bf16） | 1.34 TB | 几十秒 |

Table: 共置下同卡同步在各个模型尺寸下的时间

671B 这一行里，all-gather 本身成了瓶颈。训练侧 EP = 32 时，每张卡只有本层 1/32 的专家，要从 EP 组里收另外 31/32，而 EP 组跨 4 个节点，走的是 IB；收齐之后推理侧又只取自己那 1/32，再按推理侧的 EP 布局重切。「同步不出这张卡」的优点，在几百 B 的 MoE 上打了折扣。

## 六、隐性代价

### 1. KV 池能开到多少

[第二章](#4-gpu_memory_utilization-的含义)算过，`gpu_memory_utilization` 从 0.5 到 0.85，8B 场景的生成时间从 745 秒降到 610 秒。共置下它能开多大，取决于生成阶段卡上还剩什么：

- **常驻（训练器侧）**：CUDA context ~0.5 GB · NCCL 缓冲 ~1 GB · caching allocator 残余 ~1–2 GB
- **常驻（推理侧）**：CUDA graph 池 1–3 GB · NCCL 缓冲 ~1 GB
- **若 param_offload 关**：fp32 参数分片 16.4 GB（32B/8 卡）或 4 GB（8B/8 卡）
- **若 optimizer_offload 关**：+32.8 GB （32B/8 卡）或 8 GB（8B/8 卡）

推理侧常驻的那一行算在引擎自己的预算里，不占比例之外的部分。比例之外要放下的，是训练侧留在卡上的参数与优化器状态，加上训练侧常驻和余量：

$$\text{上限} \approx 1 - \frac{\text{训练侧留在卡上的参数与优化器状态} + \text{训练侧常驻与余量（约 8 GB）}}{80}$$

32B、8 卡、只开 param offload 时，Adam 的 32.8 GB 留在卡上：1 − (32.8 + 8) / 80 ≈ 0.49。按模型和卡数算出来：

| 训练侧让出了什么 | 32B / 8 卡 | 8B / 8 卡 | 8B / 64 卡 |
|---|---|---|---|
| param 与 optimizer 两个 offload 都开 | 0.85 | 0.85 | 0.85 |
| 只开 param offload（Adam 状态留在卡上） | 0.5 | 0.8 | 0.85 |
| 都不开 | 0.2–0.3 | 0.75 | 0.85 |

Table: 训练侧让出多少，决定推理侧的 `gpu_memory_utilization` 能开到多少

**说明**：

- 同样「只开 param offload」，8B、64 卡能开到 0.85，32B、8 卡只有 0.5。起决定作用的是每卡摊到多少训练状态，不是开关本身。
- 0.85 是留了余量的取值；按式子算 8B、64 卡可以到 0.89。
- 这些是估算，实际的边界要逐档试，看 `timing_s/gen` 与 OOM 出现在哪一档。它是共置形态里对墙钟影响最大的一个参数。

### 2. CUDA graph

vLLM 在启动时按 `cudagraph_capture_sizes`（默认从 1 到 `max_num_seqs` 的一组 batch size）为 decode 捕获 CUDA graph，捕获本身几十秒到一两分钟（第一次生成前的预热）。有了 sleep mode 的地址保持，**sleep / wake 不需要重捕获**，每步省下几十秒。代价是图的中间缓冲池常驻显存（默认不随 sleep 让出），大 batch 的图占得多。

两种取舍：

- **留着大图**：给 CUDA graph 池留 2–3 GB，KV 池相应变小。
- **只捕获小 batch**：`cudagraph_capture_sizes: [1, 2, 4, 8, 16, 32]` 一类的配置把池压到 1 GB 以下，但并发超过 32 的 decode 步要走 eager 模式，由 CPU 逐个下发 kernel。RL rollout 的并发几乎总是超过 32，所以等于接受 decode 变慢 10% 左右（按《负载画像》36 毫秒的 decode 步里多几毫秒估算）。`enforce_eager: true` 是它的极端。

### 3. prefix cache

权重换了，KV 里的内容全部作废，`reset_prefix_cache()` 是必须的。分两种情况看：

- **同一 prompt 的 $$G$$ 条回答共享 prompt 的 KV**——这是 GRPO 里 prefix cache 的主要用处（[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)算过它省显存，几乎不省 FLOP）。一步之内不受影响，因为 reset 只在步边界。
- **部分 rollout**（`colocate_async` 模式）：被中断的序列在新权重下续接时，已生成的前半段必须**重新 prefill**——它的 KV 是旧权重算的，不能用。一条 8K 长的序列被中断，续接时先付 8K token 的 prefill（$$2N \times 8\text{K}$$），是 0.13 PFLOP（peta floating point operations，10^15 次浮点运算），一次同步中断 300 条就是 39 PFLOP，8 张 H100 上约 10 秒。它是部分 rollout 的固有开销，[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)再算。

### 4. 两个 allocator、一块 HBM

两个分配器各在哪个进程里、各管卡上的哪几块，见「一张卡上的 hybrid worker 进程与 vLLM 的 WorkerProc 进程：对象、分配器与所指的显存」一图（[第五章第 1 节](#1-actorrolloutrefworker)）。

训练器用 PyTorch 的 caching allocator；推理引擎的权重用 `CuMemAllocator`、KV 池用 `ExtensibleKVCache`（vLLM 自己的激活仍走 caching allocator）。它们在同一块物理显存上交替，互相看不见对方手里有多少空闲。

第一个问题是**保留段**。caching allocator 释放张量后，把那一段留着给自己下次用，不还给驱动：

![训练器释放了张量，vLLM 仍然拿不到显存](/img/in-post/colocated-two-allocators-80-cells.svg)

**说明**：

- ② 里那 20 格，对训练器是「空闲、随时可用」，对驱动是「已分配」。vLLM 建物理页找的是驱动，驱动手里只有 25 格，于是 `cuMemCreate` 失败，报 OOM。
- 唤醒之前必须先 `empty_cache`，把保留段还给驱动。这就是第 8 步和第 13 步里的那一句。
- 图里的数字是示意，保留段实际多大看训练那一步的分配情况。

另外两个问题：

- **`expandable_segments`**：PyTorch 的这个选项让 caching allocator 用 `cuMemMap` 把段按需扩展，对变长序列的训练能显著减少碎片；但它与 vLLM 各自用 cuMem 接口映射同一张卡的物理页，verl 的做法是**唤醒推理引擎前关掉、挂回 KV 池后再开**（`set_expandable_segments(False/True)`），让两套 cuMem 操作不在同一时段进行。
- **碎片**：训练一步的变长 micro-batch 让 caching allocator 留下大小不一的空洞；一步之后 `empty_cache` 归零，所以碎片不跨步累积，但**一步之内**训练的峰值要按「有碎片」估。32B、8 卡这种贴着边跑的配置常因此 OOM：第 1 步能过，第 37 步回答变长了就不能过。

> [!NOTE] Java 经验参照：两个 JVM 抢同一台机器的内存
>
> 一张卡上的两个进程各有一个 allocator（训练器进程的 PyTorch caching allocator、`WorkerProc` 进程里 vLLM 的虚拟内存分配器），互不知情——这和一台机器上跑两个 JVM 是同一个局面。JVM 做完 GC 后堆里空了，已提交的内存却不一定还给操作系统，另一个进程照样申请不到；caching allocator 释放张量后保留着段，也是这样。差别在出错时能不能看懂：这里报的是 CUDA OOM，报在来申请的那个进程里，栈往往指向一个无关的 kernel，占着显存的那个进程没有任何异常，而且**没有任何一方会替你回收对方的段**——所以切换前后得显式 `empty_cache`、开关 `expandable_segments`，把「归还」写成代码里的一步。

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

排在最前面的是 KV 池上限。

把第五、六章合起来，共置的代价分三层，最常被盯着的切换秒数是最小的一层：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：共置的三层代价：看得见的 9 秒、看不见的四分之一、一直占着的那几 GB
flowchart TB
    NEED["<b>一张卡装不下两套东西（32B、8 卡）</b><br/>• 训练时每卡要 66 GB 训练状态，还要跑参考模型前向<br/>• 生成时每卡要 8 GB 推理权重，加尽量大的 KV 池<br/>• 加起来约 126 GB，卡只有 80 GB"] --> SW["<b>于是每步换两次主人</b><br/>• 生成前：训练状态搬去 CPU，权重与 KV 池挂回 GPU<br/>• 训练前：反过来<br/>• 让渡只有三种做法：搬走、丢弃重建、不动"]
    SW --> G1
    subgraph G1["三层代价"]
        direction TB
        C1["<b>第一层：看得见的 9 秒</b><br/>• 一步两次切换搬 164 GB，主要走 PCIe<br/>• 步时间 5 分钟时占 3%；8B 可忽略，671B 也只有 4 秒"] ~~~ C2["<b>第二层：看不见的四分之一</b><br/>• KV 池按启动时的比例一次划定，共置默认 0.5<br/>• 8B：KV 池 56 → 22 GB，并发 92 → 36<br/>• decode 吞吐 2600 → 1900 token/s<br/>• 生成时间多四分之一，却不出现在「切换耗时」里"] ~~~ C3["<b>第三层：一直占着的那几 GB</b><br/>• CUDA graph 池、NCCL 缓冲、allocator 保留的段<br/>• 主机内存：8 卡 32B 要停 525 GB，一台机器的内存被吃掉一半"]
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

- **第一层**每步付一次。它小，是因为最大的一块（49.2 GB 的参数与优化器状态）只搬一个来回，而 KV 池的 30 GB 根本不搬，只是摘下物理页再挂回。
- **第二层**在整个生成阶段的每一秒都在付，所以比第一层大一个量级。
- **第三层**两种形态都要付：分离形态下训练池和推理池各自也有 CUDA graph 和 NCCL 缓冲。它不参与共置与分离的比较，但决定了 `gpu_memory_utilization` 最多能开到多少。

## 七、适用边界

扣掉第二、三层代价之后，KV 池还剩不剩得下一波 rollout，决定该不该共置。

### 1. 三条硬边界

- **放得下**：训练侧的峰值（参数 + 梯度 + 优化器状态 + 激活）与推理侧的常驻部分同时在一张卡上时不能超过 80 GB，训练状态可以 offload 但主机内存要放得下。经验公式：$$16N / n_{train} + \text{激活} \le 70$$ GB，且 $$16N \le$$ 主机内存的一半。70B 要 ≥ 16 卡（每卡 70 GB）实际 ≥ 32 卡；DeepSeek-V3 规格 671B 要 ≥ 256 卡且训练侧 FP8。
- **两侧的并行配置能共存**：推理引擎的 TP 度与训练器的 TP × PP 在同一组卡上各建进程组，卡数必须相同；例如 64 张卡跑 8B：推理侧每卡一个实例（TP = 1、64 个实例），训练侧 TP 2 × PP 2 × DP 16，两边都正好用满 64 张，可以共存。推理侧若想用 TP = 3，64 除不尽，就不行。MoE 还要看 EP：推理侧和训练侧的 EP 度不同时，每次权重同步都要把专家重切一遍，能做，但每一步都要付。
- **长尾占比**：共置的长尾浪费是全部卡 × 长尾时间（[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)），$$f > 0.4$$ 时应至少换 `colocate_async`。

### 2. 决策表

| 模型 | 卡数 | 训练侧 offload | gpu_memory_utilization | 结论 |
|---|---|---|---|---|
| 8B | 8–64 | 不需要 | 0.75（8 卡）– 0.85（64 卡） | 共置，代价很小 |
| 32B | 8 | param + optimizer | 0.8 | 共置可行，切换约 9 s / 步，显存贴着边 |
| 32B | 64 | 不需要 | 0.8 | 共置，与 8B 同 |
| 70B | 8 | — | — | 放不下（训练状态 141 GB / 卡） |
| 70B | 32–64 | param（optimizer 可不开） | 0.7 | 共置可行；TP 度两侧都要 ≥ 2 |
| DeepSeek-V3 | 256+ | FP8 训练 + EP | 0.7 | 共置能跑，但同步几十秒、EP 每步重切，一般选分离 |

Table: 给定模型与卡数，共置行不行、参数怎么开

### 3. 何时换分离

共置该换分离的信号，按出现顺序：

1. `gpu_memory_utilization` 开不到 0.7 且 `timing_s/gen` 占步时间七成以上——KV 池上限在拖生成；
2. 步与步之间 OOM 时有时无——两个 allocator 的碎片贴着边；
3. 长尾（最长回答 vs 平均回答）占生成时间四成以上——先试 `colocate_async`，不够再分离；
4. 训练侧想换 Megatron 的 TP × PP × EP、推理侧想用不同的 EP 度——布局每步重切的代价开始接近同步本身；
5. 卡数到 128 以上——共置的长尾浪费按卡数放大，分离的配比与跨机同步开销不随卡数变。

分离不是免费的：它要跨机同步权重（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)）、要定配比（[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)）、要接受至少一步的 off-policy（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）。但本篇的问题（显存归属、KV 池上限、两个 allocator、主机内存）它都没有：推理引擎独占自己的卡，`gpu_memory_utilization` 可以开到 0.9 以上（verl 用 `standalone_gpu_memory_utilization` 单独设，给权重传输的缓冲留一点），CUDA graph 常驻无所谓，训练器的 offload 只为放下自己。

## 八、本文小结

- **为什么要换手**：32B、8 卡，训练状态加参考模型约 84 GB，推理权重加 KV 池约 42 GB，合计 126 GB，一张卡只有 80 GB。
- **三种让渡做法**：搬到 CPU（FSDP / Megatron 的 offload、level 1 的权重）；丢弃再重建（level 2 的权重、KV 池）；不动（CUDA graph 池、NCCL 缓冲、CUDA context，约 5–8 GB）。
- **虚拟地址不变是关键**：sleep mode 只还物理页，CUDA graph、parameter 对象、KV 块表都不用重建。SGLang 的 `torch_memory_saver` 是同一个机制。
- **顺序**：训练器先让出 → 挂权重 → 同步 → 全体 `barrier` → 最后挂 KV 池。
- **切换的秒数不是问题**：32B、8 卡每步 164 GB、约 9 秒（下限），占 3%；其他场景都不到 1%。
- **KV 池变小才是大头**：`gpu_memory_utilization` 取 0.5 时，8B 的生成时间是 745 秒，取 0.85 时是 610 秒。能开到多少，看每张卡上训练侧还留着多少东西。
- **其余隐性代价**：prefix cache 每步清空，被中断的回答要重新 prefill；`wake_up` 之前必须 `empty_cache`；主机内存 32B、8 卡要 525 GB，其中锁页 131 GB。
- **同卡同步**：8B 0.6 秒，32B 2 秒，671B 的 MoE 几十秒。
- **边界**：放得下（$$16N / n \le 70$$ GB 且主机内存够）、两侧并行配置能共存、长尾占比小于 0.4；卡数上百以后优先考虑分离。

| 项 | 公式 / 做法 | 本篇的数字 |
|---|---|---|
| 切换字节 / 卡 | verl 默认训练器参数 fp32（4 字节 / 参数）<br/>生成 → 训练：4N/n × 2（old_log_prob 前后）+ 4N/n（ref 逐层）+ 12N/n（若 optimizer offload；否则 4N/n）<br/>训练 → 生成：12N/n（或 4N/n）D2H + 4N/n（同步时逐片 H2D） | 合计 40N/n（optimizer offload；否则 24N/n）：32B/8 卡 164 GB |
| 切换时间 | 字节 / 25 GB/s（PCIe 锁页内存的上限，算出的是下限） | 8B/64 卡 0.2 s · 32B/8 卡 9 s · V3/256 卡 4.2 s |
| `gpu_memory_utilization` 上限 | 1 − (训练侧留在卡上的参数与优化器状态 + 约 8 GB) / 80 | 32B/8 卡：两个 offload 都开 0.85，只开 param 0.5 |
| KV 池 | gpu_memory_utilization × M − 推理权重 − 激活峰值 − CUDA graph 池（预热后实测）；块数启动时定死 | 8B、0.5：22 GB |
| 并发 c | KV 池 / ((P + L̄/2) k_kv) | 0.5 → 0.85 让 8B 生成时间 745 → 610 s |
| sleep level | 2（参数丢弃、其余备份，RL 默认）· 1（权重备份到 CPU：LoRA、MTP、稀疏增量）· 0（只停调度） |  |
| wake 顺序 | 训练器在 update_actor 退出时已全部 offload → weights → 同步权重 → kv_cache → reset_prefix_cache | `disable_auto_offload=True` 时：同步完再 offload 训练器参数 |
| 同步（共置） | all-gather（NVLink）+ 2048 MB bucket × CUDA IPC；峰值 1 bucket + 一个完整参数 | 4N（fp32 发送）/ 节点内带宽 ≈ 8B 0.6 s |
| 主机内存 | n_卡 × 每卡 offload 字节；锁页的只有参考模型（和 level 1 的权重备份） | 32B/8 卡 525 GB，其中锁页 131 GB |

Table: 共置形态的速查表

**落地顺序**：

1. 按本篇的公式先算两个数：每卡训练状态 $$16N/n$$，主机内存 $$n_{卡} \times$$ 每卡 offload 字节。放不下就加卡，或者直接换分离。
2. 在 8 卡上用 verl 的 `sync` 模式跑通，两个 offload 都开，`gpu_memory_utilization` 先用 0.5。
3. 打开 `VERL_LOGGING_LEVEL=DEBUG`，看 `log_gpu_memory_usage` 在「Before resume weights / After update_weights / After resume kv_cache」三个点的输出，和第二章的账对一遍。
4. 把 `gpu_memory_utilization` 从 0.5 逐档往上提，直到 OOM，记录每档的 `timing_s/gen`，取比边界低一档的值。这条曲线就是你这个配置下共置的代价。
5. 每卡训练状态不大时（8B，或 70B 在 64 卡以上），试着关掉 `optimizer_offload`，看省下的秒数是否抵得上 KV 池变小。
6. 最长回答占生成时间四成以上，先换 `colocate_async`；还不够再分离。

## 九、自测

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

   CUDA graph 里写死的是虚拟地址、KV 块表存的是地址、模型对象持有 tensor——地址不变就都不用重建；重建要重新 profile、重捕获几十张 CUDA graph、重建块表，几十秒到分钟级，且碎片风险。SGLang 的 `torch_memory_saver` 同理。

   </details>

4. `gpu_memory_utilization` 从 0.5 调到 0.85，8B 的生成时间怎么变？什么条件下能开这么高？

   <details markdown="1"><summary>答案</summary>

   KV 池扩大近两倍、并发 $$c$$ 翻倍、波数减半，生成时间 745 → 610 秒；条件：训练侧留在卡上的参数与优化器状态加约 8 GB 余量，不超过 80 GB 的 15%。8B 在 64 卡上不开 offload 也能满足，32B 在 8 卡上要两个 offload 都开。

   </details>

5. 共置形态的边界条件是什么？超出后该怎么办？

   <details markdown="1"><summary>答案</summary>

   训练状态放得下：$$16N/n \le 70$$ GB 且主机内存够（32B / 8 卡要 525 GB，其中锁页 131 GB）；两侧并行配置能在同一组卡上共存；长尾占比 < 0.4（否则训练器等长尾的浪费太大）；卡数上百后长尾浪费按卡数放大——该转分离 / 异步。

   </details>

6. 训练器已经把 20 GB 的张量 `del` 掉了，`nvidia-smi` 上这张卡的占用却没有下降，接着 `wake_up(tags=["kv_cache"])` 报 OOM。原因是什么，该在哪一步补什么？

   <details markdown="1"><summary>答案</summary>

   张量释放后，那 20 GB 仍由 PyTorch 的 caching allocator 保留，驱动认为它们还在用，vLLM 的 `cuMemCreate` 拿不到物理页。要在唤醒之前调 `torch.cuda.empty_cache()` 把保留段还给驱动；多卡时还要在它之后过一次 `barrier`，确认每张卡都让完了再挂 KV 池。

   </details>

7. 一个框架在每步训练前把推理模型 `del` 掉，生成前重新加载到显存。新权重是对的，但第一次用 CUDA graph 跑 decode 时输出乱码或报非法地址。为什么？vLLM 的 sleep 为什么没有这个问题？

   <details markdown="1"><summary>答案</summary>

   CUDA graph 的节点里写死了捕获时的显存地址。重新加载后权重到了新地址，图还在读旧地址，那里已经是别的数据或者没有映射，只能重新捕获。sleep 只摘物理页、保留虚拟地址，唤醒时把新物理页映射回原地址，图里的地址仍然指向权重。

   </details>

[^q0]: 32B / 8 卡：训练时每卡持有 $$16N/8 \approx 66$$ GB 的训练状态（verl 默认 fp32 参数 4 + 梯度 4 + Adam 8 字节 / 参数）加参考模型；生成时要放推理权重副本（TP8 每卡 8 GB）+ KV 池，两侧合计约 126 GB，必须换手。训练 → 生成：`update_actor` 一结束，参数和优化器状态一起 offload 到主机的可换页内存（$$12N/n$$，梯度直接释放；优化器不 offload 时只有 $$4N/n$$），同步时参数再逐片 H2D $$4N/n$$；生成 → 训练：old_log_prob 前后参数各搬一次 $$4N/n$$、ref 逐层 H2D $$4N/n$$、update_actor 前载入 $$12N/n$$。一步合计 $$40N/n \approx 164$$ GB，按 PCIe 锁页内存 25 GB/s 的上限算，加上同步约 **9 秒**（其中 4 秒是进出 `train_mode` 的往返；可换页内存实际更慢，这是下限）。让渡的三种做法：搬到 CPU（FSDP / Megatron offload、vLLM sleep level 1 的权重）、丢弃再重建（level 2 的权重、KV 池）、不动（CUDA graph 池、NCCL 缓冲）；vLLM 的 sleep mode 摘掉物理页但保留虚拟地址，所以 CUDA graph、模型对象、KV 块表都不用重建。详见[第二](#二显存归属的账)至[五章](#五一次切换的时间线verl-的-hybrid-worker)。
[^q1]: 约 **3%**。更大的代价是 KV 池变小：`gpu_memory_utilization` 0.5 让 8B 的生成时间多四分之一（745 → 610 秒是 0.5 → 0.85 的差）；能开到多少看每张卡上训练侧还留着多少东西，32B、8 卡两个 offload 都开时可以到 0.8–0.85。其余隐性代价：prefix cache 每步重置、两个 allocator 的保留段冲突。详见[第六章](#六隐性代价)、[第七章](#七适用边界)。
