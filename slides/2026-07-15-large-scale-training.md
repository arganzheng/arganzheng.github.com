---
layout: slides
title: "大规模训练工程：从并行策略到容错恢复"
subtitle: "系列精华 · 十一篇正文每篇一页，围绕四种状态：算账、切分、落盘、重建、稳数值、看指标"
permalink: /slides/large-scale-training.html
series: large-scale-training
date: 2026-07-15 23:30:00 +0800
author: arganzheng
description: "《大规模训练工程》系列的分享用幻灯片：训练状态的显存账与 MFU、每种并行切哪种状态、Megatron / DeepSpeed / torchtitan 的差别、千卡配置怎么算出来、分布式 checkpoint 与 Young 公式、容错的五项公式、loss spike 的信号指纹、hang 的唯一可靠信号。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> **训练引擎围绕状态组织，先算再试。**

一个训练任务的全部状态只有**四样**——参数、梯度、优化器状态、激活：

| 事 | 对状态做什么 | 篇 |
|---|---|---|
| 算账 | 它们各多少字节、多少 FLOP | 01 |
| 并行 | 决定它们放在哪张卡上 | 02–07 |
| checkpoint | 把其中两样（参数、优化器状态）写到持久存储 | 08 |
| 容错 | 一部分卡消失后重建它们 | 09 |
| 稳定性 | 保证它们的数值不跑飞 | 10 |
| 可观测 | 让它们的字节数与位置成为指标 | 11 |

代入 Llama 3 的 8B / 70B / 405B 与 1024 或 16K 张 H100；到 Megatron Core、DeepSpeed、torchtitan 源码里找同一个系数。

<aside class="notes" markdown="1">
总纲：/large-scale-training-from-parallelism-to-fault-tolerance.html。配置不是试出来的，是算出来再校准的；checkpoint 间隔是一个平方根；有效训练时间是一个五项公式。
版本基线（总纲里声明一次）：Megatron Core 0.21.0、DeepSpeed v0.20.4、torchtitan v0.5.0、PyTorch 2.16.0、torchft v0.3.1、NVIDIA Resiliency Extension v0.7.1，硬件默认 H100 SXM。
</aside>

<!-- v -->

### 规格进来，两个乘数出去

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 210, "rankSpacing": 28, "nodeSpacing": 28}}}%%
%% 图：从模型与集群规格到真实吞吐的量与量依赖
flowchart LR
    SPEC["<b>规格输入</b>"]
    MEM["<b>字节与 FLOP</b>"]
    SHARD["<b>切分与通信</b>"]
    FRAME["<b>分片边界</b>"]
    MFU["<b>MFU</b>"]
    MTBF["<b>集群 MTBF</b>"]
    CKPT["<b>ckpt 开销 δ</b>"]
    TAU["<b>间隔 τ</b>"]
    EFF["<b>有效时间</b>"]
    COST["<b>真实吞吐</b>"]
    SPEC --> MEM --> SHARD --> FRAME --> MFU --> COST
    SPEC -->|"卡数"| MTBF
    FRAME -->|"分片布局"| CKPT
    CKPT --> TAU
    MTBF --> TAU
    TAU --> EFF
    MTBF --> EFF
    EFF --> COST
```

<aside class="notes" markdown="1">
这张图是总纲的量与量依赖图：规格是唯一的外部输入，其余每个量都是它的函数。两条线各自往下算——字节与 FLOP → 切分 → 分片边界 → MFU 是性能线；卡数 → M，加上分片布局推出的 δ，在 τ 处汇合成有效训练时间，是可靠性线。图上各量对应的篇目：字节与 FLOP 是第一篇，切分与通信是第二篇，分片边界是第三到六篇，MFU 是第七篇，ckpt 开销 δ 与间隔 τ 是第八篇，集群 MTBF 与有效时间是第九到十一篇。分片边界是唯一同时流向两侧的量：它既决定通信能不能重叠，也决定 checkpoint 要写哪些字节。最后 MFU 与有效训练时间是两个独立乘数，只提一个的收益会被另一个吃掉——这是系列分成前后两半的理由。
</aside>

---

## 十一篇怎么连起来

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：十一篇的依赖关系：箭头尾端的结论被箭头头端当作前提
flowchart TB
    L1["01 状态"] --> L2["02 并行"]
    L2 --> F
    subgraph F["框架四篇"]
        direction TB
        L3["03 Megatron"]
        L4["04 DeepSpeed"]
        L5["05 torchtitan"]
        L6["06 对比"]
    end
    L2 & F --> L7["07 千卡配置"]
    L1 & L2 --> L8["08 checkpoint"]
    L8 --> L9["09 容错"]
    L1 & L8 --> L10["10 稳定性"]
    L7 & L9 & L10 --> L11["11 可观测"]
```

<aside class="notes" markdown="1">
箭头是推导或前置上的依赖，不是阅读顺序：箭头尾端的结论被箭头头端当作前提。01 的字节账是 02 的输入（放不下才要切），02 的切分方案是框架四篇的共同问题（同一个切法，三种容器），02 与框架四篇一起决定 07 能算出什么配置；01 与 02 决定 08 落盘哪些字节，08 的 δ 决定 09 的间隔，08 的可回放性决定 10 能回退到哪一步；07、09、10 的量都要变成 11 的指标。
</aside>

---

## 01 · 状态解剖：三种是 N 的线性函数，一种是 token 数的

**每参数 16 字节——70B 常驻 1.13 TB，一张 80 GB 卡的 14 倍**

![四种状态在一个 step 内的显存占用随时间变化：bf16 参数 2N 与优化器状态 12N 是两条常驻的水平带；激活在前向逐层堆高、反向逐层释放，峰在前向末](/img/in-post/training-state-step-timeline.svg){: style="max-height: 340px"}

<aside class="notes" markdown="1">
原文 /training-state-anatomy-memory-and-mfu.html。70B 每层激活 2.28 GB；每 token 449 GFLOP。
结论原文：每参数 **16 字节**（Megatron fp32 累加梯度 18）——70B 常驻 **1.13 TB**、405B 6.49 TB，是一张 80 GB 卡的 14 倍；激活每层 $$sbh(34 + 5as/h)$$，FlashAttention 后 $$34sbh$$；每 token $$6N + 6Lsh$$ FLOP。
Llama 式层（SwiGLU + GQA）的系数是 40.5 而不是 34，70B 每层 2.72 GB，约 1.2 倍。
各篇关键词：01 参数 / 梯度 / 优化器状态 / 激活的字节数与 MFU；02 每种并行切哪种状态、付哪种通信；03–06 Megatron / DeepSpeed / torchtitan 里找同一个系数，再并排对比；07 先算再试：并行搭配、micro-batch、重计算；08 两样状态写到持久存储、重分片恢复；09 故障率数学、straggler、SDC；10 让数值不跑飞、数据可回放；11 让字节数与位置成为指标、hang 排查。
</aside>

<!-- v -->

### 三个数的包含关系，与 MFU / HFU

![最外层是驱动看到的本进程占用（上限约 79.6 GiB）；其中 CUDA context + 库 kernel（0.5–1 GiB）与 NCCL buffer；PyTorch 的 reserved 里是 allocated + 碎片](/img/in-post/training-state-memory-nesting.svg){: style="max-height: 330px"}

<!-- v -->


### 要点

- 千卡 dense ≥ 40% MFU 是好成绩

<!-- v -->


### 常见误区

- **MFU 不含重计算、HFU 含**；全量重计算 $$\text{HFU}=\tfrac43\,\text{MFU}$$——「开重计算后 MFU 上去了」是误区

---

## 02 · 并行策略全景：每一个「切」对应一种通信

**并行是状态的放置方案——TP 锁 NVLink、PP 放最远**

![四级 ZeRO 在 4 张卡上的状态放置：DP 每卡持有整份 P、G、O；ZeRO-1 切 O；ZeRO-2 再切 G；ZeRO-3 再切 P](/img/in-post/parallelism-zero-stages.svg){: style="max-height: 360px"}

<aside class="notes" markdown="1">
原文 /parallelism-strategies-which-state-to-shard.html。
Llama 3 论文（Dubey et al. 2024）Table 4 给的 405B 配置有三档，16K 卡上是其中**两档**：$$s = 8192$$ 时 TP = 8、CP = 1、PP = 16、DP = 128（8K 卡那档 DP = 64）；长上下文阶段 $$s = 131072$$ 时 TP = 8、**CP = 16**、PP = 16、DP = 8，四维乘积也是 16384 张卡。本页的通信数字是 $$s = 8192$$ 那档：每 step TP 237 GB NVLink、DP 12.6 GB IB、PP 1.07 GB IB；每卡常驻 13 GB、在途激活可达 73 GB。长上下文档的 CP = 16 只多 16 GB（all-gather K/V，论文的做法，不可重叠）到 24 GB（Ring，可重叠）的 IB 通信，原因是 GQA 让 405B 的 K/V 只有 Q 的 1/16。
表里的 2N、3N 单位是元素，按一个 micro-batch 计。有 m 个 micro-batch 时，ZeRO-1 仍是每 step 一遍 2N；FSDP 默认 3N·m，推迟归约 (m + 2)N，再加前向后不 reshard 2N。
结论原文：并行是**状态的放置方案**；不可重叠且量大的放最近（TP 锁在 NVLink 内，$$N_t \le 8$$），可重叠的放远（PP 量最小放最远）；组合顺序 **TP → CP → PP → DP**。
</aside>

<!-- v -->

### TP：列切不通信、行切要 all-reduce

![上：列切——A 竖着切成四条，输入 X 完整、输出是 Y 的列块，不需通信；下：行切——输入 X 必须按列切，输出是部分和，要 all-reduce](/img/in-post/parallelism-tp-column-row-split.svg){: style="max-height: 300px"}

| 并行 | 切什么 | 通信（元素，m = 1） | 链路 |
|---|---|---|---|
| DP / ZeRO-1 / ZeRO-2 | 复制 / O / O + G | 2N | 可重叠，放最远 |
| ZeRO-3 / FSDP | P + G + O | **3N**，默认每个 micro-batch 一遍 | 可重叠 |
| TP | 每层的矩阵 | 每层 2 + 2 次 all-reduce | **不可重叠**，NVLink 内 |
| PP | 层 | 层间激活，最小 | 可重叠；气泡 (p−1)/m，交错后 (p−1)/(vm) |

<!-- v -->

### PP：GPipe 与 1F1B；CP：ring attention

![GPipe 与 1F1B 的流水线时间表对比：GPipe 每个 stage 先做完全部前向再反向，两头各有 p−1 格气泡且激活堆到 m 份；1F1B 交替前反向，激活最多 p 份](/img/in-post/parallelism-pipeline-gpipe-vs-1f1b.svg){: style="max-height: 280px"}

![四张卡围成一个环，每张卡固定持有自己的 Q 块，K/V 块沿环 send/recv，4 步 × 4 卡每格是该卡该步用的 K/V 块](/img/in-post/parallelism-ring-attention.svg){: style="max-height: 200px"}

<!-- v -->

### 1F1B 逐时隙：气泡不变，在途激活封顶 p − i

![p = 4、m = 8 的 1F1B 时间表共 22 个时隙，每个 stage 下面一行是在途激活数，峰值 4、3、2、1](/img/in-post/parallelism-strategies-which-state-to-shard-1f1b-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /parallelism-strategies-which-state-to-shard.html 五.3，原文里这张图可以逐步播放。p = 4、m = 8，一格一个 micro-batch 在一个 stage 上的前向或反向（反向按等长画）。Megatron 里 stage i 先发 p − i − 1 个前向（3、2、1、0），然后一前一反，最后做完剩下的反向；在途数是 input_tensors 的长度，前向 append、反向 pop(0)。总长 22 = 2(m + p − 1) 格，每个 stage 16 格干活、6 格气泡，和 GPipe 一样；在途峰值 4 / 3 / 2 / 1 = p − i，GPipe 是 m = 8。
</aside>

<!-- v -->

### Interleaved 1F1B：一个 micro-batch 在两张卡之间往返两次

![p = 2、v = 2、m = 4 的 interleaved 1F1B 时间表共 18 个时隙，卡 0 持 stage 0、2，卡 1 持 stage 1、3，每张卡下面两行是两个 chunk 的在途激活数](/img/in-post/parallelism-strategies-which-state-to-shard-interleaved-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /parallelism-strategies-which-state-to-shard.html 五.4，原文里这张图可以逐步播放。顺序按 Megatron get_schedule_table 与 get_pp_rank_microbatches：micro-batch 每 p = 2 个一组，组内先 chunk 0 后 chunk 1；warmup = (p − rank − 1) × 2 + (v − 1) × p，卡 0 四个、卡 1 两个；反向 chunk 逆序：B0² B1² B0⁰ B1⁰。每张卡 16 格干活、2 格气泡，不交错时 4 格，(p − 1)/m → (p − 1)/(vm)。代价：卡 0 在途峰值 5 份半段激活（不交错 4 份），stage 边界从 1 个变 3 个。
</aside>

---

## 03 · Megatron-LM：bf16 参数常驻完整

**bf16 参数拍进连续 buffer 从不释放；优化器状态按字节区间切到 DP**

![_ParamAndGradBuffer：param_data、grad_data 与 bucket 的布局](/img/in-post/megatron-deepspeed-torchtitan-param-and-grad-buffer.svg){: style="max-height: 330px"}

<aside class="notes" markdown="1">
原文 /megatron-lm-architecture-and-source-guide.html。
参数 all-gather 既不在 `optimizer.zero_grad()` 里发，`overlap_param_gather=True` 时也不在 step 里发：`DistributedOptimizer.step_with_ready_grads()` 的 `should_sync_params` 为 False，只把主参数分片拷回 param_data。下一 step 前向的 `DistributedDataParallel._make_forward_pre_hook()` 按参数调 `finish_param_sync()`：第一个 bucket 还没发就当场发出并等完，再异步发 `next_param_gather_bucket_group`（倒序链接），之后逐 bucket 接力，所以下一 step 能边算边收。不开 overlap 时才由 `start_param_sync_for_bucket_group_subset()` 在 step 里同步 all-gather。
</aside>

<!-- v -->

### 一个 step 的调用主线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 185}}}%%
%% 图：Megatron 一个 step 的调用主线
flowchart LR
    C["<b>setup_model_and_optimizer()</b>"]
    E["<b>train_step() 清梯度</b>"]
    FB["<b>forward_backward_func()</b>"]
    G["<b>finalize_model_grads()</b>"]
    H["<b>optimizer.step()</b>"]
    C --> E --> FB --> G --> H
    H -.->|"all-gather 留给下一 step 的前向 pre-hook 发出并等"| FB
```

<aside class="notes" markdown="1">
三个核心对象都在 `setup_model_and_optimizer()` 里诞生：TP 分片参数、`_ParamAndGradBuffer` 的两段连续内存、按字节区间切开的 fp32 主参数分片。`train()` 把 `no_sync` / `start_grad_sync` / `start_param_sync` / `finalize_model_grads` 四个回调挂到 `config` 上，调度函数只认这四个回调。进程组由 `initialize_model_parallel()` 里的 `RankGenerator(order="tp-cp-ep-dp-pp")` 枚举出来，放进 `ProcessGroupCollection` 显式传给各模块（旧的全局读取函数已弃用）。
</aside>

<!-- v -->

### bucket 接力：反向里 reduce-scatter，下一 step 前向里 all-gather

![最后一个 micro-batch 反向里逐 bucket 发 reduce-scatter，下一 step 前向里逐 bucket 接力 all-gather](/img/in-post/megatron-lm-architecture-and-source-guide-bucket-relay-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /megatron-lm-architecture-and-source-guide.html 六.4，原文里这张图可以逐步播放。buffer toy 的 WL / W2 / W1 共 22 个元素、DP = 2，bucket_size 取 4 切成 bucket0 = WL [0,12)、bucket1 = W2 [12,16)、bucket2 = W1 [16,22)。反向依次算 WL、W2、W1，每个 bucket 收齐就异步 reduce-scatter，与后面层的反向重叠；rank0 拿 [0,6)、[12,14)、[16,19) 共 11 个元素，step 只更新这 11 个、不发 all-gather。下一 step W1 的 pre-hook 发现 bucket2 未发，当场发出并等完，再异步发 bucket1；W2 的 pre-hook 等 bucket1 再发 bucket0。
</aside>

<!-- v -->

### 开 SP 时列切层的反向：两段通信各藏在一个 GEMM 后面

![开 sequence parallel 时列切线性层的反向：all-gather 与 dgrad 重叠、reduce-scatter 与 wgrad 重叠](/img/in-post/megatron-lm-architecture-and-source-guide-sp-backward-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /megatron-lm-architecture-and-source-guide.html 六.2，原文里这张图可以逐步播放。TP = 2、每 rank 序列分片 2 行、隐维 2：异步 all-gather 输入得到 4×2 的 total_input，同时算 dgrad G0 @ W0；等完后异步 reduce-scatter 两个 rank 的 dgrad，rank 0 拿第 0–1 行 [[3,0],[1,2]]，同时 wgrad G0.t() @ total_input = [[3,2],[2,1]] 直接累加进 main_grad，[[1,0],[0,1]] → [[4,2],[2,2]]。两处都靠 CUDA_DEVICE_MAX_CONNECTIONS=1 让通信 kernel 先入队。
</aside>

<!-- v -->


### 要点

- 每参数常驻 $$2+4+12/N_d$$；通信 $$\text{RS}+\text{AG}=2N$$ 个元素、6 字节 / 参数，每 step 一遍，两处都与计算重叠

---

## 04 · DeepSpeed：参数是空壳，碎片是常态

**Stage 3：bf16 参数常驻 $$1/N_d$$ 碎片，`param.data` 一次前反向换四次身份**

![上排是 W_k 的 8 个常驻分片；下排是前向 pre-hook all-gather 后每卡临时持有的完整 bf16 W_k](/img/in-post/deepspeed-f1-8-gpus-zero3.svg){: style="max-height: 330px"}

<aside class="notes" markdown="1">
原文 /deepspeed-architecture-and-source-guide.html。
「参数是空壳」是字面意思：`_partition()` 把完整数据切成 `dp_size` 段、只留本 rank 一段进 `ds_tensor`，然后 `free_param()` 把 `param.data` 换成 `torch.empty(0)`——`param.shape` 读出来是 `(0,)`，真实形状只留在 `ds_shape` 里。窗口之外读 `param.data` 不报错，拿到的就是那个 0 元素张量。取回靠 `_pre_forward_module_hook` → `ParamCoordinator.fetch_sub_module()` → `all_gather_coalesced()`，`ds_status` 走 NOT_AVAILABLE → INFLIGHT → AVAILABLE，算完 `release_sub_module()` → `partition()` 换回空张量。
</aside>

<!-- v -->

### Stage 3 协调器：按 trace 预取，一层取回、计算、释放

![toy 两层的 Stage 3 协调器逐步状态：ds_status、inflight 登记表、available 元素数、活着的字节与 IPG 桶](/img/in-post/deepspeed-architecture-and-source-guide-stage3-prefetch-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /deepspeed-architecture-and-source-guide.html 六.4，原文里这张图可以逐步播放。toy 两层：layer0 = W1，12 个 fp32 共 48 B；layer1 = W2 + b，10 个共 40 B；预取深度 1。fetch_sub_module 先 all-gather 并等当前层，再按 trace 预取下一层，算完 release。前向活着的字节 48 → 88 → 88 → 40 → 40 → 0，available 元素数 12 → 22 → 22 → 10 → 10 → 0；反向 40 → 88 → 88 → 48 → 48 → 0。每次只预取一层是示意：默认会一直预取，直到完整参数累积到 `stage3_max_live_parameters`（10 亿个元素）才停，近期还要用的也不释放。反向里 dW2、db 进 IPG 桶（10 个元素），dW1 来时 10 + 12 超过 reduce_bucket_size = 16，先在 reduce_and_partition_stream 上 reduce-scatter dW2、db；epilogue 再 reduce-scatter dW1。第一个 step 只记 trace、不预取。
</aside>

<!-- v -->


### 要点

- 每参数常驻 $$(16\text{ 或 }18)/N_d$$ + 临时取回的完整参数；通信每个 micro-batch $$3N$$ 个元素、6 字节 / 参数；hook 外拿到空张量

---

## 05 · torchtitan：fp32 分片既是参数也是主参数

**bf16 不常驻：参数是 `Shard(0)` fp32 DTensor，unshard 出临时 bf16**

![fully_shard 参数生命周期三泳道：fp32 Shard(0) 常驻，计算用临时完整 bf16](/img/in-post/torchtitan-f5-param-lifecycle.svg){: style="max-height: 330px"}

<aside class="notes" markdown="1">
原文 /torchtitan-architecture-and-source-guide.html。
装配顺序就是架构：meta 设备上构造（只有形状没有存储）→ parallelize → `to_empty()` + `init_weights()` → 再建优化器，所以优化器拿到的已经是分片。FSDP 单元按层划分：本篇的 Llama 3.2 1B 走 `_1b()` 里 `enable_weight_tying=True` 的绑定权重那一支，`tok_embeddings`、`norm`、`lm_head` 被放进**同一个** FSDP 单元，16 个 Transformer 层各占一个；根模块那次 `fully_shard()` 没有剩下的参数可切，作用是让它成为 root。tied 后 $$N = 1{,}235{,}814{,}400$$，比 Megatron / DeepSpeed 两篇用的未绑定 1,498,482,688 少一个词表矩阵 128256×2048。
</aside>

<!-- v -->

### FSDP2：四条流、event 与隐式预取

![FSDP2 前向与反向：copy-in、all-gather、计算、reduce-scatter 四条流上的事件，wait_stream 与 wait_event 依赖，AG L1 与前向 L0、AG L0 与反向 L1、RS L1 与反向 L0 重叠](/img/in-post/torchtitan-architecture-and-source-guide-fsdp2-streams-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /torchtitan-architecture-and-source-guide.html 六.4，原文里这张图可以逐步播放。4 rank、两个块、每块一个 16×16 权重，每 rank 分片 64 个元素。`FSDPCommContext.lazy_init()` 建四条流：all_gather_copy_in_stream、all_gather_stream、reduce_scatter_stream、all_reduce_stream（只给 HSDP）。前向：copy-in 流拷入 64 个 bf16，all-gather 流 wait_stream 后 all-gather 成 256 个 bf16 并 record event，计算流 wait_event 后 copy-out、算前向；CPU 跑在 GPU 前面，pre_forward(L1) 的 all-gather 和前向 L0 同时跑，这是隐式预取。反向：pre_backward(L1) 里 `_backward_prefetch()` 取 post_forward_order[0] = L0 提前发 all-gather；post_backward 拷入后 reduce-scatter 流 wait_stream，256 → 64 个 fp32，RS L1 与反向 L0 重叠；finalize_backward 让计算流等最后一个 post-reduce event。torchtitan 的 dense 模型只用隐式预取，开 EP 才设显式预取。
</aside>

<!-- v -->


### 要点

- 每参数常驻 $$16/N_d$$ + 临时 bf16；通信默认每个 micro-batch $$3N$$ 个元素、8 字节 / 参数（梯度按 fp32 归约）

---

## 06 · 三个框架对比：通信差在次数，格式由表示决定

**ZeRO-1 每 step 归约一遍，ZeRO-3 每个 micro-batch 一遍**

| 框架 | 每参数常驻 | 通信（元素；字节 / 参数；次数） | 进程组 |
|---|---|---|---|
| Megatron Core 0.21 | $$2+4+12/N_d$$ | $$2N$$；6；每 step 1 遍 | `RankGenerator(order="tp-cp-ep-dp-pp")` |
| DeepSpeed 0.20 Stage 3 | $$(16\text{ 或 }18)/N_d$$ + 临时完整参数 | $$3N$$；6；m 遍 | `mpu` 委托 |
| torchtitan v0.5（FSDP2） | $$16/N_d$$ + 临时 bf16 | $$3N$$；8；默认 m 遍 | `DeviceMesh` + DTensor |

<aside class="notes" markdown="1">
原文 /megatron-deepspeed-torchtitan-architecture-and-source-guide.html。
每参数字节的来历：Megatron 是 fp32 梯度 RS 4 + bf16 参数 AG 2；DeepSpeed 是 bf16 的 2 + 2 + 2；torchtitan 是两次 bf16 AG 加一次 fp32 RS，2 + 2 + 4。真正拉开差距的是次数。
分片的**表示**决定可组合性和 checkpoint 格式——`ds_tensor` 灵活但私有、`FlatParameter` 高效但抹掉身份、`DTensor` 自描述可组合。
</aside>

<!-- v -->

### 从同一个问题分叉、合流、再分叉

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 215}}}%%
%% 图：三个框架从同一个问题分叉、合流、再分叉的四层
flowchart TB
    Q["<b>同一个问题</b>"]
    Q --> MS
    Q --> DS
    Q --> TS
    MS["<b>Megatron：切字节区间</b>"]
    DS["<b>DeepSpeed：切每个参数</b>"]
    TS["<b>torchtitan：切每个参数</b>"]
    MS --> MC["<b>通信由优化器与 DDP 发起</b>"]
    DS --> HK
    TS --> HK
    MS -.->|"Megatron-FSDP"| HK
    HK["<b>通信由每层的 hook 发起</b>"]
    MC --> MK["<b>checkpoint 按字节区间</b>"]
    HK -->|"私有约定"| DK["<b>checkpoint 按 rank</b>"]
    HK -->|"分片自描述"| TK["<b>checkpoint 按参数名</b>"]
```

<aside class="notes" markdown="1">
四层：同一个问题 → 切的单位（字节区间 vs 每个参数）→ 谁发起通信（优化器与 DDP 的两大块 vs 每层 hook 的三小块）→ checkpoint 格式。容器决定格式：字节区间要靠偏移重建参数，`ds_tensor` 是私有约定所以换并行度要先转 universal，`DTensor` 自描述所以 DCP 能直接按参数名重分片。Megatron-FSDP 打开后也走 hook 那条路；它以 v2 为主线（尚未稳定），v1 与 PyTorch FSDP2 后端计划弃用。
</aside>

<!-- v -->


### 要点

- 选型：千卡 MFU → Megatron；零侵入放大 → DeepSpeed；新组合并行 → torchtitan

<!-- v -->


### 常见误区

- 「FSDP2 比 FSDP1 通信少所以快」——次数与量相同；差别是可组合性

---

## 07 · 千卡配置实战：70B、1024 张 H100，先算

**每卡 token 少时选 PP + ZeRO-1 不选 FSDP**

| 候选 A | 值 |
|---|---|
| 并行 | TP8 / PP4（v = 4 交错）/ DP32 |
| micro-batch | b = 1、m = 16；气泡 4.7% |
| 每卡显存 | 约 55 GB，不重计算 |
| 理论 step | 1.86 s；目标 42% MFU ≈ 4.43 s ≈ **95 万 token/s** |
| 只有 32% 时缺的 10 个点 | 配置约 7、硬件约 2、结构约 0.5、管线约 0.5 |

<aside class="notes" markdown="1">
原文 /thousand-gpu-configuration-and-mfu-tuning.html。s = 8192、global batch 4M。
结论原文：推导顺序 **TP → PP → DP → CP**；每卡 token 少时选 **PP + ZeRO-1 不选 FSDP**（FSDP128 默认每卡每 step 282 GB 节点间通信、5.6 s，盖不住；推迟归约并且前向后不 reshard 能降到 35–53 GB，但每卡显存到 72–89 GB；候选 A 是 13.2 GB、0.26 s）；MFU 损失拆成七项各自标价，先修配置错误。
显存口径（与[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)对账）：唯一的硬约束是**静态状态 + 在途激活 + 8 GB 开销 ≤ 80 GB**，那 8 GB 是 CUDA context、NCCL buffer、库 workspace 与分配器碎片的预留，约占一成，所以留给张量的是 72 GB（约 67 GiB）。候选 A 的「约 55 GB」已含这 8 GB：静态 14.1 + 在途激活 32.5（第一个 stage 在途 95 层，每层 285 MB × 1.2）+ 8。b = 2 时约 87 GB，放不下。
预期 MFU：七项预算相加约 3.84 s（48%），另留 0.59 s 余量给优化器、日志、stage 不均衡和抖动，目标 4.43 s = 42%。
七项的顺序：① PP 气泡 ② 未重叠通信 ③ 重计算 ④ 数据等待 ⑤ kernel 效率 ⑥ CPU 发射开销 ⑦ straggler。前六项一份 trace 能测，第七项要比同一个 stage 各 rank 的计算时长，用最慢 rank 减去本 rank。④ 与 ⑥ 都是「GPU 全空」，只差 CPU 线程当时在不在 DataLoader 里；② 与 ⑦ 都是「通信 kernel 很长」，只差是带宽不够还是在等别人。
第六章那张「32% 是怎么来的」拆解表是**构造的示例**，用来演示拆解方法，不是实测。
</aside>

<!-- v -->


### 要点

- 全量重计算 +33% FLOP 省 94% 激活；FP8 step 时间降 14–19%

<!-- v -->


### 常见误区

- 「PP 加深激活就少」——1F1B 第一个 stage 同时持有 p 个 micro-batch 的激活；减激活靠 micro-batch、SP、CP、重计算

---

## 08 · 分布式 checkpoint：磁盘上是「全局张量的一组分片」

**唯一字节与并行配置无关 → 零通信重分片；存得起多密看 δ**

$$
\tau_{opt} = \sqrt{2\,\delta\,M},\qquad \text{最小浪费} = \sqrt{2\delta / M}
$$

| 保存方式 | δ | τ_opt | 最小浪费（M ≈ 3.1 h） |
|---|---|---|---|
| 同步、rank-0 汇总写单文件（5 GB/s） | 1140 s | 84 min | **约 45%** |
| 同步、分片写到 100 GB/s 的 PFS | 57 s | 19 min | 10.1% |
| 同步、分片写到 500 GB/s 的 PFS | 11 s | 8.2 min | 4.4% |
| 异步、只等 staging（假设值） | 2 s | 3.5 min | **1.9%** |

<aside class="notes" markdown="1">
原文 /distributed-checkpoint-format-async-save-and-resharding.html。Young 公式 $$\tau_{opt} = \sqrt{2\delta M}$$，最小浪费 $$\sqrt{2\delta/M}$$；$$M \approx 3.1$$ h 来自 Llama 3 的 54 天 / 419 次意外中断。
中间两行说明同步保存亏不亏要看存储的聚合带宽：低于约 100 GB/s 时**无论如何调间隔**都要浪费 10% 以上，500 GB/s 以上只浪费不到 5%。下面几种情况异步才是必需：存储慢或与别的任务共用、计划通信慢、要存得比最优间隔更密（例如为 loss spike 回退）、规模更大 M 更短。1024 卡的 M 约 48.8 h，70B 写到 100 GB/s 约 10 s，同步也只浪费约 1.1%。异步把最优间隔压到 3.5 分钟，此时约束换成「后台写入时间 < 间隔」：5.7 TB 在 3.5 分钟内写完要 27 GB/s 聚合带宽，PFS 做得到，但每天 400 次 × 5.7 TB = 2.3 PB/天，保留策略必须跟上。
</aside>

<!-- v -->

### 保存计划去重：重复块派给计划字节最少的 rank

![coordinator 按块第一次出现的顺序去重：rank 0 的三块之后，train_state 派给计划字节为 0 且编号最小的 rank 1](/img/in-post/distributed-checkpoint-format-async-save-and-resharding-dedup-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /distributed-checkpoint-format-async-save-and-resharding.html 四.2「Planner：谁写什么」，原文里这张图可以逐步播放。4 个 rank 各有 w、opt.m、opt.v 的一块（各 6 个 float32 = 24 B）和一份 train_state（int64，8 B），普通 tensor 在每个 rank 上都生成 WriteItem。coordinator 先处理 rank 0 的三块，rank 0 累计 72 B；train_state 的候选 rank 0–3 此刻是 72 / 0 / 0 / 0 B，派给 rank 1，其余三个删掉。最终计划字节 72 / 80 / 72 / 72；每项在文件里占 1577 B，`__1_0.distcp` 6308 B，其余 4731 B，与实测一致。
</aside>

<!-- v -->


### 常见误区

- 405B 5.7 TB：分片写每卡 350 MB，500 GB/s 聚合带宽下 11 s；「大小随并行配置变」不成立——去掉 DP 复制的唯一字节不变

---

## 09 · 容错与弹性：故障是常态，有效时间是五项公式

**先压 δ；再看 hang 占比，低于一半先缩重启，高于一半先缩检测**

$$
G = \frac{1 - (T_d + T_r + T_l + \tau/2)/M}{1 + \delta/\tau}
$$

| Llama 3 405B | 数 |
|---|---|
| 中断成因 | 78% 硬件、58.7% GPU；M = $$M_{gpu}/N$$，16K 卡 M ≈ 3.1 h，1024 卡约 48.8 h |
| 16K 卡：慢存储同步 → 异步 → 压检测与重启 | 71–76% → 87–92% → 92.6–93.6%（时长为假设） |

<aside class="notes" markdown="1">
原文 /fault-tolerance-and-elastic-training.html。Llama 3 论文第 3.3.4 节：16K 卡、54 天窗口里 466 次中断，47 次计划内、419 次意外，平均每 3.1 小时一次；意外里约 78% 归因硬件、GPU（含 HBM3）58.7%、6 次（1.4%）是 SDC。
**检测时间要按 hang 占比 h 平均**：只有 hang 才等满 NCCL watchdog 的 600 s，进程崩溃这类显式故障约 5 s 就知道，T_d = h × 600 + (1 − h) × 5。表里每个范围的两端是 h = 100% 和 h = 0。异步保存之后，h 低于约一半时最大的是重启（2.7%），高于一半才是检测（h = 100% 时 5.5%）。A → B 的约 16 个点全部来自 δ，把存储带宽提到 500 GB/s 与改异步效果几乎一样。δ 再降到 2 s 是 95% 上下。1024 卡上几个场景是 93.8%–98.8%，差别不大。
**监视者比被监视者活得长**：NVRx 的 `ft_launcher`（`LocalElasticAgent.setup_rank_monitors_early()`）在拉起 worker **之前**就为每个 local rank fork 出一个 `RankMonitorServer` 子进程，这些监视进程**不随 worker 重启而重建**——`_start_workers()` 每次只用 `_send_cycle_to_rank_monitors()` 把新的 cycle 号发给它们，任务结束才 `shutdown_rank_monitors()`。超时后 `_shutdown_rank()` 用 `SIGKILL` 杀掉该 rank，把隐式故障转成显式故障。
**torchft 的 T_d 从几秒到一分多钟**：其余副本先要从坏掉的那次副本间 all-reduce 里出来（对端进程死了通常很快报错，对端卡住要等进程组超时，torchtitan 推荐 60 s），然后才轮到心跳。一个副本死了、心跳还没超时的那几秒里，其余副本被「等 straggler」那条规则拦着等它；心跳一超时（`heartbeat_timeout_ms` 默认 5000）它就不再算 healthy，「活着的都来了」随之成立，**新 quorum 立刻形成**。`join_timeout_ms`（默认 60 s）只是它的上限。
</aside>

<!-- v -->

### 一次故障的处理主线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 180, "rankSpacing": 28, "nodeSpacing": 28}}}%%
%% 图：一次故障的处理主线：发现、判类、处置、回退与时间账
flowchart LR
    F["<b>故障发生</b>"] --> DET["<b>怎么发现</b>"]
    DET --> Q1{"哪一类？"}
    Q1 -->|"停了或不再前进"| Q2{"哪条路径？"}
    Q1 -->|"没停，只是变慢"| ST["<b>定位慢 rank</b>"]
    Q1 -->|"算错但不报错"| SD["<b>重跑定责</b>"]
    Q2 -->|"进程已死"| R1["进程重启"]
    Q2 -->|"有热备节点"| R2["作业内重启"]
    Q2 -->|"有复制维"| R3["副本组弹性"]
    R1 --> LD
    R2 --> LD
    R3 --> LD
    LD["<b>回到 ckpt</b>"]
    ST --> ISO
    SD --> ISO
    ISO["<b>隔离与自检</b>"]
    LD --> ACC
    ISO --> ACC
    ACC["<b>故障代价</b>"]
```

<aside class="notes" markdown="1">
图上各格对应的章节：怎么发现是第三章，三条恢复路径分别是第四、五、六章，隔离与自检是第七章，定位慢 rank 是第八章，重跑定责是第九章，故障代价回到第二章的公式。「卡住」与「算错」同样是故障，而且更难发现——这是分成三条处置路径的理由。三条恢复路径的差别只在重建的范围：torchrun 重启和作业内重启都把进程、CUDA、NCCL communicator 全部重建，后者由热备节点顶上坏节点，省掉等替换节点的时间；副本组弹性连 checkpoint 都不读，回归的副本从邻居拷参数。最后一格的那五项就是有效训练时间公式的分子，哪一项最大决定下一步缩短哪一段。
</aside>

<!-- v -->

### torchft：副本掉线、新 quorum、heal 回归

![torchft 一个副本掉线到回归：等心跳超时成立新 quorum、重建进程组、掉线那一步作废、回归时从副本 0 heal](/img/in-post/fault-tolerance-and-elastic-training-quorum-heal-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /fault-tolerance-and-elastic-training.html 六.2 与六.3，原文里这张图可以逐步播放。3 个副本沿用 toy：step 0–2 quorum [0, 1, 2]、quorum_id 1，w = −0.5420。step 3 副本 1 掉线，副本 0、2 的 allreduce 出错、report_error，should_commit 返回 False，这一步作废。重新请求 quorum 时 Lighthouse 每 100 ms 判一次，副本 1 心跳未超时（5 s）前被「等 straggler」拦住；5 s 后成立 [0, 2]，成员变了 quorum_id 加到 2，两个 Manager 调 pg.configure() 重建进程组。step 3 重做 w = −0.6878；step 4 fast quorum，quorum_id 不变、不重建，w = −0.8190。副本 1 以 _step 0 回来，quorum [0, 1, 2]、quorum_id 3，落后于 max_step 5，按 (i + group_rank) % 2 分到副本 0，拉回 w = −0.8190；step 5 三副本 w 都是 −0.9371。
</aside>

<!-- v -->


### 要点

- 间隔由 $$\sqrt{2\delta M}$$ 决定：δ 不变缩间隔只是多付保存代价

<!-- v -->


### 常见误区

- 「straggler = 坏卡」——多数是序列长度 / stage 不均衡、每步换 rank

---

## 10 · 稳定性与数据管线：五种成因各有信号指纹

**三种形态 × 五种成因，靠事前记录的原始值归因；处理 = 回退 + 跳过**

| 成因 | 指纹 |
|---|---|
| 学习率 | 与调度拐点对齐；param norm 加速 |
| bf16 精度 | 没有前兆，grad norm 单步跳、立刻回落 |
| attention logit | max logit 单调升过约 100 |
| 坏数据 | 按原顺序重跑在同一步再现；跳过那个 batch 后消失 |
| 优化器状态 | grad norm 先有一段低平台，再放大；换数据顺序后消失 |

<aside class="notes" markdown="1">
原文 /training-stability-and-data-pipeline.html。裁剪阈值 1.0。
处置的算力代价：设 checkpoint 间隔 τ = 100 步、回退 k = 100 步、告警到处置的延迟 w = 50 步，$$T - T_c$$ 落在 [100, 200) 之间，一次处置是 $$w + (T - T_c)$$，即**约 150–250 步、均值约 200 步**；对一个 100 万步的任务是 0.02%，一次训练里 20 次 spike 合计不到 0.5%。这笔账说明回退 + 跳过是便宜的——贵的是发现它所需的信号与响应，以及让它成为可能的 checkpoint 密度与数据可回放性。
</aside>

<!-- v -->

### 数据位置怎么恢复：一个整数，还是每个 rank 一份状态

**位置记在全局序列上才能换 DP 数**

![一个 DP rank 的迭代器状态：切片、打包后的行、预取队列与存下的状态](/img/in-post/training-stability-and-data-pipeline-iterator-state.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /training-stability-and-data-pipeline.html 第七章，源码为 Megatron Core 0.21.0 与 torchtitan v0.5.0。
Megatron 先拼好全局样本序列再按 rank 分，位置是一个整数 consumed_train_samples，换 DP 数照样能接。torchtitan 的 GrainDataLoader 先按 DP 切片、再由各 rank 自己打包，状态里的下标是本 rank 切片内的，换 DP 数时 load_state_dict 直接抛 ValueError。
图里第 3、4 步的行已经预取，但没交付，不计入状态，恢复后重新生成。恢复时只校验 version、dp_world_size 和本 rank 的键；seed、混合权重、tokenizer 变了不会报错。图中数字来自一个纯 Python 小模型，不是 Grain 实跑。
</aside>

<!-- v -->

### 归因决策树：先看发散，再依次排除

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 150, "rankSpacing": 26, "nodeSpacing": 26}}}%%
%% 图：loss spike 归因的决策树
flowchart LR
    S["<b>loss 单步跳升</b>"] --> Q0{"已发散？"}
    Q0 -->|"是：先回退再归因"| Q1
    Q0 -->|否| Q1{"logit 高？"}
    Q1 -->|是| C3["logit 增长"]
    Q1 -->|否| Q2{"norm 快？"}
    Q2 -->|是| C1["学习率"]
    Q2 -->|否| Q3{"单 rank？"}
    Q3 -->|是| C4["坏数据"]
    Q3 -->|否| Q4{"有平台？"}
    Q4 -->|是| C5["优化器状态"]
    Q4 -->|否| Q5{"即回落？"}
    Q5 -->|是| C2["bf16 精度"]
    Q5 -->|否| W["瞬时，等待"]
```

<aside class="notes" markdown="1">
菱形按「先看发散，再依次排除」的顺序问，六个判据的完整写法是：是否已 NaN 或持续上升；max attention logit 是否单调升过约 100；param norm 增速是否变快且 grad norm 缓升；是否只有某个 rank 的 max loss 远高于均值；spike 前 grad norm 是否有低于正常的平台；单步跳是否立刻回落且 num_zeros 异常。归因不是为了写报告，而是决定下一步。五种成因各自的处置：logit 增长 → 开 QK-LayerNorm 或 qk_clip，回退到上升开始之前；学习率 → 降 LR、加长 warmup、查调度拐点，回退到异常开始之前重训；坏数据 → 反查该 rank 那一步的样本，回退 + 跳过，特征加进过滤规则；优化器状态 → 回退约 100 步 + 跳过 200–500 batch（Megatron `--iterations-to-skip`），让状态与数据错相；bf16 精度 → 通常不处理，核对精度纪律检查表。瞬时 spike 多数 50–100 步内自行回落。
</aside>

<!-- v -->

### 全局梯度范数：过滤 TP 副本，平方和归约，再开方

![TP = 2 时全局梯度范数的合成与裁剪系数，以及漏掉 TP 副本过滤时的情形](/img/in-post/training-stability-and-data-pipeline-grad-norm-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /training-stability-and-data-pipeline.html 三.1，原文里这张图可以逐步播放。TP = 2：W 切成两片，梯度范数 3 和 12；LayerNorm 权重 γ 范数 4，两个 rank 各一份。get_main_grads_for_grad_norm() 让 γ 只在 TP rank 0 计入：本地平方和 25 和 144，在模型并行组上 all-reduce SUM 得 169，开方 13，系数 1.0 / (13 + 1e-6) = 0.0769，最大取 1，全部参数（含 γ 副本）乘同一系数。漏掉过滤：rank 1 是 160，归约 185，范数 13.60，系数 0.0735，小 4.4%，没有报错。
</aside>

<!-- v -->

### 按权重混合：每个样本选落后最多的数据集

![按权重混合的贪心选法：权重 0.5 / 0.3 / 0.2 排 10 个样本](/img/in-post/training-stability-and-data-pipeline-blend-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /training-stability-and-data-pipeline.html 六.4，原文里这张图可以逐步播放。helpers.cpp build_blending_indices()：第 i 个样本对每个数据集算「权重 × max(i, 1) − 已取数」，选最大的，同样大取编号小的。权重 0.5 / 0.3 / 0.2、10 个样本：选择序列 0, 1, 2, 0, 1, 0, 2, 0, 1, 0，计数 5 / 3 / 2。确定性贪心，不是随机采样，索引能缓存、能重放；torchtitan 的 InterleavedDataset 是按权重随机选。
</aside>

<!-- v -->


### 要点

- PaLM：回退约 100 步 + 跳过 200–500 batch，代价约 150–250 步 / 次（均值约 200）
- 100 万步的任务一次 0.02%；20 次不到 0.5%——贵的是信号与基础设施，不是处置

<!-- v -->


### 常见误区

- 「loss spike 就是脏数据」——五种里两种是模型内部数值问题

---

## 11 · 可观测与运维：「step 是否前进」是 hang 唯一可靠的信号

**利用率 100% 照样可能在 hang——NCCL kernel 自旋**

| 凌晨三点 step 12 s → 40 s，四个嫌疑 | 决定性指标 |
|---|---|
| straggler | 每 rank **计算时间**的 minmax（谁最慢、是否每步换） |
| 数据 | `data_loading(%)` |
| 通信 | 通信等待 + IB 端口计数器 |
| 降频 | `SM_CLOCK_HERTZ` |

<aside class="notes" markdown="1">
原文 /long-running-training-observability-and-operations.html。
结论原文：三层指标（任务 / 进程 / 硬件）、**按 rank 看、以 step 为时钟**；GPU 利用率 100% 时照样可能在 hang（NCCL kernel 自旋）；Flight Recorder 指出哪个 rank 缺席哪次集合通信。
straggler 不能比 step 时间：同步训练里各 rank 的 step 时间被集合通信拉齐。要比 Megatron 的 `forward-compute` / `backward-compute`（`--timing-log-level 2`）或梯度 hook 量的计算时间，慢的那个计算长、通信等待最短。
</aside>

<!-- v -->

### 从一个症状到一个结论

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 195, "rankSpacing": 28, "nodeSpacing": 28}}}%%
%% 图：从一个症状到一个结论的链路
flowchart LR
    COL["<b>三层采集</b>"]
    SINK["<b>两种落地</b>"]
    AL["<b>告警</b>"]
    Q{"停了还是变慢？"}
    HANG["<b>hang</b>"]
    SLOW["<b>变慢</b>"]
    LOC["<b>结论粒度</b>"]
    OPS["<b>流程与成本</b>"]
    COL --> SINK --> AL --> Q
    Q -->|"不前进"| HANG
    Q -->|"变慢"| SLOW
    HANG --> LOC
    SLOW --> LOC
    LOC --> OPS
    OPS -.->|"清单与复盘决定下次采什么"| COL
```

<aside class="notes" markdown="1">
图上各格对应的章节：三层采集与两种落地是第二章，告警是第五章，hang 是第三章，变慢是第四章，流程与成本是第六、七章。三层里「step 是否前进」是唯一能区分「在跑」和「卡住」的量。TensorBoard / W&B 与 Prometheus 有重叠但职责不换：一个存按 step 的曲线供分析，一个存按时间与 rank 的时序供告警。先分 hang / 变慢这一刀，是因为两条路径之后用的工具几乎没有交集。Flight Recorder 默认开（`TORCH_FR_BUFFER_SIZE` 2000、`TORCH_FR_DUMP_ON_TIMEOUT` true），要做的不是开它，而是把 `TORCH_FR_DUMP_TEMP_FILE` 指到事后能收集到的路径、缓冲加到 2 万、显式设 `TORCH_NCCL_ASYNC_ERROR_HANDLING=3`（设成 1 会先清理 communicator，可能再卡住）。
</aside>

<!-- v -->


### 要点

- Flight Recorder 默认开（buffer 2000）；把 dump 路径接好、缓冲加到 2 万；没有 dump 的 rank 先查
- 2.5 美元 / 卡时下 1 个 MFU 点 ≈ 30 天任务的 0.71 天 ≈ **4.4 万美元**
- 告警 + runbook 每月最多值：1024 卡约 1.9 万美元，16K 卡约 480 万美元

---

## 四种状态在十一篇里

| 状态 | 01 多少 | 02–07 放哪 | 08 落盘 | 09 重建 | 10 数值 | 11 指标 |
|---|---|---|---|---|---|---|
| 参数 | 2N bf16 + 4N fp32 | TP / ZeRO-3 切 | 4 B（fp32 主），Megatron 另存 2 B bf16 | 重分片加载 | param norm | 每 rank 显存 |
| 梯度 | 2N（Megatron fp32 则 4N） | DP 归约 | 不落 | — | grad norm、裁剪 | 通信等待 |
| 优化器状态 | 8N | ZeRO-1 切 | 8 B | 重分片 | grad norm 低平台后放大 | — |
| 激活 | sbh(34 + 5as/h) | PP / CP / 重计算 | 不落 | — | max logit | 峰值显存 |

---

## 常见误区（一）

- 「bf16 训练每参数 2 字节」——16 字节，70B 1.13 TB
- 「开重计算后 MFU 上去了」——只计入 HFU
- 「TP 通信量最大所以最贵」——贵在不可重叠
- 「ZeRO-2 比 ZeRO-1 多通信」——一个 micro-batch 时都是 2N
- 「FSDP2 比 FSDP1 通信少」——差别是表示
- 「千卡上用 FSDP 代替 PP 更快」——每卡 4096 token 摊不薄参数通信
{: .fragments}

---

## 常见误区（二）

- 「PP 加深激活就少」——1F1B 持有 p 份，交错调度更多
- 「checkpoint 大小随并行配置变」——唯一字节不变
- 「大任务必须异步 checkpoint」——看 δ：同步 11 s 写完只浪费 4.4%，57 s 才到 10%
- 「有效时间低先缩间隔」——先 $$\delta$$，再按 hang 占比选 $$T_r$$ 或 $$T_d$$
- 「straggler = 坏卡」——多数每步换 rank
- 「GPU 利用率 100% 说明训练正常」——hang 时也 100%
{: .fragments}

---

## 十一个出口

| 篇 | 一个公式 / 一个数 |
|---|---|
| 01 | 16 B / 参数；$$sbh(34 + 5as/h)$$；$$6N + 6Lsh$$；HFU = 4/3 MFU |
| 02 | DP 2N / ZeRO-3 每个 micro-batch 3N；TP ≤ 8；气泡 (p−1)/(vm)；TP → CP → PP → DP |
| 03 | 常驻 2 + 4 + 12/N_d；RS + AG = 2N，每 step 一遍；开 overlap 时下一 step 的前向发 all-gather |
| 04 | 常驻 (16 或 18)/N_d；每个 micro-batch 3N；`free_param()` 换成 `torch.empty(0)` |
| 05 | 常驻 16/N_d；默认每个 micro-batch 3N；fp32 分片就是主参数 |
| 06 | 6 / 6 / 8 字节 / 参数，1 / m / m 遍；容器决定 checkpoint 格式：buffer / ds_tensor / DTensor |
| 07 | TP8 / PP4 / DP32，b = 1、m = 16；42% ≈ 95 万 token/s；缺的 10 点 = 7 + 2 + 0.5 + 0.5 |
| 08 | $$\tau_{opt} = \sqrt{2\delta M}$$；405B 5.7 TB、每卡 350 MB；单文件 45% → 异步 1.9% |
| 09 | $$G = \frac{1 - (T_d + T_r + T_l + \tau/2)/M}{1 + \delta/\tau}$$；419 次 / 54 天；71–76% → 87–92% → 92.6–93.6% |
| 10 | 3 形态 × 5 成因；max logit > 100；回退 100 + 跳 200–500 ≈ 200 步 / 次 |
| 11 | step 是否前进；FR buffer 2 万；1 MFU 点 ≈ 4.4 万美元 |

---

## 下一步

- **往下**：《通信与互联：从 NCCL 到 RDMA》——2N / 3N 的每一次通信走哪条链路；《分布式 PyTorch（上）》——DDP / FSDP 的源码
- **往旁**：《集群与资源》——千卡怎么调度、故障怎么隔离；《RL 后训练基础设施》——训练引擎里再塞一个推理引擎
- **算法侧**：《训练配方与稳定性：学习率、batch、调度与 loss spike》——同一件事的算法视角
- 原文总纲：`/large-scale-training-from-parallelism-to-fault-tolerance.html`；通关自测在系列总结
