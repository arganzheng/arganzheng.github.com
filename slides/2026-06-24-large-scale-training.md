---
layout: slides
title: "大规模训练工程：从并行策略到容错恢复"
subtitle: "系列精华 · 十四篇正文每篇一页，围绕四种状态：算账、切分、落盘、重建、稳数值、看指标"
permalink: /slides/large-scale-training.html
series: large-scale-training
date: 2026-06-24 23:30:00 +0800
author: arganzheng
description: "《大规模训练工程》系列的分享用幻灯片：训练状态的显存账与 MFU、每种并行切哪种状态、Megatron / DeepSpeed / torchtitan 的差别、千卡配置怎么算出来、缺的 MFU 怎么找回来、分布式 checkpoint 与保存间隔、停了怎样最快恢复、慢卡和错卡怎样找、loss 跳了怎样处置、数据怎样接上、值班时怎样排查。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> **训练引擎围绕状态组织，先算再试。**

一个训练任务的全部状态只有**四样**：参数、梯度、优化器状态、激活。

| 事 | 对状态做什么 | 篇 |
|---|---|---|
| 算账、切分 | 各多少字节，放在哪张卡上 | 01–06 |
| 配置、调优 | 定并行度，把缺的 MFU 找回来 | 07–08 |
| 存下来 | 参数和优化器状态写到存储，换卡数也能读回 | 09 |
| 停了、慢了、错了 | 重建状态，找出慢的卡和算错的卡 | 10–11 |
| loss 跳了、数据断了 | 稳住数值，从同一个样本接上 | 12–13 |
| 值班 | 采信号、告警、排查 | 14 |

<aside class="notes" markdown="1">
总纲：/large-scale-training-from-parallelism-to-fault-tolerance.html。全系列代入 Llama 3 的 8B / 70B / 405B 与 1024 或 16K 张 H100，再到三个框架的源码里找同一个系数。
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
    MTBF["<b>故障间隔 M</b>"]
    CKPT["<b>保存停顿 δ</b>"]
    TAU["<b>保存间隔 τ</b>"]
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
规格是唯一的外部输入，其余每个量都是它的函数。两条线各自往下算：字节与 FLOP → 切分 → 分片边界 → MFU，是性能线；卡数推出故障间隔 M，分片布局推出保存停顿 δ，两者在 τ 处汇合成有效训练时间，是可靠性线。
各量对应的篇：字节与 FLOP 是 01，切分与通信是 02，分片边界是 03–06，MFU 是 07 和 08，δ 与 τ 是 09，故障间隔与有效时间是 10，11–14 继续从有效时间里扣或者补。
MFU 与有效训练时间是两个独立的乘数，只提一个的收益会被另一个吃掉。
</aside>

---

## 十四篇怎么连起来

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200, "rankSpacing": 30, "nodeSpacing": 26}}}%%
%% 图：十四篇的依赖关系：箭头尾端的结论是箭头头端的前提
flowchart LR
    L1["01 状态解剖"] --> L2["02 并行策略"]
    L2 --> F["03–05 三个框架<br/>06 对比"]
    F --> L7["07 定配置"]
    L7 --> L8["08 找 MFU"]
    F --> L9["09 checkpoint"]
    L9 --> L10["10 停了"]
    L10 --> L11["11 慢了、错了"]
    L11 --> L12["12 loss 跳了"]
    L9 --> L13["13 数据"]
    L13 --> L12
    L8 --> L14["14 值班"]
    L11 --> L14
    L12 --> L14
```

<aside class="notes" markdown="1">
箭头表示前提关系。01 的字节账是 02 的输入，放不下才要切；02 的切法是框架四篇的共同问题；06 的判据决定 07 选 ZeRO-1 而不是 FSDP；07 的预期 MFU 是 08 的起点。
分片布局决定 09 写哪些字节，09 的保存停顿决定 10 的间隔。10 处理训练停下来的故障，11 处理不报错的慢和错；排除了硬件，loss 仍然异常，进入 12。13 提供跳过和恢复要用的样本号。14 把信号和处置收进一份值班流程。
</aside>

---

## 01 · 状态解剖：先算每张卡上有多少字节

**每参数 16 字节，70B 常驻 1.13 TB，是一张卡的 14 倍**

![四种状态在一个 step 内的显存占用随时间变化：参数与优化器状态常驻；激活的峰在前向末，梯度的峰在反向末](/img/in-post/training-state-step-timeline.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /training-state-anatomy-memory-and-mfu.html。
16 = bf16 参数 2 + bf16 梯度 2 + fp32 主参数 4 + Adam 两个矩 8。Megatron 默认用 fp32 累加梯度，是 18；优化器状态切到 N_d 张卡，每卡 $$6 + 12/N_d$$。
主参数不能省：bf16 存不下每步的小更新。
激活跟 token 数走，不跟参数量走。
</aside>

<!-- v -->

### 一个 token 在一层里留下的激活

![一个 token 在一层里留下的激活：标准块 34h，Llama 3 70B 的块 40.5h；橙色部分每张 TP 卡都要存，蓝色部分能被 TP 切开](/img/in-post/training-state-anatomy-memory-and-mfu-two-blocks.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
标准块每层 $$34sbh$$，70B、s = 8192、b = 1 是 2.28 GB；Llama 的块（SwiGLU + GQA）系数 40.5，2.72 GB。不用 FlashAttention 还要加 $$5as/h$$，约 10 倍。TP 切得开的是 24 份，切不开的 10 份要靠 SP。
</aside>

<!-- v -->

### 一个 step 最快多久，MFU 怎么算

| 70B、s = 8192、1024 张 H100 | 值 |
|---|---|
| 每个 token 的计算 | $$6N + 6Lsh$$ = 449 GFLOP |
| 4M token 的理论下限 | 1.86 s |
| 实测 4.5 s 时的 MFU | 41.3% |
| 同一个 4.5 s，全量重计算时的 HFU | 55.1% |

千卡 dense 做到 40% 以上是好成绩；开重计算上去的是 HFU，MFU 不变。

<aside class="notes" markdown="1">
MFU 不含重计算，能换算成训练天数；HFU 含重计算，只说明 GPU 忙不忙。报告数字时要说清是哪一个。80 GB 的卡扣掉 CUDA context、NCCL 和碎片，能给张量的约 61–72 GiB。
</aside>

---

## 02 · 并行策略：每一个「切」对应一种通信

**难重叠又量大的放最近，能重叠的放远**

![四种训练状态在六种并行下的切分与主通信](/img/in-post/parallelism-states-grid.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /parallelism-strategies-which-state-to-shard.html。
TP 的通信夹在每一层的计算中间，很难藏起来，所以留在 NVLink 域内，8 卡机器上 $$N_t \le 8$$。PP 传得最少、又能重叠，放最远。DP 的量不小，但能藏在反向里。组合顺序 TP → CP → PP → DP。
405B（TP 8 / PP 16 / DP 128）每个 step：TP 237 GB 走 NVLink，DP 12.6 GB、PP 1.07 GB 走 IB；每卡常驻 13 GB，在途激活可达 73 GB。
</aside>

<!-- v -->

### 四级 ZeRO：切掉哪一种状态

![四级 ZeRO 在 4 张卡上的状态放置：DP 每卡持有整份；ZeRO-1 切优化器状态；ZeRO-2 再切梯度；ZeRO-3 再切参数](/img/in-post/parallelism-zero-stages.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
ZeRO-1 和 ZeRO-2 的通信都是每个 step 2N 个元素，因为 all-reduce 本来就是 reduce-scatter 加 all-gather。ZeRO-3 多了反向之前的一次 all-gather，一个 micro-batch 是 3N。
</aside>

<!-- v -->

### 梯度累积时，FSDP 传几次

![4 个 micro-batch 时 FSDP 三种设置的时间轴：默认取参数 8 次、归约 4 次；延迟归约取 5 次、归约 1 次；再加前向后不释放，取 1 次、归约 1 次](/img/in-post/parallelism-strategies-which-state-to-shard-fsdp-accumulation.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
m 个 micro-batch：默认 3N·m；延迟归约 (m + 2)N；再加前向后不释放 2N，代价是完整参数一直留在卡上。累积多步摊不薄默认设置下的通信。
</aside>

<!-- v -->

### 1F1B：气泡不变，在途激活封顶

![p = 4、m = 8 的 1F1B 时间表共 22 个时隙，每个 stage 下面一行是在途激活数，峰值 4、3、2、1](/img/in-post/parallelism-strategies-which-state-to-shard-1f1b-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第五章，这张图可以逐步播放。总长 22 = 2(m + p − 1) 格，每个 stage 16 格干活、6 格气泡，和 GPipe 一样；在途峰值是 p − i，GPipe 是 m。
</aside>

<!-- v -->

### 交错：每张卡拿两段，气泡减半

![p = 2、v = 2、m = 4 的交错 1F1B 时间表共 18 个时隙，每张卡下面两行是两个 chunk 的在途激活数](/img/in-post/parallelism-strategies-which-state-to-shard-interleaved-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第五章，这张图可以逐步播放。每张卡 16 格干活、2 格气泡，不交错时 4 格：(p − 1)/m 变成 (p − 1)/(vm)。代价是卡 0 的在途激活更多，stage 边界从 1 个变 3 个。
</aside>

<!-- v -->

### zero-bubble：把权重的梯度推后去填空格

![1F1B 与 zero-bubble 的时间表：反向的两半绑在一起时共 18 格、每张卡空 6 格；拆开后共 14 格、每张卡空 2 格](/img/in-post/parallelism-strategies-which-state-to-shard-zero-bubble.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
反向有两半：B 算输入的梯度，上一个 stage 在等它；W 算权重的梯度，没有人等。把 W 推后，填进原来的空格。
</aside>

---

## 03 · Megatron-LM：完整的参数一直留在卡上

**bf16 参数和 fp32 梯度常驻，只把优化器状态切开**

![小模型 A、B、c 在 param_data 与 grad_data 里的排布，以及卡 0 的优化器切出的张量](/img/in-post/megatron-lm-architecture-and-source-guide-buffer-slices.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /megatron-lm-architecture-and-source-guide.html。
小模型 A[4,3]、B[2,3]、c[5]，23 个元素加 1 个补位共 24 格，两张卡。优化器按 buffer 的区间切，一个参数可能被切成两段。
每参数常驻 $$2 + 4 + 12/N_d$$ 字节，8 路是 7.5；每个 step 通信一遍，4 + 2 = 6 字节 / 参数，两处都能与计算重叠。
</aside>

<!-- v -->

### 跟着 A 的一个数走一个 step

![参数 A 在 Megatron 的两张卡上走完一个 step：参数、梯度、主参数、m、v 的数值与两次通信](/img/in-post/megatron-lm-architecture-and-source-guide-one-param.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
两张卡各算自己的梯度，加进 fp32 的 main_grad；归约后每张卡只留自己那段；更新主参数，写回 bf16；下一个 step 的前向里 all-gather 补齐。
</aside>

<!-- v -->

### bucket 接力：一边算，一边发

![最后一个 micro-batch 反向里逐 bucket 发 reduce-scatter，下一个 step 前向里逐 bucket 接力 all-gather](/img/in-post/megatron-lm-architecture-and-source-guide-bucket-relay-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第六章，这张图可以逐步播放。A、B、c 共 24 格，切成 3 个 bucket。反向里每个 bucket 收齐就异步 reduce-scatter，与后面层的反向重叠；rank 0 拿 [0,3)、[6,9)、[12,18) 共 12 个元素，step 只更新这 12 个，不发 all-gather。下一个 step 的前向逐 bucket 取回：用到的那个等完，再发下一个。
</aside>

<!-- v -->

### 开 SP 时，两段通信各藏在一个矩阵乘后面

![开 sequence parallel 时列切线性层的反向：all-gather 与 dgrad 重叠、reduce-scatter 与 wgrad 重叠](/img/in-post/megatron-lm-architecture-and-source-guide-sp-backward-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第四章，这张图可以逐步播放。TP = 2，每个 rank 持 2 行：异步 all-gather 输入，同时算 dgrad；等完后异步 reduce-scatter dgrad，同时算 wgrad 并累加进 main_grad。
</aside>

---

## 04 · DeepSpeed：参数平时只有碎片

**ZeRO-3 用到才拼回完整参数，算完就释放**

![上排是 W_k 的 8 个常驻分片；下排是前向前 all-gather 之后，每张卡临时持有的完整 bf16 W_k](/img/in-post/deepspeed-f1-8-gpus-zero3.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /deepspeed-architecture-and-source-guide.html。
`param.data` 平时是 0 元素的空张量，真正的数据是 `ds_tensor` 里的 1/N_d。module 边界上的 hook 负责拼回和释放，窗口之外读到的就是空张量。
每参数常驻 $$16/N_d$$ 字节，8 路是 2；通信每个 micro-batch 一遍，2 + 2 + 2 = 6 字节 / 参数。
</aside>

<!-- v -->

### 预取：按记下的顺序提前取下一层

![小模型分成两层时 Stage 3 协调器的逐步状态：取回、计算、释放、活着的字节与归约桶](/img/in-post/deepspeed-architecture-and-source-guide-stage3-prefetch-steps.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文第六章，这张图可以逐步播放。A 是 24 B，B 与 c 合起来 22 B。前向里活着的字节 24 → 46 → 46 → 22 → 22 → 0。反向里 B、c 的梯度先进桶，共 11 个元素。第一个 micro-batch 只记顺序、不预取，第二个起才预取。每次只预取一层是示意，默认会一直取。
</aside>

<!-- v -->

### 活着的参数有多少：停止线不是上限

![小模型一次前反向里活着的完整参数：不预取峰值 12，只预取一个峰值 18，默认阈值峰值 23](/img/in-post/deepspeed-architecture-and-source-guide-live-params.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
默认设置在活着的参数达到 1e9 个元素之后停止预取，每次最多取 5e7 个。这是停止预取的线，不是显存的上限。1.5B 模型、8 路数据并行，用 8 个 CPU 进程实测，最高 2.44 GB：反向开头预取到一个 0.53 GB 的词表矩阵，整个取来，就越过了线。
</aside>

---

## 05 · torchtitan：fp32 分片就是主参数

**常驻的只有 fp32 分片，bf16 用到时才临时拼出来**

![fully_shard 参数生命周期三条泳道：fp32 分片常驻，计算用临时的完整 bf16](/img/in-post/torchtitan-f5-param-lifecycle.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /torchtitan-architecture-and-source-guide.html。
每参数常驻 $$16/N_d$$ 字节，8 路是 2。通信每个 micro-batch 一遍，2 + 2 + 4 = 8 字节 / 参数，梯度按 fp32 归约。
更新直接在分片上做，不需要写回。装配顺序：meta 设备上构造，切分，再分配存储，再建优化器，所以大模型不用先放进一张卡。
</aside>

<!-- v -->

### 四条 stream：取下一层与算这一层同时进行

![FSDP2 前向与反向：copy-in、all-gather、计算、reduce-scatter 四条流上的事件与依赖](/img/in-post/torchtitan-architecture-and-source-guide-fsdp2-streams-steps.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文第五章，这张图可以逐步播放。4 个 rank、两个块、每块一个 16×16 权重。CPU 跑在 GPU 前面，下一层的 all-gather 和这一层的前向同时跑；反向里主动提前取前一层。event 保证先后：all-gather 完才能算，算完才能归约。
</aside>

<!-- v -->

### 流水线先排成一张动作表

![rank 0 的动作表：先只有 8 个计算动作，再加上取回和释放，最后加上梯度归约](/img/in-post/torchtitan-architecture-and-source-guide-action-table.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
调度和执行分开：先排好每个时刻做什么，再由运行时照着执行。换一种调度只是换一张表。
</aside>

---

## 06 · 三个框架对比：参数留不留在卡上

**留着，每个 step 传一遍；不留，每个 micro-batch 都传**

![累积 4 个 micro-batch 时每个参数的通信：Megatron 6 字节，DeepSpeed 24 字节，torchtitan 32 字节](/img/in-post/megatron-deepspeed-torchtitan-architecture-and-source-guide-comm-by-m.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /megatron-deepspeed-torchtitan-architecture-and-source-guide.html。
都用 8 路数据并行、默认精度、4 个 micro-batch。一遍是 6、6、8 字节 / 参数，差距在次数。
图上是按公式的上界。1.5B 模型用 8 个 CPU 进程实测，DeepSpeed 18.7 字节，torchtitan 29.2 字节，都比上界低，因为有些参数不用取第二次；Megatron 需要 GPU，没有实测。
</aside>

<!-- v -->

### 同一个模型，每张卡常驻多少

![同一个模型、都用 8 路数据并行时每卡常驻的显存：Megatron 11.2 GB，DeepSpeed 与 torchtitan 各 3.0 GB](/img/in-post/megatron-deepspeed-torchtitan-architecture-and-source-guide-resident-same-basis.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
7.5、2、2 字节 / 参数，差近四倍。Megatron 多出来的是完整的 bf16 参数和 fp32 梯度。另两家还要给临时的完整参数留地方。
</aside>

<!-- v -->

### 三家的数值并排看

![三个框架里 A 的前三个数走完同一个 step：常驻的参数、两个 micro-batch 的通信与梯度、更新后的主参数](/img/in-post/megatron-deepspeed-torchtitan-architecture-and-source-guide-one-param.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
同一个小模型、同样的梯度，跟着 A 的前三个数走一个 step。单个框架的完整版在 03、04、05 三篇的「一个参数的一生」。三家算出的更新一样，差在每一步哪些数在卡上、哪些数在路上。
</aside>

<!-- v -->

### 怎么选

| 条件 | 选 |
|---|---|
| 模型不能改写 | DeepSpeed |
| 放得下完整的参数和梯度，要跑得最快 | Megatron-LM |
| 要切参数，或者常改并行策略 | torchtitan |

累积多、跨节点带宽紧时，默认的 ZeRO-3 和 FSDP2 摊不薄通信

<aside class="notes" markdown="1">
判据是每个 micro-batch 的通信时间和计算时间之比。累积次数增加，两边一起增加，比值不变。
</aside>

---

## 07 · 千卡配置：70B 放进 1024 张 H100

**按 TP → PP → DP → CP 逐个定，每步都用账本验算**

![70B 放进 1024 张 H100 的四步：TP = 8，PP = 4 交错成 4 块，DP = 32 用 ZeRO-1，CP = 1，得到候选 A](/img/in-post/thousand-gpu-configuration-deriving-parallelism-four-steps.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /thousand-gpu-configuration-deriving-parallelism.html。
s = 8192，每个 step 4M token。候选 A：TP8 / PP4（v = 4）/ DP32，b = 1、m = 16，气泡 4.7%，每卡 54.6 GB，不重计算，预期 MFU 42%。
为什么不用 FSDP：每卡每个 step 只有 4096 个 token，FSDP128 默认要传 282 GB、5.6 s；调开关降到 53 GB、1.1 s 时，每卡显存又到 89 GB。候选 A 的 DP 通信是 13.2 GB、0.26 s。
</aside>

<!-- v -->

### 换成 NVL72：域大了，TP 不必跟着大

![8 卡 H100 机器与 NVL72 机柜上 TP 组和 EP 组各占多大、走哪条链路](/img/in-post/thousand-gpu-configuration-deriving-parallelism-nvlink-domain.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文第二章第 5 节。TP 的边界是 NVLink 域，不是主机：NVL72 上 TP8 跨两台主机，0.94 GB 走 900 GB/s 是 1.0 ms。t 从 8 开到 32，通信量几乎不变，每卡计算缩到四分之一，通信占比从 12% 涨到 51%，所以公开的 405B 配方在 NVL72 上只用 TP 2 到 4。受益最大的是专家并行，64 卡一组仍在域内。
</aside>

<!-- v -->

### 放得下吗：三个候选的显存条

![三个候选每张卡的显存条：候选 A 54.6 GB，候选 B 66.1 GB，候选 C 89.1 GB 放不下](/img/in-post/thousand-gpu-configuration-deriving-parallelism-memory-bars.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
静态状态 + 在途激活 + 8 GB 开销 ≤ 80 GB。b = 2 时候选 A 是 87.1 GB，要按层重计算才放得下。
</aside>

<!-- v -->

### 在途激活：第一个 stage 要存 95 层

![候选 A 的 stage 0 在第一个反向开始时存着的激活：不交错 80 层，27.4 GB；交错 19 个 chunk 共 95 层，32.5 GB](/img/in-post/thousand-gpu-configuration-deriving-parallelism-inflight-chunks.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
PP 切得再深，每卡的在途激活也不会少：层数少了，同时在途的 micro-batch 多了。减少激活的是 micro-batch、SP、CP 和重计算。
</aside>

<!-- v -->

### 预期 MFU：七项各留多少

![候选 A 一个 step 的时间预算：理论 1.86 s，七项相加到 3.84 s 即 48%，再加余量 0.59 s 到 4.43 s 即 42%](/img/in-post/thousand-gpu-configuration-deriving-parallelism-step-budget.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
理论 1.86 s，七项预算的中值加起来 3.84 s；再给优化器、日志、stage 不均和抖动留 0.59 s，目标 4.43 s，约 95 万 token/s。
</aside>

---

## 08 · 找回 MFU：预期 42%，实测 32%

**拆成七项：先修配置，再查硬件，最后碰结构**

![缺的 10 个 MFU 点的瀑布图：kernel 效率 1.4、未重叠通信 2.9、慢卡 2.2、CPU 发射 1.6、重计算 0.9、气泡 0.6、数据等待 0.4](/img/in-post/thousand-gpu-tuning-finding-lost-mfu-mfu-waterfall.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /thousand-gpu-tuning-finding-lost-mfu.html。
这张拆解表是**构造的例子**，用来演示方法，不是实测。配置错误（未重叠通信、CPU 发射、kernel 效率、重计算）约 7 个点，读一遍启动脚本就能修；慢卡约 2 个点，要隔离；结构约 0.6，数据约 0.4。
</aside>

<!-- v -->

### 七项在时间线上各长什么样

![一个 step 的计算、通信、CPU 三条泳道，标出七处损失的样子](/img/in-post/thousand-gpu-tuning-finding-lost-mfu-seven-gaps.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
前六项一份 trace 就能量，慢卡要比同一个 stage 多个 rank 的计算时长。数据等待和 CPU 发射都是 GPU 全空，差别在 CPU 当时是不是在取数据；未重叠通信和慢卡都是通信很长，差别在是带宽不够还是在等别人。
</aside>

<!-- v -->

### TP 的通信怎样藏进矩阵乘

![候选 A 一层的 wqkv：不分块时通信加计算 0.48 ms，分 8 块边收边算 0.29 ms](/img/in-post/thousand-gpu-tuning-finding-lost-mfu-tp-chunked-overlap.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
前提是开 SP。收一块 37 µs，算一块 27 µs，收比算慢，所以藏不完。经验上能藏掉一半到三分之二。
</aside>

<!-- v -->

### 四种处置各治哪一项

| 处置 | 治哪一项 | 效果 |
|---|---|---|
| 融合 kernel | kernel 效率、CPU 发射 | 无风险，先开 |
| FP8 | 只加快矩阵乘 | step 时间降 15–19% |
| `torch.compile` | 逐元素的小 kernel | torchtitan 只编译小函数 |
| CUDA graph | 只治 CPU 发射 | 拆损失时要关掉 |

每次只改一个变量，前后各跑 100 步基准加一份 trace

<aside class="notes" markdown="1">
先在 8 卡上量比率，再搬到 1024 卡；DP、PP 的通信和气泡等绝对量用账本重算。重叠没发生的五个原因：没开、bucket 太大、多余同步、争抢 SM、CPU 发得晚。
</aside>

---

## 09 · 分布式 checkpoint：停多久，多久存一次

**停多久看存储带宽；磁盘上记全局位置，所以能换卡数**

$$
\tau_{opt} = \sqrt{2\,\delta\,M},\qquad \text{最小浪费} = \sqrt{2\delta / M}
$$

| 405B、16K 卡（M = 3.05 h） | 停顿 δ | 间隔 | 最小浪费 |
|---|---|---|---|
| 一个 rank 写，5 GB/s | 1140 s | 83 min | 46% |
| 分片写，100 GB/s | 57 s | 18.7 min | 10.2% |
| 分片写，500 GB/s | 11 s | 8.2 min | 4.5% |
| 异步，乐观的假设 | 2 s | 3.5 min | 1.9% |

<aside class="notes" markdown="1">
原文 /distributed-checkpoint-format-async-save-and-resharding.html。
M 按单卡 MTBF 5 万小时算：16K 卡 3.05 h，1024 卡 48.8 h。全系列的 δ、M 和间隔都取自原文第三章的表。1024 卡上 δ = 57 s 只浪费 2.5%。
写盘只要十秒左右时，同步就够用。四种情况非异步不可：存储低于约 100 GB/s、存储被共用、计划通信要几秒、要存得比最优间隔更密。
405B 落盘 5.7 TB，每卡约 350 MB，与并行度无关。
</aside>

<!-- v -->

### 间隔太短、太长都浪费

![保存间隔与浪费比例：停顿 57 s 与 11 s 两种情况，M = 3.05 h](/img/in-post/distributed-checkpoint-format-async-save-and-resharding-young-curves.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
左边是保存的代价，右边是重算的代价，最低点就是最优间隔。最低点附近很平，差一倍影响也不大。
</aside>

<!-- v -->

### 4 个 rank 存，3 个 rank 读

![24 个数从 4 个 rank 存盘，再由 3 个 rank 读回](/img/in-post/distributed-checkpoint-format-async-save-and-resharding-reshard-cells.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
文件里没有 rank 号，只有每一块在完整张量里的位置。新的 rank 各自求交集，读自己需要的那几段，互相不通信。global batch 和数据位置要另外处理。
</aside>

<!-- v -->

### 重复的块只写一份

![coordinator 去重：rank 0 的三块之后，train_state 派给计划字节为 0 且编号最小的 rank 1](/img/in-post/distributed-checkpoint-format-async-save-and-resharding-dedup-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第五章，这张图可以逐步播放。4 个 rank 各有三块（各 24 B）和一份相同的 train_state（8 B）。重复的那份派给目前计划字节最少的 rank，其余删掉，最后是 72 / 80 / 72 / 72。
</aside>

<!-- v -->

### 异步保存：训练只等拷贝

![异步保存时一份张量依次在哪几块内存里](/img/in-post/distributed-checkpoint-format-async-save-and-resharding-staging-memory.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
代价有四处：主机内存里多一份；改参数之前必须拷完；上一次没写完，下一次就要等；后台写盘和训练抢 CPU 与内存带宽。
</aside>

---

## 10 · 训练停了：怎样最快恢复

**先缩短保存停顿；再看 hang 的比例，定重启还是检测**

$$
G = \frac{1 - (T_d + T_r + T_l + \tau/2)/M}{1 + \delta/\tau}
$$

| 16K 卡 | 有效训练时间 |
|---|---|
| 慢存储，同步保存，停 300 s | 71%–76% |
| 停顿降到十秒量级 | 87%–92% |
| 再把检测压到 2 分钟，用热备节点 | 92.6%–93.6% |
| 停顿再降到 2 s | 约 95% |

<aside class="notes" markdown="1">
原文 /fault-tolerance-fast-recovery.html。
范围的两端对应 hang 占故障的 100% 和 0。只有 hang 要等满超时，崩溃几秒就知道。各段时长是假设值。
hang 不到故障的约一半，先缩短重启；超过一半，先缩短检测。
1024 卡上同样几种方案是 93.8%–98.8%，容错主要是万卡的事。
Llama 3：16K 卡 54 天，419 次意外中断，约 78% 归因硬件。
</aside>

<!-- v -->

### 五项各占多少

![16K 卡上损失时间的五项构成，随 hang 占比变化](/img/in-post/fault-tolerance-fast-recovery-five-terms.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
上面一组是停顿 10 s、其余不动；下面一组再压检测和重启。看哪一段最长，就先缩短哪一段。
</aside>

<!-- v -->

### 卡住之后，谁先动手

![一个 rank 卡住之后，NVRx 监视进程在 120 秒动手，NCCL watchdog 在 615 秒动手](/img/in-post/fault-tolerance-fast-recovery-hang-timeline.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
NCCL watchdog 默认 600 秒超时，再等 15 秒写记录，然后终止进程。按区段设超时，可以压到 2 分钟左右。
</aside>

<!-- v -->

### 重启之后要重算哪些 step

![重启之后哪些 step 要重算：同步保存时重算 5 步，异步保存时最近一份没写完，重算 12 步](/img/in-post/fault-tolerance-fast-recovery-rollback-cells.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
异步保存时，要退到最近一份**写完**的 checkpoint。平均重算半个间隔。
</aside>

<!-- v -->

### 副本组：只停坏的那一组

![副本组弹性的三个时刻：三个副本都在；副本 1 掉线，其余两个继续；副本 1 回来，从邻居拷参数](/img/in-post/fault-tolerance-fast-recovery-replica-groups.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
前提是有副本维。出错的那一步作废，其余副本重新定名单接着训；回来的副本从邻居拷参数，不读 checkpoint。
</aside>

<!-- v -->

### 副本掉线到回来的全过程

![torchft 一个副本掉线到回归：等心跳超时成立新名单、重建进程组、掉线那一步作废、回归时从副本 0 拷参数](/img/in-post/fault-tolerance-fast-recovery-quorum-heal-steps.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文第七章，这张图可以逐步播放。3 个副本，标量参数 w。step 3 副本 1 掉线，这一步作废；心跳 5 秒超时后名单变成 [0, 2]，重做 step 3，w = −0.6878；step 4 后 w = −0.8190。副本 1 回来，从副本 0 拷到 w = −0.8190，step 5 三个副本都是 −0.9371。
</aside>

---

## 11 · 训练没停：慢的卡和算错的卡

**慢看计算时间，不看 step 时间；错靠重跑**

![4 个 rank 一个 step 的计算与等待时间：合计都在 98 到 100 ms，计算时间只有 rank 2 是 78.7 ms](/img/in-post/fault-tolerance-stragglers-and-silent-corruption-compute-vs-wait.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /fault-tolerance-stragglers-and-silent-corruption.html。
4 个 CPU 进程的实测。step 时间被集合通信拉齐，看不出是谁；计算时间的终点取在最后一个梯度算完的时刻。
先看是不是每步换 rank：换，查数据长短；固定一批，查切分；固定一张卡，才查降频、ECC、PCIe、网络。多数慢不是坏卡造成的。
</aside>

<!-- v -->

### 一个错的数怎样进到所有副本

![一个算错的梯度值经过归约进入所有副本：归约前 rank 2 的范数是 4001，归约后四个 rank 都是 1002](/img/in-post/fault-tolerance-stragglers-and-silent-corruption-bad-gradient-spreads.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
所以校验点放在归约之前。归约之后四个 rank 一样，看不出是谁算错的。Llama 3 的 419 次意外中断里，有 6 次是静默数据错误。
</aside>

<!-- v -->

### 重跑两轮，分清三种原因

![同一个 step 的 loss 重跑两轮，分出瞬时错误、持久坏卡、不是硬件三种原因](/img/in-post/fault-tolerance-stragglers-and-silent-corruption-rerun-three-verdicts.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
同样的数据和随机数。同一张卡再算，结果变了，是偶尔算错；没变，换一张卡：变了，是原来那张卡一直算错；还是没变，不是硬件。Megatron 的 RerunStateMachine 自动做这件事。
</aside>

---

## 12 · 训练稳定性：loss 跳了怎么办

**五种成因的差别在 loss 之外的曲线上**

![五种成因在四条曲线上的形状（示意）：学习率、bf16 精度、logit 增长、坏数据、优化器状态](/img/in-post/training-stability-loss-spikes-five-fingerprints.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /training-stability-loss-spikes.html。
形状是经验规律，不是判据；曲线给嫌疑，重跑给结论。
学习率看 param norm 的增速；logit 增长看最大 logit；坏数据看最大 loss 在哪个 rank；优化器状态看 grad norm 的低平台；bf16 看梯度里零的个数。
</aside>

<!-- v -->

### 第 137,000 步：平均值差点漏掉它

![第 136,996 到 137,001 步的五个信号：第 136,999 步只有一个 rank 的 loss 是 11.2，平均只到 2.17，下一步才跳到 4.80](/img/in-post/training-stability-loss-spikes-window-137000.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
构造的例子。平均 loss 会晚一步，也会把单个 rank 的异常摊薄，所以要记各 rank 的最大值。
</aside>

<!-- v -->

### 四种处置

| 处置 | 改的是什么 | 什么时候用 |
|---|---|---|
| 裁剪 | 这一步更新的大小 | 一直开着 |
| 跳过一步 | 不更新，优化器状态不动 | 单个坏 batch |
| 回退加跳过 | 退到之前的 checkpoint，绕开那段数据 | 已经造成影响 |
| 改配置 | 学习率、精度、QK-LayerNorm | 跳过没有用的那几种 |

PaLM：回退约 100 步，跳过 200–500 个 batch

<aside class="notes" markdown="1">
QK-LayerNorm 要在开训前决定。Megatron 用 `--iterations-to-skip` 跳过时，学习率调度器不走，会滞后几步。
</aside>

<!-- v -->

### 裁剪之后仍有余波，跳过没有

![同一段坏 batch 下三种做法的 loss：不裁剪约第 285 步才恢复，裁剪约第 221 步恢复，跳过更新在第 156 步就恢复](/img/in-post/training-stability-loss-spikes-clip-vs-skip.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
CPU 上的小实验，三种做法最后都自己恢复了，不能说明大模型不处理也回得来。裁剪限制大小，不管方向，坏的梯度仍然进了优化器状态。
</aside>

<!-- v -->

### 回退一次作废多少步

![第 136,999 步遇到坏 batch，第 137,050 步动手，回退到第 136,900 步，中间 150 步作废](/img/in-post/training-stability-loss-spikes-rollback-cost.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
每 100 步存一次时，一次作废约 150–250 步。100 万步的任务里 20 次合计约 0.4%。真正的前提是 checkpoint 够密、数据能精确重放。
</aside>

<!-- v -->

### 全局 grad norm：每个分片恰好算一次

![TP = 2 时全局梯度范数的合成与裁剪系数，以及漏掉 TP 副本过滤时的情形](/img/in-post/training-stability-loss-spikes-grad-norm-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第二章，这张图可以逐步播放。W 切成两片，范数 3 和 12；γ 范数 4，两个 rank 各有一份，只算一次：9 + 16 + 144 = 169，开方 13，系数 0.0769。漏掉过滤多算一份，是 185，范数 13.60，系数小 4.4%，训练悄悄变慢，不报错。
</aside>

---

## 13 · 数据管线：一个样本号怎样变成 token

**每一步都由种子和配置决定，存一个整数就能接上**

![样本 61 的全程：选来源、三次查表、按字节读出 9 个 token、错开一位成为输入与标签、切给对应的 rank](/img/in-post/training-data-pipeline-sample-to-token-overview.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /training-data-pipeline-sample-to-token.html。
样本 61 的数值是用 Megatron 的索引代码实跑出来的。样本号 → 来源 → shuffle_index → sample_index → document_index → 文档片段 → 字节偏移 → token → 按 rank 切。
</aside>

<!-- v -->

### 按权重混合：谁欠得最多选谁

![按权重混合的贪心选法：权重 0.5 / 0.3 / 0.2 排 10 个样本](/img/in-post/training-data-pipeline-sample-to-token-blend-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文第二章，这张图可以逐步播放。10 个样本的选择序列是 0, 1, 2, 0, 1, 0, 2, 0, 1, 0，计数 5 / 3 / 2。不是随机抽样，所以能缓存、能重放。混合比例是启动参数，不在 checkpoint 里。
</aside>

<!-- v -->

### 同一个整数：恢复、换卡数、跳过

![同一个整数的五种用法：不中断、恢复、换成 DP 8、换成 DP 2、跳过一步](/img/in-post/training-data-pipeline-sample-to-token-sampler.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
Megatron 存「训练已用掉的样本数」，是全局的，预取了还没用的不算。换 DP 数、跳过，都只是改它或者重新切。种子、混合比例、行长、数据文件变了不报错，但样本已经不同。
</aside>

<!-- v -->

### torchtitan 存的是每个 rank 的迭代器状态

![一个 DP rank 的迭代器状态：切片、打包后的行、预取队列与存下的状态](/img/in-post/training-data-pipeline-sample-to-token-iterator-state.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
每个 DP rank 先切走自己那份文档，再各自打包，下标是本 rank 切片内的，所以换 DP 数会报错。图中数字来自纯 Python 的小模型，不是 Grain 实跑。
</aside>

---

## 14 · 可观测与运维：停住和变慢，两条路查

**先看 step 还走不走，再比各 rank 的计算时间**

![同样从 12 秒变 40 秒，四种原因的时间去向：一张卡降频、数据跟不上、网络变慢、CPU 侧变慢](/img/in-post/long-running-training-observability-twelve-to-forty.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /long-running-training-observability-and-operations.html。
run42 是构造的例子。四种原因下所有 rank 的 step 时间都是 39.9 秒。随便挑一个 rank，「一张卡降频」和「网络变慢」看上去一样，都是计算 9.3、等通信 30.3；区别在有没有几个 rank 算得久、等得短。
查询顺序：各 rank 的计算时间；集中在少数 rank，查那几张卡；人人都慢，依次查数据、CPU 侧、网络。
GPU 利用率帮不上忙：NCCL kernel 等对端时在自旋，照样 100%。
</aside>

<!-- v -->

### 一个数怎样从训练进程走到告警

![rank 517 写下一行 JSON，exporter 变成带 rank 标签的指标，规则发现平均 MFU 低于基准的一半，持续 5 分钟就叫人](/img/in-post/long-running-training-observability-signal-path.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
训练进程只管写文件，由另一个进程交给 Prometheus。训练进程自己卡住时不会报告，要由外面发现「很久没有新行」。没有采的信号，出事时补不上。
</aside>

<!-- v -->

### 从节点指到卡

![node065 的 8 张卡：计算时间都是 37.2 秒，SM 时钟只有 gpu 5 是 0.495 GHz，温度 91 度](/img/in-post/long-running-training-observability-node065.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
TP 组内每层互相等，一张卡慢，同组 8 张的计算时间一起变长。再往下要靠硬件层：时钟降到四分之一，计算时间变成四倍。处理：先存 checkpoint，再换节点。
</aside>

<!-- v -->

### 停住了：找到缺席的那个 rank

- **先看有没有超时**：没有超时，就用 `py-spy` 看各 rank 停在哪里
- **数记录**：Flight Recorder 默认开着，每个在等的 rank 超时后自己写一份
- **齐的**：按序号对齐，第一个对不上的地方，就是缺席的那次通信
- **缺一份**：没写的那个 rank 没有在等通信，多半就是嫌疑人
- **对得上、没有差异**：查硬件和网络

<aside class="notes" markdown="1">
报超时的都是在等的 rank，不是肇事的那个。PyTorch 2.16 的 NCCL 后端没有跨 rank 的通知，每个 rank 自己发现超时、自己写，约 15 秒后退出。记录要事先指到能收集到的目录。
</aside>

<!-- v -->

### 一次 hang 值多少钱

![有无告警与 runbook 的两条事故时间线：没有时共约 81 分钟，有时共约 52 分钟](/img/in-post/long-running-training-observability-incident-timelines.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
假设 2.5 美元 / 卡时。每次省约 30 分钟，512 GPU 小时，1,280 美元；每月最多 1.9 万美元（1024 卡）或 480 万美元（16K 卡）。1 个 MFU 点是 30 天任务的 0.71 天，约 4.4 万美元。
</aside>

---

## 四种状态贯穿全系列

![四种状态与各篇的关系：多少字节、怎样切、放在哪、存不存、停了怎样重建、算错了会怎样、看哪个信号、值班看什么](/img/in-post/large-scale-training-recap-state-grid.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
只有参数和优化器状态要存，梯度和激活每个 step 都会重算。第五样东西是数据位置，几乎不占字节，但缺了它，重启之后走的就不是同一条曲线。
</aside>

---

## 一个任务的账单：从字节到钱

![一个 70B、1024 卡任务的账单：1.13 TB、每卡 54.6 GB、下限 1.86 s、预期 4.43 s、每 31 分钟存一次、有效训练时间约 98.7%、1 个 MFU 点约 4.4 万美元](/img/in-post/large-scale-training-recap-ledger-chain.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
上一格的结果是下一格的输入。蓝色回答放不放得下，橙色回答跑多快，绿色回答能跑多久，紫色折成钱。
</aside>

---

## 常见误区（一）

- 「bf16 训练每参数 2 字节」：是 16 字节，70B 要 1.13 TB
- 「开重计算后 MFU 上去了」：上去的是 HFU
- 「TP 通信量最大，所以最贵」：贵在难和计算重叠
- 「累积多步能摊薄 FSDP 的通信」：每个 micro-batch 都要重新取参数
- 「PP 切得越深，激活越少」：在途的 micro-batch 也变多了
- 「重叠的开关打开了就行」：要在 trace 上确认
{: .fragments}

---

## 常见误区（二）

- 「大任务一定要异步保存」：同步 11 s 写完只浪费 4.5%，57 s 才到 10%
- 「有效时间低，就把间隔缩短」：先缩短保存停顿
- 「step 时间长的那张卡就是慢卡」：step 时间各 rank 都一样
- 「loss 跳了就是脏数据」：数据只是五种成因之一
- 「恢复没报错，数据就接上了」：换了种子或数据文件也不报错
- 「GPU 利用率 100% 说明训练正常」：hang 的时候也是 100%
{: .fragments}

---

## 下一步

- **往下**：《通信与互联：从 NCCL 到 RDMA》——2N / 3N 的每一次通信走哪条链路；《分布式 PyTorch（上）》——DDP / FSDP 的源码
- **往旁**：《集群与资源》——千卡怎么调度、故障怎么隔离；《RL 后训练基础设施》——训练引擎里再塞一个推理引擎
- **算法侧**：《训练配方与稳定性：学习率、batch、调度与 loss spike》——同一件事的算法视角
- 原文总纲：`/large-scale-training-from-parallelism-to-fault-tolerance.html`；通关自测在系列总结
