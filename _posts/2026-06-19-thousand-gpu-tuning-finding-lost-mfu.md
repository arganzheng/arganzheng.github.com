---
layout: post
series: large-scale-training
title: "大规模训练工程（08）：千卡配置与调优（下）——MFU 只有 32%，缺的 10 个点怎样找回来"
subtitle: "Configuring a Thousand-GPU Job (II): Breaking Down the Lost MFU and Getting It Back"
tags: [Megatron, torchtitan, Distributed Training, MFU, AI, AI-Infra]
catalog: true
date: 2026-06-19 12:00:00
updated: 2026-12-30
---

> **更新 @2026-12-30**：版本为 Megatron Core 0.21.0、torchtitan v0.5.0、DeepSpeed 0.20.4、PyTorch 2.16.0。与本篇有关的变化：torchtitan 只编译点名的小函数（Local Compile），整 block 编译与 H100 上的 Float8 已移除；torchtitan 默认开 CUDA graph，并支持在 PP 下录制；DeepSpeed 新增 DeepCompile，把 ZeRO 的通信编进计算图。

[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)给 70B、1024 张 H100 算出了一组配置：候选 A，TP8 / PP4（交错 $$v = 4$$）/ DP32 / CP1，micro-batch $$b = 1$$，每 step 16 个 micro-batch，不重计算。理论下限 1.86 s/step；七项损失各留一个正常范围，再加 0.59 s 余量，预期 4.43 s/step，**MFU 42%**。

假设跑起来是 5.81 s/step，MFU 32%。多出来的 1.38 s 一定落在那七项里。本篇先讲每一项在 profiler 时间线上长什么样、怎么量，再用一个构造的例子把 1.38 s 拆开，最后讲怎么把它们找回来。

本篇要回答的核心问题是：

> **一个 step 的时间损失在哪七处，各在 profiler 时间线上长什么样？[^q0] MFU 只有 32%，缺的 10 个点去了哪里，先修哪一项？[^q1] 通信怎样藏进计算？[^q2] 融合、FP8、编译、CUDA graph 各治哪一项、补回多少？[^q3] 1024 卡的结论怎样先在 8 卡上验证？[^q4]**

本篇第三章那张「32% 是怎么来的」表是**构造的示例**，用来演示拆解方法，不是任何一台集群的实测。硬件数字同上篇：H100 bf16 dense 989 TFLOPS，NVLink 单向 450 GB/s，网卡单向 50 GB/s。

## 一、总览

上篇做了前两步：从规格算出配置，给出预期。本篇做后三步：跑基准、拆差距、处置。

![千卡配置与调优的全过程：① 规格 → ② 算配置（预期 MFU 42%）→ ③ 跑基准（100 个稳态 step、一份 profiler trace，实测 MFU 32%）→ ④ 拆差距（七项损失各多少、折成 MFU 点）→ ⑤ 处置（重叠、融合、编译，隔离慢卡，8 卡验证再外推）。前两步是上篇，后三步是本篇；结构或 batch 不对时回去改并行度，改了开关后重跑基准](/img/in-post/thousand-gpu-tuning-finding-lost-mfu-overview.svg)

### 1. 本篇的主线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先认出七项在时间线上的形状，拆开 42% 到 32% 的差距，再按两类处置补回，最后在 8 卡上验证、外推到千卡
flowchart TB
    C2["<b>七项各在时间线上什么样（第二章）</b><br/>• 计算、通信、CPU 三条泳道<br/>• 七种空隙：形状与测法<br/>• 一段空隙归哪一项：判定树"]
    C3["<b>拆一次 42% → 32%（第三章）</b><br/>• 七项各超出预算多少<br/>• 折成 MFU 点<br/>• 配置错误、硬件、结构、管线四类"]
    C4["<b>处置一：让通信藏进计算（第四章）</b><br/>• DP：bucket 与反向重叠<br/>• TP：分块流水<br/>• PP：isend / irecv<br/>• 开关打开不等于重叠发生"]
    C5["<b>处置二：融合、FP8、编译、CUDA graph（第五章）</b><br/>• 融合治非 GEMM kernel<br/>• FP8 只快矩阵乘法<br/>• CUDA graph 只治 CPU 发射"]
    C6["<b>先在 8 卡验证，再外推（第六章）</b><br/>• 改一个变量、前后各跑基准<br/>• 8 卡配置矩阵与七项分桶脚本<br/>• 比率直接搬，绝对量用账本重算"]
    C2 -->|"认得出每一项，才能拆"| C3
    C3 -->|"最大的一类是通信没藏住"| C4
    C4 -->|"通信藏住了，再压 kernel 与发射"| C5
    C5 -->|"每个开关先在小规模上验证"| C6
    classDef see fill:#e8f2ff,stroke:#3d6fb4;
    classDef fix fill:#e8f5e9,stroke:#2e7d32;
    classDef ver fill:#fff7e0,stroke:#c8a038;
    class C2,C3 see;
    class C4,C5 fix;
    class C6 ver;
```

**说明**：

- **七项各在时间线上什么样**：同一份 profiler trace 上，七项是七种不同形状的空隙（[第二章](#二七项各在时间线上什么样)）。
- **拆一次 42% → 32%**：按测法从一份 trace 里读出七项，和上篇的预算逐项对照（[第三章](#三拆一次-42--32)）。
- **让通信藏进计算**：DP、TP、PP 三类通信各有各的重叠办法和前提（[第四章](#四处置一让通信藏进计算)）。
- **融合、FP8、编译、CUDA graph**：各自只治七项里的一两项（[第五章](#五处置二融合fp8编译cuda-graph)）。
- **先在 8 卡验证，再外推**：千卡上试错太贵，开关先在 8 卡上量出比率，再用账本搬到 1024 卡（[第六章](#六先在-8-卡验证再外推)）。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 全过程与本篇的主线 |
| 二 | 七项各在时间线上什么样 | 总账与三条泳道<br/>① 气泡 · ② 未重叠的通信 · ③ 重计算 · ④ 数据等待 · ⑤ kernel 效率 · ⑥ CPU 发射 · ⑦ straggler<br/>一段空隙归哪一项 |
| 三 | 拆一次 42% → 32% | 构造的拆解表<br/>为什么按比例折成 MFU 点<br/>先修哪一项 |
| 四 | 处置一：让通信藏进计算 | DP 梯度与反向重叠<br/>TP 分块流水<br/>PP 点对点<br/>重叠没发生的原因 |
| 五 | 处置二：融合、FP8、编译、CUDA graph | 融合 kernel<br/>FP8<br/>torch.compile 编译到哪一层<br/>CUDA graph |
| 六 | 先在 8 卡验证，再外推 | 改一个变量、前后各跑基准<br/>8 卡配置矩阵<br/>七项分桶脚本<br/>外推到 1024 卡 |
| 七 | 本文小结 | 要点<br/>源码位置 |
| 八 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、七项各在时间线上什么样

### 1. 总账与三条泳道

一个 step 的时间是理论计算时间加七项损失（[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html#六预期-mfu七项各留多少)）：

$$
T_{step} = T_{ideal} + \sum_{i=1}^{7} \Delta_i, \qquad \text{MFU} = \frac{T_{ideal}}{T_{step}}
$$

候选 A 的 $$T_{ideal} = 1.86\text{ s}$$。七个 $$\Delta_i$$ 都从同一份材料里量：**一个 step 的 torch.profiler trace**（Chrome trace 格式的 JSON）。采 trace 有三个要求：打开 CUDA 活动（`ProfilerActivity.CUDA`），记录输入形状（`record_shapes=True`），覆盖至少一个完整的 `ProfilerStep#N` 区间。

| 框架 | 怎么采 |
|---|---|
| Megatron Core 0.21.0 | `--profile --use-pytorch-profiler --pytorch-profiler-collect-shapes --profile-step-start 10 --profile-step-end 12 --profile-ranks 0 8 16`；只写 `--profile` 走的是 Nsight Systems |
| torchtitan v0.5.0 | 默认关闭；配 `Profiler.Config(trace=KinetoTraceProfiler.Config(freq=…, warmup=…, active=…))`（`torchtitan/observability/profiler.py`），打开后自带 `record_shapes=True` |

Table: 两个框架里怎样采一份 profiler trace

trace 里要看的只有三条泳道：

- **计算 stream**：矩阵乘法、注意力、norm 等计算 kernel。
- **通信 stream**：NCCL kernel，名字以 `ncclDevKernel_` 开头。`SendRecv` 是流水线的点对点，`AllGather`、`ReduceScatter`、`AllReduce` 是集合通信。
- **CPU 线程**：Python 和 aten 的 op、发射 kernel 的 `cudaLaunchKernel`、DataLoader 取数据。

七项就是这三条泳道上七种不同形状的空隙。下图把第三章那个 32% 的例子画在一个 step 上，宽度不按比例，数值是从 trace 里读出的秒数：

![一个 step 的三条泳道（示意，宽度不按比例，数值是第三章构造示例的读数，单位秒）。计算 stream：前向 F、TP 通信夹在 GEMM 之间、反向里多出的重算、反向 B、优化器。通信 stream：SendRecv、AllGather、反向尾部的 ReduceScatter、等最慢 rank 的集合通信。CPU 线程：DataLoader、发射走在 GPU 前面、aten 调度。七处空隙：④ 数据等待 0.05、① 气泡 0.22、③ 重计算 0.12、② TP 0.54、⑥ CPU 发射 0.42、② DP 0.26、⑦ straggler 0.41；⑤ kernel 效率 1.34：计算 kernel 合计 3.32 = 理论 1.86 + ③ 0.12 + ⑤ 1.34。另留余量 0.59，合计 5.81 s，MFU 32%](/img/in-post/thousand-gpu-tuning-finding-lost-mfu-seven-gaps.svg)

下面七节各讲一项：先讲形状，再讲怎么量、超出时查什么。

### 2. ① 气泡

**形状**：计算 stream 空着，通信 stream 上只有 `SendRecv`。它集中在 step 开头（warmup，前面的 stage 在发、后面的 stage 在等）和结尾（cooldown，只剩反向），稳态里没有。

**怎么量**：把没有计算 kernel 同时在跑的 `SendRecv` 时长加起来，与理论值 $$\frac{p-1}{m v} \times T_{fb}$$ 比，$$T_{fb}$$ 是一个 step 全部前向加反向的时间。候选 A 的理论值是 $$3.0 \times 4.7\% \approx 0.14\text{ s}$$。

**高于理论值**通常是 stage 不均衡。第一个 stage 多了 embedding，最后一个 stage 多了 lm_head 和 loss；按层数均分时首尾 stage 更慢，其他 stage 每个 micro-batch 都要等它们。处置是让首尾 stage 少放层：

| 框架 | 写法 |
|---|---|
| Megatron Core 0.21.0 | `--decoder-first-pipeline-num-layers` / `--decoder-last-pipeline-num-layers`，或 `--pipeline-model-parallel-layout` 手写布局 |
| torchtitan v0.5.0 | `pipeline_parallel_first_stage_less_layers` / `pipeline_parallel_last_stage_less_layers`（默认各 1），或 `pipeline_parallel_module_fqns_per_model_part` 显式指定 |

Table: 首尾 stage 少放层的写法

顺序是先均衡 stage，再加 $$v$$，最后才考虑加 $$m$$ 或减 $$p$$。

### 3. ② 未重叠的通信

**形状**：计算 stream 空着，通信 stream 上是 `AllGather` 或 `ReduceScatter`。

**怎么量**：把没有计算 kernel、也没有 `SendRecv` 同时在跑的集合通信时长加起来。trace 里分不出进程组，按位置分：夹在 GEMM 之间的是 TP，反向尾部和 step 开头的是 DP。

再和账本比。候选 A 的 TP 通信全部暴露是 0.67 s，DP 是 0.26 s（fp32 梯度），这是上界；实测的独占时间除以上界，就是没藏住的比例：

- **DP 独占接近上界**：`overlap_grad_reduce` 没生效。
- **TP 独占接近上界**：TP 的分块重叠没开，或者 SP 没开。
- **TP 全部生效也不会到零**：分块流水的第一块和最后一块总是露在外面，小的矩阵乘法也盖不住它两边的通信（第四章第 2 节），经验上能藏掉一半到三分之二。

### 4. ③ 重计算

**形状**：反向里出现了和前向一样的 GEMM、注意力 kernel。

**怎么量**：反向的 GEMM 时长正常是前向的两倍（对输入求梯度一次、对权重求梯度一次）。全量重计算后反向里多出一整份前向，比值变成三倍；Megatron 的 selective 重算注意力核心，反向里多出注意力的前向 kernel（FlashAttention 的 `flash_fwd`、cuDNN 的 `fprop`）。

难点是分清一个 kernel 属于前向还是反向。梯度累积和 1F1B 下前向、反向交替进行，按时间切不出一个「反向区间」，要看 kernel 是谁发射的：kernel 和 CPU 侧发射它的 `cudaLaunchKernel` 共用一个 correlation id，发射点落在 `autograd::engine::evaluate_function` 里的就是反向。于是

$$
\Delta_3 = \max(0,\ \text{反向 GEMM 时长} - 2 \times \text{前向 GEMM 时长}) + \text{反向里的注意力前向 kernel 时长}
$$

**这一项没有正常范围，只有是否必要**：先用 `torch.cuda.memory_stats()` 的 `allocated_bytes.all.peak` 确认关掉重计算是否真的放不下。很多任务开着 selective，只是因为示例配置里有。

### 5. ④ 数据等待

**形状**：两个 step 之间，上一步优化器的 kernel 结束、下一步第一个 kernel 还没开始，GPU 全空；同时 CPU 线程停在 DataLoader 的 `__next__`（trace 里是 `enumerate(DataLoader)#_MultiProcessingDataLoaderIter.__next__` 一类的 op）。

**怎么量**：GPU 全空的时段与 DataLoader op 区间的交集。

健康时这一项接近零：DataLoader 的 worker 进程在 GPU 算这一步时就把下一个 batch 准备好了。出现等待，原因几乎都在 CPU 侧：worker 不够、在线 tokenize、对象存储读取抖动、`pin_memory` 没开、CPU 被 NCCL 的代理线程和 worker 争抢。数据管线本身见[《训练数据管线》](/training-data-pipeline-sample-to-token.html)。

### 6. ⑤ kernel 效率

**形状**：kernel 一直在跑，没有空隙，但跑得慢。

**怎么量**：计算 kernel 的总时长减去 $$T_{ideal}$$ 和 ③，就是这一项。它有两个来源：

1. **GEMM 没跑到峰值**：按 kernel 名把 GEMM 挑出来（名字含 `gemm`、`cutlass`、`nvjet`），用 `record_shapes` 记下的 `aten::mm` 输入维度算 $$2MNK$$，除以时长再除以 989 TFLOPS，就是达峰率。
2. **非 GEMM kernel 的时间**：norm、RoPE、SwiGLU 激活、残差加法、loss、优化器在模型 FLOP 里几乎不算，却实实在在占时间，它们的时长全部是损失。

GEMM 达峰率低，先查形状：

- **M 维太小**：短序列时 $$s \cdot b$$ 只有几百。候选 A 是 8192，没有这个问题。
- **N 或 K 不是 64 / 128 的倍数**：lm_head 的 N 维是词表切到每卡的份额。Megatron 的 `--make-vocab-size-divisible-by` 默认 128，会把 128256 补到 128 × 8 = 1024 的倍数 129024，每卡 16128；示例脚本若把它设成 1，每卡就是 16032，不是 128 的倍数，这个 GEMM 会掉一档。
- **GQA 的 K/V 投影窄**：N 维只有 $$8 \times 128 / t = 128$$。处置是把 Q、K、V 三个投影合成一个 GEMM，Megatron 与 torchtitan 都默认这么做。

非 GEMM 部分的处置是融合（第五章第 1 节）。

### 7. ⑥ CPU 发射

**形状**：计算 stream 上有细碎的空隙，CPU 线程在忙，但不在 DataLoader 里。GPU 在等 CPU 把下一个 kernel 发出来。

**怎么量**：GPU 全空、且 CPU 不在 DataLoader 里的时段。

为什么会到几百毫秒？候选 A 每张卡每 step 要做 20 层 × 16 个 micro-batch = 320 次「一层的前向加反向」，每次几十个 op。$$b = 1$$ 时每个 kernel 只有几十到几百微秒，而 Python 侧调度一个 op 在 10 µs 量级；再加上 autograd 引擎、DDP 或 FSDP 的 hook、`DTensor` 的分发，很容易累积到 0.2–0.4 s。上篇给它的预算是 0.2 s，摊到每次约 0.6 ms。

它的特征是**与 GPU 快慢无关、与 $$b$$ 成反比**：$$b$$ 翻倍，op 个数减半，这一项也减半。处置在第五章：融合减少 op 个数，编译把一串逐元素 op 变成一个 kernel，CUDA graph 把整段发射录下来重放。

### 8. ⑦ straggler

**形状**：集合通信 kernel 的时长远超「字节数 ÷ 带宽」。多出来的时间是在等别的 rank。

**怎么量**：同步训练里，每次集合通信都要等最慢的那个 rank 到齐。一个 rank 的 trace 只能看出「通信变长了」，分不出是带宽不够还是在等人，要采同一个 stage 的多个 rank 的 trace（Megatron 的 `--profile-ranks`），比较各自计算 kernel 的总时长：

- **相差超过 2–3%**，就有 straggler。
- **最慢的那个 rank，集合通信 kernel 反而最短**：它到得最晚，其他人都已经在等它，它一来通信就完成。所以不能在单个 rank 的 trace 里找「通信最长的那个」。

本 rank 在通信里等了多久，是最慢 rank 的计算时长减去本 rank 的计算时长，以本 rank 暴露的集合通信时间为上限，从 ② 里扣出来。不同 stage 的计算量本来就不一样，不能混在一起比。慢卡的成因（降频、HBM 纠错、PCIe 降速、网络链路差、数据不均衡）和怎样在训练中自动找出它，见[《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html)。

### 9. 一段空隙归哪一项

七种形状两两之间容易混：④ 与 ⑥ 都是 GPU 全空，只差 CPU 当时在干什么；② 与 ⑦ 都是通信 kernel 很长，只差是带宽不够还是在等人；③ 与 ⑤ 都是计算 kernel 在跑，只差反向里有没有多出一份前向。把时间线上任意一段空隙归到某一项，走下面这棵判定树：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 240}}}%%
%% 图：一段空隙归到七项的判定树：先看计算 stream，再看通信 kernel 是 SendRecv 还是集合通信，GPU 全空时看 CPU 线程停在哪
flowchart TB
    S["<b>取一段 step 内的时间片</b><br/>• 看三条泳道：计算、通信、CPU"] --> Q1{"计算 stream 有 kernel 在跑？"}
    Q1 -- "是" --> Q5{"反向发射的 GEMM 时长<br/>超过前向的 2 倍？"}
    Q5 -- "是，超出部分" --> R3["<b>③ 重计算</b>"]
    Q5 -- "否" --> R5["<b>⑤ kernel 效率</b><br/>• GEMM 达峰率<br/>• 非 GEMM 时长"]
    Q1 -- "否" --> Q2{"通信 stream 有 NCCL kernel？"}
    Q2 -- "是" --> Q3{"kernel 名是 SendRecv？"}
    Q3 -- "是" --> R1["<b>① 气泡</b>"]
    Q3 -- "否，集合通信" --> Q4{"时长 ≈ 字节数 / 带宽？"}
    Q4 -- "是" --> R2["<b>② 未重叠的通信</b>"]
    Q4 -- "否，远超" --> R7["<b>⑦ straggler</b><br/>• 多 rank trace 比计算时长确认"]
    Q2 -- "否，GPU 全空" --> Q6{"CPU 线程停在 DataLoader？"}
    Q6 -- "是" --> R4["<b>④ 数据等待</b>"]
    Q6 -- "否，在 Python / aten 调度" --> R6["<b>⑥ CPU 发射</b>"]
    classDef q fill:#fff7e0,stroke:#c8a038;
    classDef r fill:#e8f2ff,stroke:#3d6fb4;
    class Q1,Q2,Q3,Q4,Q5,Q6 q;
    class R1,R2,R3,R4,R5,R6,R7 r;
```

前六项一个 rank 的 trace 就能量，第七项需要多个 rank。第六章的分桶脚本实现的就是这棵树。

> [!NOTE] 用 Nsight Systems 看同一件事
>
> `nsys profile --capture-range=cudaProfilerApi -t cuda,nvtx` 配 Megatron 的 `--profile`（不加 `--use-pytorch-profiler`）采样；`nsys stats --report cuda_gpu_kern_sum` 给出按 kernel 名的汇总，Megatron 的 `--nvtx-ranges` 标出前向、反向、优化器区间。Nsight 能看到 SM 占用率和多个进程在同一根时间轴上，适合查 SM 争抢（第四章第 4 节）；代价是文件大、不能按 Python 调用栈归因。

## 三、拆一次 42% → 32%

### 1. 构造的拆解表

候选 A 设计目标 42%（4.43 s/step），假设跑出来 32%（5.81 s/step），多出 1.38 s。下表是一份**构造的**拆解：数字按第二章的测法从一份假想的 trace 里读出，用来演示七项怎样加起来正好是 10 个点，不是任何一次真实测量。

| 项 | 上篇的预算 | 实测 | 超出 | 折成 MFU 点 | 现象与归因 | 处置 |
|---|---|---|---|---|---|---|
| 理论 $$T_{ideal}$$ | 1.86 s | 1.86 s | 0 | 0 | 模型 FLOP ÷ 标称峰值 | — |
| ① 气泡 | 0.14 s | 0.22 s | +0.08 | 0.6 | 首尾 stage 多了 embedding 和 lm_head、loss，其余 stage 等 | 首尾 stage 少放 1 层 |
| ② 未重叠通信 | 0.40 s | 0.80 s | +0.40 | 2.9 | `--overlap-grad-reduce` / `--overlap-param-gather` 没开，DP 0.26 s 全暴露<br/>TP 分块重叠没开，独占 0.54 s（上界 0.67 s） | 开两个 overlap<br/>开 `--tp-comm-overlap` |
| ③ 重计算 | 0 | 0.12 s | +0.12 | 0.9 | 示例配置带着 `--recompute-granularity selective`，TE fused attention 下白算 | 关掉；用 `memory_stats` 确认放得下 |
| ④ 数据等待 | 0 | 0.05 s | +0.05 | 0.4 | 在线 tokenize，2 个 worker | 离线 tokenize<br/>worker ≥ 4<br/>`pin_memory` |
| ⑤ kernel 效率 | 1.14 s | 1.34 s | +0.20 | 1.4 | 示例脚本带着 `--no-bias-swiglu-fusion` / `--no-rope-fusion`；`--make-vocab-size-divisible-by 1` | 去掉两个 no-fusion；词表补齐用默认值 128 |
| ⑥ CPU 发射 | 0.20 s | 0.42 s | +0.22 | 1.6 | $$b = 1$$、没开 CUDA graph，每 step 数千个小 kernel | `cuda_graph_impl=local` |
| ⑦ straggler | 0.10 s | 0.41 s | +0.31 | 2.2 | 节点 37 一张卡持续降频，所有 DP reduce-scatter 等它 | 隔离该节点 |
| 余量 | 0.59 s | 0.59 s | 0 | 0 | 优化器同步、日志、抖动 | 不处理 |
| 合计 | 4.43 s → 42% | 5.81 s → 32% | +1.38 | 10 |  |  |

Table: 缺的 10 个 MFU 点的拆解表（构造）

### 2. 为什么按比例折成 MFU 点

「折成 MFU 点」一列按 $$\Delta_i / 1.38 \times 10$$ 等比分摊。为什么不一项一项地算？去掉某一项后 MFU 等于 1.86 除以剩下的 step 时间，算几行就看出来：

| 去掉的项 | 超出 $$\Delta$$ | 去掉后的 step 时间 | 去掉后的 MFU | 比 32.0% 高出 |
|---|---:|---:|---:|---:|
| ② 未重叠通信 | 0.40 s | 5.41 s | 34.4% | +2.4 点 |
| ⑦ straggler | 0.31 s | 5.50 s | 33.8% | +1.8 点 |
| ⑥ CPU 发射 | 0.22 s | 5.59 s | 33.3% | +1.3 点 |
| 七项的超出全部去掉 | 1.38 s | 4.43 s | 42.0% | +10.0 点 |

Table: 单独去掉一项换来多少 MFU

单项提升加起来（2.4 + 1.8 + 1.3 + …）不到 10：MFU 是 step 时间的倒数，修掉一项后分母变小，剩下每一项能换来的点数反而更多。所以拆解表用等比分摊，让七项之和正好是 10 个点。第六章的分桶脚本打印的 MFU 点用的是另一个口径，一阶近似 $$\Delta_i T_{ideal} / T_{step}^2$$（0.40 s 那项算出 2.2 点），看单项够用，七项相加会偏小。

### 3. 先修哪一项

七项按谁来修分四类：

1. **配置错误**：②、③、⑤、⑥ 四项，约 7 个点，读一遍启动脚本就能修。
2. **硬件问题**：⑦，约 2 个点。profiler 只能指出它存在，修它要换硬件，见[《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html)。
3. **结构问题**：①，要改流水线布局。
4. **管线问题**：④，归[《训练数据管线》](/training-data-pipeline-sample-to-token.html)。

![缺的 10 个 MFU 点的瀑布图：从目标 42% 依次扣掉 kernel 效率 1.4、未重叠通信 2.9、straggler 2.2、CPU 发射 1.6、重计算白算 0.9、PP 气泡 0.6、数据等待 0.4，到实测 32%。四项配置错误共约 7 点先修；straggler 归《容错与弹性（下）》；气泡是结构问题；数据等待归《训练数据管线》](/img/in-post/thousand-gpu-tuning-finding-lost-mfu-mfu-waterfall.svg)

顺序是**先修配置错误，再查硬件，最后才碰结构**：配置错误成本最低、点数最多；结构改动要重新走一遍上篇的推导。下面两章讲配置错误里最大的两类怎么修。

## 四、处置一：让通信藏进计算

### 1. DP：梯度 reduce-scatter 与反向重叠

反向从最后一层往前算。最后几层的梯度算完时，前面的层还在算，这段时间足够把最后几层的梯度先 reduce-scatter 出去。实现上把参数按反向顺序分到若干 **bucket**，一个 bucket 的梯度全部就位就发一次 reduce-scatter：

![一个 step 内计算与通信两条 stream 的时间轴（以 4 个 bucket 为例）：前 m − 1 个 micro-batch 不发梯度；最后一个 micro-batch 的反向从层 80–61 开始，每算完一段就在通信 stream 上发出对应 bucket 的 reduce-scatter（RS b3、b2、b1、b0）；b0 在反向结束后才发，是暴露的尾部；优化器更新后，下一个 step 的前向从层 1 开始，all-gather（AG b0、b1、b2）与它重叠，b0 的 all-gather 是暴露的头部](/img/in-post/thousand-gpu-tuning-finding-lost-mfu-two-streams-timeline.svg)

**说明**：

1. **前 $$m-1$$ 个 micro-batch 不通信**：梯度累积期间只累加不归约，否则每个 micro-batch 都要归约一遍。Megatron 在 `schedules.py` 里用 `disable_grad_sync()` / `enable_grad_sync()` 控制，FSDP2 是 `set_requires_gradient_sync(False)`。所以**重叠只在最后一个 micro-batch 的反向里发生**。
2. **尾部暴露**：最后一个 bucket（b0，最前面几层）算完时反向已经结束，没有计算可以盖它。
3. **all-gather 盖的是下一个 step 的前向**：它要等优化器更新完。前向从第 1 层开始，b0 恰好是第 1 层附近的参数，顺序天然对得上。
4. **头部也暴露一个 bucket**：默认配置下，下一个 step 第一个模块的前向发现 b0 的 all-gather 还没发，当场发出并等它完成（`_ParamAndGradBucketGroup.finish_param_sync()`），从 b1 开始才与前向重叠。

上图是不交错的情形：最后一个 micro-batch 的反向只占一个 step 计算的 $$\frac{2}{3m}$$，候选 A 约 0.125 s，盖不住 0.18 s 的 fp32 reduce-scatter。交错调度好得多：每个 chunk 在**它自己**最后一个 micro-batch 的反向结束后就能归约，不用等整个 step 的反向。按候选 A 的 stage 0 逐步算：

1. **单位**：一个 chunk（5 层）的前向约 15.6 ms，反向约 31 ms（实际计算 3.0 s 分到 320 次「一层前向加反向」）。一个 step 在 stage 0 上共 201 个单位，约 3.14 s。
2. **每个 chunk 何时可以归约**：chunk 3、2、1、0 最后一次反向分别在第 177、185、193、201 个单位结束，离 step 结束还有 375、250、125、0 ms。
3. **每个 chunk 要归约多少**：一个 chunk 有 5.5 亿个参数，fp32 梯度 2.2 GB，reduce-scatter 约 44 ms。
4. **结论**：chunk 3、2、1 都有足够的计算盖住；只有 chunk 0 和不交错时一样，在最后一次反向里边算边发，露出约 15 ms 的尾巴。再加上头部一个 bucket 的 all-gather（约 1.6 ms），标称带宽下 DP 只露出约 20 ms。上篇给 DP 尾部留的 0.05–0.1 s，是为实际带宽低于标称、多个 DP 组同时抢网卡留的。

Megatron 只在第一个 stage 的第一个 chunk 上分 bucket，其他 chunk 和其他 stage 整块发一次（`distributed_data_parallel.py` 的注释：它们不在关键路径上）。默认 bucket 大小是 $$\max(4000\text{ 万}, 100\text{ 万} \times d)$$ 个参数，候选 A 是 4000 万个、fp32 160 MB，chunk 0 分成约 14 个 bucket，每个的 reduce-scatter 约 3.2 ms。

| 旋钮（Megatron `DistributedDataParallelConfig`） | 作用 |
|---|---|
| `overlap_grad_reduce`（`--overlap-grad-reduce`） | 反向里一个 bucket 就位就发 reduce-scatter |
| `overlap_param_gather`（`--overlap-param-gather`） | 参数 all-gather 与下一个 step 的前向重叠 |
| `bucket_size` / `num_buckets`（`--ddp-bucket-size`） | bucket 大小；每卡消息是 bucket ÷ $$d$$，太小跑不满带宽，太大尾部长 |
| `pad_buckets_for_high_nccl_busbw` | 把 bucket 补到 $$2^{16}$$ 的倍数，让 ring 算法的每卡消息对齐 |
| `align_param_gather` | 各 PP stage 同时发起 all-gather，免得互相等 |

Table: Megatron 里 DP 重叠的旋钮

### 2. TP：分块流水

TP 的通信夹在两次 GEMM 之间，数据依赖是直接的：all-gather 的输出就是下一个 GEMM 的输入，reduce-scatter 的输入就是上一个 GEMM 的输出。没有「前面还在算别的」可以借，只能**把 GEMM 和通信都切成块**：收到一块就算一块，同时收下一块。

以候选 A 一层的 QKV 投影（wqkv）为例。它的输入要先 all-gather：8 张卡各有 1024 个 token，本卡要收其他 7 张卡的各 16.8 MB。

![候选 A 一层的 wqkv，GEMM 按峰值的 80% 估。不分块：all-gather 7 × 16.8 MB 用 0.26 ms，之后 GEMM 0.22 ms，共 0.48 ms。分 8 块：本卡自己的 1024 个 token（r0）先算，其余 7 块每收到一块就算一块；收一块 37 µs，算一块 27 µs，收比算慢，每块都要等下一块到达；共 0.29 ms，比不分块省 0.19 ms，比纯 GEMM 只多 0.07 ms](/img/in-post/thousand-gpu-tuning-finding-lost-mfu-tp-chunked-overlap.svg)

**说明**：

- **分块后只露出一小段**：本卡的块不用等，其余 7 块边收边算，0.26 ms 的 all-gather 只多出 0.07 ms。
- **小 GEMM 盖不全**：wqkv 的 GEMM（0.22 ms）比 all-gather（0.26 ms）还短，收比算慢，所以还剩一点。FFN 的 w13 投影 GEMM 约 1.2 ms，同样 0.26 ms 的 all-gather 能完全藏住。
- **这就是 ② 里 TP 那部分降不到零的原因**：每层前向反向共 8 次通信，配对的 GEMM 有大有小，经验上能藏掉一半到三分之二。

两个框架的实现：

| 框架 | 写法 | 实现 |
|---|---|---|
| Megatron Core 0.21.0 | `--tp-comm-overlap`（`ModelParallelConfig.tp_comm_overlap`），细项 `tp_comm_overlap_ag` / `_rs` / `_rs_dgrad`，`--tp-comm-overlap-cfg` 指向每个 GEMM 的 YAML 配置 | Transformer Engine 的 userbuffers |
| torchtitan v0.5.0 | 配置变换 `AsyncTensorParallelTransform`（`torchtitan/config/transform/async_tensor_parallel.py`），要同时传 `disable_inplace_wgrad_accum=True` | 把 `ColumnParallelLinear` / `RowParallelLinear` 换成 `Async*` 版：all-gather + matmul、matmul + reduce-scatter 各是一个融合算子，在算子内部切块，走 symmetric memory |

Table: TP 分块重叠在两个框架里的写法

两者都要求开 SP。不开 SP 时 TP 的通信是 all-reduce，要等整个 GEMM 算完才能开始，没法分块。

### 3. PP：点对点与计算重叠

1F1B 稳态里每个 stage 每个时间片做一个前向、一个反向，同时要收上游的激活、发下游的激活、收下游的梯度、发上游的梯度。四个点对点的量都小（16.8 MB），但如果同步等，每次都是一个网络往返。

Megatron 的 `overlap_p2p_comm` 默认开（`--no-overlap-p2p-communication` 关），让调度先 `isend` / `irecv`、再算、算完再等；`batch_p2p_comm` 把四个操作打包成一次 `batch_isend_irecv`，与它互斥。PyTorch 的 `torch/distributed/pipelining/schedules.py` 把通信和计算都当作调度表里的动作显式排列，重叠是调度表的一部分。

### 4. 开关打开不等于重叠发生

profiler 上通信 kernel 与计算 kernel 没有并行，通常是下面几种原因之一：

| 现象 | 原因 | 处置 |
|---|---|---|
| DP 的 reduce-scatter 全部堆在反向结束后 | overlap 没开；或 bucket 太大 | 开 `overlap_grad_reduce`；bucket 调到每卡消息过拐点即可，不要更大 |
| 一个 bucket 一发就等它完成 | 两条 stream 之间有多余的同步 | 查 `.item()`、`torch.cuda.synchronize()`、日志里打印张量 |
| 通信与计算 kernel 交替而不并行 | SM 被一方占满 | 减 NCCL channel 数；或让 GEMM 留出 SM（TE userbuffers 的做法） |
| TP 的 all-gather 每次都暴露 | 没开 SP；或 M 太小 | 开 SP；确认 `tp_comm_overlap` / async TP 实际生效（看日志） |
| 点对点有等待，两边都空闲 | 相邻 stage 层数不均 | 首尾 stage 少放层（第二章第 2 节） |
| 通信虽是异步的，但发得晚 | CPU 跟不上 GPU | CUDA graph、融合（第五章） |

Table: 重叠没发生的常见原因与处置

第三条最难查。GPU 上通信与计算「并行」的前提是两种 kernel 同时驻留在 SM 上。NCCL 每个 channel 占一个 thread block，几十个 channel 就是几十个 SM；H100 有 132 个 SM，按占满 SM 设计的 GEMM 和它只能轮流跑。时间线上两类 kernel 看起来是同时发起的，实际是串行执行的，只有比较每个 kernel 的时长是否比单独跑时变长才能确认。

## 五、处置二：融合、FP8、编译、CUDA graph

这四样东西各治七项里的一两项：

| 手段 | 治哪一项 | 约束 |
|---|---|---|
| 融合 kernel | ⑤ 的非 GEMM 部分、⑥ | 几乎没有，应当默认开 |
| FP8 | ⑤ 的 GEMM 部分 | 数值配置变更，要比 loss 曲线 |
| torch.compile | ⑤ 的逐元素部分、⑥ | 编译范围越大约束越多 |
| CUDA graph | ⑥ | 形状固定、区间内 CPU 不能等 GPU |

Table: 四种手段各治哪一项

### 1. 融合 kernel

把 bias + SwiGLU、bias + dropout + 残差加法、RoPE、RMSNorm、softmax 各自融成一个 kernel，op 少了，显存读写也少了。Megatron 默认全开：`--no-bias-swiglu-fusion`、`--no-rope-fusion`、`--no-bias-dropout-fusion`、`--no-masked-softmax-fusion` 都是**关闭**开关，示例脚本里带着它们就是在关融合，第三章 ⑤ 超出的一部分就是这么来的。TE 还把 LayerNorm 和后面的线性层融成一个。

交叉熵的融合对大词表尤其重要：分块计算，不物化 fp32 的 logits。$$s \times V \times 4 = 8192 \times 128256 \times 4 \approx 4.2\text{ GB}$$ 的 fp32 logits 是最后一个 stage 的显存大户；torchtitan 的 `ChunkedLossWrapper` 就是做这个的。

融合对 MFU 的贡献通常是几个点，但几乎没有约束和风险，所有配置都应该打开。

### 2. FP8：只快矩阵乘法

H100 的 FP8 tensor core 峰值是 bf16 的两倍（1979 对 989 TFLOPS 标称）。收益全部在 GEMM 上，而且到不了一半：量化、缩放、转置都有开销，小 GEMM 本来就不受算力限制，GEMM 时间大约减少 30–40%。非 GEMM kernel、通信、气泡、CPU 发射一样不变。

所以 FP8 对 step 时间的贡献取决于 GEMM 占多少。按候选 A 的预算逐步算：

1. **GEMM 时间**：线性层的矩阵乘法约 2.16 s（[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html#2-七项的预算)）。
2. **省多少**：30–40%，即 0.65–0.86 s。
3. **step 时间**：从 4.43 s 降到 3.6–3.8 s，下降 15–19%。
4. **折成 MFU**：仍按 bf16 峰值算，从 42% 到 49–52%。

按 bf16 峰值算 MFU 时 FP8 GEMM 的「达峰率」会超过 100%，所以开 FP8 后更好的比较口径是 token/s。

H100 上走 FP8 要靠 Megatron 与 Transformer Engine：`--fp8-format hybrid` 一族与 `TransformerConfig.fp8` / `fp8_recipe`，recipe 有 `tensorwise` / `delayed` / `mxfp8` / `blockwise`。真正生效的是 `megatron/core/extensions/transformer_engine.py` 的 `TELinear`、`TELayerNormColumnParallelLinear`、`TERowParallelLinear`，不走这几个类的线性层仍是 bf16。首尾层常留在 bf16（`first_last_layers_bf16`）。`delayed` recipe 要跨 step 的 amax 历史，重计算时 amax 不能统计两次，这由 TE 的 checkpoint 路径处理。

torchtitan 的低精度训练在 `torchtitan/quantization/` 下，只有 MXFP8 和 NVFP4，都要 Blackwell 和 torchao；在 H100 上用 torchtitan 就是 bf16。

FP8 是数值配置的变更，第六章的前后基准对它必须比较 loss 曲线，不能只看 MFU。

### 3. torch.compile 编译到哪一层

编译能减少 kernel 数和发射次数，但编译器看到的范围越大，约束越多：hook、集合通信、重计算都要能放进图里。三个框架停在了不同的位置：

| | torchtitan Local Compile | DeepSpeed DeepCompile | Megatron |
|---|---|---|---|
| 编译范围 | 点名的小函数 | 整个模型的前向与反向图 | 不编译，用 TE 手写的融合 kernel |
| FSDP / ZeRO 的通信 | 在图外，由 hook 发 | 在图内，由编译 pass 插入并排序 | 在图外 |
| 开关 | 模型配置里的 `LocalCompileConfig(regions=[…])` | `compile.deepcompile: true`，再调 `engine.compile()` | — |
| 默认 | Llama 3 开三处 | 关 | — |

Table: 三个框架把编译停在哪一层

**torchtitan 只编译小函数**。模型代码用 `@local_compile("名字")` 标出可以独立编译的函数，配置里的 `regions` 决定编译哪几个（`torchtitan/distributed/local_compile.py`）。Llama 3 默认编译三处：loss、FFN 里 gate 与 up 相乘的激活（`fused_binary_activation`）、RoPE。它们都是一串逐元素运算，编译后各成一个 kernel；每个函数用 `fullgraph=True`，内部不允许 graph break。矩阵乘法、TP 通信、FSDP hook、重计算都在编译范围之外，所以 `BaseModel.parallelize()` 的顺序很简单：先绑定编译过的函数，再做 TP、重计算、FSDP。代价是编译器看不到通信，不能替你把 all-gather 提前，那件事由 FSDP2 的预取和 `AsyncTensorParallelTransform` 负责。

**Megatron 不走编译器**。它的路径是 TE 的融合 kernel 加 CUDA graph。三者的目标都是少 kernel、少发射：一个靠编译器，一个靠手写 kernel 加录制回放。

> [!NOTE] DeepCompile 把 ZeRO 的通信也编进图里
>
> DeepSpeed 平时靠 hook 在每个 module 前后取参数、放参数。DeepCompile 关掉这些 hook，改由编译 pass 在 FX 图里直接插入 all-gather、释放和 reduce-scatter 节点。ZeRO-3 下分两轮：
>
> 1. **抓图**：`engine.compile()` 用 Dynamo 抓出前向图，AOTAutograd 生成反向图，关掉 ZeRO-3 的 module hook。
> 2. **第一轮 pass**：`add_z3_gather_release` 在参数第一次使用前插入 all-gather，最后一次使用后插入释放，梯度算完插入归约。
> 3. **跑几步测量**：记录每个算子的耗时和每个时刻的显存余量。
> 4. **第二轮 pass**：在第 5 步触发（`deepspeed/compile/init_z3.py` 的 `WARMUP = 5`），`prefetch` 把 all-gather 提前并合并，`selective_gather` 在显存有余量时让部分参数不释放。
>
> 手工调 `stage3_prefetch_bucket_size`、`stage3_param_persistence_threshold` 这些阈值的事，DeepCompile 用测到的时间和显存来定。它支持 ZeRO-1、2、3；遇到 graph break 时，断开处的参数按 eager 方式逐个取回。基准要跳过前几步，让两轮编译都完成。

### 4. CUDA graph

CUDA graph 只治 ⑥：先正常跑几步，把下发给 GPU 的工作录成一张图，之后每步直接重放，Python 不再参与。对 kernel 效率和通信没有帮助。约束有三条：

- **形状固定**：输入的结构、形状、dtype 每步都一样，所以数据要打包到固定的 token 数。
- **录制区间内 CPU 不能等 GPU**：不能有 `.item()`、`torch.cuda.synchronize()`、依赖数据的分支。Megatron 的 `batch_p2p_comm` 会调 `torch.cuda.synchronize()`，与它冲突。
- **有些并行方式要额外配置**：torchtitan 支持在 PP 下录制，会自动配好调度需要的进程组；EP 只支持设了 `non_blocking_capacity_factor` 的 HybridEP，其他 EP 后端在分发时要和 CPU 同步。

它在 torchtitan 里默认开（`training.disable_accelerator_graphs=False`），在 Megatron 里默认关（`cuda_graph_impl="none"`，可选 `local` / `transformer_engine` / `full_iteration`）。它与 `torch.compile` 互相独立，可以叠加。

> [!WARNING] 重放时 trace 里没有 Python 侧的事件
>
> 重放不执行 Python，`autograd::engine` 和 `aten::` 这些 CPU 事件不再出现。第二章靠它们区分前向与反向的 ③ 和 ⑥ 就分不出来。拆损失时先关掉 CUDA graph 采一份 trace，再打开它比较 step 时间。

## 六、先在 8 卡验证，再外推

### 1. 改一个变量，前后各跑基准

千卡任务要跑几周，配置会被改几十次：加一个重叠开关、换 bucket 大小、开 FP8、调 checkpoint 间隔。不留痕的话，三周后 MFU 从 42% 掉到 38%，没人说得清是哪次改动造成的。三条纪律：

1. **配置进版本控制**：启动脚本、环境变量（`NCCL_*`、`TORCH_NCCL_*`、`CUDA_DEVICE_MAX_CONNECTIONS`）、镜像 tag、框架 commit、模型配置一起提交；每次启动把 `git rev-parse HEAD` 和完整参数打进日志开头（Megatron 打印全部 args，torchtitan 打印 `Trainer.Config`）。torchtitan 的配置本身就是 Python 函数（放在 `torchtitan_recipes/`，用 `--module X --config f` 选），命令行只留 `--override`、`--output-dir`、`--resume-step` 等少数参数：一份配置是可 import、可 diff、可 review 的函数。
2. **每次只改一个变量，前后各跑一段基准**：同一份数据、同一个 seed、至少 100 个稳态 step（跳过 warmup 和 batch 渐增期），记录 step 时间的中位数与 p95、token/s、MFU、`max_memory_allocated`、loss 曲线，存一份 trace。MFU 变化小于 1 个点视为噪声，千卡任务的 step 时间本身有 1–2% 的抖动。
3. **变更留痕**：一张表记日期、改了什么、为什么、前后基准的数字、trace 的位置、谁批准的。[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)的值班手册会引用这张表。

每一次「前后基准」都在 1024 张卡上做太贵。能在 8 卡上量的，先在 8 卡上量。

### 2. 8 卡上跑什么：配置矩阵

在 8 张卡上用 torchtitan 跑 Llama 3 8B，序列长 8192，每个配置 60 步，取第 20 步之后 MFU 与 token/s 的中位数：

| 组 | 变量 | 要量的是 |
|---|---|---|
| 主矩阵 12 组 | TP ∈ {1, 2} × 重计算 ∈ {none, default, full} × CUDA graph ∈ {off, on}，FSDP 填满其余卡 | TP 的通信藏住多少；三种重计算各多算多少；CUDA graph 省掉多少 ⑥ |
| `b2` | micro-batch 从 1 改 2 | ⑥ 是否随 $$b$$ 减半 |
| `asynctp` | TP2 加 `AsyncTensorParallelTransform` | TP 分块重叠能压回多少 ② |
| `offload` | 官方 `llama3_8b_activation_offload()` | 峰值显存降多少，step 时间变不变 |

Table: 8 卡配置矩阵

每组是一个返回 `Trainer.Config` 的函数，核心是先定并行度、再用它构造模型：

```python title="sweep/recipes.py：配置矩阵的核心（节选）"
def _base(tp: int, remat: str, graph: bool, batch: int = 1) -> Trainer.Config:
    cfg = llama3_8b(SEQ_LEN)
    cfg.parallelism = ParallelismConfig(tensor_parallel_degree=tp, data_parallel_shard_degree=NGPU // tp)
    cfg.model = build_model_config("8B", seq_len=SEQ_LEN, parallelism=cfg.parallelism)
    cfg.activation_remat = REMAT[remat]()          # None / DefaultActivationRematConfig / FullActivationRematConfig
    cfg.training.num_tokens_per_microbatch_per_dp_rank = batch * SEQ_LEN
    cfg.training.disable_accelerator_graphs = not graph
    cfg.profiler = Profiler.Config(trace=KinetoTraceProfiler.Config(freq=50, warmup=3, active=1))
    return cfg

def tp2_none_eager():  return _base(2, "none", False)    # 函数名就是配置名，CONFIG=tp2_none_eager
```

### 3. 七项分桶脚本

把第二章的测法写成脚本：读一个或多个 rank 的 trace，在第一个完整的 `ProfilerStep` 区间里做区间的并、差、交运算。核心是下面这几行（区间都已合并成不重叠的列表，单位微秒）：

```python title="mfu_breakdown.py：七项分桶的核心（节选）"
comp_u, p2p_u, coll_u = union(comp), union(p2p), union(coll)        # 计算、SendRecv、集合通信
idle_u = subtract([[t0, t1]], union(comp_u + p2p_u + coll_u))       # GPU 全空
fwd_mm = sum(k["dur"] for k in gemm if phase[id(k)] == "fwd")       # phase：按 correlation id
bwd_mm = sum(k["dur"] for k in gemm if phase[id(k)] == "bwd")       #   找到发射点是否在 autograd 里
attn_rec = sum(k["dur"] for k in attn if phase[id(k)] == "bwd" and is_fwd_kernel(k))

bubble    = total(subtract(p2p_u, comp_u))                          # ① 无计算并行的 SendRecv
comm      = total(subtract(coll_u, union(comp_u + p2p_u)))          # ② 无计算并行的集合通信
recompute = max(0, bwd_mm - 2 * fwd_mm) + attn_rec                  # ③
data_wait = total(intersect(idle_u, loader_u))                      # ④ GPU 全空 ∩ DataLoader
kernel    = total(comp_u) - ideal - recompute                       # ⑤ 余项
cpu       = total(subtract(idle_u, loader_u))                       # ⑥ GPU 全空、不在 DataLoader
wait      = max(r["compute"] for r in other_ranks) - total(comp_u)  # 同一 stage 最慢 rank 多算的
straggler = min(max(0, wait), comm)                                 # ⑦ 从 ② 里扣出来
comm     -= straggler
```

**说明**：

1. **四段拼满一个 step**：计算、SendRecv 独占、集合通信独占、GPU 全空四段正好覆盖整个 step，所以理论时间加七项恒等于 step 时间。这是账目闭合，不是校验；分得对不对，要看 GEMM、注意力、DataLoader 的名字模式对不对得上你的 trace，kernel 名会随 cuBLAS 和 TE 的版本变。
2. **前向反向按发射位置分**：梯度累积、1F1B 里前向反向交替、GPU 落后 CPU 几十毫秒，都不会分错。
3. **重计算只认两种形状**：反向 GEMM 超出前向两倍的部分（全量），反向里的注意力前向 kernel（Megatron selective）。torchtitan 的默认策略只重算逐元素运算，读数接近 0，代价留在 ⑤ 里。
4. **适用条件**：eager 模式（CUDA graph 关）、kernel 带 correlation id、多 rank 时只传同一个 stage 的 rank。脚本用合成 trace 验证过：$$m = 1$$ 与 $$m = 4$$ 的全量重计算、$$m = 4$$ 的选择性重计算、GPU 落后 CPU 15 ms、两个 rank 一快一慢，七项都按构造值读出。

在 8 卡矩阵上应当看到五条**定性**规律（数字随机器而异，这里不给）：

1. `tp2` 的 ② 明显高于 `tp1`：8B 模型的 GEMM 太小，盖不住 TP 通信；`asynctp` 能压回一部分。
2. `full` 的 ③ 接近一份前向 GEMM 的时间；`default` 和 `none` 的 ③ 都接近 0，峰值显存 `default` 更低。
3. `graph` 比同组的 `eager` 快，差值约等于 `eager` 那组的 ⑥。
4. `b2` 让 ⑥ 的占比减半。
5. `offload` 比 `default` 的峰值显存低；step 时间变不变，看拷贝能不能藏在计算后面。

### 4. 外推到 1024 卡

8 卡上量到的东西分两类，搬到 1024 卡的方法不同：

| 8 卡上量到的 | 类型 | 怎么搬到 1024 卡 |
|---|---|---|
| CUDA graph 省掉的 ⑥ 占比 | 比率 | 直接乘到预算的 ⑥ 上 |
| 全量 / 按层重计算多算的比例 | 比率 | 直接用 |
| TP 分块重叠能藏住的比例 | 比率（TP 都在 NVLink 上，与规模无关） | 乘到账本算出的 TP 通信 0.67 s 上 |
| 非 GEMM kernel 占计算的比例 | 比率 | 乘到 70B 的计算时间上 |
| DP、PP 的通信时间 | 绝对量（8 卡全在节点内，1024 卡走网卡） | 用《并行策略全景》的账本按 $$d$$、$$p$$、链路带宽重算 |
| 气泡 | 绝对量 | 按 $$\frac{p-1}{mv}$$ 重算 |
| 峰值显存 | 绝对量 | 按上篇的显存公式重算 |

Table: 8 卡的结论怎样搬到 1024 卡

做完这一步，手上有一份在 8 卡上验证过比率、用账本外推到 1024 卡的预算，和一个能把 eager 模式的 trace 拆成七项的脚本。接手一个千卡任务时，第一天就能说出 MFU 为什么不到预期。

## 七、本文小结

### 1. 要点回顾

- **七项在时间线上的形状**：① 气泡是只有 SendRecv；② 是只有集合通信；③ 是反向里多出前向的 kernel；④ 是 GPU 全空、CPU 在 DataLoader；⑤ 是 kernel 在跑但跑不满；⑥ 是 GPU 全空、CPU 在调度；⑦ 是集合通信远超「字节 ÷ 带宽」，要多 rank 比计算时长。
- **测法**：一份 eager 模式、带形状的 trace 量前六项，同一 stage 的多 rank trace 量第七项；前向反向按 kernel 的发射位置分。
- **缺的 10 个点（构造示例）**：配置错误约 7 个（② 2.9、⑥ 1.6、⑤ 1.4、③ 0.9），硬件约 2 个（⑦），结构 0.6（①），管线 0.4（④）。先修配置错误，再查硬件，最后碰结构。
- **折算**：单项去掉换来的点数加起来不到 10，因为 MFU 是 step 时间的倒数；拆解表按比例分摊。
- **DP 重叠**：bucket 与反向重叠，只在最后一个 micro-batch 发生；交错调度下每个 chunk 各自归约，候选 A 只有 chunk 0 露出约 15 ms 的尾巴。
- **TP 重叠**：GEMM 和通信切块流水，前提是开 SP；小 GEMM 盖不全，经验上藏掉一半到三分之二。
- **重叠没发生**：没开、bucket 太大、多余同步、SM 争抢、CPU 发得晚。
- **融合、FP8、编译、CUDA graph**：融合是无风险的基线；FP8 只快 GEMM，step 时间降 15–19%；torchtitan 只编译小函数，DeepCompile 把 ZeRO 通信编进图；CUDA graph 只治 ⑥，拆损失时要关掉。
- **纪律**：配置进 git；每次只改一个变量，前后各跑 100 步基准加 trace；比率在 8 卡上量，绝对量用账本外推。

### 2. 两篇合起来：从规格到跑满

两篇共同的问题是：**一个 70B 模型要在 1024 张 H100 上训练，配置怎样定，怎样知道它跑得够不够快，不够快又从哪里改？**

1. **先定不能动的边界。** 每卡 80 GB 显存、TP 只能走 NVLink、global batch 给定（上篇[第二章](/thousand-gpu-configuration-deriving-parallelism.html#二输入与三个硬约束)）。
2. **在边界里依次定并行度**：TP 8、PP 4、DP 32、CP 1，每一步的上限由上一步决定（上篇[第三章](/thousand-gpu-configuration-deriving-parallelism.html#三定并行度tp--pp--dp--cp)）。
3. **再定 micro-batch 和重计算。** $$b = 1$$ 时每卡 54.6 GB，放得下，不用重计算（上篇[第四章](/thousand-gpu-configuration-deriving-parallelism.html#四定-micro-batch)、[第五章](/thousand-gpu-configuration-deriving-parallelism.html#五放不下时重计算与-offload)）。
4. **给七项损失各定一个预算。** 相加 3.84 s，留 0.59 s 余量，预期 4.43 s/step，MFU 42%（上篇[第六章](/thousand-gpu-configuration-deriving-parallelism.html#六预期-mfu七项各留多少)）。
5. **跑基准，拿 trace 与预算逐项对照。** 构造的示例里实测 5.81 s，多出的 1.38 s 按七项拆开（[第二章](#二七项各在时间线上什么样)、[第三章](#三拆一次-42--32)）。
6. **从便宜的改起。** 先修配置错误：让通信藏进计算，打开融合、编译和 CUDA graph（[第四章](#四处置一让通信藏进计算)、[第五章](#五处置二融合fp8编译cuda-graph)）；再查慢卡；最后才改结构，也就是回到第 2 步重选并行度。
7. **每个开关先在 8 卡上验证**，再用账本外推到 1024 卡（[第六章](#六先在-8-卡验证再外推)）。

把两篇连起来的是第 4 步的预算。**没有它，32% 只是一个数；有了它，才知道缺了多少、缺在哪一项。**

### 3. 本篇涉及的源码位置

{: style="overflow-wrap:anywhere"}
| 项目 | 路径 | 关键符号 / 内容 |
|---|---|---|
| <span style="white-space:nowrap">Megatron Core 0.21.0</span> | `megatron/core/distributed/distributed_data_parallel.py`、`distributed_data_parallel_config.py` | 默认 bucket 大小；只在第一个 stage 分 bucket<br/>`overlap_grad_reduce` / `overlap_param_gather` / `bucket_size` / `pad_buckets_for_high_nccl_busbw` |
| ^^ | `megatron/core/distributed/param_and_grad_buffer.py` | `_ParamAndGradBucketGroup.finish_param_sync` |
| ^^ | `megatron/core/model_parallel_config.py` | `tp_comm_overlap` / `overlap_p2p_comm` / `batch_p2p_comm` |
| ^^ | `megatron/core/transformer/transformer_config.py` | `cuda_graph_impl`<br/>`num_layers_in_first/last_pipeline_stage`<br/>`fp8` / `fp8_recipe` |
| ^^ | `megatron/core/extensions/transformer_engine.py` | `TELinear` / `TELayerNormColumnParallelLinear` / `TERowParallelLinear` |
| ^^ | `megatron/training/config/common_config.py` | `ProfilingConfig`：`use_pytorch_profiler` / `pytorch_profiler_collect_shapes` / `profile_ranks` |
| <span style="white-space:nowrap">torchtitan v0.5.0</span> | `torchtitan/config/transform/async_tensor_parallel.py` | `AsyncTensorParallelTransform` |
| ^^ | `torchtitan/distributed/local_compile.py`、`accelerator_graph.py` | `LocalCompileConfig` / `local_compile`<br/>CUDA graph 的录制与重放 |
| ^^ | `torchtitan/observability/profiler.py` | `Profiler.Config` / `KinetoTraceProfiler` |
| <span style="white-space:nowrap">DeepSpeed 0.20.4</span> | `deepspeed/compile/` | `init_z3`：两轮 pass<br/>`passes/zero3_compile.py` / `prefetch.py` / `selective_gather.py` |
| <span style="white-space:nowrap">PyTorch v2.16.0</span> | `torch/distributed/pipelining/schedules.py` | `ScheduleInterleaved1F1B` 等：通信作为调度动作 |

Table: 本篇涉及的源码位置

### 4. 配套代码

`ai-learning-labs/large-scale-training/train-ledger/`：`sweep/recipes.py` 是第六章的 8 卡配置矩阵，`mfu_breakdown.py` 是完整的七项分桶脚本（含合成 trace 的测试），`ledger/` 是外推用的显存与通信账本。

配置能算出来，也能跑满了。接下来是怎样跑一个月不倒，第一件事是把 1.27 TB 的状态安全地写到磁盘上，而且不能让 1024 张卡停下来等：

> **一个 405B 模型、6 TB 状态的 checkpoint，同步写要停训练几分钟？异步写代价是什么？故障后剩 15 个节点而不是 16 个，能不能直接加载？**

见[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)。

## 八、自测

1. ④ 数据等待和 ⑥ CPU 发射在时间线上都是 GPU 全空，怎样区分？② 未重叠通信和 ⑦ straggler 呢？

   <details markdown="1"><summary>答案</summary>

   ④ 和 ⑥ 看 CPU 线程当时在做什么：停在 DataLoader 的 `__next__` 是 ④，在 Python / aten 调度是 ⑥。② 和 ⑦ 看集合通信的时长：约等于字节数 ÷ 带宽是 ②；远超它是在等人，要采同一 stage 多个 rank 的 trace，比各自的计算时长，最慢 rank 多算的部分是 ⑦。

   </details>

2. 为什么要按 kernel 的发射位置区分前向和反向，而不是按时间切？

   <details markdown="1"><summary>答案</summary>

   梯度累积和 1F1B 下前向、反向交替进行，一个 step 里没有一个连续的「反向区间」；GPU 又落后 CPU 几十毫秒，kernel 的时间戳不能和 CPU 上反向开始的时刻直接比。用 correlation id 找到发射 kernel 的 `cudaLaunchKernel`，看它是否落在 `autograd::engine::evaluate_function` 里，才分得对。

   </details>

3. 32% 的例子里，单独去掉 ② 换来 2.4 个点，为什么拆解表写 2.9？

   <details markdown="1"><summary>答案</summary>

   MFU 是 step 时间的倒数，先修掉的项换来的点数少，后修的多，单项提升加起来不到 10。拆解表把 10 个点按各项超出的秒数等比分摊：$$0.40 / 1.38 \times 10 \approx 2.9$$。

   </details>

4. 不交错时，DP 的 fp32 reduce-scatter 为什么盖不住？交错之后为什么能盖住？

   <details markdown="1"><summary>答案</summary>

   梯度累积期间不归约，重叠只能发生在最后一个 micro-batch 的反向里，候选 A 约 $$3.0 \times \frac{2}{3 \times 16} \approx 0.125\text{ s}$$，盖不住 0.18 s。交错后每个 chunk 在自己最后一次反向结束后就能归约：chunk 3、2、1 结束时离 step 结束还有 375、250、125 ms，各自 44 ms 的 reduce-scatter 都盖得住，只有 chunk 0 露出约 15 ms。

   </details>

5. TP 分块流水为什么要求开 SP？为什么 wqkv 分块后还露出一点，而 w13 不露？

   <details markdown="1"><summary>答案</summary>

   不开 SP 时 TP 通信是 all-reduce，要等整个 GEMM 算完才能开始，没法切块。开 SP 后是 all-gather 和 reduce-scatter，可以收一块算一块。wqkv 的 GEMM 约 0.22 ms，比 0.26 ms 的 all-gather 还短，每块收比算慢，最后多出约 0.07 ms；w13 的 GEMM 约 1.2 ms，完全盖得住。

   </details>

6. FP8 的 GEMM 峰值是 bf16 的两倍，为什么候选 A 的 step 时间只降 15–19%？

   <details markdown="1"><summary>答案</summary>

   FP8 只快 GEMM，GEMM 时间约 2.16 s，量化、缩放有开销，实际只省 30–40%，即 0.65–0.86 s。注意力、其他 kernel、通信、气泡、CPU 发射都不变，4.43 s 降到 3.6–3.8 s。

   </details>

7. 拆损失采 trace 时为什么要关掉 CUDA graph？CUDA graph 治哪一项？

   <details markdown="1"><summary>答案</summary>

   重放不执行 Python，trace 里没有 `autograd::engine` 和 `aten::` 事件，按发射位置分前向反向的 ③、以及靠 CPU 线程状态判断的 ⑥ 都量不出来。CUDA graph 只治 ⑥ CPU 发射：拆损失时先关掉它采 trace，再打开比 step 时间。

   </details>

[^q0]: ① 气泡：计算 stream 空、只有 SendRecv；② 未重叠通信：只有集合通信；③ 重计算：反向里多出前向的 kernel；④ 数据等待：GPU 全空、CPU 在 DataLoader；⑤ kernel 效率：kernel 在跑但跑不满；⑥ CPU 发射：GPU 全空、CPU 在调度；⑦ straggler：集合通信远超「字节 ÷ 带宽」，要多 rank 比计算时长。详见[第二章](#二七项各在时间线上什么样)。
[^q1]: 构造示例里多出的 1.38 s：② 0.40、⑦ 0.31、⑥ 0.22、⑤ 0.20、③ 0.12、① 0.08、④ 0.05，按比例折成 2.9、2.2、1.6、1.4、0.9、0.6、0.4 个点。配置错误（②③⑤⑥）约 7 个点先修，硬件（⑦）约 2 个点隔离，最后才碰结构。详见[第三章](#三拆一次-42--32)。
[^q2]: DP：bucket 的 reduce-scatter 与反向重叠、all-gather 与下一个前向重叠，只在最后一个 micro-batch 发生；交错调度下每个 chunk 各自归约，候选 A 只露出约 15 ms。TP：GEMM 和通信切块流水，前提是开 SP。PP：isend / irecv。开关打开不等于重叠发生，要在 trace 上确认。详见[第四章](#四处置一让通信藏进计算)。
[^q3]: 融合治非 GEMM kernel 和 CPU 发射，无风险；FP8 只快 GEMM，step 时间降 15–19%；torch.compile 减少逐元素 kernel，torchtitan 只编译小函数；CUDA graph 只治 CPU 发射。详见[第五章](#五处置二融合fp8编译cuda-graph)。
[^q4]: 每次只改一个变量、前后各跑 100 步基准加 trace；在 8 卡上跑 TP × 重计算 × CUDA graph 的矩阵，用分桶脚本量出比率；比率直接搬到 1024 卡，DP、PP 通信和气泡等绝对量用账本重算。详见[第六章](#六先在-8-卡验证再外推)。
