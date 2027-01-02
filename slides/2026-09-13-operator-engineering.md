---
layout: slides
title: "算子工程：从一个 kernel 到算子库生态"
subtitle: "系列精华 · 正文每篇一页：推理与训练一步的算子来源、四层与六条判据，正确、性能、交付三套持续的保证，再加一个算子选择层的设计主张"
permalink: /slides/operator-engineering.html
series: operator-engineering
date: 2026-09-13 23:30:00 +0800
author: arganzheng
description: "《算子工程》系列的分享用幻灯片：推理与训练一步的算子来源、契约统一实现分离、四层与六条判据、数值契约与一致性四级、调优配置与性能门禁、依赖与 ABI、准入与生命周期、算子在库之间的流动、多硬件生态的兼容、一个理想的算子选择层的设计主张。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> **契约只写一份、由框架持有**；实现按负载和硬件分开、按判据放进不同的库；正确、性能、交付各有一套持续的保证。

| vLLM v0.35.0 里的现象 | 数 |
|---|---|
| 同一个 RMSNorm 在 H100 上的跑法 | 三种：编译器生成、vLLM 手写、融进 FlashInfer |
| 4 bit 权重的线性层在 CUDA 上的候选 | 7 个，按性能排序 |
| `fused_moe/configs/` 下按 GPU 型号调好的 JSON | 369 个 |
| 钉的 FlashInfer 版本 | vLLM 0.7.6.post1，SGLang 0.7.7 |

<aside class="notes" markdown="1">
总纲：/operator-engineering-from-kernel-to-library-ecosystem.html。
已有系列回答「一个算子怎么做出来」，本系列回答「几百个算子作为一个整体怎么组织、怎么管」。前置是《算子开发》系列：它把一个算子拆成一份契约、多个实现和一层选择，讲实现路线、多实现的选择与回退、运行与排障，本讲义直接用这些词。
训练那边：Megatron-LM 的优化器在 Transformer Engine、Apex、PyTorch 三个库之间回退。
基线：vLLM v0.35.0、PyTorch v2.14.0、torchtitan v0.5.0、Megatron-LM core_v0.21.0、TE v2.22.0、SGLang v1.0.1、FlashInfer 0.7.6.post1，硬件默认 H100 SXM。讲历史的例子保留当时的版本。
</aside>

---

## 主线：作用范围从小到大

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 170}}}%%
%% 图：本系列主线：有哪些算子、放在哪、怎样管住、换硬件会怎样
flowchart LR
    PRE["前置<br/>《算子开发》"]
    subgraph P1["一、两类负载"]
        direction TB
        N01["01 推理侧"] --> N03["03 训推对比"]
        N02["02 训练侧"] --> N03
    end
    subgraph P2["二、放在哪、归谁"]
        direction TB
        N04["04 分层与归属"] --> N05["05 放置判据"] --> N06["06 库之间的流动"]
    end
    subgraph P3["三、怎样一直管住"]
        direction TB
        N07["07 · 08 · 09<br/>正确、性能、交付"] --> N10["10 准入与生命周期"]
    end
    subgraph P4["四、硬件与设计"]
        direction TB
        N11["11 多硬件生态"] --> N12["12 理想的选择层（主张）"]
    end
    PRE --> P1 --> P2 --> P3 --> P4
    classDef pre fill:#f5f5f5,stroke:#616161,stroke-dasharray: 4 3;
    classDef two fill:#e3f2fd,stroke:#1565c0;
    classDef gov fill:#fff8e1,stroke:#f9a825;
    classDef keep fill:#fce4ec,stroke:#c2185b;
    classDef eco fill:#e8f5e9,stroke:#2e7d32;
    class PRE pre;
    class N01,N02,N03 two;
    class N04,N05,N06 gov;
    class N07,N10 keep;
    class N11,N12 eco;
```

<aside class="notes" markdown="1">
07《数值契约与训推一致》、08《调优配置与性能回归》、09《依赖、构建与交付》是三类持续保证（正确、性能、交付），并列后汇入 10。
词汇来自前置的《算子开发》（契约、实现、注册、分发、参考语义、容忍度，实现路线与融合办法，多个实现的选择与回退）；第一部分建立事实（锚点场景里每个算子的真实来源与契约）；第二部分是连着的三问：现在在哪一层、应该在哪一层、怎样搬；第三部分讲正确、性能、交付三类持续保证（由不同的人负责、按不同节奏变化），准入与生命周期把关口串起来；第四部分看换一种硬件会怎样，最后一篇从这些现状提出设计主张（该统一什么、该分开什么），和前面各篇的源码事实分开讲。
01、02 只讲一步里有哪些算子、各从哪来、多出哪几类要求；每一类怎样实现在《算子开发》里。
</aside>

---

## 和算子有关的东西各活多久

| 活多久 | 东西 |
|---|---|
| 一步之内 | 保存给反向的张量、RMSNorm 的 `rstd` |
| 跨步，到请求结束 | KV cache |
| 跨迭代，随 checkpoint 跨任务 | FP8 的 scale 与 amax 历史、优化器的矩 |
| 进程 | 算子注册表、选择结果、CUDA Graph |
| 跨进程、跨版本 | 编译产物、JIT kernel、wheel、调优配置 |
| 永久 | 参考实现、容忍度、测试用例 |

**治理管的是活得比进程长的那几行，调优配置最危险**

<aside class="notes" markdown="1">
总纲「一步跑起来时，和算子有关的东西各活多久」。
三条结论：训练状态要从前向留到反向、FP8 scale 跨迭代；推理不留给反向，但 KV cache 跨步——这是两类契约分叉的一个来源。
选择结果会被固化：开编译时选中的实现进编译缓存（vLLM 的缓存键含各项配置、环境变量与 IR 算子实现源文件的哈希），CUDA Graph 把 kernel 和参数录进图。
调优配置：kernel 改了，旧配置不报错，只会悄悄变慢（94 个文件带的 `triton_version` 加载时被丢掉）。
</aside>

---

## 01 · 推理侧算子

**prefill 与 decode 是同一组调用，差在形状**

![down_proj（K = 14336，N = 4096，bf16）在 H100 屋顶模型上的位置](/img/in-post/inference-side-operators-roofline.svg){: style="max-height: 400px"}

- 算术强度 $$1 / (\frac{1}{M} + \frac{1}{K} + \frac{1}{N})$$：decode batch 64 是 62.7，prefill 8192 token 是 2294，拐点 295

<aside class="notes" markdown="1">
原文 /inference-side-operators.html。这一篇只讲一步推理里有哪些算子、各从哪来、多出哪五类契约；每一类算子怎样实现、怎样接进引擎，在《算子开发》对应的文章里。
算子（operator / op）有名称、输入输出约定和语义。图节点是一次调用，GPU kernel 是设备上实际执行的函数。一次调用可以对应一个或多个 kernel，多个调用也可以融合成一个 kernel。
能用同一个调用：vLLM 在 H100 上对未量化线性层一律 `F.linear`，按形状挑 kernel 是 cuBLAS 内部的事，所以两种形状最后跑到的 GPU kernel 可能不同；B200 上个位数 token 的小批会换成 vLLM 自己的 skinny GEMM。唯一不同的选择是 CUDA Graph：纯 decode 补齐后录整图，含 prefill 的 batch 默认分段捕获，超过最大捕获大小 512 不用图。
读一遍 15.0 GB 权重至少 4.48 ms；越过拐点要 M 在 319 到 345 之间。
默认配置下一步推理的 kernel 来自五处：cuBLAS、Inductor 生成的 Triton、vLLM 自己的 kernel、vLLM 维护的 FlashAttention 分支、FlashInfer。
</aside>

<!-- v -->

### 推理多出的五类契约

| 契约 | 为了什么 | 训练要不要 |
|---|---|---|
| 预分配输出 | 调用者决定输出放在哪，重放时地址不变 | 不要 |
| 跨步状态（原地写 KV cache） | 不重算已处理 token 的 K、V | 不要 |
| 低比特权重格式 | 带宽受限的 decode 上少读字节 | 不要 |
| 采样 | 「对」按分布定义 | 不要 |
| 可被 CUDA Graph 捕获 | 省掉 decode 每步三百多次 kernel 启动 | 也要，推理多出补齐和分段 |

<aside class="notes" markdown="1">
原文 /inference-side-operators.html 第六章。五类契约都不在算子的数学语义里，来自推理的三个特点：权重只读、状态跨步保留、每步很小而步数很多。
跨步状态：KV 写入用 `slot_mapping`，读取用 `block_table`；slot 号 = 块号 × block_size（默认 64）+ 块内偏移，补齐行写 -1，`reshape_and_cache_flash` 见 -1 跳过。逐个 token 的算法在《算子开发》的 /attention-backends-layout-write-and-read.html。
低比特：组大小 128 的 4 bit 权重每个摊 4.125 bit，15.0 GB → 3.87 GB，读权重下限 1.15 ms。显存里的权重格式属于选中的 kernel：H100 上 GPTQ 4 bit、组 128、bf16 激活选 Machete（CutlassW4A8 要 FP8 激活，被拒），加载后重排权重。量化与打包在 /low-bit-linear-layer-operators.html。
CUDA Graph：默认按 51 个 token 数捕获，最大 512；50 个请求的 decode 步补齐到 56。
两卡 all-reduce：decode 512 KiB、8K prefill 64 MiB，一步 65 次；融合 pass 启用且编译区间上界不超过 8192 token（64 MiB）时，匹配点走 FlashInfer 的 `allreduce_fusion`；不开编译时 FlashInfer 单独的 all-reduce 上限也是 64 MiB，两步都走它；四卡时逐个问：FlashInfer（不超过 2 MiB）→ vLLM custom（小于 8 MiB）→ PyTorch 对称内存（不超过 32 MiB）→ NCCL。
误区：「logits 对每个 token 都算」——只对每个请求的最后一个 token 算。
</aside>

<!-- v -->

### 一层 10 个算子：两种运行方式与图的切口

![一层 decoder 的 10 个算子在两种运行方式下的 kernel 与编译图的切分（vLLM v0.35.0，H100）](/img/in-post/inference-side-operators-compile-pieces.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /inference-side-operators.html 二.3。左列是逻辑数据流：先投影并切出 Q/K/V，再对 Q/K 做 RoPE，不是 kernel 时间线。投影、KV 写入、attention 两条路径相同；归一化、RoPE、激活不开编译是 vLLM 的 `_C` kernel，开编译由 Inductor 生成。FlashInfer 采样与 FlashAttention 后端独立选择。
</aside>

<!-- v -->

### decode 攒 batch：读权重的 4.48 ms 摊给更多 token

![一步全部投影的时间下限随 M 的变化（Llama 3 8B，bf16，H100）](/img/in-post/inference-side-operators-batch-bound.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /inference-side-operators.html 三.4。读 15.0 GB 权重 4.48 ms，与 M 无关；计算 2 × 7.50 B × M ÷ 989 TFLOPS。两线交于 M ≈ 295，正是 H100 的拐点。M = 64 与 128 下限都是 4.48 ms，每 token 从 70 µs 降到 35 µs；M = 512 变成 7.77 ms。
decode 还要读 KV：64 个请求各 2048 token 时 17.2 GB，比读权重的 15.0 GB 还多，单这一项至少 5.1 ms；各 4096 时 34.4 GB，加上权重的下限是 14.74 ms。
误区：「decode 加大 batch 会更慢」——带宽受限时读权重的下限不变，batch 64 → 128 吞吐接近翻倍。
</aside>

<!-- v -->

### 一次 varlen 调用算完 decode 与 prefill

![一次 flash_attn_varlen_func 怎样同时算 decode 与 prefill 请求（混合 batch 示例）](/img/in-post/inference-side-operators-varlen.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /inference-side-operators.html 四.2。query 首尾相接，`cu_seqlens_q` = [0, 1, 7, 8] 标出 A、D、B 的行；A、B 是 decode 请求，D 是刚进来的 6 token 请求，各自的 KV 按 `block_table` 去分页缓存里读。D 是因果掩码下三角，decode 请求 Q 长 1。decode attention 的算术强度 = 2048 FLOP ÷ 512 B = 4，与 batch 无关。
各后端的做法与 KV cache 布局在《算子开发》的 /attention-backends-layout-write-and-read.html。
</aside>

<!-- v -->

### 选哪个 attention 后端

**候选表按 GPU 换顺序，第一个合格的胜出**

![Llama 3 8B 在 H100 与 B200 上选到哪个 attention 后端](/img/in-post/inference-side-operators-backend-pick.svg){: style="max-height: 320px"}

<aside class="notes" markdown="1">
候选表只画前三项。每个后端检查 head 维度、KV 数据类型、compute capability；指定了 `--attention-backend` 时只检查那一个，不合格就报错。
</aside>

---

## 02 · 训练侧算子

**训练算子多出来的都是状态：保存的张量、RNG、矩、FP8 scale**

![两个数走完一步训练：前向、反向、优化器各读写什么](/img/in-post/training-side-operators-one-step.svg){: style="max-height: 400px"}

- 绿色两格：前向算出的 `h` 就是 `w` 的梯度，得有人替反向留着；橙色的两个矩留到下一步

<aside class="notes" markdown="1">
原文 /training-side-operators.html。主线用 PyTorch 原生的写法（torchtitan v0.5.0，bf16），最后换成 Megatron-LM + TE 看哪几行变了；大规模预训练里更常见的是后者。例子是 Llama 3 8B、seq 8192。
torchtitan 的默认路径上没有自己写的 kernel：归一化是 `_fused_rms_norm`，attention 是 `varlen_attn`（先试 cuDNN，再试 FlashAttention），激活由编译器融合，优化器是 fused AdamW，矩阵乘和通信落到 cuBLAS 与 NCCL。
怎样写反向、怎样写融合优化器、FP8 的 scale 怎样定，在《算子开发》的 /operators-with-backward.html、/fused-optimizer-operators.html、/low-precision-training-operators.html。
</aside>

<!-- v -->

### 训练侧多出的五类要求，按活多久排

| 多出来的东西 | Llama 3 8B 一层里的例子 | 活多久 |
|---|---|---|
| 反向算子与求导规则 | `_fused_rms_norm_backward` | 写在代码里，跨版本 |
| 为反向保存的张量 | `silu` 的输入、RMSNorm 的输入与 `rstd` | 本步前向到反向 |
| 随机数状态 | CPU 与 CUDA 的 RNG 状态 | 本步前向到重算 |
| 优化器状态 | AdamW 的两个矩 | 整个训练，进 checkpoint |
| FP8 缩放状态（TE） | TE 线性层的 `scale`、`amax_history` | 跨迭代，进 checkpoint |

<aside class="notes" markdown="1">
原文 /training-side-operators.html 第一章的表，第三到第七章各讲一行，前四行是 PyTorch 原生也有的，最后一行只在用 TE 做 FP8 训练时有。
重计算要求被重算的一段能重放：Megatron-LM 的随机算子必须从 RNG tracker 取随机数，自建生成器的算子不会被恢复；TE 在第一遍前向时把 `amax_history` 和 `scale` 各复制一份，重算时换回，所以 Megatron-LM 打开 FP8 时改用 TE 的 `checkpoint`。不恢复的后果是静默出错。
FP8 缩放状态每层约 80 KiB，32 层约 2.5 MiB；它不是参数也不是 buffer，经 `get_extra_state` 以 `_extra_state` 为键进 checkpoint。
</aside>

<!-- v -->

### autograd 图：前向时建、存，反向时走、放

![s = silu(y1) * y2 前向时建出的 autograd 图](/img/in-post/training-side-operators-autograd-graph.svg){: style="max-height: 440px"}

**求导规则引用了什么，节点就保存什么**

<aside class="notes" markdown="1">
这张图的例子在《算子开发》的《带反向的算子》里（/operators-with-backward.html 第三章）：y1 = [1, -2]，y2 = [2, 0.5]，`MulBackward0` 存 h 与 y2，`SiluBackward0` 存 y1；y1.grad = [1.8553, -0.0454]。
《训练侧算子》第三章：`derivatives.yaml` 有 688 条规则；`_fused_rms_norm` 为反向多返回一个 32 KiB 的 `rstd`。ATen 算子靠 `derivatives.yaml` 的求导规则，保存什么由代码生成器决定；自定义算子用 `torch.autograd.Function` 手写反向，保存什么由作者决定、可以换格式，代价是反向的正确性由框架自己保证，要靠 float64 小形状上的 `gradcheck` 查。
保存不复制，保存后原地修改会在反向取用时被版本号检查拦下。
</aside>

<!-- v -->

### 保存的激活：前向堆到 32 层，反向一层层放

![torchtitan 一步训练中 SwiGLU 一段为反向保存的字节数](/img/in-post/training-side-operators-titan-memory.svg){: style="max-height: 420px"}

**峰值在前向刚结束时：逐算子 21 GiB，编译这一段后 14 GiB**

<aside class="notes" markdown="1">
原文 /training-side-operators.html 第四章。逐算子执行一层存三个 [8192, 14336] 的 bf16：`gate`、`silu(gate)`、`up`，共 672 MiB。torchtitan 默认编译这一段，`silu(gate)` 改在反向里重算，剩 448 MiB。
省法只有三类：不存、用时重算；搬到 CPU；换成低精度副本。搬到 CPU 走 PCIe，32 层 235 ms，前向的投影 GEMM 只有约 116 ms，藏不进去；换格式要自己写反向，见 Megatron-LM 那一页。
</aside>

<!-- v -->

### torchtitan 的重计算：按区域决定存还是重算

![torchtitan 默认重计算配置对 Llama 3 8B 一层中每段计算的决定](/img/in-post/training-side-operators-remat-regions.svg){: style="max-height: 400px"}

**GEMM 和 attention 都存，其余重算：一层约 736 MiB，一次 GEMM 都不多算**

<aside class="notes" markdown="1">
原文 /training-side-operators.html 第五章。模型代码把四个线性层的 GEMM 和一次 attention 各声明成一个区域，配置写哪些区域存；不在区域里的 RMSNorm、RoPE、SwiGLU 一律重算。四档（按规则推算，没有实测）：不重算约 1088 MiB；默认约 736 MiB，32 层约 23 GiB；再重算 w13 约 288 MiB，多算约 18%；整层重算 64 MiB，多算约 33%。
micro-batch 加到 4 条序列：默认 98.8 + 16.1 = 114.9 GB，80 GB 放不下；再重算 w13 是 54.8 GB；整层重算 24.7 GB。
不恢复 RNG 的反例在《算子开发》的 /operators-with-backward.html 第八章：checkpoint 一段 dropout，不恢复时掩码换了一批，梯度从 [0, 32, 72, 0, 200, 288] 变成 [8, 0, 0, 0, 200, 0]，程序正常结束。
</aside>

<!-- v -->

### 参数为什么用 float32 存

![bf16 在 1.0 附近的可表示数与一次 -0.0003 的更新](/img/in-post/training-side-operators-bf16-update.svg){: style="max-height: 300px"}

**Adam 更新约等于学习率，bf16 在 1.0 附近一格 0.0078**

<aside class="notes" markdown="1">
原文 /training-side-operators.html 第六章。第一步偏差修正后更新量就是学习率；bf16 的 1.0 减 0.0003 连续 100 次仍是 1.0，float32 是 0.9700。每卡模型状态 16 字节 / 参数（参数、梯度各 4 字节，两个矩 8 字节），torchtitan 8 卡约 16.1 GB。for-loop 实现每步启动 8 × 195 = 1560 次 kernel、读写约 80 GB，fused 约 28 GB。
Megatron 示例 `--grad-reduce-in-bf16`：16 个 micro-batch 在 bf16 里累加，误差 0.53%（float32 缓冲区 7.7e-8）。
`_extra_state` 加载时的检查（TE v2.22.0 默认拒绝 pickle、空的 `_extra_state` 被静默跳过）在《算子开发》的 /low-precision-training-operators.html。
</aside>

<!-- v -->

### Megatron-LM：bf16 参数旁边另存一份 float32

![bf16 参数旁边的 float32 副本：小更新在副本里攒够了，bf16 才动一格](/img/in-post/training-side-operators-main-param.svg){: style="max-height: 440px"}

**torchtitan 把 float32 放在模型里，Megatron-LM 放在优化器里**

<aside class="notes" markdown="1">
原文 /training-side-operators.html 七.5。模型参数是 bf16，分布式优化器给自己负责的那一片另存一份 float32 副本 `main_param`，每步在副本上更新，再拷回 bf16。前 13 步拷回仍是 1.0；第 14 步副本到 1.0042，越过中点 1.00390625，bf16 才跳到 1.0078125。没有副本，每步都从 1.0 加起，永远舍回 1.0。
</aside>

<!-- v -->

### 换成 Megatron-LM + TE，哪几行变了

| | torchtitan | Megatron-LM + TE |
|---|---|---|
| 归一化 + 投影 | `_fused_rms_norm`、cuBLAS | `TELayerNormColumnParallelLinear` |
| attention | `varlen_attn`（cuDNN 或 FlashAttention） | TE 的三后端之一 |
| SwiGLU、交叉熵 | 编译器融合 | Megatron 自己的融合算子 |
| 重计算 | 按区域决定 | 按模块切 |
| 优化器 | fused AdamW，28 B / 参数 | TE → Apex → PyTorch（foreach 80 B） |
| FP8 状态 | 无（bf16） | 每个线性层的 `scale`、`amax_history` |

<aside class="notes" markdown="1">
原文 /training-side-operators.html 第七章。
torchtitan 几乎全部用框架与编译器层；Megatron-LM 把归一化加投影、attention 交给 TE。两边通信都经 `torch.distributed` 调 NCCL。
优化器退到 PyTorch 时 `--use-precision-aware-optimizer` 抛 `RuntimeError`；同时打开 `optimizer_cpu_offload` 时例外，那时用的是 Megatron-LM 自己的优化器。
TE delayed scaling 的状态每个线性层前向 [1024, 3]、反向 [1024, 2]，经 `get_extra_state` 进 checkpoint；丢了它，恢复后第一步用 scale 1。
同一份保存的张量三种省法：换格式（FP8）、换位置（CPU 卸载）、不存（重计算）；Megatron 不允许卸载与重计算同时打开。
</aside>

<!-- v -->

### Megatron-LM 的 SwiGLU：自己写反向，换来保存格式

![Megatron TritonSwiGLUFunction 打开 fp8_input_store 时 ctx 保存的张量与反向的取用](/img/in-post/training-side-operators-swiglu-ctx.svg){: style="max-height: 420px"}

**一层：逐算子 672 MiB，只存输入 448 MiB，再存成 FP8 是 224 MiB**

<aside class="notes" markdown="1">
原文 /training-side-operators.html 七.3。只存输入 `y` 一个张量，silu 在反向里重算；打开 `fp8_input_store` 再减半，32 层 21 / 14 / 7 GiB。
FP8 保存的代价：转换不带 scale，绝对值超过 448 饱和、很小的值变 0，梯度带误差（前向输出不受影响）；前向多一次约 0.21 ms 的转换。装了 Triton 时反向 kernel 直接读 FP8 副本；没装时退回 `SwiGLUFunction`，反向要先转回 bf16，临时多出 448 MiB；装了 Triton 就没有这一笔。
反向的正确性由框架自己保证，要靠 float64 小形状上的 `gradcheck` 查。
</aside>

<!-- v -->

### 常见误区

- 「Megatron 的 SwiGLU 没装 Triton 时用 `torch.compile` 生成，所以属于框架层」——定义由 Megatron 维护、随它发版，属于引擎专属层
- 「FP8 保存只省显存、没有代价」——没有 scale，饱和与下溢会进梯度
- 「参数用 bf16 存就够了」——约 0.0003 的 Adam 更新在 1.0 附近被舍入掉，参数不动
- 「重计算不恢复 RNG 只是有点噪声」——掩码换了，梯度对应另一个网络，不报错

---

## 03 · 训练算子与推理算子的对比

**分叉有两个根源：要不要反向；M 多大、变不变**

![同一行 SwiGLU：前向的数相同，训练多留一份输入、多算一遍梯度](/img/in-post/training-vs-inference-operators-swiglu-two-sides.svg){: style="max-height: 420px"}

- 契约统一、实现分离：参考语义只有一份，kernel 大多是两套

<aside class="notes" markdown="1">
原文 /training-vs-inference-operators.html。
共享：同一套 schema（2585 条定义，训练多出 209 条带 `backward` 的定义和 688 条求导规则）、参考实现、`F.linear` → cuBLAS、FlashAttention 一族与 FlexAttention、NCCL。
同一个 SwiGLU：Megatron 返回新张量、存 448 MiB；vLLM 的 `silu_and_mul(Tensor! result, Tensor input) -> ()` 由调用者分配输出、什么都不存。
玩具行 gate = [1, −2]，up = [2, 0.5]，两边前向都得 [1.4621, −0.1192]；训练还要留着 4 个输入数，反向时算出 4 个梯度。
</aside>

<!-- v -->

### prefill 说明这是两个根源

| | 训练 | prefill | decode |
|---|---|---|---|
| 要不要反向 | 要 | 不要 | 不要 |
| M | 8192 | 8192 | 64 |
| RMSNorm 的签名 | 返回两个新张量 | 原地改写 | 原地改写 |
| 一次 RMSNorm 为反向保存 | 64 MiB + 32 KiB | 0 | 0 |
| `gate_up` 的 GEMM 次数 | 3 | 1 | 1 |
| 算术强度（FLOP/B） | 2493 | 2493 | 62.9 |

**签名和保存跟着反向走，瓶颈跟着 M 走**

<aside class="notes" markdown="1">
原文 /training-vs-inference-operators.html 二.4，签名一行指不开编译。prefill 的 M 和训练一样大，却没有反向：签名、保存、GEMM 次数和 decode 相同，瓶颈和训练相同。
由这两个根源推不出的有三样：KV cache 与分页、采样，它们来自逐个 token 生成；库来源，是各家的分层选择。
</aside>

<!-- v -->

### 瓶颈相反：屋顶模型上的位置

![H100 屋顶模型上训练与 decode 的主要算子](/img/in-post/training-vs-inference-operators-roofline.svg){: style="max-height: 440px"}

**gate_up 的交叉点在 M ≈ 322；RMSNorm 两边都在最左下角**

<aside class="notes" markdown="1">
算术强度 = 1 / (1/M + 1/K + 1/N)。dgrad、wgrad 与前向同样三个维度，算术强度都是 2493，一层投影是前向的 3 倍计算量；wgrad 沿 8192 个 token 求和，只有训练有。
4 bit 权重把交叉点降到约 81。
训练靠 FP8 Tensor Core 提算力、靠融合 / FP8 保存 / 重计算省显存；decode 靠低比特少读字节，靠攒 batch、CUDA Graph、split-KV。
</aside>

<!-- v -->

### 同一个 RMSNorm 的账

| | 训练（M = 8192） | decode（M = 64） |
|---|---|---|
| 契约 | 返回输出和 `rstd` | `Tensor!` 原地改写，`-> ()` |
| 一步的 kernel | 前向 65 + 残差 64，反向 130 | 65 |
| 为反向保存 | 约 4.06 GiB | 0 |
| 一次前向访存 | 128 MiB，≥ 40 µs | 2 MiB，≥ 0.63 µs |
| 线程块 | 固定，与 M 无关 | 带残差的 64 次：token < 256 用 1024，否则 256 |

<aside class="notes" markdown="1">
65 次调用 = 32 层 × 2 + 最后一次。训练每次存 input 64 MiB + rstd 32 KiB；反向 2 个 kernel（dx、沿 8192 行求和的 dweight）。访存一行差 64 倍：M 差 128 倍，decode 那一次还并进了加残差，每行多读写一倍；其余来自要不要反向和 M 变不变。
坑：权重与输入类型不一致时 PyTorch 打印 Mismatch dtype ... Cannot dispatch to fused implementation，退回 8 次 ATen 调用的组合实现。
65 个请求补齐到 72 行；RMSNorm 一行一行独立，补齐行无害，KV 写入靠 slot_mapping = −1 跳过。
</aside>

<!-- v -->

### CUDA Graph 与确定性

| | 训练 | decode |
|---|---|---|
| CUDA Graph | torchtitan 一次更新的前向 + 反向录一张，形状不许变 | 按 51 个 token 数各录一张并补齐 |
| 确定性 | 两次运行相同，难在反向 | 批不变，难在 split-K、split-KV、随 token 数变的线程块 |

<aside class="notes" markdown="1">
浮点加法不满足结合律：bf16 的 [256, 1, 1, 1] 三种顺序得 256、258、260。vLLM 的批不变模式把 fused_add_rms_norm 的线程块固定为 1024、split-KV 段数固定为 1。
误区：「训练和推理的算子是两套，应该各管各的」——契约也分两套，训推不一致就没有基准可比；「kernel 只留一套最省事」——瓶颈相反，一套两边都不最优。
训推不一致的玩具：RMSNorm 第三个元素，PyTorch kernel 舍入一次得 1.8671875，vLLM 的参考实现舍入两次得 1.859375，差一格。
</aside>

<!-- v -->

### 两边录下的 CUDA Graph

![两边录下的 CUDA Graph：一张整步的大图，对 51 张只有前向的小图](/img/in-post/training-vs-inference-operators-graphs.svg){: style="max-height: 440px"}

**训练的形状不变，录一张；推理每步都变，录一组并补齐**

<aside class="notes" markdown="1">
原文 /training-vs-inference-operators.html 第四章。torchtitan v0.5.0 默认就录，图里是一次参数更新的全部前向和反向，输入形状一变就抛 `ValueError`。vLLM 按 51 个 token 数各录一张只有前向的图，最大 512，每步补齐到最近的一档。
</aside>

<!-- v -->

### 同一份权重，摊给多少行

**训练读一遍权重算 8192 行，decode 只算 64 行**

![同一个 gate_up GEMM 在训练与 decode 时搬多少字节](/img/in-post/training-vs-inference-operators-gemm-bytes.svg){: style="max-height: 330px"}

<aside class="notes" markdown="1">
训练共 736 MiB，算术强度 2493；decode 共 228 MiB，其中 224 MiB 是权重，算术强度 62.9。H100 的拐点是 295。
</aside>

---

## 04 · 算子库的分层与归属

**四层按作用范围分，与工具链正交；承诺签在算子契约这一层**

![四层算子库与正交的工具链](/img/in-post/operator-library-layering-and-ownership-four-layers.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /operator-library-layering-and-ownership.html。
四层：硬件厂商库（cuBLAS、cuDNN、NCCL）、独立领域库（FlashInfer、FlashAttention、DeepGEMM、TE）、框架与编译器（ATen、SDPA、FlexAttention、Inductor）、引擎专属（vLLM `csrc`、SGLang kernel 包、Megatron-LM `fusions`）。
分层看 kernel 的接口由谁定义、给多大范围用，不看技术栈，也不看编在哪个 wheel（那只决定修复怎样到用户）；依赖只指向作用范围更大的层。
性能承诺写在契约层、由框架持有：schema、参考实现、容忍度、真实形状集合，加指定硬件、性能基线与退化阈值，自动验收。
</aside>

<!-- v -->

### 发版节奏与钉版本

![2026 年 9 月到 12 月各库的发版时间线与钉版本关系](/img/in-post/operator-library-layering-and-ownership-release-timeline.svg){: style="max-height: 420px"}

- NCCL 约 14 周、PyTorch 约 8 周、TE 约 4 周、引擎 2 周出头、FlashInfer 约 1.5 周；NCCL 2.30.7 发布 149 天后才第一次随 vLLM 到用户手里

<aside class="notes" markdown="1">
NCCL 2.30.7（2026-06-04）经 PyTorch 2.14.0（隔 84 天）、vLLM v0.33.0（再隔 65 天）；v0.35.0 仍是这一版，已发布 186 天。
归属按调用点和配置说：同一个 RMSNorm，TP=2 时，融合 pass 启用且编译区间上界不超过融合上限，匹配点才走 FlashInfer；未融合时由 Inductor 生成，`--enforce-eager` 是 vLLM 自己的 kernel。
层间契约四种形式：精确 wheel 版本、版本范围加运行时探测、C ABI（pynccl）、算子 schema 与 Python API。Megatron-LM 142 处 `is_te_min_version`。
`bench_ir_ops.py` 把登记的各实现放在 189 组形状上计时、算相对 native 的倍数，但不规定硬件、没有阈值、不进 CI，还不是承诺。验收流程：CI 触发 → 固定硬件 → 按 tolerances.py 比数值 → 189 组形状计时 → 与基线比，超阈值打回；现在只有中间两步。
</aside>

<!-- v -->

### 修复到达用户的天数

**每往下一层，等待叠加一段：23、38、127、309 天**

![一个修复合入不同的层之后，最晚多少天随 vLLM 到达用户](/img/in-post/operator-library-layering-and-ownership-arrival-delay.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /operator-library-layering-and-ownership.html 四.3。
发版间隔取最近几次里最长的，钉版本延迟 FlashInfer 取八版里最长的、另两段各只算了一次：vLLM 23、FlashInfer 20 + 18、PyTorch 62 + 65、NCCL 118 + 126 + 65 天。
</aside>

<!-- v -->

### 修复与止血：到达用户的时间不同

![TP=2 的 RMSNorm 出错时，止血与修复各自到达用户的时间](/img/in-post/operator-library-layering-and-ownership-fix-vs-stopgap.svg){: style="max-height: 420px"}

**修复写在出错的那一层，止血写在离用户最近的那一层**

<aside class="notes" markdown="1">
例子：vLLM v0.35.0、TP=2，RMSNorm 走 FlashInfer 的 allreduce_fusion 时输出不对，要求两周内修好。
部署者当天用 `-cc '{"pass_config": {"fuse_allreduce_rms": false}}'` 关 pass：用户给的值优先于 -O2 默认值。vLLM 下一版（约 2 周）对受影响配置默认关 pass。
修复要串两个发版单位：FlashInfer 发版 → vLLM 改钉 flashinfer-python==0.7.6.post1 → vLLM 发版，1 到 5 周；到达后重新打开 pass。
</aside>

<!-- v -->

### 定层两问：接口由谁定义、给多大范围用

| 调用 | 接口由谁定义 | 给多大范围用 | 层 |
|---|---|---|---|
| KV 写入 `reshape_and_cache_flash` | vLLM | 只有 vLLM | 引擎专属 |
| 采样 `top_k_top_p_sampling_from_logits` | FlashInfer | 多个引擎 | 领域库 |
| attention `flash_attn_varlen_func` | FlashAttention（编在 vLLM 的 wheel 里） | 多个框架和引擎 | 领域库 |
| `F.linear` 的矩阵乘 | NVIDIA（cuBLAS） | 整个 CUDA 生态 | 厂商库 |
| Megatron 的 `swiglu` | Megatron-LM | 只有 Megatron | 引擎专属 |

**接口由谁的私有数据结构决定，算子就归谁**

<aside class="notes" markdown="1">
KV 写入按 vLLM 的 slot_mapping 寻址：slot 115、block_size 16 → 第 7 块第 3 行；FlashInfer 的 append_paged_kv_cache 要 batch_indices、positions、kv_indices、kv_indptr、kv_last_page_len 五个张量。挪进 FlashInfer，vLLM 每改一次 KV 布局都要等 1 到 5 周。
Gemma 的 RMSNorm（乘 1 + w）不新增算子：forward_native 算出 1 + w 后调已有的 rms_norm，TP > 1 时融合模式把 weight_bias 设成 1.0。
Megatron 的优化器在 import 时按装了哪个包三选一：TE → Apex → PyTorch AdamW。
</aside>

<!-- v -->

### 训练的两种分层：换来什么、付出什么

![同一步训练的两种分层：torchtitan 与 Megatron-LM + TE 每个算子归哪一层](/img/in-post/operator-library-layering-and-ownership-train-layers.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
torchtitan：算子几乎全在框架层。换来一个依赖、随意改模型、跨硬件；付出融合靠编译器、FP8 另装 torchao 且只管线性层、改进等 PyTorch 约 8 周一版。
Megatron-LM + TE：重算子交给领域库。换来归一化与投影一次调用、线性层和 attention 都有 FP8；付出三个库版本互相匹配（142 处 is_te_min_version）、只面向 NVIDIA GPU、融合边界由 TE 定、checkpoint 多一份 _extra_state。
</aside>

<!-- v -->

### 同一个 RMSNorm：融合 pass 把两个节点换成一个

![AllReduceFusionPass 替换前后一个 rank 上的 FX 图与缓冲区（玩具：hidden 4，两卡）](/img/in-post/operator-library-layering-and-ownership-fx-replace.svg){: style="max-height: 440px"}

**H100、TP=2：融合候选为 64 处带残差 + 1 处无残差**

<aside class="notes" markdown="1">
玩具：两卡部分和 [1,0,1,1] + [0,1,1,1] = [1,1,2,2]，加残差 [0,1,1,2] 得 [1,2,3,4]，rstd 0.36515，bf16 输出 [0.36523, 0.73047, 1.09375, 1.46094]。
真实规模 batch 64：带残差模式从约 3 MiB 降至 2 MiB，64 处约少读写 64 MiB。首层是无残差模式，不计入这笔估算；实际启动数看 trace。融合只在 pass 启用且编译区间上界不超过融合上限时发生。
上限 = min(字节上限 ÷ 8 KiB, max_num_batched_tokens)：TP=2 是 8192，TP=8 是 64；只为 eps 1e-5、1e-6 注册模式。
认错层的后果：改 vLLM csrc 的 RMSNorm kernel 不影响 FlashInfer 的融合路径。用 VLLM_LOGGING_LEVEL=DEBUG 看 Replaced N patterns；要测引擎 kernel 用 --enforce-eager。
</aside>

<!-- v -->

### 约束写错了层：NCCL 下限

![nvidia-nccl-cu13 的版本约束求交（版本不按比例）](/img/in-post/operator-library-layering-and-ownership-pip-conflict.svg){: style="max-height: 420px"}

**NCCL 版本归框架拥有，领域库只能在运行时检查**

<aside class="notes" markdown="1">
torch 2.13.0 钉 ==2.29.7，FlashInfer 若写 >=2.30.7，交集为空，pip 换掉 torch，aarch64 上退到 CPU 版 torch 2.10.0。
PyTorch 2.14.0 改钉 2.30.7，这一处冲突消失，但 FlashInfer 仍不写下限。
FlashInfer 实际只在 nccl_ep 后端、compute capability ≥ 10.0 时运行时比较，低于 2.30.7 抛 MoEEpConfigError。
pynccl 直接签 C ABI：21 个 ctypes 声明由 vLLM 自己维护，必需符号缺失时 pynccl 被停用，参数布局错了 ctypes 查不出来。
</aside>

<!-- v -->

### API 没变，ABI 变了

**源码一个字没改，旧 .so 也可能读错位置**

![API 没变、ABI 变了：旧 .so 读错位置（示意）](/img/in-post/operator-library-layering-and-ownership-abi-layout.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
ABI 是编译好的二进制之间怎样互相调用：符号名、参数位置、字段在第几个字节。stable ABI 的扩展只用承诺不变的 C 函数，不碰字段位置。
</aside>

---

## 05 · 算子的放置判据

**六条判据，状态耦合优先：读状态的 kernel 交出去，翻译层留下**

![reshape_and_cache_flash 与 fp8_gemm_nt 的参数各由谁产出](/img/in-post/operator-placement-criteria-arg-sources.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /operator-placement-criteria.html。
`reshape_and_cache_flash` 八个参数六个来自 vLLM 私有结构；DeepGEMM `fp8_gemm_nt` 只有激活、权重、各自的 scale 和输出。
六条：状态耦合、跨框架复用、算法收敛、硬件亲和、发版节奏、维护归属。
</aside>

<!-- v -->

### KV 写入对 FP8 block GEMM

| 判据 | KV 写入 | DeepGEMM FP8 GEMM |
|---|---|---|
| 状态耦合 | 8 个参数 6 个来自私有结构 | 无私有状态 |
| 跨框架复用 | 只有 vLLM 用 | vLLM、SGLang、FlashInfer |
| 算法收敛 | 存储类型 5 → 23 种 | 1 × 128 激活、128 × 128 权重 |
| 硬件亲和 | 带宽受限的拷贝 | 按 `9.0a`、`10.0f`、`12.0f` 编译 |
| 发版 / 维护 | 随 vLLM 两周多一版 | DeepSeek 维护，vLLM 带一份分支 |

<aside class="notes" markdown="1">
KV 存储类型从 v0.10.0 的 5 种变成 v0.35.0 的 23 种。Hopper 上 `nvfp4` 的写入交给了 FlashInfer：读它的也是 FlashInfer，slot 号和「负数跳过」成了显式参数。交出去的只是 kernel，分组检查、按模型排除、权重布局转换仍在 vLLM 里。
七个算子：KV 写入、custom all-reduce 留在引擎；FP8 块量化 GEMM、decode attention 进领域库；RMSNorm 交给框架与编译器；MoE 框架在引擎、专家 GEMM 在领域库；采样 kernel 在领域库、请求状态与回退在引擎。
放错层的代价不对称：太高是复制（SGLang 的 custom all-reduce 改编自 vLLM v0.8.2，MoE 配置 369 对 458 个），可以事后下沉；有状态的放太低，格式两个仓库共同拥有，很难收回。
KV 存储类型 16 个半月加了 18 种；写入 kernel 若在 FlashInfer，最坏情况每种多等 15 天。
硬件亲和要按真实形状算：FP8 qkv_proj decode（M = 64）算术强度 122 FLOP/B，带宽受限；prefill（M = 8192）2114，算力受限；RMSNorm 约 1，交给编译器。
排查：启动日志 `Selected <类名> for Fp8LinearMethod`；`Custom allreduce is disabled ...`；带 `seed` 的请求让整批采样离开 FlashInfer。
FP8 块量化线性层的选择分两次：启动时按 8 项候选表挑类（H100 上第 1 项 `FlashInferFp8DeepGEMMDynamicBlockScaledKernel` 要求 FlashInfer 与 DeepGEMM 同时可用，B200 上落到第 2 项 DeepGEMM），之后每次前向用 `torch.cond` 按 M 分：M < 32 走 FlashInfer，M ≥ 32 走 DeepGEMM（DeepSeek-V3.1 的 GSM8K 88% 对 95%）。
状态耦合为什么优先：KV 格式由 vLLM 里四处共同定义（block_table、slot_mapping 及两种 -1、cache_dtype、KV 布局），写入 kernel 是交汇点；读路径跨仓库的只有块号这种显式参数。
</aside>

<!-- v -->

### 一个 -1 就离不开引擎

**不认识 -1 的写入，每个补齐行每步改坏 64 KiB 的 KV**

![补齐行的 -1 交给通用下标写入与交给 vLLM 写入 kernel 的结果](/img/in-post/operator-placement-criteria-neg-slot.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
玩具：8 个 slot，`slot_mapping = [4, 5, 6, -1]`。`cache[slot_mapping] = key` 把 -1 读成最后一个，slot 7 里请求 B 的 [9, 9] 被改成 [0, 0]（PyTorch 2.2.2 CPU 实跑）；`reshape_and_cache_flash` 见 `slot_idx < 0` 直接 return。
真实规模：Llama 3 8B、TP=2，每卡 4 个 KV head，一个 token 一层 2 KiB，32 层 64 KiB。SGLang 用预留的 0 号 slot 吸收补齐行，两套约定交叉使用就出错；库的通用测试不保证覆盖引擎私有约定，要用集成测试守住，两边也可共享契约样例。
</aside>

<!-- v -->

### 采样按整批回退

**一个请求带种子，整批采样离开 FlashInfer**

![带种子的请求让整批采样离开 FlashInfer](/img/in-post/operator-placement-criteria-seed-fallback.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
`SamplingStates` 按请求槽位存温度、top_p、`seeds_set`、`seeds`；`Sampler.sample` 用 `np.any(seeds_set[idx_mapping_np])` 判整批。没传 seed 的槽位也有随机种子，`seeds_set` 才区分用户要不要可复现。
真实规模：batch 64 里 1 个请求带种子，64 行一起改走 `apply_top_k_top_p` 加 `gumbel_sample`；没有逐步日志，启动时只打一次 `Using FlashInfer for top-p & top-k sampling.`。
</aside>

<!-- v -->

### 算术强度决定交给谁

**时间花在算上，还是花在搬数据上**

![三个场景的算术强度在 H100 上落在哪一边](/img/in-post/operator-placement-criteria-intensity.svg){: style="max-height: 360px"}

<aside class="notes" markdown="1">
1979 TFLOPS ÷ 3.35 TB/s 约 591 FLOP/B。RMSNorm 约 1，谁写都一样；FP8 GEMM 从 decode 的 122 到 prefill 的 2114，要靠每代硬件的专有指令。
</aside>

<!-- v -->

### 常见误区

- 「硬件亲和度高就该放进厂商库」——custom all-reduce 亲和度很高，仍因状态耦合留在引擎
- 「FlashInfer 有 `append_paged_kv_cache`，KV 写入就该用它」——要改用 FlashInfer 定义的格式，两个引擎都不用
- 「功能一样就能共用」——vLLM 与 SGLang 的 KV 写入做同一件事，补齐约定是 -1 对 0，契约不同

---

## 06 · 算子在库之间的流动

**下沉三步：库里有、引擎切过去、引擎删掉自己的**

![融合 all-reduce + RMSNorm 在 FlashInfer、SGLang、vLLM 之间的时间线](/img/in-post/operators-flowing-between-libraries-ar-norm-timeline.svg){: style="max-height: 320px"}

- 融合 all-reduce + RMSNorm：vLLM 接入到默认打开 215 天；单独的 all-reduce 可选到默认 175 天

<aside class="notes" markdown="1">
原文 /operators-flowing-between-libraries.html。
2025-06-18 移植进 FlashInfer，vLLM 2026-02-11 在 `-O2` 下默认打开。2026-02-15 发现 DeepSeek V3 NVFP4 上出错，vLLM 对未显式设置的用户关掉默认，02-20 升 FlashInfer 后重新打开。
来源是 TensorRT-LLM 的内部 kernel；SGLang 07-02、vLLM 07-11 接入。止血的前提是引擎留着不融合的路径（FlashInfer 0.6.3 → 0.6.4）。
PagedAttention 走完三步（2026-07-02 删除 1472 行，ROCm 的一份还在）；custom all-reduce 被复制进 SGLang 与 FlashInfer，没有引擎切过去，是复制不是下沉。顶替它的是 FlashInfer 的 `allreduce_fusion`（只做 all-reduce 的模式）：`VLLM_ALLREDUCE_USE_FLASHINFER` 2026-02-26 加入时默认 0，08-20 改成 1（v0.29.0）；H100 两卡接 64 MiB 以内，四卡只接 2 MiB 以内、再往上到 8 MiB 仍是 custom all-reduce，只顶替了一半。
跨引擎复用：kernel 一份、接入代码两份（vLLM 在编译 pass 里替换，SGLang 在模型层调用）。
沉到框架：torchtitan 改用 `nn.RMSNorm`，吞吐 5233 → 5173，约 1.1%。
</aside>

<!-- v -->

### 拿回四种程度：一直是分支，和中途改成分支

![vLLM 的 FlashAttention 分支与上游，以及 DeepGEMM 的两种钉法（提交图）](/img/in-post/operators-flowing-between-libraries-fork-vs-pin.svg){: style="max-height: 420px"}

- 四种程度：钉上游、维护分支、打补丁、移植；DeepGEMM 钉上游 160 天后改成分支

<aside class="notes" markdown="1">
分支里装的是 vLLM 持续要改的：上游没有的参数（`cp_world_size`、`s_aux`、`fa_version`）、自己的 CMake 与包名、stable ABI 绑定；一年 35 次改钉的提交（3 次是回滚），106 个独有提交。
DeepGEMM 2026-04-08 起钉上游，代价是按 Python 版本构建、ABI 白名单、兼容层；09-14 的 2.8.0 正式版没带 SM120 与 H100 paged-MQA 两处移植，09-15 改钉 vllm-project 的分支，绑定问题随后也在分支里解决。SGLang 一开始就维护自己的分支，换成 TVM FFI 绑定。
误区：「库里有了就算下沉了」——引擎没删自己的那份，负担没转移；「钉上游没有代价」。
</aside>

<!-- v -->

### 跨引擎复用：kernel 一份，接入代码两份

```mermaid
%% 图：同一个 allreduce_fusion 的两条接入路径（H100，TP=2，Llama 3 8B）
flowchart TB
    subgraph VL["vLLM v0.35.0：编译期决定"]
        direction TB
        V1["<b>AllReduceFusionPass</b><br/>≤ 8192 个 token 的区间替换"]
        V2["<b>call_trtllm_fused_allreduce_norm</b><br/>先试 mnnvl 后端，建不起来退 trtllm"]
        V1 --> V2
    end
    subgraph SG["SGLang v1.0.1：调用时决定"]
        direction TB
        S1["<b>RMSNorm 前向</b><br/>Llama 要用户先打开；≤ 2048 个 token 才融合"]
        S2["<b>flashinfer_allreduce_residual_rmsnorm</b><br/>H100 单机用 trtllm 后端"]
        S1 --> S2
    end
    K["<b>flashinfer.comm.allreduce_fusion</b><br/>同一个 kernel"]
    V2 --> K
    S2 --> K
```

**8192 个 token 的块：vLLM 融合走 two-shot，SGLang 不融合**

<aside class="notes" markdown="1">
vLLM 在编译期按区间替换（上限 8192 个 token），默认打开。SGLang 在调用时判断，本步超过 2048 个 token（`FUSE_ALLREDUCE_MAX_BATCH_SIZE`）不融合；H100 上默认不开，要传 `--flashinfer-allreduce-fusion-backend`；Blackwell 上对名单里的 22 个架构等自动打开，Llama 不在名单里。
one-shot 的门槛（H100、TP=2，折合 token 数）：vLLM 走 `mnnvl` 时交给 FlashInfer，64 个；走 `trtllm` 时用 vLLM 自己的表，4096 个（32 MiB）；SGLang 走 `trtllm`，交给 FlashInfer，16384 个（512 MiB）。所以 2048 个 token 时，vLLM 的 `mnnvl` 是 two-shot，`trtllm` 和 SGLang 都是 one-shot。
钉不同版本：SGLang 的 0.7.7 比 vLLM 的 0.7.6.post1 多 #9949（清零偏移改用 64 位，每份缓冲区达到 1 GiB 时不再静默算错）；0.7.6.post1 比 #9949 进 main 晚七天发版却不含它，因为发布分支早就分出去了。查包含关系用 `git merge-base --is-ancestor`，不看版本号和日期。
按 kernel 分发：SGLang 登记了 kernel hub 的 `sgl-flash-attn3`，但 `SGLANG_USE_SGL_FA3_KERNEL` 默认为真，FA3 默认来自 `sgl-fa3`；设成 0 才去 hub，任何异常都回退。
</aside>

<!-- v -->

### 新旧实现并存：按编译区间分工

![vLLM v0.35.0 里新旧两份实现并存的数据结构：编译区间与每个区间的图（H100，Llama 3 8B）](/img/in-post/operators-flowing-between-libraries-ranges.svg){: style="max-height: 440px"}

**两卡默认配置只有一个区间，全部融合**

<aside class="notes" markdown="1">
上限 64 MiB ÷ 8 KiB = 8192 个 token，正好等于 H100 上 `vllm serve` 默认的 `max_num_batched_tokens`，`_set_compile_ranges` 只在「小于」时加切点。四卡时 2 MiB 折合 256 个 token，切出不融合的 `Range(257, 8192)`。
FlashInfer 接过 kernel 也接过状态：vLLM 先试的 `mnnvl` 后端每张卡约 384 MiB 工作区（三份 128 MiB 的多播缓冲区），退回 `trtllm` 时约 512 MiB（128 MiB buffer + 3 × 128 MiB lamport + 2 KiB 标志位）；进程组只在创建时用一次。
</aside>

<!-- v -->

### 一次迁移的五步与三类坑

| 步骤 | vLLM 的做法（融合 all-reduce） |
|---|---|
| 接口适配 | 注册自定义算子，原地语义对齐 |
| 双实现对拍 | `assert_close` 1e-2 + 替换次数 65 + 基准 |
| 切换开关 | `fuse_allreduce_rms` 三态，`-O2` 给默认 |
| 删除旧实现 | 还没到：旧 kernel 仍是别的配置的主实现 |

Table: 迁移五步（判断何时迁之后）

**先关开关二分新旧路径，再查版本和替换次数**

<aside class="notes" markdown="1">
数值不一致：#43103（2026-05-20）让 16 个 token 以内提前发 PDL 完成信号，one-shot 读到未写完的 lamport 缓冲区出 NaN；#45448（06-18）改回，29 天，只改适配层一个参数。
版本错配：旧 FlashInfer 没有统一接口，导入探测失败，pass 只打 warning 不融合；`mnnvl` 默认后端依赖 FlashInfer 0.6.12 起的修复。
静默回退：工作区建不起来时整体停用；用 DEBUG 日志数 `Replaced 65 patterns`。TP+DP、TP+PP 下这个融合已知是坏的（#34458、#35426）。
对拍只比数值不数替换，pattern 一处没匹配上时测试照样通过。
</aside>

<!-- v -->

### 只同步一半的后果

**清零按元素数算，缓冲区按字节算，就会漏清**

![lamport 缓冲区清零的大小按什么单位记（以 8 个 fp32 为例）](/img/in-post/operators-flowing-between-libraries-stale.svg){: style="max-height: 360px"}

<aside class="notes" markdown="1">
靠「值是不是空」判断对端写完没有，漏清的部分留着上一次的旧值，会被当成已经写好的数据。
</aside>

---

## 07 · 数值契约与训推一致

**根源是浮点加法不满足结合律：换一种分段求和，结果就不同**

![同一行 8 个数在三种分段下的求和顺序与结果（bf16 累加，示意）](/img/in-post/numerical-contracts-and-train-inference-consistency-reduction-orders.svg){: style="max-height: 400px"}

- 同一请求单独跑与成批跑输出不同，差在容忍度内默认不是 bug；超出容忍度，或者开了 `VLLM_BATCH_INVARIANT=1` 仍不同才是

<aside class="notes" markdown="1">
原文 /numerical-contracts-and-train-inference-consistency.html。
三种不一致：同实现随 batch 组成、不同实现之间、精度格式。判别顺序：固定 batch → 确认精度格式 → 各自和高精度参考比，在容忍度内就是规约顺序的噪声。
批相关来源：`rms_norm` 线程上限 1024 或 256（hidden 4096、bf16 时实际 512 或 256 个线程），Triton attention 请求少时把 KV 切 16 段，cuBLAS split-K，H100 张量并行 4 时 all-reduce 在 256 个 token（2 MiB）以上从 FlashInfer 换到 custom all-reduce，1024 个 token（8 MiB）起换到对称内存。
批不变模式：Hopper 上关掉 cuBLAS 的 split-K，但有些形状仍随 batch 变，所以非量化线性层在所有 CUDA 架构上都换成 Triton persistent matmul（输出 tile 可按 M 换大小，K 方向块宽固定）；Ampere 连 ATen 的 `mm`、`addmm`、`matmul`、`linear` 一起换。
四个选择（线程数、切 K、切 KV、all-reduce 实现）只看 num_tokens、num_seqs、有没有 prefill，这一行的数据不参与（原文二.2 的图）。末位差的去向：贪心解码要两个候选的 logit 比末位差还近才翻转，RL 的 ρ = exp(Δ) 没有门槛，每个 token 的差都进梯度（原文二.3 的图）。
</aside>

<!-- v -->

### 浮点格式：每个区间只有一排等距的数

![四种浮点格式的位布局与 bf16 在 256 附近的舍入](/img/in-post/numerical-contracts-and-train-inference-consistency-float-formats.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
bf16 尾数 7 位，[256, 512) 里格宽 2，只能表示偶数；257、263 正好在两格中间，舍入到偶数变成 256、264。机器精度：fp32 1.2e-7、fp16 9.8e-4、bf16 7.8e-3、e4m3 0.125，一次舍入的最大相对误差是它的一半。
</aside>

<!-- v -->

### rms_norm：token 数变了，累加顺序就变了

![rms_norm 按 token 数选线程数：同一行平方和的两种累加顺序](/img/in-post/numerical-contracts-and-train-inference-consistency-rmsnorm-steps.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /numerical-contracts-and-train-inference-consistency.html 三.1，原文里这张图可以逐步播放。平方值 [256, 1 ×7]，bf16 逐次舍入：单独跑 block 512 线程（画成 4 个），部分和 256、2、2、2 → 262；混在 300 个 token 里 block 256 线程（画成 2 个），线程 0 的三个 1 都被舍掉，256 + 4 → 260。block = min(4096 / 8, 上限)，批不变模式把上限固定为 1024，hidden 4096 时恒为 512。
</aside>

<!-- v -->

### 批不变的 all-reduce：每个数都按 GPU 编号相加

![批不变模式下 custom all-reduce 对同一个数的求和顺序：小消息与大消息](/img/in-post/numerical-contracts-and-train-inference-consistency-fixed-allreduce.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /numerical-contracts-and-train-inference-consistency.html 六.5。默认模式按消息大小在四种实现之间换，求和顺序跟着换。批不变模式只留 custom all-reduce：没有大小上限，超过 8 MiB 的消息切段做；加法在 fp32 里按 GPU 0、1、2、3 的先后做，最后写回 bf16 舍入一次。256 + 1 + 1 + 1 = 259，舍入成 260。缺口：消息字节数不是 16 的倍数时落到 NCCL。
</aside>

<!-- v -->

### MoE gate：差 fp32 一个最低位，第 8 个专家换人

![路由 gate 的分数差 fp32 一个最低位，bf16 舍入后 top-8 的第 8 名换人](/img/in-post/numerical-contracts-and-train-inference-consistency-moe-flip.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
CPU 复现：hidden 4096、64 个专家选 8 个，20 万个随机 token 里 1 个翻转。26 号专家 A 是 0x3fe97fff、B 是 0x3fe98000，B 正好在 bf16 中点上，舍入到偶数进到 1.828125。TitanRL 因此把推理侧 gate 的 bmm 换成和训练器一样的实现。
</aside>

<!-- v -->

### 逐层定位：回放同一份输入，和 fp64 比

![逐层定位：先用 hook 记录每个模块的输入输出，再把同一份输入回放给三份模块](/img/in-post/numerical-contracts-and-train-inference-consistency-layer-replay.svg){: style="max-height: 420px"}

**端到端只看出差异从哪放大，回放才能定位到算子**

<aside class="notes" markdown="1">
4 层小模型实跑：端到端第 0 层就差 1.56e-2（舍入位置不同，不是 bug），第 2 层的 norm 跳到 1.41e-1。回放后只有推理侧 layers.2.norm 是容差的 2.303 倍（bf16 累加平方和）。vLLM 上：enforce_eager=True，llm.apply_model 挂 hook（需 VLLM_ALLOW_INSECURE_SERIALIZATION=1），VLLM_DEBUG_DUMP_PATH 导出 FX 图看实际 kernel。
</aside>

<!-- v -->

### 为新算子定容差：参考要比两边都精确

| 比较对象（log_softmax，词表 128256） | 最大误差 |
|---|---:|
| 分块 kernel 对 fp64 | 2.15e-6 |
| PyTorch fp32 参考对 fp64 | 4.75e-5 |
| bug：bf16 累加 / bf16 输出 | 9.9e-2 / 1.25e-1 |

**拿 fp32 参考比，正确的 kernel 有 39 万个元素不过**

<aside class="notes" markdown="1">
三步：数舍入次数 → 和更精确的参考实测、留余量 → 故意写错，确认测试会失败；放宽的理由写在测试里。logsumexp 的规约误差变成 logprob 的绝对误差，主要调 atol。两个办法：参考改 fp64、用默认值；或保留 fp32 参考，放宽到 atol 1e-4、rtol 0（实测最大差 4.96e-5）。Intel Mac、PyTorch 2.2.2 CPU 实测。
</aside>

<!-- v -->

### Hopper 关 split-K：两道闸落在同一次算法查询上

```mermaid
%% 图：默认配置与批不变模式下 cuBLASLt 挑算法时的限制（H100，PyTorch v2.14.0）
flowchart LR
    subgraph DEF["默认配置"]
        direction TB
        D2["<b>cublasLtMatmulPreference</b><br/>规约方案不限，workspace 1024 KiB"]
        D3["<b>AlgoGetHeuristic 挑 1 个</b><br/>M = 4 时可能挑中切 K 的算法"]
        D2 --> D3
    end
    subgraph BI["批不变模式"]
        direction TB
        B2["<b>cublasLtMatmulPreference</b><br/>REDUCTION_SCHEME_NONE，workspace 1 KiB"]
        B3["<b>AlgoGetHeuristic 挑 1 个</b><br/>只剩不跨 CTA 规约的算法"]
        B2 --> B3
    end
    DEF ~~~ BI
```

**不跨 CTA 规约、放不下部分和：M 再变也不切 K**

<aside class="notes" markdown="1">
原文六.3。`allow_bf16_reduced_precision_reduction = (False, False)` 让 PyTorch 给 preference 设 `CUBLASLT_REDUCTION_SCHEME_NONE`；`CUBLASLT_WORKSPACE_SIZE=1` 让 `MAX_WORKSPACE_BYTES` 是 1024。第三道 `preferred_blas_library("cublaslt")` 让 bf16 矩阵乘走这条路。M = 4、N = 6144 切 4 段的部分和要 384 KiB。
</aside>

<!-- v -->

### 容忍度与一致性四级

| 一致性 | 代价 / 例子 |
|---|---|
| 跨实现逐位相同 | 两边逐算子同一个 kernel，慢 2.4 到 2.9 倍 |
| 同实现批不变 | 固定规约顺序，关 split-K |
| 容忍度内（框架默认） | bf16 rtol 1.6e-2；`rms_norm` float16 放宽到 atol 1e-2 |
| 分布一致 | FP8 对 bf16 的误差有方向，只能分布级验收 |

**要哪一级由结果的使用者决定，每一级都要落成一个会失败的检查**

<aside class="notes" markdown="1">
容忍度默认表：float16 atol 1e-3、rtol 1e-3，bfloat16 rtol 1.6e-2（约 2 个机器精度），float8_e4m3fn 1e-1；`rms_norm` float16 放宽到 atol 1e-2、rtol 2e-3，理由（32768×16384 大形状上规约的舍入累积）写在同一个契约文件里。
dense 模型训推之间逐 token logprob 差在 1e-4 到 1e-3；FP8 权重在一个点积上差 −2.7e-2，六种分段下都一样。GSM8K 验收：0.375 − 0.08 = 0.295，1319 题至少答对 390 道。
误区：「批不变就是确定性」——批不变更强；「两边都开了批不变，训推就逐位一致」——两边 kernel 不同，规约顺序本来就不同。
</aside>

<!-- v -->

### atol 与 rtol 各管哪一段

**小数看 atol，大数看 rtol**

![atol 与 rtol 各管哪一段（bf16 默认容忍度，示意的 4 个数）](/img/in-post/numerical-contracts-and-train-inference-consistency-atol-rtol.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
允许的差 = atol + rtol × |参考值|。bf16 默认 atol 1e-3、rtol 1.6e-2。
</aside>

---

## 08 · 调优配置与性能回归

**调优配置是 kernel 的一部分却分开存放：缺了只打一条警告**

![调优文件名的字段、JSON 的键与按 M 取最近键的过程](/img/in-post/tuning-configs-and-performance-regression-config-lookup.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /tuning-configs-and-performance-regression.html。
例子用 `--moe-backend triton` 固定后端：v0.35.0 在 H100 上的默认后端是 FlashInfer CuTeDSL（#66749），分块由它的 autotuner 在预热时测，不读这些文件；块量化 FP8 在 Hopper 上不开 EP 时、A100 等更老的卡仍默认走 Triton。
新 GPU 没有 MoE 调优文件：`get_moe_configs` 打一条「Using default MoE config. Performance might be sub-optimal!」的 `warning_once`，改用 `get_default_config`；结果正确，可能更慢，没有指标、没有异常。修复是跑 `benchmark_moe.py --tune`。
369 个 JSON 覆盖 34 种 GPU 型号；键是 batch 大小，取离 M 最近的键；文件名里没有隐藏维度、top-k 和 kernel 版本。
文件名里的 N 是 `w2.shape[2]` = 7168：TP=2 把 gate、up、down 沿中间维 14336 切两半，一块卡上 gate 半块和 up 半块拼成 `w13_weight`（8, 14336, 4096），`w2_weight` 是（8, 4096, 7168）；一块卡一层专家权重 1344 MiB。
</aside>

<!-- v -->

### 找不到文件时：默认配置是几级阶梯

![Mixtral 在 18 个键上调优文件与默认配置的分块参数对比](/img/in-post/tuning-configs-and-performance-regression-default-vs-tuned.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
`get_default_config` 通用分支按 M 的几条阈值换档：BLOCK_SIZE_M 在 32 / 96 / 512，BLOCK_SIZE_N、K 在 64，num_warps 在 128，num_stages 在 32，GROUP_SIZE_M 看 M // E > 128（E=8 时 M ≥ 1032）。
和 H100 SXM 的调优文件逐键比：18 个键每个至少差一项，共 44 处，M = 256、512 各差 4 项。参数不同不等于耗时不同，要用 benchmark_moe.py 在卡上测。
</aside>

<!-- v -->

### kernel 改了，旧配置照样加载

![fused_moe_kernel 的源码改动与两个调优文件的修改时间](/img/in-post/tuning-configs-and-performance-regression-config-timeline.svg){: style="max-height: 300px"}

- Mixtral 在 H100 上的文件自 2024-03-14 未变，其间 `fused_moe_kernel` 改了 35 次
- 94 个文件带 `triton_version`，加载时被丢掉；9 个文件名加载器永远拼不出
- 生成一份：18 个 batch × 1920 个组合，34560 次测量

<aside class="notes" markdown="1">
调优脚本用 Ray 每块卡起一个 BenchmarkWorker，按下标轮流派发 18 个 batch 大小，每块卡上串行测；ray.get 按派发顺序收齐后 zip 成 {M: 配置} 写一个文件，任何一个任务失败就一个文件也不写。测 34560 次不等于编译 34560 次：18 个 batch 大小共用同一批 1920 组常量，编译结果又有磁盘缓存。
四种选择策略：静态优先级表、按形状的规则、离线调优表、在线 autotune；只有在线 autotune 把 kernel 源码哈希放进缓存键。
退化定位顺序：后端 → 调优文件命中 → kernel 层对比 → 用 `VLLM_TUNED_CONFIG_FOLDER` 换配置复原。
误区：「CI 会拦住性能退化」——MoE 的 CI 只比数值，latency 用例没固定后端、在 H100 上测的是 FlashInfer，性能基准手动触发、只给比值。
</aside>

<!-- v -->

### 新代码路径的三种开关

| 新路径 | 开关 | 旧配置会怎样 |
|---|---|---|
| swap-AB | 旧的 `BLOCK_SIZE_M`、`BLOCK_SIZE_N` | 有的关掉、有的打开，都没测过 |
| 权重走 TMA | 新键 `USE_TMA`，不写就算打开 | 一律自动打开，没测过 |
| 激活也走 TMA | 单独的 `_down.json` | 没有文件走原路径，不受影响 |

![两个 _down.json 按最近的键决定第二个 GEMM 走哪条路径](/img/in-post/tuning-configs-and-performance-regression-down-file.svg){: style="max-height: 300px"}

<aside class="notes" markdown="1">
原文四.3。TMA 是 Hopper 起的硬件搬运单元。#63820（2026-10-27）给块量化 FP8 的权重加 TMA，configs/ 里共用的文件都没写 USE_TMA，所以一律打开；#64760（2026-11-04）给 H200 的两个形状加 `_down.json`。
取键取最近：N=512 的文件多写一个键 1023，把 M = 513 到 1023 留在原路径。表里只能写点，想要准确的分界线就在两边各放一个键。
</aside>

<!-- v -->

### 分块参数决定程序块数与空行

![Mixtral 在 M = 16 时 fused_moe_kernel 的程序块网格（第一个 GEMM）](/img/in-post/tuning-configs-and-performance-regression-moe-grid.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
网格 = cdiv(32 + 8 × 15, 16) × cdiv(14336, 128) = 10 × 112 = 1120 个程序块；896 个有活，每块 16 行里 4 行是真 token；键 256 的 BLOCK_SIZE_M = 64 时只剩 6%。
共享内存估算 (BM·BK + BK·BN) × 2 B × stages：键 16 约 144 KiB，H100 单块上限 227 KiB；1920 个搜索组合里约三分之一超限，编译时 OutOfResources。
</aside>

<!-- v -->

### 为新卡补一份配置：六步

1. 日志里 `Using default MoE config` → 缺哪个文件
2. `benchmark_moe.py` 不加 `--tune`：默认配置的基线
3. 加 `--tune --save-dir`：生成 JSON
4. `VLLM_TUNED_CONFIG_FOLDER` 指向新目录再测：逐个 batch 大小比
5. `vllm bench latency` 前后各跑：端到端确认
6. 部署设环境变量上线，同时提 PR 进 `configs/`

<aside class="notes" markdown="1">
调优只比 20 次重放的平均值，噪声以内的组合谁被选中看运气：评审新配置看不加 --tune 的前后对比（100 次重放，每次 10 次算子调用；总耗时除以 100 × 10）。
两组样本独立时，均值差达到合并标准误 √(se₁² + se₂²) 的两三倍可触发复测；独立启动并交替跑新旧版本，复现后再对照可接受退化比例。
提交定位：v0.34.0 → v0.35.0 分叉点以来 1732 个提交，89 个改 fused_moe/，7 个改 oracle/unquantized.py，其中 #66749 换了 Hopper 的默认后端，是 bf16 Mixtral 的头号嫌疑；5 个改 configs/（都不是 Mixtral 的 H100 文件），fused_moe_kernel 的 2 个只动 FP8、INT8。先固定后端再比；缩不下来用 git bisect run + kernel 层脚本。
</aside>

<!-- v -->

### 性能门禁：变慢的改动合不进来

![H100 基线文件里第 6 到 20 步的每步耗时、中位数与上下 5% 的界限](/img/in-post/tuning-configs-and-performance-regression-gate-band.svg){: style="max-height: 380px"}

- 要定五件事：基线存在哪、按什么分开存、阈值多少、单边还是双边、谁能换基线

<aside class="notes" markdown="1">
原文 /tuning-configs-and-performance-regression.html 第七章，里面有一个一百行以内、能直接用的最小门禁脚本。vLLM v0.35.0 自己的 CI 里没有这样一道门禁。
图是 Megatron-LM core_v0.21.0 的 `gpt3_7b_tp1_pp4_memory_speed`：基线和用例放在一起、每种机型一份，H100 的中位数是 1.060 秒，上下 5% 都不通过；先丢掉热身再取中位数（第 2 步是 11.01 秒）；`mem-max-allocated-bytes` 用同样的 5%。
SGLang v1.0.1 把界限写死在测试里：Mixtral-8x7B 两卡吞吐至少 2660 token/s，单边，每晚跑一次。
为什么要双边：变快了不换基线，以后退回原来的速度也查不出。
</aside>

---

## 09 · 依赖、构建与交付

**二进制从三处来，三种接入方式；JIT 与 AOT 不是二选一**

![vLLM v0.35.0 部署里的三类产物与各自钉版本的位置](/img/in-post/dependencies-build-and-delivery-artifacts.svg){: style="max-height: 420px"}

- vLLM 钉 FlashInfer `==0.7.6.post1`，SGLang 钉 `==0.7.7`：pip 无解，装不进同一个环境

<aside class="notes" markdown="1">
原文 /dependencies-build-and-delivery.html。
三处：编进 wheel（vLLM 0.35.0 的 wheel 204.9 MiB，vLLM 自己的两个扩展加 FlashAttention 占 70%，CI 卡 500 MiB）、pip 装进来（FlashInfer 拆成源码包、jit-cache、cubin 三类包）、运行时 JIT 写进磁盘（`~/.cache/flashinfer/<版本>/<架构>/cached_ops`，H100 是 `90a`）。
0.7.7 里的修复只有 SGLang 用户拿到，vLLM 用户要等下一次改钉版本；vLLM 选 kernel 时绝大多数地方只探测能力、不看版本。
装不进同一环境：`flashinfer-python` 差一个版本，`torch` 差一个小版本（2.14.0 对 2.15.0），`apache-tvm-ffi==0.1.11` 两边相同；拆开后 JIT 目录也分开：vLLM 用 `~/.cache/flashinfer/0.7.6.post1/90a/`，SGLang 用 `~/.cache/sglang/.cache/flashinfer/0.7.7/90a/`，同一个模块各编一次。
</aside>

<!-- v -->

### 三种接入方式

| 方式 | 适合 | 代价 |
|---|---|---|
| 按 commit 从源码构建（8 个 `external_projects`） | 要改代码、统一编译设置，或改动还没进上游发布 | 构建、体积、ABI 算在引擎头上 |
| pip 钉版本 | 接口稳定、上游自己发版与预编译 | 跟上游节奏，一个环境一个版本 |
| 运行时接入（插件、`kernels` 包） | 只有部分部署需要 | 兼容性交给部署者，出错只表现为静默回退 |

<aside class="notes" markdown="1">
8 个 `external_projects`：7 个自己组织、1 个（`triton_kernels`）钉上游。
一个 `.so` 要和三样东西对齐：Python（`cp38-abi3`）、libtorch（stable ABI，兼容 PyTorch ≥ 2.11）、CUDA 工具包与 GPU 架构。DeepGEMM 走过一遍：v0.28.0 用 pybind11，5 份 `_C.cpython-3XX`；v0.35.0 一份 `_C_extension.abi3.so`，只剩 kernel 要在运行时 JIT。wheel 标签 `manylinux_2_28` 来自可执行文件 `vllm-rs`，算子扩展最高只要 2.26。
误区：「`pip install vllm` 就带了 FlashInfer 的全部 kernel」——只带源码包，没有 cubin 包又缺 `nvcc` 或 `ninja` 时 `has_flashinfer()` 为假；补一条 `vllm download-kernels`。
</aside>

<!-- v -->

### FlashInfer 三类包：版本只写一处

**自己维护的环境里版本错开：不报错，预编译包被忽略，首次启动变慢**

```mermaid
%% 图：vLLM v0.35.0 镜像里 FlashInfer 三类包的版本从哪来、由谁检查
flowchart TB
    R["<b>requirements/cuda.txt</b><br/>flashinfer-python==0.7.6.post1（源码与 JIT 框架）"]
    C["<b>两类预编译包</b><br/>• flashinfer-cubin 0.7.6.post1<br/>• jit-cache，6 个架构，0.7.6.post1+cu130"]
    E["<b>import flashinfer：jit/env.py</b><br/>版本不符：忽略这个包，打一条警告"]
    R -- "flashinfer download-kernels：按已装的版本下载" --> C
    C --> E
```

<aside class="notes" markdown="1">
原文 /dependencies-build-and-delivery.html 三.2。两类预编译包没有声明对 `flashinfer-python` 的依赖，pip 不知道它们有关；只升 `flashinfer-python` 时，`0.7.4+cu130` 不以 `0.7.6+` 开头，被忽略，改为现编。
缓存键（四.2）：FlashInfer 把版本、架构、模块名（9 个模板参数）写进路径，哪段变了在哪层分叉；Triton 把版本与自身文件、源码与特化、ptxas 版本与架构、编译选项、环境变量拼起来算 SHA-256，base32 成目录名。升级 FlashInfer 或把缓存挂到 B200（`100a`）都要整套重编；`python -m flashinfer clear-cache` 只删当前版本、当前架构的目录。
</aside>

<!-- v -->

### 升到 0.7.6：多编了 13.5 分钟

```mermaid
%% 图：同一个 vLLM 镜像在 H100 SXM 上选 MoE 模块
flowchart TB
    A["<b>镜像里</b><br/>jit-cache 有通用模块；nvcc、ninja 也在"]
    B["<b>H100 专用模块不在 jit-cache 里</b>"]
    C["<b>0.7.6：有编译工具就现编专用模块</b><br/>约 13.5 分钟，CI 超时"]
    D["<b>0.7.6.post1：已装通用模块就用它</b><br/>不编译"]
    A --> B
    B --> C
    B --> D
```

**拿「能不能编」当「该不该编」：环境越完整，启动越慢**

<aside class="notes" markdown="1">
原文 /dependencies-build-and-delivery.html 七.4。vLLM #70075（11-30）把 0.7.4 升到 0.7.6：除了版本号，还改了 cuDNN 前端的版本约束，和 `trtllm_bmm.py` 里十几个写死的 cubin 名字（`transOut` → `transO`）。
`(H100) FusedMoE Layer Kernels` 用 2 块 H100，步骤限时 30 分钟、worker 限时 15 分钟；超时后自动分片从 1 变 6，一次构建占 12 块 H100。FlashInfer #10333 修复，vLLM #71868（12-04）改一行跟上。
设 `FLASHINFER_DISABLE_JIT=1` 也不会碰到。
</aside>

<!-- v -->

### FlashInfer 模块加载：一把文件锁，只编一次

![FlashInfer 加载 sampling 模块：3 个 worker 抢文件锁，第一个编译、其余直接加载](/img/in-post/dependencies-build-and-delivery-flashinfer-lock-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /dependencies-build-and-delivery.html 四.1，原文里这张图可以逐步播放。`try_load` 只认预编译产物，没装 `flashinfer-jit-cache` 时每个 worker 都返回 None、都去拿 `tmp/sampling.lock`；第一个拿到的跑 ninja + nvcc 编出 `sampling.so`，后面的依次拿锁，`build()` 里 ninja 发现产物已是最新、什么也不做，加载同一个 `.so`。张量并行 8 卡时是 1 次编译 + 7 次空跑（FlashInfer v0.7.6.post1 `jit/core.py`）。
</aside>

<!-- v -->

### 架构列表决定 fatbin 的大小

![架构列表与 fatbin 大小：_C_stable_libtorch 每个架构的字节数，以及三个扩展 .so 的组成](/img/in-post/dependencies-build-and-delivery-fatbin.svg){: style="max-height: 440px"}

- `_C_stable_libtorch` 88.4 MiB 里 fatbin 占 57.0 MiB，每个架构的 SASS 平均 6.5 MiB

<aside class="notes" markdown="1">
原文 /dependencies-build-and-delivery.html 五.2。数字是用 pyelftools 读 PyPI 上 vLLM 0.35.0 x86_64 wheel 的 `.nv_fatbin` 段，按条目类型和架构号累加（条目在 `--compress-mode=size` 下压缩存放）。
nvcc 为每个架构编一份 SASS，按需加 PTX。SASS 只在同一主版本、次版本不低于它的 GPU 上跑；PTX 由驱动现编；`9.0a` 只在 9.0 上跑，`10.0f` 覆盖 10.x 一族。
FA2 整个扩展只为 8.0 编（SASS 16.6 + PTX 16.1 MiB），H100、B200 上走到 FA2 只能靠驱动现编 PTX；FA3 只有 sm_90。
PTX 只有 compute_80 / 89 / 90 三种，对应带 `+PTX` 的 kernel 列表：Marlin 的 `8.0+PTX`、`9.0+PTX`，`scaled_mm_c2x` 的 `7.5;8.0;8.7;8.9+PTX` 取松交集后得到 `7.5;8.0;8.9+PTX`。
</aside>

<!-- v -->

### 一次瘦身：320.8 → 204.9 MiB

![vLLM 0.28.0 到 0.35.0 各版 x86_64 wheel 的大小，以及 0.33.0 之后变小的原因](/img/in-post/dependencies-build-and-delivery-wheel-size.svg){: style="max-height: 400px"}

**压缩存放、少编架构、少编模板实例，各对应一个体积因素**

<aside class="notes" markdown="1">
原文 /dependencies-build-and-delivery.html 五.3。#65518：FlashAttention 漏了 `--compress-mode=size`，补上后 wheel 小约 82 MB，kernel 机器码逐个相同。#65540：Marlin 不再单独编 sm_120，靠 PTX 现编，冷缓存启动慢约 5 到 9 秒。#68348：FA2 去掉追加 KV 的 864 个实例，229.32 → 201.20 MiB。
</aside>

<!-- v -->

### 构建与加载错误：按出错的时刻查

| 时刻 | 报错 | 先查 |
|---|---|---|
| 构建 | `No supported CUDA architectures` | `TORCH_CUDA_ARCH_LIST` 与 `CUDA_SUPPORTED_ARCHS` |
| 导入 | `undefined symbol: _ZN2at…` | `c++filt` 还原；`torch.__version__` 对钉住的 2.14.0 |
| 调用 | `no kernel image is available` | `compute_cap` 对 `cuobjdump --list-elf` |
| 不报错 | INFO「Vendored deep_gemm not found either」 | 单独 `import vllm.third_party.deep_gemm` 看真错误 |

<aside class="notes" markdown="1">
原文 /dependencies-build-and-delivery.html 五.1 与第六章。DeepGEMM 扩展的未定义符号：v0.28.0 里 libtorch C++ 64 个、CPython 130 个（含 `_PyType_Lookup`），修饰名把参数类型编进名字，所以只能配编译时的 `torch`；v0.35.0 里 libtorch C++ 0 个、C 函数 85 个、CPython 19 个。
v0.28.0 换了 `torch` 仍能启动，但 DeepGEMM 的导入失败只打 INFO；`_moe_C_stable_libtorch` 的导入失败至今被 `contextlib.suppress` 吞掉。
vLLM 0.32.0 的 CUDA 12.9 版本在 B300（10.3）上：Blackwell 专用 kernel 只有 `10.0a`，报 no kernel image；CUDA 13 的 wheel 用 `10.0f` 覆盖。
</aside>

<!-- v -->

### 编译时间落在哪里

**编译的时间不会消失，只能挪地方**

![JIT 的编译时间落在哪里：四种情况（长度是示意）](/img/in-post/dependencies-build-and-delivery-jit-when.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
不预热落在第一批请求上，预热落在启动时间上；缓存命中或装了预编译包才真的省下来。
</aside>

---

## 10 · 算子的准入与生命周期

**正确性由 CI 签字，进默认靠基准和人；删除沿引用链倒着拆**

![一个 vLLM 算子的五个状态：关口与产物（v0.35.0）](/img/in-post/operator-admission-and-lifecycle-states.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /operator-admission-and-lifecycle.html。
五个状态：提议 → 实验 → 默认 → 弃用 → 删除。三种接法：`CustomOp` 的平台分支（`quant_fp8`）、层里的条件函数（`gdn_prefill_conv`）、编译 pass（`fused_add_rms_norm_static_fp8_quant`）。自动检查：DCO、pre-commit、`tests/kernels/` 的比对测试和 `opcheck`，只在步骤列出的路径改动时触发。进默认：目标硬件上的基准贴在 PR 里，CODEOWNERS 维护者批准。
稳定集合两种：PyTorch `core` 193 个条目（164 个算子），不许破坏；vLLM 是不配置就会走到的那组 kernel，改一行就换。
</aside>

<!-- v -->

### 删掉 PagedAttention 的引用链

![vLLM「Delete PagedAttention」（#47361）删掉的引用链](/img/in-post/operator-admission-and-lifecycle-paged-attention.svg){: style="max-height: 440px"}

- 最后一个包内调用者 2025-11-28 消失，2026-07-02 才删：中间七个月靠 CMake、测试和基准「活着」

<aside class="notes" markdown="1">
kernel 不在弃用政策覆盖范围内，可以一次删掉；用户可见的开关走三段：标弃用、默认关、再删。
`fused_add_rms_norm_static_fp8_quant`：2024-11 随 PR #9138 进入，默认配置下被 Inductor 融合取代，只在 `rms_norm` 或 `quant_fp8` 用手写 kernel 时启用，还有调用者，不能删。
它在 v0.35.0 的引用链：`fuse_norm_quant` 开关 → `rms_quant_fusion.py` 的 `FUSED_OPS` → `_C` 算子（schema 与 CUDA 实现）→ `layernorm_quant_kernels.cu` 与 CMake；`fix_functionalization.py` 按名字认它；`git grep` 搜名字找到 9 个文件，`CMakeLists.txt`、`test_fusion.py`（经 `FUSED_OPS`）和开关搜不到。
PyTorch 删 ATen 算子要在兼容性 allowlist 里加带日期的豁免，core 算子不能豁免。
</aside>

<!-- v -->

### 一个新 kernel 交了什么：#69135

![合并前后的 GDN 预填充卷积：一个通道的数值与两种数据流](/img/in-post/operator-admission-and-lifecycle-gdn-prefill-conv.svg){: style="max-height: 430px"}

- 算子快 3 倍，端到端输入吞吐 +2.0%；有 decode 行的批次走不到新 kernel

<aside class="notes" markdown="1">
2026-11-25 合入，随 v0.35.0 发布，8 个文件、+943/−35：层 → 条件函数与封装 → `_custom_ops.py` → schema 与注册 → kernel（410 行）→ CMake，加测试。
两层测试：kernel 与原来两个 kernel 比，层里新旧两条路比；先断言 `gdn_prefill_conv_supported` 为真，否则比对没有意义。卷积状态只是拷贝，容忍度 0；q、k 是 atol 0.0125。
CI 的「Mamba Kernels」跑在 H200 上，只给 sm_103a 编译的那段靠作者在 GB300 上跑。
签字：自动请了 12 位负责人，批准的是 mamba 层的 ZJY0516；kernel 源码没有指定负责人。
最常被打回：DCO 签名、pre-commit、没人 `/ci run`、分支落后、为过测试放宽容忍度。
PyTorch 一侧：一条 `native_functions.yaml` 条目由 torchgen 生成绑定、分发注册和 c_shim（头文件不同就构建失败），求导、分解、vmap、DTensor、`overrides.py` 五处手写登记。合入看 `merge_rules.yaml`：规则要覆盖全部文件，#153666 的 21 个文件只有 `'*'` 规则接得住，按 v2.14.0 规则重放落在 Core Reviewers（ngimel 批准）。
</aside>

<!-- v -->

### 进默认要拿出什么证据

![什么都不配置时，vLLM V1 引擎的 top-k / top-p 采样走哪个实现](/img/in-post/operator-admission-and-lifecycle-sampler-default.svg){: style="max-height: 400px"}

- 要交的证据：目标硬件上的计时、异常输入、两种设置都跑的测试、退回开关、不支持的环境自动退回

<aside class="notes" markdown="1">
原文 /operator-admission-and-lifecycle.html。FlashInfer 的 top-k / top-p 采样两次进默认：
#11394（2024-12-27）只附了吞吐（40.20 → 47.15 req/s）；#26859（2025-10-15）因为并发时非法内存访问、输出异常，改回要显式打开，kernel 留在代码里。
#40376（2026-04-29）第二次进默认：写明根因是输入含 NaN、上游已修复，附 NaN 输入的检查脚本；CI 把开和关两种设置各跑一遍；B200、B300 上逐格计时。
能退回去，是因为原来的分步采样一直没有删。
</aside>

<!-- v -->

### 弃用的实际节奏

![vLLM 弃用政策与两次实际弃用的版本时间线](/img/in-post/operator-admission-and-lifecycle-deprecation-timeline.svg){: style="max-height: 440px"}

**gptq_marlin_24 两个版本后删除；环境变量改名当版就失效，三个版本后删除**

<aside class="notes" markdown="1">
`gptq_marlin_24`：2024-05 #4790 准入（v0.4.3）；2026-01-09 #31688 进入 `DEPRECATED_QUANTIZATION_METHODS`，v0.14、v0.15 默认报错，`--allow-deprecated-quantization` 可重开；#32688 删除，随 v0.16.0。没有替代 kernel，迁移就是换模型。同一批进名单的 `fp_quant` 到 v0.34.0（#65230）才删，默认报错持续了 20 个小版本。
`VLLM_TRITON_ATTN_USE_TD`：v0.26 改名后旧名被忽略，警告里写 v0.25 删除，实际 v0.29 才删（#53559）。
删除 PR 20 个文件，按名字 `git grep` 只找到 11 个；`_custom_ops.py` 的条件块里还有另外 9 个算子的 Fake 实现，要挪走而不是整块删。
PyTorch `torch.cholesky`：v1.9 起警告里写好替换写法（`torch.linalg.cholesky(A).mH`），v2.14.0 删除，留一个只会报错的同名函数，allowlist 两条永久豁免。
vLLM IR 自己的弃用还在进行（PR #63371，2026-10-23 合入）：先让 `--ir-op-priority` 打一次警告、功能不变；后续是 IR 算子迁回 `CustomOp` 分发、改写融合 pass 的模式、再删 `vllm/ir`。警告里写的删除版本是 v0.34.0，v0.35.0 里参数和代码都还在，IR 算子有 5 个。
</aside>

<!-- v -->

### 合入规则要覆盖全部文件

**一条规则要管得到 PR 改的全部文件，才能据它合入**

![合入规则要覆盖 PR 的全部文件：只改 MPS 的 PR 与 #153666](/img/in-post/operator-admission-and-lifecycle-rule-cover.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
PyTorch 的 `merge_rules.yaml` 有 33 条规则，合并机器人逐条试。只改某个后端的 PR，那个后端的维护者就能签；改到公共部分的只能落到管所有文件的规则上，由核心的人签。
</aside>

---

## 11 · 多硬件生态的形态与兼容

**一份契约 + 开放的登记簿 + 平台给的默认选择；attention 必须由平台提供**

![平台 × 实现：Llama 一层的四类算子在五个平台上的候选（vLLM v0.35.0）](/img/in-post/multi-hardware-ecosystems-and-compatibility-provider-matrix.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /multi-hardware-ecosystems-and-compatibility.html。
几种生态的差别在厂商覆盖到哪一层：CUDA 领域库由第三方填满；ROCm 基础库与 CUDA 一一对应，领域库层由 AITER 提供；XPU 的引擎 kernel 在外部包；TPU 连平台类都在外部包。
`CustomOp` 不覆盖时走参考实现，`PluggableLayer` 用树内的层；attention 与低比特线性层不覆盖时报错（attention 没有参考实现）。
图里 rms_norm 取开编译的默认；不开编译时 CUDA、ROCm、XPU 改走手写的 C++ kernel。
</aside>

<!-- v -->

### 新卡的工作落在插件里

| 插件里的四类 | 不该碰的 |
|---|---|
| PyTorch 设备扩展（`PrivateUse1`，最小 12 个算子） | 层的参考实现 |
| vLLM 平台类（`PlatformEnum.OOT`） | 模型代码 |
| 算子实现与默认开关（`register_oot`、`custom_ops`、attention 后端） | 调度器与 KV cache 管理 |
| 覆盖矩阵里的缺口与回退 | 其他平台的平台类 |

**要改模型代码才能跑，说明那个算子的选择层没有分出来**

<aside class="notes" markdown="1">
插件优先于内置平台，同时只能激活一个；`_enum` 是 `OOT`，框架判断不出是哪块卡。视图算子不能回退 CPU。
四条回退：参考实现、模拟实现、组合实现是倍数级代价（NVFP4 模拟约 8 倍）；`cpu_fallback` 是数量级（8192 token 时一次 RMSNorm 光拷贝约 17 ms、每步约 1.1 s）。
LoRA 与 MoE 在插件平台上默认不可用，各要由平台补上自己的实现。
兼容成本是乘出来的：低比特 9 种格式 × 4 个平台、110 个条目、85 个类；主流水线 308 个步骤，236 个在 AMD 上再跑一遍，插件平台的真机测试只有一个 soft fail 的步骤。
</aside>

<!-- v -->

### 软件栈七层：新卡几乎每层都要自己带

![四种硬件生态的软件栈分层与提供方](/img/in-post/multi-hardware-ecosystems-and-compatibility-stacks.svg){: style="max-height: 440px"}

**ROCm 靠 hipify 改名、HIP 冒充 CUDA；新卡只有 `PrivateUse1` 是现成的**

<aside class="notes" markdown="1">
七层：运行时与驱动、编译器、厂商基础库、PyTorch 设备层、领域库与模板、引擎专属 kernel、vLLM 平台类。
hipify 映射表（PyTorch v2.14.0）五张共 3404 条；ROCm 构建先跑 `hipify_all` 再用 HIP 编译器编同一份 `.cu`，注册在 `CUDA` 键上。
对不上的是语义，见下一页的 warp 宽度。
</aside>

<!-- v -->

### 名字对上了，warp 宽度对不上

![写死 warp 宽度的规约在更宽的 wavefront 上少做一轮](/img/in-post/multi-hardware-ecosystems-and-compatibility-warp-reduce.svg){: style="max-height: 460px"}

**写死 32 的规约在 64 线程的卡上只加了一半，RMSNorm 输出偏大 41%，不报错**

<aside class="notes" markdown="1">
图里用 8 个线程代表 64 线程的 wavefront（GFX9，MI300 一代）。平方和少一半，均值小一半，系数大 √2 倍。
hipify 不会替你改：`__shfl_xor_sync` 不在映射表里，vLLM 用 `csrc/core/cuda_compat.h` 的 `WARP_SIZE` 和两套 shuffle 宏处理。
</aside>

<!-- v -->

### 同一个 rms_norm，四条路径

![同一个 rms_norm 在四个平台上从层到 kernel 的路径](/img/in-post/multi-hardware-ecosystems-and-compatibility-rms-paths.svg){: style="max-height: 440px"}

**CUDA 与 ROCm 同名同键同源码；XPU 同名不同包；新卡只借用 `forward_oot` 这个入口**

<aside class="notes" markdown="1">
ROCm 上 `vllm_c.py` 先把超过 2 维或不连续的输入 reshape 成 2 维。XPU 不导入 `vllm._C`，`_C.rms_norm` 来自 `vllm_xpu_kernels._C`。
mycard：`TORCH_LIBRARY(_mycard)` 定义与 `_C.rms_norm` 同样的 schema，`TORCH_LIBRARY_IMPL(_mycard, PrivateUse1)` 挂实现；`@RMSNorm.register_oot` 登记子类 `MyCardRMSNorm`，`forward_oot` 里调用它。
</aside>

<!-- v -->

### 登记了不等于会走到

![插件的 RMSNorm 怎样被换上、怎样被打开](/img/in-post/multi-hardware-ecosystems-and-compatibility-custom-ops-switch.svg){: style="max-height: 400px"}

**单独打开要写类名 `+RMSNorm`；写 `+rms_norm` 只得到一条警告**

<aside class="notes" markdown="1">
`custom_ops` 没写时：用 Inductor 编译填 `none`，其他情况填 `all`。
没有 Inductor 后端的卡：`--enforce-eager`，手写 kernel 默认生效（每元素 4 B 对参考实现 36 B）。有的话：默认让 Inductor 融合（7 B 对 11 B）。
有没有 Inductor 后端看三张按设备名查的表：`device_interfaces`、`device_codegens`、`device_op_overrides_dict`；一张没登记就只能 `--enforce-eager`，或由平台类的 `get_compile_backend()` 给出插件自己的编译器。
</aside>

<!-- v -->

### 验收与排查

| 症状 | 先看哪里 |
|---|---|
| 没有 `Platform plugin mycard is activated` | 探测函数的返回值；抛异常会打一条 WARNING |
| RMSNorm 一直走参考实现 | DEBUG 日志：`Instantiating custom op`、`disabled custom ops` |
| `Invalid attention backend for mycard` | `get_attn_backend_cls` 没覆盖 |
| 能跑但很慢 | profiler 里的 `aten::_to_cpu` |
| CI 全绿 | 树内 kernel 测试在插件平台上全部 skip |

**验收三件事：登记对、真被选中、算得对**

<aside class="notes" markdown="1">
算得对：`forward_oot` 与 `forward_native` 比（bf16 atol 1e-3、rtol 1.6e-2）；bf16 累加平方和的 kernel 在 hidden 4096、全 1 输入上输出 4 而不是 1，hidden 8 时发现不了。
真被选中：测试里断言 `_forward_method` 是 `forward_oot`，配置要写 `custom_ops=["all"]`；整机上 `enabled custom ops` 里有 `RMSNorm`，profiler 里是 `_mycard::rms_norm`。
`register_linear_kernel` 认 8 种 kernel_type，只有 WFP8A16 一张表插件登记不进去。
五条设计原则各有反例：attention 没有参考实现，启动即报错；`is_rocm()` 345 行特判对插件平台全为假；`silu` 退回 CPU，decode 每步多约 1.8 ms。
</aside>

<!-- v -->

### CPU 回退做得了什么

**能算的搬到 CPU 算，view 搬不了**

![CPU 回退走一遍：silu 可以，view 不行（4 个数）](/img/in-post/multi-hardware-ecosystems-and-compatibility-cpu-fallback.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
回退把输入拷到 CPU、算完拷回。view 要和原张量共用显存，拷出去再拷回来就不是同一块了。
</aside>

---

## 12 · 一个理想的算子选择层

**主张：时间点不统一；契约、选择协议、树外登记统一**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 190}}}%%
%% 图：按《一个理想的算子选择层》的主张组织的算子层（设计主张，不是 vLLM 现有结构）
flowchart TB
    T1["头部模型：每家硬件一份"]
    T2["长尾模型：共用定义"]
    subgraph MID["选择点：按绑的东西分"]
        direction LR
        S1["不绑：构造或编译时"]
        S2["持久布局：加载时一次"]
        S3["本步属性：每次调用"]
        S4["图的形状：编译时"]
        S1 ~~~ S2
        S2 ~~~ S3
        S3 ~~~ S4
    end
    K["kernel 库：有 schema 的算子"]
    subgraph BASE["三项统一的底座"]
        direction LR
        B1["契约"]
        B2["选择协议"]
        B3["树外登记"]
        B1 ~~~ B2
        B2 ~~~ B3
    end
    T2 -- "经过选择点" --> MID
    T1 -- "不经过选择点" --> K
    MID -- "选中的实现" --> K
    K -. "和同一份参考语义比对" .-> BASE
    classDef head fill:#fff3e0,stroke:#b45309;
    classDef tail fill:#e3f2fd,stroke:#1565c0;
    classDef base fill:#e8f5e9,stroke:#2e7d32;
    class T1 head;
    class T2,S1,S2,S3,S4 tail;
    class K,B1,B2,B3 base;
```

<aside class="notes" markdown="1">
原文 /an-ideal-operator-selection-layer.html 第八章的总图，这里简化过。这一篇是设计讨论，不是源码分析：现状以 vLLM v0.35.0 为准、带出处；主张描述的东西 vLLM 里没有，也没有在真实的卡上测量过；原文第九章用一个 CPU 脚本走通了一张简化的候选表。
图里省掉的：选择协议和树外登记两项底座挂在选择点上（每个选择点同一种声明、记录与覆盖，插件从选择点加候选或换类）；头部模型绕过选择点，所以也绕过这两项，但落到 kernel 库以后仍受契约约束。「换整个类」的 `PluggableLayer` 与四格正交。MoE 层同时绑两样，出现在两格里。
五条主张：不做一套管全部算子的选择机制；每个算子一份契约写在算子旁边；各选择点共用一种接口形状；树外登记收成三种；分轨分的是决定权。
</aside>

<!-- v -->

### 现状：必然的差异来自绑的东西

| 绑什么 | 什么时候定 | v0.35.0 里的选择点 |
|---|---|---|
| 持久布局 | 构造或加载时，只定一次 | 低比特线性层、attention 后端、MoE 专家实现 |
| 本步属性 | 最早到调用时 | all-reduce、采样、MoE 分块参数 |
| 图的形状 | 编译时 | 融合 pass |
| 什么都不绑 | 哪个时间点都行 | `CustomOp`、vLLM IR |

**时间点由绑的东西决定，一套机制管不了三种时间点**

<aside class="notes" markdown="1">
原文第二、三章，事实。时间点还带出四项有理由的差异：有没有必定成功的兜底、能力检查要不要拆成启动时和每次调用两半、没选中的候选要不要常驻、用日志还是计数观测。
绑持久布局的三套都没有兜底：给 W4A16 加解量化兜底，`qkv_proj` 一次 decode 调用的权重访存下限约为原生 kernel 的 8.8 倍。
反过来的验证：ROCm 上的 `RDNAHybridW4A16LinearKernel` 能在运行中切换 kernel，因为两个 kernel 读同一份缓冲区。能不能晚定看布局是否相同。
MoE 层同时绑专家权重的布局和本步 token 数，v0.35.0 把它拆成两次定。
</aside>

<!-- v -->

### 为什么线性层只能选一次，all-reduce 能每次选

![八个选择点各能在哪一刻定](/img/in-post/an-ideal-operator-selection-layer-bind-time.svg){: style="max-height: 440px"}

**太早，要用的输入还不存在；太晚，依赖它的东西已经建好**

<aside class="notes" markdown="1">
原文第二章第 2 节。启动时不知道下一步有 5 个 token 还是 300 个，all-reduce 不能提前定。换线性层的 kernel 要重排全部权重，Llama 3 8B 的 4 bit 线性层权重约 3.5 GB，所以只在加载时排一次；不重排就换，读出来的数是错的，也不报错（《算子开发》/multiple-implementations-selection-and-fallback.html 有两种排法读错的例子）。
MoE 占两行：专家权重的布局在构造时定，本步的 token 数到调用时才知道。
all-reduce 的两个实现读写同一个普通张量，这一步用 A、下一步用 B 都对。
</aside>

<!-- v -->

### 现状：偶然的差异是同一件事的不同写法

| 同一件事 | v0.35.0 里各处的写法 |
|---|---|
| 能力声明 | 五种形式，只有两种带理由 |
| 部署者的覆盖入口 | 五个配置类、`additional_config` 加环境变量；能写完整顺序的只有已弃用的 IR |
| 选中了谁 | 线性层、attention、MoE 进同一张 info 级汇总表；LoRA、GDN 各打一行；`CustomOp` 只有 debug |
| 成功时的拒绝理由 | 线性层丢弃，attention 打在 debug 日志里 |
| 树外入口 | 十三个、四种形式，线性层、MoE、采样各有缺口 |

**时间点相同的几套机制写法也不同，只有这一类值得统一**

<aside class="notes" markdown="1">
原文第二、五、六章，事实。能力声明的五种形式：（能否，理由）二元组（线性层、MoE）、理由列表（attention）、布尔值（IR、all-reduce）、调用方判断（采样）、没有声明（`CustomOp`、LoRA）；线性注意力与 SSM 的检查写在层里，一套里混着三种。
H100 上 Llama 3 8B GPTQ 4 bit 的 `qkv_proj`：`CutlassW4A8LinearKernel` 拒绝（只支持 FP8 激活），`MacheteLinearKernel` 选中；默认日志的汇总表（`log_layer_backends`）里查得到选了 Machete，查不到 CutlassW4A8 为什么被拒：理由随函数返回被丢弃。
树外缺口：线性层九张表缺一张、只能追加到表尾；MoE 九个 oracle 只接了一个；采样没有入口，要改树内四处。
把层接到各平台实现上的壳有四套：`CustomOp`、vLLM IR（5 个算子，已弃用）、`PluggableLayer`（20 处登记）、`hw_agnostic` 下另一个同名的 `CustomOp`。用 `@CustomOp.register` 登记的共 48 个类、45 个名字，46 个继承前一个，2 个继承后一个。
</aside>

<!-- v -->

### 一次选择现在留下什么，应当留下什么

![qkv_proj 的一次选择现在留下什么，按主张留下什么](/img/in-post/an-ideal-operator-selection-layer-record.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文第五章。H100 上 Llama 3 8B GPTQ 4 bit 的 `qkv_proj`，七个候选只问了两个。右边的四个字段是主张三的选择记录，vLLM 里没有。排在选中者后面的候选不收，它们没有输给谁，只是没轮到。
每步才定的选择不写记录，只计数：4 张 H100 上 5 个 token 的 decode 步由 FlashInfer 接，300 个 token 的由 vLLM custom 接，1200 个 token 的由 PyTorch 对称内存接。
</aside>

<!-- v -->

### 同一份输出，两套容忍度，结论相反

![同一份 RMSNorm 输出按两套容忍度判](/img/in-post/an-ideal-operator-selection-layer-two-tolerances.svg){: style="max-height: 420px"}

**契约只写一份：容忍度跟着算子走，不跟着测试文件走**

<aside class="notes" markdown="1">
原文第四章。允许的差是 atol + rtol × |参考值|。小的数由 atol 决定，大的数由 rtol 决定，所以两套里没有哪一套更严。输出是示意的数，两套容忍度取自 v0.35.0：`tests/kernels/ir/` 的 `test_impls` 与 `tests/kernels/core/test_layernorm.py` 的 `test_rms_norm`。
</aside>

<!-- v -->

### 五条主张与各自的代价

| 主张 | 内容 | 代价 |
|---|---|---|
| 一 | 选择点的个数由绑的东西决定 | 无 |
| 二 | 每个算子一份契约，登记了就进比对 | 模型专属的融合算子也要交参考语义 |
| 三 | 各选择点共用一种接口形状 | 每个候选补理由；一次性的选择全部求值 |
| 四 | 树外登记收成加候选、换类、换模型 | 对外承诺更重；现有插件要迁移 |
| 五 | 分轨分的是决定权，两轨共用 kernel 与契约 | 头部模型的契约谁来检查没有着落 |

<aside class="notes" markdown="1">
原文第二到第七章，主张。两条限制来自 vLLM IR 的教训：不改变调用路径，不引入新的中间表示和 pass。
主张三统一的是数据的形状和去处，不是一个所有调用都要经过的入口；每步才定的选择只计数，开了 CUDA Graph 时记每个捕获尺寸选了谁。全部求值的上限：Llama 3 8B 32 层、每层 4 个线性层、7 个候选，最多 896 次 `can_implement`，耗时没有测过。
主张四里候选的位置：线性层的插件 kernel 只能加到表尾，H100 上 Machete 先接受就轮不到它；MoE 的 FP8 只能排在树内前面。主张是登记时能写「排在 Marlin 前面」。现有插件的迁移量：vllm-gaudi 一家有 26 处 `register_oot`。
主张五的事实背景：RFC #42770 把融合写进模型代码、模型代码按硬件分开，v0.35.0 里 20 个模型已有 37 个厂商子目录；RFC #44219 另起一套硬件无关的层。两轨能稳定共用的层级是 PyTorch 算子，不是 `vllm/model_executor/layers/` 下的层。
</aside>

<!-- v -->

### 一个选择点改完是什么样

![同一张候选表改造前后，三个层在三种情形下各选中谁](/img/in-post/an-ideal-operator-selection-layer-before-after.svg){: style="max-height: 440px"}

**默认的选择不变；能排顺序，插件能排到用得上的位置**

<aside class="notes" markdown="1">
原文 /an-ideal-operator-selection-layer.html 第九章。照 v0.35.0 的 mixed precision 表简化成四个候选，在 CPU 上把改造前后各跑一遍，说明的是协议走得通，不是真实 kernel 的精度和耗时。
改造前想先用 Marlin，只能禁掉 Machete，只有 Machete 能接的 C 层启动就报错。候选名拼错（`Machette`）：改造前照样选中 Machete，改造后启动就报错，并列出已登记的名字。
插件的 Acme 里有一处算错：选择协议发现不了，契约的比对抓得出来，误差 0.49，上限 0.04。
</aside>

<!-- v -->

### 落地第一步：三处小改动

| 顺序 | 改什么 | 落在哪 |
|---|---|---|
| ① | 线性层的选择循环返回选中的类和前面每个候选的理由 | `LinearKernelOracle`，#65978 |
| ② | 选中时把理由打出来，再加进 info 级汇总表 | `choose_mp_linear_kernel`、`log_layer_backends` |
| ③ | 其余 MoE oracle 照 FP8 打开树外入口 | `MoEKernelOracle.oot_backend`，#37753 |

**不加命令行参数，不改调用路径，落在已经开着的 issue 上**

<aside class="notes" markdown="1">
原文第十一章，是建议，上游没有这样的 PR。②的前一半只动一行：理由已经攒在 `failure_reasons` 里，返回时丢掉了。
先不做的：有序名单（要加命令行参数，和 `--linear-backend` 怎样共存要先定）；登记时写明位置（两个插件抢同一个位置时要有规则）；契约先在 `rms_norm` 一个算子上做；每步计数要先在 GPU 上测开销。
</aside>

<!-- v -->

### 这套主张站不住的地方

- vLLM IR 在四个评判条件上满足得最多，仍被弃用：调用路径多一层、多出一批 pass、被选的小算子在新模型里不再单独出现
- 选择协议本身是一层新抽象：公共的选择循环离「一层」只差一个名字
- 协议覆盖的长尾一轨正在重建；头部模型的契约测试没有执行机制
- 迁移成本没有估算；vLLM 里没有实现，也没有测量
- 上游在减少跨算子的公共抽象，只在 MoE、线性层内部抽公共代码
{: .fragments}

<aside class="notes" markdown="1">
原文第三章与第十章。IR 的代价：H100 上不开编译时一次 RMSNorm 调用经过 `CustomOp`、IR、PyTorch Dispatcher 三层选择；`passes/ir/` 下 3 个 pass 文件；`passes/fusion/` 下 9 个文件引用 IR 算子（8 个融合 pass 加 `matcher_utils.py`）；从 v0.28.0 到 v0.35.0 只从 2 个算子迁到 5 个，同一版本里用 `@CustomOp.register` 登记的类有 48 个。IR 没有尝试统一时间点，它的弃用不能当作「时间点不该统一」的证据。
上游的三件事：RFC #42770 把融合和分派写回模型代码；PR #63371 开始拆 vLLM IR；RFC #44219 另起一套隔离的层。同一时期一类算子内部的公共代码在增加：MoE 的 `MoEKernelOracle.try_backend`（#37753）、线性层的 `LinearKernelOracle`（#65978）。所以这套主张只能是不新增机制、在现有机制被修改时顺手对齐的那一种。
</aside>

<!-- v -->

### 协议对哪些选择点有用

**真有候选表的才有得选**

![选择协议对哪些选择点真有用](/img/in-post/an-ideal-operator-selection-layer-reach.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
线性层、attention、MoE 和 SSM 层里的 kernel 能带来实际变化，其余几处帮助很小。这是主张三收益的上限。
</aside>

---

## 贯穿线：同一个 RMSNorm 的十面

| 篇 | 看到的那一面 |
|---|---|
| 01 | 开编译由 Inductor 生成，不开编译是 `_C.rms_norm` / `_C.fused_add_rms_norm` |
| 02 · 03 | 训练多返回 32 KiB `rstd`；PyTorch 舍入一次，vLLM 参考实现舍入两次 |
| 04 · 05 | TP=2：pass 启用且编译区间上界未超限，匹配点走 FlashInfer；未融合由 Inductor 生成，eager 走 vLLM |
| 07 · 10 | float16 放宽到 atol 1e-2；融合变体被 Inductor 取代但还不能删 |
| 06 · 11 | 融合 all-reduce + RMSNorm 215 天；ROCm 优先用 AITER；新卡默认走参考实现，登记子类并打开 `custom_ops` 才走自己的 kernel |
| 12 | v0.35.0：两个测试目录两套容忍度，头部模型的测试手抄默认表的数 |

**契约只写一份：它才能在 Inductor、FlashInfer、AITER、新卡之间换来换去而结果可比**

<aside class="notes" markdown="1">
系列总结「RMSNorm 线」。同一个 RMSNorm 在《一个理想的算子选择层》之前的各篇里没有换过契约，换的是实现、选择、层和版本；那一篇指出「契约只写一份」在 v0.35.0 里还没有完全落实，并把它列为主张二。它的契约、登记在它名下的几个实现和开编译时默认走参考实现的原因在《算子开发》里。
线程数随 token 数在 1024、256 之间换（07）；torchtitan 换 `nn.RMSNorm` 约 1.1%（06）。
</aside>

---

## 贯穿线：锚点表的一格，每部分加一层

| 一格 | 契约 | 归属 | 换实现时什么失效 |
|---|---|---|---|
| decode 投影 | `F.linear`，62.7 FLOP/B | 厂商库 cuBLAS | 低比特选中即重排权重 |
| attention | 预分配 `output`，读分页 KV | 领域库（FA 分支） | 后端决定 KV 形状，构造时选一次 |
| KV 写入 | 原地写，-1 跳过补齐行 | 引擎专属 | 存储类型 5 → 23 种 |
| MoE | 不透明的 `moe_forward` | 框架在引擎，GEMM 在领域库 | 调优文件缺失只打警告 |
| 训练 SwiGLU | 返回新张量，存 448 MiB | 引擎专属（`fusions`） | FP8 保存带误差进梯度 |

<aside class="notes" markdown="1">
系列总结「锚点线」的八格取五格。换一家硬件时：attention 没有参考实现，插件不覆盖 `get_attn_backend_cls` 就报错；新卡上 `F.linear` 落到 `aten::addmm` 的 `PrivateUse1` 实现，没有就退 CPU；ROCm 上 MoE 由 AITER 提供。
「换实现时什么会失效」多半落在活得比进程长的东西上：编译缓存、调优文件、钉的版本、JIT 缓存。
同一格的归属会随配置换层（all-reduce + RMSNorm：TP=1 由 Inductor、eager 是 vLLM 自己的）。
</aside>

---

## 贯穿线：四个决定的判据与生态

| 决定 | 判据 | 在库与库、硬件与硬件之间 |
|---|---|---|
| 拆多细 | 《算子开发》：原语与复合算子为主，整层只在 MoE | 选择层没分出来，新卡就得改模型代码 |
| 放哪层 | 四层 + 六条判据，状态耦合优先 | 下沉三步、拿回四种程度 |
| 谁先谁后 | 《算子开发》：选择层四条件；08：四种选择策略 | 默认顺序由平台对象给出；12 的主张：时间点不统一，接口形状统一 |
| 承诺到哪一级一致性 | 一致性四级；正确性 CI 签字，性能靠人或自己立门禁 | 跨引擎各钉各的版本、各自回滚 |

<aside class="notes" markdown="1">
系列总结「判据线」。总纲说每个问题的答案都是「看情况」，这张表就是「看什么情况」：判据那一格可以逐条检查（拆多细、谁先谁后两行的判据由《算子开发》给出，其余在第二、三部分），最后一格说明它在更大的尺度上仍然成立，代价变成版本错配与按平台乘出来的测试。
</aside>

---

## 常见误区（一）

- 「一个算子就是一个 kernel」——一次调用可以展开成多个 kernel，多次调用也可以融成一个
- 「prefill 和 decode 是两套算子」——同一组调用，差在形状
- 「训推的算子不同，都因为形状不同」——prefill 的 M 和训练一样大，签名仍不同
- 「FP8 保存激活没有代价」——饱和与下溢进梯度
- 「用 Triton 写的就属于编译器层」——层由谁维护定义决定
- 「硬件亲和度高就该进厂商库」——状态耦合优先
{: .fragments}

---

## 常见误区（二）

- 「成批跑输出变了是 bug」——开了批不变仍不同才是
- 「vLLM 与 SGLang 能装进同一环境」——FlashInfer 各钉一个 `==`
- 「库里有了就算下沉了」——引擎删掉自己那份才算
- 「新卡缺算子就退 CPU」——每层都调的算子退 CPU，一步慢到秒级
- 「更快就可以成为默认」——还要异常输入、两种设置的测试和退回开关
- 「选择机制统一成一套就好了」——时间点由绑的东西决定，统一不了
{: .fragments}

---

## 各篇的一个核对点

| 篇 | 数字或线索 | 篇 | 数字或线索 |
|---|---|---|---|
| 01 | 62.7 vs 2294，拐点 295 | 07 | bf16 rtol 1.6e-2；逐位慢 2.4–2.9× |
| 02 | 672 / 448 / 224 MiB | 08 | 369 个 JSON、34 种 GPU；门禁上下 5% |
| 03 | 2493 vs 62.9 | 09 | 0.7.6 多编 13.5 分钟；320.8 → 204.9 MiB |
| 04 | 14 / 8 / 4 / 2 / 1.5 周；149 天 | 10 | `core` 193 条；三种接法 |
| 05 | 6 / 8 个参数；5 → 23 种 | 11 | 12 个算子；CPU 回退 1.1 s / 步 |
| 06 | 215 天；35 次改钉 | 12 | 十一套机制、十四个选择点；兜底 8.8 倍 |

<aside class="notes" markdown="1">
系列总结「必须脱口而出的数字」：算术强度公式与 H100 拐点 295；fused AdamW 28 B 对 foreach 80 B；2585 个 schema、209 条 `backward`、688 条求导规则；18 × 1920 次测量、94 个带 `triton_version`、9 个拼不出；8 个外部项目（7 + 1）；低比特 110 个条目；绑的东西四类、能力声明五种形式、十三个树外入口、20 个模型 37 个厂商子目录。
</aside>

---

## 下一步

- **前置**：《算子开发》——一个算子怎样实现、接进引擎、多个实现怎样选、怎样排障
- **往下**：《GPU Kernel 工程》——怎样写一个快的 kernel；《PyTorch 深度实践》——schema、DispatchKey、`torch.library`
- **往旁**：《大模型推理系统揭秘》——调度、KV cache、Platform 抽象；《大规模训练工程》——并行策略与显存账
- **通信与量化**：《通信与互联》——NCCL 的算法与通道；《高效推理与压缩》——GPTQ、FP8 / FP4 的精度取舍
- **训推不一致的算法侧**：《RL 后训练基础设施》——重要性采样修正
- [《系列总结与通关自测》：RMSNorm 通关任务](/operator-engineering-series-recap-and-self-test.html#rmsnorm-capstone)

<aside class="notes" markdown="1">
本系列在地图上的位置：AI-Infra 学习地图计算栈的「框架与算子库」，排在《算子开发》之后。先做[《扩展 PyTorch（上）——C++ 扩展与自定义算子》中的 Python 实现](/extending-pytorch-cpp-extensions-and-custom-operators.html#三阶段一python-实现)，再用 CPU 跑 RMSNorm 通关任务。
四份验收产物：参考实现、两个 provider 与反例；热路径覆盖表与可失败的性能门禁；两个消费方共享的契约检查与支持矩阵；改默认、回滚验证和删除条件。CPU 只验机制，真实性能另在目标卡上测；生态案例以推理为主。
</aside>
