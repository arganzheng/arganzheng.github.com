---
layout: post
series: operator-development
title: "算子开发（17）：多实现的选择与回退"
subtitle: "Multiple Implementations: Selection, Fallback and Operator Granularity"
tags: [Operator, Kernel, vLLM, Quantization, Architecture, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-08-31
---

> **更新 @2026-12-19**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

同一个算子常常有好几个实现：不同的 GPU、不同的数据格式、不同的大小，各有各的快法。总要有一段代码决定**这一次用哪个**。这段代码叫**选择层**。

前面各篇里，每类算子都带着自己的一套选择办法，看上去五花八门。这一篇把它们放在一起，回答三个问题：

> **选择有时只做一次，有时每步都做，由什么决定？[^q0] 一个好的选择层要满足哪几条，vLLM 的各套做到了几条？[^q1] 首选的做不了，什么时候该悄悄换一个，什么时候该报错？[^q2]**

读完本文，应该能看懂任何一套选择机制，并自己写一个。

## 一、总览

本文从**一次具体的选择**讲起，再讲什么时候选、怎样算选得好、选不到怎么办，然后自己写一个。最后两章讲边界：算子拆多细，和没有写进选择层的选择。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从一次选择到自己写一个选择层
flowchart TB
    C2["<b>一次选择（第二章）</b><br/>• 一个 4 bit 线性层在 H100 上选到谁<br/>• 五个问题"]
    C3["<b>什么时候选（第三章）</b><br/>• 绑了什么，决定能多早、多晚<br/>• CUDA Graph 会改变时间<br/>• all-reduce 与采样：每次才选"]
    subgraph GA["怎样算选得好（第四、五章）"]
        direction TB
        C4["<b>四个条件（第四章）</b><br/>• 候选、能力、兜底、可查<br/>• 各套机制做到几条"]
        C5["<b>回退（第五章）</b><br/>• 悄悄换、告警还是报错<br/>• 兜底的代价<br/>• 三个问题走到底"]
        C4 -- "最难的一条" --> C5
    end
    C6["<b>自己写一个（第六章）</b><br/>• 候选表、选择函数、返回的结果<br/>• 每次调用选：只计数<br/>• 接回 vLLM"]
    subgraph GB["边界（第七、八章）"]
        direction TB
        C7["<b>算子拆多细（第七章）</b><br/>• 原语、复合算子、整层算子<br/>• 粒度决定要选几次"]
        C8["<b>没写进选择层的选择（第八章）</b><br/>• 写在模型、C++、环境变量里<br/>• 三个判断问题"]
        C7 --> C8
    end
    C2 -- "拿同样的问题去问每一套" --> C3
    C3 --> GA
    GA -- "照着做" --> C6
    C6 -- "候选本身从哪来" --> GB
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    classDef c fill:#e8f5e9,stroke:#2e7d32
    classDef d fill:#f3e5f5,stroke:#6a1b9a
    class C2,C3 a
    class C4,C5 b
    class C6 d
    class C7,C8 c
```

**说明**：

- **一次选择**：沿一张表问下去，谁先说能做就选谁（[第二章](#二一次选择)）。
- **什么时候选**：三类算子，三种时间（[第三章](#三什么时候选)）。
- **选得好 ① 四个条件**：没有一套全部做到（[第四章](#四一个好的选择层要满足四条)）。
- **选得好 ② 回退**：三个问题走到底，就知道该安静还是该报错（[第五章](#五选不到时悄悄换还是报错)）。
- **自己写一个**：把前面的规则写成代码（[第六章](#六自己写一个选择层)）。
- **边界 ① 拆多细**：算子的大小决定要选多少次（[第七章](#七算子拆多细)）。
- **边界 ② 越层**：选择散落在别处时有什么代价（[第八章](#八没有写进选择层的选择)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一次选择 | 同一层，两种 GPU<br/>五个问题 |
| 三 | 什么时候选 | 绑了什么<br/>共用一份布局就能随时换（例：FP8 块量化）<br/>一次启动里的先后<br/>CUDA Graph 与编译<br/>各套机制一览<br/>all-reduce 与采样 |
| 四 | 四个条件 | 逐条解释<br/>各套机制对照<br/>满足三条仍被弃用的 vLLM IR |
| 五 | 回退 | 每步的回退<br/>启动时的回退<br/>兜底的代价<br/>怎样决定 |
| 六 | 自己写一个选择层 | 构造时选<br/>每次调用选<br/>怎样测<br/>接回 vLLM |
| 七 | 算子拆多细 | 三种大小<br/>QK-Norm 的两种写法<br/>整层的 MoE |
| 八 | 没有写进选择层的选择 | 模型代码、C++、环境变量<br/>三个判断问题 |
| 九 | 本文小结 |  |
| 十 | 自测 | 10 道题 |
| 十一 | 附录 | 按机制查<br/>执行方式的影响<br/>换整块代码的两套机制<br/>C++ 分派源码 |

表：本文的章节安排

训练侧的例子对着 PyTorch v2.14.0、Megatron-LM core_v0.21.0 和 Transformer Engine v2.22.0。

## 二、一次选择

### 1. 同一层，两种 GPU

例子是 Llama 3 8B 的 [GPTQ](# "tip: 一种训练后量化方法，把训练好的权重量化到 4 bit 或 8 bit。") 4 bit 版本。它的 `qkv_proj` 是一个权重 4 bit、激活 bf16 的线性层，每 128 个权重共用一个 scale。能算它的 kernel 在 CUDA 上登记了七个，排成一张表：

![同一个线性层在 H100 与 B200 上沿候选表的选择](/img/in-post/multiple-implementations-selection-and-fallback-same-layer-two-gpus.svg)

图里省去了类名后面的 `LinearKernel`；90、100 是 GPU 的版本号。各个 kernel 见[《低比特线性层》](/low-bit-linear-layer-operators.html)。

### 2. 五个问题

这一次选择里，有五件事要有人回答。之后看任何一套机制，都拿这五个问题去问：

| 问题 | 这个例子里的答案 |
|---|---|
| 候选登记在哪，按什么排 | 源码里的一张表，每个平台一张，快的在前 |
| 谁说能不能做 | 候选自己：`is_supported` 看 GPU，`can_implement` 看这一层 |
| 几个都能做时取谁 | 第一个 |
| 全都不能做怎么办 | 抛 `ValueError`，写明每个候选为什么不行 |
| 怎样知道选了谁 | 启动日志里的汇总表，或者读层上的 `quant_method.kernel` |

表：一次选择里的五个问题

除了这五个，还要问一句**这次选择发生在什么时候**。选中 Machete 以后，权重马上被重排成它的排法，别的 kernel 就读不了了。所以这次选择只能做一次。

## 三、什么时候选

### 1. 绑了什么，决定什么时候能定

一个实现要正确运行，常常依赖自己之外的东西：一块按它的规矩排好的权重，一块按它的形状分配的 KV cache，或者这一步的消息有多大。这叫它**绑**了什么。

![三类选择各在什么时候能定](/img/in-post/multiple-implementations-selection-and-fallback-when-decidable.svg)

第一类为什么不能晚？看权重按不同排法存时会发生什么：

![同一份权重的两种排法与读错的结果](/img/in-post/multiple-implementations-selection-and-fallback-layout-mismatch.svg)

### 2. 候选 kernel 共用一份布局，就能随时换

上面的限制有一个例外。两个 kernel 如果读的是**同一份字节**，就不用重排：

![两个 kernel 读同一份 4 bit 权重](/img/in-post/multiple-implementations-selection-and-fallback-shared-layout.svg)

**图里的字节怎样算出来**：每个权重先加 8，变成 0 到 15，正好是一位十六进制；两个装一个字节，靠前的放低位。

| 两个权重 | 各加 8 | 写成十六进制 | 靠前的在低位，拼成 |
|---|---|---|---|
| 3、−1 | 11、7 | b、7 | `0x7b` |
| 2、0 | 10、8 | a、8 | `0x8a` |
| −4、5 | 4、13 | 4、d | `0xd4` |
| 1、−2 | 9、6 | 9、6 | `0x69` |

表：8 个 4 bit 权重怎样装进 4 个字节

一次读 4 个字节时，先存的在低位，读出来是 `0x69d48a7b`。从最低位开始每 4 位取一个、减去 8，得到的还是 3、−1、2、0、……，和一个字节一个字节读一样。

所以要看的是**候选之间共不共用一份布局**，不是这类算子有没有布局。同样的例子还有：

- MoE 层的 `TritonOrDeepGemmExperts`：两个实现读同一种摆法的专家权重。设了 `VLLM_USE_DEEP_GEMM_E8M0=0`，每步按形状选；默认是 1，scale 在加载时就处理成 DeepGEMM 专用的形式，于是固定用 DeepGEMM，不再切换（[《MoE 层（下）》](/moe-layer-operators-selection-and-integration.html#5-其他每步才定的事)）；
- 线性注意力的 GDN 层：prefill 和 decode 用不同的 kernel，读写同一份状态。

它们都把切换藏在一个候选的内部。对选择层来说，还是只选了一次。

#### 2.1 走一遍：FP8 块量化线性层，启动时选类，每步再按行数分

换成 FP8 版本的模型，每 128 × 128 个权重共用一个 scale（按块量化）。这种层在 CUDA 上有八个候选，表头那个自己又包着两个库：

| 顺序 | 候选 | 来源 |
|---:|---|---|
| 1 | `FlashInferFp8DeepGEMMDynamicBlockScaledKernel` | FlashInfer 与 DeepGEMM 两个外部库 |
| 2 | `DeepGemmFp8BlockScaledMMKernel` | DeepGEMM |
| 3 | `CutlassFp8BlockScaledMMKernel` | vLLM 自己的 CUTLASS kernel |
| 4 | `B12xFp8BlockScaledMMKernel` | 可选安装的外部包 `b12x` |
| 5 | `MarlinFP8ScaledMMLinearKernel` | vLLM 自己的 Marlin kernel |
| 6 | `HummingFP8ScaledMMLinearKernel` | 可选安装的外部包 `humming` |
| 7 | `TritonFp8BlockScaledMMKernel` | vLLM 自己的 Triton kernel |
| 8 | `BlockWiseTorchFP8ScaledMMLinearKernel` | PyTorch 原语 |

表：CUDA 上 FP8 块量化线性层的候选顺序（vLLM v0.35.0，`_POSSIBLE_FP8_BLOCK_KERNELS`）

`qkv_proj`（输入 4096、输出 6144）从启动到每一步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：FP8 块量化线性层怎样选到实现（vLLM v0.35.0）
flowchart TB
    S["<b>启动时：init_fp8_linear_kernel</b><br/>• 沿候选表从前往后问<br/>• 先查 is_supported：硬件和安装<br/>• 再查 can_implement：形状和类型"]
    C1{"第 1 项：两个库都说能做吗"}
    K1["<b>FlashInferFp8DeepGEMM…</b><br/>• 例：H100<br/>• 两个库读同一份权重，重排一次"]
    C2{"第 2 项能做吗"}
    K2["<b>DeepGemmFp8BlockScaledMMKernel</b><br/>• 例：B200。FlashInfer 的这个 kernel 只有 H100 能用，第 1 项整个落空"]
    K3["<b>接着问第 3 到 8 项</b><br/>• 全不能做就抛 ValueError"]
    M{"这一步 M 小于 32 吗"}
    FI["<b>FlashInfer</b><br/>• 直接收 bf16 激活<br/>• 例：16 行"]
    DG["<b>DeepGEMM</b><br/>• 先把激活量化成 FP8<br/>• 例：64 行"]
    S --> C1
    C1 -- "是" --> K1
    C1 -- "否" --> C2
    C2 -- "是" --> K2
    C2 -- "否" --> K3
    K1 -- "之后每次前向" --> M
    M -- "是" --> FI
    M -- "否" --> DG
```

**说明**：

- **组合候选要两边都能做**。它的 `is_supported` 和 `can_implement` 把两个库各问一遍，有一个不行就整个不行；
- **按 32 行分是为了精度，不是速度**。源码的文档字符串写着：DeepSeek-V3.1 在 M ≥ 32 时用 FlashInfer，GSM8K 只有 88%，用 DeepGEMM 是 95%。写这类组合候选时，分界不能只按快慢定；
- **分支写成 `torch.cond` 而不是 `if`**，`torch.compile` 才能把两条路都记进图里。设了 `VLLM_BATCH_INVARIANT` 时不分支，一律用 DeepGEMM；
- **日志只说到第 1 项的类名**。每一步用了哪个库，要看这一步有几行，或者看时间线。

### 3. 一次启动里的先后

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：一次 vLLM 启动中各套选择机制在何时做决定，以及决定之后被固化的东西（v0.35.0）
flowchart TB
    S0["<b>导入与 worker 启动</b><br/>• 按硬件分开的模型目录：按平台导入某一家的模型实现<br/>• 平台插件用 register_oot 登记替换类<br/>• all-reduce：CudaCommunicator 逐个构造候选，探测硬件<br/>• vLLM IR：装优先级表"]
    S1["<b>构造模型</b><br/>• PluggableLayer：实例化时把层的类换成插件登记的<br/>• CustomOp：选一个 forward_* 方法存起来<br/>• 低比特线性层：选 kernel 类<br/>• attention：选后端类<br/>• 线性注意力与 SSM：层类型定后端，构造函数里选 prefill kernel<br/>• MoE：选专家实现<br/>• 通信与 GEMM 的重叠：maybe_init_gemm_rs_ar 定能不能用，每个投影层 can_run"]
    S2["<b>加载权重之后</b><br/>• 线性层的权重按选中的 kernel 重排<br/>• MoE 的专家权重按选中的后端转换，拼装 kernel<br/>• 构造 LoRA 管理器：按平台选 PunicaWrapper，层换成 *WithLoRA，分配槽位"]
    S3["<b>编译（开编译时）</b><br/>• 融合 pass：按模式把一段子图换成融合 kernel，每个 token 数范围一次<br/>• vLLM IR：在图上把算子换成选中的实现"]
    S4["<b>分配 KV cache、捕获 CUDA Graph</b><br/>• KV cache 的布局和块大小按选中的后端定<br/>• 图内的每步选择在捕获时走一遍，结果录进图里<br/>• LoRA 按档位各录一份图"]
    S5["<b>每一步</b><br/>• all-reduce：按消息大小走判断链<br/>• 通信与 GEMM 的重叠：按 token 数选融合或不融合<br/>• MoE：按 token 数查分块参数<br/>• LoRA：重建编号表<br/>• 线性注意力与 SSM：按 batch 的组成选 decode kernel<br/>• 采样：有草稿 token 走拒绝采样，否则按这一批请求的参数选融合或分步"]
    S0 --> S1
    S1 -- "选择结果改写持久布局" --> S2
    S2 --> S3
    S3 --> S4
    S4 -- "之后只剩绑本步属性的选择" --> S5
```

**说明**：

- 图里有两个名字还没讲过。**vLLM IR** 是给一个算子登记多个实现、按优先级表挑的一套机制，已弃用，见[《算子接入》](/operator-integration-pytorch-and-vllm.html#4-多一层的写法vllm-ir已弃用)；**融合 pass** 是编译时把图里相邻几个算子换成一个融合 kernel 的步骤，见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#五vllm-自己的融合-pass)；
- 越往下，前面的选择固定得越深：权重重排了，KV cache 分好了，图也录好了。想改靠前的选择，就要重新加载；
- 有几类算子**同时绑两样，就拆成两次选**。MoE 构造时选专家实现，每步再按 token 数查分块参数；LoRA 在构造 LoRA 管理器时（基座权重处理完之后）定 kernel，每步重建「哪个 token 用哪个 adapter」的编号表。

### 4. CUDA Graph 和编译会改变时间

「每步都选」有个前提：每一步都真的执行那段 Python。回放 [CUDA Graph](# "tip: 把一串 kernel 录下来，之后一次调用整串回放。回放时不执行 Python。") 时不执行 Python，于是：

![不录与录 CUDA Graph 时各在什么时候选](/img/in-post/multiple-implementations-selection-and-fallback-capture-choice.svg)

编译也会把选择提前：小批量的 all-reduce 和后面的 RMSNorm，编译时就换成了一个融合 kernel，运行时不再选。六项「每步选」在各种执行方式下的情形，见[附录](#2-执行方式怎样改变每步选)。

### 5. 各套机制一览

| 机制 | 看什么来选 | 绑什么 | 什么时候选 | 能在运行中换吗 |
|---|---|---|---|---|
| [`CustomOp`](/operator-integration-pytorch-and-vllm.html#2-注册构造时选方法调用) | 平台 | 不绑 | 构造层时 | 原理上能 |
| [低比特线性层](/low-bit-linear-layer-operators.html) | 权重格式、硬件 | 权重的排法 | 构造层时 | 不能 |
| [LoRA](/lora-operators.html#2-v0350-里的选择点) | 平台 | 平台 | 构造 LoRA 管理器时（基座权重处理完之后）定 kernel<br/>每步重建编号表 | kernel 不换，只换数据 |
| [attention 后端](/attention-backends-selection-and-integration.html#二什么时候选哪种后端) | 平台、模型配置 | KV cache 的排法 | 构造层时 | 不能 |
| [线性注意力与 SSM](/linear-attention-and-ssm-prefill-and-decode-kernels.html#5-判断表) | 层的类型、开关；batch 的组成 | 层的类型<br/>这一批的组成 | 构造时定后端和 prefill kernel<br/>每步选 decode kernel | decode kernel 能 |
| [MoE 层](/moe-layer-operators-selection-and-integration.html#三构造时怎样选出专家实现) | 量化格式、硬件；token 数 | 专家权重的排法<br/>这一步的 token 数 | 构造时选专家实现<br/>每步查分块参数 | 分块参数能 |
| [all-reduce](/communication-operators-all-reduce-and-overlap.html#五每次调用怎样选) | 消息大小 | 这一次消息的大小 | 每次调用 | 能 |
| [采样](/sampling-operators.html#2-五个请求一个一个加进来) | 温度、`seed` 等采样参数，有没有草稿 | 这一批请求的参数 | 每步 | 能 |
| [融合 pass](/operator-runtime-and-troubleshooting.html#五vllm-自己的融合-pass) | 图里有没有这个模式 | 图里相邻的几个算子 | 编译时 | 不能，要重新编译 |
| [PyTorch 优化器](/fused-optimizer-operators.html#3-没有指定时默认用哪种) | 参数的类型与设备 | 不绑 | 构造优化器时 | 原理上能 |
| [Megatron-LM 优化器](/fused-optimizer-operators.html#2-megatron-lm按导入是否成功在三个库之间回退) | 装了哪个库 | 不绑，看装了哪个库 | 导入时 | 不能 |
| [FP8 训练的 recipe](/low-precision-training-operators.html#十te-的实现与怎样选) | GPU 的算力 | delayed 绑历史，其余不绑 | 进入 `autocast` 时 | 能 |

表：各套选择机制看什么、绑什么、什么时候选、能不能换

最后一列可以这样判断：**看它有没有留下按自己格式存的东西**。线性层留下了重排过的权重，attention 留下了 KV cache，都不能换；采样什么都不留，每步都能换。

每一套的结果存在哪、改写了什么，见[附录](#1-按机制查)。

**另有两套不选 kernel，换的是整块代码**：`PluggableLayer` 让仓库外的硬件插件换掉整个层的类；`vllm/models/` 下按硬件厂商分目录，各放一份完整的模型。见[附录](#3-pluggablelayer-与按硬件分开的模型目录)。

### 6. 每次才选的两个例子：all-reduce 与采样

表里每次都选的两类，[all-reduce](/communication-operators-all-reduce-and-overlap.html#五每次调用怎样选) 和[采样](/sampling-operators.html#五每步怎样选实现)，算的东西毫无关系，选的办法却一样：

| | all-reduce | 采样 |
|---|---|---|
| 看什么来选 | 这次要传多少数据 | 这一批请求带了什么参数，有没有草稿 |
| 启动时定什么 | 哪些实现在这台机器上能用 | 有没有融合采样可用 |
| 每次怎么问 | 逐个问候选「你接不接」 | 调用方统一看四个条件 |
| 都不行时用谁 | NCCL | 过滤 + Gumbel |
| 判断读什么 | 张量的形状和大小 | CPU 上的 NumPy 数组 |

表：all-reduce 与采样的选择

共同的做法是**分两级**：能在启动时排除的先排除掉，留到每次的只有真正要看输入的那一点，而且这一点不碰 GPU，不用等它算完。

不同的是候选的代价。all-reduce 的每个候选都要预先占一块自己的通信缓冲区；采样的候选只是代码。另外 all-reduce 在 CUDA Graph 里，录进图之后就不再问了；采样在图外，每步都真的问。

## 四、一个好的选择层要满足四条

### 1. 哪四条

1. **候选排好序，部署者能改**。平台的维护者知道自己的硬件上谁快，给默认顺序；部署者知道自己的负载，要能改；
2. **候选自己说能不能做**。条件写在实现旁边，加一个新实现就只改一处。不随调用变的（GPU 版本）和随调用变的（消息大小）最好分开，每次调用只剩几次比较；
3. **表尾有一个一定能成的**。通常就是参考实现，这样选择永远不会落空；
4. **查得到选了谁**。还要说得出为什么没选更靠前的那个。

拿 H100 上的 `qkv_proj` 逐条看，vLLM v0.35.0 的线性层做到了哪些：

| 条件 | 满足时 | 不满足时 | v0.35.0 的线性层 |
|---|---|---|---|
| 顺序能改 | 部署者写「先 Marlin，再 Machete」，这一层就选 Marlin | 想用 Marlin，只能把排在它前面的 Machete、Humming 都禁掉 | 不满足 |
| 自己说能不能做 | 加一个 kernel，只写它自己的 `can_implement`，选择循环一行不动 | 循环里写着 `if 名字 == "Machete"`，每加一个都要改循环 | 满足 |
| 有兜底 | 换成输入维 4000 的层，前面的都做不了，也能起得来，只是慢 | 启动时抛 `ValueError` | 不满足 |
| 查得到 | 日志写着：选了 Machete；CutlassW4A8 只接 FP8 激活，跳过 | 只知道慢，不知道是谁在跑 | 一半：选了谁有，为什么跳过没有 |

表：四个条件在同一个 `qkv_proj` 上看到什么（vLLM v0.35.0）

### 2. 各套机制做到了几条

![七套选择机制对照四个条件](/img/in-post/multiple-implementations-selection-and-fallback-four-conditions.svg)

**说明**：

- **改顺序最难做到**。多数机制只让部署者删掉候选或者指定一个，没法说「先试 Marlin，不行再用 Machete」；
- **没有兜底的，都是绑布局的**。要兜底就得再有一种通用的排法，代价见第五章；
- **启动时选的都查得到结果，差在理由**。attention 和 MoE 在 debug 日志里写了每个候选为什么被拒，线性层选成功时把理由丢了；
- **每步才选的最难查**。选择每步都在变，不可能每步打日志，缺的是计数。

全部机制逐条的答案在[附录](#1-按机制查)。

### 3. 找到第一个就停，还是全都问一遍

第四条要两样东西：选了谁、为什么。

**选了谁**：v0.35.0 加载完模型，会在 info 级打印一张汇总表，把 attention、线性层、MoE 各层选中的后端按名字合并列出来。文中这个模型在 H100 上是这样：

```text title="layer_backends.py 的输出（用 vLLM v0.35.0 的格式函数生成；层名和选中的类按本文的例子填，没有启动 vLLM）"
Backends selected for LlamaForCausalLM (<模型名>):
  layer     | count | backend                  | modules
  attention |    32 | FLASH_ATTN               | model.layers.[0-31].self_attn.attn
  linear    |     2 | unquantized [w=bfloat16] | model.embed_tokens, lm_head
  linear    |   128 | MacheteLinearKernel      | model.layers.[0-31].self_attn.{qkv_proj,o_proj}, model.layers.[0-31].mlp.{gate_up_proj,down_proj}
```

它只收这三类层，`CustomOp`、LoRA、融合 pass 和每步才选的都不在里面。

**为什么**：能不能说出来，取决于选择循环怎样写：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：两种选法：choose_mp_linear_kernel 的首个命中与 CUDA 上 get_attn_backend_cls 的全部求值（vLLM v0.35.0）
flowchart LR
    subgraph FIRST["首个命中：choose_mp_linear_kernel"]
        direction TB
        F1["<b>取表中下一个候选</b>"]
        F2{"三道检查都通过吗"}
        F3["<b>返回这个候选</b><br/>• 已记下的理由丢弃"]
        F4["<b>记一条理由</b>"]
        F5["<b>表跑完</b><br/>• 拼接全部理由，抛 ValueError"]
        F1 --> F2
        F2 -- "是" --> F3
        F2 -- "否" --> F4
        F4 -- "还有候选" --> F1
        F4 -- "没有了" --> F5
    end
    subgraph ALL["全部求值：get_attn_backend_cls"]
        direction TB
        A1["<b>逐个调用 validate_configuration</b><br/>• 合格的进 valid_backends_priorities<br/>• 不合格的理由进 invalid_reasons"]
        A2{"有合格的后端吗"}
        A3["<b>取排位最靠前的</b><br/>• debug 日志列出全部合格的后端<br/>• debug 日志列出每个被拒后端的理由"]
        A4["<b>抛 ValueError</b><br/>• 消息里是每个后端的理由"]
        A1 --> A2
        A2 -- "有" --> A3
        A2 -- "没有" --> A4
    end
    FIRST ~~~ ALL
```

找到第一个就停，省事，但选成功时前面的理由都丢了，部署者看不到「为什么没用更快的那个」。全都问一遍，多花几次检查，成功时也能解释。attention 后端用的是后一种，所以它在 debug 日志里的理由最全。

### 4. 满足了三条，仍被弃用

vLLM IR 是专门为「一个算子多个实现」设计的，四条里做到最多，上游却决定去掉它。

> [!NOTE] vLLM IR 为什么被弃用
> [RFC #42770](https://github.com/vllm-project/vllm/issues/42770) 给的理由是：为了不直接改模型代码，攒了太多抽象和编译 pass，代码变得不透明、难以优化。之后新模型按硬件厂商各写一份，融合直接写在模型里。

**这四条只评「选择层做得好不好」，不评「这里该不该有一个选择层」**。每家硬件一份模型代码以后，同一份代码里要选的东西少了，这一层就成了多余的。

## 五、选不到时：悄悄换，还是报错

### 1. 每步都可能发生的：悄悄换，记个数

![四步里按行数在两个实现之间选择](/img/in-post/multiple-implementations-selection-and-fallback-per-call-fallback.svg)

选择的代码很短：

```python title="vllm/model_executor/layers/fused_moe/experts/triton_deep_gemm_moe.py：TritonOrDeepGemmExperts（v0.35.0，节选）"
def _select_experts_impl(
    self,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> mk.FusedMoEExpertsModular:
    if is_deep_gemm_e8m0_used() or _valid_deep_gemm(hidden_states, w1, w2):
        return self.experts
    else:
        return self.fallback_experts
```

图里只看了行数这一条。`_valid_deep_gemm` 还要求 N、K 也是对齐数的倍数，权重是 FP8、各张量连续；N 不超过 512 时也换成 Triton，因为那时 Triton 更快。有一条不满足，这一步就换。

vLLM 没有计数，只在 debug 级别打一次 `DeepGemm disabled …`。看到它，只说明**至少有一步**换过；想知道占多大比例，得录时间线来数。

### 2. 启动时只发生一次的：说清楚

| 情形 | vLLM 或框架怎样做 |
|---|---|
| 线性层的候选全都不行，没有兜底 | 抛 `ValueError`，列出每个候选的理由 |
| NVFP4 线性层走到慢的模拟实现 | 打 warning，列出前面每个候选的理由 |
| FlashInfer 的融合采样用不了 | 打 warning，改用分步采样 |
| Megatron-LM 没装 TE，换成 Apex | 什么都不说；两个都没装才告警 |

表：启动时回退或报错的几个例子

### 3. 部署者点名要的：做不了就报错

- `--attention-backend`、`--moe-backend` 指定的做不了，vLLM 直接报错，不换别的；
- PyTorch 优化器显式写 `fused=True` 而参数不满足，抛 `RuntimeError`；不写时才悄悄用别的。

悄悄换掉，部署者会以为自己在用想要的那个，性能、数值却都来自别的实现。几个反例要留意：

- `--linear-backend` 指定的后端在这种格式里没有 kernel，只告警一次就换；
- `--gdn-prefill-backend` 指定的不满足条件，告警后换成 Triton；
- 在 CPU 上写 `--attention-backend FLASH_ATTN`，只打一行 info，照样用 CPU 的后端。

### 4. 兜底有多贵

为什么线性层宁可报错，也不放一个「先解量化成 bf16 再乘」的兜底？

![原生 4 bit kernel 与解量化兜底的读写量](/img/in-post/multiple-implementations-selection-and-fallback-dequant-bytes.svg)

三行账（`qkv_proj` 是 4096 × 6144，共 2517 万个权重）：

| | 读写什么 | MB |
|---|---|---|
| 原生 4 bit kernel | 读 4 bit 权重 12.58，读 scale 0.39（每 128 个权重一个，2 字节） | 12.98 |
| 解量化多出来的 | 写一份 bf16 权重 50.33，乘的时候再读回来 50.33 | 100.66 |
| 解量化兜底合计 | 113.64 ÷ 12.98 ≈ 8.8 倍 | 113.64 |

表：`qkv_proj` 算一次要搬的字节

带着八九倍的延迟上线，不如启动时就告诉部署者换格式或换硬件。

还有一种代价更隐蔽：**兜底越可靠，首选的坏了就越没人发现**。没装 FlashInfer 时，all-reduce 每次都落到判断链后面的实现，部署者只觉得「比预期慢一点」。

### 5. 三个问题走到底

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：选择失败时该静默回退、告警回退还是报错
flowchart TB
    Q1{"部署者点名要的吗"}
    Q2{"每次调用都可能发生吗"}
    Q3{"有一定能成的兜底吗"}
    R1["<b>报错</b>"]
    R2["<b>悄悄换，记个数</b><br/>• all-reduce<br/>• 关掉 E8M0 后，MoE 的 DeepGEMM 与 Triton"]
    R3["<b>换成兜底，打 warning</b><br/>• 写明是哪一层、为什么<br/>• NVFP4 的模拟实现"]
    R4["<b>报错，列出全部理由</b><br/>• 4 bit 线性层"]
    Q1 -- "是" --> R1
    Q1 -- "不是" --> Q2
    Q2 -- "是，正常情形" --> R2
    Q2 -- "不是，启动时只选一次" --> Q3
    Q3 -- "有" --> R3
    Q3 -- "没有" --> R4
```

## 六、自己写一个选择层

### 1. 构造时选

选择函数沿候选表问下去，每一行有三种走法：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：自己写的选择函数 choose：沿候选表问，留下理由，选不到就报错
flowchart TB
    A["<b>取候选表的下一行</b><br/>• 点名了就只看那一个"]
    B{"被禁用了吗<br/>GPU 版本对吗<br/>can(cfg) 说能做吗"}
    C["<b>记一条（名字，理由）</b><br/>• 放进 skipped"]
    D["<b>返回 Choice</b><br/>• 选中的名字<br/>• 前面跳过的理由<br/>• 是慢的兜底就带一条告警"]
    E["<b>抛 ValueError</b><br/>• 列出全部理由"]
    A --> B
    B -- "都通过" --> D
    B -- "有一条不过" --> C
    C -- "还有下一行" --> A
    C -- "表跑完了" --> E
```

先定义要选的配置、候选表的一行，和选完返回什么：

```python title="selection_layer.py：配置、候选表与返回值"
@dataclass
class Config:
    k: int                 # 输入维
    n: int                 # 输出维
    act: str = "bf16"      # 激活的类型
    group: int = 128       # 多少个权重共用一个 scale


@dataclass
class Kernel:
    name: str
    min_cap: int                       # 最低的 GPU 版本号
    can: object                        # 配置 -> 不能做的理由；空字符串表示能做
    slow: bool = False                 # 是不是兜底


TABLE = [
    Kernel("CutlassW4A8", 90, lambda c: "" if c.act == "fp8" else "只接 FP8 激活"),
    Kernel("Machete", 90, lambda c: "" if c.k % 64 == 0 and c.n % 128 == 0 else "输入维要是 64 的倍数、输出维要是 128 的倍数"),
    Kernel("Marlin", 75, lambda c: "" if c.k % c.group == 0 else "输入维要是 group size 的倍数"),
]
ONLY = {"CutlassW4A8": 90, "Machete": 90}   # 只在这个版本上能用


@dataclass
class Choice:
    name: str
    skipped: list = field(default_factory=list)
    warn: str = ""
```

![候选表的三行、问的结果与返回的 Choice](/img/in-post/multiple-implementations-selection-and-fallback-choice.svg)

选择函数：

```python title="selection_layer.py：选择函数"
def choose(table, cap, cfg, want=None, disabled=()):
    """构造层时调一次。want：部署者点名要的；disabled：部署者禁掉的。"""
    skipped = []
    for k in table:
        if want and k.name != want:
            continue
        if k.name in disabled:
            why = "被部署者禁用"
        elif cap < k.min_cap or ONLY.get(k.name, cap) != cap:
            why = f"不支持这种 GPU（{cap}）"
        else:
            # !ref sl-can
            why = k.can(cfg)
        if why:
            # !ref sl-skip
            skipped.append((k.name, why))
            continue
        # !ref sl-warn
        warn = f"退到慢的兜底 {k.name}，前面的：{skipped}" if k.slow else ""
        return Choice(k.name, skipped, warn)
    # !ref sl-raise
    raise ValueError("没有能用的实现：" + "；".join(f"{n}：{w}" for n, w in skipped))
```

**说明**：

- [问候选自己](#sl-can)，选择循环里没有任何一个 kernel 的名字，加新的不用改它；
- [每个理由都留下](#sl-skip)，选成功了也一起返回，这是 vLLM 的线性层没做到的；
- [走到兜底就告警](#sl-warn)；
- [全都不行就报错](#sl-raise)，点名要的那个做不了时也走这里。

跑几种情形：

```text title="selection_layer.py 的输出（节选，PyTorch 2.2.2，CPU）"
== 1. 同一层，两种 GPU ==
90 → Machete ；跳过： [('CutlassW4A8', '只接 FP8 激活')]
100 → Marlin ；跳过： [('CutlassW4A8', '不支持这种 GPU（100）'), ('Machete', '不支持这种 GPU（100）')]
== 3. 部署者点名要的做不了：报错，不换别的 ==
ValueError: 没有能用的实现：Machete：不支持这种 GPU（100）
== 4. 表尾加一个慢的兜底 ==
Dequant ；warning： 退到慢的兜底 Dequant，前面的：[('CutlassW4A8', '只接 FP8 激活'), ('Machete', '输入维要是 64 的倍数、输出维要是 128 的倍数'), ('Marlin', '输入维要是 group size 的倍数')]
```

第 4 段用的是一个输入维 4000 的层，三个 kernel 都做不了。候选的条件是照 vLLM 简化的，只留了几条。

### 2. 每次调用选

```python title="selection_layer.py：每次调用才选，只计数"
class PerCall:
    """每次调用才选：不打日志，只计数。两个实现读同一份权重。"""

    def __init__(self, align=128):
        self.align, self.count = align, Counter()

    def __call__(self, m):
        name = "deepgemm" if m >= self.align else "triton"
        self.count[name] += 1
        return name
```

和构造时选有三点不同：

- **判断要很便宜**：它算进每一步的 CPU 时间；
- **只看形状和类型**，不看张量里的数。看数要等 GPU 算完；录进 CUDA Graph 之后，按数做的判断还会失效；
- **不打日志，只计数**。

### 3. 怎样测

- 每个候选至少有一组会选中它的配置，和一组会拒绝它的配置；
- 选不到时，消息里每个候选都有理由；
- 点名要的做不了，一定报错；
- 每步选的，换了实现以后结果和参考实现仍在允许差以内。

### 4. 接回 vLLM

上面的每一样在 vLLM 的线性层里都有对应，要加自己的候选，不用另写一个选择层：

| `selection_layer.py` | vLLM v0.35.0 的线性层 |
|---|---|
| `Kernel` 的一行 | `MPLinearKernel` 的一个子类 |
| `min_cap`、`ONLY` | `is_supported()` |
| `can(cfg)` | `can_implement(config)`，返回（能不能，理由） |
| `TABLE` | `_POSSIBLE_KERNELS[PlatformEnum.CUDA]` |
| `choose()` | `choose_mp_linear_kernel()` |
| `want` | `--linear-backend`；这种格式里没有它的 kernel 时告警就换，有而做不了时照样报错 |
| `disabled` | `VLLM_DISABLED_KERNELS` |
| `Choice.skipped` | 选成功时丢弃，全都不行时进 `ValueError` |

表：自己写的选择层与 vLLM 线性层的对应

把一个候选挂进去只要一次登记，放在插件的入口函数里，每个 vLLM 进程构造模型之前执行：

```python title="vllm_w4a16_kernel.py：登记函数"
def register() -> None:
    from vllm.model_executor.kernels.linear import register_linear_kernel

    register_linear_kernel(LabW4A16LinearKernel, PlatformEnum.CUDA, "mp")
```

包装类怎样写、插件怎样打包，见[《低比特线性层》](/low-bit-linear-layer-operators.html#七把自己的-kernel-接进-vllm)。

**登记了不等于会被选中**。`register_linear_kernel` 只会把它追加到表尾，函数没有「插到哪里」这个参数。`qkv_proj` 问到 Machete 就停了，轮不到它。要让它被选中，只能用 `VLLM_DISABLED_KERNELS` 禁掉前面所有能做的，或者改 vLLM 的源码换位置。这正是第四章第一条「部署者能改顺序」没有做到时的后果。

## 七、算子拆多细

选择之前还有一个更早的决定：一段计算写成几个小算子，还是一个大算子。**粒度决定选择点有几个**：写成三个小算子，就有三处各自选实现；合成一个大算子，只选一次，但候选要把三样都做对才算能用。

### 1. 三种大小

![原语、复合算子与整层算子](/img/in-post/multiple-implementations-selection-and-fallback-granularity.svg)

| | 原语 | 复合算子 | 整层算子 |
|---|---|---|---|
| 编译器能融合吗 | 能 | 里面已经融好，和外面不能 | 同左 |
| 模型改了结构 | 照样用 | 组合一变就用不上 | 要加参数，或者新写一个 |
| 新硬件要写多少 | 一组小函数 | 可以不写，退回原语 | 整一层 |
| 做不了时 | 参考实现 | 原来的图就能跑 | 要专门留一条路 |

表：算子大小对融合、复用、多硬件与回退的影响

### 2. QK-Norm：写成原语，融合另外做

Qwen3 在 RoPE 之前，多给 Q、K 各做一次 RMSNorm。模型代码只是多调了两次现成的 `RMSNorm`，没有任何算子要重写。想更快，再由融合 pass 换成一个：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：QKNormRoPEFusionPass 替换前后的图（Qwen3 一层的 Q、K 路径）
flowchart LR
    subgraph BEFORE["替换前：模型代码写出的原语"]
        direction TB
        B1["<b>split(qkv)</b>"]
        B2["<b>rms_norm(q 逐头)</b>"]
        B3["<b>rms_norm(k 逐头)</b>"]
        B4["<b>rotary_embedding(q, k)</b>"]
        B1 --> B2
        B1 --> B3
        B2 --> B4
        B3 --> B4
    end
    subgraph AFTER["替换后：一个复合算子"]
        direction TB
        A1["<b>_C.fused_qk_norm_rope(qkv, ...)</b><br/>• 原地改写 qkv 里的 q、k"]
        A2["<b>split(qkv)</b>"]
        A1 --> A2
    end
    BEFORE ~~~ AFTER
```

这个 pass 默认关闭，只认特定的 head 维度和 epsilon。对不上时图保持原样，结果照样正确。**拆得细，回退不花钱**。

### 3. 整层的 MoE：什么时候值得

MoE 层把路由、重排、两次矩阵乘、合并都放进一个算子。代价很明显：构造函数有 56 个参数，编译器看不见里面，每种硬件都要实现整一层。

它仍然值得，因为满足两条：**很多模型的结构都一样；合在一起省掉大量中间读写**。vLLM 又在里面把它拆回几段，让通信方式和专家 kernel 能各换各的（[《MoE 层（上）》](/moe-layer-operators-computation-and-implementations.html#1-四段与两种接口)）。

## 八、没有写进选择层的选择

### 1. 写在模型代码里

```python title="vllm/model_executor/models/gpt_oss.py：MLPBlock.forward（v0.35.0，节选）"
if current_platform.is_rocm():
    g = rocm_unquantized_gemm(
        self, x[:, : self.hidden_size], self.router.weight, self.router.bias
    )
else:
    g = self.router(x)
x = self.experts(hidden_states=x, router_logits=g)[:, : self.hidden_size]
```

每加一种硬件，就要改所有模型文件；而且 NVIDIA 机器上的测试永远走不到上面那一半。

上游对新模型的办法是干脆分开：每家硬件一份模型文件。加硬件不再碰别家的代码，代价是同一个修复要改好几份。

### 2. 写在 C++ 里

Python 选中了 `CutlassFP8ScaledMMLinearKernel`，进到 C++ 还要按 GPU 版本再选一次。编译安装包时要是没开 `ENABLE_SCALED_MM_SM90`，H100 就落到给 Ampere 写的分支：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：H100 上一次 FP8 线性层调用经过的两层选择（vLLM v0.35.0）
flowchart TB
    P["<b>Python 选择层（构造层时，一次）</b><br/>• init_fp8_linear_kernel 沿 _POSSIBLE_FP8_KERNELS 选<br/>• 假设选中 CutlassFP8ScaledMMLinearKernel<br/>• debug 日志只写到这个类名"]
    C["<b>C++ 入口 cutlass_scaled_mm（每次调用）</b><br/>• get_sm_version_num() 返回 90<br/>• 不进 SM120（≥ 120）、SM100（100~119）分支"]
    D1{"SM90 宏"}
    D2{"C2X 宏"}
    K80["<b>cutlass_scaled_mm_sm80</b><br/>• 90 ≠ 89，落到 ≥ 80 的 Ampere 分支<br/>• 靠 c2x 的 PTX 在 H100 上即时编译运行<br/>• 结果正确，日志里看不出来"]
    ERR["<b>报错</b><br/>• No compiled cutlass_scaled_mm …"]
    K90["<b>cutlass_scaled_mm_sm90</b><br/>• Hopper 的 CUTLASS 3.x kernel"]
    P -- "ops.cutlass_scaled_mm" --> C
    C --> D1
    D1 -- "未定义" --> D2
    D1 -- "构建时定义了 ENABLE_SCALED_MM_SM90" --> K90
    D2 -- "定义了 ENABLE_SCALED_MM_C2X" --> K80
    D2 -- "未定义" --> ERR
    D2 ~~~ K90
```

结果正确，只是慢，Python 这边一无所知，启动时的汇总表里也只有 Python 的类名。按 GPU 分派本身没错，问题是它不在选择层里，既改不了、也看不见。

### 3. 写在环境变量里

v0.35.0 里以 `VLLM_ROCM_USE_AITER` 开头的开关有 18 个。它们的毛病是：

- 一个开关管哪些算子，要读代码才知道；
- 开关之间有依赖：一个不开，另一个开了也没用；
- **拼错了不报错**。`VLLM_DISABLED_KERNELS="A, B"` 逗号后面多一个空格，B 就没禁掉。

### 4. 三个判断问题

看到一处选择，问三句：

1. 部署者能不能不改代码就换掉它？
2. 日志里能不能看到选了谁？
3. 加一个新实现，要不要改调用它的代码？

答案是「能、能、不要」，它就在选择层里。不是的话，也不一定错：上游让新模型直接在代码里分派，三句都答不好，换来的是每家硬件能放手优化。但线性层、attention、all-reduce 这种很多模型共用的地方，三句还是该答好。

## 九、本文小结

选完要改写别的数据的，只能在启动时做一次；要看这一步输入的，只能每步做。

- **五个问题**：候选在哪、谁说能不能做、取哪个、都不行怎么办、怎样知道选了谁。
- **什么时候选**：选完要重排权重、分配 KV cache 的，启动时选一次；要看这一步输入的，每步选；都不绑的，随便。候选之间共用一份布局，就能随时换。
- **CUDA Graph**：把「每步选」变成「每种大小选一次」，所以只能看形状和类型。
- **四条标准**：排好序、自己说能不能做、有兜底、查得到。没有一套全做到。启动时选的，结果都在 info 级的汇总表里，理由要到 debug 日志里找，线性层选成功时没有理由。
- **回退**：点名要的做不了就报错；每步都可能发生的悄悄换、记个数；启动时一次性的，有兜底就告警，没有就报错并列出理由。
- **兜底不免费**：4 bit 线性层用解量化兜底，要搬 8.8 倍的字节。
- **接回 vLLM**：`register_linear_kernel` 只能把候选加到表尾，前面的做得了就轮不到它。
- **拆多细**：粒度决定选择点的个数。拆得细，换和退都容易；整层算子只在结构稳定、收益大的地方做。

**落地顺序**：

1. 先列候选各绑什么，定下启动时选还是每步选；
2. 让每个候选返回「不能做的理由」，选择循环里不出现具体的名字；
3. 决定要不要兜底：先算它慢多少倍；
4. 按第五章的三个问题，写好报错、告警和计数；
5. 给部署者一个能指定的参数，并让日志打印选中了谁、跳过了谁。

服务跑起来以后，怎样查出这一步实际用的是谁、结果不对或变慢时按什么顺序查，见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

**配套代码**：[`operator-development/runtime-and-selection/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/runtime-and-selection)，`selection_layer.py` 是第六章的选择层，也算出了第三、五章图里的数；`layer_backends.py` 用 vLLM 的格式函数生成第四章那张汇总表，另外要一份 vLLM 源码。只要 PyTorch，笔记本 CPU 上就能跑。文中的耗时是按 H100 的带宽估算的，没有实测。

## 十、自测

1. 这三项各在什么时候选：4 bit 线性层的 kernel、all-reduce 的实现、RMSNorm 的方法？

   <details markdown="1"><summary>答案</summary>
   线性层：构造时，选完权重要按它重排。all-reduce：每次调用，因为要看消息多大。RMSNorm：什么时候都行，vLLM 放在构造时。
   </details>

2. 为什么 Machete 和 Marlin 不能在运行中互换，而 ROCm 上那个混合 kernel 可以？

   <details markdown="1"><summary>答案</summary>
   Machete 和 Marlin 要两种不同的权重排法，要换就得存两份。混合 kernel 里的两个实现读的是同一份字节，换的时候什么都不用动。
   </details>

3. 开了 CUDA Graph，MoE 层「每步查分块参数」实际多久查一次？

   <details markdown="1"><summary>答案</summary>
   每种录制的大小查一次。回放时不执行 Python，查到的分块参数已经跟着 kernel 录进图里了。
   </details>

4. 你写了一个每次调用的判断：「输入的最大值小于 1 就用快的那个」。录进 CUDA Graph 后会怎样？

   <details markdown="1"><summary>答案</summary>
   只在录的时候判断了一次，之后不管输入是多少，都用当时选中的那个。而且读最大值要把数拿回 CPU，录制时本身就会失败。只能看形状、类型。
   </details>

5. 部署者在 H100 上写了 `--attention-backend FLASHINFER`，却没装 FlashInfer。会自动换成别的吗？

   <details markdown="1"><summary>答案</summary>
   不会，抛 `ValueError`。这是点名要的，悄悄换掉会让他以为自己在用 FlashInfer。
   </details>

6. 给 4 bit 线性层的表尾加一个解量化兜底。选到它时该怎样做？

   <details markdown="1"><summary>答案</summary>
   打 warning，写明是哪一层、前面每个候选为什么不行。它不是点名要的，也不是每步发生，而且有兜底。还要提醒会慢很多，约 8.8 倍的读写。
   </details>

7. 设了 `VLLM_USE_DEEP_GEMM_E8M0=0`，MoE 层在 decode 时因为行数不够从 DeepGEMM 换成 Triton，该不该打 warning？

   <details markdown="1"><summary>答案</summary>
   不该。这一步行数多少每次都变，是正常情形，打了会淹没日志。记个数，事后能查比例就行。
   </details>

8. 同一个 vLLM 版本、同一块 H100，两台机器的 FP8 线性层速度差很多，日志里选中的 kernel 却一样。可能是什么原因？

   <details markdown="1"><summary>答案</summary>
   C++ 里还有一次选择。其中一台装的包编译时没带上 Hopper 的 kernel，落到了给 Ampere 写的那个。日志只打印 Python 的类名，看不出来，要录时间线看 kernel 名。
   </details>

9. 你用 `register_linear_kernel` 登记了一个 W4A16 kernel，它的 `can_implement` 对 `qkv_proj` 返回能做。在 H100 上启动，汇总表里这一层写的会是它吗？

   <details markdown="1"><summary>答案</summary>
   不会，仍是 `MacheteLinearKernel`。登记只能追加到表尾，问到 Machete 就停了。要用 `VLLM_DISABLED_KERNELS` 把前面能做的都禁掉，或者改源码里的位置。
   </details>

10. H100 上的 FP8 块量化线性层，这一步有 16 行，用的是哪个库？装的 FlashInfer 如果没有这个 kernel，又是哪个？

    <details markdown="1"><summary>答案</summary>
    16 小于 32，表头的组合候选走 FlashInfer。FlashInfer 没有这个 kernel 时，组合候选整个不能用，因为它要求两个库都能做；落到第二项，用 DeepGEMM，不管几行。
    </details>

## 十一、附录

查资料时用，顺着读可以跳过。

### 1. 按机制查

每套机制十个左右的问题，前四个是第三章的「什么时候选」，后面的是第四、五章的四个条件与回退。

#### 1.1 构造或加载时一次定的

| 机制 | 查什么 | 答案 |
|---|---|---|
| **`CustomOp`** | 绑什么 | 不绑 |
| ^^ | 什么时候定 | 构造层时 |
| ^^ | 结果存在哪 | 层对象的 `_forward_method`，一个方法引用<br/>不改写数据 |
| ^^ | 运行中能换吗 | 原理上能；机制只在构造时选一次 |
| ^^ | 候选在哪登记 | 层类上的 `forward_*` 方法；类用 `@CustomOp.register` 登记名字 |
| ^^ | 顺序由谁定 | 没有表：一个平台一个方法 |
| ^^ | 部署者能改什么 | 整类开关：`custom_ops` 里写 `all` / `none`，`+名字` / `-名字` |
| ^^ | 谁说能不能做 | 没有人问：只看平台方法写了没有 |
| ^^ | 表尾的兜底 | 有：停用时走 `forward_native`。它按整类开关，不按参数回退 |
| ^^ | 选不到时 | 启用而平台方法没写时按基类的默认转发：`forward_hip` 转给 `forward_cuda`，其余转给 `forward_native`；基类的 `forward_cuda` 抛 `NotImplementedError` |
| ^^ | 怎样查到选了谁 | debug 日志；读层对象的 `_forward_method` |
| **低比特线性层** | 绑什么 | 各 kernel 互不兼容的权重布局 |
| ^^ | 什么时候定 | 构造层时选<br/>权重加载后按选中的 kernel 重排 |
| ^^ | 结果存在哪 | 层上的 `quant_method.kernel`（FP8 是 `quant_method.fp8_linear`）<br/>改写层上的权重参数 |
| ^^ | 运行中能换吗 | 不能：换 kernel 要重排权重<br/>候选内部共用一份权重的可以：`RDNAHybridW4A16LinearKernel` |
| ^^ | 候选在哪登记 | `kernels/linear/__init__.py` 的九张表；树外用 `register_linear_kernel` 追加到表尾 |
| ^^ | 顺序由谁定 | 源码里的列表，外加按算力挪动 Humming 的一条规则 |
| ^^ | 部署者能改什么 | 删候选（`VLLM_DISABLED_KERNELS`），或过滤成只剩一个后端（`--linear-backend`）；插件追加的 kernel 只能在表尾 |
| ^^ | 谁说能不能做 | 候选自己：`is_supported`、`can_implement` |
| ^^ | 表尾的兜底 | mixed precision、int8、FP8 的表没有；四种新格式的表里有模拟实现 |
| ^^ | 选不到时 | 抛 `ValueError`，附每个候选的理由 |
| ^^ | 怎样查到选了谁 | info 级的汇总表写每层选中的类名<br/>成功时不留下前面候选被跳过的理由 |
| **LoRA 的 kernel** | 绑什么 | 平台；不绑 adapter 的数值 |
| ^^ | 什么时候定 | 构造 LoRA 管理器时（`load_lora_model`，基座权重处理完之后），一次 |
| ^^ | 结果存在哪 | `get_punica_wrapper` 按 `Platform.get_punica_wrapper()` 导入的 wrapper，交给每个 `*WithLoRA` 层<br/>槽位张量 `[max_loras, …]` 同时分配 |
| ^^ | 运行中能换吗 | 进程内不换：一个平台只有一种实现 |
| ^^ | 候选在哪登记 | 没有表：平台类的 `get_punica_wrapper()` 返回一个 wrapper 的全限定名 |
| ^^ | 顺序由谁定 | 一个平台一种 |
| ^^ | 部署者能改什么 | XPU 上 `XPU_USE_TRITON_KERNEL=1` 或 `VLLM_BATCH_INVARIANT=1` 改用 GPU 的 wrapper；树外插件在自己的平台类里返回自己的 wrapper |
| ^^ | 谁说能不能做 | 不需要 |
| ^^ | 表尾的兜底 | 不需要：一个平台一种实现 |
| ^^ | 选不到时 | 不会选不到；wrapper 没实现 MoE 的那几个方法时，MoE 层上的 LoRA 抛 `NotImplementedError` |
| ^^ | 怎样查到选了谁 | info 级：wrapper 类名、分块配置的来源 |
| **attention 后端** | 绑什么 | 各后端互不兼容的 KV cache 布局与块大小<br/>每步的元数据 |
| ^^ | 什么时候定 | 构造 attention 层时，结果按配置缓存 |
| ^^ | 结果存在哪 | `Attention.attn_backend`（类）与 `Attention.impl`（实例）<br/>决定 KV cache 的布局和块大小 |
| ^^ | 运行中能换吗 | 不能：换后端要重新分配 KV cache |
| ^^ | 候选在哪登记 | `AttentionBackendEnum` 与 `register_backend` |
| ^^ | 顺序由谁定 | 平台的 `_get_backend_priorities`，按算力和模型类型分支 |
| ^^ | 部署者能改什么 | 指定一个：`--attention-backend`、`backend_per_kind` |
| ^^ | 谁说能不能做 | 候选自己：`validate_configuration`，每项检查一条理由 |
| ^^ | 表尾的兜底 | 没有 |
| ^^ | 选不到时 | 抛 `ValueError`，附每个后端的理由 |
| ^^ | 怎样查到选了谁 | info 级的汇总表写每层的后端名<br/>debug 级列出全部合格的和每个被拒的理由 |
| **线性注意力与 SSM：后端与 prefill kernel** | 绑什么 | 层类型（`mamba_type`）：后端随层类一起定<br/>prefill、decode 的各 kernel 读写同一份状态槽位 |
| ^^ | 什么时候定 | 构造层时：`get_mamba_attn_backend` 按 `mamba_type` 取后端<br/>GDN 的 `_resolve_gdn_prefill_backend`、Mamba2 的 `--mamba-backend` 等在层的构造函数里选 kernel |
| ^^ | 结果存在哪 | 后端随层类型定，不另存<br/>不改写数据：状态的形状由层的 `get_state_shape` 给出 |
| ^^ | 运行中能换吗 | 后端不能：随层类型定<br/>prefill kernel 进程内不换 |
| ^^ | 候选在哪登记 | 后端：`MambaAttentionBackendEnum`，层类的 `mamba_type` 一对一；新后端用 `register_backend(MambaAttentionBackendEnum.CUSTOM, …, is_mamba=True)` 登记<br/>kernel：写在层的构造函数里 |
| ^^ | 顺序由谁定 | GDN prefill：`_resolve_gdn_prefill_backend`，`auto` 时 FlashInfer 能用就用，否则 Triton<br/>Mamba2：默认 Triton |
| ^^ | 部署者能改什么 | 指定一个：`--gdn-prefill-backend`、`--mamba-backend`、`--mamba-prefill-backend`<br/>decode 侧只有环境变量：`VLLM_GDN_DECODE_KERNEL`、`VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` |
| ^^ | 谁说能不能做 | 写在层的构造函数里，不在 kernel 旁边 |
| ^^ | 表尾的兜底 | 有：Triton 写的通用实现 |
| ^^ | 选不到时 | GDN：显式指定的 `flashinfer`、`cutedsl` 不满足条件时告警、退回 Triton；ROCm 上指定的 `aiter_flydsl`、`hip` 不可用时报错<br/>带草稿 token 的 decode：默认退回 Triton，显式设 `VLLM_GDN_DECODE_KERNEL=cuda` 而不满足时报错<br/>Mamba2：开关不满足条件时抛 `ValueError` |
| ^^ | 怎样查到选了谁 | info 级：GDN prefill、Mamba2 单步各一行 |
| **MoE 的专家实现** | 绑什么 | 各专家实现互不兼容的专家权重布局<br/>跨卡通信方式 |
| ^^ | 什么时候定 | 构造时选专家实现<br/>权重加载后转换、拼装 |
| ^^ | 结果存在哪 | 层上的 `quant_method.moe_kernel`，里面有 `fused_experts` 和 `prepare_finalize`<br/>改写专家权重 |
| ^^ | 运行中能换吗 | 不能：换专家实现要重新转换权重<br/>候选内部共用一份权重的可以：`TritonOrDeepGemmExperts` |
| ^^ | 候选在哪登记 | `fused_moe/oracle/` 九个文件里的枚举与候选顺序；树外用 `Platform.get_moe_backends()` |
| ^^ | 顺序由谁定 | 各 oracle 的排表函数，按平台和并行配置调整 |
| ^^ | 部署者能改什么 | 指定一个：`--moe-backend` |
| ^^ | 谁说能不能做 | 候选自己：`is_supported_config` |
| ^^ | 表尾的兜底 | 没有：表尾的模拟实现也要自己通过 `is_supported_config` |
| ^^ | 选不到时 | 多数 oracle 抛 `NotImplementedError` |
| ^^ | 怎样查到选了谁 | info 级的汇总表写专家实现的类名和精度<br/>debug 级列出每个被拒的理由 |

表：构造或加载时一次定的选择机制（vLLM v0.35.0）

#### 1.2 编译期或每步才定的

| 机制 | 查什么 | 答案 |
|---|---|---|
| **vLLM IR（已弃用）** | 绑什么 | 不绑 |
| ^^ | 什么时候定 | 装表在 worker 启动时<br/>选择在编译时；不开编译则每次调用 |
| ^^ | 结果存在哪 | `IrOp._priority_impls`，每个算子进程内一份<br/>开编译时选中的实现被替换进图<br/>不改写数据 |
| ^^ | 运行中能换吗 | 能：不开编译时每次调用都沿表重选 |
| ^^ | 候选在哪登记 | `register_impl` 登记在算子名下 |
| ^^ | 顺序由谁定 | 平台对象的 `get_default_ir_op_priority` |
| ^^ | 部署者能改什么 | 写完整的顺序：`--ir-op-priority.rms_norm=aiter,vllm_c,native`，部署者写的排在平台默认的前面；用了会打弃用警告 |
| ^^ | 谁说能不能做 | 候选自己：`supported` 看平台，`supports_args` 看参数 |
| ^^ | 表尾的兜底 | 有：装表时遇到第一个什么参数都接的实现就截断，一直没遇到就补上 `native` |
| ^^ | 选不到时 | 不会选不到 |
| ^^ | 怎样查到选了谁 | info 级的优先级表，debug 级的跳过记录 |
| **编译期的融合 pass** | 绑什么 | 图里相邻的算子模式 |
| ^^ | 什么时候定 | 编译时，每个 token 数范围一次 |
| ^^ | 结果存在哪 | 编译出的图，进编译缓存<br/>不改写数据 |
| ^^ | 运行中能换吗 | 不换：改了开关，缓存失效后重新编译 |
| ^^ | 候选在哪登记 | `PostGradPassManager.configure` 按 `PassConfig` 加入 pass；模式登记在各 pass 里 |
| ^^ | 顺序由谁定 | `configure` 里加入的先后 |
| ^^ | 部署者能改什么 | 开关单个 pass：`--compilation-config` 里的 `pass_config`、优化级别 |
| ^^ | 谁说能不能做 | 模式匹配：图里有没有这个形状 |
| ^^ | 表尾的兜底 | 有：原图 |
| ^^ | 选不到时 | 图保持原样 |
| ^^ | 怎样查到选了谁 | debug 级的匹配数 |
| **LoRA 每步的编号表与分块** | 绑什么 | 本步每个 token 挂哪个 adapter<br/>本次调用的 token 数 |
| ^^ | 什么时候定 | 每步：`set_adapter_mapping`，映射或槽位布局变了才 `update_metadata` 重建编号表<br/>每次调用：`get_lora_op_configs` 按 M 是否小于 128 取分块<br/>回放 CUDA Graph 时：grid 第三维按捕获的 LoRA 档位 |
| ^^ | 结果存在哪 | wrapper 上预分配的编号表张量，每步原地拷入<br/>基座权重不动；换入 adapter 时把 A、B 拷进槽位 |
| ^^ | 运行中能换吗 | 能：下一步重建编号表 |
| ^^ | 谁说能不能做 | 不需要 |
| ^^ | 怎样查到选了谁 | 不记录 |
| **线性注意力与 SSM 每步的 decode kernel** | 绑什么 | 本步 batch 的组成：纯 decode、混合、带草稿 token |
| ^^ | 什么时候定 | 每步：`_forward_core` 把本步分成 decode、prefill 两段，按组成选 decode kernel<br/>纯 decode 的 batch 整图回放时：每个捕获尺寸一次 |
| ^^ | 结果存在哪 | 不存<br/>几个 decode kernel 都按槽位原地更新同一份状态 |
| ^^ | 运行中能换吗 | 能：下一步按新的组成选 |
| ^^ | 谁说能不能做 | 层自己按 batch 的组成判断 |
| ^^ | 怎样查到选了谁 | 不记录 |
| **MoE 每步的分块参数** | 绑什么 | 本步的 token 数 |
| ^^ | 什么时候定 | 每步：专家实现的 `apply` 开头查分块参数<br/>回放 CUDA Graph 时：每个捕获尺寸一次 |
| ^^ | 结果存在哪 | 不存：一个字典，作为编译期常量传给 kernel<br/>不改写数据 |
| ^^ | 运行中能换吗 | 能：下一步重新查 |
| ^^ | 候选在哪登记 | `fused_moe/configs/` 下 369 个调优 JSON |
| ^^ | 顺序由谁定 | 没有顺序：按 token 数取最近的键 |
| ^^ | 部署者能改什么 | 换一套调优文件：`VLLM_TUNED_CONFIG_FOLDER` 指向自己的目录 |
| ^^ | 谁说能不能做 | 不需要：查表 |
| ^^ | 表尾的兜底 | 有：`get_default_config` 的默认值 |
| ^^ | 选不到时 | 用默认值，打一条 warning |
| ^^ | 怎样查到选了谁 | 没有匹配的调优文件时一条 warning |
| **all-reduce** | 绑什么 | 本步消息的大小 |
| ^^ | 什么时候定 | 启动时建候选<br/>每次调用走判断链<br/>回放 CUDA Graph 时：每个捕获尺寸一次 |
| ^^ | 结果存在哪 | 不存<br/>不改写数据 |
| ^^ | 运行中能换吗 | 能：各候选读写同一个普通张量 |
| ^^ | 候选在哪登记 | `CudaCommunicator.__init__` 逐个构造 |
| ^^ | 顺序由谁定 | `all_reduce` 里 `if` 的先后 |
| ^^ | 部署者能改什么 | 开关单个候选：一组环境变量和 `disable_custom_all_reduce` |
| ^^ | 谁说能不能做 | 候选自己：启动时查硬件，每次调用查大小 |
| ^^ | 表尾的兜底 | 有：pynccl，再到 `torch.distributed.all_reduce` |
| ^^ | 选不到时 | 落到兜底 |
| ^^ | 怎样查到选了谁 | 启动时列出候选；每次选了谁不记录 |
| **通信与 GEMM 的重叠** | 绑什么 | 本次调用的 token 数<br/>`GemmRsAr` 另绑一块常驻的对称内存 `partial` |
| ^^ | 什么时候定 | 启动时：`maybe_init_gemm_rs_ar` 定能不能用，开关定 RS 或 AR 模式<br/>构造时：每个投影层 `can_run`<br/>每次调用：`should_run` 加模型自己的门槛；all-gather 一侧 `can_sp_all_gather_matmul` |
| ^^ | 结果存在哪 | 进程级的 `GemmRsAr` 对象，不能用时模型拿到 `None`<br/>每次调用的选择不存<br/>不改写数据 |
| ^^ | 运行中能换吗 | 每次调用能：两条路输出同一段 token 的结果<br/>RS 与 AR 模式进程内不换：`partial` 只建一份 |
| ^^ | 候选在哪登记 | 没有表：模型的前向里在融合 kernel 与「GEMM + `sp_reduce_scatter`」之间二选一 |
| ^^ | 顺序由谁定 | 写在代码里：`should_run` 加模型自己的门槛 |
| ^^ | 部署者能改什么 | 整体开关：`VLLM_ENABLE_GEMM_RS`（默认 0）、`VLLM_KIMI_K3_GEMM_AR` |
| ^^ | 谁说能不能做 | `GemmRsAr` 自己：启动、构造、每次调用三级分开 |
| ^^ | 表尾的兜底 | 有：普通 GEMM + `sp_reduce_scatter`；`sp_all_gather` 后普通 GEMM |
| ^^ | 选不到时 | 走不融合的路径；启动时检查不过打一条 `GEMM-RS is disabled because …` 警告 |
| ^^ | 怎样查到选了谁 | 启动时 info 或 warning；每次调用不记录 |
| **采样** | 绑什么 | 本步这一批请求的采样参数<br/>这一步有没有草稿 token |
| ^^ | 什么时候定 | 启动时探测<br/>每步：有草稿 token 整批走 `RejectionSampler`，否则 `Sampler` 再判断融合或分步 |
| ^^ | 结果存在哪 | 不存<br/>不改写数据 |
| ^^ | 运行中能换吗 | 能：几条路读同一份 logits |
| ^^ | 候选在哪登记 | 没有表：`Sampler.sample` 里的两条路；model runner 里 `Sampler` 与 `RejectionSampler` 二选一 |
| ^^ | 顺序由谁定 | 没有表 |
| ^^ | 部署者能改什么 | 整体开关：`VLLM_USE_FLASHINFER_SAMPLER`<br/>拒绝采样的验证方法：`rejection_sample_method` |
| ^^ | 谁说能不能做 | 调用方：`Sampler.sample` 里的四个条件 |
| ^^ | 表尾的兜底 | 有：分步采样 |
| ^^ | 选不到时 | 走分步采样；`VLLM_USE_FLASHINFER_SAMPLER` 显式设为 1 而融合采样不可用时抛 `RuntimeError` |
| ^^ | 怎样查到选了谁 | 只有启动时探测的结果 |

表：编译期或每步才定的选择机制（vLLM v0.35.0）

#### 1.3 训练侧

| 机制 | 查什么 | 答案 |
|---|---|---|
| **PyTorch 优化器的实现** | 绑什么 | 不绑：三种实现读写同一份状态 |
| ^^ | 什么时候定 | 构造优化器时传参<br/>都没传时每次 `step` 判断，结果不变 |
| ^^ | 结果存在哪 | `param_groups` 里每组的 `foreach`、`fused`<br/>不改写数据 |
| ^^ | 运行中能换吗 | 原理上能：状态不用转换 |
| ^^ | 候选在哪登记 | 写在 `adam()` 里的三个函数 |
| ^^ | 顺序由谁定 | `_default_to_fused_or_foreach`，按参数的类型与设备 |
| ^^ | 部署者能改什么 | 指定一个：`foreach=`、`fused=` |
| ^^ | 谁说能不能做 | 调用方 |
| ^^ | 表尾的兜底 | 有：单张量循环 |
| ^^ | 选不到时 | 落到单张量循环；显式 `fused=True` 而参数不满足时抛 `RuntimeError` |
| ^^ | 怎样查到选了谁 | 没有日志：只能在 profiler 里看算子 |
| **Megatron-LM 优化器的实现** | 绑什么 | 不绑；按环境里装了哪些库探测 |
| ^^ | 什么时候定 | 导入 `megatron.core.optimizer` 时 |
| ^^ | 结果存在哪 | 模块里 `Adam` 这个名字指向的类；模块变量 `USING_PYTORCH_OPTIMIZER`<br/>不改写数据 |
| ^^ | 运行中能换吗 | 进程内不换：导入只执行一次 |
| ^^ | 候选在哪登记 | 写死的三级 `try` / `except ImportError` |
| ^^ | 顺序由谁定 | `try` 的先后 |
| ^^ | 部署者能改什么 | 装或不装 Transformer Engine、Apex |
| ^^ | 谁说能不能做 | 只看导入成没成功 |
| ^^ | 表尾的兜底 | 有：`torch.optim.AdamW` |
| ^^ | 选不到时 | 退到 `torch.optim.AdamW`，一条 `warnings.warn` |
| ^^ | 怎样查到选了谁 | 只有模块变量；TE 换成 Apex 时没有输出 |
| **FP8 训练的 recipe** | 绑什么 | delayed scaling 绑跨步状态：每个模块的 scale 与 amax 历史<br/>其余几种不绑：scale 取自这一步 |
| ^^ | 什么时候定 | 进入 `te.autocast` 时：用传入的 recipe，不传时 `get_default_fp8_recipe` 按算力选<br/>Megatron-LM：`--fp8-recipe` 经 `get_fp8_recipe` 构造 |
| ^^ | 结果存在哪 | 模块的 `fp8_meta["recipe"]`<br/>delayed scaling 另在 `fp8_meta` 里建状态，经 `_extra_state` 进 checkpoint |
| ^^ | 运行中能换吗 | 能：换传给 `autocast` 的对象，模块不用改<br/>delayed scaling 的状态换走后用不上 |
| ^^ | 候选在哪登记 | TE 的 recipe 类：`DelayedScaling`、`Float8CurrentScaling`、`Float8BlockScaling`、`MXFP8BlockScaling`、`NVFP4BlockScaling` |
| ^^ | 顺序由谁定 | `get_default_fp8_recipe`，按算力；Megatron-LM 的默认是 `delayed` |
| ^^ | 部署者能改什么 | 指定一个：传给 `te.autocast` 的 `recipe`；Megatron-LM 的 `--fp8-recipe` |
| ^^ | 谁说能不能做 | 每种 recipe 一个检查函数，只查硬件，不看参数 |
| ^^ | 表尾的兜底 | 没有 |
| ^^ | 选不到时 | `check_recipe_support` 抛 `RuntimeError`，消息写明要求的算力或 CUDA 版本 |
| ^^ | 怎样查到选了谁 | 读模块的 `fp8_meta` 或张量类型；报错里带硬件条件 |

表：训练侧选实现的机制（PyTorch v2.14.0、Megatron-LM core_v0.21.0、Transformer Engine v2.22.0）

「info 级的汇总表」见[第四章第 3 节](#3-找到第一个就停还是全都问一遍)。

### 2. 执行方式怎样改变「每步选」

| 选择 | 不捕获、不编译 | 回放 CUDA Graph | 开编译且融合 pass 生效 |
|---|---|---|---|
| all-reduce 用哪个实现 | 每次调用走判断链 | 捕获每张图时走一遍，选中的 kernel 录进图里：每个捕获尺寸定一次 | token 数不超过 `max_token_num` 的编译范围：编译时把「all-reduce + RMSNorm」换成融合 kernel，不再经过判断链<br/>超过的范围：同前两列 |
| MoE 的分块参数 | 每步在专家实现的 `apply` 开头查 | 捕获每张图时查一次，块大小随 kernel 录进图里：每个捕获尺寸定一次 | 不受影响：`moe_forward` 是不透明的自定义算子，融合 pass 不改它的内部 |
| LoRA kernel 的 grid 第三维 | 默认按 `max_loras + 1` 开，不随本步的组数变；开 `specialize_active_lora` 时按本步活跃组数 | 按 LoRA 档位分图：`cudagraph_specialize_lora` 默认捕获 0 和 `max_loras + 1` 两档；开 `specialize_active_lora` 时是 1、2、4、… 直到 `max_loras`，再加 `max_loras + 1`，每步把活跃组数向上取到最近的档位 | 不受影响：`lora_shrink`、`lora_expand` 是不透明的自定义算子；「这步有没有 LoRA」存成 CPU 上的单元素张量，到算子内部才 `.item()`，不会被编译器当成常数 |
| GDN 层的 decode kernel | 每步按 batch 的组成 | 只有纯 decode（含草稿 token）的 batch 整图回放：捕获时选一次<br/>混合 batch 用分段图，`vllm::qwen_gdn_attention_core` 在图外：每步判断 | 不受影响：它是不透明的自定义算子，在切图的算子表里 |
| 通信与 GEMM 的重叠 | 每次调用按 token 数 | `should_run` 捕获时照常执行，答案录进图里<br/>`can_sp_all_gather_matmul` 在捕获时答「否」：被捕获的 batch 录下的都是不融合的 all-gather | 不受影响：v0.35.0 没有把 all-reduce 改写成 reduce-scatter、all-gather 的编译 pass |
| 采样走融合还是分步；普通采样还是拒绝采样 | 每步判断 | 每步判断：两次选择都在模型的 `forward` 之外，不进图 | 每步判断 |

Table: 六项「每步定」的选择在三种执行方式下的时间点（vLLM v0.35.0）

### 3. `PluggableLayer` 与按硬件分开的模型目录

| 对照项 | `PluggableLayer` | 按硬件分开的模型目录 |
|---|---|---|
| 换的是什么 | 整个层的类 | 整个模型的实现 |
| 什么时候定 | 层实例化时（`__new__`） | 导入 `vllm/models/<模型>/` 时 |
| 在哪登记 | 树内类用 `@PluggableLayer.register`<br/>替换类用 `register_oot` 进 `op_registry_oot` | 目录下的 `nvidia/`、`amd/` 等子目录 |
| 谁判断该不该换 | 没有：登记了就换 | 没有：`__init__.py` 里按 `current_platform` 分支 |
| 部署者怎样覆盖 | 装哪个平台插件 | 无 |
| 没有对应的实现时 | 没登记就用树内的类 | 由各模型的 `__init__.py` 自己写 |
| 结果存在哪、改写了什么 | 对象的类型本身<br/>改写什么由替换类决定 | 模型类所在的模块路径 |
| 怎样观测 | debug 日志 `Instantiating pluggable layer`<br/>`type(layer)` | 模型类所在的模块路径 |

Table: 不选 kernel 的两套机制：PluggableLayer 与按硬件分开的模型目录（vLLM v0.35.0）

```python title="vllm/model_executor/custom_op.py：PluggableLayer.__new__ 与 register_oot（v0.35.0，节选）"
class PluggableLayer(nn.Module):
    def __new__(cls, *args, **kwargs):
        ...
        # !ref pl-key
        layer_class_name = cls.__name__
        # !ref pl-lookup +3
        if layer_class_name not in op_registry_oot:
            layer_cls_to_instantiate = cls
        else:
            layer_cls_to_instantiate = op_registry_oot[layer_class_name]
            logger.debug(
                "Instantiating pluggable layer: %s using %s",
                layer_class_name,
                str(layer_cls_to_instantiate),
            )
        # !ref pl-new
        return super().__new__(layer_cls_to_instantiate)

    @classmethod
    def register_oot(cls, _decorated_layer_cls=None, name: str | None = None):
        def decorator(layer_cls):
            # !ref pl-reg +3
            reg_name = name if name is not None else cls.__name__
            assert reg_name not in op_registry_oot, f"Duplicate layer name: {reg_name}"
            layer_cls.name = reg_name
            op_registry_oot[reg_name] = layer_cls
            return layer_cls
        ...
```

**说明**：

- 创建一个层时，先[拿类名](#pl-key)去[查插件登记过没有](#pl-lookup)，有就[换成插件的类](#pl-new)；
- [登记的名字](#pl-reg)默认就是被换掉的那个类名。换上来的类要继承原来的类，构造参数不变；
- 它只管换，不问适不适合，也没有回退。

插件想换多大一块，有三个入口：

| 插件想换的东西 | 用哪个入口 | 换完之后 |
|---|---|---|
| 这个线性层的 GEMM kernel | `register_linear_kernel` 往候选表里加一个候选 | 层的类不变，候选表多一项，照常按能力选 |
| 整个线性层（参数怎么建、权重怎么加载、前向怎么走） | `@ColumnParallelLinear.register_oot` | 层的类换成插件的，里面还选不选 kernel 由插件决定 |
| 一个 `CustomOp` 层在自己平台上的前向 | 实现 `forward_oot`，或用 `CustomOp.register_oot` 换掉整个类 | 前者只多一个方法，后者同 `PluggableLayer` |

Table: 树外平台插件替换线性层的三种粒度

按硬件分开的模型目录，在导入时挑一份：

```python title="vllm/models/deepseek_v4/__init__.py：按平台导入模型实现（v0.35.0，节选）"
if current_platform.is_rocm():
    from .amd.model import DeepseekV4ForCausalLM
    ...
elif current_platform.is_xpu():
    from .xpu.model import DeepseekV4ForCausalLM  # type: ignore[assignment]
    ...
elif current_platform.is_cpu():
    from .cpu.model import DeepseekV4ForCausalLM  # type: ignore[assignment]
    ...
else:
    from .nvidia.model import DeepseekV4ForCausalLM  # type: ignore[assignment]
    ...
```

### 4. C++ 里按 GPU 分派的源码

```cpp title="csrc/quantization/w8a8/cutlass/scaled_mm_entry.cu：cutlass_scaled_mm（v0.35.0，节选）"
int32_t version_num = get_sm_version_num();

#if defined ENABLE_SCALED_MM_SM100 && ENABLE_SCALED_MM_SM100
  if (version_num >= 100 && version_num < 120) {
    check_c3x_scaled_mm_operands(c, a, b);
    cutlass_scaled_mm_sm100(c, a, b, a_scales, b_scales, bias);
    return;
  }
#endif

  // Guard against compilation issues for sm90 kernels
#if defined ENABLE_SCALED_MM_SM90 && ENABLE_SCALED_MM_SM90
  if (version_num >= 90 && version_num < 100) {
    // Hopper
    check_c3x_scaled_mm_operands(c, a, b);
    cutlass_scaled_mm_sm90(c, a, b, a_scales, b_scales, bias);
    return;
  }
#endif

#if defined ENABLE_SCALED_MM_C2X && ENABLE_SCALED_MM_C2X
  if (version_num == 89) {
    // Ada Lovelace
    cutlass_scaled_mm_sm89(c, a, b, a_scales, b_scales, bias);
    return;
  }

  if (version_num >= 80) {
    // Ampere
    cutlass_scaled_mm_sm80(c, a, b, a_scales, b_scales, bias);
    return;
  }
  ...
#endif
```

[^q0]: 由实现绑了什么决定。各候选要各自的权重排法或 KV cache 排法的（低比特线性层、attention 后端、MoE 专家实现），选完要重排权重或分配 KV cache，所以构造模型时选一次，之后不能换。要看这一步输入的（all-reduce 看消息大小，采样看请求的参数，MoE 按 token 数查分块参数），调用时才能选。什么都不绑的，哪个时间都行。例外是候选之间共用同一份布局，这时可以每次调用都换。开了 CUDA Graph，图里的每步选择变成每种录制的大小选一次。详见[第三章](#三什么时候选)。

[^q1]: 四条：候选排好序、部署者能改；候选自己说能不能做；表尾有一个一定能成的；查得到选了谁、为什么没选更靠前的。v0.35.0 里没有一套全做到。线性层、attention、MoE 专家有表、有能力检查，但部署者只能删或指定一个，多数没有兜底；选了谁在启动时的 info 日志里，理由要看 debug 日志，线性层选成功时不留理由；all-reduce 和采样有兜底，但每次选了谁没有记录；做到最多的 vLLM IR 已经弃用，因为上游改成每家硬件一份模型代码，这一层不再需要。详见[第四章](#四一个好的选择层要满足四条)。

[^q2]: 问三句。部署者点名要的吗？是就报错。每次调用都可能发生吗？是就悄悄换，记个数，例如 all-reduce，以及关掉 E8M0 后 MoE 的 DeepGEMM。启动时只选一次的，有没有一定能成的兜底？有就换过去并打 warning，写明是哪一层、为什么，例如 NVFP4 的模拟实现；没有就报错并列出每个候选的理由，例如 4 bit 线性层。兜底不免费：4 bit 线性层如果先解量化再乘，读写的字节约是原来的 8.8 倍。详见[第五章](#五选不到时悄悄换还是报错)。
