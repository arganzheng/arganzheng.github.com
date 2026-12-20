---
layout: post
series: operator-development
title: "算子开发（10）：多实现的选择与回退"
subtitle: "Multiple Implementations: Selection, Fallback and Operator Granularity"
tags: [Operator, Kernel, vLLM, Quantization, Architecture, AI-Infra]
catalog: true
updated: 2026-12-19
---

> **更新 @2026-12-19**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。

本系列前面各篇一类一类地讲了算子怎么实现、怎么接进引擎，每一类都带着自己的一套「这一次用哪个实现」的办法：[《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html#8-为什么要有-customop)里 RMSNorm 用的 `CustomOp`，[《低比特线性层》](/low-bit-linear-layer-operators.html)的候选表，[《attention 后端与 KV cache》](/attention-backends-and-kv-cache-operators.html)的后端选择，[《MoE 层》](/moe-layer-operators.html)的 oracle 和每步查表，[《每步动态选择的算子——all-reduce 与采样》](/per-step-selected-operators-all-reduce-and-sampling.html)里每次调用才走的判断链，[《训练特有的算子——融合优化器与有状态的 FP8》](/training-only-operators-fused-optimizers-and-stateful-fp8.html)里优化器的三种实现。这一篇把它们放进同一张表比较，从比较里得出评判一个选择层的条件，再讨论回退该怎么设计、候选算子该拆多细，以及选择没有写进选择层时会写到哪里去。

开篇的例子是一个低比特线性层。用 vLLM v0.35.0 在一块 [H100](# "tip: NVIDIA Hopper 架构的数据中心 GPU，compute capability 为 9.0。本系列默认的硬件是 H100 SXM。") 上服务 Llama 3 8B 的 [GPTQ](# "tip: 一种训练后量化方法：逐层求解，把权重量化到 4 bit 或 8 bit，同时用二阶信息补偿误差。") 4 bit 量化版本，checkpoint 的量化配置是这样的：

```json title="GPTQ checkpoint 的 quantize_config.json（示意）"
{
  "bits": 4,
  "group_size": 128,
  "desc_act": false,
  "sym": true
}
```

权重是 4 bit、每 128 个输入通道共用一组 scale，激活仍是 bf16，这种组合叫 [W4A16](# "tip: 权重 4 bit、激活 16 bit 的写法；W8A8 是权重和激活都 8 bit。")。每层的 `qkv_proj` 是一个这样的线性层，vLLM 要在构造模型时为它挑一个矩阵乘 kernel，CUDA 上的候选有七个。本文的核心问题是：

> **一个 W4A16、group size 128 的线性层在 H100 上是怎样选到 kernel 的，候选全都不能做时会发生什么？[^q0] 整层大算子什么时候值得做？[^q1]**

> **「这一次用哪个实现」什么时候能定，由实现绑了什么决定：候选实现各要一份互不兼容的持久布局（权重的排法、KV cache 的排法）的，构造模型时就得定；绑本步消息大小或采样参数的，调用时才能定；执行方式（CUDA Graph、编译）再把「每步定」改成「每个捕获尺寸定一次」或「编译时定」。定得好不好，看四样：有序的候选、实现自己声明的能力、一个必定成功的兜底、一份能解释的选择结果。**

除 vLLM 外，训练侧的例子对着 PyTorch v2.14.0 和 Megatron-LM core_v0.18.0。

## 一、总览

本文按**从一次具体的选择到选择层的评判**来组织：第二章用一个 GPTQ 线性层的选择引出五个问题；第三章按「绑什么、什么时候定」把 v0.35.0 里选 kernel 或实现的机制放进一张主表，逐个说明它在表里的位置，再讲执行方式对时间点的影响和两套不选 kernel 的机制；第四章从比较里抽出评判一个选择层的四个条件；第五章单独讲其中最难的一条，回退；第六章退一步看候选本身，一个算子拆多细决定了有多少东西要选；第七章看选择没有写进选择层时写到了哪里。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从一个 GPTQ 线性层的选择到选择层的评判
flowchart TB
    subgraph GF["事实（第二、三章）"]
        direction TB
        C2["<b>一次选择里的五个问题（第二章）</b><br/>• 候选在哪登记，谁判断能不能做，取哪一个<br/>• 全都不能做时抛 ValueError<br/>• 怎么知道选了谁"]
        C3["<b>全部选择机制的比较（第三章）</b><br/>• 绑的东西决定最早、最晚什么时候能定<br/>• 十一行的主表，逐个机制说明<br/>• 执行方式改写每步定的时间点<br/>• 不选 kernel 的两套机制"]
        C2 -- "同样五个问题，问每一套机制" --> C3
    end
    subgraph GS["标准（第四、五章）"]
        direction TB
        C4["<b>评判选择层的四个条件（第四章）</b><br/>• 有序候选、能力自声明<br/>• 必定成功的兜底、可解释的结果<br/>• vLLM IR 满足三条仍被弃用"]
        C5["<b>回退设计（第五章）</b><br/>• 静默回退还是报错<br/>• 参考实现兜底的代价"]
        C4 -- "四个条件里最难的一条" --> C5
    end
    subgraph GB["边界（第六、七章）"]
        direction TB
        C6["<b>算子粒度（第六章）</b><br/>• 原语、复合算子、整层算子<br/>• 对融合、复用、测试的影响"]
        C7["<b>越层写法（第七章）</b><br/>• 选择写进模型代码、kernel launch、环境变量<br/>• 判断一处选择是否越层的三个问题"]
        C6 -- "选择不经过选择层时" --> C7
    end
    C3 -- "比较出好坏的标准" --> C4
    C5 -- "候选本身拆多细" --> C6
    classDef case fill:#e3f2fd,stroke:#1565c0
    classDef rule fill:#fff3e0,stroke:#b45309
    classDef bound fill:#e8f5e9,stroke:#2e7d32
    class C2,C3 case
    class C4,C5 rule
    class C6,C7 bound
```

**说明**：

- **事实 ① 一次选择里的五个问题**：`qkv_proj` 在 H100 上选到 `MacheteLinearKernel` 的过程里，有五件事要有人回答；每件事的细节指向[《低比特线性层》](/low-bit-linear-layer-operators.html)的对应小节（[第二章](#二从一个-gptq-线性层的选择看五个问题)）。
- **事实 ② 全部选择机制的比较**：十一行的主表，每行回答「绑什么」「什么时候定」「结果存在哪、改写了什么」「能否在运行中换」；CUDA Graph 和编译怎样改写「每步定」；`PluggableLayer` 与按硬件分开的模型目录单列（[第三章](#三按绑什么什么时候定比较全部选择机制)）。
- **标准 ① 评判选择层的四个条件**：有序候选、能力自声明、必定成功的兜底、可解释的结果，每个条件一张逐机制的小表；各套机制各满足几条，以及满足三条的 vLLM IR 为什么仍被弃用（[第四章](#四一个好的选择层要满足的四个条件)）。
- **标准 ② 回退设计**：四个条件里最难的一条：静默回退还是报错，各在什么情形下合适（[第五章](#五回退设计静默回退还是报错)）。
- **边界 ① 算子粒度**：选择层管的是同一粒度上的候选；一个算子拆多细，决定了有多少东西要选（[第六章](#六算子粒度的折中)）。
- **边界 ② 越层写法**：选择写进了模型代码、kernel launch 和环境变量时各有什么代价，上游对新模型又做了什么取舍（[第七章](#七越层写法)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一次选择里的五个问题 | H100 上 `qkv_proj` 的一次选择<br/>五个问题与各自的答案 |
| 三 | 全部选择机制的比较 | 绑的东西决定什么时候能定；权重按 kernel 排过却能在运行中切换的两个类<br/>主表<br/>`CustomOp`、vLLM IR、低比特线性层、attention 后端、MoE、all-reduce、采样、融合 pass、优化器<br/>执行方式改写「每步定」的时间点<br/>不选 kernel 的两套机制：`PluggableLayer` 与按硬件分开的模型目录 |
| 四 | 评判选择层的四个条件 | 有序候选：候选在哪登记、顺序谁给、部署者怎样覆盖<br/>能力自声明<br/>必定成功的兜底：选不到时怎样<br/>可解释、可观测<br/>各套机制对照四个条件<br/>vLLM IR 满足三条仍被弃用 |
| 五 | 回退设计 | 三个时间点的失败<br/>静默回退的例子<br/>报错的例子<br/>参考实现兜底的代价<br/>什么时候该静默、什么时候该报错 |
| 六 | 算子粒度 | 三种粒度<br/>QK-Norm：模型写原语，融合交给 pass<br/>整层算子：MoE 层<br/>拆多细 |
| 七 | 越层写法 | 写进模型代码<br/>写进 kernel 的 launch 函数<br/>写进环境变量<br/>判断一处选择是否越层 |
| 八 | 本文小结 |  |
| 九 | 自测 | 10 道题 |

Table: 本文的章节安排

## 二、从一个 GPTQ 线性层的选择看五个问题

### 1. H100 上 `qkv_proj` 的一次选择

Llama 3 8B 的 `qkv_proj` 输入维 4096，输出维 6144。构造这一层时，GPTQ 的量化方法类 `AutoGPTQLinearMethod` 把它的形状和量化参数装进一个 `MPLinearLayerConfig`：权重类型 [`uint4b8`](# "tip: vLLM 的标量类型名：无符号 4 bit 整数，带一个固定偏置 8，存的 0~15 解码成 -8~7。对称量化不需要单独存 zero point。")、激活 bf16、group size 128、没有 zero point。选择函数 `choose_mp_linear_kernel` 拿着这份配置，沿 CUDA 的候选表从前往后问：

| 顺序 | 候选 | 对这一层的回答 |
|---:|---|---|
| 1 | `CutlassW4A8LinearKernel` | 不能做：`CUTLASS W4A8 only supports FP8 (e4m3) activations` |
| 2 | `MacheteLinearKernel` | 能做：算力正好是 90，`uint4b8` 和 group size 128 都支持，4096 是 64 的倍数、6144 是 128 的倍数。**选中** |
| 3 ~ 7 | `HummingLinearKernel`、`MarlinLinearKernel`、`ConchLinearKernel`、`ExllamaLinearKernel`、`TritonW4A16LinearKernel` | 不再问 |

Table: H100 上 Llama 3 8B 的 qkv_proj 沿 CUDA 候选表的选择过程（vLLM v0.35.0）

选中的是一个类。权重加载完以后，`MacheteLinearKernel.process_weights_after_loading` 把 `qweight` 重排成 Machete 的分块布局，之后每次前向直接调它。

### 2. 五个问题

这一次选择里有五件事要有人回答：

| 问题 | 这个例子里的答案 | 展开的小节 |
|---|---|---|
| 候选在哪登记，按什么排 | `kernels/linear/__init__.py` 的 `_POSSIBLE_KERNELS`，每个平台一张按性能排好的列表；[compute capability](# "tip: NVIDIA GPU 的架构版本号，vLLM 写成整数：A100 是 80，H100 是 90，B200 是 100。") 为 90 时 Humming 被挪到 Marlin 前面 | [《低比特线性层》的「九张候选表」](/low-bit-linear-layer-operators.html#1-九张候选表)与[「顺序的依据」](/low-bit-linear-layer-operators.html#2-顺序的依据) |
| 谁判断一个候选能不能做 | 候选自己：`is_supported` 回答这台机器行不行，`can_implement(config)` 回答这一层行不行，都返回（能否，理由） | [「基类的方法」](/low-bit-linear-layer-operators.html#2-基类的方法) |
| 几个都能做时取谁 | 从前往后第一个通过的，后面的不再问 | [「选择循环」](/low-bit-linear-layer-operators.html#4-选择循环) |
| 全都不能做怎么办 | 抛 `ValueError`，消息里每个候选一条理由。这张表里没有「慢但一定能做」的实现 | [「全都选不到时」](/low-bit-linear-layer-operators.html#5-全都选不到时) |
| 怎么知道选了谁 | debug 日志里每种 kernel 一行；逐层要读层对象的 `quant_method.kernel`。成功时，被跳过的候选的理由不记录 | [「确认选中了谁」](/low-bit-linear-layer-operators.html#3-确认选中了谁) |

Table: 一次低比特线性层选择里的五个问题

**说明**：

- 这五个问题对任何一套选择机制都成立，第四章的四张小表逐机制回答它们；
- 这个例子里还藏着第六件事：**时间**。选择发生在构造层的时候，权重还没读进来；选中之后权重被重排成 Machete 的布局，表里别的 kernel 读不了（[「同一层在各 kernel 下的布局」](/low-bit-linear-layer-operators.html#9-同一层在各-kernel-下的布局)）。所以这项选择只能做一次，运行中不能换。RMSNorm 没有这个约束，all-reduce 则相反，不到调用时定不下来。第三章按这一点来排全部机制；
- 部署者能做的有两样：`--linear-backend` 把表过滤成只剩某个后端的候选，`VLLM_DISABLED_KERNELS` 按类名删候选（[「部署者能动的开关」](/low-bit-linear-layer-operators.html#6-部署者能动的开关)）。

## 三、按「绑什么、什么时候定」比较全部选择机制

> **同一个 vLLM 进程里为什么并存这么多套选择机制？每一套在什么时候做决定，由什么决定？[^q2]**

### 1. 绑的东西决定最早、最晚什么时候能定

一个实现**绑**了什么，指的是它正确运行所依赖的、自己之外的东西：一块按它的规矩排好的权重，一块按它的形状分配的 KV cache，或者这一次调用的消息有多大。绑的东西和时间的关系有三条：

1. **候选实现各要一份互不兼容的持久布局的，最晚在加载或构造时定**，定了就不能换。权重一旦按某个 kernel 的布局重排，别的 kernel 就读不了；KV cache 一旦按某个后端的要求分配，换后端就要重新分配；
2. **绑本步属性的，最早到调用时才能定**。消息多大、这一批里有没有带 seed 的请求、MoE 这一步进来多少 token，调用之前不知道；
3. **什么都不绑的，哪个时间点定都行**。RMSNorm 的输出只由这一次的输入决定，可以在构造层时定，也可以推迟到编译时。

第 1 条看的是**候选之间是否共用同一份持久布局**，不是这类算子有没有持久布局。低比特线性层和 MoE 层的权重都按 kernel 的要求排过，v0.35.0 里却各有一个在运行中切换实现的类：

| 类 | 持久布局 | 运行中在谁之间切换 | 为什么能切 |
|---|---|---|---|
| `RDNAHybridW4A16LinearKernel`<br/>ROCm 上的 W4A16 线性层 | 4 bit 权重只存一份：int8，形状 [N, K/2] | 每次调用按激活的行数 M：行数少的（上限 5 行，gfx1151 上 8 行）走 HIP 写的 skinny GEMM，其余走 Triton kernel | skinny kernel 直接读这份缓冲区；Triton kernel 用 `w_q.view(torch.int32)` 把同一块内存看成 [N, K/8] |
| `TritonOrDeepGemmExperts`<br/>块量化 FP8 的 MoE 专家实现 | 专家权重只做一套加载后处理：`prepare_fp8_weights` 直接取 `DeepGemmExperts` 的 | 每步按形状：通过 `_valid_deep_gemm` 检查的走 DeepGEMM，否则走 Triton | `apply` 把同一对 `w1`、`w2` 交给选中的那个专家实现 |

Table: 权重按 kernel 排过、却能在运行中切换实现的两个类（vLLM v0.35.0）

**说明**：

- 两个类都把切换做在**一个候选的内部**：对选择层来说它们各是一个候选，构造时照常只选一次；内部的两个 kernel 读同一份权重，切换不用动任何持久数据；
- Machete 和 Marlin 之间做不到这一点：两者要的是两种排法，想在运行中换，就得把权重存两份；
- `RDNAHybridW4A16LinearKernel` 另有一条要多存一份数据的路：配置项 `rdna_hybrid_w4a16_prefill_dequant` 打开时，加载后再缓存一份解量化的稠密权重，256 行及以上的调用改走普通的稠密 GEMM，这份拷贝是 4 bit 权重的 4 倍大；
- 所以主表的「绑什么」一列写的是「各实现互不兼容的持久布局」。

同时绑两样的拆成两次定：MoE 层既绑各专家实现互不兼容的权重布局，又绑本步的 token 数，于是构造时选一次专家实现，每步再查一次分块参数。

绑的东西给出的是最早、最晚的界限，另有两件事也影响时间点：执行方式（CUDA Graph、编译）会把「每步定」改成「每个捕获尺寸定一次」或「编译时定」，本章第 12 节讲；Megatron-LM 的优化器在导入时选定，原因是依赖探测，和绑什么无关，本章第 11 节讲。

把一次 vLLM 启动按时间排开，各套机制落在这些位置：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：一次 vLLM 启动中各套选择机制在何时做决定，以及决定之后被固化的东西（v0.35.0）
flowchart TB
    S0["<b>导入与 worker 启动</b><br/>• 按硬件分开的模型目录：按平台导入某一家的模型实现<br/>• 平台插件用 register_oot 登记替换类<br/>• all-reduce：CudaCommunicator 逐个构造候选，探测硬件<br/>• vLLM IR：装优先级表"]
    S1["<b>构造模型</b><br/>• PluggableLayer：实例化时把层的类换成插件登记的<br/>• CustomOp：选一个 forward_* 方法存起来<br/>• 低比特线性层：选 kernel 类<br/>• attention：选后端类<br/>• MoE：选专家实现"]
    S2["<b>加载权重之后</b><br/>• 线性层的权重按选中的 kernel 重排<br/>• MoE 的专家权重按选中的后端转换，拼装 kernel"]
    S3["<b>编译（开编译时）</b><br/>• 融合 pass：按模式把一段子图换成融合 kernel，每个 token 数范围一次<br/>• vLLM IR：在图上把算子换成选中的实现"]
    S4["<b>分配 KV cache、捕获 CUDA Graph</b><br/>• KV cache 的布局和块大小按选中的后端定<br/>• 图内的每步选择在捕获时走一遍，结果录进图里"]
    S5["<b>每一步</b><br/>• all-reduce：按消息大小走判断链<br/>• MoE：按 token 数查分块参数<br/>• 采样：按这一批请求的参数选融合或分步"]
    S0 --> S1
    S1 -- "选择结果改写持久布局" --> S2
    S2 --> S3
    S3 --> S4
    S4 -- "之后只剩绑本步属性的选择" --> S5
```

**说明**：

- **前三格里的选择都只做一次**。其中改写了数据布局的两项（线性层 kernel、MoE 专家实现）和决定 KV cache 布局的一项（attention 后端）必须落在这里；`CustomOp` 落在这里是因为早定省事，不是因为不能晚；
- **编译那一格只在开编译时存在**。什么都不绑的选择可以推迟到这里，好处是选之前图上还能做跨算子的融合（[《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html#2-开编译参考实现能被融合)讲开编译时默认走参考实现的原因的一章）；
- **最后一格是绑本步属性的选择**。all-reduce 和 MoE 的查表在模型的 `forward` 里面，开了 [CUDA Graph](# "tip: CUDA 的一种执行方式：把一串 kernel 启动录下来，之后一次提交整串重放，省掉每次启动的 CPU 开销。重放时不执行 Python。") 时它们只在捕获每张图时执行一次，「每步定」变成「每个捕获尺寸定一次」；采样在 `forward` 之外，每步都真的判断（[《每步动态选择的算子——all-reduce 与采样》的「和 CUDA Graph、编译的配合」](/per-step-selected-operators-all-reduce-and-sampling.html#3-和-cuda-graph编译的配合)）；
- 每往下走一格，前面的选择被固化得更深：重排过的权重、编译缓存、CUDA Graph 里录下的 kernel。改了靠前的选择，要么重新加载，要么让缓存失效、重新捕获。

### 2. 主表：选 kernel 或实现的十一行

| 机制 | 绑什么 | 什么时候定 | 结果存在哪、改写了什么 | 能否在运行中换 |
|---|---|---|---|---|
| `CustomOp` | 不绑 | 构造层时 | 层对象的 `_forward_method`，一个方法引用<br/>不改写数据 | 原理上能；机制只在构造时选一次 |
| vLLM IR 的优先级表（已弃用） | 不绑 | 装表在 worker 启动时<br/>选择在编译时；不开编译则每次调用 | `IrOp._priority_impls`，每个算子进程内一份<br/>开编译时选中的实现被替换进图<br/>不改写数据 | 能：不开编译时每次调用都沿表重选 |
| 低比特线性层的候选表 | 各 kernel 互不兼容的权重布局 | 构造层时选<br/>权重加载后按选中的 kernel 重排 | 层上的 `quant_method.kernel`（FP8 是 `quant_method.fp8_linear`）<br/>改写层上的权重参数 | 不能：换 kernel 要重排权重<br/>候选内部共用一份权重的可以：`RDNAHybridW4A16LinearKernel` |
| attention 后端 | 各后端互不兼容的 KV cache 布局与块大小<br/>每步的元数据 | 构造 attention 层时，结果按配置缓存 | `Attention.attn_backend`（类）与 `Attention.impl`（实例）<br/>决定 KV cache 的布局和块大小 | 不能：换后端要重新分配 KV cache |
| MoE 层 | 各专家实现互不兼容的专家权重布局<br/>跨卡通信方式 | 构造时选专家实现<br/>权重加载后转换、拼装 | 层上的 `quant_method.moe_kernel`，里面有 `fused_experts` 和 `prepare_finalize`<br/>改写专家权重 | 不能：换专家实现要重新转换权重<br/>候选内部共用一份权重的可以：`TritonOrDeepGemmExperts` |
| ^^ | 本步的 token 数 | 每步：专家实现的 `apply` 开头查分块参数<br/>回放 CUDA Graph 时：每个捕获尺寸一次 | 不存：一个字典，作为编译期常量传给 kernel<br/>不改写数据 | 能：下一步重新查 |
| all-reduce | 本步消息的大小 | 启动时建候选<br/>每次调用走判断链<br/>回放 CUDA Graph 时：每个捕获尺寸一次 | 不存<br/>不改写数据 | 能：各候选读写同一个普通张量 |
| 采样 | 本步这一批请求的采样参数 | 启动时探测<br/>每步判断 | 不存<br/>不改写数据 | 能：两条路读同一份 logits |
| 编译期的融合 pass | 图里相邻的算子模式 | 编译时，每个 token 数范围一次 | 编译出的图，进编译缓存<br/>不改写数据 | 不换：改了开关，缓存失效后重新编译 |
| 优化器实现（PyTorch） | 不绑：三种实现读写同一份状态 | 构造优化器时传参<br/>都没传时每次 `step` 判断，结果不变 | `param_groups` 里每组的 `foreach`、`fused`<br/>不改写数据 | 原理上能：状态不用转换 |
| 优化器实现（Megatron-LM） | 不绑；按环境里装了哪些库探测 | 导入 `megatron.core.optimizer` 时 | 模块里 `Adam` 这个名字指向的类；模块变量 `USING_PYTORCH_OPTIMIZER`<br/>不改写数据 | 进程内不换：导入只执行一次 |

Table: vLLM v0.35.0 与训练侧选 kernel 或实现的机制（训练侧两行对着 PyTorch v2.14.0、Megatron-LM core_v0.18.0）

**说明**：

- 十一行按本系列各篇的先后排，每行选的是 kernel 或实现。`PluggableLayer` 和按硬件分开的模型目录不选 kernel，换的是整个层的类和整个模型的实现，单列在本章第 13 节；
- **「绑什么」和「什么时候定」是对应的**：
  - 不绑的三行（`CustomOp`、IR、PyTorch 的优化器）时间点各不相同；
  - 绑互不兼容持久布局的三行（线性层、attention、MoE 的第一行）都在构造时；
  - 绑本步属性的三行（MoE 的第二行、all-reduce、采样）都在调用时；
  - 融合 pass 绑的是图的形状，只能在有图的时候定，也就是编译时；
- **Megatron-LM 那一行的时间点不是由「绑什么」决定的**：它什么都不绑，定在导入时是因为选法是探测依赖库（本章第 11 节）；
- **第四列写了「改写」或「决定」的三行，就是绑互不兼容持久布局的三行**。一项选择只要改写了别的数据，就只能做一次，除非几个实现读的是改写后的同一份；
- **「不存」的三行在 CUDA Graph 下有一个隐含的存放处**：捕获时被选中的 kernel 录在图里，回放时不再判断。采样在图外，不受影响（本章第 12 节）；
- 候选在哪登记、谁声明能力、部署者怎样覆盖、选不到时怎样、结果怎样观测，这五项逐机制列在第四章的四张小表里（[有序候选](#1-有序候选平台给默认部署者可覆盖)、[能力声明](#2-实现自己声明能力)、[兜底](#3-表尾有一个必定成功的实现)、[观测](#4-选择结果可解释可观测)）；
- 要回答「这一层到底跑的哪个 kernel」，得按第四列到不同的对象上去读。按症状排查的顺序见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

### 3. `CustomOp`：什么都不绑，构造层时按平台选一个方法

`CustomOp` 的子类给每个平台写一个 `forward_*` 方法，再写一个用 PyTorch 原语的 `forward_native`。构造时 `dispatch_forward` 先看这个类是否启用（`custom_ops` 里的 `all` / `none` 给默认值，`+名字` / `-名字` 逐类覆盖；部署者没写时，开 [Inductor](# "tip: torch.compile 默认的后端，把计算图里的原语融合后生成 kernel。") 编译补 `none`，否则补 `all`），启用了再按平台挑一个方法存进 `self._forward_method`。机制和 RMSNorm 的例子见[《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html#9-customop-的机制注册构造时选方法调用)讲 `CustomOp` 机制的一节。

**说明**：

- 这里没有候选表：一个平台对应一个方法，方法没写就用基类的默认（`forward_hip` 转给 `forward_cuda`，其余转给 `forward_native`）。同一个平台上想在几个实现之间挑，只能在方法体里写 `if`；
- 它不绑任何东西，本可以晚定。定在构造时的后果是：开编译时为了让 Inductor 看见原语，只能整类停用、走 `forward_native`，「编译时再挑」这件事它做不了；
- `CustomOp` 的 `__new__` 也查树外注册表，所以一个 `CustomOp` 子类同样能被平台插件整个换掉（本章第 13 节）。

### 4. vLLM IR 的优先级表：什么都不绑，可以推迟到编译时

vLLM IR（`vllm/ir/`）在 `CustomOp` 和各家 kernel 之间加了一层：每个算子一份原语写的参考实现，各家实现用 `register_impl` 登记在算子名下，一张按平台给默认值的优先级表决定用哪个。worker 启动时装表，过滤掉 `supported` 为假的实现、保证表尾有一个什么参数都接的；开编译时在图上逐节点把算子换成表里第一个 `supports_args` 为真的实现（这一步叫 [lowering](# "tip: 把高一层的表示换成低一层的具体实现。这里指把图里的 IR 算子节点换成某个实现的调用。")），不开编译时每次调用都沿表找一遍。

它在表里的位置：不绑任何东西，所以能把选择推迟到编译时，也能每次调用都选；部署者能用 `--ir-op-priority` 写完整的顺序，本文比较的机制里只有它做得到。

这一层已弃用。`docs/design/vllm_ir.md` 顶部写明不要再往里加新算子，`--ir-op-priority` 用了会打一条弃用警告；v0.35.0 里代码还在，`RMSNorm.forward_native` 仍然经过它。上游列出的去向是把其中的算子迁回 `CustomOp` 分发，再删除 `vllm/ir`。它的思想见[《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html#11-forward_native-里的-iropsrms_normvllm-ir-的思想)讲 vLLM IR 思想的一节，它满足哪几个条件、为什么仍被撤掉见第四章第 6 节。

### 5. 低比特线性层的候选表：各 kernel 的权重布局互不兼容，构造时选、加载后重排

第二章已经走过一遍。它和 `CustomOp` 的区别有两处：同一个平台上**有多个候选**，每个候选自己声明能做什么；选中之后**权重被重排**成只有这个 kernel 能读的布局，所以这项选择不能晚于加载。九张表、选择循环、开关和树外登记都在[《低比特线性层》](/low-bit-linear-layer-operators.html)里。

**说明**：

- 九张表共用同一个结构（禁用检查、`is_supported`、`can_implement`，首个命中），选不到时的行为却分两种：mixed precision、int8、FP8 的表里没有必定成功的实现，全被拒就抛 `ValueError`；NVFP4、MXFP4、MXFP8、MXFP6 的表里放了解量化再矩阵乘的模拟实现（[「新格式与模拟实现」](/low-bit-linear-layer-operators.html#8-新格式与模拟实现)）；
- 九张表的候选里，运行中会切换 kernel 的是 ROCm 上的 `RDNAHybridW4A16LinearKernel`：它内部的两个 kernel 读同一份缓冲区，每次调用按激活的行数切换（本章第 1 节的表）。**能不能晚定，看的是候选之间是否共用同一份布局，不是看算子是哪一类。**

### 6. attention 后端：绑 KV cache 布局与每步的元数据，构造 attention 层时选

每个 `Attention` 层构造时调一次 `get_attn_backend`，拿到一个后端类；一个后端管四样东西（KV cache 的排法、写入、读取与计算、每步的元数据），要换一起换。优先级表、能力检查和报错见[《attention 后端与 KV cache》的「什么时候选哪种后端」](/attention-backends-and-kv-cache-operators.html#五什么时候选哪种后端)一章。

它和线性层一样是「有序表 + 实现自己声明能力」，选法却不同。线性层是**首个命中**，CUDA 和 ROCm 上的 attention 是**全部求值**再取最靠前的：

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

**说明**：

- 首个命中省掉后面候选的检查，代价是成功时丢掉了前面的拒绝理由，部署者看不到「为什么没选更靠前的那个」。IR 的 `dispatch`、MoE 的 `try_backend`、all-reduce 的判断链也是首个命中；
- 全部求值多花几次检查，换来成功时也能解释，还支持一类首个命中做不到的诊断：部署者写了 `--block-size` 而没指定后端时，选完之后检查有没有排位更靠前的后端**只**因为块大小被拒，有就告警 `--block-size … precluded higher-priority backend(s)`；
- 各平台的写法不统一：CPU 上没有表，XPU 上是一串 if-else，对「部署者指定了一个用不了的后端」的处理也不同（[「ROCm、CPU、XPU 的做法」](/attention-backends-and-kv-cache-operators.html#6-rocmcpuxpu-的做法)）。

### 7. MoE 层：同时绑两样，拆成两次定

MoE 层绑的东西有两类，生效的时间不同，所以决定也分两次：

| | 第一次：选专家实现 | 第二次：查分块参数 |
|---|---|---|
| 绑什么 | 各专家实现互不兼容的专家权重布局、跨卡通信方式 | 本步进入这一层的 token 数 |
| 什么时候 | 构造层时，`quant_method.__init__` 里 | 每步，专家实现的 `apply` 开头 |
| 谁来选 | `fused_moe/oracle/` 下按量化格式分的九个 oracle | `try_get_optimal_moe_config` |
| 选完之后 | 权重按选中的后端转换，拼装成 kernel，不能再换 | 一组块大小作为编译期常量传给 Triton kernel，下一步重新查 |

Table: MoE 层的两次决定（vLLM v0.35.0）

[oracle](# "tip: vLLM 的 MoE 层里按量化格式分的选择函数：排出候选顺序，逐个问专家类能不能做，返回第一个答应的。") 的候选顺序、`is_supported_config` 的检查和手动指定见[《MoE 层》的「构造时的决定：选专家实现」](/moe-layer-operators.html#六构造时的决定选专家实现)，查表见[「每步的决定：按 token 数查分块参数」](/moe-layer-operators.html#七每步的决定按-token-数查分块参数)。

**说明**：

- 第二次决定能动的范围有边界：不改变权重的摆法，不改变和通信段约定的激活格式。在这个范围里，除了分块参数，还有要不要排序、`TritonOrDeepGemmExperts` 每步在 DeepGEMM 和 Triton 之间二选一（两个实现吃同一份权重），都是每步定的（[「每步定下的其他事」](/moe-layer-operators.html#5-每步定下的其他事)）；
- 这些每步的决定写在各专家类的 `apply` 里，不经过 oracle，`--moe-backend` 这类开关也管不到它们。

### 8. all-reduce：绑本步消息的大小，每次调用走判断链

张量并行下每个行并行线性层之后要做一次 all-reduce，消息大小等于本步 token 数乘隐藏维乘每个数的字节数，每步都不同；各实现又各有适用的大小范围。所以选择分两级：启动时 `CudaCommunicator.__init__` 把这台机器上可能用到的候选都建出来，每个候选在自己的构造函数里探测硬件，结果写进 `disabled`；每次调用时 `all_reduce` 里的一串 `if` 逐个问候选的 `should_*` 方法「这个输入接不接」，第一个接的执行。判断链和各候选的条件见[《每步动态选择的算子——all-reduce 与采样》的「什么时候选哪种（all-reduce）」](/per-step-selected-operators-all-reduce-and-sampling.html#五什么时候选哪种all-reduce)一章。

**说明**：

- 它和线性层的候选表是同一个形状（有序、候选自己回答、首个命中），差别全在时间：能力声明拆成了启动时的 `disabled` 和每次调用的 `should_*` 两半，后一半只读张量的元信息，不碰 GPU；
- 没被选中的候选也要常驻：启动时不知道之后会遇到多大的消息，每个候选的缓冲区都要建好。这是绑本步属性的选择独有的代价（[「代价」](/per-step-selected-operators-all-reduce-and-sampling.html#2-代价)）；
- 开编译时，一部分选择提前到编译期：融合 pass 对 token 数不超过某个上限的那几段，把「all-reduce + RMSNorm」换成一个融合 kernel，这一处就不再经过判断链（[「编译期怎样定下一个每步才定的东西」](/per-step-selected-operators-all-reduce-and-sampling.html#4-编译期怎样定下一个每步才定的东西)）。

### 9. 采样：绑本步各请求的采样参数，每步判断

采样只有两条路：一个融合 kernel 一次做完过滤和抽样，或者分步做。启动时 `Sampler.__init__` 探测融合 kernel 能不能用；每步 `Sampler.sample` 看这一批请求：没有任何请求开 top-k / top-p、有请求要处理后的 logprobs、有贪心请求、有请求显式带了 `seed`，四条任一成立，这一批就走分步采样（[「四个排除条件」](/per-step-selected-operators-all-reduce-and-sampling.html#2-四个排除条件)）。

**说明**：

- 候选只有两个，条件对两个融合 kernel 相同，所以能力判断由调用方统一做，没有让候选各自声明。候选一多，这种写法就要换成 all-reduce 那样的 `should_*`；
- 选择是**全批一起定**的：一批里只要有一个带 `seed` 的请求，其他请求也跟着走分步采样；
- 采样在模型的 `forward` 之外，不进 CUDA Graph，是三项「每步定」的选择里唯一在任何执行方式下都每步执行判断的（本章第 12 节）。

### 10. 编译期的融合 pass：绑相邻的图模式，编译时定

融合 pass 选的是「这一段子图用几个 kernel 做」：在图里找到一个模式（比如「加残差的 RMSNorm 后面接静态 FP8 量化」），换成一个手写的融合 kernel；找不到，图保持原样。v0.35.0 的 `vllm/compilation/passes/fusion/` 下有 18 个 pass 类，`PostGradPassManager.configure` 按 `PassConfig` 的各个开关决定加入哪些。做法见[《算子的实现路线》](/operator-implementation-routes.html#5-图上按模式替换认出一段子图换成手写的融合-kernel)讲图上按模式替换的一节。

**说明**：

- 它绑的是**图的形状**：模式要求这几个算子相邻、参数取特定的值。模型代码稍有变化，模式可能匹配不上，而匹配不上不报错；
- 「选不到」的后果最轻：原图本来就能跑，只是没有融合；
- 每个 pass 用 `is_applicable_for_range` 回答自己对哪些 token 数范围生效，一个范围编译一份图。绑本步属性的选择（all-reduce 用哪个实现）就是靠这个提前到编译期的（本章第 12 节）；
- 上游对新模型的做法是把融合直接写进模型代码，不再靠 pass（第六章第 2 节）。

### 11. 训练侧：优化器实现的选择

训练侧「一个算子多个实现」最典型的是优化器的一步。两个例子的选法截然不同：

- **PyTorch 的 Adam / AdamW**（v2.14.0）有单张量循环、foreach、fused 三种实现，三者读写同一份状态，不绑布局。用户传了 `foreach=` 或 `fused=` 就按用户的；都没传时，每次 `step` 调 `_default_to_fused_or_foreach` 按参数的类型和设备判断，默认不会选 fused（[《训练特有的算子——融合优化器与有状态的 FP8》的「没有指定时默认用哪种」](/training-only-operators-fused-optimizers-and-stateful-fp8.html#4-没有指定时默认用哪种)）；
- **Megatron-LM**（core_v0.18.0）在导入 `megatron/core/optimizer/__init__.py` 时用三级 `try` / `except ImportError` 定下 `Adam` 这个名字指向谁：[Transformer Engine](# "tip: 简称 TE，NVIDIA 的 Transformer 训练加速库，提供 FP8 训练与融合算子。") 的 `FusedAdam`，导入失败换 [Apex](# "tip: NVIDIA 早年的 PyTorch 扩展库，提供融合优化器、混合精度等组件。") 的，再失败换 `torch.optim.AdamW`（[「Megatron-LM：按导入是否成功在三个库之间回退」](/training-only-operators-fused-optimizers-and-stateful-fp8.html#2-megatron-lm按导入是否成功在三个库之间回退)）。

**说明**：

- 前一个按「能力」选，后一个按「装了什么」选。按导入是否成功来选，候选的顺序、能力和回退都写在同一段 `try` 里，没有可以单独配置或观测的部分；
- **Megatron-LM 的选择定在导入时，不是由「绑什么」决定的**。三个优化器算的是同一个更新，保存的都是每个参数一份 `exp_avg`、`exp_avg_sq`，没有哪一个要求把参数或状态重排成自己的布局，按绑的东西看，它可以晚到构造优化器时再定。它落在导入时，是因为这段代码做的是**依赖探测**：看环境里装了哪些库，而不是比较几个实现谁适合这一组参数。主表里它的「绑什么」一格因此写「不绑；按环境里装了哪些库探测」；
- 三级回退的三个实现并不等价：前两个是融合 kernel，最后一个默认落到 foreach，每个参数一步读写的字节数从 28 变成 80，名字却都叫 `Adam`。这类回退该不该静默，第五章讨论。

### 12. 执行方式会改写「每步定」的时间点

主表里写「每步」的三项，前提是每一步都真的执行那段做判断的 Python。CUDA Graph 回放时不执行 Python，开编译时融合 pass 又会把图里的一段换掉，所以同一项选择在不同的执行方式下落在不同的时间点：

| 选择 | 不捕获、不编译 | 回放 CUDA Graph | 开编译且融合 pass 生效 |
|---|---|---|---|
| all-reduce 用哪个实现 | 每次调用走判断链 | 捕获每张图时走一遍，选中的 kernel 录进图里：每个捕获尺寸定一次 | token 数不超过 `max_token_num` 的编译范围：编译时把「all-reduce + RMSNorm」换成融合 kernel，不再经过判断链<br/>超过的范围：同前两列 |
| MoE 的分块参数 | 每步在专家实现的 `apply` 开头查 | 捕获每张图时查一次，块大小随 kernel 录进图里：每个捕获尺寸定一次 | 不受影响：`moe_forward` 是不透明的自定义算子，融合 pass 不改它的内部 |
| 采样走融合还是分步 | 每步判断 | 每步判断：采样在模型的 `forward` 之外，不进图 | 每步判断 |

Table: 三项「每步定」的选择在三种执行方式下的时间点（vLLM v0.35.0）

**说明**：

- **CUDA Graph 只对落在捕获档位内的 batch 回放**。H100 默认的捕获上限是 512 个 token，超过上限的 batch（例如一个 8192 token 的 prefill）不回放图，图内的两项对它仍然每步定。捕获方式和档位见[《算子的运行与排障》的「与 CUDA Graph 的配合」](/operator-runtime-and-troubleshooting.html#七与-cuda-graph-的配合)一章；
- **捕获时的选择对这张图的每次回放都成立**：一张图对应一个补齐后的固定尺寸，也就对应固定的消息大小和 token 数。由此对每步的判断有一条约束：`should_*` 的答案只能依赖捕获时就确定的东西（形状、dtype、卡数、拓扑），不能依赖张量里的数（[《每步动态选择的算子——all-reduce 与采样》的「和 CUDA Graph、编译的配合」](/per-step-selected-operators-all-reduce-and-sampling.html#3-和-cuda-graph编译的配合)）；
- **融合 pass 按编译范围定**：`AllReduceFusionPass.is_applicable_for_range` 只有一行判断，`compile_range.end <= self.max_token_num`。H100、TP = 4、Llama 3 8B 上 `max_token_num` 是 256：不超过 256 个 token 的范围在编译时就换成了融合 kernel，更大的范围图里仍是 all-reduce 节点，运行时照旧走判断链（[「编译期怎样定下一个每步才定的东西」](/per-step-selected-operators-all-reduce-and-sampling.html#4-编译期怎样定下一个每步才定的东西)）；
- **时间点由「算子绑什么」和「执行图怎样捕获」共同决定**。绑什么给出最早、最晚的界限；执行方式决定做判断的那段代码实际多久跑一次。绑本步属性的选择能提前，是因为捕获和编译把形状离散成了有限个档位或范围，每个档位里要看的属性已经固定。

### 13. 不选 kernel 的两套机制：`PluggableLayer` 与按硬件分开的模型目录

主表的每一行都在回答「同一个算子的几个实现里，这一次用哪个」。v0.35.0 里还有两套机制换的不是 kernel，而是算子所在的容器：`PluggableLayer` 换掉整个层的类，`vllm/models/` 下按硬件分开的模型目录换掉整个模型的实现。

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

**说明**：

- **它们不在主表里，是因为不选 kernel**。主表的「绑什么」问的是几个候选实现之间共不共用数据；这两套机制换上来的是一个完整的类或一份完整的模型代码，里面还选不选 kernel、怎么选，由换上来的代码自己决定；
- **它们和主表的各行可以同时生效**：一个层先由 `PluggableLayer` 决定用哪个类，这个类内部再由候选表选 kernel。

`PluggableLayer` 不按平台分 `forward_*` 方法，而是让树外（[OOT](# "tip: out-of-tree，指不在 vLLM 主仓库里的硬件插件，例如昇腾的 vllm-ascend。")）的平台插件在层实例化时把整个类换掉：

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

节选省略了 `__new__` 开头的 `try` / `except`、树内用的 `register` 和 `register_oot` 末尾区分带不带括号两种写法的几行。

**说明**：

- 模型代码写 `VitMropeSetup(...)` 时，Python 先调 `__new__`。它[拿被实例化的类的名字](#pl-key)去[查 `op_registry_oot`](#pl-lookup)，查到就[创建插件登记的那个类的对象](#pl-new)，查不到就创建被实例化的那个类；
- 插件一侧写 `@VitMropeSetup.register_oot`，[登记的键](#pl-reg)默认是被替换的树内类的类名。v0.35.0 测试里的示例插件就是这样写的（`tests/plugins/vllm_add_dummy_platform/` 下的 `dummy_custom_ops.py`）；
- 替换类要是原类的子类：`__new__` 返回的对象是原类的实例时，Python 才会接着调 `__init__`。`docs/design/plugin_system.md` 也写明替换类必须继承被替换的类、保持构造参数不变；
- 登记按**具体类名**匹配。给 `MoERunner` 登记的替换类不会作用到它的子类上，那些子类要各自登记；
- 树内的类用 `@PluggableLayer.register("名字")` 把自己记进 `op_registry`，v0.35.0 的 `vllm/` 下有 20 处：三种并行线性层（`ReplicatedLinear`、`ColumnParallelLinear`、`RowParallelLinear`）、词表嵌入与 `ParallelLMHead`、`LogitsProcessor`、MoE 的 `RoutedExperts` 和 `GateLinear`、MLA 的包装层、几种状态空间模型和线性注意力的层等。直接继承 `PluggableLayer` 的类有 15 个，其中 `LinearBase`、`FusedMoERouter`、`MoERunnerInterface` 是基类，它们的子类都跟着可替换。

它和前面各项**正交**。`QKVParallelLinear` 是 `LinearBase` 的子类，所以是一个 `PluggableLayer`；它内部的 `quant_method` 又通过候选表选了一个 kernel。一个平台插件可以两头都动，也可以只动一头：

| 插件想换的东西 | 用哪个入口 | 换完之后 |
|---|---|---|
| 这个线性层的 GEMM kernel | `register_linear_kernel` 往候选表里加一个候选 | 层的类不变，候选表多一项，照常按能力选 |
| 整个线性层（参数怎么建、权重怎么加载、前向怎么走） | `@ColumnParallelLinear.register_oot` | 层的类换成插件的，里面还选不选 kernel 由插件决定 |
| 一个 `CustomOp` 层在自己平台上的前向 | 实现 `forward_oot`，或用 `CustomOp.register_oot` 换掉整个类 | 前者只多一个方法，后者同 `PluggableLayer` |

Table: 树外平台插件替换线性层的三种粒度

**说明**：

- `CustomOp.__new__` 里是同样的查表，两个基类共用 `op_registry_oot` 这一张表。差别在基类的文档字符串里：`PluggableLayer` 是由别的模块拼成的、带参数和状态的层，不提供按平台的 `forward_*` 分发；
- 它没有能力声明，也没有回退：登记了就换，不问这一层的配置适不适合。重名登记在导入插件时就 `assert` 失败；
- 类被换掉以后，树内代码里的 `isinstance` 判断要认得替换类。LoRA 的各个层用 `maybe_get_oot_by_class(ColumnParallelLinear)` 取「当前实际会被实例化的类」来比较，就是为这个。

**按硬件分开的模型目录**是 v0.35.0 里另一处「换整个实现」的地方，粒度更大。`vllm/models/` 下每个模型一个目录，里面按厂商分 `nvidia/`、`amd/` 等子目录，各放一份完整的模型代码；模型包的 `__init__.py` 在导入时按平台挑一份：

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

这是上游在 [RFC #42770](https://github.com/vllm-project/vllm/issues/42770) 里定下的方向：模型代码按硬件厂商分开，每家按自己手里的 kernel 写融合和分派。它和 `PluggableLayer` 的差别是谁来换：`PluggableLayer` 让仓库外的插件换一个层，模型目录是仓库内每家各维护一份模型。分开之后，原本要靠选择层回答的「这个平台用哪个 kernel」有一部分直接写在了那一家的模型代码里，第七章第 1 节回到这一点。

## 四、一个好的选择层要满足的四个条件

> **评判一个选择层看哪些条件？vLLM 的各套机制各满足了几条？[^q3]**

这一章给的是评判条件，用来衡量已有的或新写的一处选择，不是一套架构设计。

### 1. 有序候选：平台给默认，部署者可覆盖

候选要登记在一个找得到的地方，排成一张有序的表，顺序表达「同样能做时谁更快」。顺序由两方决定：平台维护者最清楚自己的硬件上谁快，给默认值；部署者最清楚自己的负载，要能覆盖。

| 机制 | 候选在哪登记 | 默认顺序由谁给 | 部署者能做到哪一步 |
|---|---|---|---|
| vLLM IR（已弃用） | `register_impl` 登记在算子名下 | 平台对象的 `get_default_ir_op_priority` | 写完整的顺序：`--ir-op-priority.rms_norm=aiter,vllm_c,native`，部署者写的排在平台默认的前面；用了会打弃用警告 |
| 低比特线性层 | `kernels/linear/__init__.py` 的九张表；树外用 `register_linear_kernel` 追加到表尾 | 源码里的列表，外加按算力挪动 Humming 的一条规则 | 删候选（`VLLM_DISABLED_KERNELS`），或过滤成只剩一个后端（`--linear-backend`）；插件追加的 kernel 只能在表尾 |
| attention 后端 | `AttentionBackendEnum` 与 `register_backend` | 平台的 `_get_backend_priorities`，按算力和模型类型分支 | 指定一个：`--attention-backend`、`backend_per_kind` |
| MoE 专家实现 | `fused_moe/oracle/` 九个文件里的枚举与候选顺序；树外用 `Platform.get_moe_backends()` | 各 oracle 的排表函数，按平台和并行配置调整 | 指定一个：`--moe-backend` |
| MoE 的分块参数 | `fused_moe/configs/` 下 369 个调优 JSON | 没有顺序：按 token 数取最近的键 | 换一套调优文件：`VLLM_TUNED_CONFIG_FOLDER` 指向自己的目录 |
| all-reduce | `CudaCommunicator.__init__` 逐个构造 | `all_reduce` 里 `if` 的先后 | 开关单个候选：一组环境变量和 `disable_custom_all_reduce` |
| 融合 pass | `PostGradPassManager.configure` 按 `PassConfig` 加入 pass；模式登记在各 pass 里 | `configure` 里加入的先后 | 开关单个 pass：`--compilation-config` 里的 `pass_config`、优化级别 |
| `CustomOp` | 层类上的 `forward_*` 方法；类用 `@CustomOp.register` 登记名字 | 没有表：一个平台一个方法 | 整类开关：`custom_ops` 里写 `all` / `none`，`+名字` / `-名字` |
| 采样 | 没有表：`Sampler.sample` 里的两条路 | 没有表 | 整体开关：`VLLM_USE_FLASHINFER_SAMPLER` |
| 优化器实现（PyTorch） | 写在 `adam()` 里的三个函数 | `_default_to_fused_or_foreach`，按参数的类型与设备 | 指定一个：`foreach=`、`fused=` |
| 优化器实现（Megatron-LM） | 写死的三级 `try` / `except ImportError` | `try` 的先后 | 装或不装 Transformer Engine、Apex |

Table: 各套机制里候选在哪登记、顺序由谁决定、部署者能覆盖到什么程度（vLLM v0.35.0；训练侧两行对着 PyTorch v2.14.0、Megatron-LM core_v0.18.0）

**说明**：

- 能写**完整顺序**的只有已弃用的 IR 优先级表；其余的要么只能指定一个，要么只能删候选或开关候选；
- 只能删、不能排的表有一个共同的限制：没有办法让 Marlin 排在 Machete 前面而又保留 Machete 作后备；
- 后四行没有候选表：`CustomOp` 和采样的候选是写死的方法或分支，两个优化器的候选写在函数体和 `try` 里。

### 2. 实现自己声明能力

「这个实现能不能做这一组参数」应该由实现自己回答，写在实现旁边，而不是写在调用者的 `if` 里。这样新加一个实现只改一处，选择循环不用动。做到这一条的几套机制，差别在**不随调用变化的检查**和**随层或调用变化的检查**分不分开：

| 机制 | 进程内不变的检查 | 随层或调用变化的检查 | 分开的效果 |
|---|---|---|---|
| all-reduce | 构造候选时探测硬件和拓扑，结果存进 `disabled` | `should_*(input_)`，每次调用求值，只读元信息 | 每次调用只剩几次比较 |
| vLLM IR | `supported` | `supports_args(...)` | 装表时就能过滤，热路径上只剩参数检查 |
| attention 后端 | `supports_compute_capability` 等 | `supports_head_size`、`supports_dtype` 等，每项一条理由文本 | 报错时能逐项说明 |
| 低比特线性层 | `is_supported(compute_capability)` | `can_implement(config)` | mixed precision 的 `is_supported` 只由 `get_min_capability` 推出下限，「只在 Hopper 上」这个上限仍写在 Machete 的 `can_implement` 里 |
| MoE 专家实现 | `is_supported_config` 一个方法里依次检查平台、激活、量化格式、并行配置、激活格式 | 同左 | 不分开；构造时只调一次，不在热路径上 |
| MoE 的分块参数 | 没有声明：调优文件不回答「能不能做」 | 按本步的 token 数取最近的键 | 每个 token 数都有结果 |
| 融合 pass | pass 的 `is_applicable_for_range`，每个编译范围求值一次 | 模式能否在图上匹配 | 不生效的范围整个跳过这个 pass |
| 优化器实现（PyTorch） | 没有 | `_default_to_fused_or_foreach` 按参数的类型与设备判断，写在调用方 | 不分开；判断结果每次 `step` 都相同 |
| 优化器实现（Megatron-LM） | 导入是否成功 | 没有：不看参数 | 只回答「装没装」 |

Table: 各套机制里能力声明的分法（vLLM v0.35.0；训练侧两行对着 PyTorch v2.14.0、Megatron-LM core_v0.18.0）

`CustomOp` 的「能力声明」只有一条：类里有没有覆盖这个平台的方法。采样的判断写在调用方（`fused_sampler_eligible`），候选没有自己的声明。

### 3. 表尾有一个必定成功的实现

表跑完还没选到，就只剩报错。要让选择不会落空，表尾要放一个什么参数都接的实现，通常就是参考实现。

| 机制 | 表尾的兜底 | 选不到时 |
|---|---|---|
| vLLM IR | 有：装表时遇到第一个什么参数都接的实现就截断，一直没遇到就补上 `native` | 不会选不到 |
| 融合 pass | 有：原图 | 图保持原样 |
| all-reduce | 有：pynccl，再到 `torch.distributed.all_reduce` | 落到兜底 |
| 采样 | 有：分步采样 | 走分步采样；`VLLM_USE_FLASHINFER_SAMPLER` 显式设为 1 而融合采样不可用时抛 `RuntimeError` |
| MoE 的分块参数 | 有：`get_default_config` 的默认值 | 用默认值，打一条 warning |
| 优化器实现（PyTorch） | 有：单张量循环 | 落到单张量循环；显式 `fused=True` 而参数不满足时抛 `RuntimeError` |
| 优化器实现（Megatron-LM） | 有：`torch.optim.AdamW` | 退到 `torch.optim.AdamW`，一条 `warnings.warn` |
| `CustomOp` | 有：停用时走 `forward_native`。它按整类开关，不按参数回退 | 启用而平台方法没写时按基类的默认转发：`forward_hip` 转给 `forward_cuda`，其余转给 `forward_native`；基类的 `forward_cuda` 抛 `NotImplementedError` |
| 低比特线性层 | mixed precision、int8、FP8 的表没有；四种新格式的表里有模拟实现 | 抛 `ValueError`，附每个候选的理由 |
| attention 后端 | 没有 | 抛 `ValueError`，附每个后端的理由 |
| MoE 专家实现 | 没有：表尾的模拟实现也要自己通过 `is_supported_config` | 多数 oracle 抛 `NotImplementedError` |

Table: 各套机制的表尾有没有必定成功的实现、选不到时怎样（vLLM v0.35.0；训练侧两行对着 PyTorch v2.14.0、Megatron-LM core_v0.18.0）

有兜底的那几行，要么什么都不绑，要么绑的是本步属性：它们的参考实现和首选实现读写同样的数据，换过去不用动任何别的东西。没有兜底的三行都绑互不兼容的持久布局，一个「什么都能做」的实现意味着一种通用但慢的布局，第五章第 4 节算这笔账。

兜底必须在表尾。NVFP4 的 CUDA 表里，`HummingNvFp4LinearKernel` 排在必定成功的 `EmulationNvFp4LinearKernel` 后面，自动选择走到模拟实现就一定返回，它后面的候选轮不到（[《低比特线性层》的「顺序的依据」](/low-bit-linear-layer-operators.html#2-顺序的依据)）。**排在兜底之后的候选，要靠别的入口才能被选中。**

### 4. 选择结果可解释、可观测

部署者至少要能回答三个问题：每一层选了谁，没选更靠前的那个是因为什么，选择失败时每个候选差在哪。

| 机制 | 选了谁 | 为什么没选更靠前的 | 失败时 |
|---|---|---|---|
| `CustomOp` | debug 日志列出启用、停用的类 | 不适用 | 不失败 |
| vLLM IR | info 日志打最终的优先级表 | debug 日志：每次跳过一个实现记一条 | 不失败 |
| 低比特线性层 | debug 日志，每种 kernel 一条，不带层名；层上的 `quant_method.kernel` | 成功时理由被丢弃 | 全部理由拼在 `ValueError` 里 |
| attention 后端 | debug 日志列出合格的后端与选中的；打印模型看 `backend=` | debug 日志列出每个被拒后端的理由 | 每个后端的理由都在 `ValueError` 里 |
| MoE 专家实现 | debug 日志；info 级只有通信段的类名；层上的 `quant_method.moe_kernel` | debug 日志：每拒绝一个专家类记一条 | 多数 oracle 的错误消息不带理由 |
| all-reduce | info 日志列出这个组可用的候选 | 不记录 | 不失败 |
| 采样 | 启动时一条 info 或 warning | warning 里带探测失败的原因 | 显式要求而不可用时 `RuntimeError` 带原因 |
| 融合 pass | debug 日志 `fusion pass matches`：每个 pass 匹配了多少处 | 不记录：模式没匹配上不留痕迹 | 不失败 |
| MoE 的分块参数 | info 日志写用了哪个调优文件 | 不适用 | 不失败：用默认值时打一条 warning |
| 优化器实现（PyTorch） | profiler 里 `Optimizer.step#…` 区间内的算子 | 不记录 | 显式 `fused=True` 而不满足时 `RuntimeError` |
| 优化器实现（Megatron-LM） | 模块变量 `USING_PYTORCH_OPTIMIZER` | 不记录：TE 导入失败换成 Apex 时没有任何输出 | 不失败：两个库都没装时一条 `warnings.warn` |

Table: 各套机制的可观测性（vLLM v0.35.0；训练侧两行对着 PyTorch v2.14.0、Megatron-LM core_v0.18.0）

**说明**：

- 默认的 INFO 级别下，线性层、attention、MoE 专家实现这三项只做一次、影响最大的选择，选了谁都看不到，要设 `VLLM_LOGGING_LEVEL=DEBUG` 重启，或者读层对象；INFO 级别下能看到的是 IR 最终的优先级表、all-reduce 的候选列表、采样的启动探测和 MoE 用了哪个调优文件；
- 每步的选择（all-reduce 某一次走了谁、采样某一步走了哪条路）没有任何记录，只能拿判断条件和当时的输入去对。每步打日志不现实，缺的是计数；
- IR 的 lowering pass 在 `selected_impls` 里记下了每个图节点选中的实现，旁边一行 `TODO write self.selected_impls to depyf/tlparse dir`：把这份记录写进编译调试目录的事没有做。

### 5. 各套机制对照四个条件

| 机制 | 有序候选，部署者可覆盖 | 实现自声明能力 | 必定成功的兜底 | 可解释、可观测 |
|---|---|---|---|---|
| `CustomOp` | 没有候选表 | 只有「有没有这个方法」 | 有：`forward_native` | debug 级 |
| vLLM IR（已弃用） | 满足 | 满足，两类检查分开 | 满足 | info 级的表，debug 级的跳过记录 |
| 低比特线性层 | 有表；只能删或过滤 | 满足 | mixed precision 等没有；新格式有 | debug 级；成功时不留理由 |
| attention 后端 | 有表；只能指定一个 | 满足，每项检查一条理由 | 没有 | debug 级，但最完整 |
| MoE 专家实现 | 有表；只能指定一个 | 满足 | 没有 | debug 级 |
| all-reduce | 顺序写在代码里；只能开关 | 满足，启动与每次调用分开 | 满足 | 只有候选列表 |
| 采样 | 没有表 | 调用方判断 | 满足 | 只有启动探测 |
| 融合 pass | 顺序写在代码里；只能开关 | 模式匹配 | 满足：原图 | debug 级的匹配数 |

Table: 各套选择机制对照四个条件（vLLM v0.35.0）

**说明**：

- 四个条件没有一套机制全部满足。满足得最多的是 IR 优先级表，它是专门为「同一算子多个实现」设计的；
- 低比特线性层缺的是兜底和成功时的可解释性。前者是有意的（第五章讲为什么这里报错比静默回退好），后者成本很低就能补上：把 `failure_reasons` 在 debug 级别打出来即可；
- 每步才定的两项在第四个条件上最弱，原因是结构性的：决定每步都在变，不能靠日志。

### 6. vLLM IR 满足三条，仍被弃用

IR 优先级表满足前三条，第四条也不差，上游却在 v0.35.0 之前就把它标为弃用。能核实的原话有三处：

1. `docs/design/vllm_ir.md` 顶部的警告：「vLLM IR is deprecated and is being removed. … Do not port new ops to vLLM IR.」文档写的移除版本是 v0.34.0；v0.35.0 里 `vllm/ir/` 和 `--ir-op-priority` 都还在；
2. [PR #63371](https://github.com/vllm-project/vllm/pull/63371)（2026-10-23 合并）的描述：弃用 `--ir-op-priority` 是「the first step toward removing vLLM IR」，后续步骤是「move the IR ops back to `CustomOp` dispatch, retarget the fusion-pass patterns, then delete `vllm/ir` and the option」。这个 PR 没有写弃用的理由；
3. 理由在更早的 [RFC #42770](https://github.com/vllm-project/vllm/issues/42770)（2026-05-15 提出）里。动机一节写：「We were overly reluctant to modify model code directly for op fusion and kernel dispatching. Instead, we accumulated abstractions and compiler passes that ultimately made the code opaque and hard to optimize.」讲 `CustomOp` 与 vLLM IR 的一小节写：有了写在模型代码里的手工融合和按硬件分开的模型代码之后，「there is little reason to further develop the `CustomOp` and vLLM IR abstractions」，这两层留给已有的模型，更新、更复杂的模型改用「fused ops with a custom dispatching logic」。

可以这么理解：四个条件评的是一个选择层**做得好不好**，不评**这里该不该有一个选择层**。IR 要解决的是「一份模型代码、一个算子，在各家硬件上有多个实现」；上游改成每家硬件一份模型代码、融合直接写在模型里之后，同一份代码里要选的东西少了，这一层连同它带来的间接就成了成本。做得好的选择层也可能因为上一级的结构变了而不再需要。

## 五、回退设计：静默回退还是报错

> **首选的实现用不了时，应该静默回退还是报错？用参考实现兜底要付出什么？[^q4]**

### 1. 三个时间点的失败

「用不了」发生在不同的时间点，合适的处理方式也不同：

| 时间点 | 例子 | 现有的处理 |
|---|---|---|
| 导入与登记时 | 两个类登记了同一个名字（`CustomOp.register`、`register_oot`）<br/>Megatron-LM 导入 TE 的 `FusedAdam` 失败 | 前者 `assert` 失败，进程起不来<br/>后者换导入 Apex，再失败就退到 PyTorch 的 `AdamW`，打一条 `warnings.warn` |
| 启动时（构造模型、加载权重） | `choose_mp_linear_kernel` 全部候选被拒<br/>CUDA 上 attention 后端全部不合格<br/>NVFP4 选到模拟实现<br/>FlashInfer 的融合采样探测失败 | 前两者抛 `ValueError`<br/>第三个告警并列出理由<br/>第四个告警并改用分步采样；部署者显式要求时抛 `RuntimeError` |
| 每次调用 | all-reduce 的某个候选这次不接<br/>采样这一批不满足融合条件<br/>MoE 的 `TritonOrDeepGemmExperts` 遇到不对齐的形状 | 静默换下一个实现，最多一条 debug 日志 |

Table: 选择失败的三个时间点

登记时的失败是写代码的人的错，越早暴露越好，没有回退的余地。下面两节讲后两个时间点。

### 2. 静默回退的例子

**1、每次调用按形状回退。**

all-reduce 的判断链里，一个候选这一次不接（消息太大、不是 16 字节的倍数），调用就落到下一个，不留任何痕迹。MoE 层里有一个同样思路、在两个专家实现之间回退的例子：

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

`_valid_deep_gemm` 检查 [DeepGEMM](# "tip: DeepSeek 开源的 FP8 GEMM 库，针对 Hopper 写成，接口是标准的矩阵乘加 scale。") 有没有装、M 是否不小于对齐要求、N 和 K 是否对齐、N 是否大于 512、权重类型和连续性，任何一项不满足就退回 Triton 实现。M 是这一步进入 MoE 层的 token 数，随 batch 变化，小 batch 的 decode 步可能达不到对齐要求。这种回退随形状发生，是正常工况。

对齐值 `align` 由 DeepGEMM 库自己的 `get_mk_alignment_for_contiguous_layout` 给出。回退时留下的痕迹只有 debug 级别的日志，而且每种消息每个进程只打一次（`debug_once`）：

| 被拒的条件 | DEBUG 日志里的那一句 |
|---|---|
| 没装 DeepGEMM | `DeepGemm disabled: deep_gemm not available.` |
| M 小于 `align`，或 N、K 不是 `align` 的倍数 | `DeepGemm disabled due to unaligned problem size. M: …, N: …, K: …. M should >= … and N and K must be multiples of …. This is not an error and we will fall back to triton.` |
| N 不大于 512 | `DeepGemm disabled for N <= 512. … This means we will fallback to triton for this specific shape for further speed up.` |
| 权重不是 `float8_e4m3fn` | `DeepGemm disabled: invalid weight dtype(s). …` |
| 权重或激活不连续 | `DeepGemm disabled: weights or activations not contiguous. …` |

Table: TritonOrDeepGemmExperts 退回 Triton 时的日志（vLLM v0.35.0，deep_gemm_moe.py）

**说明**：

- 默认的 INFO 级别下这五句都看不到。怀疑 MoE 层没用上 DeepGEMM，要设 `VLLM_LOGGING_LEVEL=DEBUG` 重启，再在日志里搜 `DeepGemm disabled`；
- 因为是 `debug_once`，看到一次「unaligned」只说明**至少有一步**回退了，不说明每一步都回退。要知道比例，得用 profiler 数两种 kernel 各出现多少次。

**2、启动时按环境降级。**

Megatron-LM 的优化器在导入时按 TE、Apex、PyTorch 的顺序回退，没装 TE 时静默换成 Apex 的实现，两个都没装才告警（[《训练特有的算子——融合优化器与有状态的 FP8》的「Megatron-LM：按导入是否成功在三个库之间回退」](/training-only-operators-fused-optimizers-and-stateful-fp8.html#2-megatron-lm按导入是否成功在三个库之间回退)）。三个实现数学上等价，差在速度和能不能用低精度的状态。

vLLM 的融合采样是同一类：启动时探测 FlashInfer 的采样 kernel 能不能用，不能用就打一条 warning、之后一律分步采样。两条路抽出的分布相同。

**3、违背部署者意图的回退。**

- `--linear-backend deep_gemm` 用在一个 W4A16 模型上：部署者明确要了一个后端，mixed precision 的表里却没有它的 kernel，vLLM 告警一次，退回不过滤的表。源码给了理由（一个模型里常有几种量化格式的层，指定的后端通常只覆盖其中一种），但效果是部署者以为在用 DeepGEMM，其实这些层没有；
- CPU 平台上写 `--attention-backend FLASH_ATTN`：`CpuPlatform.get_attn_backend_cls` 打一条 info 日志 `Cannot use … backend on CPU.`，然后照样返回 CPU 的后端。同样的写法在 CUDA 上是报错。

### 3. 报错的例子

- 低比特线性层的 mixed precision、int8、FP8 表全部被拒时抛 `ValueError`；
- CUDA 和 ROCm 上，部署者用 `--attention-backend` 指定的后端不合格时直接抛错，不退回自动选择；
- `--moe-backend` 指定的后端不支持当前部署时报错，不退回自动选择；
- NVFP4 在批不变模式或只量化权重的情形下会强制使用某一个 kernel，被强制的 kernel 做不了这一层时抛 `Forced NVFP4 kernel … is not supported`；
- 部署者显式设了 `VLLM_USE_FLASHINFER_SAMPLER=1` 而融合采样不可用时抛 `RuntimeError`；没设时同样的情况只是告警；
- PyTorch 的优化器显式传了 `fused=True` 而参数不满足要求时抛 `RuntimeError`；没传时默认落到 foreach 或单张量循环，不报错。

这几处的共同点：**失败发生在启动时，涉及的是整层、整个进程的配置，回退的代价大或者违背了部署者的明确要求。**最后两条把同一个失败按「是不是部署者点名要的」分成了两种处理，是这条规则最干净的写法。

### 4. 参考实现兜底的代价

参考实现能做任何参数组合，代价落在三处：

**1、性能。**

NVFP4 的模拟实现每次调用都把整个权重解量化成 bf16，再做一次普通的 bf16 矩阵乘。假设给 W4A16 也加一个同样写法的兜底，用 H100 的 3.35 TB/s 估算 `qkv_proj` 在 decode 时（M 很小，带宽受限）的访存下限：

| 做法 | 读写的字节 | 字节数 | 带宽下限 |
|---|---|---:|---:|
| 原生 W4A16 kernel | 读 4 bit 权重 + 每 128 个输入通道一组 bf16 scale | 12.58 MB + 0.39 MB = 12.98 MB | 3.9 µs |
| 解量化再乘 | 上一行 + 写 bf16 权重 50.33 MB + 矩阵乘再读 50.33 MB | 113.64 MB | 33.9 µs |

Table: qkv_proj（4096 × 6144）一次 decode 调用的访存估算（H100，3.35 TB/s，只算权重）

![qkv_proj 一次 decode 调用的权重访存：原生 W4A16 kernel 与解量化再乘（H100，3.35 TB/s，条长按字节数成比例）](/img/in-post/multiple-implementations-selection-and-fallback-dequant-bytes.svg)

**说明**：

- 4 bit 权重是 $$4096 \times 6144 \times 0.5 = 12{,}582{,}912$$ 字节；`group_size` 128 时每个输出列有 $$4096 \div 128 = 32$$ 组，整层 $$32 \times 6144 = 196{,}608$$ 个 bf16 scale，约 0.39 MB；
- 多出来的字节全在中间那份 bf16 权重上：解量化 kernel 把它**写回显存**，GEMM kernel 再**读一遍**。两个 kernel 之间只能经显存传数据，这一来一回各是 $$4096 \times 6144 \times 2 = 50{,}331{,}648$$ 字节，是 4 bit 权重的 4 倍；
- 原生 kernel 在寄存器里边读边解量化，bf16 权重从不落到显存，所以只有第一段。合计 $$113.64 \div 12.98 \approx 8.8$$ 倍；
- 中间那份 bf16 权重每次调用都要一块 50.33 MB 的临时显存。把它缓存下来可以省掉前两段，但那就是第 2 点里加载时解量化的做法，权重显存变成 4 倍。

整个 Llama 3 8B 的线性层约 69.8 亿个参数，每个 decode 步的权重访存下限从约 1.07 ms 变成约 9.4 ms。这是只按字节算的下限，没算解量化本身多出来的几次 kernel 启动。

**2、显存，或者速度，二选一。**

MXFP8 的模拟实现把这个取舍做成了一个环境变量 `VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD`，默认打开：加载时一次性解量化成 bf16，之后按 bf16 checkpoint 跑，权重显存翻倍；关掉则保留 1 字节的 MXFP8 权重，每一步都解量化，源码注释说「much slower」。

**3、掩盖问题。**

兜底越可靠，首选实现失效就越不容易被发现。DeepGEMM 没装时，`TritonOrDeepGemmExperts` 只记一条 debug 日志就永远走 Triton；部署者看到的只是吞吐比预期低。**兜底要配一条足够响的信号**：NVFP4 选到模拟实现时打 warning 并列出前面每个候选的拒绝理由（`NVFP4 linear falling back to the slow and unoptimized emulation backend …`），是一个好的写法。

### 5. 什么时候该静默、什么时候该报错

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：选择失败时该静默回退、告警回退还是报错
flowchart TB
    Q1{"部署者显式指定了这个实现吗"}
    Q2{"失败发生在每次调用，随形状或参数变化吗"}
    Q3{"表尾有一个必定成功的兜底吗"}
    R1["<b>报错</b><br/>• CUDA 上指定的 attention 后端不合格：ValueError<br/>• 显式要求的融合采样不可用：RuntimeError"]
    R2["<b>静默回退，但留下计数或 debug 日志</b><br/>• all-reduce 的判断链<br/>• TritonOrDeepGemmExperts"]
    R3["<b>回退到兜底，打 warning 并列出理由</b><br/>• NVFP4 选到模拟实现"]
    R4["<b>报错，附全部候选的理由</b><br/>• choose_mp_linear_kernel 抛 ValueError"]
    Q1 -- "是" --> R1
    Q1 -- "否" --> Q2
    Q2 -- "是：属于正常工况" --> R2
    Q2 -- "否：启动时一次性决定" --> Q3
    Q3 -- "有" --> R3
    Q3 -- "没有" --> R4
```

**说明**：

- **回退越细、越频繁、越属于正常工况，越应该静默；越粗、越是一次性决定、越违背部署者的意图，越应该报错或大声告警**；
- 每次调用的回退不能告警：decode 每一步都在发生，告警会淹没日志。它需要的是能事后统计（计数器、debug 日志），而不是打断；
- 启动时没有兜底就报错，这对低比特线性层是对的：按上一节的估算，一个解量化兜底会让 decode 的权重访存变成近九倍，在启动时失败、告诉部署者换格式或换硬件，比带着这个延迟上线好；
- 「部署者显式指定」这一格，`--linear-backend` 只做到一半：后端有 kernel 但做不了时报错，后端在这种格式里没有 kernel 时回退。

拿两个要自己做决定的情形套一遍这棵树。

**例一：给 W4A16 的候选表加一个解量化兜底，要不要静默？**

假设你写了一个插件，用 `register_linear_kernel` 往 CUDA 的 mixed precision 表尾追加一个「解量化成 bf16 再矩阵乘」的 kernel，`can_implement` 恒为真，好让前面候选都做不了的层也能起来。

1. 部署者显式指定了它吗？没有，它是追加到表尾、自动选中的 → 往下；
2. 失败随每次调用的形状变化吗？不，选择在构造层时一次性决定 → 往下；
3. 表尾有必定成功的兜底吗？加了它就有 → 回退到兜底，并且**必须打 warning、列出前面每个候选的理由**。

再按第 4 节的代价核对：落到兜底的每一层，访存下限约为原生 kernel 的 8.8 倍。只有一种层走兜底时，影响限于这一种层；某个配置让所有线性层都落到兜底时，整个 decode 的权重访存从约 1.07 ms 变成约 9.4 ms。所以 warning 要写清是哪一层、为什么，部署者看到后自己决定是接受，还是换格式、换硬件。

**例二：MoE 层在 decode 时退回 Triton，要不要告警？**

按块量化的 FP8 MoE 模型，batch 小时 M 达不到 DeepGEMM 的对齐要求。

1. 部署者显式指定了 DeepGEMM 吗？没有，`TritonOrDeepGemmExperts` 自己按形状选 → 往下；
2. 失败随每次调用的形状变化吗？是，M 是这一步的 token 数 → 静默回退，留 debug 日志或计数。

如果在这里打 warning，decode 每一步都可能打一次，日志就被淹了。v0.35.0 的做法是 `debug_once`：不打断、能查到，但查不到比例。

**说明**：

- 例一和例二都是「回退」，处理方式相反，差别在第二个问题：**选择是一次性的还是随形状变化的**；
- 例一的 warning 也可以换成报错：v0.35.0 的 mixed precision 表选择了报错，理由就是这里算出的倍数。

## 六、算子粒度的折中

选择层管的是同一粒度上的几个候选。粒度本身在选择之前就定了：一个计算是写成几个小算子，还是一个大算子，决定了有多少张候选表、每张表里要放什么。

### 1. 三种粒度

| 粒度 | vLLM v0.35.0 的例子 | 一个新实现要做什么 | 编译器看得见里面吗 |
|---|---|---|---|
| 原语 | RMSNorm、RoPE、一次 GEMM | 实现一个数学定义清楚的小函数 | 参考实现是原语时看得见，可以跨算子融合 |
| 复合算子 | `fused_add_rms_norm`、`fused_qk_norm_rope` | 实现几个原语的固定组合 | 看不见；由编译 pass 在图上匹配后替换进去，或由模型代码直接调用 |
| 整层算子 | MoE 层：经 `torch.ops.vllm.moe_forward` 调用，内部做路由、按专家重排、分组矩阵乘、激活、合并 | 实现一整层的语义，包括它的所有变体参数 | 看不见：`moe_forward` 是一个不透明的自定义算子 |

Table: vLLM 里算子的三种粒度

### 2. QK-Norm：模型写原语，融合交给 pass

Qwen3 一类的模型在 QKV 投影和 RoPE 之间对 Q、K 逐头做一次 RMSNorm（QK-Norm）。vLLM 的 `Qwen3Attention.forward` 是这样写的：

```python title="vllm/model_executor/models/qwen3.py：Qwen3Attention.forward（v0.35.0，节选）"
qkv, _ = self.qkv_proj(hidden_states)
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
if self.qk_norm:
    q_by_head = self.q_norm(q.view(*q.shape[:-1], -1, self.head_dim))
    q = q_by_head.view(q.shape)
    k_by_head = self.k_norm(k.view(*k.shape[:-1], -1, self.head_dim))
    k = k_by_head.view(k.shape)
q, k = self.rotary_emb(positions, q, k)
attn_output = self.attn(q, k, v)
```

`q_norm`、`k_norm` 就是 Llama 用的那个 `RMSNorm`，`self.attn` 就是同一个 `Attention`。**模型多了一步归一化，没有任何算子要为它重写**：RMSNorm 的各平台方法、attention 后端的候选表都原样复用。

想要融合的性能，交给编译 pass。`QKNormRoPEFusionPass` 在图上匹配「split → 逐头 rms_norm → rotary_embedding」这一串，换成一个复合算子 `_C.fused_qk_norm_rope`：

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

**说明**：

- 这个 pass 默认关闭（`enable_qk_norm_rope_fusion`，各优化级别的默认值都是 `False`），要部署者打开；
- 复合算子只支持 head dim 64、128、256，模型的数据类型要是 bf16 或 fp16，pass 只为 epsilon 1e-5 和 1e-6 登记了匹配模式。head dim 不支持时 pass 告警「Falling back to unfused QK norm + RoPE path」后不做替换；epsilon 不在这两个值里时，模式匹配不上，**静默地**保持原样；
- 无论哪种情况，回退的目标都是原语组成的原图，结果正确，只是没有融合。**粒度细的写法让回退变得免费**：复合算子做不了，图里本来就是能跑的原语。

这是一种做法。v0.35.0 里并存着另一种：在模型代码里直接调融合 kernel，不经过 pass。上游在 RFC #42770 里把它定为新模型的方向，「融合是否发生」从「模式能否匹配」变成「调用点自己保证」，代价是每个模型、每种硬件各写一份。两种做法的对比见[《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html#4-融合交给编译器还是写进模型代码)讲「融合交给编译器，还是写进模型代码」的一节。

### 3. 整层算子：MoE 层

MoE 层走的是另一条路。模型代码调用 `FusedMoEFactory(...)` 构造一个 runner，它的前向经过 `torch.ops.vllm.moe_forward` 这个不透明的自定义算子，里面由路由、通信、专家计算几段共同完成一整层的计算（分段结构见[《MoE 层》的「四段与两种接口」](/moe-layer-operators.html#1-四段与两种接口)）。整层算子的四个后果：

- **接口随模型变体膨胀**：`FusedMoEFactory` 有 56 个参数，`swiglu_limit`、`swiglu_alpha`、`swiglu_beta`、`activation_situ_beta`、`zero_expert_type`、`routed_input_transform` 这些都是为某一类模型加进来的。每个后端要么支持它们，要么在 `is_supported_config` 里拒绝；
- **编译器看不见里面**：`moe_forward` 前后的逐元素操作不能和里面的激活融合；`CustomOp.maybe_compile` 的注释专门提醒，不透明算子内部即使编译了 `forward_native`，也得不到跨算子融合；
- **组合爆炸靠模块化缓解**：`modular_kernel.py` 开头的注释说，把 MoE kernel 拆成几段，是为了让各种通信方式能和任何一个专家 kernel 组合，「without needing to have combinatoric implementations」。整层算子对外是一个，对内又拆回了几个可替换的段，各段各有自己的候选；
- **整层算子会牵动模型代码**：ROCm 上 AITER 的共享专家融合要求把共享专家的权重并进路由专家的张量里，于是 `vllm/model_executor/models/` 下的 `deepseek_v2.py`、`glm4_moe_lite.py` 等 6 个文件，和 `vllm/models/` 下 `deepseek_v4/amd/model.py` 等 6 个文件，在构造层或加载权重时都要问一句 `rocm_aiter_ops.is_fusion_moe_shared_experts_enabled()`（第七章第 1 节）。

### 4. 拆多细

| 影响 | 原语 | 复合算子 | 整层算子 |
|---|---|---|---|
| 融合 | 交给编译器，可以跨算子 | 手写好的固定组合 | 内部手写融合最彻底；和外部的操作融合不了 |
| 复用 | 模型改结构时原样复用 | 只在组合完全相同时复用 | 模型稍改就要加参数或新写一个变体 |
| 多后端 | 每个后端实现一组小函数 | 可选：没有就回退到原语 | 每个后端要实现整层，或者拆成可组合的段 |
| 测试 | 每个原语和参考实现比 | 和原语组成的子图比 | 要覆盖参数组合；参考路径本身就是一串原语 |
| 回退 | 表尾的参考实现 | 原图就是回退 | 要专门写一条原语组成的路径 |
| 要选的东西 | 每个原语一处，候选少 | 多一层：用不用这个组合 | 一处，候选多，能力声明长 |

Table: 算子粒度对融合、复用、多后端、测试、回退与选择的影响

**说明**：

- **原语和复合算子的回退最便宜**：复合算子做不了时退到原语，原语做不了时退到参考实现，都不用专门写；
- **整层算子只在结构稳定且收益显著的地方做**：MoE 层的路由、按专家重排、两次分组矩阵乘、加权合并在多个模型间结构一致，把它们放进一个算子可以省掉大量中间张量的读写和 kernel 启动，值得做。做了也要给它留一条原语组成的参考路径，内部按段拆开，让通信和计算能各自替换；
- **粒度越粗，选择越集中，能力声明越长**：RMSNorm 的能力声明是一两个条件，MoE 专家类的 `is_supported_config` 要依次检查十几项。把融合写进模型代码的做法，是把粒度的决定从编译器手里拿回到模型作者手里，每家硬件各定各的。

## 七、越层写法

> **选择没有写进选择层时，会写到哪里去？各有什么代价？[^q5]**

### 1. 写进模型代码

```python title="vllm/model_executor/models/gpt_oss.py：MLPBlock.forward（v0.35.0，节选）"
if current_platform.is_rocm():
    g = rocm_unquantized_gemm(
        self, x[:, : self.hidden_size], self.router.weight, self.router.bias
    )
else:
    g = self.router(x)
x = self.experts(hidden_states=x, router_logits=g)[:, : self.hidden_size]
```

路由的那次 GEMM 在 ROCm 上换了一个实现，选择写在了模型文件里。`deepseek_v2.py` 里也有一处 `if current_platform.is_rocm() and self.is_inplace_rope:`，旁边的注释写着「This path should works on all platform, will remove extra branches in the future」。v0.35.0 的 `vllm/model_executor/models/` 下，有 7 个文件、11 处这样的 `current_platform.is_rocm()`。

在一份各平台共用的模型文件里这样写，代价是：

1. **每加一个平台要改所有模型文件**，而模型文件的作者通常不了解每个平台；
2. **其他平台测不到这条分支**：CUDA 上的 CI 永远走 `else`；
3. **选择牵动加载逻辑时，模型和 kernel 绑死**：第六章第 3 节的 AITER 共享专家融合，要求模型文件在构造层时决定要不要单独建共享专家、在加载权重时按同一个开关改写权重名，模型和这个 kernel 选项从此必须一起改。

上游对新模型的回答是把模型文件本身按硬件分开（第三章第 13 节）：`vllm/models/` 下 20 个模型目录里，19 个有 `nvidia/` 子目录，15 个有 `amd/`。分开之后再对照这三条：

| 共用模型文件里写分支的代价 | 按硬件分开模型目录之后 |
|---|---|
| 每加一个平台要改所有模型文件 | 加一个平台是加一个子目录，不碰别家的文件；同一个模型的修复要在几份代码里各改一次 |
| 其他平台测不到这条分支 | 各家的实现放在各自的子目录里，由那一家在自己的硬件上测；`common/` 下共用的代码里仍有按平台的分支 |
| 模型和 kernel 绑死 | 这一条被有意接受：RFC 的说法是每家按自己手里的 kernel 设计融合，不再迁就一个谁都不完全合适的共同抽象 |

Table: 共用模型文件里按平台分支的三条代价，与按硬件分开之后的变化

分开之后，同一家硬件内部的代际选择也写在模型目录里，例如 `vllm/models/minimax_m3/nvidia/sparse_attention_flashinfer.py` 开头的 `_IS_SM90 = current_platform.is_device_capability(90)`。这些选择不经过任何候选表，部署者不改代码换不掉，日志里也看不到；它换来的是模型作者能直接读到「这一步在这块卡上调的是哪个 kernel」。

### 2. 写进 kernel 的 launch 函数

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

节选省略了 SM120 与 SM75 两个分支和函数末尾的报错。

Python 侧的选择层选的是 `CutlassFP8ScaledMMLinearKernel` 这样的类，它调用 `ops.cutlass_scaled_mm`，到了 C++ 里还有一层按 [SM](# "tip: Streaming Multiprocessor 的版本号，这里就是 compute capability：90 是 Hopper，100 是 Blackwell。") 版本和编译宏的二次选择。拿 H100 走一遍：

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

**说明**：

- `ENABLE_SCALED_MM_SM90` 由 `CMakeLists.txt` 决定：构建的目标架构（来自 `TORCH_CUDA_ARCH_LIST`）里有 9.0、并且 nvcc 不低于 12.0，才编译 SM90 的源文件并加上这个宏。`ENABLE_SCALED_MM_C2X` 对应的 c2x 源文件按 `7.5;8.0;8.7;8.9+PTX` 与目标架构取交集、再扣掉已经为 3.x kernel 构建的架构来构建，带着 8.9 的 [PTX](# "tip: NVIDIA 的虚拟指令集。驱动可以在加载时把它即时编译成更新一代 GPU 的机器码，所以只带 PTX 的 kernel 也能在没有为之编译过的新架构上运行。") 时，H100 落到 Ampere 分支仍能跑；
- 菱形里的判断发生在**编译期**（`#if`），运行时看到的只是「有这个分支」或「没有」。同一份 Python 代码、同一张候选表，装的 wheel 不同，H100 上跑的 kernel 就不同；
- 两层选择各管一段：Python 层管「用哪一族 kernel」，有候选表和日志；C++ 层管「这一族里用哪一代」，没有日志，Python 层也读不到它的结果。

代价：

1. **选择结果不可见**：日志里只有 Python 侧的类名，看不到 C++ 里走了哪个分支；
2. **选择依赖构建配置**：假设构建时没打开 `ENABLE_SCALED_MM_SM90`，H100 的 `version_num` 是 90，不进 Hopper 分支，往下落到 `version_num >= 80`，跑的是 Ampere 的 kernel。结果正确，性能差一截，Python 侧的选择层对此一无所知；
3. **CI 只覆盖测试机那一代硬件对应的分支**。

这一层二次选择不是错：一个 C++ 入口对应多代硬件的 kernel，按架构分派是必要的。问题在于它**不进选择层**，所以不可配置、不可观测。把每一代的 kernel 登记成独立的候选，就能让它们进同一张表、带同样的理由。

### 3. 写进环境变量

```python title="vllm/platforms/rocm.py：RocmPlatform.get_default_ir_op_priority（v0.35.0，节选）"
#  Aiter rms norm perform best when CUDA Graph capture is enabled.
# TODO(Rohan138/dllehr-amd/rasmith) Change this to be an inclusive
# check instead of exclusive check in the future.
if (
    cc.cudagraph_mode != CUDAGraphMode.NONE
    and envs.VLLM_ROCM_USE_AITER
    and envs.VLLM_ROCM_USE_AITER_RMSNORM
    and not on_gfx90a()  # AITER not built for gfx90a, rmsnorm -> SEGV.
):
    rms_norm = ["aiter"] + default
else:
    rms_norm = default
```

这里的优先级表本来就是可配置的，又用两个环境变量决定要不要把 `aiter` 排到前面。CUDA 平台上的 `VLLM_USE_OINK_OPS` 是同一种写法，旁边的 TODO 写着「remove this env var, users can just use IR op priority directly」。v0.35.0 的 `envs.py` 里，以 `VLLM_ROCM_USE_AITER` 开头的环境变量有 18 个，各管 AITER 的一类算子。

代价：

1. **作用范围不清**：一个开关管哪些算子，要读代码才知道。`envs.py` 里 `VLLM_DISABLED_KERNELS` 的注释还写着「Currently only affects MPLinearKernel selection」，而九张候选表的选择函数都在读它；
2. **开关之间有隐含的依赖**：`VLLM_ROCM_USE_AITER_RMSNORM` 要和 `VLLM_ROCM_USE_AITER` 同时打开才生效，还要求开了 CUDA Graph；
3. **不经过校验**：拼错的类名放进 `VLLM_DISABLED_KERNELS` 不会报错，只是什么都没禁掉；这个变量只按逗号切分、不去空格，`"MacheteLinearKernel, MarlinLinearKernel"` 的第二项带着前导空格，同样禁不掉。

编译缓存倒不是问题：`envs.compile_factors()` 把 `envs.py` 里登记过的环境变量（除一张忽略名单外）全部算进了编译缓存键，换了开关，缓存会失效。问题是这些开关绕开了选择层的另外三个条件：没有顺序、不说明理由、不检查组合。

### 4. 判断一处选择是否越层

| 越层写法 | 写进选择层是什么样 | vLLM v0.35.0 里已有的做法 |
|---|---|---|
| 共用的模型文件里 `if current_platform.is_rocm()` | 平台各写各的方法或候选，由选择层按平台挑 | `CustomOp` 的 `forward_hip` 等平台方法；树外用 `register_oot` |
| kernel launch 里按 SM 版本分支 | 每一代 kernel 登记为独立候选，算力上下限写在能力声明里 | 低比特线性层的 `is_supported`；attention 后端的 `supports_compute_capability` |
| 环境变量决定排序或开关 | 统一的后端参数，平台给默认值 | `--linear-backend`、`--moe-backend`、`--attention-backend` |
| 选择牵动权重加载 | 由 kernel 的 `process_weights_after_loading` 改写权重，模型只按 checkpoint 的原样加载 | 低比特线性层的权重重排；MoE 专家类上的 `prepare_fp8_weights` |

Table: 越层写法与对应的选择层写法

**判断一处选择是否越层，看它能不能回答三个问题：部署者能不能不改代码就换掉它，选择结果能不能在日志里看到，加一个新实现要不要改调用方。**三个都能，选择就在选择层里。

**说明**：

- 三个问题衡量的是一处选择**放弃了什么**，不直接等于好坏。上游给新模型选的方向（按硬件分开的模型目录、模型代码里直接分派）在这三个问题上答的都是「不能」，换来的是每家硬件的模型代码不经过任何间接层、可以单独优化；
- 对一个要长期服务多种模型、多种硬件的公共层（线性层 kernel、attention 后端、all-reduce），三个问题仍然是该问的：这些地方的候选多、部署组合多，选择散在调用方的代价最大；
- 第 3 节那条 TODO 指向的 IR 优先级表已经弃用，这些环境变量收回到哪里，v0.35.0 里还没有定论。

## 八、本文小结

1. **一次选择里有五个问题**：候选在哪登记、谁判断能不能做、几个都能做时取谁、全都不能做怎么办、怎么知道选了谁。Llama 3 8B GPTQ 4 bit、group size 128 的 `qkv_proj` 在 H100 上，`CutlassW4A8LinearKernel` 因激活不是 FP8 被拒，选中 `MacheteLinearKernel`；全部被拒时抛 `ValueError`，附每个候选的理由。
2. **绑的东西决定什么时候能定**：候选实现各要一份互不兼容的持久布局的（线性层 kernel、attention 后端、MoE 专家实现）最晚在构造或加载时定，定了不能换；候选之间共用同一份布局的（`RDNAHybridW4A16LinearKernel` 内部的两个 kernel、`TritonOrDeepGemmExperts` 的两个专家实现）仍能在运行中切换；绑本步属性的（all-reduce、采样、MoE 的分块参数）最早到调用时才能定；什么都不绑的（`CustomOp`、vLLM IR）哪个时间点都行；融合 pass 绑图的形状，在编译时定。同时绑两样的 MoE 拆成两次定。
3. **主表有十一行，另有两套机制不选 kernel**：十一行每行回答绑什么、什么时候定、结果存在哪和改写了什么、能否在运行中换；`PluggableLayer` 和按硬件分开的模型目录换的是整个层的类和整个模型的实现，单列一张表。Megatron-LM 的优化器在导入时选定，原因是依赖探测，不是绑了什么。
4. **执行方式会改写「每步定」**：all-reduce 和 MoE 的查表在回放 CUDA Graph 时变成每个捕获尺寸定一次；token 数不超过 `max_token_num` 的编译范围里，all-reduce 与 RMSNorm 在编译时就换成了融合 kernel；采样在图外，每步都判断。时间点由「算子绑什么」和「执行图怎样捕获」共同决定。
5. **评判一个选择层的四个条件**：有序候选（平台给默认、部署者可覆盖）、实现自己声明能力、表尾有一个必定成功的实现、选择结果可解释可观测。没有一套机制四条全满足。部署者能写完整顺序的只有已弃用的 IR 优先级表；线性层、attention、MoE 专家实现选了谁，都要到 debug 日志或层对象上去看。有兜底的都是不绑布局的；绑互不兼容持久布局的三套都没有兜底。
6. **vLLM IR 满足前三条仍被弃用**：四个条件评的是选择层做得好不好，不评这里该不该有一层。上游改成每家硬件一份模型代码、融合写进模型之后，这一层要选的东西少了。
7. **回退的设计**：回退越细、越频繁、越属于正常工况，越应该静默并留下计数；越粗、越一次性、越违背部署者意图，越应该报错或大声告警。兜底的代价是性能（解量化兜底让 decode 的权重访存变成约 8.8 倍）、显存或速度的二选一，以及掩盖首选实现的失效。
8. **算子粒度**：原语和复合算子的回退最便宜（原图就是回退）；整层算子只在结构稳定且收益显著的地方做（MoE 层），代价是接口随模型变体膨胀（`FusedMoEFactory` 有 56 个参数）、编译器看不见内部、每个后端要实现整层。
9. **越层写法**：选择写进共用的模型代码、kernel 的 launch 函数或环境变量，部署者换不掉、日志里看不到、加实现要改调用方。上游对新模型有意接受了其中一部分，换取每家硬件的模型代码能单独优化；公共层里这三个问题仍然该问。

## 九、自测

1. Llama 3 8B 的 GPTQ 4 bit（`sym: true`、`group_size: 128`）在 H100、单卡上，`qkv_proj` 选到哪个 kernel？表里排在它前面的那个为什么被拒？

   <details markdown="1"><summary>答案</summary>
   `MacheteLinearKernel`。排在它前面的 `CutlassW4A8LinearKernel` 要求激活是 `float8_e4m3fn`，这一层的激活是 bf16，`can_implement` 返回假。Machete 要求算力正好是 90（H100 满足），权重 `uint4b8` 和 group size 128 都在它支持的范围里，输入维 4096 是 64 的倍数、输出维 6144 是 128 的倍数。
   </details>

2. 同一个 checkpoint 换到 compute capability 10.0 的 B200 上，选到哪个 kernel？

   <details markdown="1"><summary>答案</summary>
   `MarlinLinearKernel`。`CutlassW4A8LinearKernel` 和 `MacheteLinearKernel` 的 `can_implement` 都要求算力正好是 90，被拒；Humming 只在算力为 90 时才被挪到 Marlin 前面，这里仍在表尾；Marlin 的最低算力是 75，权重类型和 group size 都支持，通过。
   </details>

3. 把这六项按「最晚什么时候必须定下来」分成三类：RMSNorm 的 `forward_*` 方法、W4A16 线性层的 kernel、attention 后端、all-reduce 的实现、融合采样还是分步采样、MoE 的专家实现。

   <details markdown="1"><summary>答案</summary>
   构造或加载时必须定（候选实现各要一份互不兼容的持久布局）：W4A16 线性层的 kernel、attention 后端、MoE 的专家实现。调用时才能定（绑本步属性）：all-reduce 的实现、融合采样还是分步采样。哪个时间点都行（什么都不绑）：RMSNorm 的 `forward_*` 方法，vLLM 把它定在构造层时。
   </details>

4. 为什么 all-reduce 可以每次调用换一个实现，而 W4A16 线性层的 kernel 只能在加载时选一次？

   <details markdown="1"><summary>答案</summary>
   线性层 kernel 选中后，`process_weights_after_loading` 把权重重排成这个 kernel 的布局，显存里的权重从此只有它能读；换 kernel 要重新重排，或者存两份权重。all-reduce 的各个实现读写的都是同一个普通张量，没有私有的数据布局，换一个实现不需要改任何状态；它绑的是本步消息的大小，这个数调用之前不知道。
   </details>

5. NVFP4 的 CUDA 候选表里，`EmulationNvFp4LinearKernel` 排在 `HummingNvFp4LinearKernel` 前面。自动选择时 Humming 会被选中吗？要怎样才会用到它？

   <details markdown="1"><summary>答案</summary>
   权重和激活都量化的 NVFP4 层不会。模拟实现的 `is_supported` 与 `can_implement` 都恒为真，自动选择走到它就一定返回，排在它后面的候选轮不到。要用到 Humming，可以用 `--linear-backend humming` 把表过滤成只剩 Humming 的 kernel，或者用 `VLLM_DISABLED_KERNELS` 把模拟实现禁掉；另一种情况是这一层只量化权重，选择函数先把候选过滤成四个只量化权重的 kernel，模拟实现不在其中。
   </details>

6. 假设给 W4A16 加一个「解量化成 bf16 再做矩阵乘」的兜底。按 H100 的 3.35 TB/s 估算，Llama 3 8B 全部线性层在一个 decode 步里的权重访存下限从多少变成多少？

   <details markdown="1"><summary>答案</summary>
   线性层约 69.8 亿个参数。原生 W4A16 读 4 bit 权重约 3.49 GB，加上 group size 128 的 bf16 scale 约 0.11 GB，共约 3.60 GB，下限约 1.07 ms。兜底还要写一遍 bf16 权重约 13.96 GB、矩阵乘再读一遍约 13.96 GB，共约 31.5 GB，下限约 9.4 ms，约为原生 kernel 的 8.8 倍。
   </details>

7. 部署者在 H100 上用 `--attention-backend FLASHINFER` 指定了后端，而环境里没装 FlashInfer。vLLM 会退回自动选择吗？同样的写法放到 CPU 平台上呢？

   <details markdown="1"><summary>答案</summary>
   CUDA 上不会。指定了后端时，`get_attn_backend_cls` 只检查这一个，导入失败时抛 `ValueError`，消息里带 `ImportError` 的内容。部署者显式指定是一个明确的意图，静默换成别的后端会让他以为在用 FlashInfer，而性能、数值和 KV 布局其实都来自另一个后端。CPU 平台的写法不同：它打一条 info 日志 `Cannot use … backend on CPU.`，然后照样返回 CPU 的后端。
   </details>

8. 一个平台插件写了 `@VitMropeSetup.register_oot`，装饰自己的 `MyVitMropeSetup(VitMropeSetup)`。之后模型代码里的 `VitMropeSetup(...)` 得到什么类型的对象？这和 `--linear-backend` 这类开关冲突吗？

   <details markdown="1"><summary>答案</summary>
   得到 `MyVitMropeSetup` 的实例。`PluggableLayer.__new__` 用被实例化的类名 `VitMropeSetup` 去查 `op_registry_oot`，查到插件登记的类就创建它的对象；因为它是 `VitMropeSetup` 的子类，Python 接着调它的 `__init__`。不冲突：`PluggableLayer` 换的是层的类，`--linear-backend` 过滤的是线性层内部 kernel 的候选表，两者正交。
   </details>

9. MoE 层「每步按 token 数查分块参数」，在开了 CUDA Graph 的 decode 路径上实际多久查一次？

   <details markdown="1"><summary>答案</summary>
   每个捕获尺寸查一次。查表是 Python 代码，CUDA Graph 重放时不执行 Python，它只在捕获每张图时执行，查到的块大小作为编译期常量随 kernel 一起录进图里。运行时实际的 batch 向上补齐到最近的捕获尺寸，MoE 层看到的 token 数是补齐后的行数。
   </details>
10. ROCm 上的 `RDNAHybridW4A16LinearKernel` 也是 W4A16 线性层的 kernel，权重同样在加载后重排过。它为什么能每次调用在 HIP 的 skinny GEMM 和 Triton kernel 之间切换，而 Machete 和 Marlin 之间不能？

   <details markdown="1"><summary>答案</summary>
   因为切换的两个 kernel 共用同一份持久布局。它把 4 bit 权重只存一份（int8，形状 [N, K/2]），skinny kernel 直接读，Triton kernel 用 `view(torch.int32)` 把同一块内存看成 [N, K/8]，切换不用动权重。Machete 和 Marlin 要的是两种互不兼容的排法，运行中换就得存两份权重。决定能不能晚定的是候选之间是否共用同一份布局，不是算子有没有持久布局。
   </details>

[^q0]: 构造这一层时，`AutoGPTQLinearMethod` 把它装成 `MPLinearLayerConfig`（权重类型 `uint4b8`、bf16 激活、group size 128、无 zero point），`choose_mp_linear_kernel` 沿 CUDA 的七个候选依次检查：类名在 `VLLM_DISABLED_KERNELS` 里的跳过；`is_supported` 不过的跳过（最低算力高于当前 GPU）；再调 `can_implement(config)`，第一个返回真的被选中。部署者设了 `--linear-backend` 时，先把表过滤成只剩这个后端的候选。在 H100 上，`qkv_proj` 先被 `CutlassW4A8LinearKernel` 拒绝（要求 FP8 激活），再被 `MacheteLinearKernel` 接受；权重加载后被重排成 Machete 的布局，之后不能换。全都不能做时，把每个候选的拒绝理由拼成一条消息抛 `ValueError`，不静默回退：这张表里没有参考实现。详见[第二章](#二从一个-gptq-线性层的选择看五个问题)。

[^q1]: 只在结构稳定且收益显著的地方。整层算子（vLLM 的 MoE 层，经不透明的 `moe_forward` 调用）把路由、按专家重排、分组矩阵乘、激活与合并放进一个算子，单点性能最好；代价是接口随模型变体膨胀（`FusedMoEFactory` 有 56 个参数），编译器看不见内部、无法和外部操作融合，每个后端都要实现整层或拆成可组合的段，模型结构一改就要加参数或新写变体。MoE 层在多个模型间结构一致、收益大，值得做，vLLM 也在内部把它拆成几段以避免组合爆炸；粒度更细的原语和复合算子回退最便宜，Qwen3 加了 QK-Norm 不需要重写任何算子，`QKNormRoPEFusionPass` 匹配不上时原图照样能跑。详见[第六章](#六算子粒度的折中)。

[^q2]: 因为各类算子的实现绑的东西不同，能做决定的时间点就不同。候选实现各要一份互不兼容的持久布局的三套（低比特线性层的各 kernel 要各自的权重布局，attention 的各后端要各自的 KV cache 布局与块大小，MoE 的各专家实现要各自的专家权重布局，并绑跨卡通信方式）在构造模型时按层选一次，选中后改写权重或决定 KV cache 的分配，不能再换；看的是候选之间是否共用同一份布局，`RDNAHybridW4A16LinearKernel` 和 `TritonOrDeepGemmExperts` 内部的两个实现读同一份权重，所以能在运行中切换；绑本步属性的三套（all-reduce 看消息大小，采样看这一批请求的参数，MoE 按 token 数查分块参数）每次调用才定，回放 CUDA Graph 时图内的两项变成每个捕获尺寸定一次，all-reduce 与 RMSNorm 的融合在编译时按 token 数范围定；什么都不绑的（`CustomOp` 在构造层时按平台选方法，已弃用的 vLLM IR 在编译时或每次调用选）哪个时间点都行；融合 pass 绑图里相邻的算子模式，在编译时按模式替换。Megatron-LM 的优化器在导入时按装了哪些库探测，和绑什么无关。`PluggableLayer` 和按硬件分开的模型目录不选 kernel，换的是整个类或整个模型实现。详见[第三章](#三按绑什么什么时候定比较全部选择机制)。

[^q3]: 四个条件：有序的候选，平台给默认值、部署者可以覆盖；实现自己声明能力，不随调用变化的检查与随调用变化的检查最好分开；表尾有一个必定成功的实现；选择结果可解释、可观测，成功时也能说明为什么没选更靠前的。v0.35.0 里没有一套四条全满足：已弃用的 IR 优先级表满足前三条；低比特线性层和 MoE 的 oracle 有表和能力声明，但部署者只能删候选或指定一个，mixed precision 等几张表没有兜底，成功时丢弃拒绝理由；attention 后端的理由最完整但都在 debug 级，没有兜底；all-reduce 和采样有兜底，每次调用选了谁却没有记录；`CustomOp` 只有平台到方法的固定映射。详见[第四章](#四一个好的选择层要满足的四个条件)。

[^q4]: 看失败的粒度和时间点。每次调用随形状或参数发生的回退（all-reduce 的判断链、MoE 的 `TritonOrDeepGemmExperts`、采样退到分步）属于正常工况，应该静默，但要留下计数或 debug 日志；启动时一次性决定的，有兜底就回退并打 warning、列出前面每个候选的理由（NVFP4 的模拟实现），没有兜底就报错并附全部理由（`choose_mp_linear_kernel`）；部署者显式指定的实现不可用时应该报错（CUDA 上的 attention 后端、`--moe-backend`、显式设 1 的 `VLLM_USE_FLASHINFER_SAMPLER`）。参考实现兜底的代价：性能（W4A16 若用解量化兜底，Llama 3 8B 每个 decode 步的权重访存下限从约 1.07 ms 变成约 9.4 ms）；显存与速度二选一（MXFP8 模拟实现加载时解量化则权重显存翻倍，逐步解量化则慢得多）；掩盖首选实现的失效。详见[第五章](#五回退设计静默回退还是报错)。

[^q5]: 会写进三个地方。写进共用的模型代码（`gpt_oss.py` 里 `if current_platform.is_rocm()` 换路由 GEMM 的实现，AITER 共享专家融合牵动十几个模型文件的构造与权重加载）：每加一个平台要改所有模型文件，其他平台的 CI 测不到这条分支，模型与 kernel 选项绑死。写进 kernel 的 launch 函数（`cutlass_scaled_mm` 按 SM 版本与编译宏分支）：选择结果在日志里看不到，依赖构建配置，H100 在没打开 `ENABLE_SCALED_MM_SM90` 的构建里会静默跑 Ampere 的 kernel。写进环境变量（`VLLM_USE_OINK_OPS`、18 个 `VLLM_ROCM_USE_AITER*`）：作用范围不清、开关之间有隐含依赖、不校验输入。判断标准是三个问题：部署者能不能不改代码换掉它，结果能不能在日志里看到，加新实现要不要改调用方。上游对新模型按硬件分开了模型目录，有意接受其中一部分代价。详见[第七章](#七越层写法)。
