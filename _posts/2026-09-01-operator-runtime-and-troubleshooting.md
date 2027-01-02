---
layout: post
series: operator-development
title: "算子开发（18）：算子的运行与排障"
subtitle: "Operators at Runtime: Selection, the Compiler Interface and Troubleshooting by Symptom"
date: 2026-09-01
updated: 2026-12-31
tags: [Operator, Kernel, PyTorch, vLLM, Dispatcher, Debugging, AI-Infra]
catalog: true
---

> **更新 @2026-12-19**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)讲了各类算子怎样在几个实现里选一个、选不到怎么办。这一篇讲服务跑起来以后：模型里的一行调用，每一步到底跑了哪个 kernel？结果不对、变慢了，先查哪里？

全文跟着这一行走。它是 Llama 解码层里的第一个归一化：

```python title="vllm/model_executor/models/llama.py：LlamaDecoderLayer.forward 的第一层归一化（v0.35.0）"
hidden_states = self.input_layernorm(hidden_states)
```

选它做例子，是因为 RMSNorm 经过的层最多。场景是 Llama 3 8B 在一块 H100 上做 decode。

本文的核心问题是：

> **这一行从模型代码到 GPU 上的 kernel，依次经过哪几站，谁在什么时候决定用哪个实现？[^q0] 开了编译以后，vLLM 怎样让这个算子既能被编译器融合、又能被换成手写 kernel，CUDA Graph 又在哪里挡住融合？[^q1] 线上结果不对或者变慢了，按什么顺序查？[^q2]**

手头正有故障要查的，直接看[第八章](#八确认实际跑的是谁)和[第九章](#九按症状查)。

> [!NOTE] 背景：本文用到的几个词
>
> - **provider**：vLLM 日志里对「一个实现」的叫法。RMSNorm 有 `native`（参考实现，一串 PyTorch 原语）、`vllm_c`（手写 CUDA kernel）、`oink`、`aiter`；
> - **候选表**：同一个算子的几个实现排成一队，从前往后问，取第一个接得了的（[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#四一个好的选择层要满足四条)）。RMSNorm 的这张表在源码里叫 priority（优先级表）；
> - **`CustomOp`**：`RMSNorm` 这类层的基类，给每个平台留一个 `forward_*` 方法，见[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#四接进-vllmcustomop)；
> - **vLLM IR**：`vllm/ir/` 这一层，候选表就在这里。上游已经弃用它（[PR #63371](https://github.com/vllm-project/vllm/pull/63371)），但 v0.35.0 里 RMSNorm、RoPE 等五个算子仍然经过它，排障绕不开；
> - **prefill 与 decode**：一次算完整段 prompt 叫 prefill，之后每步每个请求算一个 token 叫 decode。

## 一、总览

本文按**一次调用从进入到出问题**的顺序讲：先跟着这一行走一遍，看谁做了选择；再看开编译以后多了什么；最后是怎样确认、怎样排障。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一次 RMSNorm 调用怎样选到实现，出问题先查哪里
flowchart TB
    C2["<b>一次调用经过哪几站（第二章）</b><br/>• 不开编译、开编译两条路<br/>• 什么时候选"]
    C3["<b>谁在选、选到了谁（第三章）</b><br/>• 四个选择点<br/>• 候选表怎样来"]
    subgraph GC["开了编译以后（第四至七章）"]
        direction TB
        C4["<b>编译器要什么（第四章）</b><br/>• 能看进去，又能整体替换<br/>• Fake 张量、编译缓存"]
        C5["<b>vLLM 自己的融合 pass（第五章）</b><br/>• 编译器融不了的由它补<br/>• 默认打开哪些"]
        C6["<b>手写 kernel 的代价（第六章）</b><br/>• 融合在两头断开<br/>• 忘了登记会多拷贝"]
        C7["<b>CUDA Graph（第七章）</b><br/>• 里面存什么、三种用法<br/>• 切口挡住融合"]
        C4 -- "先融合，再替换" --> C5
        C5 -- "换进来的是手写 kernel" --> C6
        C6 -- "还要能被录制" --> C7
    end
    C8["<b>确认实际跑的是谁（第八章）</b><br/>• 看日志、读对象、录时间线"]
    C9["<b>按症状查（第九章）</b><br/>• 起不来、选错、数值不对、变慢<br/>• 训练：不报错但梯度错"]
    C2 -- "这一路上谁做了选择" --> C3
    C3 -- "选择挪到编译时" --> GC
    GC -- "哪一站出了问题" --> C8
    C8 -- "知道是谁，再查它" --> C9
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    classDef c fill:#fce4ec,stroke:#ad1457
    class C2,C3 a
    class C4,C5,C6,C7 b
    class C8,C9 c
```

**说明**：

- **走一遍**：同一行代码，开不开编译跑的不是同一个 kernel（[第二章](#二一次调用经过哪几站)）。
- **谁在选**：四个选择点，和一张容易写错的候选表（[第三章](#三谁在选选到了谁)）。
- **开编译 ① 编译器要什么**：两个相反的要求，vLLM 怎样都满足（[第四章](#四编译器要什么)）。
- **开编译 ② 融合 pass**：哪些融合编译器做不了，默认打开几个（[第五章](#五vllm-自己的融合-pass)）。
- **开编译 ③ 手写 kernel 的代价**：四项（[第六章](#六手写-kernel-在编译里的代价)）。
- **开编译 ④ CUDA Graph**：什么时候录、什么时候不录，切口的影响（[第七章](#七与-cuda-graph-的配合)）。
- **确认**：各类算子看哪条日志、读哪个对象（[第八章](#八确认实际跑的是谁)）。
- **排障**：推理的四类症状、训练特有的一类，各查什么、修哪里，外加一个走完全程的案例（[第九章](#九按症状查)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一次调用经过哪几站 | 两种运行方式<br/>同一行代码的两条路径<br/>什么时候选 |
| 三 | 谁在选、选到了谁 | 四个选择点<br/>沿候选表问<br/>候选表怎样来<br/>别的算子 |
| 四 | 编译器要什么 | 两个相反的要求<br/>换成选中的实现<br/>Fake 张量<br/>编译缓存 |
| 五 | vLLM 自己的融合 pass | 编译器做不到的三类<br/>先融合再替换<br/>怎样认出一段计算<br/>默认打开哪些<br/>写进模型代码的融合<br/>确认生效 |
| 六 | 手写 kernel 在编译里的代价 | 融合断开<br/>多出来的拷贝<br/>值得付的时候 |
| 七 | 与 CUDA Graph 的配合 | 存什么、三种用法<br/>补齐到档位<br/>切口挡住融合<br/>能被录制的条件 |
| 八 | 确认实际跑的是谁 | 时间线<br/>日志与对象 |
| 九 | 按症状查 | 起不来<br/>选错或回退<br/>数值不对<br/>变慢<br/>完整案例<br/>训练：梯度错 |
| 十 | 本文小结 |  |
| 十一 | 自测 | 10 道题 |
| 十二 | 附录 | 定位手段、报错、pass 清单 |

表：本文的章节安排

## 二、一次调用经过哪几站

### 1. 两种运行方式

vLLM **默认开编译**：用 `torch.compile`，后端是 [Inductor](# "tip: PyTorch 自带的编译后端：把相邻的运算融合起来，生成 Triton kernel。")。加了 `--enforce-eager` 或 `-O0` 才不开。这个开关一变，下面几个默认值跟着变：

| 默认值 | 不开编译 | 开编译 |
|---|---|---|
| `custom_ops`：用不用平台专门的方法 | `all`，用 | `none`，不用 |
| RMSNorm 的候选表 | `vllm_c, native` | `native` |
| 调用时绕道 PyTorch 算子（torch wrap） | 不绕 | 绕，编译器才认得出这个算子 |
| CUDA Graph | 不录 | 录 |
| vLLM 的融合 pass | 没有 | 按配置打开 |

表：编译开关带动的五个默认值（vLLM v0.35.0，CUDA）

**不是所有模型都默认开编译**。DeepSeek V4、Qwen3.5、Kimi K3 等 44 个架构默认不编译，只录 CUDA Graph，启动日志里有一行 `Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1`。Llama 不在其中。

### 2. 同一行代码的两条路径

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：同一行 self.input_layernorm(x) 在两种运行方式下经过的对象
flowchart TB
    M["<b>self.input_layernorm(x)</b>"]
    subgraph EAGER["不开编译（--enforce-eager）：每次调用都走一遍"]
        direction TB
        E1["<b>挑方法</b><br/>• 启用了平台专门的方法：forward_cuda"]
        E2["<b>查批不变开关</b><br/>• 没开，转到 forward_native"]
        E3["<b>沿候选表问</b><br/>• 表是 vllm_c, native<br/>• vllm_c 接得了，选中"]
        E4["<b>PyTorch 按设备找函数</b><br/>• 张量在 GPU 上，取 CUDA 那一格"]
        E5["<b>手写的 CUDA kernel</b><br/>• 1 个"]
        E1 --> E2
        E2 --> E3
        E3 --> E4
        E4 --> E5
    end
    subgraph COMPILE["开编译（默认）：前四步只在编译时走一遍"]
        direction TB
        G1["<b>挑方法</b><br/>• 没启用平台专门的方法：直接 forward_native"]
        G2["<b>记进计算图</b><br/>• 整个 RMSNorm 是一个节点"]
        G3["<b>沿候选表问</b><br/>• 表里只有 native"]
        G4["<b>把节点换成 native 的内容</b><br/>• 8 个 PyTorch 原语"]
        G5["<b>编译器生成的 Triton kernel</b><br/>• 和前后的运算合在一起"]
        G1 --> G2
        G2 --> G3
        G3 --> G4
        G4 --> G5
    end
    M --> EAGER
    M --> COMPILE
```

**说明**：

- **跑的不是同一个 kernel**：不开编译是手写的 CUDA kernel，开编译是 Inductor 生成的 Triton kernel；
- 开编译时默认用 `native`，不是退而求其次。它是一串原语，编译器看得懂，能和前后的运算融成一个 kernel；手写的那个编译器看不进去；
- PyTorch 自己的 [Dispatcher](# "tip: PyTorch 按张量所在的设备等信息，找到算子对应实现的机制。") 到倒数第二站才出场；
- 图里每一步在源码里叫什么，见[第四章第 2 节](#2-换成选中的实现)。

一步一步看：

{% include anim.html name="anatomy-of-an-operator-dispatch-steps" title="同一行 RMSNorm 调用两次：不开编译每次都选、开编译只在编译期选一次的逐步演示" %}

#### 2.1 进了 `forward_native`，不等于选中 `native`

名字像，是两件事：

| 名字 | 是什么 | 谁定的 |
|---|---|---|
| `forward_native` | 层的一个方法，「不用平台专门的方法」时的入口 | `custom_ops` |
| `native` | 候选表里的一个实现，用 PyTorch 原语写成 | 候选表 |

表：两个名字相近的东西

同样经过 `forward_native`，两种运行方式的结果相反：

```text title="两条调用链（照源码写出，不是日志）"
不开编译：forward_cuda → forward_native → 候选表 [vllm_c, native] → vllm_c → 手写 CUDA kernel
开编译：                 forward_native → 候选表 [native]         → native → 8 个原语，交给编译器
```

所以在调试器里看到停在 `forward_native`，还不能说「回退了」，要看候选表选了谁。

### 3. 什么时候选

![两种运行方式各在什么时候选实现](/img/in-post/operator-runtime-and-troubleshooting-when-chosen.svg)

65 次的来历：32 层，每层两次，最后再加一次。它们分属**两个算子**：

| 算子 | 哪些调用 | 次数 | 候选表 |
|---|---|---|---|
| `rms_norm` | 第 0 层的 `input_layernorm`，前面还没有残差 | 1 | `--ir-op-priority.rms_norm` |
| `fused_add_rms_norm` | 其余全部，先加残差再归一化 | 64 | `--ir-op-priority.fused_add_rms_norm` |

表：Llama 3 8B 每步 65 次归一化分属的两个算子

两张候选表的默认值相同，但**各设各的**。只改 `rms_norm` 那一张，65 次里只换掉 1 次。下文说「换候选表」，都指两张一起换。

由此得到一条排障时常用的结论：**开编译的服务，运行时看不到 RMSNorm「选了谁」的日志**，要看编译那一刻留下的。

## 三、谁在选，选到了谁

### 1. 四个选择点

同一个 `rms_norm`，参数不同，选到的实现也不同。后面用三次调用做例子：

| 调用 | `x` | `weight` | `variance_size`（只用前几个数求平方均值） |
|---|---|---|---|
| 一 | bf16 | bf16 | 不设 |
| 二 | bf16 | fp32 | 不设 |
| 三 | bf16 | bf16 | 4 |

表：例子用的三组参数

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：CUDA 上一次 RMSNorm 调用经过的四个选择点（不开编译）
flowchart TB
    S["<b>self.input_layernorm(x)</b>"]
    C{"① CustomOp 选方法"}
    B{"② 批不变开关"}
    I{"③ IR 优先级表"}
    P{"④ PyTorch Dispatcher"}
    KB["<b>rms_norm_batch_invariant</b><br/>• 固定规约顺序的 Triton kernel"]
    KC["<b>手写 CUDA kernel</b><br/>• _C_stable_libtorch 里的 C++ 函数启动"]
    KN["<b>native</b><br/>• 一串 PyTorch 原语，逐个启动 kernel"]
    FN["<b>forward_native</b><br/>• 直接进 ③"]
    S --> C
    C -- "CUDA，custom_ops = all：forward_cuda" --> B
    C -- "custom_ops 没启用 rms_norm" --> FN
    FN --> I
    B -- "VLLM_BATCH_INVARIANT=1" --> KB
    B -- "没开：调用 forward_native" --> I
    I -- "调用一：选中 vllm_c，调用 _C.rms_norm" --> P
    I -- "调用二、调用三：选中 native" --> KN
    P -- "CUDA 键只有一格" --> KC
```

| 选择点 | 看什么来选 | 什么时候 | 怎样确认 |
|---|---|---|---|
| ① `CustomOp` 选方法 | 平台、`custom_ops` | 构造这个层时 | 读实例的 `_forward_method` |
| ② 批不变开关 | 环境变量 `VLLM_BATCH_INVARIANT` | 每次调用 | 看环境变量 |
| ③ 候选表 | 表的顺序、接不接这组参数 | 每次调用；开编译时是编译那一次 | 读 `ir.ops.rms_norm.get_priority()` |
| ④ Dispatcher | 张量在哪种设备上 | 每次调用 | 一种设备只有一个函数，没得挑 |

表：RMSNorm 的四个选择点与确认办法（vLLM v0.35.0）

**批不变**是指：同一个请求，不管和谁拼成一批，结果都一模一样。普通 kernel 做不到，因为它会按 batch 大小换加法的顺序。打开这个开关，就换成顺序固定的 kernel。

### 2. 沿候选表问

选择点 ③ 最容易出意外。同一张表，三次调用：

![三次 RMSNorm 调用沿候选表各选到谁](/img/in-post/operator-runtime-and-troubleshooting-three-calls.svg)

`vllm_c` 自己声明的条件是：不设 `variance_size`，并且 `weight` 和 `x` 类型相同。调用二、三各违反一条，都落到 `native`。

### 3. 候选表怎样来

平台有一张默认表，部署者可以用 `--ir-op-priority.rms_norm=...` 在前面加自己的。启动时再去掉用不了的：

![部署者写的候选表怎样变成装好的表](/img/in-post/operator-runtime-and-troubleshooting-priority-install.svg)

想要「先 `oink`、再 `vllm_c`」，只写 `oink` 就行，后面的平台会补上。`fused_add_rms_norm` 有自己的一张表，要另写一行。

这个参数已经弃用，写了就有一条告警。它适合用来读懂现有部署、做对照实验，不适合当长期配置。

### 4. 别的算子什么时候选

- **构造时选好，之后不变**：低比特线性层、attention 后端、MoE 的后端、LoRA 的 wrapper、线性注意力与 SSM 的后端。查层对象或启动日志；
- **每步才选**：all-reduce 按消息大小，采样按请求的参数，MoE 的分块参数按 token 数（[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#6-每次才选的两个例子all-reduce-与采样)）。没有地方记着「上次选了谁」，只能拿当时的输入去对判断条件，或者看时间线；
- **进入上下文时选**：训练侧的 FP8 recipe。

它们都不经过候选表 ③，`--ir-op-priority` 管不到。逐个机制的对照在[《多实现的选择与回退》的附录](/multiple-implementations-selection-and-fallback.html#1-按机制查)。

## 四、编译器要什么

### 1. 两个相反的要求

`torch.compile` 先把模型记成一张**图**，每个运算是一个节点，再把相邻的节点融合成一个 kernel。它对 RMSNorm 有两个相反的要求：

- **能看进去**：看得见里面的原语，才能和前后融合；
- **能整体替换**：图里有一个完整的 `rms_norm` 节点，才能找到它、换成手写的融合 kernel。

往 PyTorch 里登记一个算子，有三种方式，各满足哪一条：

![三种登记方式在编译图里的节点](/img/in-post/operator-runtime-and-troubleshooting-node-kinds.svg)

vLLM 用的是第二种。三种登记方式的写法见[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#3-dispatcher按设备找到函数)。

### 2. 换成选中的实现

图上的改写都由 **pass** 来做：遍历一张图，找到某一段，换成另一段。`VllmIRLoweringPass` 负责把 `rms_norm` 节点换成候选表选中的实现：

![VllmIRLoweringPass 替换 rms_norm 节点前后的计算图（示意）](/img/in-post/anatomy-of-an-operator-lowering.svg)

中间是默认的 `native`，八个原语全部能融合；右边换成 `vllm_c`，图里多了一个看不进去的调用，**融合在这里断开**。

它在 debug 日志里留一行 `Selected implementations: …`，这就是开编译时确认「选了谁」的地方。写法是 `算子=实现`，同一段图里选中多次的再加 `*次数`，例如 `rms_norm=native, fused_add_rms_norm=native*2`。

第二章流程图里的每一步，在源码里的名字是：

| 流程图里的话 | 源码里的名字 | 做什么 |
|---|---|---|
| 挑方法 | `CustomOp.dispatch_forward` | 构造时按平台和 `custom_ops` 定下一个 `forward_*` |
| 沿候选表问（不开编译） | `IrOp.dispatch`，由 `_inner_call` 调用 | 从前往后问，跳过的写进 debug 日志 |
| 记进计算图 | Dynamo，经过 `torch.ops.vllm_ir.rms_norm` | 绕道 PyTorch 算子（torch wrap），图里才有一个完整的节点 |
| 沿候选表问（开编译） | `VllmIRLoweringPass` | 对图里剩下的每个节点问一遍 |
| 把节点换掉 | 同上 | 追踪选中实现的函数体，把得到的节点接回图里 |

表：流程图的每一步与 vLLM v0.35.0 源码的对应

### 3. 编译时只有 Fake 张量

![真的张量与 Fake 张量各能回答什么](/img/in-post/operator-runtime-and-troubleshooting-fake-tensor.svg)

编译器往下推时，也要靠每个算子的 **Fake 实现**算出输出的形状和类型。两种情形：

- 用 PyTorch 原语写的参考实现，本身就能当 Fake 实现，不用另写；
- 只有 CUDA 实现的手写算子要另写一个。**写错了，不开编译一切正常，开编译才出错**。

### 4. 编译缓存

编译很慢，所以结果存在磁盘上，下次启动直接用。能不能用，看目录名对不对得上：

![编译缓存目录名由哪几样东西决定](/img/in-post/operator-runtime-and-troubleshooting-cache-key.svg)

四样东西算成一个目录名，分三步：

1. 环境变量、配置、编译器、追踪过的源码，各自整理成一份清单；
2. 四份合起来算一个 SHA-256；
3. 取前 10 个字符当目录名：`~/.cache/vllm/torch_compile_cache/<10 个字符>/rank_<卡号>_<副本号>/`。

候选表属于「配置」，表里每个实现的源码也算在内。所以换实现、改实现，都会换一个目录。启动时：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：启动时编译缓存命中与重编的两条路，以及各自留下的日志
flowchart TB
    A["<b>算出目录名</b><br/>• 日志 Using cache directory: …<br/>• 四份清单写进 cache_key_factors.json"]
    Q{"目录里有编译好的图吗"}
    H["<b>直接读回来</b><br/>• 日志 Directly load the compiled graph(s) …<br/>• 不跑任何 pass，不重新选实现"]
    N["<b>重新编译</b><br/>• 跑融合 pass，选实现，生成 kernel<br/>• debug 日志 Selected implementations: …"]
    S["<b>存进目录</b><br/>• 日志 Compiling a graph for compile range …"]
    A --> Q
    Q -- "有" --> H
    Q -- "没有" --> N
    N --> S
```

**说明**：

- 命中缓存的那次启动没有 `Selected implementations` 这行日志。想看，设 `VLLM_DISABLE_COMPILE_CACHE=1` 重编一次；
- 每次启动都重编，就比较两个目录里的 `cache_key_factors.json`，看哪一项变了。

## 五、vLLM 自己的融合 pass

这一章换一段计算：FP8 量化的 Llama 里，加残差、RMSNorm、量化三步连在一起，来自[《算子的实现路线》](/operator-implementation-routes.html#4-例子加残差rmsnorm量化三步)。

![加残差、RMSNorm、量化三步：4 个数怎样变成 FP8](/img/in-post/operator-runtime-and-troubleshooting-fp8-three-steps.svg)

### 1. 编译器做不到的三类融合

三步都是原语时，编译器自己就能合成一个 kernel。下面三类它做不到：

| 融合的一边是 | 编译器为什么不行 | 例子 |
|---|---|---|
| 手写 kernel | 看不进去 | RMSNorm + 手写的 FP8 量化 |
| 卡间通信 | 不会把通信和计算合成一个 kernel | all-reduce + RMSNorm |
| 引擎自己的状态 | 不知道 KV cache 怎样排 | RoPE + 写 KV cache |

表：Inductor 做不到、要由 vLLM 的融合 pass 补上的三类融合

vLLM 有两种补法：

- **改图**：编译时用融合 pass 找到那一段，换成手写的融合 kernel。v0.35.0 有 18 个这样的 pass，其中 9 个只给 AMD 显卡用，清单在[附录](#3-18-个融合-pass)。本章第 2 到 4 节讲它；
- **写进模型代码**：模型里直接调融合 kernel，不经过编译器，见[本章第 5 节](#5-写进模型代码的融合)。

### 2. 先融合，再替换

![同一段图在 vLLM 各个 pass 之后的节点：默认配置与打开 quant_fp8](/img/in-post/operator-implementation-routes-pass-stages.svg)

**说明**：

- 左边是默认配置：量化也是原语，全部交给编译器，最后是一个生成的 kernel；
- 右边打开了手写的量化（`quant_fp8`），编译器看不进去，就由融合 pass 把两步换成一个手写的融合 kernel；
- **融合 pass 排在替换之前**，这时图里还是完整的 `rms_norm` 节点。所以候选表里写谁，都不影响它找得到。

参考实现也是原语写的，为什么到这时还没有被拆开？因为拆不拆看**注册方式**，不看函数体里写了什么。编译器的中端 AOTAutograd 只拆挂在 `CompositeImplicitAutograd` 键上的算子，vLLM 特意把它挂在另一个键上：

```python title="vllm/ir/op.py：IrOp.__init__ 里登记 PyTorch 算子（v0.35.0，节选）"
# !ref ir-key +3
lib.define(self.name + self._schema_str)
# CompositeExplicitAutograd is not decomposed
# by ATen IR normalization in AOTAutograd
lib.impl(self.name, self._inner_call, dispatch_key="CompositeExplicitAutograd")
lib._register_fake(self.name, self._fake_call)
```

展开这一步没有取消，只是从 AOTAutograd 推迟到了 vLLM 自己的 pass 里，中间留出一段时间给融合 pass 认节点：

![fused_add_rms_norm 节点从 AOTAutograd 之后到 Inductor 的变化：整节点保留、融合 pass 认领、没认领的展开](/img/in-post/operator-implementation-routes-deferred-lowering.svg)

**说明**：

- **先后不能反**：先展开再融合，融合 pass 面对的就是十来个散开的 `add`、`pow`、`mean`，而且参考实现、`_C` 版各是一个样子，每种都要另写一个模式；
- **模型里实际调的是会改写输入的版本** `fused_add_rms_norm.maybe_inplace`。`VllmIRInplaceFunctionalizationPass` 在 AOTAutograd **之前**就把它换成签名相同、不改写输入的默认版本，所以它进 AOTAutograd 时已经没有副作用；
- 最后还有一个名字相近的 `FixFunctionalizationPass`，和推迟展开无关：它处理的是 `_C.xxx` 这类手写算子，[第六章](#2-多出来的拷贝)讲。

全部 pass 的先后见[附录](#4-各个-pass-的先后)。

### 3. 怎样认出一段计算

![RMSNormQuantFusionPass 在 FX 图上的匹配与替换（示意）](/img/in-post/operator-implementation-routes-pattern-replace.svg)

写一个 pass，就是写两个 Python 函数：找什么样的一段，换成什么。

```python title="vllm/compilation/passes/fusion/rms_quant_fusion.py：FusedAddRMSNormStaticQuantPattern.register（v0.35.0，节选）"
def pattern(input, weight, residual, scale):
    # !ref pat +4
    result_rms, residual = vllm.ir.ops.fused_add_rms_norm(
        input, residual, weight, self.epsilon
    )
    result, _ = self.quant_matcher(result_rms, scale)
    return result, residual

def replacement(input, weight, residual, scale):
    input = input.to(dtype=self.model_dtype)
    result = torch.empty_like(input, dtype=self.quant_dtype)
    # !ref rep +8
    at = auto_functionalized(
        self.FUSED_OP,
        result=result,
        input=input,
        residual=residual,
        weight=weight,
        scale=scale,
        epsilon=self.epsilon,
    )
    return at[1], at[2]

# !ref reg +7
pm.register_replacement(
    pattern,
    replacement,
    inputs,
    pm.fwd_only,
    pm_pass,
    extra_check=_rms_input_weight_dtype_match,
)
```

**说明**：

- [要找的一段](#pat)、[换成的一段](#rep)、[登记](#reg)；
- `auto_functionalized` 是给「直接改写输入」的算子套的一层壳，第六章会讲。

比对时常量也要一样，这是「pass 开了却没生效」的常见原因：

![融合 pass 比对时常量必须相同](/img/in-post/operator-runtime-and-troubleshooting-epsilon-match.svg)

### 4. 默认打开哪些

```python title="vllm/config/vllm.py：决定融合 pass 是否打开的三个函数（v0.35.0，节选）"
def enable_norm_fusion(cfg: "VllmConfig") -> bool:
    """Enable if either RMS norm or quant FP8 custom op is active;
    otherwise Inductor handles fusion."""
    # !ref nf +5
    return (
        cfg.compilation_config.is_custom_op_enabled("rms_norm")
        or cfg.compilation_config.is_custom_op_enabled("quant_fp8")
        or cfg.kernel_config.ir_op_priority.rms_norm[0] != "native"
    )


def enable_act_fusion(cfg: "VllmConfig") -> bool:
    # !ref af +5
    return (
        cfg.compilation_config.is_custom_op_enabled("silu_and_mul")
        or cfg.compilation_config.is_custom_op_enabled("quant_fp8")
        or (cfg.model_config is not None and cfg.model_config.is_nvfp4_quantized())
    )


def enable_allreduce_rms_fusion(cfg: "VllmConfig") -> bool:
    # !ref ar-bi +1
    if envs.VLLM_BATCH_INVARIANT:
        return False
    ...
    # !ref ar +9
    return (
        cfg.parallel_config.tensor_parallel_size > 1
        and current_platform.is_cuda()
        and has_flashinfer()
        and (
            current_platform.is_device_capability_family(100)
            or current_platform.is_device_capability(90)
        )
    )
```

**说明**：

- [RMSNorm + 量化](#nf)、[激活 + 量化](#af)：只有其中一个是手写 kernel 时才打开。都是原语，交给编译器就够了；
- [all-reduce + RMSNorm](#ar)：多卡、装了 FlashInfer、H100 或 Blackwell 就打开。[批不变时不开](#ar-bi)。

代进几种常见的部署：

| 部署 | 打开的融合 pass |
|---|---|
| bf16 Llama 3 8B，H100 单卡 | 无 |
| 同上，两卡，装了 FlashInfer | `AllReduceFusionPass` |
| FP8，整个张量一个 scale，H100 单卡 | 无 |
| FP8，每块一个 scale，H100 单卡 | `RMSNormQuantFusionPass`、`ActivationQuantFusionPass` |
| NVFP4，B200 单卡 | `ActivationQuantFusionPass` |

表：几种部署默认打开的融合 pass（vLLM v0.35.0，优化级别 O2）

最普通的部署一个都不开。**这些 pass 是补编译器的空缺，不是替代它**。

### 5. 写进模型代码的融合

v0.35.0 里还有一种融合不经过编译器，直接写在模型里。例如 `LlamaMLP.forward`：

```python
x = maybe_fused_act_quant(self.act_fn, x, self.down_proj)
```

它问下一层「你能不能直接收量化好的数」。能，就调「激活 + 量化」的融合 kernel；不能，就照常算激活。排障时记住两点：

- 不开编译时它照样生效；
- 它融过的地方，融合 pass 就找不到东西可融了。查「pass 为什么没匹配上」，先看是不是这个原因。

上游为什么这样改，见[《算子的实现路线》](/operator-implementation-routes.html#2-融合交给编译器还是写进模型代码)。

### 6. 确认融合有没有生效

| 哪种融合 | 看哪里 |
|---|---|
| 编译器自动融合 | 时间线里 `triton_` 开头的 kernel |
| vLLM 的融合 pass | debug 日志 `fusion pass matches: {…}`，每个 pass 找到几处 |
| 写进模型代码的 | 时间线里融合 kernel 的名字 |

表：三种融合各在哪里确认

想看图怎样一步步变，加 `-cc.debug_dump_path=<目录>`，每个 pass 前后的图都会存下来。它和那条日志一样，真正编译时才有。

## 六、手写 kernel 在编译里的代价

手写 kernel 对编译器是**不透明**的：只能原样调用，看不进去。

### 1. 融合在这里断开

候选表改成 `vllm_c` 排第一，又没有融合 pass 接住时，那三步变成这样：

![配置 ③ 在 Inductor 调度器里的节点与融合判定](/img/in-post/operator-implementation-routes-scheduler-extern.svg)

量化夹在两个看不进去的 kernel 之间，只能自己单独成一个。默认配置下，这三步本来是一个 kernel。所以：**开编译时把手写 kernel 排到前面，整体可能反而变慢**。

判断的源码很短：

```python title="torch/_inductor/scheduler.py：Scheduler._can_fuse 里对外部节点的两条规则（v2.14.0，节选）"
if isinstance(node1, ExternKernelSchedulerNode):
    # !ref ext1 +3
    if not isinstance(node1.node, ir.UserDefinedTritonKernel):
        why("node1 is extern but not a triton kernel")
        return False
    ...

# !ref ext2 +5
if (
    isinstance(node2, (ExternKernelSchedulerNode, NopKernelSchedulerNode))
    and not node2.is_template()
):
    why("node2 is extern or nop")
    return False
```

[在前面的](#ext1)只有用户写的 Triton kernel 有机会融；[在后面的](#ext2)一律不融。

### 2. 多出来的拷贝

手写 kernel 常常直接改写输入，省一块显存。编译器却要求每个节点只读不改，于是在外面套一层壳 `auto_functionalized`，意思是「先拷贝一份，再改那一份」：

![原地算子在 auto_functionalized 语义下与还原后的缓冲区](/img/in-post/operator-implementation-routes-functionalization.svg)

以 `fused_add_rms_norm` 的手写版为例，它把结果写回 `input` 和 `residual`：

```python title="auto_functionalized 的含义（伪代码）"
# 模型里写的：直接改两个输入
_C.fused_add_rms_norm(input, residual, weight, eps)

# 套上壳以后：先各拷贝一份，再改拷贝
input2, residual2 = input.clone(), residual.clone()
_C.fused_add_rms_norm(input2, residual2, weight, eps)
# 后面的节点改用 input2、residual2

# FixFunctionalizationPass 之后：没有别人再读旧的 input、residual，拷贝可以省，变回第一种
_C.fused_add_rms_norm(input, residual, weight, eps)
```

`FixFunctionalizationPass` 里是一长串 `if … elif …`，按算子的名字逐个处理，不认识的就留着壳。所以，**新加一个会改写输入的手写算子，忘了在这里登记，结果不会错，只会悄悄变慢**。假如漏的是这一个，Llama 3 8B 每步多 64 × 2 = 128 次拷贝：64 次调用，每次两个张量。

### 3. 另外两项，和值得付的时候

另外两项前面讲过：要多写一个 Fake 实现（第四章第 3 节）；选好的实现固化在编译缓存里，换实现就要重新编译（第四章第 4 节）。

vLLM 里仍有几类算子保持不透明，因为划算：

| 算子 | 为什么值得 |
|---|---|
| attention | 要读写 KV cache，编译器生成不了 |
| MoE 整层 | 路由、排序、分组矩阵乘放在一起，收益大，两头才各断一处 |
| 每块一个 scale 的 FP8 量化 | H100 上手写的更快，断开的融合由 pass 接回来 |

表：vLLM v0.35.0 里有意保持不透明的算子

> [!NOTE] Java 经验参照：JNI 调用与 HotSpot intrinsic
>
> C2 编译器能把调用链上的 Java 方法内联到一起，再消除临时对象，和 Inductor 融合原语、消除中间张量是一类优化。JNI 调用对 C2 是不透明的：本地代码可能更快，但前后的内联在这里中断。`System.arraycopy` 这类 intrinsic 是第三条路，C2 认出它，换成手写的汇编，和融合 pass 的作用相近；不同的是，融合 pass 换掉的是几个算子连成的一段。

## 七、与 CUDA Graph 的配合

### 1. 录一次，放很多次

decode 时一个 kernel 在 GPU 上只跑一两微秒，CPU 发一次命令的时间也差不多，GPU 常常在等 CPU。[CUDA Graph](# "tip: CUDA 的录制与回放机制：把一串 kernel 连同参数和显存地址录下来，之后一次调用整串回放。") 把一串 kernel 录下来，之后一次调用全部放出来。

#### 1.1 图里存了什么

录下来的不是代码，是**一串启动命令**：哪个 kernel、启动多大、参数是什么。张量参数存的是显存地址，不是里面的数：

![一张 CUDA Graph 里存什么：50 个请求补到 56，按键取图，回放（示意）](/img/in-post/operator-runtime-and-troubleshooting-cudagraph-contents.svg)

**说明**：

- 每步先把这一批的 `input_ids`、`positions` 写进固定的缓冲区，再回放。地址没变，kernel 就读到了新的数；
- 每个档位一张图，用字典存，键是这一批的形状；
- 因此有三类错误会**不报错地留在图里**：录制之后换了地址的张量，回放时读的还是旧地址；Python 里按这一步的值走的 `if`，永远停在录制时的那一支；Python 里的计数器不再增加。

#### 1.2 三种用法

vLLM 按这一批的情况，用三种方式：

![三种 CUDA Graph 用法各回放哪些部分](/img/in-post/operator-runtime-and-troubleshooting-cudagraph-modes.svg)

**说明**：

- 含 prefill 的批里，每个请求的 token 数都不同，attention 的输入几乎不会重复，录了也用不上，所以只录 attention 之间的段；
- token 很多时，kernel 本身跑得久，CPU 那点时间不算什么，就不录了。H100 上的界线默认是 512 个 token；
- 混合模型里只要有一个 GDN 或 Mamba2 层，也只有纯 decode 能整步录（[《线性注意力与 SSM》](/linear-attention-and-ssm-state-and-integration.html#4-cuda-graph只有纯-decode-能整图重放)）。

整步录和分段录，图存在两个地方：

| 用法 | 图存在哪 | 键 |
|---|---|---|
| 整步（FULL） | `CudaGraphManager.graphs` | token 数、请求数、每个请求几个 token、有没有 LoRA |
| 分段（PIECEWISE） | 每一段各有一个 `CUDAGraphWrapper`，存在它的 `concrete_cudagraph_entries` 里 | token 数、有没有 LoRA |

表：两种用法的图存在哪、按什么取（vLLM v0.35.0）

分段的那一种，打开 `VLLM_LOGGING_LEVEL=DEBUG` 后，每次回放都会核对输入张量的地址，变了就断言失败：`Input addresses for cudagraphs are different during replay`。怀疑「地址变了」时先开它。

#### 1.3 默认不编译的 44 个架构

第二章说的那 44 个架构用另一种办法分段：录到 attention 就停，在图外跑完它，再接着录。它们有 CUDA Graph，但没有编译器的融合，也没有第五章的融合 pass。

### 2. 补齐到档位

录下来的东西大小不能变，所以 vLLM 只录一组固定的大小，实际的批往上补：

![H100 默认的 51 个 CUDA Graph 捕获档位与 batch 的落点](/img/in-post/operator-implementation-routes-capture-sizes.svg)

50 个请求补到 56，多算 6 行，约 12%。档位越密，浪费越少，但录得越久、占的显存越多。开了 LoRA，每个档位还要按「有没有 LoRA」各录一张（[《LoRA》](/lora-operators.html#5-与-cuda-graph编译的关系)）。

### 3. 切口挡住融合

为了能分段录，vLLM 在**编译之前**就把图在 attention 处切开了。每一段单独编译，跨过切口的融合都做不了：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：分段捕获时 Llama 一层附近的切口与受影响的融合
flowchart TB
    S0["<b>段 k（编译并捕获）</b><br/>• 上一层的 down_proj、加残差 + RMSNorm + 量化<br/>• qkv_proj（输入先量化成 FP8）、RoPE"]
    A["<b>attention k（图外执行）</b><br/>• KV 写入：unified_kv_cache_update<br/>• attention：unified_attention_with_output，不进 CUDA Graph"]
    S1["<b>段 k+1（编译并捕获）</b><br/>• attention 输出的量化、o_proj<br/>• 加残差 + RMSNorm + 量化：本文的例子，在段内<br/>• gate_up_proj、SiLU、down_proj"]
    S0 -- "切口：RoPE + KV 写入融合不了" --> A
    A -- "切口：attention + 量化融合不了" --> S1
```

要做这两种融合，有两个办法，默认都不开：

- 不切图，整步录。打开 `fuse_attn_quant` 时，vLLM 会自动这样改；
- 先编译、再切（`use_inductor_graph_partition=True`）。

### 4. 手写 kernel 能被录制的条件

1. **启动路径上不能把 GPU 的数读回 CPU**，比如 `.item()`；
2. **启动参数不变**。大小不变，才有上面的补齐；地址不变，才有固定的缓冲区；
3. **第一次编译要在录制之前做完**。Triton 这类首次调用才编译的 kernel，vLLM 在启动时先跑一遍预热。

几个算子为此做的安排：LoRA 的编号表预先按最大长度分配，每步只往里拷；线性注意力补出来的空请求，槽位号填一个特殊值，kernel 见了直接跳过；all-gather 与矩阵乘重叠的那个 kernel，录制时干脆不用（[《通信算子》](/communication-operators-all-reduce-and-overlap.html#4-vllm-里谁会用到)）。

## 八、确认实际跑的是谁

### 1. 最可靠的是时间线

![三种情形在 profiler 时间线上的 kernel](/img/in-post/operator-runtime-and-troubleshooting-profiler-names.svg)

用 `torch.profiler` 或 Nsight Systems 录几步就行，读法见[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html#4-时间线怎么读)。

### 2. 各类算子看哪里

**先看默认日志**。模型加载完，vLLM 在 info 级打一张汇总表，列出 attention、线性层、MoE 各选中了谁：

```text title="layer_backends.py 的输出（用 v0.35.0 的格式函数生成，模型是 GPTQ 4 bit 的 Llama 3 8B，没有启动 vLLM；节选）"
Backends selected for LlamaForCausalLM (<模型名>):
  layer     | count | backend                  | modules
  attention |    32 | FLASH_ATTN               | model.layers.[0-31].self_attn.attn
  linear    |   128 | MacheteLinearKernel      | model.layers.[0-31].self_attn.{qkv_proj,o_proj}, model.layers.[0-31].mlp.{gate_up_proj,down_proj}
```

**再开 debug**。带上 `VLLM_LOGGING_LEVEL=DEBUG` 重启一次，存下启动日志。下面两样只有这里有：排在前面的候选为什么没选上；RMSNorm 选中了谁，它不在汇总表里。

| 算子 | 看哪条日志 | 读哪个对象 |
|---|---|---|
| RMSNorm | `Final IR op priority …`<br/>`Selected implementations: …`（debug，开编译）<br/>`Skipping provider …`（debug，不开编译） | `_forward_method`<br/>`ir.ops.rms_norm.get_priority()` |
| [低比特线性层](/low-bit-linear-layer-operators.html#3-怎样确认每一层选中了哪个-kernel) | 汇总表<br/>`Using … for mixed-precision linear`（debug） | 每层的 `quant_method.kernel` |
| [LoRA](/lora-operators.html#3-确认用的是哪个实现) | `Using PunicaWrapperGPU.` | 层的类型是不是 `…WithLoRA` |
| [attention 后端](/attention-backends-selection-and-integration.html#4-确认运行时选中了谁) | 汇总表<br/>`Using … attention backend out of potential backends`（debug） | 打印模型，看 `backend=` |
| [线性注意力与 SSM](/linear-attention-and-ssm-state-and-integration.html#3-确认选中了哪个-kernel) | `Using … GDN prefill kernel …`<br/>`Using … Mamba SSU backend.` | 后端由层类型决定 |
| [MoE 层](/moe-layer-operators-selection-and-integration.html#3-确认线上用的是它) | 汇总表<br/>`Using … MoE backend out of potential backends`（debug）<br/>告警 `Using default MoE config. …` | `quant_method.moe_kernel` |
| [all-reduce](/communication-operators-all-reduce-and-overlap.html#2-确认线上用的是哪个) | `Using […] all-reduce backends (in dispatch order) …`，只列候选 | 无，拿消息大小去对 |
| [采样](/sampling-operators.html#2-确认走了哪条路) | `Using FlashInfer for top-p & top-k sampling.` 或回退告警 | 无，看这批请求的参数 |
| [融合优化器](/fused-optimizer-operators.html#十测试与验收) | 无 | `param_groups` 里的 `fused`、`foreach` |
| [FP8 训练](/low-precision-training-operators.html#2-验收清单) | 无 | `fp8_meta["recipe"]`，转出来的张量类型 |

表：各类算子确认实际实现的办法（vLLM v0.35.0；后两行对着 PyTorch v2.14.0 与 Transformer Engine v2.22.0）

**说明**：

- **`Using …` 这类日志同样的内容只打一次**，不说是哪一层。同一个模型里，形状不同的层可能选到不同的 kernel，要逐层读对象；
- **没看到 `Skipping provider`，不等于选中了它**：可能排在前面的已经接下了；
- RMSNorm 能用的全部手段见[附录](#1-rmsnorm-这条路径上的全部定位手段)。

## 九、按症状查

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：排障的顺序：先看起没起来，再确认是谁，最后按症状查
flowchart TB
    S{"进程起来了吗"}
    A["<b>症状一：起不来</b><br/>• 看报错类型"]
    W["<b>确认实际跑的是谁</b><br/>• 日志、对象、时间线"]
    Q{"是想要的那个吗"}
    B["<b>症状二：选错或悄悄回退</b><br/>• 查候选表和它接不接"]
    C["<b>症状三：数值不对</b><br/>• 先看差多少，再做隔离实验"]
    D["<b>症状四：变慢</b><br/>• 回退、融合没发生、反复重编"]
    S -- "没有" --> A
    S -- "起来了" --> W
    W --> Q
    Q -- "不是" --> B
    Q -- "是，但算错" --> C
    Q -- "是，但慢" --> D
```

第 1 到 4 节是推理服务的四类症状，第 5 节把一个案例从头查到尾，第 6 节是训练特有的一类。

### 1. 症状一：进程起不来

| 报错 | 原因 | 怎样修 |
|---|---|---|
| `ImportError`，导入 `vllm._C_stable_libtorch` 时 | 编译好的扩展和这台机器的 PyTorch、CUDA 对不上 | 装匹配的安装包，或重新构建 |
| `ValueError`：`… does not match native schema …` | 新实现的函数签名和参考实现不一样 | 改成一字不差 |
| `AssertionError`：`All providers in priority must be registered implementations.` | 候选表里写了没登记的名字 | 改拼写，或确认登记它的包装上了 |
| `ValueError`：`Op priority for … specified via both …` | 同一张表在两个参数里都写了 | 只留一处 |

表：和算子有关的四种启动报错（vLLM v0.35.0）

别的算子也会在启动时报错。线性层、attention 的消息里直接列着每个候选不行的理由，按理由改。

### 2. 症状二：选错了，或者悄悄回退

按可能性从大到小：

1. **本来就没开编译，或者本来就开着**。两边默认跑的不是同一个 kernel，先对照第二章的表；
2. **候选表里没有它**。被去掉了，或者被 `native` 截掉了，见第三章第 3 节；
3. **它不接这组参数**，例如 `weight` 是 fp32。改实现让它支持，或者接受回退；
4. **只改了一张候选表**。`rms_norm` 和 `fused_add_rms_norm` 要各写一行；
5. **`custom_ops` 里的名字拼错了**。不报错，只有一条告警 `Op '…' … has no effect`；
6. **登记得太晚**。告警是 `registering new impl … while priority is set`。

### 3. 症状三：数值不对

先看差多少：

![同一输入下两种差别与容忍度的比较](/img/in-post/operator-runtime-and-troubleshooting-tolerance.svg)

差在允许范围内，是舍入次序不同，不用修。要求每次都一模一样，就固定实现和运行方式，或者打开批不变。

超出了，就做隔离实验。**从哪一步做起，看现在是哪种运行方式**：

![两种运行方式各自的隔离实验与每种结果指向哪里](/img/in-post/operator-runtime-and-troubleshooting-isolate.svg)

#### 3.1 默认，开着编译

候选表本来就只有 `native`，再写一遍等于没改，所以不从换实现做起。

```bash
# 第一步：只关 CUDA Graph，编译照旧
vllm serve <模型> -cc.cudagraph_mode=none

# 第二步：再关编译。它会把候选表换成 vllm_c, native，把 custom_ops 换成 all，都要写死
vllm serve <模型> --enforce-eager -cc.custom_ops '["none"]' \
    --ir-op-priority.rms_norm=native --ir-op-priority.fused_add_rms_norm=native
```

第二步恢复正常，问题就在编译这一侧。接着缩小：

- 设 `VLLM_DISABLE_COMPILE_CACHE=1` 重编一次。好了，是旧的编译缓存；
- 逐个关掉打开着的融合 pass，例如 `-cc.pass_config.fuse_norm_quant=False`。关掉哪个好了，就查哪个；
- 都不是，查 Fake 实现推的形状和类型，以及日志里有没有 `Failed to lower vLLM IR ops`。

如果部署者自己改过候选表，让开编译时也用手写 kernel，那么先把表改回 `native`，再做上面两步。

#### 3.2 本来就是 `--enforce-eager`

没有编译，也没有 CUDA Graph，只有实现可换：

```bash
vllm serve <模型> --enforce-eager \
    --ir-op-priority.rms_norm=native --ir-op-priority.fused_add_rms_norm=native
```

恢复正常，就拿同一份输入，把 `vllm_c` 和 `native` 单独各跑一次来比。没有恢复，查输入、权重和别的算子。

#### 3.3 查到以后修哪里

| 查到的情形 | 修哪里 |
|---|---|
| 某个实现单独比也超差 | 修 kernel。不要为了过测试放宽允许差 |
| 只在开编译时错 | 出错的那个融合 pass、Fake 实现，或者删掉旧的编译缓存 |
| 只在用 CUDA Graph 时错 | 找录制后换了地址的张量，和按这一步的值走的 Python 分支 |
| 单独跑和拼批跑不同，但差得很小 | 不是算错，要消除就打开批不变 |

表：数值问题查到后修哪里

最后把出错的输入加进测试，写法见[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#2-每个实现与参考实现比)。

### 4. 症状四：变慢

| 现象 | 多半是 | 怎样确认 |
|---|---|---|
| 不开编译，RMSNorm 明显变慢 | 回退到 `native`，1 个 kernel 变 8 个或 11 个 | 日志有 `Skipping provider vllm_c`；时间线。[下一节](#5-完整案例自己移植的模型不开编译时特别慢)走一遍 |
| 开编译，改用手写 kernel 后整体变慢 | 融合断开（第六章） | 比较前后的 kernel 个数 |
| 开编译，融合 pass 没生效 | 开关没开；epsilon 不是 1e-5 或 1e-6；模型代码里已经融过 | `fusion pass matches: {…}` |
| 每次启动都重新编译 | 缓存目录名每次都变 | 比较两个目录里的 `cache_key_factors.json` |
| 加了 `--enforce-eager`，头几个请求特别慢 | 它把预热也关了，首次编译落到请求里 | 改用 `-cc.mode=none -cc.cudagraph_mode=none` |
| 自己加的手写算子比预期慢 | 忘了登记，每次多拷贝一份（第六章） | 时间线里多出来的拷贝 |

表：与算子有关的六种变慢

MoE 层变慢，先看有没有 `Using default MoE config` 那条告警（[《MoE 层（下）》](/moe-layer-operators-selection-and-integration.html#五每步按-token-数定分块参数)）。

### 5. 完整案例：自己移植的模型，不开编译时特别慢

这个案例按源码推出来：日志格式照抄源码，kernel 个数用脚本在 CPU 上数，没有在 GPU 上测过耗时。

**症状**。有人把一个和 Llama 3 8B 同结构的模型移植进 vLLM。为了方便调试，用 `--enforce-eager` 启动，decode 比官方的 Llama 慢得多，输出是对的。去掉 `--enforce-eager`，两边差不多快。

**第一步，确认跑的是谁**。启动日志里的候选表没有问题，`vllm_c` 排在第一：

```text title="默认日志（节选，按源码的格式写出）"
Final IR op priority after setting platform defaults: … rms_norm=['vllm_c', 'native'] … fused_add_rms_norm=['vllm_c', 'native'] …
```

再看层对象，`_forward_method` 是 `forward_cuda`，也没有问题。所以四个选择点里，① 正常，③ 的表也正常，剩下的可能是：排在第一的不接这组参数。

**第二步，看它为什么不接**。打开 debug 日志，每次调用都有一行：

```text title="debug 日志（按源码的格式写出，参数省略）"
Skipping provider vllm_c because it does not support fused_add_rms_norm with args=(…) kwargs={}
```

`vllm_c` 的条件只有两条：

```python title="vllm/kernels/vllm_c.py：vllm_c 能不能做（v0.35.0）"
rms_no_var_size = lambda x, weight, epsilon, variance_size=None: (
    variance_size is None and (weight is None or weight.dtype == x.dtype)
)
```

日志的参数里写着各个张量的类型：`x` 是 bf16，`weight` 是 fp32。违反的是第二条，就是第三章的调用二。

**第三步，在时间线上核对**。没有 `rms_norm_kernel`，每个归一化的位置是一串小 kernel。每步多出多少，数一遍参考实现的算子就知道：

```text title="eager_norm_case.py 的输出（PyTorch 2.2.2，CPU，省略算子名）"
weight 是 bfloat16：vllm_c 接，选中 vllm_c，每步 65 个 kernel
  native 的 rms_norm 8 个 [...]
  native 的 fused_add_rms_norm 11 个 [...]
weight 是 float32：vllm_c 不接，选中 native，每步 712 个 kernel
```

712 = 1 × 8 + 64 × 11。decode 时每个 kernel 只跑一两微秒，时间主要花在 CPU 逐个发命令上，所以整体变慢。

**第四步，找到来源**。模型代码里，每一处构造归一化都指定了类型，例如：

```python title="出问题的一行与改法"
self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, dtype=torch.float32)  # 原来
self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)                       # 改成跟随模型
```

这样写不算错，vLLM 自带的 MuseGlimmer 模型最后一个归一化就指定了 fp32。它只是让手写 kernel 接不了。

**为什么开编译就不慢**：开编译时本来就选 `native`，类型不同也接，再由编译器融合成一个 kernel。

**怎样修，怎样确认**：

- 不需要 fp32 的权重：去掉 `dtype`，重启后 `Skipping provider vllm_c` 不再出现，时间线上又是一个 `rms_norm_kernel`；
- 需要：开着编译用，或者给手写 kernel 加上对这种组合的支持。

### 6. 训练侧：不报错，但梯度错

训练多一类症状：程序不报错，损失也在降，只是降得慢，或者结果重现不了。原因往往是某样东西该一致却不一致：

| 现象 | 多半是 | 怎样确认 | 怎样修 |
|---|---|---|---|
| 开重计算后损失变差，关掉就好 | 两遍前向不一样：随机数没恢复，或 FP8 的 scale 已经更新 | 同一个种子，开、关各跑一步，比梯度 | 从默认发生器取随机数；FP8 用 `te.checkpoint`（[《带反向的算子》](/operators-with-backward.html#2-有随机数时要先恢复)、[《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html#2-重计算第二遍前向要用第一遍的状态)） |
| 从 checkpoint 恢复后损失跳一下 | 状态没存或没读回：优化器的 `m`、`v`，FP8 的 scale 和历史 | 存、读、再走一步，和不中断的比 | 把状态放进 `state_dict`（[《融合优化器》](/fused-optimizer-operators.html#1-存进-checkpoint)、[《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html#1-要进-checkpoint)） |
| 同样的输入跑两次，梯度最后几位不同 | 反向里用原子加，先后不定 | 同一输入算两遍反向，逐位比 | 分两步加（[《带反向的算子》](/operators-with-backward.html#3-分两步加每次结果都一样)）；只是最后几位不同，也可以接受 |
| 损失一直降得慢，换任何设置都一样 | 自己写的反向公式漏了一项 | 用 float64 跑 `gradcheck` | 改公式（[《带反向的算子》](/operators-with-backward.html#4-用-gradcheck-查公式)） |
| 自己写的优化器录进 CUDA Graph 后，更新量不对 | 步数由 Python 计数，回放时停住 | 看 `state["step"]` 有没有涨 | 步数放进 GPU 上的张量。PyTorch 自带的没设 `capturable=True` 会直接报错（[《融合优化器》](/fused-optimizer-operators.html#3-cuda-graph-要-capturable)） |

表：训练侧五种不报错的问题

顺序和推理一样，每次只改一样：先关重计算，再把 FP8 换回 bf16，再把优化器换成最普通的循环（`fused=False, foreach=False`），最后把自己写的反向换成自动求导。每一步都比**同一批数据、同一个种子**下的梯度，不要比损失曲线：曲线要跑很久才分得开，还混着随机波动。

## 十、本文小结

- **什么时候选**：不开编译，每次调用都选一遍实现；开了编译，编译时选一次，之后只跑编译好的 kernel。同一块 H100 上，两种方式默认跑的不是同一个 kernel。
- **选到谁**：RMSNorm 有四个选择点，最容易出意外的是候选表：`rms_norm` 和 `fused_add_rms_norm` 各有一张，每步 65 次调用里 64 次用后一张。手写 kernel 不接这组参数时，会悄悄换成 `native`；表里多写一个 `native`，后面的就全被截掉。
- **编译器的两个要求**：能看进去，又能整体替换。vLLM 把节点留到最后，先找能融合的，剩下的再换成选中的实现。
- **融合 pass**：补编译器做不到的三类，一边是手写 kernel、通信或 KV cache。普通部署默认一个都不开。
- **手写 kernel 的代价**：融合断开，要写 Fake 实现，忘了登记会多拷贝，换实现要重编。
- **CUDA Graph**：存的是一串启动命令和地址，不是代码。纯 decode 整步录，含 prefill 只录 attention 之间的段，超过 512 个 token 不录。切口挡住跨过 attention 的融合。
- **排障**：先看起没起来，再确认实际跑的是谁，然后才按数值、性能去查。数值的隔离实验从现在的运行方式出发：开着编译先关 CUDA Graph，再关编译；不开编译只换实现。
- **训练**：多一类「不报错但梯度错」，查重计算的两遍、checkpoint 里的状态、反向的加法次序。

**落地顺序**：

1. 看默认日志里的后端汇总表；不够再带 `VLLM_LOGGING_LEVEL=DEBUG` 启动一次，存下日志；
2. 照第八章的表，找到出问题的算子选中了谁；
3. 是想要的那个，再看是数值问题还是性能问题；
4. 做实验一次只改一个开关，最后用时间线核对。

**配套代码**：[`operator-development/runtime-and-selection/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/runtime-and-selection)，`runtime_steps.py` 照 vLLM 的规则写了最小版本：装候选表、三次调用各选到谁、缓存目录名、补齐档位、两种实现差多少、时间线里的 8 个原语；`layer_backends.py` 打印第八章的汇总表，要有一份 vLLM 源码；`eager_norm_case.py` 是第九章的案例，数出每步 65 个和 712 个 kernel。只要 PyTorch，笔记本 CPU 上就能跑。文中关于 GPU 和真实服务的部分只读了源码，没有在 GPU 上运行。

## 十一、自测

1. H100 上不开编译，部署者写了 `--ir-op-priority.rms_norm=native,vllm_c`。每步 65 次归一化跑的是谁？

   <details markdown="1"><summary>答案</summary>
   第 0 层的第一次用 `native`：它什么都接，排在第一就把后面的截掉了，这一次变成 8 个 kernel。其余 64 次是另一个算子 `fused_add_rms_norm`，表没改，仍用手写 kernel。启动时还会多一条弃用告警。
   </details>

2. 开编译的服务，想知道 RMSNorm 用的是谁，为什么日志里找不到 `Skipping provider`？该看哪里？

   <details markdown="1"><summary>答案</summary>
   那条日志只在运行时选实现才打印，开编译时选择发生在编译时。看 debug 日志的 `Selected implementations`。用了编译缓存的启动连这条也没有，设 `VLLM_DISABLE_COMPILE_CACHE=1` 重编一次，或者看时间线。
   </details>

3. 开编译时，把候选表改成 `vllm_c` 排第一，会发生什么？

   <details markdown="1"><summary>答案</summary>
   缓存目录名变了，重新编译一次。图里换进一个看不进去的调用，前后的运算不能和它融合，整体可能更慢。FP8 模型还会因此打开 RMSNorm + 量化的融合 pass，它匹配上时又会合成一个手写 kernel。
   </details>

4. 一个 provider 想规定「输入里有大于 100 的数就不接」。能这样写吗？

   <details markdown="1"><summary>答案</summary>
   不能。编译时手里只有 Fake 张量，没有数值，答不了这个问题。而且编译时选好的实现要用于之后所有输入，不能按某一次的数值来定。接不接只能看形状、类型。
   </details>

5. 换了实现，bf16 输出里一个数从 1.859375 变成 1.8671875。要修吗？

   <details markdown="1"><summary>答案</summary>
   不用。差 0.0078，允许差是 0.001 + 0.016 × 1.86 ≈ 0.031。这是舍入次序不同。
   </details>

6. 某模型的 `rms_norm_eps` 是 1e-8，打开了 `RMSNormQuantFusionPass`，却一处都没匹配上。为什么？

   <details markdown="1"><summary>答案</summary>
   epsilon 是比对时的常量，只登记了 1e-5 和 1e-6。要给它补一个 1e-8 的登记。
   </details>

7. H100 默认配置，一批 600 个 token（混着 prefill），一批 64 个请求的纯 decode，各用哪种 CUDA Graph？

   <details markdown="1"><summary>答案</summary>
   600 超过上限 512，不用，kernel 逐个发。64 正好是一档，用整步录好的 FULL，不用补齐。
   </details>

8. 只在开编译时结果不对，关掉 CUDA Graph 也不对，`--enforce-eager` 就对了。接着查什么？

   <details markdown="1"><summary>答案</summary>
   不是录制的问题，查编译这一侧：融合、替换、Fake 实现，还有是不是用了旧的编译缓存。注意 `--enforce-eager` 也换了候选表和 `custom_ops`，要写死再比一次，排除「其实是换了实现」。
   </details>

9. 一个算子的 Python 代码里写着「这一步的请求数大于 32 就走另一支」，录进 CUDA Graph 以后会怎样？

   <details markdown="1"><summary>答案</summary>
   图里只有录制时走的那一支。每个档位各录一张，请求数按补齐后的档位算，所以 50 个请求用的是按 56 录的图，走大于 32 的一支，和不录时一致。换成按别的量判断，比如这一步最长的序列，回放时就永远停在录制时的选择，而且不报错。
   </details>

10. 训练时打开重计算，损失比不开时差，没有任何报错。第一步做什么？

    <details markdown="1"><summary>答案</summary>
    固定种子和同一批数据，开、关重计算各跑一步，比梯度。不同，就找两遍前向里不一致的东西：随机数是不是从会被恢复的发生器取的，FP8 的 scale 是不是在两遍之间更新过，有没有「只该发生一次」的动作。
    </details>

## 十二、附录

查资料时用，顺着读可以跳过。

### 1. RMSNorm 这条路径上的全部定位手段

| 手段 | 写法 | 看到什么 | 出处（vLLM v0.35.0） |
|---|---|---|---|
| 默认日志 | 不用加参数 | 合并后的优先级表：`Final IR op priority after setting platform defaults: …`<br/>编译缓存目录：`Using cache directory: … for vLLM's torch.compile`<br/>缓存是否命中：`Directly load the compiled graph(s) for compile range … from the cache` | `KernelConfig.set_platform_defaults`<br/>`VllmBackend.__call__`<br/>`CompilerManager.compile` |
| 打开 debug 日志 | `VLLM_LOGGING_LEVEL=DEBUG vllm serve ...` | CustomOp 的启用情况：`enabled custom ops: …`、`disabled custom ops: …`<br/>装表结果：`Priority for vllm.ir.rms_norm set to […]`<br/>不开编译时每次被跳过的 provider：`Skipping provider … because it does not support …`<br/>开编译时每个算子各选中几次：`Selected implementations: …` | `CompilationConfig.custom_op_log_check`<br/>`IrOp.set_default`<br/>`IrOp.dispatch`<br/>`VllmIRLoweringPass.__call__` |
| 读对象 | 在调试器或 `LLM.apply_model` 里读 | `RMSNorm` 实例的 `_forward_method`<br/>`ir.ops.rms_norm.get_priority()`<br/>lowering pass 的 `selected_impls`：本轮编译里每个图节点选中的 provider，这是 pass 的内部记录，不是服务接口 | `CustomOp.__init__`<br/>`IrOp.get_priority`<br/>`VllmIRLoweringPass.lower_matched_op` |
| 读编译缓存目录 | 打开日志里的那个目录 | `computation_graph.py`：Dynamo 记下并切好段的图，这一行是 `vllm_ir` 节点还是别的调用，在这里看得到<br/>`cache_key_factors.json`：这个缓存目录对应的全部因素 | `VllmBackend.__call__` |
| 导出每个 pass 前后的图 | `-cc.debug_dump_path=<目录>`，或环境变量 `VLLM_DEBUG_DUMP_PATH` | 各个 pass 改写前后的图<br/>每个融合 pass 注册的模式：`patterns.<pass 名>.<序号>.py` | `VllmInductorPass.dump_graph`<br/>`VllmPatternMatcherPass.dump_patterns` |
| 改优先级表（已弃用） | `--ir-op-priority.rms_norm=native`<br/>`--ir-op-priority.fused_add_rms_norm=native` | 两个算子都只用参考实现，要各写一行 | `docs/design/vllm_ir.md` 的 Command Line Configuration 一节 |
| 单关 CUDA Graph | `-cc.cudagraph_mode=none` | 编译照常，不录不放 CUDA Graph | `CompilationConfig.cudagraph_mode` |
| 切到 eager | `--enforce-eager` | 同时关闭编译和 CUDA Graph；候选表变成 `vllm_c, native`，`custom_ops` 变成 `all`；IR 选择回到每次调用；未开容错时还关掉 JIT kernel 预热 | `VllmConfig.__post_init__` |

Table: 排查 RMSNorm 这条路径时用到的手段

`-cc` 是 `--compilation-config` 的简写。

### 2. `custom_ops` 怎样写

一个列表：先写 `all` 或 `none` 打底，再写 `+名字`、`-名字`。

- `["all"]`：不开编译时的默认，全部用平台专门的方法；
- `["none"]`：开编译时的默认，全部不用；
- `["none", "+quant_fp8"]`：只打开手写的 FP8 量化；
- `["all", "-rms_norm"]`：除 RMSNorm 外都打开。

FP8 模型的权重如果是每块一个 scale，vLLM 会自动加上 `+quant_fp8`。

### 3. 18 个融合 pass

| 融合对象 | pass 类 | `PassConfig` 开关 | 平台 |
|---|---|---|---|
| RMSNorm + 量化 | `RMSNormQuantFusionPass`<br/>`RocmAiterRMSNormQuantFusionPass` | `fuse_norm_quant` | CUDA、ROCm、XPU<br/>ROCm（AITER） |
| 激活 + 量化 | `ActivationQuantFusionPass`<br/>`RocmAiterSiluMulFp8GroupQuantFusionPass` | `fuse_act_quant` | CUDA、ROCm、XPU<br/>ROCm（AITER） |
| attention + 量化 | `AttnQuantFusionPass`<br/>`MLAAttnQuantFusionPass` | `fuse_attn_quant` | CUDA、ROCm |
| all-reduce + RMSNorm | `AllReduceFusionPass`<br/>`RocmAiterAllReduceFusionPass` | `fuse_allreduce_rms` | CUDA（FlashInfer）<br/>ROCm（AITER） |
| QK-Norm、RoPE、KV 写入 | `QKNormRoPEFusionPass`<br/>`QkNormRopeKvCacheFusionPass`<br/>`RopeKVCacheFusionPass`<br/>`MLARoPEKVCacheCatFusionPass` | `enable_qk_norm_rope_fusion`<br/>`fuse_qk_norm_rope_kvcache`<br/>`fuse_rope_kvcache`<br/>`fuse_rope_kvcache_cat_mla` | CUDA、ROCm、XPU<br/>ROCm<br/>ROCm<br/>CUDA、ROCm |
| 其他归一化变形 | `AddRMSNormFusionPass`<br/>`RMSNormReshapeFusionPass`<br/>`RocmAiterTritonAddRMSNormPadFusionPass`<br/>`MLADualRMSNormFusionPass` | Transformers 建模后端的规范化<br/>同上<br/>`fuse_act_padding`<br/>`fuse_mla_dual_rms_norm` | CUDA、ROCm、XPU<br/>CUDA、ROCm、XPU<br/>ROCm<br/>ROCm |
| 只给一个模型用的 | `MuseSandwichNormFusionPass`<br/>`MuseGlimmerQkRopeCacheFusionPass` | 没有开关：ROCm、AITER 可用、模型是 MuseGlimmer 时打开；前一个另要 gfx950 和 bf16 | ROCm（AITER） |

Table: vllm/compilation/passes/fusion/ 下的 18 个 pass 类（v0.35.0）

### 4. 各个 pass 的先后

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM 的自定义 pass 在 Inductor 编译流程中的位置（vLLM v0.35.0）
flowchart TB
    D["<b>Dynamo 追踪出的 FX 图</b><br/>• vllm_ir.fused_add_rms_norm.maybe_inplace 等节点"]
    P0["<b>VllmIRInplaceFunctionalizationPass（pre-grad）</b><br/>• maybe_inplace 换回默认重载，图变成函数式"]
    P1["<b>按 PassConfig 开关依次跑的融合 pass</b><br/>• NoOpEliminationPass、all-reduce 融合<br/>• RMSNorm + 量化、激活 + 量化、RoPE、attention + 量化"]
    P2["<b>PostCleanupPass</b><br/>• 清掉融合留下的死节点"]
    P3["<b>VllmIRLoweringPass</b><br/>• 剩下的 vllm_ir 节点按优先级换成选中实现的函数体"]
    P4["<b>NoOpEliminationPass、UnsafeCloneEliminationPass、PostCleanupPass</b><br/>• 去掉 lowering 带进来的多余 reshape、clone 与死节点"]
    P5["<b>FixFunctionalizationPass</b><br/>• auto_functionalized 节点还原成原地调用，省拷贝"]
    I["<b>Inductor 调度与代码生成</b><br/>• 合并逐元素与规约节点，生成 Triton kernel"]
    D --> P0
    P0 -- "AOTAutograd 之后" --> P1
    P1 --> P2
    P2 --> P3
    P3 --> P4
    P4 --> P5
    P5 --> I
```

**说明**：

- 第一步在 AOTAutograd 之前，把「允许改写输入」的调用换成普通调用；最后一步再把省下的拷贝还回来；
- 某个 pass 在这个 token 数区间不生效时，日志里有 `Skipping <pass> with compile range …`。

### 5. 编译缓存的键

| 缓存 | 键由什么组成 | 和 IR 算子有关的部分 |
|---|---|---|
| vLLM 的编译缓存目录：`~/.cache/vllm/torch_compile_cache/<键>/rank_<rank>_<dp_rank>/` | 四组因素合起来算一个哈希，取 SHA-256 的前 10 位当目录名：<br/>`env`：`vllm/envs.py` 登记的环境变量（`envs.compile_factors()`）<br/>`config`：`VllmConfig.compile_factors()`<br/>`compiler`：编译器这一侧的因素，Inductor 后端给的是系统信息、PyTorch 自身的键等（`get_inductor_factors`）<br/>`code`：Dynamo 追踪过的源文件内容 | `config` 里包含 `IrOpPriorityConfig.compile_factors()`：各 IR 算子的优先级表，加上表里每个 provider 的 `uuid()` |
| Inductor 对每段图的编译缓存 | 图本身、Inductor 配置，以及挂进来的自定义 pass 的 `uuid()` | `PostGradPassManager.uuid()` 拼上 `PassConfig`、编译区间和每个 pass 的 `uuid()`；`VllmIRLoweringPass.uuid()` 又拼上各 IR 算子的优先级表和表里每个 provider 的 `uuid()` |

Table: 两层编译缓存的键（vLLM v0.35.0，`vllm/compilation/backends.py`、`vllm/compilation/passes/pass_manager.py`）

一个实现的 `uuid()` 是它所在源文件内容的哈希，所以改一行注释也会让缓存作废。

[^q0]: 不开编译时六站：`RMSNorm` 这个 `CustomOp` 用构造时选好的 `forward_cuda`；检查批不变开关，没开就调 `forward_native`；进入 IR 算子 `ir.ops.rms_norm`；沿候选表 `vllm_c, native` 从前往后问，选出 `vllm_c`；调用 `torch.ops._C.rms_norm`，经 PyTorch 的 Dispatcher 按 CUDA 找到函数；启动 `layernorm_kernels.cu` 里的 kernel。除了第一站在构造时选，其余每次调用都走一遍。开编译时，这一行在图里是一个 `rms_norm` 节点，编译时用同样的办法选一次，默认选 `native`，换成一串原语，再由 Inductor 融合成一个 Triton kernel，之后每步直接跑。详见[第二章](#二一次调用经过哪几站)、[第三章](#三谁在选选到了谁)。

[^q1]: vLLM 把 RMSNorm 登记成一个编译器不拆开的节点（`CompositeExplicitAutograd`），一直留到自己的 pass：先由融合 pass 整体去找，和手写量化、通信、KV cache 写入这些编译器融不了的搭档一起换成手写的融合 kernel；没有搭档的，再换成候选表选中的实现，默认是一串原语，交给编译器融合。换成手写 kernel，融合就在它两头断开。CUDA Graph 默认要在 attention 处分段录，图在编译之前就切开，所以 RoPE 与 KV 写入、attention 与量化这两种跨过切口的融合默认做不了。详见[第四章](#四编译器要什么)到[第七章](#七与-cuda-graph-的配合)。

[^q2]: 先看进程起没起来，起不来就看报错类型。起来了，先确认出问题的算子实际跑的是谁：看默认日志里的后端汇总表，再带 `VLLM_LOGGING_LEVEL=DEBUG` 看理由，构造时选的读层对象，每步才选的对照判断条件，最后用时间线核对。不是想要的那个，查候选表和它接不接这组参数。是想要的那个：数值不对，先看差多少，超出允许范围再做隔离实验：开着编译的，依次关 CUDA Graph、关编译并把候选表写死成 `native`；本来不开编译的，把两张候选表换成 `native`，看哪一步恢复；变慢，查回退、融合没发生、反复重编。训练不报错但梯度错，查重计算的两遍、checkpoint 里的状态、反向的加法次序。详见[第八章](#八确认实际跑的是谁)、[第九章](#九按症状查)。
