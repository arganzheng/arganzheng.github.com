---
layout: post
series: operator-development
title: "算子开发（14）：算子的运行与排障"
subtitle: "Operators at Runtime: Selection, the Compiler Interface and Troubleshooting by Symptom"
date: 2026-09-15 08:00:00 +0800
updated: 2026-12-29
tags: [Operator, Kernel, PyTorch, vLLM, Dispatcher, Debugging, AI-Infra]
catalog: true
---

> **更新 @2026-12-19**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。

前面各篇讲一个算子怎样写、怎样接进引擎。这一篇讲接进去以后：模型里的一行调用，每一步到底跑了哪个 kernel？结果不对、变慢了，先查哪里？

全文跟着这一行走。它是 Llama 解码层里的第一个归一化：

```python title="vllm/model_executor/models/llama.py：LlamaDecoderLayer.forward 的第一层归一化（v0.35.0）"
hidden_states = self.input_layernorm(hidden_states)
```

选它做例子，是因为 RMSNorm 经过的层最多，看懂它，别的算子只会更简单。场景是 Llama 3 8B 在一块 H100 上做 decode。

本文的核心问题是：

> **这一行从模型代码到 GPU 上的 kernel，依次经过哪几站，谁在什么时候决定用哪个实现？[^q0] 开了编译以后，vLLM 怎样让这个算子既能被编译器融合、又能被换成手写 kernel，CUDA Graph 又在哪里挡住融合？[^q1] 线上结果不对或者变慢了，按什么顺序查？[^q2]**

> **不开编译，每次调用都选一遍实现；开了编译，编译时选一次，之后只跑编译好的 kernel。出了问题，先弄清实际跑的是谁，再查它算得对不对、快不快。**

手头正有故障要查的，直接看[第八章](#八确认实际跑的是谁)和[第九章](#九按症状查)。

> [!NOTE] 背景：本文用到的几个词
>
> - **provider**：vLLM 日志里对「一个实现」的叫法。RMSNorm 有 `native`（参考实现，一串 PyTorch 原语）、`vllm_c`（手写 CUDA kernel）、`oink`、`aiter`；
> - **候选表**：同一个算子的几个实现排成一队，从前往后问，取第一个接得了的。源码里叫 priority（优先级表）；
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
        C6["<b>手写 kernel 的代价（第六章）</b><br/>• 融合断开<br/>• 多出来的拷贝"]
        C7["<b>CUDA Graph（第七章）</b><br/>• 三种用法<br/>• 切口挡住融合"]
        C4 -- "先融合，再替换" --> C5
        C5 -- "换进来的是手写 kernel" --> C6
        C6 -- "还要能被录制" --> C7
    end
    C8["<b>确认实际跑的是谁（第八章）</b><br/>• 看日志、读对象、录时间线"]
    C9["<b>按症状查（第九章）</b><br/>• 起不来、选错、数值不对、变慢"]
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
- **排障**：四类症状各查什么、修哪里（[第九章](#九按症状查)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一次调用经过哪几站 | 两种运行方式<br/>同一行代码的两条路径<br/>什么时候选 |
| 三 | 谁在选、选到了谁 | 四个选择点<br/>沿候选表问<br/>候选表怎样来<br/>别的算子 |
| 四 | 编译器要什么 | 两个相反的要求<br/>换成选中的实现<br/>Fake 张量<br/>编译缓存 |
| 五 | vLLM 自己的融合 pass | 补哪三类<br/>先融合再替换<br/>怎样认出一段计算<br/>默认打开哪些<br/>写进模型代码的融合<br/>确认生效 |
| 六 | 手写 kernel 在编译里的代价 | 融合断开<br/>多出来的拷贝<br/>值得付的时候 |
| 七 | 与 CUDA Graph 的配合 | 三种用法<br/>补齐到档位<br/>切口挡住融合<br/>能被录制的条件 |
| 八 | 确认实际跑的是谁 | 时间线<br/>日志与对象 |
| 九 | 按症状查 | 起不来<br/>选错或回退<br/>数值不对<br/>变慢 |
| 十 | 本文小结 |  |
| 十一 | 自测 | 8 道题 |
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
    subgraph EAGER["不开编译（--enforce-eager）"]
        direction TB
        E1["<b>CustomOp.dispatch_forward</b><br/>• custom_ops = all，选中 forward_cuda<br/>• 检查批不变模式"]
        E2["<b>ir.ops.rms_norm</b><br/>• torch wrap 关闭，直接 _inner_call"]
        E3["<b>按优先级表选实现</b><br/>• 优先级表 vllm_c, native<br/>• 选中 vllm_c"]
        E4["<b>torch.ops._C.rms_norm</b><br/>• PyTorch Dispatcher 按 CUDA 键查表"]
        E5["<b>CUDA kernel</b><br/>• layernorm_kernels.cu"]
        E1 -- "调用 forward_native" --> E2
        E2 -- "选实现" --> E3
        E3 -- "provider 函数体" --> E4
        E4 -- "启动" --> E5
    end
    subgraph COMPILE["开编译（Inductor + VLLM_COMPILE，默认）"]
        direction TB
        G1["<b>CustomOp.dispatch_forward</b><br/>• custom_ops = none，直接用 forward_native"]
        G2["<b>torch.ops.vllm_ir.rms_norm</b><br/>• torch wrap 打开<br/>• Dynamo 用 Fake 实现记成图节点"]
        G3["<b>VllmIRLoweringPass</b><br/>• 用 Fake 张量查同一张优先级表<br/>• 优先级表 native，选中 native"]
        G4["<b>一串 PyTorch 原语</b><br/>• 替换掉原来的节点"]
        G5["<b>Triton kernel</b><br/>• Inductor 与前后操作融合生成"]
        G1 -- "调用 ir.ops.rms_norm" --> G2
        G2 -- "编译时" --> G3
        G3 -- "追踪 native 的函数体" --> G4
        G4 -- "融合、代码生成" --> G5
    end
    M --> EAGER
    M --> COMPILE
```

**说明**：

- **跑的不是同一个 kernel**：不开编译是手写的 CUDA kernel，开编译是 Inductor 生成的 Triton kernel；
- 开编译时默认用 `native`，不是退而求其次。它是一串原语，编译器看得懂，能和前后的运算融成一个 kernel；手写的那个编译器看不进去；
- **`forward_native` 不等于 `native` 实现**。前者只是「不用平台专门方法」的入口，进去之后还要查候选表。不开编译时，它最后选中的就是手写 kernel；
- PyTorch 自己的 [Dispatcher](# "tip: PyTorch 按张量所在的设备等信息，找到算子对应实现的机制。") 到倒数第二站才出场。

一步一步看：

{% include anim.html name="anatomy-of-an-operator-dispatch-steps" title="同一行 RMSNorm 调用两次：不开编译每次都选、开编译只在编译期选一次的逐步演示" %}

### 3. 什么时候选

![两种运行方式各在什么时候选实现](/img/in-post/operator-runtime-and-troubleshooting-when-chosen.svg)

65 次的来历：32 层，每层两次，最后再加一次。

这带来一条排障时常用的结论：**开编译的服务，运行时看不到任何「选了谁」的日志**，要看编译那一刻留下的。

## 三、谁在选，选到了谁

### 1. 四个选择点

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

图里的三组参数就是上面流程图里的调用一、二、三。`variance_size` 是只用前几个数求平方均值的意思。

### 3. 候选表怎样来

平台有一张默认表，部署者可以用 `--ir-op-priority.rms_norm=...` 在前面加自己的。启动时再去掉用不了的：

![部署者写的候选表怎样变成装好的表](/img/in-post/operator-runtime-and-troubleshooting-priority-install.svg)

想要「先 `oink`、再 `vllm_c`」，只写 `oink` 就行，后面的平台会补上。

这个参数已经弃用，写了就有一条告警。它适合用来读懂现有部署、做对照实验，不适合当长期配置。

### 4. 别的算子什么时候选

- **构造时选好，之后不变**：低比特线性层、attention 后端、MoE 的后端、LoRA 的 wrapper、线性注意力与 SSM 的后端。查层对象或启动日志；
- **每步才选**：all-reduce 按消息大小，采样按请求的参数，MoE 的分块参数按 token 数。没有地方记着「上次选了谁」，只能拿当时的输入去对判断条件，或者看时间线；
- **进入上下文时选**：训练侧的 FP8 recipe。

它们都不经过候选表 ③，`--ir-op-priority` 管不到。几套选择机制的比较在[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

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

它在 debug 日志里留一行 `Selected implementations: rms_norm=native*1, …`，这就是开编译时确认「选了谁」的地方。

### 3. 编译时只有 Fake 张量

![真的张量与 Fake 张量各能回答什么](/img/in-post/operator-runtime-and-troubleshooting-fake-tensor.svg)

编译器往下推时，也要靠每个算子的 **Fake 实现**算出输出的形状和类型。两种情形：

- 用 PyTorch 原语写的参考实现，本身就能当 Fake 实现，不用另写；
- 只有 CUDA 实现的手写算子要另写一个。**写错了，不开编译一切正常，开编译才出错**。

### 4. 编译缓存

编译很慢，所以结果存在磁盘上，下次启动直接用：

![编译缓存目录名由哪几样东西决定](/img/in-post/operator-runtime-and-troubleshooting-cache-key.svg)

目录在 `~/.cache/vllm/torch_compile_cache/` 下。直接用缓存的那次启动不会重新选实现，也就没有 `Selected implementations` 那行日志。想看，就设 `VLLM_DISABLE_COMPILE_CACHE=1` 重编一次。

## 五、vLLM 自己的融合 pass

这一章换一段计算：FP8 量化的 Llama 里，加残差、RMSNorm、量化三步连在一起，来自[《算子的实现路线》](/operator-implementation-routes.html#3-例子加残差rmsnorm量化三步)。

### 1. 编译器已经会融合，为什么还要自己写

因为有三类融合编译器做不到：

| 融合的一边是 | 编译器为什么不行 | 例子 |
|---|---|---|
| 手写 kernel | 看不进去 | RMSNorm + 手写的 FP8 量化 |
| 卡间通信 | 不会把通信和计算合成一个 kernel | all-reduce + RMSNorm |
| 引擎自己的状态 | 不知道 KV cache 怎样排 | RoPE + 写 KV cache |

表：Inductor 做不到、要由 vLLM 的融合 pass 补上的三类融合

v0.35.0 一共有 18 个这样的 pass，其中 9 个只给 AMD 显卡用，清单在[附录](#3-18-个融合-pass)。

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

vLLM 最后用 `FixFunctionalizationPass` 把壳拆掉，拷贝就没了。但它只认识登记过的算子。**新加一个会改写输入的手写算子，忘了在这里登记，结果不会错，只会悄悄变慢**：Llama 每步多出 128 次拷贝。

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

decode 时一个 kernel 在 GPU 上只跑一两微秒，CPU 发一次命令的时间也差不多，GPU 常常在等 CPU。[CUDA Graph](# "tip: CUDA 的录制与回放机制：把一串 kernel 连同参数和显存地址录下来，之后一次调用整串回放。") 把一串 kernel 录下来，之后一次调用全部放出来。vLLM 按这一批的情况，用三种方式：

![三种 CUDA Graph 用法各回放哪些部分](/img/in-post/operator-runtime-and-troubleshooting-cudagraph-modes.svg)

**说明**：

- 含 prefill 的批里，每个请求的 token 数都不同，attention 的输入几乎不会重复，录了也用不上，所以只录 attention 之间的段；
- token 很多时，kernel 本身跑得久，CPU 那点时间不算什么，就不录了。H100 上的界线默认是 512 个 token；
- 混合模型里只要有一个 GDN 或 Mamba2 层，也只有纯 decode 能整步录（[《线性注意力与 SSM》](/linear-attention-and-ssm-operators.html#5-cuda-graph只有纯-decode-能整图重放)）。

前面说的 44 个默认不编译的架构用另一种办法分段：录到 attention 就停，在图外跑完它，再接着录。它们有 CUDA Graph，但没有编译器的融合，也没有第五章的融合 pass。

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
2. **启动参数不变**。所以才有上面的补齐；
3. **第一次编译要在录制之前做完**。Triton 这类首次调用才编译的 kernel，vLLM 在启动时先跑一遍预热。

几个算子为此做的安排：LoRA 的编号表预先按最大长度分配，每步只往里拷；线性注意力补出来的空请求，槽位号填一个特殊值，kernel 见了直接跳过；all-gather 与矩阵乘重叠的那个 kernel，录制时干脆不用（[《通信算子》](/communication-operators-all-reduce-and-overlap.html#4-vllm-里谁会用到)）。

## 八、确认实际跑的是谁

### 1. 最可靠的是时间线

![三种情形在 profiler 时间线上的 kernel](/img/in-post/operator-runtime-and-troubleshooting-profiler-names.svg)

用 `torch.profiler` 或 Nsight Systems 录几步就行，读法见[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html#4-时间线怎么读)。

### 2. 各类算子看哪里

先带上 `VLLM_LOGGING_LEVEL=DEBUG` 重启一次，把启动日志存下来。线性层、attention、MoE 选中了谁，默认级别看不到。

| 算子 | 看哪条日志 | 读哪个对象 |
|---|---|---|
| RMSNorm | `Final IR op priority …`<br/>`Selected implementations: …`（debug，开编译）<br/>`Skipping provider …`（debug，不开编译） | `_forward_method`<br/>`ir.ops.rms_norm.get_priority()` |
| [低比特线性层](/low-bit-linear-layer-operators.html#3-怎样确认每一层选中了哪个-kernel) | `Using … for mixed-precision linear`（debug） | 每层的 `quant_method.kernel` |
| [LoRA](/lora-operators.html#3-确认用的是哪个实现) | `Using PunicaWrapperGPU.` | 层的类型是不是 `…WithLoRA` |
| [attention 后端](/attention-backends-selection-and-integration.html#4-确认运行时选中了谁) | `Using … attention backend out of potential backends`（debug） | 打印模型，看 `backend=` |
| [线性注意力与 SSM](/linear-attention-and-ssm-operators.html#3-确认选中了哪个-kernel) | `Using … GDN prefill kernel …`<br/>`Using … Mamba SSU backend.` | 后端由层类型决定 |
| [MoE 层](/moe-layer-operators-selection-and-integration.html#3-确认线上用的是它) | `Using … MoE backend out of potential backends`（debug）<br/>告警 `Using default MoE config. …` | `quant_method.moe_kernel` |
| [all-reduce](/communication-operators-all-reduce-and-overlap.html#2-确认线上用的是哪个) | `Using […] all-reduce backends (in dispatch order) …`，只列候选 | 无，拿消息大小去对 |
| [采样](/sampling-operators.html#2-确认走了哪条路) | `Using FlashInfer for top-p & top-k sampling.` 或回退告警 | 无，看这批请求的参数 |
| [融合优化器](/fused-optimizer-operators.html#6-测试与验收) | 无 | `param_groups` 里的 `fused`、`foreach` |
| [FP8 训练](/fp8-training-operators.html#2-验收清单) | 无 | `fp8_meta["recipe"]`，转出来的张量类型 |

表：各类算子确认实际实现的办法（vLLM v0.35.0；后两行对着 PyTorch v2.14.0 与 Transformer Engine v2.22.0）

**说明**：

- **同一条日志只打一次**，不说是哪一层。同一个模型里，形状不同的层可能选到不同的 kernel，要逐层读对象；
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

### 1. 症状一：进程起不来

| 报错 | 原因 | 怎样修 |
|---|---|---|
| `ImportError`，导入 `vllm._C_stable_libtorch` 时 | 编译好的扩展和这台机器的 PyTorch、CUDA 对不上 | 装匹配的安装包，或重新构建 |
| `ValueError`：`… does not match native schema …` | 新实现的函数签名和参考实现不一样 | 改成一字不差 |
| `AssertionError`：`All providers in priority must be registered implementations.` | 候选表里写了没登记的名字 | 改拼写，或确认登记它的包装上了 |
| `ValueError`：`Op priority for … specified via both …` | 同一张表在两个参数里都写了 | 只留一处 |

表：和算子有关的四种启动报错（vLLM v0.35.0）

别的算子也会在启动时报错。线性层、attention 的消息里直接列着每个候选为什么不行，照着看就行。

### 2. 症状二：选错了，或者悄悄回退

按可能性从大到小：

1. **本来就没开编译，或者本来就开着**。两边默认跑的不是同一个 kernel，先对照第二章的表；
2. **候选表里没有它**。被去掉了，或者被 `native` 截掉了，见第三章第 3 节；
3. **它不接这组参数**，例如 `weight` 是 fp32。改实现让它支持，或者接受回退；
4. **`custom_ops` 里的名字拼错了**。不报错，只有一条告警 `Op '…' … has no effect`；
5. **登记得太晚**。告警是 `registering new impl … while priority is set`。

### 3. 症状三：数值不对

先看差多少：

![同一输入下两种差别与容忍度的比较](/img/in-post/operator-runtime-and-troubleshooting-tolerance.svg)

差在允许范围内，是舍入次序不同，不用修。要求每次都一模一样，就固定实现和运行方式，或者打开批不变。

超出了，就做隔离实验：

![四种隔离实验结果各指向哪里](/img/in-post/operator-runtime-and-troubleshooting-isolate.svg)

- 换成 `native`：`--ir-op-priority.rms_norm=native`。不开编译、或者改过候选表时才需要这一步；开编译的默认候选表本来就只有 `native`，换了等于没换，直接从下一步开始；
- 关 CUDA Graph：`-cc.cudagraph_mode=none`；
- 再关编译：`--enforce-eager`。它同时把候选表也换了，所以要把候选表写死再比。

确定是谁以后：

| 查到的情形 | 修哪里 |
|---|---|
| 某个实现单独比也超差 | 修 kernel。不要为了过测试放宽允许差 |
| 只在开编译时错 | Fake 实现推的形状、类型对不对；日志里有没有 `Failed to lower vLLM IR ops` |
| 单独跑和拼批跑不同，但差得很小 | 不是算错，要消除就打开批不变 |

表：数值问题查到后修哪里

最后把出错的输入加进测试，写法见[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#2-每个实现与参考实现比)。

### 4. 症状四：变慢

| 现象 | 多半是 | 怎样确认 |
|---|---|---|
| 不开编译，RMSNorm 明显变慢 | 回退到 `native`，1 个 kernel 变 8 个 | 日志有 `Skipping provider vllm_c`；时间线 |
| 开编译，改用手写 kernel 后整体变慢 | 融合断开（第六章） | 比较前后的 kernel 个数 |
| 开编译，融合 pass 没生效 | 开关没开；epsilon 不是 1e-5 或 1e-6；模型代码里已经融过 | `fusion pass matches: {…}` |
| 每次启动都重新编译 | 缓存目录名每次都变 | 比较两个目录里的 `cache_key_factors.json` |
| 加了 `--enforce-eager`，头几个请求特别慢 | 它把预热也关了，首次编译落到请求里 | 改用 `-cc.mode=none -cc.cudagraph_mode=none` |
| 自己加的手写算子比预期慢 | 忘了登记，每次多拷贝一份（第六章） | 时间线里多出来的拷贝 |

表：与算子有关的六种变慢

MoE 层变慢，先看有没有 `Using default MoE config` 那条告警（[《MoE 层（下）》](/moe-layer-operators-selection-and-integration.html#五每步按-token-数定分块参数)）。

## 十、本文小结

- **什么时候选**：不开编译每次调用都选；开编译只在编译时选一次。同一块 H100 上，两种方式默认跑的不是同一个 kernel。
- **选到谁**：RMSNorm 有四个选择点，最容易出意外的是候选表。手写 kernel 不接这组参数时，会悄悄换成 `native`；表里多写一个 `native`，后面的就全被截掉。
- **编译器的两个要求**：能看进去，又能整体替换。vLLM 把节点留到最后，先找能融合的，剩下的再换成选中的实现。
- **融合 pass**：补编译器做不到的三类，一边是手写 kernel、通信或 KV cache。普通部署默认一个都不开。
- **手写 kernel 的代价**：融合断开，要写 Fake 实现，忘了登记会多拷贝，换实现要重编。
- **CUDA Graph**：纯 decode 整步录，含 prefill 只录 attention 之间的段，超过 512 个 token 不录。切口挡住跨过 attention 的融合。
- **排障**：先看起没起来，再确认实际跑的是谁，然后才按数值、性能去查。

**落地顺序**：

1. 带 `VLLM_LOGGING_LEVEL=DEBUG` 启动一次，存下日志；
2. 照第八章的表，找到出问题的算子选中了谁；
3. 是想要的那个，再看是数值问题还是性能问题；
4. 做实验一次只改一个开关，最后用时间线核对。

**配套代码**：[`operator-development/runtime-and-selection/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/runtime-and-selection)，`runtime_steps.py` 照 vLLM 的规则写了最小版本：装候选表、三次调用各选到谁、缓存目录名、补齐档位、两种实现差多少、时间线里的 8 个原语。只要 PyTorch，笔记本 CPU 上就能跑。文中关于 GPU 和真实服务的部分只读了源码，没有在 GPU 上运行。

## 十一、自测

1. H100 上不开编译，部署者写了 `--ir-op-priority.rms_norm=native,vllm_c`。每步 RMSNorm 跑的是谁？

   <details markdown="1"><summary>答案</summary>
   `native`。它什么都接，排在第一就把后面的截掉了，手写 kernel 用不上，每次调用变成 8 个 kernel。启动时还会多一条弃用告警。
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
   不是录制的问题，查编译这一侧：融合、替换、Fake 实现，还有是不是用了旧的编译缓存。注意 `--enforce-eager` 也换了候选表，要把候选表写死再比一次，排除「其实是换了实现」。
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
| 改优先级表（已弃用） | `--ir-op-priority.rms_norm=native` | 强制这个算子只用参考实现 | `docs/design/vllm_ir.md` 的 Command Line Configuration 一节 |
| 单关 CUDA Graph | `-cc.cudagraph_mode=none` | 编译照常，不录不放 CUDA Graph | `CompilationConfig.cudagraph_mode` |
| 切到 eager | `--enforce-eager` | 同时关闭编译和 CUDA Graph；IR 选择回到每次调用；未开容错时还关掉 JIT kernel 预热 | `VllmConfig.__post_init__` |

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
| 只给一个模型用的 | `MuseSandwichNormFusionPass`<br/>`MuseGlimmerQkRopeCacheFusionPass` | 没有开关：ROCm、AITER 可用、模型是 MuseGlimmer 时打开 | ROCm（AITER） |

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
| vLLM 的编译缓存目录：`~/.cache/vllm/torch_compile_cache/<键>/rank_<rank>_<dp_rank>/` | 四组因素合起来算一个哈希，取前 10 位当目录名：<br/>`env`：`vllm/envs.py` 登记的环境变量（`envs.compile_factors()`）<br/>`config`：`VllmConfig.compile_factors()`<br/>`compiler`：编译器这一侧的因素，Inductor 后端给的是系统信息、PyTorch 自身的键等（`get_inductor_factors`）<br/>`code`：Dynamo 追踪过的源文件内容 | `config` 里包含 `IrOpPriorityConfig.compile_factors()`：各 IR 算子的优先级表，加上表里每个 provider 的 `uuid()` |
| Inductor 对每段图的编译缓存 | 图本身、Inductor 配置，以及挂进来的自定义 pass 的 `uuid()` | `PostGradPassManager.uuid()` 拼上 `PassConfig`、编译区间和每个 pass 的 `uuid()`；`VllmIRLoweringPass.uuid()` 又拼上各 IR 算子的优先级表和表里每个 provider 的 `uuid()` |

Table: 两层编译缓存的键（vLLM v0.35.0，`vllm/compilation/backends.py`、`vllm/compilation/passes/pass_manager.py`）

一个实现的 `uuid()` 是它所在源文件内容的哈希，所以改一行注释也会让缓存作废。

[^q0]: 不开编译时六站：`RMSNorm` 这个 `CustomOp` 用构造时选好的 `forward_cuda`；检查批不变开关，没开就调 `forward_native`；进入 IR 算子 `ir.ops.rms_norm`；沿候选表 `vllm_c, native` 从前往后问，选出 `vllm_c`；调用 `torch.ops._C.rms_norm`，经 PyTorch 的 Dispatcher 按 CUDA 找到函数；启动 `layernorm_kernels.cu` 里的 kernel。除了第一站在构造时选，其余每次调用都走一遍。开编译时，这一行在图里是一个 `rms_norm` 节点，编译时用同样的办法选一次，默认选 `native`，换成一串原语，再由 Inductor 融合成一个 Triton kernel，之后每步直接跑。详见[第二章](#二一次调用经过哪几站)、[第三章](#三谁在选选到了谁)。

[^q1]: vLLM 把 RMSNorm 登记成一个编译器不拆开的节点（`CompositeExplicitAutograd`），一直留到自己的 pass：先由融合 pass 整体去找，和手写量化、通信、KV cache 写入这些编译器融不了的搭档一起换成手写的融合 kernel；没有搭档的，再换成候选表选中的实现，默认是一串原语，交给编译器融合。换成手写 kernel，融合就在它两头断开。CUDA Graph 默认要在 attention 处分段录，图在编译之前就切开，所以 RoPE 与 KV 写入、attention 与量化这两种跨过切口的融合默认做不了。详见[第四章](#四编译器要什么)到[第七章](#七与-cuda-graph-的配合)。

[^q2]: 先看进程起没起来，起不来就看报错类型。起来了，先确认出问题的算子实际跑的是谁：带 `VLLM_LOGGING_LEVEL=DEBUG` 看日志，构造时选的读层对象，每步才选的对照判断条件，最后用时间线核对。不是想要的那个，查候选表和它接不接这组参数。是想要的那个：数值不对，先看差多少，超出允许范围再依次换 `native`（开编译时默认就是它，跳过）、关 CUDA Graph、关编译，看哪一步恢复；变慢，查回退、融合没发生、反复重编。详见[第八章](#八确认实际跑的是谁)、[第九章](#九按症状查)。
