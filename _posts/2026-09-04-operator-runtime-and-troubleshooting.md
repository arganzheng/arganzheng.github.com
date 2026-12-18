---
layout: post
series: operator-engineering
title: "算子工程（03）：算子的运行与排障"
subtitle: "Operators at Runtime: Selection, the Compiler Interface and Troubleshooting by Symptom"
date: 2026-09-04 12:00:00 +0800
tags: [Operator, Kernel, PyTorch, vLLM, Dispatcher, Debugging, AI-Infra]
catalog: true
---

[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)讲的是开发：契约、实现、测试、交付四样东西各写在哪。这一篇讲发出去以后：vLLM 进程起来，模型里那一行 RMSNorm 每一步 decode 都被调用，它怎样落到某一个实现上；结果不对或者变慢时，先查哪里。

例子还是 vLLM v0.28.0 里 Llama 解码层的第一层归一化：

```python title="vllm/model_executor/models/llama.py：LlamaDecoderLayer.forward 的第一层归一化（v0.28.0）"
hidden_states = self.input_layernorm(hidden_states)
```

场景也沿用：Llama 3 8B（`hidden_size` 4096，bf16 权重）在一块 H100 上做一步 decode，batch 里有 4 个请求，`hidden_states` 是一个 `[4, 4096]` 的 bf16 张量。读本文要用到[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)里的四个名字：

- **IR 算子**：`ir.ops.rms_norm`，模型层调用的对象，契约（参考实现）注册在它上面；
- **provider**：一个实现。`rms_norm` 有 `native`（参考实现，一串 PyTorch 原语）、`vllm_c`（手写 CUDA kernel）、`oink`、`aiter` 四个；
- **`supported`**：provider 声明这个平台能不能用，注册时算成一个布尔值；
- **`supports_args`**：provider 声明这组参数能不能用。注册时给一个函数，每次选择时求值；不给（存成 `None`）表示什么参数都接，`native` 就是这样。

> [!NOTE] 背景：decode、prefill 与 worker
>
> - **prefill 与 decode**：一个请求先把整段 prompt 一次算完（prefill，一步几百到几千个 token），之后每一步只为它生成一个 token（decode）。一个 batch 可以全是 decode，也可以混进 prefill。本文的 `[4, 4096]` 就是 4 个请求各一个 token 的 decode；第七章 CUDA Graph 按这两类 batch 选不同的模式。两者的差别见[《为什么 LLM Serving 比传统 DL 推理难？》](/why-llm-serving-is-hard.html#三prefill-与-decode两种完全不同的-gpu-workload)。
> - **worker**：一个 vLLM 服务由 API Server、EngineCoreProc 和每块 GPU 一个的 WorkerProc 组成，模型在 worker 进程里构造和执行。本文说的「worker 启动」指这个进程的初始化：装优先级表、设 torch wrap 都在这时做一次。进程划分见[《鸟瞰 vLLM：一个请求如何穿过整个推理系统？》](/vllm-request-lifecycle-overview.html#三进程视图谁在什么进程里如何交互)。

本文的核心问题是：

> **vLLM v0.28.0 里一次 RMSNorm 调用，从模型代码到 CUDA kernel 依次经过哪几站？[^q0] 线上的 RMSNorm 结果不对或者变慢了，按什么顺序查？[^q1]**

> **不开编译时，实现在每一次调用里选；开编译时，实现在编译时选一次，之后只运行编译好的 kernel。进程起不来先查报错；运行有异常，先确认实际走了哪条路径。**

## 一、总览

如果手头已有启动报错、数值异常或性能下降，可以直接从[排障](#八排障先确认选中了谁再按症状查)查起。

本文按**一次调用从进入到出问题**的顺序组织。第二章跟着模型里的这一行走完全程，不开编译和开编译各走一遍；第三章讲不开编译时的选择，四个选择点里只有优先级表是可配置的；第四到七章讲开编译这条路径：编译器怎样看见这个算子并把它换成具体实现，vLLM 自己的融合 pass 补哪些融合，手写 kernel 对编译器不透明要付什么代价，CUDA Graph 的切口怎样限制融合；第八章按四类症状讲排障，每类给出定位手段和该在哪一层修。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一次 RMSNorm 调用怎样选到实现，出问题先查哪里
flowchart TB
    C2["<b>一次调用的全过程（第二章）</b><br/>• 不开编译：CustomOp → IR 算子 → vllm_c → CUDA kernel<br/>• 开编译：IR 算子节点 → lowering pass → Inductor 融合"]
    C3["<b>选择（第三章）</b><br/>• 四个选择点<br/>• CustomOp、IR 算子、PluggableLayer 的分工<br/>• 优先级表：装表与 dispatch 循环"]
    subgraph GC["开编译这条路径（第四到七章）"]
        direction TB
        C4["<b>与编译器的接口（第四章）</b><br/>• Fake 实现、lowering pass<br/>• 融合省了什么、编译缓存键"]
        C5["<b>vLLM 的融合 pass（第五章）</b><br/>• 13 个文件、18 个 pass 类<br/>• 先融合、再 lowering"]
        C6["<b>不透明算子的代价（第六章）</b><br/>• Inductor 不融合外部调用<br/>• Fake 实现、函数化的拷贝"]
        C7["<b>与 CUDA Graph 的配合（第七章）</b><br/>• FULL_AND_PIECEWISE，在 attention 处切开<br/>• 切口也是融合的边界"]
        C4 -- "Inductor 融不了的由 vLLM 补" --> C5
        C5 -- "换进图的手写 kernel 要付什么" --> C6
        C6 -- "编译之外还要能被捕获" --> C7
    end
    C8["<b>排障（第八章）</b><br/>• 启动报错与运行异常分开查<br/>• 四类症状：起不来、选错、数值不对、变慢"]
    C2 -- "不开编译：每次调用都选" --> C3
    C3 -- "开编译：编译时选一次" --> C4
    C7 -- "哪一站出了问题" --> C8
    classDef map fill:#f5f5f5,stroke:#616161
    classDef run fill:#e3f2fd,stroke:#1565c0
    classDef comp fill:#fff3e0,stroke:#b45309
    classDef fix fill:#fce4ec,stroke:#ad1457
    class C2 map
    class C3 run
    class C4,C5,C6,C7 comp
    class C8 fix
```

**说明**：

- **一次调用的全过程**：同一行代码走两遍，不开编译时一路到 CUDA kernel，开编译时到 Inductor 生成的 Triton kernel（[第二章](#二一次调用的全过程)）。
- **选择**：这一次用哪个实现：不开编译时一次调用上有四个选择点，按策略选的只有 vLLM 的优先级表这一个；CustomOp 管函数级的层、IR 算子管单个算子、PluggableLayer 管整层（[第三章](#三选择四个选择点与一张优先级表)）。
- **开编译 ① 与编译器的接口**：编译器怎样看见它：Fake 实现、`VllmIRLoweringPass` 的替换、编译缓存键（[第四章](#四与编译器的接口)）。
- **开编译 ② vLLM 的融合 pass**：Inductor 做不到的三类融合由 vLLM 自己维护的 pass 完成，它们在 lowering 之前运行（[第五章](#五vllm-的融合-pass)）。
- **开编译 ③ 不透明算子的代价**：手写 kernel 对 Inductor 是外部调用：融合断开，还要补 Fake 实现、付函数化的拷贝（[第六章](#六不透明算子的代价)）。
- **开编译 ④ 与 CUDA Graph 的配合**：选中的 kernel 还要能被捕获；在 attention 处切开的切口也是融合的边界（[第七章](#七与-cuda-graph-的配合)）。
- **排障**：先区分启动失败和运行异常；运行异常用日志或 trace 确认实际执行路径：进程起不来、选错实现或悄悄回退、数值对不上、变慢（[第八章](#八排障先确认选中了谁再按症状查)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一次调用的全过程 | 全貌：启动时注册装表，之后分两条执行路径<br/>不开编译的路径<br/>开编译的路径<br/>两条路径的分叉点 |
| 三 | 选择 | 一次调用上的四个选择点<br/>CustomOp、IR 算子与 PluggableLayer 的分工<br/>vLLM 的优先级表：装表与 dispatch 循环<br/>热路径上的开销<br/>PyTorch 的 Dispatcher 为什么替代不了优先级表 |
| 四 | 与编译器的接口 | Fake 实现<br/>`VllmIRLoweringPass` 的替换<br/>选中 `native` 时融合省了什么<br/>编译缓存键 |
| 五 | vLLM 的融合 pass | pass 的执行顺序，各步之后的节点<br/>一个 pass 的内部：模式、替换、匹配过程<br/>13 个文件、18 个 pass 类，在一层里的位置<br/>默认打开哪些：五种部署 |
| 六 | 不透明算子的代价 | Inductor 怎样对待外部调用：调度节点与融合判定<br/>四项代价，函数化的拷贝<br/>vLLM 接受不透明的地方 |
| 七 | 与 CUDA Graph 的配合 | 捕获与回放<br/>FULL_AND_PIECEWISE，按 batch 选模式<br/>51 个捕获档位<br/>切口也是融合的边界<br/>手写 kernel 要满足的条件 |
| 八 | 排障 | 四个定位手段<br/>症状一：进程起不来<br/>症状二：选错实现或悄悄回退<br/>症状三：数值对不上<br/>症状四：变慢 |
| 九 | 本文小结 |  |
| 十 | 自测 | 10 道题 |

Table: 本文的章节安排

## 二、一次调用的全过程

这一章把 `self.input_layernorm(hidden_states)` 落到 kernel 之前经过的对象按顺序列出来，每个对象只说它做什么，细节留给后面各章。追的是第一层入口这一次不带残差的调用：输入一个 `[4, 4096]` 的 bf16 张量，输出一个同样形状的张量。其余 64 次调用带着残差，用的是另一个算子 `fused_add_rms_norm`，[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#5-原地修改的重载)讲。

vLLM 有两种运行方式，这一行在两种方式下走的路不一样。**默认开编译**：优化级别分 `-O0` 到 `-O3` 四档，每一档是一组编译、CUDA Graph 等配置的默认值，档位越高启动越慢、运行越快，默认是 `-O2`（`vllm/config/vllm.py` 的 `OPTIMIZATION_LEVEL_TO_CONFIG`）；`-O0` 以上编译模式是 `VLLM_COMPILE`、后端是 Inductor（`vllm/config/vllm.py` 的 `VllmConfig.__post_init__`）。部署者加了 `--enforce-eager` 或 `-O0` 才不开编译。本文说的「开编译」专指 `VLLM_COMPILE` 模式加 Inductor 后端。编译开关一变，下面五个默认值跟着变，本文两条路径的差别大多出自这张表：

| 默认值 | 开编译（默认） | 不开编译（`--enforce-eager` 或 `-O0`） | 在哪里定、什么时候生效 | 本文哪里讲 |
|---|---|---|---|---|
| `custom_ops`：CustomOp 走平台方法（`forward_cuda` 等）还是 `forward_native` | `none`：全部走 `forward_native` | `all`：全部走平台方法 | `VllmConfig.__post_init__` 补上；模型构造时每个 CustomOp 读一次 | 第三章第 1 节 |
| torch wrap：调用 `ir.ops.rms_norm` 时要不要绕道 PyTorch 算子 `torch.ops.vllm_ir.rms_norm` | 开 | 关 | `CompilationConfig.ir_enable_torch_wrap`；worker 启动时设一次 | 本章第 2、3 节 |
| `rms_norm` 的默认优先级表 | `native` | `vllm_c, native` | 平台的 `get_default_ir_op_priority`；worker 启动时装表 | 第三章第 3 节 |
| CUDA Graph（`cudagraph_mode`） | `FULL_AND_PIECEWISE` | `NONE` | 优化级别的默认值；`--enforce-eager` 把它改成 `NONE` | 第七章 |
| 融合 pass 的开关（`fuse_norm_quant` 等） | 按部署算出，bf16 单卡全关 | 不适用：不编译就没有 pass | 优化级别下由几个函数按 `custom_ops` 和优先级表算出 | 第五章第 4 节 |

Table: 随编译开关变化的五个默认值（vLLM v0.28.0，CUDA、H100）

这些默认值从 vLLM 整体看是怎样配合的，[《GPU 执行：如何让每个 Token 算得更快？》](/gpu-execution-kernels-and-graphs.html#4-编译期融合开编译时由-pass-在图上换成融合-kernel)的「编译期融合」一节讲过；本文只看它们怎样决定一次 RMSNorm 调用的走法。

> [!NOTE] 背景：torch.compile 的流水线与本文用到的名字
>
> 开编译时，`torch.compile` 先把模型的 Python 代码记成一张图，再把图编译成 GPU kernel。整条流水线在[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html#2-编译器前端中端后端)里讲过，本文只用到下面这些名字：
>
> | 名字 | 是什么 | 本文用在哪里 | 详见《编译执行与图优化》 |
> |---|---|---|---|
> | Dynamo | 前端：执行模型的 Python 字节码，把张量运算记成图（追踪）。普通 Python 函数会被追进去逐行记；注册成 PyTorch 算子的调用记成一个节点，不进函数体 | torch wrap 为什么要开（本章第 3 节） | [字节码](/pytorch-compilation-and-graph-optimization.html#2-工作位置字节码) |
> | FX 图 | 各阶段之间传的图：一个节点是一次算子调用，带着参数和 `meta["val"]`（输出的 Fake 张量） | lowering pass 改写的对象（第四章第 2 节） | [Graph、Node](/pytorch-compilation-and-graph-optimization.html#1-graphnodegraphmodule) |
> | Fake 张量 | 只有形状、数据类型、设备和步长，没有数据。追踪全程用它，每个算子靠自己的 Fake 实现推出输出的形状和类型 | 第四章第 1 节 | [FakeTensor](/pytorch-compilation-and-graph-optimization.html#2-做法用-faketensor-跑一遍前向加反向) |
> | 图断开 | Dynamo 遇到记不下来的代码，把图切成两段，中间回到 Python 执行；两段之间不能融合 | 本章第 3 节、第六章第 2 节 | [Graph Break](/pytorch-compilation-and-graph-optimization.html#1-graph-break捕获的边界) |
> | AOTAutograd | 中端：把图降成 ATen 算子（PyTorch C++ 层的算子集，如 `aten.mul`），把复合算子分解成更小的算子，再做函数化：原地修改改写成无副作用的形式 | 第三章第 5 节、第五章第 1 节 | [词汇下降与函数化](/pytorch-compilation-and-graph-optimization.html#4-词汇下降与函数化) |
> | Inductor | 后端：把 ATen 图降成自己的循环级 IR（这是 Inductor 内部的 IR，不是 vLLM 的 IR 算子），把相邻的逐元素和规约运算融成一个 kernel，生成 Triton 源码 | 第四章第 3 节、第六章第 1 节 | [内部步骤](/pytorch-compilation-and-graph-optimization.html#2-内部步骤) |
> | Triton | 用 Python 写 GPU kernel 的语言和编译器；Inductor 生成的 kernel 用它写 | 第四章第 3 节 | [Triton 是什么](/pytorch-compilation-and-graph-optimization.html#6-triton-是什么为什么选它) |
> | pass、lowering | pass 是遍历一张 FX 图、找到一段节点、换成另一段的改写函数。lowering 是把高层的算子节点换成更底层的实现的那一类改写 | 第四、五章 | [图可以改写](/pytorch-compilation-and-graph-optimization.html#3-graph-rewrite图是可以改写的)、[自定义 pass 钩子](/pytorch-compilation-and-graph-optimization.html#8-自定义图-passpre-grad-与-post-grad-两个钩子) |
> | 动态形状 | token 数这一维在编译时是一个符号，不是常数；一次编译覆盖一个区间的 batch 大小，落到区间外才再编译 | 本章第 3 节、第八章第 5 节 | [Dynamic Shape](/pytorch-compilation-and-graph-optimization.html#3-dynamic-shape不为每个-shape-重编) |
> | 编译缓存 | 编译结果按缓存键存到磁盘，下次启动键相同就直接加载，不再编译 | 第四章第 4 节 | [编译缓存](/pytorch-compilation-and-graph-optimization.html#4-编译缓存把编译成本摊掉) |
>
> Table: torch.compile 流水线里本文用到的名字
>
> vLLM 在这条流水线里插手三处：Dynamo 之后切图（为 CUDA Graph 分段，第七章），AOTAutograd 之前跑一个 pre-grad pass，AOTAutograd 之后跑一串 post-grad pass（融合 pass 和 lowering pass）。pre-grad、post-grad 是 Inductor 留给外部的两个钩子，按在 AOTAutograd（求导图那一步）之前还是之后命名。整条流水线和这三处画在[第五章第 1 节](#1-pass-的执行顺序先融合再-lowering)。

先固定场景：H100、默认优先级、未启用批不变模式。两列都只跟踪上面那一次无残差的 RMSNorm。

| 什么时候 | 不开编译 | 开编译 |
|---|---|---|
| worker 启动 | 注册实现，装入候选顺序：`vllm_c, native` | 注册实现，装入候选顺序：`native` |
| 决定用哪个实现 | 调用到这一行时，用真实张量检查候选，选到能处理该输入的 `vllm_c` | 编译时，lowering 用只有形状和类型等信息的 Fake 张量检查候选，选 `native`，把节点换成它的 PyTorch 原语 |
| 执行请求 | 调用 `vllm_c` 的 CUDA kernel | 执行 Inductor 生成的代码；复用这份编译结果时，不再选实现 |

Table: 同一次无残差 RMSNorm 在两种运行方式下的选择与执行

开编译时默认选参考实现 `native`，是为了把它的一串 PyTorch 原语交给 Inductor，和前后的运算融成一个 kernel；手写的 `vllm_c` 对 Inductor 是黑盒，融合会在它两头断开。这笔账在[第四章第 3 节](#3-选中-native-时融合省了什么)和[第六章](#六不透明算子的代价)算。所以默认开编译的进程没用上 `vllm_c` 时，先查候选表，不必从 kernel 源码查起：这里默认表只有 `native`，不是 `vllm_c` 被拒绝后回退。若配置里本来就有 `vllm_c`，再对照[实现选择的排障步骤](#3-症状二选错实现或悄悄回退)确认它有没有进入最终表、有没有被检查。

### 1. 全貌：启动时注册装表，之后分两条执行路径

一个 vLLM 进程启动时先注册 provider、装优先级表，这一段只走一次；之后按运行方式分成不开编译和开编译两条执行路径，二选一：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个 vLLM 进程里 rms_norm 的启动步骤与两条执行路径
flowchart TB
    A["<b>导入 vllm.kernels</b><br/>• 每个 provider 登记成一个 IrOpImpl<br/>• supported 在这里算成一个布尔值，存进对象"]
    B["<b>worker 启动：装表</b><br/>• 部署配置与平台默认表合并成一张表<br/>• 去掉 supported 为假的，截断到第一个全接的"]
    C["<b>不开编译：每次调用</b><br/>• dispatch 逐个调用 supports_args<br/>• 每次进入 IR 分发时检查候选"]
    D["<b>开编译：编译期，每个节点一次</b><br/>• lowering pass 用 Fake 张量调用 supports_args<br/>• 运行时不再求值"]
    A -- "provider 都已登记" --> B
    B -- "不开编译（--enforce-eager）" --> C
    B -- "开编译（默认）" --> D
```

**说明**：

- **启动**：导入 `vllm.kernels` 时每个 provider 用 `register_impl` 登记到 IR 算子上，`supported` 在这时算成一个布尔值；worker 启动时把优先级表装进算子，`supported` 为假的被去掉。两步之后，这个进程里 `rms_norm` 的候选名单就定了（[第三章第 3 节](#3-vllm-按优先级表选)）；
- **不开编译**：模型代码逐行在 Python 里执行，每次调用都在候选名单里选一遍，`supports_args` 拿到的是真张量。本章第 2 节走这条路径；
- **开编译**：选择只在编译时做，每个图节点一次，`supports_args` 拿到的是 Fake 张量；之后每一步运行的是编译好的 kernel。本章第 3 节走这条路径；
- 排障时先分清问题出在哪一条：进程起不来是启动这一段，结果不对或请求执行变慢是两条执行路径之一（[第八章](#八排障先确认选中了谁再按症状查)）。

两步走完，选择要读的东西都在几个对象里：模型代码调用的 `ir.ops.rms_norm` 是一个 `IrOp` 对象，每个 provider 是一个 `IrOpImpl`。开不开编译，只改其中三处：

![一个 worker 进程里 rms_norm 的选择状态：IrOp、IrOpImpl 与两个开关（vLLM v0.28.0，H100）](/img/in-post/operator-runtime-and-troubleshooting-irop-state.svg)

**说明**：

- **`IrOp`**：`impls` 是登记簿，四个 provider 都在里面，不管能不能用；`_priority_impls` 是装表的结果，一个有序列表，元素就是 `impls` 里的 `IrOpImpl` 对象。不开编译时装进 `vllm_c`、`native`，开编译时只装 `native`。`torch_op` 指向同名的 PyTorch 算子，Dispatcher 表里它那一行的格子填的是 `IrOp._inner_call`；
- **`IrOpImpl`**：`supported` 注册时就算好，存的是布尔值；`_supports_args` 存的是一个函数，`native` 存的是 `None`，表示什么参数都接，选择时不用调用。`impl_fn` 是真正干活的函数：`vllm_c` 的里面调 `torch.ops._C.rms_norm`，`native` 的是一串 PyTorch 原语；
- **两个开关**：模块级变量 `_ENABLE_TORCH_WRAP` 决定 `IrOp.__call__` 走 `_inner_call` 还是 `torch_op`；`RMSNorm` 实例的 `_forward_method` 是构造时按 `custom_ops` 选好的方法。连同 `_priority_impls`，这三处就是本章开头那张表里和 `rms_norm` 有关的三个默认值落在内存里的位置；
- `IrOp`、`IrOpImpl` 的全部字段（schema、容忍度、输入生成器等）在[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#2-rms_norm-已有的四个-provider)。

### 2. 不开编译的路径

用 `--enforce-eager` 启动时，vLLM 不调用 `torch.compile`，也不录 CUDA Graph，模型代码逐行在 Python 里执行。`input_layernorm` 是 `vllm/model_executor/layers/layernorm.py` 里的 `RMSNorm`：

```python title="vllm/model_executor/layers/layernorm.py：RMSNorm 的两个 forward（v0.28.0，节选）"
@CustomOp.register("rms_norm")
class RMSNorm(CustomOp):
    def forward_native(self, x, residual=None):
        if residual is None:
            # !ref ir-call +5
            return ir.ops.rms_norm(
                x,
                self.weight.data if self.pass_weight else None,
                self.variance_epsilon,
                self.variance_size_override,
            )
        else:
            # !ref ir-inplace
            return ir.ops.fused_add_rms_norm.maybe_inplace(
                x,
                residual,
                self.weight.data if self.pass_weight_add else None,
                self.variance_epsilon,
                self.variance_size_override,
            )

    def forward_cuda(self, x, residual=None):
        # !ref bi-branch
        if envs.VLLM_BATCH_INVARIANT:
            ...
            return rms_norm_batch_invariant(...)

        return self.forward_native(x, residual)
```

节选省略了 `__init__`、`forward_xpu` 和批不变分支里的参数准备，类型注解也去掉了。

**说明**：

- `RMSNorm` 继承 `CustomOp`。`CustomOp` 在构造时按 `custom_ops` 和平台给这个实例选定一个 `forward_*` 方法，之后每次调用都走它。不开编译时 `custom_ops` 默认是 `all`，H100 上选中 `forward_cuda`；各平台对应哪个方法，在[第三章第 1 节](#1-一次调用上的四个选择点)。`CustomOp` 的来历和三层怎样套在一起，[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#2-按平台分方法vllm-的-customop-与-sglang-的-basefusedop)讲过；
- `forward_cuda` 只多做一件事：[批不变模式](#bi-branch)打开时走一个专用的 kernel，没打开就转调 `forward_native`。这个模式保证同一个请求不管和谁拼批，结果都逐位相同，[第三章第 1 节](#1-一次调用上的四个选择点)讲；
- **走 `forward_native` 不等于跑 `native` 实现**。`CustomOp` 给 `forward_native` 的定位是「只用 PyTorch 写的版本」，但 `RMSNorm.forward_native` 里[调用的是 `ir.ops.rms_norm`](#ir-call)，一个 vLLM 的 IR 算子。IR 是 Intermediate Representation（中间表示）的缩写：模型调用 IR 算子，由这一层再选具体实现，编译器也在这一层做替换。H100 上不开编译时，它选中的是手写的 CUDA kernel；
- v0.28.0 的两个 IR 算子是 `rms_norm` 和 `fused_add_rms_norm`，带残差的调用走 [`fused_add_rms_norm.maybe_inplace`](#ir-inplace)。`maybe_inplace` 是原地修改的重载：调用方保证之后不再用原来的 `x` 和 `residual`，实现可以直接改写它们，省掉两次拷贝（[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#5-原地修改的重载)）。

把 `[4, 4096]` 这个张量代进去，`ir.ops.rms_norm(...)` 之后每一站收到什么、交出什么：

```mermaid
%% 图：不开编译时一次 rms_norm 调用的逐站参数（Llama 3 8B，4 个请求的 decode）
sequenceDiagram
    participant L as RMSNorm.forward_cuda
    participant I as IrOp（rms_norm）
    participant P as vllm_c provider
    participant D as PyTorch Dispatcher
    participant K as C++ rms_norm 与 CUDA kernel
    L->>I: ir.ops.rms_norm(x [4, 4096] bf16, weight [4096] bf16, 1e-5, None)
    I->>I: dispatch：vllm_c.supports_args(...) 为真
    I->>P: 调用 vllm_c 的函数体
    P->>P: output = torch.empty([4, 4096], bf16)，新分配 32 KiB
    P->>D: torch.ops._C.rms_norm(output, x, weight, 1e-5)
    D->>K: 按 CUDA 键查到 _C_stable_libtorch 里的函数
    K->>K: 启动 kernel：grid 4 个 block，每个 block 512 个线程
    K-->>P: 结果已写进 output，没有返回值
    P-->>L: 返回 output [4, 4096] bf16
```

图里的五个参与者按调用顺序是（源码分散在 `vllm/ir/op.py`、`vllm/kernels/vllm_c.py`、`csrc/libtorch_stable/` 三处）：

1. `IrOp.__call__`：先看 torch wrap 这个开关。注册 IR 算子时，vLLM 同时做出 Python 对象 `ir.ops.rms_norm` 和同名的 PyTorch 算子 `torch.ops.vllm_ir.rms_norm`；torch wrap 决定调用前者时要不要绕道后者。不开编译时它默认关闭，`__call__` 直接调用 `IrOp._inner_call`，**不经过 PyTorch 的 Dispatcher**。`_inner_call` 只做两步：调用 `dispatch` 选出一个 `IrOpImpl`，再调用它的函数；
2. `IrOp.dispatch`：按优先级表 `["vllm_c", "native"]` 逐个检查，`vllm_c` 的参数检查通过，选中它（图里 `IrOp` 指向自己的那条）；
3. `vllm_c` 这个 provider 的函数体：分配输出张量，调用 `torch.ops._C.rms_norm(output, x, weight, epsilon)`；
4. `torch.ops._C.rms_norm` 是一个 PyTorch 算子，这里才第一次进入 PyTorch 的 Dispatcher，按 CUDA 这个 DispatchKey 找到 `_C_stable_libtorch` 扩展里注册的 C++ 函数。Dispatcher 的表一个算子一行、一个 DispatchKey 一格（[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#3-dispatcher-与-dispatchkey按设备挂实现)）；`_C_stable_libtorch` 是 vLLM 编译出来的 C++/CUDA 扩展（一个 `.so`），按 PyTorch 的 stable ABI 构建（[同一篇的交付一节](/operator-from-requirement-to-delivery.html#7-交付sowheel-与-stable-abi)）；
5. C++ 函数启动 `csrc/libtorch_stable/layernorm_kernels.cu` 里的 CUDA kernel。

**说明**：

- `epsilon` 是 Llama 3 8B 配置里的 `rms_norm_eps`，取 1e-5；
- 只有最后两站在 C++ 和 GPU 上，前面全是 Python。PyTorch 的 Dispatcher 到第 4 站才第一次出现；
- [《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#3-两个都对的实现差一格)里的两种乘法顺序在这里对上了号：`native` 是参考实现，先舍入再乘；这次选中的 `vllm_c` 调用手写的 CUDA kernel，连乘完再舍入；
- kernel 启动 4 个 block、每个 block 512 个线程，是 C++ 函数按输入形状算出来的，[《算子的实现路线》](/operator-implementation-routes.html#5-vllm_c-的-rms_norm-kernel-怎样把一行分给线程)展开。

### 3. 开编译的路径

不加 `--enforce-eager` 时就走这条路径。本章开头那张表里，有两个默认值直接改变这一行的走法：

- `custom_ops` 默认是 `none`：`RMSNorm` 这个 `CustomOp` 不启用。不启用不是不执行，而是构造时 `dispatch_forward` 选了 `forward_native` 而不是 `forward_cuda`，`RMSNorm.forward_native` 照样调用 `ir.ops.rms_norm`。`forward_cuda` 里的批不变检查因此不再经过：开编译又设了 `VLLM_BATCH_INVARIANT=1` 时，RMSNorm 这一步不走批不变 kernel，除非在 `custom_ops` 里写上 `+rms_norm` 启用这个 CustomOp；
- torch wrap 默认打开：`IrOp.__call__` 调用的是一个真正的 PyTorch 算子 `torch.ops.vllm_ir.rms_norm`。

`IrOp.__call__` 只有一个分支：开关关着调用 `_inner_call`，开着调用 `torch_op`，也就是 `torch.ops.vllm_ir.rms_norm`（源码和两种情况的完整对照在[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#5-一次调用怎样穿过三层customopir-算子pytorch-dispatcher)）。开编译时必须绕道，差别在 Dynamo 记下的图里：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：torch wrap 关闭与打开时 Dynamo 怎样记下 ir.ops.rms_norm(x, ...)
flowchart TB
    subgraph OFF["torch wrap 关闭：普通 Python 函数"]
        direction TB
        F1["<b>ir.ops.rms_norm(x, weight, 1e-5, None)</b><br/>• 直接调用 IrOp._inner_call"]
        F2["<b>Dynamo 追踪进函数体</b><br/>• dispatch、provider 函数体一路追下去"]
        F3["<b>记下的图</b><br/>• 函数体里的一个个调用，各成一个节点<br/>• 没有一个代表整个 rms_norm 的节点"]
        F1 --> F2
        F2 --> F3
    end
    subgraph ON["torch wrap 打开：开编译时的默认"]
        direction TB
        T1["<b>torch.ops.vllm_ir.rms_norm(x, weight, 1e-5, None)</b><br/>• 一个注册在 PyTorch 里的算子"]
        T2["<b>Dynamo 不进函数体</b><br/>• 调用 Fake 实现，只推出 [4, 4096] bf16"]
        T3["<b>记下的图</b><br/>• 一个节点 vllm_ir.rms_norm<br/>• VllmIRLoweringPass 认得出、整个换掉"]
        T1 --> T2
        T2 --> T3
    end
```

**说明**：

- **torch wrap 关闭**：不绕道时 `ir.ops.rms_norm` 只是一次 Python 函数调用，Dynamo 会追进去，把里面的调用逐个记成节点。图里找不到 `rms_norm` 这个整体，后面的编译 pass 也就无从替换；
- **torch wrap 打开**：注册成 PyTorch 算子后，Dynamo 把它当成一个整体，只用它的 Fake 实现推出输出的形状和类型（`[4, 4096]` bf16），图里是一个完整的节点 `vllm_ir.rms_norm`；
- 不开编译时没有 Dynamo，绕道只是多走一次 PyTorch 的分发，所以那时默认关闭（[第三章第 4 节](#4-热路径上的开销)）。

同一行代码于是变成下面的样子：

1. Dynamo 追踪模型时，把 `torch.ops.vllm_ir.rms_norm` 记成图里的一个节点，靠这个算子的 Fake 实现推出输出的形状和数据类型，不会在这里图断开；
2. vLLM 的编译 pass `VllmIRLoweringPass` 找到这个节点，用节点参数的 Fake 张量调用 `IrOp.dispatch`。开编译时 CUDA 的默认优先级表是 `["native"]`，选中 `native`；
3. pass 把 `native` 的函数体追踪成一串 PyTorch 原语（转 fp32、平方、求均值、`rsqrt`、乘），替换掉这个节点；
4. Inductor 把这串原语融合，生成 Triton kernel；前后相邻的逐元素操作（如加残差、量化）在可融合时也并进来。融合省了什么，[第四章第 3 节](#3-选中-native-时融合省了什么)算。

下表只跟踪推理前向里的这一个节点，经过的阶段就是本章开头背景提示里那条流水线；vLLM 的 pre-grad pass 和融合 pass 对这个无残差的节点不起作用，没有列出，完整的顺序在[第五章第 1 节](#1-pass-的执行顺序先融合再-lowering)。FX 图是各阶段传递的数据结构，Fake 张量给节点提供张量元数据，两者都不是编译阶段。

| 在整体流程中的位置 | 角色 | 在这一行上的输入 | 在这一行上的输出 |
|---|---|---|---|
| 前端：捕获模型代码 | Dynamo 用 Fake 张量捕获计算 | Python `forward` | 含 `vllm_ir.rms_norm` 节点的 FX 图；节点带 `[4, 4096]` bf16 等张量元数据 |
| vLLM 切图 | `split_graph` 在 attention 处把整张图切成几段，为 CUDA Graph 分段捕获做准备（第七章） | 整张 FX 图 | 若干段子图；这个节点落在第一段里 |
| 中端：降成 ATen、函数化 | AOTAutograd | 一段子图 | ATen 级的 FX 图；`vllm_ir.rms_norm` 仍是一个节点，不被拆开（[第三章第 5 节](#5-pytorch-的-dispatcher-为什么替代不了优先级表)） |
| Inductor 后端：图改写 | vLLM 的 `VllmIRLoweringPass`，挂在 Inductor 的 post-grad 钩子上 | 含 `vllm_ir.rms_norm` 的 FX 图 | 该节点换成八个原语 |
| Inductor 后端：融合与代码生成 | Inductor | 改写后的 FX 图 | Triton kernel 源码 |
| 目标编译 | Triton 编译器 | Triton 源码 | GPU 上可执行的 kernel |

Table: 开编译时这一行经过的编译栈角色

**这些角色只在编译时工作**：编译结果写进磁盘缓存（[第四章第 4 节](#4-编译缓存键)），之后命中这份编译结果的每一步 decode 直接运行编译好的 kernel，不再经过 Dynamo 和图 pass。token 数这一维是动态形状，一次编译覆盖一个区间的 batch 大小；输入落到已编译的区间之外时，会再编译一次。

### 4. 两条路径的分叉点

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：同一行 self.input_layernorm(x) 在两种运行方式下经过的对象
flowchart TB
    M["<b>self.input_layernorm(x)</b>"]
    subgraph EAGER["不开编译（--enforce-eager）"]
        direction TB
        E1["<b>CustomOp.dispatch_forward</b><br/>• custom_ops = all，选中 forward_cuda<br/>• 检查批不变模式"]
        E2["<b>ir.ops.rms_norm</b><br/>• torch wrap 关闭，直接 _inner_call"]
        E3["<b>IrOp.dispatch</b><br/>• 优先级表 vllm_c, native<br/>• 选中 vllm_c"]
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
        G3["<b>VllmIRLoweringPass</b><br/>• 用 Fake 张量调用 IrOp.dispatch<br/>• 优先级表 native，选中 native"]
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

- 两条路径在模型代码和 kernel 之间各有五站，名字不同，但都绕不开同一个 `IrOp` 对象：它的参考实现、它的 provider 登记簿、它的优先级表、它的 `dispatch` 方法；
- 不开编译时，选择发生在**每一次调用**里；开编译时，选择发生在**编译期**，运行时只剩下 Inductor 生成的 kernel；
- 同一块 H100 上，两种运行方式默认跑的不是同一个 RMSNorm kernel：一个是手写的 CUDA kernel，一个是 Inductor 生成的 Triton kernel。开编译时默认选参考实现，是为了让 Inductor 能把它和前后的运算融合（本章开头已说明；四种配置的完整比较在[《算子的实现路线》](/operator-implementation-routes.html#2-开编译参考实现能被融合)）。这个选择由一张优先级表决定。

{% include anim.html name="anatomy-of-an-operator-dispatch-steps" title="同一行 RMSNorm 调用两次：不开编译每次都选、开编译只在编译期选一次的逐步演示" %}

## 三、选择：四个选择点与一张优先级表

选择回答「这一次用哪个实现」。第二章不开编译的那次调用，从模型代码到 kernel 一共做了四次选择，其中按可配置的策略选的只有一次。

### 1. 一次调用上的四个选择点

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：CUDA 上一次 RMSNorm 调用经过的四个选择点（不开编译）
flowchart TB
    S["<b>self.input_layernorm(x)</b>"]
    C{"① CustomOp 选方法"}
    B{"② 批不变开关"}
    I{"③ IrOp.dispatch"}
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

调用一、二、三是三组参数：调用一是第二章的那次，调用二的 `weight` 是 fp32，调用三带 `variance_size=4`，只用每行前 4 个数求平方均值（各被哪些 provider 接受，见[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#2-rms_norm-已有的四个-provider)）。四个选择点各按什么选：

| 选择点 | 按什么选 | 候选写在哪 | 调用一的结果 |
|---|---|---|---|
| ① `CustomOp.dispatch_forward` | 平台、`custom_ops` 配置 | 模型层 `RMSNorm` 类的 `forward_*` 方法 | `forward_cuda` |
| ② `forward_cuda` 里的批不变开关 | 环境变量 `VLLM_BATCH_INVARIANT` | `forward_cuda` 的函数体 | 没开，转调 `forward_native` |
| ③ `IrOp.dispatch` | 优先级表、每个 provider 的 `supports_args` | 部署配置与 provider 的注册 | `vllm_c` |
| ④ PyTorch Dispatcher | 张量身上的 DispatchKey | `_C::rms_norm` 在 C++ 里的注册 | CUDA 键上的 C++ 函数 |

Table: 不开编译时一次 rms_norm 调用上的四个选择点

**说明**：

- ①、② 写在模型层的代码里，改它们要改 `RMSNorm` 这个类；
- ③ 由优先级表驱动，改它只要改配置。它跳过了哪些 provider 会写进 debug 日志，开编译时 lowering pass 还把每个节点选中的 provider 记在 `selected_impls` 里。本章第 3、4 节讲它；
- ④ 每个键上只有一个实现，没有可挑的。本章第 5 节讲它为什么替代不了 ③；
- ① 和 ③ 是两套机制，加上管整层的 `PluggableLayer`，三者的分工在本章第 2 节。

**① 的平台入口**：基类 `CustomOp` 在构造时由 `dispatch_forward` 选定实例的入口。下面的方法名是分支直接引用的，不会按平台名称动态查找，也不要求子类全部覆写。

| 条件 | 选中的入口 | 子类未覆写该入口时 |
|---|---|---|
| 此算子未启用 | `forward_native` | 抛出 `NotImplementedError` |
| ROCm | `forward_hip` | 转调 `forward_cuda` |
| CPU、TPU、XPU、外部平台 | 分别走 `forward_cpu`、`forward_tpu`、`forward_xpu`、`forward_oot` | 转调 `forward_native` |
| 其余（包括 CUDA） | `forward_cuda` | 抛出 `NotImplementedError` |

Table: vLLM v0.28.0 的 CustomOp 平台入口与基类默认行为

例如 `RMSNorm` 覆写了 `forward_xpu`，使它转调 `forward_cuda`。外部平台（out-of-tree，OOT：不在 vLLM 仓库里、以插件接入的硬件平台）可以用 `register_oot` 注册替换类并覆写 `forward_oot`；另加一个 `forward_某平台` 不会被自动选中。

表里第一行的「启用」由 `custom_ops` 决定。它是一个字符串列表：恰好一个打底值 `all` 或 `none`，再加若干 `+名字`、`-名字`，名字就是 `@CustomOp.register("rms_norm")` 登记的那个。一个 CustomOp 启用的条件是「打底为 `all` 或写了 `+名字`，并且没写 `-名字`」（`CustomOp.enabled`）。例如：

- `["all"]`：不开编译时的默认，全部启用，H100 上 `RMSNorm` 选中 `forward_cuda`；
- `["none"]`：开编译时的默认，全部不启用，`RMSNorm` 选中 `forward_native`；
- `["none", "+quant_fp8"]`：只启用 FP8 量化这一个，第五章会看到它怎样改变融合；
- `["all", "-rms_norm"]`：除 RMSNorm 外都启用。

部署者没写打底值时，`VllmConfig.__post_init__` 按编译开关补上 `all` 或 `none`；vLLM 自己也会在某些配置下追加条目（第五章第 4 节的 `+quant_fp8`）。

**② 的批不变模式**：这个模式要求同一个请求在其他设置不变时，无论单独执行、与别的请求拼批，还是换一个批内位置，结果都不因这些变化而改变。普通 kernel 做不到这一点：它按 batch 形状选分块和规约方式（`vllm_c` 的 RMSNorm kernel 在 token 数小于 256 时每个 block 最多 1024 个线程，否则最多 256 个，`csrc/libtorch_stable/layernorm_kernels.cu`），浮点加法又不满足结合律，同一行数换一种加法顺序，结果就可能差一个最低位。打开它时，不带残差的调用走专用的 Triton kernel `rms_norm_batch_invariant`，带残差时调用已有的 `fused_add_rms_norm`；没打开则转调 `forward_native`。详见[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)。

### 2. CustomOp、IR 算子与 PluggableLayer 的分工

① 和 ③ 属于两套机制：`CustomOp` 和 IR 算子。vLLM v0.28.0 里还有第三套 `PluggableLayer`。三者管的粒度不同，在 Llama 一层里各占一些位置：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Llama 解码层里 PluggableLayer、CustomOp、IR 算子各管哪一层、怎样选实现（vLLM v0.28.0）
flowchart TB
    L["<b>LlamaDecoderLayer 及其 self_attn、mlp</b>"]
    PL["<b>PluggableLayer：整层（21 个）</b><br/>• 例：qkv_proj、o_proj、gate_up_proj、down_proj<br/>• 持有权重，组合 quant_method 等子对象<br/>• 不按平台分方法；实例化时可被插件整类替换"]
    CO["<b>CustomOp：一个函数级的层（42 个）</b><br/>• 例：input_layernorm（RMSNorm）、act_fn（SiluAndMul）<br/>• 构造时按平台选定一个 forward_* 方法"]
    K["<b>SiluAndMul.forward_cuda</b><br/>• 直接调用手写 kernel _C.silu_and_mul"]
    IR["<b>IR 算子：单个算子（2 个）</b><br/>• rms_norm、fused_add_rms_norm<br/>• 每次调用或编译期，按优先级表和 supports_args 选"]
    L -- "线性层" --> PL
    L -- "归一化、激活" --> CO
    CO -- "SiluAndMul：选择到此为止" --> K
    CO -- "RMSNorm：forward_native 调用 IR 算子" --> IR
```

**说明**：

- **PluggableLayer**：基类的文档字符串说它是「组合模块」的抽象：可以在里面实例化别的 `nn.Module` 当子层，有状态，可以持有参数和缓冲区。它**不按平台分 `forward_*`**，唯一的替换方式是外部插件用 `register_oot` 登记一个同名的类，`__new__` 实例化时按类名查到它，整个类换掉。层里面的变化交给子对象，例如线性层的 `quant_method` 按量化配置换成 FP8 等实现；
- **CustomOp**：粒度是一个函数级的层，选择在构造时按平台做一次（下一段）。有的子类在 `forward_cuda` 里直接调用手写 kernel，选择到此为止，如 `SiluAndMul`；
- **IR 算子**：粒度是单个算子，是纯函数，不持有参数。选择可配置、可以在编译期执行、会算进编译缓存键（[第四章第 4 节](#4-编译缓存键)）；
- **RMSNorm 把选择交给了 IR 层**：`RMSNorm.forward_cuda` 只在 `VLLM_BATCH_INVARIANT` 打开时走批不变 kernel，否则转调 `forward_native`；`GemmaRMSNorm.forward_cuda` 直接 `return self.forward_native(x, residual)`。两者的 `forward_native` 调用的都是 `ir.ops.rms_norm` / `ir.ops.fused_add_rms_norm`。CustomOp 这一层还在，但用哪个 kernel 已经由 IR 层决定；
- **数量**：数的是 `@CustomOp.register(`、`@PluggableLayer.register(` 和 `vllm/ir/ops/` 里 `@register_op` 的出现次数。CustomOp 的 42 个不含 Transformers 后端用的另一个硬件无关的 `CustomOp` 基类（`vllm/model_executor/hw_agnostic/`）登记的 2 个。v0.28.0 里 IR 层还在起步：`vllm/ir/ops/` 下只有 `layernorm.py` 一个文件、两个算子，FP8 量化（`quant_fp8`）、激活、RoPE 等仍是 CustomOp，线性层、词表嵌入、`lm_head` 等整层是 PluggableLayer。

三种机制分别把「选中了哪个实现」存在不同的地方，选的时刻也不同：

![PluggableLayer、CustomOp、IR 算子各把选中的实现存在哪里（vLLM v0.28.0，Llama 3 8B 一层，H100 不开编译）](/img/in-post/operator-runtime-and-troubleshooting-three-mechanisms.svg)

**说明**：

- **上带**：`op_registry_oot` 是模块级的字典，默认是空的。实例化 `RowParallelLinear` 时，`__new__` 先按类名查它，查不到就用原类。`o_proj` 的权重是 `[4096, 4096]` 的 bf16，矩阵乘交给 `quant_method`；
- **中带**：`CustomOp.__init__` 里只有一行做选择：`self._forward_method = self.dispatch_forward(compile_native=compile_native)`，`forward` 直接调用这个字段。H100 上存进去的是 `forward_cuda`，之后每一步、每一层的调用都不再判断平台；
- **下带**：`IrOp` 的 `_priority_impls` 在 worker 启动时装好，每次调用由 `dispatch` 按它选（本章第 3 节）；
- CustomOp 同样走 `__new__` 查 `op_registry_oot`，所以外部插件对 CustomOp 有两种接法：整类替换，或者覆写 `forward_oot`。

`dispatch_forward` 选方法的方式是一串 `if/elif`：

```python title="vllm/model_executor/custom_op.py：CustomOp.dispatch_forward（v0.28.0，节选）"
def dispatch_forward(self, compile_native: bool):
    # NOTE(woosuk): Here we assume that vLLM was built for only one
    # specific backend. Currently, we do not support dynamic dispatching.
    ...
    if not enabled:
        return self.maybe_compile(self.forward_native, enable=compile_native)

    if current_platform.is_rocm():
        return self.forward_hip
    elif current_platform.is_cpu():
        return self.forward_cpu
    elif current_platform.is_tpu():
        return self.forward_tpu
    elif current_platform.is_xpu():
        return self.forward_xpu
    elif current_platform.is_out_of_tree():
        return self.forward_oot
    else:
        return self.forward_cuda
```

节选省略了 `enabled` 的计算（`_enforce_enable` 或 `custom_ops` 配置）和把算子名记进 `enabled_custom_ops` / `disabled_custom_ops` 的两行。

**说明**：

- 源码注释给了「构造时选一次」的前提：假设 vLLM 只为一种后端构建，不支持动态分发。一个进程只跑在一种平台上，所以平台在构造时就能确定；
- 平台的判断写死在基类里。外部平台统一走 `forward_oot`；要给一个新的官方平台加 `forward_某平台`，得改基类的这串 `if/elif`；
- 不启用时返回的是 `maybe_compile(self.forward_native, ...)`，`compile_native` 为真时会单独编译 `forward_native`，用途在[第六章第 2 节](#2-四项代价)。

> [!NOTE] Java 经验参照：模板方法模式
>
> `CustomOp` 的结构和模板方法模式一样：基类的 `forward` 固定了流程（调用选中的那个方法），子类覆写 `forward_cuda`、`forward_native` 等钩子，基类还给部分钩子写了默认实现（`forward_hip` 转调 `forward_cuda`，`forward_cpu`、`forward_xpu`、`forward_tpu`、`forward_oot` 转调 `forward_native`）。
>
> 对不上的地方有两处。第一，模板方法每次调用都走同一套流程，由子类覆写决定行为；`CustomOp` 是在构造时按平台从几个钩子里挑一个存进字段，之后不再变，更像构造时做了一次策略选择。第二，模板方法的扩展点是新增子类；`CustomOp` 要支持一个新的官方平台，得改基类的 `dispatch_forward`。

三套选择机制（还有低比特线性层的 `choose_mp_linear_kernel`）怎样比较、一个好的选择层要满足什么条件，是[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)一篇的内容。

### 3. vLLM 按优先级表选

优先级表有三个来源，按顺序合并：

1. 部署者在 `KernelConfig.ir_op_priority` 里写的表（`KernelConfig` 是 `VllmConfig` 里管 kernel 选择的那组配置），例如命令行的 `--ir-op-priority.rms_norm=oink,vllm_c`；
2. 平台对象 `get_default_ir_op_priority` 给的默认表，追加在部署者的表后面（去掉重复的）；
3. 所有表最后都由装表逻辑保证以一个「什么参数都接」的实现结尾。

CUDA 平台的默认表是这样给的：

```python title="vllm/platforms/cuda.py：IR 算子的默认优先级（v0.28.0，节选）"
def get_default_ir_op_priority(cls, vllm_config):
    cc = vllm_config.compilation_config
    using_inductor = cc.backend == "inductor" and cc.mode != CompilationMode.NONE
    default = ["native"] if using_inductor else ["vllm_c", "native"]

    # TODO(Laurawly/luka): remove this env var,
    #  users can just use IR op priority directly
    rms_norm = default
    if envs.VLLM_USE_OINK_OPS:
        rms_norm = ["oink"] + default

    return IrOpPriorityConfig.with_default(
        default, rms_norm=rms_norm, fused_add_rms_norm=rms_norm
    )
```

worker 进程启动时，`WorkerBase.__init__` 调用 `ir_op_priority.set_default()`，把每张表装进对应的 `IrOp`。装表时 `_filter_priority_impls` 做一次过滤，规则是：

1. `supported` 为假的 provider 直接去掉；
2. 遇到第一个「支持全部参数」（`_supports_args` 存的是 `None`，属性 `supports_all_args` 为真）的 provider，就把它放进去并截断，后面的不要了；
3. 一直没遇到，就在末尾补上 `native`，并告警一次「表里没有一个支持全部参数的实现」。

假设部署者在 H100 上不开编译，写了 `--ir-op-priority.rms_norm=oink,native`，想先试 `oink`、不行就用参考实现。合并和过滤两步会把它变成：

![rms_norm 的优先级表从合并到装表（H100，不开编译，部署者写了 oink,native）](/img/in-post/anatomy-of-an-operator-priority-merge.svg)

**说明**：

- 合并只做追加：平台默认表 `vllm_c, native` 里，`native` 已经在部署者的表里，只追加 `vllm_c`，追加在最后；
- 过滤时 `native` 排在 `vllm_c` 前面，放进去就截断了。结果是部署者把 `native` 写在第二位，就等于关掉了 `vllm_c`：这一步每次 RMSNorm 都跑参考实现的那串 PyTorch 原语，不再跑手写的 CUDA kernel；
- 想要「先 `oink`、再 `vllm_c`」，部署者应该只写 `oink`，让平台默认把 `vllm_c, native` 接在后面。

常见的四种场景：

| 场景 | 装表前 | 过滤掉 | 装表后（`_priority_impls`） |
|---|---|---|---|
| H100，不开编译 | `vllm_c, native` | 无 | `vllm_c, native` |
| H100，开编译 | `native` | 无 | `native` |
| H100，设置了 `VLLM_USE_OINK_OPS=1` | `oink, vllm_c, native` | `oink`（要求 [compute capability](# "tip: NVIDIA 给每代 GPU 架构编的版本号：A100 是 8.0，H100（Hopper）是 9.0，B200（Blackwell）是 10.0。") ≥ 10.0，H100 是 9.0） | `vllm_c, native` |
| CPU 平台，部署者写了 `vllm_c` | `vllm_c` | `vllm_c`（`supported` 为假） | `native`（自动补上） |

Table: 四种场景下 rms_norm 的优先级表装表前后

所以**装好的表一定以一个什么参数都接的实现结尾**。这个保证让调用时的选择变成一个不会落空的循环：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：IrOp.dispatch 在一次调用时怎样挑实现
flowchart TB
    S["<b>IrOp.dispatch(x, weight, epsilon, variance_size)</b>"] --> E{"_priority_impls 是空的吗"}
    E -- "是：还没装表" --> N["返回 native，告警一次"]
    E -- "否" --> L["取表中下一个 provider"]
    L --> A{"supports_args(...) 为真吗"}
    A -- "是" --> R["返回这个 provider"]
    A -- "否：记一条 debug 日志" --> L
```

**说明**：

- 回到第二章不开编译的例子：表是 `vllm_c, native`，`x` 和 `weight` 都是 bf16、`variance_size` 为空，`vllm_c` 的检查通过，第一轮就返回；
- 假设把模型换成只用前一部分维度求平方均值的（`variance_size` 不为空），`vllm_c` 的检查不通过，循环走到 `native`，这次调用静默回退到参考实现，只留一条 debug 日志；
- 循环跑到表尾还没返回，只可能是装表逻辑有 bug，源码在这里抛 `RuntimeError`。

### 4. 热路径上的开销

不开编译时，这个循环在每一层、每一步都要跑一次。一个 32 层的 Llama 每步做 65 次 RMSNorm（每层两次，加上最后一层之后的一次），每次都要过一遍 `dispatch`。把调用一从模型层到 kernel 的调用栈摊开，和开编译时比：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一次 RMSNorm 调用在热路径上的调用栈与开销（H100，调用一）
flowchart TB
    subgraph EG["不开编译：每次调用都走一遍，一步 65 次"]
        direction TB
        H1["<b>RMSNorm.forward</b><br/>• 调用构造时存好的 _forward_method，不判断平台"]
        H2["<b>forward_cuda</b><br/>• 检查 VLLM_BATCH_INVARIANT，没开就转调 forward_native"]
        H3["<b>IrOp.__call__</b><br/>• torch wrap 关闭：直接 _inner_call，跳过 PyTorch 的分发"]
        H4["<b>IrOp.dispatch</b><br/>• 读一次 _priority_impls<br/>• 调一次 vllm_c 的 supports_args：比较 dtype、判断 None"]
        H5["<b>vllm_c 的函数体</b><br/>• torch.empty 分配 32 KiB 输出<br/>• torch.ops._C.rms_norm：Dispatcher 查 CUDA 格"]
        H6["<b>手写 CUDA kernel</b>"]
        H1 --> H2
        H2 --> H3
        H3 --> H4
        H4 --> H5
        H5 --> H6
    end
    subgraph CP["开编译：选择在编译期做完"]
        direction TB
        C1["<b>编译好的代码</b><br/>• 图里已没有 vllm_ir 节点<br/>• 不开编译那一栏的前五层 Python 调用都不存在"]
        C2["<b>Triton kernel</b><br/>• 与前后的逐元素操作融合"]
        C1 --> C2
    end
```

**说明**：

- 「不开编译」一栏里，前两层是 CustomOp 的，第三、四层是 IR 层的，第五层起才是 provider 和 PyTorch。真正做选择的只有第四层：一次属性读取、一次 `supports_args`；
- 第三层省掉的是一次 PyTorch 自定义算子的分发：torch wrap 打开时，这里要先经过 Dispatcher 才回到 `_inner_call`；
- 「开编译」一栏：lowering 已经把节点换成选中实现的函数体，运行时没有 `IrOp`，也没有 `dispatch`。

`dispatch` 的循环本身很短：

```python title="vllm/ir/op.py：IrOp.dispatch（v0.28.0，节选）"
def dispatch(self, *args, **kwargs) -> "IrOpImpl":
    """
    THIS FUNCTION IS ON THE HOT PATH (OP DISPATCH), MUST BE FAST.
    """
    if not self._priority_impls:
        ...
        return self.impls["native"]

    for impl in self._priority_impls:
        if not impl.supported:
            raise ValueError(...)
        # !ref hot-check
        if impl.supports_args(*args, **kwargs):
            return impl

        if not torch.compiler.is_compiling():
            # !ref hot-log +6
            logger.debug(
                "Skipping provider %s because it does not support "
                "%s with args=%s kwargs=%s",
                impl.provider,
                self.name,
                lazy(lambda: tensors_str_no_data(args)),
                lazy(lambda: tensors_str_no_data(kwargs)),
            )

    raise RuntimeError(...)
```

节选省略了文档字符串的前半段、未装表时的告警和两处异常的消息文字。

调用一走这段代码：表是 `[vllm_c, native]`，第一轮就在[这一行](#hot-check)返回 `vllm_c`，总共一次属性读取、一次 `supports_args` 调用（一个 lambda，比较两个 dtype、判断一个 `None`）。走到[日志](#hot-log)那里的只有被拒绝的调用，`lazy` 包住的格式化只在 debug 级别真正打印时才执行。vLLM 为这条路径做了三处省开销的安排：

- `dispatch` 的文档字符串写着「在热路径上，必须快」：循环里只调用 `supports_args`，日志用惰性求值，非 debug 级别不格式化字符串；
- 注册时的签名检查（[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#4-注册时的检查)），让 `dispatch` 能把参数原样转给 `supports_args`，不做任何参数绑定；
- 不开编译时 torch wrap 默认关闭（图里的第三层）。`CompilationConfig.ir_enable_torch_wrap` 的文档把这一点写成了关闭它的理由：避免 eager 模式下自定义算子的开销。

### 5. PyTorch 的 Dispatcher 为什么替代不了优先级表

> **PyTorch 已经有 Dispatcher，vLLM 为什么还要在它上面再选一次？[^q2]**

两张表的形状不一样：

![PyTorch Dispatcher 的按键分格表与 vLLM 的有序优先级表（H100，不开编译时的调用一、调用三）](/img/in-post/operator-runtime-and-troubleshooting-dispatchkey-vs-priority.svg)

**说明**：

- **上半**：Dispatcher 里每个算子一行、每个 DispatchKey 一格，格里最多一个函数。调用一里 `vllm_c` 调用 `_C::rms_norm`，`x` 在 CUDA 上，查的就是 CUDA 这一格；同一行里没有「第二个 CUDA 实现」可以排队；
- **下半**：`IrOp` 的 `_priority_impls` 是一个有序 list，同一块卡上的几个候选排成队，按顺序问 `supports_args`。调用一被 `vllm_c` 接下；调用三带 `variance_size=4`，`vllm_c` 拒绝，往下问到 `native`；
- 上半第二行是两张表能接上的地方：`vllm_ir::rms_norm` 每个后端格里都是 `IrOp._inner_call`，查到它就回到下半那张表。不开编译时 torch wrap 关着，调用一、调用三都不经过这一行；它什么时候被查到，见本节最后的表。

PyTorch 的每个算子在 Dispatcher 里有一张表：一列一个 DispatchKey，每格最多挂一个函数，调用时按张量身上的键查表。键有哪几类、`torch.add` 怎样经过它们、两个通用键有什么区别，在[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#3-dispatcher-与-dispatchkey按设备挂实现)里。这里用到的是两个性质：

- **按身份选，不按策略选**：键描述的是「这是什么张量」，不描述「这次用哪个 kernel 更快」。同一个 CUDA 张量，一个算子在 CUDA 键上只有一个实现；
- **后注册的覆盖先注册的**：一个键上只能挂一个实现，没有「排第几」。

对训练框架来说这通常够用：一个算子在一个设备上有一个实现，按形状挑算法的事交给 [cuBLAS](# "tip: NVIDIA 的矩阵乘法库。同一个矩阵乘有多种分块算法，cuBLAS 按矩阵形状在库内部挑一种，调用者看不到。") 内部的启发式。可 `rms_norm` 在同一块 H100 上有 `native` 和 `vllm_c` 两个能用的实现（Blackwell 上还有 `oink`），哪个更快取决于开不开编译，能不能用取决于参数。**DispatchKey 只能回答「这是什么张量」，回答不了「这次用哪个实现」**，所以 vLLM 在它上面又加了一层按策略选择的机制。

`torch.ops.vllm_ir.rms_norm` 自己也是 PyTorch 算子，实现注册在别名键 `CompositeExplicitAutograd` 上。别名键在表里没有自己的列，注册时 PyTorch 把这个函数填进它代表的每个后端格（CPU、CUDA……），所以不管张量在哪个设备上，查到的都是 `IrOp._inner_call`，真正的选择在那里面做（别名键的规则见[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#3-dispatcher-与-dispatchkey按设备挂实现)）。

把本文涉及的两个 PyTorch 算子在 Dispatcher 里登记的内容列出来：

| 算子 | DispatchKey | 挂的实现 | 谁注册的 |
|---|---|---|---|
| `vllm_ir::rms_norm` | 每个后端键（注册在别名键 `CompositeExplicitAutograd` 上） | `IrOp._inner_call`：再按优先级表选 provider | `IrOp.__init__` 里的 `lib.impl` |
| ^^ | Fake 实现（编译期推形状用，单独登记） | `IrOp._fake_call` → 参考实现 | `IrOp.__init__` 里的 `lib._register_fake` |
| `_C::rms_norm` | `CUDA` | C++ 函数 `rms_norm`，启动 CUDA kernel | `torch_bindings.cpp` 里的 `STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ...)` |

Table: 两个 rms_norm 相关算子在 PyTorch Dispatcher 里的登记

**说明**：

- 每个键只有一格。第二章那个 `[4, 4096]` 的 CUDA 张量调用 `_C::rms_norm`，Dispatcher 查到 `CUDA` 这一格，就是那个 C++ 函数，没有第二个候选；
- `vllm_ir::rms_norm` 每个后端格里都是同一个函数，等于告诉 Dispatcher「这个算子你不用选，交给我」。vLLM 的选择层就挂在这里；
- 为什么是 `CompositeExplicitAutograd` 而不是 `CompositeImplicitAutograd`：差别不在 Dynamo 捕获的第一张图，而在 AOTAutograd 把图降成 ATen、做分解的时候。AOTAutograd 只拆有 `CompositeImplicitAutograd` 实现的算子，注册在 Implicit 上会被展开成 `pow`、`mean` 这些原语；注册在 Explicit 上的找不到可拆的实现，整个保留成一个节点，能留到 vLLM 的 lowering pass 来替换。`IrOp.__init__` 旁边的源码注释写的就是这个理由。

`vllm_ir::rms_norm` 这一行的函数，不是每次调用都会被执行。按「谁在调、传的是什么张量」分三种调用方式：

| 调用方式 | 什么时候发生 | 经不经过这一行 | `IrOp._inner_call` 执行吗 |
|---|---|---|---|
| 不开编译，torch wrap 关（默认） | 第二章第 2 节那样逐行执行 | 不经过：`__call__` 直接调用 `_inner_call` | 执行，但不是 Dispatcher 调的 |
| 编译时追踪，Fake 张量 | 开编译时 Dynamo 和 AOTAutograd 追踪模型 | 经过：Dynamo 调用 Fake 实现推形状；AOTAutograd 查这一行有没有 Implicit 实现，没有就不拆 | 不执行 |
| torch wrap 开，真张量 | 不开编译时部署者手动打开 torch wrap；测试对 `torch.ops.vllm_ir.rms_norm` 跑 `opcheck`；开编译但 lowering 没换掉这个节点（日志里有 `Failed to lower vLLM IR ops`），节点留到了运行时 | 经过：按 `x` 的 `CUDA` 键查到 CUDA 格 | 执行：由 Dispatcher 调用，再按优先级表选 provider |

Table: vllm_ir::rms_norm 这一行在三种调用方式下是否被查到、是否执行（vLLM v0.28.0）

**说明**：默认配置下只出现前两种：不开编译时根本不查这一行，开编译时只在编译期查它的 Fake 实现，运行时节点已被 lowering 换掉。第三种是这一格真正被执行的情形，正常部署里只在 lowering 失败时出现，排障时要留意（[第八章第 4 节](#4-症状三数值对不上)）。

> [!NOTE] Java 经验参照：JDBC 的 Driver 与 DriverManager
>
> 契约加多个实现加按顺序挑选，Java 后端工程师在 JDBC 里见过：`java.sql.Driver` 是契约，各家数据库的驱动是实现，`DriverManager.getConnection` 按注册顺序逐个问 `acceptsURL`，用第一个接受的。`IrOp.dispatch` 按优先级表逐个问 `supports_args`，用第一个返回真的，是同一个结构。
>
> 对不上的地方有两处。第一，JDBC 驱动之间没有「参考实现」和「容忍度」：一个驱动返回的结果要么对要么错，而两个 RMSNorm kernel 的输出本来就差几个最低位，「对」要靠一张按数据类型分档的容忍度表来定义。第二，`DriverManager` 不检查驱动的方法签名，签名不对要到调用时才暴露；`IrOpImpl` 在注册时就把 schema 逐字比对了。

## 四、与编译器的接口

> **为什么 `supports_args` 只能看形状、数据类型和步长，不能看张量里的数值？[^q3]**

开编译时，算子要回答编译器的两个问题：我输出什么形状、什么类型（不然 Dynamo 没法继续往下追踪）；我在图里应该被换成什么（不然 Inductor 拿到的是一个不透明的调用）。「不透明」指 Inductor 看不到算子内部，只能在生成的代码里原样调用它，没法把它和前后的运算融合，[第六章](#六不透明算子的代价)专门讲代价。

### 1. Fake 实现：只推形状，不算数值

Dynamo 追踪模型时，张量都是 Fake 张量：只有形状、数据类型、设备和步长，没有数据。遇到 `torch.ops.vllm_ir.rms_norm` 这个节点，Dynamo 调用它注册的 Fake 实现，拿到一个同样是 Fake 的输出，继续往下追。

![运行时的真张量与编译期的 FakeTensor](/img/in-post/anatomy-of-an-operator-fake-tensor.svg)

**说明**：

- 两列的元数据完全一样，FakeTensor 连 `device` 都报告 `cuda:0`，差别只在数据：真张量在 HBM 上有 32 KiB，FakeTensor 底下是一个不占显存的 meta 存储；
- 在 FakeTensor 上跑 `native`，`pow`、`mean`、`rsqrt` 这些原语只推算输出的形状和类型，不做任何算术，所以编译期不需要 GPU 算一遍；
- 绿色的字段就是 `supports_args` 能读的全部。`vllm_c` 的检查读 `weight.dtype == x.dtype` 和 `variance_size is None`，两列都能答；假设有人写 `x.abs().max() < 100`，在右列上没有数可比，本章第 2 节说明这为什么不允许。

编译期调用这个 Fake 实现的有两处：Dynamo 追踪时一次，AOTAutograd 再追踪一遍时又一次。lowering pass 不调用它，直接读节点上存好的输出 Fake 张量 `meta["val"]`（下一节）。

`IrOp` 默认把 Fake 实现指向 `native` 本身：参考实现只用了 `to`、`pow`、`mean`、`rsqrt` 这些 PyTorch 原语，在 Fake 张量上照样能跑，跑出来的就是正确的输出形状和类型。需要时可以用 `register_fake` 换一个专门的 Fake 实现。**一个用 PyTorch 原语写成的参考实现，同时充当了语义定义、`native` provider 和 Fake 实现三个角色。**

### 2. `VllmIRLoweringPass` 的替换

`VllmIRLoweringPass` 是 vLLM 注册给 Inductor 的一个图 pass，把图里每个 `vllm_ir` 节点换成选中实现的函数体。以 Llama 第一层为例，替换前后的图：

![VllmIRLoweringPass 替换 rms_norm 节点前后的计算图（示意）](/img/in-post/anatomy-of-an-operator-lowering.svg)

**说明**：

- 左栏是 Dynamo 追踪出来的图，取 Llama 第一层：`hidden_states` 之后是一个 `vllm_ir.rms_norm` 节点，之后是 QKV 投影的矩阵乘；
- 中栏是选中 `native` 时的替换结果：一个节点变成参考实现里的八个 PyTorch 原语，Inductor 把这一段融合生成 Triton kernel。前后如果还有加残差、量化这类逐元素操作，也能一起融进去；
- 右栏是假设把优先级表改成 `vllm_c, native` 时的结果：一个 `empty` 加一个 `_C.rms_norm` 外部调用，Inductor 看不进 `_C.rms_norm` 里面，**融合在这里断开**；
- 节点用的是参考实现里的 PyTorch 方法名，Inductor 实际处理的是对应的 aten 算子，名字不完全相同，所以图题标了「示意」。

这个 pass 用 PyTorch Inductor 的模式匹配器找节点：模式就是「一个 `vllm_ir` 算子节点」，每匹配到一个，调用一次 `lower_matched_op`（参数里的 `Match` 就是匹配结果，模式匹配器的工作过程在[第五章第 2 节](#2-一个-pass-的内部模式替换与额外检查)）。每个节点三步：

```python title="vllm/compilation/passes/ir/lowering_pass.py：lower_matched_op（v0.28.0，节选）"
def lower_matched_op(self, match: Match, *args, **kwargs):
    node = match.nodes[0]
    ir_op = get_ir_op(node)

    # !ref fake-dispatch +2
    fake_args = fx.map_arg(node.args, lambda arg: arg.meta["val"])
    ir_op_impl = ir_op.dispatch(*fake_args)
    self.selected_impls[ir_op.name][node.name] = ir_op_impl.provider

    # !ref replace +4
    bound_args = ir_op._py_signature.bind(*node.args)
    bound_args.apply_defaults()
    match.replace_by_example(
        ir_op_impl.func_impl_fn, bound_args.args, run_functional_passes=False
    )
```

节选省略了几处 `assert` 和作者留的 TODO 注释。

**说明**：

- [用 Fake 张量选实现](#fake-dispatch)：`arg.meta["val"]` 是 Dynamo 追踪时记在节点上的 Fake 张量，拿它调用的是和运行时**同一个** `dispatch`。这就是本章开头那个问题的答案：编译期的 `supports_args` 拿到的张量没有数据，所以它只能看元数据；
- [追踪选中实现的函数体并替换节点](#replace)：`replace_by_example` 把 `func_impl_fn` 在示例参数上追踪一遍，得到一段子图，换掉原来的节点。参数先补齐默认值，因为节点上记录的参数可能省略了带默认值的那几个；
- pass 结束时检查图里还有没有残留的 `vllm_ir` 节点，有就告警「Failed to lower vLLM IR ops」。

### 3. 选中 `native` 时融合省了什么

选中 `native` 时，一个 `vllm_ir.rms_norm` 节点被换成参考实现的八个原语。假设不融合、一个原语一个 kernel 地跑，每个 kernel 都要把整块数据从显存（HBM）读进来、再写回去，中间结果全留在 HBM 里：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：参考实现逐个执行时留在 HBM 里的中间张量，与融成一个 kernel 后（[4, 4096] bf16）
flowchart TB
    subgraph SEP["逐个执行：8 个 kernel，方框都是 HBM 里的张量"]
        direction TB
        X["<b>x</b><br/>• [4, 4096] bf16，32 KiB"]
        XF["<b>x 的 fp32 副本</b><br/>• 64 KiB"]
        SQ["<b>逐元素平方</b><br/>• 64 KiB"]
        MS["<b>每行均方</b><br/>• 4 个 fp32，16 B"]
        RS["<b>缩放系数</b><br/>• 4 个 fp32，16 B"]
        Y["<b>归一化结果</b><br/>• fp32，64 KiB"]
        YB["<b>转回 bf16</b><br/>• 32 KiB"]
        WT["<b>weight</b><br/>• 4096 个 bf16，8 KiB"]
        O["<b>输出</b><br/>• [4, 4096] bf16，32 KiB"]
        X -- "① to(float32)" --> XF
        XF -- "② pow(2)" --> SQ
        SQ -- "③ mean(-1)" --> MS
        MS -- "④ add(1e-5)、⑤ rsqrt" --> RS
        RS -- "⑥ mul" --> Y
        XF -- "⑥ 再读一遍 64 KiB" --> Y
        Y -- "⑦ to(bfloat16)" --> YB
        YB -- "⑧ mul" --> O
        WT -- "⑧" --> O
    end
    subgraph FUSED["融成一个 kernel"]
        direction TB
        FI["<b>HBM 里的输入</b><br/>• x 32 KiB、weight 8 KiB"]
        FK["<b>一个 kernel</b><br/>• 转 fp32、平方、求均值、rsqrt、两次乘<br/>• 中间值留在寄存器里，不写回"]
        FO["<b>HBM 里的输出</b><br/>• 32 KiB"]
        FI --> FK
        FK --> FO
    end
```

**说明**：

- 「逐个执行」一栏里每条边是一个 kernel，每个方框是这个 kernel 写回 HBM、下一个 kernel 再读进来的张量。fp32 的中间张量是 bf16 的两倍大，`x` 的 fp32 副本还要被 ⑥ 再读一遍；
- 「融成一个 kernel」一栏把八步放进一个 kernel，「逐个执行」一栏中间的六个方框都不再落到 HBM；
- 逐个执行的读写量按下表算；融合后实际读写多少，要看 Inductor 生成的代码。

按 `[4, 4096]` 逐个算一遍账：

| 原语 | 读 | 写 |
|---|---:|---:|
| `to(float32)` | 32 KiB（bf16） | 64 KiB（fp32） |
| `pow(2)` | 64 KiB | 64 KiB |
| `mean(-1)` | 64 KiB | 16 B（4 个数） |
| `add(1e-5)`、`rsqrt` | 16 B | 16 B |
| `mul`（乘缩放系数） | 64 KiB | 64 KiB |
| `to(bfloat16)` | 64 KiB | 32 KiB |
| `mul(weight)` | 32 KiB + 8 KiB | 32 KiB |
| **合计：8 个 kernel** | **约 328 KiB** | **约 256 KiB** |
| **手写 CUDA kernel：`x` 读两遍，`weight` 读一遍** | **72 KiB** | **32 KiB** |

Table: 参考实现逐个执行与手写 CUDA kernel 的逻辑读写量（[4, 4096] bf16，非实测）

最后一行的 **104 KiB** 是手写 CUDA kernel 的源码账：规约和乘系数各读一遍 `x`，各行访问同一份权重（表里按一份 8 KiB 计），再写一份输出。[《算子的实现路线》](/operator-implementation-routes.html)按主体张量每次读写只计一遍，略去按行摊销项，两处的数字因此不同。缓存会影响实际 HBM 流量，这两种账都不是实测值。Inductor 的读写次数和启动次数要看生成代码或 trace，不能从手写 kernel 推出。它的额外机会是把相邻的加残差、量化并进同一个 kernel，省掉中间结果的单独读写。对这组小形状，584 KiB 除以 H100 的峰值带宽 3.35 TB/s 不到 0.2 µs，这只是带宽估算；比较性能还要看启动次数。

### 4. 编译缓存键

vLLM 会把编译结果缓存到磁盘，下次启动直接加载。如果有人改了优先级表，或者改了某个 provider 的源码，旧的缓存就可能是用错的实现编出来的。缓存分两层，各有自己的键，两层都把这两样东西算了进去：

| 缓存 | 键由什么组成 | 和 IR 算子有关的部分 |
|---|---|---|
| vLLM 的编译缓存目录：`~/.cache/vllm/torch_compile_cache/<键>/` | 四个哈希合成一个键，取前 10 位当目录名：<br/>`env`：`vllm/envs.py` 登记的环境变量<br/>`cfg`：`VllmConfig.compute_hash()`<br/>`comp`：Inductor 的配置<br/>`code`：Dynamo 追踪过的源文件内容 | `cfg` 里包含 `IrOpPriorityConfig.compute_hash()`：各 IR 算子的优先级表和 provider 源文件的哈希 |
| Inductor 对每段图的编译缓存 | 图本身、Inductor 配置，以及挂进来的自定义 pass 的 `uuid()` | `PostGradPassManager.uuid()` 拼上每个 pass 的 `uuid()`，其中 `VllmIRLoweringPass.uuid()` 见下图 |

Table: 两层编译缓存的键（vLLM v0.28.0，`vllm/compilation/backends.py`、`vllm/compilation/passes/pass_manager.py`）

四个哈希会在 debug 日志里打印成 `torch.compile cache factors: env=… cfg=… comp=… code=… dir=…`，第八章第 5 节靠它查重编译。`VllmIRLoweringPass.uuid()` 拼出来的字符串由三段组成，中间用 `|` 隔开：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：VllmIRLoweringPass.uuid() 的三段与各自的来源（H100，开编译）
flowchart TB
    U["<b>uuid() = 第一段 | 第二段 | 第三段</b>"]
    P1["<b>第一段：pass 自身</b><br/>• InductorPass.uuid()：本 pass 类源码的哈希"]
    P2["<b>第二段：每个 IR 算子的优先级表</b><br/>• rms_norm=native<br/>• fused_add_rms_norm=native"]
    P3["<b>第三段：表里每个 provider 的 uuid()</b><br/>• native：vllm/ir/ops/layernorm.py 全文的 SHA-256<br/>• 表里有 vllm_c 时：vllm/kernels/vllm_c.py 全文的 SHA-256"]
    U --> P1
    U --> P2
    U --> P3
```

**说明**：

- **第一段**是所有 Inductor pass 都有的：pass 类自己的源码变了，缓存作废；
- **第二段**是每个 IR 算子当前的优先级表，例如 `rms_norm=native`；
- **第三段**是表里每个 provider 的 `uuid()`，它是这个 provider 所在**源文件内容的哈希**。

`env` 那一项是 vLLM 在 `vllm/envs.py` 里登记的环境变量（除去一份与编译无关的忽略清单），经 `envs.compile_factors()` 算出，所以 `VLLM_USE_OINK_OPS` 这类变量变了，缓存同样作废。

`cfg` 里的 `IrOpPriorityConfig.compute_hash()` 也把同样的 provider 哈希算了进去。源码注释给了原因：provider 的函数对 Dynamo 不可见（torch wrap 开着，Dynamo 不进函数体），不会出现在 `code` 那一项依据的「追踪过的文件」列表里，只能手动加进去。改一行 provider 源码，缓存自动作废，代价是同一个文件里任何无关的改动也会让缓存作废。

拿两个改动试一下：

1. 部署者加上 `--ir-op-priority.rms_norm=vllm_c`：第二段从 `rms_norm=native` 变成 `rms_norm=vllm_c,native`，第三段多出 `vllm_c.py` 的哈希，旧缓存不命中，重新编译，这次 lowering 换上 `_C.rms_norm`；
2. 有人只在 `vllm/ir/ops/layernorm.py` 里改了一行注释：语义没变，但文件哈希变了，第三段跟着变，同样重新编译一次。这是用「整个文件的哈希」代替「函数的语义」付出的代价。

## 五、vLLM 的融合 pass

从这里起不再跟踪刚才那次无残差的 `rms_norm`。为了看清 vLLM 怎样把相邻的算子一起换掉，改用[《算子的实现路线》](/operator-implementation-routes.html)里的三步：加残差、RMSNorm、静态 FP8 量化。场景是 FP8 静态量化的 Llama 3 8B，一步 decode 有 64 个请求，`hidden_states` 和 `residual` 都是 `[64, 4096]` 的 bf16；下文的 T 表示这一步的 token 数。

> [!NOTE] 背景：FP8 量化与量化粒度
>
> FP8 线性层要求输入也是 FP8，所以 RMSNorm 的 bf16 输出要先量化：除以一个 scale 把数压进 FP8 能表示的 ±448 以内，截断，再转成 FP8。scale 的粒度决定一个 scale 管多少个数：
>
> | 粒度 | 一个 scale 管多少数 | scale 怎么来 | 本文出现在哪里 |
> |---|---|---|---|
> | 静态 per-tensor | 整个激活张量 | 离线标定好的常数，运行时不算 | 本章的例子 |
> | 动态 per-token | 每行（每个 token）一个 | 每次前向对每行求绝对值最大值 | 第 2 节的模式计数 |
> | 按组 / 块量化 | 每行里每 128 个数一组 | 每次前向对每组求绝对值最大值 | 第 4 节的「FP8 块量化」部署 |
>
> Table: FP8 激活量化的三种粒度
>
> 三种粒度的 scale 形状图在[《算子的实现路线》](/operator-implementation-routes.html#1-原语组合参考实现本身就能跑)；FP8 格式本身和 kernel 层的做法在[《量化与融合 kernel——推理系统的其余部分》](/quantization-and-fused-kernels.html#2-scale-的三种粒度与-epilogue)。NVFP4 是 NVIDIA Blackwell 支持的 4 位浮点格式，第 4 节的一种部署用到。

> **Inductor 已经会融合，vLLM 为什么还要自己维护一批融合 pass？[^q4]**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：加残差、RMSNorm、静态 FP8 量化三步的数据流与三种跑法（Llama 3 8B，64 个请求的 decode）
flowchart TB
    IN["<b>输入</b><br/>• x：上一个子层的输出，[64, 4096] bf16<br/>• residual：残差旁路，[64, 4096] bf16"]
    S1["<b>① s = x + residual</b>"]
    S2["<b>② n = RMSNorm(s, weight)</b><br/>• 每一行各自归一化"]
    S3["<b>③ q = static_fp8_quant(n, scale)</b><br/>• scale 是预先定好的常数"]
    RO["<b>s：新的 residual</b><br/>• 沿残差旁路传给下一次加残差"]
    QO["<b>q：[64, 4096] FP8</b><br/>• 送给下一层的线性计算"]
    IN --> S1
    S1 --> S2
    S1 -- "第二个输出" --> RO
    S2 --> S3
    S3 --> QO
    subgraph RUN["同一段计算的三种跑法"]
        direction LR
        R1["<b>拆开跑</b><br/>• 每一步各自启动 kernel<br/>• s、n 都写回 HBM"]
        R2["<b>Inductor 融合</b><br/>• 三步都是 PyTorch 原语时<br/>• 生成一个 Triton kernel"]
        R3["<b>vLLM 的融合 pass</b><br/>• 换成一个手写的融合算子<br/>• _C.fused_add_rms_norm_static_fp8_quant"]
    end
    QO ~~~ RUN
```

**说明**：

- ① 有两个输出：`s` 既是 ② 的输入，又要作为新的 `residual` 传下去，所以融合以后的算子也得把 `s` 写回去；
- ② 对每一行做归一化，`weight` 是 4096 个 bf16；③ 用预定的 `scale` 量化，FP8 输出 `q` 送给下一层的线性计算；
- 下面三种跑法是本章比较的对象。CUDA Graph 决定怎样回放这些 kernel，并不替它们做融合。

vLLM 的融合 pass 是一批注册给 Inductor 的图改写。改写的方式不止一种：本章跟踪的 `RMSNormQuantFusionPass` 把匹配的子图换成一个手写的融合算子；`SequenceParallelismPass` 则改写多卡之间的通信（把一次 [all-reduce](# "tip: 多卡集合通信：每张卡各有一份部分和，all-reduce 之后每张卡都拿到全部相加的结果。张量并行每层要做两次，见《Multi-GPU：一张卡不够时如何扩展？》。") 拆成 reduce-scatter 和 all-gather 两步，中间的 RMSNorm 每张卡只算自己那一份），并不换成融合算子。下面先看它们在编译流程里的位置和一个 pass 的内部，再看一共有哪些、默认打开哪些。

### 1. pass 的执行顺序：先融合，再 lowering

先看 vLLM 的 pass 在 `torch.compile` 整条流水线里跑在哪一段。`torch.compile(model, backend=...)` 可以换编译后端，vLLM 传进去的是自己的 `VllmBackend`；它在 Dynamo 之后接手，切图，再把每一段交给 Inductor 编译，并在 Inductor 里挂了两个钩子：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一次 torch.compile 的流水线，以及 vLLM 在其中插手的三处（vLLM v0.28.0、PyTorch v2.14.0）
flowchart TB
    PY["<b>模型的 Python 代码</b><br/>• LlamaForCausalLM.forward"]
    DY["<b>① 前端：Dynamo</b><br/>• 追踪 Python 字节码<br/>• 得到一整个前向的 FX 图，节点是 torch 函数和 vllm_ir 算子"]
    subgraph VB["vLLM 的编译后端 VllmBackend"]
        direction TB
        SP["<b>② vLLM 切图：split_graph</b><br/>• 在 splitting_ops（attention、KV 写入）处切开<br/>• 32 层切出 33 段要编译的图"]
        subgraph IND["每一段交给 Inductor 编译（standalone_compile）"]
            direction TB
            PRE["<b>③ vLLM 的 pre-grad pass</b><br/>• VllmIRInplaceFunctionalizationPass<br/>• 挂在 Inductor 的 pre_grad_custom_pass 钩子上"]
            AOT["<b>④ 中端：AOTAutograd</b><br/>• 降成 ATen 算子的图<br/>• 函数化：原地修改包进 auto_functionalized<br/>• 推理只生成前向图"]
            PG1["<b>⑤ Inductor 自己的 post-grad 改写</b><br/>• 删死节点、内置的模式替换等"]
            PG2["<b>⑥ vLLM 的 PostGradPassManager</b><br/>• 挂在 post_grad_custom_post_pass 钩子上<br/>• 融合 pass，最后 VllmIRLoweringPass（下一张图）"]
            LOW["<b>⑦ 后端：Inductor 生成代码</b><br/>• 把图降成 Inductor 内部的循环级 IR<br/>• 合并逐元素和规约，写出 Triton 源码"]
            PRE --> AOT
            AOT --> PG1
            PG1 --> PG2
            PG2 --> LOW
        end
        SP --> PRE
    end
    TR["<b>⑧ Triton 编译器</b><br/>• Triton 源码编成 GPU 机器码"]
    PY --> DY
    DY --> SP
    LOW --> TR
    classDef vllm fill:#fff3e0,stroke:#b45309
    class SP,PRE,PG2 vllm
```

**说明**：

- 橙色的三处是 vLLM 的代码，其余是 PyTorch 的。切图在 `VllmBackend.__call__` 里（`vllm/compilation/backends.py` 的 `split_graph`），作用在 Dynamo 交来的图上，还没经过 AOTAutograd。切口是 attention 和 KV cache 写入（KV cache 在本章第 3 节解释）。切图是为了让 CUDA Graph 能分段捕获、把 attention 留在图外，切口和它对融合的限制在[第七章](#七与-cuda-graph-的配合)；两个 pass 是通过 Inductor 的配置项挂进去的（同一文件里设置 `pre_grad_custom_pass` 和 `post_grad_custom_post_pass`，这几个钩子见[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html#8-自定义图-passpre-grad-与-post-grad-两个钩子)），在 Inductor 内部跑；
- 本章讲的融合 pass 都在 ⑥。名字里的 post-grad 指 AOTAutograd（求导图那一步）之后，pre-grad 指它之前；
- ⑥ 卡在这个位置，是因为前后两头都不合适。在它之前（①、②），图里还是 Python 层面的 torch 函数，同一个计算有多种写法，模式不好写；④ 之后图已经统一成 ATen 算子，原地修改也统一包成了 `auto_functionalized`，一个模式就能认出一段计算。在它之后（⑦），Inductor 把图降成循环级的 IR，「加残差 + RMSNorm + 量化」已经拆成一圈圈循环，再也认不出来；
- 用本章的三步举例：到 ⑥ 时，图里是一个 `vllm_ir.fused_add_rms_norm` 节点加一个静态 FP8 量化节点，`RMSNormQuantFusionPass` 认出这一对，换成 `_C.fused_add_rms_norm_static_fp8_quant`；不开这个 pass 时，`VllmIRLoweringPass` 把 IR 节点展开成原语，到 ⑦ 由 Inductor 和量化一起融成 Triton kernel。

⑥ 里面各个 pass 的先后，是下面这张图。AOTAutograd 之后的图是函数式的：每个节点只读输入、产生新的输出，不改写任何已有张量，编译器才能放心地重排、融合、复用内存（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html#4-词汇下降与函数化)）。原地修改输入的算子因此被包进一个叫 `auto_functionalized` 的高阶算子（参数里接收另一个算子的算子），它的语义是「先拷贝要改的输入，再让算子改拷贝，返回拷贝」，第六章第 2 节有缓冲区图：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM 的自定义 pass 在 Inductor 编译流程中的位置
flowchart TB
    D["<b>Dynamo 追踪出的 FX 图</b><br/>• vllm_ir.fused_add_rms_norm.maybe_inplace 等节点"]
    P0["<b>VllmIRInplaceFunctionalizationPass（pre-grad）</b><br/>• maybe_inplace 换回默认重载，图变成函数式"]
    P1["<b>按 PassConfig 开关依次跑的融合 pass</b><br/>• NoOpEliminationPass、序列并行、all-reduce 融合<br/>• RMSNorm + 量化、激活 + 量化、RoPE、attention + 量化"]
    P2["<b>PostCleanupPass</b><br/>• 清掉融合留下的死节点"]
    P3["<b>VllmIRLoweringPass</b><br/>• 剩下的 vllm_ir 节点按优先级换成选中实现的函数体"]
    P4["<b>UnsafeCloneEliminationPass、PostCleanupPass</b><br/>• 去掉多余的 clone 与死节点"]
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

- **pre-grad 那一步**：`maybe_inplace` 重载允许改写输入，带着它的图不是函数式的。`VllmIRInplaceFunctionalizationPass` 在 AOTAutograd 之前把它换回签名相同的默认重载，并检查被「捐出」的输入之后确实没人再用；省下的拷贝由最后的 `FixFunctionalizationPass` 还回来；
- **融合 pass 在 `VllmIRLoweringPass` 之前**。所以模式里写的是 IR 算子 `vllm.ir.ops.fused_add_rms_norm`，匹配的是图里的 `vllm_ir` 节点，而不是某个 provider 的函数体。模式和优先级表因此互不依赖：不管优先级表选的是 `native` 还是 `vllm_c`，模式都认得出这一段；
- 匹配上的子图被换成手写的融合算子，图里就没有这个 IR 节点了，lowering 也就不会再处理它；没匹配上的 IR 节点才按优先级表 lowering；
- `PostGradPassManager.uuid()` 把每个 pass 的 `uuid()` 和 `PassConfig` 的哈希拼进编译缓存键，开关一变，旧的编译结果作废。

把这段图代进去，看两种配置下每一步之后图里剩下什么节点。左边是开编译的默认配置，右边是部署者在 `custom_ops` 里写了 `+quant_fp8`（打开手写的 FP8 量化），`fuse_norm_quant` 因此打开：

![同一段图在 vLLM 各个 pass 之后的节点：默认配置与打开 quant_fp8](/img/in-post/operator-implementation-routes-pass-stages.svg)

**说明**：

- 默认配置下，融合 pass 一个都没跑，所有活都留给 lowering 和 Inductor：lowering 把 IR 节点展开成 11 个原语，加上量化的 5 个，正好是[《算子的实现路线》](/operator-implementation-routes.html#2-编译器生成inductor-把原语融成一个-kernel)里那张 16 个节点的图；
- 打开 `quant_fp8` 后，量化在 Dynamo 追踪时就是一次 `_C.static_scaled_fp8_quant` 调用，Inductor 看不进去。融合 pass 抢在 lowering 之前把 IR 节点和它一起换掉，lowering 就没有活了；
- 右边最后一步的 `FixFunctionalizationPass` 去掉了 `auto_functionalized` 的拷贝语义，Inductor 看到的是一次原地调用，不生成 kernel。两边最后都是一个 kernel，只是一个由编译器写、一个由人写。

### 2. 一个 pass 的内部：模式、替换与额外检查

`RMSNormQuantFusionPass` 处理这一章的例子。它在构造时登记一批（模式函数，替换函数）对，调用时对整张图做一次模式匹配。匹配到一处时，图上发生的变化是：

![RMSNormQuantFusionPass 在 FX 图上的匹配与替换（示意）](/img/in-post/operator-implementation-routes-pattern-replace.svg)

**说明**：

- 上方是 pass 持有的 `PatternMatcherPass` 对象，所有模式都登记在它里面；
- 左栏红框是匹配到的子图：一个 IR 节点、两个 `getitem`、一个 `auto_functionalized` 包着的量化算子。前提是量化走的是手写算子（`quant_fp8` 这个 CustomOp 打开）；它关着时，量化匹配器改用原语版本的模式，替换结果相同；
- 右栏绿框是替换成的子图：一个 `auto_functionalized` 节点，从它取出 FP8 的 `out` 和新的 `residual`。四个输入、两个输出都没变，图的其余部分不受影响；
- 图里节点的参数做了简化（省略了 `result` 的分配节点），所以图题标了「示意」。

模式和替换在源码里是两个 Python 函数，注册时一起交给 `register_replacement`：

```python title="vllm/compilation/passes/fusion/rms_quant_fusion.py：FusedAddRMSNormStaticQuantPattern.register（v0.28.0，节选）"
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

节选去掉了类型注解和 `inputs` 的构造（几个形状为 `(5, 16)` 的空 bf16 张量，只用来把模式函数追踪成图）。

**说明**：

- [模式](#pat)是用 IR 算子和量化匹配器写成的一段 Python，`register_replacement` 用示例输入把它追踪成一个小图，再到模型的大图里找同构的子图；
- [替换](#rep)分配 FP8 输出，调用 `FUSED_OP`，也就是 `torch.ops._C.fused_add_rms_norm_static_fp8_quant`。这个算子原地写 `result` 和 `residual`，所以用 `auto_functionalized` 包一层，保持图是函数式的；
- [注册时](#reg)带一个 `extra_check`：输入和权重的数据类型不同就不替换，因为手写 kernel 不支持混合类型，源码在这里留了一个 TODO；
- `self.epsilon` 是模式里的**常量**。`__init__` 只对 1e-5 和 1e-6 两个值各注册一遍，每个 epsilon 注册 4 个 per-tensor / per-token 模式，加上 group 量化的 32 个（2 种分组大小 × 3 个布尔选项的 8 种取值 × 有无残差），两个 epsilon 合计 72 个模式。一个 `rms_norm_eps` 是 1e-8 的模型，这个 pass 一个也匹配不上。

从注册到替换，PyTorch Inductor 的模式匹配器（`torch/_inductor/pattern_matcher.py`）按下面的步骤工作：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个模式从注册到替换的过程（RMSNormQuantFusionPass，PyTorch v2.14.0 的模式匹配器）
flowchart TB
    R["<b>注册：构造 pass 时做一次</b><br/>• 用 (5, 16) 的空 bf16 张量把 pattern 追踪成小图<br/>• 按小图输出节点调用的算子登记进 PatternMatcherPass"]
    A["<b>apply：每次编译时对整张图做一次</b><br/>• 只看大图里调用同一个算子的节点<br/>• 从后往前，逐个往上对照小图"]
    M{"结构和常量相同？"}
    X{"extra_check？"}
    P["<b>替换</b><br/>• 把 replacement 追踪成图，接到原来的输入和输出上<br/>• 原来那几个节点从图里去掉"]
    S["<b>这个位置不动</b><br/>• 留给 lowering 和 Inductor"]
    R --> A
    A --> M
    M -- "是" --> X
    M -- "否：例如 epsilon 是 1e-8" --> S
    X -- "是" --> P
    X -- "否：dtype 不同" --> S
```

**说明**：

- 小图用 `(5, 16)` 追踪，大图里是 `[64, 4096]`，照样能匹配：对照的是每个节点调用哪个算子、输入接在谁身上，张量的形状不比；
- 常量要比：`epsilon` 作为常量写进了小图，所以 Llama 3 8B 的 1e-5 能匹配上为 1e-5 注册的模式，1e-8 两个模式都匹配不上；
- 一个模式可能在一张图里匹配很多处。32 层的模型，每层的 `post_attention_layernorm` 和第二层起的 `input_layernorm` 各是一处。

### 3. 13 个文件、18 个 pass 类

`vllm/compilation/passes/fusion/` 下除去 `__init__.py` 和放公共匹配器的 `matcher_utils.py`，有 13 个文件，定义了 18 个 pass 类。它们融合的大多是 Llama 一层里相邻的两三步。按一层的执行顺序排，各 pass 管的是哪几步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Llama 解码层里各融合 pass 作用的位置（张量并行、FP8 量化）
flowchart TB
    A["<b>all-reduce → 加残差 + RMSNorm → 量化</b><br/>• 上一层 down_proj 的部分和在这里相加<br/>• AllReduceFusionPass、RMSNormQuantFusionPass"]
    B["<b>qkv_proj → RoPE → 写 KV cache</b><br/>• RopeKVCacheFusionPass（ROCm）<br/>• 有 QK-Norm 的模型还有 QKNormRoPEFusionPass"]
    C["<b>attention → 输出量化</b><br/>• AttnQuantFusionPass、MLAAttnQuantFusionPass"]
    D["<b>o_proj → all-reduce → 加残差 + RMSNorm → 量化</b><br/>• AllReduceFusionPass、RMSNormQuantFusionPass<br/>• 这一章的例子在这里"]
    E["<b>gate_up_proj → SiLU × up → 量化</b><br/>• ActivationQuantFusionPass"]
    F["<b>down_proj → all-reduce</b><br/>• 交给下一层开头的那一格"]
    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
```

**说明**：

- **all-reduce**：张量并行时每张卡只算一部分，`o_proj` 和 `down_proj` 之后要把各卡的部分和加起来，这次集合通信叫 all-reduce。所以 all-reduce 后面紧跟的就是加残差和 RMSNorm，`AllReduceFusionPass` 把三者换成 FlashInfer（一个推理用的 GPU kernel 库）的一个融合算子；
- **RoPE 与 KV cache**：RoPE（Rotary Position Embedding，旋转位置编码）按 token 的位置旋转 q、k 向量；KV cache 是已经算过的 token 的 k、v，存在显存里供后面的 token 做 attention，vLLM 把它切成固定大小的块分页存放。QK-Norm 是 Qwen3 等模型在 RoPE 之前对 q、k 各做一次 RMSNorm；
- **平台名**：ROCm 是 AMD GPU 的软件栈，AITER 是 AMD 给 ROCm 写的推理算子库；XPU 指 Intel GPU。MLA（Multi-head Latent Attention）是 DeepSeek 系模型的 attention 结构，有自己的一组 pass；
- 一层里有 4 处「某某 + 量化」，2 处 all-reduce。哪些 pass 默认打开，第 4 节逐个算。

18 个 pass 类按融合对象分组：

| 融合对象 | pass 类 | `PassConfig` 开关 | 平台 |
|---|---|---|---|
| RMSNorm + 量化 | `RMSNormQuantFusionPass`<br/>`RocmAiterRMSNormQuantFusionPass` | `fuse_norm_quant` | CUDA、XPU<br/>ROCm（AITER） |
| 激活 + 量化 | `ActivationQuantFusionPass`<br/>`RocmAiterSiluMulFp8GroupQuantFusionPass` | `fuse_act_quant` | CUDA、XPU<br/>ROCm（AITER） |
| attention + 量化 | `AttnQuantFusionPass`<br/>`MLAAttnQuantFusionPass` | `fuse_attn_quant` | CUDA、ROCm |
| all-reduce + RMSNorm | `AllReduceFusionPass`<br/>`RocmAiterAllReduceFusionPass` | `fuse_allreduce_rms` | CUDA（FlashInfer）<br/>ROCm（AITER） |
| 序列并行、通信与 GEMM 重叠 | `SequenceParallelismPass`<br/>`AsyncTPPass` | `enable_sp`<br/>`fuse_gemm_comms` | CUDA 等<br/>CUDA |
| QK-Norm、RoPE、KV 写入 | `QKNormRoPEFusionPass`<br/>`QkNormRopeKvCacheFusionPass`<br/>`RopeKVCacheFusionPass`<br/>`MLARoPEKVCacheCatFusionPass` | `enable_qk_norm_rope_fusion`<br/>`fuse_qk_norm_rope_kvcache`<br/>`fuse_rope_kvcache`<br/>`fuse_rope_kvcache_cat_mla` | CUDA 等<br/>ROCm<br/>ROCm<br/>CUDA、ROCm |
| 其他归一化变形 | `AddRMSNormFusionPass`<br/>`RMSNormReshapeFusionPass`<br/>`RocmAiterTritonAddRMSNormPadFusionPass`<br/>`MLADualRMSNormFusionPass` | Transformers 后端的规范化<br/>同上<br/>`fuse_act_padding`<br/>`fuse_mla_dual_rms_norm` | CUDA 等<br/>CUDA 等<br/>ROCm<br/>ROCm |

Table: vllm/compilation/passes/fusion/ 下的 18 个 pass 类（v0.28.0）

**说明**：

- 7 个 pass 只在 ROCm 上用（类名带 `RocmAiter` 的 4 个，加上 `MLADualRMSNormFusionPass`、`QkNormRopeKvCacheFusionPass`、`RopeKVCacheFusionPass`：`PassConfig` 在非 ROCm 平台上会把后三者的开关强制关掉）；
- 第一列的融合对象回答了本章的问题。它们分三类，都是 Inductor 自己做不到的：
  1. **一边是不透明的手写算子**：FP8 / FP4 量化、attention、`silu_and_mul` 的手写版本被打开时，Inductor 看不进去，只能由 pass 把它和邻居一起换成手写的融合 kernel；
  2. **一边是通信**：all-reduce 是 NCCL 或 FlashInfer 的集合通信，Inductor 不会把它和 RMSNorm 合成一个 kernel，`AllReduceFusionPass` 换成 FlashInfer 的 all-reduce + RMSNorm 融合算子；
  3. **一边是引擎私有的状态**：KV cache 的写入是 vLLM 的分页布局，只有 vLLM 自己知道怎样把 RoPE 和写入合在一起。

### 4. 默认打开哪些

`PassConfig` 的开关默认都是 `None`，由优化级别（默认 O2）按函数填值。和这个例子有关的三个开关各由一个函数决定，边上标的是下表里落到这一边的部署：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：O2 下三个融合开关怎样取值，几种部署各落在哪一边（vLLM v0.28.0，CUDA）
flowchart TB
    NF["<b>fuse_norm_quant：三项任一成立</b><br/>• rms_norm 这个 CustomOp 打开<br/>• quant_fp8 这个 CustomOp 打开<br/>• rms_norm 优先级表首项不是 native"]
    AF["<b>fuse_act_quant：三项任一成立</b><br/>• silu_and_mul 这个 CustomOp 打开<br/>• quant_fp8 这个 CustomOp 打开<br/>• 模型是 NVFP4 量化"]
    AR["<b>fuse_allreduce_rms：四项全部成立</b><br/>• 张量并行大于 1<br/>• CUDA 平台<br/>• 装了 FlashInfer<br/>• Hopper（9.0）或 Blackwell 数据中心卡"]
    NFY["<b>RMSNormQuantFusionPass</b>"]
    AFY["<b>ActivationQuantFusionPass</b>"]
    ARY["<b>AllReduceFusionPass</b>"]
    IND["<b>不开 pass</b><br/>• 图里都是原语，交给 Inductor 融合"]
    NONE["<b>不开 pass</b><br/>• all-reduce 与 RMSNorm 各自执行"]
    NF -- "是：FP8 块量化" --> NFY
    NF -- "否：bf16、FP8 静态、NVFP4" --> IND
    AF -- "是：FP8 块量化、NVFP4" --> AFY
    AF -- "否：bf16、FP8 静态" --> IND
    AR -- "是：两卡张量并行" --> ARY
    AR -- "否：单卡" --> NONE
```

```python title="vllm/config/vllm.py：决定融合 pass 是否打开的三个函数（v0.28.0，节选）"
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

节选省略了 `enable_act_fusion` 和 `enable_allreduce_rms_fusion` 的文档字符串，以及后者的 ROCm 分支。

**说明**：

- [RMSNorm + 量化的融合 pass](#nf)（图里左边的框）只在三种情况下打开：`rms_norm` 这个 CustomOp 被打开、`quant_fp8` 这个 CustomOp 被打开、RMSNorm 的优先级表第一项不是 `native`。三者都不成立时，图里的 RMSNorm 和量化都是原语，**交给 Inductor 融合就够了，不需要 pass**；
- [激活 + 量化](#af)同理，多一个条件：NVFP4 模型的 FP4 量化只有手写版本，Inductor 融不了，所以 NVFP4 模型总是打开；
- [all-reduce + RMSNorm](#ar)（图里右边的框）是「且」，而且不看 CustomOp：只要[张量并行](# "tip: Tensor Parallel，TP：把一层的权重切到多张卡上，每层结束时用 all-reduce 把部分和加起来。")大于 1、在 CUDA 上、装了 FlashInfer、是 Hopper（compute capability 9.0）或 Blackwell 数据中心卡，就打开。通信这一类 Inductor 怎样都做不了，所以没有「交给 Inductor」的选项；
- O2 下 `fuse_attn_quant`、`enable_sp`、`fuse_gemm_comms` 的默认值是常量 `False`（源码里的 `IS_QUANTIZED`、`IS_DENSE` 两个占位变量，注释说「目前在所有情况下都设为 False」）。

把这三个函数代进几种常见部署（都用默认的 O2，`custom_ops` 和优先级表都不改）：

| 部署 | `quant_fp8` 是否打开 | `fuse_norm_quant` | `fuse_act_quant` | `fuse_allreduce_rms` | 打开的融合 pass |
|---|---|---|---|---|---|
| bf16 Llama 3 8B，H100 单卡 | 否 | 否 | 否 | 否 | 无 |
| 同上，两卡张量并行，装了 FlashInfer | 否 | 否 | 否 | 是 | `AllReduceFusionPass` |
| FP8 静态 per-tensor（本文场景），H100 单卡 | 否 | 否 | 否 | 否 | 无 |
| FP8 块量化权重，H100 单卡 | 是，自动加 `+quant_fp8` | 是 | 是 | 否 | `RMSNormQuantFusionPass`<br/>`ActivationQuantFusionPass` |
| NVFP4 量化，B200 单卡 | 否 | 否 | 是 | 否 | `ActivationQuantFusionPass` |

Table: 几种部署在 O2 默认配置下打开的融合 pass（vLLM v0.28.0，CUDA）

**说明**：

- 本文的场景在第三行：量化是静态 per-tensor，`quant_fp8` 默认关着，RMSNorm 和量化都是原语，交给 Inductor 融。《算子的实现路线》里的那个手写融合 kernel 在默认部署里用不上；
- 第四行的「自动加」来自 `VllmConfig.__post_init__`，[《算子的实现路线》](/operator-implementation-routes.html#3-例外单点快得多时打开-customop-再用融合-pass-补回来)讲它为什么这样做；
- 第五行：NVFP4 的激活量化只有手写版本，`enable_act_fusion` 对 NVFP4 模型总是返回真。

按这些规则，H100 上用默认配置跑一个 bf16 的 Llama：单卡时 18 个融合 pass 一个都不开，归一化和激活的融合全部由 Inductor 完成；两卡张量并行时只多开 `AllReduceFusionPass`。**vLLM 的融合 pass 补的是 Inductor 的空缺，不是替代 Inductor。**

## 六、不透明算子的代价

> **把一个算子写成手写 kernel、注册成自定义算子，在编译这一侧要付出什么？[^q5]**

### 1. Inductor 怎样对待一个外部调用

`torch.ops._C.fused_add_rms_norm` 这样的自定义算子，Inductor 不知道它的内部，在 Inductor 内部的循环级 IR（不是 vLLM 的 IR 算子）里把它表示成 `FallbackKernel`（「表示 Inductor 不直接支持的算子」），调度时是一个 `ExternKernelSchedulerNode`（[《编译执行与图优化》「融合决策」](/pytorch-compilation-and-graph-optimization.html#3-融合决策)）。

本章用第五章那三步（加残差、RMSNorm、静态 FP8 量化）举例，沿用[《算子的实现路线》](/operator-implementation-routes.html#2-开编译参考实现能被融合)给它们的四种配置编号：

| 编号 | 配置 | 这三步变成什么 |
|---|---|---|
| ① | 不开编译 | 两个手写 kernel：`_C.fused_add_rms_norm`、`_C.static_scaled_fp8_quant` |
| ② | 开编译，默认配置 | 全是原语，Inductor 融成一个 Triton kernel |
| ③ | 开编译，优先级表把 `vllm_c` 排第一，又没有匹配上的融合 pass | lowering 换进外部调用 `_C.fused_add_rms_norm`，量化由 Inductor 单独生成一个 kernel |
| ④ | 开编译，融合 pass 匹配成功 | 一个手写的融合 kernel |

Table: 加残差、RMSNorm、静态 FP8 量化的四种配置（编号沿用《算子的实现路线》）

Inductor 的调度器把图里的每个计算变成一个调度节点：自己能生成代码的是 `SchedulerNode`，外部调用是 `ExternKernelSchedulerNode`，然后两两调用 `_can_fuse` 决定谁和谁合成一个 kernel。把配置 ③ 那一段（前后各带一个 FP8 矩阵乘）放进去：

![配置 ③ 在 Inductor 调度器里的节点与融合判定](/img/in-post/operator-implementation-routes-scheduler-extern.svg)

**说明**：

- 量化的乘倒数、截断、转 FP8 三个原语在 Inductor 降成内部 IR 时就内联成了一个 `Pointwise` 计算，所以只有一个 `SchedulerNode`；
- 它上面和下面都是外部节点，三对相邻节点的 `_can_fuse` 都是 False，量化只能自己成一个 kernel；
- 对比默认配置（配置 ②）：那时图里没有 `_C.fused_add_rms_norm`，加残差和 RMSNorm 也是 `SchedulerNode`，和量化合成一个 kernel，两个矩阵乘之间只有 1 个 kernel。

调度器判断两个节点能不能合并时，对外部节点有两条硬规则，图里三对 `False` 都出自这里：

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

**说明**：

- [外部节点在前](#ext1)：只有用户自己写的 Triton kernel 可以在满足条件时带上后面的逐元素尾巴，CUDA 写的自定义算子一律不融；
- [外部节点在后](#ext2)：不能把任何东西融进去；
- 这就是[《算子的实现路线》](/operator-implementation-routes.html#2-开编译参考实现能被融合)第 ③ 种配置里融合断开的原因：`_C.fused_add_rms_norm` 两头都不能接。

### 2. 四项代价

**1、跨算子融合在这里断开。**

外部调用前后的逐元素操作各自成为独立的 kernel，中间结果必须完整地写回 HBM。按[《算子的实现路线》](/operator-implementation-routes.html)的主体张量单次读写模型，这一项每元素多搬 4 字节、多一次启动。`CustomOp.maybe_compile` 的文档字符串直接提醒了这件事：

```python title="vllm/model_executor/custom_op.py：CustomOp.maybe_compile 的文档字符串（v0.28.0）"
"""
Compile fn if compilation enabled.
Useful for CustomOp instances called from within a torch custom op,
meaning the forward call is hidden from the model-level torch.compile.

NOTE: this does not enable fusion across ops, so opaque custom ops
should still be unwrapped wherever possible.
"""
```

这个方法服务的场景是：一个 CustomOp 被调用的位置本身在一个不透明算子里面（例如 MLA attention 内部的 `QuantFP8`，构造时传 `compile_native=True`），模型级的 `torch.compile` 看不到它，vLLM 就单独编译它的 `forward_native`。这样能把它内部的原语融起来，但它和外面的算子之间仍然隔着那层不透明的边界。所以注释说：**能拆开的不透明算子还是要拆开**。

**2、必须有 Fake 实现。**

Dynamo 追踪时要知道外部调用输出什么形状，否则图在这里断开、回到 Python 执行。这一点[第四章第 1 节](#1-fake-实现只推形状不算数值)讲过：IR 算子用参考实现充当 Fake 实现，免费得到；一个只有 CUDA 实现的手写算子，要额外写一个，并保证它和真实实现推出的形状一致。

**3、原地修改要绕一圈函数化。**

手写 kernel 为了省一次分配，常写成原地修改（`fused_add_rms_norm(Tensor! input, Tensor! residual, ...)`，schema 里的 `Tensor!` 表示这个参数会被改写）。图在 AOTAutograd 之后是函数式的，原地算子被包进 `auto_functionalized`，语义上等于「先拷贝一份再改」：

![原地算子在 auto_functionalized 语义下与还原后的缓冲区](/img/in-post/operator-implementation-routes-functionalization.svg)

**说明**：

- 中间一列的拷贝是 `auto_functionalized` 真正执行时的样子（`torch/_higher_order_ops/auto_functionalize.py` 对要改的参数逐个 `clone`），kernel 改写的是拷贝，原张量不动；
- 配置 ③ 下，32 层的 Llama 每步调用 `_C.fused_add_rms_norm` 64 次（第一层的 `input_layernorm` 不带残差，其余 63 次加上最后的 `model.norm`），不还原就每步多 128 次拷贝；
- 拷贝不会让结果出错，只会变慢，所以漏掉了没有任何报错。

vLLM 用 `FixFunctionalizationPass` 在最后把认识的节点还原成原地调用，省掉拷贝；这个 pass 的文档写着「要还原新的节点，在 `__call__` 的 if-elif 链里加一支」。v0.28.0 里这条链认识 RoPE、`_C.rms_norm`、`_C.fused_add_rms_norm`、几个归一化与量化的融合算子、`_C.silu_and_mul` 系列和 FlashInfer 的 all-reduce 归一化融合算子。**每加一个原地的手写算子，就要记得在这里登记，否则多出来的拷贝没人报错，只是变慢。**

**4、选择结果被固化进编译产物。**

开编译时，用哪个 provider、哪个模式匹配成功，在编译期就定了，写进磁盘缓存。换实现要让缓存失效（vLLM 用优先级表和 provider 源文件的哈希做缓存键）。

### 3. vLLM 接受不透明的地方

不透明并不总是错的。v0.28.0 里有几类算子明确保持不透明，各自回答了「编译器能不能生成」「要不要手写」「断开的融合怎么办」这几个问题：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：v0.28.0 里几类算子在「要不要不透明」上的取舍
flowchart TB
    D1{"编译器能生成这段计算吗"}
    D2{"要不要用手写版本"}
    D3{"断开的融合怎么办"}
    L1["<b>attention</b><br/>• unified_attention_with_output 等 14 个<br/>• 不透明，默认在这里切图（第七章）"]
    L5["<b>留给 Inductor</b><br/>• 参考实现 + 融合<br/>• 开编译时 RMSNorm 的默认"]
    L2["<b>块量化的 FP8 激活量化</b><br/>• 用融合 pass 和 RMSNorm 接回"]
    L3["<b>MoE 层</b><br/>• 路由、排序、grouped GEMM 放进一个 moe_forward"]
    L4["<b>DeepSeek V4 的 mHC 前后处理</b><br/>• 不接，和相邻算子不融合"]
    D1 -- "不能：读写分页 KV cache" --> L1
    D1 -- "能" --> D2
    D2 -- "不要" --> L5
    D2 -- "要" --> D3
    D3 -- "写融合 pass 接回" --> L2
    D3 -- "把相邻计算一起放进算子" --> L3
    D3 -- "不接" --> L4
```

**说明**：

- **attention** 是四类里唯一编译器生成不了的：它要读写分页的 KV cache，还要按 batch 构造元数据；
- 其余三类都是「编译器能生成，但选了手写」，差别在怎样处理断开的融合：块量化的 FP8 激活量化靠融合 pass 接回，MoE 把一整块计算放进一个算子、断点只剩两头，mHC 前后处理不接。

| 算子 | 为什么不透明 | 付出的代价 |
|---|---|---|
| attention（`vllm::unified_attention_with_output` 等 14 个） | 要读写分页 KV cache，按 batch 构造元数据，编译器生成不了 | 默认在这里把图切开，见第七章 |
| [MoE](# "tip: Mixture of Experts，混合专家：一层里有很多个专家 FFN，每个 token 只按路由结果送进其中几个。") 层（`FusedMoE` 经 `vllm::moe_forward` 调用） | 路由、排序、grouped [GEMM](# "tip: General Matrix Multiply，通用矩阵乘。") 放进一个算子，结构稳定、收益大 | 内部的 CustomOp 对模型级编译不可见，`dispatch_forward` 的注释把它列为要单独编译的例子 |
| DeepSeek V4 的 [mHC](# "tip: DeepSeek V4 的 hyper-connections 结构：残差流复制成 hc_mult 份（[T, H] 变成 [T, hc, H]），mHC 前后处理负责在每层前后拆分与合并这几份。") 前后处理（`MHCPreOp`、`MHCPostOp`） | `enabled()` 被改写成恒为真，开编译也在 CUDA 上走 [TileLang](# "tip: 一种用 Python 写 GPU kernel 的 DSL，kernel 在首次调用时 JIT 编译；第七章第 3 节讲它和 CUDA Graph 捕获的关系。") kernel | 和相邻算子之间不融合 |
| 块量化的 FP8 激活量化 | H100 上手写 kernel 更快（《算子的实现路线》） | 需要融合 pass 把和 RMSNorm 的融合接回来 |

Table: vLLM v0.28.0 里保持不透明的几类算子

整层大算子（`FusedMoE`）什么时候值得做，是[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)的问题。这里只需要看到：**不透明是一个要算账的决定**，单点快多少、断开了哪些融合、要不要再写一个融合 pass 接回去，三件事一起算。

> [!NOTE] Java 经验参照：JNI 调用与 HotSpot intrinsic
>
> HotSpot 的 C2 编译器能把调用链上的 Java 方法内联到一起，再做逃逸分析、消除临时对象，这和 Inductor 把原语融成一个 kernel、消除中间张量是同一类优化。一个 JNI 调用对 C2 是不透明的：本地代码本身可能更快，但调用点前后的内联和逃逸分析都在这里中断，传过去的对象也逃逸了。
>
> HotSpot 也有第三条路线：`System.arraycopy`、`String.indexOf` 这类标了 `@IntrinsicCandidate` 的方法，C2 认出调用后换成手写的汇编桩，既有手写代码的速度，又留在 JIT 的视野里。对不上的地方是粒度：intrinsic 替换的是一个方法调用，vLLM 的融合 pass 替换的是一段由几个算子组成的子图，而且换上去的 kernel 和原来的组合在数值上只保证在容忍度内一致，不是逐位相同。

## 七、与 CUDA Graph 的配合

前两章问的是一段计算变成哪些 kernel；现在把视角拉到整步模型执行，问这些调用怎样捕获和回放。仍用上面带残差、接 FP8 量化的那段计算说明切口对融合的影响。

> **vLLM 默认怎样捕获 CUDA Graph，这和融合有什么关系？[^q6]**

### 1. FULL_AND_PIECEWISE：默认的捕获方式

不用 CUDA Graph 时，每个 kernel 都由 CPU 上的 Python 和 C++ 代码一个一个发给 GPU：算参数、选 kernel、调用 CUDA 的启动接口。decode 时一个 batch 只有几十个 token，单个 kernel 在 GPU 上往往只跑一两微秒（《算子的实现路线》算过，64 个请求时三步融合后按峰值带宽估算是 0.55 µs），CPU 发一次命令的时间与之相当甚至更长，GPU 常常在等 CPU。CUDA Graph 的做法是**录一次、放多次**：启动时用一组固定的输入缓冲区把整串 kernel 跑一遍并录下来（捕获），记下每个 kernel、它的启动参数和它读写的显存地址；之后每一步只要把新数据拷进这组缓冲区，再一次调用回放整串 kernel，CPU 一侧只剩一次调用。捕获、回放和 vLLM 怎样按 batch 大小分档录图，[《GPU 执行：如何让每个 Token 算得更快？》](/gpu-execution-kernels-and-graphs.html#2-cuda-graph静态执行图捕获与重放)讲过，本章只讲它和算子、融合的关系。

O2 的默认 `cudagraph_mode` 是 `FULL_AND_PIECEWISE`，`CompilationConfig` 的文档这样描述它：「对 decode batch 捕获完整的图，对 prefill 和 prefill、decode 混合的 batch 做分段捕获」。

分段的切口由 `splitting_ops` 决定。它为 `None` 时默认取 `_attention_ops` 这张表（`vllm::unified_attention_with_output`、`vllm::unified_mla_attention_with_output` 和 Mamba、线性 attention 等，共 14 个），不开 Inductor graph partition（把切分推迟到 Inductor 融合之后的另一种做法，第 2 节讲）时再追加 KV cache 写入的两个算子。`split_graph` 在这些算子处把 Dynamo 的图切成子图：attention 单独成段、不进 CUDA Graph，其余各段**在 Inductor 编译之前**就分开，各自编译、各自捕获。

运行时，`CudagraphDispatcher.dispatch` 按 batch 选模式：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：CudagraphDispatcher.dispatch 按 batch 选择 CUDA Graph 模式
flowchart TB
    B["<b>一个 batch</b><br/>• num_tokens、是否全是 decode"] --> M{"超过捕获上限吗"}
    M -- "是：H100 默认上限 512" --> NO["<b>NONE</b><br/>• 不回放图，各段编译产物直接执行"]
    M -- "否" --> U{"纯 decode 且有完整图吗"}
    U -- "是" --> FULL["<b>FULL</b><br/>• 整个前向一次回放，attention 也在图里"]
    U -- "否：含 prefill" --> PW["<b>PIECEWISE</b><br/>• attention 之间各段分别回放<br/>• attention 在图外执行"]
```

**说明**：

- 上限 512 来自 `_set_cudagraph_sizes`：`min(max_num_seqs × decode 查询长度 × 2, 512)`，H100 80 GB 上 `max_num_seqs` 默认 1024，取到 512（数据中心 Blackwell 上是 1024）。一个 8192 token 的 prefill batch 不用 CUDA Graph，它的 kernel 启动开销相对计算量可以忽略；
- decode batch 每步只有几十到几百个 token，CPU 启动开销占比大，完整图收益最大。完整图要求 attention 后端支持（`AttentionCGSupport`），这是[《推理侧算子》](/inference-side-operators.html)的内容；
- **两种模式用的是同一组编译好的段**：PIECEWISE 给每段各录一张图，段之间的 attention 每次照常执行、不录；FULL 在整个模型外面录一张图，把各段和 attention 一起录进去。含 prefill 的 batch 里每个请求的 token 数各不相同，attention 的输入形状和元数据几乎不重复，录好的图对不上，所以只能 PIECEWISE；纯 decode 的 batch 形状只由请求数决定，可以按档位提前录好完整的图。

录下来的东西回放时不能变，所以每种 batch 大小都要单独录一张图。vLLM 只录一组固定的大小（档位），实际的 batch 向上填充到最近的档位。H100 默认的档位如下：

![H100 默认的 51 个 CUDA Graph 捕获档位与 batch 的落点](/img/in-post/operator-implementation-routes-capture-sizes.svg)

**说明**：

- 档位表由 `VllmConfig._set_cudagraph_sizes` 生成：1、2、4，8 到 248 每隔 8 一档，256 到上限每隔 16 一档，上限的算法见上面流程图后的说明；
- 填充的行是白算的：50 个请求填到 56，这一步多算 6 行，约 12%。档位越密填充越少，但要录的图越多、启动越慢、占的显存越多；
- 本文场景的 64 个请求正好落在一档上，不用填充。

### 2. 切口也是融合的边界

因为分段发生在 Inductor 编译之前，每一段是一张独立的图，融合 pass 和 Inductor 都只在段内工作。**跨过 attention 的融合，在默认配置下做不了。**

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

**说明**：

- 本文的「加残差 + RMSNorm + 量化」在段内，不受影响；
- RoPE 和 KV 写入的融合（`fuse_rope_kvcache`、`fuse_qk_norm_rope_kvcache`）要跨过第一个切口。`set_splitting_ops_for_v1` 在默认切法下会把这两个开关关掉并告警，提示「把 `splitting_ops` 设成空表，或打开 `use_inductor_graph_partition`」；
- attention 输出直接量化成 FP8 的融合（`fuse_attn_quant`）要跨过第二个切口。打开它时，`set_splitting_ops_for_attn_fusion` 把 `splitting_ops` 设成空表，并把 `cudagraph_mode` 改成 `FULL`：图不再分段，所有 batch 都要整图捕获，attention 后端必须支持；
- 另一条出路是 `use_inductor_graph_partition=True`：切分推迟到 Inductor 所有 pass 和融合做完之后，融合看得到整张图，捕获时再把 attention 排除在外。O0 到 O3 的默认值都是 `False`。

### 3. 手写 kernel 要满足的条件

一个手写 kernel 要能进 CUDA Graph，需要满足：

1. **不做主机同步**：kernel 的启动路径上不能读回 GPU 上的数值（`.item()`、按数值分配大小），否则捕获失败；
2. **启动参数在捕获时固定**：grid 大小、指针在回放时不变，所以 batch 大小向上填充到最近的捕获档位（1、2、4、8、16、24……）；
3. **JIT 编译在捕获之前完成**：CuTe DSL、TileLang、Helion 这类在 Python 里写、首次调用时编译的 kernel，不能让第一次编译发生在捕获过程中。vLLM 为此做了预热：skinny GEMM 的 `ShapeDynamicSkinnyGemm` 在捕获前「请求编译测过的配置」（`register_cutedsl_warmup_provider`）；DeepSeek V4 的 mHC 有专门的 `deepseek_v4_mhc_warmup.py`，按 1、2、4…… 一直到 16384 个 token 的档位预编译 TileLang kernel。代价是启动时间。

三个条件放到启动和运行的时间线上：

```mermaid
%% 图：一个 JIT 编译的手写 kernel 从预热、捕获到回放（H100 默认的 51 个档位）
sequenceDiagram
    participant W as vLLM worker
    participant J as JIT 编译器（TileLang、CuTe DSL）
    participant G as CUDA Graph
    W->>J: 预热：按档位各调用一次手写 kernel
    J-->>W: 每种形状编译一次，结果缓存
    W->>G: 捕获：按 51 个档位录图
    Note over W,G: 捕获期间不能 .item()，不能触发编译
    W->>G: 第 1 步 decode，50 个请求：拷入输入，回放 56 档的图
    W->>G: 第 2 步 decode，64 个请求：回放 64 档的图
```

**说明**：

- 预热和捕获都在服务开始接请求之前做完，所以 JIT 类技术栈的代价算在启动时间上；
- 回放时 CPU 只做两件事：把这一步的输入拷进捕获时用的那组缓冲区，调用一次回放。图里录下的 grid 大小、显存地址都不变，这就是条件 2 要求启动参数固定的原因。

## 八、排障：先确认选中了谁，再按症状查

先看进程能不能起来：没开始执行就查启动报错；已经执行，再确认这次调用实际走了哪个 provider，把选错实现和算错、变慢分开查。

### 1. 四个定位手段

四个手段里，两个用来看（debug 日志、`selected_impls`），两个用来改（优先级表、`--enforce-eager`），各自作用在[第二章第 1 节](#1-全貌启动时注册装表之后分两条执行路径)那张图的某一步上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：四个定位手段各作用在一次调用的哪一步
flowchart TB
    PR["<b>改优先级表</b><br/>• --ir-op-priority.rms_norm=native"]
    ST["<b>worker 启动：装表</b>"]
    EGR["<b>不开编译：每次调用的 dispatch</b>"]
    CPL["<b>开编译：lowering pass</b><br/>• 每个图节点选一次<br/>• 命中编译缓存时不跑"]
    EA["<b>--enforce-eager</b><br/>• 同时关掉编译和 CUDA Graph"]
    L1["<b>debug 日志：装表结果</b><br/>• Priority for vllm.ir.rms_norm set to #91;...#93;"]
    L2["<b>debug 日志：被跳过的 provider</b><br/>• Skipping provider ... because it does not support ..."]
    L3["<b>debug 日志与调试器</b><br/>• Selected implementations: ...<br/>• lowering_pass.selected_impls：按节点记录"]
    PR -- "改：装进去的表" --> ST
    ST --> EGR
    ST --> CPL
    EA -- "改：从开编译切到这一边" --> EGR
    ST -. "看" .-> L1
    EGR -. "看" .-> L2
    CPL -. "看" .-> L3
```

**说明**：

- **看**：三条日志各出现在一步上。开编译时 `Skipping provider` 不打印，要看 `Selected implementations`；命中编译缓存时连它也没有，只能用 trace 核对；
- **改**：改优先级表作用在装表这一步，`--enforce-eager` 把执行换到不开编译那一边。两个都是隔离实验，用法和局限见下表后的说明。

| 手段 | 写法 | 看到什么 | 出处（vLLM v0.28.0） |
|---|---|---|---|
| 打开 debug 日志 | `VLLM_LOGGING_LEVEL=DEBUG vllm serve ...` | 装表结果：`Priority for vllm.ir.rms_norm set to [...]`<br/>不开编译时每次被跳过的 provider：`Skipping provider ... because it does not support ...`<br/>开编译时每个算子各选中几次：`Selected implementations: ...` | `IrOp.set_default`<br/>`IrOp.dispatch`<br/>`VllmIRLoweringPass.__call__` |
| 调试 lowering pass | 在调试器里看 `lowering_pass.selected_impls` | 本轮 lowering 中每个图节点选中的 provider；这是 pass 的内部记录，不是服务接口 | `lower_matched_op` |
| 改优先级表 | `--ir-op-priority.rms_norm=native` | 强制这个算子只用参考实现 | `docs/design/vllm_ir.md` 的 Command Line Configuration 一节 |
| 切到 eager | `--enforce-eager` | 同时关闭编译和 CUDA Graph；IR 选择回到每次调用 | `vllm/config/vllm.py` |

Table: 排查一个 IR 算子时用到的四个手段

**说明**：

- `--ir-op-priority.<算子名>=<provider>,<provider>,...` 是命令行写法；用 Python 接口时写在 `KernelConfig(ir_op_priority={"rms_norm": ["vllm_c", "native"]})` 里。部署者写的表排在前面，平台默认表追加在后面（[第三章第 3 节](#3-vllm-按优先级表选)）；
- 切到 `native` 或 eager 都是隔离实验，不是归因证明：前者也可能改变融合，后者还会改变 CUDA 平台的默认优先级。比较编译与 eager 时显式固定优先级；
- `Skipping provider` 只在 `torch.compiler.is_compiling()` 为假时打印。重新做 lowering 时，服务日志里看 `Selected implementations`；如果直接命中编译缓存，可能不跑 lowering，也就没有这条汇总；
- **trace**：本章说的「用 trace 核对」，指用 `torch.profiler` 或 Nsight Systems 录一段时间线，看每一步实际启动了哪些 kernel。选中 `vllm_c` 时能看到手写的 `rms_norm_kernel`，走 Inductor 时是 `triton_` 开头的生成 kernel。这是唯一不依赖日志和缓存状态的办法，工具用法见[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html#1-torchprofiler)，`triton_poi_`、`triton_red_`、`triton_per_` 等前缀分别对应哪种融合，见同篇[「时间线怎么读」](/pytorch-performance-optimization-and-debugging.html#3-时间线怎么读)一节。

### 2. 症状一：进程起不来

报错都出现在加载模型权重之前，先看报错类型：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：进程起不来时按报错类型先查什么
flowchart LR
    S["<b>进程起不来</b><br/>• 还没加载模型权重"]
    Q{"报错类型"}
    A1["<b>ImportError</b><br/>• 先查：单独执行 import vllm._C_stable_libtorch<br/>• 看报错里缺哪个库或符号<br/>• 修在交付"]
    A2["<b>ValueError，信息里并排两份 schema</b><br/>• 先查：两份 schema 差在哪个参数<br/>• 修在实现"]
    A3["<b>AssertionError：All providers in priority …</b><br/>• 先查：优先级表里 provider 名的拼写<br/>• 注册它的包有没有安装、导入<br/>• 修在配置或交付"]
    A4["<b>配置阶段报错</b><br/>• 先查：算子字段名，同一项是否写了两处<br/>• 修在配置"]
    S --> Q
    Q -- "导入扩展" --> A1
    Q -- "注册 provider" --> A2
    Q -- "装表" --> A3
    Q -- "解析配置" --> A4
```

三种和 IR 算子直接相关的报错，发生的位置和原因：

| 报错 | 发生在 | 原因 | 修在哪一层 |
|---|---|---|---|
| `ImportError` | `vllm/platforms/cuda.py` 开头导入 `vllm._C_stable_libtorch` | `.so` 没装上，或者和这台机器的 PyTorch、CUDA 对不上 | 交付：重装与环境匹配的 wheel，或对着当前 PyTorch 重新构建 |
| `ValueError`，信息里并排两份 schema | 导入注册 provider 的模块，`IrOpImpl.__init__` | provider 的签名与参考实现不是逐字相同 | 实现：把 provider 的签名改回与参考实现一致，多出来的参数放进函数体 |
| `AssertionError`：`All providers in priority must be registered implementations.` | worker 启动装表，`_filter_priority_impls` | 优先级表里写了一个没注册的 provider 名：名字拼错，或者注册它的模块没有被导入 | 配置或交付：改名字，或确认注册它的包已安装、已导入 |

Table: 进程起不来时的三种报错

表中的装表断言针对的是**已知算子下面的未知 provider**。如果拼错的是算子字段（如 `--ir-op-priority.rms_nrom=...`），或同一项同时写进 `--kernel-config` 和独立的 `--ir-op-priority`，会更早在配置阶段失败。

前两种在[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#6-一个新-provider-依次经过的四关)里是「第 ① 关」和交付一章的内容。二进制与环境怎样对齐、ABI 怎样审计，在[《依赖、构建与交付》](/dependencies-build-and-delivery.html)。

### 3. 症状二：选错实现或悄悄回退

进程正常，但怀疑没有走想要的 provider。先查它有没有进候选表，再查分发有没有走到它：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：想要的 provider 没被选中时的排查顺序
flowchart TB
    S["<b>对照优先级表</b><br/>• 部署配置 + 平台默认 → 合并表 → 装表日志"]
    Q1{"装好的表里有它吗"}
    Q2{"有本次参数的 Skipping provider 日志吗"}
    A1["<b>查表里的差异</b><br/>• 未加入、平台不支持或被截断"]
    A3["<b>检查到了它，但参数不支持</b>"]
    A4["<b>没有跳过日志，不等于选中了它</b><br/>• 前面的候选可能已接下调用"]
    C["<b>确认实际执行路径</b><br/>• 新编译的选择日志、同输入的候选隔离实验或 trace"]
    S --> Q1
    Q1 -- "没有" --> A1
    Q1 -- "有" --> Q2
    Q2 -- "有" --> A3
    Q2 -- "没有" --> A4
    A3 --> C
    A4 --> C
```

**说明**：

- **装表时被去掉**：H100 上设了 `VLLM_USE_OINK_OPS=1` 就是这种，`oink` 要求 compute capability ≥ 10.0，装好的表里没有它（[第三章第 3 节](#3-vllm-按优先级表选)的四种场景表）。修在配置或环境，不在代码；
- **被 `native` 截断**：部署者把表写成 `oink,native`，平台默认的 `vllm_c` 被追加在 `native` 后面，装表时截掉。想保留平台默认的回退顺序，就不要自己写 `native`；
- **`supports_args` 拒绝**：例如模型的 `weight` 和输入不是同一种数据类型，`vllm_c` 不接，每次调用都回退到 `native`。要么改 provider 让它支持这组参数，要么接受回退；
- **开编译时默认就是 `native`**：CUDA 平台开编译时的默认表是 `["native"]`，`vllm_c` 不在表里。这不是回退，是有意的默认值，原因在[《算子的实现路线》](/operator-implementation-routes.html)；
- 装表之后才注册的 provider 不会自动进表，vLLM 会打一条告警 `registering new impl ... while priority is set`。看到它，说明注册 provider 的模块导入得太晚。

选择层该怎样设计才便于观测、几套选择机制各在哪里静默回退，在[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

### 4. 症状三：数值对不上

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：数值对不上时缩小范围的顺序
flowchart TB
    S["<b>输出和以前对不上</b><br/>• 例：x = #91;1, 2, 3, 4#93; 的第三个元素<br/>• native 1.859375，vllm_c 1.8671875"]
    Q0{"差在容忍度之内吗"}
    OK["<b>不用修</b><br/>• 上例差 0.0078125，是 bf16 在 1.86 附近的 1 格<br/>• 容忍度允许上下各 3 格"]
    C1["<b>① 看日志确认实际选中的 provider</b>"]
    Q2{"② 改成 native 重跑，恢复了吗"}
    ALL["<b>所有 provider 都超差</b><br/>• 核对参考实现、输入和误差分布"]
    Q2B{"离线比对，超差吗"}
    K["<b>kernel 算错</b><br/>• 修 kernel，不放宽容忍度"]
    Q3{"③ 单关 CUDA Graph，恢复了吗"}
    G["<b>查捕获和回放</b>"]
    Q4{"再加 --enforce-eager，恢复了吗"}
    F["<b>查融合、lowering、编译缓存</b><br/>• Fake 实现推出的形状、类型是否一致"]
    CL["<b>查调用方</b><br/>• 传进算子的输入和参数"]
    S --> Q0
    Q0 -- "是" --> OK
    Q0 -- "否" --> C1
    C1 --> Q2
    Q2 -- "没有" --> ALL
    Q2 -- "恢复：原 provider 与参考实现用同一份输入离线比" --> Q2B
    Q2B -- "超差" --> K
    Q2B -- "不超差：在调用方或编译路径" --> Q3
    Q3 -- "恢复" --> G
    Q3 -- "没有" --> Q4
    Q4 -- "恢复" --> F
    Q4 -- "没有" --> CL
```

先分清「对不上」是哪一种（图里第一个判断）：

1. **差在容忍度之内**：换了 provider，或者开关了编译，同一个输入的输出差一两个最低位。这是舍入顺序不同，按契约算对（bf16 在 1.86 附近允许上下各 3 格；图里的例子是[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#3-两个都对的实现差一格)里手算的那一行，只差 1 格），不用修。要求逐位可复现时，应该固定 provider 和运行方式，而不是去改 kernel；
2. **差超出容忍度**：某个 provider 算错了，或者选中的实现和以为的不一样。

第二种按图里 ①–③ 的顺序缩小范围：

1. 用第 1 节的日志确认实际选中的 provider；
2. 用同一输入把优先级改成 `native` 重跑。恢复只说明问题与原路径有关；离线把原 provider 和独立的参考实现用**同一份输入**比一次，区分 kernel 算错和调用方、融合路径出错；
3. 固定输入和优先级，先用 `-cc.cudagraph_mode=none`（`-cc` 是 `--compilation-config` 的简写）单关 CUDA Graph，再加 `--enforce-eager` 比一次。前一步就恢复，先查捕获和回放；只有后一步恢复，再查融合、lowering 或编译缓存；
4. 找到最小复现输入后，用 `test_impls` 的比对方式加一条用例（[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#1-test_impls-做的四项比对)）；现有矩阵的形状和数据类型可以当对照，但未必覆盖出错的输入。

| 定位结果 | 修在哪一层 |
|---|---|
| 某个 provider 的输出超出容忍度 | 实现：修 kernel。不要为了让测试通过去放宽容忍度 |
| 所有 provider 都超差 | 先核对参考实现、输入和误差分布；只有确定契约不应要求那么紧，才用 `override_tolerance` 并记录依据 |
| 只在开编译时出现 | 与编译器的接口：检查 Fake 实现推出的形状和数据类型是否与真实输出一致（`test_torch_opcheck`），以及磁盘上的编译缓存是否按旧的选择编出 |
| 同一个请求单独跑和拼批跑结果不同 | 不是算错：规约的顺序随 batch 形状变化。要消除它，打开批不变模式 `VLLM_BATCH_INVARIANT=1` |

Table: 数值对不上时的定位结果与修复位置

容忍度怎样定、训练和推理两边的结果怎样对齐、批不变模式要付什么代价，在[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)。

### 5. 症状四：变慢

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：和算子有关的变慢，先按慢在哪里分开
flowchart TB
    S["<b>和算子有关的变慢</b>"]
    Q0{"慢在启动还是运行"}
    Q1{"每次启动都重新编译吗"}
    N1["<b>单次冷启动</b><br/>• 正常"]
    R1["<b>编译缓存键变了</b><br/>• 对照两次启动的 cache factors<br/>• 键没变再查缓存能不能读写"]
    Q2{"只有带残差的调用慢吗"}
    R4["<b>多了两次 clone</b><br/>• 模型层调用的是 fused_add_rms_norm(...)<br/>• 不是 .maybe_inplace(...)"]
    Q3{"开编译吗"}
    R2["<b>回退到 native</b><br/>• 一次调用从 1 个 kernel 变成 8 个<br/>• 查 Skipping provider vllm_c 或装表结果"]
    R3["<b>融合断开</b><br/>• 手写 kernel 对 Inductor 不透明<br/>• 查编译选择日志或 trace，比较前后的 kernel"]
    S --> Q0
    Q0 -- "启动" --> Q1
    Q1 -- "否" --> N1
    Q1 -- "是" --> R1
    Q0 -- "运行" --> Q2
    Q2 -- "是" --> R4
    Q2 -- "否" --> Q3
    Q3 -- "不开编译" --> R2
    Q3 -- "开编译，优先级改成了 vllm_c" --> R3
```

除了单次冷启动，图里的四个结论就是下表的四行。日志可缩小范围，涉及执行路径和性能的判断再用 trace 核对：

| 现象 | 原因 | 怎样确认 | 修在哪一层 |
|---|---|---|---|
| 不开编译时，RMSNorm 这一步明显变慢 | 回退到了 `native`：一次调用从 1 个 kernel 变成 8 个 | 日志里有 `Skipping provider vllm_c`，或装好的表只有 `native` | 配置（优先级表）或实现（`supports_args`），同症状二 |
| 开编译时，把优先级改成 `vllm_c` 后整体反而变慢 | 手写 kernel 对 Inductor 不透明，前后的逐元素操作不能和它融合（[第六章](#六不透明算子的代价)） | 从编译选择日志或 trace 查是否真的走了 `vllm_c`，并比较前后的 kernel | 配置：若恢复默认表能恢复融合，改回默认值 |
| 启动变慢，每次启动都重新编译 | 可能是编译缓存键变了，例如优先级、provider 源文件或登记过的环境变量改变 | 对照两次启动的 `torch.compile cache factors: env=… cfg=… comp=… code=… dir=…`；同一编译区间命中看 `Directly load the compiled graph(s) … from the cache`，编译并写入看 `Cache the graph of compile range … for later use` | 单次冷启动正常；持续重编译时先查哪些键变了，键没变再查缓存是否能读写 |
| 带残差的调用变慢 | 经默认重载调用了原地实现，每次多两次 `clone()` | 模型层调用的是 `fused_add_rms_norm(...)` 而不是 `.maybe_inplace(...)` | 调用方：调用后不再使用原输入时改用 `maybe_inplace` |

Table: 与算子有关的四种变慢

kernel 本身的快慢（线程怎样划分、读写多少显存、要不要融合）是选实现路线时的账，在[《算子的实现路线》](/operator-implementation-routes.html)。调优配置失效造成的变慢、怎样在 CI 里发现性能回归，在[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)。

## 九、本文小结

1. **两种运行方式，选择发生在不同的时刻**：不开编译时每次调用都选，开编译时在编译时选一次。同一块 H100 上，两种方式默认跑的不是同一个 RMSNorm kernel：一个是手写的 CUDA kernel，一个是 Inductor 生成的 Triton kernel。
2. **选择**：不开编译时一次调用上有四个选择点，按可配置的策略选的只有 vLLM 的优先级表；PyTorch 的 DispatchKey 按张量的身份选，一个键上只有一个实现。vLLM 自己有三套机制：PluggableLayer 管整层，只能在实例化时被插件整类替换；CustomOp 管函数级的层，构造时按平台选定一个 `forward_*`；IR 算子管单个算子，按优先级表选。v0.28.0 的 IR 只有 `rms_norm`、`fused_add_rms_norm` 两个算子，RMSNorm 这个 CustomOp 已把选择交给它。表由部署者配置和平台默认值合并而成；装表时过滤掉平台不支持的，并保证表尾是一个什么参数都接的实现，所以调用时的选择是一个不会落空的循环。
3. **与编译器的接口**：Fake 实现让算子能留在图里；`VllmIRLoweringPass` 用 Fake 张量调用同一个 `dispatch`，把节点替换成选中实现的函数体。选中 `native` 时 Inductor 能跨算子融合，选中 `vllm_c` 时融合在不透明调用处断开。优先级表和 provider 源文件的哈希都进编译缓存键。
4. **vLLM 的融合 pass 补的是 Inductor 做不到的融合**：`vllm/compilation/passes/fusion/` 下 13 个文件、18 个 pass 类，对象是不透明的手写算子、通信、引擎私有状态三类。它们在 `VllmIRLoweringPass` 之前运行，匹配的是 IR 节点，与优先级表互不依赖；只在 CustomOp 打开或优先级表首项不是 `native` 时打开。
5. **不透明算子有四项代价**：融合断开（Inductor 对非 Triton 的外部节点一律不融）、要写 Fake 实现、原地修改要绕函数化、选择结果固化进编译产物。
6. **CUDA Graph 的切口也是融合的边界**：默认 `FULL_AND_PIECEWISE` 在 attention 处切图，切分发生在编译之前，所以 RoPE + KV 写入、attention + 量化的融合默认做不了；要做就得改成整图捕获或 Inductor graph partition。超过 512 个 token 的 batch 在 H100 上不用 CUDA Graph。
7. **运行后排障先确认执行路径**：`VLLM_LOGGING_LEVEL=DEBUG` 看装表、跳过和编译选择。对照时固定输入和优先级，依次单关 CUDA Graph、切 eager，别用一个开关直接给故障归因。
8. **四类症状各修在一层**：起不来，修交付或 provider 的签名；选错或回退，修配置或 `supports_args`；数值超出容忍度，修 kernel，确有理由才在契约里放宽容忍度；变慢，先看是不是回退或断了融合。

## 十、自测

1. CUDA 平台上，开 Inductor 编译与不开编译时，`rms_norm` 的默认优先级表分别是什么？设置了 `VLLM_USE_OINK_OPS=1`、跑在 H100 上时，装好的表是什么？

   <details markdown="1"><summary>答案</summary>
   开编译：`native`；不开编译：`vllm_c, native`。设置 `VLLM_USE_OINK_OPS=1` 后装表前是 `oink, ...` 加默认表，但 `oink` 要求 compute capability ≥ 10.0，H100 是 9.0，`supported` 为假，装表时被过滤掉，所以装好的表和没设置时一样。
   </details>

2. 在 H100 上不开编译，部署者用 `--ir-op-priority.rms_norm=native,vllm_c` 配置优先级。装好的表是什么？这一步 decode 里 RMSNorm 跑的是哪个实现？

   <details markdown="1"><summary>答案</summary>
   合并时平台默认表 `vllm_c, native` 的两项都已出现，什么也不追加，仍是 `native, vllm_c`。装表时 `native` 排第一，它接受任何参数，放进去就截断，装好的表只有 `native`。每次 RMSNorm 都跑参考实现的那串 PyTorch 原语，手写的 CUDA kernel 不会被用到。
   </details>

3. 为什么 `supports_args` 只能看形状、数据类型和步长，不能看张量里的数值？

   <details markdown="1"><summary>答案</summary>
   开编译时，`VllmIRLoweringPass` 用节点上记录的 Fake 张量调用同一个 `IrOp.dispatch`，Fake 张量没有数据，读数值的检查无法求值。即使能求值，编译时选定的实现也要对之后所有输入都成立，而数值每一步都不同。
   </details>

4. 开编译的服务里，想知道 `rms_norm` 实际用的是哪个 provider，看哪两处？为什么看不到 `Skipping provider` 日志？

   <details markdown="1"><summary>答案</summary>
   新编译时看 debug 日志里的 `Selected implementations: ...`；调试 lowering pass 时可看按节点记录的 `selected_impls`。如果直接命中缓存而没有汇总，用 trace 核对实际执行路径。
   </details>

5. 某个模型换了一个新 provider 后，输出和原来差了一个最低位（bf16）。这算 bug 吗？怎样判断？

   <details markdown="1"><summary>答案</summary>
   不一定。先算界：bf16 的容忍度是 atol 1e-3、rtol 1.6e-2，每个元素的差不超过 atol + rtol × 基准值就算对，1.86 附近是上下各 3 格。差一格在界内，是舍入顺序不同。超出界才是 bug：把优先级改成 `native` 确认问题出在这个 provider，再跑它的 `test_impls`。
   </details>

6. 开编译时把 `rms_norm` 的优先级改成 `vllm_c`，启动时和运行时各会发生什么？

   <details markdown="1"><summary>答案</summary>
   启动时：优先级表是编译缓存键的一部分，旧缓存不命中，重新编译一次；lowering pass 把节点换成 `empty` 加 `_C.rms_norm` 外部调用。运行时：Inductor 看不进这个外部调用，前后的逐元素操作不能和它融合，融合在这里断开。
   </details>

7. 一个 FP8 静态量化的模型，`rms_norm_eps` 是 1e-8，部署者把 `rms_norm` 的优先级表改成 `vllm_c,native` 并开编译。`RMSNormQuantFusionPass` 会打开吗？能把 RMSNorm 和量化融起来吗？

   <details markdown="1"><summary>答案</summary>
   会打开：优先级表首项不是 `native`，`enable_norm_fusion` 返回真。但匹配不上：模式里的 epsilon 是常量，只注册了 1e-5 和 1e-6。结果是 lowering 把 RMSNorm 换成外部调用 `_C.fused_add_rms_norm`，量化单独一个 kernel，两个 kernel、每元素 11 字节，比默认配置差。
   </details>

8. 打开 `fuse_attn_quant` 后，vLLM 为什么把 `cudagraph_mode` 从 `FULL_AND_PIECEWISE` 改成 `FULL`？

   <details markdown="1"><summary>答案</summary>
   默认切法在 attention 处把图切开，且切分发生在 Inductor 编译之前，attention 和它后面的输出量化落在不同的子图里，融合 pass 看不到这一对。要融合就得不切（`splitting_ops` 设为空表），图不分段就没有 piecewise 可言，只能整图捕获。
   </details>

9. H100 上用默认配置（O2）跑一个 bf16 的 Llama，单卡时有几个融合 pass 打开？两卡张量并行呢？

   <details markdown="1"><summary>答案</summary>
   单卡：0 个。CustomOp 默认关闭、优先级表是 `["native"]`，归一化与激活的融合 pass 不开；all-reduce 融合要求张量并行大于 1；attention 量化、序列并行在 O2 下默认是 `False`；RoPE 相关的几个只在 ROCm 上或需要改切法。两卡：多开 `AllReduceFusionPass`（CUDA、装了 FlashInfer、compute capability 9.0）。
   </details>

10. H100 上默认配置，一个 600 token 的混合 batch 和一个 64 个请求的纯 decode batch，各用哪种 CUDA Graph 模式？

   <details markdown="1"><summary>答案</summary>
   600 token 超过默认捕获上限 512，用 `NONE`：各段编译产物直接执行，不回放图。64 个请求的纯 decode batch 有对应大小的完整图，用 `FULL`。
   </details>

[^q0]: 不开编译时依次经过六站：模型层的 `RMSNorm`（一个 `CustomOp`，构造时 `dispatch_forward` 在 CUDA 上选定 `forward_cuda`）；`forward_cuda` 里的批不变检查，不开就调 `forward_native`；IR 算子 `ir.ops.rms_norm`，torch wrap 默认关闭，直接进 `IrOp._inner_call`；`IrOp.dispatch` 按优先级表 `["vllm_c", "native"]` 和 `supports_args` 选出 `vllm_c`；`vllm_c` provider 分配输出、调用 `torch.ops._C.rms_norm`，这里才第一次经过 PyTorch 的 Dispatcher，按 CUDA 键查到 `_C_stable_libtorch` 里注册的函数；最后启动 `layernorm_kernels.cu` 里的 CUDA kernel。开编译（默认）时，`CustomOp` 被关掉，`torch.ops.vllm_ir.rms_norm` 被 Dynamo 记成图节点，`VllmIRLoweringPass` 用 Fake 张量调用 `dispatch` 选中 `native`，把节点替换成一串 PyTorch 原语，由 Inductor 融合生成 Triton kernel。详见[第二章](#二一次调用的全过程)。

[^q1]: 起不来先按启动报错定位；运行异常先对照装表和实际执行路径。跳过日志只能证明参数被拒，不能从无日志推断选中了谁；开编译时看选择汇总或 trace。固定输入和优先级，先单关 CUDA Graph 再与 eager 对照。详见[第八章](#八排障先确认选中了谁再按症状查)。

[^q2]: 因为 DispatchKey 按张量的身份选实现（在哪种设备上、要不要求导、是不是 Fake 张量），一个算子在一个键上只能挂一个实现，后注册的覆盖先注册的。推理引擎里同一个算子在同一块卡上有多个能用的实现（H100 上的 `rms_norm` 有 `native` 和 `vllm_c`），能不能用取决于参数，哪个更快取决于开不开编译和部署配置，这需要一个按策略选的层：有序的候选表、实现自己声明能力（`supported`、`supports_args`）、表尾保证有一个什么都接的实现。`torch.ops.vllm_ir.rms_norm` 本身的实现注册在别名键 `CompositeExplicitAutograd` 上，PyTorch 把它填进每个后端格，查到的都是 `IrOp._inner_call`，真正的选择在里面做；不开编译时 torch wrap 关着，连这一行都不查。详见[第三章](#三选择四个选择点与一张优先级表)。

[^q3]: 因为开编译时，`VllmIRLoweringPass` 用节点上记录的 Fake 张量调用同一个 `IrOp.dispatch` 来选实现，Fake 张量只有形状、数据类型、设备和步长，没有数据。读数值的检查在编译期无法求值；即使能求值，编译期选定的实现也要对之后所有输入都成立，而数值每一步都不同。详见[第四章第 2 节](#2-vllmirloweringpass-的替换)。

[^q4]: 因为有三类融合 Inductor 做不到：一边是不透明的手写算子（FP8 / FP4 量化、attention、手写的 `silu_and_mul` 被打开时，Inductor 看不进去）；一边是通信（all-reduce 与 RMSNorm 的融合要换成 FlashInfer 的融合算子）；一边是引擎私有的状态（RoPE 与分页 KV cache 写入的融合）。v0.28.0 的 `vllm/compilation/passes/fusion/` 下有 13 个文件、18 个 pass 类，其中 7 个只在 ROCm 上用。它们在 `VllmIRLoweringPass` 之前运行、匹配 IR 节点。默认配置下，单卡 bf16 的 Llama 一个融合 pass 都不开，融合全部由 Inductor 完成。详见[第五章](#五vllm-的融合-pass)。

[^q5]: 四项。第一，跨算子融合断开：Inductor 把它表示成 `FallbackKernel`，调度器对非 Triton 的外部节点不做任何融合，前后的逐元素操作各成一个 kernel，中间结果写回 HBM；`CustomOp.maybe_compile` 的注释提醒，单独编译不透明算子内部也得不到跨算子融合，能拆开的仍应拆开。第二，必须写 Fake 实现，否则 Dynamo 在这里断图。第三，原地修改的算子被包进 `auto_functionalized`，要在 `FixFunctionalizationPass` 的 if-elif 链里登记才能还原成原地调用，否则多出拷贝。第四，选择结果固化进编译产物，换实现要靠缓存键让缓存失效。详见[第六章](#六不透明算子的代价)。

[^q6]: O2 默认是 `FULL_AND_PIECEWISE`：纯 decode 的 batch 回放完整的图；含 prefill 的 batch 在 attention 处分段，attention 在图外执行，其余各段分别回放；超过 `max_cudagraph_capture_size`（H100 上默认 512）的 batch 不用 CUDA Graph。分段发生在 Inductor 编译之前，每段是独立的图，融合只能在段内做：RoPE 与 KV 写入的融合在默认切法下被关掉，打开 attention 与输出量化的融合会把 `splitting_ops` 设为空表、`cudagraph_mode` 改成 `FULL`；`use_inductor_graph_partition` 能把切分推迟到融合之后，但默认关闭。手写 kernel 还要不做主机同步、启动参数固定，JIT 编译的要在捕获前预热。详见[第七章](#七与-cuda-graph-的配合)。
