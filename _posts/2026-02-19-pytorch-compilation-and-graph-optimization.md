---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（10）：编译执行与图优化"
subtitle: "Compilation and Graph Optimization in PyTorch"
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-02-19
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)和[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)讨论的都是**单个算子**：前者解释一次 `torch.add` 调用如何经过入口、分发、执行，后者把一个自定义算子接入同样的路径。无论原生还是自定义，每个算子都是独立走完这条路的。

本文讨论的是**一段程序**：

```python title="贯穿全文的函数 f"
def f(x, weight, bias):
    y = x @ weight + bias
    if x.shape[0] > 64:
        return torch.relu(y)
    return torch.tanh(y)

compiled_f = torch.compile(f)
```

`torch.compile` 到底做了什么？[^q0] 它从 Python 程序里取出可以分析的 Tensor 计算，表示成一张图，对图做若干次变换，生成更少、更大的 Kernel，再用一组运行时检查决定这份编译结果何时可以复用。它不把 Python 翻译成 CUDA，取不出来的部分仍由 Python 执行。

函数 `f` 贯穿全文，它由两部分组成：

- 一段直线的矩阵计算 `x @ weight + bias` 加 `relu`：三个算子、两个中间结果，前向反向都有，编译器的每一段都有事可做；
- 一个依赖输入 shape 的 `if`：从 Python 程序里取出图，难点就在这类代码。

本文的示例输出经过删减整理，用于说明结构；具体节点名、Kernel 名和日志格式随小版本变化。

## 一、总览：一个编译器、一种中间表示、一层运行时

各章回答的问题和先后关系如下图：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：图怎样表示程序，编译器三段各做什么，产物怎样复用，怎样加入自己的改写，最后把图导出到 Python 之外
flowchart TB
    C2["<b>IR：FX Graph（第二章）</b><br/>• 一段程序怎样表示成图<br/>• 怎样在执行之前改写这张图"]
    subgraph COMP["编译器运行一次（第三至五章）"]
        direction TB
        C3["<b>前端：TorchDynamo 捕获（第三章）</b><br/>• 怎样从带 if 的 Python 函数里取出图<br/>• 取出的图在什么条件下正确"]
        C4["<b>中端：AOTAutograd 变换（第四章）</b><br/>• 反向图从哪里来<br/>• 前向要为反向保存哪些值"]
        C5["<b>后端：TorchInductor 代码生成（第五章）</b><br/>• 哪些算子合成一个 Kernel<br/>• 生成的代码长什么样，为什么更快"]
        C3 -- "只有前向的图" --> C4
        C4 -- "前向、反向两张图" --> C5
    end
    C6["<b>运行时（第六章）</b><br/>• 遇到取不出图的代码怎么办<br/>• 换了 shape 要不要重新编译<br/>• 重启进程后哪些工作不用重做"]
    C7["<b>f 的四次调用（第七章）</b><br/>• 编译器与运行时怎样配合"]
    C9["<b>自定义图 pass（第八章）</b><br/>• 怎样把手写的算子换进图里<br/>• 怎样确认改写生效"]
    C8["<b>整图导出（第九章）</b><br/>• 怎样得到能存盘的图<br/>• 怎样不依赖 Python 运行"]
    C2 -- "这张图怎样得到" --> C3
    C5 -- "得到的产物何时复用" --> C6
    C6 -- "放进具体的调用" --> C7
    C7 -- "标准流程清楚了，往里加自己的改写" --> C9
    C9 -- "同样的图和后端，换到 Python 之外" --> C8
    classDef ir fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef comp fill:#fde7c8,stroke:#c98a00,color:#222
    classDef rt fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef all fill:#f3e5f5,stroke:#8e24aa,color:#222
    class C2 ir
    class C3,C4,C5 comp
    class C6 rt
    class C7,C9,C8 all
```

**说明**：

- [第二章](#二irfx-graph)讲三段编译器之间传递的数据结构；
- [第三章](#三前端torchdynamo-捕获)、[第四章](#四中端aotautograd-变换)、[第五章](#五后端torchinductor-代码生成)依次讲编译器的前端、中端、后端，每一章的输出是下一章的输入；
- [第六章](#六运行时编译何时发生到哪停止何时复用)讲每次调用时怎样决定编译还是复用；
- [第七章](#七f-的四次调用)用 `f` 的四次调用把前面各章连起来；
- [第八章](#八自定义图-pass把手写的算子换进图里)讲怎样在这条流水线里加入自己的改写；
- [第九章](#九整图导出torchexport-与-aotinductor)讲同一套组件的另一种用法：导出整张图，交给没有 Python 的进程运行。

### 1. 编译发生在调用的时候

`torch.compile(f)` 只把 `f` 换成一个带控制逻辑的外壳，这一步不编译。编译在某次调用内部进行：

```python title="f 的四次调用：batch 依次是 128、128、256、32"
weight = torch.randn(32, 64, requires_grad=True)
bias = torch.randn(64, requires_grad=True)
x1, x2 = torch.randn(128, 32), torch.randn(128, 32)
x3, x4 = torch.randn(256, 32), torch.randn(32, 32)

compiled_f = torch.compile(f)      # 只包一层
y = compiled_f(x1, weight, bias)   # 编译，然后执行
y = compiled_f(x2, weight, bias)   # 直接执行
y = compiled_f(x3, weight, bias)   # 再编译一份，然后执行
y = compiled_f(x4, weight, bias)   # 再编译一份，然后执行
```

编译一次得到两样东西：

- **编译产物**：可以直接执行的结果；
- **Guard**：这份产物成立的条件，编译时从那一次调用的输入里记下来。每次调用先检查 Guard，全部成立才执行产物。

| 调用 | batch | 检查 Guard | 发生什么 |
|---|---|---|---|
| 1 | 128 | 还没有产物 | 编译。`128 > 64` 在编译时就算出是 `True`，产物里只有 `relu` 这一支，Guard 记下「batch 是 128」 |
| 2 | 128 | 成立 | 直接执行 |
| 3 | 256 | 不成立 | 按原程序仍走 `relu`，但产物里的 128 是写死的常量，再编译一份 |
| 4 | 32 | 不成立 | 按原程序该走 `tanh`，已有的产物算的都是 `relu`，再编译一份 |

Table: f 的四次调用各发生什么

### 2. 编译器的三段与外面的运行时

教科书里的编译器分三段：前端把源语言变成中间表示（Intermediate Representation，IR），中端在 IR 上做变换，后端把 IR 变成目标代码。`torch.compile` 也是这三段，段与段之间传的 IR 叫 **FX Graph**：

| 阶段 | 组件 | 输入 → 输出 | 做什么 |
|---|---|---|---|
| 前端 | **TorchDynamo**，简称 Dynamo | Python 字节码 → 前向的 FX Graph，加 Guard | 从 Python 函数里取出 Tensor 计算，这一步叫捕获 |
| 中端 | **AOTAutograd** | 前向的 FX Graph → 前向、反向两张 FX Graph | 提前得到反向图，把算子换成更基础的算子 |
| 后端 | **TorchInductor**，简称 Inductor | 两张 FX Graph → Triton（GPU）或 C++（CPU）源码 | 把几个算子合成一个 Kernel，生成它的源码 |

Table: torch.compile 的前端、中端、后端

源码由 Triton 或 C++ 编译器编成机器码，这两个编译器不属于 PyTorch。

三段是编译器**运行一次**做的事。外面还有一层**运行时**，每次调用都经过，决定要不要运行编译器：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：torch.compile 的全貌：每次调用先查 Guard，都不成立时编译器运行一次
flowchart TB
    subgraph RT["运行时：每次调用都经过"]
        CALL["调用 compiled_f"] --> GD{"有没有一份产物，<br/>Guard 全部成立？"}
        GD -- "有" --> RUN["执行这份产物"]
        DONE["<b>存下来</b><br/>• 编译产物<br/>• 它的 Guard"] --> RUN
    end
    subgraph CP["编译器：需要时运行一次"]
        DY["<b>前端 TorchDynamo</b><br/>捕获 Tensor 计算，记下 Guard"]
        AOT["<b>中端 AOTAutograd</b><br/>得到反向图"]
        IND["<b>后端 TorchInductor</b><br/>合并算子，生成源码并编译"]
        DY -- "FX Graph：前向" --> AOT -- "FX Graph：前向、反向" --> IND
    end
    GD -- "没有" --> DY
    IND --> DONE
```

> [!NOTE] Java 经验参照：三段式在 javac 与 JIT 里的位置
> `javac` 是前端（Java 源码 → 字节码）；HotSpot 的 C2 以字节码为输入，建自己的 IR、优化、生成机器码，相当于中端加后端。`torch.compile` 在位置上更像 JIT：Dynamo 的输入同样是字节码（CPython 的），编译发生在进程运行期间。不同的是它的三段是三个独立组件，段与段之间传的 FX Graph 可以打印出来看。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | IR | FX Graph 的结构、改写，以及同一种结构怎样承载不同层级的算子 |
| 三 | 前端 | Dynamo 在字节码层捕获 `f`，产出图、Guard 和改写的字节码 |
| 四 | 中端 | AOTAutograd 得到反向图，切分成前向、反向两张 |
| 五 | 后端 | Inductor 的融合、内存规划、代码生成 |
| 六 | 运行时 | Graph Break、Guard、Dynamic Shape、编译缓存 |
| 七 | 完整过程 | `f` 的四次调用逐步走一遍，与 Eager 对照 |
| 八 | 自定义图 pass | 把 `mm`、`add`、`relu` 换成手写算子：钩子、写法、验证、训练、缓存 |
| 九 | 整图导出 | `torch.export` 与 AOTInductor，与 `torch.compile` 怎样选 |
| 十 | 本文小结 | 汇总表、容易混淆的名字、排查顺序、源码位置 |
| 十一 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、IR：FX Graph

### 1. 从 Eager 到图

[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)建立的模型是：每个算子独立经过 **入口 → 分发 → 执行**。对 `f` 而言，当 `x` 是 `[128, 32]` 时，Eager 模式下一次前向是：

```mermaid
%% 图：Eager 模式下 f 的四步前向：三次独立分发与一次 Python 比较
flowchart TB
    subgraph MM["① x @ weight"]
        direction LR
        MP[Python 调用] --> MD[Dispatcher] --> MK[matmul Kernel] --> MT[中间 Tensor t1]
    end
    subgraph ADD["② t1 + bias"]
        direction LR
        AP[Python 调用] --> AD[Dispatcher] --> AK[add Kernel] --> AT[中间 Tensor y]
    end
    subgraph CMP["③ x.shape#91;0#93; > 64"]
        direction LR
        CP[Python 比较] --> CT[True]
    end
    subgraph RELU["④ torch.relu(y)"]
        direction LR
        RP[Python 调用] --> RD[Dispatcher] --> RK[relu Kernel] --> RT[输出]
    end
    MM ~~~ ADD ~~~ CMP ~~~ RELU
```

三次 Python 到 C++ 的往返、三次分发、三次 Kernel launch、两个中间 Tensor 的分配与读写。`add` 和 `relu` 都是逐元素操作，各自把 `t1`、`y` 从显存读一遍再写一遍——而它们本可以在一个 Kernel 里对每个元素连续完成。

Eager 无法做这种优化：**Dispatcher 每次只看到一个算子**。它执行 `add` 时不知道下一个是 `relu`；执行 `relu` 时 `add` 已经完成。要跨算子优化，必须有一个地方能同时看到多个算子，这就是**图**。

### 2. Graph、Node、GraphModule

`torch.fx` 用三个类表示一段 Tensor 程序：

| 类 | 角色 |
|---|---|
| `Graph` | 节点的有序列表，拓扑序即执行序 |
| `Node` | 一次操作：做什么（`op` + `target`）、输入是什么（`args` / `kwargs`）、附加信息（`meta`） |
| `GraphModule` | 一个 `nn.Module`，持有一个 `Graph`，并把它生成为可执行的 Python `forward` |

Table: torch.fx 的三个类

`Node.op` 只有六种：

- **placeholder**：函数输入
- **get_attr**：读取 Module 的参数或 Buffer
- **call_function**：调用一个自由函数（torch.relu、operator.add、aten.mm）
- **call_method**：调用 Tensor 方法（x.view）
- **call_module**：调用子 Module（self.linear）
- **output**：函数返回值

### 3. 用 `symbolic_trace` 得到一张图

`torch.fx` 自带的追踪器是 `symbolic_trace`。它的原理是把输入替换成 `Proxy` 对象，运行一遍函数，`Proxy` 每被操作一次就往 `Graph` 里追加一个 `Node`。它不执行任何 Tensor 计算。

直接对 `f` 使用它会失败：

```python title="symbolic_trace 直接追踪 f：TraceError"
import torch
import torch.fx

gm = torch.fx.symbolic_trace(f)
# torch.fx.proxy.TraceError: symbolically traced variables cannot be used as inputs to control flow
```

`x.shape[0]` 在追踪时也是一个 `Proxy`，Python 执行 `if` 需要它给出一个 `bool`，而 `Proxy` 给不出：它不知道自己代表的 Tensor 是什么 shape。这个问题留到第三章解决，这里先追踪 `f` 里没有分支的直线部分：

```python title="只追踪 f 的直线部分 f_body"
def f_body(x, weight, bias):
    return torch.relu(x @ weight + bias)

gm = torch.fx.symbolic_trace(f_body)
print(gm.graph)
```

```text title="gm.graph 打印出的 FX Graph"
graph():
    %x : [num_users=1] = placeholder[target=x]
    %weight : [num_users=1] = placeholder[target=weight]
    %bias : [num_users=1] = placeholder[target=bias]
    %matmul : [num_users=1] = call_function[target=operator.matmul](args = (%x, %weight), kwargs = {})
    %add : [num_users=1] = call_function[target=operator.add](args = (%matmul, %bias), kwargs = {})
    %relu : [num_users=1] = call_function[target=torch.relu](args = (%add,), kwargs = {})
    return relu
```

```mermaid
%% 图：f_body 的 FX Graph：每个方框是一个 Node，箭头是 args 里对前面节点的引用
flowchart TB
    X["<b>x</b><br/>placeholder"]
    W["<b>weight</b><br/>placeholder"]
    B["<b>bias</b><br/>placeholder"]
    MM["<b>matmul</b><br/>• op：call_function<br/>• target：operator.matmul<br/>• args：(x, weight)"]
    ADD["<b>add</b><br/>• op：call_function<br/>• target：operator.add<br/>• args：(matmul, bias)"]
    RELU["<b>relu</b><br/>• op：call_function<br/>• target：torch.relu<br/>• args：(add,)"]
    OUT["<b>output</b><br/>return relu"]
    X --> MM
    W --> MM
    MM --> ADD
    B --> ADD
    ADD --> RELU --> OUT
    classDef ph fill:#e3f2fd,stroke:#1565c0;
    classDef fn fill:#fff3e0,stroke:#ef6c00;
    classDef out fill:#e3f2e1,stroke:#2e7d32;
    class X,W,B ph;
    class MM,ADD,RELU fn;
    class OUT out;
```

文本里的一行是图里的一个方框；`args` 里的 `%x`、`%matmul` 是图里的箭头；`num_users=1` 是这个节点的出边数。

`gm.code` 是这张图生成回来的 Python：

```python title="追踪前的 f_body 与 gm.code 生成回来的 forward"
# 追踪前：手写的原函数
def f_body(x, weight, bias):
    return torch.relu(x @ weight + bias)

# 追踪后：gm.code，从图生成回来
def forward(self, x, weight, bias):
    matmul = x @ weight;  x = weight = None
    add = matmul + bias;  matmul = bias = None
    relu = torch.relu(add);  add = None
    return relu
```

**说明**：两段代码算的是同一件事，写法有三处不同。

1. 多了 `self`。`GraphModule` 是一个 `nn.Module`，生成的是它的 `forward` 方法。
2. 一行嵌套表达式被拆成三行。图里每个节点生成一行，结果赋给与节点同名的变量（`matmul`、`add`、`relu`）。
3. 每行末尾多了 `x = weight = None` 这样的赋值。一个值最后一次被用到之后，生成的代码立刻把变量置空，让中间 Tensor 尽早释放。

和文章开头的 `f` 相比，这里没有 `if` 和 `tanh`。它们是写 `f_body` 时手工去掉的，不是追踪器去掉的；第三章会看到，Dynamo 对带分支的 `f` 捕获出的也是这三步。

> [!NOTE] FX 这个名字指两样东西
> FX 是工具包的名字（模块 `torch.fx`），官方没有给出全称，当专有名词读即可。
>
> | 含义 | 是什么 |
> |---|---|
> | `torch.fx` 工具包 | 1.8 版加入的图变换工具：`symbolic_trace` 追踪、`Graph` 表示、`GraphModule` 执行 |
> | FX Graph 作为 IR | `torch.compile` 各段之间传递的中间表示。**数据结构**来自 `torch.fx`，**追踪器**不是 `symbolic_trace`，而是 Dynamo |
>
> Table: FX 的两种含义
>
> 所以「`torch.compile` 先 `symbolic_trace` 再优化」是误解：上面已经看到，`symbolic_trace` 处理不了 `f` 里的 `if`。

### 4. Graph Rewrite：图是可以改写的

有了显式的图，就可以在执行前改写它。一个最小的 pass：把所有 `torch.relu` 替换为 `torch.nn.functional.gelu`：

```python title="最小的 pass：把 relu 替换为 gelu"
for node in gm.graph.nodes:
    if node.op == "call_function" and node.target is torch.relu:
        node.target = torch.nn.functional.gelu
gm.graph.lint()      # 检查图的结构完整性
gm.recompile()       # 重新生成 forward 的 Python 代码
```

编译栈内部大量工作就是这类 pass：算子分解、死代码消除、常量折叠、模式匹配融合。它们的共同形态是**遍历节点、匹配模式、替换子图**。

开头的函数 `f` 在编译栈里经历的改写如下，各行在后面的章节展开：

| 改写 | 发生在哪一段 | 改的是什么 | 对 `f` 做了什么 |
|---|---|---|---|
| 词汇下降与分解 | 中端 AOTAutograd | FX Graph | `operator.matmul` → `aten.mm`<br/>`operator.add` → `aten.add.Tensor`<br/>`torch.relu` → `aten.relu`（[第四章 §4](#4-词汇下降与函数化)） |
| 函数化 | 中端 AOTAutograd | FX Graph | `f` 没有 in-place 操作，无事可做 |
| 展开反向、切分 | 中端 AOTAutograd | FX Graph | 一张前向图变成前向、反向两张（[第四章 §2](#2-做法用-faketensor-跑一遍前向加反向)） |
| 图级模式匹配、常量折叠 | 后端 Inductor（`torch/_inductor/fx_passes/`） | FX Graph | GPU 上没有命中的模式<br/>CPU 上 `mm` 和 `add` 换成一次 `addmm`（[第五章 §3](#3-融合决策)） |
| Kernel 融合 | 后端 Inductor 的 Scheduler | Inductor IR，不是 FX Graph | `add` 和 `relu` 合成一个 Kernel（[第五章 §3](#3-融合决策)） |

Table: 函数 f 在编译栈里经历的改写

**说明**：「融合」有两种，只有第一种是改图。

1. 图级的模式融合改的是 FX Graph：把匹配到的几个节点换成一个节点，做法和上面 `relu` → `gelu` 的 pass 相同。
2. 把 `add` 和 `relu` 合成一个 Kernel 不改 FX Graph。Inductor 先把 FX 节点降成自己的循环级 IR，Scheduler 在这层 IR 上决定哪几个节点归为一组，每组生成一个 Kernel 的 Triton / C++ 源码，再由目标编译器编成机器码。顺序是：先定分组，再按分组生成源码，最后编译。

### 5. 一种结构，多套词汇

FX Graph 只规定「程序是一串对 Tensor 的操作」，不规定操作是什么：`call_function` 的 `target` 可以是任何可调用对象。所以同一个 `Graph` 数据结构可以承载不同抽象层级的算子：

| 词汇层级 | 节点 `target` 例子 | 谁产出 |
|---|---|---|
| torch 级 | `torch.relu`、`operator.add`、`torch.nn.functional.linear` | `symbolic_trace`、Dynamo |
| ATen 级 | `torch.ops.aten.relu.default`、`torch.ops.aten.mm.default` | AOTAutograd |
| Core ATen / prims | ATen 的一个较小子集，或更原始的 `prims.*` | 分解（decomposition）后 |

Table: 同一个 Graph 承载的三种词汇层级

编译器每过一段，图的**结构不变，词汇下降**：从用户写的 Python API，降到[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)讨论的 `aten::` Schema 层，再分解到更小的核心算子集。后端只需支持核心集，就能覆盖所有上层 API。

前端、中端、后端是三个独立组件，彼此只通过这一种 IR 交接。替换其中一段，只要新的组件收发 FX Graph 就行，第三章的 `backend` 参数就是这样做的。

### 6. FX 不是什么

- **不是执行引擎**。`GraphModule.forward` 只是普通 Python 代码，运行时每个节点仍然逐个走 Eager 的分发路径。FX 只是把程序变成了可分析、可改写的数据。
- **不是编译器**。它不做任何优化。优化是 Inductor 的工作。
- **不是唯一的追踪器**。`symbolic_trace` 是它自带的追踪器，但编译栈用 Dynamo。

## 三、前端：TorchDynamo 捕获

### 1. 为什么 `symbolic_trace` 不够

第二章已经看到 `symbolic_trace(f)` 在 `if x.shape[0] > 64` 处报错。根本原因是 `Proxy` 只能记录对它自身的操作，不知道自己代表的 Tensor 有什么值、什么 shape；一旦 Python 需要从它身上得到一个具体答案（`bool`、`int`、索引），追踪就中断了。

无论分支条件依赖的是 Tensor 的 **shape**（`x.shape[0] > 64`）还是**值**（`x.sum() > 0`），`symbolic_trace` 都会报同一个错。真实模型里到处都是这类代码：根据序列长度选择分支、根据配置决定是否走某一层、在循环中依赖 Tensor 形状。`symbolic_trace` 遇到无法追踪的代码只能报错，不能「把能编译的部分编译，剩下的保持 Eager」。

Dynamo 的设计目标正好相反：**尽最大努力捕获，捕获不了的地方交还 Python**。要做到这一点，它必须工作在比 Python 函数调用更底层的位置。

### 2. 工作位置：字节码

#### 2.1 帧求值钩子：在函数执行之前拿到字节码

Dynamo 通过 CPython 的帧求值钩子（PEP 523）介入：解释器执行一个函数帧之前，先把这一帧交给 Dynamo，Dynamo 拿到它的字节码。然后 Dynamo 不运行这段字节码，而是**符号化地求值**：维护一个模拟的 Python 栈，逐条解释指令。

| 遇到的指令 | Dynamo 怎么做 |
|---|---|
| Tensor 操作 | 推断输出的 shape、dtype，往 FX Graph 追加一个节点 |
| Python 值操作（常量、列表、属性访问等） | 直接在模拟栈上算出结果 |
| 依赖 Tensor 值的分支 | 无法确定走哪条，停止捕获（第六章） |
| 无法分析的调用 | 停止捕获（第六章） |

Table: Dynamo 符号求值时对四类指令的处理

#### 2.2 FakeTensor：只有形状，没有数据

「推断输出的 shape、dtype」不需要真实数据，所以 Dynamo 用 **FakeTensor** 代替真实的 Tensor：它有 shape、stride、dtype、device，没有数据。对两个 FakeTensor 做 `@`，得到的是一个 shape 正确的 FakeTensor，没有做乘法：

- `x` 是 `(128, 32)`，`weight` 是 `(32, 64)`，`x @ weight` 得到 `(128, 64)`；
- 再加 `bias`，shape 仍是 `(128, 64)`；
- 问它「`x.shape[0]` 是多少」，答案是 `128`；问它「`x.sum()` 大于 0 吗」，没有答案。

自定义算子必须注册 Fake 实现（见[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)），原因就在这里：没有它，Dynamo 走到这个算子就无法继续推断。

> [!NOTE] FakeTensor 与 Meta Tensor 的关系
> FakeTensor 是[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)里 Meta Tensor 的扩展。Meta Tensor 不是一个单独的类，它是 device 为 `meta` 的普通 `Tensor`；FakeTensor 是 `Tensor` 的 Python 子类，内部包着一个 Meta Tensor，另外多了几个字段：
>
> ```mermaid
> %% 图：Meta Tensor 与 FakeTensor 的类关系
> classDiagram
>     direction LR
>     class Tensor {
>         shape、stride、dtype
>         device
>         Storage（数据）
>     }
>     class FakeTensor {
>         fake_device
>         fake_mode
>         constant
>         device 属性返回 fake_device
>     }
>     class FakeTensorMode {
>         shape_env
>         拦截每一次算子调用
>     }
>     Tensor <|-- FakeTensor : Python 子类
>     FakeTensor --> FakeTensorMode : fake_mode
>     note for Tensor "Meta Tensor：device 为 meta、没有数据的 Tensor"
> ```
>
> | 多出来的东西 | 字段 | 用处 |
> |---|---|---|
> | 假装的 device | `FakeTensor.fake_device` | Meta Tensor 的 device 一律是 `meta`，看不出原来在 CPU 还是 CUDA。FakeTensor 记下真实 Tensor 的 device，`x.device` 返回的是它，所以程序里按 device 写的分支照常走，两个输入 device 不一致时照常报错 |
> | 所属的模式 | `FakeTensor.fake_mode`，指向一个 `FakeTensorMode` | 模式拦截每一次算子调用：用 Meta Kernel 算出输出的 shape、dtype，按输入的 device 定出输出的 `fake_device`，再把结果包成新的 FakeTensor |
> | 符号 shape | `FakeTensorMode.shape_env` | shape 的某一维可以是符号 `s0` 而不是整数，Dynamic Shape 靠它（第六章 §3） |
> | 常量的真实值 | `FakeTensor.constant` | 只有一个元素、编译时就知道值的 Tensor（如 `torch.tensor(3)`）保留真实值，编译时可以直接读出来 |
>
>
> Table: FakeTensor 比 Meta Tensor 多出来的东西

#### 2.3 `f` 的字节码逐条求值

把 `f` 的字节码（按 CPython 3.12，省略开头的 `RESUME` 和 `LOAD_ATTR relu` 先压的 NULL）逐条走一遍。模拟栈上放的不是真实 Tensor，而是 `VariableTracker`，下表记作 `T(·)`：它内部持有 FakeTensor，并指向对应的 FX 节点。

| 字节码 | 模拟栈（栈顶在右） | 产出的 FX 节点 |
|---|---|---|
| `LOAD_FAST x` | `[ T(x) ]` | `placeholder l_x_` |
| `LOAD_FAST weight` | `[ T(x), T(weight) ]` | `placeholder l_weight_` |
| `BINARY_OP @` | `[ T(matmul) ]` | `call_function matmul` |
| `LOAD_FAST bias` | `[ T(matmul), T(bias) ]` | `placeholder l_bias_` |
| `BINARY_OP +` | `[ T(y) ]` | `call_function add` |
| `STORE_FAST y` | `[ ]` | y 记入模拟的局部变量表 |
| `LOAD_FAST x` | `[ T(x) ]` | |
| `LOAD_ATTR shape` | `[ Size(128, 32) ]` | Python 值，栈上折叠 |
| `LOAD_CONST 0` | `[ Size(128, 32), 0 ]` | |
| `BINARY_SUBSCR` | `[ 128 ]` | FakeTensor 的元数据 |
| `LOAD_CONST 64` | `[ 128, 64 ]` | |
| `COMPARE_OP >` | `[ True ]` | 编译期算出，记 Guard |
| `POP_JUMP_IF_FALSE` | 跳转方向已静态决定 | 继续追踪 relu 分支 |
| `LOAD_GLOBAL torch` | `[ torch ]` | |
| `LOAD_ATTR relu` | `[ torch.relu ]` | Python 值，记 Guard |
| `LOAD_FAST y` | `[ torch.relu, T(y) ]` | |
| `CALL 1` | `[ T(relu) ]` | `call_function relu` |
| `RETURN_VALUE` | `[ ]` | `output (relu,)` |

Table: Dynamo 逐条解释 f 的字节码：模拟栈的变化与产出的 FX 节点

{% include anim.html name="pytorch-compilation-and-graph-optimization-bytecode-steps" title="Dynamo 逐条符号求值 f 的字节码的逐步演示：模拟栈、FX 节点与 Guard 一起变化" %}

> [!NOTE] Java 经验参照：Truffle 的部分求值
> 熟悉 GraalVM Truffle 的读者可以把这一步看作一种部分求值（partial evaluation）：把一部分输入当作已知量，能算的在编译期算掉，算不了的留作残余代码。Dynamo 把 Python 值当已知量在模拟栈上折叠，Tensor 操作作为残余进入 FX Graph。特化的对象不同：Truffle 特化的是语言解释器（被解释的程序当常量），Dynamo 特化的是用户函数本身。两边都要记下「当作已知量」的前提，在前提不成立时让产物失效；Dynamo 这边记下的就是 Guard。

#### 2.4 条件读 shape 与条件读数值

`f` 的条件 `x.shape[0] > 64` 读的是 **shape**，`COMPARE_OP` 在编译时就得到 `True`，所以能一路追踪下去。把条件换成 `if x.sum() > 0`（下文记作 `f_val`），读的是 Tensor 里的**数值**，`COMPARE_OP` 得到的是 `T(...)`，`POP_JUMP_IF_FALSE` 无法决定跳转方向，Dynamo 只能在这里停止捕获，这叫 **Graph Break**。两种条件逐步对比：

| | `if x.shape[0] > 64` | `if x.sum() > 0` |
|---|---|---|
| 条件读的是 | shape，属于元数据 | Tensor 里的数值 |
| 编译时知不知道 | 知道：FakeTensor 带着 shape，`x.shape[0]` 是 Python 整数 `128` | 不知道：FakeTensor 不持有数据，`x.sum()` 是 `T(...)` |
| `COMPARE_OP` 的结果 | `128 > 64`，得到 Python 的 `True` | `T(...) > 0`，得到的还是 `T(...)` |
| `POP_JUMP_IF_FALSE` | 方向已定，继续追踪 `relu` 分支 | 方向未知，Graph Break |

Table: 两种分支条件走到 COMPARE_OP 时的区别

**说明**：

1. 两个都是 `if`，区别在条件的结果编译时有没有。`x.sum() > 0` 在 Eager 里算出来的也不是 `True` / `False`，而是一个只含一个 bool 的 Tensor；`if` 对它调用 `bool()`，从 Tensor 里读出那个数，才得到 Python 的真假。编译时 Tensor 里没有数据，这一步读不出来。
2. `x.shape[0] > 64` 走到 `else` 分支不属于这种情况。batch 是 32 时 `COMPARE_OP` 得到 Python 的 `False`，跳转方向同样已定，Dynamo 继续追踪 `tanh` 分支，得到另一张完整的图，没有 Graph Break（本章 §5）。
3. Graph Break 之后：到此为止的节点先编译成一张图，`if` 交还 Python 在运行时求值，两个分支各自在第一次走到时再编译成一张图（[第六章 §1 的例子](#1-graph-break捕获的边界)）。

### 3. 产出三样东西

一次成功的捕获产出：

- **① FX Graph**：torch 级的 Tensor 计算图
- **② Guard 列表**：捕获过程中依赖的所有假设（第六章）
- **③ 改写的字节码**：原帧的替代品：调用编译后的图，加上无法捕获部分的原始 Python

第三项使原函数仍然是 Python 函数：被替换的只是它执行时的帧，用户不需要把模型换成另一种格式。

![Dynamo 的三样产物存放在哪里](/img/in-post/pytorch-compilation-and-graph-optimization-dynamo-outputs.svg)

**说明**：

1. ② 和 ③ 成对存放。一次编译得到一条 `CacheEntry`，它的 `guard_manager` 是 ②，`code` 是 ③。条目挂在 `f` 的 code object 上（CPython 给每个 code object 留了 extra 槽位），不在函数对象上。
2. ① 不直接存放。FX Graph 交给 backend，编译出一个可调用对象，以 `__compiled_fn_` 开头的名字放进 `f` 的全局变量表；③ 按这个名字取出它并调用。
3. `f.__code__` 自始至终是原来的字节码。被替换的是每次调用时的**帧**，过程如下图。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：调用 f 时原帧怎样被替换
flowchart TB
    CALL["<b>调用 f(x, weight, bias)</b><br/>• CPython 为 f 建好一帧：原字节码 + 三个实参<br/>• 执行之前，帧求值钩子先拿到这一帧"]
    CALL --> LOOK["<b>查缓存</b><br/>• 从原 code object 的 extra 槽位取出 cache_entry_list<br/>• 用这一帧的实参逐条检查 Guard"]
    LOOK --> HIT{"有一条的 Guard 全部成立？"}
    HIT -->|"有"| RUN["<b>换帧执行</b><br/>• 用这一条的 code 新建一帧<br/>• 把原帧的实参拷进新帧<br/>• 执行新帧，原帧的字节码不再执行"]
    HIT -->|"没有"| COMP["<b>编译</b><br/>• Dynamo 符号求值原帧的字节码<br/>• 得到 FX Graph、Guard、新 code object<br/>• 追加一条 CacheEntry"]
    COMP --> RUN
    RUN --> RET["新帧的返回值交还调用方"]
```

第一次调用时链表是空的，走「没有」一支。之后同 shape 的调用走「有」一支，开销只剩检查 Guard。

> [!NOTE] Java 经验参照：编译单元
> HotSpot 以方法为单位编译（加上内联进来的被调方法，以及热循环的栈上替换入口）：方法的字节码变成机器码，语义单元不变。Dynamo 沿着这一次调用实际走过的路径追踪字节码，只把其中的 Tensor 操作抽成图；列表操作、字典查找、字符串格式化这些 Python 逻辑，要么在符号求值时折叠掉，要么留在改写后的字节码里继续由 CPython 执行。编译产物与残余的 Python 代码交织在同一个函数里，这种做法更接近追踪式 JIT，而不是 HotSpot 的方法级 JIT。

### 4. 看一眼 Dynamo 的图：只有被走到的分支

`torch.compile` 的 `backend` 参数决定 Dynamo 捕获完图之后交给谁。它指的**不是**编译器术语里的后端，而是「Dynamo 之后的一切」，AOTAutograd 也算在内。三个内置选项把流水线截断在不同位置：

| `backend=` | Dynamo 之后做什么 | 对应编译器阶段 | 用途 |
|---|---|---|---|
| `"eager"` | 什么都不做，把捕获的图原样逐算子执行 | 只有前端 | 排查前端问题：图捕获得对不对、哪里断了 |
| `"aot_eager"` | 跑 AOTAutograd，得到前后向图后逐算子执行 | 前端 + 中端 | 排查中端问题：反向图、函数化是否正确 |
| `"inductor"`（默认） | 跑 AOTAutograd，再交给 Inductor 生成代码 | 前端 + 中端 + 后端 | 正常使用 |

Table: 三个内置 backend 对应的流水线截断位置

本文用**前端 / 中端 / 后端**指编译器的阶段，用代码格式的 `backend` 指这个参数。

`backend` 也接受任意一个函数：接收捕获到的 `GraphModule` 和示例输入，返回一个可调用对象。传一个只打印不优化的函数，就能直接观察 Dynamo 的图：

```python title="print_backend：只打印不优化的自定义 backend"
def print_backend(gm: torch.fx.GraphModule, example_inputs):
    gm.graph.print_tabular()
    return gm.forward          # 不做优化，原样返回；效果等同于 backend="eager"

x = torch.randn(128, 32, device="cuda", requires_grad=True)
weight = torch.randn(32, 64, device="cuda", requires_grad=True)
bias = torch.randn(64, device="cuda", requires_grad=True)

torch.compile(f, backend=print_backend)(x, weight, bias)
```

`symbolic_trace` 在这个函数上失败了，Dynamo 则成功，而且图里**只有被走到的那个分支**：

```text title="Dynamo 捕获的图：只有被走到的分支"
opcode         name       target                      args                 kwargs
-------------  ---------  --------------------------  -------------------  --------
placeholder    l_x_       L_x_                        ()                   {}
placeholder    l_weight_  L_weight_                   ()                   {}
placeholder    l_bias_    L_bias_                     ()                   {}
call_function  matmul     <built-in function matmul>  (l_x_, l_weight_)    {}
call_function  y          <built-in function add>     (matmul, l_bias_)    {}
call_function  relu       <built-in method relu ...>  (y,)                 {}
output         output     output                      ((relu,),)           {}
```

`tanh` 不在图里，`if` 也不在图里。除了 `placeholder` 的命名（`L_x_` 表示「局部变量 x」，来自 Dynamo 对帧的分析），这张图与第二章 `symbolic_trace(f_body)` 的结果相同：Dynamo 把带分支的 `f` 捕获成了不带分支的 `f_body`。

**说明**：Dynamo 符号求值到 `x.shape[0] > 64` 时，FakeTensor 告诉它 `x.shape[0]` 是 `128`，于是这个比较在**编译期**被算成 `True`，`POP_JUMP_IF_FALSE` 指令被静态决定，只有 `relu` 分支被继续追踪。

### 5. 代价：Guard

这张图**只对 `x.shape[0] == 128` 正确**。换一个 batch 为 32 的输入，正确的程序应该走 `tanh`，而这张图会算 `relu`。所以 Dynamo 在捕获的同时记录了它依赖的假设，称为 Guard：

```text title="Dynamo 记录的 Guard"
L['x'].size()[0] == 128        # 以及 dtype、device、requires_grad 等，第六章展开
```

这个 `128` 来自**第一次调用的输入**：`torch.compile(f)` 包装时不编译，第一次调用才拿到真实输入、开始捕获。如果第一次调用用的是 batch 32，捕获到的就会是 `tanh` 那张图。

下次调用时先检查 Guard，不满足就重新捕获。那一次如果 batch 是 32，会走到 `tanh` 分支，得到另一张图，配另一组 Guard。两张图、两组 Guard 并存，各自服务于满足自己假设的输入。

两种追踪器的区别：

| | `symbolic_trace` | Dynamo |
|---|---|---|
| 分支条件依赖 Tensor 元数据（`x.shape[0] > 64`） | 报错 | 用 FakeTensor 算出结果，**特化**到当前分支，记录 Guard |
| 分支条件依赖 Tensor 值（`x.sum() > 0`） | 报错 | 编译期算不出值，在此处**切断图**，条件交给 Python 运行时判断（第六章 Graph Break） |
| 产出 | 一张图，或失败 | 一张或多张图 + Guard + 改写的字节码；不支持处 Graph Break 回退而非失败 |

Table: symbolic_trace 与 Dynamo 的根本分歧

`symbolic_trace` 试图得到一张对所有输入都成立的图，做不到就放弃；Dynamo 只承诺得到一张对**当前输入**成立的图，并用 Guard 记下「当前输入」的范围。代价是产物不通用，好处是默认配置下很少因为代码写法而失败：遇到不支持的结构就 Graph Break，交还 Python。`fullgraph=True` 下的 Graph Break、后端编译失败仍然会报错。

> [!NOTE] Java 经验参照：假设从哪里来
> HotSpot 的 C2 做投机优化时，依据的是解释执行和 C1 阶段积累的 profile：某个调用点见过哪些类型、分支走向的统计。Dynamo 没有收集 profile 的阶段，假设来自触发编译的那一次调用的实参（shape、dtype、device）和捕获时读到的 Python 值。样本只有一次，第一次调用的输入不典型时，产物的假设很快会被打破（第六章 §2、§3）。

### 6. 捕获到此为止

Dynamo 的图只有前向，并且是 torch 级的；`if` 已经被特化掉，后面两段看到的是一张直线图。反向图和 ATen 级的算子由中端得到。

## 四、中端：AOTAutograd 变换

前端产出的图是 torch 级、只有前向、可能含有 in-place 操作。后端想要的是 ATen 级、前向反向齐全、没有副作用的图。中端负责这之间的全部变换：**IR 进，IR 出**，不接触 Python 源码，也不接触硬件。

### 1. 问题：反向图从哪里来

[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)讲过，Eager 的反向图是**运行时动态构建**的：**前向每执行一个算子，Autograd 就挂一个 `grad_fn` 节点，`backward()` 时沿着这些节点回溯。**

这对编译器是个障碍。编译器希望前向和反向都是提前已知的整图，才能对两者都做融合和内存规划。但 Dynamo 捕获的只是前向的 Python 语义，反向还不存在。

AOTAutograd 的名字就是它的做法：**Ahead-Of-Time** 地运行一遍 Autograd。

### 2. 做法：用 FakeTensor 跑一遍前向加反向

1. 输入：Dynamo 的 torch 级前向图
2. 用 FakeTensor 执行这张图，同时让 Autograd 正常记录 grad_fn
3. 对输出调用反向，Autograd 引擎沿 grad_fn 回溯，每一步也被追踪成节点
4. 得到一张 joint graph：前向 + 反向在同一张 FX Graph 中
5. 切分（partition）为两张图：前向图、反向图

这里复用的正是[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)的 Autograd 引擎和[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)的 Autograd DispatchKey：追踪过程中每个算子仍然经过 Autograd 包装层、记录反向节点，只是底层执行的是 Meta Kernel 而非真实 Kernel。**AOTAutograd 没有重新实现求导规则，它借用了 Eager 的求导规则，只是把过程记录下来。**

把这一节的追踪和下一节的切分连起来，对 `f` 而言就是下图：joint graph 里前向节点和反向节点同在一张图上，切分器在两者之间找一条"割线"，割线穿过的中间值就是需要从前向传给反向的 saved tensors。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：AOTAutograd 的 joint graph：前向与反向节点在同一张图上，切分器的割线决定哪些中间值成为 saved tensors
flowchart TB
    IN["<b>Dynamo 的 torch 级前向图</b><br/>matmul → add → relu"]
    IN --> TR["<b>用 FakeTensor 追踪</b><br/>• 执行前向，Autograd 照常记录 grad_fn<br/>• 对输出调用反向，引擎回溯的每一步也被追踪成节点"]
    TR --> JG
    subgraph JG["joint graph：前向 + 反向在同一张 FX Graph 里"]
        direction TB
        MM["<b>aten.mm(x, weight)</b><br/>• 输入 x、weight 反向要用<br/>• 保存"]
        ADD["<b>aten.add(mm, bias)</b><br/>• 反向不需要<br/>• 体积大、重算便宜<br/>• 不保存"]
        RL["<b>aten.relu(add)</b><br/>• threshold_backward 需要<br/>• 保存"]
        THB["aten.threshold_backward(tangent, relu, 0)"]
        GR["<b>三个梯度</b><br/>• aten.mm(grad, weight.t) → grad_x<br/>• aten.mm(x.t, grad) → grad_weight<br/>• aten.sum(grad, 0) → grad_bias"]
        MM --> ADD --> RL --> THB --> GR
    end
    JG --> CUT["<b>min-cut 分区</b><br/>• 在前向节点与反向节点之间找一条割线<br/>• 目标：割线穿过的张量总体积最小<br/>• 体积小、重算贵 → 保存<br/>• 体积大、重算便宜 → 留给反向重算"]
    CUT --> FW["<b>前向图</b><br/>• 输出：relu<br/>• 额外输出 saved tensors：relu、x、weight"]
    CUT --> BW["<b>反向图</b><br/>• 输入：saved tensors + tangent<br/>• 输出：三个梯度"]
    FW -.->|"saved tensors"| BW
    BW --> TRADE["<b>权衡</b><br/>• 多保存：显存高、反向快<br/>• 少保存：显存低、反向多算一段前向<br/>• 与 Activation Checkpointing 是同一种取舍"]
    classDef saved fill:#e3f2e1,stroke:#2e7d32;
    classDef recomp fill:#fff3e0,stroke:#ef6c00;
    classDef bwd fill:#e8eaf6,stroke:#3949ab;
    classDef note fill:#fafafa,stroke:#9e9e9e,stroke-dasharray: 4 3;
    class MM,RL saved;
    class ADD recomp;
    class THB,GR bwd;
    class TRADE note;
```

绿色节点的输出（或输入）被保存下来，成为前向图的额外输出、反向图的额外输入。橙色节点的输出不保存：对 `f` 来说反向不需要它。

上图是过程。joint graph 本身是一个数据结构，`f` 的 joint graph 有哪些节点、哪些边、割线画在哪里，如下图：

![f 的 joint graph：节点、边与割线](/img/in-post/pytorch-compilation-and-graph-optimization-joint-graph.svg)

**说明**：

1. joint graph 是一张普通的 FX Graph。每个方框是一个 `Node`，方框里第一行是节点名，第二行是它调用的算子；箭头从产生值的节点指向使用这个值的节点。灰色方框是 `placeholder`，即图的输入。图里用的是分解之前的算子名，默认 backend 会把 `threshold_backward` 和 `t` 再拆开（§5）。
2. 切分就是在这张图上画一条割线，把节点分成两组：左边的节点进前向图，右边的节点进反向图。
3. 穿过割线的边有三条：`primals_1` → `t_1`、`primals_2` → `t`、`relu` → `threshold_backward`。这三条边上的值就是 saved tensors：在前向图里它们是额外的输出，在反向图里它们是额外的输入。
4. `add` 的输出只被 `relu` 使用，没有边穿到右边，所以不保存。
5. 右边三个带 `grad_` 的节点是反向图的输出，依次是 `x`、`weight`、`bias` 的梯度。

### 3. 切分：什么该保存，什么该重算

#### 3.1 判断标准

前向和反向之间需要传递中间值：`relu` 的反向需要知道前向输出哪些位置为正。Eager 里这些值由 `grad_fn` 的 saved tensors 持有（见[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)）。编译后，它们成为前向图的额外输出、反向图的额外输入。

反向要用到一个中间值时，有两种办法：

- **保存**：前向算完留着，反向直接取。占显存，不多花计算；
- **重算**：只保存它的上游，反向里再算一遍。省显存，多花一次计算。

默认的切分器（min-cut partitioner）给每个值估一个代价，找总代价最小的割线。它按算子的种类决定能不能重算：

| 值由谁算出 | 能不能在反向里重算 | 原因 |
|---|---|---|
| 逐元素算子、view | 能 | 计算便宜，还能和反向里的算子融合 |
| 矩阵乘、卷积、attention | 不能 | 计算量大 |
| 归约，且输出比输入小很多 | 不能 | 输出很小，保存它最划算 |

Table: 切分器按算子种类决定一个值能不能重算

[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)里的 Activation Checkpointing 也是「少保存、多重算」，那里由用户指定重算哪一段，这里由切分器自动决定。

#### 3.2 例子：重算一个 `sin`，少保存一份中间值

`f` 里没有值得重算的值：要重算 `relu` 得先有 `add` 的结果，`add` 来自矩阵乘，矩阵乘不重算；改为保存 `add`，又和保存 `relu` 一样大。换一个只有逐元素算子的函数：

```python title="g：两个逐元素算子"
def g(x):
    return torch.cos(torch.sin(x))
```

记 `s = sin(x)`，`y = cos(s)`。按链式法则，`x` 的梯度是 `−sin(s) × cos(x)`，反向要用 `s` 和 `x` 两个值。取 `x = [0, 1]`：

![反向要用的 s：保存一份，还是用 x 再算一次](/img/in-post/pytorch-compilation-and-graph-optimization-save-or-recompute.svg)

**说明**：

1. 左边是 Eager。`cos` 的 `grad_fn` 保存它的输入 `s`，`sin` 的 `grad_fn` 保存它的输入 `x`，一共两份。
2. 右边是切分器的结果。`s` 由 `sin` 算出，`sin` 是逐元素算子，可以重算；`x` 反正要保存，有了它就能算出 `s`。所以只保存 `x`，反向里多做一次 `sin`。
3. 两边的梯度相同。显存省下一份 `s`；多出来的 `sin` 和反向里的 `sin`、`cos`、乘法都是逐元素算子，可以合成一个 Kernel，不会多读写一次显存（第五章）。

### 4. 词汇下降与函数化

AOTAutograd 同时完成两件事，让图对后端更友好：

**词汇下降**：torch 级节点在追踪时经过 Dispatcher，被记录为 ATen 级算子。`operator.matmul` 变成 `aten.mm.default`（因为输入是二维），`operator.add` 变成 `aten.add.Tensor`。同时应用一组**分解**（decomposition），把复合算子拆成更基础的算子，减少后端需要支持的算子数量。

一个 ATen 调用被追踪到时（`torch/fx/experimental/proxy_tensor.py` 的 `proxy_call`），按顺序看两处：

1. **分解表**：编译时传给 AOTAutograd 的一张「算子 → 分解函数」的表，Inductor 传的是 `select_decomp_table()`，里面包含 `torch/_decomp` 的核心分解表。表里有这个算子，就执行分解函数，图里记下它调用的更小的算子；
2. **`CompositeImplicitAutograd` 实现**：算子的实现挂在这个别名 Key 上，并且这个设备的后端 Key 上没有自己的实现（与 Autograd 槽位取 Implicit 实现的条件相同，见[《Dispatcher 与算子系统》「别名 Key 怎样展开成格子」](/pytorch-dispatcher-and-operator-system.html#5-别名-key-怎样展开成格子)），就执行它的函数体，图里记下函数体里的子算子。

两处都不命中的算子（实现挂在后端 Key 或 `CompositeExplicitAutograd` 上，分解表里也没有），在图里保留成一个节点。自定义算子通常就是这样留到 Inductor 的，Inductor 怎样处理它，见[第五章「融合决策」](#3-融合决策)。

**函数化**（functionalization）：把 in-place 操作和 view 上的写入改写成纯函数形式。`x.add_(y)` 变成 `x_new = aten.add(x, y)` 并追踪后续对 `x` 的引用。目的是让图没有副作用，编译器才能安全地重排、融合、复用内存。

函数化依赖 Schema 里的 alias 与 mutability 标注（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)里的 `Tensor(a!)`）。这解释了[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)为什么把“修改了输入却不声明”列为最危险的错误：函数化会认为算子是纯的，编译器据此重排，结果静默出错。

### 5. 看一眼前向图与反向图

#### 5.1 不带分解表：算子与 Eager 一一对应

编译栈的每一段都可以通过环境变量 `TORCH_LOGS` 打开日志，值是逗号分隔的日志类别名。查看 AOTAutograd 产出的两张图：

```bash title="TORCH_LOGS=aot_graphs 查看 AOTAutograd 的图"
# demo.py 里写 torch.compile(f, backend="aot_eager")
TORCH_LOGS="aot_graphs" python demo.py
```

`aot_eager` 不带分解表，图里的算子和 Eager 的一一对应，便于对照链式法则。

前向图（简化）：

```python title="AOTAutograd 的前向图（简化）"
def forward(self, primals_1, primals_2, primals_3):
    mm = torch.ops.aten.mm.default(primals_1, primals_2)
    add = torch.ops.aten.add.Tensor(mm, primals_3)
    relu = torch.ops.aten.relu.default(add)
    return (relu, primals_1, primals_2, relu)   # 输出 + 为反向保存的值
```

`return` 的 4 个值里，第 0 个是 `f` 的输出，后 3 个是为反向保存的值。这 3 个值不留在图里，也不放进全局变量：运行时包装把返回的元组切开，第 0 个交给调用方，后 3 个用 `ctx.save_for_backward(...)` 存进这一次调用产生的 `grad_fn` 节点。`backward()` 走到这个节点时，再把它们取出来，作为反向图的前三个参数（[§6 的图](#6-输出如何接回-eager)）。

反向图（简化）：

```python title="AOTAutograd 的反向图（简化）"
# !ref bw-sig
def forward(self, primals_1, primals_2, relu, tangents_1):
    # !ref bw-thb +1
    threshold_backward = torch.ops.aten.threshold_backward.default(
        tangents_1, relu, 0)
    # !ref bw-gx +1
    t = torch.ops.aten.t.default(primals_2)
    mm_1 = torch.ops.aten.mm.default(threshold_backward, t)
    # !ref bw-gw +1
    t_1 = torch.ops.aten.t.default(primals_1)
    mm_2 = torch.ops.aten.mm.default(t_1, threshold_backward)
    # !ref bw-gb +1
    sum_1 = torch.ops.aten.sum.dim_IntList(threshold_backward, [0], True)
    view = torch.ops.aten.view.default(sum_1, [64])
    # !ref bw-ret
    return (mm_1, mm_2, view)
```

**说明**：

1. [函数名也叫 `forward`](#bw-sig)。两张图都是 `GraphModule`，而 `GraphModule` 是 `nn.Module`；FX 为每个 `GraphModule` 生成的方法一律叫 `forward`，意思是“调用这个模块时执行的代码”，不是“前向传播”。区分两张图要看日志里的标题（`Forward graph` / `Backward graph`）。四个参数里，前三个是前向保存下来的值，`tangents_1` 是上游传来的、对输出 `relu` 的梯度，shape 是 `(128, 64)`。
2. [`threshold_backward`](#bw-thb) 是 `relu` 的反向：`relu` 大于 0 的位置，梯度原样通过；其余位置置 0。结果的 shape 仍是 `(128, 64)`。
3. [`t` 和 `mm_1`](#bw-gx) 算 `x` 的梯度：上一步的结果乘以 `weight` 的转置，`(128, 64) @ (64, 32)` 得到 `(128, 32)`。
4. [`t_1` 和 `mm_2`](#bw-gw) 算 `weight` 的梯度：`x` 的转置乘以第 2 步的结果，`(32, 128) @ (128, 64)` 得到 `(32, 64)`。
5. [`sum_1` 和 `view`](#bw-gb) 算 `bias` 的梯度：前向里 `bias` 被广播到 128 行，反向就沿第 0 维把 128 行加起来，得到 `(1, 64)`，再改形状成 `(64,)`。
6. [`return`](#bw-ret) 按 `x`、`weight`、`bias` 的顺序返回三个梯度。

这六步就是[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)手推的链式法则。两张图的节点都已是 `torch.ops.aten.*`，与[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)的 Schema 一一对应。

#### 5.2 带分解表：默认 backend 的写法

换回默认的 `backend="inductor"`，§4 说的分解就会起作用，反向图里有两个算子换了写法：

| `aot_eager`：不带分解表 | `inductor`：带分解表 |
|---|---|
| `threshold_backward(tangents_1, relu, 0)` | `le = le.Scalar(relu, 0)`，再 `where(le, 0, tangents_1)` |
| `t(primals_2)`、`t(primals_1)` | `permute(…, [1, 0])` |
| `mm`、`sum`、`view` | 不变 |

Table: 同一张反向图在两种 backend 下的算子

保存的值也会跟着变：

- 反向只用到 `le` 的结果，所以前向图可以多算一步 `le`，保存这个 bool 掩码（每个元素 1 字节），不再保存 `relu`（每个元素 4 字节）；
- 日志里保存的可能不是 `primals_1`、`primals_2`，而是它们的转置。转置是 view，和原来的 Tensor 共用存储，不多占显存。

### 6. 输出如何接回 Eager

到这里，前向图和反向图都还只是 FX Graph，是 IR，不能直接执行。两张图的来历相同：都是从同一次 FakeTensor 追踪得到的 joint graph 上切下来的。追踪只产出图，**编译指的是下一步：把图交给后端（默认是 Inductor）生成可以执行的代码**。这一步两张图各做一次，时间不同：

| | 什么时候交给后端编译 |
|---|---|
| 前向图 | 追踪和切分完成后立即编译 |
| 反向图 | 默认推迟到第一次 `backward()` 走到这里时才编译；保存的值里带符号 shape（Dynamic Shape）时，和前向图一起编译 |

Table: 前向图与反向图各在什么时候编译

AOTAutograd 把编译产物包进一个 `torch.autograd.Function`（[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)讨论过的自定义 Function）：前向调用编译后的前向图，并把保存的值存进节点；反向取出保存的值，调用编译后的反向图。

![编译区域在 Eager 反向图里是一个 grad_fn 节点](/img/in-post/pytorch-compilation-and-graph-optimization-grad-fn-node.svg)

**说明**：

1. 编译后的前向图返回 4 个值。第 0 个成为 `y`，交给调用方；后 3 个由 `ctx.save_for_backward(...)` 存进节点的 `saved_tensors`。
2. `y.grad_fn` 指向的 `CompiledFunctionBackward` 是每次前向调用新建的一个节点，这一次调用保存的值只属于它。
3. `backward()` 沿 `SumBackward0` 走到这个节点，节点取出 `saved_tensors`，连同上游传来的梯度一起传给编译后的反向图，得到三个梯度。
4. 三个梯度沿 `next_functions` 的三条边交给 `x`、`weight`、`bias` 各自的 `AccumulateGrad`，累加到 `.grad`。

从 Eager Autograd 引擎的角度看，**整个编译区域是一个 `grad_fn` 节点**。用户调用 `loss.backward()` 时，引擎回溯到这个节点，调用它的反向，里面是编译好的 Kernel。编译区域外的算子仍由 Eager Autograd 正常处理，所以编译过的函数和普通代码可以放在同一个模型里。

## 五、后端：TorchInductor 代码生成

### 1. 输入与输出

Inductor 接收 ATen 级的 FX Graph（前向图和反向图各处理一次），每张图输出**一个 Python 源文件**，内含：

- 若干 Kernel 的源码，目标语言按 Tensor 所在的 device 选（见下表）；
- 一个 `call(args)` 函数：按顺序分配内存、调用 Kernel、释放内存、返回结果。

Kernel 的源码不另存文件，而是作为字符串写在这个 Python 文件里。Triton Kernel 是传给 `async_compile.triton(...)` 的字符串，C++ 函数是传给 `async_compile.cpp_pybinding(...)` 的字符串。文件被加载时，这两个函数再调用 Triton 编译器或系统的 C++ 编译器，把字符串编成可以执行的 Kernel。所以 CPU 上生成的也是一个 Python 文件，C++ 代码在它里面。

| device | 默认生成的 Kernel | 能不能换 |
|---|---|---|
| CUDA | Triton | 配置项 `torch._inductor.config.cuda_backend`，默认 `triton`，另有实验性的 `halide`、`pallas` |
| CPU | C++，用 OpenMP 做多线程、SIMD 做向量化 | 配置项 `cpu_backend`，默认 `cpp`，另有实验性的 `triton`、`halide`、`pallas` |
| Intel GPU（`xpu`） | Triton | 只有 `triton` |
| Apple GPU（`mps`） | Metal | |

Table: Inductor 在各种 device 上默认生成的 Kernel

这个文件可以直接读：**Inductor 的产物是源码，不是二进制**。从源码到二进制的那一步，交给下游的 Triton 编译器或 C++ 编译器（§6）。

### 2. 内部步骤

| 步骤 | 做什么 | 得到什么 |
|---|---|---|
| 1. 分解与 lowering | 把 ATen 节点进一步分解，再逐个换成 Inductor IR 的节点 | Inductor IR |
| 2. 调度（Scheduling） | 决定哪些 IR 节点合并成一个 Kernel | 融合后的节点序列 |
| 3. 内存规划 | 决定每个 buffer 何时分配、何时释放、能否复用 | 每个 buffer 的生命周期 |
| 4. 代码生成 | 为每个节点生成 Kernel 源码，再生成 `call()` | Triton / C++ 源码加 `call()` |

Table: Inductor 的四个内部步骤

Inductor IR 是 Inductor 自己的中间表示，定义在 `torch/_inductor/ir.py`，和 FX Graph 是两套数据结构。FX Graph 的节点记的是“调用哪个算子”。Inductor IR 的节点记的是“输出的每个元素怎么算”，是**循环级的**：一个逐元素算子不是“对 Tensor 做 add”，而是“对索引 `i`，输出 `a[i] + b[i]`”。`f` 用到其中三种节点：

| IR 节点 | 记的是什么 | `f` 里的例子 |
|---|---|---|
| `Pointwise` | 一个函数：给定输出的索引，算出该位置的值 | `add`、`relu` |
| `Reduction` | 同上，外加一个归约方式（求和、取最大值等） | 反向图里的 `sum` |
| `ExternKernel` | 不展开成循环，记下要调用的外部函数 | `mm` |

Table: f 用到的三种 Inductor IR 节点

这种表示让融合成为函数的复合：`relu(add(a, b))` 在索引 `i` 上就是 `max(a[i] + b[i], 0)`，是一个循环体。

四个步骤在 `f` 的前向图上的结果如下图：三个 ATen 节点进去，一个 cuBLAS 调用加一个 Triton Kernel 出来。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：Inductor 的内部步骤：ATen 节点 lowering 到循环级 IR，Scheduler 把相邻 pointwise 融合成一个 kernel
flowchart TB
    IN["<b>ATen 级 FX Graph</b><br/>aten.mm → aten.add → aten.relu"]
    IN --> LOW["<b>lowering：降到 Inductor IR</b><br/>每个节点变成 “给定索引 i，如何算出该位置的值”"]
    LOW --> IR
    subgraph IR["Inductor IR"]
        EK["<b>mm：ExternKernel</b><br/>不生成代码，调 cuBLAS"]
        PW1["<b>add：Pointwise</b><br/>i → buf0#91;i#93; + bias#91;i % 64#93;"]
        PW2["<b>relu：Pointwise</b><br/>i → max(add(i), 0)"]
        EK --> PW1 --> PW2
    end
    IR --> SCH["<b>Scheduler 融合决策</b><br/>• 相邻 pointwise 合并为一个循环体<br/>• 循环体：max(buf0#91;i#93; + bias#91;i % 64#93;, 0)<br/>• reduction 可以吸收它前面的 pointwise<br/>• ExternKernel 是黑盒，不参与融合"]
    SCH --> MEM["<b>内存规划</b><br/>• mm 的输出 buf0 被融合 Kernel 读完后不再被引用<br/>• relu 的输出原地写回：buf1 = buf0"]
    MEM --> CG["<b>代码生成</b><br/>• CUDA：Triton Kernel 源码<br/>• CPU：C++ 源码，OpenMP 加 SIMD<br/>• 两者都配一个 Python 的 call()"]
    CG --> CC["<b>编译缓存</b><br/>• FX Graph 缓存：存生成的源码<br/>• Triton 缓存：存编译出的 cubin<br/>• 命中则跳过生成与编译"]
    CC --> OUT["<b>产物</b><br/>• extern mm<br/>• triton_poi_fused_add_relu_0<br/>• 2 次 launch，没有新增的中间 Tensor"]
    classDef ext fill:#eceff1,stroke:#546e7a;
    classDef pw fill:#e3f2fd,stroke:#1565c0;
    classDef stage fill:#fffde7,stroke:#f9a825;
    class EK ext;
    class PW1,PW2 pw;
    class LOW,SCH,MEM,CG,CC stage;
```

上图是步骤。第 2、3 步改动的是数据：IR 节点的个数和它们占用的 buffer。融合前后各有哪些节点、哪些 buffer，融合 Kernel 怎样读写这块内存，如下图：

![融合前后的 IR 节点与 buffer，以及融合 Kernel 怎样按下标读写](/img/in-post/pytorch-compilation-and-graph-optimization-fusion-buffers.svg)

**说明**：

1. 融合前，三个 IR 节点各有一个输出 buffer。每个 buffer 是 `(128, 64)` 的 float32，共 8192 个元素、32 KB；后一个节点读前一个节点的 buffer。
2. 融合：`add` 和 `relu` 都是“给定下标，算出一个元素”的函数，把 `add` 的函数代入 `relu` 的函数，得到一个循环体 `max(buf0[i] + bias[i % 64], 0)`。两个节点合成一个 `FusedSchedulerNode`，`add` 的输出不再是 buffer，只是循环体里的一个临时值。
3. 内存规划：`mm` 的输出只被融合节点读，而且每个下标都是先读后写同一个位置，所以融合节点的输出直接写回 `mm` 的那块内存。三个 buffer 变成一次分配。生成代码里这块内存先叫 `buf0`、后叫 `buf1`，Kernel 的参数名是 `in_out_ptr0`（§4）。
4. 下半是一个元素的读写过程。`buf0` 在内存里是按行存放的一维数组，第 `r` 行第 `c` 列的下标是 `r × 64 + c`。`bias` 只有 64 个元素，前向里被广播到每一行，所以下标 `i` 的元素要加的是 `bias[i % 64]`。

### 3. 融合决策

#### 3.1 哪些节点能融合

| 节点类型 | 例子 | 融合行为 |
|---|---|---|
| Pointwise | add、relu、mul、cast | 与相邻的 pointwise / reduction 融合 |
| Reduction | sum、max、softmax 的归约部分 | 可吸收前面的 pointwise，作为归约的输入 |
| Extern Kernel（外部 Kernel） | mm、conv、attention | 不生成代码，直接调用厂商库（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)的 cuBLAS / cuDNN 路径），**不参与融合** |
| 数据搬运 | copy、cat 的某些情形 | 视情况 |

Table: Inductor 的融合规则

对 `f`：`mm` 是 Extern Kernel，留给 cuBLAS；`add` 和 `relu` 是相邻的 pointwise，融合成一个 Kernel。Eager 的三个 Kernel 变成两个：

| | Kernel 序列 | launch 次数 | 中间 Tensor |
|---|---|---|---|
| Eager | matmul → add → relu | 3 | 2 个 |
| Inductor | cuBLAS mm → fused add+relu | 2 | 原地复用 |

Table: Eager 与 Inductor 对同一段代码的 Kernel 序列

#### 3.2 `mm` 后面的 `add` 归谁

BLAS 的矩阵乘接口可以顺带加上一个矩阵，对应的 ATen 算子是 `addmm(bias, x, weight)`。Inductor 有一个图 pass 专门把 `mm + bias` 合成一次 `addmm`，它也是 Extern Kernel。只有在 GPU 上，加上去的又是 `bias` 这种小 Tensor，并且 `add` 的结果只交给逐元素算子时，才不合成，把 `add` 留给融合：

| 代码 | 设备 | `add` 的结果交给谁 | 得到的 Kernel |
|---|---|---|---|
| `relu(x @ w + b)`，即 `f` | GPU | `relu`，逐元素 | `mm`，加一个融合了 `add`、`relu` 的 Kernel |
| `relu(x @ w + b)`，即 `f` | CPU | `relu`，逐元素 | `addmm`，加一个只做 `relu` 的 Kernel |
| `x.relu() @ w + b` | GPU、CPU | 直接作为输出 | 一个只做 `relu` 的 Kernel，加 `addmm` |

Table: mm 后面的 add 并进 addmm，还是和逐元素算子融合

两种结果都是两次 Kernel 调用。本文除特别说明外，都按 GPU 上的结果讲。

#### 3.3 自定义算子在 Inductor 里是一次外部调用

用 `torch.library` 注册、实现挂在后端 Key 上的算子（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html#7-自定义算子torchlibrary)），如果分解表里没有它、AOTAutograd 也没有把它展开，就会以一个节点留到 Inductor。Inductor 只知道它的 Schema 和 FakeTensor 推出的输出形状，看不见函数体，处理方式是：

1. 在 lowering 表里找不到这个算子，给它登记一个回退（配置项 `implicit_fallbacks`，默认 `True`）；
2. 回退生成 IR 节点 `FallbackKernel`。它是 `ExternKernel` 的子类，和上表的 `mm` 一样不展开成循环，生成的 `call()` 里是一行对 `torch.ops.<命名空间>.<算子>.<重载>` 的调用，运行时照常经过 Dispatcher；
3. 调度时遇到这类节点一律不融合，调试日志里的原因是 `node1 is extern or nop` / `node2 is extern or nop`。

所以一个自定义算子把前后两段逐元素运算隔开：它前面的 pointwise 融成一个 Kernel，它后面的另融一个，中间的结果都要写回显存再读出来。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：自定义算子在 Inductor 里变成 FallbackKernel，把前后两段 pointwise 隔成两个融合 Kernel
flowchart LR
    subgraph G1["融合 Kernel 1"]
        A["<b>aten.mul</b>"] --> B["<b>aten.add</b>"]
    end
    G1 -- "写回显存" --> C["<b>myops.scale.default</b><br/>• FallbackKernel<br/>• 不参与融合"]
    C -- "从显存读" --> G2
    subgraph G2["融合 Kernel 2"]
        D["<b>aten.relu</b>"] --> E["<b>aten.mul</b>"]
    end
```

要让它参与融合，办法是让 Inductor 看得见它的计算：注册一条分解，或者把实现改挂到 `CompositeImplicitAutograd` 上，让它在 AOTAutograd 阶段就展开成原语（[第四章 §4](#4-词汇下降与函数化)）；另一条路是在图上用自定义 pass 把它连同前后的节点换掉（[第八章](#八自定义图-pass把手写的算子换进图里)）。

### 4. 生成的代码

```bash title="TORCH_LOGS=output_code 查看生成代码"
TORCH_LOGS="output_code" python demo.py
```

#### 4.1 融合 Kernel

前向图的文件里，融合 Kernel 那一段字符串的内容如下（简化，Triton）：

```python title="Inductor 生成的融合 Kernel（Triton，简化）"
@triton.jit
def triton_poi_fused_add_relu_0(in_out_ptr0, in_ptr0, xnumel, XBLOCK: tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = xindex % 64                                  # bias 的广播索引
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)         # mm 的结果
    tmp1 = tl.load(in_ptr0 + (x0), xmask)             # bias
    tmp2 = tmp0 + tmp1                                # add
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = triton_helpers.maximum(tmp3, tmp2)         # relu
    tl.store(in_out_ptr0 + (x2), tmp4, xmask)         # 原地写回
```

Kernel 名字编码了它的来源：`poi` 是 pointwise（`red` 是 reduction），`fused_add_relu` 是被融合的算子，`0` 是序号。

#### 4.2 调度代码 `call()`

```python title="Inductor 生成的调度代码 call()"
def call(args):
    primals_1, primals_2, primals_3 = args
    args.clear()
    stream0 = get_raw_stream(0)                                   # 当前的 CUDA stream
    buf0 = empty_strided_cuda((128, 64), (64, 1), torch.float32)
    extern_kernels.mm(primals_1, primals_2, out=buf0)             # cuBLAS
    buf1 = buf0; del buf0                                         # 复用
    triton_poi_fused_add_relu_0.run(buf1, primals_3, 8192, stream=stream0)
    del primals_3
    return (buf1, primals_1, primals_2, buf1)
```

`.run(...)` 的最后一个位置参数 8192 是元素个数，即 Kernel 里的 `xnumel`。每块处理多少个元素（`XBLOCK`）、一共启动多少块不写在这一行：Kernel 定义上还有一个启发式装饰器（上面省略了），第一次运行时由它选定。

#### 4.3 从改写的字节码到 `call()`

`call()` 不是[图「Dynamo 的三样产物存放在哪里」](#3-产出三样东西)里的 ③，也不存放在 `CacheEntry` 里。③ 是 Dynamo 改写的 `f` 的字节码，它和 `call()` 之间还隔着两层：

| 层 | 由谁生成 | 是什么 | 存放在哪里 |
|---|---|---|---|
| 1 | Dynamo | ③ 新的 code object，里面只有一次对 `__compiled_fn_…` 的调用 | `CacheEntry.code` |
| 2 | Dynamo | `__compiled_fn_…`：backend 返回的可调用对象 | `f` 的全局变量表 |
| 3 | AOTAutograd | 运行时包装，核心是一个 `torch.autograd.Function`：前向调用前向图的 `call()`，反向调用反向图的 `call()` | 被第 2 层调用 |
| 4 | Inductor | 一个 Python 模块：Kernel 源码加 `call()`。前向图、反向图各一个 | Inductor 缓存目录下的 `.py` 文件，加载成模块 |

Table: 从改写的字节码到 call() 的四层对象

一次调用自上而下经过这四层，只有第 4 层的 Kernel 是机器码。

#### 4.4 shape 与内存复用都写死在代码里

对照上面两段代码，Eager 在运行时做的几件事，这里都变成了编译时定好的代码：

- **广播变成了索引算术**。[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)讲 `bias` 广播到 `(128, 64)` 在 Eager 里靠 stride 为 0 的 view。这里 `x0 = xindex % 64` 直接算出 `bias` 的读取位置。
- **内存复用是静态决定的**。编译器看到 `mm` 的输出在 `add` 之后不再被引用，生成 `buf1 = buf0`，直接原地写。
- **shape 是常量**。`128`、`64`、`8192` 都写在代码里。输入 shape 一变，这份代码就不再正确，所以需要 Guard。

`call()` 里 buffer 的生命周期如下图，三个逻辑中间值（`mm`、`add`、`relu` 的输出）只对应一次显存分配：

![call() 里 buffer 的生命周期：三个逻辑值共用一次分配](/img/in-post/pytorch-compilation-and-graph-optimization-buffer-lifetime.svg)

**说明**：

1. `extern mm` 把结果写进 `(128, 64)` 的 `buf0`。
2. `buf1 = buf0; del buf0` 只换了 Python 引用，没有释放显存。后续 Kernel 通过 `in_out_ptr0` 访问同一块存储。
3. 融合 Kernel 对每个元素先用 `tl.load` 读取 mm 的输出，再算 `add` 得到寄存器里的 `tmp2`，接着算 `relu`，用 `tl.store` 原地写回。该元素的 mm 输出在读取后不再需要。
4. `return` 返回 `buf1` 引用，不等待 GPU 计算完成。Eager 的 `t1`、`y`、`out` 需要三次分配；这里 `buf0` 只分配一次，`buf1` 只是别名。

图里的横轴只表示依赖顺序，不表示耗时；融合 Kernel 内按单个元素展开，不表示线程块之间有同步。

### 5. 融合 Kernel 走不走 Dispatcher

不走。`triton_poi_fused_add_relu_0` 不是一个算子：它没有 Schema，没有向 Dispatcher 注册，Operator Table 里没有它的行。它只是 Inductor 生成的那个 Python 模块里的一个对象，`call()` 调用它，就是一次普通的 Python 调用，里面直接 launch 编译好的 Kernel。

[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)里，Dispatcher 在每次算子调用时按 Tensor 的 DispatchKeySet 选实现。编译之后，这些选择在编译时做完，运行时只在入口核对一次：

| Dispatcher 在 Eager 里做的事 | 编译后由谁做 | 什么时候做 |
|---|---|---|
| 按 device 选实现 | Inductor 按图里 Tensor 的 device 选代码生成后端：`cuda` 生成 Triton，`cpu` 生成 C++（§1 的表） | 编译时，一次 |
| 按 dtype 选实现 | dtype 在捕获时已经确定，直接写进生成的 Kernel 和 `call()`（上面代码里的 `torch.float32`） | 编译时，一次 |
| 套 Autograd 包装，记录反向节点 | AOTAutograd 已经把反向图单独编译好，整个产物在 Autograd 里只有一个节点（第四章 §6） | 编译时，一次 |
| 保证选出的实现与这次的输入相符 | Guard：对每个 Tensor 输入比较 DispatchKeySet、dtype、device 编号、`requires_grad` 和 shape | 每次调用，在入口做一次 |

Table: Dispatcher 在 Eager 里做的事，编译后由谁做

Guard 里比较的 DispatchKeySet，就是 Eager 下 Dispatcher 用来查表的那个 DispatchKeySet。一个产物是按 CUDA Tensor 编译的，传进来一个 CPU Tensor，这一条 Guard 就不通过，这次调用不会进入 CUDA 版的产物。Dynamo 重新编译，得到 CPU 版的产物，作为 `f` 的第二个缓存条目（第六章 §2）。

所以 Operator Table 在编译后的对应物是 `f` 的缓存条目链表：Eager 是每个算子按 DispatchKeySet 查一次表，编译后是整个函数按 Guard 选一个条目。两者存放的东西如下图：

![按设备选实现：Eager 查 Operator Table，编译后比 Guard 选缓存条目](/img/in-post/pytorch-compilation-and-graph-optimization-dispatch-vs-guard.svg)

**说明**：

1. 上半是 Eager。Operator Table 每个算子一行、每个 DispatchKey 一列，由各后端的注册代码在 `import torch` 时填好。`f` 的一次前向有三个算子，每个算子各查一次，取 `[CUDA]` 那一列的 Kernel。
2. 下半是编译后。`f` 的缓存条目不是事先填好的：某一种输入第一次出现时，Dynamo 编译出一个条目追加进去。条目里有一组 Guard 和一份产物，哪个设备的 Kernel 已经写死在产物的 `call()` 里。
3. `call()` 里有两类调用。Inductor 自己生成的 Kernel（Triton 的 `triton_poi_fused_add_relu_0`、C++ 的 `cpp_fused_relu_0`）不查表，直接执行。Extern Kernel 仍然查表：`extern_kernels.mm`、`extern_kernels.addmm` 就是 `torch.mm`、`torch.addmm`，按 Tensor 的 DispatchKeySet 分发到 cuBLAS 或 CPU 的 BLAS。CPU 版里 `add` 已经并进 `addmm`，所以 C++ Kernel 只剩 `relu`（第 3 节）。

> [!NOTE] call() 里的四类调用是否经过 Dispatcher
>
> | `call()` 里的调用 | 例子 | 是否经过 Dispatcher |
> |---|---|---|
> | 融合 Kernel | `triton_poi_fused_add_relu_0`、`cpp_fused_relu_0` | 不经过，直接执行 |
> | Extern Kernel | `extern_kernels.mm`、`extern_kernels.addmm`，即 `torch.mm`、`torch.addmm` | 经过，一次。此时梯度模式是关闭的，经过 Autograd 那一层时不记录反向节点 |
> | Inductor 没有 lowering 的算子 | `aten.histc`：生成的代码里就是对 `torch.ops.aten.histc` 的调用 | 经过，与 Eager 相同 |
> | 分配 buffer | `empty_strided_cuda` | 不经过，直接调用 C++ 的分配函数 |
>
> Table: call() 里的四类调用是否经过 Dispatcher
>
> 编译期仍然要用 Dispatcher：AOTAutograd 追踪时每个算子照常经过它，函数化、分解、Autograd 的记录都靠它完成（第四章）。省掉的是每次调用时逐元素算子的那些查表。

### 6. Triton 是什么

Triton 是一种用 Python 语法编写 GPU Kernel 的语言和编译器。与 CUDA C++ 的差别在抽象层级：**CUDA 以线程为单位编程，开发者管理线程索引、共享内存、同步；Triton 以块（block）为单位，开发者描述一个块处理哪些元素，编译器负责线程映射、内存合并访问、指令调度。**

以一个长度 1024 的向量、`BLOCK = 256` 为例，两种模型的分工差别如下：

![CUDA 与 Triton 的分工：四个 program 与一个 program 内的线程映射](/img/in-post/pytorch-compilation-and-graph-optimization-program-thread-mapping.svg)

`x[0..1023]` 按 `BLOCK = 256` 划分，`grid = 4`，`pid = tl.program_id(0)`。图中只展开 `pid = 0`：`num_warps = 4`，共 `4 × 32 = 128` 个线程，平均每线程处理 `256 / 128 = 2` 个元素。具体元素落到哪个线程由编译器的 layout 决定；对这里的连续访问，编译器安排合并访存。

CUDA 手写时，要自己算线程索引、安排合并访存：

```cuda title="CUDA：手写线程索引"
i = blockIdx.x * blockDim.x + threadIdx.x;
if (i < n) y[i] = f(x[i]);
```

Triton 里只描述一个块处理哪些元素，线程映射交给编译器：

```python title="Triton：描述块内的元素与掩码"
offs = pid * BLOCK + tl.arange(0, BLOCK);  mask = offs < n
tl.store(y + offs, f(tl.load(x + offs, mask)), mask)
```

§4 那段生成代码里的 `xoffset = tl.program_id(0) * XBLOCK`、`xindex = xoffset + tl.arange(0, XBLOCK)` 正是上图的第一层；线程这一层在源码里完全不出现。

GPU 路径上是两个编译器串联：Inductor 生成 Triton 源码；Triton 编译器（内部基于 MLIR 和 LLVM 这两个通用编译器基础设施）再把源码编成 NVIDIA GPU 的汇编 PTX。定位问题时按这条分界找：生成的源码不对，是 Inductor 的问题；源码对但 Kernel 慢，可能是 Triton 编译或调优的问题。

> [!NOTE] Inductor 为什么选 Triton
> - 生成块级代码比生成正确高效的线程级 CUDA 简单得多；
> - Triton 源码是 Python，可读、可调试、可手动修改后对照；
> - Triton 自带自动调优（autotune），Inductor 的 `mode="max-autotune"` 会为矩阵乘等生成多个候选配置并测速；
> - 不需要 [nvcc](# "tip: NVIDIA 的 CUDA C++ 编译器，随 CUDA Toolkit 安装。手写的 CUDA Kernel 要用它编译成 GPU 代码")，编译链路可控。

> [!NOTE] Java 经验参照：两个编译器串联不是分层编译
> HotSpot 的 C1、C2 都直接生成机器码。分层编译指同一个方法先由 C1 编译、够热之后再由 C2 重新编译，两份代码是先后替换的关系。Inductor 与 Triton 是上下游关系：前一个编译器的输出是后一个的输入，每次冷编译两个都要经过。更接近的参照是把 C 当作目标语言、再交给 C 编译器的那类编译器。

[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)讨论的手写 CUDA Kernel 和 Triton Kernel 是两种不同的自定义算子实现方式，前者控制力更强，后者开发效率更高。

### 7. 融合的收益从哪里来

逐元素算子是**访存受限**的：计算一个 `a + b` 只需一次加法，但要读两个数、写一个数。GPU 的算力远高于显存带宽，这类 Kernel 的时间几乎完全由数据搬运量决定。

对 `N` 个元素的 `add` + `relu`：

| | 访存 | launch |
|---|---|---|
| Eager | add：读 N + bias、写 N；relu：读 N、写 N —— 合计约 4N 次（bias 只有 64 个数，可忽略） | 2 |
| Fused | 读 N + bias、写 N —— 合计约 2N 次 | 1 |

Table: 融合前后的访存与 launch 次数

（`bias` 是长度 64 的向量、被广播，两边都只读 64 个数；若两个输入都是完整的 `N` 元 Tensor，则是 Eager 5N 对 Fused 3N。）融合减少的是**中间结果在显存中的往返**，以及每次 launch 的固定开销。融合越长的 pointwise 链，收益越大。这是[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)里“Memory Bandwidth 与 Arithmetic Intensity”的一个具体实例。

> [!NOTE] Java 经验参照：融合、内联与标量替换
> 融合在作用上像 JIT 的内联：去掉算子（方法）之间的边界，让编译器把相邻的操作放在一起优化。`add` 的结果只在寄存器里存在、不再占一块显存，则像逃逸分析之后的标量替换省掉一次对象分配。收益的来源不同：内联省的是调用开销，并为后续优化打开空间；pointwise 融合省的主要是中间结果在显存里的一次写和一次读，对访存受限的 Kernel，这是耗时的主要部分。

### 8. Inductor 不做什么，`mode` 能换来什么

- 默认不把 `add`、`relu` 融合进 cuBLAS 的 `mm`：库调用看不见函数体。
- 不改变数值语义（浮点结合顺序的差异除外）。融合后的结果与 Eager 应当在浮点误差范围内一致。
- 不消除 Kernel launch 本身。

第一条和第三条可以用 `torch.compile` 的 `mode` 参数换一种策略。`backend` 选择 Dynamo 之后接哪段流水线，`mode` 在 `inductor` 内部调整：

| `mode=` | 多做什么 | 适用场景 |
|---|---|---|
| 不传 | 上面讲的默认行为 | 一般情况 |
| `"reduce-overhead"` | 用 CUDA Graphs 把一串 Kernel launch 录制下来，之后整体重放，省掉每次 launch 的 CPU 侧开销 | 小 batch、launch 开销占主导的推理 |
| `"max-autotune"` | 用 Triton 模板生成自己的矩阵乘，能把后面的逐元素算子融合进去；为矩阵乘等 Kernel 试多组配置，测速后选最快的。同时使用 CUDA Graphs | 追求峰值性能、可接受更长编译时间 |
| `"max-autotune-no-cudagraphs"` | 同上，不用 CUDA Graphs | 同上，但不适合录制重放的模型 |

Table: torch.compile 的 mode 参数

CUDA Graphs 优化的是 launch 方式，图编译优化的是 Kernel 本身，两者的收益在[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)里讨论。

## 六、运行时：编译何时发生、到哪停止、何时复用

前三章描述的是编译器**运行一次**做什么。这一章讲**每次调用** `compiled_f(...)` 时，运行时怎样决定要不要运行编译器、捕获到哪、结果放哪。

需要这一层，是因为编译产物是**静态**的，针对特定假设生成；Python 程序是**动态**的，下次调用可能换了 shape、换了 dtype、走了另一个分支、改了一个全局变量。四个机制各自处理这个矛盾的一个侧面：

| 机制 | 回答的问题 | 在编译器的哪一段产生 | 在什么时候起作用 |
|---|---|---|---|
| Graph Break | 捕获到哪里停止？ | 前端 | 流水线运行时（捕获阶段） |
| Guard | 编译产物在什么条件下可复用？ | 前端为主；Dynamic Shape 的约束也来自中端 | **每次调用**，在流水线之外 |
| Dynamic Shape | shape 变了是否必须重编？ | 前端决定符号维度、中端在符号上推断、后端生成符号尺寸代码 | 流水线运行时决定，每次调用检查 |
| 编译缓存 | 编译产物存在哪、跨进程能否复用？ | 前端（Dynamo 条目）与后端（Inductor / Triton 缓存） | Dynamo 条目在调用入口查；磁盘缓存在流水线内部查，生成后写 |

Table: 运行时的四个机制

> [!NOTE] Java 经验参照：编译器与运行时的分界
> HotSpot 里有同样的分界：C1 / C2 是编译器；何时触发编译、编译后的代码放在哪（code cache）、投机假设失效后如何去优化（deoptimization），由 VM 运行时负责。触发方式不同：HotSpot 先解释执行，方法的调用与循环计数达到阈值后才交给后台编译线程，其间方法继续解释执行；`torch.compile` 没有热度探测，由用户标记函数，第一次调用就编译，这次调用要等编译完成才返回。

### 1. Graph Break：捕获的边界

#### 1.1 在哪里切开

*产生于前端，作用于流水线的捕获阶段。*

Dynamo 遇到无法符号化求值的代码时，不报错，而是**在此处切断图**。执行顺序变成：图 1（编译）→ 无法捕获的 Python（Eager 执行）→ 图 2（编译）→ …。

程序照常运行，结果不变，但编译收益被切碎了：每张子图单独优化，跨越断点的算子无法融合，每个断点处还有一次 Python 与编译代码之间的切换。

**例子**：把 `f` 的分支条件从 shape 换成 Tensor 的值。

```python title="f_val：分支条件依赖 Tensor 的值"
def f_val(x, weight, bias):
    y = x @ weight + bias
    if x.sum() > 0:
        return torch.relu(y)
    return torch.tanh(y)
```

Dynamo 把它切成三张图，一次调用执行其中两张：

```mermaid
%% 图：f_val 在 if 处 Graph Break：if 之前一张图，两个分支各一张，分支的图在第一次走到时才编译
flowchart TB
    G1["<b>图 1：if 之前</b><br/>• y = x @ weight + bias<br/>• cond = x.sum() > 0<br/>• 第一次调用时编译"]
    PY{"Python 对真实的 cond 求值<br/>决定跳转方向"}
    G2["<b>图 2：relu 分支</b><br/>• 续接函数 A(y)<br/>• return torch.relu(y)<br/>• 第一次走到这一支时编译"]
    G3["<b>图 3：tanh 分支</b><br/>• 续接函数 B(y)<br/>• return torch.tanh(y)<br/>• 第一次走到这一支时编译"]
    G1 --> PY
    PY -- "True" --> G2
    PY -- "False" --> G3
    classDef g fill:#e3f2fd,stroke:#1565c0;
    classDef py fill:#fff3e0,stroke:#ef6c00;
    class G1,G2,G3 g;
    class PY py;
```
**说明**：

1. 图 1 是 `if` 之前的全部 Tensor 计算，条件 `x.sum() > 0` 也在里面：它的结果是一个 Tensor，可以放进图。图 1 输出 `y` 和这个条件。
2. 改写后的字节码拿到条件的真实值，由 Python 执行跳转。
3. 两个分支各被包成一个续接函数（resume function，名字以 `torch_dynamo_resume_in_f_val` 开头），`y` 作为参数传进去。续接函数是普通的 Python 函数，第一次被调用时才被 Dynamo 捕获、编译。一直走 `relu` 这一支，就只有图 1 和图 2；哪次走到 `tanh`，才编译图 3。
4. 所以不是「`if` 前后两张图」，也不是「两个分支各一张完整的图」，而是 `if` 之前一张、每个分支一张。`add` 在图 1，`relu` 在图 2，两者不能融合。

原来的 `f` 不会这样断开：它的条件只依赖 shape，编译时就能算出来，整个函数是一张图，另一个分支靠 Guard 失效后重新编译得到。

> [!NOTE] Java 经验参照：Graph Break 没有精确对应物
> HotSpot 里，一个方法编译不了（过大，或编译器放弃）时，整个方法留给解释器；编译后的方法走到没有覆盖的路径时，经 uncommon trap 去优化，从那一点起回到解释器。Graph break 两者都不是：它在编译时就把函数从内部切开，断点两侧各编成一张图，中间那段交给 CPython 执行，每次调用都按这个顺序走。它是编译产物的固定形态，不是运行时的临时回退。

#### 1.2 常见原因与诊断

| 原因 | 例子 | 为什么无法捕获 |
|---|---|---|
| 依赖 Tensor 值的 Python 控制流 | `if x.sum() > 0:` | 编译期不知道值，无法决定分支 |
| 把 Tensor 转成 Python 标量 | `x.item()` | 值在编译期不存在 |
| 副作用调用 | `print(x)`、日志、写文件 | 无法放进图 |
| 未注册的 Python 自定义算子 | 直接调用一个 C 扩展函数 | 不是按[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)的方式注册的 `torch.library` 算子，Dynamo 看不进去 |
| 不支持的 Python 特性 | 部分生成器、动态 `__getattr__`、某些第三方库调用 | 符号求值器不支持 |

Table: Graph Break 的常见触发原因

查看断在哪里、为什么断：

```python title="torch._dynamo.explain：数图的数量与 break 原因"
explanation = torch._dynamo.explain(f)(x, weight, bias)
print(explanation.graph_count, explanation.graph_break_count)
for reason in explanation.break_reasons:
    print(reason)
```

```bash title="TORCH_LOGS=graph_breaks 查看 Graph Break"
TORCH_LOGS="graph_breaks" python demo.py
```

如果希望 Graph Break 直接报错而非静默降级（例如在性能敏感的推理路径上），用 `torch.compile(f, fullgraph=True)`。它同时改变 `.item()` 和 `torch.nonzero` 这类算子的处理方式：默认配置下它们断图；`fullgraph=True` 时把结果当作一个值未知的符号留在图里，只有后面的代码必须知道具体值时才报错。

#### 1.3 把 `f_val` 改成一张图

`f_val` 断开，是因为 `if` 要 Python 拿到数值才能跳转。把「选哪一支」也写成 Tensor 运算，图就不用断：

```python title="f_where：两支都算，按条件选结果"
def f_where(x, weight, bias):
    y = x @ weight + bias
    return torch.where(x.sum() > 0, torch.relu(y), torch.tanh(y))
```

取 `y` 的两个元素 `[-1, 2]`，条件为 `True`，两种写法各算了什么：

![f_val 与 f_where：if 分成两张图，torch.where 只有一张图但两支都算](/img/in-post/pytorch-compilation-and-graph-optimization-where-rewrite.svg)

**说明**：

1. 左边是 `f_val`。图 1 算出条件和 `y`，Python 判断之后进图 2，只算了 `relu`。
2. 右边是 `f_where`。`relu` 和 `tanh` 都算，`where` 按条件取 `relu` 那一行，结果同样是 `[0, 2]`。
3. 代价是多算了一支 `tanh`。收益是 `add`、`relu`、`tanh`、`where` 都是逐元素算子，落在同一张图里，可以融合。

两支都很贵时，多算一支不划算，改用 `torch.cond`：两个分支作为两张子图放进同一张图，运行时按条件只执行一支。官方文档把它标为 prototype，两支返回的 Tensor 的 shape、dtype 必须一致。

```python title="f_cond：两支都在图里，运行时只执行一支"
def f_cond(x, weight, bias):
    y = x @ weight + bias
    return torch.cond(x.sum() > 0, lambda y: torch.relu(y), lambda y: torch.tanh(y), (y,))
```

表里的其他原因也有对应的改法：`.item()`、`print` 移到编译区域之外；自定义算子按[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)的方式注册。

### 2. Guard：编译产物的有效条件

*产生于前端（捕获时记录假设），作用于每次调用（流水线之外检查）。*

Dynamo 捕获时做的每一个假设都被记录为 Guard。对 `f` 的第一次调用，Guard 大致包括：

```text title="对 f 第一次调用记录的 Guard"
L['x']       是 Tensor，dtype=float32，device=cuda:0，requires_grad=True，size=[128, 32]，stride=[32, 1]
L['weight']  是 Tensor，dtype=float32，device=cuda:0，requires_grad=True，size=[32, 64]，stride=[64, 1]
L['bias']    是 Tensor，dtype=float32，device=cuda:0，requires_grad=True，size=[64]，stride=[1]
torch.relu   仍然是同一个函数对象（没有被 monkey patch）
全局梯度模式 与捕获时一致
```

其中 `size=[128, 32]` 这一条同时承担两个职责：它是 Inductor 把常量写进代码的前提，也是第三章那个 `if` 分支被特化为 `relu` 的前提。

每次调用 `compiled_f` 时，先在帧的入口检查 Guard（在 C++ 中实现，开销很小）：

- 全部通过：直接运行编译产物；
- 任一失败：重新编译，产生新的编译产物和新的 Guard，作为同一个函数的又一个缓存条目。

缓存条目排成一条链表，挂在函数的 code 对象上。每次调用从表头开始逐条查 Guard，第一个全部通过的条目就被采用；新条目插到表头，命中的条目也移到表头。

一个函数可以积累多个缓存条目（默认上限 8，全局配置项是 `torch._dynamo.config.recompile_limit`，单个函数用 `torch.compile` 的 `recompile_limit=` 参数）。超过上限，Dynamo 放弃对这个函数的编译，回退 Eager；设了 `fullgraph=True` 则抛 `FailOnRecompileLimitHit`。

```bash title="TORCH_LOGS=recompiles 查看重编译"
TORCH_LOGS="recompiles" python demo.py
```

```text title="recompiles 日志：size mismatch 触发重编译"
Recompiling function f in demo.py:3
    triggered by the following guard failure(s):
    - 0/0: tensor 'x' size mismatch at index 0. expected 128, actual 256
```

Guard 保证了**正确性**：Inductor 能把 `128`、`64` 写死在代码里，是因为 Guard 保证这份代码只在 shape 匹配时运行。它也是**性能问题**的常见来源：Guard 太严会频繁重编译，条目太多会撞上上限退回 Eager。

> [!NOTE] Java 经验参照：Guard 与去优化
> Guard 相当于 JIT 投机优化的假设检查，Guard 失败相当于假设被打破。有三处不同：
>
> | | HotSpot | `torch.compile` |
> | :--- | :--- | :--- |
> | 检查在哪里 | 多数内嵌在编译后的机器码里，执行到那一点才检查；另有一类假设（如类层次）在类加载打破它时使代码失效 | 进入编译产物之前，在帧的入口统一检查 |
> | 失败之后 | 去优化：把当前栈帧转换成解释器帧，从失败的那一点继续解释执行，之后可能重新编译 | 这次调用不进入该产物：换一个 Guard 通过的条目，或重新编译 |
> | 产物数量 | 一个方法通常只有一份当前有效的编译版本，旧版本作废 | 多份产物并存，各带一组 Guard，按 Guard 选 |
>
> Table: 投机假设的检查与失效：HotSpot 与 torch.compile
>
> 这里没有“执行到一半退回”这一步，因为 Guard 只检查输入的元数据和 Python 状态，在入口就能全部判定；代价是依赖 Tensor 值的条件做不成 Guard，只能 Graph Break（本章 §1）。条目数超过上限后退回 Eager 也有对应：HotSpot 对反复去优化的方法同样会限制重新编译的次数。

### 3. Dynamic Shape：不为每个 shape 重编

*贯穿三段：前端决定哪些维度是符号，中端在符号上推断 shape 并产生约束，后端生成带符号尺寸的代码；约束作为 Guard 在每次调用时检查。*

如果 batch 大小每次都变，按上面的机制会为每个 batch 重编一次，很快撞上限。Dynamic Shape 机制的目标是让一份编译产物覆盖一族 shape。

默认策略是**自动动态**，用 `f` 的四次调用说明：

1. 第一次调用，`size=[128, 32]`：静态编译，所有维度都是常量，得到产物 A。
2. 第二次调用，`size=[128, 32]`：A 的 Guard 通过，复用。
3. 第三次调用，`size=[256, 32]`：第 0 维 Guard 失败。
   - 重编译，把第 0 维标记为符号 `s0`，其他维仍为常量。
   - 追踪到 `if s0 > 64` 时，`s0` 是符号，无法直接给出对所有输入都成立的判断。
   - 用当前值 `256` 决定走 `relu` 分支，并把 `s0 > 64` 记为 Guard，得到产物 B。
4. 第四次调用，`size=[32, 32]`：B 要求 `s0 > 64`，A 要求 `== 128`，都失败。
   - 重编译，这次走 `tanh` 分支，Guard 为 `s0 <= 64`，得到产物 C。

下图是这条演化链的状态机：节点是函数当前积累的编译产物，边是每次调用带来的转移；黄色边表示编译器运行，绿色边表示直接复用。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Dynamic Shape 的状态机：每次调用带来的转移，Guard 从 == 128 变成 s0 > 64 再变成 s0 ≤ 64
flowchart TB
    S0["没有任何产物"]
    S0 -->|"① x: #91;128, 32#93;<br/>无条目可查 → 静态编译"| SA["<b>产物 A：relu 版</b><br/>• 128 / 64 / 8192 写成常量<br/>• Guard：size#91;0#93; == 128"]
    SA -->|"② x: #91;128, 32#93;<br/>通过，复用 A"| SA
    SA -->|"③ x: #91;256, 32#93;<br/>== 128 失败，重编译<br/>第 0 维标为符号 s0"| SB["<b>产物 A + B</b><br/>• B：relu 版，元素个数是运行时参数<br/>• B 的 Guard：s0 > 64，不是 == 256"]
    SB -->|"④ x: #91;32, 32#93;<br/>A、B 的 Guard 都失败<br/>重编译，走 tanh 分支"| SC["<b>产物 A + B + C</b><br/>• C：tanh 版<br/>• C 的 Guard：s0 ≤ 64"]
    SC -->|"此后每次调用只查 Guard<br/>s0 > 64 → B，s0 ≤ 64 → C"| SC
    classDef st fill:#e8eaf6,stroke:#3949ab;
    class S0,SA,SB,SC st;
    linkStyle 0,2,3 stroke:#c9a227,stroke-width:2px;
    linkStyle 1,4 stroke:#2e7d32,stroke-width:2px;
```

第三次编译时 Guard 从 `== 128` 变成了 `> 64`：Dynamo 在符号维度上追踪分支条件时，记录的是**让当前分支成立的约束**，不是具体值。原始程序里那个 `if` 的语义保留了下来，只是判断从 Python 解释器移到了 Guard 检查。

**走哪一种策略由 `torch.compile` 的 `dynamic` 参数决定**：

| `dynamic=` | 第一次编译 | shape 变了以后 |
|---|---|---|
| `None`（默认） | 所有维度都是常量 | 重编译一次，把变了的维度标成符号；之后这一族 shape 都复用 |
| `True` | 一开始就尽量把维度当作符号 | 多数情况不用重编译；有些算子或优化仍会把某一维特化成常量 |
| `False` | 所有维度都是常量 | 每个新 shape 都重编译一次；条目到 8 条后退回 Eager |

Table: dynamic 参数的三种取值

只想让某一维是符号，用 `torch._dynamo.mark_dynamic(x, 0)`；`mark_static` 反之。也可以在包装时就写清楚：`torch.compile` 的 `dynamic_shapes=` 参数按参数名逐维声明哪些是符号，用到的类型在 `torch.fx.experimental.dynamic_spec` 里，还是实验性接口。`TORCH_LOGS=dynamic` 可以看到哪一维被特化成了常量。

所以“换一个 batch size 就慢一次”有两种情形。默认配置下只慢一次，那是把这一维改成符号的重编译。每次都慢，说明这一维一直是常量：要么设了 `dynamic=False`，要么它被某个算子特化了。

代价是生成的代码不能再把 shape 当常量：Kernel 的 `xnumel` 变成运行时参数，索引算术里出现 `s0`，某些依赖具体值的优化（如按 shape 选择最优 tile 大小）不再可用。因此默认从静态开始，只在观察到变化后才动态化。

> [!NOTE] Java 经验参照：失败一次后放宽假设
> 这与 HotSpot 的做法同向：去优化之后重新编译时，C2 通常不再做刚被打破的那条投机，产出更通用、可能稍慢的代码。差别在旧产物的去留：HotSpot 把旧版本作废，这里静态的 `relu` 版仍然留在条目列表里，只是排在动态版后面：`[128, 32]` 的输入先过了动态版的 `s0 > 64`，静态版不会再被命中。

Dynamic Shape 的实现基础是 **SymInt**：一种可以是具体整数、也可以是符号表达式的整数类型。Tensor 的 `shape` 在编译期以 SymInt 表示，算子的 Meta 实现在 SymInt 上推断输出 shape，产生的约束（如 `s0 * 32 == s1`）成为 Guard。这是[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)里 Meta 实现的又一个用途。

真正困难的是**数据依赖的 shape**：`torch.nonzero(x)` 的输出长度取决于 `x` 的值，编译期无法推断（unbacked SymInt）。这类算子在默认配置下导致 Graph Break；`fullgraph=True` 时可以进图，但后面的代码如果要用到这个长度的性质，需要 `torch._check` 显式提供约束。

### 4. 编译缓存：把编译成本摊掉

#### 4.1 缓存分几层

*前端与后端各有一层：Dynamo 条目在每次调用的入口查；磁盘上的缓存在流水线内部查（AOTAutograd、Inductor 各查自己的一层），没命中才生成并写入。*

一次完整的冷编译要经过捕获、变换、生成、Triton 编译，对小函数是秒级，对大模型可能是分钟级。缓存分几层：

| 层 | 内容 | 作用范围 |
|---|---|---|
| Dynamo 缓存条目 | 改写后的字节码 + Guard，挂在函数的 code 对象上 | 进程内 |
| AOTAutograd 缓存 | 以 Dynamo 捕获的图和输入元数据为 key，缓存切分好的前向图、反向图及其编译结果；命中则跳过追踪与切分 | 磁盘（同一目录的 `aotautograd/`），跨进程 |
| Inductor FX Graph 缓存 | 以图结构、输入元数据、配置为 key，缓存生成的源码 | 磁盘（默认 `/tmp/torchinductor_<user>`），跨进程 |
| Triton Kernel 缓存 | Triton 源码到 GPU 机器码（PTX / cubin）的编译结果 | 磁盘，跨进程 |
| Autotune 缓存 | `max-autotune` 选出的最优配置 | 磁盘，跨进程 |
| 远程缓存 | 上述内容的 Redis 等共享存储版本 | 跨机器，用于训练集群 |

Table: 编译缓存的几层

缓存的失效条件与 Guard 同源：PyTorch 版本、Inductor 配置、输入元数据的任何变化都会导致 key 不同。Inductor FX Graph 缓存的 key 里还有自定义图 pass 的标识（[第八章 §6](#6-uuidpass-改了旧缓存怎么办)）。

#### 4.2 再启动一次，省掉哪几步

各层缓存跳过的步骤不同。下图按启动方式列出哪几步要重做：

![五种启动方式下，编译的哪几步要重做](/img/in-post/pytorch-compilation-and-graph-optimization-cache-reuse.svg)

**说明**：

1. 同一个进程里再次调用，查的是 Dynamo 缓存条目，Guard 通过就只剩执行。
2. 换一个进程，Dynamo 缓存条目没有了，捕获必须重做。捕获出的图和上次相同，AOTAutograd、Inductor、Triton 三层磁盘缓存依次命中。
3. 换一台机器，本机磁盘上什么都没有。先把缓存包导入，就和第 2 种一样；不导入就是冷编译。
4. 加载整份编译产物是唯一能跳过捕获的跨进程办法。

训练任务重启时，各个进程都要走一遍这个过程，磁盘缓存能否命中直接决定启动时间。

#### 4.3 把编译结果带到另一台机器

图里的第三、四种启动方式各对应一组接口：

```python title="把编译结果带到另一个进程或另一台机器"
# 方法一：打包这次编译产生的各层磁盘缓存
artifacts = torch.compiler.save_cache_artifacts()     # (bytes, CacheInfo)，没有内容时是 None
torch.compiler.load_cache_artifacts(artifacts[0])     # 在新进程里，第一次调用之前执行

# 方法二：直接保存整份编译产物（实验性）
compiled = torch.compile(f, fullgraph=True).aot_compile(((x, weight, bias), {}))
compiled.save_compiled_function("f.pt")
with open("f.pt", "rb") as file:                      # 在新进程里
    loaded_f = torch.compiler.load_compiled_function(file)
```

- 方法一加载后，第一次调用照常捕获、照常走流水线，只是查各层缓存时都能命中；
- 方法二在调用 `aot_compile` 时就编译完，保存的是改写后的字节码、Guard 和 Kernel，加载后不再捕获。它要求整个函数没有 Graph Break，支持反向，产物仍要在 Python 里运行。

> [!NOTE] Java 经验参照：编译缓存与 Code Cache
> 只有第一层（Dynamo 缓存条目）对应 HotSpot 的 Code Cache：都在进程内存里，进程退出就没有了。磁盘上的几层在 HotSpot 的默认配置里没有对应物——JIT 产物默认不落盘，JVM 每次启动都重新预热；它们更像 Gradle 构建缓存或 ccache：以输入内容为 key 保存编译结果，跨进程，可以放到远程。冷编译与预热的体感也不同：预热期间服务照常响应，只是慢；冷编译期间，第一次调用一直等到编译结束。

## 七、`f` 的四次调用

第一章 §1 的四次调用，这里逐步走一遍。它们覆盖了运行时的每条分支：**冷编译**（没有产物，运行整条流水线）、**命中**（Guard 通过，直接执行）、**失效后放宽假设重编译**（shape 变了，仍走同一分支）、**失效后换分支重编译**（走到另一条 Python 分支）。

### 1. 第一次调用：冷编译

```python title="第一次调用：冷编译"
compiled_f = torch.compile(f)
y = compiled_f(x1, weight, bias)      # x1: [128, 32]
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：第一次调用的冷编译：帧钩子截获字节码，Dynamo → AOTAutograd → Inductor → Triton，真实数据只在最后一步被读取
flowchart TB
    A[调用 compiled_f] --> B[帧钩子截获 f 的字节码]
    B --> C["<b>Dynamo 符号求值</b><br/>FakeTensor 推断元数据"]
    C --> D["<b>torch 级 FX Graph</b><br/>• matmul → add → relu<br/>• if 已特化掉"]
    C --> G["<b>Guard 列表</b><br/>• size#91;0#93; == 128<br/>• dtype、device 等"]
    D --> E["<b>AOTAutograd</b><br/>用 FakeTensor 执行前向加反向"]
    E --> F1["<b>ATen 级前向图</b><br/>mm → add → relu"]
    E --> F2["<b>ATen 级反向图</b><br/>le、where → mm × 2 → sum"]
    F1 --> H1["<b>Inductor 生成前向代码</b><br/>• extern mm<br/>• 融合 Kernel add_relu"]
    F2 --> H2["<b>反向图先保存</b><br/>第一次 backward() 时才交给 Inductor"]
    H1 --> T[Triton 编译 → cubin]
    H2 --> W
    T --> W["<b>包进 autograd.Function</b><br/>写入缓存条目：字节码 + Guard"]
    W --> R["<b>执行前向 call()</b><br/>返回 y"]
```

整个过程中，`x`、`weight`、`bias` 的真实数据只在最后一步被读取。之前的所有阶段都在 FakeTensor 上进行。

### 2. 第二次调用：热路径

```python title="第二次调用：同 shape 命中缓存"
y = compiled_f(x2, weight, bias)      # x2: [128, 32]，同 shape
```

1. 帧钩子找到缓存条目，Guard 检查全部通过；
2. 运行改写后的字节码，调用 `autograd.Function` 的前向，进入 `call(args)`；
3. `extern_kernels.mm` 调用 cuBLAS；
4. `triton_poi_fused_add_relu_0` 算 `add` 和 `relu`；
5. 返回 `y`，它的 `grad_fn` 指向 `CompiledFunctionBackward`。

Dynamo、AOTAutograd、Inductor 都不再参与。相比 Eager 的三次分发、三次 launch，这里是一次分发（`extern_kernels.mm`）、两次 launch。

### 3. 反向

```python title="反向：y.sum().backward()"
y.sum().backward()
```

`y.sum()` 在编译区域外，由 Eager Autograd 处理。`backward()` 沿 `grad_fn` 回溯：`SumBackward0` 是普通 Eager 节点；下一个是 `CompiledFunctionBackward`。第一次走到这里时，反向图才交给 Inductor 编译（第四章 §6），之后的 `backward()` 直接复用；它调用编译后的反向 `call()`，内部是一个融合 Kernel 加两次 cuBLAS。再往前是 `x`、`weight`、`bias` 的叶子节点，梯度累加到 `.grad`。

[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)的 Autograd 引擎、[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)的 Optimizer 都不需要改：编译改变的是节点内部的执行方式，梯度照常落在参数的 `.grad` 上。

### 4. 第三次调用：shape 变化，同一分支

```python title="第三次调用：shape 变化，同一分支"
y = compiled_f(x3, weight, bias)      # x3: [256, 32]
```

1. Guard 检查：`x` 的 `size[0]` 期望 128，实际 256，失败；
2. 重新走一遍流水线，这次第 0 维是符号 `s0`；
3. 追踪到 `if s0 > 64`，用当前值 256 判定为 `True`，走 `relu`，记 Guard `s0 > 64`；
4. 中端、后端的步骤与第一次相同，生成的代码里元素个数是运行时参数；
5. 作为第二个缓存条目插到表头，然后执行。

之后任何 batch 大于 64 的输入都命中第二个条目。第一个条目仍然保留，但 `[128, 32]` 的输入先过了第二个条目的 `s0 > 64`，第一个条目不会再被命中。

### 5. 第四次调用：走到另一条分支

```python title="第四次调用：走到 tanh 分支"
y = compiled_f(x4, weight, bias)      # x4: [32, 32]
```

1. 从表头开始查 Guard：条目 2 要求 `s0 > 64`，32 不满足；
2. 条目 1 要求 `size[0] == 128`，32 不满足；
3. 重新走一遍流水线，追踪到 `if s0 > 64`，用当前值 32 判定为 `False`，走 `tanh`，记 Guard `s0 <= 64`；
4. 前端产出另一张图 `matmul → add → tanh`；
5. 中端得到的反向换成 `tanh` 的导数 `1 - tanh²`；
6. 后端的融合 Kernel 变成 `triton_poi_fused_add_tanh_0`；
7. 作为第三个缓存条目插到表头，然后执行。

四次调用里链表怎样变化、每次从哪一条开始查，见下面的逐步演示。第五次再来一个 `[128, 32]`，命中的是条目 2：

{% include anim.html name="pytorch-compilation-and-graph-optimization-cache-entry-steps" title="f 的五次调用里缓存条目链表与 Guard 逐条检查的逐步演示（第五次再来一个 [128, 32]）" %}

原始程序里的 `if` 到这里变成了运行时的 Guard：两条分支各有一份编译产物，`s0 > 64` 就是原来的分支条件。

### 6. Eager 与编译的对照

| | Eager | `torch.compile`（热路径） |
|---|---|---|
| Python 层调用 | 3 次进入 C++ | 1 次（进入改写后的字节码） |
| Dispatcher 分发 | 3 个算子，每个 2 次（Autograd 包装 + 再次分发） | 1 个算子（`extern_kernels.mm` 仍是 `torch.mm`，走 Dispatcher 到 cuBLAS）；融合 Kernel 不经过 Dispatcher，直接 launch |
| 前向 Kernel launch | 3 | 2 |
| 中间 Tensor 分配 | 2 | 0（原地复用） |
| Autograd 节点 | 3 个（`MmBackward0`、`AddBackward0`、`ReluBackward0`） | 1 个（`CompiledFunctionBackward`） |
| 反向 Kernel launch | 4 ~ 5 | 3 |
| 第一次调用成本 | 无额外成本 | 秒级编译 |
| 对 shape 变化的反应 | 无感 | Guard 失败、重编译 |

Table: Eager 与 torch.compile 热路径的对照

对这个三算子的小函数，收益有限；对几十层、数百个 pointwise 算子的 Transformer，融合与内存规划的收益会显著放大。[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)用 Profiler 量化这些差别。

## 八、自定义图 pass：把手写的算子换进图里

前面各章里，图怎样改写都由 PyTorch 自己决定。这一章讲怎样把自己写的 pass 放进这条流水线：什么时候需要，放在哪一步，怎样写，怎样确认它真的生效。

### 1. Inductor 不会做的改写

Inductor 只能融合它看得见的计算。`f` 走 `relu` 那一支时，`mm` 交给 cuBLAS，`add` 和 `relu` 合成一个融合 Kernel，一共启动 2 个 Kernel（[第五章 §3](#3-融合决策)）。

假设你手写了一个 CUDA 算子 `linear_relu(x, weight, bias)`，在一个 Kernel 里把乘、加、`relu` 一次做完。Inductor 不会用它：图里只有 `mm`、`add`、`relu` 三个节点，没有任何信息说它们合起来等于 `linear_relu`。

知道这件事的只有写算子的人。把这条知识写成一个 pass，在图上找到这三个节点，换成一个 `linear_relu` 节点，就是**自定义图 pass**。用两行两列的小矩阵看改写前后：

![自定义图 pass 改写前后的图与每个节点的输出](/img/in-post/pytorch-compilation-and-graph-optimization-graph-pass-rewrite.svg)

**说明**：

- **结果不变**：两边最后都是 `[[6, 0], [2, 2]]`。pass 只能换成算出同样结果的节点。
- **中间结果消失**：左边 `mm` 和 `add` 的输出，右边的图里没有了，由 `linear_relu` 在内部处理。
- **快不快由手写的算子决定**：pass 只负责替换。Inductor 把 `linear_relu` 当成一次外部调用，不再优化它内部的计算。

不是所有改写都值得写 pass。几个相邻的逐元素算子，Inductor 自己就会融合，换成手写算子反而挡住它与前后节点的融合。

### 2. 三个钩子：在流水线的哪一步改图

`torch._inductor.config` 留了三个常用的位置，把 pass 放上去，Inductor 编译到那一步就调用它。这种留给外部代码的位置叫**钩子**。名字里的 grad 指 AOTAutograd 生成反向图那一步：pre-grad 在它之前，post-grad 在它之后。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：三个自定义 pass 钩子在编译流水线上的位置
flowchart TB
    DY["<b>Dynamo</b><br/>• 产出 torch 级的图"] --> PRE["<b>钩子一：pre_grad_custom_pass</b>"]
    PRE --> AOT["<b>AOTAutograd</b><br/>• 下降到 ATen 级，函数化<br/>• 切出前向图与反向图"]
    AOT --> P1["<b>钩子二：post_grad_custom_pre_pass</b>"]
    P1 --> PM["<b>Inductor 内置的图 pass</b><br/>• 去掉空操作<br/>• 模式匹配替换"]
    PM --> P2["<b>钩子三：post_grad_custom_post_pass</b>"]
    P2 --> LOW["<b>融合与代码生成</b><br/>• 第五章第 2 节的四步"]
    classDef hook fill:#fde7c8,stroke:#c98a00,color:#222
    class PRE,P1,P2 hook
```

同一个计算，在三个位置看到的节点不一样，pass 要按那个位置的写法去匹配：

| 钩子 | `relu(x @ weight + bias)` 在这里的样子 | 特点 |
|---|---|---|
| `pre_grad_custom_pass` | `matmul`、`add`、`torch.relu` | torch 级，没有函数化，写法随版本变得最快 |
| `post_grad_custom_pre_pass` | `aten.mm`、`aten.add.Tensor`、`aten.relu` | ATen 级，已经函数化；前向图、反向图各跑一次 |
| `post_grad_custom_post_pass` | GPU 上同上<br/>CPU 上是 `aten.addmm`、`aten.relu` | 已被内置 pass 改过：CPU 上 `mm` 和 `add` 先合成了 `addmm`（[第五章 §3](#3-融合决策)） |

Table: 同一个计算在三个钩子处的节点

**怎样选**：

- **默认用 post-grad 的两个**。`config.py` 的注释也这样建议：pre-grad 的图没有规范化，同一个计算可能有几种写法。
- **要抢在内置 pass 之前，用钩子二**。要匹配的正是 `mm` 加 `add`，放在钩子三，在 CPU 上就找不到了。
- **要匹配内置 pass 整理之后的图，用钩子三**。

> [!NOTE] 联合图上还有两个钩子
> 训练时，AOTAutograd 先得到一张前向与反向连在一起的联合图，再切成两张（[第四章 §3](#3-切分什么该保存什么该重算)）。`joint_custom_pre_pass` 和 `joint_custom_post_pass` 作用在切开之前的这张图上，适合要同时看到前向和反向的改写。

### 3. 写一个 pass：匹配、检查、替换

先要有替换用的算子。这里用 Python 写一个，方便在 CPU 上跑通；真正要提速时，换成 CUDA 实现，Schema 不变（[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)）：

```python title="替换用的算子 myops::linear_relu"
import torch
from torch import Tensor

@torch.library.custom_op("myops::linear_relu", mutates_args=())
def linear_relu(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    y = x @ weight
    y += bias
    return y.clamp_(min=0)

@linear_relu.register_fake
def _(x, weight, bias):
    return x.new_empty(x.shape[0], weight.shape[1])
```

`register_fake` 不能省：编译时全程用 FakeTensor，要靠它知道输出的形状。

pass 继承 `CustomGraphPass`，`__call__` 收到一张图，直接在上面改，不返回新图：

```python title="把 mm、add、relu 换成 linear_relu 的 pass"
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files

aten = torch.ops.aten

class FuseLinearRelu(CustomGraphPass):
    def __init__(self):
        self.hits = 0

    def __call__(self, graph):
        for relu in graph.find_nodes(op="call_function", target=aten.relu.default):
            # !ref gp-match +6
            add = relu.args[0]
            if add.target is not aten.add.Tensor or add.kwargs:
                continue
            mm, bias = add.args
            if mm.target is not aten.mm.default:
                continue
            # !ref gp-users +2
            if len(add.users) != 1 or len(mm.users) != 1:
                continue
            # !ref gp-shape +2
            if bias.meta["val"].dim() != 1:
                continue
            # !ref gp-new +3
            with graph.inserting_before(relu):
                new = graph.call_function(
                    torch.ops.myops.linear_relu.default, (*mm.args, bias))
            # !ref gp-replace +4
            new.meta.update(relu.meta)
            relu.replace_all_uses_with(new)
            for node in (relu, add, mm):
                graph.erase_node(node)
            self.hits += 1

    def uuid(self):
        return get_hash_for_files((__file__,))
```

**说明**：

1. [匹配](#gp-match)：从最后一个节点 `relu` 出发，沿 `args` 往回找。它的输入要是 `add`，`add` 的第一个输入要是 `mm`。`add.kwargs` 非空表示写了 `alpha`，算的就不是 `mm + bias` 了，跳过。
2. [检查有没有别人在用](#gp-users)：`add` 的结果如果还是函数的另一个输出，删掉它就少了一个值。`users` 是用到这个节点的其他节点，只有 1 个才能删。
3. [检查输入](#gp-shape)：`linear_relu` 只支持一维的 `bias`。`meta["val"]` 是这个节点的 FakeTensor，形状、dtype、device 都从它上面看。
4. [新建节点](#gp-new)：放在 `relu` 之前，输入是 `mm` 的两个输入加上 `bias`。
5. [接线并删除旧节点](#gp-replace)：先把 `relu` 的元数据抄给新节点，再让原来用 `relu` 的地方都改用它，最后按 `relu`、`add`、`mm` 的顺序删。顺序不能反：一个节点还有人用时不能删。

`hits` 记下替换了几次，下一节要用。

> [!NOTE] 用两个函数描述改写前后
> 手工沿 `args` 往回找，写法一变就匹配不到：把 `bias` 写在加号前面，`add.args` 的顺序就反了。`torch/_inductor/pattern_matcher.py` 的 `register_replacement` 换了一种方式：给出改写前、改写后两个普通函数和示例输入，由它追踪成图，再到目标图里找同样的结构。模式较多时用它更省事，vLLM 的融合 pass 也建立在这个文件的 `PatternMatcherPass` 上。

### 4. 挂上去，确认它真的生效

通过 `options` 把 pass 交给 `torch.compile`，再用上图的数值验证：

```python title="挂上 pass 并验证"
def g(x, weight, bias):              # f 走 relu 那一支时的计算
    return torch.relu(x @ weight + bias)

x = torch.tensor([[1., 2.], [3., -1.]])
weight = torch.tensor([[1., 0.], [2., -1.]])
bias = torch.tensor([1., 1.])

fuse = FuseLinearRelu()
compiled_g = torch.compile(g, options={"post_grad_custom_pre_pass": fuse})

with torch.no_grad():
    y = compiled_g(x, weight, bias)

assert torch.equal(y, g(x, weight, bias))   # [[6, 0], [2, 2]]
print(fuse.hits)                            # 1
```

**两样都要查**。pass 没匹配到时不报错，图原样往下走，结果照样正确，只是没有变快。只比较结果，看不出 pass 根本没起作用。

`hits` 是 0 时，按这个顺序查：

| 原因 | 怎样确认 |
|---|---|
| 这次加载了缓存，pass 没有运行 | 清空缓存目录，或换一个 `uuid` 再试 |
| 图里的写法和预想的不同 | 在 `__call__` 开头 `print(graph)`，看实际的节点 |
| 中间结果另有用途 | 看 `add.users`、`mm.users` 里有谁 |
| 钩子放错了位置 | 对照上一节的表，看那一步的节点是什么 |

Table: pass 没有替换任何节点的四种原因

第一种最容易误判：第二次启动时命中磁盘缓存，直接加载上次改写后生成的代码，`hits` 是 0，但用的正是 `linear_relu`。

### 5. 训练时：反向图不用改

`weight` 和 `bias` 要求梯度时，同一个 pass 会被调用两次，前向图一次，反向图一次。前向图里替换了 1 处，反向图里没有 `mm → add → relu`，什么也不做。

`linear_relu` 没有注册反向，训练仍然正确。原因在先后顺序：

1. AOTAutograd 用原来的 `mm`、`add`、`relu` 推出反向图；
2. 之后 post-grad 钩子才运行，把前向图的三个节点换成 `linear_relu`。

反向图在替换之前就已经有了，不需要知道 `linear_relu` 怎样求导。它只要求前向交出它需要的值：`x` 和 `weight` 是输入，本来就有；`relu` 的结果哪些位置大于 0，由 `linear_relu` 的输出同样能算出来。

用上面的数值，对 `y.sum()` 求梯度，得到的 `y`、`x.grad`、`weight.grad`、`bias.grad` 与不编译时逐位相同。

放在 pre-grad 钩子就不一样了：替换发生在求反向之前，AOTAutograd 会去找 `linear_relu` 的反向，要用 `register_autograd` 补上。

### 6. `uuid`：pass 改了，旧缓存怎么办

[第六章 §4](#4-编译缓存把编译成本摊掉) 讲过，编译产物存在磁盘上，下次启动按 key 查找。pass 改变生成的代码，所以 key 里要有它的标识，这就是 `uuid()` 的用处。

post-grad 钩子的 pass 在查缓存**之后**才运行，key 按进入 Inductor 的图计算，看不到 pass 会把图改成什么样，只能靠 `uuid()` 区分：

| 情况 | key | 结果 |
|---|---|---|
| pass 没改，再启动一次 | 不变 | 加载上次的代码，pass 不运行 |
| pass 改了，`uuid()` 跟着变 | 变了 | 重新生成 |
| pass 改了，`uuid()` 没变，例如写死成 `"v1"` | 不变 | **加载旧 pass 生成的代码，不报错** |
| `uuid()` 返回 `None`，或放的是普通函数 | 不使用磁盘缓存 | 结果正确，每次启动都重新生成 |

Table: uuid 与缓存的四种情况

第三种最危险，所以不要手写版本号。`get_hash_for_files((__file__,))` 对 pass 所在的源文件取哈希，文件一改，`uuid` 就变。pass 的行为如果还取决于某个开关，开关的值也要算进去。

> [!NOTE] pre-grad 钩子查的是另一层缓存
> `pre_grad_custom_pass` 的 `uuid` 放进 AOTAutograd 缓存的 key，没命中时才运行 pass。没有 `uuid` 时，PyTorch 发出告警，改成每次编译都先运行 pass，再拿改写后的图去查缓存。结果仍然正确，只是每次启动都要多跑一遍 pass。

### 7. 实例：vLLM 的融合 pass

大模型推理里，RMSNorm 之后常常紧跟一次量化。vLLM 有把两步合成一次的手写 CUDA 算子，模型代码里却是分开写的。它用 pass 把两者接起来，和 `linear_relu` 是同一个做法（vLLM v0.35.0，`vllm/compilation/`）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM 挂在 post_grad_custom_post_pass 上的 PostGradPassManager 依次做什么
flowchart TB
    CFG["<b>PassConfig</b><br/>• 每种融合一个开关"] --> PM
    subgraph PM["PostGradPassManager：对 Inductor 来说是一个 pass"]
        direction TB
        A["<b>消除空操作</b>"] --> B["<b>融合</b><br/>• RMSNorm + 量化<br/>• all_reduce + RMSNorm<br/>• 其余由开关决定"]
        B --> C["<b>收尾</b><br/>• 把 vLLM 的中间算子换成具体实现<br/>• 清理死代码"]
        C --> D["<b>FixFunctionalizationPass</b><br/>• 固定最后运行"]
    end
    PM --> G["Inductor 融合与代码生成"]
```

- **一个管理器装下全部 pass**：`PostGradPassManager` 继承 `CustomGraphPass`，由 `VllmBackend.configure_post_pass()` 挂到 `post_grad_custom_post_pass` 上。它的 `__call__` 依次调用列表里的每个 pass，顺序由自己掌握。
- **`uuid` 覆盖所有会影响结果的东西**：`PassConfig` 的哈希、每个 pass 的 `uuid`、当前编译的 batch 区间，一起取 SHA-256。每个 pass 的 `uuid` 默认来自自己的源码，改了代码或开关，旧产物就不会被误用。
- **pre-grad 钩子也用上了**：`VllmIRInplaceFunctionalizationPass` 把 vLLM 自己的原地算子换成不原地的写法。这一步必须赶在 AOTAutograd 之前，后面的 pass 看到的才是没有原地修改的图。

## 九、整图导出：torch.export 与 AOTInductor

### 1. 从 JIT 到 AOT：没有 Python 时怎样运行

`torch.compile` 的产物离不开 Python 进程：入口是 `f` 的帧，捕获不了的部分要交还 Python，Guard 失败要重新编译。有些推理服务是 C++ 程序，没有 Python 解释器，这三样都做不到。这时要换一种做法：运行之前就把整张图取出来、编译好，运行时只执行。

提前编译叫 AOT（Ahead-Of-Time），调用时才编译叫 JIT（Just-In-Time）。PyTorch 的 AOT 路径分两步：

- **`torch.export`** 把一个模块变成一张完整的图，可以存盘；
- **AOTInductor** 把这张图编译成一个共享库，C++ 程序直接加载。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：torch.compile 的 JIT 路径与 torch.export 的 AOT 路径：捕获方式和产物不同，中端、后端共用
flowchart TB
    subgraph JIT["JIT：torch.compile"]
        direction TB
        J1["<b>Dynamo 捕获</b><br/>• 求值字节码<br/>• 捕获不了就断图，交还 Python"]
        J2["<b>编译</b><br/>• AOTAutograd：前向、反向两张图<br/>• Inductor：Python 的 call() 加 Kernel"]
        J3["<b>在 Python 进程里运行</b><br/>• 每次调用检查 Guard<br/>• 不成立就再编译一份"]
        J1 --> J2 --> J3
        J3 -. "Guard 不成立" .-> J1
    end
    subgraph AOT["AOT：torch.export 加 AOTInductor"]
        direction TB
        A1["<b>torch.export 捕获</b><br/>• 用 FakeTensor 执行一遍 forward<br/>• 捕获不了就报错"]
        A2["<b>编译</b><br/>• 函数化、分解，只有前向<br/>• Inductor：C++ 的调度代码加 Kernel"]
        A3["<b>在 Python 或 C++ 进程里运行</b><br/>• 没有第二份产物<br/>• 不会重新编译"]
        A1 --> A2 --> A3
    end
```

两条路径用的是同一套 FX Graph、分解和 Inductor，区别在怎样捕获、捕获不了时怎么办。

### 2. 导出 `f`：示例输入走哪一支，图里就只有哪一支

`torch.export.export` 只接受 `nn.Module`。把 `f` 的 `weight` 和 `bias` 变成模块参数，`forward` 的内容不变：

```python title="M：f 的模块写法"
class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(32, 64))
        self.bias = torch.nn.Parameter(torch.randn(64))

    def forward(self, x):
        y = x @ self.weight + self.bias
        if x.shape[0] > 64:
            return torch.relu(y)
        return torch.tanh(y)

ep = torch.export.export(M(), (torch.randn(128, 32),))   # 第二个参数是示例输入
```

默认（`strict=False`）的捕获方式比 Dynamo 简单：把示例输入换成 FakeTensor，让 Python 照常执行一遍 `forward`，记下经过 Dispatcher 的每个算子。Python 的 `if` 由 Python 自己执行，`128 > 64` 为真，走进 `relu` 那一支，记录器看不到还有另一支。

记录算子的工具是 `make_fx`，可以单独使用。它直接执行传进去的函数，示例输入的 batch 不同，得到的图就不同：

```python title="直接执行来追踪：两种示例输入得到两张图"
from torch.fx.experimental.proxy_tensor import make_fx

w, b = torch.randn(32, 64), torch.randn(64)
for batch in (128, 32):
    gm = make_fx(f)(torch.randn(batch, 32), w, b)
    print(batch, [str(n.target) for n in gm.graph.nodes if n.op == "call_function"])
```

```text title="输出：图里没有 if，也没有另一支"
128 ['aten.mm.default', 'aten.add.Tensor', 'aten.relu.default']
32 ['aten.mm.default', 'aten.add.Tensor', 'aten.tanh.default']
```

**说明**：

1. `torch.export` 在更靠前的位置记录，所以导出的图里是 `aten.matmul.default`，还没有拆成 `aten.mm.default`；其余两个算子相同。需要拆开时调用 `ep.run_decompositions()`。
2. 传 `strict=True` 时改用 Dynamo 捕获，遇到 Graph Break 报错。

导出 `M` 时没有说明哪些维度会变，每一维都按示例输入定死。拿别的 shape 调用不会重新编译，而是报错：

```python title="导出的图只接受 batch 128"
ep.module()(torch.randn(128, 32))    # 执行
ep.module()(torch.randn(256, 32))    # AssertionError: Guard failed: x.size()[0] == 128
```

条件读数值时，导出直接失败：`if x.sum() > 0` 需要一个数，FakeTensor 没有数据，追踪到这里抛出 `UserError`，信息里有 `Could not guard on data-dependent expression`。`torch.compile` 在同一处断图，导出没有 Python 可以交还。

### 3. 动态维：让一张图接受一段范围的 batch

#### 3.1 用 `Dim` 声明范围

batch 会变，就在导出时用 `dynamic_shapes` 声明。写法是「参数名 → {第几维: 声明}」：

```python title="声明第 0 维是动态的，最小 65"
from torch.export import Dim

batch = Dim("batch", min=65)
ep = torch.export.export(M(), (torch.randn(128, 32),), dynamic_shapes={"x": {0: batch}})
```

`min=65` 不能省。图里只有 `relu` 一支，它只在 batch 大于 64 时正确；声明的范围比这宽，导出就会报错：

| 第 0 维的声明 | 导出时 | 得到的图接受的 batch |
|---|---|---|
| 不声明 | 成功 | 只有 128 |
| `Dim("batch")` | 抛 `UserError`：`Constraints violated (batch)!`，并建议改成 `Dim('batch', min=65)` | — |
| `Dim("batch", min=65)` | 成功 | 65 以上 |
| `Dim.DYNAMIC` | 成功，范围由追踪过程自动收窄 | 65 以上 |

Table: M 的第 0 维的四种声明

`Dim("batch", min=65)` 把范围写在代码里，追踪出的约束与它不一致就报错；`Dim.DYNAMIC` 不报错，收窄后的范围要自己到 `ep.range_constraints` 里看。

#### 3.2 用 `torch.cond` 把两支都放进图

想让一张图既接受 256 又接受 32，图里就得两支都有。把 Python 的 `if` 换成第六章 §1.3 的 `torch.cond`：

```python title="MCond：两支都在导出的图里"
class MCond(M):
    def forward(self, x):
        y = x @ self.weight + self.bias
        return torch.cond(x.shape[0] > 64,
                          lambda y: torch.relu(y), lambda y: torch.tanh(y), (y,))

ep = torch.export.export(MCond(), (torch.randn(128, 32),),
                         dynamic_shapes={"x": {0: Dim.DYNAMIC}})
```

第 0 维必须声明成动态。不声明时 `x.shape[0] > 64` 在追踪时就是 Python 的 `True`，`torch.cond` 发出告警，仍然只留一支。

第一章的四次调用，用 `torch.compile` 和三种导出方式分别得到什么：

![同样四次调用：torch.compile 按需编译，导出的图或执行或报错](/img/in-post/pytorch-compilation-and-graph-optimization-export-four-calls.svg)

**说明**：

1. `torch.compile` 四次都能运行，代价是其中三次要编译。
2. 三种导出方式都只在导出时捕获一次，调用时不编译。图里没有的情况只能报错。
3. 只有 `torch.cond` 版四次都能执行，因为 `relu` 和 `tanh` 都在图里。

### 4. `ExportedProgram` 里有什么

`torch.export.export` 返回一个 `ExportedProgram`。把它和 `torch.compile` 的 `CacheEntry`（[第三章 §3](#3-产出三样东西)）逐项对照：

![CacheEntry 与 ExportedProgram 的字段对照](/img/in-post/pytorch-compilation-and-graph-optimization-exported-program.svg)

**说明**：

1. `graph_module` 是一张普通的 FX Graph。参数变成了图的输入 `p_weight`、`p_bias`，和 `x` 排在一起；另一个字段 `graph_signature` 记着哪个输入是参数、哪个是用户传的。
2. `state_dict` 存放参数的值。所以 `ExportedProgram` 自己就是完整的，不需要原来的 Python 类；`CacheEntry` 依附在 `f` 的 code 对象上，没有 `f` 就没有意义。
3. `range_constraints` 是动态维的范围，作用相当于 Guard 里关于 shape 的那几条。
4. `ExportedProgram` 里没有 Kernel。直接调用 `ep.module()(x)`，是逐个算子按 Eager 执行。

它可以存盘，在另一个进程里读回来：

```python title="存盘与读回"
torch.export.save(ep, "f_export.pt2")
ep = torch.export.load("f_export.pt2")
```

官方文档提醒：新版本的 PyTorch 可能读不了旧版本存的文件。需要长期保存的是模型源码和参数，`.pt2` 当作可以重新生成的中间文件。

### 5. AOTInductor：编译成 C++ 能加载的共享库

编译和加载各一个函数：

```python title="编译成 .pt2，再在 Python 里加载"
model = M().to("cuda")
ep = torch.export.export(model, (torch.randn(128, 32, device="cuda"),),
                         dynamic_shapes={"x": {0: Dim("batch", min=65)}})

torch._inductor.aoti_compile_and_package(ep, package_path="f.pt2")   # 编译，打包

compiled = torch._inductor.aoti_load_package("f.pt2")                # 加载
y = compiled(torch.randn(256, 32, device="cuda"))
```

C++ 程序加载同一个文件，进程里不需要 Python：

```cpp title="在 C++ 里加载并运行"
#include <torch/torch.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

int main() {
    c10::InferenceMode mode;
    torch::inductor::AOTIModelPackageLoader loader("f.pt2");
    std::vector<torch::Tensor> inputs = {torch::randn({256, 32}, at::kCUDA)};
    std::vector<torch::Tensor> outputs = loader.run(inputs);
}
```

`f.pt2` 是一个 zip 包，主要内容和第五章的产物对得上：

| 包里的内容 | 是什么 | `torch.compile` 里的对应物 |
|---|---|---|
| `*.wrapper.so` | 编译好的共享库，里面是调度逻辑 | 生成的 Python 文件里的 `call()` |
| `*.wrapper.cpp`、`*.kernel.cpp` | 共享库的源码 | 生成的 Python 文件 |
| `*.cubin` | Triton 编译出的 GPU 机器码 | Triton Kernel 缓存里的 cubin |
| 权重与常量 | 参数的值 | 没有，参数每次调用时传入 |

Table: f.pt2 里的内容

使用时有三处与 `torch.compile` 不同：

- **只有前向**。编译时不生成反向图，不能用于训练。
- **device 在导出时定死**。示例输入和参数在 CUDA 上，得到的就是 CUDA 版；要在 CPU 上运行，得另外导出、编译一份。
- **默认不检查输入的 shape**。`ep.module()` 会检查 batch 是否在声明的范围内，编译成共享库后不检查：传进 batch 32，得到的是 `relu` 的结果，不报错。设环境变量 `AOTI_RUNTIME_CHECK_INPUTS=1` 才检查，不满足时抛 `RuntimeError`。上线之前应当打开它跑一遍测试。

### 6. `torch.compile` 与导出怎样选

| | 捕获不了时 | 输入不满足条件时 | 产物 | 在哪里运行 | 反向 |
|---|---|---|---|---|---|
| `torch.compile` | 断图，交还 Python | 重新编译 | 进程内的缓存条目，加磁盘缓存 | Python | 支持 |
| `aot_compile`（实验性，第六章 §4.3） | 报错 | 报错 | 一个文件，加载后不再捕获 | Python | 支持 |
| `torch.export` | 报错 | 报错 | `ExportedProgram`，只有图和参数 | Python，逐个算子执行 | 支持 |
| 再加 AOTInductor | 报错 | 默认不检查 | `.pt2`，共享库加 Kernel | Python 或 C++ | 不支持 |

Table: 四种用法的区别

- 训练、研究、模型代码还在改：用 `torch.compile`，不需要整张图都能捕获。
- 推理服务是 Python 进程，主要问题是启动慢：先用磁盘缓存或缓存包，不够再用 `aot_compile`。
- 推理服务是 C++ 进程，或要求进程里没有 Python：用 `torch.export` 加 AOTInductor。

> [!NOTE] TorchScript 与 torch.export
> 更早的 TorchScript（`torch.jit.trace` / `torch.jit.script`）是 1.x 时代的图捕获方案，用一套独立的 IR 和解释器。v2.16.0 已经移除 `torch.jit` 里的这两个 Python 接口，由 `torch.compile` 和 `torch.export` 取代。

## 十、本文小结

### 1. 编译器与运行时

编译器运行一次：

| 阶段 | 输入 | 输出 | 节点词汇 | 观察手段 |
|---|---|---|---|---|
| 前端 Dynamo | Python 字节码 | FX Graph + Guard + 改写字节码 | `torch.*`、`operator.*` | `backend=` 自定义、`TORCH_LOGS="graph_code"` |
| 中端 AOTAutograd | torch 级图 | 前向图 + 反向图 + `autograd.Function` | `torch.ops.aten.*` | `TORCH_LOGS="aot_graphs"` |
| 后端 Inductor | ATen 级图 | Triton / C++ 源码 + `call()` | 循环级 IR → 源码 | `TORCH_LOGS="output_code"` |

Table: 编译器三阶段的输入、输出与观察手段

每次调用时的运行时：

| 机制 | 管什么 | 怎么做 | 在哪一段 |
|---|---|---|---|
| Graph Break | 捕获的边界 | 能捕获的进图，不能的切断交还 Python | 产生于前端 |
| Guard | 复用的条件 | 记录假设，每次调用检查，失败则重编译 | 产生于前端，作用于每次调用 |
| Dynamic Shape | 假设的放宽 | 从静态开始，观察到变化后用符号代替常量 | 贯穿三段 |
| 缓存 | 成本的摊销 | 进程内条目 + 磁盘 + 远程，key 与假设同源 | 前端与后端各一层 |

Table: 四个运行时机制小结

### 2. `f` 经历了什么

- **Python**：`y = x @ weight + bias`；`if x.shape[0] > 64` 走 `relu(y)`，否则走 `tanh(y)`。
- **前端**：`if` 用 FakeTensor 的 shape 特化掉。
  - 图里只剩 `matmul → add → relu`，Guard 记下 `size[0] == 128`。
- **中端**：降到 `aten.mm` / `aten.add` / `aten.relu`。
  - `relu` 的反向（拆成 `le` 和 `where`）的结果分别送给两次 `mm` 和一次 `sum`；整体包成一个 `grad_fn`。
- **后端**：`mm` 交给 cuBLAS，`add + relu` 融合成一个 Triton Kernel。
  - 中间 Buffer 原地复用，shape 写成常量。
- **运行时**：第二次同 shape 命中。
  - 第三次 batch 256 触发动态化，分支 Guard 变成 `s0 > 64`，追加第二份产物。
  - 第四次 batch 32 走 `tanh`，追加第三份产物。
- **自定义 pass**：`mm`、`add`、`relu` 三个节点可以换成一个手写的 `linear_relu`。
  - 放在 post-grad 钩子上，反向图已经有了，不用另写反向。
- **导出**：同一个 `if` 只留下示例输入走到的那一支。
  - batch 的范围要声明成 65 以上，或用 `torch.cond` 把两支都放进图。

原始程序里的 `if` 在 `torch.compile` 里变成了 Guard：最初的静态产物仍然保留，动态的两份产物分别对应 `relu` 和 `tanh`。

### 3. 几个容易混淆的名字

| 名字 | 说明 |
|---|---|
| FX | 双重身份：`torch.fx` 是独立的图变换工具包；FX Graph 是编译栈的中间表示。数据结构相同，追踪器不同 |
| `symbolic_trace` vs Dynamo | 前者用 Proxy 在 Python 对象层追踪，遇到依赖 Tensor 的控制流报错；后者在字节码层符号求值，依赖元数据的分支特化并记 Guard，依赖值的分支切断 |
| 后端 vs `backend=` | 前者是编译器术语，指 Inductor 这一段；后者是 `torch.compile` 参数，指 Dynamo 之后的一切（含 AOTAutograd） |
| torch 级 vs ATen 级 | 同一 FX 结构下的两套算子词汇；AOTAutograd 完成下降 |
| Meta Tensor vs FakeTensor | FakeTensor 建立在 Meta 之上，额外记录“假装的”device；Dynamo 与 AOTAutograd 用它推断元数据 |
| Graph Break vs Guard 失败 | 前者是捕获时的边界，决定图有多大；后者是调用时的失效，决定是否重编译 |
| Inductor vs Triton | Inductor 是 PyTorch 的代码生成器，产出 Triton 源码；Triton 是独立的 GPU 语言与编译器，产出 PTX |
| 图 pass vs Kernel 融合 | 图 pass 改 FX Graph，把几个节点换成一个；Kernel 融合不改 FX Graph，由 Inductor 的 Scheduler 决定哪些节点进同一个 Kernel |
| `torch.compile` vs `torch.export` | 前者调用时编译，捕获不了就断图；后者提前捕获整图，捕获不了就报错。两者都产出 FX Graph，后者默认不经过 Dynamo |
| `torch.export` vs AOTInductor | 前者产出图和参数，没有 Kernel；后者把这张图编译成共享库 |

Table: 几个容易混淆的名字

### 4. 排查问题的顺序

1. `torch._dynamo.explain`：有几张图，为什么断；
2. `TORCH_LOGS="graph_breaks"`：每个断点的具体原因；
3. `TORCH_LOGS="recompiles"`：为什么重编译，哪个 Guard 失败；
4. `backend="eager"` / `"aot_eager"`：定位问题在哪一段；
5. `TORCH_LOGS="aot_graphs"`：前向 / 反向图是否符合预期；
6. `TORCH_LOGS="output_code"`：融合是否发生，Extern Kernel 是哪些，自定义 pass 换上的算子在不在；
7. Profiler：实际 launch 了什么，各花多少时间。

### 5. 本篇涉及的源码位置

本篇讨论的机制在源码中的位置（对应[《PyTorch 整体介绍》第七章「代码视角——源码目录与库的分层」](/pytorch-overall-introduction.html#七第三张地图代码视角源码目录与库的分层)的代码地图）：

| 路径 | 内容 |
|---|---|
| `torch/_dynamo/eval_frame.py`、`torch/csrc/dynamo/eval_frame.c` | `torch.compile` 入口；接管 CPython 帧求值的 C 扩展 |
| `torch/_dynamo/symbolic_convert.py`、`guards.py`、`output_graph.py` | 字节码符号执行、Guard 生成、FX Graph 输出 |
| `torch/fx/graph.py`、`node.py`、`graph_module.py`、`_symbolic_trace.py` | FX IR：`Graph`、`Node`、`GraphModule`；`symbolic_trace` |
| `torch/_functorch/aot_autograd.py`、`partitioners.py` | AOTAutograd：联合前反向图的生成；min-cut 切分决定保存什么、重算什么 |
| `torch/_subclasses/fake_tensor.py`、`torch/fx/experimental/symbolic_shapes.py` | FakeTensor；`SymInt` 与 `ShapeEnv`（动态 shape） |
| `torch/_decomp/`、`torch/_prims/`、`torch/_refs/` | 算子分解与参考实现：torch 级词汇下降到 ATen 级 |
| `torch/_inductor/compile_fx.py`、`graph.py`、`scheduler.py`、`codegen/triton.py`、`codegen/cpp.py` | Inductor：入口、lowering、融合决策、Triton 与 C++ 代码生成 |
| `torch/_inductor/fx_passes/pre_grad.py`、`fx_passes/post_grad.py`、`custom_graph_pass.py`、`pattern_matcher.py` | Inductor 自己的图 pass；自定义 pass 钩子的调用位置；`CustomGraphPass`；按函数描述的模式匹配 |
| `torch/_inductor/codecache.py` | 各层编译缓存的 key 与读写 |
| `torch/export/`、`torch/_higher_order_ops/cond.py` | `torch.export`；`torch.cond` |
| `torch/_inductor/package/`、`torch/csrc/inductor/aoti_package/`、`torch/csrc/inductor/aoti_runtime/` | AOTInductor 的打包、加载与运行时 |

Table: 本篇涉及的源码位置

编译之后快了多少、省下的是 Python 开销、分发开销、Kernel launch 还是访存，用 Profiler 和 Benchmark 测量的方法见[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)。

## 十一、自测

1. `symbolic_trace`（torch.fx）与 Dynamo 都产出 FX Graph，遇到 `if x.sum() > 0:` 各怎么办？

   <details markdown="1"><summary>答案</summary>

   `symbolic_trace` 用 Proxy 在 Python 对象层追踪，对 Proxy 做 `bool()` 直接报错；Dynamo 在字节码层符号求值，这个分支依赖 Tensor **值**，切一个 Graph Break：`if` 之前一张图，条件由 Python 判断，走到的那一支从头捕获成另一张图。

   </details>

2. Guard 是什么？“Guard 失败”与“Graph Break”差在哪？

   <details markdown="1"><summary>答案</summary>

   Guard 是捕获时记下的假设（输入 shape、dtype、Python 常量、全局变量的值），每次调用先检查；失败就重编译一张新图（`recompile_limit` 次后退回 eager）。Graph Break 是捕获时的边界，决定图有多大；Guard 失败是调用时的失效，决定是否重编。

   </details>

3. 默认配置下，`torch.compile` 后第一次调用慢几十秒；第二次换了 batch size，又慢一次；第三次再换，不慢了。三次各发生了什么？如果每次换 batch size 都慢，原因是什么，怎么办？

   <details markdown="1"><summary>答案</summary>

   1. 第一次：冷编译。按当时的 shape 静态编译，batch 大小是常量，Guard 是 `size()[0] == 128`。
   2. 第二次：这条 Guard 失败，重编译。这一次自动把变了的那一维标成符号 `s0`（SymInt），Guard 变成关于 `s0` 的约束。
   3. 第三次：新的 batch 大小满足这条约束，直接复用，不再编译。
   4. 每次都慢：说明这一维一直是常量，每个新 shape 都是一次 Guard 失败加一次重编译。常见原因是设了 `dynamic=False`，或这一维被某个算子特化成了常量（用 `TORCH_LOGS=dynamic` 查）。
   5. 想连第二次的重编译也省掉：用 `dynamic=True`，或用 `mark_dynamic(x, 0)` 只标这一维。代价是 shape 不再是常量，少一些特化优化。

   详见[第六章「Dynamic Shape：不为每个 shape 重编」](#3-dynamic-shape不为每个-shape-重编)。

   </details>

4. Inductor 的“融合”省的是什么？举一个 `x.relu() * 2 + b` 的例子。

   <details markdown="1"><summary>答案</summary>

   省的是中间结果在显存里的往返和 Kernel launch。这个式子里的三个算子都是逐元素的：`* 2` 是每个元素乘以 2，不是矩阵乘法（矩阵乘法写作 `@`）。所以三个都是 Pointwise 节点，融合成一个 Triton Kernel。设 `x` 有 N 个元素，`b` 与 `x` 同 shape：

   | | Kernel | 访存 |
   |---|---|---|
   | Eager | `relu`、`mul`、`add` 三个 | `relu` 读 N 写 N，`mul` 读 N 写 N，`add` 读 2N 写 N，共 7N |
   | Inductor | 一个融合 Kernel | 读 `x` 和 `b` 共 2N，写 N，共 3N |

   Table: 三个逐元素算子融合前后的 Kernel 数与访存

   访存从 7N 降到 3N，launch 从 3 次降到 1 次。逐元素算子的时间由搬运的字节数决定，所以耗时大致按这个比例下降。

   如果中间换成矩阵乘法（`x.relu() @ w + b`），就融合不成一个 Kernel：`mm` 是 ExternKernel，默认交给 cuBLAS，不参与融合，前面的 `relu` 单独成为一个 Kernel；后面的 `+ b` 并进矩阵乘，变成一次 `addmm`。一共两个（[第五章「融合决策」](#3-融合决策)）。

   </details>

5. “后端”与 `backend=` 参数指的是同一个东西吗？`backend="eager"` 做什么？

   <details markdown="1"><summary>答案</summary>

   不是：编译器术语的后端指 Inductor 这一段；`torch.compile(backend=...)` 指 Dynamo 之后的一切（含 AOTAutograd）。`backend="eager"` 只做 Dynamo 捕获然后原样执行图，用来隔离“是捕获的问题还是编译的问题”。

   </details>

6. 用 `(128, 32)` 的示例输入导出带 `if x.shape[0] > 64` 的 `M`，不声明动态维。拿 batch 256 去调用会怎样？声明成 `Dim("batch")` 呢？想让 batch 256 和 32 都能用，怎么改？

   <details markdown="1"><summary>答案</summary>

   1. 不声明：每一维都按示例输入定死，batch 256 报 `Guard failed: x.size()[0] == 128`。导出的图不会像 `torch.compile` 那样重新编译。
   2. 声明成 `Dim("batch")`：导出时就报错。图里只有 `relu` 一支，只在 batch 大于 64 时正确，和声明的范围不一致，要写成 `Dim("batch", min=65)`。
   3. 256 和 32 都要用：把 `if` 换成 `torch.cond`，并把第 0 维声明成动态，两支都进图。

   详见[第九章](#九整图导出torchexport-与-aotinductor)。

   </details>

7. 你写了一个自定义图 pass，挂在 `post_grad_custom_post_pass` 上，把 `mm → add → relu` 换成手写算子。在 GPU 上生效，在 CPU 上结果正确，却没有变快。可能是什么原因？改了 pass 的代码、重新启动后行为没变，又可能是什么原因？

   <details markdown="1"><summary>答案</summary>

   1. **CPU 上没有匹配到**：Inductor 内置的 pass 先把 `mm` 和 `add` 合成了 `addmm`，到这个钩子时已经没有 `mm → add`。改挂到 `post_grad_custom_pre_pass`，它在内置 pass 之前运行。pass 匹配不到时不报错，所以要数替换了几处。
   2. **加载了旧缓存**：`uuid()` 没有随代码变化，key 不变，直接加载旧 pass 生成的代码。用 `get_hash_for_files((__file__,))` 从源文件算 `uuid`。

   详见[第八章](#八自定义图-pass把手写的算子换进图里)。

   </details>

[^q0]: 三段编译器加一层运行时。**前端 Dynamo**：在 CPython 字节码层做符号求值，不运行代码，逐条解释字节码：把 Tensor 操作记进 FX Graph；依赖元数据（shape、dtype、`requires_grad`）的分支特化到当前这一支，并记成 Guard；依赖 Tensor 值或不支持的操作处切成 Graph Break。输出 FX Graph、Guard 和改写后的字节码（[第二章](#二irfx-graph)、[第三章](#三前端torchdynamo-捕获)）。**中端 AOTAutograd**：用 FakeTensor 跑一遍前向，追踪 autograd 得到反向图，决定为反向保存哪些值，把算子下降到 ATen 级词汇并函数化（去掉 in-place），包成一个 `autograd.Function`（[第四章](#四中端aotautograd-变换)）。**后端 Inductor**：把 ATen 图变成循环级 IR，做融合与内存规划，生成 Triton（GPU）或 C++（CPU）源码，再编译成 Kernel（[第五章](#五后端torchinductor-代码生成)）。**运行时**：每次调用先检查 Guard，通过就执行编译产物，失败就重编译（有上限）；Eager 代码一行不改（[第六章](#六运行时编译何时发生到哪停止何时复用)、[第七章](#七f-的四次调用)）。快在哪：省掉 Python 与分发开销、减少 Kernel launch、融合减少访存。要把手写的算子换进图里，写一个 `CustomGraphPass` 挂到 post-grad 钩子上（[第八章](#八自定义图-pass把手写的算子换进图里)）。要脱离 Python 部署，用 `torch.export` 导出整张图，再由 AOTInductor 编译成共享库（[第九章](#九整图导出torchexport-与-aotinductor)）。观察手段：`TORCH_LOGS="graph_code,aot_graphs,output_code"`。
