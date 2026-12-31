---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（01）：PyTorch 整体介绍"
subtitle: "PyTorch Overall Introduction" 
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-02-12
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

PyTorch 经常被介绍成一个“深度学习框架”，也经常被使用成一个 Python 库：导入 `torch`，创建 Tensor，定义 `nn.Module`，然后训练模型。

这种理解对于开始使用 PyTorch 已经足够，但对于训练平台、推理引擎、算子开发和 AI-Infra 来说还不够。真正需要理解的是：

> **PyTorch 如何把 Python 中表达的张量计算，转化为可以自动求导、跨设备执行、编译优化和分布式协作的运行时系统？[^q0]**

本文只跟一行代码：

```python title='全文的例子：两个长度为 3 的 Tensor 相加'
z = torch.add(x, y)      # [1, 2, 3] + [10, 20, 30] = [11, 22, 33]
```

算三个加法只要一个 `for` 循环，PyTorch 却让它依次经过：

1. **Python API**：用户调用的函数 `torch.add`；
2. **Python Binding**：把 Python 的参数转成 C++ 的参数；
3. **ATen 算子接口**：C++ 里的加法入口 `at::add`；
4. **Dispatcher**：查一张表，决定接下来由哪个函数处理。这一行要查两次，第一次查到负责求导记录的函数，第二次查到负责计算的函数；
5. **Kernel**：真正做加法的那段代码，CPU 和 GPU 各有一份；
6. **底层数学库与硬件**：有些运算（如矩阵乘法）的 Kernel 会再调用它们。

每一站各解决一件事，下面三个问题的答案就在其中：

- 一次 `torch.add(x, y)` 会经过哪些部件，各做什么？[^q1]
- 为什么同一个算子既能运行在 CPU，也能运行在 CUDA（NVIDIA GPU）上？[^q2]
- 为什么模型平时运行正常，用 `torch.compile()` 编译后却出现 graph break（编译器读不下去，把计算切成几段）？[^q3]

拷贝与 view、`model(x)` 与 `forward(x)`、GPU 利用率、多卡加速比、C++ 扩展这些问题各有一篇专门回答，列在[第七章的对照表](#6-组件源码位置与系列篇章的对照)里。

## 一、总览：一张全局地图

本文按**从外到里**组织：第二到第四章从外面给 PyTorch 定位——它是什么、和其他框架的取舍有何不同、怎样演进成今天的样子；第五到第七章进到里面，用三张地图分别从职责、一次调用的过程和源码目录三个角度画出它的结构；第八章归纳三张地图上反复出现的四个边界。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先从外面定位 PyTorch，再用三张地图看里面，最后归纳四个边界
flowchart TB
    subgraph OUTSIDE["从外面定位 PyTorch（第二至四章）"]
        direction TB
        C2["<b>PyTorch 是什么（第二章）</b><br/>• 七个组成部分<br/>• 不只是 Python API、不等于 CUDA、不只是神经网络层"]
        C3["<b>与其他框架的取舍（第三章）</b><br/>• 默认 Eager，按需编译<br/>• 同一个带 if 的函数：PyTorch 与 JAX<br/>• 优势与成本"]
        C4["<b>架构演进（第四章）</b><br/>• 五个阶段，各留下了今天的哪些组件"]
        C2 -- "定位清楚了，和别的框架比较" --> C3
        C3 -- "这种取舍是怎样一步步形成的" --> C4
    end
    subgraph MAPS["三张地图（第五至七章）"]
        direction TB
        C5["<b>第一张地图：静态视角（第五章）</b><br/>• 五个职责层：从编程接口到计算内核<br/>• 每一层为 torch.add 提供了什么"]
        C6["<b>第二张地图：动态视角（第六章）</b><br/>• 一次 torch.add 的七步，每一步手里有什么<br/>• 几组容易混淆的概念"]
        C7["<b>第三张地图：代码视角（第七章）</b><br/>• torch/、torch/csrc/、aten/、c10/ 四层<br/>• 组件、源码位置与系列篇章的对照"]
        C5 -- "这些层在一次调用里怎样协作" --> C6
        C6 -- "调用经过的组件在源码哪里" --> C7
    end
    C8["<b>四个边界（第八章）</b><br/>• Python 与 C++<br/>• 通用抽象与后端实现<br/>• 灵活性与可分析性<br/>• 可移植性与性能特化"]
    C4 -- "今天的系统由哪些层组成" --> C5
    C7 -- "三张地图上反复出现的分界" --> C8
    classDef outside fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef maps fill:#fde7c8,stroke:#c98a00,color:#222
    classDef bound fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2,C3,C4 outside
    class C5,C6,C7 maps
    class C8 bound
```

**说明**：

- **PyTorch 是什么**：一套以 Tensor 为中心的计算框架，由七个部分组成；它不只是 Python API，也不等于 CUDA（[第二章](#二pytorch-到底是什么)）。
- **与其他框架的取舍**：PyTorch 默认 Eager 执行（执行到哪一行就算哪一行）、按需用 `torch.compile` 编译，换来直接的 Python 编程与调试体验，代价是逐个算子的调用开销，以及编译的约束和耗时（[第三章](#三pytorch-与其他深度学习框架)）。
- **架构演进**：从动态图、生产化、C++ 运行时与分布式，到编译执行和大模型运行时，五个阶段解释了今天各组件的由来（[第四章](#四pytorch-的架构演进)）。
- **静态视角**：按职责把 PyTorch 分成五层，看每一层为 `torch.add(x, y)` 提供了什么（[第五章](#五第一张地图静态视角pytorch-的逻辑分层)）。
- **动态视角**：跟着这一次调用走七步，每一步都写出手里的对象和值（[第六章](#六第二张地图动态视角一次算子调用发生了什么)）。
- **代码视角**：同一批组件在源码仓库里分属 `torch/`、`torch/csrc/`、`aten/`、`c10/` 四层，并对照到系列后面的各篇（[第七章](#七第三张地图代码视角源码目录与库的分层)）。
- **四个边界**：读源码和做取舍时反复遇到的四条分界，每条配一个例子（[第八章](#八pytorch-工程中最重要的几个边界)）。

### 1. 先跑一遍：`torch.add` 的输入和输出

不需要显卡，在 CPU 上就能运行：

```python title='两个 Tensor 相加，再求一次梯度'
import torch

x = torch.tensor([1., 2., 3.], requires_grad=True)
y = torch.tensor([10., 20., 30.], requires_grad=True)

# !ref run-add
z = torch.add(x, y)
print(z)

# !ref run-backward
z.sum().backward()
print(x.grad, y.grad)
```

```text title='输出'
tensor([11., 22., 33.], grad_fn=<AddBackward0>)
tensor([1., 1., 1.]) tensor([1., 1., 1.])
```

- [`torch.add(x, y)`](#run-add) 逐个元素相加：1 + 10 = 11，2 + 20 = 22，3 + 30 = 33。结果里除了三个数，还多了一个 `grad_fn=<AddBackward0>`，它记着「`z` 是由加法算出来的」。
- [`z.sum().backward()`](#run-backward) 先把 `z` 加成一个数 66，再倒着求梯度。**梯度**回答的是「这个输入增加一点，最后的结果增加多少」：`x` 的第一个数加 0.1，66 就变成 66.1，也是加 0.1，所以梯度是 1，其余五个数同理。沿着计算过程倒着求出所有梯度，叫**反向传播**。

这一小段代码已经用到了后面反复出现的几个词：

| 名词 | 是什么 | 在这段代码里 |
|---|---|---|
| Tensor（张量） | 多维数组，另外带着形状、元素类型（dtype）、所在设备等信息 | `x`、`y`、`z`，形状都是 `(3,)`，类型 `float32`，都在 CPU 上 |
| 算子（Operator） | 对 Tensor 的一种运算，有固定的名字和参数约定 | 加法 `add`、求和 `sum` |
| 后端（Backend） | 针对一种设备的一整套实现 | CPU 后端；NVIDIA GPU 上是 CUDA 后端 |
| Kernel | 一个算子在某个后端上真正做计算的代码 | CPU 上逐个元素相加的那段 C++ 循环 |
| Autograd | PyTorch 的自动求导系统：前向计算时记下每一步，`backward()` 时倒着求梯度 | 记下 `AddBackward0`，算出 `x.grad`、`y.grad` |

Table: 读本文要先认识的五个词

### 2. 这一行穿过的组件与源码位置

下图把本文要讲的组件画在一条调用链上：实线是 Eager 模式下每个算子调用都要走的路径，虚线是 `torch.compile` 提供的另一条路径；每个框的最后一行是它在源码仓库里的位置。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：一行 torch.add(x, y) 穿过的 PyTorch 组件与源码位置
flowchart TB
    USER["<b>用户代码与编程抽象（第二、五章）</b><br/>• Tensor、nn.Module、Autograd 接口、Optimizer<br/>• 源码：torch/"]
    BIND["<b>Python Binding（第六章）</b><br/>• torch._C 扩展模块：参数解析、重载匹配、取出 C++ Tensor 句柄<br/>• 源码：torch/csrc/"]
    DISP["<b>Dispatcher 与算子表（第六章）</b><br/>• 按 DispatchKeySet 在 aten::add.Tensor 的条目里选处理者<br/>• 源码：aten/src/ATen/core/dispatch/"]
    AG["<b>Autograd 包装 Kernel（第六章）</b><br/>• 准备反向节点，Redispatch，返回后给输出挂 grad_fn<br/>• 源码：torch/csrc/autograd/"]
    KERN["<b>后端 Kernel（第五、六章）</b><br/>• CPU / CUDA / Meta 各注册一份实现<br/>• 源码：aten/src/ATen/native/"]
    BASE["<b>Tensor 的实体与设备支撑（第七章）</b><br/>• TensorImpl、StorageImpl、Allocator、Stream<br/>• 源码：c10/"]
    HW["<b>底层库与硬件（第五章）</b><br/>• cuBLAS / cuDNN<br/>• CUDA Runtime<br/>• CPU / GPU"]
    COMP["<b>编译栈（第三、五、八章）</b><br/>• TorchDynamo → FX Graph → AOTAutograd → TorchInductor<br/>• 源码：torch/_dynamo/ 等"]

    USER -- "Eager：每个算子调用走一遍" --> BIND
    BIND -- "调用 ATen C++ API" --> DISP
    DISP -- "第一次查表" --> AG
    AG -- "第二次查表（仍经 Dispatcher）" --> KERN
    KERN -- "构造输出 Tensor、分配内存" --> BASE
    KERN -- "提交计算" --> HW
    USER -. "torch.compile：捕获一段计算" .-> COMP
    COMP -. "生成融合 Kernel，替代其中的逐算子分发" .-> HW

    classDef api fill:#e0f2fe,stroke:#0369a1;
    classDef dispatch fill:#fef3c7,stroke:#b45309;
    classDef autograd fill:#f3e8ff,stroke:#7e22ce;
    classDef compute fill:#dcfce7,stroke:#15803d;
    class USER,BIND api;
    class DISP,COMP dispatch;
    class AG autograd;
    class KERN,BASE,HW compute;
```

- **用户代码与编程抽象**：Tensor、`nn.Module`、Autograd 接口和 Optimizer 是用户写模型与训练循环时用到的对象，都是 `torch/` 下的 Python 代码或由它导出；这一层不做数值计算。
- **Python Binding**：`torch._C` 是一个 C++ 写成的 Python 扩展模块，`import torch` 时加载。每个算子在其中有一个生成的绑定函数，把 Python 参数转成 C++ 参数后调用 ATen；Tensor 的数据不在这里复制。
- **Dispatcher 与算子表**：每个算子在表里有一个条目，条目下按 DispatchKey 挂着它的各个处理者，库加载时注册。每次调用时，Dispatcher 用输入 Tensor 的分发键和线程局部状态算出 DispatchKeySet，取优先级最高的那个处理者。
- **Autograd 包装 Kernel**：注册在 Autograd 键上的处理者，代码在 `torch/csrc/autograd/`，却挂在 ATen 的表上。它不做加法，只负责记录求导关系，然后让 Dispatcher 再查一次表，找到真正计算的后端。
- **后端 Kernel**：同一个算子在 CPU、CUDA、Meta 等键上各有一份实现，「同一行代码能在不同设备上运行」靠的是这一步的选择，而不是 Python 层的分支。
- **Tensor 的实体与设备支撑**：Python 里的 Tensor 对象是句柄，形状、步幅、dtype、设备等元数据在 `c10/` 的 `TensorImpl` 里，数据在 `StorageImpl` 指向的内存里，内存由 Allocator 分配；CUDA 上的计算提交到 Stream，调用返回时 GPU 不一定已经算完。
- **编译栈**：`torch.compile` 第一次调用被包住的函数时，把其中能捕获的一段计算变成 FX Graph（一张列出运算和先后依赖的图），优化后生成融合 Kernel；这段计算之后不再逐算子走左边的链路。捕获不了的部分仍然走 Eager。

图里的名词先有个印象即可，第五到第八章会逐个讲到。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | PyTorch 到底是什么？ | 是什么、由哪些部分组成、不是什么 |
| 三 | PyTorch 与其他深度学习框架 | 默认 Eager、按需编译的取舍；带 `if` 的函数在 PyTorch 与 JAX 里各怎样运行 |
| 四 | PyTorch 的架构演进 | 从动态图到编译执行的五个阶段，各留下了什么 |
| 五 | 第一张地图：静态视角 | 五个职责层，各为 `torch.add(x, y)` 提供了什么 |
| 六 | 第二张地图：动态视角 | 一次 `torch.add(x, y)` 的七步与每一步的值；容易混淆的概念 |
| 七 | 第三张地图：代码视角 | 源码目录与库的四层分层、与系列篇章的对照 |
| 八 | PyTorch 工程中最重要的几个边界 | Python/C++、通用/后端、灵活/可分析、可移植/特化 |
| 九 | 本文小结 | 一个定位、三张地图、四个边界 |
| 十 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、PyTorch 到底是什么？

### 1. PyTorch 是什么？

PyTorch 是一个面向 Tensor 计算和深度学习的开源计算框架。

从用户角度看，它提供了表达模型、执行张量运算、自动计算梯度和更新参数的编程接口；从实现角度看，它包含 Python 层逻辑、C++ 运行时、算子库、自动求导系统、算子分发机制以及不同设备的后端支持。

用户主要通过 Python 使用它，但 Python 层并不只是一层薄薄的包装：模型组织、训练流程和编译器的主体都是 Python 代码；C++ 运行时、算子实现和设备后端则承担 Tensor 管理、算子分发与具体计算。

### 2. PyTorch 的基本组成

| 职责范围 | 代表组件 | 主要解决的问题 |
| :--- | :--- | :--- |
| 数据与模型表达 | Tensor、`nn.Module` | 如何表示数据、组织模型、管理参数和状态 |
| 自动求导与参数更新 | Autograd、Optimizer | 如何计算梯度，以及如何根据梯度更新参数 |
| 算子接口与运行时 | Operator Schema、Dispatcher、ATen | 如何定义算子、提供运算接口并选择实现 |
| 设备执行 | 设备后端、底层计算库、Kernel | 如何在具体设备上完成计算 |
| 编译优化 | `torch.compile` 及相关编译组件 | 如何捕获、变换和优化计算 |
| 分布式协作 | `torch.distributed` 及相关组件 | 如何让多个进程和设备协同工作 |
| 自定义扩展 | 自定义算子、C++/CUDA 扩展、后端接入机制 | 如何扩展算子与硬件支持 |

Table: PyTorch 的职责范围与代表组件

`z = torch.add(x, y)` 用到了前四行：`x`、`y`、`z` 是数据，`grad_fn` 是自动求导留下的记录，Dispatcher 选出了 CPU 的实现，CPU Kernel 算出 `[11, 22, 33]`。后三行是在这条路径上加东西：编译把几个算子合成一个，分布式让几张卡各算一份再汇总，扩展让自己写的算子和新硬件走同一条路径。

**一次 Python 调用、一个算子和一次 Kernel 执行，并不总是一一对应。** 本例是一对一对一；有的算子会调用好几个别的算子，编译则可能把几个算子合成一个 Kernel。

### 3. PyTorch 不是什么？

- **不只是 Python API。** `torch.add(x, y)` 在 Python 里只有一行，加法却是 C++ 代码做的。只读 `torch/` 目录下的 Python 文件，找不到做加法的那段循环。
- **不等于 CUDA。** 上一章的例子全程在 CPU 上运行，没有用到 CUDA。CUDA 是 NVIDIA GPU 的编程平台，PyTorch 把它当作若干后端中的一个，此外还支持 CPU、AMD GPU（ROCm）、Apple GPU（MPS）、Intel GPU（XPU）等。
- **不只是神经网络层的集合。** 例子里没有 `nn.Linear`，也没有任何模型，照样能算、能求导。`nn.Module` 建立在 Tensor 和 Autograd 之上，负责组织参数和计算逻辑。

> [!NOTE] AMD GPU 上的设备名也叫 cuda
> 后端名称和 PyTorch 的设备类型名不是严格一一对应的。ROCm 版本的 PyTorch 沿用 `torch.cuda` 接口和 `"cuda"` 设备标识，所以在 AMD GPU 上写的也是 `x.to("cuda")`。

## 三、PyTorch 与其他深度学习框架

框架之间的主要差别是：默认怎样执行、对 Python 程序有什么约束、怎样把计算交给编译器。先认识两种执行方式：

- **Eager 执行**：Python 执行到哪一行，那一行的算子就立即发起。`z = x + y` 这一行执行完，`z` 就存在了，可以马上 `print`。
- **编译执行**：先把一段计算整体记录成一张图，优化之后再运行。编译器同时看得到前后几个算子，才有机会把它们合并。

| 框架 | 主要编程抽象 | 典型执行方式 | 理解时的关键区别 |
| :--- | :--- | :--- | :--- |
| PyTorch | Tensor、`nn.Module` 与 Python 程序 | 默认 Eager，可通过 `torch.compile` 编译选定计算区域 | 保留直接的 Python 编程体验，并将编译能力接入现有模型代码 |
| TensorFlow | Tensor、`tf.keras` 层与模型、`tf.function` | Eager 与函数图执行并存，也可结合 XLA 编译 | 通过 `tf.function` 等机制连接直接执行与图执行 |
| JAX | 数组运算、函数与程序变换 | 支持直接执行，通过 `jit` 等变换组织编译执行 | 强调可组合的程序变换，变换中的状态和副作用需要遵循相应约束 |

Table: 主流深度学习框架的编程模型与执行方式

三个框架都同时具备两种方式，表里概括的是设计取向，不是性能或生态排名。

### 1. 同一个带 `if` 的函数：PyTorch 与 JAX

差别在遇到 Python 控制流时最明显。给例子加一个判断：和大于 0 就乘 2，否则减 1。

<div class="code-tabs" data-labels="PyTorch|JAX" markdown="1">

```python title='PyTorch：if 直接写，编译与否都能运行'
import torch

def f(x, y):
    z = x + y
    if z.sum() > 0:      # 66 > 0，走这一支
        return z * 2
    return z - 1

x = torch.tensor([1., 2., 3.])
y = torch.tensor([10., 20., 30.])
print(f(x, y))           # tensor([22., 44., 66.])

g = torch.compile(f)     # 也接受这个函数：在 if 处切开，分段编译
```

```python title='JAX：直接执行可以，jit 之后 if 要换写法'
import jax
import jax.numpy as jnp

def f(x, y):
    z = x + y
    if z.sum() > 0:
        return z * 2
    return z - 1

x = jnp.array([1., 2., 3.])
y = jnp.array([10., 20., 30.])
print(f(x, y))           # [22. 44. 66.]
# jax.jit(f)(x, y)       # 抛出 TracerBoolConversionError

@jax.jit
def g(x, y):
    z = x + y
    return jax.lax.cond(z.sum() > 0, lambda z: z * 2, lambda z: z - 1, z)

print(g(x, y))           # [22. 44. 66.]
```

</div>

不编译时，两边都是执行到 `if` 时 `z.sum()` 已经算出 66，判断 66 > 0，得到 `[22, 44, 66]`。编译时就分开了：

- **`jax.jit`** 先用没有具体数值的占位对象把函数走一遍，记录出一张图。走到 `if` 时只知道 `z.sum()` 是一个浮点数，不知道它是 66，判断不了真假，于是报错。要用 `jax.lax.cond` 把两个分支都交给编译器。
- **`torch.compile`** 遇到同样的问题时退一步：`if` 之前的部分编成一段，判断交回给 Python，两个分支各自再编成一段。程序不用改，代价是编译器看不到一张完整的图。这就是 **graph break**，[第八章](#3-灵活性与可分析性的边界)再细看。

JAX 的结果在 0.4.38 版上运行得到。

### 2. 默认 Eager、按需编译的优势与成本

| 执行方式 | 优势 | 成本 |
| :--- | :--- | :--- |
| Eager 执行（默认） | Python 的 `if`、`for` 直接参与计算<br/>中间结果随时可以 `print` 或用调试器查看<br/>改模型就是改 Python 代码 | 每个算子都要付一次 Python 调用和分发的开销<br/>一次只看得到一个算子，不能跨算子优化<br/>小而多的 GPU Kernel，启动开销占比高 |
| 编译执行（`torch.compile`） | 几个算子可以合成一个 Kernel<br/>少写、少读中间结果<br/>少付逐算子的调用开销 | 编译要花时间，短任务可能收不回来<br/>输入的形状、类型变了，可能要重新编译<br/>依赖数值的分支和不支持的操作会造成 graph break |

Table: Eager 与编译执行的优势与成本

两者不是二选一：同一个程序可以只编译其中一部分，其余部分继续 Eager 执行。求导也与两者都能配合，Eager 和编译后的代码都可以调用 `backward()`。

## 四、PyTorch 的架构演进

下面的五个阶段是为了理解今天各组件的由来而做的归纳，不是 PyTorch 官方的分期；很多能力跨越多个版本才成熟。

| 阶段 | 代表版本与时间 | 主要变化 | 对今天架构的影响 |
| :--- | :--- | :--- | :--- |
| 动态图与研究友好 | 0.1.x，2016 年 9 月起公开 alpha，2017 年初持续迭代 | 以 Python 为中心的 Tensor、动态图和自动求导体验 | 奠定默认 Eager 的编程模型 |
| API 稳定与生产化 | 0.4，2018 年；1.0，2018 年 12 月 | Tensor/Variable 接口整合，API 逐步稳定，TorchScript 和生产能力逐步引入 | 从研究工具走向通用深度学习平台 |
| C++ 运行时与分布式成熟 | 1.x，2019—2022 年 | ATen、C++ Tensor API、Dispatcher、分布式训练和自定义扩展持续完善 | 持续完善 Python API 之下的运行时与算子系统 |
| 图表示与编译基础设施 | 1.8—1.13，2021—2022 年 | FX、functorch，以及 TorchDynamo、AOTAutograd、TorchInductor 等相关项目逐步发展 | 为 Eager 程序提供图捕获、变换和优化路径 |
| 编译执行与大模型运行时 | 2.0，2023 年 3 月 15 日及之后 | `torch.compile` 成为主要编译入口，动态 Shape、分布式和 Transformer 优化持续增强 | 保留 Eager 开发方式，同时提供编译优化能力 |

Table: PyTorch 架构演进阶段

### 1. 阶段一：动态图与研究友好

留下的是**默认 Eager** 和**边执行边建图**。`z = torch.add(x, y)` 执行完就能看到 `[11, 22, 33]`，同时多了一个 `AddBackward0` 节点；下一行再做一次运算，就再多一个节点。这张反向用的图随着程序的执行长出来，所以叫动态图，Python 的 `if`、`for` 走到哪里，图就建到哪里。

### 2. 阶段二：API 稳定与生产化

留下的是**一个 Tensor 同时管数据和求导**。0.4 之前，要求导的 Tensor 得先包一层：`x = Variable(torch.FloatTensor([1, 2, 3]), requires_grad=True)`。0.4 把 Variable 并进 Tensor，才有了今天的 `torch.tensor([1., 2., 3.], requires_grad=True)`。

1.0 又引入 TorchScript，把模型转成能脱离 Python 运行的程序，用于部署。它只支持 Python 的一个子集，模型常常要改写才能转换。怎样编译和部署而不改写模型，成了后面两个阶段的题目；今天承担这件事的是 `torch.compile` 和 `torch.export`。

### 3. 阶段三：C++ 运行时、算子系统与分布式成熟

留下的是 **Python 之下的那一套运行时**：C++ 的算子库 ATen、选择实现的 Dispatcher、CPU 和 CUDA 的 Kernel，以及多进程、多卡通信和自定义算子的接口。`torch.add(x, y)` 离开 Python 之后走的路，基本都是在这一阶段定型的。

用户接口、分发和设备实现从此分开：给 `add` 增加一种硬件的实现，不需要改 `torch.add` 这个接口，也不需要改用它的模型。

### 4. 阶段四：从动态图走向编译执行

留下的是**今天编译栈的各个零件**。Eager 一次只看得到一个算子：计算 `(x + y) * 2` 时，做加法的 Kernel 不知道后面还有一个乘法。要合并它们，得先有一张同时包含两者的图：

- **FX**：图的表示和改写工具；
- **TorchDynamo**：从 Python 字节码里把计算捕获成图；
- **AOTAutograd**：为这张图提前生成反向图；
- **TorchInductor**：优化图并生成代码，GPU 上生成的是用 **Triton**（一种用 Python 写 GPU Kernel 的语言）写的 Kernel；
- **functorch**：可组合的函数变换，如自动向量化，后来并入 `torch.func`。

这些项目的成熟时间并不一致，也不是在某个版本里一次性交付的。

### 5. 阶段五：编译执行与大模型运行时

留下的是**统一的入口 `torch.compile`**：2.0 把上一阶段的零件串成一条路径，用户只加一行 `torch.compile(model)`，不用改写模型；捕获不了的地方退回 Eager。

大模型同时推动了另一批组件：把参数、梯度和优化器状态分到多张卡上（FSDP、DTensor），不分配数据就能推导形状的 Meta Tensor 与 Fake Tensor，分片保存的 checkpoint。它们和编译栈一样，都建立在阶段三的算子系统上。

## 五、第一张地图：静态视角——PyTorch 的逻辑分层

按职责可以把 PyTorch 分为五层。除了第 ② 层，每一层都为 `z = torch.add(x, y)` 提供了一样东西：

| 层 | 核心组件 | 回答的问题 | 在 `z = torch.add(x, y)` 里 |
| :--- | :--- | :--- | :--- |
| ① 编程接口与应用表达 | Tensor、Autograd 接口、`nn.Module`、Optimizer、DataLoader、`state_dict` | 用户用什么抽象表达计算、管理状态 | `torch.add` 这个函数，`x`、`y`、`z` 三个 Tensor 对象 |
| ② 图表示与编译 | TorchDynamo、FX Graph、AOTAutograd、TorchInductor | 一段计算怎样被捕获、变换和优化 | 没有用到；包上 `torch.compile` 才用到 |
| ③ 算子与分发运行时 | Operator Schema、Dispatcher、ATen 算子体系、Autograd 包装 | 算子的约定是什么，由谁来处理 | 算子 `aten::add.Tensor`，以及它名下按设备登记的各个实现 |
| ④ 设备与通信支撑 | 内存分配器、Stream / Event、<span class="inline-tip" data-tip="host to device / device to host，主机内存到显存 / 显存回主机内存的拷贝">H2D / D2H</span> 数据迁移、进程组与通信后端（NCCL / Gloo） | 内存、设备和跨设备通信怎样管理 | 为 `z` 分配 3 × 4 = 12 字节内存 |
| ⑤ 计算内核与底层库 | 原生 CPU / CUDA Kernel、编译生成的 Kernel、cuBLAS / cuDNN 等计算库 | 数值由哪段代码算出来 | CPU 的加法 Kernel 算出 `[11, 22, 33]` |

Table: PyTorch 的五个职责层，以及每一层为 torch.add(x, y) 提供了什么

「层」在这里是按职责归类，不是调用顺序，也不对应源码目录：一次调用不会依次穿过五层（本例就没有经过第 ② 层），一个子系统也可以跨几层。调用顺序是[第六章](#六第二张地图动态视角一次算子调用发生了什么)的内容，源码目录是[第七章](#七第三张地图代码视角源码目录与库的分层)的内容。用户自己的模型和训练代码在这五层之上，操作系统、驱动和硬件在这五层之下，都不属于框架本身。

### 1. 第一层：编程接口与应用表达

> 用户通过哪些接口表达数据、模型、求导、参数更新和数据加载？[^q4]

| 接口 | 用来表达什么 | 展开篇 |
|---|---|---|
| Tensor 及其运算 | 数据，以及对数据做的计算 | [《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html) |
| `requires_grad`、`backward()` | 对谁求梯度、什么时候求 | [《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html) |
| `nn.Module` | 把一组参数和用到它们的计算装进一个对象 | [《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html) |
| Dataset、DataLoader | 怎样读样本、怎样拼成一批 | [《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html) |
| Optimizer、`state_dict()`、`torch.save()` | 怎样按梯度更新参数，怎样保存和恢复 | [《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html) |

Table: 第一层的编程接口与展开它们的文章

**求梯度和更新参数是两件事**，分别由 Autograd 和 Optimizer 负责。把例子里的 `x`、`y` 当成要训练的参数，让 `x + y` 的总和变小，做一步更新：

```python title='一步训练：backward 只求梯度，optimizer.step 才改参数'
x = torch.tensor([1., 2., 3.], requires_grad=True)
y = torch.tensor([10., 20., 30.], requires_grad=True)
optimizer = torch.optim.SGD([x, y], lr=0.1)

loss = torch.add(x, y).sum()
# !ref train-backward
loss.backward()
# !ref train-step
optimizer.step()
```

- `loss` 是 66。[`loss.backward()`](#train-backward) 之后，`x.grad` 是 `[1, 1, 1]`，`x` 仍然是 `[1, 2, 3]`。
- [`optimizer.step()`](#train-step) 按「参数 − 学习率 × 梯度」更新：`x` 的第一个数是 1 − 0.1 × 1 = 0.9。`x` 变成 `[0.9, 1.9, 2.9]`，`y` 变成 `[9.9, 19.9, 29.9]`，再算一次总和是 65.4，比 66 小了 0.6。

这一层只有 Autograd 的**接口**。前向时怎样记录、反向时怎样执行，是框架内部的事：前向的记录由第三层的 Autograd 包装完成。

### 2. 第二层：图表示与编译

> 框架通过哪些组件理解和优化一段计算，而不只是逐个处理算子？[^q5]

只有一个加法时没有可合并的东西，所以给例子再加一个乘法：`w = (x + y) * 2`。

![计算 (x + y) * 2 的两种方式：Eager 用两个 Kernel，加法把中间结果 11、22、33 写进内存，乘法再读出来得到 22、44、66；融合成一个 Kernel 后，每个元素一次算完，不写中间结果](/img/in-post/pytorch-overall-introduction-eager-vs-fused.svg)

**说明**：

- **Eager**：两个算子，两个 Kernel。加法把 `[11, 22, 33]` 写进一块新内存，乘法再把它读出来。读 `x`、`y`，写中间结果，读中间结果，写 `w`，一共 5 × 3 = 15 个元素。
- **融合之后**：一个 Kernel。跟着橙色的数看，2 和 20 读进来，(2 + 20) × 2 = 44 一次写出，中间的 22 只在寄存器里待了一下。读 `x`、`y`，写 `w`，一共 3 × 3 = 9 个元素。

把几个算子合成一个 Kernel 叫**融合**（fusion）。要做到这一点，得先知道加法后面跟着乘法，也就是要有图。`torch.compile` 里有四个组件分工完成这件事：

| 组件 | 主要职责 |
| :--- | :--- |
| TorchDynamo | 读 Python 字节码，把能识别的计算捕获成图；同时记下这张图在什么条件下有效（Guard，如「`x` 的形状是 `(3,)`」） |
| FX | 图的数据结构，也可以脱离 `torch.compile` 单独用来分析和改写程序 |
| AOTAutograd | 需要梯度时，提前把反向的计算也生成一张图 |
| TorchInductor | 决定哪些算子融合，生成代码：GPU 上主要是 Triton，CPU 上是 C++ |

Table: 图表示与编译组件的职责

编译是可选的。不调用 `torch.compile`，程序就完全不经过这一层；调用了，生成的代码仍然要用第四层分配内存，遇到矩阵乘法这类运算也仍然会调用已有的计算库。没有 Python 环境的部署另有一条路径：`torch.export` 导出整张图，AOTInductor 把它编译成 C++ 程序能加载的共享库。这些都在[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)里展开。

### 3. 第三层：算子与分发运行时

> 算子如何形成统一的接口契约，又如何关联到适合当前输入与上下文的处理者？[^q6]

| 组成部分 | 主要职责 | 在本例里 |
| :--- | :--- | :--- |
| Operator Schema | 算子的约定：名字、参数、返回值，以及会不会修改输入 | `aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor` |
| 注册 | 各个实现在加载 PyTorch 时登记到算子名下 | CPU、CUDA、Meta 等各登记一个，Autograd 也登记一个 |
| Dispatcher | 每次调用时，从登记过的实现里选一个 | 先选 Autograd 的，再选 CPU 的 |
| ATen | C++ 的 Tensor 与算子库，既提供 `at::add` 这样的入口，也包含大量实现 | `at::add` 和 CPU 的加法代码 |

Table: 算子与分发运行时的组成

**同一个算子能在不同设备上运行，靠的是这一层把「约定」和「实现」分开**：约定只有一份，实现按设备各登记一份，调用时按输入 Tensor 所在的设备去选。用户写的始终是 `torch.add(x, y)`，`x`、`y` 换到 GPU 上，选出来的实现就跟着换。

登记的实现不一定做数值计算。Autograd 登记的那个只负责求导记录；Meta 登记的那个只推导结果的形状和类型（**Meta** 是一种特殊设备，上面的 Tensor 只有形状和类型，没有数据）。[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)展开这一层。

### 4. 第四层：设备与通信支撑

> Tensor 存储、设备任务和跨进程通信，依靠哪些基础设施得到管理？[^q7]

| 设施 | 做什么 | 用例子说明 |
|---|---|---|
| 内存分配器（Allocator） | 为 Tensor 和临时空间分配、缓存、释放内存 | 为 `z` 分配 12 字节；在 GPU 上，释放的显存先留着给下一个 Tensor 用 |
| Stream | GPU 上的任务队列，同一个 Stream 里的任务按提交顺序执行 | `x`、`y` 在 GPU 上时，加法 Kernel 排进当前 Stream |
| Event | Stream 上的标记，用来等待或计时 | 另一个 Stream 要用 `z`，先等加法之后的那个 Event |
| 进程组与通信后端 | 多个进程之间交换 Tensor，GPU 上用 NCCL，CPU 上用 Gloo | 两张卡各算出 `x.grad` 为 `[1, 1, 1]` 和 `[3, 3, 3]`，求平均后都变成 `[2, 2, 2]` |

Table: 设备与通信支撑的主要设施

第三层决定**谁来算**，第四层提供计算要用的**内存、队列和通信**。显存和 Stream 在[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)里展开，多卡通信在[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)和[《分布式 PyTorch（下）》](/pytorch-distributed-tp-pp-cp-and-ep.html)里展开。

### 5. 第五层：计算内核与底层库

> 张量运算最终由哪些计算代码完成？[^q8]

| 运算 | 常见的实现 |
| :--- | :--- |
| 逐元素加法，如本例 | PyTorch 自己的逐元素 Kernel，CPU 和 CUDA 各一份 |
| 矩阵乘法 | GPU 上调用 cuBLAS，CPU 上调用 MKL、OpenBLAS 等 |
| 卷积 | GPU 上调用 cuDNN，CPU 上调用 oneDNN，或用原生实现 |
| `(x + y) * 2` 经过编译 | TorchInductor 生成的融合 Kernel |

Table: 几类运算常见的 Kernel 实现

这些对应关系不是固定的，还取决于设备、数据类型、形状和编译设置。cuBLAS、cuDNN 由 NVIDIA 提供，PyTorch 调用它们，但不实现它们。怎样自己写一个 Kernel 接进来，见[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)。

## 六、第二张地图：动态视角——一次算子调用发生了什么？

上一章说明了系统由哪些部分组成，这一章看它们怎样配合完成一次 `z = torch.add(x, y)`。条件与[「先跑一遍」](#1-先跑一遍torchadd-的输入和输出)相同：Eager 模式，`x = [1, 2, 3]`、`y = [10, 20, 30]`，都在 CPU 上，都要求梯度。换成 CUDA 时哪里不同，在第六步说明。

先看通用的路径，换一个算子、换一种设备，大体都是这个形状：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一次 torch.add(x, y) 的通用路径：统一的接口、中间的分发、按设备分开的实现
flowchart TB
    subgraph UP["统一的上层：与设备无关的调用接口"]
        direction TB
        A["<b>① Python API</b><br/>• torch.add<br/>• x + y<br/>• x.add(y)"]
        B["<b>② Python Binding</b><br/>• 参数解析<br/>• 重载匹配<br/>• Tensor 句柄转换"]
        C["<b>③ ATen 算子接口</b><br/>aten::add.Tensor"]
        S["<b>Operator Schema</b><br/>参数、返回类型与默认值等调用契约"]

        A --> B --> C
        S -.->|定义调用契约| C
    end

    subgraph MID["中间：分发逻辑"]
        direction TB
        K["Tensor 分发键"]
        T["线程局部分发状态"]
        D["<b>④⑤ Dispatcher</b><br/>• 第一次查表：Autograd 包装<br/>• 第二次查表：后端实现"]

        K --> D
        T --> D
    end

    subgraph LOW["设备相关的下层：后端实现与计算"]
        direction TB
        CPU["CPU 后端实现"]
        CUDA["CUDA 后端实现"]
        META["Meta / 其他后端实现"]

        CK["<b>⑥ CPU Kernel</b><br/>原生实现或底层计算库"]
        GK["<b>⑥ CUDA Kernel</b><br/>原生实现或底层计算库"]
        MK["<b>⑥ Meta：推导输出元数据</b><br/>不执行实际数据计算"]

        CPU --> CK
        CUDA --> GK
        META --> MK
    end

    C --> D
    D ==>|本例：CPU| CPU
    D -->|x、y 在 GPU 上| CUDA
    D -->|其他路径| META

    classDef api fill:#e0f2fe,stroke:#0369a1;
    classDef contract fill:#f1f5f9,stroke:#64748b;
    classDef dispatch fill:#fef3c7,stroke:#b45309;
    classDef compute fill:#dcfce7,stroke:#15803d;

    class A,B,C api;
    class S,K,T contract;
    class D dispatch;
    class CPU,CUDA,META,CK,GK,MK compute;
```

**说明**：

- 粗箭头是本例走的路径。最后的第 ⑦ 步是沿原路返回，图上没有画。
- 换一种设备，只有下层换了，上层和中间都不变。

把本例的值放进去，每一步手里有什么：

![z = torch.add(x, y) 的七步：Python 句柄、Binding 解析出 self、other、alpha，at::add 选定 aten::add.Tensor，第一次查表命中 AutogradCPU 并建立 AddBackward0，第二次查表命中 CPU，Kernel 逐元素算出 11、22、33，返回带 grad_fn 的 z](/img/in-post/pytorch-overall-introduction-seven-steps.svg)

**说明**：

- 跟着橙色的数走一遍：`x` 的第 2 个数 2 和 `y` 的第 2 个数 20，从第 ① 步到第 ⑤ 步都没有动过，也没有被复制，传递的只是指向它们的句柄；到第 ⑥ 步才被读出来，算 2 + 20 = 22，写进 `z` 的内存。
- 前五步没有算任何一个数，只是定下由谁来算、记下求导关系；真正的加法只在第 ⑥ 步。

### 1. 第一步：Python API

```python title='同一个加法的三种写法'
z = torch.add(x, y)
z = x + y
z = x.add(y)
```

三种写法最后调用的是同一个算子。这时手里有两个 Python 对象 `x`、`y`。它们是**句柄**：对象本身很小，只指向 C++ 里的 Tensor，三个 `float32` 的数存在 C++ 那一侧管理的内存里。

`torch.add` 也不是 Python 函数，`print(torch.add)` 显示 `<built-in method add …>`：它是 C++ 写成、注册给 Python 的函数，所以这一行一执行就进入了下一步。

### 2. 第二步：Python Binding

**Python Binding** 是连接两种语言的那层 C++ 代码，做三件事：

1. **解析参数**：认出第一个参数是 `self`（即 `x`），第二个是 `other`（即 `y`），没有传的 `alpha` 取默认值 1。
2. **匹配重载**：同名的加法有几个版本，如返回新 Tensor 的、把结果写进指定 Tensor 的（`out=`），按参数选出一个。这里选中 `add.Tensor`。
3. **转换对象**：从 Python 对象里取出它指向的 C++ Tensor。

数据没有复制。`x` 在 GPU 上时也一样，不会先把数据搬回 CPU。

### 3. 第三步：ATen 算子接口与 Schema

Binding 接着调用 C++ 函数 `at::add(self, other, alpha)`。它对应的算子全名是 `aten::add.Tensor`：`aten` 是 PyTorch 自带算子的命名空间，`add` 是算子名，`Tensor` 是重载名。

算子的约定写成一行 **Schema**：

```text title='aten::add.Tensor 的 Schema'
aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
```

- 接受两个 Tensor；
- `*` 之后的 `alpha` 只能用关键字传入，默认值为 1；
- 返回一个 Tensor，值是 $$\text{self} + \alpha \times \text{other}$$。

本例 $$\alpha = 1$$，第一个数是 1 + 1 × 10 = 11。写成 `torch.add(x, y, alpha=2)`，就是 1 + 2 × 10 = 21。

Schema 是约定，不是一个执行站点。`at::add` 自己也不做加法，它拿着算子名和参数去找 Dispatcher。

### 4. 第四步：第一次查表，选中 Autograd 包装

#### 4.1 Dispatcher 查的是一张什么表

可以把 **Dispatcher** 看成在查一张表：每个算子一行，每个 **DispatchKey**（分发键）一列，格子里是一个函数。`add.Tensor` 这一行里，和本例有关的是两格：

| 算子 | AutogradCPU | CPU |
|---|---|---|
| `add.Tensor` | Autograd 包装：记录求导关系，自己不做加法 | CPU 的加法实现 |

Table: 算子表里 add.Tensor 一行中，本例用到的两格

查哪一列，由输入 Tensor 决定。每个 Tensor 都带着一组分发键，叫 **DispatchKeySet**。`x` 和 `y` 的是：

```python title='查看一个 Tensor 携带的分发键（下划线开头的内部接口，只用于观察）'
print(torch._C._dispatch_keys(x))
# DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)
```

当前线程的状态也会增减这个集合，例如 `torch.inference_mode()` 会去掉 Autograd 的键（见 4.4）。Dispatcher 在最后得到的集合里，取优先级最高、又有事可做的一个。本例有事可做的是 AutogradCPU 和 CPU，**Autograd 的优先级高于后端**，所以第一次查到的是 AutogradCPU 一格。

> [!NOTE] 另外两个键为什么没有选中
> AutocastCPU 管自动混合精度，没有打开 `torch.autocast` 时被排除在外。ADInplaceOrView 管原地修改和 view，对返回新 Tensor 的 `add` 没有事要做，直接跳过。集合怎样合并、怎样跳过，见[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)。

#### 4.2 为什么要查两次表

因为要做的是两件事，而且后一件夹在前一件中间：

1. **记录求导关系**：`backward()` 需要知道 `z` 是由哪个运算、从哪些输入算出来的；
2. **计算**：算出 `[11, 22, 33]`。

做加法的 Kernel 只管算数，不管求导，这样同一个 Kernel 在训练和推理时都能用。求导的记录就由一个包在外面的函数完成，这就是 **Autograd 包装**：先做准备，再查一次表把计算交出去，拿到结果后收尾。下图是这个过程，换成 CUDA 也一样，只是键的名字变成 AutogradCUDA 和 CUDA：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：两次查表的通用流程：先选中 Autograd 包装，再用去掉 Autograd 的键集合重新分发到后端实现
flowchart TB
    T["输入 Tensor 携带的分发键"]
    L["线程局部的分发上下文"]
    K["确定有效的 DispatchKeySet"]

    D1["<b>第一次查表</b><br/>选中 Autograd 包装"]
    A["<b>Autograd 包装：前处理</b><br/>检查梯度需求，准备反向节点"]
    R["<b>Redispatch：重新分发</b><br/>使用去掉 Autograd 的分发键集合"]
    D2["<b>第二次查表</b><br/>选中后端实现"]
    C["<b>后端实现</b><br/>• 准备输出<br/>• CPU：当场算完<br/>• CUDA：提交 Kernel 到当前 Stream"]
    H["<b>Autograd 包装：后处理</b><br/>为输出关联梯度历史"]
    O["向上层返回结果 Tensor"]

    T --> K
    L --> K
    K --> D1 --> A --> R --> D2 --> C
    C -->|"后端调用返回，CUDA 上不必等 GPU 完成"| H
    H --> O

    classDef input fill:#e0f2fe,stroke:#0369a1;
    classDef dispatch fill:#fef3c7,stroke:#b45309;
    classDef autograd fill:#f3e8ff,stroke:#7e22ce;
    classDef compute fill:#dcfce7,stroke:#15803d;

    class T,L,O input;
    class K,D1,R,D2 dispatch;
    class A,H autograd;
    class C compute;
```

#### 4.3 包装在 `add` 里记下了什么

`x`、`y` 都要求梯度，所以包装新建一个反向节点 `AddBackward0`，并记下梯度算出来以后要传给谁。这份名单叫 `next_functions`，返回之后可以看到：

```python title='z 的反向节点，以及它要把梯度传给谁'
print(z.grad_fn)
# <AddBackward0 object at 0x…>
print(z.grad_fn.next_functions)
# ((<AccumulateGrad object at 0x…>, 0), (<AccumulateGrad object at 0x…>, 0))
```

两个 `AccumulateGrad` 分别属于 `x` 和 `y`，作用是把传来的梯度累加到 `x.grad`、`y.grad`。`z.sum().backward()` 时，传到 `AddBackward0` 的梯度是 `[1, 1, 1]`；`alpha = 1` 的加法把它原样传给两边，所以 `x.grad` 和 `y.grad` 都是 `[1, 1, 1]`。反向怎样执行，见[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)。

> [!NOTE] 乘法还要保存输入，而且必须在计算之前保存
> 加法的反向用不到 `x`、`y` 的值，乘法要用：`x * y` 的结果是 `[10, 40, 90]`，`x` 的每个数增加一点，结果增加的倍数就是 `y`，所以 `x.grad` 是 `[10, 20, 30]`。包装得把 `y` 存下来，对 `y` 求梯度时同样需要 `x`。
>
> 保存必须在计算之前。原地算子 `h.mul_(y)`（`h` 是某个中间结果）会把结果写回 `h`，算完再存，反向要用的旧值已经没有了。

> [!NOTE] Java 经验参照：Autograd 包装层与 AOP 环绕通知
> Autograd 包装层的位置像 Spring AOP 的环绕通知（around advice）：包在真正的实现外面，调用前记下梯度要传给谁（需要时保存输入），放行给后端计算，返回后给结果挂上 `grad_fn`。不同点有两处。第一，AOP 的代理在创建 bean 时生成，之后对这个对象的调用都经过它；这里没有代理对象，每次算子调用都由 Dispatcher 按 DispatchKeySet 现查，`inference_mode()` 下同一个算子完全不经过这一层。第二，包装层记下的不是日志或事务状态，而是之后反向传播要执行的计算图节点。

#### 4.4 `no_grad` 和 `inference_mode` 各省了什么

推理时不需要梯度，有两种关法。同样执行 `torch.add(x, y)`，结果的值都是 `[11, 22, 33]`，差别在查表：

| 写法 | 第一次查到什么 | 查几次表 | `z.grad_fn` | 省掉了什么 |
|---|---|---:|---|---|
| 普通状态 | Autograd 包装 | 2 | `AddBackward0` | — |
| `torch.no_grad()` | Autograd 包装，它发现不用记录，直接再查一次 | 2 | `None` | 建反向节点、保存输入 |
| `torch.inference_mode()` | CPU 的加法实现 | 1 | `None` | 以上两项，再加上经过包装这一趟 |

Table: 三种状态下 torch.add(x, y) 的查表过程

### 5. 第五步：第二次查表，选中后端实现

Autograd 包装把 Autograd 从键集合里去掉，再查同一行，这叫 **Redispatch**（重新分发）。剩下有事可做的只有 CPU，于是取到 CPU 一格的函数。

**用哪种设备的实现，就是在这一步定下来的。** `x`、`y` 在 GPU 上时，它们带的键是 CUDA 和 AutogradCUDA，两次查表依次命中 AutogradCUDA 和 CUDA。Python 代码和 `at::add` 里都没有「如果在 GPU 上就……」这样的判断。

### 6. 第六步：后端实现与 Kernel

后端实现先做准备，再运行 Kernel：

1. **定出输出的形状和类型**：`(3,)` 加 `(3,)` 还是 `(3,)`，两边都是 `float32`，结果也是 `float32`。形状不同但可以广播时（如 `(3,)` 加 `(1,)`），也在这里对齐。
2. **分配输出内存**：3 个数 × 4 字节 = 12 字节。
3. **运行 Kernel**：逐个元素算 `self + alpha * other`，得到 1 + 10 = 11、2 + 20 = 22、3 + 30 = 33。

**CUDA 的不同在第 3 步。** 主机上的代码只把 Kernel **提交**到当前 Stream（GPU 的任务队列）就返回，不等它算完。所以 Python 拿到 `z` 的时候，形状、类型、`grad_fn` 都已经有了，那三个数可能还没有算出来。后面用到 `z` 的 GPU 计算排在同一个队列里，会按顺序执行，不会读到没算完的值。

只有主机需要读结果时才会等待，例如 `print(z)`、对单个数调用 `.item()`，或者显式调用 `torch.cuda.synchronize()`。因此给 GPU 计算计时，要先同步再看时间，否则量到的只是提交的耗时。

### 7. 第七步：返回

结果沿原路返回：Autograd 包装给它挂上 `grad_fn`，Python Binding 把 C++ 的 Tensor 包成 Python 对象。用户拿到的 `z` 由三部分组成：

| 组成 | 内容 | 查看方式 |
|---|---|---|
| 元数据 | 形状 `(3,)`，步幅 `(1,)`，类型 `float32`，设备 `cpu` | `z.shape`、`z.stride()`、`z.dtype`、`z.device` |
| 数据 | 一块 12 字节的新内存，存着 11、22、33 | `z.untyped_storage().nbytes()` |
| 求导记录 | `AddBackward0` | `z.grad_fn` |

Table: 返回的 z 由哪些部分组成

步幅（stride）是「下标加 1，在内存里跳几个元素」，元数据和内存的关系见[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)。

> [!NOTE] 这条路径什么时候会变
> 七步是本例的路径，不是所有调用的固定流程：
>
> - **打开了别的功能**：如 `torch.autocast`，它管的算子（如矩阵乘法 `mm`）在 Autograd 之前还要多查一次表。
> - **算子由别的算子组合而成**：如 `torch.softmax` 的实现会再调用别的算子，每次调用都重新分发。
> - **Tensor 子类**：自定义的 Tensor 类型可以先拦下调用，自己处理。
> - **编译执行**：融合后的 Kernel 直接运行，被合并的算子不再逐个查表。
>
> 前三种见[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)，最后一种见[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)。

### 8. 几组容易混淆的概念

走完一遍之后，再把几个常被混用的词放在一起，看它们在 `z = torch.add(x, y)` 里各是哪一个：

| 概念 | 它是什么 | 何时产生、存在哪里 | 在本例里 | 它不是什么 |
| :--- | :--- | :--- | :--- | :--- |
| Tensor | 多维数据及其形状、类型、设备等属性 | 用户创建或算子返回时产生；Python 对象是句柄，元数据在 C++ 的 `TensorImpl`，数据在 `StorageImpl` 指向的内存或显存 | `x`、`y`、`z` | 不是模型，也不是 Kernel |
| `nn.Module` | 组织参数、子模块和计算逻辑的 Python 对象 | 用户构造模型时产生 | 没有用到 | 不是固定的一串 GPU 指令 |
| Operator | 有 Schema 的运算，可以有多个实现 | 加载 PyTorch 时注册，算子表里一个算子一行 | `aten::add.Tensor` | 不是某个后端上的具体实现 |
| Kernel | 分发时指格子里登记的函数；说到 GPU 时指在 GPU 上运行的程序 | 前者加载时登记；后者预先编译在动态库里，或由编译栈在运行时生成 | AutogradCPU、CPU 两格里的函数，其中后者做加法 | 不一定与 Operator 一一对应 |
| Autograd Graph | 反向传播用的依赖图 | 前向每执行一个要记录梯度的算子就增加一个节点，由输出的 `grad_fn` 逐级持有 | `AddBackward0` 和两个 `AccumulateGrad` | 不是完整的程序，也不是编译用的图 |
| FX Graph | 编译时捕获到的前向计算 | `torch.compile` 或符号追踪时产生的 `torch.fx.Graph` 对象 | 没有；编译之后会有一个加法节点 | 不包含任意 Python 行为，也不是最终的 Kernel |
| CUDA | NVIDIA GPU 的编程平台 | 由 NVIDIA 独立发布，PyTorch 的 CUDA 版本在运行时加载它的库 | 没有用到 | 不是 PyTorch 本身 |

Table: 容易混淆的 PyTorch 概念，以及各自在 torch.add(x, y) 里对应什么

最容易误会的是 **Kernel**。说「Dispatcher 选了一个 Kernel」，指的是选了一个 C++ 函数。这个函数可能像 Autograd 包装那样不做计算，也可能在 GPU 上启动好几个 CUDA Kernel。

## 七、第三张地图：代码视角——源码目录与库的分层

前两张地图按职责划分，不对应源码目录。真正打开 `pytorch/` 仓库，看到的是另一种分层——按**库**划分，自上而下四层，每一层只依赖它下面的层：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：源码目录的四层：torch/ → torch/csrc/ → aten/ → c10/，每层只依赖它下面的层
flowchart TB
    L1["<b>torch/</b><br/><br/>Python 层"]
    L2["<b>torch/csrc/</b><br/><br/>C++ 绑定与运行时引擎"]
    L3["<b>aten/src/ATen/</b><br/><br/>Tensor 算子库"]
    L4["<b>c10/</b><br/><br/>核心基础库"]
    L5["<b>系统库与硬件</b><br/>• CUDA Runtime<br/>• cuBLAS / cuDNN / oneDNN<br/>• NCCL"]

    L1 -- "torch._C 扩展模块（pybind11 / Python C API）" --> L2
    L2 -- "ATen C++ API：at::add(...) 进入 Dispatcher" --> L3
    L3 -- "基础类型：TensorImpl · DispatchKeySet · Allocator" --> L4
    L4 --> L5
    L2 -. "Autograd Kernel 注册进 Operator Table" .-> L3
```

| 层 | 源码位置 | 核心组件 | 向上提供 |
|---|---|---|---|
| Python 层 | `torch/` | `nn`、`optim`、`utils.data`、`distributed`（Python 侧）、`fx`、`_dynamo`、`_functorch`、`_inductor`、`torch.library`、`torch.testing` | 用户 API |
| C++ 绑定与运行时引擎 | `torch/csrc/` | Python 绑定、Autograd 引擎（`autograd/`）、c10d（`distributed/`）、Profiler、TorchScript 的 C++ 运行时（`jit/`）、Dynamo 帧求值 hook、AOTInductor 运行时 | `torch._C` 扩展模块 |
| Tensor 算子库 | `aten/src/ATen/` | Dispatcher 与 Operator Table（`core/dispatch/`）、`native_functions.yaml`、CPU / CUDA Kernel（`native/`）、TensorIterator；粘合代码由 `torchgen/` 生成 | `at::Tensor` 与 ATen C++ API |
| 核心基础库 | `c10/` | TensorImpl、StorageImpl、Device / DeviceGuard / Stream、Allocator / CUDACachingAllocator、DispatchKey / DispatchKeySet、ScalarType / Layout | 所有层共用的基础类型 |
| 系统库与硬件 | — | CUDA Runtime、cuBLAS / cuDNN / CUTLASS（被 ATen Kernel 调用）、oneDNN / OpenMP、NCCL / Gloo（被 c10d 调用）、Triton（编译器生成的 Kernel） | 设备能力 |

Table: PyTorch 源码目录与库的分层

实线是一次算子调用自上而下的依赖方向，箭头上是层与层之间的接口。虚线是一条反向关系：Autograd 引擎位于 `torch/csrc`，却把自己的 Kernel 注册进 ATen 的 Operator Table，所以第六章的调用路径会在这两层之间往返一次。厂商库和 NCCL 分别被 ATen 的 Kernel 和 c10d 直接调用，编译栈则绕过 ATen 的 Kernel 自己生成 Triton 代码（见[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）。

编译之后，这四层对应几个动态库：`libc10`（`c10/core/` 等与设备无关的部分）、`libc10_cuda`（`c10/cuda/`，CUDA 缓存分配器在这里）、`libtorch_cpu` 与 `libtorch_cuda`（ATen 和 `torch/csrc` 中与 Python 无关的部分：Autograd 引擎、c10d 等）、`libtorch_python`（Python 绑定）。`import torch` 时它们被依次加载；[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)里的 C++ 扩展链接的正是这些库，ABI 问题也由此而来。

### 1. `torch/`：Python 层

用户直接接触的一切都在这里：`torch.nn`、`torch.optim`、`torch.utils.data`、`torch.distributed` 的 Python 侧，以及 `torch.Tensor` 这个 Python 类。`torch.Tensor`（`torch/_tensor.py`）只补充 `backward()`、`__repr__()` 等几十个方法，`add`、`view` 这类大多数方法继承自 C++ 绑定的 `torch._C.TensorBase`。**编译栈的主体也在这一层**：Dynamo（`torch/_dynamo`）、AOTAutograd（`torch/_functorch`）、Inductor（`torch/_inductor`）和 FX（`torch/fx`）都是 Python 代码——编译器分析的是 Python 程序，产出的是 Triton / C++ 源码，它自己不必是 C++。

这一层不做 Tensor 计算。所有真正的计算都通过 `torch._C` 这个扩展模块进入下一层。

### 2. `torch/csrc/`：C++ 绑定与运行时引擎

`csrc` 是 "C source" 的缩写，这里是 Python 与 C++ 的边界，也是几个大型运行时引擎的所在：

- **Python 绑定**：把 C++ 的 Tensor 和函数暴露成 Python 对象。`torch.add` 在 Python 侧是一个由 Codegen 生成的绑定函数，负责解析参数、把 Python 对象转成 `at::Tensor`，再调用 ATen；
- **Autograd 引擎**（`autograd/`）：反向传播的执行器，以及为每个算子生成的反向节点（[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)）；
- **c10d**（`distributed/`）：进程组、NCCL / Gloo 后端、DDP 的 Reducer（[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)）；
- **Profiler**（`profiler/`）：与 Kineto 集成，采集 CPU 和 CUDA 时间线（[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)）；
- **TorchScript**（`jit/`）：上一代编译路径。2.16 移除了 Python 侧的 `torch.jit.script`、`trace`、`load`、`save`，由 `torch.compile` 和 `torch.export` 取代，C++ 运行时还在。本系列不讨论；
- **Dynamo 与 Inductor 的少量 C++ 部分**：帧求值 hook（`dynamo/`）和 AOTInductor 运行时（`inductor/`）。

这一层向下依赖 ATen 的 C++ API：一切 Tensor 运算都写成 `at::add(x, y)` 之类的调用。**Dispatcher 不在这一层**——它在 ATen。

### 3. `aten/src/ATen/`：Tensor 算子库

ATen（"A Tensor library"）是算子的家，包括两部分：

- **分发**（`core/dispatch/`）：Dispatcher 与 Operator Table。每个算子在这里有一个条目，条目里按 DispatchKey 挂着它的各个实现——CPU、CUDA、Autograd、Meta……`at::add(x, y)` 被调用时，Dispatcher 根据输入 Tensor 的 DispatchKeySet 选一个实现（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)）；
- **实现**（`native/`）：`native_functions.yaml` 声明每个算子的 Schema 和它在各后端的实现函数名；`native/cpu/` 和 `native/cuda/` 是 Kernel 本身。Kernel 处理 stride 和广播靠 `TensorIterator`，处理矩阵乘、卷积则调用 cuBLAS / cuDNN / oneDNN 等厂商库。

Autograd 的实现也是挂在 Operator Table 上的一个 Key：Autograd Kernel 位于 `torch/csrc/autograd/generated/`，但它被注册进 ATen 的表里，由 Dispatcher 先于设备 Kernel 调用。所以本章第 2 节的 `torch/csrc/` 与第 3 节的 ATen 之间是双向的：`torch/csrc` 调用 ATen 的 API，同时把 Autograd 实现注册进 ATen 的表。

### 4. `c10/`：核心基础库

c10（读作 "C-ten"，名字是 Caffe2 与 ATen 的双关）是所有层共同依赖的基础类型，自身不依赖任何上层，也不包含任何算子：

- `TensorImpl`、`StorageImpl`：Tensor 的元数据（sizes、strides、storage_offset、dtype、device）和底层存储——**[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)讨论的全部内容，源码上住在这里**；
- `Device`、`DeviceGuard`、`Stream`、`Event`：设备抽象，CUDA 的具体实现在 `c10/cuda/`；
- `Allocator` 与 `CUDACachingAllocator`：内存分配器，[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)里显存分析的对象；
- `DispatchKey`、`DispatchKeySet`：Dispatcher 用来选实现的键，键的定义在这里，查表的逻辑在 ATen；
- `ScalarType`、`Scalar`、`Layout`：类型系统。`ScalarType`、`Layout`、`DeviceType` 这几个枚举的定义放在只有头文件的 `torch/headeronly/core/`，由 `c10/core/` 的同名头文件引入。

一个常见的误解是 c10 只是"设备抽象和分配器"。实际上它是 Tensor 的定义所在：用户最先接触的抽象，恰恰是源码里最底层的东西。这也是本系列紧接着本文就讲 Tensor、而不是按源码自下而上从 c10 讲起的原因——它是一切的依赖，但理解它不需要先理解其他任何层。

### 5. 用 `torch.add` 把四层串一遍

第六章的七步落到目录上：

| 步骤 | 目录 | 做什么 | 本例的值 |
|---|---|---|---|
| ① Python API | `torch/` | 调用从 `torch._C` 导出的 `torch.add` | `x`、`y` 两个句柄 |
| ② Python Binding | `torch/csrc/` | 解析参数，调用 `at::add` | `self`、`other`、`alpha = 1` |
| ③ ATen 接口 | `aten/src/ATen/` | 找到算子的条目，交给 Dispatcher | `aten::add.Tensor` |
| ④ 第一次查表 | `aten/src/ATen/` 查表，`torch/csrc/autograd/` 执行 | 命中 Autograd 包装，新建反向节点，再次分发 | `AddBackward0` |
| ⑤ 第二次查表 | `aten/src/ATen/` | 命中后端实现 | CPU 一格 |
| ⑥ Kernel | `aten/src/ATen/native/` 计算，`c10/` 提供内存 | 分配输出，用 `TensorIterator` 遍历元素 | 12 字节，`[11, 22, 33]` |
| ⑦ 返回 | `torch/csrc/` | 挂上 `grad_fn`，包成 Python 对象 | `z` |

Table: torch.add(x, y) 的七步各在哪个目录

第 ④ 步在 ATen 和 `torch/csrc` 之间往返一次：表在 ATen，登记在 Autograd 那一格里的函数在 `torch/csrc`。

### 6. 组件、源码位置与系列篇章的对照

| 组件 | 源码位置 | 职责层 | 展开篇 | 这一篇回答的问题 |
|---|---|---|---|---|
| TensorImpl、StorageImpl、stride、dtype、device | `c10/core/` | 所有层共用 | [《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html) | 为什么某些 Tensor 操作会产生拷贝，另一些操作只是创建 view？ |
| Autograd 引擎、`grad_fn`、saved tensors | `torch/csrc/autograd/` | 横跨编程接口与分发运行时 | [《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html) | `loss.backward()` 怎样沿计算图把梯度传到每个参数？ |
| `nn.Module`、Parameter、Buffer、hook | `torch/nn/` | 编程接口与应用表达 | [《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html) | 为什么 `model(x)` 不等于简单调用 `model.forward(x)`？ |
| Dataset、Sampler、DataLoader | `torch/utils/data/` | 编程接口与应用表达 | [《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html) | 一个 batch 怎样从一条条样本变成 GPU 上的 Tensor？ |
| Optimizer、混合精度、checkpoint | `torch/optim/` `torch/amp/` `torch/serialization.py` | 编程接口与应用表达 | [《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html) | `optimizer.step()` 怎样改到模型的参数？ |
| Operator Schema、Dispatcher、native 算子、Codegen | `aten/src/ATen/` `torchgen/` | 算子与分发运行时 | [《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html) | Dispatcher 根据什么从一个算子的多份实现里选出一份？ |
| pybind11 绑定、`TORCH_LIBRARY`、C++/CUDA 扩展 | `torch/csrc/` `torch/utils/cpp_extension.py` | Python 与 C++ 边界 | [《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html) | 为什么一个看似简单的 C++ 扩展会遇到 ABI、stride、dtype 或生命周期问题？ |
| PrivateUse1、设备接入接口 | `c10/core/` `aten/src/ATen/detail/` | 横跨分发运行时与设备支撑 | [《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html) | 不改 PyTorch 源码，怎样让一种新硬件跑起来？ |
| Dynamo、AOTAutograd、Inductor、FX、`torch.export` | `torch/_dynamo/` `torch/_functorch/` `torch/_inductor/` `torch/fx/` `torch/export/` | 图表示与编译 | [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html) | `torch.compile()` 在哪里切断图，什么时候重新编译？<br/>没有 Python 时怎样运行编译结果？ |
| Profiler、Caching Allocator、Stream、CUDA Graphs | `torch/profiler/` `c10/cuda/` `torch/cuda/` | 设备与通信支撑 | [《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html) | 为什么 GPU 利用率很低，却找不到明显的 Python 瓶颈？ |
| c10d、ProcessGroup、DDP、FSDP2 | `torch/csrc/distributed/` `torch/distributed/` | 设备与通信支撑 | [《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html) | 为什么增加 GPU 数量后，训练速度没有线性提升？ |
| 张量并行（TP）、流水线并行（PP）、上下文并行（CP）、专家并行（EP） | `torch/distributed/` | 设备与通信支撑 | [《分布式 PyTorch（下）》](/pytorch-distributed-tp-pp-cp-and-ep.html) | 一张卡放不下或算不动一层时，怎样把计算本身切开？ |
| 测试基础设施、构建、CI、发布 | `test/` `torch/testing/` `tools/` `.github/` | 横切 | [《PyTorch 的工程体系》](/pytorch-engineering-system.html) | 一次改动怎样经过测试、CI 和发布到达用户？ |

Table: 组件、源码位置与系列篇章的对照

整图导出与部署（`torch.export`、AOTInductor）在[《编译执行与图优化》的「整图导出」一章](/pytorch-compilation-and-graph-optimization.html#九整图导出torchexport-与-aotinductor)里。

**本系列有意不覆盖的部分**：

- TorchScript / `torch.jit`（Python 前端已在 2.16 移除）；
- 量化、稀疏 Tensor、复数等专门的 Tensor 子系统；
- `torch.func`（`vmap`、函数式变换）；
- MPS、XPU 等非 CUDA 后端的实现细节；
- 模型 Serving、请求调度和 KV Cache，它们属于推理系统层。

## 八、PyTorch 工程中最重要的几个边界

三张地图回答了系统由什么组成、代码怎么流动、东西在哪。读源码和做取舍时，还会反复遇到四条分界：

| 边界 | 一侧 | 另一侧 | 工程取舍 | 展开篇 |
|---|---|---|---|---|
| Python 与 C++ | Python：表达模型结构、组织训练流程、配置与实验逻辑 | C++ / CUDA：运行时、高性能数据结构、设备后端、低层算子 | 按职责分层，调用次数多的路径逐步下沉到 C++ | [《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)、[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html) |
| 通用抽象与后端实现 | 统一的 Tensor API 与算子 Schema | CPU / CUDA / Meta 等后端各自的 Kernel 与能力差异 | 语义统一，实现允许不同 | [《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)、[《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html) |
| 灵活性与可分析性 | Eager：动态 Python、控制流直接参与计算 | 编译器：需要稳定、可推断的程序 | 动态性换表达力，静态性换优化机会 | [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html) |
| 可移植性与性能特化 | 通用实现：跨设备、易维护 | 设备特化：专用 Kernel、特定 shape 的优化 | 判断哪些逻辑留在通用层，哪些路径值得写专用 Kernel | [《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)、[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html) |

Table: PyTorch 工程中的四个边界

### 1. Python 与 C++ 的边界

每调用一次算子，就要从 Python 进 C++，再回到 Python。三个数相加，写法不同，来回的次数差很多：

```python title='同样三个加法：一次算子调用与十五次算子调用'
a = torch.tensor([1., 2., 3.])
b = torch.tensor([10., 20., 30.])

# !ref one-call
c = a + b

c = torch.empty(3)
for i in range(3):
    # !ref many-calls
    c[i] = a[i] + b[i]
```

- [`a + b`](#one-call) 是 1 次算子调用，三个加法都在 C++ 的循环里做完。
- [循环写法](#many-calls)里，取 `a[i]`、取 `b[i]`、相加、取 `c[i]` 的位置、写入，每一轮 5 次算子调用，三轮 15 次，结果同样是 `[11, 22, 33]`。

所以这条边界不是「Python 慢、C++ 快」一句话能概括的。模型结构、训练流程、配置这些每步只执行几次的逻辑，放在 Python 里最方便；对每个元素都要做的事，放在 C++ 或 GPU 里。遇到现有算子拼不出来的逐元素循环，就值得写一个 C++ 扩展。

### 2. 通用抽象与后端实现的边界

同一行 `torch.add(x, y)`，设备不同，做的事也不同：

| `x`、`y` 所在设备 | 选中的实现 | 返回时 `z` 里有什么 |
|---|---|---|
| CPU | CPU 的加法循环，当场算完 | 形状 `(3,)`，数据 `[11, 22, 33]` |
| CUDA | 把加法 Kernel 提交到 GPU 后立即返回 | 形状 `(3,)`，数据算完后是 `[11, 22, 33]` |
| Meta | 只推导形状和类型 | 形状 `(3,)`，没有数据；`print` 显示 `tensor(..., device='meta', size=(3,))` |

Table: 同一个 add 在三种设备上做什么

统一的是接口和语义：参数怎样写、结果是什么形状、数值按什么公式算。允许不同的是实现、性能和支持范围，比如某些算子或数据类型只有部分后端支持。

这条边界也是新硬件的入口。厂商不需要改 `torch.add`，只要在算子表里给自己的设备填上一列：

1. 用 PyTorch 预留给外部设备的分发键 **PrivateUse1** 登记一种设备；
2. 提供这种设备的内存分配和 Stream 等接口，`x.to(...)` 才有地方放数据；
3. 在这一列登记各个算子的实现，还没有写的可以先退回 CPU 计算。

Python API、Schema 和 Autograd 包装都不用改。具体做法见[《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html)。

### 3. 灵活性与可分析性的边界

编译器想看到一张完整的图，Python 却允许程序根据算出来的数值决定下一步做什么。`torch.compile` 在两者之间的处理方式是：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：torch.compile 的骨架：Dynamo 捕获成 FX Graph，捕获不了的地方 graph break，下次调用先查 guard
flowchart TB
    EAGER["<b>Eager Python 代码</b><br/>model(x)"]
    DYN["<b>TorchDynamo</b><br/>在字节码层捕获 Tensor 操作"]
    FX["<b>可捕获部分 → FX Graph</b><br/>编译后执行，由 guard 守护"]
    BRK["<b>不可捕获处 → graph break</b><br/>该段回落到 Eager 逐算子执行"]
    NEXT["下次调用：先检查 guard"]
    HIT["<b>guard 通过</b><br/>直接运行已编译代码"]
    MISS["<b>guard 失效</b><br/>• shape、类型、分支变了<br/>• 重新捕获并编译"]

    EAGER --> DYN
    DYN --> FX
    DYN --> BRK
    FX --> NEXT
    BRK --> NEXT
    NEXT --> HIT
    NEXT --> MISS
    MISS -.-> DYN

    classDef eager fill:#e0f2fe,stroke:#0369a1;
    classDef comp fill:#dcfce7,stroke:#15803d;
    classDef warn fill:#fef3c7,stroke:#b45309;
    class EAGER,BRK eager;
    class DYN,FX,HIT comp;
    class NEXT,MISS warn;
```

**说明**：

- **能捕获的部分**编成图并优化，同时记下 **Guard**：这份编译结果在什么条件下有效。以后每次调用先检查 Guard，通过就直接运行；形状、类型等变了，Guard 不通过，重新捕获并编译。
- **不能捕获的地方**发生 **graph break**：在这里把图切开，这一处退回 Eager 执行。程序的结果仍然正确，只是切口两边的算子不能再合并。

**graph break 出现在两类代码上。** 先看[第三章](#1-同一个带-if-的函数pytorch-与-jax)的函数，`torch.compile(f)(x, y)` 怎样处理它：

| 代码 | 谁来执行 | 本例的值 |
|---|---|---|
| `z = x + y`，`z.sum() > 0` | 第一张图 | `z = [11, 22, 33]`，和是 66，比较结果为真 |
| `if` | Python，读出比较结果，决定走哪一支 | 走 `z * 2` 这一支 |
| `return z * 2` | 第二张图 | `[22, 44, 66]` |
| `return z - 1` | 第一次走到时才编译成另一张图 | 本次没有走到 |

Table: torch.compile 怎样处理依赖数值的 if

1. **依赖 Tensor 数值的分支**，就是上面这种。编译时只知道 `z` 的形状和类型，不知道和是 66，没法决定走哪一支，所以在 `if` 处切开。
2. **要立刻拿到数值，或编译器不支持的调用**，例如 `z.sum().item()`、默认配置下的 `print`。前后各编成一段，中间由 Python 执行。

`if x.shape[0] > 2` 不会切开：形状在编译时就知道，编译器直接选定分支，并把形状写进 Guard。

Eager 模式从来不需要提前知道数值，所以这些代码平时完全正常，编译之后才暴露出来。怎样找到并消除 graph break，见[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)。

### 4. 可移植性与性能特化的边界

加法和矩阵乘法是两个典型的选择：

| 运算 | PyTorch 的做法 | 原因 |
|---|---|---|
| 逐元素加法 `x + y` | 一套通用框架 `TensorIterator` 处理形状、步幅和广播，各个逐元素算子只提供「一个元素怎样算」 | 每个元素各算各的，减法、乘法只需换掉中间那一个式子 |
| 矩阵乘法 `a @ b` | GPU 上交给 cuBLAS，CPU 上交给 MKL 等 | 快慢取决于怎样分块、怎样利用缓存，厂商为每一代硬件单独优化 |

Table: 通用实现与专用实现的两个例子

通用实现写一次就能用于很多算子和设备，专用实现更快，但每种硬件都要单独维护。是否值得特化，先看它占总时间的多少，再看形状和类型是否固定：一段只占 1% 时间的计算，优化到不花时间，总共也只省 1%。

## 九、本文小结

### 1. 一个定位

PyTorch 不是一个单纯的 Python 库，而是连接模型代码、Tensor 编程模型、算子运行时、设备后端、Kernel 和硬件的一套计算平台。Python 是它的表达层和控制层，C++ 是运行时和抽象层，CUDA 是其中一种设备执行层。

### 2. 三张地图

| 地图 | 回答的问题 | 内容 |
|---|---|---|
| 职责地图（[第五章](#五第一张地图静态视角pytorch-的逻辑分层)） | 谁负责什么 | 编程接口与应用表达<br/>图表示与编译<br/>算子与分发运行时<br/>设备与通信支撑<br/>计算内核与底层库 |
| 动态地图（[第六章](#六第二张地图动态视角一次算子调用发生了什么)） | 一次调用怎么走 | Python API<br/>Python Binding<br/>ATen 算子接口<br/>第一次查表：Autograd 包装<br/>第二次查表：后端实现<br/>Kernel 计算<br/>返回 |
| 代码地图（[第七章](#七第三张地图代码视角源码目录与库的分层)） | 东西在哪个目录 | `torch/`：Python 层<br/>`torch/csrc/`：绑定、Autograd 引擎、c10d<br/>`aten/src/ATen/`：Dispatcher、算子<br/>`c10/`：TensorImpl、Device、Allocator |

Table: 三张地图各回答什么

对 `z = torch.add(x, y)` 来说：前五步决定由谁来算，第六步算出 `[11, 22, 33]`，第七步返回带着 `grad_fn` 的 `z`。后面各篇都是这三张地图上某一格的放大，对应关系见[第七章的对照表](#6-组件源码位置与系列篇章的对照)。

### 3. 四个边界

- **Python 与 C++**：Python 负责表达和组织，对每个元素都要做的事放在 C++ 或 GPU 里；
- **通用抽象与后端实现**：接口和语义统一，实现按设备各写各的；
- **灵活性与可分析性**：依赖数值的 Python 代码会让编译器把图切开；
- **可移植性与性能特化**：通用实现易维护，专用实现更快但要逐个硬件维护。

## 十、自测

1. PyTorch 的源码目录 `torch/`、`torch/csrc/`、`aten/`、`c10/` 各放什么？依赖方向如何？

   <details markdown="1"><summary>答案</summary>

   `c10`：最底层，Tensor 元数据、Device、Allocator、DispatchKey/KeySet 的定义；`aten`：算子与 kernel 实现（`ATen/native`），Dispatcher 本体也在这里（`ATen/core/dispatch/`）；`torch/csrc`：Autograd 引擎、Python 绑定、分布式 C++ 部分；`torch/`：Python API。上层依赖下层：`torch/` → `torch/csrc` → `aten` → `c10`，反向不允许。Autograd 把自己的函数登记进 ATen 的表，靠的是注册，ATen 并不依赖 `torch/csrc`。

   </details>

2. `x = [1, 2]`、`y = [5, 6]`，都是 CPU 上的 `float32`，都要求梯度。执行 `z = torch.add(x, y, alpha=3)`，两次查表各命中哪个键？`z` 的值是多少，新分配了多少字节？

   <details markdown="1"><summary>答案</summary>

   第一次命中 AutogradCPU，第二次命中 CPU。1 + 3 × 5 = 16，2 + 3 × 6 = 20，所以 `z = [16, 20]`。新分配 2 × 4 = 8 字节。

   </details>

3. 把上一题放进 `with torch.no_grad():` 和 `with torch.inference_mode():`，各查几次表？

   <details markdown="1"><summary>答案</summary>

   `no_grad` 仍然是两次：第一次还是查到 Autograd 包装，它发现不用记录，直接再查一次。`inference_mode` 只有一次，直接查到 CPU 的实现。两种情况下 `z.grad_fn` 都是 `None`。

   </details>

4. “Autograd 是一个 DispatchKey”这句话意味着什么？

   <details markdown="1"><summary>答案</summary>

   前向时的求导记录不是一条特殊通道，而是登记在 Autograd 键上的一个包装函数：Dispatcher 先调用它，它新建反向节点、需要时保存输入，再重新分发到后端键做真正的计算。这句话只说了前向这一半；执行反向的引擎（`torch/csrc/autograd/`）不是 DispatchKey。

   </details>

5. Eager 与 `torch.compile` 执行 `(x + y) * 2`，路径差在哪里？`x`、`y` 各有 N 个元素时，读写的元素数各是多少？用户的代码变了吗？

   <details markdown="1"><summary>答案</summary>

   Eager：加法和乘法各走一遍 Python → Dispatcher → Kernel，读 `x`、`y`，写、读中间结果，写输出，共 5N 个元素。编译并融合之后：一个 Kernel 算完两步，读 `x`、`y`，写输出，共 3N 个。函数本身不用改，只多一句 `torch.compile`。

   </details>

6. 一个新硬件厂商要让 `x.to("npu")` 和 `x + y` 工作，需要提供什么？哪些部分不用改？

   <details markdown="1"><summary>答案</summary>

   用 PrivateUse1 登记一种设备，提供内存分配和 Stream 等设备接口，在这个键上登记算子的实现（没写的可以退回 CPU）。Python API、算子的 Schema 和 Autograd 包装不用改。

   </details>

7. 下面三行出现在被 `torch.compile` 包住的函数里，哪些会造成 graph break？`if x.shape[0] > 2:`、`if x.sum() > 0:`、`v = x.sum().item()`

   <details markdown="1"><summary>答案</summary>

   后两行会。`x.sum() > 0` 依赖 Tensor 的数值，`.item()` 要立刻取出数值，编译时都不知道。`x.shape[0] > 2` 只依赖形状，编译时已知，编译器直接选定分支，并把形状写进 Guard。

   </details>

[^q0]: 靠一条分层的运行时链路，每层各解决一件事。Python 里的 **Tensor** 是句柄，形状、类型和数据在 C++ 侧；每个算子调用进入 **Dispatcher** 查表：先查到 Autograd 包装，记下求导关系（自动求导），再查到输入所在设备的 Kernel（跨设备执行）；**编译**把一段计算捕获成图，用融合后的 Kernel 代替逐个算子的分发；**分布式**在这些算子之上，用进程组在多张卡之间交换 Tensor。四种能力能叠加，是因为都建立在同一个算子系统之上。详见[第五章](#五第一张地图静态视角pytorch-的逻辑分层)、[第六章](#六第二张地图动态视角一次算子调用发生了什么)。
[^q1]: 七步。① **Python API** 发起调用；② **Python Binding** 解析出 `self`、`other`、`alpha = 1`，取出 C++ Tensor，不复制数据；③ **ATen 接口** `at::add` 选定算子 `aten::add.Tensor`；④ **第一次查表**命中 Autograd 包装，新建 `AddBackward0`，记下梯度要传给 `x` 和 `y`；⑤ **第二次查表**命中输入所在设备的实现；⑥ **Kernel** 分配 12 字节，算出 `[11, 22, 33]`，在 CUDA 上则是提交到 Stream 后立即返回；⑦ **返回**，包装给结果挂上 `grad_fn`，Python 拿到新 Tensor。详见[第六章](#六第二张地图动态视角一次算子调用发生了什么)。
[^q2]: 因为算子的约定和实现是分开的：约定（Schema）只有一份，CPU 与 CUDA 各登记一份实现到自己的 DispatchKey 上。调用时 Dispatcher 从输入 Tensor 携带的键算出该查哪一格，`x`、`y` 在 GPU 上就取到 CUDA 的实现，Python 代码不变。新硬件通过 PrivateUse1 在同一张表里填上自己的一列。详见[第五章「算子与分发运行时」](#3-第三层算子与分发运行时)、[第六章「第二次查表」](#5-第五步第二次查表选中后端实现)。
[^q3]: 因为 Eager 执行到哪一行就有哪一行的数值，编译时却只知道 Tensor 的形状和类型。两类代码会把图切开：一类是依赖数值的分支（`if z.sum() > 0`），`if` 之前编成一张图，判断由 Python 在运行时做，两个分支各自在第一次走到时编成一张图；另一类是 `.item()`、默认配置下的 `print` 等要立刻取值或不支持的调用，前后各编一段，中间由 Python 执行。结果仍然正确，只是切口两边的算子不能合并。详见[第八章「灵活性与可分析性的边界」](#3-灵活性与可分析性的边界)。
[^q4]: 数据和计算用 **Tensor** 及其运算；求导用 `requires_grad` 和 `backward()`；模型用 **`nn.Module`**；数据加载用 **Dataset** 和 **DataLoader**；参数更新用 **Optimizer**，保存和恢复用 `state_dict()`、`torch.save()`。`backward()` 只算梯度，`optimizer.step()` 才修改参数。详见[第五章「编程接口与应用表达」](#1-第一层编程接口与应用表达)。
[^q5]: **TorchDynamo** 从 Python 字节码捕获计算，得到 **FX** 图，并记下有效条件（Guard）；**AOTAutograd** 在需要梯度时提前生成反向图；**TorchInductor** 决定融合哪些算子，生成 Triton（GPU）或 C++（CPU）代码。部署到没有 Python 的环境时，用 **`torch.export`** 导出整张图，再由 **AOTInductor** 编译成 C++ 程序能加载的共享库。例如 `(x + y) * 2` 融合后只用一个 Kernel，读写的元素从 5N 降到 3N。详见[第五章「图表示与编译」](#2-第二层图表示与编译)和[《编译执行与图优化》的「整图导出」一章](/pytorch-compilation-and-graph-optimization.html#九整图导出torchexport-与-aotinductor)。
[^q6]: 契约由 **Operator Schema** 定义：算子名、重载、参数、返回值，以及是否修改输入。各个实现在加载时登记到算子名下的某个 DispatchKey（CPU、CUDA、Autograd 等）。调用时 **Dispatcher** 用输入 Tensor 携带的键和当前线程的状态算出一个键集合，取其中优先级最高、又有事可做的键对应的函数；这个函数可以在处理完自己的事之后，再分发给下一个键。详见[第五章「算子与分发运行时」](#3-第三层算子与分发运行时)、[第六章「第一次查表」](#4-第四步第一次查表选中-autograd-包装)。
[^q7]: 存储靠**内存分配器**，它为 Tensor 分配、缓存和释放内存或显存；设备任务靠 **Stream** 排队、靠 **Event** 在队列之间等待；跨进程通信靠**进程组**，底下是 NCCL（GPU）或 Gloo（CPU）。详见[第五章「设备与通信支撑」](#4-第四层设备与通信支撑)。
[^q8]: 三类：PyTorch 自己的 CPU、CUDA **原生 Kernel**，如逐元素加法；**外部计算库**，如矩阵乘法用的 cuBLAS、卷积用的 cuDNN；编译器**生成的 Kernel**，如 TorchInductor 融合几个算子得到的 Triton 或 C++ 代码。用户也可以登记自己写的 Kernel。Eager 下由 Dispatcher 决定用哪一份；编译得到的融合 Kernel 在编译时就定了，运行时由 Guard 决定能不能复用。详见[第五章「计算内核与底层库」](#5-第五层计算内核与底层库)。
