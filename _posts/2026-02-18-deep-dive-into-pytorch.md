---
layout: post
title: PyTorch 深度实践：从 Tensor 到深度学习运行时（总纲）
subtitle: Deep Dive into PyTorch, from Tensor to Deep Learning Runtime
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：本系列的 PyTorch 源码引用与行为以 v2.16.0 为准。

## 总览：PyTorch 在系统里负责哪一段

《PyTorch 深度实践：从 Tensor 到深度学习运行时》是一组共十一篇的系列文章，面向有后端工程经验、尤其是 Java 背景、准备进入 AI-Infra 方向的工程师，系统梳理 PyTorch 从 Python API 到 C++、CUDA、编译器、性能分析和分布式运行时的主要机制。

一次训练调用，看起来只有四行：

```python title="一次训练调用的四行"
output = model(inputs)
loss = criterion(output, targets)
loss.backward()
optimizer.step()
```

这四行在 PyTorch 内部经过下面这些部件，每个部件由一篇文章展开：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：一次训练 step 在 PyTorch 内部经过的部件，以及各篇展开的位置
flowchart TB
    USER["<b>用户代码</b><br/>• model(inputs)<br/>• loss.backward()<br/>• optimizer.step()"]
    MOD["<b>nn.Module 与训练循环</b><br/>• 模块树、Parameter、state_dict、Optimizer、DataLoader<br/>• 见《nn.Module》《训练系统》"]
    TEN["<b>Tensor</b><br/>• 元数据：shape、stride、dtype、device<br/>• Storage：一段设备内存<br/>• 见《Tensor 与内存布局》"]
    OP["<b>forward 里的每一次算子调用</b><br/>例如 torch.add(x, y)"]
    DISP["<b>Dispatcher</b><br/>• 按输入 Tensor 的 DispatchKeySet 查这个算子的 kernel 表<br/>• 见《Dispatcher 与算子系统》"]
    AUTO["<b>Autograd</b><br/>• 前向时记录 grad_fn<br/>• backward 时引擎沿图反向执行<br/>• 见《自动求导与动态计算图》"]
    KER["<b>后端 kernel</b><br/>• CPU / CUDA 实现，自定义算子注册到同一张表<br/>• 见《C++ 扩展与自定义算子》"]
    HW["CPU / GPU"]
    COMP["<b>torch.compile</b><br/>• 把一段逐算子执行换成编译生成的代码<br/>• 见《编译执行与图优化》"]
    DIST["<b>分布式运行时</b><br/>• 多个进程各跑同一份训练代码，用集合通信同步<br/>• 见《分布式 PyTorch》"]

    USER --> MOD
    MOD --> OP
    TEN -->|"作为输入"| OP
    OP --> DISP
    DISP -->|"先到 Autograd key"| AUTO
    AUTO -->|"再分发到后端 key"| KER
    KER --> HW
    COMP -.->|"整段替换"| OP
    DIST -.->|"每个进程一份"| USER
```

- **用户代码与 `nn.Module`**：模型是一棵模块树，参数、Buffer 和子模块在赋值时登记到树上；Optimizer 从树上拿到参数，DataLoader 供给数据。
- **Tensor**：一小块元数据（shape、stride、dtype、device 等）加一段 Storage。元数据决定这段内存怎样被解释，也决定后面 Dispatcher 选哪个实现。
- **Dispatcher**：每个算子有一张按 DispatchKey 索引的 kernel 表。一次调用先落到 Autograd 那一层，再落到 CPU 或 CUDA 的实现。
- **Autograd**：前向时给结果挂上 `grad_fn`，把反向要用的值存下来；`loss.backward()` 时引擎从 loss 出发沿这张图反向执行，梯度累加进叶子 Tensor 的 `.grad`。
- **后端 kernel**：真正做计算的 C++ / CUDA 代码。自定义算子用同一套注册机制接入。
- **`torch.compile`**：不改变上面的语义，把一段可捕获的计算整体编译，省掉逐算子的 Python 与分发开销并做融合。
- **分布式运行时**：每个进程都跑上面这一整套，区别只在参数、梯度等状态是复制还是分片，以及何时通信。

图上没有画的三篇是横切的：[《PyTorch 整体介绍》](/pytorch-overall-introduction.html)先把这张图展开成三张地图；[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)讲怎样测量这条路径上的时间和显存花在哪；[《PyTorch 的工程体系》](/pytorch-engineering-system.html)讲这套系统的一次改动怎样经过测试、CI 和发布到达用户。

这个系列不是 PyTorch API 速查表，也不是机器学习算法教程，它要回答的问题是：

> **PyTorch 如何把张量计算表达成可求导、可扩展、可优化、可分布式执行的深度学习系统？[^q0]**

[《AI 算法工程师学习地图》](/ai-algorithm-engineer-learning-roadmap.html)的[《算法工程师的工具箱》](/tooling-for-ai-algorithm-engineers.html)讲 PyTorch 的"用"——五个对象、二十行训练循环、显存的账——本系列讲"改"：Dispatcher、Autograd 引擎、编译、分布式。算法方向的读者按需读。

## 缩写

{% include glossary-table.html series="deep-dive-into-pytorch" %}

## 为什么写这个系列？

### 会调用 PyTorch，不等于理解 PyTorch

很多教程可以让读者很快完成下面的代码：

```python title="五行就能跑起来的训练代码"
model = MyModel().cuda()
output = model(x.cuda())
loss = loss_fn(output, target.cuda())
loss.backward()
optimizer.step()
```

但真正进入训练框架、推理框架或算子开发之后，问题会变成：

- 为什么一个 Tensor 需要 `shape`、`stride`、`dtype` 和 `device`？
- 为什么 `view()` 有时不需要复制数据，有时却直接失败？
- `loss.backward()` 究竟是如何得到梯度的？
- 为什么 `model(x)` 不等于直接调用 `model.forward(x)`？
- `nn.Parameter` 为什么会被 Optimizer 自动发现？
- 同一个算子为什么能够同时运行在 CPU 和 CUDA 上？
- Python 调用是如何进入 C++ 和 CUDA 的？
- `torch.compile()` 为什么有时加速，有时反而变慢？
- GPU 利用率不高时，问题究竟在模型、数据、Kernel 还是同步？
- DDP 与 FSDP 分别解决什么问题？
- 一个自定义算子怎样才能真正具备生产质量？

如果只停留在 API 层，这些问题往往只能依靠搜索和经验解决。这个系列希望把这些现象还原成可以理解和验证的机制。

### PyTorch 不是一个单纯的 Python 库

PyTorch 的用户入口主要是 Python，但它的执行能力来自多个层次的协作：

```mermaid
%% 图：PyTorch 从 Python API 到硬件的层次
flowchart TB
    A["Python API"] --> B["Python Binding"]
    B --> C["ATen 算子接口"]
    C --> D["Dispatcher"]
    D -->|"第一次查表"| E["Autograd 包装：记录求导关系"]
    E -->|"再次分发"| F["CPU / CUDA / Meta Kernel"]
    F --> G["底层数学库与硬件"]
```

因此，理解 PyTorch 不能只看 `torch.nn` 的 Python 代码，也不能直接跳到 CUDA Kernel。需要沿着一条连续的学习路径逐层深入：编程模型 → 数据抽象 → 自动求导 → 算子系统 → 扩展机制 → 编译执行 → 性能工程 → 分布式运行时 → 工程治理。

## 适合哪些读者？

### 从后端转向 AI-Infra 的工程师

这是本系列的主要读者。适合有 Java、Go、C++ 等后端工程经验，已经掌握基本 Python，准备参与以下工作的工程师：

- 模型训练平台；
- 推理服务；
- GPU 资源管理；
- 深度学习框架；
- 自定义算子与硬件适配；
- 分布式训练；
- AI 平台和中间件。

如果你希望理解下面这些问题，本系列会比较适合：

- Tensor 的内存布局如何影响算子性能？
- 为什么 GPU 计算经常需要显式同步？
- 为什么 DataLoader 会让 GPU“吃不饱”？
- PyTorch 如何在不同设备上找到正确的 Kernel？
- `torch.compile()` 的 graph break 是什么？
- DDP 如何同步梯度？FSDP 为什么能够节省显存？
- 一个 C++/CUDA 扩展如何安全地接入 PyTorch？
- 如何为算子设计跨设备、跨 dtype 的测试？

### 想读懂 PyTorch 和训练框架源码的开发者

适合准备阅读或贡献 PyTorch、Transformers、DeepSpeed、TorchTitan、Triton 等项目的开发者。

这些项目中的很多复杂性并不来自 Python 语法，而来自不同层次的协作：

- Tensor metadata 决定数据如何解释；
- Autograd 决定梯度如何传播；
- Dispatcher 决定算子如何分发；
- C++ 和 CUDA 决定底层执行；
- 编译器决定计算图如何变换；
- 分布式运行时决定参数和梯度如何通信。

### 已经会训练模型、但希望提升工程能力的开发者

适合已经能够使用 PyTorch 训练模型，但遇到过以下问题的读者：

- 训练速度不稳定；
- GPU 利用率很低；
- 显存逐步增长；
- 换一个 batch size 就 OOM；
- 多卡训练速度没有线性提升；
- 模型在 eager 下正常，compile 后结果异常；
- 自定义算子无法处理非连续 Tensor；
- 代码只能在当前机器和当前 CUDA 环境运行。

### 希望进入深度学习框架和系统方向的开发者

如果你希望从“使用模型”进一步走向“理解和开发模型执行系统”，这套系列可以作为从 Python 工程到深度学习运行时之间的桥梁。


## 系列的整体主线

十一篇文章按照 PyTorch 的内部抽象逐步展开：

1. [《PyTorch 整体介绍》](/pytorch-overall-introduction.html)：建立全局地图；
2. [《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)：理解 Tensor 如何表示数据；
3. [《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)：理解 Autograd 如何表示梯度计算；
4. [《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html)：理解 Module 如何登记、遍历和调用模型里的对象；
5. [《训练系统》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)：理解优化器、数据管线和 checkpoint 如何围绕同一批参数配合；
6. [《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)：理解 Dispatcher 如何选择算子实现；
7. [《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)：理解 Python 如何扩展到 C++ 和 CUDA；
8. [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)：理解动态图如何进入编译执行；
9. [《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)：理解程序为什么快或慢；
10. [《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)：理解多卡如何通过通信协同；
11. [《PyTorch 的工程体系》](/pytorch-engineering-system.html)：理解一次改动如何经过测试、CI 和发布安全地到达用户。

可以把这条主线进一步归纳为三条相互交织的线索：

| 线索 | 路径 |
|---|---|
| 抽象线 | Tensor → Autograd → Module → Operator → Compiler |
| 执行线 | Python → C++ → CUDA → Kernel → Hardware |
| 工程线 | Training → Profiling → Distributed → Testing → Build |

Table: 三条相互交织的线索：抽象线、执行线、工程线

这条主线按**职责层**推进，而不是按源码目录。PyTorch 的源码按库分层是 `torch/`（Python）→ `torch/csrc/`（绑定、Autograd 引擎、c10d）→ `aten/src/ATen/`（Dispatcher、算子）→ `c10/`（TensorImpl、Device、Allocator），两种分层并不重合：[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)讲的 Tensor 元数据在源码上住在最底层的 c10，却是用户最先接触、其余一切所依赖的抽象，所以放在最前面。[《PyTorch 整体介绍》](/pytorch-overall-introduction.html)会给出一张"组件 → 源码位置 → 职责层 → 展开篇"的对照表；从《Tensor 与内存布局》到《分布式 PyTorch》的九篇，小结各附一张"本篇涉及的源码位置"表，把该篇讨论的机制落到具体文件；[《PyTorch 的工程体系》](/pytorch-engineering-system.html)的仓库地图则给出完整目录。读者可以随时在职责层和源码层两个坐标系之间切换。

把上面几条线索、源码坐标和后文"贯穿全系列的实践线"合在一起，十一篇文章可以汇总成一张表：

| 篇 | 标题 | 所在线索 | 核心源码目录 | 实践落点 |
|---|---|---|---|---|
| 1 | [PyTorch 整体介绍](/pytorch-overall-introduction.html) | 三条线的起点：全局地图 | 全仓库四层：`torch/` → `torch/csrc/` → `aten/src/ATen/` → `c10/` | 无独立项目，建立地图与对照表 |
| 2 | [Tensor 与内存布局](/pytorch-tensor-and-memory-layout.html) | 抽象线：Tensor | `c10/core/`（TensorImpl、StorageImpl） | 简化版 Tensor：用 shape、stride、offset 实现索引、transpose 和 contiguous copy |
| 3 | [自动求导与动态计算图](/pytorch-autograd-and-dynamic-computation-graph.html) | 抽象线：Autograd | `torch/csrc/autograd/` | Mini-Autograd：加法与乘法节点、保存父节点、拓扑排序、反向传播 |
| 4 | [`nn.Module`：登记、遍历与调用](/pytorch-nn-module-registration-traversal-and-call.html) | 抽象线：Module | `torch/nn/` | 一个带嵌套、BatchNorm 和 Dropout 的小模型，逐项看它的登记表 |
| 5 | [训练系统：Optimizer、DataLoader 与 checkpoint](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html) | 工程线：Training | `torch/optim/` `torch/utils/data/` `torch/amp/` | 同一个小模型的训练循环与中断恢复实验 |
| 6 | [Dispatcher 与算子系统](/pytorch-dispatcher-and-operator-system.html) | 抽象线：Operator；执行线：C++ | `aten/src/ATen/` `torchgen/` | 原生算子 `add` / `add_` / `add.out` 的完整路径 |
| 7 | [C++ 扩展与自定义算子](/extending-pytorch-cpp-extensions-and-custom-operators.html) | 执行线：Python → C++ → CUDA → Kernel | `torch/csrc/` `torch/utils/cpp_extension.py` | `scale_shift` 算子（`myops` 项目）：Python 契约 → C++ CPU → CUDA → Autograd 与 Meta |
| 8 | [编译执行与图优化](/pytorch-compilation-and-graph-optimization.html) | 抽象线：Compiler | `torch/_dynamo/` `torch/_functorch/` `torch/_inductor/` `torch/fx/` | 一个带 shape 分支的小函数，跟踪其四次调用 |
| 9 | [性能优化与调试](/pytorch-performance-optimization-and-debugging.html) | 工程线：Profiling；执行线：Kernel → Hardware | `torch/profiler/` `c10/cuda/` `torch/cuda/` | 一个 Transformer block 的训练 step：基线 → 采集 → 归类 → 处方 → 优化报告 |
| 10 | [分布式 PyTorch](/pytorch-distributed-ddp-and-fsdp2.html) | 工程线：Distributed | `torch/csrc/distributed/` `torch/distributed/` | 同一个 Transformer block 从 8 卡扩到 4 机 32 卡，算清显存与通信账 |
| 11 | [PyTorch 的工程体系](/pytorch-engineering-system.html) | 工程线：Testing → Build | `test/` `torch/testing/` `tools/` `.github/` | 把 `myops` 项目走完构建、正确性、性能、CI、发布、兼容、跟随演进七关 |

Table: 十一篇的标题、线索、源码目录与实践落点

这不是严格的单向依赖：

- [《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)会复用[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)关于 stride、dtype 和 device 的知识；
- [《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)会复用[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)关于 Operator Schema 和 Dispatcher 的知识；
- [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)会同时复用 Tensor metadata 和算子系统；
- [《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)会帮助判断[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)的自定义 Kernel 是否真的有效；
- [《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)会复用[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)的性能分析方法，并把那一篇的案例模型扩到多卡；
- [《PyTorch 的工程体系》](/pytorch-engineering-system.html)会把[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)的自定义算子重新拿出来，让它走完一次完整的工程生命周期。


## 章节结构与分章导读

### 1. PyTorch 整体介绍

这一篇从全局开始，介绍一段模型代码如何穿过 Python、C++、CUDA、Dispatcher、Compiler 和硬件执行层，帮助读者建立后续文章所需的整体地图。

这一篇会讨论：

- 深度学习框架解决什么问题；
- PyTorch 与 TensorFlow、JAX 等框架的设计差异；
- PyTorch 从动态图走向编译执行的架构演进；
- Eager Mode 的基本定位；
- Python、C++、CUDA 三层之间的关系；
- Tensor、Autograd、Dispatcher、ATen、Kernel 的关系；
- `torch.compile`、分布式和扩展机制在整体架构中的位置。

核心问题是：

> **执行 `torch.add(x, y)` 时，PyTorch 内部发生了什么？[^q1]**

本篇会给出一条用于建立心智模型的典型调用路径：

```mermaid
%% 图：torch.add 的典型调用路径
flowchart TB
    A["Python API"] --> B["Python Binding"]
    B --> C["ATen 算子接口：at::add"]
    C --> D["Dispatcher"]
    D -->|"第一次查表"| E["Autograd 包装：记录求导关系"]
    E -->|"再次分发"| F["CPU / CUDA Kernel"]
    F --> G["Hardware"]
```

图里没有 Operator Schema：它是 `at::add` 这个接口的契约（参数、默认值、返回值），不是调用要经过的一站。ATen 在这条路径上出现两次：调用入口 `at::add` 在 Dispatcher 之前，CPU / CUDA 的实现在 Dispatcher 之后。

这是一条概念路径，不意味着所有算子、所有版本都经过完全相同的源码调用栈。后续文章会分别展开其中的关键层次。

Eager Mode 在全系列中承担一条贯穿主线：[《PyTorch 整体介绍》](/pytorch-overall-introduction.html)介绍它是什么，[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)解释它如何构建动态计算图，[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)说明它如何进入编译执行，[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)分析它的性能特征和代价。

### 2. Tensor 与内存布局

这一篇讨论 PyTorch 最核心的数据抽象。重点不是罗列 `torch.zeros()`、`torch.ones()` 等 API，而是理解 Tensor 如何解释一段设备上的数据。

这一篇会覆盖：

- Tensor、Storage 和数据指针；
- shape、dtype、device；
- stride；
- storage offset；
- contiguous 与 non-contiguous；
- `view`、`reshape`、`transpose`、`permute`；
- 广播与零拷贝视图；
- CPU Tensor 与 CUDA Tensor；
- dtype promotion；
- in-place 操作；
- 数据拷贝与设备迁移。

可以把一个简化版 Tensor 表示为：

- `Tensor`
  - `storage`
  - `sizes`
  - `strides`
  - `storage_offset`
  - `dtype`
  - `device`

这一篇会配套实现一个只支持 CPU 的简化版 Tensor，用来理解：

- shape 如何描述逻辑形状；
- stride 如何解释底层存储；
- transpose 为什么可以只改变 metadata；
- view 为什么有时不需要拷贝；
- contiguous 为什么可能触发真实数据复制。

Tensor 不只是一个多维数组，它是**数据、布局、类型和设备位置的组合**。后面讲算子、Kernel、显存和性能时，都会回到这一抽象。

### 3. 自动求导与动态计算图

这一篇从链式法则出发，解释 PyTorch 如何把数学上的梯度计算转化为可执行的反向图遍历。

这一篇会讨论：

- 链式法则；
- 标量、向量和张量求导；
- Eager Mode 下的动态计算图；
- leaf Tensor；
- `requires_grad`；
- `grad_fn`；
- Autograd Function；
- `saved_tensors`；
- 梯度累积；
- `backward()`；
- `detach()`；
- `no_grad()`；
- `inference_mode()`；
- 自定义 `autograd.Function`。

本篇会实现一个 Mini-Autograd：

1. 加法和乘法；
2. 保存父节点；
3. 保存局部导数；
4. 拓扑排序；
5. 反向传播；
6. 梯度累积。

核心问题不是“如何调用 `loss.backward()`”，而是：

> **PyTorch 如何把链式法则变成一次沿计算图执行的反向传播？[^q2]**

同时，本篇会解释每次 forward 为什么可以创建一张新的图，以及 Python 控制流为什么能够直接参与 Eager Mode 下的模型计算。

### 4. `nn.Module`：登记、遍历与调用

这一篇只讲模型对象自己：一个 `nn.Module` 实例里有什么，框架靠什么找到它的参数。

这一篇会覆盖：

- 每个 Module 实例上的三张登记表：`_modules`、`_parameters`、`_buffers`；
- `nn.Parameter`、`register_buffer()` 与普通属性的区别；
- `__setattr__()` 的登记与 `__getattr__()` 的取值；
- `ModuleList`、`ModuleDict`、`Sequential`；
- `named_modules()`、`parameters()` 的递归遍历；
- `.to()`、`.half()` 对 Parameter 和 Buffer 的不同做法；
- `train()` 与 `eval()`；
- `state_dict()` 与 `load_state_dict()`；
- `__call__` 与 hooks。

这一篇重点回答：

- 为什么 `Parameter` 会被 Optimizer 自动发现？
- 为什么 list 里的 `Linear` 和普通 Tensor 不会进入 `state_dict`，也不会随 `.to()` 迁移？
- `'blocks.0.bn.weight'` 这样的名字是怎么来的？
- 为什么 `model.eval()` 不等于关闭梯度？
- `model(x)` 与 `model.forward(x)` 差在哪里？

> [!NOTE] Java 经验参照：这一篇用得上的旧经验
> 文中在对应机制旁边给出参照：注解加反射的声明式登记之于赋值时按类型登记，把对象状态导出成 `Map` 之于 `state_dict`。每处都写明哪里对得上、哪里对不上。

### 5. 训练系统：Optimizer、DataLoader 与 checkpoint

这一篇讲模型之外的对象怎样围绕同一批 Parameter 配合，沿用上一篇的小模型。

这一篇会覆盖：

- Optimizer 的 `param_groups` 与 `state`；
- AdamW 一步的手算；
- 梯度清零与梯度累积、参数组、冻结参数；
- Dataset、Sampler、DataLoader 与 `collate_fn`；
- worker 进程、队列与预取；
- pinned memory 与 CPU 到 GPU 的拷贝；
- 训练与评估循环；
- 混合精度：autocast 与 GradScaler；
- checkpoint 与恢复训练。

这一篇重点回答：

- `optimizer.step()` 是怎样改到模型参数的？
- 冻结参数之后，BatchNorm 的统计量为什么还在变？
- 为什么 DataLoader 可能成为训练瓶颈？
- 恢复训练时只加载模型权重，会发生什么？

> [!NOTE] Java 经验参照：这一篇用得上的旧经验
> 文中在对应机制旁边给出参照：带上限的生产者—消费者队列之于 DataLoader，重启有状态服务之于恢复训练。每处都写明哪里对得上、哪里对不上。

### 6. Dispatcher 与算子系统

这一篇是从 PyTorch 使用者走向 PyTorch 源码阅读者的关键一步。

这一篇会以简单的 `add` 算子为入口，分析它的三个变体 `add`、`add_`、`add.out`，并讨论：

- Operator Schema；
- functional、in-place 和 out variant；
- Dispatcher；
- Dispatch Key；
- CPU、CUDA、Autograd、Meta 后端；
- ATen；
- Native Functions；
- TensorIterator；
- Composite Kernel；
- Meta Kernel；
- 算子代码生成；
- PrivateUse1 与新硬件接入：设备扩展登记什么、最小算子集合、回退 CPU 的代价。

核心问题是：

- 同一个算子为什么可以支持 CPU 和 CUDA？
- Dispatcher 根据什么选择实现？
- Autograd Kernel 与设备 Kernel 是什么关系？
- TensorIterator 如何处理广播和不同 stride？
- Meta Kernel 为什么可以在没有真实数据的情况下推断结果？
- PyTorch 为什么需要算子代码生成？
- 一块 PyTorch 源码里没有的加速卡，不改 PyTorch 源码怎样接进算子系统？缺的算子怎么办？

这一篇不从复杂的 Attention 算子开始，而是先通过简单算子建立 Dispatcher、ATen 和 Kernel 之间的关系，再把这套方法迁移到更复杂的算子。

### 7. C++ 扩展与自定义算子

这一篇从“阅读框架”走向“扩展框架”，讨论 Python 如何连接到 C++ 和 CUDA。

这一篇会覆盖：

- PyTorch C++ Extension；
- pybind11；
- ATen C++ API；
- `at::Tensor`；
- Tensor metadata；
- `data_ptr()`；
- CMake 与 Ninja；
- CPU 自定义算子；
- CUDA 自定义算子；
- 自定义 Autograd；
- 算子注册；
- ABI 和编译问题；
- Python 与 C++ 之间的数据传递。

实践项目分成四个阶段：

1. 阶段 1：用 Python 实现一个算子；
2. 阶段 2：用 C++ 实现 CPU 算子；
3. 阶段 3：用 CUDA 实现 GPU 算子；
4. 阶段 4：补充 Autograd、测试和 Benchmark。

这一篇的重点不是记住一套编译命令，而是理解：

```mermaid
%% 图：自定义算子从 Python API 到 Kernel 的路径
flowchart TB
    A["Python API"]
    P["pybind11 / Python Binding"]
    D["Dispatcher"]
    G["Autograd"]
    T["C++ Tensor"]
    M["Tensor metadata"]
    K["CPU / CUDA Kernel"]

    A -->|"myops.scale_shift"| P
    A -->|"torch.ops.myops.scale_shift"| D
    D --> G
    G -->|"再分发到 CPU / CUDA"| T
    P -->|"直接调用，不经过 Dispatcher"| T
    T --> M --> K
```

一个可用的自定义算子不能只在连续的 `float32` Tensor 上运行，还需要认真处理 dtype、device、stride、空 Tensor、生命周期、错误检查和 backward。

### 8. 编译执行与图优化

这一篇讨论 PyTorch 如何在保留 Eager Mode 灵活性的同时，通过编译器获得更高的执行效率。

这一篇会覆盖：

- FX Graph；
- Symbolic Tracing；
- Graph、Node、GraphModule；
- Graph Rewrite；
- TorchDynamo；
- Graph Break；
- Guard；
- Dynamic Shape；
- AOTAutograd；
- TorchInductor；
- Triton；
- 算子融合；
- 内存规划；
- 编译缓存。

贯穿全文的典型流程是：

```mermaid
%% 图：torch.compile 的典型流程
flowchart TB
    A["Python Model"] --> B["TorchDynamo"]
    B --> C["FX Graph"]
    C --> D["AOTAutograd"]
    D --> E["TorchInductor"]
    E --> F["Triton / C++ / Library Call"]
    F --> G["CPU / GPU"]
```

本篇会用一个刻意简单的函数贯穿全文：

```python title="贯穿《编译执行与图优化》全文的函数 f"
def f(x, weight, bias):
    y = x @ weight + bias
    if x.shape[0] > 64:
        return torch.relu(y)
    return torch.tanh(y)
```

一段直线的矩阵计算让编译器的前端、中端、后端各有事可做；一个依赖输入 shape 的 Python 分支则暴露了"从 Python 程序中捕获图"的全部难点。本篇会跟踪这个函数的四次调用——冷编译、热路径、shape 变化、走到另一条分支——分别发生了什么。

重点区分：

- Eager Mode 中立即执行的算子；
- FX 对程序的图表示；
- 编译器内部的中间表示；
- 最终执行的 CPU/CUDA Kernel。

还会重点解释 graph break、guard、动态 shape 和编译缓存，因为 `torch.compile()` 并不是把任意 Python 代码直接转换成 CUDA，而是尝试捕获其中可分析的计算部分。

### 9. 性能优化与调试

这一篇围绕一个核心问题展开：

> **如何判断一个 PyTorch 程序慢，以及如何定位它为什么慢？**

这一篇的重心是**性能模型**和**测量方法**，优化手段是模型推导出来的结论。它从一个事实出发——CPU 和 GPU 是两条通过队列连接的异步时间线——把性能问题分成两个维度：

- 时间维度：五类瓶颈
  - CPU 侧：Python-bound、Launch-bound
  - GPU 侧：Memory-bound、Compute-bound
  - 两侧之间：Sync-bound
- 空间维度：显存
  - 真的不够、碎片、泄漏、峰值

内部结构为：

- 第二至四章，度量：异步执行模型、Benchmark 方法、Profiler 与 Nsight
- 第五至七章，时间维度：五类瓶颈及各自的判断依据与处方
- 第八章，空间维度：显存的构成、Caching Allocator、碎片、峰值、泄漏与时空互换
- 第九章，完整案例：一个 Transformer block 的训练 step

这一篇会覆盖：

- CPU 与 CUDA 异步执行、CUDA Stream 与 CUDA Event；
- `torch.cuda.synchronize()` 与隐式同步点；
- `torch.utils.benchmark`、PyTorch Profiler、Nsight Systems、Nsight Compute；
- Kernel Launch 开销、CUDA Graphs；
- Memory Bandwidth、Compute Throughput、FLOPs、Arithmetic Intensity、Occupancy；
- 低精度（FP16、BF16、TF32）作为处方及其代价；
- CUDA Caching Allocator、`allocated` 与 `reserved`、显存碎片；
- 训练显存的构成与峰值；
- Activation Checkpointing 等时间与空间的互换。

所有性能结论都遵循同一套流程：

1. 建立基线；
2. 设计正确性测试；
3. 采集性能数据；
4. 定位瓶颈；
5. 修改实现；
6. 重新 Benchmark；
7. 确认没有性能回归。

优化时不仅要说明“快了多少”，还要说明：

- 节省的是计算、访存、同步还是 Kernel Launch；
- 是否增加了显存；
- 是否改变了数值精度；
- 是否只对特定输入 shape 有效；
- 是否把成本从运行时转移到了编译或初始化阶段。

### 10. 分布式 PyTorch

这一篇回答单卡放不下模型或跑不完数据之后的问题。它不按 API 组织（DDP 一章、FSDP 一章、张量并行一章），而是用一条主线把所有并行策略放进同一张表：

> **每种并行策略，都是对训练中的五类状态——数据、参数、梯度、优化器状态、激活值——各自做一个决定：复制还是分片。每个决定对应一种集合通信原语和一个通信时机；所有决定加起来，决定了显存占用和通信量。**

全文分三层，上层建在下层之上：

| 层 | 内容 |
|---|---|
| 运行时与工程 | torchrun 启动、数据切分、分布式 Checkpoint、多机拓扑、通信性能分析、hang 的排查 |
| 并行策略 | DDP、ZeRO / FSDP、TP、PP、CP、EP、多维组合 |
| 通信底座 | 进程 / Rank / 进程组、集合通信原语、NCCL、α + β 成本模型 |

Table: 《分布式 PyTorch》的三层结构

这一篇会覆盖：

- SPMD 执行模型、Process、Rank、World Size、Process Group、`DeviceMesh`；
- NCCL 与 Gloo；
- Broadcast、Reduce、AllReduce、AllGather、ReduceScatter、AllToAll、P2P；
- 通信成本模型：α + β、Ring 与 Tree、`algbw` 与 `busbw`；
- 通信的异步语义与通信/计算重叠；
- DDP：Reducer、Gradient Bucket、通信 hook；
- ZeRO 三阶段与 FSDP2：`fully_shard`、DTensor、分片单元、预取、HSDP；
- 张量并行（TP）：列/行切分、Megatron 式共轭算子、词表并行、Sequence Parallel；
- 流水线并行（PP）：GPipe、1F1B、交错调度、Zero Bubble、`torch.distributed.pipelining`；
- 上下文并行（CP）：Ring Attention、负载均衡；
- 专家并行（EP）：dispatch/combine、容量因子、负载均衡损失；
- 多维混合并行的组合原则，以及训练与推理的并行选择差异；
- 分布式 Checkpoint、多机拓扑、通信性能分析、hang 的排查与扩展效率。

完整案例把[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)的 Transformer block 训练 step 从 8 卡扩到 4 机 32 卡，逐步说明每一次扩展为什么要换并行策略，以及每一步的显存与通信账。

这一篇的重点不是罗列分布式 API，而是回答：

- 为什么需要通信？通信发生在 step 的哪个时刻？
- 每种策略的显存和通信量怎么自己算出来？
- 为什么按元素数算 FSDP 比 DDP 多 50% 通信量？为什么 TP 只能在节点内做？
- 什么时候该从数据并行换到模型并行，多种并行怎么组合？
- 为什么增加 GPU 数量不一定带来线性加速？

### 11. PyTorch 的工程体系：一次改动如何安全地到达用户

前十篇描述的都是一个已经存在、并且正确运行的系统。这一篇换一个问题：**它是怎么做到一直正确、一直可用的？**

> **一个框架的工程体系，就是一次改动从写下到进入用户生产环境所经过的全部关卡，以及每个关卡守住什么。**

全文沿着一次改动的生命周期走一遍：从写下改动开始，依次经过七个关卡。

| 关卡 | 涉及的内容 |
|---|---|
| ① 本地构建能跑 | 仓库地图、构建流程与 Codegen、Debug 构建、调试到 C++ |
| ② 结果正确 | 五种 oracle、OpInfo、设备与 dtype 泛化、gradcheck 内部、确定性 |
| ③ 没有变慢 | 微基准与指令数、TorchBench 与编译器看板、噪声与阈值 |
| ④ 审查与 CI 合入 | CI 分层、flaky 的流程化处理、审批、MergeBot 与回滚 |
| ⑤ 随版本发布 | 节奏与 release 分支、wheel 矩阵与 ABI、平台支持窗口 |
| ⑥ 用户升级不坏 | Python API 弃用周期、算子 Schema 的 BC/FC、C++ 稳定子集、state_dict 版本 |
| ⑦ 使用者跟随演进 | 版本策略、升级 playbook、兼容矩阵、nightly 与 RC |

Table: 一次改动的生命周期与关卡

前六关是框架维护者的视角，第七关是使用者的视角。七个关卡共同守住三件事：**正确性**（主要由 ②）、**性能**（主要由 ③）、**兼容性**（主要由 ⑥）；构建是一切验证的前提，合入与发布把验证变成强制的、自动的流程。

框架与应用的区别在于**组合爆炸**：两千多个算子 × 十几种 dtype × 多个后端 × 各种 shape 与 layout × 多种执行模式。这个事实塑造了数据驱动的 OpInfo 测试、分层的 CI，以及按稳定程度分级的接口面。

实践终点是把[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)的 `scale_shift` 算子（`myops` 项目）重新拿出来，让它走完这七关：复用 PyTorch 的测试基础设施、建立 Benchmark 基线与回归阈值、搭 CI 矩阵、守住 Schema 契约并完成一次向后兼容的演进、发布制品，最后站到使用者一侧看如何跟随 PyTorch 升级。


### 12. 系列总结与通关自测

最后一篇不讲新内容：把十一篇正文压成一张「问题 → 结论 → 必记数字」的表并逐篇回顾，拎出贯穿全系列的几条线与常见误区，然后给一套三段式通关自测——十道判断与计算、五道跨篇综合、若干道面试题，答案各自折叠，附「读过 / 掌握 / 能教人」的判据。各篇末尾的自测检验的是一篇读懂了没有，这一篇检验的是十一篇能不能连起来用；读完正文再做。

## 贯穿全系列的实践线

为了避免每一篇都停留在孤立的 `Foo`、`Bar` 和玩具代码上，系列用两条实践线把机制落到代码上。它们不追求重新实现 PyTorch，而是通过受控的简化实验和几个贯穿的例子，理解 PyTorch 的关键机制。

### 第一条：用简化实现理解机制

前半段用两个自己动手写的最小实现，把"看懂"变成"能复现"：

| 篇 | 最小实现 | 做什么 |
|---|---|---|
| [《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html) | 简化版 Tensor | 用 shape、stride、offset 实现索引、transpose 和 contiguous copy |
| [《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html) | Mini-Autograd | 用加法和乘法节点实现保存父节点、拓扑排序和反向传播 |

Table: 前半段的两个最小实现

### 第二条：贯穿后半段的三个例子

后半段用三个例子代替零散的代码片段。

第一个是刻意简单的自定义算子：

```text title="scale_shift 算子的定义"
scale_shift(x, alpha, beta) = alpha * x + beta
```

| 篇 | 任务 | 内容 |
|---|---|---|
| [《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html) | 实现它 | Python 契约 → C++ CPU → CUDA → Autograd 与 Meta，接入 Dispatcher |
| [《PyTorch 的工程体系》](/pytorch-engineering-system.html) | 发布它 | 把它所在的 myops 项目走完构建、正确性、性能、CI、发布、兼容、跟随演进七关 |

Table: 围绕 scale_shift 算子的两篇：实现它与发布它

第二个是一个带 shape 分支的小函数 `f`，只在《编译执行与图优化》里用；第三个是一段真实的训练负载——一个 Transformer block 的训练 step，从单卡优化一直扩到多机：

| 篇 | 对象 | 做什么 |
|---|---|---|
| [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html) | 带 shape 分支的小函数 `f` | 跟踪它的四次调用，看编译器前端、中端、后端和运行时各做了什么 |
| [《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html) | 一个 Transformer block | 以它的训练 step 为对象，走完基线 → 采集 → 归类 → 处方 → 优化报告 |
| [《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html) | 同一个 Transformer block | 从 8 卡扩到 4 机 32 卡，逐步换并行策略，算清每一步的显存与通信账 |

Table: 小函数 f 与 Transformer block 各用在哪一篇

[《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html)、[《训练系统》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)和[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)没有独立的实践项目：前两篇用同一个小模型，逐项看它的登记表、训练循环和中断恢复，后者以原生算子 `add` 的完整路径作为源码阅读的样例。

各篇实践的重心不同：简化实现关注机制是否复现，算子项目关注正确性测试与 Benchmark，案例章节关注测量方法与优化报告。共同的要求只有一条：**每个结论都能在代码或数据上验证，而不是停留在示意图。**

最终目标不是造出一个新的深度学习框架，而是能够从用户代码一路追踪到运行时和硬件，并能解释不同设计的收益与代价。


## 前置要求与说明

### 前置要求

建议读者具备：

- 一门静态类型语言的工程经验，Java、C++、Go 均可；
- 基本 Python 语法和面向对象基础；
- 基本的 Linux 命令行使用能力；
- 向量、矩阵、导数和链式法则的基础概念；
- 能够阅读简单的 C++ 代码。

不要求一开始就掌握：

- CUDA Kernel 编程；
- 分布式训练；
- 编译器原理；
- 深度学习框架源码；
- 某个具体模型的完整实现。

### 数学内容的安排

本系列不会先单独展开一整套机器学习数学课程，而是将必要数学放在对应机制旁边：

| PyTorch 主题 | 同步补充的数学 |
|---|---|
| Tensor | 向量、矩阵和维度 |
| Broadcasting | 维度对齐 |
| Linear | 矩阵乘法 |
| Loss | 函数与误差 |
| Autograd | 导数与链式法则 |
| Backward | 梯度和 Jacobian |
| Attention | 点积和 softmax |
| Distributed | 矩阵切分与通信 |

Table: 各 PyTorch 主题同步补充的数学

数学在这里的目标不是完成考试，而是回答：

- 这个 Tensor 的 shape 为什么是这样？
- 这个算子的计算量是多少？
- 梯度从哪里来？
- 为什么 batch size 会影响显存和吞吐？
- 为什么某种并行策略会减少显存，却增加通信？

### 版本基线

正文的源码链接、源码摘录和对行为的描述（默认值、签名、报错文字等）以 **PyTorch v2.16.0** 为准。正文中涉及某个版本才引入或行为发生变化的 API（例如 `torch.library.custom_op`、FSDP2 的 `fully_shard`、`torch.load` 的 `weights_only` 默认值）时，会在使用处随文标注版本。

vLLM 等推理类系列用的是 PyTorch v2.14.0，因为 vLLM v0.35.0 搭配的就是这一版；本系列讲 PyTorch 本身，用最新的稳定版。

文中的数字和输出分两类：

- **程序输出**（Tensor 的值、shape、stride、报错文字等）是实际运行的结果。运行时用的 PyTorch 不全是 v2.16.0，涉及的行为对照 v2.16.0 源码核对过；
- **延迟、吞吐、利用率**是示意：[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)和[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)的案例用它们说明数量级与比例关系，不是某台机器上的实测，读者应在自己的硬件上重新测量。明确标注为硬件规格的带宽、算力等不在此列。

PyTorch 的以下部分变化较快：

- AMP API；
- `torch.compile` 内部实现；
- `torch.export`；
- Triton 集成；
- 分布式训练 API；
- C++/CUDA 扩展构建方式；
- CUDA 与硬件后端支持。

因此，文章会区分两类内容：

- **长期稳定的机制**：Tensor metadata、Autograd、算子分发、通信原语等；
- **版本敏感的实现**：编译器内部路径、具体 API、构建命令和配置参数。

阅读时应以对应版本的官方文档和源码为准。机制和分析方法通常比某个版本的命令更持久。

### 关于 AI-Infra 本身

本系列聚焦 PyTorch 的编程模型、执行引擎、算子系统、编译器、性能和分布式运行时，不试图覆盖所有 AI-Infra 领域。以下内容与本系列紧邻，但不在范围内：

- **Python 语言本身**：CPython 的对象模型、GIL、异步、类型系统。本系列假设读者已经掌握，只在 Python 与 C++ 边界处涉及；
- **C++ 语言本身**：模板、RAII、静态注册等在源码阅读中反复出现的特性。本系列解释它们在 PyTorch 中的用途，不讲语言机制；
- **单个 CUDA Kernel 的内部优化**：访存合并、共享内存、Tensor Core 编程。[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)给出读懂一个 Kernel 所需的最小概念，[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)在系统层面判断瓶颈类型，Kernel 内部如何写到硬件极限不展开；
- **LLM 推理系统**：请求生命周期、Continuous Batching、KV Cache 管理、Prefill/Decode 分离、集群路由。本系列覆盖它们所依赖的模型计算、GPU 执行、显存和通信基础，不讨论 Serving 系统自身的设计。


## 章节目录

1. [PyTorch 整体介绍](/pytorch-overall-introduction.html)
2. [Tensor 与内存布局](/pytorch-tensor-and-memory-layout.html)
3. [自动求导与动态计算图](/pytorch-autograd-and-dynamic-computation-graph.html)
4. [`nn.Module`：登记、遍历与调用](/pytorch-nn-module-registration-traversal-and-call.html)
5. [训练系统：Optimizer、DataLoader 与 checkpoint](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)
6. [Dispatcher 与算子系统](/pytorch-dispatcher-and-operator-system.html)
7. [C++ 扩展与自定义算子](/extending-pytorch-cpp-extensions-and-custom-operators.html)
8. [编译执行与图优化](/pytorch-compilation-and-graph-optimization.html)
9. [性能优化与调试](/pytorch-performance-optimization-and-debugging.html)
10. [分布式 PyTorch](/pytorch-distributed-ddp-and-fsdp2.html)
11. [PyTorch 的工程体系：一次改动如何安全地到达用户](/pytorch-engineering-system.html)
12. [系列总结与通关自测](/deep-dive-into-pytorch-series-recap-and-self-test.html)


## 最终目标

读完这套系列之后，读者应该能够从以下代码出发：

```python title="读者应能从这三行出发"
output = model(inputs)
loss = criterion(output, targets)
loss.backward()
```

一路追问并回答：

1. Tensor 如何表示输入？（[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)）
2. Module 如何组织模型？（[《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html)）
3. Autograd 如何构建计算图？（[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)）
4. Dispatcher 如何选择算子？（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)）
5. 自定义算子如何接入 Dispatcher 与 Autograd？（[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)）
6. Compiler 如何对计算进行变换？（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）
7. Profiler 如何暴露瓶颈在哪里？（[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)）
8. Distributed Runtime 如何让多卡协同？（[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)）
9. Tests、Build 和 CI 如何保证系统可持续演进？（[《PyTorch 的工程体系》](/pytorch-engineering-system.html)）

最终的目标不是“会用 PyTorch”，而是具备下面三种能力：

1. **阅读能力**：能够读懂 PyTorch、训练框架和推理框架中的关键源码；
2. **诊断能力**：能够解释错误、显存增长、性能下降和分布式故障的原因；
3. **扩展能力**：能够设计、实现、测试和优化一个新的算子或运行时组件。

这正是从后端工程师走向 AI-Infra 工程师时，PyTorch 最值得深入学习的部分。

[^q0]: 靠分层：**Tensor**（数据 + 形状 / 步幅 / dtype / 设备 / 生命周期，Python 对象是 C++ `TensorImpl` 的句柄）表达数据；每个算子经 **Dispatcher** 按 Tensor 的 DispatchKeySet 选实现——Autograd key 上先记录 `grad_fn` 建图（**可求导**），再落到 CPU / CUDA / 第三方后端的 kernel（**可扩展**：新算子注册到同一张表，新硬件走 PrivateUse1）；**编译**（Dynamo 捕获整图 → AOTAutograd 拆前后向 → Inductor 生成融合 kernel）把逐算子分发整体换掉（**可优化**）；**分布式**对参数、梯度、优化器状态、激活、数据五类状态各做复制或分片，用集合通信在 stream 上与计算重叠（**可分布式**）。四种能力能叠加，因为都建立在同一个算子系统之上。
[^q1]: Python 的 `torch.add` 是 codegen 生成的 C++ 绑定（`torch/csrc/autograd/generated/python_torch_functions*.cpp`）：解析参数 → 调 `at::add` → 进入 **Dispatcher**，用两个输入 Tensor 的 DispatchKeySet 取最高优先级的 key：先到 Autograd key 的包装（codegen 生成的 `VariableType::add_Tensor`），若需要求导就创建 `AddBackward0` 节点、记下梯度要传给两个输入各自的哪个反向节点 → 重新分发到后端 key（CPU / CUDA）→ `TensorIterator` 处理广播、类型提升、内存布局 → 调用对应 kernel（CPU 向量化循环，或由 `gpu_kernel` 提交的 CUDA 逐元素 kernel）→ 结果 Tensor 带着 `grad_fn` 返回 Python。[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)沿这条路径逐层读源码。
[^q2]: 前向时每个需要求导的算子在 Dispatcher 的 Autograd 层记录一个 `Node`（`grad_fn`），保存反向需要的输入 / 输出，节点之间通过 `next_functions` 连成一张以输出为根的有向无环图；`loss.backward()` 从根节点出发，按拓扑序（引擎维护每个节点的依赖计数，就绪的入队、多设备多线程执行）对每个节点调用它的 `apply`——把上游传来的梯度乘上本算子的局部 Jacobian（链式法则的一步）——再把结果分发给下游节点，叶子 Tensor 的梯度累加进 `.grad`。因为图是在前向执行时**动态**记录的，每次 forward 建一张新图，Python 的 `if` / `for` 直接决定图长什么样，用完即释放。
