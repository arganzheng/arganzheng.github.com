---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（03）：自动求导与动态计算图"
subtitle: "Autograd and Dynamic Computation Graphs in PyTorch"
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-02-14
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)介绍了 Tensor 的核心模型：它不是一组孤立的数字，而是由 Storage、Shape、Stride、Storage Offset、dtype、device 和 layout 共同描述的一种数据抽象。

但 Tensor 只有数据和布局，还不能完成模型训练。训练还需要回答一个问题：

> **模型输出发生变化时，参数应该沿着什么方向、以多大的幅度变化？[^q0]**

这需要计算梯度。PyTorch 通过 Autograd 把数学上的求导过程变成了一个可以执行的运行时系统：

1. Tensor 运算
2. 动态记录运算关系
3. 形成计算图
4. 从结果反向遍历
5. 计算并累积梯度
6. Optimizer 更新参数

初学者通常只需要记住：

```python title='初学者记住的两行：backward 与 step'
loss.backward()
optimizer.step()
```

但 AI-Infra 工程师还需要理解：

- `requires_grad` 决定了什么？[^q1]
- leaf Tensor 和 non-leaf Tensor 有什么区别？[^q2]
- `grad_fn` 指向什么？[^q3]
- 梯度为什么会累积？[^q4]
- 计算图什么时候创建，什么时候释放？[^q5]
- 为什么保存一个 Tensor 可能让整张图无法回收？[^q6]
- `detach()`、`no_grad()` 和 `inference_mode()` 有什么区别？[^q7]
- 自定义算子如何向 Autograd 提供 backward？[^q8]
- 为什么某些 in-place 操作会破坏反向传播？[^q9]

## 一、总览：从数学求导到运行时系统

本文**从数学走到运行时**：第二章讲反向传播要算的东西（链式法则、VJP）；第三到第六章讲 PyTorch 怎样在运行时把它做出来——forward 边算边建图，图上的节点和属性，`backward()` 沿图走回参数，图为反向保存了哪些值、活多久；第七、八章讲怎样控制和扩展这套机制；第九章用一个 Mini-Autograd 复现它，第十章整理出错时的排查顺序。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从链式法则到运行时的计算图、反向执行与保存值，再到控制、扩展、复现与排查
flowchart TB
    C2["<b>从数学求导到自动求导（第二章）</b><br/>• 链式法则<br/>• Jacobian 与 VJP<br/>• 输入和参数的梯度<br/>• 为什么从标量 Loss 往回走"]
    subgraph RT["运行时：建图、反向与保存值（第三至六章）"]
        direction TB
        C3["<b>动态计算图（第三章）</b><br/>• forward 边算边建图<br/>• 每次 forward 一张新图"]
        C4["<b>图上的属性（第四章）</b><br/>• requires_grad<br/>• leaf 与 non-leaf<br/>• grad_fn 与 AccumulateGrad"]
        C5["<b>backward 与梯度累积（第五章）</b><br/>• 一次 backward 的过程<br/>• .grad 默认累积、zero_grad<br/>• 多次 backward 与图的释放"]
        C6["<b>保存值与生命周期（第六章）</b><br/>• backward 为什么要保存中间值<br/>• 保存输出可能留住整张图<br/>• saved_tensors_hooks"]
        C3 -- "图由哪些 Tensor 属性决定" --> C4
        C4 -- "沿 grad_fn 走回 leaf" --> C5
        C5 -- "反向用到的值存了多久" --> C6
    end
    subgraph CTRL["控制与扩展（第七、八章）"]
        direction TB
        C7["<b>梯度控制（第七章）</b><br/>• detach()、no_grad()、inference_mode()<br/>• 与 model.eval() 的区别"]
        C8["<b>自定义 autograd.Function（第八章）</b><br/>• save_for_backward<br/>• 多输入与不可导输入<br/>• 用 gradcheck 验证"]
        C7 -- "内置公式不够时自己写反向" --> C8
    end
    C9["<b>Mini-Autograd（第九章）</b><br/>• Value 节点、加法与乘法<br/>• 拓扑排序与 backward"]
    C10["<b>常见问题与排查（第十章）</b><br/>• 链路没接上或被切断<br/>• 保存值被 in-place 改了<br/>• 梯度没清、图已释放"]
    C2 -- "VJP 在运行时记在哪里" --> C3
    C6 -- "怎样少建图、少存值" --> C7
    C8 -- "用一个小系统复现全部机制" --> C9
    C9 -- "回到 PyTorch 的报错" --> C10
    classDef math fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef runtime fill:#fde7c8,stroke:#c98a00,color:#222
    classDef ctrl fill:#f3e5f5,stroke:#8e24aa,color:#222
    classDef mini fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef debug fill:#f4f4f4,stroke:#888,color:#222
    class C2 math
    class C3,C4,C5,C6 runtime
    class C7,C8 ctrl
    class C9 mini
    class C10 debug
```

**说明**：

- **从数学求导到自动求导**：每一步运算只需算「上游梯度乘本步 Jacobian」（VJP），不必构造 Jacobian；同一步既得到输入的梯度，也得到参数的梯度。Loss 是一个数、参数有很多个，所以从它往回走（[第二章](#二从数学求导到自动求导)）。
- **动态计算图**：Eager 模式下 forward 每执行一个需要梯度的算子就记一个反向节点，图随执行动态生成（[第三章](#三动态计算图每次执行都记录一条新路径)）。
- **图上的属性**：`requires_grad` 决定是否记录，leaf 是反向的终点，`grad_fn` 把 non-leaf 接到反向节点上（[第四章](#四requires_gradleaf-tensor-与-grad_fn)）。
- **backward 与梯度累积**：Engine 从 `loss.grad_fn` 逆序执行节点，梯度累加到 leaf 的 `.grad`，因此每个 step 要清零；图在 backward 后默认释放（[第五章](#五backward反向传播与梯度累积)）。
- **保存值与生命周期**：节点为算 VJP 保存 forward 的输入或输出，它们是训练显存里随 batch 增长的部分（[第六章](#六计算图中的保存值与生命周期)）。
- **梯度控制**：`detach()` 切断一个 Tensor，`no_grad()` 与 `inference_mode()` 在一段代码里关闭记录，`model.eval()` 管的是另一件事（[第七章](#七detachno_grad-与-inference_mode)）。
- **自定义 `autograd.Function`**：自己写 forward 和 backward，决定保存什么（[第八章](#八自定义-autogradfunction)）。
- **Mini-Autograd**：用 Python 标量复现节点、拓扑排序和反向累加（[第九章](#九实现一个-mini-autograd)）。
- **常见问题与排查**：按一张七步的表依次排查典型报错和梯度异常（[第十章](#十autograd-常见问题与排查方法)）。

一个训练 step 里，Autograd 涉及的对象连成一个环：forward 一边算数值一边建反向节点，`loss.backward()` 让引擎沿这些节点走回参数，梯度落在参数的 `.grad` 上，Optimizer 读它更新参数，下一个 step 再建一张新图。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：一个训练 step 里 Autograd 的对象与流转
flowchart TB
    LEAF["<b>需要梯度的 leaf Tensor（模型参数）（第四章）</b><br/>requires_grad=True，grad_fn 为 None"]
    OP["<b>forward 的算子执行（第三章）</b><br/>x * x、relu、sum，立即算出数值"]
    OUT["<b>non-leaf Tensor，直到 loss（第四章）</b><br/>grad_fn 指向创建它的反向节点"]
    NODE["<b>反向节点 Node（第二章）</b><br/>• MulBackward0、SumBackward0 等<br/>• 知道这一步的 VJP 怎么算"]
    SAVED["<b>SavedVariable（第六章）</b><br/>反向要用的 forward 输入或输出"]
    ENGINE["<b>Engine（第五章）</b><br/>从 loss.grad_fn 出发，逆序执行各节点"]
    ACC["<b>AccumulateGrad（第四章）</b><br/>每个需要梯度的 leaf 对应一个，是图的终点"]
    GRAD["<b>leaf 的 .grad（第五章）</b><br/>各路梯度累加在这里"]
    OPT["<b>Optimizer</b><br/>step 读 .grad 更新参数，zero_grad 清空"]

    LEAF --> OP --> OUT
    OP -. "记录：输入需要梯度，且没有被 no_grad、inference_mode 关闭（第七章）" .-> NODE
    OUT -. "grad_fn" .-> NODE
    NODE -->|"持有"| SAVED
    OUT -->|"loss.backward()"| ENGINE
    ENGINE -->|"逐个调用，用完释放它的 SavedVariable"| NODE
    NODE -->|"next_functions：一路连到 leaf"| ACC
    ACC -->|"写入"| GRAD
    GRAD --> OPT
    OPT -->|"更新参数，进入下一个 step"| LEAF

    classDef tensor fill:#e3f2fd,stroke:#1565c0;
    classDef gradfn fill:#fff3e0,stroke:#ef6c00;
    classDef run fill:#ede7f6,stroke:#5e35b1;
    class LEAF,OUT,GRAD tensor;
    class NODE,SAVED,ACC gradfn;
    class OP,ENGINE,OPT run;
```

- **leaf Tensor**：没有 `grad_fn` 的 Tensor，也就是不由"被 Autograd 记录的运算"产生的 Tensor。它分两种：`requires_grad=True` 的 leaf（模型参数都是）是反向传播的终点，梯度最终写到它的 `.grad` 上；`requires_grad=False` 的 leaf（输入数据、标签）不参与反向传播，`.grad` 一直是 `None`。图里画的是前一种。
- **non-leaf Tensor**：运算的结果，forward 执行到那一行时产生。它的 `grad_fn` 指向一个反向节点；`loss` 是最后一个 non-leaf。
- **反向节点（`Node`）**：forward 每执行一个需要梯度的算子就创建一个，C++ 基类是 `torch/csrc/autograd/node.h` 的 `Node`。内置算子的节点由 `tools/autograd/derivatives.yaml` 里的公式生成，自定义算子的节点调用 `autograd.Function.backward`（第八章）。节点之间用 `next_functions` 连接，这些节点和边就是计算图。
- **`SavedVariable`**：节点为了算 VJP 而保存的 forward 输入或输出（激活值）。它从 forward 活到 backward 用完，是训练显存里随 batch 增长的那部分；in-place 报错也来自它的版本检查（第十章）。
- **Engine**：`loss.backward()` 进入 `torch/csrc/autograd/engine.cpp` 的 `Engine::execute`。它从 `loss.grad_fn` 出发，按依赖关系逆序调用每个节点，把上游梯度变成传给下一个节点的梯度。
- **`AccumulateGrad` 与 `.grad`**：leaf 自己的 `grad_fn` 是 `None`，但每个需要梯度的 leaf 在反向图里对应一个 `AccumulateGrad` 节点，用到它的算子节点通过 `next_functions` 指向这个节点。它把传到这里的梯度累加（`+=`）到 leaf 的 `.grad`。`.grad` 一直留在参数上，直到 `zero_grad()` 清掉。
- **Optimizer**：不属于 Autograd，只读 `.grad`。图和保存值在 backward 后释放，`.grad` 和参数留下来。

本文的章节安排：

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 从数学求导到自动求导 | 梯度、链式法则、Jacobian 与 VJP、参数的梯度、三步连起来算、为什么从 Loss 往回走 |
| 三 | 动态计算图 | 计算图是什么、Eager 下如何动态创建、每次 forward 都是新图 |
| 四 | `requires_grad`、Leaf Tensor 与 `grad_fn` | 三个核心属性各决定什么、与 Parameter 的关系 |
| 五 | `backward()`：反向传播与梯度累积 | 一次 backward 的过程、梯度累积、`zero_grad`、图的释放 |
| 六 | 计算图中的保存值与生命周期 | saved tensors、保存输出等于保存整张图、`saved_tensors_hooks` |
| 七 | `detach()`、`no_grad()` 与 `inference_mode()` | 三种梯度控制方式的区别，以及和 `model.eval()` 的区别 |
| 八 | 自定义 `autograd.Function` | `save_for_backward`、多输入与不可导输入、用 gradcheck 验证 |
| 九 | 实现一个 Mini-Autograd | Value 节点、加法与乘法、为什么要拓扑排序、backward |
| 十 | Autograd 常见问题与排查方法 | 几类典型报错与梯度异常 |
| 十一 | 本文小结 |  |
| 十二 | 自测 | 8 道题 |

Table: 本文的章节安排

## 二、从数学求导到自动求导

### 1. 梯度解决什么问题？

假设有一个非常简单的函数 `y = x²`。当 `x = 3` 时，`y = 9`。如果希望调整 `x` 让 `y` 变小，就需要知道 **`y` 对 `x` 的变化有多敏感**。这个敏感程度就是导数 `dy/dx = 2x`；当 `x = 3` 时，`dy/dx = 6`。如果目标是最小化 `y`，就可以沿着负梯度方向调整 `x`：`x_new = x - learning_rate × gradient`。

神经网络中的参数通常有数百万甚至数十亿个，手工为每个参数推导和实现梯度是不现实的。Autograd 的任务就是自动完成这个过程。

### 2. 链式法则

上一节的 `y = x²` 一步就算完了导数。但神经网络不是一步：输入先过第一层、结果再过第二层、再过 loss——几十层函数**套在一起**，loss 对第一层参数的导数没有现成公式可查。链式法则回答的就是"套起来的函数怎么求导"：把每一层自己的导数（局部导数，每层都容易算）**相乘**，就是整条链的导数。有了它，不管套多少层，只要每种基本运算会算自己那一小步，整体就能算出来——这正是 Autograd 能自动化的前提。

对于复合函数 `z = f(y)`、`y = g(x)`，有 `dz/dx = dz/dy × dy/dx`。例如 `y = x²`、`z = 3y + 1`，可以拆成：

```text title='按链式法则拆开算出 dz/dx = 6x'
dz/dy = 3
dy/dx = 2x

dz/dx = 3 × 2x = 6x
```

这正是反向传播的基本结构：从结果开始，沿着计算关系反向应用局部导数——先拿到 `dz/dy = 3`，再乘上 `dy/dx = 2x`。为什么从结果往回走，而不是从输入往前走，[第 3.8 小节](#38-为什么从-loss-往回走)用同一个例子把两个方向各走一遍。

### 3. 从标量到向量

上一节的链式法则里，`x`、`y`、`z` 都是一个数，每一步的导数也是一个数。实际模型里一步运算的输入和输出都是向量或 Tensor。这一节用一个能手算的例子回答五个问题：

1. 输入、输出都有多个分量时，这一步的"导数"是什么？（Jacobian）
2. 反向传播走到这一步时，手上已经有什么？（上游梯度 `v`）
3. 这一步要算出什么、实际怎么算？（VJP，`v` 乘 Jacobian）
4. 参数 `W` 的梯度从哪里来？
5. 多步运算怎么连起来，为什么从 loss 往回走？

结论先放在前面：**反向传播的每一步，输入是"loss 对这一步输出的梯度"，输出是"loss 对这一步输入的梯度"；这一步有参数时，参数也算输入，一起得到它的梯度。每个梯度都和它对应的 Tensor 同形，中间不需要把完整的导数表存下来。**

#### 3.1 例子：3 个输入、2 个输出

取线性变换 `y = W x`：

```python title='3 个输入、2 个输出：y = W x'
import torch

W = torch.tensor([[1., 2., 3.],
                  [4., 5., 6.]])
x = torch.tensor([1., 0., -1.], requires_grad=True)

y = W @ x
print(y)  # tensor([-2., -2.], grad_fn=<MvBackward0>)
```

> [!NOTE] MvBackward0 是什么
> `Mv` 是 matrix-vector，矩阵乘向量。`@` 会按两边的维度数转给不同的算子（[`matmul` 源码](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/LinearAlgebra.cpp#L2050-L2057)），`grad_fn` 的名字跟着算子走：
>
> | 写法 | 实际调用的算子 | `grad_fn` |
> |---|---|---|
> | 1 维 `@` 1 维 | `dot` | `DotBackward0` |
> | 2 维 `@` 1 维（本例） | `mv` | `MvBackward0` |
> | 2 维 `@` 2 维 | `mm` | `MmBackward0` |
> | 3 维 `@` 3 维 | `bmm`，前后各有一步调整形状 | `UnsafeViewBackward0`，沿 `next_functions` 往前一个是 `BmmBackward0` |
> | `nn.Linear`，输入 2 维、带 bias | `addmm`（[源码](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/Linear.cpp#L112)） | `AddmmBackward0` |
>
> 名字的组成是"算子名 + `Backward` + 编号"。编号用来区分同名算子的不同重载，按它们在 `derivatives.yaml` 里出现的顺序从 0 排起（[生成代码](https://github.com/pytorch/pytorch/blob/v2.16.0/tools/autograd/load_derivatives.py#L730-L736)）。例如 `x.sum()` 是 `SumBackward0`，`x.sum(0)` 用的是带 `dim` 参数的重载，是 `SumBackward1`。`mv` 只有一个重载，所以是 0。

把矩阵乘法按分量写开，就是两个普通的算式：

```text title='按分量写开的两个算式'
y[0] = 1·x[0] + 2·x[1] + 3·x[2]
y[1] = 4·x[0] + 5·x[1] + 6·x[2]
```

后面几小节都用这个例子。

#### 3.2 Jacobian：这一步运算的完整导数表

一个输入、一个输出时，导数是一个数。现在有 2 个输出、3 个输入，"某个输出对某个输入的导数"一共有 `2 × 3 = 6` 个。例如 `x[1]` 增加 1，`y[0]` 增加 2、`y[1]` 增加 5，所以 `∂y[0]/∂x[1] = 2`、`∂y[1]/∂x[1] = 5`。把 6 个数按"行是输出、列是输入"排成一张表，这张表叫 **Jacobian**（雅可比矩阵），记作 `J`：

| | `x[0]` | `x[1]` | `x[2]` |
|---|---:|---:|---:|
| `y[0]` | 1 | 2 | 3 |
| `y[1]` | 4 | 5 | 6 |

Table: y = W x 的 Jacobian：第 i 行第 j 列是 ∂y[i] / ∂x[j]，这个例子里它正好等于 W

一般地，`y` 有 `m` 个分量、`x` 有 `n` 个分量，`J` 是 `m × n` 的矩阵，`J[i, j] = ∂y[i] / ∂x[j]`。PyTorch 可以把这张表直接算出来，结果和上表一致：

```python title='用 torch.autograd.functional.jacobian 算出整张表'
J = torch.autograd.functional.jacobian(lambda t: W @ t, x)
print(J)
# tensor([[1., 2., 3.],
#         [4., 5., 6.]])
```

这张表的问题是大。一个 `[4096] → [4096]` 的线性层，Jacobian 是 `4096 × 4096`，约 1677 万个数，**一个样本、一层**就 64 MB（float32）。每层都存一张这样的表，训练跑不动。

#### 3.3 上游梯度 `v`：走到这一步时手上已有的东西

`y` 不是终点，它后面还接着别的运算，最后得到一个标量 loss，记作 `L`。反向传播从 `L` 往回走，先经过后面那些运算，再走到 `y = W x` 这一步。走到这里时，后面的运算已经把 **`L` 对 `y` 的梯度**算好并传了回来。这个梯度记作 `v`：

```text title='上游梯度 v 的定义'
v[i] = ∂L/∂y[i]
```

`v` 和 `y` 同形，这个例子里有 2 个数。因为它是从后面传回来的，所以叫**上游梯度**。

这个例子里假设 `v = (10, 1)`，意思是：`y[0]` 增加 1，`L` 增加 10；`y[1]` 增加 1，`L` 增加 1。

| 符号 | 含义 | 形状（本例） | 从哪里来 |
|---|---|---|---|
| `x` | 这一步运算的输入 | 3 | 前向 |
| `y` | 这一步运算的输出 | 2 | 前向 |
| `J` | 这一步运算的 Jacobian，`J[i, j] = ∂y[i]/∂x[j]` | `2 × 3` | 由这一步运算本身决定 |
| `L` | 最终的标量 loss | 一个数 | 整个计算的最后一步 |
| `v` | 上游梯度，`v[i] = ∂L/∂y[i]` | 2，和 `y` 同形 | 反向传播中，后面的运算传回来 |

Table: 这一节用到的符号

#### 3.4 VJP：这一步要算的是 `v` 乘 `J`

这一步的任务是：已知 `v`（`L` 对 `y` 的梯度），算出 **`L` 对 `x` 的梯度**。它和 `x` 同形，只有 3 个数。

先算 `L` 对 `x[0]` 的梯度。`x[0]` 通过两条路影响 `L`：一条经过 `y[0]`，一条经过 `y[1]`。每条路各用一次上一节的链式法则，把两段导数相乘：

```text title='每条路上的链式法则'
经过 y[0]：∂L/∂y[0] × ∂y[0]/∂x[0] = v[0] × J[0, 0]
经过 y[1]：∂L/∂y[1] × ∂y[1]/∂x[0] = v[1] × J[1, 0]
```

`L` 对 `x[0]` 的梯度是两条路相加。代入 `v = (10, 1)` 和 `J` 的第一列 `(1, 4)`：

```text title='x[0] 影响 L 的两条路：代入数字'
x[0] → y[0] → L：  v[0] × J[0, 0] = 10 × 1 = 10
x[0] → y[1] → L：  v[1] × J[1, 0] =  1 × 4 =  4
                           ∂L/∂x[0] = 合计   14
```

`x[1]`、`x[2]` 同理，把 `J` 的第一列换成第二、第三列，得到 `10 × 2 + 1 × 5 = 25` 和 `10 × 3 + 1 × 6 = 36`。把"每条路相乘、所有路相加"写成一个式子：

```text title='L 对 x[j] 的梯度：对所有输出 i 求和'
∂L/∂x[j] = Σᵢ ∂L/∂y[i] × ∂y[i]/∂x[j] = Σᵢ v[i] × J[i, j]
```

上面的每一条路就是这个求和式里的一项。右边就是"`v` 乘矩阵 `J`"的第 `j` 个分量：

![v 乘 Jacobian 的每一列，得到和 x 同形的 3 个数（14, 25, 36）；右侧对比 Jacobian 和这个乘积的大小](/img/in-post/pytorch-autograd-jacobian-vs-vjp.svg)

这个乘积叫 **Vector-Jacobian Product（VJP，向量–Jacobian 积）**，数学上写作 `vᵀJ`。`ᵀ`（转置）只是书写约定：数学上向量默认写成一列，`2 × 1` 的 `v` 不能放在 `2 × 3` 的 `J` 左边相乘，转置成一行（`1 × 2`）才能乘，结果 `1 × 3` 正好是 `x` 的 3 个分量。有的教材写成 `Jᵀv`，得到的是同样 3 个数，只是排成一列。PyTorch 的一维 Tensor 不区分行和列，代码里直接写 `v @ W`。

用 PyTorch 验证。`backward()` 的参数就是上游梯度 `v`；它本身返回 `None`，算出的结果写在 `x.grad` 里：

```python title='把 v 传给 backward()：x.grad 等于 v 乘 J'
v = torch.tensor([10., 1.])
y.backward(v)

print(x.grad)  # tensor([14., 25., 36.])
print(v @ W)   # tensor([14., 25., 36.])
```

#### 3.5 同一步还要算参数 `W` 的梯度

训练要更新的是 `W`，不是 `x`。`y = W x` 有两个输入，`x` 和 `W`，上一小节只算了 `x` 那一份。`W` 的梯度用同样的办法算：找出 `W[i, j]` 影响 `L` 的路，把路上的导数相乘。

`W[i, j]` 只出现在 `y[i]` 的算式里，乘的是 `x[j]`，所以只有一条路：

```text title='W[i, j] 影响 L 的唯一一条路'
W[i, j] → y[i] → L

∂L/∂W[i, j] = ∂L/∂y[i] × ∂y[i]/∂W[i, j] = v[i] × x[j]
```

写成循环就是 `v` 和 `x` 逐对相乘：

```python title='W 的梯度写成循环'
v = [10, 1]
x = [1, 0, -1]
grad_W = [[0] * 3 for _ in range(2)]

for i in range(2):          # W 的行，对应 y[i]
    for j in range(3):      # W 的列，对应 x[j]
        grad_W[i][j] = v[i] * x[j]

print(grad_W)   # [[10, 0, -10], [1, 0, -1]]
```

![参数 W 的梯度：上游梯度 v = (10, 1) 与输入 x = (1, 0, −1) 逐对相乘，得到和 W 同形的 2 × 3 个数](/img/in-post/pytorch-autograd-and-dynamic-computation-graph-w-grad.svg)

**说明**：

- 橙色一行都乘 `v[0] = 10`，蓝色一行都乘 `v[1] = 1`。
- 中间一列全是 0，因为 `x[1] = 0`：这个输入是 0，`W[0, 1]`、`W[1, 1]` 变一点点，`y` 不变。

用 PyTorch 验证，一次 `backward()` 同时得到两份梯度：

```python title='一次 backward 得到 x 和 W 两份梯度'
W = torch.tensor([[1., 2., 3.],
                  [4., 5., 6.]], requires_grad=True)
x = torch.tensor([1., 0., -1.], requires_grad=True)

y = W @ x
print(y.grad_fn._saved_self is W, y.grad_fn._saved_vec is x)   # True True

y.backward(torch.tensor([10., 1.]))
print(x.grad)   # tensor([14., 25., 36.])
print(W.grad)
# tensor([[ 10.,   0., -10.],
#         [  1.,   0.,  -1.]])
```

算 `x` 的梯度要用 `W`，算 `W` 的梯度要用 `x`。前向结束后这两个 Tensor 还要用到，所以反向节点把它们都存了下来，就是第一行打印的 `_saved_self` 和 `_saved_vec`。真实模型里，`x` 是上一层的输出，每一层都要为反向留着它，[第六章](#六计算图中的保存值与生命周期)讲的激活值就是这么来的。

#### 3.6 实现：每种运算直接算出 `vᵀJ`，不构造 `J`

VJP 的定义里有 `J`，但**计算**它时不需要先在内存里构造一个 `m × n` 的矩阵再做乘法：

- `J` 在数学上一直存在，它长什么样由这种运算的公式决定。
- 实现上，每种运算都有一条专门的反向公式：输入是上游梯度 `v`，输出就是 `vᵀJ` 的结果。这条公式是把 `J` 的结构代进 `vᵀJ` 化简得到的，执行时只用到手上已有的 Tensor。

线性变换 `y = W x` 是最特殊的一种：它的 `J` 就是 `W`，而 `W` 本来就在内存里，反向直接拿 `W` 来乘，就是 3.4 里的 `v @ W`。

多数运算的 `J` 不是某个现成的 Tensor。以 ReLU 为例，把它的 `J` 真的算出来：

```python title='ReLU 的 Jacobian：一个对角矩阵，绝大部分是 0'
x2 = torch.tensor([1., -2., 3.], requires_grad=True)
print(torch.autograd.functional.jacobian(torch.relu, x2))
# tensor([[1., 0., 0.],
#         [0., 0., 0.],
#         [0., 0., 1.]])
```

`y[i]` 只依赖 `x[i]`，所以只有对角线上可能不是 0：`x[i] > 0` 的位置是 1，其余是 0。`v` 乘这样一个对角矩阵，等于 `v` 的每个分量各乘对角线上对应的那个数。所以反向只需要 `v` 逐元素乘一个 0/1 掩码，这个 `3 × 3` 的矩阵从头到尾没有出现：

```python title='ReLU 的反向：上游梯度逐元素乘 0/1 掩码'
y2 = torch.relu(x2)
y2.backward(torch.tensor([5., 6., 7.]))

print(x2.grad)  # tensor([5., 0., 7.])   x2[1] < 0，这一位的梯度被挡住
```

输入有 4096 个分量时，差别是 1677 万个数的矩阵对 4096 个数的掩码。

| 运算 | Jacobian 的样子 | 反向时实际算什么 | 用到的已有 Tensor |
|---|---|---|---|
| 线性变换 `y = W x`，对 `x` | 就是 `W`（`m × n`） | `v` 乘 `W`，代价与前向同阶 | `W` |
| 线性变换 `y = W x`，对 `W` | `m × mn`，第 `i` 行只有 `W[i, :]` 对应的 `n` 个位置不是 0，值是 `x` | `v` 和 `x` 逐对相乘 | `x` |
| 逐元素运算 `y = relu(x)` | `n × n` 对角矩阵：`x[i] > 0` 的位置是 1，其余是 0 | `v` 逐元素乘 0/1 掩码 | 前向的输出 `y`（用来判断哪些位置大于 0） |
| 求和 `y = x.sum()` | `1 × n`，全是 1 | 把标量 `v` 复制成 `x` 的形状 | 无，只需要 `x` 的 shape |

Table: 三种运算的 Jacobian 与反向时实际执行的计算

PyTorch 把每个算子的这条公式写在 [`tools/autograd/derivatives.yaml`](https://github.com/pytorch/pytorch/blob/v2.16.0/tools/autograd/derivatives.yaml) 里。上表对应的条目如下，`grad` 就是上游梯度 `v`：

```yaml title='derivatives.yaml 里这三种运算的反向公式（节选）'
- name: mv(Tensor self, Tensor vec) -> Tensor      # y = W x，self 是 W，vec 是 x
  self: grad.ger(vec.conj())                       # 对 W 的梯度：v 和 x 逐对相乘
  vec: self.conj().t().mv(grad)                    # 对 x 的梯度：W 转置后乘 v

- name: relu(Tensor self) -> Tensor
  self: threshold_backward(grad, result, 0)        # result 是前向输出，大于 0 的位置保留 grad

- name: sum(Tensor self, *, ScalarType? dtype=None) -> Tensor
  self: grad.expand_symint(self.sym_sizes())       # 把 grad 扩成 self 的形状
```

`mv` 有两个输入，所以有两行公式。`ger` 是外积，也就是 3.5 的逐对相乘；`conj()` 是取共轭，对实数没有影响。`vec` 那一行写的是 `Wᵀv`，就是 3.4 说的 `Jᵀv` 写法。[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)会讲这个文件怎样参与算子定义。

#### 3.7 连起来走一遍

前面只看了一步，`v` 是假设的。多步运算连起来时，每一步的上游梯度就是后一步算出来的结果：

![一串运算的前向与反向：反向从 1 出发，每一步用上游梯度乘本步的 Jacobian，得到传给前一步的梯度，同时得到本步参数的梯度](/img/in-post/pytorch-autograd-and-dynamic-computation-graph-vjp-chain.svg)

图里每一步都带参数；没有参数的运算（平方、求和、ReLU）只往前一步传，没有下面那个框。

把例子接成三步，算到一个真正的标量：

| 运算 | 结果 |
|---|---|
| `y = W x` | `(1×1 + 2×0 + 3×(-1), 4×1 + 5×0 + 6×(-1)) = (-2, -2)` |
| `z = y²`，逐个平方 | `(4, 4)` |
| `L = z[0] + z[1]` | `8` |

Table: 三步运算的前向

![三步运算的前向与反向数值：起点 1，经过 (1, 1)、(−4, −4)，得到 x.grad 和 W.grad；绿线是反向要用的前向值](/img/in-post/pytorch-autograd-and-dynamic-computation-graph-two-steps.svg)

反向的每一步：

| 步骤 | 经过的运算 | 上游梯度 | 怎么算 | 得到 |
|---|---|---|---|---|
| ① | 起点 | 无 | `L` 对自己的导数 | `∂L/∂L = 1` |
| ② | `L = z[0] + z[1]` | `1` | 两个加数的导数都是 1，把 1 复制两份 | `∂L/∂z = (1, 1)` |
| ③ | `z = y²` | `(1, 1)` | 逐个乘 `2y = (-4, -4)` | `∂L/∂y = (-4, -4)` |
| ④ | `y = W x`，对 `x` | `(-4, -4)` | `-4×1 + -4×4 = -20`<br/>`-4×2 + -4×5 = -28`<br/>`-4×3 + -4×6 = -36` | `x.grad = (-20, -28, -36)` |
| ④ | `y = W x`，对 `W` | `(-4, -4)` | `v[i] × x[j]`，每行都是 `-4 × (1, 0, -1)` | `W.grad` 两行都是 `(-4, 0, 4)` |

Table: 三步运算的反向：每一步的上游梯度、算式和结果

跟着橙色走一遍：`y[0] = -2` 平方得 `z[0] = 4`；反向时 `z[0]` 收到 1，乘 `2 × (-2)` 得 `-4`，再乘 `x` 得到 `W.grad` 的第一行。`-4` 的意思是 `y[0]` 每增加 1，`L` 大约减少 4。

```python title='用 PyTorch 验证三步运算的每个梯度'
W = torch.tensor([[1., 2., 3.],
                  [4., 5., 6.]], requires_grad=True)
x = torch.tensor([1., 0., -1.], requires_grad=True)

y = W @ x
z = y ** 2
L = z.sum()

y.retain_grad()   # 中间结果的梯度默认不保留，第四章第 3 节讲
z.retain_grad()
L.backward()

print(z.grad)     # tensor([1., 1.])
print(y.grad)     # tensor([-4., -4.])
print(x.grad)     # tensor([-20., -28., -36.])
print(W.grad)
# tensor([[-4., -0.,  4.],
#         [-4., -0.,  4.]])
```

`-0.` 是 `-4 × 0` 的浮点结果，和 0 相等。

#### 3.8 为什么从 loss 往回走

链式法则只说把各步的导数相乘，没有规定从哪头开始乘。从前往后也能算：让一个输入变动一点，逐步算出后面每个量跟着变多少，走到 `L` 就得到 `L` 对这个输入的导数。

两个方向的差别在于**走一遍能得到什么**：

| 方向 | 走一遍得到 | 要得到全部梯度 |
|---|---|---|
| 从前往后 | 所有输出对**一个**输入的导数 | 有多少个输入，就走多少遍 |
| 从后往前 | **一个**输出对所有输入的导数 | 有多少个输出，就走多少遍 |

Table: 两个方向各走一遍能得到什么

上一小节的 `W` 有 6 个数，`L` 只有 1 个数：

![求 L 对 W 的 6 个梯度：从前往后每遍只变动一个参数，要走 6 遍；从后往前走 1 遍，得到全部 6 个](/img/in-post/pytorch-autograd-and-dynamic-computation-graph-passes.svg)

以第 1 遍为例：`W[0, 0]` 增加 1，`y[0]` 增加 `x[0] = 1`；`z[0] = y[0]²` 的变化率是 `2 × (-2) × 1 = -4`；`L` 是两个 `z` 之和，变化率也是 `-4`。左边最后一列从上到下，就是右边 `L 对 W` 的 6 个数。

一遍的代价两个方向差不多，都和一次前向同阶。训练时参数有几百万到上千亿个，loss 只有一个，所以从后往前：一次前向加一次反向，得到全部参数的梯度。代价是每一步要用的前向值得存到反向走到它为止。

> [!NOTE] 两个方向的名字
> 从后往前叫反向模式（reverse mode），`backward()` 用的就是它，每一步算 VJP。从前往后叫前向模式（forward mode），每一步算的是 Jacobian 乘一个向量（JVP）。PyTorch 两种都有，前向模式的入口是 `torch.func.jvp`，适合输入少、输出多的函数。

#### 3.9 输入输出是高维 Tensor 时，规则不变

名字里是"向量"，实际的 Tensor 往往是二维或更高维的。规则不变：**上游梯度和输出同形，算出的梯度和输入同形**。PyTorch 不会先把 Tensor 展平成一维再算。

以一个 batch 的线性层为例，输入 `X` 的 shape 是 `(4, 3)`，输出 `Y = X @ A.T` 的 shape 是 `(4, 5)`：

| 对象 | shape | 元素个数 |
|---|---|---:|
| 输入 `X` | `(4, 3)` | 12 |
| 输出 `Y` | `(4, 5)` | 20 |
| Jacobian（每个输出元素对每个输入元素） | `(4, 5, 4, 3)` | 240 |
| 上游梯度 `V` | `(4, 5)`，和 `Y` 同形 | 20 |
| 反向算出的梯度 | `(4, 3)`，和 `X` 同形 | 12 |

Table: 二维输入输出时各对象的 shape

反向公式直接在这些 shape 上算，这里是一次矩阵乘法 `V @ A`：

```python title='二维输入输出：反向直接算 V @ A'
X = torch.randn(4, 3, requires_grad=True)
A = torch.randn(5, 3)
Y = X @ A.T
V = torch.randn(4, 5)

Y.backward(V)
print(X.grad.shape)                      # torch.Size([4, 3])
print(torch.allclose(X.grad, V @ A))     # True
```

#### 3.10 小结

| 概念 | 是什么 | 和谁同形 |
|---|---|---|
| Jacobian `J` | 这一步运算里，所有输出对所有输入的导数表 | 输出数 × 输入数 |
| 上游梯度 `v` | loss 对这一步输出的梯度，由后面的运算传回来 | 输出 |
| VJP `vᵀJ` | loss 对这一步输入（包括参数）的梯度，是这一步反向要算的结果 | 输入或参数 |

Table: 这一节的三个概念

反向传播就是从 loss 出发，每经过一个运算算一次 VJP：对输入的那份当作前一个运算的上游梯度继续往回传，对参数的那份留下来，就是这个参数的梯度。全程只搬运和数据同形的梯度，不把任何一步的 Jacobian 构造成矩阵。PyTorch 的 `backward()` 做的就是这件事。

### 4. 为什么 backward 通常从标量 Loss 开始？

上一节里，每一步反向都需要一个上游梯度 `v`。那么最开始的 `v` 从哪里来？

```python title='从标量 loss 调 backward'
loss.backward()
```

`loss` 是一个标量时，起点的上游梯度是"`loss` 对它自己的梯度"，也就是 1。PyTorch 自动填上这个 1，所以不需要传参数。从这个 1 出发，一步步算 VJP，最后得到 `loss` 对**每个参数**的梯度。

如果对一个非标量 Tensor 直接调用 `backward()`：

```python title='对非标量 Tensor 直接 backward：报错'
x = torch.randn(3, requires_grad=True)
y = x * 2
y.backward()
# RuntimeError: grad can be implicitly created only for scalar outputs
```

`y` 有 3 个分量，起点的上游梯度应该是 3 个数，PyTorch 无法替用户决定这 3 个数是什么，所以报错。这时要像上一节那样显式传入：

```python title='显式传入上游梯度 ones_like(y)'
y.backward(torch.ones_like(y))
```

传全 1 相当于计算 `y.sum()` 对 `x` 的梯度。

所以 `backward()` 更准确的描述是：

> 从当前结果出发，给定一个上游梯度，沿图逐步计算 VJP（向量–Jacobian 积），得到各个输入的梯度。

## 三、动态计算图：每次执行都记录一条新路径

### 1. 什么是计算图？

**例子**：

```python title='三行计算：x * x，再加 1'
x = torch.tensor(2.0, requires_grad=True)
y = x * x        # 4
loss = y + 1     # 5
```

forward 执行这几行时，Autograd 同时建了另一半：

```mermaid
%% 图：一张计算图的两半：上半是 forward 执行的算子与 Tensor，下半是 Autograd 顺手创建的反向节点
flowchart TB
    subgraph fwd["forward：算子与 Tensor（实线是数据流）"]
        direction TB
        tX["x（leaf, requires_grad=True）"]
        c1["1（Python 常数，不入图）"]
        opMul[["mul"]]
        opAdd[["add"]]
        tY["y = x * x = 4"]
        tL["loss = y + 1 = 5"]
        tX --> opMul
        tX --> opMul
        opMul --> tY --> opAdd
        c1 --> opAdd
        opAdd --> tL
    end
    subgraph bwd["Autograd 顺手记下的反向节点（虚线是 next_functions）"]
        direction TB
        add(["AddBackward0"])
        mul(["<b>MulBackward0</b><br/>saved: x"])
        acc(["<b>AccumulateGrad</b><br/>把梯度写入 x.grad"])
        add -.->|"next_functions<br/>(常数 1 对应 None)"| mul
        mul -.->|"next_functions[0]"| acc
        mul -.->|"next_functions[1]"| acc
    end
    tL -. "loss.grad_fn" .-> add
    tY -. "y.grad_fn" .-> mul
    acc -. "写入" .-> tX

    classDef tensor fill:#e3f2fd,stroke:#1565c0;
    classDef op fill:#ede7f6,stroke:#5e35b1;
    classDef gradfn fill:#fff3e0,stroke:#ef6c00;
    classDef const fill:#f5f5f5,stroke:#9e9e9e,stroke-dasharray:4 2;
    class tX,tY,tL tensor;
    class opMul,opAdd op;
    class mul,add,acc gradfn;
    class c1 const;
```

上半是 forward 真正执行的算子（双边框）和它们产出的 Tensor（矩形），实线是数据流；下半是 Autograd 在执行每个算子时**顺手创建**的反向节点（圆角），每个 non-leaf Tensor 的 `grad_fn` 指向自己那一个，节点之间用 `next_functions` 串起来——backward 正是沿着下半的虚线从 `loss` 一路走回 `x`。两半是两套对象：`mul` 是算出 `y` 的那次运算，`MulBackward0` 是知道"怎么把 `y` 的梯度变成 `x` 的梯度"的节点，也就是上一章说的 VJP，它还保存了反向要用的 `x`。`x * x` 的两个操作数都是 `x`，所以 `MulBackward0` 有两条边，都指向 `x` 的 `AccumulateGrad`。

### 2. Eager Mode 下的图是动态创建的

[《PyTorch 整体介绍》](/pytorch-overall-introduction.html)介绍过，PyTorch 默认采用 Eager-first 的编程体验。在 Eager Mode 下，代码执行到哪一行，对应的 Tensor 操作就可以立即执行；如果需要梯度，Autograd 同时记录必要的反向关系。

```python title='Eager Mode 下边执行边记录'
x = torch.randn(3, requires_grad=True)
y = x * 2
z = y.relu()
loss = z.sum()
```

每执行一行，都先算出结果，再给结果挂上一个反向节点，记下它由谁得到；执行完 `sum`，图也就建好了。计算图不是预先写死的一张全局静态图，而是当前这次 forward 执行产生的运行时结构。

### 3. 每次 forward 通常都会创建新图

```python title='训练循环里每次 forward 都建新图'
for inputs, targets in loader:
    outputs = model(inputs)
    loss = criterion(outputs, targets)
    loss.backward()
```

通常每个训练 step 都会经历：

1. 本次 forward 创建图
2. 本次 backward 遍历图
3. 图中的中间信息被释放
4. 下一次 forward 创建新图

这种设计让 Python 控制流可以直接影响计算图：

```python title='Python 控制流直接决定图的形状'
def f(x: torch.Tensor) -> torch.Tensor:
    if x.sum() > 0:
        return x * x
    return x + x
```

不同输入可能走不同分支，因此不同执行过程可能产生不同的计算关系。

> [!NOTE] Java 经验参照：异常栈里找不到出错的那行 forward 代码
> 排查 Java 服务时，异常栈会一路指到出错的那行业务代码。backward 里报错（例如 in-place 修改导致的版本检查失败）时，Python 栈只到 `loss.backward()` 为止：forward 的栈帧早已返回，反向节点是引擎按依赖关系逐个调用的，不是调用栈的回放。要找回是哪一行 forward 创建了出错的节点，打开 `torch.autograd.set_detect_anomaly(True)`，它在 forward 时为每个节点记下创建处的调用栈，报错时一并打印。它还会检查每个节点的输出，出现 NaN 就报错；不开时 NaN 不报错，直接传进 `.grad`。只想定位 in-place、不想检查 NaN，写 `set_detect_anomaly(True, check_nan=False)`。开销明显，只在排查时开。

### 4. 动态图的优点和成本

优点：

- Python 控制流自然可用；
- 中间结果容易检查；
- 模型结构容易修改；
- forward 里的错误，报错位置就是出错的那行代码；
- 适合研究和快速迭代。

成本：

- 每次执行都可能构建运行时图；
- Python 调度和对象创建有额外开销；
- 保存中间 Tensor 可能延长图生命周期；
- 编译器需要额外捕获和分析；
- 动态控制流可能导致 graph break。

`torch.compile()` 的一个重要目标，就是在保留这种编程体验的同时，捕获其中适合优化的计算部分。它并不改变 Autograd 的基本数学含义，但可能改变计算图被捕获和执行的方式。

## 四、`requires_grad`、Leaf Tensor 与 `grad_fn`

### 1. `requires_grad`

```python title='创建一个 requires_grad=True 的标量'
x = torch.tensor(2.0, requires_grad=True)
```

这表示：只要后续计算在梯度记录开启的上下文中进行，并且结果参与反向传播，Autograd 就需要追踪与 `x` 有关的计算关系。

```python title='loss = x² + 1 反向后 x.grad = 4'
x = torch.tensor(2.0, requires_grad=True)
y = x * x
loss = y + 1
loss.backward()

print(x.grad)  # tensor(4.)
```

这里 `y = x²`、`loss = y + 1`，手算 `∂loss/∂x = 2x = 4`，与 `x.grad` 一致。

`requires_grad=True` 并不意味着 Tensor 现在已经有梯度，也不意味着每个后续操作都一定会被记录。是否记录还会受到：

- 输入是否需要梯度；
- 是否处于 `no_grad()` 或 `inference_mode()`；
- 运算是否可微；
- Tensor 是否参与当前计算结果；

等条件影响。

### 2. Leaf Tensor 与 non-leaf Tensor

先给定义。PyTorch 判断 leaf 只看一件事：**这个 Tensor 有没有 `grad_fn`**。没有 `grad_fn` 就是 leaf（`is_leaf=True`），有 `grad_fn` 就是 non-leaf（源码：[`VariableHooks::is_leaf`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/csrc/autograd/variable.cpp#L517-L523)）。`grad_fn` 记录"这个 Tensor 是哪个运算算出来的"，[本章第 4 节](#4-grad_fn-与-accumulategrad)细讲。按这条规则，Tensor 分成三种情况：

| 情况 | `requires_grad` | `grad_fn` | `is_leaf` | 例子 |
|---|---|---|---|---|
| 不需要梯度的 Tensor | `False` | `None` | `True` | 输入数据、标签；它们之间的运算结果；`detach()` 的结果 |
| 用户直接创建、需要梯度的 Tensor | `True` | `None` | `True` | `torch.tensor(2.0, requires_grad=True)`；`nn.Parameter` |
| 由需要梯度的 Tensor 算出来的结果 | `True` | 有 | `False` | `y = x * 2`；每一层的输出；loss |

Table: leaf 与 non-leaf 的三种情况

前两种都是 leaf，区别在于要不要梯度。第三种是 non-leaf：只要一个运算的输入里至少有一个需要梯度，Autograd 就给结果挂上 `grad_fn`，这个结果就是计算图中间的节点。

```python title='三种情况各验证一次'
import torch
from torch import nn

a = torch.ones(2)                    # 不需要梯度
b = a * 2                            # 不需要梯度的 Tensor 之间的运算结果
print(b.is_leaf, b.requires_grad, b.grad_fn)   # True False None

x = torch.tensor(2.0, requires_grad=True)      # 用户直接创建、需要梯度
print(x.is_leaf, x.grad_fn)                    # True None

layer = nn.Linear(4, 2)                        # 模型参数是 nn.Parameter
print([p.is_leaf for p in layer.parameters()]) # [True, True]

y = x * 2                                      # 由需要梯度的 Tensor 算出来
print(y.is_leaf, y.grad_fn)                    # False <MulBackward0 object at 0x...>
```

这个区分直接决定梯度存在哪里：**`backward()` 默认只把梯度写进"需要梯度的 leaf"的 `.grad`**，也就是上表第二种，并且它要实际参与了 loss 的计算。训练时这一种就是模型参数，Optimizer 更新的也正是它们。第一种（输入数据、标签）虽然也是 leaf，反向传播不会为它计算梯度，`.grad` 一直是 `None`。

#### 是不是 leaf 看的是结果，不是创建方式

"用户直接创建的是 leaf、运算出来的是 non-leaf"只是常见情况，不是判定规则。规则只有"有没有 `grad_fn`"，所以两个方向都有反例。

**运算结果也可以是 leaf。** 只要这次运算没有被 Autograd 记录，结果就没有 `grad_fn`：

| 情况 | 例子 | 结果 |
|---|---|---|
| 所有输入都不需要梯度 | `c = a + b`，`a`、`b` 的 `requires_grad` 都是 `False` | `c.is_leaf` 为 `True` |
| 在关闭梯度记录的上下文里运算 | `with torch.no_grad(): q = x * 2`，即使 `x` 需要梯度 | `q.is_leaf` 为 `True` |
| 显式切断 | `z = y.detach()` | `z.is_leaf` 为 `True` |

Table: 运算结果仍是 leaf 的三种情况

`no_grad()` 和 `detach()` 在[第七章](#七detachno_grad-与-inference_mode)细讲。

**自己创建的 Tensor 也可能不是 leaf。** 常见的写法是创建时写了 `requires_grad=True`，后面又接了一次设备转移或类型转换：

```python title='创建后再接一次 .to()：得到的是 non-leaf，.grad 是 None'
w = torch.randn(3, 3, requires_grad=True).to(torch.float64)   # .cuda() 同理
print(w.is_leaf, w.grad_fn)     # False <ToCopyBackward0 object at 0x...>

w.sum().backward()
print(w.grad)                   # None，并给出 UserWarning
```

`requires_grad=True` 的那个 Tensor 是 `torch.randn(...)` 的返回值，它才是 leaf。`.to()`、`.cuda()` 是可微算子，对它再算一次得到的 `w` 带着 `grad_fn`（`ToCopyBackward0`），是 non-leaf。梯度写到了那个没有变量名的临时 Tensor 上，`w.grad` 是 `None`，把 `w` 交给 Optimizer 也不会被正确更新。正确的写法是让"需要梯度"成为最后一步：

```python title='两种正确写法：创建时直接指定 dtype / device，或最后再 requires_grad_()'
w = torch.randn(3, 3, dtype=torch.float64, requires_grad=True)
print(w.is_leaf)    # True

w = torch.randn(3, 3).to(torch.float64).requires_grad_()
print(w.is_leaf)    # True
```

模型参数不会遇到这个问题，原因见[本章第 5 节](#5-requires_grad-与-parameter)。

### 3. non-leaf 的 `.grad` 默认是 `None`

non-leaf Tensor 参与了反向传播，梯度确实流经它，但 Autograd 用完就丢，不写进它的 `.grad`。这是默认行为：

```python title='non-leaf 的 .grad 默认是 None'
x = torch.tensor(2.0, requires_grad=True)
y = x * 2
z = y * 3
z.backward()

print(x.grad)  # tensor(6.)
print(y.grad)  # None，同时 PyTorch 会给出一条 UserWarning
```

读 `y.grad` 时 PyTorch 会警告"正在访问 non-leaf Tensor 的 `.grad`"，提醒这个值不会被填充。

想让某个 non-leaf Tensor 保留梯度，常用的办法是对它显式调用 `retain_grad()`。它在这个 Tensor 的 `grad_fn` 上注册一个钩子，反向传播经过时把梯度复制一份写进 `.grad`（源码：[`VariableHooks::retain_grad`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/csrc/autograd/variable.cpp#L592-L632)；对 leaf 调用它什么都不做）。

`retain_grad()` 要在 backward 之前调用。上面那段代码 `z.backward()` 已经跑过，图里保存的中间值被释放了，接着再 `z.backward()` 会报 "Trying to backward through the graph a second time"。重新前向一遍：

```python title='backward 之前调 retain_grad() 才能拿到 y.grad'
x = torch.tensor(2.0, requires_grad=True)
y = x * 2
y.retain_grad()          # 在 backward 之前
z = y * 3
z.backward()

print(y.grad)            # tensor(3.)
```

只要某一个 non-leaf 的梯度时，还有两种写法：`torch.autograd.grad(z, y)` 直接返回这个梯度，不写任何 `.grad`；`z.backward(inputs=[y])` 只写列出来的 `y.grad`，`x.grad` 保持 `None`。

每个调用了 `retain_grad()` 的 Tensor 都会多保留一份和它同形的梯度，因此调试时可以使用，生产热路径中不要无差别对大量中间 Tensor 调用。

### 4. `grad_fn` 与 `AccumulateGrad`

```python title='leaf 没有 grad_fn，non-leaf 有'
x = torch.tensor(2.0, requires_grad=True)
y = x * 3

print(x.grad_fn)  # None
print(y.grad_fn)  # <MulBackward0 object at 0x...>
```

`grad_fn` 指向一个反向节点，记录"这个 Tensor 是哪个运算算出来的"。leaf 不是被记录的运算的结果，所以 `grad_fn` 是 `None`；non-leaf 的 `grad_fn` 指向创建它的那个节点。

`x.grad_fn` 是 `None`，不代表 `x` 在反向图里没有节点。梯度最终要写进 `x.grad`，做这件事的是一个专门的节点 **`AccumulateGrad`**：每个需要梯度的 leaf 对应一个，用到这个 leaf 的算子节点通过 `next_functions` 指向它。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：y = x * 3 的反向图：MulBackward0 的 next_functions 指向 x 的 AccumulateGrad，AccumulateGrad 把梯度累加进 x.grad；常数 3 对应 None
flowchart LR
    y["<b>y（non-leaf）</b><br/>requires_grad=True"]
    mul(["<b>MulBackward0</b>"])
    acc(["<b>AccumulateGrad</b><br/>variable 指向 x"])
    none["<b>None</b><br/>常数 3 不需要梯度"]
    x["<b>x（leaf）</b><br/>• requires_grad=True<br/>• grad_fn 为 None"]
    g["x.grad"]

    y -. "y.grad_fn" .-> mul
    mul -->|"next_functions[0]"| acc
    mul -->|"next_functions[1]"| none
    acc -->|"x.grad += 梯度"| g
    acc -. "variable" .-> x
    x -. "grad_accumulator_（弱引用）" .-> acc

    classDef tensor fill:#e3f2fd,stroke:#1565c0;
    classDef gradfn fill:#fff3e0,stroke:#ef6c00;
    classDef const fill:#f5f5f5,stroke:#9e9e9e,stroke-dasharray:4 2;
    class x,y,g tensor;
    class mul,acc gradfn;
    class none const;
```

用 `next_functions` 可以直接看到这个节点：

```python title='next_functions 里能看到 x 的 AccumulateGrad'
print(y.grad_fn.next_functions)
# ((<AccumulateGrad object at 0x...>, 0), (None, 0))
#   第一个输入 x：需要梯度的 leaf，对应 AccumulateGrad
#   第二个输入 3：不需要梯度，对应 None，反向传播不往这边走

acc = y.grad_fn.next_functions[0][0]
print(acc.variable is x)   # True：这个节点知道要把梯度写给谁
```

| Tensor | Python 里的 `grad_fn` | 在反向图里对应什么 | 源码字段（`AutogradMeta`） |
|---|---|---|---|
| non-leaf | 创建它的反向节点 | 这个反向节点，位于图的中间 | `grad_fn_` |
| 需要梯度的 leaf | `None` | 一个 `AccumulateGrad` 节点，位于图的终点 | `grad_accumulator_` |
| 不需要梯度的 leaf | `None` | 没有节点，`next_functions` 里是 `None` | 无 |

Table: 三种 Tensor 在反向图里对应的节点

`AccumulateGrad` 的三个细节，都能在源码里对上：

- **用到时才创建**。leaf 刚创建时没有这个节点；第一次有需要记录的运算用到它时才创建，之后复用（源码：[`grad_accumulator`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/csrc/autograd/variable.cpp#L293-L329)）。
- **leaf 对它是弱引用**。真正持有这个节点的是用到它的算子节点；图释放后它也跟着释放，下一次 forward 再建。
- **写入方式是累加**。`.grad` 为空时直接放上新梯度，否则加到旧值上（源码：[`accumulate_grad.h`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/csrc/autograd/functions/accumulate_grad.h)）。[第五章](#2-梯度默认会累积)的"梯度默认会累积"就来自这里。

这些对象属于 Autograd 的运行时实现细节，不应该依赖具体类名编写业务逻辑。它们的价值主要在于调试和理解计算图。


### 5. requires_grad 与 Parameter

`nn.Parameter` 是 Tensor 的一个特殊封装，目的是告诉 `nn.Module`：**这个 Tensor 是模型参数**。

```python title='nn.Parameter 默认 requires_grad=True'
from torch import nn

weight = nn.Parameter(torch.randn(4, 2))
print(weight.requires_grad)  # True
```

`nn.Parameter` 一定是 leaf，即使传进去的是一个运算结果。它在构造时会先把传入的 Tensor 从原来的计算图上切下来（相当于 `detach()`），再设置 `requires_grad`，所以之前的运算历史不会带进来（源码：[`Parameter.__new__`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/parameter.py#L51-L67) 调用的 [`_make_subclass`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/csrc/autograd/python_variable.cpp#L639-L667)）。这也是[本章第 2 节](#2-leaf-tensor-与-non-leaf-tensor)那个 `.to()` 的问题不会出现在模型参数上的原因：

```python title='把一个 non-leaf 包成 nn.Parameter：得到的是 leaf'
t = torch.randn(2, requires_grad=True) * 2
print(t.is_leaf)                 # False

p = nn.Parameter(t)
print(p.is_leaf, p.grad_fn)      # True None
```

当 Parameter 被赋值为 Module 的属性时，Module 会将它注册到参数集合中。Optimizer 再从 Module 的参数中取得它们并更新。

这说明两个机制是分开的：

- **requires_grad**：是否参与梯度计算
- **Parameter 注册**：是否被 Module 和 Optimizer 发现

一个普通 Tensor 可以参与梯度计算，但不会因为 `requires_grad=True` 就自动成为模型参数。

## 五、`backward()`：反向传播与梯度累积

### 1. 一次 backward 的过程

```python title='一次 backward：y = x²，loss = y + 1'
x = torch.tensor(2.0, requires_grad=True)
y = x * x
loss = y + 1
loss.backward()
```

可以抽象为：

1. loss（反向）
2. 加法节点（反向）
3. 乘法节点（反向）
4. x

每个节点需要做两件事：

1. 接收从后继节点传来的上游梯度；
2. 使用自己的局部导数，计算传给前驱节点的梯度。

对于乘法节点 `y = x * x`，局部导数是 `∂y/∂x = 2x`。

{% include anim.html name="pytorch-autograd-and-dynamic-computation-graph-graphtask-steps" title="一次 backward 中的反向图节点、依赖计数、就绪队列与梯度缓冲区的逐步演示" %}

**说明**：

- **计数按边数算**：`x * x` 的两个操作数都是 `x`，MulBackward0 有两条边指向同一个 AccumulateGrad，所以 `dependencies_` 里它的初值是 2。根节点 AddBackward0 不在表里，直接进 `heap_`。
- **InputBuffer 是多路梯度相加的地方**：⑤ 只到了第 0 路，计数剩 1，AccumulateGrad 连同它的 InputBuffer（`buffer[0] = 2`）留在 `not_ready_`；⑥ 第 1 路的 2 加进同一个 `buffer[0]` 得 4，计数归零，才移进 `heap_`。
- **`data_` 在梯度交出之前就清空**：`loss.backward()` 默认不保留图，引擎调用完 MulBackward0，先执行 `release_variables()`，再逐条边交出梯度，所以 ⑤ 交出第 0 路时 `self_`、`other_` 已经是空的。
- **`x.grad` 到 ⑦ 才写入**：值是 2 + 2 = 4，等于 `2x`。

### 2. 梯度默认会累积

```python title='连续两次 backward：3 + 4 累积到 x.grad'
x = torch.tensor(2.0, requires_grad=True)
y = x * 3

y.backward()
print(x.grad)  # tensor(3.)

y = x * 4
y.backward()
print(x.grad)  # tensor(7.)
```

第二次 backward 没有覆盖第一次梯度，而是累加了新的梯度：`3 + 4 = 7`。

这也是为什么训练循环通常需要清空梯度：

```python title='训练循环三步：zero_grad、backward、step'
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

`.grad` 是挂在参数上的状态，它在一个 step 里依次经过：

1. forward 计算 loss；
2. backward 把梯度累加进 `parameter.grad`；
3. Optimizer 读取 `.grad` 更新参数；
4. `zero_grad()` 清理 `.grad`。

`.grad` 里只有原始梯度，或者多次 backward 累加的结果；Adam 的动量不在里面。清零、`backward()`、`step()` 三者的顺序写错会有什么症状，见[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)。

> [!NOTE] 动量存在哪里
> Autograd 只负责算出梯度并写进 `.grad`；Optimizer 只负责读 `.grad`、更新自己的状态、再改参数。以 Adam 为例，一个参数对应这几份数据：
>
> | 数据 | 存在哪里 | 谁写入 | 什么时候变 | 保存 checkpoint 时在哪里 |
> |---|---|---|---|---|
> | 参数值 | 参数 Tensor 本身 | `optimizer.step()` | 每次 step | `model.state_dict()` |
> | 当前梯度 | `param.grad` | `loss.backward()` | 每次 backward 累加；`zero_grad()` 清掉 | 不保存 |
> | 一阶矩 `exp_avg`（梯度的滑动平均，即动量） | `optimizer.state[param]` | `optimizer.step()` | 每次 step；`zero_grad()` 不动它 | `optimizer.state_dict()` |
> | 二阶矩 `exp_avg_sq`（梯度平方的滑动平均） | `optimizer.state[param]` | `optimizer.step()` | 同上 | `optimizer.state_dict()` |
> | 步数 `step` | `optimizer.state[param]` | `optimizer.step()` | 每次 step 加 1 | `optimizer.state_dict()` |
>
> Table: 一个参数在 Adam 训练中对应的数据：位置、写入者和生命周期
>
> 这些状态的内容和占用的显存，[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)展开讲。

> [!NOTE] Java 经验参照：梯度是对象上的字段，不是返回值
> 按 Java 的习惯，容易把 `loss.backward()` 想成一个返回梯度的方法，结果像局部变量一样用完即弃。实际上 `backward()` 没有返回值，它的作用是修改参数对象上的 `.grad`，相当于对一个可变字段做 `+=`；这个字段的生命周期跟着参数，跨 step 存活，不清理就带着上一步的值。

### 3. 为什么梯度累积是有用的？

显存放不下大 batch 时，可以把它切成几个 micro-batch，逐个做前向和 `backward()`，梯度在 `.grad` 上加起来，最后只 `step()` 一次。这叫梯度累积。

#### 3.1 每个 loss 要除以累积步数

loss 通常取 batch 内的平均，整批的梯度也就是各样本梯度的平均。分成 `k` 个同样大小的 micro-batch，每个 loss 先除以 `k`，加起来才等于整批平均：

$$
\frac{1}{k}\sum_{i=1}^{k} \text{第 } i \text{ 个 micro-batch 的平均梯度} = \text{整批的平均梯度}
$$

设 4 个样本的梯度是 1、2、3、4，整批平均是 `(1 + 2 + 3 + 4) / 4 = 2.5`。切成两个 micro-batch：

| 做法 | 第 1 次 backward 加上 | 第 2 次 backward 加上 | 最后的 `.grad` |
|---|---:|---:|---:|
| 直接累加 | `(1 + 2) / 2 = 1.5` | `(3 + 4) / 2 = 3.5` | 5，是整批的 2 倍 |
| 每个 loss 除以 2 | `1.5 / 2 = 0.75` | `3.5 / 2 = 1.75` | 2.5，和整批相同 |

Table: 两个 micro-batch 的梯度累积：除以累积步数前后

```python title='梯度累积：每个 loss 除以累积步数'
samples = torch.tensor([1., 2., 3., 4.])
w = torch.tensor(0.0, requires_grad=True)     # loss = w × 样本，对 w 的梯度就是样本值

micro_batches = samples.split(2)
for micro_batch in micro_batches:
    loss = (w * micro_batch).mean() / len(micro_batches)
    loss.backward()

print(w.grad)   # tensor(2.5000)
```

训练时，这个循环之前 `zero_grad()` 一次，之后 `step()` 一次。各个 micro-batch 的样本数不同时，不能简单除以 `k`，要用每个 micro-batch 的 loss 总和除以整批的样本数。

#### 3.2 和其他机制一起用

| 机制 | 怎么配合 |
|---|---|
| BatchNorm | 每个 micro-batch 各用自己的均值、方差，结果和整批不完全相等 |
| 梯度裁剪 | 全部累加完、`step()` 之前裁一次 |
| `GradScaler` | 每个 loss 都 `scale`；`unscale_`、`step`、`update` 只在累加完之后做一次 |
| DDP | 每次 `backward()` 默认都同步梯度；前 `k - 1` 次放进 `no_sync()`，只在最后一次同步 |

Table: 梯度累积和其他机制怎样配合

裁剪和 `GradScaler` 见[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)，DDP 见[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)。

### 4. `optimizer.zero_grad(set_to_none=True)`

`zero_grad()` 清梯度有两种做法，由参数 `set_to_none` 决定。从 PyTorch 2.0 起默认值是 `True`：

| 写法 | 清理后 `param.grad` 是什么 | 含义 |
|---|---|---|
| `zero_grad(set_to_none=True)`（默认） | `None` | 这个参数现在没有梯度 |
| `zero_grad(set_to_none=False)` | 一个全 0 的 Tensor | 这个参数有梯度，值是 0 |

Table: zero_grad 的两种清理方式

设为 `None` 更省：不用把整块梯度内存写一遍 0，下一次 backward 也不用做"旧值 + 新值"，直接把新梯度放上去。

两种做法在大多数训练循环里结果相同，因为每个参数每一步都会参与 forward，backward 会给它写上新梯度。**差别出现在某个参数这一步没有参与 forward 的时候**，例如多个任务头轮流训练、条件分支只走了一边。这时 backward 不会碰这个参数：

- 用 `None` 清理：它的 `.grad` 保持 `None`。Optimizer 遍历参数时遇到 `grad is None` 直接跳过（源码：[SGD](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/sgd.py#L91)、[Adam](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/adam.py#L152) 都是 `if p.grad is not None:` 才处理），这个参数这一步完全不动。
- 用 0 清理：它的 `.grad` 是全 0 的 Tensor。Optimizer 认为它有梯度，照常执行更新。梯度本身是 0，但 weight decay、momentum、Adam 的动量这些不只看当前梯度的项仍然会改动参数。

下面用带 weight decay 的 SGD 验证。`w` 和 `u` 第一步都参与，第二步只有 `w` 参与：

```python title='第二步没用到 u：None 时 u 不动，0 时 u 仍被 weight decay 改小'
import torch
from torch import nn

def run(set_to_none):
    w = nn.Parameter(torch.tensor([1.0]))
    u = nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.SGD([w, u], lr=0.1, weight_decay=0.1)

    (w * 2 + u * 3).sum().backward()      # 第 1 步：w 和 u 都参与
    optimizer.step()

    optimizer.zero_grad(set_to_none=set_to_none)
    (w * 2).sum().backward()              # 第 2 步：只有 w 参与
    before = u.item()
    optimizer.step()
    print(u.grad, round(before, 4), '->', round(u.item(), 4))

run(True)    # None 0.69 -> 0.69              u 被跳过
run(False)   # tensor([0.]) 0.69 -> 0.6831    u 仍被 weight decay 改小
```

所以业务代码不能无条件假设 `parameter.grad` 一定是 Tensor，这包含两件事：

1. **读 `.grad` 之前要判空**。统计梯度范数、写日志、手动改梯度的代码，如果直接写 `p.grad.norm()`，遇到这一步没参与 forward 的参数、被冻结的参数，或者在 `zero_grad()` 之后、`backward()` 之前读取，都会因为 `None` 报错。应当写成：

   ```python title='读 .grad 之前先判空'
   for name, p in model.named_parameters():
       if p.grad is None:
           continue
       print(name, p.grad.norm())
   ```

2. **两种清理方式可能给出不同的训练结果**。如果模型里有参数不是每一步都参与 forward，同时又用了 weight decay、momentum 或 Adam，那么选 `None` 还是 0 会改变这些参数的更新，需要明确想要哪一种行为。

### 5. 多次 backward 与计算图释放

```python title='对同一张图 backward 两次'
x = torch.tensor(2.0, requires_grad=True)
y = x * x

y.backward()
y.backward()
```

第二次调用通常会失败，因为第一次 backward 后，为了节省内存，图中保存的中间信息已经被释放。

如果确实需要对同一张图多次反向传播，可以使用：

```python title='retain_graph=True 允许多次 backward'
y.backward(retain_graph=True)
y.backward()
```

但 `retain_graph=True` 会延长计算图生命周期、增加内存占用。它应该是有明确理由的选择，而不是遇到错误时盲目添加。

## 六、计算图中的保存值与生命周期

### 1. backward 为什么需要保存中间值？

#### 1.1 哪些算子要存，存什么

有些算子的局部导数依赖 forward 阶段的输入或输出。`y = x²` 的导数是 `2x`，反向时要用 `x`；[第二章第 3.5 小节](#35-同一步还要算参数-w-的梯度)的 `y = W x`，反向时 `W` 和 `x` 都要用；ReLU 要知道 forward 时哪些位置大于 0。

存什么由每个算子的导数公式决定，在 Python 里可以通过 `grad_fn` 上以 `_saved_` 开头的属性看到。表里的**激活值**（activation）指 forward 过程中每一层算出来的中间结果：

| 算子 | 导数需要什么 | `grad_fn` 上保存了什么 | 存的是不是激活值 |
|---|---|---|---|
| `y = a * b` | 另一个操作数 | `_saved_self`（`a`）、`_saved_other`（`b`） | 看 `a`、`b` 是什么：上一层的输出是激活值；权重、输入数据不是 |
| `y = a.exp()` | 输出本身（导数就是 `y`） | `_saved_result`（`y`） | 是，存的是这个算子自己的输出 |
| `y = relu(a)` | 输出里哪些位置大于 0 | `_saved_result`（`y`） | 是 |
| `y = a + b` | 不需要任何 Tensor | 没有保存 Tensor | 这个激活值没有被 `+` 保存 |

Table: 几个算子在 grad_fn 上保存的内容（PyTorch v2.16.0）

```python title='查看 grad_fn 上保存了哪些 Tensor'
import torch

a = torch.tensor([1., 2.], requires_grad=True)
b = torch.tensor([3., 4.], requires_grad=True)

m = a * b
print(m.grad_fn._saved_self is a, m.grad_fn._saved_other is b)   # True True：存的就是输入本身，没有复制

e = a.exp()
print(torch.equal(e.grad_fn._saved_result, e))                    # True：存的是输出

s = a + b
print([n for n in dir(s.grad_fn) if n.startswith('_saved')])      # ['_saved_alpha']：只有一个标量系数，没有 Tensor
```

#### 1.2 `SavedVariable`：存引用和版本号

**`SavedVariable`** 是 Autograd 内部的一个 C++ 类（源码：[`saved_variable.h`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/csrc/autograd/saved_variable.h)）。每个 `grad_fn` 节点用它把"反向时要用的 Tensor"存住，里面主要是两样东西：

1. **对这个 Tensor 的引用**，不复制数据。如果存的是本算子自己的非 leaf 输出，直接引用会成环，所以引用的是另一个 TensorImpl，它和输出共享同一块 Storage 和同一个版本计数器。
2. **保存那一刻的版本号**。反向取用时和当前版本号比较，用来检查这个 Tensor 有没有被原地修改过。

![ExpBackward0 的 SavedVariable 与 Tensor a 共用的版本计数器在 in-place 前后的值](/img/in-post/pytorch-autograd-saved-version.svg)

**说明**（`x = [1, 2]`，图中的 SavedVariable 属于 ExpBackward0）：

- **版本号有两份**：`saved_version_` 是保存时抄下来的一个数，之后不再变；`version_` 是 Tensor 当前的版本号，每次原地修改加 1。
- **计数器是共用的**：`exp` 保存的是自己的输出，`data_` 是另一个 TensorImpl，但和 `a` 引用同一个 VersionCounter、同一块 Storage，所以 `a.add_(1)` 的改动从 `data_` 一侧也看得到。
- **保存输入时更直接**：像 `a * b` 这样保存的是输入，`data_` 就是那个 Tensor 本身，没有另一个 TensorImpl。
- **检查发生在反向取值时**：没有注册 saved tensors hooks 时，`SavedVariable::unpack()` 比较这两个数，不相等就报 `modified by an inplace operation`。

#### 1.3 保存的 Tensor 和激活值是什么关系

`SavedVariable` 是容器，激活值是模型层面的说法，两者不是一一对应：

- 存的可以不是激活值，比如 `a * b` 里的权重 `b`；
- 激活值也不一定被存，比如 `a + b` 的反向用不到任何输入。

所以准确的说法是：**训练时被图保存下来的 Tensor，绝大部分是激活值；`SavedVariable` 是保存它们用的容器。** 这些被保存的激活值从 forward 一直保留到 backward 用完为止，是训练时显存占用中随 batch 和序列长度线性增长的那部分，通常比参数本身大得多。[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html#八空间维度显存)分析显存构成时，激活值是主要对象；那里的 Activation Checkpointing 做的事就是不保存、反向时重算。

### 2. 保存输出可能保存整张图

```python title='把 loss Tensor 存进列表：整张图都活着'
losses = []

for inputs, targets in loader:
    loss = criterion(model(inputs), targets)
    losses.append(loss)
```

列表里只多了一个标量 Tensor，但 `loss` 通过 `grad_fn` 连着整张图。它拖住多少显存，要分两个时刻看。

#### 2.1 backward 之前：每层激活都被拖住

引用链是 `loss` → `grad_fn` → `SavedVariable` → 每层激活。图里 `losses.append(loss)` 那一半，整条链都活着；`losses.append(loss.item())` 那一半，`item()` 只取出一个 Python 数，不引用 Tensor，这一步结束后整张图正常回收：

```mermaid
%% 图：持有 loss 就持有整张图：losses.append(loss) 与 append(loss.item()) 的引用链对比
flowchart TB
    subgraph keep["losses.append(loss)：持有 loss 就持有整张图"]
        direction TB
        k_list["Python list losses"]
        k_loss["loss（Tensor）"]
        k_fn["<b>loss.grad_fn</b><br/>MseLossBackward0"]
        k_sv1["<b>saved tensors</b><br/>outputs, targets"]
        k_fn2["<b>next_functions →</b><br/>AddmmBackward0 / ReluBackward0 …"]
        k_sv2["<b>saved tensors</b><br/>每一层的激活值<br/>（backward 之前 / retain_graph 时）"]
        k_list -->|"引用"| k_loss
        k_loss -->|"引用"| k_fn
        k_fn -->|"持有"| k_sv1
        k_fn -->|"next_functions"| k_fn2
        k_fn2 -->|"持有"| k_sv2
    end
    subgraph free["losses.append(loss.item())：引用链被切断"]
        direction TB
        f_list["Python list losses"]
        f_val["Python float"]
        f_loss["<b>loss（Tensor）</b><br/>没有外部引用"]
        f_graph["<b>grad_fn 与 saved tensors</b><br/>无引用，随 loss 一起回收"]
        f_list -->|"引用"| f_val
        f_val -.-|"item() 只取数值，不引用 Tensor"| f_loss
        f_loss -.-> f_graph
    end
    classDef retained fill:#ffebee,stroke:#c62828;
    classDef released fill:#e8f5e9,stroke:#2e7d32;
    classDef plain fill:#f5f5f5,stroke:#9e9e9e;
    class k_loss,k_fn,k_sv1,k_fn2,k_sv2 retained;
    class f_loss,f_graph released;
    class k_list,f_list,f_val plain;
```

#### 2.2 backward 之后：激活已经释放

普通的 `loss.backward()` 里，引擎用完一个节点，就释放它保存的 Tensor（第二次 backward 报错也是因为这个）。之后列表里的 `loss` 只连着一串节点对象，节点里没有激活值了：

| 时刻 | 列表里的 `loss` 还拖住什么 | 显存 |
|---|---|---|
| 没有 backward，例如验证循环忘了 `no_grad` | 每层激活 | 每步涨一份 |
| 普通 `backward()` 之后 | 只剩节点对象 | 基本不涨 |
| `backward(retain_graph=True)` 之后 | 每层激活 | 每步涨一份 |

Table: 列表持有 loss 时，三种时刻下还被拖住的东西

#### 2.3 只存需要的部分

只记录数值，取出 Python 标量：

```python title='只存数值：item()'
losses.append(loss.item())
```

要保留 Tensor 但不需要梯度，先断开图：

```python title='保留 Tensor 但断开图：detach().cpu()'
losses.append(loss.detach().cpu())
```

> [!NOTE] Java 经验参照：集合持有引用造成的泄漏
> 这和 Java 里往一个长寿命的 `List` 不断 `add` 对象导致堆内存上涨是同一类问题：一个引用让它背后的整个对象图保持可达。两点不同：被拖住的大头是 GPU 上的激活值，JVM 式的堆分析工具看不到它；CPython 以引用计数为主，引用链一断，图和保存值立刻释放，不需要等一次 GC。

### 3. `saved_tensors_hooks`

显存紧张时，可以改变"保存"这个动作本身。`saved_tensors_hooks` 接收一对函数，在这个上下文里执行的 forward，每保存一个 Tensor 都会经过它们：

| 函数 | 什么时候调用 | 收到什么 | 返回什么 |
|---|---|---|---|
| pack | forward 保存 Tensor 时 | 要保存的 Tensor | 任意对象，图里存的是它，不再是原 Tensor |
| unpack | backward 取用时 | pack 返回的那个对象 | 和原 Tensor 的值、shape、dtype、device 相同的 Tensor |

Table: saved_tensors_hooks 的两个函数

下面的例子在 pack 时把 Tensor 搬到 CPU，unpack 时搬回原来的设备：

```python title='forward 时 pack 一次，backward 时 unpack 一次'
from torch.autograd.graph import saved_tensors_hooks

def pack(t):
    print('pack', tuple(t.shape))
    return t.device, t.cpu()

def unpack(packed):
    device, t = packed
    print('unpack', tuple(t.shape))
    return t.to(device)

w = torch.randn(3, requires_grad=True)
with saved_tensors_hooks(pack, unpack):
    loss = w.exp().sum()
print('forward 结束')

loss.backward()
print(torch.equal(w.grad, w.exp()))
```

```text title='输出'
pack (3,)
forward 结束
unpack (3,)
True
```

`exp` 保存了自己的输出，所以 pack 一次；`sum` 只需要 shape，不保存 Tensor。`backward()` 在 `with` 外面调用，unpack 照样执行，因为它在保存时就跟着节点存下了。在 CPU 上跑，`t.cpu()` 不会真的拷贝；模型在 GPU 上时，两次搬运之间激活值不占显存。

"搬到 CPU"这一种已经有现成的：`with torch.autograd.graph.save_on_cpu():`。

代价是每个保存的 Tensor 都要多一次来回搬运；如果在 pack 里压缩，还有压缩的时间，有损压缩会让梯度的数值改变。

### 4. 计算图与 Tensor 生命周期

需要同时区分两类生命周期：

- **Tensor 对象生命周期**
  - 由 Python 引用和 Storage 关系影响
- **Autograd 图生命周期**
  - 由输出、grad_fn、保存值和 backward 过程影响

一个 Tensor 可能：

- 与其他 Tensor 共享 Storage；
- 通过 `grad_fn` 连接到图；
- 被某个 Python 容器长期持有；
- 让 Autograd 保存的中间值继续存活。

因此，内存问题不能只看变量名是否被删除，还要看 Tensor 是否仍然连接着 Storage 或计算图。

这两类生命周期对应 Tensor 的两个互不依赖的维度。[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)讨论的是布局维度：Storage、Shape、Stride、Offset、dtype、device；本文讨论的是 Autograd 维度：`requires_grad`、`grad_fn`、计算图、梯度。一个 Tensor 可以：

- 共享底层 Storage，但不共享 Autograd 关系（`detach()` 的结果，见第七章）；
- 连接同一张计算图，但拥有不同的 view 布局；
- 发生 dtype 或 device 转换，同时改变数据存储和梯度路径。

分析问题时先分清：这是数据布局问题，还是梯度关系问题？

## 七、`detach()`、`no_grad()` 与 `inference_mode()`

### 1. `detach()`：切断一个 Tensor 的 Autograd 关系

```python title='detach 后 requires_grad 变 False'
x = torch.tensor(2.0, requires_grad=True)
y = x * 2
z = y.detach()

print(y.requires_grad)  # True
print(z.requires_grad)  # False
```

`z` 和 `y` 的关系是：**两个不同的 Tensor 对象，共用同一块数据，Autograd 信息各管各的**。

![y 和 z 是两个 Tensor 对象，指向同一块数据；y 的 grad_fn 能回到 x，z 没有 grad_fn](/img/in-post/pytorch-autograd-detach-shares-storage.svg)

| | `y` | `z = y.detach()` |
|---|---|---|
| 数据 | 一块内存 | 同一块内存，没有复制 |
| `requires_grad` | `True` | `False` |
| `grad_fn` | `MulBackward0` | `None` |
| `is_leaf` | `False` | `True` |
| 反向传播 | 梯度经过 `y` 回到 `x` | 梯度到 `z` 为止，不会回到 `x` |

Table: y 与 y.detach() 的对比

"共用同一块数据"意味着原地修改 `z` 会同时改掉 `y`：

```python title='z 和 y 共用数据：原地改 z，y 也变'
x = torch.tensor([1., 2., 3.], requires_grad=True)
y = x * 2
z = y.detach()

print(z.data_ptr() == y.data_ptr())   # True：同一块内存

z[0] = 100.
print(y)                              # tensor([100.,   4.,   6.], grad_fn=<MulBackward0>)
print(y._version, z._version)         # 1 1：两者共用一个版本计数器
```

版本计数器记录这块数据被原地修改了多少次。`detach()` 让 `z` 和 `y` 共用同一个计数器（源码：[`detach`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/csrc/autograd/VariableTypeManual.cpp#L451-L469) 调用 [`make_variable_non_differentiable_view`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/csrc/autograd/variable.h#L878-L900)，把 `y` 的版本计数器设给结果），所以通过 `z` 做的原地修改 Autograd 看得见：如果某个算子反向时要用 `y` 原来的值，`backward()` 会报 "one of the variables needed for gradient computation has been modified by an inplace operation"，不会悄悄算出错误的梯度。

所以 detach 改变的只是 Autograd 关系，它不等于 clone，也不复制数据。如果需要既切断梯度、又得到一份互不影响的数据，可以使用：

```python title='既切断梯度又复制数据：detach().clone()'
z = y.detach().clone()
```

### 2. `torch.no_grad()`：临时关闭梯度记录

```python title='torch.no_grad() 下跑前向'
with torch.no_grad():
    output = model(inputs)
```

在这个上下文中执行的运算不会构建 Autograd 图：结果的 `requires_grad` 是 `False`、没有 `grad_fn`，即使输入需要梯度。适合不需要训练的计算。

#### 必须搭配 `with` 吗？

不是必须用 `with`，但必须让它"进入"才生效。`torch.no_grad()` 这个调用本身只是创建一个上下文管理器对象，真正关闭梯度的是进入它的那一步。有三种生效的写法：

```python title='no_grad 的三种写法，以及一种不生效的写法'
x = torch.ones(2, requires_grad=True)

# 写法一：with 语句，作用于缩进块
with torch.no_grad():
    print((x * 2).requires_grad)      # False

# 写法二：装饰器，作用于整个函数；写 @torch.no_grad 不带括号也可以
@torch.no_grad()
def predict(t):
    return t * 2

print(predict(x).requires_grad)       # False

# 写法三：torch.set_grad_enabled(False)，当作函数直接调用就生效，要自己负责恢复
torch.set_grad_enabled(False)
print((x * 2).requires_grad)          # False
torch.set_grad_enabled(True)

# 不生效：只调用、不进入
torch.no_grad()
print((x * 2).requires_grad)          # True，梯度记录没有被关闭
```

推荐前两种：离开 `with` 块或函数返回时会自动恢复原来的状态，抛异常也一样。写法三适合开关由变量决定的场合，通常也配合 `with` 使用：`with torch.set_grad_enabled(is_train):`。

实现上，`no_grad` 只是把当前线程的一个布尔标志改成 `False`，退出时改回原值。算子照常执行，只跳过"记录反向信息"这一段，得到的是普通 Tensor，离开 `no_grad` 之后可以正常参与需要梯度的计算。

> [!NOTE] 这个标志在源码里的位置
>
> | 步骤 | 做了什么 | 源码 |
> |---|---|---|
> | 进入 | 记下当前值，再调用 `torch.set_grad_enabled(False)` | [`no_grad.__enter__`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/autograd/grad_mode.py#L81-L86) |
> | 标志存在哪里 | 线程局部的 `AutogradState` 里的 `grad_mode_` 位 | [`GradMode`](https://github.com/pytorch/pytorch/blob/v2.16.0/c10/core/GradMode.cpp#L5-L11)、[`AutogradState`](https://github.com/pytorch/pytorch/blob/v2.16.0/c10/core/AutogradState.h) |
> | 算子怎么用它 | 每个可微算子先问"输入里有没有需要梯度的"；标志为 `False` 时这个判断直接返回 `false`，于是不创建 `grad_fn`、不保存任何 Tensor | [`compute_requires_grad`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/csrc/autograd/functions/utils.h#L59-L65) |
> | 退出 | 把标志恢复成进入前的值 | 同第一行 |
>
> Table: no_grad 的实现：一个线程局部的布尔标志

> [!NOTE] Java 经验参照：ThreadLocal 开关
> `with torch.no_grad():` 的作用方式接近在 try-with-resources 里改一个 `ThreadLocal` 标志、退出时恢复原值：它只影响当前线程在这段代码里执行的运算。它不是模型对象的属性，也不是进程级的全局配置；在别的线程里跑的计算不受影响，需要在那个线程里自己进入 `no_grad()`。实测：在 `with torch.no_grad():` 块里新建一个线程，线程里 `torch.is_grad_enabled()` 仍是 `True`。

### 3. `torch.inference_mode()`：更强的推理上下文

```python title='torch.inference_mode() 下跑前向'
with torch.inference_mode():
    output = model(inputs)
```

`inference_mode()` 面向纯推理场景。用法和 `no_grad()` 一样：不是必须用 `with`，但必须进入才生效。

```python title='inference_mode 的两种写法，以及一种不生效的写法'
x = torch.ones(2, requires_grad=True)

with torch.inference_mode():          # 写法一：with 语句
    out = x * 2

@torch.inference_mode()               # 写法二：装饰器
def predict(t):
    return t * 2

print(out.requires_grad, out.is_inference())   # False True

torch.inference_mode()                # 不生效：只创建了对象，没有进入
print(torch.is_inference_mode_enabled())       # False
```

#### 底层实现：比 `no_grad` 多做了什么

`no_grad` 只改一个标志，算子仍然会经过 Autograd 这一层，只是在里面发现"不用记录"后放行。`inference_mode` 进一步让算子**完全绕过 Autograd 这一层**，并且让新建的 Tensor 不带 Autograd 需要的簿记信息。进入时做三件事（源码：[`c10::InferenceMode`](https://github.com/pytorch/pytorch/blob/v2.16.0/c10/core/InferenceMode.h#L54-L74)）：

| 做了什么 | 效果 |
|---|---|
| 把线程局部的 `grad_mode` 设为 `False`、`inference_mode` 设为 `True` | `no_grad` 的效果全部具备：`torch.is_grad_enabled()` 是 `False` |
| 把 Autograd 相关的 dispatch key 加入当前线程的"排除集合" | 算子分发时直接跳到后端实现，不进入 Autograd 的包装代码 |
| 把 `ADInplaceOrView` 这个 dispatch key 移出"包含集合" | 原地操作和 view 操作不再维护版本号和 view 关系 |

Table: 进入 inference_mode 时修改的线程局部状态

dispatch key 是 PyTorch 决定"一次算子调用依次经过哪几层处理"的机制，[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)会展开讲；这里只需要知道 Autograd 是其中一层，`inference_mode` 把这一层整个跳过了。

在这个模式里新建的 Tensor 叫 **inference tensor**。它和普通 Tensor 的差别在创建时就定下了（源码：[`TensorImpl` 构造函数](https://github.com/pytorch/pytorch/blob/v2.16.0/c10/core/TensorImpl.cpp#L165-L192)）：

| | 普通 Tensor（包括 `no_grad` 下创建的） | inference tensor |
|---|---|---|
| Autograd 相关的 dispatch key | 有 | 没有 |
| 版本计数器 | 有，每次原地修改加 1 | 没有，读 `_version` 会报错 |
| `is_inference()` | `False` | `True` |

Table: 普通 Tensor 与 inference tensor 的差别

省掉的就是这些簿记：不分配版本计数器、不维护 view 关系、算子少走一层分发。

#### 代价：inference tensor 离开后受限制

因为没有版本计数器，Autograd 无法检查一个 inference tensor 是否被原地修改过，所以离开 `inference_mode` 之后对它有两条限制：

```python title='inference tensor 离开 inference_mode 之后的限制'
x = torch.ones(2, requires_grad=True)
with torch.inference_mode():
    c = torch.ones(2)

(x + c).sum().backward()   # 可以：加法的反向不需要保存 c

x * c
# RuntimeError: Inference tensors cannot be saved for backward. ...
# 乘法的反向需要 c 的值，forward 要把 c 保存进图里，执行到这一行就被拒绝

c.add_(1)
# RuntimeError: Inplace update to inference tensor outside InferenceMode is not allowed.
```

官方文档的说法是"inference tensor 不能参与 autograd"。源码里实际的检查更窄：只有当它需要**被保存下来供反向使用**时才报错（[`SavedVariable` 构造函数](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/csrc/autograd/saved_variable.cpp#L28-L44)里的注释说明了这一点），而一个 Tensor 会不会被保存取决于具体算子的导数公式。写代码时按文档那条更严的规则来最省心：**`inference_mode` 里产生的 Tensor 不要再拿去参与训练**；确实需要，就先 `clone()` 得到一个普通 Tensor。

因此 `inference_mode` 适合明确隔离的推理路径，不适合包住一段之后还需要训练的混合逻辑；后者用 `no_grad()`。

### 4. 三者的区别

| 机制 | 是否创建新 Tensor | 是否复制数据 | 是否连接原计算图 | 典型用途 |
|---|---:|---:|---:|---|
| `detach()` | 是一个新的 Tensor 视图 | 通常否 | 否 | 将结果交给日志、缓存或非梯度逻辑 |
| `no_grad()` | 由内部操作决定 | 由内部操作决定 | 不记录新图；结果是普通 Tensor，之后可以参与训练 | 验证、评估、临时关闭梯度 |
| `inference_mode()` | 由内部操作决定 | 由内部操作决定 | 不记录新图；结果是 inference tensor，之后不能被保存进图、不能原地修改 | 独立的高性能推理路径 |
| `detach().clone()` | 是 | 是 | 否 | 需要独立数据和独立梯度关系 |

Table: detach()、no_grad()、inference_mode() 与 detach().clone() 的区别

### 5. 和 `model.eval()` 的区别

推理代码里，`model.eval()` 常和 `no_grad()` 写在一起，但它和 Autograd 无关。`eval()` 把模型和每个子模块的 `training` 改成 `False`：Dropout 不再随机置 0，BatchNorm 改用保存好的统计量，不再用当前 batch 的。`train()` 把它改回 `True`。两者互不相干，谁也替代不了谁：

| | 控制什么 | 状态存在哪里 | 不做什么 |
|---|---|---|---|
| `model.train()` / `model.eval()` | Dropout、BatchNorm 等层走哪条分支 | 每个 Module 对象的 `training` 属性 | 不关闭梯度：`eval()` 之后 forward 照样建图、照样占激活内存 |
| `no_grad()` / `inference_mode()` | Autograd 是否记录计算图 | 当前线程的标志 | 不改变层的行为：`train()` 状态下 Dropout 照样随机置 0 |

Table: eval() 与 no_grad() / inference_mode() 的职责对照

```python title='两者互不替代：只 eval 仍然建图，只 no_grad 时 Dropout 仍然生效'
net = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.5))

net.eval()
out = net(torch.ones(2, 4))
print(out.requires_grad)        # True：eval() 没有关闭梯度

net.train()
with torch.no_grad():
    print(net[1](torch.ones(1, 6)))   # 仍有位置被置 0：no_grad 没有关掉 Dropout
```

只写 `eval()` 不关梯度，推理会白白占用内存；只关梯度不写 `eval()`，推理结果会带随机性，BatchNorm 的统计量还会被推理数据改掉。所以推理时两者要一起写：先 `model.eval()`，再 `with torch.inference_mode():`；验证跑完要调回 `model.train()`。

`training` 怎样递归传下去、Dropout 和 BatchNorm 在两种状态下各算什么，见[《nn.Module》的「`train()` 与 `eval()`：递归改一个布尔值」一节](/pytorch-nn-module-registration-traversal-and-call.html#4-train-与-eval递归改一个布尔值)。

## 八、自定义 `autograd.Function`

### 1. 为什么需要自定义 Autograd？

如果使用已有的 PyTorch 算子，Autograd 通常已经知道它们的反向规则：

```python title='内置算子已自带反向规则：sin 与乘法'
y = torch.sin(x)
z = y * y
z.sum().backward()
```

但当你实现了一个新的算子，或者希望用特殊方式计算 backward，就需要告诉 Autograd：

- forward 如何计算结果？
- backward 如何根据上游梯度计算输入梯度？

### 2. 一个平方算子

```python title='自定义 Square：forward 保存输入，backward 返回 2x·grad'
class Square(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return input * input

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        return grad_output * 2 * input
```

调用：

```python title='调用 Square.apply 并验证 x.grad = 6'
x = torch.tensor(3.0, requires_grad=True)
y = Square.apply(x)
y.backward()

print(x.grad)  # tensor(6.)
```

**说明**：

- forward：y = x²
- 局部导数：dy/dx = 2x
- 上游梯度：grad_output = dLoss/dy
- 输入梯度：dLoss/dx = grad_output × 2x

`forward` 和 `backward` 并不是被同一段代码先后调用的：`forward` 由 `Square.apply()` 立即执行，`backward` 则要等到 `y.backward()` 时由 Autograd 引擎回调，两者之间靠 `ctx` 传递状态。下图横轴是时间，每个角色一行，竖箭头是跨角色的调用或返回，编号对应图下的步骤：

![自定义 Function 的时间线：forward 由 apply 立即执行，backward 由引擎回调，ctx 在两者之间传状态](/img/in-post/pytorch-autograd-custom-function-timeline.svg)

1. 调用方 `Square.apply(x)`，`forward` 立即执行；
2. `forward` 里 `ctx.save_for_backward(x)`，x 挂在反向节点上；
3. `forward` 返回 `y = x*x`，`y.grad_fn = SquareBackward`。到这里 forward 结束，图已建好；
4. 调用方 `y.backward()`，进入 engine；
5. engine 回调 `backward(ctx, dL/dy)`；
6. `backward` 读 `ctx.saved_tensors`；
7. 拿到 `(x,)`；
8. `backward` 返回 `dL/dy * 2x`；
9. 没有 `retain_graph=True` 时，engine 在这个节点返回后马上调 `release_variables()`，节点释放它的 saved tensors（节点对象本身还在，`y.grad_fn` 仍指着它）；
10. engine 再执行下一个节点 `AccumulateGrad`：`x.grad += …`，然后 `y.backward()` 返回。

第 9 步在第 10 步之前：saved tensors 是节点一返回就释放的，不用等梯度写进 `x.grad`（[`evaluate_function`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/csrc/autograd/engine.cpp#L1281-L1286)：`call_function` 之后紧接着 `fn.release_variables()`，然后才把输出交给下一个节点）。

> [!NOTE] Java 经验参照：不是事件监听器
> 「`backward` 由引擎回调」容易让人联想到 Java 的 `Listener` 或 `CompletableFuture` 回调，两者只有「由框架在稍后调用」这一点相同。监听器回答的是某个事件发生后调用哪些函数，彼此独立，返回值通常没人用；反向节点的调用顺序由计算图的依赖关系决定，每个节点接收上游梯度、按局部导数算出结果，这个返回值就是下一个节点的输入。节点也不是长期注册的：每次 forward 新建，backward 之后随图回收。

### 3. `ctx.save_for_backward()`

forward 阶段可以把 backward 所需的 Tensor 保存到 `ctx`：

```python title='forward 里 save_for_backward'
ctx.save_for_backward(input)
```

保存的 Tensor 会影响计算图和内存生命周期，因此不能把所有中间结果都无条件保存。

如果 backward 只需要一个标量配置，也可以保存普通属性：

```python title='标量配置直接存成 ctx 属性'
ctx.alpha = alpha
```

Tensor 和非 Tensor 状态的保存方式不同，应根据 backward 的需要选择。

### 4. 多输入和不可导输入

一个函数可能有多个输入：

```python title='多输入的 Scale：alpha 不可导，返回 None'
class Scale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, alpha):
        ctx.alpha = alpha
        return input * alpha

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output * ctx.alpha, None
```

backward 返回值的个数和位置必须与 forward 的输入一一对应。这里 `alpha` 是普通数值，没有梯度，对应的位置返回 `None`。

`alpha` 是 Tensor 时，它也可能需要梯度：`y = input × alpha`，对 `alpha` 的导数是 `input`，各个位置的梯度要加起来。`ctx.needs_input_grad` 是一组布尔值，按输入的顺序说明哪几个需要梯度；不需要的那一路返回 `None`，不必白算：

```python title='alpha 是标量 Tensor：按 needs_input_grad 决定算哪几路'
class ScaleTensor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, alpha):
        ctx.save_for_backward(input, alpha)
        return input * alpha

    @staticmethod
    def backward(ctx, grad_output):
        input, alpha = ctx.saved_tensors
        grad_input = grad_alpha = None
        if ctx.needs_input_grad[0]:
            grad_input = grad_output * alpha
        if ctx.needs_input_grad[1]:
            grad_alpha = (grad_output * input).sum()
        return grad_input, grad_alpha

data = torch.tensor([1., 2.])                      # 不需要梯度
alpha = torch.tensor(3., requires_grad=True)
ScaleTensor.apply(data, alpha).sum().backward()

print(data.grad, alpha.grad)   # None tensor(3.)，即 1 + 2
```

### 5. 怎样验证自己写的 backward

backward 写错了不会报错，只会给出错误的梯度。`torch.autograd.gradcheck` 用数值方法核对：把每个输入加减一个很小的数（默认 `1e-6`），用输出的变化量算出导数，再和 backward 给出的结果比较。

```python title='gradcheck：正确的 Square 与写错系数的 WrongSquare'
from torch.autograd import gradcheck, gradgradcheck

x = torch.randn(4, dtype=torch.float64, requires_grad=True)
print(gradcheck(Square.apply, (x,)))       # True：一阶梯度正确
print(gradgradcheck(Square.apply, (x,)))   # True：对梯度再求导也正确

class WrongSquare(Square):
    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        return grad_output * 3 * input     # 应该是 2

x = torch.tensor([3.], dtype=torch.float64, requires_grad=True)
gradcheck(WrongSquare.apply, (x,))
```

```text title='写错时的报错'
GradcheckError: Jacobian mismatch for output 0 with respect to input 0,
numerical:tensor([[6.0000]], dtype=torch.float64)
analytical:tensor([[9.]], dtype=torch.float64)
```

`numerical` 是用差值算的 `2 × 3 = 6`，`analytical` 是 backward 给出的 `3 × 3 = 9`。

输入必须用 float64。float32 只有约 7 位有效数字，加减 `1e-6` 产生的变化大半被舍入误差盖住，正确的 backward 也会被判错。

`gradcheck` 只管数学是否正确，其余的要另外测：

| 检查什么 | 用什么检查 |
|---|---|
| forward 的数值 | 和用内置算子写的版本比较，`torch.allclose` |
| 一阶梯度 | `gradcheck`，换几种 shape，包括空 Tensor 和边界值 |
| 二阶梯度 | `gradgradcheck`；不打算支持时，给 backward 加 `@once_differentiable`，求二阶时会明确报错 |
| 非连续内存的输入 | 传入转置或切片得到的 Tensor，再跑一遍 `gradcheck` |
| 其他 dtype 和 device | 同一输入，和 CPU 上 float64 的结果比较，误差放宽到该精度 |
| 非法输入 | `pytest.raises` 确认报错 |
| 保存的内存有没有释放 | 循环多次 forward 和 backward，看 `torch.cuda.memory_allocated()` 是否持续上涨 |

Table: 自定义 Function 的检查项

## 九、实现一个 Mini-Autograd

### 1. 实践目标

PyTorch 的 Autograd 内部包含复杂的 C++ 和 Python 组件，但可以用一个很小的系统复现核心思想：

- 每个值知道它的父节点
- 每个运算保存局部梯度函数
- 从结果开始反向拓扑遍历
- 把梯度累加到父节点

为了聚焦计算图，本实践使用 Python 标量，不实现 Tensor、dtype、device 和广播。

### 2. Value 节点

```python title='Value 节点：data、grad、parents、backward_fn'
class Value:
    def __init__(self, data, parents=(), op=""):
        self.data = data
        self.grad = 0.0
        self.parents = tuple(parents)
        self.op = op
        self.backward_fn = lambda: None
```

每个 Value 包含：

- **data**
  - 当前数值
- **grad**
  - 当前累积梯度
- **parents**
  - 当前节点依赖的父节点，按运算输入的顺序存成元组，拓扑排序的访问顺序因此是确定的
- **backward_fn**
  - 当前节点如何把梯度传给父节点

### 3. 实现加法

```python title='Mini-Autograd 的加法：梯度原样传给两个输入'
def add(left, right):
    result = Value(left.data + right.data, (left, right), "+")

    def backward():
        left.grad += result.grad
        right.grad += result.grad

    result.backward_fn = backward
    return result
```

因为加法对两个输入的局部导数都是 1（`d(left + right)/dleft = d(left + right)/dright = 1`），所以两个父节点都接收相同的上游梯度。

### 4. 实现乘法

```python title='Mini-Autograd 的乘法：梯度乘以对方的值'
def multiply(left, right):
    result = Value(left.data * right.data, (left, right), "*")

    def backward():
        left.grad += right.data * result.grad
        right.grad += left.data * result.grad

    result.backward_fn = backward
    return result
```

因为乘法对一个输入的局部导数是另一个输入的值：`d(left × right)/dleft = right`，`d(left × right)/dright = left`。

### 5. 拓扑排序

#### 5.1 为什么要排序

反向时，一个节点要把自己的 `grad` 乘上局部导数传给父节点。如果它的 `grad` 还没收齐就执行，传出去的就是错的。例如 `a = 2`，`b = a × a`，`c = b × 3`，`d = c + b`。`b` 被用了两次，它的梯度要等 `d` 和 `c` 两路都到齐：

![执行顺序对梯度的影响：b 只收到一路就执行，a 的梯度是 4；等两路到齐再执行，a 的梯度是 16](/img/in-post/pytorch-autograd-and-dynamic-computation-graph-topo-order.svg)

`d = a² × 3 + a² = 4a²`，导数是 `8a = 16`，右边正确。用上面的 `add`、`multiply` 按两种顺序各执行一遍：

```python title='同一张图，两种执行顺序'
a = Value(2.0)
b = multiply(a, a)
c = multiply(b, Value(3.0))
d = add(c, b)

def run(order):
    for node in (a, b, c, d):
        node.grad = 0.0
    d.grad = 1.0
    for node in order:
        node.backward_fn()
    return a.grad

print(run([d, b, c]))   # 4.0：b 只收到 1 就执行了
print(run([d, c, b]))   # 16.0：b 收到 1 + 3 = 4 再执行
```

规则是：**用到一个节点的所有运算都执行完，才轮到它**。满足这个规则的顺序就是拓扑排序的逆序。

[第五章的动画](#1-一次-backward-的过程)里，PyTorch 引擎用的是依赖计数：每收到一路梯度，计数减 1，减到 0 才执行。它和拓扑排序保证的是同一件事，只是一个边执行边数，一个先排好顺序。

#### 5.2 怎样排

从结果出发做深度优先遍历，先访问所有父节点，再把自己放进列表：

```python title='build_topological_order：DFS 后序'
def build_topological_order(root):
    visited = set()
    order = []

    def visit(node):
        if node in visited:
            return
        visited.add(node)
        for parent in node.parents:
            visit(parent)
        order.append(node)

    visit(root)
    return order
```

对上面的例子，得到的顺序是 `a`、`b`、常数 3、`c`、`d`，每个节点都排在它的父节点后面。反向时倒过来：`d`、`c`、常数 3、`b`、`a`，`b` 排在 `d` 和 `c` 之后。

### 6. 实现 backward

```python title='Mini-Autograd 的 backward：清零、root.grad = 1、逆序调用'
def backward(root):
    for node in build_topological_order(root):
        node.grad = 0.0

    root.grad = 1.0

    for node in reversed(build_topological_order(root)):
        node.backward_fn()
```

一个更完整的实现通常会避免重复构建拓扑序，这里为了突出概念保持简单。

> [!NOTE] PyTorch 的 backward 不清零
> 这里每次先把所有 `grad` 清零，是为了让代码简单，反复调用也得到同样的结果。PyTorch 的 `backward()` 不清零，多次调用会在 `.grad` 上累加（[第五章](#2-梯度默认会累积)），清零要自己调 `zero_grad()`。

### 7. 运行一个例子

```python title='运行例子：d = a × b + a'
a = Value(2.0)
b = Value(3.0)
c = multiply(a, b)
d = add(c, a)

backward(d)

print(d.data)  # 8.0
print(a.grad)  # 4.0
print(b.grad)  # 2.0
```

数学上：

```text title='手算验证 ∂d/∂a = 4，∂d/∂b = 2'
d = a × b + a

∂d/∂a = b + 1 = 4
∂d/∂b = a = 2
```

对应的 Value 图如下：实线是 `parents` 关系，虚线是逆拓扑序执行 `backward_fn` 时的梯度流。`a` 同时是 `c` 和 `d` 的父节点，两条路径的梯度在 `a.grad` 上累加（`+=`），这正是 `∂d/∂a = b + 1` 的来源：

```mermaid
%% 图：Mini-Autograd 的 Value 图：实线是 parents，虚线是逆拓扑序的梯度流，a 的两条路径在 grad 上累加
flowchart TB
    va["a = Value(2.0)<br/>grad = 3 + 1 = 4"]
    vb["b = Value(3.0)<br/>grad = 2"]
    vc["c = multiply(a, b) = 6.0<br/>op = *, parents = (a, b)<br/>grad = 1"]
    vd["d = add(c, a) = 8.0<br/>op = +, parents = (c, a)<br/>grad = 1（root）"]
    va --> vc
    vb --> vc
    vc --> vd
    va --> vd
    vd -.->|"c.grad += 1"| vc
    vd -.->|"a.grad += 1"| va
    vc -.->|"a.grad += b.data × 1 = 3"| va
    vc -.->|"b.grad += a.data × 1 = 2"| vb
    classDef leaf fill:#e8f5e9,stroke:#2e7d32;
    classDef inner fill:#e3f2fd,stroke:#1565c0;
    class va,vb leaf;
    class vc,vd inner;
```

Mini-Autograd 只有很少的代码，却已经包含了 Autograd 的核心结构：

1. Value
2. 父节点关系
3. 局部导数
4. 拓扑排序
5. 逆序传播
6. 一次 backward 内，多条路径的梯度相加

第 6 条指的是 `a.grad` 上那次 `3 + 1`。

### 8. Mini-Autograd 与 PyTorch Autograd 的差异

Mini-Autograd 没有实现：

- 多维 Tensor；
- Storage 和 stride；
- dtype 和 device；
- 广播；
- 原地操作检查；
- 高阶梯度；
- 多线程和异步设备执行；
- C++ Autograd Node；
- saved Tensor 生命周期管理；
- 多次 backward 之间的梯度累积。

它不是 PyTorch 的替代品，而是一个帮助理解反向传播的数据结构实验。

## 十、Autograd 常见问题与排查方法

Autograd 的问题大多集中在几类：链路没接上、链路被切断、保存值被改、状态没清、图已释放。按下表的顺序排查，每一步只回答一个问题，后面几个小节分别展开：

| 步 | 先看 | 若是 | 处理 |
|---|---|---|---|
| 1 | 目标 Tensor / 参数 `requires_grad=True`？ | 否 | 设 `requires_grad=True`；检查参数是否被误冻结 |
| 2 | `loss.grad_fn` 存在？沿路径打印 `requires_grad` / `grad_fn` | 否 | 链路被切断：`detach()`、`no_grad()`、`inference_mode()`、`.item()`、不可导操作 |
| 3 | 报 "modified by an inplace operation"？ | 是 | in-place 修改了被保存的值：移除 `add_()` 等或改用 out-of-place |
| 4 | 梯度是预期的整数倍、或随 step 单调变大？ | 是 | 忘了 `zero_grad()`，梯度在 `.grad` 上累积 |
| 5 | 第二次 backward 报 "Trying to backward through the graph a second time"？ | 是 | 图已释放：重新 forward；有明确理由时 `retain_graph=True` |
| 6 | 是 non-leaf 的 `.grad` 为 `None`？ | 是 | 正常现象；调试时用 `retain_grad()` |
| 7 | 以上都不是，数值 NaN / Inf | — | 检查输入、dtype、lr；`set_detect_anomaly(True)` 定位 |

Table: Autograd 问题的排查顺序

### 1. `element 0 of tensors does not require grad`

常见原因：

- 输入没有设置 `requires_grad`；
- 模型参数被错误地冻结；
- forward 在 `no_grad()` 中执行；
- 中间结果被 `detach()`；
- 使用了不可导操作；
- 取出了 Python 标量后继续计算。

排查时可以沿路径打印：

```python title='沿路径打印 requires_grad 与 grad_fn 排查'
print(inputs.requires_grad)
print(outputs.requires_grad)
print(outputs.grad_fn)
print(loss.requires_grad)
print(loss.grad_fn)
```

### 2. `grad is None`

需要先区分：

- 这是正常的 None
- 还是梯度链路断了？

可能原因：

- Tensor 是 non-leaf，默认不保留 `.grad`；
- Tensor 没有参与最终 loss；
- `requires_grad=False`；
- 中间调用了 `detach()`；
- backward 尚未执行；
- 梯度被设为 `None`。

对模型参数，可以检查：

```python title='检查每个参数的 requires_grad 与 grad 是否为 None'
for name, parameter in model.named_parameters():
    print(name, parameter.requires_grad, parameter.grad is None)
```

### 3. 计算图被意外保留

症状是显存每步涨一点，直到 OOM。通常是把还连着图的 Tensor 存进了长期存在的容器：

```python title='三种意外保留计算图的写法'
history.append(loss)
outputs_cache.append(outputs)
metrics[step] = hidden_state
```

原因和改法见[第六章第 2 节](#2-保存输出可能保存整张图)：只要数值用 `item()`，要 Tensor 用 `detach()`。

不要无条件使用 `detach()`，因为它会切断之后可能需要的梯度关系；也不要无条件使用 `clone()`，因为它会产生数据复制。

### 4. In-place 操作导致 backward 失败

```python title='对需要梯度的 leaf 做 in-place：立刻报错'
x = torch.randn(3, requires_grad=True)
y = x * x
x.add_(1)        # 立刻报错：a leaf Variable that requires grad is being used in an in-place operation
```

对需要梯度的 **leaf** Tensor 做 in-place，Autograd 在操作发生的那一刻就拒绝——不等到 backward。更隐蔽的是对**中间结果**做 in-place：

```python title='对中间结果做 in-place：backward 时才报错'
x = torch.randn(3, requires_grad=True)
a = torch.exp(x)
a.add_(1)        # 允许
a.sum().backward()   # 这里才报：modified by an inplace operation
```

`exp` 的反向需要它自己的输出 `a`，`SavedVariable` 保存了 `a` 并记下 version；`add_` 让 version +1，backward 时检查到不一致才报错。哪些算子会保存哪些输入由 `derivatives.yaml` 决定，所以同一个 in-place 有时安全、有时报错。

遇到 in-place 相关错误时，先移除 in-place 操作验证正确性，再判断是否有必要通过更安全的方式优化内存。

### 5. 梯度异常和数值稳定性

Autograd 只负责按照定义计算梯度，不保证梯度一定数值稳定。出现 NaN 或 Inf 时，还要检查：

- 输入是否包含 NaN/Inf；
- loss 是否溢出；
- dtype 是否过低；
- 学习率是否过大；
- 指数、对数和除法是否处在危险范围；
- 混合精度和 GradScaler 是否配置正确。

可以使用：

```python title='开启 set_detect_anomaly'
torch.autograd.set_detect_anomaly(True)
```

定位异常 backward，但它会增加大量开销，只适合调试阶段使用。

## 十一、本文小结

Autograd 的核心任务，是把数学上的链式法则变成一次沿动态计算图执行的反向遍历。

### 1. 计算图的基本结构

1. Tensor 运算
2. 记录父节点和局部导数
3. 形成动态计算图
4. 从结果节点逆序遍历
5. 计算和累积梯度

### 2. 关键对象

- **requires_grad**：是否需要追踪梯度
- **leaf Tensor**：没有 `grad_fn` 的 Tensor；其中 `requires_grad=True` 的（模型参数）在反向图里对应一个 `AccumulateGrad` 节点，梯度写进它的 `.grad`
- **grad_fn**：当前 Tensor 对应的反向关系
- **.grad**：保存到 Tensor 或 Parameter 上的梯度状态

### 3. 三种常用的梯度控制方式

- **detach()**：切断一个 Tensor 与原计算图的连接
- **no_grad()**：临时关闭新的梯度记录
- **inference_mode()**：面向纯推理的更强优化上下文

它们都不等价于 `model.eval()`。出错时的排查顺序见[第十章](#十autograd-常见问题与排查方法)的表。

### 4. Mini-Autograd 的核心

父节点 + 局部导数 + 拓扑排序 + 逆序遍历 + 多路梯度相加 = 自动求导的核心骨架。

### 5. 本篇涉及的源码位置

本篇讨论的机制在源码中的位置（对应[《PyTorch 整体介绍》第七章「代码视角——源码目录与库的分层」](/pytorch-overall-introduction.html#七第三张地图代码视角源码目录与库的分层)的代码地图）：

| 路径 | 内容 |
|---|---|
| `torch/csrc/autograd/engine.cpp` | 反向执行引擎：依赖计数、ready queue、按设备的工作线程 |
| `torch/csrc/autograd/node.h` | `Node`：`grad_fn` 在 C++ 中的基类，`next_edges` 构成计算图 |
| `torch/csrc/autograd/variable.h` | `AutogradMeta`：`requires_grad`、`grad_`、`grad_fn_` 存放在这里，挂在 TensorImpl 上 |
| `torch/csrc/autograd/saved_variable.h` | `SavedVariable`：保存中间值与 version counter 检查（in-place 报错的来源） |
| `tools/autograd/derivatives.yaml` | 每个算子的导数公式 |
| `torch/csrc/autograd/generated/`（构建后才存在） | 由上者生成：`Functions.cpp`（反向节点）与 `VariableType*.cpp`（注册到 Autograd Key 的包装 Kernel） |
| `torch/autograd/function.py`、`torch/csrc/autograd/custom_function.h` | Python 与 C++ 的自定义 `autograd.Function` |
| `torch/autograd/graph.py`、`torch/autograd/gradcheck.py` | `saved_tensors_hooks`；`gradcheck` 的有限差分实现 |

Table: 本篇涉及的源码位置

[《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html)将进入 Tensor 和 Autograd 之上的模型组织层：

> **`nn.Module` 如何管理模型层次、Parameter、Buffer、state_dict，并把这些对象连接到训练循环？**

## 十二、自测

1. `y = x * 2; z = y.sum()` 之后 `z.grad_fn`、`y.grad_fn`、`x.grad_fn` 各是什么？`x.is_leaf` 呢？

   <details markdown="1"><summary>答案</summary>

   `z.grad_fn` 是 `SumBackward0`，`y.grad_fn` 是 `MulBackward0`，`x.grad_fn` 是 `None`（叶子：没有 `grad_fn`，`requires_grad=True`），`x.is_leaf == True`；`z.grad_fn.next_functions` 指向 `y.grad_fn`，再指向 `x` 的 `AccumulateGrad`。

   </details>

2. 为什么反向传播从不显式构造 Jacobian？每个 `Node.apply` 算的是什么？

   <details markdown="1"><summary>答案</summary>

   一个 `[B, 4096] → [B, 4096]` 层的 Jacobian 每个样本是 $$4096^2$$ 个数；`apply` 算的是 VJP——上游梯度向量乘局部 Jacobian，每种算子有自己的高效公式（`derivatives.yaml` 里那一行），只需要与输入同形的输出。

   </details>

3. `a = x.exp(); a.add_(1); a.sum().backward()` 为什么报错？错误来自哪个机制？

   <details markdown="1"><summary>答案</summary>

   `exp` 的反向需要它的输出 `a`（$$\partial e^x / \partial x = e^x$$），`SavedVariable` 保存了 `a` 并记下 version；`add_` 原地修改让 version +1，反向时检查不一致报 “modified by an inplace operation”。

   </details>

4. `torch.no_grad()` 与 `torch.inference_mode()` 差在哪？推理评测该用哪个？

   <details markdown="1"><summary>答案</summary>

   `no_grad` 只是不记录 `grad_fn`，产生的 Tensor 仍是普通 Tensor、可以之后参与求导；`inference_mode` 更进一步：产出的 Tensor 没有 Autograd 相关的 dispatch key、没有 version counter，不能再作为**需要被保存**的输入进入 autograd（`x * c` 在 forward 执行到这一行时就报错，因为乘法的反向要保存 `c`；`x + c` 不保存 `c`，仍能正常求导），更快更省。纯推理用 `inference_mode`。

   </details>

5. 自定义 `autograd.Function` 的 `forward` 里用 `ctx.save_for_backward(x)` 与直接 `ctx.x = x` 差在哪？

   <details markdown="1"><summary>答案</summary>

   `save_for_backward` 走 `SavedVariable`：参与 version 检查、能被 `saved_tensors_hooks` 打包 / 卸载到 CPU、不制造循环引用；`ctx.x = x` 是普通属性，绕过全部机制，可能悬垂或泄漏（输出保存自己时形成环）。

   </details>

6. `y = W x`，`W` 是 2 × 3，`x = (1, 0, -1)`，上游梯度 `v = (2, -1)`。`W.grad` 是多少？算它需要 `W` 的值吗？

   <details markdown="1"><summary>答案</summary>

   `∂L/∂W[i, j] = v[i] × x[j]`，第一行 `2 × (1, 0, -1) = (2, 0, -2)`，第二行 `-1 × (1, 0, -1) = (-1, 0, 1)`。不需要 `W` 的值，需要的是 `x`；算 `x.grad` 才需要 `W`。见[第二章第 3.5 小节](#35-同一步还要算参数-w-的梯度)。

   </details>

7. 一个函数有 1000 个输入、1 个输出，要得到输出对全部输入的导数，从前往后和从后往前各要走几遍？如果是 1 个输入、1000 个输出呢？

   <details markdown="1"><summary>答案</summary>

   1000 个输入、1 个输出：从前往后 1000 遍，从后往前 1 遍。1 个输入、1000 个输出正好反过来：从前往后 1 遍，从后往前 1000 遍。训练是第一种情形。见[第二章第 3.8 小节](#38-为什么从-loss-往回走)。

   </details>

8. 8 个样本切成 4 个 micro-batch，每个 loss 是 2 个样本的平均，直接累加 4 次 `backward()`。`.grad` 是整批平均梯度的几倍？怎样改？

   <details markdown="1"><summary>答案</summary>

   4 倍。每个 loss 先除以 4 再 `backward()`。见[第五章第 3 节](#3-为什么梯度累积是有用的)。

   </details>

[^q0]: 方向与幅度由 **loss 对每个参数的梯度**给出，Autograd 负责算出它：前向时动态记录计算图，`loss.backward()` 沿图反向传播，每个节点算一次 VJP（上游梯度 × 局部 Jacobian，从不物化 Jacobian），叶子的梯度累加到 `.grad`；优化器再拿 `.grad` 决定每个参数走多远。详见[第二章](#二从数学求导到自动求导)、[第三章](#三动态计算图每次执行都记录一条新路径)、[第五章](#五backward反向传播与梯度累积)。
[^q1]: 决定这个 Tensor 参与的运算是否被记录进计算图：梯度记录开着、算子可微时，任一输入 `requires_grad=True`，输出就带 `grad_fn` 且 `requires_grad=True`；全为 `False` 则不建图、不保存中间值。它是「要不要追踪」的开关，不是「有没有梯度」。详见[第四章](#四requires_gradleaf-tensor-与-grad_fn)。
[^q2]: 没有 `grad_fn` 的 Tensor 就是 leaf（参数、输入，也包括没被 Autograd 记录的运算结果），有 `grad_fn` 的是 non-leaf；看的是结果，不是创建方式。反向结束后默认只有 `requires_grad=True` 的 leaf 会填 `.grad`，non-leaf 的梯度算完即丢（要看得用 `retain_grad()` 或 hook）。详见[第四章](#四requires_gradleaf-tensor-与-grad_fn)。
[^q3]: 指向创建这个 Tensor 的反向节点（一个 `Node` 对象，如 `MulBackward0`）：它知道怎么算这一步的 VJP、保存了反向需要的输入（`SavedVariable`），并通过 `next_functions` 指向输入 Tensor 的 `grad_fn`——沿这条链走到头就是整张图。详见[第四章](#四requires_gradleaf-tensor-与-grad_fn)。
[^q4]: 因为 `backward()` 对 leaf 的 `.grad` 做的是 `+=` 而不是 `=`：同一个参数在图里被多处使用、或多次调用 `backward()`（梯度累积、多任务 loss）时，各路梯度要相加。代价是每个 step 前必须 `zero_grad()`，否则上一步的梯度混进来。详见[第五章](#五backward反向传播与梯度累积)。
[^q5]: 前向执行每个需要梯度的算子时就地创建节点（动态图，每次前向一张新图）；`backward()` 默认执行完就释放各节点保存的中间值（`retain_graph=False`），节点本身在没有 Tensor 引用它的 `grad_fn` 时随引用计数回收。详见[第三章](#三动态计算图每次执行都记录一条新路径)、[第六章](#六计算图中的保存值与生命周期)。
[^q6]: 因为 Tensor 通过 `grad_fn` 持有节点，节点通过 `SavedVariable` 持有前向中间值，中间值又通过自己的 `grad_fn` 持有上游节点——保存一个 non-leaf 输出（比如把 `loss` 存进 list 而不是 `loss.item()`），整条链连同所有保存的激活都活着，显存一步步涨。详见[第六章](#六计算图中的保存值与生命周期)。
[^q7]: `detach()` 作用于一个 Tensor：返回共享数据、但切断与图连接的新 Tensor。`no_grad()` 是线程局部的开关：作用域内的运算都不建图，但已有的图不受影响，产生的 Tensor 仍可被后续带梯度的运算使用。`inference_mode()` 更激进：除了不建图还省掉 version counter 与 view 元数据的维护，更快，但产生的 Tensor 之后**不能**再作为需保存的输入进入 autograd（`x * c` 报错，`x + c` 仍可）。详见[第七章](#七detachno_grad-与-inference_mode)。
[^q8]: 写一个 `torch.autograd.Function` 子类，实现 `forward`（用 `ctx.save_for_backward` 存反向需要的值）与 `backward`（接上游梯度，返回对每个输入的 VJP），用 `apply` 调用；自定义算子则通过 `torch.library.register_autograd` 挂上同样的两个函数。用 `gradcheck`（float64 有限差分）验证。详见[第八章](#八自定义-autogradfunction)。
[^q9]: 节点保存的输入带 version counter；in-place 操作修改被保存的 Tensor 后 version 变了，反向时 `SavedVariable` 检查到不一致就报 `one of the variables needed for gradient computation has been modified by an inplace operation`。哪些算子保存哪些输入由 `derivatives.yaml` 决定，所以同一个 in-place 有时安全、有时报错。详见[第六章](#六计算图中的保存值与生命周期)、[第十章](#十autograd-常见问题与排查方法)。
