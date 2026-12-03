---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（06）：Dispatcher 与算子系统"
subtitle: "The Dispatcher and Operator System in PyTorch"
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-12-03
---

[《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html)和[《训练系统》](/pytorch-training-system-optimizer-dataloader-and-checkpoint.html)讨论了模型对象与训练系统：Module 如何组织子模块、Parameter 和 Buffer，Optimizer 如何更新参数，DataLoader 如何把数据送入训练循环。

但写下：

```python title='一行 z = x + y'
z = x + y
```

到底是谁决定了这个操作对应哪个算子、`x` 和 `y` 位于哪个设备、当前是否需要 Autograd、最终应该调用哪个实现？[^q0]

这些问题属于 PyTorch 的**算子系统（Operator System）**。本文不会一开始分析复杂的 Attention，而是选择最简单的 `add` 算子，从两个视角把算子系统拆开：**算子开发者在构建时做了什么**，以及**算子使用者在调用时发生了什么**。

> **Dispatcher 解决的不是“调用哪个 Python 函数”，而是“在当前运行时上下文中，如何为一个抽象算子选择正确的实现路径”。**

## 一、总览：两个维度与一张注册表

`z = x + y` 看起来是一次普通的函数调用，但同一个加法要按输入和上下文落到不同的实现（[下面第 1 节](#1-tensor-操作不是普通函数调用)）。算子系统用一张表解决这个问题：开发态把实现填进去，运行态按 Tensor 和上下文从里面查出来。下图是这条链，括号里是展开它的章节。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：算子系统总览：开发态经 torchgen 把实现填进 OperatorEntry，运行态用 DispatchKeySet 从同一张表里查出 KernelFunction
flowchart TB
    subgraph DEV["开发态：构建时与库加载时"]
        direction TB
        DECL["<b>声明（第二章）</b><br/>• native_functions.yaml：Schema、variants、dispatch<br/>• derivatives.yaml：反向公式"]
        TG["<b>torchgen 代码生成（第五章）</b><br/>• Python 绑定<br/>• at::add<br/>• 注册代码<br/>• Autograd 包装"]
        IMPL["<b>手写实现（第四章）</b><br/>aten/src/ATen/native/ 下的 at::native::add 等"]
        REG["<b>注册（第三章）</b><br/>• TORCH_LIBRARY_IMPL 里的 m.impl<br/>• 共享库加载时执行"]
        DECL --> TG --> REG
        IMPL --> REG
    end
    subgraph TABLE["Operator Table：Dispatcher 单例持有（第三章）"]
        OE["<b>OperatorEntry：每个算子一个</b><br/>• schema_：FunctionSchema<br/>• dispatchTable_：DispatchKey 下标 → KernelFunction"]
    end
    subgraph RUN["运行态：每次算子调用"]
        direction TB
        ENTRY["<b>入口（第六章）</b><br/>• torch.add → Python 绑定 → at::add<br/>• 拿着 add.Tensor 的 OperatorHandle 进入 Dispatcher"]
        KS["<b>DispatchKeySet（第七章）</b><br/>• 各输入 Tensor 的 KeySet 做 OR<br/>• 加 TLS included、减 TLS excluded<br/>• 掩掉 fallthrough"]
        PICK{"取最高优先级的 DispatchKey<br/>查 dispatchTable_"}
        WRAP["<b>功能 Key 的 KernelFunction（第七章）</b><br/>如 AutogradCUDA：记录 AddBackward0"]
        BACK["<b>后端 Key 的 KernelFunction（第八章）</b><br/>• CPU / CUDA / Meta：at::native::add<br/>• TensorIterator → 逐元素 Kernel"]
        ENTRY --> KS --> PICK
        PICK -- "功能 Key" --> WRAP
        WRAP -- "去掉自身 Key，再次分发" --> PICK
        PICK -- "后端 Key" --> BACK
    end
    DEV -- "填表" --> TABLE
    TABLE -- "查表" --> RUN
    classDef table fill:#fdf2e3,stroke:#c98a2b;
    class OE table;
```

- **声明**：`aten/src/ATen/native/native_functions.yaml` 里每个算子一条，写明 Schema（名字、参数、返回值、alias）、暴露成函数还是方法、哪个 DispatchKey 用哪个实现函数；反向公式在 `tools/autograd/derivatives.yaml`。它们是源码树里的文本，只在构建时被读取。自定义算子不写 YAML，用 `torch.library` / `TORCH_LIBRARY` 在代码里声明。
- **torchgen**：源码树里的 Python 包，构建时读两份 YAML：`torchgen/gen.py` 生成 C++ 入口 `at::add` 和各后端的注册文件，`tools/autograd/` 下的脚本用它生成 Python 绑定与 Autograd 包装。产物是 C++ 源文件，随后编进 `libtorch`。
- **手写实现**：`at::native::add` 这类函数，放在 `aten/src/ATen/native/`，是开发者真正写计算逻辑的地方。
- **注册**：`TORCH_LIBRARY_IMPL` 展开成一个静态对象，共享库加载时它的构造函数运行，把「算子名、DispatchKey、函数」登记进 Dispatcher。所以表是在进程启动、`import torch`（或加载扩展库）时填好的，不是编译期的常量。
- **OperatorEntry**：Dispatcher 单例为每个算子（含 overload，如 `add.Tensor`）保存的一个条目，里面有 Schema 和 `dispatchTable_`——一个按 DispatchKey 下标的定长数组，每个槽位是一个 `KernelFunction`（对实现函数指针的封装）。全部 OperatorEntry 合起来就是本文说的 Operator Table。
- **OperatorHandle**：指向某个 OperatorEntry 的句柄。`at::add` 第一次被调用时按名字查到它并缓存，之后每次调用直接用，不再查哈希表。
- **DispatchKey 与 DispatchKeySet**：DispatchKey 是表里的列——后端（CPU、CUDA、Meta）或一种横切能力（Autograd、Functionalize）；DispatchKeySet 是一次调用里「可能适用的 Key」的位集合，由输入 Tensor 自带的 Key 和线程局部状态合并得到，每次调用现算。
- **功能 Key 与后端 Key 的 KernelFunction**：优先级高的功能 Key 先被取到，它的实现做完自己的事（Autograd 记录 `AddBackward0`）后把自己从集合里去掉、再查一次表；最后落到后端 Key，那里才是计算数值的实现。

### 1. Tensor 操作不是普通函数调用

从 Python 代码看，`z = x + y` 很像一次普通的函数调用。但 PyTorch 还需要处理：

- x 的 dtype / device / layout / 是否需要梯度
- y 的 dtype / device / layout
- 当前的 Autograd 状态
- 当前的编译 / tracing 状态

同一个加法语义，可能需要对应不同的底层实现：

- CPU Tensor + CPU Tensor → CPU 上的实现
- CUDA Tensor + CUDA Tensor → CUDA 上的实现
- 需要 Autograd 的 Tensor 运算 → 先记录反向关系，再进入后端实现
- Meta Tensor → 只推断 shape、dtype 等元数据

如果每种组合都由 Python 代码手动判断，系统会迅速变成大量条件分支。算子系统的作用，就是把**统一的算子语义**与**具体的执行后端**解耦。

### 2. 两个维度

理解算子系统最容易犯的错误，是把所有名词——Schema、Dispatcher、ATen、Native Functions、TensorIterator、Kernel——排成一条直线。它们其实属于两个不同的时间轴：

| 维度 | 参与者 | 时间 | 三个步骤 |
|---|---|---|---|
| **开发态** | 算子开发者 | 构建时 | 定义 Schema → 注册实现到 DispatchKey → 编写实现 |
| **运行态** | 算子使用者 | 调用时 | 入口（Python API → C++ API）→ 分发（Dispatcher 查表选路）→ 执行（选中的实现运行） |

Table: 算子系统的两个维度：开发态与运行态

“分发”和“实现”在两个维度里都出现，但含义不同：

| | 开发态 | 运行态 |
|---|---|---|
| 分发 | **填表**：把实现注册到 Operator Table 的各个 DispatchKey | **查表**：Dispatcher 根据 DispatchKeySet 查表选路 |
| 实现 | **写代码**：Native Function / 自定义算子的实现函数，选择写法 | **被执行**：选中的实现运行，TensorIterator 遍历、Kernel launch |

Table: 分发与实现在两个维度里的含义

### 3. Operator Table：两个维度的交汇点

两个维度通过同一个数据结构连接：**Operator Table**——Dispatcher 内部为每个算子维护的一张 `DispatchKey → 实现` 表。开发者往里填，用户调用时从里查，也就是本章开头总览图中间的那一格。它的逻辑结构和内存布局在[第三章「Operator Table 长什么样」](#4-operator-table-长什么样)展开。

这与[《Python的动态机制及工程实践》第七章「应用一：组件注册与插件化管理」](/python-reflection-metaprogramming-and-plugin-architecture.html#七应用一组件注册与插件化管理)里的**注册表模式**是同一个骨架：稳定的接口契约，动态注册的实现，运行时按 key 查找。区别在 key 的维度：

- 业务注册表：key 是一个字符串（`"torch"` / `"tensorrt"`），启动时选定一个实现；
- Operator Table：key 是「算子 × DispatchKey」，其中 DispatchKey 要从多个 Tensor 的元数据和执行上下文合并出的 DispatchKeySet 里现取。

### 4. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 ~ 五 | 开发态 | 定义 → 注册 → 实现 → Codegen（横向粘合） |
| 六 ~ 八 | 运行态 | 入口 → 分发 → 执行 |
| 九 | 串起来 | `add` 的完整路径：开发者做了什么、用户调用时发生了什么、换一个上下文 |
| 十 | 小结 | 两个维度、容易混淆的名字、源码位置 |

Table: 本文的章节安排

## 二、开发态（1）：定义算子

### 1. Operator Schema

一个算子 Schema 可以抽象写成：

```text title='算子 Schema 的抽象写法'
add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
```

它描述：

- 算子名称与 overload 名（`add.Tensor`）；
- 参数数量、类型、名称和默认值；
- 返回值类型；
- 是否修改输入（mutability）；
- 输入和输出之间是否存在 alias 关系。

Schema 不是某个 Kernel 的实现，而是所有实现共同遵守的接口契约。

### 2. 原生算子：`native_functions.yaml`

PyTorch 的原生算子集中声明在 `aten/src/ATen/native/native_functions.yaml`，每个算子一条。`add.Tensor` 那一条简化后是：

```yaml title='native_functions.yaml 里 add.Tensor 的声明'
- func: add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  variants: function, method
  dispatch:
    CPU, CUDA: add        # 在 CPU 和 CUDA Key 下，实现函数叫 add
    Meta: add_meta        # 在 Meta Key 下，实现函数叫 add_meta
```

> [!NOTE] dispatch 两行是简化写法
> `func` 和 `variants` 两行与 v2.10.0 的真实文件一致。`dispatch` 下的两行是为了讲清结构而简化的，`add`、`add_meta` 是示意的函数名；真实声明怎么写、对应哪些代码，见[第四章「实现入口」](#1-实现入口被注册的那个函数)。

一条声明至少包含三类信息：`func` 是 Schema 本身（本章），`variants` 决定入口层生成什么（第五章），`dispatch` 是各 DispatchKey 对应的实现函数名（下一章：注册）。把这条声明逐段拆开，可以看到每一段各自决定了系统的哪一部分：

| 部分 | 片段 | 含义 | 决定什么 |
|---|---|---|---|
| Schema（`func`） | `add.Tensor` | 算子名.overload 名 | Python / C++ 入口的函数签名，是所有实现共同遵守的契约 |
| ^^ | `(Tensor self, Tensor other, *, Scalar alpha=1)` | 参数：名称 / 类型 / 默认值 | ^^ |
| ^^ | `-> Tensor` | 返回值 | ^^ |
| `variants` | `function` | 函数：`torch.add(x, y)` | 入口层生成什么 |
| ^^ | `method` | 方法：`Tensor.add`，即 `x.add(y)` | ^^ |
| `dispatch` | `CPU, CUDA: add` | CPU / CUDA 槽位 ← `at::native::add` | Operator Table 中 `add.Tensor` 一行哪些槽位由谁填 |
| ^^ | `Meta: add_meta` | Meta 槽位 ← `at::native::add_meta` | ^^ |
| ^^ | （不写） | Autograd 槽位由 Codegen 另行生成 | ^^ |

Table: 逐段拆开 add.Tensor 的声明：Schema、variants、dispatch

### 3. `add`、`add_` 和 `add.out`

「两个 Tensor 相加」这一个语义，在 `native_functions.yaml` 里不是一条声明，而是三条，各有自己的 Schema：

```yaml title='native_functions.yaml 里 Tensor 加法的三条声明（只留 func 与 variants）'
- func: add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  variants: function, method
- func: add_.Tensor(Tensor(a!) self, Tensor other, *, Scalar alpha=1) -> Tensor(a!)
  variants: method
- func: add.out(Tensor self, Tensor other, *, Scalar alpha=1, Tensor(a!) out) -> Tensor(a!)
```

三条的区别在「结果写到哪里」，通常叫 functional、in-place、out 三种形式：

| 形式 | Schema | Python 写法 | 是否修改输入 | 输出存储 |
|---|---|---|---|---|
| functional | `add.Tensor` | `z = torch.add(x, y)`、`z = x.add(y)` | 否 | 新分配 |
| in-place | `add_.Tensor` | `x.add_(y)` | 是，改 `x` | 复用 `x` 的 |
| out | `add.out` | `torch.add(x, y, out=o)` | 否 | 调用者给的 `o` |

Table: Tensor 加法的三种形式：functional、in-place、out

**说明**：「三种形式」和 `variants:` 字段是两回事。

- **三种形式**是三条不同的 Schema，在 Operator Table 里是三行，各自注册实现。
- **`variants:` 字段**写在每一条声明内部，说的是这一条 Schema 生成哪些 Python 入口：`function` 生成 `torch.add(x, y)`，`method` 生成 `x.add(y)`。上面 `add.Tensor` 写了两个，所以两种写法都有；`add_.Tensor` 只写 `method`，所以只有 `x.add_(y)`，没有 `torch.add_`；`add.out` 没写这个字段，默认是 `function`。

### 4. 为什么 alias 和 mutability 语义重要？

如果一个算子会修改输入，Autograd、编译器和调用者都必须知道哪个输入被修改、哪个输出与哪个输入共享存储：

```python title='add_ 与 + 的 alias / mutability 区别'
x.add_(y)     # 修改 x，其他 view 可见变化，backward 需要检查版本
z = x + y     # 不修改 x，分配新 Storage
```

Schema 中的 alias 标注（如 `Tensor(a!)`）是 Autograd 版本检查、编译器安全重排和内存复用的共同基础。

### 5. 导数声明：`derivatives.yaml`

原生算子的反向公式声明在 `tools/autograd/derivatives.yaml`：

```yaml title='derivatives.yaml 里 add.Tensor 的反向公式'
- name: add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  self: grad
  other: maybe_multiply(grad, alpha)
```

**说明**：

1. `name:` 不是又定义了一遍算子，而是把 Schema 原样抄一遍当作索引，说明「下面的公式属于 `add.Tensor`」。所以它看起来和 `native_functions.yaml` 里那一行一样。
2. 之后每一行的格式是 `输入名: 表达式`。左边是前向的一个输入，右边是一段 C++ 表达式，算的是**损失对这个输入的梯度**。表达式里的 `grad` 是约定好的名字，表示损失对**输出**的梯度，由反向传播从后面的节点传过来。
3. `add` 的前向是 `out = self + alpha * other`。`out` 对 `self` 的导数是 1，所以 `self` 的梯度就是 `grad` 本身，写作 `self: grad`。
4. `out` 对 `other` 的导数是 `alpha`，所以 `other` 的梯度是 `grad * alpha`。`maybe_multiply(grad, alpha)` 就是这个乘法，只是 `alpha` 等于 1 时直接返回 `grad`，省掉一次乘法（`torch/csrc/autograd/FunctionsManual.cpp`）。

**例子**：取 `alpha=2`，后面传来的 `grad` 是 `[1, 1, 1]`。

```python title='add 的反向公式代入数字：alpha=2'
x = torch.tensor([1., 2., 3.], requires_grad=True)
y = torch.tensor([10., 20., 30.], requires_grad=True)
z = torch.add(x, y, alpha=2)   # z = x + 2 * y
z.sum().backward()             # 传给 z 的 grad 是 [1, 1, 1]
print(x.grad)                  # [1, 1, 1]：self: grad
print(y.grad)                  # [2, 2, 2]：other: maybe_multiply(grad, alpha)
```

真实文件里这两行的表达式外面还包了一层处理复数的 `handle_r_to_c`，另有一行 `result:` 给前向模式自动微分用，这里略去。

这份声明也是定义的一部分：它定义的不是前向语义，而是 Autograd 应该如何为这个算子建立反向节点。Codegen 据此生成反向函数 `AddBackward0`，它的 `apply()` 里执行的就是上面两个表达式。

### 6. 自定义算子：`torch.library`

以上都是原生算子。原生算子之外，开发者可以通过 `torch.library`（Python）或 `TORCH_LIBRARY`（C++）定义新算子：

```python title='用 torch.library 定义 myops::scale'
import torch

lib = torch.library.Library("myops", "DEF")
lib.define("scale(Tensor x, float alpha) -> Tensor")
```

它与 YAML 声明进入同一个 Operator Table，遵守同一套 Schema 语法。因此“定义层 = YAML”是不完整的说法：YAML 是原生算子的定义入口，`torch.library` 是扩展算子的定义入口，二者定义的算子在运行态没有区别。这是[《C++ 扩展与自定义算子》](/pytorch-cpp-extension-and-custom-operators.html)的起点。
定义完成后，开发者还需要告诉 Dispatcher：在哪个 Key 下，用哪个函数实现这个 Schema。这是下一步：注册。

## 三、开发态（2）：注册实现到 DispatchKey

### 1. DispatchKey：实现被挂在哪个槽位上

开发者注册实现时，需要指定它服务于哪个 **DispatchKey**。DispatchKey 分三类：

| 类别 | 例子 | 开发者视角 |
|---|---|---|
| Backend key（后端 Key） | CPU、CUDA、Meta、XLA、MPS、PrivateUse1 | 为哪种设备 / 后端提供计算数值的实现 |
| Functionality key（功能 Key） | AutogradCPU、AutogradCUDA、ADInplaceOrView、Functionalize、Python、FuncTorchBatched（vmap） | 为一种横切能力提供实现。这类实现不计算数值：做完自己的事（如记录反向节点）后再次分发，像包在后端实现外面的一层，所以下文把它叫作「包装」，例如「Autograd 包装」 |
| Alias key（别名 Key） | CompositeImplicitAutograd、CompositeExplicitAutograd | 不对应表里的某一个槽位，而是一组 Key 的代称。注册到它上面的实现会被填进这一组里每个还空着的槽位，所以写一次、各后端都有 |

Table: DispatchKey 的三类

三个英文名取自 `c10/core/DispatchKey.h` 的注释。大多数原生算子开发者只需关心后端 Key 和别名 Key；Autograd 等功能 Key 上的实现通常由 Codegen 根据 `derivatives.yaml` 自动生成。

### 2. 原生算子的注册：`dispatch` 字段

`native_functions.yaml` 中的 `dispatch` 字段就是注册声明：

```yaml title='dispatch 字段就是注册声明'
dispatch:
  CPU, CUDA: add        # 在 CPU 和 CUDA Key 下，实现函数叫 add
  Meta: add_meta        # 在 Meta Key 下，实现函数叫 add_meta
```

Codegen 读到这一段，会生成类似下面的注册代码（简化）：

```cpp title='Codegen 生成的 TORCH_LIBRARY_IMPL 注册代码（简化）'
TORCH_LIBRARY_IMPL(aten, CPU, m) {
  m.impl("add.Tensor", TORCH_FN(at::native::add));
}
TORCH_LIBRARY_IMPL(aten, CUDA, m) {
  m.impl("add.Tensor", TORCH_FN(at::native::add));
}
```

这些代码在库加载时执行，把函数指针填入 Operator Table 中 `add.Tensor` 这一行的对应 Key 槽位。

### 3. 自定义算子的注册：`TORCH_LIBRARY_IMPL`

自定义算子开发者手写同样的注册代码：

```cpp title='手写自定义算子的 TORCH_LIBRARY_IMPL'
TORCH_LIBRARY_IMPL(myops, CPU, m) {
  m.impl("scale", scale_cpu);
}
TORCH_LIBRARY_IMPL(myops, CUDA, m) {
  m.impl("scale", scale_cuda);
}
```

或在 Python 中：

```python title='Python 侧的 lib.impl'
lib.impl("scale", scale_cpu, "CPU")
lib.impl("scale", scale_cuda, "CUDA")
```

原生算子和自定义算子填的是同一张 Operator Table，只是前者的注册代码由 Codegen 生成，后者手写。

> [!NOTE] Java 经验参照：SPI 与 ServiceLoader
> Java SPI 也是「接口 + 运行时发现实现」：提供者在 `META-INF/services` 或模块声明里登记，`ServiceLoader` 迭代时加载。两处不同：PyTorch 的登记不靠配置文件，而靠 `TORCH_LIBRARY_IMPL` 展开出的静态对象在共享库加载时执行，库没被加载，它的实现就不在表里；SPI 的调用方通常启动时选定一个实现后一直用它，Operator Table 则保留每个 Key 的实现，每次算子调用按当次的 DispatchKeySet 重新选（第七章）。

### 4. Operator Table 长什么样

注册完成后，Operator Table 在逻辑上是一张二维表：**一个算子一行，一个 DispatchKey 一列**，格子里是这个算子在这个 Key 下的实现。取其中两行、五列：

| 算子 | CPU | CUDA | Meta | ADInplaceOrView | AutogradCUDA |
|---|---|---|---|---|---|
| `add.Tensor` | `at::native::add` | `at::native::add` | `at::native::add_meta` | fallthrough（跳过） | Codegen 生成的 Autograd 包装：记录 `AddBackward0` 后再次分发 |
| `myops::scale` | `scale_cpu` | `scale_cuda` | 空 | fallthrough（跳过） | 全局的 Autograd fallback |

Table: Operator Table 的逻辑视图：一个算子一行，一个 DispatchKey 一列

运行态的 Dispatcher 做的事，就是先找到算子所在的那一行，再拿着 DispatchKeySet 按优先级在这一行里取一个格子。fallthrough 表示「这个 Key 对这个算子没有事要做」，第七章的[「合并 DispatchKeySet」](#2-合并-dispatchkeyset)一节解释它怎样被跳过。

上面是**逻辑视图**。在内存里，「行」和「列」是两种不同的数据结构：

1. **找行用哈希表。** Dispatcher 单例里有一张 `operatorLookupTable_`，键是算子名，值是一个 `OperatorHandle`。每个算子（含 overload）有一个 `OperatorEntry`，`OperatorHandle` 是指向它的句柄，本身不含数据，可以随意拷贝和缓存。入口函数 `at::add` 手里拿的、交给 Dispatcher 的就是这个句柄。
2. **找列用定长数组。** 每个 `OperatorEntry` 里有一个 `dispatchTable_` 数组，长度固定为 `num_runtime_entries`，每个 DispatchKey 对应一个固定的下标，槽位里是一个 `KernelFunction`（对实现函数指针的封装）。

![Operator Table 的物理结构：Dispatcher 里一张按算子名查的哈希表，每个 OperatorEntry 里一个按 DispatchKey 下标的定长数组](/img/in-post/pytorch-dispatcher-operator-table-layout.svg)

**两步查找的开销**：

1. 按算子名查哈希表这一步，`at::add` 只在第一次被调用时做一次，查到的 `OperatorHandle` 缓存在一个静态变量里。
2. 之后每次调用只做第二步：顺着 `OperatorHandle` 找到 `OperatorEntry`，从 DispatchKeySet 算出最高优先级 Key 的下标，读 `dispatchTable_[下标]`。这是一次位运算加一次数组访问。

对应到源码（`aten/src/ATen/core/dispatch/OperatorEntry.h`，节选）：

```cpp title='OperatorEntry::lookup：按下标 O(1) 查 dispatchTable_'
class OperatorEntry {
  // ...
  const KernelFunction& lookup(DispatchKeySet ks) const {
    const auto idx = ks.getDispatchTableIndexForDispatchKeySet();   // 取最高优先级 key 对应的下标
    if (C10_UNLIKELY(idx == -1)) reportError(ks.highestPriorityTypeId());
    const auto& kernel = dispatchTable_[idx];                          // O(1) 数组下标，不是哈希查找
    // ...
    return kernel;
  }
 private:
  OperatorName name_;                                                  // "aten::add" + overload "Tensor"
  std::optional<AnnotatedSchema> schema_;                              // 第二章的 Schema
  std::array<KernelFunction, c10::num_runtime_entries> dispatchTable_; // 运行态查表：每个 DispatchKey 一个槽
  DispatchKeyExtractor dispatchKeyExtractor_;                          // 知道从哪几个参数里取 DispatchKeySet
  ska::flat_hash_map<DispatchKey, std::list<AnnotatedKernel>> kernels_; // 开发态账本：谁在哪个 Key 下注册了什么
};
```

`OperatorEntry` 里有两份登记：

- **`kernels_` 是开发态的账本。** 它是一张哈希表，键是 DispatchKey，值是一个实现列表。`TORCH_LIBRARY_IMPL` 每注册一个实现，就往对应 Key 的列表头部插一条，所以后注册的覆盖先注册的，反注册时又能恢复成前一个。
- **`dispatchTable_` 是运行态的快表。** 每次 `kernels_` 变化后由 `updateDispatchTable_` 重算：给每个槽位选定该用的那一个实现，依次看这个 Key 自己注册的、别名 Key（如 `CompositeImplicitAutograd`）展开过来的、fallback。

运行时 `lookup` 只读 `dispatchTable_`。前面逻辑视图里 `add.Tensor` 那一行，就是它的 `dispatchTable_` 里几个槽位的内容。

### 5. 没有注册会怎样

如果某个 Key 下没有注册实现，运行时会报类似的错误：

```text title='Key 下没有实现时的 NotImplementedError'
NotImplementedError: Could not run 'myops::scale' with arguments from the 'CUDA' backend.
```

或者落到该 Key 的 fallback（例如某些后端配置的 CPU fallback）。这是自定义算子和新后端适配中最常见的一类错误，根因在开发态的注册，而不在运行态的调用。

## 四、开发态（3）：编写实现

### 1. 实现入口：被注册的那个函数

Operator Table 里填的函数，就是实现层的入口。它有三种来源：

| 来源 | 位置 | 说明 |
|---|---|---|
| Native Function | `aten/src/ATen/native/` 下的 `at::native::*` | 原生算子的实现主体 |
| Structured Kernel | 同上，但拆成 `meta` + `impl` 两个函数 | 原生算子的一种组织方式，`meta` 推断输出并分配，`impl` 计算；Codegen 拼接二者 |
| 自定义算子函数 | 用户代码 | `TORCH_LIBRARY_IMPL` 注册的任意 C++/Python 函数 |

Table: 实现入口函数的三种来源

“Native Functions”有两重身份：**声明**在 `native_functions.yaml`（第二章，定义），**函数主体**在 `aten/src/ATen/native/`（本章，实现）。二者由第三章的注册代码连接。

下面是前两种来源在 v2.10.0 里的真实代码。

**1、Native Function：`dot` 是一个手写的完整函数。** `native_functions.yaml` 里 `dot` 的 `dispatch` 写着 `CPU: dot`，对应的函数就是 `at::native::dot`，参数和返回值与 Schema `dot(Tensor self, Tensor tensor) -> Tensor` 一一对应：

```cpp title='aten/src/ATen/native/Blas.cpp 里的 at::native::dot（节选，省略复数与 MKLDNN 分支）'
namespace at::native {

Tensor dot(const Tensor& self, const Tensor& other) {
  dot_check(self, other);
  return AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2(
      at::ScalarType::BFloat16, at::ScalarType::Half,
      self.scalar_type(), "dot", [&] {
        Tensor result = at::empty({}, self.options());
        result.fill_(dot_impl<scalar_t>(
            self.numel(),
            self.const_data_ptr<scalar_t>(), self.stride(0),
            other.const_data_ptr<scalar_t>(), other.stride(0)));
        return result;
      });
}

}  // namespace at::native
```

**说明**：

1. `dot_check` 校验两个输入都是一维、长度相同、dtype 相同。
2. `AT_DISPATCH_…` 宏按 `self` 的 dtype 展开成一个 `switch`，每个分支里把 `scalar_t` 定义成对应的 C++ 类型（`float`、`double` 等），再执行后面的 lambda。
3. `at::empty({}, self.options())` 分配一个 0 维的输出 Tensor，dtype 和 device 跟 `self` 相同。
4. `dot_impl<scalar_t>` 拿两个输入的数据指针和 stride 算内积（有 BLAS 时调 BLAS），结果写进输出。

**2、Structured Kernel：`add` 的实现拆成两块，循环由 Codegen 生成。** 真实文件里，`add.Tensor` 的声明没有在 `dispatch` 下写 CPU / CUDA，而是把实现委托给 `add.out` 那一条：

```yaml title='native_functions.yaml 里 add.Tensor 与 add.out 的真实声明（节选，省略稀疏等后端的 dispatch）'
- func: add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  structured_delegate: add.out
  variants: function, method

- func: add.out(Tensor self, Tensor other, *, Scalar alpha=1, Tensor(a!) out) -> Tensor(a!)
  structured: True
  structured_inherits: TensorIteratorBase
  ufunc_inner_loop:
    Generic: add (AllAndComplex, BFloat16, Half, ComplexHalf)
    ScalarOnly: add (Bool)
```

`structured: True` 表示实现拆成 meta 和 impl 两个函数，`ufunc_inner_loop` 表示 impl 的循环由 Codegen 按一个标量函数生成。开发者手写的只有下面两小段：

```cpp title='add 手写的两块：meta 函数与单个元素的计算（节选）'
// aten/src/ATen/native/BinaryOps.cpp：meta 函数
TORCH_META_FUNC2(add, Tensor) (
  const Tensor& self, const Tensor& other, const Scalar& alpha
) {
  build_borrowing_binary_op(maybe_get_output(), self, other);
  native::alpha_check(dtype(), alpha);
}

// aten/src/ATen/native/ufunc/add.h：一个元素怎么算
template <typename T>
T add(T self, T other, T alpha) {
  return self + alpha * other;
}
```

- **meta 函数**不碰数据。`build_borrowing_binary_op` 按两个输入的 shape、dtype 算出广播后的输出 shape 和提升后的 dtype，并把遍历方案配置好（[下文的 TensorIterator](#3-tensoriterator为什么把它单独抽出来)）。
- **`ufunc::add`** 只描述一个元素的计算。Codegen 读到 `add.out` 声明里的 `ufunc_inner_loop` 字段，为 CPU 和 CUDA 各生成一个 impl 函数：在 meta 函数配置好的遍历方案上，对每个元素调一次 `ufunc::add`。
- 注册时，CPU / CUDA 槽位填的是「meta + impl」拼成的函数，Meta 槽位填的是只跑 meta 的函数。本文用 `at::native::add` 和 `add_meta` 这两个示意名指代它们，源码里搜不到这两个名字；表的结构、注册和分发的过程与真实情况相同。

### 2. 实现函数的五种写法

这里的「写法」不是算子的分类，而是**被注册的那个函数，函数体是怎么写的**。上一节的 `dot` 是自己取数据指针直接算，`add` 是把遍历交给 TensorIterator，这就是两种不同的写法。同一个算子在不同 Key 下的函数也可以用不同的写法：`add.Tensor` 在 CPU / CUDA 槽位上的函数走 TensorIterator，在 Meta 槽位上的函数只推断元数据。

常见的写法有五种：

| 写法 | 内部做什么 | 典型算子 | 是否启动硬件 Kernel |
|---|---|---|---|
| TensorIterator | 构造 TensorIterator 处理广播 / dtype 提升 / stride 遍历 / 并行划分，再调用逐元素 Kernel | `add`、`mul`、`exp`、`sum` | 是 |
| 直接 Kernel | 自己写 launch 逻辑 | `_softmax`（`softmax` 最后落到它）、多数自定义 CUDA 算子 | 是 |
| 厂商库 | 调用 cuBLAS / cuDNN / MKL / oneDNN | `mm`（cuBLAS）、`cudnn_convolution`（cuDNN） | 是，但 Kernel 在库内部 |
| Composite | 调用其他 `at::` 算子组合出语义，**重新进入 Dispatcher** | `softmax`、`matmul`（`CompositeImplicitAutograd`）<br/>`embedding`（`CompositeExplicitAutograd`） | 本层不直接启动 |
| Meta | 只推断输出 shape / dtype / stride | 所有算子的 Meta 实现 | 否 |

Table: 实现函数的五种写法

选哪一种写法，基本由这个函数要完成的计算形态决定：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：实现函数的五种写法：按计算形态在 Meta、Composite、厂商库、TensorIterator、直接 Kernel 之间选
flowchart TB
    Q0["一个实现函数的函数体该怎么写？"] --> Q1{"只需要推断 shape / dtype，<br/>不算数值？"}
    Q1 -->|"是"| META["<b>Meta</b><br/>只构造输出元数据，不 launch Kernel"]
    Q1 -->|"否"| Q2{"能用已有 at:: 算子<br/>组合出语义？"}
    Q2 -->|"是"| COMP["<b>Composite</b><br/>• 注册到 CompositeImplicit / ExplicitAutograd<br/>• 子算子重新进入 Dispatcher"]
    Q2 -->|"否"| Q3{"矩阵乘 / 卷积等<br/>有成熟厂商库？"}
    Q3 -->|"是"| LIB["<b>厂商库</b><br/>• cuBLAS<br/>• cuDNN<br/>• MKL<br/>• oneDNN"]
    Q3 -->|"否"| Q4{"逐元素 / 广播 / 归约<br/>这类规则遍历？"}
    Q4 -->|"是"| TI["<b>TensorIterator</b><br/>Kernel 只写 a + alpha * b"]
    Q4 -->|"否，需要专用并行结构"| DK["<b>直接 Kernel</b><br/>自己写 launch 与索引逻辑"]
    classDef nokernel fill:#eeeeee,stroke:#888888;
    classDef kernel fill:#e3f2fd,stroke:#1565c0;
    classDef reenter fill:#fff3e0,stroke:#ef6c00;
    class META nokernel;
    class TI,DK,LIB kernel;
    class COMP reenter;
```

此外还有外部后端（XLA、Lazy Tensor）把调用记录到自己的图中延迟执行，这属于后端运行时的设计，本文不展开。

### 3. TensorIterator：为什么把它单独抽出来

大量逐元素和归约算子具有相同骨架：读输入 → 广播对齐 → dtype 提升 → 按 stride 计算地址 → 逐元素计算 → 写输出。如果每个算子都重新实现这些，代码会大量重复，且难以保证行为一致。

TensorIterator 把“如何遍历多维 Tensor”抽象出来，让逐元素 Kernel 只需表达“对一个元素（或一段向量）做什么”。对 `add` 而言，开发者写的 CPU/CUDA Kernel 概念上只需要表达 `a + alpha * b`，遍历、广播、并行都由 TensorIterator 处理。

它消费的正是[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)讨论的 Tensor 元数据：

1. shape / stride / storage_offset / dtype
2. TensorIterator 构造迭代空间，检测连续布局，划分并行块
3. 逐元素 Kernel 处理每个块

它不是所有算子的必经之路：矩阵乘法走厂商库，卷积有专用实现，Attention 用融合 Kernel（[第 6 节](#6-composite用组合代替重写)）。

一次调用里遍历方案怎样定出来、Kernel 怎样启动，见[第八章](#八运行态3执行)。

### 4. 直接 Kernel：`_softmax` 在 CUDA 上

softmax 的每个输出都依赖整行的最大值和指数和，不是「每个元素独立算」，套不进 TensorIterator。它在 CUDA 上的实现自己决定怎样划分线程、launch 哪个 Kernel。

```python title='对一个 (4, 50257) 的 logits 做 softmax'
x = torch.randn(4, 50257, device="cuda", requires_grad=True)   # 4 行，每行一个词表大小的 logits
p = torch.softmax(x, dim=-1)
```

`torch.softmax` 先经过一层 Composite 实现（[第 6 节](#6-composite用组合代替重写)），最后落到 `_softmax` 这个算子。`_softmax.out` 在 CUDA 槽位上登记的实现是 `softmax_cuda_out`，它把工作交给同一个文件里的 `host_softmax`：

```cpp title='aten/src/ATen/native/cuda/SoftMax.cu 里的 host_softmax（节选并折行，只留 dim 是最后一维的一条分支）'
Tensor host_softmax(const Tensor & input_, const int64_t dim_,
                    const bool half_to_float, const Tensor& output){
  // !ref sm-contig
  auto input = input_.contiguous();
  int64_t dim = maybe_wrap_dim(dim_, input.dim());
  int64_t outer_size = 1;
  int64_t dim_size = input.size(dim);
  // ...
    int64_t inner_size = 1;
    // !ref sm-stream
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    // !ref sm-sizes +3
    for (int64_t i = 0; i < dim; ++i)
      outer_size *= input.size(i);
    for (int64_t i = dim + 1; i < input.dim(); ++i)
      inner_size *= input.size(i);
    if (inner_size == 1) {
      // !ref sm-grid
      dim3 grid(outer_size);
      // ...
          auto output_ptr = output.mutable_data_ptr<scalar_t>();
          auto input_ptr = input.const_data_ptr<scalar_t>();
          // ...
              // !ref sm-block
              dim3 block = SoftMaxForward_getBlockSize(dim_size);
              size_t smem_reduction_sz =
                  block.x / at::cuda::warp_size() * sizeof(accscalar_t);
              // ...
                // !ref sm-launch +2
                cunn_SoftMaxForward<ILP, scalar_t, accscalar_t, scalar_t, Epilogue>
                  <<<grid, block, smem_reduction_sz, stream>>>(
                      output_ptr, input_ptr, dim_size);
```

**说明**：

- [`contiguous()`](#sm-contig)：输入先转成连续布局。后面的 Kernel 用「行号 × 每行元素数」直接算指针，不处理 stride；TensorIterator 的写法不需要这一步。
- [`stream`](#sm-stream)：取当前线程的 CUDA Stream，Kernel 排进这个 Stream。
- [`outer_size` / `inner_size`](#sm-sizes)：把 shape 按 `dim` 拆成三段——`dim` 之前各维的乘积、`dim` 这一维、`dim` 之后各维的乘积。例子里 shape 是 (4, 50257)、`dim` 是最后一维，所以 `outer_size` = 4，`dim_size` = 50257，`inner_size` = 1。
- [`grid`](#sm-grid)：一行一个 block。例子里 grid 有 4 个 block。
- [`block`](#sm-block)：每个 block 开多少线程，由 `SoftMaxForward_getBlockSize` 按 `dim_size` 决定（warp 大小的整数倍，不超过上限）。
- [`<<<…>>>`](#sm-launch)：CUDA 的 Kernel launch。尖括号里依次是 grid、block、每个 block 的共享内存字节数、Stream。

`host_softmax` 里这样的 launch 有十几处：`dim_size` 很小时走 `dispatch_softmax_forward`，行能放进共享内存时用 `cunn_SoftMaxForwardSmem`，`dim` 不是最后一维（`inner_size` 不为 1）时用 `cunn_SpatialSoftMaxForward`。它们算的是同一件事，上面留的是最一般的一个。Kernel 本身也在这个文件里：

```cpp title='aten/src/ATen/native/cuda/SoftMax.cu 里的 Kernel cunn_SoftMaxForward（节选并折行）'
__global__ void
cunn_SoftMaxForward(outscalar_t *output, const scalar_t *input, int classes)
{
  extern __shared__ unsigned char smem[];
  auto sdata = reinterpret_cast<accscalar_t*>(smem);

  // !ref smk-row +1
  input += static_cast<int64_t>(blockIdx.x) * classes;
  output += static_cast<int64_t>(blockIdx.x) * classes;
  // ...
  // !ref smk-max +4
  accscalar_t threadMax = ilpReduce<MaxFloat, ILP, scalar_t, accscalar_t>(
    shift, input, classes, MaxFloat<scalar_t, accscalar_t>(),
    -at::numeric_limits<accscalar_t>::max());
  accscalar_t max_k = blockReduceWarp<Max, accscalar_t>(sdata, threadMax,
    Max<accscalar_t>(), -at::numeric_limits<accscalar_t>::max());

  // !ref smk-sum +4
  accscalar_t threadExp = ilpReduce<SumExpFloat, ILP, scalar_t, accscalar_t>(
    shift, input, classes, SumExpFloat<scalar_t, accscalar_t>(max_k),
    static_cast<accscalar_t>(0));
  accscalar_t sumAll = blockReduceWarp<Add, accscalar_t>(sdata, threadExp,
    Add<accscalar_t>(), static_cast<accscalar_t>(0));

  // !ref smk-write
  Epilogue<scalar_t, accscalar_t, outscalar_t> epilogue(max_k, sumAll);
  // ...写出结果
}
```

**说明**：

- [定位到自己那一行](#smk-row)：`blockIdx.x` 是 block 的编号，第 `blockIdx.x` 个 block 处理第 `blockIdx.x` 行，`classes` 就是 `dim_size`。
- [求这一行的最大值](#smk-max)：`ilpReduce` 让每个线程扫这一行里分给自己的那部分元素，得到线程内的最大值；`blockReduceWarp` 再把 block 内所有线程的结果归约成一个值 `max_k`。
- [求指数和](#smk-sum)：同样两步，每个元素以 `max_k` 为基准取指数后求和，得到 `sumAll`。
- [写出结果](#smk-write)：`Epilogue` 拿着 `max_k` 和 `sumAll`，把每个元素的 softmax 值写进 `output`。

![host_softmax 的并行划分：输入的每一行对应 grid 里的一个 block，block 内的线程轮流分摊这一行的元素，两次归约后写出](/img/in-post/pytorch-dispatcher-softmax-grid-blocks.svg)

**说明**：

- **一行一个 block**：输入和输出都是连续内存，第 r 个 block 用 `blockIdx.x` 算出自己那一行的起点，只读写这一行，block 之间互不相干。
- **block 内按步长分摊**：线程 t 从第 t 个元素开始，每次跳过 `blockDim.x` 个，所以一行的元素被 B 个线程轮流分走。写出结果的循环就是 `for (offset = threadIdx.x; offset < classes; offset += blockDim.x)`；两次归约用的 `ilpReduce` 分法相同，只是每次读相邻的 ILP 个元素。
- **归约发生在 block 内**：每个线程先在寄存器里攒出自己的 `threadMax` / `threadExp`，`blockReduceWarp` 借 block 的共享内存 `sdata` 把 B 个值合成一个。launch 时传的 `smem_reduction_sz` 就是给这一步用的。

和 TensorIterator 写法对比：

| 对比项 | TensorIterator（`add`） | 直接 Kernel（`_softmax`） |
|---|---|---|
| 谁决定遍历和并行划分 | TensorIterator | 实现函数自己：一行一个 block |
| 输入的内存布局 | 任意 stride，直接遍历 | 先 `contiguous()`，Kernel 按连续内存算指针 |
| Kernel 里写什么 | 一个元素怎么算 | 一个 block 的线程怎样协作算完一行：两次归约加一次写出 |
| launch 写在哪里 | Codegen 生成的循环模板里 | 实现函数里手写的 `<<<…>>>` |

Table: TensorIterator 写法与直接 Kernel 写法的差别

### 5. 厂商库：`mm` 调用 cuBLAS

```python title='两个 CUDA 矩阵相乘'
a = torch.randn(512, 256, device="cuda")
b = torch.randn(256, 128, device="cuda")
c = torch.mm(a, b)
```

`mm.out` 在 CUDA 槽位上登记的实现是 `mm_out_cuda`（`aten/src/ATen/native/cuda/Blas.cpp`）。这个实现里没有任何 Kernel，PyTorch 一侧做的全是准备参数：

1. `mm_out_cuda` 只有一行，转给 `addmm_out_cuda_impl(result, result, self, mat2, 0, 1)`：`mm` 被当成 `beta` = 0、`alpha` = 1 的 `addmm`（`beta × self + alpha × mat1 × mat2`）。
2. `addmm_out_cuda_impl` 检查两个输入都是二维、dtype 相同、所有 Tensor 在同一块 GPU 上（`checkAllSameGPU`），并把输出调整成 `(512, 128)`。
3. 构造 `cublasCommonArgs args(mat1, mat2, result)`（`cuBlasCommonArgs.h`），算出 cuBLAS 需要的全部参数：
   - cuBLAS 按列主序解释内存，PyTorch 的 Tensor 默认是行主序。这里用 (A × B)ᵀ = Bᵀ × Aᵀ 把两个矩阵交换顺序、各打上转置标记，让 cuBLAS 直接读原来的内存，写出的结果按行主序读正好是 A × B。
   - `transa` / `transb`：两个矩阵的转置标记，由各自的 stride 推出。
   - `m`、`n`、`k`：三个维度。
   - `lda`、`ldb`、`result_ld`：leading dimension，取自 Tensor 的 stride。
   - 布局既不是行连续也不是列连续的输入，先 `clone` 成连续的再传。
4. 条件满足时走 cuBLASLt 的接口（`launchGemmAndBiasCublasLt`），否则走 `launchGemmCublas`：

```cpp title='从 PyTorch 到 cuBLAS 的最后两层（aten/src/ATen/native/cuda/Blas.cpp、aten/src/ATen/cuda/CUDABlas.cpp，节选）'
// Blas.cpp
bool launchGemmCublas(cublasCommonArgs& args, const Scalar& alpha, const Scalar& beta) {
  at::cuda::blas::gemm<scalar_t, res_scalar_t>(
    args.transa,
    args.transb,
    args.m,
    args.n,
    args.k,
    alpha.to<at::opmath_type<scalar_t>>(),
    args.mata->const_data_ptr<scalar_t>(),
    args.lda,
    args.matb->const_data_ptr<scalar_t>(),
    args.ldb,
    beta.to<at::opmath_type<scalar_t>>(),
    args.result->data_ptr<res_scalar_t>(),
    args.result_ld
  );
  return true; // success!
}

// CUDABlas.cpp：float 的特化
void gemm_internal_cublas<float>(CUDABLAS_GEMM_ARGTYPES(float)) {
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  cublasOperation_t opa = _cublasOpFromChar(transa);
  cublasOperation_t opb = _cublasOpFromChar(transb);
  _cublasAdjustLdLevel3(transa, transb, m, n, k, &lda, &ldb, &ldc);
  GEMM_CHECK_ARGVALUES(float);
  // !ref mm-sgemm +1
  TORCH_CUDABLAS_CHECK(cublasSgemm(
      handle, opa, opb, m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc));
}
```

PyTorch 的源码到 [`cublasSgemm`](#mm-sgemm) 为止。矩阵乘的 Kernel 在 `libcublas` 里，由库自己 launch，PyTorch 源码里搜不到。例子里三个 Tensor 都是连续布局，传给它的 `a`、`b`、`c` 就是它们的数据指针，没有经过拷贝。

`x @ w` 和 `torch.matmul` 最后也到这里：`matmul` 是 Composite 实现，两个输入都是二维时它调的就是 `tensor1.mm(tensor2)`（`aten/src/ATen/native/LinearAlgebra.cpp` 的 `_matmul_impl`）。

### 6. Composite：用组合代替重写

Composite 实现用已有算子表达新算子的语义。它的收益是所有后端自动获得支持、Autograd 自动可用（因为子算子都可导）；代价是额外的中间 Tensor、更多 Kernel launch、编译器融合机会变化。

[第 4 节](#4-直接-kernel_softmax-在-cuda-上)的 `torch.softmax(x, dim=-1)` 对应的算子是 `softmax.int`。它在 `native_functions.yaml` 里没有写 `dispatch`，这种情况下实现被注册到别名 Key `CompositeImplicitAutograd`。实现本身不碰数据：

```cpp title='aten/src/ATen/native/SoftMax.cpp 里 softmax 的 Composite 实现（长行已折行）'
Tensor softmax(const Tensor& input_, const int64_t dim_,
               std::optional<ScalarType> dtype) {
  auto result = [&]() {
    NoNamesGuard guard;
    if (input_.is_cuda() && input_.scalar_type() == ScalarType::Half
        && dtype == ScalarType::Float){
        return at::_softmax(input_, dim_, true);
    } else {
        Tensor converted = dtype.has_value() ? input_.toType(dtype.value()) : input_;
        // !ref cs-call
        return at::_softmax(converted, dim_, false);
    }
  }();
  namedinference::propagate_names(result, input_);
  return result;
}
```

它做的事是：调用者指定了 `dtype` 就先转换，然后[调 `at::_softmax`](#cs-call)。`at::_softmax` 和 `at::add` 一样是入口函数，所以这里又进了一次 Dispatcher。Composite 实现调用子算子，**每个子算子都是一次完整的 `at::xxx → Dispatcher → 实现` 流程**；这一次 `torch.softmax` 在运行时怎样三次进入 Dispatcher，见[第八章「其他写法在运行时的差别」](#5-其他写法在运行时的差别)。

`CompositeExplicitAutograd` 是另一个别名 Key，区别是只填后端 Key，不填 Autograd Key。`embedding` 用的是它：实现是 `weight.index_select(0, indices.reshape(-1))` 再 `view` 成输出形状（`aten/src/ATen/native/Embedding.cpp`），子算子同样重入 Dispatcher；因为 Autograd Key 没有被填，`derivatives.yaml` 里要给 `embedding` 自己写一条反向公式。

与 Composite 方向相反的写法是**融合（fused）Kernel**：把原本要拆成几个子算子的计算写进一个 Kernel，子算子之间的中间结果不再落成 Tensor，执行时也不再逐个经过 Dispatcher。它属于前面五种写法里的直接 Kernel 或厂商库，只是这个 Kernel 覆盖了几个算子的工作量。

`scaled_dot_product_attention` 两种写法都有（`aten/src/ATen/native/transformers/attention.cpp`）：

| 写法 | 函数 | 怎么算 | 中间 Tensor |
|---|---|---|---|
| Composite | `_scaled_dot_product_attention_math` | 依次调用 `matmul`、`softmax`、`dropout`、`matmul` 等子算子，每个都重新进入 Dispatcher | 有，包括 L × L 的注意力矩阵 |
| 融合 Kernel | `_scaled_dot_product_flash_attention`（CUDA） | 一个 Kernel 内分块完成乘、softmax、再乘 | 没有 L × L 的注意力矩阵 |

Table: scaled_dot_product_attention 的 Composite 写法与融合 Kernel 写法

入口函数先调 `_fused_sdp_choice` 判断当前输入能不能走融合 Kernel，不能就退回 Composite 写法。

一个算子可以同时有 Composite 实现和某些后端的专用实现：CUDA 下走专用 Kernel，其他后端走 Composite。这正是 Operator Table 按 Key 分槽位的价值。

### 7. Meta 实现：为什么也要写

Meta 实现不计算数值，只推断输出元数据。它服务于大模型结构分析、shape 传播检查、编译器图捕获和内存规划。因此每个算子最好都有 Meta 实现（Structured Kernel 的 `meta` 函数天然提供了这一点）；如果 Meta 实现与真实实现的 shape 规则不一致，编译器就会在后续阶段失败。

到这里，开发者的三步——定义、注册、实现——已经完整。把三步粘在一起的样板代码从哪里来？这是横向机制 Codegen。

## 五、开发态横向机制：Codegen

### 1. 为什么需要代码生成？

PyTorch 有上千个算子、每个语义有多种形式、多个后端。如果 Python Binding、C++ API、注册代码、Autograd 反向函数全部手写，会产生大量重复、Schema 与实现漂移、新增一种形式时遗漏注册等问题。

### 2. Codegen 读什么、生成什么

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：原生算子的 Codegen：蓝色是开发者手写的，橙色是 torchgen 生成的
flowchart LR
    Y1["<b>native_functions.yaml</b><br/>手写"] --> CG["<b>Codegen</b><br/>torchgen"]
    Y2["<b>derivatives.yaml</b><br/>手写"] --> CG
    CG --> PB["<b>Python Binding</b><br/>torch.add / Tensor.add"]
    CG --> API["<b>ATen C++ API</b><br/>at::add"]
    CG --> REG["<b>Dispatcher 注册代码</b><br/>TORCH_LIBRARY_IMPL"]
    CG --> AG["<b>Autograd 包装与反向函数</b><br/>AddBackward0"]
    CG --> SK["<b>Structured Kernel 胶水</b><br/>meta + impl 拼接"]
    REG -.填入.-> OT[("Operator Table")]
    REG -.指向.-> IMPL["<b>实现函数主体</b><br/>手写，在 aten/src/ATen/native/"]
    classDef hand fill:#e3f2fd,stroke:#1565c0;
    classDef gen fill:#fff3e0,stroke:#ef6c00;
    class Y1,Y2,IMPL hand;
    class PB,API,REG,AG,SK gen;
```

图里蓝色的三个方框是开发者手写的，分两处：**定义层的 YAML**（两个文件）和**实现层的函数主体**。函数主体怎么写，见[第四章「实现入口」](#1-实现入口被注册的那个函数)里 `dot` 和 `add` 的代码。橙色的五个方框是把它们粘合起来的代码，全部由 Codegen 生成。

这张图只画了原生算子。自定义算子不经过 torchgen，对应的几样东西来源如下：

| 原生算子里由 Codegen 生成的 | 自定义算子怎么得到 |
|---|---|
| 注册代码 | 开发者手写 `TORCH_LIBRARY_IMPL` / `lib.impl`（[第三章](#3-自定义算子的注册torch_library_impl)） |
| Python 入口 | 不用生成：`torch.ops.myops.scale` 在第一次访问时按算子名从 Operator Table 里查出来 |
| C++ 入口 `at::xxx` | 没有；C++ 里按名字向 Dispatcher 取 `OperatorHandle` 再调用 |
| Autograd 包装与反向函数 | 开发者自己提供反向（[《C++ 扩展与自定义算子》](/pytorch-cpp-extension-and-custom-operators.html)） |

Table: 自定义算子没有 Codegen 时，各部分从哪里来

### 3. Codegen 的产物分别属于哪一步

| 产物 | 服务于 |
|---|---|
| Python Binding、`at::add` | 运行态的**入口**（第六章） |
| 注册代码 | 开发态的**注册**，填 Operator Table（第三章） |
| Autograd 包装与反向函数 | 注册到 Autograd Key 的包装（第七章） |
| Structured Kernel 胶水 | 开发态的**实现**组织（第四章） |

Table: Codegen 产物分别服务于哪一步

这就是“横向”的含义：Codegen 不属于任何一步，但为每一步生成代码。

### 4. 代码生成的工程边界

Codegen 减少了重复，但增加了源码阅读成本：调用栈中很多函数不是手写的；错误可能发生在声明、生成器和实现之间的任何一环；生成结果不应作为稳定 API 依赖。

阅读源码的原则：**先找 YAML 声明，再找 `dispatch` 字段指向的实现函数**，中间的生成代码只在需要时展开。

以上是开发态。接下来切换视角：用户调用 `torch.add(x, y)` 时，运行时发生了什么。

## 六、运行态（1）：入口

### 1. 三种 Python 写法，同一个算子

```python title='三种 Python 写法，同一个算子'
z = torch.add(x, y)   # 函数
z = x.add(y)          # 方法
z = x + y             # 运算符 → Tensor.__add__ → 内部调用 add
```

三者在用户层语义相同，最终进入同一个 `add.Tensor` Schema。`variants: function, method` 决定了前两种入口是否被生成。

### 2. Python Binding

Python Binding 负责参数解析：生成的绑定函数用 `PythonArgParser` 把实参与这个名字下各个 overload 的签名逐个比对，选中一个（`add.Tensor` 还是 `add.Scalar`），把 Python 对象转换为 C++ 的 Tensor handle 和 Scalar，并填上默认参数；都对不上就在这里抛 `TypeError`。它不复制 Tensor 数据，只传递引用。

参数的个数和类型只在这一步检查。之后的 `at::add` 是有固定签名的 C++ 函数，Dispatcher 不再校验参数。

### 3. ATen C++ API：`at::add`

Binding 之后进入 Codegen 生成的 C++ 函数：

```cpp title='Codegen 生成的 C++ 入口 at::add'
at::Tensor z = at::add(x, y);
```

`at::add` 是统一的 C++ 入口：Python Binding 调用它，C++ 用户也直接调用它。它内部做的事只有一件：**拿着 `add.Tensor` 的 `OperatorHandle` 和参数进入 Dispatcher**。

因此 `at::add` 不是实现。被注册进 Operator Table 的 `at::native::add` 才是实现（它是本文的示意名，对应的真实代码见[第四章「实现入口」](#1-实现入口被注册的那个函数)）。前者是入口，位于 Dispatcher 之前；后者是被注册的函数，位于 Dispatcher 之后。名字相近，位置相反。

调用顺序是 `at::add(x, y)`（入口：调用 Dispatcher）→ Dispatcher → `at::native::add(x, y)`（实现：被 Dispatcher 调用）。

## 七、运行态（2）：分发

`at::add` 调用的 `Dispatcher::call`（`aten/src/ATen/core/dispatch/Dispatcher.h`）只做三件事：

1. 算出本次调用的 **DispatchKeySet**；
2. 取其中优先级最高的 Key，在 `add.Tensor` 的 `dispatchTable_` 里读出对应的 `KernelFunction`；
3. 调用它。

本章用同一次调用做例子：

```python title='本章的例子：两个 CUDA Tensor 相加，x 需要梯度'
x = torch.randn(2, 3, device="cuda", requires_grad=True)
y = torch.randn(2, 3, device="cuda")
z = x + y
```

### 1. 输入 Tensor 自带的 KeySet

每个 Tensor 自带一个 KeySet，创建时就定好了。`x` 的 KeySet 是 `{AutocastCUDA, AutogradCUDA, ADInplaceOrView, CUDA}`，四个 Key 都是 Tensor 的构造函数放进去的（`c10/core/TensorImpl.cpp`）：

| Key | 怎么来的 | 作用 |
|---|---|---|
| CUDA | 由 Tensor 的 device（cuda）和布局（dense）决定 | 最后落到哪个后端的实现 |
| AutocastCUDA | 构造函数按后端自动加上（`getAutocastRelatedKeySetFromBackend`），不看有没有开 autocast | 开了 autocast 时，让有 autocast 实现的算子先转换 dtype |
| AutogradCUDA | 构造函数按后端自动加上（`getAutogradRelatedKeySetFromBackend`） | 让调用先经过 Autograd 包装 |
| ADInplaceOrView | 同上，和 AutogradCUDA 一起加 | in-place 算子和 view 算子要做的额外登记：版本号加一、记录 view 关系 |

Table: 一个普通 CUDA Tensor 的 KeySet 里四个 Key 的来源与作用

ADInplaceOrView 里的 AD 是 automatic differentiation（自动微分）的缩写，也就是 Autograd。整个名字的意思是「Autograd 为 in-place 算子或 view 算子做的准备工作」。

可以用 `torch._C._dispatch_keys(x)` 打印一个 Tensor 的 KeySet。

`requires_grad` 不在 KeySet 里：`y` 不需要梯度，但它的 KeySet 和 `x` 完全一样，也带着 AutogradCUDA。上表里后三个 Key 是无条件加的。`requires_grad` 存在 Tensor 的 `AutogradMeta` 里，是 Autograd 包装被调用之后才去读的字段。所以 CPU 上的 `torch.zeros(3)` 的 KeySet 同样是 `{AutocastCPU, AutogradCPU, ADInplaceOrView, CPU}`。

### 2. 合并 DispatchKeySet

Dispatcher 收集所有输入 Tensor 的 DispatchKey，并合并当前线程的全局状态（是否在 tracing、是否有 Python Dispatch 模式、是否在 `inference_mode` 中），得到本次调用的 **DispatchKeySet**。它由四个集合经三步位运算得到（`DispatchKeyExtractor.h` 的 `computeDispatchKeySet`）：

```text title='computeDispatchKeySet 的三步'
本次调用的 DispatchKeySet
    = ((各输入 KeySet 的 OR  |  TLS included)  -  TLS excluded)  &  这个算子的非 fallthrough 掩码
```

- **各输入 KeySet 的 OR**：`x` 和 `y` 的 KeySet 相同，OR 的结果还是那四个 Key。
- **TLS included**：一个线程局部的集合，无条件加进每次调用。默认含 ADInplaceOrView 和 BackendSelect；BackendSelect 是给 `torch.zeros(3, device="cuda")` 这类没有 Tensor 输入的工厂函数按 `device` 参数选后端用的。`torch.func` 的变换、tracing 等进入时往这里加自己的 Key。
- **TLS excluded**：另一个线程局部的集合，从结果里减掉。默认是 Autocast 一族，所以没开 autocast 时输入自带的 AutocastCUDA 不起作用；进入 `torch.autocast` 就是把对应的 Autocast Key 从这个集合里拿出来。

前三项对所有算子一样，最后一项**非 fallthrough 掩码**与算子有关。fallthrough 是一种特殊的登记，表示「这个 Key 对这个算子没有事要做，跳过」。ADInplaceOrView 的实现只对两类算子有内容：in-place 算子（给版本号加一）和 view 算子（记录 view 关系）。`add.Tensor` 两者都不是，它在 ADInplaceOrView 这一格登记的就是 fallthrough，这是 `VariableFallbackKernel.cpp` 为所有算子注册的默认值。

如果每次都先调到一个什么也不做的函数再分发一次，就白走一跳。所以 Dispatcher 为每个算子预先算好一个「非 fallthrough 的 Key」掩码，合并时 AND 一下，这些 Key 就不会被选中。换成 `x.add_(y)`，ADInplaceOrView 上有真正的实现，就不会被掩掉。

整个过程画成图（`inference_mode` 那一支在[第 4 节](#4-功能-key-与再次分发)展开）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 620}}}%%
%% 图：合并 DispatchKeySet：各输入 KeySet 做 OR，叠加 TLS 的 include、减去 exclude，再掩掉 fallthrough Key
flowchart TB
    TX["<b>输入 x</b><br/>• CUDA Tensor，requires_grad=True<br/>• KeySet 有四个 Key，见上一节"]
    TY["<b>输入 y</b><br/>• CUDA Tensor，requires_grad=False<br/>• KeySet 与 x 相同"]
    TLS["<b>线程局部状态 TLS</b><br/>• 普通状态：included 含 ADInplaceOrView 和 BackendSelect<br/>• 默认 excluded 是 Autocast 一族<br/>• inference_mode：excluded 加入 Autograd 一族，included 去掉 ADInplaceOrView<br/>• torch.func / tracing：included 加入相应 Key<br/>• no_grad 不改这里，它只改 GradMode 标志"]
    OR["<b>① OR 合并所有输入的 KeySet</b><br/>#123;AutocastCUDA, AutogradCUDA,<br/>ADInplaceOrView, CUDA#125;"]
    MERGE["<b>② 加上 TLS included，减去 TLS excluded</b><br/>• 普通 / no_grad：#123;AutogradCUDA, ADInplaceOrView, BackendSelect, CUDA#125;<br/>• inference_mode：#123;ADInplaceOrView, BackendSelect, CUDA#125;"]
    MASK["<b>③ 掩掉 add 上的 fallthrough Key</b><br/>• ADInplaceOrView<br/>• BackendSelect"]
    KS["<b>本次调用的 DispatchKeySet</b><br/>• 普通 / no_grad：#123;AutogradCUDA, CUDA#125;<br/>• inference_mode：#123;CUDA#125;"]
    TOP["<b>取最高优先级 Key</b><br/>• 普通 / no_grad：AutogradCUDA<br/>• inference_mode：CUDA"]
    TX --> OR
    TY --> OR
    OR --> MERGE
    TLS --> MERGE
    MERGE --> MASK --> KS --> TOP
    classDef input fill:#e3f2fd,stroke:#1565c0;
    classDef ctx fill:#fff3e0,stroke:#ef6c00;
    classDef result fill:#e8f5e9,stroke:#2e7d32;
    class TX,TY input;
    class TLS ctx;
    class KS,TOP result;
    class MASK ctx;
```

**代入例子**（普通状态）：

| 步骤 | 运算 | 结果 |
|---|---|---|
| ① | 各输入 KeySet 做 OR | `{AutocastCUDA, AutogradCUDA, ADInplaceOrView, CUDA}` |
| ② | 加上 TLS included（ADInplaceOrView、BackendSelect），减去 TLS excluded（Autocast 一族） | `{AutogradCUDA, ADInplaceOrView, BackendSelect, CUDA}` |
| ③ | AND `add.Tensor` 的非 fallthrough 掩码，去掉 ADInplaceOrView 和 BackendSelect | `{AutogradCUDA, CUDA}` |

Table: z = x + y 的 DispatchKeySet 三步合并

下图是同一个过程在位图上的样子，以及最高优先级的 Key 怎样换算成 `dispatchTable_` 的下标：

![DispatchKeySet 的位图、三步位运算与 dispatchTable_ 下标的计算](/img/in-post/pytorch-dispatcher-keyset-bits.svg)

**说明**：

- **一个后端 Key 占两类位**：`CUDA` = Dense 位 + CUDABit，`AutogradCUDA` = Autograd 位（源码名 `AutogradFunctionality`）+ CUDABit。AutocastCUDA 和 ADInplaceOrView 各占一个功能位。所以 `{AutocastCUDA, AutogradCUDA, ADInplaceOrView, CUDA}` 一共只有 5 个 1，CUDABit 由 `CUDA` 和 `AutogradCUDA` 共用。
- **BackendSelect 来自 TLS**：它和 ADInplaceOrView 一样在默认的 included 集合里，在 `add` 上也是 fallthrough，第 ③ 步一起被掩掉。
- **excluded 只减功能位**：默认的 excluded 是 Autocast 一族，第 ② 步减掉输入自带的 AutocastCUDA。
- **下标 = offset + 后端下标**：Dense、Autograd 这类分后端的功能在数组里占连续 16 格，其余功能各占 1 格；`offset` 是这个功能的第一格。后端下标 CPU 为 0、CUDA 为 1。

> [!NOTE] Java 经验参照：线程局部状态
> TLS 的 included / excluded 集合和 GradMode 标志是 C++ 的 `thread_local` 变量，相当于 Java 的 `ThreadLocal`，而不是 `InheritableThreadLocal`：新线程从初始值开始，不继承创建者的设置。在一个线程里进入 `torch.no_grad()` 或 `inference_mode()`，对自己另起的线程不生效；PyTorch 内部把任务交给别的线程时（`at::launch`、Autograd 引擎）用 `ThreadLocalState` 显式拍快照带过去。

### 3. 按优先级选 Key，查表

Dispatcher 在 DispatchKeySet 中按优先级取最高的 Key，到 `add.Tensor` 那一行查对应槽位。优先级就是位图里从高位到低位的顺序，功能 Key 都排在后端 Key 之前，所以例子里先取到的是 AutogradCUDA：

```mermaid
%% 图：按优先级取 Key 查表：功能 Key 执行后去掉自身再回到查表，后端 Key 直接执行
flowchart TB
    A[add.Tensor + DispatchKeySet] --> B{按优先级取最高 Key}
    B -->|功能 Key<br/>Autograd / Functionalize / Python| W[包装]
    W -->|执行包装逻辑<br/>去掉自身 Key| B
    B -->|后端 Key<br/>CPU / CUDA / Meta| K[后端实现]
    B -->|该 Key 无注册| F[Fallback 或报错]
```

### 4. 功能 Key 与再次分发

例子里先取到的 AutogradCUDA 是功能 Key，它上面登记的是 Codegen 生成的 Autograd 包装。包装做完自己的事后把 Autograd 从 KeySet 里去掉、再查一次表，所以一次 `add` 调用会两次经过 Dispatcher：

![一次 add 调用两次经过 Dispatcher：先命中 AutogradCUDA 包装，去掉 Autograd 后再分发到 CUDA kernel](/img/in-post/pytorch-dispatcher-add-two-dispatches.svg)

1. Dispatcher：DispatchKeySet = {AutogradCUDA, CUDA}，取最高优先级的 AutogradCUDA，第一次分发到 Autograd 包装。
2. Autograd 包装：检查 `requires_grad`，创建 `AddBackward0`，保存反向所需的值；用 `ks & after_autograd_keyset` 去掉 Autograd，再次调用 `add.Tensor(x, y)`。同时 `AutoDispatchBelowADInplaceOrView` 把 Autograd 和 ADInplaceOrView 加入 TLS excluded，管的是后端实现里再嵌套调用的算子。
3. Dispatcher：KeySet 只剩 {CUDA}，第二次分发到 CUDA 上的实现（图中的 CUDA kernel）。
4. CUDA 上的实现：`at::native::add` → TensorIterator → launch CUDA Kernel，返回结果 Tensor。
5. Autograd 包装给结果挂上 `grad_fn = AddBackward0`，返回 `z`。

两条返回箭头都沿调用栈经过 Dispatcher 原路返回，图里直接画到接收方。

第 2 步创建的 `AddBackward0` 到第 5 步才挂到结果上，中间它是 Autograd 包装函数里的一个**局部变量**。第二次分发在 C++ 里只是包装函数内部的一次普通函数调用，调用返回后，局部变量还在原处：

```cpp title="Codegen 为 add.Tensor 生成的 Autograd 包装（简化）"
at::Tensor add_Tensor(c10::DispatchKeySet ks, const at::Tensor& self,
                      const at::Tensor& other, const at::Scalar& alpha) {
  // !ref wrap-local
  std::shared_ptr<AddBackward0> grad_fn;
  if (compute_requires_grad(self, other)) {
    // !ref wrap-new +2
    grad_fn = std::shared_ptr<AddBackward0>(new AddBackward0(), deleteNode);
    grad_fn->set_next_edges(collect_next_edges(self, other));
    grad_fn->alpha = alpha;
  }
  at::Tensor result;
  {
    at::AutoDispatchBelowADInplaceOrView guard;
    // !ref wrap-redispatch
    result = at::redispatch::add(ks & c10::after_autograd_keyset, self, other, alpha);
  }
  if (grad_fn) {
    // !ref wrap-history
    set_history(result, grad_fn);
  }
  return result;
}
```

- [`grad_fn`](#wrap-local) 是函数的局部变量，存在这次调用的栈帧里。
- [第 ② 步](#wrap-new)：有输入需要梯度时才创建 `AddBackward0`，把它连到输入的 `grad_fn` 上，并存下反向公式要用的 `alpha`。
- [第 ③、④ 步](#wrap-redispatch)：第二次分发是一次嵌套的函数调用，CUDA 实现算完后返回到这一行，`grad_fn` 没有经过 Dispatcher，也没有传给后端实现。
- [第 ⑤ 步](#wrap-history)：`set_history` 把 `grad_fn` 挂到 `result` 上，也就是 Python 里看到的 `z.grad_fn`。

函数返回后局部变量消失，`AddBackward0` 由结果 Tensor `z` 持有，`z` 还在它就在。`backward()` 时 Autograd 引擎从 `z.grad_fn` 找到它。真实的生成代码还有参数检查，并多存两个输入的 dtype（复数梯度要用），这里省去了。

所以 Autograd 与后端实现的关系是：Autograd 是注册在功能 Key 上的一层包装，通过**再次分发**串联到后端实现。Functionalize、Python Dispatch、Vmap 都是同样的机制。

**`no_grad` 与 `inference_mode`**：两者都能关掉求导，区别在 Autograd 包装还会不会被调用。

| 写法 | 改了什么 | Autograd 包装还会不会被调用 |
|---|---|---|
| 普通状态 | 无 | 会，并记录 `grad_fn` |
| `torch.no_grad()` | 只把线程局部的 GradMode 标志置为关（`c10/core/GradMode.cpp`） | 会。进去后读到 GradMode 关闭，不记录 `grad_fn`，直接再分发 |
| `torch.inference_mode()` | 把 Autograd 一族 Key 加进线程局部的 excluded 集合（`c10/core/InferenceMode.h`） | 不会。合并出的 DispatchKeySet 里已经没有 Autograd Key |

Table: no_grad 与 inference_mode 关掉求导的不同做法

三种状态下三步合并的中间结果：

| 来源 | 情形 | KeySet / TLS |
|---|---|---|
| 输入 | `x`：CUDA Tensor，`requires_grad=True` | `{AutocastCUDA, AutogradCUDA, ADInplaceOrView, CUDA}` |
| ^^ | `y`：CUDA Tensor，`requires_grad=False` | `{AutocastCUDA, AutogradCUDA, ADInplaceOrView, CUDA}`，和 `x` 一样 |
| TLS | 普通状态 / `no_grad` | included 含 ADInplaceOrView 和 BackendSelect；excluded 是 Autocast 一族，没有 Autograd（`no_grad` 只改 GradMode 标志） |
| ^^ | `inference_mode` | excluded 加入 Autograd 一族；ADInplaceOrView 不进 excluded，只从 included 里拿掉 |
| 合并结果 | 普通 / `no_grad` | `{AutogradCUDA, ADInplaceOrView, BackendSelect, CUDA}` |
| ^^ | `inference_mode` | `{ADInplaceOrView, BackendSelect, CUDA}`（ADInplaceOrView 是输入 Tensor 自带的，BackendSelect 来自 TLS included） |
| 掩掉 fallthrough | 普通 / `no_grad` | ADInplaceOrView 和 BackendSelect 在 `add` 上是 fallthrough，去掉后 `{AutogradCUDA, CUDA}` → 最高优先级 AutogradCUDA |
| ^^ | `inference_mode` | 去掉 ADInplaceOrView 和 BackendSelect 后 `{CUDA}` → 直接 CUDA |

Table: no_grad 与 inference_mode 下 DispatchKeySet 的合并结果

在 `torch.no_grad()` 中，Autograd 包装**仍然被命中**——它读到 GradMode 关闭，跳过记录 `grad_fn` 那一步，直接再分发到 CUDA；省的是建图的工作，不是分发的那一跳。`inference_mode` 下三步合并的结果直接是 `{CUDA}`，连进 Autograd 包装的那一跳也省掉，所以比 `no_grad` 快一点；代价是它产出的 Tensor 不能再参与求导。

### 5. boxed / unboxed 调用约定

boxed / unboxed 调用约定说的是 Dispatcher 调用一个实现时参数怎么传：

| 调用约定 | 参数怎么传 | 实现函数的签名 | 谁在用 |
|---|---|---|---|
| unboxed（不装箱） | 按 C++ 原本的类型直接传 | 每个算子各不相同，例如 `Tensor(const Tensor&, const Tensor&, const Scalar&)` | `at::add` 这样的 C++ 入口<br/>绝大多数后端实现 |
| boxed（装箱） | 每个参数包成一个 `IValue`，依次压进一个栈（`std::vector<IValue>`），返回值也放回栈上 | 所有算子都一样：`void(const OperatorHandle&, DispatchKeySet, Stack*)` | TorchScript 解释器<br/>对所有算子生效的 fallback，例如把调用转给 Python 的 `pythonFallback` |

Table: unboxed 与 boxed 两种调用约定

`IValue` 是一个能装下 Tensor、整数、浮点数、列表等任意参数类型的统一容器。boxed 的用处是「一个函数处理所有算子」：fallback 不知道自己会被哪个算子调用，只能用统一的签名接收参数。一个实现只需按其中一种约定写，另一种由 `aten/src/ATen/core/boxing/` 里的模板自动生成适配代码。

> [!NOTE] Java 经验参照：装箱
> 名字和 Java 的装箱是同一个意思。Java 把 `int` 包成 `Integer`，才能放进 `List<Object>` 这类统一的容器，或者经反射的 `Method.invoke(Object... args)` 传递；这里把 `Tensor`、`double`、`int64_t` 包成 `IValue`，才能用同一个函数签名调用任意算子。boxed 调用相当于反射调用，unboxed 调用相当于直接调用方法；代价也相同，多一次包装和拆开。

### 6. Dispatcher 的职责边界

Dispatcher 不是简单的 if/else。概念上它是一张表的查找，但真实系统还要处理多个 Key 的合并与优先级、功能 Key 的再次分发、fallback、boxed / unboxed 调用约定、Python 级自定义分发。它是一个**多维、可多次的运行时分发系统**。

> [!NOTE] Java 经验参照：重载与虚方法分发
> Java 的重载在编译期按参数的静态类型决定，虚方法调用按**一个**接收者对象的运行时类型选实现，一次调用选一次。Dispatcher 的 key 来自**全部** Tensor 参数的 KeySet 加线程局部状态，而且一次调用可以查多次表（功能 Key → 后端 Key）。所以同一行 `x + y`，输入换成 Meta Tensor 或者外面套一层 `inference_mode`，走的实现就不同，代码一个字不用改。`add.Tensor` 与 `add.Scalar` 之间的 overload 选择发生在更早的 Python 绑定里，那一步对应 Java 的重载决议，只是在运行时按实参类型做。

Dispatcher 管的是「调用谁」，不是计算本身。一次算子调用里各部分的分工是：

- **Dispatcher**：决定调用谁；
- **实现 / Kernel**：真正计算数值；
- **Autograd**：注册在功能 Key 上的一层包装；
- **编译器**：可能在调用前后重写计算路径（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）。

因此分发开销只是执行时间的一部分。[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)用 Profiler 区分 Python 开销、分发开销、Kernel 开销和同步开销。

## 八、运行态（3）：执行

Dispatcher 调用选中的后端实现，分发到此结束，后面是这个函数自己的工作。`add` 的后端实现由 Codegen 生成，先后调两个函数：meta 定出输出和遍历方案，impl 启动 Kernel；然后结果 Tensor 沿着调用栈返回。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：add 的后端实现被调用之后：meta 配置 TensorIterator 并分配输出，impl 启动 Kernel，结果沿包装返回
flowchart TB
    D["<b>Dispatcher</b><br/>取到后端 Key（CPU / CUDA）"] --> M
    subgraph BE["后端实现（Codegen 生成）"]
        direction TB
        M["<b>① meta 函数</b><br/>• 广播出输出 shape<br/>• 提升 dtype<br/>• 检查设备一致<br/>• 算出每个操作数的 stride<br/>• 分配输出 Tensor"]
        I["<b>② impl 函数</b><br/>• CPU：当前线程或线程池里跑循环<br/>• CUDA：launch Kernel 到 Stream"]
        M -- "配置好的 TensorIterator" --> I
    end
    I --> R["<b>③ 返回结果 Tensor</b><br/>shape / stride / dtype / device / Storage"]
    R --> W["<b>④ Autograd 包装</b><br/>set_history 挂上 grad_fn"]
    W --> PY["<b>⑤ Python Binding</b><br/>包成 Python 的 Tensor 对象"]
    classDef kernel fill:#e3f2fd,stroke:#1565c0;
    class M,I kernel;
```

其他四种写法的实现在运行时有什么不同，放在[本章最后一节](#5-其他写法在运行时的差别)。

### 1. 后端实现的骨架：meta、impl、返回

[第四章「实现入口」](#1-实现入口被注册的那个函数)说过，CPU / CUDA 槽位上登记的是「meta + impl」拼成的函数。拼接的代码由 Codegen 生成（`torchgen/dest/register_dispatch_key.py` 的 `StructuredRegisterDispatchKey`），函数体的骨架是三句：

```cpp title='Codegen 为 Structured Kernel 生成的后端实现的骨架（示意，op 是 Codegen 为这个算子生成的类的对象）'
// !ref be-meta
op.meta(self, other, alpha);
// !ref be-impl
op.impl(self, other, alpha, op.outputs_[0]);
// !ref be-ret
return std::move(op.outputs_[0]);
```

**说明**：

- [`op.meta`](#be-meta)：跑手写的 `TORCH_META_FUNC2(add, Tensor)`。它不读写数据，但把后面要用的东西都定好了，包括分配输出 Tensor，存在 `op.outputs_[0]` 里。
- [`op.impl`](#be-impl)：在 meta 配置好的遍历方案上启动 Kernel，把结果写进 `op.outputs_[0]`。
- [`return`](#be-ret)：把输出 Tensor 移出来返回。

Meta 槽位上登记的函数没有 `op.impl` 这一句，其余相同。

### 2. meta：TensorIterator 定出遍历方案

上一章的例子两个输入 shape 相同，看不出遍历方案的作用。这里换成 CPU 上的广播加法：

```python title='(2, 3) 加 (3,) 的广播加法'
x = torch.ones(2, 3)
y = torch.ones(3)
z = x + y
```

`at::native::add` 构造 TensorIterator：对齐 `(2,3)` 与 `(3)`，让 `y` 以 stride 为 0 的方式参与遍历（不复制数据，与[《Tensor 与内存布局》第十一章「Broadcasting：不复制数据的逻辑扩展」](/pytorch-tensor-and-memory-layout.html#十一broadcasting不复制数据的逻辑扩展)里的 `expand()` 同机制）；检查 dtype 提升；检测输入是否连续，选择快速路径或通用 stride 路径；按块划分后调用 CPU 向量化 Kernel 或 launch CUDA Kernel。

广播后 `y` 的元数据变为 `shape=(2,3) stride=(0,1)`，于是每个输出位置读到的 `x` / `y` 存储偏移如下：

- `x`：`shape=(2,3) stride=(3,1)`
- `y`：`shape=(3) stride=(1)`，broadcast → `shape=(2,3) stride=(0,1)`
- `offset(i,j) = i*stride[0] + j*stride[1]`

| | j=0 | j=1 | j=2 | x 偏移 | y 偏移 |
|---|---|---|---|---|---|
| i=0 | `x@0` `y@0` | `x@1` `y@1` | `x@2` `y@2` | `0*3+j` | `0*0+j` |
| i=1 | `x@3` `y@0` | `x@4` `y@1` | `x@5` `y@2` | `1*3+j` | `1*0+j` |

Table: 广播后每个输出位置读到的 x / y 存储偏移

第二行 `x` 的偏移继续 +3，`y` 的偏移回到 0/1/2：stride 0 让 `y` 的 3 个元素被重复读取，没有任何复制。

对非连续输入（如 `x.transpose(0, 1) + 1`），TensorIterator 直接按任意 stride 遍历，不强制 `contiguous()`。何时复制、何时直接遍历，是[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)的话题之一。

`build_borrowing_binary_op` 最后调到 `TensorIteratorBase::build`（`aten/src/ATen/TensorIterator.cpp`），上面这些事在里面按固定顺序完成：

| 顺序 | 函数 | 做什么 | 例子里的结果 |
|---|---|---|---|
| 1 | `compute_shape` | 按广播规则算出迭代空间的 shape | `(2, 3)` |
| 2 | `compute_types` | 算出提升后的 dtype 和公共设备，设备不一致在这里报错 | `float32`，CPU |
| 3 | `compute_strides` | 算出每个操作数在迭代空间里的 stride，被广播的维度取 0 | 按元素数写是 `x`：`(3, 1)`，`y`：`(0, 1)`；内部存的是字节数 |
| 4 | `reorder_dimensions` | 按 stride 从小到大重排维度，stride 最小的维度放在最内层循环 | 最内层是 j 这一维 |
| 5 | `allocate_or_resize_outputs` | 输出没有提供时按算出的 shape、dtype、设备分配 | 分配能放 6 个 `float32` 的 Storage |
| 6 | `coalesce_dimensions` | 相邻维度能合并时合成一维，减少循环层数 | 不能合并：`y` 在第 0 维的 stride 是 0 |

Table: TensorIteratorBase::build 的主要步骤

所有操作数 shape 相同且都是连续布局时，第 3 到 6 步由 `fast_set_up` 代替：分配一个连续的输出，把整个迭代空间当成一个一维数组。[第七章的例子](#七运行态2分发)两个输入都是连续的 `(2, 3)`，走的就是这条快速路径。

输入不在同一设备时，报错也出在这一步，而不是出在分发时：`add` 的声明里写着 `device_check: NoCheck   # TensorIterator`，设备一致性由 TensorIterator 在配置遍历方案时检查（`aten/src/ATen/TensorIterator.cpp`，「Expected all tensors to be on the same device」）。没有写 `NoCheck` 的算子（如 `dot`），由 Codegen 在注册的后端实现外面生成一段检查。两种情况都发生在选中后端实现之后。

### 3. impl：启动 Kernel

impl 函数是 Codegen 按 `ufunc_inner_loop` 字段生成的（`torchgen/dest/ufunc.py`）。它拿到 meta 配置好的 TensorIterator，把「一个元素怎么算」的 `ufunc::add` 包成 lambda 或仿函数，交给对应设备的循环模板：

| 对比项 | CPU | CUDA |
|---|---|---|
| impl 调用的循环模板 | `cpu_kernel_vec`（`aten/src/ATen/native/cpu/Loops.h`） | `gpu_kernel`（`aten/src/ATen/native/cuda/Loops.cuh`） |
| 传进去的计算 | 两个 lambda：一个算单个元素，一个算一段 SIMD 向量 | 一个仿函数，编译进 CUDA Kernel |
| 怎样划分工作 | `TensorIteratorBase::for_each`：元素数小于 `GRAIN_SIZE`（32768）或只有一个线程时在当前线程跑完，否则 `at::parallel_for` 按 32768 个元素一段分给线程池 | 布局连续时 `launch_vectorized_kernel`，否则 `launch_legacy_kernel`，后者在 Kernel 里按 stride 算每个元素的地址（都在 `aten/src/ATen/native/cuda/CUDALoops.cuh`） |
| 函数返回时 | 结果已经算完 | Kernel 已排进当前 CUDA Stream，不保证已经执行 |

Table: add 的 impl 函数在 CPU 与 CUDA 上启动 Kernel 的方式

**说明**：

- 上一节广播加法的例子只有 6 个元素，小于 32768，在调用线程里直接算完，不进线程池。
- CUDA 上的 launch 是把 Kernel 排进 Stream 后立即返回。`z = x + y` 这一行执行完时，`z` 的 shape、dtype、Storage 都已确定，但 Storage 里的数可能还没写完。之后读 `z` 的值（`z.item()`、`z.cpu()`、`print(z)`）会等这个 Stream 上排在前面的 Kernel 全部完成。所以给 CUDA 上的算子计时要先 `torch.cuda.synchronize()`，否则量到的只是入队的时间（[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)）。
- 元素数超过 32 位下标能表示的范围时，`gpu_kernel` 先把迭代空间切成几段，每段 launch 一次。

### 4. 结果 Tensor 的构造与返回

无论哪种写法，执行结束时都要产出一个元数据正确的结果 Tensor：shape、stride、dtype、device、Storage；如果经过了 Autograd 包装，还带有 `grad_fn`。[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)和[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)建立的 Tensor 与 Autograd 模型，在这里汇合。

返回的路径是进来时的逆序：

1. 后端实现把 meta 阶段分配、impl 阶段写入的输出 Tensor 返回给 Dispatcher 的调用者。
2. 调用者是 Autograd 包装（[第七章「功能 Key 与再次分发」](#4-功能-key-与再次分发)）：再次分发的那一行返回后，它用 `set_history` 把 `AddBackward0` 挂到结果上。
3. Autograd 包装返回到 `at::add`，再返回到 Python Binding。Binding 把 C++ 的 Tensor 包成 Python 对象，也就是 `z`。

### 5. 其他写法在运行时的差别

前四节是 TensorIterator 写法。另外四种写法，被 Dispatcher 调用之后的过程不同：

| 写法 | 实现函数被调用后做什么 | 会不会再进 Dispatcher | 函数体怎么写 |
|---|---|---|---|
| 直接 Kernel | 自己划分 grid 和 block，手写 launch；同样是排进 Stream 后返回 | 不会 | [第四章「直接 Kernel」](#4-直接-kernel_softmax-在-cuda-上) |
| 厂商库 | 准备好参数调库函数，Kernel 由库 launch | 不会 | [第四章「厂商库」](#5-厂商库mm-调用-cublas) |
| Composite | 调用子算子 | 会，每个子算子至少一次 | [第四章「Composite」](#6-composite用组合代替重写) |
| Meta | 只跑 meta 函数，返回只有元数据的 Tensor | 不会 | [第四章「Meta 实现」](#7-meta-实现为什么也要写) |

Table: 另外四种写法的实现在运行时的行为

**Composite：`torch.softmax` 一次调用三次进入 Dispatcher。** 例子是[第四章「直接 Kernel」](#4-直接-kernel_softmax-在-cuda-上)里那次调用：`x` 是 CUDA 上需要梯度的 `(4, 50257)` Tensor，`p = torch.softmax(x, dim=-1)`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：torch.softmax 一次调用三次进入 Dispatcher：Composite 实现、Autograd 包装、CUDA 上的直接 Kernel 实现
flowchart TB
    U["torch.softmax(x, dim=-1)"] --> D1{"Dispatcher<br/>算子 softmax.int"}
    D1 -- "取到 AutogradCUDA" --> C["<b>Composite 实现 softmax</b><br/>• 必要时转 dtype<br/>• 调 at::_softmax"]
    C --> D2{"Dispatcher<br/>算子 _softmax"}
    D2 -- "取到 AutogradCUDA" --> W["<b>Autograd 包装</b><br/>• 记录 SoftmaxBackward0<br/>• 去掉 Autograd，再次分发"]
    W --> D3{"Dispatcher<br/>算子 _softmax"}
    D3 -- "取到 CUDA" --> K["<b>softmax_cuda_out</b><br/>• host_softmax 划分 grid 和 block<br/>• launch SoftMaxForward Kernel"]
    classDef reenter fill:#fff3e0,stroke:#ef6c00;
    classDef kernel fill:#e3f2fd,stroke:#1565c0;
    class C reenter;
    class K kernel;
```

| 第几次 | 算子 | 取到的 Key | 这一格里登记的是什么 |
|---|---|---|---|
| 1 | `softmax.int` | AutogradCUDA | Composite 实现 `softmax` 本身。`CompositeImplicitAutograd` 展开时，把同一个函数填进各后端 Key 和各 Autograd Key 的空槽位（`c10/core/DispatchKeySet.cpp` 的 `math_dispatch_keyset`） |
| 2 | `_softmax` | AutogradCUDA | Codegen 生成的 Autograd 包装：记录 `SoftmaxBackward0`，去掉 Autograd 后再次分发 |
| 3 | `_softmax` | CUDA | `softmax_cuda_out`，[第四章](#4-直接-kernel_softmax-在-cuda-上)的直接 Kernel 实现 |

Table: torch.softmax 一次调用里三次查表各取到什么

**说明**：

- 反向节点记在子算子 `_softmax` 上，不在 `softmax.int` 上。`derivatives.yaml` 里只有 `_softmax` 的公式，没有 `softmax.int` 的。这就是[第四章](#6-composite用组合代替重写)说的「Autograd 自动可用」：Composite 实现不用写反向，子算子各自记录。
- 一次用户可见的算子调用，在 Profiler 中可能表现为多个子算子和多个 Kernel。这里是 `aten::softmax` 下面套一个 `aten::_softmax`。

**Meta：不启动任何 Kernel。**

```python title='meta device 上做加法：只算 shape，不启动 Kernel'
with torch.device("meta"):
    x = torch.empty(2, 3)
    y = torch.empty(3)
    z = x + y          # DispatchKeySet = {AutogradMeta, Meta}，最终落到 Meta
print(z.shape)         # torch.Size([2, 3])
```

这次调用最后落到 Meta 槽位。`add.Tensor` 在这一格登记的是只跑 meta 函数的实现（[第四章「实现入口」](#1-实现入口被注册的那个函数)的 `TORCH_META_FUNC2(add, Tensor)`）：它按两个输入的 shape 和 dtype 算出广播后的输出 shape `(2, 3)` 和 dtype，构造一个只有元数据、没有数据的 Tensor 返回。不进入 TensorIterator 的遍历，不 launch Kernel。

这是大模型结构分析和编译器图捕获能在没有 GPU 的机器上进行的原因：几十 GB 的模型在 meta device 上只占元数据的内存，每个算子仍然走完整的分发路径，shape 推断的结果和真实执行一致。

## 九、串起来：`add` 的完整路径

### 1. 开发者在构建时做了什么

1. **定义**
   - `native_functions.yaml`：`add.Tensor(...) -> Tensor`，`variants: function, method`
   - `derivatives.yaml`：`self: grad, other: maybe_multiply(grad, alpha)`
2. **注册**：`dispatch: CPU, CUDA: add；Meta: add_meta`
   - → Codegen 生成 `TORCH_LIBRARY_IMPL`，填入 Operator Table
   - → Codegen 根据 `derivatives.yaml` 生成 Autograd 包装，填入 Autograd Key
3. **实现**：`aten/src/ATen/native/`：`at::native::add`
   - 内部使用 TensorIterator，调用 CPU / CUDA 逐元素 Kernel
4. Codegen 另生成 Python Binding 与 `at::add` 入口

### 2. 用户调用时发生了什么

```python title='第七章的例子：两个 CUDA Tensor 相加，x 需要梯度'
x = torch.randn(2, 3, device="cuda", requires_grad=True)
y = torch.randn(2, 3, device="cuda")
z = x + y
```

1. **入口**：`x + y` → Python Binding 解析参数 → `at::add(x, y)`
2. **分发**：Dispatcher 算出 DispatchKeySet，按优先级取 Key 查表
   - DispatchKeySet = {AutogradCUDA, CUDA}（ADInplaceOrView 和 BackendSelect 是 fallthrough，已掩掉）
   - 取 AutogradCUDA → Autograd 包装：记录 AddBackward0，去掉 Autograd Key，再次分发
   - 取 CUDA → `at::native::add`
3. **执行**：后端实现先后调 meta 和 impl
   - meta：TensorIterator 对齐 shape / dtype / stride，检查设备，分配输出
   - impl：launch CUDA Kernel，逐元素 `a + alpha * b`
   - 结果 Tensor 返回到 Autograd 包装，挂上 `grad_fn`

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：用户调用时的路径：x + y → Binding → at::add → Dispatcher → Autograd 包装 → 再次分发 → TensorIterator → CUDA Kernel
flowchart TB
    P["x + y"] --> B[Python Binding] --> API[at::add]
    API --> D[Dispatcher]
    D -->|AutogradCUDA| AG["<b>Autograd 包装</b><br/>记录 AddBackward0"]
    AG -->|再次分发| D
    D -->|CUDA| NF[at::native::add]
    NF --> TI[TensorIterator]
    TI --> K[CUDA Kernel]
    K --> R["<b>结果 Tensor</b><br/>带 grad_fn"]
```

### 3. 换一个上下文

同一行 `x + y`，输入或上下文不同，查到的槽位就不同：

| 上下文 | DispatchKeySet | 路径 |
|---|---|---|
| CUDA + `no_grad` | `{AutogradCUDA, CUDA}` | 仍进 Autograd 包装，读到 GradMode 关闭不记录 `grad_fn`，再分发到 CUDA Kernel |
| CUDA + `inference_mode` | `{CUDA}` | Autograd Key 被 TLS excluded 剔除，直接 `at::native::add` → TensorIterator → CUDA Kernel |
| CPU，输入都不需梯度 | `{AutogradCPU, CPU}` | Autograd 包装发现没有输入 `requires_grad`，不记录，再分发 → TensorIterator → 向量化 CPU Kernel |
| Meta | `{AutogradMeta, Meta}` | Autograd 包装不记录，再分发 → `add_meta` → 只推断元数据，无 Kernel |
| 自定义后端未注册 `add` | `{AutogradPrivateUse1, PrivateUse1}` | Autograd 包装后再分发到 PrivateUse1 → fallback 或 `NotImplementedError` |

Table: 不同上下文下的 DispatchKeySet 与路径

表里写的是掩掉 fallthrough 之后真正用来查表的集合：每个普通 Tensor 自带的 ADInplaceOrView 和 TLS 加进来的 BackendSelect 对 `add` 都是 fallthrough，所以都不出现。

开发态填好的表不变，变化的只是运行态查到的槽位。

### 4. 这是一条概念路径

上面的流程用于建立心智模型。真实调用栈还可能包含 Functionalization、Python Dispatch、boxed fallback、编译模式下的图捕获等。但两个维度的职责边界是稳定的：

> **开发者定义契约、注册实现、编写 Kernel，Codegen 粘合；用户从入口进入，Dispatcher 查表选路，选中的实现执行。Operator Table 是两者的交汇点。**

## 十、本文小结

### 1. 两个维度

- **开发态**
  1. 定义 Schema（YAML / `torch.library`）；
  2. 注册实现到 DispatchKey（`dispatch` 字段 / `TORCH_LIBRARY_IMPL`）；
  3. 编写实现（Native Function / 自定义函数；五种写法）；
  4. Codegen 横向生成 Binding、`at::` API、注册代码、Autograd 包装与反向函数。
- **运行态**
  1. 入口（`torch.add` → Binding → `at::add`）；
  2. 分发（合并 DispatchKeySet，功能 Key 再次分发，后端 Key 查表）；
  3. 执行（meta 定遍历方案并分配输出，impl 启动 Kernel，结果沿包装返回）。

### 2. 几个容易混淆的名字

| 名字 | 属于 | 说明 | 何时产生、在哪里 |
|---|---|---|---|
| `native_functions.yaml` | 开发态 · 定义 | 原生算子的 Schema 与 dispatch 声明 | 手写，在源码树 `aten/src/ATen/native/`；只在构建时被 torchgen 读取 |
| `at::native::add` | 开发态 · 实现 | 被注册到 Operator Table 的函数主体 | 手写，在 `aten/src/ATen/native/`；编进 `libtorch` |
| `at::add` | 运行态 · 入口 | Codegen 生成的 C++ 入口，调用 Dispatcher | 构建时生成的头文件里的内联函数 |
| Native Functions | 双重身份 | 声明在 YAML，实现在 `ATen/native/` | 同上两行 |
| Operator Table | 两个维度的交汇点 | Dispatcher 单例里的全部 `OperatorEntry` | 进程内存里；共享库加载时由注册代码填入 |
| DispatchKeySet | 运行态 · 分发 | 一次调用里可能适用的 Key 的位集合 | 每次算子调用时由输入 Tensor 与 TLS 现算，不保存 |
| Autograd | 分发层的功能 Key | 注册在 Autograd Key 上的包装，再次分发到后端 | 包装由构建时的 Codegen 按 `derivatives.yaml` 生成 |
| TensorIterator | 实现的一种写法 | 逐元素 / 归约算子的通用遍历框架，不是必经之路 | 手写的 C++ 类，在 `aten/src/ATen/TensorIterator.h`；每次调用在实现函数里构造一个 |
| ATen | 基础库 | 提供 `at::Tensor`、`at::*` API 和 `at::native::*` 实现所在的 C++ 库，横跨入口与实现 | 源码在 `aten/src/ATen/`，编进 `libtorch` |

Table: 几个容易混淆的名字

### 3. 源码阅读的顺序

- **native_functions.yaml 找到 Schema 与 dispatch 字段**
  - → aten/src/ATen/native/ 找 dispatch 指向的函数主体
  - → 看它是 TensorIterator / 直接 Kernel / 厂商库 / Composite
  - → derivatives.yaml 找反向公式
  - → 用 Meta Tensor 验证 shape 推断
  - → 用 Profiler 看实际 launch 了哪些 Kernel

### 4. 本篇涉及的源码位置

本篇讨论的机制在源码中的位置（对应[《PyTorch 整体介绍》第七章「代码视角——源码目录与库的分层」](/pytorch-overall-introduction.html#七第三张地图代码视角源码目录与库的分层)的代码地图）：

| 路径 | 内容 |
|---|---|
| `aten/src/ATen/native/native_functions.yaml` | 全部原生算子的 Schema 与 `dispatch` 字段 |
| `torchgen/`、`tools/autograd/` | Codegen：`torchgen/gen.py` 读 yaml，生成注册代码与 C++ API；`tools/autograd/gen_python_functions.py`、`gen_variable_type.py` 生成 Python 绑定与 Autograd 包装 |
| `aten/src/ATen/core/dispatch/Dispatcher.h`、`OperatorEntry.h` | Dispatcher 与 Operator Table：每个算子一个 `OperatorEntry`，按 DispatchKey 存实现 |
| `c10/core/DispatchKey.h`、`DispatchKeySet.h` | DispatchKey 的定义与优先级；`DispatchKeySet` 的位运算与最高优先级 Key 计算 |
| `aten/src/ATen/core/boxing/` | boxed / unboxed 调用约定：Kernel 如何被统一调用 |
| `aten/src/ATen/TensorIterator.h`、`native/cpu/Loops.h`、`native/cuda/Loops.cuh` | TensorIterator 与它在 CPU / CUDA 上的循环模板 |
| `aten/src/ATen/native/BinaryOps.cpp`、`native/cpu/BinaryOpsKernel.cpp`、`native/ufunc/add.h` | `add` 的结构化入口、CPU 实现；CUDA 实现由 ufunc Codegen 从 `add.h` 中的标量函数生成 |
| `build/aten/src/ATen/RegisterCPU.cpp` 等、`torch/csrc/autograd/generated/python_torch_functions*.cpp` | Codegen 产物：各后端的注册文件；`torch.add` 的 Python 绑定（构建后才存在） |

Table: 本篇涉及的源码位置

[《C++ 扩展与自定义算子》](/pytorch-cpp-extension-and-custom-operators.html)进入开发态的实践：

> **如何用 C++ 和 CUDA 编写一个自定义算子，完成定义、注册、实现三步，并正确处理 Tensor、dtype、device、stride、Autograd 和 ABI？**

## 十一、自测

1. `native_functions.yaml` 里一个算子写了 `dispatch: CPU: add_cpu, CUDA: add_cuda`，没写 Autograd——反向从哪来？

   <details markdown="1"><summary>答案</summary>

   从 `derivatives.yaml`：Codegen 据此生成 `VariableType` 里的 Autograd 包装，注册到 Autograd key；没有导数条目的算子在 Autograd key 上落到默认的“不可导 / 报错”fallback。Schema、后端实现、导数公式是三处声明。

   </details>

2. 一个 Tensor 同时带 CUDA 与 AutogradCUDA 两个 key，开了 autocast，调用 `mm` 时 Dispatcher 依次命中哪些 key？

   <details markdown="1"><summary>答案</summary>

   `mm` 有 autocast 实现，按优先级：AutocastCUDA（转换 dtype 后重新分发）→ AutogradCUDA（记录 `grad_fn`，排除自己重新分发）→ CUDA（计算数值的后端实现）。每层在重新分发前把自己排除：Autocast 用 `ExcludeDispatchKeyGuard`，Autograd 的生成代码用 `ks & c10::after_autograd_keyset` 调 redispatch。

   </details>

3. `torch.add` 与 `at::add` 与 `at::native::add` 三个名字各是什么？

   <details markdown="1"><summary>答案</summary>

   `torch.add` 是 Python 绑定入口；`at::add` 是 Codegen 生成的 C++ 入口，调 Dispatcher；`at::native::add` 是被注册到表里的实现主体（本文的示意名，真实的 `add` 由 `add.out` 的 Structured Kernel 提供，见第四章「实现入口」）。开发者写第三个，用户调第一个。

   </details>

4. 为什么说 TensorIterator “不是必经之路”？它替代了什么？

   <details markdown="1"><summary>答案</summary>

   它是实现逐元素与归约算子的通用框架——处理广播、类型提升、内存布局、多线程 / 向量化分块，让 `add`、`mul`、`sum` 只写一个标量 lambda；矩阵乘、卷积、attention 这些不走它，直接调 cuBLAS / cuDNN / 自定义 kernel。

   </details>

5. `torch.ops.aten.add.Tensor` 这个名字里 `add` 与 `Tensor` 各是什么？为什么有 `add.Scalar`、`add.out`？

   <details markdown="1"><summary>答案</summary>

   `add` 是算子名，`Tensor` 是 overload 名——同名不同 Schema（`Tensor + Tensor`、`Tensor + Scalar`、写入 `out=` 的版本）各是一个独立的 `OperatorEntry`；Python 层的 `torch.add` 按参数类型选 overload。

   </details>

[^q0]: 是 **Dispatcher**，依据一张按算子组织的注册表（Operator Table）。开发态：`native_functions.yaml` 定义算子的 Schema 与 `dispatch` 字段，实现写在 `ATen/native/`，Codegen 生成注册代码、C++ 入口与 Python 绑定，全部登进 Operator Table——每个算子一个 `OperatorEntry`，按 DispatchKey 存 `KernelFunction`（[第二](#二开发态1定义算子)至[五章](#五开发态横向机制codegen)）。运行态：`torch.add(x, y)` → Python 绑定解析参数 → `at::add` → `Dispatcher::call` 从参数 Tensor 的 `DispatchKeySet`（后端 key 加 Autograd、ADInplaceOrView 等功能 key，和 `requires_grad` 无关）加上 TLS 里的 include / exclude、掩掉 fallthrough 后取最高优先级的 key 查表——Autograd 先命中，记录 `grad_fn` 后把自己排除再重新分发，落到 CPU / CUDA 上的实现；autocast、Functionalize、Python 子类拦截都是这条链上的一个 key（[第六](#六运行态1入口)至[九章](#九串起来add-的完整路径)）。所以一次算子调用实际经过一串按优先级排列的层，每层做完自己的事再交给下一层。
