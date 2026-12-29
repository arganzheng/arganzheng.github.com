---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（09）：扩展 PyTorch（下）——用 PrivateUse1 接入新硬件"
subtitle: "Extending PyTorch, Part 2: New Hardware with PrivateUse1"
tags: [PyTorch, AI, AI-Infra]
catalog: true
date: 2026-02-25 12:00:00
updated: 2026-12-29
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

[《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html)和[《训练系统》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)讨论了模型对象与训练系统：Module 如何组织子模块、Parameter 和 Buffer，Optimizer 如何更新参数，DataLoader 如何把数据送入训练循环。

但写下：

```python title='一行 z = x + y'
z = x + y
```

到底是谁决定了这个操作对应哪个算子、`x` 和 `y` 位于哪个设备、当前是否需要 Autograd、最终应该调用哪个实现？[^q0]

这些问题属于 PyTorch 的**算子系统（Operator System）**。本文不会一开始分析复杂的 Attention，而是选择最简单的 `add` 算子，从两个视角把算子系统拆开：**算子开发者在构建时做了什么**，以及**算子使用者在调用时发生了什么**。

> **Dispatcher 解决的不是“调用哪个 Python 函数”，而是“在当前运行时上下文中，如何为一个抽象算子选择正确的实现路径”。**

## 一、总览：两个维度与一张注册表

本文按**两个维度**组织：第二到第五章是开发态，算子开发者怎样定义一个算子、把实现注册到 DispatchKey、编写实现，以及把这几步粘起来的代码生成；第六到第八章是运行态，一次调用怎样进入、怎样分发、怎样执行；第九章用 `add` 把两个维度串成一条完整路径；第十章换成一块 PyTorch 源码里没有的加速卡，看它怎样接进同一套表。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：开发态填表、运行态查表，用 add 串起来，再接入新硬件
flowchart TB
    subgraph DEV["开发态：填表（第二至五章）"]
        direction TB
        C2["<b>定义算子（第二章）</b><br/>• Operator Schema<br/>• native_functions.yaml 与 derivatives.yaml<br/>• 自定义算子：torch.library"]
        C3["<b>注册实现到 DispatchKey（第三章）</b><br/>• dispatch 字段与 TORCH_LIBRARY_IMPL<br/>• Operator Table 长什么样"]
        C4["<b>编写实现（第四章）</b><br/>• 实现函数的五种写法<br/>• TensorIterator、直接 Kernel、厂商库<br/>• Composite 与 Meta 实现"]
        C5["<b>Codegen（第五章）</b><br/>• 读两份 YAML<br/>• 生成绑定、注册代码与 Autograd 包装"]
        C2 -- "有了 Schema，把实现挂上去" --> C3
        C3 -- "挂上去的函数怎么写" --> C4
        C4 -- "重复的粘合代码交给生成器" --> C5
    end
    subgraph RUN["运行态：查表（第六至八章）"]
        direction TB
        C6["<b>入口（第六章）</b><br/>• 三种 Python 写法，同一个算子<br/>• Python Binding → at::add"]
        C7["<b>分发（第七章）</b><br/>• 合并 DispatchKeySet<br/>• 按优先级选 Key、查表<br/>• 功能 Key 与再次分发"]
        C8["<b>执行（第八章）</b><br/>• meta、impl、返回<br/>• 结果 Tensor 的构造"]
        C6 -- "拿着 OperatorHandle 进 Dispatcher" --> C7
        C7 -- "选中的实现运行" --> C8
    end
    C9["<b>串起来：add 的完整路径（第九章）</b><br/>• 构建时开发者做了什么<br/>• 调用时发生了什么<br/>• 换一个上下文"]
    C10["<b>新硬件接入：PrivateUse1（第十章）</b><br/>• 设备扩展在 import 时登记什么<br/>• 最小算子集合<br/>• 缺的算子回退 CPU 的代价"]
    C5 -- "表填好了，用户开始调用" --> C6
    C8 -- "两个维度合成一条路径" --> C9
    C9 -- "最后一种上下文：表里没有的设备" --> C10
    classDef dev fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef run fill:#fde7c8,stroke:#c98a00,color:#222
    classDef both fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef hw fill:#f3e5f5,stroke:#8e24aa,color:#222
    class C2,C3,C4,C5 dev
    class C6,C7,C8 run
    class C9 both
    class C10 hw
```

**说明**：

- **定义算子**：在 `native_functions.yaml` 里写 Schema（名字、参数、alias 与可变性），在 `derivatives.yaml` 里写反向公式；自定义算子用 `torch.library` 声明（[第二章](#二开发态1定义算子)）。
- **注册实现到 DispatchKey**：把实现函数挂到某个 DispatchKey 的槽位上，填进 Operator Table；没注册的槽位在调用时报错或回退（[第三章](#三开发态2注册实现到-dispatchkey)）。
- **编写实现**：被注册的函数有五种写法，从 TensorIterator、直接写 Kernel、调用厂商库，到用已有算子组合的 Composite，以及只推导元数据的 Meta 实现（[第四章](#四开发态3编写实现)）。
- **Codegen**：torchgen 在构建时读两份 YAML，生成前三步之间的粘合代码：C++ 入口、注册代码、Python 绑定与 Autograd 包装（[第五章](#五开发态横向机制codegen)）。
- **入口**：三种 Python 写法经 Python Binding 落到同一个 `at::add`，拿着 OperatorHandle 进入 Dispatcher（[第六章](#六运行态1入口)）。
- **分发**：合并输入 Tensor 与线程局部状态得到 DispatchKeySet，按优先级选 Key 查表；功能 Key 做完自己的事后再次分发（[第七章](#七运行态2分发)）。
- **执行**：后端实现先由 meta 定出输出与遍历方案，再由 impl 启动 Kernel，构造结果 Tensor 返回（[第八章](#八运行态3执行)）。
- **串起来**：用 `add` 把构建时与调用时两个维度合成一条路径，并换几种上下文对比（[第九章](#九串起来add-的完整路径)）。
- **新硬件接入**：第九章最后一种上下文是 PrivateUse1 槽位为空的设备；这一章讲设备扩展要登记什么、最少要实现哪些算子、缺的算子回退 CPU 的代价（[第十章](#十新硬件怎样接进算子系统privateuse1)）。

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
    EXT["<b>新硬件接入（第十章）</b><br/>• 设备扩展 import 时登记 Guard、Allocator<br/>• 填各算子的 PrivateUse1 槽位<br/>• 没填的复制 backend fallback：退回 CPU"]
    DEV -- "填表" --> TABLE
    EXT -- "运行时填 PrivateUse1 一列" --> TABLE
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
- **新硬件接入**：PyTorch 源码里没有的加速卡共用预留的后端 Key PrivateUse1。设备扩展包在 `import torch` 时被自动加载，登记设备运行时（Guard、Allocator），往各算子的 PrivateUse1 槽位里填 kernel；没填的槽位复制同一个 backend fallback，把计算退回 CPU。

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

这与[《动态机制（下）》的「注册表」一章](/python-dynamic-mechanisms-building-a-plugin-system.html#二注册表用一张表代替-ifelif)里的**注册表模式**是同一个骨架：稳定的接口契约，动态注册的实现，运行时按 key 查找。区别在 key 的维度：

- 业务注册表：key 是一个字符串（`"torch"` / `"tensorrt"`），启动时选定一个实现；
- Operator Table：key 是「算子 × DispatchKey」，其中 DispatchKey 要从多个 Tensor 的元数据和执行上下文合并出的 DispatchKeySet 里现取。

### 4. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 ~ 五 | 开发态 | 定义 → 注册 → 实现 → Codegen（横向粘合） |
| 六 ~ 八 | 运行态 | 入口 → 分发 → 执行 |
| 九 | 串起来 | `add` 的完整路径：开发者做了什么、用户调用时发生了什么、换一个上下文 |
| 十 | 新硬件接入 | PrivateUse1：分发键从哪来、设备扩展登记什么、最小算子集合、回退 CPU 的代价、编译器接口 |
| 十一 | 小结 | 容易混淆的名字、源码阅读的顺序、源码位置 |
| 十二 | 自测 | 6 道题，答案折叠在题后 |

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
> `func` 和 `variants` 两行与 v2.16.0 的真实文件一致。`dispatch` 下的两行是为了讲清结构而简化的，`add`、`add_meta` 是示意的函数名；真实声明怎么写、对应哪些代码，见[第四章「实现入口」](#1-实现入口被注册的那个函数)。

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

### 4. 重载：一个算子名下按 Schema 区分的几个版本

`add.Tensor`、`add.out` 点号前面是**算子名**，点号后面是**重载名**（overload name）。同一个算子名下 Schema 不同的几个版本叫这个算子的几个**重载**。每个重载是 Operator Table 里独立的一行（一个 `OperatorEntry`），各自注册实现；Dispatcher 只认「算子名 + 重载名」这一整个名字，不会在几行之间挑。

v2.16.0 的 `native_functions.yaml` 里，`add` 名下有四个重载：

| 重载 | Schema | 与 `add.Tensor` 的区别 |
|---|---|---|
| `add.Tensor` | `(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor` | |
| `add.Scalar` | `(Tensor self, Scalar other, Scalar alpha=1) -> Tensor` | `other` 是标量。声明上方的注释写明它只给 C++ 用，不生成 Python 绑定 |
| `add.out` | `(Tensor self, Tensor other, *, Scalar alpha=1, Tensor(a!) out) -> Tensor(a!)` | 结果写进调用者给的 `out` |
| `add.Scalar_out` | `(Tensor self, Scalar other, Scalar alpha=1, *, Tensor(a!) out) -> Tensor(a!)` | 不手写，由 `add_.Scalar` 那一条的 `autogen: add.Scalar_out` 让 Codegen 补出 |

Table: native_functions.yaml 里 add 名下的四个重载（PyTorch v2.16.0）

**说明**：

- `add_` 不是 `add` 的重载，而是另一个算子名，它自己有 `add_.Tensor`、`add_.Scalar` 两个重载。上一节的三种形式里，functional 和 out 是同一个算子名下的两个重载，in-place 是另一个算子；
- 没有写重载名的算子，重载名是空串。`relu(Tensor self) -> Tensor`、本章第 7 节的 `myops::scale` 都是这样。

在 Python 里，`torch.ops` 下的名字分两级（`torch/_ops.py`）：

| 写法 | 得到的对象 | 指向 | 调用时 |
|---|---|---|---|
| `torch.ops.aten.add` | `OpOverloadPacket` | 算子名 `add` 下的全部重载 | 拿实参按顺序去套每个重载的 Schema，第一个套得上的就是这次调用的重载；一个都套不上，报 `Overloaded torch operator invoked from Python failed to match any schema` |
| `torch.ops.aten.add.Tensor` | `OpOverload` | Operator Table 里的一行 | 不再挑选，直接进 Dispatcher |
| `torch.ops.aten.relu.default` | `OpOverload` | 重载名为空串的那一行 | 同上；`.default` 是空串重载名在 Python 里的写法 |

Table: torch.ops 下的两级名字：OpOverloadPacket 与 OpOverload

**例子**：`x`、`y` 是两个 Tensor。

```python title="OpOverloadPacket 与 OpOverload"
torch.ops.aten.add                   # <OpOverloadPacket(op='aten.add')>
torch.ops.aten.add(x, y)             # 套 Schema，选中 add.Tensor
torch.ops.aten.add.Tensor(x, y)      # 直接指定 add.Tensor
torch.ops.aten.add.out(x, y, out=o)  # 直接指定 add.out
torch.ops.myops.scale.default(x, 2.0)
```

**说明**：

- 「按顺序套 Schema」在 `torch/csrc/jit/python/pybind_utils.cpp` 的 `getOpWithStack` 里：对每个重载调一次 `createStackForSchema`，类型对不上就抛 `schema_match_error`，换下一个；
- `OpOverloadPacket.overloads()` 列出这个名字下的全部重载名，空串显示成 `default`。`aten::add` 名下除了上表四个，还有 TorchScript 为 Python 的列表、整数等登记的几个（如 `add.t`），所以列表比上表长；
- 编译器记录的是具体的重载：Dynamo、AOTAutograd 产出的 FX Graph 里，算子节点的 `target` 是 `OpOverload`（`aten.add.Tensor`），不是 `OpOverloadPacket`，所以图里的每个节点都对应 Operator Table 里确定的一行（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）；
- `torch.add(x, y)` 不经过 `torch.ops`，它的重载由 Python Binding 选（第六章）。

### 5. 为什么 alias 和 mutability 语义重要？

如果一个算子会修改输入，Autograd、编译器和调用者都必须知道哪个输入被修改、哪个输出与哪个输入共享存储：

```python title='add_ 与 + 的 alias / mutability 区别'
x.add_(y)     # 修改 x，其他 view 可见变化，backward 需要检查版本
z = x + y     # 不修改 x，分配新 Storage
```

Schema 中的 alias 标注（如 `Tensor(a!)`）是 Autograd 版本检查、编译器安全重排和内存复用的共同基础。

### 6. 导数声明：`derivatives.yaml`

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

### 7. 自定义算子：`torch.library`

以上都是原生算子。原生算子之外，开发者可以通过 `torch.library`（Python）或 `TORCH_LIBRARY`（C++）定义新算子：

```python title='用 torch.library 定义 myops::scale'
import torch

lib = torch.library.Library("myops", "DEF")
lib.define("scale(Tensor x, float alpha) -> Tensor")
```

它与 YAML 声明进入同一个 Operator Table，遵守同一套 Schema 语法。因此“定义层 = YAML”是不完整的说法：YAML 是原生算子的定义入口，`torch.library` 是扩展算子的定义入口，二者定义的算子在运行态没有区别。这是[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)的起点。
定义完成后，开发者还需要告诉 Dispatcher：在哪个 Key 下，用哪个函数实现这个 Schema。这是下一步：注册。

## 三、开发态（2）：注册实现到 DispatchKey

### 1. DispatchKey：实现被挂在哪个槽位上

开发者注册实现时，需要指定它服务于哪个 **DispatchKey**。DispatchKey 分三类：

| 类别 | 例子 | 开发者视角 |
|---|---|---|
| Backend key（后端 Key） | CPU、CUDA、Meta、XLA、MPS、PrivateUse1 | 为哪种设备 / 后端提供计算数值的实现 |
| Functionality key（功能 Key） | AutogradCPU、AutogradCUDA、ADInplaceOrView、Functionalize、Python、FuncTorchBatched（vmap） | 为一种横切能力提供实现。这类实现不计算数值：做完自己的事（如记录反向节点）后再次分发，像包在后端实现外面的一层，所以下文把它叫作「包装」，例如「Autograd 包装」 |
| Alias key（别名 Key） | CompositeImplicitAutograd、CompositeExplicitAutograd | 不对应表里的某一个槽位，而是一组 Key 的代称。注册到它上面的实现会被填进这一组里每个还空着的槽位，所以写一次、各后端都有（怎样展开见[第 5 节](#5-别名-key-怎样展开成格子)） |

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
    if (idx == -1) [[unlikely]] { reportError(ks.highestPriorityTypeId()); }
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

### 5. 别名 Key 怎样展开成格子

别名 Key 在 `dispatchTable_` 里没有下标。往别名 Key 上注册，实现只进 `kernels_` 账本；`updateDispatchTable_` 重算每个运行态槽位时，才按下表把它展开到一组 Key 上（`c10/core/DispatchKeySet.cpp` 的 `getRuntimeDispatchKeySet`）：

| 别名 Key | 展开到哪些 Key | 源码里的集合 | 谁往上注册 |
|---|---|---|---|
| `CompositeExplicitAutogradNonFunctional` | 后端 Key，但不含 XLA、Lazy 这类只接受函数式算子的后端 | `non_functional_backend_dispatch_keyset` | Codegen：写了 `structured_delegate:` 的算子（v2.16.0 有 391 个，`add.Tensor`、`mm` 都是）自动得到一份，函数体是「推导输出，需要时分配，再调对应的 `.out` 算子」 |
| `CompositeExplicitAutograd` | 所有后端 Key：CPU、CUDA、Meta、PrivateUse1 等 | `backend_dispatch_keyset` | `native_functions.yaml` 里写了 `CompositeExplicitAutograd:` 的算子 |
| `CompositeImplicitAutograd` | 所有后端 Key，加上所有 Autograd Key（AutogradCPU、AutogradCUDA 等） | `math_dispatch_keyset` = `backend_dispatch_keyset` ∪ `autograd_dispatch_keyset` | 写了 `CompositeImplicitAutograd:` 的算子，以及**没写 `dispatch`** 的算子 |
| `Autograd` | 所有 Autograd Key | `autograd_dispatch_keyset` | Codegen：按 `derivatives.yaml` 生成的 Autograd 包装注册在这里，不是逐个 AutogradCPU、AutogradCUDA 注册 |

Table: 四个别名 Key 各展开到哪些 Key（PyTorch v2.16.0）

一个槽位可能同时被几处覆盖到，取哪一个由 `OperatorEntry::computeDispatchTableEntryWithDebug`（`aten/src/ATen/core/dispatch/OperatorEntry.cpp`）按固定顺序决定：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个运行态槽位取哪个实现：自己注册的优先，再依次看别名 Key，最后是 fallback
flowchart TB
    S["<b>槽位 K</b><br/>例如 CUDA 或 AutogradCUDA"] --> D1{"K 上自己注册了实现？"}
    D1 -->|"有"| R1["<b>用它</b><br/>别名 Key 不覆盖"]
    D1 -->|"没有"| D2{"K 是后端 Key，且注册了 Explicit（先看 NonFunctional，再看 CompositeExplicitAutograd）？"}
    D2 -->|"是"| R2["<b>用 Explicit 的实现</b>"]
    D2 -->|"否"| D3{"注册了 CompositeImplicitAutograd？"}
    D3 -->|"是，K 是后端 Key"| R3["<b>用 Implicit 的实现</b>"]
    D3 -->|"是，K 是 Autograd Key"| D4{"K 对应的后端 Key 上有自己的实现，或注册了 Explicit？"}
    D4 -->|"都没有"| R3
    D4 -->|"有"| D5
    D3 -->|"否"| D5{"K 是 Autograd Key，且 Autograd 上有 Codegen 的包装？"}
    D5 -->|"是"| R5["<b>用 Autograd 包装</b>"]
    D5 -->|"否"| R6["<b>fallback 或空</b><br/>空槽位调用时报 NotImplementedError"]
```

**说明**：

- 第一条保证**后端单独注册的格不被覆盖**：一个算子既有 CUDA 专用 Kernel、又挂了 Composite 实现，CUDA 格里仍是专用 Kernel，别名 Key 只填空着的格；
- 注册了 `CompositeImplicitAutograd` 的算子，Autograd 格也被它填上：调用直接进 Composite 的函数体，函数体里的子算子各自经过 Autograd 记录反向，所以不用另写反向公式。但如果对应的后端格有专用 Kernel，Autograd 格就不能再用 Composite 的函数体，否则专用 Kernel 永远不会被走到，这时退到 Codegen 注册在 `Autograd` 上的包装；
- `CompositeExplicitAutograd` 不碰 Autograd 格，所以这类算子要在 `derivatives.yaml` 里写反向公式（[第四章「Composite」一节](#6-composite用组合代替重写)的 `embedding` 就是）；
- `CompositeExplicitAutogradNonFunctional` 排在 `CompositeExplicitAutograd` 前面，图里合成了一格。树内后端在 `add.Tensor` 上有自己注册的 Kernel，用不到它；一块什么都没注册的新硬件，`add.Tensor` 的格子里填的就是它（[第十章](#5-缺的算子privateuse1-槽位怎样填回退-cpu-的代价)）；
- 图里略去了两个少用的别名 Key：`CompositeImplicitAutogradNestedTensor`、`FuncTorchBatchedDecomposition`。

**例子**：三个算子在 `native_functions.yaml` 里的 `dispatch` 写法不同，展开后的四个槽位是：

| 算子 | `dispatch` 写法 | CPU | CUDA | AutogradCPU | AutogradCUDA |
|---|---|---|---|---|---|
| `add.Scalar` | `CompositeExplicitAutograd: add` | `add`（Explicit 展开） | `add`（Explicit 展开） | Autograd 包装（`derivatives.yaml` 里有 `add.Scalar`） | Autograd 包装 |
| `softmax.int` | 不写 | `softmax`（Implicit 展开） | `softmax`（Implicit 展开） | `softmax`（Implicit 展开） | `softmax`（Implicit 展开） |
| `_fused_rms_norm` | `CUDA: _fused_rms_norm_cuda`<br/>`MPS: _fused_rms_norm_mps`<br/>`XPU: _fused_rms_norm_xpu`<br/>`CompositeImplicitAutograd: rms_norm_composite` | `rms_norm_composite`（Implicit 展开） | `_fused_rms_norm_cuda`（自己注册的，不被覆盖） | `rms_norm_composite`（CPU 格没有自己的实现） | Autograd 包装（CUDA 格有专用 Kernel） |

Table: 三个算子展开后的 Operator Table（PyTorch v2.16.0，节选四列）

**说明**：

- `_fused_rms_norm` 一行把几条规则都用上了：CUDA 上走专用 Kernel，反向由 Autograd 包装按 `derivatives.yaml` 的公式记录；CPU 上没有专用 Kernel，前向和求导都借用 `rms_norm_composite` 的函数体，函数体里的 `pow`、`mean`、`rsqrt` 等各自分发；
- 这个展开发生在注册时，不在调用时。调用时 `lookup` 读到的已经是展开后的函数指针，和 CUDA 格里自己注册的实现没有区别；
- 别名 Key 展开的结果对编译器也有影响：AOTAutograd 追踪时，按上表 Autograd 格会落到 Implicit 函数体的算子（`softmax.int`、CPU 上的 `_fused_rms_norm`）被展开成子算子；Explicit 和后端 Key 上的实现，只有分解表里登记了分解才被拆开，否则保留成一个节点。`_fused_rms_norm` 在 `torch/_decomp` 的核心分解表里有一条，所以交给 Inductor 时 CUDA 上的它也被拆开（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html#4-词汇下降与函数化)的「词汇下降与函数化」一节）。

### 6. 没有注册会怎样

如果某个 Key 下没有注册实现，运行时会报类似的错误：

```text title='Key 下没有实现时的 NotImplementedError'
NotImplementedError: Could not run 'myops::scale' with arguments from the 'CUDA' backend.
```

或者落到该 Key 的 fallback（例如新硬件后端注册的 CPU fallback，见[第十章](#5-缺的算子privateuse1-槽位怎样填回退-cpu-的代价)）。这是自定义算子和新后端适配中最常见的一类错误，根因在开发态的注册，而不在运行态的调用。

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

下面是前两种来源在 v2.16.0 里的真实代码。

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
  dispatch:
    Meta: add_Tensor_meta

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
- 注册时，CPU / CUDA 槽位填的是「meta + impl」拼成的函数。Meta 槽位在多数 Structured Kernel 上由 Codegen 填一个只跑 meta 的函数；`add.Tensor` 自己写了 `Meta: add_Tensor_meta`（`BinaryOps.cpp`），填的是这个手写函数，它同样只推导 shape 和 dtype，多出来的是对符号 shape（编译器追踪时用）的快速路径。本文用 `at::native::add` 和 `add_meta` 这两个示意名指代 CPU / CUDA 槽位和 Meta 槽位上的函数，源码里搜不到这两个名字；表的结构、注册和分发的过程与真实情况相同。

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

`host_softmax` 里这样的 launch 有十几处：`dim_size` 很小时走 `dispatch_softmax_forward`，一行的元素分到每个线程只有几个时用 `cunn_SoftMaxForwardReg`（全放在寄存器里），行能放进共享内存时用 `cunn_SoftMaxForwardSmem`，`dim` 不是最后一维（`inner_size` 不为 1）时用 `cunn_SpatialSoftMaxForward`。它们算的是同一件事，上面留的是最一般的一个。Kernel 本身也在这个文件里：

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
    std::numeric_limits<accscalar_t>::lowest());
  accscalar_t max_k = blockReduceWarp<Max, accscalar_t>(sdata, threadMax,
    Max<accscalar_t>(), std::numeric_limits<accscalar_t>::lowest());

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
  // ...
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
  auto handle = at::cuda::getCurrentCUDABlasHandleWithWorkspace();
  // ...
  cublasOperation_t opa = detail::cublasOpFromChar(transa);
  cublasOperation_t opb = detail::cublasOpFromChar(transb);
  detail::cublasAdjustLdLevel3(transa, transb, m, n, k, &lda, &ldb, &ldc);
  GEMM_CHECK_ARGVALUES(float);
  auto compute_type = CUBLAS_COMPUTE_32F;
  // ...
  // !ref mm-gemmex +3
  TORCH_CUDABLAS_CHECK(cublasGemmEx(
      handle, opa, opb, m, n, k, &alpha, a, CUDA_R_32F, lda,
      b, CUDA_R_32F, ldb, &beta, c, CUDA_R_32F, ldc,
      compute_type, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
```

PyTorch 的源码到 [`cublasGemmEx`](#mm-gemmex) 为止：输入、输出和中间计算的类型各由一个参数指定，这里都是 32 位浮点。矩阵乘的 Kernel 在 `libcublas` 里，由库自己 launch，PyTorch 源码里搜不到。例子里三个 Tensor 都是连续布局，传给它的 `a`、`b`、`c` 就是它们的数据指针，没有经过拷贝。

`x @ w` 和 `torch.matmul` 最后也到这里：`matmul` 是 Composite 实现，两个输入都是二维时它调的就是 `tensor1.mm(tensor2)`（`aten/src/ATen/native/LinearAlgebra.cpp` 的 `_matmul_impl`）。

### 6. Composite：用组合代替重写

Composite 实现用已有算子表达新算子的语义。它的收益是所有后端自动获得支持、Autograd 自动可用（因为子算子都可导）；代价是额外的中间 Tensor、更多 Kernel launch、编译器融合机会变化。

[第 4 节](#4-直接-kernel_softmax-在-cuda-上)的 `torch.softmax(x, dim=-1)` 对应的算子是 `softmax.int`。它在 `native_functions.yaml` 里没有写 `dispatch`，这种情况下实现被注册到别名 Key `CompositeImplicitAutograd`。实现本身不碰数据：

```cpp title='aten/src/ATen/native/SoftMax.cpp 里 softmax 的 Composite 实现（长行已折行）'
Tensor softmax(const Tensor& input_, const int64_t dim_,
               std::optional<ScalarType> dtype) {
  auto result = [&]() {
    if ((input_.is_cuda() || input_.is_xpu())
        && input_.scalar_type() == ScalarType::Half && dtype == ScalarType::Float){
        return at::_softmax(input_, dim_, true);
    } else {
        Tensor converted = dtype.has_value() ? input_.toType(dtype.value()) : input_;
        // !ref cs-call
        return at::_softmax(converted, dim_, false);
    }
  }();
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
| Autograd 包装与反向函数 | 开发者自己提供反向（[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)） |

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

Python Binding 负责参数解析：生成的绑定函数用 `PythonArgParser` 把实参与这个名字下各个 overload 的签名逐个比对，选中一个（有 `out=` 就是 `add.out`，否则是 `add.Tensor`；`add.Scalar` 不生成 Python 绑定，`torch.add(x, 1)` 里的 `1` 被包成 0 维 Tensor 走 `add.Tensor`），把 Python 对象转换为 C++ 的 Tensor handle 和 Scalar，并填上默认参数；都对不上就在这里抛 `TypeError`。它不复制 Tensor 数据，只传递引用。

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

Dispatcher 收集所有输入 Tensor 的 DispatchKey，并合并当前线程的全局状态（是否在 tracing、是否有 Python Dispatch 模式、是否在 `inference_mode` 中），得到本次调用的 **DispatchKeySet**。它由四个集合经三步位运算得到（`DispatchKeyExtractor.h` 的 `getDispatchKeySetFromRawDispatchKeySet`）：

```text title='DispatchKeySet 的三步合并'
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

{% include anim.html name="pytorch-dispatcher-and-operator-system-add-dispatch-steps" title="z = x + y 的三步位运算、两次查表与再次分发的逐步演示（只画用到的 7 个位和 dispatchTable_ 里用到的槽位），最后对比 inference_mode" %}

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
  c10::intrusive_ptr<AddBackward0> grad_fn;
  if (compute_requires_grad(self, other)) {
    // !ref wrap-new +2
    grad_fn = c10::make_intrusive<AddBackward0>();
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

表里 `inference_mode` 那几行按 `x`、`y` 在 `inference_mode` 之外创建来算。在 `inference_mode` 里创建的 Tensor 本身就不带 AutogradCUDA 和 ADInplaceOrView（`TensorImpl.cpp` 的构造函数在 `inference_mode` 下不加这两个 Key），合并结果是 `{BackendSelect, CUDA}`，掩掉 fallthrough 后同样只剩 `{CUDA}`。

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

Codegen 给 Meta 槽位生成的函数没有 `op.impl` 这一句，其余相同（`add.Tensor` 的 Meta 槽位是手写的 `add_Tensor_meta`，见[第四章](#1-实现入口被注册的那个函数)）。

### 2. meta：TensorIterator 定出遍历方案

上一章的例子两个输入 shape 相同，看不出遍历方案的作用。这里换成 CPU 上的广播加法：

```python title='(2, 3) 加 (3,) 的广播加法'
x = torch.ones(2, 3)
y = torch.ones(3)
z = x + y
```

meta 函数配置 TensorIterator 时，把 `(2,3)` 与 `(3)` 对齐，让 `y` 以 stride 为 0 的方式参与遍历（不复制数据，与[《Tensor 与内存布局》第十一章「Broadcasting：不复制数据的逻辑扩展」](/pytorch-tensor-and-memory-layout.html#十一broadcasting不复制数据的逻辑扩展)里的 `expand()` 同机制）。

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
| Meta | 只推导元数据，返回没有数据的 Tensor | 不会 | [第四章「Meta 实现」](#7-meta-实现为什么也要写) |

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

这次调用最后落到 Meta 槽位。`add.Tensor` 在这一格登记的是手写的 `add_Tensor_meta`（[第四章「实现入口」](#1-实现入口被注册的那个函数)）：它按两个输入的 shape 和 dtype 算出广播后的输出 shape `(2, 3)` 和 dtype，构造一个只有元数据、没有数据的 Tensor 返回。没有遍历，不 launch Kernel。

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
| 自定义后端未注册 `add` | `{AutogradPrivateUse1, PrivateUse1}` | Autograd 包装后再分发到 PrivateUse1 → 自动生成的默认实现 → 再调 `add.out`，在它的 PrivateUse1 上 fallback 或 `NotImplementedError`（第十章） |

Table: 不同上下文下的 DispatchKeySet 与路径

表里写的是掩掉 fallthrough 之后真正用来查表的集合：每个普通 Tensor 自带的 ADInplaceOrView 和 TLS 加进来的 BackendSelect 对 `add` 都是 fallthrough，所以都不出现。

开发态填好的表不变，变化的只是运行态查到的槽位。

### 4. 这是一条概念路径

上面的流程用于建立心智模型。真实调用栈还可能包含 Functionalization、Python Dispatch、boxed fallback、编译模式下的图捕获等。但两个维度的职责边界是稳定的：

> **开发者定义契约、注册实现、编写 Kernel，Codegen 粘合；用户从入口进入，Dispatcher 查表选路，选中的实现执行。Operator Table 是两者的交汇点。**

## 十、新硬件怎样接进算子系统：PrivateUse1

[第九章「换一个上下文」](#3-换一个上下文)的最后一行是一块自定义后端：`x`、`y` 的 KeySet 是 `{AutogradPrivateUse1, PrivateUse1}`，`add` 在 PrivateUse1 上没有注册 kernel，走到 `add.out` 时回退或报 `NotImplementedError`。这一章把这一行展开：同一行 `z = x + y`，`x`、`y` 放在一块 PyTorch 源码里没有的加速卡上。

> **一块 PyTorch 源码里没有的加速卡，要往哪些表里登记什么，`x + y` 才能在它上面跑？缺的算子又怎么办？[^q1]**

贯穿本章的例子是 PyTorch v2.16.0 源码树里的参考后端 OpenReg（`test/cpp_extensions/open_registration_extension/torch_openreg/`）。它自带一个用 CPU 内存模拟「像 CUDA 一样的设备」的小运行时库 `libopenreg`，目的不是算得快，而是按真实加速卡的方式把接入的每条路径都走一遍，并在 PyTorch 的 CI 里测住。装好它之后：

```python title="本章的例子：x + y 放到 OpenReg 设备上"
import torch                         # 装了 torch_openreg 包，import torch 时自动加载它
x = torch.randn(2, 3).to("openreg")
y = torch.randn(2, 3).to("openreg")
z = x + y
```

### 1. 一块卡拿到 DispatchKey 的三种方式

[第三章](#1-dispatchkey实现被挂在哪个槽位上)说过，后端 Key 决定数值由谁来算。已经能用的几种 GPU 拿到后端 Key 的方式各不相同：

| 硬件 | Python 设备名 | 张量的后端 Key | kernel 在哪里 |
|---|---|---|---|
| NVIDIA GPU | `cuda` | CUDA | 树内 `aten/src/ATen/native/cuda/` 等，编进 `libtorch_cuda` |
| AMD GPU（[ROCm](# "tip: Radeon Open Compute，AMD 的 GPU 软件栈，对应 NVIDIA 的 CUDA") 构建） | `cuda` | CUDA | 同一份 CUDA 源码经 hipify 改写成 [HIP](# "tip: AMD 的类 CUDA 编程接口，ROCm 用它") 后编译，注册在 CUDA Key 上 |
| Intel GPU | `xpu` | XPU | 树内 Key：`native_functions.yaml` 里约 800 条声明写了 XPU 的实现。`mm` 这类调 oneDNN 的在树内 `aten/src/ATen/native/mkldnn/xpu/`，其余 kernel 在 torch-xpu-ops 仓库，构建时按 `third_party/xpu.txt` 记的版本（v2.16.0 是分支 `release/2.16`）拉下来一起编译 |
| 新加速卡 | 改名后的名字，如 `openreg` | PrivateUse1 | 设备扩展包里，`import` 时注册 |

Table: 几种硬件拿到后端 Key 的方式（PyTorch v2.16.0）

**说明**：

- **ROCm 借用 CUDA 的 Key**：源码注释管这叫「HIP masquerading as CUDA」（`aten/src/ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h`）。用户照样写 `x.cuda()`，张量的 `DeviceType` 报的是 CUDA。后端位里虽然有一个 HIP 位，ROCm 构建出来的张量不用它。
- **XPU 是树内 Key**：要改 PyTorch 本身——`c10` 的枚举、`native_functions.yaml`、构建脚本、CI。这条路要上游合入，发布节奏跟着 PyTorch 走。
- **PrivateUse1 是预留的空位**：`c10/core/DispatchKey.h` 的 16 个后端位依次是 CPU、CUDA、HIP、XLA、MPS、IPU、XPU、HPU、VE、Lazy、MTIA、MAIA、PrivateUse1、PrivateUse2、PrivateUse3、Meta，PrivateUse1 排第 12 号（从 0 数）。它在 `native_functions.yaml` 里一次都没出现，树内没有任何 kernel 为它注册。把[第七章位图](#2-合并-dispatchkeyset)里的 CUDABit 换成 PrivateUse1Bit，就是 openreg 张量的 KeySet：`{AutocastPrivateUse1, AutogradPrivateUse1, ADInplaceOrView, PrivateUse1}`。
- **一个进程只有一个 PrivateUse1 后端**：`torch.utils.rename_privateuse1_backend("openreg")` 把 PrivateUse1 改名，C++ 侧的 `c10::register_privateuse1_backend`（`c10/core/DeviceType.cpp`）只允许设一次，也不许取 `cpu`、`cuda`、`hip`、`mps`、`xpu`、`mtia` 这些树内名字。改名之后 `torch.device("openreg")`、`"openreg:0"` 这样的字符串才能解析。

**新加速卡不改 PyTorch 一行源码就能接入，靠的是 PrivateUse1 这一列空槽位：表的形状在 PyTorch 里定好，内容由设备扩展在运行时填。**

### 2. 设备扩展在 import 时登记的东西

`torch_openreg` 包被导入时，它的共享库里的静态对象和 Python 代码往 PyTorch 的几张进程级登记表里写入自己的东西：

| 类别 | 登记什么 | OpenReg 的写法 | 写进哪里 |
|---|---|---|---|
| 设备名 | PrivateUse1 改名 | `torch.utils.rename_privateuse1_backend("openreg")` | `c10` 的 `privateuse1_backend_name` |
| 设备运行时 | 切换设备、stream、event | `C10_REGISTER_GUARD_IMPL(PrivateUse1, OpenRegGuardImpl)` | `device_guard_impl_registry[PrivateUse1]` |
| ^^ | 设备内存分配器 | `REGISTER_ALLOCATOR(c10::DeviceType::PrivateUse1, &g_allocator)` | `allocator_array[PrivateUse1]` |
| ^^ | 初始化、随机数生成器、锁页内存等钩子 | `at::RegisterPrivateUse1HooksInterface(new OpenRegHooksInterface())` | `privateuse1_hooks` 指针，只能注册一次 |
| 算子 | ATen 算子在这块卡上的实现 | `TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)` 里的 `m.impl` | 各 `OperatorEntry` 的 PrivateUse1 槽位 |
| ^^ | 没实现的算子的兜底 | `TORCH_LIBRARY_IMPL(_, PrivateUse1, m)` 里的 `m.fallback` | `Dispatcher` 的 `backendFallbackKernels_` |
| ^^ | 按 [stub](# "tip: DispatchStub：ATen 里按设备类型存函数指针的小表。abs 这类 TensorIterator 算子的通用实现最后调 abs_stub(device_type, iter)，设备扩展只填这一个指针就能复用外层的类型提升和输出分配") 写的内置算子 | `REGISTER_PRIVATEUSE1_DISPATCH(abs_stub, &wrapper_abs_stub)` | `abs_stub` 里 PrivateUse1 的函数指针 |
| Python 前端 | `torch.openreg` 模块 | `torch._register_device_module("openreg", torch_openreg.openreg)` | `torch` 模块的属性 |
| ^^ | `Tensor.openreg()`、`Tensor.is_openreg`、`Module.openreg()` 等 | `torch.utils.generate_methods_for_privateuse1_backend(for_storage=True)` | 打到 `torch.Tensor`、`nn.Module`、`TypedStorage` 等类上 |
| 分布式 | 通信后端 `occl` | `torch.distributed.Backend.register_backend("occl", …, devices=["openreg"])` | `Backend` 类的登记表 |
| 编译 | Dynamo 的设备接口与一个只整理图的编译后端（[第 6 节](#6-与-torchcompile-的设备接口)） | `torch_openreg/compiler.py` 里的 `register_interface_for_device`、`register_backend` | `torch._dynamo` 的登记表 |
| 自动加载 | `import torch` 时导入扩展 | `setup.py` 里 entry point 组 `torch.backends` | 包的安装元数据 |

Table: OpenReg 在 import 时登记的内容（PyTorch v2.16.0）

Python 侧的登记在 `torch_openreg/__init__.py`：

```python title="torch_openreg/__init__.py：Python 侧的登记（v2.16.0，节选）"
# !ref pu1-so
import torch_openreg._C
import torch_openreg.compiler
import torch_openreg.openreg

# !ref pu1-rename
torch.utils.rename_privateuse1_backend("openreg")
torch._register_device_module("openreg", torch_openreg.openreg)
# !ref pu1-methods
torch.utils.generate_methods_for_privateuse1_backend(for_storage=True)
# ...（torch.distributed 可用时登记通信后端 occl）


def _autoload():
    # It is a placeholder function here to be registered as an entry point.
    pass
```

**说明**：

- [导入 `_C`](#pu1-so) 会加载 `libtorch_openreg` 等共享库，表里「设备运行时」「算子」两类登记都是宏展开出的静态对象，在这一刻执行，和[第三章](#3-自定义算子的注册torch_library_impl)讲的 `TORCH_LIBRARY_IMPL` 是同一个机制；
- [改名与注册模块](#pu1-rename)之后，`torch.openreg.device_count()`、`torch.openreg.set_device()` 这类调用转到 `torch_openreg.openreg` 里的同名函数，autocast、随机数种子等通用代码也按名字到这个模块里找函数；
- [生成便捷方法](#pu1-methods)是给 `torch.Tensor`、`nn.Module` 等类打上 `openreg()`、`is_openreg` 这些属性，本质是 `self.to(device="openreg:N")` 的包装；`for_storage` 默认是 `False`，OpenReg 显式打开。

最后一行的 `_autoload` 是空函数，作用是让 `setup.py` 能把它登记成 entry point。`import torch` 接近末尾处（`torch/__init__.py`）会遍历 `torch.backends` 组里的所有 entry point，逐个 `load()` 并调用；`load()` 导入 `torch_openreg` 包，上面的登记就全部发生了。所以用户代码里不用写 `import torch_openreg`。环境变量 `TORCH_DEVICE_BACKEND_AUTOLOAD` 默认是 `"1"`；某个扩展加载失败时抛 `RuntimeError`，整个 `import torch` 跟着失败，错误信息里提示用 `TORCH_DEVICE_BACKEND_AUTOLOAD=0` 关掉自动加载。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：import torch 时设备扩展的加载顺序：entry point 导入扩展包，静态初始化写 c10 与 Dispatcher 的登记表，Python 代码再改名、注册模块
flowchart TB
    IT["<b>import torch</b><br/>• 加载 libtorch，树内算子填好 CPU / CUDA 等列<br/>• 接近末尾处调 _import_device_backends()"]
    EP["<b>遍历 entry point 组 torch.backends</b><br/>torch_openreg = torch_openreg:_autoload"]
    SO["<b>导入 torch_openreg._C：静态初始化</b><br/>• C10_REGISTER_GUARD_IMPL → Guard 登记表<br/>• REGISTER_ALLOCATOR → 分配器登记表<br/>• RegisterPrivateUse1HooksInterface → 钩子<br/>• TORCH_LIBRARY_IMPL(aten, PrivateUse1) → 各算子的 PrivateUse1 槽位<br/>• TORCH_LIBRARY_IMPL(_, PrivateUse1) → backend fallback"]
    PY["<b>执行 torch_openreg/__init__.py</b><br/>• rename_privateuse1_backend(&quot;openreg&quot;)<br/>• _register_device_module<br/>• generate_methods_for_privateuse1_backend"]
    CALL["<b>调用 _autoload()</b><br/>空函数，import torch 返回"]
    USER["<b>用户代码</b><br/>torch.randn(2, 3).to(&quot;openreg&quot;)"]
    IT --> EP
    EP -- "entry_point.load()" --> SO
    SO --> PY --> CALL --> USER
```

登记完成后，进程里和 PrivateUse1 有关的几张表是下面这样。左边是 `c10` 里按 `DeviceType` 下标的两个数组，右边是 Dispatcher 里几个算子的 PrivateUse1 槽位：

![加载 torch_openreg 之后各登记表里 PrivateUse1 那一格：c10 的 Guard 与分配器数组、钩子与设备名，Dispatcher 里各算子的 PrivateUse1 槽位与 backendFallbackKernels_](/img/in-post/pytorch-dispatcher-privateuse1-registries.svg)

**说明**：

- **两个数组的下标是 `DeviceType`，不是 DispatchKey**：`DeviceType::PrivateUse1` 的值是 20，CPU 是 0、CUDA 是 1、XPU 是 12。ROCm 构建里 `HIPGuardImplMasqueradingAsCUDA` 写进的是下标 1 那一格，这就是「借用 CUDA」在数据结构上的样子。
- **槽位里的东西有三种来源**：`empty.memory_format`、`view`、`_copy_from` 是 OpenReg 直接注册的 kernel；`_to_copy`、`add.Tensor` 的格子是别名 Key 展开时填上的，设备扩展什么也不用做：前者是树内写的 `CompositeExplicitAutograd` 实现，后者是 Codegen 自动生成的 `CompositeExplicitAutogradNonFunctional` 实现，它不算数值，只负责分配输出、再调 `add.out`；`add.out` 两样都没有，这一格复制的是 `backendFallbackKernels_` 里的 `wrapper_cpu_fallback`。
- **`sub.Tensor` 是单个算子的回退**：OpenReg 用 `m.impl("sub.Tensor", ...)` 把同一个回退函数注册成 `sub.Tensor` 自己的 kernel，效果相同，来源算「直接注册」。

> [!NOTE] Java 经验参照：JDBC 驱动的自动加载
> entry point 自动加载和 JDBC 4.0 的驱动加载是同一个套路：驱动 jar 在 `META-INF/services/java.sql.Driver` 里登记实现类，`DriverManager` 初始化时用 `ServiceLoader` 把它们都加载一遍，驱动类的静态初始化块调用 `DriverManager.registerDriver` 把自己登记进去；用户代码只写 `getConnection("jdbc:…")`，按 URL 前缀选驱动，就像这里按设备名选后端。不同在出错的处理：`DriverManager` 吞掉单个驱动加载时的异常，其余驱动照常可用；PyTorch 让 `import torch` 直接失败。

### 3. 设备运行时：Guard、Allocator 与钩子

算子 kernel 之外，PyTorch 的通用代码还要能在这块卡上切换当前设备、分配内存、管理 stream 和 event。这些操作 PyTorch 不知道怎么做，只知道去 `device_guard_impl_registry[DeviceType]` 和 `allocator_array[DeviceType]` 里取一个实现来调用。最小算子集合里的 `empty.memory_format` 把这两张表都用上了：

```cpp title="torch_openreg/csrc/aten/native/Minimal.cpp：empty_memory_format（v2.16.0，节选）"
at::Tensor empty_memory_format(
    c10::IntArrayRef size,
    std::optional<c10::ScalarType> dtype_opt,
    std::optional<c10::Layout> layout_opt,
    std::optional<c10::Device> device_opt,
    std::optional<bool> pin_memory_opt,
    std::optional<c10::MemoryFormat> memory_format_opt) {
  const auto device = c10::device_or_default(device_opt);
  const auto dtype = c10::dtype_or_default(dtype_opt);
  TORCH_CHECK(device.is_privateuseone());
  // ...（检查 layout 是 Strided、不要求锁页内存）
  // !ref emp-guard
  const c10::DeviceGuard device_guard(device);
  // !ref emp-keys
  constexpr c10::DispatchKeySet pu1_dks(c10::DispatchKey::PrivateUse1);
  // !ref emp-alloc
  auto allocator = at::GetAllocator(at::kPrivateUse1);
  // !ref emp-generic +1
  return at::detail::empty_generic(
      size, allocator, pu1_dks, dtype, memory_format_opt);
}
```

**说明**：

- [`DeviceGuard`](#emp-guard) 是通用代码，构造时按 `device.type()` 到 `device_guard_impl_registry` 里取出 `OpenRegGuardImpl`，调它的 `exchangeDevice` 把当前设备切到 `device`，析构时切回去；
- [这个 KeySet](#emp-keys) 就是新张量的后端 Key：`empty_generic` 用它构造 `TensorImpl`，构造函数再按后端补上 AutogradPrivateUse1、AutocastPrivateUse1 和 ADInplaceOrView（[第七章](#1-输入-tensor-自带的-keyset)）。张量的 KeySet 从这里来；
- [`GetAllocator`](#emp-alloc) 读 `allocator_array[PrivateUse1]`，得到 `OpenRegDeviceAllocator`。它的 `allocate(nbytes)` 先问运行时当前是哪个设备，再在那个设备上分配；当前设备正是上一行的 Guard 切过去的，所以这两行的顺序不能颠倒；
- [`empty_generic`](#emp-generic) 是 ATen 里所有设备共用的建张量函数，CPU、CUDA 的 `empty` 也调它，只是传进去的分配器和 KeySet 不同。

`OpenRegGuardImpl` 要实现的 `DeviceGuardImplInterface` 不只管设备，还管 stream 和 event：`getStream` / `exchangeStream` 取和换当前 stream，`record` / `block` / `queryEvent` / `elapsedTime` 是 event 的记录、等待、查询和计时。`torch.Stream`、`torch.Event` 以及 Autograd 引擎在反向时切 stream，都通过这个接口调用，不分是哪种设备。钩子 `OpenRegHooksInterface` 补的是剩下的全局能力：`init` 惰性初始化、`getDefaultGenerator` 给出每个设备的随机数生成器（`torch.randn(..., device="openreg")` 要用）、`getPinnedMemoryAllocator` 给出锁页主机内存分配器。

### 4. 最小算子集合：只管内存，不做计算

PyTorch v2.16.0 的接入文档（`docs/source/accelerator/operators.md`）说内置算子「超过 3500 个（含变体）」，建议新设备先实现一个最小集合，其余的先靠回退。OpenReg 的 `OpenRegMinimal.cpp` 注册的正是这个集合：

```cpp title="torch_openreg/csrc/aten/OpenRegMinimal.cpp：最小算子集合与全局回退（v2.16.0，节选）"
TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("empty.memory_format", wrapper_empty_memory_format);
  m.impl("empty_strided", wrapper_empty_strided);
  m.impl("as_strided", wrapper_as_strided);
  m.impl("resize_", wrapper_resize_);
  m.impl("_reshape_alias", wrapper__reshape_alias);
  m.impl("_copy_from", wrapper__copy_from);
  m.impl("_copy_from_and_resize", wrapper__copy_from_and_resize);
  m.impl("_local_scalar_dense", wrapper__local_scalar_densor);
  m.impl("_has_compatible_shallow_copy_type",
         wrapper_has_compatible_shallow_copy_type);
  m.impl("set_.source_Tensor", wrapper_set_source_Tensor_);
  m.impl("set_.source_Storage", wrapper_set_source_Storage_);
  m.impl("set_.source_Storage_storage_offset",
         wrapper_set_source_Storage_storage_offsetset_);
  m.impl("view", wrapper_view);
}

TORCH_LIBRARY_IMPL(_, PrivateUse1, m) {
  m.fallback(
      torch::CppFunction::makeFromBoxedFunction<&wrapper_cpu_fallback>());
}
```

| 算子 | 作用 |
|---|---|
| `empty.memory_format`、`empty_strided` | 在设备上分配未初始化的张量，所有工厂函数的底层 |
| `as_strided`、`view`、`_reshape_alias` | 不分配内存的视图：同一块存储、新的 shape / stride / offset |
| `resize_` | 原地改形状，容量不够时重新分配 |
| `_copy_from`、`_copy_from_and_resize` | 跨设备拷贝，`Tensor.copy_` 与 `.to()` 的底层 |
| `_local_scalar_dense` | `.item()` 的底层，把一个元素取回 CPU |
| `_has_compatible_shallow_copy_type` | 回答「能不能让一个张量直接换用另一个张量的元数据和存储」，给 `x.data = y` 这类赋值用；OpenReg 固定返回 `true` |
| `set_.source_Tensor`、`set_.source_Storage`、`set_.source_Storage_storage_offset` | 让张量改指另一块存储 |

Table: PrivateUse1 设备的最小算子集合（PyTorch v2.16.0）

**这 13 个算子管的都是「内存在哪、怎么搬、怎么看」，没有一个做计算；计算全部交给最后那个回退。**

拿例子的第一行 `torch.randn(2, 3).to("openreg")` 看它们怎样被用到：

1. `.to(device)` 落到 `_to_copy`。`_to_copy` 在 `native_functions.yaml` 里是 `CompositeExplicitAutograd`，PrivateUse1 槽位里本来就有它，设备扩展不用管；
2. `_to_copy` 调 `at::empty_strided` 建目标张量，按 `device` 参数分发到 OpenReg 的 `wrapper_empty_strided`，走上一节的 Guard 和分配器；
3. 接着调 `r.copy_(self)`。`copy_` 也是 `CompositeExplicitAutograd`，它的实现发现目标设备不是 CPU / CUDA / MPS / XPU 这类树内设备，就转调 `at::_copy_from(src, self)`；
4. `_copy_from` 的两个参数一个在 CPU、一个在 openreg，KeySet 做 OR 后同时有 CPUBit 和 PrivateUse1Bit，按[第七章的优先级](#3-按优先级选-key查表)取到位号高的 PrivateUse1，进入 OpenReg 的 `wrapper__copy_from`，把数据搬上设备。

`libopenreg` 的「设备内存」其实是主机内存，所以 OpenReg 的 `_copy_from` 用 `at::from_blob` 把两边都看成 CPU 张量再拷；真实的卡在这里调自己运行时的 host → device 拷贝。

### 5. 缺的算子：PrivateUse1 槽位怎样填，回退 CPU 的代价

例子的第三行 `z = x + y`。按第七章，KeySet 是 `{AutogradPrivateUse1, PrivateUse1}`：先命中 AutogradPrivateUse1 槽位上的 Autograd 包装（Codegen 生成的包装注册在别名 Key `Autograd` 上，展开时每个 Autograd 后端 Key 都有一份），再分发到 PrivateUse1 槽位。这一格里是什么，在库加载时就由 `updateDispatchTable_` 算好了（[第三章](#4-operator-table-长什么样)的 `kernels_` 与 `dispatchTable_`）。它对 PrivateUse1 这一格依次看四处，取第一个有的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：库加载时 updateDispatchTable_ 怎样填一个算子的 PrivateUse1 槽位
flowchart TB
    S["<b>算子 X 的 PrivateUse1 槽位</b><br/>每次有库注册或注销时重算"]
    A{"X 在 PrivateUse1 上<br/>有直接注册吗"}
    B{"X 有 CompositeExplicitAutograd<br/>（含 NonFunctional）实现吗"}
    C{"X 有 CompositeImplicitAutograd<br/>实现吗"}
    F{"PrivateUse1 有<br/>backend fallback 吗"}
    K["<b>设备 kernel</b><br/>• 如 empty.memory_format、view<br/>• 在卡上算"]
    E["<b>树内的默认实现</b><br/>• 手写的，如 _to_copy、copy_<br/>• Codegen 自动生成的，如 add.Tensor：分配输出，再调 add.out<br/>• 内部调的 ATen 算子各自再分发"]
    D["<b>拆成更小的算子</b><br/>• 如 rms_norm<br/>• 普通状态下在 Autograd 那一格就已经展开"]
    P["<b>回退函数</b><br/>• OpenReg：wrapper_cpu_fallback<br/>• 如 add.out"]
    N["<b>报错</b><br/>NotImplementedError：Could not run … with arguments from the 'openreg' backend"]
    S --> A
    A -- "有" --> K
    A -- "没有" --> B
    B -- "有" --> E
    B -- "没有" --> C
    C -- "有" --> D
    C -- "没有" --> F
    F -- "有" --> P
    F -- "没有" --> N
```

**说明**：

- **顺序来自 `OperatorEntry::computeDispatchTableEntryWithDebug`**：直接注册 → `CompositeExplicitAutogradNonFunctional` / `CompositeExplicitAutograd` → `CompositeImplicitAutograd` → backend fallback → 报错。图里把前两种别名 Key 合成了一格。
- **`CompositeImplicitAutograd` 的算子在普通状态和 `no_grad` 下走不到 PrivateUse1 这一格**：它的实现同时填进 Autograd 各槽位，在 AutogradPrivateUse1 那一格就展开了。`inference_mode` 下 Autograd Key 被排除，直接取 PrivateUse1 这一格，里面填的是同一个函数，结果一样。以 `rms_norm` 为例：它展开后调 `_fused_rms_norm`；`_fused_rms_norm` 在 CUDA、MPS、XPU 上有专用 kernel，在 PrivateUse1 上没有，于是按自己的 `CompositeImplicitAutograd: rms_norm_composite` 再展开成 `pow`、`mean`、`add_`、`rsqrt`、`mul`，这些小算子在 OpenReg 上又各自落到回退。
- **`add.Tensor` 不直接走回退，回退的是 `add.out`**：`add.Tensor` 在 `native_functions.yaml` 里写着 `structured_delegate: add.out`，Codegen 除了给 CPU、CUDA 等树内后端生成 kernel，还给它生成一份注册在 `CompositeExplicitAutogradNonFunctional` 上的默认实现（`torchgen/dest/register_dispatch_key.py`），展开时填进了 PrivateUse1 这一格。默认实现先跑 meta 函数定出 shape 和 dtype，用 `empty` 在设备上分配输出 `out`，再调 `at::add_outf(x, y, 1, out)`。Codegen 不为 `add.out` 生成默认实现，它的 PrivateUse1 格子里才是 backend fallback。所有带 `structured_delegate` 的算子（`mul.Tensor`、`mm` 等）都是这样。

OpenReg 的回退函数先查一张黑名单，名单里的算子直接报错，其余的交给 PyTorch 提供的 `at::native::cpu_fallback`（`aten/src/ATen/native/CPUFallback.cpp`）：

```cpp title="torch_openreg/csrc/aten/native/Minimal.cpp：带黑名单的回退（v2.16.0）"
void cpu_fallback(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
  static const std::unordered_set<c10::OperatorName> cpu_fallback_blocklist = {
      c10::OperatorName("aten::abs", ""),
      c10::OperatorName("aten::abs", "out"),
  };

  const auto& op_name = op.schema().operator_name();
  if (cpu_fallback_blocklist.count(op_name)) {
    TORCH_CHECK(
        false,
        "Operator '",
        op_name,
        "' is not implemented for device openreg.");
  } else {
    at::native::cpu_fallback(op, stack);
  }
}
```

回退函数的签名是 `(const OperatorHandle&, Stack*)`，正是[第七章](#5-boxed--unboxed-调用约定)的 boxed 约定：它不知道自己会被哪个算子调用，参数都在一个 `IValue` 栈上，靠 `op.schema()` 知道每个位置是什么类型。`at::native::cpu_fallback` 对这个栈做四步：

```cpp title="aten/src/ATen/native/CPUFallback.cpp：cpu_fallback 的四步（v2.16.0，节选）"
void cpu_fallback(const c10::OperatorHandle& op, torch::jit::Stack* stack,
                  bool error_on_views, c10::DispatchKey cpu_dispatch_key) {
  auto& schema_args = op.schema().arguments();
  auto arguments = torch::jit::last(stack, schema_args.size());
  // ...
  // !ref fb-step1
  // Step 1: Convert all non-CPU tensor inputs into CPU tensors
  for (const auto idx : c10::irange(arguments.size())) {
    const auto& ivalue = arguments[idx];
    if (ivalue.isTensor()) {
      tensor_args.push_back(ivalue.toTensor());
      tensor_args_indices.push_back(idx);
    } else if (ivalue.isDevice()) {
      tgt_device = ivalue.toDevice();
      (*stack)[arguments_begin + idx] = c10::IValue(c10::Device(kCPU));
    }  // ...（TensorList 同样处理）
  }
  // !ref fb-tocpu
  auto cpu_tensors = to_cpu(tensor_args);   // 内部调 at::_to_cpu
  // ...（把 cpu_tensors 放回栈上原来的位置）

  // !ref fb-step2
  // Step 2: Call the underlying CPU implementation of the operator
  op.redispatchBoxed(c10::DispatchKeySet(cpu_dispatch_key), stack);

  // !ref fb-step3
  // Step 3: ... mutable aliases ... copy the updated data back to the original inputs
  //   at::_copy_from_and_resize(cpu_tensors[i], tensor_args[i]);

  // !ref fb-step4
  // Step 4: Convert any CPU output tensors back to the original input device.
  //   返回值是 Tensor(a!)：(*stack)[returns_begin + idx] = c10::IValue(tensor_args[i]);
  //   否则：(*stack)[returns_begin + idx] = returns[idx].toTensor().to(*tgt_device);
}
```

**说明**：

- [第一步](#fb-step1)把栈上每个张量参数[拷到 CPU](#fb-tocpu)，换下栈上原来的设备张量；参数里有 `Device` 的，记下目标设备、把它改成 CPU。结果的设备默认取第一个张量参数的设备；
- [第二步](#fb-step2)用只含 CPU Key 的 KeySet 对同一个算子再分发一次，跑的是 CPU kernel，结果留在栈上；
- [第三步](#fb-step3)处理会改输入的算子（Schema 里带 `Tensor(a!)` 的，如 `add.out` 的 `out`、`add_` 的 `self`）：CPU 上的副本被改了，要用 `_copy_from_and_resize` 写回原来的设备张量；
- [第四步](#fb-step4)换下栈上的返回值。返回值就是某个 `Tensor(a!)` 参数时，第三步已经写回，直接把原来的设备张量放回栈，不再拷贝；否则把 CPU 结果用 `.to(tgt_device)` 拷回设备。

`z = x + y` 进到回退函数的是 `add.out`，栈上有四项：`x`、`y`、`alpha`，和默认实现刚在设备上分配好的 `out`。下图是这个栈在回退前后的样子，`x_cpu`、`y_cpu`、`out_cpu` 指三个张量在 CPU 上的副本：

![cpu_fallback 前后的 IValue 栈：设备上的 x、y、out 拷到 CPU，CPU kernel 写进 out 的副本，再写回设备上的 out](/img/in-post/pytorch-dispatcher-cpu-fallback-stack.svg)

**说明**：

- **一次 `add` 多出四次跨设备拷贝**：三次设备 → 主机（`x`、`y`、`out` 各 24 字节，2×3 个 float32），一次主机 → 设备（结果 24 字节），外加 CPU 上三个临时张量的分配。`out` 这时还没写入，拷下来的内容没有用，但回退函数不知道这一点，张量参数一律先拷。下行走最小集合里的 `_copy_from`，写回走 `_copy_from_and_resize`；
- **`x - y` 是三次**：OpenReg 把回退直接注册在 `sub.Tensor` 上，进回退时栈上没有 `out`，只有两次下行，结果在第四步用 `.to()` 拷回；
- **拷贝打断异步**：设备上的算子通常只是排进 stream 就返回，拷回 CPU 却要等 `x`、`y` 真的算完，设备和主机在这里同步一次；
- **代价随数据量放大**：如果回退的是 16 个 token 的输入（16×4096）乘一个 4096×4096 bf16 权重的 `mm`，每次调用光权重就要拷 32 MiB 回主机，按 PCIe 4.0 x16 单向理论带宽 32 GB/s 约 1 ms；在卡上算，这个 `mm` 主要花在把权重从显存读一遍，按 2 TB/s 的显存带宽约 17 µs（两个数都是按带宽的估算，不含 CPU 计算）。`mm` 回退的也是 `mm.out`，输出同样多拷一趟，16×4096 个 bf16 只有 128 KiB，相对权重可以忽略；
- **视图算子不能回退**：视图要和原张量共用同一块存储，CPU 上建出来的结果做不到。`cpu_fallback` 遇到 Schema 里返回 `Tensor(a)` 的视图算子时，按参数 `error_on_views` 报错或告警（`TORCH_WARN`），然后照常拷回，得到的是一份拷贝而不是视图。这就是最小集合里必须有 `view`、`as_strided`、`_reshape_alias` 的原因。

**回退让一块新卡在只写了 13 个算子时就能把整个模型跑通，代价是每个回退算子多出一来一回的拷贝和一次同步；它是先跑通、再按 Profiler 里回退的热点逐个补 kernel 的起点，不是终点。** 回退要不要静默发生，PyTorch 交给设备扩展决定：

| 写法 | 注册方式 | 效果 |
|---|---|---|
| 全局回退 | `TORCH_LIBRARY_IMPL(_, PrivateUse1, m)` 里 `m.fallback(...)` | 所有没实现的算子都退回 CPU |
| 全局回退 + 黑名单 | 回退函数里先查名单，名单里的 `TORCH_CHECK(false, ...)` | 大部分退回 CPU，名单里的（如 `aten::abs`）直接报错，不会悄悄变慢 |
| 单个算子回退 | `m.impl("sub.Tensor", makeFromBoxedFunction<&wrapper_cpu_fallback>())` | 只有点名的算子退回 CPU，其余没实现的照常报错 |

Table: PrivateUse1 设备的三种回退写法

> [!TIP] 练习：看 PrivateUse1 槽位里填的是什么
> 在装好 PyTorch v2.16.0 的环境里进入 `test/cpp_extensions/open_registration_extension/torch_openreg/`，执行 `python -m pip install --no-build-isolation -e .`，然后运行下面的脚本。`_dispatch_dump_table` 打印 `computeDispatchTableEntryWithDebug` 对每个 Key 的计算结果，方括号里是来源：`kernel` 是直接注册，`default backend kernel` 是 `CompositeExplicitAutograd`、`CompositeExplicitAutogradNonFunctional` 展开来的，`backend fallback` 是回退。对照上面的流程图，看 `PrivateUse1` 一行在四个算子上各是哪种来源，尤其是 `add.Tensor` 和 `add.out` 的差别。

```python title="练习：打印四个算子的 PrivateUse1 槽位来源"
import torch

for name in ["aten::empty.memory_format", "aten::_to_copy",
             "aten::add.Tensor", "aten::add.out"]:
    print(name)
    for line in torch._C._dispatch_dump_table(name).splitlines():
        if line.startswith("PrivateUse1:"):
            print("   ", line)

x = torch.randn(2, 3).to("openreg")
y = torch.randn(2, 3).to("openreg")
print(torch._C._dispatch_keys(x))
print((x + y).device)
```

### 6. 与 `torch.compile` 的设备接口

上面讲的都是 Eager 路径：每个算子各自分发。[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)的编译栈不逐个查 Operator Table，而是自己生成 kernel，所以新卡要被编译器看见，还要另外两处登记：

| 环节 | 登记接口 | 提供什么 |
|---|---|---|
| Dynamo | `torch._dynamo.device_interface.register_interface_for_device(device, DeviceInterface 子类)` | 追踪和生成的代码在运行时查询、切换当前设备和 stream，同步设备，读设备属性 |
| Inductor | `torch._inductor.codegen.common.register_backend_for_device(device, Scheduling, PythonWrapperCodegen, CppWrapperCodegen, …)` | 这块卡上的 kernel 怎样生成（Scheduling），以及调用这些 kernel 的外层代码怎样生成（wrapper codegen） |

Table: 新设备接入 torch.compile 的两处登记（PyTorch v2.16.0）

**说明**：

- **Inductor 的登记可以推迟到第一次编译**：Inductor 初始化后端时（`init_backend_registration`）先看 `torch.<设备名>` 模块里有没有 `_inductor_backend_init` 函数，有就调它，由它自己调 `register_backend_for_device`，这样不编译的用户在 `import torch` 时不用付加载代码生成器的时间；没有这个函数，再取名为 `Scheduling`、`PythonWrapperCodegen`、`CppWrapperCodegen` 的三个属性，都有就自动注册；
- **OpenReg 只做了 Dynamo 这一半**：`torch_openreg/compiler.py` 登记了 `DeviceInterface`，另外用 `register_backend` 注册了名为 `openreg` 的编译后端。`torch.compile(model, backend="openreg")` 能捕获图，但这个后端只清理死代码、把图原样交回去，图里的算子仍然逐个走 Dispatcher，缺的照样回退 CPU；
- **Inductor 那一半的例子在 `test/inductor/test_extension_backend.py`**：它把 PrivateUse1 改名为 `extension_device`，用 `register_backend_for_device` 注册一套基于 C++ 代码生成的 Scheduling 和 wrapper，再对 `a * b + c` 调 `torch.compile`。没有这一处登记，默认的 `backend="inductor"` 不会为这块卡生成 kernel。

## 十一、本文小结

### 1. 几个容易混淆的名字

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
| PrivateUse1 | 预留的后端 Key | 树外加速卡共用的一列空槽位，`rename_privateuse1_backend` 给它起设备名 | 枚举在 `c10/core/DispatchKey.h`；槽位内容由设备扩展在库加载时填入 |
| backend fallback | 分发层的兜底 | 一个后端 Key 上对所有算子生效的 boxed 实现，如 `cpu_fallback` 退回 CPU | `m.fallback` 注册进 `Dispatcher::backendFallbackKernels_`，再复制到没有实现的槽位 |
| ATen | 基础库 | 提供 `at::Tensor`、`at::*` API 和 `at::native::*` 实现所在的 C++ 库，横跨入口与实现 | 源码在 `aten/src/ATen/`，编进 `libtorch` |

Table: 几个容易混淆的名字

### 2. 源码阅读的顺序

- **native_functions.yaml 找到 Schema 与 dispatch 字段**
  - → aten/src/ATen/native/ 找 dispatch 指向的函数主体
  - → 看它是 TensorIterator / 直接 Kernel / 厂商库 / Composite
  - → derivatives.yaml 找反向公式
  - → 用 Meta Tensor 验证 shape 推断
  - → 用 Profiler 看实际 launch 了哪些 Kernel

### 3. 本篇涉及的源码位置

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

[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)进入开发态的实践：

> **如何用 C++ 和 CUDA 编写一个自定义算子，完成定义、注册、实现三步，并正确处理 Tensor、dtype、device、stride、Autograd 和 ABI？**

## 十二、自测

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

   `add` 是算子名，`Tensor` 是 overload 名——同名不同 Schema（`Tensor + Tensor`、`Tensor + Scalar`、写入 `out=` 的版本）各是一个独立的 `OperatorEntry`；`torch.ops.aten.add(...)` 按顺序拿实参套各个重载的 Schema，`torch.add` 由 Python Binding 选（`add.Scalar` 只给 C++ 用）。详见[第二章「重载」](#4-重载一个算子名下按-schema-区分的几个版本)。

   </details>

6. 一块用 PrivateUse1 接入的新卡只注册了最小算子集合和全局 `cpu_fallback`。在它上面执行 `z = x + y`（`x`、`y` 都是 1024 个 float32），会发生几次跨设备拷贝、各多少字节？为什么 `x.view(32, 32)` 不能也靠这个回退？

   <details markdown="1"><summary>答案</summary>

   四次：三次下行、一次上行，每次 4096 字节。`add.Tensor` 的 PrivateUse1 槽位是 Codegen 自动生成的默认实现，它在设备上分配好 `out`，再调 `add.out`；`add.out` 既没有直接注册也没有别名 Key 的实现，槽位里复制的是 backend fallback。回退把 `x`、`y`、`out` 三个张量参数都拷到主机，CPU kernel 把结果写进 `out` 的副本，再写回设备上的 `out`。视图要和原张量共用同一块设备存储，回退在 CPU 上建出的结果只能拷回去，成了一份拷贝而不是视图，所以 `view`、`as_strided` 必须由设备扩展自己实现。

   </details>

[^q0]: 是 **Dispatcher**，依据一张按算子组织的注册表（Operator Table）。开发态：`native_functions.yaml` 定义算子的 Schema 与 `dispatch` 字段，实现写在 `ATen/native/`，Codegen 生成注册代码、C++ 入口与 Python 绑定，全部登进 Operator Table——每个算子一个 `OperatorEntry`，按 DispatchKey 存 `KernelFunction`（[第二](#二开发态1定义算子)至[五章](#五开发态横向机制codegen)）。运行态：`torch.add(x, y)` → Python 绑定解析参数 → `at::add` → `Dispatcher::call` 从参数 Tensor 的 `DispatchKeySet`（后端 key 加 Autograd、ADInplaceOrView 等功能 key，和 `requires_grad` 无关）加上 TLS 里的 include / exclude、掩掉 fallthrough 后取最高优先级的 key 查表——Autograd 先命中，记录 `grad_fn` 后把自己排除再重新分发，落到 CPU / CUDA 上的实现；autocast、Functionalize、Python 子类拦截都是这条链上的一个 key（[第六](#六运行态1入口)至[九章](#九串起来add-的完整路径)）。所以一次算子调用实际经过一串按优先级排列的层，每层做完自己的事再交给下一层。
[^q1]: 新卡用预留的后端 Key PrivateUse1，设备扩展包（OpenReg 就是 PyTorch v2.16.0 里的参考实现）经 entry point 组 `torch.backends` 在 `import torch` 时被自动加载，往几张进程级登记表里写东西：`rename_privateuse1_backend` 给 PrivateUse1 起设备名；`C10_REGISTER_GUARD_IMPL` 和 `REGISTER_ALLOCATOR` 把设备切换、stream / event 与内存分配器写进按 `DeviceType` 下标的数组（PrivateUse1 是 20）；`TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)` 填 13 个只管内存的最小算子（`empty.memory_format`、`empty_strided`、`as_strided`、`view`、`_reshape_alias`、`resize_`、`_copy_from`、`_copy_from_and_resize`、`_local_scalar_dense`、`_has_compatible_shallow_copy_type` 与三个 `set_`）；`TORCH_LIBRARY_IMPL(_, PrivateUse1, m)` 的 `m.fallback` 注册回退。缺的算子：槽位依次取直接注册、别名 Key 的实现、backend fallback；`x + y` 先走 `add.Tensor` 自动生成的默认实现，到 `add.out` 才回退。`cpu_fallback` 把张量参数（连同 `out`）拷到 CPU、跑 CPU kernel、把结果拷回，因此多出三次下行、一次上行共四次跨设备拷贝和一次同步；视图算子不能回退。`torch.compile` 还要另行登记 Dynamo 的 `DeviceInterface` 与 Inductor 的 `register_backend_for_device`。详见[第十章](#十新硬件怎样接进算子系统privateuse1)。
