---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（07）：Dispatcher 与算子系统"
subtitle: "The Dispatcher and Operator System in PyTorch"
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-02-17
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

[《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html)、[《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html)和[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)讲的是模型对象和训练循环。循环里真正做计算的，是一次次算子调用，最简单的一次是：

```python title='一行 z = x + y'
z = x + y
```

`x`、`y` 可能在 CPU 上，也可能在 GPU 上；可能要记录梯度，也可能不要。Python 代码一个字没变，执行的 C++ 函数却不同。

**`z = x + y` 到底执行了哪段代码，由谁决定？[^q0]**

本文用这一次加法贯穿全文，从两个角度回答：**算子开发者在构建时做了什么**，**使用者调用时发生了什么**。

> **Dispatcher 解决的不是“调用哪个 Python 函数”，而是“在当前运行时上下文中，如何为一个抽象算子选择正确的实现路径”。**

## 一、总览：一张表，两个角度

算子系统的中心是一张表：一个算子一行，一种设备或功能一列，格子里是实现函数。本文先用 `x + y` 走通一次，看这张表怎样被查两次（第二章）；再回头看格子里的函数是谁写的、怎样填进去的（第三至六章，开发态）；最后把查表和执行的每一步拆开（第七、八章，运行态）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先走通一次 x + y，再看表怎样填、怎样查
flowchart TB
    C2["<b>先走一遍：x + y（第二章）</b><br/>• 三种写法，同一个算子<br/>• 第一次查表：Autograd<br/>• 第二次查表：后端"]
    subgraph DEV["开发态：填表（第三至六章）"]
        direction TB
        C3["<b>定义算子（第三章）</b><br/>• Operator Schema<br/>• native_functions.yaml 与 derivatives.yaml<br/>• 自定义算子：torch.library"]
        C4["<b>注册实现到 DispatchKey（第四章）</b><br/>• dispatch 字段与 TORCH_LIBRARY_IMPL<br/>• Operator Table 长什么样<br/>• 别名 Key 怎样展开"]
        C5["<b>编写实现（第五章）</b><br/>• 实现函数的五种写法<br/>• _softmax 的 CUDA Kernel<br/>• mm 怎样调 cuBLAS"]
        C6["<b>Codegen（第六章）</b><br/>• 读两份 YAML<br/>• 生成绑定、注册代码与 Autograd 包装"]
        C3 -- "有了名字，挂上实现" --> C4
        C4 -- "挂上去的函数怎么写" --> C5
        C5 -- "重复的代码交给生成器" --> C6
    end
    subgraph RUN["运行态：查表（第七、八章）"]
        direction TB
        C7["<b>分发（第七章）</b><br/>• 合并 DispatchKeySet<br/>• 掩掉没事可做的 Key<br/>• 再次分发<br/>• no_grad 与 inference_mode"]
        C8["<b>执行（第八章）</b><br/>• meta、impl、返回<br/>• 其他写法的差别<br/>• 换一个上下文"]
        C7 -- "选中的实现开始运行" --> C8
    end
    C2 -- "格子里的函数是谁放的" --> C3
    C6 -- "表填好了，细看怎么查" --> C7
    classDef first fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef dev fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef run fill:#fde7c8,stroke:#c98a00,color:#222
    class C2 first
    class C3,C4,C5,C6 dev
    class C7,C8 run
```

**说明**：

- **先走一遍**：`x + y` 从 Python 进到 C++，查两次表，落到 CUDA 上的实现，再带着 `grad_fn` 返回（[第二章](#二先走一遍x--y-从-python-到-kernel)）。
- **定义算子**：在 `native_functions.yaml` 里写 Schema（名字、参数、alias 与可变性），在 `derivatives.yaml` 里写反向公式；自定义算子用 `torch.library` 声明（[第三章](#三定义算子)）。
- **注册实现到 DispatchKey**：把实现函数挂到某个 DispatchKey 的槽位上，填进 Operator Table；没注册的槽位在调用时报错或回退（[第四章](#四注册实现到-dispatchkey)）。
- **编写实现**：被注册的函数有五种写法，从 TensorIterator、直接写 Kernel、调用厂商库，到用已有算子组合的 Composite，以及只推导元数据的 Meta 实现（[第五章](#五编写实现)）。
- **Codegen**：torchgen 在构建时读两份 YAML，生成前三步之间的粘合代码：C++ 入口、注册代码、Python 绑定与 Autograd 包装（[第六章](#六codegen)）。
- **分发**：合并输入 Tensor 与线程局部状态得到 DispatchKeySet，按优先级选 Key 查表；功能 Key 做完自己的事后再次分发（[第七章](#七分发)）。
- **执行**：后端实现先由 meta 定出输出与遍历方案，再由 impl 启动 Kernel，构造结果 Tensor 返回；最后换几种上下文对比路径（[第八章](#八执行)）。

下图是参与其中的部件和它们与表的关系，括号里是讲它的章节。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：算子系统总览：开发态经 torchgen 把实现填进 OperatorEntry，运行态用 DispatchKeySet 从同一张表里查出 KernelFunction
flowchart TB
    subgraph DEV["开发态：构建时与库加载时"]
        direction TB
        DECL["<b>声明（第三章）</b><br/>• native_functions.yaml：Schema、variants、dispatch<br/>• derivatives.yaml：反向公式"]
        TG["<b>torchgen 代码生成（第六章）</b><br/>• Python 绑定<br/>• at::add<br/>• 注册代码<br/>• Autograd 包装"]
        IMPL["<b>手写实现（第五章）</b><br/>aten/src/ATen/native/ 下的 at::native::dot 等"]
        REG["<b>注册（第四章）</b><br/>• TORCH_LIBRARY_IMPL 里的 m.impl<br/>• 共享库加载时执行"]
        DECL --> TG --> REG
        IMPL --> REG
    end
    subgraph TABLE["Operator Table：Dispatcher 单例持有（第四章）"]
        OE["<b>OperatorEntry：每个算子一个</b><br/>• schema_：FunctionSchema<br/>• dispatchTable_：DispatchKey 下标 → KernelFunction"]
    end
    subgraph RUN["运行态：每次算子调用"]
        direction TB
        ENTRY["<b>入口（第二章）</b><br/>• x + y → Python 绑定 → at::add<br/>• 拿着 add.Tensor 的 OperatorHandle 进入 Dispatcher"]
        KS["<b>DispatchKeySet（第七章）</b><br/>• 各输入 Tensor 的 KeySet 做 OR<br/>• 加 TLS included、减 TLS excluded<br/>• 掩掉 fallthrough"]
        PICK{"取最高优先级的 DispatchKey<br/>查 dispatchTable_"}
        WRAP["<b>功能 Key 的 KernelFunction（第七章）</b><br/>如 AutogradCUDA：记录 AddBackward0"]
        BACK["<b>后端 Key 的 KernelFunction（第八章）</b><br/>• 如 CUDA：wrapper_CUDA_add_Tensor<br/>• TensorIterator → 逐元素 Kernel"]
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

### 1. 为什么需要这张表

同一个加法，要按输入和上下文做不同的事：

| 输入或上下文 | 要执行的 |
|---|---|
| 两个 CPU Tensor | CPU 上的实现 |
| 两个 CUDA Tensor | CUDA 上的实现 |
| 有输入需要梯度 | 先记录反向关系，再执行后端实现 |
| 两个 Meta Tensor | 只推断 shape、dtype，不算数值 |

Table: 同一个加法在不同输入和上下文下要执行的内容

用 `if` 判断每一种组合，每加一种设备就要改每一个算子。PyTorch 把判断换成查表：加一种设备就多填一列，加一个算子就多填一行，已有的代码不动。

这与[《动态机制（下）》的「注册表」一章](/python-dynamic-mechanisms-building-a-plugin-system.html#二注册表用一张表代替-ifelif)里的**注册表模式**是同一个骨架：稳定的接口契约，动态注册的实现，运行时按 key 查找。区别在 key：

- 业务注册表：key 是一个字符串（`"torch"` / `"tensorrt"`），启动时选定一个实现；
- Operator Table：key 是「算子 × DispatchKey」，其中 DispatchKey 要从多个 Tensor 和执行上下文合并出的集合里现取。

### 2. 开发态填表，运行态查表

Schema、Dispatcher、ATen、Native Functions、TensorIterator、Kernel 这些名词不在一条直线上，它们分属两个时间：

| 对比项 | 开发态 | 运行态 |
|---|---|---|
| 谁在做 | 算子开发者 | 算子使用者 |
| 什么时候 | 构建时写代码，库加载时填表 | 每次调用 |
| 三个步骤 | 定义 Schema → 注册到 DispatchKey → 编写实现 | 入口 → 分发 → 执行 |
| 对表做什么 | **填**：把函数放进某一行、某一列的格子 | **查**：算出这次该读哪一格 |
| 对实现做什么 | 写函数 | 运行函数 |

Table: 开发态与运行态各做什么

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 先走一遍 | CUDA 上需要梯度的 `x + y`：两次查表，各取到哪个函数 |
| 三 ~ 六 | 开发态 | 定义 → 注册 → 实现 → Codegen（横向粘合） |
| 七 ~ 八 | 运行态 | 分发 → 执行，末尾换几种上下文对比 |
| 九 | 小结 | 容易混淆的名字、源码阅读的顺序、源码位置 |
| 十 | 自测 | 7 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、先走一遍：`x + y` 从 Python 到 Kernel

[《PyTorch 整体介绍》](/pytorch-overall-introduction.html)把一次算子调用分成七步，讲过为什么先经过 Autograd 再到后端。这一章换成具体的值，看每一步手里拿着什么、读了表里的哪一格：

```python title='全文的例子：两个 CUDA Tensor 相加，x 需要梯度'
x = torch.tensor([[1., 2., 3.], [4., 5., 6.]], device="cuda", requires_grad=True)
y = torch.tensor([[10., 20., 30.], [40., 50., 60.]], device="cuda")
z = x + y        # [[11, 22, 33], [44, 55, 66]]
```

先认识三个名字：

| 名字 | 是什么 | 在这个例子里 |
|---|---|---|
| Operator Table | 一个算子一行、一个 DispatchKey 一列的表，格子里是函数 | 用到 `add.Tensor` 这一行 |
| DispatchKey | 表的列名。一类是后端（CPU、CUDA），由它算出数值；一类是功能（AutogradCUDA），在计算外面多做一件事 | 用到 AutogradCUDA 和 CUDA 两列 |
| DispatchKeySet | 一次调用里要考虑哪些列，是 DispatchKey 的集合，由输入 Tensor 和当前线程的状态算出 | `{AutogradCUDA, CUDA}` |

Table: 读懂 x + y 需要的三个名字

**Dispatcher** 是查这张表的代码：每次取集合里优先级最高的那一列，调用格子里的函数。功能列的优先级都高于后端列。

![x + y 的两次查表：第一次 KeySet 是 AutogradCUDA 和 CUDA，取到 AutogradCUDA 一格的 Autograd 包装；包装把 Autograd 从集合里去掉，第二次 KeySet 只剩 CUDA，取到 CUDA 一格的实现，算出 z](/img/in-post/pytorch-dispatcher-and-operator-system-two-lookups.svg)

### 1. 三种写法，同一个算子

```python title='三种 Python 写法，同一个算子'
z = torch.add(x, y)   # 函数
z = x.add(y)          # 方法
z = x + y             # 运算符 → Tensor.__add__ → 内部调用 add
```

三者最终都调用同一个算子 `add.Tensor`。点号前面是算子名，后面是**重载名**：同是 `add`，加一个 Tensor、写进调用者给的输出，参数不同，各是表里独立的一行。

### 2. 从 Python 到 `at::add`

**Python Binding 解析参数。** 生成的绑定函数用 `PythonArgParser` 把实参与 `add` 名下各个重载的签名逐个比对，选中一个，把 Python 对象转换为 C++ 的 Tensor 句柄和 Scalar，并填上默认参数（这里 `alpha = 1`）。它不复制 Tensor 数据，只传递引用。都对不上就在这里抛 `TypeError`；参数的个数和类型只在这一步检查，之后都是有固定签名的 C++ 函数。

**`at::add` 进入 Dispatcher。** Binding 接着调用 C++ 函数 `at::add(x, y, 1)`。它不做加法，只做一件事：找到表里 `add.Tensor` 这一行，带着参数去查表。

```cpp title='at::add 的函数体（Codegen 生成，aten/src/ATen/ops/add.h 与 Operators_*.cpp，折行）'
inline at::Tensor add(const at::Tensor & self, const at::Tensor & other,
                      const at::Scalar & alpha=1) {
    return at::_ops::add_Tensor::call(self, other, alpha);
}

at::Tensor add_Tensor::call(const at::Tensor & self, const at::Tensor & other,
                            const at::Scalar & alpha) {
    // !ref entry-handle
    static auto op = create_add_Tensor_typed_handle();
    // !ref entry-call
    return op.call(self, other, alpha);
}
```

- [`op`](#entry-handle) 是指向 `add.Tensor` 那一行的句柄（`OperatorHandle`）。它是静态变量，按名字找这一行只在第一次调用时做一次。
- [`op.call`](#entry-call) 就是 `Dispatcher::call`：算出 DispatchKeySet，取一格，调用里面的函数。

> [!NOTE] 重载是在 Python Binding 里选的
> 有 `out=` 就是 `add.out`，否则是 `add.Tensor`。`torch.add(x, 1)` 也走 `add.Tensor`：`add.Scalar` 不生成 Python 绑定，`1` 被包成 0 维 Tensor。进了 Dispatcher 之后，重载已经定了，不会再换行。

### 3. 第一次查表：Autograd

KeySet 是 `{AutogradCUDA, CUDA}`，最高优先级是 AutogradCUDA。这一格里是 Codegen 为 `add.Tensor` 生成的 **Autograd 包装** `VariableType::add_Tensor`。它不做加法，做三件事：

1. `x` 需要梯度，所以新建反向节点 `AddBackward0`，记下它连到 `x`，并存下 `alpha = 1`；
2. 把 Autograd 从 KeySet 里去掉，剩下 `{CUDA}`，用它**再查一次表**；
3. 第二次查表返回结果之后，把 `AddBackward0` 挂到结果上，成为 `z.grad_fn`。

### 4. 第二次查表：后端

KeySet 只剩 `{CUDA}`，取到 CUDA 这一格的函数 `wrapper_CUDA_add_Tensor`。它先按 `x`、`y` 的形状和类型分配输出（`(2, 3)`、`float32`、24 字节），再启动 CUDA 上的逐元素加法 Kernel，算出 `[[11, 22, 33], [44, 55, 66]]`。

函数返回后沿原路往回走：Autograd 包装给结果挂上 `grad_fn`，Python Binding 把 C++ 的 Tensor 包成 Python 对象，就是 `z`。

`wrapper_CUDA_add_Tensor` 与 `at::add` 的名字相近，位置相反：前者是被填进表里的实现，由 Dispatcher 调用；后者是入口，由它去调用 Dispatcher。

### 5. 这条路径上还没讲的零件

| 路径上的东西 | 还没讲的问题 | 哪里讲 |
|---|---|---|
| `add.Tensor` 这个名字 | 算子是在哪里声明的，反向公式写在哪里 | [第三章](#三定义算子) |
| 表和格子 | 表在内存里是什么样，函数怎样填进去 | [第四章](#四注册实现到-dispatchkey) |
| `wrapper_CUDA_add_Tensor` | 里面怎样写，除了加法还有哪些写法 | [第五章](#五编写实现) |
| Autograd 包装、`at::add` | 谁生成的，依据什么 | [第六章](#六codegen) |
| `{AutogradCUDA, CUDA}` | 怎样算出来的，`no_grad` 时会怎样 | [第七章](#七分发) |
| 分配输出、启动 Kernel | 形状和遍历方式怎样定 | [第八章](#八执行) |

Table: x + y 路径上的各个零件在哪一章讲

查表的一方只管读格子，格子里的函数是谁放进去的？接下来四章换到算子开发者的角度，从给算子起名字开始。

## 三、定义算子

### 1. Operator Schema

`add.Tensor` 这个名字，连同它的参数和返回值，写在一行 **Schema** 里：

```text title='add.Tensor 的 Schema'
add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
```

它描述：

- 算子名称与 overload 名（`add.Tensor`）；
- 参数数量、类型、名称和默认值（`*` 之后的 `alpha` 只能按名字传）；
- 返回值类型；
- 是否修改输入（mutability）；
- 输入和输出之间是否存在 alias 关系。

Schema 不是某个 Kernel 的实现，而是所有实现共同遵守的接口契约。

### 2. 原生算子：`native_functions.yaml`

PyTorch 自带的算子叫**原生算子**，集中声明在 `aten/src/ATen/native/native_functions.yaml`，每个算子一条。先看字段最齐、又没有特殊写法的一条，一维向量内积 `dot`：

```yaml title='native_functions.yaml 里 dot 的声明（PyTorch v2.16.0，全文）'
- func: dot(Tensor self, Tensor tensor) -> Tensor
  variants: function, method
  dispatch:
    CPU: dot
    CUDA: dot_cuda
    MPS: dot_mps
    XPU: dot_xpu
```

一条声明有三类信息，各决定系统的一部分：

| 部分 | 片段 | 含义 | 决定什么 |
|---|---|---|---|
| Schema（`func`） | `dot` | 算子名；有重载时后面还有 `.重载名` | Python / C++ 入口的函数签名，是所有实现共同遵守的契约 |
| ^^ | `(Tensor self, Tensor tensor)` | 参数：类型 / 名称 | ^^ |
| ^^ | `-> Tensor` | 返回值 | ^^ |
| `variants` | `function` | 函数：`torch.dot(x, y)` | 生成哪些 Python 入口 |
| ^^ | `method` | 方法：`x.dot(y)` | ^^ |
| `dispatch` | `CPU: dot` | CPU 这一列用 `at::native::dot` | Operator Table 中 `dot` 一行的哪些格子由谁填（[第四章](#四注册实现到-dispatchkey)） |
| ^^ | `CUDA: dot_cuda` | CUDA 这一列用 `at::native::dot_cuda` | ^^ |
| ^^ | （不写） | Autograd 那几列由 Codegen 按反向公式另行生成 | ^^ |

Table: 逐段拆开 dot 的声明：Schema、variants、dispatch

`add.Tensor` 的声明也是这三类信息，只是 `dispatch` 里没有 CPU 和 CUDA：它把实现委托给另一条声明 `add.out`，写法见[第五章「实现入口」](#1-实现入口被注册的那个函数)。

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

Python 里要指名某一个重载，写 `torch.ops.aten.add.Tensor(x, y)`。下面的 `x`、`y` 都不需要梯度，`o` 是准备好的输出 Tensor（`out=` 的写法不支持求导）：

```python title="OpOverloadPacket 与 OpOverload"
torch.ops.aten.add                   # <OpOverloadPacket(op='aten.add')>
torch.ops.aten.add(x, y)             # 按顺序套各个重载的 Schema，选中 add.Tensor
torch.ops.aten.add.Tensor(x, y)      # 直接指定 add.Tensor
torch.ops.aten.add.out(x, y, out=o)  # 直接指定 add.out
```

> [!NOTE] torch.ops 下的两级名字
> - `torch.ops.aten.add` 是 `OpOverloadPacket`，指向算子名 `add` 下的全部重载。调用时拿实参按顺序去套每个重载的 Schema，第一个套得上的就是这次调用的重载；一个都套不上，报 `Overloaded torch operator invoked from Python failed to match any schema`；
> - `torch.ops.aten.add.Tensor` 是 `OpOverload`，指向 Operator Table 里的一行。调用时不再挑选，直接进 Dispatcher；
> - `torch.ops.aten.relu.default` 也是 `OpOverload`，`.default` 是空串重载名在 Python 里的写法；
> - 「按顺序套 Schema」在 `torch/csrc/jit/python/pybind_utils.cpp` 的 `getOpWithStack` 里：对每个重载调一次 `createStackForSchema`，类型对不上就抛 `schema_match_error`，换下一个；
> - `OpOverloadPacket.overloads()` 列出这个名字下的全部重载名。`aten::add` 名下除了上表四个，还有 TorchScript 为 Python 的列表、整数等登记的几个（如 `add.t`），所以列表比上表长；
> - 编译器记录的是具体的重载：Dynamo、AOTAutograd 产出的 FX Graph 里，算子节点的 `target` 是 `OpOverload`（`aten.add.Tensor`），所以图里的每个节点都对应 Operator Table 里确定的一行（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）。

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

Codegen 按这份声明生成反向函数 `AddBackward0`，它的 `apply()` 里执行的就是上面两个表达式。[第二章](#3-第一次查表autograd)里 Autograd 包装新建的节点就是它，那时存下的 `alpha`，用在第二个表达式里。

### 7. 自定义算子：`torch.library`

以上都是原生算子。开发者还可以通过 `torch.library`（Python）或 `TORCH_LIBRARY`（C++）定义新算子：

```python title='用 torch.library 定义 myops::scale'
import torch

lib = torch.library.Library("myops", "DEF")
lib.define("scale(Tensor x, float alpha) -> Tensor")
```

Schema 的语法与 YAML 里相同，定义出来的算子也是同一张 Operator Table 里的一行，运行态没有区别。YAML 是原生算子的定义入口，`torch.library` 是扩展算子的定义入口，[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)从这里开始。

到这里表里有了一行，格子还是空的。

## 四、注册实现到 DispatchKey

### 1. DispatchKey：实现被挂在哪个槽位上

注册就是把一个函数填进表里的一格：给出算子名（哪一行）、DispatchKey（哪一列）和函数。这一格在下文也叫**槽位**。DispatchKey 分三类：

| 类别 | 例子 | 开发者视角 |
|---|---|---|
| Backend key（后端 Key） | CPU、CUDA、Meta、XLA、MPS、PrivateUse1 | 为哪种设备 / 后端提供计算数值的实现 |
| Functionality key（功能 Key） | AutogradCPU、AutogradCUDA、ADInplaceOrView、Functionalize、Python、FuncTorchBatched（vmap） | 为一种横切能力提供实现。这类实现不计算数值：做完自己的事（如记录反向节点）后再次分发，像包在后端实现外面的一层，所以下文把它叫作「包装」，例如「Autograd 包装」 |
| Alias key（别名 Key） | CompositeImplicitAutograd、CompositeExplicitAutograd | 不对应表里的某一个槽位，而是一组 Key 的代称。注册到它上面的实现会被填进这一组里每个还空着的槽位，所以写一次、各后端都有（怎样展开见[第 5 节](#5-别名-key-怎样展开成格子)） |

Table: DispatchKey 的三类

三个英文名取自 `c10/core/DispatchKey.h` 的注释。大多数原生算子开发者只需关心后端 Key 和别名 Key；Autograd 等功能 Key 上的实现通常由 Codegen 根据 `derivatives.yaml` 自动生成。

### 2. 原生算子的注册：`dispatch` 字段

`native_functions.yaml` 中的 `dispatch` 字段就是注册声明。`dot` 那一条写着 `CPU: dot`、`CUDA: dot_cuda`，Codegen 据此为每个 Key 生成一个包装函数和一句注册代码：

```cpp title='Codegen 为 dot 生成的包装与注册代码（RegisterCPU、RegisterCUDA，去掉命名空间并折行）'
// CPU
at::Tensor wrapper_CPU__dot(const at::Tensor & self, const at::Tensor & tensor) {
  // !ref reg-call
  return at::native::dot(self, tensor);
}
TORCH_LIBRARY_IMPL(aten, CPU, m) {
  // !ref reg-impl
  m.impl("dot", TORCH_FN(wrapper_CPU__dot));
}

// CUDA
at::Tensor wrapper_CUDA__dot(const at::Tensor & self, const at::Tensor & tensor) {
  // !ref reg-guard +5
  std::optional<Device> common_device = std::nullopt;
  c10::impl::check_and_update_common_device(
      common_device, self, "wrapper_CUDA__dot", "self");
  c10::impl::check_and_update_common_device(
      common_device, tensor, "wrapper_CUDA__dot", "tensor");
  const OptionalDeviceGuard device_guard(device_of(self));
  return at::native::dot_cuda(self, tensor);
}
TORCH_LIBRARY_IMPL(aten, CUDA, m) {
  m.impl("dot", TORCH_FN(wrapper_CUDA__dot));
}
```

- [`m.impl`](#reg-impl)：把 `wrapper_CPU__dot` 填进 `dot` 这一行、CPU 这一列。`TORCH_LIBRARY_IMPL` 的两个参数是命名空间（`aten` 是原生算子的命名空间）和 DispatchKey。
- [调用手写的函数](#reg-call)：表里填的是包装函数，它再去调 YAML 里写的 `at::native::dot`。
- [CUDA 版多出的几句](#reg-guard)：检查两个输入在同一块 GPU 上，并把当前设备切到 `self` 所在的那一块。

这些注册代码在共享库加载时执行，也就是 `import torch` 的时候，此后表就填好了。

### 3. 自定义算子的注册：`TORCH_LIBRARY_IMPL`

自定义算子的 `TORCH_LIBRARY_IMPL` 由开发者手写：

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

> [!NOTE] Java 经验参照：SPI 与 ServiceLoader
> Java SPI 也是「接口 + 运行时发现实现」：提供者在 `META-INF/services` 或模块声明里登记，`ServiceLoader` 迭代时加载。两处不同：PyTorch 的登记不靠配置文件，而靠 `TORCH_LIBRARY_IMPL` 展开出的静态对象在共享库加载时执行，库没被加载，它的实现就不在表里；SPI 的调用方通常启动时选定一个实现后一直用它，Operator Table 则保留每个 Key 的实现，每次算子调用按当次的 DispatchKeySet 重新选（第七章）。

### 4. Operator Table 长什么样

#### 4.1 逻辑视图：一张二维表

**一个算子一行，一个 DispatchKey 一列**，格子里是这个算子在这个 Key 下的实现。取其中三行、四列：

| 算子 | CUDA | Meta | ADInplaceOrView | AutogradCUDA |
|---|---|---|---|---|
| `add.Tensor` | `wrapper_CUDA_add_Tensor` | `wrapper_Meta_Tensor_add` | 跳过 | `add_Tensor` |
| `dot` | `wrapper_CUDA__dot` | Python 写的 `_refs.dot` | 跳过 | `dot` |
| `myops::scale` | `scale_cuda` | 空 | 跳过 | 全局 fallback |

Table: Operator Table 的逻辑视图：一个算子一行，一个 DispatchKey 一列

[第二章](#二先走一遍x--y-从-python-到-kernel)的两次查表，读的就是第一行的 AutogradCUDA 和 CUDA 两格。AutogradCUDA 列的 `add_Tensor` 和 `dot` 是 Codegen 生成的 Autograd 包装，都在 `VariableType` 命名空间里；`myops::scale` 没有注册反向，落到所有算子共用的 Autograd fallback。「跳过」在源码里叫 **fallthrough**，表示「这个 Key 对这个算子没有事要做」，[第七章「合并 DispatchKeySet」](#2-合并-dispatchkeyset)解释它怎样被跳过。

#### 4.2 内存里的结构：哈希表找行，数组找列

在内存里，「行」和「列」是两种不同的数据结构：

1. **找行用哈希表。** Dispatcher 单例里有一张 `operatorLookupTable_`，键是算子名，值是一个 `OperatorHandle`。每个算子（含 overload）有一个 `OperatorEntry`，`OperatorHandle` 是指向它的句柄，本身不含数据，可以随意拷贝和缓存。第二章里 `at::add` 手里的 `op` 就是这个句柄。
2. **找列用定长数组。** 每个 `OperatorEntry` 里有一个 `dispatchTable_` 数组，长度固定为 `num_runtime_entries`，每个 DispatchKey 对应一个固定的下标，槽位里是一个 `KernelFunction`（对实现函数指针的封装）。

![Operator Table 的物理结构：Dispatcher 里一张按算子名查的哈希表，每个 OperatorEntry 里一个按 DispatchKey 下标的定长数组](/img/in-post/pytorch-dispatcher-and-operator-system-table-layout.svg)

**两步查找的开销**：

1. 按算子名查哈希表这一步，`at::add` 只在第一次被调用时做一次，查到的 `OperatorHandle` 缓存在一个静态变量里。
2. 之后每次调用只做第二步：顺着 `OperatorHandle` 找到 `OperatorEntry`，从 DispatchKeySet 算出最高优先级 Key 的下标，读 `dispatchTable_[下标]`。这是一次位运算加一次数组访问。

`OperatorEntry` 的源码（`aten/src/ATen/core/dispatch/OperatorEntry.h`，节选）：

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
  std::optional<AnnotatedSchema> schema_;                              // 第三章的 Schema
  std::array<KernelFunction, c10::num_runtime_entries> dispatchTable_; // 运行态查表：每个 DispatchKey 一个槽
  DispatchKeyExtractor dispatchKeyExtractor_;                          // 知道从哪几个参数里取 DispatchKeySet
  ska::flat_hash_map<DispatchKey, std::list<AnnotatedKernel>> kernels_; // 开发态账本：谁在哪个 Key 下注册了什么
};
```

#### 4.3 两份登记：账本 `kernels_` 与快表 `dispatchTable_`

`OperatorEntry` 里同一批实现登记了两份：

- **`kernels_` 是开发态的账本。** 它是一张哈希表，键是 DispatchKey，值是一个实现列表。`TORCH_LIBRARY_IMPL` 每注册一个实现，就往对应 Key 的列表头部插一条，所以后注册的覆盖先注册的，反注册时又能恢复成前一个。
- **`dispatchTable_` 是运行态的快表。** 每次 `kernels_` 变化后由 `updateDispatchTable_` 重算：给每个槽位选定该用的那一个实现，依次看这个 Key 自己注册的、别名 Key（如 `CompositeImplicitAutograd`）展开过来的、fallback。

运行时 `lookup` 只读 `dispatchTable_`。

### 5. 别名 Key 怎样展开成格子

#### 5.1 四个别名 Key 各盖住哪些格子

别名 Key 在 `dispatchTable_` 里没有下标。它的用处是写一次、填一片：Composite 实现用别的算子拼出结果，不挑设备，没有理由在每一列各注册一遍。往别名 Key 上注册，实现只进 `kernels_` 账本；`updateDispatchTable_` 重算每个运行态槽位时，才按下表把它展开到一组 Key 上（`c10/core/DispatchKeySet.cpp` 的 `getRuntimeDispatchKeySet`）：

| 别名 Key | 展开到哪些 Key | 谁往上注册 |
|---|---|---|
| `CompositeExplicitAutogradNonFunctional` | 后端 Key，但不含 XLA、Lazy 这类只接受函数式算子的后端 | Codegen：写了 `structured_delegate:` 的算子自动得到一份 |
| `CompositeExplicitAutograd` | 所有后端 Key：CPU、CUDA、Meta、PrivateUse1 等 | `native_functions.yaml` 里写了这个 Key 的算子 |
| `CompositeImplicitAutograd` | 所有后端 Key，加上所有 Autograd Key（AutogradCPU、AutogradCUDA 等） | 写了这个 Key 的算子，以及**没写 `dispatch`** 的算子 |
| `Autograd` | 所有 Autograd Key | Codegen：按 `derivatives.yaml` 生成的 Autograd 包装 |

Table: 四个别名 Key 各展开到哪些 Key（PyTorch v2.16.0）

- **第一行的实现做什么**：推导输出，需要时分配，再调对应的 `.out` 算子。v2.16.0 有 391 个算子写了 `structured_delegate:`，`add.Tensor`、`mm` 都在内。
- **最后一行**：Autograd 包装只往 `Autograd` 注册一次，不是逐个往 AutogradCPU、AutogradCUDA 上注册。
- **源码里的名字**：这四组 Key 从上到下是 `non_functional_backend_dispatch_keyset`、`backend_dispatch_keyset`、`math_dispatch_keyset`、`autograd_dispatch_keyset`。

#### 5.2 同一格有几个候选时取哪个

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
- `CompositeExplicitAutograd` 不碰 Autograd 格，所以这类算子要在 `derivatives.yaml` 里写反向公式（[第五章「Composite」一节](#6-composite用组合代替重写)的 `embedding` 就是）；
- `CompositeExplicitAutogradNonFunctional` 排在 `CompositeExplicitAutograd` 前面，图里合成了一格。CPU、CUDA 在 `add.Tensor` 上有自己注册的 Kernel，用不到它；一块什么都没注册的新硬件，`add.Tensor` 的格子里填的就是它（[《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html)）；
- 图里略去了两个少用的别名 Key：`CompositeImplicitAutogradNestedTensor`、`FuncTorchBatchedDecomposition`。

#### 5.3 例子：四个算子展开后的格子

四个算子在 `native_functions.yaml` 里的写法不同，展开后的五个槽位也不同。格子里写的是实现从哪里来；PrivateUse1 一列按「新硬件什么都没注册」来填：

| 算子 | 声明里的写法 | CPU | CUDA | PrivateUse1 | AutogradCPU | AutogradCUDA |
|---|---|---|---|---|---|---|
| `add.Tensor` | `structured_delegate: add.out` | 自己注册 | 自己注册 | NonFunctional | 包装 | 包装 |
| `add.Scalar` | `CompositeExplicitAutograd: add` | Explicit | Explicit | Explicit | 包装 | 包装 |
| `softmax.int` | 不写 `dispatch` | Implicit | Implicit | Implicit | Implicit | Implicit |
| `_fused_rms_norm` | CUDA、MPS、XPU 各写一个专用 Kernel，另写 `CompositeImplicitAutograd: rms_norm_composite` | Implicit | 自己注册 | Implicit | Implicit | 包装 |

Table: 四个算子展开后的 Operator Table（PyTorch v2.16.0，节选五列）

**说明**：

- `add.Tensor` 的 PrivateUse1 格是 Codegen 自动生成的默认实现；`add.Scalar` 的几个后端格填的是同一个函数 `add`，反向靠 `derivatives.yaml` 里的公式，所以 Autograd 格是包装；`softmax.int` 五格都是同一个函数 `softmax`；
- `_fused_rms_norm` 一行把几条规则都用上了：CUDA 上走专用 Kernel，反向由 Autograd 包装按 `derivatives.yaml` 的公式记录；CPU 上没有专用 Kernel，前向和求导都借用 `rms_norm_composite` 的函数体，函数体里的 `pow`、`mean`、`rsqrt` 等各自分发；
- 这个展开发生在注册时，不在调用时。调用时 `lookup` 读到的已经是展开后的函数指针，和 CUDA 格里自己注册的实现没有区别；
- 别名 Key 展开的结果对编译器也有影响：[AOTAutograd](/pytorch-compilation-and-graph-optimization.html) 追踪时，按上表 Autograd 格会落到 Implicit 函数体的算子（`softmax.int`、CPU 上的 `_fused_rms_norm`）被展开成子算子；Explicit 和后端 Key 上的实现，只有分解表里登记了分解才被拆开，否则保留成一个节点。`_fused_rms_norm` 在 `torch/_decomp` 的核心分解表里有一条，所以交给 Inductor 时 CUDA 上的它也被拆开。

### 6. 没有注册会怎样

按上面的顺序走到最后仍没有实现，格子就是空的，调用时报错：

```text title='Key 下没有实现时的 NotImplementedError'
NotImplementedError: Could not run 'myops::scale' with arguments from the 'CUDA' backend.
```

后端可以给自己的那一列注册一个兜底函数，叫 **backend fallback**：这一列里所有还空着的格子都复制它。CPU 和 CUDA 没有注册，所以直接报错；新硬件常用它把没实现的算子退回 CPU 计算，见[《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html)。

写自定义算子时遇到这个错误，先查注册：要么没有为这个 Key 注册，要么注册代码所在的共享库没有加载。

表怎样填已经清楚，格子里的函数怎么写还没有讲。

## 五、编写实现

### 1. 实现入口：被注册的那个函数

被注册的函数有三种来源：

| 来源 | 位置 | 说明 |
|---|---|---|
| Native Function | `aten/src/ATen/native/` 下的 `at::native::*` | 原生算子的实现主体 |
| Structured Kernel | 同上，但拆成 `meta` + `impl` 两个函数 | 原生算子的一种组织方式，`meta` 推断输出并分配，`impl` 计算；Codegen 拼接二者 |
| 自定义算子函数 | 用户代码 | `TORCH_LIBRARY_IMPL` 注册的任意 C++/Python 函数 |

Table: 实现入口函数的三种来源

#### 1.1 `dot`：一个手写的完整函数

`native_functions.yaml` 里 `dot` 的 `dispatch` 写着 `CPU: dot`，对应的函数就是 `at::native::dot`，参数和返回值与 Schema `dot(Tensor self, Tensor tensor) -> Tensor` 一一对应：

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

#### 1.2 `add`：拆成 meta 和 impl 两个函数

`add.Tensor`（分配新的输出）和 `add.out`（写进给定的输出）算的是同一件事，只差输出从哪里来。所以 `add.Tensor` 的声明不写 CPU / CUDA，用 `structured_delegate` 把实现委托给 `add.out` 那一条：

```yaml title='native_functions.yaml 里 add.Tensor 与 add.out 的声明（节选，省略稀疏等后端的 dispatch）'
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
- **填进槽位的函数**由 Codegen 把两者拼起来：CPU 槽位是 `wrapper_CPU_add_Tensor`，CUDA 槽位是 `wrapper_CUDA_add_Tensor`，函数体都是先跑 meta、再跑 impl（骨架见[第八章](#1-后端实现的骨架metaimpl返回)）。
- **Meta 槽位**在多数 Structured Kernel 上由 Codegen 填一个只跑 meta 的函数。`add.Tensor` 自己写了 `Meta: add_Tensor_meta`（`BinaryOps.cpp`），填的是这个手写函数：它同样只推导 shape 和 dtype，多一条处理符号 shape（编译器追踪时用）的快速路径。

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

逐元素算子（`add`、`exp`）和**归约**算子（把许多个数合成一个，如 `sum`、`max`）有相同的骨架：读输入 → 广播对齐 → dtype 提升 → 按 stride 计算地址 → 逐元素计算 → 写输出。如果每个算子都重新实现这些，代码会大量重复，且难以保证行为一致。

TensorIterator 把“如何遍历多维 Tensor”抽象出来，让逐元素 Kernel 只需表达“对一个元素（或一段向量）做什么”。对 `add` 而言，开发者写的 CPU/CUDA Kernel 概念上只需要表达 `a + alpha * b`，遍历、广播、并行都由 TensorIterator 处理。

它消费的正是[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)讨论的 Tensor 元数据：

1. shape / stride / storage_offset / dtype
2. TensorIterator 构造迭代空间，检测连续布局，划分并行块
3. 逐元素 Kernel 处理每个块

它不是所有算子的必经之路：矩阵乘法走厂商库，卷积有专用实现，Attention 用融合 Kernel（[第 6 节](#6-composite用组合代替重写)）。

一次调用里遍历方案怎样定出来、Kernel 怎样启动，见[第八章](#八执行)。

### 4. 直接 Kernel：`_softmax` 在 CUDA 上

softmax 的每个输出都依赖整行的最大值和指数和，不是「每个元素独立算」，套不进 TensorIterator。它在 CUDA 上的实现自己决定怎样划分线程、launch 哪个 Kernel。

#### 4.1 先手算一行

softmax 对一行 $$x$$ 算的是下式，$$m$$ 是这一行的最大值。先减去最大值再取指数，指数不会溢出，分子分母同乘 $$e^{-m}$$，结果不变：

$$
p_i = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}},\qquad m = \max_j x_j
$$

所以算一行要三步：求最大值、求指数和、逐个写出。前两步要读完整行才有结果，一行由几个线程分着算时，就得再把各线程的中间结果归约一次。下图用 4 个元素、2 个线程走一遍：

![两个线程算一行 softmax：[1, 2, 3, 4] 轮流分给两个线程，各自求最大值再合成 4，各自求指数和再合成 1.5530，最后每个线程写出自己那两个元素](/img/in-post/pytorch-dispatcher-and-operator-system-softmax-by-hand.svg)

- 线程 0 拿到 1 和 3，线程 1 拿到 2 和 4；各自的最大值 3、4 归约成 $$m = 4$$；
- 减去 4 再取指数：1、3 得 $$e^{-3} = 0.0498$$、$$e^{-1} = 0.3679$$，和是 0.4177；2、4 得 $$e^{-2} = 0.1353$$、$$e^{0} = 1$$，和是 1.1353；归约成 1.5530；
- 各写各的：0.0498 / 1.5530 = 0.0321，其余三个是 0.0871、0.2369、0.6439，四个数加起来是 1。

#### 4.2 实现函数划分线程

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

`host_softmax` 里这样的 launch 有十几处：`dim_size` 很小时走 `dispatch_softmax_forward`，一行的元素分到每个线程只有几个时用 `cunn_SoftMaxForwardReg`（全放在寄存器里），行能放进共享内存时用 `cunn_SoftMaxForwardSmem`，`dim` 不是最后一维（`inner_size` 不为 1）时用 `cunn_SpatialSoftMaxForward`。它们算的是同一件事，上面留的是最一般的一个。Kernel 本身也在这个文件里。

#### 4.3 Kernel 做两次归约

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

#### 4.4 从一行到整个 batch

![host_softmax 的并行划分：输入的每一行对应 grid 里的一个 block，block 内的线程轮流分摊这一行的元素，两次归约后写出](/img/in-post/pytorch-dispatcher-softmax-grid-blocks.svg)

**说明**：

- **一行一个 block**：输入和输出都是连续内存，第 r 个 block 用 `blockIdx.x` 算出自己那一行的起点，只读写这一行，block 之间互不相干。
- **block 内按步长分摊**：线程 t 从第 t 个元素开始，每次跳过 `blockDim.x` 个，所以一行的元素被 B 个线程轮流分走。写出结果的循环就是 `for (offset = threadIdx.x; offset < classes; offset += blockDim.x)`；两次归约用的 `ilpReduce` 分法相同，只是每次读相邻的 ILP 个元素。
- **归约发生在 block 内**：每个线程先在寄存器里攒出自己的 `threadMax` / `threadExp`，`blockReduceWarp` 借 block 的共享内存 `sdata` 把 B 个值合成一个。launch 时传的 `smem_reduction_sz` 就是给这一步用的。

#### 4.5 和 TensorIterator 写法对比

| 对比项 | TensorIterator（`add`） | 直接 Kernel（`_softmax`） |
|---|---|---|
| 谁决定遍历和并行划分 | TensorIterator | 实现函数自己：一行一个 block |
| 输入的内存布局 | 任意 stride，直接遍历 | 先 `contiguous()`，Kernel 按连续内存算指针 |
| Kernel 里写什么 | 一个元素怎么算 | 一个 block 的线程怎样协作算完一行：两次归约加一次写出 |
| launch 写在哪里 | Codegen 生成的循环模板里 | 实现函数里手写的 `<<<…>>>` |

Table: TensorIterator 写法与直接 Kernel 写法的差别

### 5. 厂商库：`mm` 调用 cuBLAS

#### 5.1 PyTorch 一侧只准备参数

```python title='两个 CUDA 矩阵相乘'
a = torch.randn(512, 256, device="cuda")
b = torch.randn(256, 128, device="cuda")
c = torch.mm(a, b)
```

`mm.out` 在 CUDA 槽位上登记的实现是 `mm_out_cuda`（`aten/src/ATen/native/cuda/Blas.cpp`）。这个实现里没有任何 Kernel，PyTorch 一侧做的全是准备参数：

1. `mm_out_cuda` 只有一行，转给 `addmm_out_cuda_impl(result, result, self, mat2, 0, 1)`：`mm` 被当成 `beta` = 0、`alpha` = 1 的 `addmm`（`beta × self + alpha × mat1 × mat2`）。
2. `addmm_out_cuda_impl` 检查两个输入都是二维、dtype 相同、所有 Tensor 在同一块 GPU 上（`checkAllSameGPU`），并把输出调整成 `(512, 128)`。
3. 构造 `cublasCommonArgs args(mat1, mat2, result)`（`cuBlasCommonArgs.h`），算出 cuBLAS 需要的全部参数：谁是第一个矩阵、三个维度、转置标记、leading dimension。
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

PyTorch 的源码到 [`cublasGemmEx`](#mm-gemmex) 为止：输入、输出和中间计算的类型各由一个参数指定，这里都是 32 位浮点。矩阵乘的 Kernel 在 `libcublas` 里，由库自己 launch，PyTorch 源码里搜不到。

#### 5.2 行主序的矩阵怎样交给列主序的 cuBLAS

cuBLAS 按**列主序**解释内存：先放第一列，再放第二列。PyTorch 的 Tensor 默认是**行主序**：先放第一行，再放第二行。把 PyTorch 的矩阵 X 原封不动地交给 cuBLAS，它读到的是 Xᵀ。

第 3 步用下面这个恒等式抵消这一差别，不搬任何数据：

$$
(A \times B)^T = B^T \times A^T
$$

![mm 把行主序的 A、B 交给列主序的 cuBLAS：交换两个指针，cuBLAS 读到的是 B 的转置和 A 的转置，算出的乘积按列写进内存是 19 22 43 50，PyTorch 按行读回正好是 A 乘 B](/img/in-post/pytorch-dispatcher-and-operator-system-mm-transpose.svg)

跟着图里的 2 × 2 例子走：

1. A = [[1, 2], [3, 4]] 在内存里是 `1 2 3 4`，B = [[5, 6], [7, 8]] 是 `5 6 7 8`。
2. PyTorch **交换两个指针**：第一个矩阵传 B 的地址，第二个传 A 的地址。
3. cuBLAS 按列读，第一个矩阵读成 [[5, 7], [6, 8]]，就是 Bᵀ；第二个读成 [[1, 3], [2, 4]]，就是 Aᵀ。
4. 它算 Bᵀ × Aᵀ。左上角是 5 × 1 + 7 × 2 = 19，左下角是 6 × 1 + 8 × 2 = 22，第二列是 43、50。
5. 结果按列写进内存：`19 22 43 50`。PyTorch 按行读，得到 [[19, 22], [43, 50]]，就是 A × B。

两次「读反」互相抵消，所以转置标记 `transa`、`transb` 都是 `'n'`（不转置）。回到 (512, 256) × (256, 128) 的例子，传给 `cublasGemmEx` 的参数是：

| 参数 | 值 | 从哪里来 |
|---|---|---|
| `a` / `b` / `c` | `b` 的指针 / `a` 的指针 / 输出的指针 | 交换过的两个输入，没有拷贝 |
| `transa` / `transb` | `'n'` / `'n'` | 两个输入都是行连续 |
| `m`、`n`、`k` | 128、512、256 | Bᵀ 是 128 × 256，Aᵀ 是 256 × 512，乘积是 128 × 512 |
| `lda` / `ldb` / `ldc` | 128 / 256 / 128 | leading dimension：列主序里相邻两列的起点相隔几个元素，等于原矩阵的 `stride[0]` |

Table: torch.mm(a, b) 传给 cublasGemmEx 的参数

> [!NOTE] 输入不是行连续时
> 输入本身是 `t()` 得到的转置视图时，cuBLAS 按列读到的是矩阵本身，而不是它的转置，这时对应的标记改成 `'t'`，由 cuBLAS 在计算时转置，仍然不拷贝。两维的 stride 都不是 1 的输入（例如隔列切片）没有办法用 leading dimension 描述，先 `clone` 成连续的再传。

#### 5.3 `x @ w` 也走到这里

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

#### 融合 Kernel：反过来，把几个算子写进一个 Kernel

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

定义、注册、实现三步到此完整。前面几次出现的 `wrapper_CUDA_add_Tensor`、`VariableType::add_Tensor`、`at::add` 都没有人手写，它们是 Codegen 生成的。

## 六、Codegen

### 1. 为什么需要代码生成

[第三章](#2-原生算子native_functionsyaml)的 `dot` 只有 7 行声明，它在每个后端上却都要一个包装函数、一句注册代码，另外还要 C++ 入口、Python 绑定、Autograd 包装和反向函数。`native_functions.yaml` 里有上千个算子，这些代码全部手写，会大量重复，还会出现 Schema 改了实现没改、新增一种形式忘了注册的问题。

所以开发者只写声明和函数主体，其余在构建时由 **torchgen** 按声明生成。生成 C++ 源码的一般做法（以及与宏、静态注册的配合）见[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)。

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

图里蓝色的三个方框是开发者手写的，分两处：**定义层的 YAML**（两个文件）和**实现层的函数主体**。函数主体怎么写，见[第五章「实现入口」](#1-实现入口被注册的那个函数)里 `dot` 和 `add` 的代码。橙色的五个方框由 Codegen 生成，前面都已经见过：

| 产物 | 名字 | 哪里用到 |
|---|---|---|
| Python Binding | `torch.add`、`Tensor.add` | 路径的起点（[第二章](#2-从-python-到-atadd)） |
| ATen C++ API | `at::add` | 拿着句柄进入 Dispatcher（[第二章](#2-从-python-到-atadd)） |
| 注册代码 | `m.impl("dot", TORCH_FN(wrapper_CPU__dot))` | 填 Operator Table（[第四章](#2-原生算子的注册dispatch-字段)） |
| Autograd 包装与反向函数 | `VariableType::add_Tensor`、`AddBackward0` | 第一次查表取到的函数（[第七章](#4-功能-key-与再次分发)） |
| Structured Kernel 胶水 | `wrapper_CUDA_add_Tensor` | 第二次查表取到的函数（[第八章](#1-后端实现的骨架metaimpl返回)） |

Table: Codegen 的五种产物在 x + y 路径上的位置

### 3. 自定义算子没有 Codegen

自定义算子不经过 torchgen，对应的几样东西来源如下：

| 原生算子里由 Codegen 生成的 | 自定义算子怎么得到 |
|---|---|
| 注册代码 | 开发者手写 `TORCH_LIBRARY_IMPL` / `lib.impl`（[第四章](#3-自定义算子的注册torch_library_impl)） |
| Python 入口 | 不用生成：`torch.ops.myops.scale` 在第一次访问时按算子名从 Operator Table 里查出来 |
| C++ 入口 `at::xxx` | 没有；C++ 里按名字向 Dispatcher 取 `OperatorHandle` 再调用 |
| Autograd 包装与反向函数 | 开发者自己提供反向（[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)） |

Table: 自定义算子没有 Codegen 时，各部分从哪里来

### 4. 读源码时怎样绕开生成代码

生成的代码只在构建目录里，源码树里搜不到 `wrapper_CUDA_add_Tensor`。读一个原生算子时，从声明直接跳到实现：先在 `native_functions.yaml` 里找到算子，再按 `dispatch` 字段（或 `structured_delegate` 指向的那一条）找 `aten/src/ATen/native/` 下的函数主体，生成代码只在需要时展开。

表填好了。下面回到 `x + y`，把[第二章](#二先走一遍x--y-从-python-到-kernel)略过的查表细节补上。

## 七、分发

`at::add` 调用的 `Dispatcher::call`（`aten/src/ATen/core/dispatch/Dispatcher.h`）只做三件事：

1. 算出本次调用的 **DispatchKeySet**；
2. 取其中优先级最高的 Key，在 `add.Tensor` 的 `dispatchTable_` 里读出对应的 `KernelFunction`；
3. 调用它。

[第二章](#二先走一遍x--y-从-python-到-kernel)直接给出了 KeySet 是 `{AutogradCUDA, CUDA}`。这一章用同一个例子（`x`、`y` 是 CUDA Tensor，`x` 需要梯度），看它怎样算出来、怎样变成数组下标、第二次查表怎样触发。

### 1. 输入 Tensor 自带的 KeySet

每个 Tensor 自带一个 KeySet，创建时就定好了。`x` 的 KeySet 是 `{AutocastCUDA, AutogradCUDA, ADInplaceOrView, CUDA}`，四个 Key 都是 Tensor 的构造函数放进去的（`c10/core/TensorImpl.cpp`）：

| Key | 怎么来的 | 作用 |
|---|---|---|
| CUDA | 由 Tensor 的 device（cuda）和布局（dense）决定 | 最后落到哪个后端的实现 |
| AutocastCUDA | 构造函数按后端自动加上（`getAutocastRelatedKeySetFromBackend`），不看有没有开 autocast | 开了 autocast 时，让有 autocast 实现的算子先转换 dtype |
| AutogradCUDA | 构造函数按后端自动加上（`getAutogradRelatedKeySetFromBackend`） | 让调用先经过 Autograd 包装 |
| ADInplaceOrView | 同上，和 AutogradCUDA 一起加 | in-place 算子和 view 算子要做的额外登记：版本号加一、记录 view 关系 |

Table: 一个普通 CUDA Tensor 的 KeySet 里四个 Key 的来源与作用

ADInplaceOrView 里的 AD 是 automatic differentiation（自动微分）的缩写，也就是 Autograd。

> [!NOTE] requires_grad 不在 KeySet 里
> `y` 不需要梯度，但它的 KeySet 和 `x` 完全一样，也带着 AutogradCUDA。上表里后三个 Key 是无条件加的。`requires_grad` 存在 Tensor 的 `AutogradMeta` 里，是 Autograd 包装被调用之后才去读的字段。所以 CPU 上的 `torch.zeros(3)` 的 KeySet 同样是 `{AutocastCPU, AutogradCPU, ADInplaceOrView, CPU}`。

用 `torch._C._dispatch_keys(x)` 可以打印一个 Tensor 的 KeySet。

### 2. 合并 DispatchKeySet

#### 2.1 四个集合，三步位运算

只看输入还不够：当前线程可能开着 autocast，可能在 `inference_mode` 里。这些状态存在线程局部变量（TLS）中，与输入的 KeySet 合并后才是本次调用的 **DispatchKeySet**。合并是四个集合的三步位运算（`DispatchKeyExtractor.h` 的 `getDispatchKeySetFromRawDispatchKeySet`）：

```text title='DispatchKeySet 的三步合并'
本次调用的 DispatchKeySet
    = ((各输入 KeySet 的 OR  |  TLS included)  -  TLS excluded)  &  这个算子的非 fallthrough 掩码
```

- **各输入 KeySet 的 OR**：`x` 和 `y` 的 KeySet 相同，OR 的结果还是那四个 Key。
- **TLS included**：一个线程局部的集合，无条件加进每次调用。默认含 ADInplaceOrView 和 BackendSelect；BackendSelect 是给 `torch.zeros(3, device="cuda")` 这类没有 Tensor 输入的工厂函数按 `device` 参数选后端用的。`torch.func` 的变换、tracing 等进入时往这里加自己的 Key。
- **TLS excluded**：另一个线程局部的集合，从结果里减掉。默认是 Autocast 一族，所以没开 autocast 时输入自带的 AutocastCUDA 不起作用；进入 `torch.autocast` 就是把对应的 Autocast Key 从这个集合里拿出来。

#### 2.2 非 fallthrough 掩码：跳过没事可做的 Key

前三项对所有算子一样，最后一项**非 fallthrough 掩码**与算子有关。fallthrough 是一种特殊的登记，表示「这个 Key 对这个算子没有事要做，跳过」。ADInplaceOrView 的实现只对两类算子有内容：in-place 算子（给版本号加一）和 view 算子（记录 view 关系）。`add.Tensor` 两者都不是，它在 ADInplaceOrView 这一格登记的就是 fallthrough，这是 `VariableFallbackKernel.cpp` 为所有算子注册的默认值。

如果每次都先调到一个什么也不做的函数再分发一次，就白走一跳。所以 Dispatcher 为每个算子预先算好一个「非 fallthrough 的 Key」掩码，合并时 AND 一下，这些 Key 就不会被选中。换成 `x.add_(y)`，ADInplaceOrView 上有真正的实现，就不会被掩掉。

#### 2.3 代入 `x + y`

| 步骤 | 运算 | 结果 |
|---|---|---|
| ① | 各输入 KeySet 做 OR | `{AutocastCUDA, AutogradCUDA, ADInplaceOrView, CUDA}` |
| ② | 加上 TLS included（ADInplaceOrView、BackendSelect），减去 TLS excluded（Autocast 一族） | `{AutogradCUDA, ADInplaceOrView, BackendSelect, CUDA}` |
| ③ | AND `add.Tensor` 的非 fallthrough 掩码，去掉 ADInplaceOrView 和 BackendSelect | `{AutogradCUDA, CUDA}` |

Table: z = x + y 的 DispatchKeySet 三步合并

#### 2.4 位图：KeySet 怎样变成数组下标

KeySet 在内存里是一个 64 位整数，三步运算各是一两条位指令，最高位的 1 决定读 `dispatchTable_` 的哪一格：

![DispatchKeySet 的位图、三步位运算与 dispatchTable_ 下标的计算](/img/in-post/pytorch-dispatcher-keyset-bits.svg)

**说明**：

- **一个后端 Key 占两类位**：`CUDA` = Dense 位 + CUDABit，`AutogradCUDA` = Autograd 位（源码名 `AutogradFunctionality`）+ CUDABit。AutocastCUDA 和 ADInplaceOrView 各占一个功能位。所以 `{AutocastCUDA, AutogradCUDA, ADInplaceOrView, CUDA}` 一共只有 5 个 1，CUDABit 由 `CUDA` 和 `AutogradCUDA` 共用。
- **BackendSelect 来自 TLS**：它和 ADInplaceOrView 一样在默认的 included 集合里，在 `add` 上也是 fallthrough，第 ③ 步一起被掩掉。
- **excluded 只减功能位**：默认的 excluded 是 Autocast 一族，第 ② 步减掉输入自带的 AutocastCUDA。
- **下标 = offset + 后端下标**：Dense、Autograd 这类分后端的功能在数组里占连续 16 格，其余功能各占 1 格；`offset` 是这个功能的第一格。后端下标 CPU 为 0、CUDA 为 1。

> [!NOTE] Java 经验参照：线程局部状态
> TLS 的 included / excluded 集合和 GradMode 标志是 C++ 的 `thread_local` 变量，相当于 Java 的 `ThreadLocal`，而不是 `InheritableThreadLocal`：新线程从初始值开始，不继承创建者的设置。在一个线程里进入 `torch.no_grad()` 或 `inference_mode()`，对自己另起的线程不生效；PyTorch 内部把任务交给别的线程时（`at::launch`、Autograd 引擎）用 `ThreadLocalState` 显式拍快照带过去。

### 3. 按优先级选 Key，查表

优先级就是位图里从高位到低位的顺序，功能 Key 都排在后端 Key 之前。`{AutogradCUDA, CUDA}` 里先取到 AutogradCUDA，读 `dispatchTable_[97]`。读到的内容有三种情况：

| 取到的 Key | 格子里是什么 | 接下来 |
|---|---|---|
| 功能 Key（AutogradCUDA、Functionalize、Python） | 包装 | 做完自己的事，把自己从 KeySet 里去掉，**再查一次表** |
| 后端 Key（CPU、CUDA、Meta） | 后端实现 | 算出结果，返回 |
| 任意 Key，但格子是空的 | 无 | 报 `NotImplementedError`（[第四章](#6-没有注册会怎样)） |

Table: 查表读到的三种格子

### 4. 功能 Key 与再次分发

#### 4.1 包装怎样触发第二次查表

AutogradCUDA 上登记的是 Codegen 生成的 Autograd 包装。它去掉自己再查一次表，所以一次 `add` 调用两次经过 Dispatcher：

{% include anim.html name="pytorch-dispatcher-and-operator-system-dispatch-steps" title="z = x + y 的三步位运算、两次查表与再次分发的逐步演示（只画用到的 7 个位和 dispatchTable_ 里用到的槽位），最后对比 inference_mode" %}

1. Dispatcher：DispatchKeySet = {AutogradCUDA, CUDA}，取最高优先级的 AutogradCUDA，第一次分发到 Autograd 包装。
2. Autograd 包装：检查 `requires_grad`，创建 `AddBackward0`，保存反向所需的值；用 `ks & after_autograd_keyset` 去掉 Autograd，再次调用 `add.Tensor(x, y)`。同时 `AutoDispatchBelowADInplaceOrView` 把 Autograd 和 ADInplaceOrView 加入 TLS excluded，管的是后端实现里再嵌套调用的算子。
3. Dispatcher：KeySet 只剩 {CUDA}，第二次分发到 CUDA 上的实现（图中的 CUDA kernel）。
4. CUDA 上的实现：`wrapper_CUDA_add_Tensor` → TensorIterator → launch CUDA Kernel，返回结果 Tensor。
5. Autograd 包装给结果挂上 `grad_fn = AddBackward0`，返回 `z`。

两条返回箭头都沿调用栈经过 Dispatcher 原路返回，图里直接画到接收方。

#### 4.2 两次查表之间，`grad_fn` 存在哪里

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

Functionalize、Python Dispatch、Vmap 也是这样：注册在功能 Key 上的一层包装，做完自己的事后再次分发。

#### 4.3 `no_grad` 与 `inference_mode`：查几次表

两者都能关掉求导，区别在 Autograd 包装还会不会被调用。

| 写法 | 改了什么 | 合并出的 KeySet | 查几次表 |
|---|---|---|---|
| 普通状态 | 无 | `{AutogradCUDA, CUDA}` | 两次，包装里记录 `grad_fn` |
| `torch.no_grad()` | 只把线程局部的 GradMode 标志置为关（`c10/core/GradMode.cpp`） | `{AutogradCUDA, CUDA}` | 两次。包装读到 GradMode 关闭，不记录 `grad_fn`，直接再分发 |
| `torch.inference_mode()` | 把 Autograd 一族 Key 加进线程局部的 excluded 集合（`c10/core/InferenceMode.h`） | `{CUDA}` | 一次，直接到 CUDA |

Table: no_grad 与 inference_mode 关掉求导的不同做法

`no_grad` 省的是建图的工作，`inference_mode` 连进包装的那一跳也省掉，所以更快一点；代价是它产出的 Tensor 不能再参与求导。

`inference_mode` 的 `{CUDA}` 是这样算出来的，与普通状态只差 TLS：

| 步骤 | 普通状态 / `no_grad` | `inference_mode` |
|---|---|---|
| TLS included | ADInplaceOrView、BackendSelect | BackendSelect |
| TLS excluded | Autocast 一族 | Autocast 一族、Autograd 一族 |
| ② 加 included、减 excluded | `{AutogradCUDA, ADInplaceOrView, BackendSelect, CUDA}` | `{ADInplaceOrView, BackendSelect, CUDA}` |
| ③ 掩掉 fallthrough | `{AutogradCUDA, CUDA}` | `{CUDA}` |

Table: 普通状态与 inference_mode 下三步合并的差别

右列按 `x`、`y` 在 `inference_mode` 之外创建来算，第 ② 步里的 ADInplaceOrView 是它们自带的。在 `inference_mode` 里创建的 Tensor 本身就不带 AutogradCUDA 和 ADInplaceOrView，最后同样只剩 `{CUDA}`。

### 5. boxed / unboxed 调用约定

`dispatchTable_` 是一个数组，各个算子的参数个数和类型却不同，格子里的 `KernelFunction` 要能装下任意签名的函数。它支持两种传参约定：

| 调用约定 | 参数怎么传 | 实现函数的签名 | 谁在用 |
|---|---|---|---|
| unboxed（不装箱） | 按 C++ 原本的类型直接传 | 每个算子各不相同，例如 `Tensor(const Tensor&, const Tensor&, const Scalar&)` | `at::add` 这样的 C++ 入口<br/>绝大多数后端实现 |
| boxed（装箱） | 每个参数包成一个 `IValue`，依次压进一个栈（`std::vector<IValue>`），返回值也放回栈上 | 所有算子都一样：`void(const OperatorHandle&, DispatchKeySet, Stack*)` | TorchScript 解释器<br/>对所有算子生效的 fallback，例如把调用转给 Python 的 `pythonFallback` |

Table: unboxed 与 boxed 两种调用约定

`IValue` 是一个能装下 Tensor、整数、浮点数、列表等任意参数类型的统一容器。boxed 的用处是「一个函数处理所有算子」：fallback 不知道自己会被哪个算子调用，只能用统一的签名接收参数。一个实现只需按其中一种约定写，另一种由 `aten/src/ATen/core/boxing/` 里的模板自动生成适配代码。这种「抹掉具体类型、用统一签名调用」的做法是 C++ 的类型擦除，见[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)。

> [!NOTE] Java 经验参照：装箱
> 名字和 Java 的装箱是同一个意思。Java 把 `int` 包成 `Integer`，才能放进 `List<Object>` 这类统一的容器，或者经反射的 `Method.invoke(Object... args)` 传递；这里把 `Tensor`、`double`、`int64_t` 包成 `IValue`，才能用同一个函数签名调用任意算子。boxed 调用相当于反射调用，unboxed 调用相当于直接调用方法；代价也相同，多一次包装和拆开。

### 6. Dispatcher 的职责边界

Dispatcher 管的是「调用谁」，不是计算本身。一次算子调用里各部分的分工是：

- **Dispatcher**：决定调用谁；
- **实现 / Kernel**：真正计算数值；
- **Autograd**：注册在功能 Key 上的一层包装；
- **编译器**：可能在调用前后重写计算路径（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）。

分发开销只是执行时间的一部分。[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)用 Profiler 区分 Python 开销、分发开销、Kernel 开销和同步开销。

> [!NOTE] Java 经验参照：重载与虚方法分发
> Java 的重载在编译期按参数的静态类型决定，虚方法调用按**一个**接收者对象的运行时类型选实现，一次调用选一次。Dispatcher 的 key 来自**全部** Tensor 参数的 KeySet 加线程局部状态，而且一次调用可以查多次表（功能 Key → 后端 Key）。所以同一行 `x + y`，输入换成 Meta Tensor 或者外面套一层 `inference_mode`，走的实现就不同，代码一个字不用改。`add.Tensor` 与 `add.Scalar` 之间的 overload 选择发生在更早的 Python 绑定里，那一步对应 Java 的重载决议，只是在运行时按实参类型做。

## 八、执行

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

其他四种写法的实现在运行时有什么不同，放在[本章后面](#5-其他写法在运行时的差别)。

### 1. 后端实现的骨架：meta、impl、返回

第二次查表取到的 `wrapper_CUDA_add_Tensor`，函数体只有四句：

```cpp title='Codegen 生成的 wrapper_CUDA_add_Tensor（RegisterCUDA，去掉命名空间并折行）'
at::Tensor wrapper_CUDA_add_Tensor(const at::Tensor & self, const at::Tensor & other,
                                   const at::Scalar & alpha) {
  // !ref be-op
  structured_ufunc_add_CUDA_functional op;
  // !ref be-meta
  op.meta(self, other, alpha);
  // !ref be-impl
  op.impl(self, other, alpha, op.outputs_[0]);
  // !ref be-ret
  return std::move(op.outputs_[0]);
}
```

**说明**：

- [`op`](#be-op)：Codegen 为这个算子生成的类的对象，继承自 `TensorIteratorBase`，遍历方案就存在它里面。
- [`op.meta`](#be-meta)：跑手写的 `TORCH_META_FUNC2(add, Tensor)`（[第五章](#1-实现入口被注册的那个函数)）。它不读写数据，但把后面要用的东西都定好了，包括分配输出 Tensor，存在 `op.outputs_[0]` 里。
- [`op.impl`](#be-impl)：在 meta 配置好的遍历方案上启动 Kernel，把结果写进 `op.outputs_[0]`。
- [`return`](#be-ret)：把输出 Tensor 移出来返回。

### 2. meta：TensorIterator 定出遍历方案

#### 2.1 从形状算出每个操作数的 stride

两个输入 shape 相同时看不出遍历方案的作用，换一个广播的例子，在 CPU 上算：

```python title='(2, 3) 加 (3,) 的广播加法'
x = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
y = torch.tensor([10., 20., 30.])
z = x + y        # [[11, 22, 33], [14, 25, 36]]
```

内存里 `x` 有 6 个数，`y` 只有 3 个，输出要写 6 个。位置 (i, j) 该读哪个数，由 stride 算：

$$
\text{offset}(i, j) = i \times \text{stride}[0] + j \times \text{stride}[1]
$$

- `x` 的 shape 是 (2, 3)，stride 是 (3, 1)；
- `y` 的 shape 是 (3,)，stride 是 (1,)。广播时补成 (2, 3)，新增的那一维 stride 取 **0**，得到 (0, 1)：i 从 0 变到 1，偏移不变，又从头读一遍。这与[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)里 `expand()` 的做法相同，不复制数据。

![广播加法怎样读内存：x 按 stride (3, 1) 读完 6 个数，y 按 stride (0, 1) 把 3 个数读两遍，写出 6 个结果](/img/in-post/pytorch-dispatcher-and-operator-system-broadcast.svg)

第二行第一个输出：`x` 的偏移是 1 × 3 + 0 = 3，读到 4；`y` 的偏移是 1 × 0 + 0 = 0，读到 10；写出 14。

对非连续输入（如 `x.transpose(0, 1) + 1`），TensorIterator 直接按任意 stride 遍历，不强制 `contiguous()`。何时复制、何时直接遍历，是[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)的话题之一。

#### 2.2 `TensorIteratorBase::build` 的六步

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

所有操作数 shape 相同且都是连续布局时，第 3 到 6 步由 `fast_set_up` 代替：分配一个连续的输出，把整个迭代空间当成一个一维数组。[第二章的例子](#二先走一遍x--y-从-python-到-kernel)两个输入都是连续的 `(2, 3)`，走的就是这条快速路径。

#### 2.3 设备不一致在这里报错

输入不在同一设备时，报错也出在 meta，而不是出在分发时：`add` 的声明里写着 `device_check: NoCheck   # TensorIterator`，设备一致性由 TensorIterator 在配置遍历方案时检查（`aten/src/ATen/TensorIterator.cpp`，「Expected all tensors to be on the same device」）。没有写 `NoCheck` 的算子（如 `dot`），由 Codegen 在包装函数里生成一段检查，就是[第四章](#2-原生算子的注册dispatch-字段) `wrapper_CUDA__dot` 开头的那几句。两种情况都发生在选中后端实现之后。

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

无论哪种写法，执行结束时都要产出一个元数据正确的结果 Tensor：shape、stride、dtype、device、Storage；如果经过了 Autograd 包装，还带有 `grad_fn`。

返回的路径是进来时的逆序：

1. 后端实现把 meta 阶段分配、impl 阶段写入的输出 Tensor 返回给 Dispatcher 的调用者。
2. 调用者是 Autograd 包装（[第七章「功能 Key 与再次分发」](#4-功能-key-与再次分发)）：再次分发的那一行返回后，它用 `set_history` 把 `AddBackward0` 挂到结果上。
3. Autograd 包装返回到 `at::add`，再返回到 Python Binding。Binding 把 C++ 的 Tensor 包成 Python 对象，也就是 `z`。

### 5. 其他写法在运行时的差别

前四节是 TensorIterator 写法。另外四种写法，被 Dispatcher 调用之后的过程不同：

| 写法 | 实现函数被调用后做什么 | 会不会再进 Dispatcher | 函数体怎么写 |
|---|---|---|---|
| 直接 Kernel | 自己划分 grid 和 block，手写 launch；同样是排进 Stream 后返回 | 不会 | [第五章「直接 Kernel」](#4-直接-kernel_softmax-在-cuda-上) |
| 厂商库 | 准备好参数调库函数，Kernel 由库 launch | 不会 | [第五章「厂商库」](#5-厂商库mm-调用-cublas) |
| Composite | 调用子算子 | 会，每个子算子至少一次 | [第五章「Composite」](#6-composite用组合代替重写) |
| Meta | 只推导元数据，返回没有数据的 Tensor | 不会 | [第五章「Meta 实现」](#7-meta-实现为什么也要写) |

Table: 另外四种写法的实现在运行时的行为

#### 5.1 Composite：`torch.softmax` 一次调用三次进入 Dispatcher

例子是[第五章「直接 Kernel」](#4-直接-kernel_softmax-在-cuda-上)里那次调用：`x` 是 CUDA 上需要梯度的 `(4, 50257)` Tensor，`p = torch.softmax(x, dim=-1)`。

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
| 3 | `_softmax` | CUDA | `softmax_cuda_out`，[第五章](#4-直接-kernel_softmax-在-cuda-上)的直接 Kernel 实现 |

Table: torch.softmax 一次调用里三次查表各取到什么

**说明**：

- 反向节点记在子算子 `_softmax` 上，不在 `softmax.int` 上。`derivatives.yaml` 里只有 `_softmax` 的公式，没有 `softmax.int` 的。这就是[第五章](#6-composite用组合代替重写)说的「Autograd 自动可用」：Composite 实现不用写反向，子算子各自记录。
- 一次用户可见的算子调用，在 Profiler 中可能表现为多个子算子和多个 Kernel。这里是 `aten::softmax` 下面套一个 `aten::_softmax`。

#### 5.2 Meta：不启动任何 Kernel

```python title='meta device 上做加法：只算 shape，不启动 Kernel'
with torch.device("meta"):
    x = torch.empty(2, 3)
    y = torch.empty(3)
    z = x + y          # DispatchKeySet = {AutogradMeta, Meta}，最终落到 Meta
print(z.shape)         # torch.Size([2, 3])
```

这次调用最后落到 Meta 槽位。`add.Tensor` 在这一格登记的是手写的 `add_Tensor_meta`（[第五章「实现入口」](#1-实现入口被注册的那个函数)）：它按两个输入的 shape 和 dtype 算出广播后的输出 shape `(2, 3)` 和 dtype，构造一个只有元数据、没有数据的 Tensor 返回。没有遍历，不 launch Kernel。

这是大模型结构分析和编译器图捕获能在没有 GPU 的机器上进行的原因：几十 GB 的模型在 meta device 上只占元数据的内存，每个算子仍然走完整的分发路径，shape 推断的结果和真实执行一致。

### 6. 换一个上下文

`x + y` 这行代码不变，换掉输入或上下文，读到的格子就不同：

| 上下文 | DispatchKeySet | 查表 | 最后执行 |
|---|---|---|---|
| CUDA，`x` 需要梯度 | `{AutogradCUDA, CUDA}` | 两次 | 记录 `AddBackward0`；CUDA Kernel |
| CUDA + `no_grad` | `{AutogradCUDA, CUDA}` | 两次 | 不记录；CUDA Kernel |
| CUDA + `inference_mode` | `{CUDA}` | 一次 | CUDA Kernel |
| CPU，输入都不需要梯度 | `{AutogradCPU, CPU}` | 两次 | 不记录；向量化的 CPU 循环 |
| Meta | `{AutogradMeta, Meta}` | 两次 | 不记录；`add_Tensor_meta` 只推断元数据 |
| 新硬件，没有注册 `add` | `{AutogradPrivateUse1, PrivateUse1}` | 两次以上 | 自动生成的默认实现 → `add.out` → 回退 CPU 或报错（[《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html)） |

Table: 不同上下文下 x + y 的 DispatchKeySet 与路径

六行的 Python 代码、`at::add`、`add.Tensor` 这一行表都相同，变的只有 DispatchKeySet。真实的调用栈还可能多几跳，例如 Functionalization、Python Dispatch、编译时的图捕获，它们也是集合里多出来的功能 Key，同样做完自己的事再查一次表。

## 九、本文小结

### 1. 几个容易混淆的名字

| 名字 | 属于 | 说明 | 何时产生、在哪里 |
|---|---|---|---|
| `torch.add` | 运行态 · 入口 | Python 绑定，解析参数、选重载，再调 `at::add` | 构建时生成 |
| `at::add` | 运行态 · 入口 | C++ 入口，调用 Dispatcher | 构建时生成的头文件里的内联函数 |
| `wrapper_CUDA_add_Tensor` | 开发态 · 注册 | 填在 `add.Tensor` 一行 CUDA 格里的函数，由 Dispatcher 调用 | 构建时生成的 `RegisterCUDA` 源文件；编进 `libtorch_cuda` |
| `at::native::dot` | 开发态 · 实现 | 函数主体，由槽位里的包装函数调用。`add` 没有同名的函数，主体是 meta 函数加 `ufunc::add` | 手写，在 `aten/src/ATen/native/` |
| `native_functions.yaml` | 开发态 · 定义 | 原生算子的 Schema 与 dispatch 声明 | 手写，在源码树 `aten/src/ATen/native/`；只在构建时被 torchgen 读取 |
| Native Functions | 双重身份 | 声明在 YAML，函数主体在 `ATen/native/` | 同上两行 |
| Operator Table | 两个角度的交汇点 | Dispatcher 单例里的全部 `OperatorEntry` | 进程内存里；共享库加载时由注册代码填入 |
| DispatchKeySet | 运行态 · 分发 | 一次调用里可能适用的 Key 的位集合 | 每次算子调用时由输入 Tensor 与 TLS 现算，不保存 |
| Autograd 包装 | 注册在功能 Key 上的实现 | 记录反向节点，再次分发到后端 | 构建时按 `derivatives.yaml` 生成 |
| TensorIterator | 实现的一种写法 | 逐元素 / 归约算子的通用遍历框架，不是必经之路 | 手写的 C++ 类，在 `aten/src/ATen/TensorIterator.h`；每次调用在实现函数里构造一个 |
| ATen | 基础库 | 提供 `at::Tensor`、`at::*` API 和 `at::native::*` 实现所在的 C++ 库，横跨入口与实现 | 源码在 `aten/src/ATen/`，编进 `libtorch` |

Table: 几个容易混淆的名字

### 2. 源码阅读的顺序

1. 在 `native_functions.yaml` 里找到算子的 Schema 与 `dispatch` 字段；写了 `structured_delegate` 的，跳到它指向的那一条；
2. 到 `aten/src/ATen/native/` 找 `dispatch` 指向的函数主体；
3. 看它是哪一种写法：TensorIterator、直接 Kernel、厂商库还是 Composite；
4. 在 `derivatives.yaml` 里找反向公式；
5. 用 Meta Tensor 验证 shape 推断；
6. 用 Profiler 看实际 launch 了哪些 Kernel。

### 3. 本篇涉及的源码位置

本篇讨论的机制在源码中的位置（对应[《PyTorch 整体介绍》](/pytorch-overall-introduction.html)的代码地图）：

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

往这张表里加东西有两个方向：[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)加一行，用 C++ 和 CUDA 写一个自定义算子，完成定义、注册、实现三步；[《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html)填一列，接入一种新硬件。

## 十、自测

1. `native_functions.yaml` 里一个算子写了 `dispatch: CPU: dot`、`CUDA: dot_cuda`，没写 Autograd，反向从哪来？

   <details markdown="1"><summary>答案</summary>

   从 `derivatives.yaml`：Codegen 据此生成 `VariableType` 里的 Autograd 包装，注册到 Autograd key；没有导数条目的算子在 Autograd key 上落到默认的 Autograd fallback。Schema、后端实现、导数公式是三处声明。

   </details>

2. 一个 Tensor 同时带 CUDA 与 AutogradCUDA 两个 key，开了 autocast，调用 `mm` 时 Dispatcher 依次命中哪些 key？

   <details markdown="1"><summary>答案</summary>

   `mm` 有 autocast 实现，按优先级：AutocastCUDA（转换 dtype 后重新分发）→ AutogradCUDA（记录 `grad_fn`，排除自己重新分发）→ CUDA（计算数值的后端实现）。每层在重新分发前把自己排除：Autocast 用 `ExcludeDispatchKeyGuard`，Autograd 的生成代码用 `ks & c10::after_autograd_keyset` 调 redispatch。

   </details>

3. `torch.add`、`at::add`、`wrapper_CUDA_add_Tensor` 三个名字各是什么？

   <details markdown="1"><summary>答案</summary>

   `torch.add` 是 Python 绑定入口；`at::add` 是 Codegen 生成的 C++ 入口，调 Dispatcher；`wrapper_CUDA_add_Tensor` 是填在 `add.Tensor` 一行 CUDA 格里的函数，由 Dispatcher 调用。三个都是 Codegen 生成的，开发者手写的是第三个里面用到的 meta 函数和 `ufunc::add`。

   </details>

4. 为什么说 TensorIterator “不是必经之路”？它替代了什么？

   <details markdown="1"><summary>答案</summary>

   它是实现逐元素与归约算子的通用框架——处理广播、类型提升、内存布局、多线程 / 向量化分块，让 `add`、`mul`、`sum` 只写一个标量 lambda；矩阵乘、卷积、attention 这些不走它，直接调 cuBLAS / cuDNN / 自定义 kernel。

   </details>

5. `torch.ops.aten.add.Tensor` 这个名字里 `add` 与 `Tensor` 各是什么？为什么有 `add.Scalar`、`add.out`？

   <details markdown="1"><summary>答案</summary>

   `add` 是算子名，`Tensor` 是 overload 名——同名不同 Schema（`Tensor + Tensor`、`Tensor + Scalar`、写入 `out=` 的版本）各是一个独立的 `OperatorEntry`；`torch.ops.aten.add(...)` 按顺序拿实参套各个重载的 Schema，`torch.add` 由 Python Binding 选（`add.Scalar` 只给 C++ 用）。详见[第三章「重载」](#4-重载一个算子名下按-schema-区分的几个版本)。

   </details>

6. `x`、`y` 是 CUDA Tensor，`x` 需要梯度。在普通状态、`torch.no_grad()`、`torch.inference_mode()` 下各执行一次 `x + y`，分别查几次表？`z.grad_fn` 各是什么？

   <details markdown="1"><summary>答案</summary>

   两次、两次、一次。普通状态和 `no_grad` 的 DispatchKeySet 都是 `{AutogradCUDA, CUDA}`，都要先进 Autograd 包装；`no_grad` 只改 GradMode 标志，包装读到它关闭就不建节点。`inference_mode` 把 Autograd 一族加进 TLS excluded，KeySet 只剩 `{CUDA}`。`z.grad_fn` 依次是 `AddBackward0`、`None`、`None`。

   </details>

7. A = [[1, 2], [3, 4]]，B = [[5, 6], [7, 8]]，都是行主序。如果 PyTorch 不交换指针，把 A、B 依次交给按列主序计算的 cuBLAS，转置标记都是 `'n'`，输出按行读回来是什么？

   <details markdown="1"><summary>答案</summary>

   是 B × A = [[23, 34], [31, 46]]，不是 A × B。cuBLAS 读到 Aᵀ 和 Bᵀ，算出 Aᵀ × Bᵀ = (B × A)ᵀ，按列写进内存，按行读回就是 B × A。交换指针之后算的是 Bᵀ × Aᵀ = (A × B)ᵀ，读回来才是 A × B = [[19, 22], [43, 50]]。

   </details>

[^q0]: 由 **Dispatcher** 决定，依据是一张按算子组织的表（Operator Table）：一个算子一行，一个 DispatchKey 一列，格子里是函数。`x + y` 经 Python 绑定和 `at::add` 进到 `add.Tensor` 这一行，要查两次表（[第二章](#二先走一遍x--y-从-python-到-kernel)）：第一次按 KeySet `{AutogradCUDA, CUDA}` 取到 Autograd 包装，记录 `AddBackward0`，把 Autograd 去掉；第二次按 `{CUDA}` 取到 `wrapper_CUDA_add_Tensor`，它先定输出和遍历方案，再启动 Kernel（[第八章](#八执行)）。KeySet 由输入 Tensor 自带的 Key 和线程局部状态现算（[第七章](#七分发)），所以换成 CPU Tensor、Meta Tensor，或者套一层 `inference_mode`，同一行代码会读到不同的格子。格子里的函数来自算子开发者：在 `native_functions.yaml` 里声明，在 `ATen/native/` 里实现，由 Codegen 生成注册代码，共享库加载时填进表里（[第三](#三定义算子)至[六章](#六codegen)）。
