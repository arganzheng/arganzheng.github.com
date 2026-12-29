---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（08）：扩展 PyTorch（上）——C++ 扩展与自定义算子"
subtitle: "Extending PyTorch, Part 1: C++ Extensions and Custom Operators"
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)把算子系统拆成两个维度：开发者在构建时**定义 → 注册 → 实现**，用户在运行时**入口 → 分发 → 执行**，两者通过 Operator Table 交汇。那一篇看的是 PyTorch 自带的算子怎样填表、怎样查表，例子是 `add`。

这一篇换到开发者的位置：**自己写一个算子，把它接入 PyTorch 的算子系统**[^q0] 。

这是从“阅读框架”走向“扩展框架”的关键一步。AI-Infra 工作中大量的实际需求都落在这里：一个融合 Kernel、一个新硬件的后端适配、一个推理引擎的定制算子，最终都要经过同样的路径。

本文用一个刻意简单的算子贯穿全文：`scale_shift(x, alpha, beta) = alpha * x + beta`。它简单到不会分散注意力，又足够涉及 Tensor 元数据、dtype、device、Autograd 和构建系统的全部问题。通过这个实际例子，可以了解一个算子是怎么正确完成定义、注册与实现，并能通过 Autograd、Meta、测试和构建检验的完整过程。

## 一、总览：三个概念与本文主线

写一个自定义算子要回答三个问题：要做哪几件事、用什么工具做、按什么顺序练。本文按这三个问题组织：第二章回答第一个（三步），第三章回答第二个（两种接入方式），第四章补上进入 C++ 之前的构建基础；第五到第八章回答第三个，把 `scale_shift` 从 Python 实现逐步下沉到 C++ CPU、CUDA，最后补上 Autograd 与 Meta；第九、十章是四个阶段都要做的两件事：测试与 Benchmark，构建、ABI 与分发。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先讲概念与构建基础，再分四个阶段实现一个自定义算子，最后测试与分发
flowchart TB
    subgraph CONCEPT["概念与构建基础（第二至四章）"]
        direction TB
        C2["<b>三步：定义、注册、实现（第二章）</b><br/>• 写下 Schema<br/>• 把实现挂到 DispatchKey<br/>• 写符合 Schema 的函数"]
        C3["<b>两种接入方式（第三章）</b><br/>• Python 侧：torch.library<br/>• C++ 侧：TORCH_LIBRARY 宏族<br/>• 混用与选型"]
        C4["<b>扩展的构建基础（第四章）</b><br/>• C++ 扩展依赖 PyTorch 的什么<br/>• 三种构建方式<br/>• 最小可编译骨架"]
        C2 -- "三步用什么工具写" --> C3
        C3 -- "要写 C++，先能编译和加载" --> C4
    end
    subgraph STAGE["四个阶段（第五至八章）"]
        direction TB
        C5["<b>阶段一：Python 实现（第五章）</b><br/>• 先定义，再实现<br/>• 建立契约与参考结果"]
        C6["<b>阶段二：C++ CPU 实现（第六章）</b><br/>• 检查输入<br/>• stride 与 dtype 的处理<br/>• data_ptr 的边界"]
        C7["<b>阶段三：CUDA 实现（第七章）</b><br/>• 读懂 Kernel 的几个概念<br/>• Kernel 与 launch 函数<br/>• 异步语义"]
        C8["<b>阶段四：Autograd 与 Meta（第八章）</b><br/>• 注册 Autograd<br/>• 注册 Meta / Fake 实现<br/>• 完成后的 Operator Table"]
        C5 -- "实现下沉到 C++" --> C6
        C6 -- "同一契约搬到 GPU" --> C7
        C7 -- "补上求导与编译追踪要的槽位" --> C8
    end
    subgraph CROSS["四个阶段都要做的两件事（第九、十章）"]
        direction TB
        C9["<b>测试与 Benchmark（第九章）</b><br/>• 正确性、Autograd 与系统集成<br/>• opcheck 与 gradcheck"]
        C10["<b>构建、ABI 与分发（第十章）</b><br/>• 从 JIT load 到 setup.py<br/>• ABI 绑定<br/>• 分发策略与运行时检查"]
        C9 -- "交给别人也能用" --> C10
    end
    C4 -- "动手：先用 Python 定下契约" --> C5
    C8 -- "槽位填齐了，验证对不对、快不快" --> C9
    classDef concept fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef stage fill:#fde7c8,stroke:#c98a00,color:#222
    classDef cross fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2,C3,C4 concept
    class C5,C6,C7,C8 stage
    class C9,C10 cross
```

**说明**：

- **三步**：自定义算子和原生算子一样要定义 Schema、注册实现、编写实现，只是三步都要自己做（[第二章](#二三步定义注册实现)）。
- **两种接入方式**：三步可以在 Python 侧用 `torch.library` 做，也可以在 C++ 侧用 `TORCH_LIBRARY` 做，两者填的是同一张 Operator Table（[第三章](#三两种接入方式torchlibrary-与-torch_library)）。
- **扩展的构建基础**：一段 C++ 代码怎样编译成共享库、加载进进程、变成 Python 里可调用的算子（[第四章](#四进入-c-之前扩展的构建基础)）。
- **阶段一**：先用 Python 定义并实现 `scale_shift`，把契约和参考结果定下来（[第五章](#五阶段一python-实现建立契约)）。
- **阶段二**：用 C++ 写 CPU 实现，处理输入检查、stride 和 dtype（[第六章](#六阶段二c-cpu-实现)）。
- **阶段三**：写 CUDA Kernel 和 launch 函数，并说明 GPU 调用的异步语义（[第七章](#七阶段三cuda-实现)）。
- **阶段四**：补上 Autograd 和 Meta / Fake 实现，让算子能求导、能被 `torch.compile` 追踪（[第八章](#八阶段四autograd-与-meta)）。
- **测试与 Benchmark**：正确性、梯度和系统集成各测什么，用 `opcheck`、`gradcheck` 检查，再测性能（[第九章](#九测试与-benchmark)）。
- **构建、ABI 与分发**：从开发机上的 JIT 编译换到可发布的包，处理 PyTorch、CUDA 与 C++ ABI 的绑定（[第十章](#十构建abi-与分发)）。

先看全文要走完的一条链：一段 C++ / CUDA 源码怎样变成 Operator Table 里的一行，一次 `torch.ops.myops.scale_shift(...)` 调用又怎样从这一行里取到实现。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：一个自定义算子从源码到被调用：构建、加载时注册、Operator Table、运行时分发
flowchart TB
    SRC["<b>扩展源码（第四、六、七章）</b><br/>• scale_shift.cpp、scale_shift_cuda.cu<br/>• 实现函数 + TORCH_LIBRARY 宏"]
    SO["<b>共享库 .so（第四、十章）</b><br/>链接 libtorch、libc10，绑定 PyTorch 版本与 ABI"]
    INIT["<b>加载时的静态初始化（第三章）</b><br/>m.def 写入 Schema，m.impl 写入函数指针"]
    PYREG["<b>Python 侧 torch.library（第三、八章）</b><br/>register_autograd、register_fake"]
    OT[("<b>Operator Table 中的一行（第二章）</b><br/>myops::scale_shift：Schema + CPU / CUDA / Autograd / Meta（Fake）槽位")]
    CALLER["<b>用户调用</b><br/>torch.ops.myops.scale_shift(x, 2.0, 1.0)"]
    DISP["<b>Dispatcher</b><br/>按 DispatchKeySet 在这一行里取槽位"]
    AG["<b>Autograd 包装（第八章）</b><br/>保存 ctx，去掉 Autograd Key 再分发"]
    KER["<b>后端实现（第六、七章）</b><br/>scale_shift_cpu 或 scale_shift_cuda"]
    FAKE["<b>Fake 实现（第八章）</b><br/>只给出输出的 shape / dtype / device / stride"]
    SRC -->|"cpp_extension 调用 g++ / nvcc"| SO
    SO -->|"import 或 load_library"| INIT
    INIT -->|"建一行，填 CPU / CUDA 槽位"| OT
    PYREG -->|"填 Autograd、Fake"| OT
    CALLER --> DISP
    OT -->|"运行时查表"| DISP
    DISP -->|"真实 Tensor"| AG
    AG --> KER
    DISP -->|"FakeTensor：torch.compile 追踪时"| FAKE
```

- **扩展源码**：实现函数（`scale_shift_cpu`、`scale_shift_cuda`）和 `TORCH_LIBRARY` / `TORCH_LIBRARY_IMPL` 宏写在同一批 `.cpp` / `.cu` 文件里，由开发者维护。
- **共享库 `.so`**：`torch.utils.cpp_extension` 调用编译器和链接器在构建期产生，存在缓存目录或安装后的包目录里；它针对某一个 PyTorch 版本、CUDA 版本和 C++ ABI 编译。
- **加载时的静态初始化**：`.so` 被 `import` 或 `torch.ops.load_library` 加载进进程时执行一次，宏展开出的静态对象在构造时调用 `m.def` / `m.impl`。
- **Python 侧 `torch.library`**：包的 `__init__.py` 在加载 `.so` 之后执行 `register_autograd`、`register_fake`，给同一行补上反向规则和元数据推断。
- **Operator Table 中的一行**：进程内 `c10::Dispatcher` 持有的注册表里属于 `myops::scale_shift` 的条目，含一条 Schema 和每个 DispatchKey 一个槽位；进程退出即消失，每次启动重新注册。
- **Dispatcher**：每次调用时根据输入 Tensor 和线程状态算出 DispatchKeySet，从这一行里取优先级最高的非空槽位；槽位为空就是 `NotImplementedError`。
- **Autograd 包装、后端实现、Fake 实现**：槽位里放的三类函数。真实 Tensor 先过 Autograd 包装再到 CPU / CUDA 实现；`torch.compile` 追踪时的 FakeTensor 只走 Fake 实现，不运行 Kernel。

### 1. 要做哪几件事？——三步

[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)里开发态的三步对自定义算子完全适用：**定义** Schema、**注册**实现到 DispatchKey、**编写实现**。原生算子由 Codegen 帮忙生成大部分粘合代码；自定义算子这三步都要自己做。第二章展开每一步的具体内容。

### 2. 用什么工具做？——两种接入方式

同样的三步，可以在 **Python 侧**用 `torch.library` 完成，也可以在 **C++ 侧**用 `TORCH_LIBRARY` 宏完成，或者混用。两种方式填的是同一张 Operator Table。第三章展开两种方式的 API、原理和选型。

### 3. 按什么顺序练？——四个阶段

从纯 Python 实现开始，逐步下沉到 C++ CPU、CUDA，最后补上 Autograd 和 Meta。每个阶段往 Operator Table 的同一行里多填几格：阶段一用 Python 定义 Schema 并给出实现；阶段二把定义和 CPU 实现换成 C++；阶段三只加 CUDA 的注册和实现；阶段四补 Autograd 和 Fake。第五至八章是四个阶段的实践。

### 4. 本文的章节安排

| 章 | 主题 |
|---|---|
| 二 | 三步：定义、注册、实现 |
| 三 | 两种接入方式：`torch.library` 与 `TORCH_LIBRARY` |
| 四 | 进入 C++ 之前：扩展的构建基础 |
| 五 | 阶段一：Python 实现 |
| 六 | 阶段二：C++ CPU 实现 |
| 七 | 阶段三：CUDA 实现（含读懂 Kernel 所需的 CUDA 执行模型最小集） |
| 八 | 阶段四：Autograd 与 Meta |
| 九 | 测试与 Benchmark |
| 十 | 构建、ABI 与分发 |
| 十一 | 本文小结 |
| 十二 | 自测（5 道题） |

Table: 本文的章节安排

如果你已经熟悉 C++ 扩展的构建方式，可以跳过第四章；如果没有写过 C++ 扩展，第四章是后面所有代码能跑起来的前提。同样，没有 CUDA 编程经验的读者不必另找教程：第七章 §2 用一节讲清读懂本文和[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)所需的几个 CUDA 概念。

## 二、三步：定义、注册、实现

### 1. 第一步：定义——写下 Schema

定义一个算子，就是写下它的 **Schema**：名字、参数、返回值、以及是否修改输入。对 `scale_shift` 来说：

```text title='scale_shift 的 Schema'
myops::scale_shift(Tensor x, float alpha, float beta) -> Tensor
```

**Schema 的组成**

| 片段 | 含义 |
|---|---|
| `myops::` | 命名空间：避免与 `aten::` 和其他扩展冲突 |
| `scale_shift` | 算子名 |
| `(Tensor x, float alpha, float beta)` | 参数列表：类型 + 名字 |
| `-> Tensor` | 返回类型 |

Table: Schema 字符串 `myops::scale_shift(Tensor x, float alpha, float beta) -> Tensor` 的四个部分

如果同一个名字需要多个签名，用 overload 名区分，写法是 `name.overload`：

- myops::scale_shift.Tensor(Tensor x, Tensor alpha, Tensor beta) -> Tensor
- myops::scale_shift.Scalar(Tensor x, float alpha, float beta) -> Tensor

原生算子的 `add.Tensor`、`add.Scalar`、`add.out` 就是这样命名的。

**Schema 类型系统**

Schema 有自己的类型名，与 Python 和 C++ 类型是三套不同的写法。写实现函数时必须按这张表对应。写错时在两个时机报错：C++ 参数用了不支持的类型（如 `float`、`int`），编译期就失败；类型本身合法但与 Schema 对不上（如 Schema 写 `int`、C++ 写 `double`），加载扩展、执行注册时报错。

| Schema 类型 | Python 侧类型 | C++ 侧类型 | 说明 |
|---|---|---|---|
| `Tensor` | `torch.Tensor` | `const at::Tensor&` | 最常用 |
| `Tensor?` | `Optional[Tensor]` | `const std::optional<at::Tensor>&` | 可为 None |
| `Tensor[]` | `List[Tensor]` | `at::TensorList` | Tensor 列表 |
| `int` | `int` | `int64_t` | 注意不是 `int` |
| `float` | `float` | `double` | 注意不是 `float` |
| `bool` | `bool` | `bool` | |
| `str` | `str` | `std::string_view` | |
| `Scalar` | `int` / `float` / `bool` | `const c10::Scalar&` | 可接受多种标量 |
| `int[]` / `int[2]` | `List[int]` / `Tuple[int, int]` | `at::IntArrayRef` | 固定长度可写 `int[2]` |
| `ScalarType` | `torch.dtype` | `at::ScalarType` | |
| `Device` | `torch.device` | `at::Device` | |

Table: Schema 类型与 Python、C++ 类型的对应

两个高频错误：Schema 的 `float` 对应 C++ 的 `double`，Schema 的 `int` 对应 C++ 的 `int64_t`。

**默认值与 keyword-only 参数**

```text title='带默认值与 keyword-only 参数的 Schema'
myops::scale_shift(Tensor x, float alpha=1.0, *, float beta=0.0) -> Tensor
```

`*` 之后的参数只能用关键字传递，这与 Python 的语法一致。

**alias 与 mutability 标注**

如果算子会修改某个输入（in-place），必须在 Schema 中声明：

```text title='in-place 版本的 Schema：Tensor(a!) 标注'
myops::scale_shift_(Tensor(a!) x, float alpha, float beta) -> Tensor(a!)
```

`(a!)` 表示：参数 `x` 属于 alias 集合 `a`，且会被修改（`!`）；返回值与 `x` 是同一块存储。[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)讲过，Autograd 的版本检查、编译器的安全重排、内存复用都依赖这条信息。**不声明却修改输入，是自定义算子中最危险的错误之一**——不会报错，但会静默破坏 Autograd 和 `torch.compile` 的正确性。

按 PyTorch 惯例，in-place 算子名以下划线结尾。

### 2. 第二步：注册——把实现挂到 DispatchKey

定义只是声明“有这样一个算子”。注册是告诉 Dispatcher：**在哪个 DispatchKey 下，用哪个函数实现它**。

**注册的写法**

一次注册有三个要素：算子名、DispatchKey、实现函数。C++ 侧用 `TORCH_LIBRARY_IMPL` 宏加 `m.impl`，Python 侧用 `Library.impl`：

```cpp title='C++ 侧注册：TORCH_LIBRARY_IMPL 与 m.impl'
TORCH_LIBRARY_IMPL(myops, CPU, m) {            // 命名空间 myops，DispatchKey 是 CPU
  m.impl("scale_shift", scale_shift_cpu);      // 算子名 → 实现函数
}
```

```python title='Python 侧注册：Library.impl'
lib = torch.library.Library("myops", "IMPL")
lib.impl("scale_shift", scale_shift_cuda_impl, "CUDA")   # 算子名、实现函数、DispatchKey
```

每执行一次，就往 Operator Table 里 `myops::scale_shift` 这一行填一个槽位。原生算子用的是同一个宏，只是由 Codegen 生成，例如 `TORCH_LIBRARY_IMPL(aten, CPU, m) { m.impl("add.Tensor", ...); }`。两套 API 的完整用法在[第三章](#三两种接入方式torchlibrary-与-torch_library)。

**自定义算子常用的 DispatchKey**

| DispatchKey | 含义 | 什么时候注册到它 |
|---|---|---|
| `CPU` | CPU Tensor 的实现 | 有 CPU 实现时 |
| `CUDA` | CUDA Tensor 的实现 | 有 CUDA 实现时 |
| `Meta` | 只推断输出元数据 | 需要支持 Meta Tensor、`torch.compile` 时 |
| `Autograd` | 反向规则 | 需要自定义 backward 时 |
| `CompositeExplicitAutograd` | 用其他算子组合实现，对所有后端有效，但**不**自动提供 Autograd | 实现是纯算子组合，反向另外注册 |
| `CompositeImplicitAutograd` | 用其他**可导**算子组合实现，Autograd 自动通过子算子获得 | 实现是纯算子组合，且不需要自定义反向 |

Table: 自定义算子常用的 DispatchKey

选错 Key 的典型后果：

- 只注册 CPU：→ 传 CUDA Tensor 时 NotImplementedError
- 只注册 CompositeExplicitAutograd → 能算，`backward()` 也不报错，只给一条 UserWarning。实现由可导算子组成时，梯度会沿子算子传回去；实现直接读写内存时，`x.grad` 是 `None`
- 注册 CompositeImplicitAutograd 却手写了 Autograd → 手写的反向不会被调用，用的仍是子算子的反向

**注册就是往 Operator Table 填槽位**

[《Dispatcher 与算子系统》第三章「注册实现到 DispatchKey」](/pytorch-dispatcher-and-operator-system.html#三开发态2注册实现到-dispatchkey)讲过，Operator Table 中每个算子一行，每个 DispatchKey 一个槽位。注册的效果就是填某个槽位：

| `myops::scale_shift` | CPU | CUDA | Meta | Autograd |
|---|---|---|---|---|
| 注册前 | 空 | 空 | 空 | 空 |
| 注册 CPU 实现后 | `scale_shift_cpu` | 空 | 空 | 空 |
| 全部完成后 | `scale_shift_cpu` | `scale_shift_cuda` | `scale_shift_meta` | 反向包装 |

Table: 注册前后 myops::scale_shift 的 Operator Table 槽位

运行态的 Dispatcher 拿着 DispatchKeySet 在这一行里查非空槽位。空槽位就是 `NotImplementedError` 的来源。

### 3. 第三步：实现——写符合 Schema 的函数

实现函数的签名必须与 Schema 按上面的类型表严格对应：

```text title='Schema、Python、C++ 三种签名的对应'
Schema:  myops::scale_shift(Tensor x, float alpha, float beta) -> Tensor
Python:  def scale_shift(x: torch.Tensor, alpha: float, beta: float) -> torch.Tensor
C++:     at::Tensor scale_shift(const at::Tensor& x, double alpha, double beta)
```

实现函数内部要处理的事情，就是[《Dispatcher 与算子系统》第四章「编写实现」](/pytorch-dispatcher-and-operator-system.html#四开发态3编写实现)的五种写法中的某一种：直接循环、TensorIterator、调用厂商库、组合其他算子、只推断元数据。第六至八章会分别演示。

### 4. 三步的关系

```mermaid
%% 图：定义、注册、实现三步的关系：定义决定签名并在 Operator Table 建行，注册把实现填入槽位
flowchart TB
    D["<b>定义</b><br/>Schema 字符串"] -->|决定实现的签名| I["<b>实现</b><br/>符合签名的函数"]
    D -->|在 Operator Table 建一行| OT[(Operator Table)]
    I -->|注册：填入某个 Key 的槽位| OT
    U[torch.ops.myops.scale_shift] -->|运行时查表| OT
```

定义决定了实现必须长什么样；注册把实现与定义在某个 Key 下绑定；用户调用时，Dispatcher 从表里取出实现。三步缺一不可，函数签名必须匹配 Schema。例子按定义、注册的顺序写；C++ 底层允许 Schema 与实现的注册先后到达，真正调用前要具备 Schema 和对应实现。

## 三、两种接入方式：`torch.library` 与 `TORCH_LIBRARY`

第二章的三步可以在 Python 侧或 C++ 侧完成。它们操作的是同一张 Operator Table，只是 API 不同。

### 1. Python 侧：`torch.library`

`torch.library` 模块提供了在 Python 中完成三步的全部 API。

**显式三步**

```python title='torch.library 显式三步：define、impl'
import torch

# 定义：创建命名空间，写 Schema
lib = torch.library.Library("myops", "DEF")
lib.define("scale_shift(Tensor x, float alpha, float beta) -> Tensor")

# 实现：一个普通 Python 函数
def scale_shift_impl(x, alpha, beta):
    return alpha * x + beta

# 注册：挂到 CompositeExplicitAutograd Key
lib.impl("scale_shift", scale_shift_impl, "CompositeExplicitAutograd")
```

`Library("myops", "DEF")` 的 `"DEF"` 表示这个对象负责定义命名空间 `myops`；同一进程内一个命名空间只能 `DEF` 一次。如果只想给已有命名空间添加实现，用 `"IMPL"`：

```python title='只给已有命名空间加实现：Library("myops", "IMPL")'
lib_impl = torch.library.Library("myops", "IMPL")
lib_impl.impl("scale_shift", scale_shift_cuda_impl, "CUDA")
```

**便捷装饰器：`custom_op`**

PyTorch 2.4 起提供 `torch.library.custom_op`，把三步压成一个装饰器：

```python title='custom_op 装饰器：一步完成定义与默认实现'
@torch.library.custom_op("myops::scale_shift", mutates_args=())
def scale_shift(x: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    return alpha * x + beta
```

它从类型注解推导 Schema，把函数体注册为默认实现。`mutates_args=()` 就是 alias 标注：声明不修改任何输入。如果修改了 `x`，必须写 `mutates_args=("x",)`。

`custom_op` 还支持按设备注册不同实现：

```python title='register_kernel("cuda")：按设备注册不同实现'
@scale_shift.register_kernel("cuda")
def _(x, alpha, beta):
    return my_cuda_ext.scale_shift(x, alpha, beta)   # 调用已编译的 C++ 扩展
```

**Autograd 与 Fake 的注册**

Python 侧还提供两个高层 API，对应 Operator Table 的 Autograd 和 Meta 槽位：

```python title='register_autograd 与 register_fake'
torch.library.register_autograd("myops::scale_shift", backward_fn, setup_context=setup_fn)
torch.library.register_fake("myops::scale_shift")(fake_fn)
```

第八章展开它们。

**Python 侧能做什么、不能做什么**

| 能 | 不能 |
|---|---|
| 完成定义、注册、实现全部三步 | 实现本身如果是纯 Python，性能受限 |
| 把已编译的 C++/CUDA 函数包装成算子 | 在没有 Python 解释器的环境（纯 C++ 部署）中使用 |
| 注册 Autograd、Fake，与 `torch.compile` 协作 | |

Table: Python 侧 torch.library 能做与不能做的

因此 Python 侧最常见的用法是：**Schema、Autograd、Fake 在 Python 定义，重计算通过扩展下沉到 C++/CUDA。**

### 2. C++ 侧：`TORCH_LIBRARY` 宏族

**三个宏**

```cpp title='TORCH_LIBRARY 宏族：def 与 impl'
#include <torch/library.h>

// 定义：一个命名空间在整个进程中只能 TORCH_LIBRARY 一次
TORCH_LIBRARY(myops, m) {
  m.def("scale_shift(Tensor x, float alpha, float beta) -> Tensor");
}

// 注册：为某个 DispatchKey 提供实现
TORCH_LIBRARY_IMPL(myops, CPU, m) {
  m.impl("scale_shift", scale_shift_cpu);
}

// 追加定义：命名空间已被别处 TORCH_LIBRARY 定义时使用
TORCH_LIBRARY_FRAGMENT(myops, m) {
  m.def("another_op(Tensor x) -> Tensor");
}
```

| 宏 | 对应三步 | 约束 |
|---|---|---|
| `TORCH_LIBRARY(ns, m)` | 定义 | 每个命名空间全进程只能出现一次 |
| `TORCH_LIBRARY_FRAGMENT(ns, m)` | 定义（追加） | 可多次；命名空间已存在时用它 |
| `TORCH_LIBRARY_IMPL(ns, key, m)` | 注册 | 可多次；每个 (ns, key) 一份 |

Table: TORCH_LIBRARY 宏族与三步的对应

**宏在做什么**

这三个宏展开后都是一个**静态初始化对象**。共享库被加载时，C++ 运行时执行静态初始化，对象的构造函数被调用，构造函数里执行你写的花括号代码块，`m.def` / `m.impl` 把 Schema 和函数指针写入 Operator Table。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：import 触发的静态初始化链：从 .so 加载到 torch.ops 可用
flowchart TB
    IMP["Python: import myops._C"] --> LOAD["动态链接器加载 .so"]
    LOAD --> INIT["执行静态初始化"]
    INIT --> DEF["<b>TORCH_LIBRARY(myops, m)</b><br/>m.def(...)"]
    INIT --> IMPL["<b>TORCH_LIBRARY_IMPL(myops, CPU, m)</b><br/>m.impl(...)"]
    DEF -->|新增一行| OT[(Operator Table)]
    IMPL -->|填入 CPU 槽位| OT
    OT --> USE["torch.ops.myops.scale_shift 可用"]
```

这解释了两个现象：

1. `import` 一个扩展模块之后算子就“凭空出现”了。
2. `TORCH_LIBRARY` 同一命名空间不能出现两次——第二次静态初始化会尝试重复建表。

> [!NOTE] Java 经验参照：加载时初始化
> JNI 库被 `System.loadLibrary` 加载后，JVM 会调用库里导出的 `JNI_OnLoad`，库在这个函数里做初始化（例如 `RegisterNatives`）；`TORCH_LIBRARY` 同样是“库一加载就执行注册代码”。不同点有两个：这里没有一个由框架调用的固定入口函数，执行注册的是动态链接器在加载 `.so` 时运行的 C++ 静态对象构造，所以不经过 Python 的裸 `dlopen`（`torch.ops.load_library`）也能完成注册；一个库里可以有很多个这样的静态对象，不同源文件之间的执行先后没有保证，注册代码不能依赖顺序。

**C++ 侧能做什么、不能做什么**

| 能 | 不能 |
|---|---|
| 完成三步，包括 Autograd（`torch::autograd::Function`）和 Meta | 使用 Python 侧的 `register_fake` 等便捷 API（需在 C++ 手写 Meta 实现） |
| 不依赖 Python，可用于 libtorch 纯 C++ 部署 | |
| 直接调用 CUDA、厂商库 | |

Table: C++ 侧能做与不能做的

### 3. 混用：最常见的实际组合

两种方式可以混用，规则只有一条：**一个命名空间只能被 `TORCH_LIBRARY`（C++）或 `Library(..., "DEF")`（Python）定义一次**，其余位置用 `FRAGMENT` / `"IMPL"` 追加。

最常见的组合：

| 在哪一侧 | 做什么 |
|---|---|
| C++ | `TORCH_LIBRARY` 定义 Schema；`TORCH_LIBRARY_IMPL` 注册 CPU / CUDA 实现（重计算在这里） |
| Python | `register_autograd` 注册反向（Python 写反向更方便）；`register_fake` 注册 Fake（Python 写 shape 推断更方便） |

Table: 混合注册：C++ 管 Schema 与实现，Python 管反向与 Fake

本文的四个阶段最终就是这个组合。

### 4. 选型

| 场景 | 建议 |
|---|---|
| 快速验证一个算子的接口设计 | Python `custom_op` |
| 把已有的 CUDA Kernel 接入 PyTorch | C++ `TORCH_LIBRARY` 定义 + 注册；Python 补 Autograd / Fake |
| 扩展需要在纯 C++ 推理服务中使用 | 全部 C++ |
| 为新硬件后端适配一批算子 | C++ `TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)`，给原生算子填新 Key 的槽位 |

Table: Python 与 C++ 侧的选型建议

按最后一行，新后端适配不需要重新定义 `aten::add`，只需要给它的 Operator Table 行填上新 Key 的槽位。这正是“定义与实现解耦”在硬件适配上的价值。新后端还要登记哪些设备运行时、先实现哪几个算子、缺的算子怎样退回 CPU，见[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)的[「新硬件怎样接进算子系统：PrivateUse1」](/pytorch-dispatcher-and-operator-system.html#十新硬件怎样接进算子系统privateuse1)一章。

## 四、进入 C++ 之前：扩展的构建基础

从第六章开始，实现会下沉到 C++。对于没有写过 PyTorch C++ 扩展的读者，这一章回答一个前置问题：**一段 C++ 代码，是怎样变成 Python 里可以调用的算子的？**

### 1. C++ 扩展是什么

PyTorch C++ 扩展本质上是一个**共享库**（Linux 下是 `.so`，Windows 下是 `.pyd`）。它有三个特征：

1. 用 C++（可能加 CUDA）编写，编译时链接 PyTorch 自己的 C++ 库；
2. 编译产物是一个 Python 可以 `import` 的模块文件；
3. `import` 时，共享库被加载，其中的 `TORCH_LIBRARY` 静态初始化执行，算子注册完成。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：C++ 扩展的构建期与运行期：源码编成 .so，import 时静态初始化执行 TORCH_LIBRARY 注册
flowchart TB
    subgraph BUILD["构建期"]
        direction LR
        SRC["<b>源码</b><br/>• scale_shift.cpp<br/>• scale_shift_cuda.cu"] -->|g++ / nvcc 编译| OBJ[目标文件 .o]
        OBJ -->|链接 libtorch / libc10 / CUDA| SO["<b>共享库</b><br/>myops.so"]
    end
    subgraph RUN["运行期"]
        direction LR
        LOAD["<b>动态加载</b><br/>import 或 load_library"] -->|静态初始化| REG[TORCH_LIBRARY 注册]
        REG --> OT[(Operator Table)]
    end
    SO --> LOAD
```

> [!NOTE] Java 经验参照：JNI 的构建与加载流程
> 构建和加载的步骤与 JNI 可以逐项对上：
>
> | 环节 | JNI | PyTorch 扩展 |
> |---|---|---|
> | 声明 | Java 里声明 `native` 方法 | Schema 定义算子 |
> | 实现 | C / C++ 函数，编成 `.so` | C++ / CUDA 函数，编成 `.so` |
> | 加载 | `System.loadLibrary` | `import` 或 `torch.ops.load_library` |
> | 初始化 | JVM 调用 `JNI_OnLoad` | `TORCH_LIBRARY` 静态初始化 |
>
> 对不上的是加载之后：JNI 把 native 方法绑定到一个 C 函数，调用就是直接进入它；这里注册的是“某个算子在某个 DispatchKey 下的实现”，调用要先经过 Dispatcher 查表（见本章第 5 节）。

### 2. 扩展依赖 PyTorch 的哪些东西

编译扩展时，编译器需要找到 PyTorch 的**头文件**和**库文件**。它们都在已安装的 `torch` 包目录下：

- **site-packages/torch/**
  - include/            头文件
    - ATen/           at::Tensor、算子 API
    - c10/            核心基础设施：Device、ScalarType、Dispatcher
    - torch/          torch::autograd、torch::library 等高层 API
    - torch/csrc/api/include/   C++ 前端
  - lib/                库文件
    - libc10.so
    - libtorch_cpu.so
    - libtorch_cuda.so
    - libtorch_python.so
    - ...

三个命名空间经常一起出现，它们的分工是：

| 命名空间 / 库 | 内容 | 本文用到的 |
|---|---|---|
| `c10` | 最底层的基础设施：`Device`、`ScalarType`、`Scalar`、Dispatcher 核心、CUDA Stream 封装 | `c10::cuda::CUDAGuard`、`C10_CUDA_KERNEL_LAUNCH_CHECK` |
| `at`（ATen） | Tensor 类型和算子 API | `at::Tensor`、`at::empty_like`、`at::TensorIterator`、`AT_DISPATCH_*` |
| `torch` | 高层 API：Autograd、Library 注册宏、C++ 前端 | `TORCH_LIBRARY`、`torch::autograd::Function`、`TORCH_CHECK` |

Table: c10、at、torch 三个命名空间的分工

不需要记住每个符号在哪个命名空间；需要知道的是：**看到 `c10::` 是基础设施，`at::` 是 Tensor 与算子，`torch::` 是高层封装**。

### 3. 编译一个扩展需要告诉编译器什么

一次手工编译大致需要这些参数：

```text title='手工编译扩展需要的参数：头文件、库路径、链接库、标志'
头文件路径   -I site-packages/torch/include
             -I site-packages/torch/include/torch/csrc/api/include
             -I /usr/local/cuda/include
库文件路径   -L site-packages/torch/lib
             -L /usr/local/cuda/lib64
链接的库     -lc10 -ltorch -ltorch_cpu -ltorch_python
             -lc10_cuda -ltorch_cuda -lcudart
编译标志     -std=c++20
             -D_GLIBCXX_USE_CXX11_ABI=1  （官方包固定为 1；Linux 上 GCC 的默认值通常也是 1）
             -DTORCH_EXTENSION_NAME=myops
CUDA 标志    -gencode arch=compute_80,code=sm_80  （目标 GPU 架构）
```

手工写这些既繁琐又容易错。PyTorch 提供了 `torch.utils.cpp_extension` 模块，它会自动从当前安装的 `torch` 读取所有路径和标志。**这是为什么应该始终通过它构建扩展，而不是手写编译命令。**

### 4. 三种构建方式

**JIT 编译：`load` 与 `load_inline`**

最适合实验和本文演示的方式。在 Python 中直接指定源文件，首次调用时编译，结果缓存在 `~/.cache/torch_extensions/`。它用 ninja 驱动编译，没装会报 `RuntimeError: Ninja is required to load C++ extensions`，先执行 `pip install ninja`：

```python title='JIT 编译：torch.utils.cpp_extension.load'
from torch.utils.cpp_extension import load

myops = load(
    name="myops",                                      # 模块名，也用于缓存目录
    sources=["scale_shift.cpp", "scale_shift_cuda.cu"], # .cu 自动用 nvcc
    extra_cflags=["-O2"],
    extra_cuda_cflags=["-O2"],
    verbose=True,                                      # 打印完整编译命令
)
```

`verbose=True` 打印出来的编译命令，就是第 3 节那些参数的真实版本——第一次构建时值得看一遍。

`load_inline` 允许把 C++ 源码写在 Python 字符串里，适合几十行的小实验：

```python title='load_inline：C++ 源码写在 Python 字符串里'
from torch.utils.cpp_extension import load_inline

cpp_src = """
#include <torch/extension.h>
at::Tensor double_it(const at::Tensor& x) { return x * 2; }
"""
mod = load_inline(name="tiny", cpp_sources=cpp_src, functions=["double_it"])
mod.double_it(torch.ones(3))   # tensor([2., 2., 2.])
```

注意 `load_inline` 的 `functions=` 参数用的是 pybind11 方式暴露函数（见第 5 节），不是算子注册。

**setuptools：`setup.py`**

发布给他人使用时的标准方式：

```python title='setuptools 方式：setup.py 与 CppExtension / CUDAExtension'
# setup.py
from setuptools import setup
from torch.utils.cpp_extension import CppExtension, CUDAExtension, BuildExtension

setup(
    name="myops",
    packages=["myops"],
    ext_modules=[
        CUDAExtension(                          # 只有 CPU 代码时用 CppExtension
            name="myops._C",                    # 编译出 myops/_C.so
            sources=["csrc/scale_shift.cpp", "csrc/scale_shift_cuda.cu"],
        ),
    ],
    cmdclass={"build_ext": BuildExtension},     # 让 setuptools 使用 PyTorch 的编译逻辑
)
```

配合这样的目录，`csrc/` 与 `setup.py` 同级：

- **项目根目录**
  - setup.py
  - myops/
    - __init__.py        检查 torch 版本；import myops._C 触发注册；补 register_autograd / register_fake
    - _autograd.py       反向与 Fake 的三个 Python 函数
    - _C.*.so            编译产物，安装后才出现
  - csrc/
    - scale_shift.cpp
    - scale_shift_cuda.cu

在项目根目录执行 `pip install --no-build-isolation .` 完成构建与安装。`--no-build-isolation` 不能省：pip 默认在一个新建的隔离环境里执行 `setup.py`，那里没有 torch，第一步 `import torch` 就会失败。关掉隔离后用的是当前环境，所以当前环境里要先装好 torch 和 setuptools。

**CMake**

当扩展是一个更大 C++ 项目的一部分，或需要与其他 C++ 库一起构建时，用 CMake：

```cmake title='CMake 方式：find_package(Torch) 加 add_library'
cmake_minimum_required(VERSION 3.18)
project(myops LANGUAGES CXX CUDA)

find_package(Torch REQUIRED)          # 需要 -DCMAKE_PREFIX_PATH=<torch 安装目录>
find_package(Python REQUIRED COMPONENTS Development)

add_library(myops SHARED csrc/scale_shift.cpp csrc/scale_shift_cuda.cu)
target_link_libraries(myops PRIVATE ${TORCH_LIBRARIES} Python::Python)
target_compile_features(myops PRIVATE cxx_std_20)
```

`find_package(Torch)` 会导入 PyTorch 的头文件路径、库和 C++20 这项标准要求。`CMAKE_PREFIX_PATH` 可以通过 `python -c "import torch; print(torch.utils.cmake_prefix_path)"` 获取。

**三种方式对比**

| 方式 | 编译时机 | 适合 | 缺点 |
|---|---|---|---|
| `load` / `load_inline` | 运行时按需 | 实验、教学、快速迭代 | 每台机器首次运行都要编译；不适合分发 |
| setuptools | 安装时 | 发布为 pip 包 | 需要维护 `setup.py`；组合矩阵大时构建成本高 |
| CMake | 独立构建 | 大型 C++ 项目集成、libtorch 纯 C++ 部署 | 配置最重 |

Table: 三种构建方式对比

本文用 `load` 演示，第十章讨论 setuptools 与分发。

### 5. 两种把 C++ 暴露给 Python 的方式

C++ 函数让 Python 调到，有两条完全不同的路，容易混在一起：

**pybind11：绑定为普通 Python 函数**

```cpp title='pybind11：把 C++ 函数绑成普通 Python 函数'
#include <torch/extension.h>   // 包含了 pybind11 和 ATen

at::Tensor scale_shift_cpu(const at::Tensor& x, double alpha, double beta) { /* ... */ }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("scale_shift", &scale_shift_cpu, "alpha * x + beta");
}
```

Python 侧：

```python title='pybind11 路径的 Python 调用'
myops.scale_shift(x, 2.0, 1.0)   # 一个普通 Python 函数
```

这条路的本质是：pybind11 生成一个 Python 函数对象，调用时做参数类型转换，然后**直接调用** `scale_shift_cpu`。**Dispatcher 完全不知道这个函数的存在。**

**`TORCH_LIBRARY`：注册为 PyTorch 算子**

```cpp title='TORCH_LIBRARY：注册为 PyTorch 算子'
#include <torch/library.h>

TORCH_LIBRARY(myops, m) {
  m.def("scale_shift(Tensor x, float alpha, float beta) -> Tensor");
}
TORCH_LIBRARY_IMPL(myops, CPU, m) {
  m.impl("scale_shift", scale_shift_cpu);
}
```

Python 侧：

```python title='算子路径的 Python 调用：torch.ops.myops.scale_shift'
torch.ops.myops.scale_shift(x, 2.0, 1.0)   # 经过 Dispatcher
```

这条路把函数填进 Operator Table，调用时走[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)的完整运行态路径。

**两者的差别**

| | pybind11 | `TORCH_LIBRARY` |
|---|---|---|
| Python 侧的名字 | `myops.scale_shift` | `torch.ops.myops.scale_shift` |
| 是否经过 Dispatcher | 否 | 是 |
| 能否按 CPU / CUDA 分别注册实现 | 不能，函数内自己 `if` | 能 |
| 能否接 Autograd | 只能在 Python 用 `autograd.Function` 包一层 | 注册到 Autograd Key 即可 |
| `torch.compile` 如何看它 | 不透明的 Python 调用，导致 graph break | 一个算子节点，配合 Fake 实现可被捕获 |
| Profiler 中的表现 | 看不到算子名 | 显示为 `myops::scale_shift` |
| 适合 | 暴露工具函数、配置接口 | **任何要成为算子的东西** |

Table: pybind11 与 TORCH_LIBRARY 暴露方式的差别

结论：**pybind11 适合暴露不是算子的辅助函数；要成为算子，必须走 `TORCH_LIBRARY`**。两者可以共存于同一个扩展中。本文的算子只用后者。

> [!NOTE] Java 经验参照：JNI 式直调与 SPI 式注册
> `PYBIND11_MODULE` 这条路接近 JNI：把一个 C++ 函数暴露出去，调用方直接进入它，是一次函数调用。`TORCH_LIBRARY` 这条路更接近给框架的 SPI 提供实现：你交出的是某个契约（Schema）在某个 Key 下的实现，何时调用由框架决定。与 `ServiceLoader` 不同的是，这里没有配置文件和接口类型，注册由加载 `.so` 时的静态初始化完成；选哪个实现也不是启动时定一次，而是每次调用按输入 Tensor 的 DispatchKeySet 查表。

### 6. 最小可编译骨架

一个最小的扩展骨架：

- **scale_shift/**
  - scale_shift.cpp        定义 + CPU 注册 + CPU 实现
  - scale_shift_cuda.cu    CUDA 注册 + CUDA 实现（第七章加入）
  - build.py               调用 load()

`scale_shift.cpp` 的骨架：

```cpp title='scale_shift.cpp 骨架：实现、def、impl'
#include <torch/library.h>
#include <ATen/ATen.h>

// 实现：签名必须与 Schema 对应（float → double）
at::Tensor scale_shift_cpu(const at::Tensor& x, double alpha, double beta) {
  return alpha * x + beta;     // 先用 ATen 组合实现占位，第六章替换
}

// 定义
TORCH_LIBRARY(myops, m) {
  m.def("scale_shift(Tensor x, float alpha, float beta) -> Tensor");
}

// 注册
TORCH_LIBRARY_IMPL(myops, CPU, m) {
  m.impl("scale_shift", scale_shift_cpu);
}
```

`build.py`：

```python title='build.py：load 后调用 torch.ops.myops.scale_shift'
import torch
from torch.utils.cpp_extension import load

load(name="myops", sources=["scale_shift.cpp"], verbose=True,
     is_python_module=False)          # 见下

x = torch.randn(4, 3)
print(torch.ops.myops.scale_shift(x, 2.0, 1.0))
```

`is_python_module=False` 这个参数不能省。`load()` 默认把编译产物当作 Python 扩展模块 `import`（`importlib` 走 `PyInit_myops` 入口），而上面的源文件里没有 `PYBIND11_MODULE`，产物只是一个普通共享库，默认方式会报 `ImportError: dynamic module does not define module export function (PyInit_myops)`。`is_python_module=False` 改为 `torch.ops.load_library` 式的裸加载——只把 `.so` `dlopen` 进来，静态初始化（`TORCH_LIBRARY` 注册）随之执行，`torch.ops.myops.scale_shift` 就可用了。返回值因此也不需要接。另一条路是加一个空的 `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}` 保留默认加载方式，第十章打包发布时用的是这一条。

如果这个骨架能跑通，构建环境就是正确的，后面的章节只需要替换实现函数。

### 7. 常见编译与加载错误速查

| 现象 | 常见原因 | 处理 |
|---|---|---|
| `fatal error: torch/library.h: No such file` | 没有通过 `cpp_extension` 构建，头文件路径缺失 | 用 `load` / `CppExtension`，不要手写编译命令 |
| `undefined symbol: _ZN3c10...` | 编译时的 PyTorch 版本与运行时不同，或扩展、它依赖的 C++ 库把 `_GLIBCXX_USE_CXX11_ABI` 设成了 0 | 针对当前 PyTorch 重新编译；去掉 `_GLIBCXX_USE_CXX11_ABI=0`，官方包固定按 1 编译 |
| `nvcc fatal: Unsupported gpu architecture` | CUDA Toolkit 版本与 GPU 架构或 PyTorch 期望不匹配 | 对齐 CUDA 版本；设置 `TORCH_CUDA_ARCH_LIST` |
| `no kernel image is available for execution` | 编译时没有包含目标 GPU 的 compute capability | 设置 `TORCH_CUDA_ARCH_LIST="8.0;9.0"` 重新编译 |
| `RuntimeError: Only a single TORCH_LIBRARY can be used to register the namespace myops ...` | 同一命名空间被定义两次：两处 `TORCH_LIBRARY`，同一进程加载了两个构建，或先用 `custom_op` / `Library("DEF")` 定义过 | 每次重新编译后重开 Python 进程；第二处定义改用 `TORCH_LIBRARY_FRAGMENT`。macOS 上由 `load` 触发时整个 Python 进程直接终止，`try` / `except` 接不住 |
| 编译失败：`You tried to register a kernel with an unsupported input type: float. Please use double instead` | C++ 参数写了 `float`（应为 `double`）或 `int`（应为 `int64_t`） | 按第二章类型表修正 |
| 加载失败：`Inferred operator schema for a C++ kernel function doesn't match the expected function schema` | C++ 类型合法，但与 Schema 不一致，如 Schema 写 `int`、C++ 写 `double` | 看报错里的 `reason:` 一行，改 Schema 或改签名 |
| `import` 成功但 `torch.ops.myops` 没有属性 | 用了 pybind11 而不是 `TORCH_LIBRARY` | 检查是否写了 `m.def` Schema |

Table: 常见编译与加载错误速查

第一次遇到这些错误时很难判断问题在哪一层。原则是：**编译期错误看头文件和类型；链接期错误看 ABI 和库版本；加载期错误看注册；运行期 `NotImplementedError` 看 DispatchKey 槽位。**

## 五、阶段一：Python 实现，建立契约

从这一章开始进入四阶段实践。四个阶段填的是同一行 Operator Table，实现所在的层次逐步下沉。

### 1. 先定义，再实现

第一步不是写计算，而是用第三章的 Python 侧方式写下 Schema：

```python title='先用 custom_op 写下 Schema 与 Python 实现'
import torch

@torch.library.custom_op("myops::scale_shift", mutates_args=())
def scale_shift(x: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    return alpha * x + beta
```

三步在这几行里全部完成：

- 从类型注解推导出 Schema。
- 把函数体注册为默认实现。
- `mutates_args=()` 声明不修改输入。

### 2. 与直接写 Python 函数的区别

直接写 `def f(x, alpha, beta): return alpha * x + beta` 也能算出同样的数字。区别在于它对算子系统**不可见**：

| | 普通 Python 函数 | `custom_op` |
|---|---|---|
| Dispatcher 是否知道它 | 否，只看到内部的 `mul`、`add` | 是，作为一个整体算子 |
| `torch.compile` 如何处理 | 追踪进函数内部，看到两个子算子 | 视为一个算子节点，需要 Fake 实现 |
| 能否为 CUDA 单独注册实现 | 不能 | 能 |
| 能否自定义反向 | 需要 `autograd.Function` | 通过 `register_autograd` |

Table: 普通 Python 函数与 custom_op 的区别

阶段一的价值在于：**先把边界画出来**。之后替换内部实现时，用户代码和 Schema 都不用变。

### 3. 调用与验证

```python title='调用并用 assert_close 验证'
x = torch.randn(4, 3)
y = torch.ops.myops.scale_shift(x, 2.0, 1.0)
torch.testing.assert_close(y, 2.0 * x + 1.0)
```

阶段一结束时已有了一条 Schema 和一个对所有后端可用的 Python 实现。接下来把实现下沉到 C++，并切换到第三章的“C++ 定义 + Python 补 Autograd/Fake”组合——因此从第六章起，Schema 改由 C++ 的 `TORCH_LIBRARY` 定义，上面的 `custom_op` 版本不再使用。`myops` 在一个进程里只能定义一次，所以进入第六章前要重开一个 Python 进程；之后每次改完 C++ 重新 `load`，也要重开。

## 六、阶段二：C++ CPU 实现

### 1. 实现函数的签名

按第二章的类型表：

```cpp title='C++ 实现函数的签名'
at::Tensor scale_shift_cpu(const at::Tensor& x, double alpha, double beta);
```

`at::Tensor` 是一个引用句柄，拷贝它不会拷贝数据。[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)的 Tensor 模型——Storage、shape、stride、dtype、device——在这里全部以 C++ API 出现：`x.sizes()`、`x.strides()`、`x.dtype()`、`x.device()`、`x.is_contiguous()`。

> [!NOTE] Java 经验参照：native 函数拿到的参数
> JNI 的 native 函数拿到的是 `JNIEnv*` 和 `jobject` / `jfloatArray` 这类不透明句柄，读字段、取数组内容都要回调 `JNIEnv` 的函数。这里的实现函数没有环境指针：Dispatcher 按 Schema 把 Python 参数转换成 `at::Tensor`、`double`、`int64_t` 之后才调用它，`at::Tensor` 自带 shape、stride、dtype、device，数据指针直接可取。代价是签名必须与 Schema 的类型表逐个对应，没有 `jobject` 那样的通用兜底类型。

### 2. 第一件事：检查输入

在 C++ 里，错误的输入不会像 Python 那样抛出友好的异常，可能直接越界访问。所以实现的第一段永远是检查：

```cpp title='实现的第一段：TORCH_CHECK 检查 device 与 dtype'
TORCH_CHECK(x.device().is_cpu(), "scale_shift_cpu: expected CPU tensor, got ", x.device());
TORCH_CHECK(x.is_floating_point(), "scale_shift_cpu: expected floating dtype, got ", x.dtype());
```

`TORCH_CHECK(condition, msg...)` 失败时抛出 `c10::Error`，Python 侧看到 `RuntimeError` 和拼接后的消息。

> [!NOTE] Java 经验参照：native 代码里的越界
> Java 数组越界抛 `ArrayIndexOutOfBoundsException`，可以 `catch`；JNI 的 native 代码越界则可能让整个 JVM 进程崩溃，只留下 `hs_err` 文件。C++ 扩展与后者相同：越界是段错误或静默写坏别的内存，Python 的 `try / except` 接不住。能变成 Python 异常的只有 C++ 里主动抛出的异常，所以检查要写在访问内存之前。

### 3. 处理 stride：contiguous 还是 TensorIterator

[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)讨论过 Tensor 可能是非连续的。C++ 实现必须二选一，不能假装不存在：

**选择 A：先 `contiguous()`，再按一维遍历**

```cpp title='选择 A：先 contiguous 再按一维遍历'
auto x_contig = x.contiguous();      // 非连续时产生一次拷贝
auto out = at::empty_like(x_contig);
const int64_t n = x_contig.numel();
```

简单直接，代价是非连续输入多一次拷贝。

**选择 B：用 TensorIterator，支持任意 stride**

```cpp title='选择 B：用 TensorIteratorConfig 支持任意 stride'
#include <ATen/TensorIterator.h>
#include <ATen/native/cpu/Loops.h>

auto out = at::empty_like(x);
auto iter = at::TensorIteratorConfig()
    .add_output(out)
    .add_input(x)
    .build();
```

TensorIterator 处理广播、stride 和并行划分，Kernel 只写单元素计算。这是[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)讲的原生算子最常用的写法。

两种选择的差别，用同一个逻辑 shape=(2,3) 的两种 stride 看得最清楚——逻辑格子相同，落在 storage 上的位置却不同：

![同一逻辑 shape 的两种 stride 与 storage 下标](/img/in-post/pytorch-cpp-extension-stride-layout.svg)

- 图中 `s0..s5` 表示原 storage 的六个位置，`storage_offset=0`。
- A 是连续的 `(2,3)` Tensor，`stride=(3,1)`。行 0 对应 `s0 s1 s2`，行 1 对应 `s3 s4 s5`，顺序遍历 `s0..s5` 与逻辑顺序一致。
- B 来自一个连续的 `(3,2)` Tensor `x`，转置 `x.t()` 后才是 `(2,3)`、`stride=(1,2)`。它不是 A 的转置。行 0 对应 `s0 s2 s4`，行 1 对应 `s1 s3 s5`，若把 `s0..s5` 直接当作连续的 `(2,3)` 输出，元素就会错位。
- 选择 A：对 B 调用 `contiguous()`，按逻辑顺序把原位置 `s0 s2 s4 s1 s3 s5` 的值拷到新 storage；新 stride 是 `(3,1)`，再跑简单的一维 Kernel。改变的是物理排列，不是 B 的逻辑值。
- 选择 B：TensorIterator 按 `stride=(1,2)` 计算输入地址，不需要先拷贝输入。

`contiguous()` 用一次拷贝换取 Kernel 的简单；TensorIterator 用更复杂的地址计算换取零拷贝。

本章选 B 展示原生写法；自定义算子的早期版本选 A 完全合理——先正确，再优化。

### 4. 处理 dtype：`AT_DISPATCH`

`x.dtype()` 是运行时信息，而 C++ 模板需要编译期类型。`AT_DISPATCH_*` 宏做这个桥接：

```cpp title='AT_DISPATCH_FLOATING_TYPES：运行时 dtype 到编译期 scalar_t'
AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "scale_shift_cpu", [&] {
  // 在 lambda 内部，scalar_t 是具体类型：float 或 double
  at::native::cpu_kernel(iter, [alpha, beta](scalar_t v) -> scalar_t {
    return static_cast<scalar_t>(alpha) * v + static_cast<scalar_t>(beta);
  });
});
```

宏在运行时按 `scalar_type()` 选择分支，每个分支实例化一份模板。不用它就得自己写 `switch`。

`AT_DISPATCH_FLOATING_TYPES` 覆盖 `float` 和 `double`；需要 `half` / `bfloat16` 时用 `AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, ...)`。

### 5. 完整的 CPU 实现

```cpp title='完整的 CPU 实现：scale_shift_cpu 与注册'
#include <ATen/ATen.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/cpu/Loops.h>
#include <torch/library.h>

at::Tensor scale_shift_cpu(const at::Tensor& x, double alpha, double beta) {
  TORCH_CHECK(x.device().is_cpu(), "expected CPU tensor");
  TORCH_CHECK(x.is_floating_point(), "expected floating dtype");

  // 输出约定为连续布局：与第七章的 CUDA 版、第八章的 Fake 实现保持同一份契约
  auto out = at::empty_like(x, x.options(), at::MemoryFormat::Contiguous);
  auto iter = at::TensorIteratorConfig()
      .add_output(out)
      .add_input(x)
      .build();

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16,
      x.scalar_type(), "scale_shift_cpu", [&] {
    at::native::cpu_kernel(iter, [alpha, beta](scalar_t v) -> scalar_t {
      return static_cast<scalar_t>(alpha) * v + static_cast<scalar_t>(beta);
    });
  });
  return out;
}

TORCH_LIBRARY(myops, m) {
  m.def("scale_shift(Tensor x, float alpha, float beta) -> Tensor");
}

TORCH_LIBRARY_IMPL(myops, CPU, m) {
  m.impl("scale_shift", scale_shift_cpu);
}
```

三步都在同一个文件里：`m.def` 定义，`m.impl` 注册，`scale_shift_cpu` 实现。代码里有两处约定：

1. `AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16, …)` 让 CPU 与后面的 CUDA 版支持同一组 dtype（float32 / float64 / float16 / bfloat16），否则第九章"CPU 与 CUDA 结果一致"那条测试在半精度上会一边报 dtype 错误一边正常返回。
2. 输出用 `MemoryFormat::Contiguous` 显式声明为连续布局，而不是 `empty_like(x)` 默认的"沿用输入 stride"——这样 CPU、CUDA、Fake 三个实现给出的 stride 才是同一个，`opcheck` 对非连续输入的元数据比对才能通过。

### 6. `data_ptr` 的边界

如果不用 TensorIterator 而直接访问内存：

```cpp title='直接用 data_ptr 遍历内存'
auto x_contig = x.contiguous();
const float* src = x_contig.data_ptr<float>();
float* dst = out.data_ptr<float>();
for (int64_t i = 0; i < x_contig.numel(); ++i) {
  dst[i] = alpha * src[i] + beta;
}
```

三个注意点：

1. `data_ptr<T>()` 要求 dtype 与 `T` 匹配，否则抛错。
2. `data_ptr<T>()` 返回的是 `storage_offset` 之后的起始地址。
3. 对非连续 Tensor 直接一维遍历会得到错误结果——这就是前面先 `contiguous()` 的原因。

### 7. Python 侧验证

```python title='Python 侧验证：连续与非连续输入'
from torch.utils.cpp_extension import load
load(name="myops", sources=["scale_shift.cpp"], is_python_module=False)

x = torch.randn(4, 3)
torch.testing.assert_close(torch.ops.myops.scale_shift(x, 2.0, 1.0), 2.0 * x + 1.0)

xt = x.t()                                          # 非连续输入
torch.testing.assert_close(torch.ops.myops.scale_shift(xt, 2.0, 1.0), 2.0 * xt + 1.0)
```

此时传入 CUDA Tensor：

```text title='此时传 CUDA Tensor 的 NotImplementedError'
NotImplementedError: Could not run 'myops::scale_shift' with arguments from the 'CUDA' backend.
```

这是第二章第 2 节讲的空槽位。下一阶段填它。

## 七、阶段三：CUDA 实现

### 1. CUDA 实现要多做的事

1. Kernel 的 grid / block 配置；
2. 在正确的 CUDA stream 上 launch；
3. 使用设备指针而不是主机指针；
4. launch 后的错误检查；
5. 多卡时切换到正确的设备。

### 2. 读懂一个 Kernel 需要的几个概念

本系列聚焦在 PyTorch 尽量不涉及 CUDA 相关细节。但下面的 Kernel 代码，以及[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)分析 GPU 瓶颈时用到的 occupancy、访存合并等词，都建立在几个 CUDA 执行模型的基本概念上。这一节只讲读懂本文和这一篇所需的部分；写高性能 Kernel 需要的更多知识不在本系列范围内。

**Host 与 Device**。CPU 及其内存是 host，GPU 及其显存是 device。两边地址空间独立：`x.data_ptr()` 对 CUDA Tensor 返回的是设备地址，在 CPU 代码里解引用会崩溃；反过来，Kernel 里也不能访问主机内存。数据在两边之间移动只能靠显式拷贝（`.to()`、`.cpu()`，见[《Tensor 与内存布局》第九章「Device：数据到底在哪里执行」](/pytorch-tensor-and-memory-layout.html#九device数据到底在哪里执行)）。所以 Launch 函数的职责之一是：**只把设备指针和标量参数传给 Kernel**。

**Kernel、Thread、Block、Grid**。`__global__` 标记的函数是 Kernel，它描述**一个线程**做什么；launch 时用 `<<<blocks, threads>>>` 指定启动多少线程：`threads` 个线程组成一个 block，`blocks` 个 block 组成一个 grid。所有线程执行同一段代码，靠内建变量区分自己：

| 内建变量 | 含义 | 取值范围 |
|---|---|---|
| `threadIdx.x` | 线程在 block 内的编号 | `0 .. blockDim.x - 1` |
| `blockIdx.x` | block 在 grid 内的编号 | `0 .. gridDim.x - 1` |
| `blockDim.x` | 每个 block 的线程数 | launch 时给定 |

Table: CUDA Kernel 里区分"是哪个线程"的三个内建变量

于是 `blockIdx.x * blockDim.x + threadIdx.x` 就是一个全局唯一的线程编号，最常见的用法就是让第 `i` 个线程处理第 `i` 个元素——下面的 Kernel 正是这样。`n` 通常不是 `threads` 的整数倍，最后一个 block 会有多余线程，所以 Kernel 里必须有 `if (i < n)` 的边界检查。

- **grid**
  - block 0     thread 0 .. 255   → 元素 0 .. 255
  - block 1     thread 0 .. 255   → 元素 256 .. 511
  - ...
  - block k     thread 0 .. 255   → 元素 256k .. n-1（其余线程直接返回）

**例子**：n=1024、每 block 256 线程，正好切成 4 个 block，每个线程的 `idx` 由所在 block 的起点加上自己在 block 内的编号得到：

```text title='n=1024 时的 launch 配置与线程下标'
n = 1024, threads = 256  →  blocks = (1024 + 255) / 256 = 4
idx = blockIdx.x * blockDim.x + threadIdx.x
```

这里 `/` 是整数除法，`t = threadIdx.x`。

| `blockIdx.x` | `threadIdx.x` | `idx` 计算 | 处理的元素 |
|---|---|---|---|
| 0 | `0 .. 255` | `0*256 + t` | `0 .. 255` |
| 1 | `0 .. 255` | `1*256 + t` | `256 .. 511` |
| 2 | `0 .. 255` | `2*256 + t` | `512 .. 767` |
| 3 | `0 .. 255` | `3*256 + t` | `768 .. 1023` |

Table: n=1024、每 block 256 线程时的元素分配

若 `n = 1000`，`blocks` 仍为 4。block 3 中 `idx=1000..1023` 的 24 个线程被 `if (i < n)` 拦住，直接返回。下面的 Kernel 把同一个下标记作 `i`。

`threads` 取 128 到 1024 之间、32 的倍数（256 是最常见的默认值），`blocks` 由元素总数算出。三维的 `threadIdx.y / .z` 等只是把同一编号空间按多维组织，处理图像等数据时方便，对一维 elementwise Kernel 用不到。

**Warp**。硬件并不是逐个线程调度，而是把 block 内每 32 个连续线程编成一个 **warp**，warp 内的线程锁步执行同一条指令。两个直接后果：

- **分支发散**：warp 内线程若走了不同的 `if` 分支，两条分支会串行执行，其他线程空等。`if (i < n)` 只在最后一个 warp 发散一次，代价可忽略；但按元素值分支的 Kernel 可能慢好几倍。
- **访存合并**：warp 内 32 个线程若访问**连续**的 32 个地址，硬件合并成少数几次内存事务；若地址分散，每个线程一次事务。这就是为什么 Kernel 假设输入 contiguous——[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)讲的 stride 在这里直接决定访存效率，也是[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)里 memory-bound 分析的根源之一。

访存合并的效果可以直接数**扇区**（sector）。现代 GPU（Volta 及之后）的 L1/L2 以 32B 扇区为最小取数单位，一个 warp 的一条 load 指令触碰几个扇区、每个扇区里有几个字节真被用到，就是合并好坏的全部：

一个 warp 是 32 个连续线程 t0..t31，每线程读 1 个 float（4 B），显存取数的粒度是 32 B 的扇区：

| 访问模式 | 32 个线程覆盖的地址 | 触发的扇区数 | 每个扇区用到多少 | 有效带宽 |
|---|---|---|---|---|
| (a) 连续访问 `x[idx]` | 32 × 4 B = 128 B，t0..t7 落在 0..31、t8..t15 落在 32..63…… | 4 | 32 B 全部用到 | 100% |
| (b) 跨步访问 `x[2*idx]` | 地址相隔 8 B，铺满 256 B | 8 | 每个只用到 16 B | 50% |
| (c) 每线程隔 32 B 以上（如按行读一个转置矩阵的列） | 32 个线程落在 32 个不同扇区 | 32 | 每个只用到 4 B | 1/8 |

Table: 三种访存模式触发的扇区数与有效带宽

stride 越大，同一 warp 触碰的扇区越多；极端情况下 32 个线程落在 32 个不同扇区，取回 1024B 只用 128B——搬运量是合并访问的 **8 倍**。扇区数是 L1 层面的请求账；实际到显存的流量还受 L2 命中、相邻 warp 复用同一扇区等影响。

**SM、Occupancy 与内存层次**。GPU 由几十到上百个 **SM**（Streaming Multiprocessor）组成，每个 block 被整体分配到一个 SM 上执行，一个 SM 同时驻留多个 block。SM 上活跃 warp 数与最大可驻留 warp 数之比叫 **occupancy**：占用率高，SM 才能在某些 warp 等待访存时切换到其他 warp，把延迟藏起来。每个线程用的寄存器数和每个 block 用的 **shared memory**（block 内线程共享的片上高速缓存，`__shared__` 声明）决定一个 SM 能容纳多少 block，因此也决定 occupancy。本文的 Kernel 不用 shared memory，寄存器也很少，occupancy 不是问题；reduction、矩阵乘这类需要线程间协作的 Kernel 才会用到它。内存层次从快到慢是：寄存器 → shared memory → L2 → 显存（global memory）。`__restrict__` 是对编译器的承诺——指针之间不别名——允许它更激进地缓存和重排访存。

**Stream 与异步**。Kernel launch 是把任务放进一条 **stream**（GPU 上的有序队列）后立即返回，CPU 不等待。同一 stream 内的 Kernel 按提交顺序执行，不同 stream 之间可以并发。PyTorch 的所有算子都提交到"当前 stream"，自定义 Kernel 必须提交到同一条 stream，否则与前后算子之间没有顺序保证（§5 展开）。

**每个线程一个元素**是最简单的 Kernel 形态，也是理解其他形态的起点：elementwise 算子几乎都是它；reduction（求和、softmax）需要 block 内线程用 shared memory 协作；矩阵乘则要把矩阵分块装进 shared memory 复用。PyTorch 的 `TensorIterator` CUDA 版（`at::native::gpu_kernel`）把 elementwise 形态的 launch 配置、stride 处理和向量化都封装好了，本文为了看清结构手写，真实项目应优先用它。

### 3. Kernel

```cpp title='scale_shift_cuda.cu：CUDA Kernel'
// scale_shift_cuda.cu
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

template <typename scalar_t>
__global__ void scale_shift_kernel(
    const scalar_t* __restrict__ x,
    scalar_t* __restrict__ out,
    int64_t n,
    scalar_t alpha,
    scalar_t beta) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = alpha * x[i] + beta;
  }
}
```

Kernel 只表达“对第 `i` 个元素做什么”。它假设输入是连续的一维数组——这个假设由调用方保证。

### 4. Launch 函数

```cpp title='Launch 函数 scale_shift_cuda：CUDAGuard、grid 计算、注册'
at::Tensor scale_shift_cuda(const at::Tensor& x, double alpha, double beta) {
  TORCH_CHECK(x.is_cuda(), "expected CUDA tensor");
  TORCH_CHECK(x.is_floating_point(), "expected floating dtype");

  const c10::cuda::CUDAGuard guard(x.device());   // 切换到 x 所在的 GPU
  auto x_contig = x.contiguous();
  auto out = at::empty_like(x_contig);             // x_contig 连续，输出也连续：与 CPU 版同一约定
  const int64_t n = x_contig.numel();
  if (n == 0) return out;                          // 空 Tensor：blocks 为 0 时 launch 会报错

  const int threads = 256;
  const int blocks = static_cast<int>((n + threads - 1) / threads);
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16,
      x.scalar_type(), "scale_shift_cuda", [&] {
    scale_shift_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        x_contig.data_ptr<scalar_t>(),
        out.data_ptr<scalar_t>(),
        n,
        static_cast<scalar_t>(alpha),
        static_cast<scalar_t>(beta));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

TORCH_LIBRARY_IMPL(myops, CUDA, m) {
  m.impl("scale_shift", scale_shift_cuda);
}
```

| 代码 | 为什么 |
|---|---|
| `CUDAGuard` | 多卡时确保分配和 launch 发生在输入所在的设备 |
| `getCurrentCUDAStream()` | 在 PyTorch 当前 stream 上 launch，才能与其他算子保持顺序；用默认 stream 会破坏异步语义 |
| `n == 0` 提前返回 | 空 Tensor 是合法输入 |
| `C10_CUDA_KERNEL_LAUNCH_CHECK()` | 捕获 launch 配置错误；它**不**等待 Kernel 完成，运行时错误会在之后某次同步时暴露 |
| `contiguous()` | 这个简单 Kernel 假设一维连续；真实项目可改用 CUDA 版 TensorIterator（`at::native::gpu_kernel`）支持任意 stride |

Table: Launch 函数里每段代码的作用

### 5. 异步语义

CUDA Kernel launch 是异步的：函数返回时 Kernel 可能还没执行。两个后果：

- 不能在 launch 函数返回后立刻用 CPU 计时器认为计算已完成（[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)展开）；
- Kernel 内的越界访问通常在之后某个同步点（`.cpu()`、`.item()`、`torch.cuda.synchronize()`）才报出，且报错位置与出错 Kernel 无关。调试时设置 `CUDA_LAUNCH_BLOCKING=1` 强制同步，让错误在原地暴露。

> [!NOTE] Java 经验参照：native 调用何时算完成
> JNI 调用是同步的：native 方法返回时，它的工作已经做完，出错也在这一次调用里表现出来。CUDA 算子的 launch 函数返回时只是把 Kernel 排进了 stream，更接近向单线程的 `ExecutorService` 提交任务：同一 stream 上先提交的先执行，所以后续算子可以直接拿 `out` 当输入。差别在于这里不返回 `Future`，没有可以 `get()` 的对象；等待发生在把数据读回 CPU 或显式 `synchronize()` 时，Kernel 的运行时错误也在那时才报出来。

### 6. 编译

```python title='同时编译 .cpp 与 .cu'
load(name="myops", sources=["scale_shift.cpp", "scale_shift_cuda.cu"], verbose=True,
     is_python_module=False)
```

`TORCH_LIBRARY(myops, m)` 只能出现一次（在 `.cpp` 中）；`.cu` 文件里只放 `TORCH_LIBRARY_IMPL`。

现在 Operator Table 中 `myops::scale_shift` 有了 CPU 和 CUDA 两个槽位。同一个 Python 调用，输入在哪个设备，就走哪条实现——这正是[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)里运行态分发的全部意义。

## 八、阶段四：Autograd 与 Meta

### 1. 现在还缺什么

```python title='此时 backward 不报错，但 x.grad 是 None'
x = torch.randn(4, 3, requires_grad=True)
y = torch.ops.myops.scale_shift(x, 2.0, 1.0)
y.sum().backward()      # 不报错，只有一条 UserWarning
print(x.grad)           # None：没有人告诉 Autograd 反向规则
```

```text title='没注册反向时的 UserWarning（节选）'
UserWarning: myops::scale_shift: an autograd kernel was not registered to the Autograd key(s)
but we are trying to backprop through it. This may lead to silently incorrect behavior.
```

训练脚本会照常跑完，只是 `x` 和它上游的参数得不到这条路径上的梯度。

[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)讲过 Autograd 需要每个算子提供 backward；[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)讲过 Autograd 是一个功能 Key。同样，`torch.compile` 需要在不运行真实 Kernel 的情况下推断输出 shape，这需要 Meta / Fake 实现。

按第三章的“混用”组合，这两项在 Python 侧完成。

### 2. 注册 Autograd：Python 侧

```python title='Python 侧注册 Autograd：setup_context 与 backward'
# !ref ag-setup
def _setup_context(ctx, inputs, output):
    x, alpha, beta = inputs
    # !ref ag-save
    ctx.alpha = alpha

# !ref ag-backward
def _backward(ctx, grad_out):
    # !ref ag-grad
    grad_x = grad_out * ctx.alpha
    # !ref ag-return
    return grad_x, None, None

# !ref ag-register +2
torch.library.register_autograd(
    "myops::scale_shift", _backward, setup_context=_setup_context
)
```

**说明**：注册的是两个函数，一个在前向时运行，一个在反向时运行，两者靠 `ctx` 传数据。

- [`_setup_context`](#ag-setup) 在**前向**时运行，算子每被调用一次，它跟着运行一次。`inputs` 是这次调用的全部实参 `(x, alpha, beta)`，`output` 是算出的结果。它的任务是把反向要用的东西存到 `ctx` 上。
- [`ctx.alpha = alpha`](#ag-save)：`alpha * x + beta` 对 `x` 的导数是 `alpha`，反向只需要这一个数。标量直接挂成 `ctx` 的属性；要存的如果是 Tensor，改用 `ctx.save_for_backward(x)`。
- [`_backward`](#ag-backward) 在**反向**时运行。`grad_out` 是损失对输出的梯度，`ctx` 就是前向时存过东西的那个对象。
- [`grad_x`](#ag-grad) 按链式法则算：损失对 `x` 的梯度 = 损失对输出的梯度 × 输出对 `x` 的导数 `alpha`。
- [返回值](#ag-return)按 Schema 的参数顺序 `(x, alpha, beta)` 一个参数一项。`alpha`、`beta` 是 `float`，没有梯度，填 `None`。
- [`register_autograd`](#ag-register) 把这两个函数登记到 `myops::scale_shift` 的 Autograd 槽位。

**例子**：`x = [1, 2, 3]`、`alpha = 2`、`beta = 1`，前向得到 `y = [3, 5, 7]`。执行 `y.sum().backward()` 时，`grad_out = [1, 1, 1]`，`_backward` 返回 `grad_x = [2, 2, 2]`，这就是 `x.grad`。

它等价于[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)里的 `autograd.Function`，但注册到了 Operator Table 的 Autograd Key，因此对 `torch.ops.myops.scale_shift` 的所有调用自动生效。`_backward` 返回值的个数和位置必须与 Schema 参数一一对应。

### 3. 注册 Autograd：C++ 侧（备选）

如果扩展要在纯 C++ 环境使用，Autograd 也可以在 C++ 注册：

```cpp title='C++ 侧注册 Autograd：autograd::Function 加 typed handle'
#include <torch/autograd.h>
#include <ATen/core/dispatch/Dispatcher.h>

// !ref cpp-ag-handle +5
static const auto& scale_shift_op() {
  static auto op = c10::Dispatcher::singleton()
      .findSchemaOrThrow("myops::scale_shift", "")
      .typed<at::Tensor(const at::Tensor&, double, double)>();
  return op;
}

// !ref cpp-ag-class
class ScaleShiftFunction : public torch::autograd::Function<ScaleShiftFunction> {
 public:
  static at::Tensor forward(torch::autograd::AutogradContext* ctx,
                            const at::Tensor& x, double alpha, double beta) {
    // !ref cpp-ag-save
    ctx->saved_data["alpha"] = alpha;
    // !ref cpp-ag-guard
    at::AutoDispatchBelowADInplaceOrView guard;
    // !ref cpp-ag-call
    return scale_shift_op().call(x, alpha, beta);
  }
  static torch::autograd::tensor_list backward(torch::autograd::AutogradContext* ctx,
                                               torch::autograd::tensor_list grads) {
    // !ref cpp-ag-backward +1
    double alpha = ctx->saved_data["alpha"].toDouble();
    return {grads[0] * alpha, at::Tensor(), at::Tensor()};
  }
};

at::Tensor scale_shift_autograd(const at::Tensor& x, double alpha, double beta) {
  // !ref cpp-ag-apply
  return ScaleShiftFunction::apply(x, alpha, beta);
}

// !ref cpp-ag-impl +2
TORCH_LIBRARY_IMPL(myops, Autograd, m) {
  m.impl("scale_shift", scale_shift_autograd);
}
```

**说明**：把鼠标停在下面的链接上，对应的代码行会高亮。

- [`scale_shift_op()`](#cpp-ag-handle)：`TORCH_LIBRARY` 不会为自定义算子生成 `torch::ops::myops::scale_shift` 这样的 C++ 函数，那是 Codegen 只给原生算子做的事。所以按名字从 Operator Table 里取出这个算子的句柄，`.typed<...>()` 给句柄加上 C++ 签名，之后才能用普通参数调用它。`static` 保证只查一次。
- [`ScaleShiftFunction`](#cpp-ag-class) 继承 `torch::autograd::Function`，按约定提供两个静态函数 `forward` 和 `backward`。
- [`ctx->saved_data`](#cpp-ag-save) 是一个按名字存取的表，这一行相当于 Python 侧的 `ctx.alpha = alpha`。
- [`AutoDispatchBelowADInplaceOrView`](#cpp-ag-guard)：在它的作用域内，当前线程的分发排除 Autograd 和 ADInplaceOrView 两类 Key。
- [`scale_shift_op().call(...)`](#cpp-ag-call) 再次调用同一个算子。上一行已经排除了 Autograd，这次分发落到 CPU / CUDA 的实现，不会回到本函数。
- [`backward`](#cpp-ag-backward) 取回 `alpha`，`grads[0]` 是损失对输出的梯度。返回的列表按 `forward` 的参数顺序一个参数一项，`alpha`、`beta` 没有梯度，填空的 `at::Tensor()`。
- [`ScaleShiftFunction::apply`](#cpp-ag-apply)：注册到 Autograd 槽位的函数只做这一件事。`apply` 先调 `forward`，再给结果挂上指向 `backward` 的 `grad_fn`。
- [`TORCH_LIBRARY_IMPL(myops, Autograd, m)`](#cpp-ag-impl) 把 `scale_shift_autograd` 填进 `myops::scale_shift` 的 Autograd 槽位。

`forward` 里那次调用让同一个算子被 Dispatcher 分发了两次，第二次的 KeySet 少了 Autograd：

![Autograd 包装再入 Dispatcher 与 CUDA 异步提交的时间顺序](/img/in-post/pytorch-cpp-extension-autograd-redispatch.svg)

这里取 CUDA 输入、`x.requires_grad=True` 且梯度模式开启的情况。时间轴只表示先后，不表示耗时比例。

1. Python 调用 `torch.ops.myops.scale_shift(x, 2.0, 1.0)`。普通 CUDA Tensor 的 KeySet 含 `AutogradCUDA` 和 `CUDA` 等 Key；此处省略无关功能 Key，先命中 Autograd 槽位 `scale_shift_autograd`。
2. `ScaleShiftFunction::apply` 进入 `forward`，`ctx` 保存 `alpha`。`AutoDispatchBelowADInplaceOrView` 在当前线程排除 Autograd 与 ADInplaceOrView Key，再通过 typed handle 调用 `scale_shift_op().call(x, alpha, beta)`。
3. Dispatcher 再次查表，命中 CUDA 槽位 `scale_shift_cuda`，不再进入 Autograd，因此不会递归。这里不是说剩余 KeySet 字面上只有一个 `CUDA`。
4. `scale_shift_cuda` 在当前 stream 上提交 CUDA Kernel，返回 `out`；Dispatcher 把它交回 Autograd 包装。CPU 不等待 GPU 完成，图中 GPU 色块延伸过返回点只表示可能的重叠。
5. `apply` 为 `out` 挂上指向 backward 的 `grad_fn`，再经 Dispatcher 返回 Python 的 `y`，此时 `requires_grad=True`。

`AutoDispatchBelowADInplaceOrView` 就是[《Dispatcher 与算子系统》第七章「运行态（2）：分发」](/pytorch-dispatcher-and-operator-system.html#七运行态2分发)讲的“功能 Key 执行后去掉自身 Key 再次分发”：forward 内部再次调用算子时不能再进入 Autograd Key，否则无限递归。图中第二次 `op.call` 之所以能落到 CUDA kernel，正是因为查表前 KeySet 已经被剔除了 Autograd。

### 4. 注册 Meta / Fake 实现

```python title='register_fake：只描述输出元数据'
@torch.library.register_fake("myops::scale_shift")
def _fake(x, alpha, beta):
    # 只描述输出的 shape / dtype / device / stride；不算数
    return torch.empty_like(x, memory_format=torch.contiguous_format)
```

`memory_format=torch.contiguous_format` 不是可有可无的：Fake 实现描述的元数据里**包括 stride**。第六、七章的真实实现都返回连续输出，若这里写成默认的 `empty_like(x)`（沿用输入 stride），对转置输入 Fake 会报"输出 stride 与输入相同"、真实实现却给出连续 stride，`opcheck` 的 `test_faketensor` 会失败，`torch.compile` 也可能据错误的 stride 做出错误的布局假设。

有了 Fake 实现：

- `torch.compile` 可以把算子纳入图捕获。
- Meta Tensor 上可以调用这个算子做 shape 推断。
- `opcheck` 能检查 Fake 与真实实现是否一致。

C++ 侧的等价做法是向 `Meta` Key 注册一个只调用 `at::empty_like` 的函数。

> [!NOTE] Java 经验参照：编译器怎样对待 native 实现
> HotSpot 的 JIT 也看不进普通 JNI native 方法的内部，把它当作一次不透明调用；调用方照样能被编译，因为方法签名已经给出了返回值的静态类型。`torch.compile` 同样看不进 Kernel，但它追踪时需要的是输出的 shape、dtype、device、stride，这些不在 Schema 里（Schema 只写了 `-> Tensor`），要由 Fake 实现算出来。没有 Fake 实现，编译器就无法把这个算子放进它捕获的图里。

### 5. 完成后的 Operator Table

| DispatchKey | 实现 | 阶段 |
|---|---|---|
| CPU | `scale_shift_cpu` | 二 |
| CUDA | `scale_shift_cuda` | 三 |
| Autograd | `register_autograd` 生成的包装 | 四 |
| Meta（Fake） | `_fake` | 四 |

Table: 完成后的 Operator Table

把这张表按运行态展开，可以分成真实 Tensor 的后端执行和 Fake / Meta 的元数据推断两条路径。下面省略与本文无关的功能 Key：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：完成后的 Operator Table：真实 Tensor 的 Autograd 与后端分发、Fake / Meta 的元数据推断
flowchart TB
    IN["torch.ops.myops.scale_shift(x, 2.0, 1.0)"]
    MODE{"真实执行还是元数据推断"}
    KS["<b>计算有效 DispatchKeySet</b><br/>Tensor KeySet + 当前线程 TLS 状态"]
    AGS["<b>Autograd 槽位</b><br/>register_autograd 生成的包装"]
    STRIP["<b>需要梯度时保存 ctx</b><br/>排除 Autograd Key，再分发"]
    SEL{"后端槽位"}
    CPUS["<b>CPU 槽位</b><br/>scale_shift_cpu"]
    CUDAS["<b>CUDA 槽位</b><br/>scale_shift_cuda"]
    METAS["<b>Fake / Meta 实现 _fake</b><br/>只描述 shape / dtype / device / stride"]
    OUT["<b>返回 out</b><br/>梯度模式开启且输入需要梯度时挂 grad_fn"]
    OUT2["<b>FakeTensor / torch.compile 图捕获</b><br/>不运行真实 Kernel"]
    IN --> MODE
    MODE -->|真实 Tensor| KS
    MODE -->|FakeTensor 或 Meta Tensor| METAS
    KS -->|含 Autograd Key| AGS --> STRIP --> SEL
    KS -->|Autograd 被排除，如 inference_mode| SEL
    SEL -->|CPU| CPUS --> OUT
    SEL -->|CUDA| CUDAS --> OUT
    METAS --> OUT2
    classDef auto fill:#fde9c9,stroke:#c77d00;
    classDef backend fill:#dbeafe,stroke:#1d4ed8;
    classDef meta fill:#e5e7eb,stroke:#4b5563;
    class AGS,STRIP auto;
    class CPUS,CUDAS backend;
    class METAS,OUT2 meta;
```

`requires_grad=False` 不等于没有 Autograd Key。普通 Tensor 仍会经过 Autograd 包装；包装内部用梯度模式和输入的 `requires_grad` 判断是否建图，不需要时直接走无梯度分发。FakeTensor 也不是按它的表面 device 选真实 CPU / CUDA Kernel，而是由 Fake 机制转到元数据实现。

这一行现在与原生算子 `add` 的结构相同，用户调用时的分发过程也相同。四个阶段中，用户代码 `torch.ops.myops.scale_shift(x, 2.0, 1.0)` 一行都没有改变。

## 九、测试与 Benchmark

### 1. 至少要测什么

- **正确性**
  - 与参考实现 `alpha * x + beta` 数值一致；
  - shape：标量、一维、高维、空 Tensor；
  - dtype：float32 / float64 / float16 / bfloat16；
  - CPU 与 CUDA 结果一致；
  - contiguous 与 non-contiguous 输入；
  - 非法输入：整数 dtype、错误设备 → 应报清晰错误而非崩溃；
  - 极端数值：inf、nan、极大 alpha。
- **Autograd**
  - `gradcheck`（一阶）；
  - `gradgradcheck`（二阶，如支持）。
- **系统集成**
  - Fake 与真实实现的 shape / dtype 一致；
  - `torch.compile` 下能被捕获且结果正确；
  - 多 GPU 下在正确设备上执行。

### 2. `torch.library.opcheck`

一站式检查：Schema 与实现是否一致（`test_schema`）、Fake 的输出元数据与真实实现是否一致（`test_faketensor`）、Autograd 注册是否合法（`test_autograd_registration`）、用动态 shape 经 AOTAutograd 编译后，输出和梯度与直接执行是否相同（`test_aot_dispatch_dynamic`）。默认就跑这四项。它**不**做有限差分——梯度数值对不对是下一节 `gradcheck` 的事，`opcheck` 只检查"注册得对不对"。

```python title='用 opcheck 检查各设备、dtype 与非连续输入的注册'
from torch.library import opcheck

for device in ["cpu", "cuda"]:
    for dtype in [torch.float32, torch.float64]:
        x = torch.randn(4, 3, device=device, dtype=dtype, requires_grad=True)
        opcheck(torch.ops.myops.scale_shift, (x, 2.0, 1.0))
        opcheck(torch.ops.myops.scale_shift, (x.t(), 2.0, 1.0))   # 非连续输入：Fake 与真实实现的 stride 也要一致
```

这些正是自定义算子最容易出错、又最难靠肉眼发现的地方。

### 3. `gradcheck`

```python title='gradcheck 做有限差分'
from torch.autograd import gradcheck

x = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
assert gradcheck(lambda t: torch.ops.myops.scale_shift(t, 2.0, 1.0), (x,))
```

必须使用 `float64`，否则有限差分的数值误差会导致误报。

### 4. Benchmark

```python title='Benchmark：自定义算子对比原生表达式'
import torch.utils.benchmark as benchmark

x = torch.randn(1 << 20, device="cuda")
t_custom = benchmark.Timer(stmt="torch.ops.myops.scale_shift(x, 2.0, 1.0)", globals={"x": x})
t_native = benchmark.Timer(stmt="2.0 * x + 1.0", globals={"x": x})
print(t_custom.timeit(100))
print(t_native.timeit(100))
```

`benchmark.Timer` 自动处理 CUDA 同步和预热。这个对照有意义：原生写法是两个 Kernel（`mul`、`add`），自定义算子是一个融合 Kernel，收益来自少一次内存读写和一次 launch。是否真的更快要看数据；[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)系统讨论如何解读。

如果自定义算子没有比原生组合更快，它的价值只剩“可被 compile 视为整体”和“可自定义反向”，需要重新评估是否值得维护一份 C++/CUDA 代码。

## 十、构建、ABI 与分发

第四章解决的是“在开发机上编译起来”；这一章解决“交给别人也能用”。

### 1. 从 JIT `load` 到 `setup.py`

发布时改为第四章 §4 的 setuptools 方式，目录也按那里的结构放。`csrc/` 里的两个文件就是第六、七章的源码，只在 `scale_shift.cpp` 末尾加一个模块入口：

```cpp title='给 setuptools 产物加一个空的 PYBIND11_MODULE 入口'
// csrc/scale_shift.cpp 末尾追加：给 setuptools 产物一个 Python 模块入口
// （没有它，`import myops._C` 会因找不到 PyInit__C 而失败；模块本身可以是空的）
#include <torch/extension.h>          // PYBIND11_MODULE 来自这里；放在文件开头也可以
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
```

`_autograd.py` 放第八章的三个函数，只有函数体。那里的 `register_autograd(...)` 语句和 `@register_fake` 装饰器不带过来，注册统一放在 `__init__.py`：

```python title='myops/_autograd.py：反向与 Fake 的三个函数'
# myops/_autograd.py
import torch

def _setup_context(ctx, inputs, output):
    x, alpha, beta = inputs
    ctx.alpha = alpha

def _backward(ctx, grad_out):
    return grad_out * ctx.alpha, None, None

def _fake(x, alpha, beta):
    return torch.empty_like(x, memory_format=torch.contiguous_format)
```

`__init__.py` 完成加载与 Python 侧注册：

```python title='myops/__init__.py：import _C 并完成 Python 侧注册'
# myops/__init__.py
import torch

# 第 4 节的版本检查放在这里，必须在 import _C 之前

from . import _C                     # import 触发 TORCH_LIBRARY 静态初始化

from ._autograd import _backward, _setup_context, _fake
torch.library.register_autograd("myops::scale_shift", _backward, setup_context=_setup_context)
torch.library.register_fake("myops::scale_shift")(_fake)

scale_shift = torch.ops.myops.scale_shift   # 提供一个友好的别名
```

机器上没有 CUDA Toolkit 时，把 `setup.py` 里的 `CUDAExtension` 换成 `CppExtension`，并从 `sources` 里去掉 `.cu` 文件，其余不变。

安装后换一个目录验证。留在项目根目录里，`import myops` 找到的是源码目录 `myops/`，里面没有 `_C`：

```bash title='安装并验证：import、opcheck'
pip install --no-build-isolation .
cd /tmp
python -c "import torch, myops; print(myops.scale_shift(torch.ones(3), 2.0, 1.0))"   # tensor([3., 3., 3.])
python -c "import torch, myops; from torch.library import opcheck; opcheck(torch.ops.myops.scale_shift, (torch.randn(4, 3, requires_grad=True), 2.0, 1.0))"
```

### 2. ABI：为什么“在开发机上能跑”经常不成立

C++ 扩展与 PyTorch 之间是二进制接口。以下任何一项不一致，都可能在加载时报符号错误，或运行时静默崩溃：

| 因素 | 说明 |
|---|---|
| PyTorch 版本 | ATen / c10 的 C++ API 和内部结构在小版本间也可能变化；扩展通常要针对特定版本编译 |
| CUDA 版本 | 扩展编译用的 CUDA Toolkit 要与 PyTorch wheel 对应的 CUDA 版本一致 |
| C++ ABI | 官方包固定按 `_GLIBCXX_USE_CXX11_ABI=1` 编译；扩展和它链接的 C++ 库都不能设成 0 |
| 编译器 | GCC 主版本差异可能导致 ABI 不兼容 |
| GPU 架构 | `nvcc` 的 `-gencode` 要覆盖目标 GPU 的 compute capability，否则“no kernel image” |

Table: 影响 ABI 兼容的因素

根源与[《项目工程化与生产交付》的「AI-Infra 的依赖难题」](/python-engineering-and-production-delivery.html#五ai-infra-的依赖难题)一章讨论的 `torch==2.x+cu12x` 本地版本标识相同：**PyTorch 的二进制制品绑定了平台、CUDA 和 ABI**，扩展随之绑定。

> [!NOTE] Java 经验参照：JNI 库与 JDK 版本
> JNI 库同样有平台和编译器的绑定（操作系统、CPU 架构、libc），这一点两边一样。但 JNI 库面对 JVM 的那一面是 `jni.h` 定义的 C 接口，按规范向后兼容，同一个 `.so` 通常可以跨多个 JDK 大版本使用。PyTorch 扩展链接的是 ATen / c10 的 C++ 接口，类的内存布局和符号名随版本变化，没有同等的稳定承诺，所以默认要针对每个 PyTorch 版本重新编译。

例外是 **LibTorch Stable ABI**：扩展只用 `torch/csrc/stable/` 下的头文件，用 `STABLE_TORCH_LIBRARY` 代替 `TORCH_LIBRARY`、用 `torch::stable::Tensor` 代替 `at::Tensor`，底下走一层保持兼容的 C 接口，编译一次就能在多个 PyTorch 版本上加载。代价是能调用的 API 少，`TensorIterator`、`AT_DISPATCH_*` 这类 ATen 内部设施不在其中，本文的 CPU 实现要改写才能用。它的原理见[《与 Python 之间》](/cpp-pybind11-python-c-api-and-abi.html#3-libtorch-stable-abipytorch-torchcsrcstable-的现状vllm-015-尚未使用)里「libtorch stable ABI」一节。

### 3. 分发策略

| 策略 | 做法 | 代价 |
|---|---|---|
| 源码分发 | 发布 sdist，`pip install` 时本地编译 | 用户需要编译器和 CUDA Toolkit；安装慢 |
| 预编译 wheel | 为每个 PyTorch × CUDA × Python 组合构建 wheel | 组合矩阵大，CI 成本高 |
| 随基础镜像交付 | 在 Docker 镜像中预编译 | 最可控，只适用于容器化部署 |

Table: 三种分发策略的做法与代价

内部 AI-Infra 项目以第三种最常见；开源库通常前两种并行。

### 4. 运行时检查

在 `__init__.py` 中做一次版本检查，把模糊的符号错误变成明确的提示。它必须写在 `from . import _C` **之前**，否则符号错误先一步抛出，检查执行不到：

```python title='__init__.py 里的 torch 版本检查'
_BUILT_AGAINST = (2, 16)
if tuple(int(p) for p in torch.__version__.split(".")[:2]) != _BUILT_AGAINST:
    raise ImportError(f"myops was built against torch {_BUILT_AGAINST}, got {torch.__version__}")
```

比较的是主版本和次版本两个整数。用字符串前缀判断会出错：`"2.10.0".startswith("2.1")` 也是真。

## 十一、本文小结

### 1. 三个概念

- **三步**：定义 Schema → 注册到 DispatchKey → 编写实现。
- **两种接入方式**：`torch.library`（Python）/ `TORCH_LIBRARY`（C++），操作同一张 Operator Table。
- **四个阶段**：Python → C++ CPU → CUDA → Autograd + Meta，每个阶段往同一行 Operator Table 里多填几格。

### 2. 自定义算子与原生算子的对应

| 环节 | 自定义算子 | 原生算子 |
|---|---|---|
| 定义 | `torch.library.define` / `TORCH_LIBRARY` | `native_functions.yaml` |
| 注册 | `torch.library.impl` / `TORCH_LIBRARY_IMPL` | `dispatch` 字段 + Codegen 注册代码 |
| 实现 | Python / C++ / CUDA 函数 | `aten/src/ATen/native/` |
| Autograd | `register_autograd` / Autograd Key | `derivatives.yaml` + Codegen |
| Meta | `register_fake` / Meta Key | Structured Kernel 的 meta 函数 |

Table: 自定义算子与原生算子各环节的对应

### 3. 构建基础的核心事实

- 扩展是共享库；`import` 加载它；静态初始化执行 `TORCH_LIBRARY` 完成注册。
- `c10` 是基础设施，`at` 是 Tensor 与算子，`torch` 是高层封装。
- 始终通过 `torch.utils.cpp_extension` 构建，不手写编译命令。
- pybind11 暴露普通函数，`TORCH_LIBRARY` 注册算子；要成为算子必须走后者。

### 4. 实现层必须处理的四件事

- **device**：TORCH_CHECK 设备；CUDA 下用 CUDAGuard 与当前 stream
- **dtype**：AT_DISPATCH 把运行时 dtype 桥接到编译期模板
- **stride**：contiguous() 或 TensorIterator，二选一
- **生命周期**：at::Tensor 是句柄；data_ptr 只在 Tensor 存活期间有效

### 5. 一个算子完成的标准

- 定义了 Schema 并声明了 mutability
- 注册了目标后端的实现
- 注册了 Autograd
- 注册了 Fake / Meta
- opcheck 与 gradcheck 通过
- Benchmark 证明它比原生组合有价值
- 构建与 ABI 在目标环境可复现

把这七条按顺序串起来，就是一张核对流程图——前四步完成 Schema、后端、Autograd 和 Fake / Meta 注册，后三步是把它交给别人之前必须过的关。Schema 是算子的契约，不是 DispatchKey 槽位：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 620}}}%%
%% 图：一个算子完成的七条标准：定义与注册、校验、Benchmark、构建与 ABI 检查
flowchart TB
    S1["<b>1. Schema 定义</b><br/>• myops::scale_shift(Tensor x, float alpha, float beta) → Tensor<br/>• 声明 mutates_args / alias"]
    S2["<b>2. 后端实现并注册</b><br/>CPU / CUDA / Meta 槽位"]
    S3["<b>3. Autograd 注册</b><br/>register_autograd 或 Autograd Key"]
    S4["<b>4. Fake / abstract impl</b><br/>register_fake，供 FakeTensor 与 torch.compile"]
    S5["<b>5. 校验</b><br/>opcheck + gradcheck（float64）"]
    S6["<b>6. Benchmark 对比 native</b><br/>2.0 * x + 1.0 两个 Kernel vs 一个融合 Kernel"]
    S7["<b>7. 构建 / ABI 检查</b><br/>• 扩展与依赖库都不设 _GLIBCXX_USE_CXX11_ABI=0<br/>• torch 版本 pin，TORCH_CUDA_ARCH_LIST 覆盖目标 GPU"]
    R["重新评估是否值得维护一份 C++/CUDA 代码"]
    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7
    S5 -->|失败，回头修实现或 Fake| S2
    S6 -->|不比 native 快| R
    classDef table fill:#dbeafe,stroke:#1d4ed8;
    classDef verify fill:#dcfce7,stroke:#15803d;
    classDef ship fill:#fde9c9,stroke:#c77d00;
    class S1,S2,S3,S4 table;
    class S5,S6 verify;
    class S7,R ship;
```

### 6. 本篇涉及的源码位置

本篇的注册、Autograd 与 Fake 分发按 [PyTorch v2.16.0](https://github.com/pytorch/pytorch/tree/v2.16.0) 核对。源码位置如下（对应[《PyTorch 整体介绍》第七章「代码视角——源码目录与库的分层」](/pytorch-overall-introduction.html#七第三张地图代码视角源码目录与库的分层)的代码地图）：

| 路径 | 内容 |
|---|---|
| `torch/utils/cpp_extension.py` | `load`、`CppExtension`、`CUDAExtension`、`BuildExtension`：扩展的构建与加载 |
| `torch/library.h`、`torch/library.py` | `TORCH_LIBRARY` / `TORCH_LIBRARY_IMPL` 宏；`torch.library.custom_op`、`register_fake`、`opcheck` |
| `torch/extension.h`、`torch/csrc/api/include/torch/` | 扩展统一包含的头；libtorch C++ 前端 |
| `aten/src/ATen/Dispatch.h` | `AT_DISPATCH_*` 宏族 |
| `c10/cuda/CUDAGuard.h`、`CUDAStream.h`、`CUDAException.h` | `CUDAGuard`、`getCurrentCUDAStream`、`C10_CUDA_KERNEL_LAUNCH_CHECK` |
| `aten/src/ATen/native/cuda/Loops.cuh` | `gpu_kernel`：CUDA 版 TensorIterator，替代手写 launch 配置 |
| `torch/csrc/autograd/custom_function.h` | C++ 侧 `torch::autograd::Function` |
| `torch/testing/_internal/optests/` | `opcheck` 的实现：对自定义算子跑 Schema、Autograd、FakeTensor 等一致性测试 |

Table: 本篇涉及的源码位置

[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)进入编译器：

> **当算子已经是 PyTorch 眼中的一个整体节点后，`torch.compile` 如何捕获包含它的 Python 程序，并把多个算子融合成更少的 Kernel？**

## 十二、自测

1. 自定义算子只注册了 CPU 与 CUDA 实现，没有 `register_fake`，`torch.compile` 会怎样？

   <details markdown="1"><summary>答案</summary>

   Dynamo 用 FakeTensor 推断输出形状时找不到 Fake 实现，在这个算子处 graph break（原因是 “Operator does not support running with fake tensors”），这个算子退回 eager 执行；设了 `fullgraph=True` 时直接报错。`register_fake` 提供一个只算形状与 dtype、不碰数据的实现。

   </details>

2. CUDA 实现里为什么要 `c10::cuda::CUDAGuard guard(x.device())` 与 `at::cuda::getCurrentCUDAStream()`？漏掉会怎样？

   <details markdown="1"><summary>答案</summary>

   输入可能在非 0 号卡上，kernel launch 用的是 TLS 里的“当前设备”，不切换就 launch 到错误的卡（非法地址）；不用当前 stream 则与 PyTorch 其他算子不在同一队列，失去顺序保证与重叠，可能读到还没算完的数据。

   </details>

3. `AT_DISPATCH_FLOATING_TYPES_AND_HALF` 与只写 `float` 版本差在哪？用户传 `bfloat16` 会怎样？

   <details markdown="1"><summary>答案</summary>

   宏为 float / double / half 各实例化一份 kernel 并按 `scalar_type()` 分发；只写 float 时 `data_ptr<float>()` 对其他 dtype 报错。bf16 不在这个宏的列表里，会落到 default 分支报 “not implemented for BFloat16”——要用 `..._AND2(kHalf, kBFloat16, ...)`。

   </details>

4. `torch.library.opcheck(op, args)` 检查哪几件事？

   <details markdown="1"><summary>答案</summary>

   Schema 与实际行为一致（别名、可变性）；Autograd 公式是否通过 `register_autograd` 或 Autograd Key 注册（不做有限差分，梯度数值由 `gradcheck` 检查）；FakeTensor / Meta 实现与真实实现的形状、dtype 一致；动态 shape 下经 AOTAutograd 编译后，输出和梯度与直接执行相同。它把原生算子靠 Codegen 保证的东西变成对自定义算子的测试。

   </details>

5. `cpp_extension.load(name, sources)` 与 `setup.py` + `CUDAExtension` 构建的扩展，各适合什么阶段？

   <details markdown="1"><summary>答案</summary>

   `load` 即时编译进缓存目录、改代码重跑即可，适合开发；`setup.py` 产出 wheel、可分发、可控 ABI 与架构列表，适合交付。两者最终都是一个 `.so` 里的 `TORCH_LIBRARY` 静态注册。

   </details>

[^q0]: 三步、两种接入、四个阶段。**三步**：定义 Schema（`scale_shift(Tensor x, float alpha, float beta) -> Tensor`，与 `native_functions.yaml` 同一种语言）→ 注册到 DispatchKey（CPU / CUDA / Autograd / Meta 各一份）→ 编写实现（[第二章](#二三步定义注册实现)）。**两种接入**：Python 的 `torch.library.define / impl / register_autograd / register_fake`，C++ 的 `TORCH_LIBRARY / TORCH_LIBRARY_IMPL`，两者写进同一张 Operator Table，`torch.ops.myops.scale_shift` 按名字取回（[第三章](#三两种接入方式torchlibrary-与-torch_library)）。**四个阶段**逐步落地：纯 Python 实现建立契约 → C++ CPU 实现（`AT_DISPATCH` 展开 dtype、`cpp_extension.load` 即时编译）→ CUDA 实现（`CUDAGuard`、当前 stream、launch 检查）→ Autograd 与 Meta（`register_fake` 给 `torch.compile` 与 shape 推断用）（[第五](#五阶段一python-实现建立契约)至[八章](#八阶段四autograd-与-meta)）。**验证**：`torch.library.opcheck` 对 Schema、Autograd、FakeTensor、别名信息做一致性检查，加 `gradcheck` 与对照 CPU 参考实现——原生算子靠 yaml + Codegen 自动获得的东西，自定义算子要自己补齐（[第九章](#九测试与-benchmark)、[第十章](#十构建abi-与分发)）。
