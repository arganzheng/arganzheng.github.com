---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（08）：扩展 PyTorch（上）——C++ 扩展与自定义算子"
subtitle: "Extending PyTorch, Part 1: C++ Extensions and Custom Operators"
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-02-18
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)讲了 PyTorch 自带的算子怎样填进 Operator Table、调用时怎样查表，例子是 `add`。这一篇换到开发者的位置：**PyTorch 里没有的算子，怎样写一个接进去，让它像自带的算子一样能选设备、能求导、能被编译**[^q0]？

工作中常见的需求都要走这条路：把几个 Kernel 融合成一个、给推理引擎加定制算子、把已有的 C++ / CUDA 代码接进训练脚本。

全文只用一个算子，`scale_shift(x, alpha, beta) = alpha * x + beta`，和一组输入：

```text title='贯穿全文的输入与输出'
x = [[1, 2, 3],        alpha = 2, beta = 1        y = [[3,  5,  7],
     [4, 5, 6]]                                        [9, 11, 13]]
```

计算本身很简单，篇幅都留给计算以外的部分：内存布局、数据类型、设备、反向、编译和打包。

## 一、总览：给 Operator Table 加一行

### 1. 扩展 PyTorch 的两个方向

Operator Table 是一张二维表：一行是一个算子，一列是一个 DispatchKey（CPU、CUDA、Autograd 等），格子里放的是实现函数。扩展 PyTorch 就是往这张表里加东西，有两个方向：加一行，或者加一列。

![扩展 PyTorch 的两个方向：加一个算子是加一行，加一种设备是加一列](/img/in-post/extending-pytorch-cpp-extensions-and-custom-operators-two-directions.svg)

- **加一行（上篇，即本篇）**：设备是 PyTorch 已经支持的 CPU 和 CUDA，算子是新的。要自己写 Schema 和这一行里的每个格子。
- **加一列（下篇）**：算子是 PyTorch 已有的，设备是新的。PyTorch 为源码里没有的设备留了一个 Key，叫 PrivateUse1。要先让 PyTorch 认识这种设备，再给最少的几个算子填上格子，其余的退回 CPU 执行。见[《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html)。

下篇要用到本篇的手写注册和加载 `.so`，所以先讲加一行。

### 2. 先跑一遍：六行 Python 定义一个算子

```python title='用 custom_op 定义 scale_shift 并调用'
import torch

@torch.library.custom_op("myops::scale_shift", mutates_args=())
def scale_shift(x: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    return alpha * x + beta

x = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
print(torch.ops.myops.scale_shift(x, 2.0, 1.0))
print(torch.ops.myops.scale_shift.default._schema)
```

```text title='输出'
tensor([[ 3.,  5.,  7.],
        [ 9., 11., 13.]])
myops::scale_shift(Tensor x, float alpha, float beta) -> Tensor
```

`myops::scale_shift` 已经是一个 PyTorch 算子：表里有它的一行，`torch.ops.myops.scale_shift` 就是这一行的调用入口。`myops` 是自己起的命名空间，和 PyTorch 自带算子的 `aten` 分开。第二行输出是这一行的 **Schema**，即算子的名字、参数和返回值。

这个版本能算对，但计算仍由 Python 组合两个自带算子完成，也没有告诉 PyTorch 怎样求导、怎样在不计算的情况下推出输出的形状。后面几章把缺的补上。

### 3. 四个阶段：每个阶段填哪几格

从上面的 Python 版本开始，分四个阶段把这一行填完：

![四个阶段与 Operator Table 的格子：每个阶段新填的格子用橙色标出](/img/in-post/extending-pytorch-cpp-extensions-and-custom-operators-stage-slots.svg)

- **阶段一**：上一节的代码。一个 Python 函数同时用在 CPU 和 CUDA 上。它的结果留作后面各阶段的参考答案。Autograd 和 Meta 还没有实现，`custom_op` 只放了用到就报错的占位函数，图里记作空。
- **阶段二**：Schema 改由 C++ 定义，写 CPU 实现。同一个进程里 `myops` 只能定义一次，所以从这里起要重开 Python 进程。
- **阶段三**：给同一行加上 CUDA 实现。
- **阶段四**：加上反向规则和 Meta 实现。Meta 实现只推出输出的 shape、dtype、device、stride，不计算数值，`torch.compile` 靠它在编译时推断形状。

从阶段一到阶段四，用户写的 `torch.ops.myops.scale_shift(x, 2.0, 1.0)` 一个字都不用改。

### 4. 本文主线与章节安排

四个阶段是全文的主轴。阶段一之前先定下 Schema，阶段二之前先弄清 C++ 代码怎样编译、加载、注册；四格填完之后是测试和打包。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先定 Schema，分四个阶段填完一行，再测试、打包
flowchart TB
    C2["<b>先定契约：Schema（第二章）</b><br/>• 名字、参数、返回值<br/>• 类型怎样对应到 Python 和 C++<br/>• 会不会修改输入"]
    subgraph STAGE["四个阶段（第三至七章）"]
        direction TB
        C3["<b>阶段一：Python 实现（第三章）</b><br/>• custom_op 做了哪三件事<br/>• 实现注册到哪个 DispatchKey"]
        C4["<b>让 C++ 代码变成算子（第四章）</b><br/>• 编译成 .so，加载时注册<br/>• 最小骨架<br/>• 常见错误"]
        C5["<b>阶段二：CPU 实现（第五章）</b><br/>• 检查输入<br/>• stride 与 dtype"]
        C6["<b>阶段三：CUDA 实现（第六章）</b><br/>• 读懂 Kernel 的几个概念<br/>• Kernel 与 launch 函数<br/>• 异步语义"]
        C7["<b>阶段四：Autograd 与 Meta（第七章）</b><br/>• 注册反向<br/>• 注册 Fake 实现"]
        C3 -- "同一个 Schema，换 C++ 写" --> C4
        C4 -- "骨架能跑，换上真正的实现" --> C5
        C5 -- "同一个契约搬到 GPU" --> C6
        C6 -- "还不能求导和编译" --> C7
    end
    C8["<b>测试与 Benchmark（第八章）</b><br/>• 数值、opcheck、gradcheck<br/>• 比原生组合快在哪"]
    C9["<b>打包与 ABI（第九章）</b><br/>• 完整的目录和每个文件<br/>• 换一台机器为什么会坏"]
    C2 -- "契约定了，开始写实现" --> C3
    C7 -- "验证对错与快慢" --> C8
    C8 -- "交给别人用" --> C9
    classDef pre fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef stage fill:#fde7c8,stroke:#c98a00,color:#222
    classDef cross fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2 pre
    class C3,C4,C5,C6,C7 stage
    class C8,C9 cross
```

**说明**：

- **先定契约**：四个阶段换的是实现，Schema 不变，所以先写它（[第二章](#二先定契约schema)）。
- **阶段一**：看清 `custom_op` 一个装饰器替你做了什么，得到一份参考结果（[第三章](#三阶段一python-实现)）。
- **让 C++ 代码变成算子**：一段 C++ 源码怎样编译成共享库，加载时怎样自己登记进 Operator Table（[第四章](#四让-c-代码变成算子)）。
- **阶段二**：CPU 实现，处理非法输入、不连续的内存和多种 dtype（[第五章](#五阶段二cpu-实现)）。
- **阶段三**：写 CUDA Kernel 和启动它的函数，说明 GPU 调用为什么是异步的（[第六章](#六阶段三cuda-实现)）。
- **阶段四**：补上反向和 Fake 实现，让算子能求导、能被 `torch.compile` 捕获（[第七章](#七阶段四autograd-与-meta)）。
- **测试与 Benchmark**：数值、注册、梯度各用什么查，融合之后省了多少读写（[第八章](#八测试与-benchmark)）。
- **打包与 ABI**：六个文件的全文，照着拼就能 `pip install`；再讲为什么换一个 PyTorch 版本就要重新编译（[第九章](#九打包与-abi)）。

| 章 | 主题 |
|---|---|
| 二 | 先定契约：Schema |
| 三 | 阶段一：Python 实现 |
| 四 | 让 C++ 代码变成算子 |
| 五 | 阶段二：CPU 实现 |
| 六 | 阶段三：CUDA 实现（含读懂 Kernel 所需的 CUDA 概念） |
| 七 | 阶段四：Autograd 与 Meta |
| 八 | 测试与 Benchmark |
| 九 | 打包与 ABI |
| 十 | 本文小结 |
| 十一 | 自测（6 道题） |

Table: 本文的章节安排

没有 GPU 也能跟着做：除第六章外，代码都能在 CPU 上编译运行。没有 CUDA 编程经验的读者也不必另找教程，第六章第 2 节讲清了读懂本文所需的概念。

## 二、先定契约：Schema

### 1. `scale_shift` 的 Schema

**Schema** 是算子的签名：名字、参数、返回值，以及会不会修改输入。它写成一个字符串：

```text title='scale_shift 的 Schema'
myops::scale_shift(Tensor x, float alpha, float beta) -> Tensor
```

| 片段 | 含义 |
|---|---|
| `myops::` | 命名空间：避免与 `aten::` 和其他扩展冲突 |
| `scale_shift` | 算子名 |
| `(Tensor x, float alpha, float beta)` | 参数列表：类型 + 名字 |
| `-> Tensor` | 返回类型 |

Table: Schema 字符串 `myops::scale_shift(Tensor x, float alpha, float beta) -> Tensor` 的四个部分

Python 实现、CPU 实现、CUDA 实现、反向和 Meta 都按这一份签名来写，Dispatcher 也按它检查调用参数。少传一个 `beta`，还没进入任何实现就会报错：

```text title='torch.ops.myops.scale_shift(x, 2.0) 的报错'
RuntimeError: myops::scale_shift() is missing value for argument 'beta'.
Declaration: myops::scale_shift(Tensor x, float alpha, float beta) -> Tensor
```

> [!NOTE] 同名算子的多个签名
> 同一个名字需要多个签名时，用 `名字.overload` 区分，例如 `myops::scale_shift.Tensor(Tensor x, Tensor alpha, Tensor beta) -> Tensor` 和 `myops::scale_shift.Scalar(Tensor x, float alpha, float beta) -> Tensor`。原生算子的 `add.Tensor`、`add.Scalar`、`add.out` 就是这样命名的。本文只有一个签名，不写 overload 名，它在 Python 里叫 `default`。

### 2. 类型怎样对应到 Python 和 C++

Schema 有自己的一套类型名。同一个 `scale_shift`，三处的写法是：

```text title='Schema、Python、C++ 三种签名的对应'
Schema:  myops::scale_shift(Tensor x, float alpha, float beta) -> Tensor
Python:  def scale_shift(x: torch.Tensor, alpha: float, beta: float) -> torch.Tensor
C++:     at::Tensor scale_shift(const at::Tensor& x, double alpha, double beta)
```

最容易写错的是两个数值类型：Schema 的 `float` 是 C++ 的 `double`，Schema 的 `int` 是 C++ 的 `int64_t`。Python 的 `float` 本来就是 64 位，用 C++ 的 `float` 接会丢精度，所以 PyTorch 不允许。其余类型照表对应：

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

写错时在两个时机报错：

- C++ 参数用了不支持的类型（如 `float`、`int`），编译期就失败。
- 类型本身合法，但与 Schema 对不上（如 Schema 写 `int`、C++ 写 `double`），加载扩展时报错。

### 3. 默认值与只能用关键字传的参数

```text title='带默认值与 keyword-only 参数的 Schema'
myops::scale_shift(Tensor x, float alpha=1.0, *, float beta=0.0) -> Tensor
```

有默认值的参数可以不传。`*` 之后的参数只能写成 `beta=1.0`，不能按位置传，与 Python 的语法一致。

### 4. 会修改输入时必须声明

`scale_shift` 返回一个新 Tensor，不动 `x`。如果写一个直接改 `x` 的版本，Schema 要这样写（按惯例，算子名以下划线结尾）：

```text title='in-place 版本的 Schema：Tensor(a!) 标注'
myops::scale_shift_(Tensor(a!) x, float alpha, float beta) -> Tensor(a!)
```

`(a!)` 表示：参数 `x` 属于 alias 集合 `a`，而且会被修改（`!`）；返回值也标着 `a!`，说明它与 `x` 是同一块存储。

**修改了输入却不声明，是自定义算子里最危险的错误之一**：调用时不报错，结果却可能是错的。Autograd 靠这条信息检查反向要用的值有没有被改过，编译器靠它判断哪些计算可以调换顺序、哪些内存可以复用（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)）。Schema 说没改，它们就按没改处理。

## 三、阶段一：Python 实现

### 1. `custom_op` 做了三件事

定义一个算子有三件事要做：写 Schema、写实现、把实现注册到某个 DispatchKey。总览里的 `custom_op` 把它们压在一个装饰器里。用 `torch.library.Library` 分开写，每一步就都看得见：

```python title='分三步写：define、实现、impl'
import torch

# !ref lib-def +1
lib = torch.library.Library("myops", "DEF")
lib.define("scale_shift(Tensor x, float alpha, float beta) -> Tensor")

# !ref lib-fn +1
def scale_shift(x, alpha, beta):
    return alpha * x + beta

# !ref lib-impl
lib.impl("scale_shift", scale_shift, "CompositeExplicitAutograd")
```

1. [定义](#lib-def)：在 Operator Table 里新建 `myops::scale_shift` 这一行。`"DEF"` 表示由这个对象定义命名空间 `myops`，同一进程里一个命名空间只能 `DEF` 一次。`custom_op` 从函数的类型注解推导出同样的 Schema，`mutates_args=()` 表示不修改任何参数；如果改了 `x`，要写 `mutates_args=("x",)`。
2. [实现](#lib-fn)：一个普通的 Python 函数。
3. [注册](#lib-impl)：把函数填进格子。`CompositeExplicitAutograd` 是一个别名 Key，填一次，CPU、CUDA 等所有后端的格子都指向这个函数。

> [!NOTE] custom_op 多做的两件事
> `custom_op` 还会给 Autograd 和 Meta 两个格子各放一个占位函数。没有补上反向或 Fake 实现就用到它们时，直接报错，报错里写着要调用 `register_autograd` 或 `register_fake`。用 `Library` 或 C++ 定义的算子没有占位，表现不同，第七章第 1 节会看到。
>
> `custom_op` 也支持按设备换实现：`@scale_shift.register_kernel("cuda")` 装饰的函数只填 CUDA 格子。

### 2. 与普通 Python 函数的区别

写一个普通函数 `def plain(x, alpha, beta): return alpha * x + beta`，数值完全一样。区别在于 PyTorch 看到的是什么。用一个 `TorchDispatchMode` 把 Dispatcher 收到的算子名打印出来：

```python title='打印 Dispatcher 收到了哪些算子'
from torch.utils._python_dispatch import TorchDispatchMode

class Trace(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        print(func)
        return func(*args, **(kwargs or {}))

with Trace():
    plain(x, 2.0, 1.0)                        # 普通函数
with Trace():
    torch.ops.myops.scale_shift(x, 2.0, 1.0)  # 算子
```

| 调用 | 打印出来的算子 |
|---|---|
| `plain(x, 2.0, 1.0)` | `aten.mul.Tensor`<br/>`aten.add.Tensor` |
| `torch.ops.myops.scale_shift(x, 2.0, 1.0)` | `myops.scale_shift.default` |

Table: 同样的计算，PyTorch 看到两个算子还是一个算子

普通函数对 PyTorch 是透明的，只看得见里面的 `mul` 和 `add`；注册之后它是一个整体。由此有三点不同：

- **能整体替换实现**：把两次遍历合成一次的 C++ / CUDA 实现，可以直接填进 CPU、CUDA 格子，调用处不改。
- **能整体定义反向**：不必沿着 `mul`、`add` 逐个求导。
- **`torch.compile` 把它当成图里的一个节点**，不进到内部，所以需要一份 Meta / Fake 实现告诉它输出长什么样。

### 3. 实现该注册到哪个 DispatchKey

上面用了 `CompositeExplicitAutograd`，后面几章会用到 `CPU`、`CUDA`、`Autograd` 和 `Meta`。常用的六个是：

| DispatchKey | 含义 | 什么时候注册到它 |
|---|---|---|
| `CPU` | CPU Tensor 的实现 | 有 CPU 实现时 |
| `CUDA` | CUDA Tensor 的实现 | 有 CUDA 实现时 |
| `Meta` | 只推断输出元数据 | 需要支持 Meta Tensor、`torch.compile` 时 |
| `Autograd` | 反向规则 | 需要自定义 backward 时 |
| `CompositeExplicitAutograd` | 用其他算子组合实现，对所有后端有效，但**不**自动提供 Autograd | 实现是纯算子组合，反向另外注册 |
| `CompositeImplicitAutograd` | 用其他**可导**算子组合实现，Autograd 自动通过子算子获得 | 实现是纯算子组合，且不需要自定义反向 |

Table: 自定义算子常用的 DispatchKey

选错 Key 时，症状各不相同：

- 只注册 `CPU`：传 CUDA Tensor 时报 `NotImplementedError`。
- 用 `Library.impl` 只注册 `CompositeExplicitAutograd`：能算，`backward()` 也不报错，只给一条 UserWarning。实现由可导算子组成时，梯度会沿子算子传回去；实现直接读写内存时，`x.grad` 是 `None`。
- 注册了 `CompositeImplicitAutograd`，又手写了 Autograd：手写的反向不会被调用，用的仍是子算子的反向。

阶段一到这里结束，得到了固定下来的 Schema，和一份可以拿来对答案的结果 `[[3, 5, 7], [9, 11, 13]]`。

## 四、让 C++ 代码变成算子

### 1. 从源码到 Operator Table 里的一行

C++ 扩展是一个**共享库**（Linux 下的 `.so`，macOS 下 Python 扩展也叫 `.so`，Windows 下的 `.pyd`）。它用 PyTorch 的头文件编译，链接 PyTorch 的 C++ 库。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：C++ 扩展的构建期与运行期：源码编成 .so，加载时执行静态初始化，把算子登记进 Operator Table
flowchart TB
    subgraph BUILD["构建期"]
        direction TB
        SRC["<b>源码</b><br/>• scale_shift.cpp<br/>• scale_shift_cuda.cu"] -->|"g++ / nvcc 编译"| OBJ["目标文件 .o"]
        OBJ -->|"链接 libtorch、libc10"| SO["共享库 .so"]
    end
    subgraph RUN["运行期"]
        direction TB
        LOAD["<b>加载 .so</b><br/>import 或 torch.ops.load_library"] --> INIT["执行静态初始化"]
        INIT --> DEF["<b>TORCH_LIBRARY(myops, m)</b><br/>m.def(...)"]
        INIT --> IMPL["<b>TORCH_LIBRARY_IMPL(myops, CPU, m)</b><br/>m.impl(...)"]
        DEF -->|"新增一行"| OT[("Operator Table")]
        IMPL -->|"填入 CPU 格子"| OT
        OT --> USE["torch.ops.myops.scale_shift 可用"]
    end
    BUILD --> RUN
```

关键在「静态初始化」这一步。C++ 允许在函数外面定义对象，这种对象在库被加载时就构造。`TORCH_LIBRARY` 宏展开后正是一个这样的对象，它的构造函数里执行你写的花括号代码块。所以 `import` 一个扩展之后，没有调用任何函数，算子就出现在 `torch.ops` 里了。宏逐层展开的样子见[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)的「`TORCH_LIBRARY` 展开成什么」一章。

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
> 表：JNI 与 PyTorch 扩展的环节对应
>
> 对不上的有两处。第一，这里没有一个由框架调用的固定入口函数，注册代码是动态链接器加载 `.so` 时运行的；一个库里可以有很多个这样的静态对象，不同源文件之间的先后没有保证，注册代码不能依赖顺序。第二，JNI 把 native 方法绑定到一个 C 函数，调用就是直接进入它；这里注册的是“某个算子在某个 DispatchKey 下的实现”，调用要先经过 Dispatcher 查表。

### 2. 最小骨架：一个文件，三段代码

新建目录 `csrc/`，写下 `scale_shift.cpp`。实现先用 PyTorch 的 C++ 运算符占位，下一章再换：

```cpp title='csrc/scale_shift.cpp 的骨架'
#include <ATen/ATen.h>
#include <torch/extension.h>
#include <torch/library.h>

// !ref sk-impl +2
at::Tensor scale_shift_cpu(const at::Tensor& x, double alpha, double beta) {
  return alpha * x + beta;
}

// !ref sk-def +2
TORCH_LIBRARY(myops, m) {
  m.def("scale_shift(Tensor x, float alpha, float beta) -> Tensor");
}

// !ref sk-reg +2
TORCH_LIBRARY_IMPL(myops, CPU, m) {
  m.impl("scale_shift", scale_shift_cpu);
}

// !ref sk-mod
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
```

前三段就是上一章的三件事，换成 C++ 来写：

- [实现](#sk-impl)：签名按第二章的类型表写，`float` 对应 `double`。
- [定义](#sk-def)：`TORCH_LIBRARY` 对应 `Library("myops", "DEF")`。一个命名空间在整个进程里只能出现一次。
- [注册](#sk-reg)：`TORCH_LIBRARY_IMPL` 的第二个参数是 DispatchKey，这里填 CPU 格子。可以写多次，每个 Key 一份，第六章的 CUDA 实现就再写一份。
- [模块入口](#sk-mod)：一个空的 Python 模块。Python 的 `import` 要求 `.so` 里有模块初始化函数，这一行就是用来生成它的。`TORCH_EXTENSION_NAME` 由构建工具填成模块名。

命名空间已经在别处定义过、只想再加几个算子时，用第三个宏 `TORCH_LIBRARY_FRAGMENT(myops, m)` 代替 `TORCH_LIBRARY`。

> [!NOTE] c10、at、torch 三个命名空间
> 读扩展代码时会反复遇到这三个前缀：
>
> | 命名空间 | 内容 | 本文用到的 |
> |---|---|---|
> | `c10` | 最底层的基础设施：设备、标量类型、Dispatcher、CUDA stream 的封装 | `c10::cuda::CUDAGuard`、`C10_CUDA_KERNEL_LAUNCH_CHECK` |
> | `at`（ATen） | Tensor 类型和算子 | `at::Tensor`、`at::empty_like`、`at::TensorIterator`、`AT_DISPATCH_*` |
> | `torch` | 高层 API：Autograd、注册宏 | `TORCH_LIBRARY`、`torch::autograd::Function`、`TORCH_CHECK` |
>
> 表：c10、at、torch 三个命名空间的分工
>
> 头文件在已安装的 `torch` 包的 `include/` 下，库文件（`libc10.so`、`libtorch_cpu.so`、`libtorch_cuda.so`、`libtorch_python.so`）在 `lib/` 下。

### 3. 编译、加载、调用：`cpp_extension.load`

开发时用 `torch.utils.cpp_extension.load` 最方便：给它源文件，它负责编译、链接、加载。它用 ninja 驱动编译器，先执行 `pip install ninja`，否则报 `Ninja is required to load C++ extensions`。

```python title='dev.py：编译骨架并调用'
import torch
from torch.utils.cpp_extension import load

load(name="myops_dev", sources=["csrc/scale_shift.cpp"])

x = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
print(torch.ops.myops.scale_shift(x, 2.0, 1.0))
# tensor([[ 3.,  5.,  7.],
#         [ 9., 11., 13.]])
```

第一次要编译，之后源码没改就直接用缓存目录里的产物。这一步跑通，说明编译环境没有问题，后面只需要换实现函数。

**每次改完 C++ 都要重开 Python 进程**。`myops` 在一个进程里只能定义一次：阶段一用 `custom_op` 定义过、或者已经 `load` 过一次，再 `load` 都会撞上「Only a single TORCH_LIBRARY」。在 macOS 上，这个错误让整个 Python 进程直接终止，`try` / `except` 接不住，因为异常是在加载库的过程中抛出的。

> [!NOTE] verbose=True 打印出来的是什么
> 给 `load` 加上 `verbose=True`，会看到完整的编译命令，主要是这几类参数：
>
> | 参数 | 作用 |
> |---|---|
> | `-I…/torch/include`、`-I…/torch/include/torch/csrc/api/include` | PyTorch 的头文件 |
> | `-L…/torch/lib`、`-lc10 -ltorch_cpu -ltorch -ltorch_python` | PyTorch 的库；CUDA 扩展还有 `-lc10_cuda -ltorch_cuda -lcudart` |
> | `-std=c++20` | PyTorch v2.16.0 的头文件要求 C++20 |
> | `-DTORCH_EXTENSION_NAME=myops_dev` | 骨架最后一行用到的模块名 |
> | `-gencode arch=compute_80,code=sm_80` | 只在编译 `.cu` 时出现，指定目标 GPU 架构 |
>
> 表：编译命令里的主要参数
>
> 这些路径和标志都是从当前安装的 `torch` 里读出来的，不要自己手写。

> [!NOTE] 源文件里没有 PYBIND11_MODULE 时
> `load` 默认把产物当成 Python 模块 `import`，没有模块入口就报 `dynamic module does not define module export function`。这时加上 `is_python_module=False`，它改用 `torch.ops.load_library` 的方式，只把 `.so` 加载进来，静态初始化照样执行，算子照样注册。

### 4. 为什么不直接用 pybind11 暴露函数

pybind11 是把 C++ 函数暴露给 Python 的通用工具，写起来更短：

```cpp title='pybind11：把 C++ 函数绑成普通 Python 函数'
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("scale_shift", &scale_shift_cpu, "alpha * x + beta");
}
```

它与 `TORCH_LIBRARY` 留下的东西不一样：

![pybind11 与 TORCH_LIBRARY 各留下什么：一个函数指针，或 Operator Table 里的一行](/img/in-post/extending-pytorch-cpp-extensions-and-custom-operators-pybind-vs-library.svg)

pybind11 只生成一个 Python 函数对象，调用时转换参数，直接进入 C++ 函数。Dispatcher 不知道它的存在，后果是：

| | pybind11 | `TORCH_LIBRARY` |
|---|---|---|
| Python 侧的名字 | `mod.scale_shift` | `torch.ops.myops.scale_shift` |
| 是否经过 Dispatcher | 否 | 是 |
| CPU / CUDA 分别实现 | 函数内自己写 `if` | 各填一个格子 |
| 反向 | 函数直接读写内存时，输出的 `requires_grad` 是 `False`，梯度到这里就断，也没有警告；要在 Python 里用 `autograd.Function` 包一层 | 注册到 Autograd 格子 |
| `torch.compile` 如何看它 | 看不进去的 Python 调用，图在这里断开 | 图里的一个节点，需要 Fake 实现 |
| Profiler 中的表现 | 看不到算子名 | 显示为 `myops::scale_shift` |
| 适合 | 工具函数、配置接口 | **要成为算子的函数** |

Table: pybind11 与 TORCH_LIBRARY 暴露方式的差别

两者可以放在同一个扩展里。pybind11 的更多用法和取舍见[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)。

> [!NOTE] Java 经验参照：JNI 式直调与 SPI 式注册
> `PYBIND11_MODULE` 这条路接近 JNI：把一个 C++ 函数暴露出去，调用方直接进入它，是一次函数调用。`TORCH_LIBRARY` 这条路更接近给框架的 SPI 提供实现：你交出的是某个契约（Schema）在某个 Key 下的实现，何时调用由框架决定。与 `ServiceLoader` 不同的是，这里没有配置文件和接口类型，注册由加载 `.so` 时的静态初始化完成；选哪个实现也不是启动时定一次，而是每次调用按输入 Tensor 的 DispatchKeySet 查表。

### 5. 常见编译与加载错误速查

| 现象 | 常见原因 | 处理 |
|---|---|---|
| `fatal error: torch/library.h: No such file` | 没有通过 `cpp_extension` 构建，头文件路径缺失 | 用 `load` / `CppExtension`，不要手写编译命令 |
| `undefined symbol: _ZN3c10...` | 编译时的 PyTorch 版本与运行时不同，或扩展、它依赖的 C++ 库把 `_GLIBCXX_USE_CXX11_ABI` 设成了 0 | 针对当前 PyTorch 重新编译；去掉 `_GLIBCXX_USE_CXX11_ABI=0`，官方包固定按 1 编译 |
| `nvcc fatal: Unsupported gpu architecture` | CUDA Toolkit 版本与 GPU 架构或 PyTorch 期望不匹配 | 对齐 CUDA 版本；设置 `TORCH_CUDA_ARCH_LIST` |
| `no kernel image is available for execution` | 编译时没有包含目标 GPU 的 compute capability | 设置 `TORCH_CUDA_ARCH_LIST="8.0;9.0"` 重新编译 |
| `RuntimeError: Only a single TORCH_LIBRARY can be used to register the namespace myops ...` | 同一命名空间在一个进程里定义了两次：两处 `TORCH_LIBRARY`、加载了两个构建，或先用 `custom_op` / `Library("DEF")` 定义过 | 重开 Python 进程；第二处定义改用 `TORCH_LIBRARY_FRAGMENT` |
| 编译失败：`You tried to register a kernel with an unsupported input type: float. Please use double instead` | C++ 参数写了 `float`（应为 `double`）或 `int`（应为 `int64_t`） | 按第二章的类型表修正 |
| 加载失败：`Inferred operator schema for a C++ kernel function doesn't match the expected function schema` | C++ 类型合法，但与 Schema 不一致，如 Schema 写 `int`、C++ 写 `double` | 看报错里的 `reason:` 一行，改 Schema 或改签名 |
| `import` 成功但 `torch.ops.myops` 没有属性 | 用了 pybind11 而不是 `TORCH_LIBRARY` | 检查是否写了 `m.def` Schema |

Table: 常见编译与加载错误速查

判断问题在哪一层：**编译期错误看头文件和类型；链接期错误看库版本；加载期错误看注册；运行期 `NotImplementedError` 看哪个格子是空的。**


## 五、阶段二：CPU 实现

骨架里的 `return alpha * x + beta` 会产生一个中间结果：先算 `alpha * x` 写进一块新内存，再读出来加 `beta`。这一章换成只遍历一次的实现。改的只有 `scale_shift_cpu` 这个函数，注册代码不动。

### 1. 函数拿到的 `at::Tensor`

```cpp title='C++ 实现函数的签名'
at::Tensor scale_shift_cpu(const at::Tensor& x, double alpha, double beta);
```

`at::Tensor` 是一个引用句柄，拷贝它不会拷贝数据。[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)里讲的元数据，在这里都有对应的 C++ 方法：`x.sizes()`、`x.strides()`、`x.dtype()`、`x.device()`、`x.is_contiguous()`。

> [!NOTE] Java 经验参照：native 函数拿到的参数
> JNI 的 native 函数拿到的是 `JNIEnv*` 和 `jobject` / `jfloatArray` 这类不透明句柄，读字段、取数组内容都要回调 `JNIEnv` 的函数。这里的实现函数没有环境指针：Dispatcher 按 Schema 把 Python 参数转换成 `at::Tensor`、`double`、`int64_t` 之后才调用它，`at::Tensor` 自带 shape、stride、dtype、device，数据指针直接可取。代价是签名必须与 Schema 的类型表逐个对应，没有 `jobject` 那样的通用兜底类型。

### 2. 第一件事：检查输入

在 C++ 里，错误的输入不会像 Python 那样抛出友好的异常，可能直接越界访问。所以实现的第一段永远是检查：

```cpp title='实现的第一段：TORCH_CHECK 检查 device 与 dtype'
TORCH_CHECK(x.device().is_cpu(), "scale_shift_cpu: expected CPU tensor, got ", x.device());
TORCH_CHECK(x.is_floating_point(), "scale_shift_cpu: expected floating dtype, got ", x.dtype());
```

`TORCH_CHECK(condition, msg...)` 失败时抛出 C++ 异常，Python 侧收到 `RuntimeError`。传一个整数 Tensor `torch.tensor([1, 2, 3])` 进去：

```text title='整数输入的报错'
RuntimeError: scale_shift_cpu: expected floating dtype, got long long
```

> [!NOTE] Java 经验参照：native 代码里的越界
> Java 数组越界抛 `ArrayIndexOutOfBoundsException`，可以 `catch`；JNI 的 native 代码越界则可能让整个 JVM 进程崩溃，只留下 `hs_err` 文件。C++ 扩展与后者相同：越界是段错误或静默写坏别的内存，Python 的 `try / except` 接不住。能变成 Python 异常的只有 C++ 里主动抛出的异常，所以检查要写在访问内存之前。

### 3. 处理 stride：内存顺序不等于逻辑顺序

#### 3.1 同样的形状，数据在内存里的位置可以不同

实现要读内存，就得知道第 `(i, j)` 个元素放在哪。二维 Tensor 的位置是 `offset = i × stride[0] + j × stride[1]`。shape 相同、stride 不同，读的位置就不同：

![同一逻辑 shape 的两种 stride 与 storage 下标](/img/in-post/pytorch-cpp-extension-stride-layout.svg)

- `s0..s5` 是同一块内存里的六个位置。
- A 是连续的 `(2,3)` Tensor，`stride=(3,1)`。按 `s0..s5` 顺序读，正好是一行接一行。
- B 是某个 `(3,2)` Tensor 转置得到的，也是 `(2,3)`，但 `stride=(1,2)`。它的第 0 行是 `s0 s2 s4`，第 1 行是 `s1 s3 s5`。

转置只改 stride，不搬数据，所以用户很容易就传进来一个不连续的 Tensor。

#### 3.2 忽略 stride 会算出什么

最直接的写法是拿到数据指针，从头遍历到尾：

```cpp title='错误示范：不看 stride，直接按内存顺序遍历'
auto out = at::empty_like(x, x.options(), at::MemoryFormat::Contiguous);
const float* src = x.data_ptr<float>();
float* dst = out.data_ptr<float>();
for (int64_t i = 0; i < x.numel(); ++i) {
  dst[i] = alpha * src[i] + beta;
}
```

对贯穿全文的 `x`，它给出正确的 `[[3, 5, 7], [9, 11, 13]]`。换成 `x.t()`，四个数落错了位置，而且不报错：

![对 x.t() 按内存顺序遍历与按 stride 取数的结果对照，错位的四个格子标红](/img/in-post/extending-pytorch-cpp-extensions-and-custom-operators-stride-values.svg)

每个数都算对了，错的是放在哪里。只用连续的输入测试，发现不了这个错误。

#### 3.3 两种正确的写法

| 写法 | 怎么做 | 代价 |
|---|---|---|
| A：先 `contiguous()` | `auto x_contig = x.contiguous();`，不连续时按逻辑顺序拷贝到一块新内存，再从头遍历 | 不连续的输入多一次拷贝 |
| B：用 `TensorIterator` | 把输入输出交给它，它按 stride 算地址，实现只写单个元素怎么算 | 地址计算复杂一些，但由 PyTorch 完成 |

Table: 处理不连续输入的两种写法

```cpp title='写法 B：用 TensorIteratorConfig 描述输入输出'
auto iter = at::TensorIteratorConfig().add_output(out).add_input(x).build();
```

`TensorIterator` 还负责广播和多线程切分，是原生逐元素算子最常用的写法（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)）。本章用 B，下一章的 CUDA 实现用 A。自己写算子时先用 A 完全合理：先正确，再优化。

> [!NOTE] data_ptr 的三个注意点
> 1. `data_ptr<T>()` 要求 dtype 与 `T` 一致。对 float64 的 Tensor 调 `data_ptr<float>()`，报 `expected scalar type Float but found Double`。
> 2. 返回的地址已经加上了 `storage_offset`，指向这个 Tensor 的第一个元素。
> 3. 指针只在 Tensor 存活期间有效，不要保存到函数外面。

### 4. 处理 dtype：`AT_DISPATCH`

`x` 是 float32 还是 float64，运行时才知道；C++ 的模板却要在编译期就知道类型。做法是把每种类型的代码都编译出来，运行时选一份：

```cpp title='AT_DISPATCH 宏大致等价于一个 switch'
switch (x.scalar_type()) {
  case at::kFloat:  { using scalar_t = float;  /* 循环体 */ break; }
  case at::kDouble: { using scalar_t = double; /* 循环体 */ break; }
  // ...
  default: /* 报错："scale_shift_cpu" not implemented for ... */
}
```

`AT_DISPATCH_*` 宏替你写这个 `switch`，循环体只写一遍，里面用 `scalar_t` 代表当前类型：

| 宏 | 覆盖的类型 |
|---|---|
| `AT_DISPATCH_FLOATING_TYPES` | `float`、`double` |
| `AT_DISPATCH_FLOATING_TYPES_AND_HALF` | 加上 `half` |
| `AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, ...)` | 加上 `half` 和 `bfloat16` |

Table: 三个常用的 AT_DISPATCH 宏

宏的逐层展开见[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)的「逐层展开 `AT_DISPATCH_FLOATING_TYPES`」一章。

### 5. 完整的 CPU 实现

用下面的代码替换骨架里的 `scale_shift_cpu`，并在文件开头补上两个头文件：

```cpp title='完整的 scale_shift_cpu'
#include <ATen/TensorIterator.h>
#include <ATen/native/cpu/Loops.h>

at::Tensor scale_shift_cpu(const at::Tensor& x, double alpha, double beta) {
  TORCH_CHECK(x.device().is_cpu(), "scale_shift_cpu: expected CPU tensor, got ", x.device());
  TORCH_CHECK(x.is_floating_point(), "scale_shift_cpu: expected floating dtype, got ", x.dtype());

  // !ref cpu-out
  auto out = at::empty_like(x, x.options(), at::MemoryFormat::Contiguous);
  // !ref cpu-iter
  auto iter = at::TensorIteratorConfig().add_output(out).add_input(x).build();

  // !ref cpu-dispatch
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "scale_shift_cpu", [&] {
    // !ref cpu-kernel +2
    at::native::cpu_kernel(iter, [alpha, beta](scalar_t v) -> scalar_t {
      return static_cast<scalar_t>(alpha) * v + static_cast<scalar_t>(beta);
    });
  });
  return out;
}
```

- [分配输出](#cpu-out)：形状、dtype、设备与 `x` 相同，内存固定为连续。默认的 `empty_like(x)` 会沿用输入的 stride，转置的输入就得到转置的输出。CPU、CUDA、Fake 三个实现要给出同样的 stride，所以在这里统一约定为连续。
- [描述遍历](#cpu-iter)：一个输出、一个输入，地址由 `iter` 去算。
- [选类型](#cpu-dispatch)：float32、float64、float16、bfloat16 四种，与 CUDA 实现保持一致。
- [单个元素的计算](#cpu-kernel)：`v` 是 `x` 的一个元素，返回 `alpha * v + beta`。`v = 2` 时返回 5，写到 `out` 的对应位置。一次遍历就算完，没有中间结果。

### 6. 验证：连续与不连续的输入

重开一个进程，运行 `dev.py`，再加上转置的输入：

```python title='连续与不连续的输入都要测'
y = torch.ops.myops.scale_shift(x, 2.0, 1.0)
torch.testing.assert_close(y, 2.0 * x + 1.0)

yt = torch.ops.myops.scale_shift(x.t(), 2.0, 1.0)     # stride 是 (1, 3)
print(yt, yt.stride())
torch.testing.assert_close(yt, 2.0 * x.t() + 1.0)
```

```text title='转置输入的输出：数值正确，stride 是连续的 (2, 1)'
tensor([[ 3.,  9.],
        [ 5., 11.],
        [ 7., 13.]]) (2, 1)
```

这时如果传入 CUDA Tensor，会得到 `NotImplementedError: Could not run 'myops::scale_shift' with arguments from the 'CUDA' backend.`。CUDA 格子还是空的，下一章来填。

## 六、阶段三：CUDA 实现

### 1. CUDA 实现要多做的事

GPU 上的计算由一个 **Kernel** 完成：它是一段在 GPU 上运行的函数，由 CPU 一侧的代码启动，启动这个动作叫 **launch**。所以 CUDA 实现分成两个函数：Kernel 写每个线程算什么；launch 函数填进 CUDA 格子，负责准备和启动。launch 函数比 CPU 实现多做五件事：

1. 切换到输入所在的那张卡；
2. 决定启动多少个线程；
3. 把设备上的指针传给 Kernel；
4. 提交到 PyTorch 当前使用的队列；
5. 检查启动有没有出错。

### 2. 读懂一个 Kernel 需要的几个概念

这一节只讲读懂本章代码、以及[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)分析 GPU 瓶颈时要用到的概念。

#### 2.1 两个地址空间：host 与 device

CPU 及其内存叫 **host**，GPU 及其显存叫 **device**，两边地址空间独立：

- 对 CUDA Tensor，`x.data_ptr()` 返回的是设备地址，在 CPU 代码里读它会崩溃。
- Kernel 里也不能访问主机内存。
- 数据只能靠显式拷贝在两边移动（`.to()`、`.cpu()`，见[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)）。

所以 launch 函数只能把两样东西传给 Kernel：设备指针，和按值传递的标量（`n`、`alpha`、`beta`）。

#### 2.2 谁算哪个元素：grid、block、thread

Kernel 描述的是**一个线程**做什么。启动时用 `<<<blocks, threads>>>` 指定线程数：`threads` 个线程组成一个 **block**，`blocks` 个 block 组成一个 **grid**。所有线程执行同一段代码，靠内建变量知道自己是第几个：

| 内建变量 | 含义 | 取值范围 |
|---|---|---|
| `threadIdx.x` | 线程在 block 内的编号 | `0 .. blockDim.x - 1` |
| `blockIdx.x` | block 在 grid 内的编号 | `0 .. gridDim.x - 1` |
| `blockDim.x` | 每个 block 的线程数 | launch 时给定 |

Table: CUDA Kernel 里区分"是哪个线程"的三个内建变量

让全局编号为 `i` 的线程处理第 `i` 个元素，是最简单的分工：

```text title='线程编号与 block 数的计算'
i      = blockIdx.x * blockDim.x + threadIdx.x
blocks = (n + threads - 1) / threads        整数除法，即 n / threads 向上取整
```

例如 1000 个元素，每个 block 256 个线程：

![n = 1000 时四个 block 里每个线程处理的元素下标，最后 24 个线程没有元素可算](/img/in-post/extending-pytorch-cpp-extensions-and-custom-operators-grid-blocks.svg)

`n` 通常不是 `threads` 的整数倍，最后一个 block 总有多出来的线程，所以 Kernel 里必须有 `if (i < n)`。贯穿全文的 `x` 只有 6 个元素，启动 1 个 block，前 6 个线程干活，另外 250 个直接返回。

`threads` 通常取 128 到 1024 之间、32 的倍数，256 是常见的默认值；为什么是 32 的倍数，见 2.4 节。

#### 2.3 launch 立即返回：stream

launch 只是把 Kernel 放进一条队列就返回，CPU 不等它算完。这条队列叫 **stream**：同一条 stream 里的 Kernel 按提交顺序执行，不同 stream 之间没有先后保证。

PyTorch 的算子都提交到「当前 stream」。自定义 Kernel 必须提交到同一条，否则前后算子的数据就对不上：

![提交到同一条 stream 时按顺序执行，提交到另一条 stream 时可能读到没写完的数据（示意，只表示先后）](/img/in-post/extending-pytorch-cpp-extensions-and-custom-operators-streams.svg)

图里的计算是 `x = a * b`、`out = scale_shift(x)`、`y = out + c`，后一步要用前一步的结果。

#### 2.4 warp 与 SM：为什么要求连续的输入

写出正确的 Kernel，前三节就够了。这一节解释它为什么快、为什么慢。

**warp**：硬件不是逐个线程调度，而是把 block 内每 32 个连续线程编成一个 **warp**，一起执行同一条指令。由此有两个后果：

- **分支发散**：同一个 warp 里的线程走了不同的 `if` 分支，两条分支就要先后各执行一遍。本章的 `if (i < n)` 只在最后一个 block 里起作用，代价可以忽略；按元素的值分支，可能慢好几倍。
- **访存合并**：32 个线程同时读内存时，硬件按 32 B 一个的**扇区**（sector，Volta 及之后）去取。地址连续，取的扇区就少。

![一个 warp 的 32 个线程在三种访问模式下各取多少个扇区](/img/in-post/extending-pytorch-cpp-extensions-and-custom-operators-sectors.svg)

| 访问模式 | 取的扇区数 | 取回的字节 | 用到的字节 | 有效比例 |
|---|---:|---:|---:|---:|
| (a) 连续：`x[idx]` | 4 | 128 | 128 | 100% |
| (b) 隔一个读一个：`x[2*idx]` | 8 | 256 | 128 | 50% |
| (c) 每个线程隔 32 B 以上，如按行读一个转置矩阵的列 | 32 | 1024 | 128 | 1/8 |

Table: 三种访存模式触发的扇区数与有效比例

最差时搬运量是连续访问的 **8 倍**。扇区数是缓存层面的请求账，实际到显存的流量还受 L2 命中、相邻 warp 复用同一扇区的影响。这就是本章的 Kernel 先把输入变连续的原因：多一次拷贝，换来 Kernel 简单、访存合并。

**SM 与 occupancy**：GPU 由几十到上百个 **SM**（Streaming Multiprocessor）组成，每个 block 整体放在一个 SM 上执行，一个 SM 同时驻留多个 block。SM 上驻留的 warp 数与它最多能驻留的 warp 数之比叫 **occupancy**：驻留的 warp 多，某些 warp 等内存时 SM 才能切换到别的 warp，不至于闲着。每个线程用多少寄存器、每个 block 用多少 **shared memory**（block 内线程共享的片上内存，用 `__shared__` 声明），决定了一个 SM 放得下多少 block。本章的 Kernel 不用 shared memory，寄存器也很少，occupancy 不是问题；求和、矩阵乘这类需要线程协作的 Kernel 才会受它限制。

从快到慢，GPU 上的存储依次是：寄存器、shared memory、L2、显存。

### 3. Kernel

新建 `csrc/scale_shift_cuda.cu`，先写 Kernel：

```cpp title='csrc/scale_shift_cuda.cu（前半）：Kernel'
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

- `__global__` 标记这是一个 Kernel。
- 函数体就是 2.2 节的分工：算出自己的编号 `i`，处理第 `i` 个元素。`i = 1` 的线程读到 `x[1] = 2`，写下 `out[1] = 2 * 2 + 1 = 5`。
- 它把输入当成连续的一维数组。输入是不是连续，由 launch 函数保证。
- `__restrict__` 向编译器承诺两个指针指向的内存不重叠，允许它更大胆地优化读写。

### 4. launch 函数

```cpp title='csrc/scale_shift_cuda.cu（后半）：launch 函数与注册'
at::Tensor scale_shift_cuda(const at::Tensor& x, double alpha, double beta) {
  TORCH_CHECK(x.is_cuda(), "scale_shift_cuda: expected CUDA tensor, got ", x.device());
  TORCH_CHECK(x.is_floating_point(), "scale_shift_cuda: expected floating dtype, got ", x.dtype());

  // !ref cu-guard
  const c10::cuda::CUDAGuard guard(x.device());
  // !ref cu-contig +1
  auto x_contig = x.contiguous();
  auto out = at::empty_like(x_contig, x_contig.options(), at::MemoryFormat::Contiguous);
  const int64_t n = x_contig.numel();
  // !ref cu-empty
  if (n == 0) return out;

  // !ref cu-blocks +1
  const int threads = 256;
  const int blocks = static_cast<int>((n + threads - 1) / threads);
  // !ref cu-stream
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "scale_shift_cuda", [&] {
    // !ref cu-launch
    scale_shift_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        x_contig.data_ptr<scalar_t>(),
        out.data_ptr<scalar_t>(),
        n,
        static_cast<scalar_t>(alpha),
        static_cast<scalar_t>(beta));
  });
  // !ref cu-check
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

TORCH_LIBRARY_IMPL(myops, CUDA, m) {
  m.impl("scale_shift", scale_shift_cuda);
}
```

- [`CUDAGuard`](#cu-guard)：切换到 `x` 所在的卡，函数返回时自动切回。多卡时不切换，内存和 Kernel 可能落在别的卡上。
- [`contiguous()`](#cu-contig)：不连续时先拷贝，满足 Kernel 的假设。输出也是连续的，与 CPU 实现是同一个约定。
- [空 Tensor](#cu-empty) 是合法输入，但 `blocks` 会是 0，launch 会报错，所以提前返回。
- [线程数](#cu-blocks)按 2.2 节的公式算。
- [`getCurrentCUDAStream()`](#cu-stream) 取 PyTorch 的当前 stream，原因见 2.3 节。
- [`<<<blocks, threads, 0, stream>>>`](#cu-launch) 启动 Kernel。第三项是 shared memory 的字节数，这里不用。
- [`C10_CUDA_KERNEL_LAUNCH_CHECK()`](#cu-check) 只检查启动这个动作有没有出错，不等 Kernel 算完。

> [!NOTE] 真实项目优先用 gpu_kernel
> 手写是为了看清结构。PyTorch 的 `at::native::gpu_kernel`（`ATen/native/cuda/Loops.cuh`）是 `TensorIterator` 的 CUDA 版，线程数、stride 处理都封装好了，逐元素算子应优先用它。求和、softmax 需要 block 内的线程用 shared memory 协作，矩阵乘要把矩阵分块装进 shared memory 复用，这些形态才需要自己写。

### 5. 异步语义

launch 函数返回时，Kernel 可能还没开始执行。对写算子的人有两个影响：

- **不能用 CPU 计时器直接量**：launch 函数返回得很快，量到的不是计算时间（[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)讲怎样测）。
- **错误报得晚**：Kernel 里越界，要到之后某次同步（`.cpu()`、`.item()`、`torch.cuda.synchronize()`）才报出来，报错位置与出错的 Kernel 无关。调试时设环境变量 `CUDA_LAUNCH_BLOCKING=1`，让每次 launch 都等 Kernel 做完，错误就在原地暴露。

> [!NOTE] Java 经验参照：native 调用何时算完成
> JNI 调用是同步的：native 方法返回时，它的工作已经做完，出错也在这一次调用里表现出来。CUDA 算子的 launch 函数返回时只是把 Kernel 排进了 stream，更接近向单线程的 `ExecutorService` 提交任务：同一 stream 上先提交的先执行，所以后续算子可以直接拿 `out` 当输入。差别在于这里不返回 `Future`，没有可以 `get()` 的对象；等待发生在把数据读回 CPU 或显式 `synchronize()` 时，Kernel 的运行时错误也在那时才报出来。

### 6. 编译并验证

```python title='同时编译 .cpp 与 .cu（需要 NVIDIA GPU 和 CUDA Toolkit）'
load(name="myops_dev", sources=["csrc/scale_shift.cpp", "csrc/scale_shift_cuda.cu"])

for t in (x, x.t()):
    out = torch.ops.myops.scale_shift(t.cuda(), 2.0, 1.0)
    torch.testing.assert_close(out.cpu(), torch.ops.myops.scale_shift(t, 2.0, 1.0))
```

`.cu` 文件自动交给 nvcc 编译。它里面只有 `TORCH_LIBRARY_IMPL`，没有 `TORCH_LIBRARY`，因为 Schema 已经在 `.cpp` 里定义过。

现在这一行有了 CPU 和 CUDA 两个格子。同一个 Python 调用，输入在哪个设备，就走哪个实现。

## 七、阶段四：Autograd 与 Meta

### 1. 现在还缺什么

数值已经能算了。用同一组输入试一下求导：

```python title='对 C++ 实现求导：不报错，但 x.grad 是 None'
x = torch.tensor([[1., 2., 3.], [4., 5., 6.]], requires_grad=True)
y = torch.ops.myops.scale_shift(x, 2.0, 1.0)
loss = (y * y).sum() / 2
loss.backward()
print(x.grad)           # None
```

```text title='没注册反向时的 UserWarning（节选）'
UserWarning: myops::scale_shift: an autograd kernel was not registered to the Autograd key(s)
but we are trying to backprop through it. This may lead to silently incorrect behavior.
```

`backward()` 正常返回，只给了一条警告。训练脚本会照常跑完，只是 `x` 和它上游的参数得不到这条路径上的梯度，**悄悄地不更新**。这比报错更难发现。

Meta 也是空的。传一个 Meta Tensor（只有形状、没有数据），或者在 `torch.compile` 里使用这个算子，PyTorch 都不知道输出长什么样：

```text title='对 Meta Tensor 调用时的报错（节选）'
NotImplementedError: myops::scale_shift: attempted to run this operator with Meta tensors,
but there was no fake impl or Meta kernel registered.
```

这两格可以用 C++ 写，也可以用 Python 写。它们不参与大量计算，用 Python 更方便，所以常见的组合是：**Schema 和计算用 C++，反向和 Fake 用 Python**，它们填的是同一行。

### 2. 注册反向

#### 2.1 反向要算什么

`y = alpha * x + beta` 对 `x` 的导数是 `alpha`。反向时，Autograd 把损失对 `y` 的梯度 `grad_out` 交给算子，算子要返回损失对 `x` 的梯度：

```text title='scale_shift 的反向公式'
grad_x = grad_out * alpha
```

前向结束后 `alpha` 就不在了，所以前向时要把它存下来。存放的地方是一个 `ctx` 对象，每次调用各有一个。这与[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)里的 `autograd.Function` 是同一套约定。

#### 2.2 两个函数，一次注册

```python title='反向的两个函数与注册'
# !ref ag-setup
def _setup_context(ctx, inputs, output):
    x, alpha, beta = inputs
    # !ref ag-save
    ctx.alpha = alpha

# !ref ag-backward
def _backward(ctx, grad_out):
    # !ref ag-return
    return grad_out * ctx.alpha, None, None

# !ref ag-register
torch.library.register_autograd("myops::scale_shift", _backward, setup_context=_setup_context)
```

- [`_setup_context`](#ag-setup) 在**前向**时运行，算子每被调用一次，它跟着运行一次。`inputs` 是这次调用的全部实参，`output` 是算出的结果。
- [`ctx.alpha = alpha`](#ag-save)：标量直接挂成 `ctx` 的属性；要存的如果是 Tensor，改用 `ctx.save_for_backward(x)`。
- [`_backward`](#ag-backward) 在**反向**时运行，拿到的 `ctx` 就是前向时存过东西的那个对象。
- [返回值](#ag-return)按 Schema 的参数顺序 `(x, alpha, beta)` 一个参数一项。`alpha`、`beta` 是 `float`，没有梯度，填 `None`。
- [`register_autograd`](#ag-register) 把这两个函数填进 `myops::scale_shift` 的 Autograd 格子，对所有调用生效。

#### 2.3 代入数值

重新运行本章第 1 节的代码。损失取 `loss = Σ y² / 2`，它对 `y` 的梯度正好是 `y` 自己：

![同一组数的前向与反向：x 里的 2 变成 y 里的 5，再变成 x.grad 里的 10](/img/in-post/extending-pytorch-cpp-extensions-and-custom-operators-backward-values.svg)

```text title='loss 与 x.grad'
tensor(227., grad_fn=<DivBackward0>)
tensor([[ 6., 10., 14.],
        [18., 22., 26.]])
```

`loss = (9 + 25 + 49 + 81 + 121 + 169) / 2 = 227`。`x.grad` 的每个数都是 `y` 的对应位置乘 2。

### 3. 用 C++ 注册反向（纯 C++ 部署时用）

算子要在没有 Python 的 C++ 程序里训练或求导时，反向也得用 C++ 写。它填的是同一个 Autograd 格子，与上一节**二选一，不要同时注册**。只在 Python 里用的话，这一节可以跳过。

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

**说明**：

- [`scale_shift_op()`](#cpp-ag-handle)：`TORCH_LIBRARY` 不会为自定义算子生成 `torch::ops::myops::scale_shift` 这样的 C++ 函数，那是 Codegen 只给原生算子做的事。所以按名字从 Operator Table 里取出这个算子的句柄，`.typed<...>()` 给句柄加上 C++ 签名，之后才能用普通参数调用它。`static` 保证只查一次。
- [`ScaleShiftFunction`](#cpp-ag-class) 继承 `torch::autograd::Function`，按约定提供两个静态函数 `forward` 和 `backward`。
- [`ctx->saved_data`](#cpp-ag-save) 是一个按名字存取的表，这一行相当于 Python 侧的 `ctx.alpha = alpha`。
- [`AutoDispatchBelowADInplaceOrView`](#cpp-ag-guard)：在它的作用域内，当前线程的分发排除 Autograd 和 ADInplaceOrView 两类 Key。
- [`scale_shift_op().call(...)`](#cpp-ag-call) 再次调用同一个算子。上一行已经排除了 Autograd，这次分发落到 CPU / CUDA 的实现，不会回到本函数。
- [`backward`](#cpp-ag-backward) 取回 `alpha`，`grads[0]` 是损失对输出的梯度。返回的列表按 `forward` 的参数顺序一个参数一项，`alpha`、`beta` 没有梯度，填空的 `at::Tensor()`。
- [`ScaleShiftFunction::apply`](#cpp-ag-apply)：注册到 Autograd 格子的函数只做这一件事。`apply` 先调 `forward`，再给结果挂上指向 `backward` 的 `grad_fn`。
- [`TORCH_LIBRARY_IMPL(myops, Autograd, m)`](#cpp-ag-impl) 把 `scale_shift_autograd` 填进 `myops::scale_shift` 的 Autograd 格子。

`forward` 里那次调用让同一个算子被 Dispatcher 分发了两次，第二次排除了 Autograd。以 CUDA 输入为例：

![Autograd 包装再入 Dispatcher 与 CUDA 异步提交的时间顺序](/img/in-post/pytorch-cpp-extension-autograd-redispatch.svg)

- **① ②**：第一次查表命中 Autograd 格子 `scale_shift_autograd`。它把 `alpha` 存进 `ctx`，在当前线程排除 Autograd，再调用同一个算子。
- **③ ④**：第二次查表命中 CUDA 格子 `scale_shift_cuda`，把 Kernel 提交到当前 stream 就返回，不等 GPU。
- **⑤**：`apply` 给 `out` 挂上指向 `backward` 的 `grad_fn`，返回给 Python。

不排除 Autograd，第二次查表又会回到 `scale_shift_autograd`，无限递归。Python 侧的 `register_autograd` 生成的包装做的是同样的事。

### 4. 注册 Fake 实现

#### 4.1 只推形状，不算数

```python title='register_fake：只描述输出的元数据'
def _fake(x, alpha, beta):
    return torch.empty_like(x, memory_format=torch.contiguous_format)

torch.library.register_fake("myops::scale_shift", _fake)
```

`_fake` 的输入是没有数据的 Tensor，返回的也是，所以函数里不能读数值。把贯穿全文的 `x` 换成同样形状的 Meta Tensor：

```python title='Meta Tensor 上的调用：有形状，没有数据'
m = torch.empty(2, 3, device="meta")
o = torch.ops.myops.scale_shift(m, 2.0, 1.0)
print(o, o.stride())
# tensor(..., device='meta', size=(2, 3)) (3, 1)
```

算子叫 Meta，函数却叫 Fake，区别在谁来调用：

- **Meta Tensor**：设备就是 `meta`，走 Meta 格子。
- **FakeTensor**：`torch.compile` 追踪时使用，同样没有数据，但记着自己本来在 `cpu` 还是 `cuda`。

`register_fake` 注册一次，两边都用它。C++ 侧的等价做法，是给 `Meta` Key 注册一个只调用 `at::empty_like` 的函数。

#### 4.2 stride 也要和真实输出一致

`memory_format=torch.contiguous_format` 不能省。Fake 实现描述的元数据里包括 stride，而真实实现的输出总是连续的。对 `x.t()`：

![对 x.t() 的真实输出与两种 Fake 写法的元数据对照：默认的 empty_like 报出了错误的 stride](/img/in-post/extending-pytorch-cpp-extensions-and-custom-operators-fake-stride.svg)

默认的 `empty_like(x)` 沿用输入的 stride，编译器就会以为输出是转置过的，后面的布局判断都建立在错误的前提上。

> [!NOTE] Java 经验参照：编译器怎样对待 native 实现
> HotSpot 的 JIT 也看不进普通 JNI native 方法的内部，把它当作一次不透明调用；调用方照样能被编译，因为方法签名已经给出了返回值的静态类型。`torch.compile` 同样看不进 Kernel，但它追踪时需要的是输出的 shape、dtype、device、stride，这些不在 Schema 里（Schema 只写了 `-> Tensor`），要由 Fake 实现算出来。没有 Fake 实现，编译器就无法把这个算子放进它捕获的图里。

### 5. 填完之后：从源码到一次调用

| 格子 | 实现 | 写在哪里 | 哪个阶段 |
|---|---|---|---|
| Schema | `scale_shift(Tensor x, float alpha, float beta) -> Tensor` | C++ | 二 |
| CPU | `scale_shift_cpu` | C++ | 二 |
| CUDA | `scale_shift_cuda` | CUDA | 三 |
| Autograd | `register_autograd` 用 `_backward` 生成的包装 | Python | 四 |
| Meta（Fake） | `_fake` | Python | 四 |

Table: 完成后的 Operator Table 这一行

把前面几章连起来：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：一个自定义算子从源码到被调用：构建、加载时注册、Operator Table、运行时分发
flowchart TB
    SRC["<b>扩展源码（第五、六章）</b><br/>• scale_shift.cpp、scale_shift_cuda.cu<br/>• 实现函数 + TORCH_LIBRARY 宏"]
    SO["<b>共享库 .so（第四、九章）</b><br/>链接 libtorch、libc10，绑定 PyTorch 版本"]
    INIT["<b>加载时的静态初始化（第四章）</b><br/>m.def 写入 Schema，m.impl 写入函数指针"]
    PYREG["<b>Python 侧 torch.library（第七章）</b><br/>register_autograd、register_fake"]
    OT[("<b>Operator Table 中的一行</b><br/>myops::scale_shift：Schema + CPU / CUDA / Autograd / Meta 格子")]
    CALLER["<b>用户调用</b><br/>torch.ops.myops.scale_shift(x, 2.0, 1.0)"]
    DISP["<b>Dispatcher</b><br/>按 DispatchKeySet 在这一行里取格子"]
    AG["<b>Autograd 包装（第七章）</b><br/>保存 ctx，排除 Autograd Key 再分发"]
    KER["<b>后端实现（第五、六章）</b><br/>scale_shift_cpu 或 scale_shift_cuda"]
    FAKE["<b>Fake 实现（第七章）</b><br/>只给出输出的 shape / dtype / device / stride"]
    SRC -->|"g++ / nvcc 编译"| SO
    SO -->|"import 或 load_library"| INIT
    INIT -->|"建行，填 CPU / CUDA"| OT
    PYREG -->|"填 Autograd、Meta"| OT
    CALLER --> DISP
    OT -->|"运行时查表"| DISP
    DISP -->|"真实 Tensor"| AG
    AG --> KER
    DISP -->|"FakeTensor：torch.compile 追踪时"| FAKE
```

- **共享库 `.so`**：构建期产生，针对某一个 PyTorch 版本和 CUDA 版本编译。
- **加载时的静态初始化**：`.so` 加载进进程时执行一次，把 Schema 和函数指针写进表里。
- **Python 侧 `torch.library`**：加载 `.so` 之后执行，给同一行补上反向和 Fake。
- **Operator Table 中的一行**：只存在于当前进程，进程退出就消失，每次启动重新注册。
- **Autograd 包装**：普通 Tensor 不管 `requires_grad` 是真是假都会经过它；包装内部判断要不要记录反向，不需要就直接转到后端实现。
- **Fake 实现**：FakeTensor 即使记着自己在 `cuda` 上，也不会运行 CUDA Kernel，而是转到这里。

这一行现在与原生算子 `add` 的结构相同，调用时的分发过程也相同。


## 八、测试与 Benchmark

### 1. 至少要测什么

| 方面 | 测什么 | 用什么测 |
|---|---|---|
| 数值 | 与参考实现 `alpha * x + beta` 一致<br/>shape：标量、一维、高维、空 Tensor<br/>dtype：float32、float64、float16、bfloat16<br/>不连续的输入：转置、切片<br/>极端数值：inf、nan、极大的 alpha<br/>CPU 与 CUDA 结果一致 | `torch.testing.assert_close` |
| 非法输入 | 整数 dtype、错误的设备：应报清楚的错误，不能崩溃 | `pytest.raises` |
| 注册 | Schema、Fake 与真实实现是否一致，编译前后结果是否相同 | `opcheck` |
| 梯度 | 反向公式的数值对不对<br/>需要二阶导时再测 `gradgradcheck` | `gradcheck` |
| 系统集成 | `torch.compile` 下能被捕获，结果正确<br/>多 GPU 下在正确的设备上执行 | 端到端脚本 |

Table: 一个自定义算子至少要测的五个方面

数值测试第五、六章已经写过，下面讲中间两个工具。

### 2. `opcheck`：注册得对不对

```python title='用 opcheck 检查各设备与不连续输入'
from torch.library import opcheck

for device in ["cpu", "cuda"]:                                # 没有 GPU 时去掉 "cuda"
    x = torch.randn(4, 3, device=device, requires_grad=True)
    opcheck(torch.ops.myops.scale_shift, (x, 2.0, 1.0))
    opcheck(torch.ops.myops.scale_shift, (x.t(), 2.0, 1.0))   # 不连续的输入也要查
```

给它算子和一组实参，它默认跑四项：

| 检查项 | 查什么 | 查不过的例子 |
|---|---|---|
| `test_schema` | 实现有没有遵守 Schema 的修改与 alias 声明 | 改了 `x`，Schema 却没写 `(a!)` |
| `test_autograd_registration` | 反向有没有放错格子 | 在 CPU 实现里用了 `autograd.Function`，而不是注册到 Autograd 格子 |
| `test_faketensor` | Fake 报出的 shape、stride、dtype、device 是否与真实输出相同 | `_fake` 少写 `contiguous_format`，传 `x.t()` 时 stride 对不上 |
| `test_aot_dispatch_dynamic` | 按动态 shape 编译之后，输出和梯度是否与直接执行相同 | 反向函数里读了具体数值，编译时追踪不了 |

Table: opcheck 默认的四项检查

三种错误它查不出来：

- **输入没覆盖到**：第三项里 stride 的错误，只传连续的 `x` 发现不了。
- **完全没有注册反向**：第二项只查放错格子，不查漏注册；编译前后的梯度都是空的，第四项也算相同。
- **反向公式写错**：`_backward` 里把 `ctx.alpha` 写成 `ctx.alpha + 1`，编译前后一样错，四项照样通过。

后两种要靠 `gradcheck`。

### 3. `gradcheck`：反向公式对不对

`gradcheck` 用数值方法另算一遍导数，再和 `_backward` 的结果比。对 `x` 里的 2，取一个很小的 `eps = 1e-6`，左右各挪一点，看输出变化多少：

```text title='用差分算 scale_shift 在 x = 2 处的导数'
f(2 + 1e-6) = 2 × 2.000001 + 1 = 5.000002
f(2 − 1e-6) = 2 × 1.999999 + 1 = 4.999998
导数 ≈ (5.000002 − 4.999998) / 2e-6 = 0.000004 / 0.000002 = 2        与 alpha 相同
```

如果没有注册反向，或公式写错，两边对不上，`gradcheck` 报 `Jacobian mismatch`。

```python title='gradcheck 的用法'
from torch.autograd import gradcheck

x = torch.tensor([[1., 2., 3.], [4., 5., 6.]], dtype=torch.float64, requires_grad=True)
assert gradcheck(lambda t: torch.ops.myops.scale_shift(t, 2.0, 1.0), (x,))
```

必须用 `float64`。float32 只有约 7 位有效数字，`5.000002` 和 `4.999998` 的差已经在它的精度边缘，算出来的导数误差很大，会误报。

### 4. Benchmark：比原生组合快在哪

```python title='自定义算子对比原生表达式（在自己的 GPU 上运行）'
import torch.utils.benchmark as benchmark

x = torch.randn(1 << 20, device="cuda")
t_custom = benchmark.Timer(stmt="torch.ops.myops.scale_shift(x, 2.0, 1.0)", globals={"torch": torch, "x": x})
t_native = benchmark.Timer(stmt="2.0 * x + 1.0", globals={"x": x})
print(t_custom.timeit(100))
print(t_native.timeit(100))
```

`benchmark.Timer` 会处理 CUDA 同步和预热。跑之前可以先算一笔账。`1 << 20` 个 float32 是 4 MiB：

| | Kernel 数 | 读 | 写 | 合计 |
|---|---:|---:|---:|---:|
| 原生：`mul` | 1 | `x` 4 MiB | 中间结果 4 MiB | 8 MiB |
| 原生：`add` | 1 | 中间结果 4 MiB | 输出 4 MiB | 8 MiB |
| `scale_shift` | 1 | `x` 4 MiB | 输出 4 MiB | 8 MiB |

Table: 原生两个 Kernel 共搬 16 MiB，融合之后搬 8 MiB

计算量几乎一样，省下的是一次读、一次写和一次 launch。对这种计算很轻的算子，时间主要花在搬数据上，所以融合有意义。实际快多少以测出来的为准，怎样解读见[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)。

如果测出来并不比原生组合快，它的价值就只剩「编译时是一个整体」和「能自定义反向」，要重新考虑是否值得维护一份 C++ / CUDA 代码。

## 九、打包与 ABI

`load` 在每台机器上第一次运行时都要现场编译，只适合开发。这一章把 `myops` 做成能用 `pip install` 安装的包，再讲它为什么和 PyTorch 的版本绑在一起。

### 1. 完整的目录和每个文件

```text title='myops 项目的目录'
myops-project/
├── setup.py                  构建脚本
├── csrc/
│   ├── scale_shift.cpp       第四、五章：Schema、CPU 实现、模块入口
│   └── scale_shift_cuda.cu   第六章：CUDA 实现（没有 GPU 时不会被编译）
├── myops/
│   ├── __init__.py           版本检查，加载 .so，注册反向和 Fake
│   └── _autograd.py          第七章的三个 Python 函数
└── test/
    └── test_ops.py           第八章的测试
```

构建时还会多出两个文件：`myops/_build_info.py` 由 `setup.py` 写出，记下构建时的 torch 版本；编译产物 `myops/_C.*.so` 出现在安装目录里。

下面是六个文件的全文，按目录存好就能安装：

<div class="code-tabs" data-labels="setup.py|csrc/scale_shift.cpp|csrc/scale_shift_cuda.cu|myops/__init__.py|myops/_autograd.py|test/test_ops.py" markdown="1">

```python title='setup.py'
from pathlib import Path

import torch
from setuptools import setup
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CppExtension, CUDAExtension

# 记下构建时的 torch 版本，import 时由 __init__.py 核对
built = tuple(int(p) for p in torch.__version__.split(".")[:2])
Path("myops/_build_info.py").write_text(f"BUILT_AGAINST = {built}\n")

sources = ["csrc/scale_shift.cpp"]
Extension = CppExtension
if CUDA_HOME is not None:                    # 装的是 CUDA 版 torch，且找得到 CUDA Toolkit
    sources.append("csrc/scale_shift_cuda.cu")
    Extension = CUDAExtension

setup(
    name="myops",
    version="0.1.0",
    packages=["myops"],
    install_requires=["torch"],
    ext_modules=[Extension(name="myops._C", sources=sources)],   # 编译出 myops/_C.*.so
    cmdclass={"build_ext": BuildExtension},                      # 用 PyTorch 的编译参数
)
```

```cpp title='csrc/scale_shift.cpp'
#include <ATen/ATen.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/cpu/Loops.h>
#include <torch/extension.h>
#include <torch/library.h>

at::Tensor scale_shift_cpu(const at::Tensor& x, double alpha, double beta) {
  TORCH_CHECK(x.device().is_cpu(), "scale_shift_cpu: expected CPU tensor, got ", x.device());
  TORCH_CHECK(x.is_floating_point(), "scale_shift_cpu: expected floating dtype, got ", x.dtype());

  auto out = at::empty_like(x, x.options(), at::MemoryFormat::Contiguous);
  auto iter = at::TensorIteratorConfig().add_output(out).add_input(x).build();

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "scale_shift_cpu", [&] {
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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
```

```cpp title='csrc/scale_shift_cuda.cu'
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

at::Tensor scale_shift_cuda(const at::Tensor& x, double alpha, double beta) {
  TORCH_CHECK(x.is_cuda(), "scale_shift_cuda: expected CUDA tensor, got ", x.device());
  TORCH_CHECK(x.is_floating_point(), "scale_shift_cuda: expected floating dtype, got ", x.dtype());

  const c10::cuda::CUDAGuard guard(x.device());
  auto x_contig = x.contiguous();
  auto out = at::empty_like(x_contig, x_contig.options(), at::MemoryFormat::Contiguous);
  const int64_t n = x_contig.numel();
  if (n == 0) return out;

  const int threads = 256;
  const int blocks = static_cast<int>((n + threads - 1) / threads);
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "scale_shift_cuda", [&] {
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

```python title='myops/__init__.py'
import torch

from ._build_info import BUILT_AGAINST

# 必须在 import _C 之前
_running = tuple(int(p) for p in torch.__version__.split(".")[:2])
if _running != BUILT_AGAINST:
    raise ImportError(f"myops was built against torch {BUILT_AGAINST}, got {torch.__version__}")

from . import _C                                   # 加载 .so，定义 Schema，注册 CPU / CUDA 实现
from ._autograd import _backward, _fake, _setup_context

torch.library.register_autograd("myops::scale_shift", _backward, setup_context=_setup_context)
torch.library.register_fake("myops::scale_shift", _fake)

scale_shift = torch.ops.myops.scale_shift          # 给用户的名字
```

```python title='myops/_autograd.py'
import torch


def _setup_context(ctx, inputs, output):
    x, alpha, beta = inputs
    ctx.alpha = alpha


def _backward(ctx, grad_out):
    return grad_out * ctx.alpha, None, None


def _fake(x, alpha, beta):
    return torch.empty_like(x, memory_format=torch.contiguous_format)
```

```python title='test/test_ops.py'
import pytest
import torch
from torch.autograd import gradcheck
from torch.library import opcheck

import myops

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
X = [[1., 2., 3.], [4., 5., 6.]]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
def test_values(device, dtype):
    x = torch.tensor(X, device=device, dtype=dtype)
    for t in (x, x.t(), x[:, 1:], x[:0], x[0, 0]):          # 连续、转置、切片、空、标量
        torch.testing.assert_close(myops.scale_shift(t, 2.0, 1.0), 2.0 * t + 1.0)


@pytest.mark.parametrize("device", DEVICES)
def test_integer_input_raises(device):
    with pytest.raises(RuntimeError, match="expected floating dtype"):
        myops.scale_shift(torch.ones(3, dtype=torch.int64, device=device), 2.0, 1.0)


@pytest.mark.parametrize("device", DEVICES)
def test_registration(device):
    x = torch.randn(4, 3, device=device, requires_grad=True)
    opcheck(torch.ops.myops.scale_shift, (x, 2.0, 1.0))
    opcheck(torch.ops.myops.scale_shift, (x.t(), 2.0, 1.0))   # 非连续输入：核对 stride


@pytest.mark.parametrize("device", DEVICES)
def test_gradient(device):
    x = torch.tensor(X, device=device, dtype=torch.float64, requires_grad=True)
    assert gradcheck(lambda t: myops.scale_shift(t, 2.0, 1.0), (x,))
```

</div>

两个 `csrc/` 文件和 `_autograd.py` 就是前面几章的代码拼在一起。新出现的是另外两个：

- **`setup.py`**：
  - `CppExtension` / `CUDAExtension` 填好 PyTorch 的头文件、库和编译标志，与 `load` 用的是同一套。装的是 CPU 版 torch、或者找不到 CUDA Toolkit 时，`CUDA_HOME` 是 `None`，只编译 `.cpp`。
  - `name="myops._C"` 决定产物是 `myops` 包里的 `_C` 模块。
- **`myops/__init__.py`** 里的顺序不能换：
  1. 先核对版本；
  2. 再 `from . import _C`，这一步加载 `.so`，Schema、CPU、CUDA 格子就填好了；
  3. 最后注册反向和 Fake，它们要求算子已经定义过。

### 2. 安装并验证

```bash title='在 myops-project 目录下安装，然后换一个目录验证'
pip install torch setuptools wheel ninja pytest expecttest hypothesis
pip install --no-build-isolation .

cp test/test_ops.py /tmp/ && cd /tmp
python -c "import torch, myops; print(myops.scale_shift(torch.ones(3), 2.0, 1.0))"   # tensor([3., 3., 3.])
python -m pytest test_ops.py
```

两处容易出错：

- **`--no-build-isolation` 不能省**。pip 默认新建一个干净的环境来执行 `setup.py`，那里没有 torch，第一步 `import torch` 就报 `ModuleNotFoundError`。加上它，构建用的就是当前环境里的 torch，运行时也是同一个，版本自然一致。
- **不要在项目目录里 `import myops`**。Python 会先找到源码目录 `myops/`，那里没有编译产物，报 `cannot import name '_C'`。

### 3. ABI：为什么换一个 PyTorch 版本就要重新编译

`_C.so` 里没有 PyTorch 的代码，只记着要用到哪些函数的名字。加载时，系统的动态链接器到 `libtorch_cpu.so`、`libc10.so` 里按名字找：

![_C.so 里的未定义符号在加载时到 libtorch_cpu.so 和 libc10.so 里查找](/img/in-post/extending-pytorch-cpp-extensions-and-custom-operators-abi-symbols.svg)

编译后的二进制之间的这种约定叫 **ABI**（Application Binary Interface）：函数的符号名是什么、参数怎么传、对象的字段放在第几个字节。PyTorch 的 C++ 接口不承诺 ABI 稳定，换版本后可能出现两种情况：

- **函数签名变了**，符号名随之变化，加载时报 `undefined symbol`。这是比较好的结果，至少有报错。
- **对象的内存布局变了**。扩展编译时把字段的位置写死在机器码里，换版本后读到的是别的字段，可能崩溃，也可能算出错误的结果。

除了 PyTorch 版本，还有几项也要一致：

| 因素 | 要求 |
|---|---|
| PyTorch 版本 | 编译用的与运行用的，主版本和次版本相同 |
| CUDA 版本 | CUDA Toolkit 与 PyTorch wheel 对应的 CUDA 版本一致 |
| C++ 标准库的 ABI | 官方包按 `_GLIBCXX_USE_CXX11_ABI=1` 编译；扩展和它链接的 C++ 库都不能设成 0 |
| 编译器 | GCC 主版本差异可能导致 ABI 不兼容 |
| GPU 架构 | `TORCH_CUDA_ARCH_LIST` 要覆盖目标 GPU，否则运行时报 `no kernel image is available` |

Table: 扩展与运行环境之间必须一致的五个因素

[《项目工程化与生产交付》的「torch 与 CUDA」](/python-engineering-and-production-delivery.html#五torch-与-cuda)一章讨论的 `torch==2.x+cu12x` 本地版本标识，根源也在这里：PyTorch 的二进制包绑定了平台和 CUDA 版本，扩展跟着绑定。符号名怎样生成、ABI 事故怎样排查，见[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)。

> [!NOTE] Java 经验参照：JNI 库与 JDK 版本
> JNI 库同样有平台和编译器的绑定（操作系统、CPU 架构、libc），这一点两边一样。但 JNI 库面对 JVM 的那一面是 `jni.h` 定义的 C 接口，按规范向后兼容，同一个 `.so` 通常可以跨多个 JDK 大版本使用。PyTorch 扩展链接的是 ATen / c10 的 C++ 接口，类的内存布局和符号名随版本变化，没有同等的稳定承诺，所以默认要针对每个 PyTorch 版本重新编译。

> [!NOTE] 例外：LibTorch Stable ABI
> 扩展只用 `torch/csrc/stable/` 下的头文件，用 `STABLE_TORCH_LIBRARY` 代替 `TORCH_LIBRARY`、用 `torch::stable::Tensor` 代替 `at::Tensor`，底下走一层保持兼容的 C 接口，编译一次就能在多个 PyTorch 版本上加载。代价是能调用的 API 少：`TensorIterator`、`AT_DISPATCH_*` 不在其中，本文的 CPU 实现要改写才能用。原理见[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html#八extern-c-与-libtorch-stable-abi)里讲 libtorch stable ABI 的一章。

### 4. 运行时检查

用户升级了 torch 却没有重装 `myops`，看到的会是一串难懂的 `undefined symbol`。`__init__.py` 开头的检查把它变成一句明白话：

```text title='构建时是 2.16，运行时换成别的版本'
ImportError: myops was built against torch (2, 16), got 2.2.2
```

- **必须写在 `from . import _C` 之前**，否则符号错误先抛出，检查执行不到。
- **比较的是主版本和次版本两个整数**。用字符串前缀判断会出错：`"2.10.0".startswith("2.1")` 也是真。
- 构建时的版本由 `setup.py` 写进 `_build_info.py`，不用手工维护。

### 5. 怎样交给别人

| 策略 | 做法 | 代价 |
|---|---|---|
| 源码分发 | 发布 sdist，`pip install` 时本地编译 | 用户需要编译器和 CUDA Toolkit；安装慢 |
| 预编译 wheel | 为每个 PyTorch × CUDA × Python 组合构建 wheel | 组合矩阵大，CI 成本高 |
| 随基础镜像交付 | 在 Docker 镜像中预编译 | 最可控，只适用于容器化部署 |

Table: 三种分发策略的做法与代价

内部项目以第三种最常见；开源库通常前两种并行。

扩展如果是一个更大的 C++ 项目的一部分，可以不用 setuptools，改用 CMake 构建：

```cmake title='CMake 方式：find_package(Torch) 加 add_library'
cmake_minimum_required(VERSION 3.18)
project(myops LANGUAGES CXX CUDA)

find_package(Torch REQUIRED)          # 需要 -DCMAKE_PREFIX_PATH=<torch 安装目录>
find_package(Python REQUIRED COMPONENTS Development)

add_library(myops SHARED csrc/scale_shift.cpp csrc/scale_shift_cuda.cu)
target_link_libraries(myops PRIVATE ${TORCH_LIBRARIES} Python::Python)
target_compile_features(myops PRIVATE cxx_std_20)
```

`find_package(Torch)` 会导入 PyTorch 的头文件路径、库和 C++20 这项要求，`CMAKE_PREFIX_PATH` 用 `python -c "import torch; print(torch.utils.cmake_prefix_path)"` 获取。CMake 本身的用法见[《工具链（上）》](/cpp-toolchain-part-1-build.html)。

| 构建方式 | 什么时候编译 | 适合 | 缺点 |
|---|---|---|---|
| `load` | 第一次运行时 | 开发、实验 | 每台机器都要编译，不能分发 |
| setuptools | 安装或打 wheel 时 | 发布为 pip 包 | 要维护 `setup.py` 和版本组合 |
| CMake | 单独构建 | 并入大型 C++ 项目、纯 C++ 部署 | 配置最多 |

Table: 三种构建方式对比

## 十、本文小结

### 1. 四个阶段各解决了什么

- **先定契约**：Schema 写明名字、参数、返回值和会不会修改输入。后面换实现，它不变。
- **阶段一**：`custom_op` 一个装饰器完成定义、实现、注册，算子成为 PyTorch 眼中的一个整体，并留下参考结果。
- **阶段二**：C++ 源码编成 `.so`，加载时静态初始化执行 `TORCH_LIBRARY`，把算子登记进表里。CPU 实现按 stride 取数，用 `AT_DISPATCH` 选类型。
- **阶段三**：CUDA 实现分成 Kernel 和 launch 函数，提交到当前 stream，立即返回。
- **阶段四**：反向和 Fake 用 Python 注册。漏了反向不报错，`x.grad` 是 `None`；Fake 的 stride 也要和真实输出一致。

实现里必须处理的四件事：

- **device**：用 `TORCH_CHECK` 检查；CUDA 下用 `CUDAGuard` 和当前 stream。
- **dtype**：`AT_DISPATCH` 把运行时的类型对应到编译期的模板。
- **stride**：`contiguous()` 或 `TensorIterator`，二选一。
- **生命周期**：`at::Tensor` 是句柄，`data_ptr` 只在 Tensor 存活期间有效。

### 2. 用 Python 写还是用 C++ 写

两边填的是同一张表，可以混用，规则只有一条：一个命名空间只能被 `TORCH_LIBRARY` 或 `Library(..., "DEF")` 定义一次，其余位置只追加。

| 场景 | 建议 |
|---|---|
| 快速验证一个算子的接口设计 | Python `custom_op` |
| 把已有的 CUDA Kernel 接入 PyTorch | C++ `TORCH_LIBRARY` 定义 + 注册；Python 补 Autograd / Fake |
| 扩展需要在纯 C++ 推理服务中使用 | 全部 C++ |
| 为新硬件后端适配一批算子 | C++ `TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)`，给原生算子填新 Key 的格子 |

Table: Python 与 C++ 侧的选型建议

- **Python 侧做不到的**：在没有 Python 解释器的程序里使用；用纯 Python 写的实现性能也受限。
- **C++ 侧做不到的**：使用 `register_fake` 这类便捷 API，要自己给 `Meta` Key 写实现。

按最后一行，新设备不需要重新定义 `aten::add`，只要给它那一行填上新 Key 的格子。

### 3. 自定义算子与原生算子的对应

| 环节 | 自定义算子 | 原生算子 |
|---|---|---|
| 定义 | `torch.library.define` / `TORCH_LIBRARY` | `native_functions.yaml` |
| 注册 | `torch.library.impl` / `TORCH_LIBRARY_IMPL` | `dispatch` 字段 + Codegen 注册代码 |
| 实现 | Python / C++ / CUDA 函数 | `aten/src/ATen/native/` |
| Autograd | `register_autograd` / Autograd Key | `derivatives.yaml` + Codegen |
| Meta | `register_fake` / Meta Key | Structured Kernel 的 meta 函数 |

Table: 自定义算子与原生算子各环节的对应

### 4. 一个算子完成的标准

1. 定义了 Schema，声明了会不会修改输入
2. 注册了目标后端的实现
3. 注册了 Autograd
4. 注册了 Fake / Meta
5. `opcheck` 与 `gradcheck` 通过
6. Benchmark 证明它比原生组合有价值
7. 在目标环境里能重新构建、安装、加载

### 5. 本篇涉及的源码位置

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

本篇给表加了一行，用的都是 PyTorch 已经支持的设备。[《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html)给表加一列：

> **一块 PyTorch 不认识的加速卡，要写多少代码，才能让 `x + y` 在上面跑起来？**

## 十一、自测

1. 只注册了 CPU 实现，对 `requires_grad=True` 的输入 `x` 调用算子，再执行 `loss.backward()`，会怎样？

   <details markdown="1"><summary>答案</summary>

   `backward()` 正常返回，只有一条 UserWarning（`an autograd kernel was not registered`），`x.grad` 是 `None`。`x` 上游的参数也得不到这条路径上的梯度，训练照常跑完，参数悄悄不更新。用 `custom_op` 定义的算子不同：它给 Autograd 格子放了占位函数，会直接报错。

   </details>

2. `x = [[1, 2, 3], [4, 5, 6]]`，实现里拿到 `data_ptr` 后从头遍历到尾，输出是连续的。传入 `x.t()`、`alpha = 2`、`beta = 1`，得到什么？正确结果是什么？

   <details markdown="1"><summary>答案</summary>

   得到 `[[3, 5], [7, 9], [11, 13]]`，正确的是 `[[3, 9], [5, 11], [7, 13]]`。`x.t()` 的 stride 是 `(1, 3)`，内存里仍是 1 到 6 的顺序，按内存顺序读、按行写，有 4 个数放错位置。先 `contiguous()` 或用 `TensorIterator` 就对了。

   </details>

3. 自定义算子只注册了 CPU 与 CUDA 实现，没有 `register_fake`，`torch.compile` 会怎样？

   <details markdown="1"><summary>答案</summary>

   Dynamo 用 FakeTensor 推断输出形状时找不到 Fake 实现，在这个算子处 graph break（原因是 “Operator does not support running with fake tensors”），这个算子退回 eager 执行；设了 `fullgraph=True` 时直接报错。`register_fake` 提供一个只算形状与 dtype、不碰数据的实现。

   </details>

4. CUDA 实现里为什么要 `c10::cuda::CUDAGuard guard(x.device())` 与 `at::cuda::getCurrentCUDAStream()`？漏掉会怎样？

   <details markdown="1"><summary>答案</summary>

   输入可能在非 0 号卡上，Kernel 启动在线程的“当前设备”上，不切换就会启动到错误的卡。不用当前 stream，就与 PyTorch 的其他算子不在同一条队列里，没有先后保证，可能读到还没算完的数据。

   </details>

5. 只用 `AT_DISPATCH_FLOATING_TYPES_AND_HALF`，用户传 `bfloat16` 会怎样？

   <details markdown="1"><summary>答案</summary>

   这个宏只覆盖 float、double、half。`bfloat16` 落到 default 分支，报 “not implemented for ...”。要用 `AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, ...)`。

   </details>

6. 两种错误：忘了注册反向；`_backward` 里把 `ctx.alpha` 误写成 `ctx.alpha + 1`。`opcheck` 和 `gradcheck` 哪个能发现？

   <details markdown="1"><summary>答案</summary>

   两种都只有 `gradcheck` 能发现。它用差分另算一遍导数，得到 2；没注册时没有梯度，写错时得到 3，都对不上。`opcheck` 只查反向有没有放错格子、编译前后的梯度是否相同：没注册时两边都没有梯度，写错时两边一样错，四项都会通过。

   </details>

[^q0]: 给 Operator Table 加一行，分四个阶段填。先写 Schema `scale_shift(Tensor x, float alpha, float beta) -> Tensor`，后面换实现它不变（[第二章](#二先定契约schema)）。**阶段一**用 `torch.library.custom_op` 写出 Python 实现，算子就能调用，也有了参考结果（[第三章](#三阶段一python-实现)）。**阶段二**把 Schema 和 CPU 实现换成 C++：编译成 `.so`，加载时 `TORCH_LIBRARY` 自动登记；实现要检查输入、按 stride 取数、按 dtype 选模板（[第四章](#四让-c-代码变成算子)、[第五章](#五阶段二cpu-实现)）。**阶段三**在同一行加 CUDA 实现，之后输入在哪个设备就走哪个实现（[第六章](#六阶段三cuda-实现)）。**阶段四**用 `register_autograd` 补反向，才能求导；用 `register_fake` 补 Fake，`torch.compile` 才能推断输出的形状（[第七章](#七阶段四autograd-与-meta)）。最后用 `opcheck`、`gradcheck` 验证（[第八章](#八测试与-benchmark)），打成包，每个 PyTorch 版本重新编译一次（[第九章](#九打包与-abi)）。
