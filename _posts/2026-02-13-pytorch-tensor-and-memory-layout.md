---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（02）：Tensor 与内存布局"
subtitle: "Tensor Abstraction and Memory Layout in PyTorch"
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-02-13
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

[《PyTorch 整体介绍》](/pytorch-overall-introduction.html)从整体上介绍了 PyTorch：它不是只有 Python API 的库，而是连接模型代码、Tensor 编程模型、算子运行时、设备后端、Kernel 和硬件的一套计算平台。

Tensor 是这套平台里最核心的数据抽象，后面的 Autograd、Dispatcher、Kernel 和性能分析都建立在它之上。本文回答的问题是：

> **Tensor 到底是什么？**[^q0]

初学 PyTorch 时，Tensor 很容易被理解成“支持 GPU 的 NumPy 数组”。这个理解可以帮助开始使用，但不足以解释真实工程中的许多现象：

- 为什么 `transpose()` 不复制数据？[^q1]
- 为什么 `view()` 有时成功，有时会报错？[^q2]
- 为什么 `reshape()` 有时是零拷贝，有时会产生一份新数据？[^q3]
- 为什么两个 Tensor 的 `shape` 相同，性能却可能完全不同？[^q4]
- 为什么把模型移动到 GPU 后，输入数据还需要单独移动？[^q5]
- 为什么 `float16` 不只是把每个数字占用的字节数减半？[^q6]
- 为什么一个看似普通的 in-place 操作会和 Autograd 冲突？[^q7]
- 为什么数据已经“释放”了，GPU 显存仍然显示被占用？[^q8]

这些问题背后都指向同一个事实：

> **Tensor 不只是数据本身，而是数据、形状、布局、类型、设备和生命周期的组合。**

## 一、总览：一个 Tensor 由哪些部分组成

本文按 **Tensor 的字段**组织。第二章先立起「逻辑视图 + 物理存储」的模型。第三到第七章只围绕一件事：下标落在内存的哪一格。先讲格子怎么找（shape、stride、storage offset），再讲怎样换个找法（切片、转置），然后讲找法换不成时只能抄一份（view、contiguous、reshape），最后是 stride 为 0 的广播。第八、九章讲每一格怎么解释（dtype）、放在哪里（device）。第十、十一章讲使用时的两个后果：谁和谁共享数据，数据什么时候释放。第十二章用 Python 写一个简化版 Tensor 来验证整套模型。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从整体模型出发，先讲下标落到哪一格，再讲元素怎么解释、数据被谁共享、何时释放
flowchart TB
    C2["<b>整体模型（第二章）</b><br/>• 逻辑视图与物理存储<br/>• TensorImpl 与 StorageImpl"]
    subgraph ADDR["下标落到哪一格（第三至七章）"]
        direction TB
        C3["<b>Shape（第三章）</b><br/>• 每一维的长度与元素数量<br/>• reshape、flatten、unsqueeze"]
        C4["<b>Stride 与 Storage Offset（第四章）</b><br/>• 下标到存储位置的公式<br/>• 切片从中间开始读"]
        C5["<b>只改元数据的操作（第五章）</b><br/>• transpose 与 permute<br/>• 写 view 会改到原 Tensor"]
        C6["<b>view、contiguous 与 reshape（第六章）</b><br/>• 哪些相邻维度能并成一块<br/>• contiguous() 抄了什么<br/>• 不连续是否一定慢"]
        C7["<b>Broadcasting（第七章）</b><br/>• 从最后一维对齐<br/>• expand() 与 repeat()"]
        C3 -- "下标怎样变成存储位置" --> C4
        C4 -- "换一组 stride 来找" --> C5
        C5 -- "没有合适的 stride 就抄" --> C6
        C6 -- "stride 还可以是 0" --> C7
    end
    subgraph ELEM["一格怎么解释、放在哪（第八、九章）"]
        direction TB
        C8["<b>dtype（第八章）</b><br/>• FP16 与 BF16<br/>• dtype promotion"]
        C9["<b>Device（第九章）</b><br/>• 模型和输入分别搬<br/>• Meta device"]
        C8 -- "解释好的数据放在哪个设备" --> C9
    end
    subgraph OWN["谁共享、何时释放（第十、十一章）"]
        direction TB
        C10["<b>Clone、Detach 与 In-place（第十章）</b><br/>• 共享存储还是复制<br/>• 连着计算图还是切断<br/>• 原地修改的两种报错"]
        C11["<b>Storage 的释放（第十一章）</b><br/>• 小 view 拖住大 storage<br/>• del 之后显存去了哪"]
        C10 -- "共享的数据活多久" --> C11
    end
    C12["<b>简化版 Tensor（第十二章）</b><br/>• 下标算存储位置<br/>• transpose、contiguous 与 view"]
    C2 -- "先看描述形状与位置的字段" --> C3
    C7 -- "找到之后怎么解释" --> C8
    C9 -- "多个 Tensor 之间的关系" --> C10
    C11 -- "动手实现，验证这套模型" --> C12
    classDef model fill:#f4f4f4,stroke:#888,color:#222
    classDef addr fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef elem fill:#fde7c8,stroke:#c98a00,color:#222
    classDef own fill:#fdecea,stroke:#c62828,color:#222
    classDef impl fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2 model
    class C3,C4,C5,C6,C7 addr
    class C8,C9 elem
    class C10,C11 own
    class C12 impl
```

**说明**：

- **整体模型**：Tensor 是「逻辑视图 + 物理存储」，元数据和数据分开存放（[第二章](#二tensor-的整体模型)）。
- **Shape**：shape 决定逻辑形状和元素数量，与数据在内存里怎样排列无关（[第三章](#三shape逻辑形状)）。
- **Stride 与 Storage Offset**：stride 决定每个维度走一步跨多少个元素，offset 决定从哪一格开始，两者把逻辑下标映射到存储位置（[第四章](#四stride-与-storage-offset下标落到哪一格)）。
- **只改元数据的操作**：切片、transpose、permute 换掉的是 sizes、strides 和 offset，结果与原 Tensor 共享数据（[第五章](#五只改元数据的操作)）。
- **view、contiguous 与 reshape**：目标形状能用一组 stride 表达就不必拷贝，表达不了就得抄一份；判断规则只看相邻维度能否并成一块（[第六章](#六viewcontiguous-与-reshape什么时候必须拷贝)）。
- **Broadcasting**：stride 为 0 时，多个逻辑位置读同一格，不复制就能把形状变大（[第七章](#七broadcastingstride-为-0)）。
- **dtype**：决定每个元素占几个字节、能表示多大的范围和多细的精度；混合 dtype 运算按 promotion 规则提升（[第八章](#八dtype如何解释每个元素)）。
- **Device**：决定数据在哪；CPU 与 GPU 之间的搬运、设备不一致的报错、只有元数据的 Meta device（[第九章](#九device数据到底在哪里执行)）。
- **Clone、Detach 与 In-place**：各种操作是否共享存储、是否连着计算图，以及原地修改为什么会报错（[第十章](#十clonedetach-与-in-place)）。
- **Storage 的释放**：只要还有一个 view 活着，整块存储就不释放；释放之后显存先回到缓存分配器（[第十一章](#十一storage-什么时候真正释放)）。
- **简化版 Tensor**：用 Python 实现 stride 寻址、transpose、contiguous 和 view（[第十二章](#十二简化版-tensor)）。

### 1. 两类操作：只改元数据与产生新数据

Python 里的一个 Tensor 往下有几层对象。有的操作只在上层多建一个对象，有的操作要在下层多分配一块数据：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：一个 Tensor 的组成与两类操作：Python 句柄、TensorImpl 元数据、StorageImpl 与设备内存
flowchart TB
    PY["<b>Python 的 torch.Tensor 对象</b><br/>名字 x、y 各绑定一个，本身只是句柄"]
    TA["<b>TensorImpl（x）</b><br/>• sizes、strides、storage_offset（第三、四章）<br/>• dtype（第八章）、device（第九章）<br/>• Autograd 元数据与版本计数（第十章）"]
    TV["<b>TensorImpl（y = x.t()）</b><br/>自己的一套 sizes、strides、storage_offset"]
    ST["<b>StorageImpl（第二、十一章）</b><br/>• 数据指针、字节数、Allocator<br/>• x 与 y 共同持有"]
    MEM["<b>设备内存（第九、十一章）</b><br/>CPU 内存，或缓存分配器管理的显存"]
    OPV["<b>只改元数据的操作（第五至七章）</b><br/>• view<br/>• transpose<br/>• permute<br/>• 切片<br/>• expand"]
    OPC["<b>产生新数据的操作（第六、八至十章）</b><br/>• clone<br/>• 不连续时的 contiguous<br/>• 改 dtype 或 device 的 .to()"]

    PY --> TA
    PY --> TV
    TA -- "持有" --> ST
    TV -- "持有同一个" --> ST
    ST -- "数据指针指向" --> MEM
    OPV -. "新建一个 TensorImpl" .-> TV
    OPC -. "新建一个 StorageImpl 并写入数据" .-> ST

    classDef op fill:#fff3cd,stroke:#b8860b;
    classDef mem fill:#eef3fb,stroke:#3b6ea5;
    class OPV,OPC op;
    class ST,MEM mem;
```

- **Python 的 torch.Tensor 对象**：每次运算返回一个新的 Python 对象，它内部只有一个指向 C++ `TensorImpl` 的引用计数指针，不存数据也不存形状。
- **TensorImpl**：一个 Tensor 的全部元数据，定义在 `c10/core/TensorImpl.h`——`sizes`、`strides`、`storage_offset` 说明怎样把一段存储读成多维数组，`dtype` 说明每个元素怎么解释，`device` 说明数据在哪，另有 Autograd 元数据和版本计数。每个 Tensor 一份，创建成本与数据量无关。
- **StorageImpl**：数据本体的所有者，定义在 `c10/core/StorageImpl.h`，只有数据指针、字节数和分配它的 Allocator，不知道形状。多个 `TensorImpl` 可以持有同一个 `StorageImpl`，最后一个持有者消失时它才释放。
- **设备内存**：`StorageImpl` 的数据指针指向的那块内存，在 CPU 上是主机内存，在 CUDA 上是 PyTorch 缓存分配器从驱动申请来的显存；释放后先回到缓存分配器。
- **只改元数据的操作**：新建一个 `TensorImpl`，填上新的 `sizes` / `strides` / `storage_offset`，继续指向原来的 `StorageImpl`；不分配数据、不拷贝，代价是结果可能不连续，并让原 Storage 继续存活。
- **产生新数据的操作**：新建一个 `StorageImpl`，把元素按新的顺序、新的 dtype 或在新的设备上写一遍；耗时和内存都与数据量成正比。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | Tensor 的整体模型 | 逻辑视图与物理存储、两个 C++ 对象、元素数量与占用空间 |
| 三 | Shape：逻辑形状 | reshape 与 flatten 怎样重新分行、增删维度 |
| 四 | Stride 与 Storage Offset：下标落到哪一格 | 寻址公式、二维与三维例子、切片的起点和步长 |
| 五 | 只改元数据的操作 | transpose、permute、写 view 的影响 |
| 六 | view、contiguous 与 reshape：什么时候必须拷贝 | 维度合并规则、contiguous 的定义、不连续的访存代价、layout 的三个层次 |
| 七 | Broadcasting：stride 为 0 | 对齐规则、expand 与 repeat、报错排查 |
| 八 | dtype：如何解释每个元素 | FP16 与 BF16、dtype promotion、转换的拷贝成本 |
| 九 | Device：数据到底在哪里执行 | `.to()` 的行为、<span class="inline-tip" data-tip="host to device / device to host，主机内存到显存 / 显存回主机内存的拷贝">H2D</span> 搬运、device mismatch、Meta device |
| 十 | Clone、Detach 与 In-place | 共享还是复制、是否连着计算图、两种报错 |
| 十一 | Storage 什么时候真正释放 | 引用计数、小 view 拖住大 storage、缓存分配器 |
| 十二 | 简化版 Tensor | 用 Python 实现 stride、transpose、contiguous 与 view |
| 十三 | 本文小结 |  |
| 十四 | 自测 | 9 道题 |

Table: 本文的章节安排


## 二、Tensor 的整体模型

### 1. Tensor 不只是一个多维数组

本文从头到尾用同一个小矩阵：

```python title='贯穿全文的 2×3 矩阵'
import torch

x = torch.arange(6).reshape(2, 3)
print(x)
# tensor([[0, 1, 2],
#         [3, 4, 5]])
```

它的六个数是 0 到 5，在内存里也按 0 到 5 的顺序放，所以**每个数恰好等于它所在的存储位置**，后面看到数字就知道它在第几格。

从数学上看它是一个 `2 × 3` 的矩阵，但 PyTorch 还需要知道：

- 数据存储在哪里？
- 逻辑上有几行几列？
- 从一个元素移动到下一个元素，需要跨过多少个存储位置？
- 第一个元素在存储的什么位置？
- 每个元素是什么类型？
- 数据位于 CPU 还是 GPU？

每个问题对应一个字段，合起来决定“如何解释一段内存”：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Tensor 如何解释 Storage：storage_offset、sizes、strides、dtype / device 共同决定一个 view
flowchart LR
    S["<b>Storage</b><br/>一段底层数据"]
    O["<b>storage_offset</b><br/>起始位置"]
    Z["<b>sizes / shape</b><br/>逻辑形状"]
    T["<b>strides</b><br/>维度步长"]
    D["<b>dtype / device</b><br/>类型与设备"]
    V["<b>Tensor View</b><br/>逻辑访问方式"]

    S --> V
    O --> V
    Z --> V
    T --> V
    D --> V
```

**说明**，括号里是 `x` 的值：

- `Storage` 是一段一维的底层数据（`0 1 2 3 4 5`）；
- `storage_offset` 是第一个元素在 Storage 里的位置（0）；
- `sizes` 是每个维度的长度，也就是 `shape`（`(2, 3)`）；
- `strides` 是每个维度的下标加 1 时，要在 Storage 里前进几个元素（`(3, 1)`：换行进 3 格，换列进 1 格）；
- `dtype` 决定如何解释每个元素的二进制内容（`int64`，每个 8 字节）；
- `device` 决定 Storage 位于 CPU、CUDA 还是其他设备（`cpu`）。

> [!NOTE] Java 经验参照：嵌套集合
> `List<List<Float>>` 描述的是对象之间的嵌套引用：外层列表存内层列表的引用，每个 `Float` 又是一个单独的装箱对象，元素分散在堆上。Tensor 的元素是一段连续存储里的原始数值，行和列只是 sizes、strides 对这段存储的解释。把 Tensor 想成嵌套集合，会漏掉后面要讲的零拷贝视图、连续性和设备这些性能与内存语义。

### 2. Tensor 的逻辑视图与物理存储

Tensor 有两个需要分开的层次：

- **逻辑层**：shape，例如 2 行 3 列；
- **物理层**：storage、offset、stride，也就是数据在一段连续内存中怎样放、怎样找。

逻辑形状相同的两个 Tensor，物理布局可以不同：

```python title='逻辑形状相同、物理布局不同：x 与转置得到的 y'
x = torch.tensor([[0, 1, 2], [3, 4, 5]])
y = torch.tensor([[0, 3], [1, 4], [2, 5]]).t()   # 先建一个 3×2，再转置

print(x.shape, y.shape)          # torch.Size([2, 3]) torch.Size([2, 3])
print(torch.equal(x, y))         # True：逐元素完全相同
print(x.stride(), y.stride())    # (3, 1) (1, 2)
print(x.is_contiguous(), y.is_contiguous())   # True False
```

两者的形状、打印出来的数字一模一样，但底层的六个格子排得不一样：

![形状相同（都是 2×3）、数值相同的两个 Tensor：x 的 storage 是 0 1 2 3 4 5、stride (3, 1)，x[1, 0] 在第 3 格；y 的 storage 是 0 3 1 4 2 5、stride (1, 2)，y[1, 0] 在第 1 格](/img/in-post/pytorch-tensor-and-memory-layout-same-shape-two-layouts.svg)

`x` 的存储顺序就是一行接一行的 `0 1 2 3 4 5`，读 `x[i, j]` 去第 `i × 3 + j × 1` 格；`y` 的存储顺序是 `0 3 1 4 2 5`（它是那个 `3×2` 矩阵按行存的），读 `y[i, j]` 去第 `i × 1 + j × 2` 格。**同一个逻辑下标，两个 Tensor 走到的存储位置不同，靠的就是各自的 stride。** `is_contiguous()` 问的是逻辑顺序和存储顺序是否一致，`x` 一致，`y` 不一致，第六章会用到它。

> [!NOTE] Java 经验参照：多维数组
> Java 的 `float[][]` 是数组的数组：外层数组存每一行的引用，每一行是独立的 `float[]` 对象，各行长度可以不同，转置只能新建数组逐个抄。Tensor 的“多维”只存在于元数据里，数据是一段一维存储，所以转置可以只换 stride。Java 里最接近的写法是自己用一个 `float[]` 加下标公式 `i * cols + j`——stride 相当于把公式里的系数存成了每个 Tensor 自己的字段。

反过来的情况也成立：`x.t()` 形状变成 `3×2`、却和 `x` 用同一份存储。两件事合起来才是 Tensor 与普通二维数组的差异：

> Tensor 的逻辑维度和底层内存布局是两层独立的信息：形状相同不代表存储相同，形状不同也不代表存储不同。连接它们的是 stride。

### 3. 源码里的两个对象：TensorImpl 与 StorageImpl

这些字段分在两个 C++ 对象里，都位于[《PyTorch 整体介绍》](/pytorch-overall-introduction.html)代码地图最底层的 `c10/core/`：

- `c10::TensorImpl` 存元数据，每个 Python 的 `torch.Tensor` 持有一个；
- `c10::StorageImpl` 只有数据指针、字节数和分配器，多个 `TensorImpl` 可以指向同一个。

取 `x = torch.arange(6).reshape(2, 3)` 和它的转置 `y = x.t()`，两个 Python 变量背后各有一个 `TensorImpl`，但两者的 `storage_` 指向同一个 `StorageImpl`，6 个 int64 只存了一份：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：x 与 y = x.t() 背后的 C++ 对象：两个 TensorImpl 共用一个 StorageImpl
flowchart TB
    X["<b>x</b><br/>Python 的 torch.Tensor"]
    Y["<b>y = x.t()</b><br/>Python 的 torch.Tensor"]
    TX["<b>c10::TensorImpl</b><br/>• sizes = (2, 3)<br/>• strides = (3, 1)<br/>• storage_offset = 0<br/>• dtype = int64，device = cpu<br/>• autograd_meta_：view 信息，记着 base"]
    TY["<b>c10::TensorImpl</b><br/>• sizes = (3, 2)<br/>• strides = (1, 3)<br/>• storage_offset = 0<br/>• dtype = int64，device = cpu<br/>• autograd_meta_：view 信息，记着 base"]
    S["<b>c10::StorageImpl</b><br/>• data_ptr_：数据区首地址<br/>• size_bytes_ = 48（6 × 8 字节）<br/>• allocator_：CPU 分配器"]
    D["<b>数据区</b><br/>0　1　2　3　4　5"]

    X --> TX
    Y --> TY
    TX -->|storage_| S
    TY -->|storage_| S
    S -->|data_ptr_| D
```

`x` 和 `y` 的区别全部在各自的 `TensorImpl` 里，`StorageImpl` 不知道有几个 Tensor 在用它，也不知道数据被解释成什么形状——它只管这 48 个字节在哪里、由谁分配和释放。

> [!NOTE] autograd_meta_ 为什么不为空
> `x` 和 `y` 都是 view：`x` 由 `arange(6)` 那个一维 Tensor `reshape` 得来，`y` 由 `x` 转置得来。view 即使不求导也要记住自己的 base（最初那个 Tensor），两者记的是同一个：`y._base is x._base` 为 `True`。

### 4. Tensor 的元素数量与占用空间

数据区的大小是 `numel × itemsize`，即元素数量乘每个元素的字节数：

```python title='数据区大小 = numel × itemsize'
print(x.numel(), x.itemsize)            # 6 8
print(x.untyped_storage().nbytes())     # 48
```

`x` 有 6 个 int64，占 6 × 8 = 48 字节。同样的算法，一百万个元素在 float32 下是 4 MB，在 float16 或 bfloat16 下是 2 MB。

这只是数据本体。训练进程的显存里还有梯度、Optimizer state、Autograd 保存的中间结果和分配器的缓存，各占多少、怎样查看见[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)。


## 三、Shape：逻辑形状

本章只看逻辑形状怎么变，不管数据在内存里怎么放：同样的六个数，可以分成几行几列。变换时要不要复制数据，要等讲完 stride 之后在[第六章](#六viewcontiguous-与-reshape什么时候必须拷贝)判断。

### 1. 维度数、长度与元素数量

```python title='shape、dim()、numel() 三个值'
x = torch.arange(6).reshape(2, 3)

print(x.shape)    # torch.Size([2, 3])
print(x.dim())    # 2
print(x.numel())  # 6
```

`dim()` 是维度数 2，`shape` 是每一维的长度 `(2, 3)`，`numel()` 是它们的乘积 2 × 3 = 6。

### 2. `reshape()` 重新分行，不交换行列

`reshape(*shape)` 的参数是目标 shape，元素总数必须和原来相等。其中一个位置可以写 `-1`，由 PyTorch 按总数推算：`x.reshape(3, -1)` 里 6 ÷ 3 = 2，等价于 `x.reshape(3, 2)`。

它保持元素的先后顺序不变，只改在哪里换行。`x` 按行读是 0 1 2 3 4 5，`x.reshape(3, 2)` 按行读仍是 0 1 2 3 4 5，每两个切成一行，原来的行被拆散。要让行变成列，应该用 `transpose()`，不能把 `reshape()` 当成转置，虽然两者都得到 3 × 2：

![x.reshape(3, 2) 与 x.transpose(0, 1) 的结果对比：reshape 按 0 1 2 3 4 5 的顺序重新分行，transpose 把行变成列得到 0 3 1 4 2 5](/img/in-post/pytorch-tensor-reshape-vs-transpose.svg)

### 3. `flatten()` 合并相邻维度

需要三维的例子时，用 24 个数排成的 `(2, 3, 4)`：

```python title='flatten(1)：把后两维展平'
x3 = torch.arange(24).reshape(2, 3, 4)
print(x3.flatten(1).shape)  # torch.Size([2, 12])
```

完整签名是 `flatten(start_dim=0, end_dim=-1)`：把第 `start_dim` 维到第 `end_dim` 维（两端都包含）合并成一个维度，其余维度不动。两个参数都省略时，整个 Tensor 被拉平成一维；`end_dim=-1` 表示最后一维。

这里 `flatten(1)` 即 `start_dim=1`：第 0 维（大小为 2）被保留，第 1 维和第 2 维（大小分别为 3 和 4）被合并，合并后的新维度大小是它们的乘积 $$3 \times 4 = 12$$。

![flatten(1)：shape (2, 3, 4) 的两个 3×4 平面各自按行接成 12 个元素，得到 shape (2, 12)；storage 仍是 0 到 23 一条直线](/img/in-post/pytorch-tensor-flatten-start-dim.svg)

| 调用 | 合并的维度 | 结果 shape |
|---|---|---|
| `x3.flatten()` | 第 0、1、2 维 | `(24,)` |
| `x3.flatten(1)` | 第 1、2 维 | `(2, 12)` |
| `x3.flatten(0, 1)` | 第 0、1 维 | `(6, 4)` |

Table: shape 为 (2, 3, 4) 的 Tensor 用不同参数 flatten 的结果

`flatten(1)` 常用在卷积层和全连接层之间：保留第 0 维的样本数，把每个样本的通道和像素展成一个特征向量。

### 4. `unsqueeze()` 与 `squeeze()`：加减长度为 1 的维度

```python title='unsqueeze 与 squeeze：加减长度为 1 的维度'
x1 = x.unsqueeze(0)
print(x1.shape)             # torch.Size([1, 2, 3])
print(x1.squeeze(0).shape)  # torch.Size([2, 3])
```

`unsqueeze(dim)` 在新 shape 的第 `dim` 个位置插入一个长度为 1 的维度，原来从这个位置起的维度依次后移。`x` 的 shape 是 `(2, 3)`，`unsqueeze(0)` 把 1 插在最前面，得到 `(1, 2, 3)`。`squeeze(dim)` 是反向操作：第 `dim` 维的长度是 1 就把它删掉，不是 1 则原样返回。

长度为 1 的维度不增加元素，只是多套了一层：原来用两个下标 `x[i, j]` 取到的元素，现在要用三个下标，其中新维度上的下标只能是 0。把 1 插在三个不同位置，相当于在三个不同层次上套一层括号：

![unsqueeze 把长度为 1 的维度插在不同位置：unsqueeze(0) 把整个 2×3 套成一组，unsqueeze(1) 把每一行各自套成一组，unsqueeze(2) 把每个元素各自套成一组](/img/in-post/pytorch-tensor-unsqueeze-squeeze.svg)

| 调用 | 结果 shape | 原来的 `x[i, j]` 现在写成 |
|---|---|---|
| `x.unsqueeze(0)` | `(1, 2, 3)` | `y[0, i, j]` |
| `x.unsqueeze(1)` | `(2, 1, 3)` | `y[i, 0, j]` |
| `x.unsqueeze(2)` | `(2, 3, 1)` | `y[i, j, 0]` |

Table: shape 为 (2, 3) 的 x 在三个位置 unsqueeze 的结果

常见用途是凑出算子要求的维数：给单张图片补上 batch 维（`(C, H, W)` → `(1, C, H, W)`），或者给向量补一维以便广播。

`squeeze()` 不带参数时会删除**所有**长度为 1 的维度，结果的维数因此取决于输入 shape：

| 调用 | 结果 shape | 说明 |
|---|---|---|
| `x.squeeze(0)` | `(3, 1)` | 只删第 0 维 |
| `x.squeeze(1)` | `(1, 3, 1)` | 第 1 维长度是 3，不变 |
| `x.squeeze()` | `(3,)` | 长度为 1 的两个维度都被删掉 |

Table: shape 为 (1, 3, 1) 的 x 调用 squeeze 的结果

典型的问题是 batch 维：模型输出的 shape 是 `(batch, 1)`，`squeeze()` 平时得到 `(batch,)`，batch 恰好为 1 时却得到零维的 `()`，下游代码就会出错。写 `squeeze(1)` 明确指定要删的维度可以避免这种情况。


## 四、Stride 与 Storage Offset：下标落到哪一格

### 1. 什么是 stride？

对于一个 Tensor，stride 表示：

> **沿某个维度增加 1 时，底层存储位置需要前进多少个元素。**

```python title='一个 2×3 Tensor 的 shape 与 stride'
x = torch.arange(6).reshape(2, 3)

print(x.shape)    # torch.Size([2, 3])
print(x.stride()) # (3, 1)
```

`x[i, j]` 的存储位置是：

$$
\text{offset}(i, j) = \text{storage\_offset} + i \times \text{stride}[0] + j \times \text{stride}[1]
$$

`storage_offset` 是起点，也就是第一个元素在第几格，`x` 的起点是 0。读 `x[1, 2]` 时，从第 0 格出发，行下标 1 走 1 × 3 格，列下标 2 再走 2 × 1 格，落在第 5 格：

![读 x[1, 2] 的过程：从 storage_offset = 0 出发，i = 1 沿第 0 维走 1 × 3 格到第 3 格，j = 2 沿第 1 维走 2 × 1 格到第 5 格](/img/in-post/pytorch-tensor-stride-offset-walk.svg)

六个元素都按同一个公式计算：

| 元素 | 计算 | 底层位置 |
|---|---|---|
| `x[0, 0]` | 0 + 0 × 3 + 0 × 1 | 0 |
| `x[0, 1]` | 0 + 0 × 3 + 1 × 1 | 1 |
| `x[0, 2]` | 0 + 0 × 3 + 2 × 1 | 2 |
| `x[1, 0]` | 0 + 1 × 3 + 0 × 1 | 3 |
| `x[1, 1]` | 0 + 1 × 3 + 1 × 1 | 4 |
| `x[1, 2]` | 0 + 1 × 3 + 2 × 1 | 5 |

Table: 六个元素各自落在的底层位置

### 2. 连续排列的 stride 怎样算出来

行优先指一行接一行地放。一个 `2 × 3` 的行优先连续 Tensor：

```text title='一个 2×3 行优先连续 Tensor'
[[a, b, c],
 [d, e, f]]
```

底层存储是 `[a, b, c, d, e, f]`，对应 `shape = (2, 3)`、`stride = (3, 1)`。含义是：

- 行索引增加 1，需要跨过 3 个元素；
- 列索引增加 1，只需要跨过 1 个元素。

把 storage 的线性下标和逻辑格子放在一起看，每个格子里写的就是它落在 storage 的哪个位置：

![x：shape=(2, 3)、stride=(3, 1)：storage 是一维的 a..f，逻辑视图 x[i, j] 用 i·3 + j 算出物理位置；j 增 1 物理位置 +1，i 增 1 物理位置 +3](/img/in-post/pytorch-tensor-stride-2d.svg)

三维时多一层平面：

```python title='看三维 Tensor 的 stride'
x3 = torch.arange(24).reshape(2, 3, 4)
print(x3.stride())   # (12, 4, 1)
```

规则是从最后一维往前累乘。最后一维相邻的元素挨着放，stride 是 1；再往前，走一步要跨过后面各维的全部元素：

- `stride[2] = 1`
- `stride[1] = 4 × 1 = 4`，跨过一行 4 个数
- `stride[0] = 3 × 4 = 12`，跨过一个平面 12 个数

写成通式就是 `stride[i] = sizes[i+1] × stride[i+1]`。这个等式第六章判断能不能 `view` 时还会用到。读 `x3[1, 2, 3]` 时，1 × 12 + 2 × 4 + 3 × 1 = 23，是最后一格：

![x：shape=(2, 3, 4)、stride=(12, 4, 1)：i 选平面（+12）、j 选行（+4）、k 选列（+1），底层存储仍是 0..23 一条直线](/img/in-post/pytorch-tensor-stride-3d.svg)

### 3. 切片：换一个起点和步长

起点不一定是 0。从 `x` 里取一行、一列或一块，都不需要抄数据，只要从另一格开始、按另一种步长走：

```python title='四个切片的 shape、stride 与 storage_offset'
for s in (x[1], x[:, 1], x[:, 1:], x[:, ::2]):
    print(tuple(s.shape), s.stride(), s.storage_offset())
```

```text title='输出'
(3,) (1,) 3
(2,) (3,) 1
(2, 2) (3, 1) 1
(2, 2) (3, 2) 0
```

![四个切片都读 x 的 storage：x[1] 从第 3 格开始步长 1；x[:, 1] 从第 1 格开始步长 3，取第 1、4 格；x[:, 1:] 从第 1 格开始，取第 1、2、4、5 格；x[:, ::2] 从第 0 格开始，取第 0、2、3、5 格](/img/in-post/pytorch-tensor-and-memory-layout-slices-on-storage.svg)

**说明**：

- `x[1]` 固定了行，只剩列这一维：起点是 1 × 3 = 3，stride 只留列的 `(1,)`。
- `x[:, 1]` 固定了列，只剩行这一维：起点是 1 × 1 = 1，stride 只留行的 `(3,)`，所以两个数隔着 3 格。
- `x[:, 1:]` 两维都在，起点右移 1 格，stride 不变。
- `x[:, ::2]` 每隔一列取一个，列的 stride 从 1 变成 1 × 2 = 2。

这四个切片都没有自己的数据，它们是 `x` 的 **view**：共享同一个 Storage，只有 sizes、strides、storage_offset 是自己的。`shape` 因此不能单独说明一个 Tensor，要一起看 `x.shape`、`x.stride()` 和 `x.storage_offset()`。


## 五、只改元数据的操作

换一组 sizes、strides、storage_offset，就是换一种在同一块 Storage 上找格子的方法。以 `x` 为例，几个操作各改了什么：

| 操作 | sizes | strides | storage_offset | 做法 |
|---|---|---|---:|---|
| `x` 自己 | `(2, 3)` | `(3, 1)` | 0 | |
| `x[:, 1:]` | `(2, 2)` | `(3, 1)` | 1 | 起点右移，长度减 1 |
| `x.unsqueeze(0)` | `(1, 2, 3)` | `(6, 3, 1)` | 0 | 前面插入一个长度 1 |
| `x.transpose(0, 1)` | `(3, 2)` | `(1, 3)` | 0 | 两维对调 |

Table: 只改元数据的操作改了哪几个字段

这些操作新建一个 `TensorImpl` 就结束，耗时与元素数量无关。切片和加减维度前面已经讲过，本章讲换维。

### 1. `transpose()` 交换两个维度的 size 和 stride

```python title='transpose 只改 metadata：x 与 y 打印结果与 stride'
x = torch.arange(6).reshape(2, 3)
y = x.transpose(0, 1)

print(y)
# tensor([[0, 3],
#         [1, 4],
#         [2, 5]])

print(x.shape, x.stride())    # torch.Size([2, 3]) (3, 1)
print(y.shape, y.stride())    # torch.Size([3, 2]) (1, 3)
```

`transpose(dim0, dim1)` 的两个参数是要互换的两个维度的编号（从 0 开始，也可以用负数从后往前数，`-1` 是最后一维），顺序无关，`transpose(0, 1)` 和 `transpose(1, 0)` 相同。这里 `x` 只有两个维度，第 0 维是行、第 1 维是列，`transpose(0, 1)` 就是行列互换：`y[j, i]` 和 `x[i, j]` 是同一个元素，shape 从 `(2, 3)` 变成 `(3, 2)`。二维 Tensor 上它等价于 `x.t()` 和 `x.T`。

对更高维的 Tensor，`transpose` 仍然只交换指定的两个维度，其余维度不动。例如 shape 为 `(2, 3, 4)` 的 Tensor，`transpose(0, 2)` 得到 `(4, 3, 2)`，`transpose(1, 2)` 得到 `(2, 4, 3)`。

实现上，`transpose` 只是把 sizes 和 strides 里这两个位置的值各自对调，因此 `y` 通过新的 shape 和 stride 解释同一份数据：`x[i, j]` 落在 `i × 3 + j × 1`，`y[i, j]` 落在 `i × 1 + j × 3`。用同一份 storage 把两个视图画出来，可以看到 `y` 只是把 stride 的两个分量交换了，逐行读 `y` 时在 storage 里是跳着走的：

![x 与 y = x.t() 共享同一份 storage：x 的 stride (3, 1) 按逻辑顺序访问 0 1 2 3 4 5 连续；y 的 stride (1, 3) 访问 0 3 1 4 2 5 跳跃](/img/in-post/pytorch-tensor-transpose-shared-storage.svg)

### 2. `permute()` 重新排列多个维度

```python title='permute(2, 0, 1)：一次重排多个维度'
x3 = torch.arange(24).reshape(2, 3, 4)
y3 = x3.permute(2, 0, 1)

print(y3.shape)     # torch.Size([4, 2, 3])
print(y3.stride())  # (1, 12, 4)
```

`permute(*dims)` 的参数是一份完整的新维度顺序：有几个维度就要写几个参数，每个维度编号恰好出现一次；**第 i 个参数写的是新的第 i 维取自旧的哪一维**。`permute(2, 0, 1)` 读作：新的第 0 维是原来的第 2 维（长度 4），新的第 1 维是原来的第 0 维（长度 2），新的第 2 维是原来的第 1 维（长度 3），所以 shape 从 `(2, 3, 4)` 变成 `(4, 2, 3)`。

![permute(2, 0, 1) 的维度对应：y 的第 0、1、2 维分别取自 x 的第 2、0、1 维，每个维度的长度和 stride 跟着一起搬，shape 从 (2, 3, 4) 变成 (4, 2, 3)，stride 从 (12, 4, 1) 变成 (1, 12, 4)](/img/in-post/pytorch-tensor-permute-dims.svg)

和 `transpose` 一样，`permute()` 只是按这个顺序重新排列 sizes 和 strides，storage 不动。图里的 x、y 就是代码里的 `x3`、`y3`，元素的对应关系是 `y3[k, i, j] = x3[i, j, k]`。`transpose(0, 1)` 是 `permute` 的特例，三维时等价于 `permute(1, 0, 2)`。

图像数据常要在 NCHW（batch、channel、height、width）和 NHWC 之间换维，写法是 `x.permute(0, 2, 3, 1)`：N 留在第 0 维，H、W 前移，C 挪到最后。这只改下标的写法，像素在内存里的顺序没有变；要让内存里的顺序也变成 NHWC，见第六章讲 [`channels_last`](#7-layout的三个层次) 的一节。

### 3. 写 view 会改到原 Tensor

view 和原 Tensor 是同一块数据的两种读法，从一边写进去，另一边就能读到：

```python title='改 view 会改到原 Tensor'
x = torch.arange(6).reshape(2, 3)
y = x.t()           # x.transpose(0, 1) 的简写，共享 storage
z = x.clone()       # 抄一份，有自己的 storage

y[0, 1] = 100
print(x)
# tensor([[  0,   1,   2],
#         [100,   4,   5]])
print(z[1, 0])      # tensor(3)
```

`y[0, 1]` 的位置是 0 × 1 + 1 × 3 = 3，`x[1, 0]` 的位置是 1 × 3 + 0 × 1 = 3，是同一格。`z` 的 storage 是 `clone()` 时新分配的，不受影响：

![通过转置视图写入：y[0, 1] = 100 写在 x 和 y 共享的 storage 第 3 格，x[1, 0] 随之变成 100；z = x.clone() 有自己的 storage，仍是 3](/img/in-post/pytorch-tensor-and-memory-layout-write-through-transposed-view.svg)

> [!NOTE] Java 经验参照：视图
> Java 数组本身没有视图：`Arrays.copyOfRange()` 是拷贝，要共享底层数据得另用一层抽象，例如 `ByteBuffer.slice()` / `duplicate()` 或 `List.subList()`，对它们写入同样会透到原数据。PyTorch 里视图是默认行为——切片、`view()`、`transpose()` 返回的都是共享 Storage 的 Tensor，返回值的类型也看不出它是不是视图，要独立副本必须显式 `clone()`。


## 六、view、contiguous 与 reshape：什么时候必须拷贝

transpose 是换一种找法，找法总能换成。改形状不一定：有些目标形状在现有的 storage 上找不出对应的 stride，只能把数据重新抄一遍。本章回答什么时候能换、什么时候必须抄。

### 1. `view()` 只换 sizes 和 strides

`view(*shape)` 的参数和 `reshape()` 一样是目标 shape，同样支持一个 `-1`。它从不拷贝，只为新形状算出一组 strides，继续用原来的 Storage 和 offset：

```python title='view 成功：同一块 storage，换一组 strides'
flat = torch.arange(6)
x = flat.view(2, 3)

print(flat.stride(), x.stride())   # (1,) (3, 1)
```

![flat 与 x = flat.view(2, 3) 共享同一块 storage：flat 按 stride (1,) 读成一行六个，x 按 stride (3, 1) 读成两行三列](/img/in-post/pytorch-tensor-and-memory-layout-flat-and-matrix-share-storage.svg)

反过来把 `x` 压平，`x.view(6)` 也成功。对转置后的 `y` 做同一件事就报错：

```python title='转置后 view(6) 报错'
y = x.transpose(0, 1)
y.view(6)
```

```text title='报错'
RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
```

`y.view(6)` 的结果只有一个维度，也就只有一个 stride：从第 k 个元素到第 k+1 个，每次必须跨同样多格。把 `y` 按逻辑顺序读一遍，看看实际跨了多少：

| 结果的下标 k | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| 对应的 y 元素 | y[0,0] | y[0,1] | y[1,0] | y[1,1] | y[2,0] | y[2,1] |
| storage 位置 | 0 | 3 | 1 | 4 | 2 | 5 |
| 与前一个的差 | — | +3 | −2 | +3 | −2 | +3 |

Table: 转置后的 y 按逻辑顺序读，storage 位置的步长不是常数

+3 和 −2 交替出现，没有哪一个 stride 能表达，所以 `view` 报错。

### 2. 哪些相邻维度能并成一块

维度多了之后，不用逐个元素列表，看 sizes 和 strides 就能判断。

#### 2.1 判断规则

改形状可以拆成两种动作：

- **拆一个维度**：总能做到。长度 4、stride 为 s 的一维拆成 `(2, 2)`，stride 写成 `(2s, s)`，读的还是那四格。
- **并两个相邻维度**：要看条件。并完只剩一个 stride，所以内层走完一轮、进到下一轮的那一步，必须和内层自己的步长一样。

内层有 `sizes[i+1]` 个元素，步长是 `strides[i+1]`。第 `i` 维加 1，相当于内层从头走满 `sizes[i+1]` 步，于是条件是：

$$
\text{strides}[i] = \text{sizes}[i+1] \times \text{strides}[i+1]
$$

![相邻两维能不能并成一维的通用规则：strides[i] 等于 sizes[i+1] 乘 strides[i+1] 时，内层走完到下一轮的跨度仍是 s，能并；不相等时跨度变了，不能并](/img/in-post/pytorch-tensor-and-memory-layout-merge-rule-principle.svg)

从最后一维往前逐对检查，能并的并到一起，整个 Tensor 就分成了几**块**。`view` 能不能成功只看一条：**新形状的每一维都落在某一块之内，可以把一块随意拆开，但不能横跨两块**。报错信息里的 “spans across two contiguous subspaces” 说的就是横跨两块。长度为 1 的维度不影响寻址，检查时跳过。

#### 2.2 二维：四个例子

| Tensor | sizes | strides | 检查 | 块数 | `view(-1)` |
|---|---|---|---|---:|---|
| `x` | `(2, 3)` | `(3, 1)` | 3 = 3 × 1 | 1 | 成功，stride `(1,)` |
| `y = x.t()` | `(3, 2)` | `(1, 3)` | 1 ≠ 2 × 3 | 2 | 报错 |
| `x[:, 1:]` | `(2, 2)` | `(3, 1)` | 3 ≠ 2 × 1 | 2 | 报错 |
| `torch.arange(12).view(2, 6)[:, ::2]` | `(2, 3)` | `(6, 2)` | 6 = 3 × 2 | 1 | 成功，stride `(2,)` |

Table: 四个二维 Tensor 的两维能否并成一块

第三行中间缺了一列，读完 1、2 之后要跳过第 3 格才到 4，步长从 1 变成 2。第四行也缺列，但缺得均匀，读到的位置是 0 2 4 6 8 10，步长处处是 2，所以仍是一块。

`y` 虽然有两块，`view` 也不是全都失败：`y.view(3, 1, 2)` 没有横跨两块，得到 stride `(1, 6, 3)`。

#### 2.3 三维：两个失败，一个成功

```python title='转置后的三维 Tensor：三次 view 与一次 reshape'
t = torch.arange(24).reshape(2, 3, 4).transpose(0, 1)
print(t.shape, t.stride())       # torch.Size([3, 2, 4]) (4, 12, 1)

for shape in [(3, 8), (6, 4), (3, 2, 2, 2)]:
    try:
        print(shape, t.view(*shape).stride())
    except RuntimeError:
        print(shape, "view 失败")

print(t.reshape(3, 8).stride())  # 能得到结果，但抄了一份
```

```text title='输出'
torch.Size([3, 2, 4]) (4, 12, 1)
(3, 8) view 失败
(6, 4) view 失败
(3, 2, 2, 2) (4, 12, 2, 1)
(8, 1)
```

先分块：第 1、2 维，12 ≠ 4 × 1，不能并；第 0、1 维，4 ≠ 2 × 12，不能并。三个维度各自成一块，元素数从后往前是 4、2、3。

![t 的 shape 是 (3, 2, 4)、stride 是 (4, 12, 1)：view(3, 8) 要并第 1、2 维，从 3 到 12 跨了 9 格，失败；view(6, 4) 要并第 0、1 维，步长在 +12 和 −8 之间变，失败；view(3, 2, 2, 2) 只拆第 2 维，成功](/img/in-post/pytorch-tensor-and-memory-layout-merge-rule-three-dims.svg)

PyTorch 从最后一块开始，用新形状从后往前的维度去凑满它，凑满了再凑前一块：

| 目标形状 | 第一块：4 个元素，stride 1 | 第二块：2 个元素，stride 12 | 第三块：3 个元素，stride 4 | 结果 |
|---|---|---|---|---|
| `(3, 8)` | 取 8，超过 4 | | | 失败 |
| `(6, 4)` | 取 4，凑满，stride 1 | 取 6，超过 2 | | 失败 |
| `(3, 2, 2, 2)` | 取 2、再取 2，凑满，stride 依次为 1、2 | 取 2，凑满，stride 12 | 取 3，凑满，stride 4 | 成功，`(4, 12, 2, 1)` |

Table: 三个目标形状逐块凑数的过程

> [!NOTE] 多头注意力里的 transpose、contiguous、view
> 把 `t` 的三维看成 token、头、头内特征：3 个 token，2 个头，每头 4 个特征。算完注意力后要把每个 token 的两个头拼回 8 个特征，正是 `t` → `(3, 8)`。这两维不能并，所以代码写成 `.transpose(1, 2).contiguous().view(B, T, C)`（多一个 batch 维 B）：先抄成连续的，再改形状。

### 3. 什么是 contiguous？

**contiguous**（连续）指按逻辑顺序逐个读元素，读到的 storage 位置是一格挨一格的。用上一节的话说：所有维度并成一块，而且最内层的步长是 1。也就是 strides 恰好等于第四章从最后一维往前累乘出来的那一组。

| Tensor | 按逻辑顺序读到的位置 | `is_contiguous()` | `view(-1)` |
|---|---|---|---|
| `x` | 0 1 2 3 4 5 | True | 成功 |
| `x[1]` | 3 4 5 | True | 成功 |
| `torch.arange(12).view(2, 6)[:, ::2]` | 0 2 4 6 8 10 | False | 成功 |
| `y = x.t()` | 0 3 1 4 2 5 | False | 报错 |

Table: 连续与能否 view(-1) 的关系

**说明**：

- 起点不影响连续性：`x[1]` 从第 3 格开始，仍是连续的。
- 连续的 Tensor 只有一块，元素总数对得上的任何形状都能 `view`。
- 不连续不等于一定不能 `view`，第三行就是例子。`view` 看的是分块，不是 `is_contiguous()`。

### 4. `contiguous()` 抄了什么

```python title='contiguous() 得到连续副本'
y = x.t()
z = y.contiguous()

print(z.shape, z.stride())   # torch.Size([3, 2]) (2, 1)
print(z.is_contiguous())     # True
print(z.view(6))             # tensor([0, 3, 1, 4, 2, 5])
```

如果原 Tensor 已经连续，`contiguous()` 直接返回自身；如果不连续，它会分配新的 Storage，并按照逻辑顺序复制数据：

![y.contiguous()：按 y 的逻辑顺序 0 → 3 → 1 → 4 → 2 → 5 逐个读出，抄进一块新 storage，新 Tensor 的 stride 变成 (2, 1)、逻辑顺序等于物理顺序](/img/in-post/pytorch-tensor-contiguous-copy.svg)

抄完之后 `z` 只有一块，`view(6)` 就能成功。它不是给 Tensor 设置一个标志，每次调用都可能是一次完整的数据拷贝。

> [!NOTE] clone() 不保证结果连续
> `clone()` 默认保留原来的排列：`x.t().clone()` 有自己的 storage，stride 仍是 `(1, 3)`，仍然不连续。需要连续的副本时用 `contiguous()`。

### 5. `reshape()`：先试 view，不行再抄一份

`reshape()` 把前两节的判断合在一起。去掉稀疏等分支，源码（[`reshape`](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/TensorShape.cpp#L2035-L2072)）是这样：

```cpp title='reshape 的主要步骤（节选）'
// 推出 -1
DimVector shape = infer_size_dv(proposed_shape, self.numel());
// 按分块规则算新 strides
auto stride = at::detail::computeStride(self.sizes(), self.strides(), shape);
if (stride.has_value()) {
  // 算得出：返回共享数据的 view
  return self._reshape_alias(shape, stride.value());
}
// 算不出：抄成连续的一份，再改形状
return at::_unsafe_view(self.clone(at::MemoryFormat::Contiguous), shape);
```

`view()` 用的是同一个 `computeStride`，区别只在算不出时报错。下图左边是连续的 `x`，`reshape(6)` 只换了一套 metadata；右边是 `y`，只能新分配一块 storage，按逻辑顺序抄过去：

![reshape(6) 的两种结果：连续的 x 返回共享 storage 的 view；转置得到的 y 不连续，按逻辑顺序 0 3 1 4 2 5 拷贝进新 storage](/img/in-post/pytorch-tensor-reshape-view-or-copy.svg)

是否共享，比较两者的 Storage 就知道：

```python title='验证 reshape 是否共享 Storage'
def same_storage(a, b):
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()

print(same_storage(x, x.reshape(6)))   # True
print(same_storage(y, y.reshape(6)))   # False
```

比较的是 Storage 的首地址，不是 `x.data_ptr()`：后者指向 Tensor 的第一个元素，`x[1]` 与 `x` 共享 Storage，但 `data_ptr()` 差 3 个元素。

`flatten()` 内部调用 `reshape()`，所以同样是能共享就共享，不能就复制。需要保证不发生拷贝时写 `view()`，做不到会立刻报错。

### 6. 连续与不连续的访存差别

形状相同的两个 Tensor，stride 不同，读内存的顺序就不同，这是性能差别的一个来源。

#### 6.1 连续为什么省

CPU 从内存取数不是一次取一个，而是一次取一条**缓存行**（cache line），常见大小是 64 字节，正好装 64 ÷ 4 = 16 个 float32。取来的 16 个数用上几个，就看下一步要读的数在不在里面：

![读 (1024, 1024) 的 float32 矩阵：按行读时步长 4 字节，1 条缓存行的 16 个数全部用上；按列读时步长 4096 字节，每条缓存行只用 1 个数](/img/in-post/pytorch-tensor-and-memory-layout-cache-line-row-vs-column.svg)

按行读，每 16 个数取一条缓存行；按列读，每个数都落在不同的缓存行里。读完一列要碰 1024 条缓存行，共 64 KB，超过了常见的 32 KB 或 48 KB 一级缓存，回头读下一列时，前面取来的多半已经被换出，又得重取。

连续布局还便于一条向量指令加载一整段数据；GPU 上也是相邻线程访问相邻地址时，多次访存才能合并。

#### 6.2 不连续不一定慢

上面的损失来自跳着读，而不是来自 `is_contiguous()` 为 False。`y = x.t()` 不连续，但它的六个数仍然占满连续的六格，只要按存储顺序读就不跳。PyTorch 的逐元素算子就是这样做的：它们共用一个遍历工具 TensorIterator，先按 stride 从小到大排好维度，再开始遍历，结果也按同样的顺序存放：

```python title='对转置 view 做逐元素运算，结果沿用它的 stride'
print((y + 1).stride())   # (1, 3)
```

真正吃亏的是没法不跳的情形：

- 切片留下了空洞，例如从很宽的矩阵里只取一列；
- 两个输入的排列方向相反，例如 `y + z`（`y` 的 stride 是 `(1, 3)`，`z` 是 `(2, 1)`），按谁的顺序走，另一个都要跳着读；
- 算子本身要求按逻辑顺序逐行读。

#### 6.3 要不要先 `contiguous()`

`contiguous()` 自己就要把数据完整地读一遍、写一遍，还多占一份内存。判断的依据是后面要用几次：只用一次，直接算；后面要反复按逻辑顺序读，或者要 `view`，先抄一次才划算。怎样测量见[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)。

### 7. 「layout」的三个层次

“布局 / layout”这个词有三种用法，读源码和报错信息时要分清：

| 层次 | 在 PyTorch 里的名字 | 取值 | 回答什么问题 |
|---|---|---|---|
| **口语里的布局** | 本文说的"物理布局" | 由 `stride` + `storage_offset` 决定 | 逻辑下标怎么映到存储位置；`is_contiguous()` 只回答"是不是行优先连续"这一个具体问题 |
| **memory format** | `torch.contiguous_format` / `torch.channels_last` / `torch.preserve_format` | `x.to(memory_format=torch.channels_last)` | 对**同样是 strided** 的 Tensor，四维图像 `[N, C, H, W]` 在内存里按 NCHW 还是 NHWC 排——卷积 Kernel 对后者更快；它也是一种 stride 模式，`is_contiguous(memory_format=...)` 可以按它检查 |
| **`torch.layout`** | `x.layout` 属性 | `torch.strided`（默认）、`torch.sparse_coo`、`torch.sparse_csr`、`torch.jagged`（nested）、`torch._mkldnn` | 数据**根本不按 stride 组织**的情形：稀疏矩阵只存非零元素的坐标和值，nested 存变长序列。`stride()` 在这里没有普通含义：CSR 直接报错，COO 返回全 0，jagged 的结果里带着表示变长维度的符号（如 `(3*j0, 3, 1)`） |

Table: "layout" 一词的三个层次：口语的物理布局、memory format、torch.layout

memory format 和 `permute` 容易混淆。取一张 3 通道、2 × 2 像素的图片，`img.to(memory_format=torch.channels_last)` 与 `img.permute(0, 2, 3, 1)` 都和 NHWC 有关，做的事正好相反：

![同一张图片的三种写法：默认布局 stride (12, 4, 2, 1)；channels_last 的 shape 不变、stride 为 (12, 1, 6, 3)，storage 重排成 0 4 8 1 5 9 2 6 10 3 7 11；permute 的 shape 变成 (1, 2, 2, 3)、stride 为 (12, 2, 1, 4)，storage 不变](/img/in-post/pytorch-tensor-and-memory-layout-channels-last-vs-permute.svg)

- `channels_last`：shape 仍是 `(N, C, H, W)`，下标写法不变，数据在内存里抄成一个像素的三个通道挨在一起。
- `permute(0, 2, 3, 1)`：shape 变成 `(N, H, W, C)`，下标写法变了，内存里的数据没有动。

本文讨论的 stride、view、contiguous 都以 `layout == torch.strided` 为前提。


## 七、Broadcasting：stride 为 0

前面几章里 stride 都不是 0。stride 为 0 时，下标增加而位置不动，几个逻辑位置读的是同一格，形状就能在不复制数据的情况下变大。

### 1. 为什么需要广播

```python title='(2, 3) 与 (3,) 相加：广播'
x = torch.arange(6).reshape(2, 3)
b = torch.tensor([10, 20, 30])

print(x + b)
# tensor([[10, 21, 32],
#         [13, 24, 35]])
```

逐元素相加要求两边每个位置一一对应，`(2, 3)` 有 6 个位置、`(3,)` 只有 3 个，不能直接对。最直白的办法是把 `b` 抄两份拼成 `(2, 3)` 再加，多占一份内存、多一次拷贝。广播不抄数据：让第 0 行和第 1 行都去读 `b` 的那 3 格。

![x + b 的逐格计算：b 按 shape (2, 3)、stride (0, 1) 读取，两行都读到 10 20 30，结果是 10 21 32 和 13 24 35；b 的 storage 只有 3 格](/img/in-post/pytorch-tensor-and-memory-layout-broadcast-add-values.svg)

### 2. 对齐规则

两个 shape 从最后一维开始向前对齐，每一对长度满足下面一条就兼容：

- 两者相等；
- 其中一个为 1；
- 其中一个 Tensor 没有这一维（当作 1）。

结果取两者中不为 1 的那个长度。

| 左边 | 右边 | 从后往前比较 | 结果 |
|---|---|---|---|
| `(2, 3)` | `(3,)` | 3 与 3 相等；2 与缺失 | `(2, 3)` |
| `(2, 3)` | `(2, 1)` | 3 与 1；2 与 2 相等 | `(2, 3)` |
| `(2, 1)` | `(3,)` | 1 与 3；2 与缺失 | `(2, 3)` |
| `(2, 3)` | `(2,)` | 3 与 2，不兼容 | 报错 |

Table: 广播对齐的四个例子

缺的维度只会补在**前面**：`(3,)` 是一维的，对齐时当作 `(1, 3)`，即一行三列。想把它当成三行一列，要自己写 `b.unsqueeze(1)` 得到 `(3, 1)`。

### 3. 广播等于 `unsqueeze` 加 `expand`

`x + b` 这次广播可以手写成两个操作，都只改元数据：

```python title='广播 = unsqueeze 补维 + expand 扩展'
b1 = b.unsqueeze(0)      # 第一步补维：shape (3,) → (1, 3)，stride (1,) → (3, 1)
b2 = b1.expand(2, 3)     # 第二步扩展：shape (1, 3) → (2, 3)，stride (3, 1) → (0, 1)

print(torch.equal(x + b, x + b2))   # True：与自动广播结果相同
print(same_storage(b, b2))          # True：仍是 b 那 3 格
```

`expand(*shape)` 的参数是目标 shape，只能把长度为 1 的维度变长（或在最前面添新维度），做法是让这一维的 stride 为 0；不想改的维度可以写 `-1`。通用的过程如下，图里的 y 就是代码里的 `b`：

![y.expand(2, 3)：第一步右对齐把 (3,) 补成 (1, 3)，等于 y.unsqueeze(0)；第二步造一个 shape=(2, 3)、stride=(0, 1) 的视图，两行都指向 y 的三个元素，不分配新 storage](/img/in-post/pytorch-tensor-expand-stride-zero.svg)

> [!NOTE] x + b 内部没有调用 unsqueeze 和 expand
> 上面是等价写法。自动广播在遍历元素之前直接算出同样的 shape 和 stride，不创建新的 Tensor：
>
> - 结果的 shape 由 [`infer_size_impl`](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/ExpandUtils.cpp#L16-L45) 从最后一维往前逐维比较得到，缺的维度当作长度 1；
> - 每个输入的 stride 由 [`TensorIteratorBase::compute_strides`](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/TensorIterator.cpp#L1258-L1279) 填写，缺的维度、长度为 1 而结果不为 1 的维度都填 0。
>
> 手写的 `expand` 走 [`inferExpandGeometryImpl`](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/ExpandUtils.cpp#L64-L117)，同样把缺的维度当作长度 1，所以 `b.expand(2, 3)` 不必先 `unsqueeze`。

### 4. `expand()` 与 `repeat()`

```python title='expand 与 repeat 的对比'
c = torch.tensor([[1], [2]])

e = c.expand(2, 3)    # 参数是目标 shape
r = c.repeat(1, 3)    # 参数是每一维重复几次

print(torch.equal(e, r))         # True：都是 [[1, 1, 1], [2, 2, 2]]
print(e.stride(), r.stride())    # (1, 0) (3, 1)
```

| 操作 | storage | 语义 |
|---|---|---|
| `expand()` | 仍是原来的 2 格 | 扩展的维度 stride 为 0，重复读同一格 |
| `repeat()` | 新的 6 格 | 把数据真的抄了几遍 |

Table: expand() 与 repeat() 的存储语义

`expand()` 的结果适合读，不适合原地写，因为几个逻辑位置对应同一格：

```python title='对 expand 的结果原地写'
torch.ones(3).expand(2, 3).add_(1)
```

```text title='报错'
RuntimeError: unsupported operation: more than one element of the written-to tensor refers to a single memory location. Please clone() the tensor before performing the operation.
```

### 5. 广播报错怎么查

```python title='(2, 3) 与 (2,) 不能广播'
w = torch.tensor([100, 200])   # 想给每一行加一个数
x + w
```

```text title='报错'
RuntimeError: The size of tensor a (3) must match the size of tensor b (2) at non-singleton dimension 1
```

报错指出了比较失败的那一维：第 1 维上，a 的长度是 3，b 的长度是 2。`w` 有两个数，本意是每行一个，但对齐从最后一维开始，拿它去对了列。把它变成两行一列就对上了：

```python title='补一维之后按行广播'
print(x + w.unsqueeze(1))
# tensor([[100, 101, 102],
#         [203, 204, 205]])
```

排查时把两边的 `shape` 都打印出来，从右往左逐维比较。更难发现的是不报错的情形：`(3, 1)` 与 `(3,)` 相加得到 `(3, 3)`，而不是 3 个数；算 loss 时预测值和标签各多一维、少一维，就会这样。


## 八、dtype：如何解释每个元素

### 1. dtype 决定字节数、范围和精度

找到一格之后，还要知道怎样把里面的二进制读成一个数。浮点数由三部分组成：符号位、指数位（决定能表示多大、多小）、尾数位（决定能分辨多细）。

| dtype | 字节数 | 指数位 + 尾数位 | 最大值 | 1 附近的间隔 |
|---|---:|---|---:|---:|
| `float64` | 8 | 11 + 52 | 1.8 × 10³⁰⁸ | 2.2 × 10⁻¹⁶ |
| `float32`（默认） | 4 | 8 + 23 | 3.4 × 10³⁸ | 1.2 × 10⁻⁷ |
| `bfloat16` | 2 | 8 + 7 | 3.4 × 10³⁸ | 0.0078 |
| `float16` | 2 | 5 + 10 | 65504 | 0.00098 |

Table: 四种浮点 dtype 的范围与精度，数值来自 torch.finfo 的 max 与 eps

常用的还有 `int64`（整数的默认类型，8 字节）、`int32`（4 字节）和 `bool`（1 字节）。dtype 不只影响数值，也影响显存、内存带宽，以及算子会选到哪个 Kernel。

### 2. FP16 与 BF16

两者都是 16 bit，位分配不同：

![FP32 / FP16 / BF16 的位布局：FP32 是 1 + 8 + 23，FP16 是 1 + 5 + 10，BF16 是 1 + 8 + 7；BF16 的 16 位就是 FP32 的高 16 位，转换时按低 16 位舍入](/img/in-post/pytorch-tensor-float-bit-layouts.svg)

同样的 16 位，FP16 多给尾数，BF16 多给指数。取两个数试一下，一个考范围，一个考精度：

| 计算 | FP16 | BF16 | 说明 |
|---|---|---|---|
| 300 × 300，真值 90000 | `inf` | 90112 | FP16 最大只到 65504，溢出；BF16 装得下，但只能取到附近的 90112 |
| 把 1.001 存进去 | 1.0009765625 | 1.0 | FP16 在 1 附近的间隔是 0.00098，分得清；BF16 的间隔是 0.0078，存成了 1 |

Table: 同一个数在 FP16 与 BF16 里的结果

所以字节数减半的代价有两种：FP16 容易溢出或下溢，BF16 容易把小的差别抹掉。训练时激活值和梯度的大小跨度很大，BF16 通常更稳；FP16 训练要配合 loss scaling（把 loss 放大再求梯度，避免小梯度变成 0），见[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)。

> [!NOTE] FP32 转 BF16 不是砍掉低 16 位
> `x.to(torch.bfloat16)` 按**最近偶数舍入**，低 16 位大于一半时会向上进位。例：`1.005` 的 FP32 尾数低 16 位超过一半，转 BF16 得 `1.0078125`（`1 + 2^-7`），直接截断则会得到 `1.0`。

> [!NOTE] 存储用的 dtype 与计算用的 dtype
> 输入和输出是 FP16 / BF16 时，矩阵乘法内部仍可能用更高精度累加乘积，最后才舍入成输出的 dtype。分析数值误差时，输入、累加、输出三处的精度要分开看。

### 3. dtype promotion

不同 dtype 的 Tensor 一起运算时，结果的类型由参与者的 dtype 和它们的**类别**决定：

1. 参与者分三类，优先级从高到低：有维度的 Tensor、零维 Tensor、Python 标量。每一类内部先取能同时容纳各输入的 dtype，例如两个都有维度的 `float32` 与 `float64` 得 `float64`，`float16` 与 `bfloat16` 谁也容不下谁，得 `float32`。
2. 低优先级的一类只有在“大类”更高时才改变结果，大类的顺序是布尔 < 整数 < 浮点 < 复数。

```python title='低优先级的参与者只在大类更高时改变结果'
f32 = torch.ones(3)                      # 有维度，float32
i64 = torch.ones(3, dtype=torch.int64)   # 有维度，int64
s64 = torch.tensor(1.0, dtype=torch.float64)   # 零维，float64

print((f32 + s64).dtype)   # torch.float32：同为浮点，零维的 float64 不改变结果
print((i64 + 1.5).dtype)   # torch.float32：整数遇到浮点标量，取默认浮点类型
print((i64 + 1).dtype)     # torch.int64：大类相同，标量不改变结果
```

更多组合：

| 表达式 | 结果 dtype | 原因 |
|---|---|---|
| `float32` 有维度 + `float64` 有维度 | `float64` | 同一类，取两者中更高的 |
| `float32` 有维度 + `float64` 零维 | `float32` | 零维优先级低，大类又相同 |
| `int64` 有维度 + `1.5` | `float32` | 大类从整数升到浮点，取默认浮点类型 |
| `int64` 有维度 + `float16` 有维度 | `float16` | 大类取浮点，不看 int64 有 8 字节 |
| `float16` 有维度 + `bfloat16` 有维度 | `float32` | 谁也容不下谁 |
| `float32` 矩阵 `@` `float64` 矩阵 | 报错 | 矩阵乘法不做提升 |

Table: dtype promotion 的六种组合

device 不参与这个规则；autocast 是另一套机制，它在算子执行之前转换输入的 dtype。工程中拿不准时，用上面这种小例子打印出来确认。

> [!NOTE] Java 经验参照：类型不匹配在什么时候暴露
> 写 Java 时，`float[]` 和 `double[]` 是两个类型，`float + double` 提升为 `double` 由编译器按语言规范确定，传错类型在编译期就报出来。Tensor 的静态类型都是 `torch.Tensor`，dtype 是运行时属性，类型提升在每次算子调用时才计算；dtype 不一致的代码要到运行时才表现出来——结果的 dtype 变了、数据区大小跟着变，或者算子直接报错。习惯了靠编译器把关的读者，需要在关键位置自己断言 dtype。

### 4. dtype 转换写进新的 Storage

```python title='int64 转 float32：新的一份数据'
x = torch.arange(6).reshape(2, 3)
f = x.to(torch.float32)

print(same_storage(x, f))                                          # False
print(x.untyped_storage().nbytes(), f.untyped_storage().nbytes())  # 48 24
```

每个元素的二进制表示都变了，字节数从 6 × 8 变成 6 × 4，所以必须写一份新的。这与 `view()` 只改 metadata 不同。


## 九、Device：数据到底在哪里执行

### 1. 模型和输入要分别搬

```python title='CPU Tensor 用 .to("cuda") 搬到 GPU'
cpu_x = torch.randn(2, 3)
gpu_x = cpu_x.to("cuda")

print(cpu_x.device)  # cpu
print(gpu_x.device)  # cuda:0
```

算子要求所有输入在同一个设备上，所以模型和输入都要搬：

```python title='模型与输入都搬到 cuda'
model = model.to("cuda")
inputs = inputs.to("cuda")
outputs = model(inputs)
```

`device` 是每个 Tensor 自己的字段。`model.to("cuda")` 只处理模型登记过的参数和 buffer，之后传入的输入是另一个 Tensor，没有人替它搬。

> [!NOTE] Module.to() 改自己，Tensor.to() 返回新的
> `model.to("cuda")` 原地更换模型里的参数，不接返回值也生效；`inputs.to("cuda")` 返回一个新 Tensor，原来的 `inputs` 仍在 CPU 上，只写这一句而不接返回值等于没搬。`Module.to()` 怎样遍历参数见[《nn.Module——登记、遍历与调用》](/pytorch-nn-module-registration-traversal-and-call.html)。

> [!NOTE] Java 经验参照：设备与堆外内存
> Java 数组在 JVM 堆上；`ByteBuffer.allocateDirect()` 分配的堆外内存不在 GC 堆里，但仍是主机内存，CPU 可以直接读写。CUDA Tensor 的 Storage 在显存里，CPU 上的代码不能直接解引用它的数据指针，读一个值也要先做一次设备到主机的拷贝。所以 `device` 是每个 Tensor 自带的属性，不同设备的 Tensor 一起运算时 PyTorch 不会替你搬运，而是报错。

### 2. `.to()` 的两个维度

`.to()` 既可以改变 device，也可以改变 dtype：

```python title='.to() 同时改 device 与 dtype'
x = x.to(device="cuda", dtype=torch.float16)
```

这两个变化都可能需要新的数据存储：

- CPU → CUDA：设备间拷贝
- float32 → float16：dtype 转换，写进新的存储

如果目标 device 和 dtype 与当前一致，`.to()` 直接返回 `self`，不复制；要强制得到一份副本，传 `copy=True`。

### 3. CPU 到 GPU 的数据搬运

训练数据从磁盘读进 CPU 内存，再拷到显存（H2D），然后才能被 Kernel 使用。CPU 内存分两种：普通的 pageable 内存可能被操作系统换出，pinned（页锁定）内存不会，GPU 可以直接从里面取数。`pin_memory` 和 `non_blocking` 两个开关决定哪一步 CPU 必须等、哪一步可以立即返回：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：CPU 到 GPU 的数据搬运：pin_memory 与 non_blocking 决定 H2D 拷贝是同步点还是异步 DMA
flowchart TB
    DISK["磁盘 / 数据集文件"]
    PAGE["<b>CPU pageable 内存</b><br/>DataLoader worker 进程读取、预处理"]
    PIN["<b>CPU pinned 内存</b><br/>• 页锁定，不会被换出<br/>• pin_memory=True 时由 DataLoader 主进程拷入"]
    H2D_SYNC["<b>H2D 拷贝：（近乎）同步</b><br/>• 来源是 pageable 内存，或 non_blocking=False<br/>• pageable：先搬进驱动的 pinned 中转区，CPU 等这一步<br/>• non_blocking=False：CPU 等整个拷贝，是同步点"]
    H2D_ASYNC["<b>H2D 拷贝：异步 DMA</b><br/>• pinned 来源 + non_blocking=True<br/>• CPU 立即返回，拷贝排入当前 CUDA stream<br/>• 要与计算重叠还需另一条 stream，见《性能优化与调试》"]
    GPU["GPU 显存中的 batch Tensor"]
    KERNEL["<b>Kernel 执行</b><br/>• 同一 stream 上按序排队，自动等拷贝完成<br/>• CPU 不需要等待"]
    IMPLICIT["<b>隐式同步点</b><br/>• .item()、print(tensor)、.cpu()<br/>• 会让 CPU 等待 stream 上全部工作完成<br/>• 把异步拷贝的收益吃掉"]

    DISK --> PAGE
    PAGE -->|"pin_memory=True<br/>(主机内再拷一次)"| PIN
    PAGE -->|"pin_memory=False"| H2D_SYNC
    PIN -->|"non_blocking=False"| H2D_SYNC
    PIN -->|"non_blocking=True"| H2D_ASYNC
    H2D_SYNC --> GPU
    H2D_ASYNC --> GPU
    GPU --> KERNEL
    KERNEL -.-> IMPLICIT

    classDef sync fill:#fde2e2,stroke:#c0392b;
    classDef async fill:#e3f4e1,stroke:#2e7d32;
    classDef mem fill:#eef3fb,stroke:#3b6ea5;
    class H2D_SYNC,IMPLICIT sync;
    class H2D_ASYNC async;
    class PAGE,PIN,GPU mem;
```

来源是 pinned 内存、又写了 `non_blocking=True` 时，拷贝排进当前 CUDA stream（一条按提交顺序执行的任务队列），CPU 立即返回。省下的是 CPU 的等待：这次拷贝和同一条 stream 上的计算仍然先后执行。DataLoader 怎样产生 pinned 内存见[《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html)，怎样让拷贝与计算同时进行见[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)。

### 4. Device mismatch

常见错误是：

```text title='Device mismatch 的典型报错'
Expected all tensors to be on the same device
```

排查时同时打印：

```python title='排查时同时打印模型、输入、标签的 device'
print(next(model.parameters()).device)
print(inputs.device)
print(targets.device)
```

还要检查：

- 模型内部动态创建的 Tensor；
- `register_buffer()` 注册的状态；
- loss 函数内部的权重；
- hidden state 和 mask；
- checkpoint 加载后的设备位置。

### 5. Meta Device 不是普通计算设备

Meta Tensor 只有逻辑视图、没有数据：它携带本文讨论过的全部元数据——`shape`、`stride`、`storage_offset`、`dtype`、`device`、`layout`、`requires_grad`——唯独不分配数据区。

对照前面的 `TensorImpl` / `StorageImpl` 对象图，要分清三层：`TensorImpl`（元数据）、`StorageImpl`（记录字节数和数据指针的对象）、`data_ptr_` 指向的数据区（真正放数字的那段内存）。Meta Tensor 的前两层都在，`TensorImpl` 的 `storage_` 照常指向一个 `StorageImpl`，这个 `StorageImpl` 也照常记着 `size_bytes_ = 24`；缺的只是第三层——它的 `data_ptr_` 是空指针，没有任何数据区：

```python title='meta device 上的 Tensor：有全部元数据，没有数据'
with torch.device("meta"):
    x = torch.empty(2, 3)

print(x.shape, x.stride(), x.dtype, x.device)   # torch.Size([2, 3]) (3, 1) torch.float32 meta
print(x.untyped_storage().nbytes())              # 24：StorageImpl 对象存在，记着"该有 24 字节"
print(x.data_ptr())                              # 0：StorageImpl 的 data_ptr_ 是空指针，数据区没有分配
x + 1                                            # 可以：shape / dtype 照常推断，结果仍是 meta
x.sum().item()                                   # 报错：没有数据可读
```

![普通 Tensor 与 Meta Tensor：两边都有 TensorImpl 和 StorageImpl，元数据除 device 外完全一样，StorageImpl 都记着 size_bytes_ = 24；普通 Tensor 的 data_ptr_ 指向放着 6 个 float32 的数据区，Meta Tensor 的 data_ptr_ 是空指针、没有数据区，所以能推形状、不能读数值](/img/in-post/pytorch-tensor-meta-vs-regular.svg)

| | 普通 Tensor（CPU / CUDA） | Meta Tensor |
|---|---|---|
| shape · stride · offset · dtype · layout · requires_grad | 有 | 有，一样可读、一样参与形状推断 |
| device | `cpu` / `cuda:0` | `meta` |
| `StorageImpl` 对象 | 有，`size_bytes_` = `numel × itemsize` | 有，`size_bytes_` 一样照记 |
| `data_ptr_` 指向的数据区 | 有，真实占 `numel × itemsize` 字节 | **没有**：`data_ptr_` 是空指针，`data_ptr()` 返回 0，不占内存 |
| 能做什么 | 一切运算 | 只能做"算形状"的事：`x @ w` 得到正确 shape 的 meta 结果 |
| 不能做什么 | — | 读数值：`.item()`、`print(x)` 的数值部分、`.tolist()` |

Table: 普通 Tensor 与 Meta Tensor：元数据和 StorageImpl 都有，差的只是 data_ptr_ 指向的数据区

它适合大模型的结构分析、参数量估算、shape 推断，以及编译和测试中的抽象执行。


## 十、Clone、Detach 与 In-place

### 1. 共享还是复制

拿到一个操作，先问三个问题：有没有新的 Storage，结果会不会拖住原来的 Storage，结果还连不连着计算图（参与求导）。

| 操作 | 新 Storage | 拖住原 Storage | 连着计算图 |
|---|---|---|---|
| 切片、`view()`、`transpose()`、`permute()`、`unsqueeze()`、`expand()` | 否 | 是 | 是 |
| `detach()` | 否 | 是 | **否** |
| `reshape()`、`flatten()` | 能 view 时否，否则是 | 能 view 时是，否则否 | 是 |
| `contiguous()` | 已连续时返回自身，否则是 | 已连续时是，否则否 | 是 |
| `clone()` | 是 | 否 | 是 |
| `.to()` 改 dtype 或 device | 是 | 否 | 是 |
| `.to()` 目标与当前一致 | 否，返回自身 | 是 | 是 |

Table: 常见操作是否共享 Storage、是否连着计算图

有新 Storage 就有一次数据复制，耗时和内存都与元素数量成正比。「连着计算图」以输入需要梯度为前提。这张表针对 `layout == torch.strided` 的 Tensor，稀疏、nested 等 layout 另有规则。

### 2. `clone()` 与 `detach()` 解决两个不同的问题

`clone()` 管数据：抄一份，互不影响，但仍在计算图里。`detach()` 管计算图：断开求导关系，但数据还是同一份。

```python title='clone 与 detach：共享数据和连着计算图是两回事'
p = torch.ones(3, requires_grad=True)
h = p * 2

results = {
    "clone": h.clone(),
    "detach": h.detach(),
    "detach + clone": h.detach().clone(),
}
for name, r in results.items():
    print(name, same_storage(h, r), r.requires_grad)
```

```text title='输出：是否共享 Storage、是否需要梯度'
clone False True
detach True False
detach + clone False False
```

要一份既独立又不参与求导的数据，写 `h.detach().clone()`。只写 `detach()` 再原地修改，会改到 `h`。

### 3. In-place 会改到所有共享的 view

带下划线的方法是 in-place 操作，例如 `x.add_(1)`、`x.zero_()`、`x.copy_(other)`。它们直接改写已有的 Storage，不返回新的结果数据，省掉一次分配，也降低峰值内存。

代价是所有共享这块 Storage 的 Tensor 都会变：

```python title='改 x，转置视图 y 跟着变'
x = torch.arange(6).reshape(2, 3)
y = x.t()

x.add_(10)
print(y)
# tensor([[10, 13],
#         [11, 14],
#         [12, 15]])
```

第五章是写 `y` 改到 `x`，这里反过来，道理相同。函数收到一个 Tensor 参数时，看不出它是不是别人的 view，原地修改之前要确认没有别人在用，或者先 `clone()`。

### 4. In-place 与 Autograd

In-place 与 Autograd 的冲突有两种，报错的时机不同。

**1、原地修改需要梯度的叶子：当场报错。**

```python title='原地修改需要梯度的叶子'
x = torch.ones(3, requires_grad=True)
x.add_(1)
```

```text title='x.add_(1) 立刻报错'
RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.
```

这与有没有保存旧值无关：`x` 还没有参与任何计算，照样报错。参数更新要原地改叶子，所以 Optimizer 都在 `torch.no_grad()` 里做。

**2、原地修改 Autograd 保存过的中间结果：backward 时报错。**

```python title='原地修改被保存的中间结果'
x = torch.ones(3, requires_grad=True)
h = x * 1             # 中间结果，不是叶子
y = h * h             # 乘法的反向要用到 h，Autograd 保存了它
h.add_(1)             # 这一行不报错，h 的版本号从 0 变成 1
y.sum().backward()    # 取出保存的 h 时发现版本号不对，报错
```

```text title='backward 时报错（截取开头）'
RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [3]], which is output 0 of AddBackward0, is at version 1; expected version 0 instead.
```

保存的 `h` 和 `h` 共用一个 Storage，原地加 1 之后旧值已经没有了，用它算梯度会得到错误结果。每个 Tensor 带一个版本计数，原地操作让它加 1；backward 取出保存的 Tensor 时比较版本号，不一致就报错。机制在[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)里展开。

并不是所有 in-place 操作都会报错，也不是所有场景都禁止 in-place。正确的原则是：

> 在需要梯度的计算中，只有明确理解数据依赖和 Autograd 保存关系后，才使用 in-place 优化。


## 十一、Storage 什么时候真正释放

### 1. 小 view 拖住大 Storage

`StorageImpl` 靠引用计数管理：每个指向它的 `TensorImpl` 算一个引用，最后一个消失时才释放。view 也算一个，不管它多小：

```python title='从 1024³ 的大 Tensor 切出 10 个元素的小 view'
x = torch.empty(1024, 1024, 1024)            # 1024³ × 4 字节 = 4 GiB
small = x[0, 0, :10]

print(small.numel() * small.itemsize)        # 40：自己只用 40 字节
print(small.untyped_storage().nbytes())      # 4294967296：指向的 Storage 是 4 GiB
```

此时 `del x`，4 GiB 不会释放，因为 `small` 还指着它。需要让小结果独立时，抄一份出来，换掉原来的 view：

```python title='clone 让小结果不再持有大 Storage'
small = small.clone()
```

也不必给所有切片都加 `clone()`。小结果要长期保存、而大 Tensor 马上不用了，才需要。

> [!NOTE] Java 经验参照：小视图持有大块存储
> 这和 `List.subList()` 让整个父列表保持可达是同一类问题：视图还活着，整块底层数组就不回收。Tensor 这边靠引用计数，结论相同——只要还有一个 `TensorImpl` 指向这个 Storage，它就不释放；区别是这里滞留的常常是以 GB 计的显存。

### 2. `del` 之后显存去了哪

在 GPU 上还多一层：Storage 释放后，显存先回到 PyTorch 的缓存分配器，留给后面的 Tensor 用，不立即还给驱动。所以有两个数字：

- `torch.cuda.memory_allocated()`：正被 Tensor 占用的显存；
- `torch.cuda.memory_reserved()`：分配器从驱动申请来、还拿在手里的显存，包括空闲的缓存。

假设进程里只有 `x` 和 `small`，两者都在 GPU 上，按顺序做四步：

![四步里大 storage 的引用、allocated 与 reserved：切出 small 后两者都是 4 GiB；del x 后不变，small 还指着；small 换成 clone 后 allocated 降到 512 B，reserved 是 4 GiB + 2 MiB；empty_cache 后 reserved 降到 2 MiB](/img/in-post/pytorch-tensor-and-memory-layout-storage-lifetime.svg)

**说明**：

1. 切片不分配显存，`x` 和 `small` 都指向 4 GiB 的 Storage。
2. `del x` 只去掉一个引用，两个数字都不变。
3. `small` 换成副本，大 Storage 的最后一个引用消失，allocated 降下来。副本只有 40 字节，分配器最小给 512 字节；这类小块从一个单独申请的 2 MiB 段里切，所以 reserved 反而多了 2 MiB。
4. `empty_cache()` 把空闲的 4 GiB 还给驱动，reserved 才下降。那个 2 MiB 段还有 `small` 在用，留着。

图中的数字按 v2.16.0 默认配置的分配规则推算（[最小块 512 字节、小块段 2 MiB](https://github.com/pytorch/pytorch/blob/v2.16.0/c10/core/AllocatorConfig.h#L14-L23)）。在自己的机器上，每一步之后打印这两个函数的返回值就能核对。`nvidia-smi` 看到的是 reserved 加上 CUDA 自身的开销，所以前三步它都不会下降。

### 3. 显存没降时逐项检查

`del x` 之后显存仍然被占用，可能的原因有：

| 哪个数字没降 | 可能的原因 | 怎么处理 |
|---|---|---|
| allocated | 还有别的 Python 变量指向同一个 Tensor | 找出并删除 |
| allocated | 还有 view 指向同一个 Storage | 对要保留的 view 做 `clone()` |
| allocated | 计算图保存了它，或者列表里存着带计算图的输出 | 只留数值：`detach().cpu()` 或 `item()` |
| allocated 已降，reserved 没降 | 缓存分配器留着备用 | 正常现象，后续分配会复用 |

Table: del 之后显存没有下降的四种原因

计算图怎样保存中间结果，见[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)；显存由哪几部分构成、碎片和泄漏怎样排查，见[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)。

> [!NOTE] 释放显存不等 GPU 执行完
> Kernel 是异步执行的，`del` 时 GPU 可能还在用这块显存，但它仍会立即回到缓存池。同一条 stream 上的任务按提交顺序执行，后来的 Tensor 复用这块显存时，前面的 Kernel 必然已经用完。只有用 `record_stream()` 登记过别的 stream 的块，才要等那条 stream 上的 event 完成。

> [!NOTE] Java 经验参照：内存何时释放
> Java 把引用置为 `null` 之后，对象何时回收由 GC 决定，时机不确定。`del x` 同样只是去掉一个引用，但 CPython 对象和 `TensorImpl` / `StorageImpl` 都用引用计数：最后一个引用消失时 Storage 立即释放（对象陷在引用环里时才要等 Python 的循环垃圾回收）。释放出来的显存回到 PyTorch 的缓存分配器而不是驱动——这一层类似 JVM 回收对象后，堆空间不一定还给操作系统——所以 `nvidia-smi` 看到的占用不降。


## 十二、简化版 Tensor

### 1. 要实现什么

用 Python 实现一个只支持 CPU 的 `MiniTensor`，把前面讲的寻址、换维、抄一份和改形状都写出来。它只有四个字段：

```python title='MiniTensor 的数据结构：storage、sizes、strides、storage_offset'
class MiniTensor:
    def __init__(
        self,
        storage,
        sizes,
        strides,
        storage_offset=0,
    ):
        self.storage = storage
        self.sizes = tuple(sizes)
        self.strides = tuple(strides)
        self.storage_offset = storage_offset
```

CUDA、Autograd、dtype、广播、稀疏 layout 和内存分配器都不实现。

### 2. 从多维索引计算物理位置

```python title='storage_index：从多维索引算物理位置'
def storage_index(self, index):
    if len(index) != len(self.sizes):
        raise IndexError("dimension mismatch")

    offset = self.storage_offset
    for i, size, stride in zip(index, self.sizes, self.strides):
        if not 0 <= i < size:
            raise IndexError("index out of range")
        offset += i * stride
    return offset
```

对于 `sizes = (2, 3)`、`strides = (3, 1)`、`offset = 0`，访问 `[1, 2]` 时 `offset = 0 + 1 × 3 + 2 × 1 = 5`。

### 3. 实现 transpose

```python title='MiniTensor.transpose：交换 sizes 与 strides'
def transpose(self, dim0, dim1):
    sizes = list(self.sizes)
    strides = list(self.strides)

    sizes[dim0], sizes[dim1] = sizes[dim1], sizes[dim0]
    strides[dim0], strides[dim1] = strides[dim1], strides[dim0]

    return MiniTensor(
        self.storage,
        sizes,
        strides,
        self.storage_offset,
    )
```

这个实现没有复制 Storage，只是交换了 sizes 和 strides。

### 4. 实现 contiguous copy

contiguous 要用到五个小工具：行优先连续时的 stride、contiguous 检查、按逻辑顺序遍历下标、用下标取值、从一段扁平数据建 Tensor。

```python title='contiguous 用到的工具：连续 stride、is_contiguous、iter_indices、__getitem__、from_flat'
import itertools

def contiguous_strides(sizes):           # ① 行优先：最后一维 stride 为 1，往前逐维乘上 size
    strides, step = [], 1
    for size in reversed(sizes):
        strides.append(step)
        step *= size
    return tuple(reversed(strides))

def is_contiguous(self):                 # ② stride 恰好等于行优先连续的 stride
    return self.strides == contiguous_strides(self.sizes)

def iter_indices(self):                  # ③ 按逻辑顺序（行优先）枚举全部多维下标
    return itertools.product(*(range(size) for size in self.sizes))

def __getitem__(self, index):            # ④ 多维下标 → storage_index → 取值
    return self.storage[self.storage_index(index)]

@staticmethod
def from_flat(values, sizes):            # ⑤ 一段新 Storage + 连续 stride，offset 为 0
    return MiniTensor(list(values), sizes, contiguous_strides(sizes))
```

`is_contiguous` 只比较 stride，没有考虑 `storage_offset`：offset 不为 0 的切片只要 stride 连续，元素在 Storage 里仍是相邻的一段，PyTorch 的 `is_contiguous()` 也同样不看 offset。它比 PyTorch 严格的地方是长度为 1 的维度：这种维度上的下标只能是 0，stride 是多少都不影响寻址，PyTorch 直接跳过它，MiniTensor 没有跳过。例如 `torch.arange(6).reshape(1, 6).t()` 的 shape 是 `(6, 1)`、stride 是 `(1, 6)`，PyTorch 返回 `True`，同样的 sizes 和 strides 在 MiniTensor 里得到 `False`。元素总数为 0 的 Tensor，PyTorch 也一律返回 `True`。

```python title='MiniTensor.contiguous：按逻辑顺序抄一份'
def contiguous(self):
    if self.is_contiguous():
        return self

    values = [self[index] for index in self.iter_indices()]
    return MiniTensor.from_flat(values, self.sizes)
```

把上面几段放进 `class MiniTensor`（`contiguous_strides` 放在类外），转置后再 contiguous：

```python title='MiniTensor：转置后 contiguous'
x = MiniTensor.from_flat(range(6), (2, 3))
y = x.transpose(0, 1)
print(y.sizes, y.strides, y.is_contiguous())
z = y.contiguous()
print(z.storage, z.strides, z.is_contiguous())
```

```text title='Python 3.9 上的输出'
(3, 2) (1, 3) False
[0, 3, 1, 4, 2, 5] (2, 1) True
```

`y` 与 `x` 共享 Storage `[0, 1, 2, 3, 4, 5]`，只是 stride 换成了 `(1, 3)`；`z` 是一段新 Storage，元素按 `y` 的逻辑顺序排好，stride 回到行优先的 `(2, 1)`。

### 5. 实现 view

`view` 与原 Tensor 共用同一个 Storage 和 `storage_offset`，只需要为新形状算出一组 strides，算不出来就报错。PyTorch 的 [`view_impl`](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/TensorShape.cpp#L4008-L4018) 分三步：推出 `-1`，算新 strides（[`computeStride_impl`](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/TensorUtils.cpp#L326-L407)），算不出就抛错。下面照这三步写，`view_strides` 就是第六章「逐块凑数」的过程，去掉了元素数为 0 这一特殊情形。

```python title='MiniTensor.view：推出 -1、算新 strides、共享 Storage'
import math

def infer_size(shape, numel):            # ① 最多一个 -1，由元素总数推出
    if list(shape).count(-1) > 1:
        raise RuntimeError("only one dimension can be inferred")
    sizes = list(shape)
    known = math.prod(s for s in sizes if s != -1)
    if -1 in sizes and known != 0 and numel % known == 0:
        sizes[sizes.index(-1)] = numel // known
    if math.prod(sizes) != numel:
        raise RuntimeError(f"shape '{list(shape)}' is invalid for input of size {numel}")
    return tuple(sizes)

def view_strides(sizes, strides, new_sizes):  # ② 能用 stride 表达时返回新 strides，否则 None
    if not sizes:                             #    0 维 Tensor：新形状全是 1，stride 取 1
        return [1] * len(new_sizes)
    new_strides = [0] * len(new_sizes)
    view_d = len(new_sizes) - 1
    chunk_stride = strides[-1]
    tensor_numel = view_numel = 1
    for d in reversed(range(len(sizes))):
        tensor_numel *= sizes[d]
        # d 是当前块最左边的一维：用新形状从后往前的维度凑满这一块
        if d == 0 or (sizes[d - 1] != 1 and strides[d - 1] != tensor_numel * chunk_stride):
            while view_d >= 0 and (view_numel < tensor_numel or new_sizes[view_d] == 1):
                new_strides[view_d] = view_numel * chunk_stride
                view_numel *= new_sizes[view_d]
                view_d -= 1
            if view_numel != tensor_numel:    # 某个新维度横跨两块
                return None
            if d > 0:
                chunk_stride = strides[d - 1]
                tensor_numel = view_numel = 1
    return new_strides if view_d == -1 else None

def view(self, *shape):                  # ③ 同一个 Storage、同一个 offset，只换 sizes 和 strides
    sizes = infer_size(shape, math.prod(self.sizes))
    strides = view_strides(self.sizes, self.strides, sizes)
    if strides is None:
        raise RuntimeError(
            "view size is not compatible with input tensor's size and stride "
            "(at least one dimension spans across two contiguous subspaces). "
            "Use .reshape(...) instead.")
    return MiniTensor(self.storage, sizes, strides, self.storage_offset)
```

`infer_size`、`view_strides` 放在类外，`view` 放进 `class MiniTensor`。用第六章的几个例子验证：

```python title='MiniTensor.view：连续、转置后、contiguous 后、等步长切片、三维'
x = MiniTensor.from_flat(range(6), (2, 3))
v = x.view(3, -1)
print(v.sizes, v.strides, v.storage is x.storage)

y = x.transpose(0, 1)
try:
    y.view(6)
except RuntimeError as e:
    print("RuntimeError:", e)

z = y.contiguous().view(6)
print(z.sizes, z.strides, z.storage)

s = MiniTensor(list(range(12)), (2, 3), (6, 2))  # 即 arange(12).view(2, 6)[:, ::2]
print(s.is_contiguous(), s.view(-1).strides)

t = MiniTensor.from_flat(range(24), (2, 3, 4)).transpose(0, 1)
for shape in [(3, 8), (6, 4), (3, 2, 2, 2)]:
    print(shape, view_strides(t.sizes, t.strides, shape))
```

```text title='Python 3.9 上的输出'
(3, 2) (2, 1) True
RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
(6,) (1,) [0, 3, 1, 4, 2, 5]
False (2,)
(3, 8) None
(6, 4) None
(3, 2, 2, 2) [4, 12, 2, 1]
```

结果与第六章 PyTorch 的输出一致：`t` 的前两个形状算不出 strides，第三个得到 `(4, 12, 2, 1)`。`reshape` 就是在 `view_strides` 返回 `None` 时，先 `contiguous()` 再 `view`。


## 十三、本文小结

分析工程问题时，可以把 Tensor 近似成一个“带布局的设备内存视图”：

```text title='Tensor 的基本模型：一段设备内存加上对它的解释'
Tensor
    = Storage：一段设备内存
    + Shape：对这段内存的形状解释
    + Stride、Storage Offset：地址计算规则
    + Dtype、Device：元素类型与所在设备
    + 可选的 Autograd 关系
```

### 1. 拿到一个 Tensor 操作先问什么

1. 是否创建了新的 Storage？有新 Storage 就有一次完整的数据复制。
2. 是否改变了 stride 和 contiguous 状态？后面的 `view()` 可能失败，访存可能变慢。
3. 是否改变了 device 或 dtype？
4. 是否与其他 Tensor 共享数据？原地修改会互相影响。
5. 是否拖住了一块大 Storage？
6. 是否还连着计算图？

### 2. 一张 Tensor 地图

把全文的字段放回一张图：上面是读者看到的逻辑层，下面是内存里的物理层，两层由 stride / offset 连接，算子执行时要同时看两层。

```mermaid
%% 图：Tensor 地图：逻辑层（shape）与物理层（Storage + strides / offset）由 stride 连接，dtype / device 决定怎么解释与在哪执行，三者一起进入算子
flowchart TB
    subgraph LOGIC["逻辑层：用户看到的"]
        direction LR
        B["<b>shape / sizes</b><br/>几行几列"]
        E["<b>dtype / device</b><br/>每个数怎么解释、在哪"]
    end
    subgraph PHYS["物理层：内存里的"]
        direction LR
        C["<b>strides / storage_offset</b><br/>下标 → 存储位置"]
        D["<b>Storage</b><br/>一段底层数据"]
        C --> D
    end
    B -. "同一 shape 可对应不同 stride" .-> C
    LOGIC --> F["<b>算子执行</b><br/>按 shape 遍历，按 stride 取数，按 dtype 算，在 device 上跑"]
    PHYS --> F
```

### 3. 本篇涉及的源码位置

本篇讨论的机制在源码中的位置（对应[《PyTorch 整体介绍》](/pytorch-overall-introduction.html)的代码地图）：

| 路径 | 内容 |
|---|---|
| `c10/core/TensorImpl.h` | Tensor 元数据：`sizes_and_strides_`、`storage_offset_`、`data_type_`、`device_opt_`、`key_set_` |
| `c10/core/StorageImpl.h` | 底层存储：数据指针、字节数、所属 Allocator |
| `c10/core/Contiguity.h` | `is_contiguous()` 的判断 |
| `aten/src/ATen/TensorUtils.cpp` | `computeStride`：新形状能否用一组 stride 表达 |
| `aten/src/ATen/native/TensorShape.cpp` | `view`、`reshape`、`transpose`、`permute`、`squeeze` 等只改 metadata 的操作 |
| `aten/src/ATen/native/TensorProperties.cpp`、`TensorConversions.cpp` | `contiguous()`、`.to()`：何时拷贝、何时只改 metadata |
| `aten/src/ATen/ExpandUtils.h` | 广播规则 `infer_size` 与 `expand` |
| `torch/headeronly/core/ScalarType.h`、`c10/core/ScalarType.cpp`、`aten/src/ATen/native/TypeProperties.cpp` | dtype 枚举定义、两两提升表 `promoteTypes` 与按类别合并的 `result_type`（dtype promotion） |
| `c10/cuda/CUDACachingAllocator.cpp` | 缓存分配器：为什么 `del` 之后显存仍被占用 |
| `torch/_tensor.py`、`torch/csrc/autograd/python_variable.cpp` | Python `torch.Tensor` 对象与它包装的 C++ Tensor |

Table: 本篇涉及的源码位置

[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)将进入 Tensor 之上的梯度系统：

> **Autograd 如何把一次次 Tensor 运算连接成动态计算图，并在 backward 阶段沿图传播梯度？**

## 十四、自测

1. 形状 `[2, 3, 4]` 的连续 Tensor，strides 是什么？`x.transpose(0, 2)` 之后 shape 与 strides 是什么、连续吗？

   <details markdown="1"><summary>答案</summary>

   strides `(12, 4, 1)`（行主序，元素单位）；转置后 shape `[4, 3, 2]`、strides `(1, 4, 12)`，不连续——没复制数据，只交换了元数据。

   </details>

2. `x.view(-1)`、`x.reshape(-1)`、`x.flatten()` 在 `x` 不连续时各做什么？

   <details markdown="1"><summary>答案</summary>

   `view` 在新形状**无法**用一组 stride 在现有内存排列上解释时报错——不连续不等于一定报错：`torch.arange(12).view(2, 6)[:, ::2]`（strides `(6, 2)`）不连续，但 `view(-1)` 可以得到 stride `(2,)` 的一维视图；`transpose` 之后那种维度顺序被打乱的布局才做不到。`reshape` 在能 view 时 view、否则复制一份连续的再 view；`flatten` 等同 `reshape`。所以 `reshape` 的返回值是否共享内存不确定，写代码时要意识到。

   </details>

3. `t = torch.arange(24).reshape(2, 3, 4).permute(1, 2, 0)` 的 shape 和 stride 是什么？`t.view(12, 2)` 和 `t.view(3, 8)` 哪个成功？

   <details markdown="1"><summary>答案</summary>

   shape `(3, 4, 2)`，stride `(4, 1, 12)`。第 1、2 维：1 ≠ 2 × 12，不能并；第 0、1 维：4 = 4 × 1，能并。所以分成两块：前两维 12 个元素，最后一维 2 个。`view(12, 2)` 正好每块一维，成功，stride `(1, 12)`；`view(3, 8)` 的 8 横跨两块，报错。

   </details>

4. `x = torch.arange(6).reshape(2, 3)`，`x[1]` 与 `x[:, 1]` 的 stride 和 storage_offset 各是多少？哪个连续？

   <details markdown="1"><summary>答案</summary>

   `x[1]`：stride `(1,)`，offset 3，读第 3、4、5 格，连续。`x[:, 1]`：stride `(3,)`，offset 1，读第 1、4 格，不连续。两者都是 view，都让整个 `x` 的 Storage 活着。

   </details>

5. `(4, 1, 3)` 与 `(2, 1)` 能广播吗？结果 shape 是什么？第二个 Tensor 按怎样的 stride 读？

   <details markdown="1"><summary>答案</summary>

   能。从后往前：3 与 1，得 3；1 与 2，得 2；4 与缺失，得 4，结果是 `(4, 2, 3)`。第二个 Tensor 原来的 stride 是 `(1, 1)`，扩展后是 `(0, 1, 0)`：缺的第 0 维和长度为 1 的最后一维填 0。

   </details>

6. `torch.ones(3, dtype=torch.int64) + torch.tensor(1.0, dtype=torch.float64)` 的 dtype 是什么？

   <details markdown="1"><summary>答案</summary>

   `float64`。零维 Tensor 优先级低，但它的大类（浮点）高于整数，所以改变结果，并带上自己的 dtype。换成 Python 标量 `1.0` 则得到默认浮点类型 `float32`。

   </details>

7. `x.to("cuda")`、`x.to(torch.float16)`、`x.to(x.device)` 各复制吗？返回的是新 Tensor 还是自己？

   <details markdown="1"><summary>答案</summary>

   跨设备与改 dtype 都要复制（新 Storage）；`to` 到相同 device 与 dtype 时直接返回 `self`（同一个对象），除非传 `copy=True`。所以 `.to()` 的“是否新对象”依赖运行时条件。

   </details>

8. `h` 是需要梯度的中间结果，想在日志里保存它当前的值，之后 `h` 还会被原地修改。`h.clone()`、`h.detach()`、`h.detach().clone()` 该用哪个？

   <details markdown="1"><summary>答案</summary>

   `h.detach().clone()`。`h.clone()` 仍连着计算图，存进列表会让整张图活着；`h.detach()` 与 `h` 共享 Storage，之后的原地修改会改到它。

   </details>

9. 一个 10 GB 的 Tensor 取了 `y = x[0, 0]`（单元素 view）后 `del x`，显存释放了吗？怎么真正释放？

   <details markdown="1"><summary>答案</summary>

   没有。`y` 的 `TensorImpl` 持有同一个 `StorageImpl`，10 GB 活着；改成 `y = x[0, 0].clone()`（或 `.item()` 取标量）再 `del x`，allocated 才下降。reserved 要等 `empty_cache()` 才下降。

   </details>

[^q0]: Tensor 是六样东西的组合：数据（`StorageImpl` 管理的一段内存，可被多个 Tensor 共享）、形状（`sizes`）、布局（`strides` + `storage_offset`）、类型（`dtype`）、设备（`device`）与生命周期（`TensorImpl` / `StorageImpl` 的引用计数）。Python 的 `torch.Tensor` 是句柄，指向 C++ 的 `TensorImpl`，后者持有 `StorageImpl`。详见[第二章](#二tensor-的整体模型)。
[^q1]: `transpose()` 只交换两维的 size 与 stride，产生一个新的 `TensorImpl`，与原 Tensor 共享同一个 Storage；数据一个字节都没动，代价是结果通常不再连续。详见[第五章](#五只改元数据的操作)。
[^q2]: `view()` 从不复制，只为新形状算一组 strides。把满足 `strides[i] == sizes[i+1] × strides[i+1]` 的相邻维度并成一块，新形状的每一维都落在某一块之内就成功，横跨两块就报错。连续的 Tensor 只有一块，总能成功；转置后的 `(3, 2)`、stride `(1, 3)` 是两块，`view(6)` 报错；等步长的切片不连续，但仍是一块，能 `view(-1)`。详见[第六章](#六viewcontiguous-与-reshape什么时候必须拷贝)。
[^q3]: `reshape()` 先用与 `view()` 相同的规则算 strides：算得出就返回共享数据的 view，算不出就先复制成连续的一份再改形状。所以是否拷贝取决于目标形状能否用一组 stride 在现有存储上表达，而不是只看输入是否连续。详见[第六章](#六viewcontiguous-与-reshape什么时候必须拷贝)。
[^q4]: stride 不同，读内存的顺序就不同：按行读 `(1024, 1024)` 的 float32 矩阵，一条 64 字节的缓存行 16 个数全用上；按列读，每条只用 1 个。但不连续不一定慢：对转置 view 做逐元素运算，PyTorch 会按存储顺序遍历。shape 相同而 dtype 或 device 不同，也会用不同的 Kernel、搬不同的字节数。详见[第六章](#六viewcontiguous-与-reshape什么时候必须拷贝)与[第八章](#八dtype如何解释每个元素)。
[^q5]: `device` 是每个 Tensor 自己的字段，`model.to("cuda")` 只搬模块登记的参数与 buffer；输入是另一个 Tensor，没有人替它搬，而算子要求所有输入在同一设备上。`inputs.to("cuda")` 返回新 Tensor，要接住返回值。详见[第九章](#九device数据到底在哪里执行)。
[^q6]: 减少的 16 位是从指数和尾数里省出来的，范围和精度都变了：`float16` 最大只到 65504，300 × 300 就溢出成 `inf`；1 附近的间隔是 0.00098，比 `float32` 的 1.2 × 10⁻⁷ 粗得多。同为 16 位的 `bfloat16` 范围与 `float32` 相当，精度更低。详见[第八章](#八dtype如何解释每个元素)。
[^q7]: 两种冲突。需要梯度的叶子一被原地修改就当场报错。中间结果被 Autograd 保存下来供反向使用，原地修改改掉了保存的值，backward 时发现版本号对不上而报错。详见[第十章](#十clonedetach-与-in-place)。
[^q8]: 两个原因。一是还有引用：某个小 view 仍指向同一个 Storage，整块数据就活着，allocated 不降。二是缓存：Storage 释放后显存回到 PyTorch 的缓存分配器，allocated 下降而 reserved 不降，`empty_cache()` 才归还驱动。详见[第十一章](#十一storage-什么时候真正释放)。
