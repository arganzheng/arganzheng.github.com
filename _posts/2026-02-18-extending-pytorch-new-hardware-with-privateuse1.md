---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（09）：扩展 PyTorch（下）——用 PrivateUse1 接入新硬件"
subtitle: "Extending PyTorch, Part 2: New Hardware with PrivateUse1"
tags: [PyTorch, AI, AI-Infra]
catalog: true
date: 2026-02-18 12:00:00
updated: 2026-12-29
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)讲过，PyTorch 用一张表决定一次算子调用执行哪个函数：一个算子一行，一个 DispatchKey 一列。[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)往表里加了**一行**：一个新算子，在 CPU 和 CUDA 上各写一份实现。这一篇换一个方向，加**一列**：一种 PyTorch 不认识的加速卡。

例子只有一行，`x`、`y` 放在这块新卡上：

```python title='放在新卡 openreg 上的 x + y'
z = x + y
```

**一块 PyTorch 源码里没有的加速卡，要登记什么，这一行才能跑？卡上没写加法，结果又是谁算出来的？[^q0]**

## 一、总览：给 Operator Table 加一列

### 1. 扩展 PyTorch 的两个方向

扩展 PyTorch 就是往 Operator Table 里加东西，有两个方向：加一行，或者加一列。

![扩展 PyTorch 的两个方向：加一个算子是加一行，加一种设备是加一列（本篇，紫色加粗）](/img/in-post/extending-pytorch-new-hardware-with-privateuse1-two-directions.svg)

- **加一行（上篇）**：设备是 PyTorch 已经支持的 CPU 和 CUDA，算子是新的，自己写 Schema 和这一行里的每个格子。见[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)。
- **加一列（下篇，即本篇）**：算子是 PyTorch 已有的，设备是新的。PyTorch 为源码里没有的设备留了一个 Key，叫 **PrivateUse1**。要先让 PyTorch 认识这种设备，再给最少的几个算子填上格子，其余的退回 CPU 执行。

往格子里填实现，用的还是上篇的手写注册和加载 `.so`。两个方向的差别在下面几处：

| 对比项 | 加一个算子（上篇） | 加一种设备（本篇） |
|---|---|---|
| 表里多了什么 | 一行 | 一列：预留的 PrivateUse1 |
| 要写多少格 | 几格：CPU、CUDA、反向、Meta | 几千行都有这一格，不可能一次写完，没写的要有办法兜底 |
| 设备是否已知 | 已知，内存分配、stream 都现成 | 未知，要告诉 PyTorch 怎样切换设备、怎样分配内存 |
| 注册方法 | `TORCH_LIBRARY` 声明，`TORCH_LIBRARY_IMPL` 填格子 | 只有 `TORCH_LIBRARY_IMPL`，算子名是现成的 |

Table: 加一个算子与加一种设备的差别

所以这一篇比上篇多两件事：表外的**设备运行时**，和没写的格子怎样**退回 CPU**。

### 2. 不需要真的有一块新卡

全文用 PyTorch 源码树里的参考后端 **OpenReg**（`test/cpp_extensions/open_registration_extension/torch_openreg/`）。它用主机内存模拟一种「像 CUDA 一样的设备」，默认有两块，设备名是 `openreg:0` 和 `openreg:1`；每一条接入路径都按真实加速卡的方式走一遍，并在 PyTorch 的 CI 里测试。「设备内存」和「主机内存」在它这里是两段分开的主机内存，互相访问仍然要拷贝。

```python title='全文的例子：x + y 放到 OpenReg 设备上'
import torch                         # 装了 torch_openreg 包，import torch 时自动加载它
x = torch.tensor([[1., 2., 3.], [4., 5., 6.]]).to("openreg")
y = torch.tensor([[10., 20., 30.], [40., 50., 60.]]).to("openreg")
z = x + y                            # [[11, 22, 33], [44, 55, 66]]，在 openreg:0 上
```

### 3. 本文的章节安排

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先让卡上能放 Tensor，再让 x + y 能算出来
flowchart TB
    subgraph PUT["让 Tensor 能放到卡上（第二至五章）"]
        direction TB
        C2["<b>拿到 DispatchKey（第二章）</b><br/>• 借用 CUDA<br/>• 树内新增一个 Key<br/>• 用预留的 PrivateUse1"]
        C3["<b>import 时登记（第三章）</b><br/>• 设备名、运行时、算子<br/>• 自动加载"]
        C4["<b>设备运行时（第四章）</b><br/>• Guard：切换当前设备<br/>• Allocator：分配设备内存<br/>• 钩子"]
        C5["<b>最小算子集合（第五章）</b><br/>• 13 个算子<br/>• 只管内存，不做计算"]
        C2 -- "有了 Key，要让 PyTorch 认识设备" --> C3
        C3 -- "登记的运行时怎样被调用" --> C4
        C4 -- "能分配内存，再搬数据进去" --> C5
    end
    subgraph RUN["让 x + y 算出来（第六、七章）"]
        direction TB
        C6["<b>缺的算子（第六章）</b><br/>• 一个格子的几种来源<br/>• 默认实现先于后端回退"]
        C7["<b>退回 CPU 的一次 x + y（第七章）</b><br/>• 四次拷贝各是什么<br/>• 回退函数的四步<br/>• 代价与三种写法"]
        C6 -- "拿 x + y 走一遍" --> C7
    end
    C8["<b>与 torch.compile 的接口（第八章）</b><br/>• Dynamo 的设备接口<br/>• Inductor 的代码生成"]
    C5 -- "其余几千个算子怎么办" --> C6
    C7 -- "还想用编译" --> C8
    classDef put fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef run fill:#fde7c8,stroke:#c98a00,color:#222
    classDef comp fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2,C3,C4,C5 put
    class C6,C7 run
    class C8 comp
```

| 章 | 主题 | 内容 |
|---|---|---|
| 二 ~ 三 | 让 PyTorch 认识这块卡 | 拿到 DispatchKey；`import` 时往哪些表里登记什么 |
| 四 ~ 五 | 让 Tensor 能放上去 | 切换设备、分配内存；13 个只管内存的算子 |
| 六 ~ 七 | 让 `x + y` 算出来 | 没写的格子里是什么；退回 CPU 的四次拷贝 |
| 八 | 编译 | 被 `torch.compile` 看见还要登记什么 |
| 九 | 小结 | 接入顺序、源码位置 |
| 十 | 自测 | 5 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、一块卡怎样拿到 DispatchKey

后端 Key 决定数值由谁来算，新卡先要有一个。NVIDIA GPU 有自己的 CUDA，其余硬件走了三条不同的路：

| 硬件 | Python 设备名 | 张量的后端 Key | kernel 在哪里 |
|---|---|---|---|
| NVIDIA GPU | `cuda` | CUDA | 树内 `aten/src/ATen/native/cuda/` 等，编进 `libtorch_cuda` |
| AMD GPU（[ROCm](# "tip: Radeon Open Compute，AMD 的 GPU 软件栈，对应 NVIDIA 的 CUDA") 构建） | `cuda` | CUDA | 同一份 CUDA 源码经 hipify 改写成 [HIP](# "tip: AMD 的类 CUDA 编程接口，ROCm 用它") 后编译，注册在 CUDA Key 上 |
| Intel GPU | `xpu` | XPU | 树内 Key：`native_functions.yaml` 里约 800 条声明写了 XPU 的实现。`mm` 这类调 oneDNN 的在树内 `aten/src/ATen/native/mkldnn/xpu/`，其余 kernel 在 torch-xpu-ops 仓库，构建时按 `third_party/xpu.txt` 记的版本（v2.16.0 是分支 `release/2.16`）拉下来一起编译 |
| 新加速卡 | 改名后的名字，如 `openreg` | PrivateUse1 | 设备扩展包里，`import` 时注册 |

Table: 几种硬件拿到后端 Key 的方式（PyTorch v2.16.0）

### 1. 借用 CUDA，还是在树内加一个 Key

- **AMD GPU 借用 CUDA 的 Key**：源码注释管这叫「HIP masquerading as CUDA」（`aten/src/ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h`）。用户照样写 `x.cuda()`，张量的 `DeviceType` 报的是 CUDA。前提是编程接口和 CUDA 几乎一样，源码能自动改写。
- **Intel GPU 在树内有自己的 Key**：要改 PyTorch 本身的 `c10` 枚举、`native_functions.yaml`、构建脚本和 CI。这条路要上游合入，发布节奏跟着 PyTorch 走。

### 2. PrivateUse1：预留的一列

**PrivateUse1** 是 PyTorch 预留的后端 Key。它在 `native_functions.yaml` 里一次都没出现，树内没有任何 kernel 为它注册：每个算子都有这一格，内容由设备扩展在运行时填。新卡用它，不必改 PyTorch 一行源码。

放在 openreg 上的张量，KeySet 是 `{AutocastPrivateUse1, AutogradPrivateUse1, ADInplaceOrView, PrivateUse1}`，与 CUDA 张量的四个 Key 一一对应。

> [!NOTE] PrivateUse1 在位图和数组里的位置
> `c10/core/DispatchKey.h` 的 16 个后端位依次是 CPU、CUDA、HIP、XLA、MPS、IPU、XPU、HPU、VE、Lazy、MTIA、MAIA、PrivateUse1、PrivateUse2、PrivateUse3、Meta，PrivateUse1 是第 12 号（从 0 数）。换算成每个算子 `dispatchTable_` 的下标：PrivateUse1 是 1 + 12 = 13，AutogradPrivateUse1 是 96 + 12 = 108。

### 3. 改名：从 `privateuseone` 到 `openreg`

`torch.utils.rename_privateuse1_backend("openreg")` 给 PrivateUse1 起设备名，此后 `torch.device("openreg")`、`"openreg:1"` 才能解析。C++ 侧的 `c10::register_privateuse1_backend`（`c10/core/DeviceType.cpp`）只允许设一次，也不许取 `cpu`、`cuda`、`hip`、`mps`、`xpu`、`mtia` 这些树内名字。所以**一个进程只能有一个 PrivateUse1 后端**。

## 三、import 时登记什么

### 1. 登记的七类内容

设备扩展是一个独立的 Python 包，OpenReg 的包名是 `torch_openreg`。它被导入时，共享库里的静态对象和 Python 代码往 PyTorch 的几张进程级登记表里写入自己的东西。`x + y` 用得到的是前三类：设备名、设备运行时、算子。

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
| 编译 | Dynamo 的设备接口与一个只整理图的编译后端（[第八章](#八与-torchcompile-的接口)） | `torch_openreg/compiler.py` 里的 `register_interface_for_device`、`register_backend` | `torch._dynamo` 的登记表 |
| 自动加载 | `import torch` 时导入扩展 | `setup.py` 里 entry point 组 `torch.backends` | 包的安装元数据 |

Table: OpenReg 在 import 时登记的内容（PyTorch v2.16.0）

### 2. Python 侧的登记

`torch_openreg/__init__.py` 只有几行：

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

- [导入 `_C`](#pu1-so) 会加载 `libtorch_openreg` 等共享库，表里「设备运行时」「算子」两类登记都是宏展开出的静态对象，在这一刻执行，和上篇加载自定义算子的 `.so` 是同一个机制；
- [改名与注册模块](#pu1-rename)之后，`torch.openreg.device_count()`、`torch.openreg.set_device()` 这类调用转到 `torch_openreg.openreg` 里的同名函数，autocast、随机数种子等通用代码也按名字到这个模块里找函数；
- [生成便捷方法](#pu1-methods)是给 `torch.Tensor`、`nn.Module` 等类打上 `openreg()`、`is_openreg` 这些属性，本质是 `self.to(device="openreg:N")` 的包装；`for_storage` 默认是 `False`，OpenReg 显式打开。

### 3. `import torch` 怎样找到扩展包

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

### 4. 登记之后，几张表的样子

左边是 `c10` 里按 `DeviceType` 下标的两个数组，右边是 Dispatcher 里几个算子的 PrivateUse1 槽位：

![加载 torch_openreg 之后各登记表里 PrivateUse1 那一格：c10 的 Guard 与分配器数组、钩子与设备名，Dispatcher 里各算子的 PrivateUse1 槽位与 backendFallbackKernels_](/img/in-post/pytorch-dispatcher-privateuse1-registries.svg)

**说明**：

- **两个数组的下标是 `DeviceType`，不是 DispatchKey**：`DeviceType::PrivateUse1` 的值是 20，CPU 是 0、CUDA 是 1、XPU 是 12。ROCm 构建里 `HIPGuardImplMasqueradingAsCUDA` 写进的是下标 1 那一格，这就是「借用 CUDA」在数据结构上的样子。左边两格怎样被调用，见[第四章](#四设备运行时guardallocator-与钩子)。
- **右边的格子不都是 OpenReg 写的**：有的直接注册，有的是 PyTorch 自带的默认实现，有的复制了回退函数，见[第六章](#六缺的算子)。

> [!NOTE] Java 经验参照：JDBC 驱动的自动加载
> entry point 自动加载和 JDBC 4.0 的驱动加载是同一个套路：驱动 jar 在 `META-INF/services/java.sql.Driver` 里登记实现类，`DriverManager` 初始化时用 `ServiceLoader` 把它们都加载一遍，驱动类的静态初始化块调用 `DriverManager.registerDriver` 把自己登记进去；用户代码只写 `getConnection("jdbc:…")`，按 URL 前缀选驱动，就像这里按设备名选后端。不同在出错的处理：`DriverManager` 吞掉单个驱动加载时的异常，其余驱动照常可用；PyTorch 让 `import torch` 直接失败。

## 四、设备运行时：Guard、Allocator 与钩子

### 1. PyTorch 有通用代码，缺的是设备操作

创建张量、切换设备这些流程，PyTorch 已经写好了，各种设备共用。它不知道的只有最后一步：这块卡的当前设备怎样切换，内存用哪个函数申请。所以它留了两个接口，由设备扩展各给一个实现：

| 接口 | 回答的问题 | 登记在 |
|---|---|---|
| **Guard**（`DeviceGuardImplInterface`） | 当前是哪块设备，怎样切到另一块 | `device_guard_impl_registry[DeviceType]` |
| **Allocator**（`c10::Allocator`） | 怎样申请和释放设备内存 | `allocator_array[DeviceType]` |

Table: 设备运行时的两个主要接口

「当前设备」是一个状态：很多运行时的申请内存函数不带设备参数，默认申请在当前设备上。

### 2. 在 openreg:1 上分配一个张量

当前设备是 0 号，要在 1 号上建一个 (2, 3) 的 float32 张量：

![在 openreg:1 上分配 24 字节：Guard 构造时把当前设备从 0 切到 1，分配器在当前设备 1 上申请内存，Guard 析构时切回 0](/img/in-post/extending-pytorch-new-hardware-with-privateuse1-guard-timeline.svg)

顺序不能颠倒：分配器只看当前设备，没有先切过去，内存就会申请在 0 号上。建张量的算子 `empty.memory_format` 正是这样写的：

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
- [这个 KeySet](#emp-keys) 就是新张量的后端 Key：`empty_generic` 用它构造 `TensorImpl`，构造函数再按后端补上 AutogradPrivateUse1、AutocastPrivateUse1 和 ADInplaceOrView。[第二章](#2-privateuse1预留的一列)说的四个 Key 从这里来；
- [`GetAllocator`](#emp-alloc) 读 `allocator_array[PrivateUse1]`，得到 `OpenRegDeviceAllocator`。它的 `allocate(nbytes)` 先问运行时当前是哪个设备，再在那个设备上分配，也就是 Guard 刚切过去的那个；
- [`empty_generic`](#emp-generic) 是 ATen 里所有设备共用的建张量函数，CPU、CUDA 的 `empty` 也调它，只是传进去的分配器和 KeySet 不同。

### 3. stream、event 与钩子

`OpenRegGuardImpl` 要实现的 `DeviceGuardImplInterface` 不只管设备，还管 stream 和 event：`getStream` / `exchangeStream` 取和换当前 stream，`record` / `block` / `queryEvent` / `elapsedTime` 是 event 的记录、等待、查询和计时。`torch.Stream`、`torch.Event` 以及 Autograd 引擎在反向时切 stream，都通过这个接口调用，不分是哪种设备。

钩子 `OpenRegHooksInterface` 补的是剩下的全局能力：

- `init`：第一次用到设备时才初始化运行时；
- `getDefaultGenerator`：给出每个设备的随机数生成器，`torch.randn(..., device="openreg")` 要用；
- `getPinnedMemoryAllocator`：给出锁页主机内存的分配器。

现在能在卡上得到一块没有内容的内存。把数据搬进去、换个形状看它，要靠算子。

## 五、最小算子集合：只管内存，不做计算

### 1. 先写 13 个

接入文档（`docs/source/accelerator/operators.md`）说内置算子「超过 3500 个（含变体）」，建议新设备先实现一个最小集合。OpenReg 注册的是这 13 个：

```cpp title="torch_openreg/csrc/aten/OpenRegMinimal.cpp：最小算子集合（v2.16.0，节选）"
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

它们管的都是「内存在哪、怎么搬、怎么看」，没有一个做计算。

### 2. `x.to("openreg")` 用到哪几个

![x.to("openreg") 的数据流：主机内存里的 6 个数，empty_strided 在设备上申请 24 字节，_copy_from 搬过去；view(3, 2) 不搬数据，两个张量看同一块设备内存](/img/in-post/extending-pytorch-new-hardware-with-privateuse1-to-and-view.svg)

1. `.to("openreg")` 落到算子 `_to_copy`。它的实现是 PyTorch 自带的，不挑设备：先建目标张量，再拷数据。
2. 建目标张量时调 `at::empty_strided`，按 `device` 参数分发到 OpenReg 的 `wrapper_empty_strided`，用上一章的 Guard 和分配器在设备上申请 24 字节。
3. 拷数据时调 `copy_`。它也是自带的实现，发现目标设备不是 CPU、CUDA、MPS、XPU 这类树内设备，就转调 `at::_copy_from(src, dst)`。
4. `_copy_from` 的两个参数一个在 CPU、一个在 openreg，KeySet 合并后同时有 CPU 和 PrivateUse1。后端 Key 里 PrivateUse1 的优先级比 CPU 高，于是取到 OpenReg 的 `wrapper__copy_from`，6 个数搬上设备。

真实的卡在第 4 步调自己运行时的主机 → 设备拷贝；OpenReg 的设备内存其实是主机内存，所以用 `at::from_blob` 把两边都看成 CPU 张量再拷。

### 3. 视图为什么必须自己写

`x.view(3, 2)` 不搬数据，只是用新的 shape 和 stride 看**同一块**设备内存（图里右侧的两份元数据）。这种结果只能在设备上构造，不能到 CPU 上算完再拷回来，因为拷回来的是另一块内存，改了它，`x` 不会变。所以 `view`、`as_strided`、`_reshape_alias` 在最小集合里。

`x`、`y` 都已经在卡上，但表里没有任何一格是加法。

## 六、缺的算子

### 1. 一个格子有哪几种来源

没有直接注册，不等于格子是空的。库加载时，PyTorch 为每个算子的 PrivateUse1 格依次看四处，取第一个有的：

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

| 来源 | 在 openreg 上的例子 | 谁写的 | 在哪里算 |
|---|---|---|---|
| 直接注册 | `empty.memory_format`、`view`、`_copy_from` | 设备扩展 | 卡上 |
| 默认实现 | `_to_copy`、`copy_`（手写）；`add.Tensor`、`mm`（Codegen 生成） | PyTorch | 自己不算数值，调别的算子，每个再各自查表 |
| 拆成小算子 | `softmax.int`、`rms_norm` | PyTorch | 同上 |
| 后端回退 | `add.out`、`mm.out` | 设备扩展注册一次，对所有算子生效 | CPU |

Table: PrivateUse1 一格的四种来源

顺序由 `OperatorEntry::computeDispatchTableEntryWithDebug` 决定，[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)讲过它对任意一列的规则，这里只是代入 PrivateUse1。

> [!NOTE] 拆成小算子的，平时走不到 PrivateUse1 这一格
> `CompositeImplicitAutograd` 的实现同时填进各个 Autograd 格，调用在 AutogradPrivateUse1 那一格就展开了。`inference_mode` 下 Autograd Key 被排除，才直接取 PrivateUse1 这一格，里面是同一个函数，结果一样。
>
> 以 `rms_norm` 为例：它展开后调 `_fused_rms_norm`；后者在 CUDA、MPS、XPU 上有专用 kernel，在 PrivateUse1 上没有，于是再展开成 `pow`、`mean`、`add_`、`rsqrt`、`mul`，这些小算子在 OpenReg 上又各自落到回退。

### 2. `add.Tensor` 有默认实现，`add.out` 没有

`x + y` 调用的是 `add.Tensor`。它的声明里写着 `structured_delegate: add.out`，意思是「我和 `add.out` 算的是同一件事，只差输出由谁分配」。Codegen 因此为它生成一份不挑设备的默认实现：

```cpp title='Codegen 为 add.Tensor 生成的默认实现（RegisterCompositeExplicitAutogradNonFunctional，去掉命名空间）'
at::Tensor wrapper_CompositeExplicitAutogradNonFunctional_add_Tensor(
    const at::Tensor & self, const at::Tensor & other, const at::Scalar & alpha) {
  structured_add_Tensor_default_backend_functional op;
  // !ref def-meta
  op.meta(self, other, alpha);
  // !ref def-out
  at::add_outf(self, other, alpha, op.outputs_[0]);
  return std::move(op.outputs_[0]);
}
```

- [`op.meta`](#def-meta)：推导出输出是 (2, 3)、float32，再用 `at::empty` 在 `x` 所在的设备上分配它，这里用到的正是最小集合里的 `empty.memory_format`。
- [`at::add_outf`](#def-out)：把加法交给 `add.out`，写进刚分配的输出。这是一次新的分发。

`add.out` 自己没有默认实现，因为它就是那个要真正做计算的算子。OpenReg 没有注册它，所以它的 PrivateUse1 格里是**后端回退**。`mul.Tensor`、`mm` 等带 `structured_delegate` 的算子都是这样。

### 3. 后端回退：一个函数兜住整列

```cpp title='torch_openreg/csrc/aten/OpenRegMinimal.cpp：注册全局回退（v2.16.0）'
TORCH_LIBRARY_IMPL(_, PrivateUse1, m) {
  m.fallback(
      torch::CppFunction::makeFromBoxedFunction<&wrapper_cpu_fallback>());
}
```

命名空间写 `_` 表示所有算子。`wrapper_cpu_fallback` 被复制进 PrivateUse1 这一列每个仍空着的格子。没有注册回退时，这些格子是空的，`x + y` 会报错：

```text title='没有注册回退时的报错'
NotImplementedError: Could not run 'aten::add.out' with arguments from the 'openreg' backend.
```

报的是 `add.out` 而不是 `add.Tensor`，因为前面的默认实现已经执行了。

一个函数要接住几千个参数各不相同的算子，只能用统一的签名 `(const OperatorHandle&, Stack*)`，这就是 boxed 约定：参数依次装成 `IValue` 放在一个栈上，靠 `op.schema()` 知道每个位置是什么类型。

## 七、退回 CPU 的一次 `x + y`

### 1. 从 `add.Tensor` 走到回退函数

| 第几步 | 算子 | 查到的格子 | 做了什么 |
|---|---|---|---|
| 1 | `add.Tensor` | AutogradPrivateUse1：Autograd 包装 | `x`、`y` 不需要梯度，不记录，再查一次表 |
| 2 | `add.Tensor` | PrivateUse1：默认实现 | 推导形状 |
| 3 | `empty.memory_format` | PrivateUse1：OpenReg 自己写的 | 在卡上分配 `out`，24 字节，内容未定 |
| 4 | `add.out` | PrivateUse1：回退函数 | 退回 CPU 计算 |
| 5 | `add.out` | CPU：CPU kernel | 算出 6 个数 |

Table: x + y 在 openreg 上依次经过的格子

进到第 4 步时，栈上有四项：`x`、`y`、`alpha = 1`、`out`。三个张量都在卡上，CPU kernel 读不到，于是开始搬数据。

### 2. 四次拷贝各是什么

![x + y 退回 CPU 的四次拷贝：x、y、out 依次从设备拷到主机，CPU 把 11 22 33 44 55 66 写进 out 的副本，再从主机拷回设备上的 out](/img/in-post/extending-pytorch-new-hardware-with-privateuse1-four-copies.svg)

| 次序 | 拷什么 | 方向 | 字节 | 为什么要拷 |
|---|---|---|---|---|
| 1 | `x` | 设备 → 主机 | 24 | CPU kernel 要读 |
| 2 | `y` | 设备 → 主机 | 24 | CPU kernel 要读 |
| 3 | `out` | 设备 → 主机 | 24 | 内容没有用，但它是张量参数，一律先拷 |
| 4 | `out` 的副本 | 主机 → 设备 | 24 | 结果写在副本里，设备上的 `out` 还没变 |

Table: 一次 x + y 的四次跨设备拷贝，每次 6 个 float32

第 3 次看起来多余：`out` 马上会被整个覆盖。回退函数不知道这一点。它对所有算子是同一段代码，从 Schema 里只看得出 `out` 会被**改写**，看不出旧值会不会被读到。`add_` 这样的算子就要先读旧值再写，所以只能都拷。

四次一共 96 字节，而加法本身只有 6 次。

### 3. 对应的四段代码

PyTorch 提供的 `at::native::cpu_fallback` 就按这个顺序写成四步：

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

- [第一步](#fb-step1)把栈上每个张量参数[拷到 CPU](#fb-tocpu)，换下栈上原来的设备张量；参数里有 `Device` 的，记下目标设备、把它改成 CPU。结果的设备默认取第一个张量参数的设备；
- [第二步](#fb-step2)用只含 CPU Key 的 KeySet 对同一个算子再分发一次，跑的是 CPU kernel，结果留在栈上；
- [第三步](#fb-step3)处理会改输入的算子（Schema 里带 `Tensor(a!)` 的，如 `add.out` 的 `out`、`add_` 的 `self`）：CPU 上的副本被改了，要用 `_copy_from_and_resize` 写回原来的设备张量；
- [第四步](#fb-step4)换下栈上的返回值。返回值就是某个 `Tensor(a!)` 参数时，第三步已经写回，直接把原来的设备张量放回栈，不再拷贝；否则把 CPU 结果用 `.to(tgt_device)` 拷回设备。

第 3 次拷贝发生在第一步，第 4 次发生在第三步；第四步在这里不拷贝，因为返回值就是 `out` 本身。栈在前后的样子：

![cpu_fallback 前后的 IValue 栈：设备上的 x、y、out 拷到 CPU，CPU kernel 写进 out 的副本，再写回设备上的 out](/img/in-post/pytorch-dispatcher-cpu-fallback-stack.svg)

> [!NOTE] x - y 在 OpenReg 上是三次
> OpenReg 用 `m.impl("sub.Tensor", ...)` 把同一个回退函数直接注册在 `sub.Tensor` 上。直接注册排在默认实现前面，所以进回退时栈上还没有 `out`：两次下行（`x`、`y`），CPU 新建一个结果，第四步用 `.to()` 拷回设备，一共三次。

### 4. 代价有多大

- **拷贝打断异步**：设备上的算子通常排进 stream 就返回，拷回 CPU 却要等 `x`、`y` 真的算完，设备和主机在这里同步一次。
- **代价随数据量放大**：如果回退的是 16 个 token 的输入（16×4096）乘一个 4096×4096 bf16 权重的 `mm`，每次调用光权重就要拷 32 MiB 回主机，按 PCIe 4.0 x16 单向理论带宽 32 GB/s 约 1 ms；在卡上算，这个 `mm` 主要花在把权重从显存读一遍，按 2 TB/s 的显存带宽约 17 µs（两个数都是按带宽的估算，不含 CPU 计算）。`mm` 回退的也是 `mm.out`，输出同样多拷一趟，16×4096 个 bf16 只有 128 KiB，相对权重可以忽略。

所以回退适合先把模型跑通，再用 Profiler 找出回退最多、最慢的算子，逐个补上卡上的 kernel。

### 5. 视图算子不能回退

视图要和原张量共用同一块存储（[第五章](#3-视图为什么必须自己写)），CPU 上建出来的结果做不到。`cpu_fallback` 遇到返回视图的算子时，按参数 `error_on_views` 报错，或者告警后照常拷回。后一种情况下程序能继续跑，得到的却是一份拷贝，写它不会改到原张量。

### 6. 三种回退写法

退回 CPU 是静默发生的，用户只会觉得慢。要不要让它静默，由设备扩展决定：

| 写法 | 注册方式 | 效果 |
|---|---|---|
| 全局回退 | `TORCH_LIBRARY_IMPL(_, PrivateUse1, m)` 里 `m.fallback(...)` | 所有没实现的算子都退回 CPU |
| 全局回退 + 黑名单 | 回退函数里先查名单，名单里的 `TORCH_CHECK(false, ...)` | 大部分退回 CPU，名单里的直接报错，不会悄悄变慢 |
| 单个算子回退 | `m.impl("sub.Tensor", makeFromBoxedFunction<&wrapper_cpu_fallback>())` | 只有点名的算子退回 CPU，其余没实现的照常报错 |

Table: PrivateUse1 设备的三种回退写法

OpenReg 用的是第二种，名单写在回退函数开头：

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

名单只对落到回退的算子有效。这里的 `aten::abs` 只演示写法：OpenReg 另外直接注册了 `abs.out`，`torch.abs(x)` 走的是那个 kernel，到不了回退函数。

> [!TIP] 练习 1：看 PrivateUse1 一格里填的是什么
> 在装好 PyTorch v2.16.0 的环境里进入 OpenReg 的目录，执行 `python -m pip install --no-build-isolation -e .`，然后运行下面的脚本。方括号里是来源：`kernel` 是直接注册，`default backend kernel` 是默认实现，`backend fallback` 是回退。尤其看 `add.Tensor` 和 `add.out` 的差别。

```python title="练习 1：打印四个算子的 PrivateUse1 槽位来源"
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

> [!TIP] 练习 2：数一数拷贝
> 在 `csrc/aten/native/Minimal.cpp` 的 `cpu_fallback`、`_copy_from`、`_copy_from_and_resize` 开头各加一行打印（算子名，或两个张量的设备和字节数），重新安装后执行 `z = x + y`。应当看到 1 次回退、1 次 `_copy_from_and_resize`、4 次 `_copy_from`。最后一次 `_copy_from` 是 `_copy_from_and_resize` 内部调的，和它算同一次拷贝。再换成 `x - y`，对照前面的三次。

## 八、与 `torch.compile` 的接口

前面讲的都是 Eager 路径：每个算子各自查表。`torch.compile` 先把一段 Python 代码捕获成一张图，再为整张图生成 kernel，不逐个查 Operator Table（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）。做捕获的是 **Dynamo**，生成 kernel 的是 **Inductor**，新卡要在两处各登记一次：

| 环节 | 登记接口 | 提供什么 |
|---|---|---|
| Dynamo | `torch._dynamo.device_interface.register_interface_for_device(device, DeviceInterface 子类)` | 追踪和生成的代码在运行时查询、切换当前设备和 stream，同步设备，读设备属性 |
| Inductor | `torch._inductor.codegen.common.register_backend_for_device(device, Scheduling, PythonWrapperCodegen, CppWrapperCodegen, …)` | 这块卡上的 kernel 怎样生成（Scheduling），以及调用这些 kernel 的外层代码怎样生成（wrapper codegen） |

Table: 新设备接入 torch.compile 的两处登记（PyTorch v2.16.0）

**说明**：

- **Inductor 的登记可以推迟到第一次编译**：Inductor 初始化后端时（`init_backend_registration`）先看 `torch.<设备名>` 模块里有没有 `_inductor_backend_init` 函数，有就调它，由它自己调 `register_backend_for_device`，这样不编译的用户在 `import torch` 时不用付加载代码生成器的时间；没有这个函数，再取名为 `Scheduling`、`PythonWrapperCodegen`、`CppWrapperCodegen` 的三个属性，都有就自动注册；
- **OpenReg 只做了 Dynamo 这一半**：`torch_openreg/compiler.py` 登记了 `DeviceInterface`，另外用 `register_backend` 注册了名为 `openreg` 的编译后端。`torch.compile(model, backend="openreg")` 能捕获图，但这个后端只清理死代码、把图原样交回去，图里的算子仍然逐个走 Dispatcher，缺的照样回退 CPU；
- **Inductor 那一半的例子在 `test/inductor/test_extension_backend.py`**：它把 PrivateUse1 改名为 `extension_device`，用 `register_backend_for_device` 注册一套基于 C++ 代码生成的 Scheduling 和 wrapper，再对 `a * b + c` 调 `torch.compile`。没有这一处登记，默认的 `backend="inductor"` 不会为这块卡生成 kernel。

## 九、本文小结

### 1. 接入一块新卡的顺序

| 顺序 | 做什么 | 做完之后能跑什么 |
|---|---|---|
| 1 | 改名：`rename_privateuse1_backend` | `torch.device("openreg")` 能解析 |
| 2 | Guard 与 Allocator | 通用代码能切换设备、分配内存 |
| 3 | 13 个最小算子 | `x.to("openreg")`、`x.view(...)`、`x.item()` |
| 4 | 全局回退到 CPU | `x + y` 和绝大多数算子，结果正确，但慢 |
| 5 | 按 Profiler 补热点算子的 kernel | 同样的代码变快 |
| 6 | Dynamo、Inductor 的登记 | `torch.compile` 为这块卡生成 kernel |

Table: 接入一块新卡的六步

### 2. 几个容易混淆的名字

| 名字 | 是什么 | 在哪里 |
|---|---|---|
| PrivateUse1 | 预留的后端 DispatchKey，树外加速卡用的那一列 | `c10/core/DispatchKey.h` |
| `DeviceType::PrivateUse1` | 同名的设备类型，值是 20，用作 Guard 和分配器两个数组的下标 | `c10/core/DeviceType.h` |
| `openreg` | 设备名，`rename_privateuse1_backend` 起的 | `c10` 的 `privateuse1_backend_name` |
| 默认实现 | Codegen 为 `add.Tensor` 这类算子生成的：分配输出，再调 `.out` | 注册在 `CompositeExplicitAutogradNonFunctional` 上，展开到各后端的空格子 |
| backend fallback | 一列共用的兜底函数 | `m.fallback` 写进 `Dispatcher::backendFallbackKernels_`，再复制到没有实现的格子 |
| `cpu_fallback` | PyTorch 提供的一个回退函数：拷到 CPU、计算、拷回 | `aten/src/ATen/native/CPUFallback.cpp` |

Table: 几个容易混淆的名字

### 3. 两篇合起来：给表加一行，给表加一列

两篇共同的问题是：**PyTorch 里没有的算子、没有的设备，怎样接进去，让用户照常写 PyTorch 代码？**

1. **入口都是 Operator Table。** 一行是一个算子，一列是一个 DispatchKey，调用时查表找函数。往格子里填函数，就是扩展（上篇[第一章](/extending-pytorch-cpp-extensions-and-custom-operators.html#一总览给-operator-table-加一行)）。
2. **填格子的方法也相同。** C++ 代码编成 `.so`，加载时自己登记进表里（上篇[第四章](/extending-pytorch-cpp-extensions-and-custom-operators.html#四让-c-代码变成算子)）。加算子要先用 `TORCH_LIBRARY` 声明 Schema（上篇[第二章](/extending-pytorch-cpp-extensions-and-custom-operators.html#二先定契约schema)）；加设备时算子是现成的，只用 `TORCH_LIBRARY_IMPL` 填格子（[第五章](#五最小算子集合只管内存不做计算)）。
3. **加一行，就把这一行要用的几格填完。** CPU、CUDA、反向、Fake，填完后测试、打包（上篇[第五章](/extending-pytorch-cpp-extensions-and-custom-operators.html#五阶段二cpu-实现)到[第九章](/extending-pytorch-cpp-extensions-and-custom-operators.html#九打包与-abi)）。
4. **加一列，要先让 PyTorch 认识这种设备。** 占用预留的 PrivateUse1，登记设备名，再提供切换设备、分配内存的运行时（[第二章](#二一块卡怎样拿到-dispatchkey)到[第四章](#四设备运行时guardallocator-与钩子)）。
5. **这一列有几千格，不可能一次填完。** 先写 13 个只管内存的算子（[第五章](#五最小算子集合只管内存不做计算)），其余的靠默认实现和退回 CPU 兜底，结果正确，只是慢（[第六章](#六缺的算子)、[第七章](#七退回-cpu-的一次-x--y)）。
6. **最后两个方向会合。** Profiler 指出新卡上哪个算子最热，就给那一格写 kernel。检查输入、处理 stride 和 dtype，做的事与上篇写 CPU、CUDA 实现时一样，只是注册到另一个 Key。

所以接到一个需求，先问缺的是**算子**还是**设备**：缺算子，按上篇的四个阶段走；缺设备，按本篇的六步走。

### 4. 本篇涉及的源码位置

| 路径 | 内容 |
|---|---|
| `test/cpp_extensions/open_registration_extension/torch_openreg/` | OpenReg 全部代码 |
| 其中 `csrc/aten/OpenRegMinimal.cpp`、`csrc/aten/native/Minimal.cpp` | 最小算子集合的注册与实现、回退函数 |
| 其中 `csrc/runtime/` | Guard、Allocator、钩子、随机数生成器 |
| `docs/source/accelerator/` | 官方接入文档 |
| `c10/core/impl/DeviceGuardImplInterface.h`、`c10/core/Allocator.h` | 设备运行时的两个接口与登记表 |
| `aten/src/ATen/native/CPUFallback.cpp` | `cpu_fallback` |
| `aten/src/ATen/core/dispatch/OperatorEntry.cpp` | 一个格子取哪个实现 |
| `torch/_dynamo/device_interface.py`、`torch/_inductor/codegen/common.py` | 编译侧的两处登记 |

Table: 本篇涉及的源码位置

算子能在一种设备上逐个执行之后，下一个问题是怎样把许多算子合起来编译：[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)。

## 十、自测

1. 一块新卡只注册了最小算子集合和全局 `cpu_fallback`。在它上面执行 `z = x + y`（`x`、`y` 都是 1024 个 float32），会发生几次跨设备拷贝、各多少字节？

   <details markdown="1"><summary>答案</summary>

   四次：三次下行（`x`、`y`、`out`），一次上行（`out` 的副本），每次 1024 × 4 = 4096 字节。`add.Tensor` 的 PrivateUse1 格是 Codegen 生成的默认实现，它在设备上分配好 `out`，再调 `add.out`；`add.out` 的格子里才是回退函数，它把三个张量参数都拷到主机。

   </details>

2. 同样的条件，改成 `x.add_(y)`，回退发生在 `add_.Tensor` 还是 `add.out`？几次拷贝？

   <details markdown="1"><summary>答案</summary>

   `add_.Tensor` 的声明同样写着 `structured_delegate: add.out`，默认实现不分配新输出，直接以 `x` 作为 `out` 调 `add.out`，回退发生在 `add.out`。栈上三个张量是 `x`、`y`、`x`，回退不看它们是不是同一个，仍然三次下行、一次上行。

   </details>

3. 为什么 `x.view(32, 32)` 不能也靠回退？

   <details markdown="1"><summary>答案</summary>

   视图要和原张量共用同一块设备存储。回退在 CPU 上对副本做 `view`，结果只能拷回设备上一块新的内存，成了一份拷贝，写它不会改到 `x`。所以 `view`、`as_strided`、`_reshape_alias` 必须由设备扩展自己实现。

   </details>

4. 去掉 OpenReg 的全局回退，`x + y` 报错时提到的是哪个算子？为什么不是 `add.Tensor`？

   <details markdown="1"><summary>答案</summary>

   是 `aten::add.out`。`add.Tensor` 的格子不是空的，里面有默认实现，它正常执行，分配了输出；接着分发到 `add.out`，这一格既没有注册也没有默认实现，才报 `NotImplementedError`。

   </details>

5. `empty.memory_format` 里先建 `DeviceGuard` 再调分配器。交换这两步，在当前设备是 0 号时执行 `torch.empty(2, 3, device="openreg:1")`，会出什么错？

   <details markdown="1"><summary>答案</summary>

   分配器不接收设备参数，只问运行时当前是哪个设备。Guard 还没切过去，内存就申请在 0 号上，得到的张量在 0 号设备上，与用户要的 1 号不符。

   </details>

[^q0]: 新卡用预留的后端 Key PrivateUse1，设备扩展包在 `import torch` 时被自动加载（[第三章](#三import-时登记什么)），登记三类东西。一是设备名：`rename_privateuse1_backend("openreg")`。二是设备运行时：Guard 负责切换当前设备，Allocator 负责分配内存（[第四章](#四设备运行时guardallocator-与钩子)）。三是算子：13 个只管内存的最小算子，加一个对整列生效的回退函数（[第五](#五最小算子集合只管内存不做计算)、[六章](#六缺的算子)）。加法不是卡算的，是 CPU 算的：`add.Tensor` 先走 Codegen 生成的默认实现，在卡上分配 `out`，再调 `add.out`；`add.out` 没有实现，落到回退函数，它把 `x`、`y`、`out` 三个张量拷到主机，由 CPU kernel 算出结果，再拷回卡上，一共四次拷贝（[第七章](#七退回-cpu-的一次-x--y)）。要快，就给热点算子补上卡上的 kernel；要用 `torch.compile`，另外登记 Dynamo 和 Inductor 的接口（[第八章](#八与-torchcompile-的接口)）。
