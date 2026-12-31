---
layout: post
title: C++ 在 AI-Infra：从对象模型到算子扩展（总纲）
subtitle: C++ for AI-Infra, from the Object Model to Operator Extensions
tags: [C++, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-02-01 22:00:00
---

> **更新 @2026-12-31**：本系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.16.0、PyTorch v2.14.0 发布于本文日期之后。

## 内容简介：C++ 在系统里负责哪一段

《C++ 在 AI-Infra：从对象模型到算子扩展》包含**十七篇正文，另有一篇总结自测**，写给有 Java 或其他语言的工程经验、准备阅读和修改 PyTorch、vLLM 的 C++ 代码的工程师。不要求写过 C++。

以 Python 里的一次 `z = x + y` 为例。Python 只负责把调用送到边界，之后选哪个实现、怎么算、内存何时释放，都发生在 C++ 里。这些 C++ 代码在 `import torch` 时就已经加载并注册好了：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：import torch 时的加载与注册，以及一次 x + y 在 C++ 层走过的路径
flowchart TB
    SRC["<b>编译与链接（02、03）</b><br/>源码编译、链接成 libc10、libtorch_cpu、_C 等 .so"]
    REG["<b>静态注册（09、10）</b><br/>TORCH_LIBRARY 展开成静态对象，加载时把 kernel 写进 Dispatcher 的注册表"]
    PY["<b>Python 调用 x + y（13、14）</b><br/>• 把 Python 对象转成 C++ 的 at::Tensor<br/>• 释放 GIL，让其他 Python 线程能继续跑"]
    DISP["<b>Dispatcher 选择 kernel（07、08、12）</b><br/>• 按 DispatchKeySet 查分发表，取出 KernelFunction<br/>• thread_local 守卫决定哪些 DispatchKey 参与"]
    KER["<b>执行 kernel（06、11、12）</b><br/>• 模板按 dtype 实例化，float、double 各一份循环<br/>• parallel_for 分块并行"]
    OWN["<b>返回结果，释放内存（04、05）</b><br/>Tensor 是句柄（handle），引用计数归零时释放内存"]
    TOOL["<b>改代码、找错误（15–17）</b><br/>构建、调试器、sanitizer、测试"]
    SRC --> REG
    PY --> DISP --> KER --> OWN
    REG -- "import torch 完成，注册表就绪" --> DISP
    OWN -. "出错时从这里往回查" .-> TOOL
```

图里几个词先认个大概，正文会逐个展开：

- **kernel**：算子在某一种设备上的具体实现，例如 `add` 有 CPU 版和 CUDA 版。
- **Dispatcher**：PyTorch 里负责挑选 kernel 的模块，手里有一张从算子名和 `DispatchKey` 到 kernel 的注册表。
- **`DispatchKeySet`**：一次调用涉及的 `DispatchKey` 的集合，写着数据在哪种设备上、要不要记录梯度等，`Dispatcher` 据此查表。
- **`thread_local` 守卫**：`torch.no_grad()` 这类功能的实现方式，在当前线程上临时改变状态，离开时恢复。
- **GIL**：Python 的全局解释器锁，同一时刻只有持有它的线程能执行 Python 代码。

括号里是篇号。开头两步在进程启动时发生一次，中间一列是每次算子调用都要走的路径。这个系列就是把路径上每一步用到的 C++ 拆开讲。

它不是一本 C++ 教材。C++ 有几十个特性，AI-Infra 项目大量使用的只是其中一部分。本系列只讲这一部分，每个特性都从一个具体问题引出：

> **PyTorch 和 vLLM 的 C++ 源码里，这段代码为什么这样写？[^q0]**

先看最短的一个例子：

```cpp title="一行赋值"
at::Tensor y = x;      // 数据拷贝了一份吗？
```

没有。`y` 和 `x` 是两个独立的对象，各占 8 字节，里面都只有一个指针，指向同一份数据。换成 `std::vector<float>`，写法一样，却会把全部元素复制一遍：

![同样写 y = x：vector 把六个数复制了一遍，Tensor 只复制一个指针，两边共用数据](/img/in-post/cpp-for-ai-infra-one-assignment.svg)

C++ 的赋值做什么，由类型自己决定。由这一行就能引出一串问题：为什么是 8 字节，两个对象共享的数据由谁释放，GPU 上的显存又怎么还回去。系列第 04、05 篇回答的就是它们。

读完之后，应该能做到三件事：

- 打开 `c10/`、`aten/src/ATen/`、`torch/csrc/`、vLLM `csrc/` 里的文件，知道每一行在做什么；
- 写出符合这些项目风格、能通过 review 的 C++ 算子；
- 遇到编译错误、链接错误、段错误、ABI 不匹配，知道先查什么。

## 缩写

{% include glossary-table.html series="cpp-for-ai-infra" %}

## 为什么写这个系列？

### AI-Infra 的核心项目都是 C++ 内核、Python 外壳

Python 负责组织和调度，真正费时间的部分几乎全是 C++：

| 项目 | Python 层 | C++ 层 |
|---|---|---|
| PyTorch | `torch/` | `c10/`、`aten/`、`torch/csrc/` |
| vLLM | `vllm/` | `csrc/`（attention、量化、MoE、cache） |
| FlashAttention | `flash_attn/` | `csrc/`（CUTLASS 之上的 kernel） |
| Triton | `python/triton/` | `lib/`、`include/`（MLIR 编译器） |
| NCCL | — | `src/`（全部 C++/CUDA） |
| TensorRT-LLM | `tensorrt_llm/` | `cpp/` |

Table: 核心项目的 Python 层与 C++ 层目录

在这些项目里修一个算子的 bug、加一个 kernel、优化一条分发路径、适配一种新硬件，迟早会碰到 C++。

### 门槛不在 PyTorch，而在 C++

PyTorch 的扩展文档和大多数教程，会直接给出这样的代码。现在读不懂很正常，学完第 01 篇就能认出每个符号，学完整个系列能说清每一行为什么这样写：

```cpp title="scale_shift_cpu：一个典型的 PyTorch C++ 算子"
at::Tensor scale_shift_cpu(const at::Tensor& x, double alpha, double beta) {
  TORCH_CHECK(x.is_floating_point(), "expected floating point tensor");
  auto x_c = x.contiguous();
  auto out = at::empty_like(x_c);
  AT_DISPATCH_FLOATING_TYPES(x_c.scalar_type(), "scale_shift_cpu", [&] {
    const scalar_t* in = x_c.data_ptr<scalar_t>();
    scalar_t* o = out.data_ptr<scalar_t>();
    at::parallel_for(0, x_c.numel(), 4096, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i)
        o[i] = static_cast<scalar_t>(alpha) * in[i] + static_cast<scalar_t>(beta);
    });
  });
  return out;
}
```

教程假设读者不熟的是 PyTorch 的 API，但一个 Java 工程师卡住的地方，多半和 PyTorch 无关：

| 读到这里会问 | 哪一篇回答 |
|---|---|
| `const at::Tensor&` 里的 `const` 和 `&` 是什么意思，为什么不直接传 `at::Tensor`？ | [《读 C++ 源码需要的语法》](/cpp-syntax-for-reading-source.html)、[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html) |
| `TORCH_CHECK` 全是大写，是函数吗？ | [《宏与静态注册（上）》](/cpp-macros-part-1-preprocessor-and-torch-check.html) |
| `x.contiguous()` 和 `return out;` 会把数据拷贝一遍吗？ | [《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html) |
| `scalar_t` 是从哪里冒出来的？`data_ptr<scalar_t>()` 的尖括号是泛型吗？ | [《模板与泛型编程》](/cpp-templates-and-generic-programming.html) |
| `[&] { ... }` 捕获了什么，会不会用到已经销毁的变量？ | [《模板与泛型编程》](/cpp-templates-and-generic-programming.html) |
| `at::parallel_for` 的线程从哪里来，为什么不用加锁？ | [《并发（下）》](/cpp-concurrency-part-2-thread-local-and-parallelism.html) |
| `x_c` 和 `out` 的内存由谁释放？ | [《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html) |
| 这个函数怎样变成 `torch.ops` 下面的算子？ | [《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html) |
| Python 调用它时，中间经过了什么？ | [《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html) |
| 它编进哪个 `.so`，要链接哪些库？ | [《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)、[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html) |

Table: 这 14 行引出的问题，分别由哪一篇回答

讲 PyTorch 的材料对这些问题只能一句话带过，否则就变成了 C++ 教程。这个系列把那些「一句话带过」的地方展开。

### 现有材料的断层

- **经典教材**（《C++ Primer》《Effective C++》）面向所有 C++ 开发者，读完两千页，还是不知道 `intrusive_ptr` 和 `KernelFunction` 是什么。
- **新特性介绍**按 C++11、14、17、20 的版本组织，不按问题组织。
- **PyTorch 官方文档**假设读者已经会 C++。
- **「给 Java 程序员的 C++」**大多停在语法对照，不讲大型工程里真正的难点：模板、静态注册、ABI、构建系统。

本系列以 PyTorch 和 vLLM 的真实源码为教材，以 Java 为参照，再从零写一个能跑的小项目 mini-c10。

### Java 经验：哪些帮得上，哪些会误导

| Java | C++ | 帮得上的 | 会误导的 |
|---|---|---|---|
| 变量是引用 | 变量就是对象本身 | 指针、引用的概念 | 赋值默认会复制，引用要写明 |
| GC 决定何时回收 | 离开作用域就析构 | `try-with-resources` 与 RAII 目标相同 | 释放的时刻是确定的，资源还能当成员、放进容器 |
| 泛型，编译后擦除 | 模板，每个类型一份代码 | 都写成 `<T>` | `vector<int>` 和 `vector<string>` 是两个不相干的类型 |
| 接口方法默认是虚的 | 要写 `virtual` 才是虚的 | 类、继承、接口 | 没有统一的基类，选实现也不只有虚函数一种办法 |
| `ServiceLoader`、注解扫描 | 全局变量的构造函数 | 都是让实现自己注册 | 链接方式不对，注册会悄悄消失 |
| `synchronized`、`volatile`、`ThreadLocal` | `std::mutex`、`std::atomic`、`thread_local` | 锁、可见性、happens-before 的概念 | 数据竞争是未定义行为，不只是读到旧值 |
| 用到一个类时，类加载器去找 | 链接时、加载时按名字找函数 | 「找不到类」的排查经验 | 找不到就编不出来或加载不了，等不到业务代码捕获 |
| JNI | Python C API、pybind11 | 都在两个运行时的边界上 | Python 有 GIL，引用计数要自己配对 |
| 字节码和 JVM 统一 | 没有统一的 ABI | — | 编译器、标准库、PyTorch 版本不配，加载就会失败 |
| Maven、Gradle 一体化 | CMake、编译器、测试框架各管一段 | 依赖、编译、测试的分工 | 调试要单独编一份，`-O2` 下变量会消失 |

Table: 从 Java 转到 C++，哪些经验有用，哪些会出错

正文里遇到这些地方，会用「Java 经验参照」提示块再讲一次。

## 适合哪些读者？

| 你是谁 | 从哪里开始 | 可以先跳过 |
|---|---|---|
| Java / Go 后端工程师，没有系统写过 C++ | 从 01 按顺序读，这是本系列的主要读者 | 标着「进阶，可先跳过」的章节 |
| 会 C++，没接触过 PyTorch 内部 | 03、05，然后 08、10、12、13 | 01，以及各篇开头的语言部分 |
| 想读懂 PyTorch 的 Dispatcher 和算子注册 | 01、04–06，然后 07–10 | 11、15–17 |
| 准备写 CUDA kernel | 01、04–06，再读 09 的条件编译和 12 的 CUDA stream | 07、08、17 |
| 手上有一个编译或加载错误 | 02 的报错表；`undefined symbol` 看 14；版本不配看 15；崩溃看 16 | 其余 |

Table: 不同的读者从哪里开始

CUDA 是 C++ 的扩展，本系列不讲 CUDA，但讲清 CUDA 代码依赖的 C++：模板参数、用析构函数管理设备内存和 stream、按平台条件编译。

## 系列的整体主线

十七篇按语言主题分成六段。先学语法和编译，再学对象、模板、多态这些语言机制，然后是并发和与 Python 互操作，最后是工具链。后一段会用到前一段的结论：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 290}}}%%
%% 图：C++ 系列的主线：六段语言主题，以及后一段为什么接在前一段之后
flowchart TB
    subgraph S1["一、语法与编译模型：读懂源码，知道 .cpp 怎样编译、链接成 .so"]
        direction LR
        P01["<b>01 读源码需要的语法</b><br/>• 引用、类、模板参数、lambda、宏<br/>• 编译报错先看哪里<br/>• 逐行读 scale_shift_cpu"]
        P02["<b>02 编译模型</b><br/>• 预处理、编译、汇编、链接、加载<br/>• 声明与定义、ODR、符号<br/>• 报错出在哪一步"]
        P03["<b>03 工程布局</b><br/>• 命名空间<br/>• CMake 的 target 与依赖<br/>• PyTorch 为什么分成几个库"]
        P01 --> P02 --> P03
    end
    subgraph S2["二、对象与所有权：对象怎样拷贝和移动，归谁所有，何时析构"]
        direction LR
        P04["<b>04 值、引用、拷贝与移动</b><br/>• 栈、堆与值语义<br/>• 引用、指针、const<br/>• 拷贝构造、移动构造"]
        P05["<b>05 RAII 与引用计数</b><br/>• 析构函数与 RAII<br/>• unique_ptr、shared_ptr、intrusive_ptr<br/>• del x 之后，显存为什么没降"]
        P04 --> P05
    end
    subgraph S3["三、泛型、多态与静态注册：同一个接口，怎样支持多种类型、多种实现"]
        direction LR
        P06["<b>06 模板：编译期按类型生成代码</b><br/>• 实例化，每种 dtype 一份<br/>• lambda 的捕获与生命周期<br/>• AT_DISPATCH 展开成什么"]
        P07["<b>07–08 多态：运行期选择实现</b><br/>• 虚函数、std::function、CRTP<br/>• 类型擦除：KernelFunction、IValue<br/>• Dispatcher 按 DispatchKey 查表"]
        P09["<b>09–10 宏与静态注册：写进注册表</b><br/>• 预处理器、条件编译、TORCH_CHECK<br/>• 静态初始化与 TORCH_LIBRARY<br/>• 注册为什么会悄悄失效"]
        P06 --> P07 --> P09
    end
    subgraph S4["四、并发：多个线程同时执行，怎样同步，怎样隔离"]
        direction LR
        P11["<b>11 多线程与同步</b><br/>• std::thread 与数据竞争<br/>• mutex、条件变量、future<br/>• atomic 与内存序"]
        P12["<b>12 线程隔离与并行</b><br/>• thread_local 与守卫：no_grad<br/>• parallel_for 分块并行<br/>• CUDA stream"]
        P11 --> P12
    end
    subgraph S5["五、与 Python 互操作：跨语言调用，跨编译环境加载"]
        direction LR
        P13["<b>13 引用计数、GIL 与 pybind11</b><br/>• 参数和返回值的类型转换<br/>• 两边的引用计数怎样联动<br/>• 何时释放、何时重新获取 GIL"]
        P14["<b>14 ABI</b><br/>• 符号名与内存布局<br/>• undefined symbol 怎样排查<br/>• extern &quot;C&quot; 与 stable ABI"]
        P13 --> P14
    end
    subgraph S6["六、工具链：构建、调试、测试"]
        direction LR
        P15["<b>15 构建</b><br/>• CMake 与编译选项<br/>• 增量构建与 ccache<br/>• 版本矩阵"]
        P16["<b>16 调试</b><br/>• gdb / lldb、core dump<br/>• 未定义行为<br/>• ASan、UBSan、TSan"]
        P17["<b>17 测试与静态检查</b><br/>• gtest<br/>• clang-format、clang-tidy<br/>• 一个改动从写完到合入"]
        P15 --> P16 --> P17
    end
    S1 -- "语法会读了，先弄清最基本的：变量、对象和内存" --> S2
    S2 -- "会定义一个类型了，再让一份代码支持多种类型和实现" --> S3
    S3 -- "算子能注册、能调用了，换成多个线程同时执行" --> S4
    S4 -- "还有一把锁在 Python 那边：GIL" --> S5
    S5 -- "机制讲完，动手修改时要用的工具" --> S6
    classDef a fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef b fill:#fde7c8,stroke:#c98a00,color:#222
    classDef c fill:#fff8e1,stroke:#b28704,color:#222
    classDef d fill:#f3e5f5,stroke:#8e24aa,color:#222
    classDef e fill:#e0f2f1,stroke:#00796b,color:#222
    classDef f fill:#e8f5e9,stroke:#2e7d32,color:#222
    class P01,P02,P03 a
    class P04,P05 b
    class P06,P07,P09 c
    class P11,P12 d
    class P13,P14 e
    class P15,P16,P17 f
```

每一篇的写法相同：先从源码里挑一段读不懂的代码，用能直接运行的小例子讲清背后的 C++，再回到真实源码，最后讲写错了会看到什么报错。多数篇末尾会给 mini-c10 加上一块。

后面的篇会用到前面的结论，最重要的有四处：

- **不清楚一行赋值有没有拷贝，后面每一篇都会读错**：04、05 → 全部。
- **不知道模板在编译时生成代码，就看不懂分派宏和类型擦除**：06 → 08、10。
- **不知道守卫和引用计数，就看不懂 GIL 和 `Tensor` 怎样过边界**：05、12 → 13。
- **不知道符号和加载，就查不了算子消失和 `undefined symbol`**：02 → 10、14。

标题带「上 / 中 / 下」的是同一个主题，要连着读。03、15、17 讲的是工程，可以等到要自己建工程时再看，不影响读懂后面的正文。

## 章节结构与分章导读

### 1. 语法与编译模型（01–03）

1. [《读 C++ 源码需要的语法》](/cpp-syntax-for-reading-source.html)：不查资料，怎样读懂 `scale_shift_cpu` 这 14 行？[^q1] 每种语法配一个十几行、有输出的例子，只要求读懂，不要求会写。
2. [《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)：一个 `.cpp` 经过哪几步变成能加载的 `.so`？报错时，怎样判断出在哪一步？[^q2] 用三个小文件走完五步，最后手写命令链接一个 libtorch 程序。
3. [《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)：几千个源文件怎样组织成几个库？自己写的扩展该链接哪一个？[^q3]

### 2. 对象与所有权（04–05）

4. [《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)：`at::Tensor y = x;` 之后，`y` 和 `x` 是什么关系？[^q4]
5. [《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)：一个 `Tensor` 的数据，在哪一行代码被真正释放？[^q5]

04、05 是全系列的基础。Java 里对象都在堆上、变量都是引用、由 GC 回收，C++ 三样都不同。读完这两篇，看任何一段代码都能依次问：这里是拷贝、引用还是移动？现在有几个所有者？最后一个所有者在哪一行离开？

### 3. 泛型、多态与静态注册（06–10）

这一段的五篇回答同一个问题：接口只有一个，类型和实现有很多，怎样对上。模板在编译期按类型生成代码，多态在运行期选择实现，静态注册把各个实现写进 Dispatcher 的注册表。

6. [《模板与泛型编程》](/cpp-templates-and-generic-programming.html)：`scalar_t` 是哪一行定义的？`AT_DISPATCH` 里的那段 lambda 被编译了几次？[^q6]
7. [《多态（上）》](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html)：同一行调用，怎样跑到不同的代码？几种写法各要付出什么？[^q7]
8. [《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)：几千个签名各不相同的算子，怎样放进同一张表，又怎样正确地调出来？[^q8]
9. [《宏与静态注册（上）》](/cpp-macros-part-1-preprocessor-and-torch-check.html)：一个宏展开后到底是什么？`TORCH_CHECK` 为什么必须是宏？[^q9]
10. [《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)：`TORCH_LIBRARY` 块没有人调用，为什么会执行？什么时候会失效？[^q10]

### 4. 并发（11–12）

11. [《并发（上）》](/cpp-concurrency-part-1-locks-and-atomics.html)：怎样让几个线程一起干活？共用一份数据时，什么时候用锁，什么时候用 `std::atomic`？[^q11]
12. [《并发（下）》](/cpp-concurrency-part-2-thread-local-and-parallelism.html)：`torch.no_grad()` 为什么不影响别的线程？算子怎样用几个线程一起算，还不用加锁？[^q12]

### 5. 与 Python 互操作（13–14）

13. [《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)：一个 `Tensor` 从 Python 进到 C++ 再回来，经过几次转换，引用计数怎样变化，GIL 是什么状态？[^q13]
14. [《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)：编译通过了，为什么 `import` 时才报 `undefined symbol`？怎样避免？[^q14]

### 6. 工具链（15–17）

15. [《工具链（上）》](/cpp-toolchain-part-1-build.html)：一个 C++ 工程，怎样编得对，改一点又不用全部重来？[^q15]
16. [《工具链（中）》](/cpp-toolchain-part-2-debugging-and-sanitizers.html)：程序崩了，或者结果不对，怎样找到出错的那一行？[^q16]
17. [《工具链（下）》](/cpp-toolchain-part-3-tests-and-static-analysis.html)：修好的错误，怎样保证以后不再出现？[^q17]

三篇合起来是一份清单：一个 C++ 改动从写完到合入，按成本从低到高依次跑哪八步。

### 7. 系列总结与通关自测

[最后一篇](/cpp-for-ai-infra-series-recap-and-self-test.html)不讲新内容：逐篇回顾必须会的事，拎出贯穿全系列的几条线，再逐行回答开头的 `scale_shift_cpu`，最后是一套通关自测。各篇末尾的自测检验一篇有没有读懂，这一篇检验十七篇能不能连起来用。

## 贯穿全系列的实践线：mini-c10

mini-c10 仿照 PyTorch 最底层的 `c10/`，再加一个最小的 Dispatcher。它最后有一千多行，实现 `add` 和 `mul` 两个算子，能从 Python 调用，有测试。它不追求性能和功能，只有一个目标：写完它，再打开真实的 `c10/core/TensorImpl.h` 和 `Dispatcher.h`，看到的是熟悉的结构。

每一步都是一个完整的工程，可以单独编译运行：

| 步骤 | 新增什么 | 能跑出什么 | 对照的 PyTorch 源码 |
|---|---|---|---|
| `03-first-library` | 第一个库、最小的 `CMakeLists.txt` | 程序链接上 `libminic10` | `c10/CMakeLists.txt` |
| `05-first-tensor` | `intrusive_ptr`、`Allocator`、`StorageImpl`、`TensorImpl`、`Tensor` | 计数逐行变化，内存在哪一行归还 | `c10/util/intrusive_ptr.h`<br/>`c10/core/TensorImpl.h` |
| `06-kernel-by-dtype` | `ArrayRef`、类型映射、分派宏、`add`、`mul` | 同一个 `add`，float 和 double 各跑一份代码 | `aten/src/ATen/Dispatch.h` |
| `08-dispatcher` | `DispatchKey`、`KernelFunction`、`IValue`、`Dispatcher` | 同一行 `add(a, b)`，按参数跑到 CPU 或 Meta 的实现 | `aten/src/ATen/core/boxing/KernelFunction.h` |
| `09-mini-check` | `MINI_CHECK`、`Error`，dtype 改由一张表展开 | 报错带着条件原文、文件和行号 | `c10/util/Exception.h` |
| `10-self-register` | `MINI_LIBRARY`、导出宏 | `main` 之前算子已经注册好；四种链接方式的对照 | `torch/library.h` |
| `11-atomic-refcount` | 引用计数改成 `std::atomic` | 8 个线程拷贝同一个 `Tensor`，计数不丢 | `c10/util/intrusive_ptr.h` |
| `12-grad-mode-and-parallel` | `GradMode`、`NoGradGuard`、`parallel_for` | 守卫只影响自己的线程；循环切成几块 | `c10/core/GradMode.h`<br/>`aten/src/ATen/Parallel.h` |
| `13-python-module` | pybind11 模块 | 从 Python 调 `add` | `torch/csrc/autograd/python_variable.cpp` |
| `15-full-cmake` | 完整的 `CMakeLists.txt` | 构建类型、开关、编译数据库 | `CMakeLists.txt` |
| `16-sanitizer` | `USE_ASAN` 开关 | 找到一次 use-after-free | `CMakeLists.txt` 的 `USE_ASAN`<br/>`cmake/Dependencies.cmake` |
| `17-tests` | gtest 测试、`.clang-format` | 两组测试 | `c10/test/util/intrusive_ptr_test.cpp` |

Table: mini-c10 每一步新增什么、能跑出什么

目录前面的数字就是篇号。代码在 [ai-learning-labs 的 `cpp-for-ai-infra/mini-c10/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/mini-c10)，`./run.sh` 会逐步编译、运行并核对输出。各篇的小例子在[同一个目录](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra)下，也按篇号排列。

## 前置要求与说明

**前置要求**：有一门静态类型语言（Java、Go、C# 等）的工程经验，会用基本的命令行，能读简单的 Python。不要求写过 C++，不要求了解 PyTorch 内部，不要求会 CUDA。

**准备环境**：一个支持 C++20 的编译器就能开始。macOS 运行 `xcode-select --install`，Ubuntu 运行 `sudo apt install g++`，然后试一下：

```bash title="编译并运行第一个文件"
c++ -std=c++20 hello.cpp -o hello && ./hello
```

mini-c10 还要 CMake，从 13 起要 Python 和 pybind11。01–14 的例子在 Linux（g++）和 macOS（Apple clang）上都能跑；`ldd`、`GLIBCXX` 相关的部分，以及 15–17 的例子要在 Linux 上跑。全系列不需要 GPU，讲到 CUDA 的地方只读源码。Windows 不在范围内。

**版本基线**：PyTorch **v2.14.0**，vLLM **v0.35.0**，pybind11 3.1.0，C++ 标准用 **C++20**，和这两个项目一致。编译 PyTorch v2.14.0 需要 GCC 11.3 或 Clang 16 以上，CUDA 12.6 以上。讲训练的系列用的是更新的 PyTorch v2.16.0，两个系列引用同一个文件时，行号和细节可能略有不同。

**关于时效性**：对象、模板、多态、内存序这些语言机制很稳定。变化较快的是三处：CUDA 与编译器的版本配套、libtorch stable ABI 的覆盖范围、构建和检查工具的配置。使用时以官方文档为准。

**关于 PyTorch 本身**：Autograd 怎样构图、`torch.compile` 怎样工作，不在本系列里。本系列只借用它们的源码作为语言特性的例子，不需要事先了解。

## 章节目录

1. [读 C++ 源码需要的语法——类、引用、尖括号与 lambda](/cpp-syntax-for-reading-source.html)
2. [编译模型——从一个 .cpp 到可加载的 .so](/cpp-compilation-model-from-cpp-to-shared-object.html)
3. [工程布局——命名空间、库的分层与 CMake](/cpp-project-layout-namespaces-libraries-and-cmake.html)
4. [对象与所有权（上）——值、引用、拷贝与移动](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)
5. [对象与所有权（下）——RAII、智能指针与引用计数](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)
6. [模板与泛型编程](/cpp-templates-and-generic-programming.html)
7. [多态（上）——虚函数、函数指针、可调用对象与 CRTP](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html)
8. [多态（下）——类型擦除与带标签的联合体](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)
9. [宏与静态注册（上）——预处理器、条件编译与 TORCH_CHECK](/cpp-macros-part-1-preprocessor-and-torch-check.html)
10. [宏与静态注册（下）——静态初始化、自注册与代码生成](/cpp-macros-part-2-static-registration-and-codegen.html)
11. [并发（上）——多线程与同步：线程、锁、条件变量与原子操作](/cpp-concurrency-part-1-locks-and-atomics.html)
12. [并发（下）——线程隔离与并行：thread_local、parallel_for 与 CUDA stream](/cpp-concurrency-part-2-thread-local-and-parallelism.html)
13. [与 Python 之间（上）——引用计数、GIL 与 pybind11](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)
14. [与 Python 之间（下）——ABI：符号名、内存布局与 extern "C"](/cpp-python-binding-part-2-abi.html)
15. [工具链（上）——构建：CMake、编译选项与增量构建](/cpp-toolchain-part-1-build.html)
16. [工具链（中）——调试：gdb / lldb、内存错误与 sanitizer](/cpp-toolchain-part-2-debugging-and-sanitizers.html)
17. [工具链（下）——测试与静态检查：gtest、clang-format 与 clang-tidy](/cpp-toolchain-part-3-tests-and-static-analysis.html)
18. [系列总结与通关自测](/cpp-for-ai-infra-series-recap-and-self-test.html)

## 最终目标

读完这个系列，再回到开头的 `scale_shift_cpu`，应该能不查资料说清每一行。[《系列总结与通关自测》](/cpp-for-ai-infra-series-recap-and-self-test.html)里有逐行的答案，可以先自己答一遍再对照。

最终要得到的不是「会写 C++」，而是三种能力：

1. **阅读**：打开 PyTorch、vLLM 的 C++ 文件，认得出用了哪种写法，知道为什么用它。
2. **修改**：写出符合项目风格的代码，不引入内存错误和 ABI 问题。
3. **排错**：面对编译错误、链接错误、段错误和 ABI 不匹配，知道用什么工具、看哪里。

[^q0]: 因为 C++ 把很多事交给写代码的人决定，而且在编译时就要定下来：这里是拷贝还是引用，数据由谁释放，为哪些类型各生成一份代码，运行时怎样选实现，算子怎样注册，状态是每个线程一份还是大家共用，编成的库要和谁兼容。源码里看着奇怪的写法，都是在回答其中的一个。例如 `at::Tensor` 只有一个指针成员，是为了让拷贝足够便宜；`AT_DISPATCH` 是宏，是为了把一段代码按类型贴几份；`TORCH_LIBRARY` 写在函数外面，是为了在加载时自动执行。

[^q1]: 先认符号：`const T&` 是只读引用，`a::b` 是 `a` 里的 `b`，`f<T>()` 是类型填 `T`，`[&]{}` 是等着被调用的函数，全大写的是宏。再看结构：检查输入，准备输出，写好一段循环，按数据类型选一份，分给几个线程执行，返回。详见[《读 C++ 源码需要的语法》](/cpp-syntax-for-reading-source.html)。

[^q2]: 预处理、编译、汇编、链接，运行时再加载。头文件找不到是预处理；没有声明、类型不对是编译；`undefined reference`、`multiple definition` 是链接；`cannot open shared object file`、`undefined symbol` 是加载。详见[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)。

[^q3]: 由 CMake 的 `add_library` 清单决定哪些文件进哪个库，和命名空间无关。用了谁的函数就链接谁：`c10::` 的在 `libc10.so`，`at::Tensor` 和算子在 `libtorch_cpu.so`，传 Python 的 `torch.Tensor` 要 `libtorch_python.so`。详见[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)。

[^q4]: 是两个对象，指向同一个 `TensorImpl`，数据共享。`Tensor` 是 8 字节的句柄，拷贝它只拷贝里面的计数指针；想要独立的数据，要写 `x.clone()`。详见[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)。

[^q5]: 在最后一个能找到它的句柄析构的那一行，view 和计算图里保存的也算。`TensorImpl`、`StorageImpl` 的计数依次归零，最后由分配时填进去的删除器归还内存。详见[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)。

[^q6]: 由宏在每个 `case` 里用 `using scalar_t = …` 定义。`AT_DISPATCH_FLOATING_TYPES` 把 lambda 的文本贴了两份，一份是 `double`，一份是 `float`，各编译一次。详见[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)。

[^q7]: 虚函数、函数指针、`std::function`、`function_ref` 把函数地址存起来，运行时取出再跳转，每次有一点代价；模板参数和 CRTP 在编译时就选好，能内联，但不能放进同一个容器。详见[《多态（上）》](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html)。

[^q8]: 存的时候擦掉签名，只留地址，所有实现就成了同一种类型 `KernelFunction`。调用时，知道签名的一方把地址转回去；不知道签名的一方把参数装进 `Stack`，由注册时生成的包装函数取出来。详见[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)。

[^q9]: 是编译之前替换进来的一段文字，`TORCH_CHECK` 展开成一个 `if`。只有宏能做到：失败时才拼消息，拿到调用处的文件和行号，拿到条件的原文。详见[《宏与静态注册（上）》](/cpp-macros-part-1-preprocessor-and-torch-check.html)。

[^q10]: 宏把它变成一个函数，由一个全局变量的构造函数调用，加载 `.so` 时自动运行。放进静态库又没有人引用时，会被链接器丢掉；依赖别的文件里的全局变量时，会因为初始化的先后出错。详见[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)。

[^q11]: 用 `std::thread` 启动，用 `join()` 等它结束。几个数据要一起变，或者是容器，用 `std::mutex`；只有一个数，每次修改都是一个操作，用 `std::atomic`。要等别的线程，用条件变量或 `future`。详见[《并发（上）》](/cpp-concurrency-part-1-locks-and-atomics.html)。

[^q12]: 梯度开关是 `thread_local` 变量，每个线程有自己的一份。算子把循环切成几段，各线程只写自己的那一段；GPU 任务排进 stream。没有两个线程写同一处，所以不用加锁。详见[《并发（下）》](/cpp-concurrency-part-2-thread-local-and-parallelism.html)。

[^q13]: 进去 3 次转换，出来 2 次，都不拷贝数据；输入的 C++ 计数 1 → 2 → 1，Python 计数跟着加一次、减一次；GIL 在转换时持有，跑算子时释放。详见[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)。

[^q14]: 动态链接器到加载时才按名字找符号，而名字里编进了参数类型，版本或编译选项不同就可能对不上。避免的办法是编译和运行用同一个 PyTorch 版本，或者改用只依赖 C 接口的 libtorch stable ABI。详见[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)。

[^q15]: 编得对：用 `find_package` 找到依赖，按用途选构建类型，标准、编译器、CUDA 三个版本配套。不用全部重来：Ninja 按时间挑出要重编的文件，ccache 按内容取回编过的结果。详见[《工具链（上）》](/cpp-toolchain-part-1-build.html)。

[^q16]: 崩了，用 gdb 或 core dump 拿到栈，找第一个自己写的函数。没崩但结果不对，用 ASan 和 UBSan 重编一份，让错误当场报告；怀疑多线程就用 TSan。详见[《工具链（中）》](/cpp-toolchain-part-2-debugging-and-sanitizers.html)。

[^q17]: 写成测试，并把实现改错一次，确认测试真的会失败；不用运行就能发现的，交给 clang-tidy；然后放进 CI，每次改动都重跑。详见[《工具链（下）》](/cpp-toolchain-part-3-tests-and-static-analysis.html)。
