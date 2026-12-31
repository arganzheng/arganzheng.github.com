---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（18）：系列总结与通关自测"
subtitle: "C++ for AI-Infra: Series Recap and Final Self-Test"
tags: [C++, AI-Infra]
catalog: true
date: 2026-02-11 20:00:00
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 PyTorch v2.14.0 发布于本文日期之后。

十七篇正文回答了一个问题：**PyTorch 和 vLLM 的 C++ 源码里，这段代码为什么这样写**。答案在各篇里反复出现：C++ 把很多事交给写代码的人决定，而且多数要在编译时就定下来。

以最常见的 `<T>` 为例。Java 的 `List<Integer>` 和 `List<String>` 运行时是同一份代码；C++ 的 `vector<int>` 和 `vector<string>` 是两个不相干的类型，各编译一份。于是「支持哪些类型」必须在编译前写清楚，这才有了 `AT_DISPATCH` 这样的宏。

本文不讲新内容，做三件事：把十七篇压成一张表并逐篇回顾，找出贯穿全系列的几条线，再给一套通关自测。各篇末尾的自测检验一篇有没有读懂，这里检验十七篇能不能连起来用。

> **读完全系列，应该能回答哪些问题？[^q0] 哪些结论必须能脱口而出？[^q1] 怎样判断自己是「读过」还是「掌握」了？[^q2]**

## 一、总览：系列回答的问题与主线

各篇之间的依赖如下，箭头上写的是后面要用到的结论：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：C++ 系列全景：十七篇之间谁用到谁的结论
flowchart TB
    subgraph S1["一、语法与编译模型"]
        direction LR
        P1["<b>01 语法</b><br/>• 引用、类、模板参数<br/>• lambda、宏"]
        P2["<b>02–03 编译模型、工程布局</b><br/>• 五步，报错在哪一步<br/>• 符号、库、依赖"]
        P1 --> P2
    end
    subgraph S2["二、对象与所有权"]
        direction LR
        P4["<b>04 值、引用、拷贝与移动</b><br/>• 赋值做什么由类型定义<br/>• 移动只换所有者"]
        P5["<b>05 RAII 与引用计数</b><br/>• 离开作用域就析构<br/>• 计数归零才释放"]
        P4 --> P5
    end
    subgraph S3["三、泛型、多态与静态注册"]
        direction LR
        P6["<b>06 模板</b><br/>• 编译期，每种类型一份<br/>• AT_DISPATCH"]
        P7["<b>07–08 多态</b><br/>• 运行期选择实现<br/>• 类型擦除、KernelFunction"]
        P9["<b>09–10 宏与静态注册</b><br/>• 预处理器文本替换<br/>• 加载时写进注册表"]
        P6 --> P7 --> P9
    end
    subgraph S4["四、并发"]
        direction LR
        P11["<b>11 多线程与同步</b><br/>• mutex、条件变量<br/>• atomic 与内存序"]
        P12["<b>12 线程隔离与并行</b><br/>• thread_local 与守卫<br/>• parallel_for、stream"]
        P11 --> P12
    end
    subgraph S5["五、与 Python 互操作"]
        direction LR
        P13["<b>13 引用计数、GIL、pybind11</b><br/>• 类型转换、两个计数<br/>• 释放与重新获取 GIL"]
        P14["<b>14 ABI</b><br/>• 符号名、内存布局<br/>• undefined symbol"]
        P13 --> P14
    end
    P15["<b>六、工具链：15–17</b><br/>• 构建、调试、sanitizer、测试"]
    S1 -- "认得符号，知道代码在哪个库" --> S2
    S2 -- "句柄、引用计数、对象的生命周期" --> S3
    S3 -- "注册表和引用计数会被多个线程访问" --> S4
    S4 -- "守卫：释放和重新获取 GIL 也靠它" --> S5
    S1 -- "符号与加载：14 靠它" --> S5
    S5 -- "动手修改时要用的工具" --> P15
```

| 篇 | 问题 | 一句话结论 | 必记 |
|---|---|---|---|
| [01 读源码需要的语法](/cpp-syntax-for-reading-source.html) | 不查资料，怎样读懂 `scale_shift_cpu`？ | 先认每个符号属于哪一类，再看整体结构 | `const T&` 只读、不拷贝<br/>全大写的多半是宏 |
| [02 编译模型](/cpp-compilation-model-from-cpp-to-shared-object.html) | `.cpp` 怎样变成 `.so`，报错出在哪一步？ | 预处理、编译、汇编、链接，运行时再加载；每一步的报错长相不同 | `undefined reference` 是链接<br/>`undefined symbol` 是加载 |
| [03 工程布局](/cpp-project-layout-namespaces-libraries-and-cmake.html) | 源文件怎样组织成库，扩展链接哪一个？ | CMake 的清单决定文件进哪个库，和命名空间无关 | `_C` → `torch_python` → `torch`（空壳）→ `torch_cpu` → `c10` |
| [04 对象与所有权（上）](/cpp-objects-and-ownership-part-1-values-references-copy-move.html) | `at::Tensor y = x;` 之后是什么关系？ | 两个 8 字节的句柄，指向同一个 `TensorImpl` | 赋值做什么由类型定义<br/>要独立的数据，写 `clone()` |
| [05 对象与所有权（下）](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html) | 数据在哪一行释放？ | 最后一个能找到它的句柄析构的那一行 | view 会让数据活着<br/>CUDA 的删除器还给缓存池 |
| [06 模板与泛型编程](/cpp-templates-and-generic-programming.html) | `scalar_t` 从哪来，lambda 编译几次？ | 宏在每个 `case` 里定义它；列几种 dtype 就编几份 | `FLOATING_TYPES` 是 2 份，没有 `Half` |
| [07 多态（上）](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html) | 同一行调用，怎样跑到不同的代码？ | 把函数地址存起来，运行时取；或者编译时就选好 | 当场用 `function_ref`，要存用 `std::function` |
| [08 多态（下）](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html) | 签名不同的算子怎样放进同一张表？ | 擦掉签名只存地址，由知道签名的一方转回去 | `KernelFunction` 没有虚调用<br/>不知道签名就走 `Stack` |
| [09 宏与静态注册（上）](/cpp-macros-part-1-preprocessor-and-torch-check.html) | 宏展开后是什么，`TORCH_CHECK` 为什么是宏？ | 编译前替换进来的文字；函数做不到失败才拼消息 | 拿不准就用 `-E` 看 |
| [10 宏与静态注册（下）](/cpp-macros-part-2-static-registration-and-codegen.html) | 没人调用的 `TORCH_LIBRARY` 为什么会执行？ | 全局变量的构造函数，在库加载时运行 | 直接链静态库，注册会消失，不报错 |
| [11 并发（上）](/cpp-concurrency-part-1-locks-and-atomics.html) | 共用数据时，用锁还是用 `atomic`？ | 几个数据一起变用锁；一个数、一步改完用 `atomic` | 计数加用 `relaxed`，减用 `acq_rel` |
| [12 并发（下）](/cpp-concurrency-part-2-thread-local-and-parallelism.html) | `no_grad` 为什么不影响别的线程？ | 开关是 `thread_local`，每个线程一份 | `parallel_for` 不带线程状态<br/>守卫要起名字 |
| [13 与 Python 之间（上）](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html) | 一个 `Tensor` 来回一趟发生什么？ | 进 3 次、出 2 次转换，不拷贝数据；跑算子时释放 GIL | 释放后不碰 Python 对象 |
| [14 与 Python 之间（下）](/cpp-python-binding-part-2-abi.html) | 为什么 `import` 时才报 `undefined symbol`？ | 加载时才按名字找，名字里编进了参数类型 | 能加载不等于没问题 |
| [15 工具链（上）](/cpp-toolchain-part-1-build.html) | 怎样编得对，又不用全部重来？ | Ninja 比时间，ccache 比内容 | 换环境就删掉构建目录 |
| [16 工具链（中）](/cpp-toolchain-part-2-debugging-and-sanitizers.html) | 怎样找到出错的那一行？ | 崩了看栈，没崩用 sanitizer | 先故意写错一次，确认工具生效 |
| [17 工具链（下）](/cpp-toolchain-part-3-tests-and-static-analysis.html) | 怎样保证错误不再出现？ | 写成测试，放进 CI，每次都跑 | 把实现改错一次，看测试会不会失败 |

Table: 十七篇的核心问题、结论与必记判据

### 1. 本文的章节安排

| 章 | 内容 |
|---|---|
| 二 | 逐篇回顾：核心问题、结论、必记、常见误解 |
| 三 | 贯穿全系列的五条线，mini-c10 怎样一步步长大，以及逐行回答 `scale_shift_cpu` |
| 四 | 常见误区表 |
| 五 | 通关自测：A 判断与计算 10 题、B 跨篇综合 5 题、C 面试题 7 题、D 掌握判据 |
| 六 | 下一步 |

Table: 本文的章节安排

## 二、逐篇回顾

### 1. 读源码需要的语法

**核心问题**：不查资料，怎样读懂 `scale_shift_cpu` 这 14 行？

**结论**：分两步。先认出每个符号属于哪一类，再看整体在做什么：检查输入，准备输出，写好一段循环，按数据类型选一份代码，分给几个线程执行，返回。

**必记**：

- `T& x` 是别人的另一个名字，改它会改到外面；`const T& x` 只读、不拷贝；`T x` 是独立的对象。
- `&` 跟在类型后面是引用，放在变量前面是取地址。
- `[&](…) { … }` 是一个函数，写下它的时候不执行。
- 对象在花括号结束时销毁，后创建的先销毁。
- 编译报错先看第一条，后面的多半是连带的。

**常见误解**：「`f<float>(x)` 里的 `<float>` 只是给编译器检查用的」。它会让编译器专门生成一份 `float` 的代码。

→ [《读 C++ 源码需要的语法》](/cpp-syntax-for-reading-source.html)

### 2. 编译模型

**核心问题**：一个 `.cpp` 经过哪几步变成能加载的 `.so`？报错时怎样判断出在哪一步？

**结论**：预处理把头文件粘贴进来，编译和汇编生成 `.o`，链接把几个 `.o` 和库合起来，运行时由加载器装入依赖的 `.so`。编译器一次只看一个文件，所以只需要声明；函数体在哪里，到链接甚至加载时才去找。

**必记**：

| 报错 | 哪一步 | 查什么 |
|---|---|---|
| `fatal error: x.h: No such file` | 预处理 | 头文件目录 |
| `not declared`、类型不对 | 编译 | 声明和类型 |
| `undefined reference`、`multiple definition` | 链接 | `nm -C` 看函数在哪个文件里 |
| `cannot open shared object file` | 加载 | `ldd`、rpath |
| `undefined symbol` | 加载 | 库的版本和编译选项 |

Table: 从报错判断出在哪一步

- 参数类型编进了符号名，`add(int, int)` 是 `_Z3addii`。用 `extern "C"` 可以关掉。
- `-L` 只告诉链接器去哪里找，运行时还要 rpath 或 `LD_LIBRARY_PATH`。
- 头文件里的函数要加 `inline`，否则几个 `.cpp` 都包含它时，链接报重复定义。

**常见误解**：「`-ltorch_cpu` 已经依赖 `libc10.so`，不用再写 `-lc10`」。自己的代码直接用到了 `c10::` 的函数，就要自己写上。

→ [《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)

### 3. 工程布局

**核心问题**：几千个源文件怎样组织成几个库？自己写的扩展该链接哪一个？

**结论**：`add_library` 的清单决定哪些文件进哪个库，`target_link_libraries` 决定库之间的依赖。命名空间只影响名字，不说明代码在哪个库里。

**必记**：

- 依赖只有一个方向：`_C` → `libtorch_python` → `libtorch`（空壳）→ `libtorch_cpu` → `libc10`。
- 用了谁的函数就链接谁。传 Python 的 `torch.Tensor` 时要加 `libtorch_python`；不确定就用 `nm -DC` 查。
- 头文件里用到的依赖写 `PUBLIC`，只在 `.cpp` 里用到的写 `PRIVATE`。

**常见误解**：「`torch::Tensor` 在 `libtorch.so` 里」。它其实是 `at::Tensor`，在 `libtorch_cpu.so` 里；`libtorch.so` 里没有代码。

→ [《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)

### 4. 对象与所有权（上）

**核心问题**：`at::Tensor y = x;` 之后，`y` 和 `x` 是什么关系？

**结论**：两个对象，指向同一个 `TensorImpl`，数据共享。`=` 调用的是拷贝构造，做什么由类型定义：`Tensor` 只拷贝一个计数指针，`std::vector` 会复制全部元素。

**必记**：

- 只读参数写 `const T&`；要改调用方的对象写 `T&`；要自己留一份就写 `T`，再 `std::move` 进去。
- `std::move` 不移动任何东西，只是标明「可以拿走」。
- 返回局部变量直接写 `return out;`，加 `std::move` 反而多一次移动。
- 引用不延长对象的寿命：容器扩容、函数返回之后，旧的引用就悬垂了。
- 类里管着资源又没写拷贝，默认的拷贝会让两个对象释放同一块内存。

**常见误解**：「参数是 `const Tensor&`，函数就不会改数据」。`const` 只保护里面的指针不换对象，数据照样能改。

→ [《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)

### 5. 对象与所有权（下）

**核心问题**：一个 `Tensor` 的数据，在哪一行代码被真正释放？

**结论**：在最后一个能找到它的句柄析构的那一行。`TensorImpl` 计数归零，放掉 `StorageImpl`；`StorageImpl` 计数归零，`DataPtr` 调用分配时填进去的删除器。

**必记**：

- `Tensor` 8 字节；`shared_ptr` 16 字节，另有一个控制块。4 亿个活着的 tensor，每多 8 字节就多占 3.2 GB。
- 拷贝句柄动的是 `TensorImpl` 的计数；建 view 新建一个 `TensorImpl`，动的是 `StorageImpl` 的计数。
- 显存没降，依次问：还有句柄吗，计算图保存了吗，还有 view 吗，是不是在缓存池里。
- 默认用 `unique_ptr`，确实有多个所有者才计数；互相引用时，一边改成弱引用。

**常见误解**：「`del x` 之后显存马上还给系统」。CUDA 的删除器把它还给 PyTorch 的缓存池，`nvidia-smi` 的数字可以不变。

→ [《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)

### 6. 模板与泛型编程

**核心问题**：`scalar_t` 是哪一行定义的？`AT_DISPATCH` 里的 lambda 被编译了几次？

**结论**：宏展开成 `switch`，每个 `case` 里有一行 `using scalar_t = …`，再把 lambda 的文本贴一份。列了几种 dtype 就编译几份，运行时只做一次选择。

**必记**：

- `AT_DISPATCH_FLOATING_TYPES` 是 `double` 和 `float` 两份；要半精度，用带 `HALF` 或 `AND2` 的版本。
- 模板参数必须在编译时确定，运行时的值要先用 `switch` 或 `if` 分到有限的几种。
- `data_ptr<T>()` 的 `T` 推导不出来，必须写明；和 dtype 不一致会在运行时报错。
- 当场用完的 lambda 写 `[&]`；会晚于当前函数运行的，按值捕获。
- `IntArrayRef` 只当参数用，要保存就 `.vec()`。

**常见误解**：「`TORCH_CHECK(x.is_floating_point())` 通过了，`AT_DISPATCH_FLOATING_TYPES` 就一定能处理」。`float16` 也是浮点，但没有对应的 `case`，会走到报错的分支。

→ [《模板与泛型编程》](/cpp-templates-and-generic-programming.html)

### 7. 多态（上）

**核心问题**：同一行调用，怎样跑到不同的代码？几种写法各要付出什么？

**结论**：要么把函数地址存起来、运行时取出再跳转，要么在编译时就选好。前者灵活，每次调用有一点代价；后者能内联，但不能放进同一个容器。

**必记**：

- 虚函数：每个对象多 8 字节，指向类的函数表；基类的析构函数要写成虚的。
- 函数指针 8 字节，不能带数据；`function_ref` 16 字节，只借用；`std::function` 32 或 48 字节，拥有一份。
- 选的顺序：内层循环用模板参数；当场调用用 `function_ref`；要存起来用 `std::function`；希望别人扩展一组函数，用虚函数。
- `at::Tensor` 没有虚函数，会变的行为放在 `TensorImpl` 里。

**常见误解**：「把子类对象放进 `std::vector<Base>`，调用时会跑到子类的函数」。放进去时子类的部分就被切掉了，要放指针。

→ [《多态（上）》](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html)

### 8. 多态（下）

**核心问题**：几千个签名各不相同的算子，怎样放进同一张表，又怎样正确地调出来？

**结论**：存的时候擦掉签名，只留地址，所有 kernel 都成了同一种类型 `KernelFunction`。调用方知道签名，就把地址转回去直接调；不知道签名，就把参数装进 `IValue`、压进 `Stack`，由注册时生成的包装函数取出来。

**必记**：

- 选 kernel：合并所有参数的分发键，取优先级最高的一个，作为下标查这个算子的 `dispatchTable_`。
- `IValue` 固定 16 字节，一个标签加一个值；装不下的放在堆上，里面存指针。
- 普通 tensor 先进 Autograd 的 kernel，再查一次表，才到 CPU 或 CUDA 的实现。

**常见误解**：「Dispatcher 靠虚函数选实现」。成员模板不能是虚函数，签名又各不相同，所以它存的是函数地址，查表只是一次数组下标。

→ [《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)

### 9. 宏与静态注册（上）

**核心问题**：一个宏展开后到底是什么？`TORCH_CHECK` 为什么必须是宏？

**结论**：宏是编译之前替换进来的一段文字。`TORCH_CHECK` 展开成一个 `if`，这样才能做到三件事：检查通过时不拼消息，拿到调用处的文件和行号，拿到条件的原文。

**必记**：

- `#x` 变成字符串，`a##b` 拼成一个名字；参数要先展开，就写两层。
- `#ifdef` 去掉的那一段，编译器看不到，里面有错也不会报。
- 一张表展开几遍（X-macro），能让枚举、`switch` 等几处始终一致。
- 除了这几种用途，用函数、模板和 `constexpr`。
- 从 Python 看不出是哪个 C++ 文件报的错时，设 `TORCH_SHOW_CPP_STACKTRACES=1`。

**常见误解**：「在 CPU 上编译通过，`.cu` 也没问题」。`#ifdef __CUDACC__` 里的代码，只有用 `nvcc` 编译时才看得到。

→ [《宏与静态注册（上）》](/cpp-macros-part-1-preprocessor-and-torch-check.html)

### 10. 宏与静态注册（下）

**核心问题**：`TORCH_LIBRARY` 块没有人调用，为什么会执行？什么时候会失效？

**结论**：宏把花括号变成一个函数，再定义一个全局变量，变量的构造函数调用它。放在 `.so` 里，加载时就会运行。放进静态库又没有人引用时，链接器会把它丢掉；依赖别的文件里的全局变量时，会因为初始化先后不定而出错。

**必记**：

- 四种链接方式：直接链 `.o`、动态库、静态库加 `--whole-archive` 都能注册；只有直接链静态库是 0 个算子。
- 算子不见了，依次查：库加载了吗（`torch.ops.loaded_libraries`），库里有没有注册代码（`nm -C` 搜 `TORCH_LIBRARY`），引用的符号和依赖的库对不对。
- 要共用的全局对象，写成函数里的 `static`，第一次用到时再构造。
- 内置算子写在 `native_functions.yaml` 里，2585 个条目，注册代码由 `torchgen` 生成。

**常见误解**：「编译、链接都没报错，算子就一定注册上了」。注册代码可能根本没有链接进去，而链接器不会提示。

→ [《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)

### 11. 并发（上）

**核心问题**：怎样让几个线程一起干活？共用一份数据时，什么时候用锁，什么时候用 `std::atomic`？

**结论**：`std::thread` 启动，`join()` 等它结束。几个数据要一起变，或者是容器，用 `std::mutex`；只有一个数，每次修改都是一个操作，用 `std::atomic`。要等别的线程，用条件变量或 `future`。

**必记**：

- 每一处访问都要加锁，只在写的时候加不够。
- 持有锁时，不调用别人传进来的函数，不去等另一把锁。
- `cv.wait` 一定要带条件，醒来不等于条件成立。
- 引用计数加一用 `relaxed`，只要数得准；减一用 `acq_rel`，因为最后一个要负责 `delete`。
- 拿不准内存序就不写参数，默认的最严格。

**常见误解**：「每个操作都是原子的，合起来就是安全的」。先检查再写入是两步，中间别的线程可以插进来。

→ [《并发（上）》](/cpp-concurrency-part-1-locks-and-atomics.html)

### 12. 并发（下）

**核心问题**：`torch.no_grad()` 为什么不影响别的线程？算子怎样用几个线程一起算，还不用加锁？

**结论**：梯度开关是 `thread_local` 变量，每个线程有自己的一份，新线程从初始值 `true` 开始。算子把循环切成几段，每个线程只写自己的那一段；GPU 任务排进 stream，由 CUDA 保证入队安全。

**必记**：

- 守卫：构造时记下旧值再改，析构时写回旧值；要起名字，不能拷贝。
- `at::launch` 和反向传播会把线程状态带过去，`at::parallel_for` 不会，循环体里只做算术。
- 不超过 `grain_size` 就不并行，默认的 `GRAIN_SIZE` 是 32768。
- 线程数：`set_num_threads` 优先，其次 `MKL_NUM_THREADS`，再次 `OMP_NUM_THREADS`，最后是物理核数。

**常见误解**：「两个线程各自提交 GPU 任务，就会同时执行」。默认用的是同一条 stream，仍然一个接一个。

→ [《并发（下）》](/cpp-concurrency-part-2-thread-local-and-parallelism.html)

### 13. 与 Python 之间（上）

**核心问题**：一个 `Tensor` 从 Python 进到 C++ 再回来，经过几次转换，引用计数怎样变化，GIL 是什么状态？

**结论**：进去 3 次转换，出来 2 次，每次只动指针，不拷贝数据。输入的 C++ 计数 1 → 2 → 1，Python 计数跟着加一次、减一次。GIL 在转换时持有，跑算子时释放。

**必记**：

- 拿到 `PyObject*`，先查清是新引用还是借用，马上包成 `py::object`，由析构函数去减。
- 先把参数全部转成 C++ 类型，再释放 GIL；释放后不能拷贝、析构任何 `py::object`。
- C++ 线程要调 Python，先 `gil_scoped_acquire`；先获取 GIL，再获取 C++ 的锁。
- C++ 异常不能飞进解释器：pybind11 会接住，手写的 C API 要用 `HANDLE_TH_ERRORS`。

**常见误解**：「释放 GIL 之后，参数里的 `at::Tensor` 也不能用」。它是 C++ 对象，GIL 管不着。

→ [《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)

### 14. 与 Python 之间（下）

**核心问题**：编译通过了，为什么 `import` 时才报 `undefined symbol`？怎样避免？

**结论**：链接动态库时允许留下没找到的符号，到加载时才按名字去找。名字里编进了参数类型，版本或编译选项不同就可能对不上。要么编译和运行用同一个 PyTorch 版本，要么改用只依赖 C 函数的 libtorch stable ABI。

**必记**：

- 要对上三层：Python（`cp312`、`abi3`）、C++ 标准库（`__cxx11`、`GLIBCXX_3.4.x`）、PyTorch。
- 先用 `c++filt` 还原符号，再去库里看同名的函数差在哪里。
- `GLIBCXX_3.4.x not found` 和 PyTorch 无关，是运行时的 libstdc++ 太旧。
- 用 `TORCH_LIBRARY` 注册的算子可以编成 abi3，不挑 Python 的小版本；pybind11 不行。

**常见误解**：「能加载就说明版本配上了」。结构体的布局变了、函数名没变时，不会报错，只会读到错误的数据。

→ [《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)

### 15. 工具链（上）

**核心问题**：一个 C++ 工程，怎样编得对，改一点又不用全部重来？

**结论**：编得对靠三件事：`find_package` 找到依赖，按用途选构建类型，标准、编译器、CUDA 三个版本配套。不用全部重来靠两件事：Ninja 按时间挑出要重编的文件，ccache 按内容取回编过的结果。

**必记**：

- PyTorch v2.14.0 要求 C++20、GCC 11.3 或 Clang 16 以上、CUDA 12.6 以上。
- 调试用 `-O0 -g`；线上想看到行号又不损失速度，用 `RelWithDebInfo`。
- 同一个循环，`-O0` 774 ms，`-O2` 135 ms，`-O3` 39 ms：测性能不能用 Debug 版。
- 给别人用的程序不写 `-march=native`；自己的警告选项写 `PRIVATE`。
- 开关不生效、换过环境，删掉构建目录重新配置。

**常见误解**：「加了 `-g` 程序会变慢」。`-g` 只让文件变大，变慢的是 `-O0`。

→ [《工具链（上）》](/cpp-toolchain-part-1-build.html)

### 16. 工具链（中）

**核心问题**：程序崩了，或者结果不对，怎样找到出错的那一行？

**结论**：崩了，用 gdb 或 core dump 拿到栈，从里往外找第一个自己写的函数。没崩但结果不对，用 ASan 和 UBSan 重编一份，让错误当场报告；怀疑多线程就用 TSan。

**必记**：

- 退出码 139 是段错误：128 + 11。
- use-after-free 的报告有三张栈：在哪里访问，在哪里释放，在哪里分配。
- `<optimized out>` 表示变量此刻没有存放的位置，不是缺少调试信息。
- ASan 约 2 倍时间；TSan 5–15 倍时间，不能和 ASan 一起开。
- TSan 认识原子操作，`relaxed` 的计数不会误报；它报了，先当成真的错误查。

**常见误解**：「越界一定会崩」。越界一个字节通常还在自己的页里，操作系统看不出问题，结果悄悄算错。

→ [《工具链（中）》](/cpp-toolchain-part-2-debugging-and-sanitizers.html)

### 17. 工具链（下）

**核心问题**：修好的错误，怎样保证以后不再出现？

**结论**：写成测试，并把实现改错一次，确认测试真的会失败；不用运行就能发现的，交给 clang-tidy；然后放进 CI，每次改动都重跑。

**必记**：

- 从 Python 能看到的行为写 Python 测试；看不到的，例如何时析构、计数怎样变，写 gtest。
- 后面的语句依赖前面的结果，用 `ASSERT`；其余用 `EXPECT`。
- 一个改动按成本从低到高：clangd → clang-format → Debug 编译 → 测试 → clang-tidy → ASan + UBSan → TSan → CI。

**常见误解**：「测试全过，就没有内存错误」。越界和 use-after-free 默认不影响结果，要用 ASan 编一份再跑同样的测试。

→ [《工具链（下）》](/cpp-toolchain-part-3-tests-and-static-analysis.html)

## 三、贯穿全系列的几条线

### 1. 一个 `Tensor`，九篇都在讲它

十七篇里出现次数最多的是这几个对象。同一张图，每一部分由不同的篇讲：

![x、y 两个句柄指向同一个 TensorImpl，再到 StorageImpl 和数据；每一部分下面标出由哪几篇讲](/img/in-post/cpp-for-ai-infra-series-recap-and-self-test-object-chain.svg)

读到一段操作 `Tensor` 的代码，先在图上找到它动的是哪一格，就知道该回到哪一篇。

其中引用计数走得最远：

1. [《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)里，它决定数据何时释放。
2. [《并发（上）》](/cpp-concurrency-part-1-locks-and-atomics.html)里，它要能被几个线程同时加减，所以是 `std::atomic`，加用 `relaxed`，减用 `acq_rel`。
3. [《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)里，它和 Python 的计数联动：C++ 计数从 1 变 2，替 Python 对象加一；从 2 变 1，再减回去。
4. [《工具链（中）》](/cpp-toolchain-part-2-debugging-and-sanitizers.html)和[《工具链（下）》](/cpp-toolchain-part-3-tests-and-static-analysis.html)里，它出错时表现为 use-after-free，由 ASan 报告；PyTorch 用 325 个 gtest 守着它。

### 2. 进入时做，离开时恢复

同一种写法出现在五篇里，都是在构造函数里做一件事，在析构函数里撤销：

| 在哪一篇 | 类 | 构造时 | 析构时 |
|---|---|---|---|
| [《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html) | `unique_ptr`、`DataPtr` | 接管内存 | 归还内存 |
| [《并发（上）》](/cpp-concurrency-part-1-locks-and-atomics.html) | `std::lock_guard` | 加锁 | 解锁 |
| [《并发（下）》](/cpp-concurrency-part-2-thread-local-and-parallelism.html) | `NoGradGuard`、`DeviceGuard` | 记下旧值，设成新值 | 写回旧值 |
| [《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html) | `py::object` | 接管一个 Python 引用 | 计数减一 |
| [《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html) | `gil_scoped_release` | 释放 GIL | 重新获取 GIL |

Table: 用构造和析构成对做事的类

它代替了 Java 的 `finally`：中途 `return` 或者抛异常，析构函数照样运行。共同的纪律也只有两条：要起名字，不然当场就析构；不要拷贝，不然会恢复两次。

### 3. 什么时候决定跑哪一份代码

从 Python 调用一次算子，要做几次选择，每次用的办法不同：

| 选什么 | 什么时候知道 | 用什么 | 在哪一篇 |
|---|---|---|---|
| CPU 还是 CUDA，要不要先过 Autograd | 运行时，看参数 | 分发键当下标，查函数地址 | [《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html) |
| 当前线程关没关梯度 | 运行时，看线程 | `thread_local` 变量 | [《并发（下）》](/cpp-concurrency-part-2-thread-local-and-parallelism.html) |
| `float` 还是 `double` | 运行时，但代码要提前编好 | `switch` 到编译好的几份 | [《模板与泛型编程》](/cpp-templates-and-generic-programming.html) |
| 每个元素做什么运算 | 编译时 | 模板参数，直接展开 | [《多态（上）》](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html) |

Table: 一次算子调用里的几次选择

越靠外，调用次数越少，用灵活的办法；越靠内，次数越多，提前在编译时选好。这张表里的函数地址，是[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)讲的注册代码在加载时填进去的。

### 4. 名字对不上，会在哪里出错

在一台机器上能跑，换一台就不行，多半是名字或布局没对上。四篇各讲了一段：

1. **名字从哪来**：[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)。编译器把函数名和参数类型编成一个符号。
2. **符号在哪个库**：[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)。看 CMake 的清单，不看命名空间。
3. **不需要名字也会丢**：[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)。静态库里没有人引用的文件，链接器不要。
4. **换了版本，名字变了**：[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)。参数类型变了，符号就变了；布局变了而名字没变，连报错都没有。

排查用的工具一共就几个：`nm -C` 看有没有这个符号，`c++filt` 还原名字，`ldd` 看加载了哪个库，`readelf -d` 看它需要什么。

### 5. 一个错误怎样从 C++ 走到 Python

用户在 Python 里看到一句 `RuntimeError: expected 1-D, got 2`，背后经过四步：

1. `TORCH_CHECK` 的条件不成立，拼好消息，记下文件和行号，抛出 `c10::Error`。见[《宏与静态注册（上）》](/cpp-macros-part-1-preprocessor-and-torch-check.html)。
2. 异常一层层离开函数，途中的局部变量逐个析构：锁释放，GIL 重新获取，临时的 `Tensor` 释放。见[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)、[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)。
3. 到了边界，由 pybind11 或 `HANDLE_TH_ERRORS` 接住，翻译成对应的 Python 异常。见[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)。
4. 要看 C++ 那边的位置，设 `TORCH_SHOW_CPP_STACKTRACES=1`。见[《宏与静态注册（上）》](/cpp-macros-part-1-preprocessor-and-torch-check.html)、[《工具链（中）》](/cpp-toolchain-part-2-debugging-and-sanitizers.html)。

中间有一处容易断：异常跨过两个 `.so` 时，要靠类的类型信息来匹配，所以 `c10::Error` 必须导出。见[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)。

### 6. mini-c10 怎样一步步长大

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：mini-c10 十二步各加了什么，加完能做什么
flowchart LR
    subgraph A["一个能用的 Tensor"]
        direction TB
        A1["<b>03 第一个库</b><br/>能链接"]
        A2["<b>05 Tensor</b><br/>会计数，会释放"]
        A3["<b>06 add、mul</b><br/>每种 dtype 一份"]
        A1 --> A2 --> A3
    end
    subgraph B["一个能扩展的系统"]
        direction TB
        B1["<b>08 Dispatcher</b><br/>按设备选实现"]
        B2["<b>09 MINI_CHECK</b><br/>报错带位置"]
        B3["<b>10 自动注册</b><br/>main 之前填好表"]
        B1 --> B2 --> B3
    end
    subgraph C["能多线程，能从 Python 用"]
        direction TB
        C1["<b>11 原子计数</b><br/>8 个线程不丢"]
        C2["<b>12 GradMode、parallel_for</b><br/>各线程一份状态"]
        C3["<b>13 Python 模块</b><br/>从 Python 调 add"]
        C1 --> C2 --> C3
    end
    subgraph D["能放心地改"]
        direction TB
        D1["<b>15 完整的 CMake</b>"]
        D2["<b>16 sanitizer</b><br/>找到 use-after-free"]
        D3["<b>17 测试</b><br/>两组 gtest"]
        D1 --> D2 --> D3
    end
    A --> B --> C --> D
```

前三步写的 `Tensor`、`StorageImpl`、`intrusive_ptr`，到最后一步仍在用，只是计数换成了原子的。复习某一篇时，把对应的那一步和前一步比较一下（`diff -r`），改动就是那一篇的内容。

### 7. 回到 `scale_shift_cpu`

总纲开头的 14 行，现在可以逐行回答：

```cpp title="scale_shift_cpu"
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

| 哪一行 | 为什么这样写 | 出处 |
|---|---|---|
| `const at::Tensor& x` | 借用，不拷贝句柄，省掉一次计数加减。它不保证数据不被改 | [《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html) |
| `TORCH_CHECK(…)` | 必须是宏：条件不成立时才拼消息，还要带上文件、行号和条件原文 | [《宏与静态注册（上）》](/cpp-macros-part-1-preprocessor-and-torch-check.html) |
| `auto x_c = x.contiguous();` | 要起名字存下来：后面取的裸指针不持有数据，没有 `x_c`，数据可能先释放 | [《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html) |
| `at::empty_like(x_c)` | 经过 Dispatcher，按 `x_c` 所在的设备选实现 | [《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html) |
| `AT_DISPATCH_FLOATING_TYPES` | dtype 运行时才知道，代码要提前编好，所以用 `switch` 选。传 `float16` 会报错 | [《模板与泛型编程》](/cpp-templates-and-generic-programming.html) |
| 外层 `[&]` | 在同一条语句里就用完，按引用捕获是安全的 | [《模板与泛型编程》](/cpp-templates-and-generic-programming.html) |
| `data_ptr<scalar_t>()` | 类型推导不出来，必须写明 | [《模板与泛型编程》](/cpp-templates-and-generic-programming.html) |
| `at::parallel_for(…, 4096, …)` | 各线程只写自己的一段，不用加锁。不超过 4096 个元素就不分 | [《并发（下）》](/cpp-concurrency-part-2-thread-local-and-parallelism.html) |
| 循环体里只有算术 | 工作线程没有调用方的线程状态，不能调 tensor 算子 | [《并发（下）》](/cpp-concurrency-part-2-thread-local-and-parallelism.html) |
| `static_cast<scalar_t>(alpha)` | 先转成 `scalar_t`，不然 `float` 的数据会提升成 `double` 来算 | [《模板与泛型编程》](/cpp-templates-and-generic-programming.html) |
| `return out;` | 直接建在调用方的位置，不拷贝数据 | [《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html) |

Table: scale_shift_cpu 每一行为什么这样写

要让 Python 能调用它，还差三件事：用 `TORCH_LIBRARY` 声明、用 `TORCH_LIBRARY_IMPL` 注册到 CPU（[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)）；编成链接了 `libtorch_cpu` 和 `libc10` 的 `.so`（[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)）；编译和运行用同一个 PyTorch 版本（[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)）。

### 8. 反复出现的概念

| 概念 | 在各篇里的角色 |
|---|---|
| 引用计数 | [《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)：决定何时释放<br/>[《并发（上）》](/cpp-concurrency-part-1-locks-and-atomics.html)：原子加减<br/>[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)：和 Python 的计数联动 |
| 句柄 | [《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)：拷贝只复制一个指针<br/>[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)：`IValue` 里装的也是句柄<br/>[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)：stable ABI 只传句柄 |
| 函数指针 | [《多态（上）》](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html)：删除器<br/>[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)：`KernelFunction`<br/>[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)：Python 类型对象里的函数表 |
| 分发键 | [《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)：选 kernel 的下标<br/>[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)：注册到哪一格<br/>[《并发（下）》](/cpp-concurrency-part-2-thread-local-and-parallelism.html)：守卫可以排除几个 |
| 符号 | [《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)：名字怎样编成<br/>[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)：没人引用就丢掉<br/>[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)：版本不同就找不到 |
| 未定义行为 | [《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)：悬垂引用<br/>[《并发（上）》](/cpp-concurrency-part-1-locks-and-atomics.html)：数据竞争<br/>[《工具链（中）》](/cpp-toolchain-part-2-debugging-and-sanitizers.html)：用 sanitizer 让它报错 |

Table: 贯穿十七篇的概念

## 四、常见误区

| 误区 | 为什么错 | 正确的说法 | 出处 |
|---|---|---|---|
| 找不到函数是运行时异常，像 `NoClassDefFoundError` | 编译、链接、加载三步各有自己的「找不到」，都在函数被调用之前 | 看报错的格式，先判断是哪一步 | [《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html) |
| `-ltorch_cpu` 已经依赖 `libc10.so`，不用再写 `-lc10` | 链接器不会用「依赖的依赖」来补自己缺的符号 | 直接用到谁的函数，就链接谁 | [《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html) |
| 命名空间说明代码在哪个库里 | 进哪个库由 CMake 的清单决定 | `torch::Tensor` 是 `at::Tensor`，在 `libtorch_cpu.so` | [《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html) |
| `Tensor y = x;` 是起别名，和 Java 一样 | 它新建了一个 8 字节的句柄，计数加一，将来还要减一 | 只读参数写 `const Tensor&`，省掉这两次原子操作 | [《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html) |
| 参数是 `const Tensor&`，数据就不会被改 | `const` 只保护里面的指针 | 数据能不能改，要看函数里做了什么 | [《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html) |
| `del x` 之后显存马上还给系统 | 可能还有别的句柄、计算图或 view；都没有了，也只是还给缓存池 | 沿着持有链一层层查 | [《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html) |
| `AT_DISPATCH` 里的 lambda 只编译一份 | 每个 `case` 里都贴了一份文本 | 列几种 dtype 就编译几份，运行时只选一次 | [《模板与泛型编程》](/cpp-templates-and-generic-programming.html) |
| 检查过是浮点，`AT_DISPATCH_FLOATING_TYPES` 就一定能处理 | `float16`、`bfloat16` 也是浮点，但没有对应的 `case` | 换成带 `HALF` 或 `AND2` 的版本 | [《模板与泛型编程》](/cpp-templates-and-generic-programming.html) |
| Dispatcher 靠虚函数选实现 | 签名各不相同，成员模板又不能是虚函数 | 它存函数地址，查表是一次数组下标 | [《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html) |
| 编译链接都没报错，算子就注册上了 | 静态库里没有人引用的目标文件会被丢掉 | 用动态库，或者加 `--whole-archive` | [《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html) |
| 主线程在 `no_grad` 里启动的线程，也在 `no_grad` 下 | 开关是 `thread_local`，新线程从初始值开始 | 在新线程里自己写，或者用 `ThreadLocalState` 带过去 | [《并发（下）》](/cpp-concurrency-part-2-thread-local-and-parallelism.html) |
| 释放 GIL 后不能用参数里的 `Tensor` | GIL 保护的是 Python 对象，`at::Tensor` 是 C++ 对象 | 不能碰的是 `PyObject*` 和 `py::object` | [《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html) |
| 给扩展加 `-D_GLIBCXX_USE_CXX11_ABI=0` 更兼容 | 现在的 PyTorch 只有新布局 | 不要加这个宏，加了反而找不到符号 | [《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html) |
| TSan 报在引用计数附近，是误报 | TSan 认识原子操作，`relaxed` 不会引起报告 | 看两张栈各在访问什么，多半有一次是普通读写 | [《工具链（中）》](/cpp-toolchain-part-2-debugging-and-sanitizers.html) |
| 测试全过，就没有内存错误 | 越界、use-after-free 默认不影响结果 | 用 ASan 编一份，跑同样的测试 | [《工具链（下）》](/cpp-toolchain-part-3-tests-and-static-analysis.html) |

Table: 常见误区与正确说法

## 五、通关自测

### A. 判断与计算（10 题）

1. 下面四条报错各出现在哪一步，先查什么？`error: 'foo' was not declared in this scope`、`undefined reference to 'ops::mul(int, int)'`、`libfoo.so: cannot open shared object file`、`undefined symbol: _ZN3c105Error…`

   <details markdown="1"><summary>答案</summary>

   - 第一条是编译：少了声明，查有没有包含头文件。
   - 第二条是链接：有声明没有函数体，多半是 `.cpp` 没写进 `add_library`，或者少链接一个库。
   - 第三条是加载：库在，但加载器找不到它的目录，查 rpath 和 `LD_LIBRARY_PATH`。
   - 第四条也是加载：库找到了，里面没有这个名字，查版本和编译选项。

   回看[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)、[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)、[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)。

   </details>

2. `x` 是一个 1 GB 的 CUDA tensor。`y = x[0]` 之后 `del x`，这 1 GB 能给别的 tensor 用了吗？换成 `y = x[0].clone()` 呢？

   <details markdown="1"><summary>答案</summary>

   第一种不能。`x[0]` 是 view，和 `x` 共用同一个 `StorageImpl`，`y` 还在，1 GB 就还在。第二种能，`y` 有自己的一小块；原来的 1 GB 没有所有者了，还给缓存池，可以给下一个 tensor 用，但 `nvidia-smi` 的数字不一定降。

   回看[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)。

   </details>

3. 一个结构体有三个 `at::Tensor` 成员和一个 `std::shared_ptr<Foo>` 成员，没有虚函数，占多少字节？把 `shared_ptr` 换成 `c10::intrusive_ptr<Foo>` 呢？再加一个虚函数呢？

   <details markdown="1"><summary>答案</summary>

   3 × 8 + 16 = 40 字节；换成 `intrusive_ptr` 是 4 × 8 = 32 字节；再加虚函数，多一个 8 字节的指针，是 40 字节。

   回看[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)、[《多态（上）》](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html)。

   </details>

4. 执行完下面的代码，`TensorImpl` 的计数是多少？

   ```cpp title="拷贝、移动、借用"
   void read(const at::Tensor& t);

   at::Tensor a = at::ones({4});
   at::Tensor b = a;
   at::Tensor c = std::move(b);
   read(a);
   auto f = [c] { return c.numel(); };
   ```

   <details markdown="1"><summary>答案</summary>

   3。所有者是 `a`、`c` 和 lambda 里按值捕获的那一份。移动不改计数，`b` 已经空了；`read(a)` 是借用，也不改。

   回看[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)、[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)。

   </details>

5. 一个 kernel 写成 `AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16, x.scalar_type(), "f", [&] { … })`，函数体里再用一个 `if`，按地址是否对齐调用 `run<scalar_t, 8>` 或 `run<scalar_t, 0>`。`run` 编译几份？运行时选几次？

   <details markdown="1"><summary>答案</summary>

   dtype 有 `double`、`float`、`Half`、`BFloat16` 四种，宽度有两种，共 8 份。运行时选两次：一次 `switch`，一次 `if`。每多一种取值，份数就成倍增加，所以只列真正用得到的。

   回看[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)。

   </details>

6. 在 x86 的 Linux 上，机器有 8 个物理核，设了 `OMP_NUM_THREADS=8`、`MKL_NUM_THREADS=4`，没有调用 `torch.set_num_threads`。`at::parallel_for` 用几个线程？对 2 万个元素、用默认的 `GRAIN_SIZE`，会并行吗？

   <details markdown="1"><summary>答案</summary>

   4 个，两个环境变量都设时以 `MKL_NUM_THREADS` 为准。2 万个元素不会并行：不超过 32768，直接在当前线程上算完。

   回看[《并发（下）》](/cpp-concurrency-part-2-thread-local-and-parallelism.html)。

   </details>

7. 循环里调用一百万次 `void f(at::Tensor t)`，传的都是同一个变量。改成 `const at::Tensor&` 之后，少了多少次原子操作？

   <details markdown="1"><summary>答案</summary>

   两百万次。按值传时，每次进入加一，离开减一；按引用传，一次都没有。

   回看[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)、[《并发（上）》](/cpp-concurrency-part-1-locks-and-atomics.html)。

   </details>

8. 一个对象有 3 个强引用、1 个弱引用，还有对应的 Python 对象。它的 64 位计数 `combined_refcount_` 是多少？

   <details markdown="1"><summary>答案</summary>

   `0x8000'0002'0000'0003`。低 32 位是强计数 3；从第 32 位起是弱计数，只要还有强引用就多算 1，所以是 2；第 63 位表示有 Python 对象。

   回看[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)第七章。

   </details>

9. 一次 `torch.ops.myops.op(t)` 来回经过几次类型转换？内置的一元算子呢？哪一步拷贝了数据？

   <details markdown="1"><summary>答案</summary>

   `torch.ops` 是 5 次：进去 3 次，`PyObject*` → `at::Tensor` → `IValue` → 参数的 `const at::Tensor&`；出来 2 次，`at::Tensor` → `IValue` → `PyObject*`。内置算子不经过 `IValue`，少两次。没有一步拷贝数据，动的都是指针。

   回看[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)。

   </details>

10. 服务退出，日志最后是退出码 139。另一次没有退出，但偶尔算出错误的数。两种情况第一步各做什么？

    <details markdown="1"><summary>答案</summary>

    139 = 128 + 11，是段错误：打开 core dump，用 gdb 看栈，找第一个自己写的函数。没有崩、结果不固定：用 ASan 和 UBSan 重编一份，跑同样的输入；没有报告又用了多线程，换 TSan。

    回看[《工具链（中）》](/cpp-toolchain-part-2-debugging-and-sanitizers.html)。

    </details>

### B. 跨篇综合（5 题）

1. 扩展里 `TORCH_CHECK` 失败，Python 侧应该看到 `RuntimeError`，结果进程直接终止了。从抛出到 Python，哪几件事必须成立？

   <details markdown="1"><summary>答案</summary>

   - **有人接住**：pybind11 绑定的函数会自动接；用 C API 手写的，要自己写 `try` / `catch`，PyTorch 用 `HANDLE_TH_ERRORS`（[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)）。
   - **接得住**：异常跨 `.so` 时靠类的类型信息匹配，`c10::Error` 必须是导出的，自己定义的异常类也一样（[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)）。
   - **不是从析构函数里抛的**：析构函数里抛异常，进程直接终止（[《宏与静态注册（上）》](/cpp-macros-part-1-preprocessor-and-torch-check.html)）。
   - **不是在别的线程里抛的**：自己启动的 `std::thread` 里没人接的异常，也会终止进程。要用 `promise` 和 `future` 把异常带回来（[《并发（上）》](/cpp-concurrency-part-1-locks-and-atomics.html)）。

   </details>

2. 在 `with torch.no_grad():` 里调用一个自定义 CPU 算子，它的 `at::parallel_for` 循环体里又调了 `at::add`。会发生什么？怎样改？

   <details markdown="1"><summary>答案</summary>

   - **现象**：循环切成几段，第 0 段在调用方的线程上跑，梯度开关是关的；其余在工作线程上跑，开关是初始值 `true`。同一次调用里，各段的行为不一样（[《并发（下）》](/cpp-concurrency-part-2-thread-local-and-parallelism.html)）。
   - **原因**：`parallel_for` 不带线程状态，会带的是 `at::launch` 和反向传播。
   - **改法**：把 `at::add` 移到循环外面。循环体只用裸指针和标量做算术（[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)）。取指针的那个 `Tensor` 要在外面存着，活到 `parallel_for` 返回（[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)）。

   </details>

3. 算子编成静态库 `libmyops.a`，再链接进 `myops.so`。加载成功，访问 `torch.ops.myops.foo` 却报没有这个属性。原因是什么？怎样验证，怎样修？

   <details markdown="1"><summary>答案</summary>

   - **原因**：注册靠一个全局变量的构造函数，没有别的代码引用它所在的 `.o`，链接器就没有从 `.a` 里取出来，也不提示（[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)）。
   - **验证**：先看 `torch.ops.loaded_libraries` 里有没有 `myops.so`；再用 `nm -C myops.so` 搜 `TORCH_LIBRARY`，搜不到就是被丢掉了。
   - **修法**：加 `--whole-archive`（macOS 是 `-force_load`），或者把源文件直接编进 `myops.so`（[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)）。
   - **以后不再出现**：写一个 Python 测试，加载之后调用一次这个算子（[《工具链（下）》](/cpp-toolchain-part-3-tests-and-static-analysis.html)）。

   </details>

4. 用 pybind11 绑定一个函数，接收 `const at::Tensor&`，算 2 秒，返回新的 `Tensor`。实现时要注意什么？为什么参与训练的算子不该这样绑定？

   <details markdown="1"><summary>答案</summary>

   - **参数和返回值**：`const&` 不多拷贝句柄；`return out;` 不拷贝数据（[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)）。
   - **GIL**：参数已经转成 C++ 类型，进函数就释放 GIL，否则其他 Python 线程停 2 秒。释放后不碰任何 Python 对象（[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)）。
   - **链接**：转换 `torch.Tensor` 的函数在 `libtorch_python.so` 里（[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)）。
   - **为什么要用 `TORCH_LIBRARY`**：直接绑定的函数不在 Dispatcher 的表里，不能按设备选实现，也没有地方注册反向（[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)、[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)）。用 `TORCH_LIBRARY` 还能编成 abi3，不挑 Python 的小版本（[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)）。

   </details>

5. ASan 报告一处 use-after-free：访问的栈在自己的 kernel 里，正在读一个 `float*`；释放的栈是 `~TensorImpl` → `~StorageImpl` → `free_cpu`；分配的栈是 `at::empty`。错在哪里？为什么普通的测试都过了？

   <details markdown="1"><summary>答案</summary>

   - **错在哪里**：裸指针是借用，不会让数据活着（[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)）。释放栈就是持有链从上往下放手，说明最后一个 `Tensor` 句柄已经析构（[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)）。常见的写法是 `float* p = x.contiguous().data_ptr<float>();`：临时的 `Tensor` 活到分号就没了。
   - **为什么测试没发现**：那块内存刚还回去，往往还没有被别人用，读出来的数恰好是对的（[《工具链（中）》](/cpp-toolchain-part-2-debugging-and-sanitizers.html)）。
   - **怎么改**：把 `x.contiguous()` 存进一个变量，再取指针。然后用 ASan 重跑同样的测试（[《工具链（下）》](/cpp-toolchain-part-3-tests-and-static-analysis.html)）。

   </details>

### C. 面试题（7 题）

1. PyTorch 为什么自己写 `intrusive_ptr`，不用 `std::shared_ptr`？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. 句柄小一半：8 字节对 16 字节。`Tensor` 是拷贝最频繁的对象。
   2. 计数放在对象里，不需要另外的控制块。4 亿个活着的 tensor，每多 8 字节就是 3.2 GB。
   3. 从裸指针能找到计数。`release()` 把引用交给裸指针，`reclaim()` 再接回来，这样才能把对象交给 Python 或 C 接口，再拿回来。
   4. 能按自己的需要改：空的 `Tensor` 指向一个单例；只剩弱引用时先放掉数据；计数里留一位记录有没有 Python 对象。
   5. 代价：被管理的类型必须继承 `intrusive_ptr_target`；栈上的对象不能交给它管理。

   **追问方向**：加一为什么用 `relaxed`，减一为什么用 `acq_rel`；两个对象互相引用怎么办；view 动的是哪一级计数。

   **好答案与一般答案的区别**：一般答案说「省 8 字节」；好答案能说出从裸指针找回计数，以及它和 Python 对象怎样互相托住。

   回看[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)、[《并发（上）》](/cpp-concurrency-part-1-locks-and-atomics.html)、[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)。

   </details>

2. 从 Python 写 `torch.add(a, b)`，到 CPU 上的循环开始执行，中间经过哪些 C++ 机制？每一步为什么用它？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. 进入 C++：从 Python 对象里读出 `at::Tensor`，此时持有 GIL；参数转完就释放。
   2. 选 kernel：合并两个参数的分发键和当前线程的状态，取优先级最高的，当下标查表。
   3. 调用 kernel：`at::add` 知道签名，把存着的地址转回函数指针，直接调。不用虚函数，因为几千种签名要放进同一张表。
   4. 先进 Autograd 的 kernel，再查一次表，到 CPU 的实现。
   5. 选 dtype：`switch` 跳到已经编译好的 `float` 或 `double` 那一份。
   6. 切块：`parallel_for` 分给几个线程，块内的循环用模板参数，加法直接展开。
   7. 返回：重新获取 GIL，包成 Python 对象，数据不拷贝。

   **追问方向**：什么时候走 `Stack`；`torch.no_grad()` 影响哪一步；这张表是什么时候填好的。

   **好答案与一般答案的区别**：一般答案说「Dispatcher 按 key 查表」；好答案说清越靠外越灵活、越靠内越早定下来，以及每次选择的代价。

   回看[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)、[《多态（上）》](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html)、[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)、[《并发（下）》](/cpp-concurrency-part-2-thread-local-and-parallelism.html)、[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)。

   </details>

3. Java 泛型和 C++ 模板都写 `<T>`，为什么 PyTorch 需要 `AT_DISPATCH` 这样的宏？代价是什么，怎样控制？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. Java 擦除类型，运行时只有一份代码；C++ 为用到的每个类型各生成一份。
   2. `float*` 和 `double*` 的读写是不同的指令，必须编译时定下来；而 dtype 运行时才知道。
   3. 于是用 `switch` 列出支持的每一种，每个 `case` 里类型是确定的。宏只是省掉重复书写。
   4. 代价是编译时间和文件大小，份数是各个维度相乘。
   5. 控制：只列用得到的 dtype；差别很小的地方用 `if constexpr`；不能为每个运行时的取值都生成一份。

   **追问方向**：`data_ptr<T>()` 为什么要写明类型；模板的定义为什么放在头文件里；几百行的模板报错从哪里看起。

   **好答案与一般答案的区别**：一般答案说「模板会让代码膨胀」；好答案说清运行时的值怎样变成编译时的类型，并能算出份数。

   回看[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)。

   </details>

4. `import myext` 报 `undefined symbol: _ZN3c105Error…`，而 `libc10.so` 明明在。按什么顺序查？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. 这是加载时的错误：编译和链接都过了，说明编译时看到的头文件，和现在加载的库对不上。
   2. 用 `c++filt` 还原完整的符号，看参数类型。
   3. 用 `nm -DC libc10.so` 找同名的函数，逐个参数比较。参数里的 `std::string` 是旧布局，就去掉 `-D_GLIBCXX_USE_CXX11_ABI=0`；类型名或参数个数不同，就是 PyTorch 版本不同。
   4. 用 `ldd` 看实际加载的是哪一份 `libc10.so`，环境里会不会有两份。
   5. 修法：用现在这个 PyTorch 重新编译，并在依赖里写死版本；想一次编译多个版本都能用，改用 libtorch stable ABI。

   **追问方向**：为什么链接时不报；能加载但结果不对，可能是什么；`cpp_extension` 检查了什么、没检查什么。

   **好答案与一般答案的区别**：一般答案说「重新编译一下」；好答案能从符号里读出差别，说清是哪一层没对上。

   回看[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)、[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)。

   </details>

5. 让你实现一个 `torch.no_grad()` 这样的开关，怎样设计？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. 开关用 `thread_local`：每个线程一份，不用加锁，也不影响别的线程。
   2. 写一个守卫：构造时记下旧值、设成新值，析构时写回旧值。写回旧值而不是固定的值，嵌套时才对。
   3. 禁止拷贝和移动，否则会恢复两次，或者在别的线程上恢复。
   4. 使用时要起名字，没有名字的临时对象当场就析构了。
   5. 任务要交给别的线程时，在调用方拍下快照，到工作线程上装好。
   6. 从 Python 用时，进入和退出是两次独立的调用，C++ 的局部变量活不到退出那一次，旧值要存在 Python 对象里。

   **追问方向**：守卫的作用域里能不能 `await`；`InferenceMode` 比它多做了什么；`gil_scoped_release` 和它有什么相同。

   **好答案与一般答案的区别**：一般答案说「用 RAII 恢复」；好答案能说出每条限制各防止哪一种错误。

   回看[《并发（下）》](/cpp-concurrency-part-2-thread-local-and-parallelism.html)。

   </details>

6. `TORCH_LIBRARY(myops, m) { … }` 没有人调用，是怎样生效的？有哪些情况会失效？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. 宏展开成一个函数加一个全局变量，花括号是函数体，变量的构造函数调用这个函数。
   2. 加载 `.so` 时，加载器先运行所有全局变量的构造函数，算子就注册进了 Dispatcher。
   3. Python 第一次访问 `torch.ops.myops.foo` 时，按名字去查。
   4. 失效一：放进静态库又没有人引用，链接器不取它，也不提示。
   5. 失效二：用到了别的文件里的全局变量，那个变量可能还没有构造。改成函数里的 `static`。
   6. 注册顺序不受控制，所以 `def` 和 `impl` 谁先到都要能处理。

   **追问方向**：同一个命名空间写了两次 `TORCH_LIBRARY` 会怎样；开了 `-fvisibility=hidden` 还能注册吗；和 Java 的 `ServiceLoader` 有什么不同。

   **好答案与一般答案的区别**：一般答案说「构造函数在 `main` 之前运行」；好答案知道链接方式会让它悄悄消失，并说得出怎样查。

   回看[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)。

   </details>

7. 你改了 `c10` 里一个和引用计数有关的函数，提 PR 之前要跑什么？为什么每一步都不能省？

   <details markdown="1"><summary>答案</summary>

   **答案要点**，按成本从低到高：

   1. clangd 和 clang-format：写的时候就有结果，格式不用人来看。
   2. Debug 编译：看有没有新的警告。
   3. 测试：计数何时变、对象何时析构，从 Python 看不全，要跑 `intrusive_ptr_test.cpp`，再加一个覆盖这次改动的测试。
   4. clang-tidy：找出可疑的写法，例如移动之后又使用。
   5. ASan + UBSan：测试通过不说明没有 use-after-free，它默认不影响结果。
   6. TSan：引用计数会被几个线程同时改。它不能和 ASan 一起开，要另编一份。
   7. CI：换编译器、换平台。

   **追问方向**：怎样确认 ASan 真的生效了；怎样确认新写的测试有用；改了 `TensorImpl.h` 这样的头文件，为什么要重编很多文件。

   **好答案与一般答案的区别**：一般答案说「跑测试，再看 CI」；好答案能说出每一步发现的是前一步发现不了的哪一类错误。

   回看[《工具链（上）》](/cpp-toolchain-part-1-build.html)、[《工具链（中）》](/cpp-toolchain-part-2-debugging-and-sanitizers.html)、[《工具链（下）》](/cpp-toolchain-part-3-tests-and-static-analysis.html)。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出每篇回答什么问题；能把 `scale_shift_cpu` 的每一行对应到一篇 |
| 掌握 | A 组不翻书答对 8 题以上，B 组能说出用到了哪几篇的什么<br/>打开 `c10/core/TensorImpl.h`，能认出每一行用了哪种写法<br/>遇到 `undefined symbol`、算子不见了、显存不降，能按步骤查下去 |
| 能教人 | C 组每题能说全要点，接得住追问<br/>能用一个小例子讲清反直觉的结论：静态库会丢掉注册，越界不一定崩，`const Tensor&` 能改数据，释放 GIL 仍能用 `at::Tensor` |

Table: 掌握程度的判据

通关标准：A 组至少 8 题，B 组至少 4 题，C 组每题说出一半以上的要点。没过的题，先回到第二章对应篇的「必记」，再看那一篇的正文；最直接的办法是把 mini-c10 对应的那一步重新写一遍。

## 六、下一步

本系列讲的是 PyTorch 和 vLLM 大量使用的那一部分 C++。下面这些相邻的主题只讲到够用为止：

- **PyTorch 本身**：Autograd 怎样构图、`torch.compile` 怎样工作，本系列没有讲。它们在后面的《PyTorch 深度实践》系列。
- **CUDA kernel**：本系列停在 CPU 这一侧，只讲到 CUDA 代码用到的 C++，以及任务怎样提交进 stream。kernel 怎样写、怎样调试，在后面的《GPU Kernel 工程》系列。
- **Python 这一侧**：GIL、引用计数和扩展模块的导入，在[《Python 在 AI-Infra：从语言机制到生产交付》](/python-for-ai-infra.html)里从 Python 的角度讲过。
- **C++ 的其余部分**：协程、标准库的算法和文件系统等，在这些项目里很少出现，需要时查 cppreference。
- **本系列在整张地图上的位置**：见[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)。

回到总纲：[《C++ 在 AI-Infra：从对象模型到算子扩展》](/cpp-for-ai-infra.html)。

[^q0]: 每一篇对应一个问题，列在[第一章](#一总览系列回答的问题与主线)的表里。连起来是六段：语法与编译模型（01–03）；对象与所有权（04–05）；泛型、多态与静态注册（06–10）；并发（11–12）；与 Python 互操作（13–14）；工具链（15–17）。

[^q1]: 最重要的八条：赋值做什么由类型定义，`Tensor` 只复制句柄；最后一个句柄析构时释放数据；列几种 dtype 就编译几份；Dispatcher 存函数地址，按下标取；直接链静态库，注册会消失；`thread_local` 的开关不影响别的线程；跑算子时释放 GIL，释放后不碰 Python 对象；没崩不等于没错，用 ASan 查。其余在[第二章](#二逐篇回顾)每篇的「必记」里。

[^q2]: 用[第五章](#五通关自测)的三组题：A 组至少对 8 题，B 组至少 4 题，C 组每题说出一半以上的要点。D 组的表给出三个水平各有什么表现。
