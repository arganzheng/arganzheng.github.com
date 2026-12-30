---
layout: slides
title: "C++ 在 AI-Infra：从对象模型到算子扩展"
subtitle: "系列精华 · 十七篇正文每篇一页，讲清 PyTorch、vLLM 的 C++ 代码为什么这样写"
permalink: /slides/cpp-for-ai-infra.html
series: cpp-for-ai-infra
date: 2026-02-17 23:30:00 +0800
author: arganzheng
description: "《C++ 在 AI-Infra》系列的分享用幻灯片：报错出在编译、链接还是加载，at::Tensor 是 8 字节句柄，AT_DISPATCH 编几份，Dispatcher 怎样擦掉签名，TORCH_LIBRARY 怎样自动登记，锁与 atomic，no_grad 与 thread_local，GIL 与 ABI，以及构建、调试和测试。"
theme: white
transition: slide
---

## 这个系列回答什么问题

> **PyTorch 和 vLLM 的 C++ 源码里，这段代码为什么这样写？**

![同样写 y = x：vector 把六个数复制了一遍，Tensor 只复制一个指针，两边共用数据](/img/in-post/cpp-for-ai-infra-one-assignment.svg){: style="max-height: 300px"}

C++ 把很多事交给写代码的人决定，而且多数要在编译时就定下来

<aside class="notes" markdown="1">
总纲 /cpp-for-ai-infra.html。先问听众：左右两行写法一样，数据各有几份？赋值做什么由类型定义，这是读 C++ 和读 Java 的第一个差别。源码版本：PyTorch v2.14.0、vLLM v0.35.0、C++20。
</aside>

---

## 十七篇怎么连起来

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：十七篇的主线：能读能编译 → 看清算子内部 → 接进系统 → 改了不坏
flowchart LR
    S1["<b>先能读、能编译</b><br/>• 01 语法<br/>• 02 编译模型<br/>• 03 工程布局"]
    S2["<b>看清算子内部</b><br/>• 04–05 对象与所有权<br/>• 06 模板<br/>• 07–08 多态"]
    S3["<b>接进运行中的系统</b><br/>• 09–10 宏与静态注册<br/>• 11–12 并发<br/>• 13–14 与 Python 之间"]
    S4["<b>改了不坏</b><br/>• 15 构建<br/>• 16 调试<br/>• 17 测试"]
    S1 --> S2 --> S3 --> S4
```

<aside class="notes" markdown="1">
每一篇从一个问题出发：先是十几行能跑的小例子，再看真实源码，最后讲报错怎么读。另有一个从零写的小项目 mini-c10，一千多行，每步都能单独编译运行。
</aside>

---

## 01 · 语法：先认出每个符号属于哪一类

**先认符号，再看整体在做什么**

| 看到 | 先想到 |
|---|---|
| `const T& x` | 只读，不拷贝 |
| `a::b` | `a` 里面的 `b` |
| `f<T>(x)` | 类型填 `T`，会专门生成一份代码 |
| `[&](…) { … }` | 一个函数，写下时不执行 |
| `ALL_CAPS(…)` | 多半是宏，会展开成一段代码 |

<aside class="notes" markdown="1">
原文 /cpp-syntax-for-reading-source.html。用总纲的 scale_shift_cpu 演示：检查输入、准备输出、写好一段循环、按数据类型选一份、分给几个线程、返回。
</aside>

<!-- v -->

### 读懂一行：四类符号放在一起

```cpp
AT_DISPATCH_FLOATING_TYPES(x_c.scalar_type(), "scale_shift_cpu", [&] {
  const scalar_t* in = x_c.data_ptr<scalar_t>();
```

- `AT_DISPATCH_FLOATING_TYPES`：宏，展开成一个 `switch`
- `[&] { … }`：lambda，交给宏在每个 `case` 里调用
- `const scalar_t*`：指向只读数据的指针
- `data_ptr<scalar_t>()`：类型填 `scalar_t`

<aside class="notes" markdown="1">
原文 /cpp-syntax-for-reading-source.html。第七章逐行读这 14 行。scalar_t 由宏定义，06 会展开给大家看。
</aside>

---

## 02 · 编译模型：报错出在哪一步

**编译器一次只看一个文件，函数体在哪里以后才去找**

| 报错 | 哪一步 |
|---|---|
| `x.h: No such file` | 预处理 |
| `not declared` | 编译 |
| `undefined reference` | 链接 |
| `cannot open shared object file` | 加载：找不到库 |
| `undefined symbol` | 加载：库里没有这个名字 |

<aside class="notes" markdown="1">
原文 /cpp-compilation-model-from-cpp-to-shared-object.html。五步：预处理、编译、汇编、链接、加载。参数类型编进符号名，add(int, int) 是 _Z3addii。误区：-ltorch_cpu 已经依赖 libc10，就不用写 -lc10——直接用到谁就链接谁。
</aside>

<!-- v -->

### 链接：把引用接到定义上

![链接做的两件事：链接前两个 .o 各有自己的符号表，hello.o 引用（U）version_string 而 Version.o 定义（T）它；链接后合并、重定位，地址填实](/img/in-post/cpp-linking-symbol-resolution-and-relocation.svg){: style="max-height: 340px"}

<aside class="notes" markdown="1">
原文 /cpp-compilation-model-from-cpp-to-shared-object.html。链接前 hello.o 里 version_string 是 U（引用），Version.o 里是 T（定义）；链接后合并、重定位，地址填实。
</aside>

<!-- v -->

### 惰性绑定：第一次调用才填 GOT 槽

![version_string 的惰性绑定终态（ELF / glibc）：链接后 GOT[k+3] 指向 PLT 里的 push $k，启动时只加基址，第一次调用经 PLT0 进 ld.so 写成 B + st_value，第二次直接跳](/img/in-post/cpp-compilation-model-from-cpp-to-shared-object-lazy-plt-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-compilation-model-from-cpp-to-shared-object.html 第六章第 1 节，原文里这张图可以逐步播放。ELF / Linux x86-64 / glibc 2.35，链接时没有 -z now：hello 调 version_string 走 call version_string@plt；PLT[k+1] = jmp *GOT[k+3]、push $k、jmp PLT0；链接后 GOT[1]、GOT[2] 为 0，GOT[k+3] 指向 push $k；ld.so 启动时 GOT[1] = link_map、GOT[2] = _dl_runtime_resolve_xsavec，GOT[k+3] 只加基址 A；第一次调用经 PLT0 进 _dl_fixup，_dl_lookup_symbol_x 按名字在 libminic10.so 找到 _ZN7minic1014version_stringEv，写回 B + st_value；第二次调用 call → jmp *GOT[k+3] → version_string。-z now / LD_BIND_NOW=1 时启动即填完；Python 用 RTLD_NOW 加载扩展模块。
</aside>

---

## 03 · 工程布局：扩展该链接哪一个库

**进哪个库由 CMake 的清单决定，和命名空间无关**

```mermaid
%% 图：PyTorch 的库只朝一个方向依赖
flowchart LR
    C["<b>_C</b><br/>Python 的入口"] --> P["<b>libtorch_python</b><br/>Python 绑定"] --> T["<b>libtorch</b><br/>空壳"] --> CPU["<b>libtorch_cpu</b><br/>• Tensor<br/>• 算子"] --> C10["<b>libc10</b><br/>最底层的类型"]
```

- `torch::Tensor` 是 `at::Tensor`，在 `libtorch_cpu.so` 里
- 传 Python 的 `torch.Tensor`，要加 `libtorch_python.so`

<aside class="notes" markdown="1">
原文 /cpp-project-layout-namespaces-libraries-and-cmake.html。不确定时用 nm -DC 查。头文件里用到的依赖写 PUBLIC，只在 .cpp 里用到的写 PRIVATE。import torch 先加载 libtorch_global_deps.so，再加载 _C。
</aside>

---

## 04 · 对象与所有权（上）：`at::Tensor y = x;`

**两个 8 字节的句柄，指向同一份数据**

| 写法 | 发生什么 |
|---|---|
| `T b = a;` | 拷贝，做什么由类型定义 |
| `const T& r = a;` | 借用，不拷贝 |
| `T b = std::move(a);` | 搬走，`a` 变空 |
| `return t;` | 通常不拷贝也不移动 |

<aside class="notes" markdown="1">
原文 /cpp-objects-and-ownership-part-1-values-references-copy-move.html。std::move 只是标明可以拿走，真正搬内容的是移动构造。const Tensor& 只保护里面的指针，数据照样能改。引用不延长寿命：容器扩容、函数返回后会悬垂。
</aside>

<!-- v -->

### vector 扩容：Good 移动，Bad 拷贝

![vector 扩容：Good 用移动、Bad 退回拷贝](/img/in-post/cpp-objects-and-ownership-part-1-values-references-copy-move-vector-grow-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-objects-and-ownership-part-1-values-references-copy-move.html 第五章，原文里这张图可以逐步播放。reserve(2) 放两个元素，第三次 emplace_back 扩容 2 → 4（size + max(size, 1)），先在 B[2] 构造新元素。libstdc++ GCC 11.4.0：Good 的移动是 noexcept，走 _S_relocate，逐个「移动 + 析构」；Bad 先全部拷贝，再统一析构旧元素、释放 A。拷贝抛异常时 B 被清掉、A 原样，这是强异常保证。`vector<Tensor>` 的 noexcept 移动 = 复制 8 字节指针，拷贝 = 原子 +1 再 −1。
</aside>

---

## 05 · 对象与所有权（下）：数据在哪一行释放

**最后一个能找到它的句柄析构的那一行**

![x、y 两个句柄指向同一个 TensorImpl，再到 StorageImpl 和数据；每一部分下面标出由哪几篇讲](/img/in-post/cpp-for-ai-infra-series-recap-and-self-test-object-chain.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /cpp-objects-and-ownership-part-2-raii-and-reference-counting.html。显存没降，依次问：还有句柄吗，计算图保存了吗，还有 view 吗，是不是在缓存池里。拷贝句柄动 TensorImpl 的计数，建 view 动 StorageImpl 的计数。
</aside>

<!-- v -->

### 为什么不用 `std::shared_ptr`

![shared_ptr 与 intrusive_ptr 的内存布局对比](/img/in-post/cpp-objects-and-ownership-part-2-raii-and-reference-counting-shared-intrusive-layout.svg){: style="max-height: 360px"}

- 句柄 8 字节对 16 字节；4 亿个 tensor，每多 8 字节就是 3.2 GB
- 从裸指针能找到计数，才能把对象交给 Python 再接回来

<aside class="notes" markdown="1">
原文 /cpp-objects-and-ownership-part-2-raii-and-reference-counting.html。第四章。4 亿这笔账写在 TensorImpl.h 的注释里。代价：被管理的类型必须继承 intrusive_ptr_target。
</aside>

<!-- v -->

### mini-c10：句柄、计数与释放时序

![mini-c10 demo 的句柄、引用计数与释放时序](/img/in-post/cpp-objects-and-ownership-part-2-raii-and-reference-counting-release-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-objects-and-ownership-part-2-raii-and-reference-counting.html 第六章，原文里这张图可以逐步播放。x、y、z / w 三个句柄共享一个 TensorImpl：计数 1 → 2 → 3 → 2 → 1 → 1 → 0，移动不改计数；StorageImpl 计数全程 1。归零后 TensorImpl dtor → 成员 storage_ 让 StorageImpl 1 → 0、StorageImpl dtor → 成员 data_ 调删除器 free 0x101459c20（malloc 24 字节 = 2×3 个 float）。
</aside>

---

## 06 · 模板：那段 lambda 被编译了几次

**列了几种 dtype，就编译几份；运行时只选一次**

```cpp
AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16, self.scalar_type(), "my_op", [&] {
    auto* p = self.data_ptr<scalar_t>();   // 推导不出来，必须写明 <scalar_t>
});
```

| 宏 | 编几份 |
|---|---|
| `AT_DISPATCH_FLOATING_TYPES` | 2：`double`、`float` |
| 上面的 `…_AND2(kHalf, kBFloat16, …)` | 4 |
| `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4` | 13 |

<aside class="notes" markdown="1">
原文 /cpp-templates-and-generic-programming.html。误区：检查过 is_floating_point，FLOATING_TYPES 就一定能处理——float16 也是浮点，但没有对应的 case。再加一个编译时参数，份数就相乘。
</aside>

<!-- v -->

### `AT_DISPATCH_FLOATING_TYPES` 逐层展开到运行期

![AT_DISPATCH_FLOATING_TYPES 从宏展开、编译到运行期选 case（log_sigmoid_cpu，dtype 取 Float 与 Long）](/img/in-post/cpp-templates-and-generic-programming-dispatch-expand-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-templates-and-generic-programming.html 第五章，原文里这张图可以逐步播放。`log_sigmoid_cpu` 那一处调用：第一层拆成 `AT_DISPATCH_SWITCH` + `AT_DISPATCH_CASE_FLOATING_TYPES`，后者展开成 Double、Float 两个 `AT_DISPATCH_CASE`，lambda 文本从这里起有 2 份；第二层产出立即调用的外层 lambda 和 `switch (_st)`；第三层 `AT_PRIVATE_CASE_TYPE_USING_HINT` 把名字定为 `scalar_t`，`THO_PRIVATE_CASE_TYPE_USING_HINT_TMPL` 产出 `case` 块里的 `using scalar_t = ScalarTypeToCPPTypeT<…>`。编译出 2 个闭包类型（double、float）。运行期 Float：`TYPE` 求值 1 次，跳到 `case Float`；Long：落到 `default`，Python 里是 `NotImplementedError: "log_sigmoid_cpu" not implemented for 'Long'`。
</aside>

---

## 07 · 多态（上）：同一行调用，跑到不同的代码

**要么存地址、运行时取，要么编译时就选好**

| 写法 | 大小 | 什么时候用 |
|---|---|---|
| 虚函数 | 每个对象多 8 字节 | 希望别人扩展一组函数 |
| 函数指针 | 8 字节 | 不带数据，数量很多 |
| `c10::function_ref` | 16 字节 | 当场用完，只是借用 |
| `std::function` | 32 或 48 字节 | 要存起来以后用 |
| 模板参数 | 不占 | 内层循环，要内联 |

<aside class="notes" markdown="1">
原文 /cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html。std::function 的大小随标准库而定。例子依次是 Allocator、DataPtr 的删除器、TensorIterator::for_each、线程池的任务、cpu_kernel。误区：把子类对象放进 vector<Base>，子类的部分会被切掉。
</aside>

<!-- v -->

### 一次虚调用：读 vptr、取槽、间接跳转

![Square 的 vtable：通过 Shape* 调 area()、name() 与 delete 的终态](/img/in-post/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp-vcall-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html 第二章第 2 节，原文里这张图可以逐步播放。Itanium C++ ABI（Linux、macOS 的 clang 和 gcc）：vtable for Square 6 项，vptr 指向第 [0] 槽，前面是 offset_to_top 和 RTTI；虚析构占 [0] complete、[1] deleting 两个槽，所以 area 是第 2 槽（偏移 16）、name 是第 3 槽（偏移 24，Square 没覆盖，放的是 Shape::name）。s->area() 编译成 movq (%rdi), %rax；callq *16(%rax)，Square(2.0) 得 4.0；delete s 判空后 callq *8(%rax) 进 deleting 析构：先 ~Square → ~Shape，再 operator delete 释放 16 字节。
</aside>

---

## 08 · 多态（下）：签名不同的算子进同一张表

**存的时候擦掉签名，调用时由知道签名的一方转回去**

```mermaid
%% 图：KernelFunction 的类型擦除：注册时模板实例化两个适配函数并存下地址，调用时只剩三个字段
flowchart LR
    R["<b>注册时</b><br/>makeFromUnboxedFunctor&lt;KernelFunctor&gt;"]
    R -->|"实例化"| W1["<b>unboxed 适配</b><br/>static_cast 回 KernelFunctor*"]
    R -->|"实例化"| W2["<b>boxed 适配</b><br/>Stack 拆参数 → 调 → 压回"]
    subgraph KF["KernelFunction（非模板）"]
        direction TB
        F1["functor_"]
        F2["boxed_kernel_func_"]
        F3["unboxed_kernel_func_：void*"]
    end
    F1 -->|"拥有"| OBJ["<b>KernelFunctor 对象</b>"]
    F2 --> W2
    F3 -->|"按 Args... cast 回"| W1
    W1 --> OBJ
    W2 --> OBJ
```

<aside class="notes" markdown="1">
原文 /cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html。第二章。调用方知道签名（at::add）就把 void* 转回原来的函数指针；不知道签名（torch.ops、通用的 fallback）就把参数装进 IValue 压进 Stack。IValue 固定 16 字节。误区：Dispatcher 靠虚函数——成员模板不能是虚函数，它查表只是一次数组下标。
</aside>

<!-- v -->

### 每个算子两张表，按分发键取下标

![registerKernel 前后的 kernels_ 与 dispatchTable_](/img/in-post/cpp-polymorphism-part-2-type-erasure-and-tagged-unions-operator-entry-two-tables.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html。第五章。合并所有参数的分发键，取优先级最高的一个。普通 tensor 先进 Autograd 的 kernel，再查一次表，才到 CPU 或 CUDA。
</aside>

<!-- v -->

### boxed 路径：`Stack` 怎么变

![add.Tensor 两个方向的装箱 / 拆箱里 Stack 变化的终态（演示值）](/img/in-post/cpp-polymorphism-part-2-type-erasure-and-tagged-unions-boxed-stack-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html 第四章第 3 节，原文里这张图可以逐步播放。演示值 self = [1, 2]、other = [10, 20]、alpha = 1，结果 [11, 22]，num_inputs = 3。boxed 调用方 → unboxed kernel：peek 让 const Tensor& 形参绑到栈内 IValue，kernel 返回后才 drop 3 个，再 push result，栈从「…, self, other, alpha」变成「…, result」；先 drop 后调用会让引用悬垂。unboxed 调用方 → boxed kernel：boxArgs 新建 vector（reserve(3)，一次堆分配、3 次 IValue 构造），callBoxed 后只剩 result，PopResult 移出 Tensor，stack 随函数返回析构。源码 PyTorch v2.14.0 make_boxed_from_unboxed_functor.h、boxing.h。
</aside>

---

## 09 · 宏（上）：`TORCH_CHECK` 为什么必须是宏

**宏是编译前替换进来的文字，这里展开成一个 `if`**

![函数先算参数再检查，宏先检查，失败时才算参数](/img/in-post/cpp-macros-part-1-preprocessor-and-torch-check-lazy.svg){: style="max-height: 330px"}

只有宏能做到：失败才拼消息，拿到调用处的行号，拿到条件的原文

<aside class="notes" markdown="1">
原文 /cpp-macros-part-1-preprocessor-and-torch-check.html。拿不准就用编译器的 -E 看展开结果。另外两种用途：一张表展开几遍（X-macro），按平台留下或去掉一段（#ifdef）。去掉的那段编译器看不到，里面有错也不报。
</aside>

---

## 10 · 宏（下）：没人调用，算子怎么登记

**宏定义了一个全局变量，加载 `.so` 时它的构造函数会运行**

![构造 r1、构造 r2、进入 main 三个时刻表的内容](/img/in-post/cpp-macros-part-2-static-registration-and-codegen-self-register.svg){: style="max-height: 330px"}

- 直接链静态库：0 个算子，不报错
- 直接链 `.o`、动态库、`--whole-archive`：都能登记

<aside class="notes" markdown="1">
原文 /cpp-macros-part-2-static-registration-and-codegen.html。算子不见了：看 torch.ops.loaded_libraries，再用 nm -C 搜 TORCH_LIBRARY，再看引用的符号和 ldd。内置算子在 native_functions.yaml 里，2585 个条目，登记代码由 torchgen 生成。
</aside>

<!-- v -->

### 静态库里的注册器：链接器只取有人引用的 .o

![链接器处理 libminic10.a：取出 ops.o 和 Dispatcher.o，三个带注册器的成员被跳过；用 whole-archive 后全部成员进入](/img/in-post/cpp-macros-part-2-static-registration-and-codegen-link-scan-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-macros-part-2-static-registration-and-codegen.html 第四章第 1 节，原文里这张图可以逐步播放。main.o 缺 singleton、add、mul，链接器从归档里取出 ops.o，它又缺 lookup，再取出 Dispatcher.o，这时什么都不缺了；RegisterSchema.o、add.o、mul.o 没人要它们的符号，被跳过，四个注册器跟着留在库里。运行时表里 0 个算子，add(a, b) 能调用，但查表找不到 "add"。换成 `--whole-archive`（macOS 是 `-force_load`）后成员全部进入，注册器在 main 之前运行，表里 2 个算子，2 + 5 = 7、2 × 5 = 10。
</aside>

<!-- v -->

### 静态初始化顺序：全零的 map 与 guard 变量

![foo.o 先初始化时往全零的 g_registry 里插入而崩溃；改成函数内静态 registry() 后 guard 变量让第一次调用先构造](/img/in-post/cpp-macros-part-2-static-registration-and-codegen-init-order-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-macros-part-2-static-registration-and-codegen.html 第五章第 1–2 节，原文里这张图可以逐步播放。按 foo.cpp registry.cpp 链接，reg_foo 先往 bss 里全零的 g_registry 插入；libc++ 挂上节点后读 `__begin_node()->__left_`，`__begin_node_` 为 0，SIGSEGV，退出码 139（Apple clang 14，-O0、-O2 都一样）。即便不崩，registry.o 的构造函数也会把表重置为空。改成 `registry()`：guard 为 0 → `__cxa_guard_acquire` → 构造 r → `__cxa_guard_release`，guard 为 1，插入后 size 为 1。
</aside>

---

## 11 · 并发（上）：什么时候用锁，什么时候用 `atomic`

**几个数据一起变用锁；一个数、一步改完用 `atomic`**

![两个线程各加一次：普通的 ++n 丢了一次，fetch_add 不会](/img/in-post/cpp-concurrency-part-1-locks-and-atomics-lost-update.svg){: style="max-height: 330px"}

- 引用计数加一用 `relaxed`，减一用 `acq_rel`
- 拿着锁时，不调用别人传进来的函数，不等另一把锁

<aside class="notes" markdown="1">
原文 /cpp-concurrency-part-1-locks-and-atomics.html。减一用 acq_rel 是因为最后一个要负责 delete，得看到别人之前的写入。条件变量的 wait 一定要带条件。误区：每个操作都原子，合起来就安全——先检查再写入是两步。
</aside>

---

## 12 · 并发（下）：`no_grad` 为什么不影响别的线程

**开关是 `thread_local`：每个线程一份，新线程从初始值开始**

![main 的 grad 从 true 变 false 再恢复，worker 自己的那一份一直是初始值 true](/img/in-post/cpp-concurrency-part-2-thread-local-and-parallelism-two-copies.svg){: style="max-height: 320px"}

- `at::launch`、反向传播会带线程状态，`at::parallel_for` 不带
- 各线程只写自己的一段，所以不用加锁

<aside class="notes" markdown="1">
原文 /cpp-concurrency-part-2-thread-local-and-parallelism.html。守卫：构造时记下旧值再改，析构时写回；要起名字，不能拷贝。GRAIN_SIZE 是 32768，不超过就不并行。线程数：set_num_threads 优先，其次 MKL_NUM_THREADS，再次 OMP_NUM_THREADS，最后是物理核数。
</aside>

<!-- v -->

### 两个 Exclude 守卫嵌套：只记增量，逆序各减各的

![两个 Exclude 守卫嵌套时 T1 栈上的增量、TLS 的 excluded 集合与新调用落到的最高 key](/img/in-post/cpp-concurrency-part-2-thread-local-and-parallelism-exclude-guards-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-concurrency-part-2-thread-local-and-parallelism.html 第三章，原文里这张图可以逐步播放。CPU tensor 调 add_，excluded 按 Autocast、Autograd、ADInplaceOrView 三族画：进入前 1 0 0（TLS 存 0 0 0），新调用落到 AutogradCPU。外层 AutoDispatchBelowAutograd 增量 0 1 0，TLS 1 1 0，新调用落到 ADInplaceOrView；内层 AutoDispatchBelowADInplaceOrView 请求 0 1 1、增量只有 0 0 1，TLS 1 1 1，新调用落到 BackendSelect（fallthrough 到 CPU）。内层析构减 0 0 1，外层析构减 0 1 0，回到 1 0 0；另一线程 T2 始终 1 0 0。redispatch 本身不读 TLS，用 `ks & after_autograd_keyset` / `ks & after_ADInplaceOrView_keyset`；TLS 管 kernel 里嵌套发起的新调用。源码 c10/core/impl/LocalDispatchKeySet.cpp（v2.14.0）。
</aside>

<!-- v -->

### 原生线程池 invoke_parallel：remaining 与条件变量

![parallel_for(0, 1000, 300, f) 在原生线程池上的分块、remaining 递减与唤醒](/img/in-post/cpp-concurrency-part-2-thread-local-and-parallelism-invoke-parallel-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-concurrency-part-2-thread-local-and-parallelism.html 第六章，原文里这张图可以逐步播放。parallel_for(0, 1000, 300, f)、8 个线程：chunk_size = max(300, divup(1000, 8) = 125) = 300，4 个任务 [0, 300) [300, 600) [600, 900) [900, 1000)。remaining 先设为 4；任务 1–3 交给线程池，任务 0 由调用线程自己跑。图中是一种可能的交错：池线程 2 做完 4→3，调用线程做完 3→2，持锁读到 2 后 cv.wait；池线程 1 做完 2→1，池线程 3 做完 1→0 并 notify_one；调用线程醒来，eptr 为空，返回。检查与递减同在 state.mutex 下，不丢唤醒；wait 不带谓词，不防虚假唤醒。源码 aten/src/ATen/ParallelNative.cpp（v2.14.0）。
</aside>

---

## 13 · 与 Python 之间（上）：一个 `Tensor` 来回一趟

**进 3 次、出 2 次转换，不拷贝数据；跑算子时放开 GIL**

![一次 torch.ops.myops.scale(t, 2.0) 的 13 步：GIL 在 M、W 之间交接，t 的 C++ 计数 1→2→1、Python 计数 n→n+1→n，stack 先装 t 和 2.0 再装 y，y 的 C++ 计数 1→2→1、Python 计数 1→2→1](/img/in-post/cpp-python-binding-part-1-refcount-gil-and-pybind11-op-trip-steps.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /cpp-python-binding-part-1-refcount-gil-and-pybind11.html 第八章，原文里这张图可以逐步播放。PyTorch v2.14.0。转换 1：`py::cast` 里 `value = THPVariable_Unpack(obj)` 拷贝，t 的 C++ 计数 1 → 2，1 → 2 钩子 `Py_INCREF`（n → n+1）；转换 2 移进 `IValue`，stack = {t, 2.0}；`gil_scoped_release` 放 GIL，另一个线程 W 跑字节码；kernel 返回 y（C++ 1，无 Python 对象）；boxed 适配先 drop 输入：2 → 1 钩子里 `gil_scoped_acquire` 从 W 手里临时拿回 GIL 做 `Py_DECREF(t)`；再把 y 压栈；`PyEval_RestoreThread` 拿回 GIL；`THPVariable_Wrap(const&)`：`tp_alloc`（Python 1）、拷贝进 `cdata`（C++ 2）、`get_or_init` 先 `Py_INCREF`（2）再置 `kHasPyObject`；局部 tensor 析构 → C++ 1、Python 1。右值重载 `THPVariable_Wrap(TensorBase&&)` 省掉这一对 INCREF / DECREF。
</aside>

<!-- v -->

### 放开 GIL 之后，什么不能碰

| 能用 | 不能碰 |
|---|---|
| `at::Tensor`、`std::vector`、数字 | `PyObject*` |
| 自己加的 C++ 锁 | `py::object` 的拷贝和析构 |

- 参数先全部转成 C++ 类型，再放开
- C++ 线程要调 Python，先 `gil_scoped_acquire`
- 先拿 GIL，再拿 C++ 的锁

<aside class="notes" markdown="1">
原文 /cpp-python-binding-part-1-refcount-gil-and-pybind11.html。第五章。GIL 保护的是 Python 对象，at::Tensor 是 C++ 对象。反过来拿锁会死锁：一个线程拿着 C++ 锁等 GIL，另一个拿着 GIL 等 C++ 锁。
</aside>

---

## 14 · 与 Python 之间（下）：`import` 时才报错

**加载时才按名字找，名字里编进了参数类型**

| 哪一层 | 对不上时看到什么 |
|---|---|
| Python | 文件名里的 `cp312` 不符，找不到模块 |
| C++ 标准库 | `GLIBCXX_3.4.x not found`，或名字里有 `__cxx11` |
| PyTorch | `undefined symbol: _ZN3c10…` |
| 布局变了，名字没变 | 不报错，读到错的数据 |

<aside class="notes" markdown="1">
原文 /cpp-python-binding-part-2-abi.html。先 c++filt 还原，再到库里比较同名函数。现在的 PyTorch 只有新布局的 std::string，不要加 -D_GLIBCXX_USE_CXX11_ABI=0。办法：编译和运行用同一个版本，或改用 libtorch stable ABI，vLLM 的 CUDA 算子已经这样做。
</aside>

<!-- v -->

### 布局编进机器码：一个字段偏移

![内联访问把字段偏移编进扩展；调库导出的函数则偏移留在库里](/img/in-post/cpp-python-binding-part-2-abi-offset-baked.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /cpp-python-binding-part-2-abi.html 第二章。例子：V1 的 `Shape` 是 numel、ndim，V2 中间加了 version（值为 7）。扩展按 V1 编译，内联的 `s->get_ndim()` 编成 `movq 8(%rdi), %rax`；用在 V2 的库上读到 version，得到 7 而不是 2，链接和加载都不报错。改成调库导出的 `shape_ndim(s)`，偏移 16 在库里随 v2 一起编，扩展只记函数名，这就是 libtorch stable ABI（`AtenTensorHandle` + `aoti_torch_get_strides`）的做法，代价是每次访问多一次函数调用。
</aside>

---

## 15 · 工具链（上）：改一点，不用全部重来

**Ninja 比时间，挑出要重编的；ccache 比内容，取回编过的**

![七种改动各让哪几个文件重编：灰色不动，绿色由 ccache 取出，橙色真正编译](/img/in-post/cpp-toolchain-part-1-build-what-rebuilds.svg){: style="max-height: 330px"}

- PyTorch v2.14.0：C++20，GCC 11.3 或 Clang 16 以上，CUDA 12.6 以上
- 换了环境或开关不生效，删掉构建目录

<aside class="notes" markdown="1">
原文 /cpp-toolchain-part-1-build.html。同一个循环 -O0 774 ms、-O2 135 ms、-O3 39 ms，测性能不能用 Debug 版。-g 不让程序变慢。全量构建约 1300 个源文件，30 到 60 分钟。
</aside>

---

## 16 · 工具链（中）：找到出错的那一行

**崩了看栈；没崩但不对，用 sanitizer 重编一份**

![四行代码执行过程中，旧内存里的内容、它归谁，以及 ASan 记录的状态](/img/in-post/cpp-toolchain-part-2-debugging-and-sanitizers-use-after-free.svg){: style="max-height: 330px"}

- ASan 约 2 倍时间；TSan 5–15 倍，两个不能一起开
- 报告里三张栈：在哪里访问、释放、分配

<aside class="notes" markdown="1">
原文 /cpp-toolchain-part-2-debugging-and-sanitizers.html。退出码 139 是段错误。先故意写错一次，确认 sanitizer 真的生效。跑 Python 时设 detect_leaks=0。TSan 认识原子操作，报在引用计数附近也先当真的查。
</aside>

<!-- v -->

### ASan 怎样发现越界一个字节

![ASan 的影子内存：13 字节的内存对应 00 和 05，p[13] 超出了 05 允许的范围](/img/in-post/cpp-toolchain-part-2-debugging-and-sanitizers-shadow-memory.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /cpp-toolchain-part-2-debugging-and-sanitizers.html。第六章。编译器在每次访问前插入一次检查。没有重新编译的库不在检查范围内。
</aside>

---

## 17 · 工具链（下）：错误不再回来

**写成测试，把实现改错一次，确认它真的会失败**

![五种改错方式下，十个测试各自通过、失败还是崩溃](/img/in-post/cpp-toolchain-part-3-tests-and-static-analysis-mutations.svg){: style="max-height: 330px"}

- 从 Python 看得到的写 pytest，看不到的写 gtest
- clangd → clang-format → Debug → 测试 → clang-tidy → ASan → TSan → CI

<aside class="notes" markdown="1">
原文 /cpp-toolchain-part-3-tests-and-static-analysis.html。intrusive_ptr_test.cpp 有 325 个测试，专门测计数何时变、对象何时析构。八步按成本从低到高。
</aside>

---

## 贯穿线：和 Java 比，哪些事提前定了

| 决定什么 | Java | C++ | 篇 |
|---|---|---|---|
| 函数在哪 | 用到时由类加载器找 | 链接时、加载时按名字找 | 02、14 |
| 对象活多久 | GC | 最后一个句柄析构时 | 04、05 |
| 泛型的类型 | 擦除，一份代码 | 每种类型一份 | 06 |
| 签名各异的实现 | 反射或统一接口 | 存地址，擦掉签名 | 07、08 |
| 实现怎样登记 | 注解扫描、`ServiceLoader` | 全局变量的构造函数 | 10 |
| 线程状态 | `ThreadLocal` | `thread_local` 加守卫 | 12 |

<aside class="notes" markdown="1">
对应总纲的「Java 经验：哪些帮得上，哪些会误导」。
</aside>

---

## 贯穿线：进入时做，离开时恢复

| 类 | 构造时 | 析构时 | 篇 |
|---|---|---|---|
| `unique_ptr`、`DataPtr` | 接管内存 | 归还内存 | 05 |
| `std::lock_guard` | 加锁 | 解锁 | 11 |
| `NoGradGuard` | 记旧值，设新值 | 写回旧值 | 12 |
| `py::object` | 接管一个引用 | 计数减一 | 13 |
| `gil_scoped_release` | 放开 GIL | 拿回 GIL | 13 |

<aside class="notes" markdown="1">
代替 Java 的 finally：中途 return 或抛异常也会运行。两条纪律：要起名字，不要拷贝。
</aside>

---

## 常见误区（一）

- 「`const Tensor&` 保证数据不被改」：只保护里面的指针
- 「`del x` 之后显存马上还给系统」：先还给缓存池
- 「`AT_DISPATCH` 的 lambda 只编一份」：每个 `case` 一份
- 「检查过是浮点就都能处理」：`float16` 没有对应的 `case`
- 「Dispatcher 靠虚函数」：存函数地址，按下标取
{: .fragments}

---

## 常见误区（二）

- 「没报错就登记上了」：静态库里没人引用的会丢掉
- 「`no_grad` 里启动的线程也不记梯度」：新线程从初始值开始
- 「放开 GIL 就不能用 `Tensor`」：不能碰的是 Python 对象
- 「能加载就说明版本配上了」：布局变了不会报错
- 「测试过了就没有内存错误」：用 ASan 再跑一遍
{: .fragments}

---

## 下一步

- **通关自测**：系列总结里有三组题，和 `scale_shift_cpu` 的逐行答案
- **动手**：mini-c10，十二步，每步都能单独编译运行
- **往上**：《PyTorch 深度实践》，讲 Dispatcher、Autograd 本身
- **往下**：《GPU Kernel 工程》，讲 kernel 怎样写、怎样调试

<aside class="notes" markdown="1">
总纲 /cpp-for-ai-infra.html，总结 /cpp-for-ai-infra-series-recap-and-self-test.html。
</aside>
