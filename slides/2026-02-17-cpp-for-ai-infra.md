---
layout: slides
title: "C++ 在 AI-Infra：从对象模型到算子扩展"
subtitle: "系列精华 · 八篇正文每篇一页，以 PyTorch 源码为例、Java 为参照"
permalink: /slides/cpp-for-ai-infra.html
series: cpp-for-ai-infra
date: 2026-02-17 23:30:00 +0800
author: arganzheng
description: "《C++ 在 AI-Infra》系列的分享用幻灯片：编译四阶段与三类「找不到」、at::Tensor 是 8 字节句柄、AT_DISPATCH 编几份、Dispatcher 的手工类型擦除、TORCH_LIBRARY 的静态注册、no_grad 的 thread_local、pybind11 的引用计数与 GIL、ASan / TSan 与 CI 矩阵。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> C++ 把 Java 交给**运行时**的决定——对象放在哪里、活多久、类型是什么、调哪个实现、线程状态怎么传、怎么与另一个运行时对话、编成什么——**全部前移到了编译期和链接期**，由程序员显式做出。

| | 语言核心 | 工程实践 |
|---|---|---|
| 篇 | 01 编译模型 · 02 对象模型 · 03 模板 · 04 多态 | 05 宏与注册 · 06 并发与 TLS · 07 Python 边界 · 08 工具链 |
| 方法 | 每篇从 PyTorch v2.10.0 / vLLM v0.15.0 的一段真实源码出发，Java 为参照，在 mini-c10 里再实现一遍 | |

<aside class="notes" markdown="1">
总纲：/cpp-for-ai-infra.html。这带来了性能和确定性，也带来了八篇讨论的全部复杂性。
</aside>

---

## 八篇怎么连起来

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 150}}}%%
flowchart TB
    subgraph L["语言核心"]
        direction TB
        C1a["01 上 编译模型"] --> C1b["01 下 工程布局"]
        C1a --> C2["02 值与所有权"]
        C2 --> C3["03 模板与泛型"]
        C2 --> C4["04 多态与类型擦除"]
    end
    subgraph E["工程实践"]
        direction TB
        C5["05 宏与静态注册"]
        C6["06 并发与内存"]
        C7["07 与 Python"]
        C8["08 构建与调试"]
    end
    C3 & C4 --> C5
    C2 --> C6
    C2 & C4 --> C7
    C1a --> C8
```

---

## 01 · 编译模型：`import torch` 加载了哪些 .so

**每类「找不到」只属于一个阶段：编译 / 链接 / 加载**

![链接做的两件事：链接前两个 .o 各有自己的符号表，hello.o 引用（U）version_string 而 Version.o 定义（T）它；链接后合并、重定位，地址填实](/img/in-post/cpp-linking-symbol-resolution-and-relocation.svg){: style="max-height: 340px"}

<aside class="notes" markdown="1">
原文 /cpp-compilation-model-from-cpp-to-shared-object.html 与 /cpp-project-layout-namespaces-libraries-and-cmake.html。20 行源文件预处理后 40222 行。
结论原文：编译器只看得见**一个翻译单元**，符号由链接器与动态加载器在两个时刻解析；每类「找不到」只出现在一个阶段——`not declared`（编译）/ `undefined reference`（链接）/ `undefined symbol`（加载）。
</aside>

<!-- v -->

### 惰性绑定：第一次调用才填 GOT 槽

![version_string 的惰性绑定终态（ELF / glibc）：链接后 GOT[k+3] 指向 PLT 里的 push $k，启动时只加基址，第一次调用经 PLT0 进 ld.so 写成 B + st_value，第二次直接跳](/img/in-post/cpp-compilation-model-from-cpp-to-shared-object-lazy-plt-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-compilation-model-from-cpp-to-shared-object.html 第六章第 1 节，原文里这张图可以逐步播放。ELF / Linux x86-64 / glibc 2.35，链接时没有 -z now：hello 调 version_string 走 call version_string@plt；PLT[k+1] = jmp *GOT[k+3]、push $k、jmp PLT0；链接后 GOT[1]、GOT[2] 为 0，GOT[k+3] 指向 push $k；ld.so 启动时 GOT[1] = link_map、GOT[2] = _dl_runtime_resolve_xsavec，GOT[k+3] 只加基址 A；第一次调用经 PLT0 进 _dl_fixup，_dl_lookup_symbol_x 按名字在 libminic10.so 找到 _ZN7minic1014version_stringEv，写回 B + st_value；第二次调用 call → jmp *GOT[k+3] → version_string。-z now / LD_BIND_NOW=1 时启动即填完；Python 用 RTLD_NOW 加载扩展模块。
</aside>

<!-- v -->

### 数字与顺序

| 量 | 数 |
|---|---|
| 四阶段 + 加载 | 预处理 → 编译 → 汇编 → 链接 → `ld.so` 加载 |
| 20 行源文件 | 预处理后 40,222 行 |
| `ld.so` 搜索顺序 | RPATH → `LD_LIBRARY_PATH` → RUNPATH → 系统 |
| `import torch` 的库链 | `libtorch_global_deps.so`（`RTLD_GLOBAL`）→ `_C` → `torch_python` → `torch` → `torch_cpu` → `c10` |

<aside class="notes" markdown="1">
补充要点：库分层：依赖只能向下（《工程布局》的四层源码在 .so 上的形态）
</aside>

<!-- v -->


### 常见误区

- 「`-ltorch_cpu` 已经依赖 `libc10.so`，不用再写 `-lc10`」——GNU ld 默认 `--no-copy-dt-needed-entries`，引用了 `c10::` 就显式 `-lc10`

---

## 02 · 对象模型：`Tensor y = x;` 之后发生了什么

**`Tensor` = 8 字节值句柄；`=` 拷句柄计数 +1，计数归零才释放数据**

![shared_ptr 与 intrusive_ptr 的内存布局对比](/img/in-post/cpp-objects-and-ownership-part-2-raii-and-reference-counting-shared-intrusive-layout.svg){: style="max-height: 380px"}

<aside class="notes" markdown="1">
原文 /cpp-objects-and-ownership-part-2-raii-and-reference-counting.html。del 后显存未降的四步排查：别的 Python 引用 → autograd 保存 → view 活着 → 在缓存池。
</aside>

<!-- v -->

## 要点

**8 字节句柄；`=` 只拷句柄计数 +1**

| 要点 | 细节 |
|---|---|
| `clone()` 才是新的一块数据 | `Tensor` 8 字节 vs `shared_ptr` 16 字节 + 控制块：400M 个活 tensor 每加一个字多 3.2 GB |
| 只读参数用 `const Tensor&` 省掉两次原子操作 | 但 `Tensor` 的 `const` 是**浅的**——in-place 算子的输出参数就是 `const Tensor&` |

<!-- v -->

### mini-c10：句柄、计数与释放时序

![mini-c10 demo 的句柄、引用计数与释放时序](/img/in-post/cpp-objects-and-ownership-part-2-raii-and-reference-counting-release-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-objects-and-ownership-part-2-raii-and-reference-counting.html 第六章，原文里这张图可以逐步播放。x、y、z / w 三个句柄共享一个 TensorImpl：计数 1 → 2 → 3 → 2 → 1 → 1 → 0，移动不改计数；StorageImpl 计数全程 1。归零后 TensorImpl dtor → 成员 storage_ 让 StorageImpl 1 → 0、StorageImpl dtor → 成员 data_ 调删除器 free 0x101459c20（malloc 24 字节 = 2×3 个 float）。
</aside>

<!-- v -->

### vector 扩容：Good 移动，Bad 拷贝

![vector 扩容：Good 用移动、Bad 退回拷贝](/img/in-post/cpp-objects-and-ownership-part-1-values-references-copy-move-vector-grow-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-objects-and-ownership-part-1-values-references-copy-move.html 第五章，原文里这张图可以逐步播放。reserve(2) 放两个元素，第三次 emplace_back 扩容 2 → 4（size + max(size, 1)），先在 B[2] 构造新元素。libstdc++ GCC 11.4.0：Good 的移动是 noexcept，走 _S_relocate，逐个「移动 + 析构」；Bad 先全部拷贝，再统一析构旧元素、释放 A。拷贝抛异常时 B 被清掉、A 原样，这是强异常保证。`vector<Tensor>` 的 noexcept 移动 = 复制 8 字节指针，拷贝 = 原子 +1 再 −1。
</aside>

---

## 03 · 模板：`AT_DISPATCH` 里的 lambda 被编译了几次

**N 个 dtype 就编 N 份；运行期只有一个 switch**

```cpp
AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16, self.scalar_type(), "my_op", [&] {
    // 这段 lambda 被复制进每个 case，scalar_t 在每个 case 里是不同的类型
    auto* p = self.data_ptr<scalar_t>();   // 不从返回值推导 → 必须显式 <scalar_t>
    ...
});
```

| 宏 | 编几份 |
|---|---|
| `AT_DISPATCH_FLOATING_TYPES` | 2（float、double）——**不含 Half / BFloat16** |
| `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4` | 13（7 + 2 + 4） |
| vLLM 的 kernel | 3 dtype × 2 width = 6 份 |

<aside class="notes" markdown="1">
原文 /cpp-templates-and-generic-programming.html。
结论原文：模板为每组参数生成一份代码；`AT_DISPATCH` 是一个 `switch`，每个 `case` 里 `using scalar_t = ...` 再粘贴 lambda——**N 个 dtype 就编 N 份**；运行期只有一个 `switch`。
</aside>

<!-- v -->

### `AT_DISPATCH_FLOATING_TYPES` 逐层展开到运行期

![AT_DISPATCH_FLOATING_TYPES 从宏展开、编译到运行期选 case（log_sigmoid_cpu，dtype 取 Float 与 Long）](/img/in-post/cpp-templates-and-generic-programming-dispatch-expand-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-templates-and-generic-programming.html 七.5，原文里这张图可以逐步播放。`log_sigmoid_cpu` 那一处调用：第一层拆成 `AT_DISPATCH_SWITCH` + `AT_DISPATCH_CASE_FLOATING_TYPES`，后者展开成 Double、Float 两个 `AT_DISPATCH_CASE`，lambda 文本从这里起有 2 份；第二层产出立即调用的外层 lambda 和 `switch (_st)`；第三层 `AT_PRIVATE_CASE_TYPE_USING_HINT` 把名字定为 `scalar_t`，`THO_PRIVATE_CASE_TYPE_USING_HINT_TMPL` 产出 `case` 块里的 `using scalar_t = ScalarTypeToCPPTypeT<…>`。编译出 2 个闭包类型（double、float）。运行期 Float：`TYPE` 求值 1 次，跳到 `case Float`；Long：落到 `default`，Python 里是 `NotImplementedError: "log_sigmoid_cpu" not implemented for 'Long'`。
</aside>

<!-- v -->


### 常见误区

- 「`TORCH_CHECK(x.is_floating_point())` 之后 `FLOATING_TYPES` 一定能处理」——Half / BFloat16 也是浮点，但不在那两个 `case` 里

---

## 04 · 多态与类型擦除：Dispatcher 不是虚函数

**类型擦除 = 函数指针 + 模板适配器，无虚调用**

| 可调用对象 | 大小 |
|---|---|
| 函数指针 | 8 字节 |
| `function_ref` | 16 字节（不拥有） |
| `std::function` | 32 字节 + 可能的堆分配 |
| `IValue` | 16 字节（4 tag + 8 payload） |

<aside class="notes" markdown="1">
原文 /cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html。
结论原文：`KernelFunction` = `intrusive_ptr<OperatorKernel>` + boxed 指针 + `void*` unboxed——**函数指针 + 模板生成的适配器**的手工类型擦除；`lookup` 一次数组下标，全程无虚调用；unboxed 为快，boxed（`Stack*` 上的 `IValue`）为通用层写一次。
补充要点：虚函数 / CRTP / 类型擦除 / `std::variant` 四种多态各在 PyTorch 哪里用
</aside>

<!-- v -->

### 一次虚调用：读 vptr、取槽、间接跳转

![Square 的 vtable：通过 Shape* 调 area()、name() 与 delete 的终态](/img/in-post/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp-vcall-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html 第二章第 2 节，原文里这张图可以逐步播放。Itanium C++ ABI（Linux、macOS 的 clang 和 gcc）：vtable for Square 6 项，vptr 指向第 [0] 槽，前面是 offset_to_top 和 RTTI；虚析构占 [0] complete、[1] deleting 两个槽，所以 area 是第 2 槽（偏移 16）、name 是第 3 槽（偏移 24，Square 没覆盖，放的是 Shape::name）。s->area() 编译成 movq (%rdi), %rax；callq *16(%rax)，Square(2.0) 得 4.0；delete s 判空后 callq *8(%rax) 进 deleting 析构：先 ~Square → ~Shape，再 operator delete 释放 16 字节。
</aside>

<!-- v -->

### `KernelFunction` 里存了什么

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
原文 /cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html 第二章第 4 节。注册时模板知道 `KernelFunctor`，实例化两个静态适配函数并存下地址；之后外壳只拿地址，调用时由调用方显式给出的 `Args...` 把 `void*` cast 回原签名。四种组合里只有「unboxed 注册 + unboxed 调用」「boxed 注册 + boxed 调用」两格没有装箱 / 拆箱开销。
</aside>

<!-- v -->

### boxed 路径：`Stack` 怎么变

![add.Tensor 两个方向的装箱 / 拆箱里 Stack 变化的终态（演示值）](/img/in-post/cpp-polymorphism-part-2-type-erasure-and-tagged-unions-boxed-stack-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html 第四章第 3 节，原文里这张图可以逐步播放。演示值 self = [1, 2]、other = [10, 20]、alpha = 1，结果 [11, 22]，num_inputs = 3。boxed 调用方 → unboxed kernel：peek 让 const Tensor& 形参绑到栈内 IValue，kernel 返回后才 drop 3 个，再 push result，栈从「…, self, other, alpha」变成「…, result」；先 drop 后调用会让引用悬垂。unboxed 调用方 → boxed kernel：boxArgs 新建 vector（reserve(3)，一次堆分配、3 次 IValue 构造），callBoxed 后只剩 result，PopResult 移出 Tensor，stack 随函数返回析构。源码 PyTorch v2.14.0 make_boxed_from_unboxed_functor.h、boxing.h。
</aside>

<!-- v -->


### 常见误区

- 「Dispatcher 是 `Map<DispatchKey, Kernel>` 加接口虚调用」——签名一致性靠 `CppSignature` 校验，不靠接口

---

## 05 · 宏与静态注册：算子怎么出现在 `torch.ops` 下

**注册者是加载器不是用户——静态对象在 dlopen 时登记**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
flowchart TB
    M["TORCH_LIBRARY(myops, m)"] --> S["static TorchLibraryInit"]
    S --> SO[".so 的 .init_array"]
    SO -- "dlopen" --> INIT["跑构造函数"]
    INIT --> D[("Dispatcher 登记")]
    D --> PY["torch.ops.myops.scale 可用"]
    classDef hot fill:#fde68a,stroke:#b45309
    class INIT hot
```

<aside class="notes" markdown="1">
原文 /cpp-macros-part-2-static-registration-and-codegen.html。
结论原文：`TORCH_LIBRARY` 展开成**静态对象**，`dlopen` 执行 `.init_array` 时其构造函数向 `Dispatcher` 登记——**调用者是加载器，不是用户代码**。
</aside>

<!-- v -->

## 要点

**注册者是加载器——静态库静默丢 .o**

| 要点 | 细节 |
|---|---|
| 四种链接方式里只有「静态库直接链」注册表为空 | 未被引用的 .o 被链接器静默丢弃 |
| 宏三种用途：粘贴代码、拿源码位置、生成标识符 | `TORCH_CHECK` 必须是宏的两个理由（`__FILE__/__LINE__`、惰性求值消息） |
| `native_functions.yaml` 2,585 条目、一条生成十几处代码 | 跨库类型要 `C10_API` 导出 typeinfo |
| 排查：`nm -C libmyops.so &#124; grep TORCH_LIBRARY` | 静态库用 `--whole-archive` / `-force_load` |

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

## 06 · 并发、内存模型、TLS：`with torch.no_grad()` 在 C++ 层做了什么

**`no_grad` 是 thread_local：每线程一份、新线程不继承**

| 机制 | 数 / 规则 |
|---|---|
| memory order | 六种；引用计数 relaxed 增、acq_rel 减 |
| `intrusive_ptr` 合并计数 | 64 位：低 32 强、高 31 弱、第 63 位 PyObject |
| 守卫三步骨架 | 构造时保存旧值并设新值 → 作用域内生效 → 析构恢复 |
| 线程数优先级 | `set_num_threads` > `MKL_NUM_THREADS` > `OMP_NUM_THREADS` > 核数 |
| `GRAIN_SIZE` | 32,768——`parallel_for` 少于它不切 |

<aside class="notes" markdown="1">
原文 /cpp-concurrency-part-2-thread-local-and-parallelism.html。
结论原文：改的是一个 **`thread_local` 变量**；每线程一份、**新线程不继承**——worker 读到默认值 `True`，要跨线程必须用 `at::ThreadLocalState` + `ThreadLocalStateGuard` 显式传播。
补充要点：DataLoader worker、autograd 引擎线程、`at::launch` 都要传 TLS
</aside>

<!-- v -->


### 常见误区

- 「主线程 `no_grad` 里启动的线程也在 `no_grad` 下」——不是

<!-- v -->

### 两个 Exclude 守卫嵌套：只记增量，逆序各减各的

![两个 Exclude 守卫嵌套时 T1 栈上的增量、TLS 的 excluded 集合与新调用落到的最高 key](/img/in-post/cpp-concurrency-part-2-thread-local-and-parallelism-exclude-guards-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-concurrency-part-2-thread-local-and-parallelism.html 七.4，原文里这张图可以逐步播放。CPU tensor 调 add_，excluded 按 Autocast、Autograd、ADInplaceOrView 三族画：进入前 1 0 0（TLS 存 0 0 0），新调用落到 AutogradCPU。外层 AutoDispatchBelowAutograd 增量 0 1 0，TLS 1 1 0，新调用落到 ADInplaceOrView；内层 AutoDispatchBelowADInplaceOrView 请求 0 1 1、增量只有 0 0 1，TLS 1 1 1，新调用落到 BackendSelect（fallthrough 到 CPU）。内层析构减 0 0 1，外层析构减 0 1 0，回到 1 0 0；另一线程 T2 始终 1 0 0。redispatch 本身不读 TLS，用 `ks & after_autograd_keyset` / `ks & after_ADInplaceOrView_keyset`；TLS 管 kernel 里嵌套发起的新调用。源码 c10/core/impl/LocalDispatchKeySet.cpp（v2.10.0）。
</aside>

<!-- v -->

### 原生线程池 invoke_parallel：remaining 与条件变量

![parallel_for(0, 1000, 300, f) 在原生线程池上的分块、remaining 递减与唤醒](/img/in-post/cpp-concurrency-part-2-thread-local-and-parallelism-invoke-parallel-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-concurrency-part-2-thread-local-and-parallelism.html 十.4，原文里这张图可以逐步播放。parallel_for(0, 1000, 300, f)、8 个线程：chunk_size = max(300, divup(1000, 8) = 125) = 300，4 个任务 [0, 300) [300, 600) [600, 900) [900, 1000)。remaining 先设为 4；任务 1–3 交给线程池，任务 0 由调用线程自己跑。图中是一种可能的交错：池线程 2 做完 4→3，调用线程做完 3→2，持锁读到 2 后 cv.wait；池线程 1 做完 2→1，池线程 3 做完 1→0 并 notify_one；调用线程醒来，eptr 为空，返回。检查与递减同在 state.mutex 下，不丢唤醒；wait 不带谓词，不防虚假唤醒。源码 aten/src/ATen/ParallelNative.cpp（v2.10.0）。
</aside>

---

## 07 · 与 Python 之间：一个 Tensor 来回几次转换

**5 次类型转换零拷贝；GIL 转参持有、跑 kernel 释放**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
flowchart TB
    PY["torch.Tensor"] -- "① 转成 C++" --> CPP["at::Tensor 参数"]
    CPP -- "② 释放 GIL" --> K["kernel 运行"]
    K -- "③ 拿 GIL" --> OUT["返回值"]
    OUT -- "④ 包 PyObject" --> PY2["torch.Tensor"]
    classDef gil fill:#fde2e2,stroke:#c0392b
    class K gil
```

<aside class="notes" markdown="1">
原文 /cpp-python-binding-part-2-abi.html。
结论原文：输入 3 次、输出 2 次类型转换，**无一步拷贝数据**；**GIL 转参数时持有、跑 kernel 时释放**——放掉 GIL 后 C++ 值随便用，不能碰 `PyObject*`。
</aside>

<!-- v -->

## 要点

**五次转换零拷贝；GIL 转参持有、跑 kernel 释放**

| 要点 | 细节 |
|---|---|
| 引用三种 | new / borrowed / stolen |
| ABI 三层：CPython、libstdc++、PyTorch | 2.7 起 Linux wheel 全部 CXX11 ABI，**v2.10.0 开关已删**——显式传 `-D_GLIBCXX_USE_CXX11_ABI=0` 反而制造 `__cxx11` 类 undefined symbol |
| `cpp_extension` 检查 GCC ≥ 5、不检查 PyTorch 版本 | |

<!-- v -->

### 布局编进机器码：一个字段偏移

![内联访问把字段偏移编进扩展；调库导出的函数则偏移留在库里](/img/in-post/cpp-python-binding-part-2-abi-offset-baked.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /cpp-python-binding-part-2-abi.html 第二章。例子：V1 的 `Shape` 是 numel、ndim，V2 中间加了 version（值为 7）。扩展按 V1 编译，内联的 `s->get_ndim()` 编成 `movq 8(%rdi), %rax`；用在 V2 的库上读到 version，得到 7 而不是 2，链接和加载都不报错。改成调库导出的 `shape_ndim(s)`，偏移 16 在库里随 v2 一起编，扩展只记函数名，这就是 libtorch stable ABI（`AtenTensorHandle` + `aoti_torch_get_strides`）的做法，代价是每次访问多一次函数调用。
</aside>

<!-- v -->

### 一次 `torch.ops.myops.scale(t, 2.0)`：GIL 与两个计数

![一次 torch.ops.myops.scale(t, 2.0) 的 13 步：GIL 在 M、W 之间交接，t 的 C++ 计数 1→2→1、Python 计数 n→n+1→n，stack 先装 t 和 2.0 再装 y，y 的 C++ 计数 1→2→1、Python 计数 1→2→1](/img/in-post/cpp-python-binding-part-1-refcount-gil-and-pybind11-op-trip-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cpp-python-binding-part-1-refcount-gil-and-pybind11.html 第八章，原文里这张图可以逐步播放。PyTorch v2.14.0。转换 1：`py::cast` 里 `value = THPVariable_Unpack(obj)` 拷贝，t 的 C++ 计数 1 → 2，1 → 2 钩子 `Py_INCREF`（n → n+1）；转换 2 移进 `IValue`，stack = {t, 2.0}；`gil_scoped_release` 放 GIL，另一个线程 W 跑字节码；kernel 返回 y（C++ 1，无 Python 对象）；boxed 适配先 drop 输入：2 → 1 钩子里 `gil_scoped_acquire` 从 W 手里临时拿回 GIL 做 `Py_DECREF(t)`；再把 y 压栈；`PyEval_RestoreThread` 拿回 GIL；`THPVariable_Wrap(const&)`：`tp_alloc`（Python 1）、拷贝进 `cdata`（C++ 2）、`get_or_init` 先 `Py_INCREF`（2）再置 `kHasPyObject`；局部 tensor 析构 → C++ 1、Python 1。右值重载 `THPVariable_Wrap(TensorBase&&)` 省掉这一对 INCREF / DECREF。
</aside>

---

## 08 · 工具链：不靠推理，靠矩阵

**测试过了 ≠ 没有内存错误——ASan/UBSan/TSan 必跑**

| 工具 | 代价 |
|---|---|
| `-O0` vs `-O2` | 慢 3–10 倍；`-g` 不影响速度 |
| ASan | 约 2× 时间 |
| TSan | 5–15×；与 ASan 互斥 |
| `detect_leaks=0` | 跑 PyTorch 时必开（解释器退出的假阳性） |
| CI 矩阵 | GCC ≥ 9.3、CUDA ≥ 12.0、C++17；`intrusive_ptr_test.cpp` 325 个测试 |

<aside class="notes" markdown="1">
原文 /cpp-toolchain-part-1-build.html、/cpp-toolchain-part-2-debugging-and-sanitizers.html、/cpp-toolchain-part-3-tests-and-static-analysis.html。
结论原文：一个 C++ 改动的八步清单：clangd → clang-format → Debug 构建 → gtest / pytest → clang-tidy → **ASan + UBSan** → **TSan** → CI 矩阵；未定义行为默认什么都不发生、数据悄悄错——**测试过了不等于没有内存错误**。
补充要点：三张栈：Python 栈、C++ 栈、CUDA 栈——`gdb` + `py-bt` 拼起来看；CI 里先跑「故意崩」自检确认 ASan 生效
</aside>

---

## 贯穿线：前移到编译期 / 链接期的七个决定

| 决定 | Java（运行时） | C++（编译 / 链接期） | 篇 |
|---|---|---|---|
| 符号在哪 | ClassLoader 运行时找 | 链接器 + `ld.so`，三个阶段三种错误 | 01 |
| 对象活多久 | GC | 引用计数 + RAII，析构时刻确定 | 02 |
| 类型是什么 | 泛型擦除，一份字节码 | 模板实例化，N 份机器码 | 03 |
| 调哪个实现 | 虚调用 | 函数指针 + 适配器，数组下标 | 04 |
| 怎么被发现 | 反射 / 注解扫描 | 静态对象构造函数 + `.init_array` | 05 |
| 线程状态怎么传 | `ThreadLocal` + 继承 | `thread_local` 不继承，显式传播 | 06 |
| 编成什么 | 一份 jar | 每个编译器 / ABI / CUDA 一份 wheel | 07 · 08 |

---

## 常见误区（一）

- 「找不到符号是运行时异常」——三类「找不到」都在业务代码运行之前
- 「`-ltorch_cpu` 依赖了 c10 就不用写 `-lc10`」——默认不通过依赖的依赖满足引用
- 「`Tensor y = x;` 是起别名不花钱」——8 字节句柄拷贝 + 两次原子操作
- 「`const Tensor&` 保证不改数据」——`const` 是浅的
- 「`AT_DISPATCH` 的 lambda 只编一份」——每个 case 一份机器码
- 「Dispatcher 是 Map + 虚调用」——手工类型擦除，一次数组下标
{: .fragments}

---

## 常见误区（二）

- 「编译链接没报错就一定注册上了」——静态库里未引用的 .o 被丢弃
- 「主线程 `no_grad` 里启动的线程也在 `no_grad` 下」——`thread_local` 不继承
- 「放掉 GIL 后不能用参数里的 Tensor」——GIL 保护解释器状态不是 C++ 内存
- 「2.10 上要传 `-D_GLIBCXX_USE_CXX11_ABI=1`」——开关已删，传 `=0` 反而出错
- 「测试过了就没有内存错误」——ASan 跑一遍
{: .fragments}

---

## 八个出口

| 篇 | 一个判据 / 一个数 |
|---|---|
| 01 | `not declared` / `undefined reference` / `undefined symbol` 三阶段；RPATH → LD_LIBRARY_PATH → RUNPATH |
| 02 | `Tensor` 8 字节；`y = x` / view / clone 三种关系；del 后四步排查 |
| 03 | `FLOATING_TYPES` 2 份、`ALL_TYPES_AND_COMPLEX_AND4` 13 份；`data_ptr<T>()` 显式 |
| 04 | 函数指针 8 / `function_ref` 16 / `std::function` 32；`IValue` 16 |
| 05 | `.init_array`；`native_functions.yaml` 2,666 条；`nm -C` |
| 06 | 计数 relaxed 增、acq_rel 减；`GRAIN_SIZE` 32768；`ThreadLocalStateGuard` |
| 07 | 输入 3 次 / 输出 2 次转换零拷贝；GIL 跑 kernel 时释放 |
| 08 | ASan 2×、TSan 5–15×；`detect_leaks=0` |

---

## 下一步

- **往上**：《PyTorch 深度实践》的《Dispatcher 与算子系统》《扩展 PyTorch（上）》——使用侧；《Python 在 AI-Infra》——边界的另一端
- **往下**：《GPU Kernel 工程》——kernel 本身；《ML 编译器》——生成 C++ / Triton 的那一层
- **实践**：《参与 AI-Infra 开源》——工具链三篇的内容在真实 PR 里怎么用
- 原文总纲：`/cpp-for-ai-infra.html`；通关自测在系列总结
