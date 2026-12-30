---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（09）：宏与静态注册（上）——预处理器、条件编译与 TORCH_CHECK"
subtitle: "Macros and Static Registration, Part 1: The Preprocessor, Conditional Compilation and TORCH_CHECK"
tags: [C++, AI, AI-Infra]
catalog: true
date: 2026-02-14 12:00:00
updated: 2026-12-30
---

打开任何一个 PyTorch 的 kernel，开头多半是几行 `TORCH_CHECK`：

```cpp title="一段典型的参数检查"
TORCH_CHECK(self.dim() == 1, "expected 1-D, got ", self.dim());
```

它看上去是一次函数调用，后面跟着任意多个参数。但 PyTorch 源码里搜不到一个叫 `TORCH_CHECK` 的函数，它是宏。宏写起来不像 C++：

```cpp title="c10/util/Exception.h 的 TORCH_CHECK"
#define TORCH_CHECK(cond, ...)                     \
  if (C10_UNLIKELY_OR_CONST(!(cond))) {            \
    ::c10::detail::torchCheckFail(                 \
        __func__,                                  \
        __FILE__,                                  \
        static_cast<uint32_t>(__LINE__),           \
        TORCH_CHECK_MSG(cond, "", ##__VA_ARGS__)); \
  }
```

这几行里至少有三处要解释：

- `##__VA_ARGS__`、`__LINE__` 是什么？宏展开之后到底变成了什么代码？[^q0]
- 既然能写函数，为什么要用宏？[^q1]
- `#ifdef __CUDACC__` 两边的代码，编译器到底看到哪一边？[^q2]

本文要回答的核心问题是：

> **一个宏展开后到底是什么？`TORCH_CHECK` 为什么必须是宏？[^q3]**

## 一、总览

### 1. 两篇的主线与分工

宏与静态注册分上下两篇，合起来回答一个问题：**源码里的一行宏，最后变成了什么代码，又在什么时候运行？**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：宏与静态注册两篇的主线：先看宏变成什么代码，再看没有人调用的代码什么时候运行
flowchart TB
    subgraph UP["上篇：宏变成什么代码？先会看展开结果，再看它替你写了什么"]
        direction TB
        A1["<b>编译之前的文本替换</b><br/>• 只替换文本，不懂类型<br/>• 用 -E 看展开结果"]
        A2["<b>展开后在原地运行</b><br/>• X-macro：一张表，展开多次<br/>• 条件编译：同一份文件编出几种结果<br/>• TORCH_CHECK：一个 if，失败时抛异常"]
        A1 -- "会看了，用来干什么" --> A2
    end
    subgraph DOWN["下篇：没有人调用的代码什么时候运行？库加载时，由构造函数运行"]
        direction TB
        B1["<b>展开成一个全局变量</b><br/>• TORCH_LIBRARY 展开成什么<br/>• 从 import 到 torch.ops 能找到"]
        B2["<b>两种失效</b><br/>• 目标文件被链接器丢掉<br/>• 初始化的先后没有保证"]
        B3["<b>批量生成</b><br/>• 两千多个算子写在 yaml 里<br/>• 注册代码由 torchgen 生成"]
        B1 -- "没有人引用它会怎样" --> B2
        B2 -- "算子很多时怎么办" --> B3
    end
    A2 -- "TORCH_LIBRARY 写在所有函数外面，没有人调用" --> B1
    classDef up fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef down fill:#fde7c8,stroke:#c98a00,color:#222
    class A1,A2 up
    class B1,B2,B3 down
```

| 篇 | 回答的问题 | 读完能做的事 |
|---|---|---|
| 上篇（本文） | 宏展开后是什么？`TORCH_CHECK` 为什么必须是宏？ | 看懂一个陌生的宏；弄清自己读的是哪个条件编译分支 |
| [下篇](/cpp-macros-part-2-static-registration-and-codegen.html) | `TORCH_LIBRARY` 没有人调用，为什么会执行？ | 登记自己的算子；算子找不到时，知道按什么顺序查 |

Table: 宏与静态注册两篇的分工

### 2. 本篇主线

宏就是文本替换，在编译之前完成。PyTorch 用它做三件函数和模板做不到的事：把一张表展开成好几段代码，按平台留下或去掉一段代码，在报错时拿到出错的那一行。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：本篇主线：先学会看宏的展开结果，再看它的三种用途，最后读懂 TORCH_CHECK 抛出的异常
flowchart TB
    C2["<b>预处理器（第二章）</b><br/>• 用 -E 看展开结果<br/>• #、## 和两层宏<br/>• 宏的报错怎么读"]
    subgraph USE["宏替你写代码：生成重复的、挑选要编译的、带上出错位置（第三至五章）"]
        direction TB
        C3["<b>一张表，展开多次（第三章）</b><br/>• X-macro：表只写一次<br/>• 枚举、字符串、大小保持一致"]
        C4["<b>条件编译（第四章）</b><br/>• 同一份头文件给 CPU 和 GPU 用<br/>• 同一个文件按指令集编几遍<br/>• Vectorized：一条指令算一组数"]
        C5["<b>TORCH_CHECK（第五章）</b><br/>• 函数做不到：拿到条件原文和行号<br/>• 消息只在失败时才拼<br/>• 几个变体怎么选"]
    end
    C6["<b>异常：c10::Error（第六章）</b><br/>• 抛出去之后谁接住<br/>• 哪里不能抛"]
    C7["<b>mini-c10 的 MINI_CHECK（第七章）</b><br/>• 写出 MINI_CHECK 和 dtype 表"]
    C2 -- "会看了，用来干什么" --> C3
    C3 --> C4
    C4 --> C5
    C5 -- "检查失败，抛出异常" --> C6
    C6 -- "自己写一遍" --> C7
    classDef base fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef key fill:#fde7c8,stroke:#c98a00,color:#222
    class C2,C3,C4,C6,C7 base
    class C5 key
```

**说明**：

- **预处理器**：看不懂一个宏时，让编译器把展开结果打印出来（[第二章](#二预处理器编译之前的文本替换)）。
- **一张表，展开多次**：`ScalarType` 的枚举、名字、字节数都来自同一张表（[第三章](#三一张表展开多次x-macro)）。
- **条件编译**：读源码时，先弄清自己看的是哪个分支（[第四章](#四条件编译)）。
- **`TORCH_CHECK`**：回答核心问题（[第五章](#五torch_check)）。
- **异常**：检查失败之后，怎样变成 Python 里的 `RuntimeError`（[第六章](#六c10error-与异常)）。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 两篇的主线与分工<br/>本篇主线与章节安排 |
| 二 | 预处理器 | 看展开结果<br/>参数要加括号<br/>`#`、`##`、为什么要写两层<br/>宏的报错怎么读 |
| 三 | X-macro | 一张表展开三次 |
| 四 | 条件编译 | `C10_HOST_DEVICE`<br/>按指令集编多遍 |
| 五 | `TORCH_CHECK` | 用函数写会怎样<br/>逐行读定义<br/>几个变体 |
| 六 | `c10::Error` 与异常 | 接住异常<br/>析构函数里不能抛 |
| 七 | mini-c10 | `MINI_CHECK` 与 dtype 表 |
| 八 | 本文小结 | 核心问题的答案、配套代码 |
| 九 | 自测 | 六道题 |

Table: 本文的章节安排

## 二、预处理器：编译之前的文本替换

### 1. 看展开结果

[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)讲过，编译的第一步是预处理：处理所有以 `#` 开头的行，再把宏替换掉。它不认识类型，也不认识作用域，只认识文字。

```cpp title="ex01_square.cpp"
#include <cstdio>
#define SQ_BAD(x) x * x
#define SQ(x) ((x) * (x))
int main() {
  std::printf("%d %d\n", SQ_BAD(1 + 2), SQ(1 + 2));
}
```

```text title="输出"
5 9
```

第一个数为什么是 5？加上 `-E`，编译器做完预处理就停下，把结果打印出来：

```bash title="只做预处理，看 main 变成了什么"
c++ -std=c++20 -E -P ex01_square.cpp | tail -3
```

```cpp title="展开结果"
int main() {
  std::printf("%d %d\n", 1 + 2 * 1 + 2, ((1 + 2) * (1 + 2)));
}
```

`x` 被原样换成了 `1 + 2`，没有先算出 3。乘法优先，`1 + 2 * 1 + 2` 就是 5。

所以宏的每个参数都要加括号，整体再加一层。以后看到 `!(cond)`、`((x) * (x))` 这样的写法，就是这个原因。

**看不懂一个宏，就用 `-E` 看它展开成什么。** 这一招对任何宏都有效。

> [!NOTE] Java 经验参照：没有对应的东西
> Java 没有预处理器，源文件里写的就是编译器看到的。Java 用 `static final int` 定义常量，现代 C++ 也应该用 `constexpr`，不用 `#define`。宏只留给后面几章那些函数和模板做不到的事。

### 2. `#`：变成字符串；`##`：拼成一个名字

```cpp title="ex02_stringize.cpp"
#include <cstdio>
#define STR1(x) #x
#define STR2(x) STR1(x)
#define JOIN1(a, b) a##b
#define JOIN2(a, b) JOIN1(a, b)

int main() {
  // !ref str
  std::printf("%s\n", STR1(1 + 2));
  // !ref line
  std::printf("%s %s\n", STR1(__LINE__), STR2(__LINE__));
  // !ref join
  int JOIN1(count_, a) = 7;
  // !ref join2
  int JOIN2(line_, __LINE__) = 8;
  std::printf("%d %d\n", count_a, line_11);
}
```

```text title="输出"
1 + 2
__LINE__ 9
7 8
```

- [`#x`](#str)：把参数的文字变成字符串，得到 `"1 + 2"`，不是 `"3"`。
- [`a##b`](#join)：把两段文字拼成一个名字，`count_` 和 `a` 拼成变量 `count_a`。
- `__LINE__`：预先定义好的宏，展开成当前行号。类似的还有 `__FILE__`（文件名）和 `__COUNTER__`（每用一次加一）。`__func__`（当前函数名）用法一样，但它是一个变量，不是宏。

### 3. 为什么要写两层

[同一行里](#line) `STR1(__LINE__)` 得到 `"__LINE__"`，`STR2(__LINE__)` 才得到 `"9"`。规则只有一条：**参数代入之前会先展开，除非它紧挨着 `#` 或 `##`。**

![STR1 直接把 __LINE__ 变成字符串，STR2 先展开成 9 再变成字符串](/img/in-post/cpp-macros-part-1-preprocessor-and-torch-check-two-levels.svg)

`STR2` 的作用就是多垫一层：它的 `x` 旁边没有 `#`，于是先展开成 `9`，再交给 `STR1`。拼名字也一样，[`JOIN2`](#join2) 才能拼出 `line_11`。

PyTorch 里成对出现的宏都是这个原因：

```cpp title="torch/headeronly/macros/Macros.h（节选）"
#define C10_CONCATENATE_IMPL(s1, s2) s1##s2
#define C10_CONCATENATE(s1, s2) C10_CONCATENATE_IMPL(s1, s2)

#define C10_STRINGIZE_IMPL(x) #x
#define C10_STRINGIZE(x) C10_STRINGIZE_IMPL(x)
```

`__COUNTER__` 加上两层拼接，能造出不重名的变量。没有它，下面两行会定义两个同名的变量：

```cpp title="ex03_redefinition_err.cpp（节选）"
#define REGISTER(name) static const Reg r(name);
REGISTER("add")
REGISTER("mul")
```

```text title="clang++ 的报错（节选）"
ex03_redefinition_err.cpp:4:1: error: redefinition of 'r'
REGISTER("mul")
^
ex03_redefinition_err.cpp:2:41: note: expanded from macro 'REGISTER'
#define REGISTER(name) static const Reg r(name);
                                        ^
```

```cpp title="ex04_counter.cpp（节选）：改成带编号的名字"
#define REGISTER(name) static const Reg JOIN2(r_, __COUNTER__)(name);
REGISTER("add")                                  // 变量名 r_0
REGISTER("mul")                                  // 变量名 r_1
```

这几行正是下篇 `TORCH_LIBRARY_IMPL` 的骨架。

### 4. 宏的报错怎么读

上面的报错有两段：第一段指着使用宏的那一行，`expanded from macro` 指着宏的定义。先看第一段，错误多半在你传的参数里。

还有一种常见的，是参数个数不对：

```text title="把两个参数的 ADD 写成 ADD(1) 的报错（节选）"
error: too few arguments provided to function-like macro invocation
note: macro 'ADD' defined here
```

逗号会让人意外：宏不认识尖括号，`MACRO(std::map<int, int>)` 会被看成两个参数，`std::map<int` 和 `int>`。遇到时在外面加一层圆括号，或者先用 `using` 起个别名。

> [!NOTE] 任意多个参数
> 参数表里写 `...`，就能接收任意多个参数，在替换文本里用 `__VA_ARGS__` 代表它们。一个参数都没传时，前面的逗号会多出来，写成 `, ##__VA_ARGS__` 可以把它吃掉，这是各家编译器都支持的扩展。C++20 的标准写法是 `__VA_OPT__(,) __VA_ARGS__`。

## 三、一张表展开多次：X-macro

有一类重复，模板消除不了：枚举的每个值，都要有对应的字符串、对应的 C++ 类型。手写几份，加一种类型就要改几处，漏一处就出错。

做法是把表写成一个宏，它的参数是**另一个宏**，对每一行调用一次：

```cpp title="ex05_xmacro.cpp"
#include <cstdint>
#include <cstdio>

#define FORALL_TYPES(_) \
  _(float, Float)       \
  _(double, Double)     \
  _(int64_t, Long)

// !ref enum +1
#define DEFINE_ENUM(ctype, name) name,
enum class DType { FORALL_TYPES(DEFINE_ENUM) };

// !ref case
#define CASE(ctype, name) case DType::name: return #name;
const char* to_string(DType t) {
  switch (t) { FORALL_TYPES(CASE) }
  return "?";
}

#define PRINT_SIZE(ctype, name) std::printf("%s %zu\n", to_string(DType::name), sizeof(ctype));
int main() { FORALL_TYPES(PRINT_SIZE) }
```

```text title="输出"
Float 4
Double 8
Long 8
```

![一张三行的表，用三个不同的宏展开成枚举、case 和打印语句](/img/in-post/cpp-macros-part-1-preprocessor-and-torch-check-xmacro.svg)

`FORALL_TYPES(_)` 里的下划线只是参数名，代表「对每一行做什么」。传 [`DEFINE_ENUM`](#enum) 就得到枚举，传 [`CASE`](#case) 就得到 `switch` 的各个分支。以后加一种类型，只改表里一行。

这种写法叫 **X-macro**。PyTorch 的 `ScalarType` 就是这样定义的：

```cpp title="torch/headeronly/core/ScalarType.h（节选）"
#define AT_FORALL_SCALAR_TYPES(_) \
  _(uint8_t, Byte)                \
  _(int8_t, Char)                 \
  _(int16_t, Short)               \
  _(int, Int)                     \
  _(int64_t, Long)                \
  _(float, Float)                 \
  _(double, Double)
```

真正的枚举用的是一张更长的表，还包括复数、量化等类型，写法相同。

看到 `AT_FORALL_…`、`TORCH_FORALL_TAGS` 这样的名字，就知道它是一张表。搜不到某个 `case` 写在哪里时，找到表就找到了源头。

> [!NOTE] Java 经验参照：`enum` 自带的方法
> Java 的 `enum` 有 `name()` 和 `values()`，枚举和字符串之间不用写任何代码。C++20 的枚举没有这些，X-macro 就是用来补上的。

## 四、条件编译

### 1. 不满足条件的代码，编译器看不到

`#if`、`#ifdef` 在预处理时就决定留下哪一段。没留下的那段连语法都不检查，因为它已经不在文件里了。

读源码时因此多了一件事：先弄清现在看的是哪个分支。这由编译选项和平台决定，光看代码看不出来。常见的条件有：

| 条件 | 成立时表示 |
|---|---|
| `_WIN32`、`__APPLE__`、`__linux__` | 目标是哪种操作系统 |
| `__clang__`、`__GNUC__`、`_MSC_VER` | 用的是哪种编译器。Clang 也会定义 `__GNUC__` |
| `__CUDACC__` | 正在用 nvcc 编译 |
| `__CUDA_ARCH__` | 正在编译给 GPU 运行的代码，值是架构编号，比如 `800` 是 A100 |
| `NDEBUG` | 发布版，`assert` 和仅供调试的断言被去掉 |
| `C10_MOBILE`、`STRIP_ERROR_MESSAGES` | 手机上的构建。读服务器端代码时可以跳过 |

Table: PyTorch 源码里常见的编译条件

除了编译器自带的，构建脚本也能传：`-DNAME=值` 等于在每个文件开头写一行 `#define NAME 值`。

### 2. 同一份头文件，CPU 和 GPU 都能用

`c10::Half`、`c10::complex` 这些类型，在 CPU 和 GPU 的代码里都要用。nvcc 要求能在 GPU 上运行的函数标上 `__device__`，而普通的 `g++` 不认识这个词。宏解决了这个矛盾：

```cpp title="torch/headeronly/macros/Macros.h（裁短）"
#if defined(__CUDACC__) || defined(__HIPCC__)
#define C10_HOST_DEVICE __host__ __device__
// ...
#else
#define C10_HOST_DEVICE
// ...
#endif
```

用 nvcc 编译时，`C10_HOST_DEVICE` 是 `__host__ __device__`；用 `g++` 编译时，它是空的。同一个头文件两边都能编。

nvcc 会把一个 `.cu` 文件编至少两遍：一遍给 CPU，一遍给 GPU。`__CUDACC__` 两遍都成立，`__CUDA_ARCH__` 只在给 GPU 的那遍成立。

`__CUDA_ARCH__` 的值还能用来按 GPU 的架构选代码。vLLM 里是这样写的：

```cpp title="vLLM csrc/mnnvl_lamport.cuh（裁短）"
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000))
  // ... Blackwell 及以后
#elif (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700))
  // ... Volta 及以后
#else
  // ...
#endif
```

前面的 `defined(…)` 是必要的提醒：没有定义过的名字，在 `#if` 里按 0 算，不会报错。宏名拼错一个字母，编译照样通过，只是悄悄走到了 `#else`。

头文件里还有一类宏，展开后是给编译器的提示，不影响程序做什么。读代码时可以跳过：

| 宏 | 提示的内容 |
|---|---|
| `C10_ALWAYS_INLINE` | 尽量内联这个函数 |
| `C10_NOINLINE` | 不要内联这个函数 |
| `C10_LIKELY(x)`、`C10_UNLIKELY(x)` | 这个条件多半成立、多半不成立 |
| `C10_UNUSED` | 这个变量可能用不到，不要警告 |
| `C10_USED` | 看着没人用也要留在 `.o` 里 |

Table: 只给编译器提示的宏

### 3. 同一个 `.cpp`，按指令集编几遍

CPU 有新有旧，新的支持 AVX2，一次能算 8 个 `float`；用了 AVX2 指令的程序到旧 CPU 上会直接崩溃。PyTorch 要一个安装包到处能用，做法是同一个文件编几遍，运行时再选：

```cpp title="capability/sum.cpp"
// 同一个文件编两遍，-DCAPABILITY=... 不同，函数落进不同的命名空间
#include "sum.h"
namespace CAPABILITY {
float sum(const float* p, int n) {
#if defined(__AVX2__)
  const int width = 8;                 // 一次算 8 个 float
#else
  const int width = 1;
#endif
  float lanes[8] = {};
  int i = 0;
  for (; i + width <= n; i += width)
    for (int j = 0; j < width; ++j) lanes[j] += p[i + j];
  float s = 0;
  for (float x : lanes) s += x;
  for (; i < n; ++i) s += p[i];
  return s;
}
// ... width() 返回 8 或 1
}  // namespace CAPABILITY
```

```bash title="编两遍，再链接到一起"
c++ -std=c++20 -O2 -march=x86-64        -DCAPABILITY=DEFAULT -c sum.cpp -o sum.DEFAULT.o
c++ -std=c++20 -O2 -march=x86-64 -mavx2 -DCAPABILITY=AVX2    -c sum.cpp -o sum.AVX2.o
c++ -std=c++20 main.cpp sum.DEFAULT.o sum.AVX2.o -o capability
```

`-mavx2` 允许编译器使用 AVX2 指令，同时定义好 `__AVX2__`。`CAPABILITY` 被换成 `DEFAULT` 或 `AVX2`，两遍产生的函数名字不同，能链接到一起：

![同一个 sum.cpp 用两组选项各编一遍，得到 DEFAULT::sum 和 AVX2::sum，运行时按 CPU 选择](/img/in-post/cpp-macros-part-1-preprocessor-and-torch-check-two-builds.svg)

```text title="在支持 AVX2 的机器上运行"
DEFAULT width=1 sum=55
AVX2    width=8 sum=55
```

PyTorch 的 `aten/src/ATen/native/cpu/` 目录下所有文件都这样编译，x86 上最多编三遍：`DEFAULT`、`AVX2`、`AVX512`。宏名叫 `CPU_CAPABILITY`，由 `cmake/Codegen.cmake` 传入。[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)里提到的 `Vectorized<T>`，就在这样的命名空间里，三遍编译各有各的宽度。

每遍编出来的函数，由文件末尾的 `REGISTER_DISPATCH` 存进对应的位置：

```cpp title="aten/src/ATen/native/cpu/BinaryOpsKernel.cpp（节选）"
REGISTER_DISPATCH(mul_stub, &mul_kernel)
```

调用 `mul_stub(…)` 时，PyTorch 看一次 CPU 支持什么，选一个版本调用。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：同一份 kernel 源文件按指令集编译三份，运行时由 DispatchStub 选一份
flowchart TB
    Src["<b>native/cpu/BinaryOpsKernel.cpp</b><br/>源码里只写 Vectorized&lt;scalar_t&gt;"]
    Src --> CD["<b>BinaryOpsKernel.cpp.DEFAULT.cpp</b><br/>• -DCPU_CAPABILITY=DEFAULT<br/>• at::vec::DEFAULT::Vectorized"]
    Src --> CA2["<b>BinaryOpsKernel.cpp.AVX2.cpp</b><br/>• -DCPU_CAPABILITY=AVX2 -mavx2 -mfma<br/>• at::vec::AVX2::Vectorized"]
    Src --> CA5["<b>BinaryOpsKernel.cpp.AVX512.cpp</b><br/>• -DCPU_CAPABILITY=AVX512 -mavx512f<br/>• at::vec::AVX512::Vectorized"]
    CD -->|"REGISTER_DISPATCH"| Stub
    CA2 -->|"REGISTER_DISPATCH"| Stub
    CA5 -->|"REGISTER_DISPATCH"| Stub
    Stub["<b>mul_stub</b><br/>DispatchStub：每种指令集一个函数指针"]
    Stub --> Pick{"首次调用<br/>get_cpu_capability()"}
    Pick -->|"支持 AVX512 且该位置非空"| R5["调 AVX512 那份"]
    Pick -->|"支持 AVX2"| R2["调 AVX2 那份"]
    Pick -->|"都不支持"| RD["调 DEFAULT 那份"]
```

选中的指针会缓存下来，之后的调用不再检测。

`mul_stub` 不只有 CPU 的版本。同一个宏写在 `.cu` 文件里，nvcc 编译时会展开成另一个版本，登记的是 CUDA 的 kernel：

```cpp title="aten/src/ATen/native/cuda/BinaryMulKernel.cu（节选）"
REGISTER_DISPATCH(mul_stub, &mul_kernel_cuda)
```

所以 `mul_stub(device_type(), …)` 的第一个参数是设备：先按设备选，是 CPU 再按指令集选。找一个 stub 的 GPU 实现，就到 `aten/src/ATen/native/cuda/` 下搜 `REGISTER_DISPATCH(mul_stub`。

> [!NOTE] AVX512 那一遍默认不登记
> 编 `AVX512` 时，`REGISTER_DISPATCH` 登记的是空指针，这个 kernel 仍使用 `AVX2` 的版本。确实想用 AVX512 的 kernel，要改写成 `ALSO_REGISTER_AVX512_DISPATCH`。所以看到文件编了三遍，不能就认定它有 AVX512 版本。

> [!NOTE] Java 经验参照：谁来适配 CPU
> Java 的字节码只有一份，JIT 在运行时看到 CPU 支持 AVX2，就生成 AVX2 的机器码。C++ 是提前编译好的，只能把各个版本都准备好，带着一起发布。

### 4. `Vectorized<T>`：一条指令算一组数

一条指令同时算多个数，叫 **SIMD**。AVX2 的寄存器有 256 位，放得下 8 个 `float`。直接用它要写 `_mm256_add_ps` 这样的函数，每种 CPU 各有一套名字。PyTorch 用 `at::vec::Vectorized<T>` 把它们包成同一个类型，kernel 里只写 `a + b`。

AVX2 那一遍编译时，`Vectorized<float>` 是一个全特化，里面就是一个寄存器：

```cpp title="aten/src/ATen/cpu/vec/vec256/vec256_float.h（裁短）"
template <>
class Vectorized<float> {
 private:
  __m256 values;                       // 8 个 float
 public:
  static constexpr size_type size() { return 8; }
  Vectorized(float val) { values = _mm256_set1_ps(val); }      // 8 个位置都填 val
  // ... loadu：从内存读 8 个；store：写回内存
};

template <>
Vectorized<float> inline operator+(const Vectorized<float>& a, const Vectorized<float>& b) {
  return _mm256_add_ps(a, b);          // 一条指令，加 8 对
}
```

没有特化的类型和 `DEFAULT` 那一遍，用的是 `vec_base.h` 里的通用版本：一个数组，加一个逐个元素算的循环。写法一样，只是慢。

写 kernel 时要给两个 lambda，一个说明一个数怎么算，一个说明一组数怎么算：

```cpp title="aten/src/ATen/native/cpu/BinaryOpsKernel.cpp：add_clamp_kernel（裁短）"
    cpu_kernel_vec(
        iter,
        [=](scalar_t a, scalar_t b) -> scalar_t {
          return std::min(max_scalar,
                          std::max(min_scalar, static_cast<scalar_t>(a + alpha * b)));
        },
        [=](Vectorized<scalar_t> a, Vectorized<scalar_t> b) {
          auto add_clamp_res = vec::fmadd(b, alpha_vec, a);              // b * alpha + a
          add_clamp_res = vec::clamp_min(add_clamp_res, min_vec);
          add_clamp_res = vec::clamp_max(add_clamp_res, max_vec);
          return add_clamp_res;
        });
```

假设有 20 个 `float`，AVX2 下向量版跑 2 次，算完 16 个，剩下 4 个不够一组，由标量版逐个算。怎样切块、怎样分给多个线程，都由 `cpu_kernel_vec` 负责，多线程的部分在[《并发（下）》](/cpp-concurrency-part-2-mutex-atomics-and-memory-order.html)里讲。

## 五、`TORCH_CHECK`

### 1. 先用函数写一遍

检查参数，最自然的是写一个函数：

```cpp title="ex07_function_check.cpp（节选）"
int calls = 0;
std::string describe() { ++calls; return "expensive"; }

void check(bool cond, const std::string& msg) {  // 函数：进来之前参数已经算好了
  if (!cond) throw std::runtime_error(msg + " at line " + std::to_string(__LINE__));
}

int main() {
  check(1 > 0, describe());                      // 检查通过
  std::printf("calls=%d\n", calls);
  try { check(1 > 2, describe()); } catch (const std::exception& e) { std::printf("%s\n", e.what()); }
}
```

```text title="输出"
calls=1
expensive at line 9
```

有三个问题：

1. **检查通过了，消息还是拼了一遍。** `calls=1` 说明 `describe()` 运行过。函数的参数总是先算好再传进去。
2. **行号不对。** 第 9 行是 `check` 函数里面的 `throw`，不是出错的调用处。
3. **不知道条件是什么。** 函数只收到一个 `false`，看不到 `1 > 2`。

### 2. 改成宏

```cpp title="ex06_check.cpp（节选，str 把所有参数拼成一个字符串）"
#define CHECK(cond, ...)                                                        \
  if (!(cond)) {                                                                \
    throw std::runtime_error(str("check failed: " #cond " at line ", __LINE__,  \
                                 ": ", __VA_ARGS__));                           \
  }

int calls = 0;
int count() { return ++calls; }

void f(int x) {
  CHECK(x > 0, "got ", x, ", count ", count());
}

int main() {
  f(1);
  std::printf("f(1) ok, calls=%d\n", calls);
  try { f(-3); } catch (const std::exception& e) { std::printf("%s\n", e.what()); }
}
```

```text title="输出"
f(1) ok, calls=0
check failed: x > 0 at line 23: got -3, count 1
```

三个问题都没了。用 `-E` 看 `f` 展开成什么，原因一目了然：

```cpp title="f 的展开结果"
void f(int x) {
  if (!(x > 0)) { throw std::runtime_error(str("check failed: " "x > 0" " at line ", 23, ": ", "got ", x, ", count ", count())); };
}
```

- 拼消息的代码在花括号里面，条件不成立才会走到，所以第一次 `calls=0`。
- `__LINE__` 在 `f` 里展开，是 `f` 的行号 23。
- `#cond` 把条件的原文变成了 `"x > 0"`。相邻的两个字符串会自动连起来。

![函数先算参数再检查，宏先检查，失败时才算参数](/img/in-post/cpp-macros-part-1-preprocessor-and-torch-check-lazy.svg)

这就是 `TORCH_CHECK` 必须是宏的原因。kernel 里的检查几乎总是通过的，消息里却常常要打印形状，每次都拼就太浪费了。

### 3. 逐行读 `TORCH_CHECK`

回到开头的定义，现在只剩几个名字没见过：

```cpp title="c10/util/Exception.h 的 TORCH_CHECK"
#define TORCH_CHECK(cond, ...)                     \
  if (C10_UNLIKELY_OR_CONST(!(cond))) {            \
    ::c10::detail::torchCheckFail(                 \
        __func__,                                  \
        __FILE__,                                  \
        static_cast<uint32_t>(__LINE__),           \
        TORCH_CHECK_MSG(cond, "", ##__VA_ARGS__)); \
  }
```

- `C10_UNLIKELY_OR_CONST`：告诉编译器这个条件几乎不会成立，把里面的代码放远一些，正常路径更紧凑。不影响结果。
- `TORCH_CHECK_MSG`：没写消息，就用默认的 `Expected x > 0 to be true, but got false. …`；写了，就把后面的参数用 `<<` 拼起来。所以 `Tensor` 的形状、`Device` 都可以直接传。
- `torchCheckFail`：真正 `throw` 的地方，是 `libc10.so` 里的一个普通函数。`TORCH_CHECK` 有成千上万处，每处只留一次函数调用，二进制就小很多，常用的小函数也更容易被内联。它的声明前面有 `[[noreturn]]`，意思是这个函数不会返回，编译器就不用为它后面的情况生成代码，也不会误报「有的分支没有返回值」。

一次 `TORCH_CHECK` 只有两条路：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一次 TORCH_CHECK 的两条运行路径
flowchart TB
    S["TORCH_CHECK(x &gt; 0, #quot;x = #quot;, x)"] --> Q{"C10_UNLIKELY_OR_CONST(!(x &gt; 0))"}
    Q -->|"假：检查通过（热路径）"| OK["继续执行下一条语句，消息参数没有求值"]
    Q -->|"真：检查失败（冷路径）"| M["<b>TORCH_CHECK_MSG → torchCheckMsgImpl</b><br/>• 没有消息：返回默认字面量<br/>• 单个字面量：原样返回<br/>• 其他：c10::str 拼成 std::string"]
    M --> F["<b>torchCheckFail（定义在 libc10.so）</b><br/>• 收到 __func__、__FILE__、__LINE__ 和消息<br/>• 声明为 noreturn"]
    F --> T["throw c10::Error(#123;func, file, line#125;, msg)"]
    T --> P["<b>Python 侧的 RuntimeError</b><br/>• 默认只有消息<br/>• TORCH_SHOW_CPP_STACKTRACES=1 时加上<br/>Exception raised from 函数名 at 文件:行号"]
```

> [!NOTE] 默认看不到 C++ 的文件和行号
> 宏收集的函数名、文件和行号，默认不会出现在 Python 的报错里，只有一行 `RuntimeError: expected 1-D, got 2`。设置环境变量 `TORCH_SHOW_CPP_STACKTRACES=1` 再运行，才会显示 `Exception raised from … at …` 和 C++ 的调用栈。排查 kernel 里的报错时先设上它。

### 4. 几个变体

| 宏 | 什么时候用 | Python 里看到的 |
|---|---|---|
| `TORCH_CHECK` | 用户传错了参数 | `RuntimeError` |
| `TORCH_CHECK_INDEX`、`TORCH_CHECK_VALUE`、`TORCH_CHECK_TYPE` | 同上，想要更具体的类型 | `IndexError`、`ValueError`、`TypeError` |
| `TORCH_CHECK_NOT_IMPLEMENTED` | 还不支持 | `NotImplementedError` |
| `TORCH_CHECK_EQ(a, b)` 等 | 比较两个值，消息里自动带上它们 | `RuntimeError` |
| `TORCH_INTERNAL_ASSERT` | PyTorch 自己的错误，不该发生 | `RuntimeError`，消息里请你报告 bug |
| `TORCH_INTERNAL_ASSERT_DEBUG_ONLY` | 同上，只在调试版检查 | 发布版里没有这段代码 |
| `TORCH_WARN` | 只提醒，不中断 | `UserWarning` |

Table: TORCH_CHECK 一族

看到 `INTERNAL ASSERT FAILED`，问题多半不在你的参数，先去搜 PyTorch 的 issue。

> [!NOTE] 不要写在没有花括号的 if 后面
> `TORCH_CHECK` 展开后是一个 `if`，再加上末尾的分号，就是两条语句。`if (debug) TORCH_CHECK(x > 0); else …` 会报 `expected expression`：分号已经结束了前面的 `if`，`else` 找不到对象。给 `if` 加上花括号就好。自己写宏时，用 `do { … } while (0)` 包起来可以避免这个问题，第七章的 `MINI_CHECK` 就是这样写的。

## 六、`c10::Error` 与异常

### 1. 抛出和接住

C++ 的异常可以是任何对象，惯例是继承 `std::exception`，并实现 `what()`。`c10::Error` 也是这样，下面是它的缩小版：

```cpp title="ex10_catch.cpp（节选）"
struct Error : std::exception {
  std::string msg;
  explicit Error(std::string m) : msg(std::move(m)) {}
  const char* what() const noexcept override { return msg.c_str(); }
};
struct IndexError : Error { using Error::Error; };

try {
  throw IndexError("dim 3 out of range");
} catch (const IndexError& e) {                // 具体的写在前面
  std::printf("IndexError: %s\n", e.what());
} catch (const Error& e) {
  std::printf("RuntimeError: %s\n", e.what());
}
```

```text title="抛 IndexError 和抛 Error 各一次的输出"
IndexError: dim 3 out of range
RuntimeError: shape mismatch
```

- `using Error::Error;`：把基类的构造函数原样拿来用。子类没有新成员，不用再抄一遍构造函数。C++ 不会自动继承它们，要这样写明。
- `catch` 从上往下试，第一个对得上的接住。子类要写在基类前面，否则永远轮不到。
- 写 `const Error&`，用引用。写成 `Error e` 会切片，子类的信息就丢了。
- 异常往外传的路上，经过的局部变量都会析构。锁会释放，引用计数会减，这就是[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)讲的 RAII 的好处。

PyTorch 在 C++ 和 Python 的交界处，就有这样一串 `catch`：接住 `c10::IndexError` 就设置 Python 的 `IndexError`，接住 `c10::Error` 就设置 `RuntimeError`。[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)会读这段代码。

### 2. 析构函数里不能抛

```cpp title="ex11_throw_in_dtor.cpp（节选）"
struct File {
  ~File() { throw std::runtime_error("close failed"); }   // 析构函数默认是 noexcept
};

try {
  File f;
  std::printf("using f\n");
} catch (const std::exception& e) {
  std::printf("caught %s\n", e.what());                 // 走不到这里
}
```

```text title="输出"
using f
exit code 134
```

外面明明有 `catch`，程序还是直接终止了。`noexcept` 是承诺「我不会抛异常」，违反了就调 `std::terminate` 结束进程，不再找 `catch`。析构函数默认就带着这个承诺，编译器也给出了警告：`'~File' has a non-throwing exception specification but can still throw`。

所以析构函数里不要写 `TORCH_CHECK`，出错了用 `TORCH_WARN` 或者忽略。

同样不能让异常跑出去的，还有自己起的线程的入口函数，以及给 C 语言回调的函数。

> [!NOTE] Java 经验参照：没有受检异常，也没有 finally
> C++ 的函数签名不写会抛什么异常，只能写 `noexcept` 表示不抛。也没有 `finally`，清理工作放在析构函数里。

## 七、mini-c10：`MINI_CHECK` 与 dtype 表

这一步把前面学到的两种写法用进 mini-c10。

### 1. `MINI_CHECK`

```cpp title="minic10/util/Exception.h（节选）"
#define MINI_CHECK(cond, ...)                                              \
  do {                                                                     \
    if (!(cond)) {                                                         \
      throw minic10::Error(__FILE__, __LINE__,                             \
                           minic10::str("check failed: " #cond ". " __VA_OPT__(,) __VA_ARGS__)); \
    }                                                                      \
  } while (0)
```

比 `TORCH_CHECK` 少了分支提示和单独的抛异常函数，其余一一对应。原来手写的检查换成它：

```cpp title="minic10/ops/add.cpp 的检查：改之前与改之后"
// 之前
if (!(a.sizes() == b.sizes()) || a.dtype() != b.dtype()) {
  throw std::runtime_error("add: shape or dtype mismatch");
}
// 之后
MINI_CHECK(a.sizes() == b.sizes(), "add: shape mismatch, numel ", a.numel(), " vs ", b.numel());
MINI_CHECK(a.dtype() == b.dtype(), "add: ", toString(a.dtype()), " vs ", toString(b.dtype()));
```

### 2. dtype 表

原来加一种 dtype 要改五处：枚举、两张类型映射、`itemsize`、`toString`。现在只有一张表：

```cpp title="minic10/core/ScalarType.h（节选）"
#define MINI_FORALL_SCALAR_TYPES(_) \
  _(float, Float)                   \
  _(double, Double)                 \
  _(int64_t, Long)

enum class ScalarType {
#define DEFINE_ENUM(ctype, name) name,
  MINI_FORALL_SCALAR_TYPES(DEFINE_ENUM)
#undef DEFINE_ENUM
};
```

其余四处都用同一张表展开。用完一个临时的宏就 `#undef`，因为宏没有作用域，不取消会影响后面所有的代码。

### 3. 运行

```text title="输出"
1. passed, expensive() ran 0 times
2. check failed: x > 0. got -3, expensive() = 1
  at examples/demo.cpp:11
   expensive() ran 1 times
3. check failed: a.sizes() == b.sizes(). add: shape mismatch, numel 6 vs 4
  at minic10/ops/add.cpp:11
4. check failed: false. add not implemented for Long
  at minic10/ops/add.cpp:23
```

现在每条报错都带着条件的原文和出错的位置。

## 八、本文小结

**一个宏展开后到底是什么？** 就是一段文字，在编译之前替换进来。`#` 把参数变成字符串，`##` 拼出新的名字，参数会先展开，除非紧挨着这两个符号。拿不准的时候，用 `-E` 看结果。

**`TORCH_CHECK` 为什么必须是宏？** 因为它要做三件函数做不到的事：

1. 检查通过时不计算消息。函数的参数总要先算好。
2. 拿到调用处的文件和行号。函数里的 `__LINE__` 是函数自己的行号。
3. 拿到条件的原文。函数只能收到 `true` 或 `false`。

宏的另外两种用途：把一张表展开成几段保持一致的代码；按平台和编译选项留下或去掉一段代码。除了这三种，用函数、模板和 `constexpr`。

这几种宏展开之后，都在原来的位置起作用。`TORCH_LIBRARY` 不一样：它写在所有函数的外面，没有人调用，加载库的时候却会执行。[下篇](/cpp-macros-part-2-static-registration-and-codegen.html)讲它。

**配套代码**：小例子在 [`cpp-for-ai-infra/09-macros-1/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/09-macros-1)，`./run.sh` 编译、运行并核对输出；这一步的 mini-c10 在 [`mini-c10/09-mini-check/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/mini-c10/09-mini-check)。

## 九、自测

1. `#define DOUBLE(x) x + x`，`DOUBLE(3) * 2` 等于几？

   <details markdown="1"><summary>答案</summary>

   展开成 `3 + 3 * 2`，等于 9。整个替换文本也要加括号：`((x) + (x))`。

   </details>

2. `#define VERSION 214`，怎样得到字符串 `"214"`？

   <details markdown="1"><summary>答案</summary>

   要写两层：`STR2(VERSION)`。直接用 `STR1(VERSION)` 得到的是 `"VERSION"`。

   </details>

3. 给 `AT_FORALL_SCALAR_TYPES` 加一行 `_(MyType, MyName)`，哪些代码会跟着变？

   <details markdown="1"><summary>答案</summary>

   所有传入这张表的地方，都会多出一项，比如一个 `case`。不用逐处修改，但每处展开出来的代码都要对 `MyType` 成立，否则编译报错。

   </details>

4. 一段代码写在 `#ifdef __CUDACC__` 里，有语法错误，用 `g++` 编译会报错吗？

   <details markdown="1"><summary>答案</summary>

   不会。`g++` 没有定义 `__CUDACC__`，这段文字在预处理时就去掉了。所以只在 CPU 上编译过，不能说明 GPU 的分支没有问题。

   </details>

5. `TORCH_CHECK(update_state(), "failed");` 有什么隐患？

   <details markdown="1"><summary>答案</summary>

   这里 `cond` 总会计算一次，行为是对的。但换成 `TORCH_INTERNAL_ASSERT_DEBUG_ONLY(update_state())`，发布版里整段代码都没有了，状态就不会更新。检查里不要写有副作用的表达式；消息参数更不能写，它只在失败时才计算。

   </details>

6. 用户说 Python 里只看到一句 `RuntimeError: expected 1-D, got 2`，不知道是哪个 C++ 文件报的。怎么办？

   <details markdown="1"><summary>答案</summary>

   设置 `TORCH_SHOW_CPP_STACKTRACES=1` 再运行，会显示 C++ 的函数、文件、行号和调用栈。也可以直接在源码里搜消息中固定的那部分文字。

   </details>

[^q0]: `__LINE__` 是当前行号，`__VA_ARGS__` 是任意多个参数，`##` 在没有参数时去掉多余的逗号。用编译器的 `-E` 选项可以看到任何宏展开后的代码。详见[第二章](#二预处理器编译之前的文本替换)。
[^q1]: 函数拿不到条件的原文和调用处的行号，而且检查通过时也要先把消息算好。详见[第五章](#五torch_check)。
[^q2]: 看编译命令：用 nvcc 编译时看到 `#ifdef __CUDACC__` 的一边，用 `g++` 编译时看到另一边。没留下的那段在预处理时就去掉了。详见[第四章](#四条件编译)。
[^q3]: 展开后是替换进来的一段文字，`TORCH_CHECK` 展开成一个 `if`。只有这样，消息才能在失败时再拼，文件、行号和条件原文才能取自调用处。详见[第八章](#八本文小结)。
