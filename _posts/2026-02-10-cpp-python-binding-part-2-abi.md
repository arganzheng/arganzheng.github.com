---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（14）：与 Python 之间（下）——ABI：符号名、内存布局与 extern \"C\""
subtitle: "Between C++ and Python, Part 2: ABI, Symbol Names, Memory Layout and extern \"C\""
tags: [C++, AI, AI-Infra]
catalog: true
date: 2026-02-10 12:00:00
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.14.0 发布于本文日期之后。

[上篇](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)讲清了一次调用里发生的事：参数转进去，释放 GIL 计算，结果转回来，计数一个不差。那些例子有个共同的前提：扩展在哪里编译，就在哪里运行。

真实的情况往往不是这样。扩展在一台机器上编译，打成 wheel，装到别人的环境里，那边的 PyTorch、Python、系统库都可能是另一个版本。本篇接着讲这一半：**编译好的 `.so` 换个环境，为什么会坏，怎样少坏**。先看一次真实的失败。一个只有一行的算子，用 PyTorch 2.14.0 编译，拿到 2.11.0 里加载：

```text title="输出"
torch 2.14.0: classic -> [3.0, 6.0]
torch 2.11.0: classic -> OSError: classic.so: undefined symbol: _ZNR5torch7Library4_defEOSt7variantIJN3c1012OperatorNameENS2_14FunctionSchemaEEEONS_11CppFunctionERKSt6vectorINS_10headeronly3TagESaISB_EE
```

- 编译时一个警告都没有，为什么加载时才说找不到符号？[^q0]
- 这一长串符号里，哪一段说明了问题出在哪？[^q1]
- 如果一个符号都不缺，加载成功了，是不是就没事了？[^q2]
- 有没有办法编一次，几个 PyTorch 版本都能用？[^q3]

本文要回答的核心问题是：

> **编译通过了，为什么 `import` 时才报 `undefined symbol`？怎样避免？[^q4]**

## 一、总览

编译扩展时，编译器看到的是**头文件**；运行时，扩展碰到的是**另一份已经编译好的库**。两边对「函数叫什么名字、对象长什么样」的理解必须一致，这个约定叫 **ABI**（Application Binary Interface）。源码层面的约定叫 API，编译器会检查；ABI 没有人检查，要到加载甚至运行时才暴露。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：本篇主线：先看 ABI 由什么组成，再看各种不一致的报错，最后看怎样减少依赖
flowchart TB
    subgraph WHAT["ABI 约定了什么：对象长什么样，函数叫什么名字（第二、三章）"]
        direction TB
        C2["<b>内存布局（第二章）</b><br/>• 字段的偏移写死在机器码里<br/>• 库里加一个字段，旧扩展就读错数<br/>• 还有哪些东西会编进调用方"]
        C3["<b>符号名（第三章）</b><br/>• 参数类型编进了函数名<br/>• std::string 有两种布局，也就有两个名字<br/>• __cxx11 是怎么来的"]
        C2 -- "布局变了，名字也要跟着变" --> C3
    end
    subgraph BREAK["两边不一致时：看报错，判断是哪一层对不上（第四至六章）"]
        direction TB
        C4["<b>undefined symbol（第四章）</b><br/>• 复现一次，读懂开头的报错<br/>• 按什么顺序排查<br/>• 更糟的情形：不报错，结果是错的"]
        C5["<b>系统库与 Python（第五章）</b><br/>• GLIBCXX not found：系统的 C++ 库太旧<br/>• manylinux：wheel 承诺的最低系统<br/>• cp312 与 abi3：能用在哪些 Python 上"]
        C6["<b>扩展与 PyTorch（第六章）</b><br/>• cpp_extension 自动加了哪些选项<br/>• 契约清单：哪些有人检查，哪些自己保证"]
        C4 -- "不只是 PyTorch 会对不上" --> C5
        C5 -- "全部列出来" --> C6
    end
    subgraph LESS["怎样少依赖：先去掉 Python 的版本，再去掉 PyTorch 的（第七、八章）"]
        direction TB
        C7["<b>TORCH_LIBRARY 还是 pybind11（第七章）</b><br/>• TORCH_LIBRARY 不依赖 Python 的版本<br/>• 两种写法各适合什么<br/>• vLLM 的选择"]
        C8["<b>libtorch stable ABI（第八章）</b><br/>• 中间隔一层 extern &quot;C&quot; 函数<br/>• 编一次，几个 PyTorch 版本都能用<br/>• vLLM 怎样用它，什么时候用"]
        C7 -- "再往前一步" --> C8
    end
    C3 -- "名字对不上" --> C4
    C6 -- "能不能不用每个版本都重编" --> C7
    classDef base fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef key fill:#fde7c8,stroke:#c98a00,color:#222
    class C2,C3,C7,C8 base
    class C4,C5,C6 key
```

**说明**：

- **内存布局**：库在结构体中间加一个字段，旧的扩展就会读错（[第二章](#二内存布局编进了机器码)）。
- **符号名**：名字里编进了参数类型，类型不同，名字就不同（[第三章](#三stdstring-的两种布局和两个名字)）。
- **`undefined symbol`**：开头的问题，从复现到排查（[第四章](#四undefined-symbol复现与排查)）。
- **系统库与 Python**：另外两种常见的报错（[第五章](#五系统库与-python-的版本)）。
- **扩展与 PyTorch**：一张清单，写明每一项谁来保证（[第六章](#六扩展与-pytorch-的约定)）。
- **`TORCH_LIBRARY` 还是 pybind11**：两种暴露算子的方式（[第七章](#七torch_library-还是-pybind11)）。
- **stable ABI**：vLLM 的算子就是这样编译的（[第八章](#八extern-c-与-libtorch-stable-abi)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 内存布局 | 加一个字段，读到 7 而不是 2 |
| 三 | 符号名 | `std::string` 的两种布局、`__cxx11` |
| 四 | `undefined symbol` | 复现、读懂报错、排查顺序、不报错的情形 |
| 五 | 系统库与 Python 的版本 | `GLIBCXX` 版本、manylinux、`cp312` 与 `abi3` |
| 六 | 扩展与 PyTorch 的约定 | `cpp_extension` 做了什么、契约清单 |
| 七 | `TORCH_LIBRARY` 还是 pybind11 | 对比表、vLLM 的选择 |
| 八 | libtorch stable ABI | `extern "C"`、句柄、`TORCH_BOX`、vLLM 的用法 |
| 九、十 | 小结与自测 | |

Table: 本文的章节安排

## 二、内存布局编进了机器码

### 1. 加一个字段，读错一个数

一个库的头文件里有个结构体，读字段的函数写在类里。新版本 V2 在中间加了一个字段：

```cpp title="shape.h（节选）"
struct Shape {
  int64_t numel;
#ifdef V2
  int64_t version;                                // V2 新加的
#endif
  int64_t ndim;
  int64_t get_ndim() const { return ndim; }       // 写在类里：内联，编进调用方
};

extern "C" const Shape* make_shape();             // 库导出的两个函数
extern "C" int64_t shape_ndim(const Shape* s);
```

库里存的是 `numel = 6`、`version = 7`、`ndim = 2`。现在扩展按 V1 编译，库升级到 V2，只重编了库：

```text title="输出"
== extension V1, library V1
extension thinks: sizeof=16, offsetof(ndim)=8
s->get_ndim()  = 2
shape_ndim(s)  = 2
== extension V1, library V2
extension thinks: sizeof=16, offsetof(ndim)=8
s->get_ndim()  = 7
shape_ndim(s)  = 2
```

`get_ndim()` 得到了 7。没有报错，没有崩溃，只是数字错了。

编译之后，字段的名字就不存在了，`s->get_ndim()` 变成「从地址 `s` 往后 8 个字节，读 8 个字节」。这个 8 是编译扩展时按 V1 算出来的，写死在扩展的机器码里。到了 V2 的对象上，偏移 8 的位置是 `version`：

![内联访问把偏移 8 编进扩展，在 V2 的对象上读到 version；调用库导出的函数，偏移 16 留在库里，读到正确的 ndim](/img/in-post/cpp-python-binding-part-2-abi-offset-baked.svg)

下半部分是对的：`shape_ndim` 是库里的函数，跟着库一起重编，知道 `ndim` 在偏移 16。扩展只记了它的名字。**库只要保留这个函数，字段怎么调整都不影响旧的扩展**，代价是每次读都要多一次函数调用。第八章的 stable ABI 用的就是这个办法。

### 2. 哪些东西会编进调用方

除了字段的偏移，这些也都写死在调用方里：

- **`sizeof`**：在栈上放一个对象要留多大，`std::vector<Shape>` 里下一个元素在哪。
- **虚函数表里的序号**：调虚函数，调的是「表里第几个」（[《多态（上）》](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html)）。
- **头文件里的函数体**：模板和写在类里的函数，整段编进了调用方，库改了它，旧扩展里还是老的。

`at::Tensor` 的头文件里到处是写在类里的函数，`TensorImpl` 每个版本都可能增删字段。这就是用经典写法的扩展必须和 PyTorch 版本一致的原因。

> [!TIP] Java 经验参照：class 文件按名字链接
> `.class` 里记的是「类名 + 字段名」，偏移由 JVM 加载时现算，所以依赖的类加一个私有字段，调用方不用重编。C++ 的调用方里只剩下数字，被依赖的一方改了布局，调用方就得重编。

## 三、`std::string` 的两种布局和两个名字

### 1. 同一个类型，两种长相

布局改了又没人知道，是最糟糕的情况。要是名字也跟着变，至少加载时就能发现。GCC 的标准库 libstdc++ 就是这样做的。

GCC 5 换了 `std::string` 的实现，因为 C++11 不再允许原来的写时复制（几个字符串共用一份内容，修改时才复制）。旧的只有一个指针，长度和内容都在堆上；新的把短字符串直接放在对象里。两种实现的大小都不一样：

```text title="string_size.cpp 的输出（Linux，g++）"
ABI=0: sizeof(std::string) = 8
ABI=1: sizeof(std::string) = 32
```

用哪一种由宏 `_GLIBCXX_USE_CXX11_ABI` 决定，默认是 1，也就是新的。

![std::string("hello") 在旧布局里是一个 8 字节的指针，在新布局里是 32 字节，短字符串放在对象内部；两者在符号里的名字也不同](/img/in-post/cpp-python-binding-part-2-abi-two-strings.svg)

### 2. 名字里的 `__cxx11`

[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)讲过，C++ 把参数类型编进符号名。libstdc++ 把新的 `string` 放进一个**内联命名空间**：

```cpp title="libstdc++ 的做法（示意）"
namespace std {
  inline namespace __cxx11 {
    template <...> class basic_string { /* 新的布局 */ };
  }
}
```

`inline` 的意思是，写代码时可以省略这一层，`std::string` 照样能找到它；但符号名里会带上 `__cxx11`。于是同一个函数，在两种设置下是两个名字：

```text title="void check(bool, const std::string&) 的两个符号"
_Z5checkbRKSs                                                        旧：Ss 是 std::string 的缩写
_Z5checkbRKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE      新：带 __cxx11
```

> [!NOTE] macOS 上看到的是 std::__1
> macOS 用的标准库是 libc++，没有这个宏，但用了同样的办法：所有类型都放在 `std::__1` 里。所以 libc++ 编的库和 libstdc++ 编的库，不能互相传标准库的类型。在 Linux 上用 clang 编译扩展，不要加 `-stdlib=libc++`。

## 四、`undefined symbol`：复现与排查

### 1. 复现一次

写一个库，导出上面的 `check`，按新布局编译；再写一个扩展调用它，按旧布局编译：

```cpp title="string_ext.cpp（节选）"
void check(bool ok, const std::string& msg);     // 平时来自库的头文件

static PyObject* run(PyObject*, PyObject*) {
  check(true, "hello");
  Py_RETURN_NONE;
}
```

```bash title="两边的宏不一样"
g++ -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI=1 string_lib.cpp -o libstring_lib.so
g++ -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI=0 $(python3-config --includes) \
    string_ext.cpp -L. -lstring_lib -o string_ext.so      # 没有报错
```

```text title="nm 看两边的符号，再 import"
== library exports
T _Z5checkbRKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE
== extension ABI=0
U _Z5checkbRKSs
ImportError: string_ext.so: undefined symbol: _Z5checkbRKSs
```

`T` 表示这里有定义，`U` 表示用到了、要从别处找。两边单独看都没有错，放在一起名字对不上：

```mermaid
%% 图：同一个头文件在两个宏取值下生成两个对不上的符号
flowchart TB
    HDR["<b>#include &lt;string&gt;</b><br/>std::string 落在哪个命名空间，由 _GLIBCXX_USE_CXX11_ABI 决定"]
    subgraph LIBSIDE["库：ABI=1"]
        LIBSRC["string_lib.cpp 看到的参数类型：std::__cxx11::string"]
        LIBSYM["<b>libstring_lib.so 导出（T）</b><br/>_Z5checkbRKNSt7__cxx1112basic_string…"]
        LIBSRC --> LIBSYM
    end
    subgraph EXTSIDE["扩展：ABI=0"]
        EXTSRC["string_ext.cpp 看到的参数类型：std::string"]
        EXTSYM["<b>string_ext.so 引用（U）</b><br/>_Z5checkbRKSs"]
        EXTSRC --> EXTSYM
    end
    HDR --> LIBSRC
    HDR --> EXTSRC
    SAME{"两个符号名逐字相同？"}
    LIBSYM --> SAME
    EXTSYM --> SAME
    SAME -->|"否：链接可执行文件时"| LDERR["ld 报 undefined reference"]
    SAME -->|"否：扩展 .so 被 import 时"| IMPERR["ImportError：undefined symbol"]
    SAME -->|"是：两边宏取值一致"| LINKOK["链接、加载通过"]
```

**为什么链接时不报错？** 在 Linux 上，链接一个动态库允许留下没找到的符号，因为它们可能由加载它的程序提供。扩展就是这样：`PyList_New` 这些函数在 Python 解释器里，链接时本来就找不到。所以真正的检查推迟到了 `import`。链接时加上 `-Wl,--no-undefined` 可以提前发现，但要把 Python 的库也链接上。

### 2. 读懂开头的报错

把符号交给 `c++filt`，还原成 C++ 的写法：

```bash title="还原符号"
echo _ZNR5torch7Library4_defEOSt7variantIJN3c1012OperatorNameENS2_14FunctionSchemaEEEONS_11CppFunctionERKSt6vectorINS_10headeronly3TagESaISB_EE | c++filt
```

```text title="输出（折行）"
torch::Library::_def(std::variant<c10::OperatorName, c10::FunctionSchema>&&,
                     torch::CppFunction&&,
                     std::vector<torch::headeronly::Tag, std::allocator<torch::headeronly::Tag> > const&) &
```

`torch::Library::_def` 就是 `m.def(...)` 背后的函数，2.11 里当然也有。差别在最后一个参数：2.14 里 `Tag` 这个类型在命名空间 `torch::headeronly` 里，而 2.11 里没有名字完全相同的函数。源码里照样写 `at::Tag`，一行都不用改；可是名字变了，符号就变了。

这正是版本不一致最常见的样子：函数还在，参数类型挪了地方，或者多了一个参数。

### 3. 排查的顺序

看到 `undefined symbol`，按这个顺序查：

1. **还原符号**：`echo 符号 | c++filt`。先看它属于谁：`at::`、`c10::`、`torch::` 是 PyTorch，`Py` 开头是 Python，都不是就是你自己的或者第三方的库。
2. **看目标库里有没有同名的函数**：`nm -DC libtorch_cpu.so | grep 'Library::_def'`。
   - **一个都没有**：没有链接这个库，或者这个版本没有这个函数。
   - **有，但参数不同**：编译时用的版本和现在的版本不一样。
   - **只差一个 `__cxx11`**：两边的 `_GLIBCXX_USE_CXX11_ABI` 不一样。
3. **看加载的是不是你以为的那个库**：`ldd string_ext.so`，或者 `LD_DEBUG=libs python -c "import …"`，见[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)。
4. **核对版本**：`python -c "import torch; print(torch.__version__, torch.version.cuda)"`，和编译时的比。

> [!NOTE] 网上的老教程常让你加 -D_GLIBCXX_USE_CXX11_ABI=0
> PyTorch 2.5 及以前的 Linux 安装包用的是旧布局，扩展必须跟着加这个宏。2.7 起全部改成新布局，和编译器的默认值一致，不要再加；加了反而会得到上面的报错。

### 4. 更糟的情形：不报错

`undefined symbol` 其实是好消息，它在加载时就把问题拦下来了。如果布局变了，而名字没变，就没有任何提示。第二章的 `Shape` 就是这样，加载成功，读到 7。

不一致的类型如果只是某个结构体的成员，不出现在函数的参数里，符号名就看不出来。没有工具会替你报错，表现是数字不对，或者在毫不相关的地方崩溃。能做的只有一件：**保证编译时用的版本和运行时的一致**。

## 五、系统库与 Python 的版本

扩展还依赖另外两样东西：系统里的 C++ 标准库和 Python 解释器，它们各有各的版本。

### 1. `GLIBCXX_3.4.x not found`

libstdc++ 给每个符号标了版本，说明它是哪个 GCC 版本加进来的。比如把字符串转成浮点数的 `std::from_chars`，GCC 11 才有：

```text title="objdump -T libglibcxx.so 看它需要哪个版本"
GLIBCXX_3.4.29  _ZSt10from_charsPKcS0_RdSt12chars_format
```

把它拿到一台只有 GCC 9 的 libstdc++ 的机器上，就会得到：

```text title="报错的样子"
ImportError: /lib/x86_64-linux-gnu/libstdc++.so.6: version `GLIBCXX_3.4.29' not found (required by .../my_ext.so)
```

意思是：编译时的 GCC 太新，运行时的 libstdc++ 太旧。两条命令，一条看有什么，一条看要什么：

```bash title="排查 GLIBCXX 的两条命令"
strings /lib/x86_64-linux-gnu/libstdc++.so.6 | grep GLIBCXX_3.4    # 系统里的支持到哪个版本
objdump -T my_ext.so | grep GLIBCXX                                 # 扩展需要哪些版本
```

常见的原因是机器上有两份 libstdc++：conda 环境自带一份新的，系统里一份旧的，`LD_LIBRARY_PATH` 决定了用哪一份。

### 2. manylinux：wheel 承诺的最低系统

要让一个 wheel 在大多数 Linux 上都能装，就要在足够老的系统上编译。老到什么程度，写在文件名里：

| 标签 | 相当于 | glibc |
|---|---|---|
| `manylinux2014` | CentOS 7 | 2.17 |
| `manylinux_2_28` | AlmaLinux 8 | 2.28 |

Table: manylinux 标签承诺的最低系统

PyTorch 2.14.0 的 Linux wheel 是 `manylinux_2_28`，所以 glibc 比 2.28 老的系统装不上。你的扩展也不要标得比 PyTorch 更新，否则会有人装得上 PyTorch，装不上你的扩展。`auditwheel` 可以检查标签和实际用到的符号是否相符。

### 3. `cp312`、`abi3` 与 `cp314t`

扩展和 Python 解释器之间也有 ABI。上篇讲过，`PyObject` 的布局是公开的，扩展直接读写。每个 Python 小版本都可能改布局，所以普通的扩展，一个 Python 版本要编一个，版本写在文件名里：`demo.cpython-312-x86_64-linux-gnu.so`。

Python 另外提供一套受限的接口，叫 **limited API**：只留下保证不变的函数。编译时定义宏 `Py_LIMITED_API`，用了别的函数就编译不过。这样编出的扩展叫 **abi3**，在指定的版本以及之后的 Python 3 上都能用。上篇的 `demo.cpp` 只用了几个基本函数，不改代码就能编成 abi3：

```bash title="编成 abi3：最低支持 Python 3.11"
c++ -std=c++20 -fPIC -shared $(python3-config --includes) -DPy_LIMITED_API=0x030b0000 demo.cpp -o demo.abi3.so
```

上篇说的没有 GIL 的 Python，对象头部不一样，要单独编译：

| 标签 | 能用在哪些 Python 上 | 没有 GIL 的构建 |
|---|---|---|
| `cp314` | 只有 3.14 | 不能 |
| `cp314t` | 只有 3.14 | 能，而且只能用在那里 |
| `abi3` | 指定的最低版本及以后 | 不能 |
| `abi3t`（Python 3.15 起） | 3.15 及以后 | 能 |

Table: 扩展文件名里的 Python 标签

pybind11 用了很多 limited API 之外的东西，所以用它写的扩展不能编成 abi3。

给 PyTorch 写扩展时，用 `CppExtension(..., py_limited_api=True)`。它会加上 `-DPy_LIMITED_API`，同时**不再链接 `libtorch_python.so`**，因为那个库本身就用了 limited API 之外的东西。`at::Tensor` 的 caster 也在那个库里，所以 abi3 扩展只能用 `TORCH_LIBRARY` 注册算子，第七章会比较这两种写法。

> [!NOTE] Windows
> MSVC 的符号规则和 GCC 不同，也没有 `_GLIBCXX_USE_CXX11_ABI`。那边要保证一致的是 Visual Studio 的大版本，以及 Debug / Release 两套运行库不要混用。

## 六、扩展与 PyTorch 的约定

### 1. `cpp_extension` 替你做了什么

用 `torch.utils.cpp_extension` 的 `CppExtension` / `CUDAExtension` 编译，它会加上这些选项：

- **头文件目录**：`<torch>/include` 等。
- **链接的库**：`-lc10 -ltorch_cpu -ltorch -ltorch_python`，CUDA 扩展再加 `-lc10_cuda -ltorch_cuda`。这就是[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)讲的那几层。
- **`-std=c++20`**：v2.14.0 的头文件要求 C++20，不能传更低的。
- **`-DTORCH_EXTENSION_NAME=模块名`**：代码里可以用这个宏代替模块名，不用写死。

它也会做两项检查：

- **编译器**：不是常见的 GCC / clang，或者 GCC 低于 5，会给出警告，不会停下来。设置环境变量 `TORCH_DONT_CHECK_COMPILER_ABI=1` 连警告也没有，但问题还在。
- **CUDA**：`nvcc` 的大版本必须和 PyTorch 的一样，不一样直接报错；只差小版本，给出警告。`nvcc` 支持的 GCC / clang 有版本范围，超出也报错，上面那个环境变量同样能跳过它。

它没法检查运行时会用哪个版本的 PyTorch，因为那时扩展早就编完了。

### 2. 契约清单

一个扩展要在目标机器上正常工作，下面每一项都要满足：

| 要一致的 | 谁来保证 | 不一致时看到什么 |
|---|---|---|
| 链接了需要的库 | `cpp_extension` 自动加 | `undefined symbol: _ZN2at4_ops…` |
| PyTorch 版本 | 你自己，在依赖里写死 | `undefined symbol`；或者不报错，数字不对 |
| C++ 标准库的布局 | 2.7 起只有一种，不要自己加宏 | `undefined symbol`，差一个 `__cxx11` |
| 编译用的 GCC 不比 PyTorch wheel 用的旧 | 你自己，没有检查 | 不保证能用：libstdc++ 只承诺新的兼容旧的 |
| 运行时的 libstdc++ 不比编译用的 GCC 旧 | 部署环境 | `version 'GLIBCXX_3.4.x' not found` |
| glibc 够新 | wheel 的 manylinux 标签 | pip 找不到能装的版本；或 `GLIBC_2.x not found` |
| Python 版本 | wheel 的 `cp312` / `abi3` 标签 | pip 找不到能装的版本；或 `ModuleNotFoundError` |
| CUDA 大版本 | `cpp_extension` 检查 | `The detected CUDA version (…) mismatches …` |
| C++ 标准不低于 C++20 | `cpp_extension` 自动加 | 头文件编译错误 |

Table: 扩展能正常工作的条件

最容易忽视的是第二项，它出错时也最隐蔽。写 `requirements` 时，用经典写法的扩展要写 `torch==2.14.0`，不能写 `torch>=2.14.0`。

> [!TIP] Java 经验参照：三层对应什么
> 纯 Java 库只有 class 文件版本号一项，JVM 不比它旧就行；库之间不匹配，最多是 `NoSuchMethodError`。带 JNI 的库不一样，它的 native 部分也是 `.so`，glibc、libstdc++ 这些问题一样会遇到。

## 七、`TORCH_LIBRARY` 还是 pybind11

想少依赖一点，先从怎样把算子暴露给 Python 说起。同一个 `scale`，有两种写法：

```cpp title="两种写法"
// 写法一：一个 Python 函数，恰好用 C++ 实现
PYBIND11_MODULE(my_ext, m) { m.def("scale", &scale); }           // my_ext.scale(t, 2.0)

// 写法二：向 PyTorch 注册一个算子
TORCH_LIBRARY(myops, m) { m.def("scale(Tensor x, float alpha) -> Tensor", &scale); }
                                                                 // torch.ops.myops.scale(t, 2.0)
```

| | pybind11 | `TORCH_LIBRARY` |
|---|---|---|
| `torch.compile` | 看不懂，图在这里断开 | 图里的一个节点，有签名，可以再注册一个只推形状的实现 |
| 自动求导 | 在 Python 里用 `torch.autograd.Function` 包一层 | 给 `Autograd` 这个 key 注册反向 |
| 多种设备 | 函数里自己判断 | 分别注册 CPU、CUDA，由 Dispatcher 选 |
| 会不会改输入 | 看不出来 | 写在签名里：`Tensor(a!)` |
| 没有 Python 时 | 不能用，依赖 `libtorch_python.so` | 能用，纯 C++ 程序也能调 |
| 能不能编成 abi3 | 不能 | 能 |
| 参数类型 | 任何有 caster 的类型 | 只能是签名支持的那些：`Tensor`、`int`、`float`、`int[]`…… |

Table: pybind11 与 TORCH_LIBRARY 的对比

**要参与模型计算的，用 `TORCH_LIBRARY`；查询设备信息、初始化通信这类工具函数，用 pybind11。**

vLLM 的算子全部用注册的方式，因为它要被 `torch.compile` 整图编译，还要在图里找出特定的节点做融合。例如 `act_quant_fusion.py` 里直接写着 `SILU_MUL_OP = torch.ops._C.silu_and_mul.default`，拿它去匹配。

签名只支持固定的几种类型，自定义的结构体传不过去。vLLM 的办法是用整数代替：跨卡通信的 C++ 对象，把指针转成 `int64_t` 传给 Python，下次再传回来；自己定义的量化数据类型（例如带偏移的 4 bit），也编码成一个整数，Python 那边的 `vllm/scalar_type.py` 用同样的规则解码。

不是算子的部分，vLLM 仍然直接用 Python C API，比如上篇看过的 `cumem_allocator.cpp`。它只用了 limited API，所以也能编成 abi3。

> [!NOTE] import 一个空模块
> 用 `TORCH_LIBRARY` 注册的扩展，没有东西要给 Python 用，但 `import` 要求必须有 `PyInit_` 入口。vLLM 用宏 `REGISTER_EXTENSION(名字)` 生成一个空模块。`import` 它只为了让 `.so` 加载，加载时静态对象的构造函数完成注册（[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)）。
>
> 它的经典扩展（现在只剩 ROCm 和 CPU）里还有一个 `TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops)`，只是把 `TORCH_LIBRARY` 再包了一层。多这一层，`TORCH_EXTENSION_NAME` 才会先展开成真正的名字，否则注册的命名空间就叫 `TORCH_EXTENSION_NAME` 了。

## 八、`extern "C"` 与 libtorch stable ABI

### 1. 思路：中间隔一层 C 函数

用了 `TORCH_LIBRARY`，Python 版本的问题解决了，PyTorch 版本的问题还在：开头加载失败的 `classic.so`，用的正是 `TORCH_LIBRARY`。

第二章已经给出了办法：不直接读对象，只调用库导出的函数。再进一步，让这些函数都是 `extern "C"` 的：

- **名字稳定**：C 函数的符号就是函数名，不带参数类型，类型换了命名空间也不影响。
- **布局不外露**：参数只有整数、浮点数和指针。对象藏在指针后面，叫**不透明句柄**，扩展只能传来传去，看不到里面。
- **不抛异常**：C++ 异常也是 ABI 的一部分，所以用返回值表示出错。

PyTorch 从 2.9 开始提供这样一层，叫 **libtorch stable ABI**。底层是一批 C 函数，名字以 `aoti_torch_` 或 `torch_` 开头：

```cpp title="torch/csrc/stable/c/shim.h（节选）"
extern "C" {
AOTI_TORCH_EXPORT AOTITorchError
torch_list_size(StableListHandle list_handle, size_t* size);      // 结果写进 size，返回值表示成败
}
```

直接用 C 函数写太麻烦，所以上面又包了一层只有头文件的 C++ 类。因为是头文件，它会整个编进扩展，不需要到 PyTorch 里找符号：

```cpp title="torch/csrc/stable/tensor_struct.h（裁短）"
class Tensor {                                    // torch::stable::Tensor
 private:
  std::shared_ptr<AtenTensorOpaque> ath_;
 public:
  explicit Tensor(AtenTensorHandle ath)
      : ath_(ath, [](AtenTensorHandle ath) {
          STABLE_TORCH_ERROR_CODE_CHECK(aoti_torch_delete_tensor_object(ath));
        }) {}
  // ...
};
```

里面是一个句柄，配上自定义的删除器，析构时调 C 函数去释放。这是[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)讲过的 `shared_ptr` 用法。

> [!TIP] Java 经验参照：JNI 本来就是这样
> `jobject` 加上 `JNIEnv` 里的函数，就是「不透明句柄 + 一组不变的 C 函数」，所以同一个 JNI 库能跨很多个 JDK 版本使用。PyTorch 是先直接暴露了 C++ 类型，后来才补上这一层。

> [!NOTE] 去哪里找这些头文件
> - **`torch/csrc/stable/`**：`library.h` 注册，`tensor.h` 是 `Tensor`，`ops.h` 是能调用的算子，`accelerator.h` 有 `DeviceGuard` 和取当前 stream 的函数。
> - **`torch/csrc/inductor/aoti_torch/c/shim.h`** 和 **`torch/csrc/stable/c/shim.h`**：底层的 C 函数。
> - **`torch/headeronly/`**：完全不依赖 libtorch 的部分，例如 `ScalarType`、`Half`。

### 2. 用它写同一个算子

```cpp title="stable.cpp"
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>

using torch::stable::Tensor;

static Tensor scale(Tensor x, double alpha) {
  Tensor out = torch::stable::empty_like(x);
  const float* in = static_cast<const float*>(x.data_ptr());
  float* o = static_cast<float*>(out.data_ptr());
  for (int64_t i = 0; i < x.numel(); ++i) o[i] = in[i] * static_cast<float>(alpha);
  return out;
}

STABLE_TORCH_LIBRARY(stable, m) { m.def("scale(Tensor x, float alpha) -> Tensor"); }
STABLE_TORCH_LIBRARY_IMPL(stable, CPU, m) { m.impl("scale", TORCH_BOX(&scale)); }
```

和经典写法比，有三处不同：

- `at::Tensor` 换成 `torch::stable::Tensor`，能用的函数少很多，这里自己写了循环。
- 注册的宏前面多了 `STABLE_`。
- 函数外面套了一个 `TORCH_BOX`。

`TORCH_BOX` 是为了统一函数的形状。跨过 C 接口时，每个 kernel 都必须是同一个签名 `void(StableIValue*, uint64_t, uint64_t)`：参数放在一个 `uint64_t` 数组里，整数和浮点数直接放进去，`Tensor` 放句柄。`TORCH_BOX(&scale)` 用模板推出 `scale` 的参数类型，生成一个这样的函数，在里面逐个拆开，再调用 `scale`。[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)讲过的 boxed 调用，在这里是唯一的一种。

编译时用一个宏声明最低支持的版本，头文件会只露出那个版本已经有的函数：

```bash title="声明最低支持 2.11"
c++ -std=c++20 -O2 -fPIC -shared -I$TORCH/include \
    -DTORCH_TARGET_VERSION=0x020b000000000000ULL stable.cpp -L$TORCH/lib -ltorch_cpu -o stable.so
```

都用 2.14.0 编译，再拿到 2.11.0 里加载：

```text title="输出"
torch 2.14.0: classic -> [3.0, 6.0]
torch 2.14.0: stable -> [3.0, 6.0]
torch 2.11.0: classic -> OSError: classic.so: undefined symbol: _ZNR5torch7Library4_def…
torch 2.11.0: stable -> [3.0, 6.0]
```

看看两个文件各自向 PyTorch 要哪些符号，就明白了：

| | `classic.so`（14 个，节选） | `stable.so`（11 个，节选） |
|---|---|---|
| 符号 | `at::_ops::mul_Scalar::call`<br/>`c10::IValue::reportToTensorTypeError`<br/>`c10::TensorImpl::decref_pyobject`<br/>`c10::UndefinedTensorImpl::_singleton` | `aoti_torch_library_init_def`<br/>`aoti_torch_get_data_ptr`<br/>`aoti_torch_get_numel`<br/>`aoti_torch_delete_tensor_object` |
| 性质 | C++ 函数和内部对象，随版本变 | C 函数，保证不变 |

Table: 两种写法各依赖 PyTorch 的哪些符号

### 3. vLLM 怎样使用它

vLLM v0.35.0 的 CUDA 算子已经全部换成 stable ABI：

```cpp title="vLLM v0.35.0 csrc/torch_bindings.cpp（节选）"
#include <torch/csrc/stable/library.h>

STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  // ...
  ops.def(
      "rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) "
      // ...
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
  // ...
  ops.impl("rms_norm", TORCH_BOX(&rms_norm));
  // ...
}

REGISTER_EXTENSION(_C_stable_libtorch)
```

`FRAGMENT` 表示往已有的命名空间 `_C` 里继续添加，模块文件叫 `_C_stable_libtorch`，Python 里还是 `torch.ops._C.rms_norm`，调用的代码不用改。编译选项在 `CMakeLists.txt` 里：

```cmake title="vLLM v0.35.0 CMakeLists.txt（裁短）"
  define_extension_target(
    _C_stable_libtorch
    SOURCES ${VLLM_STABLE_EXT_SRC}
    USE_SABI 3
    WITH_SOABI)

  # _C_stable_libtorch is abi compatible with PyTorch >= TORCH_TARGET_VERSION
  # which is currently set to 2.11.
  target_compile_definitions(_C_stable_libtorch PRIVATE
    TORCH_TARGET_VERSION=0x020B000000000000ULL)
```

两个设置各管一件事，不要混淆：

- **`USE_SABI 3`**：编成 abi3，不依赖 **Python** 的小版本。
- **`TORCH_TARGET_VERSION`**：不依赖 **PyTorch** 的版本，2.11 及以后都能用。

安装 vLLM 时，`pyproject.toml` 里的 PyTorch 仍然写死为 2.14.0。stable ABI 带来的好处是，在自己的环境里换一个 2.11 以后的 PyTorch，这个 `.so` 不用重新编译。

### 4. 什么时候用

- **适合**：算子主要是自己写的 kernel，拿到指针就开始算，像 vLLM 那样。
- **不适合**：要在 C++ 里大量调用 PyTorch 的算子。`torch/csrc/stable/ops.h` 里只有四十来个函数，不够用。
- **不够用时**：扩展只在自己的环境里用，编译时和运行时版本一致，经典写法更省事。

> [!WARNING] 不要混着用
> 同一个扩展里又包含了 `ATen/ATen.h`，用到了 `at::` 的函数，就又依赖了 C++ 符号，前面的努力就白费了。编译时定义 `TORCH_STABLE_ONLY`，误用了别的头文件会直接编译报错。

## 九、本文小结

### 1. 本篇：编译好的 `.so` 能不能加载

**编译通过了，为什么 `import` 时才报 `undefined symbol`？** 编译器只看头文件，链接动态库时又允许留下没找到的符号。直到加载，动态链接器才拿着名字去库里找。名字里编进了参数的类型，所以版本不同、标准库的设置不同，名字就可能对不上。

**怎样避免？**

1. 经典写法的扩展，编译时和运行时用同一个 PyTorch 版本，依赖里写死。
2. 报错时先用 `c++filt` 还原符号，再去库里看同名的函数差在哪里。
3. 能加载不等于没问题。布局变了而名字没变，不会有任何提示。
4. 算子用 `TORCH_LIBRARY` 注册，不用 pybind11，可以不依赖 Python 的小版本。
5. 用 libtorch stable ABI，可以不依赖 PyTorch 的版本。

### 2. 两篇合起来：一段 C++ 代码怎样被 Python 正确地调用

一次 `torch.ops` 调用从 Python 进入 C++ 再返回，要依次穿过下面这条链。链能跑起来的前提，是扩展的 `.so` 和三方的 ABI 都对得上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440, "rankSpacing": 34}}}%%
%% 图：一次 Python 调用穿过 Python / C++ 边界的全链，与扩展 .so 要匹配的三层 ABI
flowchart TB
    OBJ["<b>Python 对象 torch.Tensor（上篇第三、六章）</b><br/>内存里是 THPVariable：PyObject 头部 + at::Tensor cdata"]
    IN["<b>入口：参数转换（上篇第四章）</b><br/>• pybind11 的 type_caster，或 C API 手写的解析<br/>• PyObject* → at::Tensor，全程持有 GIL"]
    REL["<b>gil_scoped_release（上篇第五章）</b><br/>进 kernel 前释放 GIL，离开作用域时重新获取"]
    K["<b>Dispatcher → C++ kernel（上篇第八章）</b><br/>只见 at::Tensor / IValue，不碰任何 PyObject"]
    OUT["<b>出口：包装返回值、翻译异常（上篇第四、六章）</b><br/>• THPVariable_Wrap：at::Tensor → PyObject*<br/>• C++ 异常 → 设置 Python 异常，返回空指针"]
    RET["<b>回到 Python</b><br/>得到新的 torch.Tensor，或看到一个 Python 异常"]
    TI["<b>TensorImpl（上篇第七章）</b><br/>• 在 C++ 堆上，有自己的引用计数<br/>• pyobj_slot_ 记着对应的 Python 对象"]
    OBJ -- "进入扩展，此时持有 GIL" --> IN
    IN --> REL
    REL --> K
    K -- "返回 at::Tensor，或 throw" --> OUT
    OUT --> RET
    OBJ <-. "cdata ↔ pyobj_slot_" .-> TI
    TI -. "kernel 操作的是这一侧" .-> K
    subgraph ABI["前提：.so 要同时匹配的三层 ABI（本篇第二至六章）"]
        direction LR
        A1["<b>CPython</b><br/>cp312 / abi3"]
        A2["<b>C++ 标准库</b><br/>• __cxx11<br/>• GLIBCXX_3.4.x"]
        A3["<b>PyTorch</b><br/>• torch 版本<br/>• 编译器<br/>• CUDA"]
        A1 ~~~ A2 ~~~ A3
    end
    RET ~~~ ABI
```

- **写一个模块**：[上篇](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)从 C API 的五段开始，再看 pybind11 怎样从函数的类型生成它们。
- **计数不乱**：三种引用约定，用 `py::object` 交给析构函数去减。
- **不挡住别人**：参数转成 C++ 类型之后释放 GIL，释放后不碰 Python 对象。
- **`Tensor` 过边界**：进去 3 次转换，出来 2 次，只动指针；C++ 计数 1 → 2 时替 Python 对象加一，2 → 1 时减一。
- **换个环境还能加载**：本篇的内容，内存布局、符号名、系统库、Python 标签都要对得上。
- **少依赖一点**：`TORCH_LIBRARY` 加 abi3，不挑 Python；stable ABI，不挑 PyTorch。

拿到一个新的扩展，可以按两个问题去看：它怎样接到 Python 上，用的是 C API、pybind11 还是 `TORCH_LIBRARY`？它依赖哪些版本，文件名和 `nm -DC --undefined-only` 会告诉你。

到这里，都是在一个文件、几条命令里编译的。真正的工程有几百个源文件，还要调试和测试，由[《工具链（上）》](/cpp-toolchain-part-1-build.html)开始的三篇来讲。

**配套代码**：例子在 [`cpp-for-ai-infra/14-python-binding-2/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/14-python-binding-2)，`./run.sh` 编译、运行并核对输出，其中 `std::string` 和 `GLIBCXX` 的部分需要 Linux 和 g++；`torch/` 目录需要 `torch==2.14.0`，再把 `torch==2.11.0` 装到另一个目录，用 `OLD_TORCH` 指给它。

## 十、自测

1. 库的结构体末尾加了一个字段，旧的扩展还能用吗？加在中间呢？

   <details markdown="1"><summary>答案</summary>

   加在中间，后面字段的偏移都变了，会读错。加在末尾，前面的偏移不变，如果扩展只通过指针读原有的字段，碰巧能用；但 `sizeof` 变了，扩展自己创建这个对象、或者放进数组，仍然会出错。

   </details>

2. 报错是 `undefined symbol: _ZN3c105ErrorC2ENS_14SourceLocationESs`，结尾的 `Ss` 说明什么？

   <details markdown="1"><summary>答案</summary>

   参数里的 `std::string` 是旧布局，说明编译扩展时加了 `-D_GLIBCXX_USE_CXX11_ABI=0`。现在的 PyTorch 只有新布局，去掉这个宏重新编译。

   </details>

3. 报错是 `version 'GLIBCXX_3.4.32' not found`，重新编译 PyTorch 有用吗？

   <details markdown="1"><summary>答案</summary>

   没有用，和 PyTorch 无关。扩展是用较新的 GCC 编译的，而运行时加载的 libstdc++ 太旧。换一份新的 libstdc++，或者用较旧的 GCC 编译扩展。

   </details>

4. 一个用 pybind11 写的扩展，文件名是 `my_ext.cpython-312-x86_64-linux-gnu.so`，能在 Python 3.13 上用吗？

   <details markdown="1"><summary>答案</summary>

   不能，要为 3.13 重新编译。想一个文件用在多个版本上，就要编成 abi3，而 pybind11 不支持。算子可以改用 `TORCH_LIBRARY` 注册。

   </details>

5. 同一份扩展源码，用 PyTorch 2.14 编译，拿到 2.11 上加载，经典写法为什么会失败？换成 stable ABI 为什么可以？

   <details markdown="1"><summary>答案</summary>

   经典写法直接引用 C++ 函数，`torch::Library::_def` 的一个参数类型换了命名空间，符号名就变了。stable ABI 只引用 C 函数，名字里没有类型，参数只有数字和句柄，这些函数 2.11 里都有。

   </details>

6. `USE_SABI 3` 和 `TORCH_TARGET_VERSION` 各解决什么问题？

   <details markdown="1"><summary>答案</summary>

   前者让扩展不依赖 Python 的小版本（abi3），后者让扩展不依赖 PyTorch 的版本。两件事互相独立，vLLM 两个都用了。

   </details>

[^q0]: 编译器只看头文件，链接动态库时允许有找不到的符号，因为它们可能由加载它的程序提供。真正去找是在加载时。详见[第四章](#四undefined-symbol复现与排查)。
[^q1]: 用 `c++filt` 还原后，最后一个参数里的 `torch::headeronly::Tag`。2.14 里这个类型的命名空间变了，符号名也跟着变，2.11 里没有这个名字。详见[第四章](#四undefined-symbol复现与排查)。
[^q2]: 不一定。结构体的布局变了，而函数名没有变，加载不会报错，运行时却会读到错误的数据。详见[第二章](#二内存布局编进了机器码)。
[^q3]: 有。libtorch stable ABI 只通过 C 函数和句柄与 PyTorch 打交道，声明最低版本后，之后的版本都能用。vLLM 的 CUDA 算子就是这样编译的。详见[第八章](#八extern-c-与-libtorch-stable-abi)。
[^q4]: 因为动态链接器在加载时才按名字去找符号，而名字里编进了参数类型，版本或编译选项不同就可能对不上。避免的办法是保持版本一致，或者改用只依赖 C 接口的写法。详见[第四章](#四undefined-symbol复现与排查)、[第六章](#六扩展与-pytorch-的约定)和[第八章](#八extern-c-与-libtorch-stable-abi)。
