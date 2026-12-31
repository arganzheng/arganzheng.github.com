---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（10）：宏与静态注册（下）——静态初始化、自注册与代码生成"
subtitle: "Macros and Static Registration, Part 2: Static Initialization, Self-Registration and Code Generation"
tags: [C++, AI, AI-Infra]
catalog: true
date: 2026-02-08 12:00:00
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 PyTorch v2.14.0 发布于本文日期之后。

[上篇](/cpp-macros-part-1-preprocessor-and-torch-check.html)讲了宏变成什么代码：它是编译之前的文本替换。`TORCH_CHECK` 展开成一个 `if`，写在函数里，函数运行到那一行，它就执行。

有一个宏却写在所有函数的外面。它展开成什么都好办，用 `-E` 就能看到；难懂的是展开之后，没有人调用它，它怎么会执行。这一篇就讲这个宏，写自定义算子时一定会遇到它：

```cpp title="ext.cpp：注册一个算子"
TORCH_LIBRARY(myops, m) {
  m.def("scale_shift(Tensor x, float alpha, float beta) -> Tensor");
}

TORCH_LIBRARY_IMPL(myops, CPU, m) {
  m.impl("scale_shift", &scale_shift_cpu);
}
```

把它编成 `ext.so`，在 Python 里加载，算子就能用了：

```python title="加载之后直接能用"
torch.ops.load_library("ext.so")
torch.ops.myops.scale_shift(x, 2.0, 1.0)
```

奇怪的是，整个 `ext.cpp` 里没有 `main`，也没有任何一处调用这两段花括号里的代码。

- 没有人调用，`m.def` 和 `m.impl` 是什么时候运行的？[^q0]
- 代码明明编译进去了，为什么有时会报 `has no attribute 'scale_shift'`？[^q1]
- PyTorch 自己的两千多个算子，也是这样一个个写出来的吗？[^q2]

本文要回答的核心问题是：

> **`TORCH_LIBRARY` 块没有人调用，为什么会执行？什么时候会失效？[^q3]**

## 一、总览

全局变量的构造函数在 `main` 之前就会运行。把注册的代码放进构造函数，再定义一个全局变量，注册就自动完成了。这叫**自注册**，`TORCH_LIBRARY` 就是用宏把这两步包了起来。它有两种失效的情况，都和「没有人调用」有关。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：本篇主线：先弄清它为什么会执行，再看两种失效的情况，最后看 PyTorch 怎样批量生成这些代码
flowchart TB
    subgraph WHY["为什么会执行：全局变量的构造函数，在库加载时运行（第二、三章）"]
        direction TB
        C2["<b>静态初始化与自注册（第二章）</b><br/>• 全局变量的构造函数在 main 之前运行<br/>• 放在 .so 里，就在 dlopen 时运行"]
        C3["<b>TORCH_LIBRARY 展开成什么（第三章）</b><br/>• 一个全局变量加一个函数<br/>• 从 import 到 torch.ops 能找到<br/>• 三个注册宏；vLLM 的写法"]
        C2 -- "用宏包起来" --> C3
    end
    subgraph FAIL["什么时候会失效：没编进来，或者先后不对（第四、五章）"]
        direction TB
        C4["<b>目标文件被链接器丢掉（第四章）</b><br/>• 静态库只取有人引用的部分<br/>• 四种链接方式<br/>• 算子不见了，按什么顺序查"]
        C5["<b>初始化的先后没有保证（第五章）</b><br/>• 表还没建好，就有人来注册<br/>• 把表放进函数里，第一次用时才建"]
        C4 --> C5
    end
    C6["<b>代码生成（第六章）</b><br/>• 两千多个算子写在 yaml 里<br/>• 注册代码由 torchgen 生成<br/>• 在源码里怎样找到一个算子"]
    C7["<b>mini-c10 的自注册（第七章）</b><br/>• 写出注册宏，注册时记下位置"]
    C3 -- "没有人引用它会怎样" --> C4
    C5 -- "算子很多时怎么办" --> C6
    C6 -- "自己写一遍" --> C7
    classDef base fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef key fill:#fde7c8,stroke:#c98a00,color:#222
    class C2,C5,C6,C7 base
    class C3,C4 key
```

**说明**：

- **自注册**：二十行就能写出来（[第二章](#二静态初始化与自注册)）。
- **`TORCH_LIBRARY`**：看完展开结果，核心问题的前一半就清楚了（[第三章](#三torch_library-展开成什么)）。
- **目标文件被丢掉**：没有任何报错，只是算子不见了（[第四章](#四失效一目标文件被链接器丢掉)）。
- **初始化的先后**：换一下链接顺序，结果就不同（[第五章](#五失效二初始化的先后没有保证)）。
- **代码生成**：跟着 `bincount` 一个算子，看 yaml 里的几行变成了哪些文件（[第六章](#六代码生成torchgen)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 主线与章节安排 |
| 二 | 静态初始化与自注册 | 二十行的例子<br/>放进 `.so` 之后什么时候运行 |
| 三 | `TORCH_LIBRARY` | 缩小版的宏<br/>真实的展开结果<br/>三个注册宏<br/>vLLM 的写法 |
| 四 | 失效一 | 静态库怎样挑选目标文件<br/>四种链接方式<br/>哪些符号要导出<br/>算子不见了怎么查 |
| 五 | 失效二 | 跨文件的初始化顺序<br/>函数内的静态变量<br/>`Dispatcher::singleton()` |
| 六 | 代码生成 | 一个 yaml 条目生成了什么 |
| 七 | mini-c10 | 让算子文件自己注册 |
| 八 | 本文小结 | 核心问题的答案<br/>两篇合起来的总结与全过程图、配套代码 |
| 九 | 自测 | 六道题 |

Table: 本文的章节安排

## 二、静态初始化与自注册

### 1. 在 `main` 之前运行

```cpp title="ex01_self_register.cpp"
#include <cstdio>
#include <map>
#include <string>

using Fn = int (*)(int, int);

std::map<std::string, Fn>& table() {             // 第一次调用时才构造
  static std::map<std::string, Fn> t;
  return t;
}

struct Reg {
  // !ref ctor
  Reg(const char* name, Fn f) {
    table()[name] = f;
    std::printf("register %s\n", name);
  }
};

static int add(int a, int b) { return a + b; }
static int mul(int a, int b) { return a * b; }
// !ref vars +1
static const Reg r1{"add", add};
static const Reg r2{"mul", mul};

int main() {
  std::printf("main start, %zu ops\n", table().size());
  std::printf("%d\n", table().at("mul")(3, 4));
}
```

```text title="输出"
register add
register mul
main start, 2 ops
12
```

`main` 还没开始，表里已经有两个函数了。两个角色：

- [`Reg` 的构造函数](#ctor)：把名字和函数写进表里。
- [`r1` 和 `r2`](#vars)：两个全局变量。它们没有别的用处，存在的意义就是让构造函数运行一次。

![构造 r1、构造 r2、进入 main 三个时刻表的内容](/img/in-post/cpp-macros-part-2-static-registration-and-codegen-self-register.svg)

全局变量在程序启动时构造，早于 `main`。这一步叫**静态初始化**。于是每个算子的文件里写一个这样的变量，算子就自己注册了，不需要一个文件把所有算子列一遍。

`table()` 为什么写成函数，不直接用一个全局的 `std::map`？第五章讲。

### 2. 放进 `.so` 之后

把注册的代码单独编成 `plugin.so`，程序运行到一半再加载：

```cpp title="plugin/plugin.cpp"
#include <cstdio>
struct Reg { Reg(const char* name) { std::printf("register %s\n", name); } };
static const Reg r1{"add"};
static const Reg r2{"mul"};
```

```cpp title="plugin/main.cpp（节选）"
int main(int, char** argv) {
  std::printf("main start\n");
  void* handle = dlopen(argv[1], RTLD_NOW);
  std::printf("dlopen returned %s\n", handle ? "ok" : dlerror());
}
```

```text title="输出"
main start
register add
register mul
dlopen returned ok
```

![写在程序里在 main 之前运行，放在 .so 里在 dlopen 内部运行](/img/in-post/cpp-macros-part-2-static-registration-and-codegen-when-it-runs.svg)

`dlopen` 返回之前，`.so` 里的全局变量都已经构造好了。Python 的 `import` 一个扩展模块，内部就是 `dlopen`。

这些构造代码记在 `.so` 的一张**初始化表**里，Linux 上叫 `.init_array`。每个 `.cpp` 只占一项，指向一个总的函数，由它依次构造这个文件里的全局变量。用 `nm` 能看到：

```text title="nm -C plugin.so（节选，macOS）"
0000000000003f80 t __GLOBAL__sub_I_plugin.cpp
0000000000003f40 t ___cxx_global_var_init
0000000000003f60 t ___cxx_global_var_init.1
```

`__GLOBAL__sub_I_plugin.cpp` 就是那个总的函数，下面两个分别构造 `r1` 和 `r2`。

> [!NOTE] Java 经验参照：`ServiceLoader`
> 目的相同：加一个实现，不改调用方。`ServiceLoader` 去读 jar 里的 `META-INF/services` 文件，用到哪个实现才创建哪个。C++ 没有这样的清单可读，只能靠库加载时运行构造函数；而且一加载就全部注册，不管用不用。

## 三、`TORCH_LIBRARY` 展开成什么

### 1. 缩小版

给每个算子手写一个 `Reg` 变量有些啰嗦。宏能让注册代码看起来像一个普通的代码块：

```cpp title="ex02_my_library.cpp"
#include <cstdio>

struct Lib {
  void def(const char* name) { std::printf("def %s\n", name); }
};
struct Init {
  Init(void (*block)(Lib&)) { Lib lib; block(lib); }   // 构造时就调用传进来的函数
};

#define MY_LIBRARY(ns, m)                 \
  static void init_##ns(Lib&);            \
  static const Init reg_##ns(&init_##ns); \
  static void init_##ns(Lib& m)

MY_LIBRARY(myops, m) {
  m.def("foo");
}

int main() { std::printf("main\n"); }
```

```text title="输出"
def foo
main
```

用 `-E` 看它展开成什么（为了好读，加了换行）：

```cpp title="MY_LIBRARY(myops, m) { … } 的展开结果"
// !ref decl
static void init_myops(Lib&);
// !ref obj
static const Init reg_myops(&init_myops);
// !ref body +2
static void init_myops(Lib& m) {
  m.def("foo");
}
```

三样东西：

1. [声明一个函数](#decl) `init_myops`。
2. [定义一个全局变量](#obj) `reg_myops`，把函数的地址交给它。它的构造函数会调用这个函数。
3. [函数定义的开头](#body)。宏到这里就结束了，你写的花括号正好接在后面，成了函数体。

所以花括号里的代码是一个函数的函数体，由全局变量的构造函数来调用。宏的第二个参数 `m`，就是这个函数的参数名，可以随便取。

### 2. 真实的 `TORCH_LIBRARY`

```cpp title="torch/library.h"
#define TORCH_LIBRARY(ns, m)                                                   \
  static void TORCH_LIBRARY_init_##ns(torch::Library&);                        \
  static const torch::detail::TorchLibraryInit TORCH_LIBRARY_static_init_##ns( \
      torch::Library::DEF,                                                     \
      &TORCH_LIBRARY_init_##ns,                                                \
      C10_STRINGIZE(ns),                                                       \
      std::nullopt,                                                            \
      __FILE__,                                                                \
      __LINE__);                                                               \
  void TORCH_LIBRARY_init_##ns(torch::Library& m)
```

结构和 `MY_LIBRARY` 一样：声明函数，定义全局变量，留下函数定义的开头。多传的几个参数是命名空间的名字，以及文件和行号，报错时用得上。

`TorchLibraryInit` 就是那个 `Init`：

```cpp title="torch/library.h 的 TorchLibraryInit（裁短）"
class TorchLibraryInit final {
  using InitFn = void(Library&);
  Library lib_;

 public:
  TorchLibraryInit(Library::Kind kind, InitFn* fn, const char* ns,
                   std::optional<c10::DispatchKey> k, const char* file, uint32_t line)
      : lib_(kind, ns, k, file, line) {
    fn(lib_);
  }
};
```

它先造一个 `torch::Library` 对象，再调用你写的那一块。`m.def` 和 `m.impl` 是 `Library` 的成员函数，最后调用 `Dispatcher::singleton()` 的 `registerDef` 和 `registerImpl`，把 kernel 写进[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)讲过的那张表。

> [!NOTE] 进程退出时，注册会撤销
> 每次注册都会得到一个 RAII 句柄，存在 `lib_` 里。`TorchLibraryInit` 是全局变量，进程退出或库被卸载时析构，这些句柄随之析构，注册也就撤销了。所以卸载一个扩展不会在表里留下无效的函数地址。

### 3. 三个注册宏

| 宏 | 做什么 | 同一个命名空间能写几块 |
|---|---|---|
| `TORCH_LIBRARY(ns, m)` | 声明算子，`m.def`。同时宣布这个命名空间归自己 | 1 块，第二块会报错 |
| `TORCH_LIBRARY_FRAGMENT(ns, m)` | 声明算子，但不独占命名空间 | 任意多块 |
| `TORCH_LIBRARY_IMPL(ns, k, m)` | 给算子提供某个后端的实现，`m.impl` | 任意多块 |

Table: 三个注册宏的差别

后两个宏能写很多块，变量名就不能重复，用的是上篇讲的 `__COUNTER__` 加两层拼接。

不过这里有个新问题：宏里函数名要出现三次（声明、取地址、定义），三次必须是同一个编号，而 `__COUNTER__` 每写一次就加一。解决办法是再套一层，把编号当参数传进去：

```cpp title="torch/library.h（裁短）"
#define TORCH_LIBRARY_IMPL(ns, k, m) _TORCH_LIBRARY_IMPL(ns, k, m, C10_UID)

#define _TORCH_LIBRARY_IMPL(ns, k, m, uid)                                \
  static void C10_CONCATENATE(                                            \
      TORCH_LIBRARY_IMPL_init_##ns##_##k##_, uid)(torch::Library&);       \
  // ... 后面几处用的都是同一个 uid
```

`C10_UID` 就是 `__COUNTER__`，只在外层写了一次，展开成一个数之后再传给内层，所以几处的编号相同。

写在块里的 `def` 和 `impl` 还有几条规则，违反了在加载时报错：

- **`m.def` 只能写在前两种块里。** 写在 `TORCH_LIBRARY_IMPL` 里会报 `Cannot define an operator inside of a TORCH_LIBRARY_IMPL block`。
- **名字不用带命名空间。** `m.def("scale_shift(…)")` 会自动补成 `myops::scale_shift`。自己写上也可以，但必须和这一块的一致。
- **`m.impl` 可以自己带分发键。** 写成 `m.impl("foo", torch::kCPU, &foo_cpu)`，就能放在 `TORCH_LIBRARY` 块里。如果放在 `TORCH_LIBRARY_IMPL(myops, CUDA, m)` 里，两边的键对不上，会报 `Explicitly provided dispatch key … is inconsistent`。
- **哪里都没写分发键**，这个 kernel 就对所有后端有效，自动求导也由它内部调用的算子各自负责。

`TORCH_LIBRARY_IMPL(myops, CPU, m)` 里的 `CPU` 不加引号，因为宏会把它接在 `c10::DispatchKey::` 后面。

### 4. 从加载到能用

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：从 load_library 到算子可调用：dlopen 触发静态构造，TORCH_LIBRARY 宏在构造函数里向 Dispatcher 注册
flowchart TD
    A["<b>Python 侧加载</b><br/>• torch.ops.load_library('ext.so')<br/>• 或 import ext（若 ext.so 是 Python 扩展）"] --> B["ctypes.CDLL / dlopen"]
    B --> C["<b>动态加载器 ld.so</b><br/>• 映射 ext.so<br/>• 解析依赖（libtorch_cpu.so 等）"]
    C --> D["<b>执行 ext.so 的 .init_array：</b><br/>每个 static 对象的构造函数"]
    D --> E["<b>TorchLibraryInit 构造函数</b><br/>→ torch::Library 构造函数 → registerLibrary('myops')"]
    E --> F["<b>调用 TORCH_LIBRARY_init_myops(m)</b><br/>→ m.def(...) → Dispatcher::registerDef"]
    D --> G["<b>TorchLibraryInit（IMPL）构造函数</b><br/>→ TORCH_LIBRARY_IMPL_init_myops_CPU_0(m)<br/>→ m.impl(...) → Dispatcher::registerImpl"]
    F --> H["Dispatcher 的 OperatorEntry 表里<br/>多了一行 myops::scale_shift"]
    G --> H
    H --> I["<b>Python: torch.ops.myops.scale_shift</b><br/>_OpNamespace.__getattr__<br/>→ torch._C._jit_get_operation('myops::scale_shift')<br/>→ 查 Dispatcher"]
```

最后一步要注意：`torch.ops.myops.scale_shift` 不是加载时放到 Python 对象上的，而是**第一次访问这个属性时，才拿着名字去 Dispatcher 里查**。所以写错名字、没加载库，报的都是同一种错：`'_OpNamespace' 'myops' object has no attribute 'scale_shift'`。

### 5. vLLM 的写法

vLLM 的 CUDA 算子用的是另一套同结构的宏，名字前面多了 `STABLE_`：

```cpp title="vLLM csrc/torch_bindings.cpp（裁短）"
STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  // ...
  ops.def(
      "vocab_parallel_embedding(Tensor! out, Tensor input_ids, Tensor weight,"
      // ... 其余 5 个 int 参数
      ") -> ()");
  // ...
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
  // ...
  ops.impl("vocab_parallel_embedding", TORCH_BOX(&vocab_parallel_embedding));
  // ...
}

REGISTER_EXTENSION(_C_stable_libtorch)
```

- 展开后同样是一个全局变量加一个函数。区别在于它只通过一组 C 语言的接口和 PyTorch 打交道，编译一次，能配多个版本的 PyTorch 使用。[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)会讲。
- `TORCH_BOX` 把函数包装成 boxed 的 kernel，因为跨版本时只有这一种签名是固定的。
- 最后一行 `REGISTER_EXTENSION` 生成一个空的 Python 模块，让 `import vllm._C_stable_libtorch` 不报错。模块里什么也没有，真正的注册在 `import` 内部的 `dlopen` 时就做完了。

有些算子在 `torch_bindings.cpp` 里只有 `def`，旁边一行注释 `conditionally compiled so impl registration is in source file`。它们的 `.cu` 文件不是每次都编译，所以 `impl` 写在各自的 `.cu` 里：没有编进来，就不注册，也不会有找不到符号的链接错误。在绑定文件里找不到实现时，拿算子名到 `csrc/` 下再搜一次。

### 6. 其他用同样写法的地方

「宏定义一个全局变量，由构造函数去注册」在 PyTorch 里到处都有，只是注册的东西和表不同：

| 宏 | 注册什么 | 按什么查 |
|---|---|---|
| `TORCH_LIBRARY`、`TORCH_LIBRARY_IMPL` | 算子和它的 kernel | 算子名加分发键 |
| `REGISTER_DISPATCH` | 同一个 kernel 的 CPU 各指令集版本和 GPU 版本 | 设备、指令集 |
| `REGISTER_ALLOCATOR` | 内存分配器 | 设备 |
| `C10_REGISTER_GUARD_IMPL` | 切换设备和 stream 的实现 | 设备 |
| `C10_REGISTER_CLASS` | 任意一个类的创建函数 | 字符串 |

Table: PyTorch 里几种自注册的宏

遇到没见过的 `XXX_REGISTER_…`，先找两样东西：它把内容存进了哪张表，谁来查这张表。

## 四、失效一：目标文件被链接器丢掉

### 1. 静态库只取有人引用的部分

[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)讲过静态库：`.a` 是一包 `.o`，链接器只取出能解决「缺少的符号」的那几个。

自注册的文件恰好没有人引用。kernel 在匿名命名空间里，注册用的变量是 `static`，外面看不到任何名字。链接器于是认为它没用，跳过：

```mermaid
%% 图：链接器从静态库里只取被引用的目标文件：靠静态注册器生效的 add.o 没有被引用的符号，被整个丢掉
flowchart TB
    M["<b>main.o</b><br/>U Dispatcher::singleton()"] --> LK{"链接器在 libops.a 里<br/>找能解决 U 的目标文件"}
    subgraph A["libops.a"]
        direction LR
        D["<b>Dispatcher.o</b><br/>T Dispatcher::singleton()"]
        K["<b>add.o</b><br/>kernel 与注册器全是内部链接"]
    end
    A --> LK
    LK -->|"Dispatcher.o 能解析 U：取出"| IN["Dispatcher.o 进入可执行文件"]
    LK -->|"add.o 没有符号被引用：跳过"| OUT["add.o 不进入，.init_array 里没有它的注册器"]
    OUT --> R["运行时注册表里没有 add，编译、链接都不报错"]
    LK -.->|"加 --whole-archive / -force_load"| ALL["libops.a 里所有 .o 都进入，注册器照常运行"]
```

编译成功，链接成功，算子却不在表里。

### 2. 四种链接方式

拿第七章的 mini-c10 实测，同一批 `.o`，用四种方式链接：

| 方式 | 命令（略去无关的部分） | 注册了几个算子 |
|---|---|---|
| A. 直接链接所有 `.o` | `c++ main.o *.o` | 2 |
| B. 打成静态库 | `c++ main.o libminic10.a` | **0** |
| C. 静态库，要求全部保留 | `c++ main.o -Wl,--whole-archive libminic10.a -Wl,--no-whole-archive` | 2 |
| D. 动态库 | `c++ main.o libminic10.so` | 2 |

Table: 四种链接方式的结果（macOS 上方式 C 的选项是 -Wl,-force_load,libminic10.a）

```text title="方式 B 的输出（节选）"
1. main starts, 0 operators registered
4. check failed: it != ops_.end() && !it->second.def_at.empty(). unknown operator add, is the library that registers it linked in?
```

逐步看链接器在方式 B 和方式 C 里各取了什么：

{% include anim.html name="cpp-macros-part-2-static-registration-and-codegen-link-scan-steps" title="链接 mini-c10 静态库的逐步演示：方式 B 跳过注册代码，方式 C 全部保留" %}

动态库没有这个问题：做成 `.so` 时，所有 `.o` 都已经放进去了，加载时整个载入。`pip` 装的 PyTorch、vLLM 都是动态库，所以平时碰不到；自己用静态的 libtorch 编一个独立程序时才会遇到。PyTorch 的 `TorchConfig.cmake` 已经为静态库 `torch`、`torch_cpu`、`torch_cuda`、`c10_cuda` 加好了方式 C 的选项。

### 3. 哪些符号要导出

编译库时常加 `-fvisibility=hidden`，让符号默认只在库内可见（见[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)）。要给别的库用的，就得标出来。PyTorch 每个库有一个这样的宏：

```cpp title="torch/headeronly/macros/Export.h（裁短，只留 Linux / macOS 的分支）"
#define C10_EXPORT __attribute__((__visibility__("default")))
#define C10_HIDDEN __attribute__((__visibility__("hidden")))
#define C10_IMPORT C10_EXPORT

#ifdef C10_BUILD_MAIN_LIB
#define C10_API C10_EXPORT        // 正在编译 libc10 自己
#else
#define C10_API C10_IMPORT        // 别人在用 libc10
#endif
```

`C10_API`、`TORCH_API` 在 Linux 上两边都是「导出」。分成 `EXPORT` 和 `IMPORT` 是给 Windows 用的，那里两边必须写不同的关键字。

自注册的代码里，哪些要导出？

- **注册用的变量和函数：不用。** 它们靠初始化表运行，不靠别人按名字来找。
- **注册表和 `torch::Library`：要。** 扩展要调用它们，所以源码里写的是 `class TORCH_API Library`。
- **跨库抛出的异常类：要。** 所以有 `class C10_API Error`。

> [!NOTE] 异常类没有导出会怎样
> `catch` 要靠类的类型信息来判断对不对得上。如果这个类的成员全写在头文件里，又没有导出，两个库就各有一份类型信息，在 macOS 上会接不住，程序直接终止。如果有成员写在 `.cpp` 里，像 `c10::Error` 那样，没导出时链接就会报 `typeinfo for …` 找不到。

### 4. 算子不见了，按什么顺序查

Python 报 `has no attribute`，按下面的顺序查：

```bash title="四步排查"
# 1. 库加载了吗？
python -c "import torch; torch.ops.load_library('ext.so'); print(torch.ops.loaded_libraries)"

# 2. 注册代码在库里吗？没有输出，说明 .o 被丢掉了，或者根本没有编译进来
nm -C ext.so | grep TORCH_LIBRARY

# 3. 它找得到 torch::Library 吗？应该有带 U 的行，表示要从 libtorch_cpu.so 里找
nm -C ext.so | grep " U .*torch::Library::"

# 4. 依赖的 libtorch_cpu.so 是现在 Python 用的那一份吗？
ldd ext.so | grep torch_cpu
```

不是找不到算子，而是加载时就报错的，常见的有两种：

- **`libc10.so: cannot open shared object file`**：直接 `import` 扩展，却没有先 `import torch`。扩展依赖的 `libc10.so` 等在 torch 的安装目录里，系统不会去那里找；先 `import torch`，这些库就已经加载好了。
- **`Only a single TORCH_LIBRARY can be used to register the namespace myops`**：同一个命名空间注册了两次。报错末尾会列出两次注册各在哪个文件的哪一行。如果是同一个位置，说明同一个扩展被加载了两遍，比如安装目录和源码目录里各有一份 `.so`。

第 3 步查的是 `torch::Library`，不是 `Dispatcher`。只用 `TORCH_LIBRARY` 的扩展并不直接调用 Dispatcher，中间隔着 `libtorch_cpu.so` 里的 `Library`：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：Dispatcher 单例：两个扩展都经过 libtorch_cpu.so 里的 torch::Library，注册进同一个对象
flowchart TB
    subgraph extA["ext_a.so"]
        IA["TorchLibraryInit 的构造函数"]
    end
    subgraph extB["ext_b.so"]
        IB["TorchLibraryInit 的构造函数"]
    end
    subgraph core["libtorch_cpu.so"]
        direction TB
        LIB["<b>torch::Library</b><br/>构造函数、_def、_impl<br/>TORCH_API，导出"]
        S["<b>Dispatcher::singleton()</b><br/>内联函数<br/>static Dispatcher&amp; s"]
        RS["<b>Dispatcher::realSingleton()</b><br/>C10_EXPORT，定义在 Dispatcher.cpp"]
        OBJ["<b>static Dispatcher _singleton</b><br/>第一次调用 realSingleton() 时构造"]
        LIB --> S
        S -->|"第一次经过时调用，之后直接读 s"| RS
        RS --> OBJ
    end
    IA -->|"跨库调用"| LIB
    IB -->|"跨库调用"| LIB
```

## 五、失效二：初始化的先后没有保证

### 1. 换一下链接顺序，结果就不同

同一个 `.cpp` 里的全局变量，按写的顺序初始化。**不同 `.cpp` 之间的先后，C++ 没有规定。**

```cpp title="order/registry.cpp"
#include "registry.h"
int initial() { return 0; }
int num_ops = initial();               // 要运行一段代码才有初值：动态初始化
int& num_ops_fn() {
  static int n = initial();            // 第一次调用时才初始化
  return n;
}
```

```cpp title="order/ops.cpp"
#include "registry.h"
struct Reg { Reg() { ++num_ops; ++num_ops_fn(); } };
static const Reg r1, r2;
```

`main` 打印两个计数。只交换链接时两个文件的先后：

```text title="两种链接顺序的输出"
registry.cpp ops.cpp -> global: 2 ops, function static: 2 ops
ops.cpp registry.cpp -> global: 0 ops, function static: 2 ops
```

第二行里，`ops.cpp` 先初始化，把全局的 `num_ops` 加到了 2；接着轮到 `registry.cpp`，`num_ops = initial()` 又把它写回 0。注册过的内容没了。

如果换成 `std::map`，后果更严重：往一个还没构造的表里插入，程序多半在 `main` 之前就崩溃了。

程序刚启动或者刚 `import` 就段错误，可以用 `gdb` 看调用栈。栈里有 `_GLOBAL__sub_I_ops.cpp` 这样的一层，就说明崩在 `ops.cpp` 的全局变量初始化里。

### 2. 把表放进函数里

`num_ops_fn()` 两次都是 2。函数里的 `static` 变量，第一次执行到这一行时才初始化。谁先来注册，谁就触发初始化，所以不会用到没建好的表。

第二章的 `table()` 就是这样写的。逐步看两种写法的内存：

{% include anim.html name="cpp-macros-part-2-static-registration-and-codegen-init-order-steps" title="foo.o 先初始化时全局 g_registry 的内存，与改成函数内静态 registry() 后 guard 变量的逐步演示" %}

它还保证多个线程同时第一次调用时，也只初始化一次：

```cpp title="ex03_once.cpp（节选）"
struct Table { Table() { std::printf("Table()\n"); } };
Table& table() { static Table t; return t; }     // 造一个对象，只造一次

std::once_flag flag;
void load() { std::printf("load()\n"); }         // 跑一个函数，只跑一次

void work() {
  table();
  std::call_once(flag, load);
}
```

```text title="两个线程各调用一次 work() 的输出"
Table()
load()
```

`std::call_once` 用于没有对象、只想让一段代码运行一次的场合。

> [!NOTE] 看着像泄漏的 new
> 有的注册表写成 `static Registry* registry = new Registry();`，全程没有 `delete`，比如 `c10/util/Registry.h`。这是故意的。全局变量退出时也要析构，不同文件之间谁先析构同样不好控制，表先没了，后析构的对象再去用它就会出错。不析构就没有这个问题，内存在进程结束时由操作系统收回。

### 3. `Dispatcher::singleton()`

PyTorch 的 Dispatcher 用的就是这个写法，只是分成了两层：

```cpp title="Dispatcher.cpp 与 Dispatcher.h（裁短）"
// Dispatcher.cpp：真正的对象在这里
C10_EXPORT Dispatcher& Dispatcher::realSingleton() {
  static Dispatcher _singleton;
  return _singleton;
}

// Dispatcher.h：每次调用算子都要经过，所以写成内联的
C10_ALWAYS_INLINE static Dispatcher& singleton() {
  static Dispatcher& s = realSingleton();
  return s;
}
```

为什么不把 `_singleton` 直接写在头文件里？那样每个包含这个头文件的 `.so` 都可能各有一份，注册进这一份的算子，在另一份里就查不到。现在真正的对象只在 `libtorch_cpu.so` 里有一个，头文件里那个 `s` 只是引用，有几份都指向同一个对象。

### 4. `def` 和 `impl` 谁先到都行

算子的声明和实现常常在不同的文件甚至不同的库里，谁先注册也没有保证。Dispatcher 的办法是都接受：谁先到，谁就按名字建一个空的表项，另一个到了再补上。

| 到达顺序 | 第一次注册之后 | 第二次注册之后 |
|---|---|---|
| `def` 先、`impl` 后 | 有声明，CPU 那格是空的 | 有声明，CPU 那格有 kernel |
| `impl` 先、`def` 后 | 没有声明，CPU 那格有 kernel | 有声明，CPU 那格有 kernel |

Table: def 与 impl 两种到达顺序下表项的状态

> [!NOTE] 注册代码里只做注册
> 这时 `main` 还没开始，出了异常没有人接，程序会直接终止。所以注册块里只写 `def` 和 `impl`，不要初始化 CUDA、读文件或启动线程。

## 六、代码生成：`torchgen`

### 1. 一个算子写在一处

PyTorch v2.14.0 有 2585 个内置算子条目，每个都需要 C++ 接口、`Tensor` 的方法、注册代码等十几处代码。这些代码规律一致，宏却做不到：宏不能读外部文件，也不能决定往哪个文件里写。

所以算子的声明写在一个 yaml 里，构建时由 Python 程序 `torchgen` 生成 C++ 代码：

```yaml title="aten/src/ATen/native/native_functions.yaml 里的 bincount"
- func: bincount(Tensor self, Tensor? weights=None, SymInt minlength=0) -> Tensor
  variants: function, method
  dispatch:
    CPU: _bincount_cpu
    CUDA: _bincount_cuda
    MPS: _bincount_mps
    XPU: _bincount_xpu
  tags: dynamic_output_shape
  autogen: bincount.out
```

| 字段 | 含义 |
|---|---|
| `func` | 算子的声明，和 `m.def("…")` 里的字符串是同一种写法 |
| `variants` | 生成函数 `at::bincount(x)`，还是方法 `x.bincount()`，或者都要 |
| `dispatch` | 每个后端由哪个 C++ 函数实现 |
| `autogen` | 顺便生成一个 `out=` 的版本 |

Table: native_functions.yaml 的主要字段

人只需要写这几行，再写 `_bincount_cpu` 这样的实现函数。实现函数就是普通的 C++ 函数，没有任何宏。

### 2. 生成了什么

```mermaid
%% 图：一个 native_functions.yaml 条目生成了什么：torchgen 产出的头文件、注册文件与 wrapper
flowchart LR
    Y["<b>native_functions.yaml</b><br/>- func: bincount(...)<br/>dispatch: CPU: _bincount_cpu"] --> G[torchgen/gen.py]
    G --> F["<b>Functions.h / ops/bincount.h</b><br/>公开 C++ API：at::bincount(...)"]
    G --> O["<b>Operators.h / Operators_N.cpp</b><br/>at::_ops::bincount::call → Dispatcher"]
    G --> S["<b>RegisterSchema.cpp</b><br/>TORCH_LIBRARY(aten, m) { m.def(...) }"]
    G --> R["<b>RegisterCPU.cpp</b><br/>wrapper_CPU__bincount + TORCH_LIBRARY_IMPL(aten, CPU, m)"]
    G --> N["<b>NativeFunctions.h / ops/bincount_native.h</b><br/>声明 at::native::_bincount_cpu"]
    G --> T["<b>core/TensorBody.h</b><br/>Tensor::bincount() 方法"]
    H["<b>SummaryOps.cpp（手写）</b><br/>at::native::_bincount_cpu"] -.被 R 调用.-> R
```

下面是对 v2.14.0 实际运行 `torchgen` 得到的代码，只取和 `bincount` 有关的几行。

声明，就是一个 `m.def`：

```cpp title="RegisterSchema.cpp（生成，节选）"
TORCH_LIBRARY(aten, m) {
  // ...
  m.def("bincount(Tensor self, Tensor? weights=None, SymInt minlength=0) -> Tensor", tags_20);
  // ...
}
```

CPU 的实现，是一个包装函数加一个 `m.impl`：

```cpp title="RegisterCPU_*.cpp（生成，节选）"
at::Tensor wrapper_CPU__bincount(const at::Tensor & self, const ::std::optional<at::Tensor> & weights, c10::SymInt minlength) {
  // No device check
  // DeviceGuard omitted
  return at::native::_bincount_cpu(self, weights, minlength.guard_int(__FILE__, __LINE__));
}
// ...
TORCH_LIBRARY_IMPL(aten, CPU, m) {
    m.impl("bincount",
TORCH_FN(wrapper_CPU__bincount));
}
```

**内置算子用的也是 `TORCH_LIBRARY`，和你写的扩展没有区别。** 命名空间是 `aten`，写它的人换成了程序。

用户调用的接口：

```cpp title="ops/bincount.h（生成，节选）"
inline at::Tensor bincount(const at::Tensor & self, const ::std::optional<at::Tensor> & weights={}, int64_t minlength=0) {
    return at::_ops::bincount::call(self, weights, minlength);
}
```

### 3. 一次调用经过哪些代码

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：一次 at::bincount 调用穿过的生成代码与手写代码
flowchart TB
    U1["用户代码：at::bincount(x)"] --> FN["<b>Functions.h（生成）</b><br/>inline at::bincount：补默认参数后转调"]
    U2["用户代码：x.bincount()"] --> TBODY["<b>core/TensorBody.h（生成）</b><br/>inline Tensor::bincount：转调"]
    FN --> OPS["<b>Operators_N.cpp（生成）</b><br/>• at::_ops::bincount::call<br/>• 首次调用时 findSchemaOrThrow 取句柄，存进 static auto op"]
    TBODY --> OPS
    OPS --> DISP["<b>c10::Dispatcher::call（手写）</b><br/>• 按参数的 DispatchKeySet 在 OperatorEntry 里查 kernel<br/>• 表项在加载时由 RegisterSchema.cpp 的 m.def 与 RegisterCPU.cpp 的 m.impl 填好"]
    DISP --> WRAP["<b>RegisterCPU.cpp（生成）</b><br/>wrapper_CPU__bincount：把 SymInt 转成 int64_t"]
    WRAP --> KERN["<b>SummaryOps.cpp（手写）</b><br/>at::native::_bincount_cpu：真正的计算"]
    classDef gen fill:#eef4fb,stroke:#5b8fd6;
    classDef hand fill:#fdf3e3,stroke:#c98a2b;
    class FN,TBODY,OPS,WRAP gen;
    class U1,U2,DISP,KERN hand;
```

蓝色是生成的，橙色是手写的。普通 tensor 在到达 CPU 的 kernel 之前，还会先经过 Autograd 的 kernel，图里略去。

Autograd 的 kernel 也是生成的，用的是另一份声明 `tools/autograd/derivatives.yaml`，里面写着每个算子的反向公式：

```yaml title="tools/autograd/derivatives.yaml（mul.Tensor，节选）"
- name: mul.Tensor(Tensor self, Tensor other) -> Tensor
  self: mul_tensor_backward(grad, other, self.scalar_type())
  other: mul_tensor_backward(grad, self, other.scalar_type())
```

想知道一个算子的梯度怎么算，在这里搜它的名字。

### 4. 在源码里找一个算子

生成的文件在 `build/` 里，源码仓库里搜不到。找 `at::foo` 的实现，从 yaml 出发：

1. 在 `native_functions.yaml` 里搜 `- func: foo`。
2. 看 `dispatch` 下面 CPU 对应的函数名，比如 `_foo_cpu`。
3. 在 `aten/src/ATen/native/` 下搜这个函数名。

有的条目在第 2 步会卡住：`dispatch` 里没有 `CPU`，却多了一行 `structured_delegate`。`mul` 就是这样：

```yaml title="aten/src/ATen/native/native_functions.yaml（裁短）"
- func: mul.Tensor(Tensor self, Tensor other) -> Tensor
  structured_delegate: mul.out
  # ...
- func: mul.out(Tensor self, Tensor other, *, Tensor(a!) out) -> Tensor(a!)
  structured: True
  dispatch:
    CPU, CUDA, MPS, MTIA, XPU: mul_out
    # ...
```

`mul(a, b)`、`a.mul_(b)`、`mul(a, b, out=c)` 只差结果放在哪里，计算是同一份，所以都指向 `mul.out`。`structured: True` 表示这个算子拆成两个函数来写：

```cpp title="aten/src/ATen/native/BinaryOps.cpp"
TORCH_META_FUNC2(mul, Tensor) (
  const Tensor& self, const Tensor& other
) {
  build_borrowing_binary_op(maybe_get_output(), self, other);
}

TORCH_IMPL_FUNC(mul_out) (
  const Tensor& self, const Tensor& other, const Tensor& result
) {
  mul_stub(device_type(), *this);
}
```

- **meta 函数**只算输出的形状和 dtype，不碰数据。
- **impl 函数**拿到准备好的 `result`，往里面填数。这里转给了上篇见过的 `mul_stub`。

中间分配内存的代码由 torchgen 生成。所以遇到 `structured_delegate`，先顺着它找到 `structured: True` 的条目，再搜 `TORCH_IMPL_FUNC(函数名)`。

想看生成的头文件，不用自己编译，`pip` 装的包里就有，在 `torch/include/ATen/` 下。`RegisterCPU_*.cpp` 这类源文件不在包里，可以在 PyTorch 源码目录单独运行生成器，不用编译 PyTorch：

```bash title="只运行 torchgen"
pip install pyyaml typing-extensions
python -m torchgen.gen -s aten/src/ATen -d /tmp/aten-out --per-operator-headers
```

生成用的模板在 `aten/src/ATen/templates/`。

> [!NOTE] 加算子时常见的链接错误
> yaml 里写了 `CPU: _bincount_cpu`，却忘了写这个函数，链接时会报 `undefined reference to at::native::_bincount_cpu`，位置在生成的 `RegisterCPU_*.cpp` 里。看到报错在自己没写过的文件里，回去核对 yaml 和函数名。
>
> 函数写了、名字也对，仍报这个错，多半是参数类型不一致：C++ 把签名也编进符号名里，`int` 和 `int64_t` 就是两个函数。对照生成的 `ATen/ops/bincount_native.h`，那里有它要的声明。

> [!NOTE] Java 经验参照：protobuf 的代码生成
> 和 `.proto` 加 `protoc` 是同一种做法：声明写在单独的文件里，由外部程序在编译之前生成源码，结果放在构建目录里，不提交进仓库。

## 七、mini-c10：让算子文件自己注册

[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)的 mini-c10 要在 `main` 里先调 `register_add()` 和 `register_mul()`。现在去掉它们。

### 1. 注册宏

```cpp title="minic10/library.h（节选）"
// 它的构造函数运行用户写的那个块。对照 torch::detail::TorchLibraryInit
struct LibraryInit {
  LibraryInit(void (*block)(Library&), const char* file, int line, DispatchKey key) {
    Library lib(file, line, key);
    block(lib);
  }
};

#define MINI_LIBRARY_BLOCK(fn, obj, KEY, m)                                             \
  static void fn(minic10::Library&);                                                    \
  static const minic10::LibraryInit obj(&fn, __FILE__, __LINE__, minic10::DispatchKey::KEY); \
  static void fn(minic10::Library& m)
```

和 `MY_LIBRARY` 一样的三行。`MINI_LIBRARY(m)` 和 `MINI_LIBRARY_IMPL(KEY, m)` 用它展开，名字里带上行号，避免重复。

### 2. 算子文件

```cpp title="minic10/ops/RegisterSchema.cpp"
MINI_LIBRARY(m) {
  m.def("add");
  m.def("mul");
}
```

```cpp title="minic10/ops/add.cpp 的末尾"
MINI_LIBRARY_IMPL(CPU, m) { m.impl("add", &add_cpu); }
MINI_LIBRARY_IMPL(Meta, m) { m.impl("add", &add_meta); }
```

以后加一个算子，只要加一个 `.cpp`，不用改任何已有的函数。

### 3. 注册时记下位置

每次注册都带着文件和行号。同一格注册两次，就能说清是哪两处冲突：

```cpp title="minic10/dispatch/Dispatcher.cpp（节选）"
void Dispatcher::registerImpl(const std::string& name, DispatchKey key, KernelFunction kernel,
                              const std::string& at) {
  OperatorEntry& entry = ops_[name];           // 没有就新建：impl 可能比 def 先到
  const size_t i = static_cast<size_t>(key);
  MINI_CHECK(!entry.table[i].isValid(), name, " on ", toString(key), " registered twice: ",
             entry.impl_at[i], " and ", at);
  // ...
}
```

### 4. 运行

```text title="输出"
1. main starts, 2 operators registered
2. add: 7
   mul: 10
3. add on Meta: numel = 20
4. check failed: !entry.table[i].isValid(). add on CPU registered twice: minic10/ops/add.cpp:36 and demo.cpp
  at minic10/dispatch/Dispatcher.cpp:31
```

`main` 里没有一行注册代码，表里已经有两个算子。第四章的四种链接方式，用 `check.sh` 可以自己跑一遍。

## 八、本文小结

### 1. 本篇：没有人调用的代码为什么会执行

**`TORCH_LIBRARY` 块没有人调用，为什么会执行？** 宏把它变成了一个函数，又定义了一个全局变量，变量的构造函数会调用这个函数。全局变量在程序启动时构造；放在 `.so` 里，就在加载时构造。

**什么时候会失效？**

1. **放进静态库**。没有人引用这个目标文件，链接器会把它丢掉，而且不报错。用动态库，或者加 `--whole-archive`。
2. **依赖了另一个文件里的全局变量**。跨文件的初始化没有先后保证。把它放进函数里，第一次用到时再构造。

### 2. 两篇合起来：从一行宏到能调用的算子

**源码里的一行宏，最后变成了什么代码，又在什么时候运行？** 把两篇讲过的宏放在一起看：

| 宏 | 展开成什么 | 什么时候运行 |
|---|---|---|
| X-macro（[上篇第三章](/cpp-macros-part-1-preprocessor-and-torch-check.html#三一张表展开多次x-macro)） | 枚举、`switch` 的分支等几段代码 | 枚举只在编译时用；函数里的代码，调用时运行 |
| `#ifdef`（[上篇第四章](/cpp-macros-part-1-preprocessor-and-torch-check.html#四条件编译)） | 留下其中一段，去掉另一段 | 去掉的那段不会编译，更不会运行 |
| `TORCH_CHECK`（[上篇第五章](/cpp-macros-part-1-preprocessor-and-torch-check.html#五torch_check)） | 一个 `if`，条件不成立就抛异常 | 函数运行到这一行时 |
| `TORCH_LIBRARY`（[第三章](#三torch_library-展开成什么)） | 一个函数，加一个全局变量 | 库加载时，由全局变量的构造函数调用 |

Table: 两篇讲过的宏，展开成什么，什么时候运行

前三种读的时候只要弄清展开结果；最后一种还要追到链接和加载。一个算子从源码里的一行宏，到能在 Python 里调用，全过程是这样的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：一个算子从注册宏到进入 Dispatcher 算子表的全过程
flowchart TB
    YAML["<b>native_functions.yaml</b><br/>PyTorch 内置算子，每个算子一个条目"]
    HAND["<b>手写的算子源文件</b><br/>• TORCH_LIBRARY(myops, m) #123; m.def(...) #125;<br/>• TORCH_LIBRARY_IMPL(myops, CPU, m) #123; m.impl(...) #125;"]
    GEN["<b>生成的 RegisterSchema.cpp、RegisterCPU.cpp</b><br/>内容同样是 TORCH_LIBRARY、TORCH_LIBRARY_IMPL 块"]
    TU["<b>翻译单元</b><br/>• 一个 static const TorchLibraryInit 对象<br/>• 一个以用户花括号为函数体的初始化函数"]
    OBJ["<b>目标文件 .o</b><br/>初始化表 .init_array 里记着这个对象的构造代码"]
    SO["<b>动态库 .so 或可执行文件</b><br/>各目标文件的初始化表合并成一张"]
    CTOR["<b>TorchLibraryInit 的构造函数</b><br/>构造 torch::Library，调用初始化函数，执行 m.def、m.impl"]
    DISP["<b>Dispatcher::singleton() 的算子表</b><br/>每个算子一个 OperatorEntry：schema 加各 DispatchKey 的 kernel"]
    PY["<b>torch.ops.myops.scale_shift</b><br/>第一次访问时按 myops::scale_shift 查表"]
    YAML -- "torchgen 在构建时生成" --> GEN
    HAND -- "预处理器展开宏、按平台裁剪" --> TU
    GEN -- "预处理器展开宏" --> TU
    TU -- "编译：为静态对象生成初始化代码" --> OBJ
    OBJ -- "链接：静态库会丢掉没被引用的 .o" --> SO
    SO -- "dlopen 或 import：加载器执行 .init_array" --> CTOR
    CTOR -- "registerDef、registerImpl" --> DISP
    PY -- "查询" --> DISP
```

遇到陌生的宏，先用 `-E` 看它变成了什么；展开后是一个全局变量，再查它所在的目标文件有没有链接进去、库有没有加载。前一步用上篇的办法，后两步用本篇的办法。

**配套代码**：小例子在 [`cpp-for-ai-infra/10-macros-2/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/10-macros-2)，`./run.sh` 编译、运行并核对输出；这一步的 mini-c10 在 [`mini-c10/10-self-register/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/mini-c10/10-self-register)。

## 九、自测

1. `TORCH_LIBRARY(myops, m) { … }` 后面的花括号，展开之后是什么？

   <details markdown="1"><summary>答案</summary>

   是函数 `TORCH_LIBRARY_init_myops` 的函数体。宏展开的最后一行是这个函数定义的开头，花括号正好接上。

   </details>

2. 两个 `.cpp` 里都写了 `TORCH_LIBRARY(myops, m)`，会怎样？

   <details markdown="1"><summary>答案</summary>

   能编译，也能链接，因为变量和函数都是 `static`。加载时第二个注册命名空间会报错。应该保留一个，其余改成 `TORCH_LIBRARY_FRAGMENT`。

   </details>

3. 扩展编译时加了 `-fvisibility=hidden`，没有给注册代码加任何导出标记，算子还能用吗？

   <details markdown="1"><summary>答案</summary>

   能。注册用的全局变量靠初始化表运行，不需要被别人按名字找到。

   </details>

4. 用静态的 libtorch 编了一个程序，`at::add` 能链接，运行时却报找不到算子。先怀疑什么？

   <details markdown="1"><summary>答案</summary>

   注册代码所在的 `.o` 被链接器丢掉了。检查链接命令里 `libtorch_cpu.a` 有没有加 `--whole-archive`，或者改用 `find_package(Torch)` 给出的 `TORCH_LIBRARIES`。

   </details>

5. 下面的代码有什么隐患？

   ```cpp title="两个文件里的全局变量"
   // config.cpp
   std::string default_device = "cuda";
   // ops.cpp
   extern std::string default_device;
   static const std::string cache_key = default_device + ":0";
   ```

   <details markdown="1"><summary>答案</summary>

   `ops.cpp` 如果先初始化，`default_device` 还没有构造，读它是未定义行为。把 `default_device` 改成返回函数内静态变量的函数；或者用 `constexpr const char*`，它在编译时就有值，没有先后问题。

   </details>

6. 想看 `at::cumsum` 在 CPU 上的实现，怎么找？

   <details markdown="1"><summary>答案</summary>

   在 `native_functions.yaml` 里搜 `func: cumsum`，看 `dispatch` 里 CPU 对应的函数名，再到 `aten/src/ATen/native/` 下搜它。有的条目写着 `structured_delegate`，表示实现写在它指向的那个条目里，顺着再找一次。

   </details>

[^q0]: 库加载时。宏定义了一个全局变量，它的构造函数会调用花括号里的代码，而全局变量在 `dlopen` 返回之前就会构造好。详见[第二章](#二静态初始化与自注册)。
[^q1]: 可能是库没有加载、名字写错，也可能是静态库里的目标文件没有人引用，被链接器丢掉了。详见[第四章](#四失效一目标文件被链接器丢掉)。
[^q2]: 不是。声明写在 `native_functions.yaml` 里，注册代码由 `torchgen` 在构建时生成，用的是同样的 `TORCH_LIBRARY`。详见[第六章](#六代码生成torchgen)。
[^q3]: 宏把它变成一个函数，由全局变量的构造函数调用，程序启动或加载 `.so` 时运行。放进静态库会被丢掉，依赖别的文件里的全局变量会因为先后顺序出错。详见[第八章](#八本文小结)。
