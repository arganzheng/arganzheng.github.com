---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（02）：编译模型——从一个 .cpp 到可加载的 .so"
subtitle: "The Compilation Model: From a .cpp to a Loadable .so"
tags: [C++, AI, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-02-03
---

`import torch` 会加载一个编译好的文件 `_C.cpython-312-x86_64-linux-gnu.so`，把它当成 Python 模块 `torch._C`。这是 Python 系列[《模块与导入系统》](/python-modules-and-the-import-system.html)讲过的扩展模块：解释器打开这个文件，找到里面名叫 `PyInit__C` 的函数，调用它，返回值就是模块对象。

这个模块的全部 C 源码只有 15 行，在 `torch/csrc/stub.c`。去掉和导出有关的标记，剩下的是：

```c title="torch/csrc/stub.c 的主干（省去导出标记，全文见第五章）"
#include <Python.h>

extern PyObject* initModule(void);

PyObject* PyInit__C(void) {
  return initModule();
}
```

Python 调 `PyInit__C`，它转手调 `initModule`，就这么多（`PyObject*` 是指向 Python 对象的指针）。这几行引出四个问题：

- `initModule` 在这里只有一行，没有函数体。编译器怎么知道函数体在哪？[^q0]
- 函数名为什么一定是 `PyInit__C`，Python 又是怎么在 `.so` 里找到它的？[^q1]
- 省去的导出标记 `visibility("default")` 是什么？去掉它还能 `import` 吗？[^q2]
- `.so` 里没有 `initModule` 的代码，运行时怎样接上它？[^q3]

它们都不是 PyTorch 的问题，而是 C++ 的**编译模型**：源文件怎样变成机器码，几个文件怎样拼成一个程序或一个库。读 PyTorch、编译 vLLM 或自己写扩展时，碰到的报错有一大半出在这里，而且报错的那一行往往没有写错。

本文要回答的核心问题是：

> **一个 `.cpp` 经过哪几步变成能加载的 `.so`？报错时，怎样判断出在哪一步、先查什么？[^q4]**

读本文需要认识指针、引用和类的基本写法，见[《读 C++ 源码需要的语法》](/cpp-syntax-for-reading-source.html)。

## 一、总览

本文顺着一个 `.cpp` 变成 `.so`、再被加载的过程来讲。先用三个小文件把全过程走一遍，再回头讲其中几处最容易出错的规则：什么写进 `.h`、什么写进 `.cpp`，同一个名字能定义几次，库里有哪些函数，运行时怎样找到库。最后把这些用到 PyTorch 的库上。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先走一遍全过程，再按先后讲每一段的规则，最后链接一个 libtorch 程序
flowchart TB
    C2["<b>四个阶段（第二章）</b><br/>• 三个小文件走一遍<br/>• 预处理、编译、汇编、链接<br/>• 八条常见报错怎么读"]
    subgraph RULES["每一段的规则：谁能重复、名字怎样变成地址、库何时接上（第三至六章）"]
        direction TB
        C3["<b>翻译单元、声明与定义、头文件（第三章）</b><br/>• 一个类怎样分写在 .h 和 .cpp<br/>• 改一个头文件，谁要重编"]
        C4["<b>One Definition Rule（第四章）</b><br/>• 两种链接错误<br/>• inline：允许多份相同的定义<br/>• static：只在本文件用"]
        C5["<b>目标文件、库与符号（第五章）</b><br/>• 用 nm 看有哪些函数<br/>• 修饰名 _Z3addii<br/>• 静态库与动态库，导出了什么"]
        C6["<b>动态链接与加载（第六章）</b><br/>• 启动时找库、填地址<br/>• 库找不到怎么修<br/>• dlopen：按名字找函数"]
        C3 -->|"头文件进了多个 .cpp，定义会重复"| C4
        C4 -->|"定义都编进了 .o，成为符号"| C5
        C5 -->|"动态库里的符号，运行时才接上"| C6
    end
    C7["<b>手写命令链接一个 libtorch 程序（第七章）</b><br/>• 编译、链接、运行<br/>• 少一个参数，在哪一步出错"]
    C2 -->|"编译器一次只看一个文件"| C3
    C6 -->|"换成 PyTorch 的头文件和库"| C7
    classDef walk fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef rules fill:#fde7c8,stroke:#c98a00,color:#222
    classDef prac fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2 walk
    class C3,C4,C5,C6 rules
    class C7 prac
```

**说明**：

- **四个阶段**：预处理、编译、汇编、链接各做一件事，每种报错只出现在其中一步（[第二章](#二四个阶段一个-cpp-是怎么变成机器码的)）。
- **翻译单元与头文件**：编译器一次只看一个文件，所以要靠头文件告诉它别处有什么（[第三章](#三翻译单元声明与定义头文件)）。
- **One Definition Rule**：同一个函数在整个程序里只能定义一次，`inline` 和 `static` 是两种例外（[第四章](#四one-definition-rule同一个名字只能有一个定义)）。
- **目标文件、库与符号**：用工具看一个文件里定义了哪些函数、还缺哪些，库对外提供了哪些（[第五章](#五目标文件库与符号)）。
- **动态链接与加载**：程序启动时怎样找到 `.so`，找不到时怎么办（[第六章](#六动态链接与加载)）。
- **链接 libtorch 程序**：同样的命令，换成 PyTorch 的头文件和库（[第七章](#七手写命令链接一个-libtorch-程序)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 主线与章节安排 |
| 二 | 四个阶段 | 三个小文件走一遍<br/>预处理、编译、汇编、链接各产出什么<br/>八条常见报错怎么读 |
| 三 | 翻译单元、声明与定义、头文件 | 为什么要分 `.h` 和 `.cpp`<br/>一个类怎样分写，真实的 `Device.h`<br/>改一个头文件，谁要重编 |
| 四 | One Definition Rule | 两种链接错误<br/>`inline` 与两份不一样的定义<br/>`static` 与匿名命名空间 |
| 五 | 目标文件、库与符号 | 用 `nm` 看符号<br/>修饰名与 `extern "C"`<br/>静态库与动态库<br/>符号可见性 |
| 六 | 动态链接与加载 | 启动时找库、填地址<br/>链接成功、运行时找不到库<br/>`dlopen` 与 `dlsym`<br/>惰性绑定（进阶） |
| 七 | 手写命令链接一个 libtorch 程序 | 编译、链接、运行<br/>少一个参数在哪一步出错 |
| 八 | 本文小结 | 全过程一张图、开头四个问题的答案、配套代码 |
| 九 | 自测 | 六道题 |

Table: 本文的章节安排

## 二、四个阶段：一个 `.cpp` 是怎么变成机器码的

### 1. 三个小文件走一遍

全文只用下面三个文件。`add.cpp` 定义了一个加法函数，`main.cpp` 要用它，`add.h` 是两者之间的约定：

<div class="code-tabs" data-labels="add.h|add.cpp|main.cpp" markdown="1">

```cpp title="add.h：告诉别人有 add 这个函数"
#pragma once
int add(int a, int b);                          // 声明：没有函数体
inline int twice(int x) { return add(x, x); }   // 头文件里带函数体，要 inline（第四章）
```

```cpp title="add.cpp：add 的函数体在这里"
#include "add.h"
static int check(int x) { return x; }           // 只在本文件用（第四章）
int add(int a, int b) { return check(a) + check(b); }
```

```cpp title="main.cpp：调用者"
#include <cstdio>
#include "add.h"
int main() { std::printf("%d\n", twice(3)); }
```

</div>

三条命令把它们变成程序并运行：

```bash title="分别编译两个 .cpp，再链接到一起"
g++ -std=c++20 -c add.cpp -o add.o
g++ -std=c++20 -c main.cpp -o main.o
g++ main.o add.o -o app
./app      # 输出 6
```

前两条各处理一个 `.cpp`，得到两个**目标文件** `add.o` 和 `main.o`。第三条把它们合成一个可执行文件 `app`。头文件 `add.h` 不单独编译，它是被 `#include` 进去的。

> [!NOTE] 本文的命令输出来自哪里
> 除特别说明外，命令输出来自 Ubuntu 26.04 上的 g++。macOS 上的 clang++ 用法相同，输出不同的地方会写明。

### 2. 四个阶段各做什么

上面的一条 `g++ -c` 其实包含了三步，加上链接是四步。程序用到动态库时，运行时还有第五步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：从 .cpp 到运行中的程序：构建期的四个阶段与运行时的加载
flowchart TB
    SRC["<b>add.cpp</b><br/>源文件"] -->|"① 预处理：粘贴头文件、替换宏"| TU["<b>翻译单元</b><br/>一整段 C++ 文本"]
    TU -->|"② 编译：检查语法和类型，翻成汇编"| ASM["<b>add.s</b><br/>汇编文本"]
    ASM -->|"③ 汇编：翻成机器码"| OBJ["<b>add.o</b><br/>目标文件"]
    OBJ -->|"④ 链接：把几个 .o 和库合起来"| OUT["<b>app 或 libadd.so</b>"]
    MOBJ["<b>main.o</b><br/>main.cpp 同样走过 ① ② ③"] --> OUT
    OUT -.->|"⑤ 加载：运行时，由操作系统找到并装入"| RUN["<b>运行中的进程</b>"]
```

分成几步的好处是报错也按步骤分开了。先认出是哪一步，再去查，能省很多时间：

| 阶段 | 输入 → 产物 | 这一步才会有的报错 |
|---|---|---|
| ① 预处理 | `.cpp` 和头文件 → 翻译单元 | 头文件找不到 |
| ② 编译 | 翻译单元 → 汇编 | 语法错误、类型不对、名字没有声明 |
| ③ 汇编 | 汇编 → `.o` | 几乎不出错，输入是编译器生成的 |
| ④ 链接 | 多个 `.o` 和库 → 程序或库 | 函数找不到定义、同一个函数定义了两次 |
| ⑤ 加载 | 程序和它依赖的 `.so` → 进程 | 库文件找不到、库里没有要的函数 |

Table: 五个阶段的产物与各自的报错

下面逐个看每一步的产物长什么样。

### 3. 预处理：把头文件粘贴进来

预处理器只处理文本，不懂 C++。它做三件事：

- 把 `#include "add.h"` 换成 `add.h` 的内容，原地粘贴。
- 把宏替换成它的定义。
- 按 `#ifdef`、`#if` 等条件保留或删掉一段。

用 `-E` 可以停在这一步，看它的输出：

```bash title="-E 只做预处理（-P 去掉行号标记）"
g++ -std=c++20 -E -P add.cpp
```

```cpp title="add.cpp 预处理之后的全部内容"
int add(int a, int b);
inline int twice(int x) { return add(x, x); }
static int check(int x) { return x; }
int add(int a, int b) { return check(a) + check(b); }
```

前两行来自 `add.h`。`#include` 和注释都没了，只剩一段完整的 C++ 文本，这就是**翻译单元**（translation unit），编译器真正的输入。

`add.cpp` 没包含别的头文件，所以只有四行。`main.cpp` 包含了 `<cstdio>`，展开后有几百行；包含 `<string>` 这类头文件时，会有几万行。C++ 编译慢，很大一部分时间花在读这些展开的文本上。

### 4. 编译：一次只看一个翻译单元

编译器检查语法和类型，然后把翻译单元翻成汇编代码。`-S` 停在这一步。`main.cpp` 里没有 `add` 的函数体，看看调用它的地方变成了什么：

```bash title="把 main.cpp 编译成汇编，找 add"
g++ -std=c++20 -O1 -S main.cpp -o main.s
grep 'call.*add' main.s
```

```text title="main.s 里调用 add 的那一行（x86-64）"
	call	_Z3addii@PLT
```

`call` 是函数调用指令。`_Z3addii` 就是 `add`：`3add` 表示名字有 3 个字符，叫 `add`；`ii` 表示两个 `int` 参数。C++ 编译器会把函数名改写成这种形式，第五章讲原因。

整个 `main.s` 里没有 `add` 的函数体，只有这一句「去调用一个叫 `_Z3addii` 的函数」。这是理解后面所有内容的关键：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：两个翻译单元各自编译，谁也看不到谁，链接器第一次同时看到两边
flowchart TB
    H["<b>add.h</b><br/>int add(int a, int b);"]
    subgraph TU1["编译 main.cpp：看不到 add.cpp"]
        direction TB
        A1["<b>main.cpp 的翻译单元</b><br/>• add 的声明<br/>• main 的函数体"]
        A2["<b>main.o</b><br/>• main：有<br/>• add：只有一条调用，地址空着"]
        A1 --> A2
    end
    subgraph TU2["编译 add.cpp：看不到 main.cpp"]
        direction TB
        B1["<b>add.cpp 的翻译单元</b><br/>• add 的声明<br/>• add 的函数体"]
        B2["<b>add.o</b><br/>add：有"]
        B1 --> B2
    end
    L["<b>链接器</b><br/>• 第一次同时看到两个 .o<br/>• 把 main.o 的调用接到 add.o 的函数上"]
    H -- "#include 粘贴" --> TU1
    H -- "#include 粘贴" --> TU2
    TU1 --> L
    TU2 --> L
    classDef art fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef lk fill:#fde7c8,stroke:#c98a00,color:#222
    class H,A1,A2,B1,B2 art
    class L lk
```

**说明**：

- **编译 `main.cpp` 时**，编译器不会去找 `add.cpp`。它对 `add` 的全部了解就是 `add.h` 里的那一行：有这么个函数，收两个 `int`，返回一个 `int`。知道这些就足够检查类型、生成调用了。
- **编译 `add.cpp` 时**，编译器也不知道有没有人调用 `add`。
- **两边对不对得上**，要等链接器把两个 `.o` 放到一起才知道。

> [!NOTE] 回到 stub.c
> 开头的 `extern PyObject* initModule(void);` 就相当于 `add.h` 里的声明。编译 `stub.c` 时，编译器只知道有这个函数，生成一条调用。函数体在 `torch/csrc/Module.cpp` 里。

> [!NOTE] Java 经验参照：编译器能看到多少
> `javac` 编译时会去 classpath 上找被引用的类，自己读出方法签名，写错了当场报错。C++ 编译器只看当前这个翻译单元，头文件里写什么它就信什么。声明和真正的定义不一致时，这一步发现不了，要到链接甚至运行时才暴露。

### 5. 汇编：生成目标文件

汇编器把汇编文本翻成机器码，写进目标文件 `.o`。平时用 `-c`，让 `g++` 从 `.cpp` 直接走到 `.o`。

目标文件里主要有两样东西：机器码，和一张**符号表**。符号就是函数或全局变量的名字，符号表记着这个文件定义了哪些、还缺哪些。用 `nm` 可以看到它：

```text title="nm -C main.o 与 nm -C add.o"
main.o:
                 U add(int, int)
0000000000000000 W twice(int)
0000000000000000 T main
                 U printf

add.o:
0000000000000010 T add(int, int)
0000000000000000 t check(int)
```

现在只看两个字母：`T` 是「这里有」，`U` 是「这里没有，要别人提供」。`main.o` 缺 `add`，`add.o` 正好有。

从这一步起，产物就绑定了 CPU 和操作系统：x86-64 的 `.o` 在 ARM 上不能用。PyTorch 的 wheel 要按平台分别发布，文件名里带 `x86_64` 或 `aarch64`，就是这个原因。

### 6. 链接：把调用接到函数上

链接器收集所有 `.o` 和库，做两件事。

#### 6.1 符号解析：每个 U 找到一个 T

`main.o` 里 `add` 是 `U`，链接器就在其他文件里找 `add` 的 `T`，在 `add.o` 里找到了。规则是**恰好一个**：

- 一个都没有，报 `undefined reference`（未定义的引用）。
- 有两个，报 `multiple definition`（重复定义）。

#### 6.2 重定位：把空着的地址填上

编译 `main.cpp` 时不知道 `add` 会在哪里，所以 `main.o` 里那条 `call` 的地址先填 0。链接器给所有函数排好位置以后，再回来填上：

![链接前后：左边两个 .o 的位置都从 0 算起，call 的目标全是 0；右边 app 装进进程的虚拟地址空间，代码段、数据段、堆、动态库映射区、栈各占一段，call 填上了到 add 的距离](/img/in-post/cpp-linking-symbol-resolution-and-relocation.svg)

右边是 `app` 运行时的**虚拟地址空间**：每个进程看到一份独立的地址，代码、全局变量、堆、动态库、栈各占一段。各段之间实际隔得很远，图没有按比例画。

右边的地址和机器码是用 `gdb` 从运行中的 `app` 读出来的。`e8` 是 `call` 指令，后面四个字节说明要跳多远：

1. 在 `main.o` 里，这四个字节是 `00 00 00 00`，旁边有一条记录：「这里要填 `add` 的位置」。
2. 链接器把几个函数排好，`add` 排在 `call` 的下一条指令之后 `0x12` 字节处，于是填上 `12 00 00 00`。

填的是距离，不是绝对地址，所以 `app` 装到哪里都能用。这一次它装在 `0x555555554000`，`add` 在文件里的位置是 `0x11aa`，加起来就是图里的 `0x5555555551aa`。

填地址这件事叫**重定位**（relocation）。函数在 `.o` 里时由链接器填；函数在动态库里时，要到程序运行、库装进内存之后才知道地址，由操作系统的加载器来填，见[第六章](#六动态链接与加载)。

### 7. 常见报错怎么读

拿到一个报错，先判断它出自哪一步，再看它点了谁的名：

| # | 怎么弄出来的 | g++ 的报错 | 阶段 | 怎么读 |
|---:|---|---|---|---|
| 1 | 头文件名写成 `ad.h` | `fatal error: ad.h: No such file or directory` | <span style="white-space:nowrap">预处理</span> | 查文件名和 `-I` |
| 2 | 忘了 `#include "add.h"` | `error: ‘add’ was not declared in this scope` | 编译 | 没见过声明，少包含了头文件 |
| 3 | `struct Tensor;` 之后写 `Tensor t;` | `error: aggregate ‘Tensor t’ has incomplete type` | 编译 | 只知道有 `Tensor`，不知道内容，要包含它的完整定义 |
| 4 | 类的 `}` 后面漏了分号 | `error: expected ‘;’ after struct definition` | 编译 | 漏在头文件末尾时，有的编译器会报到下一个文件里 |
| 5 | 链接命令里漏了 `add.o` | `undefined reference to 'add(int, int)'` | 链接 | 源码没有错，查链接命令少了哪个 `.o` 或 `-l` |
| 6 | `add.cpp` 里写成 `int add(int a, long b)` | 和第 5 条一模一样 | 链接 | 它成了另一个函数，逐个核对参数类型 |
| 7 | 去掉 `twice` 前面的 `inline` | `multiple definition of 'twice(int)'` | 链接 | 头文件里的函数体被两个 `.cpp` 各编了一份 |
| 8 | 运行时找不到 `libadd.so` | `error while loading shared libraries: libadd.so: cannot open shared object file` | 加载 | 编译和链接都成功了，查库的搜索路径 |

Table: 八种常见报错的来历与读法

最值得记住的是第 5、6 条：**看到 `undefined reference`，说明编译已经通过了**，别再盯着报错的那行源码，去查链接命令和函数的参数类型。

clang 的措辞略有不同：第 2 条是 `use of undeclared identifier 'add'`，第 5 条是 `Undefined symbols … "add(int, int)", referenced from:`，第 7 条是 `duplicate symbol 'twice(int)'`，macOS 上第 8 条是 `Library not loaded`。

> [!NOTE] Java 经验参照：找不到的错误什么时候出现
> Java 只有编译和运行两步，找不到类或方法要到用到它时才抛异常，还可以捕获。C++ 的「找不到」分散在前面几步，都早于业务代码运行。最接近的对应是：`NoClassDefFoundError` 对应第 8 条，`NoSuchMethodError` 对应加载时的 `undefined symbol`。

## 三、翻译单元、声明与定义、头文件

### 1. 为什么要分 `.h` 和 `.cpp`

编译器一次只看一个翻译单元，而 `main.cpp` 要调用 `add.cpp` 里的函数。所以需要一种办法，让 `main.cpp` 知道 `add` 长什么样，又不把它的函数体也带进来。办法是把一个函数分成两部分：

- **声明**（declaration）：只说有这个东西。`int add(int a, int b);` 是声明，可以出现任意多次。
- **定义**（definition）：给出完整内容。带函数体的 `add` 是定义，整个程序里只能有一份。

声明写进头文件，谁要用谁就 `#include`；定义写进 `.cpp`，只编译一次。

头文件相当于一份手写的接口清单。Java 的编译器会从 `.class` 里读出这份清单，C++ 要程序员自己写，而且自己保证和 `.cpp` 一致。

类有一点不同：**类的定义写在头文件里**。`struct Device { … };` 说明了它有哪些成员、占多少字节，使用者必须知道这些才能创建对象。所以每个翻译单元都可以有一份类的定义，只要内容相同。

### 2. 一个类怎样分写

类的成员函数可以直接在类里写函数体，也可以只在类里声明，到 `.cpp` 里再写：

<div class="code-tabs" data-labels="device.h|device.cpp|main.cpp" markdown="1">

```cpp title="device.h"
#pragma once
struct Device {
  int type;
  int index;
  bool is_cuda() { return type == 1; }   // 类里直接写函数体
  int slot();                            // 只有声明
};
```

```cpp title="device.cpp"
#include "device.h"
static int base() { return 100; }        // 头文件里没有它
int Device::slot() { return base() + index; }
```

```cpp title="使用 Device 的 main.cpp"
#include <cstdio>
#include "device.h"
int main() {
  Device d{1, 2};
  std::printf("%d %d\n", d.is_cuda(), d.slot());   // 输出 1 102
}
```

</div>

`device.cpp` 里的 `Device::slot` 表示这是 `Device` 的成员函数。Java 的方法只能写在类里面，C++ 可以写在外面，用 `类名::` 说明它属于谁。

三个函数正好是三种写法：

![device.h 与 device.cpp 的对照：is_cuda 只在头文件，slot 在头文件声明、在 .cpp 定义，base 只在 .cpp](/img/in-post/cpp-compilation-model-from-cpp-to-shared-object-header-split.svg)

| 函数 | 写在哪 | 适合什么 |
|---|---|---|
| `is_cuda()` | 函数体在 `.h` | 一两行的小函数，调用处可以直接展开，省一次调用 |
| `slot()` | `.h` 声明，`.cpp` 定义 | 较长的函数。改函数体时只需要重编 `device.cpp` |
| `base()` | 只在 `.cpp` | 内部用的辅助函数，别的文件不需要知道 |

Table: 三个函数的三种写法

### 3. 真实的 `Device.h`

PyTorch 用 `c10::Device` 表示 `cpu`、`cuda:0` 这样的设备。它的头文件和源文件用的是同样三种写法：

```cpp title="c10/core/Device.h（节选）"
struct C10_API Device final {
  // ...
  bool is_cuda() const noexcept {
    return type_ == DeviceType::CUDA;
  }
  // ...
  std::string str() const;
  // ...
};
```

```cpp title="c10/core/Device.cpp（节选）"
namespace {
DeviceType parse_type(const std::string& device_string) {
  // ... 几十行：把 "cuda" 这样的字符串变成枚举值
}
} // namespace

std::string Device::str() const {
  std::string str = DeviceTypeName(type(), /* lower case */ true);
  if (has_index()) {
    str.push_back(':');
    str.append(std::to_string(index()));
  }
  return str;
}
```

**说明**：

- `is_cuda()` 只有一行，写在头文件里。
- `str()` 在头文件里只有声明，函数体在 `.cpp`。
- `parse_type` 是内部函数，头文件里没有它。外面那层没有名字的 `namespace { … }` 和上例的 `static` 作用相同，第四章讲。
- `C10_API` 是一个宏，表示这个类要让别的库也能用，第五章讲。`final` 表示不能被继承，和 Java 相同。

### 4. 头文件里放什么

| 内容 | 例子 | 说明 |
|---|---|---|
| 函数声明 | `int add(int a, int b);` | 函数体在 `.cpp` |
| 类的定义 | `struct Device { … };` | 使用者要知道它有多大 |
| 小函数的定义 | `inline int twice(int x) { … }` | 要写 `inline`，写在类里的不用 |
| 模板 | `template <class T> …` | 几乎都要放头文件，原因见[《模板与泛型编程》](/cpp-templates-and-generic-programming.html) |
| 宏、类型别名、常量 | `C10_API`、`using Shape = …;` | |

Table: 头文件里通常放什么

头文件第一行几乎总是 `#pragma once`。一个头文件常常被间接包含好几次：`a.h` 和 `b.h` 都包含 `device.h`，同时包含 `a.h` 和 `b.h` 的文件里，`Device` 就会定义两次，编译失败。`#pragma once` 让同一个头文件在一个翻译单元里只粘贴一次。

> [!NOTE] 老写法：include guard
> 有些头文件用 `#ifndef XXX_H_`、`#define XXX_H_`、`#endif` 把全文包起来，效果相同：第二次包含时，`XXX_H_` 已经定义过，整段被跳过。PyTorch 的 `Export.h` 两种都写了。

> [!NOTE] 头文件里的全局变量
> 函数不写函数体就是声明，变量不行：`int counter;` 已经是定义了。头文件里想声明一个变量，要写 `extern int counter;`，再在某一个 `.cpp` 里写 `int counter;`。

### 5. 改一个头文件，谁要重编

#### 5.1 所有直接或间接包含它的 `.cpp`

头文件是粘贴进去的文本。改了 `add.h`，所有包含它的翻译单元内容都变了，都要重新编译。只改 `add.cpp`，就只重编这一个。

在 PyTorch 里这个差别很大。`c10/core/ScalarType.h` 定义了 dtype，几乎所有算子文件都要用它，而它又包含了 `c10/util/Half.h` 和另外 15 个 `c10` 头文件。改一行 `Half.h`，几乎整个 `libtorch_cpu.so` 都要重编：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：改一个底层类型之后的重编范围：Java 到直接依赖为止，C++ 到所有包含它的文件
flowchart TB
    subgraph J["Java：改 Half.java"]
        direction TB
        JH["<b>Half.java</b><br/>改动"] -->|"直接用到它"| JS["<b>ScalarType.java</b><br/>重编"]
        JS -.->|"对外签名没变，到此为止"| JA["<b>用到 ScalarType 的类</b><br/>不重编"]
    end
    subgraph C["C++：改 Half.h"]
        direction TB
        CH["<b>Half.h</b><br/>改动"] -->|"粘贴进去"| CS["<b>ScalarType.h</b><br/>内容随之改变"]
        CS -->|"粘贴进去"| CA["<b>所有包含它的 .cpp</b><br/>全部重编"]
    end
    classDef edit fill:#fde7c8,stroke:#c98a00,color:#222
    classDef skip fill:#eefaf0,stroke:#4d9a5c,color:#222
    class JH,JS,CH,CS,CA edit
    class JA skip
```

所以大型 C++ 项目都尽量让头文件少包含别的头文件。常用的办法有下面两个。

#### 5.2 前向声明：只说有这个类

```cpp title="前向声明够不够用"
struct Tensor;             // 前向声明：有一个叫 Tensor 的类，内容没说

int numel(const Tensor& t);   // 可以：引用只是一个地址，不用知道 Tensor 多大
Tensor* p = nullptr;          // 可以：指针也是一个地址
Tensor t;                     // 不行：要在这里放一个 Tensor，必须知道它多大
```

判断方法：**只拿地址，前向声明就够；要放一个对象，或者访问它的成员，就要包含完整的头文件**。最后一行的报错就是上一章表里的第 3 条。

`ATen/core/TensorBody.h` 开头就有一串前向声明，比如 `struct Node;`：`Tensor` 只用到 `Node` 的指针，不必把 autograd 的头文件都拉进来。

#### 5.3 只包含够用的头文件

`Device.h` 声明了向 `std::ostream` 打印的函数，但只包含了 `<iosfwd>`，没有包含 `<ostream>`。前者只有流类型的前向声明，后者是完整定义，会展开出上万行。

## 四、One Definition Rule：同一个名字只能有一个定义

### 1. 规则与两种链接错误

One Definition Rule（ODR，单一定义规则）的基本内容是：**整个程序里，用到的每个普通函数恰好有一个定义**。少了和多了各对应一种链接错误，用上一章的例子都能弄出来。

少了：链接时漏掉 `add.o`。

```text title="undefined reference：有人调用，没人定义"
in function `main': undefined reference to `add(int, int)'
```

多了：`twice` 的函数体写在头文件里，去掉 `inline`，它就被两个包含者各编了一份。

```text title="multiple definition：定义了两次"
5_b.cpp:(.text+0x0): multiple definition of `twice(int)'; 5_a.cpp:(.text+0x0): first defined here
```

类和模板是例外，它们的定义可以在每个翻译单元里各有一份，内容必须相同。函数也可以成为例外，写法就是 `inline`。

### 2. `inline`：允许多份相同的定义

加上 `inline`，`twice` 仍然会被每个包含者各编一份，但链接器遇到多份时只留一份，不报错：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：inline 函数每个包含者各编一份，链接器只留一份
flowchart LR
    H["<b>add.h</b><br/>inline int twice(int x)"]
    H --> A["<b>main.o</b><br/>含一份 twice，标记为可合并"]
    H --> B["<b>另一个 .o</b><br/>也含一份 twice，可合并"]
    A --> L["<b>链接器</b><br/>留一份，丢掉其余"]
    B --> L
    L --> OUT["<b>app</b><br/>一份 twice"]
```

`inline` 这个词容易误解。它现在的主要含义是「允许多份相同的定义」，至于调用处要不要直接展开，由编译器自己决定。

下面几种不用写也有同样的效果：

- 写在类里面的成员函数，比如 `Device::is_cuda()`。
- `constexpr` 函数。
- 模板。它不叫 `inline`，但同样允许多份。

`ScalarType.h` 里就有一批显式写了 `inline` 的小函数：

```cpp title="c10/core/ScalarType.h"
inline bool isFloatingType(ScalarType t) {
  return t == ScalarType::Double || t == ScalarType::Float ||
      isReducedFloatingType(t);
}
```

### 3. 两份定义不一样会怎样

链接器只留一份，前提是假定它们都一样。它不会检查。下面故意让两份不一样：

<div class="code-tabs" data-labels="limit.h|a.cpp|b.cpp" markdown="1">

```cpp title="limit.h"
#pragma once
inline int limit() { return LIMIT; }     // LIMIT 由编译命令给
```

```cpp title="a.cpp"
#include "limit.h"
int a() { return limit(); }
```

```cpp title="b.cpp"
#include <cstdio>
#include "limit.h"
int a();
int main() { std::printf("%d %d\n", a(), limit()); }
```

</div>

编译参数 `-DLIMIT=4` 相当于在文件开头写一行 `#define LIMIT 4`。给两个文件不同的值：

```bash title="同一个 limit()，在 a.o 里返回 4，在 b.o 里返回 8"
g++ -std=c++20 -O0 -DLIMIT=4 -c a.cpp -o a.o
g++ -std=c++20 -O0 -DLIMIT=8 -c b.cpp -o b.o
g++ a.o b.o -o ab && ./ab      # 4 4
g++ b.o a.o -o ba && ./ba      # 8 8
```

![两个 .o 各带一份 limit，分别返回 4 和 8；链接器留下先看到的一份，两个调用处都用它](/img/in-post/cpp-compilation-model-from-cpp-to-shared-object-limit-odr.svg)

只换了链接命令里两个文件的顺序，程序的输出就从 `4 4` 变成了 `8 8`。打开优化再试一次，又是另一个结果：

| 编译选项 | 链接 `a.o b.o` | 链接 `b.o a.o` | 原因 |
|---|---|---|---|
| `-O0` | `4 4` | `8 8` | 两个调用处用同一份，留下先看到的 |
| `-O2` | `4 8` | `4 8` | 编译时就把 `limit()` 展开了，各用各的 |

Table: 两份不同的 limit 在四种情况下的输出（g++ 与 Apple clang 14 结果相同）

四次都没有任何警告。标准把这种情况叫**未定义行为**：不规定会发生什么，编译器也不必报错。所以同一个宏，在一个程序的所有文件里必须是同一个值。编译 PyTorch 扩展时，编译选项要和 PyTorch 保持一致，也是出于这个原因。

> [!NOTE] PyTorch 的一个真实例子
> `libtorch_cpu.so` 里有些文件用普通选项编译，有些用 AVX2、AVX512 选项编译，两边会用到同一个 `inline` 函数。源码完全相同，编出的机器码却不同。如果链接器留下了 AVX2 那份，整个库在不支持 AVX2 的 CPU 上就会崩溃。`caffe2/CMakeLists.txt` 的 `NOTE [ Linking AVX and non-AVX files ]` 记录了这件事，办法是控制链接顺序，把不带 AVX 的文件排在前面。

### 4. `static` 与匿名命名空间：只在本文件用

`add.cpp` 里的 `check` 前面有 `static`，表示它只在这个文件里用，别的文件看不到，叫**内部链接**。两个 `.cpp` 可以各有一个 `static int check(int)`，互不相干。

把函数包进没有名字的 `namespace { … }`，效果相同，还能同时包住类和变量。PyTorch 两种都用：`Device.cpp` 的 `parse_type` 用匿名命名空间，`DeviceType.cpp` 里的几个全局变量用 `static`。

注意 `static` 写在类的成员前面时是另一个意思：属于类，不属于某个对象，和 Java 一样。

### 5. 小结

| 写法 | 几个文件里都有定义时 | 用在哪 |
|---|---|---|
| 普通函数 | 报 `multiple definition` | `.cpp` 里的实现 |
| `inline`、类里写的成员函数、`constexpr` 函数、模板 | 合法，留一份，内容必须相同 | 头文件里的小函数 |
| `static`、匿名命名空间 | 合法，各用各的 | `.cpp` 里的辅助函数 |
| 头文件里的 `const` 或 `constexpr` 全局变量 | 合法，每个文件各有一份 | 头文件里的常量 |

Table: 同一个名字在多个文件里出现时的四种情况

## 五、目标文件、库与符号

### 1. 用 `nm` 看有哪些符号

第二章看过 `nm` 的输出，这里把字母补齐。`-C` 让它把 `_Z3addii` 显示成 `add(int, int)`：

```bash title="列出两个目标文件的符号"
nm -C add.o
nm -C main.o
```

```text title="输出（左列是文件内的位置，U 没有位置）"
0000000000000010 T add(int, int)
0000000000000000 t check(int)

                 U add(int, int)
0000000000000000 W twice(int)
0000000000000000 T main
                 U printf
```

| 字母 | 含义 | 例子 | 对应的写法 |
|---|---|---|---|
| `T` | 在这里定义，别的文件能用 | `add.o` 里的 `add` | 普通函数 |
| `t` | 在这里定义，只有本文件能用 | `check` | `static`、匿名命名空间 |
| `W` | 在这里定义，允许多份 | `twice` | `inline`、模板 |
| `U` | 这里没有，要别人提供 | `main.o` 里的 `add`、`printf` | 只有声明的函数 |

Table: 最常用的四个字母

遇到 `undefined reference to 'foo'` 时，用它能很快定位：对该提供 `foo` 的那个 `.o` 或库跑一次 `nm -C`，看有没有 `foo`，字母是不是 `T`，参数类型是否一致。

macOS 上 `twice` 会显示成 `T`，因为那里用另一种方式标记可合并的函数；符号名前面还会多一个下划线。其他含义相同。

> [!NOTE] 其他字母
> 全局变量用 `D`（有初始值）、`B`（没有初始值）、`R`（只读）。同样是大写表示别的文件能用，小写表示只在本文件用。

### 2. 修饰名：为什么 `add` 变成了 `_Z3addii`

#### 2.1 参数类型编进了名字

C++ 允许几个函数同名、参数不同（重载），链接器却只认名字，不懂参数类型。所以编译器把参数类型也编进名字里，让每个函数的符号都不一样。这叫**名字修饰**（name mangling）：

| 源码 | 符号 | 说明 |
|---|---|---|
| `int add(int, int)` | `_Z3addii` | `_Z` 开头，`3add` 是名字，`ii` 是两个 `int` |
| `int add(int, long)` | `_Z3addil` | `l` 是 `long`。第二章第 6 条报错就是这样来的 |
| `int mini::add(int, int)` | `_ZN4mini3addEii` | 命名空间也编进去，用 `N … E` 包住 |

Table: 三个 add 的符号名

不用学会手工拆解，`c++filt` 会翻译：

```bash title="把修饰名还原"
c++filt _ZN4mini3addEii
# mini::add(int, int)
```

普通函数的返回类型不在名字里，类里有哪些成员也不在。两边对类型的理解不一致时，名字照样对得上，链接器发现不了。这是 ABI 问题的一半，在[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)里讲。

#### 2.2 `extern "C"`：不要修饰

C 语言没有重载，符号就是函数名本身。C 的代码，或者 Python 解释器这样按名字找函数的程序，不会去拼 `_Z` 开头的名字。要让它们找到一个 C++ 函数，就在前面写 `extern "C"`，关掉修饰。

开头的 `initModule` 正是这种情况。`stub.c` 是 C 文件，`Module.cpp` 是 C++ 文件：

```cpp title="torch/csrc/Module.cpp"
extern "C" TORCH_PYTHON_API PyObject* initModule();
```

| 哪个文件 | 它的符号表里 |
|---|---|
| `stub.c`（C） | `U initModule` |
| `Module.cpp`，有 `extern "C"` | `T initModule`，对上了 |
| `Module.cpp`，假如没有 `extern "C"` | `T _Z10initModulev`，对不上，链接失败 |

Table: initModule 在两边的符号名

写了 `extern "C"` 的函数不能重载，因为名字里没有参数类型了。

### 3. 静态库与动态库

几个 `.o` 可以打包成一个库，给别的程序用。有两种打包方式：

| | 静态库 `libops.a` | 动态库 `libadd.so` |
|---|---|---|
| 怎么做出来 | `ar rcs libops.a add.o mul.o` | `g++ -shared -o libadd.so add.o` |
| 里面是什么 | 几个 `.o` 放在一起 | 已经链接过的一整块代码 |
| 链接到程序时 | 用到的 `.o` 拷贝进程序 | 程序里只记下库的名字 |
| 运行时 | 不再需要这个库 | 必须能找到这个库 |
| 更新库 | 要重新链接程序 | 换掉 `.so` 文件即可，前提是接口没变 |

Table: 静态库与动态库的差别

macOS 的动态库后缀是 `.dylib`，Windows 是 `.dll`。PyTorch 默认用动态库发布，几个 `.so` 被 Python、扩展和 C++ 程序共用。

做成动态库的代码，编译时要加 `-fPIC`。动态库每次可能装到不同的地址，这个选项让代码不依赖固定的地址。

静态库有一个容易踩的坑：**链接器只取用得到的 `.o`**。把 `add.o` 和 `mul.o` 放进 `libops.a`，程序只调用 `add`：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：链接器从静态库里只取被用到的目标文件
flowchart LR
    M["<b>main.o</b><br/>调用 add"] --> LK["<b>链接器</b><br/>到 libops.a 里找 add"]
    O1["<b>add.o</b><br/>定义 add"] -->|"用得到：取出来"| LK
    O2["<b>mul.o</b><br/>定义 mul"] -.->|"没人用：留在库里"| LK
    LK --> OUT["<b>程序</b><br/>有 add，没有 mul"]
    classDef in fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef drop fill:#f6f6f6,stroke:#999,color:#666
    classDef lk fill:#fde7c8,stroke:#c98a00,color:#222
    class M,O1,OUT in
    class O2 drop
    class LK lk
```

`nm -C` 看生成的程序，里面确实没有 `mul`。平时这是好事，程序更小。但如果一个 `.o` 里的代码没有人直接调用，要靠启动时自己运行，它也会被一起丢掉，算子「注册不上」就常常是这个原因，见[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)。

### 4. 符号可见性：动态库对外提供什么

#### 4.1 一个最小的例子

动态库默认把所有 `T` 都提供给外面。大型项目通常反过来，用 `-fvisibility=hidden` 默认全部隐藏，只把要公开的标出来：

<div class="code-tabs" data-labels="lib.h|lib.cpp" markdown="1">

```cpp title="lib.h"
#pragma once
#define MY_API __attribute__((visibility("default")))
MY_API int exported();
int unmarked();
```

```cpp title="lib.cpp"
#include "lib.h"
static int helper() { return 1; }
int exported() { return helper() + unmarked(); }
int unmarked() { return 2; }
```

</div>

```bash title="编成动态库，分别看 .o 和 .so 的符号"
g++ -std=c++20 -fPIC -fvisibility=hidden -c lib.cpp -o lib.o
g++ -shared lib.o -o libvis.so
nm -C lib.o          # T exported()，T unmarked()，t helper()
nm -DC libvis.so     # 只有 T exported()
```

`nm -D` 列的是动态库对外的符号，里面只剩 `exported`。让库外的程序调用 `unmarked`，编译能通过，因为头文件里有声明；链接时报 `undefined reference to 'unmarked()'`。

所以「别人能不能用」其实分两层：

| 函数 | 库里的其他 `.o` 能用吗 | 库外的程序能用吗 |
|---|---|---|
| `helper`（`static`） | 不能 | 不能 |
| `unmarked`（没有标记） | 能 | 不能 |
| `exported`（标了 `MY_API`） | 能 | 能 |

Table: 「看得见」的两层含义

#### 4.2 PyTorch：每个库一个导出宏

PyTorch 编译它的 C++ 库时就加了 `-fvisibility=hidden`。对应上面 `MY_API` 的，是每个库自己的宏：

| 宏 | 由哪个库提供 |
|---|---|
| `C10_API` | `libc10.so` |
| `TORCH_API` | `libtorch_cpu.so` |
| `TORCH_CUDA_CPP_API`、`TORCH_CUDA_CU_API` | `libtorch_cuda.so` |
| `TORCH_PYTHON_API` | `libtorch_python.so` |

Table: PyTorch 各个库的导出宏

在 Linux 上它们都展开成 `__attribute__((visibility("default")))`，读代码时当成「导出」就行。所以 `struct C10_API Device` 的意思是：`Device` 的成员函数由 `libc10.so` 提供给别人用。

写扩展时，头文件里能看到某个函数，却报 `undefined reference`，先看它的声明前面有没有这类宏。没有，就说明它只供 PyTorch 内部使用。这些宏为什么分成好几个、在 Windows 上又怎样展开，见[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)。

#### 4.3 `PyInit__C` 是怎么导出的

现在可以读 `stub.c` 的全文了：

```c title="torch/csrc/stub.c 全文"
#include <Python.h>

extern PyObject* initModule(void);

#ifndef _WIN32
#ifdef __cplusplus
extern "C"
#endif
__attribute__((visibility("default"))) PyObject* PyInit__C(void);
#endif

PyMODINIT_FUNC PyInit__C(void)
{
  return initModule();
}
```

中间那段是给 `PyInit__C` 加标记的声明。`#ifndef _WIN32` 表示不是 Windows 才要；`#ifdef __cplusplus` 表示只有用 C++ 编译器编译时才写 `extern "C"`，C 编译器不需要，也不认识它。

Python 加载 `_C.so` 之后，拿着字符串 `"PyInit__C"` 到它的对外符号里查，所以这个函数必须满足两点：

1. **名字不能被修饰**。它在 C 文件里，本来就不修饰。
2. **必须导出**，这就是 `visibility("default")` 的作用。

那么去掉这段声明，还能 `import` 吗？能。`PyMODINIT_FUNC` 是 `Python.h` 里的宏，从 Python 3.9 起，它展开后自己就带着 `visibility("default")`。写一个最小的模块，不加这段声明，用 `-fvisibility=hidden` 编译来验证：

```c title="demo.c：一个最小的 Python 模块"
#include <Python.h>
int other(void) { return 0; }

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "demo", NULL, -1, NULL, NULL, NULL, NULL, NULL};

PyMODINIT_FUNC PyInit_demo(void) { return PyModule_Create(&module); }
```

```bash title="默认全部隐藏，看还有谁导出"
gcc -fPIC -fvisibility=hidden $(python3-config --includes) -shared demo.c -o demo.so
nm -D demo.so | grep ' T '
# 0000000000001128 T PyInit_demo
python3 -c 'import demo; print(demo)'
# <module 'demo' from '.../demo.so'>
```

`other` 被隐藏了，`PyInit_demo` 仍然导出，`import` 也成功。`stub.c` 里那段声明是双保险。

### 5. 看二进制文件的工具

| 想知道什么 | Linux | macOS |
|---|---|---|
| 一个 `.o` 定义了什么、缺什么 | `nm -C foo.o` | 相同 |
| 动态库对外提供什么 | `nm -DC libfoo.so` | `nm -gUC libfoo.dylib` |
| 修饰名是哪个函数 | `c++filt _Z3addii` | 相同 |
| 直接依赖哪些库 | `readelf -d app`，看 `NEEDED` | `otool -L app` |
| 全部依赖，以及各自找到了哪个文件 | `ldd app` | 没有直接对应的命令 |
| 加载时在哪些目录找过、最后用了哪一份 | `LD_DEBUG=libs ./app` | `DYLD_PRINT_LIBRARIES=1 ./app`，只列用了哪一份 |
| 程序里写了哪些搜索路径 | `readelf -d app`，看 `RUNPATH` | `otool -l app`，看 `LC_RPATH` |

Table: 排查链接和加载问题的工具

## 六、动态链接与加载

### 1. 启动时找库、填地址

把 `add.o` 做成动态库，再让程序链接它：

```bash title="做一个动态库，再链接它"
g++ -std=c++20 -fPIC -c add.cpp -o add.o
g++ -shared -o libadd.so add.o
g++ main.o -L. -ladd -o app2
```

`-ladd` 表示链接名叫 `libadd.so` 的库，去掉前缀 `lib` 和后缀；`-L.` 表示在当前目录找它。

#### 1.1 链接时：检查，然后记下来

链接器打开 `libadd.so`，确认里面有 `_Z3addii`，然后**不拷贝代码**，只在 `app2` 里记两件事：

- 运行时需要 `libadd.so`。
- 要用其中的 `_Z3addii`，地址先空着。

`readelf -d` 能看到第一条记录，`NEEDED` 就是「运行时需要」：

```text title="readelf -d app2 | grep NEEDED"
 0x0000000000000001 (NEEDED)             Shared library: [libadd.so]
 0x0000000000000001 (NEEDED)             Shared library: [libc.so.6]
```

#### 1.2 启动时：找到库，填上地址

运行 `./app2` 时，先工作的是**动态加载器**，Linux 上叫 `ld.so`。它读出 `NEEDED` 列表，逐个找到库文件、装进进程，再按名字查到 `_Z3addii` 的地址，填进去：

```mermaid
%% 图：同一个 _Z3addii 查了两次：链接时只检查并记账，启动时才找到库、填地址
sequenceDiagram
    participant LK as 链接器
    participant H as app2
    participant LD as ld.so
    participant SO as libadd.so
    Note over LK,SO: 链接时（构建）：用 -L. 找到库
    LK->>SO: 有 _Z3addii 吗
    SO-->>LK: 有
    LK->>H: 记下库名和函数名，<br/>地址空着
    Note over LK,SO: 启动时（运行 ./app2）：按 ld.so 自己的规则找库
    LD->>H: 需要哪些库
    LD->>SO: 找到文件，装进进程
    LD->>SO: _Z3addii 在哪
    LD->>H: 填上地址
```

和第二章的静态情况比，做的事一样，只是第二件推迟到了启动时：

| 要做的事 | `add` 在 `add.o` 里 | `add` 在 `libadd.so` 里 |
|---|---|---|
| 确认有这个函数 | 链接器 | 链接器查一次，加载器再查一次 |
| 填上地址 | 链接器 | 加载器，在程序启动时 |
| `add` 的机器码 | 拷进了程序 | 留在 `.so` 里 |

Table: 同一个函数放在 .o 里和 .so 里的差别

> [!WARNING] 加载器只比名字，不比类型
> 它拿 `_Z3addii` 这个字符串去查，名字对上就填地址。如果换了一个新版本的库，函数名没变，参数里某个结构体的成员却变了，程序照样启动，然后读到错误的数据。升级 PyTorch 之后没有重编自己的扩展，就可能碰到，见[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)。

#### 1.3 依赖的库一次全部加载

加载器会把 `NEEDED` 里的库、这些库各自需要的库，一次全部装进来，不管程序用不用得到。少任何一个，程序都启动不了。装了 CUDA 版 PyTorch 却缺少 CUDA 的库时，哪怕只想在 CPU 上算，`import torch` 也会直接失败，就是这个原因。

### 2. 链接成功，运行时却找不到库

#### 2.1 两次找库，用的是两套路径

`app2` 链接成功了，直接运行却报错：

```text title="./app2"
./app2: error while loading shared libraries: libadd.so: cannot open shared object file: No such file or directory
```

用 `ldd` 可以看到每个依赖找到了哪个文件：

```text title="ldd app2"
	linux-vdso.so.1 (0x00007f16ada27000)
	libadd.so => not found
	libc.so.6 => /usr/lib/x86_64-linux-gnu/libc.so.6 (0x00007f16ad600000)
	/lib64/ld-linux-x86-64.so.2 (0x00007f16ada29000)
```

`libadd.so` 就在当前目录，却显示 `not found`。原因是 `-L.` 只告诉了**链接器**去哪找，没有告诉**加载器**。加载器主要在三处找：

1. 环境变量 `LD_LIBRARY_PATH` 列出的目录。
2. 程序里写着的目录，叫 **rpath**。
3. 系统目录，比如 `/lib`、`/usr/lib`。

当前目录不在其中。前两处是可以改的。

> [!NOTE] rpath 与 LD_LIBRARY_PATH 谁优先
> rpath 有新旧两种格式。现在的工具链默认写新格式 `RUNPATH`，`LD_LIBRARY_PATH` 优先于它；旧格式 `RPATH` 反过来，优先于 `LD_LIBRARY_PATH`。设了环境变量却不起作用时，用 `readelf -d` 看看写的是哪一种。
>
> 新格式还有一个限制：**只管这个文件自己直接依赖的库**，不传给依赖的依赖。程序写了 rpath、直接依赖也找到了，`ldd` 却显示更下面一层的库 `not found`，就是这个原因。应该给中间那个库也写上 rpath。

#### 2.2 用 rpath 把路径写进程序

链接时加 `-Wl,-rpath,<目录>`。目录可以用 `$ORIGIN`，表示「这个程序自己所在的目录」，这样整个文件夹搬到哪里都能用：

```bash title="把库的位置写进程序"
g++ main.o -L. -ladd -Wl,-rpath,'$ORIGIN' -o app3
./app3                                  # 6
readelf -d app3 | grep RUNPATH          # Library runpath: [$ORIGIN]
```

`-Wl,` 的意思是把后面的参数转交给链接器。`$ORIGIN` 要用单引号，否则 shell 会把它当成变量。macOS 上写成 `@loader_path`。

#### 2.3 用 LD_LIBRARY_PATH 临时指定

```bash title="只对这一次运行生效"
LD_LIBRARY_PATH=. ./app2                # 6
```

它对进程里所有的库都起作用，可能把系统里别的库也换成错误的版本，所以适合临时排查，不适合长期设置。

#### 2.4 `import torch` 为什么不用设路径

PyTorch 的每个 `.so` 都写了 rpath。看 v2.14.0 CPU 版 wheel 里的 `_C`：

```text title="readelf -d torch/_C.cpython-312-x86_64-linux-gnu.so"
 0x0000000000000001 (NEEDED)             Shared library: [libtorch_python.so]
 0x0000000000000001 (NEEDED)             Shared library: [libc.so.6]
 0x000000000000001d (RUNPATH)            Library runpath: [$ORIGIN:$ORIGIN/lib]
```

`_C` 需要 `libtorch_python.so`，在自己所在目录和它下面的 `lib/` 里找，正好对应安装后的位置：

```text title="site-packages/torch 目录"
torch/
├── _C.cpython-312-x86_64-linux-gnu.so
└── lib/
    ├── libtorch_python.so
    ├── libtorch_cpu.so
    └── libc10.so
```

所有路径都是相对自己的，`torch/` 装在哪里都能互相找到。这也回答了开头的第四个问题：`_C` 里没有 `initModule` 的代码，它在 `NEEDED` 里记着 `libtorch_python.so`，加载时由 `ld.so` 找到这个库，把地址接上。

> [!NOTE] Java 经验参照：classpath 也给两次
> `javac -cp` 和 `java -cp` 分别指定编译和运行时的路径，不一致时也会「编译通过、运行找不到」。不同的是，C++ 的运行时路径可以写进程序里，跟着文件一起分发。

### 3. `dlopen`：按名字找函数

程序也可以在运行过程中自己加载一个库。系统提供了两个函数：

- `dlopen(路径, 选项)`：把一个 `.so` 装进当前进程，返回一个代表它的句柄。
- `dlsym(句柄, "名字")`：在这个库里按名字找函数，返回地址，找不到返回空指针。

用它们打开 `libadd.so`，分别按 `add` 和 `_Z3addii` 找：

```cpp title="find.cpp：运行时打开 libadd.so，按名字找函数"
#include <cstdio>
#include <dlfcn.h>
int main() {
  void* lib = dlopen("./libadd.so", RTLD_NOW);
  std::printf("add: %s\n", dlsym(lib, "add") ? "found" : "not found");
  std::printf("_Z3addii: %s\n", dlsym(lib, "_Z3addii") ? "found" : "not found");

  int (*fn)(int, int) = reinterpret_cast<int (*)(int, int)>(dlsym(lib, "_Z3addii"));
  std::printf("fn(1, 2) = %d\n", fn(1, 2));
}
```

```text title="输出"
add: not found
_Z3addii: found
fn(1, 2) = 3
```

`int (*fn)(int, int)` 声明了一个变量 `fn`，它存的是一个函数的地址，这个函数收两个 `int`、返回 `int`。`dlsym` 返回的地址没有类型，所以要用 `reinterpret_cast` 说明它是什么。

库里明明有 `add`，按 `"add"` 却找不到，因为它的符号是 `_Z3addii`。Python 导入扩展模块走的就是这两步：`dlopen` 打开 `_C.so`，再用 `dlsym` 找 `PyInit__C`。所以模块的入口函数既不能修饰，又必须导出，函数名还必须和模块名对应。

名字对不上时，库能打开，入口却找不到。把一个入口叫 `PyInit_demo` 的扩展存成 `fast_ops.so`，再导入：

```text title="import fast_ops"
ImportError: dynamic module does not define module export function (PyInit_fast_ops)
```

括号里就是 Python 按文件名去找的函数。看到这条报错，核对源码里的模块名和文件名是否一致。用 pybind11 时，模块名是 `PYBIND11_MODULE` 的第一个参数。

### 4. 惰性绑定（进阶，可先跳过）

前面说启动时填上地址。Linux 其实允许更晚：函数第一次被调用时才去查，查到后记下来，以后直接用，叫**惰性绑定**。链接时加 `-z now` 或运行时设环境变量 `LD_BIND_NOW=1`，就改成启动时一次全部填好，有些发行版的编译器默认就是这样。

地址并不直接写在 `call` 指令里，而是写在一张表里，`call` 经过一小段固定的代码（叫 PLT）去读这张表（叫 GOT）。下面是第一次和第二次调用 `add` 的过程：

{% include anim.html name="cpp-compilation-model-from-cpp-to-shared-object-lazy-plt-steps" title="add 的惰性绑定（ELF / glibc）：第一次调用进 ld.so 查地址并写进 GOT，第二次直接跳" %}

这不影响排错：找不到库仍然在启动时报；只有「库里没有这个函数」的 `undefined symbol`，可能推迟到第一次调用时才出现。Python 导入扩展模块时不会推迟：它默认用 `RTLD_NOW` 打开，扩展里缺哪个函数，`import` 那一行就报错。

## 七、手写命令链接一个 libtorch 程序

### 1. 程序

前面的命令换上 PyTorch 的头文件和库，就能编译一个用 `torch::Tensor` 的 C++ 程序：

```cpp title="hello_torch.cpp"
#include <torch/torch.h>

#include <iostream>

int main() {
  torch::Tensor t = torch::ones({2, 3});
  torch::Tensor u = t * 2.5 + 1.0;
  std::cout << u << '\n';
  std::cout << "sum = " << u.sum().item<float>() << '\n';
  std::cout << "device = " << u.device() << ", dtype = " << u.dtype() << '\n';
}
```

`torch::ones({2, 3})` 的花括号里是形状。`u.sum().item<float>()` 相当于 Python 的 `u.sum().item()`，尖括号里写明取出来是 `float`。

不需要单独下载 libtorch，`pip install torch` 装的目录里就有头文件和库：

```bash title="找到头文件和库"
TORCH_DIR=$(python -c 'import torch, os; print(os.path.dirname(torch.__file__))')
ls $TORCH_DIR/include      # ATen  c10  torch  …
ls $TORCH_DIR/lib          # libc10.so  libtorch.so  libtorch_cpu.so  libtorch_python.so  …
```

下面用的是 `torch==2.14.0` 的 CPU 版。

### 2. 编译

```bash title="只编译：需要头文件，不需要库"
g++ -std=c++20 -c hello_torch.cpp -o hello_torch.o \
    -I$TORCH_DIR/include \
    -I$TORCH_DIR/include/torch/csrc/api/include
```

- `-I` 告诉预处理器去哪找头文件。第一个对应 `<ATen/…>` 和 `<c10/…>`，第二个对应 `<torch/torch.h>`。
- `-std=c++20` 不能低于 PyTorch 的要求。写成 `-std=c++17`，头文件开头的检查会直接报错：

```text title="用 -std=c++17 编译"
torch/include/torch/csrc/api/include/torch/all.h:5:2: error: #error C++20 or later compatible compiler is required to use PyTorch.
```

看看 `hello_torch.o` 缺哪些函数，这里只列前四个：

```text title="nm -C hello_torch.o，只看 U"
U at::_ops::add_Scalar::call(at::Tensor const&, c10::Scalar const&, c10::Scalar const&)
U at::_ops::mul_Scalar::call(at::Tensor const&, c10::Scalar const&)
U at::_ops::sum::call(at::Tensor const&, std::optional<c10::ScalarType>)
U at::_ops::ones::call(c10::ArrayRef<c10::SymInt>, std::optional<c10::ScalarType>, …)
```

正好是源码里的 `+ 1.0`、`t * 2.5`、`.sum()` 和 `torch::ones`。这些函数在 `libtorch_cpu.so` 里，另外还有一些 `c10::` 开头的在 `libc10.so` 里。

### 3. 链接与运行

```bash title="链接，然后运行"
g++ hello_torch.o -o hello_torch \
    -L$TORCH_DIR/lib -ltorch -ltorch_cpu -lc10 \
    -Wl,-rpath,$TORCH_DIR/lib
./hello_torch
```

```text title="输出"
 3.5000  3.5000  3.5000
 3.5000  3.5000  3.5000
[ CPUFloatType{2,3} ]
sum = 21
device = cpu, dtype = float
```

`-L`、`-l`、`-rpath` 三个参数和第六章的 `libadd.so` 完全一样。再看运行时实际用到的库：

```text title="ldd hello_torch，只看 PyTorch 的库（路径有省略）"
libtorch_cpu.so => .../site-packages/torch/lib/libtorch_cpu.so
libc10.so => .../site-packages/torch/lib/libc10.so
libgomp.so.1 => .../site-packages/torch/lib/libgomp.so.1
```

`libtorch.so` 没有出现。它是一个没有代码的空壳，Ubuntu 的 g++ 默认不记录没用到的库。`libgomp.so.1` 是多线程要用的 OpenMP 库，由 `libtorch_cpu.so` 带进来。

[《读 C++ 源码需要的语法》](/cpp-syntax-for-reading-source.html)里的 `scale_shift_cpu`，也是用这两条命令编译和运行的。

### 4. 少一个参数，在哪一步出错

把参数逐个去掉，看各在哪一步出错：

| 少了什么 | 阶段 | 报错 |
|---|---|---|
| 第二个 `-I` | <span style="white-space:nowrap">预处理</span> | `fatal error: torch/torch.h: No such file or directory` |
| `-std=c++20`（写成更低的标准） | <span style="white-space:nowrap">预处理</span> | `#error C++20 or later compatible compiler is required` |
| `-lc10` | 链接 | `undefined reference to symbol 'c10::impl::ExcludeDispatchKeyGuard::~ExcludeDispatchKeyGuard()'`，下一行是 `libc10.so: error adding symbols: DSO missing from command line` |
| `-Wl,-rpath,…` | 加载 | `error while loading shared libraries: libtorch_cpu.so: cannot open shared object file` |

Table: 手写命令里少一个参数时，出错的阶段与报错

少 `-lc10` 的报错值得细看。`DSO missing from command line` 的意思是：链接器其实知道这个函数在 `libc10.so` 里，因为 `libtorch_cpu.so` 依赖它，但你自己用到了它的函数，就要在命令里明确写出来。

还有一种情况：`-l` 明明写了，仍然报 `undefined reference`。GNU 的链接器从左往右处理参数，读到静态库时，只取当时已经缺的函数。库写在用它的 `.o` 前面，那时还什么都不缺，就一个也不取。动态库在默认加了 `--as-needed` 的系统上（例如 Ubuntu）也一样。所以 **`-l` 要写在用到它的 `.o` 后面**，库之间也是用别人的写前面。macOS 的链接器和 lld 不受这个顺序影响。

实际项目用 CMake 生成这些命令，见[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)。CMake 出了链接问题时，把它实际执行的命令打出来，按这张表逐个参数核对。

## 八、本文小结

`add.cpp` 从源文件到能被调用，中间经过的产物都在这张图上。①～⑤ 是第二章的五个阶段，括号里是讲它的章：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360, "rankSpacing": 34}}}%%
%% 图：从 add.cpp 到进程里可以调用的 add：构建时的产物与运行时的加载
flowchart TB
    subgraph BUILD["构建时：每个 .cpp 各走一遍 ① ② ③，④ 把结果合起来"]
        SRC["<b>add.cpp</b><br/>包含 add.h"]
        TU["<b>翻译单元</b><br/>头文件已经粘贴进来"]
        OBJ["<b>add.o</b><br/>• 机器码<br/>• 符号表：T _Z3addii"]
        SO["<b>libadd.so</b><br/>• 对外提供 _Z3addii<br/>• 自己需要哪些库"]
        HOBJ["<b>main.o</b><br/>• main.cpp 同样经过 ① ② ③<br/>• 符号表：U _Z3addii"]
        EXE["<b>app3</b><br/>• NEEDED：libadd.so<br/>• 没有 add 的代码"]
        SRC -- "① 预处理（第二、三章）" --> TU
        TU -- "② 编译、③ 汇编（第二章）<br/>能有几份定义（第四章）" --> OBJ
        OBJ -- "④ 链接成动态库（第五章）" --> SO
        HOBJ -- "④ 链接成程序（第二章）" --> EXE
        SO -. "④ 只检查有没有这个函数（第六章）" .-> EXE
    end
    subgraph RUN["运行时：⑤ 加载"]
        LDSO["<b>动态加载器 ld.so</b><br/>按 LD_LIBRARY_PATH、rpath、系统目录找库"]
        PROC["<b>进程</b><br/>• app3 和 libadd.so 都已装入<br/>• 调用处填上了 add 的地址"]
        LDSO -- "⑤ 装入库，填地址（第六章）" --> PROC
    end
    EXE -- "⑤ 启动，找库（第六章）" --> LDSO
    classDef art fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef rt fill:#fde7c8,stroke:#c98a00,color:#222
    class SRC,TU,OBJ,SO,HOBJ,EXE art
    class LDSO,PROC rt
```

回到开头关于 `stub.c` 的四个问题：

- **`initModule` 的函数体在哪**：在 `torch/csrc/Module.cpp`，编进了 `libtorch_python.so`。编译 `stub.c` 只需要那一行声明。
- **为什么叫 `PyInit__C`**：Python 用 `dlsym` 按这个字符串找入口，所以名字固定，也不能被修饰。
- **导出标记是什么**：`visibility("default")` 让函数出现在 `.so` 对外的符号里。去掉 `stub.c` 里的那段仍然能 `import`，因为 `PyMODINIT_FUNC` 自己带着它。
- **运行时怎样接上 `initModule`**：`_C` 记着需要 `libtorch_python.so`，加载器按 rpath 找到它，再填上地址。

遇到报错时，按下面的顺序查：

1. 看报错的格式，判断是哪一步。有「文件名:行号」和 `error:` 的是预处理或编译；`undefined reference`、`multiple definition` 是链接；`error while loading shared libraries`、`undefined symbol` 是加载。
2. 编译错误查头文件和声明。
3. 链接错误不要改报错的那行源码，用 `nm -C` 看函数在哪个文件里、参数类型对不对、有没有导出。
4. 加载错误用 `ldd` 看哪个库是 `not found`，用 `readelf -d` 看 rpath。

**配套代码**：本文的例子在 [ai-learning-labs 的 `cpp-for-ai-infra/02-compilation-model/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/02-compilation-model)，`./run.sh` 会执行文中的命令并打印输出，Linux 和 macOS 的笔记本都能跑。`libtorch/` 一个目录要先安装 `torch==2.14.0`，CPU 版即可。

## 九、自测

1. 下面三条报错各出现在哪一步？`error: ‘foo’ was not declared in this scope`、`undefined reference to 'at::foo()'`、`symbol lookup error: undefined symbol: _ZN2at3fooEv`

   <details markdown="1"><summary>答案</summary>

   依次是编译（没见过声明）、链接（有声明，没找到定义）、加载（程序启动后，在 `.so` 里没有找到这个函数，多半是库的版本不对）。

   </details>

2. 头文件里写了 `int half(int x) { return x / 2; }`，被三个 `.cpp` 包含。会怎样？怎么改？

   <details markdown="1"><summary>答案</summary>

   三个 `.cpp` 都能编译，链接时报 `multiple definition of 'half(int)'`。在前面加 `inline`，或者头文件里只留声明，把函数体移到一个 `.cpp` 里。

   </details>

3. `nm -C main.o` 显示 `U add(int, long)`，`nm -C add.o` 显示 `T add(int, int)`。能链接成功吗？

   <details markdown="1"><summary>答案</summary>

   不能。参数类型编进了符号名，`_Z3addil` 和 `_Z3addii` 是两个名字，报 `undefined reference to 'add(int, long)'`。`main.cpp` 看到的声明和真正的定义不一致。

   </details>

4. 库用 `-fvisibility=hidden` 编译，头文件里声明了 `int f();`，没有加导出标记。库里的其他 `.cpp` 能调用 `f` 吗？库外的程序呢？

   <details markdown="1"><summary>答案</summary>

   库里能，库外不能。`f` 在 `.o` 里是 `T`，做成 `.so` 时能被同一个库的其他 `.o` 用到；但它不在 `.so` 对外的符号里，库外的程序链接时报 `undefined reference`。

   </details>

5. 程序链接时加了 `-L/opt/foo/lib -lfoo`，链接成功，运行时报 `libfoo.so: cannot open shared object file`。为什么？给出两种解决办法。

   <details markdown="1"><summary>答案</summary>

   `-L` 只对链接器有效，加载器不知道这个目录。可以链接时加 `-Wl,-rpath,/opt/foo/lib`，或者运行时设 `LD_LIBRARY_PATH=/opt/foo/lib`。

   </details>

6. 用 C++ 写了 `int plugin_init() { … }`，编成 `.so`，`dlsym(lib, "plugin_init")` 返回空指针。为什么？

   <details markdown="1"><summary>答案</summary>

   C++ 编译器把它的符号改成了 `_Z11plugin_initv`。在函数前面加 `extern "C"` 关掉修饰，就能按原名找到。如果编译时用了 `-fvisibility=hidden`，还要加导出标记。

   </details>

[^q0]: 不需要知道。`extern PyObject* initModule(void);` 是声明，说明有这么一个函数。编译器据此生成一条调用，地址空着，函数体在 `torch/csrc/Module.cpp` 里，由链接器和加载器接上。详见[第二章](#二四个阶段一个-cpp-是怎么变成机器码的)和[第三章](#三翻译单元声明与定义头文件)。
[^q1]: Python 用 `dlopen` 打开 `.so`，再用 `dlsym` 按字符串 `PyInit_` 加模块名去找入口。模块名是 `_C`，所以函数必须叫 `PyInit__C`，并且不能被 C++ 修饰成别的名字。详见[第六章](#六动态链接与加载)。
[^q2]: 它让函数出现在动态库对外的符号里，外面才能按名字找到。去掉 `stub.c` 里的那段声明仍然能 `import`：从 Python 3.9 起，`PyMODINIT_FUNC` 展开时自己带着 `visibility("default")`。详见[第五章](#五目标文件库与符号)。
[^q3]: `_C` 的 `NEEDED` 里记着 `libtorch_python.so`，rpath 里写着 `$ORIGIN/lib`。加载 `_C` 时，加载器到它旁边的 `lib/` 目录找到这个库，按名字查到 `initModule`，填上地址。详见[第六章](#六动态链接与加载)。
[^q4]: 预处理把头文件粘贴进来，得到翻译单元；编译和汇编把它变成目标文件 `.o`；链接把几个 `.o` 和库合成 `.so` 或程序；运行时加载器再找到并装入依赖的 `.so`。头文件找不到是预处理，没有声明或类型不对是编译，`undefined reference` 和 `multiple definition` 是链接，`cannot open shared object file` 和 `undefined symbol` 是加载。前两类查源码和头文件，链接错误查链接命令和符号，加载错误查库的搜索路径和版本。详见[第二章](#二四个阶段一个-cpp-是怎么变成机器码的)。
