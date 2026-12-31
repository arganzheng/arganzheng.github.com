---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（03）：工程布局——命名空间、库的分层与 CMake"
subtitle: "Project Layout: Namespaces, Library Layering and CMake"
tags: [C++, AI, AI-Infra]
catalog: true
date: 2026-02-04
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 PyTorch v2.14.0 发布于本文日期之后。

[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)用三个小文件编出了一个程序。PyTorch 有几千个 `.cpp`，它们没有编进一个大库，而是分成了好几个：

```text title="pip install torch==2.14.0（CPU 版）之后的 site-packages/torch/，只列主要的库"
torch/
├── _C.cpython-312-x86_64-linux-gnu.so     11 KB
└── lib/
    ├── libc10.so                         1.6 MB
    ├── libtorch_cpu.so                   438 MB
    ├── libtorch.so                         8 KB
    ├── libtorch_python.so                 33 MB
    └── libtorch_global_deps.so             8 KB
```

看到这几个文件，自然会问：

- `import torch` 加载了其中哪几个，先后顺序是什么？[^q0]
- 它们之间谁依赖谁？[^q1]
- 名字最像主角的 `libtorch.so` 只有 8 KB。代码里的 `torch::Tensor` 在它里面吗？[^q2]

本文要回答的核心问题是：

> **几千个源文件怎样组织成几个库？自己写的扩展该链接哪一个？[^q3]**

## 一、总览

一个 `.cpp` 有三个互不相干的属性：代码写在哪个**命名空间**里，文件放在哪个**目录**下，编出来进了哪个**库**。Java 里包名决定目录，一个模块又打成一个 jar，三者基本对齐；C++ 里它们各由一套机制决定。本文先讲名字，再讲目录怎样变成库，然后看 PyTorch 的真实做法，最后自己建一个。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先讲名字，再讲库，然后看 PyTorch 怎样构建，最后自己建一个
flowchart TB
    subgraph DIM["名字和库是两回事：名字由命名空间定，进哪个库由 CMake 定（第二、三章）"]
        direction TB
        C2["<b>命名空间（第二章）</b><br/>• low、mid、top 三层小例子<br/>• 对应 c10、at、torch<br/>• 前缀不说明它在哪个库"]
        C3["<b>目录怎样编成库（第三章）</b><br/>• CMake 的两步<br/>• 小工程 layers 分三步搭<br/>• PUBLIC 与 PRIVATE<br/>• 扩展链接哪一个"]
        C2 -- "名字说明不了，那由谁决定" --> C3
    end
    C4["<b>PyTorch 的构建与打包（第四章）</b><br/>• 小工程的每条命令，在 PyTorch 里的写法<br/>• _C 怎么编出来<br/>• 从源码到 wheel"]
    C5["<b>mini-c10 的第一个库（第五章）</b><br/>• 四个文件，编成一个库<br/>• 最小的 CMakeLists.txt"]
    C3 -- "同样的命令，放大几千倍" --> C4
    C4 -- "照这个结构自己建" --> C5
    classDef dim fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef real fill:#fde7c8,stroke:#c98a00,color:#222
    classDef prac fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2,C3 dim
    class C4 real
    class C5 prac
```

**说明**：

- **命名空间**：给名字分层，避免重名。它只影响名字，不影响代码进哪个库（[第二章](#二命名空间)）。
- **目录怎样编成库**：由 CMake 的描述文件决定。用一个小工程做出 PyTorch 用到的每一种情况（[第三章](#三目录怎样编成库cmake-与-pytorch-的库布局)）。
- **PyTorch 的构建与打包**：小工程的每条命令在 PyTorch 里都能找到对应的一行（[第四章](#四pytorch-的构建与打包)）。
- **mini-c10**：本系列的练手项目，从这里开始建（[第五章](#五mini-c10-的第一个库)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 主线与章节安排 |
| 二 | 命名空间 | 名字怎样查找<br/>`c10`、`at`、`torch` 三层<br/>一个命名空间分在几个库里 |
| 三 | 目录怎样编成库 | CMake 是什么<br/>一个库 → 库依赖库 → 空壳库<br/>`PUBLIC` 与 `PRIVATE`<br/>PyTorch 的库布局、`import torch`<br/>扩展链接哪一个 |
| 四 | PyTorch 的构建与打包 | 命令对照、`_C`、wheel |
| 五 | mini-c10 的第一个库 | 目录、`Version.h`、最小的 `CMakeLists.txt` |
| 六 | 本文小结 | 一张全图、开头几个问题的答案、配套代码 |
| 七 | 自测 | 六道题 |

Table: 本文的章节安排

## 二、命名空间

### 1. 名字怎样查找

命名空间把名字分组，不同组里可以有同名的函数。下面三个命名空间一层套一层：

```cpp title="names.cpp：三层命名空间"
#include <cstdio>

namespace low { int size() { return 1; }  int ones() { return 10; } }
namespace mid { using namespace low; }
namespace top { using namespace mid;      int ones() { return 30; } }

int main() {
  std::printf("%d %d\n", top::size(), top::ones());
}
```

```text title="输出"
1 30
```

`using namespace low;` 的意思是：在这里找不到的名字，再去 `low` 里找。于是：

![top::size 与 top::ones 的查找：size 在 top、mid 里都没有，到 low 找到；ones 在 top 里就有，low 里的那个用不到](/img/in-post/cpp-project-layout-namespaces-libraries-and-cmake-name-lookup.svg)

- `top::size()`：`top` 里没有，`mid` 里也没有，到 `low` 找到，返回 1。
- `top::ones()`：`top` 自己有，就用自己的，返回 30。`low` 里的那个被挡住了。

PyTorch 的 `torch`、`at`、`c10` 就是这三层。

> [!NOTE] 忘写命名空间时的报错
> 把 `low::size()` 写成 `size()`，`clang++` 会提示 `use of undeclared identifier 'size'; did you mean 'low::size'?`。名字对，只是少了前缀，照提示补上。

### 2. 符号里记的是定义它的命名空间

编译之后，命名空间只剩下符号名里的一段：

```bash title="names 的符号"
nm names | grep -E 'size|ones'
# T _ZN3low4onesEv
# T _ZN3low4sizeEv
# T _ZN3top4onesEv
```

`3low` 是 3 个字符的 `low`，`4size` 是 4 个字符的 `size`。代码里写的是 `top::size()`，符号却是 `low::size`，里面没有 `top`。**符号记的是在哪里定义，不是从哪里叫它。**

所以在 `nm` 的输出里找 `torch::Device` 是找不到的，要找 `c10::Device`。

> [!NOTE] Java 经验参照：package 与 namespace
> - 一个 Java 源文件只能属于一个包，class 文件的目录必须和包名一致。C++ 的 `namespace` 是一对花括号，一个文件里可以写几个，同一个命名空间也可以分散在很多文件里，和目录没有关系。
> - Java 的 `import` 只对写它的那个文件有效。头文件里的 `using namespace` 会影响每一个包含它的文件，所以自己写头文件时不要在最外层写 `using namespace`。

### 3. `c10`、`at`、`torch` 三层

| 命名空间 | 主要目录 | 主要的库 | 放什么 | Python 里见过的 |
|---|---|---|---|---|
| `c10` | `c10/` | `libc10.so` | 设备、dtype、内存分配，不含任何算子 | `torch.device`、`torch.dtype` |
| `at` | `aten/src/ATen/` | `libtorch_cpu.so`、`libtorch_cuda.so` | `Tensor` 类和全部算子 | `torch.Tensor`、`torch.add` |
| `torch` | `torch/csrc/` | `libtorch_cpu.so`、`libtorch_python.so` | 自动求导、`torch::nn`、Python 绑定 | `torch.nn`、`torch.autograd` |

Table: PyTorch 的三层命名空间

依赖只有一个方向：`torch` 用 `at`，`at` 用 `c10`，反过来不行。`c10` 是 Caffe2 和 ATen 合起来的谐音（C-ten），Caffe2 是早年并入 PyTorch 的另一个框架。

连接三层的就是上一节的写法。两行分别在两个头文件里：

```cpp title="三层命名空间的两处连接（torch/headeronly/macros/Macros.h 与 torch/types.h）"
namespace at { using namespace c10; }      // at::Device 找到 c10::Device
namespace torch { using namespace at; }    // torch::Tensor 找到 at::Tensor
```

和小例子对照：

| 写法 | 实际找到的 | 小例子里的对应 |
|---|---|---|
| `torch::Device` | `c10::Device` | `top::size` |
| `torch::Tensor` | `at::Tensor` | 在 `mid` 找到 |
| `torch::ones` | `torch::ones` 自己的版本 | `top::ones` |

Table: torch:: 前缀的名字实际来自哪里

`torch::ones` 是有意挡住 `at::ones` 的：前者会记录自动求导需要的信息，后者不会。写 C++ 前端代码时用 `torch::` 前缀，就能拿到支持求导的那一个。

> [!NOTE] 读源码时会遇到的其他命名空间
>
> | 命名空间 | 含义 |
> |---|---|
> | `at::native` | 算子的实现，`add`、`empty_like` 的函数体在这里 |
> | `at::cuda`、`c10::cuda` | CUDA 相关 |
> | 名字里有 `impl`、`detail` | 实现细节，外面不要用 |
> | `torch::stable` | 给扩展用的稳定接口，可以跨 PyTorch 版本 |
>
> Table: 其他常见的命名空间
>
> 老代码里的 `Variable` 就是 `Tensor`，两个类早已合并，只留下别名。vLLM 的 `csrc/` 主要用 `vllm` 这个命名空间，移植来的量化 kernel 保留了原来的名字。

### 4. 一个命名空间可以分在几个库里

命名空间不决定代码进哪个库。`torch::autograd` 里的两个类就分在两个库里：

| 类 | 源文件 | 库 |
|---|---|---|
| `torch::autograd::Engine` | `torch/csrc/autograd/engine.cpp` | `libtorch_cpu.so` |
| `torch::autograd::PyNode` | `torch/csrc/autograd/python_function.cpp` | `libtorch_python.so` |

Table: 同一个命名空间、同一个目录，两个库

命名空间相同，连目录都相同。区别在于第二个文件用到了 Python 对象：**包含 `Python.h` 的进 `libtorch_python.so`，不包含的进 `libtorch_cpu.so`**。这样不带 Python 的 C++ 程序也能用 PyTorch。

那么，一个文件进哪个库，写在哪里？

## 三、目录怎样编成库：CMake 与 PyTorch 的库布局

### 1. CMake 是什么

《编译模型》里手写的命令，文件一多就写不过来了。CMake 让你在 `CMakeLists.txt` 里描述有哪些库、各由哪些文件组成、谁依赖谁，再由它生成编译命令。它自己不编译，所以构建分两步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：CMake 构建的两步：先生成构建文件，再由 Make 或 Ninja 调用编译器
flowchart LR
    A["<b>CMakeLists.txt</b><br/>手写的描述"] -- "① 配置<br/>cmake -S . -B build" --> B["<b>build/</b><br/>Makefile 或 build.ninja"]
    B -- "② 构建<br/>cmake --build build" --> C["<b>库和程序</b><br/>由 g++ 编出来"]
```

`-S` 是源码目录，`-B` 是放产物的目录。改了 `.cpp` 只需要重做第 ② 步。

CMake 把一个库或一个可执行文件叫一个 **target**（目标）。每条命令都能对上一个手写的参数：

| CMake 命令 | 作用 | 手写时的参数 |
|---|---|---|
| `add_library(base SHARED a.cpp)` | 用这些文件编一个动态库 | `g++ -shared -fPIC a.cpp -o libbase.so` |
| `add_executable(app main.cpp)` | 编一个程序 | `g++ main.cpp -o app` |
| `target_include_directories(base … 目录)` | 头文件在哪找 | `-I目录` |
| `target_link_libraries(app … base)` | 链接哪个库 | `-L. -lbase`，外加 rpath |
| `set(CMAKE_CXX_STANDARD 20)` | 语言标准 | `-std=c++20` |

Table: CMake 命令与手写 g++ 参数的对应

> [!NOTE] Java 经验参照：CMake 不管下载依赖
> Maven 一条命令既下载依赖，又编译、打包。CMake 只管描述和生成，依赖要事先装好，或者作为源码放进仓库。

### 2. 小工程第一步：一个库，一个程序

下面用一个小工程 `layers` 做出 PyTorch 用到的每一种情况，分三步搭。第一步只有一个库和一个程序：

<div class="code-tabs" data-labels="base/device.h|base/device.cpp|main.cpp" markdown="1">

```cpp title="step1/base/device.h"
#pragma once
#include <string>
namespace base { std::string device_name(); }
```

```cpp title="step1/base/device.cpp"
#include <base/device.h>
namespace base { std::string device_name() { return "cpu"; } }
```

```cpp title="step1/main.cpp"
#include <base/device.h>
#include <iostream>
int main() { std::cout << base::device_name() << '\n'; }
```

</div>

```cmake title="step1/CMakeLists.txt"
cmake_minimum_required(VERSION 3.25)
project(layers CXX)
set(CMAKE_CXX_STANDARD 20)

add_library(base SHARED base/device.cpp)
target_include_directories(base PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(app main.cpp)
target_link_libraries(app PRIVATE base)
```

前三行每个工程都有。`${CMAKE_CURRENT_SOURCE_DIR}` 是 `CMakeLists.txt` 所在的目录。`PUBLIC` 和 `PRIVATE` 在第 5 节讲。

```bash title="配置、构建、运行"
cmake -S . -B build
cmake --build build
./build/app        # cpu
```

> [!WARNING] 新加的 .cpp 要写进清单
> Maven 会自动扫描源码目录，`add_library` 只编译清单里列出的文件。新建了 `.cpp` 却忘了写进去，编译器根本不知道有它，链接时报 `undefined reference`，指向新写的那个函数。

### 3. 第二步：库依赖库

加两个目录，合成第二个库 `core`。它调用 `base` 里的函数：

<div class="code-tabs" data-labels="ops/add.h|ops/add.cpp|front/engine.h|front/engine.cpp|main.cpp" markdown="1">

```cpp title="step2/ops/add.h"
#pragma once
namespace ops { int add(int a, int b); }
```

```cpp title="step2/ops/add.cpp"
#include <ops/add.h>
namespace ops { int add(int a, int b) { return a + b; } }
```

```cpp title="step2/front/engine.h"
#pragma once
#include <string>
namespace front { std::string run(); }
```

```cpp title="step2/front/engine.cpp"
#include <front/engine.h>
#include <base/device.h>
#include <ops/add.h>
namespace front {
std::string run() {
  return "1 + 2 = " + std::to_string(ops::add(1, 2)) + " on " + base::device_name();
}
}  // namespace front
```

```cpp title="step2/main.cpp"
#include <front/engine.h>
#include <iostream>
int main() { std::cout << front::run() << '\n'; }
```

</div>

```cmake title="step2/CMakeLists.txt 新增和改动的几行"
add_library(core SHARED ops/add.cpp front/engine.cpp)
target_link_libraries(core PUBLIC base)

add_executable(app main.cpp)
target_link_libraries(app PRIVATE core)
```

运行输出 `1 + 2 = 3 on cpu`。这一步出现了两种新情况：

1. **两个目录合进一个库**：`core` 的清单里，一个文件来自 `ops/`，一个来自 `front/`。目录和库没有固定关系，只看清单。
2. **库依赖库**：`core` 用到 `base`，依赖记在 `libcore.so` 里。《编译模型》讲过，这条记录叫 `NEEDED`，运行时加载器按它去找库。

### 4. 第三步：空壳库与拆开的目录

第三步再加两个库，把 PyTorch 用到的情况补齐。`front/` 多了一个文件，`main.cpp` 改成只调用它：

<div class="code-tabs" data-labels="front/bind.h|front/bind.cpp|main.cpp" markdown="1">

```cpp title="step3/front/bind.h"
#pragma once
namespace front { void print_result(); }
```

```cpp title="step3/front/bind.cpp"
#include <front/bind.h>
#include <front/engine.h>
#include <iostream>
namespace front { void print_result() { std::cout << run() << '\n'; } }
```

```cpp title="step3/main.cpp"
#include <front/bind.h>
int main() { front::print_result(); }
```

</div>

```cmake title="step3/CMakeLists.txt 从 base 开始的部分"
# !ref lay-base +1
add_library(base SHARED base/device.cpp)
target_include_directories(base PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# !ref lay-core
add_library(core SHARED ops/add.cpp front/engine.cpp)
target_link_libraries(core PUBLIC base)

file(WRITE ${CMAKE_BINARY_DIR}/empty.cpp "")
# !ref lay-shell +1
add_library(shell SHARED ${CMAKE_BINARY_DIR}/empty.cpp)
target_link_libraries(shell PUBLIC core)

# !ref lay-binding
add_library(binding SHARED front/bind.cpp)
target_include_directories(binding PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# !ref lay-private
target_link_libraries(binding PRIVATE shell)

add_executable(app main.cpp)
# !ref lay-app
target_link_libraries(app PRIVATE binding)
```

```mermaid
%% 图：小工程 layers：每条边由哪一条 CMake 命令产生
flowchart TD
    subgraph SRC["源码目录"]
        F1["base/device.cpp"]
        F2["ops/add.cpp"]
        F3["front/engine.cpp"]
        F4["front/bind.cpp"]
        F5["main.cpp"]
    end
    subgraph OUT["build/ 里的产物"]
        L1["libbase"]
        L2["libcore"]
        L3["<b>libshell</b><br/>空壳，没有符号"]
        L4["libbinding"]
        APP["app"]
    end
    F1 -->|"add_library(base …)"| L1
    F2 -->|"add_library(core …)"| L2
    F3 -->|"add_library(core …)"| L2
    F4 -->|"add_library(binding …)"| L4
    F5 -->|"add_executable(app …)"| APP
    L2 -.->|"core PUBLIC base"| L1
    L3 -.->|"shell PUBLIC core"| L2
    L4 -.->|"binding PRIVATE shell"| L3
    APP -.->|"app PRIVATE binding"| L4
```

新增的两种情况：

- **一个目录拆进两个库**：`front/` 的 `engine.cpp` 在 [`core`](#lay-core) 里，`bind.cpp` 在 [`binding`](#lay-binding) 里。`front::` 这个命名空间也就分在了两个库里。
- **空壳库**：[`shell`](#lay-shell) 由一个空文件编成，里面没有任何函数，只有一条对 `core` 的依赖。它的用处是当一个统一的入口：下游只写 `shell`，将来背后换成别的库，下游不用改。

> [!NOTE] Linux 上空壳需要 --no-as-needed
> Linux 的链接器默认很节省：链接了一个动态库，却没用到它的任何函数，就不记进 `NEEDED`。空壳恰好什么都没用，依赖会被丢掉。实测 `layers` 在两种设置下的 `NEEDED`：
>
> | | 默认 | 加 `-Wl,--no-as-needed` |
> |---|---|---|
> | `libshell.so` | 没有 | `libcore.so`、`libbase.so` |
> | `libbinding.so` | `libcore.so` | `libshell.so`、`libcore.so`、`libbase.so` |
>
> Table: 链接器默认设置下，空壳的依赖被丢掉
>
> 所以第三步的 `CMakeLists.txt` 开头还有一句 `add_link_options(-Wl,--no-as-needed)`。PyTorch 顶层的 `CMakeLists.txt` 也为 Linux 加了这个选项。

### 5. 依赖怎样传给下游：`PUBLIC` 与 `PRIVATE`

#### 5.1 依赖会不会传下去

构建时加上 `VERBOSE=1`，可以看到 CMake 实际发出的链接命令。去掉和依赖无关的参数，`binding` 和 `app` 的是：

```text title="libbinding 与 app 的链接命令（VERBOSE=1 cmake --build build）"
g++ -shared -o libbinding.so bind.cpp.o  libshell.so libcore.so libbase.so
g++ main.cpp.o -o app  libbinding.so
```

`binding` 在 `CMakeLists.txt` 里[只写了 `shell`](#lay-private)，命令里却有三个库。`app` [写了 `binding`](#lay-app)，命令里就只有一个。规则是：**`PUBLIC` 的依赖会传给链接它的下游，`PRIVATE` 的到此为止。**

- `binding` 链接 `shell`。`shell PUBLIC core`，`core PUBLIC base`，一路传了过来。
- `app` 链接 `binding`。`binding PRIVATE shell`，到这里就断了。

把 `binding PRIVATE shell` 改成 `PUBLIC` 再构建，`app` 的命令就变成四个库：

| `binding` 对 `shell` 的关键字 | `app` 的链接命令里的库 |
|---|---|
| `PRIVATE` | `libbinding` |
| `PUBLIC` | `libbinding`、`libshell`、`libcore`、`libbase` |

Table: 改一个关键字之后，app 的链接命令

#### 5.2 传下去的还有头文件路径

[`base` 的头文件目录](#lay-base)写成 `PUBLIC`，于是 `core`、`shell`、`binding` 都不用再写。到了 `app`，被 `PRIVATE` 挡住了，所以 `binding` 自己又写了一遍。去掉那一行，`main.cpp` 就编译不过：

```text title="去掉 binding 的 target_include_directories 之后"
main.cpp:1:10: fatal error: front/bind.h: No such file or directory
```

文件明明就在那里。遇到这种报错，先查上游的关键字是不是 `PRIVATE`。

#### 5.3 三个关键字怎么选

判断方法只有一条：**别人包含我的头文件时，需不需要它？**

| 关键字 | 自己用 | 传给下游 | 什么时候选 | PyTorch 里的例子 |
|---|---|---|---|---|
| `PRIVATE` | 是 | 否 | 只在自己的 `.cpp` 里用到 | `c10` 用 `fmt` 拼字符串 |
| `PUBLIC` | 是 | 是 | 自己的头文件里也用到 | `torch_cpu` 的头文件包含 `c10` 的头文件 |
| `INTERFACE` | 否 | 是 | 自己没有东西要编 | `headeronly` 只有头文件，但用它的人需要头文件路径 |

Table: 三个关键字的选择

#### 5.4 关键字不影响运行时

`app` 只链接了 `libbinding`，运行时四个库照样全部加载：

```text title="ldd build/app，只留 layers 自己的库"
libbinding.so => .../build/libbinding.so
libshell.so => .../build/libshell.so
libcore.so => .../build/libcore.so
libbase.so => .../build/libbase.so
```

加载器会顺着每个库自己的 `NEEDED` 往下找。`PRIVATE` 只是不让下游在编译和链接时看见它，**运行时这个库仍然必须找得到**。

> [!NOTE] Java 经验参照：api 与 implementation
> `PUBLIC` 像 Gradle 的 `api`，`PRIVATE` 像 `implementation`：都在决定我的依赖要不要出现在下游的编译环境里，运行时则都需要。

### 6. PyTorch 的库布局

`layers` 放大几千倍，就是 PyTorch：

| 小工程 | PyTorch | 情况 |
|---|---|---|
| `base/` → `libbase` | `c10/` → `libc10.so` | 一个目录一个库 |
| `ops/`、`front/engine.cpp` → `libcore` | `aten/`、`torch/csrc/` 里不含 `Python.h` 的 → `libtorch_cpu.so` | 两个目录合进一个库 |
| `front/bind.cpp` → `libbinding` | `torch/csrc/` 里含 `Python.h` 的 → `libtorch_python.so` | 一个目录拆进两个库 |
| `libshell` | `libtorch.so` | 空壳 |
| `main.cpp` → `app` | `stub.c` → `_C.cpython-*.so` | 只依赖最上面的库 |

Table: 小工程 layers 与 PyTorch 的对应

CUDA 版还多两个库，完整的图如下。实线是源码编进哪个库，虚线是库依赖哪个库：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：PyTorch 源码目录到 torch/lib 里的 .so：实线是编进哪个库，虚线是库依赖哪个库
flowchart TD
    subgraph SRC[源码目录]
        C10[c10/]
        ATEN[aten/src/ATen/]
        CSRC_CPP["<b>torch/csrc/ 中不含 Python.h 的部分</b><br/>• autograd 引擎<br/>• jit<br/>• api/<br/>• distributed 核心"]
        CSRC_PY["<b>torch/csrc/ 中含 Python.h 的部分</b><br/>• Module.cpp<br/>• autograd/python_*.cpp<br/>• utils/pybind.h"]
        STUB[torch/csrc/stub.c]
    end
    subgraph LIB[torch/lib/ 里的 .so]
        LC10[libc10.so]
        LC10CUDA[libc10_cuda.so]
        LCPU[libtorch_cpu.so]
        LCUDA[libtorch_cuda.so]
        LTORCH["<b>libtorch.so</b><br/>空壳，只有 DT_NEEDED"]
        LPY[libtorch_python.so]
        LGD["<b>libtorch_global_deps.so</b><br/>空壳，只有 DT_NEEDED"]
    end
    CEXT[torch/_C.cpython-*.so]
    C10 --> LC10
    C10 -->|c10/cuda/| LC10CUDA
    ATEN --> LCPU
    ATEN -->|aten/src/ATen/cuda/、native/cuda/| LCUDA
    CSRC_CPP --> LCPU
    CSRC_PY --> LPY
    STUB --> CEXT
    LC10CUDA -.->|NEEDED| LC10
    LCPU -.->|NEEDED| LC10
    LCUDA -.->|NEEDED| LCPU
    LCUDA -.->|NEEDED| LC10CUDA
    LTORCH -.->|NEEDED| LCPU
    LTORCH -.->|NEEDED| LCUDA
    LPY -.->|NEEDED| LTORCH
    CEXT -.->|NEEDED| LPY
```

`libtorch.so` 是空壳，所以只有 8 KB，`torch::Tensor` 不在里面。空壳的好处也在图上：下游只写一个 `-ltorch`，装的是 CPU 版还是 CUDA 版都一样写。

用 `readelf` 看装好的 CPU 版，每个库的 `NEEDED` 和图上的虚线一致：

```text title="PyTorch v2.14.0 CPU 版：各个库的 NEEDED，只留 PyTorch 自己的库"
_C.cpython-312-x86_64-linux-gnu.so   libtorch_python.so
libtorch_python.so                   libtorch.so  libshm.so  libtorch_cpu.so  libc10.so
libtorch.so                          libtorch_cpu.so
libtorch_cpu.so                      libc10.so
libc10.so                            （没有）
```

### 7. `import torch` 时加载了什么

#### 7.1 两次加载

```mermaid
%% 图：import torch 的加载时序
sequenceDiagram
    participant PY as Python 解释器
    participant LD as ld.so
    participant CEXT as torch/_C.*.so
    participant LPY as libtorch_python.so
    PY->>LD: dlopen libtorch_global_deps.so，RTLD_GLOBAL
    Note over LD: 加载它依赖的第三方库：libgomp、cudart 等
    PY->>LD: dlopen torch/_C.*.so，RTLD_LOCAL
    Note over LD: 按 rpath $ORIGIN/lib 找到，一层层加载<br/>libtorch_python → libtorch → libtorch_cpu、libtorch_cuda → libc10、libc10_cuda、libshm
    LD->>LPY: 运行各库的启动代码，算子注册进 Dispatcher
    LD-->>PY: 返回 _C 的句柄
    PY->>CEXT: dlsym PyInit__C 并调用
    CEXT->>LPY: initModule()
    LPY-->>PY: torch._C 模块对象
```

`torch/__init__.py` 先后加载了两个库：

1. `libtorch_global_deps.so`，又是一个空壳，只为带进第三方库。CPU 版带进的是 OpenMP 的 `libgomp`，CUDA 版还有 CUDA runtime。
2. `_C`，它一层层带进 PyTorch 自己的全部库，和 `app` 带进四个库是同一回事。

库加载时要运行自己的启动代码。被依赖的先运行，所以顺序和依赖方向相反：

```text title="LD_DEBUG=files python -c 'import torch'：各库启动代码的运行顺序（CPU 版）"
libgomp.so.1
libtorch_global_deps.so
libc10.so
libtorch_cpu.so
libshm.so
libtorch.so
libtorch_python.so
_C.cpython-312-x86_64-linux-gnu.so
```

几千个算子就在 `libtorch_cpu.so` 这一步注册好，比 `_C` 早。这是怎么做到的，在[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)里讲。

#### 7.2 为什么分成两次（进阶，可先跳过）

`dlopen` 加载一个库时，可以选择它的符号给谁看：

- `RTLD_LOCAL`：只有它自己和它的依赖能看到。
- `RTLD_GLOBAL`：之后加载的所有库都能看到。

两类库的需要正好相反：

- **OpenMPI 这类库**会在运行中再去加载插件，插件要回头找它们的符号，所以必须全局可见。
- **PyTorch 自己的库**有大量 C++ 符号。如果全局可见，可能和进程里别的 C++ 库重名，互相顶替，造成难查的崩溃。

于是第一次用 `RTLD_GLOBAL`，第二次用 `RTLD_LOCAL`：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：import torch 时两种符号作用域：运行时依赖库进全局作用域，libtorch 自己留在局部作用域
flowchart TB
    PY["<b>torch/__init__.py</b><br/>1. _load_global_deps()<br/>2. from torch._C import *"]
    subgraph GS["全局作用域（RTLD_GLOBAL）"]
        GD["<b>libtorch_global_deps.so</b><br/>• 空文件 empty.c 编成<br/>• 只有 DT_NEEDED"]
        DEPS["libgomp、cudart 等第三方库"]
        GD -->|"DT_NEEDED"| DEPS
    end
    subgraph LS["局部作用域（RTLD_LOCAL）"]
        EXT["<b>torch/_C.cpython-312-….so</b><br/>stub.c 编成，导出 PyInit__C"]
        TP["libtorch_python.so"]
        TC["libtorch_cpu.so"]
        C10["libc10.so"]
        EXT -->|"DT_NEEDED"| TP
        TP -->|"DT_NEEDED"| TC
        TC -->|"DT_NEEDED"| C10
    end
    PY -->|"第 1 步：ctypes.CDLL(…, RTLD_GLOBAL)"| GD
    PY -->|"第 2 步：import 按 RTLD_LOCAL 做 dlopen"| EXT
    TC -.->|"已加载，直接复用"| DEPS
    DEPS --> PLUG["<b>OpenMPI 等库自己加载的插件</b><br/>在全局作用域里找宿主库的符号：找得到"]
    C10 ~~~ OTHER["<b>进程里其他带 C++ 符号的库（如 OpenCV）</b><br/>解析不到 libtorch 的符号，互不覆盖"]
    classDef glob fill:#fde7c8,stroke:#c98a00,color:#222
    classDef loc fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef note fill:#f6f6f6,stroke:#999,color:#222
    class GD,DEPS glob
    class EXT,TP,TC,C10 loc
    class PLUG,OTHER note
```

源码里的注释写明了两个原因，分别在 `caffe2/CMakeLists.txt` 的 `Note [Global dependencies]` 和 `torch/__init__.py`：

```python title="torch/__init__.py：先加载第三方依赖，再导入 _C"
    # Easy way.  You want this most of the time, because it will prevent
    # C++ symbols from libtorch clobbering C++ symbols from other
    # libraries, leading to mysterious segfaults.
    # ...
    if USE_GLOBAL_DEPS:
        _load_global_deps()
    from torch._C import *  # noqa: F403
```

### 8. 自己的扩展链接哪一个

原则很简单：**用了谁的函数，就链接谁。**

| 用到的 | 在哪个库 | 链接参数 |
|---|---|---|
| `c10::Device` 的函数、`c10::Error` | `libc10.so` | `-lc10` |
| `at::Tensor` 的方法、`at::empty_like`、`TORCH_LIBRARY` 注册算子 | `libtorch_cpu.so` | `-ltorch_cpu` |
| CUDA 的 stream 和设备切换 | `libc10_cuda.so`、`libtorch_cuda.so` | `-lc10_cuda -ltorch_cuda` |
| 在 C++ 和 Python 之间传 `torch.Tensor` | `libtorch_python.so` | `-ltorch_python` |

Table: 扩展用到的东西在哪个库

不确定时直接问库。`T` 表示这个库里有它的定义：

```bash title="查一个函数在哪个库"
cd $(python -c 'import torch, os; print(os.path.dirname(torch.__file__))')/lib
nm -DC libtorch_cpu.so | grep 'T at::_ops::empty_like::call'
# 0000000002ccbf00 T at::_ops::empty_like::call(at::Tensor const&, ...)
nm -DC libtorch_python.so | grep 'T THPVariable_Wrap'
# 000000000086d440 T THPVariable_Wrap(at::TensorBase&&)
```

用 `torch.utils.cpp_extension` 编译扩展时，不用自己写这些参数，`CppExtension` 默认加上 `c10`、`torch`、`torch_cpu`、`torch_python`。

> [!NOTE] 进阶：vLLM 不链接 libtorch_python
> `libtorch_python.so` 用到了随 Python 版本变化的接口，链接了它，扩展就只能用在一个 Python 版本上。vLLM 的扩展只链接 `torch` 这一个 CMake 目标，由它带进 `libtorch_cpu.so`、`libtorch_cuda.so` 和 `libc10.so`，算子全部通过 `TORCH_LIBRARY` 注册，不直接传 Python 对象。[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)会讲这种做法。

### 9. 看到一个名字，怎样找到它的源文件和库

以 `at::empty_like` 为例：

1. `at::` 开头，是一个算子。算子都声明在 `aten/src/ATen/native/native_functions.yaml` 里，查到 `CompositeExplicitAutograd: empty_like`，冒号后面是实现它的函数名。
2. 实现都在 `at::native` 里，在 `aten/src/ATen/native/` 下搜 `Tensor empty_like(`，找到 `TensorFactories.cpp`。
3. 文件进哪个库，查 `build_variables.bzl`。`TensorFactories.cpp` 在 CPU 的清单里，所以是 `libtorch_cpu.so`。

不是算子时，从第 2 步开始：按命名空间猜目录，搜到 `.cpp`，再查清单。源码里找不到 `ATen/ops/*.h` 这样的头文件是正常的，它们在构建时才生成。

## 四、PyTorch 的构建与打包

### 1. 小工程的每条命令在 PyTorch 里的写法

| 小工程 | PyTorch v2.14.0 | 文件 |
|---|---|---|
| `add_library(base …)` | `add_library(c10 ${C10_SRCS} ${C10_HEADERS})` | `c10/CMakeLists.txt` |
| `add_library(core …)` | `add_library(torch_cpu ${Caffe2_CPU_SRCS})` | `caffe2/CMakeLists.txt` |
| `target_link_libraries(core PUBLIC base)` | `target_link_libraries(torch_cpu PUBLIC c10)` | `caffe2/CMakeLists.txt` |
| `add_library(shell … empty.cpp)`<br/>`target_link_libraries(shell PUBLIC core)` | `add_library(torch ${DUMMY_EMPTY_FILE})`<br/>`target_link_libraries(torch PUBLIC torch_cpu_library)` | `caffe2/CMakeLists.txt` |
| `target_link_libraries(binding PRIVATE shell)` | `target_link_libraries(torch_python PRIVATE ${TORCH_LIB} …)` | `torch/CMakeLists.txt` |
| `add_executable(app main.cpp)`<br/>`target_link_libraries(app PRIVATE binding)` | `Python_add_library(_C MODULE WITH_SOABI "…/stub.c")`<br/>`target_link_libraries(_C PRIVATE torch_python)` | `torch/CMakeLists.txt` |

Table: 小工程的命令与 PyTorch 的对应

真实文件比小工程多出三样东西：

1. **清单不是手写的。** `c10` 用 `file(GLOB C10_SRCS CONFIGURE_DEPENDS *.cpp core/*.cpp …)` 按通配符收集文件。`c10/cuda/` 不在通配符里，所以它是另一个库。`torch_cpu` 和 `torch_python` 的清单来自 `build_variables.bzl`，外加构建时生成的代码。
2. **默认不导出符号。** 每个库都加了 `-fvisibility=hidden`，只导出标了 `C10_API`、`TORCH_API` 这类宏的函数。
3. **头文件路径是仓库根目录。** 所以 PyTorch 里的包含都从根写起：`#include <c10/core/Device.h>`。

### 2. `_C` 怎么编出来

`_C` 就是[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)开头的那个扩展模块，只有 `stub.c` 一个源文件：

```cmake title="torch/CMakeLists.txt：_C 只有 stub.c 一个源文件（节选）"
  # !ref c-lib
  Python_add_library(_C MODULE WITH_SOABI "${TORCH_SRC_DIR}/csrc/stub.c")
  # !ref c-link
  target_link_libraries(_C PRIVATE torch_python)
  set_target_properties(_C PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/torch"
    # ...
    # !ref c-rpath
    INSTALL_RPATH "${_rpath_portable_origin}/lib"
  )
```

- [`Python_add_library`](#c-lib) 是 CMake 自带的命令，专门编 Python 扩展。`MODULE` 表示只供运行时加载，不给别人链接；`WITH_SOABI` 给文件名加上 `.cpython-312-x86_64-linux-gnu` 这样的后缀。
- [链接 `torch_python`](#c-link)，真正的初始化函数 `initModule` 在那里。
- [`INSTALL_RPATH`](#c-rpath) 在 Linux 上就是 `$ORIGIN/lib`：到自己旁边的 `lib/` 里找库。

为什么不直接把 `libtorch_python.so` 当作模块？因为对文件名的要求不同：

| 文件 | 文件名的要求 |
|---|---|
| Python 扩展模块 | 要带 Python 版本：`_C.cpython-312-x86_64-linux-gnu.so` |
| 供别的扩展链接的库 | 要有固定的名字：`libtorch_python.so`，才能写 `-ltorch_python` |

Table: 两种用途对文件名的要求

15 行的 `stub.c` 把两个要求分开了。

### 3. 从源码到 wheel

执行 `pip install .` 时，pip 读 `pyproject.toml`，把构建交给 `scikit-build-core`。它是一个用 CMake 构建 Python 包的工具，做三件事：运行 CMake 的两步，安装到临时目录，打成 wheel。

```mermaid
%% 图：从 PyTorch 源码到 wheel，再到下游扩展
flowchart TB
    PIP["<b>pip install .</b><br/>pyproject.toml 指定 scikit-build-core"]
    CM["<b>CMake：配置、构建、安装</b><br/>编出全部的库和 _C"]
    subgraph W["wheel 里的 torch/"]
        WC["<b>_C.cpython-*.so</b>"]
        WLIB["<b>lib/</b><br/>libc10.so、libtorch_cpu.so 等"]
        WINC["<b>include/</b><br/>c10、ATen、torch 的头文件"]
        WCM["<b>share/cmake/</b><br/>TorchConfig.cmake"]
    end
    PY["<b>import torch</b>"]
    CPPEXT["<b>cpp_extension</b><br/>用 include/ 和 lib/ 拼出编译命令"]
    VLLM["<b>CMake 工程，比如 vLLM</b><br/>find_package(Torch)"]
    PIP --> CM
    CM --> W
    WC --> PY
    WLIB --> PY
    WLIB --> CPPEXT
    WINC --> CPPEXT
    WINC --> VLLM
    WLIB --> VLLM
    WCM --> VLLM
    classDef wheel fill:#fff7e0,stroke:#c9a227
    class WC,WLIB,WINC,WCM wheel
```

所以装好的 `site-packages/torch/` 不只能给 Python 用，它也是一份完整的 C++ 开发包：头文件、库和 CMake 描述都在。编译扩展时，不管用哪种工具，找的都是这几个目录。

> [!NOTE] setup.py 还在，但不参与构建
> v2.14.0 的 `setup.py` 只把 `install` 和 `develop` 转给 pip，其他命令会报错并给出替代写法。网上用 `python setup.py develop` 编译 PyTorch 的教程，要换成 `pip install --no-build-isolation -v -e .`。

### 4. 各个目标的 `PUBLIC` 与 `PRIVATE`（进阶，可先跳过）

把 CUDA 版的 `target_link_libraries` 画在一张图上。粗实线是 `PUBLIC`，虚线是 `PRIVATE`，箭头指向被依赖的一方：

```mermaid
%% 图：PyTorch 各 CMake target 之间的 PUBLIC 与 PRIVATE 依赖
flowchart TB
    CEXT["<b>_C</b><br/>MODULE，stub.c"]
    TPY["<b>torch_python</b><br/>SHARED"]
    PYDEPS["Python::Module、pybind::pybind11、shm 等"]
    TORCH["<b>torch</b><br/>空壳"]
    TCUDA["torch_cuda"]
    TCPU["torch_cpu"]
    C10CUDA["c10_cuda"]
    C10["c10"]
    HO["<b>headeronly</b><br/>INTERFACE 库，只有头文件"]
    C10PRIV["fmt、nlohmann、moodycamel、dl"]
    CEXT -.->|PRIVATE| TPY
    TPY -.->|PRIVATE| TORCH
    TPY -.->|PRIVATE| PYDEPS
    TORCH ==>|PUBLIC| TCUDA
    TORCH ==>|PUBLIC| TCPU
    TCUDA ==>|PUBLIC| TCPU
    TCUDA ==>|PUBLIC| C10CUDA
    TCPU ==>|PUBLIC| C10
    C10CUDA ==>|PUBLIC| C10
    C10 ==>|PUBLIC| HO
    C10 -.->|PRIVATE| C10PRIV
```

从任何一个目标出发，沿粗实线能走到的都会进入下游的链接命令，遇到虚线为止：

- 扩展链接 `torch`，就自动得到 `torch_cpu`、`torch_cuda` 和 `c10`。
- `_C` 链接 `torch_python`，后面是虚线，所以命令里没有 `torch_cpu`。这和 `app` 链接 `binding` 一样。
- `fmt` 只有 `c10` 自己用，下游不会看到它。

`torch` 到 `torch_cpu`、`torch_cuda` 之间，源码里还隔着 `torch_cpu_library` 这样的中间目标，图里省去了。

## 五、mini-c10 的第一个库

mini-c10 是贯穿本系列的练手项目：仿照 `c10` 和算子分发，自己写一个能跑的小版本。后面每讲完一组机制，就往里加几个文件。这一步只建目录，编出第一个库：

```text title="mini-c10 的第一步"
03-first-library/
├── CMakeLists.txt
├── minic10/core/Version.h
├── minic10/core/Version.cpp
└── examples/demo.cpp
```

目录仿照 `c10/core/`，命名空间叫 `minic10`。

<div class="code-tabs" data-labels="Version.h|Version.cpp|demo.cpp" markdown="1">

```cpp title="minic10/core/Version.h"
#pragma once

namespace minic10 {

const char* version();   // 声明；定义在 Version.cpp，编进库里

}  // namespace minic10
```

```cpp title="minic10/core/Version.cpp"
#include "minic10/core/Version.h"

namespace minic10 {

const char* version() { return "0.1"; }

}  // namespace minic10
```

```cpp title="examples/demo.cpp"
#include <cstdio>
#include "minic10/core/Version.h"

int main() {
  std::printf("mini-c10 %s\n", minic10::version());
}
```

</div>

`Version.cpp` 的第一行就包含自己的头文件，PyTorch 的 `.cpp` 也多是这样写，有两个好处：

- **头文件漏包含了什么，立刻就能发现。** 它前面没有别的 `#include` 替它补上，漏了就编译失败，而不是等到别人单独包含它时才出错。
- **声明和定义对不上时，编译器能查出来。** 比如返回类型改了一边，忘了另一边，就会报错。参数类型不一致查不出来，编译器会当成重载，要到链接时才报。

```cmake title="CMakeLists.txt"
cmake_minimum_required(VERSION 3.18)
project(minic10 CXX)

set(CMAKE_CXX_STANDARD 20)            # 与 PyTorch v2.14.0 一致
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 库：libminic10.so（macOS 上是 libminic10.dylib）
add_library(minic10 SHARED
  minic10/core/Version.cpp
)
# PUBLIC：链接 minic10 的目标也得到这个头文件目录
target_include_directories(minic10 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(minic10 PRIVATE -Wall -Wextra)

# 程序：链接上面的库
add_executable(demo examples/demo.cpp)
target_link_libraries(demo PRIVATE minic10)
```

和小工程的第一步相比，只多了一行 `target_compile_options`：打开编译器的常见警告。它写成 `PRIVATE`，因为用什么警告选项是自己的事，不该影响下游。

```bash title="构建并运行"
cmake -S . -B build
cmake --build build
./build/demo      # mini-c10 0.1
```

现在它只有一个返回版本号的函数。写出第一个 Tensor 之前，要先弄清 C++ 的对象什么时候被复制、什么时候被释放，这是接下来两篇[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)、[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)的内容。

## 六、本文小结

名字、目录、库各走各的路，最后在 wheel 里会合：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：一个 .cpp 的名字、目录与库：从源码到 wheel，再到下游扩展
flowchart TB
    TU["<b>一个 .cpp</b><br/>• 代码写在哪个 namespace 里<br/>• 文件放在哪个目录下"]
    SYM["<b>修饰后的符号名</b><br/>c10::、at::、torch:: 只留下名字前缀"]
    TGT["<b>CMake target</b><br/>• add_library 的源文件清单<br/>• target_link_libraries 的依赖"]
    subgraph LIBS["torch/lib/ 里的库与扩展模块：每一层只依赖右边更低的层"]
        direction LR
        CEXT["_C.cpython-*.so"] --> LPY["libtorch_python.so"]
        LPY --> LCPU["libtorch_cpu.so<br/>（经空壳 libtorch.so）"]
        LCPU --> LC10["libc10.so"]
    end
    WHEEL["<b>wheel：site-packages/torch/</b><br/>• _C.cpython-*.so<br/>• lib/<br/>• include/<br/>• share/cmake/"]
    RUN["<b>import torch</b><br/>加载 _C，加载器沿 NEEDED<br/>把整条链加载进来"]
    EXT["<b>下游扩展</b><br/>• cpp_extension<br/>• vLLM 的 find_package(Torch)"]
    TU -- "namespace 关键字（第二章）" --> SYM
    TU -- "目录由谁收进清单（第三章）" --> TGT
    SYM -- "符号进哪个库与前缀无关（第二章）" --> LIBS
    TGT -- "编译、链接（第四章）" --> LIBS
    LIBS -- "scikit-build-core 打包（第四章）" --> WHEEL
    WHEEL -- "加载（第三章）" --> RUN
    WHEEL -- "链接哪一个库（第三章）" --> EXT
```

回到开头的几个问题：

- **`import torch` 加载了哪几个库**：先是 `libtorch_global_deps.so`，带进第三方依赖；再是 `_C`，它带进 `libtorch_python.so`、`libtorch.so`、`libtorch_cpu.so`、`libc10.so`。
- **谁依赖谁**：`_C` → `libtorch_python` → `libtorch`（空壳）→ `libtorch_cpu` → `libc10`，只有这一个方向。
- **`torch::Tensor` 在 `libtorch.so` 里吗**：不在。它其实是 `at::Tensor`，在 `libtorch_cpu.so` 里。
- **扩展链接哪一个**：用了谁的函数就链接谁，不确定就用 `nm -DC` 查。

**配套代码**：本文的例子在 [ai-learning-labs 的 `cpp-for-ai-infra/03-project-layout/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/03-project-layout)，`./run.sh` 会构建 `layers` 的三步并打印链接命令和依赖，Linux 和 macOS 的笔记本都能跑；`wheel.sh` 查看 PyTorch 的库，需要 Linux 和 `torch==2.14.0`，CPU 版即可。mini-c10 在旁边的 `mini-c10/03-first-library/`。

## 七、自测

1. 代码里写 `torch::Device`，用 `nm -C` 在库里应该搜哪个名字？

   <details markdown="1"><summary>答案</summary>

   搜 `c10::Device`。`torch` 里没有这个名字，经过 `at` 在 `c10` 找到。符号记的是定义它的命名空间，不是代码里写的前缀。

   </details>

2. `c10/` 目录下的代码都编进 `libc10.so` 吗？`torch::` 里的东西都在 `libtorch.so` 里吗？

   <details markdown="1"><summary>答案</summary>

   都不是。`c10/cuda/` 不在 `c10` 的通配符清单里，另外编成 `libc10_cuda.so`。`libtorch.so` 是空壳，`torch::` 的代码分在 `libtorch_cpu.so` 和 `libtorch_python.so` 里，看它用不用 Python 对象。

   </details>

3. 新建了 `ops/mul.cpp`，在 `engine.cpp` 里调用 `ops::mul`，构建时报 `undefined reference to 'ops::mul(int, int)'`。函数明明写了，错在哪？

   <details markdown="1"><summary>答案</summary>

   没有把 `ops/mul.cpp` 写进 `add_library(core …)` 的清单，它没有被编译。`engine.cpp` 能编译通过，是因为头文件里有声明。

   </details>

4. `layers` 里把 `binding PRIVATE shell` 改成 `PUBLIC`，`app` 的链接命令有什么变化？运行时加载的库有变化吗？

   <details markdown="1"><summary>答案</summary>

   链接命令从一个库变成四个：`PUBLIC` 的依赖传给了 `app`，`shell PUBLIC core`、`core PUBLIC base` 也一路传了过来。运行时没有变化，两种写法都加载四个库，因为加载器看的是每个库自己的 `NEEDED`。

   </details>

5. 你的库在 `.cpp` 里用了 `fmt`，头文件里没有用到。链接 `fmt` 时写 `PUBLIC` 还是 `PRIVATE`？如果后来头文件里也 `#include` 了它呢？

   <details markdown="1"><summary>答案</summary>

   只在 `.cpp` 里用，写 `PRIVATE`。头文件里也用到之后要改成 `PUBLIC`：别人包含你的头文件时，编译器也要能找到 `fmt` 的头文件，否则下游会报 `file not found`。

   </details>

6. 一个 CPU 扩展用到了 `at::Tensor` 的方法，并用 `TORCH_LIBRARY` 注册算子，最少要链接哪些库？改用 pybind11 直接接收 `torch.Tensor` 之后呢？

   <details markdown="1"><summary>答案</summary>

   `-ltorch_cpu -lc10`。`at::Tensor` 的方法和注册用的类在 `libtorch_cpu.so`，头文件里展开的代码还会用到 `libc10.so` 的函数。《编译模型》里去掉 `-lc10` 的实验就是这种情况。用 pybind11 传 `torch.Tensor` 时，转换函数在 `libtorch_python.so`，要再加 `-ltorch_python`。

   </details>

[^q0]: 先以 `RTLD_GLOBAL` 加载空壳 `libtorch_global_deps.so`，带进 `libgomp`、CUDA runtime 等第三方库；再导入 `_C`，按 `NEEDED` 依次带进 `libtorch_python.so`、`libtorch.so`、`libtorch_cpu.so`、`libc10.so`，CUDA 版还有 `libtorch_cuda.so` 和 `libc10_cuda.so`。详见[第三章](#三目录怎样编成库cmake-与-pytorch-的库布局)。
[^q1]: 单向依赖：`_C` → `libtorch_python` → `libtorch` → `libtorch_cpu` → `libc10`。`c10` 最底层，不含算子；`torch_cpu` 是 `Tensor` 和算子；`torch` 是空壳；`torch_python` 是 Python 绑定。详见[第三章](#三目录怎样编成库cmake-与-pytorch-的库布局)和[第四章](#四pytorch-的构建与打包)。
[^q2]: 不在。`torch::Tensor` 经 `using namespace at;` 找到 `at::Tensor`，定义在 `libtorch_cpu.so`。`libtorch.so` 是没有代码的空壳。命名空间不决定代码在哪个库。详见[第二章](#二命名空间)和[第三章](#三目录怎样编成库cmake-与-pytorch-的库布局)。
[^q3]: 由 CMake 的 `add_library` 清单决定哪些文件进哪个库，`target_link_libraries` 决定库之间的依赖。扩展用了谁的函数就链接谁：`c10::` 的在 `libc10.so`，`at::Tensor` 和算子在 `libtorch_cpu.so`，传 Python 的 `torch.Tensor` 要 `libtorch_python.so`。详见[第三章](#三目录怎样编成库cmake-与-pytorch-的库布局)。
