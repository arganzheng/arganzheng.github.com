---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（15）：工具链（上）——构建：CMake、编译选项与增量构建"
subtitle: "Toolchain, Part 1: Building with CMake, Compiler Options and Incremental Builds"
tags: [C++, AI, AI-Infra]
catalog: true
date: 2026-02-11
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.14.0、CMake 4.5.1 发布于本文日期之后。

一个小工程有六个 `.cpp`，其中四个包含了头文件 `shape.h`。在 `shape.h` 里加一行注释，再构建一次：

```text title="输出（加了统计缓存命中的一行）"
$ ninja -C build
[1/6] Building CXX object CMakeFiles/ops.dir/mul.cpp.o
[2/6] Building CXX object CMakeFiles/ops.dir/add.cpp.o
[3/6] Building CXX object CMakeFiles/ops.dir/sub.cpp.o
[4/6] Building CXX object CMakeFiles/ops.dir/div.cpp.o
[5/6] Linking CXX static library libops.a
[6/6] Linking CXX executable app
ccache: cache_miss=4 direct_cache_hit=0 preprocessed_cache_hit=0
```

注释不影响程序，四个文件还是重编了一遍。换成 PyTorch，改一次 `native_functions.yaml`，要重编一千多个文件。

- 工具怎么知道是这四个，而不是六个？[^q0]
- 同样是注释，如果写在某一行的末尾，这四个文件就能直接用上次编好的结果。差别在哪？[^q1]
- 这台机器上编好的程序，拿到旧一点的机器上，可能报 `Illegal instruction`。编译时做了什么决定？[^q2]

本文要回答的核心问题是：

> **一个 C++ 工程，怎样编得对，改一点又不用全部重来？[^q3]**

## 一、总览

### 1. 三篇的主线与分工

前面各篇的例子都是一两条命令就能编译。真实的工程有几百上千个源文件，改完代码要编出来，编出来可能崩，修好了还要保证不再坏。工具链分上中下三篇，按一个改动经过的顺序来讲：

- **上篇：构建**。找到依赖，决定编成什么样，改一点只重编一点。
- **中篇：调试**。程序崩了，或者结果不对，找到出错的那一行。
- **下篇：测试与静态检查**。把修好的行为固定下来，不再坏第二次。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：工具链三篇的主线：编出来 → 出错时找到那一行 → 把正确性固定下来
flowchart TB
    subgraph UP["上篇：构建，把代码编出来，而且改一点只重编一点"]
        direction TB
        A1["<b>找到依赖</b><br/>• find_package(Torch) 带来头文件、库和编译选项"]
        A2["<b>决定编成什么样</b><br/>• 优化级别、调试信息、目标 CPU<br/>• 写进机器码，编完不能改"]
        A3["<b>只重编该编的</b><br/>• Ninja 看谁变了，ccache 复用编过的<br/>• 改 .cpp 只编一个，改头文件要编一大片"]
        A4["<b>版本要配得上</b><br/>• 编译器、CUDA、C++ 标准<br/>• 从报错看出是哪一个不对"]
        A1 --> A2 --> A3 --> A4
    end
    subgraph MID["中篇：调试，段错误或结果不对，找到出错的那一行"]
        direction TB
        B1["<b>看进运行中的进程</b><br/>• gdb / lldb：断点、栈、变量<br/>• 从 Python 一路断到 kernel"]
        B2["<b>崩了</b><br/>• 留下 core dump，拿到栈<br/>• 从栈里找到自己的代码"]
        B3["<b>没崩但结果不对</b><br/>• 越界、use-after-free 默认不报错<br/>• 用 sanitizer 重编，让它一定报错"]
        B1 -- "进程已经没了" --> B2
        B2 -- "连崩都没崩" --> B3
    end
    subgraph DOWN["下篇：测试与静态检查，修好的错误不再回来"]
        direction TB
        C1["<b>写成测试</b><br/>• gtest：C++ 层才看得到的行为<br/>• 其余的用 pytest 测"]
        C2["<b>不运行就能发现的</b><br/>• clang-format 管格式<br/>• clang-tidy 查出可疑写法"]
        C3["<b>合入之前依次跑什么</b><br/>• 按成本从低到高的八步清单<br/>• 三篇的工具在这里合起来"]
        C1 --> C2 --> C3
    end
    A4 -- "编出来了，跑起来不对" --> B1
    B3 -- "修好了，怎样不再犯" --> C1
    classDef a fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef b fill:#fde7c8,stroke:#c98a00,color:#222
    classDef c fill:#f3e5f5,stroke:#8e24aa,color:#222
    classDef m fill:#e8f5e9,stroke:#2e7d32,color:#222
    class A1,A2,A3,A4 a
    class B1,B2,B3 b
    class C1,C2,C3 c
```

| 篇 | 回答的问题 | 读完能做的事 |
|---|---|---|
| 上篇（本文） | 怎样编得对，又不用每次全部重来？ | 用 CMake 链接 PyTorch；看懂并选择编译选项；让改一个文件只等几十秒；从报错判断是哪个版本不对 |
| [中篇](/cpp-toolchain-part-2-debugging-and-sanitizers.html) | 崩了，或者结果不对，怎样找到那一行？ | 从 Python 一路断到 C++ kernel；读懂崩溃的栈；用 sanitizer 找出越界和 use-after-free |
| [下篇](/cpp-toolchain-part-3-tests-and-static-analysis.html) | 怎样保证修好的不再坏？ | 写 gtest；看懂 clang-tidy 的报告；知道提交之前依次跑什么 |

Table: 工具链三篇的分工

### 2. 本篇主线

先把依赖和选项弄对，再解决慢的问题，最后换一台机器，看版本要怎样配。CMake 的基本用法，也就是目标、`target_link_libraries`、`PUBLIC` 与 `PRIVATE`，在[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)里讲过，这里直接用。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从依赖和编译选项，到改一个文件只等几分钟
flowchart TB
    subgraph G1["编得对：依赖和选项决定产物是什么样（第二、三章）"]
        direction TB
        C2["<b>依赖与 find_package（第二章）</b><br/>• Torch_DIR 从哪里来，找不到时怎么查<br/>• 展开后多了哪几个变量<br/>• vLLM 怎样用它编自己的扩展"]
        C3["<b>编译选项（第三章）</b><br/>• -O2 和 -g：快，还是好调试<br/>• -march：编译机支持的指令，运行的机器不一定有<br/>• PyTorch 打开了哪些警告，各防什么<br/>• 哪些选项不该传给下游"]
        C2 -- "找到了，编成什么样" --> C3
    end
    subgraph G2["编得快：改一点，只重编一点（第四、五章）"]
        direction TB
        C4["<b>增量构建与缓存（第四章）</b><br/>• 全量构建为什么要 30 到 60 分钟<br/>• Ninja 决定要不要重编，ccache 决定要不要真编<br/>• 改 .cpp、头文件、yaml 各重编多少"]
        C5["<b>compile_commands.json 与 clangd（第五章）</b><br/>• 每个文件一条编译命令<br/>• 没有它，编辑器满屏红线"]
        C4 -- "编辑器也要知道这些选项" --> C5
    end
    C6["<b>版本矩阵（第六章）</b><br/>• 编译器、CUDA、C++ 标准三个版本轴<br/>• 从报错反查哪个版本不对<br/>• PyTorch CI 编了哪些组合"]
    C7["<b>mini-c10：完整的 CMakeLists.txt（第七章）</b><br/>• 每一块对应前面哪一章<br/>• Debug 和 ASan 各用一个构建目录"]
    C3 -- "每次都全编太慢" --> C4
    C5 -- "换一台机器，编不过了" --> C6
    C6 -- "用到自己的工程" --> C7
    classDef a fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef b fill:#fde7c8,stroke:#c98a00,color:#222
    classDef c fill:#f3e5f5,stroke:#8e24aa,color:#222
    classDef m fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2,C3 a
    class C4,C5 b
    class C6 c
    class C7 m
```

**说明**：

- **依赖**：`find_package(Torch)` 怎样找到 pip 装的那份 PyTorch（[第二章](#二依赖与-find_package)）。
- **编译选项**：每一个都用小例子看它改变了什么（[第三章](#三编译选项)）。
- **增量构建**：回答开头的前两个问题（[第四章](#四增量构建与缓存)）。
- **编译数据库**：让编辑器和其他工具也知道编译选项（[第五章](#五compile_commandsjson-与-clangd)）。
- **版本矩阵**：换一台机器编不过时，查这一章（[第六章](#六版本矩阵)）。
- **mini-c10**：把前面的内容写进一个完整的 `CMakeLists.txt`（[第七章](#七mini-c10完整的-cmakeliststxt)）。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 依赖与 `find_package` | 找不到时的报错、三个变量、vLLM 的写法 |
| 三 | 编译选项 | `-O`、`-g`、`NDEBUG`、警告、`-march`、PyTorch 的选项 |
| 四 | 增量构建与缓存 | Ninja、ccache、七种改动各重编多少、PyTorch 和 vLLM 的日常配置 |
| 五 | 编译数据库与 clangd | 从 21 个错误到 0 个 |
| 六 | 版本矩阵 | 三个版本轴、CI 编哪些组合、症状表 |
| 七 | mini-c10 | 完整的 `CMakeLists.txt` |
| 八、九 | 小结与自测 | |

Table: 本文的章节安排

文中的输出除注明的以外，都来自 Ubuntu 26.04：GCC 15.2、clang 21.1.8、CMake 4.5.1、Ninja 1.13.2、ccache 4.12.3。

## 二、依赖与 `find_package`

### 1. 找不到时的报错

写一个只用 PyTorch C++ 接口的程序：

<div class="code-tabs" data-labels="main.cpp|CMakeLists.txt" markdown="1">

```cpp title="main.cpp"
#include <torch/torch.h>
#include <iostream>

int main() {
  at::Tensor a = torch::ones({2, 3});
  std::cout << (a * 2).sum().item<float>() << "\n";
}
```

```cmake title="CMakeLists.txt"
cmake_minimum_required(VERSION 3.18)
project(hello_torch CXX)
set(CMAKE_CXX_STANDARD 20)

find_package(Torch REQUIRED)

add_executable(hello main.cpp)
target_link_libraries(hello PRIVATE torch)
```

</div>

`find_package(Torch)` 的意思是：去找已经装好的 PyTorch。直接配置会失败：

```text title="cmake -S . -B build 的报错（节选）"
CMake Error at CMakeLists.txt:6 (find_package):
  ...
  Could not find a package configuration file provided by "Torch" with any of
  the following names:

    Torch.cps
    torch.cps
    TorchConfig.cmake
    torch-config.cmake

  Add the installation prefix of "Torch" to CMAKE_PREFIX_PATH or set
  "Torch_DIR" to a directory containing one of the above files.
```

报错已经写明了原因和办法。CMake 要找一个叫 `TorchConfig.cmake` 的文件，它默认只看 `/usr` 这样的系统目录，而 PyTorch 是 pip 装的，在 `site-packages` 里。

> [!NOTE] Java 经验参照：find_package 只找，不下载
> Maven 的依赖是一个坐标，没有就去仓库下载。`find_package` 只在本地找。装在哪里、是哪个版本、和你的编译器配不配，都由你负责。所以依赖的问题可能出现在四个阶段：配置时找不到包，编译时找不到头文件，链接时找不到符号，运行时找不到 `.so`。

### 2. 问 Python 要路径

PyTorch 提供了一个变量，指向自己的 CMake 目录：

```bash title="把路径传给 CMake"
cmake -S . -B build -G Ninja \
  -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build && ./build/hello
```

```text title="输出（路径缩短为 $TORCH，即 site-packages/torch）"
CMake Warning at $TORCH/share/cmake/Torch/TorchConfig.cmake:22 (message):
  library kineto not found.
-- Found Torch: $TORCH/lib/libtorch.so
...
12
```

中间那条警告可以不管：kineto 是性能分析用的库，wheel 里没有把它单独放一份，不影响编译和运行。

找到的位置会记在 `build/CMakeCache.txt` 的 `Torch_DIR` 里，以后不再重新找。所以**换了 Python 环境，要删掉 `build/` 重新配置**，否则链接的还是原来那份 PyTorch。

### 3. 找到之后多了什么

`TorchConfig.cmake` 运行之后，多出几个变量和一组目标：

| 变量 | 值 | 用处 |
|---|---|---|
| `Torch_VERSION` | `2.14.0` | 检查版本 |
| `TORCH_INCLUDE_DIRS` | `$TORCH/include`<br/>`$TORCH/include/torch/csrc/api/include` | 两个头文件目录，后一个放 `torch/torch.h` |
| `TORCH_LIBRARIES` | `torch;torch_library;$TORCH/lib/libc10.so` | 要链接的库 |
| `TORCH_CXX_FLAGS` | 空 | 有的教程会把它加进 `CMAKE_CXX_FLAGS`，可以不写 |

Table: find_package(Torch) 之后的变量

更重要的是 `torch` 这个**目标**。它不是在你的工程里编出来的，而是从外面导入的，CMake 叫 **imported target**。它知道自己的 `.so` 在哪、需要哪些头文件目录、还依赖谁：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
%% 图：链接 torch 这一个目标，其余的库和头文件目录由它带进来
flowchart LR
    H["<b>hello</b><br/>target_link_libraries(hello PRIVATE torch)"]
    T["<b>torch</b><br/>• libtorch.so<br/>• 两个头文件目录"]
    C["<b>torch_cpu</b><br/>• libtorch_cpu.so<br/>• 算子和 Dispatcher"]
    B["<b>c10</b><br/>• libc10.so"]
    H --> T --> C --> B
    classDef mine fill:#fde7c8,stroke:#c98a00,color:#222
    classDef imp fill:#eef4fb,stroke:#5b8dc9,color:#222
    class H mine
    class T,C,B imp
```

所以只写 `target_link_libraries(hello PRIVATE torch)`，编译命令里就有了全部需要的参数：

```text title="Ninja 实际执行的编译命令（节选）"
/usr/bin/c++ -DUSE_C10D_GLOO -DUSE_DISTRIBUTED -DUSE_RPC -DUSE_TENSORPIPE
  -isystem $TORCH/include -isystem $TORCH/include/torch/csrc/api/include
  -std=gnu++20 ... -c main.cpp
```

`cmake --build build -- -v` 会打印每一条完整的命令。遇到「宏没定义」「头文件找不到」，先看这个，比读 `CMakeLists.txt` 快。

> [!WARNING] C++ 标准不会跟着传过来
> 删掉 `set(CMAKE_CXX_STANDARD 20)`，编译命令里就没有 `-std`，用的是编译器自己的默认标准，GCC 15 是 C++17。PyTorch v2.14.0 的头文件要求 C++20，会报 `#error C++20 or later compatible compiler is required to use PyTorch.`。这一行要自己写。

### 4. `TorchConfig.cmake` 做了什么（进阶，可先跳过）

它由 PyTorch 构建时从模板 `cmake/TorchConfig.cmake.in` 生成，随 wheel 一起安装。做的事情不多：

1. 从自己的位置往上三级，得到 `site-packages/torch/`，后面的路径都从这里拼。
2. 加载旁边的 `Caffe2Targets.cmake`。`torch_cpu`、`c10` 这些目标，以及它们之间的依赖，都写在里面。这个文件是 PyTorch 构建时用 `install(EXPORT …)` 导出的。
3. 给 `torch` 目标设好头文件目录。

如果 PyTorch 是编成静态库的，没有第 2 步的文件可用，只能把几十个 `.a` 逐个找出来。其中 `torch`、`torch_cpu` 要加 `--whole-archive`（macOS 上是 `-force_load`），否则注册算子的 `.o` 没有人引用，会被链接器丢掉。原因在[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)讲过。pip 装的都是动态库，不会遇到。

### 5. vLLM 怎样链接 PyTorch

vLLM v0.35.0 的 `CMakeLists.txt` 也是同样的三步：确定 Python，问它要路径，`find_package`。

```cmake title="vLLM 的 CMakeLists.txt（节选）"
set(TORCH_SUPPORTED_VERSION_CUDA "2.14.0")
# ...
append_cmake_prefix_path("torch" "torch.utils.cmake_prefix_path")
# ...
find_package(Torch REQUIRED)
```

`append_cmake_prefix_path` 是它自己写的一个宏，运行 `python -c "import torch; print(torch.utils.cmake_prefix_path)"`，把结果追加到 `CMAKE_PREFIX_PATH`，和上面手工做的一样。用哪个 Python 由 `VLLM_PYTHON_EXECUTABLE` 指定，没有就报错退出，这样不会链接到别的环境里的 PyTorch。

另外有三处值得借鉴：

- **写明支持的版本**。找到的版本不是 `2.14.0`，会给出警告。扩展只对编译时那个版本的 PyTorch 负责，原因见[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)。
- **CUDA 选项也问 PyTorch 要**。它用 Python 读出 `torch.utils.cpp_extension.COMMON_NVCC_FLAGS`，扩展和 PyTorch 用同一组 `nvcc` 选项。
- **只链接用得到的**。CUDA 扩展链接 `torch`、`CUDA::cudart` 和 `CUDA::cuda_driver`，不用 `TORCH_LIBRARIES`。源码里的注释说，后者会带进一批用不到、机器上也不一定装了的依赖。

## 三、编译选项

依赖找到了，下一步是决定编成什么样。选项写进机器码，编完就改不了，所以要在编译之前想清楚。

### 1. 优化级别：`-O0` 到 `-O3`

```cpp title="axpy.cpp"
void axpy(float a, const float* x, float* y, int n) {
  for (int i = 0; i < n; ++i) y[i] += a * x[i];
}
```

同一个函数用不同的选项编译，对 4096 个元素运行十万次：

| 选项 | 指令条数 | 耗时 | 编译器做了什么 |
|---|---:|---:|---|
| `-O0` | 40 | 774 ms | 逐句翻译，每个变量都在内存里 |
| `-Og` | 17 | 195 ms | 只做不影响调试的优化 |
| `-O1` | 17 | 134 ms | 变量放进寄存器 |
| `-O2` | 18 | 135 ms | 再加内联、调整顺序，这个循环没有再变快 |
| `-O3` | 81 | 39 ms | 一次算 4 个数（向量化） |
| `-O3 -march=x86-64-v3` | 91 | 27 ms | 一次算 8 个数，见第 4 节 |

Table: axpy 在不同选项下的指令条数和耗时（AMD EPYC 7763，GCC 15.2，7 次取最快；除最后一行外都指定 `-march=x86-64`）

看循环体就能明白差在哪。`-O0` 每一步都从内存里读，算完写回去；`-O2` 全程用寄存器：

<div class="code-tabs" data-labels="-O0 的循环体（节选）|-O2 的循环体（全部）" markdown="1">

```nasm title="-O0：读 x[i]，前后五条指令（节选）"
mov    eax,DWORD PTR [rbp-0x4]     ; 从栈上读 i
cdqe                               ; 扩展成 64 位
lea    rdx,[rax*4+0x0]             ; i * 4
mov    rax,QWORD PTR [rbp-0x20]    ; 从栈上读 x
add    rax,rdx                     ; x + i * 4
movss  xmm0,DWORD PTR [rax]        ; 读 x[i]
```

```nasm title="-O2：完整的循环体，七条指令"
movss  xmm0,DWORD PTR [rdi+rax*1]  ; 读 x[i]
mulss  xmm0,xmm1                   ; 乘 a
addss  xmm0,DWORD PTR [rsi+rax*1]  ; 加 y[i]
movss  DWORD PTR [rsi+rax*1],xmm0  ; 写回 y[i]
add    rax,0x4
cmp    rdx,rax
jne    20
```

</div>

`-O0` 慢，但每个变量在栈上都有固定的位置，调试器随时能读到。`-O2` 里已经没有 `i` 这个变量了，只剩一个每次加 4 的偏移。**快和好调试，只能选一个**，中篇会看到具体的影响。

### 2. `-g` 与构建类型

`-g` 让编译器附上一张表，记录每条指令来自哪一行源码，每个变量在哪个寄存器或者内存位置，格式叫 **DWARF**。它不改机器码：

```text title="同一个文件加不加 -g"
o2.o:  1272 bytes, .text sha1 9a03c6b1a929
o2g.o: 3912 bytes, .text sha1 9a03c6b1a929
```

`.text` 段逐字节相同，只是文件变大了。所以 `-O2 -g` 是正常的组合：跑得和发布版一样快，崩了又能查到行号。

CMake 把常用的组合定成四种**构建类型**，用 `CMAKE_BUILD_TYPE` 选（GCC 和 Clang 上的默认值）：

| 构建类型 | 选项 | 什么时候用 |
|---|---|---|
| `Debug` | `-g` | 写代码、用调试器 |
| `Release` | `-O3 -DNDEBUG` | 发布 |
| `RelWithDebInfo` | `-O2 -g -DNDEBUG` | 性能分析，分析线上的崩溃 |
| `MinSizeRel` | `-Os -DNDEBUG` | 要求体积小的场合 |

Table: CMake 的四种构建类型

不指定时，CMake 一个都不选，既没有优化，也没有调试信息。所以很多工程会自己补一个默认值，第七章会这样写。

表里的 `-DNDEBUG` 会关掉 `assert`：

```cpp title="check.cpp"
int at(const int* p, int i, int n) {
  assert(i < n);
  return p[i];
}

int main() {
  int a[4] = {1, 2, 3, 100};
  std::printf("%d\n", at(a, 3, 3));   // 只该用前 3 个
}
```

```text title="不加和加上 -DNDEBUG 的输出"
check: check.cpp:6: int at(const int*, int, int): Assertion `i < n' failed.
100
```

第一行是默认的结果，程序在这里终止；加上 `-DNDEBUG` 后检查没有了，输出了不该读到的 100。PyTorch 的 `TORCH_INTERNAL_ASSERT_DEBUG_ONLY` 用的是同一个开关：放在每次都要经过的路径上，调试时检查，发布版里一条指令都不生成。

### 3. 警告：写完就能发现的错误

下面五个函数都能通过编译，每个都有问题。打开对应的警告，编译器会指出来：

| 警告 | 会报的写法 | 问题在哪 |
|---|---|---|
| `-Wreturn-type` | `int sign(int x) { if (x > 0) return 1; if (x < 0) return -1; }` | `x == 0` 时没有返回值，属于未定义行为 |
| `-Wnon-virtual-dtor` | `struct Base { virtual void run(); };` | 有虚函数，析构函数却不是虚的，通过基类指针 `delete` 会出错（[《多态（上）》](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html)） |
| `-Wbool-operation` | `int flip(bool b) { return ~b; }` | `~` 是按位取反，`~true` 是 -2，仍然为真，应该写 `!b` |
| `-Wrange-loop-construct` | `for (const std::string s : v)` | 每一轮拷贝一个 `string`，应该写 `const std::string&` |
| `-Wformat` | `printf("%d\n", n)`，`n` 是 `long` | 类型和格式不符，应该用 `%ld` |

Table: 五种警告各能发现什么

```text title="GCC 的输出（节选）"
warnings.cpp:9:1: warning: control reaches end of non-void function [-Wreturn-type]
warnings.cpp:16:11: warning: ‘~’ on an expression of type ‘bool’ [-Wbool-operation]
warnings.cpp:16:11: note: did you mean to use logical not (‘!’)?
```

方括号里是警告的名字。想关掉它，写 `-Wno-return-type`；想把它变成错误，写 `-Werror=return-type`。`-Wall -Wextra` 一次打开常用的几十种，它们不包括上面的 `-Wnon-virtual-dtor`。

**PyTorch 把这五种都升级成了错误**，因为它们几乎一定是 bug。其余的警告只提示，不挡住构建。`-Werror` 能让所有警告都变成错误，由 `WERROR` 开关控制，**默认关闭**，CI 里打开。这样做的原因是，不同编译器、不同版本的警告不一样：GCC 13 新增了 `-Wdangling-reference`，PyTorch 里大量返回 `const T&` 的函数会被误报，只好按版本关掉它。如果默认就是 `-Werror`，用户换个新编译器，源码一行没改也编不过。

### 4. `-march`：用哪些 CPU 指令

`-march` 决定编译器可以用哪些指令。`x86-64` 是最基础的一组，所有 64 位的 x86 CPU 都有；`x86-64-v3` 加上了 AVX2 和 FMA，一条指令能算 8 个 `float`；`native` 表示用上编译这台机器支持的全部指令。

第 1 节的 `axpy` 按 `x86-64-v3` 编译，循环里用到了 `ymm` 寄存器，正是 AVX2 的指令。放到一颗没有 AVX2 的 CPU 上（用 QEMU 模拟）：

```text title="在没有 AVX2 的 CPU 上运行"
$ qemu-x86_64 -cpu Nehalem ./avx2
qemu: uncaught target signal 4 (Illegal instruction) - core dumped
```

CPU 不认识这条指令，程序直接终止。所以**给别人用的程序不要写 `-march=native`**：编译机越新，能运行它的机器越少。在新机器上编出来的 wheel，装到旧机器上报 `Illegal instruction`，先查这个。

PyTorch 的 wheel 要在各种机器上跑，又要用上新指令。它把 kernel 文件按 `DEFAULT`、`AVX2`、`AVX512` 各编一遍，运行时再选，做法在[《宏与静态注册（上）》](/cpp-macros-part-1-preprocessor-and-torch-check.html)讲过。ARM 上对应的是 `SVE256` 和 `SVE128`。`-march=native` 要打开 `USE_NATIVE_ARCH` 才有，默认关闭。GPU 也是同样的道理：`TORCH_CUDA_ARCH_LIST="8.0;9.0"` 表示为两种架构各生成一份机器码。

### 5. PyTorch 的选项

PyTorch 的选项写在两个地方。顶层 `CMakeLists.txt` 追加到 `CMAKE_CXX_FLAGS`，对所有目标生效；`torch_compile_options()` 按目标添加。按用途归类：

| 用途 | 选项 | 说明 |
|---|---|---|
| 基础 | `-O2 -fPIC` | `-fPIC` 是动态库必须的 |
| 检查 | `-Wall -Wextra`<br/>`-Wsuggest-override`<br/>`-Wnarrowing` | 只提示 |
| 必须改 | `-Werror=return-type`<br/>`-Werror=non-virtual-dtor`<br/>`-Werror=bool-operation`<br/>`-Werror=range-loop-construct`<br/>`-Werror=format` 等 | 第 3 节的五种都在内 |
| 关掉 | `-Wno-unused-parameter`<br/>`-Wno-unknown-pragmas`<br/>`-Wno-maybe-uninitialized` 等 | 误报多，或者这种写法本来就常见 |
| 浮点 | `-fno-math-errno`<br/>`-fno-trapping-math` | 不维护 `errno` 和浮点异常，数学函数更容易向量化，不改变计算结果 |
| Debug 构建 | `-fno-omit-frame-pointer -O0` | 保留帧指针，栈更容易读，中篇会用到 |
| 只在目标上 | `-fvisibility=hidden` | 没标 `TORCH_API` 的符号不导出 |

Table: PyTorch v2.14.0 的主要编译选项（GCC / Clang）

这里会产生一个疑问：全局写了 `-O2`，Release 又是 `-O3`，到底用哪个？编译命令里两个都有，**后出现的生效**。CMake 把 `CMAKE_CXX_FLAGS` 放在前面，构建类型的选项放在后面，所以 Release 是 `-O2 … -O3`，用 `-O3`；Debug 是 `-O2 … -g -O0`，用 `-O0`。用小例子核对过：`g++ -O2 -O0` 编出来的 `.o` 和只写 `-O0` 的逐字节相同。

### 6. 哪些选项不该传给下游

`torch_compile_options()` 里的选项都是 `PRIVATE`，只管编译 PyTorch 自己。判断的办法是：**下游的代码需要它才能编对吗？**

| 选项 | 该不该传 | 原因 |
|---|---|---|
| 头文件目录 | 传 | 下游要包含你的头文件 |
| 影响头文件内容的宏，如 `USE_DISTRIBUTED` | 传 | 两边看到的声明要一致 |
| `-Wall`、`-Werror` | 不传 | 你的标准，不能要求别人的代码也遵守 |
| `-fvisibility=hidden` | 不传 | 下游没有标导出宏的函数会突然找不到 |
| `-DC10_BUILD_MAIN_LIB` 这样的宏 | 不传 | 它表示「正在编译 c10 自己」，决定符号是导出还是导入 |
| `-march` | 不传 | 见第 4 节 |

Table: 哪些选项要用 PUBLIC 传给下游

## 四、增量构建与缓存

### 1. 全量构建为什么慢

PyTorch v2.14.0 的 README 给出的时间是第一次构建 30 到 60 分钟。慢在四个地方：

1. **文件多**。`build_variables.bzl` 里列了约 1300 个源文件，还有构建时生成的一批，每个都要启动一次编译器。
2. **每个文件都很大**。`#include` 是把头文件的内容原样贴进来，一个 `<ATen/ATen.h>` 展开后有二十万行以上，每个 `.cpp` 都要重新处理一遍。
3. **模板和多份编译**。一个 kernel 要为十几种 dtype 各生成一份代码；`native/cpu/` 下的 64 个文件，还要按 CPU 指令集各编一遍。
4. **CUDA**。`aten` 目录下有三百多个 `.cu`，`nvcc` 要为 `TORCH_CUDA_ARCH_LIST` 里的每种架构各生成一份机器码。

第一次躲不掉。能省的是以后每一次，靠的是两个工具：**Ninja 决定哪些文件要重编，ccache 决定重编的文件要不要真的调用编译器**。

### 2. Ninja：输入比输出新，就重编

CMake 生成构建规则，执行它的是 Make 或者 Ninja。大工程都用 Ninja：它启动快，默认用满所有核，什么都没改时几乎立刻结束。加上 `-G Ninja` 就行。

它的判断规则只有一条：**一个 `.o` 的任何一个输入比它新，就重编**。输入包括 `.cpp`、它包含的所有头文件，以及编译命令本身。加上 `-d explain`，Ninja 会说明理由：

```text title="改了 version.cpp 之后"
$ ninja -C build -d explain -n
ninja explain: output CMakeFiles/ops.dir/version.cpp.o older than most recent input version.cpp
ninja explain: CMakeFiles/ops.dir/version.cpp.o is dirty
ninja explain: libops.a is dirty
```

头文件不用自己登记。编译器每编一个文件，都顺便写下它打开过哪些头文件，Ninja 把这些记录存起来：

```text title="add.cpp 只写了两个 #include，实际依赖 72 个文件"
$ ninja -C build -t deps CMakeFiles/ops.dir/add.cpp.o
CMakeFiles/ops.dir/add.cpp.o: #deps 72, deps mtime 1798617835819361843 (VALID)
    add.cpp
    /usr/include/stdc-predef.h
    /usr/include/c++/15/vector
    ...
    shape.h
```

开头的第一个问题就有了答案：`shape.h` 在四个 `.o` 的记录里，所以是这四个。

> [!NOTE] Java 经验参照：增量编译的粒度
> Gradle 会比较类对外的接口，只改方法体，用到它的模块不用重编。Ninja 不看内容，只比时间。头文件里改一个字，所有包含它的 `.cpp` 都算过期，不管用没用到改动的地方。

### 3. ccache：内容没变，就取上次的结果

只看时间会误伤：切到另一个分支再切回来，文件内容没变，时间却是新的。**ccache** 套在编译器外面来解决这个问题：

```bash title="让 CMake 在每条编译命令前加上 ccache"
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
```

命令从 `g++ -c add.cpp` 变成 `ccache g++ -c add.cpp`。它分两步查缓存：

1. **比源文件**：`.cpp`、所有头文件的内容和编译选项都和某一次相同，直接取出那次的 `.o`。这叫 direct hit。
2. **比预处理的结果**：文件变了，就先做预处理，再比较展开后的内容，相同也能取出来。这叫 preprocessed hit。

两步都没命中，才真正调用编译器，并把结果存起来。

```mermaid
%% 图：一个源文件在一次构建里的两道判断：Ninja 决定要不要重编，ccache 决定要不要真的调用编译器
flowchart TB
    NINJA{"Ninja：有输入比 .o 新？"}
    NINJA -->|"否"| SKIP["不动，.o 原样保留"]
    NINJA -->|"是"| D{"ccache：源文件、头文件、选项<br/>和某一次完全相同？"}
    D -->|"是"| COPY["取出上次的 .o"]
    D -->|"否"| P{"预处理之后的内容相同？"}
    P -->|"是"| COPY
    P -->|"否"| COMPILE["<b>调用编译器</b><br/>结果存进缓存"]
    COPY --> LINK["重新链接用到这个 .o 的库"]
    COMPILE --> LINK
```

### 4. 七种改动各重编多少

用开头的六个文件，把常见的改动都试一遍：

![七种改动各让哪几个文件重编：灰色不动，绿色由 ccache 取出，橙色真正编译](/img/in-post/cpp-toolchain-part-1-build-what-rebuilds.svg)

**说明**：

- **改 `.cpp`**：只编它自己。
- **改头文件**：包含它的全部重编，ccache 也帮不上，因为内容真的变了。所以 C++ 工程里，被很多地方包含的头文件要少改，实现尽量放进 `.cpp`。
- **注释写在行尾**：预处理会去掉注释，展开后的内容没变，第二步命中。
- **另起一行写注释**：预处理的结果里带有行号标记，后面每一行的行号都加了一，内容不同，只能重编。开头的第二个问题就是这个原因。行号不能忽略，报错信息和 `-g` 的表都要用到它。
- **切分支、删 `build/`**：时间变了，内容没变，全部命中。

最后别忘了链接。只要有一个 `.o` 更新，用到它的库就要重新链接。在 PyTorch 里改一个 `.cpp`，编译这个文件往往不是最慢的，链接 `libtorch_cpu.so` 才是。

### 5. 开关只在第一次配置时读

`cmake -DXXX=ON` 的值会存进 `build/CMakeCache.txt`。以后再配置，不写也还是原来的值：

```text title="第二次没有写 -DFAST_MATH，仍然是 ON"
$ cmake -S . -B build -DFAST_MATH=ON
-- FAST_MATH = ON
$ cmake -S . -B build
-- FAST_MATH = ON
$ cmake --fresh -S . -B build -G Ninja
-- FAST_MATH = OFF
```

`--fresh` 会丢掉缓存，从头配置。改 `CMAKE_BUILD_TYPE` 也一样：在同一个目录里换来换去，很容易弄不清现在是哪一种。**每种配置用一个单独的目录**，比如 `build-debug/`、`build-release/`。

### 6. PyTorch 的日常配置

从源码开发 PyTorch，用可编辑安装，Python 直接使用源码树里的 `torch/`，改 `.py` 不用重装：

```bash title="第一次构建：关掉用不到的部分"
CMAKE_GENERATOR=Ninja USE_CUDA=0 USE_DISTRIBUTED=0 USE_MKLDNN=0 USE_FBGEMM=0 \
USE_NNPACK=0 USE_XNNPACK=0 BUILD_TEST=0 USE_CPU_VECTORIZATION=0 \
python -m pip install --no-build-isolation -v -e .
```

`CONTRIBUTING.md` 里有一份更全的，存成了别名 `BUILD_CONFIG`。`spin develop` 是同一条安装命令的简写。

**说明**：

- **`USE_*`、`BUILD_*`**：关掉一项，少编一批文件。凡是以 `BUILD_`、`USE_`、`CMAKE_` 开头的环境变量，都由 `cmake/EnvVarForwarding.cmake` 转成同名的 CMake 变量，这个文件开头的注释就是完整的开关清单。
- **`DEBUG=1`、`REL_WITH_DEB_INFO=1`**：选择构建类型，不写就是 Release。
- **`MAX_JOBS=8`**：限制同时编译几个文件。编译 CUDA 时，一个 `nvcc` 可能占用几 GB 内存，内存不够就调小它。
- **`USE_CPU_VECTORIZATION=0`**：不编 AVX2、AVX512 那几份。只改逻辑时够用，测性能时要打开。
- **ccache 会自动使用**：`USE_CCACHE` 默认打开，先找 ccache，没有再找 sccache。缓存默认的上限偏小，`CONTRIBUTING.md` 建议用 `ccache -M 25Gi` 调大。

第一次之后，改哪里就只编哪里：

| 做法 | 命令 | 省了什么 |
|---|---|---|
| 只编一个库 | `cd build && ninja torch_cpu` | 不经过 pip，要先把 `build/lib` 里的库链接到 `torch/lib` |
| 只编一个测试 | `cd build && ninja bin/test_binary_name` | 不编其他测试 |
| 只给一个文件加调试信息 | `tools/build_with_debinfo.py 文件.cpp` | 不用另编一份 Debug 版，中篇会用到 |
| 换更快的链接器 | 第一次配置时加 `CMAKE_LINKER_TYPE=MOLD` | 链接时间，需要 CMake 3.29 和 GCC 12 以上 |
| 预编译头文件 | 第一次配置时加 `USE_PRECOMPILED_HEADERS=1` | 不用每个文件都重新处理一遍 `<ATen/ATen.h>` |

Table: PyTorch 里几种加快增量构建的做法

这些开关同样只在第一次配置时有效。PyTorch 固定使用 `build/` 这个目录，要改开关，就删掉 `build/` 重来，有 ccache 在，不会太慢。想同时保留 Debug 和 Release 两份，用两个 git worktree，各配一个 Python 虚拟环境。

> [!NOTE] 进阶：没改文件，CUDA 却总在重编
> `nvcc` 报告的头文件路径可能是相对路径，Ninja 以为那个文件被删了，于是每次都重编。PyTorch 提供了一个包装脚本 `tools/nvcc_fix_deps.py`，用法和 ccache 一样，设成 `CMAKE_CUDA_COMPILER_LAUNCHER`。

### 7. vLLM 的日常配置

vLLM 的 C++ 部分小得多，时间主要花在 `.cu` 上。它提供一个脚本，按这台机器的情况生成 CMake 预设：

```bash title="vLLM 的增量构建"
python tools/generate_cmake_presets.py            # 生成 CMakeUserPresets.json，只需要一次
cmake --preset release                            # 配置
cmake --build --preset release --target install   # 构建，改了代码只重复这一条
```

**预设**（preset）就是把一长串 `-D` 存进文件，起个名字。脚本做了三个决定：

- **缓存**：有 sccache 就用 sccache，没有再用 ccache。[sccache](# "tip: Mozilla 写的编译缓存，缓存可以放在 S3 等远程存储上，多台 CI 机器共用") 能让多台机器共用缓存。
- **每个 `nvcc` 开几个线程**：最多 4 个，写进 `NVCC_THREADS`。
- **同时编几个文件**：核数除以线程数。32 核的机器是 4 个线程、同时编 8 个文件。不除的话，会有 32 个 `nvcc`，每个又开 4 个线程，互相争抢。

`pip install -e .` 走的是 `setup.py`，做的是同样的三件事，只是每次都要经过 pip。

## 五、`compile_commands.json` 与 clangd

### 1. 编辑器为什么满屏红线

用编辑器打开一个 C++ 文件，它要知道头文件在哪、定义了哪些宏、用哪个标准，才能分析代码。这些都在编译命令里，不在源码里。**clangd** 是给编辑器用的 C++ 分析程序，VS Code、Neovim、CLion 都能接它。直接让它检查 mini-c10 的 `add.cpp`：

```text title="没有编译数据库时（节选）"
$ clangd --check=minic10/ops/add.cpp
Failed to find compilation database for minic10/ops/add.cpp
[pp_file_not_found] Line 2: 'minic10/Parallel.h' file not found
[unknown_typename] Line 10: unknown type name 'Tensor'
[unknown_typename] Line 15: unknown type name 'Tensor'
...
All checks completed, 21 errors
```

只有第一个是真正的原因：头文件没找到，所以 `Tensor` 不认识，后面跟着错了一片。看到满屏红线，先看**第一条**。

### 2. 编译数据库：每个文件一条编译命令

CMake 能把每个文件的编译命令导出来，叫**编译数据库**：

```bash title="生成编译数据库，放到 clangd 能找到的地方"
cmake -S . -B build -G Ninja -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ln -s build/compile_commands.json .
```

```json title="compile_commands.json 里 add.cpp 的一条"
{
  "directory": "build",
  "command": "/usr/bin/c++ -Dminic10_EXPORTS -I. -O3 -DNDEBUG -std=gnu++20 -fPIC -Wall -Wextra -fvisibility=hidden -o CMakeFiles/minic10.dir/minic10/ops/add.cpp.o -c minic10/ops/add.cpp",
  "file": "minic10/ops/add.cpp",
  "output": "CMakeFiles/minic10.dir/minic10/ops/add.cpp.o"
}
```

`-D`、`-I`、`-std` 都在里面。再检查一次：

```text title="有了编译数据库之后（节选）"
Loaded compilation database from compile_commands.json
All checks completed, 0 errors
```

只需要配置，不需要编译。不过构建时生成的头文件，比如 PyTorch 的 `ATen/ops/add.h`，要编过一次才存在，clangd 才找得到。

### 3. 用它读 PyTorch

PyTorch 的 `CMakeLists.txt` 已经打开了导出。在仓库根目录链接好 `compile_commands.json` 之后：

- 跳转能穿过宏和模板：从 `TORCH_CHECK` 跳到定义，从 `at::add` 跳到生成的头文件。
- 鼠标停在 `auto` 上，显示推导出来的类型。
- 边写边显示编译错误，以及 clang-tidy 的提示（下篇会讲）。

> [!NOTE] 头文件里的红线可能是假的
> 数据库里只有 `.cpp`，没有 `.h`。打开头文件时，clangd 会找一个相近的 `.cpp`，借用它的命令，有时借得不对，就会报出找不到文件。打开一个包含它的 `.cpp` 核对一下。

读编译数据库的不只有编辑器。clang-tidy 和其他静态分析工具也靠它知道每个文件怎样编译，它是 C++ 工具之间通用的接口。

## 六、版本矩阵

### 1. 三个版本要配套

工程在自己的机器上编得好好的，换一台就编不过，多半是版本不配。要对上的有三个：

| 版本 | PyTorch v2.14.0 | vLLM v0.35.0 |
|---|---|---|
| C++ 标准 | C++20 | C++20 |
| 编译器 | GCC 11.3 或 Clang 16 以上 | GCC 11.3 以上 |
| CUDA | 12.6 以上 | 跟随 PyTorch |
| CMake | 3.27 以上 | 3.26 以上 |

Table: 编译 PyTorch 和 vLLM 需要的版本

C++ 标准由工程自己决定，不要在环境变量 `CXXFLAGS` 里写 `-std=`，PyTorch 发现了会警告。扩展跟着 PyTorch 用 C++20 就行。

**CUDA 还限制了编译器的上限**。`nvcc` 要把 CPU 部分的代码交给 `gcc` 编译，每个 CUDA 版本只认到某个 `gcc` 版本。`torch/utils/cpp_extension.py` 里有一张表：

| CUDA | GCC | Clang |
|---|---|---|
| 12.6 | 低于 14 | 低于 18 |
| 12.8、12.9 | 低于 15 | 低于 19 |
| 13.0 | 低于 16 | 低于 21 |

Table: 每个 CUDA 版本支持的编译器上限（取自 CUDA_GCC_VERSIONS 和 CUDA_CLANG_VERSIONS）

表里没有的 CUDA 版本，PyTorch 只给一句警告就放行，但 `nvcc` 自己还会检查。所以系统升级后自带的 `gcc` 变新了，CUDA 扩展可能突然编不过，装一个旧版本的 `gcc`，用 `CXX=g++-13` 指定即可。

### 2. 从报错反查

| 报错 | 哪个版本不对 | 怎么处理 |
|---|---|---|
| `#error C++20 or later compatible compiler is required to use PyTorch.` | 标准写成了 C++17，或者没写 | `set(CMAKE_CXX_STANDARD 20)` |
| `unrecognized command line option '-std=c++20'` | 编译器太旧，不认识这个标准（GCC 8 的输出） | 换 GCC 11.3 以上 |
| `GCC-11.3 or newer is required to compile PyTorch` | 同上，PyTorch 在配置时就检查 | 同上 |
| `#error -- unsupported GNU version! ...` | `gcc` 比 CUDA 支持的新 | 查上面的表，用旧一点的 `gcc` |
| `nvcc fatal: Unsupported gpu architecture 'compute_120'` | CUDA 太旧，不认识新显卡 | 升级 CUDA，或从 `TORCH_CUDA_ARCH_LIST` 里去掉它 |
| `FindCUDA says CUDA version is X ..., but the CUDA headers say the version is Y` | 机器上有两套 CUDA，`nvcc` 和头文件各来自一套 | `which nvcc`，和 `CUDA_HOME` 对一下 |
| `version 'GLIBCXX_3.4.32' not found` | 编译的机器比运行的机器新 | 见[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)的「系统库与 Python 的版本」 |
| `undefined symbol: ...`，在 `import` 时出现 | 扩展和 PyTorch 的版本不同 | 同上，看「undefined symbol」一章 |

Table: 版本不配时的报错

前五种在编译时就会出现，照着改就行。最后两种要到别的机器上运行才发现，更难查。官方 wheel 为了能在旧系统上运行，专门在旧系统的镜像里编译：torch 2.14.0 的 `libtorch_cpu.so` 用 GCC 13.3 编译，最高只要求 `GLIBC_2.28`。而在 Ubuntu 26.04 上随手编一个程序，拿到 Debian 12 就报缺少 `GLIBCXX_3.4.32`。

### 3. CI 编译哪些组合

在一种编译器上编过，不代表在别的上面也能过。GCC 和 Clang 的警告不同，x86 和 ARM 上 `char` 的符号也不同。PyTorch 的办法是每个 PR 都把主要的组合编一遍，任务名就写明了组合：

| CI 任务 | 覆盖什么 |
|---|---|
| `linux-jammy-py3.10-gcc11` | 支持的最低一档 GCC |
| `linux-jammy-py3.10-clang21` | 新的 Clang |
| `linux-jammy-cuda13.2-py3.10-gcc11` | CUDA |
| `linux-jammy-cuda13.2-cudnn9-py3.10-clang20` | CUDA 加 Clang |
| `linux-jammy-aarch64-py3.10` | ARM |
| `linux-jammy-rocm-py3.10` | AMD 显卡 |
| `linux-jammy-py3.10-clang21-asan`<br/>`linux-jammy-py3.14t-clang21-tsan` | 带内存检查和线程检查，中篇会讲 |

Table: PyTorch v2.14.0 的一部分 Linux 构建任务（.github/workflows）

vLLM 换了一种办法：把 CUDA、Python、Ubuntu 的版本都写死在 `docker/Dockerfile` 的开头，大家在同一个镜像里编译。自己的扩展如果只在内部使用，用镜像固定版本最省事。

## 七、mini-c10：完整的 `CMakeLists.txt`

### 1. 相对上一步新增的部分

上一步的 mini-c10 有一个库和一个 Python 模块，`CMakeLists.txt` 刚好够编出来。这一步补全日常开发需要的设置：

```cmake title="mini-c10/CMakeLists.txt（省略源文件清单）"
cmake_minimum_required(VERSION 3.18)
project(minic10 CXX)

# ---- 1. 整个工程的设置 ----
set(CMAKE_CXX_STANDARD 20)                 # 与 PyTorch v2.14.0 一致
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# !ref db
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)      # 生成 compile_commands.json，给 clangd 用
# !ref bt +3
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Debug / Release / RelWithDebInfo" FORCE)
endif()

# !ref opt +2
option(BUILD_PYTHON "Build the Python module" OFF)
option(WERROR "Treat warnings as errors" OFF)

# ---- 2. 库 ----
add_library(minic10 SHARED
  minic10/core/Version.cpp
  # ...
  minic10/ops/mul.cpp
)
target_include_directories(minic10 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
find_package(Threads REQUIRED)
target_link_libraries(minic10 PUBLIC Threads::Threads)

# PRIVATE：只管编 minic10 自己，不传给链接它的目标
# !ref priv +4
target_compile_options(minic10 PRIVATE -Wall -Wextra -fvisibility=hidden)
if(WERROR)
  target_compile_options(minic10 PRIVATE -Werror)
endif()

# ---- 3. 示例程序 ----
add_executable(demo examples/demo.cpp)
target_link_libraries(demo PRIVATE minic10)

# ---- 4. Python 模块 ----
if(BUILD_PYTHON)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_minic10 python/minic10_python.cpp)
  target_link_libraries(_minic10 PRIVATE minic10)
endif()
```

- [导出编译数据库](#db)：第五章，编辑器和 clang-tidy 都要用。
- [默认的构建类型](#bt)：第三章第 2 节，不写就没有优化。
- [两个开关](#opt)：默认都关闭。没装 pybind11 也能编；`WERROR` 留给 CI，和 PyTorch 一样。
- [警告和可见性](#priv)：`PRIVATE`，第三章第 6 节。

目标之间的关系如下。`minic10` 只把头文件目录和线程库传下去，警告和可见性留给自己：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：mini-c10 的目标：PUBLIC 的部分传给下游，PRIVATE 的部分留在 minic10
flowchart TB
    THR["<b>Threads::Threads</b><br/>由 find_package 找到"]
    LIB["<b>minic10</b><br/>• PUBLIC：头文件目录、Threads<br/>• PRIVATE：-Wall -Wextra、-fvisibility=hidden"]
    DEMO["<b>demo</b><br/>拿到头文件目录和 Threads"]
    PYM["<b>_minic10</b><br/>• BUILD_PYTHON=ON 才有<br/>• 拿到头文件目录和 Threads"]
    THR -- "PUBLIC" --> LIB
    LIB -- "PRIVATE" --> DEMO
    LIB -- "PRIVATE" --> PYM
```

### 2. 每种配置一个目录

```bash title="Debug 和 Release 各用一个目录"
cmake -S . -B build-debug   -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake -S . -B build-release -G Ninja
cmake --build build-debug && ./build-debug/demo
```

```text title="输出"
mini-c10 0.1, a + a: 0 2 4 6 8 10
```

中篇会在这个基础上加一个 `USE_ASAN` 开关，用第三个目录；下篇再加 `BUILD_TEST`。

> [!NOTE] 进阶：让别人也能 find_package(minic10)
> 要写 `install(TARGETS minic10 EXPORT …)` 导出目标，再配一个 `minic10Config.cmake`，在里面用 `find_dependency(Threads)` 找到自己的依赖。PyTorch 的 `Caffe2Targets.cmake` 和 `TorchConfig.cmake` 就是这两个文件。mini-c10 没有做这一步。

## 八、本文小结

**怎样编得对，改一点又不用全部重来？** 分成两件事：

| 要做到 | 靠什么 | 记住一句话 |
|---|---|---|
| 找到依赖 | `find_package` 加导入的目标 | 路径问 Python 要，链接写 `torch` 一个就够 |
| 编成合适的样子 | `CMAKE_BUILD_TYPE`、警告、`-march` | 选项写进机器码，换一种就要重编 |
| 只编该编的 | Ninja | 比时间，头文件变了，包含它的全部重编 |
| 重编也不真编 | ccache | 比内容，切分支、删目录都能命中 |
| 编辑器看得懂 | `compile_commands.json` | 配置一次就有 |
| 换台机器也能编 | 版本矩阵、CI、Docker | 标准、编译器、CUDA 三个要配套 |

Table: 构建要解决的问题和用到的工具

遇到构建问题，按这个顺序查：

1. 看**第一条**报错，后面的多半是连带的。
2. 用 `cmake --build build -- -v` 看真实的编译命令，宏、头文件目录、标准都在里面。
3. 开关不生效，或者换过环境，删掉构建目录重新配置。
4. 对照第六章的表，看是不是版本不配。

编出来了，接下来是运行。段错误只有一句话，算错了连一句话都没有，怎样找到出错的那一行，由[中篇](/cpp-toolchain-part-2-debugging-and-sanitizers.html)来讲。

**配套代码**：例子在 [`cpp-for-ai-infra/15-toolchain-1/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/15-toolchain-1)，在 Linux 上运行 `./run.sh`，需要 CMake、Ninja、ccache、clangd、QEMU、Docker 和 `torch==2.14.0`；这一步的 mini-c10 在 [`mini-c10/15-full-cmake/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/mini-c10/15-full-cmake)。

## 九、自测

1. 切到另一个虚拟环境，里面装的是另一个版本的 PyTorch，直接 `cmake --build build`，链接的是哪一个？

   <details markdown="1"><summary>答案</summary>

   原来那个。`Torch_DIR` 存在 `build/CMakeCache.txt` 里，不会重新找。要删掉 `build/`，或者用 `cmake --fresh` 重新配置。

   </details>

2. 改了 `c10/core/Device.h` 里一个 inline 函数，Ninja 会重编什么？ccache 能帮多少？

   <details markdown="1"><summary>答案</summary>

   所有直接或间接包含它的 `.cpp`，几乎是整个 `torch_cpu`。内容真的变了，ccache 不会命中。如果只是在某一行的末尾加注释，就全部能命中。

   </details>

3. 线上的程序偶尔崩溃，想在崩溃时看到行号，又不想损失性能，用哪种构建类型？

   <details markdown="1"><summary>答案</summary>

   `RelWithDebInfo`，即 `-O2 -g -DNDEBUG`。`-g` 不改机器码，只让文件变大。

   </details>

4. 编译命令里同时有 `-O2` 和 `-O0`，哪个生效？

   <details markdown="1"><summary>答案</summary>

   后出现的那个。PyTorch 的 Debug 构建就是前面 `-O2`、后面 `-O0`，按 `-O0` 编译。

   </details>

5. 扩展用 `TORCH_CUDA_ARCH_LIST="9.0"` 编译，装到 A100（8.0）上会怎样？怎样一次支持多种卡？

   <details markdown="1"><summary>答案</summary>

   运行时报 `no kernel image is available for execution on the device`，因为里面只有 9.0 的机器码。写成 `"8.0;9.0"`，各生成一份。`9.0+PTX` 不能解决：PTX 只能在同样新或者更新的架构上编译运行，8.0 比它旧。

   </details>

6. 自己的库用 `-Werror` 编译，要不要写成 `target_compile_options(mylib PUBLIC -Werror)`？

   <details markdown="1"><summary>答案</summary>

   不要，写 `PRIVATE`。`PUBLIC` 会让链接你的每个工程都带上 `-Werror`，别人的代码有一条警告就编不过。

   </details>

[^q0]: 编译器每编一个文件，会记下它打开过的所有头文件，Ninja 把记录存起来。`shape.h` 出现在四个 `.o` 的记录里，它比这四个 `.o` 新，所以重编这四个。详见[第四章](#四增量构建与缓存)。
[^q1]: ccache 会比较预处理之后的内容。行尾的注释被去掉了，内容不变，直接取出上次的 `.o`；另起一行会让后面的行号都加一，预处理的结果里带着行号，内容就变了。详见[第四章](#四增量构建与缓存)。
[^q2]: `-march` 决定了编译器能用哪些 CPU 指令。按新 CPU 编译会用到 AVX2 这样的指令，旧 CPU 不认识，执行到那里就终止。给别人用的程序不要写 `-march=native`。详见[第三章](#三编译选项)。
[^q3]: 编得对：用 `find_package` 找到依赖，链接导入的目标；按用途选构建类型；标准、编译器、CUDA 三个版本配套。不用全部重来：Ninja 按时间挑出要重编的文件，ccache 按内容取回编过的结果。详见[第八章](#八本文小结)。
