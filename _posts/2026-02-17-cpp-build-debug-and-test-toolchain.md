---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（08）：构建、调试与测试工具链"
subtitle: "Build, Debug and Test Toolchain"
tags: [C++, AI, AI-Infra]
catalog: true
updated: 2026-11-17
---

PyTorch 的 CI 测试脚本 `.ci/pytorch/test.sh` 里有一段很奇怪的代码。在 ASan 构建下，它先设置一堆环境变量，然后**故意让 Python 进程崩溃**（`echo` 里说四次，其中 `_crash_if_csrc_ubsan` 一行被注释掉，实际执行三次）：

```bash title=".ci/pytorch/test.sh：ASan 构建下故意让 Python 崩溃"
if [[ "$BUILD_ENVIRONMENT" == *asan* ]]; then
    export ASAN_OPTIONS=detect_leaks=0:symbolize=1:detect_stack_use_after_return=true:strict_init_order=true:detect_odr_violation=1:detect_container_overflow=0:check_initialization_order=true:debug=true
    # ...
    export UBSAN_OPTIONS=print_stacktrace=1:suppressions=$PWD/ubsan.supp
    export TORCH_USE_RTLD_GLOBAL=1
    # ...
    LD_PRELOAD=$(clang --print-file-name=libclang_rt.asan-x86_64.so)
    export LD_PRELOAD

    echo "The next four invocations are expected to crash; if they don't that means ASAN/UBSAN is misconfigured"
    (cd test && ! get_exit_code python -c "import torch; torch._C._crash_if_csrc_asan(3)")
    #(cd test && ! get_exit_code python -c "import torch; torch._C._crash_if_csrc_ubsan(0)")
    (cd test && ! get_exit_code python -c "import torch; torch._C._crash_if_vptr_ubsan()")
    (cd test && ! get_exit_code python -c "import torch; torch._C._crash_if_aten_asan(3)")
fi
```

被调用的 `_crash_if_csrc_asan` 在 `torch/csrc/Module.cpp` 里，实现只有几行：声明一个 3 字节的栈数组，然后写第 `arg` 个元素——传 3 就是越界写一个字节：

```cpp title="THPModule_crashIfCsrcASAN：3 字节栈数组越界写"
static PyObject* THPModule_crashIfCsrcASAN(PyObject* module, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "crash_if_csrc_asan expects an int, but got ",
      THPUtils_typename(arg));
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays, modernize-avoid-c-arrays)
  volatile char x[3];
  x[THPUtils_unpackInt(arg)] = 0;
  // NOLINTNEXTLINE(clang-analyzer-core.CallAndMessage)
  return THPUtils_packInt32(x[0]);
  END_HANDLE_TH_ERRORS
}
```

对一个 Java 工程师来说，这段脚本里几乎每一行都需要解释：

- 为什么要 `LD_PRELOAD` 一个 `libclang_rt.asan-x86_64.so`？为什么是 `clang --print-file-name` 算出来的路径？[^q0]
- `ASAN_OPTIONS` 里 `detect_leaks=0` 是什么意思，为什么 PyTorch 要关掉泄漏检测？[^q1]
- `TORCH_USE_RTLD_GLOBAL=1` 和 UBSan 有什么关系？（脚本注释解释了：不这样做会有多份 `libtorch` 的类型信息，UBSan 的 vptr 检查会误报。）
- 越界写一个字节，为什么在普通构建下**不会崩**，非要 ASan 才能抓到？为什么 CI 要先确认"确实会崩"再跑测试？[^q2]
- `NOLINTNEXTLINE(...)` 注释是给谁看的？`cppcoreguidelines-avoid-c-arrays` 是什么？[^q3]

在 Java 里，越界写会抛 `ArrayIndexOutOfBoundsException`，这是 JVM 保证的；用不用 IDE 调试、开不开优化都不影响程序语义；构建、依赖、测试由 Maven 或 Gradle 一站式管。C++ 没有这些保证：越界写是未定义行为，默认什么都不会发生（直到别的地方莫名其妙地坏了）；`-O2` 编译出来的程序在调试器里看不到局部变量；构建系统（CMake）、编译器（gcc/clang/nvcc）、测试框架（gtest）、格式化和静态检查（clang-format/clang-tidy）、动态检查（sanitizers）是五套独立的工具，每套都要单独学。

前七篇讲的是语言机制。这一篇讲**工程闭环**：怎么把代码可靠地编出来、出问题时怎么看进去、怎么防止它再坏。核心问题是：

> **一个 C++ 改动，从写完到确认正确、没有内存错误、不会在别的编译器上炸，需要跑哪些东西？[^q4]**

## 一、总览

本篇按一个 C++ 改动要过的三关组织：先让它编出来（第二到五章：CMake 的目标模型、构建速度、编译选项、`compile_commands.json`），再确认它是对的（第六到九章：调试器、崩溃排查、sanitizer、gtest），最后让它合乎规范、换一套工具链也能编（第十、十一章：lint 规则、工具链版本矩阵）。第十二章回到 PyTorch 的源码看这些工具的配置，第十三章把 mini-c10 补成一个完整的工程，第十四章是按成本排好的检查清单。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：编出来 → 确认对 → 合规范、换工具链也能编，再回到源码与 mini-c10
flowchart TB
    subgraph BUILD["编出来（第二至五章）"]
        direction TB
        C2["<b>CMake 的目标模型（第二章）</b><br/>• 构建工具的生成器<br/>• 目标与属性<br/>• PUBLIC、PRIVATE、INTERFACE<br/>• find_package(Torch) 找到了什么"]
        C3["<b>构建速度（第三章）</b><br/>• 全量构建为什么要一小时<br/>• Ninja<br/>• ccache 与 sccache<br/>• 增量构建控制在分钟级"]
        C4["<b>编译选项（第四章）</b><br/>• 优化级别与调试信息<br/>• PyTorch 实际的编译选项<br/>• -march：目标 CPU 架构"]
        C5["<b>compile_commands.json 与 clangd（第五章）</b><br/>• IDE 为什么读不懂 C++ 项目<br/>• clangd<br/>• 与 lint 的关系"]
        C2 -- "目标定好了，构建要快" --> C3
        C3 -- "编出什么样的机器码" --> C4
        C4 -- "构建目录的另一个产物" --> C5
    end
    subgraph CHECK["确认它是对的（第六至九章）"]
        direction TB
        C6["<b>gdb / lldb（第六章）</b><br/>• 从 Python 进程进入 C++<br/>• 在 kernel launch 前打断点<br/>• pytorch-gdb.py<br/>• -O2 下变量为什么消失"]
        C7["<b>段错误、栈溢出、use-after-free（第七章）</b><br/>• 崩了：拿到栈<br/>• 栈溢出<br/>• 没崩但不对"]
        C8["<b>Sanitizers（第八章）</b><br/>• 编译期插桩<br/>• 一次真实的 ASan 报告<br/>• PyTorch 怎么接进 CMake 与 CI<br/>• 什么时候跑哪个"]
        C9["<b>gtest（第九章）</b><br/>• gtest 的形状<br/>• 三个测试目录<br/>• C++ 测试与 Python 测试的分工"]
        C6 -- "崩溃与内存错误" --> C7
        C7 -- "没崩的内存错误怎么抓" --> C8
        C8 -- "把正确性固定成测试" --> C9
    end
    subgraph NORM["合规范、换工具链也能编（第十、十一章）"]
        direction TB
        C10["<b>clang-format、clang-tidy 与 lint（第十章）</b><br/>• .clang-format<br/>• .clang-tidy<br/>• .lintrunner.toml"]
        C11["<b>工具链版本矩阵（第十一章）</b><br/>• 三个版本轴<br/>• PyTorch CI 的矩阵<br/>• 版本不匹配的典型症状"]
        C10 -- "换编译器、换平台也能编" --> C11
    end
    C12["<b>回到源码（第十二章）</b><br/>• intrusive_ptr_test.cpp<br/>• pytorch-gdb.py<br/>• 读 .clang-tidy 的检查名"]
    C13["<b>mini-c10：补齐工程（第十三章）</b><br/>• CMakeLists.txt<br/>• 两个 gtest 文件<br/>• lldb 会话：从入口断到 kernel<br/>• .clang-format"]
    C14["<b>工程实践建议与常见错误（第十四章）</b><br/>• 一个 C++ 改动的检查清单<br/>• 构建、调试<br/>• Sanitizer、测试"]
    C5 -- "编出来了，跑起来不对" --> C6
    C9 -- "对了，还要合乎规范" --> C10
    C11 -- "工具在 PyTorch 里的配置" --> C12
    C12 -- "用自己的工程走一遍" --> C13
    C13 -- "按成本排成检查清单" --> C14
    classDef build fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef check fill:#fde7c8,stroke:#c98a00,color:#222
    classDef norm fill:#f3e5f5,stroke:#8e24aa,color:#222
    classDef src fill:#e0f7fa,stroke:#00838f,color:#222
    classDef mini fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef tips fill:#f4f4f4,stroke:#888,color:#222
    class C2,C3,C4,C5 build
    class C6,C7,C8,C9 check
    class C10,C11 norm
    class C12 src
    class C13 mini
    class C14 tips
```

**说明**：

- **CMake 的目标模型**：CMake 生成交给 Ninja 的构建文件；库和可执行文件是目标，属性按 `PUBLIC` / `PRIVATE` / `INTERFACE` 传给下游；`find_package(Torch)` 给扩展带来头文件、库和编译选项（[第二章](#二cmake-的目标模型)）。
- **构建速度**：Ninja 让并行度和依赖跟踪不成为瓶颈，ccache / sccache 跨构建目录复用编译结果，增量构建能控制在分钟级（[第三章](#三构建速度ninjaccachesccache-与增量构建)）。
- **编译选项**：优化级别、调试信息、目标架构在编译时写进机器码，编完不能改（[第四章](#四编译选项优化级别调试信息警告与目标架构)）。
- **`compile_commands.json` 与 clangd**：每个翻译单元一条编译命令，clangd 和 clang-tidy 读它才知道每个文件的 `-I`、`-D`、`-std`（[第五章](#五compile_commandsjson-与-clangd)）。
- **gdb / lldb**：从 Python 进程断到 C++ kernel，用 `pytorch-gdb.py` 看 `at::Tensor` 的内容；`-O2` 下变量可能不存在，所以调试用 Debug 构建（[第六章](#六gdb--lldb从-python-进程断到-c-kernel)）。
- **段错误、栈溢出、use-after-free**：崩了就拿到栈，没崩但结果不对的内存错误走另一条排查路径（[第七章](#七段错误栈溢出use-after-free-的排查路径)）。
- **Sanitizers**：编译期插桩，把越界、use-after-free、数据竞争变成第一次发生就报告；ASan 与 TSan 不能同时开（[第八章](#八sanitizers让未定义行为变成确定的报告)）。
- **gtest**：C++ 层的契约编成测试二进制来测，能从 Python 观察到的行为用 pytest 测（[第九章](#九gtestc-测试的组织方式)）。
- **clang-format、clang-tidy 与 lint**：格式、静态检查和 PyTorch 的 lintrunner 规则（[第十章](#十clang-formatclang-tidy-与-pytorch-的-lint-规则)）。
- **工具链版本矩阵**：编译器、CUDA、C++ 标准三个版本轴，PyTorch CI 在矩阵的各个格子里各编各跑一遍（[第十一章](#十一工具链版本矩阵)）。
- **回到源码**：读一个 C++ 测试文件、一个调试器扩展和 `.clang-tidy` 的检查名（[第十二章](#十二回到源码)）。
- **mini-c10：补齐工程**：给 mini-c10 写完整的 `CMakeLists.txt`、两个 gtest 文件、一次 lldb 会话和 `.clang-format`（[第十三章](#十三mini-c10补齐工程)）。
- **工程实践建议与常见错误**：一个 C++ 改动从写完到合入的检查清单，以及构建、调试、sanitizer、测试各自的注意点（[第十四章](#十四工程实践建议与常见错误)）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：一个 C++ 改动从写完到合入经过的工具链
flowchart TB
    SRC["<b>改动</b><br/>• .cpp / .h<br/>• CMakeLists.txt"]
    GEN["<b>构建目录 build/</b><br/>• build.ninja<br/>• CMakeCache.txt<br/>• compile_commands.json"]
    BIN["<b>产物</b><br/>.o → libc10.so、libtorch_cpu.so、bin/ 下的测试二进制"]
    IDE["<b>clangd、clang-tidy</b><br/>• 编辑时的红线<br/>• 提交前的静态检查"]
    TEST["<b>gtest 二进制 + pytest</b><br/>• C++ 层的契约<br/>• Python 可见的行为"]
    DBG["<b>gdb / lldb、core dump</b><br/>• 看变量<br/>• 拿崩溃点的栈"]
    SAN["<b>ASan + UBSan、TSan 构建</b><br/>单独的构建目录，同一批测试再跑一遍"]
    CI["<b>CI 矩阵</b><br/>• gcc / clang<br/>• x86_64 / aarch64<br/>• CUDA 版本"]
    SRC -- "cmake 配置（第二章）" --> GEN
    GEN -- "Ninja + ccache 编译链接（第三章）<br/>-O、-g、-march 在此定死（第四章）" --> BIN
    GEN -- "逐文件的编译命令（第五、十章）" --> IDE
    BIN -- "运行测试（第九章）" --> TEST
    TEST -- "失败或崩溃（第六、七章）" --> DBG
    TEST -- "通过；改了内存或并发（第八章）" --> SAN
    SAN -- "提 PR（第十一章）" --> CI
    DBG -. "修改后重来" .-> SRC
```

- **构建目录**：`cmake` 配置一次生成的目录。里面有交给 Ninja 的 `build.ninja`、固化了全部开关的 `CMakeCache.txt`，以及每个翻译单元一条编译命令的 `compile_commands.json`。Debug、Release、ASan 各用一个目录。
- **产物**：Ninja 按依赖关系并行调用编译器，ccache 按预处理后的内容复用 `.o`，再链接出 `libc10.so`、`libtorch_cpu.so` 和 `build/bin/` 下的测试二进制。优化级别、调试信息、目标架构在这一步写进机器码，编完不能改。
- **clangd、clang-tidy**：都要读 `compile_commands.json` 才知道每个文件的 `-I`、`-D`、`-std`。clang-format 只管格式，只需要源文件和 `.clang-format`。
- **gtest 二进制与 pytest**：C++ 层的契约（引用计数、移动语义）编成可执行文件来测；能从 Python 观察到的行为用 pytest 测。
- **gdb / lldb、core dump**：依赖 `-g` 写进二进制的 DWARF 调试信息。`-O2` 下变量和栈帧可能不存在，所以调试用 Debug 构建。
- **sanitizer 构建**：编译期插桩，把越界、use-after-free、数据竞争从"未定义、表现随机"变成第一次发生就报告。ASan 与 TSan 不能同时开，各占一个构建目录。
- **CI 矩阵**：同一份改动用 gcc 与 clang、在 x86_64 与 aarch64 上、配不同的 CUDA 版本各编各跑一遍。

这条链按成本从低到高排成八步的检查清单，在[第十四章](#十四工程实践建议与常见错误)。Java 读者在这条链上会遇到三类落差：构建、依赖、测试不再由一个工具管；调试器能看到什么取决于优化级别；内存安全没有运行时兜底。每一处的对照以提示块的形式放在对应机制之后。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | CMake 的目标模型 | 目标与属性<br/>PUBLIC/PRIVATE/INTERFACE<br/>`find_package(Torch)` 找到了什么<br/>vLLM 怎么用 |
| 三 | 构建速度 | PyTorch 全量构建为什么慢<br/>Ninja<br/>ccache/sccache<br/>增量构建控制在分钟级 |
| 四 | 编译选项 | 优化级别与调试信息<br/>PyTorch 实际的编译选项<br/>-march |
| 五 | `compile_commands.json` 与 clangd | 让 IDE 和静态分析工具理解百万行项目 |
| 六 | gdb / lldb | 从 Python 进程进入 C++<br/>在 kernel 前打断点<br/>`pytorch-gdb.py`<br/>-O2 下变量为什么消失 |
| 七 | 段错误、栈溢出、use-after-free | 五类内存错误<br/>崩了与没崩两条排查路径 |
| 八 | Sanitizers | 插桩原理<br/>一次真实的 ASan 报告<br/>PyTorch 怎么接进 CMake 与 CI<br/>什么时候跑哪个 |
| 九 | gtest | gtest 的形状<br/>三个测试目录<br/>C++ 测试与 Python 测试的分工<br/>从写完到被 CI 跑 |
| 十 | clang-format、clang-tidy 与 lint | .clang-format、.clang-tidy、.lintrunner.toml |
| 十一 | 工具链版本矩阵 | 三个版本轴<br/>PyTorch CI 的矩阵<br/>版本不匹配的典型症状 |
| 十二 | 回到源码 | `intrusive_ptr_test.cpp`、`tools/gdb/pytorch-gdb.py`、.clang-tidy |
| 十三 | mini-c10：补齐工程 | `CMakeLists.txt`、两个 gtest 文件、lldb 会话、.clang-format |
| 十四 | 工程实践建议与常见错误 |  |
| 十五 | 本文小结 |  |
| 十六 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、CMake 的目标模型

### 1. CMake 不是构建工具，是构建工具的生成器

[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)讲过 C++ 的四阶段：预处理、编译、汇编、链接。这些都由编译器驱动（`clang++ a.cpp b.cpp -o prog`）。但一个项目有几千个 `.cpp`，哪些文件编进哪个库、库之间怎么链接、头文件路径是什么、每个文件用什么选项，需要有人描述。描述这些的语言是 CMake，描述文件是 `CMakeLists.txt`。

CMake 自己不编译任何东西。它读 `CMakeLists.txt`，生成另一个构建系统的输入文件——Makefile、`build.ninja` 或 Visual Studio 工程——然后由 `make`/`ninja` 去调用编译器。所以流程是两步：

```bash title="CMake 的两步：配置与构建"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release   # 配置：生成 build/build.ninja
cmake --build build                                        # 构建：等价于 (cd build && ninja)
```

CMake 只描述项目：执行构建交给 Ninja，依赖它也不下载——C++ 没有中央仓库，依赖要么系统安装，要么 git submodule 进 `third_party/`，要么用 `FetchContent`/vcpkg/conan 之类没有统一标准的方案。这就是[系列总纲](/cpp-for-ai-infra.html)说的"三件事由 CMake、编译器和测试框架分别负责"。

> [!NOTE] 与 Java 对照：描述项目、执行构建、管理依赖
> Maven / Gradle 读 `pom.xml` / `build.gradle` 后自己执行构建，并按坐标从中央仓库下载依赖。CMake 读 `CMakeLists.txt` 后只生成 `build.ninja`，构建由 Ninja 执行，依赖要事先以某种方式放到机器上。Java 里一条 `mvn package` 做完的事，这里分属几个独立的工具。

### 2. 目标：库、可执行文件，以及它们的属性

现代 CMake（3.x 之后）的核心概念是**目标（target）**：一个库或一个可执行文件。每个目标有一组属性——源文件、头文件搜索路径、编译选项、宏定义、链接的其他目标。四个最常用的命令：

```cmake title="现代 CMake 四个最常用的目标命令"
add_library(c10 ${C10_SRCS} ${C10_HEADERS})          # 创建一个库目标（静态还是动态由 BUILD_SHARED_LIBS 决定）
add_executable(c10_intrusive_ptr_test intrusive_ptr_test.cpp)   # 创建一个可执行文件目标

target_include_directories(c10 PUBLIC <dir>)          # 头文件搜索路径 → 编译时的 -I<dir>
target_compile_options(c10 PRIVATE -fvisibility=hidden)   # 编译选项
target_compile_definitions(c10 PRIVATE C10_BUILD_MAIN_LIB) # 宏定义 → -DC10_BUILD_MAIN_LIB
target_link_libraries(c10_intrusive_ptr_test c10 gtest gtest_main)  # 链接依赖
```

这些都能在 `c10/CMakeLists.txt` 里找到原样。库目标部分（删节）：

```cmake title="c10/CMakeLists.txt 的库目标部分（删节）"
# c10/CMakeLists.txt
file(GLOB C10_SRCS
        *.cpp
        core/*.cpp
        core/impl/*.cpp
        mobile/*.cpp
        macros/*.cpp
        util/*.cpp
      )
# ...
if(NOT BUILD_LIBTORCHLESS)
  add_library(c10 ${C10_SRCS} ${C10_HEADERS})
  torch_compile_options(c10)
  # ...
  # If building shared library, set dllimport/dllexport proper.
  target_compile_options(c10 PRIVATE "-DC10_BUILD_MAIN_LIB")
  # Enable hidden visibility if compiler supports it.
  if(${COMPILER_SUPPORTS_HIDDEN_VISIBILITY})
    target_compile_options(c10 PRIVATE "-fvisibility=hidden")
  endif()
  # ...
  target_link_libraries(c10 PUBLIC headeronly)
  target_link_libraries(c10 PRIVATE fmt::fmt-header-only)
  target_link_libraries(c10 PRIVATE nlohmann)
  target_link_libraries(c10 PRIVATE moodycamel)
  # ...
  target_include_directories(
      c10 PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../>
      $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}>
      $<INSTALL_INTERFACE:include>)
endif()

add_subdirectory(test)
add_subdirectory(benchmark)
```

[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)的 mini-c10 骨架就是照它写的。

**`file(GLOB ...)`**：用通配符收集源文件。CMake 官方一直不推荐 glob——新增文件后必须重新运行 cmake，否则构建系统不知道它的存在；CMake 3.12 起可以加 `CONFIGURE_DEPENDS` 让构建系统在每次构建前重新检查通配结果，但 v2.10.0 的 `c10/CMakeLists.txt` 没有用它，所以在 c10 下新增一个 `.cpp` 之后要手动重跑 cmake。c10 用 glob；上层的 `caffe2/CMakeLists.txt` 则从 `build_variables.bzl` 读显式的文件列表（[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)提过，那是"哪个 `.cpp` 进哪个库"的权威清单）。

**`torch_compile_options(c10)`**：一个 CMake 函数，定义在 `cmake/public/utils.cmake`，把整个项目共用的警告选项、`-fvisibility=hidden`、`-Werror` 策略一次加到目标上。第四章读它。

**`$<BUILD_INTERFACE:...>` / `$<INSTALL_INTERFACE:...>`**：生成器表达式。头文件路径在"从源码树构建"和"安装后被别的项目用"两种场景下不同：构建时是 `c10/../`（即仓库根，这样 `#include <c10/core/Device.h>` 能解析），安装后是 `<prefix>/include`。

### 3. `PUBLIC` / `PRIVATE` / `INTERFACE`：属性的传递性

上面每个 `target_*` 命令都带一个关键字。它决定属性**传不传给链接到这个目标的下游**：

| 关键字 | 对自己生效 | 传给下游 | 典型用法 |
|---|---|---|---|
| `PRIVATE` | 是 | 否 | 实现细节：`-fvisibility=hidden`、`-DC10_BUILD_MAIN_LIB`、只在 `.cpp` 里用的第三方库（`fmt`、`nlohmann`） |
| `PUBLIC` | 是 | 是 | 接口的一部分：头文件目录（下游要 include 你的头）、头文件里 `#include` 了的库（`headeronly`、`glog`） |
| `INTERFACE` | 否 | 是 | 纯头文件库（自己没有 `.cpp` 可编译），或者"只是为了把一组属性打包"的假目标 |

Table: PUBLIC、PRIVATE、INTERFACE 的传播规则

判断标准只有一个：**这个属性是否出现在当前头文件里**。`c10` 的头文件 `#include <torch/headeronly/...>`，所以 `headeronly` 是 `PUBLIC`——任何 include 了 c10 头文件的下游都需要它的路径。`fmt` 只在 `c10/util/*.cpp` 里用，所以 `PRIVATE`——下游不需要知道 fmt 存在。`-fvisibility=hidden` 是 c10 自己怎么编的问题，`PRIVATE`——如果写成 `PUBLIC`，所有链接 c10 的目标都会变成 hidden 可见性，扩展模块的 `PyInit_*` 会消失。

传递是链式的：`torch_cpu` 链接 `c10`（`PUBLIC`），`torch_python` 链接 `torch_cpu`，于是 `torch_python` 自动拿到 c10 的头文件路径和 `headeronly`。这也是为什么 `find_package(Torch)` 之后只需要 `target_link_libraries(my_ext torch)` 一行——所有传递属性自动带过来。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：c10 的属性沿 target_link_libraries 传播：PUBLIC 的头文件目录和 headeronly 一路传到扩展，PRIVATE 的 fmt 与 hidden 可见性留在 c10
flowchart TB
    C10["<b>c10</b><br/>• PUBLIC：c10 头文件目录、headeronly<br/>• PRIVATE：fmt、-fvisibility=hidden、-DC10_BUILD_MAIN_LIB"]
    C10 -->|"PUBLIC 部分传下去"| CPU["<b>torch_cpu</b><br/>• 链接 c10（PUBLIC）<br/>• 拿到：c10 头文件目录、headeronly"]
    CPU -->|"c10 作为 PUBLIC 依赖继续传"| DOWN["<b>torch_python、my_ext</b><br/>拿到：c10 头文件目录、headeronly"]
    C10 -.->|"PRIVATE：不传"| KEEP["fmt、hidden 可见性只出现在<br/>c10 自己的 .cpp 的编译命令里"]
```

如果把 `-fvisibility=hidden` 错写成 `PUBLIC`，它会沿实线一路传到 `my_ext`，扩展的 `PyInit_*` 就不再导出。

> [!NOTE] 与 Java 对照：依赖的传递范围
> 最接近的是 Gradle `java-library` 插件的 `api` 与 `implementation`：前者进入下游的编译 classpath，后者不进；Maven 的 scope（`compile` 传给下游，`provided` 不传）是同一类概念。不同在于传递的东西：Java 传的只有 jar 这一种，CMake 传的是头文件路径、宏定义、编译选项、链接选项四类属性。传错的后果出现在下游的编译期或链接期，而不是运行期的 `ClassNotFoundException`。

### 4. `find_package(Torch)` 找到了什么

写一个链接 libtorch 的项目，CMake 文件的第一行通常是：

```cmake title="find_package(Torch) 加 target_link_libraries"
find_package(Torch REQUIRED)
target_link_libraries(my_ext torch)
```

`find_package(Torch)` 做的事是：在 `CMAKE_PREFIX_PATH` 里找一个叫 `TorchConfig.cmake` 的文件并执行它。这个文件由 PyTorch 构建时从模板 `cmake/TorchConfig.cmake.in` 生成（`caffe2/CMakeLists.txt` 末尾的 `configure_file(... TorchConfig.cmake.in ...)`），安装到 `<prefix>/share/cmake/Torch/`；pip 装的 wheel 里，`<prefix>` 就是 `site-packages/torch/`。

模板开头说明了它输出什么：

```cmake title="TorchConfig.cmake.in 开头的说明"
# cmake/TorchConfig.cmake.in
# FindTorch
# -------
#
# Finds the Torch library
#
# This will define the following variables:
#
#   TORCH_FOUND        -- True if the system has the Torch library
#   TORCH_INCLUDE_DIRS -- The include directories for torch
#   TORCH_LIBRARIES    -- Libraries to link against
#   TORCH_CXX_FLAGS    -- Additional (required) compiler flags
#
# and the following imported targets:
#
#   torch
```

主体部分（删节）：

```cmake title="TorchConfig.cmake.in 主体（删节）"
if(DEFINED ENV{TORCH_INSTALL_PREFIX})
  set(TORCH_INSTALL_PREFIX $ENV{TORCH_INSTALL_PREFIX})
else()
  # Assume we are in <install-prefix>/share/cmake/Torch/TorchConfig.cmake
  get_filename_component(CMAKE_CURRENT_LIST_DIR "${CMAKE_CURRENT_LIST_FILE}" PATH)
  get_filename_component(TORCH_INSTALL_PREFIX "${CMAKE_CURRENT_LIST_DIR}/../../../" ABSOLUTE)
endif()

# Include directories.
set(TORCH_INCLUDE_DIRS
  ${TORCH_INSTALL_PREFIX}/include
  ${TORCH_INSTALL_PREFIX}/include/torch/csrc/api/include)

# Library dependencies.
if(@BUILD_SHARED_LIBS@)
  find_package(Caffe2 REQUIRED PATHS ${CMAKE_CURRENT_LIST_DIR}/../Caffe2)
  set(TORCH_LIBRARIES torch ${Caffe2_MAIN_LIBS})
  append_torchlib_if_found(c10)
else()
  add_library(torch STATIC IMPORTED) # set imported_location at the bottom
  #library need whole archive
  append_wholearchive_lib_if_found(torch torch_cpu)
  if(@USE_CUDA@)
    append_wholearchive_lib_if_found(torch_cuda c10_cuda)
  endif()
  # ...
endif()

if(@USE_CUDA@)
  # ...
  if(@BUILD_SHARED_LIBS@)
    find_library(C10_CUDA_LIBRARY c10_cuda PATHS "${TORCH_INSTALL_PREFIX}/lib")
    list(APPEND TORCH_CUDA_LIBRARIES ${C10_CUDA_LIBRARY} ${Caffe2_PUBLIC_CUDA_DEPENDENCY_LIBS})
  endif()
  list(APPEND TORCH_LIBRARIES ${TORCH_CUDA_LIBRARIES})
endif()

find_library(TORCH_LIBRARY torch PATHS "${TORCH_INSTALL_PREFIX}/lib")
# ...
set_target_properties(torch PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${TORCH_INCLUDE_DIRS}"
    CXX_STANDARD 17
)
if(TORCH_CXX_FLAGS)
  set_property(TARGET torch PROPERTY INTERFACE_COMPILE_OPTIONS "${TORCH_CXX_FLAGS}")
endif()

find_package_handle_standard_args(Torch DEFAULT_MSG TORCH_LIBRARY TORCH_INCLUDE_DIRS)
```

**说明**：

1. **定位安装前缀**：从自己所在的路径向上三级（`share/cmake/Torch/` → `<prefix>`）。所以 `find_package(Torch)` 之前必须让 CMake 找到这个目录——要么 `-DCMAKE_PREFIX_PATH=$(python -c 'import torch;print(torch.utils.cmake_prefix_path)')`，要么 `-DTorch_DIR=...`。

2. **头文件路径**：两个目录。[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)手写 `g++` 命令时发现 `torch/torch.h` 需要额外的 `include/torch/csrc/api/include`，这里就是原因。

3. **动态库分支**（pip wheel 都是这个分支）：`find_package(Caffe2)` 加载同目录的 `Caffe2Config.cmake` 和 `Caffe2Targets.cmake`。后者是 PyTorch 构建时 `install(EXPORT Caffe2Targets ...)` 导出的文件（顶层 `CMakeLists.txt`），里面是一组 **IMPORTED 目标**——`c10`、`torch_cpu`、`torch_cuda`、`torch` 等——每个都记录了 `.so` 的绝对路径和它们之间的 `PUBLIC` 依赖关系。`Caffe2Config.cmake.in` 里 `set(Caffe2_MAIN_LIBS torch_library)`。于是 `TORCH_LIBRARIES` 是 `torch;torch_library;<c10 的路径>`。

4. **静态库分支**：没有 `Caffe2Targets.cmake` 可用（顶层 `CMakeLists.txt` 明确说 "Generated cmake files are only available when building shared libs"），只能手工 `find_library` 每一个 `.a`，而且 `torch`/`torch_cpu` 要用 `--whole-archive`——[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)和[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)讲过原因：静态注册的算子所在的 `.o` 没有被任何符号引用，链接器会丢掉它们。这里对三个平台各写了一遍：Linux 的 `-Wl,--whole-archive`、macOS 的 `-Wl,-force_load`、MSVC 的 `-WHOLEARCHIVE:`。

5. **给 `torch` 目标设属性**：`INTERFACE_INCLUDE_DIRECTORIES` 就是 2.3 节的 `INTERFACE` 传递——链接 `torch` 的目标自动拿到头文件路径；`CXX_STANDARD 17` 声明 PyTorch 2.10 的头文件需要 C++17——与本系列 mini-c10 用的标准一致。`TORCH_CXX_FLAGS` 在模板里只是"如果有就设上"——在 v2.10.0 的源码树里，这个模板文件本身并没有 `set(TORCH_CXX_FLAGS ...)`，也没有任何 `_GLIBCXX_USE_CXX11_ABI` 的字样。（PyTorch 2.x 中的变化：早期版本的 `TorchConfig.cmake.in` 会写 `set(TORCH_CXX_FLAGS "-D_GLIBCXX_USE_CXX11_ABI=@GLIBCXX_USE_CXX11_ABI@")`，让下游自动继承 ABI 设置；2.6/2.7 Linux wheel 统一切到 CXX11 ABI 后，2.8 起这一行从 CMake 模板里删除（同时 `cpp_extension.py` 也不再传 `-D_GLIBCXX_USE_CXX11_ABI`）——v2.10.0 的 `cmake/` 目录下已经找不到它。老教程里 `set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")` 这一行在 2.10 上是无害的空操作。）

`find_package(Torch)` 找到的是**一组 IMPORTED 目标（`torch`、`torch_cpu`、`c10`……），每个目标知道自己的 `.so` 在哪里、头文件在哪里、需要什么 C++ 标准、依赖哪些其他目标**。你链接 `torch`，链接器命令行上出现的是 `libtorch.so libtorch_cpu.so libc10.so ...` 的绝对路径。

> [!NOTE] 与 Java 对照：find_package 不是声明一个 Maven 依赖
> Maven 依赖是一个坐标，Maven 负责把 jar 下载到本地；jar 与平台无关，拿到就能用。`find_package` 只是**找**别人已经装好的东西：装在哪里、版本对不对、编译器和 ABI 是否匹配，都由你负责。找到的 `.so` 与平台、编译器、ABI 绑定，所以依赖出问题可能暴露在四个阶段中的任何一个：配置期 `find_package` 失败、编译期头文件找不到、链接期 undefined reference、加载期 `.so` 找不到。

### 5. vLLM 是怎么用它的

vLLM 是一个"链接 libtorch 的外部项目"的完整样本。它的 `CMakeLists.txt` 开头：

```cmake title="vLLM CMakeLists.txt 开头"
cmake_minimum_required(VERSION 3.26)
# ...
project(vllm_extensions LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# ...
include(${CMAKE_CURRENT_LIST_DIR}/cmake/utils.cmake)
# ...
#
# Supported/expected torch versions for CUDA/ROCm.
#
# Currently, having an incorrect pytorch version results in a warning
# rather than an error.
#
set(TORCH_SUPPORTED_VERSION_CUDA "2.9.1")
set(TORCH_SUPPORTED_VERSION_ROCM "2.9.1")
# ...
if (VLLM_PYTHON_EXECUTABLE)
  find_python_from_executable(${VLLM_PYTHON_EXECUTABLE} "${PYTHON_SUPPORTED_VERSIONS}")
else()
  message(FATAL_ERROR
    "Please set VLLM_PYTHON_EXECUTABLE to the path of the desired python version"
    " before running cmake configure.")
endif()

#
# Update cmake's `CMAKE_PREFIX_PATH` with torch location.
#
append_cmake_prefix_path("torch" "torch.utils.cmake_prefix_path")
# ...
find_package(Torch REQUIRED)
```

**说明**：

1. `CMAKE_CXX_STANDARD 17`：vLLM 0.15 和 PyTorch 2.10 一样用 C++17 编译，与本系列一致。
2. `TORCH_SUPPORTED_VERSION_CUDA "2.9.1"`：vLLM v0.15.0 钉的是 torch 2.9.1（`pyproject.toml` 和 `requirements/` 里的版本与此保持同步），注释说版本不匹配只是警告而不是错误——`find_package(Torch)` 之后它会比较 `Torch_VERSION` 与这个值。这就是"扩展项目要钉住 libtorch 版本"的具体做法：ABI 契约（[《与 Python 之间》](/cpp-pybind11-python-c-api-and-abi.html)）意味着 vLLM 的 `.so` 只对它编译时那个 libtorch 版本负责。

`append_cmake_prefix_path` 定义在 `cmake/utils.cmake`，就是"问 Python 要路径"：

```cmake title="vllm/cmake/utils.cmake 的 run_python：问 Python 要路径"
# vllm/cmake/utils.cmake
function (run_python OUT EXPR ERR_MSG)
  execute_process(
    COMMAND
    "${Python_EXECUTABLE}" "-c" "${EXPR}"
    OUTPUT_VARIABLE PYTHON_OUT
    RESULT_VARIABLE PYTHON_ERROR_CODE
    ERROR_VARIABLE PYTHON_STDERR
    OUTPUT_STRIP_TRAILING_WHITESPACE)

  if(NOT PYTHON_ERROR_CODE EQUAL 0)
    message(FATAL_ERROR "${ERR_MSG}: ${PYTHON_STDERR}")
  endif()
  set(${OUT} ${PYTHON_OUT} PARENT_SCOPE)
endfunction()

# Run `EXPR` in python after importing `PKG`. Use the result of this to extend
# `CMAKE_PREFIX_PATH` so the torch cmake configuration can be imported.
macro (append_cmake_prefix_path PKG EXPR)
  run_python(_PREFIX_PATH
    "import ${PKG}; print(${EXPR})" "Failed to locate ${PKG} path")
  list(APPEND CMAKE_PREFIX_PATH ${_PREFIX_PATH})
endmacro()
```

这解决了 C++ 世界"依赖管理没有标准答案"的一个具体实例：vLLM 的依赖 libtorch 不是系统包，而是**当前 Python 环境里 pip 装的那一份**。所以让 CMake 去问那个 Python：`torch.utils.cmake_prefix_path` 返回 `site-packages/torch/share/cmake`，追加到 `CMAKE_PREFIX_PATH`，`find_package(Torch)` 就能找到 `TorchConfig.cmake`。同一个文件里的 `get_torch_gpu_compiler_flags` 用同样的手法向 `torch.utils.cpp_extension.COMMON_NVCC_FLAGS` 要 nvcc 的默认选项——保证扩展用的 CUDA 编译选项和 PyTorch 自己一致。

最后创建扩展目标的函数 `define_extension_target`（同一文件末尾，删节）：

```cmake title="define_extension_target：创建扩展目标（删节）"
function (define_extension_target MOD_NAME)
  cmake_parse_arguments(PARSE_ARGV 1
    ARG
    "WITH_SOABI"
    "DESTINATION;LANGUAGE;USE_SABI"
    "SOURCES;ARCHITECTURES;COMPILE_FLAGS;INCLUDE_DIRECTORIES;LIBRARIES")
  # ...
  if (ARG_USE_SABI AND NOT IS_FREETHREADED_PYTHON)
    Python_add_library(${MOD_NAME} MODULE USE_SABI ${ARG_USE_SABI} ${SOABI_KEYWORD} "${ARG_SOURCES}")
  else()
    Python_add_library(${MOD_NAME} MODULE ${SOABI_KEYWORD} "${ARG_SOURCES}")
  endif()
  # ...
  target_compile_options(${MOD_NAME} PRIVATE
    $<$<COMPILE_LANGUAGE:${ARG_LANGUAGE}>:${ARG_COMPILE_FLAGS}>)

  target_compile_definitions(${MOD_NAME} PRIVATE
    "-DTORCH_EXTENSION_NAME=${MOD_NAME}")

  target_link_libraries(${MOD_NAME} PRIVATE torch ${ARG_LIBRARIES})

  # Don't use `TORCH_LIBRARIES` for CUDA since it pulls in a bunch of
  # dependencies that are not necessary and may not be installed.
  if (ARG_LANGUAGE STREQUAL "CUDA")
    target_link_libraries(${MOD_NAME} PRIVATE torch CUDA::cudart CUDA::cuda_driver ${ARG_LIBRARIES})
  else()
    target_link_libraries(${MOD_NAME} PRIVATE torch ${TORCH_LIBRARIES} ${ARG_LIBRARIES})
  endif()

  install(TARGETS ${MOD_NAME} LIBRARY DESTINATION ${ARG_DESTINATION} COMPONENT ${MOD_NAME})
endfunction()
```

**说明**：

1. `Python_add_library(... MODULE ...)`：Python 扩展模块用 `MODULE` 而不是 `SHARED`——它是被 `dlopen` 的，不会被别人 `-l` 链接，CMake 对两者的处理略有不同（`MODULE` 不生成 `.dylib`/import lib，只生成能加载的 `.so`）。`USE_SABI 3` 是 Python 稳定 ABI（[《与 Python 之间》](/cpp-pybind11-python-c-api-and-abi.html)讲过 vLLM 为什么用 `TORCH_LIBRARY` 而不是 pybind11——正是为了能用稳定 ABI，一个 `.so` 服务多个 Python 版本）。
2. `target_link_libraries(${MOD_NAME} PRIVATE torch ...)`：只链 `torch`，不链 `torch_python`——[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)「自定义扩展链接到哪一个」一节的结论。CUDA 分支特意不用 `TORCH_LIBRARIES`，因为它会把 cuDNN、NCCL 等一堆依赖拉进来。

`find_package` 本身不负责让 libtorch 出现在机器上；vLLM 用"问 Python"的手法，把"装在哪、版本对不对"交给了 pip 装好的那份 torch。

vLLM 的 `setup.py` 只是这些 CMake 的驱动器：它计算并发数、选 ccache/sccache、设置 `CMAKE_BUILD_TYPE`，然后调用 `cmake`。第三章看它。

## 三、构建速度：Ninja、ccache/sccache 与增量构建

### 1. 为什么 PyTorch 全量构建要一小时

PyTorch 的一次干净构建在几十核的机器上也要几十分钟到一小时以上，原因可以拆成四层：

1. **翻译单元数量**。`build_variables.bzl` 里列出的 `.cpp` 有几千个，加上 torchgen 生成的（[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)：`VariableType_0.cpp` 到 `VariableType_9.cpp`、`RegisterCPU.cpp`、`RegisterCUDA.cpp` 等等）。每个都是一次独立的编译器进程。

2. **每个翻译单元很大**。[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)讲过头文件是文本拼接：一个 `#include <ATen/ATen.h>` 展开后是几十万行。几千个翻译单元各自展开一遍同样的头文件，这是 C++ 编译模型固有的重复劳动——Java 的 `javac` 读一次 `.class` 就能复用，C++ 没有模块化的头文件（C++20 的 modules 在这些项目里还没有用起来）。

3. **模板实例化**。[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)讲过模板为每组参数生成一份代码。`AT_DISPATCH_ALL_TYPES` 之类的宏让一个 kernel 实例化十几次；`aten/src/ATen/native/cpu/*.cpp` 还要为 DEFAULT/AVX2/AVX512 三种 CPU 能力**各编一遍**（`cmake/Codegen.cmake` 里 `CPU_CAPABILITY_NAMES` 和 `CPU_CAPABILITY_FLAGS` 两个列表，同一个 `.cpp` 用不同的 `-mavx2 -mfma` / `-mavx512f ...` 选项编成多个 `.o`）。

4. **CUDA**。`nvcc` 对每个 `.cu` 要为 `TORCH_CUDA_ARCH_LIST` 里的每个架构各生成一份 SASS，再加 PTX；一个 `.cu` 的编译时间常常是 `.cpp` 的十倍。这是 `USE_CUDA=0` 能把构建时间砍掉一大半的原因。

### 2. Ninja：让并行度和依赖跟踪不成为瓶颈

CMake 默认生成 Makefile。`make` 的问题是递归调用、依赖检查慢、并行度要手工指定 `-j`。Ninja 是为"被生成器生成"而设计的构建工具：单一的 `build.ninja` 文件、启动时间毫秒级、自动用满所有核、no-op 构建（没有改动时重新运行）几乎瞬间完成。

PyTorch 的 `tools/setup_helpers/cmake.py` 在 PATH 上有 `ninja` 时自动使用它：

```python title="tools/setup_helpers/cmake.py：PATH 上有 ninja 就用"
# tools/setup_helpers/cmake.py
# Ninja
# Use ninja if it is on the PATH. Previous version of PyTorch required the
# ninja python package, but we no longer use it, so we do not have to import it
USE_NINJA = bool(not check_negative_env_flag("USE_NINJA") and shutil.which("ninja"))
if "CMAKE_GENERATOR" in os.environ:
    USE_NINJA = os.environ["CMAKE_GENERATOR"].lower() == "ninja"
```

并发数的决策在 `build()` 方法里：

```python title="CMake.build()：并发数的决策"
    def build(self, my_env: dict[str, str]) -> None:
        """Runs cmake to build binaries."""

        from .env import build_type

        build_args = [
            "--build",
            ".",
            "--target",
            "install",
            "--config",
            build_type.build_type_string,
        ]

        # Determine the parallelism according to the following
        # priorities:
        # 1) MAX_JOBS environment variable
        # 2) If using the Ninja build system, delegate decision to it.
        # 3) Otherwise, fall back to the number of processors.
        # ...
        max_jobs = os.getenv("MAX_JOBS")

        if max_jobs is not None or not USE_NINJA:
            # ...
            max_jobs = max_jobs or str(multiprocessing.cpu_count())

            # CMake 3.12 provides a '-j' option.
            build_args += ["-j", max_jobs]
        self.run(build_args, my_env)
```

`MAX_JOBS` 是每个 PyTorch 开发者都会用到的变量：默认 Ninja 用满所有核，但编 CUDA 时每个 `nvcc` 进程可能吃几 GB 内存，机器内存不够就会 OOM，此时需要 `MAX_JOBS=8` 之类手工限制。vLLM 的 `setup.py` 做了更细的处理——`compute_num_jobs` 用 `os.sched_getaffinity(0)` 取真正可用的核数，还根据 `NVCC_THREADS`（让单个 nvcc 内部多线程）相应减少并发数，并通过 `-DCMAKE_JOB_POOL_COMPILE`/`-DCMAKE_JOB_POOLS` 把并发限制传给 Ninja 的 job pool。

### 3. ccache / sccache：跨构建目录复用编译结果

Ninja 解决的是"改一个文件只重编受影响的文件"。但有些场景 Ninja 也帮不上：切换 git 分支再切回来（文件时间戳变了）、删掉 `build/` 重来、在两个 worktree 之间切换。ccache 解决这个问题：它在编译器前面拦一层，用预处理后的源码内容和编译选项算哈希，命中就直接给出上次的 `.o`。

PyTorch 顶层 `CMakeLists.txt` 默认开启：

```cmake title="顶层 CMakeLists.txt 默认开启 ccache"
cmake_dependent_option(
  USE_CCACHE "Attempt using CCache to wrap the compilation" ON "UNIX" OFF)
# ...
if(USE_CCACHE)
  find_program(CCACHE_PROGRAM ccache)
  if(CCACHE_PROGRAM)
    set(CMAKE_C_COMPILER_LAUNCHER
        "${CCACHE_PROGRAM}"
        CACHE STRING "C compiler launcher")
    set(CMAKE_CXX_COMPILER_LAUNCHER
        "${CCACHE_PROGRAM}"
        CACHE STRING "CXX compiler launcher")
    set(CMAKE_CUDA_COMPILER_LAUNCHER
        "${CCACHE_PROGRAM}"
        CACHE STRING "CUDA compiler launcher")
  else()
    message(
      STATUS
        "Could not find ccache. Consider installing ccache to speed up compilation."
    )
  endif()
endif()
```

`CMAKE_<LANG>_COMPILER_LAUNCHER` 是 CMake 的标准机制：编译命令从 `g++ -c foo.cpp` 变成 `ccache g++ -c foo.cpp`。注意它对 `CUDA` 也生效——`nvcc` 的结果同样可以缓存。sccache 是 Mozilla 的 ccache 替代品，区别是缓存可以放在 S3/GCS 等远程存储，CI 集群共享；PyTorch 的 CMake 只自动探测 ccache，CI 用 sccache 是靠 `.ci/` 脚本把包装过的编译器塞进 PATH；vLLM 的 `setup.py` 则自己探测，优先选 sccache，其次 ccache（前面已经看到，它直接传 `-DCMAKE_<LANG>_COMPILER_LAUNCHER=sccache`）。`cmake/Dependencies.cmake` 的 CUDA 分支里还有一处针对 sccache 的特殊处理：CUDA 编译默认用 response file 传参数，但 sccache 遇到 response file 会拒绝缓存，所以检测到 sccache 时 `CMAKE_CUDA_USE_RESPONSE_FILE_FOR_*` 被关掉了。

`CONTRIBUTING.md` 给了检验 ccache 生效的办法：做两次干净构建，第二次应该快得多；或者看 `build/CMakeCache.txt` 里 `CMAKE_CXX_COMPILER_LAUNCHER:STRING=/usr/bin/ccache`。

把 Ninja 和 ccache 放在一起看，每个翻译单元在一次构建里要过两道判断：

```mermaid
%% 图：一个翻译单元在一次构建里的两道判断：Ninja 决定要不要重编，ccache 决定要不要真的调用编译器
flowchart TB
    CHG["改了 .cpp 或头文件，或者切分支后时间戳变了"] --> NINJA{"Ninja：输入比 .o 新？"}
    NINJA -->|"否"| SKIP["不重编，.o 原样保留"]
    NINJA -->|"是"| HASH["<b>ccache</b><br/>对预处理后的源码内容 + 编译选项算哈希"]
    HASH --> HIT{"缓存命中？"}
    HIT -->|"是"| COPY["直接取出上次的 .o"]
    HIT -->|"否"| COMPILE["<b>调用真正的编译器</b><br/>结果存进缓存"]
    COPY --> LINK["重新链接用到这个 .o 的库"]
    COMPILE --> LINK
```

第一道判断里的"输入"是这个翻译单元的 `.cpp` 加上它 include 的全部头文件。Ninja 只看时间戳和依赖关系，所以切分支、删 `build/` 之后它会要求重编一大批文件；这些文件预处理后的内容其实没变，在 ccache 那一步命中。两道判断都拦不住的只有内容真的变了的翻译单元，以及最后的链接。

> [!NOTE] 与 Java 对照：构建缓存
> Gradle 的 build cache 是同一个思路：按输入哈希缓存任务输出，可以远程共享，而且是 Gradle 内建的。ccache / sccache 是套在编译器外面的独立程序，与 CMake、Ninja 分别安装和配置，靠 `CMAKE_<LANG>_COMPILER_LAUNCHER` 接进编译命令。

### 4. 增量构建怎么控制在分钟级

一小时是干净构建。日常开发的目标是：改一个 `.cpp` 后，几十秒到几分钟内能跑测试。从 PyTorch 自己的文档和源码里能提炼出六个手段。

**第一，用 develop 模式安装，不重复打包。** `setup.py` 开头的注释和末尾的提示都指向同一条命令：

```python title="setup.py 开头的 build_update_message"
# setup.py
build_update_message = """
It is no longer necessary to use the 'build' or 'rebuild' targets

To install:
  $ python -m pip install --no-build-isolation -v .
To develop locally:
  $ python -m pip install --no-build-isolation -v -e .
To force cmake to re-generate native build files (off by default):
  $ CMAKE_FRESH=1 python -m pip install --no-build-isolation -v -e .
""".strip()
```

`-e`（editable，即老的 `setup.py develop`——源码里还保留着把 `develop` 重定向到 `pip install -e` 的兼容逻辑）让 `import torch` 直接指向源码树里的 `torch/`，编出来的 `.so` 通过 `install` 目标拷到 `torch/lib/`。改 Python 文件不需要任何构建；改 C++ 文件重跑同一条命令，`tools/setup_helpers/cmake.py` 的 `generate()` 检测到 `build/CMakeCache.txt` 和 `build/build.ninja` 都在就跳过配置，直接 `ninja install`：

```python title="generate()：CMakeCache.txt 与 build.ninja 都在就跳过配置"
        if cmake_cache_file_available and (
            not USE_NINJA or os.path.exists(self._ninja_build_file)
        ):
            # Everything's in place. Do not rerun.
            return
```

**第二，`USE_*` 开关关掉用不到的部分。** `setup.py` 开头几百行注释是一份开关清单：`USE_CUDA=0`、`USE_DISTRIBUTED=0`、`USE_MKLDNN=0`、`USE_FBGEMM=0`、`USE_NNPACK=0`、`USE_XNNPACK=0`、`USE_FLASH_ATTENTION=0`、`USE_MEM_EFF_ATTENTION=0`、`BUILD_TEST=0`……这些环境变量由 `tools/setup_helpers/cmake.py` 的 `generate()` 转成同名的 CMake 变量——它遍历环境，凡是以 `BUILD_`、`USE_`、`CMAKE_` 开头的都原样作为 `-D` 传给 cmake（注释说得很直白："We currently pass over all environment variables that start with `BUILD_`, `USE_`, and `CMAKE_`"），其他少数几个（`UBSAN_FLAGS`、`BLAS`、`CUDNN_ROOT`……）列在同一函数的 `additional_options` 表里。`CONTRIBUTING.md` 给的开发配置是：

```bash title="CONTRIBUTING.md 给的开发配置命令"
DEBUG=1 USE_DISTRIBUTED=0 USE_MKLDNN=0 USE_CUDA=0 BUILD_TEST=0 \
    USE_FBGEMM=0 USE_NNPACK=0 USE_QNNPACK=0 USE_XNNPACK=0 \
    python -m pip install --no-build-isolation -v -e .
```

`BUILD_TEST=0` 关掉的是几百个 gtest 可执行文件的构建（第九章），只在改测试时才需要打开。这些开关**只在第一次配置时生效**——`CMakeCache.txt` 生成后就固化了，之后要改用 `ccmake build/` 或直接编辑 cache，或者 `CMAKE_FRESH=1` 重来。

**第三，只构建需要的目标。** `CONTRIBUTING.md`："Working on a test binary? Run `(cd build && ninja bin/test_binary_name)` to rebuild only that test binary (without rerunning cmake)"。绕开 `setup.py`，直接对 Ninja 说要什么。

**第四，选对构建类型。** `tools/setup_helpers/env.py` 把三个环境变量映射到 `CMAKE_BUILD_TYPE`：

```python title="tools/setup_helpers/env.py：DEBUG/REL_WITH_DEB_INFO 映射到 CMAKE_BUILD_TYPE"
# tools/setup_helpers/env.py
# hotpatch environment variable 'CMAKE_BUILD_TYPE'. 'CMAKE_BUILD_TYPE' always prevails over DEBUG or REL_WITH_DEB_INFO.
if "CMAKE_BUILD_TYPE" not in os.environ:
    if check_env_flag("DEBUG"):
        os.environ["CMAKE_BUILD_TYPE"] = "Debug"
    elif check_env_flag("REL_WITH_DEB_INFO"):
        os.environ["CMAKE_BUILD_TYPE"] = "RelWithDebInfo"
    else:
        os.environ["CMAKE_BUILD_TYPE"] = "Release"
```

`DEBUG=1` 编得快（`-O0` 不做优化）、能调试，但跑得慢；`REL_WITH_DEB_INFO=1` 有优化也有符号，跑得快，调试时变量可能看不到（第六章）。第四章详细比较。

**第五，只给几个文件加调试信息。** 一个常见困境：手头是 Release 构建，想调试某个函数，但不想花一小时重编 Debug 版。`setup.py` 注释里的 `USE_CUSTOM_DEBINFO="path/to/file1.cpp;path/to/file2.cpp"`——"build with debug info only for specified files"。顶层 `CMakeLists.txt` 的实现是给指定源文件单独加 `-g`：

```cmake title="USE_CUSTOM_DEBINFO：只给指定源文件加 -g"
# Parse custom debug info
if(DEFINED USE_CUSTOM_DEBINFO)
  string(REPLACE ";" " " SOURCE_FILES "${USE_CUSTOM_DEBINFO}")
  message(STATUS "Source files with custom debug infos: ${SOURCE_FILES}")

  string(REGEX REPLACE " +" ";" SOURCE_FILES_LIST "${SOURCE_FILES}")

  # Set the COMPILE_FLAGS property for each source file
  foreach(SOURCE_FILE ${SOURCE_FILES_LIST})
    # ...
      set(ALL_PT_TARGETS "torch_python;c10;torch_cpu;torch")
    # ...
    set_source_files_properties(
      ${SOURCE_FILE} DIRECTORY "caffe2/" TARGET_DIRECTORY ${ALL_PT_TARGETS}
      PROPERTIES COMPILE_FLAGS "-g")
  endforeach()

  # Link everything with debug info when any file is in debug mode
  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -g")
```

还有更轻的 `tools/build_with_debinfo.py`，`CONTRIBUTING.md` 的 "Rebuild few files with debug information" 一节演示了它：先在 lldb 里断到 `applySelect`，只看到汇编；跑 `./tools/build_with_debinfo.py torch/csrc/autograd/python_variable_indexing.cpp`（只重编一个 `.o` 加重新链接 `libtorch_python`，两步），再断进去就能看到源码行和参数值。第六章引用那段输出。

**第六，预编译头与更快的链接器。** `USE_PRECOMPILED_HEADERS=1` 让编译器把 `<ATen/ATen.h>` 的 AST 存成文件复用；`CMAKE_LINKER_TYPE=MOLD`（CMake 3.29+）换用 mold 或 lld 链接器——改一个文件时链接 `libtorch_cpu.so` 常常比编译那个文件更耗时，GNU ld 尤其慢。都在 `CONTRIBUTING.md` 的 "Make no-op build fast" 一节。

把这些合起来：一台 32 核机器上，`USE_CUDA=0 BUILD_TEST=0 USE_DISTRIBUTED=0` 加 ccache 的 CPU-only Debug 构建，干净构建二三十分钟，之后改一个 `.cpp` 到 `import torch` 能用，一般在一两分钟以内——瓶颈是链接。改一个被广泛 include 的头文件（比如 `c10/core/TensorImpl.h`）则回到十几分钟，因为[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)说过的原因：所有 include 它的翻译单元都要重编。这是 C++ 工程里"改头文件要三思"的真实成本。

| 改了什么 | Ninja 要求重编 | ccache | 代价 |
|---|---|---|---|
| 一个 `.cpp` 的实现 | 这一个翻译单元 | 未命中（内容变了） | 一两分钟以内，瓶颈是链接 |
| 被广泛 include 的头文件，如 `c10/core/TensorImpl.h` | 所有 include 它的翻译单元 | 未命中 | 十几分钟 |
| 头文件里只改注释（不改变行数） | 所有 include 它的翻译单元 | 命中：预处理后内容没变 | 预处理 + 取缓存 + 链接 |
| 切分支再切回来、删 `build/` 重来、换 worktree | 时间戳变了的全部文件 | 命中 | 第二次干净构建比第一次快得多 |
| `USE_*` 开关 | 不生效：`CMakeCache.txt` 已固化 | — | 用 `CMAKE_FRESH=1` 重新配置 |

Table: 几种改动各自触发的重编范围

表的前两列对应上图的第一道判断，第三列对应第二道。

> [!NOTE] 与 Java 对照：增量编译的粒度
> Gradle 和 IDE 的 Java 增量编译以类为粒度，Gradle 还按 ABI 判断：只改方法体、不改签名，下游模块不重编。C++ 的粒度是翻译单元，Ninja 的判断依据是文件时间戳：头文件里只改一行注释，所有 include 它的 `.cpp` 都要重新走一遍编译命令，靠 ccache 在预处理后发现内容没变才免掉真正的编译——这是 ccache 最有价值的场景之一。

## 四、编译选项：优化级别、调试信息、警告与目标架构

### 1. 优化级别与调试信息

编译器最重要的两组开关是优化级别和调试信息，它们是正交的：

| 选项 | 含义 | 编译速度 | 运行速度 | 可调试性 |
|---|---|---|---|---|
| `-O0` | 不优化，每个变量都在栈上，每条语句按顺序生成代码 | 最快 | 慢（比 `-O2` 慢 3–10 倍是常态） | 最好：变量、行号一一对应 |
| `-O1` | 基本优化，不做激进内联 | 快 | 中 | 尚可 |
| `-O2` | 大多数优化：内联、循环变换、向量化、寄存器分配、死代码消除 | 慢 | 快 | 差：变量被优化掉、函数被内联、语句重排 |
| `-O3` | 在 `-O2` 上更激进的内联和向量化，代码体积变大 | 更慢 | 快（不一定比 `-O2` 快） | 差 |
| `-Og` | 为调试优化：做不影响调试体验的优化 | 快 | 中 | 好 |
| `-g` | 生成 DWARF 调试信息（变量名、类型、行号表） | 稍慢，`.o` 变大数倍 | **无影响** | 前提条件 |

Table: 优化级别与调试信息选项

`-g` 不影响生成的机器码，只是附加一张"地址 ↔ 源码"的表；所以 `-O2 -g` 是完全合法的组合，这就是 CMake 的 `RelWithDebInfo`。它的问题不是"不能调试"，而是调试时看到的东西和源码对不上：一个局部变量整个生命周期都在寄存器里、中途被复用，调试器只能显示 `<optimized out>`；一个小函数被内联进调用者，栈回溯里没有它自己的帧（DWARF 能记录内联信息，好的调试器会显示 `[inlined]`，但你不能在它的"帧"里 `finish`）。第六章用 mini-c10 实际演示。

优化级别和调试信息都在编译时定死：**必须在"跑得快"和"看得清"之间选一个，编完就改不了**。所以调试 C++ 要另备一份 Debug 构建，否则就是读汇编。

> [!NOTE] 与 Java 对照：优化级别与调试可见性
> Java 没有 `-O` 级别要选：`javac` 产出的字节码基本不做优化，优化由 JIT 在运行时完成。调试器在断点处看到的仍是字节码层面的帧和局部变量——HotSpot 会把已被 JIT 编译的方法去优化（deoptimization）回解释执行，只要 class 文件带局部变量表（`javac -g`，Maven / Gradle 默认带）就能按名字看到变量。C++ 的优化发生在编译期，被优化掉的变量在二进制里已经不存在，调试器无从恢复。

CMake 的四种构建类型对应的默认选项（GCC/Clang）：

| `CMAKE_BUILD_TYPE` | `CMAKE_CXX_FLAGS_<TYPE>` 默认值 | 用途 |
|---|---|---|
| `Debug` | `-g` | 开发、调试 |
| `Release` | `-O3 -DNDEBUG` | 发布 |
| `RelWithDebInfo` | `-O2 -g -DNDEBUG` | 有符号的发布版；性能分析、线上 core dump 分析 |
| `MinSizeRel` | `-Os -DNDEBUG` | 嵌入式 |

Table: CMake 四种构建类型的默认选项

`-DNDEBUG` 是 C 标准的约定：定义了它，`assert()` 变成空。PyTorch 用它控制 `TORCH_INTERNAL_ASSERT_DEBUG_ONLY`——`c10/util/Exception.h` 里这个宏在 `#ifdef NDEBUG` 分支下"generates no code"，否则等于 `TORCH_INTERNAL_ASSERT`。注释说明了用途："appropriate to use in situations where you want to add an assert to a hotpath, but it is too expensive to run this assert on production builds"。[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)里 mini-c10 的 `build_flavor()` 用的也是 `NDEBUG`。

### 2. PyTorch 实际的编译选项

PyTorch 的选项分三层：顶层 `CMakeLists.txt` 里追加到全局 `CMAKE_CXX_FLAGS` 的、`torch_compile_options()` 函数按目标加的、各子目录自己加的。

顶层（非 MSVC 分支，删节）：

```cmake title="顶层 CMakeLists.txt 追加到 CMAKE_CXX_FLAGS 的选项（删节）"
# CMakeLists.txt
if(NOT MSVC)
  string(APPEND CMAKE_CXX_FLAGS " -O2 -fPIC")

  # This prevents use of `c10::optional`, `c10::nullopt` etc within the codebase
  string(APPEND CMAKE_CXX_FLAGS " -DC10_NODEPRECATED")
  # ...
  string(APPEND CMAKE_CXX_FLAGS " -Wall")
  string(APPEND CMAKE_CXX_FLAGS " -Wextra")
  append_cxx_flag_if_supported("-Werror=return-type" CMAKE_CXX_FLAGS)
  append_cxx_flag_if_supported("-Werror=non-virtual-dtor" CMAKE_CXX_FLAGS)
  append_cxx_flag_if_supported("-Werror=braced-scalar-init" CMAKE_CXX_FLAGS)
  append_cxx_flag_if_supported("-Werror=range-loop-construct" CMAKE_CXX_FLAGS)
  append_cxx_flag_if_supported("-Werror=bool-operation" CMAKE_CXX_FLAGS)
  append_cxx_flag_if_supported("-Wnarrowing" CMAKE_CXX_FLAGS)
  append_cxx_flag_if_supported("-Wno-missing-field-initializers"
                               CMAKE_CXX_FLAGS)
  append_cxx_flag_if_supported("-Wno-unknown-pragmas" CMAKE_CXX_FLAGS)
  append_cxx_flag_if_supported("-Wno-unused-parameter" CMAKE_CXX_FLAGS)
  # ...
  append_cxx_flag_if_supported("-Wsuggest-override" CMAKE_CXX_FLAGS)
  append_cxx_flag_if_supported("-Wnewline-eof" CMAKE_CXX_FLAGS)
  append_cxx_flag_if_supported("-Winconsistent-missing-override"
                               CMAKE_CXX_FLAGS)
  append_cxx_flag_if_supported("-Winconsistent-missing-destructor-override"
                               CMAKE_CXX_FLAGS)
  # ...
  if(WERROR)
    append_cxx_flag_if_supported("-Werror" CMAKE_CXX_FLAGS)
    if(NOT COMPILER_SUPPORT_WERROR)
      set(WERROR FALSE)
    endif()
  endif()
  append_cxx_flag_if_supported("-Wno-maybe-uninitialized" CMAKE_CXX_FLAGS)
  append_cxx_flag_if_supported("-fstandalone-debug" CMAKE_CXX_FLAGS_DEBUG)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU")
    # ...
    string(APPEND CMAKE_CXX_FLAGS_DEBUG " -fno-omit-frame-pointer -Og")
    string(APPEND CMAKE_LINKER_FLAGS_DEBUG " -fno-omit-frame-pointer -Og")
  else()
    string(APPEND CMAKE_CXX_FLAGS_DEBUG " -fno-omit-frame-pointer -O0")
    string(APPEND CMAKE_LINKER_FLAGS_DEBUG " -fno-omit-frame-pointer -O0")
  endif()
  append_cxx_flag_if_supported("-fno-math-errno" CMAKE_CXX_FLAGS)
  append_cxx_flag_if_supported("-fno-trapping-math" CMAKE_CXX_FLAGS)
  append_cxx_flag_if_supported("-Werror=format" CMAKE_CXX_FLAGS)
  if(CMAKE_COMPILER_IS_GNUCXX AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 13)
    append_cxx_flag_if_supported("-Wno-dangling-reference" CMAKE_CXX_FLAGS)
    append_cxx_flag_if_supported("-Wno-error=dangling-reference" CMAKE_CXX_FLAGS)
  endif()
```

**说明**：

- **`-O2 -fPIC` 写进全局 `CMAKE_CXX_FLAGS`**：`-fPIC`（位置无关代码）是动态库的硬要求。`-O2` 放在全局 flags 里，而 CMake 把 `CMAKE_CXX_FLAGS` 排在 `CMAKE_CXX_FLAGS_<TYPE>` 前面，所以 Release 构建的命令行是 `... -O2 ... -O3 -DNDEBUG`，后出现的 `-O3` 胜出；Debug 构建是 `... -O2 ... -g -fno-omit-frame-pointer -O0`，`-O0` 胜出。`cmake/Dependencies.cmake` 末尾还对 `NDEBUG` 做了一次显式的加/删，保证 Release 有、其他没有。
- **`-Wall -Wextra` 加一组 `-Werror=<specific>`**：不是全局 `-Werror`，而是把少数几类**几乎一定是 bug** 的警告升级为错误——函数没有返回值（`return-type`）、有虚函数但析构不虚（`non-virtual-dtor`，[《多态（上）》](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html)讲过后果）、printf 格式串与参数不匹配（`format`）。其他警告保留为警告。
- **`-Wno-*` 关掉一批噪音**：`unused-parameter`（接口实现里未用的参数太常见）、`missing-field-initializers`、`unknown-pragmas`（`#pragma omp` 在没有 OpenMP 时会警告）、`maybe-uninitialized`（GCC 的这个警告误报多）。
- **`WERROR` 是一个 option，默认 OFF**（`option(WERROR "Build with -Werror supported by the compiler" OFF)`），CI 打开。原因是编译器版本不同警告集合不同：在 gcc 11 上干净的代码，gcc 13 可能多出几个新警告，如果默认 `-Werror`，用户用新编译器从源码构建就会失败。这就是核心问题里"不会在别的编译器上炸"的一个方面——**警告是编译器相关的，`-Werror` 让编译器升级变成构建失败**。
- **`-fno-omit-frame-pointer`**：Debug 构建必开，和 `-O0`（aarch64 GCC 上是 `-Og`，注释说是为了绕开一个编译器内部错误）一起追加到 `CMAKE_CXX_FLAGS_DEBUG`。第七章讲它和 backtrace 的关系。
- **`-Wno-dangling-reference`（GCC ≥ 13）**：这是"警告是编译器相关的"的一个具体例子——GCC 13 新增的 `-Wdangling-reference` 对 PyTorch 里大量返回 `const T&` 的访问器误报，只能按编译器版本条件性地关掉。

按目标加的部分在 `cmake/public/utils.cmake` 的 `torch_compile_options()`（删节）：

```cmake title="torch_compile_options()：按目标加的编译选项（删节）"
function(torch_compile_options libname)
  set_property(TARGET ${libname} PROPERTY CXX_STANDARD 17)
  # ...
  else()
    set(private_compile_options
      -Wall
      -Wextra
      -Wdeprecated
      -Wunused
      -Wno-unused-parameter
      -Wno-missing-field-initializers
      -Wno-array-bounds
      -Wno-unknown-pragmas
      -Wno-strict-overflow
      -Wno-strict-aliasing
      )
    # ...
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      list(APPEND private_compile_options -Wextra-semi -Wmove)
    else()
      list(APPEND private_compile_options
        # Considered to be flaky.  See the discussion at
        # https://github.com/pytorch/pytorch/pull/9608
        -Wno-maybe-uninitialized)
    endif()

    if(WERROR)
      list(APPEND private_compile_options
        -Werror
        -Werror=ignored-attributes
        -Werror=inconsistent-missing-override
        -Werror=inconsistent-missing-destructor-override
        -Werror=pedantic
        -Werror=unused
        -Wno-error=unused-parameter
      )
      # ...
    endif()
  endif()

  target_compile_options(${libname} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:${private_compile_options}>)
  # ...
  if(NOT WIN32 AND NOT USE_ASAN)
    # Enable hidden visibility by default to make it easier to debug issues with
    # TORCH_API annotations. Hidden visibility with selective default visibility
    # behaves close enough to Windows' dllimport/dllexport.
    #
    # Unfortunately, hidden visibility messes up some ubsan warnings because
    # templated classes crossing library boundary get duplicated (but identical)
    # definitions. It's easier to just disable it.
    target_compile_options(${libname} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>: -fvisibility=hidden>)
  endif()
```

**说明**：

- **`PRIVATE`**：这些是"PyTorch 自己怎么编"，不传给下游。扩展作者不会因为链接 `torch` 而被迫接受 `-Werror`。
- **`-fvisibility=hidden` 且 `NOT USE_ASAN`**：[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)讲过这个选项让所有没标 `C10_API`/`TORCH_API` 的符号不导出。注释给了两个理由：一是模拟 Windows 的 dllexport 语义，让 Linux 上就能发现漏标 `TORCH_API` 的问题；二是 UBSan 下要关掉——跨库的模板实例会各有一份定义，隐藏可见性让它们无法合并，UBSan 的 vptr 检查会认为是不同类型（开头 `test.sh` 那段注释说的正是同一件事）。

`c10/CMakeLists.txt` 在 `WERROR` 下还追加 `-Werror=sign-compare` 和 `-Werror=shadow`——c10 是最底层、最被广泛 include 的库，对它要求更严。

> [!NOTE] 与 Java 对照：警告的分量
> 多数 Java 项目把 `javac` 的警告当提示，换一个 JDK 版本多出几条警告通常不影响构建。C++ 项目普遍开 `-Wall -Wextra`，CI 再加 `-Werror`：警告就是构建失败，而警告集随编译器版本变化，换一个编译器版本可能让原本干净的代码编不过。

### 3. `-march`：目标 CPU 架构

`-march=native` 让编译器使用当前机器支持的全部指令集（AVX2、AVX-512 等）。对自己用的程序这是免费的性能，但对要分发的二进制是灾难：在支持 AVX-512 的机器上编出的 wheel 在只有 AVX2 的机器上会以 `Illegal instruction` 崩溃。

PyTorch 的解决方案是**运行时分派**（[《并发、内存模型、TLS 与守卫》](/cpp-concurrency-memory-model-tls-and-guards.html)的「为什么用 `inline namespace CPU_CAPABILITY`」一节讲过它的命名空间机制）：kernel 文件编多份，各自用不同的 `-m*` 选项，运行时检测 CPU 再选。`cmake/Codegen.cmake` 的实现（删节）：

```cmake title="cmake/Codegen.cmake：kernel 文件按 CPU_CAPABILITY 编多份"
  # Handle source files that need to be compiled multiple times for
  # different vectorization options
  file(GLOB cpu_kernel_cpp_in "${PROJECT_SOURCE_DIR}/aten/src/ATen/native/cpu/*.cpp" "${PROJECT_SOURCE_DIR}/aten/src/ATen/native/quantized/cpu/kernels/*.cpp")

  list(APPEND CPU_CAPABILITY_NAMES "DEFAULT")
  list(APPEND CPU_CAPABILITY_FLAGS "${OPT_FLAG}")

  if(CXX_AVX512_FOUND)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DHAVE_AVX512_CPU_DEFINITION")
    # ...
    list(APPEND CPU_CAPABILITY_NAMES "AVX512")
    # ...
      list(APPEND CPU_CAPABILITY_FLAGS "${OPT_FLAG} -mavx512f -mavx512bw -mavx512vl -mavx512dq -mfma")
    # ...
  endif(CXX_AVX512_FOUND)

  if(CXX_AVX2_FOUND)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DHAVE_AVX2_CPU_DEFINITION")
    # ...
    list(APPEND CPU_CAPABILITY_NAMES "AVX2")
    # ...
        list(APPEND CPU_CAPABILITY_FLAGS "${OPT_FLAG} -mavx2 -mfma -mf16c ${CPU_NO_AVX256_SPLIT_FLAGS}")
    # ...
  endif(CXX_AVX2_FOUND)
```

`-march=native` 只在 `USE_NATIVE_ARCH=ON`（默认 OFF，顶层 `option(USE_NATIVE_ARCH "Use -march=native" OFF)`）时才启用。CUDA 侧的对应物是 `TORCH_CUDA_ARCH_LIST`——为哪些 GPU 架构生成代码，同样是"编多份、运行时选"。

> [!NOTE] 与 Java 对照：目标 CPU 由谁决定
> JVM 的字节码与 CPU 无关，JIT 在运行时按当前机器支持的指令集生成机器码，所以 Java 里没有 `-march` 这个决定。C++ 的机器码在编译时就定了，要同时照顾新旧 CPU，只能像 PyTorch 这样把同一份 kernel 编多份、运行时检测后分派。

## 五、`compile_commands.json` 与 clangd

### 1. IDE 为什么读不懂 C++ 项目

IDE 打开 PyTorch 的源码树，什么都不知道：`#include <c10/core/Device.h>` 的 `c10/` 在哪个目录？`C10_API` 展开成什么（取决于 `-DC10_BUILD_MAIN_LIB` 有没有定义）？`#ifdef USE_CUDA` 走哪个分支？这些信息只在编译命令行里——每个 `.cpp` 的 `-I`、`-D`、`-std=` 都可能不同。

`compile_commands.json` 就是把这些命令行导出来的标准格式（Clang 定义的 "JSON Compilation Database"）。CMake 原生支持：`set(CMAKE_EXPORT_COMPILE_COMMANDS ON)` 或命令行 `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`，配置后 `build/compile_commands.json` 就有了。PyTorch 顶层 `CMakeLists.txt` 和 `c10/CMakeLists.txt` 都写了这一行。文件内容是一个数组，每个元素对应一个翻译单元：

```json title="compile_commands.json 的一个条目"
[
  {
    "directory": "/path/to/pytorch/build",
    "command": "/usr/bin/ccache /usr/bin/c++ -DC10_BUILD_MAIN_LIB -DC10_NODEPRECATED -DFMT_HEADER_ONLY=1 ... -I/path/to/pytorch/build/aten/src -I/path/to/pytorch/aten/src -I/path/to/pytorch/build -I/path/to/pytorch ... -O2 -fPIC -Wall -Wextra ... -fvisibility=hidden -std=gnu++17 -o c10/CMakeFiles/c10.dir/core/TensorImpl.cpp.o -c /path/to/pytorch/c10/core/TensorImpl.cpp",
    "file": "/path/to/pytorch/c10/core/TensorImpl.cpp",
    "output": "c10/CMakeFiles/c10.dir/core/TensorImpl.cpp.o"
  },
  ...
]
```

（上面是格式示意，具体路径和选项以各自构建目录里生成的文件为准；关键是每个文件带着完整的 `-D`/`-I`/`-std`。）

> [!NOTE] 与 Java 对照：classpath 与编译数据库
> Java IDE 读 `pom.xml` / `build.gradle` 就得到整个模块的 classpath，同一模块的源文件共用一套编译参数，跳转和补全随即准确。C++ 里每个 `.cpp` 的 `-I`、`-D`、`-std` 可以各不相同，宏定义还会改变代码走哪个分支，IDE 必须拿到逐文件的编译命令；这份数据不写在 `CMakeLists.txt` 里，是 CMake 配置时导出的副产品。

### 2. clangd

clangd 是 LLVM 的语言服务器（LSP）。VS Code、Neovim、Emacs、CLion 都能作为它的客户端。它在项目根目录（或上级）找 `compile_commands.json`，按里面的命令行对当前打开的文件做完整的语法和语义分析，于是：

- 跳转到定义能穿过宏和模板：点 `TORCH_CHECK`，跳到 `c10/util/Exception.h` 里的定义；点 `at::add`，跳到 build 目录里生成的 `ATen/ops/add.h`（[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)讲过它是 torchgen 生成的）；
- 悬停显示推导出的类型：`auto out = at::empty_like(x_c)` 上悬停显示 `at::Tensor`；`AT_DISPATCH` lambda 里的 `scalar_t` 显示当前实例化的类型（[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)的问题）；
- 实时显示编译错误和 clang-tidy 警告（clangd 内置了 clang-tidy，读同一个 `.clang-tidy` 文件，第十章）；
- 补全知道哪些成员函数是 `const`、哪些参数是 `const Tensor&`。

PyTorch 的 `CONTRIBUTING.md` 有一节 "Code completion and IDE support" 专门说这件事，并提醒 `torch/csrc` 下的文件需要用 Ninja 生成器才能进 `compile_commands.json`（Makefile 生成器对某些目标导出不全）。

实际操作只有三步：

1. 确保 `build/compile_commands.json` 存在。
2. 在仓库根 `ln -s build/compile_commands.json .`（clangd 默认在源文件所在目录向上找）。
3. 编辑器装 clangd 插件。

这样一个百万行的 C++ 项目就"被 IDE 理解"了。第一次打开某个文件时 clangd 要把它预处理、解析一遍（`ATen.h` 展开后几十万行，要几秒到十几秒），之后靠索引。

clangd 有两个常见坑：

1. **头文件没有对应的编译命令**——`.h` 不是翻译单元，clangd 会猜一个 include 它的 `.cpp` 的命令来用，有时猜错（表现为一堆假的 "file not found"）。
2. **生成的头文件**——`ATen/ops/*.h`、`ATen/core/TensorBody.h` 只在 build 目录里，没构建过就没有，clangd 也就找不到。

### 3. 与 lint 的关系

`compile_commands.json` 不只是给 IDE 用。clang-tidy 需要它才能分析代码（第十章，`.lintrunner.toml` 里 clang-tidy 的命令带 `--build_dir=./build`，就是去那里找编译数据库）；include-what-you-use、clang 的静态分析器、各种代码索引工具（Sourcegraph、Kythe）都以它为输入。它是 C++ 生态里"让工具理解项目"的通用接口。

## 六、gdb / lldb：从 Python 进程断到 C++ kernel

### 1. 两个调试器，一套概念

Linux 上是 gdb，macOS 上是 lldb（Xcode 自带）；Linux 上也能用 lldb。命令不同但概念相同：

| 概念 | gdb | lldb |
|---|---|---|
| 启动并运行 | `gdb --args python script.py` → `run` | `lldb -- python script.py` → `process launch`（或 `run`） |
| attach 到已有进程 | `gdb -p <pid>` | `lldb -p <pid>` |
| 按函数名断点 | `break at::native::add` / `b at::native::add` | `breakpoint set --name at::native::add` / `b at::native::add` |
| 按文件行号断点 | `break BinaryOps.cpp:123` | `breakpoint set --file BinaryOps.cpp --line 123` |
| 条件断点 | `break foo if x > 3` | `breakpoint set --name foo --condition 'x > 3'` |
| 回溯 | `bt` | `bt` |
| 切换帧 | `frame 3` / `up` / `down` | `frame select 3` / `up` / `down` |
| 看局部变量 | `info locals` | `frame variable` |
| 求值 | `print expr` / `p expr` | `print expr` / `p expr`（`expression` 的别名） |
| 单步 | `next` / `step` / `finish` | `next` / `step` / `finish` |
| 加载 Python 脚本 | `source file.py` | `command script import file.py` |

Table: gdb 与 lldb 命令对照

VS Code 等 IDE 的 C++ 调试是这些命令的图形前端，后台跑的就是 gdb 或 lldb。它们依赖编译器写进二进制的 DWARF 调试信息：没有 `-g` 就只剩符号名，`-O2` 之后信息不完整。另外，调试 PyTorch 时 Python 解释器本身通常没有调试信息，你看到的 Python 帧只是 `_PyEval_EvalFrameDefault` 之类的 C 函数，要看 Python 调用栈需要额外工具（CPython 自带的 `python-gdb.py` 或 `py-bt` 命令），本文不展开。

> [!NOTE] 与 Java 对照：调试信息从哪里来
> Java 的 IDE 调试器通过 JDWP 连到 JVM，帧、变量、类型都由 JVM 在运行时提供。gdb / lldb 直接读进程的内存和寄存器，靠二进制里的 DWARF 把地址翻译回源码行和变量；二进制里没有的信息它拿不到，而且同一个进程里混着 Python 解释器的 C 帧和 libtorch 的 C++ 帧。

### 2. 从 Python 进程进入 C++

三种进入方式：

**方式一：用调试器启动 Python。** 最简单，适合可复现的问题：

```bash title="方式一：gdb --args 启动 Python 并设 pending 断点"
gdb --args python -c "import torch; x = torch.rand(5); print(x[3])"
(gdb) break at::indexing::impl::applySelect
Function "at::indexing::impl::applySelect" not defined.
Make breakpoint pending on future shared library load? (y or [n]) y
(gdb) run
```

断点在 `libtorch_python.so` 加载前就设了，gdb 问"要不要挂起等库加载"——回答 y。这是[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)讲的动态加载在调试器里的体现：`import torch` 之前，进程里根本没有 `at::` 的任何符号。

`CONTRIBUTING.md` 用 lldb 演示了完全相同的流程，其中 `-o` 让 lldb 启动时依次执行命令：

```text title="CONTRIBUTING.md 的 lldb 会话：-o 依次执行命令"
% lldb -o "b applySelect" -o "process launch" -- python3 -c "import torch;print(torch.rand(5)[3])"
(lldb) target create "python"
Current executable set to '/usr/bin/python3' (arm64).
(lldb) settings set -- target.run-args  "-c" "import torch;print(torch.rand(5)[3])"
(lldb) b applySelect
Breakpoint 1: no locations (pending).
WARNING:  Unable to resolve breakpoint to any actual locations.
(lldb) process launch
2 locations added to breakpoint 1
Process 87729 stopped
* thread #1, queue = 'com.apple.main-thread', stop reason = breakpoint 1.1
    frame #0: 0x00000001023d55a8 libtorch_python.dylib`at::indexing::impl::applySelect(at::Tensor const&, long long, c10::SymInt, long long, c10::Device const&, std::__1::optional<c10::ArrayRef<c10::SymInt>> const&)
libtorch_python.dylib`at::indexing::impl::applySelect:
->  0x1023d55a8 <+0>:  sub    sp, sp, #0xd0
    0x1023d55ac <+4>:  stp    x24, x23, [sp, #0x90]
```

这是 Release 构建：断点命中了，但只有汇编。同一份文档接着用 `tools/build_with_debinfo.py` 只重编 `python_variable_indexing.cpp`（3.4 节）之后：

```text title="重编 python_variable_indexing.cpp 带 -g 后的断点现场"
    frame #0: 0x00000001024e2628 libtorch_python.dylib`at::indexing::impl::applySelect(self=0x00000001004ee8a8, dim=0, index=(data_ = 3), real_dim=0, (null)=0x000000016fdfe535, self_sizes= Has Value=true ) at TensorIndexing.h:239:7
   236         const at::Device& /*self_device*/,
   237         const std::optional<SymIntArrayRef>& self_sizes) {
   238       // See NOTE [nested tensor size for indexing]
-> 239       if (self_sizes.has_value()) {
   240         auto maybe_index = index.maybe_as_int();
```

参数名、参数值（`index=(data_ = 3)`——正是 Python 里的 `[3]`）、源码行全都有了。两次输出之间唯一的差别是那个 `.o` 有没有 `-g`。

**方式二：attach 到运行中的进程。** 适合服务进程（vLLM 的 engine 进程）或已经卡住的进程：

```bash title="方式二：gdb -p attach 到运行中的进程"
# 在 Python 里打印 pid 然后等待
python -c "import os, torch; print(os.getpid()); input('attach me, then press enter')"
# 另一个终端
gdb -p <pid>
(gdb) break at::native::add_out     # 库已加载，符号直接可见
(gdb) continue
```

Linux 上 attach 可能被 `ptrace_scope` 拦住（`/proc/sys/kernel/yama/ptrace_scope` 为 1 时只能 attach 子进程），需要 `sudo` 或改设置；macOS 上第一次会弹出授权对话框。容器里需要 `--cap-add=SYS_PTRACE`。

**方式三：等它崩。** `gdb --args python test.py` 然后 `run`，段错误发生时 gdb 自动停在出错指令，`bt` 看栈。或者让进程生成 core dump 事后分析（第七章）。

### 3. 在 kernel launch 前打断点

CPU kernel 的断点位置有三个层次，从 Python 到最底层：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：CPU kernel 的断点层次：从 Python 入口经 Dispatcher、autograd、后端 wrapper 到 DispatchStub 的 kernel
flowchart TD
    A["Python: torch.add(x, y)"] --> B["<b>THPVariable_add（参数解析）</b><br/>torch/csrc/autograd/generated/python_torch_functions_*.cpp"]
    B --> C["<b>at::add → Dispatcher::call</b><br/>aten/src/ATen/core/dispatch/Dispatcher.h"]
    C --> D["autograd 层：VariableType_*.cpp 里的 add_Tensor"]
    D --> E["后端注册函数：RegisterCPU.cpp 里的 wrapper"]
    E --> F["at::native 实现：aten/src/ATen/native/BinaryOps.cpp add_out"]
    F --> G["<b>DispatchStub → kernel</b><br/>• aten/src/ATen/native/cpu/BinaryOpsKernel.cpp<br/>• add_kernel（AVX2 / AVX512 / DEFAULT 三份）"]
```

在哪一层断取决于想看什么：

- 想看"Python 传进来的参数是什么"，断 `THPVariable_add`（[《与 Python 之间》](/cpp-pybind11-python-c-api-and-abi.html)的 `THPVariable_*` 系列）；
- 想看"分发到了哪个 key"，断 `c10::Dispatcher::call` 的模板实例——名字很长，用 `rbreak`（gdb 正则断点）或 `breakpoint set -r 'Dispatcher.*call.*add'`；更实用的是编译时带 `-DHAS_TORCH_SHOW_DISPATCH_TRACE`（`setup.py` 注释提到的 `CFLAGS`），运行时 `TORCH_SHOW_DISPATCH_TRACE=1` 打印每一次分发；
- 想看"kernel 拿到的是什么数据"，断 `at::native::add_out` 或更底层的 kernel。注意 kernel 有三份（`CPU_CAPABILITY` 三个命名空间），函数名是 `at::native::AVX2::add_kernel` 之类，按 `-r` 正则断能一次全命中。

CUDA kernel 的"launch 前"是 host 侧最后一个 C++ 函数——kernel 名后面的 `<<<grid, block>>>` 语法展开成 `cudaLaunchKernel`。在 `cudaLaunchKernel` 上断点能拦住所有 kernel 启动，然后 `bt` 看是谁启动的；要进 kernel 内部就得用 `cuda-gdb`，`CONTRIBUTING.md` 的 "CUDA development tips" 一节提到它，本系列不展开。

### 4. 看 `at::Tensor` 的内容：`pytorch-gdb.py`

在 gdb 里断到一个拿着 `const at::Tensor& self` 的函数，`p self` 看到的是：

```text title="gdb 里 p self 只看到 impl_.target_"
(gdb) p self
$1 = (const at::Tensor &) @0x7ffb118a9c88: {impl_ = {target_ = 0x55629b5cd330}}
```

[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)讲过原因——`Tensor` 是句柄，唯一的成员是 `intrusive_ptr<TensorImpl>`；数据在 `TensorImpl` → `StorageImpl` → `DataPtr` 三层之外。要手工看，得 `p *self.impl_.target_`，再 `p *(float*)self.impl_.target_->storage_.storage_impl_.target_->data_ptr_.ptr_.data_`，还要自己算 stride。PyTorch 的解决方案是 `tools/gdb/pytorch-gdb.py`：一个 gdb Python 扩展，添加三条命令。`CONTRIBUTING.md` 的示例：

```text title="CONTRIBUTING.md 示例：torch-tensor-repr 打印 Tensor 内容"
(gdb) # the default repr of 'this' is not very useful
(gdb) p this
$1 = (const at::Tensor * const) 0x7ffb118a9c88
(gdb) p *this
$2 = {impl_ = {target_ = 0x55629b5cd330}}
(gdb) torch-tensor-repr *this
Python-level repr of *this:
tensor([1., 2., 3., 4.], dtype=torch.float64)
```

实现原理在第十二章逐段读。简单说，脚本不自己解析内存布局，而是在被调试进程里**调用一个 C++ 函数** `torch::gdb::tensor_repr(tensor)`（`torch/csrc/utils.cpp`），那个函数把 Tensor 包成 Python 对象、调 Python 的 `repr()`、把结果字符串拷到 `malloc` 的缓冲区返回。所以你看到的就是 Python 里 `print(t)` 会打印的东西——包括 dtype、device、requires_grad。

| 命令 | 参数类型 | 背后的 C++ 函数 |
|---|---|---|
| `torch-tensor-repr EXP` | `at::Tensor` | `torch::gdb::tensor_repr` |
| `torch-int-array-ref-repr EXP` | `c10::IntArrayRef`（[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)的 `ArrayRef`，只有一个指针和长度，gdb 默认不展开） | `torch::gdb::int_array_ref_string` |
| `torch-dispatch-keyset-repr EXP` | `c10::DispatchKeySet`（一个 64 位位集，直接看是个数字） | `torch::gdb::dispatch_keyset_string` |

Table: pytorch-gdb.py 的命令与背后的 C++ 函数

加载方式：仓库根目录有 `.gdbinit`，内容是 `source tools/gdb/pytorch-gdb.py`；gdb 出于安全默认不自动加载项目目录下的 `.gdbinit`，需要在 `~/.gdbinit` 里加 `add-auto-load-safe-path /path/to/pytorch/.gdbinit`，或者在会话里手工 `source`。lldb 版本是 `tools/lldb/pytorch_lldb.py`，做的是同一件事，但用的是 lldb 的"类型摘要"机制（`Tensor_summary`、`IntArrayRef_summary`、`DispatchKeyset_summary`）——注册之后直接 `p self` 就显示 repr，不需要单独的命令。

一个前提：这些函数在被调试进程里执行 Python 代码，所以进程必须是活的（不能用于 core dump），而且 `libtorch_python.so` 必须已加载。

### 5. `-O2` 下变量为什么消失：mini-c10 实测

4.1 节说 `-O2 -g` 能调试但看不清。用 mini-c10 的 `add_cpu` kernel（第十三章的代码）实际对比。下面的输出来自 macOS（arm64，Apple clang 21）上的 clang++、nm 与 lldb，**只用不需要运行进程的静态命令**——它们对回答"调试信息里有什么"已经足够。

先用 Debug 选项编译，看符号表：

```bash title="Debug 选项编译并用 nm 看 add_cpu 与两个 lambda 符号"
$ clang++ -std=c++17 -g -O0 -fno-omit-frame-pointer -I. minic10/ops/add.cpp minic10/ops/mul.cpp main.cpp -o demo_dbg
$ nm -C demo_dbg | grep -E "add_cpu|minic10::add\("
000000010000190c t minic10::(anonymous namespace)::add_cpu(minic10::Tensor const&, minic10::Tensor const&)
00000001000006c0 T minic10::add(minic10::Tensor const&, minic10::Tensor const&)
0000000100005534 t minic10::(anonymous namespace)::add_cpu(minic10::Tensor const&, minic10::Tensor const&)::$_0::operator()() const
0000000100009ef4 t minic10::(anonymous namespace)::add_cpu(minic10::Tensor const&, minic10::Tensor const&)::$_0::operator()() const::'lambda0'()::operator()() const
0000000100009e3c t minic10::(anonymous namespace)::add_cpu(minic10::Tensor const&, minic10::Tensor const&)::$_0::operator()() const::'lambda'()::operator()() const
```

`-O0` 下 `MINI_DISPATCH_FLOATING_TYPES` 展开出的外层 lambda（`$_0`）和两个 dtype 分支的内层 lambda（`'lambda'`、`'lambda0'`——按宏里 case 的顺序分别是 `double` 和 `float` 的实例化，[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)的"lambda 被编译了几次"在这里有了答案：两次）都是独立的函数，各有自己的栈帧。lldb 的断点能精确落到源码行：

```text title="lldb 断点精确落到 add_cpu 的源码行"
$ lldb --batch -o 'breakpoint set --name add_cpu' ./demo_dbg
(lldb) breakpoint set --name add_cpu
Breakpoint 1: where = demo_dbg`minic10::(anonymous namespace)::add_cpu(minic10::Tensor const&, minic10::Tensor const&) + 32 at add.cpp:11:3, address = 0x000000010000192c
```

再用 `-O2 -g` 编译：

```bash title="-O2 -g 编译后的符号表：lambda 全部消失"
$ clang++ -std=c++17 -g -O2 -I. minic10/ops/add.cpp minic10/ops/mul.cpp main.cpp -o demo_o2
$ nm -C demo_o2 | grep -E "add_cpu|minic10::add\("
0000000100000b8c t minic10::(anonymous namespace)::add_cpu(minic10::Tensor const&, minic10::Tensor const&)
00000001000006c0 T minic10::add(minic10::Tensor const&, minic10::Tensor const&)
0000000100003fc4 t minic10::add(minic10::Tensor const&, minic10::Tensor const&) (.cold.1)
```

三个 lambda 全部消失——被内联进了 `add_cpu`。`(.cold.1)` 是编译器把 `MINI_CHECK` 失败时的抛异常路径拆到了单独的"冷"代码段。此时 lldb 的同一条断点命令：

```text title="-O2 下 lldb 的断点与 image lookup 输出"
$ lldb --batch -o 'breakpoint set --name add_cpu' -o 'image lookup -v -n add_cpu' ./demo_o2
(lldb) breakpoint set --name add_cpu
Breakpoint 1: where = demo_o2`minic10::(anonymous namespace)::add_cpu(minic10::Tensor const&, minic10::Tensor const&) + 40 [inlined] minic10::intrusive_ptr<minic10::TensorImpl>::operator->() const at intrusive_ptr.h:55:43, address = 0x0000000100000bb4
(lldb) image lookup -v -n add_cpu
1 match found in /tmp/minic10-verify/demo_o2:
        Address: demo_o2[0x0000000100000b8c] (demo_o2.__TEXT.__text + 1228)
        Summary: demo_o2`minic10::(anonymous namespace)::add_cpu(minic10::Tensor const&, minic10::Tensor const&) at add.cpp:10
        ...
       Variable: id = {0x000014f7}, name = "a", type = "const minic10::Tensor &", valid ranges = <block>, location = [0x0000000100000b8c, 0x0000000100000bd8) -> DW_OP_reg0 W0, decl = add.cpp:10
       Variable: id = {0x00001504}, name = "b", type = "const minic10::Tensor &", valid ranges = <block>, location = [0x0000000100000b8c, 0x0000000100000bb0) -> DW_OP_reg1 W1, decl = add.cpp:10
       Variable: id = {0x00001511}, name = "out", type = "Tensor", valid ranges = <block>, location = <empty>, decl = add.cpp:13
```

这段输出里有 `-O2` 调试的三个典型症状：

1. **断点落在了内联函数里**：`+ 40 [inlined] intrusive_ptr<TensorImpl>::operator->() const at intrusive_ptr.h:55`。函数入口后的第一条"有源码行"的指令属于被内联进来的 `operator->`，而不是 `add_cpu` 自己的语句。回溯里会显示 `[inlined]` 帧，但你不能在它里面 `finish`。
2. **参数只在很短的地址范围内可见**：`a` 的位置是寄存器 `W0`，有效范围 `[0xb8c, 0xbd8)`——76 个字节的指令之后，寄存器被复用，`a` 就变成 `<optimized out>`。`b` 更短。
3. **局部变量 `out` 没有位置**：`location = <empty>`。编译器把 `out` 直接构造在返回值的位置上（[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)的 RVO），没有一个"叫 out 的栈槽"，调试器无从显示。

同一份源码，同一个调试器，唯一的差别是 `-O0` 还是 `-O2`。这就是[系列总纲](/cpp-for-ai-infra.html)那句"JVM 的调试器无需关心优化级别，C++ 在 `-O2` 下变量可能被优化掉、栈帧可能被内联，Debug 构建是必需的"的具体含义。折中方案是 `-Og`（PyTorch 在 aarch64 GCC 的 Debug 构建里用它，为了绕开一个编译器内部错误）或者 3.4 节的"只给几个文件加 `-g` 并去掉优化"。

## 七、段错误、栈溢出、use-after-free 的排查路径

### 1. 五类内存错误，两条排查路径

| 现象 | 发生了什么 | 默认表现 |
|---|---|---|
| 段错误（`SIGSEGV`） | 访问了未映射或无权限的地址，典型是空指针 | 内核发信号，默认直接杀进程；栈要自己拿 |
| 栈溢出 | 也是 `SIGSEGV`，地址落在栈的保护页；起因是无限递归，或栈上放了太大的局部数组（`float buf[1<<20]`） | 立即崩；后一种是一进函数就崩 |
| use-after-free | 读写已经 `free` 的内存 | **通常不崩**，读到垃圾或悄悄写坏别人的数据，症状出现在很远的地方 |
| 越界读写 | 访问数组范围之外的内存 | 同上，通常不崩 |
| 未初始化的变量 | 读到栈上的残留值 | 不崩，每次运行结果可能不同 |

Table: 五类内存错误及其默认表现

前两行立即崩，因为访问落在未映射的页上；后三行是未定义行为，表现随机。所以 C++ 的排查分两条路：**崩了**——拿到崩溃点的栈；**没崩但结果不对**——用 sanitizer（第八章）把不确定的错误变成确定的报告。

> [!NOTE] 与 Java 对照：异常与未定义行为
> 这五类在 Java 里要么是带栈、可捕获的异常（空引用抛 `NullPointerException`，越界抛 `ArrayIndexOutOfBoundsException`，递归过深抛 `StackOverflowError`），要么不可能发生：GC 保证还被引用的对象活着，没有 use-after-free；局部变量未赋值就读，编译器直接拒绝。Java 的内存错误都是确定、立即的。C++ 只有前两类立即崩，而且是进程被信号杀掉，不带栈；后三类默认什么都不报。

### 2. 崩了：拿到栈

**第一步：让崩溃留下 core dump。** 默认 `ulimit -c` 是 0，进程崩了什么都不留。

```bash title="第一步：打开 core dump 并用 gdb 读栈"
ulimit -c unlimited                  # 当前 shell 允许无限大的 core 文件
cat /proc/sys/kernel/core_pattern    # core 文件写到哪里；systemd 系统通常是 |/usr/lib/systemd/systemd-coredump，用 coredumpctl 取
python test.py                       # 崩
gdb python core                      # 或 coredumpctl gdb
(gdb) bt
```

core dump 是崩溃时的内存快照。gdb 加载它之后可以 `bt`、切帧、看变量，就像断点停在那里一样——除了不能继续执行、不能调用函数（所以 6.4 节的 `torch-tensor-repr` 用不了）。对于线上偶发的崩溃，这是唯一的事后分析手段。

**第二步：读栈。** 一个 PyTorch 段错误的栈典型长这样（示意）：

```text title="一个 PyTorch 段错误栈的典型形状（示意）"
#0  0x00007f... in at::native::(anonymous namespace)::add_kernel(...) at aten/src/ATen/native/cpu/BinaryOpsKernel.cpp:...
#1  0x00007f... in at::native::add_out(...) at aten/src/ATen/native/BinaryOps.cpp:...
#2  0x00007f... in at::(anonymous namespace)::wrapper_CPU_add_out_out(...) at build/aten/src/ATen/RegisterCPU.cpp:...
#3  0x00007f... in c10::impl::wrap_kernel_functor_unboxed_<...>::call(...) at aten/src/ATen/core/boxing/impl/make_boxed_from_unboxed_functor.h:...
#4  0x00007f... in c10::Dispatcher::call<...>(...) at aten/src/ATen/core/dispatch/Dispatcher.h:...
...
#12 0x00007f... in THPVariable_add(...) at torch/csrc/autograd/generated/python_torch_functions_2.cpp:...
#13 0x00005555... in cfunction_call () from libpython3.11.so
#14 0x00005555... in _PyEval_EvalFrameDefault () from libpython3.11.so
```

读法：从 `#0` 往下找**第一个属于你的代码的帧**。中间的 `wrap_kernel_functor_unboxed_`、`Dispatcher::call` 是[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)讲的类型擦除和分发机制，`RegisterCPU.cpp` 的 wrapper 是[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)的生成代码，`THPVariable_add` 是[《与 Python 之间》](/cpp-pybind11-python-c-api-and-abi.html)的 Python 绑定——读过前面几篇，这个栈里的每一层都是熟悉的。

**如果栈里只有地址没有函数名**（`#0 0x00007f8a3c2b1e40 in ?? ()`），有两种可能：那个库没有符号（strip 过），或者栈被破坏了。前者用 `addr2line`：

```bash title="addr2line：把地址还原成函数名与源码行"
# 先算出地址在库内的偏移：地址 - 库的加载基址（gdb 里 info sharedlibrary 能看到）
addr2line -e /path/to/libtorch_cpu.so -f -C -i 0x1a2b3c4
# -f 打印函数名，-C demangle，-i 展开内联
```

前提是那个 `.so` 至少保留了符号表（pip wheel 里的 `libtorch_cpu.so` 通常有函数符号但没有行号信息，`addr2line` 能给函数名给不了行号）。macOS 上对应的工具是 `atos`。

**`-fno-omit-frame-pointer` 的作用在这里。** 栈回溯有两种做法：沿着帧指针链（每个栈帧开头保存上一帧的帧指针，形成链表）一路走上去，快而简单；或者读 `.eh_frame`/DWARF 的 unwind 信息，慢但不需要帧指针。`-O2` 默认省掉帧指针（多一个可用寄存器），这时快速回溯不可用，调试器和 profiler 只能走慢路径，某些场景（信号处理函数里、栈被部分破坏时、perf 采样时）走不通，栈就断了。PyTorch 在 Debug 构建上加 `-fno-omit-frame-pointer`（4.2 节），ASan 也要求它（`FindSanitizer.cmake` 里 `-fsanitize=<x>;-fno-omit-frame-pointer` 总是成对出现）——sanitizer 报告里的"这块内存是在哪里分配、哪里释放的"栈就是靠帧指针快速采集的。

**不用调试器也能拿到 C++ 栈。** PyTorch 的 `TORCH_CHECK` 抛出的 `c10::Error` 可以携带 C++ 栈：设置 `TORCH_SHOW_CPP_STACKTRACES=1`，Python 侧看到的 `RuntimeError` 消息后面会附上 C++ 的回溯。实现在 `torch/csrc/utils/cpp_stacktraces.cpp`：

```cpp title="cpp_stacktraces.cpp：TORCH_SHOW_CPP_STACKTRACES 的实现"
bool compute_cpp_stack_traces_enabled() {
  return c10::utils::check_env("TORCH_SHOW_CPP_STACKTRACES") == true;
}
// ...
static torch::unwind::Mode compute_symbolize_mode() {
  auto envar_c = c10::utils::get_env("TORCH_SYMBOLIZE_MODE");
  if (envar_c.has_value()) {
    if (envar_c == "dladdr") {
      return unwind::Mode::dladdr;
    } else if (envar_c == "addr2line") {
      return unwind::Mode::addr2line;
    } else if (envar_c == "fast") {
      return unwind::Mode::fast;
    }
    // ...
  } else {
    return compute_disable_addr2line() ? unwind::Mode::dladdr
                                       : unwind::Mode::addr2line;
  }
}
```

三种符号化模式正好对应上面讲的工具：`dladdr` 只查动态符号表（快、只有函数名）；`addr2line` 调外部的 `addr2line` 拿行号（慢、最详细）；`fast` 是 PyTorch 自己实现的 unwinder。这对排查 `TORCH_CHECK` 失败特别有用——Python 栈告诉你哪一行 `torch.xxx()` 出错，C++ 栈告诉你是哪个 kernel 的哪个检查。

### 3. 栈溢出

两种起因：无限递归，以及**栈上的大对象**。第二种在 kernel 代码里容易出现：

```cpp title="栈上的大局部数组：4 MB buffer 撞爆线程栈"
void kernel(...) {
  float buffer[1 << 20];   // 4 MB 局部数组；默认线程栈只有 8 MB（主线程）或更小（工作线程常常是 2 MB 甚至 512 KB）
  // ...
}
```

症状是"一进函数就段错误"，`bt` 显示 `#0` 在函数开头（分配栈帧的指令），地址靠近栈底。`ulimit -s` 看主线程栈大小；工作线程的栈在创建时决定（`pthread_attr_setstacksize`，OpenMP 用 `OMP_STACKSIZE` 环境变量）。修法是把大数组换成 `std::vector` 或 `c10::SmallVector`（[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)；栈上放小的，大了自动转堆）。

> [!NOTE] 与 Java 对照：栈上放不下大数组
> Java 的数组按语言语义都是堆对象，局部变量里只有一个引用，`StackOverflowError` 基本只来自递归过深。C++ 的局部数组整个放在栈帧里，一个 4 MB 的 `float buffer[1 << 20]` 不需要任何递归就能撞穿线程栈。

一个 PyTorch 特有的栈溢出源：[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)的 boxed 调用路径和 autograd 的递归结构，在极深的计算图或 `torch.compile` 生成的巨大函数上可能耗尽栈。调试时的第一条线索是 `bt` 输出几千帧重复的模式。

### 4. 没崩但不对：use-after-free 与越界

这是最难的一类，因为**症状与原因不在同一处**。典型场景（[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)反复强调的）：

```cpp title="use-after-free 的典型三行"
const float* p = t.data_ptr<float>();   // 借了裸指针
t = at::empty({0});                     // 原来的 Storage 引用计数归零，内存 free
use(p[0]);                              // 读已释放的内存：可能读到旧值、可能读到别人的新数据、可能崩
```

或者跨线程：一个线程还在用 `Tensor` 的数据，另一个线程释放了最后一个句柄。或者 Python 侧：C++ 函数拿了 `PyObject*` 的 borrowed reference，Python 对象被回收了（[《与 Python 之间》](/cpp-pybind11-python-c-api-and-abi.html)）。

排查路径：

1. **先用 ASan 跑一遍**（第八章）。它把 use-after-free 和越界变成立即、确定的报告，附带分配栈、释放栈、访问栈三张栈。绝大多数这类问题到这一步就结束。
2. ASan 抓不到（比如问题只在特定硬件或特定并发时序下出现），用 gdb 的**观察点**：`watch *(float*)0x7f...` 在那块内存被写时停下。
3. 用 `MALLOC_CHECK_`（glibc）、`MALLOC_PERTURB_`（让 `free` 后的内存被填成固定模式，读到 `0xdeadbeef` 之类的值就说明读了已释放内存）等更轻量的手段。
4. 对 CUDA 内存，`compute-sanitizer`（原 `cuda-memcheck`）是 ASan 的 GPU 对应物。

```mermaid
%% 图：崩溃与不崩溃两条排查路径：core / gdb 看栈，ASan / UBSan / TSan 抓未定义行为
flowchart TD
    A[进程崩了?] -->|是| B[ulimit -c unlimited 拿 core<br/>或 gdb --args 直接跑]
    B --> C[bt: 找第一个自己代码的帧]
    C --> D{栈有函数名?}
    D -->|没有| E[addr2line / atos<br/>或重编带 -g 的那几个文件]
    D -->|有| F[看那一帧的变量; -O2 看不到就 DEBUG=1 或 USE_CUSTOM_DEBINFO]
    A -->|没崩, 结果不对 / 偶发| G[ASan + UBSan 跑测试]
    G -->|抓到| H[三张栈: 分配 / 释放 / 访问]
    G -->|没抓到| I[TSan 查数据竞争<br/>gdb watch 观察点<br/>compute-sanitizer 查 GPU]
    C -->|栈是几千帧重复| J[栈溢出: 看递归或栈上大数组]
```

## 八、Sanitizers：让未定义行为变成确定的报告

### 1. 原理：编译期插桩

Sanitizer 是编译器（clang 和 gcc 都支持）的一组选项，让编译器在生成代码时**在每次内存访问、每次算术运算、每次原子操作前后插入检查代码**，并链接一个运行时库来维护检查所需的元数据。程序变慢 2–10 倍、内存翻几倍，但换来的是：原本"未定义、随机"的行为在第一次发生时就被抓住，并打印出精确的位置和来历。

> [!NOTE] 与 Java 对照：检查的代价什么时候付
> JVM 对数组下标、空引用、类型转换的检查是语言语义的一部分，每次执行都做（JIT 只在能证明安全时省掉），代价付在生产环境的每一次运行里。C++ 默认一个都不做；sanitizer 让你只**在测试时**付这个代价，发布的二进制不带检查。这是 C++"不为没用的东西付费"的直接后果：安全检查要主动打开，测试没跑到的路径就没有被检查过。

| Sanitizer | 选项 | 能抓 | 抓不到 | 开销 |
|---|---|---|---|---|
| **ASan**（AddressSanitizer） | `-fsanitize=address` | 堆/栈/全局变量越界<br/>use-after-free<br/>use-after-return（需要 `detect_stack_use_after_return=1`）<br/>double free<br/>内存泄漏（LeakSanitizer，Linux 默认随 ASan 开启） | 未初始化读<br/>越界但落在另一个合法对象上的访问（"跳过 redzone"）<br/>通过 `mmap` 或自定义分配器分配的内存（除非分配器手工标注）<br/>数据竞争 | 约 2× 时间，2–3× 内存 |
| **UBSan**（UndefinedBehaviorSanitizer） | `-fsanitize=undefined` | 有符号整数溢出<br/>除零<br/>空指针解引用<br/>未对齐访问<br/>`shift` 超范围<br/>数组下标为负或越界（仅静态已知大小的数组）<br/>`vptr` 检查（通过错误类型的指针调虚函数）<br/>`bool`/`enum` 装入非法值 | 内存错误（那是 ASan 的事）；无符号"溢出"（那是定义好的回绕，不是 UB） | 很小，可以和 ASan 同时开 |
| **TSan**（ThreadSanitizer） | `-fsanitize=thread` | 数据竞争（两个线程无同步地访问同一内存且至少一个是写，[《并发、内存模型、TLS 与守卫》](/cpp-concurrency-memory-model-tls-and-guards.html)的核心话题）；某些死锁模式 | 内存错误<br/>与 ASan **互斥**（不能同时开）<br/>对通过非 pthread 机制（比如 OpenMP 运行时内部、CUDA 回调）同步的代码可能误报或漏报 | 5–15× 时间，5–10× 内存 |

Table: 三个常用 sanitizer 能抓什么

另外还有 MSan（`-fsanitize=memory`，抓未初始化读，要求所有依赖库都用 MSan 编译，实际很难用于 PyTorch 这样的大项目）和 LSan（`-fsanitize=leak`，可以单独用）。

一个关键限制适用于所有 sanitizer：**只检查插了桩的代码**。没重编的第三方库（MKL、cuDNN、Python 解释器本身）里的内存错误抓不到；由它们分配、由你的代码越界访问的内存——ASan 通过拦截 `malloc`/`free` 还是能抓到，因为它替换了整个进程的分配器。

### 2. 一次真实的 ASan 报告

用 mini-c10 复现 7.4 节的 use-after-free（`uaf.cpp`）：

```cpp title="uaf.cpp：用 mini-c10 复现 use-after-free"
#include <cstdio>
#include "minic10/core/Tensor.h"
using namespace minic10;

int main() {
  Tensor t = empty({4}, ScalarType::Float);
  t.data_ptr<float>()[0] = 1.0f;
  float* p = t.data_ptr<float>();   // 借了一个裸指针，但没有持有 Tensor
  t = Tensor();                     // 最后一个句柄消失：TensorImpl -> StorageImpl -> free
  std::printf("%g\n", p[0]);        // use-after-free
  return 0;
}
```

不开 sanitizer，`clang++ -std=c++17 -O1 -I. uaf.cpp -o uaf_plain && ./uaf_plain` 在 macOS 上输出 `0`，退出码 0——读到了已释放内存里的残留值，**没有任何报错**。这就是 7.1 节说的"通常不崩"。开 ASan：

```bash title="开 ASan 编译并运行 uaf.cpp"
clang++ -std=c++17 -g -O1 -fsanitize=address -fno-omit-frame-pointer -I. uaf.cpp -o uaf && ./uaf
```

macOS（Apple clang 21）上的实际输出（去掉了末尾的 shadow bytes 图例）：

```text title="ASan 的实际报告：heap-use-after-free 与三张栈"
=================================================================
==19753==ERROR: AddressSanitizer: heap-use-after-free on address 0x602000000110 at pc 0x000102f78d10 bp 0x00016ce86c50 sp 0x00016ce86c48
READ of size 4 at 0x602000000110 thread T0
    #0 0x000102f78d0c in main uaf.cpp:12
    #1 0x00018b0584e0 in start+0x1b4c (dyld:arm64e+0x204e0)

0x602000000110 is located 0 bytes inside of 16-byte region [0x602000000110,0x602000000120)
freed by thread T0 here:
    #0 0x000103771258 in free+0x7c (libclang_rt.asan_osx_dynamic.dylib:arm64e+0x41258)
    #1 0x000102f797c0 in minic10::StorageImpl::~StorageImpl() StorageImpl.h:11
    #2 0x000102f79f40 in minic10::TensorImpl::~TensorImpl() TensorImpl.h:22
    #3 0x000102f78b80 in main uaf.cpp:11
    #4 0x00018b0584e0 in start+0x1b4c (dyld:arm64e+0x204e0)

previously allocated by thread T0 here:
    #0 0x000103771164 in malloc+0x78 (libclang_rt.asan_osx_dynamic.dylib:arm64e+0x41164)
    #1 0x000102f79844 in minic10::CPUAllocator::allocate(unsigned long) Allocator.h:34
    #2 0x000102f78fdc in minic10::empty(std::__1::vector<long long, std::__1::allocator<long long>>, minic10::ScalarType, minic10::DispatchKey) Tensor.h:37
    #3 0x000102f78ad4 in main uaf.cpp:8
    #4 0x00018b0584e0 in start+0x1b4c (dyld:arm64e+0x204e0)

SUMMARY: AddressSanitizer: heap-use-after-free uaf.cpp:12 in main
```

三张栈，正好是排查 use-after-free 需要的全部信息：**在哪里访问的**（`main uaf.cpp:12`）、**谁释放的**（`~TensorImpl` → `~StorageImpl` → `free`，[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)讲的 RAII 析构链一层不差地出现在栈里）、**谁分配的**（`empty` → `CPUAllocator::allocate` → `malloc`）。把 mini-c10 换成真实的 PyTorch，这三张栈就变成 `at::empty` → `c10::alloc_cpu` 和 `~TensorImpl` → `~StorageImpl` → `c10::free_cpu`，读法完全一样。

UBSan 的报告更简短。一个 `numel` 计算里的有符号溢出：

```cpp title="ub.cpp：numel 计算里的有符号溢出"
int64_t numel(const int64_t* sizes, int n) {
  int64_t r = 1;
  for (int i = 0; i < n; ++i) r *= sizes[i];   // 有符号溢出是 UB
  return r;
}
```

用两个 2^40 的 size 调它，`-fsanitize=undefined` 构建输出：

```text title="UBSan 的输出：signed integer overflow"
ub.cpp:5:33: runtime error: signed integer overflow: 1099511627776 * 1099511627776 cannot be represented in type 'int64_t' (aka 'long long')
SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior ub.cpp:5:33
0
```

不开 UBSan，同一程序静静地输出 `0`。真实的 PyTorch 里对应的防御是 `c10::safe_multiplies_u64` 和 `TORCH_CHECK` 溢出检查（`at::empty` 计算 `numel` 时用它）；UBSan 是检验"有没有漏掉一处"的手段。

### 3. PyTorch 怎么把 sanitizer 接进 CMake

顶层 `CMakeLists.txt` 提供开关：

```cmake title="顶层 CMakeLists.txt 的三个 sanitizer 开关"
option(USE_ASAN "Use Address+Undefined Sanitizers" OFF)
option(USE_LSAN "Use Leak Sanitizer" OFF)
option(USE_TSAN "Use Thread Sanitizer" OFF)
```

注意 `USE_ASAN` 的描述是 "Address+Undefined"——PyTorch 把 ASan 和 UBSan 绑在一起开。实现在 `cmake/Dependencies.cmake`：

```cmake title="cmake/Dependencies.cmake：把 Sanitizer::address 挂进依赖"
if(USE_ASAN OR USE_LSAN OR USE_TSAN)
  find_package(Sanitizer REQUIRED)
  if(USE_ASAN)
    if(TARGET Sanitizer::address)
      list(APPEND Caffe2_DEPENDENCY_LIBS Sanitizer::address)
    else()
      message(WARNING "ASAN not found. Suppress this warning with -DUSE_ASAN=OFF.")
      caffe2_update_option(USE_ASAN OFF)
    endif()
    if(TARGET Sanitizer::undefined)
      list(APPEND Caffe2_DEPENDENCY_LIBS Sanitizer::undefined)
    endif()
  endif()
  if(USE_LSAN)
    if(TARGET Sanitizer::leak)
      list(APPEND Caffe2_DEPENDENCY_LIBS Sanitizer::leak)
    else()
      message(WARNING "LSAN not found. Suppress this warning with -DUSE_LSAN=OFF.")
      caffe2_update_option(USE_LSAN OFF)
    endif()
  endif()
  if(USE_TSAN)
    if(TARGET Sanitizer::thread)
      list(APPEND Caffe2_DEPENDENCY_LIBS Sanitizer::thread)
    else()
      message(WARNING "TSAN not found. Suppress this warning with -DUSE_TSAN=OFF.")
      caffe2_update_option(USE_TSAN OFF)
    endif()
  endif()
endif()
```

`find_package(Sanitizer)` 找的是 PyTorch 自己的模块 `cmake/Modules/FindSanitizer.cmake`。它对 `address`、`thread`、`undefined`、`leak`、`memory` 五种 sanitizer 各做一次 `check_cxx_source_runs`——用 `-fsanitize=<name> -fno-omit-frame-pointer` 编一个 hello world 并**运行**，能跑通就创建一个 `Sanitizer::<name>` 的 `INTERFACE IMPORTED` 目标，把编译和链接选项挂在它的 `INTERFACE_*` 属性上：

```cmake title="FindSanitizer.cmake：check_cxx_source_runs 探测每种 sanitizer"
# cmake/Modules/FindSanitizer.cmake
foreach(sanitizer_name IN ITEMS address thread undefined leak memory)
  # ...
  set(CMAKE_REQUIRED_FLAGS
      "-fsanitize=${sanitizer_name};-fno-omit-frame-pointer")
  # ...
  if(sanitizer_name STREQUAL "address")
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR CMAKE_C_COMPILER_ID STREQUAL
                                                 "Clang")
      list(APPEND CMAKE_REQUIRED_FLAGS "-shared-libasan")
    endif()
  endif()
  if(sanitizer_name STREQUAL "undefined" AND UBSAN_FLAGS)
    list(APPEND CMAKE_REQUIRED_FLAGS "${UBSAN_FLAGS}")
  endif()
  # ...
  if(_run_res)
    add_library(Sanitizer::${sanitizer_name} INTERFACE IMPORTED GLOBAL)
    target_compile_options(
      Sanitizer::${sanitizer_name}
      INTERFACE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:$__CXX_${sanitizer_name}_res>>:${CMAKE_REQUIRED_FLAGS}>
        # ...
    )
    # ...
      target_link_options(
        Sanitizer::${sanitizer_name}
        INTERFACE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:$__CXX_${sanitizer_name}_res>>:${CMAKE_REQUIRED_FLAGS}>
        # ...
      )
```

这是 2.3 节 `INTERFACE` 的教科书用法：`Sanitizer::address` 自己没有任何源文件，它只是一组选项的载体；谁 `target_link_libraries(... Sanitizer::address)`，谁就得到 `-fsanitize=address -fno-omit-frame-pointer -shared-libasan` 的编译和链接选项。`Caffe2_DEPENDENCY_LIBS` 最终链接进 `torch_cpu` 等所有主库，选项就传播到了整个项目。三种 sanitizer 走的是同一条路，只是各挂一个不同的 `Sanitizer::<name>` 目标。这条路的局限也要知道：不链接 `torch_cpu` 的可执行文件（比如 `torch_shm_manager`）拿不到这些选项，TSan 这类"要求所有代码都插桩"的工具在那些目标上会漏报或误报。v2.10.0 的 CI 里只有 ASan+UBSan 的 job，`USE_TSAN` 是给开发者本地用的开关。

`-shared-libasan` 是理解 CI 脚本里 `LD_PRELOAD` 的关键。ASan 运行时默认静态链接进**可执行文件**；但 PyTorch 是被 Python 解释器 `dlopen` 的 `.so`，可执行文件是没有插桩的 `python`。解决办法是用共享版的 ASan 运行时（`-shared-libasan`），并用 `LD_PRELOAD` 让它在 `python` 启动时就被加载——这样 `malloc`/`free` 从进程一开始就被 ASan 接管。`CONTRIBUTING.md` 的 "Building PyTorch with ASAN" 一节解释得很清楚："PyTorch is distributed as a shared library that is loaded by a third-party executable (Python). It's too much of a hassle to recompile all of Python every time we want to use ASAN."

### 4. PyTorch CI 的 ASan 配置

构建侧在 `.ci/pytorch/build.sh`：

```bash title=".ci/pytorch/build.sh 的 ASan 构建分支"
if [[ "$BUILD_ENVIRONMENT" == *-clang*-asan* ]]; then
  if [[ "$BUILD_ENVIRONMENT" == *cuda* ]]; then
    export USE_CUDA=1
  fi
  export USE_ASAN=1
  export REL_WITH_DEB_INFO=1
  export UBSAN_FLAGS="-fno-sanitize-recover=all"
fi
```

三个选择：

1. 用 clang（ASan 是 LLVM 项目，clang 的支持最完整；CI 的 job 名是 `linux-jammy-py3.10-clang18-asan`）。
2. `REL_WITH_DEB_INFO=1`（有优化——ASan 构建本来就慢，`-O0` 会慢到跑不完测试；有符号——报告里才有文件行号）。
3. `UBSAN_FLAGS="-fno-sanitize-recover=all"`（UBSan 默认报告后继续执行，这个选项让它在第一个 UB 处就终止，保证 CI 失败而不是只留一行日志）。

`UBSAN_FLAGS` 不以 `USE_`/`BUILD_` 开头，所以要靠 `tools/setup_helpers/cmake.py` 里 `additional_options` 那张表显式列出才能传给 CMake（3.4 节），再由 `FindSanitizer.cmake` 追加到 `undefined` 的选项里（上面的代码里看得到）。

测试侧就是开头那段 `.ci/pytorch/test.sh`：

- `ASAN_OPTIONS=detect_leaks=0:...`：**关掉泄漏检测**。`CONTRIBUTING.md` 直说："Python leaks a lot of memory. Possibly we could configure a suppression file, but we haven't gotten around to it." Python 解释器退出时故意不释放很多东西，LSan 会报几千条假泄漏。`detect_stack_use_after_return=true` 开启栈上 use-after-return 检测（默认关，有额外开销）；`strict_init_order=true` 和 `check_initialization_order=true` 抓[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)讲的静态初始化顺序问题；`detect_odr_violation=1` 抓 ODR 违反（[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)）——同一个符号在两个 `.so` 里有不同定义；`detect_container_overflow=0` 关掉 libstdc++ 容器的额外标注检查（误报多）。
- `UBSAN_OPTIONS=print_stacktrace=1:suppressions=$PWD/ubsan.supp`：UBSan 报告带栈；抑制文件 `ubsan.supp` 在仓库根，只有一行 `vptr:pybind11::detail::translate_exception`——pybind11 的异常翻译里有一处已知的 vptr 误报。
- `TORCH_USE_RTLD_GLOBAL=1` 和那一大段注释：[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)讲过 `_C.so` 默认用 `RTLD_LOCAL` 加载。C++ 扩展测试会加载多个依赖 libtorch 的 `.so`，`RTLD_LOCAL` 下每个 `.so` 看到的 `std::_Sp_counted_base` 类型信息是不同的拷贝，UBSan 的 vptr 检查按地址比较 `type_info`，就报"member call on address which does not point to an object of type ..."。用 `RTLD_GLOBAL` 让所有库共享同一份符号就解决了。注释还诚实地说 "UBSAN is kind of right here: if we relied on RTTI across C++ extension modules they would indeed do the wrong thing"。
- `LD_PRELOAD=$(clang --print-file-name=libclang_rt.asan-x86_64.so)`：8.3 节解释过。`clang --print-file-name` 让 clang 报告它自带的运行时库的路径，比硬编码版本号可靠。
- 最后几行故意崩溃：`_crash_if_csrc_asan(3)` 在 `libtorch_python.so` 里越界写栈数组，`_crash_if_aten_asan(3)` 在 `libtorch_cpu.so` 里做同样的事（`aten/src/ATen/Utils.cpp` 的 `_crash_if_asan`），`_crash_if_vptr_ubsan()` 触发一次 vptr 违规。**如果这三次没有崩，说明 ASan/UBSan 没有真正生效**——可能是 `LD_PRELOAD` 路径错了，可能是某个库没重编——那么后面所有"测试通过"都是假的。这是一种对检测工具本身的自检，值得在任何引入 sanitizer 的项目里照做。

```mermaid
%% 图：ASan 从 USE_ASAN=1 到进入 python 进程的构建期与运行期步骤
flowchart TB
    subgraph BUILD["构建期：build.sh 设 USE_ASAN=1"]
        direction TB
        B3["<b>Sanitizer::address、Sanitizer::undefined</b><br/>find_package(Sanitizer) 试编试跑通过后创建，只承载选项"] --> B4["<b>torch_cpu 等主库</b><br/>插桩编译，依赖共享版 ASan 运行时"]
    end
    subgraph RUN["运行期：test.sh"]
        direction TB
        R1["<b>LD_PRELOAD=libclang_rt.asan-x86_64.so</b><br/>ASan 运行时先于 python 的第一次 malloc 加载"] --> R3["<b>import torch</b><br/>dlopen 插桩过的 libtorch_python.so、libtorch_cpu.so"]
        R3 --> R4{"三次故意的错误都崩了？"}
        R4 -->|"是"| R5["sanitizer 生效，开始跑测试"]
        R4 -->|"否"| R6["配置失效，后面的测试通过不可信"]
    end
    BUILD --> RUN
```

`-shared-libasan` 与 `LD_PRELOAD` 是一对：`python` 解释器本身没有插桩，前者让 `.so` 不自带运行时，后者保证运行时在进程的第一次 `malloc` 之前就位。菱形那一步是对检测工具本身的自检：没崩通常是 `LD_PRELOAD` 路径错了或某个库没重编。

### 5. 什么时候跑哪个

| 阶段 | 工具 | 抓什么 | 成本 |
|---|---|---|---|
| 写代码时 | clangd（内置 clang-tidy） | 类型错误、明显的误用 | 零 |
| 提交前 | Debug 构建 + gtest/pytest | 逻辑错误 | 分钟级 |
| 提交前（改了内存/生命周期相关代码时） | ASan + UBSan 构建跑相关测试 | 内存错误、UB | 构建一次几十分钟，跑测试 2–3× 慢 |
| 改了并发代码时 | TSan 构建跑相关测试 | 数据竞争 | 更慢；PyTorch 提供 `USE_TSAN` 开关但 CI 没有 TSan job，要自己跑 |
| CI | 上面全部 + 多编译器矩阵（第十一章） | 编译器相关的警告和 ABI 问题 | 由 CI 承担 |

Table: 一个 C++ 改动各阶段应跑的工具

ASan 不是"有空再跑"的东西。从[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)到[《与 Python 之间》](/cpp-pybind11-python-c-api-and-abi.html)讲过的每一个所有权、生命周期、引用计数、GIL 边界的问题，最终都以 ASan 报告的形式被发现——如果你跑了的话。

## 九、gtest：C++ 测试的组织方式

### 1. gtest 的形状

Google Test 是 C++ 世界的 JUnit。一个测试文件：

```cpp title="gtest 测试文件的形状：TEST 与 EXPECT_*"
#include <c10/util/intrusive_ptr.h>
#include <gtest/gtest.h>

TEST(IntrusivePtrTest, givenNewPtr_thenHasUseCount1) {   // 测试套件名, 测试名
  intrusive_ptr<SomeClass> obj = make_intrusive<SomeClass>();
  EXPECT_EQ(1, obj.use_count());                          // 失败继续执行
}

TEST(IntrusivePtrTest, givenPtr_whenDestructed_thenDestructsObject) {
  bool wasDestructed = false;
  {
    auto obj = make_intrusive<DestructableMock>(&resourcesReleased, &wasDestructed);
    EXPECT_FALSE(wasDestructed);
  }
  EXPECT_TRUE(wasDestructed);                             // ASSERT_* 版本失败则立即返回
}
```

断言宏有两族：`EXPECT_*` 失败后记录并继续执行，`ASSERT_*` 失败后从当前函数 `return`——所以 `ASSERT_*` 只能用在返回 `void` 的函数里。`TEST_F(Fixture, Name)` 用一个 fixture 类提供公共的准备与清理（`SetUp()` / `TearDown()` 是虚函数），`TEST_P` 是参数化测试，`EXPECT_THROW(stmt, ExceptionType)` 断言语句抛出指定类型的异常。

> [!NOTE] 与 Java 对照：gtest 与 JUnit 的写法对应
> 写法可以逐项对上；JUnit 的断言失败即抛异常、结束当前测试，对应的是 `ASSERT_*`，`EXPECT_*` 那种"失败后继续"在 JUnit 里要用 `assertAll` 才有。
>
> | gtest | JUnit 5 |
> |---|---|
> | `TEST(Suite, Name)` | 测试类 `Suite` 里的一个 `@Test` 方法 |
> | `ASSERT_EQ` / `EXPECT_EQ` | `assertEquals` |
> | `TEST_F(Fixture, Name)` | 带 `@BeforeEach` / `@AfterEach` 的测试类 |
> | `TEST_P` | `@ParameterizedTest` |
> | `EXPECT_THROW(stmt, ExceptionType)` | `assertThrows` |

写法之外，有三处与 JUnit 的习惯不同：

1. **测试是编成可执行文件的。** 没有"测试运行器扫描 classpath 找 `@Test`"这回事。每个测试文件（或一组文件）链接 `gtest_main` 编成一个二进制，运行它就跑测试。`TEST` 宏靠[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)讲的**静态注册**把测试函数登记到全局列表——`TEST(A, B)` 展开成一个类和一个静态对象，静态对象的构造函数把测试注册进 gtest 的注册表；`gtest_main` 提供的 `main()` 遍历注册表。这也是为什么测试文件可以放在一个静态库里却"消失"——《宏与静态注册（下）》的 `--whole-archive` 问题对测试同样成立。
2. **过滤靠命令行。** `./test_binary --gtest_filter='IntrusivePtrTest.*'` 只跑一个套件；`--gtest_filter='-*Slow*'` 排除；`--gtest_repeat=100` 重复跑（抓偶发问题）；`--gtest_output=xml:report.xml` 输出 CI 能读的报告。
3. **宏的副作用。** `EXPECT_EQ(a, b)` 是宏，参数里的逗号会被当成参数分隔符：`EXPECT_EQ(42, k.call<int, int>(21))` 编译失败，要写成 `EXPECT_EQ(42, (k.call<int, int>(21)))`。第十三章写 mini-c10 的测试时实际踩到了这个坑。

### 2. 三个测试目录

PyTorch 的 C++ 测试按被测库的层次分在三处：

| 目录 | 测哪一层 | 编成什么 | 组织方式 |
|---|---|---|---|
| `c10/test/` | `libc10`：`intrusive_ptr`、`ArrayRef`、`SmallVector`、`Half`、`DispatchKeySet`、`Exception`…… | 每个 `*_test.cpp` 一个可执行文件 `c10_<name>` | `c10/test/CMakeLists.txt`：glob + foreach |
| `aten/src/ATen/test/` | ATen：Tensor 基本操作、`TensorIterator`、`Dispatcher`、`IValue`、allocator、CUDA 的 stream/event/allocator…… | 每个文件一个可执行文件 | `aten/src/ATen/test/CMakeLists.txt` 列出文件到 `ATen_CPU_TEST_SRCS`/`ATen_CUDA_TEST_SRCS`，由 `caffe2/CMakeLists.txt` 生成目标 |
| `test/cpp/` | `torch/csrc/`：C++ 前端 API（`test/cpp/api`）、JIT（`test/cpp/jit`）、`c10d`、profiler、`lazy`、AOTInductor…… | 每个子目录一个大二进制（`test_api`、`test_jit`……） | 各子目录自己的 `CMakeLists.txt` |

Table: PyTorch 的三个 C++ 测试目录

`c10/test/CMakeLists.txt` 全文只有三十行，是 gtest 接进 CMake 的最小完整样本：

```cmake title="c10/test/CMakeLists.txt：glob 加 foreach 生成测试目标"
# ---[ Test binaries.

file(GLOB_RECURSE C10_ALL_TEST_FILES *_test.cpp)
if(BUILD_TEST)
  foreach(test_src ${C10_ALL_TEST_FILES})
    get_filename_component(test_file_name ${test_src} NAME_WE)
    set(test_name "c10_${test_file_name}")
    add_executable(${test_name} "${test_src}")
    if(NOT MSVC)
      target_compile_options(${test_name} PRIVATE -Wno-unused-variable)
    endif()
    target_link_libraries(${test_name} ${C10_LIB} gmock gtest gtest_main)
    add_test(NAME ${test_name} COMMAND $<TARGET_FILE:${test_name}>)
    if(INSTALL_TEST)
      set_target_properties(${test_name} PROPERTIES INSTALL_RPATH "${CMAKE_INSTALL_RPATH}:${_rpath_portable_origin}/../lib")
      install(TARGETS ${test_name} DESTINATION test)
    endif()
  endforeach()
endif()

# ---[ C++17 header compilation test
if(BUILD_TEST)
  add_executable(c10_cpp17_header_build_test util/cpp17_header_build_check.cpp)
  target_link_libraries(c10_cpp17_header_build_test ${C10_LIB} gmock gtest gtest_main)
  set_target_properties(c10_cpp17_header_build_test PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
  )
  add_test(NAME c10_cpp17_header_build_test COMMAND $<TARGET_FILE:c10_cpp17_header_build_test>)
endif()
```

**说明**：

- `GLOB_RECURSE *_test.cpp` 用文件名约定发现测试。
- `NAME_WE`（name without extension）取出 `intrusive_ptr_test`，加前缀成 `c10_intrusive_ptr_test`。
- `add_executable` 一个文件一个二进制（好处：某个测试挂了不影响其他的，可以单独重跑；坏处：几十个二进制各自链接 gtest，构建慢——所以 `BUILD_TEST=0` 能省不少时间）。
- `target_link_libraries(... ${C10_LIB} gmock gtest gtest_main)`——链接被测库和 gtest。
- `add_test` 把它注册给 CTest（CMake 自带的测试驱动，`ctest -R c10_intrusive` 能按名字跑）。
- `INSTALL_RPATH` 让安装到 `test/` 目录的二进制能找到 `../lib/libc10.so`（[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)的 RPATH）。

第二个块是一种特殊的测试："头文件能不能在某个 C++ 标准下编过"。`cpp17_header_build_check.cpp` 只是 include 一堆 c10 头文件，用 `CXX_STANDARD_REQUIRED ON` 严格钉在 C++17 上编译，成功就是通过。这类测试防的是"某个头文件不小心用了只有 C++20 才有的特性（`concept`、`std::span`、`<=>`……），PyTorch 自己的构建碰巧没报错，但下游用 C++17 的扩展编不过"。

gtest 本身来自 `third_party/googletest` submodule，`cmake/Dependencies.cmake` 把它当子目录加进来并强制静态链接（"We will build gtest as static libs and embed it directly into the binary"）——这是 2.1 节说的"依赖没有标准答案"里最常见的一种答案：vendoring。

`aten/src/ATen/test/` 的做法不同：不 glob，而是在 `CMakeLists.txt` 里显式列出文件并追加到父目录的变量：

```cmake title="aten/src/ATen/test/CMakeLists.txt：显式列出测试文件"
list(APPEND ATen_CPU_TEST_SRCS
  ${CMAKE_CURRENT_SOURCE_DIR}/Dict_test.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/MaybeOwned_test.cpp
  # ...
  ${CMAKE_CURRENT_SOURCE_DIR}/tensor_iterator_test.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/test_parallel.cpp
  # ...
  )

list(APPEND ATen_CUDA_TEST_SRCS
  ${CMAKE_CURRENT_SOURCE_DIR}/cuda_allocator_test.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/cuda_apply_test.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/cuda_atomic_ops_test.cu
  # ...
```

然后 `caffe2/CMakeLists.txt` 统一生成目标：

```cmake title="caffe2/CMakeLists.txt 统一生成 ATen 测试目标"
  foreach(test_src ${Caffe2_CPU_TEST_SRCS})
    get_filename_component(test_name ${test_src} NAME_WE)
    add_executable(${test_name} "${test_src}")
    target_link_libraries(${test_name} torch_library gtest_main gtest gmock)
    # ...
    add_test(NAME ${test_name} COMMAND $<TARGET_FILE:${test_name}>)
```

区别是链接 `torch_library` 而不是 `c10`——ATen 的测试要用到 `at::Tensor` 和算子，需要整个 `libtorch_cpu.so`。分 CPU 和 CUDA 两个列表是因为 `.cu` 文件要 nvcc 编、要链 `torch_cuda`，只在 `USE_CUDA` 下构建。

运行方式：构建后二进制在 `build/bin/`，`./build/bin/c10_intrusive_ptr_test`、`./build/bin/test_api --gtest_filter=ContainerAliasingTest.MayContainAlias`（`CONTRIBUTING.md` 的例子）。CI 里 `.ci/pytorch/test.sh` 的 `test_libtorch` 函数把 `libc10*`、`libtorch*` 软链到 `build/bin/` 旁边（RPATH 的另一种解决办法），然后要么直接跑二进制并加 `--gtest_output=xml:...`，要么通过 `python test/run_test.py --cpp -i cpp/test_api` 让 Python 的测试驱动去调 C++ 二进制（`run_test.py` 读 `CPP_TESTS_DIR` 找它们）。

### 3. C++ 测试与 Python 测试的分工

PyTorch 的测试绝大部分是 Python（`test/` 下几百个 `test_*.py`，用 `torch.testing._internal.common_utils.TestCase`）。C++ 测试只覆盖一小部分。

**用 C++ 测的：**

- **没有 Python 接口的东西。** `intrusive_ptr`、`SmallVector`、`ArrayRef`、`DispatchKeySet`、`c10::Error`、allocator、`TensorIterator` 的内部——这些类型 Python 看不到。
- **只在 C++ 层才能触发的行为。** 移动语义（[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)：`std::move` 之后原对象是否 `undefined`）、异常安全、`const` 正确性、模板实例化能不能编过——这些是 C++ 语言层面的契约，Python 测试无法表达。`c10/test/util/intrusive_ptr_test.cpp` 里三百多个测试几乎全是这类（第十二章读它）。
- **C++ 前端 API 本身。** `test/cpp/api` 测 `torch::nn::Linear` 之类的 C++ API——它们的用户就是 C++ 程序。
- **编译期断言。** `static_assert(std::is_same_v<SomeClass, intrusive_ptr<SomeClass>::element_type>)`——测试文件里的 `static_assert` 在编译时检查，运行时什么都不做，但编不过就是测试失败。

**用 Python 测的：**

- **算子的数值正确性。** `torch.add` 的结果对不对、梯度对不对、在各种 dtype/device/shape 组合下行为是否一致。Python 有 `OpInfo` 数据库、`gradcheck`、和 NumPy/参考实现对比的基础设施，写一个覆盖几十种组合的参数化测试是几行的事；用 C++ 写同样的测试要几百行。
- **端到端行为。** 序列化、多进程、分布式、`torch.compile`——涉及的组件太多，只有在 Python 层才能便宜地组装起来。
- **绝大多数回归测试。** 一个 bug 通常是从 Python 报告的，最短的复现就是 Python 代码，回归测试也就写在 Python 里。

判断标准：**如果这个行为能从 Python 观察到，用 Python 测；否则用 C++ 测**。写一个新算子时，C++ 层的 kernel 函数不需要 gtest——Python 侧对 `torch.ops.myops.scale_shift` 的测试已经覆盖了它；但如果你改了 `c10::SmallVector` 的增长策略，只有 C++ 测试能验证。

> [!NOTE] 与 Java 对照：一个框架与两层测试
> Java 项目的单元测试通常只有 JUnit 一层，因为被测接口都在 Java 里。PyTorch 是 C++ 内核加 Python 外壳，接口分在两层，测试也就分成 gtest 和 pytest 两层：接口在哪一层，测试就写在哪一层。

### 4. 一个测试从写完到被 CI 跑

以给 `c10/test/util/` 加一个 `foo_test.cpp` 为例：

1. 文件名以 `_test.cpp` 结尾，`GLOB_RECURSE` 自动发现；
2. 因为用了 glob（而且 c10 的 glob 没带 `CONFIGURE_DEPENDS`），必须**重新运行 cmake**——手动 `cmake build/`，或者 `CMAKE_FRESH=1` 重新配置；
3. `BUILD_TEST=1`（默认 ON，但很多开发者的日常配置是 OFF）；
4. `(cd build && ninja bin/c10_foo_test && ./bin/c10_foo_test)`；
5. 用 ASan 构建再跑一遍（如果改动涉及内存）；
6. CI 的 `test_libtorch` 会跑所有 `build/bin/` 下的测试二进制。

Python 测试的路径短得多：写 `test/test_foo.py`，`python test/test_foo.py -k test_name`，完。两条路径的成本差异是 9.3 节那条判断标准的经济学基础。

## 十、clang-format、clang-tidy 与 PyTorch 的 lint 规则

### 1. 三类工具

C++ 的代码质量工具分三类：

| 工具 | 做什么 | 需要什么输入 | 速度 |
|---|---|---|---|
| **clang-format** | 只管格式：缩进、换行、空格、include 排序。不理解语义，不改变代码含义 | 源文件 + `.clang-format` | 毫秒级，可以做保存时自动格式化 |
| **clang-tidy** | 静态分析：几百条检查，从"用 `nullptr` 不用 `NULL`"到"这个 `std::move` 之后又用了变量"到 Clang Static Analyzer 的路径敏感分析 | 源文件 + `.clang-tidy` + **`compile_commands.json`**（它要真的编译代码） | 秒到分钟级，每个文件 |
| **lintrunner** | PyTorch 自己的 lint 驱动：读 `.lintrunner.toml`，对改动的文件并行调用几十个 linter（上面两个加 flake8、mypy、以及一堆 grep 规则） | `.lintrunner.toml` | 取决于 linter |

Table: C++ 代码质量的三类工具

> [!NOTE] 与 Java 对照：工具的对应关系
> 管格式的 clang-format 相当于 Checkstyle / google-java-format，做静态分析的 clang-tidy 相当于 ErrorProne / SpotBugs。lintrunner 这一层在 Java 里没有单独的对应物——那里由 Maven / Gradle 的插件机制承担。

### 2. `.clang-format`

PyTorch 的 `.clang-format` 在仓库根，约一百行 YAML。关键条目：

```yaml title="PyTorch 的 .clang-format 关键条目"
---
AccessModifierOffset: -1
AlignAfterOpenBracket: AlwaysBreak
AllowShortFunctionsOnASingleLine: Empty
AllowShortIfStatementsOnASingleLine: false
AlwaysBreakTemplateDeclarations: true
BinPackArguments: false
BinPackParameters: false
BreakBeforeBraces: Attach
ColumnLimit:     80
ConstructorInitializerAllOnOneLineOrOnePerLine: true
ConstructorInitializerIndentWidth: 4
ContinuationIndentWidth: 4
Cpp11BracedListStyle: true
DerivePointerAlignment: false
IncludeCategories:
  - Regex:           '^<.*\.h(pp)?>'
    Priority:        1
  - Regex:           '^<.*'
    Priority:        2
  - Regex:           '.*'
    Priority:        3
IndentCaseLabels: true
IndentWidth:     2
NamespaceIndentation: None
PointerAlignment: Left
SortIncludes:    true
SpaceBeforeParens: ControlStatements
Standard:        c++17
StatementMacros:
  - C10_DEFINE_bool
  - C10_DEFINE_int
  # ...
  - TORCH_DECLARE_bool
TabWidth:        8
UseTab:          Never
```

这份配置里的主要规则：两空格缩进（`IndentWidth: 2`）、80 列、大括号不换行（`Attach`）、`T* p` 而不是 `T *p`（`PointerAlignment: Left`）、`public:` 比类体缩进少一格（`AccessModifierOffset: -1`，这就是源码里 ` public:` 前面那一个空格）、参数一行放不下就**每个参数一行**（`BinPackParameters: false`，所以 `KernelFunction.h` 里的长签名都是竖排的）、`template <...>` 单独一行（`AlwaysBreakTemplateDeclarations`）、include 按"带 `.h` 的尖括号 → 不带 `.h` 的尖括号（标准库） → 其他"三组排序。`StatementMacros` 告诉 clang-format 哪些宏像语句一样以分号结束，否则它会把 `C10_DEFINE_bool(...)` 后面的代码格式弄乱——这是宏（[《宏与静态注册（上）》](/cpp-macros-part-1-preprocessor-and-torch-check.html)）给工具链带来的麻烦之一。`Standard: c++17` 只影响格式化器对语法的理解（例如 `>>` 是不是模板闭合），它不是编译选项——这里恰好与 CMake 里的 `CMAKE_CXX_STANDARD 17` 一致，但两者互不影响。

vLLM 的 `.clang-format` 更短，`BasedOnStyle: Google` 打底，只覆盖几项（也是两空格、80 列、`PointerAlignment: Left`），并关掉了 include 排序（`SortIncludes: false`，注释说排序会引入错误——CUDA 头文件的包含顺序有时是有意义的）。

用法：`clang-format -i file.cpp` 就地格式化；PyTorch 里通过 `lintrunner -a` 自动应用。编辑器插件可以保存时格式化。格式问题在 review 里不应该出现——机器做。

### 3. `.clang-tidy`

```yaml title="PyTorch 的 .clang-tidy"
---
InheritParentConfig: true
Checks: '
bugprone-*,
-bugprone-easily-swappable-parameters,
-bugprone-forward-declaration-namespace,
-bugprone-macro-parentheses,
-bugprone-lambda-function-name,
-bugprone-reserved-identifier,
-bugprone-return-const-ref-from-parameter,
-bugprone-swapped-arguments,
clang-analyzer-core.*,
clang-analyzer-cplusplus.*,
clang-analyzer-nullability.*,
clang-analyzer-deadcode.*,
clang-diagnostic-missing-prototypes,
cppcoreguidelines-*,
-cppcoreguidelines-avoid-do-while,
-cppcoreguidelines-avoid-magic-numbers,
-cppcoreguidelines-avoid-non-const-global-variables,
-cppcoreguidelines-interfaces-global-init,
-cppcoreguidelines-macro-usage,
-cppcoreguidelines-macro-to-enum,
-cppcoreguidelines-owning-memory,
-cppcoreguidelines-pro-bounds-array-to-pointer-decay,
-cppcoreguidelines-pro-bounds-constant-array-index,
-cppcoreguidelines-pro-bounds-pointer-arithmetic,
-cppcoreguidelines-pro-type-cstyle-cast,
-cppcoreguidelines-pro-type-reinterpret-cast,
-cppcoreguidelines-pro-type-static-cast-downcast,
-cppcoreguidelines-pro-type-union-access,
-cppcoreguidelines-pro-type-vararg,
-cppcoreguidelines-non-private-member-variables-in-classes,
-facebook-hte-RelativeInclude,
hicpp-exception-baseclass,
hicpp-avoid-goto,
misc-*,
-misc-confusable-identifiers,
-misc-const-correctness,
-misc-include-cleaner,
-misc-use-anonymous-namespace,
-misc-unused-parameters,
-misc-no-recursion,
-misc-non-private-member-variables-in-classes,
-misc-unused-using-decls,
modernize-*,
-modernize-macro-to-enum,
-modernize-return-braced-init-list,
-modernize-use-auto,
-modernize-use-using,
-modernize-use-trailing-return-type,
-modernize-use-nodiscard,
performance-*,
-performance-enum-size,
readability-container-size-empty,
readability-delete-null-pointer,
readability-duplicate-include,
readability-named-parameter,
readability-misplaced-array-index,
readability-redundant*,
readability-simplify-subscript-expr,
readability-static-definition-in-anonymous-namespace
readability-string-compare,
-readability-redundant-access-specifiers,
-readability-redundant-control-flow,
-readability-redundant-inline-specifier,
'
HeaderFilterRegex: '^(aten/|c10/|torch/).*$'
WarningsAsErrors: '*'
LineFilter:
  - name: '/usr/include/.*'
CheckOptions:
  cppcoreguidelines-special-member-functions.AllowSoleDefaultDtor: true
  cppcoreguidelines-special-member-functions.AllowImplicitlyDeletedCopyOrMove: true
  misc-header-include-cycle.IgnoredFilesList: 'format.h;ivalue.h;custom_class.h;Dict.h;List.h;IListRef.h'
...
```

`Checks` 的写法是"开一整组，再关掉不适用的"。每一组对应本系列的一些主题：

- **`bugprone-*`**：真正的 bug 模式。`bugprone-use-after-move`（[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)：`std::move` 之后不能再用）、`bugprone-dangling-handle`（[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)：`ArrayRef`/`string_view` 指向了临时对象）、`bugprone-unchecked-optional-access`（文件头注释专门提到它，"can cause clang-tidy to hang randomly"）。关掉的 `bugprone-macro-parentheses`（宏参数要加括号——PyTorch 的宏太多，很多故意不加）、`bugprone-easily-swappable-parameters`（相邻同类型参数容易传反——`add(a, b)` 这类算子签名到处都是）。
- **`cppcoreguidelines-*`**：C++ Core Guidelines。关掉的一长串 `pro-type-*`/`pro-bounds-*` 是"禁止裸指针算术、禁止 `reinterpret_cast`、禁止 C 风格数组"——对写 kernel 的代码库不现实（`data_ptr<scalar_t>()[i]` 就是指针算术）。保留的 `cppcoreguidelines-special-member-functions`（[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)的 Rule of Five：定义了析构就该考虑拷贝/移动）加了两个宽松选项：只有析构函数（`AllowSoleDefaultDtor`）或拷贝/移动被隐式删除（`AllowImplicitlyDeletedCopyOrMove`）时不报。
- **`modernize-*`**：用 C++11/14/17 的写法替代老写法：`nullptr`、`override`、`using` 别名、`emplace_back`、`= default`。关掉 `modernize-use-auto` 和 `modernize-use-trailing-return-type`（风格选择，PyTorch 不强制 `auto`）。
- **`performance-*`**：不必要的拷贝（`performance-unnecessary-value-param`：按值传了一个大对象但没有移动它——[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)的传参规则）、循环里的隐式拷贝（`performance-for-range-copy`：`for (auto x : vec)` 应该是 `const auto&`）、`performance-inefficient-vector-operation`（循环 `push_back` 前没 `reserve`）。
- **`readability-*`**：只开了少数几条，不用整组——可读性规则最主观。
- **`clang-analyzer-*`**：Clang Static Analyzer 的路径敏感分析——空指针解引用、用后释放、死存储。开头 `Module.cpp` 那段代码里的 `NOLINTNEXTLINE(clang-analyzer-core.CallAndMessage)` 就是在压制这一组的一条：分析器认为 `x[0]` 读的是未初始化的栈数组（确实是，那是故意的）。

`HeaderFilterRegex: '^(aten/|c10/|torch/).*$'` 让 clang-tidy 也报告头文件里的问题，但只报 PyTorch 自己的头文件，不报 `third_party/`；`LineFilter` 再把系统头文件 `/usr/include/` 里的行排除掉。`WarningsAsErrors: '*'` 让所有开启的检查都是错误——lint 不通过就不能合并。

`NOLINT` 注释族是逃生口：`// NOLINTNEXTLINE(check-name)` 压制下一行的指定检查，`// NOLINT` 压制本行所有检查，`// NOLINTBEGIN(...)`/`// NOLINTEND(...)` 压制一段（`intrusive_ptr_test.cpp` 开头有 `// NOLINTBEGIN(clang-analyzer-cplusplus*)`——测试里故意做 self-move、use-after-move 之类的事）。每一个 `NOLINT` 都应该带检查名，说明"知道这条规则，有理由违反它"。

### 4. `.lintrunner.toml`

`lintrunner` 是 PyTorch 的 lint 总入口（`pip install lintrunner && lintrunner init && lintrunner -a`）。配置文件 `.lintrunner.toml` 是一个 `[[linter]]` 列表，每个有 `code`、`include_patterns`、`exclude_patterns`、`command`。与 C++ 相关的条目：

**`CLANGFORMAT`**：

{% raw %}
```toml title=".lintrunner.toml 里的 CLANGFORMAT 条目"
[[linter]]
code = 'CLANGFORMAT'
include_patterns = [
    'aten/src/ATen/*.h',
    'aten/src/ATen/cpu/vec/**/*.h',
    # ...
    'aten/src/ATen/core/boxing/**/*.h',
    'aten/src/ATen/core/dispatch/**/*.h',
    # ...
    'c10/**/*.h',
    'c10/**/*.cpp',
    'torch/csrc/**/*.h',
    'torch/csrc/**/*.hpp',
    'torch/csrc/**/*.cpp',
    # ...
    'test/cpp/**/*.h',
    'test/cpp/**/*.cpp',
]
exclude_patterns = [
    'aten/src/ATen/native/vulkan/api/vk_mem_alloc.h',
    # ...
    'torch/csrc/utils/pythoncapi_compat.h',
    'aten/src/ATen/dlpack.h',
]
init_command = [
    'python3',
    'tools/linter/adapters/s3_init.py',
    '--config-json=tools/linter/adapters/s3_init_config.json',
    '--linter=clang-format',
    '--dry-run={{DRYRUN}}',
    '--output-dir=.lintbin',
    '--output-name=clang-format',
]
command = [
    'python3',
    'tools/linter/adapters/clangformat_linter.py',
    '--binary=.lintbin/clang-format',
    '--',
    '@{{PATHSFILE}}'
]
is_formatter = true
```
{% endraw %}

`include_patterns` **不是**整个 `aten/`——`aten/src/ATen/native/` 下大部分目录不在列表里。这是历史包袱：老代码没有统一格式化过，一次性格式化会制造巨大的 diff 干扰 `git blame`，所以逐目录推进。`init_command` 从 S3 下载固定版本的 clang-format 二进制到 `.lintbin/`——**版本钉死**，因为不同版本的 clang-format 对同一份 `.clang-format` 的输出可能不同。`exclude_patterns` 里的 `vk_mem_alloc.h`、`dlpack.h`、`pythoncapi_compat.h` 是 vendored 的第三方单头文件，保持原样方便对照上游更新。

**`CLANGTIDY`**：

{% raw %}
```toml title=".lintrunner.toml 里的 CLANGTIDY 条目"
[[linter]]
code = 'CLANGTIDY'
include_patterns = [
    # Enable coverage of headers in aten/src/ATen
    # and excluding most sub-directories for now.
    'aten/src/ATen/*.h',
    'aten/src/ATen/*.cpp',
    # ...
    'c10/**/*.cpp',
    'c10/**/*.h',
    'torch/*.h',
    # ...
    'torch/csrc/**/*.h',
    'torch/csrc/**/*.cpp',
    # ...
    'torch/headeronly/**/*.h',
]
# ...
command = [
    'python3',
    'tools/linter/adapters/clangtidy_linter.py',
    '--binary=.lintbin/clang-tidy',
    '--build_dir=./build',
    '--',
    '@{{PATHSFILE}}'
]
```
{% endraw %}

`--build_dir=./build`——去那里找 `compile_commands.json`（第五章）。所以**跑 clang-tidy 之前必须先构建过**（至少配置过，让 CMake 生成编译数据库；实际上还需要 torchgen 生成的头文件存在，否则很多文件解析失败）。

**一批 grep 规则**。`.lintrunner.toml` 里有十几个 linter 只是正则表达式，用 `tools/linter/adapters/grep_linter.py` 实现，各自编码一条项目规范：

| code | 模式 | 规则 |
|---|---|---|
| `INCLUDE` | `#include "` | 不用引号 include，一律 `#include <...>`（[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)的头文件约定；有 `--replace-pattern` 能自动修） |
| `PYBIND11_INCLUDE` | `#include <pybind11/...>` | 不直接 include pybind11，用 `<torch/csrc/utils/pybind.h>`（[《与 Python 之间》](/cpp-pybind11-python-c-api-and-abi.html)：那里有 `at::Tensor` 等类型的 caster 和 GIL 处理） |
| `C10_UNUSED` / `C10_NODISCARD` | 宏名 | 这两个宏已废弃，用 C++17 的 `[[maybe_unused]]` / `[[nodiscard]]` |
| `RAWCUDA` / `RAWCUDADEVICE` | `cudaStreamSynchronize` 等 | 不直接调 CUDA 运行时 API，用 c10 的封装（[《并发、内存模型、TLS 与守卫》](/cpp-concurrency-memory-model-tls-and-guards.html)：`c10::cuda::` 的守卫和 stream 抽象） |
| `CMAKE` | — | cmakelint 检查 `CMakeLists.txt` 本身 |
| `TEST_HAS_MAIN` | — | Python 测试文件末尾必须有 `if __name__ == "__main__": run_tests()` |

Table: .lintrunner.toml 里的 grep 规则

这些规则把本系列讲过的多条约定变成了机器检查。读 `.lintrunner.toml` 是了解一个 C++ 项目"哪些事不许做"最快的办法。

> [!NOTE] 与 Java 对照：谁把 lint 串起来
> Java 的 Checkstyle、ErrorProne、SpotBugs 以插件形式挂在 Maven / Gradle 的生命周期里，`mvn verify` 一并跑。C++ 的 clang-format、clang-tidy 是独立的命令行工具，由每个项目自己写胶水：PyTorch 是 lintrunner，vLLM 是 pre-commit（`.pre-commit-config.yaml` 里挂 `mirrors-clang-format`）。

## 十一、工具链版本矩阵

### 1. 三个版本轴

一个 C++ 项目的"构建环境"由三个几乎独立的版本决定，每个都有兼容约束：

| 轴 | PyTorch 2.10 的要求 | 查证位置 |
|---|---|---|
| **C++ 标准** | C++17（`set(CMAKE_CXX_STANDARD 17 ...)`）；顶层 `CMakeLists.txt` 检测到环境变量里有 `-std=c++` 会警告 "PyTorch requires -std=c++17. Please remove -std=c++ settings in your environment." | `CMakeLists.txt`、`c10/CMakeLists.txt`、`torch_compile_options` 里的 `CXX_STANDARD 17`、`TorchConfig.cmake.in` 里给 `torch` 目标设的 `CXX_STANDARD 17`、`cpp_extension.py` 里的 `-std=c++17` |
| **主机编译器** | GCC ≥ 9.3（"GCC-9.3 or newer is required to compile PyTorch"）；Clang/AppleClang 不检查最低版本（macOS 上只是把 clang 版本打印出来） | `CMakeLists.txt` 开头 |
| **CUDA** | ≥ 12.0（`cmake/public/cuda.cmake`："PyTorch requires CUDA 12.0 or above"）；nvcc 版本必须与 CUDA 头文件版本一致（同文件有一个 `detect_cuda_version.cc` 的运行时检查，不一致就 FATAL_ERROR，注释说这常发生在 ccache 包装的 nvcc 与 `CUDA_HOME` 不一致时） | `cmake/public/cuda.cmake` |

Table: 构建环境的三个版本轴

PyTorch 2.10 与 vLLM 0.15 都以 C++17 编译，与本系列各篇 mini-c10 用的 `-std=c++17` 一致。这个数字不是永远不变的——读者在自己的版本上应以 `CMakeLists.txt` 里的 `CMAKE_CXX_STANDARD` 为准，扩展的标准要跟它走，而不要自己在 `CMAKE_CXX_FLAGS` 里塞一个 `-std=`（那正是顶层 `CMakeLists.txt` 开头那条警告要拦的事）。

三个轴之间还有交叉约束。最重要的是 **CUDA 版本限制了主机编译器版本**：nvcc 把 host 代码交给 gcc/clang 编译，但每个 CUDA 版本只认证了一个 gcc 版本范围。`torch/utils/cpp_extension.py` 把这张表写成了代码：

```python title="cpp_extension.py 的 CUDA_GCC_VERSIONS 表"
MINIMUM_GCC_VERSION = (5, 0, 0)
# ...
# The second value is the exclusive(!) upper bound, i.e. min <= version < max
CUDA_GCC_VERSIONS: VersionMap = {
    '11.0': (MINIMUM_GCC_VERSION, (10, 0)),
    '11.1': (MINIMUM_GCC_VERSION, (11, 0)),
    '11.2': (MINIMUM_GCC_VERSION, (11, 0)),
    '11.3': (MINIMUM_GCC_VERSION, (11, 0)),
    '11.4': ((6, 0, 0), (12, 0)),
    '11.5': ((6, 0, 0), (12, 0)),
    '11.6': ((6, 0, 0), (12, 0)),
    '11.7': ((6, 0, 0), (12, 0)),
}

MINIMUM_CLANG_VERSION = (3, 3, 0)
CUDA_CLANG_VERSIONS: VersionMap = {
    '11.1': (MINIMUM_CLANG_VERSION, (11, 0)),
    # ...
    '11.7': (MINIMUM_CLANG_VERSION, (14, 0)),
}
```

含义：CUDA 11.7 支持 gcc 6 到 gcc 11（上界 12 不含）。用 gcc 12 配 CUDA 11.7 编扩展，`_check_cuda_version` 会报错 "The current installed version of g++ ... is greater than the maximum required version by CUDA 11.7"。注意这张表在 v2.10.0 里只维护到 CUDA 11.7：对 12.x 的 CUDA，`_check_cuda_version` 找不到对应条目，只打印一条 "There are no g++ version bounds defined for CUDA version 12.x" 的警告就放行——此时约束仍然存在（nvcc 自己的 `host_config.h` 会在编译时用 `#error -- unsupported GNU version!` 拦住），只是 PyTorch 不再替你提前检查。`cpp_extension.py` 里还有 `check_compiler_ok_for_platform`（Linux 上必须是 gcc/g++ 系，因为 PyTorch 的 Linux wheel 是 gcc 编的）和 `get_compiler_abi_compatibility_and_version`（[《与 Python 之间》](/cpp-pybind11-python-c-api-and-abi.html)讲的 ABI 契约：扩展的编译器大版本要和编译 PyTorch 的一致，否则打印 `ABI_INCOMPATIBILITY_WARNING`；`TORCH_DONT_CHECK_COMPILER_ABI=1` 可以跳过）。

### 2. PyTorch CI 的矩阵

`.github/workflows/pull.yml`（以及同目录的 `linux-aarch64.yml`）里的 job 名直接编码了矩阵的一个切片：

```text title="pull.yml 里编码构建矩阵的 job 名"
linux-jammy-py3.10-gcc11
linux-jammy-py3.10-gcc11-no-ops
linux-jammy-py3.10-gcc11-pch          # 预编译头
linux-jammy-py3.10-clang18-asan
linux-jammy-py3.10-clang12
linux-jammy-py3.10-clang12-onnx
linux-jammy-py3.14-clang12
linux-jammy-cuda12.8-cudnn9-py3.10-clang12
linux-jammy-rocm-py3.10
linux-jammy-aarch64-py3.10            # linux-aarch64.yml，镜像是 gcc13
```

每个 job 名是 `<OS>-<Python>-<编译器>[-<变体>]`。PyTorch 同时用 gcc 和 clang 两个编译器家族构建、在 x86_64 和 aarch64 两个架构上构建、用 clang 跑 ASan——这就是"不会在别的编译器上炸"的保障方式：**不靠推理，靠矩阵**。一个改动在 gcc 11 上编过了，clang 12 或 clang 18 可能报一个 gcc 不报的警告（`-Werror` 下就是失败）；在 x86 上跑过了，aarch64 上可能因为 `char` 的符号性或未对齐访问而挂。

### 3. 版本不匹配的典型症状

| 症状 | 原因 | 查法 |
|---|---|---|
| 编译 PyTorch 头文件时大量报错，涉及 `std::optional`、`if constexpr`、折叠表达式、`inline` 变量 | 编译器太老，不完整支持 C++17（或者环境变量里塞了 `-std=c++14` 之类，被顶层 `CMakeLists.txt` 警告过） | `g++ --version`；对照 `CMakeLists.txt` 的最低版本（GCC 9.3） |
| `nvcc fatal: Unsupported gpu architecture 'compute_120'` | CUDA 太老，不认识新 GPU | `nvcc --version`；`TORCH_CUDA_ARCH_LIST` 去掉新架构 |
| `#error -- unsupported GNU version! gcc versions later than 13 are not supported!` | gcc 比 CUDA 支持的新 | 上面的 `CUDA_GCC_VERSIONS` 表；装旧 gcc 或用 `-allow-unsupported-compiler`（自担风险） |
| `import` 扩展时 `undefined symbol: ..._ZNSt7__cxx11...` 或 `...[abi:cxx11]` | 扩展和 PyTorch 的 libstdc++ ABI 不一致（[《与 Python 之间》](/cpp-pybind11-python-c-api-and-abi.html)） | `nm -DC` 看符号里有没有 `[abi:cxx11]`；确认 `_GLIBCXX_USE_CXX11_ABI` |
| `GLIBCXX_3.4.30 not found` | 运行机器的 libstdc++ 比编译机器旧 | `strings /usr/lib/.../libstdc++.so.6 | grep GLIBCXX`；用更老的编译机器或静态链接 libstdc++ |
| 编 PyTorch 时 "FindCUDA says CUDA version is X but the CUDA headers say the version is Y" | PATH 上的 nvcc 和 `CUDA_HOME` 指向不同的 CUDA | `which nvcc`、`echo $CUDA_HOME` |

Table: 版本不匹配的典型症状

三个轴（标准、编译器、CUDA）加上[《与 Python 之间》](/cpp-pybind11-python-c-api-and-abi.html)讲的标准库 ABI，每个都影响二进制的兼容性。这是"在开发机上能跑"在 C++ 里格外不成立的原因，也是 Docker 镜像在 AI-Infra 项目里如此普遍的原因——vLLM 的 `docker/Dockerfile` 就是把这整个矩阵钉死的方式。

> [!NOTE] 与 Java 对照：一个版本轴与四个版本轴
> Java 的版本轴基本只有 JDK 版本：`javac --release 17` 能在新 JDK 上产出面向 17 的字节码，这份 jar 在任何不低于 17 的 JVM 上都能加载，与操作系统和 CPU 无关。C++ 的二进制同时受 C++ 标准、编译器版本、CUDA 版本和标准库 ABI 四个轴约束，没有 `--release` 这样的开关能屏蔽差异。

## 十二、回到源码

### 1. `c10/test/util/intrusive_ptr_test.cpp`：一个 C++ 测试文件的解剖

这个文件 3500 多行、325 个 `TEST`，测的是[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)的主角 `c10::intrusive_ptr`。它是学习"C++ 测试该测什么"的最好样本，因为被测对象没有任何业务逻辑——全部是语言层面的契约。

**文件头**：

```cpp title="intrusive_ptr_test.cpp 文件头：include 与警告压制"
#include <c10/util/intrusive_ptr.h>

#include <gtest/gtest.h>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>

using c10::intrusive_ptr;
using c10::intrusive_ptr_target;
using c10::make_intrusive;
using c10::weak_intrusive_ptr;

#ifndef _MSC_VER
#pragma GCC diagnostic ignored "-Wpragmas"
#pragma GCC diagnostic ignored "-Wunknown-warning-option"
#pragma GCC diagnostic ignored "-Wself-move"
#pragma GCC diagnostic ignored "-Wfree-nonheap-object"
#endif

#ifdef __clang__
#pragma clang diagnostic ignored "-Wself-assign-overloaded"
#endif
// NOLINTBEGIN(clang-analyzer-cplusplus*)
```

第一行 include 被测头文件，**在 gtest 之前**——[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)讲的"头文件自包含"检查：如果 `intrusive_ptr.h` 漏了某个 include，靠 gtest 的头文件碰巧带进来会掩盖问题。接下来是一组关掉警告的 `#pragma`：测试要故意做 `a = std::move(a)`（self-move）、`a = a`（self-assign）这类正常代码不该写、编译器会警告的事——因为 `intrusive_ptr` 的赋值运算符**必须**在这些情况下正确（[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)里 copy-and-swap 的理由）。`-Wpragmas`/`-Wunknown-warning-option` 是为了"关掉一个可能不存在的警告"本身不产生警告——gcc 和 clang 的警告名不完全一样。最后 `NOLINTBEGIN` 关掉 clang-tidy 的静态分析器：它会对 use-after-move 之类的测试报错。这一段是 4.2 节 `-Werror` 策略和 10.3 节 `NOLINT` 机制在一个文件里的交汇。

**测试夹具：几个最小的类**：

```cpp title="测试夹具：几个最小的 intrusive_ptr_target 子类"
namespace {
class SomeClass0Parameters : public intrusive_ptr_target {};
class SomeClass1Parameter : public intrusive_ptr_target {
 public:
  SomeClass1Parameter(int param_) : param(param_) {}
  int param;
};
// ...
using SomeClass = SomeClass0Parameters;
struct SomeBaseClass : public intrusive_ptr_target {
  SomeBaseClass(int v_) : v(v_) {}
  int v;
};
struct SomeChildClass : SomeBaseClass {
  SomeChildClass(int v) : SomeBaseClass(v) {}
};

// NOLINTNEXTLINE(cppcoreguidelines-special-member-functions)
class DestructableMock : public intrusive_ptr_target {
 public:
  DestructableMock(bool* resourcesReleased, bool* wasDestructed)
      : resourcesReleased_(resourcesReleased), wasDestructed_(wasDestructed) {}

  ~DestructableMock() override {
    *resourcesReleased_ = true;
    *wasDestructed_ = true;
  }

  void release_resources() override {
    *resourcesReleased_ = true;
  }

 private:
  bool* resourcesReleased_;
  bool* wasDestructed_;
};
// ...
} // namespace
```

匿名命名空间（[《编译模型》](/cpp-compilation-model-from-cpp-to-shared-object.html)：内部链接，不污染别的测试文件）。`DestructableMock` 是这个文件最重要的工具：它通过两个 `bool*` 把"析构发生了没有"写回测试函数的栈变量——C++ 没有 GC，析构时机是确定的，所以可以精确断言"这一行之前没析构，这一行之后析构了"。`release_resources()` 是 `intrusive_ptr_target` 的虚函数，[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)讲过 `weak_intrusive_ptr` 场景下强引用归零但对象还不能 `delete` 时用它提前释放资源。

> [!NOTE] 与 Java 对照：析构时机可以写进断言
> Java 对象何时被回收由 GC 决定，测试里无法断言"这一行之后对象已被回收"——弱引用加 `System.gc()` 只是尽力而为。C++ 的析构发生在确定的位置（作用域结束、最后一个强引用释放），所以 `DestructableMock` 能逐行断言。

**编译期测试**：

```cpp title="编译期测试：static_assert 检查 element_type"
static_assert(
    std::is_same_v<SomeClass, intrusive_ptr<SomeClass>::element_type>,
    "intrusive_ptr<T>::element_type is wrong");
```

不在任何 `TEST` 里，编译时检查。[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)的 type traits 在测试里的用法。

**测试的命名与粒度**：

```cpp title="given/when/then 命名的移动赋值测试"
TEST(IntrusivePtrTest, givenValidPtr_whenMoveAssigning_thenPointsToSameObject) {
  intrusive_ptr<SomeClass> obj1 = make_intrusive<SomeClass>();
  intrusive_ptr<SomeClass> obj2 = make_intrusive<SomeClass>();
  SomeClass* obj1ptr = obj1.get();
  obj2 = std::move(obj1);
  EXPECT_EQ(obj1ptr, obj2.get());
}

TEST(IntrusivePtrTest, givenValidPtr_whenMoveAssigning_thenOldInstanceInvalid) {
  intrusive_ptr<SomeClass> obj1 = make_intrusive<SomeClass>();
  intrusive_ptr<SomeClass> obj2 = make_intrusive<SomeClass>();
  obj2 = std::move(obj1);
  // NOLINTNEXTLINE(clang-analyzer-cplusplus.Move,bugprone-use-after-move)
  EXPECT_FALSE(obj1.defined());
}

TEST(
    IntrusivePtrTest,
    givenValidPtr_whenMoveAssigningToSelf_thenPointsToSameObject) {
  intrusive_ptr<SomeClass> obj1 = make_intrusive<SomeClass>();
  SomeClass* obj1ptr = obj1.get();
  obj1 = std::move(obj1);
  // NOLINTNEXTLINE(bugprone-use-after-move)
  EXPECT_EQ(obj1ptr, obj1.get());
}
```

`given_when_then` 命名，**每个测试一条断言**——"移动赋值后新指针指向原对象"和"移动赋值后旧指针失效"是两个测试。粒度细到这种程度的好处是失败时测试名就是 bug 描述。注意第三个：`obj1 = std::move(obj1)` 自我移动赋值——标准库对此不做保证，但 `intrusive_ptr` 保证了（因为 copy-and-swap），这个测试锁定了这个保证。`NOLINTNEXTLINE(bugprone-use-after-move)` 精确地压制了 10.3 节那条检查。

**引用计数与析构时序**（[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)「逐行运行」一节里 mini-c10 手工打印的那些事，这里变成了断言）：

```cpp title="引用计数与析构时序的断言"
TEST(IntrusivePtrTest, givenNewPtr_thenHasUseCount1) {
  intrusive_ptr<SomeClass> obj = make_intrusive<SomeClass>();
  EXPECT_EQ(1, obj.use_count());
}

TEST(IntrusivePtrTest, givenPtr_whenDestructed_thenDestructsObject) {
  bool resourcesReleased = false;
  bool wasDestructed = false;
  {
    auto obj =
        make_intrusive<DestructableMock>(&resourcesReleased, &wasDestructed);
    EXPECT_FALSE(resourcesReleased);
    EXPECT_FALSE(wasDestructed);
  }
  EXPECT_TRUE(resourcesReleased);
  EXPECT_TRUE(wasDestructed);
}
```

**`release`/`reclaim` 的所有权转移**（[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)「`release()` 与 `reclaim()`：把引用交给裸指针」一节；[《与 Python 之间》](/cpp-pybind11-python-c-api-and-abi.html)的 Python 绑定依赖它）：

```cpp title="release/reclaim 所有权转移的测试"
TEST(
    IntrusivePtrTest,
    givenPtr_whenReleasedAndReclaimed_thenIsDestructedAtEnd) {
  bool resourcesReleased = false;
  bool wasDestructed = false;
  {
    intrusive_ptr<DestructableMock> outer;
    {
      intrusive_ptr<DestructableMock> inner =
          make_intrusive<DestructableMock>(&resourcesReleased, &wasDestructed);
      DestructableMock* ptr = inner.release();
      EXPECT_FALSE(resourcesReleased);
      EXPECT_FALSE(wasDestructed);
      outer = intrusive_ptr<DestructableMock>::reclaim(ptr);
    }
    // inner is destructed
    EXPECT_FALSE(resourcesReleased);
    EXPECT_FALSE(wasDestructed);
  }
  // outer is destructed
  EXPECT_TRUE(resourcesReleased);
  EXPECT_TRUE(wasDestructed);
}
```

`inner.release()` 交出所有权变成裸指针（计数不变），`reclaim` 接回，`inner` 析构不触发释放（它已经不拥有了），`outer` 析构才释放。这就是 Python 侧 `THPVariable_Wrap` 把 `Tensor` 交给 `PyObject` 再拿回来时发生的事，用四个布尔断言锁定。

**一个被注释掉的测试**：

```cpp title="一个被注释掉的测试：栈对象 reclaim 会崩"
/*
TEST(IntrusivePtrTest, givenStackObject_whenReclaimed_thenCrashes) {
  // This would cause very weird bugs on destruction.
  // Better to crash early on creation.
  SomeClass obj;
  intrusive_ptr<SomeClass> ptr;
#ifdef NDEBUG
  EXPECT_NO_THROW(ptr = intrusive_ptr<SomeClass>::reclaim(&obj));
#else
  EXPECT_ANY_THROW(ptr = intrusive_ptr<SomeClass>::reclaim(&obj));
#endif
}*/
```

它展示了 4.1 节 `NDEBUG` 在测试里的意义：`reclaim` 一个栈对象在 Debug 构建下应该被 `TORCH_INTERNAL_ASSERT_DEBUG_ONLY` 拦住并抛异常，Release 下这个检查不存在——**同一份测试在两种构建类型下期待相反的结果**。它被注释掉了，但 `WeakIntrusivePtrTest` 里的对应版本还活着。这类"Debug 有检查、Release 没有"的行为在 PyTorch 里很多，写测试时要意识到测试二进制是哪种构建。

这个文件还有一半多（172 个测试）是 `WeakIntrusivePtrTest`，测[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)「`weak_intrusive_ptr`：断开 autograd 里的环」一节讲的 `weak_intrusive_ptr`：`lock()` 在对象活着/死了时的行为、弱引用不阻止析构、弱引用计数和强引用计数的独立性。结构与上面完全平行。

### 2. `tools/gdb/pytorch-gdb.py`：调试器扩展是怎么写的

全文 108 行，实现了 6.4 节的三条命令。它演示了"调试器可以在被调试进程里执行代码"这一在 Java 调试里很少用到的能力（JDWP 也支持在目标 JVM 里调方法，IDE 的表达式求值就是这样实现的，但 gdb 把它暴露得更直接）。

**第一部分：一个上下文管理器**：

```python title="pytorch-gdb.py 第一部分：DisableBreakpoints 上下文管理器"
import textwrap
from typing import Any

import gdb  # type: ignore[import]


class DisableBreakpoints:
    """
    Context-manager to temporarily disable all gdb breakpoints, useful if
    there is a risk to hit one during the evaluation of one of our custom
    commands
    """

    def __enter__(self) -> None:
        self.disabled_breakpoints = []
        for b in gdb.breakpoints():
            if b.enabled:
                b.enabled = False
                self.disabled_breakpoints.append(b)

    def __exit__(self, etype: Any, evalue: Any, tb: Any) -> None:
        for b in self.disabled_breakpoints:
            b.enabled = True
```

`import gdb` 只在 gdb 内嵌的 Python 解释器里存在——这个文件不能用普通 `python` 运行。`DisableBreakpoints` 解决一个实际问题：接下来要在被调试进程里调用 `torch::gdb::tensor_repr`，它内部会调 Python 的 `repr()`，进而调 `Tensor.__repr__`，进而调一堆 ATen 算子（格式化时要算 `abs().max()` 之类）。如果用户恰好在 `at::Tensor::neg` 上设了断点，`repr` 过程中就会命中它，调试器状态就乱了。所以先关掉所有断点，算完再恢复。

**第二部分：主命令**：

```python title="pytorch-gdb.py 第二部分：TensorRepr 主命令"
class TensorRepr(gdb.Command):  # type: ignore[misc, no-any-unimported]
    """
    Print a human readable representation of the given at::Tensor.
    Usage: torch-tensor-repr EXP

    at::Tensor instances do not have a C++ implementation of a repr method: in
    pytorch, this is done by pure-Python code. As such, torch-tensor-repr
    internally creates a Python wrapper for the given tensor and call repr()
    on it.
    """

    # pyrefly: ignore [bad-argument-type]
    __doc__ = textwrap.dedent(__doc__).strip()

    def __init__(self) -> None:
        gdb.Command.__init__(
            self, "torch-tensor-repr", gdb.COMMAND_USER, gdb.COMPLETE_EXPRESSION
        )

    def invoke(self, args: str, from_tty: bool) -> None:
        args = gdb.string_to_argv(args)
        if len(args) != 1:
            print("Usage: torch-tensor-repr EXP")
            return
        name = args[0]
        with DisableBreakpoints():
            res = gdb.parse_and_eval(f"torch::gdb::tensor_repr({name})")
            print(f"Python-level repr of {name}:")
            print(res.string())
            # torch::gdb::tensor_repr returns a malloc()ed buffer, let's free it
            gdb.parse_and_eval(f"(void)free({int(res)})")
```

`gdb.Command` 子类的构造函数注册命令名 `torch-tensor-repr`，`gdb.COMPLETE_EXPRESSION` 让 Tab 补全把参数当 C++ 表达式补全。`invoke` 是命令体。核心是 `gdb.parse_and_eval(f"torch::gdb::tensor_repr({name})")`：让 gdb 在被调试进程里**调用**一个 C++ 函数——gdb 会在目标进程里构造一次函数调用（压参数、跳转、等返回），把返回值作为 `gdb.Value` 拿回来。`name` 是用户给的表达式，比如 `*this` 或 `self`，原样拼进去。

返回值是 `char*`，`res.string()` 让 gdb 从目标进程读出 C 字符串。然后第二次 `parse_and_eval` 调 `free()` 释放那块内存——因为字符串是在目标进程的堆上 `malloc` 的，gdb 自己没法释放。`(void)` 强转是为了让 gdb 不去打印 `free` 的返回值。

```mermaid
%% 图：torch-tensor-repr 的一次执行：gdb 里的脚本两次让被调试进程执行函数
sequenceDiagram
    participant U as 用户
    participant G as pytorch-gdb.py
    participant T as tensor_repr
    participant P as CPython
    Note over G: gdb 进程
    Note over T,P: 被调试进程
    U->>G: torch-tensor-repr self
    G->>G: 关掉所有断点
    G->>T: parse_and_eval 调用
    T->>P: PyGILState_Ensure
    T->>P: THPVariable_Wrap
    T->>P: PyObject_Repr
    P-->>T: repr 字符串
    T->>T: malloc 并拷入字符串
    T->>P: 释放引用与 GIL
    T-->>G: char*
    G->>G: res.string() 读出并打印
    G->>T: parse_and_eval 调用 free
    G->>G: 恢复断点
    G-->>U: Tensor 的 repr
```

图里从 `pytorch-gdb.py` 指向 `tensor_repr` 的两条实线就是脚本里的两次 `gdb.parse_and_eval`。返回的 `char*` 指向被调试进程堆上的缓冲区，所以要 `res.string()` 跨进程读出、再让那个进程自己 `free`。中间一段全部在被调试进程里执行，下面的 C++ 端代码逐行对应。

对应的 C++ 端 `torch/csrc/utils.cpp`：

```cpp title="torch/csrc/utils.cpp 的 tensor_repr：malloc 的 C 字符串"
// Return an human-readable representation of the given Tensor. The resulting
// string is stored into a malloc()ed buffer. The caller is responsible to
// free() it. We use malloc() instead of new[] because it's much easier to
// call free than delete[] from within gdb.
// Currently the code for computing the repr of a tensor is written in Python,
// so we need to wrap the Tensor into a Python object first.
char* tensor_repr(const at::Tensor& tensor) {
  PyGILState_STATE gil = PyGILState_Ensure();
  PyObject* pytensor = nullptr;
  PyObject* repr = nullptr;
  Py_ssize_t bufsize = 0;
  const char* buf = nullptr;
  char* result = nullptr;

  // NB: It's important not to move the tensor into THPVariable_Wrap,
  // because this function is only called from our gdb macros, and
  // we want to avoid accidentally moving out the tensor.  In principle,
  // the Tensor signature above should induce a copy, but we've
  // observed that sometimes gdb passes the outer Tensor address exactly as is
  // into this function.
  // See https://github.com/pytorch/pytorch/issues/134762
  pytensor = THPVariable_Wrap(tensor);
  if (!pytensor)
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-goto,hicpp-avoid-goto)
    goto error;
  repr = PyObject_Repr(pytensor);
  if (!repr)
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-goto,hicpp-avoid-goto)
    goto error;
  buf = PyUnicode_AsUTF8AndSize(repr, &bufsize);
  if (!buf)
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-goto,hicpp-avoid-goto)
    goto error;
  // account for the trailing \0
  // NOLINTNEXTLINE(cppcoreguidelines-no-malloc)
  result = static_cast<char*>(malloc(bufsize + 1));
  // ...
  std::strncpy(result, buf, bufsize);
  result[bufsize] = '\0';
  Py_XDECREF(pytensor);
  Py_XDECREF(repr);
  PyGILState_Release(gil);
  return result;

error:
  // ...
}
```

这个函数依次用到下面这些 API，多数在[《与 Python 之间》](/cpp-pybind11-python-c-api-and-abi.html)里讲过：

- `PyGILState_Ensure()`（调试器随时可能停在任何线程上，不一定持有 GIL，所以要先拿）。
- `THPVariable_Wrap` 把 `at::Tensor` 包成 Python 对象（《与 Python 之间》：`THPVariable` 不是 pybind11 而是手写的 Python C API）。
- `PyObject_Repr` 就是 Python 的 `repr()`。
- `Py_XDECREF` 释放引用。
- 最后 `PyGILState_Release`。

用 `malloc` 而不是 `new[]` 的理由写在注释里——从 gdb 里调 `free` 比调 `delete[]` 容易（`delete[]` 不是一个可以按名字调用的函数）。`goto error` 加 `NOLINTNEXTLINE(cppcoreguidelines-avoid-goto,hicpp-avoid-goto)` 是 10.3 节 `.clang-tidy` 里 `hicpp-avoid-goto` 检查的一次显式压制——Python C API 风格的错误处理用 goto 是惯例。

那段 `NB` 注释记录了一个真实的 bug：函数签名是 `const at::Tensor&`，理论上 gdb 传的是引用；但 gdb 有时会把用户表达式的地址原样传进来，如果函数内部 `std::move` 了这个 Tensor，用户正在调试的那个变量就被掏空了——调试器改变了程序状态。所以不能 move。[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)讲的"移动之后原对象处于有效但未指定状态"在调试工具里也是要小心的事。

**第三部分：另外两条命令与注册**：

```python title="pytorch-gdb.py 第三部分：IntArrayRefRepr、DispatchKeysetRepr 与注册"
class IntArrayRefRepr(gdb.Command):  # type: ignore[misc, no-any-unimported]
    """
    Print human readable representation of c10::IntArrayRef
    """

    def __init__(self) -> None:
        gdb.Command.__init__(
            self, "torch-int-array-ref-repr", gdb.COMMAND_USER, gdb.COMPLETE_EXPRESSION
        )

    def invoke(self, args: str, from_tty: bool) -> None:
        # ...
        with DisableBreakpoints():
            res = gdb.parse_and_eval(f"torch::gdb::int_array_ref_string({name})")
            res = str(res)
            print(res[res.find('"') + 1 : -1])
# ... DispatchKeysetRepr 同构 ...

TensorRepr()
IntArrayRefRepr()
DispatchKeysetRepr()
```

`int_array_ref_string` 和 `dispatch_keyset_string` 返回 `std::string`（不是 `char*`），gdb 打印 `std::string` 的结果形如 `"[2, 3, 4]"` 带引号，所以用字符串切片去掉引号。文件末尾三个构造函数调用就是注册——和[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)的静态注册是同一个思路，只是在 Python 里。

lldb 版 `tools/lldb/pytorch_lldb.py` 用的是 lldb 的"类型摘要提供器"（summary provider）：给 `at::Tensor`、`c10::IntArrayRef`、`c10::DispatchKeySet` 三个类型各注册一个 Python 函数，lldb 在打印这些类型的值时自动调用它——同样是 `target.EvaluateExpression(f"torch::gdb::tensor_repr({tensor})")` 在目标进程里调那三个 C++ 函数。两个脚本共用同一组 C++ 端函数，这是把"调试辅助"的逻辑放在 C++ 里而不是调试器脚本里的好处。

### 3. `.clang-tidy`：怎么读一条检查的名字

10.3 节已经逐组讲了这个文件。clang-tidy 的检查名是 `<模块>-<检查>`，模块名表示这条规则的**来源和性质**：

| 模块 | 来源 | 性质 |
|---|---|---|
| `bugprone-` | LLVM 社区总结的常见 bug 模式 | 几乎总是真问题 |
| `cppcoreguidelines-` | Stroustrup/Sutter 的 C++ Core Guidelines | 规范性，项目会选择性关掉 |
| `modernize-` | C++11 起的新写法替代老写法 | 风格，通常可自动修复（`clang-tidy --fix`） |
| `performance-` | 不必要的拷贝、低效的容器用法 | 通常是真问题 |
| `readability-` | 可读性 | 最主观 |
| `misc-` | 杂项 | 各种 |
| `clang-analyzer-` | Clang Static Analyzer（路径敏感） | 慢但能发现深层问题；也有误报 |
| `hicpp-` | High Integrity C++ 标准 | 安全关键领域的规范 |
| `clang-diagnostic-` | 编译器警告本身（clang-tidy 可以把 `-W` 警告也当检查报） | 等同于编译器警告 |

Table: clang-tidy 检查模块的来源与性质

遇到一条不认识的检查，`clang-tidy --list-checks -checks='*' \| grep <name>` 确认它存在，然后到 LLVM 文档（`clang.llvm.org/extra/clang-tidy/checks/`）读它的说明——每条都有"为什么这是问题"和"怎么修"的示例。与 Java 的 ErrorProne 文档是同一种东西。

PyTorch 保证几百万行 C++ 的质量，靠的是这三个文件代表的三层手段：

1. `intrusive_ptr_test.cpp` 这样的单元测试锁定语言层面的契约。
2. `pytorch-gdb.py` 这样的工具让人能在出问题时看进去。
3. `.clang-tidy` 这样的静态规则在代码进仓库前拦住已知的模式。

第八章的 sanitizer 是第四层——运行时的动态检查。

## 十三、mini-c10：补齐工程

按系列约定，本篇给 mini-c10 补上：完整的 `CMakeLists.txt`（库、算子、Python 模块、gtest、ASan 选项、`compile_commands.json`）、`test/intrusive_ptr_test.cpp`、`test/dispatcher_test.cpp`、`.clang-format`，以及一个 lldb 会话。**先说清边界**：这些文件是按前面各篇的接口**设计**出来的骨架，没有在一个仓库里整体配置、编译、跑通过——已知的接缝包括：`CMakeLists.txt` 引用的 `Dispatcher.cpp` / `RegisterSchema.cpp` 前面各篇只给了头文件；[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)的 `IValue` 只装 `Tensor` / `int64` / `double` / `bool`，`dispatcher_test.cpp` 里若对 `int` 做 boxed 调用会因 `to<int>()` 未实例化而编译失败；sanitizer 选项要 `PUBLIC` 才能传给测试目标；导出的 `targets` 文件不是 `find_package` 的 Config 文件，还缺 `Config.cmake.in` 与 `find_dependency(Threads)`。把它当"照着补齐就能编"的清单读，而不是当已交付的可运行工程。

**关于验证的说明。** 验证在 macOS arm64、Apple clang 21 上做。所有 C++ 文件（从[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)到[《并发、内存模型、TLS 与守卫》](/cpp-concurrency-memory-model-tls-and-guards.html)五篇约定的头文件的最小版本 + 本篇的两个测试文件）都用 `clang++ -std=c++17 -Wall -Wextra` 实际编译并运行过；gtest 用一个 40 行的桩头文件（只提供 `TEST`/`EXPECT_*`/`ASSERT_*`/`EXPECT_THROW` 宏和一个最简 `main`）代替，以验证测试文件的语法和逻辑，两个测试文件共 21 个测试全部通过；`CMakeLists.txt` **未经 cmake 实际配置**，它只用了本文第二章和第九章从 `c10/CMakeLists.txt`、`c10/test/CMakeLists.txt` 里读到的命令，逐条对照过；`.clang-format` 内容取自 PyTorch 的同名文件的子集。lldb 会话只执行到设断点这一步（13.4 节）。

### 1. `CMakeLists.txt`

```cmake title="mini-c10/CMakeLists.txt"
# mini-c10/CMakeLists.txt
cmake_minimum_required(VERSION 3.18)
project(minic10 CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 第五章：给 clangd / clang-tidy 用；PyTorch 顶层 CMakeLists.txt 同一行
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# 没指定就用 Release，与 PyTorch 顶层 CMakeLists.txt 的默认一致
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Debug Release RelWithDebInfo" FORCE)
endif()

option(BUILD_SHARED_LIBS "Build minic10 as a shared library" ON)
option(BUILD_TEST "Build gtest binaries" ON)              # 对应 PyTorch 的 BUILD_TEST
option(BUILD_PYTHON "Build the pybind11 module" OFF)      # 《与 Python 之间》的模块；需要 pybind11
option(USE_ASAN "Build with AddressSanitizer + UBSan" OFF) # 对应 PyTorch 的 USE_ASAN
option(WERROR "Treat warnings as errors" OFF)             # 对应 PyTorch 的 WERROR，CI 打开

# ---- 与 PyTorch 顶层同一套"全局"编译选项（第四章）--------------------------
# Debug 构建保留帧指针，方便 backtrace 和 ASan
string(APPEND CMAKE_CXX_FLAGS_DEBUG " -fno-omit-frame-pointer")

# ---- Sanitizer：仿 cmake/Modules/FindSanitizer.cmake，用一个 INTERFACE 目标承载选项 ----
add_library(minic10_sanitizer INTERFACE)
if(USE_ASAN)
  target_compile_options(minic10_sanitizer INTERFACE
      -fsanitize=address -fsanitize=undefined -fno-omit-frame-pointer)
  target_link_options(minic10_sanitizer INTERFACE
      -fsanitize=address -fsanitize=undefined)
endif()

# ---- 库：libminic10 ----------------------------------------------------------
set(MINIC10_SRCS
    minic10/core/Version.cpp        # 《工程布局》
    minic10/ops/add.cpp             # 《模板与泛型编程》起；《宏与静态注册（下）》改为 MINI_LIBRARY_IMPL 自注册
    minic10/ops/mul.cpp
)
file(GLOB_RECURSE MINIC10_HEADERS CONFIGURE_DEPENDS minic10/*.h)   # 与 c10 一样只是给 IDE 看

add_library(minic10 ${MINIC10_SRCS} ${MINIC10_HEADERS})

target_include_directories(minic10 PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>)

# 《宏与静态注册（下）》：隐藏可见性 + 导出宏；与 c10 的 -DC10_BUILD_MAIN_LIB / -fvisibility=hidden 对应
target_compile_definitions(minic10 PRIVATE MINIC10_BUILD_MAIN_LIB)
if(NOT WIN32 AND NOT USE_ASAN)   # torch_compile_options 里同样在 USE_ASAN 时不开 hidden
  target_compile_options(minic10 PRIVATE -fvisibility=hidden)
endif()

# 警告：与 torch_compile_options 的 private_compile_options 同一起点
target_compile_options(minic10 PRIVATE
    -Wall -Wextra -Wno-unused-parameter
    -Werror=return-type -Werror=non-virtual-dtor)    # PyTorch 顶层无条件升级为错误的两条
if(WERROR)
  target_compile_options(minic10 PRIVATE -Werror)
endif()

target_link_libraries(minic10 PUBLIC minic10_sanitizer)   # PUBLIC：测试和 Python 模块也要插桩

find_package(Threads REQUIRED)                            # 《并发、内存模型、TLS 与守卫》的 Parallel.h 用 std::thread
target_link_libraries(minic10 PUBLIC Threads::Threads)

# ---- 示例可执行文件（《工程布局》）------------------------------------------------
add_executable(hello examples/hello.cpp)
target_link_libraries(hello PRIVATE minic10)
set_target_properties(hello PROPERTIES BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}")

# ---- Python 模块（《与 Python 之间》）---------------------------------------------------
if(BUILD_PYTHON)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(pybind11 CONFIG REQUIRED)     # pip install pybind11; -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
  pybind11_add_module(_minic10 python/minic10_python.cpp)   # MODULE 库，与 vLLM 的 Python_add_library(... MODULE) 同类
  target_link_libraries(_minic10 PRIVATE minic10)
  set_target_properties(_minic10 PROPERTIES BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}")
endif()

# ---- 测试（本篇）：照 c10/test/CMakeLists.txt ---------------------------------
if(BUILD_TEST)
  include(FetchContent)
  FetchContent_Declare(googletest
      GIT_REPOSITORY https://github.com/google/googletest.git
      GIT_TAG        v1.14.0)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)   # 与 cmake/Dependencies.cmake 一致：gtest 只嵌进测试二进制
  FetchContent_MakeAvailable(googletest)      # 未经实际验证；PyTorch 用 third_party/ submodule

  enable_testing()
  file(GLOB MINIC10_TEST_FILES CONFIGURE_DEPENDS test/*_test.cpp)
  foreach(test_src ${MINIC10_TEST_FILES})
    get_filename_component(test_file_name ${test_src} NAME_WE)
    set(test_name "minic10_${test_file_name}")
    add_executable(${test_name} ${test_src})
    target_link_libraries(${test_name} PRIVATE minic10 gtest gtest_main)
    set_target_properties(${test_name} PROPERTIES BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME ${test_name} COMMAND $<TARGET_FILE:${test_name}>)
  endforeach()
endif()

# ---- 安装 -------------------------------------------------------------------
install(TARGETS minic10 EXPORT minic10Targets DESTINATION lib)
install(DIRECTORY minic10/ DESTINATION include/minic10 FILES_MATCHING PATTERN "*.h")
install(EXPORT minic10Targets NAMESPACE minic10:: DESTINATION share/cmake/minic10)  # 让别人能 find_package(minic10)
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：mini-c10 的 CMake 目标依赖：sanitizer 选项经 PUBLIC 传到所有下游，hidden 可见性与警告选项留在 minic10
flowchart TB
    SAN["<b>minic10_sanitizer</b><br/>• INTERFACE 目标，没有源文件<br/>• USE_ASAN=ON 时承载两个选项：-fsanitize=address、-fsanitize=undefined"]
    THR["Threads::Threads"]
    LIB["<b>minic10</b><br/>• Version.cpp、add.cpp、mul.cpp<br/>• PUBLIC：头文件目录<br/>• PRIVATE：MINIC10_BUILD_MAIN_LIB 宏<br/>• PRIVATE：-fvisibility=hidden 与警告选项"]
    SAN -->|"PUBLIC"| LIB
    THR -->|"PUBLIC"| LIB
    LIB -->|"PRIVATE"| HELLO["hello"]
    LIB -->|"PRIVATE"| PYMOD["<b>_minic10</b><br/>BUILD_PYTHON=ON，pybind11 的 MODULE 库"]
    LIB -->|"PRIVATE"| TESTS["<b>minic10_intrusive_ptr_test、minic10_dispatcher_test</b><br/>BUILD_TEST=ON，另链 gtest、gtest_main"]
```

箭头上的关键字是下游链接上游时写的那个。`minic10` 以 `PUBLIC` 链接 `minic10_sanitizer`，所以 `-DUSE_ASAN=ON` 时三个下游都自动带上插桩选项；`-fvisibility=hidden` 和警告选项是 `PRIVATE`，停在 `minic10` 自己的 `.cpp` 上。

与[《工程布局》](/cpp-project-layout-namespaces-libraries-and-cmake.html)的骨架相比，新增的每一块都对应本文一节：

| 新增的一块 | 本文哪一节 | 说明 |
|---|---|---|
| `CMAKE_BUILD_TYPE` 默认值 | 4.1 | 没指定就用 Release |
| `minic10_sanitizer` INTERFACE 目标 | 8.3 | 比直接往 `CMAKE_CXX_FLAGS` 里塞 `-fsanitize` 好：选项跟着目标走，可以 `PUBLIC` 传递给测试和 Python 模块 |
| `USE_ASAN` 时不开 `-fvisibility=hidden` | 4.2 | 同 `torch_compile_options` |
| `-Werror=return-type -Werror=non-virtual-dtor` 无条件、`-Werror` 可选 | 4.2 | 同 PyTorch 顶层 `CMakeLists.txt` 与 `WERROR` 开关 |
| gtest 的 glob + foreach | 9.2 | 与 `c10/test/CMakeLists.txt` 逐行对应 |
| `install(EXPORT ...)` 生成 `minic10Targets.cmake` | 2.4 | `Caffe2Targets.cmake` 的小版本 |

Table: mini-c10 的 CMakeLists.txt 新增部分与本文各节的对应

用法：

```bash title="mini-c10 CMake 的日常用法"
# 日常：Debug + 测试
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure          # 或 ./build/minic10_dispatcher_test --gtest_filter='DispatcherTest.*'

# 提交前：ASan + UBSan 再跑一遍
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DUSE_ASAN=ON
cmake --build build-asan && ctest --test-dir build-asan

# clangd
ln -sf build/compile_commands.json .
```

### 2. `test/intrusive_ptr_test.cpp`

照 `c10/test/util/intrusive_ptr_test.cpp` 的结构，取其中与 mini-c10 版本（[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)的接口、[《并发、内存模型、TLS 与守卫》](/cpp-concurrency-memory-model-tls-and-guards.html)的原子计数）相关的子集，加一个多线程测试：

```cpp title="test/intrusive_ptr_test.cpp：mini-c10 版子集加多线程测试"
// test/intrusive_ptr_test.cpp
#include "minic10/util/intrusive_ptr.h"

#include <gtest/gtest.h>

#include <thread>
#include <utility>
#include <vector>

using minic10::intrusive_ptr;
using minic10::intrusive_ptr_target;
using minic10::make_intrusive;

namespace {

class SomeClass0Parameters : public intrusive_ptr_target {};
class SomeClass1Parameter : public intrusive_ptr_target {
 public:
  explicit SomeClass1Parameter(int param_) : param(param_) {}
  int param;
};
using SomeClass = SomeClass0Parameters;

struct SomeBaseClass : public intrusive_ptr_target {
  explicit SomeBaseClass(int v_) : v(v_) {}
  int v;
};
struct SomeChildClass : SomeBaseClass {
  explicit SomeChildClass(int v) : SomeBaseClass(v) {}
};

// 通过指针把"析构是否发生"写回测试栈上的变量，与 c10 的 DestructableMock 相同
class DestructableMock : public intrusive_ptr_target {
 public:
  explicit DestructableMock(bool* wasDestructed) : wasDestructed_(wasDestructed) {}
  ~DestructableMock() override { *wasDestructed_ = true; }

 private:
  bool* wasDestructed_;
};

}  // namespace

TEST(MakeIntrusiveTest, ClassWith0Parameters) {
  intrusive_ptr<SomeClass0Parameters> var = make_intrusive<SomeClass0Parameters>();
  EXPECT_NE(nullptr, var.get());
}

TEST(MakeIntrusiveTest, ClassWith1Parameter) {
  intrusive_ptr<SomeClass1Parameter> var = make_intrusive<SomeClass1Parameter>(5);
  EXPECT_EQ(5, var->param);
}

TEST(IntrusivePtrTest, givenInvalidPtr_whenCallingGet_thenReturnsNullptr) {
  intrusive_ptr<SomeClass1Parameter> obj;
  EXPECT_EQ(nullptr, obj.get());
  EXPECT_FALSE(obj.defined());
}

TEST(IntrusivePtrTest, givenNewPtr_thenHasUseCount1) {
  intrusive_ptr<SomeClass> obj = make_intrusive<SomeClass>();
  EXPECT_EQ(1u, obj.use_count());
}

TEST(IntrusivePtrTest, givenEmptyPtr_thenHasUseCount0) {
  intrusive_ptr<SomeClass> obj;
  EXPECT_EQ(0u, obj.use_count());
}

TEST(IntrusivePtrTest, givenPtr_whenCopyConstructing_thenUseCountIs2) {
  intrusive_ptr<SomeClass> obj1 = make_intrusive<SomeClass>();
  intrusive_ptr<SomeClass> obj2 = obj1;
  EXPECT_EQ(2u, obj1.use_count());
  EXPECT_EQ(obj1.get(), obj2.get());
}

TEST(IntrusivePtrTest, givenValidPtr_whenMoveConstructing_thenOldInstanceInvalid) {
  intrusive_ptr<SomeClass> obj1 = make_intrusive<SomeClass>();
  SomeClass* raw = obj1.get();
  intrusive_ptr<SomeClass> obj2 = std::move(obj1);
  // NOLINTNEXTLINE(bugprone-use-after-move)
  EXPECT_FALSE(obj1.defined());
  EXPECT_EQ(raw, obj2.get());
  EXPECT_EQ(1u, obj2.use_count());
}

TEST(IntrusivePtrTest, givenValidPtr_whenCopyAssigningToSelf_thenStaysValid) {
  intrusive_ptr<SomeClass> obj = make_intrusive<SomeClass>();
  SomeClass* raw = obj.get();
  intrusive_ptr<SomeClass>& alias = obj;   // 绕开编译器的 self-assign 警告
  obj = alias;
  EXPECT_EQ(raw, obj.get());
  EXPECT_EQ(1u, obj.use_count());
}

TEST(IntrusivePtrTest, givenPtr_whenDestructed_thenDestructsObject) {
  bool wasDestructed = false;
  {
    auto obj = make_intrusive<DestructableMock>(&wasDestructed);
    EXPECT_FALSE(wasDestructed);
  }
  EXPECT_TRUE(wasDestructed);
}

TEST(IntrusivePtrTest, givenTwoPtrs_whenOneDestructed_thenObjectStaysAlive) {
  bool wasDestructed = false;
  auto obj1 = make_intrusive<DestructableMock>(&wasDestructed);
  {
    auto obj2 = obj1;
    EXPECT_EQ(2u, obj1.use_count());
  }
  EXPECT_FALSE(wasDestructed);
  EXPECT_EQ(1u, obj1.use_count());
  obj1.reset();
  EXPECT_TRUE(wasDestructed);
}

TEST(IntrusivePtrTest, givenChildObject_whenHeldByBasePtr_thenVirtualDtorRuns) {
  bool wasDestructed = false;
  {
    // 通过基类指针持有派生类对象；intrusive_ptr_target 的析构是 virtual 的
    intrusive_ptr<DestructableMock> p = make_intrusive<DestructableMock>(&wasDestructed);
  }
  EXPECT_TRUE(wasDestructed);
}

TEST(IntrusivePtrTest, givenChildClass_whenMakeIntrusive_thenAccessibleViaChildPtr) {
  intrusive_ptr<SomeChildClass> var = make_intrusive<SomeChildClass>(3);
  EXPECT_EQ(3, var->v);
}

// 《并发、内存模型、TLS 与守卫》的论点：relaxed 增、acq_rel 减在多线程下计数正确
TEST(IntrusivePtrTest, givenSharedPtr_whenCopiedFromManyThreads_thenUseCountReturnsTo1) {
  bool wasDestructed = false;
  {
    auto p = make_intrusive<DestructableMock>(&wasDestructed);
    std::vector<std::thread> ts;
    for (int i = 0; i < 8; ++i) {
      ts.emplace_back([p] {
        for (int k = 0; k < 10000; ++k) {
          intrusive_ptr<DestructableMock> q = p;
          (void)q;
        }
      });
    }
    for (auto& t : ts) t.join();
    EXPECT_EQ(1u, p.use_count());
    EXPECT_FALSE(wasDestructed);
  }
  EXPECT_TRUE(wasDestructed);
}
```

与 c10 版本的三处差异：

1. `use_count()` 在[《并发、内存模型、TLS 与守卫》](/cpp-concurrency-memory-model-tls-and-guards.html)里返回 `size_t`，所以断言写 `1u` 而不是 `1`（否则 gtest 的 `EXPECT_EQ` 会报有符号/无符号比较警告——`c10/test/CMakeLists.txt` 给测试加 `-Wno-unused-variable` 就是为了应付这类噪音）。
2. `DestructableMock` 只有一个布尔（mini-c10 没有 `release_resources`）。
3. 自赋值测试用一个引用别名绕开 clang 的 `-Wself-assign-overloaded`（c10 用 `#pragma clang diagnostic ignored` 整体关掉）。

最后一个测试把《并发、内存模型、TLS 与守卫》「演示：两个线程的 TLS 隔离」一节里八线程拷贝的演示写成了断言：8 线程各拷贝一万次，计数回到 1，析构恰好一次——把 `refcount_` 改回非原子的 `size_t`，这个测试会间歇性失败或 double free，用 `-fsanitize=thread` 则每次都报。

### 3. `test/dispatcher_test.cpp`

测[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)的 Dispatcher 和[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)的静态注册。这个文件依赖《多态（下）》的 `Dispatcher::singleton()`、`registerOp`/`registerKernel`、`findOp`/`findOpOrThrow`、`call<Return, Args...>(op, args...)`，`OperatorHandle::hasKernelForDispatchKey`，`KernelFunction::makeFromUnboxedFunction<&fn>()`/`isValid`/`call<Return, Args...>(op, args...)`，以及 `minic10/ops/ops.h` 里声明的 `add`/`mul`（《宏与静态注册（下）》的自注册算子）。

```cpp title="test/dispatcher_test.cpp"
// test/dispatcher_test.cpp
#include "minic10/dispatch/Dispatcher.h"

#include <gtest/gtest.h>

#include "minic10/core/Tensor.h"
#include "minic10/macros/Macros.h"
#include "minic10/ops/ops.h"

using minic10::Dispatcher;
using minic10::DispatchKey;
using minic10::KernelFunction;
using minic10::ScalarType;
using minic10::Tensor;

namespace {

Tensor fill(std::vector<int64_t> sizes, float v) {
  Tensor t = minic10::empty(sizes, ScalarType::Float);
  float* p = t.data_ptr<float>();
  for (int64_t i = 0; i < t.numel(); ++i) p[i] = v;
  return t;
}

bool hasKernel(const char* name, DispatchKey key) {
  auto op = Dispatcher::singleton().findOp(name);
  return op && op->hasKernelForDispatchKey(key);
}

}  // namespace

// ---- 静态注册是否生效：add.cpp / mul.cpp 没有被任何测试代码显式引用 ----

TEST(DispatcherTest, OpsAreRegisteredByStaticInit) {
  EXPECT_TRUE(hasKernel("minic10::add", DispatchKey::CPU));
  EXPECT_TRUE(hasKernel("minic10::add", DispatchKey::Meta));
  EXPECT_TRUE(hasKernel("minic10::mul", DispatchKey::CPU));
  EXPECT_TRUE(hasKernel("minic10::mul", DispatchKey::Meta));
  EXPECT_FALSE(hasKernel("minic10::add", DispatchKey::Autograd));
}

// ---- 分发到 CPU kernel ----

TEST(DispatcherTest, AddDispatchesToCPUKernel) {
  Tensor a = fill({2, 3}, 1.5f);
  Tensor b = fill({2, 3}, 2.0f);
  Tensor c = minic10::add(a, b);
  EXPECT_EQ(DispatchKey::CPU, c.key());
  EXPECT_EQ(a.sizes(), c.sizes());
  for (int64_t i = 0; i < c.numel(); ++i) {
    EXPECT_FLOAT_EQ(3.5f, c.data_ptr<float>()[i]);
  }
}

TEST(DispatcherTest, MulDispatchesToCPUKernel) {
  Tensor a = fill({4}, 3.0f);
  Tensor b = fill({4}, 2.0f);
  Tensor c = minic10::mul(a, b);
  EXPECT_FLOAT_EQ(6.0f, c.data_ptr<float>()[3]);
}

// ---- 分发到 Meta kernel：只算形状，不碰数据 ----

TEST(DispatcherTest, MetaTensorDispatchesToMetaKernel) {
  Tensor a = minic10::empty_meta({8, 16}, ScalarType::Float);
  Tensor b = minic10::empty_meta({8, 16}, ScalarType::Float);
  Tensor c = minic10::add(a, b);
  EXPECT_EQ(DispatchKey::Meta, c.key());
  EXPECT_EQ(a.sizes(), c.sizes());
  EXPECT_EQ(128, c.numel());
  EXPECT_EQ(nullptr, c.data_ptr<float>());
}

// ---- 错误路径：MINI_CHECK 抛出 minic10::Error ----

TEST(DispatcherTest, SizeMismatchThrows) {
  Tensor a = fill({2}, 1.0f);
  Tensor b = fill({3}, 1.0f);
  EXPECT_THROW(minic10::add(a, b), minic10::Error);
}

TEST(DispatcherTest, MissingKernelThrows) {
  Tensor a = fill({2}, 1.0f);
  auto& d = Dispatcher::singleton();
  d.registerOp("minic10::sub");   // 只有名字，没有任何 kernel
  EXPECT_THROW(
      (d.call<Tensor, const Tensor&, const Tensor&>(d.findOpOrThrow("minic10::sub"), a, a)),
      minic10::Error);
  EXPECT_THROW(d.findOpOrThrow("minic10::no_such_op"), minic10::Error);
}

// ---- 直接操作 KernelFunction：类型擦除再还原 ----

namespace {
int twice(int x) { return 2 * x; }
}  // namespace

TEST(KernelFunctionTest, UnboxedRoundTrip) {
  KernelFunction k = KernelFunction::makeFromUnboxedFunction<&twice>();
  EXPECT_TRUE(k.isValid());
  auto op = Dispatcher::singleton().registerOp("minic10::twice");   // call 需要一个 OperatorHandle
  EXPECT_EQ(42, (k.call<int, int>(op, 21)));   // 模板参数里的逗号要用括号保护，否则宏会把它当参数分隔符
  KernelFunction empty;
  EXPECT_FALSE(empty.isValid());
}

// ---- 输入没有被修改；结果是新的 TensorImpl ----

TEST(DispatcherTest, OutputIsFreshTensor) {
  Tensor a = fill({2}, 1.0f);
  Tensor b = fill({2}, 1.0f);
  Tensor c = minic10::add(a, b);
  EXPECT_FALSE(c.is_same(a));
  EXPECT_FALSE(c.is_same(b));
  EXPECT_EQ(1u, c.use_count());
  EXPECT_FLOAT_EQ(1.0f, a.data_ptr<float>()[0]);
}
```

第一个测试是这个文件的重点：**测试代码没有 include `add.cpp`、没有调用任何注册函数**，`add.cpp` 和 `mul.cpp` 只是被链进了 `libminic10.so`；如果 `hasKernel`（`findOp` + `hasKernelForDispatchKey`）为真，说明[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)的 `MINI_LIBRARY_IMPL` 静态初始化在 `main` 之前跑了。这个测试在 `BUILD_SHARED_LIBS=OFF` 时会揭示《宏与静态注册（下）》讨论的 `--whole-archive` 问题：静态库里 `add.o` 没有被任何符号引用，链接器丢掉它，测试失败——这正是 `TorchConfig.cmake.in` 静态分支里那些 `-Wl,--whole-archive` 存在的原因，用一个测试把它复现出来。

`MissingKernelThrows` 里的 `(Dispatcher::singleton().call<...>(...))` 外层括号和 `UnboxedRoundTrip` 里的同理：`EXPECT_THROW`、`EXPECT_EQ` 是宏，`call<Tensor, const Tensor&, const Tensor&>` 里的逗号会被预处理器当成宏参数分隔符，报 "too many arguments provided to function-like macro invocation"。本篇验证时先写的是不带括号的版本，clang 报了这个错——[《宏与静态注册（上）》](/cpp-macros-part-1-preprocessor-and-torch-check.html)讲宏的局限时提过这一点，这是它在测试代码里最常见的表现。

用桩 gtest 头文件跑的结果（macOS）：

```text title="用桩 gtest 头文件跑测试的结果（macOS）"
[ RUN      ] DispatcherTest.OpsAreRegisteredByStaticInit
[ RUN      ] DispatcherTest.AddDispatchesToCPUKernel
[ RUN      ] DispatcherTest.MulDispatchesToCPUKernel
[ RUN      ] DispatcherTest.MetaTensorDispatchesToMetaKernel
[ RUN      ] DispatcherTest.SizeMismatchThrows
[ RUN      ] DispatcherTest.MissingKernelThrows
[ RUN      ] KernelFunctionTest.UnboxedRoundTrip
[ RUN      ] DispatcherTest.OutputIsFreshTensor
[==========] 8 tests ran, 0 failures
```

真实 gtest 的输出格式多一行 `[       OK ]` 和末尾的统计，结构相同。

### 4. lldb 会话：从入口断到 kernel

目标是重现 6.2 节 `CONTRIBUTING.md` 的流程，但在 mini-c10 上。用 Debug 选项编一个调用 `minic10::add` 的程序（13.1 的 `CMakeLists.txt` 下就是 `cmake -DCMAKE_BUILD_TYPE=Debug` 再 `ninja hello`；这里为了不依赖 CMake 直接用 `clang++`）：

```bash title="Debug 选项编一个调用 minic10::add 的 hello"
clang++ -std=c++17 -g -O0 -fno-omit-frame-pointer -I. \
    minic10/ops/add.cpp minic10/ops/mul.cpp examples/hello.cpp -o build/hello
```

验证用的 `minic10/ops/add.cpp` 是[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)、[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)、[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)三篇约定接口的最小版本，kernel 部分（文件第 10–21 行，下面的行号以它为准）：

```cpp title="验证用的 minic10/ops/add.cpp kernel 部分（带行号）"
Tensor add_cpu(const Tensor& a, const Tensor& b) {                        // 10
  MINI_CHECK(a.sizes() == b.sizes(), "add: size mismatch");               // 11
  MINI_CHECK(a.dtype() == b.dtype(), "add: dtype mismatch");
  Tensor out = empty(a.sizes(), a.dtype(), DispatchKey::CPU);
  MINI_DISPATCH_FLOATING_TYPES(a.dtype(), "add_cpu", [&] {
    const scalar_t* pa = a.data_ptr<scalar_t>();
    const scalar_t* pb = b.data_ptr<scalar_t>();
    scalar_t* po = out.data_ptr<scalar_t>();
    for (int64_t i = 0; i < out.numel(); ++i) po[i] = pa[i] + pb[i];       // 18
  });
  return out;
}
// ...
Tensor add(const Tensor& a, const Tensor& b) {
  static const OperatorHandle op = Dispatcher::singleton().findOpOrThrow("minic10::add");   // 30
  return Dispatcher::singleton().call<Tensor, const Tensor&, const Tensor&>(op, a, b);        // 31
}
// ...
MINI_LIBRARY_IMPL(minic10, CPU, m) { m.impl("add", minic10::add_cpu); }
MINI_LIBRARY_IMPL(minic10, Meta, m) { m.impl("add", minic10::add_meta); }
```

会话的命令如下（`$` 是 shell，`(lldb)` 是调试器）。只有第一条 `breakpoint set` 实际执行过（输出见 6.5 节：解析到 `add.cpp:11:3`）；从 `process launch` 起的步骤没有运行，所以这里**不贴会话输出**，注释里写的是按源码推出的、每条命令该看到什么：

```text title="lldb 会话：从 add_cpu 断点到 kernel 的命令与各步该看到的内容（示意）"
$ lldb ./build/hello
(lldb) breakpoint set --name add_cpu          # 解析到 add.cpp:11:3（6.5 节实测）
(lldb) process launch                         # 停在 add_cpu 第 11 行的 MINI_CHECK
(lldb) bt                                     # 自顶向下：add_cpu ← KernelFunction::call ← Dispatcher::call ← minic10::add ← main
(lldb) frame variable                         # a、b 两个 const Tensor&，内部只有 impl_.target_ 一个指针
(lldb) p a.sizes()                            # main 里构造的形状，一维 4 个元素
(lldb) p a.use_count()                        # 1：只有 main 里那一个 Tensor 持有它
(lldb) p a.data_ptr<float>()[1]               # a 的第 2 个元素
(lldb) breakpoint set --file add.cpp --line 18
(lldb) continue                               # 停在 MINI_DISPATCH_FLOATING_TYPES 展开出的 float 分支 lambda 里
(lldb) frame variable                         # pa、pb、po 三个指针：lambda 自己的局部变量
(lldb) finish
(lldb) p out.data_ptr<float>()[3]             # 结果的第 4 个元素 = a[3] + b[3]
```

`bt` 里的每一帧在 6.3 节和 7.2 节的 PyTorch 栈里都有对应：

| mini-c10 的帧 | PyTorch 的帧 |
|---|---|
| `add_cpu` | `at::native::add_out` |
| `KernelFunction::call` | `c10::impl::wrap_kernel_functor_unboxed_::call` |
| `Dispatcher::call` | `c10::Dispatcher::call` |
| `minic10::add` | `at::add` |
| `pybind11::cpp_function::dispatcher`（只在从 Python 进入时出现） | `THPVariable_add` |

Table: mini-c10 的调用栈与 PyTorch 调用栈的逐帧对应

第二个断点停在 `MINI_DISPATCH_FLOATING_TYPES` 展开出的 lambda 里——6.5 节的 `nm` 输出已经确认 `-O0` 下它是一个独立的函数，有自己的帧和局部变量 `pa`/`pb`/`po`。换成 `-O2 -g`，6.5 节已经看到这些 lambda 消失、`out` 没有位置——同样的会话里 `frame variable` 会显示 `<optimized out>` 或者干脆找不到变量。

从 Python 端进入的版本（[《与 Python 之间》](/cpp-pybind11-python-c-api-and-abi.html)的 `_minic10` 模块）只多一步：`lldb -- python -c "import _minic10; ..."`，先 `breakpoint set --name add_cpu`（此时 pending），`process launch` 后模块被 `import` 时断点被解析，命中后 `bt` 的顶部多出 `pybind11::cpp_function::dispatcher` 和 CPython 的 `cfunction_call`/`_PyEval_EvalFrameDefault` 帧——和 PyTorch 的 `THPVariable_add` 位置对应。

### 5. `.clang-format`

取 PyTorch 同名文件里对 mini-c10 有意义的子集：

```yaml title="mini-c10/.clang-format：取 PyTorch 同名文件的子集"
# mini-c10/.clang-format
---
BasedOnStyle: Google
AccessModifierOffset: -1
AlignAfterOpenBracket: AlwaysBreak
AllowShortFunctionsOnASingleLine: Empty
AllowShortIfStatementsOnASingleLine: false
AlwaysBreakTemplateDeclarations: true
BinPackArguments: false
BinPackParameters: false
BreakBeforeBraces: Attach
ColumnLimit: 80
ConstructorInitializerAllOnOneLineOrOnePerLine: true
ConstructorInitializerIndentWidth: 4
ContinuationIndentWidth: 4
DerivePointerAlignment: false
IncludeCategories:
  - Regex:           '^<.*\.h(pp)?>'
    Priority:        1
  - Regex:           '^<.*'
    Priority:        2
  - Regex:           '.*'
    Priority:        3
IndentCaseLabels: true
IndentWidth: 2
NamespaceIndentation: None
PointerAlignment: Left
SortIncludes: true
SpaceBeforeParens: ControlStatements
Standard: c++17
StatementMacros:
  - MINI_LIBRARY_IMPL
TabWidth: 8
UseTab: Never
...
```

`StatementMacros` 里放 `MINI_LIBRARY_IMPL`，对应 PyTorch 的 `C10_DEFINE_bool` 等——否则 clang-format 会把 `MINI_LIBRARY_IMPL(minic10, CPU, m) { ... }` 当成一个普通函数调用后面跟了个花括号块，格式化成奇怪的样子。用法 `clang-format -i minic10/**/*.h minic10/**/*.cpp test/*.cpp`；如果用 pre-commit，照 vLLM 的 `.pre-commit-config.yaml` 挂 `mirrors-clang-format`。

到这里 mini-c10 的工程**骨架**齐了（上面列的接缝补好后才是真正能 `ctest` 通过的闭环）：`cmake` 配置，`ninja` 构建，`ctest` 跑测试，`-DUSE_ASAN=ON` 跑内存检查，`compile_commands.json` 给 clangd，`.clang-format` 管格式，lldb 能断到 kernel。它和 PyTorch 的差距只是规模——每一个环节都对应着 PyTorch 源码树里的一个文件。

## 十四、工程实践建议与常见错误

### 1. 一个 C++ 改动的检查清单

一个改动从写完到可以提 PR，按成本从低到高要跑这些：

| 步骤 | 检查项 | 怎么做 | 什么时候做 |
|---:|---|---|---|
| 1 | clangd 没有红线 | 零成本，写的时候就看到 | 每次 |
| 2 | clang-format 过了 | `lintrunner -a` / `clang-format -i` | 每次 |
| 3 | Debug 构建编过，`-Wall -Wextra` 无新警告 | 本地日常构建 | 每次 |
| 4 | 相关 gtest / pytest 过了 | `ninja bin/<test> && ./bin/<test>`<br/>`python test/test_x.py -k ...` | 每次 |
| 5 | clang-tidy 无新报告 | `lintrunner`（需要 `build/compile_commands.json`） | 提交前 |
| 6 | ASan + UBSan 过 | 单独的 `build-asan` 目录，跑相关测试 | 改了内存 / 生命周期相关代码时 |
| 7 | TSan 过 | 单独的 `build-tsan` 目录 | 改了并发代码时 |
| 8 | CI 矩阵：gcc 11 + clang 12/18 + aarch64 + CUDA | 自己不用做，但要看结果 | 由 CI 承担 |

Table: 一个 C++ 改动提 PR 前的检查清单

跳过 6 是最常见、后果最重的省略——ASan 报告里的三张栈是内存问题唯一可靠的线索，等到线上偶发段错误再查，成本高一个数量级。

### 2. 构建

- **永远用单独的构建目录**，Debug 一个、Release 一个、ASan 一个（`build/`、`build-rel/`、`build-asan/`）。切换构建类型不要在同一个目录里 `-DCMAKE_BUILD_TYPE=` 反复改——CMake 缓存会让你搞不清当前是什么状态。PyTorch 的 `setup.py` 固定用 `build/`，所以多配置要靠 `CONTRIBUTING.md` 说的 "Managing multiple build trees"（多个 git worktree）。
- **`USE_*` 开关只在第一次配置时生效。** 改了环境变量但 `CMakeCache.txt` 还在，等于没改。用 `CMAKE_FRESH=1` 或删 `build/CMakeCache.txt`。
- **看完整的编译命令。** `ninja -v` 或 `cmake --build build -- -v`。90% 的"为什么这个宏没定义 / 这个头文件找不到"看一眼真实命令行就明白了。
- **依赖第三方库时优先 `find_package` + IMPORTED 目标**，不要手工拼 `-I`/`-L`/`-l`。`target_link_libraries(x torch)` 一行比 `TORCH_INCLUDE_DIRS`/`TORCH_LIBRARIES` 变量可靠，因为传递属性（`PUBLIC`）会自动带过来。
- **头文件路径用 `PUBLIC`，编译选项用 `PRIVATE`**，除非你确定下游也需要。`-fvisibility=hidden`、`-Werror`、`-DXXX_BUILD_MAIN_LIB` 传给下游几乎总是错的。

### 3. 调试

- **先 `DEBUG=1`（或 `USE_CUSTOM_DEBINFO`）再打断点。** 在 Release 构建里调试是在读汇编。看到 `<optimized out>` 不要怀疑调试器。
- **调试 Python 里的 C++，断点要在库加载后才能解析。** gdb 问 "Make breakpoint pending on future shared library load?" 答 y；lldb 自动 pending。
- **`torch-tensor-repr` 需要活的进程和 `libtorch_python.so`。** core dump 里用不了，纯 libtorch 程序（没有 Python）里也用不了。
- **`TORCH_SHOW_CPP_STACKTRACES=1` 是最便宜的诊断。** 不需要调试器，`TORCH_CHECK` 失败时直接给 C++ 栈。
- **段错误先看 `#0` 到第一个自己代码的帧，再看那一帧的参数是不是空指针/悬垂指针。** 绝大多数段错误是这两种。

### 4. Sanitizer

- **ASan 的报告要从 SUMMARY 行和三张栈读，不要读 shadow bytes。** 后者只在怀疑 ASan 误报时有用。
- **`detect_leaks=0`** 在任何嵌入 Python 的场景都要设，否则退出时几千条假泄漏淹没真问题。
- **ASan 和 TSan 不能同时开。** 两个构建目录。
- **sanitizer 构建里 `-fvisibility=hidden` 要关**（PyTorch 在 `USE_ASAN` 时不加它），否则 UBSan 的 vptr 检查会因为跨库的重复类型信息误报。
- **在 CI 里加一个"故意崩"的自检**（`_crash_if_csrc_asan`），否则 sanitizer 配置悄悄失效时你不会知道。

### 5. 测试

- **能从 Python 观察的用 Python 测，否则用 C++ 测。** 不要为一个 kernel 写 gtest——Python 侧的 `OpInfo` 参数化测试覆盖更广、更便宜。
- **析构时序用布尔指针断言**（`DestructableMock` 模式），不要用打印。
- **gtest 宏参数里有逗号（模板参数、初始化列表）要加括号。**
- **测试文件第一行 include 被测头文件**，保证它自包含。
- **`EXPECT_*` 用于一个测试里的多条独立断言，`ASSERT_*` 用于后续断言依赖它的前置条件**（比如先 `ASSERT_NE(nullptr, p)` 再 `EXPECT_EQ(5, p->x)`）。

## 十五、本文小结

回到核心问题：**一个 C++ 改动，从写完到确认正确、没有内存错误、不会在别的编译器上炸，需要跑哪些东西？**

"确认正确"靠 Debug 构建加 gtest/pytest——Debug 构建让你在出错时能用 gdb/lldb 看到真实的变量，gtest 测语言层面的契约（`intrusive_ptr_test.cpp` 的 325 个测试），pytest 测能从 Python 观察到的行为。"没有内存错误"靠 ASan+UBSan 构建再跑一遍测试——C++ 不会像 JVM 那样在运行时替你检查，越界和 use-after-free 默认什么都不发生，只有插桩的构建能把它们变成带三张栈的确定报告；改了并发代码再加 TSan。"不会在别的编译器上炸"靠 CI 矩阵——gcc 和 clang 各编一遍、x86 和 aarch64 各跑一遍，因为警告集、UB 的表现、ABI 细节都是编译器相关的，没有推理能替代实际编译。

| 工具 | 职责 | 在 PyTorch 里的体现 |
|---|---|---|
| CMake | 描述目标和它们的属性；`find_package` 找已安装的依赖 | `c10/CMakeLists.txt`、`TorchConfig.cmake.in`、`Caffe2Targets.cmake` |
| Ninja + ccache/sccache | 并行执行、增量构建、跨目录缓存 | `tools/setup_helpers/cmake.py`、`CMAKE_<LANG>_COMPILER_LAUNCHER` |
| 编译选项 | `-O`/`-g` 的取舍、警告策略、可见性、目标架构 | 顶层 `CMakeLists.txt` 的 `if(NOT MSVC)` 分支、`torch_compile_options()`、`cmake/Codegen.cmake` 的 CPU_CAPABILITY |
| `compile_commands.json` + clangd | 让 IDE 和静态分析工具理解项目 | `CMAKE_EXPORT_COMPILE_COMMANDS ON` |
| gdb/lldb + 扩展脚本 | 看进运行中的进程 | `tools/gdb/pytorch-gdb.py`、`torch::gdb::tensor_repr` |
| core dump、addr2line、`TORCH_SHOW_CPP_STACKTRACES` | 崩溃后拿到栈 | `torch/csrc/utils/cpp_stacktraces.cpp` |
| ASan/UBSan/TSan | 把未定义行为变成确定报告 | `USE_ASAN`、`FindSanitizer.cmake`、`.ci/pytorch/test.sh` 的 ASAN_OPTIONS |
| gtest | C++ 层的单元测试 | `c10/test/`、`aten/src/ATen/test/`、`test/cpp/` |
| clang-format/clang-tidy/lintrunner | 格式和静态规则 | `.clang-format`、`.clang-tidy`、`.lintrunner.toml` |
| 版本矩阵 | 编译器、CUDA、C++ 标准、ABI 的兼容约束 | `CMakeLists.txt` 的版本检查、`cpp_extension.py` 的 `CUDA_GCC_VERSIONS` |

Table: 本篇涉及的工具链及其在 PyTorch 里的体现

对 Java 工程师来说，这些不是一个工具的十个功能，而是十个独立演化、各有配置文件、需要分别学的工具。PyTorch 的 `CONTRIBUTING.md`、`setup.py` 开头的注释、`.lintrunner.toml` 是把它们粘起来的胶水，也是读懂一个大型 C++ 项目"怎么工作"的最好入口。

## 十六、自测

1. 改了 `c10/core/Device.h` 里一个 inline 函数，Ninja 会重编什么？ccache 在这时能帮多少？

   <details markdown="1"><summary>答案</summary>

   所有直接或间接包含这个头的翻译单元——几乎整个 `torch_cpu`，几千个文件；ccache 按预处理后的内容哈希，头改了内容就变，命中率接近 0。这就是“头文件放少、`.cpp` 放多”与 pimpl 的构建理由。

   </details>

2. Release 下正常、`-O0 -g` 下崩溃（或反过来），最可能是什么？用哪个工具确定？

   <details markdown="1"><summary>答案</summary>

   未定义行为——未初始化变量、越界、悬垂引用在不同优化下表现不同；ASan / UBSan 构建一次，它会在第一次越界 / 使用悬垂内存处给出确定的栈，比在两种构建间猜快得多。

   </details>

3. Python 里调用 PyTorch 触发 C++ 崩溃（segfault），只看到 Python 栈，怎么拿到 C++ 栈？

   <details markdown="1"><summary>答案</summary>

   设 `TORCH_SHOW_CPP_STACKTRACES=1` 让 `c10::Error` 带 C++ 栈；对 segfault 用 `gdb --args python script.py` 运行到崩溃 `bt`，或开 core dump 后 `gdb python core` + `addr2line`；`pytorch-gdb.py` 的 `torch-tensor-repr` 能在 gdb 里打印 Tensor 内容。

   </details>

4. TSan 报告一个数据竞争在 `intrusive_ptr` 的引用计数上，是真 bug 吗？怎么判断？

   <details markdown="1"><summary>答案</summary>

   先看报告里的两处访问。`std::atomic` 上的操作（包括 relaxed）不构成数据竞争，TSan 不会报它们；报告落在计数附近，通常是其中一处是非原子的普通读写——例如一个线程已经把计数减到 0 并析构了对象，另一个线程还在读它的字段，这是真 bug（多半是有线程没持有自己的强引用）。如果两处调用栈都在没有插桩的库里（OpenMP 运行时内部），才考虑是误报。PyTorch v2.10.0 的 CI 没有 TSan job，要用自己的 `USE_TSAN` 构建复现。

   </details>

5. 扩展在 `TORCH_CUDA_ARCH_LIST="9.0"` 下编译，装到 A100（8.0）上会怎样？怎么一次覆盖多种卡？

   <details markdown="1"><summary>答案</summary>

   运行时报 `no kernel image is available for execution on the device`——只有 sm_90 的 SASS；列表写 `"8.0;9.0"` 生成多份 SASS（fat binary），或加 `+PTX` 让驱动为未知架构 JIT 编译（首次运行慢）。

   </details>

[^q0]: ASan 需要在程序**最早**加载的位置接管 `malloc` / `free` 并初始化影子内存；Python 解释器本身没用 ASan 编，所以只能用 `LD_PRELOAD` 把 ASan 运行时抢在所有库之前加载，之后 `import torch` 加载的带 ASan 的 `.so` 才能工作。运行时库的路径随 clang 版本和安装位置变化，`clang --print-file-name=libclang_rt.asan-x86_64.so` 让编译器自己报出它配套的那一份，避免版本不匹配。详见[第八章](#八sanitizers让未定义行为变成确定的报告)。
[^q1]: 关掉 LeakSanitizer（ASan 内置的泄漏检测）。CPython 解释器和很多 C 扩展在退出时故意不释放全局对象、interned 字符串、模块缓存，LSan 会把它们全报成泄漏，噪音淹没真正的问题；PyTorch 的 sanitizer job 只想抓越界与 use-after-free。详见[第八章](#八sanitizers让未定义行为变成确定的报告)。
[^q2]: 越界一个字节是**未定义行为**，不是「必然崩」：多数情况下它落在同一个 `malloc` 块的对齐填充里或邻居对象上，程序继续跑、只是数据悄悄错了。ASan 在每个分配周围放「红区」并用影子内存检查每次访问，才能把它变成确定的报告。CI 先跑一个已知会崩的程序，是为了确认 ASan 确实生效（`LD_PRELOAD` 路径对、编译标志对）——否则整套测试通过毫无意义。详见[第七章](#七段错误栈溢出use-after-free-的排查路径)、[第八章](#八sanitizers让未定义行为变成确定的报告)。
[^q3]: 给 clang-tidy 看的：告诉它下一行不要报某条检查。`cppcoreguidelines-avoid-c-arrays` 是 C++ Core Guidelines 的一条规则（用 `std::array` / `std::vector` 代替 C 数组），PyTorch 用 lintrunner 跑 clang-tidy，某些与 C API 交互的地方必须用 C 数组，就用注释压掉。详见[第十章](#十clang-formatclang-tidy-与-pytorch-的-lint-规则)。
[^q4]: 按顺序五样。**能编、能被 IDE 理解**：CMake + Ninja 增量构建（ccache / sccache 让重编几秒），`compile_commands.json` 让 clangd 与静态分析读懂项目（[第二](#二cmake-的目标模型)至[五章](#五compile_commandsjson-与-clangd)）。**确认正确**：gtest 单元测试加 Python 侧 `test/test_*.py` 对照 CPU 参考实现；调试用 gdb / lldb 加 `pytorch-gdb.py`，崩溃后用 core dump 或 `TORCH_SHOW_CPP_STACKTRACES=1` 拿到 C++ 栈（[第六章](#六gdb--lldb从-python-进程断到-c-kernel)、[第七章](#七段错误栈溢出use-after-free-的排查路径)、[第九章](#九gtestc-测试的组织方式)）。**没有内存错误**：ASan、UBSan、TSan 各跑一遍，Debug 与 Release 两种构建都跑（[第八章](#八sanitizers让未定义行为变成确定的报告)）。**不会在别的编译器上炸**：clang-format / clang-tidy / lintrunner 过格式与静态规则；GCC 与 Clang、MSVC、几个 CUDA 版本、两种 libstdc++ ABI 由 CI 矩阵替你跑，本地至少 GCC 与 Clang 各编一次，`cpp_extension.py` 的 `CUDA_GCC_VERSIONS` 是 CUDA 与 GCC 兼容性的权威表（[第十章](#十clang-formatclang-tidy-与-pytorch-的-lint-规则)、[第十一章](#十一工具链版本矩阵)）。**最后**：`-O` 与 `-g` 的取舍、可见性、目标架构（`TORCH_CUDA_ARCH_LIST`）决定产物在别人机器上能不能跑（[第四章](#四编译选项优化级别调试信息警告与目标架构)）。
