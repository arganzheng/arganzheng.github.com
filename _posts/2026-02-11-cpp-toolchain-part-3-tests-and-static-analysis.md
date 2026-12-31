---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（17）：工具链（下）——测试与静态检查：gtest、clang-format 与 clang-tidy"
subtitle: "Toolchain, Part 3: Tests and Static Analysis with gtest, clang-format and clang-tidy"
tags: [C++, AI, AI-Infra]
catalog: true
date: 2026-02-11 18:00:00
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 CMake 4.5.1 发布于本文日期之后。

[中篇](/cpp-toolchain-part-2-debugging-and-sanitizers.html)找到了出错的那一行，也修好了。几个月后，有人整理代码，改了 mini-c10 引用计数里的一行：

```diff title="minic10/util/intrusive_ptr.h"
-  intrusive_ptr(const intrusive_ptr& rhs) : target_(rhs.target_) { retain(); }
+  intrusive_ptr(const intrusive_ptr& rhs) : target_(rhs.target_) {}
```

拷贝时不再把计数加一，对象会被提前释放。这样的代码能编译，和使用它的代码离得也很远，靠人看很容易漏掉。如果工程里有一组测试，改完马上就能看到：

```text title="输出"
[  FAILED  ] IntrusivePtr.CopySharesTheObject (0 ms)
[  FAILED  ] IntrusivePtr.SelfAssignment (0 ms)
```

还有一类错误，连运行都不需要。翻开 PyTorch 的 C++ 源码，到处都有这样的注释，例如中篇开头那个故意越界的函数：

```cpp title="torch/csrc/Module.cpp（节选）"
// NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays, modernize-avoid-c-arrays)
volatile char x[3];
```

- 对象是什么时候析构的，看不见也摸不着，怎样写成测试？[^q0]
- `NOLINTNEXTLINE` 是写给谁看的？[^q1]
- 编译、测试、静态检查、sanitizer，提交之前到底要跑哪些？[^q2]

本文要回答的核心问题是：

> **修好的错误，怎样保证以后不再出现？[^q3]**

## 一、总览

有些错误要运行才能发现，例如计数少加了一次，就写成测试；有些错误只看代码就能发现，例如对象移走之后又用了，就交给工具来查。本篇按这两类来讲，最后把三篇的工具排成一张清单。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先把行为写成测试，再用静态检查拦住不用运行就能发现的错误
flowchart TB
    subgraph G1["要运行才知道：写成测试（第二、三章）"]
        direction TB
        C2["<b>第一个 gtest（第二章）</b><br/>• 测 add(int, int)：一个通过，一个失败<br/>• 失败的输出怎么读<br/>• EXPECT 和 ASSERT 差在哪"]
        C3["<b>测引用计数与析构（第三章）</b><br/>• 数对象析构了几次<br/>• 读 PyTorch 的 intrusive_ptr_test.cpp<br/>• 什么用 gtest 测，什么用 pytest 测"]
        C2 -- "测看不见的行为" --> C3
    end
    subgraph G2["不用运行就能发现：静态检查（第四章）"]
        C4["<b>clang-format 与 clang-tidy（第四章）</b><br/>• 每条检查的名字怎么读，改前和改后<br/>• NOLINT 写给谁看<br/>• PyTorch 用 lintrunner 一次跑完"]
    end
    C5["<b>mini-c10：两组测试（第五章）</b><br/>• 引用计数一组，Dispatcher 一组<br/>• 每个测试防哪一种错"]
    C6["<b>三篇合起来（第六章）</b><br/>• 一个改动从写完到合入，八步各跑什么<br/>• 哪一步能发现哪一类错误"]
    C3 -- "有些错不用等到运行" --> C4
    C4 -- "用到自己的工程" --> C5
    C5 -- "全篇收尾" --> C6
    classDef a fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef b fill:#fde7c8,stroke:#c98a00,color:#222
    classDef m fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2,C3 a
    class C4 b
    class C5,C6 m
```

**说明**：

- **第一个 gtest**：从两行的函数开始，看懂测试的写法和输出（[第二章](#二第一个-gtest)）。
- **测引用计数与析构**：回答开头的第一个问题（[第三章](#三测引用计数与析构)）。
- **clang-format 与 clang-tidy**：回答第二个问题（[第四章](#四clang-format-与-clang-tidy)）。
- **mini-c10**：故意改错五处，看哪个测试会失败（[第五章](#五mini-c10两组测试)）。
- **三篇合起来**：回答第三个问题（[第六章](#六三篇合起来一个改动从写完到合入)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 第一个 gtest | 接进 CMake、读输出、断言的种类、两个常见的坑 |
| 三 | 测引用计数与析构 | 记录析构的小类、PyTorch 的测试文件、gtest 与 pytest 的分工 |
| 四 | clang-format 与 clang-tidy | 七条报告、`NOLINT`、PyTorch 与 vLLM 的配置 |
| 五 | mini-c10 | 两组测试，五次故意改错 |
| 六 | 三篇合起来 | 八步清单，每一步能发现什么 |
| 七、八 | 小结与自测 | |

Table: 本文的章节安排

文中的输出都来自 Ubuntu 26.04：GCC 15.2、CMake 4.5.1、googletest 1.17.0、clang-format 与 clang-tidy 21.1.8。

## 二、第一个 gtest

### 1. 两个测试，一个通过，一个失败

GoogleTest 简称 gtest，是 C++ 里最常用的测试框架，PyTorch 用的也是它。被测的函数只有一行：

<div class="code-tabs" data-labels="add_test.cpp|add.cpp|CMakeLists.txt" markdown="1">

```cpp title="add_test.cpp"
#include "add.h"
#include <gtest/gtest.h>

TEST(Add, Positive) {
  EXPECT_EQ(add(2, 3), 5);
}

TEST(Add, Negative) {
  EXPECT_EQ(add(-2, -3), 5);   // 期望值写错了
  EXPECT_EQ(add(-2, 2), 0);
}
```

```cpp title="add.cpp"
#include "add.h"
int add(int a, int b) { return a + b; }
```

```cmake title="CMakeLists.txt（节选）"
include(FetchContent)
FetchContent_Declare(googletest URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz)
FetchContent_MakeAvailable(googletest)

add_library(add add.cpp)
target_include_directories(add PUBLIC .)

enable_testing()
add_executable(add_test add_test.cpp)
target_link_libraries(add_test PRIVATE add GTest::gtest_main)
add_test(NAME add_test COMMAND add_test)
```

</div>

- `TEST(Add, Positive)`：前一个是测试套件的名字，后一个是测试的名字。
- `EXPECT_EQ(a, b)`：期望两者相等。
- `FetchContent`：配置时下载 gtest 的源码，和自己的工程一起编译。这样编译器和选项一定相同，不会有 ABI 问题。PyTorch 把 gtest 放在 `third_party/googletest`，也是从源码编。
- `GTest::gtest_main`：里面有一个写好的 `main`，所以测试文件不用写 `main`。

```text title="运行 ./add_test（裁短）"
[==========] Running 2 tests from 1 test suite.
[ RUN      ] Add.Positive
[       OK ] Add.Positive (0 ms)
[ RUN      ] Add.Negative
add_test.cpp:9: Failure
Expected equality of these values:
  add(-2, -3)
    Which is: -5
  5

[  FAILED  ] Add.Negative (0 ms)
[==========] 2 tests from 1 test suite ran. (0 ms total)
[  PASSED  ] 1 test.
[  FAILED  ] 1 test, listed below:
[  FAILED  ] Add.Negative
```

失败的信息有三部分：第几行，两边的表达式，实际的值（`Which is`）。只要有一个失败，退出码就不是 0，CI 靠它判断。

### 2. 没有 `main`，gtest 怎么知道有哪些测试

一个测试文件编译成一个可执行文件，运行它就是跑测试。`TEST` 宏展开后，是一个类和一个静态对象，静态对象的构造函数在 `main` 之前把测试注册进一张表，`gtest_main` 的 `main` 再逐个执行。这就是[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)里算子注册的办法。

所以那里的坑在这里也有：把测试文件编进**静态库**再链接，没有人引用它，链接器会把它丢掉，测试就悄悄少了，还显示全部通过。测试文件要直接写进 `add_executable`。

### 3. 只跑一部分

| 命令 | 作用 |
|---|---|
| `./add_test --gtest_list_tests` | 列出所有测试 |
| `./add_test --gtest_filter='Add.Pos*'` | 只跑名字匹配的；以 `-` 开头表示排除 |
| `./add_test --gtest_repeat=100` | 重复跑，找偶尔出现的错误 |
| `./add_test --gtest_output=xml:report.xml` | 写一份报告，给 CI 读 |
| `ctest --test-dir build --output-on-failure` | 跑工程里的所有测试程序，失败的打印输出 |

Table: 运行测试的常用命令

`ctest` 是 CMake 自带的，它只认识 `add_test` 注册过的程序。一个程序算一个，所以上面的例子里两个测试通过了一个，`ctest` 报的仍然是：

```text title="ctest 的输出（节选）"
0% tests passed, 1 tests failed out of 1
```

### 4. 断言的种类

断言有两组，差别在失败之后：

```cpp title="more_test.cpp（节选）"
TEST(Macros, Expect) {
  std::vector<int> v = {1, 2};
  EXPECT_EQ(v.size(), 3u) << "after EXPECT";
  EXPECT_EQ(v[0], 9);
}
TEST(Macros, Assert) {
  std::vector<int> v;
  ASSERT_FALSE(v.empty());
  EXPECT_EQ(v[0], 9);          // 走不到这里，否则越界
}
```

```text title="输出（裁短）"
[ RUN      ] Macros.Expect
more_test.cpp:8: Failure
…
after EXPECT
more_test.cpp:9: Failure
…
[ RUN      ] Macros.Assert
more_test.cpp:13: Failure
Value of: v.empty()
  Actual: true
Expected: false
```

- `EXPECT_*` 失败后**继续执行**，一次能看到两处失败。平时用它。
- `ASSERT_*` 失败后**离开这个测试**。后面的代码依赖这个条件时用它，例如先确认不为空，再访问第一个元素。它展开后是 `return;`，所以只能用在返回 `void` 的函数里。
- 后面可以用 `<<` 接一段说明。

其他常用的写法：

| 写法 | 用途 |
|---|---|
| `EXPECT_FLOAT_EQ(a, b)`、`EXPECT_NEAR(a, b, 1e-5)` | 比较浮点数，允许误差 |
| `EXPECT_THROW(f(), std::runtime_error)` | 期望抛出这个类型的异常 |
| `TEST_F(Buffer, Name)` | 每个测试开始前，新建一个 `Buffer` 对象，在它的 `SetUp()` 里做准备 |
| `TEST_P(Sizes, Name)` | 同一个测试，换几组参数各跑一次 |

Table: 其他常用的断言和测试写法

> [!NOTE] Java 经验参照：gtest 与 JUnit
> `TEST` 对应一个 `@Test` 方法，`TEST_F` 对应带 `@BeforeEach` 的测试类，`TEST_P` 对应 `@ParameterizedTest`，`EXPECT_THROW` 对应 `assertThrows`。JUnit 的断言失败就抛异常、结束测试，相当于 `ASSERT_*`；`EXPECT_*` 相当于放在 `assertAll` 里。

### 5. 参数里有逗号就编不过

```cpp title="comma.cpp"
template <class A, class B> int pick(int x) { return x; }
TEST(Comma, Bad) { EXPECT_EQ(pick<int, int>(1), 1); }
```

```text title="g++ 的报错"
comma.cpp:3:50: error: macro ‘EXPECT_EQ’ passed 3 arguments, but takes just 2
```

`EXPECT_EQ` 是宏，预处理器不认识模板，看到逗号就切开，两个参数变成了三个（[《宏与静态注册（上）》](/cpp-macros-part-1-preprocessor-and-torch-check.html)）。加一层括号：`EXPECT_EQ((pick<int, int>(1)), 1)`。

## 三、测引用计数与析构

### 1. 让析构留下记录

`add` 有返回值，可以直接比较。引用计数要保证的是「对象在该销毁的时候销毁，而且只销毁一次」，没有返回值可以看。办法是写一个小类，让它在析构时留下记录：

```cpp title="mini-c10：test/intrusive_ptr_test.cpp（节选）"
// 析构时把计数器加一：不用看内部状态，就知道对象有没有被销毁、销毁了几次
struct Counted : intrusive_ptr_target {
  int* destroyed;
  explicit Counted(int* d) : destroyed(d) {}
  ~Counted() override { ++*destroyed; }
};

TEST(IntrusivePtr, CopySharesTheObject) {
  int destroyed = 0;
  auto p = make_intrusive<Counted>(&destroyed);
  {
    auto q = p;
    EXPECT_EQ(q.get(), p.get());
    EXPECT_EQ(p.use_count(), 2u);
  }
  EXPECT_EQ(p.use_count(), 1u);
  EXPECT_EQ(destroyed, 0);
}
```

`destroyed` 是测试函数里的变量，对象销毁之后它还在，可以放心地读。内层的花括号制造了一个作用域，`q` 在 `}` 处析构，时间是确定的，所以能断言「到这一行为止，还没有销毁」。

开头漏掉的那个 `retain()`，会让每一步的数字变成这样：

![同一个测试，在正确的实现和漏掉 retain 的实现下，每一步的计数和析构次数](/img/in-post/cpp-toolchain-part-3-tests-and-static-analysis-copy-count.svg)

拷贝之后计数应该是 2，实际是 1，第一条断言就失败了。

### 2. PyTorch 的 `intrusive_ptr_test.cpp`

PyTorch 用同样的办法测 `c10::intrusive_ptr`。`c10/test/util/intrusive_ptr_test.cpp` 有 3500 多行、325 个测试，其中 172 个测的是 `weak_intrusive_ptr`。

**记录析构的类**，用两个布尔值：

```cpp title="c10/test/util/intrusive_ptr_test.cpp（节选）"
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
  // ... 两个 bool* 成员
};
```

要两个，是因为还有弱引用时，最后一个强引用消失，只释放资源，对象本身要等弱引用也没了才析构（[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)）。这两件事分开记，才能分开测。

**测试的名字写成一句话**，前提、动作、结果：

```cpp title="同一个文件（节选）"
TEST(IntrusivePtrTest, givenValidPtr_whenMoveAssigning_thenOldInstanceInvalid) {
  intrusive_ptr<SomeClass> obj1 = make_intrusive<SomeClass>();
  intrusive_ptr<SomeClass> obj2 = make_intrusive<SomeClass>();
  obj2 = std::move(obj1);
  // NOLINTNEXTLINE(clang-analyzer-cplusplus.Move,bugprone-use-after-move)
  EXPECT_FALSE(obj1.defined());
}
```

每个测试只查一件事，失败时看名字就知道坏了什么。「新指针指向原来的对象」是另一个测试。

**`release()` 和 `reclaim()` 交接所有权**，Python 绑定靠它把对象交出去再拿回来：

```cpp title="同一个文件（节选）"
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

`inner` 交出引用之后就空了，离开作用域不会释放；`outer` 接手，到它离开时才析构。

还有三处值得留意：

- **被测的头文件写在第一行**，在 gtest 之前。如果 `intrusive_ptr.h` 漏了某个 `#include`，这里立刻编不过，不会被 gtest 带进来的头文件掩盖。
- **自己赋值给自己也要测**：`obj1 = std::move(obj1);`。正常代码不会这样写，编译器还会警告，所以文件开头用 `#pragma GCC diagnostic ignored "-Wself-move"` 关掉了这条警告。但在模板和容器里它可能间接发生，`intrusive_ptr` 保证了结果不变，这个测试守住这条保证。
- **同一个测试，两种构建期待相反的结果**：

```cpp title="同一个文件：栈上的对象不能 reclaim（节选）"
TEST(WeakIntrusivePtrTest, givenStackObject_whenReclaimed_thenCrashes) {
  // This would cause very weird bugs on destruction.
  // Better to crash early on creation.
  SomeClass obj;
  weak_intrusive_ptr<SomeClass> ptr = make_invalid_weak<SomeClass>();
#ifdef NDEBUG
  EXPECT_NO_THROW(ptr = weak_intrusive_ptr<SomeClass>::reclaim(&obj));
#else
  EXPECT_ANY_THROW(ptr = weak_intrusive_ptr<SomeClass>::reclaim(&obj));
#endif
}
```

`reclaim` 只能接收 `release()` 交出来的指针，`obj` 在栈上，计数从来没有加过。Debug 版有断言，会抛异常；Release 版定义了 `NDEBUG`，断言不存在，不会报错。**很多检查只在 Debug 版里有，测试时要知道跑的是哪一种**。

最后，编译期就能确定的事，用 `static_assert`，不满足就编不过，不用等到运行：

```cpp title="同一个文件（节选）"
static_assert(
    std::is_same_v<SomeClass, intrusive_ptr<SomeClass>::element_type>,
    "intrusive_ptr<T>::element_type is wrong");
```

### 3. PyTorch 的 C++ 测试放在哪里

| 目录 | 测什么 | 编成什么 |
|---|---|---|
| `c10/test/` | `c10`：`intrusive_ptr`、`ArrayRef`、`SmallVector`、异常等 | 每个 `*_test.cpp` 一个程序，名字加前缀 `c10_` |
| `aten/src/ATen/test/` | ATen：`Tensor`、`IValue`、`TensorIterator`、CUDA 的分配器等 | 每个文件一个程序，CPU 和 CUDA 分两组 |
| `test/cpp/` | `torch/csrc`：C++ 前端、JIT、分布式、profiler 等 | 大多一个子目录一个程序，例如 `test_api`、`test_jit` |

Table: PyTorch 的三处 C++ 测试

`c10/test/CMakeLists.txt` 很短，可以直接照着写：

```cmake title="c10/test/CMakeLists.txt（节选）"
file(GLOB_RECURSE C10_ALL_TEST_FILES CONFIGURE_DEPENDS *_test.cpp)
if(BUILD_TEST)
  foreach(test_src ${C10_ALL_TEST_FILES})
    get_filename_component(test_file_name ${test_src} NAME_WE)
    set(test_name "c10_${test_file_name}")
    add_executable(${test_name} "${test_src}")
    # ...
    target_link_libraries(${test_name} ${C10_LIB} gmock gtest gtest_main)
    add_test(NAME ${test_name} COMMAND $<TARGET_FILE:${test_name}>)
    # ...
  endforeach()
endif()
```

- 按文件名找：以 `_test.cpp` 结尾就会被编译，不用改清单。`CONFIGURE_DEPENDS` 让每次构建时重新找一遍，新加的文件不用手动重新配置。
- 一个文件一个程序：一个崩了，不影响其他的。代价是要链接几十次，所以日常开发常用 `BUILD_TEST=0` 关掉（[上篇](/cpp-toolchain-part-1-build.html)）。

同一个 `CMakeLists.txt` 里还有一个不做任何断言的测试，`c10_cpp17_header_build_test`。它只是包含一批 `c10` 的头文件，能编过就算通过，防的是头文件里用了下游编译器不支持的写法。

加一个测试的过程：写 `c10/test/util/foo_test.cpp`，打开 `BUILD_TEST` 构建，然后只编、只跑这一个：

```bash title="只编译并运行一个 C++ 测试"
cd build && ninja bin/c10_foo_test && ./bin/c10_foo_test
```

CI 用 `python test/run_test.py --cpp -i cpp/test_api` 这样的命令来跑 C++ 测试，和 Python 测试共用一套调度和重试。

### 4. 什么用 gtest，什么用 pytest

PyTorch 的绝大部分测试是用 Python 写的。只看一条：**从 Python 能观察到的，用 Python 测；观察不到的，用 gtest**。

| 用 Python 测 | 用 gtest 测 |
|---|---|
| 算子的数值对不对，梯度对不对 | Python 看不到的类型：`intrusive_ptr`、`SmallVector`、`DispatchKeySet` |
| 序列化、分布式、`torch.compile` 这样的完整流程 | 只在 C++ 里才有的行为：移动之后原对象是否为空、对象何时析构 |
| 用户报告的错误，复现代码本来就是 Python | C++ 接口本身，例如 `torch::nn::Linear` |

Table: 两种测试的分工

Python 测试更便宜：不用编译，有 NumPy 可以对照，有现成的工具换各种 dtype、形状和设备。所以写一个新算子，在 Python 里测就够了，不用给 kernel 单独写 gtest。改了 `c10::SmallVector` 怎样扩容，只有 gtest 能测到。

vLLM 自己的 C++ 代码不多，主要是给 PyTorch 注册的算子，都从 Python 测，没有 gtest。

## 四、clang-format 与 clang-tidy

### 1. clang-format：格式不用讨论

它只改空格、换行和 `#include` 的顺序，不改代码的含义。用 PyTorch 的配置处理一段乱写的代码：

<div class="code-tabs" data-labels="改前|改后" markdown="1">

```cpp title="改前"
#include <vector>
#include "c10/core/Device.h"
#include <c10/util/ArrayRef.h>
template<typename T> T* find(std::vector<T> &v,const T &x){
    for(auto& e:v){ if(e==x) return &e; }
    return nullptr;
}
class Pool { public: Pool(int n): size_(n) {}
  void allocate_with_alignment(int bytes, int alignment, bool zero_fill, const char *name);
  private: int size_; };
```

```cpp title="改后"
#include <c10/util/ArrayRef.h>

#include <vector>

#include "c10/core/Device.h"
template <typename T>
T* find(std::vector<T>& v, const T& x) {
  for (auto& e : v) {
    if (e == x)
      return &e;
  }
  return nullptr;
}
class Pool {
 public:
  Pool(int n) : size_(n) {}
  void allocate_with_alignment(
      int bytes, int alignment, bool zero_fill, const char* name);

 private:
  int size_;
};
```

</div>

规则写在工程根目录的 `.clang-format` 里。对照上面的结果，看懂主要的几条：

| 配置 | 效果 |
|---|---|
| `IndentWidth: 2`、`ColumnLimit: 80` | 缩进两格，每行最多 80 列 |
| `PointerAlignment: Left` | 写 `T* p`，不写 `T *p` |
| `AlwaysBreakTemplateDeclarations: true` | `template <…>` 单独一行 |
| `AccessModifierOffset: -1` | `public:` 比成员少缩进一格，前面只有一个空格 |
| `AlignAfterOpenBracket: AlwaysBreak`<br/>`BinPackParameters: false` | 参数一行放不下就换行；换行后仍放不下，就一个参数一行 |
| `IncludeCategories` | `#include` 分三组：带 `.h` 的尖括号、标准库、其他 |

Table: PyTorch 的 .clang-format 里影响最大的几条

`.clang-format` 里的 `Standard: c++17` 只告诉它按哪个版本的语法来读代码，和编译时用哪个标准无关。

常用的两种用法：

```bash title="改文件，或者只检查"
clang-format -i file.cpp                   # 直接改文件；编辑器可以设成保存时自动执行
clang-format --dry-run --Werror file.cpp   # 只检查，不合格就返回非零，CI 用
```

**宏会让它看不懂。** 一个宏调用后面没有分号，它就以为语句还没结束，把下一行接了上来：

```cpp title="格式化之后：两行变成一行"
C10_DEFINE_bool(use_cache, true, "enable the cache") int x = 1;
```

把宏的名字写进配置的 `StatementMacros`，它就知道这是一条完整的语句。PyTorch 的配置里列了十几个这样的宏。

vLLM 的配置更短，以 Google 风格为底，同样是两格缩进、80 列。它关掉了 `#include` 排序，注释里写明排序会引入错误：有些头文件必须按特定的顺序包含。

### 2. clang-tidy：读懂报告

clang-tidy 会真正地解析代码，查出可疑的写法。对这个文件：

```cpp title="tidy.cpp"
// 按值传进来，又只读：每次调用拷贝一整个 Request
size_t length(Request r) { return r.tokens.size(); }

size_t total(const std::vector<Request>& batch) {
  size_t n = 0;
  for (auto r : batch) n += length(r);          // 每一轮拷贝一个 Request
  return n;
}

std::string submit(std::vector<Request>& queue, Request r) {
  queue.push_back(std::move(r));
  return r.prompt;                              // r 已经被移走了
}

int* find(std::vector<int>& v, int x) {
  for (int& e : v)
    if (e == x) return &e;
  return NULL;
}

int first(const int* p) {
  int buf[4];
  if (p != NULL) buf[0] = *p;
  return buf[0];                                // p 是空指针时，buf[0] 没有写过
}
```

它报了七条，每条末尾的方括号里是检查的名字：

```text title="clang-tidy 的输出（裁短）"
tidy.cpp:11:23: warning: the parameter 'r' is copied for each invocation but only used as a const reference; consider making it a const reference [performance-unnecessary-value-param]
tidy.cpp:15:13: warning: loop variable is copied but only used as const reference; consider making it a const reference [performance-for-range-copy]
tidy.cpp:21:10: warning: 'r' used after it was moved [bugprone-use-after-move]
tidy.cpp:20:9: note: move occurred here
tidy.cpp:27:10: warning: use nullptr [modernize-use-nullptr]
tidy.cpp:31:3: warning: do not declare C-style arrays, use 'std::array' instead [cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays]
tidy.cpp:32:12: warning: use nullptr [modernize-use-nullptr]
tidy.cpp:33:3: warning: Undefined or garbage value returned to caller [clang-analyzer-core.uninitialized.UndefReturn]
tidy.cpp:32:7: note: Assuming 'p' is equal to NULL
tidy.cpp:32:3: note: Taking false branch
```

名字的第一段是分组，看它就知道有多严重：

| 分组 | 查什么 | 上面的例子 |
|---|---|---|
| `bugprone-` | 多半是真的错误 | 移走之后又用了 |
| `clang-analyzer-` | 沿着不同的分支推演，找出错的路径 | `p` 为空时，读了没有写过的 `buf[0]` |
| `performance-` | 多余的拷贝 | 按值传参，循环里按值取元素 |
| `modernize-` | 有更新、更安全的写法 | `NULL` 换成 `nullptr` |
| `cppcoreguidelines-` | C++ Core Guidelines 里的规范 | 不用 C 数组<br/>另外常见的一条：写了析构函数，却没写拷贝和移动（[《对象与所有权（上）》](/cpp-objects-and-ownership-part-1-values-references-copy-move.html)的 Rule of Five） |
| `readability-` | 可读性 | |

Table: clang-tidy 的检查分组

`clang-analyzer` 的那条，`note` 给出了出错的过程：假设 `p` 为空，走了 `if` 不成立的分支，然后返回了没有写过的值。中篇讲过，MSan 要运行到这条路径才能发现，这里不用运行。

简单的问题它能自己改，加上 `--fix`：

```diff title="clang-tidy --fix 的结果（节选）"
-size_t length(Request r) { return r.tokens.size(); }
+size_t length(const Request& r) { return r.tokens.size(); }
-  for (auto r : batch) n += length(r);
+  for (const auto& r : batch) n += length(r);
-  return NULL;
+  return nullptr;
```

`submit` 里移走之后又用的错误，它只报告，不会改，因为有不止一种改法：先取出 `prompt` 再移动，或者从 `queue` 的最后一个元素里取。

### 3. `NOLINT`：写给 clang-tidy 看的

有些代码违反了规则，但就是要这样写。例如测试里要确认移走之后对象为空，就必须在移走之后再用一次。用注释告诉 clang-tidy 跳过：

```cpp title="nolint.cpp（节选）"
std::string b = std::move(a);
// NOLINTNEXTLINE(bugprone-use-after-move)
return a.empty();
```

| 写法 | 范围 |
|---|---|
| `// NOLINTNEXTLINE(名字)` | 下一行 |
| `// NOLINT(名字)` | 这一行 |
| `// NOLINTBEGIN(名字)` 到 `// NOLINTEND(名字)` | 中间的所有行 |

Table: 三种跳过检查的注释

一定要写上检查的名字。只写 `// NOLINT`，这一行所有的检查都关掉了，以后出现别的问题也看不到。

现在能看懂开头那段代码了：`x[3]` 是 C 数组，规范建议换成 `std::array`；但这里就是要故意越界，所以跳过这两条检查。它们其实是同一条规则，登记在两个分组下，所以要写两个名字。

### 4. PyTorch 打开了哪些检查

clang-tidy 21 有 582 条检查，全部打开没法用。PyTorch 的 `.clang-tidy` 先打开整个分组，再逐条关掉不适合的：

```yaml title=".clang-tidy（节选）"
Checks: '
bugprone-*,
-bugprone-easily-swappable-parameters,
-bugprone-macro-parentheses,
...
cppcoreguidelines-*,
-cppcoreguidelines-pro-bounds-pointer-arithmetic,
-cppcoreguidelines-pro-type-reinterpret-cast,
...
modernize-*,
-modernize-use-auto,
-modernize-use-ranges,
...
performance-*,
...
'
HeaderFilterRegex: '^(aten/|c10/|torch/).*$'
WarningsAsErrors: '*'
```

前面带 `-` 的是关掉的。关掉的原因大致有三种：

- **写 kernel 离不开的**：指针运算、`reinterpret_cast`、C 数组的下标访问。
- **报告太多的**：`easily-swappable-parameters` 认为相邻的两个同类型参数容易传反，而算子的签名几乎都是 `(const Tensor& self, const Tensor& other)`。
- **要求 C++20 的**：文件开头的注释写着，有些内部构建还停在 C++17，所以关掉 `modernize-use-ranges` 这几条。

`HeaderFilterRegex` 表示也检查自己的头文件，不检查第三方的；`WarningsAsErrors: '*'` 表示任何一条报告都算失败。

clang-tidy 要解析代码，就要知道每个文件的编译选项，也就是[上篇](/cpp-toolchain-part-1-build.html)讲的 `compile_commands.json`。所以要先构建一次再跑它，PyTorch 有很多头文件是构建时才生成的。clangd 里也集成了 clang-tidy，读同一份 `.clang-tidy`，在编辑器里写代码时就能看到报告。

### 5. lintrunner：一条命令跑完所有检查

除了这两个工具，PyTorch 还有几十种检查，由 **lintrunner** 统一调度。它读 `.lintrunner.toml`，只检查改动过的文件：

```bash title="PyTorch 的 lint"
lintrunner init    # 第一次：下载固定版本的工具
lintrunner         # 检查改动过的文件
lintrunner -a      # 检查，并自动改掉能改的
```

工具的版本是固定的，v2.14.0 用 clang-format 19.1.4 和 clang-tidy 21.1.0。同一份配置，不同版本的 clang-format 排出来可能不一样，固定版本，大家的结果才一致。

clang-format 也没有覆盖整个仓库：`c10/`、`torch/csrc/` 全部检查，`aten/src/ATen/native/` 下只列了一部分文件。老代码从来没有统一格式化过，一次全改，`git blame` 查到的就都是这次格式化，所以只能逐个目录推进。`dlpack.h` 这类从别的项目拷来的头文件也排除在外，保持原样，方便以后更新。

很多检查只是一条正则表达式，把团队的约定变成了规则：

| 名字 | 不许写 | 应该写 |
|---|---|---|
| `INCLUDE` | `#include "…"` | `#include <…>` |
| `PYBIND11_INCLUDE` | 只包含 `<pybind11/…>` | 同时包含 `<torch/csrc/utils/pybind.h>`，`Tensor` 等类型的转换在里面 |
| `RAWCUDA`、`RAWCUDADEVICE` | 直接调用 `cudaStreamSynchronize`、`cudaSetDevice` | 用 `at::cuda`、`c10::cuda` 的封装 |
| `C10_UNUSED`、`C10_NODISCARD` | 这两个旧宏 | `[[maybe_unused]]`、`[[nodiscard]]` |
| `TEST_HAS_MAIN` | Python 测试文件结尾没有调用 `run_tests()` | 加上，否则直接运行这个文件，什么都不会测 |

Table: .lintrunner.toml 里的几条约定

想知道一个项目有哪些不成文的规矩，读这个文件最快。vLLM 用 pre-commit 做同样的事，提交时自动运行，C++ 和 CUDA 代码只跑 clang-format。

## 五、mini-c10：两组测试

### 1. 加进工程

在 `CMakeLists.txt` 末尾加一段，默认不打开，因为要下载 gtest：

```cmake title="CMakeLists.txt（新增部分）"
option(BUILD_TEST "Build the tests, downloads googletest" OFF)

# ---- 5. 测试：每个 test/*_test.cpp 编成一个程序 ----
if(BUILD_TEST)
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz)
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  foreach(name intrusive_ptr_test dispatcher_test)
    add_executable(${name} test/${name}.cpp)
    target_link_libraries(${name} PRIVATE minic10 GTest::gtest_main)
    add_test(NAME ${name} COMMAND ${name})
  endforeach()
endif()
```

### 2. 引用计数一组，Dispatcher 一组

每个测试上面写一行注释，说明它防的是哪一种错：

```cpp title="test/intrusive_ptr_test.cpp（节选）"
// 防止：移动也加了计数，对象永远不释放
TEST(IntrusivePtr, MoveKeepsTheCount) {
  int destroyed = 0;
  {
    auto p = make_intrusive<Counted>(&destroyed);
    auto q = std::move(p);
    EXPECT_FALSE(p.defined());
    EXPECT_EQ(q.use_count(), 1u);
  }
  EXPECT_EQ(destroyed, 1);
}

// 防止：计数不是原子的，多线程下加丢了
TEST(IntrusivePtr, CopiesFromManyThreads) {
  int destroyed = 0;
  {
    auto p = make_intrusive<Counted>(&destroyed);
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i) {
      threads.emplace_back([p] {
        for (int k = 0; k < 10000; ++k) auto q = p;
      });
    }
    for (std::thread& t : threads) t.join();
    EXPECT_EQ(p.use_count(), 1u);
  }
  EXPECT_EQ(destroyed, 1);
}
```

```cpp title="test/dispatcher_test.cpp（节选）"
// 防止：注册代码被链接器丢掉
TEST(Dispatcher, OperatorsAreRegisteredBeforeMain) {
  EXPECT_NO_THROW(Dispatcher::singleton().findOp("add"));
  EXPECT_NO_THROW(Dispatcher::singleton().findOp("mul"));
  EXPECT_THROW(Dispatcher::singleton().findOp("no_such_op"), Error);
}

TEST(Dispatcher, MetaInputOnlyComputesTheShape) {
  Tensor m = empty_meta({8, 16}, ScalarType::Float);
  Tensor c = add(m, m);
  EXPECT_EQ(c.key(), DispatchKey::Meta);
  EXPECT_EQ(c.numel(), 128);
}

// 防止：boxed 和 unboxed 两条路径算出不同的结果
TEST(Dispatcher, BoxedCallGivesTheSameResult) {
  Tensor a = full({4}, 3), b = full({4}, 2);
  Stack stack{a, b};
  Dispatcher::singleton().callBoxed(Dispatcher::singleton().findOp("mul"), stack);
  ASSERT_EQ(stack.size(), 1u);
  EXPECT_FLOAT_EQ(std::get<Tensor>(stack[0]).data_ptr<float>()[0], mul(a, b).data_ptr<float>()[0]);
}

// 防止：形状不匹配时越界读，而不是报错
TEST(Dispatcher, ShapeMismatchThrows) {
  EXPECT_THROW(add(full({2}, 1), full({3}, 1)), Error);
}
```

`OperatorsAreRegisteredBeforeMain` 里没有调用任何注册函数，也没有包含 `add.cpp`。它能通过，说明注册在 `main` 之前就完成了。如果把 `minic10` 改成静态库，`add.cpp` 没有人引用，会被链接器丢掉，失败的就是它。

```text title="ctest 的输出"
1/2 Test #1: intrusive_ptr_test ...............   Passed    0.00 sec
2/2 Test #2: dispatcher_test ..................   Passed    0.00 sec

100% tests passed out of 2
```

### 3. 故意改错，看测试有没有用

全部通过只说明现在是对的。测试能不能拦住将来的错误，要把实现故意改错，看它会不会失败。改五处，每次只改一处：

| 改了什么 | 怎么改的 |
|---|---|
| 拷贝不加计数 | 拷贝构造函数里去掉 `retain()` |
| 移动也加计数 | 移动构造函数里多一个 `retain()` |
| 计数非原子 | `fetch_add(1)` 改成先 `load()` 再 `store()` |
| Meta 填错 | 注册时，Meta 的格子填成 `add_cpu` |
| 去掉形状检查 | 删掉 `check_inputs` 里比较形状的一行 |

Table: 五次故意的改错

![五种改错方式下，十个测试各自通过、失败还是崩溃](/img/in-post/cpp-toolchain-part-3-tests-and-static-analysis-mutations.svg)

竖着看，每一种改错都有测试失败，说明都能拦住。横着看，有三个测试一直通过：这五种改错里没有它们要防的那一种，例如 `OperatorsAreRegisteredBeforeMain` 防的是注册代码被丢掉。

有两处细节：

- **崩溃会连累后面的测试**。Meta 填错时，`add_cpu` 去读 Meta 张量的数据，那是空指针，整个程序退出，后面两个测试没有执行。
- **计数非原子的错误不是每次都会出现**。这里 8 个线程各拷贝一万次，才让它很容易撞上。更可靠的做法是用 TSan 编译这组测试，它不依赖碰巧。

这个办法叫**变异测试**。不必每次都做，写完一个重要的测试之后，手动改错一次，确认它真的会失败，就很有价值。

## 六、三篇合起来：一个改动，从写完到合入

### 1. 八步清单

按成本从低到高，前面的能拦住，就不用等到后面：

| 步骤 | 做什么 | 命令 | 什么时候做 | 讲在哪里 |
|---:|---|---|---|---|
| 1 | 编辑器里没有红线 | clangd，自动 | 一直 | 上篇 |
| 2 | 格式 | `clang-format -i` | 保存时自动 | 本篇 |
| 3 | Debug 版编译，没有新警告 | `cmake --build build-debug` | 每次改完 | 上篇 |
| 4 | 相关的测试 | `ctest`，或 `pytest -k 名字` | 每次改完 | 本篇 |
| 5 | 静态检查 | `clang-tidy`，或 `lintrunner` | 提交前 | 本篇 |
| 6 | ASan + UBSan 版跑同样的测试 | `ctest --test-dir build-asan` | 改了内存、对象生命周期 | 中篇 |
| 7 | TSan 版跑同样的测试 | `ctest --test-dir build-tsan` | 改了多线程代码 | 中篇 |
| 8 | 其他编译器、CUDA 版本、CPU 架构 | CI | 提交后，看结果 | 上篇 |

Table: 一个 C++ 改动从写完到合入

第 6、7 步用的是第 4 步的测试，只是换了一种编译方式。sanitizer 只能检查执行到的代码，**没有测试，sanitizer 也查不出什么**。

### 2. 哪一步能发现哪一类错误

| 错误 | 最早在哪一步发现 | 如果漏掉 |
|---|---|---|
| 类型不对、少了 `#include` | 1 | 第 3 步编译报错 |
| 移走之后又用 | 1 或 5，clang-tidy | 读到空的值，结果不对 |
| 逻辑算错 | 4 | 上线后结果不对 |
| 计数漏加、提前释放 | 4 或 6 | 偶尔崩溃，栈和原因离得很远 |
| 越界一个字节 | 6 | 平时没有现象，换个环境才崩 |
| 数据竞争 | 7 | 偶尔算错，几乎无法重现 |
| 用了新编译器才有的语法 | 8 | 用户编译不过 |
| 用了新 CPU 才有的指令 | 8 | 用户运行时 `Illegal instruction` |

Table: 各类错误最早能在哪一步发现

越靠后发现，越难查。

### 3. 三篇怎样连成一条线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：三篇合起来：一个改动要过三关，出了错就回到上一关
flowchart TB
    A["<b>编出来（上篇）</b><br/>• find_package 找到依赖<br/>• 构建类型决定快，还是好调试<br/>• Ninja 和 ccache 让改一点只等一会儿"]
    B{"跑起来对吗"}
    C["<b>找到那一行（中篇）</b><br/>• 崩了：core dump 和栈<br/>• 没崩：ASan、UBSan、TSan<br/>• 看过程：断点、变量、观察点"]
    D["<b>固定下来（下篇）</b><br/>• 把这次的错误写成测试<br/>• 能不运行就发现的，交给 clang-tidy"]
    E["<b>合入</b><br/>CI 在每一种环境里重跑一遍"]
    A --> B
    B -- "崩了，或者结果不对" --> C
    C -- "修好了" --> D
    B -- "对" --> D
    D -- "以后每次改动都会再跑" --> E
    E -- "下一个改动" --> A
```

- **上篇**决定得到什么样的程序。同一份代码，可以编成 Debug 版、Release 版、ASan 版，后面两篇的工具都建立在「换一种选项再编一份」上。
- **中篇**回答「现在哪里错了」。调试器看一次执行的过程，sanitizer 让隐藏的错误当场报告。
- **下篇**回答「以后还会不会错」。中篇每找到一个错误，就在这里加一个测试；中篇的 sanitizer，也靠这里的测试来触发。

## 七、本文小结

**修好的错误，怎样保证以后不再出现？** 让机器在每次改动后重新检查一遍：

1. **写成测试**。能从 Python 看到的，写 Python 测试；看不到的，写 gtest。对象何时析构，用一个在析构时留下记录的小类来测。
2. **确认测试有用**。把实现改错一次，看它会不会失败。
3. **交给静态检查**。格式用 clang-format，可疑的写法用 clang-tidy，确实要违反规则时写 `NOLINT` 并带上名字。
4. **每次都跑**。放进 CI，不靠人记得。

工具链三篇到这里结束。C++ 的这些工具各自独立，有各自的配置文件，没有一个命令包办一切。遇到陌生的 C++ 工程，先找这几个文件，就知道它怎么工作：

| 文件 | 能看出什么 |
|---|---|
| `CMakeLists.txt` | 有哪些库，依赖什么，有哪些开关 |
| `.clang-format`、`.clang-tidy` | 代码怎么写，哪些写法不允许 |
| `.lintrunner.toml` 或 `.pre-commit-config.yaml` | 提交时会检查什么 |
| `.github/workflows/`、`.ci/` | 支持哪些编译器和平台，测试怎么跑 |
| `CONTRIBUTING.md` | 开发者日常用哪些命令 |

Table: 读一个陌生的 C++ 工程，先看哪些文件

mini-c10 到这里也完整了：有类型、有 `Tensor`、有分发、有 Python 接口，也有构建、测试和检查。整个系列的回顾在[《系列总结与通关自测》](/cpp-for-ai-infra-series-recap-and-self-test.html)。

**配套代码**：例子在 [`cpp-for-ai-infra/17-toolchain-3/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/17-toolchain-3)，在 Linux 上运行 `./run.sh`，需要 CMake、clang-format、clang-tidy，第一次运行会下载 googletest；这一步的 mini-c10 在 [`mini-c10/17-tests/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/mini-c10/17-tests)。

## 八、自测

1. 一个测试先检查 `p` 不是空指针，再检查 `p->x == 5`。两条断言分别用 `EXPECT` 还是 `ASSERT`？

   <details markdown="1"><summary>答案</summary>

   第一条用 `ASSERT_NE(p, nullptr)`，第二条用 `EXPECT_EQ(p->x, 5)`。第一条如果用 `EXPECT`，失败后会继续执行，`p->x` 访问空指针，整个测试程序崩溃，后面的测试都没有结果。

   </details>

2. `EXPECT_EQ(op.call<int, int>(3), 6)` 编译报错，说宏的参数多了。怎样改？

   <details markdown="1"><summary>答案</summary>

   加括号：`EXPECT_EQ((op.call<int, int>(3)), 6)`。预处理器不认识模板，把尖括号里的逗号当成了参数的分隔。

   </details>

3. 给 PyTorch 新增了一个 CPU kernel，要写 gtest 吗？

   <details markdown="1"><summary>答案</summary>

   一般不用。它的行为从 Python 能完全观察到，用 Python 测可以方便地换 dtype 和形状，和 NumPy 或已有的算子对照。

   </details>

4. `for (auto x : batch)`，`batch` 是 `std::vector<Request>`。哪条检查会报告？改成什么？

   <details markdown="1"><summary>答案</summary>

   `performance-for-range-copy`，前提是循环里只读 `x`。改成 `for (const auto& x : batch)`，每一轮就不再拷贝一个 `Request`。

   </details>

5. 所有测试都通过，clang-tidy 也没有报告。还可能有内存错误吗？

   <details markdown="1"><summary>答案</summary>

   可能。越界和 use-after-free 默认不影响结果，普通的测试发现不了；clang-tidy 只能推演出一部分。用 ASan + UBSan 编一份，再跑同样的测试。

   </details>

6. 修好了一个多线程的错误，怎样确认新写的测试真的能拦住它？

   <details markdown="1"><summary>答案</summary>

   把修复撤销，测试应该失败。多线程的错误可能不是每次都出现，用 TSan 编译后再跑，或者加大线程数和次数，用 `--gtest_repeat` 多跑几次。

   </details>

[^q0]: 写一个小类，析构时把测试函数里的一个变量加一。C++ 的析构时间是确定的，用花括号制造作用域，就能断言到某一行为止对象析构了几次。详见[第三章](#三测引用计数与析构)。
[^q1]: 写给 clang-tidy，让它跳过下一行的指定检查。括号里是检查的名字；`avoid-c-arrays` 建议用 `std::array` 代替 C 数组，这里是故意越界，所以跳过。详见[第四章](#四clang-format-与-clang-tidy)。
[^q2]: 每次改完：编译没有新警告，格式化，跑相关的测试。提交前：clang-tidy；改了内存或对象生命周期，加上 ASan + UBSan；改了多线程，加上 TSan。其他编译器和平台交给 CI。详见[第六章](#六三篇合起来一个改动从写完到合入)。
[^q3]: 把它写成测试，并把实现改错一次，确认测试真的会失败；不用运行就能发现的，交给 clang-tidy；然后放进 CI，每次改动都自动重跑。详见[第七章](#七本文小结)。
