---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（11）：并发（上）——线程、thread_local 与 RAII 守卫"
subtitle: "Concurrency, Part 1: Threads, thread_local and RAII Guards"
tags: [C++, AI, AI-Infra]
catalog: true
date: 2026-02-15 12:00:00
updated: 2026-12-30
---

做推理时，几乎人人都写过这一行：

```python title="关掉梯度"
with torch.no_grad():
    y = model(x)
```

它看起来像一个开关：进去时关掉梯度，出来时恢复。如果真是一个全局开关，就有一个问题：一个进程里，一个线程在做推理，另一个线程在训练，前者一进 `with` 块，后者也跟着不记梯度了。

实际上不会。翻开 C++ 源码，这个开关的注释里特意打了一个感叹号：

```cpp title="c10/core/GradMode.h"
// A RAII, thread local (!) guard that enables or disables grad mode upon
// construction, and sets it back to the original value upon destruction.
struct C10_API AutoGradMode {
  AutoGradMode(bool enabled) : prev_mode(GradMode::is_enabled()) {
    GradMode::set_enabled(enabled);
  }
  // ... 四行 = delete
  ~AutoGradMode() {
    GradMode::set_enabled(prev_mode);
  }
  bool prev_mode;
};

struct C10_API NoGradGuard : public AutoGradMode {
  NoGradGuard() : AutoGradMode(/*enabled=*/false) {}
};
```

- `thread local` 是什么？感叹号在提醒什么？[^q0]
- 这个结构体只有构造函数和析构函数，怎么用？为什么不能拷贝？[^q1]
- 如果确实想让它对另一个线程也生效，怎么办？[^q2]

本文要回答的核心问题是：

> **`with torch.no_grad():` 在 C++ 层做了什么？为什么不影响别的线程？[^q3]**

## 一、总览

### 1. 两篇的主线与分工

并发分上下两篇，合起来回答一个问题：**几个线程同时跑 C++ 代码，怎样才不互相干扰？**

两篇按数据归谁来分：

- **上篇：每个线程各有一份**。梯度开关、当前设备都是这样。别的线程看不到，也改不到，所以不用加锁。要解决的是另外两件事：改完怎样恢复，换一个线程怎样带过去。
- **下篇：几个线程共用一份**。任务队列、`Tensor` 的引用计数都是这样。几个线程同时改会出错，要用锁或者原子操作保护。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：并发两篇的主线：先看每个线程各有一份的数据，再看大家共用的数据怎样保护
flowchart TB
    subgraph UP["上篇：每个线程各有一份，不用加锁，只管改完恢复、换线程时带上"]
        direction TB
        A1["<b>thread_local：每个线程一份</b><br/>• 同一个变量名，各线程读写自己的那份<br/>• 新线程从初始值开始，不继承<br/>• 梯度开关、当前设备都存在这里"]
        A2["<b>守卫：改完自动恢复</b><br/>• 构造时记下旧值、写入新值，析构时恢复<br/>• 抛异常也会恢复，可以嵌套<br/>• no_grad、InferenceMode、DeviceGuard"]
        A3["<b>ThreadLocalState：带到另一个线程</b><br/>• 拍快照，传过去，再装上<br/>• at::launch 会带，parallel_for 不带"]
        A1 -- "谁来改，改完怎么恢复" --> A2
        A2 -- "另一个线程也想要" --> A3
    end
    subgraph DOWN["下篇：几个线程共用一份，同时改会出错，要保护"]
        direction TB
        B1["<b>加锁：保护任意多的数据</b><br/>• 不保护，两个线程各加一次，结果会少<br/>• mutex：同一时刻只让一个线程进来<br/>• 条件变量：队列空了就睡着等"]
        B2["<b>原子操作与内存序：只保护一个数</b><br/>• atomic：读、改、写一步完成<br/>• release / acquire：看到标志，就能看到数据<br/>• 引用计数：relaxed 加，acq_rel 减"]
        B3["<b>尽量不共用：算子里的做法</b><br/>• parallel_for：各线程写自己的那一段<br/>• CUDA kernel：各线程向自己的当前 stream 提交"]
        B1 -- "只改一个数，锁太重" --> B2
        B2 -- "回到算子" --> B3
    end
    A3 -- "任务队列、Tensor 没法各有一份" --> B1
    classDef up fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef down fill:#fde7c8,stroke:#c98a00,color:#222
    class A1,A2,A3 up
    class B1,B2,B3 down
```

| 篇 | 回答的问题 | 读完能做的事 |
|---|---|---|
| 上篇（本文） | `torch.no_grad()` 做了什么？为什么不影响别的线程？ | 自己写一个守卫；说清哪些状态会跟到另一个线程，哪些不会 |
| [下篇](/cpp-concurrency-part-2-mutex-atomics-and-memory-order.html) | 几个线程共用一个对象，怎样才不出错？ | 认出数据竞争，知道用锁还是用 `atomic`；看懂引用计数的内存序 |

Table: 并发两篇的分工

### 2. 本篇主线

本篇只需要两个新概念：每个线程各有一份的变量，和离开作用域时自动恢复的对象。把它们放在一起，就是 `no_grad` 的全部机制。PyTorch 里还有十几个类似的开关，做法都一样。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：本篇主线：先备齐两个零件，再用它们解释 no_grad，最后看同样的写法用在哪里
flowchart TB
    subgraph PART["准备两个零件：每个线程一份的变量，会自动恢复的守卫（第二至四章）"]
        direction TB
        C2["<b>std::thread（第二章）</b><br/>• 启动一个线程，用 join 等它结束<br/>• 忘了 join，程序直接终止<br/>• 参数是拷贝进去的，要引用就写 std::ref"]
        C3["<b>thread_local（第三章）</b><br/>• 同一个名字，每个线程一份数据<br/>• 新线程从初始值开始<br/>• PyTorch 里哪些状态是这样存的"]
        C4["<b>守卫（第四章）</b><br/>• 构造时记下旧值、写入新值，析构时恢复<br/>• 两个常见错误：没起名字、恢复成固定的值<br/>• 为什么禁止拷贝和移动"]
        C2 -- "几个线程用同一个变量名" --> C3
        C3 -- "改完要恢复" --> C4
    end
    subgraph ANSWER["用两个零件解释 no_grad：为什么不影响别的线程，怎样带过去（第五、六章）"]
        direction TB
        C5["<b>torch.no_grad() 的完整链路（第五章）</b><br/>• 写：从 with 语句到一个 thread_local 变量<br/>• 读：算子靠它决定要不要建反向图<br/>• 影响谁，不影响谁"]
        C6["<b>ThreadLocalState（第六章）</b><br/>• 拍快照，传过去，再装上<br/>• 真实的快照里有哪些状态<br/>• 哪些地方会自动带，哪些不会"]
        C5 -- "想让它在另一个线程生效" --> C6
    end
    subgraph SAME["同样的写法还管着什么：分发用的 key、当前设备（第七、八章）"]
        direction TB
        C7["<b>LocalDispatchKeySet（第七章）</b><br/>• 用守卫排除一组 key，分发时跳过<br/>• InferenceMode：一次改两份状态<br/>• 进阶：为什么存成异或"]
        C8["<b>DeviceGuard（第八章）</b><br/>• 切换当前设备，离开时切回<br/>• 两层设计：设备类型何时才知道<br/>• CUDAStreamGuard：设备和 stream 一起切"]
        C7 --> C8
    end
    C9["<b>mini-c10（第九章）</b><br/>• 写出 GradMode 和 NoGradGuard<br/>• 验证两个线程互不影响"]
    C4 -- "零件齐了" --> C5
    C6 -- "PyTorch 还有哪些守卫" --> C7
    C8 -- "自己写一遍" --> C9
    classDef base fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef key fill:#fde7c8,stroke:#c98a00,color:#222
    class C2,C3,C4,C7,C8,C9 base
    class C5,C6 key
```

**说明**：

- **`std::thread`**：先会启动一个线程，后面的例子都要用（[第二章](#二stdthread启动一个线程)）。
- **`thread_local`**：同一个变量名，每个线程看到的是自己那一份（[第三章](#三thread_local每个线程一份)）。
- **守卫**：六行代码，也是最容易写错的地方（[第四章](#四守卫进入时改离开时恢复)）。
- **`no_grad` 的链路**：回答核心问题（[第五章](#五torchno_grad-的完整链路)）。
- **`ThreadLocalState`**：新线程不会继承这些状态，要手动带过去（[第六章](#六threadlocalstate把状态带到另一个线程)）。
- **分发时跳过哪些 key**：自动求导的 kernel 靠它避免再次进入自己（[第七章](#七localdispatchkeyset分发时跳过哪些-key)）。
- **当前设备与 stream**：同一种守卫，管的是 GPU 的状态（[第八章](#八deviceguard切换当前设备与-stream)）。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 两篇的主线与分工<br/>本篇主线与章节安排 |
| 二 | `std::thread` | 启动和等待<br/>忘了 `join`<br/>参数按值拷贝 |
| 三 | `thread_local` | 每个线程一份<br/>PyTorch 里有哪些 |
| 四 | 守卫 | 六行的例子<br/>两个常见错误<br/>真实的 `NoGradGuard` |
| 五 | `torch.no_grad()` | 从 Python 到 C++ 变量<br/>算子怎样读它<br/>影响谁、不影响谁 |
| 六 | `ThreadLocalState` | 拍快照，传过去，装上 |
| 七 | `LocalDispatchKeySet` | 排除一组 key<br/>`InferenceMode`<br/>为什么存成异或（进阶） |
| 八 | `DeviceGuard` | 用法<br/>两层设计<br/>stream 一起切 |
| 九 | mini-c10 | `GradMode` 与 `NoGradGuard` |
| 十 | 本文小结 | 核心问题的答案、配套代码 |
| 十一 | 自测 | 六道题 |

Table: 本文的章节安排

## 二、`std::thread`：启动一个线程

### 1. 启动和等待

```cpp title="ex01_thread.cpp"
#include <cstdio>
#include <functional>
#include <thread>

void work(int copy, int& ref) {
  copy += 10;
  ref += 10;
  std::printf("in the thread: copy=%d ref=%d\n", copy, ref);
}

int main() {
  int a = 1, b = 1;
  // !ref start
  std::thread t(work, a, std::ref(b));   // 创建出来就开始运行
  // !ref join
  t.join();                              // 等它运行完
  std::printf("in main:       a=%d b=%d\n", a, b);
}
```

```bash title="编译时加上 -pthread"
c++ -std=c++20 -pthread ex01_thread.cpp -o ex01 && ./ex01
```

```text title="输出"
in the thread: copy=11 ref=11
in main:       a=1 b=11
```

- [创建 `std::thread`](#start)：第一个参数是要运行的函数，后面是传给它的参数。对象创建好，线程就已经在跑了。
- [`t.join()`](#join)：等这个线程运行完，再往下走。
- **参数是拷贝进去的**：`a` 被复制了一份，线程里改的是副本，所以 `main` 里还是 1。要让线程改到 `b` 本身，得写 `std::ref(b)`。

为什么默认拷贝？线程可能比启动它的函数活得更久。如果默认传引用，函数返回后局部变量就没了，线程手里剩下的是悬空引用。拷贝一份，这个问题就不存在。用了 `std::ref`，或者 lambda 用 `[&]` 捕获，就要自己保证：**线程结束之前，被引用的变量不能先消失**。

### 2. 忘了 `join`

```cpp title="ex02_no_join.cpp"
int main() {
  std::thread t([] {});
  std::puts("end of main");
}                                        // t 在这里析构，还没有 join
```

```text title="输出（macOS）"
end of main
libc++abi: terminating
```

线程里什么都没做，程序却被终止了。原因在 `t` 的析构函数：对象要析构，线程却没有人等过，C++ 认为这是错误，直接结束整个进程。Linux 上的提示是 `terminate called without an active exception`。

看到这两句提示，先查有没有哪个 `std::thread` 忘了 `join()`。也可以用 `t.detach()` 让线程自己跑，不再管它，但那样就没有办法知道它什么时候结束，PyTorch 很少这样写。

> [!NOTE] C++20 的 jthread
> `std::jthread` 会在析构时自动 `join`，不会忘。PyTorch v2.14.0 已经要求 C++20，但源码里大多仍是手写 `join()`，读代码时两种都会遇到。

> [!NOTE] Java 经验参照：线程对象不能随手丢掉
> Java 的 `Thread` 要调用 `start()` 才运行，之后把引用丢掉也没关系。`std::thread` 创建出来就运行，对象消失之前必须 `join()` 或 `detach()`。

### 3. 少写了 `std::ref`

函数的参数是引用，传的时候忘了 `std::ref`：

```cpp title="ex03_missing_ref_err.cpp"
void work(int& n) { ++n; }

int main() {
  int n = 0;
  std::thread t(work, n);                // 少了 std::ref
  t.join();
}
```

```text title="Apple clang 14 的报错（节选，路径已缩短）"
thread:287:5: error: attempt to use a deleted function
    _VSTD::__invoke(_VSTD::move(_VSTD::get<1>(__t)), ...);
...
ex03_missing_ref_err.cpp:7:15: note: in instantiation of function template
specialization 'std::thread::thread<void (&)(int &), int &, void>' requested here
  std::thread t(work, n);                // 少了 std::ref
              ^
```

报错的位置在标准库里，和[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)里讲过的一样：往下找，直到出现自己的文件名。第 7 行就是要改的地方。

## 三、`thread_local`：每个线程一份

### 1. 同一个名字，两份数据

```cpp title="ex04_thread_local.cpp"
#include <cstdio>
#include <thread>

int shared = 0;                          // 全进程一份
thread_local int mine = 0;               // 每个线程一份

void add(const char* name) {
  ++shared;
  ++mine;
  std::printf("%s: shared=%d mine=%d\n", name, shared, mine);
}

int main() {
  add("main  ");
  add("main  ");
  std::thread worker([] { add("worker"); });
  worker.join();
  add("main  ");
}
```

```text title="输出"
main  : shared=1 mine=1
main  : shared=2 mine=2
worker: shared=3 mine=1
main  : shared=4 mine=3
```

`shared` 接着往上加，`mine` 在 `worker` 里又从 1 开始。`mine` 这个名字在每个线程里对应不同的内存：

- 新线程第一次用到它时，得到的是**初始值**，不是启动它的那个线程当时的值。
- 线程结束时，它的那一份随之销毁。
- 只有自己能碰到自己那一份，所以不用加任何保护。

用起来和普通变量完全一样，`thread_local` 只写在定义的地方。它也可以写在函数里，或者写在类的 `static` 成员前面，含义不变。这样的存储叫**线程局部存储**，常缩写为 TLS（Thread-Local Storage）。

> [!NOTE] Java 经验参照：ThreadLocal
> 目的一样，用法不同。Java 的 `ThreadLocal<T>` 是一个对象，要通过 `get()` 和 `set()` 读写；C++ 的 `thread_local` 是变量的一种存放方式，直接读写就行。有一点两边相同：线程池里的线程一直活着，上一个任务留下的值，下一个任务会看到。Java 靠任务结束时调用 `remove()`，C++ 靠下一章的守卫。

> [!NOTE] 读源码时会碰到的平台差异
> - **访问的开销**：和普通变量差不多。但如果变量定义在另一个动态库里，每次访问可能要调一次 `__tls_get_addr`。所以有的守卫会把 TLS 变量的地址存成一个指针 `tls_`，只查一次。
> - **Windows**：`thread_local` 变量不能从动态库里导出，只能导出一个读取它的函数。`LocalDispatchKeySet.h` 里的 `#if defined(_MSC_VER)` 就是为此写的。
> - **`C10_DEFINE_TLS_static`**：老版 Android 不支持 `thread_local`，这个宏在那里换成另一种实现，在别处就是 `thread_local`。

### 2. PyTorch 里有哪些

「梯度要不要记」这个开关，只应该影响写了 `with` 的那段代码，而一段代码总是在某一个线程上执行。所以把开关做成每个线程一份，正好合适。同类的状态还有不少：

| 变量 | 定义在 | 记着什么 |
|---|---|---|
| `autograd_state_tls` | `c10/core/AutogradState.cpp` | 要不要记梯度、是不是推理模式等几个开关 |
| `raw_local_dispatch_key_set` | `c10/core/impl/LocalDispatchKeySet.cpp` | 分发算子时，额外加上或跳过哪些 key |
| `current_streams` | `c10/cuda/CUDAStream.cpp` | 每张 GPU 上，当前用的是哪条 stream |
| `targetDeviceIndex` | `c10/cuda/CUDAFunctions.cpp` | 想切换到哪张 GPU |
| `in_at_parallel` | `c10/util/ParallelGuard.cpp` | 是不是正在 `at::parallel_for` 里 |
| `this_thread_id` | `aten/src/ATen/ParallelOpenMP.cpp` | 并行计算时，自己是第几个线程 |
| `worker_device`、`current_depth` | `torch/csrc/autograd/engine.cpp` | 反向传播的线程负责哪个设备、嵌套了几层 |

Table: PyTorch C++ 层主要的 thread_local 变量

第一个在第五章讲，第二个在第七章，`current_streams` 和 `targetDeviceIndex` 在第八章，`in_at_parallel` 和 `this_thread_id` 留给下篇。它们记的都是「当前用什么」，这类状态常叫**上下文**。

## 四、守卫：进入时改，离开时恢复

### 1. 六行代码

```cpp title="ex05_guard.cpp"
#include <cstdio>
#include <thread>

thread_local bool grad = true;

struct NoGrad {
  bool prev;
  // !ref ctor
  NoGrad() : prev(grad) { grad = false; }   // 记下旧值，再改
  // !ref dtor
  ~NoGrad() { grad = prev; }                // 恢复旧值
};

int main() {
  {
    NoGrad guard;
    std::printf("1. inside the guard: %d\n", grad);
    std::thread worker([] { std::printf("2. another thread:   %d\n", grad); });
    worker.join();
  }
  std::printf("3. after the guard:  %d\n", grad);
}
```

```text title="输出"
1. inside the guard: 0
2. another thread:   1
3. after the guard:  1
```

- [构造函数](#ctor)：先把旧值存进 `prev`，再改成 `false`。`prev` 在初始化列表里，早于花括号里的赋值。
- [析构函数](#dtor)：把 `prev` 写回去。

`guard` 是局部变量，离开花括号时析构，值就恢复了。中途 `return` 或者抛出异常也一样，因为析构函数总会运行。这就是[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)讲过的 RAII，只是管的不再是内存，而是一个变量的值。PyTorch 把这样的对象叫**守卫**（guard）。

![main 的 grad 从 true 变 false 再恢复，worker 自己的那一份一直是初始值 true](/img/in-post/cpp-concurrency-part-1-thread-local-and-guards-two-copies.svg)

`main` 正在守卫里的时候启动 `worker`，它读到的仍是 1：它有自己的一份，从初始值 `true` 开始。

开头的问题到这里已经有答案了，`torch.no_grad()` 用的就是这两样东西。

> [!NOTE] Java 经验参照：try / finally
> 同样的事在 Java 里要写成 `prev = TL.get(); TL.set(v); try { … } finally { TL.set(prev); }`，漏掉 `finally` 就不会恢复。C++ 把恢复写在析构函数里，使用的人只写一行声明，没有地方可以漏。

### 2. 常见错误一：没有起名字

```cpp title="ex06_unnamed_guard.cpp（节选）"
int main() {
  NoGrad();                              // 没有名字
  std::printf("%d\n", grad);
}
```

```text title="输出"
1
```

守卫没有起作用。`NoGrad();` 创建的是一个临时对象，这一行结束时就析构了，值刚改掉又恢复了。

这行代码能编译，`-Wall` 也不报警告，所以很容易漏过去。写 `c10::InferenceMode();` 也是同样的错误，要写成 `c10::InferenceMode guard;`。

### 3. 常见错误二：析构时写成固定的值

既然进去之前是 `true`，析构时直接写 `grad = true` 行不行？只有一层时看不出问题，嵌套起来就错了：

```cpp title="ex07_nested_guard.cpp（节选）"
struct SetTrue {                         // 错误：析构时写死成 true
  SetTrue() { grad = false; }
  ~SetTrue() { grad = true; }
};
struct Restore {                         // 正确：恢复成进来之前的值
  bool prev;
  Restore() : prev(grad) { grad = false; }
  ~Restore() { grad = prev; }
};

template <class Guard>
void nested(const char* name) {
  Guard outer;
  { Guard inner; }
  std::printf("%s: after the inner guard, grad=%d\n", name, grad);
}
```

```text title="输出"
SetTrue: after the inner guard, grad=1
Restore: after the inner guard, grad=0
```

内层守卫离开后，外层还在，这时应该仍是 0。嵌套并不少见：你在 `no_grad` 块里调一个库函数，它内部也写了 `no_grad`。

![内层守卫记下 false，外层记下 true，析构时各自写回](/img/in-post/cpp-concurrency-part-1-thread-local-and-guards-nested.svg)

### 4. 为什么禁止拷贝和移动

真实的 `AutoGradMode` 里有四行 `= delete`：

```cpp title="c10/core/GradMode.h（节选）"
  AutoGradMode(const AutoGradMode&) = delete;
  AutoGradMode(AutoGradMode&&) = delete;
  AutoGradMode& operator=(const AutoGradMode&) = delete;
  AutoGradMode& operator=(AutoGradMode&&) = delete;
```

如果能拷贝，就有两个对象在析构时各写一次旧值，后一次可能把别人刚设好的值覆盖掉。如果能移动，被移走的那个对象析构时该不该恢复，还得多记一个标志。干脆都不允许：**一个守卫对应一段作用域**。

守卫也不能交给别的线程去析构：`AutoGradMode` 析构时改的是「当前线程」的变量，那就成了别的线程的那一份。删掉移动构造能挡住直接移动，但挡不住有人把守卫放在堆上，再把 `unique_ptr` 传过去，这要靠写代码的人自己避免。

### 5. PyTorch 里的守卫

名字以 `Guard` 或 `Mode` 结尾，又没有别的成员函数的类型，基本都是这个写法：

| 守卫 | 管什么 | 定义在 |
|---|---|---|
| `c10::NoGradGuard`、`c10::AutoGradMode` | 要不要记梯度 | `c10/core/GradMode.h` |
| `c10::AutoFwGradMode` | 前向模式的自动微分 | `c10/core/GradMode.h` |
| `c10::InferenceMode` | 梯度开关，加上要跳过的 key | `c10/core/InferenceMode.h` |
| `ExcludeDispatchKeyGuard`、`IncludeDispatchKeyGuard` | 分发时跳过或加上哪些 key | `c10/core/impl/LocalDispatchKeySet.h` |
| `at::AutoDispatchBelowAutograd` | 跳过自动求导这一层 | `aten/src/ATen/core/LegacyTypeDispatch.h` |
| `c10::DeviceGuard`、`c10::cuda::CUDAGuard` | 当前是哪张 GPU | `c10/core/DeviceGuard.h`<br/>`c10/cuda/CUDAGuard.h` |
| `c10::cuda::CUDAStreamGuard` | 当前是哪条 stream | `c10/cuda/CUDAGuard.h` |
| `c10::ParallelGuard` | 是不是在 `parallel_for` 里 | `c10/util/ParallelGuard.h` |
| `at::ThreadLocalStateGuard` | 上面大部分状态的整份快照 | `aten/src/ATen/ThreadLocalState.h` |

Table: PyTorch 里常见的守卫

`torch::NoGradGuard`、`at::NoGradGuard`、`c10::NoGradGuard` 是同一个类型，前两个用 `using` 转发过来，写 C++ 时用哪个都行。

## 五、`torch.no_grad()` 的完整链路

### 1. 写：从 Python 到一个 C++ 变量

```python title="torch/autograd/grad_mode.py（裁短）"
class no_grad(_NoParamDecoratorContextManager):
    def __enter__(self) -> None:
        self.prev = torch.is_grad_enabled()
        torch.set_grad_enabled(False)

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        torch.set_grad_enabled(self.prev)
```

和 `NoGrad` 一模一样：记下旧值，改成 `False`，离开时写回。`set_grad_enabled` 再往下调到 C++：

```cpp title="torch/csrc/autograd/init.cpp 的 set_grad_enabled（节选）"
  auto grad_enabled = r.toBool(0);
  GradMode::set_enabled(grad_enabled);
  Py_RETURN_NONE;
```

```cpp title="c10/core/GradMode.cpp"
void GradMode::set_enabled(bool enabled) {
  AutogradState::get_tls_state().set_grad_mode(enabled);
}
```

`get_tls_state()` 返回的，就是一个 `thread_local` 变量的引用：

```cpp title="c10/core/AutogradState.cpp（节选）"
thread_local AutogradState autograd_state_tls = AutogradState(
    /* grad_mode */ true,
    /* inference_mode */ false,
    /* fw_grad_mode */ true,
    /* multithreading_enabled */ true);
```

`AutogradState` 把几个开关合在一个结构体里，每个只占一位。`grad_mode` 的初始值是 `true`，所以任何新线程一开始都会记梯度。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：torch.no_grad() 从 Python 到 TLS：一路调到 thread_local 的 AutogradState
flowchart TD
    P1["Python: with torch.no_grad():"] --> P2["<b>no_grad.__enter__()</b><br/>torch/autograd/grad_mode.py"]
    P2 --> P3["<b>__enter__ 的函数体</b><br/>• self.prev = torch.is_grad_enabled()<br/>• torch.set_grad_enabled(False)"]
    P3 --> P4["<b>set_grad_enabled.__init__</b><br/>torch._C._set_grad_enabled(False)"]
    P4 --> C1["<b>torch/csrc/autograd/init.cpp</b><br/>set_grad_enabled(): GradMode::set_enabled(false)"]
    C1 --> C2["<b>c10/core/GradMode.cpp</b><br/>AutogradState::get_tls_state().set_grad_mode(false)"]
    C2 --> C3["<b>c10/core/AutogradState.cpp</b><br/>• thread_local AutogradState autograd_state_tls<br/>• grad_mode_ 位 = 0（仅当前线程）"]
    C3 --> K["<b>之后每个算子的 autograd kernel</b><br/>• compute_requires_grad() 首先检查 GradMode::is_enabled()<br/>• 为 false 则不建反向图"]
    P5["no_grad.__exit__()"] --> P6["torch.set_grad_enabled(self.prev)"] --> C1
```

> [!NOTE] Python 这边为什么不直接用 NoGradGuard
> `__enter__` 和 `__exit__` 是两次独立的 C++ 调用。前一次返回时，C++ 的局部变量就都析构了，没有哪个守卫能活到后一次。所以 Python 用的是一对普通的「读」和「写」函数，旧值存在 Python 对象的 `self.prev` 里。C++ 内部的代码才用 `NoGradGuard`。两条路改的是同一个变量。

### 2. 读：算子怎样用它

每个算子的 autograd kernel 在计算之前，先问一句要不要记梯度：

```cpp title="torch/csrc/autograd/functions/utils.h"
template <typename... Args>
inline bool compute_requires_grad(Args&&... args) {
  if (!GradMode::is_enabled()) {
    return false;
  }
  return ComputeRequiresGrad().apply(std::forward<Args>(args)...).out;
}
```

`GradMode::is_enabled()` 读的也是当前线程的那一份。返回 `false`，这个算子就不记录反向传播要用的信息，结果的 `requires_grad` 是 `False`。`no_grad` 省下的内存和时间，都是从这里来的。

### 3. 影响谁，不影响谁

```python title="no_grad_threads.py（节选）"
def show(name):
    print(f"{name}: {torch.is_grad_enabled()}")

with torch.no_grad():
    show("1. main thread, in the with block")
    t = threading.Thread(target=show, args=("2. another thread             ",))
    t.start()
    t.join()
show("3. main thread, after the block ")
```

```text title="PyTorch 2.14.0 的输出"
1. main thread, in the with block: False
2. another thread             : True
3. main thread, after the block : True
```

Python 的线程就是操作系统的线程，所以各有各的一份。第 2 行那个线程是在 `with` 块里启动的，照样读到 `True`。写推理服务时要留意：外层写了 `no_grad`，请求却交给线程池里的线程去算，那些线程并没有关掉梯度，要在任务函数里面再写一次。

反过来，同一个线程上的其他代码会受影响，哪怕看起来互不相干。协程就是这样：

```python title="no_grad_threads.py（节选）"
async def eval_step():
    with torch.no_grad():
        await asyncio.sleep(0)            # 在 with 块里把线程让出去

async def train_step():
    show("4. another coroutine            ")

async def main():
    await asyncio.gather(eval_step(), train_step())
```

```text title="PyTorch 2.14.0 的输出"
4. another coroutine            : False
```

`train_step` 没有写 `no_grad`，读到的却是 `False`。两个协程轮流在同一个线程上跑，用的是同一份变量；`eval_step` 在 `with` 块里 `await`，还没来得及恢复，线程就给了 `train_step`。所以**不要在 `no_grad` 块里 `await`**，把纯计算的部分写成普通函数，再放进 `with`。

> [!NOTE] DataLoader 的 worker 呢
> `num_workers` 大于 0 时，worker 是单独的**进程**，不是线程，和主进程的变量本来就没有关系。`DataLoader` 里只有负责 `pin_memory` 的那个是线程。

## 六、`ThreadLocalState`：把状态带到另一个线程

### 1. 拍快照，传过去，再装上

有时确实希望状态跟过去。比如把一个计算任务交给线程池，它应该和调用它的地方一样，也不记梯度。`thread_local` 没有「继承」这回事，只能自己带：

```cpp title="ex09_propagate.cpp"
#include <cstdio>
#include <functional>
#include <thread>
#include <utility>

thread_local bool grad = true;

// !ref snap +2
struct Snapshot {                        // 构造时拍下当前线程的值
  bool grad_value = grad;
};
// !ref install +4
struct SnapshotGuard {                   // 装上快照，析构时恢复
  Snapshot prev;
  SnapshotGuard(const Snapshot& s) { grad = s.grad_value; }
  ~SnapshotGuard() { grad = prev.grad_value; }
};

std::function<void()> wrap(std::function<void()> f) {
  // !ref carry
  return [s = Snapshot(), f = std::move(f)] {   // 在调用方线程上拍
    SnapshotGuard guard(s);                     // 在工作线程上装
    f();
  };
}

int main() {
  grad = false;
  auto show = [](const char* name) { std::printf("%s: grad=%d\n", name, grad); };
  std::thread plain([&] { show("plain  "); });
  plain.join();
  std::thread wrapped(wrap([&] { show("wrapped"); }));
  wrapped.join();
}
```

```text title="输出"
plain  : grad=1
wrapped: grad=0
```

三步，各在不同的线程上：

1. [拍快照](#snap)：在调用方的线程上，把变量的值存进一个普通对象。
2. [带过去](#carry)：快照按值存在 lambda 里，跟着任务一起传到工作线程。`s = Snapshot()` 在 `wrap` 运行时求值，那时还在调用方的线程上。
3. [装上](#install)：工作线程上用守卫写进自己那一份，任务做完就恢复。

### 2. 真实的 `ThreadLocalState`

PyTorch 把这三步包成了两个类，快照里装的不止一个 `bool`：

```cpp title="aten/src/ATen/ThreadLocalState.h（裁短）"
class TORCH_API ThreadLocalState {
 public:
  ThreadLocalState();                       // 拍下当前线程的十几项状态
  static void setThreadLocalState(const ThreadLocalState& state);
 private:
  c10::impl::LocalDispatchKeySet dispatch_key_;   // 分发时跳过哪些 key
  AutogradState autograd_tls_;                    // 梯度开关等
  // ... profiler、functorch、Python 模式等
};

class TORCH_API ThreadLocalStateGuard {
 public:
  explicit ThreadLocalStateGuard(const ThreadLocalState& state)
      : prev_state_(ThreadLocalState()) {
    ThreadLocalState::setThreadLocalState(state);
  }
  // ... 四行 = delete
  ~ThreadLocalStateGuard() {
    ThreadLocalState::setThreadLocalState(prev_state_);
  }
 private:
  const ThreadLocalState prev_state_;
};
```

`at::launch` 把任务交给线程池，它就是这样用的：

```cpp title="aten/src/ATen/ParallelThreadPoolNative.cpp"
void launch(std::function<void()> func) {
  internal::launch_no_thread_state(std::bind([](
    const std::function<void()>& f, const ThreadLocalState& thread_locals) {
      ThreadLocalStateGuard guard(thread_locals);
      f();
    },
    std::move(func),
    ThreadLocalState()
  ));
}
```

最后一个参数 `ThreadLocalState()` 在调用方的线程上构造，里面的 lambda 在工作线程上运行。按时间排开（调用方在 `no_grad` 块里）：

```mermaid
%% 图：at::launch 把调用方线程的 TLS 快照带到工作线程
sequenceDiagram
    participant Caller as 调用方线程
    participant Pool as 线程池任务队列
    participant Worker as 工作线程
    Note over Caller: TLS：grad_mode = false
    Note over Worker: TLS：grad_mode = true（初始值）
    Caller->>Caller: ThreadLocalState()：把当前 TLS 拷进快照
    Caller->>Pool: launch_no_thread_state(闭包 = f + 快照)
    Pool->>Worker: 取出闭包执行
    Worker->>Worker: ThreadLocalStateGuard 构造：存下自己的 TLS，装上快照
    Note over Worker: TLS：grad_mode = false
    Worker->>Worker: f()
    Worker->>Worker: 守卫析构：恢复自己原来的 TLS
    Note over Worker: TLS：grad_mode = true
```

自己写线程池时，同一个头文件里的 `at::wrapPropagateTLSState(callback)` 可以直接用，它返回包好的回调，相当于上面的 `wrap`：

```cpp title="aten/src/ATen/ThreadLocalState.h"
template <typename T>
auto wrapPropagateTLSState(T callback) {
  return [tls_state = ThreadLocalState(),
          callback = std::move(callback)](auto&&... args) {
    ThreadLocalStateGuard g(tls_state);
    // Propagate value returned by callback().
    return callback(std::forward<decltype(args)>(args)...);
  };
}
```

快照在调用 `wrapPropagateTLSState` 的线程上拍，lambda 在别的线程上运行。`auto&&... args` 表示任意多个、任意类型的参数，`std::forward` 把它们原样转给 `callback`，临时对象仍然是移动进去的（[《模板与泛型编程》](/cpp-templates-and-generic-programming.html)）。

### 3. 哪些地方会带，哪些不会

| 换线程的地方 | 带不带状态 | 说明 |
|---|---|---|
| `std::thread`、`threading.Thread` | 不带 | 从初始值开始 |
| `at::launch` | 带 | 整份 `ThreadLocalState` |
| 反向传播的线程 | 带 | `backward()` 时拍下快照。其中的梯度开关单独设置，由 `create_graph` 决定，不沿用调用方的 |
| `at::parallel_for` | 不带 | 循环体只该做算术，不该调算子，用不着这些状态。下篇细讲 |
| 当前的 CUDA stream | 都不带 | 不在 `ThreadLocalState` 里，要自己传过去再切 |

Table: 换线程时，TLS 状态会不会跟过去

> [!NOTE] Java 经验参照：InheritableThreadLocal
> Java 的 `InheritableThreadLocal` 会在创建子线程时把值拷过去，C++ 没有对应的东西。不过它对线程池也没有用，池里的线程早就创建好了，仍要在提交任务时手动保存、执行时恢复。`ThreadLocalState` 做的就是这件事。

## 七、`LocalDispatchKeySet`：分发时跳过哪些 key

### 1. 用守卫排除一组 key

[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html#五分发表与-atadd-的完整链路)讲过，一次 `at::add` 会走两趟：先进 Autograd 的 kernel，记下梯度信息，再去掉 Autograd 这个 key，进 CPU 或 CUDA 的 kernel。

Autograd 的 kernel 内部还可能调别的算子。这些新的调用不应该再记梯度，也就是说，这段时间里**这个线程上所有的调用**都要跳过 Autograd。做法还是一个 `thread_local` 加一个守卫：

```cpp title="ex08_key_set.cpp（节选）"
// 三个键，数字越大越先处理
enum Key { CPU = 0, ADInplaceOrView = 1, Autograd = 2 };
constexpr unsigned bit(Key k) { return 1u << k; }

thread_local unsigned excluded = 0;      // 这个线程要跳过哪些键

struct ExcludeGuard {
  unsigned saved;
  ExcludeGuard(unsigned keys) : saved(excluded) { excluded = saved | keys; }
  ~ExcludeGuard() { excluded = saved; }
};

int main() {
  show("0. before");
  {
    ExcludeGuard outer(bit(Autograd));
    show("1. outer guard");
    {
      ExcludeGuard inner(bit(Autograd) | bit(ADInplaceOrView));
      show("2. inner guard");
    }
    show("3. inner destroyed");
  }
  show("4. outer destroyed");
}
```

`show` 打印 `excluded` 的三位，以及这时发起一次调用会落到哪个 key：

```text title="输出"
0. before              excluded=000 -> Autograd
1. outer guard         excluded=100 -> ADInplaceOrView
2. inner guard         excluded=110 -> CPU
3. inner destroyed     excluded=100 -> ADInplaceOrView
4. outer destroyed     excluded=000 -> Autograd
```

中间多出来的 `ADInplaceOrView` 是处理原地修改和视图的一层，在 Autograd 之后、真正计算之前。每进一层守卫，就多跳过一层；离开时逐层恢复。

### 2. 真实的实现

```cpp title="c10/core/impl/LocalDispatchKeySet.cpp"
ExcludeDispatchKeyGuard::ExcludeDispatchKeyGuard(DispatchKeySet exclude)
    : tls_(&raw_local_dispatch_key_set), saved_state_(tls_->excluded()) {
  tls_->set_excluded(saved_state_ | exclude);
}

ExcludeDispatchKeyGuard::~ExcludeDispatchKeyGuard() {
  tls_->set_excluded(saved_state_);
}
```

和 `ExcludeGuard` 是同样的三步。分发时读的就是这个集合：

```cpp title="aten/src/ATen/core/dispatch/DispatchKeyExtractor.h（裁短）"
inline DispatchKeySet computeDispatchKeySet(DispatchKeySet ks, DispatchKeySet key_mask) {
  c10::impl::LocalDispatchKeySet local = c10::impl::tls_local_dispatch_key_set();
  // ...
  return (((ks | local.included_) - local.excluded_) & key_mask);
}
```

`ks` 是所有参数的 key 合在一起。并上 `included_`（这个线程要额外加上的），减去 `excluded_`（要跳过的），剩下的取最高位。两个集合都有同一个 key 时，跳过优先。

`included_` 用来临时打开一层本来没有的功能，例如 `torch.jit.trace` 录制期间，会加上 `Tracer` 这个 key，让每个算子先经过记录的那一层。Python 的上下文管理器不能用 C++ 的守卫（第五章讲过，进入和退出是两次独立的调用），所以另有一组普通函数 `tls_set_dispatch_key_included` / `tls_set_dispatch_key_excluded`，进入时设置，退出时自己还原。

生成的 autograd kernel 里，调用下一层之前都声明了这一类守卫。多数算子用的是下面这个，直接跳到真正的计算；原地修改和视图类的算子用 `AutoDispatchBelowAutograd`，只跳过 Autograd，还要经过 `ADInplaceOrView` 那一层：

```cpp title="aten/src/ATen/core/LegacyTypeDispatch.h"
struct TORCH_API AutoDispatchBelowADInplaceOrView {
  AutoDispatchBelowADInplaceOrView() :
    dispatch_key_guard_(c10::autograd_dispatch_keyset_with_ADInplaceOrView) {
  }
  // disable Autograd & ADInplaceOrView dispatch keys
  c10::impl::ExcludeDispatchKeyGuard dispatch_key_guard_;
};
```

它没有写析构函数，因为不需要：成员 `dispatch_key_guard_` 会跟着它一起析构。**守卫可以当成员用**，外层什么都不写，恢复的动作照样发生。

对一个 CPU tensor 调原地算子 `add_`，两层守卫嵌套时的变化：

{% include anim.html name="cpp-concurrency-part-1-thread-local-and-guards-exclude-guards-steps" title="两个 Exclude 守卫嵌套时，保存的旧集合与 excluded 集合的逐步演示（只画三族 key）" %}

第三行的 `BackendSelect` 对 `add_` 没有事情要做，会被直接跳过，实际调到的是 CPU 的 kernel。

> [!NOTE] 去掉 Autograd 其实有两种办法
> autograd kernel 把自己这个算子转交给下一层时，用的不是上面的 TLS，而是把传进来的 key 集合直接去掉高位，再分发一次。TLS 里的排除集合管的是 kernel 里**新发起**的调用，它们会从头计算 key 集合。

### 3. `InferenceMode`：一次改两份状态

`torch.inference_mode()` 比 `no_grad` 更进一步，对应的 C++ 守卫同时改两份状态：

```cpp title="c10/core/InferenceMode.h（裁短）"
struct C10_API InferenceMode {
  InferenceMode(bool enabled = true)
      : prev_mode(AutogradState::get_tls_state()),
        prev_keyset(c10::impl::tls_local_dispatch_key_set()) {
    // ... 关掉 grad_mode；把 Autograd 一族加进 excluded，
    //     把 ADInplaceOrView 从 included 里去掉
  }
  ~InferenceMode() {
    AutogradState::set_tls_state(prev_mode);
    c10::impl::_force_tls_local_dispatch_key_set(prev_keyset);
  }
  // ...
};
```

两者的区别由此可见：

| | `no_grad` | `inference_mode` |
|---|---|---|
| 改什么 | 只改梯度开关 | 梯度开关，加上排除集合 |
| 还进不进 autograd kernel | 进，进去之后发现开关关着，不记录 | 不进，直接跳过这一层 |
| 创建出来的 tensor | 之后可以参与训练 | 带着「推理专用」的标记，不能再用于求梯度 |

Table: no_grad 与 inference_mode 的差别

### 4. 为什么存成异或（进阶，可先跳过）

源码里 `raw_local_dispatch_key_set` 存的不是集合本身，而是它和默认集合的异或：

```cpp title="c10/core/impl/LocalDispatchKeySet.h（裁短）"
struct C10_API PODLocalDispatchKeySet {
  uint64_t included_;
  uint64_t excluded_;

  DispatchKeySet excluded() const {
    return DispatchKeySet(DispatchKeySet::RAW, excluded_) ^ c10::default_excluded_set;
  }
  void set_excluded(DispatchKeySet x) {
    excluded_ = (x ^ c10::default_excluded_set).raw_repr();
  }
  // included 同理
};
```

原因是 `thread_local` 变量如果全是 0，就不用在新线程里运行任何初始化代码，访问也最快；有的编译器甚至只允许全 0。可是默认的排除集合不是空的，自动混合精度那几个 key 默认就要跳过。于是换一种编码，让「全 0」正好代表默认值。用四位举例，默认是 `0110`：

| 要存的集合 | 存进去：异或 `0110` | 读出来：再异或 `0110` |
|---|---|---|
| `0110`（默认） | `0000` | `0110` |
| `0111` | `0001` | `0111` |
| `1110` | `1000` | `1110` |

Table: 用异或让全 0 代表默认集合

异或两次同一个数，就回到原来的值。上一节的例子，把真正存储的位也画出来：

![守卫的 saved_state_ 存着旧集合，tls_ 指向构造它的线程，另一个线程的那一份不变](/img/in-post/cpp-concurrency-part-1-thread-local-and-guards-key-set-guards.svg)

守卫的 `tls_` 指向构造它的那个线程的变量。这一点和 `AutoGradMode` 不同：交给别的线程去析构，改的仍是原来那个线程的变量，而那个线程可能正在读它，成了数据竞争，甚至可能已经结束，指针悬空。所以两种守卫都不能跨线程。

> [!NOTE] 守卫只恢复自己管的那一半
> `ExcludeDispatchKeyGuard` 只存、只恢复 `excluded`，不碰 `included`。如果它把两个都存下来再整份写回，中间有人用普通函数 `tls_set_dispatch_key_included` 改了另一半，就会被它抹掉。`InferenceMode` 和 `ThreadLocalStateGuard` 是整份恢复的，走的是 `_force_tls_local_dispatch_key_set`。

## 八、`DeviceGuard`：切换当前设备与 stream

### 1. 用法

CUDA 有一个「当前设备」：分配显存、提交 kernel，都发生在当前设备上。它由 CUDA 自己按线程保存，用 `cudaSetDevice` 切换。写 GPU 算子时，先切到输入所在的那张卡：

```cpp title="vLLM v0.35.0 csrc/layernorm_kernels.cu（节选）"
  dim3 grid(num_tokens);
  const torch::stable::accelerator::DeviceGuard device_guard(
      input.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();
```

忘了这一行，单卡上看不出问题；输入在 1 号卡上，当前设备却是 0 号，kernel 就会提交到错误的卡上。函数返回时守卫析构，切回原来的设备，不影响调用方。

vLLM 用的这个 `DeviceGuard` 属于 PyTorch 的稳定接口，[《与 Python 之间（下）》](/cpp-python-binding-part-2-abi.html)会讲。PyTorch 自己的代码用的是 `c10::DeviceGuard` 和 `c10::cuda::CUDAGuard`，两者写法一样，差别在下一节。

> [!NOTE] tensor 可能是空的
> 除了上面两个，还有 `Optional` 开头的守卫。`OptionalCUDAGuard device_guard(device_of(t));` 用在可选的输入上：`t` 没有定义时，`device_of` 返回 `nullopt`，守卫什么都不做。注意 CPU 上的 tensor 不属于这种情况，它有设备，`OptionalCUDAGuard` 会报错。
>
> 要在循环里处理一组 tensor，也用它：循环外声明一个 `OptionalDeviceGuard g;`，循环里 `g.set_device(t.device());`。每次切过去就行，不用反复切回来，循环结束才恢复一次。

> [!NOTE] targetDeviceIndex 是做什么的
> `cudaSetDevice` 会初始化那张卡，比较慢。PyTorch 有时先把想用的设备记在 `targetDeviceIndex` 里，真正要用时才去切换。它和当前设备一样，每个线程一份。

### 2. 两层设计：什么时候知道是哪种设备

`c10` 是最底层的库，不依赖 CUDA，代码里不能出现 `cudaSetDevice`；可是 `c10::DeviceGuard` 又要能切换 CUDA 设备。解决办法把[《多态（上）》](/cpp-polymorphism-part-1-virtual-functions-callables-and-crtp.html)讲过的两种写法都用上了：

```cpp title="c10/core/impl/InlineDeviceGuard.h（裁短）"
template <typename T>
class InlineDeviceGuard {
 public:
  explicit InlineDeviceGuard(Device device)
      : impl_(device.type()),
        original_device_(impl_.exchangeDevice(device)),   // 切过去，拿到旧的
        current_device_(device) {}
  ~InlineDeviceGuard() {
    impl_.uncheckedSetDevice(original_device_);
  }
 protected:
  T impl_;
 private:
  Device original_device_;
  Device current_device_;
};
```

骨架还是那三步。怎样切换，交给模板参数 `T`：

- **`T = CUDAGuardImpl`**：编译时就知道是 CUDA，直接调 `cudaSetDevice`，没有虚函数的开销。`c10::cuda::CUDAGuard` 用它，在 `libc10_cuda` 里。
- **`T = VirtualGuardImpl`**：运行时才知道是哪种设备。它拿设备类型去一张表里查出实现，再通过虚函数调用。`c10::DeviceGuard` 用它，在 `libc10` 里。

```mermaid
%% 图：DeviceGuard 的两层结构：运行期确定设备类型走虚调用，编译期已知则内联去虚化
flowchart TD
    DG["<b>c10::DeviceGuard</b><br/>（libc10，设备类型运行期确定）"] --> IDG_V["InlineDeviceGuard&lt;VirtualGuardImpl&gt;"]
    IDG_V --> VGI["<b>VirtualGuardImpl</b><br/>持有 const DeviceGuardImplInterface*"]
    VGI -->|虚调用| REG["device_guard_impl_registry[type]"]
    REG --> CGI["CUDAGuardImpl（libc10_cuda）"]
    CG["<b>c10::cuda::CUDAGuard</b><br/>（libc10_cuda，设备类型编译期已知）"] --> IDG_C["InlineDeviceGuard&lt;CUDAGuardImpl&gt;"]
    IDG_C -->|内联，去虚化| CGI
    CGI --> CUDA["cudaSetDevice / cudaGetDevice"]
```

那张表由 `libc10_cuda` 加载时自己填好，只有一行，用的是[《宏与静态注册（下）》](/cpp-macros-part-2-static-registration-and-codegen.html)讲过的自注册：

```cpp title="c10/cuda/impl/CUDAGuardImpl.cpp"
C10_REGISTER_GUARD_IMPL(CUDA, CUDAGuardImpl)
```

没有加载 `libc10_cuda` 时，表里 CUDA 那一格是空的，就会看到报错 `PyTorch is not linked with support for cuda devices`。

写 CUDA kernel 时用 `CUDAGuard`；代码要同时支持多种设备，才用 `DeviceGuard`。

> [!NOTE] 为什么析构时调的是 uncheckedSetDevice
> [《宏与静态注册（上）》](/cpp-macros-part-1-preprocessor-and-torch-check.html)讲过，析构函数里不能抛异常。所以接口里专门有一个 `noexcept` 的版本，切换失败时只打一条警告。

### 3. `CUDAStreamGuard`：设备和 stream 一起切

**stream** 是 GPU 上的一条任务队列，提交到同一条 stream 的任务按先后顺序执行。每个线程记着自己在每张卡上用的是哪条，这就是第三章表里的 `current_streams`。

一条 stream 属于某一张卡，切换 stream 时设备也要跟着切。`InlineStreamGuard` 继承了 `InlineDeviceGuard`：

```cpp title="c10/core/impl/InlineStreamGuard.h（裁短）"
template <typename T>
class InlineStreamGuard : private InlineDeviceGuard<T> {
 public:
  explicit InlineStreamGuard(Stream stream)
      : InlineDeviceGuard<T>(stream.device()),            // 先切设备
        original_stream_of_current_device_(
            this->impl_.exchangeStream(stream)) {}        // 再切 stream
  ~InlineStreamGuard() {
    this->impl_.exchangeStream(original_stream_of_current_device_);
  }                                                       // 基类析构：切回设备
  // ...
};
```

构造时先基类后派生类，析构时反过来，所以恢复的顺序自动就是对的：先恢复 stream，再恢复设备。`private` 继承表示只借用基类的实现，不把基类的接口露给外面。

## 九、mini-c10：`GradMode` 与 `NoGradGuard`

这一步加两个文件。变量放在 `.cpp` 里：

```cpp title="minic10/core/GradMode.cpp"
#include "minic10/core/GradMode.h"

namespace minic10 {

// 变量放在 .cpp 里：整个进程只有这一处定义，库和程序看到的是同一个
static thread_local bool grad_enabled = true;

bool GradMode::is_enabled() { return grad_enabled; }
void GradMode::set_enabled(bool enabled) { grad_enabled = enabled; }

}  // namespace minic10
```

如果写在头文件里又加了 `static`，每个包含它的 `.cpp` 都会有一份自己的变量，库里关掉了，程序里读到的还是开着。

```cpp title="minic10/core/GradMode.h（节选）"
class NoGradGuard {
  bool prev_;

 public:
  NoGradGuard() : prev_(GradMode::is_enabled()) { GradMode::set_enabled(false); }
  ~NoGradGuard() { GradMode::set_enabled(prev_); }
  NoGradGuard(const NoGradGuard&) = delete;
  NoGradGuard& operator=(const NoGradGuard&) = delete;
};
```

只删了拷贝。写了拷贝的声明（哪怕是删除），编译器就不再自动生成移动，所以效果和四行一样。

`demo.cpp` 把本篇讲过的几种情况各跑一遍：

```text title="输出"
1. main, before the guard: 1
2. main, inside the guard: 0
3. another thread, at the same time: 1
4. main, after a nested guard: 0
5. main, after the guard: 1
6. main, left the guard by an exception: 1
7. main, after a guard without a name: 1
```

第 3 行是核心问题的答案，第 4 行说明恢复的是旧值，第 6 行说明抛异常也会恢复，第 7 行是没有起名字的守卫。

## 十、本文小结

**`with torch.no_grad():` 在 C++ 层做了什么？** 改了一个变量。`__enter__` 记下它的旧值，改成 `false`；`__exit__` 写回旧值。之后每个算子的 autograd kernel 读到 `false`，就不记录反向传播的信息。

**为什么不影响别的线程？** 这个变量是 `thread_local`，每个线程有自己的一份，新线程从初始值 `true` 开始。要让它跟过去，得在调用方的线程上拍下快照，到工作线程上装好，`at::launch` 和反向传播都是这样做的。

写守卫时记住四条：

1. 记下旧值，析构时写回旧值，不要写固定的值。
2. 使用时要起名字。
3. 禁止拷贝和移动，也不要交给别的线程析构。
4. 不要在守卫的作用域里 `await`。

本篇的变量每个线程各有一份，所以不用保护。但线程之间总有要共用的东西：`at::launch` 的任务队列，两个线程手里的同一个 `Tensor`。它们怎样才不出错，由[下篇](/cpp-concurrency-part-2-mutex-atomics-and-memory-order.html)来讲。

**配套代码**：小例子在 [`cpp-for-ai-infra/11-concurrency-1/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/11-concurrency-1)，`./run.sh` 编译、运行并核对输出，`no_grad_threads.py` 需要 `torch==2.14.0`；这一步的 mini-c10 在 [`mini-c10/11-grad-mode/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/mini-c10/11-grad-mode)。

## 十一、自测

1. 主线程在 `no_grad` 块里启动了一个 `threading.Thread`，线程里 `torch.is_grad_enabled()` 是什么？

   <details markdown="1"><summary>答案</summary>

   `True`。开关是 `thread_local` 的，新线程从初始值开始。要关掉，得在线程的函数里自己写 `with torch.no_grad():`。

   </details>

2. 下面的函数有什么问题？

   ```cpp title="推理函数"
   at::Tensor infer(const at::Tensor& x) {
     c10::InferenceMode();
     return model_forward(x);
   }
   ```

   <details markdown="1"><summary>答案</summary>

   守卫没有名字，在这一行结束时就析构了，`model_forward` 运行时推理模式已经关闭。改成 `c10::InferenceMode guard;`。

   </details>

3. 守卫的析构函数写成 `grad = true`，什么情况下会出错？

   <details markdown="1"><summary>答案</summary>

   嵌套时。内层离开后把值改成了 `true`，可外层还没结束，应该仍是 `false`。要写回构造时记下的旧值。

   </details>

4. `std::thread t(work, big_vector);`，`work` 的参数是 `const std::vector<int>&`，`big_vector` 会不会被拷贝？

   <details markdown="1"><summary>答案</summary>

   会。`std::thread` 先把参数拷贝一份存起来，`work` 引用的是那份副本。不想拷贝就写 `std::cref(big_vector)`，并保证线程结束之前它不会析构。

   </details>

5. 为什么 `torch.no_grad()` 的 Python 代码不用 C++ 的 `NoGradGuard`？

   <details markdown="1"><summary>答案</summary>

   `__enter__` 和 `__exit__` 是两次独立的 C++ 调用，第一次返回时局部的守卫就析构了。所以旧值存在 Python 对象里，退出时再调一次写入的函数。

   </details>

6. `ThreadLocalState` 是在哪个线程上构造的？在工作线程上构造行不行？

   <details markdown="1"><summary>答案</summary>

   在调用方的线程上，和任务一起按值带过去。在工作线程上构造，拍到的是工作线程自己的状态，等于没有传。

   </details>

[^q0]: 每个线程各有一份的变量。感叹号提醒的是：这个守卫只影响当前线程，新启动的线程仍从初始值 `true` 开始。详见[第三章](#三thread_local每个线程一份)。
[^q1]: 声明成一个有名字的局部变量就行：构造时改值，离开作用域时析构函数恢复。能拷贝的话，两个对象会各恢复一次，后一次可能覆盖别人刚设好的值。详见[第四章](#四守卫进入时改离开时恢复)。
[^q2]: 在调用方的线程上拍下快照，随任务带到工作线程，再用守卫装上。PyTorch 里是 `ThreadLocalState` 和 `ThreadLocalStateGuard`。详见[第六章](#六threadlocalstate把状态带到另一个线程)。
[^q3]: 把一个 `thread_local` 变量里的 `grad_mode` 改成 `false`，退出时写回旧值；autograd kernel 读到 `false` 就不记录反向信息。每个线程有自己的一份，所以别的线程不受影响。详见[第五章](#五torchno_grad-的完整链路)。
