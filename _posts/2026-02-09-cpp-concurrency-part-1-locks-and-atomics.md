---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（11）：并发（上）——多线程与同步：线程、锁、条件变量与原子操作"
subtitle: "Concurrency, Part 1: Threads and Synchronization with Locks, Condition Variables and Atomics"
tags: [C++, AI, AI-Infra]
catalog: true
date: 2026-02-09
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.14.0 发布于本文日期之后。

多卡训练时，一张卡掉了队，其他卡都在等它。训练代码停在某一行不动，过了十分钟，日志里却冒出一句：

```text title="ProcessGroupNCCL.cpp 里的报错（省略了中间的内容）"
Watchdog caught collective operation timeout: ... ran for ... milliseconds before timing out.
```

报错的不是停住的那个线程，而是 PyTorch 在后台另开的一个线程，叫 watchdog。训练线程每发起一次通信，就往一张表里登记一条；watchdog 每隔 100 毫秒去查一遍这张表：

```cpp title="torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp（裁短）"
  while (!done || !pg_->terminateProcessGroup_.load()) {
    std::unique_lock<std::mutex> lock(pg_->workMetaListMutex_);
    workMetaListCV_.wait_for(
        lock,
        std::chrono::milliseconds(kWatchdogThreadSleepMillis),
        [&]() -> bool { return pg_->terminateProcessGroup_.load(); });
    heartbeat_++;
    // ... 逐条检查 workMetaList_，看有没有出错、超时
    done = pg_->workMetaList_.empty();
  }
```

- 查表之前为什么要先加锁？不加会怎样？[^q0]
- `wait_for` 在等什么？睡着的时候，锁还拿在手里吗？[^q1]
- `terminateProcessGroup_` 和 `heartbeat_` 也是两个线程都要用的，为什么不加锁？[^q2]

本文要回答的核心问题是：

> **C++ 里怎样让几个线程一起干活？它们共用一份数据时，什么时候用锁，什么时候用 `std::atomic`？[^q3]**

## 一、总览

### 1. 两篇的主线与分工

并发分上下两篇，合起来回答一个问题：**几个线程同时跑 C++ 代码，怎样才不互相干扰？**

先要会启动线程、等它、拿回它的结果，再解决互相干扰的问题。办法有两类，一篇讲一类：

- **上篇：多线程与同步**。从 `std::thread` 讲起。任务队列、注册表、`Tensor` 的引用计数，几个线程都要读写同一份，就用锁和原子操作保护；要等别的线程，就用条件变量和 `future`。
- **下篇：线程隔离与并行**。能不共用，就不共用：每个线程自己存一份，循环切成几块各写各的，GPU 任务排进队列。没有共用，就不用加锁。

两篇都是讲完一种机制，马上看 PyTorch 或 vLLM 里用它的地方。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：并发两篇的主线：上篇讲线程怎样启动、互斥和等待，下篇讲线程隔离与并行
flowchart TB
    subgraph UP["上篇：多线程与同步，几个线程一起干活，共用数据而不出错"]
        direction TB
        A0["<b>启动线程：std::thread</b><br/>• 参数怎样传进去，join 等它结束<br/>• 数据竞争：同时改一个数，结果会少"]
        A1["<b>加锁：保护任意多的数据</b><br/>• mutex：同一时刻只让一个线程进来<br/>• 读写锁：读的可以一起进来<br/>• 显存分配器、通信组注册表"]
        A2["<b>等另一个线程</b><br/>• 条件变量：队列空了就睡着等<br/>• future：拿回结果或者异常<br/>• 线程池、PyTorch 的 Future"]
        A3["<b>原子操作：只保护一个数</b><br/>• 读、改、写一步完成<br/>• 内存序：看到标志，就能看到数据<br/>• 引用计数、只初始化一次"]
        A4["<b>合起来用</b><br/>• ProcessGroupNCCL 的后台线程"]
        A0 -- "共用的数据要保护" --> A1
        A1 -- "要的东西还没好" --> A2
        A2 -- "只改一个数，锁太重" --> A3
        A3 --> A4
    end
    subgraph DOWN["下篇：线程隔离与并行，能不共用就不共用，从源头上避免加锁"]
        direction TB
        B1["<b>每个线程一份：thread_local</b><br/>• 用守卫改，离开时自动恢复<br/>• no_grad、分发的 key、当前设备<br/>• 需要时拍快照，带到另一个线程"]
        B2["<b>切成几块：parallel_for</b><br/>• 各线程写自己的那一段"]
        B3["<b>排进队列：CUDA stream</b><br/>• 提交时不加锁，GPU 按顺序执行"]
        B1 -- "数据很大，没法每人一份" --> B2
        B2 -- "换成 GPU" --> B3
    end
    A4 -- "锁要排队，能不能不共用" --> B1
    classDef up fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef down fill:#fde7c8,stroke:#c98a00,color:#222
    class A0,A1,A2,A3,A4 up
    class B1,B2,B3 down
```

| 篇 | 回答的问题 | 读完能做的事 |
|---|---|---|
| 上篇（本文） | 怎样让几个线程一起干活，共用数据时不出错？ | 会启动线程、拿回结果；认出数据竞争；知道用锁、条件变量还是 `atomic`；看懂引用计数的内存序和 watchdog |
| [下篇](/cpp-concurrency-part-2-thread-local-and-parallelism.html) | `torch.no_grad()` 为什么不影响别的线程？算子怎样并行？ | 自己写一个守卫；说清哪些状态会跟到另一个线程；知道 `parallel_for` 里能写什么 |

Table: 并发两篇的分工

### 2. 本篇主线

先看不保护会怎样，再依次讲三种办法：锁能保护任意多的数据；条件变量和 future 用来等另一个线程；原子操作只管一个数，但更轻。最后回到 watchdog，它把这些都用上了。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：本篇主线：先看不保护会怎样，再讲锁、等待和原子操作，最后读懂 watchdog
flowchart TB
    C2["<b>std::thread 与数据竞争（第二章）</b><br/>• 启动线程，用 join 等它结束<br/>• 两个线程同时 ++n，结果会少<br/>• 用 ThreadSanitizer 找出来"]
    subgraph LOCK["用锁：能保护任意多的数据，代价是要排队（第三、四章）"]
        direction TB
        C3["<b>几种锁（第三章）</b><br/>• mutex 和三种锁守卫<br/>• 显存分配器：能重入的锁，怎样避开死锁<br/>• 通信组注册表：读写锁"]
        C4["<b>条件变量与 future（第四章）</b><br/>• 没有任务时睡着等：c10::ThreadPool<br/>• 拿回另一个线程的结果或异常<br/>• PyTorch 自己的 Future"]
        C3 -- "要的东西还没好，怎么等" --> C4
    end
    subgraph ATOM["用原子操作：只管一个数，不用排队（第五至七章）"]
        direction TB
        C5["<b>std::atomic（第五章）</b><br/>• 读、改、写一步完成<br/>• 两个一步合起来，不是一步<br/>• Dispatcher 的算子表：读的人不用等"]
        C6["<b>内存序（第六章）</b><br/>• 看到了标志，不一定能看到数据<br/>• release 写，acquire 读<br/>• 引用计数：relaxed 加，acq_rel 减"]
        C7["<b>只初始化一次（第七章）</b><br/>• 函数里的 static、call_once<br/>• CUDA 的 stream 池<br/>• 双重检查：vLLM 的工作区"]
        C5 -- "旁边还有别的数据" --> C6
        C6 -- "标志用得最多的地方" --> C7
    end
    C8["<b>ProcessGroupNCCL 的后台线程（第八章）</b><br/>• 登记、检查、超时、退出<br/>• 上面的机制合在一起用"]
    C9["<b>mini-c10（第九章）</b><br/>• 引用计数改成 atomic，只动四行"]
    C2 -- "先学会保护" --> C3
    C4 -- "只改一个数，锁太重" --> C5
    C7 -- "回到开头的例子" --> C8
    C8 -- "自己写一遍" --> C9
    classDef base fill:#f4f4f4,stroke:#888,color:#222
    classDef lock fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef key fill:#fde7c8,stroke:#c98a00,color:#222
    classDef op fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2 base
    class C3,C4 lock
    class C5,C6,C7 key
    class C8,C9 op
```

**说明**：

- **`std::thread` 与数据竞争**：先看一个会算错的程序，后面都是在修它（[第二章](#二stdthread-与数据竞争)）。
- **几种锁**：默认用 `mutex`，另外两种各有用处（[第三章](#三stdmutex一次只让一个线程进来)）。
- **条件变量与 future**：一个是「有活干再叫我」，一个是「算好了再给我」（[第四章](#四条件变量与-future等另一个线程)）。
- **`std::atomic`**：只改一个整数时不需要锁（[第五章](#五stdatomic不可分割的读改写)）。
- **内存序**：全篇最难的一章，只需要记住一对规则（[第六章](#六内存序看到标志就能看到数据)）。
- **只初始化一次**：几个线程同时第一次用到同一样东西（[第七章](#七只初始化一次)）。
- **watchdog**：回答开头的三个问题（[第八章](#八综合processgroupnccl-的后台线程)）。

### 3. 本文的章节安排

| 章 | 机制 | 用在哪里 |
|---|---|---|
| 二 | `std::thread`、数据竞争 | 用 ThreadSanitizer 检查 |
| 三 | `mutex`、三种锁守卫、`recursive_mutex`、`shared_mutex` | 显存分配器<br/>通信组注册表 |
| 四 | 条件变量、`promise` 与 `future` | `c10::ThreadPool`<br/>`c10::ivalue::Future` |
| 五 | `atomic`、`compare_exchange` | Dispatcher 的算子表 `LeftRight` |
| 六 | 内存序 | `intrusive_ptr` 的引用计数<br/>vLLM 的共享内存（进阶） |
| 七 | `static` 局部变量、`call_once`、双重检查 | CUDA 的 stream 池<br/>vLLM 的工作区 |
| 八 | 以上合在一起 | `ProcessGroupNCCL` 的 watchdog |
| 九 | mini-c10 | 原子引用计数 |
| 十、十一 | 小结与自测 | |

Table: 本文的章节安排

## 二、`std::thread` 与数据竞争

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

看到这两句提示，先查有没有哪个 `std::thread` 忘了 `join()`。也可以用 `t.detach()` 让线程自己跑，不再管它，但那样就没有办法知道它什么时候结束，PyTorch 很少这样写。第八章会看到一处非这样不可的。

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

### 4. 两个线程同时加一，结果会少

```cpp title="race.cpp"
#include <cstdio>
#include <thread>

int n = 0;

void add() {
  for (int i = 0; i < 100000; ++i) ++n;
}

int main() {
  std::thread a(add), b(add);
  a.join();
  b.join();
  std::printf("%d\n", n);
}
```

两个线程各加十万次，应该得到 200000。连续运行五次：

```text title="输出：运行五次"
133459
148711
135389
136888
139832
```

每次都不一样，每次都少。原因在于 `++n` 看着是一步，实际上是三步：从内存读出 `n`，加一，写回去。两个线程的三步会交错。假设这时 `n` 是 5：

![两个线程各加一次：普通的 ++n 丢了一次，fetch_add 不会](/img/in-post/cpp-concurrency-part-1-locks-and-atomics-lost-update.svg)

看图的上半部分：A 读到 5，还没来得及写回，B 也读到了 5。两个线程都写入 6，加了两次，只多了 1。下半部分是第五章的办法。

这就是**数据竞争**：几个线程同时访问同一个变量，其中至少一个在写，又没有任何保护。C++ 规定，有数据竞争的程序是**未定义行为**，编译器可以假设它不会发生。上面的程序加上 `-O2` 再编译，很可能每次都输出 200000，因为编译器把整个循环合并成了一次 `n += 100000`，两个线程很难撞上。**结果对，不等于没有数据竞争**。

> [!NOTE] Java 经验参照：数据竞争的后果不同
> Java 里有数据竞争的程序，读到的仍是某个线程写过的值，可能是旧的，但不会更糟。C++ 没有这层保底。「先不加同步，最多读到旧值」这个判断在 C++ 里不成立。

### 5. 让工具来找：ThreadSanitizer

肉眼很难看出数据竞争，加一个编译选项就能查：

```bash title="用 ThreadSanitizer 编译运行"
clang++ -std=c++20 -g -O1 -fsanitize=thread -pthread race.cpp -o race && ./race
```

```text title="报告（裁短）"
WARNING: ThreadSanitizer: data race (pid=19175)
  Read of size 4 at 0x0001015a90a0 by thread T2:
    #0 add() race.cpp
  Previous write of size 4 at 0x0001015a90a0 by thread T1:
    #0 add() race.cpp:7
  Location is global 'n' at 0x0001015a90a0
```

报告有三段：谁在读写，之前是谁写的，撞上的是哪个变量。每段的第一行 `#0` 就是出问题的代码位置。它检查的是有没有保护，不是结果对不对，所以哪怕这次碰巧算对了，也能报出来。

## 三、`std::mutex`：一次只让一个线程进来

### 1. `std::mutex` 与 `std::lock_guard`

```cpp title="ex04_mutex.cpp（节选）"
int n = 0;
std::mutex m;                            // 保护 n

void add() {
  for (int i = 0; i < 100000; ++i) {
    std::lock_guard<std::mutex> lock(m); // 构造时加锁，析构时解锁
    ++n;
  }
}
```

```text title="输出"
200000
```

`std::mutex` 是**互斥锁**：同一时刻只有一个线程能锁上它，别的线程执行到这里会停下来等。于是读、加、写三步做完之前，不会有别的线程插进来。

`std::lock_guard` 是一个 RAII 对象（[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)），管的不是内存，是锁：构造时加锁，离开作用域时解锁，中途 `return` 或抛异常也一样。这样的对象叫**守卫**（guard）。它**要起名字**：写成 `std::lock_guard<std::mutex>(m);`，创建的是临时对象，这一行结束就解锁了。不要手写 `m.lock()` 和 `m.unlock()`，中间一旦抛异常，锁就永远打不开了。

标准库有三种这样的守卫：

| 守卫 | 特点 | 什么时候用 |
|---|---|---|
| `std::lock_guard` | 构造时锁，析构时解锁 | 默认用它 |
| `std::unique_lock` | 中途可以 `unlock()` 再 `lock()` | 要配合下一章的条件变量，或者中途要释放 |
| `std::scoped_lock` | 一次锁住几个 mutex | 要同时拿两把锁。它内部会避免「你等我、我等你」的死锁 |

Table: 三种锁守卫

锁和数据之间的关系只写在注释里，编译器不会检查。所以**每一处**访问 `n` 的代码都要加锁，只读的也要，漏掉一处就还是数据竞争。

> [!NOTE] Java 经验参照：synchronized 与 ReentrantLock
> `lock_guard` 的用法接近 `synchronized (m) { ... }`，`unique_lock` 接近 `ReentrantLock`。两点不同：Java 的两种锁都可以重入，`std::mutex` 不行；`ReentrantLock` 要手写 `finally { lock.unlock(); }`，C++ 由守卫的析构函数完成。

### 2. 显存分配器：能重入的锁

在 GPU 上创建 `Tensor`，要向显存分配器要一块显存。每张卡有一个分配器，记着哪些块空闲、哪些在用，所有线程共用。所以它的每个对外的函数，第一件事都是加锁：

```cpp title="c10/cuda/CUDACachingAllocator.cpp（节选）"
class DeviceCachingAllocator {
 private:
  // lock around all operations
  mutable std::recursive_mutex mutex;
  // ...
  void free(Block* block) {
    std::shared_ptr<GatheredContext> context =
        maybeGatherContext(RecordContext::ALL);
    std::lock_guard<std::recursive_mutex> lock(mutex);
    free_locked(block, context);
  }
```

它用的是 `std::recursive_mutex`，因为 `std::mutex` **不能重入**：一个线程已经持有锁，再锁一次是未定义行为，通常表现为卡死。分配器里就有这种情况：`setCheckpointPoolState()` 要把一个显存池恢复成以前的样子，加锁之后，会调用上面的 `free()` 逐块释放，`free()` 又加一次锁。

`recursive_mutex` 记着是哪个线程持有它、拿了几次。同一个线程再锁只是把次数加一，解锁到 0 次才真正释放。

不过它不是默认选择。另一种更常见的写法是拆成两个函数：对外的 `free()` 只管加锁，干活的 `free_locked()` 假定锁已经拿到了，内部互相调用时用后一个。上面的代码里两种都有。

锁成员前面的 `mutable`，表示它在 `const` 函数里也可以改。`getStats() const` 只读不改，但也要加锁，而加锁会修改 `mutex`。锁不算对象的内容，这是 `mutable` 最常见的用途。

### 3. 死锁：持有一把锁，去等另一把

`free()` 的第一行 `maybeGatherContext()` 写在加锁**之前**，这是故意的。`malloc()` 里同样的地方有一段注释：

```cpp title="c10/cuda/CUDACachingAllocator.cpp（节选）"
  Block* malloc(size_t orig_size, cudaStream_t stream) {
    // done outside the lock because we don't know what locks the recorder needs
    // to have...
    auto context = maybeGatherContext(RecordContext::STATE);

    std::unique_lock<std::recursive_mutex> lock(mutex);
```

它的作用是记下「这块显存是哪行代码要的」，要读 Python 的调用栈，因此可能要拿 Python 的全局锁 GIL。如果写在加锁之后，就可能出现下面的情形：

| 线程 1 | 线程 2 |
|---|---|
| 拿到分配器的锁 | 获取到 GIL |
| 要记调用栈，**等 GIL** | 要分配显存，**等分配器的锁** |
| 永远等不到 | 永远等不到 |

Table: 两个线程各持有一把锁，等对方手里的那把

这就是**死锁**。没有报错，CPU 占用是 0，程序就停在那里。PyTorch 的另一处注释画的正是这张表：

```text title="torch/csrc/profiler/python/combined_traceback.cpp"
// T0: GIL Lock -> Call Allocator    ->| Waiting Device Lock
// T1: Call Allocator -> Device Lock ->| Waiting GIL Lock
```

避免它有三条：

- **能不同时拿两把就不拿**：像上面这样，把要用别的锁的事挪到加锁之前。
- **持有锁的时候，不要调用别人传进来的函数**：你不知道它里面会拿什么锁。
- **必须同时拿两把时，所有地方按同一个顺序拿**，或者用 `std::scoped_lock lock(a, b);` 一次拿到。

C++ 代码和 GIL 之间的死锁最常见，[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)会专门讲。

### 4. 读写锁 `std::shared_mutex`

有的数据查得多、改得少，例如一张注册表：启动时写进去，之后一直在查。两个线程都只是查，本来不会互相影响，用 `mutex` 却要一个等一个。**读写锁**让读的人可以一起进来：

```cpp title="ex05_shared_mutex.cpp（节选）"
std::map<std::string, int> registry;     // 名字 -> 通信组编号
std::shared_mutex m;                     // 保护 registry

void add(const std::string& name, int id) {
  std::unique_lock lock(m);              // 写：独占
  registry[name] = id;
}

int find(const std::string& name) {
  std::shared_lock lock(m);              // 读：可以和别的读同时进来
  ++inside;
  while (inside < 2) {}                  // 等另一个读者也进来；换成 std::mutex 会永远等下去
  return registry.at(name);
}
```

```text title="输出：两个线程各查一次，再试试读的时候能不能写"
both readers were inside: dp=0 tp=1
writer can enter: 0
```

同一把锁，两种拿法：`std::shared_lock` 是共享的，`std::unique_lock` 是独占的。

![普通的 mutex 让读者一个一个来，shared_mutex 让读者同时进来，写者都要独占](/img/in-post/cpp-concurrency-part-1-locks-and-atomics-rwlock.svg)

PyTorch 用它保护通信组的注册表。能被 `torch.compile` 编译的那一套通信算子，参数里只写通信组的名字，执行时再按名字查出对象，所以查得很频繁：

```cpp title="torch/csrc/distributed/c10d/GroupRegistry.cpp（裁短）"
class GroupRegistry {
 public:
  void register_group(
      const std::string& group_name,
      c10::intrusive_ptr<c10d::ProcessGroup> group) {
    std::unique_lock write_lock(lock_);
    auto [_, inserted] = registry_.try_emplace(group_name, std::move(group));
    // ... 重名就报错
  }

  c10::intrusive_ptr<c10d::ProcessGroup> resolve_group(const std::string& group_name) {
    std::shared_lock read_lock(lock_);
    auto it = registry_.find(group_name);
    // ... 找不到就报错
    // !ref weak
    auto group = it->second.lock();
    // ...
    return group;
  }

 private:
  std::map<std::string, c10::weak_intrusive_ptr<c10d::ProcessGroup>> registry_;
  std::shared_mutex lock_;
};
```

- **`std::unique_lock write_lock(lock_);`**：没有写 `<std::shared_mutex>`，编译器从参数推导出来。
- **[`it->second.lock()`](#weak) 和锁无关**：表里存的是弱引用，`lock()` 是把它换成强引用，对象已经销毁就得到空指针（[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)）。

读写锁自己也要记「里面有几个读者」，比 `mutex` 慢一点。只有读远多于写、每次读的时间又不太短时才划算。

> [!NOTE] Java 经验参照：ReentrantReadWriteLock
> 用法相同，少了「可重入」：同一个线程持有读锁再去获取写锁，在 C++ 里会卡住；持有写锁再获取读锁也不行。

## 四、条件变量与 `future`：等另一个线程

### 1. 没有任务时怎么等

线程池的工作线程一直在做同一件事：从队列里取一个任务，做完，再取下一个。队列空了怎么办？不停地加锁、看一眼、解锁，会白白占满一个核。应该睡着，有任务时再被叫醒。这就是**条件变量** `std::condition_variable`：

- **`cv.wait(lock, 条件)`**：条件不成立就解开锁，睡着。被叫醒后重新加锁，再查一次条件。
- **`cv.notify_one()`**：叫醒一个正在等的线程。`notify_all()` 叫醒所有的。

`wait` 的第二个参数是一个 lambda，它等价于这个循环：

```cpp title="cv.wait(lock, 条件) 等价于"
while (!条件()) cv.wait(lock);
```

必须是循环，不能只查一次，有两个原因。一是线程可能在没有人 `notify` 时自己醒来，这叫**虚假唤醒**，标准允许它发生。二是被叫醒之后、重新拿到锁之前，任务可能已经被别的线程取走了。所以**永远用带条件的 `wait`**。

`wait` 睡着之前要解锁，否则放任务的线程拿不到锁，永远没法往队列里放。所以这里必须用中途能解锁的 `unique_lock`。

### 2. 四十行的线程池

```cpp title="ex06_queue.cpp（节选）"
class ThreadPool {
  std::queue<std::function<void()>> tasks_;
  bool stop_ = false;
  std::mutex mutex_;                     // 保护上面两个
  std::condition_variable cv_;
  std::vector<std::thread> threads_;

  void loop() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
      // !ref wait
      cv_.wait(lock, [&] { return !tasks_.empty() || stop_; });
      if (tasks_.empty()) return;        // 醒来是因为 stop_
      std::function<void()> task = std::move(tasks_.front());
      tasks_.pop();
      // !ref unlock +2
      lock.unlock();                     // 执行任务时不持有锁
      task();
      lock.lock();
    }
  }

 public:
  explicit ThreadPool(int n) {
    for (int i = 0; i < n; ++i) threads_.emplace_back([this] { loop(); });
  }
  // !ref dtor +8
  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_all();                    // 叫醒所有线程
    for (std::thread& t : threads_) t.join();
  }
  // !ref run +6
  void run(std::function<void()> task) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      tasks_.push(std::move(task));
    }
    cv_.notify_one();                    // 叫醒一个
  }
};
```

```cpp title="ex06_queue.cpp：把 1 到 100 加起来"
int main() {
  std::atomic<int> sum{0};
  {
    ThreadPool pool(2);
    for (int i = 1; i <= 100; ++i) pool.run([&sum, i] { sum += i; });
  }                                      // 析构：做完剩下的任务，等线程结束
  std::printf("sum=%d\n", sum.load());
}
```

```text title="输出"
sum=5050
```

- **[取任务](#wait)**：队列非空，或者要停了，才继续往下走。
- **[执行时释放锁](#unlock)**：持有锁执行，别的线程就取不了任务，等于只有一个线程在工作。任务里如果又调 `pool.run()`，还会自己等自己。这就是上一章说的，持有锁时不要调用别人传进来的函数。
- **[放任务](#run)**：改队列时加锁，`notify` 放在锁外面，这样被叫醒的线程能立刻拿到锁。
- **[析构](#dtor)**：设标志，叫醒所有人，等它们结束。少了 `join`，`std::thread` 析构时会终止整个程序。

两个工作线程做三个任务，一种可能的过程：

![两个工作线程、三个任务：队列空时等待，非空时直接取](/img/in-post/cpp-concurrency-part-1-locks-and-atomics-pool-timeline.svg)

T3 放进来时没有人在等，`notify_one` 什么也没叫醒。这没有关系：W1 做完 T1 后先查条件，发现队列非空，就不会睡下。

### 3. 真实的 `c10::ThreadPool`

```cpp title="c10/core/thread_pool.cpp（裁短）"
void ThreadPool::main_loop(std::size_t index) {
  std::unique_lock<std::mutex> lock(mutex_);
  while (running_) {
    condition_.wait(lock, [&]() { return !tasks_.empty() || !running_; });
    if (!running_) {
      break;
    }
    {
      task_element_t tasks = std::move(tasks_.front());
      tasks_.pop();
      --available_;
      lock.unlock();
      try {
        tasks.no_id();                    // 执行任务
      } catch (const std::exception& e) {
        LOG(ERROR) << "Exception in thread pool task: " << e.what();
      }
      // ...
    }
    lock.lock();
    ++available_;
    if (tasks_.empty() && available_ == total_) {
      complete_ = true;
      completed_.notify_one();
    }
  }
}
```

骨架完全相同，多了三件事：

- **异常**：任务抛出的异常在这里被接住，记一条日志。异常如果跑出线程的函数，整个进程就会终止。
- **等全部做完**：`available_` 记着有几个线程空闲，都空闲了就通知 `completed_`，另一个函数 `waitWorkComplete()` 在上面等。
- **停止的方式**：`running_` 变成 `false` 就立刻退出，队列里剩下的任务不再执行。上面的小例子会做完再停。

> [!NOTE] Java 经验参照：Condition 与 ExecutorService
> Java 的 `Condition` 由 `lock.newCondition()` 创建，绑在那把锁上；C++ 的条件变量不绑定，`wait` 时把锁传进去。虚假唤醒两边都有，Java 要自己写 `while`。另外，这样的线程池在 Java 里直接用 `ExecutorService`，C++ 标准库没有，所以 c10、ATen、autograd 各写了一个，读源码时会反复看到「mutex + condition_variable + queue」这三样。

### 4. 拿回结果：`std::promise` 与 `std::future`

线程池的 `run()` 只管把任务交出去，任务算出了什么、有没有抛异常，调用方都不知道。要拿回结果，用一对东西：

- **`std::promise<T>`**：交给干活的线程，算好了往里放。
- **`std::future<T>`**：留在自己手里，从里面取。

```cpp title="ex07_future.cpp（节选）"
std::future<int> square(int x) {
  std::promise<int> promise;
  // !ref pair
  std::future<int> future = promise.get_future();
  std::thread worker([promise = std::move(promise), x]() mutable {
    try {
      if (x < 0) throw std::invalid_argument("x is negative");
      promise.set_value(x * x);                          // 交结果
    // !ref exc +2
    } catch (...) {
      promise.set_exception(std::current_exception());   // 交异常
    }
  });
  worker.detach();                       // 不等它，结果从 future 拿
  return future;
}

int main() {
  // !ref get
  std::printf("%d\n", square(7).get());  // get()：没好就等，好了就取走
  try {
    square(-1).get();                    // 异常在这里重新抛出
  } catch (const std::exception& e) {
    std::printf("caught in main: %s\n", e.what());
  }

  std::promise<int> never;               // 没有人会给它结果
  std::future<int> f = never.get_future();
  // !ref timeout
  bool timeout = f.wait_for(std::chrono::milliseconds(50)) == std::future_status::timeout;
  std::printf("timeout: %d\n", timeout);
}
```

```text title="输出"
49
caught in main: x is negative
timeout: 1
```

- **[一对](#pair)**：`future` 从 `promise` 里取出来，两者指向堆上同一块状态，里面是一个值、一个异常、一个「好了没有」。
- **[取结果](#get)**：`get()` 等到有结果再返回。它把结果移动出来，所以只能调一次。
- **[异常也能带过来](#exc)**：异常不能跑出线程的函数，否则整个进程终止。先接住存起来，调用方 `get()` 时在自己的线程上重新抛出。
- **[不想一直等](#timeout)**：`wait_for` 最多等这么久，返回到底是好了还是超时了。

```mermaid
%% 图：promise 和 future 共用一块状态，结果从工作线程交到调用方
sequenceDiagram
    participant M as 调用方
    participant S as 共享状态
    participant W as 工作线程
    M->>S: 创建 promise 和 future
    M->>W: 启动线程，移动进 promise
    M->>S: future.get()，还没好，睡着等
    W->>W: 计算 7 * 7
    W->>S: promise.set_value(49)
    S-->>M: 叫醒，返回 49
```

它里面没有新东西，就是前两节的一把锁加一个条件变量，标准库替你包好了。

> [!NOTE] std::async 与它返回的 future
> `std::async(std::launch::async, f)` 一步做完「启动线程、交结果」，返回 `future`。要留意：这种 `future` 析构时会**等任务做完**，所以不能扔掉返回值，`std::async(...)` 单独写一行，等于同步调用。`promise` 取出来的 `future` 没有这个行为。

> [!NOTE] Java 经验参照：CompletableFuture
> `promise` 加 `future` 合起来相当于一个 `CompletableFuture`：`complete()` 对应 `set_value()`，`completeExceptionally()` 对应 `set_exception()`。Java 的 `get()` 可以调多次，还能用 `thenApply()` 接着处理；`std::future` 都不行，这正是 PyTorch 自己写一个的原因。

### 5. PyTorch 自己的 `Future`

`torch.futures.Future`、`dist.all_reduce(..., async_op=True)` 之后的 `work.get_future()`，背后都是 C++ 的 `c10::ivalue::Future`。去掉和 GPU 有关的部分，核心是两个函数：

```cpp title="aten/src/ATen/core/ivalue_inl.h（裁短）"
  void wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    finished_cv_.wait(lock, [&]() -> bool { return completed_; });
    synchronizeWithCurrentStreams();
  }

  void markCompleted(IValue value, /* ... */) {
    // ...
    std::unique_lock<std::mutex> lock(mutex_);
    // ... 已经完成过就报错
    // !ref set +1
    value_ = std::move(value);
    completed_ = true;
    // ...
    // !ref swap +6
    std::vector<FutureCallback> cbs;
    cbs.swap(callbacks_);
    lock.unlock();

    finished_cv_.notify_all();
    for (const auto& callback : cbs) {
      invokeCallback(callback.callback, callback.uses_future);
    }
  }
```

- **[改状态时持有锁](#set)**：值和「完成」标志一起变，等待的人不会看到一半。
- **[先解锁，再通知、再跑回调](#swap)**：回调是别人传进来的函数，不能持有锁调用。所以先把整个列表换到局部变量里，解了锁再逐个执行。

`callbacks_` 是它比 `std::future` 多出来的东西：

| | `std::future` | `c10::ivalue::Future` |
|---|---|---|
| 装什么 | 编译时定好的 `T` | `IValue`，运行时才知道是哪种类型 |
| 几个人能取 | 一个，取一次 | 任意多个，由引用计数管理 |
| 完成后接着做 | 不支持 | `addCallback()`、`then()`，后者返回一个新的 `Future` |
| 结果在 GPU 上 | 不管 | `wait()` 让当前 stream 排在算结果的那条 stream 后面 |

Table: 标准库的 future 与 PyTorch 的 Future

最后一行说明「完成」指的是什么：GPU 上的结果，`wait()` 返回时可能还没算出来，只保证之后提交的 kernel 会排在它后面。

## 五、`std::atomic`：不可分割的读改写

### 1. 一步完成

只是给一个整数加一，用锁太重了。CPU 本来就有「读、加、写一步完成」的指令，`std::atomic` 就是用它：

```cpp title="ex08_atomic.cpp（节选）"
std::atomic<int> n{0};

void add() {
  for (int i = 0; i < 100000; ++i) n.fetch_add(1);
}
```

```text title="输出"
200000
```

回到第二章那张图的下半部分：A 的加一从 5 到 6，中间不会有人插进来，B 只能在它之前或之后，结果一定是 7。

| 操作 | 作用 |
|---|---|
| `n.load()` | 读 |
| `n.store(v)` | 写 |
| `n.fetch_add(k)`、`n.fetch_sub(k)` | 加、减，**返回原来的值** |
| `n.exchange(v)` | 写入新值，返回原来的值 |
| `n.compare_exchange_weak(old, v)` | 现在的值等于 `old` 才写入 `v`，返回是否写成功 |

Table: std::atomic 的常用操作

`++n`、`n += k` 用在 `atomic` 上也是一步完成的；`n = n + 1` 不是，它是一次读加一次写。

### 2. 两个一步，合起来不是一步

每个操作都不可分割，连着写两个就又有空隙了。还剩一张票，两个线程来抢：

```cpp title="ex09_atomic_two_steps.cpp（节选）"
std::atomic<int> tickets{1};             // 只剩一张票
std::atomic<int> looked{0};

void wrong(int* got) {
  if (tickets.load() > 0) {              // 第一步：看
    ++looked;
    while (looked < 2) {}                // 让两个线程都停在两步中间
    tickets.fetch_sub(1);                // 第二步：减
    *got = 1;
  }
}

void right(int* got) {
  int left = tickets.load();
  while (left > 0 && !tickets.compare_exchange_weak(left, left - 1)) {}   // 没变过才减
  *got = left > 0;
}
```

```text title="输出"
load, then fetch_sub  : sold 2, left -1
compare_exchange      : sold 1, left 0
```

`wrong` 里没有数据竞争，ThreadSanitizer 不会报，但逻辑是错的：两个线程都看到还有一张，都减了一。`looked` 只是为了让这个交错每次都发生。

`right` 把「看」和「减」合成了一步。`compare_exchange_weak(left, left - 1)` 的意思是：如果 `tickets` 现在还等于 `left`，就改成 `left - 1`；如果已经被别人改过，就不写，把现在的值放进 `left`，返回 `false`，循环再试一次。

### 3. 用锁还是用 `atomic`

- **只有一个数**，每次修改都能写成一个操作：用 `atomic`。计数器、标志位、引用计数都是。
- **几个数据要一起变**，或者是 `std::queue`、`std::vector` 这样的容器：用锁。
- **拿不准**：用锁。先写对，发现它慢了再换。

> [!NOTE] atomic 也可能在内部用锁
> `std::atomic<T>` 的 `T` 太大，CPU 没有对应的指令时，标准库会在内部加锁来实现，程序照样正确，只是失去了意义。所以关键的地方会加一行编译期检查，例如 `c10/util/intrusive_ptr.cpp` 里的 `static_assert(std::atomic<uint64_t>::is_always_lock_free);`。一般只用整数、`bool` 和指针。

### 4. `LeftRight`：读的人完全不用等

Dispatcher 有一张表，从算子名查到算子（[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html)）。它只在加载库时写，之后只读，而且可能有很多线程同时在查。读写锁在写的时候仍要让所有读者等着，PyTorch 在这里更进一步，用**两份数据加几个 `atomic`**，让读的人永远不用等：

```cpp title="aten/src/ATen/core/dispatch/Dispatcher.h（节选）"
  LeftRight<ska::flat_hash_map<OperatorName, OperatorHandle>>
      operatorLookupTable_;
```

同一张表存左右两份，读者只看其中一份。要注册新算子 `mul` 时：

![LeftRight 注册一个新算子 mul：两份轮流改，读者一直有一份完整的可看](/img/in-post/cpp-concurrency-part-1-locks-and-atomics-left-right.svg)

- **先改没人看的那份**，改好再让新读者看过来。
- **等旧读者走完**，才去改另一份。每个读者进来时把计数加一，离开时减一，所以知道还有没有人。

读的代码只有两步，一次原子加、一次原子读，没有锁：

```cpp title="c10/util/LeftRight.h（节选）"
  template <typename F>
  auto read(F&& readFunc) const {
    detail::IncrementRAII _increment_counter(           // 构造时加一，析构时减一
        &_counters[_foregroundCounterIndex.load()]);

    return std::forward<F>(readFunc)(_data[_foregroundDataIndex.load()]);
  }
```

代价是占两份内存，每次写要做两遍，还得等旧读者。源码的注释说得很直接：PyTorch 里很少用它，拿不准就不要用。自己的代码里，读写锁通常已经够了。

## 六、内存序：看到标志，就能看到数据

### 1. 一个线程准备数据，另一个线程等

到目前为止，`atomic` 只管它自己这一个数。更常见的情况是，它旁边还有别的数据：

```cpp title="message.cpp（节选）"
int payload = 0;                         // 普通变量
std::atomic<bool> ready{false};

void producer() {
  payload = 42;                                    // A
  ready.store(true, std::memory_order_release);    // B
}
void consumer() {
  while (!ready.load(std::memory_order_acquire)) {}  // C
  std::printf("%d\n", payload);                      // D
}
```

`ready` 是标志，意思是「数据准备好了」。消费者看到标志为 `true`，就去读 `payload`，希望读到 42。

这不是理所当然的。编译器和 CPU 为了快，会调整读写的顺序，只要在**同一个线程**里看不出差别就行。对生产者自己来说，先写 `payload` 还是先写 `ready` 没有差别；对消费者就有了：标志先到，数据还没到。

`release` 和 `acquire` 就是用来禁止这种调整的，它们成对使用：

- **写标志用 `release`**：在它之前的写，都不能挪到它后面。
- **读标志用 `acquire`**：在它之后的读，都不能挪到它前面。

合起来是一条规则：**读到了标志，就一定看得到写标志之前的所有写入**。

```mermaid
%% 图：release / acquire 配对建立 happens-before：sequenced-before 与 synchronizes-with 两种边拼出第三种
flowchart LR
    A["(A) payload = 42"] -->|sequenced-before| B["(B) ready.store(true, release)"]
    B -->|synchronizes-with| C["(C) ready.load(acquire) == true"]
    C -->|sequenced-before| D["(D) read payload"]
    A -.->|happens-before| D
```

图里的英文是标准里的说法，源码注释经常用到：同一个线程里的先后叫 sequenced-before；release 写和读到它的 acquire 读之间叫 synchronizes-with；几条连起来，A 就 happens-before D，也就是 D 一定看得到 A。

如果把 B 和 C 都改成 `relaxed`，中间那条边就没有了。这时 `payload` 是一个没有保护的普通变量，构成数据竞争，是未定义行为。ThreadSanitizer 对两种写法的结论正好相反：

```text title="ThreadSanitizer 检查 message.cpp"
message.cpp : clean
message.cpp -DWRITE=std::memory_order_relaxed -DREAD=std::memory_order_relaxed: race
```

在 x86 的机器上直接运行 `relaxed` 版本，多半还是会输出 42，因为 x86 自己很少调整顺序；换到 ARM 上，或者换一个优化级别，就不好说了。所以这类错误要靠规则和工具来发现，不能靠试。

锁也遵守同一条规则：解锁相当于 `release`，加锁相当于 `acquire`。所以用锁的时候不需要考虑内存序。

### 2. 六种内存序，常用的五种

`std::atomic` 的每个操作都可以带一个内存序参数：

| 内存序 | 保证什么 | 用在哪里 |
|---|---|---|
| `memory_order_relaxed` | 只保证这个数自己不出错，不管旁边的数据 | 计数、统计、引用计数加一 |
| `memory_order_acquire` | 读到标志后，看得到对方之前的写入 | 读标志 |
| `memory_order_release` | 自己之前的写入，对读到标志的线程可见 | 写标志 |
| `memory_order_acq_rel` | 一次读改写，同时有上面两种保证 | 引用计数减一 |
| `memory_order_seq_cst` | 除了上面的，还保证所有线程看到的先后顺序一致 | 不写参数时的默认值 |

Table: std::atomic 的内存序

还有一个 `memory_order_consume`，编译器都把它当作 `acquire`，不用管。

**不写参数就是最强的 `seq_cst`**。它不会因为顺序太弱而出错，只是有时慢一点。自己写代码时用默认值就好；确实是热点再换成更弱的，并像 `intrusive_ptr.h` 那样，写一段注释说明为什么够用。

> [!NOTE] volatile 与线程无关
> C++ 的 `volatile` 只是告诉编译器「这个变量可能被硬件修改，别省掉读写」，不保证不可分割，也不保证顺序。Java 的 `volatile` 对应的是 C++ 的 `std::atomic`，而且大致相当于最强的那一档 `seq_cst`。

### 3. 引用计数加一：`relaxed`

`Tensor` 的引用计数是源码里最有名的例子。两个线程各持有一个 `Tensor`，指向同一个 `TensorImpl`，拷贝时都去加同一个计数，销毁时都去减。加的时候用 `relaxed`：

```cpp title="c10/util/intrusive_ptr.h"
// The only requirement for refcount increment is that it happens-before
// decrement, so no additional memory ordering is needed.
inline uint64_t atomic_combined_refcount_increment(
    std::atomic<uint64_t>& combined_refcount,
    uint64_t inc) {
  return combined_refcount.fetch_add(inc, std::memory_order_relaxed) + inc;
}
```

要加一，说明你手里已经有一个 `Tensor`，正在拷贝它。计数至少是 1，对象不会在这时消失。加一也不是标志，没有人会因为看到计数变大，就去读别的数据。所以只要求两个线程同时加时不丢，`relaxed` 正好够用。

### 4. 引用计数减一：`acq_rel`，因为最后一个要负责 `delete`

减到 0 的线程要 `delete` 对象，析构函数会读它的成员。别的线程放手之前可能刚改过这些成员，这些修改必须看得到。三个线程依次放手：

![三个线程先后放掉引用，最后一个负责 delete](/img/in-post/cpp-concurrency-part-1-locks-and-atomics-three-drops.svg)

- **T1 先写再减**：这次减是一个「我用完了」的标志，所以要 `release`。
- **T3 减到 0**：它要看到前面所有人的写入，所以要 `acquire`。

问题是，减之前谁也不知道自己是不是最后一个，要等 `fetch_sub` 返回才知道。所以每次减都同时带上两种，也就是 `acq_rel`：

```cpp title="c10/util/intrusive_ptr.h"
// To get this ordering, all non-final decrements must synchronize-with the
// final decrement. So all non-final decrements have to store-release while the
// final decrement has to load-acquire, either directly or with the help of
// fences. But it's easiest just to have all decrements be acq-rel. And it turns
// out, on modern architectures and chips, it's also fastest.
inline uint64_t atomic_combined_refcount_decrement(
    std::atomic<uint64_t>& combined_refcount,
    uint64_t dec) {
  return combined_refcount.fetch_sub(dec, std::memory_order_acq_rel) - dec;
}
```

把减改成 `relaxed`，ThreadSanitizer 立刻报错：

```text title="ThreadSanitizer 检查 refcount.cpp"
refcount.cpp : clean
refcount.cpp -DORDER=std::memory_order_relaxed: race
```

> [!NOTE] T1 和 T3 之间隔着 T2，还算配对吗
> 算。T3 读到的值是 T2 写的，不是 T1 写的，看上去断开了。但标准规定，一次 `release` 写之后，如果跟着的都是 `fetch_sub` 这样的读改写，这条链就一直有效，读到链上任何一个值，都算和开头的那次配对。

### 5. `intrusive_ptr` 里的其他几处

理解了这两条，`intrusive_ptr` 里其余的内存序也就都能看懂了：

| 操作 | 内存序 | 为什么够用 |
|---|---|---|
| 刚 `new` 出来，计数写成 1 | `relaxed` | 还没有别的线程知道这个对象。直接写也比原子加便宜，在 x86 上就是一次普通的写入 |
| `use_count()` | `relaxed` | 只用来看看，读到的下一刻就可能过时 |
| 放手时先读一次，发现只有自己持有 | `acquire` | 相当于「减到 0」的那一次，要看到别人之前的写入。之后直接 `delete`，省掉一次较慢的原子减 |

Table: intrusive_ptr 里的其他内存序

最后一行要求强引用和弱引用的计数都是 1。这时没有别人持有任何一种引用，也就没有人能再加一，可以跳过减法。计数的布局见[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)。

> [!NOTE] 引用计数是安全的，内容不是
> 几个线程可以放心地各自拷贝、销毁指向同一个对象的 `Tensor`。但同时往它的数据里写，或者一个写一个读，仍然是数据竞争，要自己加锁或分开写。另外，两个线程共用**同一个** `Tensor` 变量，一个给它赋值、一个在拷贝它，也是数据竞争，因为变量里的指针不是原子的。`std::shared_ptr` 也是这样。

> [!NOTE] 标准库的 shared_ptr 怎么选
> libc++ 和 c10 相同，加用 `relaxed`，减用 `acq_rel`。libstdc++ 的加和减都用 `acq_rel`，比需要的强，同样正确。Java 的 `AtomicInteger.incrementAndGet()` 则相当于最强的 `seq_cst`。

### 6. 跨进程的标志（进阶，可先跳过）

vLLM 的 CPU 后端用共享内存在几个进程之间传数据，同样是「数据加标志」：

```cpp title="vLLM v0.35.0 csrc/cpu/shm.cpp（裁短）"
  char get_ready_stamp(int idx) const {
#if defined(__aarch64__) || defined(__powerpc64__)
    return _ready_thread_stamp[idx].load(std::memory_order_acquire);
#else
    return _ready_thread_stamp[idx];          // volatile char
#endif
  }

  void commit_ready_stamp() {
#if defined(__aarch64__) || defined(__powerpc64__)
    _ready_thread_stamp[local_stamp_buffer_idx].store(
        _curr_thread_stamp[local_stamp_buffer_idx].load(std::memory_order_relaxed),
        std::memory_order_release);
#else
    _mm_mfence();
    _ready_thread_stamp[local_stamp_buffer_idx] =
        _curr_thread_stamp[local_stamp_buffer_idx];
#endif
  }
```

ARM 分支是标准写法：`release` 写标志，`acquire` 读标志。x86 分支用 `volatile` 加一条 `_mm_mfence()` 指令，依赖的是 x86 很少调整顺序这一点，换个平台就不对了，所以才需要两份。自己写的时候用 `std::atomic`，一份代码在所有平台上都对。

## 七、只初始化一次

有些东西第一次用到时才创建：一张表、一组 stream、一块显存。几个线程可能同时「第一次用到」，要保证只创建一次，而且没创建完之前，谁也不能拿去用。

### 1. 函数里的 `static` 变量

最简单的办法不用写任何同步代码。C++ 保证函数里的 `static` 局部变量只初始化一次，几个线程同时到达时，一个去做，其他的等它做完：

```cpp title="c10/cuda/CUDAStream.cpp（节选）"
void initCUDAStreamsOnce() {
  // Inits default streams (once, globally)
  auto static init_flag [[maybe_unused]] = [] {
    initGlobalStreamState();
    return true;
  }();
```

这里真正要的不是变量，而是「跑一次 `initGlobalStreamState()`」。于是写一个 lambda，末尾的 `()` 表示当场调用，用它的返回值初始化一个 `static` 变量。这个写法在 PyTorch 里很常见，看到 `static` 后面跟着一个立刻调用的 lambda，意思就是「这段代码只跑一次」。

### 2. `call_once`：每张卡各一次

`static` 变量整个进程只有一个。如果要「每张卡各初始化一次」，就要自己准备一组标志：

```cpp title="ex10_call_once.cpp（节选）"
std::once_flag flags[2];                 // 每张卡一个
std::atomic<int> created{0};

void use(int device) {
  std::call_once(flags[device], [] { ++created; });   // 别的线程会等它做完
}

int main() {
  std::vector<std::thread> threads;
  for (int i = 0; i < 8; ++i) threads.emplace_back(use, i % 2);
  for (std::thread& t : threads) t.join();
  std::printf("8 threads, 2 devices: initialized %d times\n", created.load());
}
```

```text title="输出"
8 threads, 2 devices: initialized 2 times
```

CUDA 的 stream 池就是这样。第一次在某张卡上调用 `torch.cuda.Stream()`，才为这张卡建好一批 stream，放进池里：

```cpp title="c10/cuda/CUDAStream.cpp（节选）"
std::array<c10::once_flag, C10_COMPILE_TIME_MAX_GPUS> device_flags;
```

```cpp title="c10/cuda/CUDAStream.cpp 的 getStreamFromPool（节选）"
  c10::call_once(
      device_flags[device_index], initDeviceStreamState, device_index);
```

### 3. 里面怎样实现：双重检查

上面用的是 `c10::call_once`，PyTorch 自己写的一个，注释说是为了避开 `std::call_once` 的死锁问题。它只有十几行，正好是前两章的综合：

```cpp title="c10/util/CallOnce.h（裁短）"
template <typename Flag, typename F, typename... Args>
inline void call_once(Flag& flag, F&& f, Args&&... args) {
  // !ref fast +2
  if (C10_LIKELY(flag.test_once())) {       // init_.load(std::memory_order_acquire)
    return;
  }
  flag.call_once_slow(std::forward<F>(f), std::forward<Args>(args)...);
}

  void call_once_slow(F&& f, Args&&... args) {
    // !ref again +3
    std::lock_guard<std::mutex> guard(mutex_);
    if (init_.load(std::memory_order_relaxed)) {
      return;
    }
    std::invoke(std::forward<F>(f), std::forward<Args>(args)...);
    // !ref publish
    init_.store(true, std::memory_order_release);
  }
```

- **[第一次检查](#fast)**：绝大多数调用在这里就返回了，不用加锁。`acquire` 保证看到 `true` 时，也看得到初始化的结果。
- **[加锁后再查一次](#again)**：两个线程可能同时通过第一次检查。先拿到锁的去做，后拿到的要再看一眼，发现已经做完，就直接返回。这里用 `relaxed` 就够，先后由锁保证。
- **[最后才设标志](#publish)**：`release` 保证别的线程看到标志时，前面的初始化都已完成。

这种写法叫**双重检查**。顺序不能反：先设标志再初始化，别的线程就会拿到半成品。

### 4. 必须自己写的情形：vLLM 的工作区

能用 `static` 就用 `static`，每个对象各一次就用 `call_once`，一般不需要自己写双重检查。vLLM 有一处例外。一个 CUDA kernel 需要在每张卡上准备一块工作区，第一次用时分配，以后一直用：

```cpp title="vLLM v0.35.0 csrc/hy_v4_ihc_kernels.cu（裁短）"
inline CoopWorkspace const* coop_workspace(int device, cudaStream_t stream) {
  static std::atomic<CoopWorkspace*> cache[kMaxDevices] = {};
  static std::mutex mutex;
  // !ref wfast +3
  CoopWorkspace* ws = cache[device].load(std::memory_order_acquire);
  if (ws != nullptr) {
    return ws;
  }
  // ...
  // !ref wagain +4
  std::lock_guard<std::mutex> lock(mutex);
  ws = cache[device].load(std::memory_order_acquire);
  if (ws != nullptr) {
    return ws;
  }
  // ... cudaMalloc 分配，cudaMemset 清零
  ws = new CoopWorkspace{ /* ... */ };
  // !ref wpublish
  cache[device].store(ws, std::memory_order_release);
  return ws;
}
```

步骤和 `call_once` 一样：[先不加锁查一次](#wfast)，[加锁后再查一次](#wagain)，[最后才写](#wpublish)。不同的是标志换成了指针本身：非空就表示准备好了，它指向的内容就是数据。

它不能用 `call_once`，是因为这次初始化可能做不成：正在录制 CUDA Graph 时不能分配显存，要返回空指针，这次先用不需要工作区的 kernel，等下次再试。`call_once` 只要正常返回，就算做过了，不会有下一次。

## 八、综合：`ProcessGroupNCCL` 的后台线程

### 1. 哪些线程，共用什么

调用一次 `dist.all_reduce()`，训练线程只是把任务提交给 GPU，然后继续往下走。这次通信有没有完成、有没有超时，要有人盯着。训练线程自己做不了，它可能正卡在别的地方，所以每个通信组有两个后台线程：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
%% 图：ProcessGroupNCCL 的三个线程和它们共用的数据，每一份用什么保护
flowchart LR
    subgraph TH["线程"]
        direction TB
        T1["<b>训练线程</b><br/>• 发起通信，登记一条<br/>• 退出时设停止标志"]
        T2["<b>watchdog 线程</b><br/>• 每 100 毫秒查一遍表<br/>• 完成的删掉，超时的报错"]
        T3["<b>heartbeat monitor 线程</b><br/>• 每 8 分钟看一次心跳<br/>• 没有变化，说明 watchdog 卡住了"]
    end
    subgraph DATA["共用的数据"]
        direction TB
        D1["<b>workMetaList_</b><br/>• 正在进行的通信，一个链表<br/>• 用 workMetaListMutex_ 保护"]
        D2["<b>terminateProcessGroup_</b><br/>• 要不要停<br/>• std::atomic"]
        D3["<b>heartbeat_</b><br/>• watchdog 每查一轮就加一<br/>• std::atomic"]
    end
    T1 -- "加锁，放入" --> D1
    T2 -- "加锁，检查、删除" --> D1
    T1 -- "写 true" --> D2
    T2 -- "读" --> D2
    T2 -- "加一" --> D3
    T3 -- "读" --> D3
    classDef th fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef lock fill:#fde7c8,stroke:#c98a00,color:#222
    classDef atom fill:#e8f5e9,stroke:#2e7d32,color:#222
    class T1,T2,T3 th
    class D1 lock
    class D2,D3 atom
```

选择的理由正是第五章的那几条：`workMetaList_` 是链表，用锁；另外两个各是一个数，用 `atomic`。

### 2. 缩小版

去掉 GPU，把「通信完成」换成一个标志，不到八十行就能跑：

```cpp title="ex11_watchdog.cpp：后台线程的循环（节选）"
  void loop() {
    bool done = false;
    // !ref while
    while (!done || !stop_) {
      std::unique_lock<std::mutex> lock(mutex_);
      // !ref sleep
      cv_.wait_for(lock, milliseconds(10), [&] { return stop_.load(); });
      ++heartbeat_;
      // !ref scan +12
      for (auto it = works_.begin(); it != works_.end();) {
        if (it->finished->load()) {
          std::printf("work %d finished\n", it->id);
          it = works_.erase(it);
        } else if (Clock::now() > it->deadline) {
          std::printf("work %d timed out\n", it->id);
          if (!reported_) failed_.set_value(it->id);
          reported_ = true;
          it = works_.erase(it);
        } else {
          ++it;
        }
      }
      done = works_.empty();
    }
  }
```

```cpp title="ex11_watchdog.cpp：主线程"
int main() {
  Watchdog dog;
  std::future<int> failed = dog.failed();
  *dog.enqueue(1) = true;                // 很快就完成了
  dog.enqueue(2);                        // 有一张卡没来，永远完不成
  std::printf("main sees: work %d failed\n", failed.get());
  std::printf("watchdog is alive: %d\n", dog.heartbeat() > 0);
}
```

```text title="输出"
work 1 finished
work 2 timed out
main sees: work 2 failed
watchdog is alive: 1
```

- **[睡 10 毫秒](#sleep)**：和第四章的 `wait` 一样，睡着时锁是释放的，主线程可以往表里登记。`wait_for` 多了一个期限，到时间就醒，条件不成立也往下走。条件里只有「要不要停」，因为登记新通信不用叫醒它，反正马上就会查到。
- **[查表](#scan)**：醒来后重新拿到锁，检查、删除都在锁里。
- **[退出条件](#while)**：要停了，而且表已经空了，才退出，不会漏掉最后几条。

### 3. 真实的 watchdog

开头那段代码的结构和 `loop()` 一样。多出来的主要是超时之后做什么：

- **判断超时**：每条记录带着开始时间，超过 `timeout` 就算。NCCL 默认是 10 分钟，`init_process_group(timeout=...)` 可以改。
- **处理**：打印开头那句报错，存下排查用的记录，再抛出异常。异常跑出了线程的函数，于是**整个进程终止**。在别处这是错误，这里是有意的：一张卡掉队之后，其他卡已经没法继续，不如早点退出，让调度系统重启。

登记的一端很短：

```cpp title="ProcessGroupNCCL::workEnqueue（裁短）"
  if (!terminateProcessGroup_.load() && !blockingWait_) {
    std::lock_guard<std::mutex> lock(workMetaListMutex_);
    // Avoid view tensors to be processed in cleanup thread.
    // View tensors' destruction invokes autograd_meta, which
    // needs to be destructed in user thread. Otherwise will
    // get deadlock. Here we enqueue work without outputs_.
    workMetaList_.emplace_back(*work);
    // ...
  }
```

注释说的又是死锁：watchdog 删记录时如果顺带销毁了 `Tensor`，可能要去获取别的锁。所以登记的是一份不带 `Tensor` 的副本。

### 4. 谁来看着 watchdog

watchdog 要调 CUDA 的函数去查通信有没有完成，这些函数自己也可能卡住，那就没有人报错了。所以还有一个 heartbeat monitor 线程，它不碰那张表，也不调 CUDA，只看一个数：

```cpp title="ProcessGroupNCCL::HeartbeatMonitor::runLoop（裁短）"
      auto heartbeat = pg_->getWatchdogHeartbt();    // heartbeat_.load()
      if (heartbeat != heartBeatCounter) {
        heartBeatCounter = heartbeat;
      } else {
        // ... "ProcessGroupNCCL's watchdog got stuck for ... seconds ..."
        break;                                       // 跳出循环，准备终止进程
      }
```

watchdog 每查一轮、每查完一条，都把 `heartbeat_` 加一。隔 8 分钟来看，数字没变，就说明它卡住了。这里不能用锁：watchdog 很可能正是持有锁卡住的，monitor 去等同一把锁，会跟着卡住。

### 5. 等一个可能回不来的结果

程序卡死，常见的原因是某个线程持有 GIL 不放。monitor 在终止进程之前，会试一下能不能获取到 GIL，好在日志里写明原因。可是如果真的被占着，去试的线程自己也会永远卡住，所以要另开一个线程去试，自己只等 300 毫秒：

```cpp title="ProcessGroupNCCL.cpp 的 launchAsyncGilCheck（裁短）"
static std::future<bool> launchAsyncGilCheck() {
  std::promise<bool> resultPromise;
  std::future<bool> resultFuture = resultPromise.get_future();
  std::thread workerThread([promise = std::move(resultPromise)]() mutable {
    try {
      auto& gil_checker = get_gil_checker();
      promise.set_value((*gil_checker)());
    } catch (...) {
      promise.set_exception(std::current_exception());
    }
  });

  // Detach the thread to allow it to run independently
  workerThread.detach();

  return resultFuture;
}
```

```cpp title="调用它的地方（裁短）"
    auto fut = launchAsyncGilCheck();
    auto futStatus = fut.wait_for(std::chrono::milliseconds(300));
    if (futStatus != std::future_status::ready) {
      LOG(ERROR) << "Could not acquire GIL within 300 ms on exit, possible GIL induced hang";
    }
```

和第四章的 `square()` 一模一样。这也是少数**应该** `detach()` 的地方：那个线程可能永远回不来，`join()` 它，等的人也回不来了。

### 6. 按什么顺序停

```cpp title="ProcessGroupNCCL::shutdown（裁短）"
  terminateProcessGroup_.store(true);
  watchdog_->notify();
  watchdog_->join();
  // ...
  // Watchdog thread exiting, retire heartbeat monitoring thread now to avoid
  // false alarm
  heartbeatMonitor_->stop();
  // Destroy the communicator, reclaim resources
```

1. **设标志，叫醒，等它结束**：和线程池的析构函数是同样的三步。
2. **先停 watchdog，再停 monitor**：反过来，watchdog 若在收尾时卡住，就没有人发现了。
3. **最后才销毁通信资源**：watchdog 还在用它们。

> [!NOTE] 这里设标志没有加锁
> 第四章的线程池是持有锁改 `stop_` 的，这里没有。于是有一个很小的空隙：watchdog 刚查完条件、还没睡下，标志变了，`notify` 也发了，它却没听到。用 `wait` 就会一直睡下去；这里用的是 `wait_for`，最多晚 100 毫秒醒来，所以没有关系。自己写时，用 `wait` 就一定要持有锁改条件里的变量，哪怕它是 `atomic`。

## 九、mini-c10：原子引用计数

```diff title="minic10/util/intrusive_ptr.h"
-  mutable size_t refcount_ = 0;
+  mutable std::atomic<size_t> refcount_{0};

-    if (target_) ++target_->refcount_;
+    // 手里已经有一个引用，对象不会消失，只要加得准：relaxed 就够
+    if (target_) target_->refcount_.fetch_add(1, std::memory_order_relaxed);

-    if (target_ && --target_->refcount_ == 0) delete target_;
+    // 最后减到 0 的线程要 delete，必须看得到别的线程之前的写入：acq_rel
+    if (target_ && target_->refcount_.fetch_sub(1, std::memory_order_acq_rel) == 1) delete target_;

-  size_t use_count() const { return target_ ? target_->refcount_ : 0; }
+  size_t use_count() const { return target_ ? target_->refcount_.load() : 0; }
```

注意判断条件从 `== 0` 变成了 `== 1`：`fetch_sub` 返回的是减之前的值。

`demo.cpp` 用 8 个线程各拷贝、销毁同一个 `Tensor` 十万次：

```text title="输出"
use_count after 800000 copies = 1
```

计数回到 1，一次都没丢。`check.sh` 再用 ThreadSanitizer 编译运行一遍，确认没有数据竞争。

## 十、本文小结

用 `std::thread` 启动线程，结束前一定要 `join()`；参数默认是拷贝进去的，要共用得写明 `std::ref`。

**几个线程共用一份数据，或者要等对方时，用什么？** 看是哪种情况：

| 情况 | 用什么 | PyTorch、vLLM 里的例子 |
|---|---|---|
| 几个数据要一起变，或者是容器 | `std::mutex` 加 `lock_guard` | 显存分配器、watchdog 的通信表 |
| 读得多、改得少 | `std::shared_mutex` | 通信组注册表 |
| 要等某个条件成立 | 条件变量，`wait` 一定带条件 | `c10::ThreadPool` |
| 要拿回另一个线程的结果或异常 | `promise` 和 `future` | `c10::ivalue::Future`、GIL 检查 |
| 只有一个数，修改能写成一个操作 | `std::atomic` | 引用计数、停止标志、心跳 |
| 用一个标志告诉别人「数据好了」 | 写标志用 `release`，读标志用 `acquire` | 引用计数减一、`call_once` |
| 只做一次 | 函数里的 `static`，或 `call_once` | CUDA 的 stream 池 |

Table: 线程之间怎样同步

拿不准时用 `mutex`；`atomic` 拿不准内存序，就不写参数。用锁时记住三条：每一处访问都要加锁，持有锁时不调用别人传进来的函数，不要持有一把锁去等另一把。

锁写对了也有代价：线程要排队，写漏一处就出错。更好的办法是一开始就不共用。`torch.no_grad()` 只影响自己的线程，`parallel_for` 让每个线程写自己的一段，两个线程可以同时往 GPU 提交任务，都没有用锁。它们怎样做到，由[下篇](/cpp-concurrency-part-2-thread-local-and-parallelism.html)来讲。

**配套代码**：小例子在 [`cpp-for-ai-infra/11-concurrency-1/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/11-concurrency-1)，`./run.sh` 编译、运行，并用 ThreadSanitizer 检查每种写法；这一步的 mini-c10 在 [`mini-c10/11-atomic-refcount/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/mini-c10/11-atomic-refcount)。

## 十一、自测

1. `std::thread t(work, big_vector);`，`work` 的参数是 `const std::vector<int>&`，`big_vector` 会不会被拷贝？

   <details markdown="1"><summary>答案</summary>

   会。`std::thread` 先把参数拷贝一份存起来，`work` 引用的是那份副本。不想拷贝就写 `std::cref(big_vector)`，并保证线程结束之前它不会析构。

   </details>

2. 两个线程同时执行 `if (cache.count(key) == 0) cache[key] = make(key);`，`cache` 是 `std::map`。把每个操作单独加锁行不行？

   <details markdown="1"><summary>答案</summary>

   不行。单独加锁没有了数据竞争，但检查和写入之间有空隙，两个线程都会看到不存在，`make` 被调用两次。要用同一把锁包住整句。

   </details>

3. `cv.wait(lock)` 不带条件会有什么问题？为什么必须用 `unique_lock`？

   <details markdown="1"><summary>答案</summary>

   线程可能被虚假唤醒，或者醒来时任务已经被别人取走，不重新检查就会从空队列里取。`wait` 睡着时要解锁、醒来后重新加锁，`lock_guard` 做不到。

   </details>

4. 引用计数加一用 `relaxed`，减一用 `acq_rel`，为什么不对称？

   <details markdown="1"><summary>答案</summary>

   加一时手里已经有引用，只要数得准。减一有两重身份：对别人，它是「我用完了」的标志，要 `release`；如果自己是最后一个，要看到别人之前的写入才能 `delete`，要 `acquire`。减之前不知道是哪一种，所以两个都要。

   </details>

5. 显存分配器的 `malloc()` 为什么在加锁之前，先把调用栈记下来？

   <details markdown="1"><summary>答案</summary>

   记调用栈可能要获取 GIL。持有分配器的锁去等 GIL，而另一个线程持有 GIL 在等分配器的锁，两边就都停住了。

   </details>

6. 一张表启动时写好，之后有 32 个线程一直在查。用 `std::mutex` 会有什么问题，换成什么？

   <details markdown="1"><summary>答案</summary>

   只读的线程也要一个等一个。换成 `std::shared_mutex`，读用 `shared_lock`，写用 `unique_lock`。如果写好之后再也不改，而且都在线程启动之前写完，那连锁都不需要。

   </details>

7. heartbeat monitor 为什么不用 `workMetaListMutex_` 去看 watchdog 的进度？

   <details markdown="1"><summary>答案</summary>

   watchdog 可能正是持有这把锁卡住的，monitor 去等同一把锁，也会卡住。读一个 `atomic` 不需要等任何人。

   </details>

[^q0]: 登记和检查在两个线程上，都要改同一个链表。不加锁就是数据竞争：一个线程正在插入，另一个正在遍历或删除，链表的指针可能只改了一半。详见[第二章](#二stdthread-与数据竞争)、[第三章](#三stdmutex一次只让一个线程进来)。
[^q1]: 等「要停了」这个条件，最多等 100 毫秒，到时间就醒来查一遍表。睡着时锁是释放的，醒来后重新加锁，所以训练线程可以照常登记。详见[第四章](#四条件变量与-future等另一个线程)、[第八章](#八综合processgroupnccl-的后台线程)。
[^q2]: 它们各是一个数，每次修改都是一个操作，用 `std::atomic` 就够。`heartbeat_` 还不能用锁：读它的线程正是要判断 watchdog 是不是持有锁卡住了。详见[第五章](#五stdatomic不可分割的读改写)、[第八章](#八综合processgroupnccl-的后台线程)。
[^q3]: 用 `std::thread` 启动，用 `join()` 等它结束。共用的数据：几个数据要一起变，或者是容器，用 `std::mutex`；只有一个数，每次修改都能写成一个操作，用 `std::atomic`。要等别的线程，用条件变量或 `future`。详见[第十章](#十本文小结)。
