---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（12）：并发（下）——互斥锁、原子操作与内存序"
subtitle: "Concurrency, Part 2: Mutexes, Atomics and Memory Order"
tags: [C++, AI, AI-Infra]
catalog: true
date: 2026-02-15 18:00:00
updated: 2026-12-30
---

[上篇](/cpp-concurrency-part-1-thread-local-and-guards.html)讲的是每个线程各有一份的变量：`torch.no_grad()` 改的是一个 `thread_local`，所以不影响别的线程，也不需要保护。

可是线程之间总有要共用的东西。最常见的就是 `Tensor`：两个线程各拿着一个 `Tensor`，里面的指针指向同一个 `TensorImpl`，拷贝时把同一个引用计数加一，销毁时减一。本篇接着讲这一半：**共用的数据怎样才不出错**。先看 PyTorch 是怎样加减这个计数的：

```cpp title="c10/util/intrusive_ptr.h"
inline uint64_t atomic_combined_refcount_increment(
    std::atomic<uint64_t>& combined_refcount,
    uint64_t inc) {
  return combined_refcount.fetch_add(inc, std::memory_order_relaxed) + inc;
}

inline uint64_t atomic_combined_refcount_decrement(
    std::atomic<uint64_t>& combined_refcount,
    uint64_t dec) {
  return combined_refcount.fetch_sub(dec, std::memory_order_acq_rel) - dec;
}
```

- 不就是加一个数吗，为什么不能写 `combined_refcount += inc`，要用 `std::atomic`？[^q0]
- `memory_order_relaxed` 和 `memory_order_acq_rel` 是什么？为什么加和减不一样？[^q1]
- 算子里的 `at::parallel_for` 会用多个线程，那 `no_grad` 在里面还生效吗？[^q2]

本文要回答的核心问题是：

> **几个线程共用一个对象，怎样才不出错？什么时候用锁，什么时候用 `std::atomic`？[^q3]**

## 一、总览

本篇的数据都是几个线程共用的。先看不保护会怎样，再依次讲两种工具：锁能保护任意多的数据，原子操作只管一个数，但更轻。最后看算子里的两处做法：想办法少共用，锁就用得少。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：本篇主线：先用锁保护共享数据，再用原子操作代替锁，最后看算子里的并行
flowchart TB
    subgraph LOCK["用锁保护：能管任意多的数据，代价是要排队（第二、三章）"]
        direction TB
        C2["<b>数据竞争与 std::mutex（第二章）</b><br/>• 两个线程同时 ++n，结果会少<br/>• 用 ThreadSanitizer 找出来<br/>• 加锁：一次只让一个线程进来"]
        C3["<b>条件变量与线程池（第三章）</b><br/>• 没有任务时睡着等，wait 一定带条件<br/>• 四十行写一个线程池<br/>• 对照真实的 c10::ThreadPool"]
        C2 -- "队列空了怎么等" --> C3
    end
    subgraph ATOM["用原子操作保护：只管一个数，不用排队（第四至六章）"]
        direction TB
        C4["<b>std::atomic（第四章）</b><br/>• 读、改、写一步完成<br/>• 两个一步合起来，不是一步<br/>• 什么时候用锁，什么时候用 atomic"]
        C5["<b>内存序（第五章）</b><br/>• 看到了标志，不一定能看到数据<br/>• 写标志用 release，读标志用 acquire<br/>• 真实的例子：只初始化一次"]
        C6["<b>引用计数（第六章）</b><br/>• 加：只要数得准，用 relaxed<br/>• 减：最后一个负责 delete，用 acq_rel"]
        C4 -- "旁边还有别的数据" --> C5
        C5 -- "用在 Tensor 上" --> C6
    end
    subgraph OP["算子里怎样少共用：CPU 上分块，GPU 上排队（第七、八章）"]
        direction TB
        C7["<b>at::parallel_for（第七章）</b><br/>• 循环切成几块，各线程写自己的那一段<br/>• no_grad 在里面还生效吗<br/>• 用几个线程，由谁决定"]
        C8["<b>CUDA kernel 的提交（第八章）</b><br/>• stream 是一条队列，入队由 CUDA 保证<br/>• 默认情况下，所有线程用同一条<br/>• 哪里还有锁"]
        C7 -- "换成 GPU" --> C8
    end
    C9["<b>mini-c10（第九章）</b><br/>• 引用计数改成 atomic，只动四行<br/>• 写一个 parallel_for"]
    C3 -- "只改一个数，锁太重" --> C4
    C6 -- "回到算子" --> C7
    C8 -- "自己写一遍" --> C9
    classDef lock fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef key fill:#fde7c8,stroke:#c98a00,color:#222
    classDef op fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2,C3 lock
    class C4,C5,C6 key
    class C7,C8,C9 op
```

**说明**：

- **数据竞争与锁**：先看一个会算错的程序，再用锁改对（[第二章](#二数据竞争与-stdmutex)）。
- **条件变量与线程池**：上篇 `at::launch` 把任务交给的那个线程池，核心只有四十行（[第三章](#三条件变量与线程池)）。
- **`std::atomic`**：只改一个整数时不需要锁（[第四章](#四stdatomic不可分割的读改写)）。
- **内存序**：全篇最难的一章，只需要记住一对规则（[第五章](#五内存序看到标志就能看到数据)）。
- **引用计数**：回答开头第二个问题（[第六章](#六引用计数relaxed-加acq_rel-减)）。
- **`at::parallel_for`**：CPU 算子怎样用满所有核（[第七章](#七atparallel_for把循环分给几个线程)）。
- **CUDA kernel 的提交**：两个线程可以同时提交，不用加锁（[第八章](#八cuda-kernel-的提交为什么不用锁)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 数据竞争与 `std::mutex` | 丢失的加一；ThreadSanitizer；三种锁守卫；不可重入 |
| 三 | 条件变量与线程池 | `wait` 与虚假唤醒；四十行的线程池；`c10::ThreadPool` |
| 四 | `std::atomic` | `fetch_add`；两步不等于一步；`compare_exchange` |
| 五 | 内存序 | release 与 acquire；六种内存序；vLLM 的真实例子 |
| 六 | 引用计数 | 加为什么用 relaxed；减为什么用 acq_rel |
| 七 | `at::parallel_for` | 分块；`no_grad` 在里面的样子；线程数从哪里来 |
| 八 | CUDA kernel 的提交 | stream；默认 stream；哪里还有锁 |
| 九 | mini-c10 | 原子引用计数；`parallel_for` |

Table: 本文的章节安排

## 二、数据竞争与 `std::mutex`

### 1. 两个线程同时加一，结果会少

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

![两个线程各加一次：普通的 ++n 丢了一次，fetch_add 不会](/img/in-post/cpp-concurrency-part-2-mutex-atomics-and-memory-order-lost-update.svg)

看图的上半部分：A 读到 5，还没来得及写回，B 也读到了 5。两个线程都写入 6，加了两次，只多了 1。下半部分是第四章的办法。

这就是**数据竞争**：几个线程同时访问同一个变量，其中至少一个在写，又没有任何保护。C++ 规定，有数据竞争的程序是**未定义行为**，编译器可以假设它不会发生。上面的程序加上 `-O2` 再编译，很可能每次都输出 200000，因为编译器把整个循环合并成了一次 `n += 100000`，两个线程很难撞上。**结果对，不等于没有数据竞争**。

> [!NOTE] Java 经验参照：数据竞争的后果不同
> Java 里有数据竞争的程序，读到的仍是某个线程写过的值，可能是旧的，但不会更糟。C++ 没有这层保底。「先不加同步，最多读到旧值」这个判断在 C++ 里不成立。

### 2. 让工具来找：ThreadSanitizer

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

### 3. 用锁保护

```cpp title="ex01_mutex.cpp（节选）"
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

`std::lock_guard` 是上篇讲的守卫，管的是锁：构造时加锁，离开作用域时解锁，中途 `return` 或抛异常也一样。它同样**要起名字**。不要手写 `m.lock()` 和 `m.unlock()`，中间一旦抛异常，锁就永远打不开了。

标准库有三种这样的守卫：

| 守卫 | 特点 | 什么时候用 |
|---|---|---|
| `std::lock_guard` | 构造时锁，析构时解锁 | 默认用它 |
| `std::unique_lock` | 中途可以 `unlock()` 再 `lock()` | 要配合下一章的条件变量，或者中途要放开 |
| `std::scoped_lock` | 一次锁住几个 mutex | 要同时拿两把锁。它内部会避免「你等我、我等你」的死锁 |

Table: 三种锁守卫

锁和数据之间的关系只写在注释里，编译器不会检查。所以**每一处**访问 `n` 的代码都要加锁，只读的也要，漏掉一处就还是数据竞争。

`std::mutex` **不能重入**：一个线程已经拿着锁，再锁一次是未定义行为，通常表现为卡死。一个加了锁的函数去调另一个也要锁同一把锁的函数，就会这样。确实需要时用 `std::recursive_mutex`，PyTorch 的显存分配器就用了它，因为它的内部函数会互相调用。

> [!NOTE] Java 经验参照：synchronized 与 ReentrantLock
> `lock_guard` 的用法接近 `synchronized (m) { ... }`，`unique_lock` 接近 `ReentrantLock`。两点不同：Java 的两种锁都可以重入，`std::mutex` 不行；`ReentrantLock` 要手写 `finally { lock.unlock(); }`，C++ 由守卫的析构函数完成。

## 三、条件变量与线程池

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

```cpp title="ex04_queue.cpp（节选）"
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
      lock.unlock();                     // 执行任务时不拿着锁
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

```cpp title="ex04_queue.cpp：把 1 到 100 加起来"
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
- **[执行时放开锁](#unlock)**：拿着锁执行，别的线程就取不了任务，等于只有一个线程在工作。任务里如果又调 `pool.run()`，还会自己等自己。**拿着锁的时候，不要调用别人传进来的函数**。
- **[放任务](#run)**：改队列时加锁，`notify` 放在锁外面，这样被叫醒的线程能立刻拿到锁。
- **[析构](#dtor)**：设标志，叫醒所有人，等它们结束。少了 `join`，`std::thread` 析构时会终止整个程序。

两个工作线程做三个任务，一种可能的过程：

![两个工作线程、三个任务：队列空时等待，非空时直接取](/img/in-post/cpp-concurrency-part-2-mutex-atomics-and-memory-order-pool-timeline.svg)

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

它的锁成员前面还有一个 `mutable`：

```cpp title="c10/core/thread_pool.h（节选）"
  mutable std::mutex mutex_;
```

```cpp title="c10/core/thread_pool.cpp"
size_t ThreadPool::numAvailable() const {
  std::unique_lock<std::mutex> lock(mutex_);
  return available_;
}
```

`numAvailable()` 是 `const` 函数，不能修改成员，而加锁会修改 `mutex_`。`mutable` 表示这个成员在 `const` 函数里也可以改。锁不算对象的内容，这是 `mutable` 最常见的用途。

> [!NOTE] Java 经验参照：Condition 与 ExecutorService
> Java 的 `Condition` 由 `lock.newCondition()` 创建，绑在那把锁上；C++ 的条件变量不绑定，`wait` 时把锁传进去。虚假唤醒两边都有，Java 要自己写 `while`。另外，这样的线程池在 Java 里直接用 `ExecutorService`，C++ 标准库没有，所以 c10、ATen、autograd 各写了一个，读源码时会反复看到「mutex + condition_variable + queue」这三样。

## 四、`std::atomic`：不可分割的读改写

### 1. 一步完成

只是给一个整数加一，用锁太重了。CPU 本来就有「读、加、写一步完成」的指令，`std::atomic` 就是用它：

```cpp title="ex02_atomic.cpp（节选）"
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

```cpp title="ex03_atomic_two_steps.cpp（节选）"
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

## 五、内存序：看到标志，就能看到数据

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

### 3. 真实的例子：只初始化一次

vLLM 有一个 CUDA kernel 需要在每张卡上准备一块工作区，只分配一次，以后一直用。第一次调用时才分配，而第一次调用可能同时来自两个线程：

```cpp title="vLLM v0.35.0 csrc/hy_v4_ihc_kernels.cu（裁短）"
inline CoopWorkspace const* coop_workspace(int device, cudaStream_t stream) {
  static std::atomic<CoopWorkspace*> cache[kMaxDevices] = {};
  static std::mutex mutex;
  // !ref fast +3
  CoopWorkspace* ws = cache[device].load(std::memory_order_acquire);
  if (ws != nullptr) {
    return ws;
  }
  // ...
  // !ref again +4
  std::lock_guard<std::mutex> lock(mutex);
  ws = cache[device].load(std::memory_order_acquire);
  if (ws != nullptr) {
    return ws;
  }
  // ... cudaMalloc 分配，cudaMemset 清零
  ws = new CoopWorkspace{ /* ... */ };
  // !ref publish
  cache[device].store(ws, std::memory_order_release);
  return ws;
}
```

- **[第一次检查](#fast)**：绝大多数调用在这里就返回了，不用加锁。
- **[加锁后再查一次](#again)**：两个线程可能同时通过第一次检查。先拿到锁的那个去分配，后拿到的要再看一眼，发现已经有了，就直接用。
- **[最后才写指针](#publish)**：指针就是「准备好了」的标志，`*ws` 的内容就是数据。`release` 保证别的线程读到非空指针时，里面的内容已经写好了。

这种写法叫**双重检查**。如果只是要初始化一个对象，不必自己写：C++ 保证函数里的 `static` 局部变量只初始化一次，多个线程同时到达也一样。这里不能用，是因为每张卡各有一个，而且正在录制 CUDA Graph 时不能分配，要等下一次。

### 4. 跨进程的标志（进阶，可先跳过）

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

## 六、引用计数：relaxed 加，acq_rel 减

### 1. 加：只要数得准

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

### 2. 减：最后一个要负责 `delete`

减到 0 的线程要 `delete` 对象，析构函数会读它的成员。别的线程放手之前可能刚改过这些成员，这些修改必须看得到。三个线程依次放手：

![三个线程先后放掉引用，最后一个负责 delete](/img/in-post/cpp-concurrency-part-2-mutex-atomics-and-memory-order-three-drops.svg)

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

### 3. 源码里的其他几处

理解了这两条，`intrusive_ptr` 里其余的内存序也就都能看懂了：

| 操作 | 内存序 | 为什么够用 |
|---|---|---|
| 刚 `new` 出来，计数写成 1 | `relaxed` | 还没有别的线程知道这个对象。直接写也比原子加便宜，在 x86 上就是一次普通的写入 |
| `use_count()` | `relaxed` | 只用来看看，读到的下一刻就可能过时 |
| 放手时先读一次，发现只有自己持有 | `acquire` | 相当于「减到 0」的那一次，要看到别人之前的写入。之后直接 `delete`，省掉一次较慢的原子减 |

Table: intrusive_ptr 里的其他内存序

最后一行要求强引用和弱引用的计数都是 1。这时没有别人拿着任何一种引用，也就没有人能再加一，可以跳过减法。计数的布局见[《对象与所有权（下）》](/cpp-objects-and-ownership-part-2-raii-and-reference-counting.html)。

> [!NOTE] 引用计数是安全的，内容不是
> 几个线程可以放心地各自拷贝、销毁指向同一个对象的 `Tensor`。但同时往它的数据里写，或者一个写一个读，仍然是数据竞争，要自己加锁或分开写。另外，两个线程共用**同一个** `Tensor` 变量，一个给它赋值、一个在拷贝它，也是数据竞争，因为变量里的指针不是原子的。`std::shared_ptr` 也是这样。

> [!NOTE] 标准库的 shared_ptr 怎么选
> libc++ 和 c10 相同，加用 `relaxed`，减用 `acq_rel`。libstdc++ 的加和减都用 `acq_rel`，比需要的强，同样正确。Java 的 `AtomicInteger.incrementAndGet()` 则相当于最强的 `seq_cst`。

## 七、`at::parallel_for`：把循环分给几个线程

### 1. 用法

CPU 算子的主体是一个大循环，每个元素互不相关，正好分给几个线程：

```cpp title="用 parallel_for 改写一个循环"
at::parallel_for(0, n, /*grain_size=*/32768, [&](int64_t begin, int64_t end) {
  for (int64_t i = begin; i < end; ++i) out[i] = in[i] * 2;
});
```

它把 `[0, n)` 切成几块，每块调用一次 lambda，全部做完才返回。各块写的是 `out` 的不同位置，没有数据竞争，不用加锁。

它先判断要不要并行：

```cpp title="aten/src/ATen/Parallel-inl.h（裁短）"
  const auto numiter = end - begin;
  const bool use_parallel =
      (numiter > grain_size && numiter > 1 && !at::in_parallel_region() &&
       at::get_num_threads() > 1);
  if (!use_parallel) {
    // ...
    f(begin, end);
    return;
  }
```

- **`numiter > grain_size`**：元素太少就不值得分。叫醒线程也要时间，所以 `grain_size` 不能设得太小，ATen 默认是 32768。
- **`!in_parallel_region()`**：已经在一个 `parallel_for` 里了，内层就直接在当前线程上做，不再分。所以并行要放在最外层。这个标志是上篇表里的 `in_at_parallel`，一个 `thread_local` 加守卫。

### 2. 分块：OpenMP

官方的 Linux 安装包用 **OpenMP** 来分。它是编译器的扩展，加上 `-fopenmp` 就能用；忘了加，`#pragma omp` 会被忽略，程序照样正确，只是一个线程从头跑到尾：

```cpp title="openmp.cpp（节选）"
  omp_set_num_threads(4);
  #pragma omp parallel
  {
    std::printf("thread %d of %d\n", omp_get_thread_num(), omp_get_num_threads());
  }
```

```text title="输出：一种可能的顺序"
thread 1 of 4
thread 3 of 4
thread 2 of 4
thread 0 of 4
```

`#pragma omp parallel` 后面的花括号，由一组线程**各执行一遍**。0 号就是执行到这里的线程自己，其余的由 OpenMP 提供，做完不退出，留着下次用。

`parallel_for` 在这个基础上，让每个线程按编号算出自己那一段：

```cpp title="aten/src/ATen/ParallelOpenMP.h（裁短）"
  std::atomic_flag err_flag = ATOMIC_FLAG_INIT;
  std::exception_ptr eptr;

#pragma omp parallel
  {
    // !ref split +7
    int64_t num_threads = omp_get_num_threads();
    if (grain_size > 0) {
      num_threads = std::min(num_threads, divup((end - begin), grain_size));
    }
    int64_t tid = omp_get_thread_num();
    int64_t chunk_size = divup((end - begin), num_threads);
    int64_t begin_tid = begin + tid * chunk_size;
    if (begin_tid < end) {
      try {
        internal::ThreadIdGuard tid_guard(tid);
        f(begin_tid, std::min(end, chunk_size + begin_tid));
      // !ref err +4
      } catch (...) {
        if (!err_flag.test_and_set()) {
          eptr = std::current_exception();
        }
      }
    }
  }
  if (eptr) {
    std::rethrow_exception(eptr);
  }
```

- **[切块](#split)**：`divup` 是向上取整的除法。1000 个元素，`grain_size` 是 300，有 8 个线程：最多分 `divup(1000, 300) = 4` 块，每块 `divup(1000, 4) = 250` 个。4 到 7 号线程算出来的起点已经超出范围，什么都不做。
- **[异常](#err)**：异常不能跑出线程，所以先接住，存进 `exception_ptr`，等所有线程做完，在调用方的线程上重新抛出。`atomic_flag` 的 `test_and_set()` 把标志设为真并返回原来的值，一步完成，只有第一个到的线程得到 `false`，所以只存第一个异常。

> [!NOTE] Java 经验参照：并行流
> `IntStream.range(0, n).parallel().forEach(...)` 做的是同一件事。区别在于并行流靠递归拆分和工作窃取来分配，OpenMP 这里是每个线程按编号算出固定的一段。

### 3. `no_grad` 在里面还生效吗

`Parallel.h` 的注释里有一段警告：

```text title="aten/src/ATen/Parallel.h"
Warning: parallel_for does NOT copy thread local
states from the current thread to the worker threads.
This means for example that Tensor operations CANNOT be used in the
body of your function, only data pointers.
```

它不传递上篇讲的那些 `thread_local` 状态。在 `no_grad` 里调用它，四块各自读到的 `grad`：

![no_grad 里的 parallel_for(0, 1000, 300)：四块，只有第 0 块在调用线程上](/img/in-post/cpp-concurrency-part-2-mutex-atomics-and-memory-order-chunks.svg)

同一次调用里，四块读到的不一致：第 0 块是 0，其余三块是 1。如果在循环体里调用 `at::add`，第 0 块不记梯度，其余三块会记，排除的 key、当前设备也都对不上。

**循环体里只用裸指针做算术，不调算子**，这个问题就不存在：要不要记梯度，在进 `parallel_for` 之前就已经决定好了。不传递也是有意的，这是最内层的循环，每次都拷贝十几项状态不划算。真的需要传递时，用上篇的 `at::launch`。

### 4. 用几个线程

`torch.get_num_threads()` 能看到这个数。在一台 2 个物理核、4 个逻辑核的 Linux 机器上，用 `torch==2.14.0` 的官方包逐个试：

| 设置 | 线程数 | 说明 |
|---|---|---|
| 什么都不设 | 2 | 默认是物理核数，不是逻辑核数；Apple 芯片上只算性能核 |
| `OMP_NUM_THREADS=1` | 1 | |
| `OMP_NUM_THREADS=1 MKL_NUM_THREADS=2` | 2 | 两个都设，`MKL_NUM_THREADS` 优先 |
| `OMP_NUM_THREADS=2 MKL_NUM_THREADS=1` | 1 | 同上 |
| `OMP_NUM_THREADS=16` | 2 | 环境变量不能超过物理核数，这是 MKL 的限制 |
| `MKL_NUM_THREADS=1`，代码里 `torch.set_num_threads(16)` | 16 | `set_num_threads` 优先级最高，也不受上面的限制 |
| `taskset -c 0` | 1 | 只允许用一个核时，会跟着减少 |

Table: 几种设置下 torch.get_num_threads() 的值

一台机器上跑几个进程时要特别注意：每个进程都默认用满所有的核，八个进程就是八倍的线程，互相抢，反而更慢。所以多进程训练通常设 `OMP_NUM_THREADS=1`，`torchrun` 在每台机器启动多于一个进程、而你又没有设置时，也会替你设成 1。

容器用 CPU 配额（例如 `docker run --cpus=2`）来限制时，程序看到的仍然是整台机器的核数，也要自己设。

> [!NOTE] 线程数为什么每个线程各设一次
> OpenMP 的线程数是每个线程自己的设置。`torch.set_num_threads(4)` 把 4 存进一个全局的 `std::atomic<int>`，再设给当前线程。别的线程第一次用到 `parallel_for` 时，会从全局变量里取出来设给自己，用一个 `thread_local bool init` 保证只做一次。

### 5. 不用 OpenMP 时：原生线程池（进阶，可先跳过）

没有 OpenMP 的构建（例如移动端）用 ATen 自己的线程池，也就是第三章的 `c10::ThreadPool`。这份实现正好把本篇的工具都用上了：

```cpp title="aten/src/ATen/ParallelNative.cpp（裁短）"
  struct {
    std::atomic_flag err_flag = ATOMIC_FLAG_INIT;
    std::exception_ptr eptr;
    std::mutex mutex;
    std::atomic_size_t remaining{0};
    std::condition_variable cv;
  } state;

  auto task = [f, &state, begin, end, chunk_size](size_t task_id) {
    int64_t local_start = static_cast<int64_t>(begin + task_id * chunk_size);
    if (local_start < end) {
      // ... 执行 f，异常存进 state.eptr
    }
    // !ref done +6
    {
      std::unique_lock<std::mutex> lk(state.mutex);
      if (--state.remaining == 0) {
        state.cv.notify_one();
      }
    }
  };
  state.remaining = num_tasks;
  _run_with_pool(std::move(task), num_tasks);   // 任务 0 自己做，其余交给线程池

  // !ref wait2 +6
  {
    std::unique_lock<std::mutex> lk(state.mutex);
    if (state.remaining != 0) {
      state.cv.wait(lk);
    }
  }
```

- **[每块做完减一](#done)**：减到 0 的那个负责叫醒调用方。
- **[调用方等所有块做完](#wait2)**：先加锁，再检查。减一也在锁里，所以不会出现「刚检查完，还没睡下，对方已经通知过了」的情况。Java 里对应的是 `CountDownLatch`。

以 4 个任务为例，调用线程和池内线程的交接如下：

```mermaid
%% 图：原生后端 invoke_parallel 的线程交接（4 个任务）
sequenceDiagram
    participant Main as 调用线程
    participant Pool as intra-op 线程池
    participant Workers as 池内工作线程（3 个）
    Main->>Main: state.remaining = 4
    Main->>Pool: run(任务 1)、run(任务 2)、run(任务 3)
    Pool->>Workers: 每个线程取一个任务
    Main->>Main: 执行任务 0，完成后持锁把 remaining 减 1
    Workers->>Workers: 执行任务 1 到 3，各自完成后持锁把 remaining 减 1
    Main->>Main: 持锁检查 remaining != 0，成立则 cv.wait(lk)
    Workers-->>Main: 把 remaining 减到 0 的那个任务调 cv.notify_one()
    Main->>Main: 醒来后若 eptr 非空则 rethrow_exception
```

{% include anim.html name="cpp-concurrency-part-2-mutex-atomics-and-memory-order-invoke-parallel-steps" title="parallel_for(0, 1000, 300, f) 在原生线程池上的分块、remaining 递减与唤醒的逐步演示（一种可能的交错）" %}

这里的 `cv.wait(lk)` 没有带条件，也不在循环里，违反了第三章的规则：如果发生虚假唤醒，调用方会提前返回，而别的线程还在用它栈上的 `state`。更稳妥的写法是 `state.cv.wait(lk, [&] { return state.remaining == 0; });`。

两种实现的分块方法也不一样。同样是 1000 个元素、`grain_size` 300、8 个线程：

| | OpenMP | 原生线程池 |
|---|---|---|
| 怎么算 | 先定块数：`min(8, divup(1000, 300))` = 4 | 先定块大小：`max(300, divup(1000, 8))` = 300 |
| 各块 | [0, 250)<br/>[250, 500)<br/>[500, 750)<br/>[750, 1000) | [0, 300)<br/>[300, 600)<br/>[600, 900)<br/>[900, 1000) |
| 没有任务的线程 | 也会进入并行区，算完起点就退出 | 不会被叫醒 |
| lambda 怎么传 | 模板参数，可以内联 | `std::function`，多一次间接调用 |
| 和 MKL 的关系 | 共用一组线程 | 各有一组线程 |

Table: 两种实现的差别

## 八、CUDA kernel 的提交为什么不用锁

### 1. stream 是一条队列

提交一个 CUDA kernel 的代码是这样的：

```cpp title="aten/src/ATen/native/cuda/Embedding.cu（裁短）"
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  // ...
  embedding_backward_feature_kernel<scalar_t, accscalar_t, index_t>
    <<<grid, block, /* 共享内存大小 */, stream>>>
    (indices_contig.const_data_ptr<index_t>(), /* ... */);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
```

`<<<...>>>` 是 CUDA 的语法，最后一个参数是 stream。两个线程同时执行这段代码，为什么没有锁？

因为这一行**并不执行 kernel**，只是往一条队列里放了一个任务，马上就返回。stream 就是这条队列：GPU 按放进去的先后，一个个执行。而往队列里放这个动作，CUDA 自己保证了线程安全：

```text title="c10/cuda/CUDAStream.h"
streams are thread safe; e.g., it is safe to enqueue
a kernel on the same stream from two different threads.
```

数据的先后也由队列保证。同一个线程先提交 A（写 `x`），再提交 B（读 `x`），只要在同一条 stream 上，B 一定看得到 A 的结果。

提交之后紧跟的 `C10_CUDA_KERNEL_LAUNCH_CHECK()` 检查的是**提交**有没有成功，例如 block 设得太大。kernel 运行中的错误这时还没有发生，要到之后的某次 CUDA 调用才会报出来，这就是 CUDA 报错的位置常常不对的原因。

### 2. 默认情况下，所有线程用同一条 stream

「当前 stream」是每个线程各有一份的变量，但它们的**初始值相同**，都是默认的那一条：

```cpp title="c10/cuda/CUDAStream.cpp（节选）"
  // Inits current streams (thread local) to default streams
  current_streams = std::make_unique<StreamId[]>(num_gpus);
  for (const auto i : c10::irange(num_gpus)) {
    current_streams[i] = makeStreamId(StreamIdType::DEFAULT, 0);
  }
```

所以两个线程什么都不设时，任务进的是同一条队列，谁先谁后要看谁先提交。想让它们在 GPU 上同时执行，要各自切到自己的 stream：Python 里用 `torch.cuda.Stream`，C++ 里用上篇的 `CUDAStreamGuard`。

```mermaid
%% 图：两个线程默认往同一条 stream 里放任务；各自切换之后，两条 stream 之间没有先后
flowchart LR
    subgraph DEF["不切换：同一条默认 stream"]
        direction LR
        A1["<b>线程 1</b><br/>• 提交 K1、K2"] --> Q0["<b>默认 stream</b><br/>• K1 → K3 → K2<br/>• 按提交的先后执行"]
        A2["<b>线程 2</b><br/>• 提交 K3"] --> Q0
    end
    subgraph OWN["各自用 CUDAStreamGuard 切换"]
        direction LR
        B1["<b>线程 1：stream = s1</b><br/>• 提交 K1、K2"] --> Q1["<b>s1</b><br/>• K1 → K2（有序）"]
        B2["<b>线程 2：stream = s2</b><br/>• 提交 K3"] --> Q2["<b>s2</b><br/>• K3"]
        Q1 -.-|"无顺序保证，除非用 event 同步"| Q2
    end
    DEF ~~~ OWN
```

分到两条 stream 之后，如果 K3 要用 K2 的结果，就得显式说明：用 CUDA 的 event，在 Python 里是 `stream.wait_stream(other)`。

> [!NOTE] Java 经验参照：单线程的 Executor
> 一条 stream 像一个 `Executors.newSingleThreadExecutor()`：谁都可以往里提交，任务一个个按顺序做；两个 executor 之间没有先后，要等对方就得显式地等。

### 3. 哪里还有锁

CUDA 接管的只有提交。PyTorch 自己共用的数据，还是要自己保护。最典型的是显存分配器，所有线程共用一张空闲块的表：

```cpp title="c10/cuda/CUDACachingAllocator.cpp（节选）"
  mutable std::recursive_mutex mutex;
  // ...
    std::unique_lock<std::recursive_mutex> lock(mutex);
```

每次在 GPU 上创建 `Tensor`，都会经过它。

## 九、mini-c10：原子引用计数与 `parallel_for`

### 1. 引用计数改四行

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

### 2. `parallel_for`

```cpp title="minic10/Parallel.cpp（节选）"
void parallel_for(int64_t begin, int64_t end, int64_t grain_size,
                  const std::function<void(int64_t, int64_t)>& f) {
  const int64_t n = end - begin;
  if (n <= 0) return;
  // 最多切成多少块：每块不少于 grain_size，块数不超过线程数
  const int64_t grain = std::max<int64_t>(grain_size, 1);
  const int64_t chunks = in_region ? 1 : std::min<int64_t>(get_num_threads(), (n + grain - 1) / grain);
  const int64_t size = (n + chunks - 1) / chunks;

  std::mutex mutex;                  // 保护下面的 error
  std::exception_ptr error;
  auto run = [&](int64_t b) {
    RegionGuard guard;
    try {
      f(b, std::min(b + size, end));
    } catch (...) {                  // 异常不能跑出线程，否则整个进程被终止
      std::lock_guard<std::mutex> lock(mutex);
      if (!error) error = std::current_exception();
    }
  };

  std::vector<std::thread> workers;
  for (int64_t b = begin + size; b < end; b += size) workers.emplace_back(run, b);
  run(begin);                        // 第 0 块由调用线程自己跑
  for (std::thread& t : workers) t.join();
  if (error) std::rethrow_exception(error);
}
```

分块的算法和 OpenMP 版相同。为了简单，每次都新建线程，没有用线程池。新建一个线程要几十微秒，循环很短时比计算本身还贵，真实的实现都会复用线程；`add` 和 `mul` 的循环也换成了它。`demo.cpp` 的输出：

```text title="输出"
1. use_count after 800000 copies = 1
2. 4 chunks, each element's chunk starts at: 0 0 0 3 3 3 6 6 6 9
   chunk 0 ran on the calling thread: 1
3. 4 outer chunks x 2 inner loops -> 8 inner chunks
4. inside no_grad, grad mode seen by each chunk: 0 1 1 1
5. caught on the calling thread: chunk 2 failed
6. sum of add(a, a) = 2e+06
```

- **第 1 行**：8 个线程各拷贝、销毁同一个 `Tensor` 十万次，计数回到 1，一次都没丢。
- **第 3 行**：内层没有再分，每个内层循环只有 1 块。
- **第 4 行**：第七章的图，只有第 0 块读到 0。
- **第 5 行**：工作线程里的异常，在调用方的线程上接住了。

## 十、本文小结

### 1. 本篇：几个线程共用一个对象，怎样才不出错

- **只有一个数**：用 `std::atomic`，一次修改要写成一个操作。
- **几个数据要一起变，或者是容器**：用 `std::mutex`，配 `lock_guard`；要等某个条件成立，用条件变量，`wait` 一定带条件。
- **用一个标志告诉别人「数据好了」**：写标志用 `release`，读标志用 `acquire`。拿不准就不写参数。
- **干脆不共用**：让每个线程写自己的那一段，`parallel_for` 就是这样。

引用计数是第一种，外加一个「用完了」的标志：加一只要数得准，`relaxed` 就够；减一既是标志，又可能是最后一次，所以用 `acq_rel`。

### 2. 两篇合起来：哪些各有一份，哪些大家共用

上篇从 `torch.no_grad()` 出发，讲到状态怎样留在自己的线程里；下篇讲任务和 `Tensor` 跨线程之后，靠什么保护。连起来是这样一张图：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 280}}}%%
%% 图：torch.no_grad() 背后的并发机制：守卫改写 thread_local，Dispatcher 读它，以及跨线程时的三种处理
flowchart TB
    PY["<b>with torch.no_grad():</b><br/>Python 上下文管理器"] -- "进入 / 退出" --> G["<b>RAII 守卫（上篇第四章）</b><br/>• 进入：存旧值、设新值<br/>• 离开：恢复旧值"]
    G -- "读写当前线程那一份" --> TLS["<b>thread_local 状态（上篇第三章）</b><br/>• autograd_state_tls：梯度开关<br/>• raw_local_dispatch_key_set<br/>• current_streams"]
    TLS -- "每次算子调用读取" --> DISP["<b>Dispatcher 与 autograd kernel（上篇第五、七章）</b><br/>• included / excluded 参与选 dispatch key<br/>• GradMode::is_enabled() 决定是否建反向图"]
    TLS -- "新线程不继承" --> BND{"任务交给另一个线程"}
    BND -- "at::launch、autograd 引擎" --> TS["<b>ThreadLocalState（上篇第六章）</b><br/>调用方拍快照，工作线程用守卫装上"]
    BND -- "at::parallel_for" --> PF["<b>并行循环（第七章）</b><br/>• OpenMP 或原生线程池<br/>• 不传递状态，循环体只做算术"]
    BND -- "提交 CUDA kernel" --> CU["<b>当前 stream（第八章）</b><br/>• 各线程向自己的当前 stream 入队<br/>• 提交不加锁"]
    PF -- "任务队列大家共用" --> TP["<b>c10::ThreadPool（第三章）</b><br/>mutex + condition_variable + 队列"]
    TS -- "Tensor 跨线程拷贝" --> RC["<b>引用计数（第六章）</b><br/>std::atomic：relaxed 加、acq_rel 减"]
    classDef tls fill:#e8f4f8,stroke:#00788f;
    classDef shared fill:#fdf2e3,stroke:#c98a2b;
    class TLS,G,CU tls;
    class TP,RC shared;
```

蓝色的各有一份，橙色的大家共用。逐项列出来：

| | 数据 | 怎么保证不出错 | 在哪里讲 |
|---|---|---|---|
| <span style="white-space:nowrap">各有一份</span> | 梯度开关、排除的 key | `thread_local`，不用保护；用守卫改，离开时恢复 | 上篇[第三章](/cpp-concurrency-part-1-thread-local-and-guards.html#三thread_local每个线程一份)、[第四章](/cpp-concurrency-part-1-thread-local-and-guards.html#四守卫进入时改离开时恢复) |
| <span style="white-space:nowrap">各有一份</span> | 当前设备、当前 stream | 同上。初始值都指向同一条默认 stream | 上篇[第八章](/cpp-concurrency-part-1-thread-local-and-guards.html#八deviceguard切换当前设备与-stream)、本篇[第八章](#八cuda-kernel-的提交为什么不用锁) |
| <span style="white-space:nowrap">要带过去</span> | 上面这些 | 拍快照、传过去、装上。`at::launch` 会带，`parallel_for` 不带 | 上篇[第六章](/cpp-concurrency-part-1-thread-local-and-guards.html#六threadlocalstate把状态带到另一个线程)、本篇[第七章](#七atparallel_for把循环分给几个线程) |
| <span style="white-space:nowrap">大家共用</span> | 任务队列、显存分配器的表 | `std::mutex` | [第二章](#二数据竞争与-stdmutex)、[第三章](#三条件变量与线程池) |
| <span style="white-space:nowrap">大家共用</span> | 引用计数、全局的线程数设置 | `std::atomic` | [第四章](#四stdatomic不可分割的读改写)、[第六章](#六引用计数relaxed-加acq_rel-减) |
| <span style="white-space:nowrap">大家共用</span> | `Tensor` 的数据 | 各写各的一段；要写同一处就自己加锁 | [第六章](#六引用计数relaxed-加acq_rel-减)、[第七章](#七atparallel_for把循环分给几个线程) |
| <span style="white-space:nowrap">大家共用</span> | CUDA 的 stream | CUDA 自己保证 | [第八章](#八cuda-kernel-的提交为什么不用锁) |

Table: PyTorch 里多线程用到的数据，分别怎样保护

读到一段多线程的代码，先问每个变量属于哪一种，再看保护它的是什么。

还有一把锁没有讲：Python 的 GIL。C++ 代码被 Python 调用时，什么时候要拿着它，什么时候可以放开，由[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)来讲。那里放开和拿回 GIL 用的，还是守卫。

**配套代码**：小例子在 [`cpp-for-ai-infra/12-concurrency-2/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/12-concurrency-2)，`./run.sh` 编译、运行，并用 ThreadSanitizer 检查每种写法；`num_threads.sh` 需要 `torch==2.14.0`；这一步的 mini-c10 在 [`mini-c10/12-atomic-and-parallel/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/mini-c10/12-atomic-and-parallel)。

## 十一、自测

1. 两个线程同时执行 `if (cache.count(key) == 0) cache[key] = make(key);`，`cache` 是 `std::map`。把每个操作单独加锁行不行？

   <details markdown="1"><summary>答案</summary>

   不行。单独加锁没有了数据竞争，但检查和写入之间有空隙，两个线程都会看到不存在，`make` 被调用两次。要用同一把锁包住整句。

   </details>

2. `cv.wait(lock)` 不带条件会有什么问题？为什么必须用 `unique_lock`？

   <details markdown="1"><summary>答案</summary>

   线程可能被虚假唤醒，或者醒来时任务已经被别人取走，不重新检查就会从空队列里取。`wait` 睡着时要解锁、醒来后重新加锁，`lock_guard` 做不到。

   </details>

3. 引用计数加一用 `relaxed`，减一用 `acq_rel`，为什么不对称？

   <details markdown="1"><summary>答案</summary>

   加一时手里已经有引用，只要数得准。减一有两重身份：对别人，它是「我用完了」的标志，要 `release`；如果自己是最后一个，要看到别人之前的写入才能 `delete`，要 `acquire`。减之前不知道是哪一种，所以两个都要。

   </details>

4. 在 x86 的 Linux 上，设了 `OMP_NUM_THREADS=8`、`MKL_NUM_THREADS=2`，代码里又调用了 `torch.set_num_threads(4)`，`parallel_for` 用几个线程？什么情况下它根本不并行？

   <details markdown="1"><summary>答案</summary>

   4 个。`set_num_threads` 优先；不调用它就是 2 个。元素数不超过 `grain_size`、已经在另一个 `parallel_for` 里、线程数是 1，这三种情况下不并行。

   </details>

5. 两个 Python 线程各自在 GPU 上跑推理，都没有设置 stream。它们的 kernel 会在 GPU 上同时执行吗？

   <details markdown="1"><summary>答案</summary>

   不会。「当前 stream」虽然每个线程一份，初始值都是同一条默认 stream，任务进了同一条队列，按先后执行。要同时执行，得各自用 `torch.cuda.stream(...)` 切到自己的 stream。

   </details>

6. 为什么 `parallel_for` 的循环体里不能调用 `at::add`？

   <details markdown="1"><summary>答案</summary>

   工作线程没有得到调用方的 `thread_local` 状态，梯度开关、排除的 key 都是初始值，只有第 0 块和调用方一致。同一次调用里，各块的行为会不一样。

   </details>

[^q0]: `+=` 实际上是读、加、写三步，两个线程交错时会丢掉一次，计数少了，对象就会被提前释放。`std::atomic` 让三步不可分割。详见[第二章](#二数据竞争与-stdmutex)、[第四章](#四stdatomic不可分割的读改写)。
[^q1]: 它们是内存序，规定一次原子操作对旁边其他数据的保证。`relaxed` 只保证这个数自己不出错；`acq_rel` 还保证减到 0 的线程看得到别的线程之前的写入，这样才能安全地 `delete`。详见[第五章](#五内存序看到标志就能看到数据)、[第六章](#六引用计数relaxed-加acq_rel-减)。
[^q2]: 只在第 0 块生效，它由调用线程自己做；其余的块在工作线程上，读到的是初始值 `true`。所以循环体里只能用裸指针做算术，不能调算子。详见[第七章](#七atparallel_for把循环分给几个线程)。
[^q3]: 只有一个数，每次修改都能写成一个操作，用 `std::atomic`；几个数据要一起变，或者是容器，用 `std::mutex`。能不共用就不共用，让每个线程各写一段。详见[第十章](#十本文小结)。
