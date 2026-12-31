---
layout: post
series: cpp-for-ai-infra
title: "C++ 在 AI-Infra（12）：并发（下）——线程隔离与并行：thread_local、parallel_for 与 CUDA stream"
subtitle: "Concurrency, Part 2: Thread Isolation and Parallelism with thread_local, parallel_for and CUDA Streams"
tags: [C++, AI, AI-Infra]
catalog: true
date: 2026-02-09 12:00:00
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.14.0 发布于本文日期之后。

[上篇](/cpp-concurrency-part-1-locks-and-atomics.html)讲了怎样启动线程，以及线程之间怎样同步：加锁、等待、原子操作。锁写对了也有代价，线程要排队，漏一处就出错。本篇接着讲另一类办法：**从一开始就不共用**。先看一行几乎人人都写过的代码：

```python title="关掉梯度"
with torch.no_grad():
    y = model(x)
```

它看起来像一个全局开关：进去时关掉梯度，出来时恢复。如果真是这样，就有一个问题：一个进程里，一个线程在做推理，另一个线程在训练，前者一进 `with` 块，后者也跟着不记梯度了。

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
- 一个 `Tensor` 有几百万个元素，没法每个线程存一份，又怎样让几个线程一起算？[^q2]

本文要回答的核心问题是：

> **`torch.no_grad()` 为什么不影响别的线程？算子怎样用几个线程一起算，还不用加锁？[^q3]**

## 一、总览

不共用有三种做法，看数据是什么：

- **状态**，例如「现在要不要记梯度」：很小，每个线程自己存一份。
- **一大块数据**，例如 `Tensor`：没法各存一份，就切成几段，每个线程只写自己那一段。
- **GPU 任务**：放进队列，由 GPU 按顺序执行，提交的线程不用互相等。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：本篇主线：状态每个线程一份，数据切成几段，GPU 任务排进队列
flowchart TB
    subgraph TLS["状态：每个线程存一份，用守卫改，离开时自动恢复（第二至五章）"]
        direction TB
        C2["<b>torch.no_grad()（第二章）</b><br/>• thread_local：同一个名字，每个线程一份<br/>• 守卫：构造时改，析构时恢复<br/>• 从 with 语句到算子，影响谁、不影响谁<br/>• 写守卫的三个常见错误"]
        C3["<b>LocalDispatchKeySet（第三章）</b><br/>• 用守卫排除一组 key，分发时跳过<br/>• InferenceMode：一次改两份状态"]
        C4["<b>DeviceGuard（第四章）</b><br/>• 切换当前设备，离开时切回<br/>• 两层设计：设备类型何时才知道<br/>• CUDAStreamGuard：设备和 stream 一起切"]
        C5["<b>ThreadLocalState（第五章）</b><br/>• 新线程不继承这些状态<br/>• 拍快照，传过去，再装上"]
        C2 -- "同样的写法，换一种状态" --> C3
        C3 --> C4
        C4 -- "换了线程，状态要跟过去" --> C5
    end
    subgraph SPLIT["数据和任务：切成几段各写各的，或者排队（第六、七章）"]
        direction TB
        C6["<b>at::parallel_for（第六章）</b><br/>• 循环切成几块，各线程写自己的那一段<br/>• no_grad 在里面还生效吗<br/>• 用几个线程，由谁决定"]
        C7["<b>CUDA kernel 的提交（第七章）</b><br/>• stream 是一条队列，入队由 CUDA 保证<br/>• 默认情况下，所有线程用同一条"]
        C6 -- "换成 GPU" --> C7
    end
    C8["<b>mini-c10（第八章）</b><br/>• GradMode 和 NoGradGuard<br/>• 用守卫和线程写一个 parallel_for"]
    C5 -- "数据太大，没法各存一份" --> C6
    C7 -- "自己写一遍" --> C8
    classDef tls fill:#eef4fb,stroke:#5b8dc9,color:#222
    classDef key fill:#fde7c8,stroke:#c98a00,color:#222
    classDef op fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2,C3,C4,C5 tls
    class C6,C7 key
    class C8 op
```

**说明**：

- **`torch.no_grad()`**：一个每线程一份的变量，加一个自动恢复的对象，就是它的全部机制（[第二章](#二thread_local-加守卫torchno_grad-的实现)）。
- **`LocalDispatchKeySet`**：自动求导的 kernel 靠它避免再次进入自己（[第三章](#三localdispatchkeyset分发时跳过哪些-key)）。
- **`DeviceGuard`**：同一种守卫，管的是 GPU 的状态（[第四章](#四deviceguard切换当前设备与-stream)）。
- **`ThreadLocalState`**：新线程不会继承这些状态，要手动带过去（[第五章](#五threadlocalstate把状态带到另一个线程)）。
- **`at::parallel_for`**：CPU 算子怎样用满所有核（[第六章](#六atparallel_for把循环切成几段)）。
- **CUDA kernel 的提交**：两个线程可以同时提交，不用加锁（[第七章](#七cuda-kernel-的提交为什么不用锁)）。

### 1. 本文的章节安排

| 章 | C++ 机制 | 用在哪里 |
|---|---|---|
| 二 | `thread_local`、RAII 守卫 | `torch.no_grad()` |
| 三 | 同上，存的是一组位标志 | `LocalDispatchKeySet`、`InferenceMode` |
| 四 | 守卫加虚函数或模板 | `DeviceGuard`、`CUDAStreamGuard` |
| 五 | 快照随 lambda 带到另一个线程 | `ThreadLocalState`、`at::launch` |
| 六 | OpenMP、线程池 | `at::parallel_for` |
| 七 | 每个线程自己的当前 stream | CUDA kernel 的提交 |
| 八 | mini-c10 | `GradMode`、`parallel_for` |
| 九、十 | 小结（含两篇合起来的总结）与自测 | |

Table: 本文的章节安排

## 二、`thread_local` 加守卫：`torch.no_grad()` 的实现

### 1. `thread_local`：同一个名字，每个线程一份

```cpp title="ex01_thread_local.cpp"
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
> 目的一样，用法不同。Java 的 `ThreadLocal<T>` 是一个对象，要通过 `get()` 和 `set()` 读写；C++ 的 `thread_local` 是变量的一种存放方式，直接读写就行。有一点两边相同：线程池里的线程一直活着，上一个任务留下的值，下一个任务会看到。Java 靠任务结束时调用 `remove()`，C++ 靠下一节的守卫。

> [!NOTE] 读源码时会碰到的平台差异
> - **访问的开销**：和普通变量差不多。但如果变量定义在另一个动态库里，每次访问可能要调一次 `__tls_get_addr`。所以有的守卫会把 TLS 变量的地址存成一个指针 `tls_`，只查一次。
> - **Windows**：`thread_local` 变量不能从动态库里导出，只能导出一个读取它的函数。`LocalDispatchKeySet.h` 里的 `#if defined(_MSC_VER)` 就是为此写的。
> - **`C10_DEFINE_TLS_static`**：老版 Android 不支持 `thread_local`，这个宏在那里换成另一种实现，在别处就是 `thread_local`。

### 2. 守卫：进入时改，离开时恢复

```cpp title="ex02_guard.cpp"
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

`guard` 是局部变量，离开花括号时析构，值就恢复了。中途 `return` 或者抛出异常也一样，因为析构函数总会运行。写法和上篇的 `lock_guard` 一样，只是把「加锁、解锁」换成了「改值、恢复」，所以也叫**守卫**。

![main 的 grad 从 true 变 false 再恢复，worker 自己的那一份一直是初始值 true](/img/in-post/cpp-concurrency-part-2-thread-local-and-parallelism-two-copies.svg)

`main` 正在守卫里的时候启动 `worker`，它读到的仍是 1：它有自己的一份，从初始值 `true` 开始。

开头的问题到这里已经有答案了，`torch.no_grad()` 用的就是这两样东西。

> [!NOTE] Java 经验参照：try / finally
> 同样的事在 Java 里要写成 `prev = TL.get(); TL.set(v); try { … } finally { TL.set(prev); }`，漏掉 `finally` 就不会恢复。C++ 把恢复写在析构函数里，使用的人只写一行声明，没有地方可以漏。

### 3. 写：从 Python 到一个 C++ 变量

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

### 4. 读：算子怎样用它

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

### 5. 影响谁，不影响谁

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

### 6. 常见错误一：没有起名字

```cpp title="ex03_unnamed_guard.cpp（节选）"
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

### 7. 常见错误二：析构时写成固定的值

既然进去之前是 `true`，析构时直接写 `grad = true` 行不行？只有一层时看不出问题，嵌套起来就错了：

```cpp title="ex04_nested_guard.cpp（节选）"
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

![内层守卫记下 false，外层记下 true，析构时各自写回](/img/in-post/cpp-concurrency-part-2-thread-local-and-parallelism-nested.svg)

### 8. 常见错误三：拷贝，或者交给别的线程析构

真实的 `AutoGradMode` 里有四行 `= delete`：

```cpp title="c10/core/GradMode.h（节选）"
  AutoGradMode(const AutoGradMode&) = delete;
  AutoGradMode(AutoGradMode&&) = delete;
  AutoGradMode& operator=(const AutoGradMode&) = delete;
  AutoGradMode& operator=(AutoGradMode&&) = delete;
```

如果能拷贝，就有两个对象在析构时各写一次旧值，后一次可能把别人刚设好的值覆盖掉。如果能移动，被移走的那个对象析构时该不该恢复，还得多记一个标志。干脆都不允许：**一个守卫对应一段作用域**。

守卫也不能交给别的线程去析构：`AutoGradMode` 析构时改的是「当前线程」的变量，那就成了别的线程的那一份。删掉移动构造能挡住直接移动，但挡不住有人把守卫放在堆上，再把 `unique_ptr` 传过去，这要靠写代码的人自己避免。

### 9. PyTorch 里还有哪些

「梯度要不要记」只应该影响写了 `with` 的那段代码，而一段代码总是在某一个线程上执行，所以做成每个线程一份正好合适。同类的状态还有不少：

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

`raw_local_dispatch_key_set` 在第三章讲，`current_streams` 和 `targetDeviceIndex` 在第四章，`in_at_parallel` 和 `this_thread_id` 在第六章。它们记的都是「当前用什么」，这类状态常叫**上下文**。

改它们的都是守卫。名字以 `Guard` 或 `Mode` 结尾，又没有别的成员函数的类型，基本都是这个写法：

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

## 三、`LocalDispatchKeySet`：分发时跳过哪些 key

### 1. 用守卫排除一组 key

[《多态（下）》](/cpp-polymorphism-part-2-type-erasure-and-tagged-unions.html#五分发表与-atadd-的完整链路)讲过，一次 `at::add` 会走两趟：先进 Autograd 的 kernel，记下梯度信息，再去掉 Autograd 这个 key，进 CPU 或 CUDA 的 kernel。

Autograd 的 kernel 内部还可能调别的算子。这些新的调用不应该再记梯度，也就是说，这段时间里**这个线程上所有的调用**都要跳过 Autograd。做法还是一个 `thread_local` 加一个守卫：

```cpp title="ex05_key_set.cpp（节选）"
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

`included_` 用来临时打开一层本来没有的功能，例如 `torch.jit.trace` 录制期间，会加上 `Tracer` 这个 key，让每个算子先经过记录的那一层。Python 的上下文管理器不能用 C++ 的守卫（上一章讲过，进入和退出是两次独立的调用），所以另有一组普通函数 `tls_set_dispatch_key_included` / `tls_set_dispatch_key_excluded`，进入时设置，退出时自己还原。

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

{% include anim.html name="cpp-concurrency-part-2-thread-local-and-parallelism-exclude-guards-steps" title="两个 Exclude 守卫嵌套时，保存的旧集合与 excluded 集合的逐步演示（只画三族 key）" %}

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

![守卫的 saved_state_ 存着旧集合，tls_ 指向构造它的线程，另一个线程的那一份不变](/img/in-post/cpp-concurrency-part-2-thread-local-and-parallelism-key-set-guards.svg)

守卫的 `tls_` 指向构造它的那个线程的变量。这一点和 `AutoGradMode` 不同：交给别的线程去析构，改的仍是原来那个线程的变量，而那个线程可能正在读它，成了数据竞争，甚至可能已经结束，指针悬空。所以两种守卫都不能跨线程。

> [!NOTE] 守卫只恢复自己管的那一半
> `ExcludeDispatchKeyGuard` 只存、只恢复 `excluded`，不碰 `included`。如果它把两个都存下来再整份写回，中间有人用普通函数 `tls_set_dispatch_key_included` 改了另一半，就会被它抹掉。`InferenceMode` 和 `ThreadLocalStateGuard` 是整份恢复的，走的是 `_force_tls_local_dispatch_key_set`。

## 四、`DeviceGuard`：切换当前设备与 stream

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

**stream** 是 GPU 上的一条任务队列，提交到同一条 stream 的任务按先后顺序执行。每个线程记着自己在每张卡上用的是哪条，这就是第二章表里的 `current_streams`。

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

## 五、`ThreadLocalState`：把状态带到另一个线程

### 1. 拍快照，传过去，再装上

有时确实希望状态跟过去。比如把一个计算任务交给线程池，它应该和调用它的地方一样，也不记梯度。`thread_local` 没有「继承」这回事，只能自己带：

```cpp title="ex06_propagate.cpp"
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

`at::launch` 把任务交给线程池（就是上篇读过的 `c10::ThreadPool`），它是这样用的：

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
| `at::parallel_for` | 不带 | 循环体只该做算术，不该调算子，用不着这些状态。下一章细讲 |
| 当前的 CUDA stream | 都不带 | 不在 `ThreadLocalState` 里，要自己传过去再切 |

Table: 换线程时，TLS 状态会不会跟过去

> [!NOTE] Java 经验参照：InheritableThreadLocal
> Java 的 `InheritableThreadLocal` 会在创建子线程时把值拷过去，C++ 没有对应的东西。不过它对线程池也没有用，池里的线程早就创建好了，仍要在提交任务时手动保存、执行时恢复。`ThreadLocalState` 做的就是这件事。

## 六、`at::parallel_for`：把循环切成几段

### 1. 用法

状态很小，每个线程存一份没有问题；`Tensor` 的数据动辄几百 MB，只能共用。但共用不等于会撞上：CPU 算子的主体是一个大循环，每个元素互不相关，切成几段，每个线程只写自己那一段就行：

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
- **`!in_parallel_region()`**：已经在一个 `parallel_for` 里了，内层就直接在当前线程上做，不再分。所以并行要放在最外层。这个标志是第二章表里的 `in_at_parallel`，一个 `thread_local` 加守卫。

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

> [!NOTE] 各写各的，也可能互相拖慢：false sharing
> CPU 的缓存以 64 字节为一行（Apple 芯片是 128）。两个线程写的虽是不同变量，但如果挨在同一行里，每次写都会让对方的缓存失效，结果正确，却比一个线程还慢。例如几个线程各自往 `sum[tid]` 里累加，`sum` 是挨着的几个 `float`。改法是先加到自己的局部变量里，最后只写一次。`parallel_for` 切出来的每段都有几万个元素，只有交界处的一行会撞上，影响可以忽略。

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

它不传递前几章讲的那些 `thread_local` 状态。在 `no_grad` 里调用它，四块各自读到的 `grad`：

![no_grad 里的 parallel_for(0, 1000, 300)：四块，只有第 0 块在调用线程上](/img/in-post/cpp-concurrency-part-2-thread-local-and-parallelism-chunks.svg)

同一次调用里，四块读到的不一致：第 0 块是 0，其余三块是 1。如果在循环体里调用 `at::add`，第 0 块不记梯度，其余三块会记，排除的 key、当前设备也都对不上。

**循环体里只用裸指针做算术，不调算子**，这个问题就不存在：要不要记梯度，在进 `parallel_for` 之前就已经决定好了。不传递也是有意的，这是最内层的循环，每次都拷贝十几项状态不划算。真的需要传递时，用上一章的 `at::launch`。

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

没有 OpenMP 的构建（例如移动端）用 ATen 自己的线程池，也就是上篇的 `c10::ThreadPool`。分块各写各的，不用锁；但「所有块都做完了没有」是大家共用的，这里就用上了上篇的几样工具：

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

{% include anim.html name="cpp-concurrency-part-2-thread-local-and-parallelism-invoke-parallel-steps" title="parallel_for(0, 1000, 300, f) 在原生线程池上的分块、remaining 递减与唤醒的逐步演示（一种可能的交错）" %}

这里的 `cv.wait(lk)` 没有带条件，也不在循环里，违反了上篇第四章的规则：如果发生虚假唤醒，调用方会提前返回，而别的线程还在用它栈上的 `state`。更稳妥的写法是 `state.cv.wait(lk, [&] { return state.remaining == 0; });`。

两种实现的分块方法也不一样。同样是 1000 个元素、`grain_size` 300、8 个线程：

| | OpenMP | 原生线程池 |
|---|---|---|
| 怎么算 | 先定块数：`min(8, divup(1000, 300))` = 4 | 先定块大小：`max(300, divup(1000, 8))` = 300 |
| 各块 | [0, 250)<br/>[250, 500)<br/>[500, 750)<br/>[750, 1000) | [0, 300)<br/>[300, 600)<br/>[600, 900)<br/>[900, 1000) |
| 没有任务的线程 | 也会进入并行区，算完起点就退出 | 不会被叫醒 |
| lambda 怎么传 | 模板参数，可以内联 | `std::function`，多一次间接调用 |
| 和 MKL 的关系 | 共用一组线程 | 各有一组线程 |

Table: 两种实现的差别

## 七、CUDA kernel 的提交为什么不用锁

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

所以两个线程什么都不设时，任务进的是同一条队列，谁先谁后要看谁先提交。想让它们在 GPU 上同时执行，要各自切到自己的 stream：Python 里用 `torch.cuda.Stream`，C++ 里用第四章的 `CUDAStreamGuard`。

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

CUDA 接管的只有提交。PyTorch 自己共用的数据，还是要自己保护，上篇讲过两处：

- **显存分配器**：所有线程共用一张空闲块的表，用 `recursive_mutex`。每次在 GPU 上创建 `Tensor` 都会经过它。
- **stream 池**：每张卡第一次用到时创建，用 `call_once`。

所以两个线程各用各的 stream，kernel 可以在 GPU 上同时执行，但申请显存时仍会短暂地排队。

## 八、mini-c10：`GradMode` 与 `parallel_for`

### 1. `GradMode` 与 `NoGradGuard`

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

`demo.cpp` 把第二章讲过的几种情况各跑一遍：

```text title="输出（前 7 行）"
1. main, before the guard: 1
2. main, inside the guard: 0
3. another thread, at the same time: 1
4. main, after a nested guard: 0
5. main, after the guard: 1
6. main, left the guard by an exception: 1
7. main, after a guard without a name: 1
```

第 3 行是核心问题的答案，第 4 行说明恢复的是旧值，第 6 行说明抛异常也会恢复，第 7 行是没有起名字的守卫。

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

分块的算法和 OpenMP 版相同。为了简单，每次都新建线程，没有用线程池。新建一个线程要几十微秒，循环很短时比计算本身还贵，真实的实现都会复用线程；`add` 和 `mul` 的循环也换成了它。接着上面的输出：

```text title="输出（后 5 行）"
8. 4 chunks, each element's chunk starts at: 0 0 0 3 3 3 6 6 6 9
   chunk 0 ran on the calling thread: 1
9. 4 outer chunks x 2 inner loops -> 8 inner chunks
10. inside no_grad, grad mode seen by each chunk: 0 1 1 1
11. caught on the calling thread: chunk 2 failed
12. sum of add(a, a) = 2e+06
```

- **第 9 行**：内层没有再分，每个内层循环只有 1 块。
- **第 10 行**：第六章的图，只有第 0 块读到 0。
- **第 11 行**：工作线程里的异常，在调用方的线程上接住了。

## 九、本文小结

### 1. 本篇：怎样做到不共用

**`torch.no_grad()` 为什么不影响别的线程？** 它只改了一个变量。`__enter__` 记下旧值，改成 `false`；`__exit__` 写回旧值。这个变量是 `thread_local`，每个线程有自己的一份，新线程从初始值 `true` 开始。要让它跟过去，得在调用方的线程上拍下快照，到工作线程上装好，`at::launch` 和反向传播都是这样做的。

**算子怎样用几个线程一起算，还不用加锁？** CPU 上把循环切成几段，每个线程只写自己的那一段；GPU 上把任务放进 stream，由 CUDA 保证入队安全，按顺序执行。

写守卫时记住四条：

1. 记下旧值，析构时写回旧值，不要写固定的值。
2. 使用时要起名字。
3. 禁止拷贝和移动，也不要交给别的线程析构。
4. 不要在守卫的作用域里 `await`。

### 2. 两篇合起来：哪些各有一份，哪些大家共用

上篇讲多线程与同步，本篇讲线程隔离与并行。真实的程序里两类总是同时出现，以 `torch.no_grad()` 为线索，连起来是这样一张图：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 280}}}%%
%% 图：torch.no_grad() 背后的并发机制：守卫改写 thread_local，Dispatcher 读它，以及跨线程时的三种处理
flowchart TB
    PY["<b>with torch.no_grad():</b><br/>Python 上下文管理器"] -- "进入 / 退出" --> G["<b>RAII 守卫（第二章）</b><br/>• 进入：存旧值、设新值<br/>• 离开：恢复旧值"]
    G -- "读写当前线程那一份" --> TLS["<b>thread_local 状态（第二章）</b><br/>• autograd_state_tls：梯度开关<br/>• raw_local_dispatch_key_set<br/>• current_streams"]
    TLS -- "每次算子调用读取" --> DISP["<b>Dispatcher 与 autograd kernel（第二、三章）</b><br/>• included / excluded 参与选 dispatch key<br/>• GradMode::is_enabled() 决定是否建反向图"]
    TLS -- "新线程不继承" --> BND{"任务交给另一个线程"}
    BND -- "at::launch、autograd 引擎" --> TS["<b>ThreadLocalState（第五章）</b><br/>调用方拍快照，工作线程用守卫装上"]
    BND -- "at::parallel_for" --> PF["<b>并行循环（第六章）</b><br/>• OpenMP 或原生线程池<br/>• 不传递状态，循环体只做算术"]
    BND -- "提交 CUDA kernel" --> CU["<b>当前 stream（第四、七章）</b><br/>• 各线程向自己的当前 stream 入队<br/>• 提交不加锁"]
    PF -- "任务队列大家共用" --> TP["<b>c10::ThreadPool（上篇第四章）</b><br/>mutex + condition_variable + 队列"]
    TS -- "Tensor 跨线程拷贝" --> RC["<b>引用计数（上篇第六章）</b><br/>std::atomic：relaxed 加、acq_rel 减"]
    classDef tls fill:#e8f4f8,stroke:#00788f;
    classDef shared fill:#fdf2e3,stroke:#c98a2b;
    class TLS,G,CU tls;
    class TP,RC shared;
```

蓝色的各有一份，橙色的大家共用。逐项列出来：

| | 数据 | 怎么保证不出错 | 在哪里讲 |
|---|---|---|---|
| <span style="white-space:nowrap">各有一份</span> | 梯度开关、排除的 key | `thread_local`，不用保护；用守卫改，离开时恢复 | [第二章](#二thread_local-加守卫torchno_grad-的实现)、[第三章](#三localdispatchkeyset分发时跳过哪些-key) |
| <span style="white-space:nowrap">各有一份</span> | 当前设备、当前 stream | 同上。初始值都指向同一条默认 stream | [第四章](#四deviceguard切换当前设备与-stream)、[第七章](#七cuda-kernel-的提交为什么不用锁) |
| <span style="white-space:nowrap">要带过去</span> | 上面这些 | 拍快照、传过去、装上。`at::launch` 会带，`parallel_for` 不带 | [第五章](#五threadlocalstate把状态带到另一个线程)、[第六章](#六atparallel_for把循环切成几段) |
| <span style="white-space:nowrap">各写一段</span> | `Tensor` 的数据 | 循环切成几段；要写同一处就自己加锁 | [第六章](#六atparallel_for把循环切成几段) |
| <span style="white-space:nowrap">大家共用</span> | 任务队列、显存分配器的表 | `std::mutex`、`std::recursive_mutex` | 上篇[第三章](/cpp-concurrency-part-1-locks-and-atomics.html#三stdmutex一次只让一个线程进来)、[第四章](/cpp-concurrency-part-1-locks-and-atomics.html#四条件变量与-future等另一个线程) |
| <span style="white-space:nowrap">大家共用</span> | 通信组注册表、算子表 | 读写锁、`LeftRight` | 上篇[第三章](/cpp-concurrency-part-1-locks-and-atomics.html#三stdmutex一次只让一个线程进来)、[第五章](/cpp-concurrency-part-1-locks-and-atomics.html#五stdatomic不可分割的读改写) |
| <span style="white-space:nowrap">大家共用</span> | 引用计数、停止标志、全局的线程数设置 | `std::atomic` | 上篇[第五章](/cpp-concurrency-part-1-locks-and-atomics.html#五stdatomic不可分割的读改写)、[第六章](/cpp-concurrency-part-1-locks-and-atomics.html#六内存序看到标志就能看到数据) |
| <span style="white-space:nowrap">大家共用</span> | stream 池 | 只创建一次：`call_once` | 上篇[第七章](/cpp-concurrency-part-1-locks-and-atomics.html#七只初始化一次) |
| <span style="white-space:nowrap">大家共用</span> | CUDA 的 stream | CUDA 自己保证 | [第七章](#七cuda-kernel-的提交为什么不用锁) |

Table: PyTorch 里多线程用到的数据，分别怎样保护

读到一段多线程的代码，先问每个变量属于哪一种，再看保护它的是什么。自己写的时候反过来：先想能不能各有一份、各写一段，不行再加锁。

还有一把锁没有讲：Python 的 GIL。C++ 代码被 Python 调用时，什么时候要持有它，什么时候可以释放，由[《与 Python 之间（上）》](/cpp-python-binding-part-1-refcount-gil-and-pybind11.html)来讲。那里释放和重新获取 GIL 用的，还是守卫。

**配套代码**：小例子在 [`cpp-for-ai-infra/12-concurrency-2/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/12-concurrency-2)，`./run.sh` 编译、运行并核对输出，`no_grad_threads.py` 和 `num_threads.sh` 需要 `torch==2.14.0`；这一步的 mini-c10 在 [`mini-c10/12-grad-mode-and-parallel/`](https://github.com/arganzheng/ai-learning-labs/tree/main/cpp-for-ai-infra/mini-c10/12-grad-mode-and-parallel)。

## 十、自测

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

4. 为什么 `torch.no_grad()` 的 Python 代码不用 C++ 的 `NoGradGuard`？

   <details markdown="1"><summary>答案</summary>

   `__enter__` 和 `__exit__` 是两次独立的 C++ 调用，第一次返回时局部的守卫就析构了。所以旧值存在 Python 对象里，退出时再调一次写入的函数。

   </details>

5. `ThreadLocalState` 是在哪个线程上构造的？在工作线程上构造行不行？

   <details markdown="1"><summary>答案</summary>

   在调用方的线程上，和任务一起按值带过去。在工作线程上构造，拍到的是工作线程自己的状态，等于没有传。

   </details>

6. 在 x86 的 Linux 上，设了 `OMP_NUM_THREADS=8`、`MKL_NUM_THREADS=2`，代码里又调用了 `torch.set_num_threads(4)`，`parallel_for` 用几个线程？什么情况下它根本不并行？

   <details markdown="1"><summary>答案</summary>

   4 个。`set_num_threads` 优先；不调用它就是 2 个。元素数不超过 `grain_size`、已经在另一个 `parallel_for` 里、线程数是 1，这三种情况下不并行。

   </details>

7. 两个 Python 线程各自在 GPU 上跑推理，都没有设置 stream。它们的 kernel 会在 GPU 上同时执行吗？

   <details markdown="1"><summary>答案</summary>

   不会。「当前 stream」虽然每个线程一份，初始值都是同一条默认 stream，任务进了同一条队列，按先后执行。要同时执行，得各自用 `torch.cuda.stream(...)` 切到自己的 stream。

   </details>

8. 为什么 `parallel_for` 的循环体里不能调用 `at::add`？

   <details markdown="1"><summary>答案</summary>

   工作线程没有得到调用方的 `thread_local` 状态，梯度开关、排除的 key 都是初始值，只有第 0 块和调用方一致。同一次调用里，各块的行为会不一样。

   </details>

[^q0]: 每个线程各有一份的变量。感叹号提醒的是：这个守卫只影响当前线程，新启动的线程仍从初始值 `true` 开始。详见[第二章](#二thread_local-加守卫torchno_grad-的实现)。
[^q1]: 声明成一个有名字的局部变量就行：构造时改值，离开作用域时析构函数恢复。能拷贝的话，两个对象会各恢复一次，后一次可能覆盖别人刚设好的值。详见[第二章](#二thread_local-加守卫torchno_grad-的实现)。
[^q2]: 把循环切成几段，每个线程只写自己的那一段，互不重叠，就不用加锁。PyTorch 里是 `at::parallel_for`。详见[第六章](#六atparallel_for把循环切成几段)。
[^q3]: 梯度开关是一个 `thread_local` 变量，每个线程有自己的一份，改了只影响自己。算子把数据切成几段各写各的，GPU 任务则排进 stream，都没有两个线程写同一处，所以不用加锁。详见[第九章](#九本文小结)。
