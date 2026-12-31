---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（10）：并发、异步与任务协作（上）——线程与进程"
subtitle: "Python Concurrency (I): Threads and Processes"
tags: [Python]
catalog: true
updated: 2026-12-31
date: 2026-01-28
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 PyTorch v2.14.0 发布于本文日期之后。

一个用 FastAPI 写的推理网关，后面接着 GPU 上的推理引擎：压测到每秒 200 个请求时 p99 延迟涨到 8 秒，而 GPU 利用率只有 30%。算力空着，请求却在排队。第一反应是「多开几个线程」，没用：请求处理里有一段自己写的文本清洗与 JSON 拼装，是纯 Python 代码，32 个线程也只能一个一个地算。换成多进程，吞吐上去了，但每个进程各自加载了一份 5 GB 的模型，显存翻了几倍。

> **为什么开了 32 个线程，还是一个一个算？[^q0] 换成进程能用上多核，要付什么代价？[^q1]**

## 一、总览

### 1. 三篇共同的问题与分工

并发这三篇一起回答一个问题：**算力空着，请求却在排队，怎样让一个网关同时照看很多请求，又不被其中某一段拖住？**

开头的网关其实有三个故障：预处理算不快，一个同步调用会卡住所有请求，队列没有上限。三篇就按故障来分，每篇解决一个：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：三篇的全貌：网关的三个故障，每篇解决一个，再把问题交给下一篇
flowchart TB
    subgraph PA["上篇（本篇）：线程与进程"]
        direction TB
        A1["<b>故障：开了 32 个线程，还是一个一个算</b><br/>• 预处理是纯 Python 计算，占着 GIL"]
        A2["<b>按时间花在哪里选</b><br/>• 等待用线程<br/>• 纯 Python 计算用进程<br/>• 进程的代价：数据要专门搬过去"]
        A1 --> A2
    end
    subgraph PB["中篇：asyncio"]
        direction TB
        B1["<b>故障：一个同步调用，所有请求都停住</b><br/>• 协程共用一个线程"]
        B2["<b>一个线程照看几千个请求</b><br/>• 等待时让出，由事件循环叫醒<br/>• 阻塞的代码交给线程池和进程池"]
        B1 --> B2
    end
    subgraph PC["下篇：组合成推理服务"]
        direction TB
        C1["<b>故障：队列一直涨，直到进程被杀</b><br/>• 收得进来，处理不完"]
        C2["<b>三种模型各管一段</b><br/>• 用有界队列和 Future 连起来<br/>• 超过上限就拒绝<br/>• 变慢时先拆延迟，再找原因"]
        C1 --> C2
    end
    A2 -->|"几千个请求都在等，<br/>开不起几千个线程"| B1
    B2 -->|"三种模型都有了，<br/>还没有拼成服务"| C1
    classDef now fill:#fff3e0,stroke:#ef6c00,color:#222
    classDef other fill:#eceff1,stroke:#90a4ae,color:#222
    class A1,A2 now
    class B1,B2,C1,C2 other
```

| 篇 | 解决哪个故障 | 回答什么 |
|---|---|---|
| 上篇（本篇） | 纯 Python 计算占住 GIL | 线程为什么没有变快<br/>换成进程要付什么代价 |
| [中篇](/python-concurrency-asyncio.html) | 一个同步调用卡住所有请求 | 一个线程怎么照看几千个请求<br/>阻塞的代码该放到哪里 |
| [下篇](/python-concurrency-combining-models-into-an-inference-service.html) | 队列一直涨，直到进程被杀 | 三种模型怎么拼成一个服务<br/>过载时怎么稳住，变慢了怎么查 |

Table: 并发三篇各解决网关的哪个故障

### 2. 本篇的主线

两个问题的根源都在 CPython 的全局解释器锁（GIL）。它决定了线程适合等待、不适合计算；要用上多核就得换成进程，而进程之间互相隔离，数据要专门搬过去。所以本文从 GIL 讲起，先讲线程，再讲进程，每一种都按「怎么启动、怎么配合、边界在哪」的顺序讲。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：GIL 让线程只在等待时有效，要用多核就换成进程，再处理隔离带来的代价
flowchart TB
    C2["<b>并发、并行与 GIL（第二章）</b><br/>• 并发与并行的差别<br/>• GIL 保护引用计数<br/>• 等待时释放，计算时每 5 ms 交接"]
    subgraph TH["线程（第三、四章）"]
        direction TB
        C3["<b>线程：适合等待的任务（第三章）</b><br/>• map 与 submit<br/>• 超时、取消、停止<br/>• 线程数设多少"]
        C4["<b>线程之间怎么配合（第四章）</b><br/>• 有界队列与背压<br/>• Lock、Semaphore、Event<br/>• threading.local"]
        C3 -->|"多个线程要交接数据"| C4
    end
    subgraph PR["进程（第五、六章）"]
        direction TB
        C5["<b>进程：启动与数据（第五章）</b><br/>• fork、spawn、forkserver<br/>• 序列化与共享内存"]
        C6["<b>进程的协作与边界（第六章）</b><br/>• DataLoader 怎样限量派任务<br/>• 停止、崩溃、上下文"]
        C5 -->|"内存隔离带来新的代价"| C6
    end
    C2 -->|"等待时别的线程能跑"| C3
    C4 -->|"纯 Python 计算仍用不上多核"| C5
    classDef base fill:#fdecea,stroke:#c62828,color:#222
    classDef th fill:#e3f2fd,stroke:#1565c0,color:#222
    classDef pr fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2 base
    class C3,C4 th
    class C5,C6 pr
```

**说明**：

- **并发、并行与 GIL**：同一时刻只有一个线程执行 Python 字节码，等待 I/O 时会让出来（[第二章](#二并发并行与-gil)）。
- **线程**：怎么提交任务、怎么取结果，以及超时和取消能做到什么（[第三章](#三线程适合等待的任务)）。
- **线程之间怎么配合**：用有界队列交接数据，用锁保护共享状态（[第四章](#四线程之间怎么配合)）。
- **进程的启动与数据**：每个进程有自己的解释器和 GIL，代价是数据要搬过去（[第五章](#五进程启动与数据)）。
- **进程的协作与边界**：怎么限量派任务，worker 崩溃了会怎样（[第六章](#六进程的协作与边界)）。

### 3. 本文的章节安排

| 章 | 主题 | 小节 |
|---|---|---|
| 二 | 并发、并行与 GIL | 1 并发和并行差在哪<br/>2 GIL 保护的是什么<br/>3 等待时主动释放<br/>4 计算时每 5 ms 交接一次 |
| 三 | 线程：适合等待的任务 | 1 什么任务适合线程<br/>2 map：按提交顺序取结果<br/>3 submit 与 Future：先完成先处理<br/>4 超时、取消、停止各能做到什么<br/>5 线程数设多少 |
| 四 | 线程之间怎么配合 | 1 有界队列与背压<br/>2 Lock：计数为什么会丢<br/>3 Semaphore、Event、Condition 何时用<br/>4 threading.local |
| 五 | 进程：启动与数据 | 1 进程池<br/>2 fork、spawn、forkserver<br/>3 fork 为什么会卡死<br/>4 数据怎么过去：序列化与共享内存 |
| 六 | 进程的协作与边界 | 1 DataLoader 怎样限量派任务<br/>2 怎么停掉一个进程<br/>3 worker 崩溃了会怎样<br/>4 上下文不会跟过去 |
| 七 | 本文小结 | |
| 八 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、并发、并行与 GIL

本文以 **Python 3.12** 的默认构建为准，输出都在 CPython 3.12 上得到；3.13、3.14、3.15 的变化单独标注。

### 1. 并发和并行差在哪

- **并发（concurrency）**：多个任务在同一段时间里交替推进。一个线程在几个网络请求之间来回切换，某一刻只在处理其中一个，但几个请求都在往前走。
- **并行（parallelism）**：多个任务在同一时刻一起执行，例如几个进程各占一个 CPU 核心。

![并发与并行的时间线示意](/img/in-post/python-concurrency-threads-and-processes-concurrency-vs-parallelism.svg)

等待型的任务只要并发就能变快，计算型的任务必须并行才能变快。Python 的线程能做到哪一种，取决于 GIL。

### 2. GIL 保护的是什么

GIL（Global Interpreter Lock，全局解释器锁）是 CPython 解释器里的一把锁：**线程要拿到它才能执行 Python 字节码**，所以同一时刻只有一个线程在执行 Python 代码。

它首先保护的是引用计数。CPython 的每个对象都带一个计数，记着有多少处在引用它，减到 0 就立即释放。赋值、传参、函数返回都会改这个计数，而「加 1」要分两步：读出旧值，写回新值。两个线程交错执行，就会少加一次：

![没有锁时引用计数少加一次](/img/in-post/python-concurrency-threads-and-processes-refcount.svg)

给每个对象各配一把锁也能解决，但每次赋值都要加锁、放锁，单线程代码会明显变慢。CPython 选了一把管住整个解释器的大锁，代价就是多个线程不能同时执行 Python 代码。

> [!NOTE] 与 Java 对照：JVM 没有这把锁
> JVM 用追踪式垃圾回收，不靠引用计数，所以不需要 GIL，多个线程可以同时执行 Java 代码。把 `ExecutorService` 加纯计算直接翻译成 `ThreadPoolExecutor`，16 个线程会和 1 个线程一样慢。
>
> GIL 也不是 `synchronized`，更不是 `volatile`：它保护解释器自己的状态，不保证你的一段业务代码是原子的（见第四章第 2 节）。

### 3. 等待时主动释放

线程要去等一件和 Python 无关的事时，会先放掉 GIL，等到了再重新去拿：

- 网络和文件读写；
- `time.sleep()`；
- 等锁、等队列；
- 许多 C 扩展的长计算，例如 NumPy、PyTorch 的不少算子。是否释放由扩展自己决定，不能只看它是不是 C 写的。

所以 32 个线程等 32 个网络响应，可以同时等。GIL 对各类任务的影响就清楚了：

| 任务 | 开多个线程能加速吗 | 原因 |
| :--- | :--- | :--- |
| 网络、文件读写 | 能 | 等待期间 GIL 已释放 |
| 释放 GIL 的 C 扩展计算 | 能 | 计算时不占 GIL，几个线程可以各用一个核 |
| 纯 Python 计算 | 不能 | 计算时一直需要 GIL |

Table: GIL 对各类任务能否靠多线程加速的影响

### 4. 计算时每 5 ms 交接一次

两个线程都在跑纯 Python 计算时，谁也不会主动去等，GIL 靠定时交接：

1. 等 GIL 的线程先等 5 ms（`sys.getswitchinterval()` 返回 0.005）；
2. 到时还没等到，就设一个「请求释放」的标志；
3. 拿着 GIL 的线程执行到下一个检查点（循环回跳、函数调用等），看到标志就交出来。

{% include anim.html name="python-concurrency-threads-and-processes-gil-handoff-steps" title="两个线程交接 GIL 的逐步演示（32 个线程缩小为 2 个）" %}

交接只让线程轮流跑，没有让它们同时跑。开头的网关就是这样：32 个线程每人算一小段就换下一个，总计算量没变，用的还是一个核。

> [!NOTE] 不带 GIL 的 Python
> Python 3.13 起提供 free-threaded 构建（PEP 703），多个线程可以同时执行 Python 代码；3.14 起它是官方支持的构建（PEP 779），但默认安装的仍带 GIL。用之前注意三点：
>
> - macOS 和 Windows 的官方安装包可以勾选安装，命令是 `python3.14t`。
> - 单线程会慢一些，3.14 的发布说明给出的幅度约 5–10%。
> - 导入没有声明支持的 C 扩展时，GIL 会自动重新打开，只打一条警告。用 `sys._is_gil_enabled()` 确认。

## 三、线程：适合等待的任务

### 1. 什么任务适合线程

适合线程的任务有两个特点：大部分时间在等，并且手上只有同步接口。例如：

- 调用只提供同步接口的 SDK 或 HTTP 客户端；
- 访问数据库；
- 读写文件。

`huggingface_hub` 下载模型权重就是这样：一个模型分成多个文件，每个线程下载一个，时间几乎都花在等网络上。

```python title="snapshot_download 用 max_workers 并发下载分片"
from huggingface_hub import snapshot_download

# max_workers 是同时下载的文件数，默认 8
snapshot_download(repo_id="meta-llama/Llama-3.1-8B-Instruct", max_workers=16)
```

自己写时用标准库的线程池 `concurrent.futures.ThreadPoolExecutor`：先建好固定数量的线程，任务来了就分给空闲的线程，都在忙就排队。取结果有两种写法，下面两节各讲一种。

### 2. map：按提交顺序取结果

```python title="用 ThreadPoolExecutor.map 并发调用同步接口"
from concurrent.futures import ThreadPoolExecutor


def invoke_sync_model(request_id: str) -> str:
    ...                                       # 同步调用，等下游返回


def run_batch(request_ids: list[str]) -> list[str]:
    with ThreadPoolExecutor(max_workers=16) as executor:
        return list(executor.map(invoke_sync_model, request_ids))
```

`map` 把每个输入提交成一个任务，再按**提交的顺序**交出结果。第 2 个没完成时，第 3 个早已完成也要等着。

> [!WARNING] 输入很多时，任务会一次全部提交
> `map` 默认会马上把整个输入变成任务排进队列，不会等你取结果。输入有几百万条时，光排队的任务就能占满内存。Python 3.14 起可以用 `buffersize` 参数限制提前提交的数量，之前的版本要自己分批。

### 3. submit 与 Future：先完成先处理

`submit()` 提交一个任务，立刻返回一个 `Future`：它代表「一个还没算完的结果」，可以拿它问任务完成没有、取结果或取异常。配上 `as_completed()`，谁先完成就先处理谁：

```python title="submit 返回 Future，用 as_completed 先完成先处理"
from concurrent.futures import ThreadPoolExecutor, as_completed

with ThreadPoolExecutor(max_workers=16) as executor:
    futures = {executor.submit(invoke_sync_model, rid): rid for rid in request_ids}

    for future in as_completed(futures):      # 谁先完成先处理谁
        rid = futures[future]
        try:
            result = future.result()          # 任务里抛的异常在这里重新抛出
        except Exception as exc:
            logger.warning("request %s failed: %s", rid, exc)
```

任务里的异常不会自己冒出来，它存在 `Future` 里，**不调用 `result()` 就看不到**。

> [!NOTE] 与 Java 对照：Future 几乎逐个对应
> `result(timeout)` 对应 `get(timeout, unit)`，`done()` 对应 `isDone()`，`cancel()` 对应 `cancel(false)`。Java 21 起更推荐用虚拟线程处理大量等待任务，Python 没有对应物，几千个连接要用 asyncio。

### 4. 超时、取消、停止各能做到什么

先看结论：**一个已经开始跑的线程，没有通用的办法从外面让它停下来。** 下面三节说明超时、取消和停止各管到哪一步。

#### 4.1 超时只让等待的人先走

```python title="future.result 超时后，worker 里的任务照常跑"
with ThreadPoolExecutor(max_workers=1) as ex:
    f1 = ex.submit(time.sleep, 0.3)           # 立刻开始跑
    f2 = ex.submit(time.sleep, 0.3)           # 排队等 f1
    try:
        f1.result(timeout=0.05)
    except TimeoutError:                      # 3.10 要写 futures.TimeoutError
        print("任务还在跑：", f1.running())
    print("取消正在跑的：", f1.cancel(), "取消排队的：", f2.cancel())
```

```text title="超时与取消实验的输出"
任务还在跑： True
取消正在跑的： False 取消排队的： True
```

![线程池里的超时与取消](/img/in-post/python-concurrency-threads-and-processes-timeout-cancel.svg)

50 ms 时调用方收到 `TimeoutError`，f1 却一直跑到 300 ms。`with` 块退出时要等所有正在跑的任务，所以调用方离开这段代码的时间仍然是 300 ms 左右。

#### 4.2 取消只对还在排队的任务有效

上面的 f2 还没轮到，`cancel()` 返回 `True`，它再也不会执行；f1 已经在跑，`cancel()` 返回 `False`，什么也没发生。关闭线程池时，`shutdown(cancel_futures=True)` 也是同一条规则：取消所有排队的，等完正在跑的。

#### 4.3 要能停，任务自己得配合

办法是给任务一个停止标志，并且每次等待都设时限，好让它有机会去看标志：

```python title="停止标志加限时等待"
stop = threading.Event()


def worker() -> None:
    while not stop.is_set():
        try:
            item = work.get(timeout=0.5)      # 不能一直等，否则看不到 stop
        except queue.Empty:
            continue
        process(item)


stop.set()                                    # 请求停止
t.join(timeout=5.0)                           # 等它退出，最多等 5 秒
```

因此，线程里的每个网络调用都要设自己的超时。否则下游一旦卡死，这个线程就一直被占着，线程池里可用的线程越来越少。

> [!NOTE] daemon 线程不是停止的办法
> `daemon=True` 的意思是「解释器退出时不等它」。退出时它可能停在任意一行，清理代码不保证执行，只适合可以直接丢弃的后台工作。

> [!NOTE] 与 Java 对照：没有 interrupt
> Java 的 `future.cancel(true)` 会中断线程，阻塞在 `sleep`、`take` 里的任务会收到 `InterruptedException`。Python 线程没有这个信号，只能通过它正在等的那个对象唤醒它，例如往队列里放一个「结束」标记。

### 5. 线程数设多少

`ThreadPoolExecutor` 默认是 `min(32, CPU 核数 + 4)`。等待型任务可以按下面的方法估：

- 每个任务 200 ms，目标是每秒完成 100 个，那么同时在跑的大约是 100 × 0.2 = 20 个，线程数取 20 多一点。
- 再看下游能不能接受这么多并发连接，取两者中较小的。

线程数开到几千时，每个线程的栈内存和操作系统的调度开销都不能忽略，这时应该换 asyncio。

## 四、线程之间怎么配合

### 1. 有界队列与背压

线程之间传数据，最常用的是标准库的 `queue.Queue`：一边 `put` 放进去，一边 `get` 取出来，加锁和等待都由它处理。放的一方叫生产者，取的一方叫消费者。

生产者比消费者快时，队列会越来越长。`queue.Queue(maxsize=N)` 给队列一个上限，满了以后 `put()` 就停下来等，生产者被迫慢下来。**下游变慢，上游跟着变慢，这就是背压（backpressure）。**

![有界队列让生产者慢下来（示意）](/img/in-post/python-concurrency-threads-and-processes-bounded-queue.svg)

```python title="有界队列加结束标记"
import queue
import threading

work: queue.Queue[dict | None] = queue.Queue(maxsize=1000)
STOP = None                                   # 结束标记：消费者拿到它就退出


def producer(requests: list[dict]) -> None:
    for request in requests:
        work.put(request)                     # ① 满了就在这里等
    for _ in range(WORKER_COUNT):
        work.put(STOP)                        # ② 每个消费者一个结束标记


def consumer() -> None:
    while (request := work.get()) is not STOP:
        process(request)


workers = [threading.Thread(target=consumer) for _ in range(WORKER_COUNT)]
for w in workers:
    w.start()
producer(incoming)
for w in workers:
    w.join()                                  # ③ 全部处理完才继续
```

队列满了，除了等，还可以立刻拒绝（`put_nowait()`，满了抛 `queue.Full`）或只等一会儿（`put(x, timeout=t)`）。在线服务通常要立刻拒绝，怎么选见[《（下）》的「过载时怎么稳住」一章](/python-concurrency-combining-models-into-an-inference-service.html#六过载时怎么稳住有界队列与信号量)。

> [!WARNING] 不写 maxsize 就是无界
> `queue.Queue()` 默认没有上限，`multiprocessing.Queue()` 和 `asyncio.Queue()` 也一样。消费跟不上时内存会一直涨，直到进程被杀掉。Java 的 `Executors.newFixedThreadPool()` 内部也是无界队列，是同一类事故。

### 2. Lock：计数为什么会丢

GIL 只保证单步操作不被打断，一行 Python 代码往往有好几步。下面两个线程各加 100 万次，结果本该是 2000000：

```python title="两个线程各加 100 万次"
import threading

counter = 0


def add_one(x: int) -> int:
    return x + 1


def work() -> None:
    global counter
    for _ in range(1_000_000):
        counter = add_one(counter)            # 读出来、调用函数加 1、写回去


threads = [threading.Thread(target=work) for _ in range(2)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(counter)                                # 某次运行得到 1432359，每次不同
```

函数调用是一个检查点（第二章第 4 节），GIL 可能刚好在「读」和「写」之间交接：

| 时刻 | 线程 T1 | 线程 T2 | `counter` |
|---:|---|---|---:|
| 0 | | | 5 |
| 1 | 读到 5 | | 5 |
| 2 | | 读到 5 | 5 |
| 3 | | 写回 6 | 6 |
| 4 | 写回 6 | | 6 |

Table: 两个线程各加一次，结果只多了 1

两次加法只剩一次。用 `threading.Lock` 把这三步包起来，别的线程就插不进来：

```python title="用 Lock 保护读、改、写"
lock = threading.Lock()

with lock:                                    # 离开 with 时自动放锁，抛异常也会放
    counter = add_one(counter)
```

> [!NOTE] 换成 += 1 看不到丢数，也不能依赖它
> CPython 3.12 执行这一行时，中间恰好没有检查点，实测一次也不丢。这只是当前版本的实现细节，语言没有保证；换成 free-threaded 构建就会丢。只要多个线程会改同一个变量，就加锁。

**锁里只放必须一起完成的几步，不要放慢操作。** 下面是给推理服务换模型的例子。如果把 `load_model()` 和 `infer()` 都放进锁里，加载期间所有请求都要等，平时的推理也只能一个接一个。正确的做法是先在锁外准备好，再一次换掉：

```python title="换模型：在锁外加载，只替换引用"
class ModelManager:
    def __init__(self, path: str) -> None:
        self._reload_lock = threading.Lock()  # 只防两个 reload 同时进行
        self._model = load_model(path)

    def reload(self, path: str) -> None:
        with self._reload_lock:
            new_model = load_model(path)      # ① 慢操作，这时旧模型照常服务
            self._model = new_model           # ② 一次赋值，换成新的

    def predict(self, inputs: dict) -> dict:
        model = self._model                   # ③ 开头取一次，之后一直用这一个
        return model.infer(inputs)
```

- ② 只是让一个名字指向新对象，别的线程看到的要么是旧模型，要么是新模型，不会是一半。
- ③ 保证一个请求从头到尾用同一个模型。旧模型等最后一个还在用它的请求结束后才会释放，所以切换期间要准备两份模型的内存。
- 这里假设 `infer` 本身可以被多个线程同时调用；不行的话，要给推理单独安排一个线程。

> [!WARNING] Lock 不可重入
> 同一个线程拿着 `threading.Lock` 再去拿一次，会永远等下去。Java 的 `synchronized` 和 `ReentrantLock` 都允许这样做，迁移过来时容易踩到。需要重入时用 `threading.RLock`，更好的做法是把锁里的逻辑抽成一个不加锁的私有方法。

### 3. Semaphore、Event、Condition 何时用

| 原语 | 什么时候用 | 例子 |
| :--- | :--- | :--- |
| `Lock` | 同一时刻只能有一个 | 更新计数 |
| `Semaphore(n)` | 同一时刻最多 n 个 | 同时打开的数据库连接不超过 10 个 |
| `Event` | 等一个开关打开 | 模型加载完之前，请求都等着 |
| `Condition` | 等某个条件成立，条件会反复变 | 自己实现有界队列时，等「有空位」或「有数据」 |

Table: 线程同步原语各自的用途

```python title="Event：模型加载完才放行"
model_ready = threading.Event()


def serve(request: dict) -> dict:
    model_ready.wait()                        # 还没就绪就等，就绪后立即返回
    return predict(request)


def load(path: str) -> None:
    load_model(path)
    model_ready.set()                         # 放行所有在等的线程，后来的也不用等
```

业务代码里先考虑 `queue.Queue`，它内部已经用 `Condition` 处理好了等待和通知；只有它满足不了时才直接用 `Condition`。

> [!NOTE] 与 Java 对照：缺两样东西
> 标准库没有读写锁（`ReentrantReadWriteLock`），也没有原子整数（`AtomicInteger`），计数用 `Lock` 保护。其余几种都有同名或近似的类。

### 4. threading.local：每个线程一份

日志里要带上请求 ID，又不想给每个函数都加一个参数，可以放进 `threading.local()`。它的每个属性在每个线程里各有一份，互相看不到：

```python title="threading.local 存每个线程的 request_id"
_ctx = threading.local()


def handle(request: dict) -> None:
    _ctx.request_id = request["id"]           # 每次入口都重新赋值
    ...
    logger.info("done", extra={"request_id": _ctx.request_id})
```

它成立的前提是**一个请求从头到尾在同一个线程里处理**。有两种情况会出错：

- 线程池会反复使用同一个线程。入口忘了赋值，读到的就是上一个请求的 ID。
- asyncio 让许多请求共用一个线程，后一个请求会覆盖前一个的值。那时要用 `ContextVar`，见[《（中）》的「ContextVar：每个请求一份」一节](/python-concurrency-asyncio.html#1-contextvar每个请求一份)。

## 五、进程：启动与数据

测量确认时间花在纯 Python 计算上，线程就帮不上忙了。每个进程有自己的解释器和自己的 GIL，几个进程可以在几个核上同时算。

代价来自**隔离**：进程之间不共享内存，第四章的「共享一个对象、加把锁」在这里不成立，数据要专门搬过去。

> [!NOTE] 先确认真的是纯 Python 计算
> 不要只看「分词」「图像解码」这样的名字。Hugging Face 的 fast tokenizer 是 Rust 写的，图像解码常在 C 库里完成，它们计算时可能已经放掉 GIL，用线程就够了。

### 1. 进程池

```python title="ProcessPoolExecutor 做纯 Python 预处理"
from concurrent.futures import ProcessPoolExecutor


def preprocess(item: bytes) -> list[int]:
    return [value * value for value in item]


def preprocess_batch(items: list[bytes]) -> list[list[int]]:
    with ProcessPoolExecutor(max_workers=8) as executor:
        return list(executor.map(preprocess, items))


if __name__ == "__main__":                    # 必须写，原因见下一节
    print(preprocess_batch([b"\x01\x02", b"\x03"]))   # [[1, 4], [9]]
```

接口和线程池一样：`submit()`、`map()`、`as_completed()`，返回的也是同一种 `Future`。

**加载模型这类昂贵的准备，用 `initializer` 在每个 worker 里只做一次**，不要放进每个任务：

```python title="用 initializer 在每个 worker 里只准备一次"
_vocab = None


def _init_worker(path: str) -> None:
    global _vocab
    _vocab = load_vocab(path)                 # 每个 worker 进程启动时执行一次


def _run(text: str) -> list[int]:
    return [_vocab[w] for w in text.split()]


with ProcessPoolExecutor(8, initializer=_init_worker, initargs=(path,)) as ex:
    results = list(ex.map(_run, texts))
```

8 个 worker 就有 8 份 `_vocab`。如果这里加载的是 5 GB 的模型，就是 40 GB。开头的网关把整个服务复制成多个进程，正是这样把显存占满的。

> [!WARNING] 容器里要显式写 max_workers
> 默认值按 CPU 核数算（3.13 起用 `os.process_cpu_count()`，会考虑 CPU 亲和性），但不看容器的 CPU 配额。宿主机 64 核、容器限 4 核时，它仍可能开 64 个进程。3.13 起也可以用环境变量 `PYTHON_CPU_COUNT` 指定。

### 2. fork、spawn、forkserver

子进程怎么创建出来，有三种方式：

| 方式 | 怎么做 | 快慢 | 注意什么 | 哪里是默认 |
| :--- | :--- | :--- | :--- | :--- |
| `fork` | 复制父进程，从 `fork()` 处继续 | 快 | 父进程有多个线程时可能卡死（下一节） | Linux，3.13 及以前 |
| `spawn` | 启动全新的解释器，重新导入主模块 | 慢 | 主模块顶层代码会再执行一遍 | macOS、Windows |
| `forkserver` | 先启动一个干净的单线程进程，以后都从它 `fork` | 首次慢，之后快 | 同 `spawn` | Linux，3.14 起 |

Table: 创建子进程的三种方式

**`if __name__ == "__main__":` 为什么必须写**：`spawn` 和 `forkserver` 的子进程要重新导入你的脚本才能找到目标函数。没有这层保护，导入时又会执行到创建进程池的那一行。Python 会检测到并报错：子进程抛 `RuntimeError: An attempt has been made to start a new process before the current process has finished its bootstrapping phase`，主进程收到 `BrokenProcessPool`。子进程里的 `__name__` 不是 `"__main__"`，这层判断正好把它挡住，参见[《模块与导入系统》](/python-modules-and-the-import-system.html#六syspath-的构成以及-python-scriptpy-与-python--m-的差别)。

想让代码在各平台表现一致，就明确指定一种：

```python title="显式用 spawn 创建进程池"
import multiprocessing as mp

ctx = mp.get_context("spawn")
with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as executor:
    ...
```

### 3. fork 为什么会卡死

`fork()` 复制了父进程的全部内存，却**只复制调用它的那一个线程**。如果别的线程当时正拿着一把锁，这把锁在子进程里就永远没有人来放：

![fork 只复制调用它的线程，锁的状态却原样复制](/img/in-post/python-concurrency-threads-and-processes-fork-lock.svg)

日志库、内存分配器和很多 C 库内部都有锁，用户代码看不见它们，所以这种卡死是偶发的，很难复现。Python 3.14 把 Linux 的默认方式从 `fork` 换成 `forkserver`，就是为了避开它：`forkserver` 只有一个线程，被复制时不会有别的线程拿着锁。

> [!NOTE] 「Cannot re-initialize CUDA in forked subprocess」是另一回事
> 这是 PyTorch 主动报的错：父进程已经初始化过 CUDA，`fork` 出来的子进程不能再用。改成 `spawn` 或 `forkserver`，或者让父进程不要先碰 CUDA。

### 4. 数据怎么过去：序列化与共享内存

#### 4.1 submit 一次，数据要走几步

`submit(fn, arg)` 不能直接把对象交给另一个进程。参数先用 `pickle` 变成一串字节，经过管道送过去，worker 再把字节还原成对象；返回值沿原路回来。小对象几乎没有感觉，大数组就不一样了：

![1 GB 数组交给另一个进程的两条路径](/img/in-post/python-concurrency-threads-and-processes-pickle-vs-shm.svg)

搬数据花的时间可能比计算还长，进程池反而更慢。所以：

- 模型、词表在 worker 里用 `initializer` 加载，不要当参数传；
- 小任务合并成一批再提交，`map` 可以用 `chunksize` 参数；
- 大数组用共享内存。

目标函数和参数都要能被 `pickle`，所以目标函数必须定义在模块顶层，不能是 `lambda`。

#### 4.2 共享内存：只传名字和形状

`multiprocessing.shared_memory` 向操作系统申请一块有名字的内存，几个进程可以按名字映射到同一块：

```python title="主进程写入共享内存，worker 按名字读"
from multiprocessing import shared_memory
import numpy as np


def worker(name: str, shape: tuple, dtype: str) -> float:
    shm = shared_memory.SharedMemory(name=name)            # ② 按名字连上，不复制
    arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
    result = float(arr.sum())
    del arr                                                # ③ 先丢掉数组，再关闭
    shm.close()
    return result


shm = shared_memory.SharedMemory(create=True, size=data.nbytes)
shared = np.ndarray(data.shape, dtype=data.dtype, buffer=shm.buf)
shared[:] = data                                           # ① 只在这里拷贝一次
future = executor.submit(worker, shm.name, data.shape, data.dtype.str)
print(future.result())
del shared
shm.close()
shm.unlink()                                               # ④ 创建者负责删除
```

- ③ `close()` 之后这块内存就不再属于本进程，再去读 `arr`，进程会直接段错误退出，不会抛 Python 异常。所以先 `del`，保证后面没有人再用它。
- ④ 每个进程用完都要 `close()`，最后由创建者 `unlink()` 一次。漏掉它，这块内存会留在 `/dev/shm` 里。

> [!NOTE] 3.14 起多了一种选择：一个进程里开多个解释器
> `concurrent.futures.InterpreterPoolExecutor` 在一个进程里开多个解释器，每个有自己的 GIL，纯 Python 计算也能用上多核。对象仍然不能直接共享，参数还是要序列化；另外，用到的 C 扩展必须支持多解释器。

## 六、进程的协作与边界

### 1. DataLoader 怎样限量派任务

PyTorch 的 `DataLoader` 是多进程加共享内存最常见的用法。训练时 GPU 在算这一批，几个子进程同时准备后面的批次：

```python title="DataLoader 用子进程预取数据"
from torch.utils.data import DataLoader

loader = DataLoader(
    dataset,
    batch_size=32,
    num_workers=2,            # 2 个子进程读数据、做预处理
    prefetch_factor=2,        # 每个 worker 平均提前准备 2 批
    persistent_workers=True,  # 每个 epoch 之间不重建进程
)
```

准备得太快会占满内存，所以必须限量。它限量的位置在主进程：**先派出 `prefetch_factor × num_workers` 个任务，训练循环取走一批，才补派一个。**

![DataLoader 由主进程限量派任务](/img/in-post/python-concurrency-threads-and-processes-dataloader.svg)

worker 做完手上的任务、又没有新任务号时，就停在 `index_queue.get()` 上等。结果队列本身没有上限，但派出去的一共只有 4 个，它最多也就存 4 批（PyTorch v2.14.0 `torch/utils/data/dataloader.py` 的 `_try_put_index`）。

这也是背压，只是换了一种做法：有界队列是放不进去才停，这里是一开始就不多派。

> [!NOTE] 容器里报 Bus error
> worker 准备好的张量经共享内存交给主进程，而 Docker 容器的 `/dev/shm` 默认只有 64 MB，不够时报 `DataLoader worker (pid X) is killed by signal: Bus error`。启动容器时加 `--shm-size=8g`，或者调小 `num_workers`。

> [!NOTE] 自己用 multiprocessing.Queue 时
> 它的 `put`、`get`、`maxsize` 用法与 `queue.Queue` 相同，但没有 `join()` 和 `task_done()`，需要时用 `JoinableQueue`。大多数场景用进程池就够了；如果发现几个进程要一起改同一份状态，先想想能不能改成每个进程一份、最后汇总。

### 2. 怎么停掉一个进程

`Future.cancel()` 在进程池里也只对没开始的任务有效，而且更容易失败：进程池会提前把几个任务放进 worker 的输入队列，进了那个队列就取消不了。

比线程多出来的一个办法是**直接终止进程**：

| 做法 | 能停下纯计算吗 | 清理代码会执行吗 |
| :--- | :--- | :--- |
| 任务自己轮询停止标志（`mp.Event`） | 能，要看任务多久看一次 | 会 |
| `Process.terminate()`，Linux 上发 SIGTERM | 能 | 不保证 |
| `Process.kill()`，发 SIGKILL | 能，立刻 | 不会 |

Table: 停掉一个进程的三种做法

强行终止时，如果它正往队列里写，或拿着跨进程的锁，队列会损坏，锁也不会放开。3.14 起进程池有 `terminate_workers()` 和 `kill_workers()`，会终止池里的全部 worker，之后这个池就不能再用。

### 3. worker 崩溃了会怎样

worker 因为内存超限被系统杀掉，或者在 C 扩展里段错误，会让**整个进程池报废**。下面第一个任务让 worker 直接退出，第二个任务只是普通函数：

```python title="一个 worker 崩溃，整个进程池不能再用"
with ProcessPoolExecutor(max_workers=1) as pool:
    futures = [pool.submit(crash), pool.submit(read_context)]   # crash 里调 os._exit(1)
    for f in futures:
        try:
            f.result()
        except BrokenProcessPool as e:
            print(type(e).__name__, e)
```

```text title="两个任务都失败（每条报错折成两行）"
BrokenProcessPool A process in the process pool was terminated abruptly
                  while the future was running or pending.
BrokenProcessPool A process in the process pool was terminated abruptly
                  while the future was running or pending.
```

没有问题的第二个任务也失败了，之后再 `submit()` 同样会抛 `BrokenProcessPool`。生产代码要在外层捕获它，重建进程池，再重新提交没完成的任务。重新提交意味着同一个任务可能执行两次，所以任务要能重复执行而不出错。

普通的 Python 异常不会这样，它像线程池一样存进那一个 `Future`。

### 4. 上下文不会跟过去

`threading.local` 和 `ContextVar` 里的值都在本进程的内存里，不会随任务一起送过去：

```python title="spawn 出来的 worker 读不到主进程设的值"
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextvars import ContextVar

request_id = ContextVar("request_id", default="-")


def read_context() -> str:
    return request_id.get()


if __name__ == "__main__":
    request_id.set("req-42")
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as pool:
        print("worker 里：", pool.submit(read_context).result(), "主进程里：", request_id.get())
# worker 里： - 主进程里： req-42
```

所以请求 ID、租户 ID 要当作**参数**传给任务。用 `fork` 时子进程可能碰巧读到创建那一刻的旧值，更容易误导排查。

## 七、本文小结

回到开头的两个问题：

- **32 个线程为什么还是一个一个算**：文本清洗和 JSON 拼装是纯 Python 代码，执行时必须拿着 GIL。GIL 每 5 ms 交接一次，只让线程轮流跑，用的还是一个核。
- **换成进程的代价**：每个进程一份内存，模型会被加载多份；参数和结果都要序列化；一个 worker 崩溃整个池报废；请求上下文要当参数传。

这个网关只需要把预处理那一段交给进程池，模型仍然只在推理进程里加载一份，不必把整个服务复制成多个进程。

| | 线程 | 进程 |
| :--- | :--- | :--- |
| 适合 | 等待：网络、磁盘、同步 SDK | 纯 Python 计算 |
| 多核 | 只有释放 GIL 的 C 扩展能用上 | 能 |
| 交接数据 | 直接共享对象，要加锁 | 序列化，或共享内存 |
| 停止 | 任务自己配合 | 任务配合，或直接终止 |
| 崩溃 | 段错误会带走整个进程 | 整个进程池报废，主进程还在 |

Table: 线程与进程的对比

**落地顺序**：

1. 先确认时间花在等待上，还是花在纯 Python 计算上。
2. 等待用线程池，每个调用都设超时。
3. 计算用进程池，写好 `__main__` 保护，明确 `max_workers` 和启动方式。
4. 所有队列都写 `maxsize`。
5. 大数据用共享内存，模型用 `initializer` 加载。

**留给下一篇的问题**：线程解决了等待，但每个在等的请求都占着一个线程。网关要同时照看几千个请求时，就得开几千个线程。[《并发、异步与任务协作（中）——asyncio》](/python-concurrency-asyncio.html)换一种做法：让一个线程照看所有在等的请求。

配套代码：线程池与进程池的取消、超时、关闭、上下文和 `BrokenProcessPool` 验证脚本在 [ai-learning-labs/python-for-ai-infra/03-concurrency](https://github.com/arganzheng/ai-learning-labs/tree/main/python-for-ai-infra/03-concurrency)。

## 八、自测

1. 32 个线程分别做「等网络响应」和「纯 Python 循环求和」，哪个能变快？为什么？

   <details markdown="1"><summary>答案</summary>

   等网络能变快：等待时 GIL 已释放，32 个线程可以同时等。纯 Python 求和不能：执行字节码必须拿着 GIL，定时交接只让线程轮流跑。

   </details>

2. 有 GIL，两个线程执行 `counter = add_one(counter)` 为什么还会丢数？

   <details markdown="1"><summary>答案</summary>

   它分成读、调用、写几步，GIL 可能在中间交接。两个线程都读到 5，都写回 6，两次加法只剩一次。要用 `threading.Lock` 把几步包起来。

   </details>

3. `future.result(timeout=2)` 抛出 `TimeoutError` 之后，线程池里的任务停了吗？

   <details markdown="1"><summary>答案</summary>

   没有。超时只让等待的人先走，任务照常跑完，`with` 块退出时还要等它。要能停，任务自己得检查停止标志，并给每次等待设时限。

   </details>

4. 队列 `maxsize=2`，生产一个 1 ms，消费一个 3 ms。长期看生产者多久能放进一个？不设 `maxsize`，12 ms 时积压几个？

   <details markdown="1"><summary>答案</summary>

   3 ms 一个，被消费速度拖住。不设上限时 12 ms 已放入 12 个、取走 4 个（1、4、7、10 ms 各取一个），积压 8 个，还会继续涨。

   </details>

5. 为什么父进程有多个线程时，`fork` 出来的子进程可能卡死？

   <details markdown="1"><summary>答案</summary>

   `fork` 复制全部内存，但只复制调用它的线程。别的线程正拿着的锁在子进程里仍是「占用中」，而持有它的线程不存在，没有人能放开。`spawn` 和 `forkserver` 可以避免。

   </details>

6. `num_workers=4`、`prefetch_factor=2` 的 DataLoader，主进程停下来不取数据，最多会准备几批？限量发生在哪里？

   <details markdown="1"><summary>答案</summary>

   4 × 2 = 8 批。限量在主进程：它最多派出 8 个未取走的任务，取走一批才补派一个。结果队列本身是无界的，worker 等在 `index_queue.get()` 上。

   </details>

[^q0]: 执行 Python 字节码必须拿着 GIL，同一时刻只有一个线程拿得到。两个线程都在算时，GIL 约每 5 ms 交接一次，只是轮流跑，总计算量不变，用的还是一个核。线程只对等待型任务和释放 GIL 的 C 扩展有效。详见[第二章](#二并发并行与-gil)。
[^q1]: 每个进程有自己的解释器和 GIL，纯 Python 计算能用上多核。代价有四项：内存各一份，模型会加载多份；参数和结果要序列化，大数组应改用共享内存；一个 worker 异常退出，整个进程池报废；`ContextVar` 等上下文不会跟过去，要当参数传。详见[第五章](#五进程启动与数据)、[第六章](#六进程的协作与边界)。
