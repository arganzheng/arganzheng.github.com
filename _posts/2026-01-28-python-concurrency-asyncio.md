---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（11）：并发、异步与任务协作（中）——asyncio"
subtitle: "Python Concurrency (II): asyncio"
date: 2026-01-28 12:00:00
tags: [Python]
catalog: true
updated: 2026-12-29
---

[《并发、异步与任务协作（上）——线程与进程》](/python-concurrency-threads-and-processes.html)解决了网关的第一个故障：预处理是纯 Python 计算，多开线程没有用，要交给进程池；等待则交给线程。但一个线程同一时间只能等一件事，每个在等的请求都要占一个线程。本篇是三篇里的第二步，讲怎么用一个线程等很多件事。

推理网关要同时照看几千个请求，每个请求的大部分时间都在等下游返回。用线程就要开几千个，光线程自己的内存和调度就吃不消。改成 `asyncio` 之后，一个线程就够了。可是某个协程里有人调了一次同步的 `requests.get`，等了 3 秒，这 3 秒里**所有请求都停住了**，连健康检查都没有响应。

> **一个线程怎么同时照看几千个请求：协程怎么暂停，又由谁来恢复？[^q0] 为什么一个同步调用会卡住所有请求？[^q1] 一组任务里有一个失败或超时，其他的怎么办？[^q2]**

## 一、总览

asyncio 的几个概念一环扣一环：协程能暂停，Task 让循环去跑它，Future 记着它在等什么，事件循环负责把等到结果的 Task 叫醒。本文按这个顺序讲，每一步只多一个新概念。弄清循环怎么转之后，再讲阻塞代码该放到哪里、一组任务怎么管、任务之间怎么传东西。

本文会用到上篇的三点：线程等待时会放掉 GIL；线程池用固定数量的线程跑任务；有界队列满了会让生产者停下来等。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从协程、Task、Future 到事件循环，再到不堵住循环、管好一组任务、任务之间的协作
flowchart TB
    subgraph M["循环怎么转（第二、三章）"]
        direction TB
        C2["<b>协程与 Task（第二章）</b><br/>• 协程是能暂停的函数<br/>• 一个接一个 await 是串行<br/>• Task：交给循环去跑"]
        C3["<b>Future 与事件循环（第三章）</b><br/>• Future：结果格子加等待名单<br/>• await 什么时候才让出<br/>• 循环一轮做什么"]
        C2 -->|"Task 等的到底是什么"| C3
    end
    subgraph U["用好它（第四至六章）"]
        direction TB
        C4["<b>阻塞代码放到哪里（第四章）</b><br/>• time.sleep 卡住所有请求<br/>• 同步 I/O 用 to_thread<br/>• CPU 计算用进程池"]
        C5["<b>一组任务（第五章）</b><br/>• TaskGroup<br/>• 超时与取消"]
        C6["<b>上下文、队列与锁（第六章）</b><br/>• ContextVar<br/>• asyncio.Queue<br/>• 什么时候不需要锁"]
        C4 -->|"任务多了要管起来"| C5
        C5 -->|"任务之间要传东西"| C6
    end
    C3 -->|"循环只有一个线程，不能堵住"| C4
    classDef m fill:#e3f2fd,stroke:#1565c0,color:#222
    classDef u fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2,C3 m
    class C4,C5,C6 u
```

**说明**：

- **协程与 Task**：调用协程函数时什么都不会执行，要 `await` 它，或者建成 Task（[第二章](#二协程与-task)）。
- **Future 与事件循环**：Task 等待时把自己登记到 Future 的名单上，结果到了由循环叫醒（[第三章](#三future-与事件循环)）。
- **阻塞代码放到哪里**：循环只有一个线程，同步 I/O 交给线程池，计算交给进程池（[第四章](#四阻塞代码放到哪里)）。
- **一组任务**：一个失败时取消其余的，超时靠取消实现，取消要能一路传上去（[第五章](#五一组任务taskgroup超时与取消)）。
- **上下文、队列与锁**：每个请求自己的变量、任务之间的队列，以及很多时候并不需要的锁（[第六章](#六上下文队列与锁)）。

### 1. 本文的章节安排

| 章 | 主题 | 小节 |
|---|---|---|
| 二 | 协程与 Task | 1 为什么需要第三种模型<br/>2 协程是能暂停的函数<br/>3 一个接一个 await 是串行<br/>4 Task：交给循环去跑 |
| 三 | Future 与事件循环 | 1 Future：结果格子加等待名单<br/>2 await 什么时候才真正让出<br/>3 事件循环一轮做什么 |
| 四 | 阻塞代码放到哪里 | 1 一个 time.sleep 卡住所有请求<br/>2 怎么发现循环被堵<br/>3 to_thread：同步 I/O<br/>4 进程池：CPU 计算 |
| 五 | 一组任务：TaskGroup、超时与取消 | 1 TaskGroup：一个失败，其余取消<br/>2 cancel 做了什么<br/>3 timeout 怎样借用取消<br/>4 清理后要重新抛出<br/>5 取消停不下线程和 GPU |
| 六 | 上下文、队列与锁 | 1 ContextVar：每个请求一份<br/>2 asyncio.Queue 与线程版的三点差别<br/>3 什么时候不需要锁<br/>4 Semaphore：限制并发 |
| 七 | 本文小结 | |
| 八 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、协程与 Task

本文以 **Python 3.12** 为准，输出都在 CPython 3.12 上得到。`TaskGroup`、`asyncio.timeout()` 需要 3.11 起。

### 1. 为什么需要第三种模型

网关里一个请求花 2 秒，其中绝大部分时间在等模型返回。同时有 3000 个请求时：

- **用线程**：3000 个线程，每个都要有自己的栈，操作系统还要在它们之间不停切换，而它们几乎都在等。
- **用 asyncio**：一个线程。某个请求开始等待时，这个线程就去处理别的请求；等到了结果再回来接着做。

一个等待中的任务只需要几 KB 内存，所以几千个连接不成问题。它省下的是等待时占用的线程，单个请求不会因此变快：网络延迟、GPU 排队和模型执行的时间都不变。

前提是这个线程能在「等待」处把手上的函数放下，以后再从原处接着跑。普通函数做不到，协程可以。

### 2. 协程是能暂停的函数

生成器在 `yield` 处暂停，局部变量和执行位置都留着，下次从原处继续（见[《装饰器、生成器与上下文管理器》](/python-decorators-generators-and-context-managers.html)）。协程用的是同一种能力，只是暂停的位置写成 `await`。

用 `async def` 定义的函数叫协程函数。**调用它只得到一个协程对象，函数体一行都没有执行**：

```python title="调用协程函数，只得到协程对象"
import asyncio


async def fetch_user() -> str:
    print("开始")
    await asyncio.sleep(0.2)                  # 在这里暂停 0.2 秒，线程可以去做别的
    return "user"


coro = fetch_user()                           # 没有打印「开始」
```

要让它真正执行，有两种办法：在另一个协程里 `await` 它，或者把它建成 Task（第 4 节）。最外层用 `asyncio.run(main())` 启动，它会建一个事件循环，跑完 `main()` 再关掉。

> [!WARNING] 忘了写 await，代码不会执行
> 写成 `fetch_user()` 而漏掉 `await`，函数体不会执行，也不会报错，只在运行时打一条 `RuntimeWarning: coroutine 'fetch_user' was never awaited`。mypy 和 pyright 可以查出大部分这类问题。

> [!NOTE] 与 Java、JavaScript 对照：创建时不会开始
> Java 的 `CompletableFuture.supplyAsync()` 和 JavaScript 的 `async` 函数都是一调用就开始执行；Python 的协程对象要等到被 `await` 或建成 Task。

### 3. 一个接一个 await 是串行

```python title="两个请求一个接一个：0.5 秒"
async def serial() -> None:
    user = await fetch_user()                 # 0.2 秒
    orders = await fetch_orders()             # 0.3 秒，上一个完成后才开始
```

`await fetch_user()` 的意思是「执行它，等它完成，再往下走」。第一个没完成，第二个根本还没有开始。用了 `async` 不等于有了并发。

### 4. Task：交给循环去跑

要让两个请求同时等，就把协程建成 **Task**。Task 是交给事件循环的一份工作：建好之后，循环一有空就会去执行它，不需要谁来 `await` 才开始。

```python title="先建两个 Task，再等：0.3 秒"
async def concurrent() -> None:
    task_user = asyncio.create_task(fetch_user())
    task_orders = asyncio.create_task(fetch_orders())
    user = await task_user                    # 这时两个都已经交给循环了
    orders = await task_orders
```

![两个请求串行 await 与先建 Task 的耗时](/img/in-post/python-concurrency-asyncio-serial-vs-tasks.svg)

两个请求的等待时间重叠，总耗时等于较慢的那一个。3.12 上实测，串行 0.5 秒，并发 0.3 秒。

数量多时用 `asyncio.gather`，它把每个协程建成 Task，全部完成后按传入的顺序返回结果：

```python title="并发抓取一组 URL"
import httpx


async def fetch(client: httpx.AsyncClient, url: str) -> str:
    response = await client.get(url)
    response.raise_for_status()
    return response.text


async def fetch_all(urls: list[str]) -> list[str]:
    async with httpx.AsyncClient(timeout=10.0) as client:
        coros = [fetch(client, url) for url in urls]    # 这里还只是协程对象
        return await asyncio.gather(*coros)             # 在这里建成 Task
```

> [!WARNING] 自己保存 Task 的引用
> 事件循环只弱引用 Task。`asyncio.create_task(job())` 的返回值如果没人保存，任务可能在中途被垃圾回收。后台任务要放进一个集合，完成后再移除：
>
> ```python
> background: set[asyncio.Task] = set()
>
> task = asyncio.create_task(job())
> background.add(task)
> task.add_done_callback(background.discard)
> ```

## 三、Future 与事件循环

上一章说「等到了结果再回来接着做」。结果记在哪里，又由谁把任务叫回来？答案是 Future 和事件循环。

### 1. Future：结果格子加等待名单

`asyncio.Future` 是一个很小的对象，里面主要有三样东西：

- **状态**：还没完成、已完成、已取消；
- **结果**：完成时写入的值或异常；
- **等待名单**：完成时要调用的一组回调。

Task A 执行 `await fut` 时，如果 `fut` 还没完成，A 就把「唤醒 A」登记到名单上，然后暂停：

![Future 是一个结果格子加一张等待名单](/img/in-post/python-concurrency-asyncio-future.svg)

**说明**：

- ② A 暂停后不在任何线程里跑，只是名单上的一条记录，所以几千个等待中的任务也不占线程。
- ③ 有人调用 `fut.set_result('ok')` 时，结果写进格子，「唤醒 A」被放进循环的就绪队列。它**不是立刻执行**，要等循环轮到它。

谁来调用 `set_result`？网络响应到达时，是循环里处理这个 socket 的代码；`asyncio.sleep` 到点时，是循环的定时器。**Task 自己也是一种 Future**：它跑完时把返回值写进自己的格子，所以 `await task` 用的是同一套办法。

业务代码很少直接创建 Future。需要「在一个地方等、由另一个地方给结果」时才会用到，例如攒批推理：每个请求等自己的 Future，推理完再逐个写入（见[《（下）》的「异步批处理」一章](/python-concurrency-combining-models-into-an-inference-service.html#三异步批处理用-queue-和-future-攒批)）。

> [!NOTE] 有两种 Future，不能混用
> 线程池返回的是 `concurrent.futures.Future`，用 `result()` 阻塞线程来等；这里的 `asyncio.Future` 用 `await` 来等，也**不是线程安全的**。别的线程要给它写结果，必须经过循环：
>
> ```python
> def finish() -> None:
>     if not future.done():                   # 调用方可能已经超时离开
>         future.set_result(value)
>
> loop.call_soon_threadsafe(finish)           # 让循环线程去执行 finish
> ```

### 2. await 什么时候才真正让出

「看到 `await` 就切换到别的任务」是常见的误解。**只有等到一个还没完成的 Future，才会真正暂停。** 看下面的实验，`other` 是一个已经建好、等着运行的 Task：

```python title="await 协程对象不会让出，await sleep(0) 才会"
import asyncio


async def inner() -> int:                     # 里面没有任何等待
    return 1


async def other(log: list[str]) -> None:
    log.append("other 运行")


async def main() -> None:
    log: list[str] = []
    task = asyncio.create_task(other(log))
    await inner()
    log.append("await 协程对象之后")
    await asyncio.sleep(0)
    log.append("await sleep(0) 之后")
    print(log)


asyncio.run(main())
```

```text title="other 直到 sleep(0) 才得到机会"
['await 协程对象之后', 'other 运行', 'await sleep(0) 之后']
```

- `await inner()` 只是走进 `inner` 执行，像普通函数调用一样，没有经过事件循环。
- `await asyncio.sleep(0)` 的作用就是让出一次，循环这才去执行 `other`。

一个 Task 在各个状态之间这样转：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：请求 Task 在就绪队列与 I/O 等待之间的转换
flowchart TB
    Q["事件循环的就绪队列"] --> R["恢复请求 Task"]
    R --> A{"await 的结果就绪了吗？"}
    A -- "已就绪" --> C["继续执行当前协程"]
    A -- "未就绪" --> W["<b>挂起 Task</b><br/>登记 I/O 或定时器等待"]
    W --> O["事件循环运行其他就绪任务"]
    W --> K["内核通知 I/O 就绪<br/>或定时器到期"]
    K --> F["完成 Future，安排恢复回调"]
    F --> Q
    C -- "下一次等待" --> A
    C -- "返回或抛异常" --> D["Task 完成"]
    O -- "轮转调度" --> Q
```

由此得到写协程的一条规则：**一段代码里如果没有真正的等待，它就会一直占着这个线程**，不管外面套了几层 `async`。

### 3. 事件循环一轮做什么

事件循环就是一个不停重复的循环，每一轮做四件事（CPython 3.12 `Lib/asyncio/base_events.py` 的 `_run_once`）：

1. **问操作系统**：哪些 socket 有数据了（Linux 上用 `epoll`，macOS 上用 `kqueue`）。如果没有任务可跑，就在这里等，直到有数据或最近的定时器到点。
2. **收 I/O**：把有数据的 socket 对应的回调放进就绪队列。
3. **收定时器**：把到点的定时器放进就绪队列，`asyncio.sleep` 就属于这一类。
4. **逐个执行**：按顺序执行就绪队列里的回调。「恢复某个 Task」也是一个回调，它会一直执行到下一次真正的等待，或者执行完。

下面用第二章的 `fetch_all` 走一遍，两个 URL 对应两个 Task：

{% include anim.html name="python-concurrency-asyncio-run-once-steps" title="两个 fetch Task 在 _run_once 各轮里挂起与恢复的逐步演示（缩小为 2 个 URL）" %}

第 4 步是关键：**回调是一个接一个执行的，中间没有人能打断。** 其中一个执行了 3 秒，后面的回调、到点的定时器、已经收到的网络数据，都要等它 3 秒。

> [!NOTE] 与 Java 对照：就是 Netty 的 EventLoop
> 都是一个线程轮询 I/O，再逐个执行回调，「不要在 EventLoop 线程里做阻塞操作」这条规矩也完全相同。不同的是 Netty 默认有多个 EventLoop，一个被堵还有其他的；`asyncio.run()` 只有一个，堵住就全停。

> [!NOTE] uvloop
> `uvloop` 是用 C 库 libuv 实现的事件循环，比标准库的快。uvicorn 装了它就会自动使用，没装就用标准循环。

## 四、阻塞代码放到哪里

### 1. 一个 time.sleep 卡住所有请求

用一个每 0.1 秒打印一次的「心跳」代表其他请求，同时运行一个写错的协程：

```python title="一个协程里用 time.sleep，心跳跟着停"
import asyncio
import time


async def beat() -> None:                     # 代表其他请求
    loop = asyncio.get_running_loop()
    start = loop.time()
    for _ in range(3):
        await asyncio.sleep(0.1)
        print(f"心跳 {loop.time() - start:.1f}s")


async def bad() -> None:
    time.sleep(0.5)                           # 同步等待，占着线程不放


async def main() -> None:
    await asyncio.gather(beat(), bad())


asyncio.run(main())
```

```text title="第一次心跳本该在 0.1 秒"
心跳 0.6s
心跳 0.7s
心跳 0.8s
```

`time.sleep(0.5)` 期间线程一直停在 `bad` 里，没有回到事件循环。心跳的定时器 0.1 秒就到点了，但没有人去处理。换成 `await asyncio.sleep(0.5)`，心跳就回到 0.1、0.2、0.3 秒。

会这样堵住循环的有两类代码：

- **同步 I/O**：`requests.get`、同步的数据库驱动、`time.sleep`；
- **耗时的计算**：纯 Python 的预处理、同步等 GPU 结果。

> [!NOTE] 与 Java 虚拟线程对照：不会自动让出
> 在 Java 21 的虚拟线程里直接调用阻塞的 `HttpClient.send()` 是正确的写法，JDK 会让出底层线程。同样的写法放进 Python 协程就是事故：Python 不会把阻塞调用变成非阻塞的。所以 Python 的库常有同步和异步两套接口，用了 `async` 的函数，调用它的函数也得是 `async`。

### 2. 怎么发现循环被堵

**开发时打开调试模式**：`asyncio.run(main(), debug=True)`。执行超过 0.1 秒的回调会打出一条警告，写明是哪个协程：

```text title="调试模式的慢回调警告（折成三行，中间的创建位置略去）"
Executing <Task finished name='Task-2' coro=<bad() done, defined at dbg.py:2>
          result=None created at …>
          took 0.644 seconds
```

**线上常驻一个心跳协程**：睡 0.5 秒，醒来看实际过了多久，多出来的就是循环被堵的时间。

```python title="心跳协程测量循环延迟"
async def monitor_loop_lag(interval: float = 0.5) -> None:
    loop = asyncio.get_running_loop()
    while True:
        start = loop.time()
        await asyncio.sleep(interval)
        lag = loop.time() - start - interval
        if lag > 0.1:
            logger.warning("event loop lag: %.3fs", lag)
```

这个读数怎么解读、怎么和 CPU、GPU 的读数一起判断瓶颈，见[《（下）》的「定位瓶颈」一章](/python-concurrency-combining-models-into-an-inference-service.html#八定位瓶颈)。

> [!NOTE] 还有两个工具
> - Ruff 的 `ASYNC` 规则能在代码检查时找出协程里的 `time.sleep`、`requests.get` 这类调用。
> - Python 3.14 起，`python -m asyncio ps PID` 可以从进程外列出所有 Task 和它们在等什么。

### 3. to_thread：同步 I/O

最好的办法是换成异步库，例如用 `httpx.AsyncClient` 代替 `requests`。只有同步接口时，用 `asyncio.to_thread()` 把调用交给线程池，协程只等结果：

```python title="to_thread：把同步调用放进线程池"
async def good() -> None:
    await asyncio.to_thread(time.sleep, 0.5)  # 在另一个线程里等，循环照常转
```

把上面实验里的 `bad` 换成 `good`，心跳恢复为 0.1、0.2、0.3 秒。

`to_thread` 用的是循环默认的线程池，最多 `min(32, CPU 核数 + 4)` 个线程，超出的调用会排队，**而这个队列没有上限**。需要单独控制线程数时，自己建一个池，用 `run_in_executor`：

```python title="用自己的线程池"
sdk_pool = ThreadPoolExecutor(max_workers=8)


async def call_sdk(payload: dict) -> dict:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(sdk_pool, blocking_sdk_call, payload)
```

> [!NOTE] FastAPI 会自动分流
> `async def` 写的接口在事件循环上执行，普通 `def` 写的接口自动放进线程池。所以处理函数里如果都是阻塞调用，**把 `async def` 改成 `def` 反而更安全**。这个线程池默认最多同时跑 40 个。
>
> ```python
> @app.post("/predict")
> def predict_sync(req: Request):             # 普通 def：在线程池里执行
>     return model.predict(req.data)
> ```
>
> 只有框架直接调用的接口和依赖会这样分流。你在 `async def` 里自己调用的同步函数，仍然在循环上执行。

### 4. 进程池：CPU 计算

纯 Python 计算放进线程池，循环能喘口气，因为 GIL 会定时交接，但计算仍和循环抢同一个核。要真正分开，就交给进程池：

```python title="run_in_executor 把计算交给进程池"
from concurrent.futures import ProcessPoolExecutor


def expensive_preprocess(data: bytes) -> list[int]:
    return [x * x for x in data]


async def preprocess(data: bytes, pool: ProcessPoolExecutor) -> list[int]:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(pool, expensive_preprocess, data)
```

`run_in_executor` 在两种 Future 之间转换：池子返回的是 `concurrent.futures.Future`，它完成时通过 `call_soon_threadsafe` 把结果写进一个 `asyncio.Future`，等它的 Task 就被叫醒。

| 工作 | 放在哪里 | 怎么写 |
| :--- | :--- | :--- |
| 有异步库的 I/O | 事件循环 | 直接 `await` |
| 只有同步接口的 I/O | 线程池 | `asyncio.to_thread(fn, …)` |
| 纯 Python 计算 | 进程池 | `loop.run_in_executor(process_pool, fn, …)` |
| GPU 推理 | 专用的推理线程 | `loop.run_in_executor(infer_pool, fn, …)` |

Table: 各类工作该放到哪里

## 五、一组任务：TaskGroup、超时与取消

### 1. TaskGroup：一个失败，其余取消

处理一个请求常要同时做几件事，例如一边编码输入，一边读元数据，两件都完成才能推理。用 `TaskGroup` 把它们放在一起：

```python title="TaskGroup：离开 async with 时，所有子任务都已结束"
async def run_pipeline(request_id: str) -> str:
    async with asyncio.TaskGroup() as group:
        encode_task = group.create_task(encode(request_id))
        metadata_task = group.create_task(load_metadata(request_id))

    # 走到这里，两个都已成功
    return await infer(encode_task.result(), metadata_task.result())
```

它保证两件事：

1. **离开 `async with` 时，没有子任务还在跑**；
2. **有一个失败，就取消其余的**，等它们清理完，再把异常抛出来。

假设 `encode` 在 50 ms 时失败，`load_metadata` 本来要 200 ms，被取消后清理要 10 ms。和 `gather` 对比：

![一个子任务失败后 TaskGroup 与 gather 的差别](/img/in-post/python-concurrency-asyncio-taskgroup-vs-gather.svg)

`gather` 默认只把第一个异常抛出来，其余任务没人管，继续占着连接和内存。所以几个任务**缺一不可**时用 `TaskGroup`；**各算各的、允许部分失败**时用 `gather(..., return_exceptions=True)`，它会等全部结束，把结果和异常一起放进列表。

下面这段可以直接运行，元数据任务在被取消后先清理，然后调用方才收到异常：

```python title="encode 失败，元数据任务先清理，再报告异常"
import asyncio


async def encode() -> None:
    await asyncio.sleep(0)                    # 让 load_metadata 先开始
    raise ValueError("bad input")


async def load_metadata() -> None:
    try:
        await asyncio.Event().wait()          # 代表一直在等网络
    finally:
        print("metadata cleaned")


async def main() -> None:
    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(encode())
            group.create_task(load_metadata())
    except* ValueError as errors:             # 注意是 except*
        print("failures:", len(errors.exceptions))


asyncio.run(main())
# metadata cleaned
# failures: 1
```

{% include anim.html name="python-concurrency-asyncio-taskgroup-steps" title="TaskGroup 子任务失败后取消、清理、汇合的逐步演示" %}

可能有几个子任务同时失败，所以 `TaskGroup` 抛出的是**一组异常** `ExceptionGroup`，要用 `except*` 来接，普通的 `except ValueError` 接不住。被取消的任务不算失败，不在这一组里。用法见[《异常处理与失败传播》的「一组异常」一章](/python-exceptions-and-failure-propagation.html#七一组异常exceptiongroup-与-except)。

> [!NOTE] 与 Java 对照：StructuredTaskScope
> 思路相同：子任务不能活得比创建它的代码块更久，这叫结构化并发。Java 的 `StructuredTaskScope` 到 JDK 27 仍是预览特性（JEP 533），Python 的 `TaskGroup` 从 3.11 起就是正式接口。Java 要显式调用 `join()`，Python 离开 `async with` 时自动等待。

> [!NOTE] 3.12 的一个细节：cancelling() 不归零
> `TaskGroup` 会取消父 Task 来叫醒它，再把这次取消撤回。3.12 里如果失败发生在父 Task 已经开始等待之后，退出后父 Task 的 `cancelling()` 仍是 1；3.13 修正了这一点。只有自己检查这个计数的代码会受影响。

### 2. cancel 做了什么

`task.cancel()` 只是发出一个请求：**下次轮到这个 Task 执行时，在它暂停的那个 `await` 处抛出 `CancelledError`。** 由此可以推出：

- 任务有机会在 `finally` 里清理，清理完才真正结束。
- `cancel()` 返回时任务还没有停，要再 `await` 它一次才知道它结束了。
- 任务如果正在执行同步代码，就没有 `await` 可以抛，只能等它执行到下一个等待处。

```python title="取消之后要等它结束"
task.cancel()
await asyncio.gather(task, return_exceptions=True)    # 等清理代码跑完
```

### 3. timeout 怎样借用取消

`asyncio.timeout()` 就是定时发出的取消：

```python title="给推理调用设 2 秒超时"
async def infer_with_timeout(payload: dict) -> dict:
    try:
        async with asyncio.timeout(2.0):
            return await infer(payload)
    except TimeoutError:
        return {"error": "inference timeout"}
```

1. 进入时登记一个 2 秒的定时器。
2. 到点后，它对**当前 Task** 调用 `cancel()`，`infer` 正在等的地方抛出 `CancelledError`，沿调用链往外传，沿途的 `finally` 照常执行。
3. 传到 `async with` 的边界时，它认出这是自己发起的取消，换成 `TimeoutError`。

所以实际耗时是 2 秒加上清理的时间。另外，它只取消当前 Task 正在等的那条链；你用 `create_task` 另外启动、又没有在等的任务不受影响。

跨网络的每个调用都应该有超时，否则下游一旦不响应，这个 Task 就永远留在内存里。

### 4. 清理后要重新抛出

取消要能一路传到最外层，中间任何一层把它吞掉，外面就以为任务还在正常工作：

```python title="清理之后 raise"
async def worker() -> None:
    try:
        while True:
            await process(await queue.get())
    except asyncio.CancelledError:
        await cleanup()
        raise                                 # 少了这一行，取消到此为止
```

`CancelledError` 继承自 `BaseException` 而不是 `Exception`，所以常见的 `except Exception:` 不会误吞它。会吞掉它的是不带类型的 `except:` 和 `except BaseException:`。

如果某一步不能被打断，例如正在写检查点，用 `asyncio.shield(task)`：外层被取消时，里面的任务继续执行。这时要自己保存 `task` 的引用，并在退出前等它完成。

> [!NOTE] 与 Java 对照：InterruptedException 会被误吞
> 它是 `Exception` 的子类，宽泛的 `catch (Exception e)` 会把它吃掉，需要单独处理。

### 5. 取消停不下线程和 GPU

取消只对协程有效。`await asyncio.to_thread(fn)` 被取消时，协程这边立刻收到 `CancelledError`，但**线程里的 `fn` 会一直跑到结束**。实测：`fn` 要 0.3 秒，超时设 0.2 秒，调用方 0.2 秒收到 `TimeoutError`，`fn` 仍然跑完了全程。进程池和 GPU 也一样。

| 等待的是 | 协程被取消后，那边会停吗 | 要做什么 |
| :--- | :--- | :--- |
| 另一个协程 | 会，在它的 `await` 处 | 写好 `finally` |
| 线程池里已在跑的函数 | 不会 | 函数内部设 I/O 超时，或检查停止标志 |
| 进程池里已在跑的函数 | 不会 | 检查停止标志，或终止进程 |
| GPU 上已提交的计算 | 不会 | 通知推理引擎丢弃这个请求 |

Table: 取消协程后，外部工作是否跟着停下

推理服务里怎么处理这种情况，见[《（下）》的「超时为什么停不下 GPU」一节](/python-concurrency-combining-models-into-an-inference-service.html#2-超时为什么停不下-gpu)。

## 六、上下文、队列与锁

### 1. ContextVar：每个请求一份

日志里要带上请求 ID。线程模型用 `threading.local`，每个线程一份；asyncio 里几千个请求共用一个线程，这个办法就会串：

```python title="同一个线程里的 threading.local 与 ContextVar"
import asyncio
import threading
from contextvars import ContextVar

tl = threading.local()
cv: ContextVar[str] = ContextVar("rid", default="-")


async def handler(rid: str) -> None:
    tl.rid = rid
    cv.set(rid)
    await asyncio.sleep(0)                    # 让出，另一个请求开始执行
    print(f"task {rid}: local={tl.rid} ctxvar={cv.get()}")


async def main() -> None:
    await asyncio.gather(handler("A"), handler("B"))


asyncio.run(main())
```

```text title="A 从 threading.local 里读到了 B 的值"
task A: local=B ctxvar=A
task B: local=B ctxvar=B
```

![两个 Task 共用一个线程时两种变量的取值](/img/in-post/python-concurrency-asyncio-local-vs-contextvar.svg)

`ContextVar` 的值跟着 Task 走。**创建 Task 时，会把当前的所有值复制一份给它**：子任务能读到父任务设的值，自己再改也不影响父任务。

跨到别的执行单元时，它的表现不一样：

| 去向 | 能读到调用方的值吗 |
| :--- | :--- |
| `create_task`、`gather`、`TaskGroup` | 能 |
| `asyncio.to_thread` | 能，它会先复制一份 |
| `loop.run_in_executor`，线程池 | 不能；要自己用 `contextvars.copy_context().run` 包一层 |
| 进程池 | 不能，要当参数传 |

Table: ContextVar 的值能跟到哪里

它适合日志字段、链路追踪这类到处都要、又不想每层都传的数据。业务真正依赖的数据，还是写成函数参数。

> [!NOTE] 复制的是「名字指向谁」，不是对象本身
> 如果 `ContextVar` 里放的是一个字典，父任务和子任务指向的是同一个字典，改内容会互相影响。所以里面最好只放字符串、数字这类不可变的值。

> [!NOTE] 与 Java 对照：ScopedValue
> JDK 25 转正的 `ScopedValue` 最接近：也会传给结构化子任务，但值不可变，离开作用域自动失效。Python 的 `ContextVar` 可以随时 `set()`；要恢复旧值，保存 `token = cv.set(…)`，再在 `finally` 里 `cv.reset(token)`。

### 2. asyncio.Queue 与线程版的三点差别

任务之间传数据用 `asyncio.Queue`，用法和 `queue.Queue` 基本相同，满了同样会让生产者等：

```python title="有界队列加固定数量的消费者"
queue: asyncio.Queue[dict] = asyncio.Queue(maxsize=1000)


async def consumer() -> None:
    while True:
        request = await queue.get()
        try:
            await process(request)
        finally:
            queue.task_done()


async def main(requests: list[dict]) -> None:
    async with asyncio.TaskGroup() as group:
        workers = [group.create_task(consumer()) for _ in range(16)]
        for request in requests:
            await queue.put(request)          # 满了就在这里等
        await queue.join()                    # 等所有请求都处理完
        for w in workers:
            w.cancel()                        # 消费者是死循环，要取消
```

三点差别：

1. `put()` 和 `get()` 要 `await`，等待时让出的是协程，不占线程。
2. 没有 `timeout=` 参数，限时要用 `asyncio.timeout()` 包起来。
3. `put_nowait()`、`get_nowait()` 抛的是 `asyncio.QueueFull`、`asyncio.QueueEmpty`，和 `queue.Full`、`queue.Empty` 是不同的类。

它不是线程安全的，别的线程要往里放东西，得经过 `loop.call_soon_threadsafe`。默认同样没有上限，要写 `maxsize`。

### 3. 什么时候不需要锁

同一个循环上的任务，只会在真正等待时切换。所以**中间没有 `await` 的一段代码，不会被别的任务插进来**：

```python title="没有 await，不需要锁"
self.active += 1                              # 只有这个循环上的任务会改它
```

多个线程改同一个计数要加锁，这里不用。需要锁的是**中间隔着 `await`** 的情况。例如「没有缓存就去加载」：检查和写入之间有一次等待，两个任务都可能看到「没有」，于是加载两遍：

```python title="检查与写入之间有 await，要加锁"
class ModelCache:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._model: Model | None = None

    async def get(self) -> Model:
        async with self._lock:
            if self._model is None:                    # ① 检查
                self._model = await load_model()       # ② 等待期间，别的任务会执行
            return self._model
```

> [!WARNING] asyncio.Lock 不可重入，也没有可重入的版本
> 已经拿着锁的任务再去拿同一把锁，会永远等下去。`threading` 有 `RLock`，`asyncio` 没有。要把锁里的逻辑抽成一个不加锁的私有方法，由公开方法负责加锁。

`asyncio.Lock` 只管同一个循环上的任务，保护不了多个线程一起访问的数据。`Event`、`Condition` 与线程版用途相同，等待时写 `await event.wait()`。

### 4. Semaphore：限制并发

一次建几千个 Task 去请求下游，会把下游压垮。用 `Semaphore` 限制同时进行的个数：

```python title="同时最多 10 个请求"
semaphore = asyncio.Semaphore(10)


async def limited_fetch(client: httpx.AsyncClient, url: str) -> str:
    async with semaphore:                     # 已有 10 个在进行，就在这里等
        response = await client.get(url)
        return response.text
```

- **它限制的是同时进行的个数，不是每秒的次数。** 每次请求 50 ms 时，10 个名额一秒能完成 10 ÷ 0.05 = 200 次。要限制每秒次数，得另外做限速。
- **它没有「拿不到就立刻返回」的方法。** 需要时先查 `semaphore.locked()`，为真就直接拒绝；不要用 `wait_for(semaphore.acquire(), 0)`，3.12 上即使有空名额它也会超时。
- HTTP 客户端通常自带连接数上限，例如 `httpx.Limits(max_connections=100)`，能用就不必自己写。

它限制了同时执行的数量，却没有限制有多少任务在等。请求源源不断时，等待的任务照样会占满内存，这时要用有界队列。

## 七、本文小结

回到开头的三个问题：

- **一个线程怎么照看几千个请求**：协程等到未完成的 Future 时暂停，把「唤醒我」登记到 Future 的名单上；线程回到事件循环去执行别的任务。结果到了，循环再把它放回就绪队列。
- **为什么一个同步调用卡住所有请求**：循环只有一个线程，逐个执行回调。`requests.get` 占住它 3 秒，期间没有人处理到点的定时器和已到达的数据。
- **有一个失败或超时怎么办**：`TaskGroup` 取消其余的并等它们清理完；超时是定时发出的取消；取消只对协程有效，线程、进程和 GPU 要另外通知。

**落地顺序**：

1. 协程里只调用异步库；同步调用用 `to_thread`，计算交给进程池。
2. 开发时打开 `debug=True`，线上放一个心跳协程。
3. 相关的几个任务用 `TaskGroup`，每个网络调用都设超时。
4. 捕获 `CancelledError` 清理后一定要重新抛出。
5. 队列写 `maxsize`，大批请求用 `Semaphore` 或固定数量的消费者。

**留给下一篇的问题**：线程、进程和 asyncio 都有了，但网关还没有修好。哪一段用哪种、中间怎么连、请求多到处理不完时怎么办，见[《并发、异步与任务协作（下）——把三种模型组合成推理服务》](/python-concurrency-combining-models-into-an-inference-service.html)。

配套代码：`contextvars`、取消与超时的验证脚本在 [ai-learning-labs/python-for-ai-infra/03-concurrency](https://github.com/arganzheng/ai-learning-labs/tree/main/python-for-ai-infra/03-concurrency)。

## 八、自测

1. `a = await f(); b = await g()`，`f` 要 200 ms，`g` 要 300 ms。总共多久？怎样变成 300 ms？

   <details markdown="1"><summary>答案</summary>

   500 ms，`g` 在 `f` 完成后才开始。先用 `create_task` 把两个都建成 Task 再 `await`，或者用 `gather`、`TaskGroup`。

   </details>

2. 只写了 `fetch_user()`，没有 `await`，会发生什么？

   <details markdown="1"><summary>答案</summary>

   只创建了一个协程对象，函数体没有执行。对象被回收时打一条 `RuntimeWarning: coroutine 'fetch_user' was never awaited`，不会抛异常。

   </details>

3. 每个 `await` 都会让别的任务得到执行机会吗？

   <details markdown="1"><summary>答案</summary>

   不会。只有等到未完成的 Future 才会暂停。`await` 一个内部没有等待的协程，和普通函数调用一样；`await asyncio.sleep(0)` 会明确让出一次。

   </details>

4. 协程里调用了 `time.sleep(0.5)`，另一个每 0.1 秒一次的心跳第一次什么时候打印？

   <details markdown="1"><summary>答案</summary>

   大约 0.5–0.6 秒。定时器 0.1 秒到点，但线程停在 `time.sleep` 里，要等它返回、回到事件循环后才会处理。

   </details>

5. 两个子任务，一个在 50 ms 失败，另一个要 200 ms。`TaskGroup` 和 `gather` 各在什么时候抛出异常？另一个任务怎样了？

   <details markdown="1"><summary>答案</summary>

   `TaskGroup` 取消另一个，等它清理完再抛，约 50 ms 加清理时间，没有任务留下。`gather` 默认在 50 ms 就抛出，另一个任务继续在后台跑到 200 ms。

   </details>

6. `CancelledError` 为什么继承 `BaseException`？

   <details markdown="1"><summary>答案</summary>

   为了不被常见的 `except Exception:` 吞掉。取消必须一路传到外层，`TaskGroup` 和 `asyncio.timeout()` 都依赖这一点。

   </details>

7. 同一个循环上的两个任务都执行 `self.n += 1`，需要锁吗？「没有就 `await load()` 再写入」呢？

   <details markdown="1"><summary>答案</summary>

   前者不需要，中间没有 `await`，不会被另一个任务插进来。后者需要：检查和写入之间有等待，两个任务可能都看到「没有」，于是加载两次。

   </details>

[^q0]: 协程等到一个未完成的 Future 时暂停，并把「唤醒我」登记到这个 Future 的等待名单上，之后不占线程。网络数据到达或定时器到点时，事件循环完成这个 Future，把唤醒回调放进就绪队列，轮到时从原处继续执行。详见[第二章](#二协程与-task)、[第三章](#三future-与事件循环)。
[^q1]: 事件循环只有一个线程，一轮里逐个执行就绪的回调，中间不能打断。同步的 `requests.get` 占住线程 3 秒，这期间到点的定时器、已到达的网络数据都没人处理。改用异步客户端，或用 `asyncio.to_thread()` 放进线程池；计算放进进程池。详见[第四章](#四阻塞代码放到哪里)。
[^q2]: 用 `TaskGroup`：有一个失败就取消其余的，等它们清理完，再以 `ExceptionGroup` 抛出。`asyncio.timeout()` 到点时取消当前 Task，在边界处换成 `TimeoutError`。取消只对协程有效，已经在线程池、进程池或 GPU 上跑的工作要另外通知它停止。详见[第五章](#五一组任务taskgroup超时与取消)。
