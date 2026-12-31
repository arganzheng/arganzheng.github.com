---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（17）：测试与调试（下）——从现象走到一行代码"
subtitle: "Python Testing and Debugging (II): From a Symptom to a Line of Code"
date: 2026-01-31 12:00:00
tags: [Python]
catalog: true
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 CPython 3.14.11、CPython 3.12.16 发布于本文日期之后。

[《测试与调试（上）》](/python-testing-and-debugging-testing-the-real-code-path.html)让测试跑到了真实路径：假对象只放在网络那一层，重试队列没有上限的错误在上线前就能暴露。但测试总有漏掉的，漏掉的问题上线之后不会指出哪一行错了，只表现为一个**现象**。本篇接着讲后半段：从现象找到那一行，再把它补成测试。

一个训练任务的日志停在四十分钟前。进程没有退出，也没有报错，`nvidia-smi` 里 GPU 利用率还是满的：通信 kernel 在卡上空转，等一个不会来的对端。没有人知道它停在哪一行，最后只能 `kill -9` 重启。事后才发现，四个 rank 中有一个早就结束了，其余三个一直在等它。

如果当时能看一眼每个进程停在哪里，几分钟就能找到原因。重启却把现场一起清掉了。

> **进程还在，却没有任何报错，怎样找到它停在哪一行？[^q0] 出事之前没有做准备，现场还查得到吗？[^q1]**

## 一、总览

漏掉的问题上线后，常见的现象有三种：内存在涨、不动了、变慢了。本文从现象出发，走到出错的那一行，对应下图橙色的部分。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：两篇的全貌：本文讲上线之后的部分，找到原因后再回到测试
flowchart TB
    A["<b>写代码</b>"] --> B["<b>上篇：测试</b><br/>• 准备对象、替换外部依赖<br/>• 测超时与取消<br/>• 检查漏了哪些分支"]
    B -->|"通过"| C["<b>上线运行</b><br/>• 日志一直开着"]
    B -->|"失败"| A
    C -->|"出现症状"| D["<b>下篇：排查</b><br/>• 内存在涨<br/>• 卡住了<br/>• 变慢了"]
    D -->|"找到原因，先写一个能复现它的测试"| B
    classDef now fill:#fff3e0,stroke:#ef6c00,color:#222
    classDef other fill:#eceff1,stroke:#90a4ae,color:#222
    class C,D now
    class A,B other
```

排查的工具分两种：一种要在出事**之前**写进代码，只有日志；其他的都在出事**之后**使用。后一种又按现象来选。所以本文先讲日志，再讲能在本地复现时怎么停下来看，然后是三种线上现象，每种走一遍完整的过程。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先留下记录，能复现就停下来看，不能复现就按现象排查
flowchart TB
    C2["<b>日志：出事前先留下什么（第二章）</b><br/>• 一条日志怎样走到输出<br/>• 带上请求编号<br/>• 不拖慢事件循环"]
    C3["<b>能复现：停下来看（第三章）</b><br/>• pdb<br/>• inspect"]
    subgraph L["只在线上出现：按现象排查（第四到六章）"]
        direction TB
        C4["<b>内存在涨（第四章）</b><br/>• 哪一行分配的<br/>• 谁还拿着"]
        C5["<b>卡住了（第五章）</b><br/>• 每个线程停在哪一行<br/>• 哪些 Task 在等"]
        C6["<b>变慢了（第六章）</b><br/>• 时间花在哪个函数"]
        C4 -->|"内存正常，但不动了"| C5
        C5 -->|"还在动，只是慢"| C6
    end
    C7["<b>按症状选工具（第七章）</b>"]
    C2 -->|"有了线索，先试着在本地复现"| C3
    C3 -->|"复现不了，看运行中的进程"| C4
    C6 -->|"收成一张表"| C7
    classDef a fill:#e3f2fd,stroke:#1565c0,color:#222
    classDef b fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef d fill:#fdecea,stroke:#c62828,color:#222
    classDef e fill:#fff3e0,stroke:#ef6c00,color:#222
    class C2 a
    class C3 b
    class C4,C5,C6 d
    class C7 e
```

**说明**：

- **日志**：唯一要提前写好、长期开着的手段（[第二章](#二日志出事前先留下什么)）。
- **能复现**：用断点看变量，用 `inspect` 确认调用的到底是哪份代码（[第三章](#三能复现停下来看)）。
- **内存在涨**：继续用上篇的重试队列，从 RSS 一路找到持有者（[第四章](#四内存在涨重试队列一例)）。
- **卡住了**：开头的训练任务，看每个进程停在哪一行（[第五章](#五卡住了每个线程停在哪一行)）。
- **变慢了**：看时间花在哪个函数上（[第六章](#六变慢了时间花在哪里)）。
- **按症状选工具**：一张表（[第七章](#七按症状选工具)）。

### 1. 本文的章节安排

| 章 | 主题 | 小节 |
|---|---|---|
| 二 | 日志：出事前先留下什么 | 1 记什么<br/>2 一条日志怎样走到输出<br/>3 为什么看不到 DEBUG<br/>4 为什么同一条出现两遍<br/>5 库不配置输出，应用配一次<br/>6 自动带上请求编号<br/>7 写日志不能拖慢事件循环<br/>8 输出到哪里、什么格式 |
| 三 | 能复现：停下来看 | 1 pdb：看变量，找到写错的边界<br/>2 inspect：调用的到底是哪份代码 |
| 四 | 内存在涨：重试队列一例 | 1 先看涨的是不是 Python 的内存<br/>2 哪一行分配的<br/>3 谁还拿着<br/>4 修复后再跑一次 |
| 五 | 卡住了：每个线程停在哪一行 | 1 复现一次卡死<br/>2 py-spy dump：没有准备也能看<br/>3 从栈找到原因<br/>4 py-spy 怎么从进程外读栈<br/>5 faulthandler：提前准备好<br/>6 栈里看不到的 Task<br/>7 权限要提前准备 |
| 六 | 变慢了：时间花在哪里 | 1 cProfile：tottime 与 cumtime<br/>2 py-spy record：线上采样<br/>3 读采样结果容易误会的地方<br/>4 热点不在 Python 里 |
| 七 | 按症状选工具 | |
| 八 | 附：Java 与 Python 排查工具对照 | |
| 九 | 本文小结 | |
| 十 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、日志：出事前先留下什么

本文以 **Python 3.12** 为准，输出都在 CPython 3.12.16、macOS 上实际运行得到；用到 3.14 的地方单独注明。

### 1. 记什么

线上不能停下来看，只能靠当时写下的记录。每条日志至少要能回答：**哪个请求、哪个组件、走到了哪一步**。

```python title="关键步骤各留一条"
import logging

logger = logging.getLogger(__name__)          # 名字就是模块名，例如 inference.client


async def call(self, payload):
    logger.debug("send text_len=%d", len(payload["text"]))
    try:
        return await self.transport.send(payload)
    except ConnectionError:
        logger.exception("send failed url=%s", self.transport.url)
        raise
```

- `logger.exception` 只在 `except` 里用，它会把完整的 traceback 一起记下来，包括异常链。
- 大对象只记长度和形状，不要记内容；密钥和用户数据不要写进日志。
- 重试、降级、队列满了这类「没有报错但不正常」的事，用 `warning` 记一条。上篇的重试队列如果每次入队都记一条长度，看日志就能发现它在涨。

### 2. 一条日志怎样走到输出

`logging` 有四种对象，分工和 Logback 几乎一样：

| 组件 | 负责什么 | Logback 里叫 |
|---|---|---|
| `Logger` | 日志的入口，按名字组成一棵树 | `Logger` |
| `Handler` | 输出到哪里 | `Appender` |
| `Formatter` | 写成什么样 | `Layout` / `Encoder` |
| `Filter` | 放不放行，还可以给记录加字段 | `Filter` |

Table: logging 的四种对象

名字里的 `.` 决定了树的层级：`inference.backends.torch` 的父亲是 `inference.backends`，再往上是 `inference`，最上面是 root。一条日志从发出它的 logger 开始，一路向上，经过谁的 Handler 就在那里输出一次：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一条日志记录从 logger 到输出：logger 级别、Handler 级别与向上传播
flowchart TB
    A["<b>logger.debug(...)</b><br/>在 inference.backends.torch 上调用"] --> B{"级别 ≥ logger 的有效级别<br/>且 Filter 放行？"}
    B -- 否 --> X["丢弃"]
    B -- 是 --> D["<b>当前 logger 上的每个 Handler</b><br/>记录级别 ≥ Handler 级别且 Handler 的 Filter 放行<br/>→ Formatter 格式化，输出一次"]
    D --> P{"propagate 为 True<br/>且还有父 logger？"}
    P -- "是：换到父 logger" --> D
    P -- 否 --> Z["结束"]
```

**级别要过两道关**：先是发出日志的那个 logger，再是每个 Handler。logger 自己没有设级别时，取最近一个设过的祖先的级别，这叫**有效级别**。向上走的时候，祖先 logger 的级别**不再检查**，只看祖先身上的 Handler。

{% include anim.html name="python-testing-and-debugging-from-symptom-to-a-line-of-code-logging-propagate-steps" title="一条 DEBUG 记录沿 logger 树向上传播：两个 Handler 各输出一遍；整棵树没有 Handler 时交给 lastResort（CPython 3.12）" %}

因为是一棵树，可以只把一个模块调到 DEBUG，同时压低话多的第三方库：

```python title="按模块调级别"
logging.getLogger("inference.backends.torch").setLevel(logging.DEBUG)
logging.getLogger("httpx").setLevel(logging.WARNING)
```

### 3. 为什么看不到 DEBUG

写了 `logger.setLevel(logging.DEBUG)`，`debug()` 还是没有输出，有两种原因：

| 现象 | 原因 | 办法 |
|---|---|---|
| 只看得到 WARNING 及以上，而且只有消息本身 | 整棵树上没有任何 Handler，记录交给兜底的 `logging.lastResort`，它的级别是 WARNING | 在入口调用 `basicConfig` |
| 有格式，但看不到 DEBUG | 路上的 Handler 自己设了更高的级别 | 降低 Handler 的级别 |

Table: 设了 DEBUG 却看不到的两种原因

在测试里看日志不用改代码：`pytest -o log_cli=true --log-cli-level=DEBUG`。

### 4. 为什么同一条出现两遍

子 logger 和 root 上各挂了一个 Handler，记录经过两次，就输出两次。通常的做法是**只在 root 上挂**。确实需要给某个 logger 单独输出时，用 `logger.propagate = False` 让它不再向上传。

### 5. 库不配置输出，应用配一次

- **库只取 logger，不碰配置。** 库里调用 `logging.basicConfig()` 会改掉 root，也就是整个应用的设置，使用者往往不知道是谁改的。库的顶层包可以加一个 `NullHandler`，这样应用没有配置日志时，库的警告不会自己冒出来：

  ```python title="库的 __init__.py"
  logging.getLogger(__name__).addHandler(logging.NullHandler())
  ```

- **应用在入口处配置一次：**

  ```python title="应用的入口"
  logging.basicConfig(
      level=logging.INFO,
      format="%(asctime)s %(levelname)s %(name)s %(message)s",
      stream=sys.stdout,
      force=True,                      # 覆盖已有的配置，防止某个依赖先配置过
  )
  ```

### 6. 自动带上请求编号

并发时，几十个请求的日志交错在一起，没有编号就分不清哪条属于谁。每次调用都手动传编号容易漏，可以把它放进 `ContextVar`，再用 `Filter` 加到每条记录上。`ContextVar` 在每个 asyncio Task 里各有一份，互不影响，原理见[《并发、异步与任务协作（中）》的「ContextVar：每个请求一份」一节](/python-concurrency-asyncio.html#1-contextvar每个请求一份)。

```python title="每条日志自动带上 request_id"
import contextvars
import logging

request_id = contextvars.ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    def filter(self, record):
        record.request_id = request_id.get()       # 给记录加一个字段
        return True                                # True 表示放行
```

请求进来时执行一次 `request_id.set(...)`，格式串里写 `%(request_id)s`。3.12 起还可以直接用 `%(taskName)s` 输出 Task 的名字。

### 7. 写日志不能拖慢事件循环

**先不要做多余的格式化。** 用 `%s` 占位，级别没有放行时就不会格式化；f-string 在调用之前就已经算好了，关掉 DEBUG 也省不下来：

```python title="占位符与 f-string"
logger.debug("shape=%s", tensor)              # DEBUG 关着时，不会把 tensor 转成文字
logger.debug(f"shape={tensor}")               # 总会转
```

**再把写出去这一步移到别的线程。** 写日志是同步 I/O，终端或磁盘一慢，事件循环就跟着停。`QueueHandler` 只把记录放进队列，由 `QueueListener` 的线程去写：

```python title="QueueHandler 加 QueueListener"
import logging.handlers
import queue
import sys


def setup_logging():
    output = logging.StreamHandler(sys.stdout)
    output.setFormatter(logging.Formatter(
        "%(levelname)s [%(request_id)s] %(taskName)s %(name)s %(message)s"))

    log_queue = queue.Queue()
    queued = logging.handlers.QueueHandler(log_queue)
    # !ref filter-on-queue
    queued.addFilter(RequestIdFilter())            # 在发日志的那个 Task 里执行

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(queued)
    return logging.handlers.QueueListener(log_queue, output)


listener = setup_logging()
listener.start()
try:
    asyncio.run(main())
finally:
    listener.stop()                                # 写完队列里剩下的再退出
```

两个请求同时运行，输出是：

```text title="每条都有编号和 Task 名"
INFO [req-1] predict-1 inference.client 开始
INFO [req-2] predict-2 inference.client 开始
WARNING [req-1] predict-1 inference.client 后端超时，放进重试队列
WARNING [req-2] predict-2 inference.client 后端超时，放进重试队列
```

[Filter 挂在哪里](#filter-on-queue)很关键。如果挂在 `output` 上，它会在 listener 的线程里执行，那里读不到请求的 `ContextVar`，编号全都变成默认值：

```text title="Filter 挂错了地方"
INFO [-] predict-1 inference.client 开始
INFO [-] predict-2 inference.client 开始
```

### 8. 输出到哪里、什么格式

- **容器里写到标准输出**，由平台收集。自己写文件，还要操心挂卷、轮转和清理。
- **给机器检索的日志用 JSON**，一行一条，用现成的库（`python-json-logger`、`structlog`）就行。

> [!NOTE] 进程崩溃时会不会丢日志
> 输出不是终端时，`print()` 的内容先留在缓冲区里，进程被强制结束就会丢失。`logging.StreamHandler` 每写一条都会刷新，不受影响。环境变量 `PYTHONUNBUFFERED=1` 关掉的是标准输出的缓冲，主要帮到 `print()`，见[《项目工程化与生产交付》](/python-engineering-and-production-delivery.html)。

## 三、能复现：停下来看

日志给出了线索，下一步是在本地写一个能重现问题的测试。能复现的问题最好查：让程序停在出错的地方，直接看变量。

### 1. pdb：看变量，找到写错的边界

有人重写了上篇的 `split_batches`，测试失败了：

```python title="batching.py：有一个错误"
def split_batches(items, batch_size):
    batches = []
    for start in range(0, len(items) - batch_size + 1, batch_size):
        batches.append(items[start : start + batch_size])
    return batches
```

先用 `pytest --pdb`，它在失败的那一行停下来：

```text title="停在失败的断言处"
> test_batching.py(6)test_split_batches()
-> assert batches == [[1, 2], [3, 4], [5]]
(Pdb) p batches
[[1, 2], [3, 4]]
```

最后不满一批的 `[5]` 丢了。可是 `split_batches` 这时已经返回，看不到它里面的变量。于是在循环里加一行 `breakpoint()`，重新运行 `pytest`：

```text title="在循环里逐次停下（去掉了 pytest 的提示行）"
> batching.py(5)split_batches()
-> batches.append(items[start : start + batch_size])
(Pdb) p start, items[start : start + batch_size]
(0, [1, 2])
(Pdb) c
> batching.py(5)split_batches()
-> batches.append(items[start : start + batch_size])
(Pdb) p start, items[start : start + batch_size]
(2, [3, 4])
(Pdb) p list(range(0, len(items) - batch_size + 1, batch_size))
[0, 2]
(Pdb) p list(range(0, len(items), batch_size))
[0, 2, 4]
```

`start` 只取了 0 和 2，缺了 4：`range` 的终点写成了 `len(items) - batch_size + 1`。直接在断点处试一下 `len(items)`，得到 `[0, 2, 4]`，修改方法也就确认了。

| 命令 | 作用 |
|---|---|
| `p 表达式` | 打印，任何表达式都可以 |
| `n` / `s` | 执行下一行 / 进入被调用的函数 |
| `c` | 继续运行，直到下一个断点 |
| `u` / `d` | 到调用者那一层 / 回来 |
| `w` | 显示调用栈 |
| `q` | 退出 |

Table: 够用的 pdb 命令

> [!WARNING] 不要在线上的服务里用断点
> 断点会停住整个线程。异步服务里，事件循环也跟着停下，所有请求的超时和心跳都会受影响。

### 2. inspect：调用的到底是哪份代码

有一类问题，看源码完全正确，运行起来却不对：运行的不是你看的那份代码。常见的有两种：导入的是 `site-packages` 里的旧版本，或者方法被装饰器包了一层。先问清楚它从哪里来：

```python title="问清一个方法的来历"
print(inspect.getsourcefile(TorchBackend))     # 类来自哪个文件
method = TorchBackend().predict
print(method.__code__.co_name)                 # 实际执行的函数叫什么
print(inspect.iscoroutinefunction(method))
print(inspect.iscoroutinefunction(inspect.unwrap(method)))
```

| 查什么 | 看到什么 | 说明什么 |
|---|---|---|
| 源文件路径 | 在 `site-packages` 里 | 用的是装好的旧版本，不是正在改的代码 |
| `__name__`、`inspect.signature` | `predict`，参数也对 | **看不出来**：`functools.wraps` 让它们显示原函数的信息 |
| `__code__.co_name` | `wrapper` | 外面包了一层装饰器 |
| `iscoroutinefunction` | 包着时 `False`，`unwrap` 之后 `True` | 原函数是异步的，只是包装函数不是 |

Table: 一个被装饰过的异步方法，各种查法的结果

最后一行尤其要小心：看到 `False` 就以为它是同步方法，放进 `asyncio.to_thread` 去执行，拿回来的是一个没有等待的协程。装饰器和签名见[《动态机制（上）》](/python-dynamic-mechanisms-reflection-and-class-creation.html)。

## 四、内存在涨：重试队列一例

假设上篇的测试没有写，重试队列带着错误上线了。后端变慢之后，服务的内存一直在涨。为了看清过程，用一个脚本重现：后端一直不返回，每个请求的提示词约 100 KB，每轮 100 个请求。

```python title="leak.py：重现内存上涨"
import asyncio
import gc
import os
import subprocess
import tracemalloc

from inference.client import BackendTimeoutError, Client
from inference.service import Service


class HangingTransport:
    async def send(self, payload):
        await asyncio.Event().wait()                 # 后端不返回


def build_prompt(i):
    # !ref alloc-line
    return f"{i:06d}" + "x" * 100_000                # 每个请求约 100 KB


async def run_requests(service, n):
    for i in range(n):
        try:
            await service.predict(build_prompt(i))
        except BackendTimeoutError:
            pass


def rss_mb():
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])
    return int(out) / 1024


async def main():
    service = Service(Client(HangingTransport(), timeout=0.001))
    tracemalloc.start()
    await run_requests(service, 20)                  # 预热，避开第一次才有的分配

    gc.collect()
    before = tracemalloc.take_snapshot()
    for round_no in range(1, 4):
        await run_requests(service, 100)
        gc.collect()
        traced = tracemalloc.get_traced_memory()[0] / 2**20
        print(f"第 {round_no} 轮  RSS {rss_mb():.0f} MiB  tracemalloc {traced:.1f} MiB")
    after = tracemalloc.take_snapshot()
    print(after.compare_to(before, "lineno")[0])
    show_holders()                                   # 见第 3 节


asyncio.run(main())
```

### 1. 先看涨的是不是 Python 的内存

**RSS** 是操作系统看到的、进程实际占用的物理内存；`tracemalloc` 统计的是 Python 分配器分配的内存。两个一起看：

```text title="每轮结束时的读数"
第 1 轮  RSS 32 MiB  tracemalloc 11.5 MiB
第 2 轮  RSS 42 MiB  tracemalloc 21.0 MiB
第 3 轮  RSS 52 MiB  tracemalloc 30.6 MiB
```

每轮两边都涨约 10 MiB，说明多出来的就是 Python 对象，可以继续用 `tracemalloc` 找。

如果 RSS 在涨而 `tracemalloc` 不动，增长就在别处：C++ 扩展、内存映射，或者已经释放但还没有归还给系统的内存。这时怎么查，见[《内存管理与优化》](/python-memory-management-and-optimization.html)。

### 2. 哪一行分配的

`tracemalloc` 能拍快照，记下还活着的内存各由哪一行分配。前后两张相减，得到净增长：

```text title="两张快照的差，排第一的一行"
leak.py:17: size=30.5 MiB (+28.6 MiB), count=320 (+300), average=97.7 KiB
```

读法：[第 17 行](#alloc-line)分配的内存里，现在还有 320 块活着，共 30.5 MiB；比第一张快照多了 300 块，正好是三轮的请求数。**每个请求都留下了一块**，没有一块被释放。

但第 17 行只是在构造提示词，本身没有错。`tracemalloc` 只回答在哪里分配，不回答为什么没有释放。

### 3. 谁还拿着

对象没有释放，是因为还有别的对象引用它。`gc.get_referrers(obj)` 返回引用了 `obj` 的对象。已经知道留下的是形如 `{"text": …}` 的载荷，就找装着它们的列表，再看列表属于谁：

```python title="找到装着载荷的列表，以及它的主人"
def show_holders():
    for o in gc.get_objects():
        if isinstance(o, list) and o and isinstance(o[0], dict) and "text" in o[0]:
            print(f"一个 list，长度 {len(o)}")
            for ref in gc.get_referrers(o):
                names = [k for k, v in getattr(ref, "__dict__", {}).items() if v is o]
                if names:
                    print(f"  被 {type(ref).__name__}.{names[0]} 引用")
```

```text title="持有者是重试队列"
一个 list，长度 320
  被 Client.retry 引用
```

![分配的那一行和一直拿着它的对象，不在同一处](/img/in-post/python-testing-and-debugging-from-symptom-to-a-line-of-code-leak-owner.svg)

到这里才找到原因：`Client.retry` 只进不出。**分配的地方和持有的地方是两回事**，要改的是后者。

`gc.get_objects()` 会遍历大量对象，期间解释器不能做别的，适合在复现环境里用，线上只在摘掉流量之后用。

> [!NOTE] 在线上怎样拿到快照
> `tracemalloc` 要事先打开，它会让每次分配变慢，还要多占内存。常见的做法是平时关着，需要时用环境变量 `PYTHONTRACEMALLOC=1` 重启一个实例，并在代码里留一个拍快照的入口，例如一个只对内网开放的接口。只设环境变量、没有拍快照的代码，是不会有任何输出的。

### 4. 修复后再跑一次

给队列加上限 8，再运行同一个脚本：

```text title="修复之后"
第 1 轮  RSS 21 MiB  tracemalloc 0.9 MiB
第 2 轮  RSS 21 MiB  tracemalloc 0.9 MiB
第 3 轮  RSS 21 MiB  tracemalloc 0.9 MiB
```

三轮的读数不再变化。最后把它补成测试，就是上篇的 `assert len(client.retry) <= 8`。

为什么要跑**三轮**：缓存在开始时也会涨，涨到一定程度就停；泄漏则是每轮涨同样多。只看一轮分不出来。

## 五、卡住了：每个线程停在哪一行

### 1. 复现一次卡死

开头的训练任务，可以用几十行代码重现。`all_reduce` 的特点是所有 rank 都到了才能继续，这里用多进程的 `Barrier`（屏障）代替它，不需要 GPU。rank 2 分到的数据比别人少两批：

```python title="train.py：rank 2 提前结束"
import multiprocessing as mp
import os
import time

WORLD = 4


def all_reduce(barrier):
    barrier.wait()                             # 代替 dist.all_reduce：四个 rank 都到了才放行


def load_batches(rank):
    return range(3 if rank == 2 else 5)        # rank 2 分到的数据少两批


def train(rank, barrier):
    for step in load_batches(rank):
        time.sleep(0.05)                       # 代替前向和反向
        all_reduce(barrier)
    print(f"rank {rank} 结束，pid={os.getpid()}", flush=True)


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(WORLD)
    procs = [ctx.Process(target=train, args=(r, barrier)) for r in range(WORLD)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
```

运行后只打印一行 `rank 2 结束`，然后就不动了，没有任何报错。

### 2. py-spy dump：没有准备也能看

[py-spy](https://github.com/benfred/py-spy) 从另一个进程读目标进程的内存，列出每个线程当前的 Python 栈。目标进程不用改代码，不用重启，也不需要事先安装什么。先找到主进程的 pid，再执行：

```bash title="连同子进程一起看"
sudo py-spy dump --pid 53360 --subprocesses
```

```text title="py-spy 0.4.4 的输出（一个 rank，省略了启动进程的几层）"
Process 53363: python -c from multiprocessing.spawn import spawn_main; …
Python v3.12.16 (…/bin/python3.12)
Parent Process 53360: python train.py

Thread 0x117685600 (active): "MainThread"
    Condition.wait (multiprocessing/synchronize.py:268)
    Condition.wait_for (multiprocessing/synchronize.py:320)
    Barrier._wait (threading.py:760)
    Barrier.wait (threading.py:725)
    all_reduce (train.py:9)
    train (train.py:19)
    …
```

栈顶在最上面，**从上往下找到第一行自己的代码**：`train.py:9`，也就是 `barrier.wait()`。它是从 `train.py:19` 调用的。

括号里是线程状态：`idle` 表示在等，`active` 表示在运行，`active+gil` 表示它此刻拿着 GIL。状态是向操作系统查来的，各系统的判断方法不同，这次在 macOS 上，等待中的线程也显示 `active`。所以判断有没有卡住，要看栈，隔几秒再看一次，停在同一行才算。

### 3. 从栈找到原因

除了主进程和一个辅助进程，一共有三个训练进程，都停在同一行。加上 `--locals`，还能看到每一层的局部变量：

| 进程 | 停在哪里 | `rank` | `step` |
|---|---|---|---|
| 53363 | `all_reduce` | 0 | 3 |
| 53364 | `all_reduce` | 1 | 3 |
| 没有 | 进程已经不在了 | 2 | |
| 53366 | `all_reduce` | 3 | 3 |

Table: 用 dump --subprocesses --locals 看到的四个 rank

![rank 2 先结束，其余三个 rank 停在 step 3 的 all_reduce](/img/in-post/python-testing-and-debugging-from-symptom-to-a-line-of-code-four-ranks.svg)

三个进程都没有错，它们在等第四个。**停在哪里是结果，谁没有来才是原因**。接下来去查 rank 2 为什么结束：看它最后的日志，再查 `load_batches`，发现数据没有平均分。修复的办法是让所有 rank 的批数相同，例如丢掉多出来的部分。

换成真正的分布式训练，查法一样，只是停的位置不同：

- **gloo**（CPU 上的通信库）：在调用处等，栈停在 `dist.all_reduce`。
- **NCCL**（NVIDIA 的 GPU 通信库）：`all_reduce` 把任务交给 GPU 就返回了，Python 会走到下一个需要 GPU 结果的地方才停，例如 `loss.item()`。栈停在 `loss.item()`，不表示这一行有问题，要看它前面有哪次通信。

要看 Python 下面停在哪个 C++ 函数里，加 `--native`，它只支持 Linux 和 Windows x86-64。

### 4. py-spy 怎么从进程外读栈

![py-spy 从进程外读出 Python 栈](/img/in-post/python-testing-and-debugging-from-symptom-to-a-line-of-code-py-spy-remote-read.svg)

**说明**：

- **起点是全局变量 `_PyRuntime`**：py-spy 按符号找到它的地址，由它找到解释器的状态。
- **线程是一条链表**：从 `threads.head` 沿 `next` 走，得到所有线程。
- **每个线程的帧也是一条链表**：从栈顶沿 `previous` 走到栈底。每一帧的代码对象给出文件名和函数名，正在执行的指令换算成行号。
- **只读内存，不执行代码**：Linux 上用系统调用 `process_vm_readv`。默认在读的一瞬间暂停目标进程，`--nonblocking` 可以不暂停，代价是偶尔读到不一致的栈。

这些结构每个 Python 版本都不一样，所以 py-spy 要逐个版本适配。v0.4.4 支持到 3.15。

### 5. faulthandler：提前准备好

标准库里的 `faulthandler` 也能打印所有线程的栈，但它在目标进程**里面**运行，要提前写好。有三种触发方式：

| 写法 | 什么时候打印 | 适合 |
|---|---|---|
| `faulthandler.enable()`，或启动时加 `-X faulthandler` | 段错误等致命信号 | 进程**崩溃**。卡住时它不会打印 |
| `faulthandler.register(signal.SIGUSR1)` | 收到信号时，在另一个终端执行 `kill -USR1 <pid>` | 不能用 py-spy 的环境（不支持 Windows） |
| `faulthandler.dump_traceback_later(秒数)` | 时间到了就打印 | 没有人盯着的训练任务 |

Table: faulthandler 的三种触发方式

第三种是**定时器**，它不判断程序有没有卡住。要用来发现卡死，就在每一步重新调用，重新开始计时：

```python title="每一步重新计时，5 秒没有进展才打印"
def train(rank, barrier):
    dump_file = open(f"stack-rank{rank}.txt", "w")     # 每个进程写自己的文件
    for step in load_batches(rank):
        time.sleep(0.05)
        faulthandler.dump_traceback_later(5, file=dump_file)
        all_reduce(barrier)
    faulthandler.cancel_dump_traceback_later()         # 正常结束时取消
```

```text title="stack-rank0.txt（省略标准库的路径和外层）"
Timeout (0:00:05)!
Thread 0x000000010c396600 (most recent call first):
  File ".../multiprocessing/synchronize.py", line 268 in wait
  File ".../multiprocessing/synchronize.py", line 320 in wait_for
  File ".../threading.py", line 760 in _wait
  File ".../threading.py", line 725 in wait
  File "train.py", line 10 in all_reduce
```

rank 0、1、3 的文件里都有栈，rank 2 的是空的，结论和 py-spy 一样。一定要分开写文件：四个进程同时往标准错误里写，内容会一段一段交错在一起，没法读。秒数要比最慢的一步长，保存 checkpoint 的那一步也算在内。

### 6. 栈里看不到的 Task

异步服务卡住时，情况不同。下面的服务只有一个名额，三个请求同时进来，后端一直不返回：

```python title="svc.py：三个请求都卡着"
import asyncio
async def call_backend():
    await asyncio.Event().wait()
async def predict(slots, i):
    async with slots:
        await call_backend()
async def main():
    slots = asyncio.Semaphore(1)
    async with asyncio.TaskGroup() as tg:
        for i in range(3):
            tg.create_task(predict(slots, i), name=f"predict-{i}")
asyncio.run(main())
```

`dump` 只能看到事件循环在等：

```text title="线程栈里看不到那三个请求（Python 3.14.11）"
Thread 0x10CA0F600 (active): "MainThread"
    KqueueSelector.select (selectors.py:548)
    BaseEventLoop._run_once (asyncio/base_events.py:2032)
    BaseEventLoop.run_forever (asyncio/base_events.py:684)
    …
```

停在 `await` 上的 Task 不在任何线程的栈里，它们保存在各自的协程对象中。不过这个输出已经有用了：

- 停在 `select`，说明循环是**空闲**的，问题在某个 Task 等不到结果；
- 停在自己的某个函数里，说明循环被**同步代码堵住**了，直接就能看到是哪一行。怎样发现和处理，见[《并发、异步与任务协作（中）》的「阻塞代码放到哪里」一章](/python-concurrency-asyncio.html#四阻塞代码放到哪里)。

要看 Task，**3.14 起**可以从进程外列出来（目标进程和命令都要用 3.14）：

```bash title="列出运行中进程的 Task 和等待关系"
sudo python3.14 -m asyncio pstree <pid>
```

```text title="CPython 3.14.11 的输出（省略了标准库的路径）"
└── (T) Task-1
    └──  main svc.py:9
        └──  TaskGroup.__aexit__
            └──  TaskGroup._aexit
                ├── (T) predict-0
                │   └──  predict svc.py:6
                │       └──  call_backend svc.py:3
                │           └──  Event.wait
                ├── (T) predict-1
                │   └──  predict svc.py:5
                │       └──  _ContextManagerMixin.__aenter__
                │           └──  Semaphore.acquire
                └── (T) predict-2
                    └──  predict svc.py:5
                        └──  _ContextManagerMixin.__aenter__
                            └──  Semaphore.acquire
```

一眼就能看出：`predict-0` 占着唯一的名额，在等后端；另外两个在等名额。要查的是 `predict-0`。`python3.14 -m asyncio ps <pid>` 用表格显示同样的信息。

3.12 里没有这个命令，要在进程里提前留一个入口，例如收到信号时对 `asyncio.all_tasks()` 里的每个 Task 调用 `task.print_stack()`。

### 7. 权限要提前准备

py-spy 读的是别的进程的内存，操作系统按调试器来管它：

- **Linux**：attach 一个不是自己启动的进程，默认要 root。限制来自 [`kernel.yama.ptrace_scope`](https://www.kernel.org/doc/html/latest/admin-guide/LSM/Yama.html)。由 py-spy 启动的程序（`py-spy record -- python serve.py`）不需要。
- **Docker**：默认的安全配置会拦下来，容器里的 root 也不行。启动时要加 `--cap-add SYS_PTRACE`，或者在宿主机上运行 py-spy。
- **Kubernetes**：默认不给 `SYS_PTRACE`。改 Pod 的配置会重建 Pod，现场也就没了。可以用临时容器接到正在运行的 Pod 上：`kubectl debug --profile=general --target=<容器名> <pod 名> --image=python:3.12-slim -it -- bash`，在里面安装 py-spy。
- **macOS**：总是要 root。系统自带的 `/usr/bin/python3` 受保护，root 也读不了。

这些不要等出事再试。现在就找一个测试环境的 Pod，把 `dump` 完整做一遍。

## 六、变慢了：时间花在哪里

### 1. cProfile：tottime 与 cumtime

服务的吞吐上不去，怀疑是把文本变成 token 的那一步太慢。把这一步单独拿出来：

```python title="serve_step.py：准备一批输入"
import copy


VOCAB = {f"word{i}": i for i in range(5000)}


def lookup(vocab_items, word):
    for text, token_id in vocab_items:             # 从头找到尾
        if text == word:
            return token_id
    return -1


def tokenize(text):
    items = list(VOCAB.items())
    return [lookup(items, w) for w in text.split()]


def build_batch(texts):
    return copy.deepcopy([tokenize(t) for t in texts])


def main():
    texts = [" ".join(f"word{(i * 37 + j) % 5000}" for j in range(50)) for i in range(40)]
    build_batch(texts)


main()
```

`cProfile` 记录每一次函数调用。`-s cumulative` 表示按累计时间排序：

```text title="python -m cProfile -s cumulative serve_step.py（节选）"
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        1    0.000    0.000    0.207    0.207 serve_step.py:23(main)
        1    0.011    0.011    0.204    0.204 serve_step.py:19(build_batch)
       40    0.032    0.001    0.180    0.004 serve_step.py:14(tokenize)
     2000    0.148    0.000    0.148    0.000 serve_step.py:7(lookup)
   2041/1    0.006    0.000    0.013    0.013 copy.py:118(deepcopy)
```

看懂它，关键是两列时间：

- **`tottime`**：花在这个函数**自己**的代码上的时间，不算它调用的函数；
- **`cumtime`**：从进入到返回的全部时间，**包括**它调用的函数。

![tottime 是自己的时间，cumtime 还包括它调用的函数](/img/in-post/python-testing-and-debugging-from-symptom-to-a-line-of-code-tottime.svg)

`build_batch` 的 `cumtime` 有 0.204 秒，自己只用了 0.011 秒，它不是问题所在。顺着 `cumtime` 往下走，到 `lookup`，两列相等，时间真正花在这里：2000 次调用，每次都从头扫描 5000 个词。`VOCAB` 本来就是字典，换成 `VOCAB.get(word, -1)` 就不用扫描了。

所以先按 `cumtime` 找到慢的那条路，再看 `tottime` 找到真正花时间的函数。`2041/1` 表示递归：一共调用 2041 次，从外面只调用了 1 次。

`cProfile` 在每次调用时都要记账，函数越小、调用越多，被拖慢得越厉害。它给出的比例可以参考，绝对时间不能当成真实的耗时。

### 2. py-spy record：线上采样

线上的进程不能用 `cProfile` 重新启动。py-spy 可以每隔 10 毫秒看一眼栈，看的次数多了，**哪个函数出现得多，时间就花在哪里**：

```bash title="采样 60 秒，输出火焰图"
sudo py-spy record -o profile.svg --pid <pid> --duration 60
sudo py-spy top --pid <pid>                          # 像 top 一样实时刷新
```

让上面的程序循环运行，采样 5 秒，得到 499 个样本，其中 498 个落在下面这些地方：

| 停在哪里 | 样本数 | 占比 |
|---|---:|---:|
| `lookup` | 321 | 64% |
| `tokenize` 自己 | 130 | 26% |
| `build_batch` 自己 | 37 | 7% |
| `main` 自己（含生成文本） | 10 | 2% |

Table: 5 秒采样里，栈顶函数的样本数（共 499 个）

第一名和 `cProfile` 一样是 `lookup`，没有重启，也没有改代码。火焰图就是把这些样本画出来：一层是一个函数，**越宽表示样本越多**，上下表示调用关系，左右顺序没有意义。

### 3. 读采样结果容易误会的地方

- **等待的线程默认不算**。`record` 和 `top` 会丢掉空闲线程的样本，所以卡死的进程，火焰图可能几乎是空的。查卡死用 `dump`，或者加 `--idle`。
- **`--gil` 只统计拿着 GIL 的线程**。它回答「谁在占着 GIL」。PyTorch 这类扩展在计算时会释放 GIL，加了它，这些计算就从结果里消失了，所以不能用它回答「时间花在哪里」。
- **子进程要加 `--subprocesses`**，例如 DataLoader 的 worker。
- **只调用了一两次的短函数可能采不到**，采样看的是比例，要精确的调用次数用 `cProfile`。

### 4. 热点不在 Python 里

cProfile 和 py-spy 都只看 CPU。GPU 上的计算是异步的：Python 把任务交出去就返回，到 `.item()`、`.cpu()` 这样的地方才停下来等。火焰图里这些地方很宽，说明 CPU 在等 GPU，真正的耗时要到 GPU 的时间线上看，用 `torch.profiler` 或 NVIDIA Nsight Systems。

反过来，时间集中在分词、数据增强、序列化这些 Python 代码上，GPU 却很空闲，瓶颈就在这一侧，用本章的办法继续往下查。怎样判断瓶颈在哪一层，见[《并发、异步与任务协作（下）》的「定位瓶颈」一章](/python-concurrency-combining-models-into-an-inference-service.html#八定位瓶颈)。

## 七、按症状选工具

| 症状 | 先用什么 | 命令或做法 |
|------|----------|------|
| 测试失败，要看现场的变量 | pdb | `pytest -x --pdb`，看不到时在函数里加 `breakpoint()` |
| 不知道走了哪条分支 | logging | `pytest -o log_cli=true --log-cli-level=DEBUG` |
| 改了代码却没有变化 | inspect | `inspect.getsourcefile()`、`__code__.co_name` |
| 内存一直涨 | 先比较 RSS 与 tracemalloc | 一起涨：快照对比，再查谁拿着；只有 RSS 涨：查扩展和分配器 |
| 卡住了，没有报错 | py-spy dump | `sudo py-spy dump --pid <pid> --subprocesses`，隔几秒再来一次 |
| 卡住了，栈里只有事件循环 | asyncio（3.14 起） | `sudo python3.14 -m asyncio pstree <pid>` |
| 进程崩溃，没有 traceback | faulthandler | 启动时加 `-X faulthandler` |
| 变慢了，能重启 | cProfile | `python -m cProfile -s cumulative script.py` |
| 变慢了，在线上 | py-spy record | `sudo py-spy record -o profile.svg --pid <pid> --duration 60` |

Table: 按症状选工具

卡住和变慢这两种，还要看事先有没有准备、能不能重启：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：按进程状态与事先准备选择 faulthandler、py-spy 或 cProfile
flowchart TB
    A{"进程现在怎么样？"} -- 卡住了 --> B{"有 py-spy 需要的权限？"}
    A -- 在跑，但慢 --> E{"能重启、能改启动命令？"}
    B -- 有 --> D["<b>py-spy dump</b><br/>• 所有线程当前的栈<br/>• --locals、--subprocesses"]
    B -- 没有，但预先写了 --> C["<b>faulthandler</b><br/>• kill -USR1 进程号<br/>• 或等定时打印"]
    E -- 能，要精确调用次数 --> F["<b>cProfile</b><br/>• python -m cProfile"]
    E -- 不能，或在线上 --> G["<b>py-spy top / record</b><br/>• 采样，不重启"]
```

这几种工具的差别，在于谁来读栈、在哪里读：

| 对比项 | faulthandler | py-spy dump | py-spy record | cProfile |
|---|---|---|---|---|
| 在哪里运行 | 目标进程里 | 另一个进程 | 另一个进程 | 目标进程里 |
| 事先要做什么 | 写进代码 | 准备好权限 | 准备好权限 | 用它启动程序 |
| 得到什么 | 一次栈 | 一次栈，可以带局部变量 | 各函数的占比 | 精确的次数和时间 |
| 覆盖哪些线程 | 所有 | 所有 | 默认不含空闲的 | 3.12 上包括其他线程 |
| 对目标的影响 | 打印时才有 | 读的时候暂停一下 | 每秒暂停 100 次，可以关掉 | 每次函数调用都变慢 |

Table: faulthandler、py-spy、cProfile 对照

## 八、附：Java 与 Python 排查工具对照

| 用途 | Java | Python |
|------|------|--------|
| 日志 | SLF4J + Logback | `logging`，标准库自带，没有门面和实现之分 |
| 日志里的请求编号 | MDC（ThreadLocal） | `ContextVar` + `Filter` |
| 异步写日志 | `AsyncAppender` | `QueueHandler` + `QueueListener` |
| 断点调试 | IDE、jdb | IDE、pdb |
| 线程栈 | `jstack <pid>` | `py-spy dump --pid <pid>`；提前写好时用 faulthandler |
| 虚拟线程 / Task | `jcmd <pid> Thread.dump_to_file` | `python3.14 -m asyncio pstree <pid>` |
| 堆分析 | Eclipse MAT | `tracemalloc` + `gc.get_referrers` |
| 采样分析 | async-profiler | `py-spy record` |

Table: Java 与 Python 排查工具对照

最大的不同是 JVM 自带 attach 机制，`jstack` 随时可用；Python 3.14 之前没有，要靠 py-spy 从外面读内存，所以权限要提前准备。

## 九、本文小结

回到开头的两个问题：

- **怎样找到停在哪一行**：用 `py-spy dump --subprocesses` 看每个进程的栈，从上往下找到第一行自己的代码。多个进程互相等的时候，还要数一数谁没有出现，原因在它身上。
- **没有准备还查得到吗**：能。py-spy 在另一个进程里读内存，不需要目标进程配合，前提是有权限。重启之前先看一眼。

三种现象的查法是同一个思路：先确认问题在哪一层，再找到那一行，最后问一句「这一行是原因，还是结果」。分配内存的那一行、停住的那一行，往往都只是结果。

**落地顺序**：

1. 应用入口配好日志：写到标准输出，每条带请求编号。
2. 镜像里装上 py-spy，准备好 `SYS_PTRACE`，在测试环境里试一次。
3. 训练任务每一步重新设置 `dump_traceback_later`，每个 rank 写自己的文件。
4. 出事时先保存栈和内存读数，再重启。
5. 找到原因后，先补一个会失败的测试，再修复。

### 两篇合起来：同一个错误不出第二次

两篇共同的问题是：**代码里的错误，怎样尽量在上线前发现，漏掉了又怎样找到？**

1. **让测试跑到真正上线的代码。** 自己写的都用真的，只替换网络、GPU 这样的外沿（上篇[第四章](/python-testing-and-debugging-testing-the-real-code-path.html#四替换到哪一层mock-与-asyncmock)）。
2. **正常路径之外，再测超时、取消和清理**，用分支覆盖检查还有哪条路没有走（上篇[第六章](/python-testing-and-debugging-testing-the-real-code-path.html#六测异步代码超时取消与漏掉的-await)、[第七章](/python-testing-and-debugging-testing-the-real-code-path.html#七漏了什么分支覆盖)）。
3. **总有漏掉的，所以上线前先留下日志**（[第二章](#二日志出事前先留下什么)）。
4. **出事之后先试着复现。** 能复现，就用断点停下来看（[第三章](#三能复现停下来看)）；不能，就看正在运行的进程，按内存在涨、卡住了、变慢了选工具（[第四章](#四内存在涨重试队列一例)到[第六章](#六变慢了时间花在哪里)）。
5. **找到那一行，先问它是原因还是结果**，再写一个能复现它的测试，回到第 1 步。

两篇里的重试队列把这个圈走了一遍：上篇用真的 `Client` 测超时，队列的问题在上线前就暴露；假如漏了，下篇从 RSS 上涨一路查到是谁还拿着那些请求。

## 十、自测

1. `logger.setLevel(logging.DEBUG)` 之后，`logger.debug("x")` 没有输出，`logger.warning("x")` 却有，而且只有消息本身。为什么？

   <details markdown="1"><summary>答案</summary>

   整棵 logger 树上没有任何 Handler，记录交给了兜底的 `logging.lastResort`，它的级别是 WARNING，也没有格式。在入口调用 `logging.basicConfig(level=...)`。

   </details>

2. 用了 `QueueHandler` 之后，日志里的请求编号全变成了默认值 `-`，最可能是什么原因？

   <details markdown="1"><summary>答案</summary>

   加编号的 `Filter` 挂在了最终输出的 Handler 上，它在 listener 的线程里执行，读不到请求的 `ContextVar`。要挂在 `QueueHandler` 上。

   </details>

3. `tracemalloc` 显示增长最多的是构造提示词的那一行。应该改这一行吗？

   <details markdown="1"><summary>答案</summary>

   不一定。它只说明内存在这里分配，不说明为什么没有释放。要用 `gc.get_referrers` 找到谁还引用着这些对象，例子里是 `Client.retry` 这个没有上限的列表。

   </details>

4. RSS 一直涨，`tracemalloc` 的读数不变，还要继续比较快照吗？

   <details markdown="1"><summary>答案</summary>

   不用。增长不在 Python 分配的内存里，应该去查 C++ 扩展、内存映射，或者分配器没有归还给系统的内存。

   </details>

5. 四个 rank 的训练卡住了，`py-spy dump --subprocesses` 只列出三个训练进程，都停在 `all_reduce`。下一步查什么？

   <details markdown="1"><summary>答案</summary>

   查没有出现的那个 rank 为什么结束了，例如看它最后的日志、分到的数据量。停在 `all_reduce` 的三个只是在等它。

   </details>

6. 一个推理服务卡住不响应，你执行 `sudo py-spy record -o hang.svg --pid <pid> --duration 30`，火焰图几乎是空的。为什么？该怎么看？

   <details markdown="1"><summary>答案</summary>

   `record` 默认丢掉空闲线程的样本，卡住的进程里线程大多在等待。改用 `py-spy dump --pid <pid>`，它列出所有线程；或者给 `record` 加 `--idle`。

   </details>

7. `cProfile` 的结果里，`handle_request` 的 `cumtime` 是 0.9 秒，`tottime` 是 0.01 秒。应该优化它自己的代码吗？

   <details markdown="1"><summary>答案</summary>

   不应该。它自己只花了 0.01 秒，其余 0.89 秒在它调用的函数里。沿着 `cumtime` 往下找，直到某个函数的 `tottime` 也很大。

   </details>

[^q0]: 用 `sudo py-spy dump --pid <pid> --subprocesses` 列出每个进程、每个线程当前的栈，从栈顶往下找到第一行自己的代码，隔几秒再看一次，停在同一行就是卡在那里。例子里三个 rank 都停在 `all_reduce`，真正的原因是没有出现的 rank 2：它分到的数据少，提前结束了。异步服务的 Task 不在线程栈里，3.14 起用 `python -m asyncio pstree <pid>` 看。详见[第五章](#五卡住了每个线程停在哪一行)。
[^q1]: 查得到，只要进程还在。py-spy 从另一个进程读内存，不需要目标进程事先做任何准备，但需要 root 或 `SYS_PTRACE` 权限，容器里要提前开好。`faulthandler` 则必须提前写进代码：崩溃时用 `enable()`，卡住时用信号，或者每一步重新计时的 `dump_traceback_later`。重启之前先保存栈。详见[第五章](#五卡住了每个线程停在哪一行)。
