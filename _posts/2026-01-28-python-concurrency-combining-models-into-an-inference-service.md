---
layout: post
series: python-for-ai-infra
title: "Python 在 AI-Infra（12）：并发、异步与任务协作（下）——把三种模型组合成推理服务"
subtitle: "Python Concurrency (III): Combining the Models into an Inference Service"
date: 2026-01-28 18:00:00
tags: [Python]
catalog: true
updated: 2026-12-29
---

前两篇讲完了三种模型：[上篇](/python-concurrency-threads-and-processes.html)的结论是等待用线程、纯 Python 计算用进程，[中篇](/python-concurrency-asyncio.html)用 asyncio 让一个线程照看几千个请求，并把阻塞的代码移出事件循环。它们各自解决了网关的一个故障，但还没有拼成一个服务，也没有规定请求太多时怎么办。本篇是最后一步。

推理网关压测到每秒 200 个请求时，p99 延迟涨到 8 秒，GPU 利用率却只有 30%。队列里的请求越积越多，内存一直涨，直到进程被系统杀掉。修它要用上线程、进程和 asyncio 三种模型，还要决定哪一段用哪种、中间怎么连、装不下时怎么办。

> **三种模型怎么拼成一个服务？[^q0] 流量超过处理能力时怎么稳住？[^q1] 服务变慢时，第一步该看什么？[^q2]**

## 一、总览

本文跟着一个请求走：先为每一段选好模型，再看请求怎么攒成一批、结果怎么逐个 token 返回、推理线程和 GPU 谁在等谁。单个请求走通之后，再处理流量过载、服务启停，最后讲变慢时怎么找到原因。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：为每一段选模型，走通攒批、流式和 GPU，再处理过载与启停，最后定位瓶颈
flowchart TB
    C2["<b>三种模型怎么选（第二章）</b><br/>• 按时间花在哪里选<br/>• 网关的每一段用哪种"]
    subgraph R["走通一个请求（第三至五章）"]
        direction TB
        C3["<b>异步批处理（第三章）</b><br/>• 用 Queue 和 Future 攒批<br/>• 收集、执行、分发"]
        C4["<b>流式返回（第四章）</b><br/>• 异步生成器与 SSE<br/>• 慢客户端与断开"]
        C5["<b>推理线程与 GPU（第五章）</b><br/>• 谁在等谁<br/>• 超时停不下 GPU"]
        C3 -->|"结果要逐个 token 返回"| C4
        C4 -->|"token 由另一个线程产生"| C5
    end
    subgraph O["在线上跑稳（第六至八章）"]
        direction TB
        C6["<b>过载时怎么稳住（第六章）</b><br/>• 等待、拒绝、丢弃、降级<br/>• 容量上限怎么定"]
        C7["<b>启动与关闭（第七章）</b><br/>• worker 数<br/>• 探针<br/>• 优雅停机"]
        C8["<b>定位瓶颈（第八章）</b><br/>• 拆延迟、看资源、看栈"]
        C6 -->|"把服务真正跑起来"| C7
        C7 -->|"上线以后变慢"| C8
    end
    C2 -->|"先把请求攒起来"| C3
    C5 -->|"流量超过处理能力"| C6
    classDef a fill:#fdecea,stroke:#c62828,color:#222
    classDef b fill:#e3f2fd,stroke:#1565c0,color:#222
    classDef c fill:#e8f5e9,stroke:#2e7d32,color:#222
    class C2 a
    class C3,C4,C5 b
    class C6,C7,C8 c
```

**说明**：

- **三种模型怎么选**：看时间花在等待上还是计算上（[第二章](#二三种模型怎么选)）。
- **异步批处理**：很多请求各自提交，后台攒成一批交给 GPU（[第三章](#三异步批处理用-queue-和-future-攒批)）。
- **流式返回**：用异步生成器逐个返回 token，并处理慢客户端和断开（[第四章](#四流式返回异步生成器)）。
- **推理线程与 GPU**：同步的 GPU 等待放在专用线程里（[第五章](#五事件循环之外推理线程与-gpu)）。
- **过载时怎么稳住**：每一处都有上限，超过就拒绝（[第六章](#六过载时怎么稳住有界队列与信号量)）。
- **启动与关闭**：几个 worker 进程、几份模型，怎样不丢请求地停下来（[第七章](#七启动与关闭多进程-worker-与-lifespan)）。
- **定位瓶颈**：用读数找到是哪一段、哪种资源（[第八章](#八定位瓶颈)）。

### 1. 本文的章节安排

| 章 | 主题 | 小节 |
|---|---|---|
| 二 | 三种模型怎么选 | 1 按时间花在哪里选<br/>2 三种模型总对照<br/>3 网关的每一段用哪种 |
| 三 | 异步批处理：用 Queue 和 Future 攒批 | 1 为什么要攒批，等多久<br/>2 实现：收集、执行、分发<br/>3 封装成装饰器 |
| 四 | 流式返回：异步生成器 | 1 逐个 token 返回<br/>2 慢客户端会不会拖慢 GPU<br/>3 客户端断开后怎么清理 |
| 五 | 事件循环之外：推理线程与 GPU | 1 事件循环、推理线程、GPU 谁在等谁<br/>2 超时为什么停不下 GPU |
| 六 | 过载时怎么稳住：有界队列与信号量 | 1 不设上限会怎样<br/>2 队列满了怎么办<br/>3 容量上限怎么定<br/>4 下游失败与重试 |
| 七 | 启动与关闭：多进程 worker 与 lifespan | 1 worker 数怎么定<br/>2 探针：加载几分钟怎么不被重启<br/>3 优雅停机：取消、等待、释放 |
| 八 | 定位瓶颈 | 1 六种情形各自的信号<br/>2 把一个请求的延迟拆成段<br/>3 CPU 与 GIL<br/>4 事件循环延迟<br/>5 GPU：在算还是在等 CPU<br/>6 网络与外部服务<br/>7 用开头的网关走一遍 |
| 九 | 本文小结 | |
| 十 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、三种模型怎么选

本文以 Python 3.12 为准；涉及 vLLM 的地方以 v0.35.0 源码为准，PyTorch 以 v2.14.0 为准。

### 1. 按时间花在哪里选

先弄清这一段的时间花在**等待**上，还是**计算**上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 240}}}%%
%% 图：按时间花在哪里选择线程、进程还是 asyncio
flowchart TB
    Q{"时间花在哪里？"} -- "等待：网络、磁盘、下游" --> IO{"有异步库吗？同时有多少个？"}
    IO -- "有异步库，或者几千个连接" --> AS["<b>asyncio</b><br/>• 一个线程照看所有等待<br/>• 协程里不能有同步调用"]
    IO -- "只有同步接口，几十个" --> TH["<b>线程池</b><br/>• 等待时 GIL 会释放<br/>• 协程里用 to_thread 调用"]
    Q -- "纯 Python 计算" --> PR["<b>进程池</b><br/>• 每个进程一个 GIL，能用上多核<br/>• 代价是序列化和各自的内存"]
    Q -- "GPU，或 NumPy、torch 的计算" --> NAT["<b>专用线程</b><br/>• 计算不在 Python 里<br/>• 用一个线程去提交和等待"]
```

### 2. 三种模型总对照

| | 线程 | 进程 | asyncio |
| :--- | :--- | :--- | :--- |
| 谁来切换 | 操作系统，随时可能 | 操作系统，随时可能 | 事件循环，只在真正等待时 |
| 纯 Python 计算能用多核吗 | 不能 | 能 | 不能 |
| 一个执行单元的成本 | 一个系统线程 | 一个解释器进程 | 一个对象，几 KB |
| 交接数据 | 共享对象，要加锁 | 序列化，或共享内存 | 共享对象，中间没有 `await` 就不用锁 |
| 队列 | `queue.Queue` | `multiprocessing.Queue` | `asyncio.Queue` |
| 请求上下文 | `threading.local` | 当参数传 | `ContextVar` |
| 停下正在跑的任务 | 任务自己检查标志 | 检查标志，或终止进程 | `cancel()`，在 `await` 处抛出 |
| 最常见的事故 | 忘了加锁，死锁 | 模型加载了多份 | 同步调用堵住循环 |

Table: 线程、进程、asyncio 的总对照

### 3. 网关的每一段用哪种

| 请求走到哪一段 | 时间花在哪里 | 用什么 |
| :--- | :--- | :--- |
| 收请求、返回结果 | 等网络 | asyncio |
| 文本清洗、JSON 拼装 | 纯 Python 计算 | 进程池 |
| 调鉴权服务，只有同步 SDK | 等网络 | 线程池，`to_thread` |
| 等着凑成一批 | 等其他请求 | asyncio：队列加 Future |
| 推理 | 等 GPU | 一个专用的推理线程 |

Table: 推理网关各段使用的执行模型

各段之间用有界队列和 Future 连起来。下面从攒批开始。

## 三、异步批处理：用 Queue 和 Future 攒批

### 1. 为什么要攒批，等多久

GPU 一次算 1 个请求和一次算 8 个请求，耗时常常差不多。逐个算会浪费大部分算力，所以服务端把同时到达的请求凑成一批再送进去。凑批要等，由两个参数决定等到什么时候：

- **每批最多几个**（`max_batch_size`）：凑够就走；
- **最多等多久**（`max_wait`）：从这一批的第一个请求开始计时，到点就走，不管凑了几个。

下面取每批最多 4 个、最多等 10 ms，推理一批要 8 ms：

![七个请求攒成两批](/img/in-post/python-concurrency-combining-models-into-an-inference-service-batching-timeline.svg)

- 请求少时，等待是额外的延迟：A 用了 18 ms，其中 10 ms 在等同伴。
- 请求多时，不需要等：D、E、F、G 在上一批推理期间已经到齐，推理一空出来就走。

所以 `max_wait` 设得比一批的推理时间短或差不多即可，再长只会增加低负载时的延迟。

> [!NOTE] LLM 用的是连续批处理
> LLM 要生成几十到几千个 token，每个请求长短不一，等整批都结束再换批很浪费。vLLM 每生成一步就重新组一次批：完成的离开，新来的加入，叫 continuous batching。本章的写法适合每个请求算一次就结束的模型，例如向量化、分类、重排。

### 2. 实现：收集、执行、分发

每个请求调用 `submit()`，把输入和一个 Future 放进队列，然后等这个 Future。后台只有一个 Task 在跑 `run()`：

```python title="最小的攒批器"
import asyncio


class BatchProcessor:
    def __init__(self, infer_batch, max_batch_size=16, max_wait=0.01, max_queue=1024):
        self.queue = asyncio.Queue(maxsize=max_queue)
        self.infer_batch = infer_batch
        self.max_batch_size = max_batch_size
        self.max_wait = max_wait

    async def submit(self, item):
        future = asyncio.get_running_loop().create_future()
        await self.queue.put((item, future))              # 队列满就在这里等
        return await future                               # 等自己那一份结果

    async def collect(self, batch):
        loop = asyncio.get_running_loop()
        batch.append(await self.queue.get())              # ① 第一个：一直等
        deadline = loop.time() + self.max_wait            # ② 拿到第一个后开始计时
        try:
            async with asyncio.timeout_at(deadline):
                while len(batch) < self.max_batch_size:
                    batch.append(await self.queue.get())  # ③ 凑够或到点就停
        except TimeoutError:
            pass

    async def run(self):
        while True:
            batch = []
            try:
                await self.collect(batch)
                results = await self.infer_batch([item for item, _ in batch])   # ④
                if len(results) != len(batch):
                    raise ValueError("infer_batch 必须为每个输入返回一个结果")
                for (_, future), result in zip(batch, results):
                    if not future.done():                 # ⑤ 调用方可能已超时离开
                        future.set_result(result)
            except asyncio.CancelledError:                # ⑥ 服务在关闭
                for _, future in batch:
                    future.cancel()
                raise
            except Exception as exc:                      # ⑦ 这一批失败
                for _, future in batch:
                    if not future.done():
                        future.set_exception(exc)
```

**收集**（①–③）：第一个请求决定这一批的截止时间。

**执行**（④）：`infer_batch` 是一个异步函数，里面把真正的推理交给推理线程（第五章）。它执行期间，新请求继续进队列。

**分发**（⑤–⑦）：第 i 个结果写进第 i 个请求的 Future，等它的协程就恢复执行。三种情况都要让 Future 有个结局，否则调用方会一直等：

- ⑤ 调用方已经超时离开时，它的 Future 是「已取消」，再写结果会抛 `InvalidStateError`，所以先检查。
- ⑥ 服务关闭时 `run()` 被取消，手上这一批的 Future 也要取消。`collect` 放在 `try` 里面，就是为了在凑批途中被取消时，已经取出的请求也能得到处理。
- ⑦ 推理报错时，这一批的每个请求都收到同一个异常，后台任务继续处理下一批。

按上图的到达时间实际运行，7 个请求的完成时刻是 18、18、18、26、26、26、26 ms，与图一致（为避开机器抖动，运行时把所有时间放大了 20 倍）。

### 3. 封装成装饰器

调用方希望「传一个、收一个」，不必知道背后在攒批。Ray Serve 的 `@serve.batch` 就是这样的接口，用上面的 `BatchProcessor` 也能做一个：

```python title="@batched：按一批来写，按一个来用"
import functools


def batched(max_batch_size=16, max_wait=0.01):
    def decorator(infer_batch):
        processor = worker = None

        @functools.wraps(infer_batch)
        async def submit_one(item):
            nonlocal processor, worker
            if processor is None:                         # 第一次调用时才创建，此时循环已在运行
                processor = BatchProcessor(infer_batch, max_batch_size, max_wait)
                worker = asyncio.create_task(processor.run())
            return await processor.submit(item)

        return submit_one

    return decorator


@batched(max_batch_size=8, max_wait=0.1)
async def predict(samples: list[int]) -> list[int]:       # 写的时候按一批写
    return [s * 2 for s in samples]


async def main():
    print(await asyncio.gather(*(predict(i) for i in range(20))))   # 用的时候按一个用
```

20 个请求同时到达，每批最多 8 个，分成 8、8、4 三批：

{% include anim.html name="python-concurrency-combining-models-into-an-inference-service-batch-steps" title="@batched(8, 0.1) 下 20 个 predict(i) 攒成 8 / 8 / 4 三批的逐步演示" %}

前两批之间后台任务没有让出过，因为 `predict` 里没有真正的等待，队列里也一直有东西可取。调用方 0–15 要等到后台任务在第三批的 `queue.get()` 上停下来，才得到执行机会。最后 4 个等满 0.1 秒。

> [!NOTE] 这个装饰器省掉了什么
> 它没有关闭流程，只能用在一个事件循环里。真实服务要在停机时取消并等待 `worker`，见第七章。装饰器和闭包的写法见[《装饰器、生成器与上下文管理器》](/python-decorators-generators-and-context-managers.html#二装饰器用闭包和描述符改写调用路径)。

## 四、流式返回：异步生成器

### 1. 逐个 token 返回

LLM 生成一个完整回答要几秒到几十秒，用户希望边生成边看到。Python 里用**异步生成器**表达：`async def` 里写 `yield`，每产生一段就交出一段，调用方用 `async for` 接收。

HTTP 一侧常用 SSE（Server-Sent Events）：连接不关，每段内容写成一行 `data: …`。FastAPI 的 `StreamingResponse` 接收一个异步生成器，逐段发给客户端：

```python title="vLLM 的输出转成 SSE"
from contextlib import aclosing

from fastapi.responses import StreamingResponse
from vllm import SamplingParams
from vllm.sampling_params import RequestOutputKind


async def stream(prompt: str, request_id: str):
    params = SamplingParams(max_tokens=512, output_kind=RequestOutputKind.DELTA)   # ①
    async with aclosing(engine.generate(prompt, params, request_id)) as outputs:   # ②
        async for output in outputs:
            yield output.outputs[0].text


@app.post("/v1/completions")
async def completions(req: CompletionRequest):
    async def events():
        async for text in stream(req.prompt, uuid4().hex):
            yield f"data: {json.dumps({'text': text})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
```

- ① 默认的 `CUMULATIVE` 每次给出**到目前为止的全文**，直接转发会让客户端收到重复内容。`DELTA` 只给新增的部分。
- ② `aclosing` 保证离开时立即关闭里层的生成器，第 3 节会用到。

### 2. 慢客户端会不会拖慢 GPU

异步生成器是「要一个、给一个」：调用方不来取，它就停在 `yield` 处。所以常有人说它天然带背压。**这句话只在「生产的动作写在生成器里面」时成立**，例如逐行读文件再返回，取得慢，读得就慢。

推理引擎不是这样。GPU 在另一边按自己的节奏生成，不会因为某个客户端网速慢就停下来，它还要同时服务这一批里的其他请求。中间必须有一个地方存放「已经生成、还没发走」的内容。假设每 20 ms 生成一个 token，客户端每 45 ms 才读一次：

![客户端比引擎慢时两种缓冲方式（示意）](/img/in-post/python-concurrency-combining-models-into-an-inference-service-slow-client.svg)

| 缓冲方式 | 慢客户端的结果 |
| :--- | :--- |
| 无界队列，每次取一个 token | 队列越来越长，客户端看到的内容越来越滞后 |
| 合并未取走的增量，每次全部取走 | 每次多拿几个 token，始终能跟上 |

Table: 生产不受控制时，两种缓冲方式的差别

vLLM 用的是第二种：每个请求有一个 `RequestOutputCollector`，只存一份输出。新的增量到来时，如果上一份还没被取走，就合并进去；放入的动作从不等待（`vllm/v1/engine/output_processor.py`）。总量也有上限，最多就是 `max_tokens` 个 token。

写流式代码时先问一句：**生产的动作在不在生成器里？** 在，就会自动慢下来；不在，就要看中间那个缓冲怎么限量。

### 3. 客户端断开后怎么清理

用户关掉页面后，如果后端不知道，GPU 会继续为一个没人要的回答工作。处理分两步：

1. **感知断开**：Web 框架发现连接断开后，不再迭代这个生成器，生成器会在暂停的地方收到 `CancelledError` 或 `GeneratorExit`。
2. **通知引擎**：在这个时候告诉引擎丢弃这个请求。

vLLM 的 `generate()` 已经做了第二步：收到这两种异常时，它自己调用 `abort()`，调度器随后把这个请求移出批次，释放它的 KV cache。所以我们要保证的只是**异常能传到它那里**：不要在中间把 `CancelledError` 吞掉，并且用 `aclosing` 及时关闭生成器。

接自己写的引擎时，要自己补上：

```python title="自己的引擎：离开时一律通知它"
async def stream_from_my_engine(prompt: str, request_id: str):
    try:
        async for token in my_engine.generate(prompt, request_id):
            yield token
    finally:
        my_engine.abort(request_id)           # 正常结束时引擎里已没有这个请求，再调一次也无妨
```

## 五、事件循环之外：推理线程与 GPU

### 1. 事件循环、推理线程、GPU 谁在等谁

PyTorch 的 GPU 计算有两层「异步」，容易混在一起：

- **Python 这一层**：协程等待时让出事件循环。
- **GPU 这一层**：`model(x)` 只是把计算提交给 GPU 就返回，GPU 在后面慢慢算。直到 `.cpu()` 这样需要结果的操作，才会停下来等它算完。

`.cpu()` 的等待是同步的，会占住当前线程。写在协程里，就堵住了整个事件循环。所以给推理单独安排一个线程：

```python title="推理放在专用线程里"
import asyncio
from concurrent.futures import ThreadPoolExecutor

import torch

infer_pool = ThreadPoolExecutor(max_workers=1)            # 一个 GPU 上的模型，一个线程


def run_inference(inputs: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        return model(inputs.to("cuda")).cpu()             # 在这里等 GPU


async def infer_batch(items: list[torch.Tensor]) -> list[torch.Tensor]:
    loop = asyncio.get_running_loop()
    output = await loop.run_in_executor(infer_pool, run_inference, torch.stack(items))
    return list(output)
```

这个 `infer_batch` 可以直接交给第三章的 `BatchProcessor`。线程数取 1，因为一批已经包含了多个请求，再多一个线程只会让两批抢同一块 GPU。

结果要跨过两道边界才回到请求协程：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：推理结果跨过 GPU 与线程两道边界，回到请求 Task
flowchart TB
    A["请求 Task：提交 run_in_executor"] --> T["推理线程：执行 run_inference"]
    A --> W["<b>await Future 挂起</b><br/>事件循环继续服务其他 Task"]
    T --> S["<b>GPU</b><br/>拷入 → 计算 → 拷出"]
    T --> E["推理线程：停在 .cpu() 等 GPU"]
    S -- "算完，结果已在内存里" --> E
    E --> R["推理线程返回 CPU Tensor"]
    R --> F["执行器经线程安全回调<br/>完成 asyncio Future"]
    F --> B["请求 Task 恢复，读取结果"]
    W -. "超时取消等待" .-> C["<b>引擎停止协议</b><br/>不自动撤回已提交的 GPU 计算"]
```

- **第一道，GPU 到推理线程**：推理线程停在 `.cpu()`，等这批计算完成。PyTorch 等待期间会放掉 GIL，事件循环所在的线程能照常运行。
- **第二道，推理线程到协程**：线程函数返回，结果经 `call_soon_threadsafe` 写进 `asyncio.Future`，请求协程被叫醒。

> [!NOTE] 为什么等 GPU 时不占 GIL
> C 扩展默认不会放掉 GIL，要由扩展自己写明。PyTorch 在生成的 Python 绑定代码里，调用算子前主动释放了 GIL。换用别的推理库时要先确认这一点，否则单独开一个线程也没有用。

> [!NOTE] 想让拷贝和计算重叠
> 上面的写法里，拷入、计算、拷出一个接一个。要重叠，需要固定内存（`pin_memory()`）、`non_blocking=True` 和多个 CUDA stream，并用 CUDA 事件判断结果何时可读。在事件完成之前，不能修改输入，也不能读输出。先用第八章的方法确认拷贝确实占了可观的时间，再做这项优化。

### 2. 超时为什么停不下 GPU

请求超时设为 2 秒，而这次推理要 3 秒：

![超时只结束等待，推理线程和 GPU 继续占用](/img/in-post/python-concurrency-combining-models-into-an-inference-service-timeout-gpu.svg)

超时取消的是请求协程的等待。推理线程正停在 `.cpu()` 里，收不到取消；已经提交给 GPU 的计算也撤不回来。于是 2 秒到 3 秒之间，GPU 在算一个没人要的结果，后面的请求还得等它。

能做的是**减少这种浪费**：

1. **开始推理前先检查**：排队时就已经超时的请求不要送进 GPU。在 `run()` 的 ④ 之前，去掉 Future 已经完成的那些。
2. **把长计算分成小步**：LLM 每一步生成一个 token，每步之间都可以移除请求。这也是引擎的 `abort()` 能很快生效的原因。
3. **不要一超时就重试**：旧请求可能还占着 GPU，重试等于再加一份负载。

## 六、过载时怎么稳住：有界队列与信号量

### 1. 不设上限会怎样

```python title="反例：来一个请求就建一个 Task"
async for request in incoming:
    asyncio.create_task(process(request))
```

服务每秒能处理 100 个，来了 200 个，每秒就多积压 100 个。一分钟后积压 6000 个，新来的请求要排队 60 秒。客户端早已超时，服务却还在处理这些没人要的请求；它们占的内存也一直涨，最后进程被杀掉，**本来能处理的 100 个也没了**。

所以过载时的目标不是让每个请求都成功，而是保证处理能力以内的那部分能正常返回。

### 2. 队列满了怎么办

| 做法 | 适合什么 | 怎么写 |
| :--- | :--- | :--- |
| 等待 | 离线任务，调用方能慢下来 | `await queue.put(x)` |
| 拒绝 | 在线服务，默认选它 | `queue.put_nowait(x)`，满了返回 429 |
| 丢弃低优先级的 | 有明确的主次之分 | 按优先级分几个队列，低优先级的设得短，满了就丢 |
| 降级 | 有更便宜的替代 | 换小模型、减少 `max_tokens` |

Table: 队列满时的四种做法

在线服务优先选「拒绝」，因为互联网上的用户不会因为你慢就少发请求，让他们等只会把队列挪到你的内存里。早点返回 429，客户端还能换一个实例或稍后重试。给第三章的 `BatchProcessor` 加一个不等待的入口：

```python title="满了立刻返回 429"
async def try_submit(self, item):
    future = asyncio.get_running_loop().create_future()
    self.queue.put_nowait((item, future))                 # 满了抛 asyncio.QueueFull
    return await future


@app.post("/embed")
async def embed(req: EmbedRequest):
    try:
        async with asyncio.timeout(2.0):
            return await batcher.try_submit(req.text)
    except asyncio.QueueFull:
        raise HTTPException(429, "server busy", headers={"Retry-After": "1"})
    except TimeoutError:
        raise HTTPException(504, "inference timeout")
```

扩容能提高处理能力，但新实例加载模型要几分钟，救不了眼前这一波流量，所以它不能代替拒绝。

### 3. 容量上限怎么定

从「用户最多能等多久」倒推。假设一批 8 个、推理 40 ms，那么每秒能处理 8 ÷ 0.04 = 200 个。允许排队 0.5 秒：

- **队列长度** = 200 × 0.5 = 100。第 101 个请求即使排进来，也要等 0.5 秒以上，不如直接拒绝。
- **请求超时**要大于排队上限加推理时间：0.5 + 0.04，再留出余量，取 1–2 秒。

上线前把下面几项都定下来。只要有一处没有上限，积压就会跑到那里：

| 要定的 | 这个网关取多少 | 在哪里设 |
| :--- | :--- | :--- |
| 同时处理的请求数 | 200 | uvicorn 的 `--limit-concurrency`，超过直接返回 503 |
| 攒批队列长度 | 100 | `BatchProcessor(max_queue=100)` |
| 单个请求的超时 | 2 秒 | `asyncio.timeout(2.0)` |
| 预处理进程数 | 容器的 CPU 核数减 1 | `ProcessPoolExecutor(max_workers=…)` |
| 对下游的并发 | 按下游的承受能力 | `Semaphore` 或 `httpx.Limits` |

Table: 上线前要定下来的容量上限

### 4. 下游失败与重试

重试在过载时会火上浇油。下游已经处理不过来，每个失败的请求再重试两次，负载就变成原来的三倍。守住四条：

1. **只重试可能会好的错误**：连接失败、503 可以重试；400 这类参数错误不行。429 要等过 `Retry-After` 再试。
2. **每次间隔加倍，再加一点随机**：1 秒、2 秒、4 秒，避免所有客户端在同一时刻回来。
3. **总时间不超过这个请求的超时**：在最外层用一个 `asyncio.timeout()` 包住全部重试。
4. **请求要能重复执行**：超时不代表对方没有处理。会产生扣费、写入的操作，要带上同一个请求 ID，让对方去重。

## 七、启动与关闭：多进程 worker 与 lifespan

### 1. worker 数怎么定

一个 uvicorn 进程有一个事件循环，只能用满一个 CPU 核。`uvicorn --workers 4` 会启动 4 个进程，由父进程建好监听端口交给它们共用，每个进程有自己的解释器、事件循环，**也有自己的一份全局变量**。

这最后一点决定了 worker 数：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：API worker 自己加载模型与独立推理引擎的差别
flowchart TB
    START["<b>uvicorn --workers 4</b>"] --> LOCAL["<b>每个 worker 自己加载模型</b><br/>• 4 个进程各加载 14 GB"]
    LOCAL --> GPU["<b>一张 24 GB 的卡</b><br/>• 4 份权重要 56 GB，放不下"]
    START --> REMOTE["<b>worker 只收发请求</b><br/>• 4 个进程都不加载模型"]
    REMOTE --> ENGINE["<b>独立的推理引擎进程</b><br/>• 只有一份 14 GB 权重<br/>• 负责攒批、调度、KV cache"]
```

| worker 里做什么 | worker 数 | 原因 |
| :--- | :--- | :--- |
| 自己加载模型 | 1 | 多一个 worker 就多一份模型 |
| 只转发，几乎都在等待 | 从 1–2 开始 | 一个事件循环就能照看很多连接 |
| 转发，并做较多 Python 处理 | 逐步加到 CPU 核数，看压测 | 每个进程一个 GIL，能用上多核 |

Table: worker 数按它做什么来定

vLLM 就是第二种结构：API 服务和推理引擎在不同进程里。需要更多推理能力时，增加的是引擎实例和 GPU，不是 API worker。

> [!NOTE] 为什么推理服务常用 FastAPI 加 uvicorn
> 请求大部分时间在等生成，流式返回又要长时间保持连接，正好适合 asyncio。FastAPI 原生支持异步接口和流式响应，并用 Pydantic 校验请求，见[《数据契约设计》](/python-data-contract-design-dataclass-pydantic-and-settings.html)。需要后台管理、用户体系和大量数据表的平台类系统，Django 仍然更省事。

### 2. 探针：加载几分钟怎么不被重启

Kubernetes 用探针判断容器的状态。加载大模型要几分钟，探针配错了，容器会在加载途中反复被重启，永远起不来。三种探针各问一个问题：

| 探针 | 问的是 | 失败了会怎样 | 推理服务怎么设 |
| :--- | :--- | :--- | :--- |
| startup | 启动完成了吗 | 重启；它通过之前，另外两个不工作 | 总时长要大于最慢的加载时间 |
| readiness | 现在能接请求吗 | 不再分配流量，不重启 | 模型就绪才返回 200 |
| liveness | 还活着吗 | 重启 | 只查进程能否响应，不查模型和下游 |

Table: 三种探针各自的职责

```yaml title="加载最多允许 10 分钟"
startupProbe:
  httpGet: {path: /readyz, port: 8000}
  periodSeconds: 10
  failureThreshold: 60        # 10 秒 × 60 次 = 10 分钟
readinessProbe:
  httpGet: {path: /readyz, port: 8000}
  periodSeconds: 5
livenessProbe:
  httpGet: {path: /healthz, port: 8000}
  periodSeconds: 10
  timeoutSeconds: 5
  failureThreshold: 3
```

liveness 用一个什么都不做的 `async def` 接口。它要经过事件循环才能返回，所以循环被堵住几十秒时它会失败，容器被重启，这正是我们要的。但**不要在里面检查下游**：下游故障时所有实例一起被重启，只会更糟。

### 3. 优雅停机：取消、等待、释放

发布新版本时，旧容器先收到 SIGTERM，过一段宽限时间（默认 30 秒）还没退出就被强行杀掉。要不丢请求，就得按顺序收尾。FastAPI 用 `lifespan` 管理启动和关闭：`yield` 之前是启动，之后是关闭。

```python title="lifespan：按依赖的反方向关闭"
from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()                                          # ① 加载完才开始接收请求
    app.state.batcher = BatchProcessor(infer_batch, max_batch_size=8, max_queue=100)
    tasks = [
        asyncio.create_task(app.state.batcher.run()),
        asyncio.create_task(report_gpu_metrics()),
    ]
    app.state.ready = True
    yield                                                 # ② 服务运行中
    app.state.ready = False
    for t in tasks:
        t.cancel()                                        # ③ 请求已经处理完，停掉后台任务
    await asyncio.gather(*tasks, return_exceptions=True)  # ④ 等它们清理完
    infer_pool.shutdown(wait=True)                        # ⑤ 最后关线程池


app = FastAPI(lifespan=lifespan)


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/readyz")
async def readyz(request: Request):
    if not getattr(request.app.state, "ready", False):
        raise HTTPException(503, "loading")
    return {"status": "ready"}
```

uvicorn 收到 SIGTERM 后依次做三件事：

1. 停止接受新连接；
2. 等正在处理的请求完成，最多等 `--timeout-graceful-shutdown` 秒，默认一直等；
3. 执行 `lifespan` 里 `yield` 之后的代码。

所以走到 ③ 时请求都已经结束，可以放心停掉攒批任务。如果先停攒批任务，还在等结果的请求就全部失败。

**时间要对得上**：Kubernetes 的宽限时间 > uvicorn 的等待时间 > 最长的一个请求。流式生成可能要一两分钟，默认的 30 秒不够。

> [!NOTE] 停止分配流量需要一点时间
> 容器收到 SIGTERM 的同时，Kubernetes 才开始把它从服务列表里移除，这几秒内仍可能有新请求进来。常见做法是加一个 `preStop`，先睡 5–10 秒再开始停机。

后台任务自己也要能干净地停下来：

```python title="周期上报：sleep 放在循环末尾，不要放进 finally"
async def report_gpu_metrics() -> None:
    while True:
        try:
            await publish_metrics(await collect_gpu_metrics())
        except Exception:                                 # 上报失败不影响主服务
            logger.exception("report metrics failed")
        await asyncio.sleep(5)
```

如果把 `sleep(5)` 写进 `finally`，采集途中被取消时，`finally` 还会再睡 5 秒，停机跟着多等 5 秒。

## 八、定位瓶颈

> **开头的网关每秒 200 个请求时 p99 为 8 秒、GPU 利用率只有 30%，怎么一步步找到原因？[^q3]**

分三步，每一步缩小一次范围：

1. **拆延迟**：把一个请求的耗时拆成段，看负载上来时是哪一段在涨（第 2 节）。
2. **看资源**：看那一段用的资源满了没有（第 3–6 节）。
3. **看栈**：用 py-spy 或 asyncio 调试模式，找到是哪段代码。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：定位瓶颈的三步：拆延迟找到涨的段，看该段资源的读数，再看栈确认是哪段代码
flowchart TB
    SYM["<b>症状</b><br/>• p99 上涨<br/>• 吞吐上不去"] --> SEG["<b>拆延迟（第 2 节）</b><br/>• 各段分别计时<br/>• 看负载上来时哪段在涨"]
    SEG --> Q{"涨的是哪一段？"}
    Q -- "预处理、后处理" --> CPU["<b>CPU 与 GIL（第 3 节）</b><br/>• 进程 CPU 是否顶在一个核<br/>• py-spy top 的 GIL% 与 Active%"]
    Q -- "所有段一起涨" --> LOOP["<b>事件循环（第 4 节）</b><br/>• 心跳协程测延迟<br/>• 调试模式的慢回调警告"]
    Q -- "排队、GPU 执行" --> GPU["<b>GPU（第 5 节）</b><br/>• utilization.gpu<br/>• kernel 之间的空隙"]
    Q -- "网络发送、下游调用" --> NET["<b>网络与下游（第 6 节）</b><br/>• 下游自己的延迟<br/>• 拿到连接前的等待"]
    CPU & LOOP & GPU & NET --> STK["<b>看栈确认</b><br/>• py-spy dump / top / record<br/>• 定位到函数，再按第二章选模型"]
```

### 1. 六种情形各自的信号

| 情形 | 延迟里涨的段 | 资源读数 | 改法 |
| :--- | :--- | :--- | :--- |
| 纯 Python 计算占满 GIL | 预处理、后处理，以及它们前面的排队 | 进程 CPU 约 100%（一个核），加线程不涨 | 进程池 |
| 事件循环被同步调用占住 | 所有段一起多出同一段时间 | 循环延迟到秒级 | 异步库、`to_thread` |
| GPU 算力满 | GPU 执行和排队 | `utilization.gpu` 接近 100% | 攒批、加 GPU |
| GPU 在等 CPU | 排队涨，GPU 执行本身不长 | `utilization.gpu` 低，CPU 有一个核满 | 把 CPU 计算移出推理线程所在的进程 |
| 网络 | 网络发送 | 网卡接近上限，CPU、GPU 都闲 | 减少传输量 |
| 外部服务 | 下游调用 | 本进程都闲 | 超时、降级，或放宽自己的并发上限 |

Table: 六种瓶颈情形的信号与对应的改法

第一行和第四行常常一起出现：纯 Python 计算占着 GIL，推理线程拿不到 GIL 去提交下一批计算，GPU 就空着。

### 2. 把一个请求的延迟拆成段

总延迟是几段加起来的，每一段对应一种资源：

| 段 | 花在哪里 | 对应的资源 |
| :--- | :--- | :--- |
| 排队 | 等前面的请求 | 反映它后面最慢的那一段 |
| 预处理、后处理 | 文本清洗、JSON 拼装 | CPU，受 GIL 约束 |
| 主机与 GPU 之间拷贝 | `.to("cuda")`、`.cpu()` | PCIe |
| GPU 执行 | kernel | GPU |
| 网络发送 | 写回客户端 | 网络 |
| 下游调用 | 等别的服务 | 外部服务 |

Table: 延迟各段与对应的资源

同一个请求在低负载和高负载下的分段对比，一眼就能看出是谁在涨：

![同一个请求在低负载和高负载下的分段耗时（示意）](/img/in-post/python-concurrency-combining-models-into-an-inference-service-latency-waterfall.svg)

GPU 段从 120 ms 到 125 ms，几乎没变，所以换更快的 GPU 没有用。涨的是预处理，以及它造成的排队。

在请求协程里逐段打点，写进各自的直方图：

```python title="请求协程按段打点"
import time


class Laps:
    """一个请求的分段计时：每调一次 lap，记下距上一次打点的秒数。"""

    def __init__(self) -> None:
        self.last = time.perf_counter()
        self.segs: dict[str, float] = {}

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.segs[name] = now - self.last
        self.last = now


async def handle(req: dict) -> dict:
    laps = Laps()
    ids = await preprocess(req)          # tokenize、拼装输入
    laps.lap("preprocess")
    out = await batcher.submit(ids)      # 第三章的 BatchProcessor：排队 + 攒批 + 推理
    laps.lap("queue_and_infer")
    body = postprocess(out)
    laps.lap("postprocess")
    observe(laps.segs)
    return body
```

`batcher.submit` 是第三章的攒批器，`preprocess` 内部把计算交给进程池，`observe` 是指标库的写入函数。读这些数时注意两点：

- **每一段都包含「结果好了、但循环还没来得及恢复它」的时间。** 循环被堵 3 秒，每个请求正在等的那一段都会多 3 秒。所以「所有段一起涨」指向事件循环。
- **`queue_and_infer` 还要再拆开**：入队时记下时刻，取出时一减就是排队时间；GPU 时间要用下面的办法量。

> [!NOTE] GPU 段不能用 time.perf_counter 包住 model() 来量
> `model(x)` 只是提交计算，返回时 GPU 可能还没算完，量到的是提交的时间。要用一对 CUDA 事件：
>
> ```python
> start = torch.cuda.Event(enable_timing=True)
> done = torch.cuda.Event(enable_timing=True)
> start.record()
> output = model(gpu_inputs)
> done.record()
> done.synchronize()                    # 等到 done 之前的计算都完成
> gpu_ms = start.elapsed_time(done)     # 两个事件之间的毫秒数
> ```

### 3. CPU 与 GIL

纯 Python 计算成为瓶颈时，进程的 CPU 停在 100% 左右，也就是一个核，开多少线程都不变。用 [py-spy](https://github.com/benfred/py-spy/tree/v0.4.1) 确认，它从进程外面读取线程栈，不用改代码也不用重启：

```bash title="py-spy 实时查看网关进程的热点"
py-spy top --pid 12345
```

`top` 的表头有一行 `GIL: …%, Active: …%, Threads: …`（`src/console_viewer.rs`）：

- **GIL%**：采样时刻有线程持有 GIL 的比例。同一时刻最多一个线程持有，所以不超过 100%。
- **Active%**：各线程处于运行状态的采样按线程累加，几个线程同时在跑时会超过 100%。

| GIL% | Active% | 读法 |
| :--- | :--- | :--- |
| 接近 100% | 不比 GIL% 高多少 | 一个线程在跑 Python，其余在等 GIL：纯 Python 计算瓶颈，加线程没用 |
| 低 | 远超 100% | 多个线程在跑但不持 GIL：释放 GIL 的原生代码（NumPy、torch 算子）在并行 |
| 低 | 低 | 线程大多在睡：在等 I/O、锁或队列，看第 4、6 节 |

Table: py-spy top 的 GIL% 与 Active% 的读法

`py-spy dump`、`record` 的用法和容器里需要的权限，见《测试与调试（下）》的[「卡住了」](/python-testing-and-debugging-from-symptom-to-a-line-of-code.html#五卡住了每个线程停在哪一行)和[「变慢了」](/python-testing-and-debugging-from-symptom-to-a-line-of-code.html#六变慢了时间花在哪里)两章。

### 4. 事件循环延迟

[《（中）》的「怎么发现循环被堵」一节](/python-concurrency-asyncio.html#2-怎么发现循环被堵)给了一个心跳协程：睡 0.5 秒，醒来看实际过了多久，多出来的就是延迟。它为什么能量出循环被堵了多久？

`asyncio.sleep(0.5)` 把一个 0.5 秒后到点的定时器放进循环的定时器堆里。到点只是一个时刻，要等线程回到循环，才会把它取出来执行。线程被一个同步调用占住时，到点的定时器、已经到达的网络数据都没人处理：

![同步调用占住事件循环线程时心跳定时器的迟到](/img/in-post/python-concurrency-combining-models-into-an-inference-service-loop-lag-timeline.svg)

- 心跳应在 0.5 秒醒来，线程 3.2 秒才回到循环，延迟是 3.2 − 0.5 = 2.7 秒。
- 请求 B 的响应 0.6 秒就到了，也要等到 3.2 秒才被处理，这就是所有段一起涨的原因。

延迟只说明循环被占住了，没有说是谁。开发环境用 `debug=True`，警告里会写出协程名；线上用 `py-spy dump` 看事件循环线程的栈：停在 `socket.recv`、`ssl` 里的是同步 I/O，停在自己的函数里的是同步计算。

### 5. GPU：在算还是在等 CPU

`nvidia-smi` 的 GPU 利用率（`utilization.gpu`）的定义是：过去一个采样周期里，有一个或多个 kernel 在 GPU 上执行的时间比例，采样周期在 1/6 秒到 1 秒之间，因产品而异（[nvidia-smi 文档](https://docs.nvidia.com/deploy/nvidia-smi/index.html)）。由此得出两点：

- 30% 表示 70% 的时间一个 kernel 都没在跑，不是「70% 的 SM 空着」：GPU 在等下一批工作。
- 100% 也不表示算力用满：只要有一个 kernel 在跑就算，哪怕它只占了几个 SM。

```bash title="每秒打印一次 GPU 利用率与显存"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 1
```

利用率低时，要看 GPU 空着的那段时间 CPU 在干什么。`torch.profiler` 同时录 CPU 和 GPU 两条时间线：

```python title="用 torch.profiler 录几批推理的 CPU 与 GPU 时间线"
from torch.profiler import ProfilerActivity, profile

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for batch in batches[:5]:
        run_batch(batch)
prof.export_chrome_trace("trace.json")   # 用 ui.perfetto.dev 打开
```

| GPU 那一行 | CPU 那一行 | 结论 |
| :--- | :--- | :--- |
| kernel 首尾相接 | 提交完就在等 | GPU 算力瓶颈：调 batch、换更快的 kernel |
| kernel 之间有空隙 | 空隙里在跑 Python（预处理、拼 batch） | GPU 等 CPU：把这段 CPU 工作移出推理路径 |
| kernel 之间有空隙 | 空隙里没有事 | 推理线程在等新请求：瓶颈在推理线程之前，回到第 2 节看排队段 |

Table: torch.profiler 时间线的三种读法

profiler 只记录它所在进程的 Python 调用。预处理放在进程池里时，要在 worker 进程里另外录。

### 6. 网络与外部服务：在等谁

CPU、GPU 都不满，循环延迟也正常，请求却慢，多半在等外面。这时要区分是**下游慢**，还是**自己设的上限太小**：连接池只有 10 个，第 11 个请求就得等前面的用完，而下游其实很空闲。

把下游调用再拆成两段计时：拿到连接或名额之前等了多久，发出请求之后等了多久。

| 下游自己的延迟 | 拿到连接之前的等待 | 结论 |
| :--- | :--- | :--- |
| 涨 | 不涨 | 下游慢：设超时，必要时降级 |
| 不涨 | 涨 | 自己的上限太小：调大连接池、`Semaphore` 或 `max_workers` |
| 不涨 | 不涨 | 不在这一段，回到第 2 节看别的段 |

Table: 下游慢与自身上限太小的区分

只量一个总数，前两种情况看起来一模一样。

网络本身成为瓶颈，常见于传大张量：网络发送段涨，网卡接近上限。这时加并发没有用，要减少传输量。

### 7. 用开头的网关走一遍

1. **先看延迟分段**：GPU 段几乎没变，预处理段从 40 ms 涨到 800 ms，排队涨到 7 秒。问题在预处理。
2. **再看 GPU**：`utilization.gpu` 30%，说明七成时间没有计算在跑。用 `torch.profiler` 看，空隙里 CPU 在跑文本清洗：GPU 在等 CPU。
3. **看 GIL**：py-spy top 的 GIL% 接近 100%，热点是文本清洗和 JSON 拼装。32 个线程同一时刻只有一个在跑。
4. **处理偶发的卡顿**：所有段偶尔同时多出约 3 秒，心跳也报出秒级延迟，`py-spy dump` 显示循环线程停在 `requests.get` 的 `socket.recv` 上。

| 原因 | 改法 |
| :--- | :--- |
| 纯 Python 预处理占满 GIL | 只把预处理交给进程池，模型仍只加载一份 |
| 协程里调用了 `requests.get` | 换成 `httpx.AsyncClient`，或用 `to_thread` |
| 队列没有上限 | `max_queue=100`，满了返回 429 |

Table: 开头的网关查出的三个原因与改法

改完一处就重新测一次分段延迟。解决了预处理，瓶颈会转移到下一段。

## 九、本文小结

回到开头的三个问题：

- **怎么拼成一个服务**：asyncio 收发请求并攒批，进程池做纯 Python 预处理，一个专用线程等 GPU，中间用有界队列和 Future 连接。
- **过载时怎么稳住**：每一处都设上限，队列满了立即拒绝。目标是保住处理能力以内的请求，不是让所有请求都成功。
- **变慢时先看什么**：先拆延迟，找到在涨的那一段，再看它用的资源，最后看栈。

**落地顺序**：

1. 按时间花在等待还是计算，给每一段选好模型。
2. 推理放进专用线程，前面加攒批器。
3. 定下队列长度、超时、并发数，满了返回 429。
4. 写好 `lifespan`、三种探针和停机宽限时间。
5. 上线前就加好分段计时和心跳协程，不要等变慢了再补。

### 并发三篇合起来

三篇共同的问题是：**算力空着，请求却在排队，怎样让一个网关同时照看很多请求，又不被其中某一段拖住？** 跟着这个网关走一遍：

1. **先分清时间花在等待上，还是花在计算上。** GIL 在等待时会让出来，在计算时只轮流交接，所以多开线程救不了纯 Python 的预处理（上篇[第二章](/python-concurrency-threads-and-processes.html#二并发并行与-gil)）。
2. **计算交给进程池。** 只交预处理这一段，模型不跟着复制（上篇[第五章](/python-concurrency-threads-and-processes.html#五进程启动与数据)）。
3. **等待交给事件循环。** 几千个请求都在等网络，用一个线程照看就够了（中篇[第三章](/python-concurrency-asyncio.html#三future-与事件循环)）。
4. **不让任何一段堵住循环。** 同步 SDK 用 `to_thread`（中篇[第四章](/python-concurrency-asyncio.html#四阻塞代码放到哪里)），等 GPU 用一个专用的推理线程（[第五章](#五事件循环之外推理线程与-gpu)）。
5. **各段用有界队列和 Future 连起来，超过上限就拒绝。** 这样过载时处理能力以内的请求仍然能完成（[第三章](#三异步批处理用-queue-和-future-攒批)、[第六章](#六过载时怎么稳住有界队列与信号量)）。
6. **还是慢，就先拆延迟。** 找到在涨的那一段，再回到第 1 步，问它在等待还是在计算（[第八章](#八定位瓶颈)）。

网关的三个故障，最后各对应一处改动：预处理进了进程池，`requests.get` 换成异步客户端或 `to_thread`，队列加了上限。

配套代码：取消、超时与关闭行为的验证脚本在 [ai-learning-labs/python-for-ai-infra/03-concurrency](https://github.com/arganzheng/ai-learning-labs/tree/main/python-for-ai-infra/03-concurrency)。

## 十、自测

1. 一个请求要做三件事：纯 Python 文本清洗、调一个只有同步接口的鉴权 SDK、GPU 推理。各用什么？

   <details markdown="1"><summary>答案</summary>

   文本清洗用进程池；鉴权 SDK 用 `asyncio.to_thread`；GPU 推理用一个专用线程，前面加攒批。请求的收发由 asyncio 负责。

   </details>

2. 每批最多 4 个、最多等 10 ms、推理 8 ms。请求在 0、2、3 ms 到达，之后没有新请求。它们什么时候完成？

   <details markdown="1"><summary>答案</summary>

   18 ms。第一个在 0 ms 到达，等到 10 ms 只凑了 3 个，到点发出，推理 8 ms。

   </details>

3. 攒批器给 Future 写结果之前，为什么要先查 `future.done()`？

   <details markdown="1"><summary>答案</summary>

   调用方可能已经超时，它的 Future 是已取消状态，再 `set_result` 会抛 `InvalidStateError`，同一批里后面的请求也拿不到结果。

   </details>

4. 用异步生成器返回 vLLM 的输出，客户端读得慢，GPU 会跟着慢下来吗？

   <details markdown="1"><summary>答案</summary>

   不会。生成的动作不在生成器里，引擎按自己的节奏运行。vLLM 把没取走的增量合并成一份，客户端下次一起拿走。

   </details>

5. 一批 16 个、推理 80 ms，希望排队不超过 1 秒。队列长度设多少？

   <details markdown="1"><summary>答案</summary>

   每秒处理 16 ÷ 0.08 = 200 个，排队 1 秒就是 200 个，队列设 200，满了返回 429。

   </details>

6. worker 自己加载一个 14 GB 的模型，`--workers 4` 在一张 24 GB 的卡上会怎样？

   <details markdown="1"><summary>答案</summary>

   每个 worker 是独立的进程，各加载一份，光权重就要 56 GB，放不下。要么用 1 个 worker，要么把推理引擎独立成一个进程，API worker 只做转发。

   </details>

7. `nvidia-smi` 显示 GPU 利用率 30%，能说明 70% 的计算单元空着吗？下一步看什么？

   <details markdown="1"><summary>答案</summary>

   不能。它是采样周期内有计算在跑的时间比例，30% 表示七成时间没有任何计算在跑。下一步用 `torch.profiler` 看空隙里 CPU 在做什么：在跑 Python 就是 GPU 等 CPU；什么都没跑就是推理线程在等新请求，回去看排队段。

   </details>

[^q0]: asyncio 负责收发请求和攒批，进程池做纯 Python 预处理，只有同步接口的 SDK 放进线程池，GPU 推理由一个专用线程提交并等待。各段用有界队列和 Future 连接。详见[第二章](#二三种模型怎么选)至[第五章](#五事件循环之外推理线程与-gpu)。
[^q1]: 给队列、并发数、超时都设上限，队列长度按「每秒处理量 × 允许排队的秒数」算，满了立即返回 429。不设上限时，积压的请求会占满内存，并让所有请求都超时。详见[第六章](#六过载时怎么稳住有界队列与信号量)。
[^q2]: 先把一个请求的延迟拆成排队、预处理、GPU、网络、下游几段，看负载上来时哪一段在涨，再看那一段用的资源满了没有，最后看栈找到代码。详见[第八章](#八定位瓶颈)。
[^q3]: 分段计时显示 GPU 段几乎不变，预处理和排队在涨；GPU 利用率 30% 说明它大部分时间在等；py-spy 的 GIL% 接近 100%，热点是文本清洗和 JSON 拼装，所以是纯 Python 预处理占满了 GIL，应移到进程池。偶发的整体卡顿来自协程里同步的 `requests.get`，应换成异步客户端或 `to_thread`。详见[第八章第 7 节](#7-用开头的网关走一遍)。
