---
layout: post
series: communication-and-interconnect
title: "通信与互联（05）：PyTorch 的通信栈——ProcessGroupNCCL、stream 语义与计算通信重叠"
subtitle: "PyTorch's Communication Stack: ProcessGroupNCCL, Stream Semantics, and Compute-Communication Overlap"
tags: [NCCL, RDMA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：源码升到 PyTorch 2.16.0、NCCL 2.32.3、vLLM 0.35.0。`nccl` 后端换成 `c10d/nccl2/` 的实现，变了的结论有：communicator 在建组时就创建；`*_coalesced` 不再省 kernel launch；超时后由发现它的 rank 自己写 dump，再以 SIGABRT 退出，没有跨 rank 广播，也没有 heartbeat 线程。

[《NCCL 架构：拓扑探测、channel、算法与协议》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)沿着 `ncclAllReduce` 走完了 NCCL 内部的全部路径：bootstrap、拓扑探测、ring/tree 搜索、transport 建连、调优表、enqueue、一个 kernel 里 nChannels 个 block 各跑一条环，跨机时由 proxy 线程替 GPU 驱动网卡。那一篇的结论可以压缩成一句话：**NCCL 是一个把集合通信编译成 CUDA kernel 的库，`ncclAllReduce(sendbuf, recvbuf, count, dtype, op, comm, stream)` 的最后一个参数决定了这个 kernel 排进哪条队列**。这一篇就从这最后一个参数开始。

绝大多数人不直接调 NCCL，而是写 `dist.all_reduce(t)`。这一行 Python 与 `ncclAllReduce` 之间隔着 PyTorch 的 c10d 层：`distributed_c10d.py` → `ProcessGroup` → `Backend` → `ProcessGroupNCCL`。这一层做的事情不多，但每一件都直接决定性能与正确性：communicator 什么时候创建、NCCL kernel 排到哪条 stream、返回的 `Work` 对象里存了什么、`wait()` 等的是谁、输入 tensor 在通信结束前会不会被 Caching Allocator 回收、超时由谁发现、发现之后做什么。这些机制在文档里各有一两句话，但要把"重叠为什么没发生"、"为什么 hang 到 10 分钟才报错"这类问题解释清楚，只能去读 `ProcessGroupNCCL` 的源码。

本篇只讲通信层的视角。DDP 的 bucket 怎么划、FSDP 怎么分片、流水线怎么排 micro-batch，都不在范围内——它们决定"发什么、发多大、什么时候发"，本篇讨论的是"发出去之后 PyTorch 与 GPU 之间发生了什么"。DDP 的 bucket 会作为例子出现一次，用来说明合并小消息为什么能把[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)的 α-β 模型里的延迟项变成带宽项。

总纲给本篇的核心问题是：

> **`work = dist.all_reduce(t, async_op=True)` 返回时，通信开始了吗？[^q0] `work.wait()` 返回时，通信完成了吗？[^q1] 在此期间修改 `t` 会发生什么？[^q2]**

三个问题的标准答案都是"不一定"，但"不一定"不是可操作的答案。本篇要用 stream 与 event 把它们换成精确的陈述：哪条 stream 上排了什么、哪个 event 被谁等待、CPU 在哪一行真的停下来。

依照系列惯例，本文的性能数字要么是可推导的理论值（标称带宽、α-β 模型），要么是"通常能达到"的区间，均标注"非实测"；带宽数字每次出现都区分"单向"与"双向合计"。源码以 PyTorch 2.16.0（v2.16.0）为准，`ProcessGroupNCCL` 指 `torch/csrc/distributed/c10d/nccl2/` 下的实现；NCCL 以它固定的 2.32.3 为准，vLLM 的对照部分以 v0.35.0 为准。c10d 这一层在 2.x 各版本之间改动不小，在 2.14 及更早的版本上读到的类名和线程会与本文不同。

## 一、总览：从 `dist.all_reduce` 到 `ncclAllReduce` 的四层

本篇沿着一次 `dist.all_reduce` 走：第二、三章是调用到达 `ProcessGroupNCCL` 之前要建好的分层与对象，第四章是它在 stream 上做了什么，核心问题在那里回答；第五、六章是 kernel 排出去之后输入 tensor 何时能回收、通信能不能与计算重叠，第七章是 `torch.compile` 用的另一套入口，第八章是出错与超时，第九章换掉后端做对照。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一次 dist.all_reduce 先经 c10d 分层到 ProcessGroupNCCL，再看它在 stream 上的排法，以及之后的 tensor 回收、重叠、编译入口、超时与其他后端
flowchart TB
    subgraph PRE["调用到达之前要建好的（第二、三章）"]
        direction TB
        A["<b>c10d 的分层（第二章）</b><br/>• init_process_group 与 Store<br/>• ncclUniqueId 经 Store 分发<br/>• new_group 与 ncclCommSplit"]
        B["<b>ProcessGroupNCCL 的对象模型（第三章）</b><br/>• 一个组一个 communicator，建组时就建好<br/>• WorkNCCL 的起止 event 与状态<br/>• 内部 stream 从全局池借来"]
        A -->|"调用到达 ProcessGroupNCCL"| B
    end
    C["<b>stream 语义（第四章）</b><br/>• all_reduce 的七步<br/>• 同步模式排在当前 stream，异步模式排在内部 stream<br/>• wait() 等的是 event，CPU 何时真的阻塞"]
    subgraph POST["kernel 排出去之后（第五、六章）"]
        direction TB
        D["<b>输入 tensor 的生命周期（第五章）</b><br/>• Caching Allocator 跨 stream 回收的危险<br/>• recordStream 换成 InputTensorShelf"]
        E["<b>计算通信重叠（第六章）</b><br/>• GPU 上并发的条件与重叠杀手<br/>• profiler 里怎么看<br/>• 合并小消息与 DDP bucket"]
        D -->|"回收安全了，再看能不能与计算并行"| E
    end
    F["<b>函数式集合通信（第七章）</b><br/>• AsyncCollectiveTensor 与 wait_tensor<br/>• torch.compile 重排通信"]
    G["<b>错误处理与超时（第八章）</b><br/>• watchdog 每 1 s 查一遍 work<br/>• abort hook 写 Flight Recorder<br/>• 超时后的四种处置"]
    H["<b>对照（第九章）</b><br/>• Gloo、UCC<br/>• vLLM 的 PyNccl<br/>• 对称内存"]
    B -->|"对象在一次调用里怎么配合"| C
    C -->|"kernel 还没跑完，输入能不能回收"| D
    E -->|"由编译器而不是用户来排通信"| F
    C -->|"work 交给 watchdog 之后"| G
    A -->|"换掉 Backend 这一层"| H
    classDef pre fill:#f5f5f5,stroke:#616161;
    classDef core fill:#e3f2fd,stroke:#1565c0;
    classDef post fill:#e8f5e9,stroke:#2e7d32;
    classDef comp fill:#f3e5f5,stroke:#7b1fa2;
    classDef err fill:#fff3e0,stroke:#ef6c00;
    classDef alt fill:#fff8e1,stroke:#f9a825;
    class A,B pre;
    class C core;
    class D,E post;
    class F comp;
    class G err;
    class H alt;
```

**说明**：

- **c10d 的分层**：Python、`ProcessGroup`、`Backend`、`ProcessGroupNCCL` 四层各决定一件事，Store 在控制面上把 `ncclUniqueId` 发给所有 rank（[第二章](#二c10d-的分层python--processgroup--backend--processgroupnccl)）。
- **对象模型**：communicator、内部 stream、event 每个 process group 只建一次，之后每次调用复用（[第三章](#三processgroupnccl-的对象模型)）。
- **stream 语义**：`async_op` 决定 kernel 排在哪条 stream、要不要两次 event 同步，「通信开始了吗、完成了吗」的答案都落在这里（[第四章](#四stream-语义一次-all_reduce-的-streamevent-之舞)）。
- **输入 tensor 的生命周期**：通信 stream 还在读的块，不能被计算 stream 上的分配复用，`WorkNCCL` 用多持有一份引用的办法解决（[第五章](#五输入-tensor-的生命周期与-caching-allocator)）。
- **计算通信重叠**：异步模式只是让两条 stream 有机会并行，真正重叠还要 SM、依赖和调用顺序都允许（[第六章](#六async_optrue-与计算通信重叠)）。
- **函数式集合通信**：通信返回一个 tensor 而不是 `Work`，编译器才能把它当成图里的节点来移动（[第七章](#七函数式集合通信与-torchcompile)）。
- **错误处理与超时**：GPU 上的 kernel 自己不会超时，计时和处置都在 watchdog 线程里（[第八章](#八错误处理与超时watchdog-与-abort-hook)）。
- **对照**：其他后端在同样几个问题上的不同答案，反过来说明 `ProcessGroupNCCL` 每个设计是为了什么（[第九章](#九对照gloouccpynccl-与对称内存)）。

### 1. 一次调用穿过的层次

![dist.all_reduce 一次调用穿过的层次](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-call-layers.svg)

每一层只决定一件事：

- **Python `dist.all_reduce`**（`torch/distributed/distributed_c10d.py`）：组装 `AllreduceOptions{reduceOp, asyncOp}`，并在 `async_op=False` 时替用户调一次 `work.wait()`。进程组、Store、rendezvous 都在这一层建起来，见[第二章](#二c10d-的分层python--processgroup--backend--processgroupnccl)。
- **`ProcessGroup`**（`ProcessGroup.hpp`）：不是后端，是按 tensor 的 device 类型路由的外壳。它经 dispatcher 查 `c10d::allreduce_` 算子，所以集合通信是 dispatcher 里的一等算子，autograd、profiler、`torch.compile` 才能看见它（[第二章](#二c10d-的分层python--processgroup--backend--processgroupnccl)、[第七章](#七函数式集合通信与-torchcompile)）。
- **`Backend`**（`Backend.hpp`）：一组虚函数加能力查询（`supportsCoalescing`、`supportsSplitting`）。换后端只换这一层的实现，用户代码不动，见[第九章](#九对照gloouccpynccl-与对称内存)。
- **`ProcessGroupNCCL::all_reduce`**（`nccl2/ProcessGroupNCCL.cpp`）：本篇的主角，也是全部机制所在。communicator 从哪来（[第三章](#三processgroupnccl-的对象模型)）、kernel 排到哪条 stream、谁等谁的 event（[第四章](#四stream-语义一次-all_reduce-的-streamevent-之舞)）、输入 tensor 什么时候才能被回收（[第五章](#五输入-tensor-的生命周期与-caching-allocator)）、这条 stream 能不能与计算并行（[第六章](#六async_optrue-与计算通信重叠)）、超时由谁发现（[第八章](#八错误处理与超时watchdog-与-abort-hook)），都由它的七步决定。
- **NCCL**：`ncclAllReduce` 之后的 enqueue、kernel、proxy 线程属于[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)。本篇只关心最后一个参数 `stream` 把 kernel 排进了哪条队列。

`ProcessGroupNCCL::all_reduce` 里的 7 步：

1. `checkInitialized`、`checkAndAbortIfTimedOutOrError`：communicator 建好了吗，之前的 work 有没有超时或出错
2. `getOperationStream(async_op)`：选 stream；`async_op=True` 时顺带让内部 stream 等当前 stream 的 event
3. `createWork`：创建 `WorkNCCL`，`async_op=True` 时把输入 tensor 放进它的 shelf
4. `recordStart`：在选中的 stream 上 record start event
5. `ncclAllReduce(..., nccl_comm_, stream)`
6. `recordEnd`：在同一条 stream 上 record end event
7. `enqueueWork`：把 work 的状态交给 watchdog 线程监视

七步全部是 host 侧的异步操作：没有一步会等待 GPU。communicator 不在这条热路径上创建，建组时就建好了。第 7 步把 work 的状态放进 `WorkNCCLQueue`，由一条独立线程每 1 s 检查一次，这是超时与异步错误检测的基础。

### 2. 两条 stream、两个 event、一个 Work

![async_op=True 时两条 stream、两个 event 与一个 Work](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-async-streams-events.svg)

三件事各自独立：**NCCL stream 等当前 stream**（保证输入已算好）、**当前 stream 等 NCCL stream**（保证输出被用前已归约完）、**CPU 不等任何人**（除非显式配置）。所谓"异步"就是第三件事；所谓"重叠"就是两条 stream 之间没有依赖的那一段时间里 GPU 同时跑两个 kernel。

图里这几个名字分属四个很不一样的世界：Python 对象、host 侧的 C++ 成员、设备上的队列与 event、另一条线程手里的状态。"`async_op=True` 返回后 `t` 能不能释放"这类问题之所以难答，就是因为同一次 all_reduce 牵着的这些东西生命周期各不相同：

| 对象 | 谁创建 | 活在哪 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| `ProcessGroup` / `ProcessGroupNCCL` | `init_process_group` / `new_group` 调 `_new_process_group_helper` | host C++ 对象，Python 持引用 | 到 `destroy_process_group()` 或进程退出 | 用户 Python 代码（`dist.group.WORLD`、`new_group` 的返回值） |
| `nccl_comm_`（`ncclComm_t`） | 建组时绑定设备就创建：`setBoundDeviceId` → `ensureInitialized` → `init`<br/>`Options.lazy_init` 为真时推迟到第一次操作 | host 侧是个句柄<br/>真正的 channel buffer、建好的连接在设备和网卡上 | 每个 PG 只有一个，直到 `shutdown()` / `abort()` / PG 析构 | 只有 `ProcessGroupNCCL` 自己 |
| 内部 stream `internal_stream_` | `initNcclResources` 调 `at::cuda::getStreamFromPool` | host 侧句柄 + 设备上一条队列 | stream 本身属于每设备、每优先级 32 条的全局池（`c10/cuda/CUDAStream.cpp` 的 `kStreamsPerPool = 1 << 5`），进程内创建一次、round-robin 发放、从不销毁；PG 只是借用其中一条 | `ProcessGroupNCCL`；用户在 profiler 里按 stream 行看到它 |
| `dependency_event_` | `initNcclResources`，`cudaEventDisableTiming` | 设备上的 event，host 持句柄 | 每个 PG 一个，**每次异步集合通信复用同一个**（record 再 block） | 只在 `getOperationStream()` 内部用 |
| `WorkNCCL` | 每次调用 `createWork` | host C++；作为 `Work` 返回给 Python | 用户手上那份活到引用归零；它的 `State` 与 shelf 是 `shared_ptr`，`WorkNCCLQueue` 里另有一份引用，完成后由 watchdog 或下一次集合通信出队 | 用户（`work.wait()` / `work.is_completed()`）与 watchdog 线程 |
| start / end event | `WorkNCCL::State` 构造时从 `NCCLEventPool` 借，两个都一定创建 | 设备上的 event | 与 `State` 同寿，析构时还回池子<br/>`TORCH_NCCL_CUDA_EVENT_CACHE`（默认开）控制池子是否复用 | `wait()`（`block(current_stream)`）与 `checkStatus()`（`query()`） |
| 输入 / 输出 tensor 的 allocator block | 用户代码分配，块归 CUDA Caching Allocator，记在"分配它的那条 stream"名下 | 设备显存 | `async_op=True` 时输入放进 `InputTensorShelf`，`wait()` 里清空；用户不 `wait()`，完成后由下一次集合通信清空<br/>输出由用户手里的 `work.outputs_` 持有 | 用户的 Python 引用 + `WorkNCCL` 与队列共享的 shelf |
| `TCPStore` | `init_process_group` 的 rendezvous：rank 0 起 server，其余做 client | host 侧的 key-value 服务，只在控制面 | 与 PG 同在，整个训练期间 | 所有 rank 的 c10d 代码；Python 侧也能直接拿到 `store` |
| watchdog 线程 | `initNcclResources` 起 `timeout_thread_` | 本进程的一条 host 线程，**每个 PG 一条** | 到 `shutdown_` 被置位（`shutdown()`、`abort()` 或析构） | 自己读 `WorkNCCLQueue` 与 communicator 的异步错误；用户只能从 C++ 栈里的 `timeoutWatchdog` 认出它 |

Table: 一次 all_reduce 牵着的对象：谁创建、活在哪、活多久、谁能看见

这张表的行分三组，分别对应后面三章：

1. **上面四行每个 process group 只建一次、之后每次集合通信反复复用**（[第三章](#三processgroupnccl-的对象模型)）；
2. **中间三行是每次调用一份、生命周期由 event 和 `wait()` 决定的**（[第四章](#四stream-语义一次-all_reduce-的-streamevent-之舞)、[第五章](#五输入-tensor-的生命周期与-caching-allocator)）；
3. **下面两行在控制面，不碰一个字节的数据，但决定出错时你能看到什么**（[第二章](#二c10d-的分层python--processgroup--backend--processgroupnccl)、[第八章](#八错误处理与超时watchdog-与-abort-hook)）。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | c10d 的分层 | `init_process_group` 做了什么<br/>Store 与 rendezvous<br/>ncclUniqueId 如何分发<br/>`new_group` 与 ncclCommSplit |
| 三 | 对象模型 | 一个组一个 communicator，send / recv 也用它<br/>建组时创建与非阻塞初始化<br/>WorkNCCL 的两个 event 与五个状态<br/>内部 stream 从哪来 |
| 四 | stream 语义 | `all_reduce` 逐步读<br/>同步与异步两种模式<br/>`wait()` 等的是谁<br/>CPU 何时真的阻塞<br/>回答核心问题 |
| 五 | tensor 生命周期 | Caching Allocator 的跨 stream 危险<br/>recordStream 与 shelf 两种方案<br/>不调 `wait()` 会怎样 |
| 六 | 重叠 | 重叠能省多少（α-β）<br/>GPU 并发的硬件条件<br/>重叠杀手清单<br/>profiler 里怎么看<br/>合并与 DDP bucket 的账 |
| 七 | 函数式集合通信 | AsyncCollectiveTensor 与 `wait_tensor`<br/>WorkRegistry<br/>`torch.compile` 如何重排通信 |
| 八 | 错误处理与超时 | watchdog 每 1 s 做什么<br/>超时后的四种处置<br/>哪些 rank 会留下 dump<br/>timeout 参数到底约束什么 |
| 九 | 对照 | Gloo、UCC、vLLM 的 PyNccl；对称内存与 NCCL 的关系 |
| 十 | 小结 | 要点、检查项、源码位置、comm-probe 的 `overlap_bench.py` |
| 十一 | 自测 | 5 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、c10d 的分层：Python → ProcessGroup → Backend → ProcessGroupNCCL

### 1. `init_process_group` 做了什么

`torch/distributed/distributed_c10d.py` 的 `init_process_group(backend, init_method, timeout, world_size, rank, store, device_id, ...)` 做四件事：

**1、rendezvous**：如果没传 `store`，按 `init_method`（`env://`、`tcp://host:port`、`file://`）调用 `rendezvous()` 得到一个 `Store`，对 `env://` 和 `tcp://` 这就是 `TCPStore`（`torch/distributed/rendezvous.py` 的 `_create_c10d_store`），rank 0 起 server、其他 rank 做 client。得到的 store 被包一层 `PrefixStore("default_pg", store)`，让不同 process group 的 key 互不冲突。

**2、创建 ProcessGroup**：`_new_process_group_helper` 构造 C++ 的 `ProcessGroup` 对象，并按 backend 名字为它挂上一个 `Backend`。`nccl` 对应 `ProcessGroupNCCL`，它的 C++ 实现在 `torch/csrc/distributed/c10d/nccl2/`，自报的后端名是 `nccl2`，这个名字会出现在 Flight Recorder 的记录里。

**3、绑定设备并创建 communicator**：`ProcessGroupNCCL` 的构造函数只读环境变量，communicator 等到绑定设备时才建。绑哪张卡由 `_nccl2_device()` 决定，依次看：`device_id` 参数、环境变量 `LOCAL_RANK`、全局 rank 对本机 GPU 数取余。总能选出一个，所以不传 `device_id` 也会在 `init_process_group` 里走完 `setBoundDeviceId` → `ensureInitialized` → `init`：分发 uniqueId、`ncclCommInitRankConfig`、取内部 stream、起 watchdog 线程。

**4、把默认组注册到 `_world`**，后面 `dist.all_reduce(t)` 不传 `group` 时就用它。

所以 `init_process_group` 返回时，[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html#二初始化uniqueid-与-bootstrap)讲的 bootstrap 与拓扑探测已经做完，所有 rank 都到齐过一次。channel 的建连还没有：NCCL 默认 `NCCL_RUNTIME_CONNECT=1`，某个算法第一次被用到时才建它要的连接。benchmark 的 warmup 仍然必须把第一次集合通信排除在外。

![communicator 初始化落在哪一次调用里](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-init-timeline.svg)

有两个例外会推迟这一步：

- **`ProcessGroupNCCL.Options` 的 `lazy_init` 设成 `True`**：推迟到第一次操作时创建。代价是在那之前不能从它 `ncclCommSplit` 出子组。
- **`enable_reconfigure=True`**：communicator 只由 `reconfigure()` 创建，之前发起任何集合通信都会报错。这是给弹性训练换成员用的。

绑定设备还带来一条约束：这个组只接受那张卡上的 tensor，别的卡上的 tensor 会得到 `Expected tensor on cuda:0 but found tensor on cuda:1`。不用 torchrun、又没设 `LOCAL_RANK` 时，自动选出的卡可能和 `torch.cuda.set_device()` 设的不一样，这时应显式传 `device_id`。

`timeout` 参数的默认值按 backend 不同：NCCL 用 `default_pg_nccl_timeout`（C++ 的 `kProcessGroupNCCLDefaultTimeout`，10 分钟），其他 backend 用 `default_pg_timeout`（`kProcessGroupDefaultTimeout`，30 分钟）。它约束什么，第八章展开。

### 2. `ProcessGroup` 与 `Backend`：一次 allreduce 的分发路径

`torch/csrc/distributed/c10d/ProcessGroup.hpp` 里的 `ProcessGroup` 不是后端，而是一个**按 device 类型路由到 Backend 的外壳**。它的 `allreduce` 方法体不直接干活，而是通过 dispatcher 查一个算子：

```cpp title="ProcessGroup::allreduce 通过 dispatcher 查算子"
// ProcessGroup.hpp, ProcessGroup::allreduce（删节）
static auto op = c10::Dispatcher::singleton()
    .findSchemaOrThrow("c10d::allreduce_", "")
    .typed<...>();
auto work = std::get<1>(op.call(tensors, /*this*/, /*reduceOp*/, opts.sparseIndices,
                                opts.asyncOp, opts.timeout.count(), opts.config));
```

`c10d::allreduce_` 在 `Ops.cpp` 里按 device 注册了 CPU / CUDA 等多个实现，每个实现都是 `process_group->getBackend(c10::DeviceType::XXX)->allreduce(...)`。这样设计有两个目的：一个 `ProcessGroup` 可以同时挂 CPU 的 Gloo 与 CUDA 的 NCCL（`backendTypeToBackend_` / `deviceTypeToBackend_` 两张表），tensor 在哪就走哪个后端；集合通信成为 dispatcher 里的一等算子，autograd、profiler、`torch.compile` 才能看见它。

![一次 allreduce 的分发路径：CPU tensor 走 Gloo，CUDA tensor 走 NCCL](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-dispatch-path.svg)

`Ops.cpp` 的这一层还是挂钩子的地方：每个算子在调后端之前触发 pre-hook，拿到 `Work` 之后触发 post-hook。Flight Recorder 就挂在这里（`hooks/FlightRecorderHook.cpp`），所以它不需要后端配合，换一个后端也照样能记录。

`Backend.hpp` 定义了后端接口：`allreduce`、`allgather`、`send/recv`、`barrier` 等虚函数，加上能力查询 `supportsCoalescing()`、`supportsSplitting()`、`startCoalescing()/endCoalescing()`、`setTimeout()`。`ProcessGroupNCCL`、`ProcessGroupGloo`、`ProcessGroupUCC` 都继承它。

### 3. Store 与 `ncclUniqueId` 的分发

[《NCCL 架构》的「初始化：uniqueId 与 bootstrap」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#二初始化uniqueid-与-bootstrap)讲过 `ncclCommInitRank` 需要所有 rank 拿到同一个 `ncclUniqueId`（本质是 rank 0 bootstrap socket 的地址），NCCL 自己不负责把它送到其他 rank。PyTorch 用 Store 做这件事，`NCCLBootstrap::exchangeUniqueIds`：

```cpp title="exchangeUniqueIds：Store 分发 ncclUniqueId"
// nccl2/NCCLBootstrap.cpp, exchangeUniqueIds（删节）
auto store = c10::make_intrusive<::c10d::PrefixStore>(std::string(name), store_);
auto keyPrefix = fmt::format("nccl_storekey_{}", generation_);   // 第几代 communicator
for (const auto index : c10::irange(numIds)) {
  keys.push_back(numIds == 1 ? keyPrefix : fmt::format("{}_{}", keyPrefix, index));
}
const int rootIndex = detail::getRootIndex(rank_, comm_size_, numIds);
if (rootIndex >= 0) {                                 // 只有 root 写
  const ncclResult_t ncclErr = nccl_api_->getUniqueId(&uniqueId);
  store->set(keys[static_cast<size_t>(rootIndex)], vec);
}
store->wait(keys, timeout_);                          // 所有 rank 阻塞等，直到 key 都出现
auto values = store->multiGet(keys);
```

`store->wait` 是带超时的阻塞调用，用的就是这个组的 `timeout`：如果 rank 0 在 `ncclGetUniqueId` 之前就崩了，其他 rank 会在这里等满超时，报 `wait timeout after …ms, keys: …`，key 名里带着 `nccl_storekey_`。这是训练启动阶段 hang 的第一个常见位置。

规模大时一个 root 不够。`TORCH_NCCL_RANKS_PER_ROOT`（默认 128）决定每多少 rank 配一个 root：`comm_size_ > ranksPerRoot` 时，多个 root 各自 `ncclGetUniqueId`、各写一个 key，所有 rank 用 `multiGet` 一次收齐，再调 `ncclCommInitRankScalable`。多 root bootstrap 缩短的是万卡规模下 rank 0 被所有人连接的排队时间。

`TCPStore`（`TCPStore.hpp/.cpp`）本身是一个 key-value 服务，默认走 libuv（`TCPStoreOptions::useLibUV = true`），支持 `set/get/add/check/wait/multiGet`。它在 NCCL 后端里只承担两种角色：rendezvous 与 `ncclUniqueId` 分发。出错时各 rank 不经它互相通知，这一点决定了超时之后谁会留下 dump（[第八章](#八错误处理与超时watchdog-与-abort-hook)）。数据面的每个字节都不经过它。

### 4. `new_group` 与 `ncclCommSplit`

`dist.new_group(ranks)` 为子集 rank 创建新的 `ProcessGroup`，底层是一个新的 `ProcessGroupNCCL`，共享同一个 store 但用不同的 `PrefixStore` 前缀。默认组建好时已经有 communicator，所以子组默认从它分裂出来：`_get_split_source` 选中默认组，`ProcessGroupNCCL::split` 调 `ncclCommSplit(parent, color, key, &newcomm, &config)`，省掉一次经 Store 分发 uniqueId 的过程。

`ncclCommSplit` 是集合调用，父组的每个成员都得参与，不在子组里的传 `NCCL_SPLIT_NOCOLOR`（`perform_nocolor_split`）。这就是 `new_group` 要求**所有** rank 按相同顺序调用的原因：少一个 rank 调，其他人就停在 split 里。

一个组的 communicator 从哪条路来，由两个判断决定，三条路最后收口到同一处：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 325}}}%%
%% 图：创建 communicator 的三条路：ncclCommSplit、多 root scalable init、单 root 经 Store 分发
flowchart TB
    Start["<b>_new_process_group_helper</b><br/>建默认组或子组"]
    Q1{"子组，且父组后端相同、<br/>communicator 已建好？"}
    Split["<b>一、ncclCommSplit</b><br/>• split(store, ranks, opts)<br/>• color：子组里最小的 rank<br/>• key：组内下标<br/>• 父组成员都要参与<br/>• 不在子组的传 NCCL_SPLIT_NOCOLOR"]
    Q2{"组的大小超过<br/>TORCH_NCCL_RANKS_PER_ROOT（默认 128）？"}
    Many["<b>二、多 root scalable init</b><br/>• 按 ranksPerRoot 算出 root 数<br/>• getRootIndex 挑出哪些 rank 当 root<br/>• 每个 root 各自 ncclGetUniqueId<br/>• 写 key nccl_storekey_0_r<br/>• 所有 rank 用 multiGet 一次收齐<br/>• ncclCommInitRankScalable"]
    One["<b>三、单 root 经 Store 分发</b><br/>• rank 0 调 ncclGetUniqueId<br/>• 写 key nccl_storekey_0<br/>• 所有 rank 等这个 key 出现，超时即报错<br/>• ncclCommInitRankConfig"]
    Post["<b>共同的收尾 initNcclResources</b><br/>• 从 stream pool 取一条作 internal_stream_<br/>• 建一个 dependency_event_<br/>• 起 watchdog 线程"]
    Start --> Q1
    Q1 -->|"是"| Split
    Q1 -->|"否"| Q2
    Q2 -->|"是"| Many
    Q2 -->|"否"| One
    Split --> Post
    Many --> Post
    One --> Post
    classDef dec fill:#fff8e1,stroke:#f9a825;
    classDef path fill:#e3f2fd,stroke:#1565c0;
    classDef fin fill:#e8f5e9,stroke:#2e7d32;
    class Q1,Q2 dec;
    class Split,Many,One path;
    class Post fin;
```

**例子**：第二条路上的 root 怎么挑——`world_size = 1024`、`ranksPerRoot = 128` 时 `numRoots = 1024 / 128 = 8`，`getRootIndex(rank, 1024, 8)` 里 `rpr = 128`、`rmr = 0`，于是 `rank % 128 == 0` 的 rank 才是 root，也就是 rank 0、128、256、……、896 这 8 个；其余 rank 的 `rootIndex` 是 −1，只参与 `multiGet`。1024 个 rank 从只连 rank 0 变成分摊到 8 个 root，省下的是 bootstrap 阶段 rank 0 被所有人连接的排队时间。

## 三、ProcessGroupNCCL 的对象模型

### 1. 一个组一个 communicator

一个 `ProcessGroupNCCL` 对象固定对应一张卡、一个 `nccl_comm_`、一条内部 stream，集合通信与 send / recv 都用它们：

```cpp title="initNcclResources：communicator 建好之后取 stream、event，起 watchdog"
// nccl2/ProcessGroupNCCL.cpp, initNcclResources（删节）
is_high_priority_stream_ = options_c10d_->is_high_priority_stream ||
    getCvarBool(::c10d::TORCH_NCCL_HIGH_PRIORITY, false);
if (!internal_stream_) {
  internal_stream_.emplace(
      at::cuda::getStreamFromPool(is_high_priority_stream_, device_.index()));
}
if (!dependency_event_) {
  dependency_event_.emplace(cudaEventDisableTiming);
}
// ... commUserRank、commCount
if (!blocking_wait_ && !shutdown_) {
  timeout_thread_ = std::thread(&ProcessGroupNCCL::timeoutWatchdog, this);
}
```

代码按职责分在 `torch/csrc/distributed/c10d/nccl2/` 的几个文件里，读源码时按这张表找：

| 文件 | 内容 |
|---|---|
| `ProcessGroupNCCLBackend.cpp` | c10d 虚函数的入口（`allreduce`、`allreduce_coalesced`、`startCoalescing`）、绑定设备、abort hook |
| `ProcessGroupNCCL.cpp` | 每个原语的实现（`all_reduce`、`sendImpl`、`barrierImpl`）、`init`、`split`、`abortProcess` |
| `ProcessGroupNCCLUtils.cpp` | `getOperationStream`、`createWork`、`enqueueWork`、`timeoutWatchdog` |
| `WorkNCCL.cpp`、`WorkNCCLQueue.cpp` | 一次操作的状态、`wait()`、完成后的回收 |
| `NCCLBootstrap.cpp` | uniqueId 分发与 communicator 创建 |

Table: nccl2 目录下各文件的职责

**send / recv 和集合通信共用同一个 communicator、同一条内部 stream。** 好处是不用为每对 rank 另建两成员的 communicator；代价是它们在同一条队列里排队。`isend` 排在一次没完成的异步 all_reduce 后面，要等它跑完才开始。几个 `isend` / `irecv` 分开发，也是一个接一个执行：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：3 个 rank 沿环各发一次、收一次：分开发会互相等，放进 batch_isend_irecv 就是一个 kernel
flowchart TB
    subgraph SEP["分开发：每个 rank 先 isend(下一个) 再 irecv(上一个)"]
        direction LR
        A0["<b>rank 0 的内部 stream</b><br/>• 先：send → 1，等 rank 1 来收<br/>• 后：recv ← 2，排队"]
        A1["<b>rank 1 的内部 stream</b><br/>• 先：send → 2，等 rank 2 来收<br/>• 后：recv ← 0，排队"]
        A2["<b>rank 2 的内部 stream</b><br/>• 先：send → 0，等 rank 0 来收<br/>• 后：recv ← 1，排队"]
        A0 -->|"等 1 的 recv"| A1
        A1 -->|"等 2 的 recv"| A2
        A2 -->|"等 0 的 recv"| A0
    end
    subgraph BAT["batch_isend_irecv：send 与 recv 进同一个 ncclGroup"]
        direction LR
        B0["<b>每个 rank 一个 kernel</b><br/>• send 与 recv 走不同 channel，同时推进"]
        B1["<b>没有先后</b><br/>• 不会成环"]
        B0 --> B1
    end
    SEP -->|"改成"| BAT
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef ok fill:#e8f5e9,stroke:#2e7d32;
    class A0,A1,A2 bad;
    class B0,B1 ok;
```

上半部分在消息大到对端不收就发不完时会互相等死（按代码的排队顺序推出，未实测）。需要同时收发就用 `batch_isend_irecv`；需要每对 rank 独立排队（流水线并行里一边发激活、一边收梯度）可以用 `nccl-lazy` 后端，它在第一次 send / recv 时为这对 rank 建一个两成员的 communicator 和它自己的 stream，集合通信仍走主 communicator。

### 2. 非阻塞初始化

创建 communicator 的调用接受 `ncclConfig_t`，其中 `blocking = 0` 打开 NCCL 的非阻塞模式：初始化立即返回 `ncclInProgress`，实际的 bootstrap 在后台进行，后续要用 `ncclCommGetAsyncError` 轮询到 `ncclSuccess`。

```cpp title="createNcclComm：创建之后轮询到完成或超时"
// nccl2/NCCLBootstrap.cpp, createNcclComm（删节）
const auto uniqueId = exchangeUniqueId(name);
ncclErr = nccl_api_->commInitRankConfig(
    &nccl_comm, comm_size_, uniqueId, rank_, &config);
try {
  waitForNcclCompletion(
      *nccl_api_, nccl_comm, ncclErr, timeout_,
      "Failed to initialize NCCL communicator");
} catch (...) {
  // 超时或出错：先 ncclCommAbort，再把异常抛给 init_process_group 的调用者
  throw;
}
```

用不用非阻塞，优先级是：`Options.config.blocking` 显式设置 > 环境变量 `TORCH_NCCL_USE_COMM_NONBLOCKING` > 默认阻塞。

非阻塞模式的价值在于：`ncclCommInitRank` 在阻塞模式下如果某个 rank 永远不来，会无限期挂住主线程；非阻塞模式让 PyTorch 能在自己的超时上放弃、abort、报错，等多久由这个组的 `timeout` 决定。

![阻塞与非阻塞初始化：rank 3 一直不来时，rank 0 停在哪里](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-nonblocking-init.svg)

`ncclCommGetAsyncError` 还有第二个用途：NCCL 后台（proxy 线程、网络）发现的错误记在 communicator 上，要靠它取出来。第八章的 watchdog 每轮都会调它。

### 3. `WorkNCCL`：起止 event 与五个状态

每次集合通信返回一个 `c10::intrusive_ptr<Work>`，NCCL 后端的实现是 `nccl2/WorkNCCL.hpp` 的 `WorkNCCL`。它把内容拆成三份，因为三份的生命周期不同：

- **`state_`**（`shared_ptr<State>`）：stream、start / end event、`workStartTime`、`timeout`、序号 `seq`、当前状态、出错时的异常。watchdog 只需要这一份。
- **`inputTensors_`**（`shared_ptr<InputTensorShelf>`）：异步模式下输入 tensor 的引用（第五章）。
- **`outputs_`、`future_`**：输出 tensor 与 `getFuture()` 返回的 CUDA-aware Future，只有用户手里的 `WorkNCCL` 持有。

![一个 WorkNCCL 里装了什么：一次 async all_reduce 的取值与读者](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-worknccl-fields.svg)

`isCompleted()` 不查 NCCL，而是对 end event 做 `query()`，也就是 `cudaEventQuery`：问 GPU "这个 event 过了没"。这决定了两件事：它是非阻塞的，可以在主线程或 watchdog 线程反复轮询；"完成"的定义是**NCCL kernel 在它那条 stream 上执行完毕**，与 CPU 无关、与当前 stream 无关。

状态只在有人调 `checkStatus()` 时才推进：watchdog 每 1 s 一次，主线程在下一次集合通信和 `wait()` 里也会调。推动它的信号来自三个互不相关的源：GPU 的 event、host 的 steady_clock、NCCL 后台的异步错误。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：WorkNCCL 的状态机：NOT_STARTED → INPROGRESS → COMPLETED，超时与错误由 checkStatus 轮询发现
flowchart TB
    Enq["<b>NOT_STARTED</b><br/>• createWork 时 workStartTime = now<br/>• enqueueWork 放进 WorkNCCLQueue"]
    Sta["<b>INPROGRESS</b><br/>• start event 已触发<br/>• stream 上排在前面的都跑完了"]
    Cmp["<b>COMPLETED</b><br/>end event 已触发"]
    Tmo["<b>TIMEDOUT</b><br/>now − workStartTime ≥ timeout"]
    Err["<b>ERROR</b><br/>• communicator 已标成出错<br/>• 或 event query 抛 CUDA 错误"]
    Ret["<b>从 WorkNCCLQueue 出队</b><br/>shelf 移进 completedInputTensors_"]
    Hex["<b>第八章的四种处置</b><br/>handleWatchdogFailure(reason)"]
    Enq -->|"GPU 触发 start event"| Sta
    Sta -->|"GPU 触发 end event"| Cmp
    Enq -->|"host 时钟"| Tmo
    Sta -->|"host 时钟"| Tmo
    Enq -->|"NCCL 后台"| Err
    Sta -->|"NCCL 后台"| Err
    Cmp --> Ret
    Tmo --> Hex
    Err --> Hex
    classDef gpu fill:#e3f2fd,stroke:#1565c0;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef fin fill:#e8f5e9,stroke:#2e7d32;
    class Sta,Cmp gpu;
    class Tmo,Err,Hex bad;
    class Ret fin;
```

两个 event 每次都创建、都 record。`TORCH_NCCL_ENABLE_TIMING=1` 只改变创建 event 用的 flag：默认 `cudaEventDisableTiming`，打开后是 `cudaEventDefault`，`work.getDuration()` 才能算出 GPU 上的耗时。

start event 触发只说明本 rank 的 stream 轮到了这次通信，不说明其他 rank 到齐了，所以 `INPROGRESS` 可能是"正在传数据"，也可能是"在自旋等人"。

### 4. 内部 stream 与优先级

`internal_stream_` 从 PyTorch 的 stream pool 取，每个 `ProcessGroupNCCL` 实例一条。`is_high_priority_stream` 可以通过 `dist.ProcessGroupNCCL.Options(is_high_priority_stream=True)` 传进 `init_process_group(pg_options=...)`，环境变量 `TORCH_NCCL_HIGH_PRIORITY=1` 对所有组强制打开。高优先级 stream 的含义是 CUDA 的 stream priority：当两条 stream 都有 block 待调度时，硬件优先给高优先级 stream 的 block 分 SM。这对重叠的意义第六章讲。

![NCCL 内部 stream 从哪来：两个优先级池，各 32 条轮流分配](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-stream-pool.svg)

多个 process group（比如 DP 组与 TP 组）各有自己的 NCCL stream，它们之间互不等待。这是"多 communicator 多 stream 数据竞争"（[《nccl-tests、调优与排障》的「多 communicator 与多 stream 的数据竞争」一节](/nccl-tests-tuning-and-debugging-hangs.html#4-多-communicator-与多-stream-的数据竞争)的排障项之一）的来源：两个组的集合通信如果读写同一块显存，PyTorch 不会自动加依赖。

两个组在同一进程、同一张卡上，有些东西是共享的，有些是每组一份的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：同一进程里两个 ProcessGroupNCCL 实例：TCPStore 共享，communicator、stream、event、work 队列与 watchdog 线程每组一份
flowchart TB
    Store["<b>TCPStore（进程内唯一，控制面）</b><br/>各组用不同前缀的 PrefixStore 隔离 key"]
    subgraph pgdp["ProcessGroupNCCL 实例 1（默认组，DP）"]
        D1["nccl_comm_（DP）"]
        D2["<b>internal_stream_ = stream A</b><br/>dependency_event_"]
        D3["<b>WorkNCCLQueue</b><br/>一条 watchdog 线程"]
    end
    subgraph pgtp["ProcessGroupNCCL 实例 2（TP 组）"]
        T1["nccl_comm_（TP）"]
        T2["<b>internal_stream_ = stream B</b><br/>dependency_event_"]
        T3["<b>WorkNCCLQueue</b><br/>一条 watchdog 线程"]
    end
    GPU["<b>device 0</b><br/>• 两条 stream 之间没有 event 依赖<br/>• 两组的 kernel 可以并发读写同一块显存"]
    Store -->|"ncclUniqueId（key 前缀 default_pg）"| D1
    D1 -->|"ncclCommSplit"| T1
    D1 ~~~ D2 ~~~ D3
    T1 ~~~ T2 ~~~ T3
    D2 --> GPU
    T2 --> GPU
    classDef shared fill:#fff8e1,stroke:#f9a825;
    classDef own fill:#e3f2fd,stroke:#1565c0;
    class Store,GPU shared;
    class D1,D2,D3,T1,T2,T3 own;
```

一个进程里开多个 NCCL 组（流水线并行 + TP + DP 是常见配置），watchdog 线程就有多条。PyTorch 没有给它们起线程名，在 `gdb` 或 `py-spy dump --native` 里要按 C++ 栈里的 `timeoutWatchdog` 认。

## 四、stream 语义：一次 all_reduce 的 stream/event 之舞

### 1. `all_reduce` 逐步读

每个原语各有一个实现函数，骨架相同，只有中间调的 NCCL API 不一样。以 all_reduce 为例（`TracingGuard` 等日志相关的行省略）：

```cpp title="ProcessGroupNCCL::all_reduce 主干"
// nccl2/ProcessGroupNCCL.cpp, ProcessGroupNCCL::all_reduce（删节）
checkInitialized();
checkAndAbortIfTimedOutOrError();          // 顺带回收已完成的 work，发现超时就走第八章的处置
ensureTensorContiguous(tensor);
checkTensorDevice(tensor);

c10::cuda::CUDAGuard device_guard(device_);
cudaStream_t stream = getOperationStream(async_op);
auto work = async_op ? createWork(stream, timeout, tensor)   // 异步：输入放进 shelf
                     : createWork(stream, timeout);          // 同步：不需要生命周期管理

// Record start event before NCCL operation
work->recordStart("all_reduce", tensor);

waitForNcclOperation(
    nccl_api_->allReduce(
        tensor.data_ptr(),
        tensor.data_ptr(), // In-place operation
        tensor.numel(),
        dataType,
        getNcclReduceOp(op, nccl_comm_, tensor),
        nccl_comm_,
        stream,
        native_config),
    timeout,
    "NCCL AllReduce failed");

// Record end event after NCCL operation
work->recordEnd();

// Enqueue the work after events have been recorded
enqueueWork(work, stream);
return work;
```

选 stream 的 `getOperationStream`：

```cpp title="getOperationStream：同步用当前 stream，异步 record 再 block"
// nccl2/ProcessGroupNCCLUtils.cpp, getOperationStream（删去 CUDA graph 捕获的分支）
auto current_stream = at::cuda::getCurrentCUDAStream(device);
if (!async_op) {
  return current_stream.stream();
}
auto sync_stream = [&](const at::cuda::CUDAStream& stream) {
  dependency_event.record(current_stream);
  dependency_event.block(stream);          // cudaStreamWaitEvent(internal_stream, event)
  return stream.stream();
};
return sync_stream(internal_stream);
```

`waitForNcclOperation` 的名字容易误会：它等的是 NCCL **把 kernel 排进 stream**（非阻塞 communicator 会先返回 `ncclInProgress`），不是等 kernel 跑完。整个函数里没有任何 `cudaStreamSynchronize` / `cudaDeviceSynchronize` / `cudaEventSynchronize`，全部是入队操作。

以 `cuda:0` 上的一次 `dist.all_reduce(t, async_op=True)` 为例，依次碰到的对象：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 380}}}%%
%% 图：all_reduce 一次走完：查旧 work、选 stream、建 Work、入队 kernel、记两个 event、交给 watchdog
flowchart TB
    S["<b>dist.all_reduce(t, async_op=True)</b><br/>• t 在 cuda:0<br/>• 后端入口先把 sequence_number_ 加一"]
    C["<b>① 查之前的 work</b><br/>• checkAndAbortIfTimedOutOrError<br/>• 已完成的出队，有超时或出错的就处置"]
    Q{"async_op？"}
    A1["<b>② 内部 stream</b><br/>• 当前 stream record dependency_event_<br/>• internal_stream_ 等它"]
    A0["<b>② 当前 stream</b><br/>• 不需要 event"]
    W["<b>③ createWork</b><br/>• 构造 WorkNCCL：seq、workStartTime = now<br/>• async_op 时输入进 InputTensorShelf"]
    R0["<b>④ recordStart</b><br/>• start event 记在选中的 stream 上"]
    F["<b>⑤ ncclAllReduce(..., nccl_comm_, stream)</b><br/>• 只入队，不等 GPU"]
    E["<b>⑥ recordEnd</b><br/>• end event 记在同一条 stream 上，kernel 之后"]
    N["<b>⑦ enqueueWork</b><br/>• 先清空上一批已完成 work 的 shelf<br/>• state 与 shelf 的引用进 WorkNCCLQueue<br/>• CUDA graph 捕获时不进队列，跟着 graph 走"]
    R["<b>返回 work</b><br/>• Python 侧 async_op=False 时替用户调一次 wait()"]
    S --> C --> Q
    Q -->|"True"| A1 --> W
    Q -->|"False"| A0 --> W
    W --> R0 --> F --> E --> N --> R
    classDef dec fill:#fff8e1,stroke:#f9a825;
    classDef step fill:#e3f2fd,stroke:#1565c0;
    classDef fin fill:#e8f5e9,stroke:#2e7d32;
    class Q dec;
    class C,A1,A0,W,R0,F,E,N step;
    class R fin;
```

### 2. 同步模式（`async_op=False`）：kernel 就在当前 stream 上

默认模式下 `stream` 就是当前 stream，所以 NCCL kernel 与前后的计算 kernel 排在同一条队列里，天然有序：前面的 kernel 算完输入，NCCL kernel 归约，后面的 kernel 读结果。不需要跨 stream 的 event，也不需要替输入 tensor 保活（tensor 的分配 stream 就是使用 stream，Caching Allocator 的规则自然满足）。Python 侧：

```python title="Python 侧：async_op 决定是否 wait"
work = group.allreduce([tensor], opts)
if async_op:
    return work
elif work is not None:  # Backward compatible with backends that don't sync at CPP level
    work.wait()
# Otherwise, the backend has sync'ed at CPP level
```

C++ 层在同步模式下同样返回 `Work`，Python 替用户调一次 `work.wait()`，`dist.all_reduce` 自己返回 `None`。这次 `wait()` 往当前 stream 插的是对**同一条 stream 上** end event 的等待，前后本来就有序，不增加任何等待。**同步模式的 `dist.all_reduce(t)` 返回时，CPU 同样没有等 GPU**，只是从 stream 顺序上保证了后续操作看到归约结果。很多人把 `async_op=False` 理解成"阻塞到通信完成"，在 CUDA 语义下这是错的——它阻塞的是 stream，不是线程。

![async_op=False：NCCL kernel 排在当前 stream 上](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-sync-one-stream.svg)

work 照样进 `WorkNCCLQueue`，所以同步模式的集合通信同样受超时检测保护。

### 3. 异步模式（`async_op=True`）：内部 stream 与两个 event

```mermaid
%% 图：async_op=True 的时序：当前 stream record event，NCCL 内部 stream 等它，all_reduce 返回只保证 kernel 已入队
sequenceDiagram
    participant CPU as CPU (Python 主线程)
    participant CS as 当前 stream
    participant NS as NCCL 内部 stream
    participant GPU as GPU 执行

    CPU->>CS: 前序 kernel（产生 t）
    CPU->>CS: record dependency_event_
    CPU->>NS: cudaStreamWaitEvent(dependency_event_)
    Note over CPU: createWork：t 的引用进 InputTensorShelf
    CPU->>NS: record start event
    CPU->>NS: ncclAllReduce(t, t, ..., comm, NS)
    CPU->>NS: record end event
    Note over CPU: enqueueWork(work)；all_reduce 返回 work
    CPU->>CS: GEMM 等无关 kernel（与 NCCL kernel 可并发）
    GPU-->>CS: 前序 kernel 完成 → dependency_event_ 触发
    GPU-->>NS: start event 触发，NCCL kernel 开始（还要等所有 rank 的 kernel 都到场）
    CPU->>CS: work.wait() = cudaStreamWaitEvent(CS, end event)
    Note over CPU: 清空 shelf；wait() 立即返回
    CPU->>CS: 使用 t 的 kernel（排队，等 end event）
    GPU-->>NS: NCCL kernel 完成 → end event 触发
    GPU-->>CS: 使用 t 的 kernel 开始执行
```

图里有两个时间轴：CPU 的箭头是入队顺序，全部在毫秒级内完成；GPU 的虚线箭头是实际执行，可能在 CPU 已经跑到很后面时才发生。CPU 侧的"all_reduce 返回"与 GPU 侧的"NCCL kernel 开始"之间没有任何因果关系——前者只保证 kernel 已在队列里。

{% include anim.html name="pytorch-communication-stack-processgroupnccl-and-streams-stash-steps" title="async all_reduce 期间 CPU、当前 stream、NCCL stream 与块 B 持有者的逐步演示（缩小为单个 rank、一块 4 MB）" %}

NCCL kernel "开始执行"还有一层：即使本 rank 的 NCCL stream 轮到了它，kernel 内部的第一步是与 peer 握手（[《NCCL 架构》的「transport 与 channel」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#六transport-与-channel)讲的 channel 上的 flag 等待），如果其他 rank 的同一次集合通信还没被启动，本 rank 的 kernel 会占着 SM 自旋等待。这是 "straggler 拖慢全局" 与 "一个 rank hang 导致全体 hang" 的物理机制。

### 4. `work.wait()` 等的是谁

```cpp title="WorkNCCL::wait 与 synchronizeInternal"
// nccl2/WorkNCCL.cpp（删节）
void WorkNCCL::synchronizeInternal() {
  // Make the current stream wait for the end event recorded on the work's
  // stream, ordering subsequent current-stream ops after this collective.
  auto current_stream =
      at::cuda::getCurrentCUDAStream(state_->comm->getDevice().index());
  state_->events->end->block(current_stream);
  if (state_->hostBlocking && !state_->blockingWait && /* 不在捕获 CUDA graph */) {
    C10_CUDA_CHECK(cudaStreamSynchronize(current_stream));   // 只有同步的 barrier 走这里
  }
  inputTensors_->clear();                                    // 必须在 block 之后
}

bool WorkNCCL::wait(std::chrono::milliseconds timeout) {
  synchronize();                                             // → synchronizeInternal()
  if (state_->blockingWait || wait_timeout.has_value()) {
    while (true) {                                           // cudaEventQuery 轮询
      WorkStatus current = checkStatus(wait_timeout);
      if (current == WorkStatus::COMPLETED || current == WorkStatus::TIMEDOUT ||
          current == WorkStatus::ERROR) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  WorkStatus current = checkStatus(wait_timeout);            // 问一次，不等
  if (current == WorkStatus::TIMEDOUT || current == WorkStatus::ERROR) {
    std::rethrow_exception(exception());
  }
  return true;
}
```

默认路径只有两步有效：`end->block(current_stream)` 即 `cudaStreamWaitEvent`，往当前 stream 里插一个"等 NCCL 完成"的屏障；然后清空 shelf，顺便问一次状态（已经超时或出错就在这里抛异常），返回。**`wait()` 是 stream 级等待，不阻塞 CPU。**

> [!NOTE] Java 经验参照：CompletableFuture 与 Work 对象
> `work = dist.all_reduce(t, async_op=True)` 的形状和 `CompletableFuture` / `Future` 很像：提交后立刻返回一个句柄，`get()` 才去关心结果。对得上的是"提交与完成分离"这件事。对不上的是**等待的对象**：`Future.get()` 停的是调用它的那条 Java 线程，直到别的线程把结果填进来；`Work.wait()` 默认只在当前 CUDA stream 上插一个 `cudaStreamWaitEvent`，调用它的 Python 线程不停，停的是 GPU 上那条队列——排在它后面的 kernel 会等通信完成，CPU 继续往下跑。所以 Java 里"`get()` 返回了就说明算完了"在这里不成立：要让"返回"等于"完成"，得用 `TORCH_NCCL_BLOCKING_WAIT=1`、给 `wait()` 传 timeout，或者自己做一次 `torch.cuda.synchronize()`。

要注意 `wait()` 等的是**调用 `wait()` 时的当前 stream**。如果在 stream A 上发起 all_reduce、切到 stream B 再调 `wait()`，被插屏障的是 B；A 上后续对 `t` 的操作没有任何保护。这是多 stream 代码里一个常见的隐蔽错误。

![wait() 插错 stream：A 上发起、B 上等待](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-wait-wrong-stream.svg)

### 5. 什么时候 CPU 才真的阻塞

在 `ProcessGroupNCCL` 的路径上，CPU 线程真正停下来等的只有这几种情形：

| 情形 | 行为 |
|---|---|
| 建组（`init_process_group` / `new_group`） | 在 Store 上等 uniqueId、在 bootstrap 里等所有 rank 到齐 |
| `TORCH_NCCL_BLOCKING_WAIT=1` | 所有 wait() 每 1 ms 轮询一次状态，直到完成或超时；同时不再起 watchdog 线程 |
| `work.wait(timeout=timedelta(...))` | 显式传超时，同样进入轮询 |
| `dist.barrier()` | `hostBlocking` 为真 → `cudaStreamSynchronize(current_stream)` |
| 非阻塞 communicator 的创建与下发 | 轮询 ncclCommGetAsyncError，直到不再是 ncclInProgress |
| 用户自己的同步 | .item() / .cpu() / torch.cuda.synchronize() / cudaMemcpy 到 pageable 内存 / cudaFree |

Table: ProcessGroupNCCL 路径上 CPU 线程真正阻塞的情形

最后一类不是 c10d 的，但它们决定了程序的实际节奏，第六章的"重叠杀手"全在这一类。

`dist.barrier()` 在 NCCL 后端上的实现是一次 1 元素的 all_reduce 加一次 `cudaStreamSynchronize`，所以它确实阻塞 CPU；同时它只保证"所有 rank 都执行到了 barrier 这一行"，并不保证此前所有 rank 的其他 stream 上的工作都已完成。

### 6. 回答核心问题

**`work = dist.all_reduce(t, async_op=True)` 返回时，通信开始了吗？** 不一定，且大概率没有。返回时能保证的只有三件事：

1. NCCL kernel 已经入队到这个组的内部 stream；
2. 这条 stream 上插了一个 `cudaStreamWaitEvent`，kernel 不会在当前 stream 上此前的操作完成之前开始；
3. `t` 的引用已被 shelf 持有，不会被 allocator 回收。

kernel 何时真正开始，取决于当前 stream 的积压、GPU 的 SM 空闲情况、以及其他 rank 何时启动同一次集合通信。C++ 侧的状态能区分"还在排队"（`NOT_STARTED`）和"轮到了"（`INPROGRESS`），但没有暴露到 Python 的 `Work` 上，用户侧只能靠 profiler 看。

**`work.wait()` 返回时，通信完成了吗？** 不一定。默认配置下 `wait()` 只往当前 stream 插入对 end event 的等待，CPU 立即返回，此时 NCCL kernel 可能还在跑、甚至还没开始。它保证的是**因果关系**：此后在当前 stream 上排入的任何 kernel，都会在 NCCL kernel 完成之后执行。只有 `TORCH_NCCL_BLOCKING_WAIT=1`、显式 `timeout`、或随后自己做一次 `torch.cuda.synchronize()`，"返回"才等于"完成"。`work.is_completed()` 是那个可以随时问的非阻塞探针。

**在此期间修改 `t` 会发生什么？** 分三种情况：

- 在 `wait()` 之前、当前 stream 上对 `t` 发一个 kernel（`t.add_(1)`、`t.zero_()`）：当前 stream 与 NCCL stream 之间此时**没有任何依赖**，两个 kernel 可能并发读写同一块显存，结果是未定义的——可能归约的是改过的值、可能改写被归约结果覆盖、可能两边各改一半。NCCL 的 in-place all_reduce 既读 `t` 又写 `t`，所以"只读 `t`"同样不安全：`t.sum().item()` 读到的可能是归约前、归约中或归约后的值。
- 在 `wait()` 之前 `del t` 或让 `t` 出作用域：安全。shelf 持有引用，块不会归还给 allocator；`wait()` 先让当前 stream 等 end event、再清空 shelf，后续复用这块显存的 kernel 必然排在 NCCL kernel 之后。
- 在 `wait()` 之后、当前 stream 上修改：安全。这正是 `wait()` 的用途。

`async_op=True` 之后、`wait()` 之前，`t` 属于 NCCL stream，当前 stream 不得碰它——既不能写，也不能读。

![async all_reduce 期间动 t 的三种情形](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-modify-t-cases.svg)

## 五、输入 tensor 的生命周期与 Caching Allocator

### 1. 跨 stream 的危险

PyTorch 的 CUDA Caching Allocator 按 stream 管理块：一个 tensor 在 stream A 上分配，释放时（引用计数归零）它的块立即回到 A 的空闲池，下一次 A 上的分配可以立刻拿到它。这在单 stream 下是安全的：A 上后续 kernel 必然排在此前使用这块内存的 kernel 之后。

但 `async_op=True` 让 tensor 被另一条 stream（NCCL stream）使用。考虑：

```python title="跨 stream 的 use-after-free 例子"
t = torch.randn(N, device="cuda")          # 在当前 stream 分配
work = dist.all_reduce(t, async_op=True)    # NCCL stream 将读写 t
del t                                       # 假设再无别的引用：块回到当前 stream 的空闲池
u = torch.empty(N, device="cuda")           # 立刻拿到同一块
u.fill_(0)                                  # 当前 stream 上的 kernel，与 NCCL kernel 并发写同一地址
```

没有额外机制的话，第 5 行的 `fill_` 与第 2 行的 NCCL kernel 会在两条 stream 上并发写同一块显存。所以异步集合通信除了"NCCL stream 等输入算好"之外，还要保证**输入在 NCCL kernel 用完之前不被释放**。

![跨 stream 的 use-after-free：块 B 怎么从 t 转到 u 手里](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-allocator-pool.svg)

### 2. 让 allocator 记住别的 stream：`recordStream`

`c10::cuda::CUDACachingAllocator::recordStream(block, stream)` 告诉 allocator "这个块还被 stream 用着"。释放时 allocator 不立即回收，而是在 stream 上 record 一个 event，把块放进待回收队列，此后每次分配前 `cudaEventQuery` 一遍，event 过了才真正回收。写自定义的多 stream 代码时，`tensor.record_stream(s)` 就是这个机制。

`ProcessGroupNCCL` 的常规路径不用它，因为代价有两个：

1. **延迟回收**：块要等 NCCL kernel 完成才可复用，在通信密集的循环里会让峰值显存上升——这是 FSDP 文档里 `limit_all_gathers` 一类选项存在的背景之一。
2. `recordStream` 的 event 查询发生在分配路径上，在高频分配的代码里有可测量的开销。

![recordStream 怎么推迟回收：块挂在 event 上，分配时轮询](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-record-stream.svg)

### 3. 多持有一份引用：`InputTensorShelf`

`ProcessGroupNCCL` 的办法是不告诉 allocator 任何事情，而是**让 `WorkNCCL` 多持有一份引用**。`createWork(stream, timeout, tensor)` 把输入放进 `inputTensors_`，`synchronizeInternal()` 里先 `end->block(current_stream)` 再 `inputTensors_->clear()`。顺序就是安全性的全部：清空之后 shelf 不再持有引用，块一旦回到当前 stream 的空闲池，当前 stream 已经被插了"等 NCCL 完成"的屏障，任何复用这块内存的 kernel 都排在 NCCL kernel 之后。

一次 `t = randn(...)`、`work = all_reduce(t, async_op=True)` 之后，同一块显存有三个持有者：

![一块显存的三个持有者：用户变量、work.outputs_ 与共享的 InputTensorShelf](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-shelf-owners.svg)

- **`t`**：用户的 Python 变量，`del t` 就没了。
- **`work.outputs_`**：all_reduce 是 in-place 的，输出就是 `t`。它只在用户手里的 `WorkNCCL` 上，`del work` 就没了。
- **shelf**：用户的 `WorkNCCL` 与 `WorkNCCLQueue` 各拿一个 `shared_ptr`，指向同一个 shelf。哪怕用户把 `t` 和 `work` 都丢掉，队列手里这份还在。

所以正常顺序（`wait()` 之后 `del work`）下块在 `work` 释放时回池；shelf 防的是另一种情况：`work` 在 `wait()` 之前就被丢掉。

用上一节那段代码的时间线对比两种情况，shelf 一栏在 `del t` 之后补上 `work.wait()` 和 `del work`（横轴是时间，stream 行上的色块是 GPU 上实际执行的 kernel，斜线块是 stream 在等 event，CPU 一行是入队顺序）：

![无保护与 shelf 保护下的时间线](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-stash-timeline.svg)

这个方案没有 `recordStream` 的分配路径开销，块的回收也不依赖 event 查询；代价是 tensor 的生命周期被延长到 `wait()` 那一刻，用户忘了 `wait()` 就会一直占着。

> [!NOTE] shelf 只保输入
> `all_gather`、`recv` 这类输出与输入不是同一个 tensor 的操作，输出只由 `work.outputs_` 持有。在 `wait()` 之前把输出 tensor 和 `work` 一起丢掉，NCCL kernel 就可能写进一块已经被别人拿走的显存。

### 4. 不调 `wait()` 会怎样

`WorkNCCLQueue` 处理这种情况。队列按 stream 分开排，每次检查从队头开始：队头完成了就出队，把它的 shelf 移进 `completedInputTensors_`；没完成就停，不看后面的（同一条 stream 上后面的不可能先完成）。

真正清空 `completedInputTensors_` 的地方是 `enqueueWork`，也就是主线程的下一次集合通信。watchdog 线程只移动引用、不释放 tensor，这样 tensor 的析构总落在发起集合通信的线程上。

```mermaid
%% 图：不调 wait() 时 shelf 的去向：watchdog 线程只转移，下一次集合通信在主线程里清空
sequenceDiagram
    participant M as 主线程
    participant Q as WorkNCCLQueue
    participant W as watchdog 线程
    M->>Q: all_reduce(t, async_op=True)：state 与 shelf 入队，shelf 持有 t
    Note over M: 用户没调 work.wait()，t 的引用还在 shelf 里
    loop 每 1 s
        W->>Q: garbageCollect()：队头完成了吗？
    end
    W->>Q: 完成：shelf 移进 completedInputTensors_，出队
    M->>Q: 下一次集合通信进 enqueueWork：取走 completedInputTensors_，逐个 clear()
    Note over M: t 的引用到这里才归零，块回到 allocator
```

主线程的下一次集合通信在最开头也会跑一遍同样的 `garbageCollect()`，所以训练循环里通常不用等满 1 s。

忘记 `wait()` 不会泄漏，但显存会多占到"kernel 完成 + 下一次集合通信"为止，且正确性没有保障（当前 stream 从未等过 NCCL）。

### 5. 用户侧要守的规矩

1. async_op=True 之后、wait() 之前，不在任何 stream 上读写参与通信的 tensor
2. wait() 要在将来使用结果的那条 stream 上调（wait 等的是"当前 stream"）
3. 如果输出 tensor 会在第三条 stream 上使用，wait() 之后还要自己加 event 依赖
4. 通信输入若是在非当前 stream 上算出来的，发起 all_reduce 前先让当前 stream 等那条 stream（`getOperationStream` 只看当前 stream）
5. 每个 async work 都要 wait()，否则 tensor 引用会被 shelf 持有到下一次集合通信

第 4 条容易被忽略：`getOperationStream` record 的是**当前 stream** 的 event，如果 `t` 是在另一条 stream 上刚算出来的、当前 stream 上什么都没发生，NCCL stream 等到的 event 立刻触发，kernel 可能在 `t` 算完之前就开始读它。

![通信输入在副 stream 上算出来时，要先让当前 stream 等它](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-input-side-stream.svg)

## 六、`async_op=True` 与计算通信重叠

### 1. 重叠的两本账

[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)的 α-β 模型给出一次 ring all_reduce 的时间：

$$
T_{\text{ring}} = 2(n-1)\,\alpha + \frac{2(n-1)}{n}\cdot\frac{S}{\beta}
$$

以默认节点（8 卡 H100 + NVSwitch）、一个 25 MB 的 DDP bucket 为例（非实测，理论值）：每 rank 收发 $$\frac{2\times 7}{8}\times 25\ \text{MB} \approx 43.75\ \text{MB}$$；NVLink 每 GPU 双向合计 900 GB/s、单向 450 GB/s，带宽项约 $$43.75\ \text{MB} / 450\ \text{GB/s} \approx 97\ \mu s$$；加上 $$14\alpha$$ 的延迟项（节点内 α 取几微秒量级），一次 bucket 的 all_reduce 在 100～150 µs 量级。如果这 8 个 rank 分在不同的机器上，每个 rank 只有自己的一张 400 Gb/s 网卡（约 50 GB/s 单向），带宽项变成 $$43.75\ \text{MB} / 50\ \text{GB/s} \approx 875\ \mu s$$。

同一时间 GPU 能算多少？H100 SXM 的 BF16 dense Tensor Core 标称约 990 TFLOPS，一个 $$8192^3$$ 的 BF16 GEMM 约 $$1.1\times 10^{12}$$ FLOP，理论下界约 1.1 ms，实际约 1.45～1.5 ms——NVIDIA 的 Tilus 项目在 H100 SXM 上测同一形状的 cuBLAS 是 1.46 ms、752 TFLOPS，约为稠密峰值的 76%（注意这是 SXM；H100 NVL / PCIe 的峰值低两成，同一个 GEMM 要 2 ms 以上）。也就是说，一个大 GEMM 的时间足够掩盖一到两次跨机 bucket all_reduce（跨机带宽项 875 µs）。反向传播里每个 bucket 就绪后就发起 all_reduce、同时继续算下一层的梯度，通信几乎全部藏在计算后面——这是数据并行能 scale 的前提。反过来，如果重叠失效，每个 step 要多付出所有 bucket 的通信时间之和：梯度 1 GB 跨机约 35 ms，相当于 step 时间的十分之一量级——按一个 300 ms 的 step（随模型与并行配置而异，这里只是代入一个数）算是 12%。

![重叠的账：一次 bucket all_reduce 与一个大 GEMM 各要多久](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-overlap-budget.svg)

带宽的账说：重叠能省的是通信的全部时间，上限由"计算时间是否 ≥ 通信时间"决定。延迟的账说：重叠**不能**省掉 α——每次集合通信的 kernel 启动、握手、协议开销仍然发生，只是被藏起来了；小消息很多时，藏得住时间，藏不住 SM 占用。

### 2. GPU 上并发的条件

两条 stream 上的 kernel 能否真的同时跑，由硬件决定，PyTorch 与 NCCL 都只能提供条件：

**SM 资源。** NCCL kernel 的 grid 是 nChannels 个 block，每个 block 的线程数由 `NCCL_NTHREADS`（`src/tuning/tuning_general.cc`）与协议决定，Simple 协议通常 512 线程。8 卡节点内 NCCL 一般用 2～32 个 channel（上限是 `MAXCHANNELS`，NCCL 2.32.3 的 `src/include/device.h` 里是 64，32 只是常见取值而非上限），所以 NCCL kernel 占的是**几十个** SM——公开测量里 AllGather 大致占 132 个 SM 中的 24 个，节点内 P2P 默认 32 个——剩下的留给 GEMM。但 GEMM kernel 通常按"填满所有 SM"的 grid 启动，如果它先占满，NCCL kernel 就要等它的 block 退出才能插进去；反过来 NCCL 先占几个 SM，GEMM 的 block 少了几个位置，会慢一点——量级是几个百分点，而且不只是少几个 block 的算力：被挤走的 block 变成尾部 straggler，拉长的是 GEMM 的关键路径。`NCCL_MAX_CTAS` / `NCCL_MIN_CTAS`（`src/init.cc`）或 `ncclConfig_t` 的 `maxCTAs` 限制 NCCL 用的 block 数，是"用带宽换 SM"的旋钮。

**优先级。** `TORCH_NCCL_HIGH_PRIORITY=1` 让 NCCL stream 成为高优先级：GEMM 的 block 陆续退出时，空出来的 SM 优先给 NCCL 的 block。这对"GEMM 先占满、NCCL 等不到 SM"的情况有效，代价是 GEMM 的尾部会慢一些。它不能抢占正在运行的 block。

![GEMM 占满 SM 时 NCCL kernel 什么时候能跑](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-sm-contention.svg)

**没有隐式序列化。** 同一进程内两条 stream 之间只要没有 event 依赖、没有 device 级同步、没有跨 stream 的内存操作，硬件就可以并发。下一节列的"杀手"全部是在无意中制造了这种序列化。

**NCCL 侧没有阻塞。** [《NCCL 架构》的「proxy 线程：GPU 不能驱动网卡」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#5-proxy-线程gpu-不能驱动网卡)说过跨机时 NCCL kernel 依赖 proxy 线程推动网络请求，如果 proxy 线程被抢占（CPU 绑核不当、CPU 过载），kernel 在 GPU 上自旋、看起来"在跑"其实在等，SM 被占着但没有进度。

### 3. 重叠杀手清单

| 杀手 | 机制 | 表现 |
|---|---|---|
| `.item()` / `.cpu()` /<br/>`bool(tensor)` / `print` | `cudaMemcpy` 到 pageable 内存 = 等当前 stream 跑空 + CPU 阻塞<br/>后续 kernel 无法提前入队 | 读归约结果（在 `wait()` 之后）：CPU 停到通信完成，重叠归零<br/>读无关的 tensor：只等当前 stream，不等 NCCL stream，GEMM 晚一点才开始，重叠少一段 |
| `torch.cuda.synchronize()` | device 级同步，等所有 stream | 同上，且连 NCCL stream 一起等 |
| Caching Allocator 的 `cudaFree` | 申请显存失败 → `release_cached_blocks` →<br/>`synchronize_and_free_events` + `cudaFree`（隐式设备同步） | 随机出现的 `cudaFree`，trace 上一段几百微秒到几毫秒的全 GPU 静止 |
| `wait()` 放得太早 | 当前 stream 立刻等 NCCL end event，后面的 GEMM 排在通信后 | CPU 不阻塞、看似异步，GPU 上却串行 |
| `async_op=False` | kernel 排在当前 stream，与前后计算串行 | 同上 |
| 同一条 stream 上做通信 | 多个 process group 共用 stream 或手工 `with torch.cuda.stream` | 通信之间互相排队 |
| GEMM 占满 SM | NCCL block 排不进去，等 GEMM 尾部 | 通信 kernel 的起点被推后 |
| CPU 侧 launch 太慢 | Python 开销 > kernel 时间，GPU 饥饿 | 两条 stream 都有空洞，不是重叠问题 |

Table: 重叠杀手清单

Caching Allocator 那一行：`c10/cuda/CUDACachingAllocator.cpp` 的分配路径在拿不到合适块时调 `release_cached_blocks`，它先 `synchronize_and_free_events`（等所有待回收块的 event），再对空闲 segment 逐个 `cudaFree`；`cudaFree` 本身隐含设备同步。所以显存碎片化、峰值逼近上限时，会在不可预测的位置插入全 GPU 同步，重叠随之消失。`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 让 segment 可以增长而不是释放重分配，能显著减少这类 `cudaFree`。

### 4. 在 profiler trace 里怎么看

重叠成立与不成立，在 trace 上是三种一眼能认出来的形状（三段共用一条时间轴，前序 kernel、GEMM、all_reduce 的长度在三段里完全一样，变的只是它们怎么排）：

![重叠成立与两种失效的 GPU 时间线](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-overlap-timelines.svg)

三段的差别全在"谁在等"：第一段没人等，两条 stream 各跑各的；第二段是**当前 stream 在等 NCCL stream**，CPU 一行上看不出任何异常，所以光看 CPU 侧的"异步"会以为没问题；第三段是**CPU 在等 GPU**：`wait()` 之后马上 `.item()` 读归约结果（典型的是打印 loss 或梯度范数），当前 stream 上那段空洞比第二段的"等 event"更长——多出来的是通信完成之后，CPU 才醒过来补发 GEMM 的时间。

`torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])` 导出的 Chrome trace 里，每条 CUDA stream 一行，kernel 按 stream 分行显示。检查项：

1. **NCCL kernel 在哪一行**：名字以 `ncclDevKernel_` 开头（如 `ncclDevKernel_AllReduce_Sum_f32_RING_LL`），它所在的 stream id 应与 GEMM 不同；同一行说明 `async_op` 没生效或走了同步模式。
2. **时间轴上是否重叠**：NCCL kernel 的 `[start, end]` 与 GEMM kernel 的 `[start, end]` 有交集才算重叠；紧邻但不相交 = 串行。
3. **CPU 行上的同步点**：`cudaStreamSynchronize` / `cudaDeviceSynchronize` / `cudaMemcpy`（非 Async）/ `cudaFree` 出现在 all_reduce 与 GEMM 之间 = 杀手。
4. **`cudaStreamWaitEvent`**：每次 async all_reduce 应看到两个：一个在 NCCL 侧（`getOperationStream`），一个在 `wait()` 处；`wait()` 的那个如果紧跟在 all_reduce 后面、GEMM 之前 = wait 放早了。
5. **NCCL kernel 的持续时间**：远长于 α-β 预测 = 在等其他 rank（straggler）或等 SM，不是带宽问题。

第 5 点是训练排障里最有用的一条：NCCL kernel 在 trace 上"很长"往往不是通信慢，而是本 rank 先到、在自旋等别人。对照多个 rank 的 trace，看谁的 kernel 最短，那个就是最晚到的。

### 5. 合并：DDP bucket 与 `_coalescing_manager` 各省什么

回到 α-β：1000 个 25 KB 的梯度各做一次 all_reduce，延迟项 $$1000 \times 2(n-1)\alpha$$；拼成一个 25 MB 做一次，延迟项只有 $$2(n-1)\alpha$$，带宽项不变。节点内 NCCL 小消息的**一次调用**（含 kernel launch 与框架开销）通常在 10～30 µs 量级（非实测；这和 nccl-tests 打印的 8 字节 2～3 µs 不是一个口径——后者只量 kernel 内的一轮握手），1000 次就是 10～30 ms，而 25 MB 一次的带宽项只有约 100 µs。这就是 DDP 为什么要把梯度攒成 bucket（默认 `bucket_cap_mb` 25 MB）再通信：**把 1000 次延迟主导的调用变成 1 次带宽主导的调用**。

PyTorch 另有一个看上去做同一件事的接口，`_coalescing_manager`：

```python title="_coalescing_manager 的用法"
with dist._coalescing_manager(group, async_ops=True) as cm:
    for t in tensors:
        dist.all_reduce(t)       # 不发出，只记到 _world.pg_coalesce_state[group]
cm.wait()                        # 退出 with 时才真正调 group.allreduce_coalesced(tensors, opts)
```

它要求块内所有操作同类型（都是 `all_reduce`、或都是 `all_gather_single`、或都是 `reduce_scatter_single`），退出时合成一次 `*_coalesced` 调用。但 `ProcessGroupNCCL` 对这次调用的实现是逐个 tensor 发：

```cpp title="allreduce_coalesced：逐个 tensor 调 all_reduce，最后合成一个 Work"
// nccl2/ProcessGroupNCCLBackend.cpp
++sequence_number_;
std::vector<c10::intrusive_ptr<WorkNCCL>> works;
works.reserve(tensors.size());
for (auto& tensor : tensors) {
  works.push_back(all_reduce(
      tensor,
      opts.reduceOp,
      opts.asyncOp,
      operationTimeout(opts.timeout),
      config));
}
return coalesceWorks(std::move(works), tensors);
```

循环外面没有 `ncclGroupStart/End`，所以 N 个 tensor 就是 N 次 `ncclAllReduce`、N 次 kernel launch、N 对 event，队列里也是 N 项。`coalesceWorks` 合并的是句柄：返回最后一个 Work，把前面各个 Work 的 shelf 并给它。它们在同一条 stream 上，最后一个完成就等于全部完成，用户只要 `wait()` 一次。

省下的是 Python 与 dispatcher 的 N − 1 次往返，以及 Flight Recorder 里的条目数（N 个 tensor 记成一条），**不省 α**。三种做法各付出什么（N 个梯度 tensor，n 个 rank）：

| 做法 | 经过 Python / dispatcher | kernel launch | 队列项 | 显存布局 | 延迟项 | 带宽利用 |
|---|---|---|---|---|---|---|
| N 次独立 `dist.all_reduce` | N 次 | N 次 | N 项 | N 块各自独立 | N × 2(n−1)α | 每块单独切 channel，小块切不满 |
| `_coalescing_manager` | 1 次 | N 次 | N 项，返回 1 个 Work | N 块各自独立 | N × 2(n−1)α | 同上 |
| DDP bucket（flatten 后一次 `all_reduce`） | 1 次 | 1 次 | 1 项 | 1 块连续（多一次 flatten 拷贝） | 2(n−1)α | 一块大 buffer 切满所有 channel |

Table: 独立 all_reduce、coalesced 与 bucket 的对比

![独立调用、coalesced 与 bucket：3 个梯度各付出什么](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-coalesce-three-ways.svg)

所以要省延迟项，得自己把小 tensor 拼成一块连续显存（`torch._utils._flatten_dense_tensors` 或预分配的 bucket），再做一次 all_reduce。

真正进同一个 `ncclGroup` 的是 send / recv：`batch_isend_irecv` 走 `startCoalescing` → 每个 send / recv 只记进 `coalescing_batch_` → `endCoalescing` 里 `batch_op_issue` 一次 `ncclGroupStart/End` 发出。`ncclGroupStart/End` 之间的多个操作会被 NCCL 合并进同一个 kernel plan（[《NCCL 架构》的「group 语义与 send/recv 配对」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#6-group-语义与-sendrecv-配对)）。对 send / recv 来说，放进一个 group 首先是为了不互相等死（[第三章](#1-一个组一个-communicator)），省一次 launch 是附带的。

## 七、函数式集合通信与 `torch.compile`

### 1. 为什么需要另一套 API

`dist.all_reduce(t)` 是 in-place 的、有副作用的、返回一个不透明 `Work`；`torch.compile` 的 tracer 处理不了这三点：它要求算子是函数式的（输入不变、输出是新 tensor）、依赖通过数据流表达而不是通过 `Work` 句柄。`torch/distributed/_functional_collectives.py` 提供了这套函数式版本：

```python title="_functional_collectives 的函数式 all_reduce"
from torch.distributed import _functional_collectives as fcol
y = fcol.all_reduce(x, "sum", group)   # 不修改 x，返回新 tensor（或 AsyncCollectiveTensor）
z = y * 2                               # 首次使用时自动 wait
```

底层是 `torch.ops._c10d_functional.all_reduce(x, reduceOp, group_name)`，C++ 实现在 `torch/csrc/distributed/c10d/Functional.cpp`：`all_reduce` 先 `clone` 出输出，再对输出做 in-place 的 `all_reduce_`，后者调 `group->allreduce(...)` 并 `c10d::register_work(tensor, work)`——把 `Work` 登记到一个以 tensor 存储为 key 的 `WorkRegistry`（`ProcessGroup.cpp`，`RankLocal<WorkRegistry>`）。

![原地版与函数式 all_reduce：tracer 能看到什么](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-functional-vs-inplace.svg)

### 2. `AsyncCollectiveTensor` 与 `wait_tensor`

函数式集合通信的"等待"不再是 `work.wait()` 而是 `wait_tensor(tensor)`，同样是一个算子（`_c10d_functional.wait_tensor`）。它从 `WorkRegistry` 里 `pop_works(tensor)` 取出登记过的 `Work` 并调 `wait()`——在 NCCL 后端上仍然是 stream 级的 `end->block(current_stream)`。文件头部注释对两种模式的说明：

- **Under torch.compile/dynamo**
  - **c10d_functional.all_reduce(...)**：- dynamo captures this op call, doesn't trace deeper
  - **_maybe_wrap_tensor(...)**：- wait_tensor() op is immediately called, no AsyncTensor subclass needed
- **Under eager execution**
  - **c10d_functional.all_reduce(...)**：- dispatches to real kernel OR records op in trace
  - **_maybe_wrap_tensor(...)**：- AsyncTensor wrapper applied to returned tensor, which issues wait_tensor() at the time of first use

eager 模式下返回的是 `AsyncCollectiveTensor`，一个 tensor 子类，带 `elem` 与 `completed` 两个槽；任何算子作用在它上面时，`__torch_dispatch__` 先对 `elem` 调 `wait_tensor`，再执行算子。这把"什么时候 wait"从用户手里拿走，变成"第一次真正用到时"，天然是最晚的 wait 位置，也就是最大的重叠窗口。compile 模式下 `wait_tensor` 作为显式节点进入图，由编译器决定它的位置。

![AsyncCollectiveTensor 与 WorkRegistry：第一次用到时才 wait](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-async-collective-tensor.svg)

`allow_inflight_collective_as_graph_input_ctx` 处理混合场景：在 eager 里 `async_op=True` 发起、在编译区域里 `wait_tensor`。打开后 `ProcessGroup::allreduce` 也会 `register_work`，`WorkNCCL::synchronize()` 完成后 `unregister_work`。

### 3. `torch.compile` 对通信的重排

图里有了 `all_reduce` 与 `wait_tensor` 两个节点，编译器就能做两件手工很难做对的事：把 `all_reduce` 尽量**提前**（输入一就绪就发），把 `wait_tensor` 尽量**推后**（用到结果前一刻才等），中间填入无依赖的计算。Inductor 里有两档：

| 配置（`torch/_inductor/config.py`） | 默认 | 做什么 |
|---|---|---|
| `aten_distributed_optimizations.enable_simple_overlap` | `True` | 相邻节点两两交换，把集合通信往前挪、wait 往后挪；不改变集合通信之间的顺序，每次交换都检查峰值显存不上升，不估计时间 |
| `aten_distributed_optimizations.enable_overlap_scheduling` | `False` | 按估计的计算与通信时间做调度，能挪得更远 |
| `reorder_for_compute_comm_overlap` 与 `…_passes` | `False` | 早一代的重排 pass；注释里已建议改用上面两项 |

Table: Inductor 重排通信节点的配置

所以编译过的模型不用改代码就有一部分重叠。默认这档为什么只做"峰值显存不上升"的交换：通信提前意味着输出 buffer 提前分配、输入 buffer 延后释放，重叠窗口越大峰值显存越高，这与第五章 shelf 方案的取舍是同一件事。为什么不能改集合通信之间的顺序：每个 rank 各自编译，顺序一旦不同，第 k 次通信就会和别人的第 k+1 次配对。

![torch.compile 重排通信节点：all_reduce 提前、wait_tensor 推后](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-compile-reorder.svg)

函数式集合通信没有改变 NCCL 层的任何东西——stream、event、`WorkNCCL` 全部照旧——它改变的是"谁来决定 wait 的位置"。

## 八、错误处理与超时：watchdog 与 abort hook

### 1. 一条 watchdog 线程

communicator 建好之后，`initNcclResources` 起一条 `timeoutWatchdog` 线程，每个 process group 一条（`TORCH_NCCL_BLOCKING_WAIT=1` 时不起）。它和主线程之间没有直接调用关系，靠 `WorkNCCLQueue` 与 communicator 的状态 `comm_state_` 联系：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 380}}}%%
%% 图：主线程与 watchdog 线程：都会检查 WorkNCCLQueue，谁先发现超时或错误，谁就运行 abort hook 并终止进程
flowchart TB
    Main["<b>主线程</b><br/>• 每次集合通信开头先检查一次<br/>• 结尾：enqueueWork"]
    List["<b>WorkNCCLQueue</b><br/>每条 stream 一个队列，mutex 保护"]
    WD["<b>watchdog 线程</b><br/>• 每 1 s 一轮<br/>• 先查队列，再查 ncclCommGetAsyncError"]
    Comm["<b>NCCL communicator</b><br/>proxy 线程、网络的错误记在这里"]
    Hook["<b>abort hook（runAbortHooks）</b><br/>• FlightRecorderHook：写本 rank 的 trace 文件<br/>• HealthCheckHook：把后端标成不健康<br/>• 用户注册的 hook"]
    Exit["<b>handleWatchdogFailure</b><br/>按 TORCH_NCCL_ASYNC_ERROR_HANDLING 处置"]
    Main -->|"入队"| List
    WD -->|"garbageCollect()"| List
    Main -->|"garbageCollect()"| List
    WD -->|"ncclCommGetAsyncError"| Comm
    List -->|"TIMEDOUT 或 ERROR"| Hook
    Comm -->|"异步错误"| Hook
    Hook --> Exit
    classDef thr fill:#e3f2fd,stroke:#1565c0;
    classDef shr fill:#fff8e1,stroke:#f9a825;
    classDef bad fill:#ffebee,stroke:#c62828;
    class Main,WD thr;
    class List,Comm shr;
    class Hook,Exit bad;
```

> [!NOTE] Java 经验参照：ExecutorService 的异常与 watchdog 线程
> 往 `ExecutorService` 提交的任务里抛了异常，异常不会出现在提交线程的栈上，要到 `Future.get()` 才被重新抛出；没人调 `get()`，异常就留在 `FutureTask` 里——这是 Java 里典型的"任务静默失败"。集合通信的错误是同一个形状：`ncclAllReduce` 入队时不会失败，网络断、对端进程死这类问题由 NCCL 后台记在 communicator 上，要调 `ncclCommGetAsyncError` 才看得见，而用户不调 `wait()` 就没人去调它。对不上的地方正是 `ProcessGroupNCCL` 多做的那件事：它不指望用户调 `wait()`，而是起一条 watchdog 线程每 1 s 代替用户去问一遍。Java 标准库里没有这个角色，要自己给线程池挂 `ThreadPoolExecutor.afterExecute` 或另起一条巡检线程才有同样的效果。

为什么不能只靠主线程查：如果 rank 3 hang 了，rank 0 的主线程可能正阻塞在自己的 `.item()` 上，永远不会去发起下一次集合通信，也不会去问 `Work` 的状态。

![主线程卡住时，独立的 watchdog 线程照样报超时](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-watchdog-independent.svg)

### 2. watchdog 每 1 s 做什么

```cpp title="timeoutWatchdog 的一轮"
// nccl2/ProcessGroupNCCLUtils.cpp, timeoutWatchdog（删节）
timeout_cv_.wait_for(lock, std::chrono::seconds(1), [this]() {
  return shutdown_.load();
});
checkWorkQueue();                         // garbageCollect()；有 TIMEDOUT / ERROR 就 runAbortHooks()
if (comm_state_ != CommState::NORMAL) {
  handleWatchdogFailure(
      comm_state_ == CommState::TIMEOUT
          ? "timeout - timeout watchdog detected operation timeout"
          : "error - timeout watchdog detected operation error");
}
if (comm_state_ == CommState::NORMAL) {
  ncclResult_t asyncErr{};
  nccl_api_->commGetAsyncError(nccl_comm_, &asyncErr);
  if (asyncErr != ncclSuccess && asyncErr != ncclInProgress) {
    comm_state_ = CommState::ERROR;
    runAbortHooks();
    handleWatchdogFailure(
        std::string("error - nccl hit async error: ") +
        ncclGetErrorString(asyncErr));
  }
}
```

**说明**：

**1、超时是 host 时钟**：`checkStatus` 比较的是 `workStartTime`（`WorkNCCL` 构造时的 `steady_clock::now()`，即入队时刻）到现在的流逝时间，不是 GPU 上的执行时间。一个集合通信如果因为当前 stream 前面积压了 10 分钟的计算而迟迟不开始，同样会超时——这就是[《nccl-tests、调优与排障》的「为什么 checkpoint 保存或数据加载卡住会表现为 NCCL timeout」一节](/nccl-tests-tuning-and-debugging-hangs.html#2-为什么-checkpoint-保存或数据加载卡住会表现为-nccl-timeout)要讲的事：不是通信慢，是通信前面有东西把 stream 或 CPU 占了 10 分钟。

**2、异步错误的来源是 `ncclCommGetAsyncError`**：网络断了、对端进程死了，NCCL 的 proxy 线程会把错误记到 communicator 上，这个函数取出来；kernel 本身不会报错，它只会一直自旋。

**3、先 dump 再处置**：发现的那一刻就运行 abort hook，`FlightRecorderHook` 把本进程的记录写进文件（`TORCH_FR_BUFFER_SIZE > 0`，默认 2000；`TORCH_FR_DUMP_ON_TIMEOUT` 默认 1），然后才决定要不要终止进程。每个进程只 dump 一次，多个组先后超时也只有第一次写文件。

一轮里的检查和处置顺序：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
%% 图：watchdog 的一轮：先看队头的 work，再看 communicator 的异步错误，出错就 dump 后处置
flowchart TB
    L["<b>timeoutWatchdog</b><br/>• 每 1 s 一轮<br/>• 对每条 stream 的队列，从队头开始看"]
    A{"队头 work 的 checkStatus()"}
    D["<b>COMPLETED</b><br/>• 出队，shelf 移进 completedInputTensors_<br/>• 发布结果<br/>• Flight Recorder 条目改成 completed<br/>• 接着看下一个"]
    K["<b>NOT_STARTED / INPROGRESS</b><br/>• 留在队里，这条 stream 看到这里为止"]
    M["<b>TIMEDOUT / ERROR</b><br/>• comm_state_ 改成 TIMEOUT 或 ERROR"]
    X{"ncclCommGetAsyncError<br/>有错？"}
    H["<b>处置</b><br/>• runAbortHooks：写 Flight Recorder 文件<br/>• handleWatchdogFailure<br/>• 默认：再等 15 s，::abort()"]
    N["<b>本轮结束</b><br/>1 s 后再来"]
    L --> A
    A -->|"end event 已触发"| D
    A -->|"没完成，也没超时"| K
    A -->|"超时，或 event 报错"| M
    D --> X
    K --> X
    M --> H
    X -->|"有"| H
    X -->|"没有"| N
    classDef dec fill:#fff8e1,stroke:#f9a825;
    classDef step fill:#e3f2fd,stroke:#1565c0;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef fin fill:#e8f5e9,stroke:#2e7d32;
    class A,X dec;
    class L,K,N step;
    class M,H bad;
    class D fin;
```

**例子**：rank 3 卡在数据加载，rank 0 上 seq 42 的 all_reduce 在 10:00:00 入队（`workStartTime`），`timeout` 是 10 分钟。10:10:00 之前的约 600 轮里，这个 work 每轮都是 `INPROGRESS`，留在队里；10:10:00 之后的第一轮命中超时，rank 0 写出自己的 trace 文件，再等 15 秒，`::abort()`。

主线程也可能先发现：它如果没卡住，下一次集合通信的开头会跑同样的检查，走同一个 `handleWatchdogFailure`。

### 3. 超时之后：`TORCH_NCCL_ASYNC_ERROR_HANDLING` 的四种模式

```cpp title="ErrorHandlingMode 的四种模式"
enum ErrorHandlingMode {
  NoHandling = 0,   // 不处理异步错误
  TearDown = 1,     // abort communicator，然后终止进程
  CleanUpOnly = 2,  // 只 abort communicator，不终止进程
  SkipCleanUp = 3   // 不 abort communicator，直接终止进程（代码默认）
};
```

四个值其实是两个独立开关的组合，两个宏 `SHOULD_CLEAN_UP(a)`（`a != NoHandling && a != SkipCleanUp`）与 `SHOULD_TEAR_DOWN(a)`（`a != NoHandling && a != CleanUpOnly`）各管一维：

| | 不 abort communicator | abort communicator（`SHOULD_CLEAN_UP`） |
|---|---|---|
| **进程继续活着** | `NoHandling` (0) | `CleanUpOnly` (2) |
| **终止进程（`SHOULD_TEAR_DOWN`）** | `SkipCleanUp` (3，代码默认) | `TearDown` (1，torchrun 替 worker 设的值) |

Table: TORCH_NCCL_ASYNC_ERROR_HANDLING 四个值的两个开关

"终止进程"是 `abortProcess`：

```cpp title="abortProcess：dump、等 15 s、SIGABRT"
// nccl2/ProcessGroupNCCL.cpp, abortProcess（删节）
if (!SHOULD_TEAR_DOWN(async_error_handling_) || options_c10d_->enable_reconfigure) {
  return;
}
TC_LOG(ERROR, this) << "Aborting process on rank " << rank_ << " due to " << reason;
runAbortHooks();
const auto waitMs = getCvarInt(::c10d::TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC, 15 * 1000);
TC_LOG(ERROR, this) << "Waiting " << waitMs
    << "ms for health check and flight recorder dump before aborting";
std::this_thread::sleep_for(std::chrono::milliseconds(waitMs));
::abort();
```

`::abort()` 发 SIGABRT，不是抛异常：Python 的 `try/except`、`finally`、`atexit` 都不会执行，退出码是 −6（shell 里看到 134）。要在超时后保存现场，只能靠 dump 文件和日志。

代码默认 `3` 不调 `ncclCommAbort`，因为它自己也可能不返回，在一个已经出问题的集群上再依赖它不可靠；进程死掉后由驱动回收资源更稳。`1` 多一步 abort communicator，如果这一步卡住，进程就不会按时退出。**用 torchrun 启动时，worker 没设这个变量就会拿到 `1`**（`torch/distributed/elastic/agent/server/local_elastic_agent.py`），想要 `3` 得显式设。

`TORCH_NCCL_BLOCKING_WAIT=1` 是另一套路径：没有 watchdog，主线程在 `wait()` 里轮询，超时后 abort communicator，并从 `wait()` 抛 `DistBackendError`。它的好处是异常在用户代码的调用栈里抛出、可以 try/except；坏处是 CPU 被阻塞、失去异步、以及用户没调 `wait()` 的操作不受保护。

> [!NOTE] 想在进程内恢复
> `ProcessGroupNCCL.Options` 的 `enable_reconfigure` 打开后，超时或出错不再终止进程，而是 `ncclCommRevoke` 掉 communicator 并抛异常，由上层换一批成员后调 `reconfigure()` 重建。它是给弹性训练框架用的底层接口，直接写训练脚本用不到。

### 4. 哪些 rank 会留下 dump

每个 rank 只检查自己的队列，发现超时也不通知别人。所以谁有 dump，取决于谁手里有一个超时的 work。

以 4 个 rank 为例，rank 3 卡在数据加载，另外三个在等 seq 42：

![rank 3 卡在数据加载时，4 个 rank 各自的队列、判断与留下的文件](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-dump-who.svg)

rank 0～2 的队头是 seq 42，10 分钟后各自超时、各写一个文件。rank 3 的 seq 41 早已完成并出队，队列是空的，watchdog 每轮都认为一切正常，**它可能不会留下 dump**（按代码推出，未实测）。随后 rank 0～2 退出，torchrun 发现有 worker 失败，把同节点的 rank 3 也杀掉。

因此读 dump 时，**缺文件的 rank 本身就是线索**：它多半就是掉队者。要在它被杀之前拿到现场，得在 10 分钟内主动去取：对它 `py-spy dump`，或者用 `torch.distributed.debug` 的调试服务取它的 Flight Recorder。两种做法见[《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html#六hang-的分类与定位工具)。

watchdog 线程自己也可能卡住：它每轮都要调 `cudaEventQuery` 和 `ncclCommGetAsyncError`，这两个调用在驱动或 NCCL 出问题时可能不返回。没有另一条线程盯着它，这时进程既不报错也不退出。所以生产环境要在作业层面再加一道与 c10d 无关的检查，例如"连续 N 分钟 step 没有前进就重启"。

按默认配置，一个 hang 的时间线是：

| 情形 | 时刻 | 发生什么 |
|---|---|---|
| 有未完成集合通信的 rank | t = 0 | 主线程 `enqueueWork(work)`，`workStartTime = now`<br/>GPU 上 NCCL kernel 自旋等 peer，没有任何错误可报 |
| ^^ | 0～10 min | watchdog 每 1 s：查队头 work，查 `ncclCommGetAsyncError` |
| ^^ | t = 10 min | `checkStatus` 命中超时（host 时钟）<br/>`runAbortHooks` 写本 rank 的 Flight Recorder 文件 |
| ^^ | 再过 15 s | `::abort()`，进程以 SIGABRT 退出<br/>torchrun 下（模式 1）中间多一步 `ncclCommAbort` |
| 没有未完成集合通信的 rank | 全程 | watchdog 认为正常，不 dump、不退出，等着被 torchrun 或调度系统杀掉 |
| watchdog 自己卡在 CUDA / NCCL 调用里 | 全程 | 没有日志、不退出，只能靠作业层面的检查发现 |

Table: 一个 hang 的默认时间线

总纲留给[《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)的问题"为什么会等到 timeout 才暴露"，答案的一半在这里：NCCL kernel 在 GPU 上自旋没有任何错误可报，唯一的信号就是时间。

### 5. `init_process_group(timeout=)` 到底约束什么

`timeout` 存进 `Options::timeout`，每次 `createWork` 时拷给这个 work。它约束三段等待：

- **建组**：在 Store 上等 uniqueId（`store->wait(keys, timeout_)`）；非阻塞 communicator 轮询到初始化完成。阻塞模式下 `ncclCommInitRankConfig` 自己不返回，这一段没有超时。
- **单次集合通信**：从入队到 end event 触发的 host 时间，由 `checkStatus` 判断。
- **Store 操作**：`init_process_group` 用同一个值调 `store.set_timeout`。

它**不**约束 `.item()`、数据加载这类 CPU 上的阻塞；但它们会推迟后面集合通信的入队与执行。

![init_process_group(timeout=) 约束哪几段等待](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-timeout-scope.svg)

### 6. 环境变量速查

默认值与适用范围取自 PyTorch 2.16.0 的 `docs/source/torch_nccl_environment_variables.md`，并在 `nccl2/` 源码里核对过：

| 变量 | 默认 | 作用 |
|---|---|---|
| `TORCH_NCCL_BLOCKING_WAIT` | 0 | `wait()` 阻塞 CPU 轮询；不起 watchdog |
| `TORCH_NCCL_ASYNC_ERROR_HANDLING` | 3 (`SkipCleanUp`) | 超时/错误后的处置模式（0/1/2/3）；torchrun 替 worker 设成 1 |
| `TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC` | 15000 | 终止进程前等多久 |
| `TORCH_FR_BUFFER_SIZE` | 2000 | Flight Recorder 环形缓冲大小；0 关闭 |
| `TORCH_FR_DUMP_ON_TIMEOUT` | 1 | 超时或出错时写 Flight Recorder 文件 |
| `TORCH_FR_WAIT_TIMEOUT_DUMP_MILSEC` | 15000 | 一次 dump 的时限；超过就去掉 Python 栈再试一次 |
| `TORCH_FR_DUMP_TEMP_FILE` | `~/.cache/torch/comm_lib_trace_rank_` | dump 文件前缀，后面接 rank |
| `TORCH_NCCL_ENABLE_TIMING` | 0 | event 带计时，允许 `getDuration()` |
| `TORCH_DIST_NAN_CHECK` | 0 | 每次集合通信前检查输入 NaN，对所有后端有效 |
| `TORCH_NCCL_HIGH_PRIORITY` | 0 | NCCL 内部 stream 用高优先级 |
| `TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK` | 0 | allocator 每个 segment 都向 NCCL 注册（user buffer registration） |
| `TORCH_NCCL_RANKS_PER_ROOT` | 128 | 超过则走多 root 的 scalable init |
| `TORCH_NCCL_CUDA_EVENT_CACHE` | 1 | 复用 event，避免析构 event 时 hang |
| `TORCH_NCCL_USE_COMM_NONBLOCKING` | 0 | 用非阻塞模式创建 communicator |

Table: ProcessGroupNCCL 与 Flight Recorder 的环境变量速查

`TORCH_FR_*` 是主名。以前的 `TORCH_NCCL_TRACE_BUFFER_SIZE`、`TORCH_NCCL_DUMP_ON_TIMEOUT`、`TORCH_NCCL_DEBUG_INFO_TEMP_FILE` 仍作别名读取。另有一批变量设了不报错，也没有任何作用，照搬启动脚本时要清掉：`TORCH_NCCL_NAN_CHECK`、`TORCH_NCCL_DESYNC_DEBUG`、`TORCH_NCCL_ENABLE_MONITORING`、`TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC`、`TORCH_NCCL_PROPAGATE_ERROR`、`TORCH_NCCL_DEBUG_INFO_PIPE_FILE`、`TORCH_NCCL_NONBLOCKING_TIMEOUT`。

[《nccl-tests、调优与排障》的「Flight Recorder：记录什么、怎么开、怎么 dump」一节](/nccl-tests-tuning-and-debugging-hangs.html#4-flight-recorder记录什么怎么开怎么-dump)会展开 Flight Recorder 的用法。

## 九、对照：Gloo、UCC、PyNccl 与对称内存

本篇讲的那套机制（内部 stream、两个 event、`Work`、watchdog）里，有些是 c10d 的要求，有些只是 NCCL 后端的选择，与旁边几个实现对照：

| 实现 | 数据面走谁 | stream | `Work` 与 `wait()` 的语义 | 超时与错误检测 | 什么时候用它 |
|---|---|---|---|---|---|
| `ProcessGroupNCCL` | NCCL kernel 直接读写显存，跨机由 proxy 线程驱动网卡 | 每个 PG 一条内部 stream（`async_op=True` 时用）<br/>`async_op=False` 直接用当前 stream | `WorkNCCL`；`wait()` = 当前 stream 等 end event，CPU 不阻塞 | watchdog 每 1 s 轮询 + Flight Recorder，超时后终止进程 | 训练默认 |
| `ProcessGroupGloo` | CPU 上归约，gloo 的 TCP 或 ibverbs transport；CUDA tensor 先拷到 host | 没有 stream | `AsyncWork` 投进工作队列，由 `Options::threads`（默认 2）条 `pt_gloo_runloop` 线程同步执行；`wait()` 走 `Work::wait` 的条件变量，**真的阻塞 CPU** | 每个 `AsyncWork` 自带 `timeout_` | 进程组初始化、控制面同步、CPU 上的 metadata 交换；不占 SM |
| `ProcessGroupUCC` | UCX / UCC 的传输层 | 自己的内部 stream + `ucc_ee_h cuda_ee`（UCC 的 execution engine） | `WorkUCC`；非阻塞时 `fence->block(getCurrentCUDAStream())`，与 NCCL 后端同形；阻塞模式下主线程在 `while (!isCompleted())` 里空转 | `progress_thread` 推进请求，超时由 UCC 以 `UCC_ERR_TIMEOUT` 作为 status 返回；UCC 没有 abort | 需要适配多种网络时；NVIDIA GPU 上性能通常不及 NCCL |
| vLLM 的 `PyNcclCommunicator` | 同样是 NCCL kernel，但 `ctypes` 直接调 `libnccl.so` | `stream=None` 时取 `current_stream()`，没有内部 stream | 没有 `Work`、没有 event、没有 shelf | 没有：靠上层健康检查 | 推理：要 stream 控制权与 CUDA Graph 可捕获性 |
| `SymmetricMemory` 的算子 | kernel 自己 load/store 对端显存，不经过 communicator | 就在当前 stream 上 | 没有 `Work`；同步靠 signal pad 的 `put_signal` / `wait_signal` / `barrier` | 没有 | 节点内、NVLink 全互联、小消息要最低延迟 |

Table: 五种实现在 stream、Work 与超时检测上的对照

### 1. Gloo：CPU 线程池，没有 stream

`ProcessGroupGloo`（`ProcessGroupGloo.hpp`）是 CPU 后端：`Options::threads` 默认 2，构造函数起 `threads_` 个工作线程，每次集合通信封装成 `AsyncWork` 投进队列，工作线程用 gloo 的算法（TCP 或 ibverbs transport）在 CPU 上做归约。它的 `Work::wait()` 是真正的 CPU 等待——等工作线程做完。对 CUDA tensor 它会先拷到 host。Gloo 的价值在于不依赖 GPU：进程组初始化、小的控制面同步（`dist.barrier(group=gloo_group)`）、CPU 上的 metadata 交换都可以用它，避免在 NCCL 上做 1 元素的 all_reduce 占 SM。

![Gloo 处理一个 CUDA tensor：拷到 host、工作线程归约、再拷回](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-gloo-cuda-tensor.svg)

### 2. UCC：另一种 GPU 后端

`ProcessGroupUCC`（`ProcessGroupUCC.hpp`）基于 UCX/UCC，同样支持 CUDA tensor：它有自己的 `stream` 与 `ucc_ee_h cuda_ee`（execution engine），集合通信在这条 stream 上触发。结构与 NCCL 后端相似（内部 stream、`WorkUCC`），差别在于底层用 UCX 的传输层而不是 NCCL 的 channel/proxy 模型，对 RDMA 与多种网络的适配更灵活，在 NVIDIA GPU 上性能通常不及 NCCL。它说明 c10d 的抽象是对的：换后端不需要改任何用户代码。

![ProcessGroupNCCL 与 ProcessGroupUCC：哪些层一样，哪些不同](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-nccl-vs-ucc.svg)

### 3. vLLM 的 PyNccl：为什么绕开 ProcessGroupNCCL

vLLM v0.35.0 的 `vllm/distributed/device_communicators/pynccl_wrapper.py` 用 `ctypes.CDLL(so_file)` 直接加载 `libnccl.so`（路径由 `VLLM_NCCL_SO_PATH` 或 `find_nccl_library()` 决定），声明 `ncclCommInitRank`、`ncclAllReduce`、`ncclGroupStart` 等函数签名；`pynccl.py` 的 `PyNcclCommunicator.all_reduce(in_tensor, out_tensor=None, op=ReduceOp.SUM, stream=None)` 在 `stream is None` 时取 `current_stream()` 作为 NCCL kernel 的 stream；`bind_stream(stream)` 可以给某条 stream 单独建一个 communicator，两条 stream 上的集合通信就不会共用一个。它仍然用 PyTorch 的 `ProcessGroup`（构造函数里断言 `dist.get_backend(group) != dist.Backend.NCCL`，实践中是 Gloo）或 vLLM 自己的 `StatelessProcessGroup` 做 rendezvous 与 uniqueId 广播，但数据面完全不经过 `ProcessGroupNCCL`。

为什么推理引擎要这么做，本篇只给结论，[《推理侧的通信：custom all-reduce 与 KV 传输》](/inference-communication-custom-all-reduce-and-kv-transfer.html)展开：

- **stream 控制。** 推理引擎自己管理 stream，希望 all_reduce 就排在当前 stream 上（与本篇第四章的同步模式相同），不需要 `WorkNCCL`、event、shelf 这些为"异步 + 重叠"设计的机制；decode 阶段每层一次几十 KB 的 all_reduce，每次多几微秒的 host 开销都算钱。
- **CUDA Graph 捕获。** vLLM 把整个 decode step 捕获成 CUDA Graph 回放；`ProcessGroupNCCL` 在捕获时不把 work 放进队列，而是让它的 event 跟着 graph 一起存活，这些回放里的集合通信没有超时检测；既然用不上，直接调 `ncclAllReduce` 更简单。
- **不需要 watchdog。** 推理进程的 hang 由上层的健康检查处理，不需要一条超时后直接 `::abort()` 进程的线程。

代价是失去了超时检测与异步错误处理，这在训练里不可接受，在推理里由外部机制补。

![PyNccl 与 ProcessGroupNCCL 的一次 all_reduce：少走了哪几步](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-pynccl-vs-pg.svg)

### 4. 对称内存：让 kernel 直接读写对端显存

`torch/csrc/distributed/c10d/symm_mem/` 是 PyTorch 自己的低延迟通信原语层。`SymmetricMemory.hpp` 的注释定义了它：每个 rank 分配同样大小的一块显存，`rendezvous()` 一次性交换句柄，之后每张卡拿到所有 peer 的 buffer 指针（`get_buffer_ptrs` / `get_buffer_ptrs_dev`）与 signal pad 指针，任何 CUDA kernel 都可以直接对对端显存做 load/store，用 signal pad 上的 `put_signal` / `wait_signal` / `barrier` 做同步。CUDA 后端的实现（`CUDASymmetricMemory.cu`）用 `cuMemCreate` + `cuMemExportToShareableHandle` / `cuMemImportFromShareableHandle`（POSIX fd 或 FABRIC 句柄）建立跨进程映射，支持 NVLink 上的 multicast（`cuMulticastCreate`，NVLS 硬件归约）。Python 侧 `torch.distributed._symmetric_memory` 提供 `empty()`、`rendezvous()`、`set_backend("CUDA" | "NCCL" | "NVSHMEM")`，以及一组算子：`one_shot_all_reduce`、`two_shot_all_reduce_`、`multimem_all_reduce_`、`multimem_one_shot_all_reduce`（`CUDASymmetricMemoryOps.cu` 里注册）。

它与 NCCL 的关系是**互补而非替代**。NCCL 的 all_reduce 是一个通用 kernel：握手、按 channel 切分、ring/tree 多步、协议 flag，对几十 KB 的消息这些固定开销就是全部时间（[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)的 α）。对称内存提供的三个变体，按消息从小到大各管一段：

1. **one-shot**：一步做完——每张卡直接读所有 peer 的输入、本地求和、写自己的输出，没有多步、没有 proxy、没有 channel 调度，延迟接近一次 NVLink 往返加一次 barrier。代价是每张卡都要读满 n 份数据，所以只在节点内、NVLink 全互联、消息小到"多读几倍数据比多走几步更便宜"时占优。
2. **two-shot**：先 reduce_scatter 再 all_gather，把每张卡搬的数据量降到与 ring 相同，适合稍大的消息。
3. **multimem**：用 NVLS 硬件在 NVSwitch 上归约，进一步省掉 SM 上的求和。

![对称内存的 one-shot 与 two-shot all_reduce：r0 各读多少](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-one-shot-vs-two-shot.svg)

`set_backend("NCCL")` 则让对称内存的分配走 NCCL 的 window 注册接口（`NCCLSymmetricMemory.cu` 里的 `ncclMemAlloc` + `ncclCommWindowRegister(..., NCCL_WIN_COLL_SYMMETRIC)`；`nccl_dev_cap.hpp` 规定 `NCCL_VERSION_CODE >= NCCL_VERSION(2, 27, 0)` 才定义 `NCCL_HAS_SYMMEM_SUPPORT`，2.28 起再加 `NCCL_HAS_SYMMEM_DEVICE_SUPPORT`），把 NCCL 自己的设备端能力暴露出来。

[《推理侧的通信》](/inference-communication-custom-all-reduce-and-kv-transfer.html#三看一看custom-all-reduce-的实现)会拿 vLLM 的 custom all-reduce、对称内存、NCCL 三者在 decode 阶段的延迟做对照。**它们都在打 α 的账**，而 NCCL 的 α 里，ProcessGroupNCCL 那一层（Python 调用、`Work` 构造、event record、watchdog 入队）通常只占几微秒，大部分在 NCCL kernel 内部。

## 十、本文小结

### 1. 要点回顾

- **分层**：dist.all_reduce → ProcessGroup（dispatcher 算子 c10d::allreduce_）→ Backend → ProcessGroupNCCL::all_reduce → ncclAllReduce
- **Store**：TCPStore 只做控制面：rendezvous、ncclUniqueId 分发（root set、所有 rank wait）；出错时不经它互相通知
- **建组即创建**：绑定设备时就建 communicator，超过 TORCH_NCCL_RANKS_PER_ROOT 走多 root；new_group 默认用 ncclCommSplit；channel 建连仍在第一次集合通信
- **对象**：每个组一个 communicator、一条内部 stream、一个 dependency_event_，send / recv 也用它们；每次操作一个 WorkNCCL，带 start / end event
- **同步模式**：async_op=False：kernel 排在当前 stream，CPU 不阻塞，靠 stream 顺序保证正确
- **异步模式**：async_op=True：NCCL stream 等当前 stream 的 event → kernel → record end event；wait() = 当前 stream 等 end event
- **CPU 阻塞**：只有建组、TORCH_NCCL_BLOCKING_WAIT、显式 timeout、barrier、用户自己的同步才阻塞 CPU
- **核心问题**：返回 ≠ 开始，wait 返回 ≠ 完成；wait 前碰 t（读或写）= 数据竞争；del t 安全（shelf 持有）
- **生命周期**：输入放进 InputTensorShelf，wait() 里先 block 再清空；不 wait 则由下一次集合通信清空
- **重叠**：条件：不同 stream + 无隐式同步 + SM 有余量；杀手：.item()、synchronize、cudaFree、wait 放早、同 stream
- **合并**：只有拼成一块连续显存（DDP bucket）才省 α；_coalescing_manager 仍是 N 次 kernel launch，只合并句柄；send / recv 用 batch_isend_irecv
- **函数式**：_functional_collectives 让通信成为算子；AsyncCollectiveTensor 首次使用时 wait；compile 默认就会做不增加峰值显存的重排
- **超时**：watchdog 每 1 s 查异步错误与 host 时钟超时；发现的 rank 写 Flight Recorder，等 15 s，SIGABRT；没有超时 work 的 rank 可能不留 dump
- **对照**：Gloo 是 CPU 线程池；PyNccl 直接调 libnccl 拿 stream 控制权；对称内存打 α 的账，与 NCCL 互补

### 2. 排障检查项

框架这一层出问题时先看这些：

- **现象：重叠没发生**
  - profiler 里 NCCL kernel 与计算 kernel 是否在不同 stream 行；同一行 → `async_op` 没开或用了同步模式
  - 两者之间 CPU 行上有没有 `cudaStreamSynchronize` / `cudaDeviceSynchronize` / 非 Async 的 `cudaMemcpy` / `cudaFree`
  - `wait()` 的 `cudaStreamWaitEvent` 是不是紧跟 all_reduce（wait 放早了）
  - 显存是否逼近上限（`cudaFree` 频发）→ 试 `expandable_segments:True`
  - GEMM 是否占满 SM → 试 `TORCH_NCCL_HIGH_PRIORITY=1` 或限制 `NCCL_MAX_CTAS`
  - NCCL kernel 远长于 α-β 预测 → 对照各 rank trace 找 straggler，不是带宽问题
- **现象：结果错 / 不稳定**
  - `async_op=True` 之后 `wait()` 之前是否读写了参与通信的 tensor
  - `wait()` 是否在使用结果的那条 stream 上调
  - 输入是否在别的 stream 上产生而当前 stream 没等它
  - 多个 process group 是否共享 buffer 而没加依赖
- **现象：hang / timeout**
  - 是启动阶段（Store 上等 `nccl_storekey_…` 超时 → rank 0 没起来或网络配置）还是运行阶段
  - 哪些 rank 有 dump、哪些没有；没有的先查，它多半是掉队者。有的用 `fr_trace` 对齐各 rank
  - 集合通信前面是否有长时间的 CPU 阻塞（checkpoint、数据加载）—— host 时钟超时
  - 过了 10 分钟仍不报错、不退出 → 这个 rank 没有未完成的集合通信，或 watchdog 自己卡在 CUDA / NCCL 调用里：`py-spy dump --native` 看栈
  - 退出时不想调 `ncclCommAbort` → torchrun 下要显式设 `TORCH_NCCL_ASYNC_ERROR_HANDLING=3`

### 3. 本篇涉及的源码与工具位置

| 主题 | 路径 | 函数 / 类 / 符号 |
|---|---|---|
| Python 入口 | `torch/distributed/distributed_c10d.py` | `init_process_group`、`_new_process_group_helper`、`_nccl2_device`、`_get_split_source`、`all_reduce`、`_coalescing_manager`、`_CoalescingManager`、`new_group`、`barrier` |
| 默认超时 | `torch/distributed/constants.py` | `default_pg_timeout`、`default_pg_nccl_timeout` |
| rendezvous | `torch/distributed/rendezvous.py` | `rendezvous`、`_create_c10d_store` |
| ProcessGroup 外壳 | `torch/csrc/distributed/c10d/ProcessGroup.hpp` / `.cpp` | `ProcessGroup::allreduce`（dispatcher）、`BackendType`、`WorkRegistry`、`register_work`、`wait_tensor` |
| 算子注册 | `torch/csrc/distributed/c10d/Ops.cpp` | `c10d::allreduce_`、`IMPL_ALLREDUCE` |
| Backend 接口 | `torch/csrc/distributed/c10d/Backend.hpp` | `Backend::allreduce`、`supportsCoalescing`、`startCoalescing`、`endCoalescing`、`Options::timeout`、`kBackendDefaultTimeout` |
| Work 接口 | `torch/csrc/distributed/c10d/Work.hpp` / `.cpp` | `Work::wait`、`synchronize`、`isCompleted`、`blockCurrentStream`、`getFuture`、`kNoTimeout` |
| NCCL 后端入口 | `torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCLBackend.cpp` | `allreduce`、`allreduce_coalesced`、`coalesceWorks`、`startCoalescing`、`endCoalescing`、`setBoundDeviceId`、`ensureInitialized`、`runAbortHooks` |
| NCCL 后端实现 | `torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp` / `.cpp` | `ProcessGroupNCCL`、`init`、`initNcclResources`、`split`、`all_reduce`、`sendImpl`、`batch_op_issue`、`barrierImpl`、`handleWatchdogFailure`、`abortProcess` |
| stream、入队与 watchdog | `torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCLUtils.cpp` | `getOperationStream`、`createWork`、`enqueueWork`、`checkAndAbortIfTimedOutOrError`、`checkWorkQueue`、`timeoutWatchdog` |
| 一次操作 | `torch/csrc/distributed/c10d/nccl2/WorkNCCL.hpp` / `.cpp`、`WorkNCCLQueue.cpp` | `WorkNCCL`、`State`、`InputTensorShelf`、`NCCLEventPool`、`wait`、`synchronizeInternal`、`checkStatus`、`garbageCollect`、`completedInputTensors_` |
| 创建 communicator | `torch/csrc/distributed/c10d/nccl2/NCCLBootstrap.cpp` | `exchangeUniqueIds`、`createNcclComm` |
| 选项与环境变量名 | `torch/csrc/distributed/c10d/NCCLCommon.hpp` | `NCCLOptions`、`ErrorHandlingMode`、`kProcessGroupNCCLDefaultTimeout`、`TORCH_NCCL_*` 声明 |
| 钩子 | `torch/csrc/distributed/c10d/hooks/` | `FlightRecorderHook`、`HealthCheckHook`、`NanCheckHook` |
| Store | `torch/csrc/distributed/c10d/TCPStore.hpp` / `.cpp` | `TCPStore`、`TCPStoreOptions`（`isServer`、`useLibUV`、`waitWorkers`） |
| 函数式集合通信 | `torch/distributed/_functional_collectives.py`、`torch/csrc/distributed/c10d/Functional.cpp` | `all_reduce`、`wait_tensor`、`AsyncCollectiveTensor`、`_maybe_wrap_tensor`、`allow_inflight_collective_as_graph_input_ctx`、`c10d::all_reduce_` |
| 编译重排 | `torch/_inductor/config.py`、`torch/_inductor/comms.py` | `aten_distributed_optimizations.enable_simple_overlap`、`simple_overlap`、`reorder_for_compute_comm_overlap_passes` |
| Caching Allocator | `c10/cuda/CUDACachingAllocator.cpp` | `recordStream`、`release_cached_blocks`、`synchronize_and_free_events`、`expandable_segments` |
| 对称内存 | `torch/csrc/distributed/c10d/symm_mem/` | `SymmetricMemory.hpp`（`get_buffer_ptrs`、`barrier`、`put_signal`、`wait_signal`、`rendezvous`、`set_backend`）、`CUDASymmetricMemory.cu`、`CUDASymmetricMemoryOps.cu`（`one_shot_all_reduce`、`two_shot_all_reduce_`、`multimem_all_reduce_`、`multimem_one_shot_all_reduce`）、`NCCLSymmetricMemory.cu`、`nccl_dev_cap.hpp`（`NCCL_HAS_SYMMEM_SUPPORT`） |
| 对称内存 Python | `torch/distributed/_symmetric_memory/__init__.py` | `empty`、`rendezvous`、`set_backend`、`get_backend`、`put_signal`、`wait_signal` |
| 其他后端 | `torch/csrc/distributed/c10d/ProcessGroupGloo.hpp`、`ProcessGroupUCC.hpp` | `ProcessGroupGloo::AsyncWork`、`Options::threads`；`ProcessGroupUCC::WorkUCC`、`cuda_ee`、`stream` |
| NCCL 侧旋钮 | `nccl/src/tuning/tuning_general.cc`、`src/init.cc`、`src/device/common.h` | `NCCL_NTHREADS`、`NCCL_MAX_CTAS` / `NCCL_MIN_CTAS`、`ncclDevKernel_*` |
| vLLM 对照（v0.35.0） | `vllm/distributed/device_communicators/pynccl_wrapper.py`、`pynccl.py` | `ctypes.CDLL`、`VLLM_NCCL_SO_PATH`、`find_nccl_library`、`PyNcclCommunicator.all_reduce(in_tensor, out_tensor=None, op, stream=None)`、`bind_stream` |

Table: 本篇涉及的源码与工具位置

### 4. comm-probe 本篇增量：`overlap_bench.py`

**做什么。** 用 `torchrun` 在 n 张卡上跑：单独 GEMM、单独 all_reduce、两者在两条 stream 上重叠，报告三者的 GPU 时间与重叠率；然后逐个开启"重叠杀手"（`.item()` 读归约结果、`cudaFree`、`wait()` 放早、`torch.cuda.synchronize()`）重跑，对比重叠率掉了多少；每种模式各录一份 `torch.profiler` trace 供对照。

**输入。** `--size-mb`（all_reduce 消息大小，默认 25，对应 DDP bucket）、`--gemm`（方阵边长，默认 8192）、`--iters`、`--killer {none,item,frag,early_wait,sync}`、`--trace-dir`。

**输出。** 每个 rank 一行：`gemm_ms`、`ar_ms`、`both_ms`、`overlap = (gemm_ms + ar_ms - both_ms) / min(gemm_ms, ar_ms)`（1.0 为完全重叠，0 为串行），以及 trace 文件路径。

关键实现：

```python title="comm-probe/overlap_bench.py 关键实现"
# comm-probe/overlap_bench.py（节选，约 100 行；完整脚本另附）
import argparse, os, time
import torch, torch.distributed as dist
from torch.profiler import profile, ProfilerActivity

def timed(fn, iters, warmup=5):
    """用 CUDA event 计时，返回中位数 ms；全程不调 synchronize 以免自己成为杀手。"""
    for _ in range(warmup):
        fn()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()          # 只在整轮结束后同步一次
    ts = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return ts[len(ts) // 2]

def make_ops(args, dev):
    a = torch.randn(args.gemm, args.gemm, device=dev, dtype=torch.bfloat16)
    b = torch.randn(args.gemm, args.gemm, device=dev, dtype=torch.bfloat16)
    buf = torch.randn(args.size_mb * 1024 * 1024 // 4, device=dev)   # fp32
    def gemm():
        return a @ b
    def ar():
        dist.all_reduce(buf)          # 同步模式：kernel 排在当前 stream
    def both():
        # 正确的重叠写法：先发通信（进内部 stream），再发计算（当前 stream），最后 wait
        work = dist.all_reduce(buf, async_op=True)
        killer_between(args, buf, work)
        c = a @ b
        work.wait()                   # 只让当前 stream 等 end event，CPU 不阻塞
        return c
    return gemm, ar, both

def killer_between(args, buf, work):
    """在 all_reduce 发出之后、GEMM 发出之前插入一个重叠杀手。"""
    k = args.killer
    if k == "none":
        return
    if k == "item":
        # 先 wait() 再读归约结果：CPU 停到通信完成，GEMM 无法提前入队。
        # 读 buf 以外的 tensor 只等当前 stream，不等 NCCL stream，重叠只少一小段。
        work.wait()
        _ = buf[0].item()
    elif k == "early_wait":
        work.wait()                   # 当前 stream 立刻等 NCCL：GEMM 排到通信之后，GPU 上串行
    elif k == "sync":
        torch.cuda.synchronize()      # device 级同步，两条 stream 都被等
    elif k == "frag":
        # 显存紧张时 allocator 会走 release_cached_blocks → cudaFree（隐式设备同步）。
        # 真实任务里何时触发取决于碎片；这里用 empty_cache() 走同一条路径，每次都能触发。
        big = torch.empty(2**20 * 200, device=buf.device, dtype=torch.uint8)
        del big
        torch.cuda.empty_cache()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size-mb", type=int, default=25)
    p.add_argument("--gemm", type=int, default=8192)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--killer", default="none", choices=["none", "item", "frag", "early_wait", "sync"])
    p.add_argument("--trace-dir", default="traces")
    args = p.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    dev = torch.device("cuda", local_rank)
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", device_id=dev)      # 绑定本 rank 的卡；channel 建连仍在首个 all_reduce，靠 warmup 排除

    gemm, ar, both = make_ops(args, dev)
    gemm_ms, ar_ms = timed(gemm, args.iters), timed(ar, args.iters)
    both_ms = timed(both, args.iters)
    overlap = (gemm_ms + ar_ms - both_ms) / max(min(gemm_ms, ar_ms), 1e-6)

    os.makedirs(args.trace_dir, exist_ok=True)
    trace = f"{args.trace_dir}/overlap_{args.killer}_rank{dist.get_rank()}.json"
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            both()
        torch.cuda.synchronize()
    prof.export_chrome_trace(trace)

    print(f"[rank {dist.get_rank()}] killer={args.killer:10s} gemm={gemm_ms:7.3f} ms  "
          f"ar={ar_ms:7.3f} ms  both={both_ms:7.3f} ms  overlap={overlap:5.2f}  trace={trace}")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
```

运行方式：

```bash title="overlap_bench.py 的五种 killer 运行方式"
torchrun --nproc_per_node=8 overlap_bench.py --killer none
torchrun --nproc_per_node=8 overlap_bench.py --killer item
torchrun --nproc_per_node=8 overlap_bench.py --killer early_wait
torchrun --nproc_per_node=8 overlap_bench.py --killer frag
torchrun --nproc_per_node=8 overlap_bench.py --killer sync
```

**在 trace 里看什么。** 用 Chrome 的 `chrome://tracing` 或 Perfetto 打开 `overlap_none_rank0.json`：

- 找到两行 GPU stream。一行有 `ncclDevKernel_AllReduce_*`，另一行有 GEMM kernel（cuBLAS 的 `*gemm*` / `*cutlass*` 名字）。`none` 模式下两者的时间段应该重叠，`both_ms` 接近 `max(gemm_ms, ar_ms)`，`overlap` 接近 1。
- 切到 `early_wait`：kernel 仍然在两行，但 GEMM 的起点被推到 NCCL kernel 结束之后；CPU 行上 `cudaStreamWaitEvent` 紧跟着 `ncclAllReduce`。`both_ms ≈ gemm_ms + ar_ms`，`overlap ≈ 0`。这是"CPU 看似异步、GPU 实际串行"的标准样本。
- 切到 `item`：CPU 行上出现 `cudaMemcpyAsync` 后跟 `cudaStreamSynchronize`（或直接 `cudaMemcpy`），GPU 行上 NCCL kernel 独自跑完，再隔一小段空洞 GEMM 才开始。`overlap` 应在 0 附近或略小于 0。
- 切到 `frag`：CPU 行上出现 `cudaFree`，其前后所有 GPU 行同时静止。`cudaFree` 等到 NCCL kernel 跑完才返回，GEMM 只能排在它后面，`overlap` 掉到 0 附近。脚本里每次都触发；真实任务里何时发生取决于 allocator 状态，这正是它难以从日志上定位的原因。
- 切到 `sync`：`cudaDeviceSynchronize` 出现在两个 kernel 之间，效果与 `item` 类似，但它不需要先 `wait()`：device 级同步本来就等所有 stream。

**与理论对照。** 把 `ar_ms` 与[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html#4-comm-probe-本篇增量cost_modelpy)的 `cost_model.py` 给出的 ring 预测比：8 卡 NVSwitch 上 25 MB 的 all_reduce 理论带宽项约 97 µs（450 GB/s 单向），走 NCCL ring（PyNccl）路径时公开实测约 0.13～0.2 ms，即理论项的 1.3～1.6 倍；开 NCCL 对称内存的多播归约还能更低（小消息端则更接近 α 主导）；`gemm_ms` 与 $$2 \cdot 8192^3 / (990 \times 10^{12})\ \text{s} \approx 1.1\ \text{ms}$$ 比。若 `none` 模式下 `both_ms` 明显大于 `max(gemm_ms, ar_ms)` 而 trace 上确实重叠，差额就是 SM 竞争的代价，可以用 `TORCH_NCCL_HIGH_PRIORITY=1` 或调 `NCCL_MAX_CTAS` 观察变化。

到这里，comm-probe 有了检查框架层的工具：`cost_model.py` 说通信该多快、`topo_map.py` 说链路能多快、`nccl_log_reader.py` 说 NCCL 选了什么、`overlap_bench.py` 说框架有没有把通信藏起来。[《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)把这些工具和 nccl-tests 一起用到完整的测量与排障流程上：带宽曲线怎么读、哪个环境变量动哪一层、一个 64 卡任务在第 3000 步 hang 住时怎么在一小时内找到掉队的 rank。

> **一个 64 卡训练任务在第 3000 步 hang 住，所有 rank 的日志都停在 all_reduce。是谁的问题、是哪一次 all_reduce、为什么会等到 timeout 才暴露？**

## 十一、自测

1. `dist.all_reduce(t)`（同步模式）为什么 CPU 也不阻塞？正确性靠什么保证？

   <details markdown="1"><summary>答案</summary>

   同步模式把 NCCL kernel 直接排在**当前** stream 上；CPU 立刻返回，后续在同一 stream 上的 kernel 自然排在它之后——靠 stream 顺序保证正确，没有任何 CPU 等待。

   </details>

2. `TCPStore` 在通信里承担什么？数据走它吗？

   <details markdown="1"><summary>答案</summary>

   只做控制面：rendezvous（大家找到彼此）、`ncclUniqueId` 分发（root 写、所有 rank 等 key 出现）；数据全部走 NCCL 的 stream / 网络，Store 一个字节都不传。

   </details>

3. ProcessGroupNCCL 什么时候创建 NCCL communicator？`TORCH_NCCL_RANKS_PER_ROOT` 管什么？

   <details markdown="1"><summary>答案</summary>

   建组时：`init_process_group` 总会为这个 rank 选出一张卡，绑定设备时就创建 communicator，所以有 rank 没起来会卡在建组这一步。把 `Options.lazy_init` 设成 `True` 才推迟到第一次操作。第一次集合通信仍然慢，因为 channel 建连在那时才做。rank 数超过 `RANKS_PER_ROOT` 时用多个 root 分发 uniqueId，避免大规模初始化时 rank 0 成为瓶颈。

   </details>

4. 把几十个几 KB 的梯度各做一次 all_reduce、用 `_coalescing_manager` 包起来、拼成一个 bucket 再做，三种做法的时间差在哪？

   <details markdown="1"><summary>答案</summary>

   每次调用付一次 $$\alpha$$（launch、握手、步数）。`_coalescing_manager` 只把 Python 与 dispatcher 的往返合成一次、返回一个 Work，C++ 里仍是逐个 tensor 一次 `ncclAllReduce`、一次 kernel launch，$$\alpha$$ 一次都没少。拼成一块连续显存再做一次 all_reduce，才把 N 次 $$\alpha$$ 变成 1 次——DDP 的梯度桶（25 MiB）就是这么做的。

   </details>

5. profiler 里 NCCL kernel 与计算 kernel 在同一行、没有重叠——列出三个最可能的原因。

   <details markdown="1"><summary>答案</summary>

   用了同步模式（kernel 排在当前 stream）或 `async_op` 没开；两者之间有隐式同步（`.item()`、`cudaStreamSynchronize`、非 Async 的 `cudaMemcpy`、显存紧张导致的 `cudaFree`）；`wait()` 紧跟在 all_reduce 后面（放早了，让计算 stream 立刻等通信）。

   </details>

[^q0]: 不一定。`ProcessGroupNCCL::all_reduce` 让内部的 NCCL stream 等待当前计算 stream 的 event，把 `ncclAllReduce` 的 kernel 排进 NCCL stream，记录 end event，返回 `WorkNCCL`——CPU 只是把工作入队；kernel 何时真的跑取决于计算 stream 上此前的工作何时完成以及 SM 是否有余量。详见[第三章](#三processgroupnccl-的对象模型)、[第四章](#四stream-语义一次-all_reduce-的-streamevent-之舞)。
[^q1]: 也不一定。`wait()` = 让**当前 stream** `cudaStreamWaitEvent` 那个 end event——它在 GPU 侧建立顺序：当前 stream 后续的 kernel 会等通信完成；CPU 不阻塞、立刻返回。只有 `TORCH_NCCL_BLOCKING_WAIT`、显式 timeout、`barrier` 或用户自己的 `synchronize` 才阻塞 CPU。详见[第四章](#四stream-语义一次-all_reduce-的-streamevent-之舞)、[第六章](#六async_optrue-与计算通信重叠)。
[^q2]: 在 `wait()` 之前在当前 stream 上读或写 `t` 是数据竞争——那些 kernel 与 NCCL kernel 在两条 stream 上并行，结果未定义；`wait()` 之后再碰是安全的。`del t` 反而安全：`WorkNCCL` 把输入放进 `InputTensorShelf`，`wait()` 里先让当前 stream 等通信、再清空它；不 wait 则等 kernel 完成后由下一次集合通信清空，显存不会在 kernel 跑完前被释放。这套 stream + event 编排正是重叠的来源，也是它失效的来源：同 stream、`.item()`、`synchronize`、`cudaFree`、`wait()` 放太早都会把重叠杀掉。详见[第五章](#五输入-tensor-的生命周期与-caching-allocator)、[第六章](#六async_optrue-与计算通信重叠)。
