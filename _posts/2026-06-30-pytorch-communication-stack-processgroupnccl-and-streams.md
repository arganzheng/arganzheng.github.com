---
layout: post
series: communication-and-interconnect
title: "通信与互联（05）：PyTorch 的通信栈——ProcessGroupNCCL、stream 语义与计算通信重叠"
subtitle: "PyTorch's Communication Stack: ProcessGroupNCCL, Stream Semantics, and Compute-Communication Overlap"
tags: [NCCL, RDMA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-10
---

[《NCCL 架构：拓扑探测、channel、算法与协议》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)沿着 `ncclAllReduce` 走完了 NCCL 内部的全部路径：bootstrap、拓扑探测、ring/tree 搜索、transport 建连、调优表、enqueue、一个 kernel 里 nChannels 个 block 各跑一条环，跨机时由 proxy 线程替 GPU 驱动网卡。那一篇的结论可以压缩成一句话：**NCCL 是一个把集合通信编译成 CUDA kernel 的库，`ncclAllReduce(sendbuf, recvbuf, count, dtype, op, comm, stream)` 的最后一个参数决定了这个 kernel 排进哪条队列**。这一篇就从这最后一个参数开始。

绝大多数人不直接调 NCCL，而是写 `dist.all_reduce(t)`。这一行 Python 与 `ncclAllReduce` 之间隔着 PyTorch 的 c10d 层：`distributed_c10d.py` → `ProcessGroup` → `Backend` → `ProcessGroupNCCL`。这一层做的事情不多，但每一件都直接决定性能与正确性：communicator 什么时候创建、NCCL kernel 排到哪条 stream、返回的 `Work` 对象里存了什么、`wait()` 等的是谁、输入 tensor 在通信结束前会不会被 Caching Allocator 回收、超时由哪个线程发现、发现之后做什么。这些机制在文档里各有一两句话，但要把"重叠为什么没发生"、"为什么 hang 到 10 分钟才报错"这类问题解释清楚，只能去读 `ProcessGroupNCCL.cpp`。

本篇只讲通信层的视角。DDP 的 bucket 怎么划、FSDP 怎么分片、流水线怎么排 micro-batch，都不在范围内——它们决定"发什么、发多大、什么时候发"，本篇讨论的是"发出去之后 PyTorch 与 GPU 之间发生了什么"。DDP 的 bucket 会作为例子出现一次，用来说明合并小消息为什么能把[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)的 α-β 模型里的延迟项变成带宽项。

总纲给本篇的核心问题是：

> **`work = dist.all_reduce(t, async_op=True)` 返回时，通信开始了吗？[^q0] `work.wait()` 返回时，通信完成了吗？[^q1] 在此期间修改 `t` 会发生什么？[^q2]**

三个问题的标准答案都是"不一定"，但"不一定"不是可操作的答案。本篇要用 stream 与 event 把它们换成精确的陈述：哪条 stream 上排了什么、哪个 event 被谁等待、CPU 在哪一行真的停下来。

依照系列惯例，本文的性能数字要么是可推导的理论值（标称带宽、α-β 模型），要么是"通常能达到"的区间，均标注"非实测"；带宽数字每次出现都区分"单向"与"双向合计"。源码以 PyTorch 2.12（v2.12.0，2026-05-11 发布）为准，NCCL 以 2.28.9 为准，vLLM 的对照部分以 v0.23.0 为准；c10d 这一层在 2.x 各版本之间改动不小（内部 stream 的使用条件、tensor 生命周期方案、错误处理默认值都变过），文中会在相应处标注"以你手上的版本为准"。

## 一、总览：从 `dist.all_reduce` 到 `ncclAllReduce` 的四层

本篇沿着一次 `dist.all_reduce` 走：第二、三章是调用到达 `ProcessGroupNCCL` 之前要建好的分层与对象，第四章是它在 stream 上做了什么，核心问题在那里回答；第五、六章是 kernel 排出去之后输入 tensor 何时能回收、通信能不能与计算重叠，第七章是 `torch.compile` 用的另一套入口，第八章是出错与超时，第九章换掉后端做对照。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一次 dist.all_reduce 先经 c10d 分层到 ProcessGroupNCCL，再看它在 stream 上的排法，以及之后的 tensor 回收、重叠、编译入口、超时与其他后端
flowchart TB
    subgraph PRE["调用到达之前要建好的（第二、三章）"]
        direction TB
        A["<b>c10d 的分层（第二章）</b><br/>• init_process_group 与 Store<br/>• ncclUniqueId 经 Store 分发<br/>• new_group 与 ncclCommSplit"]
        B["<b>ProcessGroupNCCL 的对象模型（第三章）</b><br/>• communicator 按 deviceKey 懒创建<br/>• WorkNCCL 的起止 event<br/>• 内部 stream 从全局池借来"]
        A -->|"调用到达 ProcessGroupNCCL"| B
    end
    C["<b>stream 语义（第四章）</b><br/>• collective() 的七步<br/>• 同步模式排在当前 stream，异步模式排在内部 stream<br/>• wait() 等的是 event，CPU 何时真的阻塞"]
    subgraph POST["kernel 排出去之后（第五、六章）"]
        direction TB
        D["<b>输入 tensor 的生命周期（第五章）</b><br/>• Caching Allocator 跨 stream 回收的危险<br/>• recordStream 换成 stash 到 TensorShelf"]
        E["<b>计算通信重叠（第六章）</b><br/>• GPU 上并发的条件与重叠杀手<br/>• profiler 里怎么看<br/>• 合并小消息与 DDP bucket"]
        D -->|"回收安全了，再看能不能与计算并行"| E
    end
    F["<b>函数式集合通信（第七章）</b><br/>• AsyncCollectiveTensor 与 wait_tensor<br/>• torch.compile 重排通信"]
    G["<b>错误处理与超时（第八章）</b><br/>• watchdog 每 100 ms 查一遍 work<br/>• 超时后的四种处置<br/>• heartbeat monitor"]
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
- **输入 tensor 的生命周期**：通信 stream 还在读的块，不能被计算 stream 上的分配复用，PyTorch 2.12 用 stash 代替 `recordStream` 解决（[第五章](#五输入-tensor-的生命周期与-caching-allocator)）。
- **计算通信重叠**：异步模式只是让两条 stream 有机会并行，真正重叠还要 SM、依赖和调用顺序都允许（[第六章](#六async_optrue-与计算通信重叠)）。
- **函数式集合通信**：通信返回一个 tensor 而不是 `Work`，编译器才能把它当成图里的节点来移动（[第七章](#七函数式集合通信与-torchcompile)）。
- **错误处理与超时**：GPU 上的 kernel 自己不会超时，计时和处置都在 watchdog 线程里（[第八章](#八错误处理与超时watchdog-与-heartbeat-monitor)）。
- **对照**：其他后端在同样几个问题上的不同答案，反过来说明 `ProcessGroupNCCL` 每个设计是为了什么（[第九章](#九对照gloouccpynccl-与对称内存)）。

### 1. 一次调用穿过的层次

![dist.all_reduce 一次调用穿过的层次](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-call-layers.svg)

每一层只决定一件事：

- **Python `dist.all_reduce`**（`torch/distributed/distributed_c10d.py`）：组装 `AllreduceOptions{reduceOp, asyncOp}`，并在 `async_op=False` 时替用户调一次 `work.wait()`。进程组、Store、rendezvous 都在这一层建起来，见[第二章](#二c10d-的分层python--processgroup--backend--processgroupnccl)。
- **`ProcessGroup`**（`ProcessGroup.hpp`）：不是后端，是按 tensor 的 device 类型路由的外壳。它经 dispatcher 查 `c10d::allreduce_` 算子，所以集合通信是 dispatcher 里的一等算子，autograd、profiler、`torch.compile` 才能看见它（[第二章](#二c10d-的分层python--processgroup--backend--processgroupnccl)、[第七章](#七函数式集合通信与-torchcompile)）。
- **`Backend`**（`Backend.hpp`）：一组虚函数加能力查询（`supportsCoalescing`、`supportsSplitting`）。换后端只换这一层的实现，用户代码不动，见[第九章](#九对照gloouccpynccl-与对称内存)。
- **`ProcessGroupNCCL::collective`**（`ProcessGroupNCCL.cpp`）：本篇的主角，也是全部机制所在。communicator 从哪来（[第三章](#三processgroupnccl-的对象模型)）、kernel 排到哪条 stream、谁等谁的 event（[第四章](#四stream-语义一次-all_reduce-的-streamevent-之舞)）、输入 tensor 什么时候才能被回收（[第五章](#五输入-tensor-的生命周期与-caching-allocator)）、这条 stream 能不能与计算并行（[第六章](#六async_optrue-与计算通信重叠)）、超时由哪条线程发现（[第八章](#八错误处理与超时watchdog-与-heartbeat-monitor)），都由它的七步决定。
- **NCCL**：`ncclAllReduce` 之后的 enqueue、kernel、proxy 线程属于[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)。本篇只关心最后一个参数 `stream` 把 kernel 排进了哪条队列。

`collective()` 里的 7 步：

1. `getNCCLComm` / `initNCCLComm`：懒创建 communicator，经 Store 分发 `ncclUniqueId`
2. 选 stream：`async_op ? 内部 ncclStreams_[key] : 当前 stream`
3. `syncStream`：让 NCCL stream 等当前 stream 的 event（只在 `async_op=True` 时）
4. 创建 `WorkNCCL`，stash 输入输出 tensor（stash 也只在 `async_op=True` 时）
5. `fn(...)` → `ncclAllReduce(..., comm, stream)`
6. 在 NCCL stream 上 record `ncclEndEvent_`
7. `workEnqueue`：交给 watchdog 线程监视

第 1 步只在第一次碰到某个 device 时发生，之后是一次 map 查找。第 2～6 步是每次调用都走的热路径，全部是 host 侧的异步操作：没有一步会等待 GPU。第 7 步把一份 `WorkNCCL` 的拷贝放进 `workMetaList_`，由一条独立线程每 100 ms 轮询一次，这是超时与异步错误检测的基础。

### 2. 两条 stream、两个 event、一个 Work

![async_op=True 时两条 stream、两个 event 与一个 Work](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-async-streams-events.svg)

三件事各自独立：**NCCL stream 等当前 stream**（保证输入已算好）、**当前 stream 等 NCCL stream**（保证输出被用前已归约完）、**CPU 不等任何人**（除非显式配置）。所谓"异步"就是第三件事；所谓"重叠"就是两条 stream 之间没有依赖的那一段时间里 GPU 同时跑两个 kernel。

图里这几个名字分属四个很不一样的世界：Python 对象、host 侧的 C++ 成员、设备上的队列与 event、另一条线程里的副本。"`async_op=True` 返回后 `t` 能不能释放"这类问题之所以难答，就是因为同一次 all_reduce 牵着的这些东西生命周期各不相同：

| 对象 | 谁创建 | 活在哪 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| `ProcessGroup` / `ProcessGroupNCCL` | `init_process_group` / `new_group` 调 `_new_process_group_helper` | host C++ 对象，Python 持引用 | 到 `destroy_process_group()` 或进程退出 | 用户 Python 代码（`dist.group.WORLD`、`new_group` 的返回值） |
| `NCCLComm`（包 `ncclComm_t`） | `initNCCLComm`：第一次在该 deviceKey 上做集合通信时；传了 `device_id` 则 `eagerConnectSingleDevice` 提前到 `init_process_group` | host 侧是个壳<br/>真正的 channel buffer、建好的连接在设备和网卡上 | 存在 `devNCCLCommMap_` 里，直到 `shutdown()` / `abortComms()` / PG 析构<br/>abort 过的 comm 故意不从 map 里删 | 只有 `ProcessGroupNCCL` 自己 |
| NCCL 内部 stream `ncclStreams_[key]` | `initNCCLComm` 调 `at::cuda::getStreamFromPool` | host 侧句柄 + 设备上一条队列 | stream 本身属于每设备、每优先级 32 条的全局池（`c10/cuda/CUDAStream.cpp` 的 `kStreamsPerPool = 1 << 5`），进程内创建一次、round-robin 发放、从不销毁；PG 只是借用其中一条 | `ProcessGroupNCCL`；用户在 profiler 里按 stream 行看到它 |
| `ncclEvents_[key]` | `initNCCLComm`，`cudaEventDisableTiming` | 设备上的 event，host 持句柄 | 每 deviceKey 一个，**每次集合通信复用同一个**（`syncStream` 里 record 再 block） | 只在 `collective()` 内部用 |
| `WorkNCCL` | `collective()` 里 `initWork` | host C++；`async_op=True` 时作为 `Work` 返回给 Python | 用户手上那份活到引用归零；`workEnqueue` 进 `workMetaList_` 的是一份**拷贝**，由 watchdog 在它 `isCompleted()` 后从 list 删除 | 用户（`work.wait()` / `work.is_completed()`）与 watchdog 线程 |
| `ncclStartEvent_` / `ncclEndEvent_` | `WorkNCCL` 构造函数（start event 仅在 `TORCH_NCCL_ENABLE_TIMING` 或 desync debug 时创建） | 设备上的 event | 与 `WorkNCCL` 同寿；两份 Work 是 `shared_ptr` **共享同一个 event**<br/>`TORCH_NCCL_CUDA_EVENT_CACHE`（默认开）下 event 从 `CUDAEventCache` 借、析构时还回去 | `wait()`（`block(currentStream)`）与 watchdog（`query()`） |
| 输入 / 输出 tensor 的 allocator block | 用户代码分配，块归 CUDA Caching Allocator，记在"分配它的那条 stream"名下 | 设备显存 | `async_op=True` 时被 stash 进 `TensorShelf`，`wait()` 里 `unstash()` 之后才可回收；用户不 `wait()`，watchdog 把整个 shelf 挪到 `shelvesToUnstash_`，下一次集合通信统一清 | 用户的 Python 引用 + `WorkNCCL` 的 shelf（两份 Work 共享同一个 shelf） |
| `TCPStore` | `init_process_group` 的 rendezvous：rank 0 起 server，其余做 client | host 侧的 key-value 服务，只在控制面 | 与 PG 同在，整个训练期间 | 所有 rank 的 c10d 代码；Python 侧也能直接拿到 `store` |
| Watchdog 与 HeartbeatMonitor 线程 | 构造函数 `watchdog_->start()`；heartbeat monitor 由 watchdog 在 `Watchdog::run` 开头拉起 | 本进程的两条 host 线程，**每个 PG 各一对** | 到 `terminateProcessGroup_` 被置位（`shutdown()` 或析构） | 自己读 `workMetaList_`、`heartbeat_` 与 TCPStore；用户只能从线程名 `pt_nccl_watchdg` / `pt_nccl_heartbt` 看到它们 |

Table: 一次 all_reduce 牵着的对象：谁创建、活在哪、活多久、谁能看见

这张表的行分三组，分别对应后面三章：

1. **上面四行每个 process group 只建一次、之后每次集合通信反复复用**（[第三章](#三processgroupnccl-的对象模型)）；
2. **中间三行是每次调用一份、生命周期由 event 和 `wait()` 决定的**（[第四章](#四stream-语义一次-all_reduce-的-streamevent-之舞)、[第五章](#五输入-tensor-的生命周期与-caching-allocator)）；
3. **下面两行在控制面，不碰一个字节的数据，但决定出错时你能看到什么**（[第二章](#二c10d-的分层python--processgroup--backend--processgroupnccl)、[第八章](#八错误处理与超时watchdog-与-heartbeat-monitor)）。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | c10d 的分层 | `init_process_group` 做了什么<br/>Store 与 rendezvous<br/>ncclUniqueId 如何分发<br/>`new_group` 与 ncclCommSplit |
| 三 | 对象模型 | communicator 的懒创建与 deviceKey<br/>NCCLComm 与非阻塞初始化<br/>WorkNCCL 里的两个 event<br/>内部 stream 从哪来 |
| 四 | stream 语义 | `collective()` 逐步读<br/>同步与异步两种模式<br/>`wait()` 等的是谁<br/>CPU 何时真的阻塞<br/>回答核心问题 |
| 五 | tensor 生命周期 | Caching Allocator 的跨 stream 危险<br/>recordStream 与 stash 两种方案<br/>不调 `wait()` 会怎样 |
| 六 | 重叠 | 重叠能省多少（α-β）<br/>GPU 并发的硬件条件<br/>重叠杀手清单<br/>profiler 里怎么看<br/>合并与 DDP bucket 的账 |
| 七 | 函数式集合通信 | AsyncCollectiveTensor 与 `wait_tensor`<br/>WorkRegistry<br/>`torch.compile` 如何重排通信 |
| 八 | 错误处理与超时 | watchdog 每 100 ms 做什么<br/>超时后的四种处置<br/>heartbeat monitor<br/>timeout 参数到底约束什么 |
| 九 | 对照 | Gloo、UCC、vLLM 的 PyNccl；对称内存与 NCCL 的关系 |
| 十 | 小结 | 要点、检查项、源码位置、comm-probe 的 `overlap_bench.py` |
| 十一 | 自测 | 5 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、c10d 的分层：Python → ProcessGroup → Backend → ProcessGroupNCCL

### 1. `init_process_group` 做了什么

`torch/distributed/distributed_c10d.py` 的 `init_process_group(backend, init_method, timeout, world_size, rank, store, device_id, ...)` 做三件事：

**1、rendezvous**：如果没传 `store`，按 `init_method`（`env://`、`tcp://host:port`、`file://`）调用 `rendezvous()` 得到一个 `Store`，对 `env://` 和 `tcp://` 这就是 `TCPStore`（`torch/distributed/rendezvous.py` 的 `_create_c10d_store`），rank 0 起 server、其他 rank 做 client。得到的 store 被包一层 `PrefixStore("default_pg", store)`，让不同 process group 的 key 互不冲突。

**2、创建 ProcessGroup**：`_new_process_group_helper` 构造 C++ 的 `ProcessGroup` 对象，并按 backend 名字为它挂上一个 `Backend`——`nccl` 对应 `ProcessGroupNCCL(store, rank, size, options)`。

**3、把默认组注册到 `_world`**，后面 `dist.all_reduce(t)` 不传 `group` 时就用它。

注意 `ProcessGroupNCCL` 的构造函数**不创建任何 NCCL communicator**。头文件的注释说得很直接："the constructor doesn't create any NCCL communicators. A single NCCL communicator can only be used on a specific set of devices, and are therefore created on-demand when a collective runs"。构造函数做的是读环境变量、构造 `Watchdog` 与 `HeartbeatMonitor` 两个对象并启动 watchdog 线程（heartbeat monitor 线程由 watchdog 线程在 `Watchdog::run` 开头 `pg_->heartbeatMonitor_->start()` 拉起；`TORCH_NCCL_BLOCKING_WAIT=1` 时两条都不启）、注册 allocator hook（如果开了 `TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK`）。所以 `init_process_group` 返回时，NCCL 层什么都还没发生；[《NCCL 架构》](/nccl-architecture-topology-channels-algorithms-and-protocols.html#二初始化uniqueid-与-bootstrap)讲的 bootstrap、拓扑探测、建连都推迟到第一次集合通信。传了 `device_id` 时是例外：`eagerConnectSingleDevice` 会立刻 `initNCCLComm`，把初始化成本前移到可控的位置，这也是 `ncclCommSplit` 能工作的前提（父 communicator 必须先存在）。

![communicator 初始化落在哪一次调用里](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-init-timeline.svg)

`timeout` 参数的默认值按 backend 不同：NCCL 用 `default_pg_nccl_timeout`（C++ 的 `kProcessGroupNCCLDefaultTimeout`，10 分钟），其他 backend 用 `default_pg_timeout`（`kProcessGroupDefaultTimeout`，30 分钟）。它约束什么，第八章展开。

### 2. `ProcessGroup` 与 `Backend`：一次 allreduce 的分发路径

`torch/csrc/distributed/c10d/ProcessGroup.hpp` 里的 `ProcessGroup` 不是后端，而是一个**按 device 类型路由到 Backend 的外壳**。它的 `allreduce` 方法体不直接干活，而是通过 dispatcher 查一个算子：

```cpp title="ProcessGroup::allreduce 通过 dispatcher 查算子"
// ProcessGroup.hpp, ProcessGroup::allreduce
static auto op = c10::Dispatcher::singleton()
    .findSchemaOrThrow("c10d::allreduce_", "")
    .typed<...>();
auto work = std::get<1>(op.call(tensors, /*this*/, reduceOp, sparseIndices,
                                opts.asyncOp, opts.timeout.count()));
```

`c10d::allreduce_` 在 `Ops.cpp` 里按 device 注册了 CPU / CUDA 等多个实现，每个实现都是 `process_group->getBackend(c10::DeviceType::XXX)->allreduce(...)`。这样设计有两个目的：一个 `ProcessGroup` 可以同时挂 CPU 的 Gloo 与 CUDA 的 NCCL（`backendTypeToBackend_` / `deviceTypeToBackend_` 两张表），tensor 在哪就走哪个后端；集合通信成为 dispatcher 里的一等算子，autograd、profiler、`torch.compile` 才能看见它。

![一次 allreduce 的分发路径：CPU tensor 走 Gloo，CUDA tensor 走 NCCL](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-dispatch-path.svg)

`Backend.hpp` 定义了后端接口：`allreduce`、`allgather`、`send/recv`、`barrier` 等虚函数，加上能力查询 `supportsCoalescing()`、`supportsSplitting()`、`startCoalescing()/endCoalescing()`、`setTimeout()`。`ProcessGroupNCCL`、`ProcessGroupGloo`、`ProcessGroupUCC` 都继承它。

### 3. Store 与 `ncclUniqueId` 的分发

[《NCCL 架构》的「初始化：uniqueId 与 bootstrap」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#二初始化uniqueid-与-bootstrap)讲过 `ncclCommInitRank` 需要所有 rank 拿到同一个 `ncclUniqueId`（本质是 rank 0 bootstrap socket 的地址），NCCL 自己不负责把它送到其他 rank。PyTorch 用 Store 做这件事，`ProcessGroupNCCL::broadcastUniqueNCCLID`：

```cpp title="broadcastUniqueNCCLID：Store 分发 ncclUniqueId"
// ProcessGroupNCCL.cpp, broadcastUniqueNCCLID（删节）
if (!isSingleP2POp) {
  storeKey = std::to_string(ncclCommCounter_++);   // 第几个 communicator
} else {
  storeKey = p2pKey;                                // "src:dst"
}
if (rank_ == 0 || (isSingleP2POp && p2pRank == 0)) {
  store_->set(storeKey, vec);                       // rank 0 写
} else {
  auto vec = store_->get(storeKey);                 // 其他 rank 阻塞读，直到 key 出现
  std::memcpy(ncclID, vec.data(), vec.size());
}
```

`store_->get` 是带超时的阻塞调用：如果 rank 0 在 `ncclGetUniqueId` 之前就崩了，其他 rank 会在这里等到 store 超时，报错信息里明确写着 "This may indicate a possible application crash on rank 0 or a network set up issue"。这是训练启动阶段 hang 的第一个常见位置。

规模大时一个 root 不够。`TORCH_NCCL_RANKS_PER_ROOT`（默认 128）决定每多少 rank 配一个 root：`getSize() > ranksPerRoot` 时走 `useScalableInit` 路径，多个 root 各自 `ncclGetUniqueId`，通过 `allgatherUniqueNCCLIDs` 用 store 的 `multiGet` 收齐，再调 `NCCLComm::create_scalable` → `ncclCommInitRankScalable`（2.28.9 的 `src/nccl.h.in` 里有此接口，较老的 NCCL 没有）。多 root bootstrap 缩短的是万卡规模下 rank 0 被所有人连接的排队时间。

`TCPStore`（`TCPStore.hpp/.cpp`）本身是一个 key-value 服务，默认走 libuv（`TCPStoreOptions::useLibUV = true`），支持 `set/get/add/check/wait/multiGet`。它在 c10d 里承担四种角色：rendezvous、`ncclUniqueId` 分发、Flight Recorder 的 dump 信号（`kStoreDumpKey = "exception_dump"`）、跨 rank 错误传播（`kStoreErrorSignalKey = "remote_error"`，需 `TORCH_NCCL_PROPAGATE_ERROR`）。它只在控制面出现，数据面的每个字节都不经过它。

### 4. `new_group` 与 `ncclCommSplit`

`dist.new_group(ranks)` 为子集 rank 创建新的 `ProcessGroup`，底层是一个新的 `ProcessGroupNCCL`，共享同一个 store 但用不同的 `PrefixStore` 前缀。新组的 communicator 同样是懒创建。`ProcessGroupNCCL::Options` 里的 `split_from` 与 `split_color` 提供了另一条路：如果父组已经有 communicator（`eagerConnectSingleDevice` 之后），`initNCCLComm` 会调 `NCCLComm::split` → `ncclCommSplit(parent, color, rank, &newcomm, &config)`，复用父 communicator 已建好的拓扑与连接，省掉一次完整 bootstrap。`ncclCommSplit` 是集合调用，所有父组成员都得参与（不在子组的传 `NCCL_SPLIT_NOCOLOR`），所以它只用于集合通信的组，P2P 的 communicator 不走这条路。

`initNCCLComm` 里创建 communicator 是一个三分支的判断，三条路最后收口到同一处：

```mermaid
%% 图：initNCCLComm 创建 communicator 的三条路：ncclCommSplit、多 root scalable init、单 root 经 Store 广播
flowchart TB
    Start["<b>initNCCLComm(key, device, opType)</b><br/>第一次在该 deviceKey 上做集合通信时进来"]
    Q1{"Options 里给了 split_from<br/>且父组已有 communicator？"}
    Split["<b>一、ncclCommSplit</b><br/>• NCCLComm::split(parent, color, rank, &amp;config)<br/>• 复用父 communicator 已建好的拓扑与连接，省掉一次完整 bootstrap<br/>• 集合调用：父组成员都要参与，不在子组的传 NCCL_SPLIT_NOCOLOR<br/>• 只给集合通信的组用，P2P 不走"]
    Q2{"world_size 超过<br/>TORCH_NCCL_RANKS_PER_ROOT（默认 128）？"}
    Many["<b>二、多 root scalable init</b><br/>• numRoots = ceil(world_size / ranksPerRoot)，getRootIndex 挑出哪些 rank 当 root<br/>• 每个 root 各自 ncclGetUniqueId<br/>• allgatherUniqueNCCLIDs：root 写 key UniqueNCCLID:r，所有 rank 用 multiGet 一次收齐<br/>• NCCLComm::create_scalable → ncclCommInitRankScalable"]
    One["<b>三、单 root 经 Store 广播</b><br/>• rank 0 调 ncclGetUniqueId，再 store_->set(storeKey, vec)<br/>• 其余 rank store_->get 阻塞等这个 key 出现，超时即报错<br/>• NCCLComm::create → ncclCommInitRankConfig"]
    Post["<b>三条路共同的收尾（第三章）</b><br/>• 从 stream pool 取一条放进 ncclStreams_#91;key#93;<br/>• 建一个 ncclEvents_#91;key#93;<br/>• 把 comm 从 inInitializationCommMap_ 移进 devNCCLCommMap_"]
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

**例子**：第二条路上的 root 怎么挑——`world_size = 1024`、`ranksPerRoot = 128` 时 `numRoots = 1024 / 128 = 8`，`getRootIndex(rank, 1024, 8)` 里 `rpr = 128`、`rmr = 0`，于是 `rank % 128 == 0` 的 rank 才是 root，也就是 rank 0、128、256、……、896 这 8 个；其余 rank 的 `rootIdx` 是 −1，只参与 `multiGet`。1024 个 rank 从只连 rank 0 变成分摊到 8 个 root，省下的是 bootstrap 阶段 rank 0 被所有人连接的排队时间。

## 三、ProcessGroupNCCL 的对象模型

### 1. communicator 的懒创建：`devNCCLCommMap_` 与 deviceKey

`ProcessGroupNCCL` 用 `std::unordered_map<std::string, std::shared_ptr<NCCLComm>> devNCCLCommMap_` 缓存 communicator，key 由 `getKeyFromDevice(device)` 生成——单卡进程下就是 device index 的字符串。P2P 操作用 `"rank:peer"` 形式的 key，每对 rank 一个独立的两成员 communicator。

`collective()` 的开头：

```cpp title="collective() 开头：按 key 懒创建 communicator"
const auto key = getKeyFromDevice(device);
std::shared_ptr<NCCLComm> ncclComm = getNCCLComm(key);
if (ncclComm == nullptr) {
  ncclComm = initNCCLComm(key, device, opType);
}
```

`getNCCLComm` 加锁查表；`initNCCLComm` 做全部初始化：分发 uniqueId、`NCCLComm::create`、从 stream pool 拿一条 stream 放进 `ncclStreams_[key]`、创建一个 `ncclEvents_[key]`、把 communicator 从 `inInitializationCommMap_` 移到 `devNCCLCommMap_`。第一次集合通信的耗时因此包括整个 NCCL 初始化（8 卡节点内通常几百毫秒到几秒，跨机随规模增长，非实测），benchmark 的 warmup 必须把它排除。

`initNCCLComm` 里还有一段 `[Group Start/End Note]`：如果调用发生在 `ncclGroupStart()` 之后（`batch_isend_irecv` 的场景），它会先把所有活动的 group 用 `ncclGroupEnd()` 关掉、初始化完 communicator、再重新 `ncclGroupStart()` 同样次数。原因是 NCCL 在 group 内延迟执行，如果 `ncclCommInitRank` 也被延迟，后面的 `ncclSend` 拿到的 comm 是空指针。这是"框架层要理解 NCCL group 语义"的一个具体例子。

以 `batch_isend_irecv` 里的第一次 send 为例，`initNCCLComm` 前后发给 NCCL 的调用：

```mermaid
%% 图：batch_isend_irecv 里第一次 send：initNCCLComm 先关掉活动的 group、建好 communicator，再按原层数重开
sequenceDiagram
    participant U as batch_isend_irecv
    participant PG as ProcessGroupNCCL
    participant N as NCCL
    U->>PG: startCoalescing()
    PG->>N: ncclGroupStart()，ncclActiveGroupCounter_ = 1
    U->>PG: isend(t, dst)
    Note over PG: getNCCLComm 查不到，进 initNCCLComm
    PG->>N: ncclGroupEnd() × ncclActiveGroupCounter_ 次
    PG->>N: ncclCommInitRankConfig：不在 group 里，立即完成
    PG->>N: ncclGroupStart() × 同样次数
    PG->>N: ncclSend(t, ..., comm)：comm 已可用，记进 group
    U->>PG: endCoalescing()
    PG->>N: ncclGroupEnd()：这时才真正发出
```

### 2. `NCCLComm` 包装与非阻塞初始化

`NCCLUtils.hpp` 的 `class NCCLComm` 包装 `ncclComm_t`，附带：`rank_`、`deviceIndex_`、`aborted_`、`ncclAsyncErr_`、`commFailureReason_`、`nonBlocking_`、`initialized_`、一把 mutex、已注册的内存段 `registeredSegmentHandles_`。核心方法：

```cpp title="NCCLComm::create：非阻塞初始化"
// NCCLUtils.cpp, NCCLComm::create（删节）
comm->nonBlocking_ = config.blocking == 0;
C10D_NCCL_CHECK_NONBLOCKING(
    ncclCommInitRankConfig(&(comm->ncclComm_), numRanks, commId, rank, &config),
    std::nullopt);
// Under blocking mode, comm is initialized immediately after NCCL init
// returns; Under nonblocking mode, we check whether comm is initialized the
// *next* time ncclComm_ is accessed.
comm->initialized_ = !comm->nonBlocking_;
```

`ncclCommInitRankConfig` 接受 `ncclConfig_t`，其中 `blocking = 0` 打开 NCCL 的非阻塞模式：初始化立即返回 `ncclInProgress`，实际的 bootstrap 与建连在后台进行，后续每次调用 NCCL API 前要用 `ncclCommGetAsyncError` 轮询到 `ncclSuccess`（`NCCLComm::waitReady`，超时由 `TORCH_NCCL_NONBLOCKING_TIMEOUT` 控制，`NCCLUtils.cpp` 的 `nccl_nonblocking_timeout()` 给的默认值是 30 分钟，与 `kBackendDefaultTimeout` 一致）。`ProcessGroupNCCL::useNonblocking()` 决定用不用它，优先级：`Options.config.blocking` 显式设置 > 环境变量 `TORCH_NCCL_USE_COMM_NONBLOCKING`（用 `c10::utils::check_env` 读取）> 默认 `false`。2.12 的源码注释仍保留着被注释掉的第三档"eager init 时自动开非阻塞"，并说明它在 torch 2.7.1 被禁用，原因是 NCCL 2.26 非阻塞模式的一个 hang（pytorch/pytorch#153960）。

非阻塞模式的价值在于：`ncclCommInitRank` 在阻塞模式下如果某个 rank 永远不来，会无限期挂住主线程；非阻塞模式让 PyTorch 能在自己的超时上放弃、abort、报错。代价是每次 NCCL 调用后多一轮 `C10D_NCCL_CHECK_TIMEOUT` 的轮询（`while (result == ncclInProgress) { C10D_CHECK_TIMEOUT(...); sched_yield(); commWrapper->getAsyncError(&result); }`，`NCCLComm::getAsyncError` 是 `ncclCommGetAsyncError` 的加锁包装，避免 watchdog 与主线程同时调它）。

![阻塞与非阻塞初始化：rank 3 一直不来时，rank 0 停在哪里](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-nonblocking-init.svg)

`NCCLComm::abort` 调 `ncclCommAbort` 并同样轮询到完成；`checkForNcclError` 调 `ncclCommGetAsyncError` 取出 NCCL 后台（proxy 线程、网络）发现的错误。这两个是第八章 watchdog 的工具。

### 3. `WorkNCCL`：起止 event 与 Future

每次集合通信返回一个 `c10::intrusive_ptr<Work>`，NCCL 后端的实现是 `ProcessGroupNCCL::WorkNCCL`。它的成员里与本篇直接相关的：

- **device_**：这次操作在哪张卡
- **ncclStartEvent_**：NCCL stream 上、kernel 之前 record 的 event（仅 TORCH_NCCL_ENABLE_TIMING 或 desync debug 时创建）
- **ncclEndEvent_**：NCCL stream 上、kernel 之后 record 的 event（总是创建）
- **ncclComm_**：用的哪个 communicator
- **blockingWait_ / opTimeout_**：从 ProcessGroupNCCL 拷来的配置
- **workStartTime_**：host 侧 steady_clock，checkTimeout 用它算流逝时间
- **seq_ / isP2P_**：集合通信序号；Flight Recorder 与 desync debug 用它对齐各 rank
- **stashed_for_allocator_safety_**：TensorShelf，暂存输入输出 tensor 的引用（第五章）
- **future_**：getFuture() 返回的 CUDA-aware Future

![一个 WorkNCCL 里装了什么：一次 async all_reduce 的取值与读者](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-worknccl-fields.svg)

`isCompleted()` 与 `isStarted()` 不查 NCCL，而是 `ncclEndEvent_->query()` / `ncclStartEvent_->query()`，也就是 `cudaEventQuery`：问 GPU "这个 event 过了没"。这决定了两件事：`isCompleted()` 是非阻塞的，可以在主线程或 watchdog 线程反复轮询；"完成"的定义是**NCCL kernel 在 NCCL stream 上执行完毕**，与 CPU 无关、与当前 stream 无关。

推动一个 `WorkNCCL` 从构造走到销毁的信号，来自三个互不相关的源：GPU 的 event、host 的 steady_clock、NCCL 后台的异步错误——前者由 GPU 触发，后两者由 watchdog 线程（第八章）轮询发现：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 255}}}%%
%% 图：WorkNCCL 的状态机：Enqueued → Started → Completed，超时与异步错误由 watchdog 轮询发现
flowchart TB
    Enq["<b>Enqueued</b><br/>• collective() 构造 WorkNCCL，workStartTime_ = now<br/>• workEnqueue 放进 workMetaList_"]
    Sta["<b>Started</b><br/>• ncclStartEvent_ 已触发<br/>• 仅 TORCH_NCCL_ENABLE_TIMING 时存在"]
    Cmp["<b>Completed</b><br/>ncclEndEvent_ 已触发 = isCompleted()"]
    Tmo["<b>TimedOut</b><br/>now - workStartTime_ ≥ opTimeout_"]
    Err["<b>Errored</b><br/>ncclCommGetAsyncError 返回错误"]
    Ret["<b>从 workMetaList_ 删除</b><br/>shelf 转移到 shelvesToUnstash_"]
    Hex["<b>第八章的四种处置</b><br/>handleException(asyncErrorHandling_)"]
    Enq -->|"GPU 触发 start event"| Sta
    Sta -->|"GPU 触发 end event"| Cmp
    Enq -->|"GPU 触发 end event（未开计时）"| Cmp
    Enq -->|"host 时钟（watchdog checkTimeout）"| Tmo
    Sta -->|"host 时钟"| Tmo
    Enq -->|"NCCL 后台（watchdog checkAndSetException）"| Err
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

注意 "Started" 不是必经状态：默认不开计时时没有 start event，watchdog 与用户都无法区分"排队中"与"执行中"，这就是第四章要回答的"通信开始了吗"在默认配置下没有可观测答案的原因。

end event 默认用 `cudaEventDisableTiming` 创建（`WorkNCCL` 构造函数里是 `enableTiming ? cudaEventDefault : cudaEventDisableTiming`，开了 `TORCH_NCCL_CUDA_EVENT_CACHE` 时改从 `CUDAEventCache` 取；`initNCCLComm` 为 `ncclEvents_` 写的注释解释了为什么选这个 flag：它对 `cudaStreamWaitEvent` 与 `cudaEventQuery` 性能最好），所以默认拿不到每次集合通信的 GPU 耗时；`TORCH_NCCL_ENABLE_TIMING=1` 才创建 start event 并打开计时，`work.getDuration()` 才有意义。头文件注释同时警告：计时打开后 watchdog 要调 `cudaEventElapsedTime`，增加了 watchdog 自己 hang 的概率。

### 4. 内部 stream：`ncclStreams_` 与优先级

`initNCCLComm` 里：

```cpp title="initNCCLComm：从 pool 取内部 stream"
bool force_high = getCvarBool(TORCH_NCCL_HIGH_PRIORITY, false);
auto streamVal = at::cuda::getStreamFromPool(
    options_->is_high_priority_stream || force_high);
// ...
ncclStreams_.emplace(deviceKey, streamVal);
ncclEvents_.emplace(deviceKey, at::cuda::CUDAEvent(cudaEventDisableTiming));
```

每个 `ProcessGroupNCCL` 实例、每个 deviceKey 一条 stream，从 PyTorch 的 stream pool 取。`is_high_priority_stream` 可以通过 `dist.ProcessGroupNCCL.Options(is_high_priority_stream=True)` 传进 `init_process_group(pg_options=...)`，环境变量 `TORCH_NCCL_HIGH_PRIORITY=1` 对所有组强制打开。高优先级 stream 的含义是 CUDA 的 stream priority：当两条 stream 都有 block 待调度时，硬件优先给高优先级 stream 的 block 分 SM。这对重叠的意义第六章讲。

![NCCL 内部 stream 从哪来：两个优先级池，各 32 条轮流分配](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-stream-pool.svg)

多个 process group（比如 DP 组与 TP 组）各有自己的 NCCL stream，它们之间互不等待。这是"多 communicator 多 stream 数据竞争"（[《nccl-tests、调优与排障》的「多 communicator 与多 stream 的数据竞争」一节](/nccl-tests-tuning-and-debugging-hangs.html#4-多-communicator-与多-stream-的数据竞争)的排障项之一）的来源：两个组的集合通信如果读写同一块显存，PyTorch 不会自动加依赖。

两个组在同一进程、同一张卡上，有些东西是共享的，有些是每组一份的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 245}}}%%
%% 图：同一进程里两个 ProcessGroupNCCL 实例：TCPStore 共享，communicator、stream、event、workMetaList_ 与两条边线程每组一份
flowchart TB
    Store["<b>TCPStore（进程内唯一，控制面）</b><br/>各组用不同前缀的 PrefixStore 隔离 key"]
    subgraph pgdp["ProcessGroupNCCL 实例 1（DP 组）"]
        D1["devNCCLCommMap_#91;'0'#93; → NCCLComm（DP）"]
        D2["<b>ncclStreams_#91;'0'#93; → stream A</b><br/>ncclEvents_#91;'0'#93;"]
        D3["<b>workMetaList_ 与两条边线程</b><br/>• Watchdog 线程<br/>• HeartbeatMonitor 线程"]
    end
    subgraph pgtp["ProcessGroupNCCL 实例 2（TP 组）"]
        T1["devNCCLCommMap_#91;'0'#93; → NCCLComm（TP）"]
        T2["<b>ncclStreams_#91;'0'#93; → stream B</b><br/>ncclEvents_#91;'0'#93;"]
        T3["<b>workMetaList_ 与两条边线程</b><br/>• Watchdog 线程<br/>• HeartbeatMonitor 线程"]
    end
    GPU["<b>device 0</b><br/>• stream A 与 stream B 之间没有任何 event 依赖<br/>• 两组的 kernel 可以并发读写同一块显存"]
    Store -->|"ncclUniqueId（key 前缀 default_pg）"| D1
    Store -->|"ncclUniqueId（key 前缀由 new_group 决定）"| T1
    D1 ~~~ D2 ~~~ D3
    T1 ~~~ T2 ~~~ T3
    D2 --> GPU
    T2 --> GPU
    classDef shared fill:#fff8e1,stroke:#f9a825;
    classDef own fill:#e3f2fd,stroke:#1565c0;
    class Store,GPU shared;
    class D1,D2,D3,T1,T2,T3 own;
```

每个 `ProcessGroupNCCL` 实例不只是一个 communicator：它带着自己的 stream、event、`workMetaList_` 和两条边线程。一个进程里开多个 NCCL 组（流水线并行 + TP + DP 是常见配置），`pt_nccl_watchdg` / `pt_nccl_heartbt` 线程就各有多条，这在 `py-spy dump` 的线程列表里会很直观。

## 四、stream 语义：一次 all_reduce 的 stream/event 之舞

### 1. `collective()` 逐步读

`ProcessGroupNCCL::collective` 是所有集合通信的模板，`allreduce_impl` 只是往里传一个 lambda。它的主干如下（删掉 Flight Recorder、nan check、profiler 相关的行）：

```cpp title="ProcessGroupNCCL::collective 主干"
// ProcessGroupNCCL.cpp, ProcessGroupNCCL::collective（删节）
auto device = getDevice(inputs[0]);
at::cuda::OptionalCUDAGuard gpuGuard(device);
auto capture_status = c10::cuda::currentStreamCaptureStatusMayInitCtx();

const auto key = getKeyFromDevice(device);
auto ncclComm = getNCCLComm(key);
if (ncclComm == nullptr) ncclComm = initNCCLComm(key, device, opType);

// in asyncOp=false [default] mode, we use currentStream as ncclStream
// otherwise, we use separate ncclStream and let it sync on currentStream
auto ncclStream = asyncOp ? ncclStreams_.at(key)
                          : at::cuda::getCurrentCUDAStream(device.index());
if (asyncOp) {
  // First let NCCL streams wait for input tensors allocation streams
  syncStream(device, ncclEvents_[key], ncclStream);
}

bool enqueue = !coalescing_state_ && capture_status == CaptureStatus::None;
auto work = initWork(device, rank_, opType, false, profilingTitle, inputs, outputs, enqueue);
work->outputs_ = std::make_shared<std::vector<at::Tensor>>(outputs);

if (asyncOp) {                                   // 同步模式不需要生命周期管理
  work->stashed_for_allocator_safety_->stash(inputs);
  work->stashed_for_allocator_safety_->stash(outputs);
}
if (work->timingEnabled_ && !coalescing_state_) work->ncclStartEvent_->record(ncclStream);

pre(ncclStream, work);
ncclComm_t comm = ncclComm->getNcclComm();
C10D_NCCL_CHECK_TIMEOUT(fn(inputs[0], outputs[0], comm, ncclStream), ncclComm, ...);
post(ncclStream, work);

if (!coalescing_state_) work->ncclEndEvent_->record(ncclStream);
work->ncclComm_ = ncclComm;
// ... future_、blockingWait_、opTimeout_ 等
if (enqueue) workEnqueue(work);
return asyncOp ? work : nullptr;
```

`syncStream` 只有两行：

```cpp title="syncStream：record 再 block"
void syncStream(at::Device& device, at::cuda::CUDAEvent& ncclEvent, at::cuda::CUDAStream& ncclStream) {
  ncclEvent.record(at::cuda::getCurrentCUDAStream(device.index()));
  ncclEvent.block(ncclStream);   // cudaStreamWaitEvent(ncclStream, event)
}
```

`fn` 就是 `ncclAllReduce(input.data_ptr(), output.data_ptr(), numel, dtype, op, comm, stream.stream())`。整个函数里没有任何 `cudaStreamSynchronize` / `cudaDeviceSynchronize` / `cudaEventSynchronize`，全部是入队操作。

以 `cuda:0` 上这个组的第一次 `dist.all_reduce(t, async_op=True)` 为例，`collective()` 依次碰到的对象：

```mermaid
%% 图：collective() 一次走完：取 communicator、选 stream、建 Work、stash、入队 kernel、记 end event、交给 watchdog
flowchart TB
    S["<b>dist.all_reduce(t, async_op=True)</b><br/>• t 在 cuda:0<br/>• 这个组第一次做集合通信"]
    C["<b>① 取 communicator</b><br/>• key = getKeyFromDevice(cuda:0) = '0'<br/>• getNCCLComm('0') 为空 → initNCCLComm，第一次的初始化成本在这里"]
    Q{"asyncOp？"}
    A1["<b>② 内部 stream</b><br/>• ncclStream = ncclStreams_#91;'0'#93;<br/>• syncStream：当前 stream record ncclEvents_#91;'0'#93;，内部 stream 等它"]
    A0["<b>② 当前 stream</b><br/>• ncclStream 就是当前 stream<br/>• 不需要 event"]
    W["<b>③ initWork</b><br/>• 构造 WorkNCCL：seq_ = seqCollective_（collective() 开头已加一）、workStartTime_ = now<br/>• asyncOp 时把 inputs、outputs stash 进 shelf"]
    F["<b>④ fn(...)</b><br/>• ncclAllReduce(..., comm, ncclStream)<br/>• 只入队，C10D_NCCL_CHECK_TIMEOUT 包着"]
    E["<b>⑤ record ncclEndEvent_</b><br/>• 记在 ncclStream 上，kernel 之后"]
    N["<b>⑥ workEnqueue</b><br/>• 先 unstash shelvesToUnstash_ 里的旧 shelf<br/>• work 进 workMetaList_，交给 watchdog<br/>• coalescing 或 CUDA Graph 捕获时跳过"]
    R["<b>返回</b><br/>• asyncOp：返回 work<br/>• 否则返回空，Python 侧不再 wait"]
    S --> C --> Q
    Q -->|"True"| A1 --> W
    Q -->|"False"| A0 --> W
    W --> F --> E --> N --> R
    classDef dec fill:#fff8e1,stroke:#f9a825;
    classDef step fill:#e3f2fd,stroke:#1565c0;
    classDef fin fill:#e8f5e9,stroke:#2e7d32;
    class Q dec;
    class C,A1,A0,W,F,E,N step;
    class R fin;
```

### 2. 同步模式（`async_op=False`）：kernel 就在当前 stream 上

默认模式下 `ncclStream` 就是当前 stream，所以 NCCL kernel 与前后的计算 kernel 排在同一条队列里，天然有序：前面的 kernel 算完输入，NCCL kernel 归约，后面的 kernel 读结果。不需要 event，不需要 stash（tensor 的分配 stream 就是使用 stream，Caching Allocator 的规则自然满足），也不返回 `Work`。Python 侧：

```python title="Python 侧：async_op 决定是否 wait"
work = group.allreduce([tensor], opts)
if async_op:
    return work
elif work is not None:  # Backward compatible with backends that don't sync at CPP level
    work.wait()
# Otherwise, the backend has sync'ed at CPP level
```

这里"sync'ed at CPP level"指的正是"kernel 已排在当前 stream 上"，而不是 CPU 等到了 GPU 完成。**同步模式的 `dist.all_reduce(t)` 返回时，CPU 同样没有等 GPU**，只是从 stream 顺序上保证了后续操作看到归约结果。很多人把 `async_op=False` 理解成"阻塞到通信完成"，在 CUDA 语义下这是错的——它阻塞的是 stream，不是线程。

![async_op=False：NCCL kernel 排在当前 stream 上](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-sync-one-stream.svg)

`WorkNCCL` 仍然会创建并 `workEnqueue` 给 watchdog（`enqueue` 只在 coalescing 或 graph capture 时为 false），所以同步模式的集合通信同样受超时检测保护。

读源码时会看到一处对不上的注释。2.12 的 `collective()` 写着 `asyncOp ? ncclStreams_.at(key) : at::cuda::getCurrentCUDAStream(device.index())`，上面一行注释是 "in asyncOp=false [default] mode, we use currentStream as ncclStream"，与本节一致；但 `ProcessGroupNCCL.hpp` 顶部的类注释仍写着 "each NCCL call is scheduled on a separate CUDA stream that is different from the current CUDA stream"。那段类注释描述的是早期 2.x 一律用内部 stream、再 `work.wait()` 的行为，2.12 里它只对 `async_op=True` 成立。两种行为对用户可见的效果相同，但 profiler 里 NCCL kernel 所在的行不同：旧版本在内部 stream 那一行，2.12 的同步模式在当前 stream 那一行。

### 3. 异步模式（`async_op=True`）：内部 stream 与两个 event

```mermaid
%% 图：async_op=True 的时序：当前 stream record event，NCCL 内部 stream 等它，all_reduce 返回只保证 kernel 已入队
sequenceDiagram
    participant CPU as CPU (Python 主线程)
    participant CS as 当前 stream
    participant NS as NCCL 内部 stream
    participant GPU as GPU 执行

    CPU->>CS: 前序 kernel（产生 t）
    CPU->>CS: record ncclEvents_[key]
    CPU->>NS: cudaStreamWaitEvent(ncclEvents_[key])
    Note over CPU: stash(t) 到 work.stashed_for_allocator_safety_
    CPU->>NS: ncclAllReduce(t, t, ..., comm, NS)
    CPU->>NS: record work.ncclEndEvent_
    Note over CPU: workEnqueue(work)；all_reduce 返回 work
    CPU->>CS: GEMM 等无关 kernel（与 NCCL kernel 可并发）
    GPU-->>CS: 前序 kernel 完成 → ncclEvents_[key] 触发
    GPU-->>NS: NCCL kernel 开始（还要等所有 rank 的 kernel 都到场）
    CPU->>CS: work.wait() = cudaStreamWaitEvent(CS, ncclEndEvent_)
    Note over CPU: unstash；wait() 立即返回
    CPU->>CS: 使用 t 的 kernel（排队，等 ncclEndEvent_）
    GPU-->>NS: NCCL kernel 完成 → ncclEndEvent_ 触发
    GPU-->>CS: 使用 t 的 kernel 开始执行
```

图里有两个时间轴：CPU 的箭头是入队顺序，全部在毫秒级内完成；GPU 的虚线箭头是实际执行，可能在 CPU 已经跑到很后面时才发生。CPU 侧的"all_reduce 返回"与 GPU 侧的"NCCL kernel 开始"之间没有任何因果关系——前者只保证 kernel 已在队列里。

{% include anim.html name="pytorch-communication-stack-processgroupnccl-and-streams-stash-steps" title="async all_reduce 期间 CPU、当前 stream、NCCL stream 与块 B 持有者的逐步演示（缩小为单个 rank、一块 4 MB）" %}

NCCL kernel "开始执行"还有一层：即使本 rank 的 NCCL stream 轮到了它，kernel 内部的第一步是与 peer 握手（[《NCCL 架构》的「transport 与 channel」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#六transport-与-channel)讲的 channel 上的 flag 等待），如果其他 rank 的同一次集合通信还没被启动，本 rank 的 kernel 会占着 SM 自旋等待。这是 "straggler 拖慢全局" 与 "一个 rank hang 导致全体 hang" 的物理机制。

### 4. `work.wait()` 等的是谁

```cpp title="WorkNCCL::synchronizeStream"
// ProcessGroupNCCL.cpp（删节）
void ProcessGroupNCCL::WorkNCCL::synchronizeStream() {
  auto currentStream = at::cuda::getCurrentCUDAStream(device_.index());
  // Block the current stream on the NCCL stream
  ncclEndEvent_->block(currentStream);
  // Unstage the stashed tensors so that CachingAllocator can recycle them
  // THIS MUST HAPPEN AFTER THE BLOCKING CALL ABOVE
  stashed_for_allocator_safety_->unstash();
}

bool ProcessGroupNCCL::WorkNCCL::wait(std::chrono::milliseconds timeout) {
  synchronize();                       // → synchronizeStream()
  if (blockingWait_ || timeout != kNoTimeout) {
    while (!isCompleted()) {           // cudaEventQuery 轮询
      if (checkTimeout(...)) { ...; break; }
      std::this_thread::sleep_for(std::chrono::milliseconds(kSynchronizeBusyWaitMillis));  // 1 ms
    }
  } else if (isBarrierOp_ && !isCompleted()) {
    currentStream.synchronize();       // barrier 特例：真的等 GPU
  }
  if (exception()) { abort(); handleException(TearDown); }
  return true;
}
```

默认路径只有第一行有效：`ncclEndEvent_->block(currentStream)` 即 `cudaStreamWaitEvent(currentStream, ncclEndEvent_)`，往当前 stream 里插一个"等 NCCL 完成"的屏障，然后 unstash、返回。**`wait()` 是 stream 级等待，不阻塞 CPU。** 头文件注释说 `wait()` 与 `synchronize()` 是同义词，就是这个意思。

> [!NOTE] Java 经验参照：CompletableFuture 与 Work 对象
> `work = dist.all_reduce(t, async_op=True)` 的形状和 `CompletableFuture` / `Future` 很像：提交后立刻返回一个句柄，`get()` 才去关心结果。对得上的是"提交与完成分离"这件事。对不上的是**等待的对象**：`Future.get()` 停的是调用它的那条 Java 线程，直到别的线程把结果填进来；`Work.wait()` 默认只在当前 CUDA stream 上插一个 `cudaStreamWaitEvent`，调用它的 Python 线程不停，停的是 GPU 上那条队列——排在它后面的 kernel 会等通信完成，CPU 继续往下跑。所以 Java 里"`get()` 返回了就说明算完了"在这里不成立：要让"返回"等于"完成"，得用 `TORCH_NCCL_BLOCKING_WAIT=1`、给 `wait()` 传 timeout，或者自己做一次 `torch.cuda.synchronize()`。

要注意 `wait()` 等的是**调用 `wait()` 时的当前 stream**。如果在 stream A 上发起 all_reduce、切到 stream B 再调 `wait()`，被插屏障的是 B；A 上后续对 `t` 的操作没有任何保护。这是多 stream 代码里一个常见的隐蔽错误。

![wait() 插错 stream：A 上发起、B 上等待](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-wait-wrong-stream.svg)

### 5. 什么时候 CPU 才真的阻塞

在 `ProcessGroupNCCL` 的路径上，CPU 线程真正停下来等 GPU 只有这几种情形：

| 情形 | 行为 |
|---|---|
| `TORCH_NCCL_BLOCKING_WAIT=1` | 所有 wait() 变成轮询 isCompleted() 直到完成或超时；同时不再创建 watchdog 线程 |
| `work.wait(timeout=timedelta(...))` | 显式传超时，同样进入轮询 |
| `dist.barrier()` | isBarrierOp_ 且未完成 → currentStream.synchronize() |
| 非阻塞 communicator 的 waitReady | 初始化 / abort 阶段轮询 ncclCommGetAsyncError |
| 用户自己的同步 | .item() / .cpu() / torch.cuda.synchronize() / cudaMemcpy 到 pageable 内存 / cudaFree |

Table: ProcessGroupNCCL 路径上 CPU 线程真正阻塞等 GPU 的情形

最后一类不是 c10d 的，但它们决定了程序的实际节奏，第六章的"重叠杀手"全在这一类。

`dist.barrier()` 在 NCCL 后端上的实现是一次 1 元素的 all_reduce 加一次 `currentStream.synchronize()`，所以它确实阻塞 CPU；同时它只保证"所有 rank 都执行到了 barrier 这一行"，并不保证此前所有 rank 的其他 stream 上的工作都已完成。

### 6. 回答核心问题

**`work = dist.all_reduce(t, async_op=True)` 返回时，通信开始了吗？** 不一定，且大概率没有。返回时能保证的只有三件事：

1. NCCL kernel 已经入队到本进程该 device 的 NCCL 内部 stream；
2. 这条 stream 上插了一个 `cudaStreamWaitEvent`，kernel 不会在当前 stream 上此前的操作完成之前开始；
3. `t` 的引用已被 stash，不会被 allocator 回收。

kernel 何时真正开始，取决于当前 stream 的积压、GPU 的 SM 空闲情况、以及其他 rank 何时启动同一次集合通信。C++ 侧 `WorkNCCL::isStarted()` 用 start event 回答这个问题（需要 `TORCH_NCCL_ENABLE_TIMING`，且没有暴露到 Python 的 `Work` 上），用户侧只能靠 profiler 看。

**`work.wait()` 返回时，通信完成了吗？** 不一定。默认配置下 `wait()` 只往当前 stream 插入对 `ncclEndEvent_` 的等待，CPU 立即返回，此时 NCCL kernel 可能还在跑、甚至还没开始。它保证的是**因果关系**：此后在当前 stream 上排入的任何 kernel，都会在 NCCL kernel 完成之后执行。只有 `TORCH_NCCL_BLOCKING_WAIT=1`、显式 `timeout`、或随后自己做一次 `torch.cuda.synchronize()`，"返回"才等于"完成"。`work.is_completed()` 是那个可以随时问的非阻塞探针。

**在此期间修改 `t` 会发生什么？** 分三种情况：

- 在 `wait()` 之前、当前 stream 上对 `t` 发一个 kernel（`t.add_(1)`、`t.zero_()`）：当前 stream 与 NCCL stream 之间此时**没有任何依赖**，两个 kernel 可能并发读写同一块显存，结果是未定义的——可能归约的是改过的值、可能改写被归约结果覆盖、可能两边各改一半。NCCL 的 in-place all_reduce 既读 `t` 又写 `t`，所以"只读 `t`"同样不安全：`t.sum().item()` 读到的可能是归约前、归约中或归约后的值。
- 在 `wait()` 之前 `del t` 或让 `t` 出作用域：安全。`stashed_for_allocator_safety_` 持有引用，块不会归还给 allocator；`wait()` 之后 unstash，此时当前 stream 已经等待了 `ncclEndEvent_`，后续复用这块显存的 kernel 必然排在 NCCL kernel 之后。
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

没有额外机制的话，第 5 行的 `fill_` 与第 2 行的 NCCL kernel 会在两条 stream 上并发写同一块显存。这就是 `ProcessGroupNCCL.cpp` 里 `[Sync Streams]` 注释描述的第二个问题："We also need to make sure input tensors are not freed before their usages on ncclStreams finish"。

![跨 stream 的 use-after-free：块 B 怎么从 t 转到 u 手里](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-allocator-pool.svg)

### 2. 旧方案：`recordStream`

`c10::cuda::CUDACachingAllocator::recordStream(block, stream)` 告诉 allocator "这个块还被 stream 用着"。释放时 allocator 不立即回收，而是在 stream 上 record 一个 event，把块放进待回收队列，此后每次分配前 `cudaEventQuery` 一遍，event 过了才真正回收。ProcessGroupNCCL 早年对每个输入输出 tensor 调 `recordStream(ncclStream)`，2.12 的 `ProcessGroupNCCL.cpp` 里只剩两处还在用它：`pointToPoint`（对 send/recv 的 tensor）与 `allreduce_sparse`（对输出与 `recvIndices`，旁边的 TODO 写着 "not changing the lifetime management of outputs this time, revisit later"）；`collective()`、`collectiveCoalesced()` 以及 `alltoall_base`/`alltoall` 都已走 stash。

它的代价有两个：

1. **延迟回收**：块要等 NCCL kernel 完成才可复用，在通信密集的循环里会让峰值显存上升——这是 FSDP 文档里 `limit_all_gathers` 一类选项存在的背景之一。
2. `recordStream` 的 event 查询发生在分配路径上，在高频分配的代码里有可测量的开销。

![recordStream 怎么推迟回收：块挂在 event 上，分配时轮询](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-record-stream.svg)

### 3. 现方案：stash 到 `TensorShelf`

现在的方案是不告诉 allocator 任何事情，而是**让 `WorkNCCL` 多持有一份引用**。`collective()` 里 `work->stashed_for_allocator_safety_->stash(inputs / outputs)`，`synchronizeStream()` 里先 `ncclEndEvent_->block(currentStream)` 再 `unstash()`。顺序就是安全性的全部：unstash 之后 shelf 不再持有引用，块一旦回到当前 stream 的空闲池，当前 stream 已经被插了"等 NCCL 完成"的屏障，任何复用这块内存的 kernel 都排在 NCCL kernel 之后。用户手里的 `work` 也持有这个 tensor（all_reduce 的输出就是 `t`，`collective()` 把它存进 `work->outputs_` 和 future），所以块要等 `wait()` 之后 `work` 也释放才回池；shelf 防的是另一种情况：`work` 在 `wait()` 之前就被丢掉，watchdog 手里那份 `WorkNCCL` 拷贝不带 `outputs_`，只剩 shelf 留着块。

用上一节那段代码的时间线对比两种情况，stash 一栏在 `del t` 之后补上 `work.wait()` 和 `del work`（横轴是时间，stream 行上的色块是 GPU 上实际执行的 kernel，斜线块是 stream 在等 event，CPU 一行是入队顺序）：

![无保护与 stash 保护下的时间线](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-stash-timeline.svg)

这个方案没有 `recordStream` 的分配路径开销，块的回收也不依赖 event 查询；代价是 tensor 的生命周期被延长到 `wait()` 那一刻，用户忘了 `wait()` 就会一直占着。头文件里 `TORCH_NCCL_AVOID_RECORD_STREAMS` 的注释解释了这个取舍。这个变量曾是可选项，2.12 的构造函数里已经变成 `TORCH_WARN_ONCE("TORCH_NCCL_AVOID_RECORD_STREAMS is the default now, this environment variable is thus deprecated.")`：默认走 stash，集合通信路径不再调 `recordStream`，设置它只会得到这条警告。

### 4. 不调 `wait()` 会怎样

`Watchdog::runLoop` 里有对应处理：当 watchdog 发现某个 `work.isCompleted()` 而它的 shelf 非空，就把 shelf 的 `shared_ptr` 挪到 `ProcessGroupNCCL::shelvesToUnstash_`；下一次主线程调任何集合通信、进入 `workEnqueue` 时统一 unstash。注释说明为什么不在 watchdog 线程直接 unstash："directly unstashing from watchdog thread would cause some rare problems"——tensor 析构可能触发 autograd meta 的析构，需要在用户线程进行。

```mermaid
%% 图：不调 wait() 时 shelf 的去向：watchdog 线程只转移，下一次集合通信在主线程里 unstash
sequenceDiagram
    participant M as 主线程
    participant PG as ProcessGroupNCCL 的两个列表
    participant W as Watchdog 线程
    M->>PG: all_reduce(t, async_op=True)：work 进 workMetaList_，shelf 持有 t
    Note over M: 用户没调 work.wait()，t 的引用还在 shelf 里
    loop 每 100 ms
        W->>PG: workMetaList_ 里的 work.isCompleted()？
    end
    W->>PG: 已完成且 shelf 非空：shelf 推进 shelvesToUnstash_
    W->>PG: 把 work 从 workMetaList_ 删掉
    M->>PG: 下一次集合通信进 workEnqueue：逐个 unstash()，再清空 shelvesToUnstash_
    Note over M: t 的引用到这里才归零，块回到 allocator
```

所以忘记 `wait()` 不会泄漏，但显存会多占到"kernel 完成 + 下一次集合通信"为止，且正确性没有保障（当前 stream 从未等过 NCCL）。

### 5. 用户侧要守的规矩

1. async_op=True 之后、wait() 之前，不在任何 stream 上读写参与通信的 tensor
2. wait() 要在将来使用结果的那条 stream 上调（wait 等的是"当前 stream"）
3. 如果输出 tensor 会在第三条 stream 上使用，wait() 之后还要自己加 event 依赖
4. 通信输入若是在非当前 stream 上算出来的，发起 all_reduce 前先让当前 stream 等那条 stream（syncStream 只看当前 stream）
5. 每个 async work 都要 wait()，否则 tensor 引用会被 shelf 持有到下一次集合通信

第 4 条容易被忽略：`syncStream` record 的是**当前 stream** 的 event，如果 `t` 是在另一条 stream 上刚算出来的、当前 stream 上什么都没发生，NCCL stream 等到的 event 立刻触发，kernel 可能在 `t` 算完之前就开始读它。

![通信输入在副 stream 上算出来时，要先让当前 stream 等它](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-input-side-stream.svg)

## 六、`async_op=True` 与计算通信重叠

### 1. 重叠的两本账

[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)的 α-β 模型给出一次 ring all_reduce 的时间：

$$
T_{\text{ring}} = 2(n-1)\,\alpha + \frac{2(n-1)}{n}\cdot\frac{S}{\beta}
$$

以默认节点（8 卡 H100 + NVSwitch）、一个 25 MB 的 DDP bucket 为例（非实测，理论值）：每 rank 收发 $$\frac{2\times 7}{8}\times 25\ \text{MB} \approx 43.75\ \text{MB}$$；NVLink 每 GPU 双向合计 900 GB/s、单向 450 GB/s，带宽项约 $$43.75\ \text{MB} / 450\ \text{GB/s} \approx 97\ \mu s$$；加上 $$14\alpha$$ 的延迟项（节点内 α 取几微秒量级），一次 bucket 的 all_reduce 在 100～150 µs 量级。跨机（每 GPU 一张 400 Gb/s ≈ 50 GB/s 单向的网卡）带宽项变成 $$43.75\ \text{MB} / 50\ \text{GB/s} \approx 875\ \mu s$$。

同一时间 GPU 能算多少？H100 SXM 的 BF16 dense Tensor Core 标称约 990 TFLOPS，一个 $$8192^3$$ 的 BF16 GEMM 约 $$1.1\times 10^{12}$$ FLOP，理论下界约 1.1 ms，实际约 1.45～1.5 ms——NVIDIA 的 Tilus 项目在 H100 SXM 上测同一形状的 cuBLAS 是 1.46 ms、752 TFLOPS，约为稠密峰值的 76%（注意这是 SXM；H100 NVL / PCIe 的峰值低两成，同一个 GEMM 要 2 ms 以上）。也就是说，一个大 GEMM 的时间足够掩盖一到两次跨机 bucket all_reduce（跨机带宽项 875 µs）。反向传播里每个 bucket 就绪后就发起 all_reduce、同时继续算下一层的梯度，通信几乎全部藏在计算后面——这是数据并行能 scale 的前提。反过来，如果重叠失效，每个 step 要多付出所有 bucket 的通信时间之和：梯度 1 GB 跨机约 35 ms，相当于 step 时间的十分之一量级——按一个 300 ms 的 step（随模型与并行配置而异，这里只是代入一个数）算是 12%。

![重叠的账：一次 bucket all_reduce 与一个大 GEMM 各要多久](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-overlap-budget.svg)

带宽的账说：重叠能省的是通信的全部时间，上限由"计算时间是否 ≥ 通信时间"决定。延迟的账说：重叠**不能**省掉 α——每次集合通信的 kernel 启动、握手、协议开销仍然发生，只是被藏起来了；小消息很多时，藏得住时间，藏不住 SM 占用。

### 2. GPU 上并发的条件

两条 stream 上的 kernel 能否真的同时跑，由硬件决定，PyTorch 与 NCCL 都只能提供条件：

**SM 资源。** NCCL kernel 的 grid 是 nChannels 个 block，每个 block 的线程数由 `NCCL_NTHREADS`（`src/graph/tuning.cc` 里 `NCCL_PARAM(Nthreads, "NTHREADS", -2)`）与协议决定，Simple 协议通常 512 线程。8 卡节点内 NCCL 一般用 2～32 个 channel（上限是 `MAXCHANNELS`，NCCL 2.28.9 的 `src/include/device.h` 里是 64，32 只是常见取值而非上限），所以 NCCL kernel 占的是**几十个** SM——公开测量里 AllGather 大致占 132 个 SM 中的 24 个，节点内 P2P 默认 32 个——剩下的留给 GEMM。但 GEMM kernel 通常按"填满所有 SM"的 grid 启动，如果它先占满，NCCL kernel 就要等它的 block 退出才能插进去；反过来 NCCL 先占几个 SM，GEMM 的 block 少了几个位置，会慢一点——量级是几个百分点，而且不只是少几个 block 的算力：被挤走的 block 变成尾部 straggler，拉长的是 GEMM 的关键路径。`NCCL_MAX_CTAS` / `NCCL_MIN_CTAS`（`src/init.cc`）或 `ncclConfig_t` 的 `maxCTAs` 限制 NCCL 用的 block 数，是"用带宽换 SM"的旋钮。

**优先级。** `TORCH_NCCL_HIGH_PRIORITY=1` 让 NCCL stream 成为高优先级：GEMM 的 block 陆续退出时，空出来的 SM 优先给 NCCL 的 block。这对"GEMM 先占满、NCCL 等不到 SM"的情况有效，代价是 GEMM 的尾部会慢一些。它不能抢占正在运行的 block。

![GEMM 占满 SM 时 NCCL kernel 什么时候能跑](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-sm-contention.svg)

**没有隐式序列化。** 同一进程内两条 stream 之间只要没有 event 依赖、没有 device 级同步、没有跨 stream 的内存操作，硬件就可以并发。下一节列的"杀手"全部是在无意中制造了这种序列化。

**NCCL 侧没有阻塞。** [《NCCL 架构》的「proxy 线程：GPU 不能驱动网卡」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#5-proxy-线程gpu-不能驱动网卡)说过跨机时 NCCL kernel 依赖 proxy 线程推动网络请求，如果 proxy 线程被抢占（CPU 绑核不当、CPU 过载），kernel 在 GPU 上自旋、看起来"在跑"其实在等，SM 被占着但没有进度。

### 3. 重叠杀手清单

| 杀手 | 机制 | 表现 |
|---|---|---|
| `.item()` / `.cpu()` /<br/>`bool(tensor)` / `print` | `cudaMemcpy` 到 pageable 内存 = 当前 stream 同步 + CPU 阻塞<br/>后续 kernel 无法提前入队 | CPU 停在这一行，GPU 队列跑空；<br/>trace 上 GPU 有空洞，通信独占 |
| `torch.cuda.synchronize()` | device 级同步，等所有 stream | 同上，且连 NCCL stream 一起等 |
| Caching Allocator 的 `cudaFree` | 申请显存失败 → `release_cached_blocks` →<br/>`synchronize_and_free_events` + `cudaFree`（隐式设备同步） | 随机出现的 `cudaFree`，trace 上一段几百微秒到几毫秒的全 GPU 静止 |
| `wait()` 放得太早 | 当前 stream 立刻等 NCCL end event，后面的 GEMM 排在通信后 | CPU 不阻塞、看似异步，GPU 上却串行 |
| `async_op=False` | kernel 排在当前 stream，与前后计算串行 | 同上 |
| 同一条 stream 上做通信 | 多个 process group 共用 stream 或手工 `with torch.cuda.stream` | 通信之间互相排队 |
| GEMM 占满 SM | NCCL block 排不进去，等 GEMM 尾部 | 通信 kernel 的起点被推后 |
| CPU 侧 launch 太慢 | Python 开销 > kernel 时间，GPU 饥饿 | 两条 stream 都有空洞，不是重叠问题 |

Table: 重叠杀手清单

Caching Allocator 那一行：`c10/cuda/CUDACachingAllocator.cpp` 的分配路径在拿不到合适块时调 `release_cached_blocks`，它先 `synchronize_and_free_events`（等所有待回收块的 event），再对空闲 segment 逐个 `cudaFree`；`cudaFree` 本身隐含设备同步。所以显存碎片化、峭值逼近上限时，会在不可预测的位置插入全 GPU 同步，重叠随之消失。`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 让 segment 可以增长而不是释放重分配，能显著减少这类 `cudaFree`。

### 4. 在 profiler trace 里怎么看

重叠成立与不成立，在 trace 上是三种一眼能认出来的形状（三段共用一条时间轴，前序 kernel、GEMM、all_reduce 的长度在三段里完全一样，变的只是它们怎么排）：

![重叠成立与两种失效的 GPU 时间线](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-overlap-timelines.svg)

三段的差别全在"谁在等"：第一段没人等，两条 stream 各跑各的；第二段是**当前 stream 在等 NCCL stream**，CPU 一行上看不出任何异常，所以光看 CPU 侧的"异步"会以为没问题；第三段是**CPU 在等 GPU**，当前 stream 上那段空洞比第二段的"等 event"更长——多出来的就是 CPU 被 `cudaMemcpy` 挡住、新 kernel 发不出去的时间。

`torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])` 导出的 Chrome trace 里，每条 CUDA stream 一行，kernel 按 stream 分行显示。检查项：

1. **NCCL kernel 在哪一行**：名字以 `ncclDevKernel_` 开头（如 `ncclDevKernel_AllReduce_Sum_f32_RING_LL`），它所在的 stream id 应与 GEMM 不同；同一行说明 `async_op` 没生效或走了同步模式。
2. **时间轴上是否重叠**：NCCL kernel 的 `[start, end]` 与 GEMM kernel 的 `[start, end]` 有交集才算重叠；紧邻但不相交 = 串行。
3. **CPU 行上的同步点**：`cudaStreamSynchronize` / `cudaDeviceSynchronize` / `cudaMemcpy`（非 Async）/ `cudaFree` 出现在 all_reduce 与 GEMM 之间 = 杀手。
4. **`cudaStreamWaitEvent`**：每次 async all_reduce 应看到两个：一个在 NCCL 侧（`syncStream`），一个在 `wait()` 处；`wait()` 的那个如果紧跟在 all_reduce 后面、GEMM 之前 = wait 放早了。
5. **NCCL kernel 的持续时间**：远长于 α-β 预测 = 在等其他 rank（straggler）或等 SM，不是带宽问题。

第 5 点是训练排障里最有用的一条：NCCL kernel 在 trace 上"很长"往往不是通信慢，而是本 rank 先到、在自旋等别人。对照多个 rank 的 trace，看谁的 kernel 最短，那个就是最晚到的。

### 5. 合并：`all_reduce_coalesced`、`_coalescing_manager` 与 DDP bucket 的账

回到 α-β：1000 个 25 KB 的梯度各做一次 all_reduce，延迟项 $$1000 \times 2(n-1)\alpha$$；合并成一个 25 MB 做一次，延迟项只有 $$2(n-1)\alpha$$，带宽项不变。节点内 NCCL 小消息的**一次调用**（含 kernel launch 与框架开销）通常在 10～30 µs 量级（非实测；这和 nccl-tests 打印的 8 字节 2～3 µs 不是一个口径——后者只量 kernel 内的一轮握手），1000 次就是 10～30 ms，而 25 MB 一次的带宽项只有约 100 µs。这就是 DDP 为什么要把梯度攒成 bucket（默认 `bucket_cap_mb` 25 MB）再通信：**把 1000 次延迟主导的调用变成 1 次带宽主导的调用**。bucket 的划分规则不在本篇范围，但它在通信层的实现是本篇的内容。

PyTorch 提供两级合并。`dist.all_reduce_coalesced(tensors)`（已标 deprecated，推荐用 `_coalescing_manager`）对应 `ProcessGroupNCCL::allreduce_coalesced` → `collectiveCoalesced`，一次 `WorkNCCL`、一次 event、一个 `ncclGroupStart/End` 里若干次 `ncclAllReduce`：

```cpp title="collectiveCoalesced：一个 ncclGroup 里若干次 ncclAllReduce"
// ProcessGroupNCCL.cpp, collectiveCoalesced（删节）
{
  torch::cuda::nccl::AutoNcclGroup nccl_group_guard(comm, useNonblocking());
  for (const auto i : c10::irange(inputs.size())) {
    C10D_NCCL_CHECK_TIMEOUT(fn(inputs[i], outputs[i], comm, ncclStream), ncclComm, ...);
  }
}
work->ncclEndEvent_->record(ncclStream);
```

`_coalescing_manager` 是 Python 侧的上下文管理器：

```python title="_coalescing_manager 的用法"
with dist._coalescing_manager(group, async_ops=True) as cm:
    for t in tensors:
        dist.all_reduce(t)       # 不发出，只记到 _world.pg_coalesce_state[group]
cm.wait()                        # 退出 with 时才真正调 group.allreduce_coalesced(tensors, opts)
```

它要求块内所有操作同类型（都是 all_reduce、或都是 all_gather_into_tensor、或都是 reduce_scatter_tensor），退出时合成一次 `*_coalesced` 调用。传了 `device` 参数时走旧路径：`group._start_coalescing(device)` → `ProcessGroupNCCL::startCoalescing` 设置 `coalescing_state_ |= CoalActive` 并 `ncclGroupStart()`，块内每次 `collective()` 只做 enqueue 不 record event（`if (!coalescing_state_) ncclEndEvent_->record`），`endCoalescing` 统一 `ncclGroupEnd()`、record 一个 end event、返回一个代表整块的 `WorkNCCL`。

合并为什么有效，从 NCCL 侧看是[《NCCL 架构》的「group 语义与 send/recv 配对」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#6-group-语义与-sendrecv-配对)讲的 group 语义：`ncclGroupStart/End` 之间的多个操作被 `src/enqueue.cc` 合并进同一个 kernel plan，一次 launch、channel 间并行处理不同的 buffer；从 c10d 侧看是**一个 Work、一个 event、一次 watchdog 项**，减少的是 PyTorch 自己的每次调用开销。两级合并叠加，才把每 step 几千个小梯度的通信压到几十次 kernel launch。

注意合并不等于拼接：`all_reduce_coalesced` 的输入仍然是多个不连续的 tensor，NCCL 对每个都要独立处理，只是共享一次 launch 与握手；DDP 的 bucket 则是真正 flatten 成一块连续显存后做一次 all_reduce，是更彻底的合并。两者在 α 上的收益相同，在带宽利用上后者更好（一块大 buffer 比多块小 buffer 更容易切满所有 channel）。三种做法在 c10d 层与 NCCL 层各付出什么（N 个梯度 tensor，n 个 rank）：

| 做法 | kernel launch | `WorkNCCL` / end event / watchdog 项 | 显存布局 | 延迟项 | 带宽利用 |
|---|---|---|---|---|---|
| N 次独立 `dist.all_reduce` | N 次 | N 份 | N 块各自独立 | N × 2(n−1)α | 每块单独切 channel，小块切不满 |
| `all_reduce_coalesced` / `_coalescing_manager` | 1 次（`ncclGroupStart/End` 合成一个 plan） | 1 份 | N 块不连续，NCCL 逐块处理 | 2(n−1)α | 共享一次握手，但每块仍各自切分 |
| DDP bucket（flatten 后一次 `all_reduce`） | 1 次 | 1 份 | 1 块连续（多一次 flatten 拷贝） | 2(n−1)α | 一块大 buffer 切满所有 channel |

Table: 独立 all_reduce、coalesced 与 bucket 的对比

![独立调用、coalesced 与 bucket：3 个梯度各付出什么](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-coalesce-three-ways.svg)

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

函数式集合通信的"等待"不再是 `work.wait()` 而是 `wait_tensor(tensor)`，同样是一个算子（`_c10d_functional.wait_tensor`）。它从 `WorkRegistry` 里 `pop_works(tensor)` 取出登记过的 `Work` 并调 `wait()`——在 NCCL 后端上仍然是 stream 级的 `ncclEndEvent_->block(currentStream)`。文件头部注释对两种模式的说明：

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

图里有了 `all_reduce` 与 `wait_tensor` 两个节点，编译器就能做两件手工很难做对的事：把 `all_reduce` 尽量**提前**（输入一就绪就发），把 `wait_tensor` 尽量**推后**（用到结果前一刻才等），中间填入无依赖的计算。Inductor 的相关配置在 `torch/_inductor/config.py`：`reorder_for_compute_comm_overlap`（默认 `False`）与 `reorder_for_compute_comm_overlap_passes`，注释给出的推荐组合是 `reorder_communication_preserving_peak_memory` → `sink_waits_iterative` → `reorder_communication_preserving_peak_memory`。"preserving peak memory" 说明了重排的约束：通信提前意味着输出 buffer 提前分配、输入 buffer 延后释放，重叠窗口越大峰值显存越高，这与第五章 stash 方案的取舍是同一件事。

![torch.compile 重排通信节点：all_reduce 提前、wait_tensor 推后](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-compile-reorder.svg)

函数式集合通信没有改变 NCCL 层的任何东西——stream、event、`WorkNCCL` 全部照旧——它改变的是"谁来决定 wait 的位置"。

## 八、错误处理与超时：watchdog 与 heartbeat monitor

### 1. 两条边线程

`ProcessGroupNCCL` 的构造函数创建 `Watchdog` 与 `HeartbeatMonitor` 两个对象，然后 `watchdog_->start()`（`blockingWait_` 模式下不启 watchdog）；heartbeat monitor 的线程不是构造函数直接起的，而是 `Watchdog::run` 进入 `runLoop` 之前调 `pg_->heartbeatMonitor_->start()` 拉起的，所以没有 watchdog 就没有 heartbeat monitor。线程名分别是 `pt_nccl_watchdg` 与 `pt_nccl_heartbt`，`py-spy dump --native` 或 `gdb` 里能看到。

三条线程之间没有直接调用关系，全靠两个共享变量（`workMetaList_`、`heartbeat_`）和 TCPStore 上的信号联系起来：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 290}}}%%
%% 图：两条边线程：Watchdog 每 100 ms 遍历 workMetaList_ 并给 heartbeat_ 计数，HeartbeatMonitor 读心跳并轮询 TCPStore 的 dump 信号
flowchart TB
    Main["<b>主线程</b><br/>collective() → workEnqueue(work)"]
    List["<b>workMetaList_</b><br/>WorkNCCL 拷贝列表（mutex 保护）"]
    WD["<b>Watchdog 线程 pt_nccl_watchdg</b><br/>• 每 100 ms（kWatchdogThreadSleepMillis）遍历一轮<br/>• 一轮：查 NCCL 异步错误 → 查超时 → 查完成 → 清理<br/>• 每轮 heartbeat_++"]
    HB["heartbeat_ 计数器"]
    HM["<b>HeartbeatMonitor 线程 pt_nccl_heartbt</b><br/>• 每 480 s（TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC）读一次 heartbeat_<br/>• 每 1 s 轮询 TCPStore 上的 dump 信号"]
    Store["<b>TCPStore（两个 key）</b><br/>exception_dump / remote_error"]
    Peers["其他 rank 的 HeartbeatMonitor"]
    Dump["dump Flight Recorder"]
    Exit["<b>进程退出</b><br/>• handleException → 抛异常退出<br/>• 或 terminateProcess → std::abort()"]
    Main -->|"入队"| List
    List -->|"轮询"| WD
    WD -->|"++"| HB
    HB -->|"计数长期不变 = watchdog 卡死"| HM
    WD -.->|"start()（runLoop 之前）"| HM
    WD -->|"超时或错误时 broadcastDumpSignal"| Store
    Store -->|"轮询到信号"| Peers
    Store -->|"轮询到信号"| HM
    WD --> Dump
    HM --> Dump
    Peers --> Dump
    Dump --> Exit
    classDef thr fill:#e3f2fd,stroke:#1565c0;
    classDef shr fill:#fff8e1,stroke:#f9a825;
    classDef bad fill:#ffebee,stroke:#c62828;
    class Main,WD,HM,Peers thr;
    class List,HB,Store shr;
    class Dump,Exit bad;
```

> [!NOTE] Java 经验参照：ExecutorService 的异常与 watchdog 线程
> 往 `ExecutorService` 提交的任务里抛了异常，异常不会出现在提交线程的栈上，要到 `Future.get()` 才被重新抛出；没人调 `get()`，异常就留在 `FutureTask` 里——这是 Java 里典型的"任务静默失败"。集合通信的错误是同一个形状：`ncclAllReduce` 入队时不会失败，网络断、对端进程死这类问题由 NCCL 后台记在 communicator 上，要调 `ncclCommGetAsyncError` 才看得见，而用户不调 `wait()` 就没人去调它。对不上的地方正是 `ProcessGroupNCCL` 多做的那件事：它不指望用户调 `wait()`，而是起一条 watchdog 线程每 100 ms 代替用户去问一遍。Java 标准库里没有这个角色，要自己给线程池挂 `ThreadPoolExecutor.afterExecute` 或另起一条巡检线程才有同样的效果。

头文件注释解释了为什么需要独立线程："we can't rely on the user calling certain methods like wait(), isCompleted() etc. to detect and remediate errors"——如果 rank 3 hang 了，rank 0 的主线程可能正阻塞在自己的 `.item()` 上，永远不会去问 `Work` 的状态。

![主线程卡住时，独立的 watchdog 线程照样报超时](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-watchdog-independent.svg)

### 2. watchdog 每 100 ms 做什么

`Watchdog::runLoop` 对 `workMetaList_` 里每个未完成的 work 依次做：

```cpp title="Watchdog::runLoop 对每个 work 做的检查"
// ProcessGroupNCCL.cpp, Watchdog::runLoop（删节）
work.checkAndSetException();                    // ncclCommGetAsyncError：NCCL 后台报错了吗
bool timedout = !work.exception() && work.checkTimeout();   // steady_clock::now() - workStartTime_ >= opTimeout_
if (timedout) { pg_->error_ = ErrorType::TIMEOUT; desyncDebugger_.run(); }
if (work.exception()) {
  LOG(ERROR) << "failure detected by watchdog at work sequence id: " << work.seq_ << ...;
  work.printTraceback();                        // Flight Recorder 里记的发起栈
  if (propagatePgError_) pg_->broadcastSignal(store_, "remote_error:" + pg_uid_, rank_);
  pg_->broadcastDumpSignal();                   // 通过 TCPStore 通知其他 rank dump
  std::this_thread::sleep_for(getDumpTimeout() * 4);   // 给 dump 留时间
  if (SHOULD_CLEAN_UP(asyncErrorHandling_)) { work.abort(); pg_->abortComms(); }
  work.handleException(asyncErrorHandling_);    // SHOULD_TEAR_DOWN → rethrow → 进程退出
}
if (work.isCompleted()) { /* 转移 shelf、更新 lastCompletedSeq、Flight Recorder retire、从 list 删除 */ }
```

**说明**：

**1、超时是 host 时钟**：`checkTimeout` 比较的是 `workStartTime_`（`WorkNCCL` 构造时的 `steady_clock::now()`，即入队时刻）到现在的流逝时间，不是 GPU 上的执行时间。一个集合通信如果因为当前 stream 前面积压了 10 分钟的计算而迟迟不开始，同样会超时——这就是[《nccl-tests、调优与排障》的「为什么 checkpoint 保存或数据加载卡住会表现为 NCCL timeout」一节](/nccl-tests-tuning-and-debugging-hangs.html#2-为什么-checkpoint-保存或数据加载卡住会表现为-nccl-timeout)要讲的事：不是通信慢，是通信前面有东西把 stream 或 CPU 占了 10 分钟。

**2、异步错误的来源是 `ncclCommGetAsyncError`**：网络断了、对端进程死了，NCCL 的 proxy 线程会把错误记到 communicator 上，这个函数取出来；kernel 本身不会报错，它只会一直自旋。

**3、先 dump 再处置**：`broadcastDumpSignal` 通过 TCPStore 的 `exception_dump` key 通知所有 rank 的 heartbeat monitor 各自 dump Flight Recorder（需 `TORCH_NCCL_TRACE_BUFFER_SIZE > 0`，默认 2000，`TORCH_NCCL_DUMP_ON_TIMEOUT` 默认 true），然后 sleep 给 dump 留时间，所以从超时到进程退出之间还有几十秒。

一轮里对一个 work 的检查和处置顺序：

```mermaid
%% 图：Watchdog::runLoop 对一个 work 的一轮检查：先看异步错误，再看超时，出错就 dump 后处置，完成就收尾
flowchart TB
    L["<b>Watchdog::runLoop</b><br/>• 每 100 ms 一轮，heartbeat_ 加一<br/>• 遍历 workMetaList_，对每个 work 做下面几步"]
    A["<b>① 查两件事</b><br/>• checkAndSetException：ncclCommGetAsyncError，NCCL 后台报错了吗<br/>• 没报错再 checkTimeout：now − workStartTime_ ≥ opTimeout_"]
    T{"超时？"}
    M["<b>标成超时</b><br/>• error_ = TIMEOUT<br/>• desyncDebugger_.run()"]
    X{"work.exception()？"}
    H["<b>② 处置</b><br/>• 打日志与 Flight Recorder 里的发起栈<br/>• broadcastDumpSignal：经 TCPStore 通知各 rank dump<br/>• sleep(dump 超时 × 4)<br/>• SHOULD_CLEAN_UP：abort communicator<br/>• handleException：SHOULD_TEAR_DOWN 时抛异常退出"]
    C{"isCompleted()？"}
    D["<b>③ 收尾</b><br/>• shelf 转进 shelvesToUnstash_<br/>• 更新 lastCompletedSeq，Flight Recorder retire<br/>• 从 workMetaList_ 删除"]
    K["<b>留在列表里</b><br/>• 下一轮再查"]
    L --> A --> T
    T -->|"是"| M --> X
    T -->|"否"| X
    X -->|"是"| H
    X -->|"否"| C
    C -->|"是"| D
    C -->|"否"| K
    classDef dec fill:#fff8e1,stroke:#f9a825;
    classDef step fill:#e3f2fd,stroke:#1565c0;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef fin fill:#e8f5e9,stroke:#2e7d32;
    class T,X,C dec;
    class L,A,K step;
    class M,H bad;
    class D fin;
```

**例子**：rank 3 卡在数据加载，rank 0 上 seq 42 的 all_reduce 在 10:00:00 入队（`workStartTime_`），`opTimeout_` 是 10 分钟。10:10:00 之前的约 6000 轮里，这个 work 每轮都走「否 → 否 → 否 → 留在列表里」；10:10:00 之后的第一轮 `checkTimeout` 命中，标成超时，接着走处置：广播 dump 信号，sleep 约 60 秒，默认的 `SkipCleanUp` 不 abort，直接抛 `DistBackendError` 退出。

### 3. 超时之后：`TORCH_NCCL_ASYNC_ERROR_HANDLING` 的四种模式

```cpp title="ErrorHandlingMode 的四种模式"
enum ErrorHandlingMode {
  NoHandling = 0,   // 不处理异步错误，watchdog 只清理完成的 work
  TearDown = 1,     // abort communicator，然后 rethrow 让进程退出
  CleanUpOnly = 2,  // 只 abort communicator，不退出进程
  SkipCleanUp = 3   // 不 abort 直接退出进程（默认；注释：最后手段，以防 ncclCommAbort 自己 hang）
};
```

四个值其实是两个独立开关的组合，头文件里的两个宏 `SHOULD_CLEAN_UP(a)`（`a != NoHandling && a != SkipCleanUp`）与 `SHOULD_TEAR_DOWN(a)`（`a != NoHandling && a != CleanUpOnly`）各管一维：

| | 不 abort communicator | abort communicator（`SHOULD_CLEAN_UP`） |
|---|---|---|
| **进程继续活着** | `NoHandling` (0) | `CleanUpOnly` (2)：给上层做进程内恢复 |
| **rethrow 让进程退出（`SHOULD_TEAR_DOWN`）** | `SkipCleanUp` (3，默认) | `TearDown` (1) |

Table: TORCH_NCCL_ASYNC_ERROR_HANDLING 四个值的两个开关

默认值 `3` 意味着：超时后 PyTorch **不调用** `ncclCommAbort`，直接抛 `DistBackendError` 让进程崩。理由写在注释里：`ncclCommAbort` 本身也可能 hang（它要和对端协调、要等 proxy 线程退出），在一个已经出问题的集群上再依赖它不可靠；进程退出后由驱动回收资源更稳。`TearDown`（1）则先 `work.abort()` → `ncclComm_->abort()` → `ncclCommAbort` 再抛。哪种更合适取决于上层的容错方案（是整个作业重启，还是希望进程活着做 in-process 恢复），后者用 `CleanUpOnly`。

这个默认值是近期才定下的：头文件里该变量声明上方的 TODO 注释写着 "We want to eventually remove this variable and make users to use the default value (3 - SkipCleanUp)"，说明更早的版本默认值不同，这个开关本身也可能被移除。用旧版本时先查自己版本的默认值。

`TORCH_NCCL_BLOCKING_WAIT=1` 是另一套路径：没有 watchdog，主线程在 `wait()` 里轮询 `isCompleted()` 与 `checkTimeout()`，超时后 `abort()` 并从主线程抛异常。它的好处是异常在用户代码的调用栈里抛出、可以 try/except；坏处是 CPU 被阻塞、失去异步、以及用户没调 `wait()` 的操作不受保护。

`TORCH_NCCL_DESYNC_DEBUG=1` 打开 `DesyncDebugger`：每个 work 的 start/end 通过 store 记录，超时时汇总各 rank 停在哪个 seq，直接指出掉队者。它依赖 start event，所以隐含 `enableTiming_ = true`。`TORCH_NCCL_NAN_CHECK=1` 在 `collective()` 里对输入调 `checkForNan`（在 NCCL stream 上多跑一个 kernel），用于定位 NaN 首次出现的 rank 与操作，代价是每次集合通信多一次 kernel。

### 4. heartbeat monitor：看门狗的看门狗

watchdog 自己会 hang。它每轮调 `cudaEventQuery`（`finishedGPUExecutionInternal` 的注释："Although this seems to be a non-blocking call, but we did notice hangs in the past. It can hang if another thread is holding the CUDA global context lock"），`ncclCommGetAsyncError`、`ncclCommAbort` 也都可能不返回。`HeartbeatMonitor::runLoop` 每 `heartbeatTimeoutInSec_`（`TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC`，默认 `60 * 8` 即 480 秒）读一次 `pg_->getWatchdogHeartbt()`（转调 `Watchdog::getHeartbt()`），如果计数和上次一样，说明 watchdog 卡住了。两次读数隔 480 秒，所以从 watchdog 卡住到被发现要 8～16 分钟。发现后它 dump Flight Recorder 与 C++ 栈（`TORCH_NCCL_LOG_CPP_STACK_ON_UNCLEAN_SHUTDOWN`，默认 true），再最多 sleep 一个 `heartbeatTimeoutInSec_` 等进程自己退出，还没退出才 `terminateProcess` → `LOG(FATAL)` → `std::abort()`。错误信息里明确建议：如果确认是误报，"disable the heartbeat monitor (TORCH_NCCL_ENABLE_MONITORING=0)"。

![heartbeat monitor 为什么要 8～16 分钟才发现 watchdog 卡死](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-heartbeat-sampling.svg)

所以一个 hang 的完整时间线是：集合通信入队 → 10 分钟（`timeout`）后 watchdog 报超时 → 广播 dump 信号、sleep 约 60 秒 → 抛异常进程退出；如果 watchdog 自己也卡了，heartbeat monitor 要 8～16 分钟才判定它卡死，dump 完再等最多 8 分钟才强杀。按默认配置，这条时间线是：

| 情形 | 时刻 | 发生什么 |
|---|---|---|
| 默认路径 | t = 0 | 主线程 `workEnqueue(work)`，`workStartTime_ = now`<br/>GPU 上 NCCL kernel 自旋等 peer，没有任何错误可报 |
| ^^ | 0～10 min | watchdog 每 100 ms：`checkAndSetException` / `checkTimeout` / `isCompleted` |
| ^^ | t = 10 min | `checkTimeout` 命中（`opTimeout_`，host 时钟）<br/>`broadcastDumpSignal` → 各 rank 的 heartbeat monitor dump FR<br/>`sleep(getDumpTimeout() × 4)`，约 60 s，给 dump 留时间 |
| ^^ | t ≈ 11 min | `handleException(SkipCleanUp)` → 抛 `DistBackendError` → 进程退出 |
| watchdog 自己卡在<br/>`cudaEventQuery` / `ncclCommAbort` 里 | 卡住起 | `heartbeat_` 计数不再增长 |
| ^^ | 卡住后 8～16 min | heartbeat monitor 每 480 s 读一次计数，和上次相同 → 判定 watchdog 卡死 → dump FR + C++ 栈 |
| ^^ | 再 ≤ 8 min | sleep 最多 `heartbeatTimeoutInSec_` 等进程自己退出，没退出就 `terminateProcess` → `abort()` |

Table: 一个 hang 的默认时间线

总纲留给[《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)的问题"为什么会等到 timeout 才暴露"，答案的一半在这里：NCCL kernel 在 GPU 上自旋没有任何错误可报，唯一的信号就是时间。

### 5. `init_process_group(timeout=)` 到底约束什么

`timeout` 存进 `Backend::Options::timeout`，`ProcessGroupNCCL` 在 `collective()` 里通过 `assignTimeoutToWork` 拷给每个 `WorkNCCL` 的 `opTimeout_`。它约束的是**单次集合通信从入队到 end event 触发的 host 时间**，由 watchdog 用 `checkTimeout` 判断（或 blocking wait 下主线程判断）。它**不**约束：communicator 初始化（非阻塞模式下由 `TORCH_NCCL_NONBLOCKING_TIMEOUT` 管；阻塞模式下没有超时）、Store 操作（`store.set_timeout`，`init_process_group` 里用同一个 `timeout` 值设置了它）、`dist.barrier()` 之外的 CPU 阻塞。

![init_process_group(timeout=) 约束哪几段等待](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-timeout-scope.svg)

头文件里 `Options` 的注释还有一句容易误读的话："timeout in ProcessGroupNCCL::Options denote the timeout for operations. This is only used when blockingWait_ is enabled"。以 2.12 的实际代码为准，watchdog 路径同样用它（`checkTimeout` 里 `workTimeout = timeout ? *timeout : opTimeout_`，而 `opTimeout_` 正是 `assignTimeoutToWork` 从 `options_->timeout` 拷来的）。

### 6. 环境变量速查

以下变量名均在 2.12 的 `ProcessGroupNCCL.hpp` 的 `static std::vector<std::string> TORCH_NCCL_*` 声明中核对过（最后两个例外，见表里的说明），默认值取自 `ProcessGroupNCCL.cpp` 里对应的 `getCvarBool/getCvarInt` 调用。多数变量保留了不带 `TORCH_` 前缀的旧名作为别名（如 `NCCL_BLOCKING_WAIT`），本文一律用新名：

| 变量 | 默认 | 作用 |
|---|---|---|
| `TORCH_NCCL_BLOCKING_WAIT` | 0 | `wait()` 阻塞 CPU 轮询；不启 watchdog |
| `TORCH_NCCL_ASYNC_ERROR_HANDLING` | 3 (`SkipCleanUp`) | 超时/错误后的处置模式（0/1/2/3） |
| `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC` | 480 | heartbeat monitor 读 watchdog 心跳的间隔：两次读数相同即判定卡死；判定后再等最多这么久才强杀 |
| `TORCH_NCCL_ENABLE_MONITORING` | 1 | 是否启用 heartbeat monitor |
| `TORCH_NCCL_DUMP_ON_TIMEOUT` | 1 | 超时时 dump Flight Recorder |
| `TORCH_NCCL_TRACE_BUFFER_SIZE` | 2000 | Flight Recorder 环形缓冲大小；0 关闭 |
| `TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC` | 15000 | 给 dump 留的时间（watchdog 超时后 sleep 它的 4 倍） |
| `TORCH_NCCL_COORD_CHECK_MILSEC` | 1000 | monitor 轮询 TCPStore 信号的间隔 |
| `TORCH_NCCL_PROPAGATE_ERROR` | 0 | 经 TCPStore 把错误传给同组其他 rank |
| `TORCH_NCCL_DESYNC_DEBUG` | 0 | 超时时汇总各 rank 的 seq，定位掉队者 |
| `TORCH_NCCL_ENABLE_TIMING` | 0 | 创建 start event、允许 `getDuration()` |
| `TORCH_NCCL_NAN_CHECK` | 0 | 每次集合通信前检查输入 NaN |
| `TORCH_NCCL_HIGH_PRIORITY` | 0 | NCCL 内部 stream 用高优先级 |
| `TORCH_NCCL_AVOID_RECORD_STREAMS` | （已是默认） | stash 代替 `recordStream`；设置它只会得到弃用警告 |
| `TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK` | 0 | allocator 每个 segment 都向 NCCL 注册（user buffer registration） |
| `TORCH_NCCL_BCAST_UNIQUEID` | 1 | 经 Store 广播 `ncclUniqueId` |
| `TORCH_NCCL_RANKS_PER_ROOT` | 128 | 超过则走多 root 的 scalable init |
| `TORCH_NCCL_RETHROW_CUDA_ERRORS` | 1 | watchdog 遇到 CUDA 错误是否重抛 |
| `TORCH_NCCL_LOG_CPP_STACK_ON_UNCLEAN_SHUTDOWN` | 1 | 强杀前打印 C++ 栈 |
| `TORCH_NCCL_CUDA_EVENT_CACHE` | 1 | watchdog 用 event 缓存避免析构 event 时 hang |
| `TORCH_NCCL_USE_COMM_NONBLOCKING` | （未设） | 用 `ncclCommInitRankConfig` 非阻塞初始化<br/>不在 .hpp 声明，.cpp 里用 `c10::utils::check_env` 读取 |
| `TORCH_NCCL_NONBLOCKING_TIMEOUT` | 1800（秒） | 非阻塞初始化 / abort 的轮询上限<br/>不在 .hpp 声明，`NCCLUtils.cpp` 的 `nccl_nonblocking_timeout()`，默认 30 分钟 |

Table: TORCH_NCCL_* 环境变量速查

[《nccl-tests、调优与排障》的「Flight Recorder：记录什么、怎么开、怎么 dump」一节](/nccl-tests-tuning-and-debugging-hangs.html#4-flight-recorder记录什么怎么开怎么-dump)会展开 `TORCH_NCCL_TRACE_BUFFER_SIZE` 与 `TORCH_NCCL_DUMP_ON_TIMEOUT` 的用法。

## 九、对照：Gloo、UCC、PyNccl 与对称内存

本篇讲的那套机制（内部 stream、两个 event、`Work`、watchdog）里，有些是 c10d 的要求，有些只是 NCCL 后端的选择，与旁边几个实现对照：

| 实现 | 数据面走谁 | stream | `Work` 与 `wait()` 的语义 | 超时与错误检测 | 什么时候用它 |
|---|---|---|---|---|---|
| `ProcessGroupNCCL` | NCCL kernel 直接读写显存，跨机由 proxy 线程驱动网卡 | 每 deviceKey 一条内部 stream（`async_op=True` 时用）<br/>`async_op=False` 直接用当前 stream | `WorkNCCL`；`wait()` = 当前 stream 等 `ncclEndEvent_`，CPU 不阻塞 | watchdog 每 100 ms 轮询 + heartbeat monitor + Flight Recorder | 训练默认 |
| `ProcessGroupGloo` | CPU 上归约，gloo 的 TCP 或 ibverbs transport；CUDA tensor 先拷到 host | 没有 stream | `AsyncWork` 投进工作队列，由 `Options::threads`（默认 2）条 `pt_gloo_runloop` 线程同步执行；`wait()` 走 `Work::wait` 的条件变量，**真的阻塞 CPU** | 每个 `AsyncWork` 自带 `timeout_` | 进程组初始化、控制面同步、CPU 上的 metadata 交换；不占 SM |
| `ProcessGroupUCC` | UCX / UCC 的传输层 | 自己的内部 stream + `ucc_ee_h cuda_ee`（UCC 的 execution engine） | `WorkUCC`；非阻塞时 `fence->block(getCurrentCUDAStream())`，与 NCCL 后端同形；阻塞模式下主线程在 `while (!isCompleted())` 里空转 | `progress_thread` 推进请求，超时由 UCC 以 `UCC_ERR_TIMEOUT` 作为 status 返回；UCC 没有 abort | 需要适配多种网络时；NVIDIA GPU 上性能通常不及 NCCL |
| vLLM 的 `PyNcclCommunicator` | 同样是 NCCL kernel，但 `ctypes` 直接调 `libnccl.so` | `stream=None` 时取 `current_stream()`，没有内部 stream | 没有 `Work`、没有 event、没有 stash | 没有：靠上层健康检查 | 推理：要 stream 控制权与 CUDA Graph 可捕获性 |
| `SymmetricMemory` 的算子 | kernel 自己 load/store 对端显存，不经过 communicator | 就在当前 stream 上 | 没有 `Work`；同步靠 signal pad 的 `put_signal` / `wait_signal` / `barrier` | 没有 | 节点内、NVLink 全互联、小消息要最低延迟 |

Table: 五种实现在 stream、Work 与超时检测上的对照

### 1. Gloo：CPU 线程池，没有 stream

`ProcessGroupGloo`（`ProcessGroupGloo.hpp`）是 CPU 后端：`Options::threads` 默认 2，构造函数起 `threads_` 个工作线程，每次集合通信封装成 `AsyncWork` 投进队列，工作线程用 gloo 的算法（TCP 或 ibverbs transport）在 CPU 上做归约。它的 `Work::wait()` 是真正的 CPU 等待——等工作线程做完。对 CUDA tensor 它会先拷到 host。Gloo 的价值在于不依赖 GPU：进程组初始化、小的控制面同步（`dist.barrier(group=gloo_group)`）、CPU 上的 metadata 交换都可以用它，避免在 NCCL 上做 1 元素的 all_reduce 占 SM。

![Gloo 处理一个 CUDA tensor：拷到 host、工作线程归约、再拷回](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-gloo-cuda-tensor.svg)

### 2. UCC：另一种 GPU 后端

`ProcessGroupUCC`（`ProcessGroupUCC.hpp`）基于 UCX/UCC，同样支持 CUDA tensor：它有自己的 `stream` 与 `ucc_ee_h cuda_ee`（execution engine），集合通信在这条 stream 上触发。结构与 NCCL 后端相似（内部 stream、`WorkUCC`），差别在于底层用 UCX 的传输层而不是 NCCL 的 channel/proxy 模型，对 RDMA 与多种网络的适配更灵活，在 NVIDIA GPU 上性能通常不及 NCCL。它说明 c10d 的抽象是对的：换后端不需要改任何用户代码。

![ProcessGroupNCCL 与 ProcessGroupUCC：哪些层一样，哪些不同](/img/in-post/pytorch-communication-stack-processgroupnccl-and-streams-nccl-vs-ucc.svg)

### 3. vLLM 的 PyNccl：为什么绕开 ProcessGroupNCCL

vLLM v0.23.0 的 `vllm/distributed/device_communicators/pynccl_wrapper.py` 用 `ctypes.CDLL(so_file)` 直接加载 `libnccl.so`（路径由 `VLLM_NCCL_SO_PATH` 或 `find_nccl_library()` 决定），声明 `ncclCommInitRank`、`ncclAllReduce`、`ncclGroupStart` 等函数签名；`pynccl.py` 的 `PyNcclCommunicator.all_reduce(in_tensor, out_tensor=None, op=ReduceOp.SUM, stream=None)` 在 `stream is None` 时取 `current_stream()` 作为 NCCL kernel 的 stream。它仍然用 PyTorch 的 `ProcessGroup`（构造函数里断言 `dist.get_backend(group) != dist.Backend.NCCL`，实践中是 Gloo）或 vLLM 自己的 `StatelessProcessGroup` 做 rendezvous 与 uniqueId 广播，但数据面完全不经过 `ProcessGroupNCCL`。

为什么推理引擎要这么做，本篇只给结论，[《推理侧的通信：custom all-reduce 与 KV 传输》](/inference-communication-custom-all-reduce-and-kv-transfer.html)展开：

- **stream 控制。** 推理引擎自己管理 stream，希望 all_reduce 就排在当前 stream 上（与本篇第四章的同步模式相同），不需要 `WorkNCCL`、event、stash 这些为"异步 + 重叠"设计的机制；decode 阶段每层一次几十 KB 的 all_reduce，每次多几微秒的 host 开销都算钱。
- **CUDA Graph 捕获。** vLLM 把整个 decode step 捕获成 CUDA Graph 回放；`ProcessGroupNCCL::collective` 在捕获时会跳过 `workEnqueue`（`enqueue = ... && capture_status == None`），但 watchdog、event、Flight Recorder 这些与捕获交互的部分是额外风险面，直接调 `ncclAllReduce` 更可控。
- **不需要 watchdog。** 推理进程的 hang 由上层的健康检查处理，不需要一个每 100 ms 轮询、卡死后还要由 heartbeat monitor 强杀的线程。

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

- **分层**：dist.all_reduce → ProcessGroup（dispatcher 算子 c10d::allreduce_）→ Backend → ProcessGroupNCCL::collective → ncclAllReduce
- **Store**：TCPStore 只做控制面：rendezvous、ncclUniqueId 分发（rank 0 set / 其他 get）、dump 与错误信号
- **懒创建**：构造函数不建 communicator；第一次集合通信时 initNCCLComm，超过 TORCH_NCCL_RANKS_PER_ROOT 走多 root
- **对象**：每 deviceKey 一个 NCCLComm、一条内部 stream、一个 ncclEvents_；每次操作一个 WorkNCCL，带 end event（start event 需开计时）
- **同步模式**：async_op=False：kernel 排在当前 stream，不返回 Work，CPU 不阻塞，靠 stream 顺序保证正确
- **异步模式**：async_op=True：NCCL stream 等当前 stream 的 event → kernel → record end event；wait() = 当前 stream 等 end event
- **CPU 阻塞**：只有 TORCH_NCCL_BLOCKING_WAIT、显式 timeout、barrier、用户自己的同步才阻塞 CPU
- **核心问题**：返回 ≠ 开始，wait 返回 ≠ 完成；wait 前碰 t（读或写）= 数据竞争；del t 安全（stash）
- **生命周期**：默认 stash 到 TensorShelf、wait() 后 unstash；recordStream 只剩少数路径；不 wait 则 watchdog 转移 shelf
- **重叠**：条件：不同 stream + 无隐式同步 + SM 有余量；杀手：.item()、synchronize、cudaFree、wait 放早、同 stream
- **合并**：_coalescing_manager / all_reduce_coalesced → ncclGroupStart/End，一个 Work 一个 event；把 α 主导变 β 主导
- **函数式**：_functional_collectives 让通信成为算子；AsyncCollectiveTensor 首次使用时 wait；compile 可重排
- **超时**：watchdog 每 100 ms 查异步错误与 host 时钟超时；默认 SkipCleanUp 直接退出；heartbeat monitor 每 480 s 查一次 watchdog 心跳，卡死就强杀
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
  - 是启动阶段（store get `ncclUniqueId` 超时 → rank 0 没起来或网络配置）还是运行阶段
  - 超时报的 seq 与 op 是什么；开 `TORCH_NCCL_DESYNC_DEBUG` 或看 Flight Recorder 对齐各 rank
  - 集合通信前面是否有长时间的 CPU 阻塞（checkpoint、数据加载）—— host 时钟超时
  - 是 watchdog 报的（10 分钟）还是 heartbeat monitor 报的（watchdog 自己卡了，卡住后 8～16 分钟判定，再等最多 8 分钟强杀）
  - 想在进程内恢复 → `TORCH_NCCL_ASYNC_ERROR_HANDLING=2`；想尽快退出 → 保持默认 3

### 3. 本篇涉及的源码与工具位置

| 主题 | 路径 | 函数 / 类 / 符号 |
|---|---|---|
| Python 入口 | `torch/distributed/distributed_c10d.py` | `init_process_group`、`_new_process_group_helper`、`all_reduce`、`all_reduce_coalesced`、`_coalescing_manager`、`_CoalescingManager`、`new_group`、`barrier` |
| 默认超时 | `torch/distributed/constants.py` | `default_pg_timeout`、`default_pg_nccl_timeout` |
| rendezvous | `torch/distributed/rendezvous.py` | `rendezvous`、`_create_c10d_store` |
| ProcessGroup 外壳 | `torch/csrc/distributed/c10d/ProcessGroup.hpp` / `.cpp` | `ProcessGroup::allreduce`（dispatcher）、`BackendType`、`WorkRegistry`、`register_work`、`wait_tensor` |
| 算子注册 | `torch/csrc/distributed/c10d/Ops.cpp` | `c10d::allreduce_`、`IMPL_ALLREDUCE` |
| Backend 接口 | `torch/csrc/distributed/c10d/Backend.hpp` | `Backend::allreduce`、`supportsCoalescing`、`startCoalescing`、`endCoalescing`、`Options::timeout`、`kBackendDefaultTimeout` |
| Work 接口 | `torch/csrc/distributed/c10d/Work.hpp` / `.cpp` | `Work::wait`、`synchronize`、`isCompleted`、`blockCurrentStream`、`getFuture`、`kNoTimeout` |
| NCCL 后端 | `torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp` / `.cpp` | `ProcessGroupNCCL`、`WorkNCCL`、`Options`、`Watchdog`、`HeartbeatMonitor`、`DesyncDebugger`、`TensorShelf`、`ErrorHandlingMode`、`collective`、`collectiveCoalesced`、`pointToPoint`、`initNCCLComm`、`getNCCLComm`、`broadcastUniqueNCCLID`、`allgatherUniqueNCCLIDs`、`syncStream`、`workEnqueue`、`startCoalescing`、`endCoalescing`、`useNonblocking`、`abortComms`、`eagerConnectSingleDevice`、`WorkNCCL::wait`、`synchronize`、`synchronizeStream`、`isCompleted`、`checkTimeout`、`handleException`、`Watchdog::runLoop`、`HeartbeatMonitor::runLoop`、`terminateProcess`、`kWatchdogThreadSleepMillis`、`kSynchronizeBusyWaitMillis`、`kProcessGroupNCCLDefaultTimeout`、`TORCH_NCCL_*` 声明 |
| NCCL 包装 | `torch/csrc/distributed/c10d/NCCLUtils.hpp` / `.cpp` | `NCCLComm::create`、`create_scalable`、`split`、`waitReady`、`abort`、`checkForNcclError`、`getAsyncError`、`C10D_NCCL_CHECK_TIMEOUT`、`C10D_NCCL_CHECK_NONBLOCKING`、`nccl_nonblocking_timeout` |
| Store | `torch/csrc/distributed/c10d/TCPStore.hpp` / `.cpp` | `TCPStore`、`TCPStoreOptions`（`isServer`、`useLibUV`、`waitWorkers`） |
| 函数式集合通信 | `torch/distributed/_functional_collectives.py`、`torch/csrc/distributed/c10d/Functional.cpp` | `all_reduce`、`wait_tensor`、`AsyncCollectiveTensor`、`_maybe_wrap_tensor`、`allow_inflight_collective_as_graph_input_ctx`、`c10d::all_reduce_` |
| 编译重排 | `torch/_inductor/config.py` | `reorder_for_compute_comm_overlap`、`reorder_for_compute_comm_overlap_passes` |
| Caching Allocator | `c10/cuda/CUDACachingAllocator.cpp` | `recordStream`、`release_cached_blocks`、`synchronize_and_free_events`、`expandable_segments` |
| 对称内存 | `torch/csrc/distributed/c10d/symm_mem/` | `SymmetricMemory.hpp`（`get_buffer_ptrs`、`barrier`、`put_signal`、`wait_signal`、`rendezvous`、`set_backend`）、`CUDASymmetricMemory.cu`、`CUDASymmetricMemoryOps.cu`（`one_shot_all_reduce`、`two_shot_all_reduce_`、`multimem_all_reduce_`、`multimem_one_shot_all_reduce`）、`NCCLSymmetricMemory.cu`、`nccl_dev_cap.hpp`（`NCCL_HAS_SYMMEM_SUPPORT`） |
| 对称内存 Python | `torch/distributed/_symmetric_memory/__init__.py` | `empty`、`rendezvous`、`set_backend`、`get_backend`、`put_signal`、`wait_signal` |
| 其他后端 | `torch/csrc/distributed/c10d/ProcessGroupGloo.hpp`、`ProcessGroupUCC.hpp` | `ProcessGroupGloo::AsyncWork`、`Options::threads`；`ProcessGroupUCC::WorkUCC`、`cuda_ee`、`stream` |
| NCCL 侧旋钮 | `nccl/src/graph/tuning.cc`、`src/init.cc`、`src/device/common.h` | `NCCL_NTHREADS`、`NCCL_MAX_CTAS` / `NCCL_MIN_CTAS`、`ncclDevKernel_*` |
| vLLM 对照（v0.23.0） | `vllm/distributed/device_communicators/pynccl_wrapper.py`、`pynccl.py` | `ctypes.CDLL`、`VLLM_NCCL_SO_PATH`、`find_nccl_library`、`PyNcclCommunicator.all_reduce(in_tensor, out_tensor=None, op, stream=None)` |

Table: 本篇涉及的源码与工具位置

### 4. comm-probe 本篇增量：`overlap_bench.py`

**做什么。** 用 `torchrun` 在 n 张卡上跑：单独 GEMM、单独 all_reduce、两者在两条 stream 上重叠，报告三者的 GPU 时间与重叠率；然后逐个开启"重叠杀手"（`.item()`、显存压力触发 `cudaFree`、`wait()` 放早、`torch.cuda.synchronize()`）重跑，展示重叠率如何掉到零；每种模式各录一份 `torch.profiler` trace 供对照。

**输入。** `--size-mb`（all_reduce 消息大小，默认 25，对应 DDP bucket）、`--gemm`（方阵边长，默认 8192）、`--iters`、`--killer {none,item,frag,early_wait,sync}`、`--trace-dir`。

**输出。** 每个 rank 一行：`gemm_ms`、`ar_ms`、`both_ms`、`overlap = (gemm_ms + ar_ms - both_ms) / min(gemm_ms, ar_ms)`（1.0 为完全重叠，0 为串行），以及 trace 文件路径。

关键实现：

```python title="comm-probe/overlap_bench.py 关键实现"
# comm-probe/overlap_bench.py（节选，约 110 行；完整脚本另附）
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
        # cudaMemcpy 到 pageable 内存：当前 stream 同步 + CPU 阻塞，GEMM 无法提前入队。
        # 注意这里读的是 buf 以外的东西——读 buf 本身在 wait() 前是数据竞争。
        _ = torch.ones(1, device=buf.device).item()
    elif k == "early_wait":
        work.wait()                   # 当前 stream 立刻等 NCCL：GEMM 排到通信之后，GPU 上串行
    elif k == "sync":
        torch.cuda.synchronize()      # device 级同步，两条 stream 都被等
    elif k == "frag":
        # 制造显存压力：在很小的配额下反复申请不同大小的块，逼 allocator 走
        # release_cached_blocks → cudaFree（隐式设备同步）。配额在 main 里设置。
        junk = [torch.empty(int(2**20 * (1 + (i * 7) % 13)), device=buf.device, dtype=torch.uint8)
                for i in range(48)]
        del junk[::2]
        big = torch.empty(2**20 * 200, device=buf.device, dtype=torch.uint8)   # 迫使释放缓存块
        del big, junk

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
    dist.init_process_group("nccl", device_id=dev)      # device_id → eager 建 communicator，避免首个 all_reduce 计入
    if args.killer == "frag":
        torch.cuda.set_per_process_memory_fraction(0.12)   # 缩小配额，让 frag 模式必然触发 cudaFree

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
- 切到 `item`：CPU 行上出现 `cudaMemcpyAsync` 后跟 `cudaStreamSynchronize`（或直接 `cudaMemcpy`），GPU 行上 NCCL kernel 独自跑完、出现一段空洞、GEMM 才开始。空洞的长度就是 CPU 被阻塞的时间。
- 切到 `frag`：CPU 行上出现 `cudaFree`，其前后所有 GPU 行同时静止。`overlap` 掉到 0 附近且 `both_ms` 波动大——`cudaFree` 何时发生取决于 allocator 状态，这正是它难以从日志上定位的原因。
- 切到 `sync`：`cudaDeviceSynchronize` 出现在两个 kernel 之间，效果与 `item` 类似，但它连 NCCL stream 一起等。

**与理论对照。** 把 `ar_ms` 与[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html#4-comm-probe-本篇增量cost_modelpy)的 `cost_model.py` 给出的 ring 预测比：8 卡 NVSwitch 上 25 MB 的 all_reduce 理论带宽项约 97 µs（450 GB/s 单向），走 NCCL ring（PyNccl）路径时公开实测约 0.13～0.2 ms，即理论项的 1.3～1.6 倍；开 NCCL 对称内存的多播归约还能更低（小消息端则更接近 α 主导）；`gemm_ms` 与 $$2 \cdot 8192^3 / (990 \times 10^{12})\ \text{s} \approx 1.1\ \text{ms}$$ 比。若 `none` 模式下 `both_ms` 明显大于 `max(gemm_ms, ar_ms)` 而 trace 上确实重叠，差额就是 SM 竞争的代价，可以用 `TORCH_NCCL_HIGH_PRIORITY=1` 或调 `NCCL_MAX_CTAS` 观察变化。

到这里，comm-probe 有了检查框架层的工具：`cost_model.py` 说通信该多快、`topo_map.py` 说链路能多快、`nccl_log_reader.py` 说 NCCL 选了什么、`overlap_bench.py` 说框架有没有把通信藏起来。[《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)把这些工具和 nccl-tests 一起用到完整的测量与排障流程上：带宽曲线怎么读、哪个环境变量动哪一层、一个 64 卡任务在第 3000 步 hang 住时怎么在一小时内找到掉队的 rank。

> **一个 64 卡训练任务在第 3000 步 hang 住，所有 rank 的日志都停在 all_reduce。是谁的问题、是哪一次 all_reduce、为什么会等到 timeout 才暴露？**

## 十一、自测

1. `dist.all_reduce(t)`（同步模式）为什么 CPU 也不阻塞？正确性靠什么保证？

   <details markdown="1"><summary>答案</summary>

   同步模式把 NCCL kernel 直接排在**当前** stream 上、不返回 Work；CPU 立刻返回，后续在同一 stream 上的 kernel 自然排在它之后——靠 stream 顺序保证正确，没有任何 CPU 等待。

   </details>

2. `TCPStore` 在通信里承担什么？数据走它吗？

   <details markdown="1"><summary>答案</summary>

   只做控制面：rendezvous（大家找到彼此）、`ncclUniqueId` 分发（rank 0 set、其他 get）、Flight Recorder dump 与错误信号；数据全部走 NCCL 的 stream / 网络，Store 一个字节都不传。

   </details>

3. ProcessGroupNCCL 什么时候创建 NCCL communicator？`TORCH_NCCL_RANKS_PER_ROOT` 管什么？

   <details markdown="1"><summary>答案</summary>

   懒创建：构造函数不建，第一次在某个 deviceKey 上做集合通信时 `initNCCLComm`（所以第一次通信慢且可能在那里超时）；rank 数超过 `RANKS_PER_ROOT` 时用多个 root 分发 uniqueId，避免大规模初始化时 rank 0 成为瓶颈。

   </details>

4. 把几十个几 KB 的梯度各做一次 all_reduce，与用 `_coalescing_manager` 合成一次，时间差在哪？

   <details markdown="1"><summary>答案</summary>

   每次调用付一次 $$\alpha$$（launch、握手、步数）；合并后 `ncclGroupStart/End` 把它们变成一个 Work、一次 kernel、一个 event——把 $$\alpha$$ 主导变成 $$\beta$$ 主导。DDP 的梯度桶（25 MiB）就是这个思路的预设版本。

   </details>

5. profiler 里 NCCL kernel 与计算 kernel 在同一行、没有重叠——列出三个最可能的原因。

   <details markdown="1"><summary>答案</summary>

   用了同步模式（kernel 排在当前 stream）或 `async_op` 没开；两者之间有隐式同步（`.item()`、`cudaStreamSynchronize`、非 Async 的 `cudaMemcpy`、显存紧张导致的 `cudaFree`）；`wait()` 紧跟在 all_reduce 后面（放早了，让计算 stream 立刻等通信）。

   </details>

[^q0]: 不一定。`ProcessGroupNCCL::collective` 让内部的 NCCL stream 等待当前计算 stream 的 event，把 `ncclAllReduce` 的 kernel 排进 NCCL stream，记录 end event，返回 `WorkNCCL`——CPU 只是把工作入队；kernel 何时真的跑取决于计算 stream 上此前的工作何时完成以及 SM 是否有余量。详见[第三章](#三processgroupnccl-的对象模型)、[第四章](#四stream-语义一次-all_reduce-的-streamevent-之舞)。
[^q1]: 也不一定。`wait()` = 让**当前 stream** `cudaStreamWaitEvent` 那个 end event——它在 GPU 侧建立顺序：当前 stream 后续的 kernel 会等通信完成；CPU 不阻塞、立刻返回。只有 `TORCH_NCCL_BLOCKING_WAIT`、显式 timeout、`barrier` 或用户自己的 `synchronize` 才阻塞 CPU。详见[第四章](#四stream-语义一次-all_reduce-的-streamevent-之舞)、[第六章](#六async_optrue-与计算通信重叠)。
[^q2]: 在 `wait()` 之前在当前 stream 上读或写 `t` 是数据竞争——那些 kernel 与 NCCL kernel 在两条 stream 上并行，结果未定义；`wait()` 之后再碰是安全的。`del t` 反而安全：`WorkNCCL` 默认把 tensor stash 到 `TensorShelf`、`wait()` 后 unstash，不 wait 则 watchdog 转移 shelf，显存不会在 kernel 跑完前被释放。这套 stream + event 编排正是重叠的来源，也是它失效的来源：同 stream、`.item()`、`synchronize`、`cudaFree`、`wait()` 放太早都会把重叠杀掉。详见[第五章](#五输入-tensor-的生命周期与-caching-allocator)、[第六章](#六async_optrue-与计算通信重叠)。
