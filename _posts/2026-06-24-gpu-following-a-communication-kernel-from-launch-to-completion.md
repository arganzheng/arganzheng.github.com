---
layout: post
series: communication-and-interconnect
title: "通信与互联（00·三）：GPU——一个通信 kernel 从发起到完成"
subtitle: "The GPU: Following a Communication Kernel from Launch to Completion"
tags: [CUDA, GPU, Memory, Concurrency, AI-Infra]
catalog: true
date: 2026-06-24
updated: 2026-12-29
---

[《机器：一台 GPU 服务器里的部件怎样协作》](/gpu-server-how-the-parts-work-together.html)讲了 GPU 作为一个 PCIe 设备的样子：BAR、DMA、copy engine。[《操作系统：一个 rank 从启动到退出》](/os-following-a-rank-from-launch-to-exit.html)讲了 rank 进程这一层：虚拟内存、钉住的内存、跨进程传 fd、CPU 上的内存序。本系列后面的正文还默认读者熟悉 GPU 内部的一层：NCCL 的一个 channel 为什么对应一个 block，「多开一个 channel 就多占一个 SM」是什么意思，通信 kernel 为什么能和 [GEMM](# "tip: General Matrix Multiply，矩阵乘法 kernel，训练里最主要的计算") 抢资源，`cudaIpcOpenMemHandle` 打开的是什么，NCCL 的 LL 协议为什么不需要 fence。本文把这一层讲清楚。

> **CPU 调用 `ncclAllReduce` 返回的时候，数据传完了吗？两个 stream 之间怎样保证先后？[^q0] kernel 的 block 落在哪里，为什么通信 kernel 和计算 kernel 会互相拖慢？[^q1] kernel 里的一个指针可以指向哪些内存，搬数据的是 SM 还是 copy engine？[^q2] 一张卡上的 kernel，怎样直接读写另一张卡、另一个进程的显存？[^q3] 两张卡之间靠写一个 flag 交接，为什么有时要 fence、有时不要？[^q4]**

一次 TCP 发送在主机和网络里经过什么，在[《网络：一条 TCP 消息从发出到收到》](/network-following-a-tcp-message-from-send-to-recv.html)。文中的命令在任何一台装了 NVIDIA 驱动的机器上都能执行；不展示命令输出，只说明字段的含义。硬件数字以 A100 和 H100 的 SXM 版本为例，CUDA 接口以 [CUDA 12.9 的编程指南](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-c-programming-guide/index.html)为准，NCCL 源码以 [v2.32.3-1](https://github.com/NVIDIA/nccl/tree/v2.32.3-1) 为准，PyTorch 源码以 [v2.16.0](https://github.com/pytorch/pytorch/tree/v2.16.0) 为准。

## 一、总览

本文跟着一个通信 kernel 走一遍，按它经过的顺序讲 GPU。CPU 把它排进一条 stream，调用立刻返回，stream 和 event 决定它什么时候开始跑（第二章）；轮到它时，它的 block 被放到一个个 SM 上执行，和同一张卡上的计算 kernel 分 SM（第三章）；跑起来以后它读写各级存储，指针背后可能是显存、主机内存或别的卡（第四章）；通信 kernel 的特别之处在于要直接读写另一张卡、另一个进程的显存，这要先把对方的显存映射进来（第五章）；两边的 kernel 靠写 flag 交接数据，写的顺序和可见性由 GPU 的内存模型保证（第六章）；最后，它完成、卡住或出错时，从外面怎样看（第七章）。第四到六章是一组，都在讲内存：本卡的各级存储、别的卡的显存，以及两边写同一块内存时的顺序与可见性。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一个通信 kernel 从 CPU 发起，到在 SM 上执行、读写显存、访问别的卡、和对端交接，再到完成或卡住
flowchart TB
  A["<b>发起（第二章）</b><br/>• CPU 与 GPU 异步执行<br/>• stream 与硬件队列<br/>• event 与同步、启动开销与 CUDA Graph"]
  B["<b>执行（第三章）</b><br/>• 编程模型：grid、block、线程<br/>• 硬件：SM 与 warp<br/>• 映射：block 落到 SM、线程落到 warp<br/>• 通信 kernel 和计算 kernel 分 SM<br/>• 一张卡给几个进程用"]
  subgraph MEM["内存：本卡、别的卡与对端交接（第四到六章）"]
    direction TB
    C["<b>读写内存（第四章）</b><br/>• 寄存器、shared memory、L2、HBM<br/>• 统一地址空间里的几种指针<br/>• 分配与缓存分配器<br/>• copy engine 与 SM 搬数据"]
    D["<b>访问别的卡（第五章）</b><br/>• peer access<br/>• 跨进程：IPC 句柄与 cuMem<br/>• 多播与对称内存"]
    E["<b>和对端交接（第六章）</b><br/>• 自旋等 flag<br/>• 作用域与 fence<br/>• 原子写的粒度：LL 与 LL128<br/>• 跨 NVLink、PCIe、网卡的可见性"]
    C -->|"数据在别的卡、别的进程"| D
    D -->|"直接写对方的显存，还要告诉对方写完了"| E
  end
  F["<b>完成、卡住或出错（第七章）</b><br/>• nvidia-smi 的字段<br/>• Xid 错误<br/>• 卡住的 kernel 怎样看"]
  A -->|"轮到它了，block 要放到 SM 上"| B
  B -->|"线程跑起来，读写各级存储"| C
  E -->|"等不到 flag 就一直转"| F
  classDef go fill:#e3f2fd,stroke:#1565c0;
  classDef run fill:#fff8e1,stroke:#f9a825;
  classDef end2 fill:#e8f5e9,stroke:#2e7d32;
  class A,B go;
  class C,D,E run;
  class F end2;
```

**说明**：

- **发起**：kernel 调用只是把一项工作放进 stream 的队列，CPU 马上返回；同一条 stream 里按顺序执行，不同 stream 之间要靠 event 排先后（[第二章](#二发起cpu-把工作排进-stream)）。
- **执行**：kernel 的一个 block 整个放在一个 SM（Streaming Multiprocessor，流式多处理器）上跑到结束，中途不被换下；SM 被谁占着，谁就先跑（[第三章](#三执行block-落到-sm-上)）。
- **读写内存**：kernel 里的指针在一个统一的虚拟地址空间里，可能指向本卡显存、主机内存或别的卡；搬数据可以用 kernel 自己的线程，也可以用 copy engine（[第四章](#四读写内存kernel-的指针指向哪里)）。
- **访问别的卡**：要先把对方的显存映射进本进程、本卡的地址空间：同进程用 peer access，跨进程用 IPC 句柄或 cuMem 导出的 fd（[第五章](#五访问别的卡把对方的显存映射进来)）。
- **和对端交接**：一边写数据和 flag，另一边自旋读 flag；读写的顺序要靠作用域对的 fence 或者原子的写来保证（[第六章](#六和对端交接flag-与-gpu-的内存模型)）。
- **完成、卡住或出错**：kernel 卡住时 GPU 使用率显示 100%，出错时驱动在内核日志里记一条 Xid（[第七章](#七完成卡住或出错从外面看-gpu)）。

| 章 | 一个 kernel 经过的阶段 | 内容 |
|---|---|---|
| 二 | 发起 | 异步执行<br/>stream 与硬件队列<br/>event 与同步<br/>启动开销与 CUDA Graph |
| 三 | 执行 | 编程模型：grid、block 与线程<br/>硬件：SM 与 warp<br/>映射与驻留、和 CPU 对照<br/>通信 kernel 与计算 kernel 分 SM<br/>一张卡给几个进程用<br/>计算能力 |
| 四 | 读写内存 | 存储层次<br/>统一地址空间<br/>分配与缓存分配器<br/>copy engine 与 SM |
| 五 | 访问别的卡 | peer access<br/>IPC 句柄<br/>cuMem<br/>多播与对称内存 |
| 六 | 和对端交接 | 自旋等 flag<br/>作用域与 fence<br/>原子写的粒度<br/>跨链路的可见性 |
| 七 | 完成、卡住或出错 | nvidia-smi<br/>Xid<br/>卡住的 kernel |
| 八 | 本文小结 | — |
| 九 | 自测 | 10 道题 |

Table: 本文的章节安排

```mermaid
%% 图：一次 async_op=True 的 all_reduce 在 GPU 上的一生：入队、等计算、block 上 SM、读本卡写对端、flag 交接、完成后让计算 stream 接着跑；括号里是本文的章
sequenceDiagram
  participant C as CPU 线程
  participant S1 as 计算 stream
  participant S2 as NCCL stream
  participant G as SM
  participant P as 对端 GPU
  C->>S1: ① 已经排进去的 backward kernel（第二章）
  C->>S2: ② 记 event、让 NCCL stream 等计算 stream（第二章）
  C->>S2: ③ ncclAllReduce：把通信 kernel 排进 NCCL stream，立刻返回（第二章）
  S1->>G: backward kernel 占着 SM
  S2->>G: ④ 前面的都完成后，通信 kernel 的 nChannels 个 block 放上空出来的 SM（第三章）
  G->>G: ⑤ 读本卡 HBM 里的输入，channel 结构拷进 shared memory（第四章）
  G->>P: ⑥ 经 NVLink 直接写进对端事先映射好的 buffer（第五章）
  G->>P: ⑦ 写 flag；对端的 kernel 自旋读到 flag，接着处理（第六章）
  P-->>G: 对端也把它那份写过来，本卡的 kernel 读到对端的 flag
  G->>S2: ⑧ 所有 block 结束，kernel 完成，后面记的 event 完成（第二章）
  S2-->>S1: ⑨ 计算 stream 等的 event 完成，optimizer kernel 开跑（第二章）
  C->>S2: ⑩ watchdog 线程定期查询这个 event；一直不完成就是卡住（第七章）
```

## 二、发起：CPU 把工作排进 stream

### 1. CPU 与 GPU 异步执行

**kernel** 是在 GPU 上执行的函数。CUDA 编程指南的界定是：用 `__global__` 声明，返回类型必须是 `void`，从 CPU 用 `<<<…>>>` 启动，启动一次就有成千上万个 GPU 线程各执行一遍（第三章第 1 节）。只在 GPU 代码内部调用的普通函数用 `__device__` 声明，不算 kernel。PyTorch 的一个算子、NCCL 的一次 `ncclAllReduce`，在底层都是启动一个或几个 kernel。

CPU 上启动一个 kernel（`kernel<<<grid, block, 0, stream>>>(…)`），并不等它在 GPU 上跑完：调用只是把「执行这个 kernel、用这些参数」作为一条命令写进这条 stream 的命令队列（下一节），再写一下 GPU 上的 doorbell 寄存器通知它（[《机器》第四章](/gpu-server-how-the-parts-work-together.html#4-mmio-与门铃给设备下命令)），CPU 这边几微秒就返回了。GPU 的前端按顺序从队列里取出命令，按自己的节奏执行：

![CPU、命令队列与 GPU：CPU 每发一个 kernel 就把一条命令写进 stream 的命令队列、敲一下 doorbell，几微秒就返回；GPU 前端按顺序取走命令执行；CPU 在同步点等 GPU 做完](/img/in-post/gpu-basics-async-timeline.svg)

**说明**：

- **CPU 跑在前面**：CPU 发完三个 kernel 时，GPU 可能才开始跑第一个。Python 里 `dist.all_reduce(t)` 返回，只说明通信已经排进队列，不说明数据已经传完。
- **同步点**：CPU 要用 GPU 算出来的值时，才不得不停下来等，比如 `tensor.item()`、`tensor.cpu()`、打印一个 GPU tensor。这些调用里有一次设备到主机的拷贝，拷贝要等前面排着的 kernel 都做完。
- **错误也是异步的**：kernel 里的非法地址访问，往往要到后面某个同步点才报出来，报错的位置不是出错的位置。排查时设 `CUDA_LAUNCH_BLOCKING=1`，让每次启动都等 kernel 做完再返回，错误就落在真正的那一行上（代价是全部串行，只用于排查）。
- **在本系列里**：代价模型里的 α 有一部分就是 kernel 启动和调度的固定开销（[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)）；PyTorch 的 `async_op` 和 watchdog 都建立在「调用返回不等于完成」上（[《PyTorch 通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)）。

### 2. stream：设备上的一条队列

上一节说的命令队列属于一条 **stream**。CUDA 文档对 stream 的定义是「一串按发出顺序执行的命令」：一条 stream 里的工作（kernel、拷贝、event）严格按入队顺序执行，前一项做完后一项才开始；不同 stream 之间没有先后约束，GPU 有空闲资源时可以同时执行。为什么叫 stream 而不叫 queue，官方没有解释；从使用者看，它就是一条先进先出的命令队列。

![两条 stream：计算 stream 上排着 forward、backward、optimizer，NCCL stream 上排着 all_reduce；同一条 stream 内依次执行，两条 stream 之间可以重叠](/img/in-post/gpu-basics-streams.svg)

**说明**：

- **同一条 stream 内保序**：所以只用一条 stream 的程序不用操心先后，kernel B 一定看到 kernel A 写完的结果。
- **不同 stream 可以重叠**：用 `async_op=True` 发出集合通信时（DDP、FSDP 都这样），PyTorch 把它放在单独的 NCCL stream 上，就是为了让通信和计算 stream 上的 backward 同时跑；默认的 `async_op=False` 直接排在当前 stream 上，和前后的计算依次执行。能不能真的同时跑，还要看 SM 够不够（第三章第 4 节）。
- **默认 stream**：不指定 stream 时用的是默认 stream。传统的默认 stream 会和同一设备上其他普通 stream 互相等待，用它就失去了并行；PyTorch 的「当前 stream」默认就是这条默认 stream，计算都排在它上面。
- **优先级**：stream 可以带优先级。它只影响「两条 stream 都有 block 在排队时，先放谁的上 SM」，不会把已经在跑的 block 赶下来（第三章第 3 节）。
- **copy 也排在 stream 里**：`cudaMemcpyAsync` 和 kernel 一样入队，由 copy engine 执行（第四章第 4 节），所以拷贝和计算也能重叠。

stream 是软件里的概念，个数不限；GPU 上真正接收命令的是有限的几条硬件队列。两者的关系：

![stream 与硬件队列：进程里的 stream 个数不限，驱动把它们分到有限的几条硬件队列上（CUDA_DEVICE_MAX_CONNECTIONS，默认 8）；GPU 前端从硬件队列取命令，调度硬件把 block 分给 SM；几条 stream 共用一条硬件队列时会出现假依赖](/img/in-post/gpu-basics-stream-queues.svg)

**说明**：

- **谁创建、存在哪里**：`cudaStreamCreate` 建一条 stream，拿到的 `cudaStream_t` 是一个句柄，指向驱动在主机内存里维护的 stream 对象。建 stream 不占 GPU 资源。PyTorch 每张卡、每个优先级有一个 32 条 stream 的池，第一次取时一次建好，之后轮流分出去（[`c10/cuda/CUDAStream.cpp`](https://github.com/pytorch/pytorch/blob/v2.16.0/c10/cuda/CUDAStream.cpp)）；`ProcessGroupNCCL` 的 NCCL stream 就是从这个池里取的。
- **硬件队列**：每条硬件队列是内存里的一个命令环，加 GPU 上的一个 doorbell 寄存器。条数由环境变量 `CUDA_DEVICE_MAX_CONNECTIONS` 决定，默认 8，最多 32。驱动把每条 stream 分到其中一条上；stream 比硬件队列多时，几条 stream 共用一条。具体怎样分，NVIDIA 没有公开。
- **前端与调度硬件**：GPU 前端从各条硬件队列取命令；取到的是 kernel 启动，就交给调度硬件（NVIDIA 叫它 Compute Work Distributor），由它把 block 分给 SM（第三章第 3 节）。
- **假依赖**：同一条硬件队列里的命令按顺序取。上图里 stream 3 的「等 event E」卡住时，排在它后面的 stream 4 的 kernel 也取不出来，虽然 stream 4 和 E 毫无关系。stream 一多，就可能出现这种 stream 语义里不存在的等待。
- **反过来利用**：[Megatron-LM](# "tip: NVIDIA 开源的大模型训练框架，张量并行、流水线并行的常用实现") 做张量并行的通信与计算重叠时，要求设 `CUDA_DEVICE_MAX_CONNECTIONS=1`：只有一条硬件队列，所有 stream 的 kernel 按 CPU 发出的顺序上 GPU，先发的通信 kernel 就先拿到 SM，不会被后发的 GEMM 抢在前面（第三章第 4 节）。

### 3. event：stream 之间、CPU 与 GPU 之间的同步

**event** 是插在 stream 里的一个标记：`cudaEventRecord(e, s)` 把它排进 stream `s`，排在它前面的工作都做完时，event 就算完成。别的 stream 和 CPU 都可以等它：

![event 的三种用法：计算 stream 记 event，NCCL stream 等它再开始；NCCL stream 记 event，计算 stream 等它再用结果；CPU 查询或等待 event](/img/in-post/gpu-basics-event-wait.svg)

**说明**：

- **stream 等 event**：`cudaStreamWaitEvent(s2, e)` 让 stream `s2` 后面排的工作等 `e` 完成再开始。这一步也是入队，CPU 不等。PyTorch 每次 `async_op=True` 的集合通信前都这样做一次：在计算 stream 上记一个 event，让 NCCL stream 等它（`getOperationStream`，[`ProcessGroupNCCLUtils.cpp`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCLUtils.cpp)），保证 all_reduce 读到的是 backward 算完的梯度；调用 `work.wait()` 时反过来，让计算 stream 等 NCCL stream 上的 event。
- **CPU 等 event**：`cudaEventSynchronize` 阻塞到 event 完成；`cudaEventQuery` 只问一声、马上返回。PyTorch 的 watchdog 线程就是定期 `cudaEventQuery` 每个集合通信的结束 event，超过时限还没完成就判定超时（[《PyTorch 通信栈》第八章](/pytorch-communication-stack-processgroupnccl-and-streams.html#八错误处理与超时watchdog-与-abort-hook)）。
- **整设备同步**：`cudaDeviceSynchronize` 等这张卡上所有 stream 的所有工作做完，代价最大。`cudaFree` 也隐含一次设备同步，这是 PyTorch 要用缓存分配器、不在训练中途频繁释放显存的原因之一（第四章第 3 节）。
- **计时**：两个 event 之间的时间差（`cudaEventElapsedTime`）是 GPU 上的执行时间，不含 CPU 那边的排队；nccl-tests 和 profiler 都这样计时。

```python title='PyTorch 里 stream 与 event 的写法'
comm = torch.cuda.Stream()
done = torch.cuda.Event()
comm.wait_stream(torch.cuda.current_stream())   # 通信 stream 等计算 stream 上已经排着的工作
with torch.cuda.stream(comm):
    dist.all_reduce(grad)                         # 排进通信 stream
    done.record()                                 # 在通信 stream 上记一个 event
torch.cuda.current_stream().wait_event(done)     # 计算 stream 等通信完成再往下
```

### 4. 启动开销与 CUDA Graph

每次启动 kernel，CPU 要准备参数、经驱动写进队列，GPU 要取出来、把 block 分配到 SM 上，加起来是几微秒。一个大 kernel 跑几毫秒，这点开销看不见；推理 decode 阶段一步有几百个小 kernel，每个只跑几微秒，启动开销就成了大头。**CUDA Graph** 把一串 kernel 事先录下来，之后一次提交整串：

![逐个启动与 CUDA Graph：逐个启动时每个 kernel 前都有一段 CPU 启动开销，GPU 在中间空等；录成 graph 后一次提交，GPU 上的 kernel 紧挨着执行](/img/in-post/gpu-basics-graph-capture.svg)

**说明**：

- **捕获**：在一条 stream 上 `cudaStreamBeginCapture`，之后往这条 stream 上排的 kernel、拷贝、event 都不执行，而是记成图里的节点；`cudaStreamEndCapture` 得到一张图，实例化后可以反复 `cudaGraphLaunch`。PyTorch 里是 `torch.cuda.graph`。
- **地址是录死的**：图里记的是每个 kernel 的参数，包括指针。回放时用的是同一批 buffer，所以输入要先拷进录图时用的那块内存，NCCL 的通信 buffer 也必须在录图前分配好。
- **录图期间不能做的事**：会让 CPU 等 GPU 的调用（`cudaStreamSynchronize`、`cudaEventQuery`、同步的 `cudaMemcpy`）、`cudaMalloc` 这类会改设备状态的调用，在捕获期间是非法的。[vLLM](# "tip: 开源的大模型推理引擎") 录图时对通信的处理在[《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html#六录进-cuda-graph对端地址怎样填进去)。
- **NCCL 可以被录进图**：`ncclAllReduce` 在捕获中的 stream 上调用时，通信 kernel 也成为图里的一个节点；但它的 proxy 线程推进网卡的那部分在 CPU 上，NCCL 要另外处理。

## 三、执行：block 落到 SM 上

kernel 怎样跑起来，要分两条线看：写代码时用的编程模型（grid、block、线程），和 GPU 上真实存在的硬件（SM、warp）。第 1 节讲前者，第 2 节讲后者，第 3 节讲前者怎样落到后者上，并和 CPU 对照。

### 1. 编程模型：grid、block 与线程

一次 kernel 启动会产生很多个线程，每个线程执行同一段 kernel 代码，处理各自的数据。线程分两级组织：若干线程组成一个 **block**（也叫 CTA，Cooperative Thread Array），若干 block 组成一个 **grid**。代码里用 `blockIdx` 和 `threadIdx` 区分自己是谁：

![grid、block 与线程：一次 NCCL kernel 启动的 grid 有 nChannels 个 block，每个 block 有几百个线程；blockIdx 选 channel，threadIdx 分工](/img/in-post/gpu-basics-grid-blocks.svg)

**说明**：

- **NCCL 的 grid**：NCCL 启动一个集合通信 kernel 时，grid 就是 channel 数个 block，每个 block 负责一个 channel，用 `blockIdx.x` 找到自己的 channel；block 的线程数由协议决定，最多 640 个（`dim3 grid = {nChannels, 1, 1}`、`NCCL_MAX_NTHREADS`，[`src/enqueue/enqueue.cc`](https://github.com/NVIDIA/nccl/blob/v2.32.3-1/src/enqueue/enqueue.cc)、[`src/include/device.h`](https://github.com/NVIDIA/nccl/blob/v2.32.3-1/src/include/device.h)）。所以「多开一个 channel」在 GPU 上就是「多一个 block」。
- **block 内能协作，block 之间不能直接协作**：同一个 block 的线程共享一块 shared memory（第四章第 1 节），能用 `__syncthreads()` 互相等；不同 block 之间没有这样的手段，只能经全局内存里的计数器和 flag 协调（第六章）。
- **block 大小有上限**：一个 block 最多 1024 个线程。
- **`<<<…>>>` 的四个参数**：`<<<grid 大小, block 大小, 动态 shared memory 字节数, stream>>>`。前两个可以是一到三维（`dim3`）；第三个是每个 block 在启动时额外申请的 shared memory，0 表示只用代码里静态声明的那些；第四个是排进哪条 stream（第二章第 2 节）。后两个可以省略，省略时是 0 和默认 stream。
- **SPMD 与 SIMT**：从写代码的人看，每个线程跑同一个程序、处理不同的数据，这叫 SPMD（Single Program, Multiple Data），和多机训练里每个 rank 跑同一份脚本是一个意思。硬件执行时则以 32 个线程为一组，同一时刻执行同一条指令，NVIDIA 把这种执行方式叫 SIMT（Single Instruction, Multiple Threads，第 2 节）。
- **和 CPU 多线程对比**：CPU 上处理 n 个元素，一般开和核数差不多的线程，每个线程循环处理一大段；GPU 上习惯一个元素一个线程，一次启动几百万个线程也正常。GPU 线程的创建和切换都由硬件完成，不经过操作系统，所以开得起这么多。

```cpp title='一个最小的 kernel：每个线程处理一个元素'
__global__ void add(float* y, const float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;   // 本线程负责第 i 个元素
  if (i < n) y[i] += x[i];
}
// 启动：(n + 255) / 256 个 block，每个 block 256 个线程，
// 不额外申请 shared memory（0），排进 stream s
add<<<(n + 255) / 256, 256, 0, s>>>(y, x, n);
```

### 2. 硬件：SM 与 warp

GPU 由几十到上百个 **SM**（Streaming Multiprocessor，流式多处理器）组成，A100 有 108 个，H100 SXM 有 132 个。一个 SM 是一套独立的执行单元：自己的寄存器堆、shared memory、warp 调度器和一组运算单元。SM 不是一个线程一个线程地执行，而是以 32 个线程为一组：一组叫一个 **warp**，同一个 warp 的 32 个线程在同一时刻执行同一条指令，各自处理自己的数据。一个 512 线程的 block 就是 16 个 warp：

![warp：一个 512 线程的 block 分成 16 个 warp；SM 的 4 个 warp 调度器每个周期从就绪的 warp 里挑一个发射指令；warp 内分支时两条路径依次执行，耗时相加](/img/in-post/gpu-basics-warp.svg)

**说明**：

- **调度单位是 warp**：H100 和 A100 的每个 SM 有 4 个 warp 调度器，每个周期各挑一个就绪的 warp 发射一条指令。一个 warp 在等内存时，调度器换别的 warp 执行，靠大量 warp 轮流把访存延迟藏起来。
- **branch divergence（分支发散）**：同一个 warp 里有的线程走 `if`、有的走 `else`，两条路径会依次执行，没走这条路的线程在旁边空等。怎么分都可能，不一定是一半：图里是 lane 0～9 走 `if`、10～31 走 `else`。只要不是整个 warp 都走同一边，耗时就是两条路径相加。
- **怎么规避**：branch divergence 只发生在一个 warp 内部，不同 warp 走不同分支没有代价。
  - **按 warp 分工**：让分支条件对整个 warp 取同一个值，比如按 warp 编号（`threadIdx.x / 32`）或 `blockIdx` 分支，而不是按 `threadIdx.x` 的奇偶。NCCL 的 send/recv kernel 就是这样分工的：一个 block 里的 warp 分成发送 warp 和接收 warp，以 warp 为单位划分，同一个 warp 走同一条路（[`src/device/sendrecv.h`](https://github.com/NVIDIA/nccl/blob/v2.32.3-1/src/device/sendrecv.h)）。
  - **先整理数据**：把要走同一分支的元素排到一起，让相邻的 32 个线程大多走同一边。
  - **短分支交给编译器**：分支很短时，编译器会把它改成两边都算、按条件挑结果，不跳转，也就没有依次执行的问题。
- **warp 内的协作**：`__shfl_sync` 让一个 warp 的线程直接交换寄存器里的值，不经过内存；`__syncwarp` 让一个 warp 的线程互相等。[DeepEP](# "tip: DeepSeek 开源的 MoE 专家并行通信库") 让一个 warp 负责往网卡发一条请求，NCCL 的 LL128 让一个 warp 的线程合起来写一个 128 字节的 line（第六章第 3 节），都是以 warp 为单位分工。
- **lane**：一个线程在自己 warp 里的编号（0～31）叫 lane id。
- **为什么按 32 个一组**：
  - **控制逻辑分摊**：取指、译码、调度由 32 个线程分摊，一条指令驱动 32 个运算单元。芯片面积省下来，用来多放运算单元。
  - **访存合并**：一个 warp 的 32 个线程访问相邻地址时（比如上面 `add` 里的 `x[i]`），硬件把它们合并成少数几次 128 字节的访问，HBM 的带宽才用得满。
  - **切换不花时间**：很多 warp 同时驻留在 SM 上，各自的寄存器一直留在寄存器堆里，换一个 warp 执行不用保存、恢复上下文，每个周期都能换。一个 warp 等内存的几百个周期里，调度器去执行别的 warp，访存延迟就藏起来了。
- **和 CPU 对比**：一个 warp 更像 CPU 上一个跑 32 宽 SIMD 指令的线程，warp 里的每个「线程」相当于 SIMD 的一条 lane。区别在写法：CPU 的 SIMD（AVX）要程序员按向量宽度写代码，SIMT 让人照着单个线程写，由硬件拼成 32 宽执行，分支也由硬件处理（代价是上面说的 branch divergence）。

### 3. 映射：block 落到 SM，线程落到 warp

![编程模型与硬件的对应：grid 里的 block 由调度硬件分到 SM 上，一个 block 整个落在一个 SM；block 里相邻 32 个线程组成一个 warp，每个线程是一条 lane](/img/in-post/gpu-basics-model-hw-map.svg)

**说明**：

- **调度硬件**：kernel 启动的命令被 GPU 前端取到后（第二章第 2 节），交给调度硬件，NVIDIA 叫它 Compute Work Distributor。它是芯片上的硬件，不是驱动里的软件：哪个 SM 有足够的空余资源，就把下一个 block 放上去；一个 block 结束、腾出资源，马上放下一个。程序员不能直接控制它，能影响它的只有 block 用多少资源（下面几条）和 stream 的优先级（第二章第 2 节）。
- **线程到 warp**：block 里的线程按 `threadIdx` 顺序，每 32 个组成一个 warp。block 大小不是 32 的倍数时，最后一个 warp 有空着的 lane，白占一份执行资源，所以 block 大小一般取 32 的倍数（256、512）。

一个 SM 上能同时放几个 block，看资源够不够：

![block 驻留在 SM 上：每个 SM 的寄存器、shared memory、线程数和 block 数四个上限决定能同时放几个 block；放不下的 block 排队，等前面的 block 结束腾出资源](/img/in-post/gpu-basics-sm-residency.svg)

**说明**：

- **一个 block 只在一个 SM 上**：block 被放上某个 SM 后，一直在那里跑到结束，不会迁移，也不会被同一进程的别的 kernel 换下来。
- **一个 SM 能放几个 block**：看四个上限哪个先到：寄存器（每个 SM 64K 个 32 位寄存器）、shared memory（H100 每个 SM 最多 228 KB，A100 最多 164 KB）、线程数（每个 SM 最多同时驻留 2048 个线程，即 64 个 warp）、block 数（每个 SM 最多 32 个）。比如 512 线程的 block，只看线程数一个 SM 能放 4 个；如果每个 block 要 100 KB shared memory，H100 上就只能放 2 个。一个 block 用的寄存器多、shared memory 大，一个 SM 就只放得下一个。这个比例叫**占用率**（occupancy）。
- **`__launch_bounds__`**：kernel 上的这个声明告诉编译器「每个 block 最多多少线程、每个 SM 至少放几个 block」，编译器据此控制每个线程用多少寄存器。vLLM custom all-reduce 的 kernel 写的是 `__launch_bounds__(512, 1)`：每个 block 512 线程，一个 SM 放一个就够（[《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html#三custom-all-reduce直接读对端显存)）。
- **放不下就排队**：grid 里的 block 比 SM 能同时容纳的多时，剩下的 block 等前面的结束再上。GEMM 这类计算 kernel 通常一次启动成千上万个 block，一波一波地填满所有 SM。

CPU 上的概念大多能在 GPU 上找到对应，差别在规模和由谁调度：

| CPU | GPU | 区别 |
|---|---|---|
| 进程里的线程（几个到几十个） | 一次启动的线程（几千到几百万） | GPU 线程由硬件创建、调度，不经过操作系统 |
| 线程池里的一批任务 | 一个 block | block 内的线程共享 shared memory，能互相等 |
| 一个 CPU 核 | 一个 SM | 一个 SM 同时驻留几十个 warp |
| 超线程：一个核上 2 个硬件线程 | 一个 SM 上最多 64 个 warp（2048 个线程） | 切换不用保存上下文，每个周期都能换 |
| SIMD 的一条 lane（AVX-512 一次 16 个 float） | warp 里的一个线程（一次 32 个） | SIMT 照单线程写，硬件拼成向量 |
| 操作系统调度器：软件，毫秒级时间片 | 调度硬件与 warp 调度器：硬件，每个周期 | block 上了 SM 就跑到结束，不会被同一进程的别的 kernel 换下 |
| 多级缓存，靠缓存命中藏延迟 | 寄存器、shared memory、L2，靠切换 warp 藏延迟 | 存储层次见第四章第 1 节 |

Table: CPU 与 GPU 执行模型的对照

### 4. 通信 kernel 和计算 kernel 分 SM

通信和计算放在两条 stream 上，是为了让它们同时跑。但「同时」的前提是有空的 SM：

![通信 kernel 与计算 kernel 分 SM：GEMM 的 block 一波一波填满所有 SM，通信 kernel 的 block 要等 SM 空出来才能上；上去以后它一直占着这几个 SM，GEMM 少了这些 SM，也变慢](/img/in-post/gpu-basics-sm-contention.svg)

**说明**：

- **等 SM**：计算 stream 上的 GEMM 已经占满所有 SM 时，NCCL stream 上的通信 kernel 只能等 GEMM 的某一波 block 结束、空出 SM，才能把自己的 block 放上去。stream 优先级只能让它在空出的 SM 上先于 GEMM 的下一波，不能抢占正在跑的 block。
- **占着不走**：通信 kernel 的 block 一旦上了 SM，会一直跑到整个集合通信结束，期间大量时间在自旋等对端的数据（第六章）。这几个 SM 在这段时间里对计算是没用的。比如 NCCL 用 24 个 channel 时，就在 H100 的 132 个 SM 里拿走了 24 个。
- **所以要权衡 channel 数**：channel 多，通信带宽高，但计算少了 SM；channel 少，通信变慢。NCCL 的 `NCCL_MAX_CTAS`、DeepEP 的 `num_sms`、[《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)里的「给通信留多少个 SM」都是这个旋钮。
- **卡住时的样子**：通信 kernel 等不到对端，就一直在 SM 上自旋，不会自己退出；这张卡看起来 100% 忙，后面排着的 kernel 也一直上不去（第七章第 3 节）。

### 5. 一张卡给几个进程用：时间片、MPS 与 MIG

上一节说的是同一个进程里的 kernel。不同进程的 kernel 默认不会同时在一张卡上跑：每个进程在 GPU 上有自己的**上下文**（context，包括它的地址空间和资源），GPU 在上下文之间按时间片切换。

![一张卡给几个进程用的三种方式：默认按时间片轮流，同一时刻只有一个进程的 kernel 在跑；MPS 让多个进程的 kernel 同时跑在不同的 SM 上；MIG 把卡切成几个硬件隔离的小卡](/img/in-post/gpu-basics-sharing.svg)

**说明**：

- **时间片**：两个训练进程放在同一张卡上，它们的 kernel 轮流执行，互相拖慢；切换时要保存和恢复正在跑的 kernel 的状态。所以分布式训练里一张卡只给一个 rank。
- **MPS**（Multi-Process Service）：多个进程各有自己的地址空间，kernel 直接提交给 GPU，可以同时占用不同的 SM；另有一个服务进程管理连接和上限，不经手 kernel（Volta 起）。推理服务常用来把多个小模型挤在一张卡上。
- **MIG**（Multi-Instance GPU）：A100 起可以把一张卡在硬件上切成最多 7 个实例，每个实例有自己的 SM、L2 和显存，互不影响。切开后每个实例对外像一张小卡；跨卡的 MIG 实例之间没有 NVLink 和 P2P（同一张卡上的实例之间，R570 驱动起支持 P2P），所以 MIG 不用于多卡训练。
- 这些共享方式在平台侧怎样配置，在[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)。

### 6. 计算能力：各代 GPU 的编号

NVIDIA 用**计算能力**（compute capability）标识一代 GPU 的架构，NCCL、PyTorch 都按它决定能用哪些功能。

| 计算能力 | 架构 | 代表型号 | 每卡 SM 数 | 与通信相关的新能力 |
|---|---|---|---|---|
| 7.0 | Volta | V100 | 80 | NVLink 2.0；NCCL 的 LL128 协议从这一代起可用 |
| 8.0 | Ampere | A100 | 108 | 第三代 NVLink；MIG |
| 9.0 | Hopper | H100 / H200 | 132 | 第四代 NVLink；NVLink SHARP（NVLS）多播；thread block cluster |
| 10.0 | Blackwell | B200 | 148 | 第五代 NVLink；NVL72 跨节点的 NVLink 域 |

Table: 本系列涉及的几代 GPU 与计算能力（SM 数为 SXM 版本）

`nvidia-smi --query-gpu=name,compute_cap --format=csv` 能查到本机 GPU 的计算能力。

## 四、读写内存：kernel 的指针指向哪里

### 1. 存储层次：寄存器、shared memory、L2 与 HBM

kernel 里的线程能读写的存储，从近到远是这几层：

![GPU 的存储层次：每个线程的寄存器、每个 SM 的 L1 与 shared memory、全卡共享的 L2、片外的 HBM 显存；越往外容量越大、越慢](/img/in-post/gpu-basics-memory-hierarchy.svg)

**说明**：

- **寄存器**：每个线程私有，最快。一个线程用的寄存器越多，一个 SM 能放的线程就越少（第三章第 3 节）。
- **shared memory**：每个 block 一块，由 block 里的线程共享，和 L1 缓存共用每个 SM 上的同一块片上存储，延迟是几十个周期。NCCL 的 kernel 一开始就把本 block 负责的 channel 的连接信息拷进 shared memory，之后反复读它不用走显存（[《NCCL 架构（下）》的「kernel：GPU 怎样执行一步 ring」一章](/nccl-architecture-execution-how-one-all-reduce-runs.html#五kernelgpu-怎样执行一步-ring)）。
- **L2**：全卡共享，几十 MB（A100 40 MB，H100 50 MB）。所有 SM 访问显存都经过它；别的 GPU 经 NVLink 写进来的数据也落在这一层之下的显存里。
- **HBM**（High Bandwidth Memory，高带宽显存）：片外的显存，也就是 `nvidia-smi` 里的显存容量。带宽 A100 80 GB 版约 2.0 TB/s、H100 SXM 约 3.35 TB/s（读写合计），是同一张卡 NVLink 的三倍多（双向合计 600 GB/s 和 900 GB/s）。所以一次 all_reduce 里的 reduce 计算（读两份、加、写一份）在显存上不是瓶颈，瓶颈在链路上。
- **全局内存**：CUDA 文档里的 global memory 指所有线程都能访问的那片地址，背后主要是 HBM，也可以是映射进来的主机内存和别的卡的显存（下一节）。

### 2. 统一地址空间：一个指针可以指向哪里

64 位进程里，CUDA 让主机内存和这个进程能用的每张卡的显存共用一个虚拟地址空间，叫 **UVA**（Unified Virtual Addressing，统一虚拟寻址）：不同来源的内存占不同的地址段，看一个指针的数值就知道它在哪。一个 kernel 里的指针可能是这几种：

![统一地址空间：一个进程的 64 位地址里有普通主机内存、pinned 主机内存、本卡显存和对端 GPU 的显存四类地址段；kernel 能直接访问哪些，经过什么链路](/img/in-post/gpu-basics-uva.svg)

**说明**：

- **本卡显存**：`cudaMalloc` 返回的指针，kernel 直接读写，走 HBM。
- **对端 GPU 的显存**：开了 peer access（第五章）以后，kernel 可以直接解引用别的卡的显存指针，每次读写经 NVLink 或 PCIe 送到那张卡。vLLM custom all-reduce 的 kernel 就是这样直接读另外几张卡的 buffer。
- **映射给 GPU 的 pinned 主机内存**：用 `cudaHostAlloc(…, cudaHostAllocMapped)` 分配（或 `cudaHostRegister` 一块已有的内存），kernel 可以直接读写，每次访问经 PCIe 落到主机内存，也叫 zero-copy。NCCL 放在主机内存里的 work FIFO、DeepEP 的一些计数器就是这种内存。读它要走一个 PCIe 往返，比读显存慢两个数量级，只适合小量的控制数据。
- **普通的 pageable 主机内存**：kernel 不能直接访问（页可能被换出，GPU 也没有它的映射），要先拷到显存（[《操作系统》第四章](/os-following-a-rank-from-launch-to-exit.html#四给设备用的内存锁页注册与-iommu)）。
- **GPU 也有页表**：GPU 访问上面这些地址时，由 GPU 自己的 [MMU](# "tip: Memory Management Unit，内存管理单元：按页表把虚拟地址翻成物理地址") 查这张卡上的页表翻译，翻译的结果可能是本卡显存、经 NVLink 的对端地址，或经 PCIe 的主机地址。「把某块内存映射给某张卡」就是往这张卡的页表里加项。
- **统一内存**（managed memory）：`cudaMallocManaged` 分配的内存 CPU 和 GPU 都能访问，页在两边之间按需迁移，GPU 一侧的缺页由 `nvidia_uvm` 内核模块处理。迁移什么时候发生不可控，集合通信库和训练框架的通信 buffer 都不用它。
- `cudaPointerGetAttributes` 能查一个指针属于哪一类、在哪张卡上。

### 3. 分配：cudaMalloc 与缓存分配器

`cudaMalloc` 直接向驱动要显存，要改 GPU 的页表，耗时从几十微秒到毫秒级；`cudaFree` 还隐含一次设备同步。训练里每一步都要分配、释放大量临时 tensor，不可能每次都调它们。PyTorch 的 **CUDA 缓存分配器**（caching allocator）在中间挡了一层：

![PyTorch 的缓存分配器：向驱动 cudaMalloc 大段显存，切成块分给 tensor；tensor 释放时块回到缓存，不还给驱动；块记着它在哪条 stream 上用过](/img/in-post/gpu-basics-caching-allocator.svg)

**说明**：

- **大段拿、切块用**：分配器按需 `cudaMalloc` 一整段（segment），再切成块分给 tensor。小于 1 MB 的请求从 2 MB 的小段里切，按 512 字节取整；大的请求按 2 MB 取整（`kSmallSize`、`kSmallBuffer`、`kMinBlockSize`、`kRoundLarge`，[`c10/core/AllocatorConfig.h`](https://github.com/pytorch/pytorch/blob/v2.16.0/c10/core/AllocatorConfig.h)）。
- **释放只回缓存**：tensor 释放时，块回到分配器的空闲表，下次同样大小的请求直接复用，不调用 `cudaFree`。所以 `nvidia-smi` 看到的显存占用（驱动视角）总比 `torch.cuda.memory_allocated()`（tensor 实际用的）大，差额就是缓存。
- **块和 stream 绑定**：一个块是在某条 stream 上分配的，释放后只会再分给这条 stream 上的请求，因为同一条 stream 内保序，复用是安全的。如果 tensor 还被另一条 stream 用着（比如 NCCL stream 在发它），释放时要等那条 stream 用完。这就是 `record_stream` 和 ProcessGroupNCCL 处理输入 tensor 生命周期的原因（[《PyTorch 通信栈》第五章](/pytorch-communication-stack-processgroupnccl-and-streams.html#五输入-tensor-的生命周期与-caching-allocator)）。
- **和跨进程共享的冲突**：分配器给出的 tensor 只是某一段里的一块。跨进程共享显存的 IPC 句柄却是按整段导出的（第五章第 2 节），所以共享时对方映射到的是整段，要再加上块在段内的偏移。

### 4. 搬数据的两种方式：copy engine 与 SM

把数据从一处搬到另一处（本卡到本卡、本卡到对端、主机到显存），GPU 上有两种执行者：

![copy engine 与 SM：cudaMemcpyAsync 由独立的 copy engine 按 DMA 搬运，不占 SM；NCCL 等通信 kernel 用 SM 上的线程一条条 load / store 搬运，还能顺手做 reduce](/img/in-post/gpu-basics-ce-vs-sm.svg)

**说明**：

- **copy engine**（CE）：GPU 上独立于 SM 的 DMA 引擎，一张卡有好几个（[《机器》第五章](/gpu-server-how-the-parts-work-together.html#五dma设备自己读写内存)）。`cudaMemcpyAsync`、`cudaMemcpyPeerAsync` 都交给它：不占 SM，和计算 kernel 互不干扰，但只能原样搬，不能边搬边算。
- **SM**：kernel 里的线程用普通的 load / store 搬数据。占 SM，但能在搬的同时做 reduce、类型转换、按 flag 分片，所以集合通信库几乎都用 kernel 搬。NCCL 的 all_reduce 每一步都是「读本地、读收到的、相加、写给下一个」，只能用 SM。
- **测带宽时分开测**：[nvbandwidth](# "tip: NVIDIA 的带宽测试工具，分别测 copy engine 和 SM 搬运的带宽") 的测试项分 `_ce` 和 `_sm` 两类，就是这两种执行者（[《硬件互联》第五章](/hardware-interconnect-pcie-nvlink-and-topology.html#五测一测每段链路的实际带宽)）。

## 五、访问别的卡：把对方的显存映射进来

### 1. peer access：同一个进程里的两张卡

同一个进程管着两张卡时，`cudaDeviceEnablePeerAccess` 让 GPU 0 能直接访问 GPU 1 的显存：驱动把 GPU 1 显存的地址加进 GPU 0 的页表，标明「经 NVLink（或 PCIe）送到 GPU 1」。之后 GPU 0 上的 kernel 拿着 GPU 1 的指针就能 load / store：

![peer access：GPU 0 的页表里加上 GPU 1 显存的映射后，GPU 0 上的 kernel 对这个地址的 load / store 经 NVLink 落到 GPU 1 的 HBM；没开 peer access 时这个地址在 GPU 0 上不可访问](/img/in-post/gpu-basics-peer-access.svg)

**说明**：

- **先问能不能**：`cudaDeviceCanAccessPeer` 返回两张卡之间能不能开 P2P。NVLink 相连的卡总能开；只有 PCIe 时取决于拓扑和平台（[《硬件互联》第六章](/hardware-interconnect-pcie-nvlink-and-topology.html#1-p2p-事务走-switch-与走-root-complex)）。PyTorch 里是 `torch.cuda.can_device_access_peer`。
- **方向性**：开启是单向的，GPU 0 能访问 GPU 1，不代表反过来也行，两边各开一次。
- **访问粒度**：kernel 的每次 load / store 都是一次跨链路的小事务。写是「发出去不等」，带宽高；读要等对方返回，延迟是微秒级。所以通信 kernel 尽量用写（把数据推给对方），少用读。
- **分布式训练里的情形**：一个 rank 一个进程、一张卡，两张卡属于两个进程，单靠 peer access 不够，还要把对方进程的显存映射进来，这是下面两节。

### 2. IPC 句柄：cudaIpcGetMemHandle

跨进程共享一块显存，最早的办法是 **CUDA IPC 句柄**。导出方对一块 `cudaMalloc` 出来的显存调用 `cudaIpcGetMemHandle`，得到一个 64 字节的句柄；句柄本身是普通数据，经任何渠道（TCP、共享内存、[Gloo](# "tip: PyTorch 自带的 CPU 通信后端，走 TCP")）发给对方，对方 `cudaIpcOpenMemHandle` 打开，得到一个在自己进程里有效的指针：

```mermaid
%% 图：CUDA IPC 句柄：导出方取句柄，句柄当普通数据发给对端，对端打开后得到映射到本进程的指针，kernel 直接访问
sequenceDiagram
  participant A as rank 0（GPU 0）
  participant B as rank 1（GPU 1）
  A->>A: cudaMalloc 一段显存 → ptrA
  A->>A: cudaIpcGetMemHandle(ptrA) → 64 字节句柄
  A->>B: 句柄当普通字节发过去（TCP、共享内存、Gloo 都行）
  B->>B: cudaIpcOpenMemHandle(句柄, LazyEnablePeerAccess) → ptrB
  Note over B: ptrB 是 rank 1 进程里的地址，背后是 GPU 0 的那段显存
  B->>A: rank 1 的 kernel 对 ptrB 读写，经 NVLink 落到 GPU 0
  B->>B: 用完 cudaIpcCloseMemHandle
```

**说明**：

- **打开时顺带开 P2P**：`cudaIpcMemLazyEnablePeerAccess` 让驱动在打开时把对方显存映射进本卡页表，效果同上一节。两个进程要在同一个 IPC namespace 里，否则打开失败（[《操作系统》第九章](/os-following-a-rank-from-launch-to-exit.html#九放进容器隔离限额与权限)）。
- **按整段导出**：句柄对应的是一次 `cudaMalloc` 的整段，不是段里的一块。PyTorch 共享 tensor 时把句柄和「块在段内的偏移」一起发过去（第四章第 3 节）；vLLM 的 custom all-reduce 也这样交换各 rank 的 buffer（[《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html#三custom-all-reduce直接读对端显存)）。
- **只能同机**：句柄只在同一台机器、同一个驱动下有意义。

### 3. cuMem：先保留地址，再挂物理显存

CUDA 的虚拟内存管理接口（VMM，函数名以 `cuMem` 开头）把 `cudaMalloc` 一步做的事拆成几步：分配物理显存、保留一段虚拟地址、把物理显存映射到这段地址、设置哪些卡能访问。拆开以后，物理显存可以导出成 fd 给别的进程：

![cuMem：cuMemCreate 分配一块物理显存，cuMemAddressReserve 保留一段虚拟地址，cuMemMap 把它挂上，cuMemSetAccess 让哪些卡能访问；导出成 fd 后，另一个进程导入，挂到自己保留的地址上](/img/in-post/gpu-basics-cumem.svg)

**说明**：

- **四步**：`cuMemCreate`（物理显存，按粒度取整，常见 2 MB，用 `cuMemGetAllocationGranularity` 查）→ `cuMemAddressReserve`（只占一段虚拟地址，不占显存）→ `cuMemMap`（挂上）→ `cuMemSetAccess`（给本卡和需要访问它的对端卡打开读写权限）。
- **导出成 fd**：`cuMemExportToShareableHandle` 把物理显存导出成一个文件描述符，经 Unix 域套接字传给对方，对方 `cuMemImportFromShareableHandle` 导入，再按上面的步骤挂到自己保留的地址上。fd 怎样跨进程传，在[《操作系统》第五章](/os-following-a-rank-from-launch-to-exit.html#五和同机-rank-共享共享内存与文件描述符)。NCCL 默认在支持的平台上用这条路建 P2P 连接，日志里的 `P2P/CUMEM` 就是它（`NCCL_CUMEM_ENABLE`，[`src/misc/cudawrap.cc`](https://github.com/NVIDIA/nccl/blob/v2.32.3-1/src/misc/cudawrap.cc)）。
- **比 IPC 句柄灵活的地方**：一段连续的虚拟地址可以挂好几块物理显存，物理显存可以先卸下再挂别的（训练和推理同卡切换时用它腾显存），还能导出成跨机的句柄（下一节）。
- **fabric 句柄**：在 [NVL72](# "tip: NVIDIA 的机柜级系统：72 张 Blackwell GPU 经 NVLink Switch 连成一个 NVLink 域") 这样跨节点的 NVLink 域里，物理显存可以导出成 fabric 句柄（`CU_MEM_HANDLE_TYPE_FABRIC`），别的机器上的进程导入后经 NVLink 直接访问。这要求节点上运行 NVIDIA 的 [IMEX](# "tip: NVIDIA 的跨节点显存导入导出服务，在多节点 NVLink 域里授权进程访问别的节点的显存") 服务来做跨节点的授权。

### 4. 多播与对称内存

前三节都是「一张卡访问另一张卡的一块显存」。H100 起的 NVSwitch 还支持**多播**：把多张卡上各一块显存绑成一个多播对象，对它的一次写会由 NVSwitch 复制到所有成员，一次读可以由 NVSwitch 把各成员的值加起来再返回：

![多播对象：8 张 GPU 各出一块显存绑成一个多播对象；一次 multimem.st 由 NVSwitch 复制写到 8 块显存，一次 multimem.ld_reduce 由 NVSwitch 读 8 块、相加后返回](/img/in-post/gpu-basics-multicast.svg)

**说明**：

- **建法**：`cuMulticastCreate` 建一个多播对象，各卡 `cuMulticastAddDevice`、`cuMulticastBindMem` 把自己的一块显存绑进去，再把多播对象映射到一段地址。kernel 对这段地址用专门的 `multimem` 指令读写。
- **NVLS**：NCCL 的 NVLS 算法（NVLink SHARP）就建立在多播上：reduce 在 NVSwitch 里做，每张卡只发一份、收一份，GPU 上省掉了 reduce 计算（[《NCCL 架构（上）》的「候选：哪些算法和协议能用」一章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#八候选哪些算法和协议能用)）。它要求有 NVSwitch 的 H100 及更新的机器，`nvidia-smi -q` 里能看到多播是否支持。
- **对称内存**：另一种组织方式是每个 rank 在同样的偏移上分配同样大小的 buffer，组成一个对称堆，任何 rank 都能用「目标 rank + 偏移」算出对方 buffer 的地址，kernel 可以直接写任何一个 rank 的那一块。[NVSHMEM](# "tip: NVIDIA 的 GPU 版 OpenSHMEM 库：所有 GPU 共用一个对称堆，kernel 里直接读写别的 GPU") 的对称堆、PyTorch 的对称内存都是这样（[《PyTorch 通信栈》第九章](/pytorch-communication-stack-processgroupnccl-and-streams.html#九对照gloouccpynccl-与对称内存)、[《MoE 的通信》第五章](/moe-communication-all-to-all-deepep-and-gpu-initiated.html#五逐份直写deepep-的-low-latency-kernel)）。底层的映射仍然是本章前三节的机制。

## 六、和对端交接：flag 与 GPU 的内存模型

### 1. 自旋等 flag

GPU 之间直接读写显存以后，还要互相告诉「数据写好了」。做法和 CPU 线程之间一样（[《操作系统》第七章](/os-following-a-rank-from-launch-to-exit.html#七训练循环线程之间怎样协作)）：生产者写完数据再写一个 flag，消费者的 kernel 循环读 flag，等它变成期望的值：

![自旋等 flag：GPU 0 的 kernel 先把数据写进 GPU 1 的 buffer，再写 flag；GPU 1 的 kernel 循环 volatile 读 flag，读到期望值后再读数据](/img/in-post/gpu-basics-flag-spin.svg)

**说明**：

- **为什么要 volatile**：普通的读，编译器可以只读一次放进寄存器，之后的循环一直比较寄存器里的旧值，永远等不到。`volatile` 读（[PTX](# "tip: Parallel Thread Execution，NVIDIA GPU 的虚拟指令集，CUDA C++ 先编译成它") 里的 `ld.volatile`）保证每次都真的去内存里读。NCCL、vLLM 等 flag 的读都写成 volatile 或带 acquire 语义的读。
- **flag 不用清零**：NCCL 的 flag 是一个单调递增的步号，每一步期望的值都不一样，接收方不必在用完后清零，省一次写。
- **自旋占着 SM**：等 flag 的 block 一直在 SM 上转（第三章第 4 节）。对端永远不写，这个 kernel 就永远不结束，这是通信 hang 在 GPU 上的样子。
- **还差一步**：光是 volatile 还不够，生产者的「先写数据、再写 flag」在对方看来可能是反的，这是下一节的事。

### 2. 作用域与 fence

GPU 的内存模型和 CPU 一样允许重排：生产者先写的数据，可能比后写的 flag 更晚对消费者可见。要保证顺序，生产者在两次写之间放一个 **fence**，或者用 release 语义写 flag、消费者用 acquire 语义读。和 CPU 不同的是，GPU 的 fence 和原子操作都带一个**作用域**，说明这个顺序要对谁成立：

![GPU 内存模型的作用域：cta（同一个 block）、cluster、gpu（同一张卡的所有 SM）、sys（整个系统，包括别的 GPU、CPU 和网卡）一层套一层；交接的双方在哪一层，fence 就要用哪一层](/img/in-post/gpu-basics-scopes.svg)

**说明**：

- **四层作用域**：`cta`（同一个 block 的线程之间）、`cluster`（H100 的 thread block cluster）、`gpu`（同一张卡上的所有线程）、`sys`（整个系统：别的 GPU、CPU 线程、网卡）。作用域越大，fence 越贵，因为要等写操作传得更远。
- **对应的写法**：`__threadfence_block()`、`__threadfence()`、`__threadfence_system()` 分别是 cta、gpu、sys 作用域的 fence；PTX 里可以写成 `fence.acq_rel.sys`、`ld.acquire.sys`、`st.release.sys`。CUDA C++ 的 `cuda::atomic_ref` 也带作用域参数。
- **跨卡交接用 sys**：flag 的读者在另一张卡上，作用域必须是 `sys`。NCCL Simple 协议在写 `tail` 前用的就是 `fence_acq_rel_sys`（[《NCCL 架构（下）》的「三种协议：对端怎样知道数据到了」一章](/nccl-architecture-execution-how-one-all-reduce-runs.html#六三种协议对端怎样知道数据到了)），DeepEP 等 flag 用 `ld_acquire_sys`。用小了，同卡测试正常、跨卡偶尔读到旧数据，很难复现。
- **原子操作**：`atomicAdd`、`atomicCAS` 和 CPU 上的一样保证读改写不可分（[《操作系统》第七章](/os-following-a-rank-from-launch-to-exit.html#七训练循环线程之间怎样协作)），也有作用域版本（`atomicAdd_system`）。DeepEP 里多个 warp 抢网卡队列的槽位就靠它。

### 3. 原子写的粒度：LL 与 LL128 为什么不用 fence

fence 有代价：每一步都要等写操作传到对端再继续。NCCL 的 LL 协议换了个思路：让数据和 flag 在**同一次写**里落地，对方看到 flag 对了，数据一定也对了，就不需要 fence：

![LL 协议的一行：16 字节里交替放 4 字节数据和 4 字节 flag，一条 16 字节的 volatile store 写下去；接收方一次 16 字节读，两个 flag 都对，两个数据就都有效](/img/in-post/gpu-basics-ll-line.svg)

**说明**：

- **前提**：对齐的 16 字节 store 用一条向量指令（`st.volatile.global.v4.u32`）写下去时，不会被拆成几次、让对方看到一半。接收方用一条 16 字节的读，要么看到整行旧值，要么看到整行新值。
- **代价**：16 字节里只有 8 字节是数据，带宽利用率 50%，所以 LL 只用于小消息，换的是最低的延迟。
- **LL128**：把粒度放大到 128 字节，一个 warp 的 8 个线程各写 16 字节组成一行，其中 120 字节数据、8 字节 flag。8 次 16 字节的写之间本来没有顺序保证，LL128 依赖的是 NVLink 对同一个 warp 发出的这 128 字节按顺序整体送达。PCIe 不给这个保证，所以两张 GPU 之间直接通信时，LL128 只在 NVLink 路径上启用。跨机时 GPU 写的是 proxy 的 buffer，条件另算：GPU 到网卡不能经过 CPU 的 root complex（[《NCCL 架构（下）》的「三种协议：对端怎样知道数据到了」一章](/nccl-architecture-execution-how-one-all-reduce-runs.html#六三种协议对端怎样知道数据到了)）。
- **Simple**：大块数据用 fence 加计数器，数据占满整个 buffer，fence 的代价摊到 512 KB 的 slot 上就可以忽略。

### 4. 跨 NVLink、PCIe 与网卡的可见性

同一套「先写数据、再写 flag」，写的一方不同、链路不同，对端看到的顺序保证也不同：

![三条路径上的可见性：GPU 经 NVLink 写对端，fence 保证顺序，128 字节整体送达；GPU 经 PCIe 写，fence 保证顺序，但没有 128 字节整体送达；网卡经 PCIe 把数据写进显存，A100 及更早的 GPU 读之前还要一次 flush](/img/in-post/gpu-basics-visibility.svg)

**说明**：

- **GPU 经 NVLink 写对端**：sys 作用域的 fence 或 release 写能保证对端先看到数据后看到 flag。LL128 还额外利用了 NVLink 对 128 字节的整体送达。
- **GPU 经 PCIe 写对端或主机内存**：sys 作用域的 fence 加 flag 仍然正确，NCCL 的 Simple 和 LL 协议在 PCIe 上照常工作；但一个 warp 的 128 字节经 PCIe 不保证整体送达，两张 GPU 之间就不能用 LL128 这类依赖它的协议。DeepEP 的文档提醒 PCIe 连接会有内存序问题，也是这个原因（[《MoE 的通信》第八章](/moe-communication-all-to-all-deepep-and-gpu-initiated.html#5-配置速查)）。
- **网卡把数据写进显存**：GPUDirect RDMA 时，网卡经 PCIe 把数据 DMA 进显存，再写完成记录。网卡的写和 GPU 自己的读之间没有 fence 可用。A100 及更早的 GPU，读数据之前要先做一次 flush（对显存发一次读，等前面的写都落地）；H100 起 GPU 的 PCIe 实现保证了这个顺序，NCCL 默认不再 flush，只有数据走 PCIe、flag 走 C2C 的平台等例外。细节在[《RDMA 与 GPUDirect》第八章](/rdma-and-gpudirect.html#八gpudirect-rdma)。
- **GPU 写网卡的门铃**：DeepEP、NVSHMEM 的 [IBGDA](# "tip: InfiniBand GPUDirect Async：GPU 的 kernel 自己填网卡的描述符、敲门铃，不经 CPU") 让 GPU 自己往网卡的门铃页写，触发网卡发送；描述符和门铃之间同样要 sys 作用域的 fence（[《MoE 的通信》第五章](/moe-communication-all-to-all-deepep-and-gpu-initiated.html#五逐份直写deepep-的-low-latency-kernel)）。

## 七、完成、卡住或出错：从外面看 GPU

### 1. nvidia-smi：几个常被误读的字段

`nvidia-smi` 读的是驱动维护的状态。排查通信问题时最常看的几个字段，含义和直觉不完全一样：

![nvidia-smi 的几个字段：GPU-Util 是采样周期里有 kernel 在跑的时间占比，不是 SM 的忙碌程度；显存占用包括缓存分配器留着的缓存；还有温度、功耗、时钟、ECC 计数和进程列表](/img/in-post/gpu-basics-smi-fields.svg)

**说明**：

- **GPU-Util**：过去一个采样周期里「至少有一个 kernel 在跑」的时间占比。一个只用 1 个 block 的 kernel 一直在跑，GPU-Util 也是 100%。所以通信 kernel 卡住自旋时它显示 100%，训练正常时它也接近 100%，这个数分不出两者。
- **显存占用**：驱动视角的已分配量，包括 PyTorch 缓存分配器留着没还的部分（第四章第 3 节）。
- **时钟与功耗**：`nvidia-smi -q -d CLOCK,POWER` 能看到当前频率和降频原因（功耗墙、温度）。一张卡因为过热降频，整组 rank 都被它拖慢，集合通信里表现为这张卡总是最后一个到。
- **[ECC](# "tip: Error Correcting Code，显存的纠错码：能纠正单比特错误、发现双比特错误") 与重映射**：`nvidia-smi -q -d ECC` 里的可纠正 / 不可纠正错误计数，以及显存行重映射的状态，硬件问题先看这里。
- **topo**：`nvidia-smi topo -m` 是 GPU、网卡之间的连接矩阵，在[《硬件互联》第六章](/hardware-interconnect-pcie-nvlink-and-topology.html#六读拓扑两个设备之间走哪条路)。

```bash title='排查时常用的 nvidia-smi 查询'
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv -l 1   # 每秒一行
nvidia-smi --query-gpu=index,clocks.sm,temperature.gpu,power.draw --format=csv
nvidia-smi -q -d ECC,PERFORMANCE       # ECC 计数、降频原因
nvidia-smi --query-compute-apps=pid,used_memory --format=csv   # 哪些进程占着显存
```

### 2. Xid：驱动报告的 GPU 错误

GPU 出了驱动能察觉的错误时，NVIDIA 驱动在内核日志里记一行 `NVRM: Xid (PCI:…): <编号>, …`，编号说明是哪一类错误，用 `dmesg -T | grep -i xid` 查。

| Xid | 含义 | 通信上的表现 |
|---|---|---|
| 13 | 图形引擎异常，多为 kernel 越界访问等程序错误 | 某个 rank 报 illegal memory access 退出，其余 rank 卡在集合通信里 |
| 31 | GPU 访问了没有映射的地址（GPU 的页错误） | 同上；跨进程映射的 buffer 被提前释放时常见 |
| 48 | 显存出现不可纠正的双比特 ECC 错误 | 该卡上的进程被终止，需要重置或换卡 |
| 63、64 | 显存行重映射的记录与失败 | 63 是记录，重启后生效；64 失败要换卡 |
| 74 | NVLink 错误 | NVLink 上的通信报错或变慢，同机 P2P 受影响 |
| 79 | GPU 从总线上掉了（fallen off the bus） | 卡不可用，整机上的训练都中断，常见原因是供电、散热或 PCIe 链路 |
| 94、95 | 已隔离 / 未隔离的 ECC 错误 | 94 只影响用到坏页的进程；95 要重置整卡 |

Table: 与通信排障相关的常见 Xid（完整列表见 NVIDIA 的 Xid 文档）

### 3. 卡住的 kernel：怎样看它停在哪

一个 rank 卡在集合通信里时，CPU 这一侧和 GPU 这一侧要分开看：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个 rank 卡在集合通信里时，从 CPU 侧和 GPU 侧分别看它停在哪
flowchart TB
  A["<b>现象：训练不动了</b><br/>• watchdog 超时前日志不再前进"]
  B["<b>CPU 侧：py-spy dump</b><br/>• 主线程停在哪个 Python 调用<br/>• 是在等同步（.item()、synchronize），还是还在往下发"]
  C["<b>GPU 侧：nvidia-smi</b><br/>• GPU-Util 100%：有 kernel 一直在跑，多半是通信 kernel 在自旋<br/>• GPU-Util 0%：GPU 闲着，问题在 CPU 侧没把工作发下来"]
  D["<b>看是哪个 kernel</b><br/>• cuda-gdb 附着：info cuda kernels 列出正在跑的 kernel<br/>• 名字是 ncclDevKernel_… 就是 NCCL 在等对端"]
  E["<b>看在等谁</b><br/>• NCCL_DEBUG=INFO 日志、Flight Recorder<br/>• 各 rank 发出的集合通信序号对不上的那个 rank"]
  A --> B
  A --> C
  C -->|"100%"| D
  D --> E
  B -->|"停在同步调用里"| C
```

**说明**：

- **CPU 停在同步调用里**：Python 栈停在 `.item()`、`torch.cuda.synchronize()` 或某个隐式同步上，说明 CPU 在等 GPU（第二章第 1 节），真正的问题在 GPU 上排着的某个 kernel。
- **GPU-Util 是 100% 还是 0%**：100% 说明有 kernel 赖在 SM 上不走，多数是通信 kernel 在等一个永远不来的 flag（第六章第 1 节）；0% 说明 GPU 没活干，问题在 CPU 侧，比如某个 rank 走了不同的分支、没有发出这次集合通信。
- **[cuda-gdb](# "tip: NVIDIA 的 GPU 调试器，在 gdb 上加了查看 kernel、block、线程的命令")**：附着到进程后，`info cuda kernels` 列出这张卡上正在跑的 kernel 和它们的 grid，能确认卡住的是哪个，用法见[《CUDA 编程模型与第一个 kernel》的「调试 kernel」一章](/cuda-programming-model-and-first-kernel.html#九调试-kernel)。附着要求和 gdb 一样的 ptrace 权限（[《操作系统》第二章](/os-following-a-rank-from-launch-to-exit.html#二启动进程线程与环境变量)）。
- **找到等的是谁**：同一次集合通信在各 rank 的序号、NCCL 的日志、PyTorch 的 Flight Recorder，这一套在[《通信调优与排障（下）》的「Flight Recorder」一章](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html#五flight-recorder按序号对齐各-rank-的记录)。

## 八、本文小结

- **发起**
  - kernel 调用只是入队，CPU 几微秒就返回；同步点（`.item()`、`synchronize`、`cudaFree`）才让 CPU 等 GPU。
  - stream 内保序、stream 间并行；跨 stream 的先后靠 event：记 event、让另一条 stream 等它。
  - stream 个数不限，硬件队列默认 8 条；几条 stream 挤在一条硬件队列里会出现假依赖。
  - 启动开销几微秒，小 kernel 多时用 CUDA Graph 录下来一次提交；录图期间不能有同步和分配。
- **执行**
  - 编程模型：grid 由 block 组成，block 由线程组成，每个线程跑同一段代码（SPMD）；NCCL 一个 channel 一个 block。
  - 硬件：SM 是执行单元，以 32 个线程的 warp 为单位发射指令（SIMT），靠很多 warp 轮流藏访存延迟。
  - 映射：调度硬件把 block 分给 SM，一个 block 整个驻留在一个 SM 上跑到结束，不会被换下；寄存器、shared memory、线程数决定一个 SM 能放几个 block。
  - 通信 kernel 要等 SM 空出来才能上，上去以后占着几个 SM 自旋；channel 数是通信带宽和计算 SM 之间的权衡。
  - 不同进程默认按时间片共享一张卡；MPS 让几个进程的 kernel 同时跑，MIG 切成硬件隔离的实例，跨卡的实例之间不能做 P2P。
- **读写内存**
  - 寄存器、shared memory、L2、HBM 依次变大变慢；HBM 带宽是 NVLink 的三倍多。
  - UVA 下一个指针可能是本卡显存、对端显存、映射给 GPU 的 pinned 主机内存；GPU 有自己的页表。
  - PyTorch 的缓存分配器大段拿、切块用、释放只回缓存，块和 stream 绑定。
  - copy engine 不占 SM 但只能原样搬；集合通信用 SM 搬，才能边搬边 reduce。
- **访问别的卡**
  - peer access 把对端显存加进本卡页表，kernel 直接 load / store；跨进程要 IPC 句柄（整段导出）或 cuMem 导出的 fd。
  - cuMem 把分配拆成物理显存、虚拟地址、映射、权限四步，NCCL 的 `P2P/CUMEM` 就是它；跨节点用 fabric 句柄。
  - NVSwitch 的多播让一次写到达所有卡、一次读带回所有卡的和，NVLS 建立在它上面。
- **和对端交接**
  - 等 flag 要 volatile 读，否则读的是寄存器里的旧值；等不到就一直占着 SM。
  - fence 和原子操作带作用域，跨卡交接要用 sys。
  - LL 把数据和 flag 放进一次 16 字节写，不需要 fence；LL128 依赖 128 字节整体送达，机内只在 NVLink 上用，跨机要求 GPU 到网卡不经过 CPU。
  - 网卡写进显存的数据，A100 及更早的 GPU 读之前要 flush，H100 起一般不需要。
- **完成、卡住或出错**
  - GPU-Util 只说明有 kernel 在跑，分不出在算还是在自旋。
  - Xid 是驱动的错误编号，79（掉卡）、48 / 94 / 95（ECC）、74（NVLink）和通信直接相关。
  - 卡住时 CPU 侧看 Python 栈，GPU 侧看 GPU-Util 和 cuda-gdb 里正在跑的 kernel。

## 九、自测

1. `dist.all_reduce(t)`（同步模式）返回以后，紧接着在 CPU 上读 `t` 的值，一定是 all_reduce 之后的结果吗？为什么 `print(t)` 看起来总是对的？

   <details markdown="1"><summary>答案</summary>

   调用返回只说明通信 kernel 排进了队列，GPU 上可能还没做完。`print(t)` 要把 GPU 上的值拷回主机，同步模式下通信 kernel 就排在当前 stream 上，拷贝也排在这条 stream 上、在它后面，要等它做完才执行，所以读到的总是做完以后的值。用 `async_op=True` 时通信在另一条 stream 上，要先 `work.wait()` 才有这个保证。直接拿裸指针在 CPU 上读显存就没有这个保证。

   </details>

2. 通信和计算放在两条 stream 上，是不是一定能同时执行？什么时候不能？

   <details markdown="1"><summary>答案</summary>

   不一定。两条 stream 之间没有先后约束，但要同时执行还需要空闲的 SM。计算 kernel 的 block 占满了所有 SM 时，通信 kernel 的 block 只能等它的某一波结束；另外如果中间有 event 依赖（通信要等 backward 算完的梯度），也必须先后执行。

   </details>

3. NCCL 把 channel 数从 16 调到 32，同一时刻跑着的 GEMM 可能变慢。为什么？

   <details markdown="1"><summary>答案</summary>

   一个 channel 是通信 kernel 的一个 block，一个 block 驻留在一个 SM 上跑到通信结束，期间大部分时间在自旋等数据。channel 从 16 到 32，通信 kernel 就多占 16 个 SM，GEMM 能用的 SM 少了，每一波能放的 block 变少，也就变慢。

   </details>

4. 同一个 warp 里一半线程走 `if`、一半走 `else`，执行时间大约是不分支时的多少？为什么？

   <details markdown="1"><summary>答案</summary>

   约两倍（假设两个分支一样长）。一个 warp 的 32 个线程同一时刻执行同一条指令，两条路径只能依次执行，执行一条时另一半线程空等。

   </details>

5. 训练时 `nvidia-smi` 显示显存用了 70 GB，`torch.cuda.memory_allocated()` 只有 50 GB。差的 20 GB 在哪？

   <details markdown="1"><summary>答案</summary>

   在 PyTorch 缓存分配器的缓存里：释放的 tensor 的块回到分配器的空闲表，没有 `cudaFree` 还给驱动，驱动仍算作已分配。还有一部分是 CUDA 上下文、NCCL 的通信 buffer 等不经分配器的占用。

   </details>

6. 两个 rank 进程各管一张卡，rank 1 拿到了 rank 0 一块显存的 `cudaMalloc` 指针数值。rank 1 的 kernel 能直接用这个指针读 rank 0 的显存吗？正确的做法是什么？

   <details markdown="1"><summary>答案</summary>

   不能。这个数值是 rank 0 进程里的虚拟地址，rank 1 进程和 GPU 1 的页表里没有它的映射。要由 rank 0 导出 IPC 句柄（或用 cuMem 导出 fd），发给 rank 1，rank 1 打开或导入后得到自己进程里的地址，背后映射到 GPU 0 的那段显存，kernel 用这个新地址访问。

   </details>

7. 用 `cudaMemcpyPeerAsync` 在两张卡之间搬数据，和用一个 kernel 去 load / store 对方显存，各有什么好处？集合通信库为什么多用后者？

   <details markdown="1"><summary>答案</summary>

   前者由 copy engine 执行，不占 SM，不和计算抢资源，但只能原样搬。后者占 SM，但能边搬边做 reduce、按 flag 分步流水。all_reduce 每一步都要「读本地、读收到的、相加、写出去」，只能用 kernel。

   </details>

8. 一个 kernel 循环 `while (flag[0] != 1) {}` 等对端写 flag，对端早已写了，它却永远不退出。最可能是什么原因？怎么改？

   <details markdown="1"><summary>答案</summary>

   编译器把 `flag[0]` 读了一次放进寄存器，循环里一直比较寄存器里的旧值。flag 要用 volatile 读（或带 acquire 语义、sys 作用域的原子读），保证每次都去内存里读。

   </details>

9. 生产者 kernel 在 GPU 0 上「先写数据到 GPU 1，再写 flag 到 GPU 1」，中间用了 `__threadfence()`。消费者在 GPU 1 上偶尔读到旧数据。问题在哪？

   <details markdown="1"><summary>答案</summary>

   `__threadfence()` 的作用域是 gpu，只保证本卡上的线程按顺序看到这两次写。读者在另一张卡上，要用 sys 作用域的 fence（`__threadfence_system()`），或者用 release 写 flag、acquire 读 flag 且作用域为 sys。

   </details>

10. 一个 rank 卡住了，`nvidia-smi` 显示它的 GPU-Util 是 100%，另一个 rank 是 0%。分别说明了什么？

    <details markdown="1"><summary>答案</summary>

    100% 的那张卡上有 kernel 一直赖在 SM 上，多半是通信 kernel 在自旋等对端的数据；0% 的那张卡没有活干，说明这个 rank 的 CPU 侧没有发出这次集合通信（比如走了不同的分支、卡在别的地方）。先查 0% 的那个 rank 的 Python 栈。

    </details>

[^q0]: 没有。调用只是把通信 kernel 排进一条 stream（`async_op=True` 时是单独的 NCCL stream，默认是当前 stream），CPU 几微秒就返回，数据要等 GPU 执行到它才开始传。同一条 stream 里按顺序执行；不同 stream 之间靠 event：在一条 stream 上记 event，让另一条 stream 等它。详见[第二章](#二发起cpu-把工作排进-stream)。
[^q1]: kernel 的每个 block 整个驻留在一个 SM 上跑到结束，不会被换下。通信 kernel 要等计算 kernel 腾出 SM 才能上，上去以后一直占着这几个 SM 自旋等数据，计算少了这些 SM 也变慢。详见[第三章](#三执行block-落到-sm-上)。
[^q2]: 统一地址空间里，一个指针可能是本卡显存、开了 peer access 的对端显存，或映射给 GPU 的 pinned 主机内存；普通 pageable 主机内存不行。`cudaMemcpyAsync` 由 copy engine 搬，不占 SM；集合通信用 kernel 在 SM 上搬，才能边搬边 reduce。详见[第四章](#四读写内存kernel-的指针指向哪里)。
[^q3]: 要把对方的显存映射进本卡的页表：同进程用 `cudaDeviceEnablePeerAccess`；跨进程用 `cudaIpcGetMemHandle` 导出句柄、对方打开，或用 cuMem 导出 fd、经 Unix 域套接字传过去再导入映射。之后 kernel 对这个地址的 load / store 经 NVLink 或 PCIe 落到对方显存。详见[第五章](#五访问别的卡把对方的显存映射进来)。
[^q4]: 数据和 flag 分两次写时，要在中间放 sys 作用域的 fence（或用 release / acquire），否则对端可能先看到 flag。NCCL 的 LL 协议把 4 字节数据和 4 字节 flag 交替放进一次 16 字节的写，这一写不会被拆开，看到 flag 就一定看到数据，所以不需要 fence。详见[第六章](#六和对端交接flag-与-gpu-的内存模型)。
