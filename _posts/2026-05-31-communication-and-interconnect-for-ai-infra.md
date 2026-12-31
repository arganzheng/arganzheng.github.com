---
layout: post
title: 通信与互联：从 NCCL 到 RDMA（总纲）
subtitle: Communication and Interconnect for AI-Infra, from NCCL to RDMA
tags: [NCCL, RDMA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-31 22:00:00
---

> **更新 @2026-12-31**：本系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的软件版本有些发布于本文日期之后，见[硬件与版本基线](#硬件与版本基线)。

## 内容简介

《通信与互联：从 NCCL 到 RDMA》是一个系列，正文之前有四篇前置篇，面向已经跑过多卡训练或多卡推理、准备向下进入通信层的工程师，系统讲解 GPU 之间的数据是怎么流动的：经过哪些硬件链路、由哪些软件层驱动、每一层的代价是什么、出问题时到哪里去看。

它回答的问题是：

> **一次 all_reduce 从调用到完成，数据在 PCIe、NVLink、InfiniBand 上是怎么流动的？为什么有时候是带宽的问题，有时候是延迟的问题？[^q0]**

站在框架的层面看，通信是一行代码：`dist.all_reduce(t)`。它返回得很快，然后在某个时刻"完成"。Profiler 里它是一段 `ncclDevKernel_AllReduce_*` 的时间条；nccl-tests 给它一个 `busbw` 数字；训练日志偶尔告诉你它 timeout 了。这些信息都是真的，但都停在一个没有展开的前提上——**这行代码触发了什么**。

这个系列把这条路径展开。一次跨节点的 all_reduce，数据至少经过下面这些层，每一层都有自己的带宽、延迟和失败方式：

1. **dist.all_reduce(t)**：Python，进入 ProcessGroupNCCL
2. **ncclAllReduce(...)**：NCCL host 侧：选算法、选协议、切 channel、入队
3. **ncclDevKernel_AllReduce_***：NCCL 设备侧：每个 channel 一个 block，按 ring/tree 收发
4. **NVLink / NVSwitch**：节点内：GPU 直接读写对端显存
5. PCIe → NIC → InfiniBand 节点间：proxy 线程驱动 RDMA，GPUDirect 绕开主机内存
6. 对端 NIC → PCIe → GPU 再走一遍反向的路

带宽和延迟是这条路径上两种不同的账。一个 512 MB 的梯度 all_reduce，时间几乎全部花在数据搬运上，看的是链路带宽和算法的带宽效率；一个 decode 阶段几十 KB 的张量并行 all_reduce，时间几乎全部花在同步、握手和 kernel 启动上，带宽多少无关紧要。同一个 API，同一套 NCCL，两种完全不同的瓶颈——分不清这两种账，就分不清什么时候该换算法、什么时候该换硬件、什么时候什么都不用换。

系列贯穿的方法是：**先用代价模型算出理论时间，再用 nccl-tests 和 profiler 测出实际时间，再用拓扑、算法和协议解释差距，再动手缩小差距**。


## 缩写

{% include glossary-table.html series="communication-and-interconnect" %}

## 为什么写这个系列？

### 单卡之外的一切都建立在通信之上

模型一旦放不进一张卡，通信就成了主线而不是配角。数据并行需要 all_reduce 或 reduce_scatter + all_gather 同步梯度；张量并行每一层前向都要一次 all_reduce；流水线并行靠 send/recv 传激活；MoE 靠 all_to_all 分发 token；FSDP 和 ZeRO 每一步都要把分片的参数 all_gather 回来。推理侧同样：张量并行的每一层都有 all_reduce，PD 分离要把 KV cache 从 prefill 节点搬到 decode 节点。

这些通信的**模式**各不相同——消息大小从几十 KB 到几 GB，参与者从 2 张卡到几千张卡，有的在关键路径上、有的可以和计算重叠——但它们的**底座**是同一套：NCCL、NVLink、PCIe、InfiniBand 或 RoCE、RDMA。这一层自成体系，值得独立于训练和推理来学。

### "通信占了 40%"之后呢？

一份 profiler 报告说通信占了迭代时间的 40%，这个数字本身不说明任何事情。可能的原因至少有：

- 消息太小，每次通信的固定开销（延迟）占主导，应该合并（bucket）或换协议；
- 消息够大，但算法带宽效率低，比如在 NVSwitch 机器上跑了不该跑的 Ring；
- 拓扑没有被正确识别，NCCL 走了 PCIe 而不是 NVLink，或者走了主机内存而不是 GPUDirect；
- 网卡与 GPU 不在同一个 PCIe switch 或 NUMA 节点下，跨了 CPU 的 root complex；
- 通信本身很快，但没有和计算重叠，或者重叠被一次不必要的同步打断；
- 某一张卡慢（straggler），所有人都在等它。

每一种原因对应完全不同的处理方式，而区分它们需要知道数据实际走了哪条路、每一段的理论上限是多少。这套判断能力是本系列要建立的。

### NCCL 几乎是黑盒，但它不该是

NCCL 是所有 NVIDIA GPU 上分布式训练和推理的事实标准，它的行为由几十个环境变量控制，源码约几万行 C++ 和 CUDA。大多数人对它的了解止于 `NCCL_DEBUG=INFO` 和几条"据说有用"的环境变量。但它的核心机制并不神秘：拓扑探测、图搜索、算法与协议的选择、channel 的切分、proxy 线程与网络插件——每一个都能在源码里找到对应的文件，都能用日志和 nccl-tests 验证。

读懂 NCCL 的价值不只是调参。它是理解一切上层通信设计的参照：PyTorch 的 ProcessGroupNCCL 为什么要有 watchdog 线程，vLLM 为什么要绕开 NCCL 自己写 all-reduce，为什么同一个 all_reduce 换一台机器就换了算法——答案都在 NCCL 的设计取舍里。

### 现有材料的断层

- **NCCL 官方文档**覆盖了 API 和环境变量，但不讲机制，也不讲为什么；
- **RDMA / InfiniBand 的教材**面向 HPC 与存储网络，不讲 GPU，也不讲 NCCL 如何使用 verbs；
- **PyTorch 分布式文档**讲怎么用 DDP 和 FSDP，把通信当作已经工作的黑盒；
- **论文**（ring all-reduce、double binary tree、NVLink SHARP）给出了算法和硬件的原理，但没有人把它们串成从 API 到链路的一条线；
- **博客与调优帖子**分享环境变量组合，往往缺少"为什么这样设置"以及"什么时候不该这样设置"。

本系列要填的是从"会调 `dist.all_reduce`"到"能说出这次调用的数据走了哪里、为什么是这个耗时、出了问题去哪里看"之间的那段路。


## 适合哪些读者？

### 跑过多卡训练、想弄清通信在做什么的工程师

你用过 DDP 或 FSDP，配过 `NCCL_SOCKET_IFNAME`，见过 `NCCL WARN` 和 `Watchdog caught collective operation timeout`。你想知道的是：**那些环境变量各自控制路径上的哪一段，那个 timeout 背后真正发生了什么**。

### 做推理系统、需要处理张量并行和 PD 分离的工程师

张量并行的 all_reduce 在 decode 阶段是延迟敏感的小消息，PD 分离的 KV 传输是带宽敏感的大块搬运，两者对通信层的要求几乎相反。[《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html)讲前一种，[《推理侧的通信（下）》](/inference-communication-kv-cache-transfer-across-machines.html)讲后一种，[《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)讲专家并行的 all_to_all 与 DeepEP；它们之前的各篇是理解这三篇的基础。

### 负责 GPU 集群网络与调度的平台工程师

你需要决定网卡怎么配、GPU 与 NIC 的亲和怎么绑、RoCE 网络要不要开 PFC 和 ECN、一个任务的 8 张卡放在哪台机器上有区别吗。这些决定的依据全部在[《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》](/hardware-interconnect-pcie-nvlink-and-topology.html)、[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)和[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html)里。

### 准备读或改 NCCL、PyTorch c10d、vLLM 通信层源码的开发者

NCCL 的 `src/`、PyTorch 的 `torch/csrc/distributed/c10d/`、vLLM 的 `vllm/distributed/`，以及[《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)用到的 Megatron-LM `megatron/core/transformer/moe/` 与 DeepEP `csrc/kernels/` 是本系列的源码阅读对象。读完后你应该能读懂它们的主路径，并知道一个新的传输后端或一个新的 all-reduce 实现应该接在哪里。


## 系列的整体主线

一次 all_reduce 的数据从显存出发，要穿过 Python、NCCL 的 host 侧与设备侧、节点内的 NVLink、节点间的 PCIe 与网卡，到对端再反向走一遍回来。这条路径的每一段由哪一篇负责，见下图；路径走完之后，时间到底花在哪里，取决于消息大小落在 α-β 拐点的哪一侧——这就是贯穿全系列的「带宽的账」与「延迟的账」。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一次 all_reduce 的数据路径、各篇的分工与两本账的分界
flowchart TB
    PY["<b>dist.all_reduce(t)（《PyTorch 的通信栈》）</b><br/>• 进 c10d，拿到一个 Work 对象<br/>• 排进 ProcessGroupNCCL 自己的 stream，与计算 stream 用 event 相连"]
    HOST["<b>NCCL host 侧：ncclAllReduce（《NCCL 架构》上、下）</b><br/>• 初始化时看清机器，建好 channel，填好调优表（上）<br/>• 调用时代入消息大小，选算法（Ring、Tree、NVLS）和协议（Simple、LL、LL128）（下）<br/>• 切 channel 并入队：一次 kernel，每 channel 一个 block（下）"]
    DEV["<b>NCCL 设备侧 kernel（《NCCL 架构（下）》）</b><br/>• 每个 block 按自己那条 ring 或 tree 收发<br/>• 数据切成 chunk，边收边归约"]
    NVL["<b>节点内：NVLink 与 NVSwitch（《硬件互联》）</b><br/>• 每 GPU 单向：A100 300 GB/s、H100 450 GB/s<br/>• NVSwitch 让任意两卡全带宽互通<br/>• 没有 NVLink 时退到 PCIe 或主机共享内存"]
    subgraph INTER["节点间：CPU 发起、网卡搬运"]
        PROXY["<b>proxy 线程（《NCCL 架构（下）》）</b><br/>• 常规集合通信的 kernel 不能自己向网卡提交请求<br/>• CPU 线程替它提交、轮询完成"]
        NIC["<b>PCIe 与网卡（《硬件互联》）</b><br/>• x16（16 条 lane）单向：PCIe 4.0 约 32 GB/s、5.0 约 64 GB/s<br/>• GPU 与网卡在同一个 PCIe switch 下最优"]
        IBN["<b>InfiniBand 或 RoCE（《RDMA 与 GPUDirect》）</b><br/>• 单边 RDMA WRITE，对端 CPU 不参与<br/>• 开了 GPUDirect RDMA 网卡直读显存，否则先经主机内存"]
        PROXY --> NIC --> IBN
    end
    PEER["<b>对端与返程（《RDMA 与 GPUDirect》、《NCCL 架构（下）》）</b><br/>• 对端网卡写进显存，kernel 归约后再发下一跳<br/>• 全部 chunk 完成后记 event，计算 stream 等它"]
    ACC["<b>时间花在哪本账上（《集合通信原语与代价模型》）</b><br/>消息大小落在 α-β 拐点的哪一侧"]
    BW["<b>带宽的账</b><br/>• 时间 ≈ 字节数 / 瓶颈链路带宽<br/>• 看算法的带宽效率、协议开销、channel 数<br/>• 手段是换链路、换算法、把小消息合并成大消息<br/>• 推理的 KV cache 跨机传输也算这本账，点对点、用单边 RDMA（《推理侧的通信（下）》）"]
    LAT["<b>延迟的账</b><br/>• 时间 ≈ 每跳延迟 × 跳数<br/>• 看步数、握手次数、kernel 启动、proxy 响应<br/>• 链路带宽再大也不起作用"]
    BYPASS["<b>延迟账逼出来的两条旁路</b><br/>• 节点内小消息：kernel 直接读写对端显存，有 NVSwitch 时一次多播写到所有卡，不经 NCCL（《推理侧的通信（上）》）<br/>• MoE 的 all_to_all：GPU 自己写网卡请求、敲门铃，不经 proxy（《MoE 的通信》）"]
    TOOL["<b>贯穿整条路径的测量与排障（《通信调优与排障》上、下）</b><br/>• 慢：nccl-tests 的 busbw 曲线对上 α-β 的拐点，再用 NCCL_DEBUG 看决策（上）<br/>• 卡住或出错：Flight Recorder 按序号对齐各 rank，找出没到的那个（下）"]
    PY --> HOST --> DEV
    DEV --> NVL
    DEV --> INTER
    NVL --> PEER
    INTER --> PEER
    PEER --> ACC
    ACC -->|"大消息"| BW
    ACC -->|"小消息"| LAT
    BW --> TOOL
    LAT --> BYPASS --> TOOL
```

**说明**：

- **`dist.all_reduce(t)`**：这一行返回得很快，真正的工作排在 ProcessGroupNCCL 自己的 stream 上，与计算 stream 之间只有 event 的顺序约束。「异步到底指什么」「`wait()` 之后能不能改这个 tensor」是框架层的语义问题，与 NCCL 无关。见[《PyTorch 的通信栈》的「stream 语义」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#四stream-语义一次-all_reduce-里谁等谁)。
- **NCCL host 侧**：每种「算法 × 协议」要付多少延迟、能有多少带宽，在 `ncclCommInitRank` 时就按拓扑算好、填成一张调优表；`ncclAllReduce` 把消息大小代进去，取最快的一格。这是整条路径上最关键的一次决策，也是同一份代码在不同机器上选出不同算法的原因。见[《NCCL 架构（上）》的「调优表：给每种组合填延迟和带宽」一章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#九调优表给每种组合填延迟和带宽)与[《NCCL 架构（下）》的「四台机器上的选择」一章](/nccl-architecture-execution-how-one-all-reduce-runs.html#三四台机器上的选择)。
- **NCCL 设备侧 kernel**：一次集合通信是一个 kernel，channel 数就是 block 数，每个 block 在自己那条 ring 或 tree 上边收边归约。见[《NCCL 架构（下）》的「kernel：GPU 怎样执行一步 ring」一章](/nccl-architecture-execution-how-one-all-reduce-runs.html#五kernelgpu-怎样执行一步-ring)。
- **节点内的 NVLink 与 NVSwitch**：节点内带宽比节点间高一个数量级，所以分层算法总是先在节点内收完再出网卡；`nvidia-smi topo -m` 里的等级词就是这段路径的说明书。见[《硬件互联》的「NVLink 与 NVSwitch」一节](/hardware-interconnect-pcie-nvlink-and-topology.html#三nvlink-与-nvswitch)。
- **proxy 线程**：常规集合通信里，GPU kernel 不能自己向网卡提交请求，这件事决定了跨节点通信的延迟下界，也是很多性能问题与 hang 的所在。见[《NCCL 架构（下）》的「proxy：跨机时谁来操作网卡」一章](/nccl-architecture-execution-how-one-all-reduce-runs.html#七proxy跨机时谁来操作网卡)。
- **PCIe、网卡与 InfiniBand**：GPU 与网卡挂在同一个 PCIe switch 下时网卡可以直读显存，跨 root complex 时数据要先落一趟主机内存——拷贝次数、PCIe 链路和带宽上限因此完全不同。见[《RDMA 与 GPUDirect》的「GPUDirect RDMA」一节](/rdma-and-gpudirect.html#八gpudirect-rdma)。
- **对端与返程**：集合通信没有「发完就算完」，对端收完要归约、再发下一跳，整条路径上最慢的那一段决定全局。见[《NCCL 架构（下）》的「kernel：GPU 怎样执行一步 ring」一章](/nccl-architecture-execution-how-one-all-reduce-runs.html#五kernelgpu-怎样执行一步-ring)。
- **两本账**：同一个 API，大消息看字节数除以带宽，小消息看跳数乘以每跳延迟；分不清这两本账，就分不清什么时候该换算法、什么时候该换硬件、什么时候什么都不用换。见[《集合通信原语与代价模型》的「α-β 模型」一节](/collective-communication-primitives-and-cost-model.html#二α-β-模型)。
- **两条旁路**：延迟的账被逼到极致时，上层会绕开这条主路——推理的张量并行直接读写对端显存，有 NVSwitch 时连握手也省掉；MoE 的 all_to_all 让 warp 自己敲网卡的 doorbell。见《推理侧的通信（上）》的[「custom all-reduce」](/inference-communication-small-all-reduce-bypassing-nccl.html#三custom-all-reduce直接读对端显存)与[「让 NVSwitch 帮忙」](/inference-communication-small-all-reduce-bypassing-nccl.html#四让-nvswitch-帮忙多播和交换机求和)两章、[《MoE 的通信》的「逐份直写」一章](/moe-communication-all-to-all-deepep-and-gpu-initiated.html#五逐份直写deepep-的-low-latency-kernel)。
- **测量与排障**：这条路径上每一段都有对应的量法，从 `nvidia-smi topo -m` 到 `ib_write_bw` 到 nccl-tests 到 Flight Recorder。慢从下往上查，见[《通信调优与排障（上）》的「慢」的判别树](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html#八慢的判别树)；卡住从上往下查，见[《通信调优与排障（下）》的「判别树与一小时流程」一章](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html#八判别树与一小时流程)。

> [!NOTE] Java 经验参照：CompletableFuture 与 Work
> `dist.all_reduce(t, async_op=True)` 返回一个 `Work`，很像 `CompletableFuture`：提交之后立刻返回，拿到的是一张凭据，`wait()` 对应 `get()`。对得上的是「提交与完成分离」，也对得上「不去取结果就不知道有没有出错」——集合通信的错误同样要到 `wait()` 或 watchdog 才暴露。对不上的是 `wait()` 的含义：`CompletableFuture.get()` 阻塞的是调用它的那个 Java 线程，而 `Work.wait()` 默认不阻塞 CPU，它只是让当前 CUDA stream 上后续的 kernel 排在这次通信之后，CPU 立刻往下跑。所以「`wait()` 返回了」不等于「数据到了」，只等于「之后用这块数据的 kernel 不会提前跑」。

正文按"从抽象代价到物理链路，再回到软件栈"的顺序推进：

1. [《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html) —— 建立分析框架：α-β 模型，ring、tree 与 halving-doubling 的推导
2. [《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》](/hardware-interconnect-pcie-nvlink-and-topology.html) —— PCIe、NVLink、NVSwitch、IB/RoCE 的拓扑与带宽，NUMA 与亲和
3. [《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html) —— 绕过 CPU 和主机内存的数据通路
4. [《NCCL 架构（上）》](/nccl-architecture-initialization-topology-channels-and-tuning-table.html) —— 初始化：看清机器，建好 channel 和调优表
5. [《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html) —— 执行：一次 all_reduce 怎样选算法、搬数据
6. [《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html) —— ProcessGroupNCCL、stream 与 event、异步与重叠
7. [《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html) —— 慢：用 nccl-tests 的曲线找出慢在哪一层，该改哪个参数
8. [《通信调优与排障（下）》](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html) —— 卡住与出错：用 Flight Recorder 找出没到的 rank
9. [《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html) —— 小消息 all_reduce 为什么绕开 NCCL，一次调用由哪个后端做
10. [《推理侧的通信（下）》](/inference-communication-kv-cache-transfer-across-machines.html) —— KV cache 怎样跨机传输（NIXL / UCX / Mooncake）
11. [《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html) —— all_to_all 的账、DeepEP 的两种 kernel、GPU 发起的 RDMA 与 NCCL GIN

分成上、下的三组，各按一条界线分开：《NCCL 架构》按初始化与执行，《通信调优与排障》按慢与卡住、出错，《推理侧的通信》按机器内的小消息与跨机的大块数据。

三条交织的线索：

- 代价线：α-β 模型 → 链路带宽与延迟 → 算法带宽效率 → 协议开销 → 实测曲线 → 小消息与大消息的两种账
- 路径线：NVLink / PCIe / IB → RDMA verbs → NCCL transport → ProcessGroupNCCL → vLLM 通信后端 → DeepEP 的 GPU 发起 RDMA
- 排障线：nvidia-smi topo → ibstat / ib_write_bw → NCCL_DEBUG → Flight Recorder → 决策树

前三篇建立"硬件能做到什么"的上限，《NCCL 架构》讲 NCCL 如何逼近这个上限，《PyTorch 的通信栈》讲框架如何使用 NCCL 而不浪费它，《通信调优与排障》把前面这些变成可操作的测量与排障方法，《推理侧的通信》把这套方法用到推理的两个特殊场景上，《MoE 的通信》用到 MoE 的 all_to_all 上——它是训练与推理共有、也是最重的一种通信；最后的[《系列总结与通关自测》](/communication-and-interconnect-series-recap-and-self-test.html)检验各篇能不能连起来用。

每一篇都有同样的四段结构：

- **算一算**：用代价模型给出这一层的理论上限：这段路径最快多久、最多多少字节每秒
- **看一看**：读源码或日志，弄清这一层实际怎么做决定：拓扑文件、NCCL 日志、c10d 的 C++
- **测一测**：用工具测出实际数字：nvbandwidth、ib_write_bw、nccl-tests、profiler
- **比一比**：解释理论与实测的差距，给出这一层的排障检查项

"两种账"的区分会贯穿每一篇。带宽的账看链路速率、算法的带宽效率、协议开销；延迟的账看步数、握手次数、kernel 启动、proxy 线程的响应。同一个问题在两本账上的答案往往相反——比如更多 channel 提高带宽却增加小消息的延迟，Tree 减少延迟却在某些拓扑上损失带宽——本系列会在每一处选择上把两本账都算一遍。

路径上流动的不只有张量。一次集合通信跑起来时，communicator、channel、ring 结构、proxy 线程、注册过的内存、QP、stream 与 event、`Work` 对象各有各的创建者和寿命，混在一起就说不清「这一步到底是谁在动什么」：

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 | 哪一篇 |
|---|---|---|---|---|---|
| `ncclComm`（communicator） | 每个 rank 自己调 `ncclCommInitRank`；PyTorch 里由 ProcessGroupNCCL 在建组时创建 | host 进程里的句柄，背后同时有 host 元数据与设备端状态 | 到 `ncclCommDestroy` 或 `ncclCommAbort` | 只有本进程；同一组 rank 靠同一个 `ncclUniqueId` 配成一个 comm | [《NCCL 架构（上）》](/nccl-architecture-initialization-topology-channels-and-tuning-table.html)<br/>[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html) |
| channel | communicator 初始化时由图搜索与建连阶段产生，条数上限是源码里的 `MAXCHANNELS`（64） | host 侧元数据，加两端的收发 buffer，buffer 大小由 `NCCL_BUFFSIZE` 定 | 与 communicator 同寿 | communicator 内部；kernel 按自己的 block 号取一条 | [《NCCL 架构（上）》](/nccl-architecture-initialization-topology-channels-and-tuning-table.html) |
| ring 与 tree 结构 | `src/graph/search.cc` 在探测出的拓扑上搜出来 | host 侧的 graph，随 kernel 参数下发到设备 | 与 communicator 同寿 | `NCCL_GRAPH_DUMP_FILE` 可以导出来看 | [《NCCL 架构（上）》](/nccl-architecture-initialization-topology-channels-and-tuning-table.html) |
| proxy 线程 | NCCL 在 communicator 建立时起的 CPU 线程（`src/proxy.cc` 的 `ncclProxyProgress`） | host | 与 communicator 同寿 | 用户 API 里没有它，只在日志、调试器的栈和 CPU 占用里看得到 | [《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html)<br/>[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html) |
| 注册内存 MR 与 rkey | net transport 第一次用到某段 buffer 时调 `ibv_reg_mr` | 网卡的地址翻译表，句柄在 host | 按页对齐进该网卡的 MR cache 并计引用，归零才真的注销 | 本端用句柄；拿到 rkey 的对端网卡可以直接写这段内存 | [《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html) |
| QP 与 CQ | 建连时成对创建，每条连接每张网卡的 QP 数由 `NCCL_IB_QPS_PER_CONNECTION` 决定（默认 1） | 网卡，控制块在 host | 与这条连接同寿 | 只有这一对端点 | [《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html) |
| NCCL 的内部 stream 与 event | 每个 ProcessGroupNCCL 从 PyTorch 的 stream 池里取一条（`internal_stream_`），再建一个 event（`dependency_event_`） | host 侧的 CUDA 对象，排的是设备上的次序 | event 与进程组同寿；stream 属于进程级的池，不销毁 | 用户拿不到这条 stream，只能通过 `Work` 上的 event 与它建立顺序 | [《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html) |
| `Work`（`WorkNCCL`） | 每次集合通信由 ProcessGroupNCCL 创建并返回 | host 侧的 C++ 对象，里面是起止两个 CUDA event | 用户手上那份到引用归零；`WorkNCCLQueue` 里另有一份，完成后由 watchdog 或下一次集合通信取走 | 调用方与 watchdog 线程 | [《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)<br/>[《通信调优与排障（下）》](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html) |
| custom all-reduce 的 IPC buffer | 每个 rank 自己 `cudaMalloc`，再交换 `cudaIpcGetMemHandle` 拿到的句柄 | 显存；对端用 `cudaIpcOpenMemHandle` 映射进自己的地址空间 | 与推理实例同寿、地址固定，捕获进 CUDA Graph 前要先注册 | 同一节点、同一 TP 组的所有 rank | [《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html) |
| DeepEP（V1）的 `Buffer` | 建 `Buffer` 时一次性分配：NVLink 侧交换 IPC 句柄，RDMA 侧开一块 NVSHMEM 对称堆 | 显存，两块 buffer 在同一个对象里 | 与模型实例同寿，按最坏情况预留接收槽位 | 本 EP 组的所有 rank 看到同一个对称地址 | [《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html) |

Table: 本系列反复出现的对象：谁创建、活在哪一侧、活多久、谁能看见


## 章节结构与分章导读

### 0. 前置篇：机器、操作系统、GPU 与网络

正文默认读者熟悉单机和网络的一层基础：网卡怎样做 DMA、进程的虚拟地址怎样变成物理地址、kernel 的 block 落在哪里、一条 TCP 消息经过哪些地方。四篇前置篇各跟着一个对象走一遍，把这一层讲清楚；熟悉的可以跳过，读正文时遇到不熟的概念回来查。

- [《机器：一台 GPU 服务器里的部件怎样协作》](/gpu-server-how-the-parts-work-together.html)跟着 CPU 和一块设备打交道的先后：机箱里的部件和连线、NUMA、PCIe 枚举与 BAR、DMA 与描述符环、中断与轮询、驱动与 `/sys`。核心问题：

  > **网卡怎样知道要发的数据在哪，发完了又怎样告诉 CPU？[^q1]**

- [《操作系统：一个 rank 从启动到退出》](/os-following-a-rank-from-launch-to-exit.html)跟着一个 rank 进程的一生：进程与线程、虚拟内存与页表、锁页内存与 IOMMU、共享内存与传 fd、调度与亲和、线程间的同步与内存序、超时与信号、容器。核心问题：

  > **网卡要读一块 buffer，为什么必须先把它锁住、注册？[^q2]**

- [《GPU：一个通信 kernel 从发起到完成》](/gpu-following-a-communication-kernel-from-launch-to-completion.html)跟着一个通信 kernel：stream 与 event、block 驻留在 SM 上、各级存储与统一地址空间、跨卡跨进程映射显存、flag 交接与 GPU 的内存模型、Xid 与卡住的 kernel。核心问题：

  > **为什么多开一个 NCCL channel，同时跑着的 GEMM 就可能变慢？[^q3]**

- [《网络：一条 TCP 消息从发出到收到》](/network-following-a-tcp-message-from-send-to-recv.html)跟着一条 TCP 消息：socket 与三次握手、路由表与 `NCCL_SOCKET_IFNAME`、发送缓冲区与 TCP 的重传和窗口、描述符环与卸载、以太网帧与交换机排队、中断与 NAPI，以及 RDMA 拿掉了其中哪几段。核心问题：

  > **TCP 走一个来回要几十微秒，时间花在哪里，RDMA 省掉的是哪几段？[^q4]**

### 1. 集合通信原语与代价模型：α-β 模型与 ring all-reduce

[《集合通信原语与代价模型：α-β 模型与 ring all-reduce》](/collective-communication-primitives-and-cost-model.html)不碰任何硬件和 NCCL，只建立整个系列的分析框架：**给定 n 个参与者、S 字节的数据、一条带宽为 β、延迟为 α 的链路，一次集合通信理论上最快需要多久？**

这一篇会覆盖：

- 集合通信原语：
  - 定义与语义：broadcast、reduce、all_reduce、all_gather、reduce_scatter、all_to_all、scatter/gather、send/recv；
  - 组合关系：all_reduce = reduce_scatter + all_gather；
- 训练和推理各自需要哪些原语：数据并行的梯度 all_reduce、FSDP 的 all_gather / reduce_scatter、张量并行的 all_reduce、流水线的 send/recv、MoE 的 all_to_all、PD 分离的点对点 KV 传输；
- α-β 模型（Hockney 模型）：
  - 一条消息的传输时间 $$T = \alpha + S/\beta$$，α 是延迟（固定开销），β 是带宽；
  - 两项在什么消息大小下相等，这个拐点决定了"延迟主导"还是"带宽主导"；
- ring all-reduce 的推导：
  - reduce_scatter 与 all_gather 各 $$n-1$$ 步，每步每个 rank 收发 $$S/n$$ 字节，总时间

    $$
    T_{\text{ring}} = 2(n-1)\,\alpha + \frac{2(n-1)}{n}\cdot\frac{S}{\beta}
    $$

  - 带宽项随 n 增大趋于 $$2S/\beta$$，与参与者数量无关，这是 ring 在大消息上最优的原因；
  - 延迟项随 n 线性增长，这是 ring 在小消息、大规模上失败的原因；
  - 每个 rank 实际收发的字节数是 $$\frac{2(n-1)}{n} S$$，这个系数后面会反复出现；
- tree all-reduce：延迟 $$O(\log n)$$，朴素二叉树的带宽只有一半，double binary tree 如何用两棵互补的树把带宽补回来；recursive halving-doubling 如何用每步换对端做到两本账都接近最优；
- algbw 与 busbw：nccl-tests 报告的两个带宽，前者是 $$S/T$$，后者对 all_reduce 乘上 $$2(n-1)/n$$ 校正为"链路实际承载的流量"，为什么只有 busbw 才能和硬件带宽直接比较；
- 分层与多级：节点内快、节点间慢时，两级算法的代价怎么算；
- 消息大小的谱：从 decode 阶段几十 KB 的 TP all_reduce，到几百 MB 的梯度 bucket，到几 GB 的 KV cache 传输，各落在 α-β 模型的哪一段。

核心问题是：

> **8 张卡做一次 1 GB 的 all_reduce，链路单向 25 GB/s，ring 算法理论上要多久？改成 64 KB 呢？这两个数字为什么分别对带宽和延迟敏感？[^q5]**

实践：写一个几十行的代价模型脚本，输入 n、S、α、β 和算法，输出理论时间与 busbw；后面每一篇的实测数字都要和它比。

### 2. 硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑

[《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》](/hardware-interconnect-pcie-nvlink-and-topology.html)给《集合通信原语与代价模型》的 α 和 β 填上真实数字。一台 8 卡服务器内部和一个多机集群之间，有哪些链路、各自多快、GPU 到 GPU 的路径怎么选，这些决定了通信的物理上限。

这一篇会覆盖：

- PCIe：
  - x16（16 条 lane）的单向理论带宽：PCIe 3.0 约 16 GB/s、4.0 约 32 GB/s、5.0 约 64 GB/s；
  - **大块连续传输**时通常能到理论值的 80–90%，小包 DMA 远低于此；
  - root complex、PCIe switch、P2P 事务；
  - 为什么跨 root complex 的 P2P 可能慢甚至不可用；
- NVLink 与 NVSwitch：
  - 每 GPU 的单向总带宽：A100 第三代 12 条链路 300 GB/s、H100 第四代 18 条链路 450 GB/s、Blackwell 第五代 18 条链路 900 GB/s；
  - 厂商标称的 600 GB/s、900 GB/s、1.8 TB/s 是双向合计，是上面数字的两倍；
  - NVSwitch 让节点内任意两卡全带宽互通；
  - NVLink 上的 all_reduce 到多大的消息才跑满带宽；
- 网卡与网络：
  - InfiniBand 各代端口的单向带宽：HDR 25 GB/s、NDR 50 GB/s（网络按比特标速率，规格名分别是 200 Gb/s、400 Gb/s）；
  - RoCE v2 在以太网上承载 RDMA，需要 PFC / ECN 保证无损；
  - 一台 8 卡 H100 服务器通常配 8 张 NDR 网卡，每卡一张，为什么是这个比例；
- 拓扑的读法：
  - `nvidia-smi topo -m` 输出的矩阵与 `NV#` / `PIX` / `PXB` / `PHB` / `NODE` / `SYS` 六个等级各自的含义；
  - `lspci -tv` 看 PCIe 树；
  - `nvidia-smi topo -mp` 看 GPU 与 NIC 的亲和；
- NUMA 与亲和性：
  - CPU socket、内存节点、PCIe 设备的归属；
  - 进程绑核（`numactl`）为什么会影响通信性能；
  - NCCL 如何读取并使用亲和信息，`NCCL_IGNORE_CPU_AFFINITY` 在什么情况下需要；
- 主机内存在路径上的位置：pinned memory、staging buffer，什么时候数据必须经过主机内存，什么时候可以绕过；
- 集群级拓扑：fat-tree、rail-optimized 设计，为什么同一个 rail 上的 GPU 通信更快，这对任务调度意味着什么；
- 测带宽的工具：`nvbandwidth`、`p2pBandwidthLatencyTest`、`ib_write_bw` / `ib_read_bw`（perftest），各测哪一段。

核心问题是：

> **`nvidia-smi topo -m` 里 GPU0 到 GPU1 是 `NV12`、到 NIC0 是 `PIX`、到 NIC4 是 `SYS`。这三个词各自意味着什么带宽和什么路径？为什么 NCCL 会为 GPU0 选 NIC0 而不是 NIC4？[^q6]**

实践：写一个脚本解析 `nvidia-smi topo -m`、`lspci` 和 `/sys/bus/pci/devices/*/numa_node`，画出本机的 GPU–PCIe switch–NIC–NUMA 拓扑图，并用 `nvbandwidth` 与 `ib_write_bw` 测出每段链路的实际带宽，填入《集合通信原语与代价模型》里的代价模型。

### 3. RDMA 与 GPUDirect：绕过 CPU 和主机内存的数据通路

[《RDMA 与 GPUDirect：绕过 CPU 和主机内存的数据通路》](/rdma-and-gpudirect.html)讲节点间通信的软件基础。TCP/IP 的路径上有内核协议栈、多次拷贝和 CPU 参与，跑不满一张 NDR 网卡的 50 GB/s；RDMA 让网卡直接读写应用内存，GPUDirect RDMA 让它直接读写显存。这一篇讲这两件事怎么工作、怎么用、怎么坏。

这一篇会覆盖：

- 为什么需要 RDMA：
  - 内核旁路（kernel bypass）、零拷贝、CPU 卸载；
  - TCP 路径与 RDMA 路径的对比；
- verbs 编程模型：device、Protection Domain、Memory Region 注册（`ibv_reg_mr`）、Queue Pair（RC / UC / UD）、Completion Queue、Work Request 与 Work Completion；
- 两类操作：
  - 单边的 RDMA WRITE / READ（对端 CPU 不参与）与双边的 SEND / RECV；
  - NCCL 为什么主要用 RDMA WRITE；
- 连接建立：QP 状态机、需要交换的信息（QPN、LID / GID、rkey、地址），带外交换用 TCP 还是 `rdma_cm`；
- InfiniBand 与 RoCE v2 的差别：
  - 链路层、寻址（LID vs GID）、拥塞控制（信用机制 vs PFC + ECN / DCQCN）；
  - RoCE 上 `NCCL_IB_GID_INDEX` 为什么经常需要手工指定；
  - 一条大流怎样用上多条路径：多 QP、自适应路由与 MRC；
- 内存注册的代价：pin 页、建立地址翻译，为什么注册慢、注册多少、注册缓存（MR cache）为什么存在；
- GPUDirect RDMA：
  - 让网卡 DMA 直接访问显存，需要 `nvidia-peermem` 内核模块（或 DMA-BUF 路径）；
  - PCIe 拓扑对它的限制：GPU 和 NIC 在同一 PCIe switch 下最优，跨 root complex 可能不可用或很慢；
- GDRCopy：用 CPU 直接读写显存映射的小数据，NCCL 用它降低小消息延迟；
- GPUDirect 家族的其余成员：GPUDirect P2P（节点内 GPU 互访）、GPUDirect Storage（NVMe 直读显存）；
- 诊断工具：
  - `ibstat`、`ibv_devinfo`、`show_gids`、`rdma link`；
  - `ib_write_bw` 加 `--use_cuda` 测 GPUDirect 路径；
  - `lsmod | grep peermem`。

核心问题是：

> **一段显存里的数据要发到另一台机器的显存，走 TCP、走 RDMA 不开 GPUDirect、走 RDMA 开 GPUDirect，分别经过几次拷贝、经过哪些 PCIe 链路？各自的带宽上限是多少？[^q7]**

实践：用 `libibverbs` 写一个最小的 RDMA WRITE 程序（约两三百行 C），两台机器之间传一块 buffer；然后把 buffer 换成 `cudaMalloc` 的显存，验证 GPUDirect RDMA 路径；用 `ib_write_bw` 对照带宽，并观察 GPU 与 NIC 亲和不同时的差距。

### 4. NCCL 架构（上）：初始化

[《NCCL 架构（上）》](/nccl-architecture-initialization-topology-channels-and-tuning-table.html)与下篇是全系列的中心，合起来沿着一次 `ncclAllReduce` 从初始化到 kernel 结束的完整路径，讲 NCCL 如何把前三篇的硬件能力组织成一次集合通信。两篇按 NCCL 自己的两个阶段分开：上篇是 `ncclCommInitRank`，每个 communicator 只做一次，跟消息大小无关；下篇是 `ncclAllReduce`，每次调用都走一遍：

| 阶段 | 步骤 | 做什么 | 源码文件 |
|---|---|---|---|
| `ncclCommInitRank` | bootstrap | TCP 交换地址，所有 rank 互相认识 | `src/bootstrap.cc` |
| ^^ | topo detect | 读 `/sys` 与 NVML，建出 GPU / NIC / PCIe / CPU 的树 | `src/graph/xml.cc`<br/>`src/graph/topo.cc` |
| ^^ | paths | 算出任意两设备间的路径类型与带宽 | `src/graph/paths.cc` |
| ^^ | search | 在拓扑上搜出若干条 ring 与 tree | `src/graph/search.cc`<br/>`src/graph/rings.cc`<br/>`src/graph/trees.cc` |
| ^^ | connect | 为每个 channel 选 transport（P2P / SHM / NET 等）；连接到第一次用时才建 | `src/transport/*.cc`<br/>`src/graph/connect.cc` |
| ^^ | tuning | 为每种算法 × 协议估算延迟和带宽，填成调优表 | `src/tuning/cost_model.cc`<br/>`src/tuning/{ring,tree,nvls}.cc` |
| `ncclAllReduce` | enqueue | 把消息大小代进调优表，选算法与协议，切 channel，准备 kernel 参数 | `src/enqueue/enqueue.cc` |
| ^^ | launch | 一个 kernel，nChannels 个 block，各跑一条 ring 或 tree | `src/device/all_reduce.h`<br/>`src/device/primitives.h` |
| ^^ | proxy | CPU 线程替 GPU 提交与轮询网络请求（跨机时） | `src/proxy.cc` |

Table: 一次 ncclAllReduce 的完整路径与对应源码文件

这一篇会覆盖：

- bootstrap：
  - `ncclGetUniqueId` 给出 rank 0 的地址，各 rank 连成一个 TCP 环（`NCCL_SOCKET_IFNAME` 控制走哪张网卡）；
  - 两次 AllGather：先交换身份，再交换搜索结果，取一致的值；
- 拓扑探测与路径：
  - 从 `/sys` 和 NVML 读出 GPU、NIC、PCIe switch、CPU 的树，`NCCL_TOPO_DUMP_FILE` 把它导出来看；
  - 任意两个设备之间的带宽取沿途最小、类型取沿途最差，以及它们在内存里的样子；
  - `NCCL_P2P_LEVEL`、`NCCL_NET_GDR_LEVEL` 用与 `nvidia-smi topo` 相近的等级词控制某种路径最多能跨多远；
  - PXN：借邻居的网卡；
- 图搜索：
  - 链路上能同时放下几条 ring 和 tree，目标是最大化带宽；
  - 怎样把每台机器的一段接成全局的 ring 与 double binary tree，`NCCL_GRAPH_DUMP_FILE` 把结果导出来看；
- channel 与连接：
  - 一条 ring 变成一条 channel：环上的邻居、到邻居的连接、执行它的一个 block；
  - 三种 transport（P2P、SHM、NET），一条连接里的 buffer、`tail`、`head`，一块 buffer 怎样分成 8 个 slot；
  - channel 数怎样定、多了有什么代价，`NCCL_MIN_NCHANNELS` / `NCCL_MAX_NCHANNELS`；
- 候选与调优表：
  - 七种算法：Ring、Tree、NVLS、NVLSTree（借助 NVSwitch 归约）、CollNetDirect / CollNetChain（借助 IB SHARP 在网络中归约）、PAT；哪些组合会被禁用；
  - 每种组合填一对延迟和带宽，跟消息大小无关，所以能提前算好；
- 读初始化日志，改拓扑文件看结果怎样变。

核心问题是：

> **一个进程刚启动时，只知道自己是几号 rank。NCCL 怎样知道机器里有哪些路、同时能走几条？准备好的 channel 和连接，在内存里到底是什么？还不知道要传多大的数据，NCCL 怎么就能提前给每种算法估好时间？[^q8]**

实践：用 `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,TUNING` 启动一次，逐段解读日志里的拓扑、ring/tree 结构与 channel 数，与《硬件互联》的理论预测对照；导出 `NCCL_TOPO_DUMP_FILE` 和 `NCCL_GRAPH_DUMP_FILE`，改写拓扑文件观察 NCCL 的决策如何变化。

### 5. NCCL 架构（下）：执行

[《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html)从一次 `ncclAllReduce` 调用开始，看上篇准备好的 channel、连接和调优表怎样被用起来，直到数据写进对端显存。

这一篇会覆盖：

- 查表：
  - 把消息大小代进 $$T = \text{lat} + S / (1000 \times \text{bw})$$，取最快的组合，两种组合在哪里换手；
  - 怎样干预：`NCCL_ALGO`、`NCCL_PROTO` 与 tuner 插件；
- 四台机器上的选择：带 NVSwitch 的单机、NVLink 直连的单机、纯 PCIe 的单机、32 台机器，以及强行 Ring 各慢多少；
- 入队与切分：`ncclAllReduce` 只入队，group 结束才启动；1 MB 按 channel、按 rank 切成 16 KiB 一块，一步搬一块；
- kernel：一步 ring 是收、累加、发，14 步拼成一次 all_reduce；send 和 recv 为什么要放进同一个 group；
- 三种协议，区别在对端怎样知道数据到了：
  - Simple：写完一整块、过一次内存屏障，再加计数器；带宽最高、延迟最高；
  - LL：8 字节数据搭 8 字节标记，一次 16 字节原子写，无需屏障，带宽效率 50%、延迟最低；
  - LL128：128 字节里 120 字节数据、效率约 94%，依赖 NVLink 的写顺序保证；
  - 这两个百分比是**线格式的带宽效率**——线上每搬一个字节里有多少是有效数据，由 8/16 与 120/128 直接算出，与消息大小和机型都无关；
- proxy：
  - 常规集合通信里 GPU kernel 不能直接驱动网卡，CPU 线程按工作单替它提交请求、轮询完成；
  - 三个游标怎样推进，proxy 停了会有什么表现——这条 CPU–GPU 协作路径是很多性能问题和 hang 的源头；
- 读执行日志：连接行与选择行，用脚本核对选择是否符合调优表。

核心问题是：

> **同一个 all_reduce，在带 NVSwitch 的单机、只有 NVLink 直连的单机、只有 PCIe 的单机、32 台机器上，NCCL 选的算法和协议各不相同。它根据什么选？如果设 `NCCL_ALGO=Ring` 不让它选，要付出什么代价？选好之后，1 MB 数据怎样切开、由谁搬给下一张卡，对端又怎样知道数据已经写完？[^q9]**

实践：写一个日志解析脚本，提取每次集合通信选了什么算法、协议和几条 channel，与《集合通信原语与代价模型》的预测、与上篇的调优表对照。

### 6. PyTorch 的通信栈：ProcessGroupNCCL、stream 语义与计算通信重叠

[《PyTorch 的通信栈：ProcessGroupNCCL、stream 语义与计算通信重叠》](/pytorch-communication-stack-processgroupnccl-and-streams.html)向上一层，讲 PyTorch 如何使用 NCCL。这一篇只讲通信层的视角：一次 `dist.all_reduce` 在 c10d 里经过了什么、NCCL kernel 在哪条 stream 上、"异步"到底意味着什么、重叠为什么会失效。并行策略本身（DDP 的 bucket 划分、FSDP 的分片规则）不在范围内。

这一篇会覆盖：

- c10d 的分层：
  - Python 的 `torch.distributed.distributed_c10d` → C++ 的 `ProcessGroup` / `Backend` → `ProcessGroupNCCL`；
  - Store（TCPStore）承担 rendezvous 与 `ncclUniqueId` 的分发；
- ProcessGroupNCCL 的对象模型：
  - 每个组一个 communicator、一条内部 stream，每次集合通信返回一个 `WorkNCCL`，上面记录了起止 CUDA event；
  - communicator 在建组时创建，以及 `ncclCommInitRankConfig` 的非阻塞初始化；
- stream 语义：
  - 先讲清 stream 与 event 是什么、怎样排先后；
  - `async_op=True` 时 NCCL 操作在 ProcessGroupNCCL 自己的内部 stream 上执行，与当前计算 stream 通过 event 建立依赖（`async_op=False` 则直接在当前 stream 上发起，Python 侧返回 `None`）；
  - `work.wait()` 是 stream 级等待，不阻塞 CPU；
  - 什么时候才真的阻塞 CPU；
- 输入 tensor 的生命周期：为什么不用 `recordStream`、改用 `InputTensorShelf` 多持有一份引用，Caching Allocator 与跨 stream 使用的冲突；
- `async_op=True` 与重叠：
  - 通信 kernel 与计算 kernel 在不同 stream 上并发的条件：SM 资源、`NCCL_NTHREADS`、`TORCH_NCCL_HIGH_PRIORITY`；
  - 重叠被打断的常见原因：隐式同步、`.item()`、显存分配触发的 `cudaFree`；
- 合并（coalescing）：DDP 的 bucket 为什么能把延迟主导的小消息变成带宽主导的大消息；`_coalescing_manager` 为什么省不掉 kernel launch；
- 函数式集合通信：`torch.distributed.functional_collectives` 让通信成为可编译的算子，`wait_tensor` 的语义，`torch.compile` 如何对通信做重排；
- 错误处理与超时：
  - 两个开关：`TORCH_NCCL_ASYNC_ERROR_HANDLING`、`TORCH_NCCL_BLOCKING_WAIT`；
  - watchdog 线程如何检测 timeout，检测到之后做什么（写 Flight Recorder、等 15 s、终止本进程）；
  - 出错时各 rank 不互相通知，哪些 rank 会留下 dump；
- 与 NCCL 之外后端的对照：Gloo（CPU）、UCC、以及 vLLM 用 ctypes 直接调用 NCCL 的 PyNccl 为什么绕开 ProcessGroupNCCL；
- 对称内存（`torch/csrc/distributed/c10d/symm_mem/`）：让 GPU 直接读写对端显存的低延迟通信原语，它和 NCCL 的关系。

核心问题是：

> **`work = dist.all_reduce(t, async_op=True)` 返回时，通信开始了吗？`work.wait()` 返回时，通信完成了吗？在此期间修改 `t` 会发生什么？[^q10]**

实践：写一个 micro-benchmark，在两条 stream 上让一个 GEMM 与一个 all_reduce 重叠，用 `torch.profiler` 的 trace 验证重叠是否真的发生；逐一引入 `.item()`、显存碎片、不当的 `wait()` 位置，观察重叠如何消失。

### 7. 通信调优与排障（上）：慢

[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html)与下篇把前面各篇变成一套可操作的方法。通信出问题只有三种现象：慢、卡住、结果不对，它们从同一条路径的两头查起。慢从下往上：先看硬件的上限，再看 NCCL 拿到多少，最后看框架有没有浪费，这是上篇；卡住和出错从上往下：先看各 rank 的调用是否一致，再看环境，这是下篇。

| 现象 | 具体形状 | 先查什么 |
|---|---|---|
| 慢 | 大消息 busbw 低 | `nvidia-smi topo -m` 的等级<br/>`NCCL_DEBUG` 日志里的 transport<br/>GDR 是否生效<br/>channel 数 |
| ^^ | 小消息延迟高 | 协议与算法<br/>是否跨 NUMA<br/>proxy 线程被抢占<br/>框架侧没有合并 |
| ^^ | 多机远差于单机 | 网卡亲和<br/>`NCCL_IB_HCA`<br/>是否回落到 Socket<br/>RoCE 的 PFC / ECN |
| 卡住 | 所有 rank 停在同一处 | 网络或某个 rank 崩溃：`dmesg`<br/>`ibstat`<br/>进程是否还在 |
| ^^ | 各 rank 停在不同处 | 调用不一致：Flight Recorder 对齐序号<br/>`py-spy` 看栈 |
| ^^ | 只有部分 rank 停 | send / recv 不配对<br/>多 communicator 交叉等待 |
| 错 | 结果不稳定 | 浮点归约顺序<br/>算法差异<br/>数据竞争（多 stream 未同步） |
| ^^ | 出现 NaN | `TORCH_DIST_NAN_CHECK` 定位首次出现的 rank 与操作 |

Table: 从现象到检查项的排障决策树

这一篇会覆盖：

- nccl-tests 的用法：
  - `all_reduce_perf` 等各原语的测试程序；
  - `-b` / `-e` / `-f` 扫描消息大小，`-g` 每进程 GPU 数，`-n` / `-w` 迭代与预热，`-c` 校验结果；
  - 三种启动方式：单进程多卡、MPI 多进程，以及不装 MPI、用环境变量（例如 torchrun 设的那些）告诉它 rank 与地址；
- 带宽曲线的读法：
  - 以消息大小为横轴、busbw 为纵轴：左端是延迟主导（看 α），右端的平台是带宽主导（看 β）；
  - 拐点位置与[《集合通信原语与代价模型》的「α-β 模型」一节](/collective-communication-primitives-and-cost-model.html#二α-β-模型)对照；
  - 机器内与跨机各一组参考线，跨机时 α 与 β 怎样取、busbw 的上限为什么是整节点网卡之和；
- 常见异常形状：
  - 右端上不去：链路没走对、NVLS 或 GDR 没开、channel 太少；
  - 左端时间偏长：协议选错、跨了 NUMA、proxy 被抢占；
  - 中段有凹陷：算法切换点选得不好；
  - 多机比单机慢很多：网卡亲和、`NCCL_IB_HCA` 没限定、走了 Socket；
- 日志：
  - 先找哪八行；
  - `NCCL_DEBUG=WARN` 是生产默认、`INFO` 看决策、`TRACE` 看每次调用；
  - `NCCL_DEBUG_SUBSYS` 按子系统过滤，`NCCL_DEBUG_FILE` 按 rank 分文件；
- 调优参数按它们作用的层分组，以及哪些应该动、哪些几乎永远不该动：
  - 算法与协议：`NCCL_ALGO`、`NCCL_PROTO`；
  - 并行度：`NCCL_MIN_NCHANNELS`、`NCCL_MAX_NCHANNELS`、`NCCL_NTHREADS`；
  - channel buffer：`NCCL_BUFFSIZE`；
  - 路径选择：`NCCL_P2P_LEVEL`、`NCCL_NET_GDR_LEVEL`、`NCCL_P2P_DISABLE`、`NCCL_SHM_DISABLE`；
  - 网络：`NCCL_IB_HCA`、`NCCL_IB_GID_INDEX`、`NCCL_IB_TC`、`NCCL_IB_QPS_PER_CONNECTION`、`NCCL_IB_SPLIT_DATA_ON_QPS`；
  - Socket 与 bootstrap：`NCCL_SOCKET_IFNAME`、`NCCL_SOCKET_NTHREADS`、`NCCL_NSOCKS_PERTHREAD`；
  - 其余开关：`NCCL_CROSS_NIC`、`NCCL_NVLS_ENABLE`、`NCCL_COLLNET_ENABLE`；
- 曲线正常、训练还是慢：消息切得太碎、几个通信组共用一张网卡、通信和计算抢 SM。

核心问题是：

> **一台 8 卡 H100 机器，`all_reduce_perf` 跑 8 GB 消息，测出来 busbw 是 300 GB/s。这算慢吗？慢在哪一层，下一步看什么？改哪个参数，怎样证明改对了？如果 nccl-tests 的曲线完全正常，训练里的通信还是慢，又该查什么？[^q11]**

实践：在单机与两机环境跑完整的 nccl-tests 扫描并画出带宽曲线，与代价模型的预测对齐。

### 8. 通信调优与排障（下）：卡住与出错

[《通信调优与排障（下）》](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html)从一个例子开始：rank 5 在存 checkpoint，报错的却是另外 63 个 rank。报错的 rank 通常不是出问题的那个，所以这一篇的主线是找出**没到的 rank**。

这一篇会覆盖：

- 为什么会一直等，以及六类 hang：
  - 集合通信参数不一致：某个 rank 的 tensor 大小或 dtype 不同；
  - 调用次数或顺序不一致：某个 rank 多发或少发了一次集合通信；
  - send/recv 没有配对；
  - 两个 communicator 交叉等待；
  - 一个 rank 崩溃或卡在别处，其他 rank 在等；
  - 网络真的断了；
- 趁进程还在，看现场：
  - `py-spy dump` 看每个 rank 的 Python 栈、`gdb -p` 看 C++ 栈、`cuda-gdb` 看 kernel 是否在自旋；
  - `ncclras` 比较各 rank 的调用次数，不依赖 PyTorch；
  - 调试服务 `torch.distributed.debug`：不等超时，一次取到所有 rank 的栈和记录；
- Flight Recorder：
  - 记录什么、怎么开（`TORCH_FR_BUFFER_SIZE`、`TORCH_FR_DUMP_ON_TIMEOUT`，默认开启）；
  - 超时的 rank 各写一份到 `~/.cache/torch/comm_lib_trace_rank_<rank>`，掉队的 rank 可能没有文件；定期落盘让它也留下记录；
  - `fr_trace.py` 按序号对齐各 rank，指出哪个 rank 在哪一次操作上掉了队；
- timeout 管什么：`init_process_group(timeout=...)` 约束从入队到完成的墙钟时间；为什么 checkpoint 保存或数据加载卡住会表现为 NCCL timeout，为什么调大它没有用；
- 结果不对：
  - 浮点归约顺序、算法不同导致数值不同；
  - NaN 的来源与 `TORCH_DIST_NAN_CHECK`；
  - 多 communicator 与多 stream 下的数据竞争；
- 判别树与一小时排障流程。

> [!NOTE] Java 经验参照：CyclicBarrier 与集合通信的参与方
> 一次集合通信在语义上就是一个 `CyclicBarrier`：所有 rank 都到了才放行。Java 里把 barrier 的 parties 配错、或者让某个线程少调一次 `await()`，整组线程就一起停住；集合通信一样——某个 rank 少发一次 all_reduce，或者发的 tensor 形状、dtype 与别人不同，其余 rank 就停在 kernel 里自旋。对不上的是暴露方式：`CyclicBarrier` 的 `await()` 可以传超时，线程栈里能直接看到它停在哪；NCCL 的 kernel 在 GPU 上自旋、没有任何超时，CPU 早在入队时就返回了，唯一的计时器是框架侧的 watchdog，所以现象是默认 10 分钟后，**在等的那些 rank** 各自报 timeout，而掉队的那个 rank 自己没有东西在等，可能什么都不报（默认值见 `torch/csrc/distributed/c10d/NCCLCommon.hpp` 的 `kProcessGroupNCCLDefaultTimeout`，可以用 `init_process_group(timeout=...)` 调整）。

核心问题是：

> **一个 64 卡训练任务在第 3000 步卡住，所有 rank 的日志都停在 all_reduce。为什么会等到 timeout 才暴露？是谁的问题？是哪一次 all_reduce？如果没有卡住，而是各 rank 的结果对不上，又该怎么查？[^q12]**

实践：人为制造三种 hang（参数不一致、次数不一致、send/recv 不配对），用 py-spy、调试服务和 Flight Recorder 分别定位。

### 9. 推理侧的通信（上）：机器内的小消息 all_reduce

[《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html)与下篇把前面的方法用到推理系统的两个场景上。它们都绕开了 NCCL 的常规路径，理由却相反：张量并行的 all_reduce 是 decode 阶段每层两次的几十到几百 KB 小消息，时间花在等待上，这是上篇；PD 分离的 KV 传输是点对点的大块搬运，时间花在搬字节上，这是下篇。

这一篇会覆盖：

- decode 阶段 TP all_reduce 的账：
  - 一次多大、一步几次，按[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)的模型这是纯延迟主导；
  - NCCL 在这个区间的固定开销有多大；
- custom all-reduce：
  - vLLM 的 `csrc/custom_all_reduce.cuh` 用 CUDA IPC 让每张卡直接读对端显存；
  - 用 flag 做跨卡同步，start 与 end 为什么要两组；
  - one-shot（每张卡读所有人的数据自己归约）与 two-shot（先分头求和再拼起来）各适合什么消息大小；
  - 为什么只在节点内、NVLink 全互联、消息小于一个阈值时启用；
- 让 NVSwitch 帮忙：
  - FlashInfer 把数据写到多播地址，写一次送到所有卡，数据到了就是信号，不再单独握手；
  - PyTorch 对称内存让交换机把和算好再返回；
  - 与后面的 RMSNorm 融合成一个 kernel；
- 每次调用选哪个后端：
  - `cuda_communicator.py` 里八个后端按固定顺序判断，各落到哪一段消息大小；
  - PyNccl 兜底时为什么用 ctypes 直接调用 NCCL，而不用 `torch.distributed`；
  - `parallel_state.py` 的 `GroupCoordinator` 如何管理 TP / PP / DP 组；
- 录进 CUDA Graph：录的时候还不知道对端地址，怎样先占槽位、录完再填；
- 为什么不能用在训练的梯度同步上；
- 排障：decode 变慢先看走了哪个后端，后端没启用时怎样从警告找原因。

核心问题是：

> **8 卡 TP 的 decode，每层两次 128 KB 的 all_reduce。按模型估算，NCCL 一次约 17 微秒，vLLM 的 custom all-reduce 约 10 微秒。这 7 微秒省在哪里？有了 NVSwitch 的多播，还能再省掉什么？一次调用到底由谁来做？为什么这套做法不能用在训练的梯度同步上？[^q13]**

实践：在 vLLM 上分别开关各个后端，测不同消息大小的 all_reduce 延迟，并与 nccl-tests 对照。

### 10. 推理侧的通信（下）：KV cache 跨机传输

[《推理侧的通信（下）》](/inference-communication-kv-cache-transfer-across-machines.html)换到另一头：一个请求的 KV cache 有 1 GB 多，对端是谁要等请求来了才知道，不需要求和，两边的 GPU 又都在忙别的。

这一篇会覆盖：

- 要搬多少：每 token 每层 KV 的大小乘以序列长度乘以层数，最短要多久；
- 什么时候搬、谁搬给谁：按请求还是按层；两边卡数不同时按 KV head 对应；
- 为什么不用 NCCL：对端动态、不需要归约、不能打扰计算、出错要按请求隔离——单边 RDMA READ / WRITE 四条都满足；
- pull 与 push：
  - vLLM 的 `KVConnector` 抽象如何把 scheduler 侧的决策与 worker 侧的传输分开；
  - 默认的 `NixlConnector` 由 decode 侧来读，没人来读时靠租约收回显存；
  - `NixlPushConnector` 与 `MooncakeConnector` 由 prefill 侧来写；
- 传输库怎样选路：
  - NIXL：NVIDIA 的推理数据传输库，后端包括 UCX、GPUDirect Storage 等；
  - UCX：在 RDMA / TCP / 共享内存 / CUDA IPC 之间自动选路；
  - Mooncake Transfer Engine；
  - GPUDirect 用不了时经主机内存中转；
- 排障：先看指标，再看走了哪条路，最后看每张卡是不是用了自己的网卡。

核心问题是：

> **一个 4096 token 的请求，KV cache 有多大，搬一次要多久？两边的卡数不一样，谁搬给谁？为什么不用 NCCL，而是让网卡直接读写显存？由哪一边发起，prefill 侧怎样知道可以释放显存了？[^q14]**

实践：搭一个两实例的 PD 分离部署，用 NIXL 传 KV，测传输带宽并与[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)里的 `ib_write_bw` 结果比较。

### 11. MoE 的通信：all-to-all、DeepEP 与 GPU 发起的通信

[《MoE 的通信：all-to-all、DeepEP 与 GPU 发起的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)是系列的末篇，处理训练和推理共有的、也是最重的一种通信：MoE 的专家并行。一层 MoE 的每个 token 由 router 选出 top-k 个专家，专家分布在 EP 组的所有 rank 上，token 要被 dispatch 到持有那些专家的 rank、算完再 combine 回来——两次 all_to_all 形状的通信，但每个 rank 发给每个对端的字节数由路由结果决定、每步不同，发到对端还要按专家重排，decode 时每条流只有几 KB 而流的条数是 $$n(n-1)$$。它把[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)留下的 all_to_all 一句话、[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)没展开的 GPUDirect Async、[《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html)里"GPU 不能提交 RDMA 请求所以要 proxy"三条线收在一起。

这一篇会覆盖：

- MoE 的通信形态是路由 → dispatch → 专家计算 → combine，具体要算的是：
  - 与[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)的 α-β 模型对接：每 token top-k × hidden × dtype 字节、跨节点比例 $$1 - 1/N$$；
  - prefill（几百 MB、网卡带宽的账）与 decode（几 MB 切成上千条小消息、发起速率的账）两种形态；
- NCCL 路径：
  - 变长 split 要先做一次 counts 交换加一次 host 同步，所以录不进 CUDA Graph；
  - `ncclAlltoAll` 就是 $$n$$ 对 send/recv，跨节点的每一块都由一个 CPU proxy 线程发起；
- DeepEP 的 normal kernel：
  - 去同一台机器的几份只发一份，先 RDMA 到对端同号 GPU 再 NVLink 转发（与[《NCCL 架构（上）》](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#5-pxn借邻居的网卡)的 PXN、[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html#2-rail-optimized-设计)的 rail-optimized 网络是同一件事）；
  - NVLink buffer 与 RDMA buffer、接收方显存里的环形队列、跨机五种 warp 的接力；
- DeepEP 的 low-latency kernel：
  - 接收位置按最坏情况留好、计数跟着数据走、发送与接收分成两段，SM 让给另一个 micro-batch；
  - warp 自己写 WQE、更新 doorbell record、敲映射进 GPU 地址空间的网卡门铃；它拿掉的是 proxy 的通知延迟、CPU 软件路径与串行化，留下的是硬件的 α；
- 底座换成 NCCL 的 GIN：NCCL 把操作网卡的能力交给用户的 kernel，DeepEP V2 把两种走法合成一个接口，`nccl_ep` 是 NCCL 团队自己的 EP 库，PyTorch 的 `all_to_all_vdev` 由接收方来读；
- 框架里怎样接：
  - Megatron-LM 的三种 token dispatcher（allgather、alltoall、flex）与 `cuda_sync_point`；
  - vLLM 的 `--all2all-backend`：`auto` 选什么、什么规模要自己指定 DeepEP，TP、DP 与 EP 怎样叠加，EPLB 给热门专家放副本；
- 排障与调优：专家热点如何体现为通信时间，prefill 慢、decode 慢、卡住三张清单与配置速查。

核心问题是：

> **EP=64、跨 8 台机器时，一层 MoE 要搬多少字节，用多少时间？NCCL 能不能直接用，缺了什么？prefill 怎样少过几次网卡？decode 的一千多条小消息怎样在两百微秒内发完？今天该用哪一种实现？[^q15]**

实践：把《集合通信原语与代价模型》的代价模型扩展到 all_to_all（`moe_a2a_model.py`），输出 EP=8 / 16 / 64 在 prefill 与 decode 下网卡与 NVLink 各自的理论时间、按节点去重值多少，并与 DeepEP README 的官方数字对照反推 α；再用 `torch.distributed.all_to_all_single` 写一个最小 benchmark（`a2a_bench.py`），测出等长、变长、以及 counts 交换加同步的两步路径各多少微秒。

### 12. 系列总结与通关自测

最后一篇不讲新内容：把正文各篇压成一张「问题 → 结论 → 必记数字」的表并逐篇回顾，拎出贯穿全系列的几条线与常见误区，然后给一套三段式通关自测——十道判断与计算、五道跨篇综合、七道面试题，答案各自折叠，附「读过 / 掌握 / 能教人」的判据。各篇末尾的自测检验的是一篇读懂了没有，这一篇检验的是各篇能不能连起来用；读完正文再做。

## 贯穿全系列的实践线

系列的练手项目是一套**通信诊断工具集**，取名 comm-probe。选它是因为通信层的学习几乎全部依赖测量：不亲手测出每段链路的带宽、不亲手复现一次 hang，前面讲的一切都只是名词。它逐篇生长：

| 篇 | 文件 | 内容 |
|---|---|---|
| [《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html) | cost_model.py | α-β 模型 · ring / tree / halving-doubling 预测 · algbw 与 busbw 换算 |
| [《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html) | topo_map.py | 解析 nvidia-smi topo / lspci / NUMA · 画拓扑图 · 记录 nvbandwidth 与 ib_write_bw 实测 |
| [《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html) | rdma_write.c | libibverbs 最小 RDMA WRITE · 显存版（GPUDirect RDMA）· 与 ib_write_bw 对照 |
| [《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html) | nccl_log_reader.py | 解析 NCCL_DEBUG=INFO 日志 · 提取 ring/tree/channel/算法协议决策 · 与预测比对 |
| [《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html) | overlap_bench.py | 计算与通信重叠的 micro-benchmark · profiler trace 检查 · 重叠失效的复现集 |
| [《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html) | sweep.sh | nccl-tests 扫描与画图 · 与代价模型对照 |
| [《通信调优与排障（下）》](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html) | hang_lab/ | 三种 hang 的复现与定位剧本 |
| [《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html) | tp_ar_bench.py | vLLM 各 all_reduce 后端延迟对照 |
| [《推理侧的通信（下）》](/inference-communication-kv-cache-transfer-across-machines.html) | kv_xfer/ | PD 分离 KV 传输带宽测量 |
| [《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html) | moe_a2a_model.py · a2a_bench.py | all_to_all 的 α-β 模型（网卡 vs NVLink、节点去重、与 DeepEP README 对照）· all_to_all_single 等长 / 变长 / 两步的延迟 |

Table: comm-probe 逐篇生长的工具

正文走完，读者手上有一套能在任何一台新机器上跑一遍的工具：先画出拓扑，再测每段链路，再跑 nccl-tests 与理论对照，再检查框架侧的重叠与后端选择，MoE 模型再算一遍 all_to_all 的账。它不是一个通信库，但每一次"通信慢了"或"通信卡了"，都能用它在一小时内把问题定位到某一层。

与它平行的源码阅读线（NCCL 以 2.32.3 的源码树为准）：

| 篇 | 项目 | 源码位置 |
|---|---|---|
| [《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html) | nccl-tests | `src/all_reduce.cu`、`src/common.cu`（algbw / busbw 的计算） |
| [《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html) | NCCL | `src/graph/xml.cc`、`src/graph/topo.cc`、`src/graph/paths.cc`（拓扑的发现与路径带宽） |
| [《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html) | NCCL | `src/transport/net_ib/`、`src/misc/ibvwrap.cc`、`src/misc/gdrwrap.cc`（verbs 与 GDRCopy 的封装） |
| [《NCCL 架构（上）》](/nccl-architecture-initialization-topology-channels-and-tuning-table.html) | NCCL | `src/init.cc`、`src/bootstrap.cc`<br/>`src/graph/{xml,topo,paths,search,rings,trees,connect}.cc`<br/>`src/transport.cc`、`src/transport/{p2p,shm,net,coll_net,nvls}.cc`<br/>`src/tuning/{cost_model,ring,tree,nvls}.cc` |
| [《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html) | NCCL | `src/enqueue/enqueue.cc`、`src/group.cc`、`src/proxy.cc`<br/>`src/device/{all_reduce.h,primitives.h,prims_simple.h,prims_ll.h,prims_ll128.h}` |
| [《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html) | PyTorch | `torch/csrc/distributed/c10d/nccl2/`（`ProcessGroupNCCLBackend.cpp`、`ProcessGroupNCCL.cpp`、`ProcessGroupNCCLUtils.cpp`、`WorkNCCL.cpp`）、`Work.cpp`、`TCPStore.cpp`<br/>`torch/distributed/distributed_c10d.py`、`torch/distributed/functional_collectives.py`<br/>`torch/csrc/distributed/c10d/symm_mem/` |
| [《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html) | NCCL | `src/debug.cc`、`src/misc/param.cc`（环境变量如何被读取） |
| [《通信调优与排障（下）》](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html) | PyTorch | `torch/csrc/distributed/c10d/FlightRecorder.hpp`、`hooks/FlightRecorderHook.cpp`<br/>`torch/distributed/flight_recorder/fr_trace.py`、`torch/distributed/debug/` |
| ^^ | NCCL | `src/ras/`（`ncclras` 与各 rank 调用次数的比对） |
| [《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html) | vLLM | `csrc/custom_all_reduce.cuh`<br/>`vllm/distributed/device_communicators/{custom_all_reduce,flashinfer_all_reduce,cuda_communicator,pynccl,pynccl_wrapper,symm_mem}.py`<br/>`vllm/distributed/parallel_state.py` |
| ^^ | FlashInfer | `include/flashinfer/comm/trtllm_mnnvl_allreduce.cuh`、`flashinfer/comm/trtllm_mnnvl_ar.py` |
| [《推理侧的通信（下）》](/inference-communication-kv-cache-transfer-across-machines.html) | vLLM | `vllm/distributed/kv_transfer/kv_connector/v1/{base.py,nixl/,mooncake/}` |
| [《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html) | NCCL | `src/enqueue/enqueue.cc`（`taskAppend` 对 `ncclAlltoAll` 的展开）、`src/init.cc`（`ncclP2pSchedule`）、`src/include/nccl_device/{gin.h,ll_a2a.h}`、`src/transport/net_ib/gdaki/` |
| ^^ | PyTorch | `torch/csrc/cuda/nccl.cpp`（`all2all_single_*`）、`torch/csrc/distributed/c10d/symm_mem/nvshmem_extension.cu`（`all_to_all_vdev`） |
| ^^ | Megatron-LM | `megatron/core/transformer/moe/{token_dispatcher.py,fused_a2a.py,moe_utils.py}` |
| ^^ | DeepEP（V1） | `deep_ep/buffer.py`、`csrc/deep_ep.cpp`、`csrc/config.hpp`<br/>`csrc/kernels/{intranode.cu,internode.cu,internode_ll.cu,ibgda_device.cuh,runtime.cu}` |
| ^^ | vLLM | `vllm/distributed/device_communicators/all2all.py`<br/>`vllm/model_executor/layers/fused_moe/prepare_finalize/{deepep_ht,deepep_ll}.py`<br/>`vllm/distributed/eplb/` |

Table: 与实践线平行的源码阅读线


## 前置要求与说明

### 前置要求

- 跑过多卡程序：用 DDP 或 FSDP 训练过模型，或用 vLLM 跑过张量并行推理；知道 `torchrun`、rank、world size 是什么，配过至少一次 `NCCL_SOCKET_IFNAME` 之类的环境变量；
- 能读 C 和 C++：NCCL 是 C++ 与 CUDA，RDMA 的 verbs 接口是 C；不要求写过大型 C++ 项目；
- 能读 Python：PyTorch 与 vLLM 的通信层 Python 部分是源码阅读对象；
- 硬件访问：至少一台多卡机器（理想是 8 卡 NVLink / NVSwitch 服务器）；[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)、[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html)、[《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)的多机部分需要两台以上带 InfiniBand 或 RoCE 网卡的机器（《MoE 的通信》里的 DeepEP 还要求网卡支持 IBGDA），没有条件时以阅读和单机实验为主，正文会标注哪些实验需要多机。

不要求：

- 熟悉 PCIe、虚拟内存、CUDA 的执行模型或 TCP 的收发路径：四篇前置篇从头讲，见[「前置篇」一节](#0-前置篇机器操作系统gpu-与网络)；
- 写过 RDMA 程序；
- 读过 NCCL 源码；
- 了解 InfiniBand 或 RoCE 的网络配置。

### 硬件与版本基线

- 硬件：以 **8 卡 A100 / H100 加 NVSwitch 的服务器** 为节点内的默认分析对象（NVLink 每 GPU 单向 A100 300 GB/s、H100 450 GB/s；PCIe 4.0 / 5.0 x16），节点间以 **InfiniBand HDR 或 NDR（单向 25 / 50 GB/s，规格名 200 / 400 Gb/s）、每 GPU 一张网卡** 为默认；RoCE v2 的差异随文标注；Blackwell（第五代 NVLink、NVL72）在涉及处标注。文中带宽数字为公开标称值，且明确区分"单向"与"双向合计"；实测会因固件、拓扑、功耗与配置有差异；
- 软件：PyTorch 2.16.0、NCCL 2.32.3、nccl-tests 2.22.0、CUDA 12.x、vLLM v0.35.0、Megatron Core 0.21.0、FlashInfer 0.7.6.post1、DeepEP v1.2.1 与 V2（其依赖的 NVSHMEM 本地无源码，只按 DeepEP 源码与公开文档描述概念）、rdma-core 与 `libibverbs`、`nvidia-peermem` 或 DMA-BUF；
- 训练类系列（含本系列）用 PyTorch 2.16.0，推理类系列用 2.14.0，因为 vLLM v0.35.0 依赖的是那一版；
- 选用没有发布 tag 的版本时，正文在引用处写明 commit 和原因（例如 DeepEP V2）；
- 版本敏感处随文标注：NCCL 的算法集合（NVLS、PAT 的加入版本）与 `NCCL_ALGO` 的可选值、ProcessGroupNCCL 的 `TORCH_NCCL_*` 环境变量（早期版本无 `TORCH_` 前缀）、Flight Recorder 的接口、vLLM all_reduce 后端的选择顺序与 `--all2all-backend` 的可选值、NIXL 与 Mooncake 的接口、DeepEP 的 `Buffer` 接口与它设置的 `NVSHMEM_*` 环境变量、Megatron 的 `moe_token_dispatcher_type`。

### 关于替代硬件

本系列以 NVIDIA GPU 为主线。AMD 平台（软件栈叫 ROCm）上，RCCL 的 API 与 NCCL 一致、Infinity Fabric 对应 NVLink，vLLM 的 quick reduce（`csrc/quickreduce/`）是它的 custom all-reduce 对应物；正文在相关位置提及差异，但不展开。国产加速器及其通信库不在范围内。


## 章节目录

前置篇：

- [机器：一台 GPU 服务器里的部件怎样协作](/gpu-server-how-the-parts-work-together.html)
- [操作系统：一个 rank 从启动到退出](/os-following-a-rank-from-launch-to-exit.html)
- [GPU：一个通信 kernel 从发起到完成](/gpu-following-a-communication-kernel-from-launch-to-completion.html)
- [网络：一条 TCP 消息从发出到收到](/network-following-a-tcp-message-from-send-to-recv.html)

正文与总结：

1. [集合通信原语与代价模型：α-β 模型与 ring all-reduce](/collective-communication-primitives-and-cost-model.html)
2. [硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑](/hardware-interconnect-pcie-nvlink-and-topology.html)
3. [RDMA 与 GPUDirect：绕过 CPU 和主机内存的数据通路](/rdma-and-gpudirect.html)
4. [NCCL 架构（上）——初始化：看清机器，建好 channel 和时间表](/nccl-architecture-initialization-topology-channels-and-tuning-table.html)
5. [NCCL 架构（下）——执行：一次 all_reduce 怎样选算法、搬数据](/nccl-architecture-execution-how-one-all-reduce-runs.html)
6. [PyTorch 的通信栈：ProcessGroupNCCL、stream 语义与计算通信重叠](/pytorch-communication-stack-processgroupnccl-and-streams.html)
7. [通信调优与排障（上）——慢：用 nccl-tests 找出慢在哪一层](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html)
8. [通信调优与排障（下）——卡住与出错：用 Flight Recorder 找出没到的 rank](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html)
9. [推理侧的通信（上）——小消息 all_reduce 为什么绕开 NCCL](/inference-communication-small-all-reduce-bypassing-nccl.html)
10. [推理侧的通信（下）——KV cache 怎样跨机传输](/inference-communication-kv-cache-transfer-across-machines.html)
11. [MoE 的通信：all-to-all、DeepEP 与 GPU 发起的通信](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)
12. [系列总结与通关自测](/communication-and-interconnect-series-recap-and-self-test.html)


## 最终目标

读完这套系列之后，面对任何一次通信——无论是训练日志里的一次 all_reduce timeout、profiler 里一段比预期长的通信 kernel、还是推理服务里 TP 延迟的一次异常——读者应该能够回答：

| 问题 | 哪一篇 | 看什么 |
|---|---|---|
| 这次通信传了多少字节、多少参与者？理论上要多久？ | [《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html) | α-β 模型与算法带宽效率 |
| 它是延迟主导还是带宽主导？ | ^^ | 消息大小与拐点 |
| 数据走了哪条物理链路？这条链路的上限是多少？ | [《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html) | 拓扑、NVLink / PCIe / IB 的带宽 |
| 跨机时经过了主机内存吗？GPUDirect 生效了吗？ | [《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html) | RDMA 路径与 GDR 的条件 |
| NCCL 为什么选了这个算法和协议？切了几个 channel？ | [《NCCL 架构（上）》](/nccl-architecture-initialization-topology-channels-and-tuning-table.html)、[《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html) | 拓扑探测、图搜索、调优表 |
| 框架侧有没有浪费它？重叠发生了吗？ | [《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html) | stream / event 语义与重叠条件 |
| 实测曲线和理论差在哪里？该动哪个环境变量？ | [《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html) | nccl-tests 的读法与调优参数的层次 |
| 卡住了，是谁、在哪一次操作上、为什么？ | [《通信调优与排障（下）》](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html) | Flight Recorder 与判别树 |
| 各 rank 的结果对不上，或者出现 NaN？ | ^^ | 归约顺序、数据竞争、`TORCH_DIST_NAN_CHECK` |
| 推理的小消息 all_reduce 为什么要绕开 NCCL？这一次由哪个后端做？ | [《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html) | 固定开销、custom all-reduce、FlashInfer 与后端选择链 |
| KV cache 该用什么传、能传多快？ | [《推理侧的通信（下）》](/inference-communication-kv-cache-transfer-across-machines.html) | NIXL / UCX / Mooncake 与单边 RDMA |
| MoE 一层的 all_to_all 要搬多少字节、网卡还是 NVLink 是瓶颈？ | [《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html) | 每 token k 份拷贝、跨节点比例、按节点去重 |
| decode 的 all_to_all 为什么不能靠 proxy 线程？ | ^^ | 上千条小消息的发起速率与 IBGDA |

Table: 读完本系列后应该能回答的问题，以及答案在哪一篇

最终目标是三种能力：

1. **阅读能力**：读懂 NCCL 的主路径、PyTorch c10d 的 ProcessGroupNCCL、vLLM 的通信后端与 KV connector、Megatron 的 token dispatcher 与 DeepEP 从 `Buffer` 到 IBGDA 的三层，理解每个设计决定背后的硬件原因；
2. **诊断能力**：面对一次慢的或卡住的通信，用拓扑、代价模型、日志和 Flight Recorder 把问题定位到具体的一层，而不是靠试环境变量；
3. **决策能力**：为一个训练或推理任务判断通信的理论上限、选择合适的算法与传输路径、给平台提出拓扑与亲和的要求，并知道什么时候该自己写一个通信原语。

这是单卡之外一切系统的底座，也是训练与推理两条路径唯一共享的一层。

[^q0]: 路径是：`dist.all_reduce` → ProcessGroupNCCL 在专用 stream 上入队 → `ncclAllReduce` 选算法（Ring / Tree）与协议（Simple / LL / LL128）、切 channel → 设备端 kernel 按 channel 把数据切块：节点内走 NVLink（经 NVSwitch 或直连，几百 GB/s）、跨节点由 proxy 线程通过 InfiniBand 发送（GPUDirect RDMA 直接从显存走 NIC，不经 CPU 内存；没有 GDR 时经 PCIe 拷到 host 再发）、对端 NIC 写入显存 → kernel 做归约再传下一跳 → 全部 chunk 完成后 Event 记录，计算 stream 等待它。带宽问题还是延迟问题看消息大小：大消息（几十 MB 的梯度桶）时间 ≈ 字节数 / 瓶颈链路带宽（$$2(n-1)/n$$ 倍数据量的 Ring），受 PCIe / NVLink / IB 带宽与 channel 数限制；小消息（KB 级、decode 的 TP all_reduce）时间由每跳延迟 × 跳数决定（Ring 的 $$2(n-1)$$ 跳、Tree 的 $$\log n$$ 跳），受 kernel launch、协议握手与网络延迟限制，带宽再大也没用——nccl-tests 的 `busbw` 曲线在小消息段平、大消息段才到带宽上限。
[^q1]: 数据的位置写在描述符里：驱动在主机内存的描述符环上写下数据的总线地址和长度，再写网卡的门铃寄存器（一次 MMIO 写）通知它；网卡自己用 DMA 读描述符、读数据发出。发完后网卡写回一个完成项，再发 MSI-X 中断，或者由 CPU 上的一个线程轮询完成队列发现。见[《机器》](/gpu-server-how-the-parts-work-together.html)第五、六章。
[^q2]: 网卡按物理地址（经 IOMMU 翻译的总线地址）做 DMA，不认识进程的虚拟地址，也不会处理缺页。注册时内核把这些页钉住（不换出、不迁移），把虚拟地址到物理页的映射交给网卡；没钉住的页可能被换出或搬走，网卡会写到别人的内存上。见[《操作系统》](/os-following-a-rank-from-launch-to-exit.html)第四章。
[^q3]: NCCL 的一个 channel 就是通信 kernel 的一个 block，一个 block 整个驻留在一个 SM 上直到通信结束，期间多半在自旋等数据；多一个 channel 就多占一个 SM，GEMM 每一波能放的 block 变少。见[《GPU》](/gpu-following-a-communication-kernel-from-launch-to-completion.html)第三章。
[^q4]: 网络本身一跳空载只有 1 µs 左右，大头在两端主机：系统调用、拷进拷出内核缓冲区、协议栈处理、中断与软中断、唤醒应用线程。RDMA 让应用在用户态直接给网卡下命令、网卡直接读写应用的 buffer、分段确认重传都由网卡做，拿掉的就是主机里这几段；网络里的排队和丢包没有拿掉。见[《网络》](/network-following-a-tcp-message-from-send-to-recv.html)第八章。
[^q5]: 用 α-β 模型 $$T_{\text{ring}} = 2(n-1)\alpha + \frac{2(n-1)}{n}\cdot\frac{S}{\beta}$$，取 $$n = 8$$、$$\beta = 25$$ GB/s、$$\alpha = 10$$ µs。**1 GB**：带宽项 $$\frac{14}{8}\times 1\,\text{GB} / 25\,\text{GB/s} = 70$$ ms，延迟项 $$14\times 10$$ µs = 0.14 ms，合计约 **70 ms**，延迟只占 0.2%。**64 KB**：带宽项 4.5 µs，延迟项 140 µs，合计约 **145 µs**，带宽只占 3%。同一个公式、同一组参与者，两项的比例倒了过来：大消息的时间几乎全在 $$S/\beta$$ 上，所以对链路带宽和算法的带宽效率敏感；小消息的时间几乎全在 $$2(n-1)\alpha$$ 上，所以对步数、握手和启动开销敏感。详见[《集合通信原语与代价模型》的「α-β 模型」](/collective-communication-primitives-and-cost-model.html#二α-β-模型)与[「ring all_reduce 的推导」两节](/collective-communication-primitives-and-cost-model.html#五ring-all_reduce-的推导)。
[^q6]: **`NV12`**：GPU0 与 GPU1 之间有 12 条 NVLink 链路（A100 经 NVSwitch 任意两卡都是 12），单向约 300 GB/s，不经 PCIe、不经 CPU，是节点内 $$\beta$$ 的上限。**`PIX`**：GPU0 与 NIC0 挂在同一个 PCIe switch 下，流量在 switch 内转发、一跳到达，带宽是 PCIe x16 单向（4.0 约 32 GB/s），GPUDirect RDMA 可用。**`SYS`**：GPU0 到 NIC4 要穿过 PCIe root complex 并跨 socket，带宽打折、延迟高，P2P 还可能不被支持；NCCL 的 GDR 等级默认是 `PXB`（源码 `src/graph/paths.cc` 的 `ncclTopoCheckGdr`），这条路径上不开 GDR，数据要经主机内存中转。NCCL 为 GPU0 选 NIC0 不是看编号：初始化时它算出每个 GPU 到每张网卡的路径类型与带宽，取类型最好、带宽最大的那条——8 卡配 8 网卡、每张 GPU 与自己的网卡同 switch，就是为了让每个 GPU 都有一条 `PIX` 路径。详见[《硬件互联》的「读拓扑」](/hardware-interconnect-pcie-nvlink-and-topology.html#六读拓扑两个设备之间走哪条路)与[「网卡与网络」两节](/hardware-interconnect-pcie-nvlink-and-topology.html#四网卡与网络infinibandroce-与-8-卡-8-网卡)。
[^q7]: **走 TCP**：每端 2 次拷贝（PCIe 上的 D2H / H2D 加一次 CPU memcpy），主机内存每字节被访问 4 次，GPU 的 x16 与网卡的 x16 都上行到 root complex；单流受单核限制，开满卸载（TSO/GRO、jumbo frame、packet steering）后一个核最好情况约 5 GB/s（40 Gb/s），与短流混跑时掉一半。**RDMA 不开 GDR**：每端 1 次拷贝（显存到 pinned staging），主机内存每字节访问 2 次，PCIe 链路同上；只有一张卡在发时上限约 min(网卡, PCIe)；整机一起发时，同一个 PCIe switch 下的两张卡分一条到 CPU 的 x16 上行，PCIe 5.0 上每卡最多 32 GB/s，低于 NDR 网卡的 50 GB/s。**RDMA 加 GPUDirect**：0 次拷贝，主机内存不在数据面上，GPU 的 x16 与网卡的 x16 在 PCIe switch 内转发、不到 root complex，上限是 min(网卡, PCIe)，延迟 1–2 µs（InfiniBand）。详见[《RDMA 与 GPUDirect》的「为什么需要 RDMA」](/rdma-and-gpudirect.html#二为什么需要-rdma)与[「GPUDirect RDMA」两节](/rdma-and-gpudirect.html#八gpudirect-rdma)。
[^q8]: **怎样知道有哪些路**：每个 rank 拿到同一个 uniqueId，里面是 rank 0 的地址，连过去后排成一个 TCP 环、互相交换信息；然后各自探测自己那张 GPU 和网卡，同机的合并成一张拓扑图，算出每两个设备之间的带宽和路径类型，再搜索链路上能同时放下几条 ring——8 卡 A100 上是 12 条、每条 20 GB/s。**channel 和连接是什么**：一个 `ncclChannel` 结构，装着环上的前后邻居、树上的父子，以及到每个邻居的连接；连接的核心是三样东西的地址：中转 buffer、`tail`（写了多少）、`head`（读走了多少）。**为什么能提前估时间**：时间拆成 $$T = \text{lat} + S / (1000 \times \text{bw})$$，lat 由步数和每步延迟决定，bw 由搜出来的条数、每条带宽和协议效率决定，都跟消息大小 $$S$$ 无关，初始化时就能填好，执行时代入 $$S$$ 比大小。详见[《NCCL 架构（上）》的「图搜索」](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#五图搜索放得下几条-ring)、[「连接与 buffer」](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#七连接与-buffer怎样连到对端)与[「调优表」三章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#九调优表给每种组合填延迟和带宽)。
[^q9]: **根据什么选**：把消息大小代进调优表，取最快的一格；机器不同，表就不同。有 NVSwitch 才有 NVLS，所以单机 H100 在 1.15 MB 以上用 NVLS + Simple，以下用 Ring + LL；NVLink 直连的机器没有 NVLS 但有 LL128，LL、LL128、Simple 在 1.3 MB 和 8.2 MB 处依次接手；纯 PCIe 不保证写的顺序，没有 LL128，约 1 MB 处从 LL 换到 Simple；32 台 × 8 卡时 Ring 要走 510 步、Tree 只要 24 步，所以约 25 MB 以下用 Tree，再大用 NVLSTree。**强行 Ring**：单机 NVSwitch 放弃了交换机累加，大消息慢 1.3 ～ 1.5 倍；32 台机器上 64 KB 慢 8.6 倍、25 MiB 慢 3.4 倍、1 GiB 慢 1.37 倍；没有 NVSwitch 的单机本来就选 Ring，没有代价。这些都是调优模型的估算，不是实测。**数据怎样搬**：1 MB 先按 8 条 channel、再按 8 个 rank 切成 16 KiB 一块，一步搬一块，一共 14 步；同机由 kernel 直接写进下一张卡显存里的 slot，跨机写进本机的发送 slot、由 proxy 线程交给网卡。**怎样知道写完**：Simple 写完整块后过一次内存屏障再加计数器，LL 把数据和标记放在一次 16 字节的原子写里，LL128 在 128 字节末尾放标记、依赖 NVLink 按顺序送达。详见[《NCCL 架构（下）》的「四台机器上的选择」](/nccl-architecture-execution-how-one-all-reduce-runs.html#三四台机器上的选择)与[「三种协议」两章](/nccl-architecture-execution-how-one-all-reduce-runs.html#六三种协议对端怎样知道数据到了)。
[^q10]: 三个答案都是"不一定"。**返回时通信开始了吗**：不一定。`ProcessGroupNCCL::all_reduce` 让内部的 NCCL stream 等一个记在当前计算 stream 上的 event，把 kernel 排进 NCCL stream，记下 end event，返回 `WorkNCCL`——CPU 只是入队，kernel 何时真的跑取决于计算 stream 上此前的工作和 SM 有没有余量。**`wait()` 返回时完成了吗**：也不一定。`wait()` 是让**当前 stream** 去 `cudaStreamWaitEvent` 那个 end event，它建立的是 GPU 侧的顺序——当前 stream 后续的 kernel 会等通信完成，而 CPU 不阻塞、立刻返回；只有 `TORCH_NCCL_BLOCKING_WAIT`、显式 timeout、`synchronize` 或 `barrier` 才阻塞 CPU。**期间改 `t`**：在 `wait()` 之前于当前 stream 上读写 `t` 是数据竞争，那些 kernel 与 NCCL kernel 在两条 stream 上并行，结果未定义；`wait()` 之后再碰是安全的。详见[《PyTorch 的通信栈》的「stream 语义」](/pytorch-communication-stack-processgroupnccl-and-streams.html#四stream-语义一次-all_reduce-里谁等谁)与[「输入 tensor 的生命周期」两章](/pytorch-communication-stack-processgroupnccl-and-streams.html#五输入-tensor-的生命周期与-caching-allocator)。
[^q11]: **算慢**：8 GB 消息读到的是曲线右端的平台，8 卡 H100 正常是 350–480 GB/s，Ring 约 360–375，NVLS 约 470–482。**慢在哪一层**：右端低只和带宽有关，机器内不涉及网卡，所以查 NVLS 有没有启用、channel 数够不够、NVLink 有没有掉；先看日志里的八行，再看 `nvidia-smi nvlink -s`。**改哪个参数**：按日志里不对的那一行找对应的参数，一次只改一处，改完重跑同一条扫描，比整条曲线；硬件掉链路时改参数没有用。**曲线正常、训练还是慢**：查框架——消息是不是切得太碎，几个通信组是不是共用一张网卡，通信 kernel 有没有和计算抢 SM。详见[《通信调优与排障（上）》的「读机器内的曲线」](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html#三读机器内的曲线)与[「曲线正常，训练还是慢」两章](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html#七曲线正常训练还是慢)。
[^q12]: **为什么等到 timeout 才暴露**：NCCL 的 kernel 在 GPU 上自旋等对端数据，自己没有任何超时；CPU 早在入队时就返回了；唯一的计时器是 c10d watchdog 的超时（从入队起算，默认 10 分钟），所以现象是大家都停在 all_reduce、十分钟后在等的那些 rank 各自报 NCCL timeout，哪怕根因与 NCCL 无关。**是谁的问题**：hang 分六类——集合通信参数不一致、调用次数不一致、send / recv 不配对、多个 communicator 交叉等待、某个 rank 崩了或卡在别处（checkpoint、dataloader、`.item()`）、网络硬件；前四类的特征是各 rank 最后一次操作不一致，后两类一致。**是哪一次**：Flight Recorder 记下每次集合通信的序号、形状、dtype、调用栈与状态，每个超时的 rank 各写一份 dump（掉队的 rank 可能没有文件，缺谁本身就是线索），`fr_trace.py` 按序号对齐各 rank，直接指出哪个 rank 在第几次操作上掉了队；进程还在时，也可以用 `ncclras` 比各 rank 的调用次数，或用调试服务一次取到所有 rank 的栈；都没有就靠 `py-spy dump` 看 Python 栈、`gdb` 看 C++ 栈、`NCCL_DEBUG=INFO` 数各 rank 的 opCount。第 3000 步而不是第 1 步，最常见的是数据相关的不一致（某个 rank 的 batch 触发了不同分支或空 tensor）或硬件间歇故障。**结果对不上**：各 rank 互相一致、只和上一版本差最后几位，是归约顺序，正常；互相不一致、加同步后消失的，是 stream 依赖缺失；出现 NaN 就开 `TORCH_DIST_NAN_CHECK` 找源头。详见[《通信调优与排障（下）》的「为什么会一直等，有哪几类」](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html#三为什么会一直等有哪几类)、[「Flight Recorder」](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html#五flight-recorder按序号对齐各-rank-的记录)与[「timeout 管什么」三章](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html#六timeout-管什么)。
[^q13]: **7 µs 省在哪里**：128 KB 在 NVLink 上搬完只要 0.5 到 2 µs，其余都是固定开销。按 NCCL 的调优常数，8 卡 Ring + LL 是 6.6 µs 基础开销、14 次一个等一个的握手共 8.4 µs、搬数据约 1.6 µs，合计约 17 µs；custom all-reduce 让每张卡直接读 7 个对端的显存，只在开头和结尾各等一次，是 6.6 + 1.2 + 2.0 ≈ 10 µs。差额来自 14 次握手变成 2 次。这是对 NCCL 默认 ring 的推算，不是实测。**NVSwitch 再省什么**：连这 2 次握手也不要了——FlashInfer 把数据写到多播地址，写一次就送到每张卡的接收区，接收区变了就说明数据到了；消息更大时，PyTorch 对称内存让交换机直接把和算好。**由谁做**：vLLM 的八个后端按固定顺序判断，8 张 H100 默认是 FlashInfer（512 KB 以内）、torch 对称内存（64 MB 以内）、PyNccl，custom all-reduce 在 FlashInfer 不能用时接手 256 KB 以内的消息。**为什么不能用于训练**：它要求消息小（上限 8 MB）、只在一台机器里、地址固定且提前交换过、只做求和、出错就整个重启，梯度同步一条都不满足。详见[《推理侧的通信（上）》的「算账」](/inference-communication-small-all-reduce-bypassing-nccl.html#二算账decode-的-all_reduce-时间花在哪)、[「让 NVSwitch 帮忙」](/inference-communication-small-all-reduce-bypassing-nccl.html#四让-nvswitch-帮忙多播和交换机求和)与[「每次调用选哪个后端」三章](/inference-communication-small-all-reduce-bypassing-nccl.html#五每次调用选哪个后端)。
[^q14]: **多大、多久**：Llama-3-70B 每 token 320 KB，4096 token 是 1.25 GiB；8 张卡各传 160 MiB、各用一张 400 Gb/s 网卡，最短约 3.4 ms，全挤到一张网卡上约 27 ms。**谁搬给谁**：按 KV head 对应，decode 的卡多就几张卡分读同一张 prefill 卡，prefill 的卡多就一张 decode 卡从几张读再拼起来。**为什么不用 NCCL**：对端由路由临时决定，NCCL 的成员却是固定的；只搬数据、不求和；decode 的 GPU 正在回放 CUDA Graph，不能插进通信 kernel；一个实例出错不能连累别的请求。单边 RDMA 由网卡直接读写两边的显存，四条都满足。**由谁发起**：默认 decode 侧来读（pull），读完自动通知，prefill 侧数够所有读的 rank 才释放，一直没人来读就等租约到期收回；也可以由 prefill 侧来写（push），写完自己就知道可以释放。详见[《推理侧的通信（下）》的「要搬多少」](/inference-communication-kv-cache-transfer-across-machines.html#二要搬多少一个请求-125-gib)、[「为什么用单边 RDMA」](/inference-communication-kv-cache-transfer-across-machines.html#四为什么用单边-rdma不用-nccl)与[「pull」三章](/inference-communication-kv-cache-transfer-across-machines.html#五pulldecode-侧来读)。
[^q15]: **搬多少、多久**：每个 token 复制 8 份，每份 7,392 字节（FP8）或 14,336 字节（BF16），dispatch 加 combine 约 170～230 KB，均匀路由下 $$1 - 1/8 = 87.5\%$$ 要过网卡；prefill（每卡 4096 token）一层 5.6～12.5 ms，看有没有同机合并；decode（每卡 128 token）理论约 429 µs，DeepEP 官方测到 487 µs。两者都有一大半时间是网卡在搬字节。**NCCL 缺什么**：每次 dispatch 要先交换份数，CPU 停下来等结果，所以录不进 CUDA Graph；跨机的数据合并后约 224 次发送（按源码推出），由一个 CPU 线程逐次提交。**prefill 怎样少过网卡**：去同一台机器的几份只发一份，先到同号卡再经 NVLink 分发，每个 token 过网卡从 7 份降到约 4.6 份，限制最多去 4 台机器再降到约 3.2 份。**decode 怎样发完**：接收位置提前留满、发送方自己算出地址直接写，不问份数；网卡的队列和门铃映射进 GPU 的地址空间，几百个 warp 各自提交，1024 条在 173 µs 内发完，约每微秒 6 条。**用哪一种**：单机或 NVLink 机柜内用 allgather 或 FlashInfer 的 NVLink 实现，vLLM 的默认值就是这样选的；跨多台机器要自己指定 DeepEP，V2 把两种走法合成一个接口、底座是 NCCL 的 GIN，要在传输时完全不占 SM 还得用 V1 的 low-latency。详见[《MoE 的通信》的「算账」](/moe-communication-all-to-all-deepep-and-gpu-initiated.html#二算账每个-token-搬多少字节多少要过网卡)、[「先到同号 GPU，再转发」](/moe-communication-all-to-all-deepep-and-gpu-initiated.html#四先到同号-gpu再转发deepep-的-normal-kernel)与[「逐份直写」三章](/moe-communication-all-to-all-deepep-and-gpu-initiated.html#五逐份直写deepep-的-low-latency-kernel)。
