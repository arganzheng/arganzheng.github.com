---
layout: post
series: communication-and-interconnect
title: "通信与互联（07）：推理侧的通信——custom all-reduce 与 KV 传输"
subtitle: "Communication on the Inference Side: Custom All-Reduce and KV Cache Transfer"
tags: [NCCL, RDMA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-10
---

前六篇建立了一条完整的路径：[《集合通信原语与代价模型》的「α-β 模型」一节](/collective-communication-primitives-and-cost-model.html#二α-β-模型)给出任何一次通信的理论下界，[《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》](/hardware-interconnect-pcie-nvlink-and-topology.html)与[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)给 α 和 β 填上 NVLink、PCIe、InfiniBand 与 RDMA 的真实数字，[《NCCL 架构：拓扑探测、channel、算法与协议》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)讲 NCCL 如何把这些硬件能力组织成一次 `ncclAllReduce`，[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)讲 PyTorch 如何在 stream 上使用它，[《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)把这一切变成 nccl-tests 的曲线和一棵排障决策树。这些内容的默认场景是训练：消息几十 MB 到几 GB、参与者固定、通信可以和反向计算重叠。

推理把这套方法推到两个极端。第一个极端是**张量并行的 decode**：batch 很小、hidden 维度固定，每一层两次 all_reduce，每次只有几十到几百 KB，一个 decode step 要做上百次；按《集合通信原语与代价模型》的 α-β 模型这是纯延迟主导，带宽多少完全无关，NCCL 为大消息设计的一切——多 channel、ring 的 $$2(n-1)$$ 步、协议握手——在这里都是负担。第二个极端是**PD 分离的 KV 传输**：一个请求 prefill 结束后，几百 MB 到几 GB 的 KV cache 要从 prefill 实例点对点搬到 decode 实例，目标是动态的、不需要归约、必须不打扰两边正在跑的计算；这是纯带宽主导，而且 NCCL 的"固定 communicator + kernel 占 SM + 与 stream 强耦合"三个特点恰好都不合适。

vLLM 对这两个场景给出了两套完全不同的答案。对前者，它绕开 NCCL 自己写了一个 all_reduce kernel（custom all-reduce），并用 ctypes 直接调用 `libnccl.so` 作为兜底（PyNccl）；对后者，它把 KV 传输抽象为 `KVConnector`，底层交给 NIXL、UCX 或 Mooncake Transfer Engine 这些以单边 RDMA 为核心的传输库。理解这两套答案，就是把前六篇的代价模型、拓扑、RDMA、NCCL 内部机制和 stream 语义一次性用上。

本篇要回答总纲提出的核心问题：

> **8 卡 TP 的 decode，每层两次 128 KB 的 all_reduce。按模型估算，NCCL 一次约 17 微秒，custom all-reduce 约 10 微秒。这 7 微秒省在哪里？[^q0] 为什么这个方法不能用在训练的梯度同步上？[^q1]**

以及第二个同等重要的问题：KV cache 该用什么传、能传多快、为什么不是 NCCL。

本文的源码以 **vLLM v0.23.0（2026-06-14 发布）** 为准，NCCL 以 2.28.9 为准，PyTorch 以 2.12 为准，nccl-tests 以 2.18.3 为准。vLLM 的通信后端迭代很快，all_reduce 后端的选择顺序、阈值表、NIXL connector 的接口在几个月内都可能变化，正文提到的文件与函数名请以你手上的版本核对。文中所有性能数字都是理论下界、公开标称值或 NCCL 自己调优表里的模型常数，明确标注"非实测"；核心问题里的 17 µs 与 10 µs 是用 NCCL 调优常数推算出来的（算法见[第二章第 4 节](#4-17-µs-与-10-µs7-µs-省在哪里)），不是某台机器的测量结果。

## 一、总览：两种相反的通信需求

本篇把两种需求分成两条线，每条线都先算账、再看实现：第二到五章是 decode 的 TP all_reduce，从「为什么是纯延迟」到 custom all-reduce、后端选择链和 CUDA Graph；第六、七章是 PD 分离的 KV 传输，从「多少字节、为什么不用 NCCL」到 KVConnector 与传输库；第八章把两条线的排障放在一起。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：decode 的 TP all_reduce 与 PD 分离的 KV 传输两条线，各自先算账再看实现，最后合到排障
flowchart TB
    subgraph TP["线一：decode 的 TP all_reduce，延迟的账（第二到五章）"]
        direction TB
        A["<b>算一算：每层多少字节（第二章）</b><br/>• 128 KB 在 NVLink 上不到 1 µs<br/>• NCCL 的固定开销在哪几项<br/>• 17 µs 与 10 µs 的差"]
        B["<b>custom all-reduce 的实现（第三章）</b><br/>• CUDA IPC 共享缓冲区<br/>• 两次 flag barrier，one-shot 与 two-shot<br/>• 为什么不能用于训练"]
        C["<b>后端选择链与 PyNccl（第四章）</b><br/>• CudaCommunicator.all_reduce 的顺序<br/>• PyNccl 绕开 ProcessGroupNCCL<br/>• 对称内存与 NVLS 的区间"]
        D["<b>CUDA Graph 与通信（第五章）</b><br/>• 捕获 all_reduce 的条件<br/>• register_graph_buffers"]
        A -->|"省下的时间在固定开销里"| B
        B -->|"它只是六个后端之一"| C
        C -->|"decode 跑在 CUDA Graph 里"| D
    end
    subgraph KV["线二：PD 分离的 KV 传输，带宽的账（第六、七章）"]
        direction TB
        E["<b>算一算：KV 传输（第六章）</b><br/>• 每 token 每层多少字节<br/>• 一次性还是按层流水，异构 TP 映射<br/>• 为什么不用 NCCL"]
        F["<b>KVConnector 与传输层（第七章）</b><br/>• scheduler 侧与 worker 侧<br/>• NixlConnector：注册、握手、READ、通知<br/>• NIXL 与 UCX、Mooncake Transfer Engine"]
        E -->|"点对点、对端动态、不占 SM：交给单边 RDMA"| F
    end
    G["<b>测一测与比一比（第八章）</b><br/>• TP all_reduce 先看走了哪个后端<br/>• KV 传输慢从路径查到亲和"]
    TP ~~~ KV
    D --> G
    F --> G
    classDef tp fill:#e3f2fd,stroke:#1565c0;
    classDef kv fill:#e8f5e9,stroke:#2e7d32;
    classDef diag fill:#fff3e0,stroke:#ef6c00;
    class A,B,C,D tp;
    class E,F kv;
    class G diag;
```

**说明**：

- **算一算 TP all_reduce**：decode 的消息小到传输时间可以忽略，NCCL 的时间几乎全是每次调用的固定开销，这决定了要换一种实现而不是换一条链路（[第二章](#二算一算decode-阶段-tp-all_reduce-的账)）。
- **custom all-reduce**：让每张卡直接读别人的显存，一个 kernel、两次同步做完，代价是只能在同一 NVLink 域内、只适合小消息（[第三章](#三看一看custom-all-reduce-的实现)）。
- **后端选择链与 PyNccl**：vLLM 按顺序问六个后端接不接这一次，PyNccl 是兜底；对称内存和 NVLS 在更大的消息上接手（[第四章](#四后端选择链与-pynccl)）。
- **CUDA Graph 与通信**：decode 用 CUDA Graph 消掉 kernel 启动开销，通信也要能被捕获，缓冲区地址要在捕获后补注册（[第五章](#五cuda-graph-与通信)）。
- **算一算 KV 传输**：几百 MB 到几 GB、点对点、对端在运行时才知道、不能占 decode 的 SM，四个约束把它推向单边 RDMA（[第六章](#六算一算pd-分离的-kv-传输)）。
- **KVConnector 与传输层**：scheduler 决定传哪些 block，worker 把 block 变成地址交给 NIXL 或 Mooncake，网卡直接读写显存（[第七章](#七看一看kvconnector-与传输层)）。
- **测一测与比一比**：两条线共用同一套硬件，所以检查项从「走了哪条路径」开始，再查亲和与配置（[第八章](#八测一测与比一比推理侧的排障)）。

### 1. 推理里的两条通信路径

![推理里的两条通信路径：上半部分 decode step 中 GPU0～GPU7 的 TP all_reduce 进入 CudaCommunicator.all_reduce，按顺序尝试六个后端；下半部分 PD 分离中 prefill 实例的 KV blocks 经 NIXL → UCX → verbs / GDR 或 Mooncake Transfer Engine 传到 decode 实例](/img/in-post/inference-communication-two-paths.svg)

上半部分是节点内、GPU 之间、每层都发生的集合通信；下半部分是跨节点、实例之间、每个请求发生一次的点对点搬运。两者共享的只有硬件：NVLink 与 IB/RoCE 网卡。软件栈上，前者最终落到一个 CUDA kernel 直接读写对端显存，后者最终落到网卡的 DMA 引擎直接读写显存，两边都没有 NCCL。

**说明**：

- **decode step 的 TP all_reduce**：消息是 batch_tokens × hidden × 2 B，每层两次、每步上百次；NVLink 上这点字节的传输时间不到 1 µs，全部时间是每次调用的固定开销（[第二章](#二算一算decode-阶段-tp-all_reduce-的账)）。
- **`CudaCommunicator.all_reduce`**：一条 if 链，六个后端按固定顺序各自回答"这一次我接不接"；哪些后端存在在启动时就定了，这一次落到谁还取决于字节数（[第四章](#四后端选择链与-pynccl)）。
- **custom all-reduce**：本篇主角。CUDA IPC 把各 rank 的缓冲区互相映射，一个 36 block 的 kernel 直接 `ld.global` 读对端显存，全程只有两次 flag barrier（[第三章](#三看一看custom-all-reduce-的实现)）；它是普通 kernel，所以能原样捕获进 decode 的 CUDA Graph（[第五章](#五cuda-graph-与通信)）。
- **torch symmetric memory**：8 卡 H100 上从 256 KB 接手，用 NVSwitch 的多播地址让交换机做归约（[「对称内存与 NVLS：两条路径」一节](#4-对称内存与-nvls两条路径)）。
- **PyNccl**：ctypes 直调 `libnccl.so`，stream 由调用者传、没有 watchdog 线程，所以捕获期间不会触发非法的 CUDA API（[「PyNccl：ctypes 直调 libnccl.so」一节](#3-pyncclctypes-直调-libncclso)）。
- **NCCL symmetric memory / quick all-reduce / FlashInfer all-reduce**：三个默认不在路上的后端，分别需要 `VLLM_USE_NCCL_SYMM_MEM=1`、ROCm MI300 系列、`VLLM_ALLREDUCE_USE_FLASHINFER=1`（[「`CudaCommunicator.all_reduce` 的调度顺序」一节](#2-cudacommunicatorall_reduce-的调度顺序)）。
- **KV blocks（显存，已 `register_memory`）**：引擎启动时一次性分配、整块注册给传输库，之后每个 block 就是一个传输单位（[「NixlConnector：注册、握手、READ、通知」一节](#2-nixlconnector注册握手read通知)）。
- **NIXL → UCX → verbs / GDR 或 Mooncake Transfer Engine**：统一的"注册—描述—传输—通知"接口加上自动选路，节点内走 `cuda_ipc`、跨节点走 RDMA + GPUDirect（[「NIXL 与 UCX」一节](#3-nixl-与-ucx)）。
- **单边 RDMA READ / WRITE**：NixlConnector 由 decode 侧 READ，Mooncake 由 prefill 侧 WRITE；两者都由网卡 DMA 搬运，对端的 CPU 与 GPU 都不参与（[第六章](#六算一算pd-分离的-kv-传输)、[「Mooncake Transfer Engine」一节](#4-mooncake-transfer-engine)）。
- **KVConnector 两侧**：scheduler 侧决定传哪些 block、什么时候可以释放，worker 侧把 block id 变成地址、发起传输、轮询完成（[第七章](#七看一看kvconnector-与传输层)）。

两条路径上最容易搞混的是这些对象分别由谁创建、活在哪一侧、活多久、谁看得见——custom all-reduce 的缓冲区是"自己的显存但别人也能读"，KV block 是"自己的显存但远端网卡能读"，两者都不是进程私有的：

| 对象 | 谁创建 | 活在哪 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| `Signal` + two-shot 的中间结果区（`meta_ptrs`） | 每个 TP rank 自己：`CustomAllreduce.__init__` → `create_shared_buffer` → `allocate_shared_buffer_and_handle` | 各 rank 的显存，经 IPC 映射进同节点其他 rank 的地址空间 | 引擎进程的一生（`close()` 里 `free_shared_buffer`） | 同一 TP group、同一节点的全部 rank 的 kernel |
| 预注册输入缓冲区（`buffer_ptrs`） | 同上 | 同上 | 同上 | 同上；只有 eager 路径用到，CUDA Graph 下直接用输入地址 |
| IPC 句柄（`cudaIpcMemHandle_t`） | 拥有显存的 rank 导出 | host 内存，经 gloo `cpu_group` 的 `all_gather_object` / `broadcast_object_list` 传递 | 打开一次即用完（C++ 侧 `ipc_handles_` 缓存去重） | 同一 group 的全部 rank |
| `RankData` 槽位（`rank_data`） | `CustomAllreduce.__init__` 分配 8 MB；内容由 `register_buffer` / `register_graph_buffers` 填 | 本 rank 显存 | 进程一生，槽位按注册顺序只增不减 | 只有本 rank 的 kernel 读它 |
| CUDA Graph 里的 kernel 与它的参数 | `capture()` 期间由 `torch.cuda.graph` 捕获 | host 侧的 graph 对象 + 设备上固定的输入 / 输出地址 | 到 graph 被销毁（所以 `ncclCommAbort` 要等它） | 本进程 |
| KV cache block | worker 启动时一次性分配 | 显存；`kv_buffer_device=cpu` 时另有同形状的 pinned host 缓冲区 | 实例一生；单个 block 的归属由 scheduler 按请求分配与回收 | 本 rank 的 kernel；注册给 NIXL 后，握手过的远端 agent 可直接 READ |
| NIXL agent | 每个 worker 进程一个：`NixlConnectorWorker.__init__`，名字是一个 `uuid4` | host 侧的 agent 与 UCX worker，QP 在网卡上 | worker 进程一生（`shutdown` 里 `remove_remote_agent`、`deregister_memory`） | 自己，以及拿到它的 `NixlAgentMetadata` 的远端 agent |
| 本地 / 远端传输描述符列表 | 本地在 `register_local_xfer_handler`，远端在 `add_remote_agent`，都用 `prep_xfer_dlist` | NIXL 内部（host） | 到 `shutdown` 的 `release_dlist_handle` | 本 worker |
| 一次传输的句柄 | `_read_blocks` 里 `make_prepped_xfer("READ", ...)` | host | 到 `check_xfer_state` 返回 `DONE` 后 `release_xfer_handle` | 本 worker |
| `NixlConnectorMetadata` | scheduler 侧 connector 每步 `build_connector_meta` | host 内存，随 `SchedulerOutput` 发给 worker | 一步：`bind_connector_metadata` → 执行 → `clear_connector_metadata` | 本实例的 scheduler 与 worker |

Table: 两条路径上的关键对象：谁创建、活在哪、活多久、谁能看见

### 2. 两本账在推理侧的落点

用[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)的记号，一次 all_reduce 的时间 $$T = \alpha_{\text{eff}} + S/\beta_{\text{eff}}$$。训练的梯度 bucket S 在 25 MB 量级，$$S/\beta$$ 项几十到几百微秒，α 项十几微秒，看的是带宽的账；decode 的 TP all_reduce S 在 128 KB 量级，NVLink 上 $$S/\beta$$ 不到 1 µs，α 项十几微秒，看的是延迟的账。同一个 API，两本账的答案相反：训练希望多 channel、大 chunk、Simple 协议跑满带宽；推理希望一次同步、一个 kernel、最少的步数。

KV 传输回到带宽的账，但和梯度 all_reduce 又不一样：

1. 它不是集合通信，是点对点；
2. 它的对端在运行时才知道；
3. 它不能占用正在做 decode 的 GPU 的 SM；
4. 它要跑满的是每 GPU 一张的 400 Gb/s 网卡，而不是 NVLink。

这四个约束合起来，把它推向[《RDMA 与 GPUDirect》的「六、发送与完成：单边与双边操作」一节](/rdma-and-gpudirect.html#六发送与完成单边与双边操作)讲的单边 RDMA。

![两本账：梯度 bucket 与 decode 的 all_reduce 时间各由什么决定](/img/in-post/inference-communication-two-books.svg)

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 算一算：decode 的 TP all_reduce | 每层多少字节、为什么是纯延迟、NCCL 在这个区间的固定开销有哪些、17 µs 与 10 µs 的差在哪里 |
| 三 | 看一看：custom all-reduce 的实现 | CUDA IPC 共享缓冲区、Signal 与 flag 同步、one-shot 与 two-shot kernel、启用条件、为什么不能用于训练 |
| 四 | 后端选择链与 PyNccl | GroupCoordinator 与 device communicator、`CudaCommunicator.all_reduce` 的精确顺序、PyNccl 为什么绕开 ProcessGroupNCCL、对称内存与 NVLS 的适用区间 |
| 五 | CUDA Graph 与通信 | `all_reduce` 被捕获需要满足什么、`register_graph_buffers` 在做什么 |
| 六 | 算一算：PD 分离的 KV 传输 | 多少字节、什么时候传、传给谁、为什么不用 NCCL |
| 七 | 看一看：KVConnector 与传输层 | scheduler / worker 分工、NixlConnector 的注册与握手与 READ 与通知、NIXL 与 UCX、Mooncake Transfer Engine、host buffer 路径 |
| 八 | 测一测与比一比 | TP `all_reduce` 延迟异常与 KV 传输慢的排障检查项 |
| 九 | 本文小结与 comm-probe 增量 | `tp_ar_bench.py` 与 `kv_xfer/` |
| 十 | 自测 | 5 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、算一算：decode 阶段 TP all_reduce 的账

### 1. 每层多少字节

张量并行把每个 Transformer 层切成两段需要归约的地方：attention 的输出投影之后、MLP 的 down projection 之后，各一次 all_reduce，归约的张量形状是 `[batch_tokens, hidden]`。decode 阶段每个请求一步只产生一个 token，所以 `batch_tokens` 就是并发请求数：

$$
S = \text{batch\_tokens} \times \text{hidden} \times \text{dtype\_bytes}
$$

以 Llama-3-70B 为例，hidden = 8192，BF16：

| batch | 每层 all_reduce 字节数 | 备注 |
|---:|---|---|
| 1 | 8192 × 2 = 16 KB | |
| 8 | 8 × 8192 × 2 = 128 KB | 总纲核心问题里的数字 |
| 32 | 512 KB | |
| 128 | 2 MB | |

Table: Llama-3-70B 各 batch 下每层 all_reduce 的字节数

80 层 × 2 次 = 每个 decode step 160 次 all_reduce。batch 8 时每步通信总量 20 MB，但这 20 MB 是 160 次 128 KB，不是一次 20 MB——这是全部问题的来源。

![一个 decode step 里的 160 次 all_reduce](/img/in-post/inference-communication-ar-per-step.svg)

### 2. α-β 模型下这是纯延迟

8 卡 H100 NVSwitch，NVLink 每 GPU 双向合计 900 GB/s，单向 450 GB/s（标称）。用 ring all_reduce，每个 rank 收发 $$\frac{2(n-1)}{n} S = 1.75 \times 128\ \text{KB} = 224\ \text{KB}$$，带宽项：

$$
\frac{224\ \text{KB}}{450\ \text{GB/s}} \approx 0.5\ \mu\text{s}
$$

用 one-shot（每张卡直接读所有人的数据），每个 rank 读 7 份远端的 128 KB 共 896 KB，带宽项约 2 µs。两个数字都远小于任何一次同步的固定开销。[《集合通信原语与代价模型》的「α-β 模型」一节](/collective-communication-primitives-and-cost-model.html#二α-β-模型)给的判据是：当 $$S/\beta \ll \alpha$$ 时时间由 α 决定；这里固定开销是十几微秒，带宽项只有零点几到两微秒，差一个数量级左右。结论是：**decode TP all_reduce 的优化目标只有一个，压低每次调用的固定开销，带宽怎样都无关**。

放回 decode step 的总时间里看，70B 模型 TP8 每张卡放 17.5 GB 权重，每步至少要把权重从 HBM 读一遍，H100 HBM3 约 3.35 TB/s（标称），下界约 5.2 ms。如果 160 次 all_reduce 每次 17 µs，通信 2.7 ms，是读权重下界的一半；每次 10 µs，通信 1.6 ms，每步省约 1.1 ms。这就是 vLLM 愿意为此维护一个自己的 kernel 的原因（两个数字怎么来的见本章第 4 小节：17 µs 对应的是传统 NCCL ring 路径，开了 NCCL 对称内存之后账要重算）。

![decode 的 all_reduce 是纯延迟：带宽项、α 与一个 step 的分量](/img/in-post/inference-communication-decode-budget.svg)

### 3. NCCL 在这个区间的固定开销

NCCL 自己的调优表给出了它对小消息延迟的估计。`src/graph/tuning.cc` 里 `ncclTunerConstantsDefaults` 的 `baseLatencies` 和 `hwLatencies`（单位 µs，NCCL 2.28.9 的默认常数，用于算法选择，非实测）：

| 常数 | 算法 | LL | LL128 | Simple |
|---|---|---:|---:|---:|
| baseLatencies（一次 collective 的基础开销） | Tree | 6.8 | 14.0 | 8.4 |
| ^^ | Ring | 6.6 | 14.0 | 8.4 |
| hwLatencies[NVLINK]（每一步的链路开销） | Tree | 0.6 | 1.25 | 4.0 |
| ^^ | Ring | 0.6 | 1.9 | 3.4 |
| ^^ | NVLS | - | - | 25 |

Table: NCCL 2.28.9 `ncclTunerConstantsDefaults` 的小消息延迟常数（µs）

同一文件里对单节点 ring 的延迟公式是 `baseLatencies + nsteps × intraLat`，all_reduce 的 `nsteps = 2(n-1)`。8 卡：

| 算法 + 协议 | baseLatency + nsteps × intraLat | 延迟 |
|---|---|---|
| Ring + LL | 6.6 + 14 × 0.6 | ≈ 15.0 µs |
| Ring + LL128 | 14.0 + 14 × 1.9 | ≈ 40.6 µs |
| Ring + Simple | 8.4 + 14 × 3.4 | ≈ 56.0 µs |
| Tree + LL | 6.8 + 2 × 7 × 0.6 | ≈ 15.2 µs |
| NVLS + Simple | — | 25 µs |

Table: 8 卡单节点各算法与协议组合的 all_reduce 延迟估算（按 `ncclTunerConstantsDefaults` 的常数代入公式推算，不是实测）

这些数字是 NCCL 的模型，不是测量，但它说明 NCCL 自己认为 8 卡 128 KB 的 all_reduce 在 NVLink 上最好也要 15 µs 左右，而且这 15 µs 由两部分组成：约 6～8 µs 的基础开销，加上 14 步每步 0.6 µs 的串行同步。把这个 15 µs 拆开，NCCL 在这个区间要付的固定成本有：

- **host 侧入队与 kernel 启动。** `src/enqueue.cc` 的 `ncclLaunchPrepare` 构建 kernel plan、`ncclLaunchKernel` 用 `cuLaunchKernelEx` 启动 `ncclDevKernel_AllReduce_*`；在 ProcessGroupNCCL 之上还有 Work 对象、event 记录、stream 依赖的建立（[《PyTorch 的通信栈》的「四、stream 语义：一次 all_reduce 的 stream/event 之舞」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#四stream-语义一次-all_reduce-的-streamevent-之舞)）。这是几微秒的 CPU 时间，并且在 CPU 侧串行，和 GPU 上前一个 kernel 的尾部不一定重叠。
- **算法的步数。** ring 的 $$2(n-1) = 14$$ 步、tree 的 $$2 \log_2 n$$ 级，每一步都是一次"等对端 flag 到达→读数据→归约→写给下一个→写 flag"，NVLink 上每步 0.6 µs 是 LL 协议下的最优值。
- **协议开销。** LL 协议为了免掉内存屏障，8 字节数据搭 8 字节 flag，带宽效率 50%；对 128 KB 无所谓，但它把每个 chunk 的传输拆成大量 16 字节原子写，每一步的 0.6 µs 就是这样来的。LL128 和 Simple 带宽高但每步更慢。
- **proxy 线程。** 节点内 NVLink P2P 传输由 GPU kernel 直接完成，proxy 线程只参与连接建立（`src/transport/p2p.cc` 的 `ncclProxyConnect` / `ncclProxyCallBlocking` 都在 setup 阶段），数据路径不经过 CPU；proxy 的固定开销属于跨节点场景，8 卡节点内的 TP 不付这笔账。但一旦 TP 跨节点，每步都要经过 proxy 提交 RDMA 请求并轮询完成，延迟跳到几十微秒。

![NCCL 在小消息上的固定开销：基础开销加 14 步串行握手](/img/in-post/inference-communication-nccl-latency-parts.svg)

### 4. 17 µs 与 10 µs：7 µs 省在哪里

两边用同一套常数来估。NCCL 一侧直接用上一小节的调优表；custom all-reduce 没有现成的模型，借用同样的基础开销 6.6 µs 和同样的每次握手 0.6 µs。都是推算，不是实测。

这笔账有个前提：**NCCL 一侧是未启用 symmetric memory 的传统 ring**。开了 symmetric memory 之后，8 卡上 custom all-reduce 只在 32–64 KB 这一段占优，**128 KB 起就交回 NCCL**。依据是 vLLM v0.23.0 的 `all_reduce_utils.py` 在 `NCCL_SYMM_MEM_ALL_REDUCE_CONFIG` 上方记下的 8 卡基准：2K–16K 是 NCCL 对称内存更快（1.35–1.48 倍），32K–64K 是 custom AR 更快，128K–1G 又是 NCCL 对称内存更快（1.12–6.14 倍）；配置里给 8 卡的 `custom_ar_preferred_ranges` 因此正是 `(16 KiB, 128 KiB)`，`always_use_above_world_size` 是 8。也就是说本章反复举的那个 128 KB，在开了对称内存的 8 卡机器上已经交回 NCCL 了。下面这张表拆的是传统 ring 路径慢在哪，它解释的是机制；具体某一次调用走谁，看[第四章的后端选择链](#四后端选择链与-pynccl)。

一次 128 KB 的 all_reduce，逐项对比：

| 开销 | NCCL（Ring + LL） | custom all-reduce（one-shot） | NCCL 多付 |
|---|---:|---:|---:|
| 基础开销 | 6.6 µs | 6.6 µs（假设与 NCCL 相同） | 0 |
| 同步 | 14 步握手 × 0.6 = 8.4 µs | 2 次 barrier × 0.6 = 1.2 µs | 7.2 µs |
| 搬数据 | 128 KB ÷ 80.6 GB/s ≈ 1.6 µs | 读 7 × 128 KB，÷ 450 GB/s ≈ 2.0 µs | −0.4 µs |
| 合计 | 约 17 µs | 约 10 µs | 约 7 µs |

Table: 8 卡 128 KB all_reduce 的开销逐项对比（按 NCCL 调优常数推算，非实测）

**说明**：

- **同步是差额的全部来源**：ring 的第 k 步要等第 k−1 步的结果，14 次握手只能一次接一次。one-shot 里 8 张卡的数据都已经在自己的显存里，每张卡在起始 barrier 一次等齐 7 个对端，读完、加完，再过一次结束 barrier。
- **搬数据上 custom all-reduce 反而多付一点**：它每张卡要读 7 份完整数据，共 896 KB；ring 每张卡只收 224 KB。80.6 GB/s 是 NCCL 给 Ring + LL 估的算法带宽。custom all-reduce 直接用 `ld.global` 读对端显存，中间不经过 channel buffer，按 NVLink 单向 450 GB/s 算，才把多读的字节补回来。
- **host 侧的启动不在差额里**：vLLM 走 NCCL 时用的是 PyNccl，直接调 `ncclAllReduce`，不经 ProcessGroupNCCL，两边都是启动一个 kernel。decode 阶段又几乎全部在 CUDA Graph 里回放，启动成本两边都在捕获时付掉了。只有经 ProcessGroupNCCL 调用时，NCCL 一侧才会多出 Work 对象和 event 的几微秒，而且那些调用不能被捕获，这是 vLLM 不用它的原因（[第四章](#四后端选择链与-pynccl)）。

所以这 7 µs 是用"多读字节"换"少等几次"：消息小的时候划算，消息大了就倒过来。这是核心问题的第一半答案；第二半——为什么不能用到训练上——放到[第三章](#三看一看custom-all-reduce-的实现)看完实现之后回答。

![8 卡 128 KB all_reduce：NCCL 与 custom all-reduce 的时间各花在哪几段](/img/in-post/inference-communication-nccl-vs-custom-time.svg)

## 三、看一看：custom all-reduce 的实现

vLLM 的 custom all-reduce 分三层：CUDA kernel、host 类与 `Signal` / `RankData` / barrier 原语都在同一个头文件 `csrc/custom_all_reduce.cuh`，torch 算子绑定在 `csrc/libtorch_stable/custom_all_reduce.cu`，Python 侧的启用判断与缓冲区管理在 `vllm/distributed/device_communicators/custom_all_reduce.py` 的 `CustomAllreduce` 类。

### 1. IPC 与共享缓冲区：让一张卡读到别人的显存

[《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》](/hardware-interconnect-pcie-nvlink-and-topology.html)讲过 GPUDirect P2P：同一节点内有 NVLink 或 PCIe P2P 能力的两张卡，一张卡的 kernel 可以直接解引用另一张卡显存的地址。跨进程使用它需要 CUDA IPC：拥有者用 `cudaIpcGetMemHandle` 把一段 `cudaMalloc` 的显存导出为句柄，其他进程用 `cudaIpcOpenMemHandle` 打开得到本进程地址空间里的指针。vLLM 的每个 TP rank 是一个进程，所以全部走这条路。

`csrc/libtorch_stable/custom_all_reduce.cu` 的 `allocate_shared_buffer_and_handle` 分配一块显存并导出句柄；Python 侧 `CustomAllreduce.create_shared_buffer` 用 `dist.all_gather_object` 在 CPU group（gloo）上交换句柄，再对每个远端句柄调用 `open_mem_handle`（内部是 `cudaIpcOpenMemHandle(..., cudaIpcMemLazyEnablePeerAccess)`），得到一个长度为 world_size 的指针列表——第 i 项是 rank i 那块缓冲区在本进程里的地址。

> [!NOTE] Java 经验参照：映射同一块内存的两个进程
> 一块内存、两个进程、各自一个指针，这件事在 Java 里做过：两个进程 `FileChannel.map` 同一个文件（或 `/dev/shm` 下的一个文件）各拿到一个 `MappedByteBuffer`，底层是同一批物理页，一边写另一边就看得见，而"同一个文件"这个约定是进程外带传递的。CUDA IPC 换了三个地方：映射进来的不是本机内存，而是**另一张卡**的显存，解引用要经 NVLink 或 PCIe；外带传递的不是路径而是 `cudaIpcMemHandle_t`，这里走 gloo 的 CPU group 交换；可见性没有操作系统替你管——跨卡什么时候看得见要靠下一节的 flag 与 release / acquire 自己做。

`CustomAllreduce.__init__` 创建两组这样的共享缓冲区：

```python title="CustomAllreduce.__init__ 创建两组共享缓冲区"
# vllm/distributed/device_communicators/custom_all_reduce.py，CustomAllreduce.__init__，有删节
self.meta_ptrs = self.create_shared_buffer(
    ops.meta_size() + max_size, group=group, uncached=True
)
# ...
self.buffer_ptrs = self.create_shared_buffer(max_size, group=group)
# ...
self.rank_data = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=self.device)
self._ptr = ops.init_custom_ar(self.meta_ptrs, self.rank_data, rank, self.fully_connected)
ops.register_buffer(self._ptr, self.buffer_ptrs)
```

- `meta_ptrs`：每个 rank 一块，前面 `sizeof(Signal)` 字节是同步用的 flag（`meta_size()` 返回 `sizeof(vllm::Signal)`），后面 `max_size` 字节是 two-shot 用的中间结果区。C++ 侧的 `CustomAllreduce` 类注释把它画成 `| -- sizeof(Signal) -- | ------ a few MB ----- |`。
- `buffer_ptrs`：每个 rank 一块预注册的输入缓冲区。eager 模式下输入张量的地址每次不同、没有 IPC 句柄，所以先 `cudaMemcpyAsync` 到这块已注册的缓冲区再做归约（`all_reduce` 绑定函数里 `if (reg_buffer) cudaMemcpyAsync(...)`）。CUDA Graph 模式下不需要这一步，见[第五章](#五cuda-graph-与通信)。
- `rank_data`：8 MB 的设备端数组，存放 `RankData` 结构——每个已注册缓冲区在所有 rank 上的地址列表。kernel 拿到一个 `RankData*` 就知道 8 张卡各自的数据在哪里。

```cpp title="custom_all_reduce.cuh：RankData 与 RankSignals"
// csrc/custom_all_reduce.cuh
struct __align__(16) RankData { const void* ptrs[8]; };
struct __align__(16) RankSignals { Signal* signals[8]; };
```

下图是这三组东西（以 world_size = 4、rank 0 的进程为视角）：每个 rank 拥有一块 meta 与一块 buffer，其他 rank 经 IPC 映射拿到它们在自己地址空间里的指针；`RankData` 的一个槽位就是"同一个逻辑缓冲区在 4 张卡上的 4 个地址"，kernel 拿到它就能直接解引用：

![rank 0 进程里的三组指针（world_size = 4）：meta_ptrs[i] 指向 rank i 的 meta 块（Signal + max_size 字节的 tmp buffer），buffer_ptrs[i] 指向 rank i 的预注册输入缓冲区，rank_data 槽位 k 的 ptrs[0..3] 分别指向 GPU0～GPU3 显存](/img/in-post/inference-communication-rank-pointers.svg)

### 2. Signal 与 flag 同步：barrier_at_start 与 barrier_at_end

没有 NCCL，跨卡同步靠 flag。`Signal` 结构（同一文件 `csrc/custom_all_reduce.cuh`，8 是硬编码的最大 rank 数）：

```cpp title="custom_all_reduce.cuh：Signal 结构"
constexpr int kMaxBlocks = 36;
using FlagType = uint32_t;
struct Signal {
  alignas(128) FlagType start[kMaxBlocks][8];
  alignas(128) FlagType end[kMaxBlocks][8];
  alignas(128) FlagType _flag[kMaxBlocks];  // incremental flags for each rank
};
```

每个 block、每个对端 rank 一个计数器，`start` 与 `end` 两组。源码注释解释为什么要两组：一个 rank 的 block 可能已经到达第二个同步点，而另一个 rank 的 block 还在等第一个同步点，如果共用一个计数器，前者的 `+1` 会破坏后者的等待条件。`_flag` 是本地单调递增的期望值，每次 barrier 自增 1，`uint32_t` 溢出是良定义的。

`barrier_at_start` 的逻辑（同文件，CUDA 分支）：

```cpp title="barrier_at_start 的逻辑"
template <int ngpus>
DINLINE void barrier_at_start(const RankSignals& sg, Signal* self_sg, int rank) {
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < ngpus) {
    auto peer_counter_ptr = &sg.signals[threadIdx.x]->start[blockIdx.x][rank];
    auto self_counter_ptr = &self_sg->start[blockIdx.x][threadIdx.x];
    st_flag_volatile(peer_counter_ptr, flag);            // 写到对端显存：我到了
    while (ld_flag_volatile(self_counter_ptr) != flag);  // 自旋等对端写到我这里
  }
  __syncthreads();
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}
```

block 里前 `ngpus` 个线程各负责一个对端：线程 i 把 `flag` 写到 rank i 的 `Signal` 里属于本 rank 的槽位（一次经 NVLink 的远端 store），然后自旋读本地槽位直到 rank i 也写过来。这是一次 all-to-all 的 flag 交换，延迟约等于一次 NVLink 往返。`barrier_at_end` 结构相同但用 `end` 数组，并且在非最终同步时用 `st.release.sys` / `ld.acquire.sys`（`st_flag_release` / `ld_flag_acquire`）保证前面的数据写入对对端可见；最终同步（`final_sync = true`）不需要可见性保证，用 volatile 版本更快。ROCm 分支用 `__scoped_atomic_store_n` / `__scoped_atomic_load_n` 实现同样语义。

把 4 个 rank 同一个 block 的 `start` 槽位排成矩阵，这次 flag 交换的形状是每个 rank **写一行、读一列**：

![barrier_at_start 的 flag 矩阵：block b、world_size = 4，行是写入者 rank，列是 Signal 所在的 rank；rank 0 写第 0 行、读第 0 列](/img/in-post/inference-communication-flag-matrix.svg)

- 每个 rank 写一行 = 线程 i 向 rank i 做一次远端 store（i = 自己时是本地）；读一列 = 线程 i 自旋 volatile load 本地槽位 `[i]`。
- `end[b]` 是另一张同形矩阵；`_flag[b]` 每次 barrier +1，一次调用里 start、end 各一次，共 +2。start 期望 f 时，start 矩阵里残留的是上一次调用写的 f − 2（f − 1 是上一次调用写进 end 矩阵的值），不会误触发。

{% include anim.html name="inference-communication-custom-all-reduce-and-kv-transfer-flag-barrier-steps" title="一次调用里 start 与 end 两次 flag 交换的逐步演示（缩小为 world_size = 4、block 0）" %}

> [!NOTE] Java 经验参照：volatile 自旋与 release / acquire
> 用一个标志位让一方写、另一方在循环里反复读到它变化，这个形状和 Java 里拿一个 volatile 字段做线程间等待是一样的：两边都不能让编译器把循环里的读优化成一次。对不上的是内存序。Java 的 volatile 读写自带 release / acquire 语义，写标志之前的全部修改对读到标志的线程都可见；CUDA 的 `st.volatile.global` / `ld.volatile.global` 只保证不缓存、不被优化掉，不保证前面的数据写已经对对端可见。所以源码在两处用了不同的原语：`barrier_at_start` 是 kernel 里第一次同步、前面没有要公开的写入，用便宜的 volatile 版本（注释写明"不需要为之前的访存提供可见性保证"）；two-shot 中间那次同步要等 reduce_scatter 的结果对所有对端可见，必须换成 `st.release.sys` / `ld.acquire.sys`，相当于 Java 里把普通写换成 `VarHandle.setRelease` 再配 `getAcquire`。

[《NCCL 架构：拓扑探测、channel、算法与协议》的「七、算法与协议」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#七算法与协议)讲过 NCCL 的 LL 协议也是用 flag 免屏障。区别在于：NCCL 的 flag 跟着每 8 字节数据走，是数据通道的一部分；custom all-reduce 的 flag 只在 kernel 开头和结尾各交换一次，数据通道是裸的 `ld.global`。

### 3. one-shot 与 two-shot kernel

`csrc/custom_all_reduce.cuh` 里两个 kernel。**one-shot**（`cross_device_reduce_1stage`）：

```cpp title="cross_device_reduce_1stage"
template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_1stage(RankData* _dp, RankSignals sg, Signal* self_sg,
                               T* __restrict__ result, int rank, int size) {
  using P = typename packed_t<T>::P;   // 16 字节向量，BF16 时 8 个元素
  using A = typename packed_t<T>::A;   // 对应的 float 累加器
  auto dp = *_dp;
  barrier_at_start<ngpus>(sg, self_sg, rank);
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += gridDim.x * blockDim.x) {
    ((P*)result)[idx] = packed_reduce<P, ngpus, A>((const P**)&dp.ptrs[0], idx);
  }
  barrier_at_end<ngpus, true>(sg, self_sg, rank);
}
```

每个线程处理 16 字节：从 8 个 rank 的输入各读一个 16 字节向量（7 次经 NVLink 的远端 load），在 fp32 累加，转回 BF16 写到本地输出。全 kernel 两次 barrier。源码注释特别说明不重排地址，让所有 rank 以相同顺序累加，结果 bit 级一致——训练里 `NCCL_ALGO` 不同导致数值不同的问题（[《nccl-tests、调优与排障》的「八、正确性问题」一节](/nccl-tests-tuning-and-debugging-hangs.html#八正确性问题)）在这里不存在。

**two-shot**（`cross_device_reduce_2stage`）：先 reduce_scatter 再 all_gather。每个 rank 负责 `size / ngpus` 那一段：读 8 个 rank 该段的数据归约，写到自己 `Signal` 后面的临时区（`get_tmp_buf`）；`barrier_at_end` 同步（非最终，带 release/acquire）；然后每个线程从 8 个 rank 的临时区各读回一段拼成完整结果。源码注释强调两个阶段必须用相同的 `tid` 处理相同的下标，因为跨设备可见性只在相同 tid 的线程之间有保证。

两种 kernel 的数据流放在一起对照（world_size = 4，输入切成 4 段 c0..c3）：

![one-shot 与 two-shot 的数据流对照（world_size = 4，输入切成 c0..c3）：one-shot 在两次 barrier 之间每个 rank 读全部 4 份输入算出完整结果；two-shot 阶段 1 每个 rank 只归约自己那一段写进 tmp，barrier_at_end 之后阶段 2 从 4 个 rank 的 tmp 读回拼成 result](/img/in-post/inference-communication-oneshot-twoshot.svg)

两者的选择在 `CustomAllreduce::allreduce`（同文件）的 `REDUCE_CASE` 宏里，可用环境变量 `VLLM_CUSTOM_ALLREDUCE_ALGO`（取值 `1stage` / `oneshot` / `2stage` / `twoshot`）强制：

```cpp title="REDUCE_CASE：按 world size 与字节数选 kernel"
if (world_size_ == 2) {
  KL(ngpus, cross_device_reduce_1stage);
} else if (fully_connected_) {
  if ((world_size_ <= 4 && bytes < 512 * 1024) ||
      (world_size_ <= 8 && bytes < 256 * 1024)) {
    KL(ngpus, cross_device_reduce_1stage);
  } else {
    KL(ngpus, cross_device_reduce_2stage);
  }
}
```

用两本账解释这个阈值。one-shot 每个 rank 读 $$(n-1) S$$ 字节远端数据，two-shot 读 $$\frac{n-1}{n} S$$ 两次共 $$\frac{2(n-1)}{n} S$$；n = 8 时前者是后者的 4 倍。但 one-shot 的两次 barrier 都是便宜的 volatile 版本，数据只经过一次"读—归约—写"；two-shot 的第二次 barrier 带 release/acquire 语义（要等 reduce_scatter 的结果对所有对端可见），数据还要多经过一轮中间缓冲区的写与远端读。S 小时同步占主导选 one-shot，S 大时读量占主导选 two-shot；8 卡的切换点 256 KB 对应"多读 $$\frac{7 \cdot 256 - 1.75 \cdot 256}{450} \approx 3\ \mu\text{s}$$ 字节的时间开始超过一次 barrier"。这和[《集合通信原语与代价模型》的「六、tree all_reduce 与 double binary tree」一节](/collective-communication-primitives-and-cost-model.html#六tree-all_reduce-与-double-binary-tree)里 ring 与 tree 的取舍是同一个道理：步数换带宽。

kernel 最多用 36 个 block，每个 512 线程（`kMaxBlocks = 36`，`defaultBlockLimit = 36`，ROCm 为 16）。每个线程处理 16 字节，所以 block 数是 min(36, 字节数 ÷ 16 ÷ 512)：16 KB 用 2 个，128 KB 用 16 个，288 KB 起才用满 36 个。源码注释说这是在 A100 / A10 / A30 / T4 / V100 上网格搜索的结果，猜测是太多 SM 同时发 NVLink 请求会造成争用。这也意味着 all_reduce 期间绝大多数 SM 空闲——对 decode 这种 memory-bound 的场景没有损失。

### 4. 启用条件

`CustomAllreduce.__init__` 与 `should_custom_ar` 一起决定它是否被使用。排障时"custom AR 为什么没生效"就是对着这个清单查：

| 条件 | 源码位置 / 日志 |
|---|---|
| custom op 库可用（`ops.meta_size()` 不抛异常） | `custom_all_reduce.py` 模块级 try；否则 "Custom allreduce is disabled because of missing custom allreduce library" |
| group 是非 NCCL 的 CPU group | `assert dist.get_backend(group) != dist.Backend.NCCL` |
| group 不跨节点 | `in_the_same_node_as(group, source_rank=0)`；否则 warning "spans across nodes" |
| world_size ∈ `_SUPPORTED_WORLD_SIZES` | `[2, 4, 6, 8]`；否则 warning "unsupported world size"<br/>（kernel 侧 `REDUCE_CASE` 同样只有 2/4/6/8） |
| 同一节点内 NVLink 全互联 | `is_fully_connected`：`pynvml.nvmlDeviceGetP2PStatus(..., NVML_P2P_CAPS_INDEX_NVLINK)` 对每一对 GPU 都返回 `NVML_P2P_STATUS_OK`（`vllm/platforms/cuda.py`）<br/>world_size > 2 且非全互联 → "not supported on more than two PCIe-only GPUs"<br/>`should_custom_ar` 里再查一次：world_size == 2 或 fully_connected 才返回 True |
| P2P 实际可用 | `_can_p2p` → `gpu_p2p_access_check`（`all_reduce_utils.py`）：真的开两个进程用 IPC 写一块显存再读回来验证；结果缓存在 `VLLM_CACHE_ROOT` 下 `gpu_p2p_access_cache_for_*.json`<br/>`VLLM_SKIP_P2P_CHECK` 运行时默认按 1 解析（`envs.py` 里声明的默认值是 False，但 getenv 兜底是 "1"），此时只信 `torch.cuda.can_device_access_peer`；源码注释建议排障时设为 0 做真实探测 |
| 输入字节数 < max_size | 默认 8 MB；启用 torch symm mem 时按 `CUSTOM_ALL_REDUCE_MAX_SIZES` 收紧（H100 8 卡 256 KB、4 卡 32 MB；见[第四章](#四后端选择链与-pynccl)） |
| 输入字节数是 16 的倍数、weak contiguous | `should_custom_ar` |
| `ParallelConfig.disable_custom_all_reduce` 为 False | `vllm/config/parallel.py`；CLI `--disable-custom-all-reduce`<br/>`VLLM_BATCH_INVARIANT=1` 会强制置 True；平台 `use_custom_allreduce()` 为 False 或 nnodes > 1 也会 |

Table: custom all-reduce 的启用条件清单

`is_fully_connected` 要求每一对 GPU 之间都有 NVLink 直连（NVSwitch 机器满足），因为 one-shot 的每个线程要同时读 7 个对端，任何一对走 PCIe 都会拖慢全部。源码注释说明了为什么两卡例外：两张 PCIe 直连的卡上 custom AR 仍然比 NCCL 好，四张以上 PCIe 卡则"提升很小"。

```mermaid
%% 图：custom all-reduce 用不用得上：启动时判一次的条件，与每次调用再判的条件
flowchart TB
    subgraph init["启动时：CustomAllreduce.__init__，只判一次"]
        I1["<b>开关与分组</b><br/>• disable_custom_all_reduce 为 False<br/>• custom op 库能加载<br/>• group 不是 NCCL 后端、不跨节点<br/>• 下面依次判：world_size 是 2、4、6、8；全互联或只有 2 卡；P2P 实测可用"]
        I2{"卡数合规？"}
        I3{"全互联？"}
        I4{"P2P 可用？"}
        I5["<b>启用</b><br/>• 建 IPC 共享缓冲区<br/>• 开了 torch symm mem：max_size 收紧，H100 8 卡 256 KB"]
        I1 --> I2
        I2 -->|"是"| I3
        I3 -->|"是"| I4
        I4 -->|"是"| I5
        OFF["<b>整个进程不用 custom AR</b><br/>• 日志里有对应的 warning<br/>• 例：8 张 PCIe 卡、world_size 为 3"]
        I2 -->|"否"| OFF
        I3 -->|"否"| OFF
        I4 -->|"否"| OFF
    end
    subgraph call["每次调用：should_custom_ar"]
        C1{"够小？"}
        C2{"对齐？"}
        C3["<b>走 custom AR</b><br/>• 条件：字节数小于 max_size，16 B 对齐且 weak contiguous<br/>• 例：batch 8 的 128 KB，8 卡 one-shot"]
        C1 -->|"是"| C2
        C2 -->|"是"| C3
        NEXT["<b>这一次交给链上的下一个后端</b><br/>• 例：batch 32 的 512 KB 交给 torch symm mem"]
        C1 -->|"否"| NEXT
        C2 -->|"否"| NEXT
    end
    I5 --> C1
    classDef dec fill:#fff8e1,stroke:#f9a825;
    classDef ok fill:#e8f5e9,stroke:#2e7d32;
    classDef bad fill:#ffebee,stroke:#c62828;
    class I2,I3,I4,C1,C2 dec;
    class I5,C3 ok;
    class OFF,NEXT bad;
```

### 5. 为什么不能用在训练的梯度同步上

custom all-reduce 的每一个设计选择都以"小消息、节点内、固定地址、延迟优先"为前提，梯度同步逐条违反：

- **消息大小。** 梯度 bucket 25 MB 量级，超过 `max_size`（默认 8 MB）；即使放宽，one-shot 每 rank 要读 $$(n-1)S = 175\ \text{MB}$$，two-shot 也没有 pipeline，最多 36 个 block，跑不满 NVLink 带宽。NCCL 的多 channel、chunk 流水、LL128/Simple 协议就是为这个区间设计的，[《NCCL 架构》的「八、调优模型：NCCL 如何估算时间」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#八调优模型nccl-如何估算时间)算过它能逼近链路上限。
- **只能节点内。** 数据通道是 `ld.global` 解引用 IPC 映射的对端地址，这要求所有参与者在同一个 PCIe/NVLink 地址域里。跨节点没有这个能力（`CustomAllreduce.__init__` 用 `in_the_same_node_as` 直接拒绝跨节点的 group），而训练几乎总是跨节点。
- **内存注册与 IPC 约束。** 输入必须是 IPC 注册过的地址：eager 模式先拷到 `buffer_ptrs`，多一次 `cudaMemcpyAsync`（源码注释估计 ≤ 1% 延迟，对 128 KB 成立，对 25 MB 不成立）；CUDA Graph 模式要求捕获期间的地址固定并在捕获后集体交换句柄。训练的梯度 buffer 由 Caching Allocator 管理，地址随迭代变化，[《PyTorch 的通信栈》的「五、输入 tensor 的生命周期与 caching allocator」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#五输入-tensor-的生命周期与-caching-allocator)讲过这正是 `recordStream` 问题的来源。
- **缓冲区上限。** two-shot 的中间结果放在 `Signal` 后面那块 `max_size` 大小的区域里，`rank_data` 一共 8 MB，按每组 8 × 8 字节算最多存 131072 组地址（Python 侧源码注释，并说最大的模型也只用到不到 10000 组）。这些都是为"一个模型几千次 all_reduce、每次几百 KB"设计的容量。
- **没有重叠、没有归约算子选择、没有容错。** kernel 只做 sum，没有 `ReduceOp` 选择；自旋等待的 barrier 没有 timeout，一张卡挂了其他卡永远自旋——[《nccl-tests、调优与排障》的「六、hang 的分类与定位工具」一节](/nccl-tests-tuning-and-debugging-hangs.html#六hang-的分类与定位工具)讲的 watchdog 与 Flight Recorder 在这里都不存在。推理引擎可以接受这些（一张卡挂了整个实例都要重启），训练不行。

custom all-reduce 是把 NCCL 在 P2P transport + LL 协议 + 单 channel 下的行为，去掉所有为大消息、多节点、通用性付出的固定开销之后剩下的最小实现。它赢在减法，减掉的恰好是训练需要的。

![custom AR 的五条前提：decode 全满足，梯度同步全违反](/img/in-post/inference-communication-train-vs-decode.svg)

## 四、后端选择链与 PyNccl

### 1. GroupCoordinator 与 device communicator

`vllm/distributed/parallel_state.py` 的 `GroupCoordinator` 是 vLLM 对一组进程的封装：它同时持有一个 `cpu_group`（gloo 后端的 `ProcessGroup`，用于交换 IPC 句柄、广播对象等控制面通信）、一个 `device_group`（NCCL 后端，作为兜底），以及一个 `device_communicator`。TP、PP、DP、EP 各是一个 `GroupCoordinator`，由 `initialize_model_parallel` 创建，`get_tp_group()` / `get_pp_group()` / `get_dp_group()` / `get_ep_group()` 返回。

`device_communicator` 在 `GroupCoordinator.__init__` 里由 `current_platform.get_device_communicator_cls()` 解析出类名后实例化，CUDA 平台上是 `CudaCommunicator`，构造参数带 `unique_name`——这个名字决定了哪些后端可用：

```python title="CudaCommunicator.__init__：unique_name 决定可用后端"
# vllm/distributed/device_communicators/cuda_communicator.py，CudaCommunicator.__init__，有删节
if "tp" not in unique_name:
    # custom allreduce or torch symm mem can be used only by tp
    use_custom_allreduce = False
    use_torch_symm_mem = False
    use_flashinfer_allreduce = False
else:
    from vllm.distributed.parallel_state import _ENABLE_CUSTOM_ALL_REDUCE
    use_custom_allreduce = _ENABLE_CUSTOM_ALL_REDUCE
    use_torch_symm_mem = envs.VLLM_ALLREDUCE_USE_SYMM_MEM
    use_flashinfer_allreduce = envs.VLLM_ALLREDUCE_USE_FLASHINFER
    # ...
```

只有 TP group 才会创建 custom all-reduce 等快速后端；PP 的 send/recv、DP 的同步都只走 PyNccl。`_ENABLE_CUSTOM_ALL_REDUCE` 是 `parallel_state.py` 的模块级开关，`gpu_worker.py` 在初始化时用 `set_custom_all_reduce(not parallel_config.disable_custom_all_reduce)` 设置。

模型代码调用 `tensor_model_parallel_all_reduce(x)`（`vllm/distributed/communication_op.py`）→ `get_tp_group().all_reduce(x)`。`GroupCoordinator.all_reduce` 里有一个分叉：`use_custom_op_call` 为真时走 `torch.ops.vllm.all_reduce(input_, group_name=...)` 这个注册的自定义算子，再由 `parallel_state.all_reduce` 按 `group_name` 查回 coordinator 调用 `_all_reduce_out_place`。源码注释说明了原因：Dynamo 不能把任意 Python 对象传进自定义算子，只能传字符串；自定义算子也不支持原地修改，所以 vLLM 的 all_reduce 全部是 out-of-place。这是 `torch.compile` 与 CUDA Graph 对通信层的第一个约束。

![GroupCoordinator 里有什么：TP 组才有快速后端](/img/in-post/inference-communication-group-coordinator.svg)

### 2. CudaCommunicator.all_reduce 的调度顺序

`CudaCommunicator.all_reduce` 是一条 if 链，每个后端有自己的 `should_*` 判断，不满足就落到下一个。**哪些后端存在**在启动时就定了（`__init__` 里按 `unique_name` 筛一遍，custom AR 还要过[第三章的「启用条件」一节](#4-启用条件)那张清单），**这一次调用落到谁**则每次都要重走这条链，因为每个 `should_*` 都要看这一次的字节数与 dtype：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：CudaCommunicator.all_reduce 的后端选择链，六个后端按固定顺序各自回答"这一次我接不接"
flowchart TB
    IN["<b>tensor_model_parallel_all_reduce(x)</b><br/>• GroupCoordinator.all_reduce → _all_reduce_out_place<br/>• 非 TP group 只有 PyNccl"]
    Q1{"should_nccl_symm_mem_allreduce<br/>对称内存已启用、world_size ≥ 4、<br/>字节数不在 custom AR 优势区间"}
    B1["<b>NCCL symmetric memory</b><br/>all_reduce_symmetric_with_copy"]
    Q2{"should_quick_allreduce"}
    B2["<b>quick all-reduce</b><br/>仅 ROCm MI300 系列"]
    Q3{"should_use_fi_ar"}
    B3["<b>FlashInfer all-reduce</b><br/>需 VLLM_ALLREDUCE_USE_FLASHINFER=1"]
    Q4{"should_custom_ar<br/>字节数是 16 的倍数、weak contiguous、<br/>字节数 < max_size"}
    B4["<b>custom all-reduce（第三章）</b><br/>IPC 映射 + flag barrier + 一个 kernel"]
    Q5{"should_use_symm_mem<br/>dtype 是 BF16、字节数 ≤ max_size"}
    B5["<b>torch symmetric memory</b><br/>multimem 或 two-shot（本章第 4 节）"]
    Q6{"pynccl_comm 存在且未禁用"}
    B6["<b>PyNccl</b><br/>ncclAllReduce，stream 由调用者传"]
    B7["<b>torch.distributed.all_reduce</b><br/>clone 后原地归约，测试兜底"]

    IN --> Q1
    Q1 -- "是" --> B1
    Q1 -- "否" --> Q2
    B1 -. "返回 None" .-> Q2
    Q2 -- "是" --> B2
    Q2 -- "否" --> Q3
    Q3 -- "是" --> B3
    Q3 -- "否" --> Q4
    Q4 -- "是" --> B4
    Q4 -- "否" --> Q5
    Q5 -- "是" --> B5
    Q5 -- "否" --> Q6
    Q6 -- "是" --> B6
    Q6 -- "否" --> B7

    classDef pick fill:#d4edda,stroke:#2e7d32;
    classDef opt fill:#f1f3f5,stroke:#868e96;
    class B4,B5,B6 pick;
    class B1,B2,B3,B7 opt;
```

绿色的三个是默认配置下真正会被用到的后端，灰色的四个要么需要显式开启、要么只在 ROCm 或测试里出现。**以 v0.23.0 源码为准的精确顺序**：

| 顺序 | 后端 | 判断 → 调用 | 条件 / 备注 |
|---:|---|---|---|
| 1 | NCCL symmetric memory | `should_nccl_symm_mem_allreduce(world_size, input_)`<br/>→ `torch.ops.vllm.all_reduce_symmetric_with_copy` | 需 `VLLM_USE_NCCL_SYMM_MEM=1`（默认 0）且 world_size ≥ 4 |
| 2 | quick all-reduce | `qr_comm.should_quick_allreduce` → `quick_all_reduce` | 仅 ROCm MI300 系列 |
| 3 | FlashInfer all-reduce | `fi_ar_comm.should_use_fi_ar` → `all_reduce` | 需 `VLLM_ALLREDUCE_USE_FLASHINFER=1`（默认 0） |
| 4 | vLLM custom all-reduce | `ca_comm.should_custom_ar` → `custom_all_reduce` | 本篇第三章 |
| 5 | torch symmetric memory | `symm_mem_comm.should_use_symm_mem` → `all_reduce` | `VLLM_ALLREDUCE_USE_SYMM_MEM`（默认 1） |
| 6 | PyNccl | `pynccl_comm.all_reduce` | |
| 7 | torch.distributed | `input_.clone()` + `torch.distributed.all_reduce(group=device_group)` | 测试兜底 |

Table: CudaCommunicator.all_reduce 的调度顺序（v0.23.0）

启动时 `_log_all_reduce_backend_selection` 会打一行日志，把这个 group 上实际启用的后端按调度顺序列出：

```text title="启动日志：实际启用的 all-reduce 后端（v0.23.0 的日志格式，8 卡 NVSwitch 默认配置下的内容）"
Using ['CUSTOM', 'SYMM_MEM', 'PYNCCL'] all-reduce backends (in dispatch order) for group 'tp' out of potential backends: ['NCCL_SYMM_MEM', 'QUICK_REDUCE', 'FLASHINFER', 'CUSTOM', 'SYMM_MEM', 'PYNCCL'].
```

这是排障时第一个要看的东西：列表里没有 `CUSTOM`，就去查[第三章的「启用条件」一节](#4-启用条件)。注意这个列表是"可能被选中"的集合，每一次调用具体走哪个还取决于输入大小——比如 `CUSTOM` 在列表里，但输入超过 `max_size` 时这一次仍会落到 `SYMM_MEM` 或 `PYNCCL`。

`vllm/distributed/device_communicators/all_reduce_utils.py` 里的注释记录了 NCCL symmetric memory 与 custom AR 的实测对比（H100 与 GB200，vLLM 团队的 benchmark，非本文实测）：8 卡时 2K–16K 与 128K 以上 NCCL symm mem 更快，32K–64K custom AR 更快；4 卡时 32K–256K custom AR 更快。对应的 `NCCL_SYMM_MEM_ALL_REDUCE_CONFIG` 定义了 custom AR 的"优势区间"：8 卡 (16 KB, 128 KB)，4 卡 (16 KB, 512 KB)，区间内不走 NCCL symm mem。这个表说明 custom all-reduce 不是在所有小消息上都赢，最小的消息（几 KB）上 NCCL 的对称内存路径反而更快。注释里只记了数字，没有写原因。

### 3. PyNccl：ctypes 直调 libnccl.so

`vllm/distributed/device_communicators/pynccl_wrapper.py` 的文件头注释列出了 vLLM 尝试过并放弃的方案：cupy（初始化 communicator 时经常卡住）、`torch.distributed`（`all_reduce` 内部包含许多 CUDA Graph 捕获期间不允许的 CUDA API）、C/C++ 绑定（NCCL 版本切换要重新编译）。最终方案是纯 Python 的 ctypes 封装：

```python title="NCCLLibrary.__init__：ctypes 加载 libnccl.so"
# vllm/distributed/device_communicators/pynccl_wrapper.py，NCCLLibrary.__init__，有删节
so_file = so_file or find_nccl_library()       # 读 VLLM_NCCL_SO_PATH，否则 "libnccl.so.2"（ROCm 为 librccl.so.1）
lib = ctypes.CDLL(so_file)
```

`find_nccl_library`（`vllm/utils/nccl.py`）优先取环境变量 `VLLM_NCCL_SO_PATH`，这让运行时切换 NCCL 版本变成改一个变量。`NCCLLibrary` 用 `ctypes` 声明 `ncclGetUniqueId`、`ncclCommInitRank`、`ncclAllReduce`、`ncclAllGather`、`ncclReduceScatter`、`ncclSend` / `ncclRecv`、`ncclBroadcast`、`ncclGroupStart` / `ncclGroupEnd`、`ncclCommWindowRegister` / `ncclCommWindowDeregister`（NCCL 2.27+ 的对称内存窗口注册）等函数的签名。

`PyNcclCommunicator`（`pynccl.py`）的 `all_reduce`：

```python title="PyNcclCommunicator.all_reduce"
def all_reduce(self, in_tensor, out_tensor=None, op=ReduceOp.SUM, stream=None):
    if self.disabled:
        return None
    # ...
    if out_tensor is None:
        out_tensor = torch.empty_like(in_tensor)
    if stream is None:
        stream = current_stream()
    self.nccl.ncclAllReduce(
        buffer_type(in_tensor.data_ptr()), buffer_type(out_tensor.data_ptr()),
        in_tensor.numel(), ncclDataTypeEnum.from_torch(in_tensor.dtype),
        ncclRedOpTypeEnum.from_torch(op), self.comm, cudaStream_t(stream.cuda_stream),
    )
    return out_tensor
```

和[《PyTorch 的通信栈》的「三、ProcessGroupNCCL 的对象模型」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#三processgroupnccl-的对象模型)对照，区别有三点，都对应推理引擎的需求：

- **stream 由调用者决定。** `ncclAllReduce` 的 stream 参数直接传当前 stream（`current_stream()`），NCCL kernel 和模型 kernel 排在同一条队列里，不存在 ProcessGroupNCCL 那条内部 stream、不需要 event 建立依赖、不需要 `recordStream`。推理的前向是严格串行的，没有"通信与反向重叠"的需求，多一条 stream 只增加复杂度。
- **CUDA Graph 友好。** 纯 ctypes 调用只发起一次 `ncclAllReduce`，捕获期间不会触发 ProcessGroupNCCL 那些不可捕获的 CUDA API（event 查询、错误检查、Work 对象的 `cudaEventRecord` 等）。[第五章](#五cuda-graph-与通信)展开。
- **没有 watchdog 与 heartbeat 线程。** 没有后台线程轮询 Work、没有 timeout 检测、没有 `ncclCommAbort` 的自动触发。推理引擎的失败模式是整个实例重启，不需要这套机制；同时也少了 watchdog 线程与主线程争 GIL 和 CPU 的干扰。`destroy` 里的 `ncclCommAbort` 放在一个带 timeout 的 daemon 线程里执行——源码注释说明 `ncclCommAbort` 会阻塞到所有捕获了该 comm 的 CUDA Graph 被销毁为止，直接在主线程调用会自锁。

`PyNcclCommunicator.__init__` 断言 group 不是 NCCL 后端：`ncclUniqueId` 通过 gloo 的 `cpu_group` 广播，NCCL communicator 由 vLLM 自己用 `ncclCommInitRank` 建立，与 PyTorch 的 `device_group` 是两个独立的 communicator。`VLLM_DISABLE_PYNCCL=1` 可以关掉它（此时兜底到 `torch.distributed`）。

![PyNccl 自己建一个 NCCL communicator，和 ProcessGroupNCCL 的互不相干](/img/in-post/inference-communication-pynccl-two-comms.svg)

### 4. 对称内存与 NVLS：两条路径

[《PyTorch 的通信栈》的「九、对照：gloo、ucc、pynccl 与对称内存」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#九对照gloouccpynccl-与对称内存)提到 PyTorch 的对称内存（`torch/csrc/distributed/c10d/symm_mem/`）。它用 `cuMemCreate` + `cuMemImportFromShareableHandle` 让每个 rank 拿到所有 rank 缓冲区的映射（和 custom AR 的 IPC 做同一件事，但用的是 CUDA 12 的 VMM API），并在 Hopper 及之后用 `cuMulticastCreate` 建立**多播地址**：对多播地址的一次 `multimem.ld_reduce` 让 NVSwitch 在交换机内完成归约并把结果返回，一次 `multimem.st` 让 NVSwitch 把数据广播给所有 rank。这就是[《NCCL 架构》的「七、算法与协议」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#七算法与协议)讲的 NVLS 算法的底层能力，NCCL 的 NVLS 也用它。

vLLM 有两条使用对称内存的路径：

**torch symmetric memory**（`symm_mem.py` 的 `SymmMemCommunicator`，默认开启 `VLLM_ALLREDUCE_USE_SYMM_MEM=1`）：用 `torch.distributed._symmetric_memory.empty` 分配一块 `max_size` 的 BF16 缓冲区并 `rendezvous`，`handle.multicast_ptr == 0` 则禁用（没有 NVSwitch 多播）。`all_reduce` 先把输入拷进缓冲区，然后按 world size 选算法：

```python title="symm_mem.py：按 world size 选 multimem 或 two-shot"
# vllm/distributed/device_communicators/symm_mem.py，有删节
_WORLD_SIZES_MULTIMEM = {"9.0": [4, 6, 8], "10.0": [6, 8], "10.3": [6, 8], ...}
# ...
if use_multimem:
    torch.ops.symm_mem.multimem_all_reduce_(self.buffer[: inp.numel()], "sum", self.group.group_name)
else:
    torch.ops.symm_mem.two_shot_all_reduce_(self.buffer[: inp.numel()], "sum", self.group.group_name)
```

H100（9.0）上 4/6/8 卡用 `multimem_all_reduce_`（NVSwitch 归约），2 卡用 `two_shot_all_reduce_`（P2P 读写的 reduce_scatter + all_gather，与 custom AR 的 two-shot 同构）。它的 `max_size` 来自 `SYMM_MEM_ALL_REDUCE_MAX_SIZES`：H100 8 卡 64 MB，4 卡 32 MB。只接受 BF16。

它和 custom AR 的分工由 `CUSTOM_ALL_REDUCE_MAX_SIZES` 决定：`CustomAllreduce.__init__` 在 `symm_mem_enabled` 为真时把自己的 `max_size` 收紧到这张表的值——H100 8 卡 256 KB、6 卡 512 KB、4 卡 32 MB、2 卡 64 MB。也就是说在 8 卡 H100 上：< 256 KB 走 custom AR 的 one-shot，256 KB～64 MB 走对称内存的 NVSwitch 多播归约，更大走 PyNccl。上一小节的 NCCL symm mem 表加上这一张，就是 vLLM 目前对"哪个区间用哪个后端"的全部经验。

**NCCL symmetric memory**（`pynccl_allocator.py` + `pynccl.py` 的 `register_nccl_symmetric_ops`，需 `VLLM_USE_NCCL_SYMM_MEM=1`）：用 NCCL 2.27+ 的 `ncclMemAlloc` 分配、`ncclCommWindowRegister` 注册窗口，让 NCCL 自己的 kernel 直接用对端地址（省掉 channel buffer 中转）并启用 NVLS。它是"让 NCCL 少付固定开销"的路线，而不是绕开 NCCL；`all_reduce_symmetric_with_copy` 里先 `copy_` 到对称内存张量再调 `pynccl_comm.all_reduce`。

![NVSwitch 多播归约：一次 load 拿回 4 张卡的和](/img/in-post/inference-communication-multimem.svg)

### 5. 一张表：按消息大小与拓扑看各后端的适用区间

综合[第三章](#三看一看custom-all-reduce-的实现)的阈值、`all_reduce_utils.py` 的两张表和 NCCL 的调优常数，8 卡 H100 NVSwitch 节点内 TP all_reduce 的默认落点。这是一张**简化视图**：假定 v0.23.0 的默认配置——`VLLM_ALLREDUCE_USE_SYMM_MEM=1`、`VLLM_USE_NCCL_SYMM_MEM=0`、未启用 FlashInfer / QuickReduce（后两者只在显式开启或 ROCm 上才排在前面），完整的判定顺序以[本章第 2 节](#2-cudacommunicatorall_reduce-的调度顺序) `cuda_communicator.py` 的 `all_reduce` 为准；若关掉 `VLLM_ALLREDUCE_USE_SYMM_MEM`，custom AR 的上限回到 8 MB，中段由它接管：

| 消息大小 | 默认走的后端 | 机制 | 两本账 |
|---|---|---|---|
| < 16 KB | custom AR one-shot（若开 NCCL symm mem 则 NCCL symm mem 更快） | 2 次 barrier + 直接读 | 纯 α；barrier 往返是全部成本 |
| 16 KB ～ 256 KB | custom AR one-shot | 同上 | 纯 α；Llama-3-70B decode batch 2～15 的区间 |
| 256 KB ～ 64 MB | torch symm mem `multimem_all_reduce_` | NVSwitch 多播归约 | α 与 β 各占一部分；NVLS 一步完成 |
| > 64 MB | PyNccl（NCCL 自选算法，NVSwitch 上通常 NVLS） | 多 channel 流水 | 纯 β；prefill 大 batch 的区间 |

Table: 按消息大小看 TP all_reduce 各后端的默认落点

![按消息大小看 TP all_reduce 落到哪个后端（8×H100）](/img/in-post/inference-communication-backend-by-size.svg)

拓扑的影响：

| 拓扑 | custom AR | torch symm mem | PyNccl |
|---|---|---|---|
| 8 卡 NVSwitch（默认节点） | 可用，< 256 KB | 可用（多播），256 KB ～ 64 MB | 兜底 |
| 8 卡 PCIe 直连（无 NVLink） | 禁用（>2 卡非全互联） | 禁用（无多播） | 全部 |
| 2 卡 PCIe | 可用（例外） | two-shot 版本，若 rendezvous 成功 | 兜底 |
| TP 跨节点 | 禁用（`nnodes > 1` 时 `ParallelConfig` 置 `disable_custom_all_reduce`，`CustomAllreduce.__init__` 也按 `in_the_same_node_as` 拒绝） | 禁用 | 全部，走 IB + proxy，每步几十 µs |
| 多机 NVLink（NVL72 类机型） | 同上，v0.23.0 的 custom AR 没有跨节点路径 | 取决于 symm mem 的 rendezvous 与多播能否建立，本文不展开 | 兜底 |

Table: 拓扑对各 all_reduce 后端可用性的影响

TP 跨节点那一行：一旦 TP 组跨了节点，每层两次 all_reduce 都要经过 NIC 与 proxy 线程，延迟从十几微秒跳到几十微秒，160 次就是几毫秒到十几毫秒——这是"TP 不要跨节点、跨节点用 PP"这条经验的通信层根据。

## 五、CUDA Graph 与通信

### 1. 捕获 all_reduce 的条件

vLLM 的 decode 阶段用 CUDA Graph 回放整个前向。一次 all_reduce 要被捕获进 graph，需要满足三个条件：

- **捕获期间只发生允许的 CUDA 调用。** `cudaMalloc`、`cudaStreamSynchronize`、`cudaEventQuery` 等在捕获期间是非法的。这就是 pynccl_wrapper.py 头注释里放弃 `torch.distributed` 的原因，也是 custom AR 在 `allocate_shared_buffer_and_handle` 里用 `cudaThreadExchangeStreamCaptureMode(cudaStreamCaptureModeRelaxed)` 包住 `cudaMalloc` 的原因。
- **kernel 参数在回放时仍然有效。** graph 记录的是 kernel 与它的参数（指针）。输入张量的地址必须在每次回放时相同——vLLM 用固定的输入缓冲区与 Caching Allocator 的私有内存池保证这一点——而 custom AR 还多一个问题：它的 kernel 参数里有*对端*的地址，捕获时并不知道。
- **通信对端也在同一位置捕获同一操作。** 所有 rank 的 graph 必须包含相同序列的集合通信，回放时才能配对。这与[《nccl-tests、调优与排障》的「六、hang 的分类与定位工具」一节](/nccl-tests-tuning-and-debugging-hangs.html#六hang-的分类与定位工具)讲的"调用顺序不一致导致 hang"是同一个约束，只是搬到了 graph 里。

![all_reduce 能被 CUDA Graph 捕获的三个条件](/img/in-post/inference-communication-capture-conditions.svg)

### 2. register_graph_buffers 在做什么

`csrc/custom_all_reduce.cuh` 的 `CustomAllreduce` 类注释写了整个流程。捕获期间 `allreduce` 检测到 `cudaStreamIsCapturing` 为 `cudaStreamCaptureStatusActive`，不去查 `buffers_` 表，而是：

```cpp title="CustomAllreduce::allreduce：捕获期间的处理"
if (status == cudaStreamCaptureStatusActive) {
  ptrs = d_rank_data_base_ + graph_unreg_buffers_.size();   // 预留一个 RankData 槽位
  graph_unreg_buffers_.push_back(input);                    // 记下本 rank 的输入地址
} else {
  auto it = buffers_.find(input);                           // eager：必须已注册
  // ...
}
```

kernel 参数里的 `RankData*` 指向 `rank_data` 数组中一个**尚未填内容**的槽位——地址固定，内容以后填。捕获结束后 Python 侧 `CustomAllreduce.capture()` 上下文管理器退出时调用 `register_graph_buffers`：

1. `get_graph_buffer_ipc_meta`（C++）对 `graph_unreg_buffers_` 里每个地址，用 `cuPointerGetAttribute(CU_POINTER_ATTRIBUTE_RANGE_START_ADDR)` 找到所属分配块的基址（IPC 句柄只能对整块分配导出），`cudaIpcGetMemHandle` 导出句柄并记录偏移；
2. Python 侧用 `dist.broadcast_object_list` 在 gloo group 上逐 rank 广播（源码注释说 `all_gather_object` 与 inference mode 下的 gloo 不兼容），每个 rank 拿到所有 rank 的句柄与偏移列表；
3. `register_graph_buffers`（C++）对每个远端句柄 `open_ipc_handle`（有 `ipc_handles_` 缓存去重）加偏移得到对端地址，填成 `RankData` 一次 `cudaMemcpy` 写进预留的槽位。

三个阶段里，kernel 参数指向的 `RankData` 槽位地址始终不变，变的只是它的内容：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：register_graph_buffers 的三个阶段：捕获时预留 RankData 槽位，捕获结束后交换 IPC 句柄填满它，回放时读到完整地址
flowchart TB
    subgraph cap["捕获期间（cudaStreamIsCapturing 为 Active）"]
        C1["allreduce(input) 被调用"] --> C2["<b>预留槽位</b><br/>• ptrs = d_rank_data_base_ + k<br/>• 预留第 k 个 RankData 槽位：地址固定，内容为空"]
        C2 --> C3["<b>登记输入</b><br/>• graph_unreg_buffers_.push_back(input)<br/>• 只记下本 rank 的输入地址"]
        C3 --> C4["kernel 带着 RankData* = 槽位 k 进入 graph"]
    end
    subgraph reg["捕获结束：capture() 退出 → register_graph_buffers"]
        R1["<b>get_graph_buffer_ipc_meta</b><br/>• cuPointerGetAttribute 找分配块基址<br/>• cudaIpcGetMemHandle 导出句柄 + 偏移"] --> R2["<b>交换句柄</b><br/>• gloo group 上 broadcast_object_list<br/>• 每个 rank 拿到全部 rank 的句柄与偏移"]
        R2 --> R3["<b>打开句柄</b><br/>• open_ipc_handle（ipc_handles_ 去重）+ 偏移<br/>• 得到全部对端地址"]
        R3 --> R4["cudaMemcpy 把 RankData 填进槽位 k"]
    end
    subgraph rep["回放"]
        P1["graph.replay()：kernel 参数仍是槽位 k"] --> P2["<b>读到完整的 n 个地址</b><br/>直接 ld.global 对端显存"]
    end
    C4 --> R1
    R4 --> P1
    classDef pend fill:#fff3cd,stroke:#b8860b;
    classDef done fill:#d4edda,stroke:#2e7d32;
    class C2 pend;
    class R4,P2 done;
```

回放时 kernel 读到的 `RankData` 已经是完整的 8 个地址。这个设计的前提是每次回放输入地址不变，源码注释也提到故意不对地址去重，以防不同 rank 的分配模式不同。这也是[第三章的「为什么不能用在训练的梯度同步上」一节](#5-为什么不能用在训练的梯度同步上)里"地址固定"那一条的来源。

### 3. graph_capture 上下文

`parallel_state.py` 的 `GroupCoordinator.graph_capture` 把这些串起来：创建（或接收）一条捕获用的 stream，取出 `device_communicator.ca_comm`，进入 `ca_comm.capture()`，让调用者在 `torch.cuda.graph(...)` 里跑前向；退出时触发上面的注册。`CustomAllreduce.custom_all_reduce` 在 `_IS_CAPTURING` 为真且 `torch.cuda.is_current_stream_capturing()` 为真时走 `all_reduce(input, registered=True)`（不拷贝、直接用输入地址）；`_IS_CAPTURING` 为真但当前 stream 没在捕获（warmup 阶段）时只返回 `torch.empty_like(input)` 模拟分配模式，让 Caching Allocator 的地址序列与正式捕获一致。

PyNccl 的 `ncclAllReduce` 被捕获时，NCCL 内部的启动路径分成 `ncclLaunchKernelBefore_NoUncapturedCuda` / `ncclLaunchKernel` / `ncclLaunchKernelAfter_NoCuda` 几段（`src/enqueue.cc`，函数名本身就标出了哪些段不能有未被捕获的 CUDA 调用），kernel 与它的参数进入 graph，回放时 NCCL 的 host 侧不再参与——这时 NCCL 剩下的成本就只有 GPU 上的步数，[第二章那张对比表](#4-17-µs-与-10-µs7-µs-省在哪里)里"CUDA Graph 消除 launch 成本、不消除步数"就是这个意思。

```mermaid
%% 图：graph_capture 一次走完：warmup 只模拟分配，正式捕获用输入地址，退出时注册对端地址，之后回放
flowchart TB
    G["<b>GroupCoordinator.graph_capture()</b><br/>• 建一条捕获用的 stream<br/>• 进入 ca_comm.capture()：_IS_CAPTURING = True"]
    Q{"当前 stream 在捕获？"}
    W["<b>warmup</b><br/>• custom_all_reduce 只返回 torch.empty_like(input)<br/>• 让 Caching Allocator 的地址序列和正式捕获一致"]
    C["<b>torch.cuda.graph 正式捕获</b><br/>• all_reduce(input, registered=True)：不拷贝，直接用输入地址<br/>• PyNccl 的 ncclAllReduce 同样进 graph"]
    R["<b>退出 capture()</b><br/>• register_graph_buffers：交换 IPC 句柄，填满 RankData 槽位<br/>• 见上一小节"]
    P["<b>graph.replay()</b><br/>• host 不再参与，只剩 GPU 上的同步步数"]
    G --> Q
    Q -->|"否"| W
    W -->|"再跑一次，这次在捕获"| Q
    Q -->|"是"| C
    C --> R --> P
    classDef dec fill:#fff8e1,stroke:#f9a825;
    classDef step fill:#e3f2fd,stroke:#1565c0;
    classDef ok fill:#e8f5e9,stroke:#2e7d32;
    class Q dec;
    class G,W,C,R step;
    class P ok;
```

## 六、算一算：PD 分离的 KV 传输

### 1. 每 token 每层多少字节

标准多头 / GQA attention 的 KV cache，每个 token 每层存 K 和 V 各 `num_kv_heads × head_dim` 个元素：

$$
B_{\text{token,layer}} = 2 \times \text{num\_kv\_heads} \times \text{head\_dim} \times \text{dtype\_bytes}
$$

vLLM 的 `AttentionSpec.real_page_size_bytes`（`vllm/v1/kv_cache_interface.py`）就是这个量乘上 `block_size`：`2 × block_size × num_kv_heads × head_size × dtype_size`（NVFP4 KV cache 走另一条带 block scale 的分支；`page_size_bytes` 在此之上再加 per-token-head scale 与 padding）。

Llama-3-70B：80 层，8 个 KV head（GQA），head_dim 128，BF16：

| 项 | 计算 | 结果 |
|---|---|---|
| 每 token 每层 | 2 × 8 × 128 × 2 B | 4 KB |
| 每 token 全部层 | 4 KB × 80 | 320 KB |
| 4096 token 的请求 | 320 KB × 4096 | 1.25 GiB ≈ 1.34 GB |
| 8192 token 的请求 |  | 2.5 GiB |
| TP8 时每个 rank | 1 个 KV head | 每 token 每层 512 B，4096 token 全部层 160 MiB |

Table: Llama-3-70B 的 KV cache 账：每 token、每请求与 TP8 时每 rank

对照：MLA 架构（DeepSeek-V3 类）每 token 每层只存一个压缩的 latent（512 维）加 rope 部分（64 维），BF16 下 1152 字节，61 层共约 70 KB/token，比 GQA 少 4～5 倍，但 TP 各 rank 存的是同一份（tp_mapping.py 里 `is_mla` 分支对此有专门处理）。

传输时间的下界。默认节点每 GPU 一张 400 Gb/s 网卡（单向 50 GB/s）：

| 场景 | 时间 |
|---|---|
| TP8 → TP8，每 rank 传 160 MiB | 160 MiB / 50 GB/s ≈ 3.4 ms（理论）；按 RDMA 大消息约 90% 的线速效率算 3.7 ms（小消息单发会低得多）<br/>8 个 rank 并行走 8 张网卡，请求整体也是 ≈ 3.4 ms |
| 只有一张网卡承担全部 1.25 GiB | ≈ 27 ms |

Table: KV 传输时间的下界

对比 prefill 本身：4096 token 的 70B 前向约 $$2 \times 70 \times 10^9 \times 4096 \approx 5.7 \times 10^{14}$$ FLOP，8 卡 H100 BF16 稠密算力 989 TFLOPS/卡（标称）。prefill 的算力利用率取多少是个假设：取 50% 是 145 ms，按公开测量里 MoE + FP8 在 8×H100 上报的 30–36% 算是 200 ms 上下。两种取法下，3.4 ms 的传输都不到它的 3%；但如果传输被挤到一张网卡、或者没走 GPUDirect 经过了主机内存、或者 GPU 与 NIC 跨了 root complex（第二、三篇），27 ms 甚至更多就会显著吃掉 PD 分离本来要争取的 TTFT 收益。**KV 传输的账是带宽的账，而且是"每 GPU 一张网卡是否都被用上"的账**。

![KV 传输的账：8 张网卡并行 3.4 ms，挤到一张 27 ms](/img/in-post/inference-communication-kv-transfer-budget.svg)

### 2. 什么时候传：一次性还是按层流水

两种时机。**prefill 结束后一次性传**：实现简单，传输与 prefill 完全串行，请求的首 token 延迟里多出完整的传输时间。**按层流水**：第 l 层的 attention 算完就开始传第 l 层的 KV，传输与后面各层的计算重叠，理想情况下只暴露最后一层的传输时间。后者显然更好，但对传输层的要求高得多：每层一次小传输（4096 token × 512 B = 2 MB/rank/层）、80 次提交、每次都要通知对端。

`KVConnectorBase_V1` 为两种时机都留了接口：`start_load_kv` / `wait_for_layer_load`（接收侧）、`save_kv_layer` / `wait_for_save`（发送侧），文档字符串写明 `wait_for_layer_load` "will be useful for layer-by-layer pipelining"。但 **vLLM 的 NixlConnector 在请求粒度传输，按层的钩子是空实现**（`vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py`）：

```python title="NixlConnector 的按层钩子是空实现"
def wait_for_layer_load(self, layer_name: str) -> None:
    """NixlConnector does not do layerwise saving."""
    pass

def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs) -> None:
    """NixlConnector does not save explicitly."""
    pass
```

MooncakeConnector 的两个方法同样是 `pass`。原因是传输方式决定的：NixlConnector 是 decode 侧发起的单边 READ，prefill 侧根本不"发送"，它只是在 prefill 完成后把 block 列表告诉 decode 侧，然后等 decode 侧读完发通知再释放 block；这个模式下"按层"没有发起者。传输与计算的重叠靠另一种方式实现：READ 由网卡 DMA 完成，不占 SM，decode 实例在读 KV 的同时可以继续跑别的请求的 decode；prefill 实例在被读的同时可以跑下一个请求的 prefill。重叠的粒度是请求之间而不是层之间。

![KV 什么时候传：一次性、按层流水与请求粒度](/img/in-post/inference-communication-kv-transfer-timing.svg)

### 3. 传给谁：异构 TP 映射

prefill 与 decode 实例的 TP 度可以不同——prefill 算力密集适合更大的 TP，decode 访存密集、要放更多 batch。KV head 在 TP 各 rank 之间是按 head 切的，所以 TP 度不同时 rank 之间的对应关系是 head 的对应关系。`tp_mapping.py` 的 `compute_tp_mapping` 分两种情况（以 decode 为本地、prefill 为远端）：

```python title="compute_tp_mapping 的两种情况"
# vllm/distributed/kv_transfer/kv_connector/v1/nixl/tp_mapping.py，compute_tp_mapping，有删节
if transfer_topology.is_mla or tp_size >= remote_tp_size:
    # D (local TP) > P (remote TP): multiple local ranks read different chunks from
    # *one* remote rank, corresponding to different kv heads.
    attn_ranks = [tp_rank * remote_tp_size // tp_size]
else:
    # P (remote TP) > D (local TP): one local rank reads from multiple remote ranks.
    # GQA dedup: when K < remote_tp_size, several remote ranks hold the same KV head.
    abs_tp = remote_tp_size // tp_size
    start = tp_rank * abs_tp
    heads = np.arange(start, start + abs_tp) * total_num_kv_heads // remote_tp_size
    _, unique_idx = np.unique(heads, return_index=True)
    attn_ranks = (start + np.sort(unique_idx)).tolist()
```

- **decode TP ≥ prefill TP**（如 P 用 TP2、D 用 TP8）：每个 decode rank 只从一个 prefill rank 读，但只读那个 rank 的 KV 里属于自己 head 的那一段；`rank_offset_factor` 记录偏移，`add_remote_agent` 展开远端描述符时（`_build_fa_remote`）用它乘上远端 block 长度得到远端地址内的 head 偏移。源码注释提到 NVIDIA 的说法：这种"多个 D rank 读一个 P rank 的不同片段"正是为了让多张网卡同时工作、打满 IB。
- **prefill TP > decode TP**（如 P 用 TP8、D 用 TP2）：每个 decode rank 从多个 prefill rank 读，拼成自己的 head 集合。GQA 下 KV head 数可能小于 prefill 的 TP 度，多个 prefill rank 持有同一个 head 的副本，`np.unique` 去重只读一份。
- **MLA**：所有 rank 的 KV 相同，每个 decode rank 只需读一个 prefill rank，按 `tp_rank * remote_tp_size // tp_size` 分散到不同的远端 rank 上，让读负载均匀。

三种情况（8 个 KV head，block 内 head 连续排列，箭头表示"谁读谁的哪一段"）：

![异构 TP 下的 KV head 映射（8 个 KV head）：(a) P TP2 → D TP8，D0～D3 各读 P rank 0 block 的 h0～h3，D4～D7 各读 P rank 1 的 h4～h7；(b) P TP8 → D TP2，D0 从 P rank 0～3 拼 h0～h3，D1 从 P rank 4～7 拼 h4～h7；(c) 只有 4 个 KV head 时，D0 只读 P0、P2，D1 只读 P4、P6](/img/in-post/inference-communication-kv-head-mapping.svg)

`_nixl_handshake` 里 `transfer_topo.handshake_target_ranks(remote_tp_size)` 用同一套逻辑决定要和远端哪几个 rank 握手——只和自己会读的那些 rank 建立连接。

### 4. 为什么不用 NCCL

NCCL 是集合通信库，KV 传输的四个特征逐条与它的设计冲突：

- **点对点、对端动态。** NCCL communicator 是在固定的一组 rank 上初始化的（`ncclCommInitRank` 需要所有成员参与，见[《NCCL 架构》的「二、初始化：uniqueId 与 bootstrap」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#二初始化uniqueid-与-bootstrap)），每对 prefill/decode 实例之间建一个 communicator 意味着实例增减时所有人重新初始化；而 PD 分离的路由是每个请求动态决定的。NIXL 的 agent 之间是按需握手的两两连接，加一个实例只影响与它有关的连接。
- **不需要归约。** NCCL 的 send/recv 是它最不擅长的操作：必须成对放在 group 里、kernel 要占 SM、经 channel buffer 中转。KV 传输需要的只是"把这 20480 个 8 KB 的块从那边的这些地址搬到这边的这些地址"，这正是[《RDMA 与 GPUDirect》的「六、发送与完成：单边与双边操作」一节](/rdma-and-gpudirect.html#六发送与完成单边与双边操作)讲的单边 RDMA READ/WRITE：一次 verbs 调用带一个 scatter-gather 列表，网卡 DMA 引擎直接读写两边的显存，对端的 CPU 与 GPU 都不参与。
- **必须与计算解耦。** NCCL 的通信是 stream 上的 kernel：它占 SM（[《PyTorch 的通信栈》的「六、async_op=True 与计算通信重叠」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#六async_optrue-与计算通信重叠)讲过 `NCCL_NTHREADS` 与重叠的 SM 竞争），它的完成顺序与同一 stream 的计算 kernel 耦合，它需要两边在同一时刻都调用。KV 传输时 decode 实例正在跑 CUDA Graph 回放的 decode step，任何插入 stream 的 kernel 都会打断它；RDMA READ 由网卡完成，GPU 完全不知道有传输发生，完成状态由 CPU 线程轮询 completion。
- **失败隔离。** 一个 NCCL communicator 里任何一个 rank 出错，整个 communicator 要 abort；PD 部署里一个 prefill 实例挂掉不应该影响 decode 实例正在服务的其他请求。单边 RDMA 的 QP 是两两独立的，一条连接的失败只影响相关的请求，NixlConnector 里有 `_handle_failed_transfer`、`kv_load_failure_policy`（`recompute` 或 `fail`）这类按请求处理失败的逻辑。

所以 KV 传输层的"自然原语"是：内存注册（一次性，把 KV block 池注册成 MR）、单边 READ/WRITE（带地址列表的批量提交）、完成通知（notification，让对端知道可以释放 block）。NIXL、UCX、Mooncake Transfer Engine 提供的都是这三样。

![为什么 KV 传输不用 NCCL：成员变化与失败隔离](/img/in-post/inference-communication-why-not-nccl.svg)

## 七、看一看：KVConnector 与传输层

### 1. KVConnectorBase_V1：scheduler 侧与 worker 侧

`vllm/distributed/kv_transfer/kv_connector/v1/base.py` 的 `KVConnectorBase_V1` 是所有 KV connector 的基类，构造时带一个 `KVConnectorRole`（`SCHEDULER` 或 `WORKER`）。同一个 connector 类会被实例化两次：一次在 scheduler 进程，一次在每个 worker 进程，两边通过 `KVConnectorMetadata` 单向传递决策。文件头的文档字符串按角色列出了方法：

![KVConnectorBase_V1：scheduler 侧与 worker 侧的方法；build_connector_meta 产生的 KVConnectorMetadata 交给 worker 侧 bind_connector_metadata，worker 侧 get_finished 的结果经 KVConnectorOutput 回到 update_connector_output](/img/in-post/inference-communication-kvconnector-roles.svg)

本系列的边界（总纲）明确把"何时搬、搬谁"排除在外，所以 scheduler 侧的方法这里只需要知道一件事：它们的产出是每个请求的 `(本地 block id 列表, 远端 block id 列表, 远端 engine / host / port / tp 信息)`，打包进 `KVConnectorMetadata` 随 `SchedulerOutput` 发到 worker。worker 侧的全部工作是把这些 block id 变成地址、发起传输、轮询完成、报告回去。传输层只存在于 worker 侧。

`KVTransferConfig`（`vllm/config/kv_transfer.py`）的关键字段：`kv_connector`（类名，如 `NixlConnector`、`MooncakeConnector`，由 `factory.py` 的 `KVConnectorFactory.register_connector` 注册）、`kv_role`（`kv_producer` / `kv_consumer` / `kv_both`，NixlConnector 已把 `kv_both` 标为 deprecated）、`kv_buffer_device`（`cuda` / `cpu` / `xpu`，默认当前平台设备类型）、`kv_connector_extra_config`（connector 私有配置，NIXL 的 `backends`、Mooncake 的 `mooncake_protocol` 都从这里读）。

### 2. NixlConnector：注册、握手、READ、通知

`vllm/distributed/kv_transfer/kv_connector/v1/nixl/` 目录在 v0.23.0 里是一个包：`connector.py` 的 `NixlConnector` 是一层薄门面（文件头注释："thin facade that delegates to scheduler / worker"），按 `KVConnectorRole` 把调用转给 `scheduler.py` 的 `NixlConnectorScheduler` 或 `worker.py` 的 `NixlConnectorWorker`；`metadata.py` 放 `NixlAgentMetadata` / `NixlHandshakePayload` / `NixlConnectorMetadata` 这些消息结构，`tp_mapping.py` 放异构 TP 映射，`stats.py` 放统计与 Prometheus 指标，`utils.py` 放 ZMQ 上下文等小工具。传输方向只有一种：decode 侧发起 RDMA READ。worker 侧四个阶段：

**初始化 agent。** `NixlConnectorWorker.__init__` 从 `kv_connector_extra_config` 读 `backends`（默认 `["UCX"]`），只用 UCX 时以 `nixl_agent_config(num_threads=..., capture_telemetry=True)` 创建 NIXL agent，配置了非 UCX 后端时改用 `nixl_agent_config(backends=..., capture_telemetry=True)`（`NixlWrapper` 是 `nixl._api.nixl_agent` 的延迟导入别名，见 `vllm/distributed/nixl_utils.py`）。源码注释解释了为什么要限制 `num_threads`（默认 4）：每个 UCX 线程通过 DevX 分配 UAR（doorbell 页），过多会耗尽 Mellanox 网卡的 UAR 空间，导致同机的 NVSHMEM（DeepEP）初始化失败——这是[《RDMA 与 GPUDirect》的「三、verbs 对象：PD、QP 与 CQ」一节](/rdma-and-gpudirect.html#三verbs-对象pdqp-与-cq)讲的 verbs 资源管理在生产里的具体表现。

**注册 KV block 池。** `register_kv_caches` 对每层的 KV cache 张量（或 `kv_buffer_device="cpu"` 时的 host 中转缓冲区）构造 `(base_addr, size, device_id, ...)` 描述，用 `get_reg_descs(caches_data, "VRAM" 或 "DRAM")` 生成注册描述符，然后：

```python title="register_kv_caches：向 NIXL 注册内存"
self.nixl_wrapper.register_memory(descs, backends=self.nixl_backends)
```

这一步对应[《RDMA 与 GPUDirect》的「四、内存注册：MR 与 MR cache」一节](/rdma-and-gpudirect.html#四内存注册mr-与-mr-cache)的 `ibv_reg_mr`：pin 住整块 KV cache、建立 NIC 的地址翻译、（显存时）走 GPUDirect RDMA 的 `nvidia-peermem` 或 DMA-BUF 路径。KV cache 是引擎启动时一次性分配的大块显存，所以注册只做一次、在启动时付掉全部成本，之后每个 block 的传输都命中已注册区域——《RDMA 与 GPUDirect》讲的 MR cache 问题在这里被设计绕开了。注意源码注释：FlashAttention 布局下 K 与 V 分别注册为两个 region（好处是天然支持 MLA 和 K/V 不连续的情况，代价是握手元数据大一些，约 8 KB 对 5 KB）；FlashInfer 布局下 K 与 V 在同一个 region 里，为了异构 TP 能分别索引 K/V，再把 `num_regions` 逻辑上翻倍（`virtually_split_kv_in_blocks`）。无论哪种，一个 block 都是一个传输单位。

之后 `register_local_xfer_handler` 用 `get_xfer_descs` + `prep_xfer_dlist("NIXL_INIT_AGENT", descs)` 把本地所有 (layer, block) 的地址预先展开成传输描述符列表并交给 NIXL 预处理，以后每次传输只传下标。

**握手。** `register_kv_caches` 末尾把 agent 元数据（`get_agent_metadata()`，包含 UCX 地址等）、每层 KV 基址、block 数与长度、layout、attention 后端名等打包成 `NixlAgentMetadata`，经 `NixlHandshakePayload` 带上兼容性 hash 保存。这份 payload 会被送到 scheduler 侧，由 `NixlConnectorScheduler` 的 `_nixl_handshake_listener` 线程在一个 ZMQ ROUTER socket 上对外提供（监听地址来自 `VLLM_NIXL_SIDE_CHANNEL_HOST` / `VLLM_NIXL_SIDE_CHANNEL_PORT`，默认 `localhost:5600`——这是 vLLM 自己的旁路控制通道，与数据面无关）。decode 侧第一次遇到某个 prefill engine 时，worker 的 `_nixl_handshake` 在后台线程里用 ZMQ REQ socket 发 `(GET_META_MSG, remote_rank)` 索取对端某个 TP rank 的元数据，先比对 `compatibility_hash`，再交给 `add_remote_agent`：计算 `TPMapping`（`compute_tp_mapping`），`_validate_remote_agent_handshake` 校验 block 长度与 layout 是否兼容，然后 `nixl_wrapper.add_remote_agent(agent_metadata)` 建立到对端的连接，并把对端每个 (layer, block) 的地址展开成远端描述符列表。源码注释提醒握手线程必须先 `set_device`：UCX 在没有 CUDA context 的线程里初始化会禁用 CUDA IPC，从而禁用节点内 NVLink 传输。

**READ 与通知。** 每个 decode step，`start_load_kv` 对元数据里新到的请求调用 `_read_blocks_for_req` → `_read_blocks`（`worker.py`）：

```python title="_read_blocks：发起 READ 并通知"
# vllm/distributed/kv_transfer/kv_connector/v1/nixl/worker.py，_read_blocks，有删节
notif_id = f"{remote_request_id}:{self.world_size}".encode()
# ...
remote_block_descs_ids = self._compute_desc_ids(block_ids=remote_block_ids, ...)
local_block_descs_ids = self._compute_desc_ids(block_ids=local_block_ids, ...)
handle = self.nixl_wrapper.make_prepped_xfer(
    "READ",
    local_xfer_side_handle, local_block_descs_ids,
    remote_xfer_side_handle, remote_block_descs_ids,
    notif_msg=notif_id,
)
self.nixl_wrapper.transfer(handle)            # 异步发起
self._recving_transfers[request_id].append(handle)
```

一次 `make_prepped_xfer("READ", ...)` 带上本地与远端各几千到几万个描述符下标——4096 token、block_size 16、80 层就是 256 × 80 = 20480 对 (local, remote) 8 KB 的块——NIXL 把它们变成 UCX 的批量 RDMA READ。`notif_msg` 是传输完成后自动发给对端的通知：内容是 `请求 id:本地 world_size`，让 prefill 侧知道有多少个 decode rank 会来读、全部读完才能释放 block。`_read_blocks` 里对"完全 prefix cache 命中、不需要读"的情况直接 `send_notif`，语义相同。

之后每一步 `get_finished` → `_pop_done_transfers` 用 `check_xfer_state(handle)` 轮询：`DONE` 则取 `get_xfer_telemetry` 记录字节数与耗时进 `NixlKVConnectorStats`，`PROC` 则继续等，其他状态按失败处理。prefill 侧 `_get_new_notifs` 收通知，计数达到 world_size 后把请求标为 `done_sending`，scheduler 侧才释放 block。整条路径上 GPU 没有执行任何与传输相关的指令。

四个阶段按一个请求的生命周期串起来如下。握手只在第一次遇到某个 prefill engine 时发生一次；数据面的 READ 由 decode 侧网卡发起，期间两边的 GPU 都在跑别的请求：

![NixlConnector 一个请求的生命周期：横轴是时间，五行分别是 prefill worker、prefill scheduler、router、decode scheduler、decode worker；1～3 握手，4～7 prefill，8～17 decode 侧发起 READ、轮询、通知 prefill 释放 block、进入 decode](/img/in-post/inference-communication-nixl-request-timeline.svg)

1. 首次遇到该 prefill engine 时的一次性握手（ZMQ 旁路通道）：decode worker 向 `VLLM_NIXL_SIDE_CHANNEL_HOST/PORT` 发 `GET_META_MSG(remote_rank)`。
2. prefill scheduler 回 `NixlAgentMetadata`（UCX 地址、KV 基址、block 数与长度、layout）。
3. decode worker：`compute_tp_mapping` → `add_remote_agent` → 展开远端描述符。
4. router / 客户端把请求 A 发给 prefill scheduler（kv_producer 侧）。
5. prefill scheduler 调度 prefill。
6. prefill worker 完成 prefill，KV 留在显存 block 里。
7. prefill scheduler 向 router 返回首 token + remote block ids 与 engine 信息。
8. router 把请求 A 发给 decode scheduler（kv_consumer 侧，带 `kv_transfer_params`）。
9. decode scheduler 分配本地 block → `build_connector_meta`。
10. decode scheduler 把 `KVConnectorMetadata`（local 与 remote block ids）交给 decode worker。
11. decode worker `make_prepped_xfer` READ + `transfer`：单边 RDMA READ，网卡 DMA 搬数据。被读期间 prefill worker 继续跑请求 B 的 prefill；读取期间 decode worker 继续回放其他请求的 decode step。
12. decode worker 每步 `get_finished` → `check_xfer_state` 轮询。
13. 传输完成，NIXL 自动向 prefill worker 发 notif（请求 id 与 world_size）。
14. prefill worker `_get_new_notifs` 计数达 world_size → `done_sending`，告诉 prefill scheduler。
15. prefill scheduler `request_finished` → 释放请求 A 的 block。
16. decode worker 经 `KVConnectorOutput` 告诉 decode scheduler：请求 A 的 KV 已就位。
17. decode scheduler 让请求 A 进入 decode step。

### 3. NIXL 与 UCX

**NIXL**（NVIDIA Inference Xfer Library）是 NVIDIA 为推理数据搬运设计的库，出自 Dynamo 项目。它的抽象是：agent（一个进程一个）、内存注册（`register_memory`，支持 VRAM / DRAM / 文件等多种 memory type）、描述符列表、传输请求（READ / WRITE，带可选通知）、后端插件。后端里 UCX 负责网络与节点内 GPU 之间的传输，另有 GPUDirect Storage、POSIX 文件、对象存储等后端用于 KV 卸载到存储；vLLM 的 `backends` 配置默认只有 `UCX`。NIXL 的价值在于统一了"注册—描述—传输—通知"的接口，让 connector 不必直接面对 verbs 或 UCX 的 API，也让 KV 从显存传到远端显存、远端主机内存、本地 NVMe 用同一套代码。

**UCX**（Unified Communication X）是 HPC 领域的统一通信框架，Open MPI 等的默认传输层。它在一组 transport（`rc_verbs` / `rc_mlx5` / `dc_mlx5` 等 RDMA 传输、`tcp`、`shm` / `posix` / `sysv` 共享内存、`cuda_ipc`、`cuda_copy`、`gdr_copy`）之上做**自动选路**：两个 endpoint 之间根据可达性和性能估计选出最优 transport，同一节点内 GPU 之间选 `cuda_ipc`（走 NVLink，和第三章 custom AR 用的是同一种能力），跨节点显存之间选 RDMA 传输 + GPUDirect（`nvidia-peermem` 可用时），退化时用 `cuda_copy` 经主机内存中转，再退化用 `tcp`。UCX 的选路是它最强也最容易出问题的地方：走了 `tcp` 或 `cuda_copy` 时功能完全正常，只是带宽差一个数量级。控制它用 UCX 的标准环境变量：`UCX_TLS` 限定允许的 transport（如 `UCX_TLS=rc,cuda_copy,cuda_ipc`），`UCX_NET_DEVICES` 限定网卡（vLLM 的 NIXL 集成测试脚本里设了 `UCX_NET_DEVICES=all`），`UCX_LOG_LEVEL=info` 打印实际选择——这些是 UCX 的变量而不是 vLLM 的，以你安装的 UCX 版本文档为准。

UCX 与 NCCL 的 NET 传输解决的是同一层的问题——如何在 verbs 之上组织 RDMA 请求——但取向不同：NCCL 的 net_ib（第三、四篇）为集合通信优化，用 RDMA WRITE 推数据、proxy 线程配合 GPU kernel 的 flag 协议；UCX 为通用消息传递与单边操作优化，提供 tag matching、active message、`ucp_put` / `ucp_get`，GPU 只是内存的一种。

![NIXL 的层次与 UCX 的自动选路](/img/in-post/inference-communication-nixl-ucx-stack.svg)

### 4. Mooncake Transfer Engine

`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py` 的 `MooncakeConnector` 用 Mooncake（Moonshot AI 的 KV 缓存与传输项目）的 Transfer Engine。worker 侧 `MooncakeConnectorWorker.__init__`：

```python title="MooncakeConnectorWorker.__init__"
self.engine = TransferEngine()
protocol = kv_transfer_config.kv_connector_extra_config.get("mooncake_protocol", "rdma")
ret_value = self.engine.initialize(self.hostname, "P2PHANDSHAKE", protocol, "")   # 网卡由 Transfer Engine 自选
```

`register_kv_caches` 用 `engine.batch_register_memory(kv_data_ptrs, kv_data_lens)` 注册 KV 张量（与 NIXL 的 `register_memory` 对应）。与 NixlConnector 相反，Mooncake 路径是**prefill 侧推送**：`_send_blocks` 调 `engine.batch_transfer_sync_write(remote_session, src_ptrs, dst_ptrs, lengths)`，一次同步的批量 RDMA WRITE，在一个有 `num_workers`（默认 10）个线程的池里并发执行。Transfer Engine 自己处理多网卡的选择与分片、拓扑感知（选离 GPU 最近的网卡）、失败重试，协议可选 `rdma` / `tcp`。

NIXL 的 READ 和 Mooncake 的 WRITE 是单边 RDMA 的两个方向，[《RDMA 与 GPUDirect》的「六、发送与完成：单边与双边操作」一节](/rdma-and-gpudirect.html#六发送与完成单边与双边操作)讲过它们在 verbs 层的差别：WRITE 是发起方知道数据在哪、目标在哪，一个 WR 就走；READ 是发起方去拉，需要先知道对端地址与 rkey，完成时数据已在本地。选 READ 的好处是 decode 侧掌握节奏——它分配好 block 才去读，不需要 prefill 侧等 decode 侧准备好；选 WRITE 的好处是 prefill 完成即可推送、不必等对端来取。两者都不需要对端 CPU 与 GPU 参与数据搬运，这是与 NCCL 的本质差别。

![NIXL 的 READ 与 Mooncake 的 WRITE：谁发起](/img/in-post/inference-communication-read-vs-write.svg)

### 5. kv_buffer_device 与 host buffer 路径

`kv_buffer_device="cuda"`（默认）时 NIXL 直接注册显存为 `VRAM`，传输走 GPUDirect RDMA（跨节点）或 CUDA IPC（节点内）。`kv_buffer_device="cpu"` 时 `use_host_buffer` 为真：`initialize_host_xfer_buffer` 分配与 KV cache 同形状的 pinned host 缓冲区注册为 `DRAM`，prefill 侧 `wait_for_save` → `save_kv_to_host` 用 `copy_blocks` 把 KV 从显存拷到 host 缓冲区，decode 侧读到 host 缓冲区后 `sync_recved_kv_to_device` 拷回显存。多两次 PCIe 拷贝（[《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》的「二、PCIe：lane、代际、root complex 与 P2P」一节](/hardware-interconnect-pcie-nvlink-and-topology.html#二pcielane代际root-complex-与-p2p)：x16 PCIe 5.0 单向 64 GB/s 标称），但不依赖 `nvidia-peermem`；在 GPUDirect RDMA 不可用（跨 root complex、驱动限制、云环境）的机器上这是可用的退路。排障时"KV 传输慢"的第一个检查项就是确认自己在哪条路径上。

![kv_buffer_device：显存直传与经主机内存中转两条路径](/img/in-post/inference-communication-kv-host-buffer.svg)

把[第六章的「为什么不用 NCCL」一节](#4-为什么不用-nccl)的四个约束和本章的几条路径放在一张表里，NCCL 一列作为对照：

| | NCCL send/recv（对照） | NixlConnector（UCX） | MooncakeConnector | kv_buffer_device=cpu（NIXL 之上） |
|---|---|---|---|---|
| 发起方 / 方向 | 双边，两侧同时调用 | decode 侧发起 READ | prefill 侧发起 WRITE | 同 NIXL，但两端各多一次 D2H / H2D 拷贝 |
| 数据搬运者 | GPU kernel（占 SM）+ proxy 线程 | 网卡 DMA，GPU 不参与 | 网卡 DMA，GPU 不参与 | 网卡 DMA + `copy_blocks` 的 PCIe 拷贝 |
| 建连 | communicator 固定成员，增减实例需全体重建 | agent 两两按需握手（ZMQ 旁路） | `P2PHANDSHAKE` 两两握手 | 同 NIXL |
| 注册 | channel buffer 中转，无需注册用户内存 | 启动时 `register_memory` 整块 KV 池（VRAM） | `batch_register_memory` 整块 KV 池 | 注册 pinned host 缓冲区（DRAM） |
| 与计算的关系 | 同 stream 上的 kernel，与 decode 的 CUDA Graph 回放冲突 | CPU 线程轮询 `check_xfer_state`，与 GPU 完全解耦 | 线程池同步 WRITE，与 GPU 解耦 | 拷贝占用 PCIe 与一次 kernel，其余解耦 |
| 失败范围 | 整个 communicator abort | 单请求（`_handle_failed_transfer`、`kv_load_failure_policy`） | 单请求 | 单请求 |
| 依赖 | NCCL | GPUDirect RDMA（`nvidia-peermem` / DMA-BUF）或节点内 `cuda_ipc` | Mooncake Transfer Engine + RDMA | 不依赖 GDR，受 PCIe 带宽限制 |

Table: KV 传输各路径与 NCCL 的对照

## 八、测一测与比一比：推理侧的排障

### 1. TP all_reduce：先看走了哪个后端

TP all_reduce 延迟异常——decode 每 token 延迟比预期高、profiler 里通信 kernel 时间长——的排查顺序：

1. 启动日志里找 `Using [...] all-reduce backends (in dispatch order) for group 'tp'`：
   - 期望 8 卡 NVSwitch：`['CUSTOM', 'SYMM_MEM', 'PYNCCL']`（默认配置）
   - 只有 `['PYNCCL']` → custom AR 与 symm mem 都被禁用，查第 2 步
2. 往上翻 `Custom allreduce is disabled because ...` 的 warning，对照[第三章的「启用条件」一节](#4-启用条件)：
   - `unsupported world size` → TP 不在 {2,4,6,8}
   - `spans across nodes` → TP group 跨了节点（另见第 6 步）
   - `not supported on more than two PCIe-only GPUs` → NVLink 全互联检测失败：`nvidia-smi topo -m` 看是否全是 `NV#`
   - `lacks GPU P2P capability or P2P test failed` → 删掉 `VLLM_CACHE_ROOT` 下 `gpu_p2p_access_cache_for_*.json` 重测；容器里检查 IPC namespace（`--ipc=host`）与 `/dev/shm`
   - `missing custom allreduce library` → 安装的 vLLM 没带 custom op（CPU 版或编译不全）

   `SymmMemCommunicator: ... multicast operations are not supported` → 无 NVSwitch 多播，symm mem 禁用，正常。
3. 确认 `--disable-custom-all-reduce` 没有被设置；`VLLM_BATCH_INVARIANT=1` 会隐式关闭它。
4. profiler（torch profiler，vLLM 的 `profiler_config` 或 `LLM.start_profile` / `stop_profile`）里看 kernel 名：
   - `cross_device_reduce_1stage` / `2stage` → custom AR
   - `multimem_all_reduce_kernel` → torch symm mem
   - `ncclDevKernel_AllReduce_*` → PyNccl
5. 消息大小是否落在预期区间：batch 大时 128 KB 会变成几 MB，自然切到 symm mem 或 PyNccl，这不是异常。
6. TP 是否跨了节点（多机 TP）：每层两次 all_reduce 走 IB，延迟几十 µs 是正常的，此时该改 PP 而不是调通信。
7. 与 nccl-tests 对照：同一台机器 `all_reduce_perf -b 16K -e 4M -g 8` 的小消息端延迟（读法见[《nccl-tests、调优与排障》的「三、带宽曲线的读法」一节](/nccl-tests-tuning-and-debugging-hangs.html#三带宽曲线的读法)），PyNccl 的每次 all_reduce 不应明显高于它；custom AR 应明显低于它。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：TP all_reduce 慢的判别树：先看启动日志里的后端列表，再看 TP 是否跨节点，最后和 nccl-tests 同尺寸比
flowchart TB
    START["<b>decode 每 token 延迟高</b><br/>• profiler 里通信 kernel 时间长<br/>• 后端列表：启动日志 Using [...] all-reduce backends"]
    START --> Q1{"后端列表里有什么？"}
    Q1 -->|"只有 PYNCCL"| DIS["<b>custom AR 与 symm mem 都没启用</b><br/>• 往上找 Custom allreduce is disabled because ...<br/>• unsupported world size：TP 不在 2 / 4 / 6 / 8<br/>• PCIe-only GPUs：topo -m 是否全是 NV#<br/>• P2P test failed：删 gpu_p2p_access_cache_for_*.json，查 --ipc=host<br/>• --disable-custom-all-reduce、VLLM_BATCH_INVARIANT=1 也会关掉它"]
    Q1 -->|"CUSTOM、SYMM_MEM、PYNCCL"| Q2{"TP 跨节点吗？"}
    Q2 -->|"跨"| MULTI["<b>多机 TP</b><br/>• 每层两次 all_reduce 走 IB，几十 µs 是正常的<br/>• 该改成 PP，而不是调通信"]
    Q2 -->|"不跨"| K["<b>profiler 看 kernel 名与消息大小</b><br/>• cross_device_reduce_1stage / 2stage：custom AR<br/>• multimem_all_reduce_kernel：symm mem<br/>• ncclDevKernel_AllReduce_*：PyNccl<br/>• batch 大时消息到几 MB，切到后两者是正常的"]
    K --> Q3{"比 nccl-tests 同尺寸慢？"}
    Q3 -->|"慢"| SLOW["<b>框架侧开销</b><br/>• 基线：all_reduce_perf -b 16K -e 4M -g 8<br/>• PyNccl 不应明显高于它，custom AR 应明显低于它"]
    Q3 -->|"不慢"| FINE["<b>通信已到基线</b><br/>• 延迟要从别处省：后端区间、batch 大小"]
    classDef dec fill:#fff8e1,stroke:#f9a825;
    classDef leaf fill:#e3f2fd,stroke:#1565c0;
    classDef bad fill:#ffebee,stroke:#c62828;
    class Q1,Q2,Q3 dec;
    class K,MULTI,FINE leaf;
    class DIS,SLOW bad;
```

### 2. KV 传输慢：从路径到亲和

KV 传输的症状是 decode 侧 TTFT 高、`vllm:nixl_xfer_time_seconds` 直方图偏大、或日志里 `NixlKVConnectorStats` 的 `Throughput (MB/s)` 远低于网卡带宽。排查顺序：

1. 算理论值：每请求字节数（[第六章](#六算一算pd-分离的-kv-传输)的公式）/ 每 rank 网卡单向带宽；`Throughput (MB/s)` 应达到它的 70–90%——前提是 KV 按 ≥32–64 KiB 的页批量写；页太小或逐条小写会掉到线速的一两成。
2. 走的是哪条路径？
   - `kv_buffer_device` 是 cuda 还是 cpu（cpu 多两次 PCIe 拷贝，且 host 缓冲区受 PCIe 带宽限制）
   - `UCX_LOG_LEVEL=info` 看 UCX 选了哪个 transport：跨节点期望 `rc_mlx5` / `dc_mlx5` + GPUDirect；看到 `tcp` 或 `cuda_copy` 说明退化了
   - GPUDirect RDMA 是否可用：`lsmod | grep nvidia_peermem`（或 DMA-BUF 支持）；`ib_write_bw --use_cuda` 能否跑通（检查方法见[《RDMA 与 GPUDirect》的「十、测一测与比一比：诊断工具」一节](/rdma-and-gpudirect.html#十测一测与比一比诊断工具)）
3. GPU 与 NIC 亲和：`nvidia-smi topo -mp` 看每个 GPU 到其网卡是 PIX/PXB 还是 SYS（读矩阵的方法见[《硬件互联》的「五、读拓扑：nvidia-smi topo -m、lspci -tv 与 topo -mp」一节](/hardware-interconnect-pcie-nvlink-and-topology.html#五读拓扑nvidia-smi-topo--mlspci--tv-与-topo--mp)）；`UCX_NET_DEVICES` 限定每个 rank 用离自己最近的网卡，否则 8 个 rank 可能挤到同一张卡上。
4. 内存注册：`register_kv_caches` 只在启动时做一次，看启动日志 `Registering KV_Caches` 后是否有注册失败或回退；注册显存失败通常意味着 peermem 不可用，UCX 会静默退到 `cuda_copy`。
5. 描述符数量：block_size 小、层数多时一次传输有数万个 8 KB 描述符，NIC 的每描述符开销开始显现；HND layout 与 `enable_cross_layers_blocks` 让每个 block 的 K/V 或多层连续，减少描述符数。
6. 与 ib_write_bw 对照：两台机器之间 `ib_write_bw -d <hca> --use_cuda=<gpu> -s 8192 -q 4` 的带宽是网卡 + GDR 这条路径的上限；NIXL 的 Throughput 与它的差距就是软件栈（描述符、线程、握手）的开销。
7. 异构 TP：D TP > P TP 时多个 D rank 读同一个 P rank，P 侧那张网卡的出向带宽被共享；看 P 侧网卡计数器。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：KV 传输慢的判别树：先分 host buffer 还是显存直传，再看 UCX 是否退化、网卡亲和，最后和 ib_write_bw 比
flowchart TB
    START["<b>KV 传输慢</b><br/>• TTFT 高、vllm:nixl_xfer_time_seconds 偏大<br/>• NixlKVConnectorStats 的 Throughput 远低于网卡带宽<br/>• 先算理论值：每请求字节 ÷ 每 rank 网卡单向带宽<br/>• transport：UCX_LOG_LEVEL=info 打印的选择"]
    START --> Q1{"kv_buffer_device？"}
    Q1 -->|"cpu"| HOST["<b>host buffer 路径</b><br/>• 两端各多一次 PCIe 拷贝<br/>• GDR 可用时改回 cuda"]
    Q1 -->|"cuda"| Q2{"UCX 选的 transport？"}
    Q2 -->|"tcp 或 cuda_copy"| DEG["<b>退化：GDR 没生效</b><br/>• lsmod 看 nvidia_peermem，或 DMA-BUF 支持<br/>• ib_write_bw --use_cuda 能否跑通<br/>• 启动日志 Registering KV_Caches 之后有无注册失败"]
    Q2 -->|"rc_mlx5 / dc_mlx5"| Q3{"网卡亲和对吗？"}
    Q3 -->|"不对"| AFF["<b>亲和</b><br/>• topo -mp：GPU 到网卡应为 PIX / PXB，不是 SYS<br/>• UCX_NET_DEVICES 让每个 rank 用离自己最近的网卡"]
    Q3 -->|"对"| Q4{"接近 ib_write_bw 吗？"}
    Q4 -->|"差得远"| SW["<b>软件栈开销</b><br/>• 描述符太多：block 小、层多<br/>• HND layout、enable_cross_layers_blocks 减少描述符<br/>• 异构 TP：多个 D rank 读同一个 P rank，看 P 侧网卡计数器"]
    Q4 -->|"接近"| LINK["<b>已到这条路径的上限</b><br/>• 对照 ib_write_bw -d hca --use_cuda=gpu -s 8192 -q 4"]
    classDef dec fill:#fff8e1,stroke:#f9a825;
    classDef leaf fill:#e3f2fd,stroke:#1565c0;
    classDef bad fill:#ffebee,stroke:#c62828;
    class Q1,Q2,Q3,Q4 dec;
    class HOST,LINK leaf;
    class DEG,AFF,SW bad;
```

### 3. 两条路径共用的检查项

- **容器与 IPC。** custom AR 的 `cudaIpcOpenMemHandle` 与 UCX 的 `cuda_ipc` 都要求进程在同一个 IPC namespace；容器化部署要 `--ipc=host` 或共享 IPC namespace，否则 P2P 检测失败、UCX 节点内退化到 `cuda_copy`。
- **`CUDA_VISIBLE_DEVICES` 与物理 id。** `CustomAllreduce.__init__` 先按 `CUDA_VISIBLE_DEVICES` 把本 rank 的设备号换算成物理 id 并在 group 内 `all_gather`，再把物理 id 列表交给 `is_fully_connected` 查 NVML；P2P 缓存文件名带 `CUDA_VISIBLE_DEVICES`。不同实例用不同的可见设备集合时缓存互不干扰，但改了设备映射要删缓存。
- **多张网卡与 NCCL 的关系。** 同一台机器上 TP 的 PyNccl 兜底（跨节点时）与 KV 传输的 UCX 共用网卡，`NCCL_IB_HCA` 与 `UCX_NET_DEVICES` 要一致地按 GPU 亲和分配。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：两条通信路径共用的三样东西：IPC namespace、可见设备到物理 id 的换算、同一组网卡
flowchart LR
    TP["<b>TP all_reduce</b><br/>• custom AR<br/>• 跨节点时 PyNccl 兜底"]
    KV["<b>KV 传输</b><br/>• NIXL 之上的 UCX"]
    IPC["<b>同一个 IPC namespace</b><br/>• custom AR 的 cudaIpcOpenMemHandle<br/>• UCX 的 cuda_ipc<br/>• 容器要 --ipc=host，否则 P2P 检测失败、UCX 退到 cuda_copy"]
    DEV["<b>CUDA_VISIBLE_DEVICES 与物理 id</b><br/>• custom AR 换算成物理 id 再查 NVML<br/>• P2P 缓存文件名带可见设备集合<br/>• 改了设备映射要删缓存"]
    NIC["<b>同一组网卡</b><br/>• PyNccl 与 UCX 共用<br/>• NCCL_IB_HCA 与 UCX_NET_DEVICES 按 GPU 亲和一致分配"]
    TP --> IPC
    KV --> IPC
    TP --> DEV
    TP --> NIC
    KV --> NIC
    classDef path fill:#e3f2fd,stroke:#1565c0;
    classDef res fill:#fff8e1,stroke:#f9a825;
    class TP,KV path;
    class IPC,DEV,NIC res;
```

## 九、本文小结

### 1. 要点回顾

- **decode TP all_reduce**
  - S = batch_tokens × hidden × 2 B，batch 8 / hidden 8192 → 128 KB；每步 2 × 层数 次
  - NVLink 上 S/β < 1 µs，全部时间是 α；优化目标只有一个：压低每次调用的固定开销
- **NCCL 的固定开销**
  - 调优表模型：Ring+LL 8 卡 ≈ 6.6 + 14 × 0.6 = 15 µs；launch、2(n-1) 步串行握手、LL 协议
  - 节点内 P2P 数据路径不经 proxy，跨节点每步经 proxy
- **custom all-reduce**
  - IPC 映射对端显存 + Signal flag 同步 + 一个最多 36 个 block 的 kernel；one-shot 2 次 barrier
  - two-shot 2 次 barrier + 中间缓冲区一轮读写；8 卡 < 256 KB 用 one-shot；bit 级一致的累加顺序
- **7 µs 省在哪里**（17 µs 对 10 µs，模型推算）：14 步串行握手变成 2 次 barrier，省 7.2 µs；多读的字节多付 0.4 µs；kernel 启动两边一样，CUDA Graph 回放时都不付
- **为什么不能用于训练**：消息上限 8 MB、只能节点内、地址必须 IPC 注册且固定、中间缓冲区容量有限、无重叠 / 无容错
- **后端选择链（v0.23.0）**
  - NCCL symm mem（可选）→ quick reduce（ROCm）→ FlashInfer（可选）→ custom AR → torch symm mem → PyNccl → torch.distributed
  - 日志 `Using [...] all-reduce backends`
- **PyNccl**：ctypes 加载 libnccl.so（`VLLM_NCCL_SO_PATH`）；stream 由调用者传、无 watchdog、可捕获
- **对称内存**
  - torch symm mem：H100 8 卡 256 KB ～ 64 MB 用 multimem（NVSwitch 多播归约）
  - NCCL symm mem：`ncclMemAlloc` + `ncclCommWindowRegister`，让 NCCL 自己少付固定开销
- **CUDA Graph**：捕获期间 RankData 槽位预留、`register_graph_buffers` 事后交换 IPC 句柄填对端地址
- **KV 传输的账**
  - 每 token 每层 2 × num_kv_heads × head_dim × dtype；Llama-3-70B 320 KB/token，4096 token 1.25 GiB
  - TP8 每 rank 160 MiB，400 Gb/s 网卡 ≈ 3.4 ms（理论）
- **什么时候传 / 传给谁**：vLLM 按请求粒度、decode 侧 READ；按层钩子是空实现；异构 TP 按 KV head 映射（`tp_mapping.py`）
- **为什么不用 NCCL**：点对点 + 动态对端 + 无归约 + 与计算解耦 + 按请求隔离失败 → 单边 RDMA READ/WRITE
- **KVConnector**：scheduler 侧决定 block 列表，worker 侧注册 / 握手 / 传输 / 轮询；传输层只在 worker 侧
- **NIXL / UCX / Mooncake**
  - NIXL：`register_memory`、`make_prepped_xfer("READ")`、notif；UCX 自动选路（cuda_ipc / rc / tcp）
  - Mooncake：`batch_transfer_sync_write` 推送

### 2. 排障检查项 / 决策要点

- TP all_reduce 慢：→ 启动日志后端列表 → custom AR 禁用原因 warning → profiler kernel 名 → 消息大小区间 → TP 是否跨节点 → 与 all_reduce_perf 小消息端对照
- KV 传输慢：→ 理论值（字节 / 每 rank 网卡带宽）→ kv_buffer_device → UCX transport（UCX_LOG_LEVEL）→ GDR 可用性 → GPU–NIC 亲和（topo -mp、UCX_NET_DEVICES）→ 注册日志 → 描述符数量 → 与 ib_write_bw --use_cuda 对照
- 决策：TP 放哪里：→ 节点内、NVLink 全互联；跨节点用 PP
- 决策：KV 用什么传：→ 默认 NixlConnector（UCX），显存直传；GDR 不可用时 kv_buffer_device=cpu；已有 Mooncake 生态用 Mooncake
- 决策：何时自己写原语：→ 消息 < 几百 KB、节点内、地址固定、每步上百次、失败可整体重启——五条都满足才值得

### 3. 本篇涉及的源码与工具位置

| 内容 | 位置 |
|---|---|
| custom AR kernel | `csrc/custom_all_reduce.cuh`：`cross_device_reduce_1stage`、`cross_device_reduce_2stage`、`CustomAllreduce::allreduce` / `register_buffer` / `register_graph_buffers` / `get_graph_buffer_ipc_meta` |
| flag 同步与共用结构 | 同一文件 `csrc/custom_all_reduce.cuh`：`Signal`、`RankData`、`RankSignals`、`barrier_at_start`、`barrier_at_end`、`st_flag_release` / `ld_flag_acquire`、`packed_reduce`、`kMaxBlocks` / `defaultBlockLimit` |
| torch 绑定 | `csrc/libtorch_stable/custom_all_reduce.cu`：`init_custom_ar`、`all_reduce`、`meta_size`、`allocate_shared_buffer_and_handle`、`open_mem_handle` |
| Python 侧 custom AR | `vllm/distributed/device_communicators/custom_all_reduce.py`：`CustomAllreduce.__init__` / `should_custom_ar` / `custom_all_reduce` / `capture` / `register_graph_buffers` / `create_shared_buffer`、`_can_p2p` |
| 阈值表与 P2P 检测 | `vllm/distributed/device_communicators/all_reduce_utils.py`：`CUSTOM_ALL_REDUCE_MAX_SIZES`、`SYMM_MEM_ALL_REDUCE_MAX_SIZES`、`NCCL_SYMM_MEM_ALL_REDUCE_CONFIG`、`should_nccl_symm_mem_allreduce`、`gpu_p2p_access_check`、`can_actually_p2p` |
| 后端选择链 | `vllm/distributed/device_communicators/cuda_communicator.py`：`CudaCommunicator.__init__` / `all_reduce` / `_log_all_reduce_backend_selection` |
| PyNccl | `vllm/distributed/device_communicators/pynccl.py`：`PyNcclCommunicator`、`register_nccl_symmetric_ops`<br/>`pynccl_wrapper.py`：`NCCLLibrary`<br/>`vllm/utils/nccl.py`：`find_nccl_library`<br/>`pynccl_allocator.py`：`is_symmetric_memory_enabled` |
| 对称内存 | `vllm/distributed/device_communicators/symm_mem.py`：`SymmMemCommunicator`；PyTorch `torch/csrc/distributed/c10d/symm_mem/CUDASymmetricMemoryOps.cu`：`multimem_all_reduce_kernel` |
| FlashInfer / quick reduce | `flashinfer_all_reduce.py`：`FlashInferAllReduce.should_use_fi_ar`；`quick_all_reduce.py`：`QuickAllReduce`（ROCm） |
| group 管理 | `vllm/distributed/parallel_state.py`：`GroupCoordinator`（`all_reduce`、`_all_reduce_out_place`、`graph_capture`、`use_custom_op_call`）、`get_tp_group` / `get_pp_group` / `get_dp_group`、`set_custom_all_reduce`、`initialize_model_parallel`、`in_the_same_node_as` |
| NVLink 全互联检测 | `vllm/platforms/cuda.py`：`is_fully_connected`（`nvmlDeviceGetP2PStatus`） |
| 配置 | `vllm/config/parallel.py`：`ParallelConfig.disable_custom_all_reduce`；`vllm/config/kv_transfer.py`：`KVTransferConfig`（`kv_connector`、`kv_role`、`kv_buffer_device`、`kv_connector_extra_config`） |
| 环境变量 | `vllm/envs.py`：`VLLM_NCCL_SO_PATH`、`VLLM_ALLREDUCE_USE_SYMM_MEM`、`VLLM_ALLREDUCE_USE_FLASHINFER`、`VLLM_USE_NCCL_SYMM_MEM`、`VLLM_DISABLE_PYNCCL`、`VLLM_SKIP_P2P_CHECK`、`VLLM_BATCH_INVARIANT`、`VLLM_NIXL_SIDE_CHANNEL_HOST` / `_PORT`、`VLLM_KV_CACHE_LAYOUT`；`csrc` 里的 `VLLM_CUSTOM_ALLREDUCE_ALGO` |
| KVConnector 基类 | `vllm/distributed/kv_transfer/kv_connector/v1/base.py`：`KVConnectorBase_V1`、`KVConnectorRole`；`factory.py`：`KVConnectorFactory.register_connector` |
| NIXL connector | `vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py`（`NixlConnector` 门面，空的 `wait_for_layer_load` / `save_kv_layer`）、`scheduler.py`（`NixlConnectorScheduler`、`_nixl_handshake_listener`）、`worker.py`（`NixlConnectorWorker.register_kv_caches` / `register_local_xfer_handler` / `_nixl_handshake` / `add_remote_agent` / `_read_blocks` / `_pop_done_transfers` / `_get_new_notifs` / `_handle_failed_transfer`）、`metadata.py`（`NixlAgentMetadata`、`NixlHandshakePayload`、`NixlConnectorMetadata`）、`tp_mapping.py`（`compute_tp_mapping`、`TPMapping`）、`stats.py`（`NixlKVConnectorStats`、`NixlPromMetrics`） |
| Mooncake connector | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py`：`MooncakeConnectorWorker`（`TransferEngine.initialize`、`batch_register_memory`、`batch_transfer_sync_write`） |
| KV 页大小 | `vllm/v1/kv_cache_interface.py`：`AttentionSpec.real_page_size_bytes` / `page_size_bytes` |
| NCCL 调优常数 | NCCL 2.28.9 `src/graph/tuning.cc`：`ncclTunerConstantsDefaults`（`baseLatencies`、`hwLatencies`）与 ring 延迟公式；`src/enqueue.cc`：`ncclLaunchPrepare`、`ncclLaunchKernel` |
| 工具 | `nvidia-smi topo -m` / `-mp`、`lsmod`（查 `nvidia_peermem`）、`ib_write_bw --use_cuda`、nccl-tests `all_reduce_perf`、torch profiler、UCX 的 `UCX_TLS` / `UCX_NET_DEVICES` / `UCX_LOG_LEVEL` |

Table: 本篇涉及的源码与工具位置

### 4. comm-probe 本篇增量

本篇给 comm-probe 加两件东西：`tp_ar_bench.py` 测 vLLM 各 all_reduce 后端的每次调用延迟，`kv_xfer/` 搭一对 PD 实例测 KV 传输带宽。

**`tp_ar_bench.py`**：用 `torchrun` 启动 N 个进程，直接初始化 vLLM 的分布式环境与 TP group（与 `tests/distributed/test_custom_all_reduce.py` 相同的方式），对一组消息大小分别在 eager 与 CUDA Graph 下测 `get_tp_group().all_reduce` 的延迟，并与 PyNccl 单独调用对照。开关后端不需要改源码：`set_custom_all_reduce(False)` 关掉 custom AR（等价于 `--disable-custom-all-reduce`），环境变量 `VLLM_ALLREDUCE_USE_SYMM_MEM=0` 关掉 torch symm mem，两者都关就只剩 PyNccl。

```python title="comm-probe/tp_ar_bench.py"
# comm-probe/tp_ar_bench.py —— torchrun --nproc_per_node 8 tp_ar_bench.py [--no-custom-ar]
# 对照：VLLM_ALLREDUCE_USE_SYMM_MEM=0 torchrun ... ；nccl-tests: all_reduce_perf -b 16K -e 4M -f 2 -g 8
import argparse, os, torch, torch.distributed as dist
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (init_distributed_environment, ensure_model_parallel_initialized,
                              get_tp_group, graph_capture)
from vllm.distributed.parallel_state import set_custom_all_reduce

def bench(fn, iters=200, warmup=20):
    for _ in range(warmup):
        fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(); s.record()
    for _ in range(iters):
        fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000 / iters          # µs / call

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--no-custom-ar", action="store_true")
    ap.add_argument("--hidden", type=int, default=8192); args = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    set_custom_all_reduce(not args.no_custom_ar)     # == ParallelConfig.disable_custom_all_reduce
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(world, rank, "env://", rank)
        ensure_model_parallel_initialized(tensor_model_parallel_size=world, pipeline_model_parallel_size=1)
    tp = get_tp_group(); dc = tp.device_communicator
    if rank == 0:
        print("backends:", "CUSTOM" if dc.ca_comm and not dc.ca_comm.disabled else "-",
              "SYMM_MEM" if dc.symm_mem_comm and not dc.symm_mem_comm.disabled else "-", "PYNCCL")
        print(f"{'tokens':>6} {'bytes':>9} {'eager_us':>9} {'graph_us':>9} {'pynccl_us':>10}")
    for tokens in (1, 8, 32, 128, 512):
        x = torch.randn(tokens, args.hidden, dtype=torch.bfloat16, device="cuda")
        eager = bench(lambda: tp.all_reduce(x))
        with graph_capture(device=x.device) as ctx:                 # 触发 ca_comm.capture()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=ctx.stream):
                y = tp.all_reduce(x)
        graph = bench(g.replay)
        pyn = bench(lambda: dc.pynccl_comm.all_reduce(x)) if dc.pynccl_comm else float("nan")
        dist.barrier()
        if rank == 0:
            print(f"{tokens:>6} {x.numel() * 2:>9} {eager:>9.1f} {graph:>9.1f} {pyn:>10.1f}")

if __name__ == "__main__":
    main()
```

读法：`eager_us` 一列在 custom AR 开启时应明显低于 `pynccl_us`，且随字节数几乎不变（纯 α）；`graph_us` 进一步去掉 launch 成本，是 decode 真实看到的数字；`tokens` 增大到 custom AR 的 `max_size` 之上（默认 8 MB，开 symm mem 时 H100 8 卡为 256 KB，即 tokens = 16）后 `eager_us` 会跳到另一个后端的水平——这个跳变点就是[第四章那张区间表](#5-一张表按消息大小与拓扑看各后端的适用区间)的实测版。`pynccl_us` 应与同机 `all_reduce_perf` 相同字节数的 `time(us)` 列接近；两者差得远，先查 nccl-tests 那边的环境（[《nccl-tests、调优与排障》](/nccl-tests-tuning-and-debugging-hangs.html)）。

**`kv_xfer/`**：一个 `run_pd.sh` 启动两个 vLLM 实例（prefill 用 `kv_role=kv_producer`、decode 用 `kv_consumer`，都用 `NixlConnector`），请求经一个 PD 代理转发：先发给 prefill 实例，再带着返回的 KV 位置发给 decode 实例，decode 侧才会去拉 KV。跑完一批固定长度的请求后，`probe.py` 从 decode 实例的 `/metrics` 里取 `vllm:nixl_xfer_time_seconds` 与 `vllm:nixl_bytes_transferred` 算出实际带宽，与[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)的 `ib_write_bw --use_cuda` 结果、[第六章](#六算一算pd-分离的-kv-传输)的理论值并排打印。关键的启动参数：

```bash title="comm-probe/kv_xfer/run_pd.sh"
# comm-probe/kv_xfer/run_pd.sh —— 单机两实例示意；跨机时把 kv_ip / side channel host 换成对端地址
MODEL=${MODEL:-meta-llama/Llama-3.1-70B-Instruct}
KV_P='{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_buffer_device":"cuda"}'
KV_D='{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_buffer_device":"cuda"}'
# UCX 标准变量：限定 transport 与网卡，按 nvidia-smi topo -mp 的亲和为每个实例选网卡
export UCX_TLS=${UCX_TLS:-rc,cuda_copy,cuda_ipc}
export UCX_LOG_LEVEL=${UCX_LOG_LEVEL:-info}
CUDA_VISIBLE_DEVICES=0,1,2,3 UCX_NET_DEVICES=${P_NICS:-all} VLLM_NIXL_SIDE_CHANNEL_PORT=5600 \
  vllm serve $MODEL --port 8100 --tensor-parallel-size 4 --kv-transfer-config "$KV_P" &
CUDA_VISIBLE_DEVICES=4,5,6,7 UCX_NET_DEVICES=${D_NICS:-all} VLLM_NIXL_SIDE_CHANNEL_PORT=5601 \
  vllm serve $MODEL --port 8200 --tensor-parallel-size 4 --kv-transfer-config "$KV_D" &
wait
```

两个实例起来以后，在另一个终端起代理、发请求、读指标。代理用 vLLM 仓库里的 `tests/v1/kv_connector/nixl_integration/toy_proxy_server.py`：

```bash title="comm-probe/kv_xfer/send.sh：经代理发请求，再读 decode 侧的指标"
MODEL=${MODEL:-meta-llama/Llama-3.1-70B-Instruct}
python toy_proxy_server.py --port 8000 --prefiller-hosts localhost --prefiller-ports 8100 \
  --decoder-hosts localhost --decoder-ports 8200 &
until curl -sf localhost:8000/healthcheck >/dev/null; do sleep 1; done
vllm bench serve --model $MODEL --port 8000 --dataset-name random \
  --random-input-len 4096 --random-output-len 64 --num-prompts 32
python probe.py localhost:8200 400 45.2      # 网卡 Gb/s、ib_write_bw --use_cuda 实测的 GB/s
```

{% raw %}
```python title="comm-probe/kv_xfer/probe.py"
# comm-probe/kv_xfer/probe.py —— 取 decode 侧 /metrics 里的 NIXL 直方图算带宽，与理论值、ib_write_bw 对照
import re, sys, urllib.request
def hist_sum(text, name):                 # prometheus 直方图的 _sum
    m = re.search(rf'^{name}_sum(?:{{[^}}]*}})? ([0-9.e+-]+)', text, re.M)
    return float(m.group(1)) if m else 0.0
metrics = urllib.request.urlopen(f"http://{sys.argv[1]}/metrics").read().decode()
secs, byts = hist_sum(metrics, "vllm:nixl_xfer_time_seconds"), hist_sum(metrics, "vllm:nixl_bytes_transferred")
nic_gbps, ib_write_bw_gbs = float(sys.argv[2]), float(sys.argv[3])   # 例：400  45.2（ib_write_bw --use_cuda 实测 GB/s）
print(f"NIXL:        {byts/1e9:.2f} GB in {secs:.3f} s → {byts/secs/1e9:.1f} GB/s per rank (avg over transfers)")
print(f"theory:      {nic_gbps/8:.1f} GB/s per NIC (unidirectional)   ib_write_bw: {ib_write_bw_gbs:.1f} GB/s")
print(f"efficiency:  {byts/secs/1e9/(nic_gbps/8)*100:.0f}% of NIC, {byts/secs/1e9/ib_write_bw_gbs*100:.0f}% of ib_write_bw")
```
{% endraw %}

注意 `probe.py` 里的每 rank 带宽是"传输进行期间"的平均值——`nixl_xfer_time_seconds` 只计时传输本身，不含握手与排队，所以它衡量的是数据面效率，正好用来和 `ib_write_bw` 比。差一两成是正常的软件开销；差一倍以上去查[第八章的「KV 传输慢：从路径到亲和」一节](#2-kv-传输慢从路径到亲和)——多数情况是 UCX 选了 `cuda_copy` 或 `tcp`，或者 8 个 rank 的流量挤在一两张网卡上。

到这里，comm-probe 的推理侧部分齐了：`tp_ar_bench.py` 用同一套 all_reduce 输入在 vLLM 的各后端之间切换，`kv_xfer/` 用一对 PD 实例把 NIXL 的传输带宽和《RDMA 与 GPUDirect》的 `ib_write_bw` 放在一起比。两个脚本都只做一件事——把本篇算出来的理论值（[第二章](#二算一算decode-阶段-tp-all_reduce-的账)的 α、[第六章](#六算一算pd-分离的-kv-传输)的字节数除以网卡带宽）和机器上实际跑出来的数字并排打印，差距就是[第八章](#八测一测与比一比推理侧的排障)两张清单要查的东西。

推理侧还剩一种通信没有讲：MoE 模型的专家并行。它和本篇的两个场景都不一样——既不是几十 KB 的节点内归约，也不是点对点的大块搬运，而是每层两次、目标由路由结果决定、跨节点、消息大小从 decode 的几 KB 到 prefill 的几 MB 的 all_to_all；NCCL 的 all_to_all 要先交换每个对端的 token 数、做一次 host 同步，再由 CPU 的 proxy 线程逐条发起网络发送，decode 一层只有几百微秒，付不起这笔延迟的账；DeepEP 用 NVSHMEM 的 IBGDA 让 GPU 自己写网卡的工作队列。[《MoE 的通信：all-to-all、DeepEP 与 GPU 发起的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)也是本系列的最后一篇，讨论它，并给出全系列的总结。

> **一层 MoE 的 dispatch + combine，在 EP=64 跨 8 节点时，每个 token 要跨多少条链路、搬多少字节、走几步？为什么 NCCL 的 all_to_all 在 decode 时不够用，DeepEP 又是怎么把它做到几百微秒以内的？**

## 十、自测

1. 8 卡 TP、hidden 8192、batch 8 个 token 的 decode 一步，每层 all_reduce 的消息多大？一个 80 层的模型一步做几次？

   <details markdown="1"><summary>答案</summary>

   $$8 \times 8192 \times 2$$ B = 128 KB；每层 attention 与 MLP 各一次共 2 次，80 层 160 次——按模型每次省约 7 µs，就是每步省约 1.1 ms。

   </details>

2. one-shot 与 two-shot custom all-reduce 各怎么做？vLLM 在什么消息大小上切换？

   <details markdown="1"><summary>答案</summary>

   one-shot：每卡读全部 $$n-1$$ 个对端的完整 buffer 在本地归约，2 次 barrier；two-shot：先 reduce-scatter 各归约 $$1/n$$ 再 all-gather，多一轮中间缓冲区读写但流量 $$O(S)$$。kernel 里 8 卡的切换点是 256 KB。但 vLLM 默认开着 torch 对称内存，8 卡 H100 上 custom all-reduce 的上限也正好收紧到 256 KB，所以默认只会走 one-shot，更大的交给对称内存；关掉它（`VLLM_ALLREDUCE_USE_SYMM_MEM=0`），256 KB ～ 8 MB 才走 two-shot，再大交给 NCCL。

   </details>

3. custom all-reduce 为什么能捕获进 CUDA Graph 而 NCCL（经 ProcessGroupNCCL）不好捕获？捕获时 IPC 地址怎么处理？

   <details markdown="1"><summary>答案</summary>

   它是一个普通 kernel，输入地址固定；ProcessGroupNCCL 有 watchdog、event、stream 编排与 CPU 侧逻辑。捕获期间为每个中间 buffer 预留 `RankData` 槽位，捕获结束后 `register_graph_buffers` 交换 IPC 句柄把对端地址填进去。

   </details>

4. Llama-3-70B TP8、一个 4096 token 的请求做 PD 分离，KV 多大？每个 rank 传多少？400 Gb/s 网卡理论要多久？

   <details markdown="1"><summary>答案</summary>

   每 token 320 KB × 4096 = 1.25 GiB；TP8 每 rank 160 MiB；160 MiB / 50 GB/s ≈ 3.4 ms（理论），与 decode 一步同量级，所以要与计算重叠、按请求粒度传。

   </details>

5. KV 传输为什么不用 NCCL 而用 NIXL / UCX / Mooncake 一类单边 RDMA？

   <details markdown="1"><summary>答案</summary>

   点对点而非集合、对端动态（哪台 decode 机接这个请求运行时才知道）、无归约、要与计算解耦、要按请求隔离失败；NCCL 的 communicator 是静态成员集合、集合语义、失败即全体 abort。单边 RDMA READ / WRITE 天然匹配：decode 侧按请求 READ prefill 侧的 KV。

   </details>

[^q0]: 128 KB 在 NVLink 上的传输时间 $$S/\beta < 1$$ µs，这次 all_reduce 的全部时间都是 $$\alpha$$。NCCL 的约 17 µs 按它自己的调优常数推算：6.6 µs 基础开销、Ring + LL 的 $$2(n-1) = 14$$ 步串行握手（每步 0.6 µs，共 8.4 µs）、搬数据约 1.6 µs。vLLM 的 custom all-reduce 用 CUDA IPC 把 8 张卡的 buffer 互相映射进各自地址空间、用 `Signal` flag 做 barrier，one-shot 版本每张卡直接读 7 个对端的完整数据在本地归约——6.6 µs 基础开销、2 次 barrier 约 1.2 µs、读 896 KB 约 2.0 µs，合计约 10 µs；累加顺序固定所以 bit 级一致。省下的约 7 µs 来自 14 步握手变成 2 次 barrier。kernel 启动不在差额里：vLLM 用 PyNccl 直接调 NCCL，两边都能捕获进 CUDA Graph，回放时都不付启动成本。这笔账的前提是传统 NCCL ring 路径：开了 NCCL 的对称内存之后，8 卡上 custom AR 的优势区间只剩 16 KiB–128 KiB，128 KB 及以上又回到 NCCL 更快。详见[第二章](#二算一算decode-阶段-tp-all_reduce-的账)、[第三章](#三看一看custom-all-reduce-的实现)、[第四章](#四后端选择链与-pynccl)、[第五章](#五cuda-graph-与通信)。
[^q1]: 它是为「小消息、节点内、地址固定」专门设计的：消息上限约 8 MB（one-shot 每卡要读 $$(n-1)S$$，流量 $$O(nS)$$ 而 ring 是 $$O(S)$$，大消息带宽账立刻输给 NCCL）；只能节点内（依赖 IPC 映射对端显存）；buffer 地址必须预先 IPC 注册且固定（梯度桶每步地址、大小都不同）；没有与计算重叠的 stream 编排、没有容错。训练的梯度桶 25 MiB、跨节点、每步变化，全部踩在它的限制上。详见[第三章](#三看一看custom-all-reduce-的实现)、[第四章](#四后端选择链与-pynccl)。
