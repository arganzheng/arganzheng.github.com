---
layout: post
series: communication-and-interconnect
title: "通信与互联（08）：MoE 的通信——all-to-all、DeepEP 与 GPU 发起的通信"
subtitle: "Communication for MoE: All-to-All, DeepEP and GPU-Initiated Networking"
tags: [NCCL, RDMA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：源码升到 PyTorch 2.16.0、NCCL 2.32.3、vLLM 0.35.0、Megatron Core 0.21.0，DeepEP 仍是 v1.2.1。变了的结论有：Megatron 默认的 dispatcher 是 `alltoall`；vLLM 的 `all2all_backend` 默认 `auto`，在 Blackwell 上会选 FlashInfer 的 one-sided 后端；NCCL 有了基于设备端 API 的 EP 库 `nccl_ep`。

前七篇处理的通信有一个共同点：参与者之间交换的字节数在调用之前就是确定的。all_reduce 的每个 rank 拿同样大小的 buffer，all_gather 的每个 rank 贡献同样大小的一片，KV 传输的 block 列表由 scheduler 事先算好。[《集合通信原语与代价模型》的「集合通信原语：语义、组合与下界」一节](/collective-communication-primitives-and-cost-model.html#三集合通信原语语义组合与下界)给 all_to_all 留了一句话——"$$n(n-1)$$ 条不同的流，无法从绕环一圈里得到好处，跨节点时会同时压满所有链路，是 MoE 训练最难对付的通信模式"——然后就再没有回来。本篇回到这里。

MoE 把它变成了训练和推理里最重的一种通信。一层 MoE 的前向，每个 token 由 router 选出 top-k 个专家，专家分布在 EP 组的所有 rank 上，于是 token 要被**分发**（dispatch）到持有那些专家的 rank、算完再**收回**（combine）加权求和。两次通信都是 all_to_all 的形状，但和《集合通信原语与代价模型》定义的 all_to_all 有三个不同：

1. 每个 rank 发给每个对端的**字节数由路由结果决定**，每次都不一样。
2. 发给同一个对端的 token 要在对端按专家**重排**成连续的段。
3. 对小 batch 的 decode，每条流只有几 KB 到一百多 KB，而流的条数是 $$n(n-1)$$。

第一个不同让 NCCL 的 all_to_all 必须先做一次通信交换长度；第二个让通信和排列操作纠缠在一起；第三个把问题从带宽的账推到延迟的账，而 NCCL 的延迟账在这里付不起——它的 send/recv 经 proxy 线程提交 RDMA 请求，一个 CPU 线程替一张 GPU 上的几十个 SM 逐条 post，跨节点的每一步都要经过它。

DeepSeek 开源的 DeepEP 是对这三个不同的一份完整回答：一套面向 MoE 的 dispatch / combine kernel，节点内用 NVLink、节点间用 RDMA；高吞吐版本把路由、类型转换、重排和通信融成一个 kernel；低延迟版本用 NVSHMEM 的 IBGDA 让 GPU 的 warp 自己写网卡的工作队列和门铃，把 CPU proxy 从数据路径上彻底拿掉。它同时也是本系列最后一块拼图：[《RDMA 与 GPUDirect》的「GPUDirect 家族的其余成员」一节](/rdma-and-gpudirect.html#3-gpudirect-家族的其余成员)说"GPUDirect Async——GPU 自己触发网卡——本系列不展开"，[《NCCL 架构：拓扑探测、channel、算法与协议》的「proxy 线程：GPU 不能驱动网卡」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#5-proxy-线程gpu-不能驱动网卡)说"GPU kernel 不能提交 RDMA 请求，所以需要 proxy"。本篇展开前者，并解释后者为什么不再是一条铁律。

本篇的核心问题是：

> **一层 MoE 的 dispatch + combine，在 EP=64 跨 8 节点时，每个 token 要跨多少条链路、搬多少字节、走几步？[^q0] 为什么 NCCL 的 all_to_all 在 decode 时不够用，DeepEP 又是怎么把它做到几百微秒以内的？[^q1]**

本文的源码以 **NCCL 2.32.3**、**nccl-tests 2.22.0**、**PyTorch 2.16.0**、**vLLM v0.35.0**、**Megatron Core core_v0.21.0**、**DeepEP v1.2.1（2025-09-15 发布）** 为准。NVSHMEM 本地没有源码树，本文只按 DeepEP 源码对它的使用方式和 NVSHMEM 公开文档描述概念，不引用其内部实现；DeepEP v1.2.1 的 `third-party/README.md` 要求 NVSHMEM 3.3.9 及以上。硬件数字沿用前几篇：H100 SXM 的 NVLink 双向合计 900 GB/s（单向 450 GB/s，标称）、InfiniBand NDR 400 Gb/s（单向约 50 GB/s）、PCIe 5.0 x16 单向约 64 GB/s。文中所有时间数字都是**理论下界或典型量级**，唯一的例外是 DeepEP README 里的官方性能表——引用时会注明它是 DeepSeek 在 H800 + CX7 400 Gb/s 环境下的官方数字，不是本文的实测。DeepEP README 用的模型形状（hidden 7168、top-8、256 专家、4096 token/rank 的 prefill 与 128 token/rank 的 decode）是 DeepSeek-V3/R1 的，本文的算例沿用它，方便和官方表对照。

## 一、总览：一层 MoE 的通信形态

本篇先算账，再沿着「谁来发起通信」这条线，从 CPU proxy 发起走到 GPU 发起。第二章算出 dispatch / combine 的字节数与步数，得出 prefill 是带宽的账、decode 是延迟的账；第三章看现成的 NCCL 路径在两本账上各差在哪；第四、五章是 DeepEP 的两套 kernel，分别回答这两本账，第五章把发起者从 CPU 线程换成 GPU warp；第六章看同样的机制怎样进入 PyTorch 与 NCCL 这样的通用库；第七章回到框架，看 Megatron 与 vLLM 怎样在这些实现之间选；第八章讲怎么测、怎么排障。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先算两本账，再沿「谁来发起通信」从 NCCL 的 CPU proxy 走到 DeepEP 的 GPU warp，再到通用库、框架与排障
flowchart TB
    A["<b>算一算（第二章）</b><br/>• 每 token 的字节数、跨节点比例、步数<br/>• 核心问题：EP=64 跨 8 节点的数字<br/>• prefill 是带宽的账，decode 是延迟的账"]
    B["<b>NCCL 路径（第三章）</b><br/>• ncclAlltoAll 就是 n 对 send / recv，经 proxy 发起<br/>• 变长 split：counts 交换 + host 同步<br/>• decode 上多付的五项"]
    subgraph DEEP["DeepEP 的两套 kernel，各回答一本账（第四、五章）"]
        direction TB
        C["<b>DeepEP normal kernel（第四章）</b><br/>• 对称 buffer 与三步流程<br/>• 跨节点先 RDMA 到同号 GPU，再 NVLink 转发"]
        D["<b>DeepEP low-latency kernel（第五章）</b><br/>• 按最坏情况预留槽位，计数随数据走<br/>• IBGDA：warp 写 WQE、敲 doorbell"]
        C -->|"decode：再拿掉 host 同步与 CPU 发起"| D
    end
    E["<b>通用库里的 GPU 发起通信（第六章）</b><br/>• PyTorch all_to_all_vdev：split 在设备端<br/>• NCCL 设备端 API 与 GIN"]
    F["<b>框架里的封装（第七章）</b><br/>• Megatron 的三种 token dispatcher<br/>• vLLM 的 all2all 后端、EP 与 DP / TP、EPLB"]
    G["<b>测一测与比一比（第八章）</b><br/>• 专家热点怎样变成通信时间<br/>• 配置项、环境变量、检查清单"]
    A -->|"先看现成的 NCCL 能做到哪"| B
    B -->|"prefill：把网卡上的字节压下去"| C
    D -->|"同样的机制进入通用库"| E
    E -->|"框架在这些实现之间选"| F
    F -->|"跑起来以后怎么测、怎么查"| G
    classDef acct fill:#f5f5f5,stroke:#616161;
    classDef nccl fill:#e3f2fd,stroke:#1565c0;
    classDef deep fill:#fde2e2,stroke:#c0392b;
    classDef lib fill:#f3e5f5,stroke:#7b1fa2;
    classDef fw fill:#e8f5e9,stroke:#2e7d32;
    classDef diag fill:#fff3e0,stroke:#ef6c00;
    class A acct;
    class B nccl;
    class C,D deep;
    class E lib;
    class F fw;
    class G diag;
```

**说明**：

- **算一算**：两本账决定了后面为什么要两套 kernel，核心问题的数字也在这里算出（[第二章](#二算一算dispatch-与-combine-的账)）。
- **NCCL 路径**：通用的 all_to_all 能用，但 decode 上多付五项，这张表是后面每一个设计的出发点（[第三章](#三nccl-路径ncclalltoallsendrecv-与-all_to_all_single)）。
- **DeepEP normal kernel**：先解决 prefill 的带宽账，让一份跨节点的拷贝在网卡上只走一次（[第四章](#四deepepbuffer-与-normal-kernel)）。
- **DeepEP low-latency kernel**：再解决 decode 的延迟账，发起者从一个 CPU 线程变成几百个 warp（[第五章](#五deepep-的-low-latency-kernel-与-gpu-发起的通信)）。
- **通用库里的 GPU 发起通信**：PyTorch symmetric memory 和 NCCL 设备端 API 把同样的机制做成通用接口，不依赖 DeepEP（[第六章](#六gpu-发起的通信进入通用库all_to_all_vdev-与-nccl-gin)）。
- **框架里的封装**：Megatron 与 vLLM 用配置在 NCCL、DeepEP 和其他实现之间选，并处理 TP、DP 与 EP 叠加时的重复通信（[第七章](#七框架里的封装megatron-的-token-dispatcher-与-vllm-的-all2all-后端)）。
- **测一测与比一比**：专家热点、配置与环境变量、检查清单（[第八章](#八测一测与比一比排障与调优)）。

一个 token 的一份拷贝从本卡显存出发，到它的专家所在的那张卡上，再把结果带回来，中间要经过哪几段链路、每一段由谁发起，是各章分头回答的问题：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 350}}}%%
%% 图：一个 token 从 router 到专家再回来的通信路径：dispatch 按 topk_idx 分发，跨节点先 RDMA 到同号 GPU 再 NVLink 转发，combine 走转置的矩阵回来
flowchart TB
    R["<b>router：topk_idx #91;T, k#93;</b><br/>每个 token 选 k 个专家，通信矩阵每步都不同（第二章）"]
    L["<b>谁发多少：布局与计数</b><br/>• NCCL 路径：counts 交换 + D2H 同步，不能进 CUDA Graph（第三章）<br/>• DeepEP normal：get_dispatch_layout、notify_dispatch，CPU 等一个 pinned 计数器（第四章）<br/>• DeepEP low-latency：不交换，接收槽位按最坏情况预留（第五章）"]
    S["<b>本卡：写发送 buffer</b><br/>• FP8 转换、按目标 rank / 节点分段<br/>• normal kernel 占 20 个 SM 自旋收发（第四章）"]
    NVL["<b>同节点的目标卡：NVLink</b><br/>• 远程写对端的 channel 环形队列，推 tail<br/>• 均匀路由下期望 1/N 的拷贝直接走这里（第二章）"]
    NIC["<b>网卡：一次 RDMA WRITE</b><br/>• 发起者：CPU proxy 线程（NCCL）或 warp 自己写 WQE 敲 doorbell（IBGDA，第五章）<br/>• 单向约 50 GB/s，整条路径最窄的一段（第二章）"]
    FWD["<b>对端节点的同号 GPU</b><br/>• 数据落进对称 RDMA buffer<br/>• 按 token 里的 SourceMeta 经 NVLink 转发给本节点的目标卡——网卡上一个节点只走一份（第四章）"]
    E["<b>目标卡：recv_x</b><br/>• normal：按来源 rank 连续，框架再 permute 成按专家<br/>• low-latency：kernel 直接落成按本地专家分组（第五章）"]
    G["<b>本地专家 grouped GEMM</b><br/>各 rank 收到的 token 数不同，整层时间由最慢的那个 rank 决定（第八章）"]
    C["<b>combine：矩阵转置后走回来</b><br/>• 复用 dispatch 留下的 handle，不再算一次布局<br/>• BF16 回传，加权求和在转发点与最终接收端完成（第四章）"]
    R --> L --> S
    S -- "节点内" --> NVL --> E
    S -- "跨节点" --> NIC --> FWD --> E
    E --> G --> C
    classDef net fill:#fde2e2,stroke:#c0392b;
    classDef nvl fill:#e3f2e1,stroke:#2e7d32;
    class NIC,FWD net;
    class NVL,E nvl;
```

- **router**：通信矩阵由它决定，所以 all_to_all 的长度不在调用前确定，这是 MoE 通信区别于前七篇一切通信的地方（[第二章](#二算一算dispatch-与-combine-的账)）。
- **布局与计数**：三条路径的分水岭在这里——要不要先用一次通信把「会收到多少」问出来、要不要让 CPU 等 GPU 一次（[第三章](#4-为什么变长-split-要先交换-counts两步两次-α一次-host-同步)、[第四章](#2-三步get_dispatch_layout--notify_dispatch--dispatch)、[第五章](#1-为什么-decode-要另一套-kernel)）。
- **写发送 buffer**：FP8 转换、按目标分段与通信在 DeepEP 里是一个 kernel 的事，NCCL 路径要靠框架的 permute 单独做（[第四章](#5-sm-数fp8-与-dispatch-的返回布局)）。
- **NVLink 一跳**：队列在接收方的显存里，发送方远程写、接收方本地轮询（[第四章](#3-intranode-kernelchannel-队列与-head--tail)）。
- **网卡一跳**：整条路径上最窄的一段，也是「谁发起」这个问题唯一真正重要的地方——本篇后半全部在讲它（[第五章](#4-ibgda_devicecuhwarp-写-wqe更新-dbr敲-doorbell)）。
- **同号 GPU 转发**：normal kernel 把发往同一节点的多份拷贝在网卡上合成一份，代价是节点内多走一遍 NVLink（[第二章](#2-跨节点的比例与-rdma-拷贝数)、[第四章](#4-internode-kernelrdma-到同号-gpunvlink-转发)）。
- **recv_x 的布局**：「通信完还要不要再排一次序」是 normal 与 low-latency 的一个实际差别（[第五章](#2-dispatch--combine-的-send-与-recv-两阶段以及-hook)）。
- **专家 GEMM**：热点专家让某个 rank 收到几倍的 token，整层的 all_to_all 都等它（[第八章](#1-专家热点如何体现为通信时间)）。
- **combine**：通信矩阵是 dispatch 的转置，所以布局信息可以复用，但字节数因为 BF16 反而更多（[第二章](#1-每个-token-多少字节)）。

图里跑的是 DeepEP 的几块 buffer 与队列，最容易混的是「谁创建、活在哪一侧、活多久、谁能看见」：

| 对象 | 谁创建 | 活在哪 | 谁能看见 | 活多久 |
|---|---|---|---|---|
| NVLink buffer（`num_nvl_bytes`） | `Buffer::Buffer` 的一次 `cudaMalloc`（尾部另加 barrier 信号与两张指针表） | 本卡 HBM | 同节点的 8 张卡：`Buffer::sync` 里各自 `cudaIpcOpenMemHandle` 打开对端句柄后可直接 store | 到 `destroy()`：`cudaIpcCloseMemHandle` + `cudaFree` |
| IPC 指针表<br/>（`buffer_ptrs_gpu`、`barrier_signal_ptrs_gpu`） | `Buffer::sync` 用 `cudaMemcpy` 把 8 个指针写进 NVL buffer 的尾部 | 本卡 HBM | 只有本卡的 kernel（作为 kernel 入参） | 同 NVL buffer |
| RDMA buffer（`num_rdma_bytes`） | `Buffer::sync` → `internode::alloc` → `nvshmem_align`，从 NVSHMEM 对称堆分配 | 本卡 HBM，在每个 PE 的堆里偏移相同 | 所有 PE：normal 模式的 PE 集合是各节点的同号 GPU，low-latency 模式是全部 rank；对端用「本地指针 + PE 号」寻址 | 到 `destroy()`：`internode::free` + `finalize` |
| channel 环形队列与 head / tail<br/>（`nvl_channel_x`、`channel_head_idx`、`channel_tail_idx`） | dispatch kernel 自己在 NVL buffer 上按「channel × 对端 rank」切指针 | **接收方**的 NVL buffer（源码注释：stored on the receiver side） | 发送方远程写数据与 tail，接收方本地读 tail、写 head | 一次 kernel 调用；显存本身一直在，语义每次重新划分 |
| LL 的接收槽位与计数<br/>（`rdma_recv_x`、`rdma_recv_count`） | host 侧 `LowLatencyLayout` 在 RDMA buffer 上切分，奇偶各一份 | 接收方的对称堆 | 任何来源 rank 的 warp 直接写 `rdma_recv_x[本地专家][来源 rank][槽位]` | 只有两组 buffer，最多同时持有两次 LL 调用的结果 |
| pinned 计数器<br/>（`moe_recv_counter` 等三个） | 构造函数里 `cudaMallocHost(..., cudaHostAllocMapped)` + `cudaHostGetDevicePointer` | 主机内存，同时映射进 GPU 地址空间 | GPU kernel 写，host 自旋读——normal kernel「CPU 等 GPU」的载体 | 整个 `Buffer` 的生命期 |
| RC QP（IBGDA） | NVSHMEM 在 `internode::init` 时按 `NVSHMEM_IBGDA_NUM_RC_PER_PE` 建好 | 队列上下文在网卡上，WQ / DBR / doorbell 映射进 GPU 地址空间（设备端 `state->globalmem.rcs`） | 本卡任何一个 warp：`ibgda_get_rc(dst_pe, qp_id)` 取到就能写 | NVSHMEM 会话期间 |
| dispatch 返回的 `handle` | `Buffer.dispatch`（`rank_prefix_matrix`、`channel_prefix_matrix`、`recv_src_idx`、`is_token_in_rank`、`send_head`） | 本卡 HBM，由 Python 持引用 | 调用方框架 | 到 combine 与反向传播用完 |
| `comm_stream` | 构造函数 `at::cuda::getStreamFromPool(true)` | host 侧的 stream 句柄 | 框架通过 `get_comm_stream` 拿去做 event 依赖 | 整个 `Buffer` 的生命期 |

Table: DeepEP 的对象：谁创建、活在哪、谁能看见、活多久

### 1. 四步：路由、dispatch、专家、combine

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一层 MoE 的四步：router 算出 topk，dispatch 按 topk_idx 把 token 发到专家所在 rank，本地专家做 grouped GEMM，combine 把结果发回
flowchart TB
    subgraph rank["每个 EP rank 上的一层 MoE（EP = n，每 rank e = E/n 个专家）"]
        direction TB
        IN["hidden [T, H]"]
        R["router"]
        D["dispatch：all_to_all 的形状"]
        G["<b>对本地 e 个专家各做一次 grouped GEMM</b><br/>收到的 token 数各不相同"]
        C["combine：dispatch 的镜像"]
        OUT["output [T, H]"]
        IN --> R
        R -- "topk_idx [T, k]、topk_weights [T, k]" --> D
        IN -- "token" --> D
        D --> G --> C --> OUT
    end
```

- **dispatch**：rank r 把 token t 发给 expert(t, j) 所在的 rank，对端按 local expert 重排成段。每 token k 份拷贝，每份 H × dtype 字节；发给谁、发多少由 `topk_idx` 决定。
- **combine**：专家输出按 dispatch 的来源发回，同样的 k 份拷贝走回来，接收方按 `topk_weights` 加权求和。

四步里有两步是通信，而且是**成对**的：combine 的通信矩阵是 dispatch 的转置，谁发给了谁多少，收回来时就是谁发回给谁多少。所以 DeepEP 的 `dispatch` 返回一个 `handle`，`combine` 直接拿它复用布局信息，不用再算一次；反向传播时 dispatch 的梯度是一次 combine、combine 的梯度是一次 dispatch（Megatron `fused_a2a.py` 里 `FusedDispatch.backward` 调 `buffer.combine`，`FusedCombine.backward` 调 `buffer.dispatch`）。

通信矩阵由路由决定，这是 MoE 通信区别于前七篇一切通信的地方。同一个模型、同一个 batch 大小，两个 step 的 all_to_all 各 rank 收发的字节数可以差很多；某个专家热门时，持有它的 rank 收到的 token 比别人多几倍，all_to_all 的完成时间由这个最慢的 rank 决定。下面是某一步的通信矩阵：

| `C[i][j]` | rank0 收 | rank1 收 | rank2 收 | rank3 收 | 行和（发出） |
|---|---|---|---|---|---|
| rank0 发 | 120 | 90 | 40 | 262 | 512 |
| rank1 发 | 110 | 85 | 45 | 272 | 512 |
| rank2 发 | 115 | 95 | 35 | 267 | 512 |
| rank3 发 | 105 | 90 | 50 | 267 | 512 |
| 列和（收到） | 450 | 360 | 170 | **1068** | |

Table: dispatch 的通信矩阵：`C[i][j]` = rank i 发给 rank j 的 token 拷贝数（EP=4 示意，T=64、k=8，每 rank 发出 512 份；rank3 持有一个热门专家）

列和平均 512，rank3 收 1068 份，是平均的 2.1 倍：它的接收、GEMM、combine 都最慢，其余 3 个 rank 等它。combine 的通信矩阵 = Cᵀ：rank3 要发回 1068 份，rank2 只发回 170 份。矩阵每个 step 都随 `topk_idx` 变化，所以 dispatch 前必须先知道各列的和。

### 2. 两本账在 MoE 上的落点

用[《集合通信原语与代价模型》的「α-β 模型」一节](/collective-communication-primitives-and-cost-model.html#二α-β-模型)的记号。一层 MoE 的 dispatch，每个 rank 发出 $$T \times k$$ 份 token 拷贝，每份 $$H \times b$$ 字节（$$b$$ 是 dtype 字节数，FP8 dispatch 时再加每 128 个元素一个 fp32 的 scale）。均匀路由下 $$1 - 1/n$$ 的拷贝发往别的 rank、$$1 - 1/N$$ 的拷贝发往别的节点（$$N$$ 是节点数）。

**prefill / 训练**：$$T = 4096$$、$$k = 8$$、$$H = 7168$$，FP8 dispatch 每 rank 发出约 242 MB，BF16 combine 约 470 MB。这是**带宽的账**：算的是每张网卡要承担多少字节、NVLink 要承担多少字节、两者哪个先成为瓶颈。DeepEP 的 normal kernel 就是为这本账设计的，它的一个关键动作是让一份跨节点的 token 拷贝在网卡上只走一次，到了对端节点再由 NVLink 分发给同一节点的多个目标 GPU。

**decode**：$$T = 128$$，同样的 $$k$$ 和 $$H$$，每 rank 发出约 7.6 MB，一共 1024 份、每份 7.4 KB，发往 64 个目标。这是**延迟的账**，但和[《推理侧的通信：custom all-reduce 与 KV 传输》的「算一算：decode 阶段 TP all_reduce 的账」一节](/inference-communication-custom-all-reduce-and-kv-transfer.html#二算一算decode-阶段-tp-all_reduce-的账)的延迟账不同：那里是一次 128 KB 的消息、时间全部是同步开销；这里如果不打包、一份 token 直接写一次，就是上千条小消息，时间取决于**每条消息的发起开销乘以条数**——谁来发起、能有多少个发起者并行、每次发起要跨几次 PCIe。DeepEP 的 low-latency kernel 让每个 warp 直接向网卡提交请求，发起者从一个 CPU 线程变成几百个 warp，这就是它的答案。

同一层 MoE，prefill 和 decode 两本账的答案指向两套完全不同的 kernel，这也是 DeepEP 分成 normal 和 low-latency 两组的原因；vLLM 的 `deepep_high_throughput` 与 `deepep_low_latency` 两个后端、Megatron 的 `flex` dispatcher 都是它们的封装（第七章）。

### 3. 本文的章节安排

| 章 | 主题 |
|---|---|
| 二 | 算一算：dispatch 与 combine 的字节数、跨节点比例、步数<br/>核心问题在 EP=64 上的数字<br/>prefill 与 decode 两种形态<br/>EP 与 TP / DP 叠加时通信怎样相加 |
| 三 | NCCL 路径：ncclAlltoAll 是什么、p2p 的调度与 proxy、PyTorch 的 `all_to_all_single` 与 `input_split_sizes`、为什么变长 split 要先交换 counts、为什么 decode 时不够用 |
| 四 | DeepEP 的 Buffer 与 normal kernel：对称显存布局、三步流程、intranode 的 channel 队列、internode 的 RDMA 到同号 GPU 再 NVLink 转发、SM 数与 FP8 dispatch |
| 五 | DeepEP 的 low-latency kernel 与 GPU 发起的通信：worst-case buffer、send / recv 两阶段与 hook、NVSHMEM 的对称堆、IBGDA 让 warp 写 WQE 与 doorbell、与 GPUDirect RDMA 和 NCCL NET 传输的对照 |
| 六 | GPU 发起的通信进入通用库：PyTorch 的 `all_to_all_vdev` 与 `all_to_all_vdev_2d`、NCCL 的设备端 API 与 GIN、三条路的对照 |
| 七 | 框架里的封装：Megatron 的三种 token dispatcher（AllGather、AllToAll、Flex）；vLLM 的 all2all 后端、各 manager 的 dispatch / combine、EP 与 DP / TP 的组合、与《推理侧的通信》里 custom all-reduce 的分工、EPLB |
| 八 | 测一测与比一比：专家热点如何体现为通信时间、DeepEP 的 SM 数与 Config、NVSHMEM 环境变量、检查清单 |
| 九 | 本文小结：要点、源码位置、comm-probe 的 `moe_a2a_model.py` 与 `a2a_bench.py` |
| 十 | 自测：5 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、算一算：dispatch 与 combine 的账

### 1. 每个 token 多少字节

一个 token 被 dispatch 时产生 $$k$$ 份拷贝，每份的字节数取决于 dtype：

| 每份拷贝 | 字节数计算 | 字节数 |
|---|---|---|
| BF16 | H × 2 | 14,336 B |
| FP8 + per-128 scale | H × 1 + (H / 128) × 4 | 7,168 + 224 = 7,392 B |
| DeepEP LL 的消息 | 再加 16 B 的 int4 头（源 token 下标） | 7,408 B（FP8）/ 14,352 B（BF16） |
| combine（BF16） | H × 2 | 14,336 B |

Table: 一份 dispatch 拷贝的字节数随 dtype 的变化（H = 7168）

FP8 dispatch 的 scale 布局来自 DeepEP：`Buffer.dispatch` 的文档要求 FP8 输入是一个二元组，第二项形状 `[num_tokens, hidden // 128]`、dtype `torch.float`；low-latency kernel 在 kernel 内部做转换，`internode_ll.cu` 的 `dispatch` 模板参数 `kUseFP8` 为真时每个 warp 对 128 个通道求 amax、算 scale、转 FP8，消息大小 `num_bytes_per_msg = sizeof(int4) + kHidden + num_scales * sizeof(float)`。combine 一律 BF16（low-latency 有一个可选的 10 bit LogFMT 压缩，`use_logfmt`），因为加权求和要在接收端做，精度不能再降。

一个 token 一层的通信量：dispatch $$k \times 7{,}392 = 59$$ KB（FP8）或 $$115$$ KB（BF16），combine $$115$$ KB。$$k = 8$$ 的 MoE 每层每 token 搬 170～230 KB，比一个 dense 层的 TP all_reduce（每 token $$2 \times \frac{2(n-1)}{n} \times H \times 2 \approx 50$$ KB）多 3～5 倍——这是 MoE 通信"重"的第一层含义。

### 2. 跨节点的比例与 RDMA 拷贝数

$$n$$ 个 rank 分在 $$N$$ 个节点上，每节点 $$p = n/N$$ 张卡。均匀路由下，一份拷贝的目标落在本节点的概率是 $$1/N$$，所以跨节点的比例是 $$1 - 1/N$$。$$N = 8$$ 时 7/8 的拷贝要过网卡。

但"过网卡的拷贝数"取决于实现。**平坦的 all_to_all**（NCCL 的 send/recv、DeepEP 的 low-latency kernel）把每份拷贝直接发到目标 rank，一个 token 的 $$k$$ 份里期望 $$k(1 - 1/N)$$ 份走 RDMA。**按节点去重**（DeepEP 的 normal kernel）把发往同一节点的多份拷贝在网卡上合成一份，先 RDMA 到对端节点里**与自己同号的 GPU**，再由它经 NVLink 转发给该节点内的各目标 GPU；一个 token 走 RDMA 的份数是它的目标节点数（去掉本节点）。「一个 token 覆盖几个节点」的期望在最小的例子上可以手算。取 $$N = 2$$ 个节点、$$k = 2$$ 个目标，每份拷贝落在两个节点上的概率各 1/2，四种等概率的情形是 (A, A)、(A, B)、(B, A)、(B, B)，覆盖的不同节点数分别是 1、2、2、1，期望 $$(1 + 2 + 2 + 1) / 4 = 1.5$$ 个节点。要过网卡的只是其中的**远端**节点：对 A 上的那个 rank 来说，四种情形里有三种至少有一份落在 B（只有 (A, A) 没有），所以期望的远端节点数是 $$3/4 = 0.75$$ 份。一般地，$$k$$ 个目标均匀落在 $$N$$ 个节点上时，期望的不同节点数是 $$N\left(1 - (1 - 1/N)^k\right)$$（代入 $$N = k = 2$$ 得 $$2 \times (1 - 0.5^2) = 1.5$$，与手算一致），乘上 $$1 - 1/N$$ 就是期望的远端节点数（$$1.5 \times 0.5 = 0.75$$，也对得上）：

| 方式 | 走 RDMA 的份数 / token | 每 rank 网卡字节（T = 4096，FP8 dispatch） |
|---|---|---|
| 平坦 all_to_all | 8 × 7/8 = 7.00 | 4096 × 7.00 × 7,392 B = 212 MB |
| 按节点去重 | 8 × (1 − (7/8)⁸) × 7/8 ≈ 4.59 | 139 MB |
| 去重 + group-limited routing（每 token 最多 4 个节点） | 4 × (1 − (3/4)⁸) × 7/8 ≈ 3.15 | 95 MB |

Table: N = 8 节点、k = 8 下走 RDMA 的份数与网卡字节

第三行是 DeepSeek-V3 的设计点：路由先选 4 个节点、再在这 4 个节点里选 8 个专家，DeepEP README 说它的 normal kernel"针对非对称域的带宽转发优化，如从 NVLink 域转发到 RDMA 域"，指的就是这件事。网卡是整条路径上最窄的一段（50 GB/s 对 NVLink 的几百 GB/s），把网卡上的字节从 7 份压到 3 份，是 MoE 通信设计里最大的一笔带宽账。代价是 NVLink 上多走一遍：跨节点到达的每份数据都要再经 NVLink 转发一次，所以 NVLink 承担的字节数接近全部拷贝，而不是只有 $$1/N$$。

### 3. all_to_all 在 α-β 模型里

《集合通信原语与代价模型》的通式 $$T = \text{步数} \times \alpha + \text{每 rank 字节数} / \beta$$ 对 all_to_all 要改两处。

**步数**。all_to_all 的直接算法只有一轮：每个 rank 同时向 $$n - 1$$ 个对端各发一条消息，没有 ring 那种 $$n - 1$$ 步的串行依赖。所以延迟项不随 $$n$$ 线性增长——这是它比 ring 好的地方。但"一轮"里有 $$n - 1$$ 条消息要**发起**，每条发起有自己的固定开销；发起者是一个 CPU proxy 线程时这 $$n - 1$$ 次串行，是 GPU 上的几百个 warp 时并行。这就是把 $$\alpha$$ 拆成"每轮的 α"和"每条消息的发起开销 × 条数"两项的原因，第五章会用 DeepEP 的官方数字反推它。

**字节数与 β**。ring 的每个 rank 只有一条出向链路在用；all_to_all 的每个 rank 同时在向本节点的 $$p - 1$$ 张卡走 NVLink、向其他 $$N - 1$$ 个节点走网卡。两条路并行，时间取两者中长的那个：

$$
T_{\text{a2a}} \approx \alpha_{\text{step}} + \max\!\left(\frac{B_{\text{NIC}}}{\beta_{\text{NIC}}},\ \frac{B_{\text{NVL}}}{\beta_{\text{NVL}}}\right)
$$

其中 $$B_{\text{NIC}}$$ 按上一小节的 RDMA 拷贝数算，$$B_{\text{NVL}}$$ 取全部拷贝（平坦算法的本节点部分只有 $$1/N$$，但 DeepEP 的转发让几乎所有字节都过一遍 NVLink；作为上界统一按全部拷贝算）。$$\beta_{\text{NVL}}$$ 用"一张 GPU 做 all_to_all 时实际能用到的出向带宽"，DeepEP README 给的 H800 环境是"约 160 GB/s NVLink 最大带宽"、intranode 实测 153 GB/s；本文模型默认取 150 GB/s（H100 的 NVLink 更宽，这个默认值偏保守）。

**变长 split 多出的一次通信**。每个 rank 要事先知道会从每个对端收到多少 token 才能分配接收 buffer、告诉 NCCL `output_split_sizes`。这需要在数据 all_to_all 之前先做一次 counts 的交换（一次很小的 all_to_all 或 all_gather），再把结果从 GPU 拷到 CPU、同步 stream。这一步的代价不是字节而是**两次 α 加一次 host 同步**，并且这次同步让 CUDA Graph 捕获失效——第三章展开。

### 4. 核心问题的数字：EP=64 跨 8 节点

取 DeepEP README 的形状：$$H = 7168$$、$$k = 8$$、256 个专家、EP=64（8 节点 × 8 卡，每 rank 4 个专家），网卡 NDR 单向 50 GB/s，NVLink 按 150 GB/s，α 跨节点一步 20 µs——这是模型的输入假设，不是实测：量级参照 NCCL 调优表给网络 Simple 档的每步 14 µs 取整，而 DeepEP 走 IBGDA 由 GPU 自己发 WQE、不经 proxy，所以只能当量级参照。

**每个 token 跨多少条链路**：8 份拷贝，均匀路由下期望 7 份出节点、1 份留在节点内。出节点的一份走 GPU → PCIe → NIC → IB 交换机 → 对端 NIC → PCIe → 对端 GPU；平坦算法到此为止，DeepEP normal kernel 到达的是对端节点的同号 GPU，再加一跳 NVLink 到真正的目标。按节点去重后，一个 token 期望只有约 4.6 份（不限制节点）或 3.2 份（限 4 节点）走网卡。combine 原路返回，链路数翻倍。

**搬多少字节**：每 token dispatch 59 KB（FP8）、combine 115 KB（BF16）；每 rank 每层 prefill 4096 token 时 dispatch 出向 242 MB、combine 470 MB。

**走几步**：dispatch 一轮、combine 一轮，这是任何实现都要付的。三条路径在这之外各有自己的步数：

1. NCCL 路径：每个方向再加一次 counts 交换和一次 host 同步。
2. DeepEP normal kernel：每个方向是 `get_dispatch_layout`、`notify_dispatch`（交换 counts，CPU 等一个 pinned 计数器）、`dispatch` 三个 kernel，combine 复用 handle 少一步。
3. DeepEP low-latency kernel：每个方向只有一个 kernel 的 send 阶段和一个 recv 阶段，没有 counts 交换。

**时间**（`moe_a2a_model.py` 的输出，第九章给完整表）：

| 形态 | 实现 | 网卡字节 | 网卡时间 | NVLink 时间 | dispatch | combine | 一层 |
|---|---|---|---|---|---|---|---|
| prefill | 平坦 all_to_all | 212 MB | 4.24 ms | 1.61 ms | 4.26 ms | 8.24 ms | 12.5 ms |
| ^^ | 按节点去重（DeepEP normal） | 139 MB | 2.78 ms | 1.61 ms | 2.80 ms | 5.42 ms | 8.2 ms |
| ^^ | 去重 + 4 节点 group routing | 95 MB | 1.91 ms | 1.61 ms | 1.93 ms | 3.72 ms | 5.6 ms |
| decode | 理论 | 6.6 MB | 132 µs | 50 µs | 152 µs | 277 µs | 429 µs |
| ^^ | DeepEP README（H800，官方） | — | — | — | 173 µs | 314 µs | 487 µs |

Table: EP=64 跨 8 节点的 prefill 与 decode 时间账（prefill 4096 token/rank，decode 128 token/rank、low-latency 平坦无去重；FP8 dispatch / BF16 combine）

**说明**：

1、prefill 的 MoE 通信是**网卡带宽的账**：EP=64 时网卡时间是 NVLink 的 1.7～2.6 倍，60 层这样的 MoE 层一个 micro-batch 要花 0.3～0.75 s 在通信上，能否与计算重叠决定了训练效率——DeepEP README 的双 micro-batch 重叠图和 `async_finish` / `previous_event` 接口是为这个存在的。

2、decode 在 EP=64、128 token 时**并不是纯延迟主导**：6.6 MB 过 50 GB/s 的网卡本身就要 132 µs，README 的 173 µs 里 3/4 是字节；把 β 的账算清楚之后剩下的 40 µs 左右才是 α。

3、low-latency kernel 把 decode 的一次 dispatch 写成 1024 条 7.4 KB 的消息：不打包、不交换 counts、不等 host，每份 token 直接写到对端。代价是条数多，173 µs 内发完意味着每 µs 发起约 6 条，CPU proxy 线程给不了这个速率（一次 `ibv_post_send` 加上 GPU–CPU 之间的 flag 往返在微秒量级，典型量级非实测），所以这种写法要配上 GPU 自己发起。NCCL 走的是另一条路：先打包，再按对端合并发送，条数少得多（第三章第 2 节）。

### 5. prefill 与 decode 两种形态

把上面的数字放回[《集合通信原语与代价模型》的「把消息大小的谱放到曲线上」一节](/collective-communication-primitives-and-cost-model.html#九把消息大小的谱放到曲线上)的曲线上：

| 形态 | 每 rank 出向字节 | 消息条数 / 大小 | 主导项 | DeepEP 的 kernel |
|---|---|---|---|---|
| prefill / 训练 | 几百 MB | per-rank 大块，几 MB 一条 | 网卡 β；NVLink 转发<br/>SM 数决定能否跑满链路 | normal（`intranode.cu` / `internode.cu`） |
| decode | 几 MB | T × k 条，每条几 KB | 每条消息的发起开销 × 条数 + 网卡 β（EP 大时） | low-latency（`internode_ll.cu`） |

Table: prefill 与 decode 两种形态的对照

两种形态对"重叠"的要求也不同。prefill 的通信长达毫秒，要和专家 GEMM 重叠，DeepEP normal kernel 在自己的 comm stream 上跑、占 `num_sms` 个 SM（默认 20），其余 SM 留给计算；decode 的通信只有几百微秒，但一步 decode 总共也只有几十毫秒：487 µs 一层，58 层 MoE 就是约 28 ms。README 的做法是双 micro-batch：一个 batch 的 attention 和另一个 batch 的 dispatch 重叠，靠 `return_recv_hook` 让 RDMA 在后台进行、期间不占任何 SM——第五章讲它怎么做到的。

### 6. EP 与 TP / DP 叠加时通信怎样相加

[《集合通信原语与代价模型》的「训练：五种并行的通信模式」一节](/collective-communication-primitives-and-cost-model.html#1-训练五种并行的通信模式)列过训练五种并行各自的通信，这里只说 EP 与其他并行组合时**多出来**的部分。

- **EP + TP（专家也切 TP）**：Megatron 的 `MoEAlltoAllTokenDispatcher` 先在 EP 组做 all_to_all，再在 TP 组做一次 all_gather（`dispatch_postprocess` 里 `gather_from_sequence_parallel_region(..., group=self.tp_group)`），combine 时先 reduce_scatter（TP）再 all_to_all（EP）。每层多两次 TP 集合通信，消息是 all_to_all 之后的全部本地 token。`MoEFlexTokenDispatcher` 的做法不同：把 TP × EP 当成一个平坦的组，`router_topk = tp_size × topk`、`num_experts = tp_size × num_experts`，让 DeepEP 一次 dispatch 把 token 同时送到所有 TP 副本——通信量与前者相同，但少了一次集合通信的 α。
- **EP + DP（推理常见：attention 用 DP，MoE 用 EP）**：vLLM 的 EP 组就是 DP × TP 组平坦化的结果（第七章）。attention 部分各 DP rank 独立，到了 MoE 层所有 DP rank 的 token 一起做 dispatch；DP rank 之间的 batch 大小不同，dispatch 的 counts 交换必须覆盖 DP 维度。
- **共享专家**：dense 的 shared expert 不需要通信，可以与 dispatch all_to_all 重叠；Megatron `token_dispatch` 里刻意把 `shared_experts.linear_fc1_forward_and_act` 放在 token 的 all_to_all 之后、probs 的 all_to_all 之前，让 GEMM 在通信进行时被启动——这是[《PyTorch 的通信栈》的「async_op=True 与计算通信重叠」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#六async_optrue-与计算通信重叠)讲的 stream 级重叠的一个具体用法。

其余（PP 的 send/recv、DP 的梯度 all_reduce）与 dense 模型相同，不重复。

## 三、NCCL 路径：ncclAlltoAll、send/recv 与 all_to_all_single

### 1. ncclAlltoAll 是什么

NCCL 从 2.28 起在 `src/nccl.h.in` 里提供 `ncclAlltoAll(sendbuff, recvbuff, count, datatype, comm, stream)`：每个 rank 向每个对端发 `count` 个元素、从每个对端收 `count` 个元素，发给 rank j 的数据取自 `sendbuff + j*count`，从 rank i 收到的放在 `recvbuff + i*count`。注意它**只有等长版本**，没有 `ncclAlltoAllv`——2.32.3 的公共头文件里仍然没有变长 all_to_all 的 API，只多了一个能带单次调用配置的 `ncclAlltoAllConfig`。

它也不是一个独立的 collective kernel。`src/collectives.cc` 的 `ncclAlltoAll` 构造一个 `ncclFuncAlltoAll` 的 `ncclInfo` 交给 `ncclEnqueueCheck`，然后 `src/enqueue/enqueue.cc` 的 `taskAppend` 把它展开：

```cpp title="enqueue.cc：taskAppend 把 ncclAlltoAll 展开为 send/recv"
// src/enqueue/enqueue.cc，taskAppend，有删节
if (info->coll == ncclFuncAlltoAll) {
  // allowUB：收发两块 buffer 都注册过（或在捕获 CUDA Graph）时，可以不经中转 buffer
  allowUB = captured || (sendLocalValid && recvLocalValid);
  for (int r = 0; r < comm->nRanks; r++) {
    NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncSend, collAPI,
                            (void*)((char*)info->sendbuff + r * info->count * ncclTypeSize(info->datatype)),
                            info->count, info->datatype, r, allowUB));
    NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncRecv, collAPI,
                            (void*)((char*)info->recvbuff + r * info->count * ncclTypeSize(info->datatype)),
                            info->count, info->datatype, r, allowUB));
  }
}
```

也就是 $$n$$ 对 send/recv 任务——与用户自己写 `ncclGroupStart(); for r: ncclSend(...); ncclRecv(...); ncclGroupEnd();` 完全等价。同一个函数里只有一条例外路径：`comm->symmetricSupport && comm->nNodes == 1`、两个 buffer 都是用 `NCCL_WIN_COLL_SYMMETRIC` 注册的对称窗口、且 `config.CTAPolicy == NCCL_CTA_POLICY_ZERO` 时走 `ceCollTaskAppend`——`src/ce_coll.cc` 用 copy engine（`cudaMemcpyAsync` 一类的 DMA，不占 SM）做单节点内的 AllGather / AlltoAll / Scatter / Gather（`ncclCeImplemented` 列出这四种，且要求 CUDA 12.5+）。这条路径与 MoE 的跨节点场景无关，但它说明 NCCL 也意识到 all_to_all 不需要归约、可以不占 SM。

FP8 是 NCCL 支持的 dtype；`taskAppend` 对 `ncclFloat8e4m3` / `ncclFloat8e5m2` 的检查只对需要归约的 collective 要求 sm90（"FP8 reduction support begins with sm90 capable devices"），AlltoAll、AllGather、Broadcast、Scatter、Gather 不受限。所以 NCCL 可以搬 FP8 的 token，但类型转换和 scale 计算要另外的 kernel 做。

### 2. p2p 的调度与 proxy

$$n$$ 对 send/recv 进了 planner 之后由 `scheduleP2pTasksToPlan`（`src/enqueue/enqueue.cc`）安排。它按 `comm->p2pSchedule[round]` 的顺序逐轮取出 (sendRank, recvRank) 对，`ncclP2pSchedule`（`src/init.cc`）用一个二次剩余序列（源码注释给的 16 rank 例子：0, 1, 3, 6, 10, 15, 5, 12, …）生成每轮的对端偏移，让所有 rank 在同一轮不会同时打向同一个目标；多节点时先按节点分组（`p2pSchedGroupSize`），再在组内轮转，与 PXN 的聚合因子配合。每轮的任务被切到 `p2pnChannelsPerPeer` 个 p2p channel 上，所有轮合成**一次 kernel 启动**（`ncclDevFuncId_P2p()` 对应的 kernel），设备侧由 `src/device/sendrecv.h` 执行。

节点内的对端走 P2P transport，kernel 直接读写对端显存（[《NCCL 架构》的「transport 与 channel」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#六transport-与-channel)）。跨节点的对端走 NET transport：kernel 把数据写到 channel buffer、推 `tail`，proxy 线程的 `sendProxyProgress` 看到之后按 `NCCL_P2P_NET_CHUNKSIZE`（`src/init.cc` 默认 128 KB）切块调 `isend`，网卡完成后再由对端 proxy 推 `tail` 让接收 kernel 去读。[《NCCL 架构》的「执行期：enqueue、kernel 与 proxy」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#九执行期enqueuekernel-与-proxy)讲过这条链：**每一条跨节点消息的每一个 chunk 都要经过 CPU 线程一次**，而一个 rank 只有一个 progress 线程（`ncclProxyProgress`），它对所有活跃的 channel 与对端串行轮询（`progressOps`）。对 prefill 的几 MB 一条的消息这不是问题——chunk 大、条数少、带宽主导；对 decode，NCCL 不会真的发 1024 条：框架先把同一对端的 token 打包成一段，EP=64 时每个对端约 118 KB，`addP2pToPlan` 再把它切成 32 KB 左右的块，56 个远端对端合计约 4 × 56 = 224 次网络发送（按源码的默认参数推算，均匀路由、不走 PXN，非实测）。每一次都要走一遍 GPU 写 tail → proxy 发现 → `ibv_post_send` → 完成 → 对端 proxy 推 tail → 对端 kernel 发现，由一个线程串行做；一次按 1 µs 算就是约 0.2 ms，和 DeepEP 整个 dispatch 的 173 µs 已经是同一量级。`NCCL_P2P_LL_THRESHOLD`（`src/enqueue/enqueue.cc` 默认 16 KB）以下的 p2p 会用 LL 协议减少每步的同步，但发起者仍是 proxy。

### 3. PyTorch 的 all_to_all_single 与 input_split_sizes

`torch.distributed.all_to_all_single(output, input, output_split_sizes=None, input_split_sizes=None, group=None, async_op=False)`（`torch/distributed/distributed_c10d.py`）的语义：`input` 沿第 0 维切成 `world_size` 段，第 j 段发给 rank j；`output` 的第 i 段来自 rank i。两个 split 参数为 `None` 时等分；否则 `input_split_sizes[j]` 是发给 rank j 的行数、`output_split_sizes[i]` 是从 rank i 收的行数，两者必须与对端的 `input_split_sizes` 互为转置，否则 hang 或数据错位——这是[《nccl-tests、调优与排障》的「hang 的分类与定位工具」一节](/nccl-tests-tuning-and-debugging-hangs.html#六hang-的分类与定位工具)里"参数不一致"一类 hang 在 MoE 里最常见的形态。

c10d 侧 `ProcessGroupNCCL::alltoall_base`（`torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCLBackend.cpp`）分两条路：

```mermaid
%% 图：ProcessGroupNCCL::alltoall_base 按 split 是否为空分两条路，最后都落到 ncclAlltoAll 或 n 对 ncclSend / ncclRecv
flowchart TB
    A["ProcessGroupNCCL::alltoall_base"]
    E["<b>allToAllSingleImpl</b><br/>nccl2/ProcessGroupNCCL.cpp"]
    E1["ncclAlltoAll（一次调用）"]
    E2["ncclGroupStart + n × (ncclSend, ncclRecv) + ncclGroupEnd"]
    L["<b>normalizeSplitSizes</b><br/>检查 split，为空的一侧补成等分"]
    U["<b>all_to_all_v_single</b><br/>算出每个对端的元素数与偏移"]
    U1["ncclGroupStart + n × (ncclSend(sptr+senddispls#91;i#93;), ncclRecv(rptr+recvdispls#91;i#93;)) + ncclGroupEnd"]
    A -- "两个 split 都为空（等长）" --> E
    E -- "NCCL ≥ 2.28" --> E1
    E -- "更早版本" --> E2
    A -- "split 非空（变长）" --> L --> U --> U1
```

两条路在 NCCL 内部殊途同归：都变成 $$n$$ 对 p2p 任务。差别只在 host 侧——等长版本 PyTorch 传一次 `ncclAlltoAll`，变长版本 PyTorch 自己循环 $$2n$$ 次 `ncclSend` / `ncclRecv`。变长分支对 0 长度的对端也照常发一次 send/recv，各 rank 的调用因此总能配对。两条路都返回一个 `WorkNCCL`（profiler 里的事件名是 `nccl:all_to_all`），进入[《PyTorch 的通信栈》的「ProcessGroupNCCL 的对象模型」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#三processgroupnccl-的对象模型)讲的 stream / event / watchdog 机制，也被《nccl-tests、调优与排障》的 Flight Recorder 记录为一次 collective。

### 4. 为什么变长 split 要先交换 counts：两步、两次 α、一次 host 同步

`output_split_sizes` 是一个 Python 列表——**必须在 CPU 上**。而"会从每个对端收到多少 token"只有对端知道（它的 router 决定的），并且结果在 GPU 上。所以任何用 `all_to_all_single` 做 MoE dispatch 的框架都要走这四步：

| 步 | 做什么 | 怎么做 |
|---|---|---|
| 1 | 本地算 `input_splits[j]` = 发给 rank j 的 token 数 | GPU 上一个 sum（`routing_map` 按专家求和再按 rank 归并） |
| 2 | 交换 counts | 一次很小的集合通信（all_to_all 或 all_gather，几十到几千字节） |
| 3 | D2H + 同步：把 `output_splits` 拷到 CPU、等待完成 | `cudaMemcpyAsync` + `cudaStreamSynchronize`（或 `.tolist()`） |
| 4 | 分配接收 buffer（`sum(output_splits)` 行），发数据 all_to_all | — |

Table: 变长 all_to_all_single 做 dispatch 的四步

第 2 步是一次额外的 α（跨节点十几到几十微秒，典型量级）；第 3 步是一次 host 同步，它让 CPU 停下来等 GPU，之后所有 kernel 的发射都要重新排队，对 decode 这种每层几百微秒的场景，一次几十微秒的同步不可忽略，更重要的是 **CUDA Graph 无法捕获它**——[《推理侧的通信》的「CUDA Graph 与通信」一节](/inference-communication-custom-all-reduce-and-kv-transfer.html#五cuda-graph-与通信)讲过 decode 几乎全部在 graph 回放里，一个不能捕获的 all_to_all 意味着整层 MoE 都要退出 graph。Megatron 的 `MoEAlltoAllTokenDispatcher` 把这件事做得很显式：`preprocess` 用 `gather_from_sequence_parallel_region(num_local_tokens_per_expert, group=self.tp_ep_group)` 交换每个专家的 token 数（这里选的是 all_gather，因为后面 `dispatch_postprocess` 排序也要用到全局分布），`cuda_sync_point` 记录同步必须发生在哪一步（`before_permutation_1` / `before_ep_alltoall` / `before_permutation_2` / `before_finish` / `no_sync`），`_maybe_dtoh_and_synchronize` 在那一步把 `input_splits` / `output_splits` 等拷到 CPU；类注释直接说明了这些 DtoH 在专门的 `cuda_dtoh_stream` 上做以便与主 stream 重叠。

对 combine 没有这个问题：combine 的 splits 就是 dispatch 的 splits 反过来，不用再交换。所以 NCCL 路径一层 MoE 的通信是 **3 次集合通信（counts、dispatch、combine）加 1 次 host 同步**，本文模型里记为 `nccl+cnt` 一列。

### 5. 为什么 decode 时不够用

综合前面几小节，NCCL 的 all_to_all 在 decode 上付的额外代价有五项，每一项都对应 DeepEP 的一个设计决定：

| NCCL 路径在 decode 上多付的 | DeepEP low-latency 的做法 |
|---|---|
| counts 交换 + host 同步；不能进 CUDA Graph | 接收 buffer 按 worst case（`num_max_dispatch_tokens_per_rank × num_ranks` 每专家）预分配，计数随数据一起用原子加送到对端，无 host 同步，可捕获 |
| 每条跨节点消息经 proxy 线程发起；一个 CPU 线程对所有对端串行 | 每个 warp 自己写 WQE、敲门铃（IBGDA）；发起者数量随 SM 数增长 |
| 数据经 channel buffer 中转（Simple 协议的 slot、LL 的 8+8） | 写进对端的对称 buffer，接收端直接从那里读出成 `[expert, token, hidden]` 布局 |
| permute → 发送 buffer → 接收 buffer → 按专家排序，多次拷贝 | FP8 转换、按专家分槽、发送在一个 kernel 里完成；combine 时加权求和在接收端完成 |
| kernel 全程占 SM 自旋等 head / tail | send 阶段结束 kernel 就退出<br/>RDMA 在后台进行<br/>recv 阶段由 hook 另起 kernel |

Table: NCCL 路径在 decode 上多付的与 DeepEP 的做法

第一、二项是延迟账上的，后三项是"少搬几次、少占 SM"。DeepEP 用两套 kernel 分别回答：第四章的 normal kernel 先解决 prefill 的带宽账，第五章的 low-latency kernel 再把这五项逐一拿掉。

## 四、DeepEP：Buffer 与 normal kernel

DeepEP v1.2.1 的源码分三层：Python 的 `deep_ep/buffer.py`（`Buffer` 类，接口与配置表）、C++ 的 `csrc/deep_ep.cpp`（`Buffer` 的 host 侧：分配、同步、启动 kernel、等待计数器）、CUDA 的 `csrc/kernels/`（`intranode.cu`、`internode.cu`、`internode_ll.cu`、`layout.cu`、`runtime.cu`，以及 `ibgda_device.cuh`）。`csrc/config.hpp` 放 `Config` 与 `LowLatencyLayout`，`csrc/kernels/configs.cuh` 放常量：`NUM_MAX_NVL_PEERS 8`、`NUM_MAX_RDMA_PEERS 20`（normal kernel 最多 8 × 20 = 160 个 rank）、`NUM_MAX_LOCAL_EXPERTS 1024`、`NUM_BUFFER_ALIGNMENT_BYTES 128`。

### 1. Buffer 的对称显存布局

`Buffer.__init__(group, num_nvl_bytes, num_rdma_bytes, low_latency_mode, num_qps_per_rank, ...)` 建两块 buffer，两块都是**对称的**：每个 rank 分配同样大小、对端的同一逻辑位置可以用同一个偏移访问。

**NVLink buffer**（`num_nvl_bytes`）。C++ 构造函数 `Buffer::Buffer` 里 `cudaMalloc` 一块 `num_nvl_bytes + barrier_signal_bytes + buffer_ptr_bytes + barrier_signal_ptr_bytes`，`cudaIpcGetMemHandle` 导出句柄；Python 侧用 `dist.all_gather_object` 交换句柄和 device id，`Buffer::sync` 对同节点的每个对端 `cudaIpcOpenMemHandle(..., cudaIpcMemLazyEnablePeerAccess)`，把 8 个指针写进设备端数组 `buffer_ptrs_gpu`、把 8 个 barrier 信号指针写进 `barrier_signal_ptrs_gpu`。这与[《推理侧的通信》的「看一看：custom all-reduce 的实现」一节](/inference-communication-custom-all-reduce-and-kv-transfer.html#三看一看custom-all-reduce-的实现)里 `RankData` / `Signal` 是同一套机制：CUDA IPC + 每 rank 一块 + 指针表。`check_nvlink_connections`（`deep_ep/utils.py`）要求节点内的 rank 两两 NVLink 直连（PCIe 卡只允许 EP=2），原因与 custom AR 相同。

**RDMA buffer**（`num_rdma_bytes`）。`Buffer::sync` 在 `num_rdma_bytes > 0` 时初始化 NVSHMEM（`internode::init`，`runtime.cu`：`nvshmemx_set_attr_uniqueid_args` + `nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, ...)`，unique id 由 rank 0 或每个 RDMA 组的 root 生成、经 `all_gather_object` 分发），然后 `internode::alloc` → `nvshmem_align(alignment, size)` 从 NVSHMEM 的**对称堆**分配。对称堆的含义是：所有 PE 上这块 buffer 的大小相同、在各自堆里的偏移相同，于是"本地指针 + 对端 PE 号"就足以确定对端地址——kernel 里 `nvshmemi_get_p2p_ptr(dst_ptr, rank, dst_rank)` 对 NVLink 可达的对端返回一个可以直接 store 的映射地址，不可达时返回 0、走 RDMA（第五章）。normal 模式下 NVSHMEM 的 PE 集合是**每个节点同号 GPU 组成的 RDMA 组**（`nvshmem_rank = rdma_rank`，`num_nvshmem_ranks = num_rdma_ranks`），即 rank `r` 只与 `r % 8` 相同的其他节点 GPU 建 RDMA 连接；low-latency 模式下所有 rank 都是 PE。

进入 NVSHMEM 之前 `Buffer.__init__` 设了一组环境变量（`deep_ep/buffer.py`），这是本文唯一有源码依据的 NVSHMEM 配置清单：

```python title="Buffer.__init__ 设置的 NVSHMEM 环境变量"
os.environ['NVSHMEM_DISABLE_P2P'] = '0' if allow_nvlink_for_low_latency_mode else '1'
os.environ['NVSHMEM_IB_ENABLE_IBGDA'] = '1'
os.environ['NVSHMEM_IBGDA_NUM_RC_PER_PE'] = f'{num_qps_per_rank}'
os.environ['NVSHMEM_QP_DEPTH'] = os.environ.get('NVSHMEM_QP_DEPTH', '1024')   # 深度 > 在飞 WR 数，kernel 里省掉 WQ slot 检查
os.environ['NVSHMEM_MAX_TEAMS'] = '7'
os.environ['NVSHMEM_DISABLE_NVLS'] = '1'                                       # 不用 NVLink SHARP
os.environ['NVSHMEM_CUMEM_GRANULARITY'] = f'{2 ** 29}'
if not allow_mnnvl: os.environ['NVSHMEM_DISABLE_MNNVL'] = '1'
```

`NVSHMEM_IB_ENABLE_IBGDA=1` 是整个设计的前提；`NVSHMEM_IBGDA_NUM_RC_PER_PE` 是每对 PE 之间的 RC QP 数——normal 模式下要等于 channel 数（`internode.cu` 的 `dispatch` 有 `EP_DEVICE_ASSERT(ibgda_get_state()->num_rc_per_pe == num_channels or ... >= num_sms)`），low-latency 模式下 README 要求"必须等于本地专家数"，因为 LL kernel 用 `dst_expert_local_idx` 作为 `qp_id`，每个本地专家一条 QP。这两个数决定了 GPU 上有多少条独立的发送队列可以并行敲门铃。

**其他**：`workspace`（`NUM_WORKSPACE_BYTES` 32 MB，放 LL kernel 的每专家原子计数器）、几个 `cudaMallocHost(..., cudaHostAllocMapped)` 的 pinned 计数器（`moe_recv_counter`、`moe_recv_expert_counter`、`moe_recv_rdma_counter`）——GPU kernel 直接写、CPU 轮询读，是 normal kernel "CPU 等 GPU 的信号"的载体。所有 kernel 在 `Buffer` 自己的 `comm_stream` 上启动，`get_comm_stream` 暴露给框架做 event 依赖。

### 2. 三步：get_dispatch_layout → notify_dispatch → dispatch

normal 模式的一次 dispatch（`Buffer.dispatch`，无 handle 时）：

1. **`get_dispatch_layout`**（`layout.cu`）：输入 `topk_idx [T, k]`，输出 `num_tokens_per_rank [n]`、`num_tokens_per_rdma_rank [N]`、`num_tokens_per_expert [E]`、`is_token_in_rank [T, n]`（bool）。最后一个就是"按节点 / 按 rank 去重"的载体：一个 token 选了同一 rank 的两个专家只算一次。
2. **`notify_dispatch`**（`intranode.cu` / `internode.cu`）：把本 rank 要发给每个对端的 token 数写到对端的 buffer 里（节点内直接 store 到对端 IPC 映射的 buffer，节点间 `nvshmemi_ibgda_put_nbi_warp` 写到对端的对称 buffer），`barrier_block` 同步，然后每个 rank 算出自己总共会收到多少 token、每个本地专家收到多少、每个 channel 的前缀和（`channel_prefix_matrix`），并把总数写进 pinned 的 `moe_recv_counter`。C++ 侧 `Buffer::intranode_dispatch` / `internode_dispatch` 在 host 上自旋等这个计数器变为非负，超过 `NUM_CPU_TIMEOUT_SECS` 抛 `"DeepEP error: CPU recv timeout"`——这就是 README 那句"an implicit CPU wait for GPU received count signal will be involved"、也是 `fused_a2a.py` 注释里"not compatible with CUDA graph"的来源。它取代了 NCCL 路径的"counts all_to_all + D2H + 同步"，少了一次 torch 层的集合通信，但 host 同步仍在。
3. **`dispatch`**：拿到接收总数后分配 `recv_x`、`recv_topk_idx` 等输出，启动数据 kernel。返回的 `handle`（`rank_prefix_matrix`、`channel_prefix_matrix`、`recv_src_idx`、`is_token_in_rank`、`send_head` 等）给 combine 与反向复用；带 handle 再调 `dispatch` 时跳过前两步（`cached` 模式）。

三步里，中间那次 host 与 device 的往返是 normal kernel 不能进 CUDA Graph 的全部原因：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
%% 图：normal kernel 一次 dispatch 的三步在 host 与 device 之间的往返，中间是 CPU 自旋等 pinned 计数器
flowchart TB
    H1["<b>host：启动 get_dispatch_layout</b><br/>在 Buffer 自己的 comm_stream 上"]
    D1["<b>device：get_dispatch_layout</b><br/>topk_idx → num_tokens_per_rank、num_tokens_per_rdma_rank、num_tokens_per_expert、is_token_in_rank"]
    H2["<b>host：把 pinned 计数器置 −1，启动 notify_dispatch</b><br/>总数与每个本地专家各一个计数器"]
    D2["<b>device：notify_dispatch</b><br/>• 把要发给每个对端的 token 数写进对端 buffer<br/>• barrier_block 同步<br/>• 算出本 rank 会收到多少、每个本地专家多少、channel_prefix_matrix<br/>• 把总数写进 pinned 的 moe_recv_counter"]
    W["<b>host：自旋等计数器变为非负</b><br/>• 整条路径上唯一的 host 同步<br/>• 超时抛 DeepEP error: CPU recv timeout<br/>• 它让这一层退出 CUDA Graph"]
    H3["<b>host：按总数分配 recv_x、recv_topk_idx 等输出</b><br/>再启动数据 kernel"]
    D3["<b>device：dispatch</b><br/>• 节点内走 channel 环形队列（第 3 节）<br/>• 跨节点先 RDMA 到同号 GPU 再 NVLink 转发（第 4 节）<br/>• 返回 handle 供 combine 与反向复用"]
    H1 --> D1 --> H2 --> D2 --> W --> H3 --> D3
    classDef host fill:#e8eef7,stroke:#34495e;
    classDef dev fill:#e3f2e1,stroke:#2e7d32;
    classDef wait fill:#fff4d6,stroke:#b9770e;
    class H1,H2,H3 host;
    class D1,D2,D3 dev;
    class W wait;
```

`num_worst_tokens` 参数是一个绕开 host 同步的口子：给出接收上限就不等计数器、可以进 CUDA Graph，但 `Buffer.dispatch` 的文档标明它"for intranode only"。

### 3. intranode kernel：channel 队列与 head / tail

`intranode.cu` 的 `dispatch` kernel 用 `num_sms` 个 block，**每两个 SM 一个 channel**（`num_channels = num_sms / 2`）：偶数 block 发、奇数 block 收。发送 block 里若干个 warp 共同负责一个目标 rank（`num_send_warps_per_rank = num_send_warps / kNumRanks`），把属于该 channel 的 token 写进目标 rank 的 NVLink buffer 里为"本 channel × 本来源 rank"预留的一段环形队列（`nvl_channel_x`，容量 `num_max_nvl_chunked_recv_tokens` 个 token），每写一批（`num_max_nvl_chunked_send_tokens`）用 `st_release_sys_global` 推 `channel_tail_idx`；接收 block 里同样是若干个 warp 共同负责一个来源 rank（`num_recv_warps_per_rank`），轮询 tail、把 token 从队列拷到 `recv_x` 的最终位置（位置由 `channel_prefix_matrix` 决定，直接落成按来源 rank 连续的布局）、推 `channel_head_idx` 释放槽位。head / tail 协议与[《NCCL 架构》的「三种协议的机制」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#2-三种协议的机制)讲的 NCCL Simple 协议同构，但队列在**接收方**的显存里、发送方远程写，接收方本地轮询——轮询不跨 NVLink。

![NVLink channel 的环形队列：队列在接收方显存里，发送方远程写数据并推 tail，接收方轮询 tail 读走再推 head](/img/in-post/moe-communication-nvl-channel-queue.svg)

图里的八个槽位是这条队列在某一瞬间的样子：tail 指向发送方下一个要写的槽，head 指向接收方下一个要读的槽，两者之间是已经写好、等着被取走的 token，其余都是空位。发送方在写之前先读一次 head，算出已用槽位数 `tail − head`，剩余空位够一批（`num_max_nvl_chunked_send_tokens`）才继续，不够就自旋等——这也是 `Config` 的构造函数里 `num_max_nvl_chunked_send_tokens < num_max_nvl_chunked_recv_tokens` 那条断言的来源。源码的注释把归属写得很直白：senders are responsible for tails, and receivers are responsible for heads, stored on the receiver side。

{% include anim.html name="moe-communication-nvl-queue-steps" title="channel 队列上发送方推 tail、接收方推 head 的逐步演示（缩小为 8 个槽、每批 3 个 token）" %}

> [!NOTE] Java 经验参照：ArrayBlockingQueue 与 channel 队列
> `ArrayBlockingQueue` 是一个定长数组加两个下标：生产者写 `putIndex`、消费者读 `takeIndex`，下标到头回到 0，满了生产者等、空了消费者等。这里的 channel 队列是同一个结构：`channel_tail_idx` 是 `putIndex`，`channel_head_idx` 是 `takeIndex`，容量是 `num_max_nvl_chunked_recv_tokens` 个 token，槽位同样按容量取模循环使用。对不上的地方有两处，而且都是这套设计的要点：队列的内存在**消费者**那一侧，生产者是跨 NVLink 的远程写，所以消费者轮询 tail 从不跨链路；满与空的判定没有锁、没有 `Condition`，靠自旋读对方的下标：tail 用 release 写、acquire 读，保证接收方看到新 tail 时槽里的数据已经写完；head 只用 relaxed 写回，发送方晚一点看到只会多等一会儿。

`Config` 的五个字段就是这套队列的参数：`num_sms`、`num_max_nvl_chunked_send_tokens` / `num_max_nvl_chunked_recv_tokens`、`num_max_rdma_chunked_send_tokens` / `num_max_rdma_chunked_recv_tokens`。`Buffer.get_dispatch_config(num_ranks)` / `get_combine_config` 是按 rank 数（2、4、8、16、24、32、64、128、144、160）查表的默认值，源码注释写着 `TODO: automatically tune`、README 建议在自己的集群上跑 tests 调优。不在表里的 rank 数直接 `assert` 失败。

### 4. internode kernel：RDMA 到同号 GPU，NVLink 转发

`internode.cu` 的 `dispatch` 把一个 block 的 warp 分成五种角色（`enum class WarpRole`）：

| WarpRole | 做什么 |
|---|---|
| `kRDMASender` | 读本地 token，写进本 rank 的 RDMA 发送 buffer，按目标节点分块，`nvshmemi_ibgda_put_nbi_warp` 发到目标节点同号 GPU 的对称 buffer（`kNumDispatchRDMASenderWarps` = 7 个 warp） |
| `kRDMASenderCoordinator` | 维护 RDMA 队列的 tail、按 `num_max_rdma_chunked_send_tokens` 批量提交 |
| `kRDMAAndNVLForwarder` | 等 RDMA 数据到达本 rank（同号 GPU），按 token 里的 `SourceMeta` 决定它要去本节点哪几张卡，经 NVLink 写进目标卡的 NVL buffer（每 warp 一个 NVL 目标，`NUM_MAX_NVL_PEERS` = 8 个 warp） |
| `kForwarderCoordinator` | 维护 RDMA 接收侧的 head（告诉发送方可以覆盖了） |
| `kNVLReceivers` | 从本卡的 NVL buffer 读出 token 落到 `recv_x` 的最终位置 |

Table: internode.cu dispatch 的五种 WarpRole

一份跨节点的 token 拷贝的路径是：源 GPU 的 `kRDMASender` → RDMA → 目标节点同号 GPU 的对称 buffer → 该 GPU 的 `kRDMAAndNVLForwarder` → NVLink → 目标 GPU 的 NVL buffer → 目标 GPU 的 `kNVLReceivers` → `recv_x`。一个 token 的三个目标专家恰好都落在同一个远端节点时，它与平坦 all_to_all 的对比：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：平坦 all_to_all 与 DeepEP normal kernel：前者三份各自过网卡，后者按节点去重网卡只过一份、节点内 NVLink 分发
flowchart TB
    subgraph flat["平坦 all_to_all（NCCL send/recv、DeepEP low-latency）：3 份各自过网卡"]
        S1["<b>节点 0 · GPU 2</b><br/>token t 的 3 个目标专家分别在节点 1 的 GPU 1 / 3 / 5"]
        S1 -- "RDMA ①" --> F1["节点 1 · GPU 1"]
        S1 -- "RDMA ②" --> F3["节点 1 · GPU 3"]
        S1 -- "RDMA ③" --> F5["节点 1 · GPU 5"]
    end
    subgraph dedup["DeepEP normal kernel：按节点去重，网卡只过 1 份，节点内 NVLink 分发"]
        S2["<b>节点 0 · GPU 2</b><br/>• kRDMASender：写本地 RDMA 发送队列<br/>• nvshmemi_ibgda_put_nbi_warp"]
        S2 -- "RDMA ①（发往同号 GPU）" --> R2["<b>节点 1 · GPU 2</b><br/>• 对称 RDMA buffer（rdma_channel_data）<br/>• kRDMAAndNVLForwarder 读 SourceMeta 决定去向"]
        R2 -- "NVLink 写 NVL buffer" --> D1["<b>节点 1 · GPU 1</b><br/>kNVLReceivers → recv_x"]
        R2 -- "NVLink 写 NVL buffer" --> D3["<b>节点 1 · GPU 3</b><br/>kNVLReceivers → recv_x"]
        R2 -- "NVLink 写 NVL buffer" --> D5["<b>节点 1 · GPU 5</b><br/>kNVLReceivers → recv_x"]
    end
    F3 ~~~ S2
    classDef nic fill:#fde2e2,stroke:#c0392b;
    classDef nvl fill:#e3f2e1,stroke:#2e7d32;
    classDef src fill:#e8eef7,stroke:#34495e;
    class S1,S2 src;
    class F1,F3,F5,R2 nic;
    class D1,D3,D5 nvl;
```

红色节点是经网卡到达的，绿色是经 NVLink 到达的：平坦算法三份都过网卡（50 GB/s 的那段），去重后网卡只过一份，其余两跳落在 NVLink 上——第二章第 2 节"7 份压到 4.6 份"的算术就是这张图对全部 token 求期望。这正是第二章说的"网卡上只走一份、到节点内再 NVLink 分发"；`Buffer.dispatch` 的文档写明了它的拓扑要求："节点内的 rank 经 NVLink 可见，**同 GPU 序号**的 rank 经 RDMA 可见"——和[《NCCL 架构》的「PXN：借邻居的 NIC」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#4-pxn借邻居的-nic)（GPU 经 NVLink 借同节点另一张 GPU 的 NIC）以及[《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》的「rail-optimized 设计」一节](/hardware-interconnect-pcie-nvlink-and-topology.html#2-rail-optimized-设计)的网络（同号 GPU 的网卡在同一个 rail 上）是同一件事的三个侧面。RDMA 侧的对称 buffer 也是每 channel 一段环形队列（`rdma_channel_data`、`rdma_channel_head` / `rdma_channel_tail`），`SymBuffer` 模板按 "channel × 对端 RDMA rank" 切片；元数据 `rdma_channel_meta` 每 channel 每对端 `NUM_MAX_NVL_PEERS * 2 + 2` 个 int，就是"本 channel 要给对端节点每张卡多少 token"。

combine 是镜像：`kNVLSender`（本地专家输出经 NVLink 送到同节点负责该来源节点的 GPU）、`kNVLAndRDMAForwarder`（把本节点 8 张卡送来的、同一个目标节点的结果**先归约**再 RDMA 发回去——combine 的加权求和一部分在转发点完成）、`kRDMAReceiver`、`kCoordinator`。

Megatron `fused_a2a.py` 的 `get_buffer` 注释里有一句："the adaptive routing configuration of the network **must be off**"；DeepEP 自己的 README 在 Network configurations 一节说得更细——重负载环境建议开 adaptive routing、轻负载用静态路由，因为它能消除路由冲突造成的拥塞但会增加延迟。两处说法的差别说明这是一个随版本与集群变化的配置项；它之所以值得关注，是因为 normal kernel 的 RDMA 队列（`rdma_channel_head` / `rdma_channel_tail` 与 `Config` 里 `num_max_rdma_chunked_send_tokens <= num_max_rdma_chunked_recv_tokens / 2` 那条关于 lazy head update 的断言）建立在同一条 RC QP 上写操作按序到达的前提上——[《RDMA 与 GPUDirect》的「verbs 对象：PD、QP 与 CQ」一节](/rdma-and-gpudirect.html#三verbs-对象pdqp-与-cq)讲的"RC QP 保证顺序"在应用层的一个具体依赖。碰到跨节点 dispatch 偶发超时时，交换机的路由模式是要查的一项。

### 5. SM 数、FP8 与 dispatch 的返回布局

normal kernel 占 `Buffer.num_sms` 个 SM（默认 20，`set_num_sms` 要求偶数），其余 SM 留给与之重叠的计算。这个数是带宽账上的旋钮：SM 少了驱动不满 NVLink 与网卡（每个 channel 是两个 SM，channel 数决定并发的队列数与 RC QP 数），SM 多了抢计算。README 的性能表是 H800 上跑出来的，intranode 8 卡 153 GB/s（NVLink 瓶颈）、internode 16～64 卡 43～58 GB/s（RDMA 瓶颈）——后者已经接近 400 Gb/s 网卡的线速，说明 20 个 SM 足够把网卡跑满，瓶颈回到第二章算的字节数上。

FP8 dispatch 由调用方先量化：`x` 传 `(fp8_tensor, scales)` 二元组，kernel 只搬运；BF16 combine 在 `kNVLAndRDMAForwarder` 与最终接收端做加权求和。dispatch 的输出 `recv_x` 按**来源 rank** 连续排列，每个 token 附带 `recv_topk_idx` / `recv_topk_weights` 和 `num_recv_tokens_per_expert_list`（Python 列表，长度 = 本地专家数，`expert_alignment` 可把每个专家的 token 数对齐到某个倍数以便 GEMM）；按专家重排由框架（Megatron 的 `permute`、vLLM 的 `DeepEPHTPrepareAndFinalize`）完成。

## 五、DeepEP 的 low-latency kernel 与 GPU 发起的通信

### 1. 为什么 decode 要另一套 kernel

第三章第 5 节的表列了 NCCL 路径在 decode 上多付的五项，其中 normal kernel 已经解决了"多次拷贝"和"按节点去重"，但还剩三项：

1. 它仍要 `notify_dispatch` 和 CPU 等计数器，所以不能进 CUDA Graph。
2. 它的 kernel 从发到收全程占 SM 自旋。
3. 它的 RDMA 发送经过 channel 队列的 tail / head 协议、按 chunk 批量提交——这是为 MB 级消息设计的流水线，对 7 KB 的消息每一层协议都是纯开销。

low-latency kernel（`internode_ll.cu`）的设计目标是把这三项也拿掉，方法是三条：

- **不交换 counts，按最坏情况预留接收空间。** `Buffer(group, 0, num_rdma_bytes, low_latency_mode=True, num_qps_per_rank=num_local_experts)`，`num_rdma_bytes` 由 `get_low_latency_rdma_size_hint(num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts)` 算出。`csrc/config.hpp` 的 `LowLatencyLayout` 给出布局：每个本地专家为**每个来源 rank** 预留 `num_max_dispatch_tokens_per_rank` 个消息槽，接收 buffer 大小 `num_experts × num_max_dispatch_tokens_per_rank × num_bytes_per_msg`；发送 buffer、接收 buffer、信号 buffer 各**两份**（奇偶交替，让下一次 dispatch 不必等上一次 combine 清空）。README 的注释说 LL 模式"消耗的显存比 normal 多得多"，建议 `num_max_dispatch_tokens_per_rank`（decode 的 batch 上限）小于 256；EP=64、256 专家、hidden 7168、128 token 时接收 buffer 一份约 $$256 \times 128 \times 14{,}352 \approx 470$$ MB，两份近 1 GB。空间换掉了 counts 交换和 host 同步，于是 `low_latency_dispatch` 的文档可以写"compatible with CUDA graph"。
- **计数随数据走。** 发送方把每个 token 直接写进对端 `[local_expert][src_rank][slot]` 的槽位，最后对该专家发一个原子加 `-num_tokens_sent - 1`（负数编码是为了和"0 = 还没到"区分）；接收方对每个 (本地专家, 来源 rank) 自旋等这个计数非零，然后知道要从哪几个槽读多少。
- **每个 warp 自己发 RDMA。** 没有 channel 队列、没有 coordinator、没有 proxy：`nvshmemi_ibgda_put_nbi_warp` 由发送该 token 的 warp 直接调用，下一小节展开。

### 2. dispatch / combine 的 send 与 recv 两阶段，以及 hook

`internode_ll.cu` 的 `dispatch<kUseFP8, kUseUE8M0, kHidden>` 是一个 kernel 两个阶段，用 `phases` 位掩码选择执行哪些（`configs.cuh`：`LOW_LATENCY_SEND_PHASE 1`、`LOW_LATENCY_RECV_PHASE 2`）：

**send 阶段**。block 数与 warp 分组由 host 侧算出：`num_warp_groups = ceil(num_experts / num_device_sms)`、`num_warps_per_group = 32 / num_warp_groups`、`num_sms = ceil(num_experts / num_warp_groups)`——256 个专家在 132 个 SM 的 H100 上是 2 个 warp group、128 个 block，每个 warp group 负责一个专家。block 里前 `num_warps - 1` 个 warp 按 token 循环（`token_idx = sm_id; token_idx += num_sms`）：读一个 token 的 BF16 行，`kUseFP8` 时每 128 个通道 warp 内归约 amax、算 scale、转 FP8，写进本地 RDMA 发送 buffer 的一个消息槽（16 字节头放源 token 下标）；然后第 `warp_id < num_topk` 个 warp 各负责该 token 的一个目标专家：算出目标 rank 与目标专家的本地序号、目标槽位地址 `rdma_recv_x + dst_expert_local_idx × num_ranks × max_tokens × msg + rank × max_tokens × msg + slot × msg`，`nvshmemi_get_p2p_ptr` 非零（NVLink 可达）就 `UNROLLED_WARP_COPY` 直接写对端显存，否则 `nvshmemi_ibgda_put_nbi_warp(dst_ptr, src_ptr, num_bytes_per_msg, dst_rank, dst_expert_local_idx, lane_id, slot_idx)`。block 的最后一个 warp 只做统计：扫一遍 `topk_idx`，数出本 block 负责的专家各要发多少 token，记进 shared memory，并给该专家的完成计数器 `atomic_finish_counter_per_expert` 加 `FINISHED_SUM_TAG - sum`（SM 0 的最后一个 warp 还给每个专家加一次 `FINISHED_SUM_TAG`，token warp 每发完一条加 1，三笔凑齐才等于 `FINISHED_SUM_TAG * 2`）。计数由负责该专家的 warp group 发出：它的 sub-warp 0、lane 0 只等这个专家自己的完成计数器到 `FINISHED_SUM_TAG * 2`，不等其他专家，然后向目标 (rank, expert) 发计数：远端 `nvshmemi_ibgda_amo_nonfetch_add(rdma_recv_count + ..., -num_tokens_sent - 1, dst_rank, dst_expert_local_idx)`，NVLink 对端 `st_release_sys_global`。

**recv 阶段**。每个 warp group 负责一个 (本地专家, 来源 rank)：一个 lane 用 `ld_acquire_sys_global` 自旋等 `rdma_recv_count` 非零（`clock64()` 计时，累加进 `dispatch_wait_recv_cost_stats[src_rank]`——第八章排障要用），解码出 token 数，`atomicAdd(packed_recv_count + local_expert_idx, n)` 领一段输出下标，然后把这些槽里的消息拷到 `packed_recv_x[local_expert][...]`——输出直接就是**按本地专家分组**的 `[num_local_experts, num_ranks × max_tokens, hidden]` 布局，`packed_recv_layout_range` 记录每个来源 rank 落在哪一段，`packed_recv_src_info` 记录源 token 下标供 combine 回送。不需要再 permute。

{% include anim.html name="moe-communication-ll-count-steps" title="LL dispatch 领槽号、凑齐完成计数器、发 −n−1、接收方解码的逐步演示（缩小为 2 个 rank、每 rank 2 个专家、3 个 token、top-2）" %}

**hook**。`Buffer::low_latency_dispatch`（`deep_ep.cpp`）里：

```cpp title="low_latency_dispatch：return_recv_hook 的分支"
auto launch_stream = return_recv_hook ? compute_stream : comm_stream;
launcher(return_recv_hook ? LOW_LATENCY_SEND_PHASE : (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE));
// ...
if (return_recv_hook) recv_hook = [=]() { launcher(LOW_LATENCY_RECV_PHASE); };
```

`return_recv_hook=True` 时只启动 send 阶段——kernel 发完所有 RDMA 请求就**退出**，SM 全部释放，RDMA 在网卡与对端显存之间继续进行，GPU 上什么都不在跑；框架在合适的时机调用 `hook()`，它再启动一次同一个 kernel、只执行 recv 阶段。README 的双 micro-batch 图和"不占用任何 SM 资源"说的就是这段窗口：batch A 的 dispatch 在飞，SM 全给 batch B 的 attention。这是《PyTorch 的通信栈》"计算通信重叠"的极限形态——重叠的不是两个 kernel，而是一个 kernel 和一段没有 kernel 的时间。send 和 recv 不在同一个 kernel 里时不需要 `cg::this_grid().sync()`，源码里 `if (phases & LOW_LATENCY_SEND_PHASE) cg::this_grid().sync();` 只在合并执行时做一次 grid 同步。`low_latency_dispatch` 的文档同时警告：只有两组 buffer，任一时刻最多只能持有 2 次 LL kernel 的结果张量。

一次 LL dispatch 里，数据、计数与 kernel 生命周期是这样走的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一次 LL dispatch 的数据流：token warp 写发送槽，NVLink 可达则直写对端显存，否则 IBGDA 发 RDMA，最后原子加计数
flowchart TB
    subgraph send["send 阶段：LOW_LATENCY_SEND_PHASE"]
        A["<b>token warp：读一行 BF16</b><br/>• kUseFP8 时每 128 通道求 amax、转 FP8<br/>• 写本地发送槽（16 B 头 + 数据 + scale）"]
        B["<b>前 top-k 个 warp 各管一个目标专家</b><br/>• 算 dst_rank、dst_expert_local_idx<br/>• 目标槽位 = recv_x#91;dst_expert#93;#91;src_rank#93;#91;slot#93;"]
        C{"nvshmemi_get_p2p_ptr 非零？"}
        D["<b>NVLink 可达</b><br/>UNROLLED_WARP_COPY 直写对端显存"]
        E["<b>nvshmemi_ibgda_put_nbi_warp</b><br/>• warp 自己写 WQE、敲 doorbell<br/>• qp_id = dst_expert_local_idx"]
        F["<b>负责该专家的 warp group：等本专家发完</b><br/>• 完成计数器到 2 × FINISHED_SUM_TAG<br/>• 向 (dst_rank, expert) 原子加 rdma_recv_count = -num_sent - 1"]
        A --> B --> C
        C -- "是" --> D --> F
        C -- "否" --> E --> F
    end
    G["<b>kernel 退出，SM 全部释放</b><br/>• RDMA 在网卡与对端显存之间继续<br/>• return_recv_hook=True 时框架稍后调用 hook()"]
    subgraph recv["recv 阶段：LOW_LATENCY_RECV_PHASE（hook 再启动同一 kernel）"]
        H["<b>每个 warp group 负责一个 (local_expert, src_rank)</b><br/>• 一个 lane 用 ld_acquire 自旋等 rdma_recv_count 非零<br/>• clock64 计时累加进 dispatch_wait_recv_cost_stats"]
        I["<b>解码 n = -count - 1</b><br/>atomicAdd(packed_recv_count#91;expert#93;, n) 领一段输出下标"]
        J["<b>把 n 个槽拷到 packed_recv_x#91;expert#93;#91;...#93;</b><br/>输出天然按本地专家分组，不再 permute"]
        H --> I --> J
    end
    F --> G --> H
    classDef phase fill:#e8eef7,stroke:#34495e;
    classDef net fill:#fde2e2,stroke:#c0392b;
    classDef idle fill:#fff4d6,stroke:#b9770e;
    class A,B,C,D,F,H,I,J phase;
    class E net;
    class G idle;
```

黄色那一格就是 hook 带来的窗口。把它放到时间轴上，就是 README 的双 micro-batch 重叠：

![双 micro-batch 重叠的时间轴（LL kernel + return_recv_hook）](/img/in-post/moe-communication-ll-two-microbatch-overlap.svg)

蓝色是 batch A，橙色是 batch B，深色的是通信 kernel；下面一行虚线框是网卡上在飞的数据，这时 GPU 上没有对应的 kernel。块的宽度只是示意，不按实际耗时。

- **A:disp send**：只执行 SEND_PHASE：warp 写完 WQE、敲完 doorbell，kernel 即退出
- **B:attn**：此时 GPU 上没有任何通信 kernel，SM 全部给 batch B 的 attention
- **A:recv hook**：框架需要 A 的结果时调用 `hook()`，同一 kernel 只跑 RECV_PHASE
- **B:disp send**：紧跟在 A 的 recv 后面发出，B 的数据在 A 的专家 GEMM 期间在飞
- **对比 normal**：dispatch kernel 从发到收全程占 `num_sms` 个 SM 自旋等 head / tail

顺序按 README 的图（`figures/low-latency.png`）：Dispatch 0 receive 和 Dispatch 1 issue 挨着，夹在 Attention 1 与 MoE 0 之间。

combine（`internode_ll.cu` 的 `combine<kUseLogFMT, kHidden, kNumMaxTopk, kNumMaxUnrolls>`）结构相同：send 阶段每个专家把输出按 `src_info` 送回源 rank 的槽位（`zero_copy=True` 时专家 GEMM 直接写进 `get_next_low_latency_combine_buffer` 给的 RDMA buffer，省一次拷贝），发一个 flag；recv 阶段每个 token 等它 top-k 个来源的 flag，按 `topk_weights` 在接收端加权求和。`kNumMaxTopk = 11`，`SUPPORTED_HIDDEN_SIZES` 由模板实例化决定（vLLM 侧列出 2048～8192 的八个值）。

### 3. NVSHMEM：对称堆、put 与 IBGDA

DeepEP 通过 NVSHMEM 用到的概念只有三个，都能在 `runtime.cu`、`internode.cu`、`internode_ll.cu` 与 `ibgda_device.cuh` 里看到：

- **对称堆（symmetric heap）**：`nvshmem_align` 分配的内存在所有 PE 上大小、偏移一致；kernel 拿本地地址加对端 PE 号就能算出远端地址，不需要交换指针（对比 custom AR 和 normal 模式 NVL buffer 的 IPC 指针表）。[《PyTorch 的通信栈》的「对称内存：让 kernel 直接读写对端显存」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#4-对称内存让-kernel-直接读写对端显存)讲的 PyTorch symmetric memory 是同一个思想在 c10d 里的实现，`set_backend("NVSHMEM")` 时底层就是 NVSHMEM（`torch/csrc/distributed/c10d/symm_mem/NVSHMEMSymmetricMemory.cpp`）。
- **单边 put / 原子操作**：`nvshmem_int64_p`、`nvshmemx_getmem_nbi_block` 这类 API 是 NVSHMEM 标准接口（PyTorch 的 `all_to_all_vdev` 用它们，第六章）；DeepEP 没有走标准 API，而是把 NVSHMEM 内部的 IBGDA 设备端函数复制到 `ibgda_device.cuh` 里加以简化（文件头与 README 的 License 一节说明了它引用 NVSHMEM 代码、受 NVSHMEM SLA 约束），用 `nvshmemi_ibgda_put_nbi_warp`（RDMA WRITE）、`nvshmemi_ibgda_amo_nonfetch_add`（远端原子加）、`nvshmemi_ibgda_rma_p`（写一个 int）、`nvshmemi_ibgda_quiet`（等本 QP 全部完成）四个原语完成所有通信。
- **传输方式：IBRC vs IBGDA**。NVSHMEM 的 InfiniBand 传输有两种发起方式。**IBRC**（以及 UCX、libfabric 等）是"GPU 把请求写进一个队列，主机上的 proxy 线程取出来调 verbs 提交"——结构上与 NCCL 的 proxy 一样，只是队列的形式不同。**IBGDA**（InfiniBand GPUDirect Async）把 QP 的 work queue、doorbell record 和 doorbell 寄存器都映射进 GPU 的地址空间，GPU 线程直接写它们，网卡直接从 GPU 显存取 WQE；CPU 完全不在数据路径上。DeepEP 的 `third-party/README.md` 给了两种启用方式：改 NVIDIA 驱动参数 `NVreg_EnableStreamMemOPs=1 NVreg_RegistryDwords="PeerMappingOverride=1;"`（传统 IBGDA，让 GPU 能写网卡的 BAR），或者装 GDRCopy 加载 `gdrdrv`（"CPU-assisted IBGDA"：GPU 写 WQE，由 CPU 协助 post send，有小的性能损失）。[《RDMA 与 GPUDirect》的「GDRCopy：CPU 直接读写显存」一节](/rdma-and-gpudirect.html#1-gdrcopycpu-直接读写显存)讲的 GDRCopy 在这里出现了第三种用途。

### 4. ibgda_device.cuh：warp 写 WQE、更新 DBR、敲 doorbell

[《RDMA 与 GPUDirect》的「Work Request、Completion Queue 与轮询」一节](/rdma-and-gpudirect.html#1-work-requestcompletion-queue-与轮询)说一次 RDMA WRITE 是 `ibv_post_send`：往 QP 的 send queue 写一个 WQE，更新 doorbell record，再写网卡的 doorbell 寄存器告诉它"有新工作"。[《NCCL 架构》的「proxy 线程：GPU 不能驱动网卡」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#5-proxy-线程gpu-不能驱动网卡)说 GPU kernel 做不了这件事，所以要 proxy。`ibgda_device.cuh` 就是 GPU kernel 做这件事的代码：

```cpp title="ibgda_device.cuh：nvshmemi_ibgda_put_nbi_warp"
// csrc/kernels/ibgda_device.cuh，有删节
nvshmemi_ibgda_put_nbi_warp(uint64_t req_rptr, uint64_t req_lptr, size_t bytes, int dst_pe, int qp_id, int lane_id, int message_idx) {
    auto qp = ibgda_get_rc(dst_pe, qp_id);                     // 到 dst_pe 的第 qp_id 条 RC QP（设备端状态里的表）
    // 每个 lane 取一段：查 lkey / rkey（ibgda_get_lkey_and_rkey），一条消息最多切成 num_wqes 段
    // ...
    if (lane_id == 0) base_wqe_idx = ibgda_reserve_wqe_slots(qp, num_wqes);   // 原子地在 send queue 里占 num_wqes 个槽
    base_wqe_idx = __shfl_sync(0xffffffff, base_wqe_idx, 0);
    if (lane_id < num_wqes)
        ibgda_write_rdma_write_wqe(qp, my_laddr, my_lkey, my_raddr, my_rkey, my_chunk_size, wqe_idx, &wqe_ptr);  // 每个 lane 写一个 WQE
    __syncwarp();
    if (lane_id == 0) ibgda_submit_requests<kAlwaysDoPostSend>(qp, base_wqe_idx, num_wqes, message_idx);
}
```

`ibgda_submit_requests` 先 `__threadfence()` 保证 WQE 写完，用 `atomicCAS` 等到前面的槽位都已填好（多个 warp 并发占槽，提交必须按序），然后 `ibgda_post_send`：`ibgda_update_dbr` 用 `st_na_release` 把新的生产者下标写进 doorbell record，`ibgda_ring_db` 把一个 8 字节的控制段（`opmod_idx_opcode`、`qpn_ds`）`st_na_release` 到 `qp->tx_wq.bf`——这就是映射进 GPU 地址空间的**网卡 doorbell 寄存器**。默认情况下不是每条消息都敲门（`kNumRequestInBatch = 4`，每 4 条敲一次，`kAlwaysDoPostSend` 强制）。LL dispatch 传进来的 `message_idx` 就是 `slot_idx`，最后不满 4 条的那几条不单独敲：随后的计数原子加走同一条 QP（`qp_id` 同为目标专家的本地序号），`nvshmemi_ibgda_amo_nonfetch_add` 用 `ibgda_submit_requests<true>` 必定 post，`atomicMax` 把 `prod_idx` 推过前面所有写好的 WQE，一次门铃把它们一起交出。`state->use_async_postsend` 为真时（CPU-assisted 模式）只更新 `prod_idx`，由 CPU 去敲。完成检查是 `ibgda_poll_cq`：GPU 轮询 CQ 里的 wqe counter，`nvshmemi_ibgda_quiet` 等到本 QP 的 `prod_idx` 全部完成。

{% include anim.html name="moe-communication-ibgda-doorbell-steps" title="多个 warp 在一条 QP 上占 WQE 槽、按序提交、每 4 条敲一次门铃的逐步演示（缩小为 8 个 WQE 槽、5 条消息）" %}

这段代码回答了《RDMA 与 GPUDirect》和《NCCL 架构》留下的问题：**GPU 为什么"不能"驱动网卡，以及现在为什么能**。不能，是因为 QP 的队列、DBR 和 doorbell 页原本只映射给 CPU，verbs 库是 CPU 侧代码；能，是因为 IBGDA 让 NVSHMEM 在初始化时用 DevX 把这三样东西的地址交给 GPU（doorbell 页要经 `PeerMappingOverride` 允许 GPU 写另一个 PCIe 设备的 BAR），之后 GPU 线程对它们的 store 就是 PCIe 上的写事务，与 CPU 写没有区别。

**它拿掉了哪一部分 α。** 对比《NCCL 架构》的 proxy 链路，同一条跨节点消息，从发送 kernel 到接收 kernel 各经过谁：

```mermaid
%% 图：NCCL NET 与 IBGDA 的参与者对比：前者两端各过一次 CPU proxy，后者 CPU 不在路径上、每个 warp 自己写 WQE 敲 doorbell
sequenceDiagram
    participant GK as GPU kernel
    participant PX as CPU proxy
    participant NW as NIC / 网络
    participant RPX as 对端 proxy
    participant RGK as 对端 GPU
    Note over GK,RGK: NCCL NET：两端各过一次 CPU，proxy 串行服务所有 channel
    GK->>GK: 写 channel buffer，推 tail
    PX->>GK: 轮询到 tail（PCIe 读 / GDRCopy）
    PX->>NW: ibv_post_send 写 WQE、DBR、doorbell
    NW->>RPX: CQ 完成，对端 proxy 轮询到
    RPX->>RGK: 推对端 tail
    RGK->>RGK: 轮询到 tail，读 channel buffer
    Note over GK,RGK: IBGDA（DeepEP LL）：CPU 不在路径上，每个 warp 独立发起
    GK->>GK: warp 写 WQE、更新 DBR（GPU 内存）
    GK->>NW: warp 写 doorbell（一次 PCIe 写）
    NW->>RGK: 数据 + 原子加计数落在对端显存
    RGK->>RGK: warp 轮询本地 rdma_recv_count
```

两位 CPU proxy 在下半段没有任何消息经过——省掉的正是它们两端的轮询周期、软件路径和串行化。逐项对照：

| 环节 | NCCL NET（proxy）一条消息的发起 | IBGDA 一条消息的发起 |
|---|---|---|
| <span style="white-space:nowrap">第 1 步</span> | GPU kernel 写数据到 buffer、推 tail（显存或 sysmem） | warp 写 WQE（GPU 内存里的 WQ） |
| <span style="white-space:nowrap">第 2 步</span> | proxy 线程轮询到 tail（跨 PCIe 读，或 GDRCopy） | warp 写 DBR（GPU 内存） |
| <span style="white-space:nowrap">第 3 步</span> | proxy 调 `ibv_post_send`：写 WQE、DBR、doorbell（CPU → NIC） | warp 写 doorbell（GPU → NIC，一次 PCIe 写） |
| <span style="white-space:nowrap">发起者</span> | 一个 progress 线程串行服务本 rank 所有 channel × 对端 | 每个 warp 独立，发起并发度 = 活跃 warp 数 |
| 完成 | proxy 轮询 CQ → 推对端 tail → 对端 kernel 轮询到 | 数据与计数直接落在对端显存，对端 warp 轮询本地 |

Table: 一条跨节点消息的发起：NCCL NET 与 IBGDA

被拿掉的是三样：GPU→CPU 的通知延迟（proxy 轮询周期）、CPU 上 `ibv_post_send` 的软件路径、以及最重要的**串行化**——一个 CPU 线程对上千条消息逐条 post，变成几百个 warp 各自 post。第二章第 4 节算过：逐份直写时，EP=64 decode 每 rank 一次 dispatch 有 1024 条消息，在 README 的 173 µs 里发完，约 6 条/µs；同样的写法交给一个线程，每条花 1 µs 就要 1 ms。所以 low-latency kernel 省掉打包、counts 交换和 host 同步，前提就是由 GPU 自己发起。这个差距不是 β 也不是单条消息的 α，而是**发起速率**，α-β 模型里没有这一项，本篇把它记作 $$\alpha_{\text{issue}} \times \text{条数}$$。

**它没有拿掉的。** 网卡处理 WQE、线缆与交换机的传播、对端 PCIe 写入——这些是硬件的 α，IBGDA 和 proxy 一样要付。README 数字反推出的 40～60 µs（第九章表里的 `alpha_eff`）就是这些加上 kernel 启动与 recv 阶段的轮询。

### 5. 数据路径与发起者：与 GPUDirect RDMA、NCCL NET 传输对照

| 项 | GPUDirect RDMA（《RDMA 与 GPUDirect》） | NCCL NET 传输（《NCCL 架构》） | DeepEP normal | DeepEP low-latency（IBGDA） |
|---|---|---|---|---|
| 数据路径 | NIC DMA 直读写显存 | 同左（GDR），经 channel buffer | 同左，经对称 buffer 队列 | 同左，直接写对端专家槽位 |
| 请求由谁发起 | CPU（`ibv_post_send`） | CPU proxy 线程 | GPU warp（IBGDA） | GPU warp（IBGDA） |
| GPU–CPU 同步 | 无（应用自己安排） | head / tail 计数器 + proxy 轮询 | notify 阶段 CPU 等一个 pinned 计数器 | 无（worst-case buffer） |
| 完成通知 | CQ（CPU 轮询） | proxy 轮询 CQ 再推 tail | GPU 轮询对端写来的 tail | GPU 轮询对端原子加的计数 |
| 内存注册 | `ibv_reg_mr`，应用管理 | NCCL 注册 channel buffer / 用户 buffer 注册（`ncclCommRegister`） | NVSHMEM 对称堆一次注册 | 同左 |
| 跨节点拓扑要求 | GPU 与 NIC 同 PCIe switch 最佳 | 同左；PXN 可借邻卡 NIC | 同号 GPU 之间 RDMA 可达 + 节点内 NVLink 全互联 | 所有 rank 之间 RDMA 可达（NVLink 可达的走 P2P） |
| 适用消息 | 任意 | 大消息带宽最优；小消息受 proxy 限制 | prefill 级的 MB 消息 | decode 级的 KB 消息、上千条 |
| CUDA Graph | — | 可捕获（《推理侧的通信》） | 不可（CPU 等计数器） | 可 |

Table: 数据路径与发起者：《RDMA 与 GPUDirect》的 GPUDirect RDMA、《NCCL 架构》的 NET 传输与 DeepEP 两套 kernel 的对照

## 六、GPU 发起的通信进入通用库：all_to_all_vdev 与 NCCL GIN

DeepEP 是为 MoE 专门写的一套 kernel：对称堆、warp 自己发 RDMA、按最坏情况预留接收空间，这些手段和 FP8 转换、top-k 去重、加权求和绑在一起，只能整套拿来用。同样的底层机制正在进入两个通用库：PyTorch 的 symmetric memory 把「设备端 split 的变长 all_to_all」做成了 `torch.ops.symm_mem` 算子，NCCL 开放了一套能在用户 kernel 里调用的设备端通信 API。它们不依赖 DeepEP，也不只服务于 MoE，所以单独成章：读完这一章，就知道「GPU 发起的通信」在 DeepEP 之外还能从哪里拿到、各自做到了哪一步。

### 1. counts 交换搬到设备端：all_to_all_vdev

《PyTorch 的通信栈》和[《推理侧的通信》的「对称内存与 NVLS：两条路径」一节](/inference-communication-custom-all-reduce-and-kv-transfer.html#4-对称内存与-nvls两条路径)讲了 PyTorch symmetric memory（`torch/csrc/distributed/c10d/symm_mem/`）的基础和它在 all_reduce 上的用法，这里只讲它对 all_to_all 的意义。PyTorch 2.16.0 在 NVSHMEM 后端（`nvshmem_extension.cu`，`set_backend("NVSHMEM")`）下注册了三个算子（`SymmetricMemory.cpp` 的 schema）：

- symm_mem.all_to_all_vdev(input, out, in_splits, out_splits_offsets, group_name)
- symm_mem.all_to_all_vdev_2d(input, out, in_splits, out_splits_offsets, group_name, major_align=None)
- symm_mem.all_to_all_vdev_2d_offset(input, out, in_splits_offsets, out_splits_offsets, group_name)

名字里的 `vdev` 是 "v（变长）+ splits on device"：**split 信息是设备端张量，不是 Python 列表**。`all_to_all_vdev` 启动两个 kernel，都用 `nvshmemx_collective_launch` 在同一条 stream 上启动：`exchangeSplitAndOffset` 交换计数与偏移，`allToAllV` 按对端写来的偏移**去对端读**（RDMA READ 语义的 get）。代价是 `out` 要按最坏情况分配（测试 `test/distributed/test_nvshmem.py` 里 `max_out_numel = max_inp_numel × world_size`）。

两个 kernel 的分工在源码里很清楚。第一个只用一个 block，先对本地的 `input_splits` 做前缀和得到「发给每个对端的数据在本 buffer 里从哪开始」，再把「发多少」和「从哪开始」两个 8 字节的数写到对端：

```cpp title="nvshmem_extension.cu：exchangeSplitAndOffset"
// torch/csrc/distributed/c10d/symm_mem/nvshmem_extension.cu（PyTorch 2.16.0），有删节
__global__ void exchangeSplitAndOffset(int64_t* input_splits, int64_t* out_splits_offsets, nvshmem_team_t team) {
  int mype = nvshmem_team_my_pe(team);
  int npes = nvshmem_team_n_pes(team);
  auto output_splits = out_splits_offsets;
  auto source_offsets = out_splits_offsets + npes;
  int tid = threadIdx.x;
  __shared__ int64_t peer_offsets[THREADS_PER_BLOCK];
  // Scan input splits to get the source offsets
  prefixSum(peer_offsets, input_splits, npes);
  __syncthreads();
  if (tid < npes) {
    int peer_global = nvshmem_team_translate_pe(team, tid, NVSHMEM_TEAM_WORLD);
    nvshmem_int64_p(source_offsets + mype, peer_offsets[tid], peer_global);
    nvshmem_int64_p(output_splits + mype, input_splits[tid], peer_global);
  }
  // This barrier ensures that all remote PEs see the updated values
  nvshmemx_barrier_block(team);
}
```

**说明**：

- 第 `tid` 个线程负责第 `tid` 个对端，写的是对端 `out_splits_offsets` 里属于本 rank（`mype`）的那一格。barrier 之后，每个 rank 手里都有一行完整的「从每个对端收多少、去对端哪个偏移取」，全在显存里，CPU 没有参与。
- 第二个 kernel `allToAllV` 按 block 分对端：`blocks_per_peer = max(gridDim.x / npes, 1)`，第 `bid` 个 block 从 `(mype + i) % npes` 号对端开始取，错开各 rank 同时读同一个对端；每个 block 用 `nvshmemx_getmem_nbi_block` 发一次非阻塞的 get，最后 `nvshmem_quiet()` 等全部完成。
- block 数由 `get_a2a_nblocks` 决定：每个线程 16 字节、循环 8 次为一块，按数据量算块数再向上取整到 rank 数的倍数，上限节点内 64、跨节点 16；也可以用环境变量覆盖。跨节点的上限更小，因为那时瓶颈在网卡，多开 block 只多占 SM。

和第三章第 4 节对比：NCCL 路径是「一次 counts 的集合通信 + D2H + host 同步 + 一次数据的集合通信」，这里是「一个 block 写几次 8 字节 + 一次 barrier + 一个读数据的 kernel」，两个 kernel 在同一条 stream 上，中间没有 host 同步。

### 2. 按专家落地：all_to_all_vdev_2d 与它的逆操作

`all_to_all_vdev_2d` 是它的 MoE 版：splits 是 `[world_size × ne]`（`ne` 为每 rank 专家数），输入按 (rank, expert) 分块，输出按 (expert, rank) 排列——一次通信把 token 直接落成**按本地专家分组**的布局，省掉 Megatron `dispatch_postprocess` 里的 `sort_chunks_by_idxs`；`major_align` 让每个专家段的起始对齐到给定倍数，对应 DeepEP 的 `expert_alignment`。`all_to_all_vdev_2d_offset` 是它的逆操作（源码注释："reverse operation to the all_to_all_vdev_2d"），供 combine 使用。

`_2d` 版的计数交换 kernel 是 `exchangeSplitAndOffset_2d`，多了两个参数：`ne`（每 rank 专家数）和 `rank_is_row_in`（输入是「rank 为行、专家为列」还是反过来）。dispatch 用前者、combine 的 `_2d_offset` 用后者，同一个 kernel 模板覆盖两个方向，对应 DeepEP 里 combine 复用 dispatch 的 handle。

### 3. NCCL 的设备端 API 与 GIN

NCCL 也在走这条路。源码树里有一套**设备端 API**（`src/include/nccl_device/`，README 说明了它的分层：`foo.h` 公共声明、`impl/foo__types.h` 结构体、`impl/foo__funcs.h` 内联实现）：`ncclDevCommCreate`（`src/dev_runtime.cc`）从一个 communicator 创建可以传进用户 kernel 的 `ncclDevComm`；`nccl_device/gin.h` 定义 GIN（GPU-Initiated Networking）的 `put`，完成动作可以是对端信号加一（`ncclGin_SignalAdd` / `SignalInc`）或本地计数器加一（`ncclGin_CounterInc`）；`nccl_device/ll_a2a.h` 甚至有一个 `ncclLLA2ASession`，提供 `send(peer, slot, data)` / `recv(slot)` / `recvReduce` 的低延迟 all-to-all 会话。后端在 `nccl_device/net_device.h` 里列出，最常用的是两种：proxy 版（`NCCL_NET_DEVICE_GIN_PROXY`）由 `src/gin/gin_host_proxy.cc` 用 CPU 线程代发；GDAKI（GPUDirect Async Kernel-Initiated，`NCCL_NET_DEVICE_GIN_GDAKI`）版在 `src/transport/net_ib/gdaki/gin_host_gdaki.cc`，基于 DOCA GPUNetIO 实现，只用于 `IB_PROVIDER_MLX5` 的设备。`NCCL_GIN_ENABLE`（`src/gin/gin_host.cc`，默认 1）是总开关，`NCCL_GIN_TYPE`（`src/transport/net_ib/gin.cc`，默认 -1，即自动）指定后端。

这套 API 不影响 `ncclAlltoAll` 这样的 host 侧集合通信——它们仍走 proxy；它面向的是想在自己的 kernel 里做通信的用户，正是 DeepEP 这一类 kernel 的定位。用它写的 MoE 通信库已经有了：

- **`nccl_ep`**：NVIDIA 的 EP 库，`ncclEpDispatch` / `ncclEpCombine` 同样分 low-latency 与 high-throughput 两种算法，节点内用 NVLink 读写、跨节点用 GIN 的 `put` 与信号。2.32.3 的源码里在 `contrib/nccl_ep`，后续开发移到了 NVIDIA/nccl-extensions；PyTorch 2.16.0 带了它的绑定（`symm_mem/nccl_ep.hpp`）。
- **DeepEP 主干的 v2 接口**：`ElasticBuffer` 把底层从 NVSHMEM 换成了 NCCL 的 GIN，还没有正式 release，本文第四、五章讲的 v1.2.1 仍用 NVSHMEM。

**GPU 发起的通信正在从 NVSHMEM 这样的外部库进入 NCCL 本身**。`docs/examples/06_device_api` 有从 all_reduce 到 all_to_all 的最小例子。

### 4. 三条路的对照

PyTorch 这条路与 DeepEP 的关系：同一个底层（NVSHMEM 对称堆 + GPU 发起的 put/get），但停在通用的 all_to_all_v 语义上，不做 FP8 转换、不做 top-k 去重、不做加权求和，也没有 normal kernel 的节点内转发。它的价值在于**用 `torch.ops.symm_mem.*` 的形式把"GPU 发起的变长 all_to_all"变成一个可以被 `torch.compile` 看见的算子**（`_symmetric_memory/__init__.py` 里注册了 Meta 实现），是框架层面对本篇主题的一般化。

| | DeepEP low-latency | PyTorch `all_to_all_vdev_2d` | NCCL 设备端 API（GIN） |
|---|---|---|---|
| 底层 | NVSHMEM 对称堆，IBGDA 函数复制进 `ibgda_device.cuh` | NVSHMEM 对称堆，标准 `nvshmem_*` API | NCCL communicator 派生的 `ncclDevComm`，GIN 的 proxy 或 GDAKI 后端 |
| 数据方向 | 发送方 put | 接收方 get（`getmem_nbi`） | 发送方 put，完成时对端信号或本地计数器加一 |
| counts | 随数据走，接收槽位按最坏情况预留 | 一个 block 写到对端，再 barrier | 由用户 kernel 自己安排 |
| MoE 专用处理 | FP8、top-k 去重、加权求和、按专家落地 | 按专家落地（`major_align` 对齐） | 无，只提供通信原语 |
| 使用方式 | `Buffer.low_latency_dispatch` / `combine` | `torch.ops.symm_mem.*`，`torch.compile` 可见 | 在自己的 kernel 里调用 |

Table: GPU 发起的 all_to_all 的三条路：DeepEP、PyTorch symmetric memory 与 NCCL 设备端 API

## 七、框架里的封装：Megatron 的 token dispatcher 与 vLLM 的 all2all 后端

第三到第六章讲的是通信库本身：NCCL 的 all_to_all、DeepEP 的两套 kernel、PyTorch 与 NCCL 里的设备端通信。训练和推理框架在它们之上各包了一层，决定一个模型实际走哪条路：Megatron 用 token dispatcher 在 allgather、alltoall（NCCL）与 flex（DeepEP 等）之间选，vLLM 用 `--all2all-backend` 在 allgather / reduce_scatter、DeepEP 两套 kernel 和其他 EP 库之间选。两者放在一章，是因为要回答的是同一个问题：框架怎样把这些通信接到 MoE 层上，以及在 TP、DP 与 EP 叠加时怎样避免重复通信。

Megatron Core 0.21.0 的 `megatron/core/transformer/moe/token_dispatcher.py` 定义了基类 `MoETokenDispatcher` 和三个实现，`moe_layer.py` 按 `config.moe_token_dispatcher_type` 选择（`transformer_config.py`：`Literal['allgather', 'alltoall', 'flex']`，默认 `alltoall`）。三者共享同一组钩子：`dispatch_preprocess` → `token_dispatch` → `dispatch_postprocess` → 专家计算 → `combine_preprocess` → `token_combine` → `combine_postprocess`。

### 1. Megatron 的 MoEAllGatherTokenDispatcher：all_gather 全部 token

最简单的实现不做 all_to_all。`token_dispatch` 在 TP × EP 组上 `gather_from_sequence_parallel_region` 三样东西：`routing_map`、`probs`、`hidden_states`——把**所有 rank 的所有 token**收到每个 rank；`dispatch_postprocess` 再用 `local_map = routing_map[:, local_expert_indices]` 挑出路由到本地专家的那些，`permute` 成按专家连续的段。combine 反过来：`unpermute` 回全局位置（其他专家的位置是 0），`reduce_scatter_to_sequence_parallel_region` 在 TP × EP 组上归约并切回自己那段。

通信量：每 rank 接收 $$(n - 1) \times T \times H \times b$$（全部别人的 token），与 $$k$$ 无关；combine 的 reduce_scatter 同样是 $$\frac{n-1}{n} \times nTHb$$。对比 all_to_all 的 $$\frac{n-1}{n} \times T k H b$$，两者之比是 $$n / k$$：**$$k \geq n$$ 时 all_gather 不吃亏**（每个 token 反正几乎要去所有 rank），$$n \gg k$$ 时 all_to_all 少 $$n/k$$ 倍。EP=8、top-8 时两者相同；EP=64、top-8 时 all_gather 多 8 倍。它还有一个隐含成本：每个 rank 对全部 $$nT$$ 个 token 做 permute 和 mask，计算和显存随 $$n$$ 增长。所以它适合小 EP（TP × EP ≤ 8 一类）和"专家数少、每个 token 选的专家占比高"的模型。它的好处是每次通信的长度固定，不用交换 counts；但 host 同步仍有一次：`dispatch_postprocess` 要把每个本地专家的 token 数 `.cpu()` 取回来，才知道 `permute` 的输出多大。

### 2. Megatron 的 MoEAlltoAllTokenDispatcher：第三章的 NCCL 路径

类文档列出的七步：

1. **preprocess**：算通信元数据（`input_splits` / `output_splits` / 每本地专家 token 数）并决定同步点
2. **dispatch preprocess**：permute，把 token 按目标 rank 排成连续段
3. **token dispatch**：A2A(EP)
4. **dispatch postprocess**：AG(TP) → 若本地专家 > 1，`sort_chunk` 按专家重排
5. **combine preprocess**：`sort_chunk` 还原 → RS(TP)
6. **token combine**：A2A(EP)
7. **combine postprocess**：unpermute

`token_dispatch` 调 `megatron/core/tensor_parallel/mappings.py` 的 `all_to_all`（`_AllToAll.apply`），后者就是 `torch.distributed.all_to_all_single(output, input, output_split_sizes, input_split_sizes, group)`，变长时 `output = input.new_empty([sum(output_split_sizes)] + ...)`——这行 `sum()` 要求 `output_split_sizes` 已经在 CPU 上，对应第三章第 4 节的 host 同步。token 和 probs 各做一次 all_to_all（两次调用），`use_nccl_stream=True` 时用 `async_op=True` 再立刻 `wait()`，让 NCCL 在 ProcessGroupNCCL 的内部 stream 上跑（[《PyTorch 的通信栈》的「异步模式：async_op=True，内部 stream 与两个 event」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#3-异步模式async_optrue内部-stream-与两个-event)）。

它的通信量是标准的 all_to_all：每 rank 发出 $$\frac{n-1}{n} T k H b$$（EP 组），TP > 1 时 `dispatch_postprocess` 再在 TP 组上 all_gather 一次 all_to_all 之后的全部本地 token（`output_splits_tp` 给出变长的 split）。`moe_pad_expert_input_to_capacity`（drop-and-pad）时 splits 变成常数 `capacity`，不再需要交换 counts，代价是丢 token 和补零。

同步点的选择（`cuda_sync_point` 与 `cuda_dtoh_point`）是这个 dispatcher 最精细的部分，三种情形各不相同：

- dropless 训练下 `num_out_tokens = T × topk` 是静态的，permute 不需要同步。
- EP > 1 时，`before_ep_alltoall` 之前必须拿到 splits。
- 本地专家 > 1 且没有 fused permute 时，`before_permutation_2` 之前要拿到每专家 token 数。

CUDA Graph 模式（`cuda_graph_impl != "none"`，且 `cuda_graph_modules` 为空或包含 `moe_preprocess`）下 DtoH 点被推到 `before_ep_alltoall`，让 preprocess 那一段能被捕获——all_to_all 本身仍然不能。

### 3. Megatron 的 MoEFlexTokenDispatcher 与 _DeepepManager：DeepEP 的封装

`MoEFlexTokenDispatcher` 的类文档说它"在所有 TP 和 EP rank 上用一个通信组，让 dispatch 逻辑与具体并行策略无关"。`_initialize_metadata` 把 `[T, num_experts]` 的 routing_map 扩成 `[T, world_size, num_local_experts]`——TP 的每个副本被当作一组独立的目标专家，所以 `_DeepepManager` 构造时 `router_topk = tp_size × moe_router_topk`、`num_experts = tp_size × num_moe_experts`。后端由 `moe_flex_dispatcher_backend` 选择：`deepep`（默认）、`deepepv2`（DeepEP 的 `ElasticBuffer` 接口）、`hybridep`（唯一支持 MNNVL 的）、`ncclep`（第六章的 `nccl_ep`，经 TransformerEngine 调用），下面讲 `deepep`。`moe_enable_deepep` 已标记为 deprecated，等价于 `flex` + `deepep`。

`_DeepepManager.setup_metadata` 用 `torch.topk(probs, router_topk)` 把 multihot 的 routing_map 转回 `[T, k]` 的 `token_indices` / `token_probs`（DeepEP 的输入格式，被丢弃的 token 用 -1 标记）；`dispatch` 调 `fused_dispatch`（`fused_a2a.py` 的 `FusedDispatch.apply`）：

```python title="fused_a2a.py：FusedDispatch.forward"
# megatron/core/transformer/moe/fused_a2a.py，FusedDispatch.forward，有删节
buffer = get_buffer(group, get_hidden_bytes(x))
num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, event = \
    buffer.get_dispatch_layout(token_indices, num_experts, previous_event=previous_event,
                               async_finish=async_finish, allocate_on_comm_stream=allocate_on_comm_stream)
# NOTES: the CPU will wait for GPU's signal to arrive, so this is not compatible with CUDA graph
recv_x, recv_token_indices, recv_token_probs, num_recv_tokens_per_expert_list, handle, after_event_overlap = \
    buffer.dispatch(x, topk_idx=token_indices, topk_weights=token_probs,
                    num_tokens_per_rank=num_tokens_per_rank, num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
                    is_token_in_rank=is_token_in_rank, num_tokens_per_expert=num_tokens_per_expert,
                    previous_event=event, async_finish=async_finish, allocate_on_comm_stream=allocate_on_comm_stream)
```

`get_buffer` 是 DeepEP README 示例代码的原样搬运：用 `Buffer.get_dispatch_config(group.size())` 与 `get_combine_config` 的 `get_nvl_buffer_size_hint` / `get_rdma_buffer_size_hint` 算出两块 buffer 的大小，全局只建一个 `Buffer`。`set_deepep_num_sms` 把 `config.moe_flex_dispatcher_num_sms` 传给 `Buffer.set_num_sms`，不设时用 20（旧参数 `moe_deepep_num_sms` 已弃用）。dispatch 之后 `get_permuted_hidden_states_by_experts` 把收到的 `[recv_tokens, k]` 的 indices 转回 multihot（`_indices_to_multihot` 或 fused 版本）再 `permute` 成按本地专家连续——DeepEP normal kernel 送到的是"按来源 rank 排列、每 token 带 topk 信息"的布局，按专家的排列由框架完成。`combine` 调 `fused_combine` → `buffer.combine(x, handle)`，用 dispatch 留下的 handle。

`_DeepepManager` 对 probs 的 dtype 有硬要求：`DeepEP only supports float32 probs`，非 fp32 时告警并转换。

### 4. Megatron 三种 dispatcher 的对照

| dispatcher | 通信原语 | 每 rank 字节（dispatch 方向） | counts 交换 / host 同步 | CUDA Graph | 适用 |
|---|---|---|---|---|---|
| allgather | AG(TP×EP) + RS(TP×EP) | (n−1) × T × H × b，与 k 无关 | 不交换 counts<br/>`dispatch_postprocess` 有一次 DtoH 同步 | 不可捕获 `dispatch_postprocess` | 小 EP、k 接近 n |
| alltoall | A2A(EP) ×2（token、probs）+ AG(TP) / RS(TP) | (n−1)/n × T × k × H × b + TP 组的 all_gather | AG counts + DtoH 同步 | 不可捕获 A2A | 中等 EP，NCCL 即可 |
| flex / deepep | DeepEP dispatch / combine（TP×EP 一个组） | 同上，但跨节点按节点去重、可 FP8 | `get_dispatch_layout` + `notify_dispatch`（CPU 等计数器） | 不可捕获（normal kernel） | 大 EP、跨节点 |

Table: 三种 dispatcher 的对照

第三列的差别就是第二章第 2 节的算术；第四列的差别是第三章第 4 节的两次 α；第三行的实现就是第四章的 normal kernel。

### 5. vLLM 的 All2AllBackend 选项与 CudaCommunicator 的构造

vLLM v0.35.0 用 `--all2all-backend`（`ParallelConfig.all2all_backend`，`vllm/config/parallel.py`）选择 MoE 的通信实现，不再有环境变量形式。可选值：

- **auto**：默认。启动时换成具体的后端：开了 EP、没开弹性 EP，机器是 GB200 / GB300 / VR200，或由 vLLM 自己在单机上启动的 HGX B200 / B300，且权重是 BF16 / FP16、NVFP4 或 128×128 分块的 FP8（不带 LoRA）时，选 flashinfer_nvlink_one_sided；其余情况选 allgather_reducescatter
- **allgather_reducescatter**：dispatch 用 all_gatherv、combine 用 reduce_scatterv（AgRsAll2AllManager）
- **alltoall_batched**：用 all_to_all_single，token 只发给持有它的专家的 rank
- **deepep_high_throughput**：DeepEP normal kernel（DeepEPHTAll2AllManager）
- **deepep_low_latency**：DeepEP low-latency kernel（DeepEPLLAll2AllManager）
- **deepep_v2**：DeepEP 主干的 ElasticBuffer，底层是 NCCL GIN，要求 NCCL ≥ 2.30.4（DeepEPV2All2AllManager）
- **mori**：MoRI（ROCm 侧的 EP 库）；mori_high_throughput / mori_low_latency 已弃用
- **nixl_ep / mooncake_ep**：基于 NIXL、Mooncake 的 EP kernel（NixlEPAll2AllManager 支持弹性 EP）
- **moonep**：MoonEP，节点内 NVLink，带动态冗余专家
- **flashinfer_nvlink_two_sided / flashinfer_nvlink_one_sided**：FlashInfer 的 NVLink all-to-all，GB200 一类机器上可以跨主机（flashinfer_all2allv 是前者的临时别名）
- **naive / pplx**：已移除，`_resolve_all2all_backend` 里告警并回落到 allgather_reducescatter

`CudaCommunicator.__init__`（`vllm/distributed/device_communicators/cuda_communicator.py`）在 `use_all2all` 为真时按这个值实例化对应的 `*All2AllManager`（都在 `all2all.py`，基类 `All2AllManagerBase` 在 `base_device_communicator.py`），`dispatch_router_logits` / `dispatch` / `combine` 三个方法转发给它。与[《推理侧的通信》的「后端选择链与 PyNccl」一节](/inference-communication-custom-all-reduce-and-kv-transfer.html#四后端选择链与-pynccl)的 all_reduce 后端链不同，这里**没有运行时的 if 链**——一个进程只有一个 all2all manager，由配置决定。

### 6. vLLM 的三个 manager：dispatch 与 combine

**AgRsAll2AllManager**。`dispatch` 从 `get_forward_context().dp_metadata.get_chunk_sizes_across_dp_rank()` 拿到各 DP rank 的 token 数，在 DP 组（`is_sequence_parallel` 时 EP 组）上 `all_gatherv([hidden_states, topk_weights, topk_ids], dim=0, sizes=sizes)`——把所有 rank 的 token 和路由结果收齐，每个 rank 再从中挑属于本地专家的算；`combine` 用 `reduce_scatterv`。这就是第 1 节 Megatron `allgather` dispatcher 的思路，通信量与 $$k$$ 无关、随 EP 线性增长，但不需要任何外部库、不需要 NVSHMEM。`sizes` 来自 DP 元数据，说明它按 DP rank 而不是 EP rank 计量——vLLM 的 EP 组就是 DP × TP 展开的结果，同一 DP rank 的 TP 副本持有相同的 token。

**DeepEPHTAll2AllManager**。`_make_all2all_kwargs`：`num_nvl_bytes = VLLM_DEEPEP_BUFFER_SIZE_MB × 1 MB`（默认 1024 MB），跨节点且未设 `VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE` 时 `num_rdma_bytes` 同样大小、`num_qps_per_rank = num_sms // 2`（= channel 数，对应第四章的断言），否则 RDMA buffer 为 0、QP 数 1；`low_latency_mode=False`。`get_handle` 用这些参数从 `handle_cache` 取或建 `deep_ep.Buffer`；`set_num_sms` 只允许调小（buffer 按创建时的 SM 数分配）。基类把 `num_sms` 定为 20 并注释"This is the DeepEP default. Stick to it till we can establish reasonable defaults based on profiling"——三个项目（DeepEP、Megatron、vLLM）默认都是 20。真正的 dispatch / combine 不在 manager 里，而在 `vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ht.py` 的 `DeepEPHTPrepareAndFinalize`：`_do_dispatch` 先 `buffer.get_dispatch_layout(...)` 再 `buffer.dispatch(...)`（`async_finish` 在非 DBO 时为真），`finalize` 调 `buffer.combine`。

**DeepEPLLAll2AllManager**。`_make_all2all_kwargs(max_num_tokens_per_dp_rank, token_hidden_size, num_ep_ranks, num_global_experts, num_local_experts)`：`num_rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(...)`，`num_qps_per_rank = num_local_experts`（README 的要求），`low_latency_mode=True`、`allow_nvlink_for_low_latency_mode=True`、`allow_mnnvl=VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL`。`max_sms_used` 返回 0，注释"DeepEP LL uses RDMA so no SMs are used for communication"——这个值被 vLLM 的 DBO（dual batch overlap，`vllm/v1/worker/ubatch_utils.py` 的 `create_sm_control_context`）用来把 `VLLM_DBO_COMM_SMS` 收紧到通信真正需要的 SM 数，其余交给计算（DeepGEMM 的 `set_num_sms`）；HT 后端则通过 `set_num_sms` 被动态调整。`prepare_finalize/deepep_ll.py` 的 `DeepEPLLPrepareAndFinalize.prepare_async` 调 `buffer.low_latency_dispatch(a1, topk_ids, max_tokens_per_rank, num_experts, use_fp8=self.use_fp8_dispatch, round_scale=..., use_ue8m0=..., async_finish=False, return_recv_hook=True)`，返回 `(hook, receiver)` 两个可调用对象——恰好对应第五章的 send / recv 两阶段；`finalize` 调 `low_latency_combine(..., return_recv_hook=do_recv_hook)`。`use_fp8_dispatch` 由 `all2all_utils.py` 的 `maybe_make_prepare_finalize` 决定：量化配置是 FP8 且 block shape 等于 `DEEPEP_QUANT_BLOCK_SHAPE`（128）时为真，注释"We may want to use FP8 dispatch just to reduce data movement"——第二章第 1 节那一半字节数的账。`SUPPORTED_HIDDEN_SIZES = [2048, 2560, 3072, 4096, 5120, 6144, 7168, 8192]`，不在其中的 hidden 用 `maybe_roundup_layer_hidden_size` 向上取整（多传一点零）。

`all2all.py` 的 DeepEP manager 会传 `explicitly_destroy=True`，销毁时逐个 `handle.destroy()`——对应 DeepEP `Buffer` 文档里"析构函数里释放资源可能让 Python 的异常处理 hang"的提醒。

### 7. vLLM 里 EP 与 DP / TP 的组合，以及与 custom all-reduce 的分工

vLLM 里 MoE 的并行由三个量决定：`tensor_parallel_size`、`data_parallel_size`、`enable_expert_parallel`。EP 组是 DP × TP 的展开，专家按 `expert_placement_strategy`（`linear` / `round_robin`）放到 EP rank 上。`ParallelConfig` 的两个属性定义了组合关系：

```python title="ParallelConfig：use_sequence_parallel_moe"
# vllm/config/parallel.py
@property
def use_sequence_parallel_moe(self) -> bool:
    return (self.all2all_backend in ("allgather_reducescatter", "deepep_high_throughput", "deepep_low_latency",
                                     "deepep_v2", "flashinfer_nvlink_one_sided", "passthrough",
                                     "mori_high_throughput", "mori_low_latency", "mori", "nixl_ep", "mooncake_ep")
            and self.enable_expert_parallel and self.tensor_parallel_size > 1 and self.data_parallel_size > 1)

@property
def use_batched_dp_moe(self) -> bool:
    return (self.all2all_backend in ("deepep_low_latency", "nixl_ep", "mooncake_ep", "alltoall_batched")
            and self.enable_expert_parallel and self.data_parallel_size > 1)
```

第一个属性上方的注释解释了原因：TP > 1 且 DP > 1 时，同一 DP rank 的 TP 副本持有相同的 token，如果每个副本都把全部 token dispatch 出去，专家会重复计算、通信也重复；所以 MoE 的输入先做 sequence parallel（每个 TP 副本只负责 1/TP 的 token），dispatch 在 EP 组上做。第二个属性说 low-latency 路径按"batched"的方式组织 DP 的输入——每个 DP rank 的 token 数补齐到 `max_num_tokens`，对应 LL kernel 的 `num_max_dispatch_tokens_per_rank`。

与《推理侧的通信》里 custom all-reduce 的分工：一层里 attention 的 TP all_reduce 走 `CudaCommunicator.all_reduce` 的后端链（custom AR / symm mem / PyNccl），MoE 的 dispatch / combine 走 `all2all_manager`；两者用的是同一个 `CudaCommunicator`（`__init__` 里 `unique_name.split(":")[0] != "tp"` 决定是否建 custom AR，`use_all2all` 决定是否建 all2all manager），但互不替代。TP 的 all_reduce 是几十 KB 一次、节点内、归约；EP 的 all_to_all 是几 MB、跨节点、无归约但要重排，正好是[《集合通信原语与代价模型》的「总览：三个变量、两本账、一条曲线」一节](/collective-communication-primitives-and-cost-model.html#一总览三个变量两本账一条曲线)两本账的两端。EP 跨节点、TP 不跨节点，是这两种通信各自的拓扑要求决定的。

### 8. vLLM 的 EPLB

第一章说 all_to_all 的时间由最慢的 rank 决定，专家热点直接变成通信时间。vLLM 的 `vllm/distributed/eplb/`（`enable_eplb`、`EPLBConfig`：`window_size` 默认 1000 步、`step_interval` 默认 3000 步、`num_redundant_experts` 默认取满足整除的最小值、`use_async` 默认开）在运行时做专家重排：`eplb_state.py` 的 `EplbState` 维护 `global_expert_load_window`（形状 `[window_size, num_moe_layers, num_physical_experts]`），`policy/default.py` 里 `DefaultEplbPolicy` 的 `rebalance_experts`（及 `rebalance_experts_hierarchical`，参数里有 `num_nodes`——把同一组的专家尽量放在同一节点，与第二章的节点去重相配合）算出新的 physical → logical 映射，`rebalance_execute.py` 的 `rearrange_expert_weights_inplace` 在 rank 之间搬权重。对通信层它意味着两件事：dispatch 的 `topk_ids` 要经 `global_to_physical` 映射（`DeepEPLLPrepareAndFinalize._map_global_to_physical_ids`），以及热点专家有冗余副本后 `is_token_in_rank` 的分布更均匀。EPLB 的策略不在本系列范围内，只需知道它是第八章"负载不均"那一项在系统层面的解法。

## 八、测一测与比一比：排障与调优

### 1. 专家热点如何体现为通信时间

all_to_all 的完成时间是**最慢的那一对**决定的：某个 rank 收到的 token 数是平均值的 3 倍，它的接收、它的专家 GEMM、以及所有等它 combine 的 rank 都慢 3 倍。在 profiler 里这表现为 dispatch kernel 的时间方差大、不同 rank 的 kernel 时长不一致，以及 combine 之前一段空等。三种量化它的方法：

- **路由统计**。Megatron 的 `moe_utils.py` 有 `track_moe_metrics` / `save_to_aux_losses_tracker`，aux loss 本身就是负载均衡项；`get_dispatch_layout` 返回的 `num_tokens_per_expert` 与 `num_tokens_per_rank` 直接给出本 step 的分布，`max / mean` 就是"最慢 rank 比平均慢多少"的估计。
- **DeepEP 的诊断张量**。`low_latency_dispatch` 接受 `cumulative_local_expert_recv_stats`（`[num_local_experts]`，累计每个本地专家收到的 token 数，文档说"useful for online service EP load balance monitoring"）和 `dispatch_wait_recv_cost_stats`（`[num_ranks, num_ranks]`，累计等待每个来源 rank 数据到达的时钟周期，"useful for detecting and precisely localizing slow anomalies"）；`low_latency_combine` 有对应的 `combine_wait_recv_cost_stats`。第五章第 2 节看到 recv 阶段用 `clock64()` 计时并 `atomicAdd` 到这个张量——它是按来源 rank 分列的等待时间矩阵，哪一列持续偏大，那个 rank 就是慢的（专家热点、网卡降速、或者它自己在等别人）。这是[《nccl-tests、调优与排障》的「六类 hang」一节](/nccl-tests-tuning-and-debugging-hangs.html#2-六类-hang)里"各 rank 停在不同的步上"那一类问题在 MoE 里的专用工具。
- **vLLM 的 EPLB 日志**。`log_balancedness=True` 时按 `log_balancedness_interval` 打印负载均衡度。

热点的处理在通信层之外（aux loss、EPLB、冗余专家），但通信层能先判断"慢是因为不均还是因为链路"：如果 `num_tokens_per_rank` 均匀而某个 rank 仍慢，才去查它的网卡与拓扑（下一小节）。

### 2. DeepEP 的配置项

| 配置 | 位置 | 含义与影响 |
|---|---|---|
| `Buffer.num_sms` / `set_num_sms` | `deep_ep/buffer.py`<br/>Megatron `moe_flex_dispatcher_num_sms`（不设时 20）<br/>vLLM `DeepEPAll2AllManagerBase.num_sms`（20） | normal kernel 用的 SM 数，必须偶数<br/>每 2 个 SM 一个 channel<br/>太少跑不满链路，太多抢计算<br/>LL kernel 不受它控制 |
| `Config`（`get_dispatch_config` / `get_combine_config`） | `deep_ep/buffer.py` | 按 rank 数查表的 chunk / 队列深度；rank 数不在表里直接 assert<br/>README 建议在自己集群上跑 tests 调优 |
| `num_nvl_bytes` / `num_rdma_bytes` | `Buffer.__init__`<br/>vLLM `VLLM_DEEPEP_BUFFER_SIZE_MB`（默认 1024） | 两块对称 buffer 的大小<br/>normal 按 `get_*_buffer_size_hint` 算<br/>LL 按 `get_low_latency_rdma_size_hint` 算（与 max tokens、专家数成正比） |
| `num_qps_per_rank` | `Buffer.__init__` → `NVSHMEM_IBGDA_NUM_RC_PER_PE` | normal = channel 数（`num_sms / 2`）；LL = 本地专家数 |
| `num_max_dispatch_tokens_per_rank` | `low_latency_dispatch`<br/>vLLM `moe.max_num_tokens`<br/>README 建议 < 256 | LL 接收 buffer 的每来源 rank 槽位数；越大显存越多 |
| `allow_nvlink_for_low_latency_mode` | `Buffer.__init__` → `NVSHMEM_DISABLE_P2P` | LL 模式下节点内对端走 NVLink 直写；文档提醒它"与 hook 式重叠有些不兼容"，且 PCIe 连接会有内存序问题 |
| `use_fp8` / `round_scale` / `use_ue8m0` | `low_latency_dispatch` | FP8 dispatch 与 scale 格式；vLLM 按量化配置自动决定 |
| `expert_alignment` / `num_worst_tokens` | `Buffer.dispatch`（normal） | 每专家 token 数对齐；给出上限可免 CPU 同步（仅节点内） |

Table: DeepEP 的配置项

### 3. 环境变量：只列源码或 README 里能查到的

- **NVSHMEM**（由 DeepEP `Buffer.__init__` 设置或 README 提及）
  - `NVSHMEM_IB_ENABLE_IBGDA=1`：必须；GPU 发起 RDMA 的前提
  - `NVSHMEM_IBGDA_NUM_RC_PER_PE`：= `num_qps_per_rank`
  - `NVSHMEM_QP_DEPTH`：默认 1024（DeepEP 设）；要大于在飞 WR 数
  - `NVSHMEM_DISABLE_P2P`：LL 模式下 0 / 1 由 `allow_nvlink_for_low_latency_mode` 决定
  - `NVSHMEM_MAX_TEAMS=7`、`NVSHMEM_DISABLE_NVLS=1`、`NVSHMEM_CUMEM_GRANULARITY=2^29`、`NVSHMEM_DISABLE_MNNVL=1`（非 MNNVL）
  - `NVSHMEM_IB_SL`：README：用 IB 的 Virtual Lane 隔离 normal / low-latency / 其他流量
- **DeepEP 构建**
  - `NVSHMEM_DIR`：未设则禁用所有 internode 与 low-latency 功能
  - `DISABLE_SM90_FEATURES`、`TORCH_CUDA_ARCH_LIST`、`DISABLE_AGGRESSIVE_PTX_INSTRS`（README：`ld.global.nc.L1::no_allocate` 读 volatile 数据是 Hopper 上验证过的未定义行为用法，别的平台出错时关掉）
- **NVIDIA 驱动**（`third-party/README.md`）
  - `NVreg_EnableStreamMemOPs=1 NVreg_RegistryDwords="PeerMappingOverride=1;"`：传统 IBGDA；或装 GDRCopy + gdrdrv 走 CPU-assisted
- **vLLM**：`--all2all-backend`、`VLLM_DEEPEP_BUFFER_SIZE_MB`、`VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE`、`VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL`
- **Megatron**：`--moe-token-dispatcher-type {allgather,alltoall,flex}`、`--moe-flex-dispatcher-backend {deepep,deepepv2,hybridep,ncclep}`、`--moe-flex-dispatcher-num-sms`、`--moe-router-dtype fp32`（DeepEP 要求 fp32 probs）
- **NCCL**（走 `all_to_all_single` 时）：`NCCL_P2P_NET_CHUNKSIZE`（默认 128 KB）、`NCCL_P2P_LL_THRESHOLD`（默认 16 KB）、以及[《nccl-tests、调优与排障》的「调优参数：按作用层分类」一节](/nccl-tests-tuning-and-debugging-hangs.html#五调优参数按作用层分类)的 `NCCL_IB_*` / `NCCL_NET_GDR_LEVEL`

[《推理侧的通信》的「看一看：KVConnector 与传输层」一节](/inference-communication-custom-all-reduce-and-kv-transfer.html#七看一看kvconnector-与传输层)提过：vLLM 的 NixlConnector 注释解释它限制 UCX 线程数是因为"每个线程通过 DevX 分配 UAR（doorbell 页），过多会耗尽网卡的 UAR 空间，导致同机的 NVSHMEM（DeepEP）初始化失败"。IBGDA 的每条 QP 也要 doorbell 页——PD 分离与 EP 同机部署时，KV 传输和 MoE 通信在网卡资源上是竞争关系，`num_qps_per_rank × 对端数` 是要算的。

### 4. 检查清单

**MoE 层通信慢（prefill / 训练）**：

1. 算理论值：`moe_a2a_model.py` 给出网卡与 NVLink 的字节与时间；profiler 里 dispatch + combine 的时间与之比
   - 接近 → 带宽账，看第 2 步；差几倍 → 看第 3、4 步
2. 网卡是否被跑满：`nvidia-smi topo -mp` 确认每 GPU 一张网卡且亲和正确（[《硬件互联》的「读拓扑：nvidia-smi topo -m、lspci -tv 与 topo -mp」一节](/hardware-interconnect-pcie-nvlink-and-topology.html#五读拓扑nvidia-smi-topo--mlspci--tv-与-topo--mp)）；`ib_write_bw --use_cuda` 的数字是上限（[《RDMA 与 GPUDirect》的「测一测与比一比：诊断工具」一节](/rdma-and-gpudirect.html#十测一测与比一比诊断工具)）；DeepEP internode 的官方数字 43～58 GB/s 是 CX7 400G 上的参照
3. 负载：`num_tokens_per_rank` 的 max / mean；`dispatch_wait_recv_cost_stats` 哪一列大
4. 实现：allgather dispatcher 在大 EP 上多 n/k 倍字节；alltoall dispatcher 每层多一次 counts 交换 + 同步；flex/deepep 是否真的启用（`moe_flex_dispatcher_backend`、`fused_dispatch` 非 None）
5. DeepEP 的 SM 数：`num_sms` 太小时 NVLink / 网卡跑不满；对照 README 的 SM 数与带宽
6. 网络：adaptive routing 的设置（`get_buffer` 注释要求关）；`NVSHMEM_IB_SL` 隔离流量；RoCE 上的 PFC / ECN（[《RDMA 与 GPUDirect》的「链路层：InfiniBand 与 RoCE v2」一节](/rdma-and-gpudirect.html#七链路层infiniband-与-roce-v2)）

**decode 的 MoE 通信慢**：

1. 走的是哪套 kernel：vLLM `--all2all-backend` 是否 `deepep_low_latency`（默认的 `auto` 不会选它）；`allgather_reducescatter` 在 EP > 8 时字节多 n/k 倍
2. IBGDA 是否生效：`NVSHMEM_IB_ENABLE_IBGDA=1`；驱动 `PeerMappingOverride` 或 gdrdrv；初始化失败时 `Buffer.__init__` 的 `assert is_available`
3. 理论值：EP=64、128 token 时网卡字节项本身就是 130～260 µs（第二章），不要期待几十微秒
4. 与 README 对照：同形状下 dispatch / combine 应在官方数字的量级；差一倍以上查 QP 数（= 本地专家数）、NVLink 对端是否走了 RDMA（`allow_nvlink_for_low_latency_mode`）、hook 是否被立刻调用（没有重叠）
5. CUDA Graph：LL 路径可捕获；如果整层退出了 graph，查是否有 host 同步（counts、`.tolist()`、`.item()`）
6. hidden 是否在 `SUPPORTED_HIDDEN_SIZES` 里，不在则 round up 多传零

**hang**：

- `all_to_all_single` 的 `input_split_sizes` / `output_split_sizes` 不互为转置 → [《nccl-tests、调优与排障》的「Flight Recorder：记录什么、怎么开、怎么 dump」一节](/nccl-tests-tuning-and-debugging-hangs.html#4-flight-recorder记录什么怎么开怎么-dump)能指出卡在哪次调用，但它只记输入、输出的总形状，看不到每个对端的 split；要在调用前把两个 split 列表打印出来，跨 rank 对照
- DeepEP "CPU recv timeout" / "timeout (dispatch CPU)"（`NUM_CPU_TIMEOUT_SECS`）→ 某个 rank 没进 dispatch，或 notify 的写没到达（网卡 / QP 问题）
- LL recv 阶段永远等不到 count → 注意 send 阶段对每一个 (目标 rank, 专家) 都会发计数，一个 token 都没有时发的是 -1，所以"等不到"只可能是对端没执行 send 阶段、或 RDMA 未完成；查对端是否卡在 `nvshmemi_ibgda_quiet`、网卡计数器与 QP 状态
- 两块 LL buffer 被第三个结果占用（文档："cannot hold more than 2 low-latency kernels' result tensors"）

## 九、本文小结

### 1. 要点回顾

| 主题 | 要点 |
|---|---|
| MoE 的通信形态 | 每层两次 all_to_all 形状的通信（dispatch、combine 互为转置）<br/>矩阵由路由决定、每步不同<br/>最慢的 rank 决定时间 |
| 字节数 | 每 token k 份拷贝 × (H × dtype + scale)：hidden 7168、top-8 时 FP8 dispatch 59 KB、BF16 combine 115 KB |
| 跨节点比例 | 均匀路由 1 − 1/N<br/>平坦 a2a 每 token k(1 − 1/N) 份走网卡<br/>按节点去重 N(1 − (1 − 1/N)^k)(1 − 1/N) 份<br/>DeepSeek-V3 的 4 节点 group routing 把 EP=64 的 7 份压到约 3.2 份 |
| α-β 模型 | 一轮 n − 1 条并发流<br/>T ≈ α + max(B<sub>NIC</sub> / β<sub>NIC</sub>, B<sub>NVL</sub> / β<sub>NVL</sub>)<br/>变长 split 多一次 counts 交换 + host 同步<br/>decode 多一项 α<sub>issue</sub> × 条数 |
| 核心问题（EP=64） | prefill 一层 5.6～12.5 ms（取决于去重），网卡是瓶颈<br/>decode 一层理论 429 µs，README 487 µs，其中 3/4 是字节、约 40～60 µs 是 α<br/>low-latency 的 dispatch 逐份直写 1024 条 / 173 µs ≈ 6 条/µs，要靠 GPU 自己发起 |
| NCCL 路径 | `ncclAlltoAll` 只有等长版本，`taskAppend` 展开成 n 对 send/recv<br/>单节点对称窗口下可走 copy engine<br/>PyTorch 等长 → `ncclAlltoAll`，变长 → send/recv group<br/>变长要先交换 counts + D2H 同步，不可捕获<br/>按对端合并后每方向约 224 次网络发送，都经 proxy |
| Megatron | allgather（字节与 k 无关，小 EP 可用）<br/>alltoall（默认，A2A(EP) + AG(TP)，`cuda_sync_point`）<br/>flex + `_DeepepManager`（TP×EP 一个组，`fused_dispatch` / `fused_combine`） |
| DeepEP Buffer | NVL buffer：`cudaMalloc` + cudaIpc + 指针表<br/>RDMA buffer：`nvshmem_align` 对称堆<br/>normal 模式 PE = 同号 GPU 的 RDMA 组<br/>`NVSHMEM_IB_ENABLE_IBGDA=1`、`NUM_RC_PER_PE` = QP 数 |
| normal kernel | `get_dispatch_layout` → `notify_dispatch`（CPU 等 pinned 计数器）→ `dispatch`<br/>每 2 SM 一个 channel、head/tail 队列<br/>internode 五种 warp 角色，RDMA 到同号 GPU 再 NVLink 转发<br/>combine 在转发点先归约 |
| low-latency kernel | worst-case 接收槽位、计数随数据原子加、无 host 同步、可捕获<br/>send / recv 两阶段，`return_recv_hook` 让 RDMA 在无 kernel 运行时进行<br/>FP8 转换在 kernel 内<br/>输出直接按本地专家分组 |
| GPU 发起的通信 | `ibgda_device.cuh`：warp 写 WQE → 更新 DBR → 敲 doorbell（映射进 GPU 地址空间的网卡寄存器）<br/>拿掉 proxy 的通知延迟、CPU 软件路径与串行化；留下硬件 α |
| NCCL 的 GIN | `nccl_device/` 设备端 API：`ncclDevCommCreate`、`gin.h` 的 put + signal、`ll_a2a.h`<br/>GDAKI（DOCA GPUNetIO）与 proxy 两种后端<br/>`nccl_ep`、DeepEP v2 建在它上面 |
| 对称内存一般化 | PyTorch NVSHMEM 后端的 `all_to_all_vdev` / `_2d` / `_2d_offset`：splits 在设备端，一个 kernel 交换 counts，get 拉数据 |
| vLLM | `--all2all-backend`：`auto`（默认，按硬件选 `flashinfer_nvlink_one_sided` 或 `allgather_reducescatter`）/ `deepep_high_throughput` / `deepep_low_latency` / `deepep_v2` / `nixl_ep` / `mori` 等<br/>EP = DP × TP<br/>`use_sequence_parallel_moe`<br/>LL 的 prepare 返回 (hook, receiver)<br/>FP8 dispatch 按量化配置<br/>EPLB |
| 排障 | 先算字节（网卡 vs NVLink），再看负载（`num_tokens_per_rank`、`*_wait_recv_cost_stats`），再看实现与 IBGDA 是否生效 |

Table: 要点回顾

### 2. 本篇涉及的源码与工具位置

| 内容 | 位置 |
|---|---|
| NCCL all_to_all | NCCL 2.32.3 `src/nccl.h.in`：`ncclAlltoAll`<br/>`src/collectives.cc`：`ncclAlltoAll`<br/>`src/enqueue/enqueue.cc`：`taskAppend`（展开为 `p2pTaskAppend`）、`scheduleP2pTasksToPlan`、`NCCL_P2P_LL_THRESHOLD`<br/>`src/init.cc`：`ncclP2pSchedule`、`NCCL_P2P_NET_CHUNKSIZE`<br/>`src/ce_coll.cc`：`ncclCeImplemented`、`ncclLaunchCeColl`<br/>`src/device/sendrecv.h` |
| NCCL GIN | `src/include/nccl_device/`：`gin.h`、`ll_a2a.h`、`net_device.h`（`NCCL_NET_DEVICE_GIN_PROXY` / `GIN_GDAKI`）、`README.md`<br/>`src/dev_runtime.cc`：`ncclDevCommCreate`<br/>`src/gin/gin_host.cc`：`NCCL_GIN_ENABLE`<br/>`src/gin/gin_host_proxy.cc`<br/>`src/transport/net_ib/gin.cc`：`NCCL_GIN_TYPE`<br/>`src/transport/net_ib/gdaki/gin_host_gdaki.cc`<br/>`contrib/nccl_ep` |
| nccl-tests | `src/alltoall.cu`：`AlltoAllGetBw`（busbw 系数 $$(n-1)/n$$），有 `ncclAlltoAll` 时用它，否则 send/recv group |
| PyTorch all_to_all | `torch/distributed/distributed_c10d.py`：`all_to_all_single`、`all_to_all`<br/>`torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCLBackend.cpp`：`alltoall_base`、`alltoall`<br/>`torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.cpp`：`allToAllSingleImpl`、`all_to_all_v_single`、`all_to_all` |
| PyTorch 对称内存 a2a | `torch/csrc/distributed/c10d/symm_mem/nvshmem_extension.cu`：`all_to_all_vdev`、`all_to_all_vdev_2d`、`all_to_all_vdev_2d_offset`、`exchangeSplitAndOffset`、`allToAllV`、`get_a2a_nblocks`<br/>`SymmetricMemory.cpp`（schema）<br/>`NVSHMEMSymmetricMemory.cpp`<br/>`torch/distributed/_symmetric_memory/__init__.py`：`set_backend`、Meta 实现<br/>`test/distributed/test_nvshmem.py`：`test_all_to_all_vdev` |
| Megatron dispatcher | `megatron/core/transformer/moe/token_dispatcher.py`：`MoETokenDispatcher`、`MoEAllGatherTokenDispatcher`、`MoEAlltoAllTokenDispatcher`（`preprocess`、`cuda_sync_point`、`_maybe_dtoh_and_synchronize`）、`MoEFlexTokenDispatcher`（`_initialize_metadata`）、`_DeepepManager`、`_DeepepV2Manager`、`_HybridEPManager`、`_NCCLEPManager`<br/>`moe_layer.py`（按 `moe_token_dispatcher_type` 选择）<br/>`transformer_config.py`：`moe_token_dispatcher_type`、`moe_flex_dispatcher_backend`、`moe_flex_dispatcher_num_sms` |
| Megatron DeepEP 封装 | `megatron/core/transformer/moe/fused_a2a.py`：`get_buffer`、`get_hidden_bytes`、`FusedDispatch`、`FusedCombine`、`set_deepep_num_sms`、`HybridEPDispatch`<br/>`moe_utils.py`：`permute`、`unpermute`、`sort_chunks_by_idxs`、`get_capacity`、`pad_routing_map`、`track_moe_metrics`<br/>`megatron/core/tensor_parallel/mappings.py`：`_AllToAll`、`all_to_all` |
| DeepEP Python | `deep_ep/buffer.py`：`Buffer.__init__`（NVSHMEM 环境变量）、`set_num_sms`、`get_dispatch_config` / `get_combine_config`、`get_low_latency_rdma_size_hint`、`get_dispatch_layout`、`dispatch`、`combine`、`internode_dispatch` / `internode_combine`、`low_latency_dispatch`、`low_latency_combine`、`clean_low_latency_buffer`、`get_next_low_latency_combine_buffer`、`get_comm_stream`；`deep_ep/utils.py`：`check_nvlink_connections`、`EventOverlap` |
| DeepEP host | `csrc/deep_ep.cpp`：`Buffer::Buffer`（`cudaMalloc` + `cudaIpcGetMemHandle`、pinned 计数器）、`Buffer::sync`（`cudaIpcOpenMemHandle`、`internode::init` / `alloc`）、`intranode_dispatch` / `internode_dispatch`（CPU 等 `moe_recv_counter`，`NUM_CPU_TIMEOUT_SECS`）、`low_latency_dispatch` / `low_latency_combine`（`phases`、`recv_hook`）；`csrc/config.hpp`：`Config`、`get_nvl_buffer_size_hint` / `get_rdma_buffer_size_hint`、`LowLatencyBuffer`、`LowLatencyLayout`、`get_low_latency_rdma_size_hint` |
| DeepEP kernel | `csrc/kernels/configs.cuh`：`NUM_MAX_NVL_PEERS`、`NUM_MAX_RDMA_PEERS`、`LOW_LATENCY_SEND_PHASE` / `RECV_PHASE`<br/>`layout.cu`：`get_dispatch_layout`<br/>`intranode.cu`：`notify_dispatch`、`dispatch`、`combine`、`barrier_block`<br/>`internode.cu`：`dispatch`（`WarpRole::kRDMASender` / `kRDMASenderCoordinator` / `kRDMAAndNVLForwarder` / `kForwarderCoordinator` / `kNVLReceivers`）、`combine`（`kNVLSender` / `kNVLAndRDMAForwarder` / `kRDMAReceiver` / `kCoordinator`）、`SymBuffer` / `AsymBuffer`<br/>`internode_ll.cu`：`dispatch<kUseFP8, kUseUE8M0, kHidden>`、`combine<kUseLogFMT, ...>`、`clean_low_latency_buffer`、`logfmt_encode`<br/>`runtime.cu`：`internode::init`（`nvshmemx_init_attr`）、`alloc`（`nvshmem_align`）、`barrier` |
| IBGDA | `csrc/kernels/ibgda_device.cuh`：`ibgda_get_rc`、`ibgda_reserve_wqe_slots`、`ibgda_write_rdma_write_wqe`、`ibgda_write_rdma_write_inl_wqe`、`ibgda_write_amo_add_wqe`、`ibgda_update_dbr`、`ibgda_ring_db`、`ibgda_post_send`、`ibgda_submit_requests`、`nvshmemi_ibgda_put_nbi_warp`、`nvshmemi_ibgda_amo_nonfetch_add`、`nvshmemi_ibgda_rma_p`、`ibgda_poll_cq`、`nvshmemi_ibgda_quiet` |
| DeepEP 文档 | `README.md`：性能表（H800 + CX7，官方数字）、Network configurations（`NVSHMEM_IB_SL`、adaptive routing）、示例代码、Undefined-behavior PTX usage；`third-party/README.md`：NVSHMEM 3.3.9+、IBGDA 的两种启用方式 |
| vLLM all2all | `vllm/config/parallel.py`：`All2AllBackend`、`_resolve_all2all_backend`、`ParallelConfig.all2all_backend`、`use_sequence_parallel_moe`、`use_batched_dp_moe`、`enable_eplb` / `EPLBConfig`<br/>`vllm/distributed/device_communicators/cuda_communicator.py`：`CudaCommunicator.__init__`（按后端建 manager）、`dispatch_router_logits` / `dispatch` / `combine`<br/>`all2all.py`：`AgRsAll2AllManager`、`DeepEPAll2AllManagerBase`、`DeepEPHTAll2AllManager`、`DeepEPLLAll2AllManager`、`NixlEPAll2AllManager`、`FlashInferNVLinkTwoSidedManager` / `OneSidedManager`、`MoriAll2AllManager`<br/>`base_device_communicator.py`：`All2AllManagerBase`<br/>`vllm/envs.py`：`VLLM_DEEPEP_BUFFER_SIZE_MB`、`VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE`、`VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL` |
| vLLM prepare / finalize | `vllm/model_executor/layers/fused_moe/all2all_utils.py`：`maybe_make_prepare_finalize`（`use_fp8_dispatch` 的判定）<br/>`prepare_finalize/deepep_ht.py`：`DeepEPHTPrepareAndFinalize._do_dispatch` / `prepare` / `finalize`<br/>`prepare_finalize/deepep_ll.py`：`DeepEPLLPrepareAndFinalize`（`SUPPORTED_HIDDEN_SIZES`、`prepare_async`、`_receiver`、`finalize_async`）<br/>`prepare_finalize/naive_dp_ep.py`、`nixl_ep.py`、`flashinfer_nvlink_*.py` |
| vLLM EPLB | `vllm/distributed/eplb/eplb_state.py`：`EplbState`、`EplbStats`<br/>`policy/default.py`：`DefaultEplbPolicy.rebalance_experts`、`rebalance_experts_hierarchical`<br/>`rebalance_execute.py`：`rearrange_expert_weights_inplace` |
| 工具 | nccl-tests `alltoall_perf`<br/>`ib_write_bw --use_cuda`（《RDMA 与 GPUDirect》）<br/>`nvidia-smi topo -mp`（《硬件互联》）<br/>torch profiler<br/>comm-probe `moe_a2a_model.py`、`a2a_bench.py`（下） |

Table: 本篇涉及的源码与工具位置

### 3. comm-probe 本篇增量：moe_a2a_model.py 与 a2a_bench.py

**`moe_a2a_model.py`** 把《集合通信原语与代价模型》的 `cost_model.py` 扩展到 all_to_all。输入模型形状（hidden、top-k、group-limited routing 的节点数）、EP 规模与每节点卡数、dtype、两条链路的 β 与 α，输出 prefill（按 DeepEP normal kernel 的节点去重建模）与 decode（按 low-latency 的平坦 all_to_all 建模）下每 rank 的字节数、网卡与 NVLink 各自的时间、dispatch / combine / 一层的理论时间、NCCL 路径多付的 counts 交换与同步，并在默认形状下把 DeepEP README 的官方 decode 数字并排列出、反推 `alpha_eff`。它不需要 GPU。

```python title="comm-probe/moe_a2a_model.py"
#!/usr/bin/env python3
"""comm-probe / moe_a2a_model.py -- alpha-beta model for one MoE layer's dispatch + combine.

Per rank, uniform routing:
  copies_out      = T * k                    (token-copies leaving the rank, one per selected expert)
  bytes_dispatch  = copies * (H * b_d + scales)     bytes_combine = copies * H * b_c
  flat a2a (NCCL, DeepEP low-latency): NIC copies = k * (1 - 1/nodes)
  node-dedup (DeepEP normal kernel: one RDMA copy per destination node, NVLink forward inside):
                                       NIC copies = E[distinct remote nodes] = G*(1-(1-1/G)^k)*(1-1/nodes),
                                       G = nodes, or --groups for group-limited routing
  T_one_way = alpha_step + max(NIC bytes / beta_nic, NVLink bytes / beta_nvl)   (links run in parallel)
  NCCL path adds a count-exchange collective + a D2H sync before each data all_to_all.
All numbers are theoretical lower bounds / typical orders of magnitude, not measurements.
"""
import argparse

# DeepEP v1.2.1 README, low-latency kernels, H800 + CX7 400 Gb/s, 128 tokens, hidden 7168, top-8,
# FP8 dispatch / BF16 combine. Official numbers, quoted only to back out alpha_eff.
DEEPEP_README_LL_US = {8: (77, 114), 16: (118, 195), 32: (155, 273), 64: (173, 314)}

def nic_copies(k, nodes, dedup, groups):
    if nodes == 1:
        return 0.0
    if not dedup:
        return k * (1.0 - 1.0 / nodes)
    G = min(groups or nodes, nodes)
    return G * (1.0 - (1.0 - 1.0 / G) ** k) * (1.0 - 1.0 / nodes)

def one_way(T, k, per_copy, ep, ppn, beta_nvl, beta_nic, alpha, dedup, groups):
    nodes = max(ep // ppn, 1)
    nvl_bytes = T * k * per_copy                       # every copy crosses NVLink at least once (forwarding or direct)
    nic_bytes = T * nic_copies(k, nodes, dedup, groups) * per_copy
    t_nic, t_nvl = nic_bytes / beta_nic, nvl_bytes / beta_nvl
    return alpha + max(t_nic, t_nvl), nic_bytes, t_nic, t_nvl

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ep", type=int, nargs="+", default=[8, 16, 64])
    p.add_argument("--ppn", type=int, default=8, help="ranks per node (NVLink domain)")
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--groups", type=int, default=None, help="group-limited routing: max nodes per token")
    p.add_argument("--prefill-tokens", type=int, default=4096)
    p.add_argument("--decode-tokens", type=int, default=128)
    p.add_argument("--dispatch-bytes", type=float, default=1.0, help="bytes/elem for dispatch (1 = FP8)")
    p.add_argument("--combine-bytes", type=float, default=2.0, help="bytes/elem for combine (2 = BF16)")
    p.add_argument("--beta-nvl", type=float, default=150.0, help="per-GPU NVLink egress actually usable, GB/s")
    p.add_argument("--beta-nic", type=float, default=50.0, help="per-GPU NIC unidirectional, GB/s (NDR 400G)")
    p.add_argument("--alpha-intra", type=float, default=5.0, help="one a2a step inside a node, us")
    p.add_argument("--alpha-inter", type=float, default=20.0, help="one a2a step across nodes, us")
    p.add_argument("--alpha-sync", type=float, default=30.0,
                   help="NCCL path: count-exchange collective + D2H/host sync before the data a2a, us")
    p.add_argument("--no-dedup-prefill", action="store_true", help="model prefill as flat a2a instead of DeepEP normal")
    a = p.parse_args()

    scales = a.hidden // 128 * 4 if a.dispatch_bytes < 2 else 0     # DeepEP: one fp32 scale per 128 channels
    per_copy_d = a.hidden * a.dispatch_bytes + scales
    per_copy_c = a.hidden * a.combine_bytes
    beta_nvl, beta_nic = a.beta_nvl * 1e9, a.beta_nic * 1e9
    print(f"hidden={a.hidden} topk={a.topk} groups={a.groups or '-'} dispatch={per_copy_d:.0f} B/copy "
          f"combine={per_copy_c:.0f} B/copy beta_nvl={a.beta_nvl} GB/s beta_nic={a.beta_nic} GB/s")

    phases = (("prefill/normal", a.prefill_tokens, not a.no_dedup_prefill), ("decode/low-latency", a.decode_tokens, False))
    for name, T, dedup in phases:
        print(f"\n[{name}] {T} tokens/rank -> {T * a.topk} token-copies/rank per direction, "
              f"node-dedup={'on' if dedup else 'off'}")
        print(f"{'EP':>4} {'nodes':>5} {'NICcp':>6} {'disp MB':>8} {'NIC MB':>7} {'NIC us':>8} {'NVL us':>8} "
              f"{'dispatch':>9} {'combine':>9} {'layer':>8} {'nccl+cnt':>9} {'readme d/c':>11} {'alpha_eff':>9}")
        for ep in a.ep:
            nodes = max(ep // a.ppn, 1)
            alpha = (a.alpha_inter if nodes > 1 else a.alpha_intra) * 1e-6
            td, nicb, tnic, tnvl = one_way(T, a.topk, per_copy_d, ep, a.ppn, beta_nvl, beta_nic, alpha, dedup, a.groups)
            tc, _, _, _ = one_way(T, a.topk, per_copy_c, ep, a.ppn, beta_nvl, beta_nic, alpha, dedup, a.groups)
            layer = td + tc
            nccl = layer + 2 * (alpha + a.alpha_sync * 1e-6)
            readme, aeff = "-", "-"
            if (name.startswith("decode") and ep in DEEPEP_README_LL_US and a.hidden == 7168 and a.topk == 8
                    and a.dispatch_bytes == 1.0 and a.combine_bytes == 2.0 and T == 128 and a.ppn == 8):
                rd, rc = DEEPEP_README_LL_US[ep]
                readme = f"{rd}/{rc}"
                # README latency minus the pure byte term = everything the model lumps into alpha
                aeff = f"{rd - (td - alpha) * 1e6:.0f}/{rc - (tc - alpha) * 1e6:.0f}"
            print(f"{ep:>4} {nodes:>5} {nic_copies(a.topk, nodes, dedup, a.groups):>6.2f} "
                  f"{T * a.topk * per_copy_d / 1e6:>8.1f} {nicb / 1e6:>7.1f} {tnic * 1e6:>8.1f} {tnvl * 1e6:>8.1f} "
                  f"{td * 1e6:>9.1f} {tc * 1e6:>9.1f} {layer * 1e6:>8.1f} {nccl * 1e6:>9.1f} {readme:>11} {aeff:>9}")
    print("\nunits: us. NICcp = RDMA copies per token; 'layer' = dispatch + combine, each = alpha + max(NIC, NVLink) "
          "byte term; 'nccl+cnt' adds a count exchange + host sync per direction; 'alpha_eff' = README latency - byte term.")

if __name__ == "__main__":
    main()
```

默认参数下的输出（DeepSeek-V3 形状；β_NVL 150 GB/s、β_NIC 50 GB/s、α 节点内 5 µs / 跨节点 20 µs、counts 交换加同步 30 µs——全部是模型的输入假设，不是实测；注意它们与第九章从 README 的实测时间反推出的 α_eff（dispatch 27–42 µs、combine 16–57 µs）是两个不同的量，后者已经把 kernel 内的同步与排队都算进去了）：

```text title="moe_a2a_model.py 默认参数下的输出"
$ python3 moe_a2a_model.py
hidden=7168 topk=8 groups=- dispatch=7392 B/copy combine=14336 B/copy beta_nvl=150.0 GB/s beta_nic=50.0 GB/s

[prefill/normal] 4096 tokens/rank -> 32768 token-copies/rank per direction, node-dedup=on
  EP nodes  NICcp  disp MB  NIC MB   NIC us   NVL us  dispatch   combine    layer  nccl+cnt  readme d/c alpha_eff
   8     1   0.00    242.2     0.0      0.0   1614.8    1619.8    3136.7   4756.6    4826.6           -         -
  16     2   1.00    242.2    30.2    603.2   1614.8    1634.8    3151.7   4786.6    4886.6           -         -
  64     8   4.59    242.2   139.1   2782.4   1614.8    2802.4    5416.1   8218.4    8318.4           -         -

[decode/low-latency] 128 tokens/rank -> 1024 token-copies/rank per direction, node-dedup=off
  EP nodes  NICcp  disp MB  NIC MB   NIC us   NVL us  dispatch   combine    layer  nccl+cnt  readme d/c alpha_eff
   8     1   0.00      7.6     0.0      0.0     50.5      55.5     102.9    158.3     228.3      77/114     27/16
  16     2   4.00      7.6     3.8     75.7     50.5      95.7     166.8    262.5     362.5     118/195     42/48
  64     8   7.00      7.6     6.6    132.5     50.5     152.5     276.9    429.4     529.4     173/314     41/57

$ python3 moe_a2a_model.py --ep 64 --groups 4          # DeepSeek-V3 的 4 节点 group-limited routing
[prefill/normal] ...
  64     8   3.15    242.2    95.4   1907.3   1614.8    1927.3    3718.9   5646.2    5746.2           -         -

$ python3 moe_a2a_model.py --ep 64 --no-dedup-prefill   # 平坦 all_to_all（NCCL 路径）的 prefill
[prefill/normal] ...
  64     8   7.00    242.2   211.9   4238.9   1614.8    4258.9    8240.8  12499.7   12599.7           -         -
```

读法。prefill 三行：EP=8 只有 NVLink，1.6 ms 对应 README intranode 153 GB/s 的量级；EP=16 只有一个远端节点，去重后每 token 网卡上只走 1 份，网卡时间反而小于 NVLink，瓶颈仍在 NVLink——这就是"节点内不是免费的"（[《集合通信原语与代价模型》的「一次训练迭代的通信账」一节](/collective-communication-primitives-and-cost-model.html#2-一次训练迭代的通信账)）在 MoE 上的版本；EP=64 网卡 2.8 ms 成为瓶颈，group routing 再压到 1.9 ms，平坦算法则是 4.2 ms。decode 三行的 `alpha_eff` 列是 README 官方延迟减去模型的字节项：dispatch 27～42 µs、combine 16～57 µs，EP=8 只走 NVLink 时最小，跨节点之后在 40～60 µs——这就是 IBGDA 路径上剩下的、模型归入 α 的全部固定开销（kernel 启动、WQE 与 doorbell、网卡与交换机、对端轮询）。如果换成 NCCL 路径，`nccl+cnt` 列多出的 100 µs 是 counts 交换与同步，而 proxy 的发起速率还没有算进去。第二个命令是 DeepSeek-V3 的设计点；第三个命令说明按节点去重值多少：EP=64 时一层少 4.3 ms。

**`a2a_bench.py`** 是用 `torch.distributed.all_to_all_single` 做 MoE dispatch 替身的最小 benchmark：对每个 token 数，分别测等长 split（走 `ncclAlltoAll`）、变长 split 但 splits 已知（只有数据 all_to_all）、以及框架真正要付的两步（counts all_to_all + `.tolist()` 同步 + 数据 all_to_all）。`--skew` 把一部分拷贝多路由到 rank 0，模拟专家热点。与 `moe_a2a_model.py` 的 `nccl+cnt` 列和 nccl-tests `alltoall_perf` 对照。

```python title="comm-probe/a2a_bench.py"
#!/usr/bin/env python3
"""comm-probe / a2a_bench.py -- torch.distributed.all_to_all_single as a MoE dispatch stand-in.

torchrun --nproc_per_node 8 a2a_bench.py --tokens 128 4096 --hidden 7168 --topk 8
Measures, per (tokens, hidden, topk):
  equal      : fixed split, one all_to_all_single            (ncclAlltoAll since NCCL 2.28, else send/recv group)
  v_only     : variable split, splits known                  (data all_to_all only; PyTorch expands to send/recv)
  v_2step    : counts all_to_all + D2H sync + data all_to_all (what a framework must do every layer)
Compare with moe_a2a_model.py (theory) and nccl-tests alltoall_perf (fixed split).
"""
import argparse, os, torch, torch.distributed as dist

def bench(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(); dist.barrier()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000 / iters                      # us / call

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="+", default=[128, 4096])
    ap.add_argument("--hidden", type=int, default=7168)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp8"])
    ap.add_argument("--skew", type=float, default=0.0,
                    help="route this extra fraction of copies to rank 0 (hot expert); 0 = uniform")
    a = ap.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float8_e4m3fn
    esize = torch.tensor([], dtype=dtype).element_size()
    if rank == 0:
        print(f"world={world} hidden={a.hidden} topk={a.topk} dtype={a.dtype} skew={a.skew}")
        print(f"{'tokens':>6} {'MB/rank':>8} {'equal_us':>9} {'v_only_us':>10} {'v_2step_us':>11} {'algbw GB/s':>11}")
    for T in a.tokens:
        copies = T * a.topk                                       # token-copies leaving this rank
        base = copies // world
        counts = torch.full((world,), base, dtype=torch.int64, device="cuda")
        counts[0] += int(copies * a.skew)                          # hot expert on rank 0
        counts[-1] = max(0, counts[-1] - int(copies * a.skew))
        in_splits = counts.tolist()
        x = torch.empty(sum(in_splits), a.hidden, dtype=dtype, device="cuda")
        # equal split: pad so every rank sends the same amount
        xe = torch.empty(world * base, a.hidden, dtype=dtype, device="cuda")
        ye = torch.empty_like(xe)
        def equal():
            dist.all_to_all_single(ye, xe)
        # variable split with splits already known on the host
        out_counts = torch.empty_like(counts)
        dist.all_to_all_single(out_counts, counts)               # exchange counts once
        out_splits = out_counts.tolist()
        y = torch.empty(sum(out_splits), a.hidden, dtype=dtype, device="cuda")
        def v_only():
            dist.all_to_all_single(y, x, output_split_sizes=out_splits, input_split_sizes=in_splits)
        # the full two-step path a framework pays each layer
        def v_2step():
            oc = torch.empty_like(counts)
            dist.all_to_all_single(oc, counts)                  # step 1: counts (fixed split)
            os_ = oc.tolist()                                    # D2H + host sync
            yy = torch.empty(sum(os_), a.hidden, dtype=dtype, device="cuda")
            dist.all_to_all_single(yy, x, output_split_sizes=os_, input_split_sizes=in_splits)
        te, tv, t2 = bench(equal), bench(v_only), bench(v_2step)
        mb = sum(in_splits) * a.hidden * esize / 1e6
        if rank == 0:
            print(f"{T:>6} {mb:>8.1f} {te:>9.1f} {tv:>10.1f} {t2:>11.1f} {mb * 1e6 / (tv * 1e-6) / 1e9:>11.1f}")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
```

读法：`equal_us` 与 `v_only_us` 在同一字节数下应接近（NCCL 内部都是 send/recv 任务），`v_2step_us − v_only_us` 就是 counts 交换加 host 同步的代价，把它填进 `moe_a2a_model.py --alpha-sync`；`algbw` 一列在 4096 token 时应接近节点内 NVLink（单机）或网卡（多机）的量级，差得远先查[《nccl-tests、调优与排障》的「决策树」一节](/nccl-tests-tuning-and-debugging-hangs.html#九决策树)；`--skew 0.3` 之后所有列都会变慢——虽然只有 rank 0 多收，但 all_to_all 要等它。8 卡单机跑不出跨节点的部分，两机 16 卡才能看到网卡成为瓶颈；`torchrun` 的用法同[《nccl-tests、调优与排障》的「三种启动方式」一节](/nccl-tests-tuning-and-debugging-hangs.html#3-三种启动方式)。它没有 DeepEP 的对照，因为 DeepEP 自带 `tests/test_intranode.py`、`test_internode.py`、`test_low_latency.py`，README 建议直接用它们做调优——在同一台机器上跑一遍，`v_2step_us` 与 `test_low_latency.py` 的数字之差就是本篇第三、六章讲的全部内容的实测版。

到这里，八篇文章各自给出的示例代码合起来就是 comm-probe 的全部（它们随文给出、由读者自行保存成对应文件，不是一个已发布的软件包）：`cost_model.py` 算理论值，`topo_map.py` 画拓扑并记录链路实测，`rdma_write.c` 验证 GDR 路径，`nccl_log_reader.py` 读 NCCL 的决策，`overlap_bench.py` 检查框架侧的重叠，`sweep.sh` 与 `hang_lab/` 跑 nccl-tests 曲线与 hang 剧本，`tp_ar_bench.py` 与 `kv_xfer/` 验收推理侧的两个后端，`moe_a2a_model.py` 与 `a2a_bench.py` 给 MoE 的 all_to_all 算账并测出 NCCL 路径的代价。

## 十、自测

1. hidden 7168、top-8、EP 64 跨 8 节点，均匀路由下平坦 all_to_all 每 token 走网卡的份数是多少？按节点去重后呢？

   <details markdown="1"><summary>答案</summary>

   平坦：$$k(1 - 1/N) = 8 \times 7/8 = 7$$ 份；去重：期望覆盖的其他节点数 $$N(1 - (1 - 1/N)^k)(1 - 1/N) = 8 \times (1 - 0.875^8) \times 0.875 \approx 4.6$$ 份；再加 4 节点 group routing 约 3.2 份。

   </details>

2. prefill 一层 MoE 通信 5.6–12.5 ms 而 decode 一层只有约 0.45 ms，为什么 decode 反而是难的？

   <details markdown="1"><summary>答案</summary>

   prefill 是带宽账，网卡是瓶颈，字节多但条数相对少、可以流水；decode 字节少、条数多、且在每步的关键路径上（一步 decode 总共只有几十 ms、几十层）——NCCL 路径要先打包、交换 counts、做 host 同步，再由一个 proxy 线程串行发起；改成逐份直写能省掉这些，但一次 dispatch 有 1024 条消息，发起速率成了上限，只有 GPU 自己发起才跟得上。

   </details>

3. NCCL 的 `ncclAlltoAll` 内部怎么实现？变长 all_to_all 在 PyTorch 里为什么不能捕获进 CUDA Graph？

   <details markdown="1"><summary>答案</summary>

   `taskAppend` 展开成 $$n$$ 对 send / recv 放进一个 group；变长（`all_to_all_single` 带 split sizes）要先 all_to_all 交换 counts、D2H 同步拿到大小再发数据——中间的 host 同步与动态大小让 Graph 捕获不可能。

   </details>

4. IBGDA 是什么？相比 proxy 拿掉了哪几项延迟、留下什么？

   <details markdown="1"><summary>答案</summary>

   GPU-initiated RDMA：kernel 里的 warp 直接构造 WQE 写入网卡队列、更新 doorbell record、写映射进 GPU 地址空间的网卡 doorbell 寄存器；拿掉 GPU → proxy 的通知延迟、proxy 的 CPU 软件路径与单线程串行化；留下网卡本身的硬件 $$\alpha$$（几微秒）。需要 `NVSHMEM_IB_ENABLE_IBGDA=1` 与支持的网卡。

   </details>

5. DeepEP low-latency 模式为什么能“无 host 同步、可捕获”？它付出了什么？

   <details markdown="1"><summary>答案</summary>

   为每个 rank 预留 worst-case 大小的接收槽位（每个源最多多少 token 事先定死），到达计数随数据一起原子累加，接收方轮询计数即可，不需要先交换 counts；代价是显存按最坏情况预留、`num_max_dispatch_tokens_per_rank` 限制了 batch 上限。

   </details>

[^q0]: EP = 64 跨 8 节点（每节点 8 卡），均匀路由下一个 token 的 8 个专家有 $$1 - 1/8 = 87.5\%$$ 在其他节点；平坦 all_to_all 每 token 发 $$k = 8$$ 份拷贝，其中约 7 份走网卡；DeepSeek-V3 按节点去重（先 RDMA 到目标节点的同号 GPU、再 NVLink 转发）加 4 节点 group routing 把跨节点份数压到约 3.2 份。每份 = hidden 7168 × dtype + scale：FP8 dispatch 约 59 KB / token、BF16 combine 约 115 KB / token；一层两次（dispatch、combine 互为转置），每次是一轮 $$n - 1$$ 条并发流，$$T \approx \alpha + \max(B_{NIC}/\beta_{NIC}, B_{NVL}/\beta_{NVL})$$，变长 split 再多一次 counts 交换与 host 同步。详见[第二章](#二算一算dispatch-与-combine-的账)。
[^q1]: **NCCL 为什么不够用**：变长的 all_to_all 要先打包 token、交换 counts、做一次 D2H 同步才能发数据，不可捕获进 CUDA Graph；数据按对端合并后展开成 $$n$$ 对 send / recv，EP 64 时每方向约 224 次网络发送，由单个 CPU proxy 线程串行发起。要省掉打包与同步就得把每份 token 直接写到对端，一次 dispatch 1024 条、173 µs 内发完，约 6 条 / µs，proxy 给不了这个速率（[第三章](#三nccl-路径ncclalltoallsendrecv-与-all_to_all_single)）。**DeepEP 怎么做到**：normal 模式用 NVSHMEM 对称堆 + IBGDA——kernel 里的 warp 直接写 WQE、敲映射进 GPU 地址空间的网卡 doorbell，GPU 自己发起 RDMA，拿掉 proxy 的通知延迟与 CPU 软件路径（[第四章](#四deepepbuffer-与-normal-kernel)）；low-latency 模式预留 worst-case 接收槽位、计数随数据原子加、无 host 同步、可捕获，并把 FP8 转换做进 kernel——理论 429 µs、README 实测 487 µs，其中 3/4 是字节、40–60 µs 是 $$\alpha$$（[第五章](#五deepep-的-low-latency-kernel-与-gpu-发起的通信)）。NCCL 的 GIN 设备端 API 正在把同一能力搬进 NCCL（[第六章](#六gpu-发起的通信进入通用库all_to_all_vdev-与-nccl-gin)）。
