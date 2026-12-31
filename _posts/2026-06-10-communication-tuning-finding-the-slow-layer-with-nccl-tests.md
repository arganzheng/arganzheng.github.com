---
layout: post
series: communication-and-interconnect
title: "通信与互联（07）：通信调优与排障（上）——慢：用 nccl-tests 找出慢在哪一层"
subtitle: "Tuning and Debugging Communication, Part 1: Finding the Slow Layer with nccl-tests"
tags: [NCCL, RDMA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-06-10
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 PyTorch v2.16.0、NCCL 2.32.3 发布于本文日期之后。

前面几篇讲了一次集合通信理论上要多久（[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)）、链路能给多少带宽（[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html)、[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)）、NCCL 怎样选算法并执行（[《NCCL 架构（上）》](/nccl-architecture-initialization-topology-channels-and-tuning-table.html)、[《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html)），以及 PyTorch 怎样把它排进 stream（[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)）。这条路上每一环都可能出错，而表现只有三种：**慢**、**卡住**、**结果不对**。

本篇和[下篇](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html)把前面的知识变成排查方法。本篇只讲「慢」，主要工具是 [nccl-tests](# "tip: NVIDIA 官方的 NCCL 性能与正确性测试集，每个集合通信原语一个可执行文件")：它对一组消息大小依次调用同一个原语，报告每个大小用了多久、相当于多少带宽。把结果画成曲线，左端、右端、中段各对应一类原因。

本篇回答：

> **一台 8 卡 H100 机器，`all_reduce_perf` 跑 8 GB 消息，测出来 busbw 是 300 GB/s。这算慢吗？[^q0] 慢在哪一层，下一步看什么？[^q1] 改哪个参数，怎样证明改对了？[^q2] 如果 nccl-tests 的曲线完全正常，训练里的通信还是慢，又该查什么？[^q3]**

源码以 NCCL 2.32.3、nccl-tests 2.22.0、PyTorch 2.16.0 为准。性能数字是推导的理论值、公开标称值，或「通常能达到」的区间，不是本文实测；曲线是典型形状。带宽都注明单向或双向。

## 一、总览：三种现象，两篇分工

### 1. 两篇一起回答什么

一次集合通信出问题，先分清是哪种现象，因为查的方向相反：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：通信调优与排障总图（上篇视角）：蓝色的「慢」是本篇的内容，灰色的「卡住」和「结果不对」在下篇）
flowchart LR
  Q{"一次集合通信<br/>哪里不对？"}
  subgraph DOWN["下篇：用 Flight Recorder 找出没到的 rank"]
    direction TB
    H["<b>卡住：程序不动，也不报错</b><br/>• 从框架往下查<br/>• 看每个 rank 停在哪，找出没到的那个"]
    X["<b>结果不对：数值偏了，或出现 NaN</b><br/>• 先分清是不是正常误差<br/>• 再查数据竞争和硬件"]
  end
  subgraph UP["上篇：用 nccl-tests 找出慢在哪一层"]
    direction TB
    S["<b>慢：程序在跑，比预期久</b><br/>• 从链路往上查<br/>• 测出曲线，和理论值比"]
  end
  Q --> S
  Q --> H
  Q --> X
  classDef q fill:#f5f5f5,stroke:#616161;
  classDef on fill:#dbeafe,stroke:#1d4ed8,stroke-width:3px;
  classDef off fill:#f3f4f6,stroke:#9ca3af,color:#6b7280;
  class Q q;
  class S on;
  class H,X off;
```

| 篇 | 程序的状态 | 手里有什么 | 从哪查起 |
|---|---|---|---|
| 上（本篇） | 还在跑，只是慢 | 能反复测，得到一条曲线 | 链路能给多少，NCCL 拿到多少，框架用掉多少 |
| [下](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html) | 不动了，或者数值不对 | 测不出曲线，只能看每个 rank 留下的记录 | 先看各 rank 的调用是否一致，再看进程、网络 |

Table: 两篇的分工

按现象分篇，是因为两边用的工具完全不同：「慢」靠测量和对比，「卡住」靠把各个 rank 的记录对齐。两篇的公共基础是同一条路径，放在本章第 3 小节。

### 2. 本篇的主线

先测出一条可信的曲线，再和理论值比；偏低就看 NCCL 选了什么，然后才动参数；曲线没问题，就去查框架。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：测出曲线，和理论值比，偏低就查 NCCL 选了什么再改参数，曲线正常则去查框架
flowchart TB
    subgraph G1["测出来，和理论值比（第二到四章）"]
        direction TB
        T["<b>怎样测：nccl-tests（第二章）</b><br/>• 三种启动方式<br/>• 每一列怎样算出来<br/>• 测量的纪律"]
        R["<b>读机器内的曲线（第三章）</b><br/>• 左端看延迟，右端看带宽，拐点 nαβ<br/>• 8 卡 H100：拐点约 9 MB，平台 350–480 GB/s"]
        M["<b>读跨机的曲线（第四章）</b><br/>• 每一跳的 β 是整台机器的网卡之和<br/>• 平均每跳的 α 怎样算<br/>• 参考线与异常形状对照"]
        T -->|"先看最简单的一条"| R
        R -->|"多了网卡，α 和 β 都变了"| M
    end
    subgraph G2["查 NCCL 选了什么，再改（第五、六章）"]
        direction TB
        L["<b>日志（第五章）</b><br/>• 先找八行<br/>• 级别、子系统、按 rank 分文件"]
        P["<b>参数（第六章）</b><br/>• 看到什么现象，动哪个<br/>• 从哪读取，为什么改了不生效<br/>• 按作用层逐个讲"]
        L -->|"知道选了什么，再改"| P
    end
    W["<b>曲线正常，训练还是慢（第七章）</b><br/>• buffer 切得太碎<br/>• 几个通信组共用一张网卡，字节要加起来算<br/>• 通信 kernel 与计算抢 SM"]
    Z["<b>「慢」的判别树（第八章）</b><br/>• 先看偏在哪一段，再往下查<br/>• 每个叶子查什么、改什么<br/>• 回答 300 GB/s 的例子"]
    M -->|"比预期低，看它选了什么"| L
    M -->|"和预期一致"| W
    P --> Z
    W --> Z
    classDef a fill:#e3f2fd,stroke:#1565c0;
    classDef b fill:#fff8e1,stroke:#f9a825;
    classDef c fill:#f3e5f5,stroke:#7b1fa2;
    classDef d fill:#e8f5e9,stroke:#2e7d32;
    class T,R,M a;
    class L,P b;
    class W c;
    class Z d;
```

**说明**：

- **怎样测**：启动方式、每一列的含义、测量纪律，决定这条曲线能不能和别人的比（[第二章](#二怎样测nccl-tests)）。
- **读机器内的曲线**：用 α-β 模型画预测线，偏差落在平台、左端还是中段，指向不同的原因（[第三章](#三读机器内的曲线)）。
- **读跨机的曲线**：模型不变，换 α 和 β 的取法（[第四章](#四读跨机的曲线)）。
- **日志**：曲线只说偏了，日志说 NCCL 实际走了哪条路、选了哪个算法和协议（[第五章](#五日志nccl-选了什么)）。
- **参数**：参数和日志里的决策一一对应，多数用来做对照实验，不是长期配置（[第六章](#六参数改哪一个)）。
- **曲线正常，训练还是慢**：NCCL 之外的三种原因（[第七章](#七曲线正常训练还是慢)）。
- **判别树**：把前面的检查项排成一棵树（[第八章](#八慢的判别树)）。

### 3. 一次 all_reduce 穿过的六层

一次 `dist.all_reduce` 从 Python 到线路要穿过几层，上一层决定下一层能做什么。三种现象开始查的位置不同：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：一次 all_reduce 从 Python 到线路的路径，以及三种现象各从哪一头开始查
flowchart TB
    SYM{"现象：慢 · 卡 · 结果不对"}
    FW["<b>框架：c10d</b><br/>• 建好 WorkNCCL 就返回，CPU 不等 GPU<br/>• watchdog 是整条路径上唯一的计时器"]
    DEC["<b>NCCL 决策层</b><br/>按消息大小在算法、协议、channel 数里挑一组"]
    TR["<b>NCCL transport</b><br/>节点内 P2P 还是 SHM，跨机 GDR 开没开"]
    LINK["<b>链路</b><br/>NVLink · PCIe · IB / RoCE，α 与 β 在这里定下"]
    KER["<b>对端的 NCCL kernel</b><br/>在 device flag 上自旋等数据，自己没有任何超时"]
    SYM -->|"卡 / 错：从上往下"| FW
    SYM -->|"慢：从下往上"| LINK
    FW -->|"enqueue 到自己的 stream"| DEC
    DEC -->|"选中的组合定下步数与每步流量"| TR
    TR -->|"每一步落到一条具体链路上"| LINK
    LINK --> KER
    KER -.->|"数据不来就一直等"| FW
```

**说明**：

- **现象**：慢从下往上，先问链路能给多少；卡从上往下，先问各 rank 的调用是否一致；结果不对只出现在框架层与数值层。
- **框架：c10d**：`dist.all_reduce` 把 `WorkNCCL` 放进队列就返回，Python 线程继续往下跑；整条路径上唯一在计时的是 watchdog 线程，它拿这个 work 的入队时刻和 `timeout` 比，默认 10 分钟（见[下篇](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html#六timeout-管什么)）。
- **NCCL 决策层**：同一个原语、不同的消息大小会选不同的算法与协议，所以 busbw 曲线中段的台阶是决策的台阶，不是硬件的台阶；`NCCL_ALGO` / `NCCL_PROTO` 的作用是把候选项删掉，用来对照而不是调优（[第六章](#六参数改哪一个)）。
- **NCCL transport**：节点内走 P2P 还是 SHM、跨机有没有 GDRDMA，是大消息平台高低的第一位原因，一份 INFO 日志里的两行就能看出来（[第五章](#五日志nccl-选了什么)）。
- **链路**：α 与 β 的上限在这一层，nccl-tests 的曲线只是把这两个数字量出来；平台低于参考线先怀疑这里（[第三章](#三读机器内的曲线)、[第四章](#四读跨机的曲线)）。
- **对端的 NCCL kernel**：它只会自旋，不报错、也没有心跳——这是 hang 成为集合通信默认失败模式的全部原因（见[下篇](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html#三为什么会一直等有哪几类)）。

六层各自的典型故障与观测手段：

| 层 | 典型故障 | 观测手段 |
|---|---|---|
| 框架（c10d） | 调用不一致<br/>小消息没合并<br/>stream 依赖错<br/>`.item()` 打断重叠 | Flight Recorder<br/>py-spy<br/>torch.profiler<br/>`TORCH_DISTRIBUTED_DEBUG=DETAIL` |
| NCCL 决策层（graph / tuning） | 算法 / 协议选错<br/>channel 太少<br/>拓扑探测错 | `NCCL_DEBUG=INFO SUBSYS=GRAPH,TUNING`<br/>`NCCL_TOPO_DUMP_FILE`<br/>`NCCL_GRAPH_DUMP_FILE` |
| NCCL transport（p2p / shm / net） | P2P 没走 NVLink<br/>GDR 没开<br/>回落到 Socket | `NCCL_DEBUG=INFO` 里的 "via P2P/…" "via NET/IB/…/GDRDMA" "use ring PXN … GDR …" |
| 设备 kernel | 在 flag 上自旋等对端 | cuda-gdb<br/>nvidia-smi 看 SM 占用不降 |
| 网络（IB / RoCE） | 网卡亲和错<br/>PFC / ECN 没配<br/>链路降速<br/>丢包重传 | ibstat<br/>`ib_write_bw`<br/>交换机计数器<br/>`NCCL_IB_HCA`<br/>dmesg |
| 硬件（PCIe / NVLink） | 链路降级<br/>跨 NUMA<br/>GPU 掉卡 | `nvidia-smi topo -m`<br/>`nvidia-smi nvlink -s`<br/>`lspci -vv` |

Table: 一次 all_reduce 穿过的六层及其故障与观测手段

「慢」的检查顺序就是从表的最后一行往上走：先确认硬件和网络能提供的上限（[《硬件互联》的「测一测：每段链路的实际带宽」一节](/hardware-interconnect-pcie-nvlink-and-topology.html#五测一测每段链路的实际带宽)与[《RDMA 与 GPUDirect》的「测一测与排障：诊断工具」一节](/rdma-and-gpudirect.html#十测一测与排障诊断工具)），再用 nccl-tests 看 NCCL 拿到了多少，最后看框架侧是否浪费了。「卡住」和「结果不对」从第一行往下走，见[下篇](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html)。

### 4. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 怎样测：nccl-tests | 编译与二进制<br/>参数<br/>三种启动方式<br/>输出每一列的含义<br/>测量纪律 |
| 三 | 读机器内的曲线 | 两个平台与拐点<br/>用 α-β 模型预测拐点<br/>参考线<br/>三种偏差 |
| 四 | 读跨机的曲线 | 平均每跳的 α、整机网卡的 β<br/>busbw 的上限<br/>参考线<br/>异常形状对照表 |
| 五 | 日志：NCCL 选了什么 | INFO 日志里的八行<br/>继续往下查的七行<br/>级别、子系统、按 rank 分文件 |
| 六 | 参数：改哪一个 | 看到什么现象动哪个<br/>参数怎样被读取<br/>算法与协议、并行度、缓冲、路径、网络、Socket、特殊功能 |
| 七 | 曲线正常，训练还是慢 | 三种原因<br/>多个通信组共用一张网卡怎样算 |
| 八 | 「慢」的判别树 | 从曲线偏在哪一段查到原因<br/>回答核心问题 |
| 九 | 本文小结 | 要点、检查项、参数与日志活在哪、源码位置、comm-probe 的 `sweep.sh` |
| 十 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、怎样测：nccl-tests

### 1. 编译与二进制

nccl-tests 是 NCCL 官方的性能与正确性测试集，每个集合通信原语一个二进制：`all_reduce_perf`、`all_gather_perf`、`reduce_scatter_perf`、`broadcast_perf`、`reduce_perf`、`alltoall_perf`、`alltoallv_perf`、`sendrecv_perf`、`scatter_perf`、`gather_perf`、`hypercube_perf`，对应 `src/*.cu` 里的同名文件；公共逻辑（参数解析、buffer 分配、计时、输出）在 `src/common.cu` 与 `src/util.cu`，多进程之间的协调在 `src/control*.h`，数据校验的生成与比对在 `verifiable/verifiable.cu`。二进制启动时会打一行 `# nccl-tests version 2.22.0 (<git 版本>) nccl-headers=<编译时 NCCL 版本码> nccl-library=<运行时 NCCL 版本码>`（`src/util.cu`，版本号来自 `src/common.h` 的 `NCCL_TESTS_VERSION`）。

编译分两种。不带 MPI 的版本依赖最少，单机、多机都能跑（多机要靠环境变量告诉每个进程自己是几号，见[本章第 3 小节](#3-三种启动方式)）：

```bash title="不带 MPI 编译 nccl-tests"
make -j CUDA_HOME=/usr/local/cuda NCCL_HOME=/path/to/nccl
```

带 MPI 的版本由 mpirun 决定进程数，按 `NCCL_TESTS_SPLIT` 分组、`-p` 并行初始化这两个功能只有它支持：

```bash title="带 MPI 编译 nccl-tests"
make -j MPI=1 MPI_HOME=/path/to/openmpi CUDA_HOME=/usr/local/cuda NCCL_HOME=/path/to/nccl
```

`NCCL_HOME` 决定链接哪个 `libnccl.so`。运行时 `LD_LIBRARY_PATH` 若指向另一个版本，测出来的是另一个版本的数字——排障时第一件事是 `ldd ./build/all_reduce_perf | grep nccl` 确认实际加载的库，并核对 nccl-tests 开头那行 `nccl-headers=… nccl-library=…` 与 NCCL 日志里的 `NCCL version 2.x.y`。

### 2. 参数

`src/common.cu` 的 `getopt_long` 表定义了全部参数（默认值见同文件开头的全局变量与 README 的 Arguments 一节），常用的这些：

- **-b, --minbytes**：起始消息大小（可带 K/M/G 后缀，按 1024 进位；默认 32M）
- **-e, --maxbytes**：结束消息大小（默认 32M）
- **-f, --stepfactor**：每步乘以的因子（-f 2 即翻倍扫描）
- **-i, --stepbytes**：每步加的字节数（与 -f 二选一；默认 1M）
- **-g, --ngpus**：每个线程（进程）管几张 GPU
- **-t, --nthreads**：每进程几个线程（每线程再管 -g 张卡；单机不用 MPI 时通常 -t 1 -g 8）
- **-n, --iters**：每个消息大小计时迭代次数（默认 20）
- **-w, --warmup_iters**：预热迭代次数（默认 1，几乎总要手动加大）
- **-m, --agg_iters**：每次迭代聚合几个操作（ncclGroupStart/End 包起来；默认 1）
- **-N, --run_cycles**：整个扫描重复几轮并逐轮打印（默认 1；0 无限）
- **-c, --check**：校验迭代次数；-c 0 关闭校验（默认 1，即校验一次）
- **-o, --op**：归约算子：sum/prod/min/max/avg/mulsum/all
- **-d, --datatype**：数据类型：int8/uint8/int32/uint32/int64/uint64/half/float/double/bfloat16/…/all
- **-r, --root**：broadcast/reduce 的 root
- **-z, --blocking**：0 不阻塞（默认，计时后再同步）；1 每次调用后 wait + barrier；2 每次调用后 wait 但不 barrier
- **-a, --average**：多进程时报告哪个时间：0=rank0 / 1=平均（默认）/ 2=最小 / 3=最大
- **-G, --cudagraph**：把 -n 次迭代捕获进 CUDA Graph 再 launch <num> 次，去掉 CPU 侧 launch 开销
- **-R, --local_register**：1 本地注册 send/recv buffer；2 对称注册（NCCL 2.27+ 的 symmetric memory 路径）
- **-x, --cta_policy**：0/1/2 设置 NCCL_CTA_POLICY（NCCL 2.27+；2 需 2.28+）
- **-U, --tuning**：1 时结果表多出 NCCL 为这个大小选的算法、协议、channel 数等列（NCCL 2.28+）
- **-I, --per_iter_timing**：1 时逐次计时，多出最小 / 最大 / p99 / 变异系数四列，看抖动用
- **-C, --report_cputime**：1 时报告 CPU 侧时间而不是 GPU 侧延迟
- **-S, --report_timestamps**：每行结果加时间戳
- **-J, --output_file**：结果写 JSON
- **-T, --timeout**：秒；超过则报错退出，而不是永远 hang
- **-p, --parallel_init**：1 时用多线程并行初始化 communicator（多进程时只支持 MPI 启动）
- **-M, --memory**：1 时结尾打印显存占用报告
- **-u, --unalign**：把 send/recv buffer 故意偏移若干元素，测非对齐路径

总 rank 数等于 进程数 × `-t` × `-g`。`-g 8` 单进程管 8 卡是最简单的节点内测试；多机则每进程一卡 `-g 1`，每个节点起 8 个进程。

[《NCCL 架构（上）》的「调优表：给每种组合填延迟和带宽」一章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#九调优表给每种组合填延迟和带宽)讲的「NCCL 为这个消息大小选了什么」，加 `-U 1` 就能在结果表右边看到，每行多出八列：

| 列 | 含义 |
|---|---|
| `impl`、`kernelVariant` | 用哪一种实现、哪个 kernel 变体；对称内存 kernel 的识别要 NCCL 2.31+ |
| `algo`、`proto` | 算法（Ring / Tree / NVLS …）与协议（LL / LL128 / Simple） |
| `sync` | 走 copy engine 时的同步策略，其余情况是 N/A |
| `#channels`、`#warps` | 用了几个 channel、每个 channel 几个 warp |
| `netChunkSize` | 跨机传输的 chunk 大小 |

Table: `-U 1` 在结果表里多出的八列

训练进程里没有这张表，要用 `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=TUNING` 让 rank 0 在每次调用时打一行 `AllReduce: N Bytes -> Algo Ring proto LL128 channel{Lo..Hi}={0..15} cgaClusterSize 0`（NCCL `src/enqueue/enqueue.cc`）。

![一次 nccl-tests 扫描的执行顺序与 rank 数](/img/in-post/nccl-tests-tuning-and-debugging-hangs-scan-order.svg)

### 3. 三种启动方式

**单机**，一个进程管 8 张卡：

```bash title="单机运行 all_reduce_perf"
./build/all_reduce_perf -b 8 -e 8G -f 2 -g 8 -n 50 -w 10 -c 0
```

**多机 mpirun**（`-N 8` 每节点 8 进程，`-np` 总进程数；`-x` 把环境变量传过去）：

```bash title="多机 mpirun 运行 all_reduce_perf"
mpirun -np 16 -N 8 --hostfile hosts \
  -x NCCL_DEBUG=INFO -x NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7 \
  -x NCCL_SOCKET_IFNAME=eth0 -x LD_LIBRARY_PATH \
  ./build/all_reduce_perf -b 8 -e 8G -f 2 -g 1 -n 50 -w 10 -c 0
```

**多机，不用 MPI**。每个进程需要知道三件事：到哪里碰头（`NCCL_COMM_ID=<host>:<port>`，所有进程相同）、总共几个进程、自己是第几个。后两件由 `NCCL_TESTS_COMM_NRANKS` 和 `NCCL_TESTS_COMM_RANK` 给出；没设时会去读启动器的变量，`RANK` / `WORLD_SIZE`、`SLURM_PROCID`、`PMI_RANK` 等都认（`src/control_env.h`）。所以只有 PyTorch 的集群可以直接拿 torchrun 当启动器：

```bash title="用 torchrun 启动 nccl-tests（每个节点执行一次）"
export NCCL_COMM_ID=node0:45678        # node0 上任选一个空闲端口
torchrun --nnodes 2 --nproc_per_node 8 --node_rank $NODE_RANK \
  --master_addr node0 --master_port 29500 --no_python \
  ./build/all_reduce_perf -b 8 -e 8G -f 2 -g 1 -n 50 -w 10 -c 0
```

Slurm 上有现成的包装脚本 `scripts/slurm-nccl-tests.sh`，Kubernetes 有 `examples/kubernetes.yaml`。

三种启动方式只有控制面不同，数据面都是 NCCL：

| 控制面要做的事 | 单进程 | MPI（`control_mpi.h`） | 环境变量（`control_env.h`） |
|---|---|---|---|
| 确定自己的 rank 与总数 | 不需要 | `MPI_Comm_rank` / `MPI_Comm_size` | `NCCL_TESTS_COMM_RANK` 或 `RANK` 等 |
| 选哪张 GPU | 按序号 | 主机名哈希相同的进程数出 localRank | `LOCAL_RANK` 等，没有就按 rank 对本机卡数取模 |
| 交换 `ncclUniqueId` | 不需要 | `MPI_Bcast` | 由 `NCCL_COMM_ID` 推出，不用交换 |
| 汇总时间与错误数 | 线程间直接加 | `MPI_Allreduce` | 借 NCCL 自己的通信汇总 |

Table: 三种启动方式各自怎样完成控制面的四件事

`NCCL_TESTS_DEVICE` 在三种方式下都能覆盖起始 GPU 编号。

nccl-tests 不经过 PyTorch。想知道训练框架这一层加了多少开销，用几十行 PyTorch 脚本在 torchrun 下做同样的扫描：小消息端会因为[《PyTorch 的通信栈》的「stream 语义」一章](/pytorch-communication-stack-processgroupnccl-and-streams.html#四stream-语义一次-all_reduce-里谁等谁)讲的 event 记录与 stream 切换高几微秒，大消息端应当一致。大消息端也差很多，说明框架侧有问题（例如 tensor 不连续触发了拷贝）。

![nccl-tests 多机运行时 MPI 只管控制面](/img/in-post/nccl-tests-tuning-and-debugging-hangs-mpi-roles.svg)

### 4. 输出的每一列

一次扫描的输出长这样（`src/util.cu` 的 `writeResultHeader` 决定列名，`writeResultFooter` 打结尾三行）：

```text title="all_reduce_perf 一次扫描的输出格式（列名与结尾行取自源码，数字位置用 x 占位，不是某台机器的实测值）"
# nccl-tests version 2.22.0 (v2.22.0) nccl-headers=23203 nccl-library=23203
# Collective test starting: all_reduce_perf
# Using devices
#  Rank  0 Group  0 Pid  12345 on   hostname device  0 [0000:1a:00.0] NVIDIA H100 80GB HBM3
   ...
#
#                                                              out-of-place                       in-place
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
#        (B)    (elements)                               (us)  (GB/s)  (GB/s)            (us)  (GB/s)  (GB/s)
           8             2     float     sum      -1    xx.xx    0.00    0.00      0    xx.xx    0.00    0.00      0
   ...
  1073741824     268435456     float     sum      -1  xxxx.x   xxx.x   xxx.x      0  xxxx.x   xxx.x   xxx.x      0
# Out of bounds values : 0 OK
# Avg bus bandwidth    : xxx.xx
#
# Collective test concluded: all_reduce_perf
```

- `size` 是字节，`count` 是元素数；
- `time` 是 `-n` 次迭代的平均单次时间（微秒），多进程时按 `-a` 取 rank 0 / 平均 / 最小 / 最大；
- `algbw` = size / time，`busbw` = algbw × 校正系数，系数在每个 `src/*.cu` 的 `*GetBw` 里：`AllReduceGetBw` 乘 $$\frac{2(n-1)}{n}$$，`AllGatherGetBw`、`ReduceScatterGetBw`、`AlltoAllGetBw` 乘 $$\frac{n-1}{n}$$，`BroadcastGetBw`、`SendRecvGetBw` 乘 1；
- `#wrong` 是校验发现的错误元素数，`-c 0` 时为 0 且不做校验；
- out-of-place 与 in-place 是 send/recv buffer 不同与相同两种情况，正常两组数字接近；
- 最后的 `Avg bus bandwidth` 是所有大小、out-of-place 与 in-place 两组 busbw 的算术平均（`common.cu` 里每打一行结果就 `bw[0] += busBw; bw_count[0]++`），只是一个粗略的回归比较值，不能当峰值用；`NCCL_TESTS_MIN_BW` 环境变量设一个 GB/s 阈值，平均值低于阈值的 90% 时该行标 `FAILED` 并返回非零退出码，用于 CI 验收。

busbw 是唯一能与硬件带宽直接比较的数字，理由[《集合通信原语与代价模型》的「algbw 与 busbw」一节](/collective-communication-primitives-and-cost-model.html#七algbw-与-busbw)讲过：ring all_reduce 每个 rank 实际收发 $$\frac{2(n-1)}{n}S$$ 字节，busbw 就是这个流量除以时间，也就是"链路实际被驱动到了多少"。

![从一行结果算出 algbw 与 busbw](/img/in-post/nccl-tests-tuning-and-debugging-hangs-result-row.svg)

### 5. 测量的纪律

几条不遵守就得不到可比数字的规则：

- **预热要够**：`-w` 至少 5～10 次（默认只有 1 次）。第一次调用触发 kernel 加载、connection 建立、buffer 注册，可能是稳态的几十倍；
- **迭代要够、又不能过长**：小消息 `-n 100`，大消息 `-n 20` 已足够；8 GB 消息 100 次迭代要跑几分钟；
- **校验单独跑**：`-c 1`（默认）会在每个大小上、计时迭代之外额外跑一次带校验的迭代，并用 `ncclVerifiableVerify` kernel 在 GPU 上与预期值比对，不影响计时数字但拖慢整体；性能扫描用 `-c 0`，正确性检查再用 `-c 1 -o all -d all`；
- **控制干扰**：其他 GPU 任务、其他网络流量、CPU 频率策略都会影响小消息端；多机测试前先各节点跑一遍单机基线；
- **固定并记录环境**：NCCL 版本、`NCCL_*` 环境变量、驱动、固件、`nvidia-smi topo -m` 的输出与结果一起存档，否则三个月后无法解释两条曲线为什么不同；
- **加 `-T`**：多机测试加 `-T 600`，网络有问题时得到一个错误而不是一个永远不退出的进程。

> [!NOTE] Java 经验参照：JMH 的预热与 nccl-tests 的 -w 参数
> 用 JMH 测过方法耗时的人知道，不预热的数字没有意义：前几次调用跑在解释器或刚编译出的代码上，测到的是编译过程而不是方法本身。nccl-tests 的 `-w` 是同一件事，只是一次性开销换成了另一批——第一次调用要加载 kernel、建立连接、注册 buffer。两边对不上的地方有三个：nccl-tests 的预热在整个扫描开始前就把每个消息大小各跑一遍（`src/common.cu` 里 warm-up 循环整体位于 benchmark 循环之前），不是每个大小测之前再热一次；默认只预热 1 次（`warmup_iters = 1`），比 JMH 默认的预热轮次少得多，所以 `-w 5`～`-w 10` 几乎总要手动加上；JMH 里要防的常量折叠与死代码消除这里不存在——结果写在显存里，`-c 1` 还会去校验它。

## 三、读机器内的曲线

### 1. 横轴、纵轴、两个平台与拐点

把 `size` 取对数作横轴、`busbw` 也取对数作纵轴，一条健康的 all_reduce 曲线是一个 S 形（下图用 ring 模型和 8×H100 的典型参数画，非实测）：

![健康的 all_reduce busbw 曲线：双对数坐标下左端是 45° 斜线，S_knee = nαβ 处为平台的一半，右端趋于带宽平台 β_eff（ring 模型示意，非实测）](/img/in-post/nccl-tests-tuning-and-debugging-hangs-s-curve.svg)

左端 busbw 随 S 线性增长——因为时间几乎不变（被 α 主导），busbw = 常数系数 × S / T。在对数坐标下这是一条 45° 斜线，它的**纵向位置**由 α 决定：同样 1 MB 的消息，α 从 10 µs 变到 20 µs，这段曲线整体下移一半。看小消息端时应该直接看 `time` 列而不是 `busbw` 列：8 字节 all_reduce 的 time 就是这套系统的 α 下限（kernel 启动 + 一轮握手）。

右端 busbw 趋于平台——时间被 S/β 主导，busbw 趋于链路的有效带宽 β_eff。平台高度与硬件标称值的比值就是"效率"：**NVLink 单机、Ring / Simple 协议、大消息**下通常能达到单向标称的 80～95%。这个判据有两个边界要记住：开启 NVLS 时 busbw 的校正系数不再适用，打印值会超过 100%（见[本章第 3 小节](#3-参考线正常的机器应该测出多少)的说明），拿 80～95% 去套会误判成"机器有问题"；而小消息（走 LL 协议，有效载荷只有 50%）与以太网 / TCP 栈上的跨机通信都远低于这个区间。

中间是拐点区。[《集合通信原语与代价模型》的「α-β 模型」一节](/collective-communication-primitives-and-cost-model.html#二α-β-模型)定义了拐点：α 项与 β 项相等的消息大小。对 ring all_reduce：

$$
2(n-1)\,\alpha = \frac{2(n-1)}{n}\cdot\frac{S}{\beta} \quad\Longrightarrow\quad S_{\text{knee}} = n\,\alpha\,\beta
$$

在 $$S_{\text{knee}}$$ 处 busbw 恰好是平台的一半；要到平台的 90%，带宽项须是延迟项的 9 倍，即 $$S \approx 9\,S_{\text{knee}}$$。

### 2. 用 α-β 模型预测拐点

把 8 卡 H100 的典型值代进去。两个输入的口径要先分清，否则代进去的数会差一个量级：

- **α 是"每一步/每一跳"的有效延迟**，含 kernel 内同步与协议握手，不是整次 all_reduce 的固定开销。NCCL 的成本模型也是这么分的：`src/tuning/cost_model.cc` 里 `hwLatencies` 是**每步**的量（NVLink 上 LL 0.6 µs、LL128 1.25–1.9 µs、Simple 3.4–4.0 µs；网络上 LL 2.7–5.0 µs、LL128 4.0–8.5 µs、Simple 14 µs），整次调用的固定开销另有一项 `baseLatencies`（Tree 6.8 / Ring 6.6 µs 起）。所以这里的 α ≈ 3 µs 与上一小节 8 B 那一行的 16–22 µs 不矛盾：后者是整次调用，等于 `baseLatencies` 加上若干步的 `hwLatencies`。
- **β 是「ring 从一个 rank 流向下一个 rank 的总带宽」**，单向，所有 channel 合在一起。机器内它等于每卡的 NVLink 出向带宽。

例如 8×H100 走 Ring：S_knee = 8 × 3 µs × 370 GB/s ≈ 9 MB，9 倍就是约 80 MB。

| 场景 | n | α（每跳） | β（每跳的总带宽，单向） | S_knee = n·α·β | 90% 平台 ≈ 9·S_knee |
|---|---|---|---|---|---|
| 8×H100 NVSwitch，Ring | 8 | ~3 µs | ~370 GB/s | ~9 MB | ~80 MB |
| 8×H100 NVSwitch，NVLS | 8 | ~3 µs | ~480 GB/s | ~12 MB | ~105 MB |
| 8×A100 NVSwitch | 8 | ~3 µs | ~230 GB/s | ~5.5 MB | ~50 MB |

Table: 机器内几种场景的拐点（典型参数，非实测）

β 要按实际选中的算法取，不要取「哪一簇都不是」的中间值。

这张表解释了为什么 8 卡机器内要到 64～128 MB 才接近平台；DDP 默认 25 MB 的 bucket，在单机 8 卡上刚过拐点。

### 3. 参考线：正常的机器应该测出多少

下面是机器内几种典型环境应有的 all_reduce busbw。NVSwitch 两行对照了公开发表的 nccl-tests 输出，纯 PCIe 一行按瓶颈链路推算；落在区间内即为正常。

| 类型 | 环境 | 8 B time | 1 MB busbw | 64 MB busbw | ≥1 GB busbw（平台） | 平台受什么限制 |
|---|---|---|---|---|---|---|
| 节点内 NVSwitch | 8×H100 SXM + NVSwitch | 16–22 µs | 40–80 GB/s | 250–400 GB/s | 350–480 GB/s | NVLink 900 GB/s 双向合计 = 450 GB/s 单向 |
| ^^ | 8×A100 SXM + NVSwitch | 12–25 µs | 30–60 GB/s | 150–230 GB/s | 220–240 GB/s | NVLink 600 GB/s 双向合计 = 300 GB/s 单向，单向有效上限约 240 |
| 节点内 PCIe | 8×GPU 仅 PCIe 4.0（无 NVLink） | 20–40 µs | 5–10 GB/s | 10–20 GB/s | 不超过本机实测的两卡 P2P 带宽，量级 10–25 GB/s（推算） | 单卡 x16 实测约 25 GB/s，再被多卡共享上游、经 CPU 中转摊薄 |

Table: 机器内 all_reduce 的参考线

NVIDIA 随 NCCL 源码发布了一份实测（`docs/perf/v2.31.2-1.md`，NCCL 2.31.2、8×H100 SXM、8 GB 消息、3 次平均）：all_reduce 483 GB/s，all_gather 364，reduce_scatter 362，alltoall 351，sendrecv 367。验收 H100 机器时可以拿这几个数直接比。

**说明**：

- 8 B 那一列是这套系统的 α 下限，**随算法与 NCCL 版本变化很大**：默认算法、普通 buffer 的 8 卡 H100 上，Ring 约 16 µs、NVLS 约 22 µs（NVLS 的固定开销更高，小消息上并不划算）。symmetric-memory kernel 是按"延迟优先"设计的，1 KB 以内可以低到 8 µs 以下——所以看到远小于 16 µs 的 8 B 时间，先确认走的是不是这条路径，而不是怀疑测错了。
- H100 NVSwitch 上 busbw 可以**超过** 450 GB/s 的单向标称值。原因是 busbw 的校正系数 $$\frac{2(n-1)}{n}$$ 假设的是 ring 的流量模式；开启 NVLS 后归约在 NVSwitch 内完成，每卡发出的字节从 ring 的 $$\frac{2(n-1)}{n}S$$ 降到约 $$(1+\frac{1}{n})S$$：先把 S 发给交换机归约，自己负责的那 1/n 结果再广播一次。n = 8 时是 1.125S 对 1.75S，时间短了，按 ring 系数从时间反算 busbw 就会"超标"。看到 busbw 高于单向链路上限不是测错了，而是说明 NVLS 生效了；反过来如果 H100 节点上平台只有 300 GB/s 上下，先查 `NCCL_NVLS_ENABLE` 与 `NCCL_DEBUG=INFO` 里 "NVLS multicast support is available" 那一行。
- PCIe-only 机器的曲线不但平台低，而且形状可能不单调：跨 CPU socket 的 GPU 对经 UPI/QPI 通信，channel 数与 ring 走向对结果影响大；这类机器上 `NCCL_P2P_LEVEL` 与 `NCCL_SHM_DISABLE` 才是真正需要试的参数。

### 4. 实测偏离预测的三种样子

把预测线叠在实测曲线上，就是[第九章](#5-comm-probe-本篇增量sweepsh)里 `sweep.sh` 画的图。预测与实测的偏差只有三种，各对应一类原因：

1. **平台低**是 β 的问题：路径、GDR、channel 数；
2. **左端整体偏低**（小消息 time 偏大）是 α 的问题：协议、跨 NUMA、proxy 线程；
3. **中段偏离**是算法 / 协议切换点的问题。

下图用 ring 模型把三种偏差画在同一张对数坐标图上（8×H100 的典型参数，非实测）——α 的问题只动左半段，β 的问题只动右半段，切换点的问题只在拐点附近出现：

![ring 模型下的 busbw 曲线：延迟主导区、拐点区、带宽主导区，以及 \\(\alpha\\) 翻倍、\\(\beta\\) 减半、中段凹陷三种偏差的形状（ring 模型示意，非实测）](/img/in-post/nccl-tests-tuning-and-debugging-hangs-busbw-curve.svg)

## 四、读跨机的曲线

曲线的形状和机器内一样，仍是左端看 α、右端看 β。变的是 α 和 β 的取法：一圈里有些跳走 NVLink，有些跳走网络。

### 1. 跨机时的 α 与 β

以两台机器、每台 8 卡为例，16 张卡连成一圈：

![两台机器一圈 16 跳：7 跳 NVLink 配 1 跳网络](/img/in-post/communication-tuning-two-node-ring-hops.svg)

**说明**：

- **α 是各跳的平均。** 每 8 跳有 7 跳走 NVLink（约 3 µs）、1 跳走网络（约 10 µs），平均 (7 × 3 + 10) / 8 ≈ 3.9 µs。
- **β 是整台机器的网卡之和。** 每条 ring 只在两台机器交界处过一次网卡，各条 ring 分到不同的网卡上，所以这一跳的总带宽是 8 张 NDR 加起来的 400 GB/s（单向），不是一张网卡的 50 GB/s。
- 整圈的速度由最窄的一跳决定。这里机器内约 370 GB/s，比网络的 400 GB/s 还窄，所以 β 取 370。

| 场景 | n | α（每跳平均） | β（每跳的总带宽，单向） | S_knee = n·α·β | 90% 平台 ≈ 9·S_knee |
|---|---|---|---|---|---|
| 2 节点 ×8，每 GPU 一张 NDR 400 | 16 | ~3.9 µs | ~370 GB/s | ~23 MB | ~210 MB |
| 8 节点 ×8，每 GPU 一张 NDR 400 | 64 | ~3.9 µs | ~370 GB/s | ~92 MB | ~830 MB |
| 每节点只出一个 rank，16 个节点（例如 DP 组） | 16 | ~10 µs | ~45 GB/s | ~7 MB | ~65 MB |

Table: 跨机几种场景的拐点（典型参数，非实测）

最后一行是训练里常见的另一种跨机组：TP 占满节点，DP 组在每个节点上只有一个 rank。它的每一跳都过网络，也只用自己那张网卡，所以 α 取 10 µs，β 取 45 GB/s。

由此可以解释两件事：

1. 64 卡跨机的曲线到 512 MB 还「看起来没跑满」，因为要到约 830 MB 才接近平台；
2. DDP 默认 25 MB 的 bucket 在 64 卡上只到平台的两成左右。大规模下 NCCL 会为中等消息选 Tree，把 $$2(n-1)$$ 步的延迟项换成 $$2\log_2 n$$ 步，原因就在这里。

### 2. 跨机 busbw 的上限

ring all_reduce 里每个 rank 向下一个 rank 发 $$\frac{2(n-1)}{n}S$$ 字节，这些字节分摊在所有 channel 的 ring 上。节点内的 7 跳走 NVLink，节点的最后一个 rank 把同样多的字节经网卡发给下一个节点。所以每个节点出网卡的字节也是 $$\frac{2(n-1)}{n}S$$，设节点网卡总带宽（单向）为 $$B_{\text{node}}$$：

$$
T \ge \frac{2(n-1)}{n}\cdot\frac{S}{B_{\text{node}}}
\quad\Longrightarrow\quad
\text{busbw} = \frac{2(n-1)}{n}\cdot\frac{S}{T} \le B_{\text{node}}
$$

校正系数正好约掉，**ring 的跨机 busbw 上限就是整节点的网卡总带宽**。代入：8 张 NDR 是 400 GB/s，打掉协议开销通常到 330–370；8 张 HDR 是 200，到 195 左右；整节点一张 NDR 是 50，到 45–50。

两节点是例外：NCCL 常选 Tree，每个节点只需发出约 S 字节（一半的树把部分和送过去，另一半把结果送回来），比 ring 的 1.875S 少，打印值因此能超过 $$B_{\text{node}}$$，公开数据里到过 469 GB/s。

![跨机 ring all_reduce：每节点出网卡的字节与 busbw 上限](/img/in-post/nccl-tests-tuning-and-debugging-hangs-hier-bytes.svg)

### 3. 参考线：跨机应该测出多少

前两行对照了公开发表的 nccl-tests 输出，第三行按上一小节的上限推算：

| 类型 | 环境 | 8 B time | 1 MB busbw | 64 MB busbw | ≥1 GB busbw（平台） | 平台受什么限制 |
|---|---|---|---|---|---|---|
| 跨机 | 2 节点 ×8 H100，NDR 每 GPU | 25–45 µs | 25–30 GB/s | 250–280 GB/s | 330–470 GB/s | 整节点 8 张 NDR 共 400 GB/s（单向）；两节点选 Tree 时可以超过 |
| ^^ | 2 节点 ×8 H100，HDR 每 GPU | 25–45 µs | 20–25 GB/s | 130–150 GB/s | 约 195 GB/s | 整节点 8 张 HDR 共 200 GB/s（单向） |
| ^^ | 2 节点 ×8，每节点只有 1 张 NDR | 30–50 µs | 5–10 GB/s | 40–48 GB/s | 45–50 GB/s | 整节点只有一张 NDR 的 50 GB/s（单向） |

Table: 跨机 all_reduce 的参考线

跨机曲线的平台由**整个节点的网卡总带宽**决定，不是单张网卡的速率，推导见上一小节。Azure 公布的 ND H100 v5 参考数据把两个口径分成 `BusBw-NVLS` 与 `BusBw-IBLoopback` 两列，后者（约 48 GB/s）才是"每 GPU 过自己那张网卡"的数。

### 4. 异常形状与原因

测出来的曲线和参考线对不上时，先按形状找到可能的原因。机器内和跨机放在一张表里：

| 形状 | 最可能的原因 | 先查什么 |
|---|---|---|
| 大消息平台远低于参考线（节点内） | 链路没走对（P2P 没走 NVLink、走了 SHM 或 CPU） | `NCCL_DEBUG=INFO` 里 `via P2P/…` 还是 `via SHM/…` |
| ^^ | channel 太少 | `Connected all rings` 附近的 channel 数；nccl-tests `-U 1` 的 `#channels` |
| ^^ | NVLink 链路降级 / 掉线 | `nvidia-smi nvlink -s`；`nvidia-smi topo -m` |
| 大消息平台远低于参考线（跨机） | GDR 没开（数据经 host 内存中转） | `[send] via NET/IB/…` 后面没有 `/GDRDMA`；`use ring PXN … GDR 0` |
| ^^ | 网卡亲和错：GPU 用了跨 NUMA/跨 PCIe switch 的网卡 | `via NET/IB/<dev>` 里的 dev 与 `topo -m` 对照 |
| ^^ | `NCCL_IB_HCA` 没限定，混入了管理网口或不同链路类型 | `NET/IB : Using [0]mlx5_…` 那一行列了哪些设备 |
| ^^ | 回落到 Socket | `Using network Socket` 而不是 `Using network IB` |
| ^^ | RoCE 没配 PFC/ECN，丢包重传 | 交换机计数器、ibstat 的 `port_rcv_errors` |
| ^^ | 链路协商在低速率 | ibstat 的 Rate 字段 |
| 小消息 time 明显偏高（左端整体下移） | 协议选错（LL/LL128 被禁用，小消息走了 Simple） | nccl-tests `-U 1` 的 proto；`NCCL_PROTO` 是否被设置 |
| ^^ | 跨 NUMA：进程绑核与 GPU/网卡不在同一 NUMA | `numactl -H`；进程的 CPU 亲和 |
| ^^ | proxy 线程被抢占（CPU 被计算线程占满） | top 看 NCCL proxy 线程；预留 CPU 核 |
| ^^ | 框架没合并小消息（不是 nccl-tests 的问题） | 训练侧 profiler 看通信 kernel 的大小分布 |
| 中段有凹陷或台阶 | 算法/协议切换点选得不好 | nccl-tests `-U 1` 看切换发生在哪个大小 |
| ^^ | channel 数随消息大小变化 | 同上，看 `#channels` |
| ^^ | 不是问题：Tree→Ring、LL128→Simple 的切换本身就有几个百分点的不连续 | 切换处小幅不平滑是正常的 |
| 多机远差于（单机 / 节点数） | 以上跨机各项之外：每节点网卡数 < GPU 数 | 数一下 `NET/IB : Using` 里的设备数 |
| ^^ | `NCCL_CROSS_NIC` 配置与拓扑不匹配 | 换 0/1/2 试 |
| 曲线抖动、in-place 与 out-of-place 差很多 | 其他任务干扰<br/>GPU 降频<br/>buffer 未对齐 | `nvidia-smi -q -d CLOCK`；`-I 1` 看逐次的 p99；`-u` 参数是否设置 |

Table: 常见异常形状、原因与先查什么

## 五、日志：NCCL 选了什么

曲线偏离预测时，先要知道 NCCL 实际走了哪种 transport、选了哪个算法和协议、开了几个 channel。这些都写在 `NCCL_DEBUG` 的日志里。看清决策之后，才知道该动哪个参数。

### 1. 先找这八行

拿到一份 `NCCL_DEBUG=INFO` 日志，不要从头读，直接 grep 这八样东西（[《NCCL 架构（上）》的「读初始化日志」一章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#十读初始化日志)里 `nccl_log_reader.py` 做的就是这个）：

| # | 日志行 | 看什么 |
|---|---|---|
| 1 | `NCCL version 2.32.3+cuda13.x` | 版本对不对；多机各节点是否一致 |
| 2 | `NCCL_XXX set by environment to …` | 生效的参数就这些，别的都是默认 |
| 3 | `Bootstrap: Using eth0:10.0.0.1<0>` | bootstrap 网口 |
| 4 | `NET/IB : Using [0]mlx5_0:1/IB [1]mlx5_1:1/IB … ; OOB eth0` | 数据网卡列表：数量、链路类型（IB/RoCE）、是否混入了不该有的 |
| ^^ | `Using network IB` | 还是 `Using network Socket`？ |
| 5 | `NET/IB : GPU Direct RDMA Enabled for HCA 0 'mlx5_0'` | 这张网卡能不能做 GDR；某张 GPU 实际用没用，看第 6 行的 `GDRDMA` 与第 7 行的 `GDR 1` |
| 6 | `Channel 00/0 : 0[0] -> 1[1] via P2P/CUMEM` | 节点内路径：P2P 还是 SHM |
| ^^ | `Channel 00/0 : 7[7] -> 8[0] [send] via NET/IB/0/GDRDMA` | 跨机路径：哪张网卡、带不带 GDRDMA |
| 7 | `Connected all rings, use ring PXN 0 GDR 1` | ring 建好；channel 数看 `Channel NN/…` 的最大编号 |
| ^^ | `Connected all trees` | tree 建好 |
| 8 | （SUBSYS 含 TUNING 时）`AllReduce: 33554432 Bytes -> Algo Ring proto Simple channel{Lo..Hi}={0..15}` | 这个大小选了什么；与曲线上的台阶对照 |

Table: INFO 日志里要找的八行

前七行都在初始化阶段，第八行在每次调用（只有 rank 0 打）。曲线异常时，几乎总能在这八行里找到与预期不符的一处。

八行都正常、性能仍然不对时，再加上 `GRAPH`、`TUNING`、`ENV` 子系统，往下查 NCCL 的选择过程（每一行的含义见[《NCCL 架构（上）》的「读初始化日志」](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#十读初始化日志)一章）：

| 日志行 | 正常时 | 不正常时怎么办 |
|---|---|---|
| 拓扑里的 `NVL[…]`、`PCI[…]` | NVLink 是「条数 × 每条带宽」，PCIe 是 Gen4 / Gen5 x16 的 24 / 48 | 少了是硬件、驱动的问题，或容器把设备藏了，用 `nvidia-smi topo -m` 对照 |
| `Pattern 4, … nChannels …, bw …` | 条数 × 每条带宽接近 NVLink（单机）或网卡（多机）的带宽，机器内类型是 `NVL` | 搜索没找到好的路；看有没有 `falling back to simple order` |
| `… coll channels, …` | 是搜索结果的 2 倍 | 被 `NCCL_MAX_NCHANNELS` 或 `maxCTAs` 压低，大消息的带宽就上不去 |
| `Enabled NCCL Func/Proto/Algo Matrix` | NVLink 机器上 LL128 是开的，NVSwitch + H100 机器上 NVLS 是开的 | 路径类型不满足，或驱动不支持；不要硬开 |
| `AllReduce: … Bytes -> Algo … proto …` | 与调优表算出来的最快组合一致或很接近 | 有 `NCCL_ALGO`、`NCCL_PROTO` 或 tuner 插件在起作用 |
| `no algorithm/protocol available` | 不出现 | `NCCL_ALGO` 或 `NCCL_PROTO` 指定了这台机器不支持的组合，或名字拼错 |
| `[Proxy Progress] Device 0 CPU core 12` | 这个核没有别的忙进程 | 用 `NCCL_PROXY_CPUSET` 换一个核 |

Table: 八行都正常时，继续查 NCCL 的选择过程

### 2. 级别

`src/debug.cc` 解析 `NCCL_DEBUG`，接受 `VERSION`、`WARN`、`ATTN`、`INFO`、`ABORT`、`TRACE`：

- 未设置：什么都不打，连版本都不打。
- `VERSION`：只打一行 `NCCL version 2.32.3+cuda13.x`。
- `WARN`：只打 `WARN` 级别——错误与异常路径。**生产默认应当是 WARN**：开销可忽略，而 hang 或性能问题时那一行 `NCCL WARN` 往往就是答案（`Cuda failure`、`Got completion from peer … with status=…`、`Attempted to merge incompatible devices`、`Connection closed by remote peer`）。
- `ATTN`：在 WARN 之外再打需要注意但不算错误的提示，例如环境变量的值非法、改用了默认值。WARN 不含它，INFO 含它。
- `INFO`：加上初始化阶段的全部决策——拓扑、ring/tree、transport、算法协议表、环境变量。这是排性能问题的级别。它在初始化时打几百到几千行，稳态时几乎不打（除非 `NCCL_DEBUG_SUBSYS` 含 `COLL`），所以排障期开着它是可以接受的。
- `ABORT`：在第一个 WARN 处 abort 进程，得到 core dump。
- `TRACE`：每一次 API 调用与内部步骤。注意 `src/include/debug.h` 里 `TRACE(...)` 宏只在编译时带 `-DENABLE_TRACE`（`make TRACE=1`）才有实体，发行版二进制里 `NCCL_DEBUG=TRACE` 只多出 `TRACE_CALL` 那一类 `NCCL CALL ncclAllReduce(...)` 的 API 调用记录，其余与 INFO 相同。

`NCCL_WARN_ENABLE_DEBUG_INFO=1` 可以与 WARN 组合使用：平时按 WARN 运行，一旦出现 WARN 就把级别提到 INFO，之后的日志会带上更多上下文。`NCCL_DEBUG_LEVELS` 用逗号追加单独的级别，例如 `NCCL_DEBUG=WARN NCCL_DEBUG_LEVELS=ATTN`。

每行日志的格式（`ncclDebugLog`）：`<hostname>:<pid>:<tid> [<cudaDev>] NCCL INFO ...`，WARN 行多出 `<file>:<line>`，WARN 与 ATTN 行默认还带时间戳（`NCCL_DEBUG_TIMESTAMP_LEVELS`）。多机排障时用 `<hostname>:<pid>` 定位到 rank，用 `[<cudaDev>]` 定位到卡。

![NCCL_DEBUG 的级别：外层包含内层](/img/in-post/nccl-tests-tuning-and-debugging-hangs-debug-levels.svg)

### 3. 子系统：`NCCL_DEBUG_SUBSYS`

`INFO` 默认只开 `INIT`、`BOOTSTRAP`、`ENV` 三个子系统。`NCCL_DEBUG_SUBSYS` 用逗号分隔选择，`^` 前缀取反。2.32.3 的完整列表：

- **INIT**：初始化流程、communicator 创建、"Connected all rings/trees"
- **COLL**：每一次集合通信调用：opCount、buffer、count、datatype、op、comm、stream（稳态大量输出）
- **P2P**：P2P transport 的连接建立（"via P2P/CUMEM"）
- **SHM**：SHM transport
- **NET**：网络 transport：设备枚举、"via NET/IB/…/GDRDMA"、各网卡的 GDR 能力
- **GRAPH**：拓扑图与搜索：ring/tree 的构造，"Ring 00 : 3 -> 0 -> 1"
- **TUNING**：算法/协议表；enqueue 时 rank 0 打 "AllReduce: N Bytes -> Algo Ring proto LL128 channel{Lo..Hi}"
- **ENV**：环境变量读取："NCCL_XXX set by environment to N"
- **ALLOC** / **ALLOC_HOST**：显存分配 / host 内存分配
- **CALL**：API 调用（TRACE 级别）
- **PROXY**：proxy 线程
- **NVLS**：NVLink SHARP
- **BOOTSTRAP**：bootstrap 网络
- **REG**：buffer 注册
- **PROFILE**：profiler 插件
- **RAS**：RAS 子系统
- **DESTROY**：communicator 的销毁、abort、revoke
- **ALL**：全部

三个常用组合：

- 排性能：`NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET,TUNING`——拓扑决策、transport、每个消息大小选了什么。
- 找"是哪一次 all_reduce"：`NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL`——`src/enqueue/enqueue.cc` 会为每次调用打 `AllReduce: opCount 3f2 sendbuff … count 6553600 datatype 7 op 0 root 0 comm 0x… [nranks=64] stream 0x…`。`opCount` 是每个 communicator 内单调递增的序号；hang 之后比较各 rank 最后一行的 `opCount`，就能看出谁少了一次（[下篇](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html)会用到）。代价是每次调用一行日志，训练时每步几百行，只在复现问题时开。
- 排网络：`NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=NET,ENV`。

![NCCL_DEBUG_SUBSYS：默认掩码与三种常用组合](/img/in-post/nccl-tests-tuning-and-debugging-hangs-subsys-matrix.svg)

### 4. 按 rank 分文件：`NCCL_DEBUG_FILE`

`NCCL_DEBUG_FILE` 指定输出文件，`ncclDebugInit` 里展开两个占位符：`%h` 主机名、`%p` 进程号（`%%` 转义为 `%`）。多机多进程时必须用它，否则 stdout 里 64 个进程的行交织在一起无法阅读：

```bash title="NCCL_DEBUG_FILE 按主机与进程分文件"
NCCL_DEBUG=INFO NCCL_DEBUG_FILE=/shared/logs/nccl.%h.%p.log
```

文件用 `setlinebuf` 行缓冲，进程崩溃时不会丢已写的行。只有 `NCCL_DEBUG` 高于 `VERSION` 时才会创建文件。注意没有 `%r`（rank）占位符——NCCL 在读这个变量时还不知道自己的 rank；要按 rank 命名，用启动器的环境变量（torchrun 的 `RANK`、mpirun 的 `OMPI_COMM_WORLD_RANK`）拼路径，例如在 wrapper 脚本里 `export NCCL_DEBUG_FILE=/shared/logs/nccl.rank${RANK}.log`。

![NCCL_DEBUG_FILE：16 个进程各写一个日志文件](/img/in-post/nccl-tests-tuning-and-debugging-hangs-debug-files.svg)

## 六、参数：改哪一个

日志说明 NCCL 选了什么，参数用来改这些选择。先看一张总表，再逐层讲每个参数作用在哪、为什么这样取。

### 1. 该动、少动、几乎不动

| 类别 | 参数 | 看到什么现象时动它 | 理由 |
|---|---|---|---|
| 生产环境应显式设置的 | `NCCL_IB_HCA` | 大消息平台低，日志里列出了管理网口或慢网卡 | 不设会枚举所有 RDMA 设备，混入慢网卡 |
| ^^ | `NCCL_SOCKET_IFNAME` | 初始化停在 `Bootstrap: Using …` | bootstrap 选错网口是初始化 hang 的第一原因 |
| ^^ | `NCCL_IB_GID_INDEX`（RoCE v2） | QP 建立失败，跨机完全不通 | 自动选择不总是对 |
| ^^ | `NCCL_IB_TC` / `NCCL_IB_SL`（RoCE 有 PFC/ECN 时） | 跨机带宽低，交换机丢包计数上升 | 流量必须落在配了无损的队列里 |
| ^^ | `NCCL_DEBUG=WARN`（生产）/ `INFO`（排障） | 不知道 NCCL 选了什么 | 见[第五章](#五日志nccl-选了什么) |
| ^^ | `NCCL_DEBUG_FILE`（多机排障时） | 日志交织，读不了 | 不然 64 个进程的日志混在一起 |
| 排障时用来对照的（跑完就撤） | `NCCL_ALGO` / `NCCL_PROTO` | 中段有凹陷，或小消息延迟高 | 确认某个算法/协议是否是问题源；确认后不要留在生产配置里 |
| ^^ | `NCCL_P2P_DISABLE` / `NCCL_SHM_DISABLE` / `NCCL_P2P_LEVEL` | 机器内平台低，日志是 `via SHM` | 确认路径选择是否是问题源 |
| ^^ | `NCCL_NET_GDR_LEVEL` | 跨机平台低，日志没有 `/GDRDMA` | 确认 GDR 是否是问题源；修法是改亲和不是放宽 level |
| ^^ | `NCCL_MIN/MAX_NCHANNELS` | 大消息平台低，`#channels` 偏少 | 确认 channel 数是否偏保守；训练里要验证重叠 |
| ^^ | `NCCL_CROSS_NIC` | rail 网络上带宽低、不稳定 | rail 网络上试 0 |
| ^^ | `NCCL_IB_QPS_PER_CONNECTION` | RoCE 上带宽时高时低 | RoCE ECMP 不均时试 2/4 |
| 几乎永远不该动 | `NCCL_NTHREADS` / `NCCL_LL128_NTHREADS` | 无 | 默认就是上限 |
| ^^ | `NCCL_BUFFSIZE` / `NCCL_LL_BUFFSIZE` | `ib_write_bw` 正常，长距离链路的平台上不去 | 只有高延迟长链路才需要 |
| ^^ | `NCCL_IB_TIMEOUT` / `NCCL_IB_RETRY_CNT` | 大规模 RoCE 上偶发重传超时 | 调大只是把"报错"变成"更久的 hang" |
| ^^ | `NCCL_NVLS_ENABLE` / `NCCL_COLLNET_ENABLE` | 怀疑 NVLS 本身有问题 | 让 NCCL 自动判断；设 0 只用于验证它是不是 bug 源 |
| ^^ | `NCCL_TOPO_FILE` | 虚拟机里探测不到拓扑 | 手写拓扑文件只用于虚拟机里探测不到拓扑的情形 |

Table: 看到什么现象动哪个参数：该动、少动、几乎不动

一条总原则：**每个改动都要用 nccl-tests 的前后两条曲线证明**，并且要看整条曲线而不是一个点。把 `NCCL_ALGO=Ring` 写进生产配置的团队，通常是三年前在某台机器上的某个消息大小上看到过 5% 的提升。

### 2. 参数怎么被读取

NCCL 的环境变量绝大多数经 `NCCL_PARAM` 宏定义（`src/include/param.h`）：

```cpp title="param.h：NCCL_PARAM 宏"
// src/include/param.h（2.32.3）
#define NCCL_PARAM(name, env, deftVal) \
  int64_t ncclParam##name() { \
    constexpr int64_t uninitialized = INT64_MIN; \
    static int8_t noCache = /*uninitialized*/ -1; \
    static_assert(deftVal != uninitialized, "default value cannot be the uninitialized value."); \
    static int64_t cache = uninitialized; \
    if (COMPILER_EXPECT(COMPILER_ATOMIC_LOAD(&cache, std::memory_order_relaxed) == uninitialized, false)) { \
      return ncclLoadParam("NCCL_" env, deftVal, uninitialized, &cache, &noCache); \
    } \
    return cache; \
  }
```

这个宏带来三个后果：

**1、值是整数，而且只读一次。** 解析用 `strtoll`（支持 `0x` 前缀），结果缓存在函数内的静态变量里。所以进程启动之后再改环境变量无效，同一进程内的两个 communicator 也不可能用不同的 `NCCL_BUFFSIZE`——要换参数只能重启进程。例外是 `NCCL_NO_CACHE`：列在里面的参数（或写 `ALL`）每次都重新读环境变量，只适合做实验。

**2、生效的参数会在日志里自报。** `ncclLoadParam`（`src/misc/param.cc`）在 `NCCL_DEBUG=INFO` 且子系统含 `ENV` 时打印 `"%s set by environment to %lld."`，所以日志开头那一串 "set by environment" 就是本次生效的全部整数参数，排障时先核对这一段：没出现在这里的参数一律是代码默认值。随 NCCL 安装的 `ncclparam -l` 可以列出它认识的参数。

**3、环境变量之外还有配置文件，优先级是固定的。** 读取经过 `ncclGetEnv`，它先调用 `initEnv`（同文件，用 `std::call_once` 保证只做一次）先读 `NCCL_CONF_FILE` 指定的文件（未设时改读 `~/.nccl.conf`，两者只读其一），最后总会再读 `/etc/nccl.conf`，每个文件里的 `KEY=VALUE` 都用 `setenv(..., 0)` 注入——**不覆盖**已有环境变量，所以优先级是 环境变量 > `NCCL_CONF_FILE`（或 `~/.nccl.conf`）> `/etc/nccl.conf` > 代码默认值。另有一层 `NCCL_ENV_PLUGIN`（`src/plugin/env.cc`），允许外部插件接管所有环境变量的读取，集群可以用它做统一配置下发。

![NCCL 参数从哪来、什么时候读：优先级与只读一次](/img/in-post/nccl-tests-tuning-and-debugging-hangs-param-priority.svg)

字符串类参数不走 `NCCL_PARAM`，而是各自 `ncclGetEnv`：`NCCL_ALGO`、`NCCL_PROTO`（`src/tuning/cost_model.cc`）、`NCCL_IB_HCA`（`src/transport/net_ib/init.cc`）、`NCCL_SOCKET_IFNAME`（`src/misc/socket.cc`）、`NCCL_NET`、`NCCL_TOPO_DUMP_FILE`（`src/init.cc`）、`NCCL_GRAPH_DUMP_FILE`（`src/graph/search.cc`）、`NCCL_TOPO_FILE`（`src/graph/topo.cc`）。`NCCL_P2P_LEVEL`、`NCCL_P2P_DISABLE`、`NCCL_NET_GDR_LEVEL` 三个走 `src/graph/paths.cc` 的 `ncclGetLevel`，既接受 `LOC/NVL/PIX/PXB/PHB/SYS` 这类路径类型名，也兼容旧式数字。

### 3. 算法与协议：`NCCL_ALGO`、`NCCL_PROTO`

2.32.3 的算法名（`src/init.cc` 的 `ncclAlgoStr`）：`Tree`、`Ring`、`CollNetDirect`、`CollNetChain`、`NVLS`、`NVLSTree`、`PAT`；协议名（`ncclProtoStr`）：`LL`、`LL128`、`Simple`。`src/tuning/cost_model.cc` 的 `parseList` 支持按原语指定与 `^` 排除：

- **NCCL_ALGO=Ring**：所有原语只用 Ring
- **NCCL_ALGO="ring;allreduce:tree"**：默认 Ring，all_reduce 用 Tree（分号分隔按原语覆盖）
- **NCCL_PROTO=^LL128**：禁用 LL128（排查 LL128 在某些 PCIe 拓扑上的正确性问题时用）
- **NCCL_PROTO="LL,Simple;allreduce:^LL"**：全局 LL+Simple，但 all_reduce 不用 LL

作用层是[《NCCL 架构（上）》的「调优表：给每种组合填延迟和带宽」一章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#九调优表给每种组合填延迟和带宽)讲的 tuning 决策：NCCL 对每个（原语、算法、协议）组合估算时间，取最小者；设置这两个变量是把某些组合从候选集里删掉。**它们是排障工具，不是调优工具**：怀疑 Tree 在某个消息大小上选错了，用 `NCCL_ALGO=Ring` 跑一遍对照就能确认；确认之后正确的动作是把结论反馈到 tuner plugin（`NCCL_TUNER_PLUGIN`）或升级 NCCL，而不是在生产环境固定一个算法——固定算法会让另一段消息大小变差。

![NCCL_ALGO / NCCL_PROTO 是从候选表里删格子](/img/in-post/nccl-tests-tuning-and-debugging-hangs-algo-proto.svg)

### 4. 并行度：`NCCL_MIN_NCHANNELS`、`NCCL_MAX_NCHANNELS`、`NCCL_NTHREADS`

`NCCL_MIN_NCHANNELS`、`NCCL_MAX_NCHANNELS`（`src/graph/connect.cc`）限定 channel 数的范围，上限是 `MAXCHANNELS` = 64（`src/include/device.h`）。`NCCL_MIN_CTAS`、`NCCL_MAX_CTAS` 是同一件事的另一组名字，写进 communicator 的 `config`，所以也能在 PyTorch 里按进程组设；两组都设时，下限取大的、上限取小的。每个 channel 是一个独立的 ring/tree 加一组 CUDA block 加自己的 buffer；channel 多，带宽高（更多 SM、更多并发的 NIC QP），但小消息延迟略增、占用的 SM 更多、与计算 kernel 的争抢更明显。[《PyTorch 的通信栈》的「async_op=True 与计算通信重叠」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#六async_optrue-与计算通信重叠)讨论重叠时讲过：训练里通信 kernel 多占一个 SM 就少一个 SM 给 GEMM。

`NCCL_NTHREADS`（`src/tuning/tuning_general.cc`）是每个 channel 的 CUDA block 线程数，默认就是上限 512，可设 64～512 之间 32 的倍数；LL128 由 `NCCL_LL128_NTHREADS` 单独控制，上限 640。几乎没有理由手动设。

这三者是"两种账"冲突最直接的例子：带宽的账要 channel 多，延迟的账和计算重叠的账要 channel 少。nccl-tests 的大消息平台上不去时可以试 `NCCL_MAX_NCHANNELS=32` 看看是否有提升，有则说明拓扑探测给的默认 channel 数偏保守；但在训练里应该用 profiler 验证通信与计算的重叠没有变差再决定。

![channel 的组成，以及 16 与 32 个 channel 各占多少 SM](/img/in-post/nccl-tests-tuning-and-debugging-hangs-channels.svg)

### 5. 缓冲：`NCCL_BUFFSIZE`

`NCCL_BUFFSIZE`（`src/init.cc`）是每个 channel 每个方向的 Simple 协议 buffer，默认 `DEFAULT_BUFFSIZE` = 4 MiB，分成 `NCCL_STEPS` 个 slot 做流水。它决定了一条连接上最多有多少字节在途：发送方最多比对端确认过的进度超前 `NCCL_STEPS` = 8 个 slot（`src/device/prims_simple.h` 的 `waitPeer`），也就是整块 4 MiB。线路不空转要求在途字节不少于 β × 延迟：跨机 α ≈ 10 µs、β = 50 GB/s 时是 500 KB，约一个 512 KB 的 slot；整块 4 MiB 按 50 GB/s 能盖住约 84 µs 的延迟。长距离（跨机房、高延迟 RoCE）链路上延迟超过这个量级，带宽平台上不去、且 `ib_write_bw` 正常，可以试 8 MiB 或 16 MiB；节点内 NVLink 上改它几乎没有效果。`NCCL_LL_BUFFSIZE`、`NCCL_LL128_BUFFSIZE` 同理但更少需要动。

![NCCL_BUFFSIZE：8 个 slot 流水，在途数据要盖住一步延迟](/img/in-post/nccl-tests-tuning-and-debugging-hangs-buffsize.svg)

### 6. 路径选择：`NCCL_P2P_LEVEL`、`NCCL_P2P_DISABLE`、`NCCL_SHM_DISABLE`、`NCCL_NET_GDR_LEVEL`

这组变量作用在[《NCCL 架构（上）》的「连接与 buffer：怎样连到对端」一章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#七连接与-buffer怎样连到对端)讲的 transport 选择上，取值是[《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》的「读拓扑：两个设备之间走哪条路」一节](/hardware-interconnect-pcie-nvlink-and-topology.html#六读拓扑两个设备之间走哪条路)里那套路径类型（`src/graph/topo.cc` 的 `topoPathTypeStr`：`LOC NVL NVB C2C PIX PXB P2C PXN PHB SYS NET DIS`）：

- `NCCL_P2P_LEVEL`：两张 GPU 距离不超过这个级别才用 CUDA P2P（NVLink 或 PCIe 直通），否则走 SHM。默认 `PXB`（`src/graph/paths.cc` 的 `p2pLevel = PATH_PXB`），即同一 PCIe switch 下允许，跨 CPU（PHB、SYS）不允许——因为跨 CPU 的 P2P 在很多平台上比经 host 内存中转还慢。`NCCL_P2P_DISABLE=1` 等价于 `NCCL_P2P_LEVEL=LOC`。
- `NCCL_SHM_DISABLE=1`（`src/transport/shm.cc`）禁用共享内存传输，两张不能 P2P 的 GPU 会被迫走网络（哪怕在同一台机器上）。只在怀疑 SHM 路径有 bug 时用。
- `/dev/shm` 不只给 SHM transport 用：只要有需要 proxy 推进的连接（跨机的 NET 连接都是），每个进程的 proxy 线程就把待处理操作的池建在 `/dev/shm/nccl-XXXXXX` 里（`src/proxy.cc` 的 `proxyProgressInit`），这个池按上限静态分配 `MAX_OPS_PER_PEER × NCCL_MAX_LOCAL_RANKS` = 2048 × 144 个 `ncclProxyOp`。不用 cuMem 时，SHM transport 的缓冲也在这里。Docker 默认只给容器 64 MB 的 `/dev/shm`，`fallocate` 扩不上去，NCCL 初始化失败，日志是 `Error: failed to extend /dev/shm/nccl-… to … bytes`（`src/os/linux.cc`）。所以设 `NCCL_SHM_DISABLE=1` 绕不过去，要给容器 `--shm-size=1g`（NCCL 文档的推荐值）或 `--ipc=host`。
- `NCCL_NET_GDR_LEVEL`：GPU 与网卡距离不超过这个级别才启用 GPUDirect RDMA，默认也是 `PXB`（`netGdrLevel = PATH_PXB`）。GPU 和网卡跨了 CPU 时默认关 GDR，日志里那条 `[send] via NET/IB/…` 后面没有 `/GDRDMA`，数据经 host 内存中转，跨机 busbw 掉到 PCIe/内存拷贝的水平。**正确的修法是让 GPU 用对的网卡**（拓扑亲和、`NCCL_IB_HCA`），而不是把 level 放宽到 `SYS`——放宽后 GDR 跨 CPU 通常比不开还慢。

![NCCL_P2P_LEVEL 与 NCCL_NET_GDR_LEVEL：路径距离的阈值](/img/in-post/nccl-tests-tuning-and-debugging-hangs-path-ladder.svg)

### 7. 网络：`NCCL_IB_HCA`、`NCCL_IB_GID_INDEX`、`NCCL_IB_TC`、`NCCL_IB_QPS_PER_CONNECTION`、`NCCL_IB_SPLIT_DATA_ON_QPS`

全部在 `src/transport/net_ib/` 目录：

- `NCCL_IB_HCA`：限定 NCCL 使用的 IB 设备与端口，逗号分隔，`mlx5_0:1` 形式指定端口；前缀 `^` 排除、`=` 精确匹配（否则是前缀匹配，`mlx5_1` 会同时匹配 `mlx5_1` 和 `mlx5_10`）。生产环境**应当显式设置**：不设时 NCCL 会枚举所有 `ibv_get_device_list` 返回的设备，包括存储网、管理网上的 RoCE 网卡，出现 `Attempted to merge incompatible devices … Try selecting NICs of only one link type using NCCL_IB_HCA` 的告警或直接把流量分到慢网卡上。
- `NCCL_IB_GID_INDEX`：RoCE v2 必须指定正确的 GID index（对应 RoCE v2 + IPv4 的那一项，`show_gids` 可查）；IB 上不需要。设错的症状是 QP 建立失败或跨机完全不通。默认 -1 表示自动选择，多数 rdma-core 版本能选对，但混合 v1/v2 的环境仍需手动。
- `NCCL_IB_TC`：Traffic Class，RoCE 上用于把 NCCL 流量映射到配置了 PFC/ECN 的优先级队列（常见值 106 对应 DSCP 26），必须与交换机配置一致；IB 上一般不用。`NCCL_IB_SL` 是 IB 上的对应物。
- `NCCL_IB_QPS_PER_CONNECTION`（默认 1）：每个连接开几条 QP。多条 QP 在有多路径（ECMP）的以太网 fabric 上可以把一条流打散到多条链路，缓解哈希冲突；`NCCL_IB_SPLIT_DATA_ON_QPS`（默认 0）决定是把每个消息切开分到各 QP（1）还是各消息轮转（0）。IB fabric 有自适应路由时不需要；RoCE 上遇到多机带宽不稳、且交换机侧看到链路利用不均时试 2 或 4。
- 同文件里还有 `NCCL_IB_TIMEOUT`（默认 20）、`NCCL_IB_RETRY_CNT`（默认 7）、`NCCL_IB_AR_THRESHOLD`、`NCCL_IB_PCI_RELAXED_ORDERING`、`NCCL_IB_ROCE_VERSION_NUM`、`NCCL_IB_MERGE_NICS`；除 timeout 在大规模 RoCE 上偶尔需要调大之外，其余按默认。

![NCCL_IB_HCA 的四种写法各选中哪些网卡](/img/in-post/nccl-tests-tuning-and-debugging-hangs-ib-hca.svg)

![NCCL_IB_QPS_PER_CONNECTION：多条 QP 打散到多条路径](/img/in-post/nccl-tests-tuning-and-debugging-hangs-qps-ecmp.svg)

### 8. Socket 与 bootstrap：`NCCL_SOCKET_IFNAME`、`NCCL_SOCKET_NTHREADS`、`NCCL_NSOCKS_PERTHREAD`

`NCCL_SOCKET_IFNAME`（`src/misc/socket.cc` 的 `ncclFindInterfaces`）指定 bootstrap（交换 `ncclUniqueId` 之后建立 out-of-band 连接）以及 Socket transport 用的网口，支持前缀匹配与 `^` 排除。设错的典型症状是初始化 hang 在 bootstrap 阶段（`NCCL_DEBUG=INFO` 停在 `Bootstrap: Using <ifname>` 之后不动）或者选中了 docker0 之类不可路由的接口。它**不影响** IB 数据路径的选择——那是 `NCCL_IB_HCA` 的事。

`NCCL_SOCKET_NTHREADS`、`NCCL_NSOCKS_PERTHREAD`（`src/transport/net_socket.cc`）只在数据走 Socket transport 时有意义：多线程多 socket 才能把 TCP 推到接近线速。如果你在 IB/RoCE 集群上发现自己需要调它们，说明数据根本没走 RDMA，先回去看 "Using network" 那一行。

![NCCL_SOCKET_IFNAME 选 bootstrap 网口，NCCL_IB_HCA 选数据网卡](/img/in-post/nccl-tests-tuning-and-debugging-hangs-ifname.svg)

### 9. 特殊功能：`NCCL_CROSS_NIC`、`NCCL_NVLS_ENABLE`、`NCCL_COLLNET_ENABLE`

- `NCCL_CROSS_NIC`（`src/graph/search.cc`，默认 2）：ring 跨机时是否允许从一张网卡出、另一张网卡进。0 强制同网卡（rail-optimized 网络，即每张网卡接到独立的 leaf 交换机时应设 0）；1 允许；2 让 NCCL 按拓扑决定。设错在 rail 网络上会让流量跨 spine，多机 busbw 下降且不稳定。
- `NCCL_NVLS_ENABLE`（`src/transport/nvls.cc`，默认 2 = 自动）：Hopper 及之后 + NVSwitch 上启用 NVLink SHARP（多播归约）。如果[第三章第 3 小节](#3-参考线正常的机器应该测出多少)的参考线上看到 H100 单机平台明显低于 370 GB/s（370 大致是 Ring 与 NVLS 的分界：超过它基本就能确定 NVLS 在工作），日志里又没有 `NVLS multicast support is available`，检查驱动版本与 Fabric Manager。
- `NCCL_COLLNET_ENABLE`（`src/init.cc`）：启用 SHARP（IB 交换机内归约）之类的 CollNet 插件，需要网络侧支持与 `NCCL_NET_PLUGIN`；一般集群不具备，保持默认。

![rail 网络上的 NCCL_CROSS_NIC：0 走同一条 rail，1 可能绕上 spine](/img/in-post/nccl-tests-tuning-and-debugging-hangs-cross-nic.svg)

## 七、曲线正常，训练还是慢

### 1. 三种原因

nccl-tests 给出的是"这台机器、这个 NCCL、这个消息大小"的上限。训练时实际拿到的通常更低。差距来自三处：

- 计算 kernel 与通信 kernel 争 SM（[《PyTorch 的通信栈》的「async_op=True 与计算通信重叠」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#六async_optrue-与计算通信重叠)）；
- 框架把 buffer 切成了比拐点小的块；
- 多个 communicator（DP、TP、PP 各一个）的流量叠加在同一条链路上。

所以 nccl-tests 的正确用法是**基线**：它排除框架因素后告诉你硬件加 NCCL 能到哪里；训练 profiler 里的通信 kernel 时长与它比，差距就是框架侧要解释的部分。

### 2. 几个通信组共用一张网卡：字节加起来算

第三处在多维并行里最容易被算错。以 8 卡节点、TP = 8 占满一个节点为例，TP 之外的每个维度都是"每节点一个 rank"的跨节点组，它们的流量全部压在同一张网卡上：

| 通信组 | 典型原语 | 走的链路 |
|---|---|---|
| TP（节点内 8 卡） | all_reduce<br/>序列并行时的 all_gather / reduce_scatter | NVLink |
| DP / FSDP（每节点一个 rank） | reduce_scatter、all_gather | 每 GPU 的网卡 |
| PP（相邻 stage 在不同节点） | send / recv | 每 GPU 的网卡 |
| CP（context parallel，ring attention） | send / recv | 每 GPU 的网卡 |

Table: TP = 8 占满节点时各通信组占用的链路

同一条链路上同时在飞的流量分享同一个 β，分属不同 communicator 并不会让带宽叠加。一段时间窗口里经过某张网卡的所有字节决定了这段时间的下限：

$$
T \ge \frac{\sum_i S_i^{\text{NIC}}}{\beta_{\text{NIC}}}
$$

其中 $$S_i^{\text{NIC}}$$ 是第 i 个组在这段时间里经这张网卡发出的字节数，集合通信按算法折算（ring 的 reduce_scatter 是 $$\frac{n-1}{n}S$$）。算一个例子（示意数字）：16 个节点，每 GPU 网卡 $$\beta \approx 45$$ GB/s；FSDP 组 $$n = 16$$，一次 reduce_scatter 输入 2 GB，经网卡发出 $$\frac{15}{16} \times 2 = 1.875$$ GB，单独跑约 41.7 ms；同一窗口里 PP 向下一个 stage 发 0.45 GB 激活，单独跑约 10 ms。两者叠在一起，下限是 $$(1.875 + 0.45) / 45 \approx 51.7$$ ms。profiler 里看到 reduce_scatter 用了 50 ms，按单组的 nccl-tests 基线会误判成"NCCL 慢了 20%"，实际是 PP 分走了网卡。

![FSDP 与 PP 共享一张网卡：时间下限按字节之和算](/img/in-post/nccl-tests-tuning-and-debugging-hangs-nic-share.svg)

**说明**：

- 重叠只能把通信藏到计算后面，藏不到同一条链路上的另一组通信后面。先看框架的调度让哪些组落在同一窗口：FSDP 的预取深度、PP 的 1F1B 时序、CP 每层的 ring 步数。
- 每个 communicator 各自启动 kernel、各占 nChannels 个 SM，两组同时在跑就是两份 SM 占用。PyTorch 可以按进程组限制：`dist.ProcessGroupNCCL.Options()` 的 `config.max_ctas` / `config.min_ctas` 对应 `ncclConfig_t` 的 `maxCTAs` / `minCTAs`，`config.cta_policy` 对应 `CTAPolicy`。环境变量 `NCCL_MAX_CTAS`、`NCCL_CTA_POLICY` 则会覆盖进程里所有 communicator 的设置（`src/init.cc`）。
- `is_high_priority_stream`（或 `TORCH_NCCL_HIGH_PRIORITY`）只决定 SM 空出来时谁先上，不改变网卡上两组流量各占多少。
- 网卡上的份额要靠网络 QoS：`config.traffic_class` 对应 `ncclConfig_t.trafficClass`，NCCL 把它用作 IB 的 service level 和 RoCE 的 traffic class（`src/transport/net_ib/`，设了 `NCCL_IB_SL` / `NCCL_IB_TC` 时以环境变量为准），还需要交换机为不同的值配好队列和权重。

## 八、「慢」的判别树

### 1. 从曲线偏在哪一段查起

先看曲线偏在哪一段，再按这一段往下查：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：「慢」的判别树——先和参考线比出偏在哪一段，跨机再先用 ib_write_bw 把网络本身排除
flowchart TB
    START["<b>先做基线</b><br/>• nccl-tests 单机、多机各一条曲线<br/>• 与第三、四章的参考线、cost_model 预测比<br/>• 跨机时另测两机之间的 ib_write_bw"]
    START --> Q1{"偏在哪一段？"}
    Q1 -->|"右端平台低，节点内"| IN["<b>节点内路径或 channel</b><br/>• topo -m：GPU 间是 NV# 还是 PIX / PXB / SYS<br/>• 日志是 via P2P 还是 via SHM<br/>• channel 数是否明显偏少<br/>• H100 没有 NVLS 那行：查驱动、Fabric Manager"]
    Q1 -->|"右端平台低，跨机"| Q2{"ib_write_bw 正常？"}
    Q2 -->|"不正常"| NET["<b>网络本身</b><br/>• 链路速率、PFC / ECN、丢包计数<br/>• 不是 NCCL 的问题"]
    Q2 -->|"正常"| X["<b>NCCL 没用好网络</b><br/>• Using network Socket：没走 RDMA<br/>• 日志没有 GDRDMA：修 GPU 与网卡的亲和<br/>• 网卡少于 GPU 或混入慢网卡：NCCL_IB_HCA<br/>• 时高时低：QPS_PER_CONNECTION<br/>• 或 CROSS_NIC=0"]
    Q1 -->|"左端整体偏低"| S["<b>小消息延迟</b><br/>• -U 1 的 proto 应为 LL / LL128<br/>• 进程与 GPU、网卡是否同 NUMA<br/>• proxy 线程是否被抢占"]
    Q1 -->|"曲线正常，训练慢"| FW["<b>框架侧</b><br/>• 小消息没合并：bucket、FSDP 策略<br/>• 多个组共享网卡、争 SM"]
    classDef dec fill:#fff8e1,stroke:#f9a825;
    classDef leaf fill:#e3f2fd,stroke:#1565c0;
    class Q1,Q2 dec;
    class IN,NET,X,S,FW leaf;
```

### 2. 图里没展开的检查项

- **机器内平台低**
  - NVLink 是否降级：`nvidia-smi nvlink -s`
  - 日志是 `via SHM/…`：P2P 被禁或 level 不够，查 `NCCL_P2P_LEVEL`、`NCCL_P2P_DISABLE`、IOMMU、ACS
  - channel 数明显少于预期：用 `NCCL_MAX_NCHANNELS` 对照，怀疑拓扑探测时用 `NCCL_TOPO_DUMP_FILE` 看 XML
- **跨机平台低**
  - `Using network Socket`：查 libibverbs、驱动、`NCCL_IB_DISABLE`、容器里有没有 `/dev/infiniband`
  - 没有 `/GDRDMA`：查 nvidia-peermem 或 DMA-BUF 是否加载、GPU 与网卡是否同一个 PCIe switch；修亲和，不要放宽 level
  - `via NET/IB/<dev>` 的网卡与 GPU 不亲和：拓扑探测或容器拓扑可见性的问题，`NCCL_TOPO_FILE` 兜底
  - RoCE 上 `port_rcv_errors` 或交换机丢包计数上升：PFC / ECN 没配好，或 `NCCL_IB_TC` 与交换机队列不一致
  - 时高时低：ECMP 哈希不均，`NCCL_IB_QPS_PER_CONNECTION=2/4`；rail 网络上 `NCCL_CROSS_NIC=0`
  - 都正常，平台仍比参考线低一两成以上：`NCCL_BUFFSIZE`（高延迟链路）、NCCL 版本、固件
- **小消息延迟高**
  - proto 是 Simple：查 `NCCL_PROTO` 是否被设置、LL128 是否被拓扑禁用
  - 绑核用 numactl / taskset 核对；top 看 CPU 是否满载，训练时给 NCCL 预留核
- **曲线正常，训练慢**
  - 小消息没合并：DDP 的 bucket、FSDP 的 reshard 策略、函数式集合通信的重排
- **多机远差于单机除以节点数**
  - 跨机的每一项，加上每台机器的网卡数是否少于 GPU 数、`NCCL_CROSS_NIC`

### 3. 回答核心问题

> 一台 8 卡 H100 机器，8 GB 消息测出 300 GB/s。

**1、慢。** 8 GB 远在 90% 平台（约 80 MB）右边，读到的就是平台。正常值是 350–480 GB/s：Ring 约 360–375，NVLS 约 470–482。

**2、慢在链路或 channel 这一层，和延迟无关。** 右端平台只由 β 决定，机器内也没有网卡的事。两件事要分开看：

- 没有走 NVLS，只解释得了从 480 降到 370 左右。日志里没有 `NVLS multicast support is available`，就查驱动和 Fabric Manager。
- 从 370 再降到 300，说明 Ring 自己也没跑满。先看 `-U 1` 的 `#channels`，再看 `nvidia-smi nvlink -s` 和 NCCL 拓扑里 `NVL[…]` 的条数。例如 H100 有 18 条 NVLink，NCCL 按每条单向 20.6 GB/s 的有效带宽计算（`src/graph/topo.h`），18 条约 370 GB/s；如果掉了 3 条，15 × 20.6 ≈ 309 GB/s，和测出来的 300 接近。这只是一种可能，要用 `nvlink -s` 确认。
- 若走了 SHM 或 PCIe，平台只有几十 GB/s，不会是 300。

**3、一次只改一处，用整条曲线证明。** channel 偏少就用 `NCCL_MIN_NCHANNELS` 对照；NVLink 掉了是硬件问题，改参数没有用。改完重跑同一条扫描，看左端和中段有没有变差，不要只看 8 GB 这一个点。

**4、曲线正常而训练慢，查框架。** 先看通信 kernel 的消息大小是不是都在拐点左边，再把同一时间窗口里经过同一张网卡的字节加起来，除以带宽，和实测时长比（[第七章](#七曲线正常训练还是慢)）。

## 九、本文小结

### 1. 要点回顾

- **nccl-tests**
  - 总 rank 数 = 进程 × `-t` × `-g`；`-b`/`-e`/`-f` 扫描，`-n`/`-w` 迭代预热（`-w` 默认仅 1），`-c 0` 关校验测性能；algo/proto/channel 加 `-U 1` 看；多机不必有 MPI，`NCCL_COMM_ID` 加 rank 环境变量即可
  - busbw = algbw × 系数（all_reduce 2(n-1)/n，all_gather/reduce_scatter/all_to_all (n-1)/n，broadcast 1），以各 `src/*.cu` 的 `*GetBw` 为准；只有 busbw 能和硬件比
- **曲线**
  - 左端斜线高度看 α（直接看 time 列），右端平台看 β，拐点 S_knee = n·α·β，到 90% 平台约 9·S_knee；α 是**每步/每跳**（NCCL 另有整次调用的 `baseLatencies`），β 是 **ring 上每一跳的总带宽**（跨机时是整节点网卡之和）
  - 8×H100 节点内 Ring（β≈370）≈ 9 MB 拐点、~80 MB 接近平台，NVLS（β≈480）≈ 12 MB、~105 MB；64 卡跨机（α≈3.9 µs、β≈370）≈ 92 MB 拐点、~830 MB 接近平台（典型值，非实测）
- **参考线**（节点内与跨机 H100 两行对照公开 nccl-tests 输出，其余为估算）
  - 节点内：8×H100 NVSwitch 350–480 GB/s（Ring 约 360–375、NVLS 约 470–482，可超单向 450）；8×A100 220–240；PCIe-only 10–25
  - 跨机 busbw：2 节点 ×8 H100 NDR 330–470；HDR 约 195；每节点 1 张 NDR 45–50
  - ring 的跨机 busbw 上限 = 整节点网卡总带宽（单向），不是单张网卡的 50 GB/s：8 张 NDR 是 400
  - 多个通信组共用一张网卡时带宽不叠加：一个窗口的下限 = 经这张网卡的字节总和 / β；SM 份额用进程组的 `config.max_ctas` 限，网卡份额靠 `config.traffic_class` 加交换机 QoS
- **参数**
  - `NCCL_PARAM` 整数、只读一次（`NCCL_NO_CACHE` 除外）、优先级 env > `NCCL_CONF_FILE` > `~/.nccl.conf` > `/etc/nccl.conf` > 默认
  - 字符串类走 `ncclGetEnv`；`P2P_LEVEL`/`NET_GDR_LEVEL` 走 `ncclGetLevel` 接受路径类型名
  - 应设：`IB_HCA`、`SOCKET_IFNAME`、`GID_INDEX`/`TC`（RoCE）、`DEBUG`、`DEBUG_FILE`
  - 对照用：`ALGO`/`PROTO`、`P2P`/`SHM`/`GDR`、`NCHANNELS`、`CROSS_NIC`、`QPS`
  - 几乎不动：`NTHREADS`、`BUFFSIZE`、`IB_TIMEOUT`
  - 容器：proxy 的操作池（以及不用 cuMem 时的 SHM 缓冲）在 `/dev/shm`，Docker 默认 64 MB 不够，给 `--shm-size=1g` 或 `--ipc=host`
- **日志**
  - WARN 生产、INFO 排障（默认子系统 INIT,BOOTSTRAP,ENV）、TRACE 需 `-DENABLE_TRACE`
  - SUBSYS 选 GRAPH/NET/TUNING/COLL；`DEBUG_FILE` 的 `%h`/`%p`；八行速查
### 2. 检查项

「慢」按这个顺序看：

| # | 项 | 看什么 |
|---|---|---|
| 1 | 版本与库 | ldd 确认 libnccl.so<br/>日志 "NCCL version"<br/>各节点一致 |
| 2 | 进程与硬件 | 进程数对不对<br/>nvidia-smi（Xid、降频、掉卡）<br/>dmesg<br/>ibstat State/Rate |
| 3 | 容器 | `/dev/infiniband` 挂进来没有<br/>`IPC_LOCK` 和够大的 `ulimit -l` 有没有其中之一<br/>`/dev/shm` 多大（Docker 默认 64 MB）<br/>宿主机加载了 `nvidia-peermem` 或可用 DMA-BUF |
| 4 | 路径 | INFO 日志：Using network IB？via P2P 还是 SHM？GDRDMA 有没有？网卡与 GPU 亲和对不对？ |
| 5 | 参数 | "set by environment" 列表：有没有三年前留下的 NCCL_ALGO=Ring |
| 6 | 曲线 | nccl-tests 单机 + 多机，与参考线、与 cost_model 比：平台低 → β 问题<br/>左端低 → α 问题<br/>中段 → 切换点 |
| 7 | 记录 | 每次结论连同 topo -m、环境变量、版本一起归档 |

Table: 「慢」的检查项

### 3. 参数与日志：谁创建、活在哪、活多久

「改了环境变量却没生效」「日志找不到是哪个 rank 的」这类困惑，来自搞混了它们的生命周期：

| 对象 | 谁创建 | 活在哪 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| `NCCL_*` 整数参数 | 第一次调用对应的 `ncclParamXxx()` 时读环境变量并缓存（NCCL `src/misc/param.cc` 的 `ncclLoadParam`） | 进程内的静态变量 | 进程生命周期；启动后改环境变量无效，同一进程里两个 communicator 也取不到不同值（除非用 `NCCL_NO_CACHE` 点名不缓存） | 本进程的 NCCL；`NCCL_DEBUG=INFO` 的 `set by environment` 行把生效值打出来 |
| `NCCL_CONF_FILE` / `~/.nccl.conf` 里的值 | `initEnv`（同文件，`std::call_once`）在首次读参数时注入一次，用 `setenv(..., 0)` 不覆盖已有环境变量 | 进程的环境变量表 | 进程生命周期 | 本进程；优先级低于真正的环境变量 |
| `NCCL_DEBUG` 日志 | 每个进程的 NCCL（`src/debug.cc` 的 `ncclDebugInit`） | stdout，或 `NCCL_DEBUG_FILE` 展开 `%h` / `%p` 后的文件 | 文件持久，一进程一份 | 能读到文件的人；没有 rank 占位符，按 rank 命名要自己拼 |

Table: 参数与日志：谁创建、活在哪、活多久、谁能看见

### 4. 源码与工具位置

<details markdown="1"><summary>展开：本篇涉及的源码文件与工具</summary>

| 项目 | 路径 | 关键函数 / 内容 |
|---|---|---|
| nccl-tests 2.22.0 | `src/common.cu` | `getopt_long` 参数表与 usage<br/>参数默认值<br/>`run()`<br/>`NCCL_TESTS_MIN_BW`<br/>`CheckDelta` |
| ^^ | `src/control_mpi.h` · `src/control_env.h` | 多进程的 rank 发现、uniqueId 分发、结果汇总：MPI 版与环境变量版 |
| ^^ | `src/common.h` | `NCCL_TESTS_VERSION` |
| ^^ | `src/util.cu` | `writeResultHeader` 列名；`writeResultFooter` 的 "Out of bounds values" / "Avg bus bandwidth" |
| ^^ | `src/all_reduce.cu` 等 | `*GetBw`：algbw → busbw 的系数 |
| ^^ | `verifiable/verifiable.cu` | `ncclVerifiablePrepareInput` / `ncclVerifiableVerify`（精确校验；avg 放宽 2 ulp） |
| ^^ | `README.md` · `doc/PERFORMANCE.md` | 编译选项 `MPI=1`<br/>Arguments 与默认值<br/>busbw 的推导 |
| NCCL 2.32.3 | `src/include/param.h` · `src/misc/param.cc` | `NCCL_PARAM` 宏<br/>`ncclLoadParam`<br/>`initEnv` 与 `NCCL_CONF_FILE`<br/>`ncclGetEnv` |
| ^^ | `src/param/` | `NCCL_NO_CACHE`；`ncclparam` 命令行工具 |
| ^^ | `src/plugin/env.cc` | `NCCL_ENV_PLUGIN` |
| ^^ | `src/debug.cc` · `src/include/debug.h` | `ncclDebugInit`：`NCCL_DEBUG` 级别、`NCCL_DEBUG_SUBSYS`、`NCCL_DEBUG_FILE` 的 `%h`/`%p`<br/>`ncclDebugLog` 行格式<br/>TRACE 需 `ENABLE_TRACE` |
| ^^ | `src/tuning/cost_model.cc` · `tuning_general.cc` | `NCCL_ALGO` / `NCCL_PROTO` 的 `parseList`<br/>`hwLatencies`、`baseLatencies` 常数表<br/>`NCCL_NTHREADS` |
| ^^ | `src/graph/connect.cc` | `NCCL_MIN_NCHANNELS` / `NCCL_MAX_NCHANNELS` |
| ^^ | `src/graph/paths.cc` | `ncclGetLevel`<br/>`NCCL_P2P_LEVEL` / `NCCL_P2P_DISABLE` / `NCCL_NET_GDR_LEVEL` |
| ^^ | `src/graph/topo.cc` | `topoPathTypeStr`（LOC NVL … SYS）；`NCCL_TOPO_FILE` |
| ^^ | `src/graph/search.cc` | `NCCL_CROSS_NIC`；`NCCL_GRAPH_DUMP_FILE` |
| ^^ | `src/init.cc` | `NCCL_BUFFSIZE`<br/>`NCCL_COLLNET_ENABLE`<br/>`NCCL_TOPO_DUMP_FILE`<br/>`NCCL_NET`<br/>`ncclAlgoStr`/`ncclProtoStr` |
| ^^ | `src/transport/net_ib/` | `NCCL_IB_HCA` 解析（`^` 与 `=`）<br/>`IB_GID_INDEX` / `IB_TC` / `IB_SL` / `IB_QPS_PER_CONNECTION` / `IB_SPLIT_DATA_ON_QPS` / `IB_TIMEOUT` / `IB_RETRY_CNT`<br/>"NET/IB : Using …" |
| ^^ | `src/transport/net.cc` · `p2p.cc` · `shm.cc` | "via NET/IB/…/GDRDMA" · "via P2P/…" · "via SHM/…" |
| ^^ | `src/transport/nvls.cc` | `NCCL_NVLS_ENABLE` |
| ^^ | `src/transport/net_socket.cc` · `src/misc/socket.cc` | `NCCL_SOCKET_NTHREADS` / `NCCL_NSOCKS_PERTHREAD`；`NCCL_SOCKET_IFNAME` |
| ^^ | `src/enqueue/enqueue.cc` | COLL 日志的 opCount 行；TUNING 日志的 "N Bytes -> Algo … proto …" |

Table: 本篇涉及的源码与工具位置

</details>

### 5. comm-probe 本篇增量：`sweep.sh`

`sweep.sh` 对一组原语跑 nccl-tests 扫描、解析成 CSV、画出 busbw 曲线并叠上[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)里 `cost_model.py` 的 ring 预测：

```bash title="comm-probe/sweep.sh"
#!/usr/bin/env bash
# comm-probe/sweep.sh — nccl-tests 扫描 → CSV → 图
# 用法: sweep.sh [-c all_reduce,all_gather] [-g 8] [-b 8] [-e 8G] [-m "mpirun -np 16 -N 8 --hostfile hosts"]
#       环境: NCCL_TESTS_BIN=nccl-tests/build  ALPHA_US=3 BETA_GBS=370（预测线用；跨机、每节点 8 卡时 ALPHA_US 取 3.9）
set -euo pipefail
COLLS="all_reduce"; NGPUS=8; MINB=8; MAXB=8G; LAUNCHER=""; ITERS=20; WARM=5
while getopts "c:g:b:e:m:n:w:" o; do case $o in
  c) COLLS=$OPTARG;; g) NGPUS=$OPTARG;; b) MINB=$OPTARG;; e) MAXB=$OPTARG;;
  m) LAUNCHER=$OPTARG;; n) ITERS=$OPTARG;; w) WARM=$OPTARG;; esac; done
BIN=${NCCL_TESTS_BIN:-./nccl-tests/build}
OUT=${OUT:-sweep_$(hostname -s)_$(date +%Y%m%d_%H%M%S)}; mkdir -p "$OUT"
# 记录环境：没有这些，三个月后无法解释两条曲线为什么不同
{ nvidia-smi topo -m; nvidia-smi --query-gpu=name,driver_version --format=csv; env | grep '^NCCL_' || true; \
  ldd "$BIN/all_reduce_perf" | grep nccl; } > "$OUT/env.txt" 2>&1
[ -n "$LAUNCHER" ] && G=1 || G=$NGPUS          # mpirun 下每进程一卡
echo "coll,nranks,size_bytes,count,type,time_us,algbw_gbs,busbw_gbs,wrong" > "$OUT/sweep.csv"
for coll in ${COLLS//,/ }; do
  log="$OUT/$coll.log"
  NCCL_DEBUG=${NCCL_DEBUG:-WARN} $LAUNCHER "$BIN/${coll}_perf" -b "$MINB" -e "$MAXB" -f 2 -g "$G" \
      -n "$ITERS" -w "$WARM" -c 0 -T 600 2>&1 | tee "$log"
  # 数据行以数字开头；取 out-of-place 的 size count type time algbw busbw #wrong（第 1,2,3,6,7,8,9 列）
  nranks=$(grep -c '^#  Rank ' "$log" || echo "$NGPUS")
  awk -v c="$coll" -v n="$nranks" '$1 ~ /^[0-9]+$/ {printf "%s,%s,%s,%s,%s,%s,%s,%s,%s\n", c,n,$1,$2,$3,$6,$7,$8,$9}' \
      "$log" >> "$OUT/sweep.csv"
  grep -E "Out of bounds|Avg bus bandwidth" "$log" >> "$OUT/summary.txt" || true
done
python3 "$(dirname "$0")/plot_sweep.py" "$OUT/sweep.csv" --alpha-us "${ALPHA_US:-3}" --beta-gbs "${BETA_GBS:-370}" -o "$OUT/busbw.png"
echo "done: $OUT"
```

`plot_sweep.py` 读 CSV，按原语画 busbw 对 size 的对数曲线，并叠上 ring 预测（与 `cost_model.py` 的 `ring_allreduce_time` 公式相同，这里内联以便脚本独立运行）：

```python title="comm-probe/plot_sweep.py"
#!/usr/bin/env python3
# comm-probe/plot_sweep.py
import argparse, csv, collections
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def ring_allreduce_busbw(n, S, alpha, beta):
    """《集合通信原语与代价模型》里 cost_model.py 的 ring 公式：T = 2(n-1)α + 2(n-1)/n · S/β；busbw = 2(n-1)/n · S / T"""
    T = 2 * (n - 1) * alpha + 2 * (n - 1) / n * S / beta
    return 2 * (n - 1) / n * S / T

ap = argparse.ArgumentParser()
ap.add_argument("csv"); ap.add_argument("-o", default="busbw.png")
ap.add_argument("--alpha-us", type=float, default=3.0); ap.add_argument("--beta-gbs", type=float, default=370.0)
a = ap.parse_args()
rows = collections.defaultdict(list)
with open(a.csv) as f:
    for r in csv.DictReader(f):
        rows[(r["coll"], int(r["nranks"]))].append((int(r["size_bytes"]), float(r["busbw_gbs"]), float(r["time_us"])))
fig, ax = plt.subplots(figsize=(9, 5))
for (coll, n), pts in rows.items():
    pts.sort(); xs = [p[0] for p in pts]
    ax.plot(xs, [p[1] for p in pts], marker="o", ms=3, label=f"{coll} n={n} (measured)")
    if coll == "all_reduce":
        pred = [ring_allreduce_busbw(n, S, a.alpha_us * 1e-6, a.beta_gbs * 1e9) / 1e9 for S in xs]
        ax.plot(xs, pred, ls="--", label=f"ring model α={a.alpha_us}µs β={a.beta_gbs}GB/s")
        knee = n * a.alpha_us * 1e-6 * a.beta_gbs * 1e9
        ax.axvline(knee, color="gray", ls=":", lw=1); ax.text(knee, 1, f"S_knee≈{knee/2**20:.0f}MiB", rotation=90, va="bottom")
ax.set_xscale("log", base=2); ax.set_xlabel("message size (bytes)"); ax.set_ylabel("busbw (GB/s)")
ax.grid(True, which="both", alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(a.o, dpi=120)
```

预测线与实测线的关系按[第三章第 4 小节](#4-实测偏离预测的三种样子)读：平台差是 β，左端差是 α，中段差是切换点；要对照台阶位置，给 `sweep.sh` 里的命令加上 `-U 1`，结果表每行右边就是这个大小选的算法、协议与 channel 数；CSV 只取前几列，不受影响。

到这里，「慢」可以查到具体某一层了。但如果程序根本不往前走，就测不出曲线，本篇的方法全都用不上。[下篇](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html)接着讲这种情况：

> **一个 64 卡训练任务在第 3000 步卡住，所有 rank 的日志都停在 all_reduce。是谁的问题、是哪一次 all_reduce、为什么会等到 timeout 才暴露？**

## 十、自测

1. `mpirun -np 8 all_reduce_perf -b 8 -e 8G -f 2 -g 1 -w 5 -n 20 -c 0` 各参数什么意思？总 rank 数是多少？

   <details markdown="1"><summary>答案</summary>

   8 个进程、每进程 1 张 GPU（`-g 1`）→ 8 个 rank；从 8 B 到 8 GB 每次 ×2 扫描；预热 5 次、测 20 次；`-c 0` 关掉结果校验只测性能。总 rank = 进程 × `-t` × `-g`。

   </details>

2. nccl-tests 的曲线左端斜线、右端平台、拐点各由什么决定？8×H100 节点内的拐点与接近平台大约在哪？

   <details markdown="1"><summary>答案</summary>

   左端由 $$\alpha$$ 决定（直接看 time 列）、右端平台由 $$\beta$$ 决定、拐点 $$S_{knee} = n\alpha\beta$$、到 90% 平台约 $$9 S_{knee}$$。注意两个口径：$$\alpha$$ 是**每步/每跳**的延迟（约 3 µs），不是 8 B 那一行的整次调用开销（16–22 µs，它还含 NCCL 的 `baseLatencies`）；$$\beta$$ 是 ring 上每一跳的总带宽（单向），节点内等于每卡的 NVLink 出向带宽，跨机时是整节点网卡之和。8×H100 节点内 Ring（$$\beta \approx 370$$ GB/s）约 9 MB 拐点、约 80 MB 接近平台；开 NVLS（$$\beta \approx 480$$ GB/s）约 12 MB、约 105 MB（典型值）。

   </details>

3. 8×H100 NVSwitch 机器 all_reduce 的 busbw 平台该在什么范围？测出 150 GB/s 该怀疑什么？

   <details markdown="1"><summary>答案</summary>

   350–480 GB/s（NVLS 可超单向 450）；150 太低——查是否落到了 SHM / PCIe 路径（`NCCL_DEBUG=INFO` 看 transport）、NVLink 有无 `inactive` 链路、channel 数被限、或 GPU 时钟 / 功耗被限。

   </details>

4. NCCL 参数的优先级顺序是什么？哪几个参数是“应设”、哪几个“几乎不动”？

   <details markdown="1"><summary>答案</summary>

   env > `NCCL_CONF_FILE` > `~/.nccl.conf` > `/etc/nccl.conf` > 默认，整数参数只读一次。应设：`IB_HCA`、`SOCKET_IFNAME`、RoCE 的 `GID_INDEX` / `TC`、`DEBUG` / `DEBUG_FILE`；对照用：`ALGO` / `PROTO`、`P2P` / `SHM` / `GDR`、`NCHANNELS`；几乎不动：`NTHREADS`、`BUFFSIZE`、`IB_TIMEOUT`。

   </details>

5. 一次 reduce_scatter 在训练里用了 50 ms，按 nccl-tests 的基线只要 41.7 ms。怎样判断是不是 NCCL 慢了？

   <details markdown="1"><summary>答案</summary>

   先看同一时间窗口里还有没有别的通信组经过同一张网卡。把各组经这张网卡发出的字节加起来，除以网卡带宽，就是这段时间的下限。例如同时有 PP 在发 0.45 GB，下限是 (1.875 + 0.45) / 45 ≈ 51.7 ms，50 ms 左右就是正常的，不是 NCCL 慢。

   </details>

[^q0]: 慢。8 GB 消息读到的是曲线右端的平台，8 卡 H100 正常是 350–480 GB/s，Ring 约 360–375，NVLS 约 470–482。详见[第三章](#三读机器内的曲线)。
[^q1]: 右端低只和带宽有关，机器内不涉及网卡，所以查 NVLS 有没有启用、channel 数够不够、NVLink 有没有掉。先看日志里的八行，再看 `nvidia-smi nvlink -s`。详见[第五章](#五日志nccl-选了什么)、[第八章](#八慢的判别树)。
[^q2]: 按日志里不对的那一行找对应的参数，一次只改一处，改完重跑同一条扫描，比整条曲线。硬件掉链路时改参数没有用。详见[第六章](#六参数改哪一个)。
[^q3]: 查框架：消息是不是切得太碎，几个通信组是不是共用一张网卡，通信 kernel 有没有和计算抢 SM。详见[第七章](#七曲线正常训练还是慢)。
