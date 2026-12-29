---
layout: post
series: communication-and-interconnect
title: "通信与互联（06）：nccl-tests、调优与排障——从带宽曲线到 hang"
subtitle: "nccl-tests, Tuning and Debugging Hangs: From Bandwidth Curves to Flight Recorder"
tags: [NCCL, RDMA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：升到 PyTorch 2.16.0、NCCL 2.32.3、nccl-tests 2.22.0。变了的结论有：nccl-tests 不装 MPI 也能多机跑，`-U 1` 直接列出算法与协议；超时后每个 rank 自己写 Flight Recorder 文件，掉队的 rank 可能没有文件；跨机 busbw 的上限按整节点网卡总带宽重新推导。

前五篇建立了一条完整的因果链：[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html)的 α-β 模型给出一次集合通信的理论时间，[《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》](/hardware-interconnect-pcie-nvlink-and-topology.html)与[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html)给出链路能提供的 β 和 α，[《NCCL 架构：拓扑探测、channel、算法与协议》](/nccl-architecture-topology-channels-algorithms-and-protocols.html)讲 NCCL 如何在探测到的拓扑上选 ring/tree、channel 数、算法与协议去逼近这个上限，[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html)讲 ProcessGroupNCCL 如何把 NCCL kernel 放到自己的 stream 上、watchdog 如何盯着每一个 `WorkNCCL`。这条链上每一环都可能出错，而错误的表现只有三种：**慢**、**卡**、**结果不对**。本篇的任务是把前五篇变成一套可操作的方法——面对这三种现象，先测什么、先看什么、先改什么。

性能这一半的核心工具是 nccl-tests。它做的事情很简单：对一组消息大小依次调用同一个集合通信原语，报告时间、algbw 和 busbw。但这条曲线包含的信息远比"峰值多少 GB/s"多：小消息端的平台高度是 α，大消息端的平台高度是 β，拐点位置是二者之比，中段的每一次台阶都是算法或协议的切换点。学会读这条曲线，再配合 `NCCL_DEBUG=INFO` 里的几行决策日志，绝大多数"通信慢"的问题都能在一小时内定位到某一层。

正确性这一半的核心问题是 hang。集合通信有一个和普通 RPC 完全不同的失败模式：它没有"对端拒绝"或"连接断开"这样的即时错误，一个 rank 少调用一次 all_reduce、或者用了不同大小的 tensor，其他所有 rank 只会在 GPU 上安静地自旋等待，直到 watchdog 的 timeout 到期。到那时每个在等的 rank 日志都停在同一个地方，看起来所有人都有责任，而实际上只有一个 rank 掉队了。找到它需要把所有 rank 最近的集合通信记录按序号对齐——这正是 PyTorch Flight Recorder 做的事，NCCL 自带的 RAS 子系统提供了另一种视角。

本篇要回答总纲提出的核心问题：

> **一个 64 卡训练任务在第 3000 步 hang 住，所有 rank 的日志都停在 all_reduce。是谁的问题、是哪一次 all_reduce、为什么会等到 timeout 才暴露？[^q0]**

依照系列惯例，本文的性能数字要么是可推导的理论值，要么是公开标称值，要么是"通常能达到"的区间，全部明确标注为非实测；曲线形状是典型形状，不是某台机器的测量结果。源码以 NCCL 2.32.3、nccl-tests 2.22.0 与 PyTorch 2.16.0（v2.16.0）为准；`TORCH_NCCL_*` 与 `TORCH_FR_*` 环境变量的名字和默认值随版本变过，正文给的是 2.16.0 源码里的值，读者以自己手上的版本为准。

## 一、总览：从现象到层级的排障框架

本篇按三种现象组织，分成两半。**性能**这一半（第二到五章）回答「慢」，顺序是排障时动手的顺序：先用 nccl-tests 测出曲线，再拿 α-β 模型读它偏在哪里，再从日志里看 NCCL 做了什么决策，最后才动参数。**正确性**这一半（第六到八章）回答「卡」与「错」：先把 hang 分类并找出掉队者，再讲 timeout 为什么要等到那么久才暴露，最后是结果不对。第九章把两半收拢成三棵决策树。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：性能一半按「测 → 读 → 看决策 → 调」走，正确性一半按「卡 → 为什么等这么久 → 错」走，最后合成三棵决策树
flowchart TB
    Q["<b>三种现象：慢、卡、结果不对</b><br/>• 慢从链路往上查<br/>• 卡和错从框架往下查"]
    subgraph PERF["性能：回答「慢」（第二到五章）"]
        direction TB
        T2["<b>nccl-tests：怎么测（第二章）</b><br/>• 编译、参数、三种启动方式<br/>• 输出的每一列与测量纪律"]
        T3["<b>带宽曲线的读法（第三章）</b><br/>• 两个平台与拐点<br/>• α-β 预测线与三条参考线<br/>• 五种异常形状"]
        T4["<b>日志：NCCL_DEBUG 的三层（第四章）</b><br/>• 级别、子系统、按 rank 分文件<br/>• INFO 里要找的八行、RAS"]
        T5["<b>调优参数：按作用层分类（第五章）</b><br/>• 算法与协议、channel、缓冲、路径、网络<br/>• 该动、少动、几乎不动"]
        T2 -->|"测出一条曲线"| T3
        T3 -->|"偏离预测，先看 NCCL 选了什么"| T4
        T4 -->|"知道选了什么，再改选择"| T5
    end
    subgraph CORR["正确性：回答「卡」与「错」（第六到八章）"]
        direction TB
        T6["<b>hang 的分类与定位工具（第六章）</b><br/>• 六类 hang<br/>• py-spy、gdb、Flight Recorder、fr_trace.py"]
        T7["<b>timeout 的语义（第七章）</b><br/>• watchdog 的时钟从哪里算起<br/>• 回答核心问题"]
        T8["<b>正确性问题（第八章）</b><br/>• 归约顺序与算法差异<br/>• NaN、多 stream 竞争"]
        T6 -->|"找到掉队者，再问为什么等这么久"| T7
        T7 -->|"不卡但结果不对"| T8
    end
    T9["<b>决策树（第九章）</b><br/>• 慢、hang、错三棵树<br/>• 一小时排障流程"]
    Q -->|"慢"| T2
    Q -->|"卡、错"| T6
    T5 --> T9
    T8 --> T9
    classDef ph fill:#f5f5f5,stroke:#616161;
    classDef perf fill:#e3f2fd,stroke:#1565c0;
    classDef corr fill:#fff8e1,stroke:#f9a825;
    classDef tree fill:#e8f5e9,stroke:#2e7d32;
    class Q ph;
    class T2,T3,T4,T5 perf;
    class T6,T7,T8 corr;
    class T9 tree;
```

**说明**：

- **nccl-tests：怎么测**（[第二章](#二nccl-tests怎么测)）：先得有一条可信的曲线，启动方式和测量纪律决定这条曲线能不能和别人的比。
- **带宽曲线的读法**（[第三章](#三带宽曲线的读法)）：用 α-β 模型画预测线，实测与预测的差落在平台、左端还是中段，分别指向 β、α 和决策切换点。
- **日志**（[第四章](#四日志nccl_debug-的三层)）：曲线只说偏了，日志说 NCCL 实际选了哪种 transport、算法、协议和 channel 数。
- **调优参数**（[第五章](#五调优参数按作用层分类)）：参数按作用层分类，和日志里的决策一一对应；多数参数是用来做对照实验的，不是长期配置。
- **hang 的分类与定位工具**（[第六章](#六hang-的分类与定位工具)）：hang 是集合通信的默认失败模式，先按「各 rank 最后一次操作是否一致」分类，再用工具找掉队者。
- **timeout 的语义**（[第七章](#七timeout-的语义)）：解释为什么所有 rank 都要等到 watchdog 超时才报错，并回答核心问题。
- **正确性问题**（[第八章](#八正确性问题)）：不卡但结果不对，原因在归约顺序、算法差异、NaN 和 stream 竞争。
- **决策树**（[第九章](#九决策树)）：把前面各章的检查项按三种现象排成三棵树。

### 1. 一张层级图：三种现象各从哪一头查

两半面对的是同一条路径。一次 `dist.all_reduce` 从 Python 到线路要穿过六层，上一层决定下一层能做什么，而三种现象进入这条路径的位置不同：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
%% 图：一次 all_reduce 从 Python 到线路的路径，以及三种现象各从哪一头开始查
flowchart TB
    SYM{"现象：慢 · 卡 · 结果不对"}
    FW["<b>框架：c10d</b><br/>• 建好 WorkNCCL 就返回，CPU 不等 GPU<br/>• watchdog 是整条路径上唯一的计时器（第七章）"]
    DEC["<b>NCCL 决策层</b><br/>按消息大小在算法、协议、channel 数里挑一组（第五章）"]
    TR["<b>NCCL transport</b><br/>节点内 P2P 还是 SHM，跨机 GDR 开没开（第四、五章）"]
    LINK["<b>链路（第二、三章）</b><br/>NVLink · PCIe · IB / RoCE，α 与 β 在这里定下"]
    KER["<b>对端的 NCCL kernel</b><br/>在 device flag 上自旋等数据，自己没有任何超时（第六章）"]
    SYM -->|"卡 / 错：从上往下"| FW
    SYM -->|"慢：从下往上"| LINK
    FW -->|"enqueue 到自己的 stream"| DEC
    DEC -->|"选中的组合定下步数与每步流量"| TR
    TR -->|"每一步落到一条具体链路上"| LINK
    LINK --> KER
    KER -.->|"数据不来就一直等"| FW
```

- **现象**：慢、卡、结果不对三种，决定从哪一头开始查——慢从下往上先问链路能给多少，卡从上往下先问是不是调用不一致，错只出现在框架层与数值层（[第九章](#九决策树)把三种现象各展开成一棵树）。
- **框架：c10d**：`dist.all_reduce` 把 `WorkNCCL` 放进队列就返回，Python 线程继续往下跑；整条路径上唯一在计时的是 watchdog 线程，它拿这个 work 的入队时刻和 `timeout` 比，默认 10 分钟（[第七章](#七timeout-的语义)）。
- **NCCL 决策层**：同一个原语、不同的消息大小会选不同的算法与协议，所以 busbw 曲线中段的台阶是决策的台阶，不是硬件的台阶；`NCCL_ALGO` / `NCCL_PROTO` 的作用是把候选项删掉，用来对照而不是调优（[第五章第 2 小节](#2-算法与协议nccl_algonccl_proto)）。
- **NCCL transport**：节点内走 P2P 还是 SHM、跨机有没有 GDRDMA，是大消息平台高低的第一位原因，一份 INFO 日志里的两行就能看出来（[第四章第 4 小节](#4-一份-info-日志里要找的八行)）。
- **链路**：α 与 β 的上限在这一层，nccl-tests 的曲线只是把这两个数字量出来；平台低于参考线先怀疑这里（[第三章](#三带宽曲线的读法)）。
- **对端的 NCCL kernel**：它只会自旋，不报错、也没有心跳——这是 hang 成为集合通信默认失败模式的全部原因（[第六章第 1 小节](#1-为什么-hang-是集合通信的默认失败模式)）。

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

三种现象在这条路径上的排查方向不同：

1. **慢**从下往上：先确认硬件和网络能提供的上限（[《硬件互联》的「测一测：每段链路的实际带宽」一节](/hardware-interconnect-pcie-nvlink-and-topology.html#九测一测每段链路的实际带宽)与[《RDMA 与 GPUDirect》的「测一测与比一比：诊断工具」一节](/rdma-and-gpudirect.html#十测一测与比一比诊断工具)），再用 nccl-tests 看 NCCL 拿到了多少，最后看框架侧是否浪费了。
2. **卡**从上往下：先用 Flight Recorder 判断是不是调用不一致，是则到此为止；不是再往下看 rank 是否存活、网络是否断开。
3. **错**几乎只在框架层和数值层：归约顺序、算法差异、stream 竞争、NaN 传播。

排障时手里会同时有好几样东西：几个环境变量、几份日志、一个环形缓冲、一条后台线程、一个调试服务。它们谁创建、活在哪、活多久、谁能看见各不相同，搞混了就会出现"改了环境变量却没生效""掉队的 rank 偏偏没有 dump""只剩最近几千条记录"这类困惑：

| 对象 | 谁创建 | 活在哪 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| `NCCL_*` 整数参数 | 第一次调用对应的 `ncclParamXxx()` 时读环境变量并缓存（NCCL `src/misc/param.cc` 的 `ncclLoadParam`） | 进程内的静态变量 | 进程生命周期；启动后改环境变量无效，同一进程里两个 communicator 也取不到不同值（除非用 `NCCL_NO_CACHE` 点名不缓存） | 本进程的 NCCL；`NCCL_DEBUG=INFO` 的 `set by environment` 行把生效值打出来 |
| `NCCL_CONF_FILE` / `~/.nccl.conf` 里的值 | `initEnv`（同文件，`std::call_once`）在首次读参数时注入一次，用 `setenv(..., 0)` 不覆盖已有环境变量 | 进程的环境变量表 | 进程生命周期 | 本进程；优先级低于真正的环境变量 |
| `NCCL_DEBUG` 日志 | 每个进程的 NCCL（`src/debug.cc` 的 `ncclDebugInit`） | stdout，或 `NCCL_DEBUG_FILE` 展开 `%h` / `%p` 后的文件 | 文件持久，一进程一份 | 能读到文件的人；没有 rank 占位符，按 rank 命名要自己拼 |
| Flight Recorder 环形缓冲 | 建组时挂上的 `FlightRecorderHook`，每个后端一份（NCCL 的叫 `nccl2`），容量取 `TORCH_FR_BUFFER_SIZE`（默认 2000） | 进程内存 | 写满后从头盖掉最旧的一条，所以只保留最近 2000 次调用 | 本进程；dump 之后落成 `TORCH_FR_DUMP_TEMP_FILE` 前缀加全局 rank 号的文件 |
| watchdog 线程 | `ProcessGroupNCCL` 建 communicator 时起，每个组一条（`TORCH_NCCL_BLOCKING_WAIT=1` 时不起） | 每个进程内 | process group 的生命周期 | 只看本进程的 work 队列：判超时、写本 rank 的 dump、终止本进程；不通知别的 rank |
| 调试服务 `torch.distributed.debug` | 训练脚本自己调 `start_debug_server()`；每个 rank 一个小 HTTP 服务，rank 0 另起一个前端（默认端口 25999） | 每个进程内 | 到调 `stop_debug_server()` 或进程退出 | 能访问 rank 0 那个端口的人；不用等超时就能取全部 rank 的栈与 Flight Recorder |
| RAS 监控网 | 每个进程的 RAS 线程（NCCL `src/ras/ras.cc`，`NCCL_RAS_ENABLE` 默认 1） | 进程之间一张独立于数据路径的 TCP 网 | 作业运行期间 | `ncclras` 连上任一进程（默认端口 28028）就能看到全作业 |

Table: 排障时手里的几样东西：谁创建、活在哪、活多久、谁能看见

### 2. 四段法在本篇的落法

总纲规定的"算一算、看一看、测一测、比一比"是本篇的主线：

- **算一算**：用[《集合通信原语与代价模型》的「ring all_reduce 的推导」一节](/collective-communication-primitives-and-cost-model.html#五ring-all_reduce-的推导)里的 ring 公式预测 busbw 曲线的形状与拐点，算出"这条曲线应该长什么样"；
- **看一看**：读 `NCCL_DEBUG=INFO` 日志里 transport、算法、协议、channel 的决策，读 `src/misc/param.cc` 和 `src/debug.cc` 弄清环境变量与日志的机制；
- **测一测**：nccl-tests 扫描，nccl-tests 之外还有 py-spy、gdb、Flight Recorder 这些"测卡在哪"的工具；
- **比一比**：实测曲线与预测曲线的每一处偏差都对应一个检查项，本篇第九章把它们整理成决策树。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | nccl-tests：怎么测 | 编译与二进制<br/>参数<br/>三种启动方式<br/>输出每一列的含义<br/>测量纪律 |
| 三 | 带宽曲线的读法 | 两个平台与拐点<br/>用 α-β 模型预测拐点<br/>三条参考线<br/>五种异常形状 |
| 四 | 日志：`NCCL_DEBUG` 的三层 | 级别<br/>子系统<br/>按 rank 分文件<br/>一份 INFO 日志里要找的八行<br/>RAS |
| 五 | 调优参数：按作用层分类 | 参数如何被读取<br/>算法与协议<br/>并行度<br/>缓冲<br/>路径<br/>网络<br/>Socket<br/>特殊功能<br/>该动 / 少动 / 不动 |
| 六 | hang 的分类与定位工具 | 六类 hang<br/>py-spy / gdb / cuda-gdb<br/>Flight Recorder 记录什么、怎么 dump<br/>`fr_trace.py` 怎么对齐<br/>不等超时就取现场 |
| 七 | timeout 的语义 | `init_process_group(timeout=)` 约束什么<br/>watchdog 的时钟<br/>为什么 checkpoint 卡住会变成 NCCL timeout<br/>回答核心问题 |
| 八 | 正确性问题 | 浮点归约顺序<br/>算法差异<br/>NaN 与 `TORCH_DIST_NAN_CHECK`<br/>多 communicator、多 stream 的竞争 |
| 九 | 决策树 | 慢 / hang / 错 三棵树的展开版，从现象到检查项到处理方式 |
| 十 | 本文小结 | 要点<br/>排障检查项<br/>源码与工具位置<br/>comm-probe 的 `sweep.sh` 与 `hang_lab/` |
| 十一 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、nccl-tests：怎么测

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

[《NCCL 架构：拓扑探测、channel、算法与协议》的「算法与协议」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#七算法与协议)讲的「NCCL 为这个消息大小选了什么」，加 `-U 1` 就能在结果表右边看到，每行多出八列：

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

nccl-tests 不经过 PyTorch。想知道训练框架这一层加了多少开销，用几十行 PyTorch 脚本在 torchrun 下做同样的扫描：小消息端会因为[《PyTorch 的通信栈》的「stream 语义」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#四stream-语义一次-all_reduce-的-streamevent-之舞)讲的 event 记录与 stream 切换高几微秒，大消息端应当一致。大消息端也差很多，说明框架侧有问题（例如 tensor 不连续触发了拷贝）。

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

## 三、带宽曲线的读法

### 1. 横轴、纵轴、两个平台与拐点

把 `size` 取对数作横轴、`busbw` 也取对数作纵轴，一条健康的 all_reduce 曲线是一个 S 形（下图用 ring 模型和 8×H100 的典型参数画，非实测）：

![健康的 all_reduce busbw 曲线：双对数坐标下左端是 45° 斜线，S_knee = nαβ 处为平台的一半，右端趋于带宽平台 β_eff（ring 模型示意，非实测）](/img/in-post/nccl-tests-tuning-and-debugging-hangs-s-curve.svg)

左端 busbw 随 S 线性增长——因为时间几乎不变（被 α 主导），busbw = 常数系数 × S / T。在对数坐标下这是一条 45° 斜线，它的**纵向位置**由 α 决定：同样 1 MB 的消息，α 从 10 µs 变到 20 µs，这段曲线整体下移一半。看小消息端时应该直接看 `time` 列而不是 `busbw` 列：8 字节 all_reduce 的 time 就是这套系统的 α 下限（kernel 启动 + 一轮握手）。

右端 busbw 趋于平台——时间被 S/β 主导，busbw 趋于链路的有效带宽 β_eff。平台高度与硬件标称值的比值就是"效率"：**NVLink 单机、Ring / Simple 协议、大消息**下通常能达到单向标称的 80～95%。这个判据有两个边界要记住：开启 NVLS 时 busbw 的校正系数不再适用，打印值会超过 100%（见[本章第 3 小节](#3-三条参考线)表后的第二点说明），拿 80～95% 去套会误判成"机器有问题"；而小消息（走 LL 协议，有效载荷只有 50%）与以太网 / TCP 栈上的跨机通信都远低于这个区间。

中间是拐点区。[《集合通信原语与代价模型》的「α-β 模型」一节](/collective-communication-primitives-and-cost-model.html#二α-β-模型)定义了拐点：α 项与 β 项相等的消息大小。对 ring all_reduce：

$$
2(n-1)\,\alpha = \frac{2(n-1)}{n}\cdot\frac{S}{\beta} \quad\Longrightarrow\quad S_{\text{knee}} = n\,\alpha\,\beta
$$

在 $$S_{\text{knee}}$$ 处 busbw 恰好是平台的一半；要到平台的 90%，带宽项须是延迟项的 9 倍，即 $$S \approx 9\,S_{\text{knee}}$$。

### 2. 用 α-β 模型预测拐点

代入典型值（非实测）。两个输入的口径不分清，代进去的数会差一个量级：

- **α 是"每一步/每一跳"的有效延迟**，含 kernel 内同步与协议握手，不是整次 all_reduce 的固定开销。NCCL 的成本模型也是这么分的：`src/tuning/cost_model.cc` 里 `hwLatencies` 是**每步**的量（NVLink 上 LL 0.6 µs、LL128 1.25–1.9 µs、Simple 3.4–4.0 µs；网络上 LL 2.7–5.0 µs、LL128 4.0–8.5 µs、Simple 14 µs），整次调用的固定开销另有一项 `baseLatencies`（Tree 6.8 / Ring 6.6 µs 起）。所以这里的 α ≈ 3 µs 与上一小节 8 B 那一行的 16–22 µs 不矛盾：后者是整次调用，等于 `baseLatencies` 加上若干步的 `hwLatencies`。
- **β 是"ring 从一个 rank 流向下一个 rank 的总带宽"**，单向，所有 channel 合在一起。节点内它等于每卡的 NVLink 出向带宽。跨机时要看 ring 在节点边界上怎么走：每条 ring 只在两个节点交界处过一次网卡，各条 ring 分到不同的网卡上，所以这一跳的总带宽是**整个节点的网卡之和**，8 张 NDR 就是 400 GB/s，不是一张网卡的 50 GB/s。
- **跨机时的 α 是各跳的平均。** 16 卡两节点的一圈里，每 8 跳有 7 跳走 NVLink（约 3 µs）、1 跳走网络（约 10 µs），平均 (7 × 3 + 10) / 8 ≈ 3.9 µs。

| 场景 | n | α（每跳平均） | β（ring 上每跳的总带宽，单向） | S_knee = n·α·β | 90% 平台 ≈ 9·S_knee |
|---|---|---|---|---|---|
| 8×H100 NVSwitch 节点内 | 8 | ~3 µs | ~370 GB/s（Ring） | ~9 MB | ~80 MB |
| 8×A100 NVSwitch 节点内 | 8 | ~3 µs | ~230 GB/s | ~5.5 MB | ~50 MB |
| 2 节点 ×8，每 GPU 一张 NDR 400 | 16 | ~3.9 µs | ~370 GB/s | ~23 MB | ~210 MB |
| 8 节点 ×8，每 GPU 一张 NDR 400 | 64 | ~3.9 µs | ~370 GB/s | ~92 MB | ~830 MB |
| 每节点只出一个 rank，16 个节点（例如 DP 组） | 16 | ~10 µs | ~45 GB/s | ~7 MB | ~65 MB |

Table: α-β 模型预测的几种场景的拐点（典型参数，非实测）

最后一行是训练里常见的另一种跨机组：TP 占满节点，DP 组在每个节点上只有一个 rank。它的每一跳都过网络，也只用自己那张网卡，所以 α 取 10 µs，β 取 45 GB/s。

β 按算法取：H100 节点内 Ring 约 370 GB/s，开 NVLS 则约 480 GB/s，拐点随之右移到约 12 MB、90% 平台约 105 MB。不要取"哪一簇都不是"的中间值。

这解释了三个常见的观察：

1. 为什么 8 卡节点内要到 64～128 MB 才接近平台；
2. 为什么 64 卡跨机的曲线到 512 MB 还"看起来没跑满"；
3. 为什么 DDP 默认 25 MB 的 bucket 在单机 8 卡上刚过拐点、在 64 卡上只到平台的两成左右——这也是为什么大规模下 NCCL 会为中等消息选 Tree，把 $$2(n-1)$$ 步的延迟项换成 $$2\log_2 n$$ 步。

把这些预测线叠在实测曲线上，就是第十章 `sweep.sh` 画的图。预测与实测的偏差只有三种，各对应一类原因：

1. **平台低**是 β 的问题：路径、GDR、channel 数；
2. **左端整体偏低**（小消息 time 偏大）是 α 的问题：协议、跨 NUMA、proxy 线程；
3. **中段偏离**是算法 / 协议切换点的问题。

下图用 ring 模型把三种偏差画在同一张对数坐标图上（8×H100 的典型参数，非实测）——α 的问题只动左半段，β 的问题只动右半段，切换点的问题只在拐点附近出现：

![ring 模型下的 busbw 曲线：延迟主导区、拐点区、带宽主导区，以及 \\(\alpha\\) 翻倍、\\(\beta\\) 减半、中段凹陷三种偏差的形状（ring 模型示意，非实测）](/img/in-post/nccl-tests-tuning-and-debugging-hangs-busbw-curve.svg)

### 3. 三条参考线

下面是三种典型环境的 all_reduce busbw 曲线应有的样子。节点内 NVSwitch 两行与跨机前两行对照了公开发表的 nccl-tests 输出，跨机第三行按下面的上限推算，纯 PCIe 一行按瓶颈链路推算（标注为估算）；读者的机器落在区间内即为正常。

| 类型 | 环境 | 8 B time | 1 MB busbw | 64 MB busbw | ≥1 GB busbw（平台） | 平台受什么限制 |
|---|---|---|---|---|---|---|
| 节点内 NVSwitch | 8×H100 SXM + NVSwitch | 16–22 µs | 40–80 GB/s | 250–400 GB/s | 350–480 GB/s | NVLink 900 GB/s 双向合计 = 450 GB/s 单向 |
| ^^ | 8×A100 SXM + NVSwitch | 12–25 µs | 30–60 GB/s | 150–230 GB/s | 220–240 GB/s | NVLink 600 GB/s 双向合计 = 300 GB/s 单向，单向有效上限约 240 |
| 节点内 PCIe | 8×GPU 仅 PCIe 4.0（无 NVLink） | 20–40 µs | 5–10 GB/s | 10–20 GB/s | 不超过本机实测的两卡 P2P 带宽，量级 10–25 GB/s（推算） | 单卡 x16 实测约 25 GB/s，再被多卡共享上游、经 CPU 中转摊薄 |
| 跨机 | 2 节点 ×8 H100，NDR 每 GPU | 25–45 µs | 25–30 GB/s | 250–280 GB/s | 330–470 GB/s | 整节点 8 张 NDR 共 400 GB/s（单向）；两节点选 Tree 时可以超过 |
| ^^ | 2 节点 ×8 H100，HDR 每 GPU | 25–45 µs | 20–25 GB/s | 130–150 GB/s | 约 195 GB/s | 整节点 8 张 HDR 共 200 GB/s（单向） |
| ^^ | 2 节点 ×8，每节点只有 1 张 NDR | 30–50 µs | 5–10 GB/s | 40–48 GB/s | 45–50 GB/s | 整节点只有一张 NDR 的 50 GB/s（单向） |

Table: 三种典型环境的 all_reduce 参考线

NVIDIA 随 NCCL 源码发布了一份实测（`docs/perf/v2.31.2-1.md`，NCCL 2.31.2、8×H100 SXM、8 GB 消息、3 次平均）：all_reduce 483 GB/s，all_gather 364，reduce_scatter 362，alltoall 351，sendrecv 367。验收 H100 机器时可以拿这几个数直接比。

**说明**：

- 8 B 那一列是这套系统的 α 下限，**随算法与 NCCL 版本变化很大**：默认算法、普通 buffer 的 8 卡 H100 上，Ring 约 16 µs、NVLS 约 22 µs（NVLS 的固定开销更高，小消息上并不划算）。symmetric-memory kernel 是按"延迟优先"设计的，1 KB 以内可以低到 8 µs 以下——所以看到远小于 16 µs 的 8 B 时间，先确认走的是不是这条路径，而不是怀疑测错了。
- H100 NVSwitch 上 busbw 可以**超过** 450 GB/s 的单向标称值。原因是 busbw 的校正系数 $$\frac{2(n-1)}{n}$$ 假设的是 ring 的流量模式；开启 NVLS 后归约在 NVSwitch 内完成，每卡发出的字节从 ring 的 $$\frac{2(n-1)}{n}S$$ 降到约 $$(1+\frac{1}{n})S$$：先把 S 发给交换机归约，自己负责的那 1/n 结果再广播一次。n = 8 时是 1.125S 对 1.75S，时间短了，按 ring 系数从时间反算 busbw 就会"超标"。看到 busbw 高于单向链路上限不是测错了，而是说明 NVLS 生效了；反过来如果 H100 节点上平台只有 300 GB/s 上下，先查 `NCCL_NVLS_ENABLE` 与 `NCCL_DEBUG=INFO` 里 "NVLS multicast support is available" 那一行。
- 跨机曲线的平台由**整个节点的网卡总带宽**决定，不是单张网卡的速率，推导见下面。Azure 公布的 ND H100 v5 参考数据把两个口径分成 `BusBw-NVLS` 与 `BusBw-IBLoopback` 两列，后者（约 48 GB/s）才是"每 GPU 过自己那张网卡"的数。
- PCIe-only 机器的曲线不但平台低，而且形状可能不单调：跨 CPU socket 的 GPU 对经 UPI/QPI 通信，channel 数与 ring 走向对结果影响大；这类机器上 `NCCL_P2P_LEVEL` 与 `NCCL_SHM_DISABLE` 才是真正需要试的参数。

**跨机 busbw 的上限怎么来**：ring all_reduce 里每个 rank 向下一个 rank 发 $$\frac{2(n-1)}{n}S$$ 字节，这些字节分摊在所有 channel 的 ring 上。节点内的 7 跳走 NVLink，节点的最后一个 rank 把同样多的字节经网卡发给下一个节点。所以每个节点出网卡的字节也是 $$\frac{2(n-1)}{n}S$$，设节点网卡总带宽（单向）为 $$B_{\text{node}}$$：

$$
T \ge \frac{2(n-1)}{n}\cdot\frac{S}{B_{\text{node}}}
\quad\Longrightarrow\quad
\text{busbw} = \frac{2(n-1)}{n}\cdot\frac{S}{T} \le B_{\text{node}}
$$

校正系数正好约掉，**ring 的跨机 busbw 上限就是整节点的网卡总带宽**。代入：8 张 NDR 是 400 GB/s，打掉协议开销通常到 330–370；8 张 HDR 是 200，到 195 左右；整节点一张 NDR 是 50，到 45–50。

两节点是例外：NCCL 常选 Tree，每个节点只需发出约 S 字节（一半的树把部分和送过去，另一半把结果送回来），比 ring 的 1.875S 少，打印值因此能超过 $$B_{\text{node}}$$，公开数据里到过 469 GB/s。

![跨机 ring all_reduce：每节点出网卡的字节与 busbw 上限](/img/in-post/nccl-tests-tuning-and-debugging-hangs-hier-bytes.svg)

### 4. 从 nccl-tests 到训练

nccl-tests 给出的是"这台机器、这个 NCCL、这个消息大小"的上限。训练时实际拿到的通常更低，差距来自三处：

- 计算 kernel 与通信 kernel 争 SM（[《PyTorch 的通信栈》的「async_op=True 与计算通信重叠」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#六async_optrue-与计算通信重叠)）；
- 框架把 buffer 切成了比拐点小的块；
- 多个 communicator（DP、TP、PP 各一个）的流量叠加在同一条链路上。

所以 nccl-tests 的正确用法是**基线**：它排除框架因素后告诉你硬件加 NCCL 能到哪里；训练 profiler 里的通信 kernel 时长与它比，差距就是框架侧要解释的部分。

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

### 5. 常见异常形状与原因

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

## 四、日志：NCCL_DEBUG 的三层

曲线偏离预测时，先要知道 NCCL 实际做了什么决策：走了哪种 transport、选了哪个算法和协议、开了几个 channel。这些都写在 `NCCL_DEBUG` 的日志里。看清决策之后，才知道下一章的参数该动哪一个。

### 1. 级别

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

### 2. 子系统：`NCCL_DEBUG_SUBSYS`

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
- 找"是哪一次 all_reduce"：`NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL`——`src/enqueue/enqueue.cc` 会为每次调用打 `AllReduce: opCount 3f2 sendbuff … count 6553600 datatype 7 op 0 root 0 comm 0x… [nranks=64] stream 0x…`。`opCount` 是每个 communicator 内单调递增的序号；hang 之后比较各 rank 最后一行的 `opCount`，就能看出谁少了一次。代价是每次调用一行日志，训练时每步几百行，只在复现问题时开。
- 排网络：`NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=NET,ENV`。

![NCCL_DEBUG_SUBSYS：默认掩码与三种常用组合](/img/in-post/nccl-tests-tuning-and-debugging-hangs-subsys-matrix.svg)

### 3. 按 rank 分文件：`NCCL_DEBUG_FILE`

`NCCL_DEBUG_FILE` 指定输出文件，`ncclDebugInit` 里展开两个占位符：`%h` 主机名、`%p` 进程号（`%%` 转义为 `%`）。多机多进程时必须用它，否则 stdout 里 64 个进程的行交织在一起无法阅读：

```bash title="NCCL_DEBUG_FILE 按主机与进程分文件"
NCCL_DEBUG=INFO NCCL_DEBUG_FILE=/shared/logs/nccl.%h.%p.log
```

文件用 `setlinebuf` 行缓冲，进程崩溃时不会丢已写的行。只有 `NCCL_DEBUG` 高于 `VERSION` 时才会创建文件。注意没有 `%r`（rank）占位符——NCCL 在读这个变量时还不知道自己的 rank；要按 rank 命名，用启动器的环境变量（torchrun 的 `RANK`、mpirun 的 `OMPI_COMM_WORLD_RANK`）拼路径，例如在 wrapper 脚本里 `export NCCL_DEBUG_FILE=/shared/logs/nccl.rank${RANK}.log`。

![NCCL_DEBUG_FILE：16 个进程各写一个日志文件](/img/in-post/nccl-tests-tuning-and-debugging-hangs-debug-files.svg)

### 4. 一份 INFO 日志里要找的八行

拿到一份 `NCCL_DEBUG=INFO` 日志，不要从头读，直接 grep 这八样东西（[《NCCL 架构：拓扑探测、channel、算法与协议》的「看一看与测一测：读一份 INFO 日志」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#十看一看与测一测读一份-info-日志)里 `nccl_log_reader.py` 做的就是这个）：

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

### 5. NCCL 自己的运行时视角：RAS 与 `ncclras`

NCCL 内置了 RAS（Reliability, Availability, Serviceability）子系统，源码在 `src/ras/`，默认启用（`src/ras/ras.cc` 的 `NCCL_PARAM(RasEnable, "RAS_ENABLE", 1)`）。每个进程里一个 RAS 线程，进程之间用 TCP 组成一张监控网，与 NCCL 的数据路径完全独立。随 NCCL 一起编译的命令行工具 `ncclras`（`src/ras/client.cc`，`make install` 装到 `bin/`）连接到任一进程的 RAS 端口（默认 28028，`NCCL_RAS_ADDR` 可改），输出全作业的状态：

```text title="ncclras 输出的作业摘要（格式取自源码，填的是本篇 8 节点 × 8 卡这个作业的形状）"
ncclras -v          # 或 ncclras -f json；ncclras -m 持续监听事件
Job summary
===========
  Nodes  Processes         GPUs  Processes     GPUs
(total)   per node  per process    (total)  (total)
      8          8            1         64       64
Communicators
...
```

`src/ras/client_support.cc` 为每个 communicator 汇总各 rank 的 `collOpCounts`（按原语类型计数的集合通信次数）并比较，不一致时标记 `MISMATCH`，有 rank 没响应时标记 `INCOMPLETE`，并把与多数不同的少数 rank 作为 outlier 列出。这与第六章的 Flight Recorder 在原理上相同——**比较各 rank 的操作计数找掉队者**——但它不依赖 PyTorch，对 nccl-tests、vLLM 的 PyNccl、自写的 NCCL 程序都有效，而且随时能查，不用等 timeout。它给不出 Python 栈和 tensor 形状，所以在 PyTorch 训练里两者是互补的。

![NCCL RAS：比较各 rank 的集合通信计数，找出掉队者](/img/in-post/nccl-tests-tuning-and-debugging-hangs-ras-mismatch.svg)

## 五、调优参数：按作用层分类

上一章的日志告诉我们 NCCL 选了什么；本章的参数用来改这些选择。参数按它作用的层分类，和日志里的决策一一对应：算法与协议、channel 数、transport 与路径、网络。

### 1. 参数怎么被读取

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

### 2. 算法与协议：`NCCL_ALGO`、`NCCL_PROTO`

2.32.3 的算法名（`src/init.cc` 的 `ncclAlgoStr`）：`Tree`、`Ring`、`CollNetDirect`、`CollNetChain`、`NVLS`、`NVLSTree`、`PAT`；协议名（`ncclProtoStr`）：`LL`、`LL128`、`Simple`。`src/tuning/cost_model.cc` 的 `parseList` 支持按原语指定与 `^` 排除：

- **NCCL_ALGO=Ring**：所有原语只用 Ring
- **NCCL_ALGO="ring;allreduce:tree"**：默认 Ring，all_reduce 用 Tree（分号分隔按原语覆盖）
- **NCCL_PROTO=^LL128**：禁用 LL128（排查 LL128 在某些 PCIe 拓扑上的正确性问题时用）
- **NCCL_PROTO="LL,Simple;allreduce:^LL"**：全局 LL+Simple，但 all_reduce 不用 LL

作用层是[《NCCL 架构：拓扑探测、channel、算法与协议》的「调优模型：NCCL 如何估算时间」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#八调优模型nccl-如何估算时间)讲的 tuning 决策：NCCL 对每个（原语、算法、协议）组合估算时间，取最小者；设置这两个变量是把某些组合从候选集里删掉。**它们是排障工具，不是调优工具**：怀疑 Tree 在某个消息大小上选错了，用 `NCCL_ALGO=Ring` 跑一遍对照就能确认；确认之后正确的动作是把结论反馈到 tuner plugin（`NCCL_TUNER_PLUGIN`）或升级 NCCL，而不是在生产环境固定一个算法——固定算法会让另一段消息大小变差。

![NCCL_ALGO / NCCL_PROTO 是从候选表里删格子](/img/in-post/nccl-tests-tuning-and-debugging-hangs-algo-proto.svg)

### 3. 并行度：`NCCL_MIN_NCHANNELS`、`NCCL_MAX_NCHANNELS`、`NCCL_NTHREADS`

`NCCL_MIN_NCHANNELS`、`NCCL_MAX_NCHANNELS`（`src/graph/connect.cc`）限定 channel 数的范围，上限是 `MAXCHANNELS` = 64（`src/include/device.h`）。`NCCL_MIN_CTAS`、`NCCL_MAX_CTAS` 是同一件事的另一组名字，写进 communicator 的 `config`，所以也能在 PyTorch 里按进程组设；两组都设时，下限取大的、上限取小的。每个 channel 是一个独立的 ring/tree 加一组 CUDA block 加自己的 buffer；channel 多，带宽高（更多 SM、更多并发的 NIC QP），但小消息延迟略增、占用的 SM 更多、与计算 kernel 的争抢更明显。[《PyTorch 的通信栈》的「async_op=True 与计算通信重叠」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#六async_optrue-与计算通信重叠)讨论重叠时讲过：训练里通信 kernel 多占一个 SM 就少一个 SM 给 GEMM。

`NCCL_NTHREADS`（`src/tuning/tuning_general.cc`）是每个 channel 的 CUDA block 线程数，默认就是上限 512，可设 64～512 之间 32 的倍数；LL128 由 `NCCL_LL128_NTHREADS` 单独控制，上限 640。几乎没有理由手动设。

这三者是"两种账"冲突最直接的例子：带宽的账要 channel 多，延迟的账和计算重叠的账要 channel 少。nccl-tests 的大消息平台上不去时可以试 `NCCL_MAX_NCHANNELS=32` 看看是否有提升，有则说明拓扑探测给的默认 channel 数偏保守；但在训练里应该用 profiler 验证通信与计算的重叠没有变差再决定。

![channel 的组成，以及 16 与 32 个 channel 各占多少 SM](/img/in-post/nccl-tests-tuning-and-debugging-hangs-channels.svg)

### 4. 缓冲：`NCCL_BUFFSIZE`

`NCCL_BUFFSIZE`（`src/init.cc`）是每个 channel 每个方向的 Simple 协议 buffer，默认 `DEFAULT_BUFFSIZE` = 4 MiB，分成 `NCCL_STEPS` 个 slot 做流水。它决定了一条连接上最多有多少字节在途：发送方最多比对端确认过的进度超前 `NCCL_STEPS` = 8 个 slot（`src/device/prims_simple.h` 的 `waitPeer`），也就是整块 4 MiB。线路不空转要求在途字节不少于 β × 延迟：跨机 α ≈ 10 µs、β = 50 GB/s 时是 500 KB，约一个 512 KB 的 slot；整块 4 MiB 按 50 GB/s 能盖住约 84 µs 的延迟。长距离（跨机房、高延迟 RoCE）链路上延迟超过这个量级，带宽平台上不去、且 `ib_write_bw` 正常，可以试 8 MiB 或 16 MiB；节点内 NVLink 上改它几乎没有效果。`NCCL_LL_BUFFSIZE`、`NCCL_LL128_BUFFSIZE` 同理但更少需要动。

![NCCL_BUFFSIZE：8 个 slot 流水，在途数据要盖住一步延迟](/img/in-post/nccl-tests-tuning-and-debugging-hangs-buffsize.svg)

### 5. 路径选择：`NCCL_P2P_LEVEL`、`NCCL_P2P_DISABLE`、`NCCL_SHM_DISABLE`、`NCCL_NET_GDR_LEVEL`

这组变量作用在[《NCCL 架构：拓扑探测、channel、算法与协议》的「transport 与 channel」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#六transport-与-channel)讲的 transport 选择上，取值是[《硬件互联：PCIe、NVLink、NVSwitch 与网络拓扑》的「读拓扑：nvidia-smi topo -m」一节](/hardware-interconnect-pcie-nvlink-and-topology.html#五读拓扑nvidia-smi-topo--mlspci--tv-与-topo--mp)里那套路径类型（`src/graph/topo.cc` 的 `topoPathTypeStr`：`LOC NVL NVB C2C PIX PXB P2C PXN PHB SYS NET DIS`）：

- `NCCL_P2P_LEVEL`：两张 GPU 距离不超过这个级别才用 CUDA P2P（NVLink 或 PCIe 直通），否则走 SHM。默认 `PXB`（`src/graph/paths.cc` 的 `p2pLevel = PATH_PXB`），即同一 PCIe switch 下允许，跨 CPU（PHB、SYS）不允许——因为跨 CPU 的 P2P 在很多平台上比经 host 内存中转还慢。`NCCL_P2P_DISABLE=1` 等价于 `NCCL_P2P_LEVEL=LOC`。
- `NCCL_SHM_DISABLE=1`（`src/transport/shm.cc`）禁用共享内存传输，两张不能 P2P 的 GPU 会被迫走网络（哪怕在同一台机器上）。只在怀疑 SHM 路径有 bug 时用。
- `/dev/shm` 不只给 SHM transport 用：只要有需要 proxy 推进的连接（跨机的 NET 连接都是），每个进程的 proxy 线程就把待处理操作的池建在 `/dev/shm/nccl-XXXXXX` 里（`src/proxy.cc` 的 `proxyProgressInit`），这个池按上限静态分配 `MAX_OPS_PER_PEER × NCCL_MAX_LOCAL_RANKS` = 2048 × 144 个 `ncclProxyOp`。不用 cuMem 时，SHM transport 的缓冲也在这里。Docker 默认只给容器 64 MB 的 `/dev/shm`，`fallocate` 扩不上去，NCCL 初始化失败，日志是 `Error: failed to extend /dev/shm/nccl-… to … bytes`（`src/os/linux.cc`）。所以设 `NCCL_SHM_DISABLE=1` 绕不过去，要给容器 `--shm-size=1g`（NCCL 文档的推荐值）或 `--ipc=host`。
- `NCCL_NET_GDR_LEVEL`：GPU 与网卡距离不超过这个级别才启用 GPUDirect RDMA，默认也是 `PXB`（`netGdrLevel = PATH_PXB`）。GPU 和网卡跨了 CPU 时默认关 GDR，日志里那条 `[send] via NET/IB/…` 后面没有 `/GDRDMA`，数据经 host 内存中转，跨机 busbw 掉到 PCIe/内存拷贝的水平。**正确的修法是让 GPU 用对的网卡**（拓扑亲和、`NCCL_IB_HCA`），而不是把 level 放宽到 `SYS`——放宽后 GDR 跨 CPU 通常比不开还慢。

![NCCL_P2P_LEVEL 与 NCCL_NET_GDR_LEVEL：路径距离的阈值](/img/in-post/nccl-tests-tuning-and-debugging-hangs-path-ladder.svg)

### 6. 网络：`NCCL_IB_HCA`、`NCCL_IB_GID_INDEX`、`NCCL_IB_TC`、`NCCL_IB_QPS_PER_CONNECTION`、`NCCL_IB_SPLIT_DATA_ON_QPS`

全部在 `src/transport/net_ib/` 目录：

- `NCCL_IB_HCA`：限定 NCCL 使用的 IB 设备与端口，逗号分隔，`mlx5_0:1` 形式指定端口；前缀 `^` 排除、`=` 精确匹配（否则是前缀匹配，`mlx5_1` 会同时匹配 `mlx5_1` 和 `mlx5_10`）。生产环境**应当显式设置**：不设时 NCCL 会枚举所有 `ibv_get_device_list` 返回的设备，包括存储网、管理网上的 RoCE 网卡，出现 `Attempted to merge incompatible devices … Try selecting NICs of only one link type using NCCL_IB_HCA` 的告警或直接把流量分到慢网卡上。
- `NCCL_IB_GID_INDEX`：RoCE v2 必须指定正确的 GID index（对应 RoCE v2 + IPv4 的那一项，`show_gids` 可查）；IB 上不需要。设错的症状是 QP 建立失败或跨机完全不通。默认 -1 表示自动选择，多数 rdma-core 版本能选对，但混合 v1/v2 的环境仍需手动。
- `NCCL_IB_TC`：Traffic Class，RoCE 上用于把 NCCL 流量映射到配置了 PFC/ECN 的优先级队列（常见值 106 对应 DSCP 26），必须与交换机配置一致；IB 上一般不用。`NCCL_IB_SL` 是 IB 上的对应物。
- `NCCL_IB_QPS_PER_CONNECTION`（默认 1）：每个连接开几条 QP。多条 QP 在有多路径（ECMP）的以太网 fabric 上可以把一条流打散到多条链路，缓解哈希冲突；`NCCL_IB_SPLIT_DATA_ON_QPS`（默认 0）决定是把每个消息切开分到各 QP（1）还是各消息轮转（0）。IB fabric 有自适应路由时不需要；RoCE 上遇到多机带宽不稳、且交换机侧看到链路利用不均时试 2 或 4。
- 同文件里还有 `NCCL_IB_TIMEOUT`（默认 20）、`NCCL_IB_RETRY_CNT`（默认 7）、`NCCL_IB_AR_THRESHOLD`、`NCCL_IB_PCI_RELAXED_ORDERING`、`NCCL_IB_ROCE_VERSION_NUM`、`NCCL_IB_MERGE_NICS`；除 timeout 在大规模 RoCE 上偶尔需要调大之外，其余按默认。

![NCCL_IB_HCA 的四种写法各选中哪些网卡](/img/in-post/nccl-tests-tuning-and-debugging-hangs-ib-hca.svg)

![NCCL_IB_QPS_PER_CONNECTION：多条 QP 打散到多条路径](/img/in-post/nccl-tests-tuning-and-debugging-hangs-qps-ecmp.svg)

### 7. Socket 与 bootstrap：`NCCL_SOCKET_IFNAME`、`NCCL_SOCKET_NTHREADS`、`NCCL_NSOCKS_PERTHREAD`

`NCCL_SOCKET_IFNAME`（`src/misc/socket.cc` 的 `ncclFindInterfaces`）指定 bootstrap（交换 `ncclUniqueId` 之后建立 out-of-band 连接）以及 Socket transport 用的网口，支持前缀匹配与 `^` 排除。设错的典型症状是初始化 hang 在 bootstrap 阶段（`NCCL_DEBUG=INFO` 停在 `Bootstrap: Using <ifname>` 之后不动）或者选中了 docker0 之类不可路由的接口。它**不影响** IB 数据路径的选择——那是 `NCCL_IB_HCA` 的事。

`NCCL_SOCKET_NTHREADS`、`NCCL_NSOCKS_PERTHREAD`（`src/transport/net_socket.cc`）只在数据走 Socket transport 时有意义：多线程多 socket 才能把 TCP 推到接近线速。如果你在 IB/RoCE 集群上发现自己需要调它们，说明数据根本没走 RDMA，先回去看 "Using network" 那一行。

![NCCL_SOCKET_IFNAME 选 bootstrap 网口，NCCL_IB_HCA 选数据网卡](/img/in-post/nccl-tests-tuning-and-debugging-hangs-ifname.svg)

### 8. 特殊功能：`NCCL_CROSS_NIC`、`NCCL_NVLS_ENABLE`、`NCCL_COLLNET_ENABLE`

- `NCCL_CROSS_NIC`（`src/graph/search.cc`，默认 2）：ring 跨机时是否允许从一张网卡出、另一张网卡进。0 强制同网卡（rail-optimized 网络，即每张网卡接到独立的 leaf 交换机时应设 0）；1 允许；2 让 NCCL 按拓扑决定。设错在 rail 网络上会让流量跨 spine，多机 busbw 下降且不稳定。
- `NCCL_NVLS_ENABLE`（`src/transport/nvls.cc`，默认 2 = 自动）：Hopper 及之后 + NVSwitch 上启用 NVLink SHARP（多播归约）。如果[第三章第 3 小节](#3-三条参考线)的参考线上看到 H100 单机平台明显低于 370 GB/s（370 大致是 Ring 与 NVLS 的分界：超过它基本就能确定 NVLS 在工作），日志里又没有 `NVLS multicast support is available`，检查驱动版本与 Fabric Manager。
- `NCCL_COLLNET_ENABLE`（`src/init.cc`）：启用 SHARP（IB 交换机内归约）之类的 CollNet 插件，需要网络侧支持与 `NCCL_NET_PLUGIN`；一般集群不具备，保持默认。

![rail 网络上的 NCCL_CROSS_NIC：0 走同一条 rail，1 可能绕上 spine](/img/in-post/nccl-tests-tuning-and-debugging-hangs-cross-nic.svg)

### 9. 该动、少动、几乎不动

| 类别 | 参数 | 理由 |
|---|---|---|
| 生产环境应显式设置的 | `NCCL_IB_HCA` | 不设会枚举所有 RDMA 设备，混入慢网卡 |
| ^^ | `NCCL_SOCKET_IFNAME` | bootstrap 选错网口是初始化 hang 的第一原因 |
| ^^ | `NCCL_IB_GID_INDEX`（RoCE v2） | 自动选择不总是对 |
| ^^ | `NCCL_IB_TC` / `NCCL_IB_SL`（RoCE 有 PFC/ECN 时） | 流量必须落在配了无损的队列里 |
| ^^ | `NCCL_DEBUG=WARN`（生产）/ `INFO`（排障） | 见第四章 |
| ^^ | `NCCL_DEBUG_FILE`（多机排障时） | 不然 64 个进程的日志混在一起 |
| 排障时用来对照的（跑完就撤） | `NCCL_ALGO` / `NCCL_PROTO` | 确认某个算法/协议是否是问题源；确认后不要留在生产配置里 |
| ^^ | `NCCL_P2P_DISABLE` / `NCCL_SHM_DISABLE` / `NCCL_P2P_LEVEL` | 确认路径选择是否是问题源 |
| ^^ | `NCCL_NET_GDR_LEVEL` | 确认 GDR 是否是问题源；修法是改亲和不是放宽 level |
| ^^ | `NCCL_MIN/MAX_NCHANNELS` | 确认 channel 数是否偏保守；训练里要验证重叠 |
| ^^ | `NCCL_CROSS_NIC` | rail 网络上试 0 |
| ^^ | `NCCL_IB_QPS_PER_CONNECTION` | RoCE ECMP 不均时试 2/4 |
| 几乎永远不该动 | `NCCL_NTHREADS` / `NCCL_LL128_NTHREADS` | 默认就是上限 |
| ^^ | `NCCL_BUFFSIZE` / `NCCL_LL_BUFFSIZE` | 只有高延迟长链路才需要 |
| ^^ | `NCCL_IB_TIMEOUT` / `NCCL_IB_RETRY_CNT` | 调大只是把"报错"变成"更久的 hang" |
| ^^ | `NCCL_NVLS_ENABLE` / `NCCL_COLLNET_ENABLE` | 让 NCCL 自动判断；设 0 只用于验证它是不是 bug 源 |
| ^^ | `NCCL_TOPO_FILE` | 手写拓扑文件只用于虚拟机里探测不到拓扑的情形 |

Table: 参数分类：该动、少动、几乎不动

一条总原则：**每个改动都要用 nccl-tests 的前后两条曲线证明**，并且要看整条曲线而不是一个点。把 `NCCL_ALGO=Ring` 写进生产配置的团队，通常是三年前在某台机器上的某个消息大小上看到过 5% 的提升。

## 六、hang 的分类与定位工具

### 1. 为什么 hang 是集合通信的默认失败模式

[《NCCL 架构：拓扑探测、channel、算法与协议》的「执行期：enqueue、kernel 与 proxy」一节](/nccl-architecture-topology-channels-algorithms-and-protocols.html#九执行期enqueuekernel-与-proxy)讲过 NCCL kernel 的工作方式：每个 channel 的 block 在 device 内存的 flag 上自旋，等对端把数据和 flag 写过来；数据到了就处理、再向下一跳写。**没有任何一处有超时**——kernel 不知道"对端应该在多久内到"，也没有心跳。[《PyTorch 的通信栈》的「stream 语义」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#四stream-语义一次-all_reduce-的-streamevent-之舞)讲过 CPU 侧：`ncclAllReduce` 在 enqueue 之后立即返回，Python 线程继续往下走，直到下一个需要 GPU 结果的同步点（`.item()`、`torch.cuda.synchronize()`、下一步的 `loss.backward()` 隐含的依赖）才阻塞在 `cudaStreamSynchronize` 或 event 等待上。

于是一个 rank 少调一次 all_reduce 的后果是：它的下一次 all_reduce 在 communicator 上与其他 63 个 rank 的这一次配成一对——NCCL kernel 不带序号，各 rank 按入队顺序配对。两次大小不同（多数情况）时收发字节数对不上，所有 kernel 都在 flag 上自旋，CPU 线程阻塞在同步点，日志停在同一行；每次大小都相同时这一次会"成功"（错位的两步数据加在一起），错位一路延续到最后一次：别人多出的那次 all_reduce 没有对手，这时才 hang。所有人都在等，没有人会报错。唯一会打破这个僵局的是 ProcessGroupNCCL 的 watchdog：每个 `WorkNCCL` 从创建起计时，超过 `timeout` 就判定超时（`WorkNCCL::checkStatus`），日志里出现 `Operation timed out after 600000 ms`，随后是 `Aborting process on rank N due to timeout - timeout watchdog detected operation timeout`。这两行在**每个手里有未完成 work 的 rank** 上出现，但只说超时了，不说是哪一次操作、多大的 tensor：那些信息在 Flight Recorder 里。

所以 hang 的排查等价于回答一个问题：**是所有 rank 都在等同一个不存在的东西（网络/硬件/死进程），还是有一个 rank 在等别的东西（调用不一致）？** 前者看基础设施，后者看代码。

![rank 2 少调一次 all_reduce：全体互等到 watchdog 超时](/img/in-post/nccl-tests-tuning-and-debugging-hangs-skip-deadlock.svg)

### 2. 六类 hang

| 类别 | 机制 | 现象特征 |
|---|---|---|
| A 集合通信参数不一致（tensor 大小 / dtype 不同） | rank 3 传 1 MB+4 KB，其他传 1 MB；NCCL 不校验 count 跨 rank 是否一致，ring 上各 rank 按自己的 count 切块，收发字节数对不上 | 要么 hang（多数），要么静默完成给出错误结果（少数，取决于协议与切块对齐）；Flight Recorder 报 `SIZE_OR_SYNTAX_MISMATCH` 或 `COLLECTIVE_DTYPE_MISMATCH` |
| B 调用顺序 / 次数不一致 | rank 2 因 if 分支跳过一次 all_reduce（或多做一次）；之后它第 k+1 步的调用会和别人第 k 步的配对 | 各 rank 停在不同的步上；按 `collective_seq_id` 对齐时，rank 2 在该序号上顶着下一步的形状；若各次大小恰好相同则要到最后一次才 hang，这时 rank 2 的 `collective_seq_id` 比别人少 1 |
| C send/recv 不配对 | rank 0 send 给 1，rank 1 没有 recv（或 recv 自 2）；流水线并行的 stage 边界最常见 | 只有涉及的 rank 先停<br/>其他 rank 走到下一次集合通信后被连锁拖住<br/>Flight Recorder 里 `is_p2p` 条目找不到配对 |
| D 两个 communicator 交叉等待 | rank A 先在 comm1 上 all_reduce 再在 comm2 上；rank B 顺序反过来；两个 kernel 各占着 SM 等对方 | 经典死锁<br/>各 rank 各自"合法"，只是顺序不同<br/>py-spy 看到不同 rank 停在不同 PG 的调用上 |
| E 一个 rank 崩溃 / 被 kill / 卡在非通信代码 | rank 17 OOM 退出、被 OOM killer 杀、Python 异常退出但没触发 abort；或者活着但卡在 dataloader / checkpoint / GIL 死锁 / 第三方库的 mutex | ps 看进程数少了一个<br/>dmesg 有 Killed process<br/>py-spy 看它的栈不在 c10d 里<br/>其他所有 rank 停在同一序号且状态一致 |
| F 网络或硬件真的断了 | 链路 down、网卡 reset、交换机重启、GPU Xid 错误、NVLink 错误 | NCCL WARN：`Got completion from peer … with status=…` / `Cuda failure` / `Connection closed by remote peer`<br/>dmesg 有 mlx5 / Xid<br/>ibstat 的 State 不是 Active<br/>所有 rank 停在同一序号 |

Table: 六类 hang：机制与现象特征

![六类 hang：4 个 rank 各停在哪里](/img/in-post/nccl-tests-tuning-and-debugging-hangs-six-hangs.svg)

A～D 是代码问题，出现在特定步数、可复现，且各 rank 的"最后一次操作"**不一致**；E、F 是环境问题，随机出现，各 rank 的"最后一次操作"**一致**（除了崩掉的那个没有）。这个区分是第九章决策树的第一层。

### 3. 看栈：py-spy、gdb、cuda-gdb

hang 发生后进程都还在（watchdog 默认 10 分钟后才动手），这 10 分钟是取现场的窗口，先看栈。三个工具看三层：

```bash title="py-spy / gdb / cuda-gdb 看三层栈"
# Python 栈：每个 rank 停在哪一行 Python 代码。--native 会带上 C 栈
py-spy dump --pid <pid>                    # 不需要 root，不 attach，秒级
py-spy dump --pid <pid> --native | head -80

# C++ 栈：确认是阻塞在 cudaStreamSynchronize / ncclCommAbort / TCPStore wait 还是别的 mutex
gdb -p <pid> -batch -ex "thread apply all bt" 2>/dev/null > gdb.rank${RANK}.txt

# kernel 是否在跑：NCCL kernel 在自旋时 nvidia-smi 的 GPU-Util 是 100%、SM 有占用但没有进展
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
cuda-gdb -p <pid>   →  (cuda-gdb) info cuda kernels     # 看到 ncclDevKernel_* 一直在，即 kernel 在等
```

把 64 个 rank 的 `py-spy dump` 收集到一处（用 pdsh / clush / Slurm 的 `srun --overlap`），然后比较：

- 63 个停在 `train.py:312 loss.backward()` → `.../c10d ... work.wait()`，1 个停在 `dataloader.py` 的 `queue.get()` 或 `torch.save`：类 E，这个 rank 就是答案；
- 所有 64 个停在同一行同一个 all_reduce：类 E（崩了的那个不在列表里，数进程数）或类 F（看 dmesg、ibstat、NCCL WARN）；
- 一部分停在 `all_reduce`、一部分停在 `send`/`recv`：类 C；
- 停在不同 process group 的调用上：类 D；
- 都停在 all_reduce 但行号不同（一个在 step k 的 forward、其他在 step k 的 backward）：类 A 或 B，需要 Flight Recorder 确认是哪一次。

py-spy 的局限是只能看到"卡在哪个调用"，看不到"卡的这个调用和别人的哪个调用配对"，也看不到已经完成的历史。这正是 Flight Recorder 补上的部分。

![64 份 py-spy 栈的五种分布与对应的 hang 类别](/img/in-post/nccl-tests-tuning-and-debugging-hangs-stack-patterns.svg)

> [!NOTE] Java 经验参照：jstack 的死锁报告与集合通信的 hang
> 一个 Java 进程卡住时 `jstack` 打出全部线程栈，JVM 还能直接给出 "Found one Java-level deadlock" 并指出谁持有谁在等的锁——因为锁和持有者都在同一个 JVM 里，等待图是现成的。`py-spy dump` 对单个 rank 做的是同一件事，但到此为止：集合通信的等待图跨 64 个进程，而且有一半在 GPU 上——kernel 只在 flag 上自旋，没有任何一方记下"我在等谁"。没有组件能替你算出这张图，只能把 64 份记录按序号对齐自己拼出来，这正是下一节 Flight Recorder 与 `fr_trace.py` 的工作：手工重建那张 jstack 免费给出的等待图。

### 4. Flight Recorder：记录什么、怎么开、怎么 dump

Flight Recorder 是 c10d 里的一个环形缓冲（`torch/csrc/distributed/c10d/FlightRecorder.hpp`）。它不在 NCCL 后端内部，而是靠挂在 process group 上的 `FlightRecorderHook`（`hooks/FlightRecorderHook.cpp`）填写，`init_process_group` 和 `new_group` 建组时自动挂上：

- **pre hook**：每次集合通信或 send/recv 下发之前，写入一条 entry，状态 `scheduled`；
- **post hook**：下发之后拿到 `Work`，登记一个回调，等这个 `Work` 成功完成，把 entry 改成 `completed`；
- **abort hook**：watchdog 判定超时或出错时，把整个缓冲写成文件。

一条 entry 的主要字段：

| 字段 | 内容 |
|---|---|
| `process_group` | 哪个组：名字与描述 |
| `collective_seq_id` | 该组内集合通信的序号，从 1 起；`*_coalesced` 一次调用算一条 |
| `p2p_seq_id` | 该组内 send / recv 的序号 |
| `profiling_name` | `nccl2:all_reduce` 这类名字；点对点带上两端，如 `nccl2:send 0->1`（组内 rank） |
| `input_sizes` / `input_dtypes`，`output_*` | 输入、输出 tensor 的形状与类型 |
| `state` | `scheduled` 已下发、没看到完成；`completed` 成功完成 |
| `frames` | 调用时的 Python 栈；`TORCH_FR_CPP_STACK=1` 再加 C++ 栈 |
| `time_created_ns`、`time_discovered_completed_ns` | 下发时刻、发现完成的时刻 |
| `timeout_ms` | 这次操作的 timeout |

Table: Flight Recorder 一条 entry 的主要字段

`scheduled` 不说明 kernel 有没有在 GPU 上开始：排在 GEMM 后面还没启动，和已经启动、正在自旋，看上去一样。

它记录的是**每一次调用**，不只是失败的那一次。所以 dump 出来的是"最近 N 次集合通信的完整账本"，包括每次的形状、每次的 Python 栈、每次是否完成。把 64 份账本按 `collective_seq_id` 对齐，就能看到在哪个序号上谁的记录与别人不同。

![Flight Recorder 的环形缓冲与其中一条 entry](/img/in-post/nccl-tests-tuning-and-debugging-hangs-fr-ring.svg)

开关与默认值（PyTorch 2.16.0）：

| 变量 | 默认 | 作用 |
|---|---|---|
| `TORCH_FR_BUFFER_SIZE` | 2000 | 环形缓冲条数，0 关闭 |
| `TORCH_FR_DUMP_ON_TIMEOUT` | 1 | 超时或出错时写文件 |
| `TORCH_FR_DUMP_TEMP_FILE` | `~/.cache/torch/comm_lib_trace_rank_` | 文件前缀，后接全局 rank 号；设了 `XDG_CACHE_HOME` 时用它代替 `~/.cache` |
| `TORCH_INCLUDE_STACK_TRACE` | 1 | dump 里带调用栈 |
| `TORCH_FR_CPP_STACK` | 0 | 记录时连 C++ 栈一起取，有开销 |
| `TORCH_FR_WAIT_TIMEOUT_DUMP_MILSEC` | 15000 | 一次 dump 的时限；超过就去掉调用栈再试一次 |
| `TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC` | 15000 | 终止进程前等多久，给写文件留时间 |

Table: Flight Recorder 的环境变量与默认值

启动脚本里常见的 `TORCH_NCCL_TRACE_BUFFER_SIZE`、`TORCH_NCCL_DUMP_ON_TIMEOUT`、`TORCH_NCCL_DEBUG_INFO_TEMP_FILE` 是前三个的别名，仍然有效；`TORCH_NCCL_ENABLE_MONITORING` 和 `TORCH_NCCL_DEBUG_INFO_PIPE_FILE` 设了不报错，也没有作用。

默认前缀在每台机器自己的 home 下，作业被清理后很难收齐，生产训练至少要把它指到共享存储：

```bash title="生产训练建议显式设置的 FR 变量"
export TORCH_FR_BUFFER_SIZE=2000
export TORCH_FR_DUMP_ON_TIMEOUT=1
export TORCH_FR_DUMP_TEMP_FILE=/shared/fr_dumps/${JOB_ID}/trace_   # 共享存储，后接 rank 号；目录要先建好
```

**超时自动 dump** 的流程，全部发生在超时的那个 rank 自己的进程里（`ProcessGroupNCCLUtils.cpp` 的 `timeoutWatchdog` 与 `ProcessGroupNCCL.cpp` 的 `abortProcess`）：

1. **发现**：watchdog 每 1 s 看一遍本 rank 的 work 队列，队头的 work 从入队到现在超过 `timeout`，打 `Operation timed out after … ms`。
2. **dump**：立刻运行 abort hook，`FlightRecorderHook` 把缓冲写成 `<前缀><全局 rank>`，15 s 写不完就去掉调用栈再试。每个进程只写一次。
3. **等待**：打 `Waiting 15000ms for health check and flight recorder dump before aborting`，再等 15 s。
4. **退出**：`::abort()`，进程以 SIGABRT 退出，不抛 Python 异常。

以 4 个 rank 为例，rank 0、1、3 的 all_reduce 等不到 rank 2：

![Flight Recorder 的自动 dump：超时的 rank 各写各的文件，掉队的 rank 2 队列为空、可能没有文件](/img/in-post/nccl-tests-tuning-and-debugging-hangs-fr-dump.svg)

**没有跨 rank 通知**，这决定了怎么读这批文件：

- 掉队的 rank 如果队列是空的（上一次通信早已完成，下一次还没发起），它的 watchdog 看不到任何异常，**可能不会留下文件**（按代码推出，未实测）。它随后被 torchrun 连带杀掉。所以缺哪个 rank 的文件，本身就是线索。
- 发起了形状不对或次数不对的调用的 rank，自己也有一个完不成的 work，也会超时、也有文件。
- 入队比别人晚 15 s 以上的 rank，可能在自己超时之前就被 torchrun 杀掉，同样没有文件。

**主动取**：在超时之前取到全部 rank 的记录，包括掉队的那个。PyTorch 的 `torch.distributed.debug` 提供一个调试服务，训练脚本开头加两行：

```python title="训练脚本里打开调试服务"
from torch.distributed.debug import start_debug_server
start_debug_server(port=25999)    # 每个 rank 都要调；依赖 Jinja2 与 aiohttp
```

每个 rank 起一个小 HTTP 服务，由 C++ 线程响应，Python 主线程停在通信调用上也能回答（取 Python 栈要拿 GIL，主线程抱着 GIL 卡死时只有 `fr_*` 能用）；rank 0 另起一个前端，把请求转发给所有 rank 再汇总。hang 住之后访问 rank 0：

```bash title="hang 住时从 rank 0 的调试服务取现场"
curl -s 'http://<rank0>:25999/stacks'                       > stacks.html   # 全部 rank 的 Python 栈
curl -s 'http://<rank0>:25999/fr_trace?backend=nccl2'       > fr.html       # 对齐好的表
curl -s 'http://<rank0>:25999/fr_dump_file?backend=nccl2'                   # 让每个 rank 写 <前缀><rank> 文件
```

`backend=nccl2` 不能省：每个后端一份缓冲，不带参数读到的是 gloo 的。`fr_dump_file` 写出的文件不带 Python 栈，要栈就看 `/stacks`。这是实验功能，没有鉴权，只能用在可信网络里。

自己写工具时可以直接调 `torch._C._distributed_c10d._dump_fr_trace(backend="nccl2")`，它返回本 rank 的 pickle 字节串。

### 5. `fr_trace.py` 怎么对齐

分析工具在 `torch/distributed/flight_recorder/fr_trace.py`，逻辑在 `components/`（`loader.py` 读文件、`builder.py` 建库、`utils.py` 匹配）：

```bash title="fr_trace.py 的用法与常用选项"
python -m torch.distributed.flight_recorder.fr_trace /shared/fr_dumps/${JOB_ID}/ -p trace_
# 或 python torch/distributed/flight_recorder/fr_trace.py <dir> --prefix trace_
#   -j / --just_print_entries        只打印所有 rank 的条目，不做匹配（先用它看一眼）
#   -j --selected-ranks 3 17         只打印这几个 rank（必须和 -j 一起用）
#   -j --pg-filters default tp       只打印某些 PG（必须和 -j 一起用）
#   --allow-incomplete-ranks         少了几个 rank 的文件也分析
#   --print_stack_trace              打出条目的 Python 栈
#   --mismatch_cap 10                最多打印前 10 处不匹配
#   -o db.pkl                        导出扁平数据库
```

它的算法（`builder.py` 的 `build_collectives`）：先把各 rank 的条目按 `record_id` 截到共同的起点（`align_trace_from_beginning`），然后贪心配对：每轮取第一个 rank 剩下的第一条 entry，到其他 rank 里找同一 PG、同一 `collective_seq_id` 的条目逐个比对（`utils.py` 的 `check_current_entry_match` 调 `match_one_event`），配齐的一组移出，再取下一条。一个 PG 出现第一处不匹配之后，后面的条目不再算配对成功（源码注释：配对可能已经错位），只记成 NCCLCall。比对结果是 `types.py` 里的 `MatchState`，一共六种：

| MatchState | 含义 | 对应 hang 类别 |
|---|---|---|
| `FULLY_MATCHED` | 原语、形状、dtype、状态都一致 | |
| `COLLECTIVE_TYPE_MISMATCH` | rank 3 在这个序号上是 all_gather，其他是 all_reduce | 类 B（顺序不一致） |
| `SIZE_OR_SYNTAX_MISMATCH` | 形状不一致，或 send/recv 不配对 | 类 A 或 C |
| `COLLECTIVE_DTYPE_MISMATCH` | dtype 不一致 | 类 A |
| `COLLECTIVE_STATE_MISMATCH` | 有的 completed、有的 scheduled | 没有直接对应的类别：broadcast 里先完成的 rank 属正常；all_reduce 出现时往类 F 查 |
| `UNDECIDED` | alltoall 这类需要看全部 rank 才能判断 | |

Table: MatchState 的六种结果与对应 hang 类别

输出里第一处非 `FULLY_MATCHED` 的序号和 `culprit` rank 就是答案。把 64 份账本按序号排成一张表，三大类 hang 各有一眼可辨的签名——这正是第九章决策树 hang 分支第一层"一致还是不一致"的判据：

下面三张表是 `fr_trace.py` 的视角：一行一个 rank，一格一条 entry；格内是 input_sizes（元素数）与状态：C = completed，S = scheduled（已下发、未完成）。

| rank | seq 4 | seq 5 | seq 6 | 说明 |
|---|---|---|---|---|
| rank 0 | [1M] C | [2M] C | [3M] S | |
| rank 1 | [1M] C | [2M] C | [3M] S | |
| rank 3 | [1M] C | [2M] C | **[3M+1K] S** | ← 只有它不同，看这条的 Python 栈 |
| rank 7 | [1M] C | [2M] C | [3M] S | |

Table: ① 类 A（代码）：同一序号上形状不同 → `SIZE_OR_SYNTAX_MISMATCH`，culprit = rank 3

类 B 的样子相同：跳过一次的 rank 在该序号上顶着"下一步"的形状 [4M]。

| rank | seq 4 | seq 5 | seq 6 | 说明 |
|---|---|---|---|---|
| rank 0 | [1M] C | [2M] C | [3M] S | |
| rank 1 | [1M] C | [2M] C | [3M] S | |
| rank 5 | [1M] C | [2M] C | **—** | ← 没调用 seq 6：卡在 torch.save |
| rank 7 | [1M] C | [2M] C | [3M] S | |

Table: ② 类 E-卡住（环境）：rank 5 比别人少一条，且它的最后一条是 C

这一行 rank 5 要靠调试服务主动取才有。只靠超时自动 dump 时，rank 5 多半没有文件，看到的是「其余 rank 完全一致，唯独缺 rank 5」；类 E-崩溃也是这个样子。两种情况都给 `fr_trace` 加 `--allow-incomplete-ranks`，再去看 rank 5 的进程：还在就是卡住，不在就是崩溃。

| rank | seq 4 | seq 5 | seq 6 | 说明 |
|---|---|---|---|---|
| rank 0 | [1M] C | [2M] C | [3M] S | |
| rank 1 | [1M] C | [2M] C | [3M] S | |
| … | … | … | … | |
| rank 63 | [1M] C | [2M] C | [3M] S | ← 无 culprit，且一个文件都不缺：看 WARN、dmesg |

Table: ③ 类 F（网络 / 硬件）：全部 rank 完全一致，都停在 seq 6、都是 S

类 B 有一种歧义：如果每一步的 all_reduce 大小完全相同，跳过一次的 rank 在后续每个序号上的形状都与别人一致，匹配会一路 `FULLY_MATCHED`，直到最后一个序号上别人有条目、它没有——这时报的是缺失条目（`Not all ranks joining collective`），指向同一个 rank，只是不能告诉你它是在哪一步跳过的。真实训练里 DDP bucket、FSDP 各层参数的形状各不相同，所以这个歧义很少出现；第十章 `hang_lab/` 的脚本故意让每步大小不同，就是为了让匹配结果无歧义。

{% include anim.html name="nccl-tests-tuning-and-debugging-hangs-fr-skip-steps" title="rank 2 少调一次 all_reduce：Flight Recorder 账本、hang、dump 与 fr_trace 配对的逐步演示（缩小为 4 个 rank）" %}

### 6. 按 hang 的类别选工具

每样工具能看到的东西不同，能覆盖的类别也不同：

| 工具 | 什么时候能用 | 看到什么 | 最适合的类别 |
|---|---|---|---|
| Flight Recorder 自动 dump | 超时之后 | 每个超时 rank 最近 2000 次调用的形状、栈、状态 | A、B、C |
| 调试服务 | 随时，要提前在脚本里打开 | 全部 rank 的栈与 Flight Recorder，含没超时的 rank | E-卡住、D |
| `py-spy dump` | 进程还在时 | 一个 rank 停在哪一行 | E-卡住 |
| `ncclras` | 进程还在时，不用提前准备 | 每个 communicator 各 rank 的调用计数 | B，以及不经过 PyTorch 的程序 |
| `TORCH_DISTRIBUTED_DEBUG=DETAIL` | 开发期、小规模复现 | 每次集合通信前核对各 rank 的操作类型、序号、形状、dtype，不一致当场报错 | A、B |
| stderr、dmesg、NCCL WARN | 随时 | 谁先死、死因 | E-崩溃、F |

Table: 排查 hang 的工具各在什么时候能用、看到什么

`DETAIL` 由 `ProcessGroupWrapper` 实现：真正的集合通信下发之前，先用 Gloo 把各 rank 的操作指纹收齐比一遍。它把「10 分钟后超时」变成「当场报出哪个 rank 不一致」，代价是每次通信都多一次跨 rank 同步，不能用在生产训练里。

类 E 的两个子类最容易混：

- **崩了**：进程不在，没有 dump 文件。答案在它的 stderr 与 dmesg 里。
- **活着但卡在别处**：进程还在，自动 dump 里多半缺它的文件；用调试服务取到的记录比别人**少一条**，且最后一条是 `completed`。

后一种就是"卡在通信之外"的签名，下一章用它解释 checkpoint 卡住为什么变成 NCCL timeout。

## 七、timeout 的语义

### 1. `init_process_group(timeout=)` 约束什么

`torch/distributed/distributed_c10d.py` 的 `init_process_group(timeout=None)`：NCCL 后端默认 `default_pg_nccl_timeout` = 10 分钟（`NCCLCommon.hpp` 的 `kProcessGroupNCCLDefaultTimeout` = 10 × 60 × 1000 ms；其他后端 `kProcessGroupDefaultTimeout` = 30 分钟）。这个值拷给每个 `WorkNCCL`，也可以在 `new_group(timeout=)` 里按 PG 覆盖。

它约束的是：**从 `WorkNCCL` 对象创建（即 CPU 线程调用 `dist.all_reduce` 的那一刻，`workStartTime = steady_clock::now()`）到 watchdog 观察到它的结束 event 完成之间的墙钟时间**。下图以 `async_op=True` 为例，把 CPU 线程、计算 stream、NCCL 内部 stream 与 watchdog 的时间线并排，标出这个区间：

![timeout 覆盖的区间：t0 时 CPU 调用 dist.all_reduce、workStartTime 起算；NCCL stream 先等计算 stream 上 30 s 的 GEMM，再跑自旋等对端的 NCCL kernel；watchdog 每 1 s 检查一次；timeout 从 t0 计到 end event 完成（时间轴示意，不按比例）](/img/in-post/nccl-tests-tuning-and-debugging-hangs-timeout-window.svg)

**说明**：

- 时钟从 CPU enqueue 开始，不是从 kernel 开始执行。如果 NCCL kernel 前面排着一个 30 秒的 GEMM（默认的 `async_op=False` 是直接排在当前 stream 上，`async_op=True` 是内部 stream 等当前 stream，见[《PyTorch 的通信栈》的「stream 语义」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#四stream-语义一次-all_reduce-的-streamevent-之舞)），这 30 秒也算在里面；
- 它不约束 CPU 侧的任何等待。`work.wait()` 默认是 stream 级等待不阻塞 CPU（《PyTorch 的通信栈》），Python 线程卡在别处与这个 timeout 无关——除非 `TORCH_NCCL_BLOCKING_WAIT=1`，那时 `wait()` 会在 CPU 上轮询完成状态，并在同一个 timeout 后抛 `DistBackendError`，这个模式下不起 watchdog 线程；
- 它不是 NCCL 的机制。`libnccl.so` 里没有任何 timeout（IB 层的 `NCCL_IB_TIMEOUT` 是 QP 重传超时，只对物理丢包起作用），全部超时逻辑在 c10d 的 watchdog 线程里。用 PyNccl（vLLM）或裸 NCCL 的程序没有这层保护，hang 就是永远 hang——这是 RAS 存在的一个理由。

### 2. 为什么 checkpoint 保存或数据加载卡住会表现为 NCCL timeout

设想 rank 5 在第 3000 步之后保存 checkpoint，`torch.save` 因为共享存储抖动卡了 15 分钟。其他 63 个 rank 已经进入第 3001 步，调用了 all_reduce，它们的 `WorkNCCL` 从此刻计时。rank 5 还没调用第 3001 步的 all_reduce——它甚至还没开始第 3001 步的 forward。10 分钟后，63 个 rank 的 watchdog 先后判定自己的 all_reduce 超时，各自打出 `Operation timed out after 600000 ms`，写自己的 Flight Recorder 文件，再等 15 s 后以 SIGABRT 退出。

rank 5 手里没有未完成的 work，它的 watchdog 认为一切正常。但同节点的 torchrun 发现有 worker 失败，会把剩下的 worker 一起结束，所以 rank 5 等不到第 15 分钟，在第 10 分钟出头就被杀了，日志里可能一行 NCCL 相关的内容都没有。

> [!NOTE] torchrun 下的错误处理模式
> 代码默认是 `TORCH_NCCL_ASYNC_ERROR_HANDLING=3`（SkipCleanUp）：不 abort communicator，直接终止进程。torchrun 会替没设这个变量的 worker 填 `1`（TearDown）：先 `ncclCommAbort` 再终止。两种模式都以 SIGABRT 结束，区别见[《PyTorch 的通信栈》的「错误处理与超时：watchdog 与 abort hook」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#八错误处理与超时watchdog-与-abort-hook)。

事后看日志：63 个 rank 报了 NCCL timeout，栈都停在 all_reduce，真正有问题的 rank 5 反而最安静。**根本原因是存储，现象是通信**。这是 NCCL timeout 最常见的误导：timeout 只说明"有 rank 在这次集合通信上等了 10 分钟"，不说明为什么等——等的对象可能根本不在通信代码里。这批 dump 给出的签名是上一章说的：63 份记录完全一致，唯独缺 rank 5。

![rank 5 卡在 torch.save 15 分钟：为什么报出来的是 NCCL timeout](/img/in-post/nccl-tests-tuning-and-debugging-hangs-ckpt-timeline.svg)

这也解释了为什么不能靠"调大 timeout"解决问题：timeout 是检测器，不是原因。把它调到 2 小时只会让 64 张卡多空转 2 小时。合理的做法反而是**适当调小**（比如训练稳态下一步不超过 30 秒，timeout 设 5 分钟），让问题更早暴露，同时用 Flight Recorder 保证暴露时有足够的信息。

### 3. watchdog 管不到的地方

把上一节的例子排成时间线（示意）：

| 时刻 | 超时的 63 个 rank | rank 5 |
|---|---|---|
| t = 0 | 下发 step 3001 的 all_reduce，`workStartTime` 起算 | 卡在 `torch.save` |
| 0～10 min | watchdog 每 1 s 查一次队头，没完成也没超时 | 队列为空，watchdog 每轮都正常 |
| t = 10 min | 判定超时 → 写 `trace_<rank>` | 仍卡在 `torch.save`，不知道别人超时 |
| 再过 15 s | `::abort()`，进程以 SIGABRT 退出 | 被同节点的 torchrun 结束 |

Table: 一次 checkpoint 卡顿从发生到作业退出的时间线

有两种情况 watchdog 给不出任何信号：

- **掉队的 rank 自己**：没有未完成的 work 就没有超时，也没有日志。
- **watchdog 自己卡住**：它每轮要调 `cudaEventQuery` 和 `ncclCommGetAsyncError`，驱动或 NCCL 出问题时这两个调用可能不返回。没有另一条线程盯着它，这个进程既不报错也不退出。

所以生产环境要在作业层面再加一道与 c10d 无关的检查，最简单的是"连续 N 分钟 step 没有前进，就先取一遍全体的栈，再重启作业"。这个 N 应当小于 `timeout`，这样取现场时掉队的 rank 还活着。

### 4. 回答核心问题

> 一个 64 卡训练任务在第 3000 步 hang 住，所有 rank 的日志都停在 all_reduce。是谁的问题、是哪一次 all_reduce、为什么会等到 timeout 才暴露？

**为什么等到 timeout 才暴露**：因为 NCCL 的 kernel 在 flag 上自旋而没有超时概念，NCCL 库本身不区分"对端慢"与"对端不来"，CPU 线程在 enqueue 后早已返回。系统里唯一的计时器在 c10d 的 watchdog 上：每个 work 从入队起算，默认 10 分钟。在这 10 分钟内没有任何组件有理由报错。"所有 rank 的日志都停在 all_reduce"只是因为 all_reduce 是每一步都要经过的同步点：不管谁掉队、因为什么掉队，其他人一定会停在下一次 all_reduce 上等他。

**是谁的问题**：分三步走。

**第一步、数进程。** `ps` / Slurm 看 64 个进程是否都在，少了的那个就是答案（类 E-崩溃），去看它的 stderr 与 dmesg。

**第二步、看 Flight Recorder。** 超时的 rank 各自把记录写到 `TORCH_FR_DUMP_TEMP_FILE` 前缀 + rank 号，先数文件齐不齐，再跑 `fr_trace.py`，三种结果指向三个方向：

- 报出某个序号上的 `SIZE_OR_SYNTAX_MISMATCH` / `COLLECTIVE_TYPE_MISMATCH` 并给出 culprit：代码问题（类 A/B），culprit 就是掉队者——去看它那条 entry 的 Python 栈，通常是一个只在特定 rank 或特定数据上走的分支。
- 缺某个 rank 的文件，其余完全一致：它没有发起这次 all_reduce，卡在通信之外（类 E-卡住）。进程已经被清理时看它自己的日志停在哪；下次复现时在超时之前对它 `py-spy dump`，或者用调试服务取它的记录，会看到比别人少一条、最后一条是 `completed`。
- 64 份记录一份不缺且**完全一致**，都停在同一序号且都未完成：不是任何 rank 的代码问题，是网络或硬件（类 F）——查每个节点的 `dmesg`（Xid、mlx5 错误）、`ibstat`（State/Rate）、NCCL WARN 日志（`Got completion … with status=…`），交换机侧看端口计数。

**第三步、没有 Flight Recorder 时退一步。** 如果它被关掉了（`TORCH_FR_BUFFER_SIZE=0`），用 `py-spy dump` 全体比栈，或者事后在复现时开 `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL` 比各 rank 最后一行的 `opCount`。

**是哪一次 all_reduce**：Flight Recorder 的 entry 有 `collective_seq_id`、`profiling_name`、`input_sizes`、`pg_name` 与调用时的 Python 栈。三样信息各回答一个问题：

- 序号告诉你这是本 PG 的第几次集合通信；
- 形状与 PG 名告诉你它是 DDP 的哪个 bucket、FSDP 的哪一层的 reduce_scatter、还是 TP 组的某次 all_reduce；
- Python 栈直接给出文件与行号。

watchdog 的日志本身不带序号和形状，只有时长与 rank，所以没有 Flight Recorder 就答不出"是哪一次"。退而求其次，`NCCL_DEBUG_SUBSYS=COLL` 的 `opCount` 是同一个东西的 NCCL 侧编号（每个 communicator 独立计数），配合 `count` 与 `datatype` 也能反推出是哪个 bucket。

"第 3000 步"这个信息可以这么用：如果 hang 稳定出现在同一步，几乎肯定是代码路径（第 3000 步做了 checkpoint / eval / 学习率调整 / 数据集切换）而不是网络；如果每次 hang 的步数不同，优先怀疑环境。

## 八、正确性问题

### 1. 浮点归约顺序：同一份数据、不同的和

浮点加法不满足结合律。ring all_reduce 里第 k 个分块在 rank k 上按 ring 的顺序累加，tree 按树的结构累加，NVLS 在 NVSwitch 里按硬件的顺序累加；同一组输入，三种算法给出的 `sum` 在最后几位上可以不同。同一算法内部，channel 数、chunk 大小的变化也会改变累加顺序。所以：

- 同一作业内两次运行结果的 bit 级差异，如果只发生在最后几个有效位、且随算法/规模变化，是正常的；
- 各 rank 拿到的结果**互相一致**是 all_reduce 的语义保证（每个分块只在一处归约再广播），不一致是 bug（见第 4 小节的数据竞争）；
- 需要 bit 级可复现时，固定 `NCCL_ALGO`、`NCCL_PROTO`、channel 数，并接受性能损失；或者在框架层用确定性归约（例如先 all_gather 再本地按固定顺序求和，通信量增加 n 倍）。

![浮点归约顺序：同样四个 fp32 数，ring 式得 1，tree 式得 2](/img/in-post/nccl-tests-tuning-and-debugging-hangs-fp-order.svg)

`nccl-tests -c 1` 的校验绕开了这个问题：`src/common.cu` 的 `CheckDelta` 调用 `verifiable/verifiable.cu` 的 `ncclVerifiableVerify`，输入数据由 `ncclVerifiablePrepareInput` 按 rank 数、rank 号与元素下标精心构造（`verifiable.h` 的注释：carefully craft floating point input to produce exactly predictable output），使归约结果不依赖累加顺序，所以浮点类型也做精确比对，只有 `avg` 算子对浮点类型放宽到 2 ulp（因为预乘 1/n 的中间精度未定义）。因此 `#wrong` 非零基本可以视为真正的数据错误，而不是归约顺序引起的精度差异。

### 2. 算法依赖的数值差异

LL 和 LL128 协议在传输时把数据与 flag 打包（LL 8 字节数据 + 8 字节 flag，LL128 每 128 字节 120 字节数据），Simple 协议整块传输，三者的**数值结果应当相同**——协议只改变搬运方式，不改变累加顺序。算法（Ring / Tree / NVLS / PAT）会改变累加顺序。所以调试"换了 NCCL 版本 loss 曲线不一样了"时，先用 `NCCL_ALGO` 固定算法看差异是否消失；消失则是归约顺序，是正常的；不消失再怀疑 bug。

历史上确有 LL128 在特定 PCIe 拓扑上因为 128 字节原子性假设不成立而产生错误数据的案例，NCCL 在拓扑探测里已针对已知平台禁用；如果 `-c 1` 在某台机器上报 `#wrong`，`NCCL_PROTO=^LL128` 对照一次是标准动作。

### 3. NaN 的来源与 `TORCH_DIST_NAN_CHECK`

一个 rank 的梯度里出现 NaN，all_reduce 之后所有 rank 的梯度都是 NaN——归约把 NaN 传染给所有人，事后无法知道源头是谁。`TORCH_DIST_NAN_CHECK=1` 在建组时挂上一个 `NanCheckHook`（`hooks/NanCheckHook.cpp`），每次集合通信与 send **之前**在当前 stream 上跑一个 `checkForNan` kernel（`NanCheck.cu`）检查要发送的 tensor；发现 NaN 就触发 device-side assert（`CUDA_KERNEL_ASSERT(!isnan(...))`），报错落在产生 NaN 的那个 rank 自己的进程里。broadcast 和 scatter 只查 root，因为其他 rank 的 buffer 还没有有效内容。它对所有后端有效，不只 NCCL。代价是每次通信多一个扫描 kernel，约等于多读一遍输入，只在追 NaN 时开。

> [!NOTE] 旧变量名不再起作用
> `TORCH_NCCL_NAN_CHECK=1` 设了不报错，也不检查任何东西。开了它却没有 rank 报错，不能当作"输入都没有 NaN"的证据。

它检查的是输入不是输出，所以能区分"本 rank 产生了 NaN"与"别的 rank 传来的 NaN"：前者本 rank 报错，后者本 rank 不报、别的 rank 报。NaN 的来源通常在计算侧（溢出、除零、坏数据），通信层只是传播者；但有一类 NaN 是通信层引入的——第 4 小节的数据竞争让 all_reduce 读到了尚未写完的 buffer，读到的垃圾恰好是 NaN 模式。

![NaN 从哪个 rank 来：TORCH_DIST_NAN_CHECK 开与不开](/img/in-post/nccl-tests-tuning-and-debugging-hangs-nan-check.svg)

### 4. 多 communicator 与多 stream 的数据竞争

[《PyTorch 的通信栈》的「输入 tensor 的生命周期与 Caching Allocator」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#五输入-tensor-的生命周期与-caching-allocator)讲了两种情形：默认的 `async_op=False` 把 NCCL kernel 直接排在当前 stream 上；`async_op=True` 用 ProcessGroupNCCL 的内部 stream，与当前 stream 靠 event 建依赖。输入 tensor 的引用由 `InputTensorShelf` 多持有一份，直到通信结束。当用户绕过这套机制时会出问题：

- **自建 stream 上调用集合通信而不建依赖**：`with torch.cuda.stream(s): dist.all_reduce(t)`——NCCL kernel 排在 `s` 上（`async_op=True` 时排在内部 stream 上，先等 `s`），但如果 `t` 是在默认 stream 上刚算出来的、而 `s` 与默认 stream 之间没有 event，all_reduce 可能读到旧值。症状是结果偶尔错、与负载相关。
- **两个 PG 用 `async_op=True` 并发操作重叠的 buffer**：每个 PG 有自己的内部 stream，互相不等。DP 组 all_reduce 的梯度 buffer 与 TP 组 all_reduce 的激活 buffer 不会重叠，但用户自己 `new_group` 出的多个组如果操作同一个 tensor 的不同 view 且不同步，会竞争。
- **`async_op=True` 之后在 `wait()` 之前修改输入**：《PyTorch 的通信栈》核心问题的答案——修改会被通信 kernel 读到，结果不确定。
- **输入 tensor 被 Caching Allocator 提前回收再分配给别的计算**：`InputTensorShelf` 防的就是这个；自写扩展直接调 NCCL 时没有这层保护。

![在自建 stream 上发起 all_reduce：NCCL 读到没算完的 t](/img/in-post/nccl-tests-tuning-and-debugging-hangs-stream-race.svg)

这类问题的共同签名是：**各 rank 的 all_reduce 结果不一致**（对 all_reduce 之后的 buffer 算一个校验和，all_gather 收齐来比），并且随时序变化。`TORCH_DISTRIBUTED_DEBUG=DETAIL` 在这里帮不上忙：它只核对操作类型、形状和 dtype，不看数值。定位手段是 `CUDA_LAUNCH_BLOCKING=1` 或强制在通信前后 `torch.cuda.synchronize()`——问题消失即证实是竞争，然后二分找缺失的依赖。

### 5. 用 nccl-tests 做正确性验收

新机器、新驱动、新 NCCL 版本上线前跑一遍带校验的全量扫描：

```bash title="带校验的全量扫描验收"
for t in all_reduce reduce_scatter all_gather broadcast reduce alltoall sendrecv; do
  ./build/${t}_perf -b 8 -e 1G -f 2 -g 8 -n 5 -w 2 -c 1 -o all -d all -T 600 2>&1 | tee check.${t}.log
done
grep -H "Out of bounds" check.*.log     # 全部应为 "0 OK"
```

`-o all -d all` 让每个算子与每种类型的组合都跑一遍。它不能发现框架层的竞争，但能排除 NCCL 与硬件层的数据错误（坏的 NVLink 链路、PCIe 的 relaxed ordering 问题、GDR 缓存一致性问题都曾以 `#wrong` 非零的形式被发现）。

## 九、决策树

把前面各章收成三棵树。每个叶子给出"看什么"与"做什么"。

### 1. 慢

先看曲线偏在哪一段，再按这一段往下查：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：「慢」的判别树——先和参考线比出偏在哪一段，跨机再先用 ib_write_bw 把网络本身排除
flowchart TB
    START["<b>先做基线</b><br/>• nccl-tests 单机、多机各一条曲线<br/>• 与第三章参考线、cost_model 预测比<br/>• 跨机时另测两机之间的 ib_write_bw"]
    START --> Q1{"偏在哪一段？"}
    Q1 -->|"右端平台低，节点内"| IN["<b>节点内路径或 channel</b><br/>• topo -m：GPU 间是 NV# 还是 PIX / PXB / SYS<br/>• 日志是 via P2P 还是 via SHM<br/>• channel 数是否明显偏少<br/>• H100 上没有 NVLS 那一行：驱动或 Fabric Manager"]
    Q1 -->|"右端平台低，跨机"| Q2{"ib_write_bw 正常？"}
    Q2 -->|"不正常"| NET["<b>网络本身</b><br/>• 链路速率、PFC / ECN、丢包计数<br/>• 不是 NCCL 的问题"]
    Q2 -->|"正常"| X["<b>NCCL 没用好网络</b><br/>• Using network Socket：没走 RDMA<br/>• 日志没有 GDRDMA：修 GPU 与网卡的亲和<br/>• 网卡少于 GPU 或混入慢网卡：NCCL_IB_HCA<br/>• 时高时低：QPS_PER_CONNECTION、CROSS_NIC=0"]
    Q1 -->|"左端整体偏低"| S["<b>小消息延迟</b><br/>• -U 1 的 proto 应为 LL / LL128<br/>• 进程与 GPU、网卡是否同 NUMA<br/>• proxy 线程是否被抢占"]
    Q1 -->|"曲线正常，训练慢"| FW["<b>框架侧</b><br/>• 小消息没合并：bucket、FSDP 策略<br/>• 多个组共享网卡、争 SM"]
    classDef dec fill:#fff8e1,stroke:#f9a825;
    classDef leaf fill:#e3f2fd,stroke:#1565c0;
    class Q1,Q2 dec;
    class IN,NET,X,S,FW leaf;
```

每个叶子的完整检查项：

- **先做**：nccl-tests 单机基线 + 多机基线 + 与第三章参考线比 + 与 `cost_model` 预测比
- **大消息 busbw 低（节点内）**
  - 查 `nvidia-smi topo -m`：GPU 间是 NV# 还是 PIX/PXB/SYS？NVLink 是否降级（`nvidia-smi nvlink -s`）
  - 查 `NCCL_DEBUG=INFO`：`via P2P/…` 还是 `via SHM/…`？→ SHM 说明 P2P 被禁或 level 不够：查 `NCCL_P2P_LEVEL`/`DISABLE`、IOMMU、ACS
  - 查 channel 数（`-U 1` 的 `#channels`，或日志里 `Channel NN/…` 的最大编号）→ 明显少于预期：试 `NCCL_MAX_NCHANNELS` 对照，怀疑拓扑探测（`NCCL_TOPO_DUMP_FILE` 看 XML）
  - H100 上低于 350 GB/s 且无 `NVLS multicast support is available` → 驱动/Fabric Manager
- **大消息 busbw 低（跨机）**
  - 先单独测网络：`ib_write_bw` 两机之间能到多少？低 → 网络问题，不是 NCCL 的
  - `Using network Socket` → 没走 RDMA：libibverbs/驱动/`NCCL_IB_DISABLE`/容器里缺 `/dev/infiniband`
  - `[send] via NET/IB/…` 后面没有 `/GDRDMA` → GDR 没开：nvidia-peermem/DMA-BUF 是否加载；GPU 与网卡是否同 PCIe switch；修亲和而不是放宽 level
  - `NET/IB : Using [...]` 列出的设备数 < GPU 数，或混入了不同链路类型 → `NCCL_IB_HCA` 限定
  - `via NET/IB/<dev>` 的 dev 与 GPU 不亲和 → 拓扑探测或容器拓扑可见性问题；`NCCL_TOPO_FILE` 兜底
  - RoCE：ibstat 的 `port_rcv_errors` / 交换机丢包计数上升 → PFC/ECN、`NCCL_IB_TC` 与交换机队列不一致
  - 带宽不稳、时高时低 → ECMP 哈希不均：`NCCL_IB_QPS_PER_CONNECTION=2/4`；或 rail 网络上 `NCCL_CROSS_NIC=0`
  - 都正常但平台仍明显低于参考线（差一两成以上）→ `NCCL_BUFFSIZE`（高延迟链路）；NCCL 版本；固件
- **小消息延迟高（time 列左端偏大）**
  - nccl-tests `-U 1` 看 proto：小消息应为 LL/LL128；是 Simple → 查 `NCCL_PROTO` 是否被设置、LL128 是否被拓扑禁用
  - 进程绑核：numactl / taskset 是否让进程与 GPU、网卡在同一 NUMA
  - proxy 线程被抢占：top 看 CPU 是否满载；训练时预留核给 NCCL
  - 训练里小消息多而 nccl-tests 正常 → 框架没合并：DDP bucket、FSDP 的 reshard 策略、functional collective 的重排
- **多机远差于单机 / 节点数**
  - 跨机的每一项 + 检查是否每节点网卡数 < GPU 数 + `NCCL_CROSS_NIC`

### 2. hang

hang 指 watchdog 报 timeout，或没有 watchdog 时进程不动。整棵树先数进程，再看 Flight Recorder 的文件齐不齐，最后看记录一致不一致：缺谁先查谁，都在且一致是环境问题，不一致是代码问题。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：hang 的判别树——先数进程数，再数 dump 文件，最后看各 rank 的 Flight Recorder 记录一致不一致
flowchart TB
    START["<b>watchdog 报 timeout 或进程不动</b><br/>先收齐：进程数、全体 py-spy dump、FR dump、NCCL WARN、dmesg"]
    START --> Q1{"超时前进程数够吗？"}
    Q1 -->|"少了"| E1["<b>类 E-崩溃</b><br/>看缺失 rank 的 stderr 与 dmesg"]
    Q1 -->|"都在"| Q0{"FR 文件齐吗？"}
    Q0 -->|"缺某个 rank，其余一致"| E2["<b>类 E-卡住</b><br/>卡在通信之外"]
    Q0 -->|"一份不缺"| Q2{"各 rank 的 FR 记录一致吗？"}
    Q2 -->|"完全一致：同序号、未完成"| Q3{"有 NCCL WARN 吗？"}
    Q3 -->|"有"| F1["<b>类 F</b><br/>网络或 GPU 硬件"]
    Q3 -->|"没有"| F2["<b>类 F 的静默版，或 NCCL bug</b><br/>cuda-gdb 确认 kernel 在自旋"]
    Q2 -->|"某序号报 MISMATCH 并给出 culprit"| AB["<b>类 A / B</b><br/>形状或调用次数不一致"]
    Q2 -->|"某 rank 少一条，且末条是 completed"| E2
    Q2 -->|"p2p 条目找不到配对"| C2["<b>类 C</b><br/>send / recv 不配对"]
    Q2 -->|"各 rank 停在不同 PG"| D2["<b>类 D</b><br/>多 communicator 交叉等待"]
```

每个叶子看什么、做什么：

- **先做**：数进程数；收集全体 py-spy dump；收集 Flight Recorder dump；grep 全体 NCCL WARN；看 dmesg
- **进程数少了** → 类 E-崩溃：看缺失 rank 的 stderr（OOM/异常）、dmesg（Killed process / Xid）
  - 处理：修根因；用 torchrun 这类启动器，一个 worker 死了就结束整个作业，不必等满 timeout
- **所有 rank 的 FR 文件都在，记录一致（同序号、都未完成）**
  - 有 NCCL WARN（completion error / Cuda failure / Connection closed）→ 类 F：网络或 GPU 硬件
    - ibstat（State/Rate）· dmesg（mlx5、Xid）· `nvidia-smi -q`（Xid、ECC）· 交换机
  - 无 WARN → 也可能是类 F 的静默丢失，或 NCCL bug；cuda-gdb 确认 kernel 在自旋；换 NCCL 版本对照
- **FR 报某序号 SIZE_OR_SYNTAX / TYPE / DTYPE MISMATCH，给出 culprit**
  - → 类 A/B：代码问题。看 culprit 那条 entry 的 Python 栈，找只在该 rank 上走的分支（按 rank 的 if、按数据的 if、动态 shape、只在 rank 0 做的 eval/log）
- **自动 dump 缺某个 rank 的文件；或用调试服务取到的记录里，它比别人少一条且最后一条是 completed**
  - → 类 E-卡住：对它 py-spy dump。常见：`torch.save`、DataLoader、logging、GIL 死锁、第三方锁
- **部分 rank 停在 send/recv、部分停在集合通信；FR 里 `is_p2p` 条目找不到配对**
  - → 类 C：流水线 stage 边界的 send/recv 数量或 peer 不一致；检查 micro-batch 数、warmup 阶段的调度
- **各 rank 停在不同 PG 的调用上**
  - → 类 D：多 communicator 顺序不一致。统一各 rank 上 PG 的调用顺序；或用 `batch_isend_irecv` / coalescing 合并

### 3. 错

先分是不是 NaN，再看各 rank 的结果互相一致不一致：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：「错」的判别树——NaN 先找源头 rank；结果一致是归约顺序，不一致再看加同步是否消失、nccl-tests 是否也报错
flowchart TB
    START["<b>结果不对</b><br/>• 与预期、与上一版本、或各 rank 之间对不上<br/>• NAN_CHECK 即 TORCH_DIST_NAN_CHECK=1<br/>• 比结果：算校验和再 all_gather<br/>• synchronize：通信前后各加一次 torch.cuda.synchronize()"]
    START --> QN{"是 NaN 吗？"}
    QN -->|"是"| NC{"开 NAN_CHECK 后<br/>有 rank 报错？"}
    NC -->|"有"| SRC["<b>报错的 rank 就是源头</b><br/>• 查它的计算：溢出、除零、坏样本"]
    NC -->|"没有"| Q3
    QN -->|"不是"| Q1{"各 rank 结果一致？"}
    Q1 -->|"一致，只差最后几位"| FP["<b>浮点归约顺序</b><br/>• 固定 NCCL_ALGO 看差异是否消失<br/>• 正常现象；要复现性就固定算法与 channel"]
    Q1 -->|"不一致"| Q3{"加 synchronize<br/>后消失？"}
    Q3 -->|"消失"| RACE["<b>stream 依赖缺失</b><br/>• async_op 后过早改输入<br/>• 自建 stream 没等计算 stream<br/>• allocator 提前回收"]
    Q3 -->|"不消失"| Q2{"nccl-tests -c 1<br/>也报 #wrong？"}
    Q2 -->|"不报"| CALL["<b>调用不一致</b><br/>• 各 rank 的次数、形状、op 对不上<br/>• 开 DETAIL 当场核对"]
    Q2 -->|"报"| HW["<b>NCCL 或硬件层</b><br/>• NCCL_PROTO=^LL128 对照<br/>• nvidia-smi -q 看 ECC、Xid"]
    classDef dec fill:#fff8e1,stroke:#f9a825;
    classDef leaf fill:#e3f2fd,stroke:#1565c0;
    classDef bad fill:#ffebee,stroke:#c62828;
    class QN,NC,Q1,Q2,Q3 dec;
    class SRC,FP,CALL leaf;
    class RACE,HW bad;
```

每个叶子的完整检查项：

- **各 rank 结果互相一致，但与预期 / 上一版本有微小差异**
  - → 浮点归约顺序：固定 `NCCL_ALGO` 看差异是否消失；正常现象，需要复现性时固定算法与 channel
- **各 rank 结果互相不一致**
  - 加 `torch.cuda.synchronize()` 后消失 → stream 依赖缺失 / async_op 后过早修改输入 / allocator 回收
  - 不消失 → 先开 `TORCH_DISTRIBUTED_DEBUG=DETAIL` 核对各 rank 的操作类型、次数、形状是否一致
  - nccl-tests `-c 1` 也报 `#wrong` → NCCL 或硬件层：`NCCL_PROTO=^LL128` 对照；`nvidia-smi -q` 看 ECC/Xid；换卡
- **NaN**
  - `TORCH_DIST_NAN_CHECK=1` → 报错的 rank 就是源头；看该 rank 的计算（溢出、除零、坏样本）
  - 无 rank 报错但结果 NaN → 通信过程中引入：数据竞争（见上）或硬件错误

### 4. 一小时排障流程

- **第 0–10 分钟**：收集：进程数、全体 py-spy dump、FR dump、NCCL WARN、dmesg、ibstat、nvidia-smi -q
- **第 10–20 分钟**：分类：按上面三棵树的第一层判断是 慢/卡/错，是 代码/环境
- **第 20–40 分钟**：定位：fr_trace.py 对齐（卡）/ nccl-tests 基线与 INFO 日志八行（慢）/ 固定算法对照（错）
- **第 40–60 分钟**：验证：改一处、跑 nccl-tests 或 hang_lab 复现脚本确认；把结论与环境记录归档

超过一小时还没有定位到层，通常是因为跳过了第 0–10 分钟的收集直接开始猜。

![一小时排障：收集、分类、定位、验证四段](/img/in-post/nccl-tests-tuning-and-debugging-hangs-hour-plan.svg)

## 十、本文小结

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
  - SUBSYS 选 GRAPH/NET/TUNING/COLL；`DEBUG_FILE` 的 `%h`/`%p`；八行速查；RAS/ncclras 是 NCCL 侧的 opCount 对齐
- **hang**
  - kernel 自旋无超时、CPU 早已返回、唯一计时器是 c10d watchdog（默认 10 min，从 enqueue 起算）
  - 六类：参数不一致 / 次数不一致 / send-recv 不配对 / 多 comm 交叉 / rank 崩或卡在别处 / 网络硬件；前四类各 rank 最后一次操作不一致，后两类一致
- **工具**
  - py-spy dump 看 Python 栈 → gdb 看 C++ → cuda-gdb 看 kernel
  - Flight Recorder 记每次调用（seq、形状、dtype、栈、状态），超时的 rank 各写各的文件，掉队的 rank 可能没有；`fr_trace.py` 按 `collective_seq_id` 对齐给出 MatchState 与 culprit
  - 调试服务 `torch.distributed.debug` 不等超时就能取全部 rank 的栈与记录，要提前在脚本里打开
- **timeout**
  - 约束 enqueue → 结束 event 的墙钟时间；不约束 CPU；不是 NCCL 的机制
  - 超时后写 dump → 等 15 s → SIGABRT 退出，不抛 Python 异常
  - checkpoint/dataloader 卡住 → 其他 rank 在下一次集合通信上等满 timeout → 表现为 NCCL timeout
- **正确性**
  - 归约顺序随算法/channel 变，各 rank 间一致是语义保证；`TORCH_DIST_NAN_CHECK` 在发送方检查输入
  - 结果不一致 + 随时序变 = stream 竞争；`nccl-tests -c 1 -o all -d all` 做硬件层验收

### 2. 排障检查项

通信层出问题时按这个顺序看：

| # | 项 | 看什么 |
|---|---|---|
| 1 | 版本与库 | ldd 确认 libnccl.so<br/>日志 "NCCL version"<br/>各节点一致 |
| 2 | 进程与硬件 | 进程数对不对<br/>nvidia-smi（Xid、降频、掉卡）<br/>dmesg<br/>ibstat State/Rate |
| 3 | 容器 | `/dev/infiniband` 挂进来没有<br/>`ulimit -l` 是否 unlimited、有没有 `IPC_LOCK`<br/>`/dev/shm` 多大（Docker 默认 64 MB）<br/>宿主机加载了 `nvidia-peermem` 或可用 DMA-BUF |
| 4 | 路径 | INFO 日志：Using network IB？via P2P 还是 SHM？GDRDMA 有没有？网卡与 GPU 亲和对不对？ |
| 5 | 参数 | "set by environment" 列表：有没有三年前留下的 NCCL_ALGO=Ring |
| 6 | 曲线 | nccl-tests 单机 + 多机，与参考线、与 cost_model 比：平台低 → β 问题<br/>左端低 → α 问题<br/>中段 → 切换点 |
| 7 | 卡 | FR 文件缺谁 → 先查谁；不缺 → fr_trace.py → 一致（环境）还是不一致（代码）；py-spy 或调试服务补 Python 侧 |
| 8 | 错 | 固定算法 → 差异消失是归约顺序<br/>各 rank 不一致 → 竞争<br/>NAN_CHECK 找源头 |
| 9 | 记录 | 每次结论连同 topo -m、环境变量、版本一起归档 |

Table: 通信层排障检查项

### 3. 本篇涉及的源码与工具位置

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
| ^^ | `src/ras/` | RAS 子系统<br/>ncclras 客户端（`client.cc`）<br/>`collOpCounts` 比对（`client_support.cc`）<br/>`NCCL_RAS_ENABLE` |
| PyTorch 2.16.0 | `torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCLUtils.cpp` | `timeoutWatchdog`<br/>`checkWorkQueue` |
| ^^ | `torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.cpp` | `abortProcess`<br/>`ErrorHandlingMode` 的处置 |
| ^^ | `torch/csrc/distributed/c10d/nccl2/WorkNCCL.cpp` | `WorkNCCL::checkStatus`：超时判断 |
| ^^ | `torch/csrc/distributed/c10d/NCCLCommon.hpp` | `TORCH_NCCL_*` 变量名<br/>`kProcessGroupNCCLDefaultTimeout` |
| ^^ | `torch/csrc/distributed/c10d/hooks/` | `FlightRecorderHook`：何时记录、何时写文件<br/>`NanCheckHook` |
| ^^ | `torch/csrc/distributed/c10d/FlightRecorder.hpp/.cpp` | `Entry` 字段<br/>`DebugInfoWriter` 默认路径<br/>`TORCH_FR_*` 与别名 |
| ^^ | `torch/csrc/distributed/c10d/ProcessGroupWrapper.cpp` | `TORCH_DISTRIBUTED_DEBUG=DETAIL` 的跨 rank 核对 |
| ^^ | `torch/csrc/distributed/c10d/NanCheck.cu` | `checkForNan` |
| ^^ | `torch/distributed/debug/` | 调试服务的前端与各个路由 |
| ^^ | `torch/distributed/flight_recorder/fr_trace.py` · `components/` | 分析工具<br/>`MatchState`<br/>参数 |
| ^^ | `torch/distributed/distributed_c10d.py` · `constants.py` | `init_process_group(timeout=)`；`default_pg_nccl_timeout` |

Table: 本篇涉及的源码与工具位置

### 4. comm-probe 本篇增量：`sweep.sh` 与 `hang_lab/`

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

预测线与实测线的关系按第三章第 2 小节读：平台差是 β，左端差是 α，中段差是切换点；要对照台阶位置，给 `sweep.sh` 里的命令加上 `-U 1`，结果表每行右边就是这个大小选的算法、协议与 channel 数；CSV 只取前几列，不受影响。

`hang_lab/` 是三个 torchrun 脚本加一份诊断剧本。三个脚本共用一个骨架，每步的 tensor 大小随步数变化（让 Flight Recorder 的匹配无歧义），并把 timeout 设短：

```python title="hang_lab/common.py：共用骨架"
# comm-probe/hang_lab/common.py
import os, datetime, torch, torch.distributed as dist
from torch.distributed.debug import start_debug_server

def setup(timeout_s=60):
    # 在碰 CUDA 之前起调试服务：rank 0 的前端是 fork 出来的子进程
    start_debug_server(port=25999, start_method="fork")
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=timeout_s))
    rank = dist.get_rank(); torch.cuda.set_device(rank % torch.cuda.device_count())
    return rank, dist.get_world_size()

def numel(step):            # 每步大小不同：(step+1) × 64K 元素
    return (step + 1) << 16
```

```python title="hang_lab/size_mismatch.py：类 A 的复现"
# comm-probe/hang_lab/size_mismatch.py — 类 A：rank 3 在第 5 步多传 1024 个元素
from common import setup, numel
import torch, torch.distributed as dist
rank, world = setup()
for step in range(8):
    n = numel(step) + (1024 if (step == 5 and rank == 3) else 0)
    t = torch.ones(n, device="cuda")
    dist.all_reduce(t)                 # 第 5 步：rank 3 的 count 与其他 rank 不一致 → 通常 hang
    torch.cuda.synchronize()
    if rank == 0: print(f"step {step} done", flush=True)
dist.destroy_process_group()
```

另两个脚本各只改一行：

- **`count_mismatch.py`**：第 5 步让 rank 2 跳过 all_reduce（`if not (step == 5 and rank == 2): dist.all_reduce(t)`），之后它的第 6 次调用与别人的第 5 次配对，形状不同。
- **`unpaired_sendrecv.py`**：每步 all_reduce 之后加一段流水线式的 send/recv（rank i 发给 i+1），并在第 5 步让 rank 1 不 recv。于是 rank 0 的 send 永远等不到配对，rank 0 先停；rank 1 没有可等的 recv，和其余 rank 一起走到第 6 步的 all_reduce，在那里被连锁拖住。

统一的启动与诊断剧本：

```bash title="hang_lab 的启动与诊断剧本"
# 准备：pip install jinja2 aiohttp（调试服务的依赖）
# 启动：Flight Recorder 的文件写到当前目录
export TORCH_FR_BUFFER_SIZE=2000 TORCH_FR_DUMP_ON_TIMEOUT=1 TORCH_FR_DUMP_TEMP_FILE=$PWD/fr/trace_
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL NCCL_DEBUG_FILE=$PWD/fr/nccl.%h.%p.log
mkdir -p fr; torchrun --nproc_per_node 8 hang_lab/size_mismatch.py &

# 观察到 "step 4 done" 之后不再有输出（约 5 秒后），开始诊断：
# 1. 进程都在吗？                                → 8 个都在，排除崩溃
pgrep -f hang_lab | wc -l
# 2. 全体 Python 栈                              → 都停在 all_reduce 那一行；栈相同 → 不是"卡在别处"
for p in $(pgrep -f hang_lab/size_mismatch); do echo "== $p"; py-spy dump --pid $p | head -20; done
# 3. NCCL 侧 opCount 对齐                        → 各 rank 最后一行 opCount 相同（同一次调用），count 列 rank 3 多 1024
for f in fr/nccl.*.log; do echo "$f: $(grep 'AllReduce: opCount' $f | tail -1 | grep -o 'opCount [0-9a-f]* .* count [0-9]*')"; done
# 4. 不等 60 s timeout，让调试服务通知每个 rank 写 FR 文件
curl -s 'http://localhost:25999/fr_dump_file?backend=nccl2' > /dev/null; sleep 3; ls fr/trace_*
# 5. 对齐
python -m torch.distributed.flight_recorder.fr_trace fr/ -p trace_
```

三种情形下 `fr_trace.py` 的预期输出与判读：

| 脚本 | `fr_trace.py` 的预期输出与判读 | 类别与修法 |
|---|---|---|
| `size_mismatch.py` | collective_seq_id=6（第 5 步，从 1 起算）：`SIZE_OR_SYNTAX_MISMATCH`，culprit rank 3<br/>该条 input_sizes 为 [394240] 而其他为 [393216]；等超时自动写的那份带调用栈，`--print_stack_trace` 指到 `dist.all_reduce` 那一行 | 类 A。修法：在 all_reduce 前 assert 形状（或在开发期开 `TORCH_DISTRIBUTED_DEBUG=DETAIL` 做跨 rank 形状校验） |
| `count_mismatch.py` | collective_seq_id=6：rank 2 的 input_sizes 是 [458752]（第 6 步的大小），其他是 [393216] → `SIZE_OR_SYNTAX_MISMATCH`，culprit rank 2；序号 6 上它"看起来"传了别的东西，实际是少调了一次<br/>py-spy 会看到 rank 2 停在 step 6 的 all_reduce、其他 rank 停在 step 5<br/>对照实验：把 `numel()` 改成常数，fr_trace 会一路 `FULLY_MATCHED` 直到最后一个序号才报有 rank 缺席——这是"每步大小相同时定位不到具体哪一步"的直观演示 | 类 B。修法：找出让 rank 2 跳过的分支；集合通信必须在所有 rank 上无条件执行 |
| `unpaired_sendrecv.py` | 集合通信条目到 seq 6（第 5 步）全部 `FULLY_MATCHED`；p2p 条目里 rank 0 有一条 send(dst=1) 无配对，rank 1 无对应 recv<br/>rank 1–7 停在 seq 7（第 6 步）的 all_reduce（等 rank 0），rank 0 停在 send<br/>py-spy 直接显示两组不同的栈（send vs all_reduce） | 类 C。修法：send/recv 成对写在同一段代码里（`batch_isend_irecv`），stage 边界的 micro-batch 数各 rank 一致 |

Table: 三种情形下 fr_trace.py 的预期输出与判读

每个脚本都在 60 秒 timeout 后自动写文件、再等 15 秒退出，剧本第 4 步是为了不等，也为了拿到没超时的 rank 的记录。这三个脚本练的是"各 rank 最后一次操作一致还是不一致"这个判据、以及 py-spy 与 Flight Recorder 各自能回答什么问题——这是第九章决策树 hang 分支的全部基础。

到这里，训练侧的通信从理论到测量到排障已经闭环。[《推理侧的通信：custom all-reduce 与 KV 传输》](/inference-communication-custom-all-reduce-and-kv-transfer.html)转向推理：decode 阶段每层一次几十 KB 的 TP all_reduce，纯延迟主导，NCCL 的固定开销成了主要成本；PD 分离的 KV 传输是点对点大块搬运，不需要归约也不需要 NCCL。两个场景都要用本篇的方法测、用《集合通信原语与代价模型》的模型算，但答案会不一样。

> **8 卡 TP 的 decode，每层一次 128 KB 的 all_reduce，NCCL 要 30 微秒，custom all-reduce 要 10 微秒。这 20 微秒省在哪里？为什么这个方法不能用在训练的梯度同步上？**

## 十一、自测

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

5. 一个 rank 在写 checkpoint 时卡了 15 分钟，最终日志报的是什么错？为什么？

   <details markdown="1"><summary>答案</summary>

   其他 rank 报 NCCL timeout（默认 10 分钟）——它们在下一次集合通信上等这个 rank，watchdog 到期后各自写 Flight Recorder 文件，等 15 秒，以 SIGABRT 退出；卡住的 rank 没有未完成的通信，不会超时，可能既没有 NCCL 日志也没有 dump 文件，随后被启动器一起结束。timeout 约束的是 enqueue 到 end event 的墙钟，不区分原因，所以 NCCL timeout 常是别处 hang 的表现。

   </details>

[^q0]: **为什么等到 timeout 才暴露**：NCCL kernel 在 GPU 上自旋等对端数据、没有任何超时；CPU 早在 enqueue 时就返回了；唯一的计时器是 c10d 的 watchdog（默认 10 分钟、从 enqueue 起算）——所以现象是在等的 rank 都停在 all_reduce 并在 10 分钟后先后报 NCCL timeout，哪怕根因与 NCCL 无关（[第七章](#七timeout-的语义)）。**是谁的问题**：hang 分六类——参数不一致、集合通信次数不一致、send / recv 不配对、多个 communicator 交叉使用、某 rank 崩了或卡在别处（checkpoint、dataloader、`.item()`）、网络硬件。前四类的特征是各 rank 最后一次操作不一致，后两类一致（[第六章](#六hang-的分类与定位工具)）。**是哪一次**：Flight Recorder（`TORCH_FR_BUFFER_SIZE`）记录每次集合通信的 seq、形状、dtype、调用栈与状态，超时的 rank 各写一个文件：缺哪个 rank 的文件先查哪个；都在就用 `fr_trace.py` 按 `collective_seq_id` 对齐，直接指出哪个 rank 在第几次操作上与别人不一致。没有 FR 时：`py-spy dump` 看每个 rank 的 Python 栈 → gdb 看 C++ → cuda-gdb 看 kernel；`NCCL_DEBUG=INFO` 加 `SUBSYS=COLL` 数各 rank 的 opCount（[第四章](#四日志nccl_debug-的三层)、[第六章](#六hang-的分类与定位工具)、[第九章](#九决策树)）。第 3000 步而不是第 1 步，最常见是数据相关的不一致（某 rank 的 batch 触发了不同分支或空 tensor）或硬件间歇故障。
