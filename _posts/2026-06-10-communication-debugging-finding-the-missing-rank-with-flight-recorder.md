---
layout: post
series: communication-and-interconnect
title: "通信与互联（08）：通信调优与排障（下）——卡住与出错：用 Flight Recorder 找出没到的 rank"
subtitle: "Tuning and Debugging Communication, Part 2: Finding the Missing Rank with Flight Recorder"
date: 2026-06-10 12:00:00
tags: [NCCL, RDMA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 PyTorch v2.16.0、NCCL 2.32.3 发布于本文日期之后。

[上篇](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html)讲的是「慢」：程序还在跑，可以反复测，画出曲线来比。本篇讲另外两种现象：程序不动了，或者算出来的数不对。这时没有曲线可测，只能看每个 rank 留下了什么。

集合通信卡住时，和普通的网络调用不一样。它没有「对端拒绝」「连接断开」这样的即时错误：一个 rank 少调用一次 all_reduce，或者传了不同大小的 tensor，其他 rank 只会在 GPU 上安静地等，直到超时。那时每个 rank 的日志都停在同一行，看上去人人有责任，其实往往只有一个 rank 没到。

本篇回答：

> **一个 64 卡训练任务在第 3000 步卡住，所有 rank 的日志都停在 all_reduce。为什么会等到 timeout 才暴露？[^q0] 是谁的问题？[^q1] 是哪一次 all_reduce？[^q2] 如果没有卡住，而是各 rank 的结果对不上，又该怎么查？[^q3]**

源码以 PyTorch 2.16.0、NCCL 2.32.3、nccl-tests 2.22.0 为准。`TORCH_NCCL_*` 与 `TORCH_FR_*` 环境变量的名字和默认值随版本变过，正文给的是 2.16.0 源码里的值。

## 一、总览：从上篇接过来

### 1. 同一条路径，从另一头查

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：通信调优与排障总图（下篇视角）：蓝色的「卡住」和「结果不对」是本篇的内容，灰色的「慢」上篇已经讲完）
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
  class H,X on;
  class S off;
```

上篇从链路往上查：硬件能给多少，NCCL 拿到多少，框架用掉多少。本篇从框架往下查：

1. **先问调用是否一致**：每个 rank 是不是都发起了同一次通信，形状是不是一样。不一致就是代码问题，查到这里为止。
2. **再问人是不是都在**：有没有 rank 退出了，或者卡在通信之外的地方。
3. **最后才查网络和硬件**：大家都发起了、都没完成，才轮到它们。

一次 all_reduce 穿过的六层、每层用什么观测，见上篇的[「一次 all_reduce 穿过的六层」](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html#3-一次-all_reduce-穿过的六层)。

### 2. 本篇的主线

先看一个例子，弄清为什么会一直等；再趁进程还在看现场，进程没了就看它们留下的文件；最后讲不卡、但结果不对。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先弄清为什么会一直等，再用现场和 Flight Recorder 找出没到的 rank，然后查结果不对，最后收成判别树
flowchart TB
    subgraph G1["卡住：为什么（第二、三章）"]
        direction TB
        B["<b>一个例子（第二章）</b><br/>• rank 5 存 checkpoint 卡了 15 分钟<br/>• 报错的是另外 63 个 rank<br/>• 真正有问题的那个最安静"]
        K["<b>为什么会一直等，有哪几类（第三章）</b><br/>• kernel 自旋，没有超时<br/>• 六类：4 个 rank 各停在哪<br/>• 一致是环境问题，不一致是代码问题"]
        B -->|"从一个例子推到所有情况"| K
    end
    subgraph G2["找出没到的 rank（第四到六章）"]
        direction TB
        S["<b>趁进程还在，看现场（第四章）</b><br/>• py-spy、gdb、cuda-gdb 看三层栈<br/>• ncclras 比各 rank 的调用次数<br/>• 调试服务一次取到所有 rank"]
        R["<b>Flight Recorder（第五章）</b><br/>• 环形缓冲里一条记录有什么<br/>• 超时的 rank 各写各的，掉队的可能没有文件<br/>• 定期落盘，掉队的 rank 也留下记录<br/>• fr_trace.py 按序号对齐"]
        T["<b>timeout 管什么（第六章）</b><br/>• 从入队算起，不是从开始执行算起<br/>• 调大它没有用<br/>• 回答核心问题"]
        S -->|"进程没了，看留下的文件"| R
        R -->|"为什么要等 10 分钟"| T
    end
    X["<b>结果不对（第七章）</b><br/>• 归约顺序不同：正常<br/>• NaN 从哪个 rank 来<br/>• 两条 stream 抢同一块显存"]
    Z["<b>判别树与一小时流程（第八章）</b><br/>• 「卡住」「结果不对」两棵树<br/>• 收集、分类、定位、验证"]
    K -->|"知道有哪几类，再去找是谁"| S
    T -->|"不卡，但数值不对"| X
    X --> Z
    classDef a fill:#ffebee,stroke:#c62828;
    classDef b fill:#e3f2fd,stroke:#1565c0;
    classDef c fill:#fff8e1,stroke:#f9a825;
    classDef e fill:#e8f5e9,stroke:#2e7d32;
    class B,K a;
    class S,R,T b;
    class X c;
    class Z e;
```

**说明**：

- **一个例子**：根因在存储，报出来的却是 NCCL timeout（[第二章](#二一个例子rank-5-存-checkpoint报错的却是另外-63-个-rank)）。
- **为什么会一直等，有哪几类**：先按「各 rank 最后一次操作是否一致」分成两大类，再细分成六类（[第三章](#三为什么会一直等有哪几类)）。
- **趁进程还在，看现场**：超时之前的几分钟是唯一能看到掉队者的时间（[第四章](#四趁进程还在看现场)）。
- **Flight Recorder**：每个 rank 最近 2000 次通信的账本，对齐之后就能指出是谁、是哪一次（[第五章](#五flight-recorder按序号对齐各-rank-的记录)）。
- **timeout 管什么**：时钟从哪里算起，哪些情况它看不见（[第六章](#六timeout-管什么)）。
- **结果不对**：先排除正常误差，再查 NaN、数据竞争和硬件（[第七章](#七结果不对)）。
- **判别树与一小时流程**：把前面的检查项排成两棵树（[第八章](#八判别树与一小时流程)）。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一个例子 | rank 5 存 checkpoint 卡 15 分钟，为什么报出来的是 NCCL timeout |
| 三 | 为什么会一直等，有哪几类 | 没有超时的 kernel<br/>六类 hang 的机制与特征 |
| 四 | 趁进程还在，看现场 | py-spy / gdb / cuda-gdb<br/>`ncclras`<br/>调试服务<br/>每样工具什么时候能用 |
| 五 | Flight Recorder | 记录什么、怎么开<br/>超时自动 dump<br/>`fr_trace.py` 怎么对齐<br/>定期落盘<br/>按类别选工具 |
| 六 | timeout 管什么 | 从哪里算起<br/>它管不到的地方<br/>回答核心问题 |
| 七 | 结果不对 | 归约顺序、算法差异、NaN、数据竞争、正确性验收 |
| 八 | 判别树与一小时流程 | 「卡住」「结果不对」两棵树，一小时排障流程 |
| 九 | 本文小结 | 要点、检查项、排障对象、源码位置、comm-probe 的 `hang_lab/`、两篇合起来的结论 |
| 十 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、一个例子：rank 5 存 checkpoint，报错的却是另外 63 个 rank

### 1. 发生了什么

64 张卡训练，rank 5 在第 3000 步之后保存 checkpoint。共享存储抖动，`torch.save` 卡了 15 分钟。其他 63 个 rank 已经进入第 3001 步，发起了 all_reduce，在等 rank 5。看第 5 分钟时每个 rank 的状态：

![63 个 rank 的队列里都有一项，唯独 rank 5 是空的](/img/in-post/communication-debugging-rank-queues.svg)

**说明**：

- 每个进程里有一条 **watchdog** 线程，它只看本进程的队列：发起了、还没完成的通信。一项在队列里待满 10 分钟，就判定超时。
- 63 个 rank 的队列里都有第 3001 步的 all_reduce，时钟在走。
- rank 5 还没发起这次 all_reduce，队列是空的，它的 watchdog 认为一切正常。

再过 5 分钟，63 个 rank 先后判定超时，各写一份记录，等 15 s 后退出：

![rank 5 卡在 torch.save 15 分钟：为什么报出来的是 NCCL timeout](/img/in-post/nccl-tests-tuning-and-debugging-hangs-ckpt-timeline.svg)

| 时刻 | 超时的 63 个 rank | rank 5 |
|---|---|---|
| t = 0 | 下发 step 3001 的 all_reduce，`workStartTime` 起算 | 卡在 `torch.save` |
| 0～10 min | watchdog 每 1 s 查一次队头，没完成也没超时 | 队列为空，watchdog 每轮都正常 |
| t = 10 min | 判定超时 → 写 `trace_<rank>` | 仍卡在 `torch.save`，不知道别人超时 |
| 再过 15 s | `::abort()`，进程以 SIGABRT 退出 | 被同节点的 torchrun 结束 |

Table: 一次 checkpoint 卡顿从发生到作业退出的时间线

**说明**：

- rank 5 等不到第 15 分钟。同节点的 torchrun 发现有 worker 失败，会把剩下的一起结束。它的日志里可能一行 NCCL 相关的内容都没有。
- 63 份记录完全一致，唯独缺 rank 5。缺的那一份，就是线索。

### 2. 这个例子说明什么

**根本原因是存储，现象是通信。** 这是 NCCL timeout 最常见的误导：它只说明「有 rank 在这次集合通信上等了 10 分钟」，不说明为什么等。等的对象可能根本不在通信代码里，数据加载、写日志、抢锁都会造成同样的现象。

所以排查卡住，要找的不是报错的 rank，而是**没到的那个 rank**。接下来先弄清为什么会一直等，再看怎样找到它。

> [!NOTE] torchrun 下的错误处理模式
> 代码默认是 `TORCH_NCCL_ASYNC_ERROR_HANDLING=3`（SkipCleanUp）：不 abort communicator，直接终止进程。torchrun 会替没设这个变量的 worker 填 `1`（TearDown）：先 `ncclCommAbort` 再终止。两种模式都以 SIGABRT 结束，区别见[《PyTorch 的通信栈》的「错误处理与超时：watchdog 与 abort hook」一节](/pytorch-communication-stack-processgroupnccl-and-streams.html#八错误处理与超时watchdog-与-abort-hook)。

## 三、为什么会一直等，有哪几类

### 1. 为什么 hang 是集合通信的默认失败模式

[《NCCL 架构（下）》的「kernel：GPU 怎样执行一步 ring」一章](/nccl-architecture-execution-how-one-all-reduce-runs.html#五kernelgpu-怎样执行一步-ring)讲过 NCCL kernel 的工作方式：每个 channel 的 block 在 device 内存的 flag 上自旋，等对端把数据和 flag 写过来；数据到了就处理、再向下一跳写。**没有任何一处有超时**——kernel 不知道"对端应该在多久内到"，也没有心跳。[《PyTorch 的通信栈》的「stream 语义」一章](/pytorch-communication-stack-processgroupnccl-and-streams.html#四stream-语义一次-all_reduce-里谁等谁)讲过 CPU 侧：`ncclAllReduce` 在 enqueue 之后立即返回，Python 线程继续往下走，直到下一个需要 GPU 结果的同步点（`.item()`、`torch.cuda.synchronize()`、下一步的 `loss.backward()` 隐含的依赖）才阻塞在 `cudaStreamSynchronize` 或 event 等待上。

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

A～D 是代码问题，出现在特定步数、可复现，且各 rank 的"最后一次操作"**不一致**；E、F 是环境问题，随机出现，各 rank 的"最后一次操作"**一致**（除了崩掉的那个没有）。这个区分是[第八章](#八判别树与一小时流程)判别树的第一层。

## 四、趁进程还在，看现场

超时之前的 10 分钟，所有进程都还活着，包括掉队的那个。超时一到，进程陆续退出，能看的就只剩文件。每样工具能用的时段不同：

![从卡住到进程退出：每样工具什么时候能用](/img/in-post/communication-debugging-tool-window.svg)

**说明**：

- 只有 Flight Recorder 的自动 dump 要等到超时，而且只有超时的 rank 会写。
- 想看到掉队的 rank，要么在 10 分钟内手动取，要么提前打开定期落盘。

### 1. 看栈：py-spy、gdb、cuda-gdb

先看栈。三个工具看三层：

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
> 一个 Java 进程卡住时 `jstack` 打出全部线程栈，JVM 还能直接给出 "Found one Java-level deadlock" 并指出谁持有谁在等的锁——因为锁和持有者都在同一个 JVM 里，等待图是现成的。`py-spy dump` 对单个 rank 做的是同一件事，但到此为止：集合通信的等待图跨 64 个进程，而且有一半在 GPU 上——kernel 只在 flag 上自旋，没有任何一方记下"我在等谁"。没有组件能替你算出这张图，只能把 64 份记录按序号对齐自己拼出来，这正是[下一章](#五flight-recorder按序号对齐各-rank-的记录) Flight Recorder 与 `fr_trace.py` 的工作：手工重建那张 jstack 免费给出的等待图。

### 2. 比调用次数：`ncclras`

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

`src/ras/client_support.cc` 为每个 communicator 汇总各 rank 的 `collOpCounts`（按原语类型计数的集合通信次数）并比较，不一致时标记 `MISMATCH`，有 rank 没响应时标记 `INCOMPLETE`，并把与多数不同的少数 rank 作为 outlier 列出。这与[下一章](#五flight-recorder按序号对齐各-rank-的记录)的 Flight Recorder 在原理上相同——**比较各 rank 的操作计数找掉队者**——但它不依赖 PyTorch，对 nccl-tests、vLLM 的 PyNccl、自写的 NCCL 程序都有效，而且随时能查，不用等 timeout。它给不出 Python 栈和 tensor 形状，所以在 PyTorch 训练里两者是互补的。

![NCCL RAS：比较各 rank 的集合通信计数，找出掉队者](/img/in-post/nccl-tests-tuning-and-debugging-hangs-ras-mismatch.svg)

### 3. 一次取到所有 rank：调试服务

py-spy 要逐个进程去取。PyTorch 的 `torch.distributed.debug` 提供一个调试服务，在一个地方就能拿到全部 rank 的栈和通信记录，包括掉队的那个。训练脚本开头加两行：

```python title="训练脚本里打开调试服务"
from torch.distributed.debug import start_debug_server
start_debug_server(port=25999)    # 每个 rank 都要调；依赖 Jinja2 与 aiohttp
```

每个 rank 起一个小 HTTP 服务，由 C++ 线程响应，Python 主线程停在通信调用上也能回答（取 Python 栈要拿 GIL，主线程抱着 GIL 卡死时只有 `fr_*` 能用）；rank 0 另起一个前端，把请求转发给所有 rank 再汇总。hang 住之后访问 rank 0：

```bash title="hang 住时从 rank 0 的调试服务取现场"
curl -s 'http://<rank0>:25999/stacks'                       > stacks.html   # 全部 rank 的 Python 栈
curl -s 'http://<rank0>:25999/fr_trace?backend=nccl2'       > fr.html       # 对齐好的 Flight Recorder 表，见下一章
curl -s 'http://<rank0>:25999/fr_dump_file?backend=nccl2'                   # 让每个 rank 写 <前缀><rank> 文件
```

`backend=nccl2` 不能省：每个后端一份缓冲，不带参数读到的是 gloo 的。`fr_dump_file` 写出的文件不带 Python 栈，要栈就看 `/stacks`。这是实验功能，没有鉴权，只能用在可信网络里。

自己写工具时可以直接调 `torch._C._distributed_c10d._dump_fr_trace(backend="nccl2")`，它返回本 rank 的 pickle 字节串。

## 五、Flight Recorder：按序号对齐各 rank 的记录

### 1. 记录什么、怎么开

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

### 2. 超时自动 dump：各写各的文件

流程全部发生在超时的那个 rank 自己的进程里（`ProcessGroupNCCLUtils.cpp` 的 `timeoutWatchdog` 与 `ProcessGroupNCCL.cpp` 的 `abortProcess`）：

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

### 3. `fr_trace.py` 怎么对齐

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

输出里第一处非 `FULLY_MATCHED` 的序号和 `culprit` rank 就是答案。把各 rank 的账本按序号排成格子，一行一个 rank，一格一条记录，三大类 hang 一眼就能认出来：

![把各 rank 的记录按序号对齐：三种一眼能认的样子](/img/in-post/communication-debugging-fr-align-grid.svg)

**说明**：

- **形状不同**：`fr_trace.py` 报 `SIZE_OR_SYNTAX_MISMATCH`，culprit 是 rank 3。类 B 的样子相同：跳过一次的 rank，在这个序号上顶着「下一步」的形状 4M。
- **少了一条**：rank 5 这一行要靠调试服务主动取才有。只靠超时自动 dump 时，rank 5 多半没有文件，看到的是「其余 rank 完全一致，唯独缺 rank 5」；崩溃的 rank 也是这个样子。两种情况都给 `fr_trace.py` 加 `--allow-incomplete-ranks`，再去看 rank 5 的进程：还在就是卡住，不在就是崩溃。
- **完全一致**：没有 culprit，一个文件也不缺，都停在序号 6、都没完成。去看 NCCL WARN 和 dmesg。

类 B 有一种歧义：如果每一步的 all_reduce 大小完全相同，跳过一次的 rank 在后续每个序号上的形状都与别人一致，匹配会一路 `FULLY_MATCHED`，直到最后一个序号上别人有条目、它没有——这时报的是缺失条目（`Not all ranks joining collective`），指向同一个 rank，只是不能告诉你它是在哪一步跳过的。真实训练里 DDP bucket、FSDP 各层参数的形状各不相同，所以这个歧义很少出现；[第九章](#5-comm-probe-本篇增量hang_lab)的 `hang_lab/` 的脚本故意让每步大小不同，就是为了让匹配结果无歧义。

{% include anim.html name="nccl-tests-tuning-and-debugging-hangs-fr-skip-steps" title="rank 2 少调一次 all_reduce：Flight Recorder 账本、hang、dump 与 fr_trace 配对的逐步演示（缩小为 4 个 rank）" %}

### 4. 定期落盘：让掉队的 rank 也留下记录

自动 dump 有一个缺口：掉队的 rank 没有超时，可能不留文件，而它恰恰是要找的那个。人不一定能在 10 分钟内赶到，所以生产训练可以让调试服务定期存一份：

```python title="训练脚本里打开定期落盘"
from torch.distributed.debug import start_debug_server
start_debug_server(port=25999, dump_dir=f"/shared/fr_dumps/{job_id}/periodic", dump_interval=60.0)
```

给了 `dump_dir`，rank 0 的前端每隔 `dump_interval` 秒向所有 rank 取一轮，写成 `<名字>_<时间>.txt`：

| 默认写的内容 | 是什么 | 排查卡住时看什么 |
|---|---|---|
| `stacks` | 全部 rank 的 Python 栈 | 谁停在通信之外 |
| `fr_trace` | 对齐好的 Flight Recorder 表 | 谁比别人少一条 |
| `c10d_health_check` | 各 rank 的 c10d 后端是否健康 | 谁判定了超时 |
| `torchcomms_health_check` | torchcomms 后端是否健康 | 没用 torchcomms 时不用看 |

Table: 定期落盘默认写的四种内容

**说明**：

- **第 5 分钟就已经有答案。** 卡住之后的每一轮里，rank 5 的栈都停在 `torch.save`。作业在第 10 分钟被清理，这些文件还在共享存储上。
- **健康检查还会触发一次全体 dump。** 发现有 rank 不健康，前端就让所有 rank 各写一份 Flight Recorder 文件，掉队的也在内。但从判定超时到退出只有约 15 s，60 s 一轮可能赶不上，所以主要靠上面的定期文件；想提高赶上的机会，把 `dump_interval` 调到 15 s 以内。
- **代价**：每一轮都要取全部 rank 的栈，间隔越短，开销和文件越多，要自己清理旧文件。
- 以上是从 2.16.0 的源码读出来的，没有实测。它和调试服务一样是实验功能，没有鉴权。

### 5. 按 hang 的类别选工具

每样工具能看到的东西不同，能覆盖的类别也不同：

| 工具 | 什么时候能用 | 看到什么 | 最适合的类别 |
|---|---|---|---|
| Flight Recorder 自动 dump | 超时之后 | 每个超时 rank 最近 2000 次调用的形状、栈、状态 | A、B、C |
| 调试服务 | 随时，要提前在脚本里打开；配了定期落盘，作业退出后也能看 | 全部 rank 的栈与 Flight Recorder，含没超时的 rank | E-卡住、D |
| `py-spy dump` | 进程还在时 | 一个 rank 停在哪一行 | E-卡住 |
| `ncclras` | 进程还在时，不用提前准备 | 每个 communicator 各 rank 的调用计数 | B，以及不经过 PyTorch 的程序 |
| `TORCH_DISTRIBUTED_DEBUG=DETAIL` | 开发期、小规模复现 | 每次集合通信前核对各 rank 的操作类型、序号、形状、dtype，不一致当场报错 | A、B |
| stderr、dmesg、NCCL WARN | 随时 | 谁先死、死因 | E-崩溃、F |

Table: 排查 hang 的工具各在什么时候能用、看到什么

`DETAIL` 由 `ProcessGroupWrapper` 实现：真正的集合通信下发之前，先用 Gloo 把各 rank 的操作指纹收齐比一遍。它把「10 分钟后超时」变成「当场报出哪个 rank 不一致」，代价是每次通信都多一次跨 rank 同步，不能用在生产训练里。

类 E 的两个子类最容易混：

- **崩了**：进程不在，没有 dump 文件。答案在它的 stderr 与 dmesg 里。
- **活着但卡在别处**：进程还在，自动 dump 里多半缺它的文件；用调试服务取到的记录比别人**少一条**，且最后一条是 `completed`。

后一种就是「卡在通信之外」的特征，[第二章](#二一个例子rank-5-存-checkpoint报错的却是另外-63-个-rank)的 rank 5 正是这样。

## 六、timeout 管什么

### 1. 从入队算起，到完成为止

`torch/distributed/distributed_c10d.py` 的 `init_process_group(timeout=None)`：NCCL 后端默认 `default_pg_nccl_timeout` = 10 分钟（`NCCLCommon.hpp` 的 `kProcessGroupNCCLDefaultTimeout` = 10 × 60 × 1000 ms；其他后端 `kProcessGroupDefaultTimeout` = 30 分钟）。这个值拷给每个 `WorkNCCL`，也可以在 `new_group(timeout=)` 里按 PG 覆盖。

它约束的是：**从 `WorkNCCL` 对象创建（即 CPU 线程调用 `dist.all_reduce` 的那一刻，`workStartTime = steady_clock::now()`）到 watchdog 观察到它的结束 event 完成之间的墙钟时间**。下图以 `async_op=True` 为例，把 CPU 线程、计算 stream、NCCL 内部 stream 与 watchdog 的时间线并排，标出这个区间：

![timeout 覆盖的区间：t0 时 CPU 调用 dist.all_reduce、workStartTime 起算；NCCL stream 先等计算 stream 上 30 s 的 GEMM，再跑自旋等对端的 NCCL kernel；watchdog 每 1 s 检查一次；timeout 从 t0 计到 end event 完成（时间轴示意，不按比例）](/img/in-post/nccl-tests-tuning-and-debugging-hangs-timeout-window.svg)

**说明**：

- 时钟从 CPU enqueue 开始，不是从 kernel 开始执行。如果 NCCL kernel 前面排着一个 30 秒的 GEMM（默认的 `async_op=False` 是直接排在当前 stream 上，`async_op=True` 是内部 stream 等当前 stream，见[《PyTorch 的通信栈》的「stream 语义」一章](/pytorch-communication-stack-processgroupnccl-and-streams.html#四stream-语义一次-all_reduce-里谁等谁)），这 30 秒也算在里面；
- 它不约束 CPU 侧的任何等待。`work.wait()` 默认是 stream 级等待不阻塞 CPU（《PyTorch 的通信栈》），Python 线程卡在别处与这个 timeout 无关——除非 `TORCH_NCCL_BLOCKING_WAIT=1`，那时 `wait()` 会在 CPU 上轮询完成状态，并在同一个 timeout 后抛 `DistBackendError`，这个模式下不起 watchdog 线程；
- 它不是 NCCL 的机制。`libnccl.so` 里没有任何 timeout（IB 层的 `NCCL_IB_TIMEOUT` 是 QP 重传超时，只对物理丢包起作用），全部超时逻辑在 c10d 的 watchdog 线程里。用 PyNccl（vLLM）或裸 NCCL 的程序没有这层保护，hang 就是永远 hang——这是 RAS 存在的一个理由。

### 2. 调大它没有用

timeout 是检测器，不是原因。把它调到 2 小时，只会让 64 张卡多空转 2 小时。合理的做法反而是**适当调小**：训练稳定后一步不超过 30 秒，timeout 设 5 分钟，问题更早暴露，同时靠 Flight Recorder 保证暴露时有足够的信息。

调小有一个下限：正常的最长停顿。如果保存 checkpoint 或做评测本来就要停 8 分钟，timeout 设 5 分钟会误杀正常的作业。

### 3. watchdog 管不到的地方

有两种情况 watchdog 给不出任何信号：

- **掉队的 rank 自己**：没有未完成的 work 就没有超时，也没有日志。
- **watchdog 自己卡住**：它每轮要调 `cudaEventQuery` 和 `ncclCommGetAsyncError`，驱动或 NCCL 出问题时这两个调用可能不返回。没有另一条线程盯着它，这个进程既不报错也不退出。

所以生产环境要在作业层面再加一道与 c10d 无关的检查，最简单的是"连续 N 分钟 step 没有前进，就先取一遍全体的栈，再重启作业"。这个 N 应当小于 `timeout`，这样取现场时掉队的 rank 还活着。

### 4. 回答核心问题

> 一个 64 卡训练任务在第 3000 步 hang 住，所有 rank 的日志都停在 all_reduce。是谁的问题、是哪一次 all_reduce、为什么会等到 timeout 才暴露？

**1、为什么等到 timeout 才暴露。** 因为 NCCL 的 kernel 在 flag 上自旋而没有超时概念，NCCL 库本身不区分"对端慢"与"对端不来"，CPU 线程在 enqueue 后早已返回。系统里唯一的计时器在 c10d 的 watchdog 上：每个 work 从入队起算，默认 10 分钟。在这 10 分钟内没有任何组件有理由报错。"所有 rank 的日志都停在 all_reduce"只是因为 all_reduce 是每一步都要经过的同步点：不管谁掉队、因为什么掉队，其他人一定会停在下一次 all_reduce 上等他。

**2、是谁的问题。** 分三步走。

**第一步、数进程。** `ps` / Slurm 看 64 个进程是否都在，少了的那个就是答案（类 E-崩溃），去看它的 stderr 与 dmesg。

**第二步、看 Flight Recorder。** 超时的 rank 各自把记录写到 `TORCH_FR_DUMP_TEMP_FILE` 前缀 + rank 号，先数文件齐不齐，再跑 `fr_trace.py`，三种结果指向三个方向：

- 报出某个序号上的 `SIZE_OR_SYNTAX_MISMATCH` / `COLLECTIVE_TYPE_MISMATCH` 并给出 culprit：代码问题（类 A/B），culprit 就是掉队者——去看它那条 entry 的 Python 栈，通常是一个只在特定 rank 或特定数据上走的分支。
- 缺某个 rank 的文件，其余完全一致：它没有发起这次 all_reduce，卡在通信之外（类 E-卡住）。进程已经被清理时看它自己的日志停在哪；配了定期落盘就看最后一轮的文件；没配的话，下次复现时在超时之前对它 `py-spy dump`，或者用调试服务取它的记录，会看到比别人少一条、最后一条是 `completed`。
- 64 份记录一份不缺且**完全一致**，都停在同一序号且都未完成：不是任何 rank 的代码问题，是网络或硬件（类 F）——查每个节点的 `dmesg`（Xid、mlx5 错误）、`ibstat`（State/Rate）、NCCL WARN 日志（`Got completion … with status=…`），交换机侧看端口计数。

**第三步、没有 Flight Recorder 时退一步。** 如果它被关掉了（`TORCH_FR_BUFFER_SIZE=0`），用 `py-spy dump` 全体比栈，或者事后在复现时开 `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL` 比各 rank 最后一行的 `opCount`。

**3、是哪一次 all_reduce。** Flight Recorder 的 entry 有 `collective_seq_id`、`profiling_name`、`input_sizes`、`pg_name` 与调用时的 Python 栈。三样信息各回答一个问题：

- 序号告诉你这是本 PG 的第几次集合通信；
- 形状与 PG 名告诉你它是 DDP 的哪个 bucket、FSDP 的哪一层的 reduce_scatter、还是 TP 组的某次 all_reduce；
- Python 栈直接给出文件与行号。

watchdog 的日志本身不带序号和形状，只有时长与 rank，所以没有 Flight Recorder 就答不出"是哪一次"。退而求其次，`NCCL_DEBUG_SUBSYS=COLL` 的 `opCount` 是同一个东西的 NCCL 侧编号（每个 communicator 独立计数），配合 `count` 与 `datatype` 也能反推出是哪个 bucket。

"第 3000 步"这个信息可以这么用：如果 hang 稳定出现在同一步，几乎肯定是代码路径（第 3000 步做了 checkpoint / eval / 学习率调整 / 数据集切换）而不是网络；如果每次 hang 的步数不同，先查两类：跟数据有关的分支（某个 rank 的 batch 触发了不同分支，或得到空 tensor），以及间歇的硬件故障。

## 七、结果不对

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

## 八、判别树与一小时流程

### 1. 「卡住」的判别树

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

### 2. 「结果不对」的判别树

先分是不是 NaN，再看各 rank 的结果互相一致不一致：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 380}}}%%
%% 图：「结果不对」的判别树——NaN 先找源头 rank；结果一致是归约顺序，不一致再看加同步是否消失、nccl-tests 是否也报错
flowchart TB
    START["<b>结果不对</b><br/>• 与预期、与上一版本、或各 rank 之间对不上<br/>• NAN_CHECK 即 TORCH_DIST_NAN_CHECK=1<br/>• 比结果：算校验和再 all_gather<br/>• synchronize：通信前后各同步一次"]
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

### 3. 一小时排障流程

- **第 0–10 分钟**：收集：进程数、全体 py-spy dump、FR dump、NCCL WARN、dmesg、ibstat、nvidia-smi -q
- **第 10–20 分钟**：分类：按现象判断是 慢/卡/错，慢看[上篇的判别树](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html#八慢的判别树)，卡和错看上面两棵，是 代码/环境
- **第 20–40 分钟**：定位：fr_trace.py 对齐（卡）/ nccl-tests 基线与 INFO 日志八行（慢）/ 固定算法对照（错）
- **第 40–60 分钟**：验证：改一处、跑 nccl-tests 或 hang_lab 复现脚本确认；把结论与环境记录归档

超过一小时还没有定位到层，通常是因为跳过了第 0–10 分钟的收集直接开始猜。

![一小时排障：收集、分类、定位、验证四段](/img/in-post/nccl-tests-tuning-and-debugging-hangs-hour-plan.svg)

## 九、本文小结

### 1. 要点回顾

- **hang**
  - kernel 自旋无超时、CPU 早已返回、唯一计时器是 c10d watchdog（默认 10 min，从 enqueue 起算）
  - 六类：参数不一致 / 次数不一致 / send-recv 不配对 / 多 comm 交叉 / rank 崩或卡在别处 / 网络硬件；前四类各 rank 最后一次操作不一致，后两类一致
- **工具**
  - `ncclras` 比各 rank 的调用次数，不依赖 PyTorch
  - py-spy dump 看 Python 栈 → gdb 看 C++ → cuda-gdb 看 kernel
  - Flight Recorder 记每次调用（seq、形状、dtype、栈、状态），超时的 rank 各写各的文件，掉队的 rank 可能没有；`fr_trace.py` 按 `collective_seq_id` 对齐给出 MatchState 与 culprit
  - 调试服务 `torch.distributed.debug` 不等超时就能取全部 rank 的栈与记录，要提前在脚本里打开；给 `dump_dir` 就每 60 s 落盘一次，掉队的 rank 也有记录
- **timeout**
  - 约束 enqueue → 结束 event 的墙钟时间；不约束 CPU；不是 NCCL 的机制
  - 超时后写 dump → 等 15 s → SIGABRT 退出，不抛 Python 异常
  - checkpoint/dataloader 卡住 → 其他 rank 在下一次集合通信上等满 timeout → 表现为 NCCL timeout
- **正确性**
  - 归约顺序随算法/channel 变，各 rank 间一致是语义保证；`TORCH_DIST_NAN_CHECK` 在发送方检查输入
  - 结果不一致 + 随时序变 = stream 竞争；`nccl-tests -c 1 -o all -d all` 做硬件层验收

### 2. 检查项

| # | 项 | 看什么 |
|---|---|---|
| 1 | 进程与硬件 | 进程数对不对<br/>nvidia-smi（Xid、降频、掉卡）<br/>dmesg<br/>ibstat State/Rate |
| 2 | 卡 | FR 文件缺谁 → 先查谁；不缺 → fr_trace.py → 一致（环境）还是不一致（代码）；py-spy 或调试服务补 Python 侧 |
| 3 | 错 | 固定算法 → 差异消失是归约顺序<br/>各 rank 不一致 → 竞争<br/>NAN_CHECK 找源头 |
| 4 | 版本与库 | ldd 确认 libnccl.so<br/>日志 "NCCL version"<br/>各节点一致 |
| 5 | 参数 | "set by environment" 列表：有没有三年前留下的 NCCL_ALGO=Ring |
| 6 | 记录 | 每次结论连同 topo -m、环境变量、版本一起归档 |

Table: 「卡住」与「结果不对」的检查项

### 3. 排障时手里的几样东西

一条后台线程、一个环形缓冲、一个调试服务、一张监控网。它们谁创建、活多久、谁能看见各不相同，搞混了就会困惑「掉队的 rank 偏偏没有 dump」「只剩最近几千条记录」：

| 对象 | 谁创建 | 活在哪 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| Flight Recorder 环形缓冲 | 建组时挂上的 `FlightRecorderHook`，每个后端一份（NCCL 的叫 `nccl2`），容量取 `TORCH_FR_BUFFER_SIZE`（默认 2000） | 进程内存 | 写满后从头盖掉最旧的一条，所以只保留最近 2000 次调用 | 本进程；dump 之后落成 `TORCH_FR_DUMP_TEMP_FILE` 前缀加全局 rank 号的文件 |
| watchdog 线程 | `ProcessGroupNCCL` 建 communicator 时起，每个组一条（`TORCH_NCCL_BLOCKING_WAIT=1` 时不起） | 每个进程内 | process group 的生命周期 | 只看本进程的 work 队列：判超时、写本 rank 的 dump、终止本进程；不通知别的 rank |
| 调试服务 `torch.distributed.debug` | 训练脚本自己调 `start_debug_server()`；每个 rank 一个小 HTTP 服务，rank 0 另起一个前端（默认端口 25999） | 每个进程内 | 到调 `stop_debug_server()` 或进程退出 | 能访问 rank 0 那个端口的人；不用等超时就能取全部 rank 的栈与 Flight Recorder |
| RAS 监控网 | 每个进程的 RAS 线程（NCCL `src/ras/ras.cc`，`NCCL_RAS_ENABLE` 默认 1） | 进程之间一张独立于数据路径的 TCP 网 | 作业运行期间 | `ncclras` 连上任一进程（默认端口 28028）就能看到全作业 |

Table: 排障时手里的几样东西：谁创建、活在哪、活多久、谁能看见

### 4. 源码与工具位置

<details markdown="1"><summary>展开：本篇涉及的源码文件与工具</summary>

| 项目 | 路径 | 关键函数 / 内容 |
|---|---|---|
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
| NCCL 2.32.3 | `src/ras/` | RAS 子系统<br/>ncclras 客户端（`client.cc`）<br/>`collOpCounts` 比对（`client_support.cc`）<br/>`NCCL_RAS_ENABLE` |
| nccl-tests 2.22.0 | `verifiable/verifiable.cu` | `ncclVerifiablePrepareInput` / `ncclVerifiableVerify`（精确校验；avg 放宽 2 ulp） |

Table: 本篇涉及的源码与工具位置

</details>

### 5. comm-probe 本篇增量：`hang_lab/`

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

每个脚本都在 60 秒 timeout 后自动写文件、再等 15 秒退出，剧本第 4 步是为了不等，也为了拿到没超时的 rank 的记录。这三个脚本练的是"各 rank 最后一次操作一致还是不一致"这个判据、以及 py-spy 与 Flight Recorder 各自能回答什么问题——这是[第八章](#八判别树与一小时流程)判别树的基础。

### 6. 两篇合起来

| 现象 | 先做什么 | 判断的依据 | 结论落在哪一层 |
|---|---|---|---|
| 慢 | 测一条 nccl-tests 曲线 | 偏在左端、右端还是中段 | 链路、NCCL 的选择、框架 |
| 卡住 | 数进程，数 Flight Recorder 文件 | 各 rank 最后一次操作一致不一致 | 不一致是代码，一致是环境 |
| 结果不对 | 比各 rank 的结果 | 互相一致不一致，加同步后是否消失 | 归约顺序、stream 依赖、硬件 |

Table: 三种现象各自的第一步与判断依据

三种现象的共同做法是**对比**：「慢」拿实测和理论比，「卡住」和「结果不对」拿一个 rank 和其他 rank 比。只看一个数、一份日志，得不出结论。

到这里，训练侧的通信从理论、测量到排障都讲完了。[《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html)转向推理：decode 阶段每层两次小消息 all_reduce，NCCL 的固定开销成了主要成本；PD 分离的 KV 传输是点对点的大块搬运，不需要求和，也不需要 NCCL。两个场景都用同样的模型算，但答案不一样。

> **8 卡 TP 的 decode，每层两次 128 KB 的 all_reduce。按模型估算，NCCL 一次约 17 微秒，custom all-reduce 约 10 微秒。这 7 微秒省在哪里？为什么这个方法不能用在训练的梯度同步上？**

## 十、自测

1. 一个 rank 在写 checkpoint 时卡了 15 分钟，最终日志报的是什么错？为什么？

   <details markdown="1"><summary>答案</summary>

   其他 rank 报 NCCL timeout（默认 10 分钟）——它们在下一次集合通信上等这个 rank，watchdog 到期后各自写 Flight Recorder 文件，等 15 秒，以 SIGABRT 退出；卡住的 rank 没有未完成的通信，不会超时，可能既没有 NCCL 日志也没有 dump 文件，随后被启动器一起结束。timeout 约束的是 enqueue 到 end event 的墙钟，不区分原因，所以 NCCL timeout 常是别处 hang 的表现。

   </details>

2. 收到 63 份 Flight Recorder 文件，内容完全一致，缺 rank 5。能断定 rank 5 崩溃了吗？

   <details markdown="1"><summary>答案</summary>

   不能。缺文件有两种可能：进程崩溃了，或者还活着但卡在通信之外，队列是空的，没有超时，也就不写文件。看它的 stderr、dmesg 有没有退出记录；配了定期落盘的话，看最后一轮里它的栈停在哪。

   </details>

3. 64 份记录一份不缺，都停在同一个序号，形状一致、都没完成。下一步看代码还是看环境？

   <details markdown="1"><summary>答案</summary>

   看环境。所有 rank 都发起了同一次通信，调用没有问题，是数据没传到。查每台机器的 dmesg（Xid、mlx5）、ibstat 的 State 与 Rate、NCCL WARN、交换机端口计数。

   </details>

4. 训练日志里各 rank 的 loss 在最后几位上和上周不同，但各 rank 之间一致。要不要查？

   <details markdown="1"><summary>答案</summary>

   先固定 `NCCL_ALGO` 再跑一次。差异消失，就是归约顺序变了，属于正常误差，例如 NCCL 升级后换了算法。各 rank 之间一致，说明不是数据竞争。

   </details>

5. 为什么把 timeout 从 10 分钟调到 1 小时，通常不能解决 NCCL timeout？

   <details markdown="1"><summary>答案</summary>

   timeout 只负责发现「等太久了」，不是等待的原因。掉队的 rank 不来，等多久都没有用，只会让其余的卡空转更久。只有一种情况该调大：正常的停顿本来就超过了 timeout，例如保存 checkpoint 要 12 分钟。

   </details>

[^q0]: NCCL 的 kernel 在 GPU 上自旋等对端，没有任何超时；CPU 在入队之后就返回了。整条路径上唯一的计时器是 c10d 的 watchdog，默认 10 分钟，从入队算起。详见[第六章](#六timeout-管什么)。
[^q1]: 先数进程，少了谁就查谁；再看 Flight Recorder 的文件缺谁；都不缺就按序号对齐，形状不同的那个 rank 是掉队者；完全一致则不是任何 rank 的代码问题，查网络和硬件。详见[第三章](#三为什么会一直等有哪几类)、[第五章](#五flight-recorder按序号对齐各-rank-的记录)。
[^q2]: 看 Flight Recorder 里没完成的那一条：序号说明是这个组的第几次，形状和组名说明是哪个 bucket 或哪一层，Python 栈给出文件与行号。详见[第六章](#六timeout-管什么)。
[^q3]: 先看各 rank 的结果互相一致不一致。一致、只和上一版本差最后几位，是归约顺序，正常；不一致，加同步后消失的是 stream 依赖缺失，不消失的再查调用和硬件；出现 NaN 就开 `TORCH_DIST_NAN_CHECK` 找源头。详见[第七章](#七结果不对)。
