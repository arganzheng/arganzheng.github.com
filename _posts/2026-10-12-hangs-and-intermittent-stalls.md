---
layout: post
series: performance-diagnosis
title: "全栈性能诊断（04）：卡住与偶发抖动——留下证据，找到最先停下的那个"
subtitle: "Hangs and Intermittent Stalls: Keeping Evidence and Finding Who Stopped First"
tags: [性能诊断, 可观测, NCCL, AI, AI-Infra]
catalog: true
date: 2026-10-12
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.16.0 发布于本文日期之后。

一个 192 卡的训练任务在第 71 步中断，日志写着：任务 8 和任务 10 停止发送心跳，已经崩溃。可是任务 8 自己的日志里，第 71 步正常做完，随后还记下了自己被判定崩溃的消息。崩溃的进程写不出这样一行。

另一个任务没有中断，只是有一个 rank 每次集合通信都晚到 0.6 ms，时有时无。事后再挂 profiler，已经无法重现。

> **日志可能指错人，现场可能已经没了。要事先留下什么，才能找到最先停下的那个，或者抓到下一次抖动？[^q0]**

第一个案例不是真的卡住：任务一直在正常训练，是心跳机制误判它已经崩溃，把它停掉了。本篇用它讲怎样检验日志；真正的卡住怎样一步步处理，在第三、四章用另一个例子走完。

第一个案例出自 AMD 的 [ROCm 博客](https://rocm.blogs.amd.com/software-tools-optimization/maxtext-slurm-agentic-diagnosis/README.html)，第二个出自 [SysOM-AI 论文](https://arxiv.org/pdf/2603.29235)的案例 2。

## 一、总览

卡住和抖动放在一篇，是因为难处相同：去看的时候证据已经没了。所以先讲平时要存什么，再分两种情况。卡住是停下来不动，现场还在，但随时会被超时和重启清掉，要抢时间收集；抖动会自己恢复，要等下一次，并让它自动留下记录。两条路走完，都要回头看第二章：这次缺哪种记录，就把它加进平时的采集。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先准备证据，再分卡住和抖动两种情况
flowchart TB
    C2["<b>事先存好的证据（第二章）</b><br/>• 哪些东西进程一退出就没了<br/>• 采样间隔要比要找的现象短<br/>• 各台机器的时间要对得上"]
    subgraph JIT["抖动：等下一次（第五至七章）"]
        direction TB
        C5["<b>抖动的形状（第五章）</b><br/>• 周期、幅度、影响范围<br/>• 卡越多，越容易碰上"]
        C6["<b>常见来源（第六章）</b><br/>• 垃圾回收、CPU 被抢、中断<br/>• 降频、链路断续"]
        C7["<b>抓到下一次（第七章）</b><br/>• 某一步超时就自动保存现场<br/>• 每步都晚一点的，靠持续剖析累计<br/>• 和同一时刻正常的 rank 比"]
        C5 -->|"形状对得上哪几种来源"| C6
        C6 -->|"还剩两三种分不开"| C7
    end
    subgraph HANG["卡住：赶在重启之前（第三、四章）"]
        direction TB
        C3["<b>收集现场（第三章）</b><br/>• 全部 rank 的调用栈和通信记录<br/>• 在超时和重启之前收齐"]
        C4["<b>找最先停下的那个（第四章）</b><br/>• 报错的一方多半是在等别人<br/>• 用独立的记录检验日志里的结论"]
        C3 -->|"对齐到同一条时间线"| C4
    end
    C2 -->|"停住不动"| C3
    C2 -->|"时快时慢"| C5
    classDef e fill:#f5f5f5,stroke:#616161;
    classDef h fill:#ffebee,stroke:#c62828;
    classDef j fill:#fff3e0,stroke:#ef6c00;
    class C2 e;
    class C3,C4 h;
    class C5,C6,C7 j;
```

### 1. 本文的章节安排

| 章 | 主题 | 内容 | 用到的案例 |
|---|---|---|---|
| 二 | 事先存好的证据 | 调用栈、环形缓冲、内核日志、硬件指标各能保留多久<br/>30 秒采一次的指标看不到 0.6 ms 的延迟<br/>存多少、存哪里、谁来清理 | 192 卡任务：靠事后还能查到的功耗曲线翻案 |
| 三 | 收集现场 | 先收什么、后收什么<br/>哪些动作会破坏现场<br/>通信超时、任务心跳、平台重启，谁先触发 | Meta：超过 60% 的 NCCL 超时来自 CPU 侧 |
| 四 | 找最先停下的那个 | 怎样发现日志指错了人<br/>沿着「谁在等谁」走到头，附脚本<br/>全组都到了仍然不动时怎样再往下分 | 192 卡任务：19:21 中断，两台机器一直在约 900 W 下训练<br/>构造的例子：8 个 rank，从头走到原因<br/>FLARE：读通信 kernel 走到第几步 |
| 五 | 抖动的形状 | 固定周期、随机出现、越来越频繁<br/>一个 rank、一台机器、全体<br/>一个 rank 的小概率怎样变成整个任务的大概率 | Imbue：每 15 秒一次、约每 15 分钟一次、随运行时间加重 |
| 六 | 常见来源 | 垃圾回收：几十到几百毫秒<br/>容器 CPU 配额：周期 100 ms<br/>中断和同机任务、降频、链路断续数秒<br/>每种来源的确认办法 | SGLang：约每 1.5 s 停 100–300 ms<br/>vLLM #63306：每分钟约 13 次<br/>MegaScale：网卡断续 |
| 七 | 抓到下一次 | 按步时间触发，保存全部进程的调用栈<br/>常开的低开销采样<br/>慢的和正常的放在一起比 | 晚到 0.6 ms 的 rank：两天没有找到，有了记录后约 10 分钟 |
| 八、九 | 小结与自测 | 一份事先要打开的采集清单 | |

Table: 本文的章节安排

命令和环境变量对照过 PyTorch 2.16.0 的源码或各工具的文档。脚本验证到下面这一步，都还没有在真实的多机训练上运行过：

| 脚本 | 验证到哪一步 |
|---|---|
| 打开调试服务（第二章） | 参数对照过源码，语法检查 |
| 收到信号就写出调用栈（第二章） | 单个进程里试过，栈写进了文件 |
| `collect.sh`（第三章） | 用假的 `py-spy`、`nvidia-smi` 走通，每个文件都写出来了 |
| `first_stopped.py`（第四章） | 用构造的 8 份记录运行，输出就是文中贴的 |
| 从每步耗时里找间隔（第五章） | 用每 50 步慢一次的假数据，算出的间隔是 50 |
| 记录超过 5 ms 的垃圾回收（第六章） | 单个进程里试过 |
| `ringwatch.py`（第七章） | 在 Linux 上用 4 个 CPU 进程，让 rank 1 在第 70 步变慢，4 个 rank 都写出了第 70 步的记录；没有制造真的限流和软中断 |

Table: 本文的脚本各自验证到哪一步

### 2. 本篇接在哪里

- Flight Recorder 记录什么、怎样分析，见[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html#四停住找到缺席的那个-rank)；六类 hang 和决策树，见[《通信调优与排障（下）》](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html#三为什么会一直等有哪几类)。本篇第三、四章讲它们的输入怎样收齐，以及结论怎样用别的记录检验。
- 重启和恢复，见[《容错与弹性（上）》](/fault-tolerance-fast-recovery.html#四重启torchrun-重新拉起全部进程)。
- 抢占和大段 prompt 造成的 ITL 尖峰，见[《线上调优》](/tuning-from-symptoms-to-parameters.html#三从症状定位到限制)；本篇第六章只讲引擎以外的来源。

## 二、事先存好的证据

### 1. 哪些东西一重启就没了

一次卡住的完整证据分散在好几处，每一处能保留的时间不同：

![从卡住开始，每种证据还能取多久](/img/in-post/hangs-and-intermittent-stalls-evidence-lifetime.svg)

最能说明问题的三样（调用栈、GPU 上 kernel 的状态、内存里的通信记录）都跟着进程走。PyTorch 的 NCCL 通信默认 10 分钟超时，超时后再等 15 秒，进程就中止了。所以有两件事要在任务启动之前做好：让它们能被很快取走，以及把能提前写盘的写到进程外面去。

### 2. 训练任务启动前打开这些

#### 2.1 通信记录写到共享盘

PyTorch 的 Flight Recorder 会在每个进程的内存里记下最近的集合通信，超时的时候写成文件。它默认就是开的，要改的是写到哪里：默认写在容器里的 `~/.cache`，容器一重建就没了。

```bash title="把通信记录写到共享盘，并留够时间"
export TORCH_FR_BUFFER_SIZE=20000                                 # 默认 2000 条，每步通信多时只够几步
export TORCH_FR_DUMP_TEMP_FILE=/shared/diag/$JOB_ID/fr/rank_      # 后面会自动接上 rank 号；目录要先建好
export TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC=120000                 # 超时后等 120 s 再中止，默认 15 s
export TORCH_FR_WAIT_TIMEOUT_DUMP_MILSEC=60000                    # 写一份记录最多用 60 s
```

#### 2.2 没有超时的 rank 也要留下记录

这一点在 PyTorch 2.16.0 上尤其要注意。从源码看，`nccl` 后端的新实现在哪个 rank 上发现超时，就只在哪个 rank 上写文件；旧实现那种「一个 rank 超时、通知全部 rank 一起写」的机制，它没有。而最先停下的那个 rank 根本没有发起通信，自然不会超时，它的那份记录正好缺掉。

先看清自己用的是哪个版本：新实现从 2.15 起是默认，2.16 移除了旧实现。vLLM v0.35.0 固定的是 PyTorch 2.14.0，默认仍是旧实现，会通知全部 rank 一起写。

补上的办法是打开调试服务，让它定期检查，发现有 rank 不健康就让所有 rank 都写：

```python title="PyTorch 2.16.0：打开调试服务（实验性接口）"
from torch.distributed.debug import start_debug_server

start_debug_server(                     # 每个 rank 都要调用，放在 init_process_group 之后
    port=25999,                         # 网页在 rank 0 上
    dump_dir=f"/shared/diag/{job_id}/debug",
    dump_interval=10.0,                 # 默认 60 s；要小于上面那个等待时间，否则来不及
    enabled_dumps={"c10d_health_check", "stacks"},
)
```

它依赖 `jinja2` 和 `aiohttp`，PyTorch 默认不装，要提前放进镜像。它没有鉴权，只能放在可信的内网里。

#### 2.3 每个 rank 一份带时间的日志

只留 rank 0 的日志，就看不到别人停在哪里。

```bash title="每个 rank 的输出各写一个文件"
torchrun --log-dir /shared/diag/$JOB_ID/logs --redirects 3 --tee 3 … train.py
```

训练循环里，每一步的几个阶段各记一行：取完数据、前向结束、反向结束、优化器结束。一行几十字节，却能直接回答「停在哪个阶段」。

#### 2.4 能随时取到调用栈

先准备一个不用装工具的办法。在代码里注册一个信号，之后发信号就会打印所有线程的 Python 栈：

```python title="收到 SIGUSR1 就把所有线程的栈写进文件"
import faulthandler, signal
f = open(f"/shared/diag/{job_id}/stack/rank_{rank}.txt", "a")
faulthandler.register(signal.SIGUSR1, file=f, all_threads=True)
```

`py-spy` 更好用，还能看到 C++ 栈，但容器要有 `SYS_PTRACE` 权限。这个权限要写在 Pod 的配置里，出事以后再加就得重建容器，现场也就没了。

#### 2.5 内核日志存盘

GPU 报错（驱动给每种错误编了号，叫 Xid）、网卡断开、进程被系统杀掉，都只记在内核日志里：

```bash title="确认内核日志会写盘，重启后还能查"
grep -E '^#?Storage' /etc/systemd/journald.conf     # 应为 persistent
journalctl -k --since "2 hours ago" | grep -iE 'xid|mlx5|link is down|oom|killed process'
```

### 3. 采样间隔要对得上现象

指标系统几乎什么都有，问题是采得太稀。把常见现象的时长和采样间隔画在同一条轴上：

![现象持续多久，和多久采一次样](/img/in-post/hangs-and-intermittent-stalls-sampling-vs-duration.svg)

dcgm-exporter 4.10.0 默认 30 秒采一次，图里六种现象它只能看到最后一种。把间隔全部改到 1 秒，数据量涨 30 倍，也仍然看不到毫秒级的停顿。更划算的做法是分三层：

| 层 | 采什么 | 间隔 | 存多久 |
|---|---|---|---|
| 长期 | 温度、功率、频率、利用率 | 15–30 s | 几个月 |
| 加密 | 同一批指标，只在训练机器上 | 1 s | 3–7 天 |
| 计数器 | 限流次数、软中断、重传、降频累计时长 | 跟着上面两层采 | 同上 |

Table: 三层采集的间隔和保留时间

一秒一次要多大的盘？1,000 张卡、每张 20 个指标，一天是 17.3 亿个数据点。Prometheus 压缩后每个点大约 1 到 2 字节，也就是一天 2 到 3.5 GB，存一周不到 30 GB。

### 4. 各台机器的时间要对得上

要判断谁先停下，就要比较不同机器上的时间。时钟差 200 ms，两台机器相差 50 ms 的先后就没有意义。

```bash title="查时钟偏差"
chronyc tracking | grep -E 'System time|Last offset'
```

同一个机房里用 NTP 通常能做到毫秒以内。比它更细的先后，不要用时间戳判断，用通信序号：第 812 次一定在第 811 次之后，和时钟无关。

## 三、收集现场

### 1. 先确认是真的卡住

任务没有进展，可能是三种情况，处理完全不同：

| 情况 | 特征 | 怎么办 |
|---|---|---|
| 真的卡住 | 全部 rank 都不再有新的一步；GPU 利用率可能是 100%，但功率明显低于训练时 | 按本章收集现场 |
| 只是很慢 | 步数还在涨，只是间隔很长 | 去[《训练变慢》](/slow-training-from-step-time-to-root-cause.html) |
| 被误判 | 训练一直在前进，是监控或协调服务认为它死了 | 按第四章第 1 节核对 |

Table: 没有进展的三种情况

第一行里的「利用率 100% 但功率低」是一个很好用的信号。NCCL 的 kernel 等数据时在 GPU 上空转，有 kernel 在跑，所以利用率满；但没有做矩阵乘，所以功率上不去。

```bash title="一眼看全部卡：利用率满而功率低，多半在空转等通信"
nvidia-smi --query-gpu=index,utilization.gpu,power.draw,clocks.sm --format=csv
```

### 2. 先算还有多少时间

一个任务身上往往有好几个超时，各管各的。谁先触发，谁就决定你还有多少时间：

| 超时 | 默认或常见的值 | 触发以后 |
|---|---|---|
| PyTorch NCCL 通信 | 10 分钟；torchtitan 训练阶段默认 100 s | 等 15 s（可调），进程中止 |
| JAX 协调服务的心跳 | 本文的案例里是 900 s | 全部任务退出 |
| Kubernetes 存活探针 | 自己配置 | 容器被杀掉重建 |
| 平台的「无进展就重启」 | 自己配置，常见 15–60 分钟 | 整个任务重启 |

Table: 一个训练任务身上的几种超时

排好它们的次序：通信超时最先，平台重启最后，相邻两个之间的差要大于一次收集现场需要的时间。如果平台 5 分钟就重启，而通信超时是 10 分钟，那么每次都是平台先动手，通信记录一份也不会写出来。

发现卡住的第一件事，是把平台的自动重启先停掉。

### 3. 收集的次序

原则有两条：先收会消失的，后收不会消失的；先做不影响进程的，后做可能弄坏现场的。

1. **第一遍调用栈**，全部 rank，几秒。
2. **通信记录**，从内存里取，不结束进程。
3. **第二遍调用栈**，隔 10 秒以上。两遍一样，是真的停住；两遍不一样，那个 rank 还在动。
4. **每台机器的状态**：进程列表、内核日志、GPU 和网卡。
5. **GPU 上的 kernel**，只在前面几样分不出来时才做。

把前四步写成一个脚本，在每台机器上跑一遍：

```bash title="collect.sh：在每台机器上收集现场"
#!/bin/bash
OUT=/shared/diag/$1/$(hostname); mkdir -p $OUT; exec 2>$OUT/errors.txt
PIDS=$(pgrep -f "$2" | grep -vx $$)                    # 例如 train.py；去掉这个脚本自己
stacks() { for p in $PIDS; do timeout 20 py-spy dump --nonblocking --pid $p > $OUT/$1.$p.txt & done; wait; }

date +%s.%N > $OUT/time.txt; chronyc tracking >> $OUT/time.txt
stacks py1
ps -eLo pid,tid,stat,wchan:32,pcpu,lstart,comm > $OUT/threads.txt     # wchan：在内核里等什么
for p in $PIDS; do tr '\0' '\n' < /proc/$p/environ | grep -E '^(RANK|LOCAL_RANK)=' > $OUT/rank.$p.txt; done
journalctl -k --since "1 hour ago" > $OUT/kernel.txt
nvidia-smi -q > $OUT/gpu.txt
for d in /sys/class/infiniband/*/ports/*; do echo "$d $(cat $d/state)"; done > $OUT/ib.txt
sleep 10
stacks py2
for p in $PIDS; do timeout 60 py-spy dump --native --pid $p > $OUT/native.$p.txt; done   # 会短暂暂停进程，放最后
```

用之前先在正常的任务上演练一次，记下它用了多久，见[第八章的清单](#八本文小结)。

```bash title="同时在所有机器上跑（Slurm 或 Kubernetes）"
srun --jobid=$JOB_ID --overlap --ntasks-per-node=1 bash /shared/collect.sh $JOB_ID train.py
# Kubernetes：
kubectl get pods -l job-name=<任务名> -o name | xargs -P 32 -I{} kubectl exec {} -- bash /shared/collect.sh <任务名> train.py
```

通信记录从调试服务取。打开 `http://<rank 0 的主机>:25999/fr_trace?backend=nccl2` 能看到所有 rank 还没完成的通信（默认的 `nccl` 后端在这里叫 `nccl2`；`/fr_trace_nccl` 读的是旧实现的记录，2.16 里是空的）；要拿完整的文件，就让每个 rank 写一份：

```bash title="不结束进程，让一个 rank 立刻写通信记录"
curl -X POST "http://<主机>:<worker 端口>/handler/fr_dump_file?backend=nccl2"
```

worker 端口默认是随机的，可以在 `start_debug_server` 里用 `worker_port` 固定；一台机器上有多个 rank 时，按 `LOCAL_RANK` 各给一个。没有打开调试服务，就只能等超时，拿到的只有超时那些 rank 的文件。

### 4. 哪些动作会毁掉现场

- **`kill -9`、删 Pod、重启任务**：进程一没，调用栈和通信记录都没了。
- **在同一批 GPU 上跑通信测试**：先要停掉任务。它能告诉你网络现在好不好，不能告诉你刚才停在哪里。
- **用 `gdb` 附加后忘了退出**：被附加的进程会停住，不附加时没有卡的 rank 也卡了。
- **重启机器**：没有存盘的内核日志会丢，GPU 的错误状态也会清掉。先查完，再重启。

## 四、找最先停下的那个

### 1. 日志里的结论是线索，不是答案

报错的一方通常是在等别人的那一方。它等够了时间才报错，而真正停下的那个，可能什么都没有打印。更麻烦的是，日志还可能直接指错人。

引言里的 192 卡案例就是这样。任务跑在 24 台机器上，第 71 步中断，日志说任务 8 和任务 10 停止发送心跳，「The tasks have crashed」。

**这个案例不是卡住**：训练一直在正常前进，是协调服务误以为它们死了，把整个任务停掉。它适合用来说明怎样检验一条日志结论，用了三份互相独立的记录：

![19:06 到 19:21，三台机器都在训练](/img/in-post/hangs-and-intermittent-stalls-heartbeat.svg)

1. **被指的人自己的日志**。任务 8 记下了第 71 步完成，随后又记下了自己被判定崩溃的消息。崩溃的进程写不出这两行。
2. **时间推算**。19:21:00 判定，心跳超时 900 秒，所以服务端从 19:06:00 起就没有收到心跳。任务 8 真的在那时停下的话，后面 15 分钟应该什么都没有。
3. **和日志无关的第三方**。监控系统里，这 15 分钟两台机器的 GPU 一直约 900 W，和旁边没有被指的任务 9 完全一样。功率由 GPU 自己报告，不经过出问题的那个协调服务。

三份都说明任务还活着，结论就反过来了：出问题的是心跳机制。原因后来在源码里找到：协调服务里一个长时间不返回的调用，占住了和心跳共用的连接。

照这个办法检验自己的日志，问三句：

- 说这句话的，是不是正好就是可能出问题的那个部件？
- 被指的一方，自己最后写了什么、在几点？
- 有没有一份不经过它们两个的记录？

### 2. 真的卡住时，沿着「谁在等谁」走到头

现在换成真正的卡住。下面是一个构造的例子，8 个 rank，模型切成 4 份（张量并行组 tp0、tp1），再复制 2 份（数据并行组 dp0 到 dp3）。卡住以后，从每个 rank 的通信记录里取最后的序号：

![卡住时，8 个 rank 各自最后发起和最后完成的通信序号](/img/in-post/hangs-and-intermittent-stalls-last-seq.svg)

8 个 rank 全部停着，其中 7 个都有一次发起了却没有完成的通信。怎样从里面找出最先停下的那个？看每个 rank 在等谁，然后一直往下走：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：把「谁在等谁」连起来，箭头的终点就是最先停下的
flowchart LR
    R0["rank 0"] -->|"dp0 第 97 次"| R4["rank 4"]
    R1["rank 1"] -->|"dp1 第 97 次"| R5["rank 5"]
    R3["rank 3"] -->|"dp3 第 97 次"| R7["rank 7"]
    R4 -->|"tp1 第 812 次"| R6["<b>rank 6</b><br/>• 没有在等通信<br/>• 去看它的调用栈"]
    R5 -->|"tp1 第 812 次"| R6
    R7 -->|"tp1 第 812 次"| R6
    R2["rank 2"] -->|"dp2 第 97 次"| R6
    classDef w fill:#fff9c4,stroke:#a08000;
    classDef x fill:#ffcdd2,stroke:#c62828;
    class R0,R1,R2,R3,R4,R5,R7 w;
    class R6 x;
```

规则只有三条：

1. 一个 rank 有一次「发起了但没完成」的通信，就去同一个通信组里找序号比它小的成员，那就是它在等的人。
2. 顺着找下去，直到走到一个**没有在等任何通信**的 rank。它最先停下。
3. 走成了一个圈，说明是互相等：两个 rank 以相反的次序发起了两次通信。这是代码问题。

只看 rank 0 会得出「rank 4 有问题」，而 rank 4 也只是在等。报错次序同样会误导：tp1 的三个 rank 先开始等，所以最先超时的是 4、5、7，rank 6 从头到尾都不会报超时。

### 3. 用脚本从通信记录里算出来

卡住的任务常有几百个 rank、几十个通信组，手工走不完。下面的脚本读第三章收上来的记录文件，照上面三条规则算：

```python title="first_stopped.py：从 Flight Recorder 的记录里找最先停下的 rank"
import json, pickle, sys
from collections import defaultdict
from pathlib import Path

prefix = sys.argv[2]                                     # 文件名前缀，例如 rank_
last, state, members = {}, {}, {}                        # 都以 (rank, 通信组) 或通信组为键
files = {int(f.name[len(prefix):]): f for f in Path(sys.argv[1]).glob(prefix + "*")}
for r, f in sorted(files.items()):
    d = pickle.load(open(f, "rb"))
    for name, cfg in d["pg_config"].items():
        ranks = cfg["ranks"]
        members[name] = json.loads(ranks) if isinstance(ranks, str) else list(ranks)
        last.setdefault((r, name), -1)
    for e in d["entries"]:                               # 环形缓冲按时间先后，最后一条就是最新的
        if not e["is_p2p"]:
            key = (r, e["process_group"][0])
            last[key], state[key] = e["collective_seq_id"], e["state"]

seen = {r for r, _ in last}
waits = defaultdict(set)                                 # 谁在等谁
for (r, g), st in state.items():
    if st != "completed":
        late = [m for m in members[g] if last.get((m, g), -1) < last[r, g]]
        waits[r] |= set(late)
        print(f"rank {r}: 停在 {g} 的第 {last[r, g]} 次，"
              + (f"还没到的是 {late}" if late else "全组都到了"))
print("没有记录的 rank：", sorted({m for ms in members.values() for m in ms} - seen))
awaited = set().union(*waits.values()) if waits else set()
print("被别人等、自己没在等任何通信的 rank：", sorted(r for r in awaited if not waits.get(r)))
```

用上面那张表的数字构造 8 份记录，输出是：

```text title="python first_stopped.py <记录目录> rank_"
rank 0: 停在 dp0 的第 97 次，还没到的是 [4]
rank 1: 停在 dp1 的第 97 次，还没到的是 [5]
rank 2: 停在 dp2 的第 97 次，还没到的是 [6]
rank 3: 停在 dp3 的第 97 次，还没到的是 [7]
rank 4: 停在 tp1 的第 812 次，还没到的是 [6]
rank 5: 停在 tp1 的第 812 次，还没到的是 [6]
rank 7: 停在 tp1 的第 812 次，还没到的是 [6]
没有记录的 rank： []
被别人等、自己没在等任何通信的 rank： [6]
```

读结果时看最后两行：

- **没有记录的 rank** 不为空，先去看它。进程可能已经死了，这时它就是答案；也可能只是没有收到文件，回到第二章补上。
- **没在等任何通信的 rank** 有一个，就是它。有好几个，说明不止一处停下，看谁的最后一条记录时间最早。
- 一个都没有，而且每行都是「全组都到了」，转第 5 节。

脚本只处理集合通信，跳过了流水线并行用的点对点收发。它也不检查各 rank 的张量大小是否一致，这类错误用 PyTorch 自带的分析器更合适：

```bash title="PyTorch 自带的分析器：对齐序号，检查类型和大小是否一致"
torchfrtrace /shared/diag/$JOB_ID/fr -p rank_ --allow-incomplete-ranks
```

它的输出怎样读、六类成因怎样分，见[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html#四停住找到缺席的那个-rank)和[《通信调优与排障（下）》](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html#三为什么会一直等有哪几类)。

### 4. 它停在哪里

找到 rank 6 以后，打开它的两份调用栈，按最内层在做什么分：

| 栈的最内层 | 说明 | 再看什么 |
|---|---|---|
| 取下一个 batch，例如 `queue.get` | 加载器没有交出数据 | 加载器子进程还在不在；存储的读延迟 |
| 写或读文件 | 存储卡住了 | `threads.txt` 里这个线程的状态是不是 `D`（不可中断的等待），`wchan` 在哪个函数 |
| 等一把锁 | 进程内死锁 | 谁拿着这把锁，看同一个进程的其他线程 |
| `cudaStreamSynchronize` 一类 | CPU 在等 GPU | 是等某个 kernel 做完，还是 GPU 出了硬件故障；查内核日志里的 Xid，先按编号分类，见下面 |
| 另一次通信，而记录里没有 | 这次通信走的不是同一个后端 | Gloo 或自己写的 socket 通信 |
| 两份栈不一样 | 没有停，只是很慢 | 它在做什么费时的事，例如编译、保存 checkpoint |

Table: 最先停下的 rank，按调用栈分

**看到 Xid 不等于卡坏了**。79（GPU 从 PCIe 总线上掉线）、48、95 这类是硬件故障，要隔离那台节点；13、31 多半是程序写错了地址，跟着程序走，去查代码。同一张卡换了程序仍然反复报 13、31，才怀疑硬件。完整的对照表见[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html#四发现哪台节点坏了)。

Meta 在[介绍 Flight Recorder 的文章](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/)里给过一个比例：他们的集群上，超过 60% 的 NCCL 超时，原因在 CPU 侧，要么是某个 rank 卡在取数据、保存 checkpoint 这类操作上，要么是各 rank 走了不同的代码分支。网络和硬件占 20% 到 30%。所以先看调用栈，再查网络。

走了不同分支的，表现是最先停下的 rank 栈里是另一次通信，或者序号一样、张量大小不同。

### 5. 全组都到了，仍然不动

还有一种情况：某一次通信，组里每个 rank 都发起了，序号、大小都一致，但谁也没有完成。调用栈完全一样，通信记录也对齐，前面的办法在这里到头了。

问题在 GPU 或链路上，要看这次通信在 GPU 里走到第几步。环形的 all-reduce 会把数据切成很多块，沿着环一步一步传。某一条链路坏了，它前后的步数就不一样：

![环形 all-reduce 卡住时，每条连接传到第几步](/img/in-post/hangs-and-intermittent-stalls-ring-steps.svg)

[FLARE](https://www.usenix.org/system/files/nsdi26-cui.pdf) 用 `cuda-gdb` 附加到卡住的进程上，从寄存器里读出每条连接的步数，步数最小的那条就是故障处。各 GPU 可以同时读，几分钟就完成。对比之下，停掉任务、逐组跑通信测试，在上千张卡上要半小时以上。

这套自动读寄存器的工具没有随论文公开。自己能做的是按下面的次序：

```bash title="全组都到了时，查 GPU 和链路"
# 1. 有没有硬件报错：在全部机器的内核日志里找
grep -hiE 'xid|nvlink|mlx5.*(error|down)|link is down' /shared/diag/$JOB_ID/*/kernel.txt | sort | uniq -c
# 2. 哪个网口不是 ACTIVE
grep -v ACTIVE /shared/diag/$JOB_ID/*/ib.txt
# 3. 看 GPU 上停着的是哪个 kernel（会暂停这个进程）
cuda-gdb -p <pid> -batch -ex "info cuda kernels" -ex "info cuda sms"
# 4. 以上都没有结果：保存好现场，停掉任务，把机器对半分开跑通信测试，每次留下有问题的一半
```

第 4 步是二分：128 台机器分 7 轮就能找到一台。

### 6. 确认找对了

找到「最先停下的 rank」和「它停在哪里」以后，写出一句完整的话：**谁，在做什么，因为什么停下，其余的 rank 怎样因此停下**。对本章的例子，它可能是：

> rank 6 在这一步开始时取数据，加载器子进程因内存不足被系统杀掉，它一直等在 `queue.get`；同组的 4、5、7 在 tp1 的第 812 次通信里等它，另外四个 rank 在梯度同步里等那四个。

然后找一条独立的证据来核对，就像第 1 节那样。这里是内核日志：rank 6 所在的机器，应该有一条 `Killed process`，时间早于所有 rank 停下的时间。找不到这一条，这句话就还是猜测。

最后决定怎样恢复。原因在某台机器上，先隔离它再重启任务，否则任务可能又调度回去（怎样隔离、修好以后怎样放回，见[《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html#五隔离节点迁走任务)）；原因在代码里，重启之后还会在差不多的地方停下。重启和恢复本身，见[《容错与弹性（上）》](/fault-tolerance-fast-recovery.html#四重启torchrun-重新拉起全部进程)。

## 五、抖动的形状

### 1. 从三个方面描述一次抖动

抖动会自己恢复，去看的时候已经正常了。能分析的是一串过去的记录，先把它描述清楚：

1. **周期**：固定间隔、随机，还是越来越密。
2. **幅度**：每次停多久。同样大小，还是有大有小。
3. **范围**：一个 rank、一台机器，还是全体。

每一项都能去掉一些可能：

| 形状 | 最可能的来源 | 可以往后放的 |
|---|---|---|
| 间隔固定，每次一样长 | 定时任务、垃圾回收、checkpoint | 网络拥塞 |
| 间隔固定在 100 ms 左右 | 容器的 CPU 配额 | 硬件 |
| 随机，集中在一台机器 | 同机的别的任务、一条坏链路 | 代码 |
| 随机，每次换一个 rank | 每个 rank 都有的毛病，例如各自的垃圾回收 | 单台硬件 |
| 停数秒，然后恢复 | 网卡断开又连上，存储偶尔变慢 | 垃圾回收 |
| 越来越密，重启后恢复 | 进程里有东西在增长 | 链路质量 |

Table: 从抖动的形状到来源

量周期不要靠眼睛看，用脚本取出慢的那些步，算相邻两次的间隔：

```python title="从每步耗时里找出慢步，看间隔有没有规律"
import csv, statistics as st, sys
rows = [(int(a), float(b)) for a, b in csv.reader(open(sys.argv[1]))]   # 每行：步号,耗时
med = st.median(t for _, t in rows)
slow = [(s, t) for s, t in rows if t > 1.5 * med]
gaps = [b[0] - a[0] for a, b in zip(slow, slow[1:])]
print(f"中位 {med:.3f} s，慢步 {len(slow)} 个，多花 {sum(t - med for _, t in slow):.1f} s")
print("间隔（步）", gaps[:20], "中位", st.median(gaps) if gaps else None)
```

间隔集中在一个数附近，就去找谁按这个间隔运行。注意间隔可能按时间固定，也可能按步数固定：换一个 batch 大小再跑，步数间隔不变的是代码里的定时动作，时间间隔不变的是外面的定时任务。

### 2. rank 越多，越容易碰上

单个 rank 偶尔停一下，看着无关紧要。同步训练里，一个停下，全体都要等：

![一步里至少有一个 rank 停住的概率](/img/in-post/hangs-and-intermittent-stalls-amplify.svg)

一步按 5 s 算，单个 rank 每 10 分钟才停一次，到了 512 个 rank，几乎每一步都有人在停。所以：

- 小规模试跑看不出这类问题。
- 规模变大以后，「偶发」会变成「一直慢」。表现成整体变慢时，也要想到抖动。
- 让大家**同时停**，代价就回到一个 rank 的水平。统一在某一步做垃圾回收，道理就在这里。

## 六、常见来源

四个常见来源各有一个能确认它的数。先看这张表，再看下面的查法：

| 来源 | 每次多久 | 确认它的数 |
|---|---|---|
| 垃圾回收 | 几十到几百毫秒 | 回收日志里的耗时，和慢步的时刻对得上 |
| CPU 被抢：配额、同机任务、中断 | 不到 1 ms 到近 100 ms | `nr_throttled`；线程的被动切换次数；软中断计数 |
| GPU 降频 | 几秒到几分钟 | 降频累计时长在增长 |
| 链路断续 | 数秒 | 网口的断开次数；内核日志 |

Table: 四种抖动来源和确认它的数

### 1. 垃圾回收

已公开的几个数字：

- LinkedIn 的 SGLang 服务：约每 1.5 秒停 100–300 ms，内存里有 75 万个长期存活的对象。预热之后调用 `gc.freeze()`，不再扫描它们，停顿消失。
- vLLM [#63306](https://github.com/vllm-project/vllm/pull/63306)：长上下文下，每个 rank 每分钟约 13 次 10 ms 以上的停顿，其中扫描全部对象的那种每次 38–57 ms。

确认的办法是让 Python 自己报告：

```python title="记录每次超过 5 ms 的垃圾回收"
import gc, time
_t = 0.0
def _cb(phase, info):
    global _t
    if phase == "start": _t = time.perf_counter()
    elif (ms := (time.perf_counter() - _t) * 1e3) > 5:
        print(f"{time.time():.3f} gc gen{info['generation']} {ms:.1f} ms", flush=True)
gc.callbacks.append(_cb)
```

再把打印的时刻和慢步的时刻对一次。对得上就按[《训练变慢》](/slow-training-from-step-time-to-root-cause.html#4-垃圾回收)的办法处理；推理服务用 vLLM 的 `VLLM_GC_DEBUG=1`。

### 2. CPU 被抢

一个线程没有在运行，有两种原因：它自己在等东西，或者它想运行但轮不到。Linux 分别记数：

```bash title="看一个线程是自己让出 CPU，还是被抢走"
grep ctxt_switches /proc/<pid>/task/<tid>/status
# voluntary_ctxt_switches：自己去等；nonvoluntary_ctxt_switches：还想跑，被换下来
```

被动切换快速增长，就是被抢。再查是谁：

```bash title="三种抢占各看一个数，隔 10 s 看增量"
cat /sys/fs/cgroup/cpu.stat | grep nr_throttled          # 容器配额用完
grep -E 'CPU|NET_RX' /proc/softirqs                      # 网卡收包的软中断，看训练线程所在的那几列
cat /proc/pressure/cpu                                   # 有任务在排队等 CPU 的时间占比
sudo perf sched record -- sleep 5; sudo perf sched latency --sort max | head   # 谁等 CPU 等得最久
```

配额的机制见[《推理变慢》](/slow-inference-from-ttft-and-tpot-to-root-cause.html#2-容器的-cpu-配额)，软中断的例子见[《训练变慢》](/slow-training-from-step-time-to-root-cause.html#2-通信线程被中断挤走)。

### 3. GPU 降频

Imbue 看到过约每 15 秒一次、每次掉到预期 70% 的规律性下降，和 GPU 报告的降频原因对得上，来自温度或供电。查法见[《训练变慢》](/slow-training-from-step-time-to-root-cause.html#1-全部-kernel-等比例变慢看频率)。偶发时看累计时长：

```bash title="降频累计了多久（微秒，只增不减）"
nvidia-smi -q -d PERFORMANCE | grep -A 6 -i 'Counters'
```

较旧的驱动没有这一段，改用 dcgm-exporter 的降频累计指标。

### 4. 链路断续

MegaScale 的描述是：网口先断开，几秒后又恢复，这期间在路上的包全部丢掉。结果有两种，取决于通信库愿意等多久：

- 等得够久：训练停几秒，然后接着跑，看到的是一次抖动。
- 等得不够：NCCL 直接报错，任务中断。

他们的做法是把通信库等待的时间明确设大（NCCL 走 InfiniBand 或 RoCE 时是 `NCCL_IB_TIMEOUT` 和 `NCCL_IB_RETRY_CNT`），让网口来得及恢复；根治则要换掉质量差的光模块和线缆。

```bash title="网口断开过几次，RDMA 链路恢复过几次"
cat /sys/class/net/<网口>/carrier_down_count                     # 只增不减
cat /sys/class/infiniband/<网卡>/ports/1/counters/link_downed    # InfiniBand
cat /sys/class/infiniband/<网卡>/ports/1/counters/link_error_recovery
```

这几个数不为 0 不算异常，每次重启机器都会加。要看训练期间有没有增长。

## 七、抓到下一次

### 1. 慢的那一步结束了，才知道它慢

形状和来源都对过，还剩两三种分不开时，就要抓一次现行。难处在于：等到发现某一步慢，它已经过去了；这时再打开工具，抓到的是正常的状态。

SysOM-AI 的案例 2 就卡在这里：晚到 0.6 ms 的问题时有时无，事后附加 profiler 无法重现，查了两天没有结果。后来他们用一直开着的采样，从收到告警到找到原因约 10 分钟。

办法是反过来：**一直在内存里记，慢的时候才存盘**。

![步时间超过中位数的 1.5 倍就保存](/img/in-post/hangs-and-intermittent-stalls-trigger.svg)

### 2. 一个能用的最小版本

下面这段放进训练循环。它用一个后台线程每 0.1 秒记一次几个便宜的计数，存最近 30 秒；某一步超过阈值，就通知所有 rank 在同一步一起写盘：

```python title="ringwatch.py：慢步触发，保存最近 30 s 的记录"
import collections, json, statistics, sys, threading, time, traceback
import torch, torch.distributed as dist

class RingWatch:
    def __init__(self, rank, out, seconds=30, every=0.1, factor=1.5):
        self.rank, self.out, self.every, self.factor = rank, out, every, factor
        self.buf = collections.deque(maxlen=int(seconds / every))
        self.steps = collections.deque(maxlen=200)
        self.main = threading.main_thread().ident
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            frame = sys._current_frames().get(self.main)
            self.buf.append({
                "t": time.time(),
                "stack": traceback.format_stack(frame)[-6:] if frame else [],
                "cpu": open("/sys/fs/cgroup/cpu.stat").read(),
                "net_rx": next(l for l in open("/proc/softirqs") if "NET_RX" in l),
            })
            time.sleep(self.every)

    def step_done(self, step, seconds):
        slow = len(self.steps) >= 50 and seconds > self.factor * statistics.median(self.steps)
        self.steps.append(seconds)
        flag = torch.tensor([float(slow)], device="cuda")
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)          # 有一个 rank 觉得慢，就全体保存
        if flag.item():
            with open(f"{self.out}/step{step}_rank{self.rank}.json", "w") as f:
                json.dump({"step": step, "seconds": seconds, "ring": list(self.buf)}, f)
```

三点说明：

- **全体一起存**。一步慢了，所有 rank 的步时间都会变长，光看自己不知道是谁引起的。所有 rank 都存下来，才能比较。
- **`flag.item()` 会同步一次 GPU**，每一步多一次很小的通信。介意的话，改成每 10 步检查一次。
- **后台线程有盲区**。它也要拿全局解释器锁，主线程长时间不放锁时，它会跟着停。这时缓冲里会出现一段超过 0.1 秒的空白，这段空白本身就是证据：停在一个不放锁的操作里，例如垃圾回收。

### 3. 从进程外面一直记：持续剖析

`ringwatch.py` 在训练进程里面，受解释器锁影响，也只看得到自己这个进程。更完整的做法是用 eBPF 从外面一直采全机的 CPU 栈，存起来按时间查，也就是[持续剖析](/performance-diagnosis-bounds-and-elimination.html#2-持续剖析慢过以后也查得到)。SysOM-AI 自己做的采样，报告的开销低于 0.4%；开源的可以用 Parca Agent。

两种各管一段，可以一起用：

| | `ringwatch.py` | 持续剖析 |
|---|---|---|
| 单独一次几百毫秒的停顿 | 每 0.1 s 记一次，抓得到 | 每秒 19 次，每次停顿只有几个样本，看不清 |
| 每一步都晚一点点 | 抓不到，每一步都不算慢 | 累计几分钟，和正常的机器相减就看得出 |
| 别的进程、内核里的函数 | 看不到 | 看得到 |
| 要改代码吗 | 要，放进训练循环 | 不用，要 root 权限 |

Table: 两种一直记录的办法各抓得到什么

案例 2 属于第二行：每次晚 0.6 ms，单独一次谁也抓不到，累计起来，收包占了 1.74% 的 CPU，正常的机器不到 0.1%。

### 4. 和正常的 rank 比

记录到手以后，不要只盯着慢的那个 rank 看。它的火焰图里什么都有，分不出哪些是正常的。拿同一时刻一个正常 rank 的记录来减：

| 函数 | 慢的 rank 4 | 正常的 rank 6 | 差 |
|---|---:|---:|---:|
| 网卡收包 `net_rx_action` | 1.74% | 不到 0.1% | 约 1.7 个百分点 |
| GPU kernel 总时间 | 相差不到 1% | — | 可以忽略 |

Table: SysOM-AI 案例 2 的对照（CPU 时间占比）

1.74% 单独看很小，排在火焰图很靠后的位置，不会有人注意。只有和不到 0.1% 放在一起，它才是唯一有明显差别的一项。

选谁来比也有讲究：同一个通信组、同一种机器、同一时刻、做同样的活。

### 5. 没有抓到怎么办

- **等了一周没有再出现**：把触发器留着，把这次的形状记下来。没有结论也要写进记录，写明缺哪种证据。
- **出现了但分不出来**：看缓冲里缺什么，加进去，回到第二章把它变成平时就采的。
- **抓到时已经自动恢复，代价又很小**：算一笔账。每小时停一次、每次 2 秒，占 0.06%，不值得再花人力。

## 八、本文小结

- 最有用的证据跟着进程一起消失。通信记录写到共享盘，日志每个 rank 一份，调试权限提前配好。
- PyTorch 2.16.0 的默认后端只在超时的 rank 上写通信记录，最先停下的 rank 不会超时。要打开调试服务才能补齐。
- 发现卡住，先停掉自动重启，再按「先收会消失的」的次序收集；调用栈要取两遍。
- 日志里报错的多半是在等别人的一方。用一份不经过当事双方的记录去核对。
- 沿「谁在等谁」走到头，那个没有在等任何通信的 rank 最先停下。
- 全组都到了还不动，问题在 GPU 或链路，看每条连接走到第几步，或者对半分机器。
- 抖动先描述周期、幅度、范围；分不出来就在内存里一直记，慢步触发时全体一起存盘。

任务启动前对照这张清单：

| 项 | 怎样确认已经打开 |
|---|---|
| 通信记录写到共享盘 | 环境变量 `TORCH_FR_DUMP_TEMP_FILE` 指向的目录存在，所有机器都能写 |
| 没超时的 rank 也能写 | 调试服务的 `/c10d_health_check` 能打开，检查间隔小于中止前的等待时间 |
| 每个 rank 的日志各一份，带时间 | 日志目录里的文件数等于 rank 数 |
| 能取调用栈 | 在容器里对训练进程跑一次 `py-spy dump` |
| 内核日志存盘 | `journalctl --list-boots` 能看到上一次启动 |
| 时钟对齐 | 各机器 `chronyc tracking` 的偏差在毫秒以内 |
| 超时的次序 | 通信超时 < 任务级超时 < 平台重启，间隔都够收集一次 |
| 收集脚本能跑 | 在正常的任务上演练过一次，记下用了多久 |

Table: 任务启动前的采集清单

**配套代码**：`collect.sh`、`first_stopped.py`（附构造的 8 份记录）和 `ringwatch.py`，在 [ai-learning-labs 的 performance-diagnosis 目录](https://github.com/arganzheng/ai-learning-labs/tree/main/performance-diagnosis)。`first_stopped.py` 只要 Python 标准库；`ringwatch.py` 要 Linux 和 PyTorch，用几个 CPU 进程就能试。

## 九、自测

1. 日志说 rank 17 在第 5,000 次 all-reduce 上超时。先去查 rank 17 的机器，对吗？
   <details markdown="1"><summary>答案</summary>

   不对。超时的是在等的一方。查同一个通信组里谁还没有发起第 5,000 次，那个 rank 才是它在等的人。
   </details>

2. 4 个 rank 组成一个通信组，最后发起的序号是 200、200、199、200。rank 2（序号 199）在另一个组里还有一次没有完成的通信。它是最先停下的吗？
   <details markdown="1"><summary>答案</summary>

   不是。它也在等。去看它在另一个组里等的是谁，继续往下走，直到找到一个没有在等通信的 rank。
   </details>

3. 平台设置了 5 分钟无进展就重启，PyTorch 的通信超时是默认值。每次卡住都没有通信记录，为什么？怎样改？
   <details markdown="1"><summary>答案</summary>

   通信超时默认 10 分钟，平台先动手，进程被杀时还没有超时，记录没有写出来。把通信超时改到 5 分钟以内，或者把平台的时间放宽到 15 分钟以上。
   </details>

4. 用 PyTorch 2.16.0 的默认后端，8 个 rank 里 7 个写出了通信记录，唯独缺 rank 3。最可能的解释是什么？
   <details markdown="1"><summary>答案</summary>

   rank 3 没有发起那次通信，所以没有超时，也就没有写文件；或者它的进程已经不在了。两种情况都指向 rank 3，先看它的调用栈和所在机器的内核日志。
   </details>

5. GPU 利用率 100%，功率只有训练时的三分之一，步数不再增加。GPU 在做什么？
   <details markdown="1"><summary>答案</summary>

   多半在通信 kernel 里空转等数据。有 kernel 在跑，所以利用率满；没有做矩阵乘，所以功率低。
   </details>

6. 每个 rank 平均每小时停一次，一步 2 秒，1,024 个 rank。一步里有人停住的概率是多少？
   <details markdown="1"><summary>答案</summary>

   1 − (1 − 2 ÷ 3,600)^1,024 ≈ 43%。
   </details>

7. 抖动每 200 步出现一次。把 batch 减半以后，仍然每 200 步一次。原因更可能在代码里还是在外面？
   <details markdown="1"><summary>答案</summary>

   在代码里。按步数固定，说明是训练循环自己的定时动作，例如保存、评测、统一的垃圾回收。外面的定时任务按时间走，batch 减半后每步变快，间隔的步数会变多。
   </details>

[^q0]: 事先留下四样：写到共享盘的通信记录、每个 rank 自己带时间的日志、能随时取的调用栈，以及不经过训练进程的指标和内核日志。卡住时，沿通信记录里「谁在等谁」走到那个没有在等的 rank；抖动时，让一直在内存里的记录在慢步触发时存盘，再和同一时刻正常的 rank 比。详见[第二章](#二事先存好的证据)、[第四章](#四找最先停下的那个)和[第七章](#七抓到下一次)。
