---
layout: post
title: 全栈性能诊断：从现象追到根因（总纲）
subtitle: "Full-Stack Performance Diagnosis: From Symptom to Root Cause"
tags: [性能诊断, 可观测, AI, AI-Infra]
catalog: true
date: 2026-10-08 22:00:00
updated: 2026-12-31
---

> **更新 @2026-12-31**：本系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的软件版本有些发布于本文日期之后，见[前置要求与版本](#前置要求与版本)。

## 内容简介

一个训练任务慢了一成，GPU 利用率却还是 100%。看 GPU 的人说卡是满的，看网络的人说没有丢包，看数据的人说队列没空。每一层单独看都正常，任务还是慢。

> **变慢、卡住、忽快忽慢，怎样从现象出发，一层一层排除，最后落到一张卡、一个进程或一次改动上？[^q0]**

前面的系列各讲自己那一层怎样观测。这个系列不再讲工具怎么用，只讲**跨层怎样追**：每一步凭什么排除一层，下一步看哪里。五篇都围绕公开的真实案例写，数字注明出处；没有公开数据的地方用推算，并写明假设。

读者是要对训练或推理速度负责的工程师：看得懂监控面板，会用一两种 profiler，但遇到「每一层看着都正常」时不知道往哪走。

## 缩写

{% include glossary-table.html series="performance-diagnosis" %}

## 为什么写这个系列

**工具按层分，问题不按层分。** GPU、网络、CPU、存储各有各的面板和专家。可是一次变慢经常从一层传到另一层，最先显出症状的那层往往不是原因。三个公开的数字：

- Meta 统计过 NCCL 超时：**超过 60%** 的原因在 CPU 一侧，报错的却是通信库；
- SysOM-AI 论文里的一个软中断问题，用单层工具查了两天，方向是错的；有跨层数据以后约 10 分钟；
- EROICA 论文里的一次升级变慢，20 名工程师查了一个月，原因是同一台机器上一组本不该存在的进程。

工具都在，缺的是**顺序**：先看什么，看到以后能排除什么，不能排除什么。这个系列就写这个顺序。

![一次跨层排查的五步：症状在通信，原因在主机](/img/in-post/full-stack-performance-diagnosis-layers.svg)

前三步看到的都是正常值：第一步什么也没有排除，第二、三步各排除一层。第四步才看到异常，它在主机上，不在最初报慢的通信里。

## 系列的整体主线

第一篇给出方法，后面四篇是四种现象。前两种一直在，随时可以测；第三种时有时无，要事先留证据；第四种多了一个线索：它以前是好的。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：全系列主线：一套方法，四种现象
flowchart TB
    P1["<b>01 诊断方法</b><br/>• 先算理论上限，知道差多少<br/>• 按层分段，知道差在哪一段<br/>• 用对照排除，每次只排除一层"]
    subgraph ON["一直慢：随时可以测（02、03）"]
        direction LR
        P2["<b>02 训练变慢</b><br/>• 从一步的时间出发<br/>• 追到数据、计算、通信或某张慢卡"]
        P3["<b>03 推理变慢</b><br/>• 从 TTFT、TPOT 出发<br/>• 追到排队、prefill、KV、主机或 kernel"]
    end
    P4["<b>04 卡住与偶发抖动</b><br/>• 证据要在出事之前就开始存<br/>• 卡住：找最先停下的那个<br/>• 抖动：从周期和范围找来源"]
    P5["<b>05 性能回归</b><br/>• 确认真的变慢了<br/>• 二分到一次改动<br/>• 防止再发生"]
    P1 -->|"用在一步训练上"| P2
    P1 -->|"用在一个请求上"| P3
    P2 -->|"去测的时候已经恢复了"| P4
    P3 -->|"去测的时候已经恢复了"| P4
    P4 -->|"升级以后才出现"| P5
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef on fill:#eef5ff,stroke:#5880b4;
    classDef off fill:#fff3e0,stroke:#ef6c00;
    classDef reg fill:#e8f5e9,stroke:#2e7d32;
    class P1 base;
    class P2,P3 on;
    class P4 off;
    class P5 reg;
```

**说明**：

- **02 和 03 是并列的**，按负载分：只做训练或只做推理的读者可以只读一篇。
- **04 放在它们后面**，因为抖动的来源和稳定变慢是同一批，差别在于去测的时候它可能已经不在了。
- **05 放在最后**，因为找到是哪次改动以后，还要用前面几篇的办法说清它为什么会变慢。

## 排除一层，要写清三件事

五篇用同一种记录。每走一步写一行：看到了什么，因此排除哪一层，下一步看哪里。上面那张图写成记录就是下表。它是 SysOM-AI 论文里的案例 2：8 个 rank 的通信组里，rank 4 每次集合通信都晚到 0.6 ms。

| 看到什么 | 排除哪一层 | 下一步看哪里 |
|---|---|---|
| 8 个 rank 的 GPU 利用率都是 100% | 什么也不能排除：等待通信时 GPU 也显示忙 | 比较各 rank 的 kernel 耗时 |
| rank 4 和 rank 6 的 kernel 耗时相差不到 1% | GPU 计算 | 网络 |
| 没有丢包，延迟正常 | 网络链路 | 主机：两个 rank 的 CPU 时间花在哪 |
| rank 4 有 1.74% 的 CPU 时间在收网络包的软中断里，rank 6 不到 0.1% | 还没有排除什么，但这是第一个有差别的数 | 软中断绑在哪个核上 |
| 软中断和 NCCL 通信线程在同一个核上 | 找到原因 | 把网卡中断移到别的核，再测一次 |

Table: 一次跨层排查的记录（案例出自 SysOM-AI 论文 2.2、5.4.2 节，「排除哪一层」一列由本文整理）

第一行很重要：**有些看起来正常的数，什么也不能排除**。GPU 利用率 100% 是最常见的一个。每个指标能排除什么、不能排除什么，第一篇列成了表。

## 与已有系列的分工

| 已有文章 | 已经讲过 | 本系列接在哪里 |
|---|---|---|
| [《PyTorch 性能优化与调试》](/pytorch-performance-optimization-and-debugging.html) | 单进程的六类瓶颈、profiler 怎么读 | 进程之外：其他 rank、主机、同机的别的任务 |
| [《剖析——从理论下界到 ncu》](/kernel-profiling-from-lower-bound-to-ncu.html) | 单个 kernel 的理论时间 | 把下界扩到一步训练、一次请求 |
| [《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html) | 慢、卡、错三棵决策树，都从通信层进入 | 怎样先判断该不该进通信层 |
| [《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html) | 一份 trace 拆成七项损失 | 七项里的一项变大以后，往下追到哪台机器、哪个进程 |
| [《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html) | 慢卡的成因和检测器 | 检测器指出 rank 以后怎样找原因 |
| [《集群可靠性》](/cluster-reliability-gpu-node-lifecycle.html) | 坏节点怎样发现、隔离、修复、放回，Xid 怎样分类 | 没有报错的变慢和卡住，怎样落到那一台机器；落到以后交给它 |
| [《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html) | 突然变慢的四种原因、渐渐变慢的六种原因、Flight Recorder、值班手册 | 这些原因都排除以后怎么办；时有时无的问题 |
| [《线上调优》](/tuning-from-symptoms-to-parameters.html) | 从症状找到该调的参数 | 参数都没碰到上限，仍然慢 |
| [《RL 后训练的可观测与排障》](/rl-observability-and-troubleshooting-detect-locate-recover.html)、[《多模态训练的配置与排障》](/multimodal-training-configuration-and-troubleshooting.html) | 两类负载特有的故障表 | 只引用，不重复 |
| [《调优配置与性能回归》](/tuning-configs-and-performance-regression.html) | 一个 kernel 的回归：噪声判断、`git bisect run` | 整个软件栈一起升级时，先分清是哪个部件 |
| [《GPU 利用率》](/gpu-utilization-where-did-fifty-points-go.html) | 四层指标、一个请求的 trace | 指标采上来以后按什么顺序看 |

Table: 已有文章讲过的内容与本系列的分工

## 章节结构与分章导读

### 1. [《诊断方法》](/performance-diagnosis-bounds-and-elimination.html)

> **怎样在打开 profiler 之前就知道差多少、该先看哪一层？[^q1]**

例子是一张 H100 上的 Llama 3 8B：上周 9 ms 出一个 token，今天 13 ms，理论下界不到 5 ms。这组数是示例，从第一章一直算到验证：多出的 4 ms 落在哪一段，是谁造成的，去掉它该回到多少。

先把「慢」写成一个能比较的数，再算理论下界，把差距分到各段。然后用三种对照逐层排除：和旁边正常的比，和它自己以前比，和理论值比。再讲用哪个工具，包括一直开着、过后也能查的持续剖析；最后讲什么时候可以停。**后面四篇都按这个顺序走。**

### 2. [《训练变慢》](/slow-training-from-step-time-to-root-cause.html)

> **一步比预期慢，怎样分清是数据、计算、通信，还是一张慢卡拖住了所有人？[^q2]**

例子是 SmolLM3 的 384 卡预训练：启动几小时后吞吐反复陡降，前后找到两个原因。

先看曲线的形状，再分清全体慢还是少数卡慢，然后分到数据、计算、通信、主机四个方向。同步训练里所有卡互相等待，**等得最少的那张才是慢的**，这一条决定了怎样读各个 rank 的时间。找到以后不用停任务，就能抓它的时间线。

### 3. [《推理变慢》](/slow-inference-from-ttft-and-tpot-to-root-cause.html)

> **没有排队，KV 也有余量，TPOT 却慢了十倍，还能往哪里查？[^q3]**

例子是 vLLM 的一个公开 issue：8 到 25 个结构化输出请求让 GPU 闲了下来。它的根因是提交者的判断，截至 2026 年 12 月维护者没有确认。

从已有文章停下的地方接着讲：参数都没碰到上限以后，先算这一步该多快，再看 GPU 是空着还是忙着。**空着查主机，忙着查 kernel 和硬件**。有两种情况容易看错，单独讲：PD 分离时等 KV 被记成排队；投机解码的接受率下降，一步没变慢，TPOT 却变长。

### 4. [《卡住与偶发抖动》](/hangs-and-intermittent-stalls.html)

> **等人去看的时候现场已经没了，要事先留下什么，才能找到原因？[^q4]**

例子有两个：一次 192 卡的中断，任务其实在正常训练，被心跳机制误判为崩溃；和上面那个晚到 0.6 ms 的 rank。真正的卡住，用一个构造的 8 rank 例子从头走到原因。

先列出哪些证据一重启就没了，怎样提前存好；再讲卡住时怎样沿着「谁在等谁」找到最先停下的那个，抖动时怎样让记录自己触发保存。

### 5. [《性能回归》](/performance-regressions-bisection-and-prevention.html)

> **升级以后变慢，改动有几百个，怎样找到那一个，并且下次提前拦住？[^q5]**

例子是 vLLM 的一个公开 issue：标题认定是 torch 2.11 的问题，对照实验不支持。截至 2026 年 12 月它没有结论，所以「找到那次改动」换用 EROICA 论文里一个有结论的案例。

先确认真的变慢，看清机器上还有哪些进程，再把一起升级的部件一块一块换回去，只剩一个仓库时二分。最后讲怎样算出基准的门槛，以及它能发现多小的退化。

### 6. [《系列总结与通关自测》](/performance-diagnosis-series-recap-and-self-test.html)

不讲新内容。五篇压成一张「问题、结论、必记的数」的表，再给一套自测。其中三道题只给现象，要自己写出排查记录。读完正文再做。

### 第一遍怎么读

**先读 01，再按手上的问题选一篇**，不用按次序读完：

| 你的情况 | 第一遍读 | 先跳过 |
|---|---|---|
| 手上的训练比预期慢 | 01 第二到五章 → 02 | 01 第六章，02 第八章 |
| 手上的推理服务比预期慢 | 01 第二到五章 → 03 | 03 第六章 |
| 任务卡住，或者偶尔停一下 | 04 第二、三、四章 → 01 第五章 | 04 第五到七章，等遇到抖动再读 |
| 升级以后变慢 | 05 第二到四章 → 01 第五章 | 05 第五章的脚本 |
| 没有急事，想学方法 | 01 → 02 第八章和 03 第七章两个完整的例子 | 各篇的命令和脚本 |

Table: 按手上的问题选第一遍读什么

第一遍不用记命令。每看到一个指标，停下来问一句：**它排除了哪一层？** 能答出来，再往下读。第二遍跟着自己的任务，把 04 第二章的清单先打开，把 05 第七章的基准先存一份。

## 公开案例

正文只用下表里的公开材料，加上写明假设的推算。引用时分三类写清：

- **原文给出的**：论文、博客、issue 里直接有的数字和结论；
- **提交者的判断**：issue 里的分析，维护者没有确认，正文会写明；
- **本文推算**：由公开数字算出来的，或带假设的估计。曲线没有原始数据时重新画，标「示意」。

| 来源 | 案例 | 支撑哪一步推理 | 用在 |
|---|---|---|---|
| [vLLM 博客，2024-09](https://vllm.ai/blog/2024-09-05-perf-update) | Llama 3 8B、1 张 H100：HTTP 33%、调度 29%、GPU 38% | 各段加起来要等于总时间；占比和加速比要在同一个条件下量 | 01 的提示块 |
| [SysOM-AI，arXiv 2603.29235](https://arxiv.org/pdf/2603.29235) | 五个生产案例：降频、软中断、文件系统锁、日志、数据 | 跨 rank 对照，跨时间对照 | 01、02、04 |
| [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) | SmolLM3，384 张 H100，吞吐两次陡降 | 列出变了的三件事，逐个排除 | 01、02 |
| [Imbue 70B 基础设施，2024](https://imbue.com/research/70b-infrastructure/) | MFU 曲线的形状与原因对照 | 从曲线形状缩小范围 | 02、04 |
| [MegaScale，NSDI 2024](https://www.usenix.org/system/files/nsdi24-jiang-ziheng.pdf) | 约 0.5% 的机器偏慢；MFU 逐步下降 | 计算时间没变，所以是有人晚到 | 02 |
| [FLARE，NSDI 2026](https://www.usenix.org/system/files/nsdi26-cui.pdf) | 3047 个任务里 135 次变慢；换后端后矩阵形状不对齐 | 单个 kernel 变慢与全部变慢的区别 | 02、04 |
| [EROICA，NSDI 2026](https://arxiv.org/pdf/2506.08528) | 80 个严重问题里 45 个是用户代码；一次改动查了一个月 | 只采 rank 0 会漏；二分的代价 | 02、05 |
| [Greyhound，ATC 2025](https://www.usenix.org/system/files/atc25-wu-tianyuan.pdf) | 计算变慢平均 10 分钟就恢复；GPU 看着慢，其实是 CPU 被抢 | 先测 GPU 本身，再下结论 | 02、04 |
| [ROCm 博客，MaxText 诊断](https://rocm.blogs.amd.com/software-tools-optimization/maxtext-slurm-agentic-diagnosis/README.html) | 两次排查：24 台机器里四台 RDMA 重传；192 张卡的任务被心跳误判为崩溃 | 用独立的记录检验日志里的结论 | 02、04 |
| [vLLM #49460](https://github.com/vllm-project/vllm/issues/49460) | 容器限 6 核，编译线程池开了 86 个线程（提交者的判断，截至 2026 年 12 月维护者没有确认） | 排队、KV、抢占都正常，查主机 | 03 |
| [vLLM #63306](https://github.com/vllm-project/vllm/pull/63306)、[#65300](https://github.com/vllm-project/vllm/pull/65300) | Python 垃圾回收让每个 rank 停几十毫秒 | 抖动的周期和幅度 | 04 |
| [Flight Recorder 博客，Meta](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/) | 超过 60% 的 NCCL 超时来自 CPU 侧 | 报超时的一方往往不是原因 | 04 |
| [vLLM #52630](https://github.com/vllm-project/vllm/issues/52630) | 升级后吞吐降约 20%；在另一台机器上只换 torch，没有变慢；截至 2026 年 12 月没有结论 | 一次只换一个变量 | 05 |
| [FBDetect，SOSP 2024](https://tangchq74.github.io/FBDetect-SOSP24.pdf) | 线上检出 0.005% 的回归 | 能检出多小的退化取决于样本量 | 05 |

Table: 公开案例与它们支撑的推理

## 前置要求与版本

- **前置**：[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)和[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)至少读过一个；知道 trace 里的 CPU、GPU 时间线怎样看。
- **版本**：训练部分 PyTorch 2.16.0（torchtitan v0.5.0 对齐并验证的版本），推理部分 vLLM v0.35.0 和它固定的 PyTorch 2.14.0；其余是 NCCL 2.32.3、Megatron Core v0.21.0、torchtitan v0.5.0、dcgm-exporter 4.10.0、py-spy 0.4.4、Parca Agent v0.52.1。案例保留事发时的版本。
- **硬件**：理论上限按 H100 SXM 算，显存带宽 3.35 TB/s，BF16 算力 989 TFLOPS。
- **配套代码**：五篇里的脚本都在 [ai-learning-labs 的 performance-diagnosis 目录](https://github.com/arganzheng/ai-learning-labs/tree/main/performance-diagnosis)。分段计时、比较各 rank、找最先停下的 rank、判断退化这几个，不用 GPU 就能跑；每个脚本验证到哪一步，写在各篇开头的表里。

## 最终目标

读完以后，面对一次变慢、卡住或抖动，能做到这几件事：

1. 打开 profiler 之前，用纸笔算出理论下界，说出差多少；
2. 每看一个指标，说得出它排除了哪一层，或者它什么也没有排除；
3. 从几百张卡里找到那一张、那一台机器、那一个进程，而不是停在「网络有问题」；
4. 在出事之前就把会消失的证据存好；
5. 升级之后变慢，能把原因缩小到一个部件、一个提交，并让同样的事下次在上线前就被发现；
6. 写出一份排查记录，别人照着它能重复每一步。

有没有做到，用[《系列总结与通关自测》](/performance-diagnosis-series-recap-and-self-test.html)检验。

[^q0]: 先算出理论上应该多快，知道差多少；再按层分段，知道差在哪一段；然后用对照一次排除一层，每一步写下看到什么、排除什么、下一步看哪里。四种现象用同一套方法，差别在证据从哪里来。详见[系列的整体主线](#系列的整体主线)和[排除一层，要写清三件事](#排除一层要写清三件事)。

[^q1]: 用显存带宽、算力、网络带宽算出理论下界，和实际相减就是差距；再把一步或一个请求切成几段，各段加起来等于总时间，最大的那段先看。详见[《诊断方法》](/performance-diagnosis-bounds-and-elimination.html#三理论上限)。

[^q2]: 比较各个 rank 的计算时间和等待时间。都慢，查共用的东西；少数慢，等待最短的那个就是慢的，再到它那台机器上分数据、计算、通信、主机。详见[《训练变慢》](/slow-training-from-step-time-to-root-cause.html#三全体慢还是少数卡慢)。

[^q3]: 先算这一步该多快，确认是同样的活变慢了；再看 GPU。GPU 空着，查主机：CPU 配额、分词、结构化输出、垃圾回收；GPU 忙着，查 kernel、频率和同卡的别的进程。详见[《推理变慢》](/slow-inference-from-ttft-and-tpot-to-root-cause.html#五gpu-空着主机)。

[^q4]: 通信记录写到共享盘，每个 rank 自己带时间的日志，随时能取的调用栈，加上不经过训练进程的指标和内核日志。详见[《卡住与偶发抖动》](/hangs-and-intermittent-stalls.html#二事先存好的证据)。

[^q5]: 固定其余，一次只换回一个部件；只剩一个仓库的提交时二分，几百个约九次。找到以后把那个负载放进基准，每次升级前和固定的基线比。详见[《性能回归》](/performance-regressions-bisection-and-prevention.html#四一次只换一个部件)。
