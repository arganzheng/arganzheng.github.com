---
layout: post
title: 全栈性能诊断：从现象追到根因（总纲）
subtitle: "Full-Stack Performance Diagnosis: From Symptom to Root Cause"
tags: [性能诊断, 可观测, AI, AI-Infra]
catalog: true
date: 2027-01-10
---

> 这是大纲草稿：只有系列的范围、主线和分章导读，正文等大纲确认后再写。日期是占位，最后统一重排。

## 内容简介

一个训练任务慢了一成，GPU 利用率却还是 100%。看 GPU 的人说卡是满的，看网络的人说没有丢包，看数据的人说队列没空。每一层单独看都正常，任务还是慢。

> **变慢、卡住、忽快忽慢，怎样从现象出发，一层一层排除，最后落到一张卡、一个进程或一次改动上？**

前面的系列各讲自己那一层怎样观测。这个系列不再讲工具怎么用，只讲**跨层怎样追**：每一步凭什么排除一层，下一步看哪里。五篇都围绕公开的真实案例写，数字注明出处；没有公开数据的地方用推算，并写明假设。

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

五篇用同一种记录。每走一步写一行：看到了什么，因此排除哪一层，下一步看哪里。下面用 SysOM-AI 论文里的案例 2 示范：8 个 rank 的通信组里，rank 4 每次集合通信都晚到 0.6 ms。

| 看到什么 | 排除哪一层 | 下一步看哪里 |
|---|---|---|
| 8 个 rank 的 GPU 利用率都是 100% | 什么也不能排除：等待通信时 GPU 也显示忙 | 比较各 rank 的 kernel 耗时 |
| rank 4 和 rank 6 的 kernel 耗时相差不到 1% | GPU 计算 | 网络 |
| 没有丢包，延迟正常 | 网络链路 | 主机：两个 rank 的 CPU 时间花在哪 |
| rank 4 有 1.74% 的 CPU 时间在收网络包的软中断里，rank 6 不到 0.1% | 主机上的其他原因 | 软中断绑在哪个核上 |
| 软中断和 NCCL 通信线程在同一个核上 | | 把网卡中断移到别的核，再测一次 |

Table: 一次跨层排查的记录（案例出自 SysOM-AI 论文 2.2、5.4.2 节，「排除哪一层」一列由本文整理）

论文里，这个问题靠单层工具查了两天，方向是错的；有了跨层数据，从告警到找到根因约 10 分钟。

## 与已有系列的分工

| 已有文章 | 已经讲过 | 本系列接在哪里 |
|---|---|---|
| [《PyTorch 性能优化与调试》](/pytorch-performance-optimization-and-debugging.html) | 单进程的五类瓶颈、profiler 怎么读 | 进程之外：其他 rank、主机、同机的别的任务 |
| [《Kernel 剖析、测试与贡献》](/kernel-profiling-testing-and-contribution.html) | 单个 kernel 的理论时间 | 把下界扩到一步训练、一次请求 |
| [《NCCL 测试、调优与排查 hang》](/nccl-tests-tuning-and-debugging-hangs.html) | 慢、卡、错三棵决策树，都从通信层进入 | 怎样先判断该不该进通信层 |
| [《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html) | 一份 trace 拆成七项损失 | 七项里的一项变大以后，往下追到哪台机器、哪个进程 |
| [《容错与弹性》](/fault-tolerance-and-elastic-training.html) | 慢卡的成因和检测器 | 检测器指出 rank 以后怎样找原因 |
| [《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html) | 渐变慢的四个嫌疑、Flight Recorder、值班手册 | 四个嫌疑都排除以后怎么办；时有时无的问题 |
| [《线上调优》](/tuning-from-symptoms-to-parameters.html) | 从症状找到该调的参数 | 参数都没碰到上限，仍然慢 |
| [《RL 后训练的配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)、[《多模态训练的配置与排障》](/multimodal-training-configuration-and-troubleshooting.html) | 两类负载特有的故障表 | 只引用，不重复 |
| [《调优配置与性能回归》](/tuning-configs-and-performance-regression.html) | 一个 kernel 的回归：噪声判断、`git bisect run` | 整个软件栈一起升级时，先分清是哪个部件 |
| [《可观测与成本》](/ai-platform-observability-cost-and-finops.html) | 四层指标、一个请求的 trace | 指标采上来以后按什么顺序看 |

Table: 已有文章讲过的内容与本系列的分工

## 章节结构与分章导读

### 1. [《诊断方法》](/performance-diagnosis-bounds-and-elimination.html)

> **怎样在打开 profiler 之前就知道差多少、该先看哪一层？**

例子是一张 H100 上的 Llama 3 8B：13 ms 出一个 token，理论下界不到 5 ms。

### 2. [《训练变慢》](/slow-training-from-step-time-to-root-cause.html)

> **一步比预期慢，怎样分清是数据、计算、通信，还是一张慢卡拖住了所有人？**

例子是 SmolLM3 的 384 卡预训练：启动几小时后吞吐反复陡降，前后找到两个原因。

### 3. [《推理变慢》](/slow-inference-from-ttft-and-tpot-to-root-cause.html)

> **没有排队，KV 也有余量，TPOT 却慢了十倍，还能往哪里查？**

例子是 vLLM 的一个公开 issue：8 到 25 个结构化输出请求让 GPU 闲了下来。

### 4. [《卡住与偶发抖动》](/hangs-and-intermittent-stalls.html)

> **等人去看的时候现场已经没了，要事先留下什么，才能找到原因？**

例子有两个：一次被误判为「两个任务崩溃」的 192 卡中断，和上面那个晚到 0.6 ms 的 rank。

### 5. [《性能回归》](/performance-regressions-bisection-and-prevention.html)

> **升级以后变慢，改动有几百个，怎样找到那一个，并且下次提前拦住？**

例子是 vLLM 的一个公开 issue：标题认定是 torch 2.11 的问题，对照实验推翻了它。

## 公开案例

正文只用下表里的公开材料，加上写明假设的推算。

| 来源 | 案例 | 支撑哪一步推理 | 用在 |
|---|---|---|---|
| [vLLM 博客，2024-09](https://vllm.ai/blog/2024-09-05-perf-update) | Llama 3 8B、1 张 H100：HTTP 33%、调度 29%、GPU 38% | 各段加起来要等于总时间 | 01 |
| [SysOM-AI，arXiv 2603.29235](https://arxiv.org/pdf/2603.29235) | 五个生产案例：降频、软中断、文件系统锁、日志、数据 | 跨 rank 对照，跨时间对照 | 01、02、04 |
| [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) | SmolLM3，384 张 H100，吞吐两次陡降 | 列出变了的三件事，逐个排除 | 01、02 |
| [Imbue 70B 基础设施，2024](https://imbue.com/research/70b-infrastructure/) | MFU 曲线的形状与原因对照 | 从曲线形状缩小范围 | 02、04 |
| [MegaScale，NSDI 2024](https://www.usenix.org/system/files/nsdi24-jiang-ziheng.pdf) | 约 0.5% 的机器偏慢；MFU 逐步下降 | 计算时间没变，所以是有人晚到 | 02 |
| [FLARE，NSDI 2026](https://www.usenix.org/system/files/nsdi26-cui.pdf) | 3047 个任务里 135 次变慢；换后端后矩阵形状不对齐 | 单个 kernel 变慢与全部变慢的区别 | 02、04 |
| [EROICA，NSDI 2026](https://arxiv.org/pdf/2506.08528) | 80 个严重问题里 45 个是用户代码；一次改动查了一个月 | 只采 rank 0 会漏；二分的代价 | 02、05 |
| [Greyhound，ATC 2025](https://www.usenix.org/system/files/atc25-wu-tianyuan.pdf) | 计算变慢平均 10 分钟就恢复；GPU 看着慢，其实是 CPU 被抢 | 先测 GPU 本身，再下结论 | 02、04 |
| [ROCm 博客，MaxText 诊断](https://rocm.blogs.amd.com/software-tools-optimization/maxtext-slurm-agentic-diagnosis/README.html) | 192 张卡：四台机器 RDMA 重传；心跳误报 | 用独立的记录检验日志里的结论 | 02、04 |
| [vLLM #49460](https://github.com/vllm-project/vllm/issues/49460) | 容器限 6 核，编译线程池开了 86 个线程 | 排队、KV、抢占都正常，查主机 | 03 |
| [vLLM #63306](https://github.com/vllm-project/vllm/pull/63306)、[#65300](https://github.com/vllm-project/vllm/pull/65300) | Python 垃圾回收让每个 rank 停几十毫秒 | 抖动的周期和幅度 | 04 |
| [Flight Recorder 博客，Meta](https://pytorch.org/blog/flight-recorder-a-new-lens-for-understanding-nccl-watchdog-timeouts/) | 超过 60% 的 NCCL 超时来自 CPU 侧 | 报超时的一方往往不是原因 | 04 |
| [vLLM #52630](https://github.com/vllm-project/vllm/issues/52630) | 升级后吞吐降约 20%，torch 被排除 | 一次只换一个变量 | 05 |
| [FBDetect，SOSP 2024](https://tangchq74.github.io/FBDetect-SOSP24.pdf) | 线上检出 0.005% 的回归 | 能检出多小的退化取决于样本量 | 05 |

Table: 公开案例与它们支撑的推理

## 前置要求与版本

- **前置**：[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)和[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)至少读过一个；知道 trace 里的 CPU、GPU 时间线怎样看。
- **版本**：PyTorch 2.16.0、vLLM v0.36.0、NCCL 2.32.7、Megatron Core v0.21.0、torchtitan v0.5.0、dcgm-exporter 4.10.0、py-spy 0.4.4。案例保留事发时的版本。
- **硬件**：理论上限按 H100 SXM 算，显存带宽 3.35 TB/s，BF16 算力 989 TFLOPS。
