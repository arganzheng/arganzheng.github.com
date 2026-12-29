---
layout: post
series: performance-diagnosis
title: "全栈性能诊断（04）：卡住与偶发抖动——留下证据，找到最先停下的那个"
subtitle: "Hangs and Intermittent Stalls: Keeping Evidence and Finding Who Stopped First"
tags: [性能诊断, 可观测, NCCL, AI, AI-Infra]
catalog: true
date: 2027-01-14
---

> 这是大纲草稿：只有引言、核心问题、主线图和章节表，正文等大纲确认后再写。

一个 192 卡的训练任务在第 71 步中断，日志写着：任务 8 和任务 10 停止发送心跳，已经崩溃。可是任务 8 自己的日志里，第 71 步正常做完，随后还记下了自己被判定崩溃的消息。崩溃的进程写不出这样一行。

另一个任务没有中断，只是有一个 rank 每次集合通信都晚到 0.6 ms，时有时无。事后再挂 profiler，已经无法重现。

> **日志可能指错人，现场可能已经没了。要事先留下什么，才能找到最先停下的那个，或者抓到下一次抖动？**

第一个案例出自 AMD 的 [ROCm 博客](https://rocm.blogs.amd.com/software-tools-optimization/maxtext-slurm-agentic-diagnosis/README.html)，第二个出自 [SysOM-AI 论文](https://arxiv.org/pdf/2603.29235)的案例 2。

## 一、总览

卡住和抖动放在一篇，是因为难处相同：去看的时候证据已经没了。所以先讲平时要存什么，再分两种情况。卡住是停下来不动，现场还在，但随时会被超时和重启清掉，要抢时间收集；抖动会自己恢复，要等下一次，并让它自动留下记录。两条路走完，都要回头看第二章：这次缺哪种记录，就把它加进平时的采集。

192 卡的案例严格说不是卡住，而是任务还在跑，却被心跳超时误判为崩溃。用它是因为第四章要讲的正是这件事：超时报出来的对象不一定是原因，要用另一份记录去核对。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先准备证据，再分卡住和抖动两种情况
flowchart TB
    C2["<b>事先存好的证据（第二章）</b><br/>• 哪些东西进程一退出就没了<br/>• 采样间隔要比要找的现象短<br/>• 各台机器的时间要对得上"]
    subgraph HANG["卡住：现场还在，要赶在重启之前（第三、四章）"]
        direction TB
        C3["<b>收集现场（第三章）</b><br/>• 全部 rank 的调用栈和通信记录<br/>• 在超时和重启之前收齐"]
        C4["<b>找最先停下的那个（第四章）</b><br/>• 报错的一方多半是在等别人<br/>• 用独立的记录检验日志里的结论"]
        C3 -->|"对齐到同一条时间线"| C4
    end
    subgraph JIT["抖动：会自己恢复，要等下一次（第五至七章）"]
        direction TB
        C5["<b>抖动的形状（第五章）</b><br/>• 周期、幅度、影响范围<br/>• 卡越多，越容易碰上"]
        C6["<b>常见来源（第六章）</b><br/>• 垃圾回收、CPU 被抢、中断<br/>• 降频、链路断续"]
        C7["<b>抓到下一次（第七章）</b><br/>• 某一步超时就自动保存现场<br/>• 和同一时刻正常的 rank 比"]
        C5 -->|"形状对得上哪几种来源"| C6
        C6 -->|"还剩两三种分不开"| C7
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
| 四 | 找最先停下的那个 | 各 rank 最后完成的一步和一次通信<br/>全部停在同一次通信里时怎样再往下分<br/>怎样发现日志指错了人 | 192 卡任务：19:21 中断，往前推 900 s 的心跳超时，两台机器一直在约 900 W 下训练<br/>FLARE：读通信 kernel 走到第几步 |
| 五 | 抖动的形状 | 固定周期、随机出现、越来越频繁<br/>一个 rank、一台机器、全体<br/>一个 rank 的小概率怎样变成整个任务的大概率 | Imbue：每 15 秒一次、约每 15 分钟一次、随运行时间加重 |
| 六 | 常见来源 | 垃圾回收：几十到几百毫秒<br/>容器 CPU 配额：周期 100 ms<br/>中断和同机任务、降频、链路断续数秒<br/>每种来源的确认办法 | SGLang：约每 1.5 s 停 100–300 ms<br/>vLLM #63306：每分钟约 13 次<br/>MegaScale：网卡断续 |
| 七 | 抓到下一次 | 按步时间触发，保存全部进程的调用栈<br/>常开的低开销采样<br/>慢的和正常的放在一起比 | 晚到 0.6 ms 的 rank：两天没有找到，有了记录后约 10 分钟 |
| 八、九 | 小结与自测 | 一份事先要打开的采集清单 | |

Table: 本文的章节安排

第五章会算一笔放大的账（假设，不是实测）：每个 rank 平均每 10 分钟停顿一次，一步 5 秒，那么单个 rank 在某一步里停顿的概率不到 1%；512 个 rank 只要有一个停顿，全体都要等，一步受影响的概率就是 1 − (1 − 5/600)^512 ≈ 98.6%。

### 2. 本篇接在哪里

- Flight Recorder 记录什么、怎样分析，见[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html#三hang-排查flight-recorder)；六类 hang 和决策树，见[《NCCL 测试、调优与排查 hang》](/nccl-tests-tuning-and-debugging-hangs.html#六hang-的分类与定位工具)。本篇第三、四章讲它们的输入怎样收齐，以及结论怎样用别的记录检验。
- 重启和恢复，见[《容错与弹性》](/fault-tolerance-and-elastic-training.html#四重启torchrunelastic-agent-与-rendezvous)。
- 抢占和大段 prompt 造成的 ITL 尖峰，见[《线上调优》](/tuning-from-symptoms-to-parameters.html#三从症状定位到限制)；本篇第六章只讲引擎以外的来源。
