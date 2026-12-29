---
layout: post
series: training-data-engineering
title: "训练数据工程（01）：CPU 与 GPU 混合的数据流水线——以 Ray Data 为例"
subtitle: "CPU-GPU Data Pipelines, with Ray Data as the Example"
date: 2026-10-12 21:10:00
tags: [Data Pipeline, Ray, Ray Data, GPU, AI, AI-Infra]
catalog: true
---

> 这是大纲草稿：只有引言、核心问题、主线图、章节表与大纲附注，正文等大纲确认后再写。

正文抽取、语言识别、规则过滤是 CPU 活，一个核每秒处理几十到几百个网页；打分模型是 GPU 活，一张 H100 每秒能给上千篇文档打分。两段接在一条流水线里，按 Spark 那样一段跑完、把中间结果全部写下来再跑下一段，GPU 要等 CPU 把几十 TiB 的网页全部抽完才开工；两段同时跑，又要决定各给多少资源，CPU 段跑得快了中间结果堆在内存里，跑得慢了 GPU 空等。

> **CC-MAIN-2024-10 的 9 万个 WARC 文件（压缩后 90.36 TiB）要先在 CPU 上抽正文、识别语言、过规则，再在 GPU 上过打分模型。两段的每秒处理量差几个量级，在 4 台 8 卡 H100 加一组 CPU 节点上，怎样分配 CPU 核和 GPU，才能让 GPU 不空等、中间结果又不撑爆内存？跑了十几个小时后一台节点挂了，要从头重跑吗？**

## 一、总览

本篇跟着一批网页走过这条流水线：第二章先给每一段算吞吐，看清两类资源差多少；第三到五章讲 Ray Data 怎样让各段同时跑起来，block 怎样在段与段之间流动、CPU 段与 GPU 段各用什么进程跑、中间结果怎样被限住；第六章用各段吞吐算出资源配比；第七章讲坏了以后从哪里接着跑；第八章讲什么样的作业不适合这样跑。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一批网页走过 CPU 段与 GPU 段，流水线怎样跑起来、配多少资源、坏了怎样接着跑
flowchart TB
    C2["<b>两类资源的吞吐（第二章）</b><br/>• 抽取、语言识别、规则：每核每秒几十到几百页<br/>• GPU 打分：每卡每秒上千篇<br/>• 一段跑完再跑下一段，GPU 要等多久"]
    subgraph RUN["一条流水线怎样跑起来（第三至五章）"]
        direction TB
        C3["<b>block 与流式执行（第三章）</b><br/>• Dataset、block、逻辑计划与物理算子<br/>• 各段同时跑，block 在对象存储里流动"]
        C4["<b>CPU 段与 GPU 段怎样放（第四章）</b><br/>• 无状态的段用 Task，模型段用 Actor 池<br/>• num_gpus、batch_size、Actor 池扩缩"]
        C5["<b>背压：中间结果不撑爆内存（第五章）</b><br/>• 每段的资源与对象存储预算<br/>• 三条背压规则，溢写到磁盘与 OOM"]
        C3 -->|"每段要在进程里跑"| C4
        C4 -->|"上游比下游快"| C5
    end
    C6["<b>资源配比（第六章）</b><br/>• 由各段吞吐算 CPU 核与 GPU 的比例<br/>• 从运行统计找瓶颈段"]
    C7["<b>坏了以后（第七章）</b><br/>• 丢失的 block 按血缘重算<br/>• 作业级 checkpoint：按行 ID 跳过已写出的<br/>• 坏样本：容忍多少个失败的 block"]
    C8["<b>什么时候不这样跑（第八章）</b><br/>• 要看全部数据的作业：去重、全局排序<br/>• 与 Spark、datatrove、NeMo Curator 执行器的对照"]
    C2 -->|"两段必须同时跑"| C3
    C5 -->|"不爆内存之后，配多少资源"| C6
    C6 -->|"十几个小时的作业会坏"| C7
    C7 -->|"流式执行的边界"| C8
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef run fill:#e3f2fd,stroke:#1565c0;
    classDef ops fill:#fff3e0,stroke:#ef6c00;
    class C2,C8 base;
    class C3,C4,C5 run;
    class C6,C7 ops;
```

**说明**：

- **两类资源的吞吐**：用公开的每核抽取速度与 GPU 推理速度给 CC-MAIN-2024-10 每一段算吞吐和总时间，算出两段差几个量级，以及「一段跑完再跑下一段」时 GPU 要空等多久（第二章）。
- **block 与流式执行**：Ray Data 的数据单位 block（Arrow 表，默认 1–128 MiB）、从逻辑计划到物理算子、流式执行器怎样让各段同时跑（第三章）。
- **CPU 段与 GPU 段怎样放**：抽取这类无状态的段用 Task；模型段用 Actor 池，模型只加载一次；GPU 段的 batch 大小与 Actor 池的扩缩（第四章）。
- **背压**：每段分到多少资源与对象存储预算，三条背压规则各管什么，溢写到磁盘和 OOM 各是什么样子（第五章）。
- **资源配比**：由各段吞吐算出 CPU 核与 GPU 的比例，从运行统计里找出瓶颈段（第六章）。
- **坏了以后**：丢失的 block 按血缘重算、作业级 checkpoint 按行 ID 跳过已写出的、坏样本的容忍数（第七章）。
- **什么时候不这样跑**：要看全部数据的作业为什么不适合流式执行，以及其他执行引擎的对照（第八章）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 | CC-MAIN-2024-10 走到哪一步 |
|---|---|---|---|
| 二 | 两类资源的吞吐 | 流水线的五段：读 WARC、抽正文、语言识别、规则过滤、GPU 打分<br/>每段的每核或每卡吞吐（公开数字与假设）<br/>分阶段物化与流式执行的时间线对比 | 算出 9 万个 WARC 文件过完五段要多少核·小时、GPU 小时 |
| 三 | block 与流式执行 | Dataset 与 block：Arrow 表、1–128 MiB、超过 192 MiB 拆分<br/>逻辑计划、算子融合、物理算子<br/>流式执行器的调度循环<br/>block 住在对象存储里（Ray 对象存储链到 RL 系列） | 一个 WARC 文件变成几个 block、在哪台节点上 |
| 四 | CPU 段与 GPU 段怎样放 | `map_batches` 的两种计算方式：Task 池与 Actor 池<br/>`num_cpus` / `num_gpus`、分数 GPU<br/>GPU 段的 batch 大小与在途任务数<br/>Actor 池的扩缩条件 | 抽取段几百个 Task、打分段 32 个 Actor |
| 五 | 背压 | `ResourceManager` 给每段分资源与对象存储预算<br/>三条背压规则：并发上限、资源预算、下游消化能力<br/>对象存储溢写到磁盘、Ray 的 OOM kill、节点死亡 | 抽取段跑得比打分快时，积压的 block 停在哪里 |
| 六 | 资源配比 | 按吞吐算各段要几个核、几张卡<br/>CPU 节点与 GPU 节点上 CPU 的分工<br/>运行统计与看板：每段的输入队列、在途任务、被背压的时间 | 4 台 GPU 节点要配多少 CPU 核 |
| 七 | 坏了以后 | Ray Core 的对象重建与 Ray Data 自己的血缘重算（2.61.0 实验性）<br/>作业级 checkpoint：`id_column` 与按 Parquet 位置生成的行 ID，至少一次<br/>坏样本：`max_errored_blocks` | 第 14 小时一台节点挂了，哪些 block 重算、哪些跳过 |
| 八 | 什么时候不这样跑 | 全局操作：去重、全局排序、按键 shuffle<br/>Spark、datatrove、NeMo Curator 的三种执行器（Xenna、Ray Data、Actor 池） | 去重为什么单独成一篇 |
| 九、十 | 小结与自测 | 要点、落地顺序、自测题 | |

Table: 本文的章节安排

## 大纲附注（写正文时删除）

### 与已有文章的分工

- **已讲过**：
  - Ray 的 Task、Actor、ObjectRef、对象存储（Plasma）、对象所有权与回收：RL 系列《Kubernetes 上的 Ray》第三、四章。本篇第三章只用一两句话复述并链接。
  - 管线每一步的目的、规则阈值、15T 的 CPU 账（抽取约 69 万核·小时）：《预训练数据工程》第二、三章与第六章第 3 节。本篇第二章引用这些数字，不重讲规则。
  - Ray Data 在 Ray 生态里的位置与「离线处理一批记录交给 Ray Data」：《Kubernetes 上的 Ray》第二章第 2 节，一句话。
- **本篇接在哪里**：从「规则定好了」开始，讲这些步骤和 GPU 段怎样在同一个集群上同时跑。

### 贯穿的例子

- CC-MAIN-2024-10：9 万个 WARC 文件、90.36 TiB（压缩）。FineWeb 对它的最终产出：2.76 亿篇、2126 亿 GPT-2 token。
- 集群（设定）：4 台 8×H100 80 GB 节点（与 NeMo Curator 公开的 1–4 节点基准同量级）加一组 CPU 节点；CPU 节点数由第六章算出。
- 打分模型：FineWeb-Edu 分类器（`HuggingFaceFW/fineweb-edu-classifier`，第二篇细讲），本篇只当作一个 GPU 段。

### 关键资料与版本

- Ray 2.61.0：`doc/source/data/internals.md`（block 大小、shuffle、内存模型）、`key-concepts.md`、`how-to-avoid-ooms.md`、`fault-tolerance.md`（2.61 起的血缘重算）、`execution-configurations.md`（作业级 checkpoint、`max_errored_blocks`）、`benchmark.md`（Ray Data 2.50 与 Daft 0.6.2 的对照，注明是 Ray 自己的基准）。
- 源码：`python/ray/data/_internal/execution/streaming_executor.py`、`resource_manager.py`、`backpressure_policy/`（默认启用 `ConcurrencyCapBackpressurePolicy`、`ResourceBudgetBackpressurePolicy`、`DownstreamCapacityBackpressurePolicy`）、`operators/actor_pool_map_operator.py`、`checkpoint/`。
- datatrove v0.11.0 的 `examples/fineweb.py`（FineWeb 原管线，CPU，按文件分任务），作对照。

### 没核实到的

- 抽取（trafilatura）每核每秒页数：《预训练数据工程》第六章用的是假设值 100 页/秒/核；写正文时找 datatrove 或 FineWeb 公开的实际速度，找不到就沿用并写明是假设。
- FineWeb-Edu 分类器在 H100 上的每秒文档数没有公开数字；只能按模型参数量与平均长度推算，写明假设。

### 需要作者定的问题

- 打分作为本篇的 GPU 段讲到什么程度，取决于总纲附注里第 1 个问题的答案。
