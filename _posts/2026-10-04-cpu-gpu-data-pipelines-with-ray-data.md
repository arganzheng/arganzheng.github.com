---
layout: post
series: training-data-engineering
title: "训练数据工程（01）：CPU 与 GPU 混合的数据流水线——以 Ray Data 为例"
subtitle: "CPU-GPU Data Pipelines, with Ray Data as the Example"
tags: [Data Pipeline, Ray, Ray Data, GPU, FineWeb, AI, AI-Infra]
catalog: true
date: 2026-10-04
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 Ray 2.61.0、NeMo Curator v1.4.0、datatrove v0.11.0、Data-Juicer v1.6.4 发布于本文日期之后。

从一份网页快照得到能训练的文本，有两类活：抽正文、识别语言、过规则是 CPU 的活；给文档打教育价值分要跑一个 BERT 模型，是 GPU 的活。两类活接在一条流水线里，要回答几件事：各要多少资源，能不能放进同一个作业，同时跑的时候谁等谁，中间结果放在哪里，跑了一天坏了怎么办。

> **CC-MAIN-2024-10 的 9 万个 WARC 文件要在 CPU 上抽正文、过规则，去重之后再在 GPU 上用 FineWeb-Edu 分类器给 2.76 亿篇文档打分。两段各要多少核·小时、多少 GPU 小时，为什么不放进同一个作业？[^q0] 打分作业里，每张 H100 要配几个 CPU 核才不空等？[^q1] 各段同时跑时，中间结果怎样不撑爆内存？[^q2] 跑到第 14 个小时一台节点挂了，要从头重跑吗？[^q3]**

WARC（Web ARChive）是 Common Crawl 存原始抓取结果的文件格式，一条记录是一次 HTTP 请求或响应，响应里是网页的原始 HTML。CC-MAIN-2024-10 是 Common Crawl 2024 年 2 月 20 日至 3 月 5 日的那次抓取：31.6 亿个网页，压缩后 90.36 TiB，分成 9 万个 WARC 文件。

文中的 Ray Data 机制以 Ray 2.61.0 为准，各段的处理以 datatrove v0.11.0 里 FineWeb 用的代码为准（`examples/fineweb.py`）；第九章对照的另几种执行方式以 NeMo Curator 1.4.0、Daft 0.7.26、Data-Juicer 1.6.4、RAPIDS Accelerator for Apache Spark 26.12.0 为准。吞吐有三种来源，文中逐个注明：公开数字（FineWeb、FineWeb-Edu 的论文与数据卡）、在一颗 2013 年的笔记本 CPU（Intel i7-4770HQ）上实测的单核数字、以及由这两者推算的数字。集群是本系列设定的算例：4 台 8 卡 H100 节点加 16 台 128 核的 CPU 节点。

## 一、总览

本篇先算账，再讲机制：第二章给每一段算吞吐和总量，得出要拆成两个作业；第三到六章讲 Ray Data 怎样让一个作业里的 CPU 段和 GPU 段同时跑起来，按「数据怎样流 → 段跑在什么进程里 → GPU 段内部 → 段与段之间怎样不堆满」的顺序；第七章用前面的数字配资源；第八章讲坏了以后怎样接着跑；第九章讲哪些作业不适合这样跑。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：CC-MAIN-2024-10 的两个作业怎样拆、怎样跑、配多少资源、坏了怎样接着跑
flowchart TB
    C2["<b>两个作业的账（第二章）</b><br/>• 每段多快：一个核每秒抽 20 页，一张卡每秒打 900 篇<br/>• 总量多少：作业一约 5.6 万核·小时，作业二约 85 H100 小时<br/>• 打分放哪：放在去重之后，GPU 少算 44%，每张卡只配 4 个核"]
    subgraph RUN["一个作业怎样跑起来（第三至六章）"]
        direction TB
        C3["<b>block 与流式执行（第三章）</b><br/>• Dataset、block、逻辑计划与物理算子<br/>• 各段同时跑，block 放在对象存储里"]
        C4["<b>CPU 段与 GPU 段的进程（第四章）</b><br/>• 无状态的段用 Task，模型段用 Actor 池<br/>• tokenize 为什么不放进 GPU 的 Actor"]
        C5["<b>GPU 打分段（第五章）</b><br/>• 截断到 512 token、按长度排序<br/>• 几个分类器共用一次读入"]
        C6["<b>背压（第六章）</b><br/>• 对象存储的预算怎样分给各段<br/>• 三条背压规则：输出超过下游在处理的 3 倍且预算过半就挡住<br/>• 溢写与 OOM"]
        C3 -->|"每段要在进程里跑"| C4
        C4 -->|"GPU 段内部怎样跑满"| C5
        C5 -->|"上游比 GPU 段快"| C6
    end
    C7["<b>资源配比（第七章）</b><br/>• 作业一配多少 CPU 节点<br/>• 作业二每张卡配几个核"]
    C8["<b>坏了以后（第八章）</b><br/>• 丢了 block：按血缘重算<br/>• 作业停了：作业一跳过已写出的文件，作业二按行 ID 跳过、两阶段提交不重复写<br/>• 坏文档：容忍多少个失败的 block"]
    C9["<b>什么时候不这样跑（第九章）</b><br/>• 要看全部数据的作业<br/>• 与 datatrove、NeMo Curator、Daft、Data-Juicer、Spark 的对照"]
    C2 -->|"作业里 CPU 段与 GPU 段要同时跑"| C3
    C6 -->|"不堆满之后，配多少资源"| C7
    C7 -->|"一天的作业会坏"| C8
    C8 -->|"流式执行的边界"| C9
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef run fill:#e3f2fd,stroke:#1565c0;
    classDef ops fill:#fff3e0,stroke:#ef6c00;
    class C2,C9 base;
    class C3,C4,C5,C6 run;
    class C7,C8 ops;
```

**说明**：

- **两个作业的账**：先量每一段多快，再乘出作业一（CPU）与作业二（CPU + GPU）各要多少，最后比较打分放在去重之前还是之后（[第二章](#二两个作业的账)）。
- **block 与流式执行**：Ray Data 的数据单位、从代码到物理算子、调度循环怎样让各段同时跑（[第三章](#三block-与流式执行)）。
- **CPU 段与 GPU 段的进程**：Task 池与 Actor 池各适合什么，tokenize 放错地方会让 GPU 空等多少（[第四章](#四cpu-段与-gpu-段的进程)）。
- **GPU 打分段**：分类器的输入怎样截断、怎样组 batch 才少算 padding（[第五章](#五gpu-打分段)）。
- **背压**：对象存储的预算、三条背压规则，以及没挡住时会发生什么（[第六章](#六背压中间结果不撑爆内存)）。
- **资源配比**：把前面的数字换成节点数和核数（[第七章](#七资源配比)）。
- **坏了以后**：丢 block、作业停掉、坏文档三种情况各怎样接着跑（[第八章](#八坏了以后)）。
- **什么时候不这样跑**：去重这类要看全部数据的作业，以及 datatrove、NeMo Curator、Daft、Data-Juicer、Spark 这几种执行方式（[第九章](#九什么时候不这样跑)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 | CC-MAIN-2024-10 走到哪一步 |
|---|---|---|---|
| 二 | 两个作业的账 | FineWeb 的处理顺序<br/>每段多快：单核、单卡吞吐<br/>总量多少：两个作业的核·小时与卡·小时<br/>打分放哪：去重之前还是之后 | 9 万个 WARC → 4.97 亿篇 → 去重 → 2.76 亿篇 → 打分 |
| 三 | block 与流式执行 | Dataset、block、对象存储<br/>逻辑计划、算子融合、物理算子<br/>流式执行器的调度循环 | 作业二变成 3 个物理算子，约 6300 个 block |
| 四 | CPU 段与 GPU 段的进程 | Task 池与 Actor 池<br/>tokenize 放在哪里<br/>Actor 池的扩缩 | 每台 GPU 节点 8 个打分 Actor、几十个 tokenize Task |
| 五 | GPU 打分段 | FineWeb-Edu 分类器<br/>截断、按长度排序、batch 大小<br/>几个分类器共用一次读入 | padding 从 29% 降到 11%（77 篇的实测） |
| 六 | 背压 | 对象存储的大小与 Ray Data 的份额<br/>三条背压规则，第三条在五个时刻的判定<br/>溢写到磁盘与 OOM | 每个算子预留约 67 GB |
| 七 | 资源配比 | 作业一的 CPU 节点数<br/>作业二每张卡的核数<br/>从运行统计找瓶颈段 | 作业一约 22 小时，作业二约 2.7 小时 |
| 八 | 坏了以后 | 血缘重算<br/>作业级 checkpoint 的两阶段提交<br/>坏文档的容忍 | 第 14 小时丢了一台节点 |
| 九 | 什么时候不这样跑 | 要看全部数据的作业<br/>datatrove、NeMo Curator 的三种执行器<br/>Daft、Data-Juicer、Spark 加 RAPIDS | 去重为什么在两个作业之间 |
| 十、十一 | 小结与自测 | 要点、落地顺序、自测题 | |

Table: 本文的章节安排

## 二、两个作业的账

本章先量每一段多快，再乘出两个作业的总量，最后用这些数比较打分放在去重之前还是之后。

### 1. FineWeb 的处理顺序

FineWeb 是 Hugging Face 从 Common Crawl 做出来的英文预训练数据集，FineWeb-Edu 是从里面按教育价值挑出来的子集。datatrove 的 `examples/fineweb.py` 给出了处理一个快照的完整流程（脚本里的例子是 CC-MAIN-2023-50，注释写明每个快照都这样跑）。套到 CC-MAIN-2024-10 上，再接上 FineWeb-Edu 的打分：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：按 fineweb.py 的顺序处理 CC-MAIN-2024-10，再接 FineWeb-Edu 的打分，以及每一步之后剩多少
flowchart TB
    W["<b>WARC 文件</b><br/>• 9 万个，31.6 亿页，压缩后 90.36 TiB"]
    J1["<b>作业一：抽取与规则（只用 CPU）</b><br/>• URL 黑名单 → trafilatura 抽正文 → fastText 语言识别<br/>• Gopher 重复与质量规则 → C4 规则 → FineWeb 规则"]
    D["<b>去重（要看全部数据）</b><br/>• MinHash：14 个桶 × 8 个哈希，5-gram<br/>• 去掉近重复，再替换邮箱、IP 等个人信息"]
    J2["<b>作业二：打分（CPU + GPU）</b><br/>• BERT tokenizer 在 CPU 上<br/>• FineWeb-Edu 分类器在 GPU 上"]
    E["<b>FineWeb-Edu</b><br/>• 分数 ≥ 3：1998 万篇"]
    W -->|"读 WARC"| J1
    J1 -->|"约 4.97 亿篇、3830 亿 token（推算）"| D
    D -->|"2.76 亿篇、2126 亿 token（FineWeb）"| J2
    J2 -->|"按 int_score 过滤"| E
```

**说明**：

- **每条规则留下什么、去掉什么，是算法问题**，在算法地图的[《预训练数据工程》](/pretraining-data-pipeline-dedup-filtering-and-mixture.html)里讲过；本篇只关心它们要多少 CPU。
- **首尾两端是公开数字。**2.76 亿篇（275,924,241 行）和 2126 亿 GPT-2 token 来自 FineWeb 数据卡，1998 万篇（19,983,600 行）来自 FineWeb-Edu 数据卡。
- **去重的输入是推算的。**FineWeb 论文给的是 96 个快照的合计：规则过滤之后 36T token，逐个快照做 MinHash 去重之后 20T。假设 CC-MAIN-2024-10 去重留下的比例也是 20/36，去重前就是 212.6 ÷ (20/36) ≈ 3830 亿 token，按每篇 771 token 折成约 4.97 亿篇。
- **去重把流水线切成两个作业。**去重要拿每篇文档和其他所有文档比，规则过滤没跑完之前没法开始；它的做法在[《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html)里讲。本篇讲去重前后的两个作业。

> [!NOTE] 换成论文的顺序，去重前多三分之一
>
> 4.97 亿篇对应「规则全部在去重之前」。`fineweb.py` 把 C4 与 FineWeb 自家规则也放在去重之前，本系列照这个顺序算，并假设先过这两组规则不改变去重的留存比例。FineWeb 论文写的顺序不同：基础过滤后 36T，去重后 20T，再过这两组规则剩 15T。按论文的顺序，去重前要按 36/15 反推，约 5100 亿 token、6.6 亿篇。

### 2. 每段多快

#### 2.1 作业一的各段：单核实测

从 CC-MAIN-2024-10 第一个 WARC 文件（1.06 GiB）的开头取 16 MB，用 datatrove v0.11.0 里同样的几个类单进程跑一遍，每段的「篇/秒」就是一个核的吞吐。URL 黑名单要另外下载列表，没有跑。

```text
WARC 记录 2817 条，其中 HTML 响应 914 页，读取+解码 1.14 s

段                             输入    留下     耗时 s     篇/秒/核
正文抽取 Trafilatura             914   855   123.33         7
语言识别 LanguageFilter          855   744     7.05       121
GopherRepetitionFilter       744   523    12.54        59
GopherQualityFilter          523   112     8.67        60
C4QualityFilter              112    99     2.55        44
FineWebQualityFilter          99    77     1.74        57
合计（每个 HTML 页）                914    77   155.88         6
抽取占 CPU 时间 79%
写出 77 篇到 survivors.jsonl
```

**说明**：

- **抽取最贵，占 79% 的 CPU 时间。**[trafilatura](# "tip: 一个开源的 Python 网页正文抽取库，FineWeb 用它从 HTML 里取出正文。") 要把整页 HTML 解析成一棵树，再判断哪块是正文；单页中位数约 124 毫秒。规则过滤只是对已经抽出来的文本做分词和计数。
- **这是一颗 2013 年的笔记本 CPU，而且测的时候机器上还有别的负载。**服务器核会快一些，但快多少要实测。另一个依据是 `fineweb.py` 的配置：一个快照开 8000 个单核任务、每个限时 10 小时。假设 CC-MAIN-2024-10 用这套配置也能跑完，就说明整个作业一（抽取加全部规则）每核每秒不低于 31.6 亿 ÷ (8000 × 36000 秒) ≈ 11 页，单算抽取不低于 11 ÷ 0.79 ≈ 14 页。
- **本系列按每核每秒抽 20 页算。**抽取占 79%，作业一合计每页约 1 ÷ 20 ÷ 0.79 = 0.063 核·秒。

#### 2.2 作业二的 GPU 段：从公开总数倒推

FineWeb-Edu 的数据卡写着，给 FineWeb 的 15T token 打分用了 6000 H100 小时。按 token 数等比例折算：

$$
\text{CC-MAIN-2024-10 的打分} = 6000 \times \frac{212.6\text{B}}{15\text{T}} \approx 85\ \text{H100 小时}
$$

2.76 亿篇 ÷ (85 × 3600 秒) ≈ 每卡每秒 900 篇。这是从公开总数倒推的平均数，包含读写、调度和空等，不是单独测的模型吞吐（模型本身能多快，见第五章第 5 节）。

#### 2.3 作业二的 CPU 段：tokenize

分类器的 tokenizer 在 CPU 上跑。同一台笔记本上，单核每秒 tokenize 约 203 篇（截断到 512 token，77 篇）。一张卡每秒打 900 篇，就要 900 ÷ 203 ≈ 4.4 个核在前面 tokenize。

### 3. 总量多少

把每段的速度乘上要处理的量：

| 作业 | 输入 | 输出 | 工作量 | 设定的资源 | 时间 |
|---|---|---|---:|---|---:|
| 作业一 | 9 万个 WARC，31.6 亿页 | 约 4.97 亿篇 Parquet | 约 5.6 万核·小时 | 16 台 × 128 核 + GPU 节点的 448 核 = 2496 核 | 约 22 小时 |
| 作业二 | 2.76 亿篇 Parquet | 2.76 亿篇带分数的 Parquet | 约 85 H100 小时 + 约 380 核·小时 | 32 张 H100 + 每张卡约 4 个核 | 约 2.7 小时 |

Table: 两个作业的工作量与时间（推算）

**说明**：

- **作业一**：31.6 亿页 × 0.063 核·秒 ≈ 5.6 万核·小时，除以 2496 个核约 22 小时。作业二的 380 核·小时是 2.76 亿篇 ÷ 每核每秒 203 篇。
- **两个比值要乘起来看。**一张卡每秒打 900 篇，是一个核每秒抽 20 页的 45 倍；可 CPU 要处理 31.6 亿页，是 GPU 处理的 2.76 亿篇的 11.5 倍。只算抽取，CPU 的核·小时约是 GPU 卡·小时的 45 × 11.5 ≈ 520 倍：一张卡的吞吐高，抵不过 CPU 要处理的量大。
- **作业一的时间对抽取速度很敏感。**按 FineWeb 配置的下限算，整个作业一（抽取加规则）每核每秒 11 页，约 8.0 万核·小时、32 小时；若换成更快的抽取器、每核每秒能抽 100 页，约 8 小时：规则过滤每页约 0.013 核·秒，不会跟着变快，这时它占了一半以上。

### 4. 打分放哪

#### 4.1 去重之前还是之后

FineWeb-Edu 是先去重、再打分。也可以反过来：规则过滤之后紧接着打分，一个作业从 WARC 一直跑到分数，去重放到最后、只对留下的高分文档做。两种顺序的代价不同：

| 对比项 | 先去重、再打分（本系列） | 先打分、再去重 |
|---|---|---|
| 打分的输入 | 2.76 亿篇、2126 亿 token | 约 4.97 亿篇、3830 亿 token |
| GPU 时间 | 约 85 H100 小时 | 约 153 H100 小时（是 1.8 倍，多约 80%） |
| 作业数 | 两个，中间写一次约 1 TB 的 Parquet | 一个，从 WARC 直接到分数 |
| 去重的范围 | 全部 4.97 亿篇 | 只在高分文档之间，结果和 FineWeb-Edu 不同 |
| 每张卡要配的 CPU 核 | 约 4（只有 tokenize） | 约 287（抽取也在同一个作业里） |

Table: 打分放在去重之前与之后的代价

#### 4.2 放进一个作业，每张卡要配 287 个核

同一个作业里，GPU 每打一篇分，上游要先抽 31.6 亿 ÷ 4.97 亿 ≈ 6.36 页。一张卡每秒打 900 篇，上游就要每秒抽 6.36 × 900 ≈ 5730 页，按每核每秒 20 页要 287 个核。32 张卡要约 9200 个核，相当于 82 台 GPU 节点的全部 CPU。

**说明**：

- **放在一个作业里，GPU 几乎一直在等。**只用 4 台 GPU 节点自带的 448 个核，光抽取就要跑 98 小时（加上规则过滤约 124 小时，见第七章）。打分总共只需要 153 H100 小时，摊到这 98 小时里平均 1.6 张卡就够，32 张卡有 95% 的时间空着。
- **两个作业可以各用各的资源。**作业一只用 CPU，可以放在 CPU 节点上跑一天，GPU 节点同时做别的事；作业二几个小时就跑完。

本系列网页这条线都采用 FineWeb 的顺序：作业一产出约 4.97 亿篇，《用 GPU 去重》把它们去到 2.76 亿篇，作业二给 2.76 亿篇打分、留下 1998 万篇高分文档。

## 三、block 与流式执行

### 1. Dataset、block 与对象存储

Ray Data 是 Ray 上的数据处理库。写代码时面对的是 `Dataset`：一串变换（读、`map_batches`、`filter`、写），调用时并不执行，到写出或迭代时才真正跑。

执行时数据被切成 **block**。一个 block 是一张 [Arrow](# "tip: Apache Arrow，一种按列存放的内存表格式，各进程可以不经反序列化直接读同一块内存。") 表（几千到几万行），默认目标大小在 1 MiB 到 128 MiB 之间；一个任务产出的 block 超过 128 MiB 的 1.5 倍（192 MiB）就会被切开（`ray/data/context.py` 里的 `DEFAULT_TARGET_MAX_BLOCK_SIZE` 与 `MAX_SAFE_BLOCK_SIZE_FACTOR`）。

block 不在 driver 进程（运行用户脚本、负责调度的那个进程）里，而是放在每台节点的 **Ray 对象存储**里：一块各进程共享的内存，任务把产出的 block 写进去，下游任务按引用（`ObjectRef`）读出来，同一台节点上不用拷贝。对象存储、`ObjectRef` 和所有权在 RL 系列的[《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html)里讲过，这里只用到两点：每台节点的对象存储默认是内存的 30%，上限 200 GB（`ray/_private/ray_constants.py`）；放不下时会溢写到本地磁盘。

作业二的输入算一下：2126 亿 token 按每 token 4 字节算约 850 GB 文本，每篇约 3.1 KB，一个 128 MiB 的 block 约 4.4 万篇，全部约 6300 个 block。

### 2. 作业一：一个 WARC 文件一个任务

Ray Data 没有读 WARC 的数据源。作业一的写法是把 9 万个文件路径当成 9 万行，每行交给一个 Actor：读这个 WARC、抽取、过规则，把留下的文档写成一个同名的 Parquet 文件，只返回一行统计：

```python title="作业一：一个 WARC 文件写出一个同名的 Parquet 文件"
import io
import pyarrow as pa
import pyarrow.parquet as pq
import ray
from warcio.archiveiterator import ArchiveIterator
from datatrove.data import Document
from datatrove.pipeline.extractors import Trafilatura
from datatrove.pipeline.filters import (
    LanguageFilter, GopherRepetitionFilter, GopherQualityFilter)
from datatrove.pipeline.filters.base_filter import get_filter_result
from datatrove.pipeline.readers.warc import process_record

OUT = "s3://bucket/cc-main-2024-10/stage1/"
SCHEMA = pa.schema([(c, pa.string()) for c in ("id", "url", "text", "warc")])

def out_name(path):   # …/CC-MAIN-…-00000.warc.gz → CC-MAIN-…-00000.parquet
    return path.rsplit("/", 1)[-1].replace(".warc.gz", ".parquet")

class Extract:
    def __init__(self):
        self.extractor = Trafilatura(favour_precision=True)
        # 省略了后面的 C4、FineWeb 规则
        self.filters = [LanguageFilter(), GopherRepetitionFilter(),
                        GopherQualityFilter()]

    def __call__(self, row):
        out = []
        # open_s3、list_s3：自己封装的对象存储读写与列目录
        with open_s3(row["path"], "rb") as f:
            for rec in ArchiveIterator(f):
                d = process_record(rec)
                if d is None:
                    continue
                text = self.extractor.extract(d["text"])
                if not text:
                    continue
                doc = Document(text=text, id=d["id"], metadata={"url": d["url"]})
                # Gopher 过滤器拒绝时返回 (False, 原因)，要取第一个元素
                if all(get_filter_result(f.filter(doc))[0]
                       for f in self.filters):
                    out.append({"id": doc.id, "url": d["url"],
                                "text": text, "warc": row["path"]})
        buf = io.BytesIO()                       # 先在内存里写成完整的 Parquet
        pq.write_table(pa.Table.from_pylist(out, schema=SCHEMA), buf)
        with open_s3(OUT + out_name(row["path"]), "wb") as f:
            f.write(buf.getvalue())              # 再一次上传
        return {"warc": row["path"], "kept": len(out)}

done = set(list_s3(OUT))                         # 上次已经写出的文件名
todo = [p for p in warc_paths if out_name(p) not in done]   # 第一次跑是 9 万个
paths = ray.data.from_items([{"path": p} for p in todo],
                            override_num_blocks=len(todo))
stats = paths.map(Extract, num_cpus=1,
                  compute=ray.data.ActorPoolStrategy(size=2496))
print(stats.sum("kept"))                         # 触发执行，得到留下的总篇数
```

**说明**：

- **一行（一个 WARC 文件）由一个任务处理到底。**一个文件约 35,000 页，抽取加规则约 37 分钟。留下的文档按 4.97 亿 ÷ 9 万算，平均约 5500 篇、约 17 MB 文本。上一节 914 页留下 77 篇，照这个比例推只有约 3000 篇：那是一个文件开头的 16 MB，样本太小，只用来量吞吐，不用来推篇数。
- **`override_num_blocks` 不能省。**一个 block 交给一个任务。不写时，`from_items` 按「可用 CPU 数的 2 倍」切块（`_autodetect_parallelism`），2496 个核约 4992 块，一块里有 18 个文件，一个任务要连着跑约 11 小时。
- **文档不经过 Ray 的对象存储。**每个 Actor 自己把结果写到对象存储（S3），回到 Ray 的只有一行统计。文件名来自 WARC 的文件名，同一个文件重跑只会覆盖，不会多出一份；S3 上传完成之前看不到这个文件，所以「文件在」就等于「这个 WARC 做完了」。
- **任务的粒度就是文件。**这决定了后面两件事：坏了以后重算的单位是一个文件（第八章）；最后几个文件跑得慢时，整个作业要等它们（9 万个文件分给 2496 个核，每个核约 36 个，尾部只差一个文件的时间）。
- **`Extract` 是一个类。**Ray Data 会为它起一组 Actor，每个 Actor 只在 `__init__` 里加载一次 fastText 模型（126 MB）和分词器，而不是每个文件加载一次。这里的 Actor 只用 CPU（第四章）。

作业二的输入是 Parquet，可以直接用 `ray.data.read_parquet`：

```python title="作业二：读 Parquet、tokenize、GPU 打分、写出"
ds = ray.data.read_parquet("s3://bucket/cc-main-2024-10/dedup/")  # 2.76 亿行
# CPU：BERT tokenizer
ds = ds.map_batches(tokenize, batch_size=1024, num_cpus=1)
# GPU：一个 Actor 一张卡
ds = ds.map_batches(EduClassifier, batch_size=1024, num_gpus=1,
                    compute=ray.data.ActorPoolStrategy(size=32))
ds.write_parquet("s3://bucket/cc-main-2024-10/scored/")
```

`tokenize` 和 `EduClassifier` 的写法在第五章。

### 3. 从代码到物理算子

上面四行代码生成一个**逻辑计划**：Read → MapBatches(tokenize) → MapBatches(EduClassifier) → Write。执行前，规划器把它变成**物理算子**，并把能合在一个任务里跑的相邻算子**融合**起来，省掉中间 block 进出对象存储：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 620}}}%%
%% 图：作业二从逻辑计划到物理算子：读入与 tokenize 融合，打分和写出各自单独成算子
flowchart TB
    L["<b>逻辑计划</b><br/>• ReadParquet → MapBatches(tokenize) → MapBatches(EduClassifier) → Write"]
    subgraph P["物理算子"]
        direction TB
        P1["<b>① ReadParquet->MapBatches(tokenize)</b><br/>• TaskPoolMapOperator，每个任务 1 个 CPU"]
        P2["<b>② MapBatches(EduClassifier)</b><br/>• ActorPoolMapOperator，每个 Actor 1 张 GPU"]
        P3["<b>③ Write</b><br/>• TaskPoolMapOperator"]
        P1 -->|"token 化后的 block"| P2
        P2 -->|"带分数的 block"| P3
    end
    L -->|"规划、融合"| P1
```

**说明**：融合规则在 `ray/data/_internal/logical/rules/operator_fusion.py`，作业二用到其中三条。

- **Task 接 Task、资源参数相同就融合。**读入和 tokenize 都是 1 个 CPU 的任务，合成算子 ①：一个任务读一个 Parquet 片段、直接 tokenize，文本 block 不进对象存储。
- **资源参数不同就不融合。**tokenize 要 1 个 CPU，打分要 1 张 GPU，所以 ① 和 ② 分开，中间的 block 要经过对象存储。这正是 CPU 段与 GPU 段能各自调度的前提。
- **Actor 后面的 Task 不融合。**目前只支持上游是 Task 的融合，所以写出单独成算子 ③。

融合以后，读入的文本不单独成 block：一个读任务读出 4.4 万篇，按 `batch_size=1024` 一批批交给 `tokenize`，tokenize 的输出才攒成 block。token 化之后的数据比原文大：第五章的 `tokenize` 把每篇补齐到 512 个 int64，约 4 KB，原文 3.1 KB 也还在，每篇约 7.2 KB。4.4 万篇合计约 317 MB，算子 ① 交出的就不止一个 block：

![一个读任务读出的 4.4 万篇，tokenize 之前与之后各交出几个 block](/img/in-post/cpu-gpu-data-pipelines-with-ray-data-block-reshape.svg)

**说明**：

- **输出缓冲每进一批看一次大小**（`ray/data/_internal/output_buffer.py` 的 `BlockOutputBuffer`）：估计超过 128 MiB 就把攒下的批交出去，成为一个 block。第 19 批进来时约 134 MiB，前 19 批成为 block 1；接着 19 批成为 block 2；最后剩 5 批，任务结束时交出，成为 block 3。
- **192 MiB 是再切一刀的门槛。**攒下的数据达到 128 MiB 的 1.5 倍以上，才按行切成 128 MiB 一块，剩下的留到下一个 block；一批只有 7.4 MB，到不了，所以 block 的边界都落在批与批之间。`batch_size` 很大、一批就超过 192 MiB 时，才会看到这一刀。
- **不 tokenize 时只有 1 个 block**：43 批合计约 130 MiB，攒到最后一批才超过 128 MiB。作业二里 ① 交给对象存储的数据约是原文的 2.3 倍（7.2 KB ÷ 3.1 KB），第六章的预算要按 token 化之后的大小算。

### 4. 流式执行器的调度循环

融合之后，三个算子交给**流式执行器**（`StreamingExecutor`）。它不等上一段全部跑完，而是在一个循环里不停地挑一个算子、给它提交一个任务：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：StreamingExecutor 的调度循环：每一轮挑一个可以运行的算子提交任务
flowchart TB
    A["<b>收集完成的任务</b><br/>• 产出的 block 放进该算子的输出队列<br/>• 输出队列交给下游算子作为输入"]
    B["<b>更新资源用量</b><br/>• ResourceManager 统计各算子的资源用量<br/>• 包括 CPU、GPU 与对象存储"]
    C{"有算子可以提交新任务吗？<br/>（输入非空、资源够、背压规则都放行）"}
    D["<b>挑一个算子</b><br/>• 不可限流的优先<br/>• 再挑对象存储用得最少的"]
    E["<b>提交一个任务</b><br/>• Task 池：起一个 Ray Task<br/>• Actor 池：交给一个空闲的 Actor"]
    W["等任意一个任务完成"]
    A -->|"每一轮"| B
    B --> C
    C -->|"有"| D
    D --> E
    E -->|"再看一次"| C
    C -->|"没有"| W
    W -->|"有任务完成"| A
```

**说明**：

- **排序规则只有两项。**`DefaultRanker`（`ray/data/_internal/execution/ranker.py`）给每个候选算子一个二元组：是否允许限流、它占用的对象存储字节数，取最小的。占用少的先跑，下游就能把上游堆着的 block 消化掉。
- **「能不能提交」由背压规则决定**，这是第六章的内容。
- **和分阶段执行比。**分阶段执行是先把 2.76 亿篇全部 tokenize 完、写出来，再起 GPU 打分。tokenize 用 142 个核约 2.7 小时，这 2.7 小时里 32 张卡全空着；流式执行下 tokenize 与打分同时进行，总时间接近两者中较慢的那个。

## 四、CPU 段与 GPU 段的进程

### 1. Task 池与 Actor 池

`map_batches` 的函数在什么进程里跑，取决于传进去的是函数还是类：

| 对比项 | Task 池（传函数） | Actor 池（传类） |
|---|---|---|
| 进程 | 每个 block 起一个 Ray Task，用完即走 | 一组常驻的 Actor 进程，`__init__` 只跑一次 |
| 适合 | 无状态的变换：规则过滤、tokenize、格式转换 | 要先加载东西的变换：模型、词表、大的查找表 |
| 并发数 | 默认按可用 CPU 和输入 block 数；`compute=TaskPoolStrategy(size=n)` 设上限（`concurrency` 参数自 2.51 起已废弃） | `ActorPoolStrategy(size=n)` 固定 n 个，或 `min_size` / `max_size` 自动扩缩 |
| GPU | 可以，但每个任务都要重新加载模型 | 每个 Actor 设 `num_gpus=1`，模型一直留在显存里 |
| 在途任务 | 一个任务一个 block | 每个 Actor 默认同时排 2 个任务：一个在算，一个在取输入 |

Table: map_batches 的两种计算方式

在途任务数 2 来自 `DEFAULT_ACTOR_MAX_TASKS_IN_FLIGHT_TO_MAX_CONCURRENCY_FACTOR = 2`（每个 Actor 并发 1 × 2）：Actor 算当前这个 block 时，下一个 block 已经在往它那里传，GPU 不用等数据到。

### 2. tokenize 为什么不放进 GPU 的 Actor

把 tokenize 写进 `EduClassifier.__call__` 也能跑，代码还少一段。但这样一来，一张卡只配了一个 Actor、一个 CPU 核：

- 这个核每秒只能 tokenize 约 203 篇（第二章的实测）；
- GPU 每秒能打约 900 篇，却只拿到 203 篇，利用率不到四分之一。

拆成两个算子后，tokenize 跑在 Task 池里，数量按需要调，每张卡配约 900 ÷ 203 ≈ 4.4 个核；一台 8 卡节点约 36 个核，节点自带的 112 个核够用，不需要额外的 CPU 节点。

把作业二放在一台 GPU 节点上看，进程和对象存储里的 block 是这样的：

![作业二在一台 GPU 节点上运行时的进程和对象存储](/img/in-post/cpu-gpu-data-pipelines-with-ray-data-node-runtime.svg)

**说明**：

- **CPU 段与 GPU 段是不同的进程，通过对象存储交接。**算子 ① 的 Task 把 token 化后的 block 写进本节点的对象存储，算子 ② 的 Actor 从那里取；同一台节点上只传引用，不拷贝。
- **每个 Actor 手里有两个 block。**一个正在 GPU 上算，一个排在它后面，对应「在途任务 2」。
- **对象存储里排着的 block 有上限。**排多少由第六章的预算决定。

### 3. Actor 池的大小与扩缩

GPU 段有两种配法：

1. **固定大小**：`ActorPoolStrategy(size=32)`，32 张卡各一个 Actor，作业一开始就全部占住。作业二只有 2.7 小时、整个集群专门跑它时，这样最简单。
2. **自动扩缩**：`ActorPoolStrategy(min_size=8, max_size=32)`。Ray Data 用「在途任务数 ÷ (Actor 并发 × Actor 数)」算池子的利用率，高于 1.75 就加 Actor，低于 0.5 就减（`context.py` 里的两个默认阈值）。因为每个 Actor 允许排 2 个任务，利用率可以超过 1；到 1.75 说明大部分 Actor 后面都排着下一个 block，再加 Actor 才有用。

自动扩缩适合 GPU 与别的作业共用的时候：上游供不上时 Actor 会退回去，卡可以让给别人。代价是加一个 Actor 要重新加载模型；分类器只有 1.1 亿参数，加载很快，换成生成模型就要考虑这个时间了。

## 五、GPU 打分段

### 1. FineWeb-Edu 分类器

FineWeb-Edu 的打分模型 `HuggingFaceFW/fineweb-edu-classifier` 是一个 BERT 结构的回归模型：12 层、隐藏维度 768、约 1.1 亿参数，从 Snowflake 的 `snowflake-arctic-embed-m` 微调而来，最长输入 512 个 token。它对一篇文档输出一个 0 到 5 之间的分数，四舍五入成 `int_score`，FineWeb-Edu 留下 `int_score ≥ 3` 的。训练标签是 Llama-3-70B-Instruct 给 45 万篇网页打的分。

在第二章那 77 篇上跑一遍，分数分布是：

```text
int_score 分布： {0: 12, 1: 41, 2: 17, 3: 6, 4: 1, 5: 0} ；≥3 的 7 篇
```

77 篇里留下 7 篇，约 9%；FineWeb-Edu 在整个快照上是 1998 万 ÷ 2.76 亿 ≈ 7.2%。

### 2. 截断到 512 token

模型只看前 512 个 token，再长的文档也只算 512 个。这有两个后果：

- **每篇的计算量有上限。**77 篇里有 35 篇被截断，平均每篇 363 个 token。长文档多的数据集，算力按篇数算比按 token 数算更准。
- **tokenize 也可以先截断。**一篇 10 万字符的文档，只需要前几千个字符就能凑够 512 个 token。NeMo Curator 的 tokenizer 阶段有 `max_chars` 参数，在 tokenize 前先切掉字符串尾部，省的是 CPU。

### 3. 按长度排序再组 batch

一个 batch 里的序列要补齐到同样长，短的用 padding 填满，padding 也要算。按原顺序组 batch，长短混在一起，padding 很多；先按长度排序再组，相邻的长度接近，padding 就少。用 77 篇里第 3 到第 10 篇、batch 大小 4 说明：

![按原顺序与按长度排序组 batch 时，模型要算的 token 数](/img/in-post/cpu-gpu-data-pipelines-with-ray-data-sort-by-length.svg)

**说明**：橙色的 4 篇（115、156、46、174 个 token）是这 8 篇里最短的。

- **按原顺序**，它们分在两个 batch 里，各自和 512 的长文档挤在一起，都要补到 512：两个 batch 共算 4 × 512 × 2 = 4096 个位置，真实 token 只有 2539 个，padding 占 38%。
- **按长度排序后**，这 4 篇进了同一个 batch，补到 174：174 × 4 + 512 × 4 = 2744 个位置，padding 降到 7%。

全部 77 篇、batch 大小 16 时，padding 从 29% 降到 11%，模型要算的位置从 39,424 个降到 31,456 个，少了约 20%：

```text
batch=16：真实 token 27967；原顺序要算 39424（padding 占 29%）；按长度排序后要算 31456（padding 占 11%）
```

**排序的范围是一个 block，不是整个数据集。**全局排序要先看到全部 2.76 亿篇，那就不是流式的了。NeMo Curator v1.4.0 的做法（`stages/text/models/tokenizer.py` 与 `model.py`）：

1. tokenizer 阶段在一个 block 内按 token 数排序，同时记下每篇原来的位置；
2. 模型阶段每次取 `model_inference_batch_size`（默认 256）篇，把这一批截到其中最长的那篇的长度再算；
3. 算完按记下的位置把分数放回原来的顺序。

在 Ray Data 里照着写，分成 CPU 与 GPU 两段：

```python title="tokenize（CPU，Task 池）与 EduClassifier（GPU，Actor 池）"
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "HuggingFaceFW/fineweb-edu-classifier"
TOK = AutoTokenizer.from_pretrained(MODEL)

def tokenize(batch):
    texts = [t[:20000] for t in batch["text"]]   # 先截字符，省 CPU
    enc = TOK(texts, truncation=True, max_length=512,
              padding="max_length", return_tensors="np")
    batch["input_ids"] = enc["input_ids"]
    batch["n_tokens"] = enc["attention_mask"].sum(axis=1)
    return batch

class EduClassifier:
    def __init__(self):
        m = AutoModelForSequenceClassification.from_pretrained(MODEL)
        self.model = m.cuda().eval()

    def __call__(self, batch, mb=256):
        order = np.argsort(batch["n_tokens"])  # block 内按长度排序
        scores = np.empty(len(order), dtype=np.float32)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(order), mb):
                idx = order[i:i + mb]
                L = int(batch["n_tokens"][idx].max())  # 这一批最长的那篇
                ids = torch.from_numpy(batch["input_ids"][idx, :L]).cuda()
                mask = ids != TOK.pad_token_id
                out = self.model(input_ids=ids, attention_mask=mask)
                scores[idx] = out.logits.squeeze(-1).float().cpu().numpy()
        batch["score"] = scores
        batch["int_score"] = np.clip(np.round(scores), 0, 5).astype(np.int8)
        del batch["input_ids"]                 # 不把 token 写进输出
        return batch
```

`tokenize` 补齐到 512，是为了让一个 block 里的 `input_ids` 成为一个规整的二维数组；GPU 段再按每批的最长长度截短，所以多补的那部分不进模型。

### 4. 几个分类器共用一次读入

FineWeb-Edu 只用了一个分类器，实际的管线常常要几种分数：教育价值、整体质量、领域、有没有不安全内容。每个分类器单独跑一遍作业二，就要把 850 GB 文本读几遍、写几遍。

把它们放进同一个作业，读一次、写一次，每篇文档带着几列分数出去：

```python title="一次读入，两个分类器"
ds = ray.data.read_parquet("s3://bucket/cc-main-2024-10/dedup/")
ds = ds.map_batches(tokenize, batch_size=1024, num_cpus=1)
pool16 = ray.data.ActorPoolStrategy(size=16)
ds = ds.map_batches(EduClassifier, batch_size=1024, num_gpus=1, compute=pool16)
# 另一个模型，另一个 tokenizer
ds = ds.map_batches(tokenize_quality, batch_size=1024, num_cpus=1)
ds = ds.map_batches(QualityClassifier, batch_size=1024, num_gpus=1, compute=pool16)
ds.write_parquet("s3://bucket/cc-main-2024-10/scored/")
```

**说明**：

- **两个模型的 tokenizer 一般不同**（FineWeb-Edu 是 BERT 的 WordPiece，NeMo Curator 的质量分类器是 DeBERTa），所以每个模型前面各有一个 tokenize 段。
- **卡要分给两个 Actor 池。**两个模型一样快时各分一半；一快一慢时，按各自每卡吞吐的倒数分，否则快的那个会被背压挡住、卡空着。
- **只写分数，不写过滤结果。**作业二写出全部 2.76 亿篇和它们的分数，过滤放到下游去做。阈值从 3 改成 2（FineWeb-Edu-score-2 就是这样得到的）时不用再跑 GPU。

### 5. 每张卡每秒多少篇

第二章从公开总数倒推出每卡每秒约 900 篇，这个数包含了排队、读写和调度。单独的模型吞吐没有公开数字，只能估一个上限：BERT-base 前向每个 token 约 2 × 1.1 亿 = 2.2 亿次浮点运算（还不算注意力），每篇平均 363 个 token，约 0.08 TFLOP；H100 的 BF16 稠密算力约 990 TFLOPS，如果能用到 30%，每秒约 3700 篇。

这个估算说明，900 篇/秒离模型本身的上限还远，GPU 段的瓶颈更可能在读数据、tokenize 和调度上，这正是本篇后面几章要处理的事。要知道自己的集群上是多少，要在一张卡上实测：固定 batch 大小，分别测「只跑模型」和「整个作业二」的每秒篇数。

## 六、背压：中间结果不撑爆内存

### 1. 对象存储有多大，Ray Data 用多少

作业二跑在 4 台 GPU 节点上。以 DGX H100 为例，每台 2 TB 内存，对象存储取 30% 是 600 GB，超过 200 GB 的上限，所以每台 200 GB，4 台共 800 GB。

Ray Data 不会把对象存储全部占满。`ResourceManager` 给流式执行器的上限是对象存储的 50%（`DEFAULT_OBJECT_STORE_MEMORY_LIMIT_FRACTION = 0.5`），也就是 400 GB。这 400 GB 再按算子分：

| 份额 | 怎样算 | 作业二（3 个算子） |
|---|---|---:|
| 每个算子的预留 | 50% × 上限 ÷ 算子数 | 400 × 0.5 ÷ 3 ≈ 67 GB |
| 其中只给输出的 | 预留的一半 | 约 33 GB，约 250 个 128 MiB 的 block |
| 共享部分 | 上限 − 各算子预留之和 | 200 GB，每一轮按算子数平分剩下的 |

Table: 作业二的对象存储预算（ReservationOpResourceAllocator，预留比例默认 0.5）

预留的意思是：不管别的算子堆了多少，这个算子至少有这么多可用，不会因为上游占满了预算而让下游连一个任务都提交不了。

### 2. 三条背压规则

背压就是不让上游再提交任务。Ray 2.61.0 默认启用三条规则（`backpressure_policy/__init__.py`），调度循环问「这个算子能不能提交」时，三条都放行才行：

| 规则 | 看什么 | 默认行为 |
|---|---|---|
| `ConcurrencyCapBackpressurePolicy` | 这个算子正在跑的任务数 | 不超过 Task 池的 `size` 或 Actor 池的大小；按输出队列增速自动调并发的功能默认关闭 |
| `ResourceBudgetBackpressurePolicy` | 这个算子的 CPU、GPU、对象存储预算 | 预算用完就不能再提交 |
| `DownstreamCapacityBackpressurePolicy` | 这个算子的输出排了多少，下游正在处理的输入有多少 | 预算用过一半、并且「输出队列 ÷ 下游在处理的输入 − 1」超过 2，也就是输出超过下游在处理的 3 倍时挡住 |

Table: Ray 2.61.0 默认启用的三条背压规则

在作业二里：tokenize 比打分快时，算子 ① 的输出在对象存储里越堆越多。第三条规则先起作用：当这些 block 超过打分 Actor 手里正在处理的 3 倍，而 ① 的预算又用过一半时，① 暂停提交新任务；GPU 消化掉一些，比例回落，① 再继续。

规则里的比例是 `输出 ÷ 下游在处理 − 1`（`downstream_capacity_backpressure_policy.py` 的 `_get_output_pressure`）：等于 0 说明下游在挨饿，等于 1 说明下游身后正好排着一份，超过阈值 2（`DataContext.downstream_capacity_backpressure_ratio`，默认 2.0）才挡。用 4 个打分 Actor 的小例子看五个时刻：

![第三条背压规则在五个时刻的判定：输出队列、下游在处理的输入与预算](/img/in-post/cpu-gpu-data-pipelines-with-ray-data-backpressure.svg)

**说明**：

- **两个条件缺一不可。**刚启动时下游只有 2 个在处理，比例是 10 ÷ 2 − 1 = 4，已经超过 2，但 ① 的预算才用 25%，照样放行，让上游先把队列垫起来；t2 预算过了一半，比例 1.75，下游跟得上，也放行。
- **t3 两个条件都满足才挡住**：26 ÷ 8 − 1 = 2.25，预算 65%。① 停止提交新任务，已经在跑的 tokenize 任务照常跑完。
- **t4 GPU 消化掉 4 个**，队列回到 22 个，比例 1.75，① 恢复提交。
- **换到真实规模**：32 个 Actor 各有 2 个在处理，下游在处理 64 个 block，① 的输出超过 192 个、且预算用过一半时挡住。按 tokenize 后约 134 MiB 一个 block 算，192 个约 27 GB，在 ① 约 67 GB 的预留之内。

### 3. 背压没挡住时：溢写与 OOM

背压管的是 Ray Data 自己的 block。有两种情况它管不到：

1. **对象存储满了，溢写到磁盘。**别的作业也在用对象存储，或者一个任务产出的 block 比预估的大得多时，Ray 会把对象写到本地磁盘，之后再读回来。作业不会失败，但会变慢；`ds.stats()` 末尾的 `Spilled to disk` 一行能看出溢写了多少。
2. **进程的堆内存不够，被 [OOM](# "tip: Out Of Memory，内存不足。") 杀掉。**对象存储外，每个任务自己的 Python 堆也要内存：tokenize 一个 4.4 万篇的 block，文本、token 数组、中间列表同时在堆上。Ray 的内存监视器在节点内存用量超过阈值时，会杀掉最近启动的任务并重试。任务被杀得多，作业就会反复重试，几乎不前进。

对付第二种情况的办法是减小每个任务的数据量（调小 `batch_size`、调小 `target_max_block_size`），或者用 `memory=` 参数告诉调度器每个任务要多少内存，让它少并发几个。

## 七、资源配比

### 1. 作业一：配多少 CPU 节点

作业一约 5.6 万核·小时，时间就是它除以核数：

| CPU 核数 | 组成 | 作业一的时间 |
|---:|---|---:|
| 448 | 只用 4 台 GPU 节点自带的 CPU | 约 124 小时 |
| 2048 | 16 台 128 核 CPU 节点 | 约 27 小时 |
| 2496 | 16 台 CPU 节点 + GPU 节点的 CPU | 约 22 小时 |

Table: 作业一的核数与时间（每核每秒抽 20 页）

作业一的 Actor 只要 CPU，GPU 节点上的 448 个核也能用；这时 GPU 可以同时跑《用 GPU 去重》或《合成数据的批量生成》里的作业。Ray 按 `num_cpus` / `num_gpus` 分配逻辑资源，一台节点上两个作业互不抢卡。

### 2. 作业二：每张卡配几个核

作业二的 CPU 段只有 tokenize，每张卡约 4.4 个核，32 张卡约 142 个。写成代码，就是给 tokenize 的并发一个上限：

```python
ds = ds.map_batches(tokenize, batch_size=1024, num_cpus=1,
                    compute=ray.data.TaskPoolStrategy(size=320))
```

Task 池只有上限，没有 `(最小, 最大)` 这种范围（那是 Actor 池的写法，传给函数会报 `ValueError`）：同时最多跑 320 个 tokenize 任务，实际跑多少由背压和可用 CPU 决定。上限留余量，是因为 203 篇/秒是一颗老 CPU 上的数，读 Parquet、解压也要 CPU。

### 3. 从运行统计找瓶颈段

配比是按估算的吞吐定的，跑起来以后要按实际的数调。`ds.stats()` 对每个算子给出几组数：

- **`Remote wall time`**：每个任务的耗时分布。打分 Actor 的任务时间稳定、tokenize 的长尾很长，说明有超长文档，该加字符截断；
- **`Operator throughput`**：每秒行数，以及按单个任务估的吞吐；
- **`Dataset memory: Spilled to disk`**：溢写了多少。

判断瓶颈段只看一件事：**哪个算子的输入一直是空的。**打分 Actor 的输入一直空着，说明 tokenize 供不上，要给 CPU；tokenize 一直被背压挡住，说明 GPU 是瓶颈，这是想要的状态。

## 八、坏了以后

作业一在 2496 个核上跑约 22 小时。假设第 14 个小时一台 128 核的 CPU 节点挂了，要分三种情况看：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：一台节点挂了以后，Ray Data 作业的三种恢复方式
flowchart LR
    F{"坏的是什么？"}
    B["<b>丢了一些 block</b><br/>• driver 还活着"]
    J["<b>整个作业停了</b><br/>• driver 挂了或手动停掉"]
    D["<b>某些文档一处理就报错</b><br/>• 数据问题，不是节点问题"]
    B1["<b>血缘重算</b><br/>• 重跑产出它的那串任务"]
    J1["<b>作业级 checkpoint</b><br/>• 跳过已经写出的行"]
    D1["<b>max_errored_blocks</b><br/>• 容忍若干个失败的 block"]
    F --> B --> B1
    F --> J --> J1
    F --> D --> D1
```

### 1. 丢了 block：血缘重算

节点挂了，它对象存储里的 block 就没了，正在它上面跑的任务也没了。任务会被调度到别的节点重试；已经产出、还没被下游取走的 block 要重新算。

Ray Core 一直能做这件事：它记得每个对象是哪个任务产出的，丢了就重跑那个任务。Ray 2.61 起 Ray Data 有了自己的做法（`doc/source/data/fault-tolerance.md`）：沿着 block 的来历一直追到读入任务，把这一串任务重新提交，并且让它们和普通任务一样受背压和资源预算的约束。区别在于，Ray Core 的重算任务会立即运行，可能一下子产出大量 block、引发溢写；Ray Data 的重算任务要排队等资源。

这个功能在 2.61.0 是实验性的、默认关闭，而且只支持由读入和 map 类变换组成的数据集；用了 `limit`、`union`、聚合、`sort`、shuffle，或者设了 `preserve_order=True`，整个数据集就不走它。

> [!NOTE] 2.61.0 里怎样打开 Ray Data 的重算
>
> 在 `ray.init` 时传 `JobConfig(_disable_job_level_lineage_reconstruction=True)`。这个参数关掉的是 Ray Core 的重算，Ray Data 检测到后自动启用自己的重算。参数名是「关掉」，作用是「换成 Ray Data 的」，容易读反。

对作业一，重算的单位是一个 WARC 文件。已经写到 S3 的不受影响，要重跑的是正在处理的那些。一台 128 核节点上同时在跑 128 个文件，挂掉时这 128 个都要重跑，每个最多白跑约 37 分钟，合计最多约 80 核·小时，相对作业一的 5.6 万核·小时可以忽略。

### 2. 整个作业停了：作业级 checkpoint

driver 进程所在的节点挂了，或者跑到一半发现代码有错要停下来改，整个作业就没了，血缘也没了。这时要靠写出去的东西判断哪些已经做完。

Ray 2.61.0 的作业级 checkpoint（`CheckpointConfig`，`doc/source/data/execution-configurations.md`）适合「一行进、一行出」的作业，作业二正好是：

```python title="作业二打开作业级 checkpoint"
from ray.data.checkpoint import CheckpointConfig

ctx = ray.data.DataContext.get_current()
ctx.checkpoint_config = CheckpointConfig(
    id_column="id",            # FineWeb 每篇文档都有唯一的 id
    checkpoint_path="s3://bucket/ray-data-checkpoints/scored/",
)
```

每个写任务把它要写的那些行的 `id` 写成一个 checkpoint 文件。重启时先把所有已提交的 checkpoint 文件读进内存，再在读入任务里过滤掉这些行。

写 Parquet 这类文件时，一个写任务分三步提交（`_internal/planner/checkpoint/plan_write_op.py`）：先写 `{文件名前缀}.pending.parquet`，记下这批 id，文件名前缀就是将要写的数据文件名；再写数据文件；最后把 pending 文件改名为正式的 checkpoint。三步之间任何一处挂掉，重启时都知道哪个数据文件没提交：

![作业二写 Parquet 时的两阶段提交，以及节点挂在中间时重启怎样清理](/img/in-post/cpu-gpu-data-pipelines-with-ray-data-checkpoint-commit.svg)

**说明**：

- **输出不重复，计算可能重复。**重启时先清理（`checkpoint_filter.py` 里删除 pending 对应数据文件的那一步）：w2 的数据文件已经写出、但没提交，被删掉，5–8 号行重新打分、重新写。所以 `scored/` 里每个 id 只出现一次，而 5–8 号在 GPU 上算了两遍；文档说的「每行至少处理一次」指的是这个。
- **写到数据库就退回至少一次。**SQL、MongoDB 这类不是文件的目标没法预先知道文件名，2.61.0 先写数据、后写 checkpoint，两步之间挂掉会重复写，并给出警告；这时下游要按 `id` 去重。
- **2.76 亿个 id 也要内存。**FineWeb 的 `id` 形如 `<urn:uuid:…>`，约 47 个字符，全部读进来是十几 GB。没有 `id` 列、输入又是 Parquet 时，可以用 `generated_id_column`：按「文件、row group、行号」生成 ID，整个文件或整个 row group 都已写出的，连读都不读。

作业一用不上 `CheckpointConfig`：它的输出是 Actor 自己写的，不经过 Ray Data 的写出算子；而且一个 WARC 对应几千篇文档，输入里也没有文档 id。它靠文件名续跑：第三章的代码先列出 `stage1/` 下已有的文件，从 9 万个路径里去掉，再开始跑。datatrove 的办法类似：每个任务完成后写一个完成标记，重跑时跳过有标记的任务。

### 3. 坏文档：max_errored_blocks

网页里什么都有：几 MB 的单行 HTML、编码错乱的字节、让解析器陷入死循环的嵌套。默认 `max_errored_blocks = 0`，任何一个任务抛出异常并重试失败，整个作业就失败。

`DataContext.max_errored_blocks = n` 允许 n 个 block 失败，作业照常跑完。但作业一的一个 block 就是一个 WARC 文件的全部产出，容忍一个失败的 block 等于扔掉 3.5 万页。更好的做法是在 [UDF](# "tip: User-Defined Function，用户传给 map_batches、flat_map 的函数或类。") 里逐篇 `try` / `except`，坏的那篇记一笔、跳过，`max_errored_blocks` 只用来兜住 UDF 以外的错误（例如读文件失败）。datatrove 的 `Trafilatura` 也是这样：每篇有 1 秒超时，超时只丢这一篇。不过这个超时在 `run()` 里的 `ExtractorSandbox` 中，上面的代码直接调 `extract()`，不经过它，没有超时，要自己加。

## 九、什么时候不这样跑

流式执行要求每一段只看手里的这几个 block 就能干活。规则过滤、tokenize、打分都满足；下面几类不满足：

| 操作 | 为什么要看全部数据 | 在 Ray Data 里会怎样 |
|---|---|---|
| 去重 | 一篇文档要和所有文档比 | 用 `groupby` 或 shuffle 实现，变成全量交换，中间结果要全部落地 |
| 全局排序 | 第一名可能在最后一个 block 里 | `sort` 是全量交换，不能流式 |
| 按键聚合（按域名统计、按 URL 合并） | 同一个键散在所有 block 里 | 同上 |

Table: 不能流式执行的三类操作

这些操作在 Ray Data 里也能写，但它们是**同步屏障**：上游必须全部跑完，下游才能开始；血缘重算也不支持它们（第八章）。去重的数据量还特别大：4.97 亿篇的 MinHash 签名、分桶、连通分量，需要跨节点 shuffle 和图算法，适合用专门的实现。所以本系列把它单独放在[《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html)里，夹在两个作业之间。

同样的流水线还有几种跑法：

| 执行方式 | 段与段之间 | 适合 |
|---|---|---|
| Ray Data 流式执行 | 各段同时跑，block 在对象存储里交接，有背压 | CPU 段与 GPU 段混合、中间结果不想落地的作业 |
| datatrove（FineWeb 用的） | 一个任务处理一组文件，所有段在同一个进程里顺序跑；作业之间写文件 | 只有 CPU 的作业，用 Slurm 或本地多进程调度 |
| NeMo Curator 的 `XennaExecutor` | 流式，各段独立扩缩（默认 `execution_mode="streaming"`） | Curator 的默认执行器，CPU 与 GPU 混合 |
| NeMo Curator 的 `RayDataExecutor` | 把 Curator 的各段翻译成 Ray Data 算子 | 已经在用 Ray Data 的集群 |
| NeMo Curator 的 `RayActorPoolExecutor` | 逐段执行：一段全部做完，再起下一段的 Actor 池 | 去重这类要全量 shuffle 的阶段；Curator 的模糊去重只能用它 |
| Daft 0.7.26 | 单机是 Rust 写的流式引擎（Swordfish）；分布式时跑在 Ray 上（Flotilla），每台节点一个 Actor 里跑一个 Swordfish，段的产出放在 Ray 的对象存储里 | 习惯 DataFrame 写法、图像音频等多模态列多的作业；模型段写成带 `gpus=` 的 UDF |
| Data-Juicer 1.6.4 | 200 多个现成算子按配方串起来；大规模时用 Ray 执行（底层是 Ray Data），会融合相邻算子 | 不想自己写规则与过滤，直接用现成算子；阿里开源，自带 MinHash 去重 |
| Spark 加 RAPIDS Accelerator 26.12.0 | 按 stage 执行，stage 之间 shuffle 落盘；RAPIDS 把 SQL、DataFrame 算子换成 cuDF 在 GPU 上算 | 已经有 Spark 集群、处理以表操作为主的作业；trafilatura 这类 Python UDF 不会被它加速 |

Table: 同一条流水线的几种执行方式

**几家的基准测试都是自己做的。**Daft 的博客称在几个多模态作业上比 Ray Data 快 2 到 7 倍；Anyscale 用 Ray Data 2.50 复测，说平均差距约 30%，大规模作业上 Ray Data 更省。两边用的版本、batch 大小和脚本都不同，没有找到第三方的复测，选型时要拿自己的作业测。Data-Juicer 的 README 写着 50 台 Ray 节点（6400 核）2 小时处理 700 亿条样本，也是项目自己的数字。

FineWeb 的作业一就是按表里 datatrove 那一行跑的：每个 Slurm 任务从读 WARC 到写出文档一气呵成，中间不经过任何对象存储。它没有 CPU 与 GPU 两类资源要协调，这种「一个进程走到底」反而最省事。Ray Data 的价值在 GPU 段出现以后：GPU 贵、数量少，要让它们按自己的速度消化 CPU 段的产出，而不是每个 CPU 进程都去抢一张卡。

## 十、本文小结

- **先算账再搭流水线。**CC-MAIN-2024-10 的作业一约 5.6 万核·小时，作业二约 85 H100 小时。一张卡的吞吐是一个核的 45 倍（每秒 900 篇对 20 页），CPU 要处理的量又是 GPU 的 11.5 倍（31.6 亿页对 2.76 亿篇）；两者乘起来，CPU 要的核·小时是卡·小时的约 520 倍。
- **去重把流水线切成两个作业。**按 FineWeb 的顺序先去重再打分，GPU 只算先打分时的约 56%，作业二每张卡只需约 4 个核；放在一个作业里，每张卡要配约 287 个核。
- **block 是 Ray Data 调度和交接的单位。**一个 block 是一张 Arrow 表，放在节点的对象存储里；资源参数相同的相邻 Task 段融合成一个算子，CPU 段与 GPU 段分成两个算子。
- **模型段用 Actor 池，tokenize 留在 Task 池。**放进 GPU 的 Actor，一张卡只有一个核喂，利用率不到四分之一。
- **GPU 打分段：截断、按长度排序、每批截到最长那篇。**77 篇的实测里，padding 从 29% 降到 11%。排序只在一个 block 内做。
- **背压按对象存储预算挡住上游。**作业二的 400 GB 预算里每个算子预留约 67 GB；上游输出超过下游正在处理的 3 倍、并且预算用过一半，才挡住上游。
- **三种坏法三种恢复。**丢 block 用血缘重算（2.61 实验性），作业停了用作业级 checkpoint（写 Parquet 时两阶段提交，输出不重复，计算至少一次），坏文档在 UDF 里逐篇跳过。

**落地顺序**：

1. 取一个 WARC 文件和几百篇去重后的文档，单核测出每一段的吞吐，替换本文的 20 页/秒和 203 篇/秒；
2. 用这两个数算出作业一的核数和作业二每张卡的核数；
3. 作业二先在一张卡上跑通，看 `ds.stats()` 里打分 Actor 的输入是不是一直空着；
4. 打开作业级 checkpoint，手动停一次作业再启动，确认已写出的行被跳过；
5. 再放大到全部卡和全部文件。

**配套代码**：`ai-learning-labs/training-data-engineering/` 下的 `01_stage_throughput.py`（作业一各段的单核吞吐，读 CC-MAIN-2024-10 第一个 WARC 文件的前 16 MB）、`02_score_batches.py`（tokenize 吞吐、按长度排序前后的 padding、FineWeb-Edu 分类器打分）和 `00_ledger.py`（本系列的总账），输出在 `expected/`。三个脚本都只用 CPU。Ray 2.61.0 没有 Intel macOS 的安装包，文中的 Ray Data 代码没有在跑脚本的这台机器上运行。

## 十一、自测

1. 作业一用 2496 个核，按 FineWeb 配置的下限（整个作业一每核每秒 11 页）算，作业一要多久？
   <details markdown="1"><summary>答案</summary>
   约 32 小时。11 页是 8000 个任务 × 10 小时跑完 31.6 亿页反推的，已经包含规则过滤，不能再除以抽取占比 0.79：31.6 亿 ÷ 11 ÷ 3600 ≈ 8.0 万核·小时，除以 2496 个核约 32 小时。
   </details>
2. 为什么作业二里 tokenize 和打分会被分成两个物理算子，而读入和 tokenize 会合成一个？
   <details markdown="1"><summary>答案</summary>
   融合要求上游是 Task 段并且资源参数兼容。读入和 tokenize 都是 1 个 CPU 的 Task，可以融合；tokenize 要 1 个 CPU、打分要 1 张 GPU，资源参数不同，不融合，中间的 block 经过对象存储交接。
   </details>
3. 一个打分 Actor 只配一个 CPU 核、在 Actor 里自己 tokenize，GPU 利用率大约多少？
   <details markdown="1"><summary>答案</summary>
   不到四分之一。这个核每秒只能 tokenize 约 203 篇，GPU 每秒能打约 900 篇，203 ÷ 900 ≈ 23%。
   </details>
4. 长度为 46、115、156、174、512、512、512、512 的 8 篇文档，batch 大小 4，按长度排序后要算多少个位置？padding 占多少？
   <details markdown="1"><summary>答案</summary>
   2744 个位置：短的 4 篇补到 174，174 × 4 = 696；长的 4 篇 512 × 4 = 2048。真实 token 2539 个，padding 205 个，占约 7%。
   </details>
5. 作业二在 4 台各有 200 GB 对象存储的节点上运行，有 3 个算子。每个算子预留多少对象存储？
   <details markdown="1"><summary>答案</summary>
   约 67 GB。Ray Data 的上限是对象存储的 50%：800 × 0.5 = 400 GB；预留比例 0.5，平分给 3 个算子：400 × 0.5 ÷ 3 ≈ 67 GB，其中一半（约 33 GB）只给输出。
   </details>
6. 作业二打开 `CheckpointConfig(id_column="id")` 后中途挂掉重启，输出里会不会有重复的行？GPU 会不会白算？
   <details markdown="1"><summary>答案</summary>
   写 Parquet 时不会有重复的行：每个写任务先写 pending checkpoint，再写数据文件，最后改名提交；重启时先删掉有 pending 文件、没提交的数据文件，这些行重新打分、重新写。GPU 会白算：没提交的那些行要再打一遍分，所以是「每行至少处理一次」。写到数据库这类非文件目标时，2.61.0 先写数据后写 checkpoint，会重复写，下游要按 `id` 去重。
   </details>
7. 作业一为什么不能直接用 `CheckpointConfig`？
   <details markdown="1"><summary>答案</summary>
   它的输出由 Actor 自己写，不经过 Ray Data 的写出算子，输入也只有 WARC 路径、没有文档 id。作业一每个 WARC 写一个同名的 Parquet 文件，重启时列出已有的文件，跳过它们。
   </details>
8. 把打分放在去重之前，GPU 时间是多少？为什么本系列不这样做？
   <details markdown="1"><summary>答案</summary>
   约 153 H100 小时，是先去重的 1.8 倍（多约 80%），因为要多给约 2.2 亿篇重复文档打分；而且抽取和打分放在一个作业里，每张卡要约 287 个核喂。
   </details>
9. 作业二里一个读任务读出 4.4 万篇，tokenize 后每篇约 7.2 KB、每批 1024 篇，算子 ① 交出几个 block？
   <details markdown="1"><summary>答案</summary>
   3 个。每批约 7.4 MB，攒到第 19 批约 134 MiB，第一次超过 128 MiB，前 19 批成为一个 block；再 19 批一个；最后 5 批（5,088 篇，约 35 MiB）在任务结束时交出。一批远小于 192 MiB，不会按行再切。
   </details>
10. 32 个打分 Actor 各有 2 个 block 在处理，算子 ① 的输出排了 150 个 block，预算用了 70%，① 会被挡住吗？
    <details markdown="1"><summary>答案</summary>
    不会。比例是 150 ÷ 64 − 1 ≈ 1.34，没超过 2；输出要超过 192 个（3 × 64）才挡。预算用过一半只是两个条件之一。
    </details>

[^q0]: 作业一（WARC → 抽取 → 语言识别 → 各种规则）约 5.6 万核·小时：31.6 亿页按每核每秒抽 20 页、抽取占 CPU 时间 79% 推算；作业二（给去重后的 2.76 亿篇打分）约 85 H100 小时，由 FineWeb-Edu 公布的「15T token 用 6000 H100 小时」按 token 数折算。一张卡的吞吐是一个核的 45 倍（每秒约 900 篇对 20 页），但 CPU 要处理 31.6 亿页，是 GPU 处理的 2.76 亿篇的 11.5 倍，乘起来 CPU 的核·小时约是卡·小时的 520 倍。去重要看全部数据，必须夹在两段之间；如果把打分提到去重前、和抽取放进一个作业，GPU 的算量是 1.8 倍（多约 80%），而且每张卡要约 287 个核才喂得饱。详见[第二章](#二两个作业的账)。
[^q1]: 约 4 个。tokenize 是作业二唯一的 CPU 段，单核每秒约 203 篇（在 i7-4770HQ 上实测），GPU 每卡每秒约 900 篇，900 ÷ 203 ≈ 4.4；一台 8 卡节点约 36 个核，节点自带的 112 个核就够。前提是 tokenize 放在 Task 池里，而不是写进 GPU 的 Actor：后者一张卡只有一个核，利用率不到四分之一。详见[第四章](#四cpu-段与-gpu-段的进程)和[第七章](#七资源配比)。
[^q2]: block 放在各节点的对象存储里（默认内存的 30%，上限 200 GB），Ray Data 只用其中 50%；作业二在 4 台节点上的 400 GB 里，每个算子预留约 67 GB，其中一半只给输出。三条默认背压规则（并发上限、资源预算、下游消化能力）都放行才能提交新任务：上游输出超过下游正在处理的 3 倍（「输出 ÷ 在处理 − 1」超过 2）、且预算用过一半时，上游暂停。挡不住时，对象存储溢写到磁盘（变慢）或进程被 OOM 杀掉（反复重试）。详见[第六章](#六背压中间结果不撑爆内存)。
[^q3]: 不用从头跑。只丢了 block、driver 还在时，Ray Data 2.61 的血缘重算（实验性，需 `JobConfig(_disable_job_level_lineage_reconstruction=True)`）从读入开始重跑产出这些 block 的任务，作业一的损失是那台节点上正在处理的 128 个 WARC 文件，最多约 80 核·小时。整个作业停了时，作业二用 `CheckpointConfig(id_column="id")` 跳过已提交的行：写 Parquet 时先记 pending、再写文件、最后提交，重启时删掉没提交的文件，输出不重复，只是这部分行要再打一遍分；作业一按文件写输出，重启时跳过已有输出的文件。详见[第八章](#八坏了以后)。
