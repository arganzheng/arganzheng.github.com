---
layout: post
series: training-data-engineering
title: "训练数据工程（05）：系列总结与通关自测"
subtitle: "Training Data Engineering: Series Recap and Final Self-Test"
tags: [Data Pipeline, Ray, Deduplication, Synthetic Data, Training, AI, AI-Infra]
catalog: true
date: 2026-10-08 20:00:00
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、torchtitan v0.5.0、Ray 2.61.0、NeMo Curator v1.4.0 等版本发布于本文日期之后。

本系列跟着同一份语料走完了一条训练数据管线：Common Crawl 的 CC-MAIN-2024-10 快照，31.6 亿个网页。[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)把它拆成两个作业，在 CPU 上抽正文、过规则，去重之后在 GPU 上打分；[《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html)讲夹在两个作业之间的那一步，约 4.97 亿篇去到 2.76 亿篇；[《合成数据的批量生成》](/batch-synthetic-data-generation.html)把打分留下的 1998 万篇高分文档用 SmolLM2-1.7B 改写成四种格式；[《把 PDF 变成训练文本》](/pdf-to-training-text-cpu-extraction-and-gpu-ocr.html)讲同一份抓取里的另一路原料，先分流再分别走 CPU 抽取与 GPU OCR；[《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html)把三份产出写成训练分片，讲比例在哪一层实现、训练中断和缩容之后怎样接着读。

本文不讲新内容，做三件事：把五篇压成一张表并逐篇回顾，把贯穿各篇的几条线拎出来，然后给一套三段式的通关自测：判断与计算、跨篇综合、面试题。各篇末尾的自测检验的是一篇读懂了没有，这里检验的是五篇能不能连起来用：拿到一条新的数据管线，能不能先算出它要多少核、多少卡、多少小时，再说出每一段坏了从哪里接着跑。

> **读完这个系列，你应该能回答哪些问题？[^q0] 哪些数字与结论必须能脱口而出？[^q1] 怎么判断自己是「读过」还是「掌握」了？[^q2]**

本文的数字都来自五篇正文。凡是推算或假设出来的数，表里照原文标出「推算」「假设」；它们是算例，不是测量结果。

## 一、总览

系列的一句话主张是：**先算账，再决定每一段放在 CPU 还是 GPU、怎样执行、坏了怎样接着跑**。同一份语料每过一段剩下多少、花多少，决定了资源怎样配；每一段的数据能不能只看手里的一小块，决定了它能不能流式执行。

| 篇 | 回答的问题 | 一句话结论 | 必记 |
|---|---|---|---|
| [《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html) | 两段各要多少核·小时、GPU 小时？为什么不放进同一个作业？每张卡配几个核？中间结果怎样不撑爆内存？节点挂了要不要重跑？ | 卡的吞吐是核的 45 倍，CPU 的处理量是 GPU 的 11.5 倍，乘起来 CPU 核·小时约是卡·小时的 520 倍<br/>去重把流水线切成两个作业<br/>模型段用 Actor 池，tokenize 留在 Task 池 | 作业一约 5.6 万核·小时（推算），2496 核约 22 小时<br/>作业二约 85 H100 小时（由公开总数折算），32 卡约 2.7 小时<br/>每张卡约 4 个核；放进一个作业要约 287 个<br/>padding 29% → 11%（77 篇实测） |
| [《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html) | 签名、分桶、边各多大，哪一步跨卡交换？桶怎样变成「留一篇、删其余」？语义去重的时间花在哪？CPU 版哪一步只能单进程？ | GPU 版的模式是「算键 → shuffle → 分组」<br/>同桶即连边，不复核<br/>省下的时间主要在签名（SEDD 论文实测） | 4.97 亿篇（推算）：签名 517 GB 不交换，分桶 477 GB 分 4 轮交换，精确去重 22 GB<br/>边 3.5 GB 到约 71 GB（范围）<br/>语义去重嵌入约 123 H100 小时（30% 利用率假设） |
| [《合成数据的批量生成》](/batch-synthetic-data-generation.html) | 要生成多少 token、多少 H100 小时？一个引擎怎样满载？长输出怎样不拖住整批？坏了怎样不重来？生成后怎样筛？ | 一次没有延迟目标、只看总吞吐的推理作业<br/>同时跑多少条由 KV cache 决定<br/>一个引擎同时处理几个 batch | 288 亿 token，约 869 H100 小时，32 卡约 27 小时（按 FinePhrase 公开吞吐推算）<br/>每 token KV 192 KiB，一卡同时约 245 条（激活留 4 GB 是假设）<br/>`ray.data.llm` 不写 `max_num_seqs` 只有 128<br/>利用率 42% → 81%（32 条真实长度的模拟） |
| [《把 PDF 变成训练文本》](/pdf-to-training-text-cpu-extraction-and-gpu-ocr.html) | 两条路每页各要多少？全走 GPU 要多少、先分流省多少？截断的怎样补？一页重复输出时怎样不浪费整张卡？ | 单价差几个数量级，先分流再解析<br/>分流把活压到 CPU 上<br/>截断的先重抓，一律走 GPU | 全走 GPU 约 91.2 万 H100·小时，只送 28.6% 后约 26.1 万（每个 PDF 13.2 页是假设，推算）<br/>CPU 用 Docling 约 468 万核·小时<br/>25.6% 被截断，3.17 亿个重抓回 1.31 亿个<br/>一页约 1656 个图像 token |
| [《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html) | tokenize 要多少、写成什么格式？版本怎样管？比例在哪一层？64 个 rank 从对象存储读要准备什么？DP 64 → 56 能接上吗？改比例、加数据、换数据呢？ | tokenize 很便宜<br/>版本在交接时定：路径带版本号，或打了标签的快照<br/>读带宽不是问题，请求才是<br/>位置是整数，缩容就容易；一个整数记不住每份读到哪 | 2623 亿 token 约 187 核·小时（2013 年笔记本 CPU 单核实测推算），`.bin` 1.05 TB<br/>按篇 0.60 / 0.25 / 0.15 = 按 token 0.594 / 0.336 / 0.069<br/>64 卡只要 2.1 MB/s（MFU 40% 假设），Megatron 默认每篇文档取一块 256 MiB，约 187 GiB/s、放大约 9.5 万倍（读源码推算）<br/>global batch 896 能被 2 × 64 和 2 × 56 整除 |

Table: 各篇的核心问题、结论与必记

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本系列主线：CC-MAIN-2024-10 从原始网页到训练样本，每篇负责一段
flowchart TB
    N01["<b>01《CPU 与 GPU 混合的数据流水线》</b><br/>• 作业一：抽取、规则在 CPU 上，约 5.6 万核·小时<br/>• 作业二：GPU 打分，约 85 H100 小时<br/>• 流式执行、背压与续跑"]
    N02["<b>02《用 GPU 去重》</b><br/>• 精确、模糊、语义三种去重<br/>• shuffle 与连通分量<br/>• 约 4.97 亿篇 → 2.76 亿篇"]
    N03["<b>03《合成数据的批量生成》</b><br/>• 1998 万篇 × 4 种格式<br/>• 约 869 H100 小时<br/>• 生成之后再筛"]
    N04["<b>04《把 PDF 变成训练文本》</b><br/>• CPU 抽取还是 GPU OCR<br/>• 分类器只把 28.6% 送 GPU<br/>• 截断重抓、重复输出"]
    N05["<b>05《交付给训练》</b><br/>• tokenize 与分片<br/>• 版本与比例<br/>• 缩容与换数据后接着读"]
    N01 -->|"作业一的产出先去重，再进作业二"| N02
    N02 -->|"打分留下的高分文档太少，改写补量"| N03
    N03 -->|"同样是批量推理，换成按页 OCR"| N04
    N02 -->|"网页与高分子集"| N05
    N03 -->|"合成数据"| N05
    N04 -->|"PDF 文本"| N05
```

**说明**：

- **箭头是数据的流向。**[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)讲的两个作业夹着[《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html)的去重：作业一产出约 4.97 亿篇，去重留下 2.76 亿篇，再进作业二打分。
- **合成与交付都从打分的结果出发。**[《合成数据的批量生成》](/batch-synthetic-data-generation.html)只改写 1998 万篇高分文档；[《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html)接收网页主体、高分子集、合成改写三份产出。
- **PDF 是另一路原料。**[《把 PDF 变成训练文本》](/pdf-to-training-text-cpu-extraction-and-gpu-ocr.html)按 FinePDFs 的规模另算一本账，它的 GPU 段沿用合成数据那套批量推理，产出的文本作为又一份来源交给训练。

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 五篇的问题、结论与必记 |
| 二 | 逐篇回顾 | 每篇的核心问题、结论、必记、常见误解 |
| 三 | 贯穿全系列的几条线 | 账本线、资源线、续跑线、一个 id 走到底 |
| 四 | 常见误区 | 误区、为什么错、正确的说法 |
| 五 | 通关自测 | 判断与计算 11 题、跨篇综合 5 题、面试题 6 题、掌握判据 |
| 六 | 下一步 | 本系列没讲的相邻方向 |

Table: 本文的章节安排

## 二、逐篇回顾

### （01）CPU 与 GPU 混合的数据流水线

**核心问题**：CC-MAIN-2024-10 的 9 万个 WARC 文件要在 CPU 上抽正文、过规则，去重之后再在 GPU 上用 FineWeb-Edu 分类器给 2.76 亿篇文档打分。两段各要多少核·小时、多少 GPU 小时，为什么不放进同一个作业？打分作业里，每张 H100 要配几个 CPU 核才不空等？各段同时跑时，中间结果怎样不撑爆内存？跑到第 14 个小时一台节点挂了，要从头重跑吗？

**结论**：

- **CPU 的账大得多。**作业一约 5.6 万核·小时（31.6 亿页按每核每秒抽 20 页的假设推算，高于在 2013 年笔记本 CPU 上单核实测的约 7 页）；作业二约 85 H100 小时（由 FineWeb-Edu 公布的「15T token 用 6000 H100 小时」折算）。一张卡的吞吐是一个核的 45 倍，CPU 要处理的量是 GPU 的 11.5 倍，乘起来 CPU 的核·小时约是卡·小时的 520 倍。
- **去重把流水线切成两个作业。**去重要看全部数据，只能夹在两段之间；把打分提到去重前、和抽取放进一个作业，GPU 的算量是 1.8 倍，每张卡要约 287 个核才喂得饱。
- **每张卡约 4 个核。**作业二的 CPU 段只有 tokenize，单核每秒约 203 篇；前提是 tokenize 留在 Task 池，写进 GPU 的 Actor 就只有一个核喂一张卡。
- **背压按对象存储预算挡住上游**；节点挂了不用从头跑：只丢 block 时血缘重算，整个作业停了时，作业一跳过已写出的文件，作业二按 id 跳过已写出的行。

**必记**：

- 作业一 2496 核约 22 小时；只用 GPU 节点自带的 448 核，光抽取就要 98 小时。作业一的时间对抽取速度很敏感：按 FineWeb 配置的下限（整个作业一每核每秒 11 页，已含规则）约 8.0 万核·小时、32 小时。
- block 是一张 Arrow 表；资源参数相同的相邻 Task 段融合成一个算子，CPU 段与 GPU 段分成两个算子。
- 打分段：截断到 512 token、按长度排序再组 batch，77 篇的实测里 padding 从 29% 降到 11%；排序只在一个 block 内做。
- 对象存储默认占内存的 30%（上限 200 GB），Ray Data 用其中 50%；作业二在 4 台节点的 400 GB 里每个算子预留约 67 GB；上游输出超过下游正在处理的 3 倍（「输出 ÷ 在处理 − 1」超过 2）、且预算用过一半时，上游暂停。
- 三种坏法：丢 block 用血缘重算（Ray 2.61 实验性）；作业停了用 `CheckpointConfig(id_column="id")`（写 Parquet 是两阶段提交，输出不重复，挂掉时那一批要重算）；坏文档在 UDF 里逐篇跳过。

**常见误解**：「GPU 贵，所以 GPU 段是瓶颈」——本例 GPU 段几个小时就跑完，CPU 段要一天；决定资源配比的是「单位吞吐 × 处理量」，不是单位吞吐。另一个：「把 tokenize 写进 GPU 的 Actor 省一次数据搬运」——一个 Actor 一个进程，一张卡就只有一个核做 tokenize，利用率不到四分之一。

### （02）用 GPU 去重

**核心问题**：给 4.97 亿篇文档做模糊去重，签名、分桶、边各有多大，哪一步要跨卡交换、交换多少？同一个桶里的几篇文档怎样变成「留一篇、删其余」，为什么相似度只有 0.25 的两篇也会被删掉一篇？语义去重比模糊去重多出来的 GPU 时间花在哪一步？FineWeb 在 CPU 上用 datatrove 做同一件事，哪一步只能单进程跑，GPU 版怎样把它拆开？

**结论**：

- **三种去重同一个模式：算键 → 按键 shuffle → 组内留一篇。**精确去重的键是 md5，只交换 22 GB。
- **签名不交换，分桶全部交换。**按 NeMo Curator v1.4.0 的默认参数（24 字符 n-gram、20 个 band × 13 个 32 位哈希），签名每篇 1040 B、合计 517 GB，在各卡本地算、落盘；LSH 把每篇展开成 20 行 (id, bucket)，合计 477 GB，分 4 轮、每轮 119 GB 跨卡 shuffle。
- **同桶即连边，不复核。**k 篇的桶连 k − 1 条边，求弱连通分量，每个分量留一篇；连通分量有传递性，Jaccard 只有 0.25 的两篇也会被并进同一个分量。cuGraph 的多卡连通分量每轮只跨卡发送前沿顶点的标签。
- **语义去重的时间花在嵌入推理上**，簇内两两比较只要分钟级。
- **CPU 版的聚类只开 1 个任务**，GPU 版用多卡 cuGraph 把它拆开，Data-Juicer 1.6.4 把并查集分到多个 Ray Actor 上。Curator 公布的「10.7 小时 → 0.65 小时」只有总时间；SEDD 论文在 100 GB 数据、4 张 V100 上量过分阶段时间：签名与分桶快约 45 倍，比较与合并快约 4.7 倍。

**必记**：

- 4.97 亿篇是推算的（FineWeb 全量去重留存比例 20/36，规则全部在去重之前；按论文的顺序约 6.6 亿篇）；删掉约 2.21 亿篇，留下 2.76 亿篇。
- 边：下限 2.21 亿条、3.5 GB；上限每个分量每个 band 最多 m − 1 条，合计约 71 GB。这是范围，没有公开数据。
- shuffle 与连通分量要一组固定的 GPU Actor 直接通信（UCXX、RAFT），所以去重只能用一段一段执行的 `RayActorPoolExecutor`，不能挂进流式流水线。
- S 曲线的近似阈值 $$(1/b)^{1/r}$$：datatrove 0.719，Curator 0.794；n-gram 也不同，要复现 FineWeb 的去重率得两样一起换。
- 语义去重：2.76 亿篇用 embeddinggemma-300m 约 123 H100 小时（30% 利用率假设）；簇数按 1000 起步。

**常见误解**：「模糊去重删掉的都是 Jaccard 高于阈值的近重复」——LSH 只保证高相似的大概率同桶，同桶即连边、分量有传递性，链式相连的两端可以很不像。另一个：「CPU 版慢，慢在单任务的聚类」——聚类确实不能靠加机器变快，但 SEDD 论文的 CPU 对照里 86% 的时间花在签名与分桶，GPU 省下的时间也主要在这里。

### （03）合成数据的批量生成

**核心问题**：把 1998 万篇文档用 SmolLM2-1.7B 改写成四种格式，要生成多少 token、多少 H100 小时，32 张卡跑多久？一个引擎实例怎样配才满载？几十个引擎实例由 Ray Data 编排时，一条长输出怎样不拖住整批？跑到一半坏了，已经生成的不重来，又不重复写出，怎样做到？生成出来的东西怎样筛？

**结论**：

- **先算账。**19.98M 篇 × 4 种格式 × 平均 360 token ≈ 288 亿 token；按 FinePhrase 公开的每卡每秒约 9200 token（vLLM 0.8.4 加 suffix 投机解码，不是本系列测的）约 869 H100 小时，32 张卡约 27 小时。
- **同时跑多少条由 KV cache 决定。**小模型一卡一个实例；SmolLM2-1.7B 没有用 GQA，每 token 的 KV 是 192 KiB，一卡同时约 245 条，`max_num_seqs=2048` 只是让调度器不先卡住。Ray 2.61.0 不写 `max_num_seqs` 时 vLLM v0.35.0 只给 128。
- **长输出靠一个引擎 Actor 同时处理几个 batch 来消化**，`batch_size × max_concurrent_batches` 不小于 `max_num_seqs`。
- **坏法有三种**：单行失败继续、引擎死掉换 Actor、作业停了按 id 跳过（写 Parquet 是两阶段提交，输出不重复）。
- **生成之后要过滤**：截断、过短、格式不符、开头雷同，再过一遍去重与打分；FinePhrase 的 2000 条真实输出按前三条规则过一遍留下 1605 条。

**必记**：

- 一条请求约 1159 个输入 token、360 个输出 token；prefill 约 926 亿 token，按 50% 利用率（假设）约 178 H100 小时，约占总时间的五分之一。
- 前缀缓存：模板在前时一篇文档的四条请求要算 4313 个 token，文档在前时 1561 个，少 64%；对质量的影响未知。
- KV cache 约 64.6 GB（`gpu_memory_utilization=0.90`、激活留 4 GB 是假设），约 32.8 万 token。
- 32 条 FinePhrase 真实长度在 8 个槽里：一次一个 batch 利用率 42%，4 个 batch 同时交给引擎 81%。
- 样本里截断约 0.85%、不到 20 token 的约 3%；Qwen3 的 1 万条 math 输出里 7619 条以 `Problem:` 开头。
- FinePhrase 的 2000 条真实输出按截断、过短、格式不符依次过滤，留下 1605 条，去掉最多的是格式不符；math 里 28% 没有数字。

**常见误解**：「`max_num_seqs` 设到 2048，引擎就同时跑 2048 条」——实际约 245 条，上限是 KV cache 放得下多少 token。另一个：「checkpoint 挂在写出中间会重复写出，下游要按 id 去重」——Ray 2.61.0 写文件时是两阶段提交：先写 pending checkpoint，再写数据，再改名提交，重启时删掉没提交的文件，输出不重复；代价是那一批要重新生成。只有写到数据库这类非文件目标才会重复写出。

### （04）把 PDF 变成训练文本

**核心问题**：12.87 亿个 PDF，为什么不能像网页一样全在 CPU 上抽，两条路每页各要多少？全部走 GPU OCR 要多少 H100 小时，先分流能省多少，又把多少活压到了 CPU 上？四分之一的 PDF 在抓取时被截断，怎样补全？GPU 那一段怎样把一页变成模型的输入，一页陷入重复输出时怎样不浪费整张卡？解析出来的文本还要清理什么，最后剩多少？

**结论**：

- **PDF 存的是带坐标的文字片段。**没有段落和阅读顺序，扫描件没有文字，只能 OCR。
- **单价差几个数量级。**纯解析每页约 4 毫秒，Docling（版面模型量化）1.39 核·秒，端到端 OCR 每张 H100 每秒约 5 页。
- **全走 GPU 不可行，先分流。**按每个 PDF 13.2 页（假设），全走 GPU 约 91.2 万 H100·小时；XGBoost 分类器只把 28.6% 送 GPU，降到 26.1 万（推算）。分流把活压到 CPU：用 Docling 要 468 万核·小时，约是网页作业一的 80 倍，换 PyMuPDF4LLM 约 63 万。
- **先补全截断的文件。**PDF 有 25.6% 被截断（HTML 约 2%），3.17 亿个截断文件重抓回 1.31 亿个，一律走 GPU。
- **GPU 段按页发请求，防重复输出。**陷入重复的一页会生成到上限：在引擎里检测，或判废、升温重试、退回 `pdftotext`。

**必记**：

- 一页 Letter 纸约 1656 个图像 token，输出约 727 个（推算）。
- 重复检测让每卡每秒从 4.10 页升到 5.17 页；olmOCR 判废后升温重试最多 8 次，再退回 `pdftotext`。
- FinePDFs 最终约 4.75 亿篇、3 万亿 token。

**常见误解**：「PDF 都要 OCR，所以全上 GPU」——大部分 PDF 有文字层，CPU 抽取每页便宜几个数量级；只有扫描件和截断后重抓的文件值得送 GPU，分流之后 GPU 的账降到约四分之一，压力转到 CPU 上。

### （05）交付给训练

**核心问题**：三份产出要按固定比例喂给一个 8B 模型的预训练，分片放在对象存储上。tokenize 要多少核·小时，写成什么格式、一片多大？比例在离线写入时定，还是训练时按权重读？64 个 rank 同时从对象存储读，交付方要为它准备什么？训练中断后 DP 从 64 降到 56，数据位置还能接上吗？中途改了比例、加进一份新的合成数据，或者数据在原路径上被换掉了呢？

**结论**：

- **tokenize 很便宜。**三份产出合计约 2623 亿 token，约 187 核·小时（在 2013 年的笔记本 CPU 上单核每秒约 39 万 GPT-2 token 推算），一台 128 核的机器约 1.5 小时；每 token 4 字节（假设目标词表大于 65500），`.bin` 合计 1.05 TB。Megatron 按字节偏移读，一份来源一对大文件即可；Streaming 与 Energon 按分片读。
- **版本在交接时定。**路径带版本号、同一路径不换内容，或者用 Iceberg、Lance 的快照，给训练用的快照打标签，免得被清理。
- **比例在训练时定更灵活，代价在恢复。**离线混成一份，改一次比例要重写 1 TB；按篇数配比的框架要换算成 token 比例。
- **读带宽不是问题，请求才是。**8B 模型、64 张 H100、MFU 40%（假设）只要 2.1 MB/s；Streaming 与 Energon 把分片下载到本地缓存，64 个 rank 同时启动时请求挤在一起；Megatron 按文档发请求，默认每次取一整块 256 MiB，web 约 187 GiB/s、放大约 9.5 万倍（读源码推算），交付时首选拷到本地，或者走 `msc://`。
- **位置是整数，缩容就容易；一个整数记不住每份读到哪。**DP 64 → 56：Megatron 的 global batch 896 能被 2 × 56 整除就能接上；Streaming 要固定 `num_canonical_nodes`；Energon 8.0.0 要把按 worker 存的状态重新分配；torchtitan v0.5.0 拒绝。改了权重或加了数据源，Megatron 那个整数会让一些样本重读、一些被跳过，而且不报错。

**必记**：

- `.idx` 每篇 20 字节：web 5.5 GB，启动时要整个下载。
- 每篇平均 token：web 771、edu 1045、synth 360；按篇 0.60 / 0.25 / 0.15 → 按 token 0.594 / 0.336 / 0.069。
- Megatron 的混合索引是两个数组 `dataset_index` 与 `dataset_sample_index`，贪心取「权重 × i − 已取个数」最大的那份；按配置的哈希缓存，换权重就要重建。
- 本例在第 200,000 个样本处改权重：web 与 edu 各重读 1 万个，新来源的前 2 万个被跳过（前提是每份都还没读完一个 epoch）。
- Energon `redist` 要求 worker 总数能被新的 rank 数整除；`repro_scaling` 的条件是 global batch 与 `world_size × num_workers` 都不变。
- 数据在原路径被换掉 Megatron 发现不了：缓存描述里没有内容校验和。版本写进路径，校验和写进训练 checkpoint。
- Iceberg 的 `expire_snapshots` 默认删掉 5 天前的快照，Lance 的 `cleanup_old_versions` 也按时间删；被标签引用的快照（版本）不删。

**常见误解**：「从对象存储训练，带宽不够才慢」——要的只有 2.1 MB/s，慢在读取方式造成的放大。另一个：「Megatron 的位置是一个整数，所以什么变化都接得上」——它对 DP 变化免疫，对比例与数据变化毫无防备。

## 三、贯穿全系列的几条线

### 1. 账本线：同一份语料每过一段剩下多少、花多少

网页这条线的资源与时间都从同一本账出发，PDF 那一路按 FinePDFs 的规模另算，放在最后一行。下表把它串起来，「来源」一列说明每个数是公开数字、实测还是推算：

| 阶段 | 输入 → 输出 | 工作量 | 设定的资源与时间 | 来源 |
|---|---|---|---|---|
| 作业一：抽取与规则 | 31.6 亿页 → 约 4.97 亿篇 | 约 5.6 万核·小时 | 2496 核，约 22 小时 | 页数公开；篇数按 20/36 推算；吞吐按每核每秒 20 页假设 |
| 去重 | 约 4.97 亿篇 → 2.76 亿篇、2126 亿 token | 数据量见[《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html) | 公开材料只有总时间 | 输出公开；中间结果按默认参数推算 |
| 作业二：打分 | 2.76 亿篇 → 1998 万篇、约 209 亿 token | 约 85 H100 小时 | 32 卡约 2.7 小时 | 篇数公开；GPU 小时按公开总数折算；token 数按 Parquet 字节推算 |
| 合成改写 | 1998 万篇 × 4 → 约 288 亿 token | 约 869 H100 小时 | 32 卡约 27 小时 | 平均输出 360 来自 FinePhrase；吞吐用论文公开数 |
| tokenize 与写出 | 约 2623 亿 token → 1.05 TB | 约 187 核·小时 | 128 核约 1.5 小时 | 2013 年笔记本 CPU 单核实测推算；4 字节一个 token 是假设 |
| PDF 解析（FinePDFs 的规模） | 12.87 亿个 PDF → 约 4.75 亿篇、3 万亿 token | 先分流后约 26.1 万 H100·小时、约 468 万核·小时（Docling） | 未设定 | 个数、留存与每页单价公开；每个 PDF 13.2 页是假设，小时数推算 |

Table: 全系列的账（推算）

这张表也说明了为什么 CPU 节点比 GPU 节点多：GPU 合计不到 1000 H100 小时，CPU 光作业一就要 5.6 万核·小时。

### 2. 资源线：每一段放在哪种资源上，由数据能不能流式处理决定

- **逐篇独立、只看手里一小块的段**（抽取、规则、tokenize、打分、改写）可以流式执行：各段同时跑，block 在对象存储里交接，背压挡住快的一方。CPU 段用 Task 池，模型段用 Actor 池（[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)、[《合成数据的批量生成》](/batch-synthetic-data-generation.html)）。
- **要看全部数据的段**（去重、全局排序、按键聚合）是同步屏障：上游全部跑完下游才开始，中间结果全部落盘，GPU 之间要直接通信（[《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html)）。
- **训练侧只要很少的读带宽**，但要求数据位置可定位、顺序确定、版本可校验（[《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html)）。

### 3. 续跑线：五篇各有一种「坏了从哪接着跑」

| 篇 | 坏了什么 | 怎样接着跑 | 保证 |
|---|---|---|---|
| 01 | 丢了 block | 血缘重算产出它的任务 | 只重算丢的部分；Ray 2.61 实验性 |
| 01、03 | 整个作业停了 | 作业二与改写用 `CheckpointConfig(id_column="id")` 按 id 跳过已写出的行；作业一按文件写输出，跳过已有输出的文件 | 按 id 跳过：写文件是两阶段提交，输出不重复，挂掉时那一批重算；按文件跳过，重跑只覆盖同名文件 |
| 02 | 某一条流水线失败 | 三条流水线之间都落盘，从坏的那一条的输入重跑；shuffle 组里一个 Actor 挂掉，整组重来 | 已落盘的不重算（签名写好后 LSH 坏了不重算签名） |
| 03 | 单行失败、引擎死掉 | `should_continue_on_error` 继续；引擎 Actor 退出，Ray 换新 Actor 重试 | 失败行带错误列交给下游 |
| 04 | 一页陷入重复输出、解析失败 | 引擎里检测重复，或判废后升温重试，最多 8 次后退回 `pdftotext` | 按页重试，不拖住整个 PDF |
| 05 | 训练中断、缩容、换数据 | 整数位置、规范节点、按 worker 或按行 id 存的状态 | 取决于位置的形态（第七章） |

Table: 五篇的续跑方式

### 4. 一个 id 走到底

文档 id 在四篇里反复出现，承担的是同一件事：让「哪一行已经处理过」可以被记住和比较。

- **01**：作业级 checkpoint 按 `id_column` 记下已写出的行，重启时跳过。
- **02**：`IdGenerator` 按文件分配连续的 int64 区间，删除清单就是一列 id，删除阶段按每个文件的 id 区间读清单、用 `isin` 过滤。
- **03**：改写的 checkpoint 同样按 id 跳过；它要求一行进一行出，所以四种格式各跑一个作业，或事先把每篇展开成四行。
- **04**：Ray Data 直接接 Ray Train 时，位置就是已交给训练的行 id；Megatron 不记 id，只记一个总数，所以数据一变就对不上。

| 概念 | 出现在 | 关系 |
|---|---|---|
| block | 01、03 | Ray Data 调度与交接的单位；checkpoint 按 block 写出后记下其中的 id |
| shuffle | 02、04 | 去重按键跨卡交换；训练侧的「shuffle」是样本顺序的随机排列，两者不是一回事 |
| 两阶段提交 | 01、03 | 写文件时 checkpoint 先写 pending、再写数据、再提交：输出不重复，计算是至少一次；写数据库才会重复写出 |
| 数据位置 | 04 | 整数、规范节点、worker 状态、行 id 四种形态，决定缩容和换数据能不能接上 |
| 推算 | 全部 | 资源与时间都按公开吞吐推算，落地前要先单卡、单核实测替换 |

Table: 贯穿各篇的概念及其关系

## 四、常见误区

| 误区 | 为什么错 | 正确的说法 | 出处 |
|---|---|---|---|
| GPU 段是数据管线的瓶颈 | 卡的吞吐是核的 45 倍，可 CPU 要处理的量是 GPU 的 11.5 倍，乘起来 CPU 核·小时约是卡·小时的 520 倍 | 先算「处理量 ÷ 单位吞吐」，本例 CPU 要约 5.6 万核·小时、GPU 约 85 H100 小时（都是推算） | [《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html) |
| 先打分再去重能少一个作业，更省事 | 打分的输入从 2.76 亿篇变成约 4.97 亿篇 | GPU 的算量是 1.8 倍（多约 80%），每张卡要约 287 个核喂 | [《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html) |
| tokenize 放进 GPU 的 Actor 更快 | 一个 Actor 一个进程，一张卡只有一个核 | 放在 Task 池，每张卡约 4 个核 | [《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html) |
| 去重也能挂进流式流水线 | 要看全部数据，shuffle 与连通分量要一组 GPU 直接通信 | 用一段一段执行的 Actor 池，中间结果落盘 | [《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html) |
| 模糊去重删掉的两篇一定很像 | 同桶即连边，连通分量有传递性 | Jaccard 0.25 的两篇也可能在同一个分量里；建边后不复核 | [《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html) |
| Curator 的 16 倍说明 GPU 在每一步都快 16 倍 | 16 倍是总时间，各段差得很远 | SEDD 论文在 100 GB 数据上量到：签名与分桶快约 45 倍，比较与合并只快约 4.7 倍 | [《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html) |
| `max_num_seqs` 越大，引擎同时跑得越多 | 同时跑多少条由 KV cache 能放多少 token 决定 | SmolLM2-1.7B 一卡约 245 条；Ray 里不写它只有 128 | [《合成数据的批量生成》](/batch-synthetic-data-generation.html) |
| 长输出拖慢整批只能截短 | 一个 Actor 一次只处理一个 batch 时，其余槽空等 | 让 Actor 同时处理几个 batch，32 条的模拟里利用率 42% → 81% | [《合成数据的批量生成》](/batch-synthetic-data-generation.html) |
| PDF 都要 OCR，全部上 GPU | 大部分 PDF 有文字层，CPU 抽取每页便宜几个数量级 | 先用分类器分流：FinePDFs 只把 28.6% 送 GPU，GPU 的账从约 91.2 万降到约 26.1 万 H100·小时（推算），压力转到 CPU | [《把 PDF 变成训练文本》](/pdf-to-training-text-cpu-extraction-and-gpu-ocr.html) |
| 按篇数配 15% 的合成数据，就是 15% 的 token | 合成数据每篇只有 360 token | 按 token 只占约 7% | [《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html) |
| 从对象存储训练要很大的读带宽 | 64 卡 8B 模型只要 2.1 MB/s（MFU 40% 假设） | 贵的是放大：Megatron 默认每个样本取 256 MiB | [《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html) |
| Megatron 的整数位置什么变化都接得上 | 它只记总数，不记每份读到哪 | DP 变化能接；改权重、加数据、换数据都接不上，而且不报错 | [《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html) |

Table: 常见误区与正确说法

## 五、通关自测

### A. 判断与计算（11 题）

1. 作业一处理 31.6 亿页，按每核每秒抽 20 页、抽取占 CPU 时间 79%，要多少核·小时？2496 个核要多久？
   <details markdown="1"><summary>答案</summary>
   抽取 31.6 亿 ÷ 20 ÷ 3600 ≈ 4.39 万核·小时，除以 0.79 ≈ 5.6 万核·小时；2496 核约 22 小时。每核每秒 20 页是假设；按 FineWeb 配置的下限，整个作业一每核每秒 11 页（已含规则，不再除 0.79），约 8.0 万核·小时、32 小时。
   </details>
2. 作业二每卡每秒打约 900 篇分，tokenize 单核每秒约 203 篇。每张卡要配几个核？一台 8 卡节点够不够？
   <details markdown="1"><summary>答案</summary>
   900 ÷ 203 ≈ 4.4，每张卡约 4 个核；8 卡约 36 个核，节点自带 112 个核够用。前提是 tokenize 在 Task 池里。
   </details>
3. 先打分再去重，GPU 要多算多少？为什么每张卡要 287 个核？
   <details markdown="1"><summary>答案</summary>
   打分输入从 2.76 亿篇变成约 4.97 亿篇，GPU 时间是 1.8 倍、多约 80%（约 153 对 85 H100 小时）。抽取和打分在一个作业里，每打一篇分上游要先抽约 6.36 页；一张卡每秒 900 篇，上游每秒要抽约 5730 页，按每核每秒 20 页要约 287 个核。
   </details>
4. 模糊去重 4.97 亿篇，按 Curator 的默认参数，签名和 LSH 行各多大？哪个要跨卡交换？
   <details markdown="1"><summary>答案</summary>
   签名每篇 260 个 32 位哈希 = 1040 B，合计 517 GB，本地算、落盘、不交换；LSH 每篇 20 行、每行约 48 B，合计 477 GB，分 4 轮、每轮约 119 GB，全部按 bucket 跨卡 shuffle。
   </details>
5. 一个桶里有 5 篇文档，Curator 连几条边？两篇 Jaccard 只有 0.25 的文档为什么会被删掉一篇？
   <details markdown="1"><summary>答案</summary>
   按排序后的 id 连成 4 条边。连通分量有传递性：A 与 B 同桶、B 与 C 同桶，A 与 C 即使一个 band 都不同也在同一个分量里，分量只留一篇。
   </details>
6. 1998 万篇改写成 4 种格式，平均输出 360 token，按每卡每秒 9200 token，32 张卡要多久？
   <details markdown="1"><summary>答案</summary>
   19.98M × 4 × 360 ≈ 288 亿 token；÷ 9200 ÷ 3600 ≈ 869 H100 小时；32 张卡约 27 小时。9200 是 FinePhrase 论文的数，不是本系列测的。
   </details>
7. SmolLM2-1.7B 每 token 的 KV 多大？KV cache 约 64.6 GB 时同时约跑多少条？
   <details markdown="1"><summary>答案</summary>
   2 × 24 层 × 32 个 KV 头 × 64 维 × 2 B = 192 KiB；64.6 GB 约放 32.8 万 token，每条在跑的序列平均约 1339 token，同时约 245 条。64.6 GB 里激活留 4 GB 是假设。
   </details>
8. 2623 亿 token 的 tokenize 要多少核·小时？词表大于 65500 时 `.bin` 多大？
   <details markdown="1"><summary>答案</summary>
   按在 2013 年笔记本 CPU 上单核实测的每秒约 39 万 token，约 187 核·小时；`int32` 每 token 4 字节，约 1.05 TB。
   </details>
9. 8B 模型、64 张 H100、MFU 40%，训练每秒读多少字节？Megatron 默认 `bin_chunk_nbytes` 时从对象存储取多少？
   <details markdown="1"><summary>答案</summary>
   64 × 989 TFLOPS × 0.4 ÷ (6 × 8e9) ≈ 52.7 万 token/s，× 4 B ≈ 2.1 MB/s；每秒约 64.4 个 8192 token 的样本；web 每个样本约 8193 ÷ 771 + 1 ≈ 11.6 篇，每篇取一整块 256 MiB，每秒约 750 次请求、约 187 GiB/s，放大约 9.5 万倍。MFU 40% 是假设，放大是读源码推出来的。
   </details>
10. global batch 896、micro batch 2，DP 64 → 56，Megatron 第 1000 步时 rank 0 拿哪几个样本？global batch 1024 行不行？
    <details markdown="1"><summary>答案</summary>
    consumed_train_samples = 896000。DP 64 时 rank 0 拿 896000、896001、896128、896129……共 14 个；DP 56 时拿 896000、896001、896112、896113……共 16 个；两边合起来都是 [896000, 896896)。1024 不能被 2 × 56 整除，不行。
    </details>
11. FinePDFs 有 12.87 亿个 PDF，按每个 13.2 页（假设）、每张 H100 每秒 5.17 页，全部走 GPU OCR 要多少 H100·小时？分类器只送 28.6% 时呢？省下的活去了哪里？
    <details markdown="1"><summary>答案</summary>
    12.87 亿 × 13.2 ≈ 170 亿页，÷ 5.17 页/秒 ÷ 3600 ≈ 91.2 万 H100·小时；只送 28.6% 约 26.1 万。其余 71.4% 在 CPU 上抽取，用 Docling 约 468 万核·小时，约是网页作业一的 80 倍；换 PyMuPDF4LLM 约 63 万（[《把 PDF 变成训练文本》](/pdf-to-training-text-cpu-extraction-and-gpu-ocr.html)）。
    </details>

### B. 跨篇综合（5 题）

1. 从 31.6 亿页到训练分片，CPU 与 GPU 各要多少？哪几篇的数加起来？
   <details markdown="1"><summary>答案</summary>
   CPU：作业一约 5.6 万核·小时、作业二的 tokenize 约 380 核·小时、交付的 tokenize 约 187 核·小时（[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)、[《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html)）。GPU：打分约 85 H100 小时、改写约 869 H100 小时（[《合成数据的批量生成》](/batch-synthetic-data-generation.html)），去重只有公开的总时间（[《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html)）。全部是推算，GPU 小时里改写占九成。
   </details>
2. 同一个 id 在去重、改写、训练三处各起什么作用？如果去重时 id 不唯一会怎样？
   <details markdown="1"><summary>答案</summary>
   去重：删除清单就是 id 列，按文件的 id 区间过滤；改写：checkpoint 按 id 跳过已写出的行；训练：Ray Data 直接接 Ray Train 时按 id 记已读的行。id 不唯一时，删除会误删同 id 的另一篇，改写的 checkpoint 会把没写出的行当成已写出而跳过，训练会少读。
   </details>
3. 合成改写跑完后又发现要重跑一遍去重（阈值改了），新的 web 写回原路径。对改写和训练各有什么影响？
   <details markdown="1"><summary>答案</summary>
   改写：Edu 子集是从去重结果里打分得到的，去重变了，打分与改写的输入都变了，要按新 id 判断哪些已改写过（[《合成数据的批量生成》](/batch-synthetic-data-generation.html)）。训练：文档行号全变，Megatron 的整数位置指向另一批文档，缓存描述里没有内容校验和，不会报错；新数据应写到新版本路径，checkpoint 里存清单的校验和（[《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html)）。
   </details>
4. 为什么去重夹在两个作业之间，而改写可以放进 Ray Data 的流式流水线？
   <details markdown="1"><summary>答案</summary>
   改写逐篇独立，一个 block 就能处理，和打分一样是 Actor 池里的模型段；去重要拿每篇和所有文档比，要按键全量 shuffle 和多卡连通分量，GPU Actor 之间要直接通信，只能一段一段执行（[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)第九章、[《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html)第六章）。
   </details>
5. 合成数据按篇数配了 15%，训练后发现效果不如预期。可能的原因有哪几个？各在哪一篇查？
   <details markdown="1"><summary>答案</summary>
   按 token 只占约 7%（[《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html)第五章）；生成质量问题：截断、过短、开头雷同没有过滤（[《合成数据的批量生成》](/batch-synthetic-data-generation.html)第六章）；中途加了这份数据，Megatron 的整数位置让它的前一部分被跳过（[《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html)第七章）。
   </details>

### C. 面试题（6 题）

1. 给你一份新的 Common Crawl 快照和一个 CPU 加 GPU 的集群，你怎样估算这条管线要多少机器、多少小时？
   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先列每一段的处理量：页数、去重前后的篇数、token 数；(2) 每一段单核或单卡实测吞吐，替换公开数字；(3) 工作量 = 处理量 ÷ 单位吞吐，CPU 与 GPU 分开算；(4) 按作业边界分配资源：去重切开两个作业，作业一只用 CPU；(5) 本例作业一约 5.6 万核·小时、打分约 85 H100 小时、改写约 869 H100 小时，都是推算；(6) 说明敏感项：按 FineWeb 配置的下限（整个作业一每核每秒 11 页）是 32 小时，按抽取每核每秒 20 页是 22 小时。
   **追问方向**：打分放在去重前还是后；每张卡配几个核；作业一能不能用 GPU 节点的 CPU。
   **好答案与一般答案的区别**：一般答案说「CPU 段多加机器」；好答案先算处理量和单位吞吐的乘积，指出 CPU 要的资源远多于 GPU，并标明哪些数是推算。

   </details>

2. 设计一个在多张 GPU 上跑的模糊去重。每一步的数据多大、怎样交换、怎样决定删哪篇？
   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 签名在各卡本地算、落盘，4.97 亿篇约 517 GB；(2) LSH 展开成 (id, bucket) 行约 477 GB，按 bucket 分轮 shuffle，控制每轮的显存；(3) 同桶按 id 排序连 k − 1 条边，去重后求多卡弱连通分量；(4) 每个分量 shuffle 到同一张卡，留一篇，写删除清单；(5) 删除阶段按文件的 id 区间过滤；(6) 代价：建边后不复核，分量有传递性。
   **追问方向**：边数的上下限；band 数与 S 曲线阈值；为什么不能放进流式执行器；CPU 版哪一步不能靠加机器变快。
   **好答案与一般答案的区别**：一般答案讲 MinHash 原理；好答案给出每一步的数据量和交换方式，并说明传递性带来的误删。

   </details>

3. 用一个 1.7B 的小模型改写 2000 万篇文档，怎样配置 vLLM 和 Ray Data 才能把卡跑满？
   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 一卡一个实例，数据并行；(2) 同时跑多少条看 KV cache：先算每 token 的 KV 和可用显存；(3) 显式写 `max_num_seqs`，Ray 里不写只有 128；(4) `batch_size × max_concurrent_batches` 不小于 `max_num_seqs`，一个 Actor 同时处理几个 batch，消化长输出；(5) 提示里把文档放在前面可以共用前缀缓存，但要验证质量；(6) 打开 checkpoint 和 `should_continue_on_error`，先跑 1% 看过滤后留下多少。
   **追问方向**：投机解码在满载时值不值；prefill 占多少；引擎死掉时 Actor 为什么自己退出。
   **好答案与一般答案的区别**：一般答案说「调大 batch」；好答案算出 KV cache 决定的并发上限，并指出 Ray 的默认值陷阱。

   </details>

4. 预训练跑到一半要从 64 卡缩到 56 卡，数据加载器要满足什么条件才能接着读？Megatron、Streaming、Energon、torchtitan 各怎样？
   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 位置是整数的框架，只要 global batch 能被新的 `micro_batch × DP` 整除；(2) Megatron 只存 `consumed_train_samples`，896 能被 112 整除就能接上；(3) Streaming 固定 `num_canonical_nodes`，global batch 不变且能被每次的设备数整除；(4) Energon 8.0.0 的 `redist` 要求 worker 总数能被新的 rank 数整除，或事先固定逻辑 worker 数；(5) torchtitan v0.5.0 拒绝；(6) 规划时就让 global batch 能被几种可能的卡数整除。
   **追问方向**：改 global batch 会怎样；预取中的 batch 怎么处理；逐样本可复现的条件。
   **好答案与一般答案的区别**：一般答案说「存 checkpoint 就行」；好答案区分整数位置与按 rank 存的状态，并给出整除条件。

   </details>

5. 训练中途想加一份新数据、改一下配比，怎样做才不重读、不漏读？
   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) Megatron 的整数只记总数，改权重后混合索引重建，本例 web、edu 各重读 1 万个、新数据前 2 万个被跳过；(2) `--phase-transition-iterations` 让新阶段从 0 数起，但每份数据也从头读，适合换一批新数据；(3) Energon 的 `migrate_dataloader_state()` 按数据集保留进度，新数据集加在末尾；(4) Ray Data 按行 id 记位置，不受比例影响，但 id 要跨来源唯一（edu 是 web 的子集，合成沿用原文 id，不加来源前缀会误跳），代价是存每一行的 id；(5) 比例尽量在正式训练前用小模型定下。
   **追问方向**：Streaming 改 stream 会怎样；数据被换掉时怎样发现；按篇配比与按 token 配比。
   **好答案与一般答案的区别**：一般答案说「改配置重启」；好答案指出整数位置在比例变化下会悄悄错位，并给出按数据集或按行记位置的替代。

   </details>

6. 训练从对象存储读数据，GPU 利用率周期性下降。你怎样判断是不是数据加载的问题？
   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先算需要的带宽：本例 64 卡只要 2.1 MB/s，带宽本身不会不够；(2) 看实际读了多少：Megatron 对样本里的每篇文档各发一次请求，默认 256 MiB 块下放大约 9.5 万倍（推算），请求每秒约 750 个；(3) 看请求延迟和每个 worker 的等待时间，而不是总带宽；(4) 改用 `msc://` 路径（只取需要的字节），或改代码把 `bin_chunk_nbytes` 调小，或把 1 TB 数据拷到本地 NVMe；(5) 启动阶段看 `.idx` 下载与索引构建（web 的 `.idx` 5.5 GB）；(6) Streaming 看预下载与本地缓存是否放得下。
   **追问方向**：首字节延迟与并发；分片大小怎么选；打乱粒度与读取方式的取舍。
   **好答案与一般答案的区别**：一般答案说「换更快的存储」；好答案先算需要量，再找放大从哪来。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出五篇各讲什么；知道 block、Actor 池、背压、LSH、连通分量、KV cache、`max_num_seqs`、`.bin` / `.idx`、`consumed_train_samples`、`num_canonical_nodes` 这些名词 |
| 掌握 | A 组能不翻书算出 9 题以上<br/>B 组能说出每题用了哪几篇的什么<br/>拿到一条新管线，能先列出处理量与单位吞吐、算出核·小时与 GPU 小时，并说出每段坏了从哪里接着跑 |
| 能教人 | C 组每题能给出全部要点并预判追问；能解释各篇里反直觉的结论（GPU 不是瓶颈、同桶即连边会误删、`max_num_seqs` 不等于并发、2.1 MB/s 也会慢、整数位置对配比变化毫无防备）为什么成立，并能说清哪些数是推算 |

Table: 掌握程度的判据

通关标准：A 组至少 9 题、B 组至少 4 题、C 组每题能说出一半以上要点。没过的部分回到第二章对应篇的「必记」，再回该篇正文的核心问题那一章。

## 六、下一步

本系列讲的是训练数据加工里和计算栈直接相关的那一层：一份语料在 CPU 与 GPU 混合的集群上怎样流过去、PDF 怎样分流解析、怎样交给训练。以下方向与它紧邻，但不在范围内：

- **数据怎么选**：规则与模型打分的标准、去重的阈值、配比与课程，是算法问题。本系列只用它们的结论，在[《预训练数据工程》](/pretraining-data-pipeline-dedup-filtering-and-mixture.html)里讲。
- **MinHash 与 LSH 的概率推导**：S 曲线从哪来、band 数怎样选。本系列只用公式算阈值，推导在[《去重：MinHash 与 LSH 的概率》](/deduplication-minhash-and-lsh-probabilities.html)。
- **训练侧的加载与恢复**：`.bin` / `.idx` 的布局、GPTDataset 的三个索引、可恢复的三条要求。本系列只补了产出这一端和缩容、换数据两类变化，原理在[《训练数据管线》](/training-data-pipeline-sample-to-token.html)。
- **图像与视频数据**：WebDataset、解码放 CPU 还是 GPU、预先算好的 latent。本系列只处理文本，多模态在[《多模态训练的数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)。
- **推理引擎内部**：调度器、KV cache 的分块与驱逐、投机解码的实现。本系列只讲它们在离线批量生成里怎样取值，机制在[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)。
- **存储层**：对象存储、并行文件系统与缓存层怎样选、怎样部署，见[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)。
- **数据治理**：许可、个人信息、数据血缘与审计。本系列只在产出清单里记版本与校验和，治理流程没有讲。
- 本系列在整张地图上的位置（Infra 地图的第 17 个系列，训练数据这条支线）见[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)。

回到总纲：[《训练数据工程：从一份网页快照到训练读到的样本》](/training-data-engineering.html)。

[^q0]: 五组：一条数据管线每段放 CPU 还是 GPU、各要多少、为什么切成两个作业、每张卡配几个核、背压与续跑；去重在多卡上每一步的数据量与交换、桶怎样变成删除清单、为什么会误删、CPU 版的瓶颈；合成数据要多少 GPU 小时、一个引擎怎样满载、长输出与故障怎样处理、生成后怎样筛；PDF 哪些走 CPU 抽取、哪些走 GPU OCR、截断的怎样补、一页重复输出怎样处理；交付给训练写成什么格式、比例在哪一层、读带宽与放大、缩容与换数据后怎样接着读。详见[第二章](#二逐篇回顾)。
[^q1]: 作业一约 5.6 万核·小时（推算），2496 核约 22 小时；打分约 85 H100 小时（折算），32 卡约 2.7 小时；卡的吞吐是核的 45 倍、CPU 的处理量是 GPU 的 11.5 倍；每张卡约 4 个核；去重 4.97 亿篇（推算）→ 2.76 亿篇，签名 517 GB、分桶 477 GB；改写 288 亿 token、约 869 H100 小时（按公开吞吐推算）、32 卡约 27 小时；每 token KV 192 KiB，一卡约 245 条；PDF 全走 GPU 约 91.2 万 H100·小时，分流后约 26.1 万（推算）；tokenize 约 187 核·小时，`.bin` 1.05 TB；按篇 0.60 / 0.25 / 0.15 = 按 token 0.594 / 0.336 / 0.069；64 卡只要 2.1 MB/s，Megatron 默认放大约 9.5 万倍（推算）；global batch 896 能被 112 和 128 整除。详见[第一章](#一总览)、[第三章](#三贯穿全系列的几条线)。
[^q2]: 用第五章的三段自测：A 组 11 题判断与计算（至少 9 题）、B 组 5 题跨篇综合（至少 4 题）、C 组 6 道面试题（每题说出一半以上要点）；D 组的表给出「读过 / 掌握 / 能教人」三级的表现。详见[第五章](#五通关自测)。
