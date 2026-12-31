---
layout: post
title: 训练数据工程：从一份网页快照到训练读到的样本（总纲）
subtitle: "Training Data Engineering: From One Web Crawl Snapshot to the Samples a Training Run Reads"
tags: [Data Pipeline, Ray, Deduplication, Synthetic Data, Training, AI, AI-Infra]
catalog: true
date: 2026-10-03 22:00:00
updated: 2026-12-31
---

> **更新 @2026-12-31**：本系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的软件版本有些发布于本文日期之后，见[版本基线](#版本基线)。

## 内容简介

《训练数据工程》是一组共五篇正文加一篇总结的支线系列，只讲数据加工里**和计算栈直接相关**的部分：一份原始语料在 CPU 与 GPU 混合的集群上怎样流过去，哪些步骤值得搬上 GPU，合成数据怎样当作一次批量推理来跑，PDF 这类要 OCR 的原料怎样分流，加工好的数据怎样交给训练任务、在几周的训练里不间断地读下去。

数据怎么选、去重的阈值和配比怎么定，是算法问题，由预训练系列的[《预训练数据工程》](/pretraining-data-pipeline-dedup-filtering-and-mixture.html)讲；本系列只讲这些决定定下之后，系统怎样把它做出来、做得快、中断了接得上。

整个系列跟着同一份语料走：

> **Common Crawl 的 CC-MAIN-2024-10 快照（2024 年 2 月 20 日至 3 月 5 日抓取，31.6 亿个网页，WARC 压缩后 90.36 TiB）。FineWeb 从它得到 2.76 亿篇英文文档、2126 亿个 GPT-2 token；FineWeb-Edu 按教育价值打分、留下 ≥ 3 分的 1998 万篇。在 4 台 8 卡 H100 加一组 CPU 节点上重做这条管线，再把高分文档改写成合成数据，最后交给一个 8B 模型的预训练任务：每一段该放在 CPU 还是 GPU 上？要多少机器、多少小时？中途坏了从哪里接着跑？**

规模取自 Common Crawl 与 FineWeb 公布的数字；集群配置是本系列设定的算例，所有时间都按公开的吞吐数字推算，注明来源和假设，不是实测。

## 缩写

{% include glossary-table.html series="training-data-engineering" %}

## 为什么写这个系列

前面的系列各自碰到过数据，但都只看到自己那一端：

- [《预训练数据工程》](/pretraining-data-pipeline-dedup-filtering-and-mixture.html)讲清了漏斗每一级留下多少、去重和过滤的数学、配比换算成 epoch，并算过一笔 CPU 账：15T token 的正文抽取约 347 万核·小时。它没有讲这些步骤在集群上怎样调度、哪些搬上 GPU。
- [《训练数据管线》](/training-data-pipeline-sample-to-token.html)讲训练任务一侧：Megatron 的 `.bin` / `.idx`、三个索引、按权重混合、断点续训的数据位置。它从「数据已经是 `.bin` 了」开始。
- [《多模态训练的数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)讲 WebDataset、Energon 与解码放在 CPU 还是 GPU，对象是图像和视频。
- 《大模型推理系统揭秘》讲 vLLM 怎样服务在线请求，离线批量推理只用一句话带过。

中间缺的一段是：一份几十 TiB 的原始语料，在一个既有 CPU 节点又有 GPU 节点的集群上，怎样被加工成训练任务能直接读的分片。这一段的计算量不小（FineWeb 的完整管线、FinePhrase 的合成数据各要上万 GPU 小时或几百万核·小时），而且 2024 年以后有两处变化让它和 GPU 绑在一起：模型打分和语义去重要跑模型；合成数据本身就是推理任务。

## 系列的整体主线

五篇沿着**同一份语料从原始网页到训练样本的路径**推进：先讲 CPU 与 GPU 两类资源怎样在一条流水线里共存（含 GPU 打分），再讲夹在两个作业之间的去重，然后是作为离线推理的合成数据；同一份抓取里的 PDF 是另一路原料，单独讲它的分流与 OCR；最后讲交接给训练。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本系列主线：CC-MAIN-2024-10 从原始网页到训练样本，每篇负责一段
flowchart TB
    N01["<b>01《CPU 与 GPU 混合的数据流水线》</b><br/>• 90 TiB WARC：抽取、语言识别、规则过滤在 CPU 上<br/>• 去重之后，FineWeb-Edu 分类器在 GPU 上打分<br/>• 约 5.6 万核·小时对 85 H100 小时<br/>• Ray Data 的流式执行、背压与续跑"]
    N02["<b>02《用 GPU 去重》</b><br/>• 精确、模糊、语义三种去重<br/>• 要看全部数据：shuffle 与连通分量<br/>• 约 4.97 亿篇 → 2.76 亿篇"]
    N03["<b>03《合成数据的批量生成》</b><br/>• 把 1998 万篇改写成四种格式<br/>• 约 869 H100 小时，32 张卡约 27 小时<br/>• 生成之后再筛一遍"]
    N04["<b>04《把 PDF 变成训练文本》</b><br/>• 12.87 亿个 PDF：CPU 抽取还是 GPU OCR<br/>• 分类器只把 28.6% 送 GPU<br/>• 截断重抓、重复输出、清理"]
    N05["<b>05《交付给训练》</b><br/>• tokenize 成分片、按比例混合<br/>• 版本：路径带版本号或表格式的快照<br/>• 从对象存储按分片读<br/>• 缩容、改配方、换数据之后接着读"]
    N01 -->|"作业一产出约 4.97 亿篇，去重后才进作业二"| N02
    N02 -->|"打分后高分文档只有 1998 万篇，用模型改写补量"| N03
    N03 -->|"同样是批量推理，换成按页 OCR"| N04
    N02 -->|"网页与高分子集加工完"| N05
    N03 -->|"合成数据加工完"| N05
    N04 -->|"PDF 文本是另一份来源"| N05
```

**说明**：

1. **CPU 与 GPU 要在一条流水线里共存。**正文抽取、语言识别、规则过滤是 CPU 活，打分、嵌入、生成是 GPU 活。本例的 CPU 作业约 5.6 万核·小时，GPU 打分只要约 85 H100 小时：一张卡的吞吐是一个核的 45 倍，可 CPU 要处理的量又是 GPU 的 11.5 倍，乘起来 CPU 的核·小时约是卡·小时的 520 倍。[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)以 Ray Data 为例讲两个作业怎样分、GPU 打分段怎样跑满、背压与续跑。
2. **去重夹在两个作业之间。**打分每篇独立，可以挂进流式流水线（[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)）；去重要拿每篇和所有文档比，瓶颈在跨卡 shuffle 和图算法，只能一段一段地跑。[《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html)讲精确、模糊、语义三种去重在多卡上每一步交换多少数据、怎样从桶变成「留一篇、删其余」。
3. **合成数据是一次离线推理。**[《合成数据的批量生成》](/batch-synthetic-data-generation.html)把改写 1998 万篇文档当作一个约 869 H100 小时（32 张卡约 27 小时）的推理任务：引擎旋钮、编排、故障续跑、生成后的过滤。
4. **PDF 是另一路原料。**[《把 PDF 变成训练文本》](/pdf-to-training-text-cpu-extraction-and-gpu-ocr.html)按 FinePDFs 的公开数字算账：纯解析、版面模型、端到端 OCR 每页的价钱差几个数量级；12.87 亿个 PDF 全走 GPU 约 91.2 万 H100·小时（推算），先用分类器只把 28.6% 送 GPU，再讲截断重抓、按页 OCR 的重复输出与解析后的清理。
5. **交付是数据管线和训练任务的接口。**[《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html)讲 tokenize 成什么格式、数据版本怎样管、比例在哪一层实现、从对象存储怎样读、中断和改变 DP 大小之后怎样接着读。

三条交织的线索：

- 资源线：CPU 核 · GPU · 内存与对象存储——每一段放在哪种资源上、要多少；
- 账本线：文档数 · token 数 · 小时——同一份 CC-MAIN-2024-10 每过一段剩下多少、花多少；
- 续跑线：一段作业跑到一半坏了，从哪里接着跑：流式作业靠 block 重算与作业级 checkpoint，去重靠一段一段落盘，批量生成靠请求级重试与按 id 跳过，训练侧靠数据位置。

### 整个系列的账

网页这条线的各篇用的是同一组数字，推算都从这里出发；PDF 那一路按 FinePDFs 的数字另算，放在最后一行：

| 阶段 | 输入 | 输出 | 工作量 | 设定的资源与时间 |
|---|---|---|---|---|
| 作业一：抽取与规则（CPU） | 9 万个 WARC，31.6 亿页 | 约 4.97 亿篇（推算） | 约 5.6 万核·小时 | 2496 核，约 22 小时 |
| 去重（GPU） | 约 4.97 亿篇 | 2.76 亿篇、2126 亿 token | 见《用 GPU 去重》 | 公开材料只有总时间 |
| 作业二：打分（GPU + CPU） | 2.76 亿篇 | Edu ≥ 3 分的 1998 万篇、约 209 亿 token | 约 85 H100 小时 | 32 张 H100，约 2.7 小时 |
| 合成改写（GPU） | 1998 万篇 × 4 种格式 | 约 288 亿 token | 约 869 H100 小时 | 32 张 H100，约 27 小时 |
| tokenize 与写出（CPU） | 三份合计约 2623 亿 token | 1.05 TB 的 `.bin` | 约 187 核·小时 | 一台 128 核机器约 1.5 小时 |
| PDF 解析（CPU + GPU，FinePDFs 的规模） | 12.87 亿个 PDF | 约 4.75 亿篇、3 万亿 token | 先分流后约 26.1 万 H100·小时、约 468 万核·小时（Docling；推算） | 未设定，只算总量 |

Table: 本系列的总账（推算）

**说明**：

- **打分放在去重之后**，与 FineWeb-Edu 相同。反过来先打分，GPU 要给 4.97 亿篇打分（约 153 H100 小时，是 1.8 倍，多约 80%），而且抽取和打分在一个作业里，每张卡要配约 287 个核。两种顺序的完整对比在[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)第二章。
- **去重前的 4.97 亿篇是推算的**：按 FineWeb 论文 96 个快照合计的去重留存比例 20/36 反推，对应 `fineweb.py` 里规则全部在去重之前的顺序；按论文的顺序（去重之后还有两组规则）约 6.6 亿篇。
- **合成改写的每卡每秒 9200 token** 来自 FinePhrase 论文（vLLM 0.8.4 加 suffix 投机解码），不是本系列测的。

## 章节结构与分章导读

### 1. CPU 与 GPU 混合的数据流水线

[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)以 Ray Data 2.61.0 为例，讲一条既有 CPU 段又有 GPU 段的流水线怎样跑起来。

核心问题是：

> **CC-MAIN-2024-10 的 9 万个 WARC 文件要在 CPU 上抽正文、过规则，去重之后再在 GPU 上用 FineWeb-Edu 分类器给 2.76 亿篇文档打分。两段各要多少核·小时、多少 GPU 小时，为什么不放进同一个作业？打分作业里，每张 H100 要配几个 CPU 核才不空等？各段同时跑时，中间结果怎样不撑爆内存？跑到第 14 个小时一台节点挂了，要从头重跑吗？**

### 2. 用 GPU 去重

[《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html)以 NeMo Curator v1.4.0 为例，讲精确、模糊、语义三种去重怎样在多张 GPU 上执行。

核心问题是：

> **给 4.97 亿篇文档做模糊去重，签名、分桶、边各有多大，哪一步要跨卡交换、交换多少？同一个桶里的几篇文档怎样变成「留一篇、删其余」，为什么相似度只有 0.25 的两篇也会被删掉一篇？语义去重比模糊去重多出来的 GPU 时间花在哪一步？FineWeb 在 CPU 上用 datatrove 做同一件事，哪一步只能单进程跑，GPU 版怎样把它拆开？**

### 3. 合成数据的批量生成

[《合成数据的批量生成》](/batch-synthetic-data-generation.html)以 Ray Data LLM 加 vLLM 为例，讲合成数据怎样当作一次离线推理来跑。

核心问题是：

> **把 1998 万篇文档用 SmolLM2-1.7B 改写成四种格式，要生成多少 token、多少 H100 小时，32 张卡跑多久？一个引擎实例怎样配才满载？几十个引擎实例由 Ray Data 编排时，一条长输出怎样不拖住整批？跑到一半坏了，已经生成的不重来，又不重复写出，怎样做到？生成出来的东西怎样筛？**

### 4. 把 PDF 变成训练文本

[《把 PDF 变成训练文本》](/pdf-to-training-text-cpu-extraction-and-gpu-ocr.html)以 FinePDFs 的公开数字和 olmOCR v0.4.27 为例，讲 PDF 这一路原料怎样分流到 CPU 抽取和 GPU OCR。

核心问题是：

> **12.87 亿个 PDF，为什么不能像网页一样全在 CPU 上抽，两条路每页各要多少？全部走 GPU OCR 要多少 H100 小时，先分流能省多少，又把多少活压到了 CPU 上？四分之一的 PDF 在抓取时被截断，怎样补全？GPU 那一段怎样把一页变成模型的输入，一页陷入重复输出时怎样不浪费整张卡？解析出来的文本还要清理什么，最后剩多少？**

### 5. 交付给训练

[《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html)讲数据管线的产出怎样变成训练任务读的分片，以及训练几周里怎样一直读下去。

核心问题是：

> **三份产出要按固定比例喂给一个 8B 模型的预训练，分片放在对象存储上。tokenize 要多少核·小时，写成什么格式、一片多大？比例在离线写入时定，还是训练时按权重读？64 个 rank 同时从对象存储读，交付方要为它准备什么？训练中断后 DP 从 64 降到 56，数据位置还能接上吗？中途改了比例、加进一份新的合成数据，或者数据在原路径上被换掉了呢？**

### 6. 系列总结与通关自测

[《系列总结与通关自测》](/training-data-engineering-series-recap-and-self-test.html)不讲新内容：把五篇压成一张「问题 → 结论 → 必记数字」的表并逐篇回顾，拎出贯穿全系列的几条线与常见误区，然后给一套三段式通关自测：十道判断与计算、五道跨篇综合、若干道面试题，答案各自折叠，附「读过 / 掌握 / 能教人」的判据。各篇末尾的自测检验的是一篇读懂了没有，这一篇检验的是五篇能不能连起来用；读完正文再做。

## 第一遍怎么读

只想建立系统视角、不打算马上动手的读者，第一遍按下表读，其余章节留到要用时再查：

| 篇 | 必读 | 可以先跳过 |
|---|---|---|
| 总纲 | 「整个系列的账」 | 与已有文章的分工 |
| [《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html) | 第二章（两个作业的账、打分放在去重前还是后）、第五章（GPU 打分段）、第六章第 2 节（三条背压规则） | 第三、四章的执行器内部、第九章 |
| [《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html) | 第二章（每一步的数据量）、第四章第 1、4、5 节（落盘、shuffle、边与连通分量）、第六章第 1 节（为什么一段一段执行） | 第三章、第五章第 2、3 节、第七章 |
| [《合成数据的批量生成》](/batch-synthetic-data-generation.html) | 第二章（一次生成的账）、第三章第 2、3 节（KV cache、前缀缓存）、第四章第 2 节（长输出）、第五章 | 第三章第 4 节、第七章 |
| [《把 PDF 变成训练文本》](/pdf-to-training-text-cpu-extraction-and-gpu-ocr.html) | 第四章（两条路每页多少）、第五章（先分流再解析）、第六章第 3 节（重复输出） | 第二章第 2 节、第四章第 4 节、第七章第 1、2 节 |
| [《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html) | 第二章第 4 节（版本）、第五章（比例在哪一层）、第七章第 1、2、5 节（数据位置、DP 64 → 56、改比例） | 第四章、第六章第 1、2 节、第七章第 3、4 节、第八章 |

Table: 第一遍必读的章节

读完这些，再看[《系列总结与通关自测》](/training-data-engineering-series-recap-and-self-test.html)的第一章总览表，能把每篇的结论和数字对上就够了。

## 与已有文章的分工

| 主题 | 已经讲过 | 本系列接在哪里 |
|---|---|---|
| 漏斗每级留多少、规则与模型打分的标准、MinHash / LSH 数学、配比换算成 epoch、合成数据的动机与风险、管线 CPU 账 | [《预训练数据工程》](/pretraining-data-pipeline-dedup-filtering-and-mixture.html) 第二至六章 | 只引用结论与数字；本系列讲同样的步骤在集群上怎样执行、哪些上 GPU |
| MinHash 与 LSH 的概率推导 | 《LLM 时代的经典机器学习》的[《去重》](/deduplication-minhash-and-lsh-probabilities.html) | 不重推；《用 GPU 去重》讲这些步骤在多卡上的数据流 |
| `.bin` / `.idx`、三个索引、按权重贪心混合、多阶段、打包、流式读取、断点续训的三条要求、Megatron / torchtitan / DeepSpeed 的数据位置 | [《训练数据管线》](/training-data-pipeline-sample-to-token.html) 第二到七章 | 《交付给训练》从交付数据的一方讲：分片怎样产出、版本怎样管、比例在哪层实现；那篇讲过的混合算法、带宽与读放大只取结论。换卡数、换数据之后怎样接着读，那篇以 Megatron 为主，这里把 Megatron、Streaming、Energon、torchtitan 放在一起对照 |
| WebDataset、Energon 的索引与恢复、解码放 CPU 还是 GPU | [《多模态训练的数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html) 第二至四、八章 | 不再讲图像视频；《交付给训练》只补 Energon 8.0.0 的拓扑迁移 |
| Ray 的 Task / Actor / 对象存储 / 所有权、KubeRay | RL 系列[《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html) 第三、四章（第二章只用一句话提到 Ray Data） | 《CPU 与 GPU 混合的数据流水线》从 block 和流式执行讲起，对象存储只给链接 |
| vLLM 的离线入口 `LLM`、调度、调优 | vLLM 系列《架构总览》（离线入口一节）与《线上调优》 | 《合成数据的批量生成》只讲离线吞吐相关的旋钮和外层编排 |
| 数据集的读路径、缓存层、对象存储 | 《集群与资源》[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) 第二章 | 《交付给训练》讲训练读分片时对象存储的请求数、启动时的突发请求与本地缓存 |

Table: 本系列与已有文章的分工

## 前置要求与说明

### 前置要求

- 知道预训练数据管线有哪些步骤、各自的目的（[《预训练数据工程》](/pretraining-data-pipeline-dedup-filtering-and-mixture.html)，算法地图）；
- 知道 Ray 的 Task、Actor 与对象存储（RL 系列[《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html)）；
- 知道训练任务怎样读数据、断点续训要存什么（[《训练数据管线》](/training-data-pipeline-sample-to-token.html)第二到六章）；
- 知道 vLLM 的连续批处理与 KV cache（《大模型推理系统揭秘》前几篇）。

### 版本基线

- Ray 2.61.0（2026-12-05 发布），Ray Data 与 `ray.data.llm`；
- NeMo Curator v1.4.0（2026-10-09），依赖 RAPIDS 26.8（cuDF、cuML、cuGraph、RapidsMPF）；
- vLLM v0.35.0（2026-12-08）；
- Megatron Core v0.21.0（2026-12-17）、Megatron-Energon 8.0.0（2026-11-27）、torchtitan v0.5.0（2026-12-22）、MosaicML Streaming v0.13.0（2025-07-15）；
- datatrove v0.11.0（2026-12-10），只作对照；
- 文档解析：olmOCR v0.4.27、Docling 2.159.2，数字取自 FinePDFs 数据集卡 v1.5.0；
- 只作对照的执行方式与工具：Daft 0.7.26、Data-Juicer 1.6.4、Spark 加 RAPIDS Accelerator 26.12.0；数据版本：Apache Iceberg 1.12.0、Lance 15.0.0；
- 硬件：H100 SXM 80 GB；集群配置是本系列设定的算例。

## 最终目标

读完这五篇，接手一条训练数据管线时能回答：

| 问题 | 去哪一篇 |
|---|---|
| 这条流水线每段放 CPU 还是 GPU、各要多少？打分放在去重前还是后？为什么 GPU 利用率上不去、内存爆了？ | [《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html) |
| 去重在多卡上每一步交换多少数据？为什么不能挂进流式流水线？ | [《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html) |
| 生成一批合成数据要多少 GPU 小时？怎样跑满、怎样续跑、怎样筛？ | [《合成数据的批量生成》](/batch-synthetic-data-generation.html) |
| 一批 PDF 哪些走 CPU 抽取、哪些走 GPU OCR，要多少卡、多少核？截断的怎样补？ | [《把 PDF 变成训练文本》](/pdf-to-training-text-cpu-extraction-and-gpu-ocr.html) |
| 交给训练的数据写成什么样？比例在哪里实现？中断、缩容、换数据之后怎样接着读？ | [《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html) |

Table: 五个问题与它们各自的那一篇

读完五篇正文后，用[《系列总结与通关自测》](/training-data-engineering-series-recap-and-self-test.html)检验能不能把它们连起来用。
