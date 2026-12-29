---
layout: post
title: 训练数据工程：从一份网页快照到训练读到的样本（总纲）
subtitle: "Training Data Engineering: From One Web Crawl Snapshot to the Samples a Training Run Reads"
date: 2026-10-12 21:00:00
tags: [Data Pipeline, Ray, Deduplication, Synthetic Data, Training, AI, AI-Infra]
catalog: true
---

> 这是大纲草稿：只有内容简介、主线、分章导读与大纲附注，正文等大纲确认后再写。日期是占位日期。

## 内容简介

《训练数据工程》是一组共四篇正文加一篇总结的支线系列，只讲数据加工里**和计算栈直接相关**的部分：一份原始语料在 CPU 与 GPU 混合的集群上怎样流过去，哪些步骤值得搬上 GPU，合成数据怎样当作一次批量推理来跑，加工好的数据怎样交给训练任务、在几周的训练里不间断地读下去。

数据怎么选、去重的阈值和配比怎么定，是算法问题，由预训练系列的[《预训练数据工程》](/pretraining-data-pipeline-dedup-filtering-and-mixture.html)讲；本系列只讲这些决定定下之后，系统怎样把它做出来、做得快、中断了接得上。

整个系列跟着同一份语料走：

> **Common Crawl 的 CC-MAIN-2024-10 快照（2024 年 2 月 20 日至 3 月 5 日抓取，31.6 亿个网页，WARC 压缩后 90.36 TiB）。FineWeb 从它得到 2.76 亿篇英文文档、2126 亿个 GPT-2 token；FineWeb-Edu 按教育价值打分、留下 ≥ 3 分的 1998 万篇。在 4 台 8 卡 H100 加一组 CPU 节点上重做这条管线，再把高分文档改写成合成数据，最后交给一个 8B 模型的预训练任务：每一段该放在 CPU 还是 GPU 上？要多少机器、多少小时？中途坏了从哪里接着跑？**

规模取自 Common Crawl 与 FineWeb 公布的数字；集群配置是本系列设定的算例，所有时间都按公开的吞吐数字推算，注明来源和假设，不是实测。

## 为什么写这个系列

前面的系列各自碰到过数据，但都只看到自己那一端：

- [《预训练数据工程》](/pretraining-data-pipeline-dedup-filtering-and-mixture.html)讲清了漏斗每一级留下多少、去重和过滤的数学、配比换算成 epoch，并算过一笔 CPU 账：15T token 的正文抽取约 69 万核·小时。它没有讲这些步骤在集群上怎样调度、哪些搬上 GPU。
- [《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)讲训练任务一侧：Megatron 的 `.bin` / `.idx`、三个索引、按权重混合、断点续训的数据位置。它从「数据已经是 `.bin` 了」开始。
- [《多模态训练的数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)讲 WebDataset、Energon 与解码放在 CPU 还是 GPU，对象是图像和视频。
- 《大模型推理系统揭秘》讲 vLLM 怎样服务在线请求，离线批量推理只用一句话带过。

中间缺的一段是：一份几十 TiB 的原始语料，在一个既有 CPU 节点又有 GPU 节点的集群上，怎样被加工成训练任务能直接读的分片。这一段的计算量不小（FineWeb 的完整管线、FinePhrase 的合成数据各要上万 GPU 小时或几十万核·小时），而且 2024 年以后有两处变化让它和 GPU 绑在一起：模型打分和语义去重要跑模型；合成数据本身就是推理任务。

## 系列的整体主线

四篇沿着**同一份语料从原始网页到训练样本的路径**推进：先讲 CPU 与 GPU 两类资源怎样在一条流水线里共存，再讲搬上 GPU 的两类作业（看全部数据的去重、逐条的打分与生成），最后讲交接给训练。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本系列主线：CC-MAIN-2024-10 从原始网页到训练样本，每篇负责一段
flowchart TB
    N01["<b>01《CPU 与 GPU 混合的数据流水线》</b><br/>• 90 TiB WARC：抽取、语言识别、规则过滤在 CPU 上<br/>• 打分模型在 GPU 上，两边吞吐差几个量级<br/>• Ray Data 的流式执行、背压与续跑"]
    N02["<b>02《用 GPU 去重和打分过滤》</b><br/>• 去重要看全部数据：shuffle 与连通分量<br/>• 打分逐条独立：分类器推理的吞吐<br/>• 2.76 亿篇 → Edu ≥ 3 分的 1998 万篇"]
    N03["<b>03《合成数据的批量生成》</b><br/>• 把 1998 万篇改写成四种格式<br/>• 一次几千 GPU 小时的离线推理<br/>• 生成之后再筛一遍"]
    N04["<b>04《交付给训练》</b><br/>• tokenize 成分片、按比例混合<br/>• 从对象存储流式读<br/>• 中断与改变 DP 大小之后接着读"]
    N01 -->|"流水线能跑了，最重的两类 GPU 作业单独讲"| N02
    N02 -->|"高分文档太少，用模型改写补量"| N03
    N02 -->|"网页数据加工完"| N04
    N03 -->|"合成数据加工完"| N04
```

**说明**：

1. **CPU 与 GPU 要在一条流水线里共存。**正文抽取、语言识别、规则过滤是 CPU 活，打分、嵌入、生成是 GPU 活；两类资源的吞吐差几个量级，一条流水线要让两边都不空等、中间结果又不撑爆内存。[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)以 Ray Data 为例讲流式执行、按资源分配、背压与续跑。
2. **搬上 GPU 的作业分两类。**去重要看全部数据，瓶颈在跨卡 shuffle 和图算法；打分每篇独立，瓶颈在模型推理的 batch。[《用 GPU 去重和打分过滤》](/gpu-deduplication-and-quality-scoring.html)讲两类作业各在 GPU 上快在哪里、为什么一个能挂进流式流水线、一个不能。
3. **合成数据是一次离线推理。**[《合成数据的批量生成》](/batch-synthetic-data-generation.html)把改写 1998 万篇文档当作一个几千 GPU 小时的推理任务：引擎旋钮、编排、故障续跑、生成后的过滤。
4. **交付是数据管线和训练任务的接口。**[《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html)讲 tokenize 成什么格式、比例在哪一层实现、从对象存储怎样读、中断和改变 DP 大小之后怎样接着读。

三条交织的线索：

- 资源线：CPU 核 · GPU · 内存与对象存储——每一段放在哪种资源上、要多少；
- 账本线：文档数 · token 数 · 小时——同一份 CC-MAIN-2024-10 每过一段剩下多少、花多少；
- 续跑线：一段作业跑到一半坏了，从哪里接着跑，四篇各有一种答案（block 重算、作业级 checkpoint、请求级重试、训练侧的数据位置）。

## 章节结构与分章导读

### 1. CPU 与 GPU 混合的数据流水线

[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)以 Ray Data 2.61.0 为例，讲一条既有 CPU 段又有 GPU 段的流水线怎样跑起来。

核心问题是：

> **CC-MAIN-2024-10 的 9 万个 WARC 文件要先在 CPU 上抽正文、识别语言、过规则，再在 GPU 上过打分模型。两段的每秒处理量差几个量级，怎样分配 CPU 核和 GPU，才能让 GPU 不空等、中间结果又不撑爆内存？跑了十几个小时后一台节点挂了，要从头重跑吗？**

### 2. 用 GPU 去重和打分过滤

[《用 GPU 去重和打分过滤》](/gpu-deduplication-and-quality-scoring.html)以 NeMo Curator v1.4.0 为例，讲去重与打分搬上 GPU 之后各快在哪里。

核心问题是：

> **NeMo Curator 公布的模糊去重在 3 台 H100 节点上从 10.7 小时降到 0.65 小时。这 16 倍快在算签名、LSH 分桶的 shuffle，还是连通分量？给 2.76 亿篇文档跑一遍教育价值分类器要多少 GPU 小时，为什么要先按长度排序？去重为什么不能像打分那样挂进上一篇的流式流水线？**

### 3. 合成数据的批量生成

[《合成数据的批量生成》](/batch-synthetic-data-generation.html)以 Ray Data LLM 加 vLLM 为例，讲合成数据怎样当作一次离线推理来跑。

核心问题是：

> **把 CC-MAIN-2024-10 里 Edu ≥ 3 分的 1998 万篇文档用 SmolLM2-1.7B 改写成四种格式，要生成多少 token、多少 H100 小时？几十张卡跑几天，怎样一直满载、中途坏了不重来？生成出来的东西怎样筛掉坍缩和重复？**

### 4. 交付给训练

[《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html)讲数据管线的产出怎样变成训练任务读的分片，以及训练几周里怎样一直读下去。

核心问题是：

> **网页数据、高分子集、合成数据三份产出要按固定比例喂给一个 8B 模型的预训练，数据放在对象存储上。数据要写成什么格式、多大一片？比例在离线写入时定，还是训练时按权重读？训练中断后 DP 从 64 降到 56，数据位置还能接上吗？中途加进一份新的合成数据呢？**

## 与已有文章的分工

| 主题 | 已经讲过（文件 · 章节） | 本系列接在哪里 |
|---|---|---|
| 漏斗每级留多少、规则与模型打分的标准、MinHash / LSH 数学、配比换算成 epoch、合成数据的动机与风险、管线 CPU 账 | 《预训练数据工程》`2026-04-15-pretraining-data-pipeline-dedup-filtering-and-mixture.md` 第二至六章 | 只引用结论与数字；本系列讲同样的步骤在集群上怎样执行、哪些上 GPU |
| MinHash 与 LSH 的概率推导 | 《LLM 时代的经典机器学习》的《去重》`2026-03-12-deduplication-minhash-and-lsh-probabilities.md` | 不重推；《用 GPU 去重和打分过滤》讲这些步骤在多卡上的数据流 |
| `.bin` / `.idx`、三个索引、按权重贪心混合、多阶段、打包、流式读取、断点续训的三条要求、Megatron / torchtitan / DeepSpeed 的数据位置 | 《训练稳定性与数据管线》`2026-07-14-training-stability-and-data-pipeline.md` 第六、七章 | 《交付给训练》只讲它没讲的：分片怎样产出、比例在哪层实现、改变 DP 大小与数据版本变化 |
| WebDataset、Energon 的索引与恢复、解码放 CPU 还是 GPU | 《多模态训练的数据管线》`2026-08-25-multimodal-training-data-pipeline-decoding-and-latent-caching.md` 第二至四、八章 | 不再讲图像视频；《交付给训练》只补 Energon 8.0.0 的拓扑迁移 |
| Ray 的 Task / Actor / 对象存储 / 所有权、KubeRay | RL 系列《Kubernetes 上的 Ray》`2026-08-01-ray-actors-placement-groups-and-kuberay.md` 第三、四章（第二章只用一句话提到 Ray Data） | 《CPU 与 GPU 混合的数据流水线》从 block 和流式执行讲起，对象存储只给链接 |
| vLLM 的离线入口 `LLM`、调度、调优 | vLLM 系列《架构总览》（离线入口一节）与《线上调优》 | 《合成数据的批量生成》只讲离线吞吐相关的旋钮和外层编排 |
| 数据集的读路径、缓存层、对象存储 | AI 平台工程《存储与 checkpoint I/O》`2026-10-09-storage-and-checkpoint-io.md` 第二章 | 《交付给训练》讲训练读分片时对象存储的请求数、首字节延迟与本地缓存 |

Table: 本系列与已有文章的分工

## 前置要求与说明

### 前置要求

- 知道预训练数据管线有哪些步骤、各自的目的（[《预训练数据工程》](/pretraining-data-pipeline-dedup-filtering-and-mixture.html)，算法地图）；
- 知道 Ray 的 Task、Actor 与对象存储（RL 系列[《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html)）；
- 知道训练任务怎样读数据、断点续训要存什么（[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)第六、七章）；
- 知道 vLLM 的连续批处理与 KV cache（《大模型推理系统揭秘》前几篇）。

### 版本基线

- Ray 2.61.0（2026-12-05 发布），Ray Data 与 `ray.data.llm`；
- NeMo Curator v1.4.0（2026-10-09），依赖 RAPIDS 26.8（cuDF、cuML、cuGraph、RapidsMPF）；
- vLLM v0.36.0（2026-12-25）；
- Megatron Core v0.21.0（2026-12-17）、Megatron-Energon 8.0.0（2026-11-27）、torchtitan v0.5.0（2026-12-22）、MosaicML Streaming v0.13.0（2025-07-15）；
- datatrove v0.11.0（2026-12-10），只作对照；
- 硬件：H100 SXM 80 GB；集群配置是本系列设定的算例。

## 最终目标

读完这四篇，接手一条训练数据管线时能回答：

| 问题 | 去哪一篇 |
|---|---|
| 这条流水线每段放 CPU 还是 GPU、各要多少？为什么 GPU 利用率上不去、内存爆了？ | [《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html) |
| 去重、打分值不值得上 GPU？要几台、几小时？ | [《用 GPU 去重和打分过滤》](/gpu-deduplication-and-quality-scoring.html) |
| 生成一批合成数据要多少 GPU 小时？怎样跑满、怎样续跑、怎样筛？ | [《合成数据的批量生成》](/batch-synthetic-data-generation.html) |
| 交给训练的数据写成什么样？比例在哪里实现？中断、缩容、换数据之后怎样接着读？ | [《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html) |

Table: 四个问题与它们各自的那一篇

## 大纲附注（写正文时删除）

### 4 篇的划分：一处建议

作者确认的四篇按管线顺序排，整体合理。有一处建议调整，供作者定：

- **问题**：「打分」和「去重」放在同一篇，但两者在系统上是两类作业。打分逐条独立，是一个挂在流式流水线里的 GPU 推理段，和第一篇的 GPU 段是同一件事；去重要看全部数据，靠跨卡 shuffle 和图算法，NeMo Curator v1.4.0 也只允许它在 `RayActorPoolExecutor` 上跑（`FuzzyDeduplicationWorkflow.run` 对别的执行器直接报错）。放在一篇里，第二篇要讲两套机制，第一篇的 GPU 段又缺一个真实的例子。
- **替代方案**：第一篇的 GPU 段就用质量分类器打分（流水线变成「抽取 → 语言识别 → 规则 → GPU 打分 → 写出」，这正是 FineWeb-Edu 的做法）；第二篇改为《用 GPU 去重》，讲精确、模糊、语义三种去重的多卡实现。
- **按 4 篇交付时的处理**：第二篇以「两类 GPU 作业：看全部数据的去重与逐条的打分」为组织轴，第一篇把打分模型当作一个不展开的 GPU 段，打分的吞吐细节留在第二篇。

### 关键资料与版本

- Common Crawl CC-MAIN-2024-10：[数据页](https://data.commoncrawl.org/crawl-data/CC-MAIN-2024-10/index.html)与[发布公告](https://commoncrawl.org/blog/february-march-2024-crawl-archive-now-available)（2024-03-11）：31.6 亿页、未压缩 424.7 TiB、WARC 90.36 TiB / 90000 个文件、WET 8.40 TiB。
- FineWeb 该快照：[数据卡](https://huggingface.co/datasets/HuggingFaceFW/fineweb)的逐快照表（581.3 GB、212.6B GPT-2 token），datasets-server 给出 275,924,241 行、Parquet 624,181,992,764 字节；FineWeb-Edu 该快照 19,983,600 行、61,337,371,523 字节。
- FineWeb 论文 [arXiv:2406.17557](https://arxiv.org/abs/2406.17557)；FinePhrase 论文 [arXiv:2604.13977](https://arxiv.org/abs/2604.13977)（COLM 2026，表 10 与第 6 节：486B token、约 14,700 H100 小时、约 9,200 token/s/GPU）。
- NeMo Curator v1.4.0 [README](https://github.com/NVIDIA-NeMo/Curator/tree/v1.4.0) 的吞吐表（模糊去重 10.7 h → 0.65 h、1/2/4 节点 2.05 / 1.01 / 0.50 h），来源是其 scaling 文档。
- Ray 2.61.0 的 `doc/source/data/`（internals、fault-tolerance、execution-configurations、working-with-llms、mixing-data、benchmark）与 `python/ray/data/_internal/execution/`。
- 本机已稀疏检出（只读）：`/Users/argan/Code/ray-v2.61.0`、`nemo-curator-v1.4.0`、`vllm-v0.36.0`、`megatron-core-v0.21.0`、`megatron-energon-v8.0.0`、`torchtitan-v0.5.0`、`mosaicml-streaming-v0.13.0`、`datatrove-v0.11.0`、`datadesigner-v1.2.0`。

### 没核实到的

- CC-MAIN-2024-10 在 FineWeb 管线里每一级（抽取后、语言识别后、规则后、去重前）各剩多少：FineWeb 只公布了最终产出；写正文时去读 FineWeb 论文与 datatrove 的 `examples/fineweb.py` 的统计输出，找不到就只给首尾两端。
- NeMo Curator 16 倍那组数字的「RedPajama v2 子集」有多大、CPU 对照是哪个实现：README 指向 NVIDIA 的 scaling 文档，第三方转述给了 8 TB / 120 h 一类数字，口径不一，还没读到原文。
- Ray Data LLM 比直接用 vLLM `LLM` 吞吐高约 2 倍：只有 Anyscale 的博客，没有独立复现；正文只当作厂商数字引用或不引用。

### 需要作者定的问题

1. **打分放第一篇还是第二篇**（见上）。建议：放第一篇，第二篇改名《用 GPU 去重》。
2. **合成数据篇用哪个 vLLM 版本**：Ray 2.61.0 的 `ray[llm]` 钉在 vLLM 0.34.0，NeMo Curator v1.4.0 钉在 vLLM 0.22.0，最新稳定版是 v0.36.0。建议：引擎机制按 v0.36.0 写，`ray.data.llm` 的配置按 Ray 2.61.0 写，并在文中写明它默认装的是 0.34.0。
3. **系列 key 与名字**：在本分支加了 `training-data-engineering`（number 17，名字「训练数据工程：从一份网页快照到训练读到的样本」），主会话拆分平台系列时可以改。
4. **每篇是否要配套脚本**：这台机器没有 GPU，Ray Data 的 CPU 段可以在笔记本上跑一个缩小的例子（几个 WARC 文件）。建议：只给第一、四篇各写一个 CPU 能跑的小脚本，第二、三篇写「动手（建议）」。

