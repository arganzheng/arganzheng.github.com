---
layout: slides
title: "训练数据工程：从一份网页快照到训练读到的样本"
subtitle: "系列精华 · 先算账，再定每一段放在 CPU 还是 GPU、怎样执行、坏了怎样接着跑"
permalink: /slides/training-data-engineering.html
series: training-data-engineering
date: 2026-10-23 23:30:00 +0800
author: arganzheng
description: "《训练数据工程》系列的分享用幻灯片：CC-MAIN-2024-10 从 31.6 亿页到训练分片的账、Ray Data 上 CPU 与 GPU 两个作业、多卡模糊去重的数据量与连通分量、合成数据的批量生成、PDF 的分流与 OCR、分片与配比、对象存储读取的放大、缩容与换数据后怎样接着读。"
theme: white
transition: slide
---

## 系列回答的问题

> **一份 31.6 亿页的网页快照，在 CPU 加 GPU 的集群上怎样变成训练读到的样本？每一段放在哪、要多少、坏了从哪接着跑？**

| 阶段 | 输入 → 输出 | 工作量（推算） |
|---|---|---|
| 作业一：抽取与规则 | 31.6 亿页 → 约 4.97 亿篇 | 约 5.6 万核·小时 |
| 去重 | 约 4.97 亿篇 → 2.76 亿篇 | 只有公开的总时间 |
| 作业二：打分 | 2.76 亿篇 → 1998 万篇 | 约 85 H100 小时 |
| 合成改写 | 1998 万篇 × 4 → 288 亿 token | 约 869 H100 小时 |
| tokenize 与写出 | 2623 亿 token → 1.05 TB | 约 187 核·小时 |
| PDF 解析（FinePDFs 的规模） | 12.87 亿个 PDF → 约 4.75 亿篇 | 约 26.1 万 H100 小时、468 万核·小时 |

表：全系列的账（推算）

<aside class="notes" markdown="1">
总纲：/training-data-engineering.html。语料是 Common Crawl 的 CC-MAIN-2024-10；FineWeb 公布了 2.76 亿篇、2126 亿 GPT-2 token，FineWeb-Edu 公布了 1998 万篇。
表里的工作量都是推算：作业一按每核每秒抽 20 页（假设）；4.97 亿篇按 FineWeb 全量的去重留存比例 20/36 反推（规则全部在去重之前；按论文的顺序约 6.6 亿篇）；打分由 FineWeb-Edu 公布的「15T token 用 6000 H100 小时」折算；改写按 FinePhrase 论文的每卡每秒 9200 token（vLLM 0.8.4 加投机解码）；tokenize 按在 2013 年笔记本 CPU（i7-4770HQ）上的单核实测。
</aside>

---

## 这个系列的一句话主张

> **先算账**，再决定每一段放在 CPU 还是 GPU、怎样执行、坏了怎样接着跑。

- 资源配比看「处理量 ÷ 单位吞吐」：卡是核的 45 倍，CPU 的量是 GPU 的 11.5 倍
- 能不能流式执行，看这一段是否只看手里的一小块数据
- 续跑看位置怎样记：block、文件、行 id、一个整数
- 推算出来的数要先用单核、单卡实测替换

<aside class="notes" markdown="1">
一张卡每秒约 900 篇，是一个核每秒 20 页的 45 倍；CPU 要处理 31.6 亿页，是 GPU 处理的 2.76 亿篇的 11.5 倍。乘起来，只算抽取 CPU 的核·小时约是卡·小时的 520 倍。
系列总结：/training-data-engineering-series-recap-and-self-test.html。
</aside>

---

## 五篇怎么连起来

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：本系列主线：CC-MAIN-2024-10 从原始网页到训练样本
flowchart TB
    N01["01 CPU 与 GPU 混合的流水线<br/>作业一约 5.6 万核·小时，作业二约 85 H100 小时"]
    N02["02 用 GPU 去重<br/>约 4.97 亿篇 → 2.76 亿篇"]
    N03["03 合成数据批量生成<br/>约 869 H100 小时"]
    N04["04 把 PDF 变成训练文本<br/>先分流，只送 28.6% 上 GPU"]
    N05["05 交付给训练<br/>分片、版本、配比、接着读"]
    N01 -->|"作业一的产出先去重，再进作业二打分"| N02
    N02 -->|"高分文档改写补量"| N03
    N03 -->|"同样是批量推理，换成按页 OCR"| N04
    N02 -->|"网页与高分子集"| N05
    N03 -->|"合成数据"| N05
    N04 -->|"PDF 文本"| N05
```

<aside class="notes" markdown="1">
《CPU 与 GPU 混合的数据流水线》的两个作业夹着《用 GPU 去重》：作业一产出约 4.97 亿篇，去重留下 2.76 亿篇，再进作业二打分。《合成数据的批量生成》改写打分留下的 1998 万篇；《把 PDF 变成训练文本》是同一份抓取里的另一路原料；《交付给训练》接收网页主体、高分子集和合成改写三份产出，PDF 文本是又一份来源。
</aside>

---

## 01 · CPU 与 GPU 混合的数据流水线

**CPU 要的资源远多于 GPU，去重把流水线切成两个作业**
{: .concl}

![作业二在一台 GPU 节点上运行时的进程和对象存储](/img/in-post/cpu-gpu-data-pipelines-with-ray-data-node-runtime.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)。
作业一约 5.6 万核·小时（推算），2496 核约 22 小时；作业二约 85 H100 小时（折算），32 卡约 2.7 小时。
图：作业二在一台节点上，tokenize 在 Task 池、分类器在 GPU 的 Actor 池，block 放在节点的对象存储里交接。tokenize 单核每秒约 203 篇，每卡每秒约 900 篇，每张卡约 4 个核。
</aside>

<!-- v -->

### 打分放在去重之前还是之后

| 对比项 | 先去重、再打分 | 先打分、再去重 |
|---|---|---|
| 打分的输入 | 2.76 亿篇 | 约 4.97 亿篇 |
| GPU 时间 | 约 85 H100 小时 | 约 153（是 1.8 倍） |
| 作业数 | 两个 | 一个 |
| 每张卡配的核 | 约 4 | 约 287 |

表：打分放在去重前后的代价（推算）

<aside class="notes" markdown="1">
同一个作业里，GPU 每打一篇分，上游要先抽约 6.36 页；一张卡每秒 900 篇，上游每秒要抽约 5730 页，按每核每秒 20 页要约 287 个核。
</aside>

<!-- v -->

### 按长度排序再组 batch

![按原顺序与按长度排序组 batch 时，模型要算的 token 数](/img/in-post/cpu-gpu-data-pipelines-with-ray-data-sort-by-length.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
截断到 512 token、按长度排序再组 batch，77 篇的实测里 padding 从 29% 降到 11%。排序只在一个 block 内做。
</aside>

<!-- v -->

### 第三条背压规则怎样判定

![第三条背压规则在五个时刻的判定：输出队列、下游在处理的输入与预算](/img/in-post/cpu-gpu-data-pipelines-with-ray-data-backpressure.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
「输出 ÷ 下游在处理的输入 − 1」超过 2，也就是输出超过下游在处理的 3 倍，并且这个算子的预算用过一半，才挡住上游。图是 4 个 Actor 的示意。
</aside>

<!-- v -->

### 背压与续跑

- 对象存储默认占内存 30%（上限 200 GB），Ray Data 用其中一半
- 上游输出超过下游正在处理的 3 倍、预算用过一半时，上游暂停
- 丢 block：血缘重算（Ray 2.61 实验性）
- 作业停了：作业二按 id 跳过已写出的行（两阶段提交，输出不重复），作业一跳过已写出的文件
- 坏文档：在 UDF 里逐篇跳过

<aside class="notes" markdown="1">
作业二在 4 台节点的 400 GB 里每个算子预留约 67 GB。挡不住时，对象存储溢写到磁盘（变慢）或进程被 OOM 杀掉（反复重试）。作业一每个 WARC 写一个同名的 Parquet 文件，重启时跳过已有的文件。
</aside>

---

## 02 · 用 GPU 去重

**算键、按键 shuffle、组内留一篇；同桶即连边，不复核**
{: .concl}

![6 篇文档的模糊去重：签名、分桶、边与连通分量](/img/in-post/gpu-deduplication-exact-fuzzy-and-semantic-minhash-to-components.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html)。
图：同一个桶里的 k 篇按顺序连 k − 1 条边，求弱连通分量，每个分量留一篇。连通分量有传递性：Jaccard 只有 0.25、一个 band 都不同的两篇也被并进同一个分量。Curator 与 datatrove 建边后都不复核。
</aside>

<!-- v -->

### 4.97 亿篇的各个中间结果

| 中间结果 | 大小 | 跨卡交换 |
|---|---|---|
| 精确去重的 md5 | 22 GB | 全部 |
| 签名（每篇 1040 B） | 517 GB | 不交换，落盘 |
| (id, bucket) 行 | 477 GB | 分 4 轮，每轮 119 GB |
| 边 | 3.5 GB 到约 71 GB | 范围，没有公开数据 |

表：模糊去重每一步的数据量（按默认参数推算）

<aside class="notes" markdown="1">
NeMo Curator v1.4.0 默认 24 字符 n-gram、20 个 band × 13 个 32 位哈希。4.97 亿篇是推算的。公布的「10.7 小时 → 0.65 小时」只有总时间。SEDD 论文在 100 GB RealNews、4 张 V100 上量过分阶段时间：签名与分桶 18361 s → 409.5 s（约 45 倍），比较与合并 3001 s → 639.2 s（约 4.7 倍），测的是带 Jaccard 复核的 Curator。
</aside>

<!-- v -->

### 一轮 shuffle 中一张 GPU 的数据去向

![LSH 一轮 shuffle 中一张 GPU 的数据去向与显存](/img/in-post/gpu-deduplication-exact-fuzzy-and-semantic-shuffle-runtime.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
shuffle 与连通分量要一组固定的 GPU Actor 直接通信（UCXX、RAFT），所以去重只能用一段一段执行的 Actor 池，不能挂进流式流水线。CPU 版 datatrove 的聚类只开 1 个任务，GPU 版用多卡弱连通分量拆开。语义去重的时间花在嵌入推理：约 123 H100 小时（30% 利用率假设）。
</aside>

<!-- v -->

### 多卡连通分量

![多卡弱连通分量：多源扩展、冲突边与递归合并](/img/in-post/gpu-deduplication-exact-fuzzy-and-semantic-wcc-multi-gpu.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
按 cuGraph 26.08 的源码：选一批根，标签沿边逐轮推开，每轮只跨卡发送前沿的标签；两个根相遇记一条冲突边，在只剩根的小图上递归合并。Data-Juicer 1.6.4 则把并查集分到多个 Ray Actor 上。
</aside>

---

## 03 · 合成数据的批量生成

**同时跑多少条由 KV cache 决定，长输出靠一个引擎同时收几个 batch**
{: .concl}

![32 条长短不一的输出在 8 个序列槽里的两种排法](/img/in-post/batch-synthetic-data-generation-slots.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[《合成数据的批量生成》](/batch-synthetic-data-generation.html)。
288 亿 token，约 869 H100 小时，32 卡约 27 小时（按 FinePhrase 公开吞吐推算）。
图：32 条 FinePhrase 真实长度，一次一个 batch 利用率 42%，4 个 batch 同时交给引擎 81%。`batch_size × max_concurrent_batches` 不小于 `max_num_seqs`。
</aside>

<!-- v -->

### 80 GB 怎样分给权重、激活和 KV cache

![一张 H100 的 80 GB 怎样分给权重、激活和 KV cache，KV cache 放得下几条序列](/img/in-post/batch-synthetic-data-generation-kv-budget.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
72 GB 里权重 3.4 GB、激活约 4 GB（假设），KV cache 64.6 GB；每 token 192 KiB，按块数算约 244 条，按 token 算约 245 条，差在每条最后一块没填满。
</aside>

<!-- v -->

### 一个引擎实例

- SmolLM2-1.7B 每 token 的 KV 192 KiB，一卡同时约 245 条
- `max_num_seqs=2048` 只是让调度器不先卡住
- Ray 2.61.0 里不写 `max_num_seqs`，vLLM v0.35.0 只给 128
- prefill 约占总时间五分之一（50% 利用率假设）

<aside class="notes" markdown="1">
KV cache 约 64.6 GB（`gpu_memory_utilization=0.90`，激活留 4 GB 是假设），约 32.8 万 token。SmolLM2 没有用 GQA，KV 头数等于注意力头数。
</aside>

<!-- v -->

### 前缀缓存：模板在前还是文档在前

![同一篇文档的四种改写请求在前缀缓存里命中的 token 数](/img/in-post/batch-synthetic-data-generation-prefix.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
模板在前时一篇文档的四条请求要算 4313 个 token，文档在前时 1561 个，少 64%；对改写质量的影响未知，要验证。
</aside>

<!-- v -->

### 坏了以后与生成后的过滤

| 坏法 | 处理 |
|---|---|
| 单行失败 | `should_continue_on_error` 继续，带错误列 |
| 引擎死掉 | Actor 自己退出，Ray 换新 Actor 重试 |
| 作业停了 | 按 id 跳过；两阶段提交，输出不重复，挂掉的那批重新生成 |

表：批量生成的三种坏法

<aside class="notes" markdown="1">
过滤：丢掉被截断的（样本里约 0.85%）、过短的（约 3% 不到 20 token）、开头雷同的（Qwen3 的 1 万条 math 输出里 7619 条以 Problem: 开头），再做一遍去重与打分。
</aside>

---

## 04 · 把 PDF 变成训练文本

**单价差几个数量级：先分流，只把需要 OCR 的送 GPU**
{: .concl}

![12.87 亿个 PDF 怎样分到 CPU 与 GPU 两条路](/img/in-post/pdf-to-training-text-cpu-extraction-and-gpu-ocr-routing.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[《把 PDF 变成训练文本》](/pdf-to-training-text-cpu-extraction-and-gpu-ocr.html)。按 FinePDFs 的公开数字：纯解析每页约 4 毫秒，Docling（量化）1.39 核·秒，端到端 OCR 每张 H100 每秒约 5 页。每个 PDF 按 13.2 页（假设），全走 GPU 约 91.2 万 H100·小时；XGBoost 分类器只送 28.6%，约 26.1 万；CPU 那边用 Docling 约 468 万核·小时，换 PyMuPDF4LLM 约 63 万（都是推算）。25.6% 的 PDF 被截断，3.17 亿个重抓回 1.31 亿个，一律走 GPU。
</aside>

<!-- v -->

### 一页怎样变成 token、怎样卡住

![一页 PDF 怎样变成 VLM 的输入，输出有多长](/img/in-post/pdf-to-training-text-cpu-extraction-and-gpu-ocr-page-to-tokens.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
一页 Letter 纸约 1656 个图像 token，输出约 727 个（推算）。陷入重复的一页会一直生成到上限：在引擎里检测重复，每卡每秒从 4.10 页升到 5.17 页；olmOCR 的做法是判废、升温重试最多 8 次，再退回 pdftotext。
</aside>

---

## 05 · 交付给训练

**位置是一个整数，缩容就容易，但它记不住每份读到哪**
{: .concl}

![DP 从 8 降到 7 时 Megatron 的整数位置与 Energon 的 worker 状态怎样重新分](/img/in-post/delivering-data-to-training-sharding-mixing-streaming-and-resume-dp-resize.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文：[《交付给训练》](/delivering-data-to-training-sharding-mixing-streaming-and-resume.html)。
图缩小 8 倍：DP 8 → 7、global batch 56。真实设定是 DP 64 → 56、global batch 896、micro batch 2：896 能被 2 × 64 和 2 × 56 整除，这一步的 896 个样本不变。Streaming 要固定 num_canonical_nodes；Energon 8.0.0 要求 worker 总数能被新的 rank 数整除；torchtitan v0.5.0 拒绝。
</aside>

<!-- v -->

### 改权重之后同一个整数指向哪里

![Megatron 混合索引的两个数组，以及改权重后同一个 consumed_samples 指向哪里](/img/in-post/delivering-data-to-training-sharding-mixing-streaming-and-resume-blend-index.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
在第 200,000 个样本处加一份新数据、权重改成 0.55 / 0.20 / 0.15 / 0.10：web 与 edu 各重读 1 万个，新来源的前 2 万个被跳过，不报错。Energon 的 migrate_dataloader_state 按数据集保留进度；Ray Data 按行 id 记位置，id 要跨来源唯一（edu 是 web 的子集，合成沿用原文 id）。
</aside>

<!-- v -->

### 分片、配比、读带宽与版本

| 项 | 数 |
|---|---|
| tokenize | 约 187 核·小时，`.bin` 1.05 TB |
| 按篇 0.60 / 0.25 / 0.15 | 按 token 0.594 / 0.336 / 0.069 |
| 64 卡训练要的读带宽 | 2.1 MB/s（MFU 40% 假设） |
| Megatron 默认块 256 MiB | 每篇取一块，约 187 GiB/s、放大约 9.5 万倍；64 KiB 时约 23 倍 |
| 数据版本 | 路径带版本号；Iceberg、Lance 的快照要打标签，否则会被清理 |

表：交付给训练的几个数

<aside class="notes" markdown="1">
每篇平均 token：web 771、edu 1045、synth 360，所以按篇配比的框架要先换算。Megatron 的 _S3BinReader 只缓存一块，一个样本里的每篇文档各读一次，文档顺序打乱过，几乎每篇都取一整块；web 一个样本约 11.6 篇，每秒约 750 次请求。块调小只降放大，不降请求数；交付时首选拷到本地，或者走 msc://。Iceberg 的 expire_snapshots 默认删 5 天前的快照，被标签引用的不删。这个放大是读 indexed_dataset.py 和 gpt_dataset.py 推出来的，没有在集群上测。
</aside>

---

## 贯穿线：续跑看位置怎样记

| 篇 | 坏了什么 | 怎样接着跑 |
|---|---|---|
| 01 | 丢 block | 血缘重算 |
| 01、03 | 作业停了 | 按 id 跳过（两阶段提交）或按文件跳过 |
| 02 | 一条流水线失败 | 段间落盘，从坏的那条重跑 |
| 04 | 一页重复输出 | 检测重复，或升温重试后退回 pdftotext |
| 05 | 中断、缩容、换数据 | 整数、规范节点、worker 状态、行 id |

表：五篇的续跑方式

<aside class="notes" markdown="1">
文档 id 在网页这条线的各篇里承担同一件事：让「哪一行已经处理过」可以被记住和比较。Megatron 不记 id，只记一个总数，所以数据一变就对不上。
</aside>

---

## 常见误区

- 「GPU 段是瓶颈」——本例 CPU 要的资源远多于 GPU
- 「tokenize 放进 GPU 的 Actor 更快」——一张卡只剩一个核
- 「模糊去重删掉的两篇一定很像」——分量有传递性
- 「`max_num_seqs` 越大越好」——上限是 KV cache
- 「PDF 都要 OCR，全上 GPU」——先分流，只送 28.6%
- 「按篇配 15% 就是 15% 的 token」——合成只占约 7%
- 「整数位置什么都接得上」——改配比就错位
{: .fragments}

---

## 下一步

- **数据怎么选**：《预训练数据工程》——过滤、去重阈值、配比
- **训练侧的加载与恢复**：《训练数据管线》——`.bin` / `.idx` 与三个索引
- **图像与视频数据**：《多模态训练的数据管线》
- **推理引擎内部**：《大模型推理系统揭秘》——调度、KV cache、投机解码
- 通关自测在系列总结；本系列是 Infra 地图的第 17 个系列

<aside class="notes" markdown="1">
系列总结：/training-data-engineering-series-recap-and-self-test.html。存储层的选择见 /storage-and-checkpoint-io.html。
</aside>
