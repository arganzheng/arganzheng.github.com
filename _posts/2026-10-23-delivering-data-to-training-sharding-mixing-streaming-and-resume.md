---
layout: post
series: training-data-engineering
title: "训练数据工程（04）：交付给训练——分片、混合、流式读取与断点续读"
subtitle: "Delivering Data to Training: Sharding, Mixing, Streaming and Resuming"
tags: [Data Pipeline, Training, Megatron, Energon, Streaming, Checkpoint, AI, AI-Infra]
catalog: true
date: 2026-10-23
---

前三篇的产出是三份 Parquet：CC-MAIN-2024-10 去重后的网页主体、其中教育价值分 3 分及以上的高分子集、用 SmolLM2-1.7B 改写出的合成数据。训练任务不直接读 Parquet：Megatron 要 `.bin` / `.idx`，MosaicML Streaming 要 MDS 分片，Energon 要带索引的分片或 `.bin` / `.idx`。从 Parquet 到训练分片要经过一次 tokenize 与写出。

写出之后还有两件事要定。一是三份数据的比例在哪一层实现：离线混成一份，还是训练时按权重读。二是数据位置怎样记：训练要跑几周，中间会中断几十次，可能少了一台机器，也可能中途加进一份新数据，恢复以后读到的应当还是原来计划里的那批样本。

> **三份产出要按固定比例喂给一个 8B 模型的预训练，分片放在对象存储上。tokenize 要多少核·小时，写成什么格式、一片多大？[^q0] 比例在离线写入时定，还是训练时按权重读？[^q1] 64 张卡读数据要多少带宽，对象存储上真正贵的是什么？[^q2] 训练中断后 DP 从 64 降到 56，数据位置还能接上吗？[^q3] 中途改了比例、加进一份新的合成数据呢？[^q4]**

文中的训练侧以 Megatron Core v0.21.0、Megatron-Energon 8.0.0、torchtitan v0.5.0、MosaicML Streaming v0.13.0 为准，第八章的 Ray Data 与 Ray Train 以 Ray 2.61.0 为准。`.bin` / `.idx` 的布局、GPTDataset 的三个索引、可恢复的三条要求和 Megatron 的整数位置在[《训练数据管线》](/training-data-pipeline-sample-to-token.html)第二、三、六章讲过，本篇只在用到时补一两句。

## 一、总览

本篇按数据从管线走到训练步的顺序：第二章定交接的内容；第三章是 tokenize 与写出分片这次作业；第四章比较三种分片格式；第五章讲比例在哪一层实现；第六章讲训练时从对象存储读；第七章讲中断、缩容与数据变化之后怎样接着读；第八章讲不写分片、训练时直接从流水线读的做法。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从管线的产出到训练读到的样本，先产出分片，再定比例与读法，最后是接着读
flowchart TB
    C2["<b>交接什么（第二章）</b><br/>• 三份产出：2623 亿 token<br/>• 清单：路径、行数、校验和、tokenizer<br/>• 训练侧要求的三样性质"]
    subgraph SHARD["产出分片（第三、四章）"]
        direction TB
        C3["<b>tokenize 与写出（第三章）</b><br/>• 187 核·小时，一台 128 核机器 1.5 小时<br/>• 1.05 TB 的 .bin，一片多大<br/>• 打乱放在写出时还是训练时"]
        C4["<b>分片格式（第四章）</b><br/>• .bin / .idx、MDS、Energon<br/>• 位置能否写成一个整数"]
        C3 -->|"写成哪种格式"| C4
    end
    C5["<b>比例在哪一层（第五章）</b><br/>• 离线混成一份<br/>• 训练时按权重读<br/>• 按篇数配比与按 token 配比"]
    C6["<b>从对象存储读（第六章）</b><br/>• 64 张卡只要 2.1 MB/s<br/>• Megatron 每篇文档取一整块 256 MiB<br/>• 按分片读与本地缓存"]
    C7["<b>接着读（第七章）</b><br/>• DP 64 → 56：四个框架各怎样<br/>• 改比例、加数据源<br/>• 数据被换掉"]
    C8["<b>不写分片，直接从流水线读（第八章）</b><br/>• Ray Data 接 Ray Train<br/>• 按行 id 记位置"]
    C2 -->|"交接内容定了，产出分片"| C3
    C4 -->|"几份分片怎样按比例读"| C5
    C5 -->|"读的路径"| C6
    C6 -->|"读了几周会中断"| C7
    C7 -->|"另一种交接方式"| C8
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef shard fill:#e3f2fd,stroke:#1565c0;
    classDef read fill:#fff3e0,stroke:#ef6c00;
    class C2,C8 base;
    class C3,C4 shard;
    class C5,C6,C7 read;
```

**说明**：

- **交接什么**：三份产出合计 2623 亿 token；每份附一份清单，写明文件、行数、校验和与产出它的作业版本；训练侧要求数据有三样性质：任一位置可以定位、给定种子顺序确定、版本可以校验（第二章）。
- **tokenize 与写出**：本例 tokenize 只要约 187 核·小时，一台 128 核的机器 1.5 小时；`.bin` 合计 1.05 TB。一片多大对 Megatron 无所谓，对按分片读的 Streaming 与 Energon 有影响（第三章）。
- **分片格式**：Megatron 的 `.bin` / `.idx`、MosaicML 的 MDS、Energon 8.0.0 的几种数据集，比较数据位置能否写成一个整数（第四章）。
- **比例在哪一层**：离线混成一份最简单，但改一次比例要重写 1 TB；训练时按权重读能随时改，代价在恢复时（第五章、第七章）。
- **从对象存储读**：64 张 H100 训练 8B 模型只需 2.1 MB/s；Megatron 的对象存储读取默认每篇文档取一整块 256 MiB，放大约 9.5 万倍（推算，第六章）。
- **接着读**：DP 从 64 降到 56 时 Megatron 靠一个整数可以接上，Streaming 靠 `num_canonical_nodes`，Energon 8.0.0 要把按 worker 存的状态重新分配，torchtitan v0.5.0 拒绝；改了比例以后，Megatron 的那个整数会指向别处（第七章）。
- **不写分片，直接从流水线读**：Ray Data 的 `streaming_split` 接 Ray Train，按行 id 记位置（第八章）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 | 三份产出走到哪一步 |
|---|---|---|---|
| 二 | 交接什么 | 三份产出的文档数与 token 数<br/>产出清单<br/>训练侧要求的三样性质 | 三份 Parquet 各有一个版本号 |
| 三 | tokenize 与写出 | tokenize 的核·小时<br/>`preprocess_data.py` 写 `.bin` / `.idx`<br/>一片多大；打乱放在哪 | 写成 1.05 TB 的 `.bin` |
| 四 | 分片格式 | `.bin` / `.idx`、MDS、Energon<br/>数据位置怎样记 | 选定一种格式 |
| 五 | 比例在哪一层 | 离线混成一份<br/>训练时按权重读，四种实现<br/>按篇数配比与按 token 配比 | 网页、高分、合成按 0.60 / 0.25 / 0.15 进入训练 |
| 六 | 从对象存储读 | 要多少带宽<br/>Megatron 的块读取与放大<br/>按分片读、本地缓存、启动 | 64 个 rank 开始读 |
| 七 | 接着读 | DP 大小改变：Megatron、Streaming、Energon 8.0.0、torchtitan v0.5.0<br/>改比例、加数据源<br/>数据被换掉 | 中断后 DP 从 64 降到 56；中途加进一份新合成数据 |
| 八 | 不写分片，直接从流水线读 | Ray Data `streaming_split` 接 Ray Train<br/>按行 id 存位置 | 同一份数据换一种交接方式 |
| 九、十 | 小结与自测 | 要点、落地顺序、自测题 | |

Table: 本文的章节安排

## 二、交接什么

### 1. 三份产出

前三篇的产出如下。token 数按 GPT-2 tokenizer 计（FineWeb 公布的口径），换成目标模型的 tokenizer 后会有出入，本篇假设数量不变。

| 产出 | 来自 | 文档数 | token 数 | 每篇平均 token |
|---|---|---|---|---|
| web：网页主体 | 去重之后的全部文档 | 2.76 亿 | 2126 亿 | 771 |
| edu：高分子集 | 打分 ≥ 3 的文档 | 1998 万 | 209 亿 | 1045 |
| synth：合成改写 | edu 每篇改写成四种格式 | 7992 万 | 288 亿 | 360 |

Table: 三份产出的文档数与 token 数

edu 是 web 的子集。单独交一份，是为了在混合时给高分文档更高的比例：它在 web 里已经出现一次，再按自己的权重读，等于把高分文档多读几遍。

### 2. 产出清单

训练侧拿到的不只是文件，还要一份清单，写明这份数据是什么、怎样来的：

| 字段 | 内容 | 用在哪 |
|---|---|---|
| 文件列表 | 每个文件的路径、行数、token 数、sha256 | 写出分片前核对；训练恢复时比对（第七章） |
| 产出作业 | 去重参数（band 数、阈值）、分类器名称与版本、改写模型与提示版本 | 数据出问题时找到是哪一步 |
| tokenizer | 名称、版本、词表大小、是否追加文档结束符 | 换 tokenizer 必须重写分片 |
| 版本号 | 整份数据的版本，写进路径，例如 `s3://corpus/v3/web/` | 同一路径下不换内容（第七章第 6 节） |

Table: 产出清单的字段

### 3. 训练侧要求的三样性质

训练侧对数据有三样要求，后面几章都围着它们转：

- **任一位置可以定位**：给一个位置（一个整数，或者一小份状态），能直接找到下一个该读的样本，而不必从头扫过去。
- **给定种子，顺序确定**：同一份数据、同一个种子，每次运行读到的样本序列相同。恢复、复现、调试都靠它。
- **版本可以校验**：恢复时能发现数据被换过，而不是默默读一批别的样本。

[《训练数据管线》](/training-data-pipeline-sample-to-token.html#六怎样精确恢复)里讲的可恢复三条要求（精确位置、不重不漏、多 rank 一致）建立在这三样性质之上：没有前两样，位置无从记起；没有第三样，记下的位置可能已经指向别的数据。

## 三、tokenize 与写出

### 1. tokenize 的账

tokenize 的速度是在一颗 2013 年的笔记本 CPU（Intel i7-4770HQ）上单核实测的：GPT-2 tokenizer（Hugging Face 的 Rust 实现），单线程，[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)留下的 77 篇文档重复 10 遍，逐篇编码、不截断。配套脚本 `04_delivery.py` 的输出：

```text
== 1. tokenize 吞吐 ==
770 篇、668,720 个 GPT-2 token，最快一次 1.712 s → 每核每秒 390,570 token

== 2. 分片与读取的账 ==
三份合计 262.3B token × 4 B = 1.05 TB 的 .bin
tokenize：262.3B ÷ 390,570 token/s/核 = 187 核·小时；2496 核 0.1 小时
  每片   64 MiB：15,634 片
  每片  256 MiB： 3,909 片
  每片 1024 MiB：   977 片
  每片 4096 MiB：   244 片
```

**说明**：

- **187 核·小时很少。**作业一（抽取与过滤）约 5.6 万核·小时，tokenize 只有它的 0.3%。一台 128 核的机器约 1.5 小时就能做完（不计读写），用不着再起一个分布式作业。
- **每个 token 存 4 字节。**Megatron 按词表大小选 token 的类型：词表小于 65500 用 `uint16`，否则用 `int32`（`indexed_dataset.py` 的 `DType.optimal_dtype`）。GPT-2 的 50257 个词用 2 字节就够；本篇假设目标模型的词表大于 65500（例如 128k），用 4 字节。
- **这是一台 2013 年笔记本的单核速度**，服务器核会快一些，结论不变。

### 2. 写成 `.bin` / `.idx`

Megatron 自带的写出工具是 `tools/preprocess_data.py`：读 JSONL，按 `--json-keys` 取字段，用多进程 tokenize，写出 `{前缀}_text_document.bin` 和 `.idx`。

```bash
python tools/preprocess_data.py \
    --input web.jsonl --json-keys text \
    --tokenizer-type HuggingFaceTokenizer --tokenizer-model <目标模型> \
    --append-eod --workers 120 --partitions 4 \
    --output-prefix /data/v3/web
```

**说明**：

- **`--append-eod`** 在每篇文档末尾加文档结束符。训练时 GPTDataset 把文档首尾相接、每 8192 个 token 切一个样本，跨文档的地方靠它分开。
- **`--partitions`** 把输入切成几份分别处理，最后合并成一对 `.bin` / `.idx`。`--workers` 要能被 `--partitions` 整除。
- **它是单机工具**，输入是 JSONL，Parquet 要先导出一遍。也可以在 Ray Data 的 `map_batches` 里调用 `IndexedDatasetBuilder` 逐块写出，再合并；本例的数据量单机已经够。

`.idx` 的大小常被忽略。每篇文档一条记录：`int32` 的长度、`int64` 的字节偏移、`int64` 的文档下标，共 20 字节：

```text
  web   .idx：276M 篇 × 20 B = 5.5 GB
  edu   .idx：20M 篇 × 20 B = 0.4 GB
  synth .idx：80M 篇 × 20 B = 1.6 GB
```

从对象存储训练时，`.idx` 要整个下载到本地（第六章第 4 节），5.5 GB 是启动时间的一部分。

### 3. 一片多大

一片多大要看训练侧怎样读：

- **Megatron 读 `.bin` 时按字节偏移取，文件大小与读取无关。**它从对象存储上按 HTTP Range 请求取一段，取多少由 `bin_chunk_nbytes` 定（第六章）。所以一份来源写成一对大文件即可。文件也不宜拆得太碎：每对 `.bin` / `.idx` 是一个 GPTDataset，各自建一套索引。
- **Streaming 与 Energon 按分片读**：每次下载一整片，读完再换下一片。一片太大，启动后要等很久才拿到第一个样本，恢复时也要重下整片；一片太小，请求数和文件数多，列目录和元数据操作都变慢。Streaming 的 `MDSWriter` 默认单片上限 `size_limit=1 << 26`（64 MiB），本例写出约 1.56 万片。

### 4. 打乱放在写出时还是训练时

预训练要求相邻的样本尽量不相关。按写出的顺序，同一个 WARC 文件、同一个网站的文档挨在一起，不打乱会让一个 batch 里全是同一类内容。打乱可以在两处做：

| 在哪打乱 | 做法 | 代价 |
|---|---|---|
| 写出时全局打乱 | 写分片前对全部文档做一次随机排列 | 一次全量 shuffle：1 TB 的数据要跨节点交换一遍；换种子就要重写 |
| 训练时打乱 | Megatron 的 `shuffle_index` 对样本号做全局随机排列；Streaming 在分片与块内两级打乱 | 读取变成随机访问（第六章） |

Table: 打乱放在写出时还是训练时

Megatron 的做法是训练时打乱：GPTDataset 用种子生成 `shuffle_index`，第 i 个样本读的是打乱后的第 `shuffle_index[i]` 个，写出的顺序无所谓。Streaming 只在分片和块的粒度上打乱，分片内部的相邻样本仍然来自写出时相邻的文档；所以写 MDS 前最好先粗粒度打乱一遍（例如按文档 id 的哈希分桶写出），避免一整片都来自同一个网站。

## 四、分片格式

### 1. 三种格式各存什么

| 格式 | 文件 | 一个样本是什么 | 打乱的粒度 |
|---|---|---|---|
| Megatron `.bin` / `.idx` | 一对大文件；`.bin` 是 token 连续排列，`.idx` 是每篇的长度与偏移 | GPTDataset 把文档首尾相接，每 8192 个 token 切一个样本 | 样本级全局打乱 |
| MosaicML MDS | 一个 `index.json` 加若干 `shard.xxxxx.mds`；每片内有样本偏移表 | 写入时的一行（一篇文档或已打包的一段） | 分片级打乱，再在块内打乱 |
| Energon 8.0.0 | WebDataset 的 tar 加 `.nv-meta` 索引；Parquet 目录（`energon prepare` 生成清单）；也可以直接读 Megatron 的 `.bin` / `.idx` | 一条记录；读 `.bin` / `.idx` 时一篇文档是一个样本，打包交给 task encoder | tar 按样本区间；Parquet 按 row group |

Table: 三种分片格式

**说明**：

- **Energon 8.0.0 新增了直接读 `.bin` / `.idx`。**`.idx` 要是 `MMIDIDX` 第 1 版格式，也就是 `megatron.core.datasets.indexed_dataset` 写出的格式；不需要 `energon prepare`。和 GPTDataset 不同，它一篇文档一个样本，不切成定长。
- **Energon 读 Parquet 按 row group 打乱**：随机读一行要解码整个 row group，所以它把 row group 分给各个 worker、随机次序访问，组内顺序读。row group 太大，打乱就太粗。

### 2. 数据位置怎样记

几个框架最大的区别是数据位置能不能写成一个整数：

| 框架 | 位置记成什么 | 每个 rank 读哪由谁定 |
|---|---|---|
| Megatron | `consumed_train_samples` 一个整数 | 采样器用这个整数、micro batch 和 DP 大小现算 |
| Streaming | `epoch` 与 `sample_in_epoch` 两个整数，加上 `num_canonical_nodes`、`shuffle_seed`、`initial_physical_nodes` | 按「规范节点」分区，再分给实际的节点 |
| Energon | 每个 rank 一份状态，里面是每个 worker 读到哪 | 状态与 rank、worker 绑定 |
| torchtitan v0.5.0 | 每个 DP rank 一份迭代器状态 | 状态与 DP rank 绑定 |

Table: 四个框架的数据位置

位置是整数，就和 DP 大小无关，DP 改变后重新切一遍即可；位置是每个 rank 的状态，DP 改变后就要把状态重新分配，分不开就接不上。第七章逐个看。

## 五、比例在哪一层

### 1. 离线混成一份

最简单的做法是在写出时就按比例混好：从三份产出里按 0.60 / 0.25 / 0.15 抽样，写成一份数据，训练侧只读这一份。

好处是训练侧什么都不用管，任何加载器都能读，恢复时也只有一份数据的位置。代价是比例写死在数据里：改一次比例、加一份新数据，就要重新混、重新写 1 TB，旧的数据位置也全部作废。做配比消融（同一个模型试几组比例）时，每组都要写一份。

### 2. 训练时按权重读

另一种做法是三份分别写出，训练时按权重交替读。四种实现：

| 实现 | 怎样指定 | 怎样交替 |
|---|---|---|
| Megatron | `--data-path 0.60 web 0.25 edu 0.15 synth` | 启动时建两个数组 `dataset_index` 与 `dataset_sample_index`，第 i 个样本查表 |
| Energon | metadataset 的 `blend` 里给每份数据 `weight` | 按权重随机选数据集 |
| Streaming | 每份数据一个 `Stream`，给 `proportion`、`repeat` 或 `choose` 三者之一 | 按比例从各个 stream 抽样，合成一个 epoch |
| Ray Data | `web.mix(edu, synth, weights=[0.60, 0.25, 0.15])` | 每个输出 block 只来自一份数据，总是从离目标比例落后最多的那份取 |

Table: 训练时按权重读的四种实现

Megatron 的两个数组第七章还会用到。`build_blending_indices`（`helpers.cpp`）对每个位置 i，算每份数据的「权重 × i − 已取个数」，取最大的那份（平局取下标小的），记下来源和它在那份里的第几个：

![Megatron 混合索引的两个数组，以及改权重后同一个 consumed_samples 指向哪里](/img/in-post/delivering-data-to-training-sharding-mixing-streaming-and-resume-blend-index.svg)

图里的 ①：前 20 个位置的来源是 `WESWWEWWSWEWWEWSWEWW`，web 12 个、edu 5 个、synth 3 个，正好是 0.60 / 0.25 / 0.15。`dataset_sample_index` 是在那份数据里的序号，每份各自从 0 数起。② 和 ③ 留到第七章第 5 节。

两个数组按「描述」的 md5 缓存成 `.npy`。描述里有每份数据的描述、权重和样本总数，换一组权重就是另一组文件，要重新建。

### 3. 按篇数配比与按 token 配比

0.60 / 0.25 / 0.15 是什么的比例？Megatron 的样本是定长 8192 token，按样本数配比就是按 token 配比。Energon 读 `.bin` / `.idx` 时一篇文档是一个样本，Ray Data 的 `mix` 按行配比，Streaming 的 `proportion` 按样本配比；样本是一篇文档时，篇数比例和 token 比例不一样：

```text
每篇平均 token：web 771，edu 1045，synth 360
按篇数配 0.60 / 0.25 / 0.15 时，token 比例是 0.594 / 0.336 / 0.069
```

合成数据每篇只有 360 个 token，按篇数配 15%，按 token 只占 7%；edu 每篇长，从 25% 涨到 34%。配比实验报的数字通常是 token 比例，在按篇配比的框架里要先换算：要 token 比例 $$t_i$$，篇数权重取 $$w_i \propto t_i / \bar{L}_i$$（$$\bar{L}_i$$ 是该份数据的每篇平均 token 数），或者先打包成定长样本再配比。

## 六、从对象存储读

### 1. 要多少带宽

训练读数据的带宽由训练吞吐决定。8B 模型、64 张 H100、MFU 40%（假设）：

```text
训练吞吐：64 × 989 TFLOPS × 40% ÷ (6 × 8e9) = 527,467 token/s，64.4 个 8192 token 的样本/s
  需要的读带宽：2.1 MB/s（全部 rank 合计）
```

每秒 52.7 万个 token，每个 4 字节，合计 2.1 MB/s。和[《预训练数据工程》](/pretraining-data-pipeline-dedup-filtering-and-mixture.html)第六章的结论一样：文本预训练读数据的平均带宽很低，卡数多 100 倍也只要两百多 MB/s。对象存储的难处不在带宽，而在每次请求的首字节延迟（几十毫秒量级）、请求数，以及读取方式造成的放大。

### 2. Megatron：每篇文档取一整块

Megatron 从对象存储读数据时，`.idx` 先整个下载到本地，`.bin` 按需读取。用哪个 reader 由路径前缀决定：`s3://` 用 `_S3BinReader`，`msc://` 用 `_MultiStorageClientBinReader`。`_S3BinReader` 在内存里只缓存一块：

- 要读的字节落在缓存块里，直接从缓存取；
- 否则把对象按 `bin_chunk_nbytes`（默认 256 MiB）分块，用一次 Range 请求取下包含这段字节的那一块，替换掉旧缓存。

读的单位不是样本，而是文档。一个 8193 token 的样本由几篇文档拼成，`gpt_dataset.py` 对其中每一篇各调一次 `dataset.get`；拼样本用的 `document_index` 在建索引时打乱过（`_build_document_index` 里的 `shuffle`），同一个样本里的几篇在 `.bin` 里互不相邻，一个 1.05 TB 的文件又有几千块，所以几乎每读一篇都换一块：

```text
  Megatron 对象存储读取：一个样本里每篇文档各发一次 Range 请求（每个 reader 只缓存一块，文档顺序已打乱）
    web   每篇平均 771 token → 每个样本约 11.6 篇
    edu   每篇平均 1,045 token → 每个样本约 8.8 篇
    synth 每篇平均 360 token → 每个样本约 23.7 篇
  以 web 为例：每秒 64.4 个样本 × 11.6 篇 = 749 次请求
  bin_chunk_nbytes = 256 MiB：187 GiB/s，是需要量的 95,300 倍
  bin_chunk_nbytes =   1 MiB：749 MiB/s，是需要量的 372 倍
  bin_chunk_nbytes =  64 KiB： 47 MiB/s，是需要量的 23 倍
```

**说明**：

- **每个样本平均跨 8193 ÷ 771 + 1 ≈ 11.6 篇。**样本的首尾一般落在两篇文档的中间，所以要加 1；这是按平均篇长算的，篇长分布越散，实际篇数越多。
- **默认值适合顺序读，不适合打乱后的随机读。**web 的一篇平均约 3 KiB，每篇取 256 MiB，一个约 32 KiB 的样本要取约 2.9 GiB。
- **把 `bin_chunk_nbytes` 调到 64 KiB 左右**，放大降到约 23 倍、47 MiB/s；请求数不随块大小变，仍是每篇一次，每秒约 750 个。每个几十毫秒，同时在途的请求几十个，对象存储承受得住。Core 0.21.0 没有给它命令行参数，`gpt_dataset.py` 构造 `ObjectStorageConfig` 时用的就是默认值，要调得改代码。
- **不想改代码，可以走 `msc://`。**`_MultiStorageClientBinReader` 不分块也不缓存，每篇只取需要的那几 KiB，没有放大；请求数一样。
- **另一条路是先把数据拷到本地。**1.05 TB 在每台机器的 NVMe 上放得下，训练时按本地文件 mmap 读，延迟最低；代价是启动前要拷一遍（8 台机器各拷 1 TB）。存储层的选择见[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)。

这一节是读 `indexed_dataset.py` 的 `_S3BinReader` 和 `gpt_dataset.py` 推出来的，没有在集群上测过。

### 3. Streaming 与 Energon：按分片读、本地缓存

Streaming 和 Energon 不按样本发请求，而是按分片：

- **Streaming**：每个节点把要读的分片下载到本地缓存目录（`local`），读样本时从本地文件取。每个 worker 提前下载后面 `predownload` 个样本所在的分片（默认 `8 × batch_size`）。打乱只在分片之间和 `shuffle_block_size` 大小的块内（默认 `max(4M / num_canonical_nodes, 1 << 18)` 个样本）做，本地缓存放得下时，每个分片在一个 epoch 里只下载一次。
- **Energon**：tar 分片按样本区间分给 worker，每个 worker 顺序读自己那几段；Parquet 按 row group 读。

代价是打乱更粗：样本只和同一块、同一批分片里的样本混在一起。这正是第三章第 4 节建议写出前先粗粒度打乱的原因。

### 4. 64 个 rank 同时启动

启动时最容易出问题的是同一时刻的突发请求：

- **Megatron**：rank 0 把 `.idx` 下载到 `path_to_idx_cache`（web 一份 5.5 GB），其他 rank 等它；之后 rank 0 建 GPTDataset 与混合索引并写进缓存目录，其他 rank 再读缓存（见[《训练数据管线》](/training-data-pipeline-sample-to-token.html#4-缓存文件名里有配置的哈希)第二章）。缓存目录要放在所有节点都能读到的地方，否则每次启动都要重建。
- **Streaming**：每个节点下载 `index.json`，然后各 worker 同时开始预下载，64 个 rank × 若干 worker 几乎同时发出第一批请求。对象存储按前缀限速时，分片名要分散在多个前缀下。

## 七、接着读

训练跑几周会中断几十次。大多数恢复是原样重启：同样的卡数、同样的数据，三条要求在[《训练数据管线》](/training-data-pipeline-sample-to-token.html#六怎样精确恢复)里讲过。本章只看两类变化：卡数变了，数据变了。

例子：训练在第 1000 步中断，有一台机器坏了，只能用剩下的 7 台、56 张卡继续。global batch 896 个样本，micro batch 2。

### 1. DP 从 64 降到 56：Megatron

Megatron 只存一个整数 `consumed_train_samples`。第 1000 步时它是 1000 × 896 = 896000。采样器 `MegatronPretrainingSampler` 从这个数往后数，每凑满 `micro_batch_size × DP` 个样本号，切出 `[rank × mbs, (rank + 1) × mbs)` 给本 rank：

```text
== 3. Megatron 的整数位置：DP 64 → 56 ==
DP 64：每步 7 个 micro batch，每个 rank 14 个样本
  rank 0  拿 [896000, 896001, 896128, 896129] …
  rank 63 拿 [896126, 896127, 896254, 896255] …
  全部 rank 合起来正好是 [896000, 896896)
DP 56：每步 8 个 micro batch，每个 rank 16 个样本
  rank 0  拿 [896000, 896001, 896112, 896113] …
  rank 55 拿 [896110, 896111, 896222, 896223] …
  全部 rank 合起来正好是 [896000, 896896)
global batch 改成 1024：global batch 1024 不能被 2 × 56 整除
```

每个样本落在哪个 rank、在第几个 micro batch 变了，但这一步的 896 个样本还是同一批。梯度是全部样本的和，所以这一步的更新与不中断时一样（浮点求和顺序不同，有舍入误差）。下图把规模缩小 8 倍（DP 8 → 7、global batch 56、micro batch 1）画出来：

![DP 从 8 降到 7 时 Megatron 的整数位置与 Energon 的 worker 状态怎样重新分](/img/in-post/delivering-data-to-training-sharding-mixing-streaming-and-resume-dp-resize.svg)

**说明**：

- **① 与 ②**：同样的 56 个样本，DP 8 时每个 rank 每步拿 7 个，DP 7 时拿 8 个。样本 20 在 DP 8 时归 rank 4，在 DP 7 时归 rank 6。
- **约束只有一条**：global batch 要能被 `micro_batch_size × DP` 整除（`num_microbatches_calculator`）。896 = 2 × 64 × 7 = 2 × 56 × 8，两边都行；如果 global batch 是 1024，换到 56 张卡就不行，只能改 global batch，而改 global batch 会改变优化的轨迹。
- **Megatron 加载 checkpoint 时不比较 DP 大小**（`check_checkpoint_args`），用分布式 checkpoint 时 TP、PP 也可以变。规划 global batch 时，要让它能被几种可能的卡数整除。

### 2. Streaming：`num_canonical_nodes`

Streaming 的样本顺序不按实际节点数算，而是按一个固定的「规范节点数」`num_canonical_nodes` 算：先把一个 epoch 的样本分成 `num_canonical_nodes` 份、各自打乱，再把这些份分给实际的节点。默认它等于第一次运行的物理节点数，本例是 8。

恢复时 `state_dict` 里存着 `epoch`、`sample_in_epoch`、`num_canonical_nodes`、`shuffle_seed` 与 `initial_physical_nodes`：

- **规范节点数不变，全局样本顺序就不变**，与实际节点数无关。
- **8 个规范节点分到 7 个物理节点上，不能整除。**v0.13.0 的做法是先按初始的 8 个节点分区，按遍历顺序展平，再重排成 7 个节点的形状，这要求 global batch 能被初始的设备数（64）整除。
- **global batch 不变，并且能被每次运行的设备数整除**，loss 曲线就和不中断时一致。896 能被 64 和 56 整除。

和 Megatron 一样，位置归根到底是整数（第几个 epoch 的第几个样本）；不同的是打乱以规范节点为单位，所以要额外记住规范节点数。

### 3. Energon 8.0.0：按 worker 存的状态

Energon 的状态按 rank 存：每个 DP rank 调 `save_state_rank()` 存自己那份，里面是这个 rank 上每个 worker 读到哪、预取了什么。DP 64、每个 rank 7 个 worker，就是 448 份 worker 状态。DP 改成 56 有两条路：

- **`energon checkpoint redist`**：把 448 份 worker 状态按顺序切成 56 段，每个新 rank 8 份（图中 ③，缩小成 8 × 7 → 7 × 8）。前提是 worker 总数能被新的 rank 数整除：每个 rank 4 个 worker 时是 256 份，分不到 56 个 rank 上。改变 rank 数时，源 loader 要设 `prefetch_factor=0`，或者加 `--discard-prefetched-batches` 丢掉已预取未交付的 batch。
- **逻辑 worker**：训练开始前在 `WorkerConfig.logical_workers` 里固定一个逻辑 worker 数，状态按逻辑 worker 存（`save_state_logical_rank()`）。恢复时逻辑 worker 数要相同，新的物理 worker 总数要是它的倍数。每条逻辑流内部的样本顺序保留，流与流之间的交错和归属的 rank 可以变。

Energon 的文档 `repro_scaling.md` 给出可复现的条件：global batch 不变，`world_size × num_workers` 不变。本例 64 × 7 = 56 × 8 = 448，可以做到逐样本一致。另外，Energon 只保证同一版本写出的 checkpoint 能恢复，训练期间要固定 Energon 的版本。

### 4. torchtitan v0.5.0

torchtitan v0.5.0 把数据加载器换成了基于 Grain 的 `GrainDataLoader`（`torchtitan/components/data/loader.py`），内部结构见[《训练数据管线》](/training-data-pipeline-sample-to-token.html#5-torchtitan位置是迭代器状态)；它的 `load_state_dict` 遇到 DP 大小与保存时不同会直接报错「cannot resume after changing the effective data-parallel degree」。要在 torchtitan 里缩容，只能从头读，或者自己写一个按整数位置切分的数据集。

### 5. 改比例、加数据源

第二类变化是数据本身变了。训练读到第 200,000 个样本时，团队决定加进一份新的合成数据 new，权重改成 0.55 / 0.20 / 0.15 / 0.10。

**Megatron**：混合索引按新权重从头重建（第五章那张图的 ②，从位置 4 起就不一样了），而 `consumed_train_samples` 还是 200,000（图中 ③）：

```text
== 4. Megatron 的混合索引：改权重之后旧位置指向哪里 ==
按旧权重读到第 200,000 个样本时，三份各用掉 [120000, 50000, 30000]
换成新权重、consumed_samples 不变地重启：新索引认为已经用掉 [110000, 40000, 30000, 20000]
  web  ：120,000 → 110,000，差 -10,000（读过的会再读一遍）
  edu  ： 50,000 →  40,000，差 -10,000（读过的会再读一遍）
  synth： 30,000 →  30,000，差 +0（不变）
  新来源 new：20,000，差 +20,000（前 20,000 个样本从未读过却被当成读过）
```

这个整数只记了「一共读了多少」，没记「每份读到哪」。新索引按新权重解释它，web 和 edu 各有 1 万个样本会再读一遍，new 的前 2 万个从未读过却被跳过，没有任何报错（前提是每份数据自己的打乱索引不变，即每份都还没读完一个 epoch）。

Megatron 给多阶段训练的办法是 `--phase-transition-iterations`：到了指定的步数存 checkpoint 并退出，下一阶段的混合索引从 0 数起（这一阶段已消费的样本数 = 当前步数减去上次切换的步数，乘以 global batch）。这解决了「新索引怎样解释旧整数」，但每份数据又会从自己的第 0 个样本读起：新阶段如果还用同一个 web 前缀和同一个种子，读的还是上一阶段读过的那些。所以阶段切换适合换一批新数据（例如退火阶段的高质量数据），不适合在同一份数据上调比例。它还要求各阶段的 global batch 相同。

**Energon**：按数据集存进度。`migrate_dataloader_state()` 把旧状态迁移到新配方上：配置没变的数据集保留各自的进度，新加的从头开始，混合、打乱、打包这些组合层按新配方重建。约束是新数据集要加在配方末尾，不能删除或调换已有的条目（会改变后面数据集的 worker 分配）；改权重（包括改成 0）不影响。文档也写明：迁移保留每份的进度，但不保证全局样本序列与旧配方衔接；路径、`split_part`、子集或过滤器改了的数据集从头开始。

**Streaming**：`state_dict` 只有 `epoch` 与 `sample_in_epoch`，和 Megatron 一样不记每个 stream 读到哪。改了 stream 的组成或比例，同一个 `sample_in_epoch` 对应的是另一个样本序列。

**Ray Data**：第八章的行 id 记录不依赖比例，改比例后照样能跳过已读的行。

### 6. 数据本身被换掉

最危险的是数据在原路径上被换掉：例如重跑了一次去重（阈值改了），新的 web 写回了原来的路径。文档的行号全变了，同一个整数位置指向的是另一批文档。

Megatron 不会发现。GPTDataset 的缓存描述里有数据路径、要取的样本数、种子和切分等配置，与文件内容无关；路径和配置都没变时，它照用旧的缓存索引，索引里的文档编号对着的是新文件里的另一批文档。缓存被清掉时它按新文件重建索引，`consumed_train_samples` 照旧，训练从新数据的某个位置接着读。两种情况都不报错。

防法是第二章那份清单：

- **版本写进路径**：`s3://corpus/v3/web/`，新数据写到 `v4/`，同一路径下的内容永不改变。
- **校验和写进训练 checkpoint**：存 checkpoint 时把清单的 sha256 一起存下，恢复时比对，不一致就停下，由人决定是从头读还是有意切换。

## 八、不写分片，直接从流水线读

前七章都假设先写出分片，训练再读。另一种做法是不写分片：训练时直接从 Parquet 读，tokenize、打包在训练集群的 CPU 上做，用 Ray Data 的 `streaming_split` 把数据流切给各个训练 worker。Ray 2.61.0 的写法：

```python
import ray
import ray.train
from ray.train import DataConfig, DatasetCheckpointConfig, ScalingConfig
from ray.train.torch import TorchTrainer

ds = ray.data.read_parquet("s3://corpus/v3/edu/").map_batches(
    Tokenize, compute=ray.data.ActorPoolStrategy(size=32))

def train_loop(config):
    ckpt = ray.train.get_checkpoint()
    state = load_data_state(ckpt) if ckpt else None        # 自己从训练 checkpoint 里取出
    it = ray.train.get_dataset_shard("train", state_dict=state)
    for step, batch in enumerate(it.iter_torch_batches(batch_size=14)):
        train_step(batch)
        if step % 500 == 0:
            save_checkpoint(model, data_state=it.state_dict())

trainer = TorchTrainer(
    train_loop,
    scaling_config=ScalingConfig(num_workers=64, use_gpu=True),
    datasets={"train": ds},
    dataset_config=DataConfig(
        dataset_checkpoint_configs={"train": DatasetCheckpointConfig(id_column="id")}),
)
```

**说明**：

- **`DataConfig` 默认对数据集调用 `streaming_split(64, equal=True)`**，每个训练 worker 拿到一个迭代器，数据边生成边分发。
- **位置按行 id 记**（`RowIDBasedDataIteratorCheckpointer`）：每个 rank 把已经交给训练的行的 id 异步写成 Parquet，路径是 `{checkpoint_path}/rank={r}/epoch={x}/checkpoint={y}/chunk_{z}.parquet`；`it.state_dict()` 只存 epoch、checkpoint 序号、根路径和 id 列名。恢复时读回所有 rank 写下的 id，在读入时把它们过滤掉。
- **所以它与 DP 大小无关**；只要 id 在所有来源里都不重复，改比例、加数据源也不会读错已读的行。代价是要存下每一行的 id，示例读的是 edu，一个 epoch 1998 万行就是 1998 万个 id，换成 web 是 2.76 亿个；恢复后剩下的行的顺序也不再与不中断时相同。
- **这是实验性的接口**：`DatasetCheckpointConfig` 标为 alpha，只在 Ray Train V2 里支持，只支持切分过的数据集；`id_column` 的值要全局唯一。
- **能和 `mix` 一起用，但三份数据的 id 会撞。**按 2.61.0 的源码，只要计划里每一条输入都来自读取算子就能恢复：过滤加在每一份的读入后面，在 `mix` 之前（`planner.py` 的 `_check_supports_checkpointing`）。过滤用的是同一份已读 id 清单，不分来源。edu 是 web 的子集，合成改写又沿用原文的 id，一篇在 edu 里读过，恢复时 web 里的同一篇和它的改写也会被跳过，而且不报错。混合之前要把来源拼进 id（如 `edu/<id>`）写回 Parquet，或者设 `generate_id_column=True`，让 Ray 按「文件、row group、行号」生成 id（只支持 Parquet）。恢复后 `mix` 的行数从零重新计，比例只对剩下的行成立。这两点是读源码得出的，没有实跑。

什么样的训练值得这样做：

| 情形 | 先写分片 | 直接从流水线读 |
|---|---|---|
| 文本预训练 | 合适：tokenize 一次 187 核·小时，几周的训练反复读 | 每读一遍 tokenize 一遍，还要在训练集群上配 CPU |
| 多模态、每轮重新做增强 | 增强后的结果每轮不同，存不下 | 合适：解码与增强本来就要在训练时做 |
| 数据还在变（边训边加） | 每次加数据都要写一批分片、改配方 | 合适：按行 id 记位置，加数据不影响已读的行（id 要跨来源唯一） |
| 要求逐样本可复现 | 合适：整数位置加种子 | 恢复后顺序不同 |

Table: 先写分片与直接从流水线读的取舍

## 九、本文小结

- **tokenize 很便宜。**2623 亿 token 约 187 核·小时，一台 128 核的机器 1.5 小时；`.bin` 合计 1.05 TB（每 token 4 字节）。
- **交付时附一份清单。**文件、行数、校验和、产出作业的版本、tokenizer；版本号写进路径，同一路径下不换内容。
- **一片多大看读法。**Megatron 按字节偏移读，一份来源一对大文件即可；Streaming 与 Energon 按分片读，几十到几百 MiB 一片。
- **比例在训练时定更灵活，代价在恢复。**按篇配比的框架要换算成 token 比例：按篇 0.60 / 0.25 / 0.15，按 token 是 0.594 / 0.336 / 0.069。
- **读带宽不是问题，放大才是。**64 张卡只要 2.1 MB/s；Megatron 默认 `bin_chunk_nbytes` 下每篇文档取 256 MiB，放大约 9.5 万倍（推算），调到 64 KiB 约 23 倍。
- **位置是整数，缩容就容易。**Megatron 只要求 global batch 能被 `micro_batch × DP` 整除；Streaming 要固定 `num_canonical_nodes`；Energon 要把 worker 状态重新分配；torchtitan v0.5.0 不支持。
- **一个整数记不住「每份读到哪」。**Megatron 改了权重或加了数据源，同一个整数会让一些样本重读、一些被跳过，而且不报错；Energon 按数据集存进度，Ray Data 按行 id 记。

**落地顺序**：

1. 定 tokenizer，把三份产出写成 `.bin` / `.idx`，版本号写进路径，生成清单；
2. 选 global batch：能被可能用到的几种卡数整除；
3. 从对象存储读时改用 `msc://` 路径，或者改代码把 `bin_chunk_nbytes` 调小，或者先拷到本地；
4. 先用小模型做配比实验，比例尽量在正式训练开始前定下；
5. 训练中要改比例或加数据，用阶段切换换一批新数据，或者换用按数据集记进度的加载器；
6. 存 checkpoint 时把清单的校验和一起存下，恢复时比对。

**配套代码**：`ai-learning-labs/training-data-engineering/04_delivery.py`，输出在 `expected/04_delivery.txt`。第 1 段测 tokenize 吞吐，要 `transformers`；第 2 至 4 段只用标准库：分片与读取的账、DP 64 → 56 时 Megatron 的采样器怎样重新切分、混合索引（照 `helpers.cpp` 逐行写）在改权重后的读取变化。只用 CPU，没有起训练。

## 十、自测

1. 本例三份产出的 tokenize 要多少核·小时？为什么说它用不着分布式作业？
   <details markdown="1"><summary>答案</summary>
   2623 亿 token ÷ 每核每秒约 39 万 token ≈ 187 核·小时，一台 128 核的机器约 1.5 小时；只有作业一（约 5.6 万核·小时）的 0.3%。
   </details>
2. 同样 2623 亿 token，词表 50257 和 128k 时 `.bin` 各多大？
   <details markdown="1"><summary>答案</summary>
   词表小于 65500 时 Megatron 用 `uint16`，约 525 GB；大于时用 `int32`，约 1.05 TB。
   </details>
3. 按篇数配比 0.60 / 0.25 / 0.15，为什么合成数据只占 7% 的 token？
   <details markdown="1"><summary>答案</summary>
   合成数据每篇平均 360 token，web 771、edu 1045。token 比例是 0.60 × 771 : 0.25 × 1045 : 0.15 × 360，归一化后约 0.594 / 0.336 / 0.069。
   </details>
4. 64 张卡训练 8B 模型只要 2.1 MB/s，为什么从对象存储读会变成约 187 GiB/s？
   <details markdown="1"><summary>答案</summary>
   Megatron 的 `_S3BinReader` 只缓存一块，块大小默认 256 MiB；一个样本里的每篇文档各读一次，`document_index` 打乱过，几篇互不相邻，几乎每篇都取一整块。web 一个样本约 11.6 篇，每秒 64.4 个样本就是约 750 次请求、187 GiB/s（推算）。把 `bin_chunk_nbytes` 调到 64 KiB 左右，放大降到约 23 倍，请求数不变。
   </details>
5. global batch 896、micro batch 2，DP 从 64 降到 56，Megatron 能接着读吗？global batch 1024 呢？
   <details markdown="1"><summary>答案</summary>
   896 能被 2 × 56 整除，能接上，这一步仍是 [896000, 896896) 这 896 个样本，只是每个 rank 拿 16 个而不是 14 个。1024 不能被 112 整除，只能改 global batch。
   </details>
6. Energon 每个 rank 4 个 worker，DP 64 降到 56，`energon checkpoint redist` 为什么不行？怎样提前避免？
   <details markdown="1"><summary>答案</summary>
   256 份 worker 状态不能平均分给 56 个 rank。提前避免：选能整除的 worker 数（每个 rank 7 个，448 份），或者训练开始前固定逻辑 worker 数，让新的物理 worker 总数是它的倍数。
   </details>
7. Megatron 训练到第 200,000 个样本时加进一份新数据、改了权重，直接用原 checkpoint 重启会怎样？
   <details markdown="1"><summary>答案</summary>
   混合索引按新权重重建，`consumed_train_samples` 仍是 200,000。本例 web 和 edu 各有 1 万个样本会被再读一遍，新数据的前 2 万个被跳过，没有报错。原因是这个整数只记了总数，没记每份读到哪。
   </details>
8. 重跑去重后把新数据写回原路径，Megatron 恢复时会发现吗？怎样防？
   <details markdown="1"><summary>答案</summary>
   不会。缓存描述里只有路径、样本数、种子和配置，与文件内容无关。防法：版本写进路径，同一路径不换内容；checkpoint 里存清单的校验和，恢复时比对。
   </details>

[^q0]: 2623 亿 token 的 tokenize 约 187 核·小时（在 2013 年的 i7-4770HQ 上单核实测每秒约 39 万 GPT-2 token），一台 128 核的机器 1.5 小时。按 4 字节一个 token，`.bin` 合计 1.05 TB。Megatron 按字节偏移读，一份来源写一对大文件即可；Streaming 与 Energon 按分片读，默认 64 MiB 一片时约 1.56 万片。详见[第三章](#三tokenize-与写出)。
[^q1]: 离线混成一份最简单，但改一次比例要重写 1 TB；训练时按权重读（Megatron 的混合索引、Energon 的 blend、Streaming 的 stream、Ray Data 的 `mix`）能随时改，代价在恢复时。按篇数配比的框架里，按篇 0.60 / 0.25 / 0.15 对应 token 比例 0.594 / 0.336 / 0.069。详见[第五章](#五比例在哪一层)。
[^q2]: 8B 模型、64 张 H100、MFU 40%（假设）时每秒约 52.7 万 token，只要 2.1 MB/s。贵的是放大：Megatron 的对象存储读取对样本里的每篇文档各发一次请求，默认每次取一整块 256 MiB；web 一个样本约 11.6 篇，合计约 187 GiB/s，是需要量的约 9.5 万倍（读源码推算）；`bin_chunk_nbytes` 调到 64 KiB 时约 23 倍，每秒约 750 个请求。详见[第六章](#六从对象存储读)。
[^q3]: Megatron 能：位置是一个整数，global batch 896 能被 2 × 56 整除，这一步的 896 个样本不变。Streaming 固定 `num_canonical_nodes` 能；Energon 8.0.0 要求 worker 总数能被新的 rank 数整除，或者事先固定逻辑 worker 数；torchtitan v0.5.0 报错拒绝。详见[第七章](#七接着读)。
[^q4]: Megatron 的整数只记总数，改权重后混合索引重建：本例在第 200,000 个样本处，web 和 edu 各重读 1 万个，新数据的前 2 万个被跳过，不报错。阶段切换适合换一批新数据。Energon 的 `migrate_dataloader_state()` 按数据集保留进度，新数据集要加在末尾；Ray Data 按行 id 记位置，不受比例影响，前提是 id 在各来源之间不重复。详见[第七章](#七接着读)。
