---
layout: post
series: training-data-engineering
title: "训练数据工程（04）：交付给训练——分片、混合、流式读取与断点续读"
subtitle: "Delivering Data to Training: Sharding, Mixing, Streaming and Resuming"
date: 2026-10-12 21:40:00
tags: [Data Pipeline, Training, Megatron, Energon, Streaming, Checkpoint, AI, AI-Infra]
catalog: true
---

> 这是大纲草稿：只有引言、核心问题、主线图、章节表与大纲附注，正文等大纲确认后再写。

前三篇的产出是三份 Parquet：FineWeb 主体、Edu 高分子集、合成改写。训练任务读的不是 Parquet：Megatron 要 `.bin` / `.idx`，Energon 要带索引的分片，MosaicML Streaming 要 MDS。从 Parquet 到训练分片要经过一次 tokenize 与写出；比例在哪一层实现、数据位置怎样记，又决定了训练中断几十次、DP 大小变了、中途加了一份新数据之后，还能不能接着读、读到的是不是同一批样本。

> **三份产出要按固定比例喂给一个 8B 模型的预训练，分片放在对象存储上。数据要写成什么格式、一片多大？比例在离线写入时定，还是训练时按权重读？64 个 DP rank 同时启动时，对象存储要承受多少请求？训练中断后 DP 从 64 降到 56，数据位置还能接上吗？中途加进一份新的合成数据呢？**

文中的训练侧以 Megatron Core v0.21.0、Megatron-Energon 8.0.0、torchtitan v0.5.0、MosaicML Streaming v0.13.0 为准，产出分片的作业以 Ray 2.61.0 为准。

## 一、总览

本篇按数据从管线走到训练步的顺序：第二章定交接的内容；第三章是 tokenize 与写出分片这次作业；第四章比较几种分片格式；第五章讲比例在哪一层实现；第六章讲训练时从对象存储读；第七章讲中断、缩容与数据变化之后怎样接着读；第八章讲不写分片、训练时直接从流水线读的做法。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从管线的产出到训练读到的样本，先产出分片，再定比例与读法，最后是接着读
flowchart TB
    C2["<b>交接什么（第二章）</b><br/>• 三份产出与它们的版本<br/>• tokenizer 版本与清单<br/>• 训练侧要求的三样性质"]
    subgraph SHARD["产出分片（第三、四章）"]
        direction TB
        C3["<b>tokenize 与写出（第三章）</b><br/>• 一次 CPU 作业：多少核、多久<br/>• 一片多大、多少片<br/>• 写出时就打乱还是训练时打乱"]
        C4["<b>分片格式（第四章）</b><br/>• .bin / .idx、MDS、Energon 的分片<br/>• 位置能否写成一个整数<br/>• 对象存储上一次读要几个请求"]
        C3 -->|"写成哪种格式"| C4
    end
    C5["<b>比例在哪一层（第五章）</b><br/>• 离线混成一份<br/>• 训练时按权重读<br/>• 改比例、加数据源各要付什么"]
    C6["<b>从对象存储读（第六章）</b><br/>• 带宽够，难在首字节延迟与请求数<br/>• 本地缓存与预下载<br/>• 64 个 rank 同时启动"]
    C7["<b>接着读（第七章）</b><br/>• DP 大小改变：四个框架各怎样<br/>• 数据集改变：加源、重跑去重<br/>• 版本校验"]
    C8["<b>不写分片，直接从流水线读（第八章）</b><br/>• Ray Data 接 Ray Train<br/>• 适合什么、不适合什么"]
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

- **交接什么**：三份产出各自的版本与清单，tokenizer 的版本；训练侧要求数据有三样性质：任一位置可以定位、给定种子顺序确定、版本可以校验（第二章）。
- **tokenize 与写出**：本例约几千亿 token 的 tokenize 是一次 CPU 作业，用第一篇的流水线跑；一片多大由对象存储的请求开销与恢复时要重读的量共同决定；写出时就全局打乱，还是训练时打乱（第三章）。
- **分片格式**：Megatron 的 `.bin` / `.idx`、MosaicML 的 MDS、Energon 8.0.0 支持的 WebDataset / Parquet / BinIdx，比较三点：数据位置能否写成一个整数、对象存储上读一个样本要几个请求、改 DP 大小后能否接着读（第四章）。
- **比例在哪一层**：方案一离线混成一份，方案二训练时按权重读（Megatron 的混合索引、Energon 的 blend、Streaming 的多个 stream、Ray Data 的 `mix`），各自在改比例、加数据源时要付什么（第五章）。
- **从对象存储读**：预训练读数据的平均带宽只有几十 MB/s，难处在首字节延迟、请求数和启动时的并发；Megatron 的 256 MiB 块、Streaming 的本地缓存与预下载（第六章）。
- **接着读**：改变 DP 大小时 Megatron 靠整数位置可以，Streaming 靠 `num_canonical_nodes` 可以，Energon 8.0.0 新增了按拓扑迁移，torchtitan v0.5.0 仍然拒绝；数据集本身变了以后，旧位置指向哪里（第七章）。
- **不写分片，直接从流水线读**：Ray Data 的 `streaming_split` 接 Ray Train，训练时再做预处理；它的数据位置怎样存（`DataIteratorCheckpointer`），什么样的训练值得这样做（第八章）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 | 三份产出走到哪一步 |
|---|---|---|---|
| 二 | 交接什么 | 产出清单：路径、文档数、token 数、校验和<br/>tokenizer 版本<br/>训练侧要求的三样性质 | 三份 Parquet 各有一个版本号 |
| 三 | tokenize 与写出 | tokenize 的吞吐与核·小时<br/>分片大小：请求开销与恢复重读量<br/>写出时全局打乱的代价 | 写成几千个分片 |
| 四 | 分片格式 | `.bin` / `.idx`（只补产出方式，格式本身链到《训练稳定性与数据管线》）<br/>MDS：分片、索引与 `num_canonical_nodes`<br/>Energon 8.0.0 的 Parquet 与 BinIdx 数据集 | 选定一种格式 |
| 五 | 比例在哪一层 | 方案一：离线混成一份<br/>方案二：训练时按权重读，四种实现<br/>每种方案下改比例、加数据源、多阶段要做什么 | 网页、高分、合成按比例进入训练 |
| 六 | 从对象存储读 | 读带宽的需求（引用《预训练数据工程》的账）<br/>首字节延迟、请求数、并发连接<br/>本地缓存、预下载、启动时的并发 | 64 个 rank 开始读 |
| 七 | 接着读 | 三条要求不重讲，只看两类变化<br/>DP 大小改变：Megatron、Streaming、Energon 8.0.0、torchtitan v0.5.0<br/>数据集改变：加源、重跑去重后行号变了<br/>用版本号与校验和发现数据被换过 | 中断后 DP 从 64 降到 56；第三周加进一份新合成数据 |
| 八 | 不写分片，直接从流水线读 | Ray Data `streaming_split` 与 Ray Train<br/>`DataIteratorCheckpointer` 存什么<br/>文本预训练与多模态训练的取舍 | 同一份数据换一种交接方式 |
| 九、十 | 小结与自测 | 要点、落地顺序、自测题 | |

Table: 本文的章节安排

## 大纲附注（写正文时删除）

### 与已有文章的分工

- **已讲过**（本篇不重复，只链接）：
  - 离线 tokenize 与在线 tokenize 的对照、`.bin` / `.idx` 的布局、GPTDataset 的三个索引与缓存、按权重的贪心混合、多阶段切换、打包与 `cu_seqlens`：《训练稳定性与数据管线》第六章。
  - 流式读取（Megatron 的对象存储读取、HF streaming）、可恢复的三条要求、Megatron 的整数位置、torchtitan 的迭代器状态、DeepSpeed、数据等待与 MFU、可恢复数据加载器的检查表：同篇第七章。第七章第 1 节已提到 StreamingDataset「支持恢复时改变 world size」，只一句。
  - WebDataset 与 Energon 的索引、按样本区间分 worker、Energon 的恢复：《多模态训练的数据管线》第二、八章（Energon 7.4.1）。
  - 训练时读数据的平均带宽只有几十 MB/s、加载器要做的四件事：《预训练数据工程》第六章第 4、5 节。
  - 数据集的读路径、缓存层、对象存储与并行文件系统的定位：AI 平台工程《存储与 checkpoint I/O》第二章。
- **本篇接在哪里**：前面的文章都从「数据已经是训练格式」开始。本篇补上产出这一端（tokenize 与写出、分片大小、比例在哪一层），以及恢复时两类它们没展开的变化：DP 大小改变与数据集改变。

### 关键资料与版本

- Megatron Core v0.21.0：`megatron/core/datasets/`（与《训练稳定性与数据管线》用的 0.18.0 相比，`gpt_dataset.py`、`blended_megatron_dataset_builder.py` 等有改动，写正文时逐处对照）、`tools/preprocess_data.py`。
- Megatron-Energon 8.0.0（2026-11-27）发布说明：新增按拓扑迁移的 checkpoint（可在不同的 rank 数与 worker 数上恢复）、Parquet 与 Megatron-LM BinIdx 数据集格式；7.x 的 checkpoint 不能恢复。`docs/source/advanced/repro_scaling.md`（全局 batch 不变、`world_size × num_workers` 不变时可复现）。
- MosaicML Streaming v0.13.0：`docs/source/distributed_training/elastic_determinism.md`、`fast_resumption.md`、`streaming/base/shuffle/py1e.py`、`dataset.py` 的 `state_dict`。
- torchtitan v0.5.0：数据加载移到 `torchtitan/components/data/`，`loader.py` 改为基于 Grain 的 `GrainDataLoader`（《训练稳定性与数据管线》讲的是 v0.3.0 的 `StatefulDataLoader`）；`load_state_dict` 遇到 `dp_world_size` 不同仍报错「cannot resume after changing the effective data-parallel degree」。
- Ray 2.61.0：`doc/source/data/mixing-data.md`（`Dataset.mix`：按块混合，落后最多的来源先取）、`python/ray/data/checkpoint/data_iterator_checkpointer.py`、`working-with-pytorch.md`。

### 没核实到的

- 本例三份产出的 token 总数：网页主体 2126 亿 GPT-2 token 有公开数字；换成目标模型的 tokenizer 后是多少、合成部分多少，要等前两篇的账算完。
- Energon 8.0.0 按拓扑迁移的具体约束（是否仍要求全局 batch 不变）：发布说明只写了能力，写正文时读 `docs/source/basic/save_restore.md` 与源码。
- MosaicML Streaming 最后一次发布是 2025-07-15，此后没有新版本；是否仍在维护需要作者判断要不要作为主要对照。

### 需要作者定的问题

- 第八章（Ray Data 直接接 Ray Train）是否保留：它是「交付」的另一种形态，但文本预训练很少这样做。建议：保留，篇幅压到一章，说明它适合多模态与需要每轮重新增强的训练。
- 训练侧主线用 Megatron（和《训练稳定性与数据管线》一致）还是换成 Energon 8.0.0（能讲按拓扑迁移这个新能力）。建议：主线仍用 Megatron 的 `.bin` / `.idx`，第七章对照 Energon 8.0.0 与 Streaming。
