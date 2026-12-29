---
layout: post
series: training-data-engineering
title: "训练数据工程（02）：用 GPU 去重和打分过滤"
subtitle: "GPU Deduplication and Quality Scoring"
date: 2026-10-12 21:20:00
tags: [Data Pipeline, Deduplication, MinHash, RAPIDS, NeMo Curator, GPU, AI, AI-Infra]
catalog: true
---

> 这是大纲草稿：只有引言、核心问题、主线图、章节表与大纲附注，正文等大纲确认后再写。

去重和打分是数据管线里最早搬上 GPU 的两步，但它们在 GPU 上快的原因不一样。打分是逐条的：每篇文档独立过一遍分类器，和推理服务一样，快慢看 batch 排得好不好。去重要看全部数据：两篇文档是否重复，要把它们的签名放到同一张卡上比，中间是一次跨所有卡的 shuffle 和一次图上的连通分量。前者能挂进上一篇的流式流水线，后者不能。

> **NeMo Curator 公布的模糊去重，在 3 台 H100 节点上从 10.7 小时降到 0.65 小时。这 16 倍快在算签名、LSH 分桶的 shuffle，还是连通分量？给 CC-MAIN-2024-10 的 2.76 亿篇文档跑一遍教育价值分类器，要多少 GPU 小时，为什么要先按长度排序？去重为什么不能像打分那样挂进流式流水线？**

文中的机制以 NeMo Curator v1.4.0 及其依赖的 RAPIDS 26.8（cuDF、cuML、cuGraph、RapidsMPF）为准。MinHash 与 LSH 的数学不再推导，见《预训练数据工程》与《LLM 时代的经典机器学习》的《去重》。

## 一、总览

本篇按作业的形状组织：第二章先把去重和打分分成两类 GPU 作业，算清各自要搬多少数据；第三到五章是要看全部数据的三种去重（精确、模糊、语义），每种都拆成「每张卡各算各的」和「跨卡交换」两半；第六章是逐条的打分；第七章讲两类作业为什么要用不同的执行器；第八章把 CPU 与 GPU 的时间和价钱放在一起。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：两类 GPU 作业，先讲看全部数据的去重，再讲逐条的打分，最后是执行器与账
flowchart TB
    C2["<b>两类 GPU 作业（第二章）</b><br/>• 去重：要看全部数据，中间有跨卡交换<br/>• 打分：逐条独立，和推理服务同形<br/>• 2.76 亿篇的签名、边、嵌入各多大"]
    subgraph DEDUP["看全部数据：三种去重（第三至五章）"]
        direction TB
        C3["<b>精确去重（第三章）</b><br/>• 每张卡算哈希<br/>• 按哈希 shuffle，同一哈希落到同一张卡"]
        C4["<b>模糊去重（第四章）</b><br/>• cuDF 算 MinHash 签名<br/>• LSH 分桶：多卡 shuffle 与显存溢写<br/>• 建边、cuGraph 弱连通分量"]
        C5["<b>语义去重（第五章）</b><br/>• 嵌入模型推理<br/>• 多卡 k-means<br/>• 簇内两两余弦：一次矩阵乘"]
        C3 -->|"只抓逐字相同"| C4
        C4 -->|"只抓字面相近"| C5
    end
    C6["<b>逐条打分（第六章）</b><br/>• 分类器推理：按长度排序、截断、batch<br/>• 一次读入，几个分类器一起打<br/>• 2.76 亿篇 → Edu ≥ 3 分的 1998 万篇"]
    C7["<b>两类作业的执行器（第七章）</b><br/>• 去重：常驻 Actor 加 UCX 通信<br/>• 打分：挂进流式流水线"]
    C8["<b>CPU 与 GPU 的账（第八章）</b><br/>• 公开的时间与价钱<br/>• 推算到 CC-MAIN-2024-10"]
    C2 -->|"先讲交换多的一类"| C3
    C5 -->|"嵌入推理与打分是同一类活"| C6
    C6 -->|"两类作业要的运行方式不同"| C7
    C7 -->|"值不值得上 GPU"| C8
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef dedup fill:#e3f2fd,stroke:#1565c0;
    classDef score fill:#fff3e0,stroke:#ef6c00;
    class C2,C7,C8 base;
    class C3,C4,C5 dedup;
    class C6 score;
```

**说明**：

- **两类 GPU 作业**：去重每一步的输入是全部文档的某种中间结果，打分每一步只看一篇；给 2.76 亿篇文档算出签名、候选边、嵌入各多大，决定它们放不放得进 32 张卡的显存（第二章）。
- **精确去重**：哈希在各卡上各算各的，按哈希值 shuffle 之后，同一哈希的文档落在同一张卡上，组内只留一篇（第三章）。
- **模糊去重**：NeMo Curator 的五个阶段：cuDF 的 `str.minhash` 用 24 字符 n-gram、20 个 band × 13 个哈希算签名；LSH 分桶是一次多卡 shuffle，每次处理 5 个 band，显存不够时溢写到主机内存；同桶文档变成边，cuGraph 求弱连通分量，每个分量留一篇（第四章）。
- **语义去重**：先用嵌入模型给每篇文档算向量，多卡 k-means 分簇，簇内两两算余弦相似度（fp16 矩阵乘），超过阈值的只留一篇（第五章）。
- **逐条打分**：分类器推理的吞吐取决于 padding 有多少：按 token 长度排序后组 batch、截断到模型上限；同一批文档一次读入、几个分类器一起打（第六章）。
- **两类作业的执行器**：模糊去重的 shuffle 和连通分量要在固定的一组 GPU 进程之间直接通信，只能在常驻 Actor 上跑；打分可以作为上一篇流水线里的一个 GPU 段（第七章）。
- **CPU 与 GPU 的账**：NeMo Curator 公布的时间与价钱，以及推算到本例的数字（第八章）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 | CC-MAIN-2024-10 走到哪一步 |
|---|---|---|---|
| 二 | 两类 GPU 作业 | 看全部数据与逐条两类的区别<br/>签名、候选边、嵌入的字节数<br/>32 张 H100 的显存放得下多少 | 2.76 亿篇文档的各种中间结果各多大 |
| 三 | 精确去重 | 归一化、每卡算哈希<br/>按哈希 shuffle 的数据流<br/>组内留哪一篇 | 逐字相同的转载被删掉 |
| 四 | 模糊去重 | `MinHashStage`：cuDF `str.minhash` / `minhash64`，24 字符 n-gram<br/>`LSHStage`：按 band 分批 shuffle（RapidsMPF、UCXX），RMM 池与溢写<br/>`BucketsToEdgesStage` 与 `ConnectedComponentsStage`（cuGraph，2D 划分）<br/>`IdentifyDuplicatesStage`：删除清单<br/>20 × 13 的 S 曲线与 FineWeb 的 14 × 8 对照（数学链接） | 近似重复的网页变成一个个连通分量 |
| 五 | 语义去重 | 嵌入推理<br/>多卡 k-means（cuML `KMeansMG`）<br/>簇内两两余弦、`eps` 阈值、留难样本还是易样本 | 字面不同、内容相同的页面 |
| 六 | 逐条打分 | 分类器的 batch、按长度排序、截断<br/>几个分类器共用一次读入与 tokenize<br/>fastText（CPU）与 DeBERTa / 嵌入分类器（GPU）的取舍 | 打完分，≥ 3 分的 1998 万篇留下 |
| 七 | 两类作业的执行器 | NeMo Curator 的三种执行器：Xenna、Ray Data、Actor 池<br/>模糊去重为什么只接受 Actor 池执行器<br/>RAFT 句柄与 UCX：一组 GPU Actor 之间直接通信 | 去重作业与打分作业怎样各自提交 |
| 八 | CPU 与 GPU 的账 | 10.7 h → 0.65 h 与 \$315 → \$190 的口径<br/>1、2、4 节点的扩展<br/>推算 CC-MAIN-2024-10 的去重与打分时间 | 本例要几台、几小时 |
| 九、十 | 小结与自测 | 要点、落地顺序、自测题 | |

Table: 本文的章节安排

## 大纲附注（写正文时删除）

### 与已有文章的分工

- **已讲过**：
  - 为什么去重、四个粒度、MinHash 无偏性、LSH 的 S 曲线、datatrove 的四阶段（签名、分桶、聚类、选择）与传递闭包的误删、FineWeb「跨快照去重反而更差」、语义去重的思路：《预训练数据工程》第四章（尤其第 3、4、6 节）；完整推导在《去重》。
  - 模型打分的三种打分器（FineWeb-Edu、DCLM、Llama 3）、阈值是「质量 vs 数量」的旋钮、打分器的偏差：《预训练数据工程》第三章第 3 节。
- **本篇接在哪里**：同样四个阶段，讲每个阶段在多卡上的数据流、哪一步的数据要跨卡、显存放不下时怎么办；打分讲推理吞吐，不讲打分标准。

### 关键资料与版本

- NeMo Curator v1.4.0：`nemo_curator/stages/deduplication/{exact,fuzzy,semantic}/`、`shuffle_utils/rapidsmpf_shuffler.py`、`fuzzy/connected_components.py`（pylibcugraph）、`stages/text/classifiers/`（`fineweb_edu.py`、`quality.py`，默认 `sort_by_length=True`、`model_inference_batch_size` 256 或 1024）、`backends/`（`xenna`、`ray_data`、`ray_actor_pool`）；`pyproject.toml` 钉 RAPIDS 26.8、`ray>=2.57.0`。
- `FuzzyDeduplicationWorkflow` 默认：`char_ngrams=24`、`num_bands=20`、`minhashes_per_band=13`、`bands_per_iteration=5`、`lsh_rmm_pool_size="auto"`（空闲显存的 90%）、溢写上限为池的 80%；`perform_removal=True` 尚未实现（抛 `NotImplementedError`）。
- NeMo Curator v1.4.0 README 的吞吐表（来源为 NVIDIA scaling 文档）。

### 没核实到的

- 16 倍那组数字的数据规模与 CPU 对照实现（README 只写「RedPajama v2 subset」「CPU-based alternative」）；写正文前读 NVIDIA 的 scaling 文档原文。
- FineWeb-Edu 分类器（Snowflake-arctic-embed 加线性头）在 H100 上的每秒文档数：没有公开数字，按参数量与平均长度推算。
- 三阶段（签名、shuffle、连通分量）各占多少时间：没有公开的分阶段数字；正文按数据量推算并写明假设，或请作者决定是否省略。

### 需要作者定的问题

- 见总纲附注第 1 个问题：打分是否挪到第一篇。若挪走，本篇去掉第六章，第五章的嵌入推理留在本篇（它是语义去重的一部分）。
