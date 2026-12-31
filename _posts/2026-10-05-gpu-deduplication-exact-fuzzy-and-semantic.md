---
layout: post
series: training-data-engineering
title: "训练数据工程（02）：用 GPU 去重——精确、模糊与语义去重的数据怎样在卡间交换"
subtitle: "GPU Deduplication: How Exact, Fuzzy and Semantic Dedup Move Data Between GPUs"
tags: [Data Pipeline, Deduplication, MinHash, RAPIDS, NeMo Curator, GPU, AI, AI-Infra]
catalog: true
date: 2026-10-05
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 NeMo Curator v1.4.0、datatrove v0.11.0、Data-Juicer v1.6.4 发布于本文日期之后。

[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)把 CC-MAIN-2024-10 的处理拆成两个作业：作业一在 CPU 上抽正文、过规则，留下约 4.97 亿篇；作业二在 GPU 上给 2.76 亿篇打分。夹在中间的是去重。它和前后两个作业不一样：一篇文档是不是重复，要和其他所有文档比过才知道，所以每一步的输入都是全部文档的某种中间结果，不能一个 block 一个 block 地流过去。

本篇讲这一步怎样放到 GPU 上跑：每一步产出多少数据，哪一步要在卡与卡之间交换、交换多少，显存放不下时怎么办。

> **给 4.97 亿篇文档做模糊去重，签名、分桶、边各有多大，哪一步要跨卡交换、交换多少？[^q0] 同一个桶里的几篇文档怎样变成「留一篇、删其余」，为什么相似度只有 0.25 的两篇也会被删掉一篇？[^q1] 语义去重比模糊去重多出来的 GPU 时间花在哪一步？[^q2] FineWeb 在 CPU 上用 datatrove 做同一件事，哪一步只能单进程跑，GPU 版怎样把它拆开？[^q3]**

文中的机制以 NeMo Curator v1.4.0 为准，它用 RAPIDS 的几个库在 GPU 上做表格和图运算：cuDF（GPU 上的 DataFrame）、cuML（GPU 上的机器学习算法，这里用 k-means）、cuGraph（GPU 上的图算法，这里用连通分量）、RapidsMPF（多卡之间的 shuffle），版本是它依赖的 RAPIDS 26.08。对照的两种实现：datatrove v0.11.0 里 FineWeb 用的代码（`examples/fineweb.py`），以及 Data-Juicer 1.6.4 跑在 Ray 上的 MinHash 去重。MinHash 与 LSH 的数学（为什么签名相等的概率等于 Jaccard 相似度、S 曲线怎样随 band 数变化）不再推导，见[《预训练数据工程》](/pretraining-data-pipeline-dedup-filtering-and-mixture.html)第四章与[《去重——MinHash 与 LSH 的概率》](/deduplication-minhash-and-lsh-probabilities.html)。

## 一、总览

本篇先算每一步的数据量，再按三种去重的顺序讲数据怎样在卡间流：第二章给 4.97 亿篇文档的每个中间结果算大小，并说明 NeMo Curator 公布的加速数字能回答什么、不能回答什么；第三章是最简单的精确去重，用它讲清「按键 shuffle」；第四章是本篇的主体，模糊去重的五个阶段，每个阶段都按「步骤 → 数据结构 → 本例多大」讲；第五章是语义去重；第六章讲这类作业为什么要用常驻的 Actor 组来跑；第七章和另外两种实现对照：FineWeb 用的 datatrove，以及把并查集拆到多个 Ray Actor 上的 Data-Juicer。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先算数据量，再按精确、模糊、语义三种去重讲数据怎样在卡间流，最后是运行方式与另外两种实现
flowchart TB
    C2["<b>每一步的数据量（第二章）</b><br/>• 4.97 亿篇的哈希、签名、分桶行、边、向量各多大<br/>• 公开的 16 倍能回答什么"]
    subgraph DEDUP["三种去重的数据流（第三至五章）"]
        direction TB
        C3["<b>精确去重（第三章）</b><br/>• 每张卡算 md5<br/>• 按哈希 shuffle，同一哈希落到同一张卡"]
        C4["<b>模糊去重（第四章）</b><br/>• 签名 → (id, bucket) 行 → shuffle<br/>• 同桶连边 → 弱连通分量 → 删除清单<br/>• 多卡连通分量：每轮只交换前沿的标签"]
        C5["<b>语义去重（第五章）</b><br/>• 嵌入推理 → 多卡 k-means<br/>• 簇内排序，只和排在前面的比余弦<br/>• 时间几乎都在嵌入推理"]
        C3 -->|"只抓逐字相同"| C4
        C4 -->|"只抓字面相近"| C5
    end
    C6["<b>去重作业怎样跑（第六章）</b><br/>• 一组常驻的 GPU Actor 直接互传<br/>• 一段做完再起下一段，中间落盘"]
    C7["<b>另外两种实现（第七章）</b><br/>• datatrove：落盘排序、多路归并，聚类只开一个任务<br/>• Data-Juicer：并查集分到多个 Ray Actor"]
    C2 -->|"从最简单的交换讲起"| C3
    C5 -->|"三种去重都要跨卡交换"| C6
    C6 -->|"同一件事的另外两种做法"| C7
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef dedup fill:#e3f2fd,stroke:#1565c0;
    classDef run fill:#fff3e0,stroke:#ef6c00;
    class C2,C7 base;
    class C3,C4,C5 dedup;
    class C6 run;
```

**说明**：

- **每一步的数据量**：精确去重只交换 22 GB，模糊去重的分桶要交换 477 GB，语义去重要先给 2.76 亿篇算出向量，嵌入阶段按 float32 写出约 848 GB（[第二章](#二每一步的数据量)）。
- **精确去重**：哈希在各卡上各算各的，按哈希值 shuffle 之后，同一哈希的文档落在同一张卡上，组内只留一篇（[第三章](#三精确去重一次按哈希-shuffle)）。
- **模糊去重**：签名在各卡上各算各的；分桶是一次多卡 shuffle，每轮 5 个 band；同桶的文档连成边，cuGraph 用多源扩展求弱连通分量，每轮只跨卡发送前沿顶点的标签，每个分量留一篇（[第四章](#四模糊去重五个阶段的数据流)）。
- **语义去重**：先用嵌入模型给每篇文档算向量，多卡 k-means 分簇；簇内按到中心的距离排序，每篇只和排在前面的比余弦，近似重复的删掉（[第五章](#五语义去重嵌入分簇与簇内比较)）。
- **去重作业怎样跑**：shuffle 和连通分量要在一组固定的 GPU 进程之间直接通信，只能在常驻 Actor 上一段一段地跑（[第六章](#六去重作业怎样跑)）。
- **另外两种实现**：FineWeb 用 datatrove 在 CPU 上做的同一件事，分桶靠落盘排序，聚类只有一个进程；Data-Juicer 把并查集按哈希分给多个 Ray Actor，反复交换父节点直到不变（[第七章](#七对照datatrove-与-data-juicer)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 | CC-MAIN-2024-10 走到哪一步 |
|---|---|---|---|
| 二 | 每一步的数据量 | 三种去重各比什么<br/>4.97 亿篇的各个中间结果<br/>公开的 16 倍，以及一篇论文的分阶段时间 | 4.97 亿篇、约 1.12 TB Parquet 进入去重 |
| 三 | 精确去重 | 每张卡算 md5<br/>按哈希分区：一行去哪张卡<br/>组内留一篇、删除清单怎样用 | 逐字相同的转载被标出来 |
| 四 | 模糊去重 | 三条流水线与中间落盘<br/>每个阶段的步骤、数据结构、本例多大<br/>签名、(id, bucket) 行、shuffle、显存与溢写<br/>边与多卡弱连通分量、删除清单<br/>参数：S 曲线与 FineWeb 的对照 | 2.21 亿篇被删，留下 2.76 亿篇 |
| 五 | 语义去重 | 6 篇文档的例子<br/>嵌入推理<br/>多卡 k-means<br/>簇内两两余弦、阈值与留哪一篇 | 2.76 亿篇里字面不同、内容相同的页面 |
| 六 | 去重作业怎样跑 | 一段一段执行的 Actor 池<br/>shuffle Actor 与 cuGraph Actor 的通信<br/>和流式执行的区别 | 去重作业在 3 台 8 卡节点上提交 |
| 七 | 另外两种实现 | datatrove 的四个阶段<br/>落盘排序代替 shuffle<br/>单进程的并查集<br/>Data-Juicer：分到多个 Ray Actor 的并查集 | FineWeb 实际怎样去重这个快照 |
| 八 | 动手（建议） | 在一张卡上跑通模糊去重 | |
| 九、十 | 小结与自测 | 要点、落地顺序、自测题 | |

Table: 本文的章节安排

## 二、每一步的数据量

### 1. 三种去重各比什么

三种去重比的东西不同，抓到的重复也不同：

| 去重 | 两篇算重复的条件 | 抓得到 | 抓不到 |
|---|---|---|---|
| 精确 | 全文（可选先归一化）的 md5 相同 | 镜像站、逐字转载 | 改了一个字的转载 |
| 模糊（MinHash + LSH） | 字符 n-gram 集合的 Jaccard 相似度高，具体是签名在某个 band 上完全相同 | 换了模板、改了几个词的转载 | 同一件事的不同写法 |
| 语义 | 嵌入向量的余弦相似度 ≥ 1 − `eps` | 同一新闻的不同报道 | — |

Table: 三种去重的判定条件

Jaccard 相似度是两个集合交集与并集的大小之比；MinHash 签名是从 n-gram 集合里算出的一串最小哈希值，两篇文档签名在某一位上相等的概率等于它们的 Jaccard 相似度；LSH 把签名切成若干段（band），任何一段完全相同就算候选。三者的推导见[《去重——MinHash 与 LSH 的概率》](/deduplication-minhash-and-lsh-probabilities.html)。

三种去重的共同点是：判断一篇文档重不重复，要和其他所有文档比。GPU 版的做法都一样：先在每张卡上把文档变成一个**键**（md5、band 的值、簇号），再把键相同的行**交换到同一张卡**上，最后在每张卡上各自分组。交换这一步叫 **shuffle**：每张卡按键的哈希把手里的行分成 P 份，第 k 份发给负责第 k 份的卡。

### 2. 4.97 亿篇的各个中间结果

去重的输入是作业一留下的约 4.97 亿篇（推算方法见[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)第二章）。4.97 亿对应规则全部在去重之前的顺序；按 FineWeb 论文的顺序是约 6.6 亿篇，下表里除最后一行外都要乘 1.33。按 NeMo Curator v1.4.0 的默认参数，每一步的数据量如下（`00_ledger.py` 计算）：

| 步骤 | 每篇多少字节 | 合计 | 要不要跨卡交换 |
|---|---|---|---|
| 读入文本（Parquet） | 约 2262 B（按 FineWeb 每篇的 Parquet 大小推算） | 约 1.12 TB | 不要，每张卡读自己的文件 |
| 精确去重的 (id, md5) | 44 B | 22 GB | 要，全部交换一次 |
| MinHash 签名 | 260 个 × 4 B = 1040 B | 517 GB，落盘 | 不要 |
| LSH 的 (id, bucket) 行 | 每个 band 约 48 B，20 个 band 约 960 B | 477 GB，分 4 轮，每轮 119 GB | 要，全部交换一次 |
| 候选边 (id, id) | 每条 16 B | 3.5 GB 到约 71 GB（假设，见第四章） | 连通分量在多卡上算，要交换 |
| 语义去重的向量（2.76 亿篇，768 维） | 嵌入阶段写出 float32 3072 B；k-means 阶段写出 fp16 1536 B | 848 GB；424 GB | k-means 每轮汇总各卡的簇中心；按簇写成分区目录，经磁盘交接 |

Table: 4.97 亿篇文档去重时每一步的数据量

按 6.6 亿篇算，签名约 689 GB，LSH 约 636 GB、每轮约 159 GB，精确去重约 29 GB。结构不变，后面仍按 4.97 亿篇讲。

可以这么理解这张表：

- **文本只读，不交换。**1.12 TB 的文本在每张卡上本地变成哈希或签名，之后就不再用到；要交换的是比文本小得多的键。
- **模糊去重交换得最多。**一篇文档的 20 个 band 各展开成一行，交换量是签名本身的大小，接近 0.5 TB；这是它要分 4 轮做的原因（第四章第 4 节）。
- **语义去重的大头不在交换。**它要先让一个 3 亿参数的模型读完全部文本（第五章）。

### 3. 公开的 16 倍能回答什么

NeMo Curator v1.4.0 的 README 给了三组数字：

| 项目 | 数据 | 硬件 | 对照 | 结果 |
|---|---|---|---|---|
| 模糊去重加速 | RedPajama v2 子集 | 3 台 H100 80 GB 节点 | 「CPU-based alternative」 | 10.7 h → 0.65 h（约 16 倍） |
| 总拥有成本 | 同上 | 同上 | 同上 | \$315 → \$190（约低 40%） |
| GPU 扩展 | 同上 | 1、2、4 台 H100 节点 | 单节点 | 2.05 h → 1.01 h → 0.50 h |

Table: NeMo Curator v1.4.0 README 公布的模糊去重数字

NVIDIA 的扩展性文档补充了数据规模（8 TB 的 RedPajama v2，约 1.78 万亿 token），并说「大多数阶段的跨节点通信很少」。两份材料都**没有**给出：

1. 每个阶段（签名、LSH、连通分量）各用了多少时间；
2. CPU 对照用的是什么实现、多少核；
3. 成本按什么单价算。

所以这个 16 倍快在哪一步，NVIDIA 自己的材料答不出来。从扩展性那一行能读出一点：节点数翻倍、时间减半，说明在 1 到 4 台节点之间，跨节点交换没有成为瓶颈。

分阶段的时间，另一篇论文量过。[SEDD](https://arxiv.org/abs/2501.01046v4) 提出了一种新的 GPU 去重方法，拿 NeMo Curator 当 GPU 对照、SlimPajama 的 CPU 实现当 CPU 对照，在 100 GB 的 RealNews 上分两段计时：

| 阶段 | CPU（SlimPajama，64 个逻辑核） | GPU（NeMo Curator，4 张 V100） | 加速 |
|---|---:|---:|---:|
| 生成签名、映射到桶 | 18,361.1 s | 409.5 s | 约 45 倍 |
| 两两比较、合并 | 3,001.3 s | 639.2 s | 约 4.7 倍 |
| 合计 | 21,361.4 s | 1,048.8 s | 约 20 倍 |

Table: SEDD 论文表 1 中 RealNews（100 GB）的分阶段时间

**说明**：

- **省下的时间近九成在签名这一段。**签名要对每篇文档的每个窗口算几百个哈希，正适合 GPU；CPU 版 86% 的时间花在这里。
- **签名变快以后，比较成了 GPU 版的大头**，占 61%。
- **倍数不能直接套到上面的 16 倍。**数据、硬件和 CPU 实现都不同；论文没有写 Curator 的版本号，测的是带 Jaccard 复核的流程，而 v1.4.0 建边之后不复核（第四章第 5 节），比较这一段会更短。

每一步要处理、要交换多少数据，仍以上一节的表为准，本篇后面各章都按它讲。

## 三、精确去重：一次按哈希 shuffle

精确去重是最简单的「算键 → 交换 → 分组」，第四章的模糊去重是同一个模式做了三遍。

### 1. 每张卡算 md5

每张卡读自己的一组 Parquet 文件，给每篇文档的全文算 md5，只留下文档 id 和哈希两列，交给 shuffle Actor（`stages/deduplication/exact/identification.py`）：

```python
# NeMo Curator v1.4.0  stages/deduplication/exact/identification.py
def _hash_and_insert(self, df):
    hashed_df = df[[self.id_field]]
    text_for_hash = df[self.text_field]
    if self.normalize_text:
        text_for_hash = normalize_text(text_for_hash)
    hashed_df[EXACT_DUPLICATE_GROUP_FIELD] = text_for_hash.hash_values(method="md5")
    self.output_columns = list(hashed_df.columns)
    self._actor_obj.insert_chunk(hashed_df, self.output_columns)
```

**说明**：

- `hash_values(method="md5")` 是 cuDF 的字符串列操作，一次对整列算，结果是 32 个字符的十六进制字符串。
- 文档 id 是 int64，由一个全局的 `IdGenerator` Actor 按文件分配连续的区间：每个文件登记一次，拿到一段 `[start, start + 行数)`。后面删重复时靠它按区间过滤（第 3 节）。
- 归一化（转小写、去标点）默认关闭；打开后「Hello, World」和「hello world」也算重复。

一行是 8 B 的 id 加约 36 B 的字符串（32 个字符加 4 B 偏移），4.97 亿篇共约 22 GB。

### 2. 按哈希分区：一行去哪张卡

`insert_chunk` 把这张两列的表按哈希列再算一次分区号，`分区号 = hash(md5 字符串) mod P`，P 是输出分区数（默认是 `max(1, 输入任务数 // 3)`）。每个分区归一张卡管，行按分区号发过去。发完之后，同一个 md5 的所有行一定在同一个分区里，因为它们的分区号相同。

用 24 张卡、把 P 设成 24 时算一下：每张卡手里约 0.9 GB，只有 1/24 留在本卡，其余都要发走。精确去重总共只有 22 GB，这一步很快；第四章的分桶要交换的是它的 20 多倍。

### 3. 组内留一篇，删除清单怎样用

shuffle 完成后，每个分区在自己的卡上找重复：

```python
# 同一个哈希的行在同一个分区里；保留第一行，其余的 id 写进删除清单
removal_ids = df[df[EXACT_DUPLICATE_GROUP_FIELD].duplicated(keep="first")][self.id_field]
```

精确去重和模糊去重都**不直接删文档**，只写出一张「要删的 id」表（`FuzzyDeduplicationWorkflow` 设 `perform_removal=True` 会直接抛 `NotImplementedError`）。真正删除是另一个作业：`TextDuplicatesRemovalStage` 重新读一遍文本，每个 block 先取自己 id 的最小值和最大值，只读删除清单里落在这个区间的 id，再用 `isin` 过滤掉。id 按文件连续分配，一个 block 只需要读删除清单的一小段。

## 四、模糊去重：五个阶段的数据流

### 1. 三条流水线与中间落盘

`FuzzyDeduplicationWorkflow` 不是一条流水线，而是三条，中间结果都写到 `cache_path`：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：NeMo Curator 模糊去重的三条流水线与中间结果（数据量按 4.97 亿篇、默认参数推算）
flowchart TB
    IN["<b>输入</b><br/>• 作业一写出的 Parquet，约 1.12 TB<br/>• 按 1 GiB 一组切成读入任务"]
    P1["<b>流水线一：MinHash</b><br/>• FilePartitioningStage：切分文件<br/>• MinHashStage：每篇 260 个 32 位哈希"]
    S1[("cache_path/minhash<br/>517 GB")]
    P2["<b>流水线二：LSH</b><br/>• LSHStage：20 个 band 分 4 轮<br/>• 每轮展开 (id, bucket) 行、跨卡 shuffle、按桶分组"]
    S2[("cache_path/lsh<br/>只剩多于一篇的桶")]
    P3["<b>流水线三：连通分量</b><br/>• BucketsToEdgesStage：同桶连边<br/>• ConnectedComponentsStage：弱连通分量<br/>• IdentifyDuplicatesStage：按分量 shuffle，写删除清单"]
    OUT[("output_path<br/>要删的 id，约 2.21 亿个")]
    IN --> P1 --> S1 --> P2 --> S2 --> P3 --> OUT
    classDef job fill:#e3f2fd,stroke:#1565c0;
    classDef disk fill:#fff3e0,stroke:#ef6c00;
    class P1,P2,P3 job;
    class S1,S2,OUT disk;
```

**说明**：

- **三条流水线依次跑**，前一条全部结束后才起下一条；中间结果落盘，坏了可以从上一份中间结果接着跑。
- **流水线一只用本地数据**，每张卡读自己的文件、算自己的签名，不交换。
- **流水线二和三要交换**：LSH 的 shuffle、连通分量的图计算、删除清单之前按分量再 shuffle 一次。

下面一节一个阶段，每节按「步骤 → 数据结构 → 本例多大」讲。先看下图里 6 篇文档的例子怎样走完全程，各节再看这一步在 4.97 亿篇上的规模。

![6 篇文档的模糊去重：签名、分桶、边与连通分量](/img/in-post/gpu-deduplication-exact-fuzzy-and-semantic-minhash-to-components.svg)

图里的签名是用 datatrove v0.11.0 的签名代码真实算出来的，为了画得下，配置缩小成 2 个词的 n-gram、4 个 band × 2 个 32 位哈希；Curator 的默认配置是 24 个字符的 n-gram、20 个 band × 13 个哈希，结构相同。

### 2. 签名：每篇 260 个 32 位哈希

**步骤**：`MinHashStage` 调用 cuDF 的字符串操作 `str.minhash`，一次处理一整列文档：

```python
# NeMo Curator v1.4.0  stages/deduplication/fuzzy/minhash.py（GPUMinHash.minhash32）
seeds_a = cudf.Series(self.seeds[:, 0], dtype="uint32")
seeds_b = cudf.Series(self.seeds[:, 1], dtype="uint32")
return ser.str.minhash(a=seeds_a, b=seeds_b, seed=self.seeds[0][0], width=self.char_ngram)
```

- `width=24`：把文档切成长度 24 的字符窗口（字符 n-gram），每个窗口用 MurmurHash3 算一个 32 位哈希。
- `seeds_a`、`seeds_b` 各 260 个数，每一对 $$(a_i, b_i)$$ 对窗口的哈希值做一次线性变换，相当于第 i 个哈希函数；每个函数在全部窗口上取最小值，得到签名的第 i 位。

**数据结构**：输出表两列，`_curator_dedup_id`（int64 的文档 id）和 `_minhash_signature`（`list<uint32>`，每行 260 个数）。「6 篇文档的模糊去重」图的第 ① 步就是这张表，只是每篇缩成 8 个数。

**本例多大**：每篇 1040 B，4.97 亿篇 517 GB，写到 `cache_path/minhash`。这一步只和文本长度成正比，各卡之间没有交换。

> [!NOTE] n-gram 太短会怎样
>
> `char_ngrams` 小于 20 时 Curator 会打警告：窗口太短，常见的短语在大量文档里都出现，约 5% 的候选对是误报。

### 3. (id, bucket) 行：一篇文档变成 20 行

**步骤**：LSH 的输入是签名，输出是「同一个桶里有哪些文档」。Curator 把它写成表的变换：每轮取 5 个 band，每个 band 的 13 个哈希压成一个桶号，再把「一行 5 个桶号」摊成 5 行：

```python
# NeMo Curator v1.4.0  stages/deduplication/fuzzy/lsh/lsh.py（minhash_to_bands）
id_df = minhash_df[[self.id_field]]
for i, h in enumerate(band_ranges):            # 这一轮的 5 个 band
    indices = cudf.Series([h]).repeat(len(id_df))
    id_df[f"_bucket_{i}"] = f"b{i}_" + minhash_df[self.minhash_field] \
        .list.take(indices).hash_values(method="md5")
melted_df = id_df.melt(id_vars=[self.id_field], value_name="_bucket_id",
                       value_vars=[f"_bucket_{i}" for i in range(len(band_ranges))])
```

- `list.take(indices)` 从每行的 260 个哈希里取出这个 band 的 13 个；`hash_values(method="md5")` 把这 13 个数压成一个 32 字符的字符串；前面加上 `b{i}_`，让不同 band 的同一组值落进不同的桶。
- `melt` 把「一行 5 个 bucket 列」变成「5 行，每行一个 bucket」。

**数据结构**：两列，`_curator_dedup_id` 和 `_bucket_id`（字符串：`b{i}_` 加 32 个十六进制字符）。「6 篇文档的模糊去重」图的第 ② 步就是 24 行这样的表（6 篇 × 4 个 band）。

**本例多大**：一行约 48 B（8 B 的 id、约 36 B 的字符串、4 B 的字符串偏移）。4.97 亿篇 × 20 个 band 是 99 亿行、477 GB，比签名本身还小一点，但它要全部交换。

> [!NOTE] band 前缀为什么每轮重新数
>
> `i` 从这一轮的第一个 band 重新数起，前缀只区分同一轮里的 band；不同轮各自 shuffle、各写各的输出，不会混在一起。

### 4. shuffle：按 bucket 把行送到同一张卡

#### 4.1 一行去哪张卡、每张卡发多少

**步骤**：和精确去重一样，每张卡按 `hash(bucket) mod P` 给行分区、发给负责的卡。交换由 RapidsMPF 完成，卡与卡之间用 UCX（一个通信库，同一台节点内走 NVLink，跨节点走 InfiniBand 或以太网）直接传 GPU 内存，不经过 CPU。行都到齐以后，每个分区在自己的卡上按 bucket 分组：

```python
# NeMo Curator v1.4.0  stages/deduplication/fuzzy/lsh/lsh.py（group_by_bucket）
df = df[df[CURATOR_LSH_BUCKET_FIELD].duplicated(keep=False)]   # 只留至少两篇文档的桶
return df.groupby(CURATOR_LSH_BUCKET_FIELD)[self.id_field].agg(list) \
         .list.sort_values().reset_index()                     # 每个桶 → 排好序的 id 列表
```

只有一篇文档的桶不可能产生重复，先扔掉；每个桶的 id 列表排好序，下一步建边时同一组文档在不同 band 里连出的边完全相同。

**数据结构**：分组之后每个桶一行，`_bucket_id` 和排好序的 id 列表（`list<int64>`），写到 `cache_path/lsh`。6 篇文档的例子里，24 行只剩 8 行、4 个桶，就是图中第 ② 步右边的四组。

**本例多大**：

![LSH 一轮 shuffle 中一张 GPU 的数据去向与显存](/img/in-post/gpu-deduplication-exact-fuzzy-and-semantic-shuffle-runtime.svg)

图里的数字按 4.97 亿篇、3 台 8 卡节点推算（`00_ledger.py`）。一轮 5 个 band 是 24.8 亿行、119 GB；每张卡读入约 4.97 GB，只有 1/24 留在本卡，7/24 经 NVLink 发到同一台节点的其他卡，16/24 经网络发到另外两台节点。24 张卡合计，一轮有 79 GB 跨节点。分组之后，真实数据里绝大多数桶都只有一篇文档，写出的桶表比 477 GB 小得多。

#### 4.2 显存放不下时

要交换的行先进显存，三个参数管它：

| 参数 | 默认 | 作用 |
|---|---|---|
| `lsh_rmm_pool_size` | `"auto"`：空闲显存的 90% | 启动时一次向 CUDA 申请一大块显存做内存池（RMM），之后的分配都从池里切，不再调 `cudaMalloc` |
| `lsh_spill_memory_limit` | `"auto"`：池的 80% | shuffle 缓冲超过它，就把已经收到的分区搬到主机内存，取出时再搬回来 |
| `bands_per_iteration` | 5 | 一轮处理几个 band；20 个 band 分 4 轮，每轮的峰值数据量是全部的 1/4 |

Table: LSH 阶段的显存参数

本例每轮每卡约 5 GB，离 57.6 GB 的溢写上限很远。同样的数据放到一台 8 卡节点上，每轮每卡约 15 GB，仍放得下；要到几十亿篇文档、几张卡的规模，才需要调小 `bands_per_iteration` 或依赖溢写。

> [!NOTE] 输出分区数怎样定
>
> `lsh_num_output_partitions` 默认由执行器决定：取输入任务数向下取到 2 的幂。签名 517 GB 按 2 GiB 一组读入约 240 个任务，向下取到 128 个分区。

### 5. 边与弱连通分量

#### 5.1 建边与求分量

**步骤**：先建边，再求分量。`BucketsToEdgesStage` 把每个桶的 id 列表变成边：

```python
# NeMo Curator v1.4.0  stages/deduplication/fuzzy/buckets_to_edges.py
from itertools import pairwise
for bucket_docs in df[self.document_id_field]:
    edges.extend(pairwise(bucket_docs))       # [a, b, c] → (a, b), (b, c)
```

`pairwise` 只连相邻的两个，k 篇文档的桶产生 k − 1 条边，而不是 k(k − 1)/2 条：连通分量只关心连没连上，一条链就够了。一个被转载 1000 次的页面是 999 条边，不是约 50 万条。

`ConnectedComponentsStage` 读入所有边，先去掉重复的边，再求**弱连通分量**（把边当成无向的，互相能走到的点算一个分量）：

```python
# NeMo Curator v1.4.0  stages/deduplication/fuzzy/connected_components.py
# ConnectedComponentsStage.process_batch
df = cudf.concat(dfs)
df = df.drop_duplicates(subset=edgelist_columns, ignore_index=True)
vertices, labels = self.weakly_connected_components(
    df, self.source_field, self.destination_field)
```

**数据结构**：边表两列 `(_curator_dedup_id_x, _curator_dedup_id_y)`，每条 16 B；连通分量的输出也是两列，文档 id 和它所在分量的编号 `_duplicate_group_id`。

#### 5.2 多卡上怎样求弱连通分量

`weakly_connected_components` 调用 pylibcugraph 的多卡版本（`MGGraph`；Curator 1.4.0 依赖的 RAPIDS 是 26.08）。每张卡持有一部分顶点和它们的边，边按 2D 划分（把邻接矩阵切成行块和列块，卡排成一个网格，每张卡只和同一行、同一列的卡通信），减少每次交换要联系的卡数。cuGraph 26.08 的算法（`components/weakly_connected_components_impl.cuh`）不是逐条边做并查集，而是多源扩展：

1. 选一批根，每个根把自己的编号当标签；
2. 每一轮，前沿顶点把标签推给还没访问的邻居（原子比较并交换写入），邻居在别的卡上就跨卡发送；
3. 推到一个已经有别的标签的顶点，说明两个根在同一个分量里，记一条冲突边（大标签，小标签）；
4. 前沿空了，用冲突边建一张第二层图，它的顶点只有根，递归求它的分量，再把结果映射回原来的顶点。

![多卡弱连通分量：多源扩展、冲突边与递归合并](/img/in-post/gpu-deduplication-exact-fuzzy-and-semantic-wcc-multi-gpu.svg)

**说明**：

- **每一轮跨卡发送的只是前沿顶点的标签**，数据量和这一轮的前沿大小成正比，不是整张图。图中第 1 轮 v3 的标签 3 推给另一张卡上的 v4，第 2、3 轮 v2 与 v5 之间也要跨卡。
- **根怎样选**：每轮新加的根，度数之和凑够一个阈值就停；第一层如果有度数很高的顶点，先从它做一次 BFS，把它所在的大分量一次处理掉，图就小了很多（源码注释说是为了降低峰值显存）。图中为了能手算，直接取 3 个根。
- **结果和顺序无关**：不管选哪几个根、冲突边记在哪一轮，最后每个分量都是一个编号。

#### 5.3 边有多少

**本例多大**：边有多少，取决于重复文档的分布，没有公开数据，只能给范围（假设）：

- **下限**：删掉 R 篇文档至少要 R 条边才能把它们连到各自留下的那篇上。R = 4.97 亿 − 2.76 亿 ≈ 2.21 亿，下限 2.21 亿条、3.5 GB。
- **上限**：一个分量有 m 篇文档时，每个 band 在它里面最多连出 m − 1 条边，20 个 band 最多 20(m − 1) 条；全部分量加起来最多 20R 条、约 71 GB。同一组文档在几个 band 里分成一样的桶时，因为 id 列表已排序，连出的边相同，`drop_duplicates` 会去掉，实际远小于上限。

即使取上限，71 GB 分到 24 张卡上每张约 3 GB，图放得下。

#### 5.4 相似度 0.25 的两篇为什么也被删一篇

6 篇文档的例子里，d0 和 d2 的 2 词 n-gram Jaccard 只有 0.25，没有一个 band 相同，但它们分别和 d1 同桶，被连进了同一个分量，最后三篇只留一篇。这是连通分量的**传递性**：A 像 B、B 像 C，A 和 C 就算重复。Curator v1.4.0 的模糊去重在建边之后**不再精确计算 Jaccard 复核**，同桶即连边；datatrove 也一样。链越长，首尾越不像。

### 6. 删除清单

**步骤**：`IdentifyDuplicatesStage` 按分量号再做一次 shuffle，让同一分量的文档落在同一张卡上，然后每个分量留第一行、其余写进删除清单（`duplicated(keep="first")`）。哪一篇算「第一行」取决于 shuffle 之后的行序，相当于随机留一篇，不按质量或长度挑。只有出现在边里的文档会进入这一步，6 篇文档的例子里 d5 没有边，直接保留。

**数据结构**：一列 `_curator_dedup_id`，就是要删的 id，写到 `output_path`。按区间读它、过滤原文的删除作业见第三章第 3 节。

**本例多大**：约 2.21 亿个 id，每个 8 B，约 1.8 GB（推算）。

### 7. 参数：S 曲线与 FineWeb 的对照

Curator 默认的 20 个 band × 13 个哈希和 FineWeb 用的 14 个 band × 8 个哈希，S 曲线 $$P = 1 - (1 - s^r)^b$$ 差得不少（r 是每个 band 的哈希数，b 是 band 数，s 是 Jaccard 相似度）：

| Jaccard s | 0.50 | 0.60 | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 |
|---|---|---|---|---|---|---|---|
| datatrove（FineWeb，r = 8，b = 14） | 5.3% | 21.1% | 56.5% | 77.2% | 92.4% | 98.8% | 100.0% |
| Curator 默认（r = 13，b = 20） | 0.2% | 2.6% | 17.7% | 38.2% | 67.7% | 92.4% | 99.7% |

Table: 两种配置下一对文档成为候选的概率

近似阈值 $$(1/b)^{1/r}$$ 分别是 0.719 和 0.794，Curator 的默认配置更保守。两者的 n-gram 也不一样（FineWeb 是 5 个词，Curator 是 24 个字符），同样的两篇文档在两种 n-gram 下的 Jaccard 不同，所以表里同一列不代表同一对文档。要复现 FineWeb 的去重率，不能只换 band 数，n-gram 也要一起换。

## 五、语义去重：嵌入、分簇与簇内比较

模糊去重抓不到字面不同、内容相同的页面，语义去重用嵌入向量来抓。它通常在模糊去重之后做，本例的输入是 2.76 亿篇。

先看 6 篇文档怎样走完全程，再看每一步在 2.76 亿篇上的规模：

![语义去重的 6 篇文档：分簇、簇内排序、两两余弦与删除](/img/in-post/gpu-deduplication-exact-fuzzy-and-semantic-semantic-toy.svg)

图里的向量是示意值，只画 3 维（真实是 768 维），数值由这 6 个向量直接算出；排序规则和阈值与 Curator v1.4.0 的默认值相同：`which_to_keep="hard"`，`eps = 0.01`。降准的两条报道余弦 0.9983，删掉排在后面的 s1；同是央行、内容不同的 s2 只有 0.934，留下。

### 1. 嵌入推理

`TextSemanticDeduplicationWorkflow` 默认用 `google/embeddinggemma-300m`（约 3 亿参数，输出 768 维向量）给每篇文档算一个向量。这一步和[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)第五章的打分是同一类活：逐篇独立，可以挂进流式流水线。Curator v1.4.0 的这条工作流用 `VLLMEmbeddingModelStage`，由 vLLM 组 batch；超过模型最大长度（`max_model_len`）的文档会被截断。

嵌入阶段默认按 float32 写出（`embedding_output_dtype="float32"`，注释说 cuDF 读不了嵌套的 Float16 Parquet），每篇 3072 B，2.76 亿篇约 848 GB；后面 k-means 阶段按簇写出时才转成 fp16（`kmeans_embedding_output_dtype="float16"`），每篇 1536 B、约 424 GB。算力按 $$2 \times \text{参数量} \times \text{token 数}$$ 估：$$2 \times 3.08 \times 10^8 \times 2.13 \times 10^{11} \approx 1.3 \times 10^{20}$$ FLOP。H100 的 fp16 稠密峰值约 989 TFLOPS，按 30% 的利用率（假设）约 123 H100 小时；超长文档会截断，实际算的 token 更少，这个数是上限。这是语义去重的主要成本，比后面两步大两个量级以上。

### 2. 多卡 k-means

k-means 把向量分成 K 个簇，后面只在簇内比较。cuML 的多卡版本（`KMeansMG`）每张卡持有一部分向量，每轮迭代各卡算出自己的向量离哪个中心最近、各簇的向量和与个数，再在卡之间求和，得到新的中心。每轮交换的只是 K × 768 个数，不是向量本身。

`n_clusters` 在 Text 工作流里默认 100，但底层的 `SemanticDeduplicationWorkflow` 发现它小于 1000 时会打警告：簇太大，后面簇内比较时一个簇要整个放进一张卡。按等大的簇算：

| K | 每簇篇数 | 每簇向量大小 | 簇内两两的计算量（合计） |
|---|---|---|---|
| 100 | 276 万 | 4.2 GB | $$5.9 \times 10^{17}$$ FLOP |
| 1000 | 27.6 万 | 0.4 GB | $$5.9 \times 10^{16}$$ FLOP |

Table: 簇数对簇内比较的影响（按等大簇算，2.76 亿篇、768 维 fp16）

真实的簇大小很不均匀，最大的簇可能是平均的几十倍；所以按 1000 起步。

### 3. 簇内两两余弦

k-means 阶段把每篇文档的向量连同簇号写出，按簇号分目录（`partition_cols=["centroid"]`）；簇内比较每个簇一个任务，读自己那个目录。这里经磁盘交接，不做 GPU 之间的 shuffle。向量在 k-means 时已经归一化成单位长度，两两余弦相似度就是 $$S = XX^\top$$。Curator 不存整个 S，而是分批算、只留每行的最大值：

```python
# NeMo Curator v1.4.0  stages/deduplication/semantic/pairwise.py
# pairwise_cosine_similarity_batched
for start_idx in range(0, num_rows, batch_size):     # batch_size 默认 1024
    end_idx = min(start_idx + batch_size, num_rows)
    batch_width = end_idx - start_idx
    candidate_reps = cluster_reps[:end_idx]           # 到这一批为止的所有行
    pairwise_sim_matrix = pairwise_sim_workspace[:end_idx, :batch_width]
    torch.mm(candidate_reps, cluster_reps[start_idx:end_idx].T,
             out=pairwise_sim_matrix)
    # 屏蔽自己和排在自己后面的行
    pairwise_sim_matrix[start_idx:end_idx].masked_fill_(
        invalid_batch_triangle[:batch_width, :batch_width], -torch.inf)
    max_values, batch_max_indices = torch.max(pairwise_sim_matrix, dim=0)
```

**说明**：

- 簇内的文档先按留存策略排好序（`which_to_keep`：`"hard"` 离簇中心远的排前面、优先留下，`"easy"` 近的排前面，`"random"` 随机）。图中簇 0 按距离从大到小是 s2、s0、s1。
- 每一行只和排在它前面的行比，取最大的相似度。最大值 ≥ 1 − `eps` 就说明前面已经有一篇和它几乎一样的，它被删；`eps` 默认 0.01，即余弦 ≥ 0.99。排第一的那一行前面没有文档，最大值记 0，一定留下。
- 一批 1024 行，乘的矩阵是 (前面所有行 × 768) × (768 × 1024)，显存只需要放下一个簇的向量和一个 (簇大小 × 1024) 的结果。

计算量按 K = 1000 算是 $$5.9 \times 10^{16}$$ FLOP，在 H100 峰值下约 1 分钟，比嵌入推理小三个量级。所以语义去重多出来的 GPU 时间，几乎都花在第一步给全部文本算向量上。

## 六、去重作业怎样跑

### 1. 一段一段执行的 Actor 池

[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)里的 Ray Data 让各段同时跑，block 在段与段之间流动。去重的三条流水线都不能这样跑：LSH 的分组要等**所有**行都 shuffle 到位，连通分量要等**所有**边都到齐。`FuzzyDeduplicationWorkflow.run()` 只接受 `RayActorPoolExecutor`，传别的执行器会报错。

`RayActorPoolExecutor` 一段一段地执行：

1. 按这一段的资源需求（每个 Actor 几个 CPU、几张 GPU）和任务数，算出要起多少个 Actor；
2. 起一组 Actor，把这一段的全部任务分给它们；
3. 全部做完，销毁这组 Actor，再起下一段的。

普通的段（签名、建边）用普通的 Actor 池，Actor 之间不通信。有两类段要特殊处理：

| 段 | 标记 | 执行器额外做什么 |
|---|---|---|
| `LSHStage`、精确去重、`IdentifyDuplicatesStage` | `IS_SHUFFLE_STAGE`（LSH 另有 `IS_LSH_STAGE`） | 起一组 shuffle Actor，0 号 Actor 生成 UCXX 的根地址，其余 Actor 连上它，组成一个通信组；LSH 每轮 5 个 band 都重建一组 |
| `ConnectedComponentsStage`、语义去重的 k-means | `IS_RAFT_ACTOR` | 起一组 Actor，建 RAFT 通信句柄（cuGraph、cuML 的多卡算法通过它通信）；连通分量还要按 2D 划分初始化行、列子通信组 |

Table: 要在 Actor 之间通信的段

这两类段的 Actor 数在开始时就定了（rank 0 到 N − 1），每个 Actor 负责固定的分区，中途不能增减。这和 Ray Data 的 Actor 池能按负载扩缩是相反的取舍：shuffle 需要「第 k 个分区一定在第 k 个 Actor 上」，扩缩会打乱这个对应关系。

### 2. 坏了以后

三条流水线之间都落盘，坏在哪一条就从那一条的输入重跑：签名 517 GB 已经写好，LSH 坏了不用重算签名。一条流水线内部，shuffle 组里任何一个 Actor 挂掉，整组都要重来，因为别的 Actor 手里的分区缺了它发来的那一份。这一点和多卡训练的集合通信一样：一组进程是一起成功、一起失败的。

## 七、对照：datatrove 与 Data-Juicer

### 1. datatrove：落盘排序，聚类只开一个任务

FineWeb 用 datatrove 在 CPU 上给每个快照做 MinHash 去重，代码在 `examples/fineweb.py`。四个阶段和 Curator 一一对应，但交换的方式不同：

| 阶段 | datatrove（CPU） | NeMo Curator（GPU） |
|---|---|---|
| 签名 | 1000 个任务，每篇 14 个 band × 8 个 64 位哈希，每个 band 写一个文件，任务内按签名排好序 | 每张卡算 260 个 32 位哈希，写一个签名文件 |
| 分桶 | 14 × 50 = 700 个任务，每个 band 的 50 个任务按哈希范围切开；多路归并所有任务的有序文件，相邻两条签名相同就输出一对 | 展开成 (id, bucket) 行，跨卡 shuffle，按桶分组 |
| 聚类 | **1 个任务**（8 核、每核 25 GB 内存），读入全部候选对，在内存里做并查集 | 多卡 cuGraph 弱连通分量 |
| 删除 | 1000 个任务，读文档时跳过删除清单里的 id | 删除清单 + 单独的删除作业 |

Table: datatrove 与 NeMo Curator 的模糊去重对照

**说明**：

- **datatrove 用排序代替 shuffle。**签名阶段每个任务把自己的签名按值排好序写到磁盘；分桶阶段每个 band 把所有任务的文件多路归并，相同的签名自然相邻。数据经过的是对象存储和磁盘，不是网络直连。
- **聚类是 datatrove 唯一不能靠加任务变快的一步。**`fineweb.py` 给它只开 1 个任务、限时 30 小时（注释写「通常没这么慢」），要 200 GB 内存放下一个快照的全部候选对。限时是上限，不是实测时间；FineWeb 没有公布各阶段的实际耗时。
- **GPU 版把聚类拆到多卡上。**cuGraph 的弱连通分量每张卡持有图的一块，边数增加时可以加卡，不受一台机器内存的限制。

datatrove 每篇的签名是 14 × (8 × 8 B + 4 B) = 952 B，4.97 亿篇约 473 GB，和 Curator 的 517 GB 差不多。两者处理的数据量是同一个量级，差别在数据怎样交换、聚类能不能并行。

### 2. Data-Juicer：把并查集拆到多个 Ray Actor 上

Data-Juicer 1.6.4（阿里开源的数据处理框架）的 `ray_bts_minhash_deduplicator` 跑在 Ray 上，是第三种拆法。它不建边、不跑图算法，分桶和聚类合成一步，用分布在多个 Actor 上的并查集：

1. **签名**：在 CPU 上算，或者在 GPU 上用和 Curator 同一个 cuDF `str.minhash`（`GPUMinHashActor`）。
2. **按 band 值分给 Actor**：起 `union_find_parallel_num` 个 `BTSUnionFind` Actor（默认是集群 CPU 数的一半），每个 (band 值, id) 按 band 值的哈希送到其中一个；同一个 band 值的 id 在这个 Actor 的本地并查集里直接合并。
3. **反复交换父节点**：每个 Actor 把自己的 (id, 父节点) 按 id 送到负责这个 id 的 Actor，合并之后再重新平衡，直到一轮下来没有父节点再变化（`merge` 里的 `while` 循环）。
4. **查重**：最后每个 Actor 只留自己负责的、被并到别处的 id，读文档时按 id 去问对应的 Actor。

和另外两种比：

| 对比项 | datatrove | NeMo Curator | Data-Juicer |
|---|---|---|---|
| 签名在哪算 | CPU | GPU | CPU 或 GPU |
| 同桶的文档怎样碰到一起 | 落盘排序、多路归并 | 跨卡 shuffle | 按 band 值哈希送到 Actor |
| 聚类 | 1 个任务的并查集 | 多卡 cuGraph 弱连通分量 | 多个 Actor 的并查集，反复交换父节点 |
| 能不能加机器 | 聚类不能 | 能，加卡 | 能，加 Actor |

Table: 三种模糊去重实现怎样拆开聚类

分布式并查集的做法出自 BTS Union-Find 的论文（[IEEE 10598116](https://ieeexplore.ieee.org/document/10598116)）。本篇只对照做法，不比快慢：三者没有在同一份数据、同样硬件上的计时。

## 八、动手（建议）

以下步骤需要一张 NVIDIA GPU（本系列的配套代码没有在 GPU 上运行过）：

1. **准备数据**：从 FineWeb 的 CC-MAIN-2024-10 下载 2 个 Parquet 文件（约 2 GB、几十万篇），再把其中 1000 篇复制一份、每篇随机改几个词，混进去，作为已知的近重复。
2. **安装**：`pip install "nemo-curator[deduplication_cuda12]==1.4.0"`（会装 RAPIDS 的 cuDF、cuGraph 等）。
3. **跑模糊去重**：

   ```python
   from nemo_curator.stages.deduplication.fuzzy.workflow import FuzzyDeduplicationWorkflow
   FuzzyDeduplicationWorkflow(
       input_path="data/", cache_path="cache/", output_path="out/",
       text_field="text", bands_per_iteration=5,
   ).run()
   ```

4. **看中间结果**：`cache/` 下签名、LSH、边各有多大，和第二章的每篇字节数对一对；删除清单里有没有那 1000 篇改过的文档。
5. **改参数**：把 `num_bands` 和 `minhashes_per_band` 换成 14 和 8、`char_ngrams` 换成 20，再跑一遍，比较删掉的篇数。

## 九、本文小结

- **去重要看全部数据，GPU 版的模式是「算键 → shuffle → 分组」。**精确去重的键是 md5，模糊去重的键是 band 的值，语义去重的键是簇号。
- **先算每一步的数据量。**4.97 亿篇：文本 1.12 TB 只读不交换；精确去重交换 22 GB；模糊去重的签名 517 GB 落盘，分桶交换 477 GB（分 4 轮，每轮 119 GB）；边 3.5 GB 到约 71 GB（假设）。
- **GPU 版省下的时间主要在签名。**SEDD 论文在 100 GB 数据上量到：签名与分桶快约 45 倍，比较与合并快约 4.7 倍。NVIDIA 公布的 16 倍只有总时间，不能按这个比例拆。
- **同桶即连边，没有复核。**k 篇的桶连 k − 1 条边；连通分量有传递性，Jaccard 只有 0.25 的两篇也可能被并进同一个分量。
- **多卡连通分量是多源扩展。**cuGraph 选一批根，标签沿边逐轮推开，每轮只跨卡发送前沿的标签；两个根相遇记一条冲突边，在只剩根的第二层图上递归合并。
- **语义去重的成本在嵌入推理。**2.76 亿篇约 123 H100 小时（30% 利用率假设），簇内两两比较只要分钟级；簇数按 1000 起步。
- **shuffle 和连通分量要一组固定的 GPU Actor 直接通信**，所以去重用一段一段执行的 Actor 池，不能挂进流式流水线。
- **datatrove 的聚类不能靠加机器变快。**它用落盘排序代替 shuffle，聚类只开 1 个任务；GPU 版用多卡 cuGraph 把它拆开，Data-Juicer 把并查集分到多个 Ray Actor 上。

**落地顺序**：

1. 先做精确去重，它最便宜，也能验证 id 分配和删除作业是通的；
2. 在一个快照的子集上跑模糊去重，看各阶段中间结果的大小，按第二章的表推算全量；
3. 确定 band 和 n-gram 参数时，抽样检查被删的分量：看最长的几条链首尾两篇像不像；
4. 语义去重放在最后，只在模糊去重之后的数据上做，簇数从 1000 起。

## 十、自测

1. Curator 默认配置下，一篇文档的签名有多大？4.97 亿篇的 LSH 一轮要交换多少数据？
   <details markdown="1"><summary>答案</summary>
   签名 20 × 13 = 260 个 32 位哈希，1040 B。一轮 5 个 band，每篇 5 行、每行约 48 B，4.97 亿 × 5 × 48 B ≈ 119 GB。
   </details>
2. 24 张卡做 LSH shuffle，一张卡读入的行里有多少要跨节点发走？
   <details markdown="1"><summary>答案</summary>
   16/24，约 2/3。分区按哈希均匀分到 24 张卡上，另外两台节点有 16 张卡。
   </details>
3. 一个桶里有 1000 篇文档，`BucketsToEdgesStage` 产生多少条边？为什么不需要两两连边？
   <details markdown="1"><summary>答案</summary>
   999 条。`pairwise` 只连相邻两篇；连通分量只关心是否连通，一条链已经把 1000 篇连在一起。
   </details>
4. 「6 篇文档的模糊去重」图里 d0 和 d2 没有任何一个 band 相同，为什么还是只留下一篇？
   <details markdown="1"><summary>答案</summary>
   d0 与 d1 在 band 1 同桶，d1 与 d2 在 band 0 同桶，三篇在同一个弱连通分量里；每个分量只留一篇。Curator 建边之后不复核 Jaccard。
   </details>
5. 把 `bands_per_iteration` 从 5 改成 20，会发生什么？
   <details markdown="1"><summary>答案</summary>
   只跑一轮，但这一轮的数据量是原来的 4 倍（本例 477 GB），每张卡要放下的 shuffle 数据也是 4 倍；超过溢写上限就要搬到主机内存，变慢甚至 OOM。好处是少建 3 组 shuffle Actor。
   </details>
6. 语义去重用 100 个簇和 1000 个簇，簇内比较的计算量差多少？为什么？
   <details markdown="1"><summary>答案</summary>
   10 倍。等大簇时总计算量约为 $$d \cdot N^2 / K$$：每簇 N/K 篇，两两比较约 (N/K)² 对，K 个簇加起来是 N²/K。
   </details>
7. 为什么去重不能用 Ray Data 的流式执行，而要用一段一段的 Actor 池？
   <details markdown="1"><summary>答案</summary>
   分组要等所有行都 shuffle 到位、连通分量要等所有边到齐，是同步屏障；shuffle 和 cuGraph 还要求一组固定编号的 Actor 直接通信，Actor 数不能按负载增减。
   </details>
8. datatrove 的签名和分桶都能加机器变快，聚类为什么不能？
   <details markdown="1"><summary>答案</summary>
   它只开 1 个任务，在一台机器的内存里对全部候选对做并查集，不能按数据量加机器；`fineweb.py` 给它配 8 核、200 GB 内存、限时 30 小时。Data-Juicer 的做法是把并查集按哈希分给多个 Ray Actor，反复交换父节点直到不变。
   </details>
9. 「多卡弱连通分量」图里，如果只选 v0 和 v3 两个根，还会记冲突边吗？最后的分量变不变？
   <details markdown="1"><summary>答案</summary>
   不会记冲突边：v0 的标签 0 沿 v1、v2 跨卡推到 v5、v6、v7，没有遇到别的标签；v3 的标签只推到 v4。分量不变，仍是 {v0, v1, v2, v5, v6, v7} 和 {v3, v4}，只是不用第二层图。
   </details>
10. 「语义去重的 6 篇文档」图里，把 `which_to_keep` 改成 `"easy"`（离中心近的排前面），删哪两篇？
    <details markdown="1"><summary>答案</summary>
    簇 0 按距离从小到大是 s1（0.0037）、s0（0.0097）、s2（0.0254）：s0 与 s1 的余弦 0.9983 ≥ 0.99，删 s0；s2 前面的最大值 0.9519，留下。簇 1 是 s4、s3、s5：删 s3。所以删 s0 和 s3，留下的是离中心近的 s1、s4。
    </details>

[^q0]: 按 NeMo Curator v1.4.0 的默认参数（24 字符 n-gram、20 个 band × 13 个 32 位哈希）：签名每篇 1040 B，合计 517 GB，在各卡本地算、落盘，不交换；LSH 把每篇展开成 20 行 (id, bucket)，每行约 48 B，合计 477 GB，分 4 轮、每轮 119 GB 全部跨卡 shuffle，3 台 8 卡节点上每轮有 79 GB 跨节点；边每条 16 B，没有公开数据，只能按删掉的 2.21 亿篇估出 3.5 GB 到约 71 GB 的范围。精确去重只交换 22 GB。NeMo Curator 公布的「10.7 小时 → 0.65 小时」没有分阶段时间，也没写 CPU 对照的实现；SEDD 论文在 100 GB 数据、4 张 V100 上量过分阶段时间，签名与分桶快约 45 倍，比较与合并快约 4.7 倍。详见[第二章](#二每一步的数据量)和[第四章](#四模糊去重五个阶段的数据流)。
[^q1]: 同一个桶里的 k 篇文档按顺序连成 k − 1 条边；所有边去重后求弱连通分量，每个分量按分量号 shuffle 到同一张卡，留第一行、其余写进删除清单。连通分量有传递性：6 篇文档的例子里 d0 与 d1 在 band 1 同桶、d1 与 d2 在 band 0 同桶，d0 与 d2 的 Jaccard 只有 0.25、没有一个 band 相同，也被并进同一个分量。Curator 和 datatrove 在建边之后都不复核 Jaccard。详见[第四章第 5、6 节](#5-边与弱连通分量)。
[^q2]: 花在嵌入推理上。给 2.76 亿篇文档用 embeddinggemma-300m 算向量约 $$1.3 \times 10^{20}$$ FLOP，按 30% 利用率（假设）约 123 H100 小时；k-means 每轮只交换簇中心；簇内两两余弦在 1000 个簇时约 $$5.9 \times 10^{16}$$ FLOP，峰值下约 1 分钟。详见[第五章](#五语义去重嵌入分簇与簇内比较)。
[^q3]: 聚类。datatrove 的签名和分桶都能多任务并行（分桶用落盘排序加多路归并代替 shuffle，开 14 × 50 个任务），但聚类只开 1 个任务，在一台机器的内存里对全部候选对做并查集，FineWeb 的配置给它 8 核、200 GB 内存、限时 30 小时。GPU 版用 cuGraph 的多卡弱连通分量，图按 2D 划分分到各卡上，边多了可以加卡；Data-Juicer 1.6.4 则把并查集按哈希分给多个 Ray Actor，反复交换父节点直到不变。详见[第七章](#七对照datatrove-与-data-juicer)。
