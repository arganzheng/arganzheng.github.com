---
layout: post
series: large-scale-training
title: "大规模训练工程（13）：训练数据管线——一个样本号怎样变成 token，重启后怎样接上"
subtitle: "The Training Data Pipeline: From a Sample Index to Tokens on the GPU, and Back After a Restart"
tags: [Megatron, torchtitan, DeepSpeed, Distributed Training, Data Pipeline, AI, AI-Infra]
catalog: true
date: 2026-07-14 12:00:00
updated: 2026-12-30
---

> **更新 @2026-12-30**：版本为 Megatron Core 0.21.0、torchtitan v0.5.0、DeepSpeed 0.20.4、PyTorch 2.16.0。与本篇有关的变化：torchtitan 的加载器换成基于 Grain 的 `GrainDataLoader`，预取的数据不再需要对齐快照间隔，来源混合是确定性的；DeepSpeed 顶层的 `curriculum_learning` 配置已删除，课程学习写在 `data_efficiency` 下面。

训练任务跑完一步，存了 checkpoint，然后被杀掉。重启后第一批喂给每张卡的 token，要和没中断过一模一样，不多一个，不少一个，1024 张卡都如此。

做到这一点靠的不是把数据存下来，而是让每一批 token 都能**算出来**：给一个样本号，任何一张卡在任何时候都得到同一行 token。本篇跟着一个样本号走完全程，再看重启时要存什么。

本篇要回答的核心问题是：

> **一个样本号经过哪几步变成 GPU 上的一行 token？[^q0] 任务中断后，怎样保证接着的那一批一个不多、一个不少？换了卡数呢？[^q1] 数据什么时候会拖慢训练，先查哪里？[^q2]**

语料怎么清洗、去重、定混合比例，见[《预训练数据管线》](/pretraining-data-pipeline-dedup-filtering-and-mixture.html)；PyTorch 的 `DataLoader` 本身见[《训练系统（上）——DataLoader：一个 batch 是怎么造出来的》](/pytorch-training-system-dataloader-how-a-batch-is-made.html)。本篇从 tokenize 之后讲起，以 Megatron 为主，它的这条链最完整；torchtitan 的不同做法在对应的小节里对照。

## 一、总览

### 1. 跟着一个样本号走一遍

全篇用一个小例子。三个来源，权重 0.5、0.3、0.2，每个来源几篇很短的文档：

| 来源 | 权重 | 文档（编号从 0 起） |
|---|---:|---|
| web | 0.5 | gradient norm · warm up slowly · the loss curve · clip at one · attention · sample order · batch size |
| code | 0.3 | import torch · x = x + 1 · for i in s: · return loss · def f(x): |
| paper | 0.2 | adam has two moments · scaling laws · mixed precision · weight decay |

Table: 全篇用的三个来源

为了看得见，token 就是字符，id 是它的 ASCII 码；每篇末尾加一个文档结束符 EOD，id 是 256。每行 8 个 token，4 个数据并行（DP）rank，每个 rank 每步 2 行，一步共 8 个样本。

步号从 0 数，第 7 步用的是样本 56 到 63。跟着其中的 61 号：

![样本 61 的全程。选来源：dataset_index[61] 是 code，是它的第 18 个样本；shuffle_index[18] = 10；sample_index[10] = (7, 6)，到 [11] = (8, 2) 为止；document_index[7] = 2，[8] = 0；在 .bin 里是字节 58–70 与 0–6；读出 9 个 token：i n 空格 s : EOD i m p，id 是 105 110 32 115 58 256 105 109 112；前 8 个是输入，后 8 个是标签；分给 rank 2](/img/in-post/training-data-pipeline-sample-to-token-overview.svg)

图里每个数都是用 Megatron Core 0.21.0 的 `IndexedDataset`、`GPTDataset`、`BlendedDataset` 在 CPU 上实跑得到的（随机种子 3），不是手工编的。真实任务只是把数字放大：文档从几篇变成几十亿篇，每行从 8 变成 8192。

### 2. 本篇的主线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：样本号到文档、文档到 token、打包与 mask、分给各 rank，然后是恢复与吞吐，最后杀掉任务演练一次
flowchart TB
    C2["<b>从样本号到文档（第二章）</b><br/>• 按权重选来源<br/>• 三次查表找到文档和位置<br/>• 索引由随机种子唯一确定"]
    C3["<b>从文档到 token（第三章）</b><br/>• 离线 tokenize 成 .bin / .idx<br/>• 算出字节偏移，直接读"]
    C4["<b>打包与 mask（第四章）</b><br/>• 一行里有几篇文档<br/>• 后一篇能不能看到前一篇"]
    C5["<b>分给每个 rank，送上 GPU（第五章）</b><br/>• 采样器按 rank 切片<br/>• worker 提前做好几个 batch"]
    C6["<b>怎样精确恢复（第六章）</b><br/>• 位置存成一个整数<br/>• 位置存成迭代器状态<br/>• 换卡数、跳过一段"]
    C7["<b>吞吐与读放大（第七章）</b><br/>• 训练需要多少带宽<br/>• 实际读了多少<br/>• 谁在等谁"]
    C8["<b>对应演练（第八章）</b><br/>杀掉再恢复，逐 rank 比样本序列"]
    C2 -->|"知道是哪篇的哪一段"| C3
    C3 -->|"读出一行 token"| C4
    C4 -->|"一行做好了"| C5
    C5 -->|"这条链只由样本号决定，所以能接上"| C6
    C5 -->|"这条链每步都要跑，所以可能拖慢"| C7
    C6 --> C8
    classDef see fill:#e8f2ff,stroke:#3d6fb4;
    classDef fix fill:#e8f5e9,stroke:#2e7d32;
    classDef ver fill:#fff7e0,stroke:#c8a038;
    class C2,C3,C4,C5 see;
    class C6,C7 fix;
    class C8 ver;
```

**说明**：

- **样本号 → 文档**：先定来源，再定是哪几篇文档的哪一段（[第二章](#二从样本号到文档)）。
- **文档 → token**：文档在文件里的位置是算出来的，不用从头找（[第三章](#三从文档到-token)）。
- **打包与 mask**：一行往往跨几篇文档，要决定它们互相看不看得见（[第四章](#四打包与-mask)）。
- **分给各 rank**：所有 rank 用同一个样本序列，各取各的一段（[第五章](#五分给每个-rank送上-gpu)）。
- **精确恢复**：前面每一步都确定，重启时只要知道从几号样本开始（[第六章](#六怎样精确恢复)）。
- **吞吐**：训练需要的带宽很小，变慢几乎都是读法或并发的问题（[第七章](#七吞吐与读放大)）。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 样本 61 的全程与本篇主线 |
| 二 | 从样本号到文档 | 按权重选来源 · 三次查表 · 索引怎样建 · 缓存 · 换混合比例 |
| 三 | 从文档到 token | 离线还是在线 · `.bin` / `.idx` 的布局 · 算出字节偏移 |
| 四 | 打包与 mask | 输入与标签 · 跨文档能不能看 · 变长样本怎样拼行 |
| 五 | 分给每个 rank，送上 GPU | 采样器切片 · worker 预取 · 每个环节在哪里跑 |
| 六 | 怎样精确恢复 | 三条要求 · 位置是一个整数 · 哪些改动会悄悄断掉 · 位置是迭代器状态 · 检查表 |
| 七 | 吞吐与读放大 | 需要的带宽 · 对象存储的读放大 · 启动时间 · 谁在等谁 |
| 八 | 对应演练：杀掉再恢复，样本序列要一样 | 校验脚本 · 要验证的组合 |
| 九 | 本文小结 | 要点 · 源码位置 · 配套代码 |
| 十 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、从样本号到文档

### 1. 选来源：谁欠得最多就选谁

三个来源要按 0.5 : 0.3 : 0.2 混合。Megatron 不掷骰子，而是逐个样本算：谁拿到的比应得的少最多，这一个就给谁。对第 $$i$$ 个样本，来源 $$d$$ 的欠账是

$$
\text{权重}_d \times \max(i, 1) - \text{已取数}_d
$$

选最大的那个来源，同样大取编号小的。

{% include anim.html name="training-data-pipeline-sample-to-token-blend-steps" title="按权重混合的贪心选法的逐步演示（3 个数据集、10 个样本）" %}

**例子**：排到样本 61 时，三个来源已经取了 31、18、12 个，应得的是 30.5、18.3、12.2。欠账是 -0.5、0.3、0.2，选 code。code 之前取过 18 个，所以这次是它的**第 18 个**（从 0 数）。

结果存成两个数组：

- `dataset_index[61] = 1`：来自第 1 个来源，code。
- `dataset_sample_index[61] = 18`：是 code 里的第 18 个样本。

这样选有两个好处：任何一段里的比例都很接近目标，差不到一两个样本；而且没有随机数，重建多少次都一样。

> [!NOTE] torchtitan 怎样混合
>
> `DatasetMixConfig`（`torchtitan/components/data/dataset.py`）给一组数据集和权重，由 Grain 交错。它也是确定性的：第 k 个元素来自哪个来源，只由 k 和权重决定。
>
> 要留意权重按什么计。先混文档再打包，权重计的是篇数，长文档多的来源占的 token 更多；先各自打包成定长行再混，权重计的才是 token。Megatron 混的是定长样本，天然按 token 计。

### 2. 三次查表：code 的第 18 个样本是哪一段

`GPTDataset` 把一个来源的所有文档首尾相接，切成一段段定长的样本。它不搬动任何 token，只查三个数组：

![三次查表。shuffle_index[18] = 10，取第 10 个样本，看 sample_index 的第 10、11 两项；sample_index[10] = (7, 6)，[11] = (8, 2)，从第 7 篇的第 6 个 token 到第 8 篇的第 2 个 token；document_index[7] = 2，[8] = 0，即文档 2 的第 6 到 11 个 token 与文档 0 的第 0 到 2 个 token](/img/in-post/training-data-pipeline-sample-to-token-three-lookups.svg)

**说明**：

- `shuffle_index` 打乱**样本**的顺序。
- `sample_index` 的每一项是一个起点：（文档序列里的第几篇，那一篇的第几个 token）。相邻两项就是一段的头和尾。
- `document_index` 打乱**文档**的顺序。
- 尾巴 `(8, 2)` 上的那个 token 也算在内，它同时是下一个样本的第一个 token。所以一段是 $$8 + 1 = 9$$ 个，多出来的一个给标签用。

反过来走就是[《训练稳定性》](/training-stability-loss-spikes.html#3-走一遍第-137000-步)里的「反查坏 batch」：由步号和 rank 算出样本号，查三次表得到文档编号，去看那几篇是什么。

### 3. 三个索引怎样建出来

都在启动时由 `_build_document_sample_shuffle_indices()` 一次建好：

1. **`document_index`**：把 $$[0, D)$$ 重复若干遍，放在一起打乱。$$D$$ 是文档数，重复几遍看需要多少样本。
2. **`sample_index`**：沿着打乱后的文档流，每走 $$s$$ 个 token 记一个位置。这一步是 C++ 写的（`helpers.cpp` 的 `build_sample_idx`）。
3. **`shuffle_index`**：把 $$[0, \text{样本数})$$ 打乱。

打乱用的是 `RandomState(seed)`。给定种子、数据集、行长和样本数，三个数组就完全确定。**「同一个样本号在任何卡、任何时刻都是同一批 token」全靠这一点。**

> [!NOTE] 多个 epoch 是放在一起打乱的
>
> 数据不够训练用时，文档要重复几遍。这几遍是一起打乱的，所以没有「第一遍看完再看第二遍」的保证，同一篇的两次出现可能挨得很近。
>
> 例外是最后一遍：如果它用到的样本不到一遍的 80%，就单独打乱、接在末尾。否则最后只需要一小段，却把整整一遍文档混进前面，各篇出现的次数就不均匀了。

### 4. 缓存：文件名里有配置的哈希

索引建一次就存成 `.npy`，放在 `--data-cache-path` 指定的目录。rank 0 负责建，其他 rank 等它，然后用内存映射只读打开。

文件名里带一个哈希，由数据集路径、种子、行长、样本数等配置算出。任何一项变了，文件名就变，自动重建。删掉缓存也不要紧，会重建出同样的内容。

**哈希不看数据文件的内容。** 有人把同一份语料重新预处理了一遍，文档顺序变了，路径没变，缓存仍被当作有效；就算重建，同一个样本号也已经指向另一批 token。训练照常进行，没有任何报错。第六章第 4 节会专门讲这类情况。

### 5. 中途换混合比例

有的配方在后期提高高质量数据的比例。Megatron 用 `--phase-transition-iterations t1,t2,…` 标出换比例的步号：

1. 训练走到边界，存 checkpoint，退出。
2. 外层脚本换一组 `--data-path` 权重，重启。
3. 新阶段的数据集从 0 开始数，位置是 $$(\text{iteration} - \text{上一个边界}) \times B$$。

因为边界按步号换算成样本数，多阶段训练要求 $$B$$ 全程不变。

**混合比例不在 checkpoint 里**，它是启动参数。恢复时权重写错了不会报错，只会悄悄换一批数据。

## 三、从文档到 token

### 1. 离线 tokenize 还是在线

| | 离线：先转成 token id 的二进制文件 | 在线：训练时从文本转 |
|---|---|---|
| 训练时的 CPU | 几乎不占 | 每步都要转，和 NCCL 的代理线程争核 |
| 可复现 | token 序列固定 | tokenizer 库的版本变了，序列可能跟着变 |
| 随机访问 | 任意一篇都能直接定位 | 通常只能顺序读 |
| 换 tokenizer | 要重新预处理 | 随时换 |
| 存储 | 每 token 2 或 4 字节 | 原始文本，不用另存 |
| 适合 | 预训练：数据固定，跑几周，要精确恢复 | 实验、SFT、数据常变 |

Table: 离线与在线 tokenize

千卡预训练几乎都用离线。Megatron 的 `tools/preprocess_data.py` 读 JSONL，多进程 tokenize，`--append-eod` 在每篇末尾加 EOD；`tools/merge_datasets.py` 合并多份结果。

torchtitan 自带的配置是在线的，适合研究。要用离线 token，就写一个能按下标取数的 source；`components/data/README.md` 有现成的例子，接上之后，打乱、混合、打包、恢复都用框架自带的。

### 2. `.bin` 和 `.idx`

`.bin` 是所有文档的 token id 首尾相接，没有分隔，没有头。`.idx` 记每篇有多长、从哪个字节开始：

![code.bin 共 114 字节，五篇文档分别有 13、10、12、12、10 个 token，起点是 0、26、46、70、94。样本 61 读字节 58–70 与 0–6。文档 2 从第 6 个 token 读起：46 + 6 × 2 = 58，读 12 字节，每两个字节是一个 token：69 00 是 105，00 01 是 256](/img/in-post/training-data-pipeline-sample-to-token-bin-layout.svg)

| `.idx` 里的字段 | 类型 | 内容 |
|---|---|---|
| magic、version | 9 字节、u64 | 文件标识 `MMIDIDX`，版本 1 |
| dtype | u8 | token 用几字节存 |
| sequence_count、document_count | u64 × 2 | 序列数、文档边界数 |
| sequence_lengths | i32 数组 | 每篇的 token 数 |
| sequence_pointers | i64 数组 | 每篇在 `.bin` 里的起始字节 |
| document_indices | i64 数组 | 文档边界，纯文本时一篇就是一个序列 |
| sequence_modes | i8 数组 | 只有多模态才有 |

Table: .idx 的布局（小端，按文件顺序）

每个 token 几字节由词表大小决定：小于 65,500 用 2 字节的 uint16，否则用 4 字节的 int32。例子的词表是 257，所以是 2 字节；Llama 3 的词表 128,256 要 4 字节。

### 3. 读：算出偏移，直接取

读第 $$j$$ 篇从第 $$o$$ 个 token 起的 $$n$$ 个，起始字节是

$$
\text{pointers}[j] + o \times \text{每 token 字节数}
$$

样本 61 要读两次：

- 文档 2，从第 6 个起读 6 个：$$46 + 6 \times 2 = 58$$，读 12 字节。
- 文档 0，从第 0 个起读 3 个：$$0 + 0 \times 2 = 0$$，读 6 字节。

不管文件多大，都是一次乘加，直接定位。这是打乱顺序还能读得快的前提，也是第七章读放大问题的来源：**每篇文档各读一次，而且它们在文件里离得很远**。

真正去读的有四种实现：

| 读取器 | 什么时候用 | 怎么读 |
|---|---|---|
| `_MMapBinReader` | 默认 | 映射整个文件，靠操作系统的页缓存 |
| `_FileBinReader` | `--no-mmap-bin-files` | 每次读指定的一段，内存占用可控 |
| `_S3BinReader` | 路径以 `s3://` 开头 | 一次取一整块，默认 256 MiB |
| `_MultiStorageClientBinReader` | 路径以 `msc://` 开头 | 只取要的那段字节 |

Table: Megatron 的四种读取器

## 四、打包与 mask

### 1. 输入和标签错开一位

读出的 9 个 token 变成两行：前 8 个是输入，后 8 个是标签。模型在每个位置预测下一个 token。

| 位置 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| 输入 | i | n | ␣ | s | : | EOD | i | m |
| 标签 | n | ␣ | s | : | EOD | i | m | p |

Table: 样本 61 的输入与标签

位置 5 要由 EOD 预测下一篇的第一个字母，这本来就猜不准。Megatron 的 `--eod-mask-loss` 可以把输入是 EOD 的位置从 loss 里去掉，默认不去。

### 2. 后一篇能不能看到前一篇

样本 61 里有两篇不相干的文档。注意力能不能跨过去，由两个开关决定：

![样本 61 的 attention mask 与 position id。默认：普通下三角，后一篇的 i、m 能看到前一篇的 6 个 token，position id 从 0 到 7。打开 --reset-attention-mask 与 --reset-position-ids：后一篇只能看到自己，position id 从 0 重新数](/img/in-post/training-data-pipeline-sample-to-token-masks.svg)

**说明**：

- **默认两个都关**。模型要自己学会「EOD 之前的内容和后面无关」。文档远长于行长时影响很小。
- **打开**之后，mask 变成一块一块的，每块是一篇。短文档很多、或者行很长时更该打开；Llama 3 的论文说他们训练时用的就是文档内注意力。
- 两个开关要一起开。只开 mask，后一篇的位置编码从 6 开始，和它单独出现时不一样。

### 3. 变长样本：拼成一行，另记边界

预训练的样本是从文档流上切下来的，每行都满。对话微调（SFT）的样本不能切断，长短不一，补齐到最长的那条很浪费：

![12 条长短不一的序列。补齐到最长 1758：占 21,096 个位置，利用率 29.7%。贪心拼成 2 行、每行 4096：占 8,192 个位置，利用率 76.6%](/img/in-post/training-data-pipeline-sample-to-token-packing-vs-padding.svg)

拼成行以后，要另外告诉注意力边界在哪。Megatron 用一个累计长度的数组 `cu_seqlens`，上图第一行是 `[0, 1758, 2682, 3310, 3817, 3983, 4056]`：第一条占 0–1758，第二条占 1758–2682，依此类推。注意力 kernel 按它分段计算，不需要真的造一个 $$s \times s$$ 的 mask。

- `SFTDataset` 负责贪心地塞满一行，并记下 `cu_seqlens`。
- 这种格式没有 batch 维，一个 micro-batch 就是一行，所以要求 `micro_batch_size = 1`。
- 算 MFU 时用真实的 token 数，不能把补齐的位置算进去。

> [!NOTE] torchtitan 用 position id 表示边界
>
> torchtitan 没有单独的边界字段。每篇文档的 position id 从 0 开始，值为 0 的地方就是新文档的起点；样本 61 是 0 1 2 3 4 5 0 1。文档 mask 和变长注意力的边界都从它推出来。所以 position id 错了，mask 也跟着错。
>
> 它有两种打包：首尾相接再切行（`ConcatThenSplitPackingConfig`，预训练用，一格不浪费）；同时开着几行，放进第一个装得下的（`FirstFitPackingConfig`，不切断样本，适合对话）。

> [!NOTE] DeepSpeed 的 `data_efficiency`：三个可选功能
>
> 三项默认都关闭，配置都写在 `data_efficiency` 下面：
>
> - **按 token 数组 batch**（`dynamic_batching`）：不拼行，而是让每个 micro-batch 的 token 总数不超过 `max_tokens`，短样本多放几条，长样本少放几条。batch 大小会变，学习率按它缩放（`lr_scaling_method`，默认 `linear`）。只写配置不会生效：引擎不会自己换加载器，要调用 `get_dataloader_and_lr_scheduler_for_variable_batch_size_deepspeed()` 拿到新的加载器和学习率调度器。
> - **课程学习**（`curriculum_learning`）：先离线给每个样本算一个难度，例如长度，训练时从易到难逐步放开。
> - **Random-LTD**（`random_ltd`）：训练时让一部分 token 随机跳过某些层，省计算量。

## 五、分给每个 rank，送上 GPU

### 1. 采样器：每个 rank 取自己那一段

所有 rank 手里是同一个样本序列。`MegatronPretrainingSampler` 从某个号开始数，每凑满一个 global batch，就取出属于本 rank 的一段：

$$
[\ \text{dp\_rank} \times b,\ (\text{dp\_rank} + 1) \times b\ )
$$

$$b$$ 是每个 rank 一次拿几行。第 7 步的 8 个样本这样分：

| rank | 样本号 | 来源 | 读出的 9 个 token（␣ 是空格） |
|---|---:|---|---|
| 0 | 56 | paper | `␣two␣mome` |
| 0 | 57 | web | `up␣slowly` |
| 1 | 58 | code | `=␣x␣+␣1` EOD `x` |
| 1 | 59 | web | `orm` EOD `atten` |
| 2 | 60 | web | `curve` EOD `bat` |
| **2** | **61** | **code** | `in␣s:` EOD `imp` |
| 3 | 62 | paper | `ight␣deca` |
| 3 | 63 | web | `e` EOD `sample␣` |

Table: 第 7 步各 rank 拿到的样本（Megatron 的数据类实跑）

rank 之间不用通信：各自知道自己的编号，各自切。流水线并行时只有首尾两个 stage 需要数据，中间的 stage 不读；张量并行的一组卡要拿到同样的 token，由组内一个 rank 读了再广播。

### 2. worker：提前做好几个 batch

查表、读文件、造 mask 都在 `DataLoader` 的 worker 进程里做，不占训练进程。每个 worker 提前做好几个 batch 放进队列，GPU 算完一步，下一步的数据已经在手边。

Megatron 默认每个 rank 2 个 worker，固定页内存（`pin_memory`）和常驻 worker 都默认打开。每个 worker 自己打开 `.bin`，只传路径，不传文件内容。

队列里这几个 batch 是第六章的一个关键：任务被杀时它们就没了，**不能算作已经用过**。

### 3. 每个环节在哪里跑、跑几次

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Megatron 数据管线各环节在哪跑：离线一次、启动时 rank 0、每个 rank、DataLoader worker、训练进程
flowchart TB
    subgraph OFF["离线，只做一次"]
        P["<b>preprocess_data.py</b><br/>• 输入：JSONL 文本<br/>• 输出：.bin 与 .idx"]
    end
    subgraph R0["启动时，只有 rank 0，其他 rank 等"]
        IDX["<b>建索引，写缓存</b><br/>• 每个来源三个索引<br/>• 混合的两个索引"]
    end
    subgraph ALL["启动时，每个 rank"]
        MM["<b>打开文件</b><br/>• 索引与 .bin 都是内存映射<br/>• 只读进访问到的页"]
    end
    subgraph WK["每一步，worker 进程"]
        GI["<b>做好一个 micro-batch</b><br/>• 采样器给出样本号<br/>• 查表、读 .bin、造 mask<br/>• 放进队列"]
    end
    subgraph TR["每一步，训练进程"]
        GB["<b>取一个，拷到 GPU，训练</b>"]
        CNT["<b>步末更新位置</b><br/>• consumed_train_samples += B<br/>• 随 checkpoint 保存"]
    end
    P --> IDX --> MM --> GI --> GB --> CNT
    CNT -.->|"重启后从这个数接着数"| GI
    classDef once fill:#e7e6e6,stroke:#7f7f7f;
    classDef every fill:#deebf7,stroke:#2e75b6;
    classDef hot fill:#fff2cc,stroke:#bf9000;
    class P,IDX,MM once;
    class GI,GB every;
    class CNT hot;
```

灰色的只在开头做，蓝色的每步都做。黄色那一个整数，把整条链接回到起点：重启、跳过、换卡数，改的都只是它。

## 六、怎样精确恢复

### 1. 三条要求

恢复后的数据流要和没中断过的**逐样本相同**。拆成三条：

| 要求 | 含义 | 容易错在哪 |
|---|---|---|
| ① 位置准确 | 恢复后第一个 batch，正是最后完成那一步的下一个 | 计数和存盘不在同一个步边界上 |
| ② 不重不漏 | 预取了但没训练的，要重新给一遍 | 按「加载器已产出」记，就漏掉队列里的 |
| ③ 各 rank 一致 | 所有 rank 回到同一步 | 各记各的，存盘时刻不同 |

Table: 数据流可恢复的三条要求

### 2. Megatron：位置是一个整数

Megatron 只存一个数：**训练已经用掉的样本数** `consumed_train_samples`。每步**结束时**加一个 global batch，随 checkpoint 保存。恢复时采样器从它开始往后数。

![同一个整数的五种用法。不中断跑到第 7 步：样本 56–63，每 rank 2 个。从 checkpoint 恢复，consumed = 56：仍是 56–63，切法相同。换成 DP = 8：每 rank 1 个。换成 DP = 2：每 rank 2 个、累积 2 次，rank 0 拿 56、57、60、61。跳过这一步：consumed 加 8，从 64 开始](/img/in-post/training-data-pipeline-sample-to-token-sampler.svg)

三条要求都满足：

- **①** 步末才加，存的一定是完成的步。
- **②** 队列里的不影响这个数，恢复后重新做一遍。
- **③** 所有 rank 的这个数相同。

不用存 `DataLoader`、worker、采样器的任何状态。最小的实现只有几行：

```python title="按整数位置切片的采样器（简化自 MegatronPretrainingSampler）"
def batches(consumed, total, b, dp_rank, dp_size):
    batch = []
    for i in range(consumed, total):          # 位置就是起点，没有别的状态
        batch.append(i)
        if len(batch) == b * dp_size:
            yield batch[dp_rank * b : (dp_rank + 1) * b]
            batch = []
```

> [!NOTE] Java 经验参照：Kafka 的消费位点
>
> 这就是消费者的 offset：分区里递增的序号，**处理完**才提交，拉到本地还没处理的不算；`seek()` 能拨到任意位置；消费者个数变了，offset 依然有效，因为它指的是分区自己的顺序。
>
> 不一样的是那条「日志」从哪来。Kafka 的分区真实存在 broker 上；Megatron 的样本序列是每个 rank 用同一个种子和同一份索引**各自算出来**的。所以多一种 Kafka 没有的失效：数据集或种子被换掉，同一个整数就指向另一批样本，没有任何一方会报错。

### 3. 换卡数和跳过，都是对这个整数的操作

**换 DP 数**：样本的全局顺序没有变，只是切法变了。上图里换成 8 或 2，这一步合起来仍是 56 到 63。global batch 要保持不变，否则每步的内容就不同了。模型参数那一侧怎样换卡数读回，见[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html#六换了卡数怎样读回)。

**跳过**：把数加上要跳过的样本数。`--iterations-to-skip` 做的就是这件事：那一步的数据取出来丢掉，计数照加。什么时候该跳，见[《训练稳定性》](/training-stability-loss-spikes.html#4-回退加跳过)。

### 4. 哪些改动会让它悄悄断掉

整数还是那个整数，但它指向的东西变了。下面几种都**不报错**：

| 改了什么 | 样本 56 会变成什么 | 怎样防 |
|---|---|---|
| 随机种子 | 另一批样本 | 种子写进版本控制的配置 |
| 混合比例、来源的顺序 | 另一批样本 | 同上，恢复时比对启动参数 |
| 行长 $$s$$ | 切法全变 | 同上 |
| 重新预处理了语料 | 文档编号变了，内容也变 | 数据文件带版本号或校验和，开训时记下 |
| global batch | 样本顺序不变，但每步的内容变了；多阶段训练的边界也会算错 | Megatron 多阶段时会检查，单阶段不会 |

Table: 恢复时不报错、但数据已经接不上的改动

在例子上试：把种子从 3 换成 4，第 7 步之后的 40 个样本（56 到 95 号）没有一个和原来相同。训练照样往下走，loss 曲线也看不出异样，只是有些数据重复，有些永远没见过。要发现它，只能像第八章那样比对样本。

### 5. torchtitan：位置是迭代器状态

torchtitan 的加载器没有全局样本序列。每个 DP rank 先切走自己那份文档，再各自混合、打包：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：torchtitan v0.5.0 的数据链：先按 DP rank 切文档，再各自混合、打包、预取
flowchart TB
    SRC["<b>读文档（sources.py）</b><br/>• 能按下标取：本地 JSONL、HF 随机读<br/>• 只能顺序读：HF streaming"]
    DS["<b>切出本 rank 的那一份（dataset.py）</b><br/>• 过滤、tokenize<br/>• 打乱，取本 rank 的切片，循环"]
    PK["<b>混合与打包</b><br/>• 按权重确定性交错<br/>• 拼成定长行，每个 rank 各拼各的"]
    Q["<b>预取队列</b><br/>• 后台线程，默认提前 2 个 microbatch<br/>• 每个都带着「交付它之后读到哪」"]
    TR["<b>训练循环取走一个</b><br/>这份状态成为当前状态"]
    SRC --> DS --> PK --> Q --> TR
    classDef io fill:#deebf7,stroke:#2e75b6;
    classDef cpu fill:#fff2cc,stroke:#bf9000;
    class SRC,DS io;
    class PK,Q,TR cpu;
```

所以它存的是**每个 rank 读到自己那份的哪里**：第几篇文档，这一篇用掉了几个 token。`state_dict()` 有三个键：`version`、`dp_world_size`、`dp_rank_{n}`。

**例子**：20 篇文档，DP = 2，每行 8 个 token，看 rank 0。

![一个 DP rank 的迭代器状态。rank 0 的切片是 19、5、14、4、9、13、15、18、6、12 十篇；第 0 行是 d19 的 0–7 与 d5 的 0–1，第 1 行是 d5 的 1–9，第 2 行是 d5 的 9–12 与 d14 的 0–5；第 2 步之后的状态是 next_index 2、offset 5；第 3、4 行已在预取队列里，不计入状态](/img/in-post/training-data-pipeline-sample-to-token-iterator-state.svg)

第 2 步结束时，绿色的 d14 用掉了 5 个 token，状态就是「切片里的第 2 篇，偏移 5」。恢复时重读 d14，跳过前 5 个，接着拼。第 3、4 行虽然已经在队列里，状态不包含它们，恢复后重新做，所以不漏。

按这套规则写的一个小模型，跑出来是这样（它模仿的是规则，没有运行 Grain 本身）：

| 做法 | 结果 |
|---|---|
| 正常恢复 | 后面 5 行与不中断相同 |
| 误把「后台读到哪」存下来 | 第一行就等于原来的第 5 步，漏掉 2 行 |
| 恢复时换了种子 | **不报错**，内容与原来不同 |
| 恢复时 DP 从 2 变 4 | 直接报错拒绝 |
| 绕过检查，硬把下标搬到 DP = 4 | 4 篇没读过就被跳过，2 篇要再读一遍 |

Table: 迭代器状态的五种恢复情形（10_stab_toys.py resume 实跑）

最后两行说明为什么它**不能换 DP 数**：「第 2 篇」说的是本 rank 切片里的第 2 篇，切片的边界由 DP 数决定，DP 一变就指向别的文档。Megatron 能换，是因为顺序反过来：先排好全局样本，再按 rank 分。

跳过一段也没有捷径，只能加载之后空转 n 步，把取出的数据丢掉。

> [!NOTE] torchtitan 多个 rank 时为什么必须循环读数据
>
> 各 rank 分到的文档数差不多，但过滤掉几篇、每篇多长各不相同，拼出的行数就不同。假设 rank 0 拼出 100 行，rank 1 只有 98 行：第 99 步 rank 1 没有数据、退出循环，rank 0 还在等它归约梯度，训练卡死。
>
> 所以多 rank 又不循环时，加载器构造就报错；训练多少步由步数决定，不由数据决定。

### 6. 三种方式对照，与一份检查表

| | Megatron | torchtitan | DeepSpeed |
|---|---|---|---|
| 位置是什么 | 一个全局整数 | 每个 DP rank 一份迭代器状态 | 默认**不存** |
| 换 DP 数 | 可以 | 报错拒绝 | 看用户自己怎么写 |
| 跳过一段 | 整数加 n | 空转 n 步 | 同上 |
| 代价 | 启动前要建好全部索引 | 能接流式数据源，不用预先建索引 | — |

Table: 三个框架怎样记数据位置

DeepSpeed 的普通路径不保存数据位置，恢复后从哪继续由用户负责，通常拿引擎存下的 `global_samples` 自己实现 Megatron 式的整数位置。只有开了课程学习，它自带的 `DeepSpeedDataSampler` 才把位置和随机数状态存进 checkpoint。

MosaicML 的 StreamingDataset 是第四种：数据先切成带索引的小分片，位置按样本记，支持恢复时换卡数。

自己写加载器、或评估第三方加载器，逐条对：

- 位置记的是「训练已用掉」，不是「加载器已产出」。
- 位置和 checkpoint 在同一个步边界上保存。
- 给一个步号和 rank，能离线算出用了哪些样本，用来反查坏 batch。
- 位置能拨到任意值，不只是恢复到存过的地方。
- 换了 DP 数能不能接上；不能的话，要报错，不能悄悄错位。
- 多个 epoch 的打乱顺序能重放。
- 一篇读了一半的文档能接着读。
- 数据被换过时能发现。

## 七、吞吐与读放大

### 1. 训练需要多少带宽

很小。以 64 张 H100 训练 8B 模型为例，MFU 取 40%（假设），行长 8192，每 token 4 字节：

| 量 | 算式 | 结果 |
|---|---|---:|
| 训练吞吐 | $$64 \times 989 \times 10^{12} \times 40\% \div (6 \times 8 \times 10^9)$$ | 约 52.7 万 token/s |
| 每秒样本数 | $$527{,}467 \div 8192$$ | 64.4 个 |
| 需要的带宽 | $$527{,}467 \times 4$$ 字节 | **2.1 MB/s** |

Table: 训练一侧需要的数据带宽

任何存储都供得上 2.1 MB/s。数据仍然会拖慢训练，原因在两处：实际读的比需要的多，或者并发不够。

### 2. 读放大：要 32 KiB，取回 2.9 GiB

第三章说过，一个样本里的每篇文档各读一次，而且位置相距很远。从本地盘读，每次只取要的那几页。从 `s3://` 读，`_S3BinReader` 只缓存一块，要的字节不在里面，就取回包含它的**一整块 256 MiB**：

![一个样本由几篇文档拼成，这几篇散落在 .bin 的不同位置，每篇各取回一整块 256 MiB，只用其中几 KiB](/img/in-post/training-data-pipeline-sample-to-token-read-amplification.svg)

接着上面的例子，语料平均每篇 771 token：

| 量 | 算式 | 结果 |
|---|---|---:|
| 每个样本跨几篇 | $$8193 \div 771 + 1$$ | 约 11.6 篇 |
| 每秒读请求 | $$64.4 \times 11.6$$ | 约 749 次 |
| 256 MiB 一块 | $$749 \times 256$$ MiB | **187 GiB/s，需要量的约 9.5 万倍** |
| 1 MiB 一块 | $$749 \times 1$$ MiB | 749 MiB/s，372 倍 |
| 64 KiB 一块 | $$749 \times 64$$ KiB | 47 MiB/s，23 倍 |

Table: 从对象存储读的放大（读源码推算，没有在集群上测过）

大块是为顺序读设计的：下一次要的多半还在同一块里，固定延迟被摊掉。打乱之后，这个前提就不成立了。三种办法：

- **先把 `.bin` 拷到本地 NVMe 或并行文件系统**，走默认的内存映射。首选。
- **走 `msc://`**，按精确的字节范围读。
- **把块调小**。0.21.0 的命令行没有暴露块大小（`bin_chunk_nbytes`），要改 `GPTDataset.build_low_level_dataset()` 里的一行。

### 3. 启动要多久：索引有多大

索引按文档数和样本数增长。15T token 的语料，平均每篇 1000 token，分成 10 个来源，行长 8192：

| 文件 | 每个来源 | 10 个来源 |
|---|---:|---:|
| `document_index` | 6 GB | 60 GB |
| `sample_index` | 1.5 GB | 15 GB |
| `shuffle_index` | 0.7 GB | 7 GB |
| `.idx` 里的长度与起点 | 18 GB | 180 GB |

Table: 15T token 时各索引的大小（推算）

`document_index` 用 int32 存文档编号，所以一个来源最多约 21 亿篇。150 亿篇必须拆开。

所有 rank 都要打开这些文件，但靠内存映射，只有用到的页会读进内存。贵的是**构建**：只有 rank 0 做，单机，这个规模要几十分钟到几小时，其他卡都在等。所以：

- **开训前先把索引建好**，放进共享的缓存目录。故障重启时只读缓存。
- 缓存目录和 checkpoint 一样要保护，被清掉就要再等一次。
- `--dataloader-fast-cache-load` 与 `--dataloader-defer-npy-index-mmap` 跳过逐个检查、把映射推迟到第一次访问；`--per-dataset-sequences-path` 预先统计好每个来源的篇数，不用打开 `.idx`。

### 4. 谁在等谁

每步都要问：GPU 在等数据，还是数据在等 GPU？后一种是健康状态。

| 看哪里 | GPU 等数据 | 数据等 GPU（健康） |
|---|---|---|
| profiler 时间线 | 两步之间 GPU 全空，CPU 停在 `__next__` | 没有空隙 |
| 取数据的时间占比 | 1–2% 以上，跟着 step 时间抖 | 接近 0 |
| 预取队列 | 长期是空的 | 长期是满的 |
| worker 进程 | CPU 100% | 大部分时间在睡 |

Table: 怎样分辨 GPU 等数据与数据等 GPU

占比从哪里读：torchtitan 直接给出 `time_metrics/data_loading(%)`；Megatron 用 `--timing-log-level 2` 的 `batch-generator` 计时器。它在时间线上的样子见[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html#5--数据等待)。

出现等待时，按代价从低到高处置：

1. 确认 `pin_memory` 开着。两家默认都开。
2. **加并行度**。Megatron 把 `--num-workers` 从 2 加到 4–8；torchtitan 没有 worker 进程，加的是读线程数。
3. 加深预取。
4. 看实际读流量是不是远大于第 1 节那个数，是就按第 2 节处理。
5. 查 CPU 核有没有被抢：worker 和 NCCL 的代理线程绑在了同一批核上，也会变慢。
6. 最后才是把在线 tokenize 改成离线，要重跑一遍预处理。

## 八、对应演练：杀掉再恢复，样本序列要一样

恢复对不对，看 loss 曲线看不出来，只能逐个样本比。做法是跑两遍：一遍不中断；一遍中途用 `kill -9` 杀掉、再恢复。每步把本 rank 拿到的样本号写下来，最后逐 rank 比较：

```python title="data/replay_check.py（核心部分）"
def check(world_size, a="ids_uninterrupted", b="ids_resumed"):
    ok = True
    for r in range(world_size):
        x = open(f"{a}_rank{r}.txt").read().split()
        y = open(f"{b}_rank{r}.txt").read().split()
        if x != y:                                      # 逐项相等才算过
            k = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
            print(f"rank {r}: 第 {k} 个样本开始不同: {x[k:k+3]} vs {y[k:k+3]}")
            ok = False
    for s, lines in enumerate(zip(*[open(f"{a}_rank{r}.txt").read().splitlines() for r in range(world_size)])):
        ids = [i for l in lines for i in set(l.split())]  # 先在 rank 内去重：torchtitan 一篇文档可能跨两行
        if len(ids) != len(set(ids)):                    # 同一步里，不同 rank 不该拿到相同的样本
            print(f"step {s}: rank 之间有重复"); ok = False
    return ok
```

**说明**：

- **样本号取什么**：Megatron 用采样器产出的整数；torchtitan 用源文档编号，要自己在处理函数里一路带到 microbatch 上。
- **只比样本号，发现不了数据被换过**。再抽几行，存 token 的哈希一起比。
- **一定要用 `kill -9`**。正常退出可能让预取的数据交付出去，掩盖第 ② 条的问题。

| 框架 | 恢复时改什么 | 预期 |
|---|---|---|
| Megatron | 什么都不改 | 通过 |
| Megatron | DP 数 | 逐 rank 不同，合起来的样本相同 |
| Megatron | 种子 | 样本号**通过**，token 哈希不同 |
| torchtitan | 什么都不改，预取取 2 和 8 | 都通过 |
| torchtitan | 种子、混合权重或打包参数 | 不报错，比较**失败** |
| torchtitan | DP 数 | 加载时报错拒绝 |

Table: 要验证的组合与预期（按源码推出，没有在集群上实跑）

第三行和第五行最值得跑：它们是线上最容易发生、又没有任何报错的两种。

同一个脚本也能验证跳过：加了 `--iterations-to-skip T` 之后，样本序列应当正好少一个 global batch，其余相同。

## 九、本文小结

### 1. 要点回顾

- **一条确定的链**：样本号 → 来源 → 三次查表 → 文档片段 → 字节偏移 → token → 按 rank 切片。每一步都由种子和配置决定，没有运行时的随机。
- **混合**是贪心选法，谁欠得最多选谁；比例在启动参数里，不在 checkpoint 里。
- **三个索引**：`shuffle_index` 打乱样本，`sample_index` 记每段的起点，`document_index` 打乱文档。
- **`.bin` / `.idx`**：起点加偏移乘字节数，直接定位任意一段。
- **一行跨几篇文档**：默认互相可见；`--reset-attention-mask` 与 `--reset-position-ids` 一起开，才各看各的。
- **恢复**：Megatron 存一个整数，记「训练已用掉的样本数」，可以换 DP 数、可以跳过；torchtitan 存每个 rank 的迭代器状态，不能换 DP 数。
- **不报错的断裂**：换了种子、混合比例、行长或数据文件，整数还在，指向的样本已经变了。
- **吞吐**：训练只需要几 MB/s。拖慢它的是读放大（`s3://` 整块读可达 9.5 万倍）和并发不够。
- **索引要在开训前建好**，大语料上构建要几十分钟到几小时。

### 2. 本篇涉及的源码位置

| 路径 | 关键符号 |
|---|---|
| **Megatron Core 0.21.0** | |
| `megatron/core/datasets/blended_dataset.py`、`helpers.cpp` | `BlendedDataset`、`build_blending_indices`、`build_sample_idx` |
| `megatron/core/datasets/gpt_dataset.py` | `_build_document_sample_shuffle_indices`、`_query_document_sample_shuffle_indices`、`_get_ltor_masks_and_position_ids` |
| `megatron/core/datasets/indexed_dataset.py` | `IndexedDataset.get`、`_IndexWriter`、四种 `_BinReader`、`DType.optimal_dtype` |
| `megatron/core/datasets/blended_megatron_dataset_builder.py` | 每个来源建多少样本 |
| `megatron/core/packed_seq_params.py`、`megatron/training/datasets/sft_dataset.py` | `cu_seqlens` 与贪心打包 |
| `megatron/training/datasets/data_samplers.py` | `MegatronPretrainingSampler`、`build_pretraining_data_loader` |
| `megatron/training/state.py`、`training.py` | `TrainState.consumed_train_samples`、多阶段混合、`dummy_train_step` |
| `tools/preprocess_data.py`、`tools/merge_datasets.py` | 离线 tokenize 与合并 |
| **torchtitan v0.5.0** | |
| `torchtitan/components/data/loader.py` | `GrainDataLoader`：三个键、三项检查、预取 |
| `torchtitan/components/data/dataset.py`、`packing.py`、`sources.py` | 切片与混合、两种打包、数据源 |
| `torchtitan/models/common/attention/attention.py` | `get_document_mask_mod`：由 position id 推出文档边界 |
| **DeepSpeed 0.20.4** | |
| `deepspeed/runtime/data_pipeline/data_sampling/data_sampler.py` | `DeepSpeedDataSampler`：唯一带状态的采样器 |

Table: 本篇涉及的源码位置

### 3. 配套代码

[`ai-learning-labs/large-scale-training/`](https://github.com/arganzheng/ai-learning-labs/tree/main/large-scale-training) 里的 `10_data_chain.py` 用 Megatron 的数据类跑出全篇样本 61 的每一个数；`10_stab_toys.py` 的 `resume` 与 `packing` 是两种恢复方式和打包利用率。都能在 CPU 上跑。

配置算对了，跑满了，坏了能恢复，数值不跑飞，数据接得上。剩下的问题是：任务跑一个月，谁在看着它？凌晨三点 step 时间从 12 秒变成 40 秒，十分钟内怎样找到原因，见[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)。

## 十、自测

1. 样本 61 的 `sample_index[10] = (7, 6)`、`[11] = (8, 2)`。为什么一段是 9 个 token 而不是 8 个？下一段从哪里开始？

   <details markdown="1"><summary>答案</summary>

   行长是 8，标签要比输入错后一位，所以多取 1 个。文档 2 有 12 个 token，从第 6 个起取 6 个；文档 0 取第 0 到 2 个，共 3 个。下一段从 (8, 2) 开始，两段共用这一个 token：它是前一段最后一个标签，也是后一段第一个输入。

   </details>

2. 三个来源权重 0.5、0.3、0.2，已经各取了 31、18、12 个。样本 61 给谁？

   <details markdown="1"><summary>答案</summary>

   应得 61 × 0.5 = 30.5、61 × 0.3 = 18.3、61 × 0.2 = 12.2，欠账是 -0.5、0.3、0.2。给第二个来源。

   </details>

3. 为什么位置要记「训练已用掉的样本数」，不能记「加载器已产出的样本数」？

   <details markdown="1"><summary>答案</summary>

   worker 会提前做好几个 batch 放在队列里。任务被杀时它们没有被训练过。按「已产出」记，恢复后会从队列之后开始，中间这几个就漏了。

   </details>

4. 从 checkpoint 恢复时，DP 数从 4 变成 8。Megatron 和 torchtitan 各会怎样？

   <details markdown="1"><summary>答案</summary>

   Megatron 能接上：位置是全局样本序列上的整数，只是每个 rank 分到的变少，global batch 不变时每步的 8 个样本相同。torchtitan 加载时报错：它存的是每个 rank 在自己切片里读到第几篇，DP 数变了，切片的边界就变了。

   </details>

5. 恢复训练时有人重新预处理了语料，路径没变。会报错吗？怎样能发现？

   <details markdown="1"><summary>答案</summary>

   不会报错。缓存的文件名由路径和配置算出，不看数据内容；同一个样本号已经指向另一批 token。只比样本号也发现不了，要抽几行比 token 的哈希，或者给数据文件记版本号和校验和，开训与恢复时都核对。

   </details>

6. 64 卡训练从 `s3://` 读数据，网络流量很高，step 之间却仍有空隙。先查什么？

   <details markdown="1"><summary>答案</summary>

   查读放大。训练只需要约 2 MB/s；`_S3BinReader` 每篇文档取回一整块 256 MiB，打乱后几乎每次都落空。先把文件拷到本地盘，或者改走 `msc://`。加 worker 只会让无用的流量更大。

   </details>

[^q0]: 样本号先按权重选出来源，再查 `shuffle_index`、`sample_index`、`document_index` 得到是哪几篇文档的哪一段，用起始字节加偏移从 `.bin` 读出 token，错开一位成为输入与标签，最后按 rank 切片送上 GPU。每一步都由种子和配置决定。详见[第二章](#二从样本号到文档)到[第五章](#五分给每个-rank送上-gpu)。
[^q1]: 存「训练已用掉的样本数」，步末才加，预取未用的不算。Megatron 存一个全局整数，恢复、换 DP 数、跳过都只是改它；torchtitan 按 DP rank 存迭代器状态，换 DP 数会报错。两家都不检查种子、混合比例和数据文件是否被换过。详见[第六章](#六怎样精确恢复)。
[^q2]: 训练需要的带宽只有几 MB/s，慢的原因是读放大或并发不够。先看取数据的时间占比和预取队列，再加 worker、加预取；从对象存储整块读的，先把文件拷到本地。详见[第七章](#七吞吐与读放大)。
