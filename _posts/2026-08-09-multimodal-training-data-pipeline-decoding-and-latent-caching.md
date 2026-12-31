---
layout: post
series: multimodal-training-infra
title: "多模态与生成模型训练（02）：数据管线——解码、预处理与预先算好的 latent"
subtitle: "Data Pipeline: Decoding, Preprocessing and Precomputed Latents"
date: 2026-08-09
tags: [Multimodal, VLM, Diffusion, DiT, Video Generation, Training, torchtitan, Megatron, AI, AI-Infra]
catalog: true
updated: 2026-12-30
---

> **更新 @2026-12-30**：本文引用 torchtitan v0.5.0、Megatron-Bridge v0.8.0（锁定 Energon 7.4.1）与 diffusers v0.44.0。Megatron-Bridge 的独立仓库在 2026-12-21 转为只读，v0.8.0 是最后一个版本，后续开发并入 [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)。带着它的 Megatron-LM 正式版还没有发布，FLUX 与 Wan 的代码也还没搬过去，所以本文仍用 v0.8.0。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)把一步训练拆成数据、冻结编码、主干三段。这一篇讲第一段：一个样本从对象存储到 GPU，路上经过哪些处理、每一步放在哪。

LLM 训练的这一段几乎为零：文本在离线阶段分好词，写成 `.bin` / `.idx`，训练时按下标读出一串整数，一条 4096-token 的序列 16 KiB。多模态训练读进来的是一张 JPEG 或一段 mp4，要解码、缩放、裁剪，还要过冻结的文本编码器和 VAE 才变成 DiT 能吃的张量。VLM 的图文样本不过 VAE，却要把图切成 patch、和对话拼成一条序列。以 torchtitan 训 FLUX.1-dev 的默认配置（256² 图，T5 文本 512 个 token）为例，同一个样本在路上换了四次样子：

| 在哪 | 样子 | 每样本字节 |
|---|---|---:|
| 对象存储里的 WebDataset 分片 | 一张 JPEG + 一行 caption | 约 105 KiB |
| 数据加载器交出来的 | float32 图像 $$[3, 256, 256]$$ + 两串 token | 约 773 KiB |
| 训练步在卡上算出来的 | latent $$[16, 32, 32]$$ + T5 嵌入 $$[512, 4096]$$ + CLIP 池化向量 | 约 4.03 MiB |
| 预先算好存盘的 | 同上一行 | 约 4.03 MiB |

Table: torchtitan 默认配置下一个 FLUX 训练样本在路上的四种样子

最后两行的字节一样，差别在算的时机：每步现算，还是训练前算一遍存起来。本文要回答的核心问题是：

> **torchtitan 默认 256² 训练 FLUX 时，把 VAE latent 与 T5 文本嵌入预先算好存起来，每样本的存储从多少变成多少？省下的是算力还是显存？哪些数据增强会因此做不了？[^q0] VLM 的图文样本为什么通常不预先算？[^q1] 视频的解码放 CPU 还是 GPU，数据加载进程要几个？[^q2] 断点续训时数据加载器要存什么，为什么不能像 LLM 那样只存一个整数？[^q3]**

> **LLM 的预处理全在离线做完，训练时只读整数；多模态的数据管线要决定解码、缩放、编码这几步各放在离线、CPU 还是 GPU 上。放得越靠前，训练时越省，存储越贵，能每轮重新随机的东西越少。**

## 一、总览

本文跟着**一个样本从存储到 GPU 的路径**走。前半段是读：样本怎样存、在哪解码和预处理、要几个进程去做。后半段是冻结编码：要不要预先算好，看省下什么、多存什么、丢掉什么。最后是这条路径中断之后怎样接上。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：本篇主线：一个样本从存储到 GPU 的路径，每一站放在哪、代价多少
flowchart TB
    subgraph G1["样本从存储读到训练进程（第二至四章）"]
        direction TB
        C2["<b>样本怎样存（第二章）</b><br/>• WebDataset：tar 里同名前缀的几个文件<br/>• 图像生成、视频生成、图文对话：三类样本各装什么<br/>• torchtitan 按窗口打乱，Energon 靠索引分给 worker"]
        C3["<b>解码与预处理放在哪（第三章）</b><br/>• 生成图像：CPU 上缩放、随机裁剪<br/>• 图文样本：处理器切成 patch，1024² 一张 24 MiB<br/>• 视频：CPU、GPU（NVDEC）还是离线"]
        C4["<b>要几个进程，哪些卡去读（第四章）</b><br/>• W ≥ B·t_cpu / t_step，不够时 GPU 周期性空等<br/>• TP、CP 组里各读一遍，内存先成为上限"]
        C2 -- "读出来的是压缩字节" --> C3
        C3 -- "每样本多少 CPU 时间和内存" --> C4
    end
    subgraph G2["冻结编码：每步现算还是预先算好（第五至七章）"]
        direction TB
        C5["<b>能省下什么（第五章）</b><br/>• torchtitan 每步现算，Wan 离线算好写成分片<br/>• 显存和每步时间总能省<br/>• 算力只在数据用一遍以上时才省"]
        C6["<b>要多存多少（第六章）</b><br/>• 生成图像：文本嵌入是 latent 的 128 倍<br/>• 视频：latent 占大头，比像素小 19 倍<br/>• 图文样本：视觉特征一张 32 MiB，比像素大"]
        C7["<b>会固定哪些随机量，最后怎样选（第七章）</b><br/>• 裁剪、VAE 采样、CFG 置空被固定，各有补救<br/>• 三笔账合起来：三类样本各选哪一种"]
        C5 -- "省下的，要拿存储来换" --> C6
        C6 -- "存下来的是固定值" --> C7
    end
    C8["<b>断点续训的数据状态（第八章）</b><br/>• LLM 存一个整数，这里要存每个 worker 的位置<br/>• torchtitan 重放窗口，Energon 按键重读缓冲<br/>• 换 DP 大小：Energon 可以离线重分"]
    C9["<b>三个框架的对照（第九章）</b><br/>• torchtitan、Megatron-Bridge、diffusers"]
    G1 -- "像素到了卡上，编码由谁算" --> G2
    G2 -- "管线定了，中断后怎样接上" --> C8
    C8 -- "各框架怎样选" --> C9
    classDef read fill:#e3f2fd,stroke:#1565c0;
    classDef enc fill:#fff3e0,stroke:#b45309;
    classDef keep fill:#e8f5e9,stroke:#2e7d32;
    classDef cmp fill:#f5f5f5,stroke:#616161;
    class C2,C3,C4 read;
    class C5,C6,C7 enc;
    class C8 keep;
    class C9 cmp;
```

**说明**：

- **样本怎样存**：WebDataset 的 tar 分片、Energon 的索引，以及图文样本在分片里的样子（[第二章](#二样本怎样存webdataset-分片与-energon)）。
- **解码与预处理放在哪**：三类样本各自在 CPU、GPU 还是离线做（[第三章](#三解码与预处理放在-cpu-还是-gpu)）。
- **要几个进程，哪些卡去读**：把每样本的 CPU 时间换算成进程数，再看并行组里的重复读取（[第四章](#四数据加载进程要几个哪些卡去读)）。
- **能省下什么**：每步在训练卡上现算与离线算好写成分片，两种做法的比较（[第五章](#五编码每步现算还是预先算好能省下什么)）。
- **要多存多少**：三类样本每样本要存多少字节、训练时要读多快（[第六章](#六预先算好要多存多少)）。
- **会固定哪些随机量，最后怎样选**：预先算好之后每轮还能随机什么，再把三笔账合起来（[第七章](#七预先算好会固定哪些随机量三类样本怎样选)）。
- **断点续训的数据状态**：checkpoint 里的数据状态，以及中断后怎样接上（[第八章](#八断点续训的数据状态)）。
- **三个框架的对照**：存储格式、解码、编码、置空、数据状态的对照表（[第九章](#九三个框架的对照)）。

三类样本走的是同一条路，每一站的活不一样：

| 在哪一站 | 图像生成：FLUX，256² | 视频生成：Wan2.1，720p 81 帧 | 图文对话：Qwen3-VL，三张 1024² 图 |
|---|---|---|---|
| 分片里装什么 | 一张 JPEG、一行 caption | 离线算好的 latent 与文本嵌入 | 几张图、一段多轮对话 |
| 数据加载进程做什么 | 解码、缩放、随机裁剪、分词 | 读张量、切 patch、补零 | 解码、缩放、切 patch、套对话模板、分词 |
| 交给训练步的最大一项 | 图像 768 KiB | latent 9.23 MiB | patch 张量 72 MiB |
| 冻结编码在哪算 | 训练步里现算（T5、CLIP、VAE） | 训练前离线算 | 没有单独一段：ViT 是模型的一部分 |

Table: 三类训练样本在数据管线里的差别

前两类样本经手的东西如下图，图文样本的在第三章画。左边是 torchtitan 训 FLUX（每步现算编码），右边是 Megatron-Bridge 训 Wan2.1（离线算好）：

![一个样本在两种管线里的字段与大小](/img/in-post/multimodal-training-data-pipeline-decoding-and-latent-caching-sample-fields.svg)

**说明**：

1. **左边最大的一项在第三个框里**：T5 嵌入 $$[512, 4096]$$ bf16 是 4 MiB，比原图（约 105 KiB）大 39 倍，比 latent（32 KiB）大 128 倍。它每步在训练卡上现算，用完就丢。
2. **右边最大的一项在第一个框里**：81 帧 720p 解码、转成 fp16 后 427 MiB，只在离线脚本里存在一次；写进分片的 latent 9.23 MiB、文本嵌入 1.77 MiB（盘上只存 226 个位置，训练时补到 512 个 token，内存中是 4 MiB）。视频的预先算好把每样本从几百 MiB 压到 11 MiB，图像的预先算好把每样本从 105 KiB 胀到 4 MiB。
3. **右边第三个框比第二个大**：`WanTaskEncoder` 读出 226 个 token 的文本嵌入后又补零到 512 个，这一步在数据加载进程里做，不占磁盘，占内存。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 样本怎样存 | LLM 训练里的数据<br/>WebDataset 的 tar 分片<br/>torchtitan 的流式读与窗口打乱<br/>Energon 的索引与按样本区间分 worker<br/>图文对话样本在分片里的样子 |
| 三 | 解码与预处理放在哪 | torchtitan 的 `_process_cc12m_image`<br/>一个样本在数据加载器里的字节<br/>图文样本怎样切成 patch<br/>视频解码后的大小与三种放法 |
| 四 | 要几个进程，哪些卡去读 | $$W \ge B \cdot t_\text{cpu} / t_\text{step}$$<br/>torchtitan 的一个后台线程够不够<br/>TP、CP 组里的重复读取与内存<br/>怎样量出 $$t_\text{cpu}$$ |
| 五 | 能省下什么 | torchtitan 的 `preprocess_data`<br/>`prepare_dataset_wan.py`<br/>diffusers 的两种缓存<br/>省下的显存、时间与算力 |
| 六 | 要多存多少 | 图像、视频、图文样本的每样本字节<br/>文本嵌入怎样少存<br/>训练时的读带宽 |
| 七 | 会固定哪些随机量，怎样选 | 现算时每步变的随机量<br/>随机增强的四种做法<br/>空文本的嵌入<br/>缓存什么时候作废<br/>三类样本各怎样选 |
| 八 | 断点续训的数据状态 | LLM 的整数位置<br/>torchtitan 的窗口重放<br/>Energon 的位置与缓冲区样本键<br/>换 DP 大小<br/>恢复代价 |
| 九 | 三个框架的对照 | 存储格式、解码、编码、置空、数据状态 |
| 十 | 本文小结 |  |
| 十一 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、样本怎样存：WebDataset 分片与 Energon

> **为什么多模态数据不能像 LLM 那样存成按下标随机读的 `.bin` / `.idx`？[^q4]**

### 1. LLM 训练里的数据：离线分词后的整数

[《训练数据管线》](/training-data-pipeline-sample-to-token.html#二从样本号到文档)讲过 Megatron 的做法，这里只复述最小集：

- 文本离线分词一次，所有 token 首尾相接写进一个 `.bin`，`.idx` 记每篇文档的起点；
- 训练时由一个整数 `consumed_train_samples` 加上预先算好的打乱下标，直接算出这一步该读 `.bin` 的哪一段；
- 每个 token 定长（2 或 4 字节），任何位置都能 `seek` 过去，所以「读到哪」就是一个整数。

多模态样本做不到这三条：一张图压缩后几十到几百 KiB，长短不一；一个样本由几个文件组成（图、caption、元数据）；而图像本身是压缩格式，不能按字节偏移取出其中一部分。业界的通用格式是 WebDataset。

### 2. WebDataset：一个样本是 tar 里同名的几个文件

WebDataset 把数据集切成许多 tar 文件（分片，shard），一个样本 = 分片里文件名前缀相同的几个文件。torchtitan 默认用的 `pixparse/cc12m-wds` 是这样的：

| 项 | 值 |
|---|---:|
| 分片数 | 2176 |
| 样本数 | 10,968,539 |
| 每分片样本数 | 约 5041 |
| 每分片大小 | 约 518 MiB |
| 每样本字节（JPEG + caption + 元数据） | 约 105 KiB |
| 全集 | 约 1.07 TiB |

Table: cc12m-wds 的分片与样本（样本数、分片数取自数据卡，大小按前 996 个分片的平均推算）

数据卡写明下载时把短边大于 512 的图缩到短边 512，所以这里的图大多是 512 × 600 上下。一个分片在磁盘上的样子，以及 Energon 给它建的索引：

![WebDataset 分片的字节布局与 Energon 的索引](/img/in-post/multimodal-training-data-pipeline-decoding-and-latent-caching-shard-index.svg)

**说明**：

1. **tar 里每个文件前面有一个 512 字节的头**，文件内容补齐到 512 的倍数。同一个样本的 `.jpg`、`.txt`、`.json` 挨在一起，读到下一个前缀就知道上一个样本结束了。
2. **没有索引时只能从头顺序读**：想读第 3000 个样本，要先把前 2999 个样本的字节读过去。顺序读对对象存储最友好（一个分片一次大块读取），代价是不能随机访问。
3. **Energon 给每个 tar 配一个 `.tar.idx`**，里面是每个样本起点的字节偏移；`.nv-meta/` 目录里有每个分片的样本数（`.info.json`）、训练 / 验证 / 测试的切分（`split.yaml`）和样本类型（`dataset.yaml`）。有了偏移，读第 $$k$$ 个样本就是一次 `seek`。第八章的断点续训靠的就是它。

### 3. torchtitan：按 rank 分分片，流式读出后按窗口打乱

torchtitan 的数据加载器建在 [Grain](https://github.com/google/grain) 上。Grain 是 Google 的数据加载库，把读取、打乱、处理、组 batch 写成一串首尾相接的迭代器。FLUX 用哪份数据、怎样处理，写在一份配置里：

```python title="torchtitan/models/flux/data.py：cc12m-wds 的配置（v0.5.0，节选）"
    "cc12m-wds": SingleDatasetConfig(
        # !ref streaming +3
        source=HuggingFaceStreamingSource.Config(
            path="pixparse/cc12m-wds",
            split="train",
        ),
        processor=FluxSampleProcessor.Config(
            data_processor=_cc12m_wds_data_processor,
            prompt_dropout_prob=0.447,
        ),
        post_filters=(lambda sample: sample is not None,),
    ),
```

`prompt_dropout_prob=0.447` 是按 44.7% 的概率把文本换成空文本，用途在[第七章](#七预先算好会固定哪些随机量三类样本怎样选)讲。`HuggingFaceStreamingSource` 先按 rank 分好数据，再交给下面这段代码串起打乱与处理：

```python title="torchtitan/components/data/dataset.py：SingleDatasetConfig._build_iter_dataset（v0.5.0，节选）"
        if dataset_iteration_policy.shuffle:
            # !ref window +4
            dataset = grain.experimental.WindowShuffleIterDataset(
                dataset,
                window_size=dataset_iteration_policy.streaming_shuffle_buffer_size,
                seed=dataset_iteration_policy.seed,
            )
        ...
        if self.processor is not None:
            # !ref rmap +3
            dataset = dataset.random_map(
                self.processor.build(context=context),
                seed=dataset_iteration_policy.seed + dataset_iteration_policy.dp_rank,
            )
        for filter_fn in self.post_filters:
            dataset = dataset.filter(filter_fn)
        return dataset
```

**说明**：

1. **[流式读](#streaming)**：不下载整个数据集，边读边处理。一个样本读出来是一个 dict：`jpg` 已解成 `PIL.Image`，`txt` 是字符串。
2. **按 DP rank 分分片**：`HuggingFaceStreamingSource` 里调用 `split_dataset_by_node`。2176 个分片能被 DP 大小整除时（8、16、32、64 都行），每个 rank 拿到不重叠的 $$2176 / \text{dp}$$ 个分片。
3. **[按窗口打乱](#window)**：读满一个窗口的样本，窗口内打乱，全部交出后再读下一个窗口。打乱默认开着，窗口默认 1000 个样本，`flux_dev` 配方设成 128。
4. **[处理一个样本](#rmap)**：`random_map` 给每个样本一个随机数发生器，裁剪与置空都用它。它的种子是 42 加 DP rank，第八章会用到这一点。

**窗口打乱只在局部混合**。128 个样本是 4 个 batch（每卡每步 32 个），而一个分片约 5041 个样本：相邻 4 个 batch 的图仍来自同一个分片。cc12m 是网页抓取数据，同一分片里的样本来源相近时，单个 rank 的 batch 会偏；各 rank 读的是不同分片，合起来的全局 batch 混得更开一些。

**窗口里放的是解码后的图**。JPEG 在流式读取时就解码了，一张 683 × 512 的图约 1 MiB，128 个约 128 MiB，1000 个约 1 GiB，每个 rank 各一份。

### 4. Energon：给每个 tar 建索引，按样本区间分给 worker

Megatron-Bridge 的 Wan、FLUX 配方与 Qwen-VL 的 Energon 配方用 Megatron-Energon 读数据（Megatron-Bridge v0.8.0 的锁文件钉在 Energon 7.4.1）。拿到一个目录后，先跑一次 `energon prepare` 生成上图里的 `.tar.idx` 与 `.nv-meta/`。下面会用到三个词：

- **slice**：一段连续的样本区间，是一个 worker 打开、顺序读的单位；
- **shuffle 缓冲**：读出来的样本先放进一个固定大小的池子，每次随机取走一个、再补进一个，靠它把顺序打散；
- **task encoder**：用户写的一个类，规定一个样本怎样处理（`encode_sample`）、几个样本怎样合成一个 batch。Wan 与 Qwen3-VL 的处理逻辑都写在各自的 task encoder 里。

训练时 Energon 这样把数据分下去：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Energon 把样本分给各个 worker 并读出的路径
flowchart TB
    A["<b>全局样本区间</b><br/>• 按 .info.json 的样本数把所有分片首尾相接<br/>• 例：10,968,539 个样本"]
    B["<b>平均分给全局 worker</b><br/>• 全局 worker 数 = 每 rank 的 num_workers × DP 大小<br/>• 每个 worker 拿到一段连续的样本区间"]
    C["<b>区间切成 slice 并打乱</b><br/>• slice 的顺序用 worker 自己的 RNG 打乱<br/>• 同时打开 16 个 slice，每次随机挑一个读下一个样本"]
    D["<b>按 .tar.idx 的偏移读样本</b><br/>• 进 shuffle 缓冲（Wan 配方 100 个）<br/>• 从缓冲里随机取一个"]
    E["<b>task encoder 的 encode_sample</b><br/>• Wan：patchify、文本补到 512 个 token<br/>• 进打包缓冲（Wan 配方 200 个）"]
    F["<b>batch</b><br/>• 打包成一条序列交给训练步"]
    A -- "切分" --> B
    B -- "每个 worker 各自" --> C
    C -- "读出原始字节" --> D
    D -- "解码后的 dict" --> E
    E -- "凑够一条序列" --> F
```

**说明**：

1. **分的单位是样本区间，不是分片**：一个分片可以被切给两个 worker，所以 worker 数不必整除分片数（下图上半）。源码注释说明了一个设计：把 rank 数除以 $$N$$、每 rank 的 worker 数乘以 $$N$$，全局 worker 数不变，切分就不变（下图下半）。
2. **打乱分三层**：slice 的顺序随机；训练时每个 worker 同时打开 16 个 slice（`parallel_shard_iters` 的默认值），每次按 slice 大小加权随机挑一个读出下一个样本，几个 slice 交错着读；读出的样本再过一个 shuffle 缓冲。Megatron-Bridge 的扩散数据模块把 shuffle 缓冲设成 100、`max_samples_per_sequence=None`（不再把分片切成更小的 slice）。
3. **缓冲区越大，打得越散，恢复越贵**：缓冲区里的样本是读出来还没交出去的，第八章会看到它们要进 checkpoint。把几个样本拼成一条序列（打包）在[《变长样本》](/variable-length-samples-bucketing-and-packing.html)讲。

用 12 个样本、3 个分片、4 个 worker 走一遍：

![Energon 怎样把样本分给 worker，换 DP 大小之后怎样重新归组](/img/in-post/multimodal-training-data-pipeline-decoding-and-latent-caching-energon-split.svg)

### 5. 图文对话样本：几张图加一段对话

VLM 的一个样本是一段多轮对话，里面插着几张图，图的数量不固定。Megatron-Bridge 给 Qwen3-VL 准备数据的示例脚本把它写成两个字段：

```python title="examples/models/qwen/qwen3_vl/prepare_mantis_energon.py：写一个图文样本（v0.8.0，节选）"
conversation = [dict(turn) for turn in row["conversation"]]
# !ref count +3
placeholders = sum(turn["content"].count("<image>") for turn in conversation)
if placeholders != len(images):
    ...  # 打一条 warning，跳过这个样本
    continue
writers[split].write(
    {
        "__key__": key,
        # !ref fields +1
        "jpgs": pickle.dumps(images),
        "json": json.dumps(conversation).encode(),
    }
)
```

**说明**：

1. **[两个字段](#fields)**：`.jpgs` 是一个列表，装着这段对话的所有图，每张仍是压缩过的原始字节；`.json` 是对话。图的数量不固定，所以打成一个列表，不能像 cc12m 那样一个样本一个 `.jpg`。
2. **[占位符要和图数对上](#count)**：对话里每个 `<image>` 对应列表里的一张图。数目不等的样本在写分片时就丢掉，否则训练时图会填错位置。
3. **索引照旧**：写完后同样跑 `energon prepare` 的那一步，再写一份 `dataset.yaml`，说明 `jpgs` 是图、`json` 是对话。

**shuffle 缓冲里放的是解码后的图**。Energon 读出一个样本就解码，默认解成 float32（`torchrgb`），一张 1024² 的图 12 MiB。三张图的样本 36 MiB，缓冲 100 个，一个 worker 就要约 3.5 GiB。Qwen3-VL 的 Energon 配方默认就是 100 个。图大、图多时有两个办法，Megatron-Bridge 的一份 Qwen3.5 配方两个都用了：

- 把缓冲改小（它用 16 个）；
- 让 Energon 解成 uint8 的 PIL 图像（`image_decode_spec` 设成 `pilrgb`），每张 3 MiB，小到四分之一。

### 6. 小结

- WebDataset 用 tar 分片存样本，顺序读快、不能随机访问；Energon 用 `.tar.idx` 补上了按样本偏移随机访问。
- torchtitan 按 DP rank 分分片，流式读出后在 128 个样本的窗口内打乱；Energon 把全局样本区间平均分给所有 worker，slice 顺序、16 个 slice 交错读、shuffle 缓冲三层打乱。
- 图文对话样本是一个图像列表加一段对话，占位符数要等于图数；解码后的图放在 shuffle 缓冲里，是内存的大头。

## 三、解码与预处理放在 CPU 还是 GPU

### 1. torchtitan 的图像预处理：丢弃、缩放、随机裁剪

第二章的 `random_map` 对每个样本调用 `FluxSampleProcessor`，图像部分是下面这个函数：

```python title="torchtitan/models/flux/data.py：_process_cc12m_image（v0.5.0，节选）"
def _process_cc12m_image(
    img: PIL.Image.Image,
    output_size: int = 256,
    *,
    rng: np.random.Generator,
) -> torch.Tensor | None:
    width, height = img.size
    # !ref drop +1
    if width < output_size or height < output_size:
        return None

    if width >= height:
        # !ref resize +2
        new_width, new_height = math.ceil(output_size / height * width), output_size
        img = img.resize((new_width, new_height))
        # !ref crop +1
        left = int(rng.integers(0, new_width - output_size + 1))
        resized_img = img.crop((left, 0, left + output_size, output_size))
    else:
        ...  # 竖图：宽缩到 256，在高方向随机裁

    if resized_img.mode != "RGB":
        resized_img = resized_img.convert("RGB")
    # !ref tofloat +2
    np_img = np.array(resized_img).transpose((2, 0, 1))
    tensor_img = torch.tensor(np_img).float() / 255.0 * 2.0 - 1.0
    return tensor_img
```

拿一张 683 × 512 的横图走一遍（裁掉的构图与分桶的取舍在[《变长样本》](/variable-length-samples-bucketing-and-packing.html)）：

1. [丢弃](#drop)：宽高都不小于 256，留下。短边小于 256 的图直接返回 `None`，`FluxSampleProcessor` 打一条 warning，后面的 `filter` 把它去掉，这一个样本的读取与 JPEG 解码白做了；
2. [缩放](#resize)：短边 512 → 256，长边 $$\lceil 256 / 512 \times 683 \rceil = 342$$，得到 342 × 256；
3. [随机裁剪](#crop)：左边界在 $$[0, 86]$$ 里均匀取一个整数，裁出 256 × 256。同一张图下一轮再读到，裁的位置不同——这是现算管线自带的数据增强；
4. [转成张量](#tofloat)：HWC 转 CHW，归一化到 $$[-1, 1]$$，dtype 是 **float32**。

T5 与 CLIP 的分词也在这一步：`FluxTokenizer` 用 `transformers` 的 `T5Tokenizer` 与 `CLIPTokenizer`（transformers 5 里这两个类由 Rust 的 `tokenizers` 实现），补齐到 512 与 77 个 token。

### 2. 一个样本在数据加载器里的字节

| 阶段 | 形状与 dtype | 字节 |
|---|---|---:|
| 读出的 JPEG | 683 × 512，压缩 | 约 100 KiB |
| 解码后的 RGB | $$[512, 683, 3]$$ uint8 | 1.0 MiB |
| 缩放后 | $$[256, 342, 3]$$ uint8 | 256 KiB |
| 裁剪、转 float 后交给训练步 | $$[3, 256, 256]$$ float32 | 768 KiB |
| T5 token | $$[1, 512]$$ int64 | 4 KiB |
| CLIP token | $$[1, 77]$$ int64 | 616 B |

Table: 一个 cc12m 样本在 torchtitan 数据加载器里的大小

**说明**：

- 交给训练步的图像是 float32，比 uint8 大 4 倍。每卡每步 32 个样本，就是 24 MiB 要从 CPU 拷到 GPU；torchtitan 没有给图像用固定内存，拷贝走可分页内存。256² 时这点量无所谓，换成视频就不是了（下一节）。
- CPU 上最贵的是 JPEG 解码与缩放，字节最多的是 float32 的输出。在 GPU 上解码（nvJPEG）能把这两样都挪走，但 torchtitan 没有这么做：256² 训练里一步的 GPU 时间有几秒（第四章），CPU 的这点活盖得住。

### 3. 图文样本：处理器把图切成 patch

Qwen3-VL 的数据加载进程不裁剪，也不丢小图，而是把图和对话一起交给 Hugging Face 的处理器（processor）。用一张 64 × 128 的小图看它的输入和输出（省略了把太小的图放大的一步，也省略了对话模板里的特殊 token）：

![一条图文样本的三种样子：磁盘上的图与对话、切成 patch 的图、展开占位符后的 token 与 label](/img/in-post/multimodal-training-data-pipeline-decoding-and-latent-caching-vlm-sample.svg)

处理器做三件事：

1. **缩放**：宽高都取 32 的倍数，总像素落在一个区间里。规则和例子在[《变长样本》](/variable-length-samples-bucketing-and-packing.html)；
2. **切 patch**：每 16 × 16 像素一个 patch，展平成一行 1,536 个 float32。1,536 = 3 个通道 × 2 帧 × 16 × 16，静态图在时间方向复制成两帧，和视频共用一套权重；
3. **展开占位符**：每 2 × 2 个 patch 对应一个图像 token，对话里的 `<image>` 换成相应个数的图像 token。

训练用的 label 在这一步也定好了：

```python title="src/megatron/bridge/models/qwen_vl/data/collate_fn.py：_prepare_qwen_vl_sequence（v0.8.0，节选）"
    # !ref proc +3
    sample_batch = {
        key: value.contiguous() if isinstance(value, torch.Tensor) else value
        for key, value in processor(**processor_kwargs).items()
    }
    input_ids = sample_batch["input_ids"][0]
    ...
    # !ref mask
    loss_mask = build_assistant_loss_mask(example, input_ids, processor, skipped_tokens, ...)
    # !ref shift
    labels = torch.cat([input_ids[1:], input_ids.new_full((1,), IGNORE_INDEX)])
```

**说明**：

1. **[处理器](#proc)** 的输入是套过对话模板的文本和图像列表，输出 `input_ids`、`pixel_values`（切好的 patch）和 `image_grid_thw`（每张图的 patch 网格是几乘几）。
2. **[只训练回答](#mask)**：`loss_mask` 只在 assistant 的回答上是 1，系统提示、用户问题和图像 token 都不算 loss。
3. **[label 左移一位](#shift)**：每个位置预测下一个 token，掩码为 0 的位置填 −100。

一张 1024² 的图在这条路上的大小：

| 阶段 | 形状与 dtype | 字节 |
|---|---|---:|
| 解码后的 RGB | $$[1024, 1024, 3]$$ uint8 | 3 MiB |
| Energon 默认解码的结果 | $$[3, 1024, 1024]$$ float32 | 12 MiB |
| `pixel_values` | $$[4096, 1536]$$ float32 | 24 MiB |
| 图像 token | 1,024 个 int64 | 8 KiB |

Table: 一张 1024² 图在 Qwen3-VL 数据加载进程里的大小

**`pixel_values` 是 RGB 图的 8 倍**：float32 占 4 倍，时间方向复制占 2 倍。三张图的样本 72 MiB，从处理器出来一直留到拷进 GPU。Megatron-Bridge 的 `QwenVLTaskEncoder` 默认把一张图限制在约 100 万像素（`max_pixels=1003520`），1024² 会先缩到 992²，变成 22.5 MiB。

### 4. 视频：一段 81 帧 720p 解码后 214 MiB

一段 5 秒、16 fps、1280 × 720 的视频是 81 帧。mp4 里是 H.264 / H.265 压缩流，几 MiB；解码之后：

$$
81 \times 720 \times 1280 \times 3 = 223{,}948{,}800 \text{ 字节} \approx 224 \text{ MB} = 213.6 \text{ MiB（uint8）}
$$

Megatron-Bridge 的 `prepare_dataset_wan.py` 用 OpenCV 逐帧读，每帧缩放后立刻转 float32（`frame.astype(np.float32) / 255.0`），整段叠起来再转成 fp16：

| 阶段 | 形状与 dtype | 字节 |
|---|---|---:|
| 解码后 | $$[81, 720, 1280, 3]$$ uint8 | 213.6 MiB |
| 逐帧转 float32 后叠起来 | $$[81, 720, 1280, 3]$$ float32 | 854 MiB |
| 转成 VAE 的输入 | $$[1, 3, 81, 720, 1280]$$ fp16 | 427 MiB |
| VAE 编码后 | $$[16, 21, 90, 160]$$ fp16 | 9.23 MiB |

Table: 一段 81 帧 720p 视频在 prepare_dataset_wan.py 里的大小

VAE 在时间上压 4 倍（$$(81 - 1)/4 + 1 = 21$$ 个 latent 帧）、空间上压 8 倍、通道 3 → 16，所以 latent 是解码后 uint8 的 4.3%。

### 5. 视频解码的三种放法

| 放法 | 怎样做 | 解决什么 | 不解决什么 |
|---|---|---|---|
| **方案一：CPU 上解码** | 数据加载进程用 FFmpeg 系的库（PyAV、OpenCV、torchcodec）解码、缩放，再拷到 GPU | GPU 不做解码，显存不多占<br/>实现简单，Energon 的 `av-decode` 依赖就是这条路 | 每个 worker 手里至少一段解码后的视频，uint8 214 MiB，转成 float32 是 854 MiB<br/>乘 worker 数、预取深度、每节点 8 个 rank，内存从 GiB 到百 GiB<br/>每样本经 PCIe 拷 214 MiB 以上 |
| **方案二：GPU 上解码** | 用 H100 的 7 个 NVDEC 硬件解码单元，帧直接解到显存，缩放也在 GPU 上做 | 省下 CPU 与 PCIe 拷贝<br/>NVDEC 与 SM 分开，解码不占训练的算力 | 解出的帧占显存，214 MiB 起<br/>只认它支持的编码与像素格式，来源杂的视频要先转码<br/>解码与训练同在一张卡，排障多一个变量 |
| **方案三：离线解码并编码** | 训练前跑一遍 `prepare_dataset_wan.py`：解码、缩放、VAE 编码、文本编码一次做完 | 训练时没有视频解码，也没有 VAE 编码（[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)估算一段约 1.9 s）<br/>每样本从 214 MiB 变成 11 MiB | 每轮重新裁剪、重新采样帧都做不了：脚本读整段视频、默认居中裁剪<br/>换 VAE 或分辨率要重跑 |

Table: 视频解码的三种放法（NVDEC 单元数取自 NVIDIA H100 架构白皮书）

方案二不用自己调 NVDEC：PyTorch 的 torchcodec（v1.0.0）与 NVIDIA 的 DALI（v2.5.0）都能把视频解到显存里。

按下面的顺序选：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：视频解码放在哪的判断顺序
flowchart TB
    Q1{"能离线做吗？"}
    Q2{"CPU 核数够吗？"}
    Q3{"内存放得下吗？"}
    P3["<b>方案三：离线解码并编码</b><br/>• 训练时只读 latent"]
    P1["<b>方案一：CPU 上解码</b><br/>• 实现最简单"]
    P2["<b>方案二：GPU 上解码（NVDEC）</b><br/>• 先确认编码格式 NVDEC 支持"]
    Q1 -- "是" --> P3
    Q1 -- "否" --> Q2
    Q2 -- "够" --> Q3
    Q2 -- "不够" --> P2
    Q3 -- "放得下" --> P1
    Q3 -- "放不下" --> P2
```

**说明**：

1. 「能离线做」= VAE 与文本编码器冻结，且不需要每轮重新裁剪、重新采样帧。放在最前面，是因为视频 DiT 的这两个编码器几乎总是冻结的：Wan2.1 的 VAE 与 UMT5 在训练里都不更新。
2. 「CPU 核数够」= 每 rank 的 worker 数乘上每节点的 rank 数，不超过可用核数。worker 数要几个，下一章算。
3. 「内存放得下」= 每个 worker 手里的解码后视频 × 预取深度 × worker 数 × 每节点读数据的 rank 数，不超过主机内存，下一章也会算。

### 6. 小结

- torchtitan 在 CPU 上做图像的丢弃、短边缩放、随机裁剪，交出 float32 的 $$[3, 256, 256]$$（768 KiB）。
- 图文样本由处理器切 patch、展开占位符，一张 1024² 图的 `pixel_values` 24 MiB，是 uint8 原图的 8 倍；只有回答的位置算 loss。
- 81 帧 720p 解码后 213.6 MiB（uint8），VAE 编码后 9.23 MiB；视频解码有 CPU、GPU（NVDEC）、离线三种放法，冻结编码器又不要每轮重新随机时选离线。

## 四、数据加载进程要几个，哪些卡去读

### 1. 生产与消费：W ≥ B·t_cpu / t_step

PyTorch 的 `DataLoader` 开 $$W$$ 个 worker 进程时，每个 worker 轮流负责整个 batch：worker 0 做第 0、W、2W… 个 batch，worker 1 做第 1、W+1… 个，各自最多预取 `prefetch_factor`（默认 2）个。记：

| 符号 | 含义 |
|---|---|
| $$B$$ | 每 rank 每步的样本数（local batch size） |
| $$t_\text{cpu}$$ | 一个样本在 worker 里的 CPU 时间（读、解码、缩放、裁剪、分词） |
| $$T_b = B \cdot t_\text{cpu}$$ | 一个 worker 做完一个 batch 的时间 |
| $$t_\text{step}$$ | 训练一步的 GPU 时间 |
| $$W$$ | 每 rank 的 worker 数 |

Table: 数据加载进程数的记账符号

$$W$$ 个 worker 每秒产出 $$W / T_b$$ 个 batch，训练每秒吃掉 $$1 / t_\text{step}$$ 个。不想让 GPU 等数据，要：

$$
W \ge \frac{B \cdot t_\text{cpu}}{t_\text{step}}
$$

不满足时，GPU 的利用率不是均匀地掉，而是**周期性掉底**。取 $$T_b = 3\,t_\text{step}$$ 的例子：

![数据加载进程不够时 GPU 周期性等待的时间线](/img/in-post/multimodal-training-data-pipeline-decoding-and-latent-caching-loader-timeline.svg)

**说明**：

1. **$$W = 2$$ 时，每 2 步停 1 个 $$t_\text{step}$$**：两个 worker 同时开工、同时交出第 0、1 个 batch，GPU 连跑两步之后，第 2 个 batch 要到 $$2T_b$$ 时刻才好。利用率是 $$W\,t_\text{step} / T_b = 2/3$$，曲线上是「两步满、一步空」的锯齿。
2. **$$W = 3$$ 时没有空档**：每过一个 $$t_\text{step}$$ 正好有一个 batch 做完。
3. **预取只能盖住开头**：预取缓冲开局是满的，前几步看不出问题；产不够时缓冲迟早排空，之后就是上面的锯齿。所以看数据瓶颈要看稳定之后的每步数据等待时间——torchtitan 的 `Trainer.microbatch_generator` 每取一个微批记一次 `data_loading_times`，就是这个量。

### 2. torchtitan 只有一个后台线程，够不够

#### 2.1 默认配置要几个 worker

FLUX.1-dev、256²、每卡 $$B = 32$$、H100，单样本算量取[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)的账（DiT 与 T5 的 MFU 取 0.4，VAE 取 0.2，按公式估算）；`flux_dev` 配方开了全量激活重算，DiT 按 4 倍前向计：

| 项 | 每样本 | 每卡每步（× 32） |
|---|---:|---:|
| DiT 前向：$$2 \times 6.45\text{B} \times 768 + 4 \times 57 \times 768^2 \times 3072$$ | 10.3 TFLOPs | |
| DiT 训练（前向 + 重算 + 反向 ≈ 4 × 前向） | 41.3 TFLOPs，104 ms | 3.34 s |
| T5-XXL 编码 512 个 token | 4.84 TFLOPs，12 ms | |
| VAE 编码 256² | 1.4 ms | |
| 编码合计 | 13.6 ms | 0.44 s |
| 一步 $$t_\text{step}$$ | 118 ms | 约 3.78 s |

Table: torchtitan 默认配置下一步的算量与时间（按公式估算）

$$t_\text{cpu}$$ 要实测（方法在本章末尾）。**假设**一张 cc12m 的图解码、缩放、裁剪、分词合计 10 ms，则 $$T_b = 0.32$$ s，$$W \ge 0.32 / 3.78 = 0.085$$，一个 worker 就够。

#### 2.2 一个线程能不能再加

不能，torchtitan 没有 worker 数可调。它把整条数据管线放进训练进程的**一个后台线程**，提前备好 2 个微批（`num_prefetch_microbatches=2`），相当于 $$W$$ 固定为 1。0.085 离 1 还远，默认配置下够用。

> [!NOTE] 一个线程会不会被 GIL 拖慢
>
> 会一部分。Pillow 的解码与缩放在 C 里执行，执行时释放 GIL；其余的 Python 代码要和训练主线程抢。源码的 TODO 写着 CPU 重的处理应当用多个进程，目前还没有做。

#### 2.3 填打乱窗口时，GPU 可能要等

窗口是成批填的：每交出一个窗口，下一个微批要等整个新窗口读满、解码完，这段时间靠队列里的 2 个微批顶着，约 $$2 \times 3.78 = 7.6$$ s。按每张 10 ms 粗算：

| 打乱窗口 | 填满一次 | 2 个微批能顶住吗 | 多久填一次 |
|---:|---:|---|---:|
| 128（`flux_dev` 配方） | 1.3 s | 能 | 约 4 步 |
| 1000（默认值） | 10 s | 可能顶不住，GPU 要等 | 约 31 步 |

Table: 打乱窗口大小与填窗口的时间（每张图 10 ms 是假设值）

所以在 torchtitan 里看到步时间每隔几十步长一次，先看打乱窗口的大小。

#### 2.4 换一种负载，进程数差多少

同一个公式，换四种负载：

- **换成 1024²**（要先换一份短边不小于 1024 的数据集，cc12m-wds 的图短边不超过 512，会被全部丢掉）：DiT 每样本训练 223 TFLOPs（全量重算时 298 TFLOPs），$$t_\text{step}$$ 涨 7 倍；解码一张 1024² 的图也贵几倍，但 $$W$$ 仍是 1 到 2。
- **换成小模型、低分辨率**：DiT 每样本只有几 TFLOPs 时，$$t_\text{step}$$ 降到零点几秒，$$W$$ 要到 4 以上，每节点 8 个 rank 就是 32 个进程，CPU 核数开始成为约束。
- **换成视频、在 CPU 上解码**：Wan2.1-14B 一段 720p 81 帧训练约 19.6 PFLOPs，8 张卡分一个样本不计重算也要 6 s 左右，解码一段视频的 CPU 时间远小于它，$$W$$ 小；约束换成了上一章的内存。
- **换成图文样本**：Qwen3-VL-8B 一条三张 1024² 图的样本，全量训练约 0.64 s（[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)的账）。假设解码、缩放、切 patch 合计 100 ms，$$W \ge 0.16$$，一个就够；约束同样是内存。

### 3. 张量并行与上下文并行的组里，哪些卡去读

#### 3.1 Megatron-Bridge：每个 rank 各读一遍

LLM 训练里，Megatron 只让张量并行组的第一个 rank 读数据，再广播给组里其余 rank。Megatron-Bridge 的 Wan 训练步不是这样：

```python title="megatron/bridge/diffusion/models/wan/wan_step.py：wan_data_step（v0.8.0，节选）"
def wan_data_step(qkv_format, dataloader_iter):
    # !ref next
    batch = next(dataloader_iter)
    batch = {k: v.to(device="cuda", non_blocking=True) if torch.is_tensor(v) else v
             for k, v in batch.items()}
```

[每个 rank 都调 `next`](#next)，各自有一个 Energon 数据加载器。`_build_worker_config` 用 DP 组的 rank 号给 Energon 编 worker，源码注释写明「Context-parallel peers consume the same sample before splitting its sequence」：同一个 DP 副本里的 TP、CP 各 rank 拿到同一串样本，各读一遍、各做一遍 `encode_sample`。

Wan 14B 配方是 TP 2 × CP 4，一台 8 卡节点正好一个 DP 副本：

- **读的字节 × 8**：同一个样本从存储读 8 次。720p 的样本 11 MiB、每 8 s 左右一个（全量重算时 8.2 s），8 倍也才十几 MiB/s，带宽不是问题。
- **进程数 × 8**：配方的 `num_workers=16`，每节点 128 个 worker 进程。
- **内存 × 8**：每个 worker 有自己的 shuffle 缓冲（100 个样本）与打包缓冲（200 个样本）。按 720p 的样本估，读出来的 11 MiB 放进 shuffle 缓冲，`encode_sample` 之后文本补到 512 个 token、约 13 MiB 放进打包缓冲，一个 worker 最多约 3.7 GiB，128 个 worker 约 470 GiB（按公式估算的上限）。

#### 3.2 内存往往先于 CPU 成为上限

从这笔账看，$$W$$ 的上限常常不是 CPU 核数，而是**内存**：$$W \times (\text{缓冲样本数} \times \text{样本字节}) \times \text{每节点读数据的 rank 数}$$ 要放进主机内存。

图文样本也一样：每个 worker 的 shuffle 缓冲约 3.5 GiB（第二章的账），8 个 rank、每 rank 2 个 worker，就是 56 GiB，还没算打包缓冲里的 `pixel_values`。

#### 3.3 另一种做法：一张卡读，再传给组里其余的卡

Seed1.5-VL 的技术报告（5.1.3 节）做的是这种加载器：流水线并行的一组里只有一张卡读数据，把其余 stage 需要的元数据广播过去；它的视觉编码器在各卡间做数据并行，每张卡只把自己要编码的那部分图拷进 GPU，减少 PCIe 流量。

| | 每个 rank 各读一遍 | 一张卡读，再广播 |
|---|---|---|
| 实现 | 简单，各 rank 的加载器互不相干 | 要写广播，还要保证各 rank 同时进入 |
| 存储读取与 CPU 解码 | 乘组内 rank 数 | 一份 |
| 主机内存 | 乘组内 rank 数 | 一份 |
| 多出的开销 | 无 | 一次组内广播，可以用预取和计算重叠 |

Table: 同一个 DP 副本里两种读数据的办法

样本小（离线算好的 latent）时，各读一遍最省事；样本是没压缩的像素或 patch、一组又有很多卡时，广播更划算。

### 4. 怎样量出 t_cpu

取一个本地分片，按训练时的处理函数跑几百个样本，用总时间除以样本数：

```python title="量每样本 CPU 时间的核心循环"
t0 = time.perf_counter()
for k in keys:                                   # 500 个样本，JPEG 字节已在内存里
    img = process(Image.open(io.BytesIO(samples[k]["jpg"])))   # 解码、缩放、裁剪、转 float32
    txt = samples[k]["txt"].decode()
    t5(txt, max_length=512, padding="max_length", truncation=True, return_tensors="pt")
    clip(txt, max_length=77, padding="max_length", truncation=True, return_tensors="pt")
    kept += img is not None
t_cpu = (time.perf_counter() - t0) / len(keys)
print(f"W >= B*t_cpu/t_step = {batch * t_cpu / t_step:.2f}")
```

量完看三样东西：

1. `t_cpu` 里分词占多少（把两行分词注释掉再跑一次），剩下的是 JPEG 解码与缩放；
2. 被丢掉的样本占多少：这部分的读与解码白做了，有效的 $$t_\text{cpu}$$ 要除以保留比例；
3. 把 `t_step` 换成自己训练任务的每步时间，看 $$W$$ 要几个。

### 5. 小结

- 数据加载进程数由 $$W \ge B \cdot t_\text{cpu} / t_\text{step}$$ 决定；不够时 GPU 利用率周期性掉底，周期是 $$W$$ 步。
- torchtitan 用一个后台线程取数据、预取 2 个微批，没有 worker 数可调；Megatron-Bridge 的 Wan 配方每 rank 16 个 worker，TP、CP 组里每个 rank 各读一遍，内存是 $$W$$ 的主要上限；也可以一张卡读、再广播。

## 五、编码每步现算还是预先算好：能省下什么

### 1. torchtitan：编码器住在训练卡上，每步现算

数据加载器交出图像和 token 之后，`FluxModel.preprocess_inputs` 第一件事是调 `preprocess_data`：

```python title="torchtitan/models/flux/utils.py：preprocess_data（v0.5.0，节选）"
def preprocess_data(device, dtype, *, autoencoder, clip_encoder, t5_encoder, batch):
    clip_tokens = batch["clip"].squeeze(1).to(device=device, dtype=torch.int)
    t5_tokens = batch["t5"].squeeze(1).to(device=device, dtype=torch.int)

    # !ref clip
    clip_text_encodings = clip_encoder(clip_tokens)
    # !ref t5
    t5_text_encodings = t5_encoder(t5_tokens)

    if autoencoder is not None:
        images = batch["image"].to(device=device, dtype=dtype)
        # !ref vae
        img_encodings = autoencoder.encode(images)
        batch["img_encodings"] = img_encodings.to(device=device, dtype=dtype)

    batch["clip_encodings"] = clip_text_encodings.to(dtype)
    batch["t5_encodings"] = t5_text_encodings.to(dtype)
    return batch
```

**说明**：

1. [CLIP](#clip) 取的是 `pooler_output`，每样本一个 768 维向量；[T5](#t5) 取 `last_hidden_state`，每样本 $$[512, 4096]$$。T5 的调用传的是 `attention_mask=None`，补齐用的 pad 位置也参与 attention，输出不是零。
2. [VAE 编码](#vae)给 latent 的每个位置输出两个数：均值和标准差（这一对叫**后验**）。最后一层 `DiagonalGaussian` 再按它们抽一个数，默认 `sample=True`：输出 `mean + std * randn_like(mean)`，同一张图每次编码出来的 latent 都略有不同。
3. 三个编码器常驻每张卡。T5-XXL 约 4.7B 参数、bf16 约 9 GiB，用 FSDP 按 block 分片；CLIP 文本编码器只有约 0.23 GiB，不分片；VAE 每卡一份。放法的账在[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)。

### 2. Megatron-Bridge 的 Wan：离线算一遍写成分片

`examples/models/wan/prepare_dataset/prepare_dataset_wan.py` 用 `torch.distributed.run` 在多卡上并行跑，每个 rank 处理 `metadata_list[rank::world_size]`，写自己的一串分片：

```python title="examples/models/wan/prepare_dataset/prepare_dataset_wan.py：文本与视频的编码和写分片（v0.8.0，节选）"
def _encode_text(tokenizer, text_encoder, device, caption, max_sequence_length=226):
    inputs = tokenizer(prompt_clean(caption), max_length=max_sequence_length,
                       padding="max_length", truncation=True, return_tensors="pt",
                       return_attention_mask=True)
    seq_lens = inputs["attention_mask"].gt(0).sum(dim=1).long()
    prompt_embeds = text_encoder(input_ids=inputs["input_ids"],
                                 attention_mask=inputs["attention_mask"]).last_hidden_state
    # !ref trim +4
    prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
    prompt_embeds = torch.stack(
        [torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))])
         for u in prompt_embeds], dim=0)
    return prompt_embeds

def _encode_video_latents(vae, device, video_tensor, deterministic_latents):
    video_tensor = video_tensor.to(device=device, dtype=vae.dtype) * 2.0 - 1.0
    latent_dist = vae.encode(video_tensor)
    # !ref mean +3
    if deterministic_latents:
        video_latents = latent_dist.latent_dist.mean
    else:
        video_latents = latent_dist.latent_dist.sample()
    ...  # 按 vae.config 的 latents_mean / latents_std 归一化

# main() 里每个视频：
                    sample = {
                        "__key__": f"{global_index:06}",
                        # !ref fields +2
                        "pth": latents_cpu,
                        "pickle": pickle.dumps(text_embed_cpu),
                        "json": json_data,
                    }
                    sink.write(sample)
```

**说明**：

1. [截断再补零](#trim)：UMT5 用 attention mask 编码，真实长度之后的位置截掉、补零到 226。存下来的张量后半段全是零，第六章会用到这一点。
2. [默认存均值](#mean)：`--stochastic` 不给时 `deterministic_latents=True`，存 VAE 后验的均值；给了就存一次采样的结果——那次采样从此固定。
3. [一个样本三个字段](#fields)：`.pth` 是 latent，`.pickle` 是文本嵌入，`.json` 记录了处理方式（缩放尺寸、插值方式、是否居中裁剪、`deterministic_latents`、`model_version`）。之后跑一次 `energon prepare`，训练配方的 `dataset.path` 指向这个目录。
4. 编码器在 CUDA 上用 fp16 跑（CPU 上 fp32），默认开 VAE 的 slicing 与 tiling，所以离线这一步可以用显存较小的卡来做。

### 3. diffusers 的两种缓存

diffusers 的训练脚本里有两种预先算好的写法，正好代表两个极端：

**写法一：整个数据集算一遍，落到 `datasets` 的磁盘缓存。** `examples/text_to_image/train_text_to_image_sdxl.py` 在训练前用 `dataset.map` 把文本嵌入和 VAE latent 都算出来：

```python title="examples/text_to_image/train_text_to_image_sdxl.py：训练前算文本嵌入与 latent（v0.44.0，节选）"
    with accelerator.main_process_first():
        from datasets.fingerprint import Hasher

        new_fingerprint = Hasher.hash(args)
        # !ref fp-vae
        new_fingerprint_for_vae = Hasher.hash((vae_path, args))
        train_dataset_with_embeddings = train_dataset.map(
            compute_embeddings_fn, batched=True, new_fingerprint=new_fingerprint
        )
        train_dataset_with_vae = train_dataset.map(
            compute_vae_encodings_fn,
            batched=True,
            batch_size=args.train_batch_size,
            new_fingerprint=new_fingerprint_for_vae,
        )
```

`map` 的结果按 fingerprint 存在 `datasets` 的缓存目录，[VAE 那一份的 fingerprint](#fp-vae) 由 VAE 路径与全部命令行参数哈希而来：参数不变就直接读缓存，换了 VAE 或任何参数就重算。主进程先算，其余进程按同一个 fingerprint 读结果。

**写法二：只在显存里缓存 latent 的分布。** `examples/advanced_diffusion_training/train_dreambooth_lora_flux_advanced.py` 的 `--cache_latents` 在训练前把每个 batch 的 `vae.encode(...).latent_dist` 存进一个 Python 列表，训练时用 `latents_cache[step].sample()`。它存的是分布（均值与方差），每步仍重新采样；它在 GPU 上、不落盘，适合 DreamBooth 那种几十张图的微调，不适合几百万张图的预训练。

### 4. 省下的显存和时间

还是 torchtitan 的默认配置。每样本编码 13.6 ms、DiT 训练（全量重算）104 ms（第四章第 2 节）：

| 省下的 | 多少 | 条件 |
|---|---|---|
| 训练卡上的编码算力 | 编码占一步时间的 $$13.6 / 118 = 12\%$$；1024² 时编码的算力不到 5% | 数据要被用不止一遍才是真省（下一节） |
| 训练卡上的显存 | T5-XXL 约 9 GiB（FSDP 分 8 卡时每卡常驻约 1.35 GiB）、CLIP 约 0.23 GiB、VAE 约 0.16 GiB；还省掉 VAE 编码那一刻约 15 GiB 的瞬时峰值（[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)） | 总是省 |
| 每步的墙钟时间 | 约 0.44 s / 3.78 s；还省掉 T5 每步的 FSDP all-gather | 总是省 |
| 训练进程的 CPU | JPEG 解码、缩放、分词都没了，worker 只读张量 | 总是省 |

Table: torchtitan 默认配置下预先算好省下的东西

### 5. 算力只在数据用一遍以上时才省

`flux_dev` 配方训 30,000 步，8 卡时每步 256 个样本，共 768 万个样本，是 cc12m 的 0.7 轮。不到一轮的训练里每个样本只编码一次，现算与预先算好的编码算力相同：

| 做法 | 编码 | DiT 训练 | 合计 |
|---|---:|---:|---:|
| 每步现算（768 万个样本） | 29.0 GPU·h | 223 GPU·h | 252 GPU·h |
| 预先算好（全集 1097 万个样本） | 41.4 GPU·h | 223 GPU·h | 264 GPU·h |
| 同一份缓存再训第二次 | 0 | 223 GPU·h | 223 GPU·h |

Table: 训一次与训两次时两种做法的 GPU 时间（H100，按公式估算）

**说明**：

- 预先算好的第一次反而多约 12 GPU·h：它把全集都编码了，训练只用了七成。
- 收益来自重复使用：多轮训练、同一份数据上做消融实验、换学习率重跑，每多一次省 29.0 GPU·h。
- 离线编码可以放在更便宜的卡上跑（推理卡、上一代卡），这时省的是钱，不只是 GPU 时间。

### 6. 小结

- torchtitan 每步在训练卡上现算 T5、CLIP、VAE，VAE 每次重新采样；Megatron-Bridge 的 Wan 离线算一遍，默认存 VAE 后验的均值，文本嵌入截断后补零。
- 预先算好总是省显存和每步时间；算力只在数据被用一次以上时才省，256² 时省一步时间的 12%。

## 六、预先算好要多存多少

先看结论，再逐类算：

![三类样本：原始数据与预先算好的结果各有多大](/img/in-post/multimodal-training-data-pipeline-decoding-and-latent-caching-bytes-per-sample.svg)

### 1. 图像：文本嵌入是 latent 的 128 倍

每样本两项：

$$
\text{latent} = c \cdot \frac{H}{f} \cdot \frac{W}{f} \cdot 2 \text{ 字节}, \qquad
\text{文本嵌入} = N_\text{txt} \cdot d_\text{txt} \cdot 2 \text{ 字节}
$$

FLUX 的 $$c = 16$$、$$f = 8$$；T5-XXL 的 $$d_\text{txt} = 4096$$、torchtitan 取 $$N_\text{txt} = 512$$。latent 随分辨率的平方涨，文本嵌入不随分辨率变：

| 分辨率 | latent | T5 嵌入 | 文本 / latent | 每样本合计 | cc12m 全集（1097 万个） |
|---|---:|---:|---:|---:|---:|
| 256² | 32 KiB | 4 MiB | 128 | 4.03 MiB | 42 TiB |
| 512² | 128 KiB | 4 MiB | 32 | 4.13 MiB | 43 TiB |
| 1024² | 512 KiB | 4 MiB | 8 | 4.50 MiB | 47 TiB |

Table: FLUX 预先算好后每样本与全集的存储（bf16，含 1.5 KiB 的 CLIP 池化向量）

**说明**：

- 256² 时一个样本 4.03 MiB，是原始 JPEG 加 caption（约 105 KiB）的 39 倍；整个 cc12m 从 1.07 TiB 变成 42 TiB。
- 一亿个样本光文本嵌入就是 $$10^8 \times 4 \text{ MiB} = 381$$ TiB。
- **图像的「要不要预先算」先是一个存储问题**：latent 只占一个零头，存储几乎全花在文本嵌入上。

### 2. 视频：latent 占大头

Wan2.1 的 latent 多一个时间维：$$c \cdot F_\text{lat} \cdot \frac{H}{8} \cdot \frac{W}{8} \cdot 2$$，$$F_\text{lat} = (F - 1)/4 + 1$$。UMT5 的 $$d_\text{txt} = 4096$$，`prepare_dataset_wan.py` 取 226 个 token：

| 视频 | latent | UMT5 嵌入 | 每样本合计 | 解码后 uint8 |
|---|---:|---:|---:|---:|
| 832 × 480，81 帧 | $$[16, 21, 60, 104]$$：4.0 MiB | $$[226, 4096]$$：1.77 MiB | 5.8 MiB | 92.5 MiB |
| 1280 × 720，81 帧 | $$[16, 21, 90, 160]$$：9.23 MiB | 1.77 MiB | 11.0 MiB | 213.6 MiB |

Table: Wan2.1 预先算好后每样本的存储（fp16）

视频与图像方向相反：latent 是文本的 2 到 5 倍，每样本 11 MiB 比解码后的像素小 19 倍，只比原始 mp4 大几倍。对视频，预先算好的存储代价小，省掉的却是每步一次 81 帧的 VAE 编码。

### 3. 图文样本：视觉特征比像素大十倍

Qwen3-VL 的一张 1024² 图过完视觉编码器，变成 1,024 个 token、每个 4,096 维。除了最后的 merger，还有 3 路 deepstack 特征要加到语言模型的前三层（结构图在[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)），一共 4 份：

$$
4 \times 1024 \times 4096 \times 2 \text{ 字节} = 32 \text{ MiB}
$$

解码后的 uint8 像素才 3 MiB，JPEG 更小。换来的是省掉这张图的 ViT 前向 5.5 TFLOPs，在 H100 上按 MFU 0.4 约 14 ms。**拿 32 MiB 的读去换 14 ms 的算，每张卡要有约 2.3 GiB/s 的读带宽才不亏**，8 卡一台机器就是 18 GiB/s。

而且这只在 ViT 与 merger 都冻结时成立：

- merger 在训练（VLM 第一阶段的常见做法）：只能存 merger 之前的特征，$$4 \times 4096 \times 1152 \times 2$$ 字节 = 36 MiB，更大；
- ViT 也在训练：权重每步都变，存下来的特征下一步就过期，不能预先算。

### 4. 文本嵌入怎样少存

**只存有效 token。** Wan 的文本嵌入在真实长度之后全是零（第五章第 2 节），可以只存 $$[L, 4096]$$ 再加一个长度，读出来补零，与原来逐位相同。caption 平均 $$L$$ 个 token 时，每样本 $$L \times 8$$ KiB：$$L = 60$$ 时 480 KiB，是 226 个 token 的 27%。`prepare_dataset_wan.py` 存的是补零后的整块，没有做这一步。

torchtitan 的 T5 不能这样省：它编码时 `attention_mask=None`，pad 位置的输出依赖整句内容，模型训练时也看着这 512 个位置。只存有效 token，等于换了训练语义。

**同一段文本只存一份。** `prepare_dataset_wan.py` 的 `--mode frames` 从一段视频里抽 10 帧（默认）当作 10 个单帧样本，文本只编码一次，却 pickle 进每一个帧样本，存了 10 份。把文本嵌入单独存一张表、样本里只存它的键，就只剩一份。

### 5. 训练时要读多少字节

torchtitan 默认配置，每节点 8 卡、每卡每步 32 个样本：

| 管线 | 每样本读 | 每步时间 | 每节点读带宽 |
|---|---:|---:|---:|
| 每步现算（读 JPEG） | 105 KiB | 3.78 s | 6.9 MiB/s |
| 预先算好（读 latent 与嵌入） | 4.03 MiB | 3.34 s | 309 MiB/s |

Table: torchtitan 默认配置下两种管线的读带宽（按公式估算）

读带宽涨了 45 倍。几十个节点同时训练时，共享存储要撑住每秒十几 GiB 的读，这一项常常比存储容量更早成为问题。

### 6. 小结

- 图像预先算好之后，存储几乎全花在文本嵌入上：256² 时每样本 4.03 MiB，是原始数据的 39 倍；视频反过来，latent 占大头，每样本 11 MiB，比解码后的像素小 19 倍。
- 图文样本的视觉特征一张 1024² 图 32 MiB，是像素的 10.7 倍；ViT 在训练时根本不能预先算。
- 能截掉的 pad 位置与重复的文本嵌入可以不存；torchtitan 的 T5 嵌入因为不带 attention mask，pad 位置不能截。

## 七、预先算好会固定哪些随机量，三类样本怎样选

> **预先算好之后，CFG 置空怎样做才和每步现算等价？[^q5]**

### 1. 现算时每步都在变的随机量

torchtitan 的 FLUX 训练里，一个样本每次被读到都会重新抽这几样：

| 随机量 | 在哪抽 | 预先算好之后 |
|---|---|---|
| 裁剪位置 | 数据加载器，`_process_cc12m_image` 的 `rng.integers` | 被固定在编码那一次 |
| VAE 后验的采样 | 训练卡上，`DiagonalGaussian` 的 `randn_like` | 存均值则没有了，存一次采样则固定 |
| T5 / CLIP 是否置空 | 数据加载器，`rng.random() < 0.447` | 取决于在哪一步决定（第 3 节） |
| 时间步 $$t$$ | 训练卡上，`torch.rand((batch_size,))` | 不受影响 |
| 噪声 $$\epsilon$$ | 训练卡上，`torch.randn_like(image_encodings)` | 不受影响 |

Table: torchtitan FLUX 训练里每步重新抽的随机量

扩散训练最主要的两个随机量——时间步与噪声——在训练步里抽，与数据管线无关，预先算好不影响它们。受影响的是前三行。

### 2. 随机增强的四种做法

**方案一：编码时抽一次，从此固定。** diffusers 的 SDXL 脚本把 `preprocess_train`（随机裁剪、随机翻转）放在 `map` 之前执行，裁剪框、翻转与否连同多 caption 里 `random.choice` 选中的那条一起写进缓存；Megatron-Bridge 的 Wan 默认居中裁剪、存均值。

- 解决的：实现最简单，存储不变。
- 不解决的：每轮看到的是同一个裁剪；数据少、轮数多时（微调），增强的效果基本没了。

**方案二：存分布，不存样本。** 存 VAE 后验的均值与方差，训练时再采样。diffusers 的 `--cache_latents` 就是这样（缓存 `latent_dist`）。

- 解决的：VAE 采样的随机性原样保留。
- 不解决的：latent 存储翻倍（256² 时 32 KiB → 64 KiB，和 4 MiB 的文本嵌入比仍是零头）；裁剪与翻转照样固定。

**方案三：每个样本存几份 latent。** 对同一张图抽 $$K$$ 个裁剪框，各编码一次存下来，训练时随机取一份；文本嵌入只存一份。

- 解决的：恢复了 $$K$$ 种裁剪的多样性。
- 不解决的：存储按 $$K$$ 倍涨——但涨的只是 latent。256² 时 $$K = 4$$ 多 96 KiB，是每样本 4.03 MiB 的 2.4%，这在图像上几乎免费；视频上 latent 是大头，$$K$$ 倍就是真贵。

**方案四：在 latent 上做增强。** 存整张图（不裁剪）的 latent，训练时在 latent 网格上裁剪、翻转。

- 解决的：存一份就能每轮随机。
- 不解决的：结果与「先在像素上裁剪再编码」不相等，只是相近：VAE 是卷积网络，裁剪框边上的 latent 看到过框外的像素；VAE 对左右翻转也不是严格对称的。裁剪框的位置还只能取 8 像素（FLUX 打成 2 × 2 patch 后是 16 像素）的倍数。

### 3. CFG 置空：存一份空文本的嵌入

推理时要做 classifier-free guidance，训练时就要让模型见过「没有文本」的条件。三个框架在三个地方做这件事：

| 框架 | 在哪决定置空 | 换成什么 | 每轮重新抽吗 |
|---|---|---|---|
| torchtitan（每步现算） | 数据加载器，T5、CLIP 各自以 0.447 的概率 | `tokenizer.encode("")` 的 token，过编码器后是空文本的嵌入 | 是 |
| diffusers SDXL 脚本（预先算好） | `map` 时，以 `--proportion_empty_prompts` 的概率 | caption 换成 `""` 再编码 | 否：同一批样本永远是空文本 |
| Megatron-Bridge 的 FLUX | 训练步的适配器，`cfg_dropout_prob` | `torch.zeros_like`，全零张量 | 是；但 FLUX 训练步传的是 `cfg_dropout_prob=0.0` |
| Megatron-Bridge 的 Wan | 不做 | — | — |

Table: 三个框架里 CFG 置空的位置与替换物

**说明**：

下图上半是 torchtitan 的做法，下半是预先算好之后的等价做法（哪几个样本置空是示意）：

![CFG 置空：两个编码器各自抽，预先算好后用一份共用的空文本嵌入代替](/img/in-post/multimodal-training-data-pipeline-decoding-and-latent-caching-cfg-dropout.svg)

1. torchtitan 的两个编码器各自独立置空：两个都空的概率 $$0.447^2 = 20\%$$，只空一个的各 24.7%，都不空的 30.6%。配置项的文档字符串给的就是「无条件模型训练了 20% 的步」。
2. **空文本的嵌入不是全零**。T5 对 `""`（只有一个结束符，后面全是 pad）的输出是一个确定的、非零的 $$[512, 4096]$$ 张量。推理时 FLUX 的无条件分支喂的也是它。训练时用全零代替，等于训练了一个推理时用不上的条件。
3. **预先算好之后的等价做法**：把 T5 与 CLIP 对 `""` 的输出各算一次、存一份（约 4 MiB，全数据集共用），数据加载进程按原来的概率把样本的嵌入换成它。这样与现算逐位相同，因为编码器对 `""` 的输出是确定的；只多一次 4 MiB 的存储，不需要每个样本多存一份。

### 4. 缓存什么时候作废

预先算好的结果由下面这些东西共同决定，任何一样变了，缓存就要重算：

| 决定缓存的输入 | 例子 |
|---|---|
| VAE 权重与归一化常数 | 换 VAE；FLUX 的 `scale_factor` / `shift_factor`、Wan 的 `latents_mean` / `latents_std` |
| 文本编码器权重、最大长度、是否带 attention mask | T5 的 512 换成 256 |
| 分辨率、缩放插值、裁剪方式 | 256² 换 512²；居中裁剪换随机裁剪 |
| VAE 取均值还是采样 | `--stochastic` |
| 存储 dtype | fp16 与 bf16 |

Table: 决定预先算好结果的输入

diffusers 用 `Hasher.hash((vae_path, args))` 当 VAE 缓存的键，把「什么变了要重算」交给了参数哈希；Wan 的脚本不做检查，但把处理方式写进了每个样本的 `.json`，训练前可以拿它核对。

缓存还必须按**样本**取，不能按**位置**取。diffusers 的 `--cache_latents` 按 `latents_cache[step]` 取，依赖的是训练时每一轮的 batch 顺序与缓存时相同；而它的 `DataLoader` 是 `shuffle=True`，缓存时遍历一次、训练时每一轮各遍历一次，每次都重新打乱。DreamBooth 只有一个实例提示词时这无所谓；每张图带自己的 caption 时，latent 与 caption 的对应会错开（读源码得出的结论）。

### 5. 三笔账合起来：三类样本怎样选

| 样本 | 省下什么 | 多存什么 | 固定什么 | 怎样选 |
|---|---|---|---|---|
| 图像生成：FLUX，256² | 每步 12% 的时间<br/>三个编码器的显存 | 每样本 39 倍<br/>读带宽 45 倍 | 裁剪位置 | 大数据集只训一遍：现算<br/>几万张图训很多遍、或显存装不下编码器：预先算 |
| 视频生成：Wan2.1，720p 81 帧 | 解码 214 MiB 的 CPU 与内存<br/>每段约 1.9 s 的 VAE 编码 | 每样本 11 MiB，比像素小 19 倍 | 裁剪与抽帧 | 预先算，几乎没有例外 |
| 图文对话：Qwen3-VL | 每张图 14 ms 的 ViT 前向 | 每张图 32 MiB，是像素的 10.7 倍 | 裁剪与缩放 | 现算；ViT 在训练时只能现算 |

Table: 三类样本预先算好的三笔账与选择

判断顺序：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：冻结编码要不要预先算好的判断顺序
flowchart TB
    Q1{"编码器冻结了吗？"}
    Q2{"结果比原始像素小吗？"}
    Q3{"数据会训很多遍，<br/>或者显存装不下编码器吗？"}
    Q4{"存储容量和读带宽够吗？"}
    N["<b>每步现算</b><br/>• 图文对话<br/>• 只训一遍的图像预训练"]
    Y["<b>预先算好</b><br/>• 视频<br/>• 小数据集的图像微调"]
    Q1 -- "没有" --> N
    Q1 -- "冻结了" --> Q2
    Q2 -- "小（视频）" --> Y
    Q2 -- "大（图像、图文）" --> Q3
    Q3 -- "都不是" --> N
    Q3 -- "是" --> Q4
    Q4 -- "够" --> Y
    Q4 -- "不够" --> N
```

**说明**：

- 不必全算或全不算。图像的存储几乎都是文本嵌入，可以只预先算 latent、文本照旧现算；或者反过来，短 caption 只存有效 token。
- 选了预先算，先把裁剪方式、空文本的比例和分辨率定死，它们之后都要重算才能改。

### 6. 小结

- 预先算好不影响时间步与噪声这两个主要的随机量；受影响的是裁剪位置、VAE 采样与置空。
- 图像上，每个样本多存几份 latent 几乎免费；CFG 置空存一份空文本的嵌入、加载时按概率替换，就与现算等价。全零张量不是空文本的嵌入。
- 视频几乎总是预先算；图像看数据训几遍、显存够不够；图文样本现算。

## 八、断点续训的数据状态

### 1. LLM：位置是一个整数

[《训练数据管线》](/training-data-pipeline-sample-to-token.html#六怎样精确恢复)讲过：Megatron 的 GPT 数据集里，打乱下标是用固定种子预先算好的数组，「读到哪」就是 `consumed_train_samples` 这一个整数，随 checkpoint 存下。恢复时采样器从这个整数往后数；改 DP 大小也行，因为每个 rank 拿哪些样本是由这个整数现算出来的。

流式读取的 WebDataset 没有这样的全局下标数组。「读到哪」分散在每个 rank、每个 worker 手里，而且打乱用的窗口或缓冲区里还有读出来、没交出去的样本。

### 2. torchtitan：存窗口的起点，恢复时重放一遍

```python title="torchtitan/components/data/loader.py：GrainDataLoader 的状态（v0.5.0，节选）"
    def state_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "dp_world_size": self._dp_world_size,
            # !ref per-rank
            self._rank_id: self._iterator.get_state(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        ...
        # !ref same-dp +3
        if state_dict["dp_world_size"] != self._dp_world_size:
            raise ValueError(
                "cannot resume after changing the effective data-parallel degree"
            )
        ...
            self._iterator.set_state(state_dict[self._rank_id])
```

[每个 DP rank 一个键](#per-rank)（`dp_rank_0`、`dp_rank_1`…），值是整串 Grain 迭代器的状态。其中与窗口打乱、逐样本处理有关的是四个数。窗口里的样本不用存：窗口的内容由起点决定，打乱的顺序由种子决定，恢复时重放一遍就得到同一个窗口。把窗口缩小到 4 个样本看：

![窗口打乱怎样从 checkpoint 恢复](/img/in-post/multimodal-training-data-pipeline-decoding-and-latent-caching-window-resume.svg)

**说明**：

1. **存下的四个数**：窗口起点（流里读到哪，这里是 4）、第几个窗口（`window_index`）、窗口里已交出几个（`pos_in_window`）、`random_map` 处理过几个样本（`index_for_rng`）。
2. **恢复时**：回到窗口起点重读 4、5、6、7，用「种子 + 窗口号」打乱出同样的 6、4、7、5，丢掉已交出的 6、4，从 7 接着交。代价是多读、多解码最多一个窗口的图。
3. **裁剪与置空能复现**：`random_map` 每处理一个样本，都用（种子，样本序号）重设随机数发生器。样本 7 在不中断时是第 6 个，恢复后仍是第 6 个，裁剪框、是否置空都相同。
4. **预取的微批不会丢**：后台线程把微批和取它时的状态一起放进队列，存下的是最后一个已交给训练的微批的状态；队列里还没用的 2 个恢复后重做。

**不能复现的是训练卡上的随机量**。VAE 后验的采样、噪声、时间步用的是 torch 全局 RNG，它的状态不进 checkpoint，恢复后抽到的值和不中断时不同。统计上无所谓，要逐步对比 loss 时要记得这一点。

[DP 大小必须不变](#same-dp)：分片是按 DP 大小分给各 rank 的，换了 DP 大小，各 rank 的分片集合全变，旧的位置没有意义，这时抛 `ValueError`。

`flux_dev` 配方没有配 checkpoint（`checkpointer=None`），要断点续训得在自己的配方里加上。

### 3. Energon：位置加缓冲区里的样本键

Energon 的 shuffle 缓冲是随取随补的：每取走一个就补进一个，缓冲里的样本来自先后很远的位置，没有「窗口起点」可以重放，所以要把缓冲里有哪些样本记下来。两者的结构：

#### 3.1 存什么：位置与样本键

![torchtitan 与 Energon 存进 checkpoint 的数据加载器状态](/img/in-post/multimodal-training-data-pipeline-decoding-and-latent-caching-resume-state.svg)

**说明**：

1. **位置**：每个 worker 记还没打开的 slice 顺序（`_pending_slice_indexes`）、自己的 RNG 状态（`_worker_rng`），以及同时打开的各个 slice 各自读到哪个全局样本偏移（`_active_slice_state`，训练时 16 个 `SliceState`，每个记 `index` 与 `current`）。
2. **缓冲区只存键**：shuffle 缓冲与打包缓冲里的样本不存数据，只存 restore key（如 `("Webdataset", 全局样本序号)`）。样本本身仍在分片里，用键就能找回来。

#### 3.2 恢复时怎样重建缓冲

按 `.tar.idx` 的偏移，把键对应的样本一个个重新读出来，再重跑 `encode_sample`，缓冲就和中断前一样。

**所以 `encode_sample` 必须对每个样本确定**。`WanTaskEncoder.encode_sample` 标了 `@stateless(restore_seeds=True)`，恢复时按样本重设随机种子。Megatron-Bridge 的 `maybe_load_dataloader_state` 的文档字符串把这条写成了前提：「Restoring is only correct when the task encoder is deterministic per sample」。

{% include anim.html name="multimodal-training-data-pipeline-decoding-and-latent-caching-energon-resume-steps" title="一个 worker 读样本、存 checkpoint 与恢复的逐步演示（缩小为 1 个 worker、2 个活动 slice、shuffle 缓冲 3 个）" %}

#### 3.3 Megatron-Bridge 的文件与检查

Megatron-Bridge 把这份状态存在 checkpoint 目录下：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Megatron-Bridge 保存与恢复 Energon 数据状态的步骤
flowchart TB
    S1["<b>保存：每个 DP rank 一个文件</b><br/>• 只有 tp、pp、cp 都是 0 的 rank 写<br/>• 文件：energon/iter_N/train_dataloader_dprank000.pt<br/>• energon/ 默认放在 checkpoint.save 下"]
    S2["<b>恢复：先数文件</b><br/>• 文件数 ≠ 当前 DP 大小：RuntimeError<br/>• 没有 energon/ 目录：从头读，只打日志"]
    S3["<b>恢复：每个 rank 都加载</b><br/>• TP、CP 组里每个 rank 都有自己的加载器<br/>• restore_state_rank 在 worker 启动之前调用"]
    S4["<b>worker 启动后</b><br/>• 按键重读缓冲区里的样本，重跑 encode_sample<br/>• 从各活动 slice 的 SliceState.current 接着读"]
    S1 -- "训练中断" --> S2
    S2 -- "检查通过" --> S3
    S3 -- "开始迭代" --> S4
```

**说明**：

- 保存时只让 TP、PP、CP 都为 0 的 rank 写，因为同一个 DP 副本里各 rank 的数据流相同（第四章）；恢复时每个 rank 都要加载，因为它们各有一个加载器。
- `dataset.dataloader_save` 不设时默认就是 `checkpoint.save` 下的 `energon/` 子目录，不用额外配置。
- 改了 DP 大小会被拒绝，理由写在报错里：「Resuming would silently change the training data order」。要换，先离线重分（本章第 4 节）。

> [!NOTE] Java 经验参照：Kafka 消费者的 offset
>
> 对得上的部分：按分区记位置。Energon 按 worker 记 slice 与偏移，相当于每个分区一个 offset；torchtitan 按 DP rank 记窗口起点，也是一样的思路。改分区数（改 DP 大小）之后旧 offset 不能直接用，这一点也一样。
>
> 对不上的部分：Kafka 消费者提交的是「处理完的位置」，重启后从那里重新拉，拉过没处理的记录不用另存。Energon 的 shuffle 缓冲让「从磁盘读到哪」和「交给训练到哪」分开了，中间那一百多个样本要单独记下键，恢复时重读。

### 4. 换 DP 大小：Energon 的离线重分

任务从 16 个 DP 副本缩到 8 个时，torchtitan 没有办法接着原来的位置读。Energon 7.4.1 自带一个离线命令，把各 rank 的 worker 状态重新分组：

```bash
# 示意：16 个 DP rank × 16 个 worker → 8 个 DP rank × 32 个 worker
energon checkpoint redist --new-world-size 8 \
    energon/iter_N/train_dataloader_dprank*.pt  new/energon/iter_N/
```

| | 原来 | 重分之后 |
|---|---:|---:|
| DP 副本数 | 16 | 8 |
| 每 rank 的 worker 数 | 16 | 32 |
| 全局 worker 数 | 256 | 256 |

Table: 重分前后的 worker 数（示意）

**说明**：

1. **能重分，是因为样本区间跟着全局 worker 走**（第二章 Energon 分样本那张图的下半）：256 个 worker 的状态原封不动，只是换了归哪个 rank 管。所以全局 worker 数必须能被新的 DP 大小整除，训练配置里的 `num_workers` 也要跟着改成 32。
2. **输出目录里只能有新文件**：Megatron-Bridge 恢复时数文件个数，新旧混在一起会对不上。
3. 从源码看，这个命令认得 Megatron-Bridge 写的文件（外层的 `dataloader_state_dict` 键和 `train_dataloader_dprank000.pt` 这样的编号都保留）；本文没有实际运行过，用之前先拿小数据集试一遍。

> [!NOTE] Energon 8.0.0 的逻辑 worker
>
> Energon 8.0.0 可以在训练开始时用 `WorkerConfig(logical_workers=…)` 固定一个逻辑 worker 数，状态按逻辑 rank 保存；之后换 rank 数或 worker 数，只要新的 worker 总数是逻辑 worker 数的整数倍，就能直接恢复，不用离线重分。7.x 存的 checkpoint 不能用 8.0.0 恢复。Megatron-Bridge v0.8.0 锁定的仍是 7.4.1，没有用上它。

### 5. 两种状态的恢复代价

| | torchtitan（HF 流式 + Grain） | Energon |
|---|---|---|
| 位置的粒度 | 窗口起点（分片号 + 分片内样本序号）+ 窗口内第几个 | 每个活动 slice 的全局样本偏移 |
| 回到位置 | 没有索引：从分片开头读到窗口起点 | 按 `.tar.idx` 直接 `seek` |
| 打乱的缓冲 | 重读整个窗口，用同一个种子再打乱 | 按键重读 shuffle 与打包缓冲里的样本 |
| 改 DP 大小 | `ValueError`，没有重分工具 | 直接恢复报 `RuntimeError`；可先用 `energon checkpoint redist` 离线重分 |
| 裁剪、置空等逐样本的随机 | 由（种子，样本序号）决定，逐样本相同 | 按样本重设种子，逐样本相同 |

Table: torchtitan 与 Energon 恢复数据位置的代价

**说明**：

- **分片越大，没有索引的恢复越慢**。cc12m 的分片 518 MiB，从头读到中间几百 MiB，无所谓。`prepare_dataset_wan.py` 的 `--shard_maxcount` 默认 10,000：720p 的样本 11 MiB 时一个分片约 107 GiB，没有索引的话恢复一次平均要读几十 GiB——这就是视频数据要先 `energon prepare` 建索引的原因之一。
- **有索引也要重填缓冲区**：Wan 配方每个 worker 最多 300 个缓冲样本（shuffle 100、打包 200），恢复时都要重读并重跑 `encode_sample`。这与冷启动时填满缓冲的读量相同，是一次性的。

### 6. 小结

- LLM 的数据位置是一个整数；流式读取的多模态数据，位置是每个 rank、每个 worker 的迭代器状态，还要能还原打乱到一半的窗口或缓冲。
- torchtitan 存窗口起点与窗口内的位置，恢复时重读窗口、用同一个种子打乱；Energon 存位置与缓冲区的键，恢复时按键重读。两者的逐样本随机都能复现，torchtitan 训练卡上的噪声与时间步不能。
- 改了 DP 大小，两者都不能直接恢复；Energon 可以先离线重分。

## 九、三个框架的对照

| | torchtitan v0.5.0（FLUX） | Megatron-Bridge v0.8.0（Wan） | Megatron-Bridge v0.8.0（Qwen3-VL，Energon 路径） | diffusers v0.44.0（训练脚本） |
|---|---|---|---|---|
| 存储格式 | WebDataset，HF `datasets` 流式读 | WebDataset + Energon 索引（`.tar.idx`、`.nv-meta/`） | WebDataset + Energon 索引；图像列表加对话 JSON | HF `datasets`（图像文件夹或 Hub 数据集） |
| 分给各 rank | 按 DP rank 分分片，128 个样本的窗口内打乱 | 全局样本区间分给全局 worker；slice 顺序、16 个 slice 交错读、shuffle 缓冲三层打乱 | 同左 | `accelerate` 的分布式采样器，`shuffle=True` |
| 解码与预处理 | CPU：丢弃短边 < 256、短边缩放、随机裁剪 | 离线：OpenCV 逐帧解码、缩放、默认居中裁剪 | CPU：解码、缩放到 32 的倍数、切 patch、套对话模板 | CPU：缩放、随机或居中裁剪、随机翻转 |
| 数据加载进程 | 一个后台线程，预取 2 个微批 | 每 rank 16 个；TP、CP 组里每个 rank 各读一遍 | 每 rank 2 个；TP、CP 组里每个 rank 各读一遍 | 命令行参数 `--dataloader_num_workers` |
| 冻结编码 | 每步在训练卡上现算（T5 FSDP 分片） | 离线算好；训练时只读 | 没有单独一段，ViT 在模型里现算 | 现算；SDXL 脚本可整集预先算好，`--cache_latents` 只缓存 latent 分布 |
| VAE 随机性 | 每步重新采样 | 默认存均值 | 没有 VAE | `--cache_latents` 存分布，每步采样 |
| CFG 置空 | 数据加载器里换成空文本的 token，各编码器 0.447 | 不做 | 不需要 | SDXL 脚本在预先算好时决定，之后固定 |
| 数据状态 | 每 DP rank 一份 Grain 迭代器状态，进 DCP | `energon/iter_N/` 下每 DP rank 一个文件 | 同左 | SDXL 脚本按步数算出从第几轮开始，那一轮从头读 |

Table: 三个框架的数据管线对照

**说明**：三个框架代表了三个取舍点。torchtitan 什么都现算，管线短、随机性全在，代价是编码器住在训练卡上；Megatron-Bridge 的 Wan 把视频解码与编码全部移到离线，训练时最轻，代价是存储与每轮固定的裁剪；diffusers 面向微调，几十到几万张图，两种缓存都是为了在一张卡上省显存和时间。

## 十、本文小结

1. **WebDataset 用 tar 分片存样本**，顺序读快、不能随机访问；Energon 给每个 tar 建 `.tar.idx` 字节偏移索引，补上了随机访问。torchtitan 按 DP rank 分 cc12m-wds 的 2176 个分片，在 128 个样本的窗口内打乱；Energon 把全局样本区间分给全局 worker，三层打乱。
2. **图像在 CPU 上预处理**：torchtitan 丢掉短边小于 256 的图，短边缩放到 256 后随机裁成方块，交出 float32 的 768 KiB。**81 帧 720p 视频解码后 213.6 MiB**，VAE 编码后 9.23 MiB；冻结编码器又不要每轮重新随机时，视频的解码与编码放到离线。**图文样本**由处理器切 patch，一张 1024² 图的 `pixel_values` 24 MiB，是 uint8 原图的 8 倍。
3. **数据加载进程数** $$W \ge B \cdot t_\text{cpu} / t_\text{step}$$，不够时 GPU 利用率每 $$W$$ 步掉一次底。torchtitan 只有一个后台线程；Megatron-Bridge 的 Wan 在 TP、CP 组里每个 rank 各读一遍，内存是主要上限。
4. **预先算好总是省显存和每步时间**（256² 时 T5-XXL 的 9 GiB 与每步约 0.44 s）；**算力只在数据被用一次以上时才省**，`flux_dev` 配方训 0.7 轮，预先算好全集反而多花约 12 GPU·h。
5. **图像预先算好后存储几乎全是文本嵌入**：256² 时 T5 嵌入 4 MiB 是 latent 的 128 倍，每样本是原始数据的 39 倍，cc12m 全集 42 TiB，读带宽涨 45 倍。视频相反，latent 占大头，每样本 11 MiB，比解码后的像素小 19 倍。图文样本的视觉特征一张 1024² 图 32 MiB，比像素大十倍。
6. **预先算好不影响时间步与噪声**；裁剪位置、VAE 采样、置空会被固定，可以存分布、每样本存几份 latent（图像上几乎免费）、在 latent 上近似增强。**CFG 置空存一份空文本的嵌入、加载时按概率替换**，与现算等价；全零张量不是空文本的嵌入。**三笔账合起来**：视频预先算，图文样本现算，图像看数据训几遍、显存够不够。
7. **断点续训**：LLM 的位置是一个整数；torchtitan 按 DP rank 存窗口起点与窗口内的位置，恢复时重放窗口，裁剪与置空都能复现；Energon 存位置加缓冲区里的样本键，恢复时重读并按样本重设种子。改了 DP 大小，两者都不能直接恢复；Energon 自带离线重分工具。

**配套代码**：量 $$t_\text{cpu}$$ 的完整脚本在 [ai-learning-labs](https://github.com/arganzheng/ai-learning-labs) 的 `multimodal-training-infra/measure_tcpu.py`，CPU 就能跑，需要先下载一个 cc12m-wds 分片。

## 十一、自测

1. torchtitan 默认配置下，一张 700 × 240 的横图会怎样处理？一张 300 × 900 的竖图呢？后者交给训练步的张量形状与字节数是多少？

   <details markdown="1"><summary>答案</summary>
   700 × 240 的高 240 < 256，`_process_cc12m_image` 返回 `None`，样本被丢弃，读取与解码白做。300 × 900 是竖图：宽缩到 256，高 $$\lceil 256 / 300 \times 900 \rceil = 768$$，在高方向随机取 $$[0, 512]$$ 里的上边界裁出 256 × 256，交出 float32 的 $$[3, 256, 256]$$，768 KiB。详见[第三章](#三解码与预处理放在-cpu-还是-gpu)。
   </details>

2. 每 rank 每步 16 个样本，每样本 CPU 时间 50 ms，GPU 每步 0.4 s。至少要几个 worker？只开 1 个时 GPU 利用率是多少？

   <details markdown="1"><summary>答案</summary>
   $$T_b = 16 \times 50 = 800$$ ms，$$W \ge 0.8 / 0.4 = 2$$。只开 1 个时每 0.8 s 才产出一个 batch，GPU 跑 0.4 s、等 0.4 s，利用率 50%。详见[第四章](#四数据加载进程要几个哪些卡去读)。
   </details>

3. torchtitan 把训练分辨率从 256² 改成 1024²，T5 仍是 512 个 token。预先算好后每样本存多少？文本嵌入是 latent 的几倍？

   <details markdown="1"><summary>答案</summary>
   latent $$16 \times 128 \times 128 \times 2 = 512$$ KiB，T5 嵌入 $$512 \times 4096 \times 2 = 4$$ MiB，CLIP 1.5 KiB，合计约 4.50 MiB；文本嵌入是 latent 的 8 倍（256² 时 128 倍）。详见[第六章](#六预先算好要多存多少)。
   </details>

4. 一次训练只过数据 0.5 轮，预先算好 VAE latent 与文本嵌入能省算力吗？能省什么？

   <details markdown="1"><summary>答案</summary>
   不能省算力：每个样本无论现算还是预先算，都只编码一次；预先算整个数据集还会多编码那一半没用上的样本。能省的是训练卡上编码器的显存（T5-XXL 约 9 GiB）和每步的编码时间（默认配置约 0.44 s / 3.78 s），以及 T5 的 FSDP all-gather。详见[第五章](#五编码每步现算还是预先算好能省下什么)。
   </details>

5. 预先算好 FLUX 的文本嵌入之后，要让 20% 的步完全无条件，最省存储又与 torchtitan 现算等价的做法是什么？用全零张量代替行不行？

   <details markdown="1"><summary>答案</summary>
   把 T5 与 CLIP 对 `""` 的输出各算一次存一份（约 4 MiB，全数据集共用），数据加载进程对每个样本的 T5、CLIP 嵌入各以 0.447 的概率独立换成它，两个都换的概率是 20%。因为编码器对 `""` 的输出是确定的，这与现算逐位相同。全零张量不行：空文本的 T5 嵌入不是零，推理时的无条件分支喂的是空文本的嵌入，训练时用全零等于训练了一个推理时用不上的条件。详见[第七章](#七预先算好会固定哪些随机量三类样本怎样选)。
   </details>

6. 一个 Megatron-Bridge 的 Wan 训练任务在 16 个 DP 副本上存了 checkpoint，想换成 8 个 DP 副本接着训，会发生什么？为什么不让这样做？要换该怎么办？

   <details markdown="1"><summary>答案</summary>
   `energon/iter_N/` 下有 16 个 `train_dataloader_dprank*.pt`，当前 DP 大小是 8，`maybe_load_dataloader_state` 抛 `RuntimeError`。每个文件记的是那个 DP rank 的 worker 各自的样本区间、slice 顺序与缓冲区样本键，而样本区间是按「worker 数 × DP 大小」切的；换了 DP 大小，区间全变，硬套旧状态会让训练数据的顺序静默改变（重复或遗漏样本）。要换，先用 `energon checkpoint redist --new-world-size 8` 离线重分，并把每 rank 的 `num_workers` 从 16 改成 32，让全局 worker 数保持 256。详见[第八章](#八断点续训的数据状态)。
   </details>

7. Qwen3-VL 的一条样本带两张 1024² 的图，不缩放。`pixel_values` 共多少字节？语言模型里有多少个图像 token？预先算好这两张图的视觉特征要存多少？

   <details markdown="1"><summary>答案</summary>
   每张图 4,096 个 patch × 1,536 个 float32 = 24 MiB，两张 48 MiB；每 4 个 patch 合成 1 个 token，两张共 2,048 个。视觉特征每张 $$4 \times 1024 \times 4096 \times 2$$ 字节 = 32 MiB，两张 64 MiB。详见[第三章](#三解码与预处理放在-cpu-还是-gpu)、[第六章](#六预先算好要多存多少)。
   </details>

[^q0]: 每样本从约 105 KiB（JPEG 加 caption）变成约 4.03 MiB：T5 嵌入 $$512 \times 4096$$ bf16 是 4 MiB，latent $$16 \times 32 \times 32$$ bf16 是 32 KiB（文本是 latent 的 128 倍），CLIP 池化向量 1.5 KiB；cc12m 全集从 1.07 TiB 变成 42 TiB，读带宽涨约 45 倍。总是省下的是显存（T5-XXL 约 9 GiB 等三个编码器离开训练卡）和每步约 0.44 s 的编码时间；算力只在数据被用一次以上时才省，256² 时按配方的全量重算，编码占一步时间的 12%（1024² 时编码的算力不到 5%），不到一轮的训练里预先算好全集反而多花算力。做不了的是每轮重新随机的增强：随机裁剪与翻转被固定在编码那一次，VAE 后验的采样存均值则没有、存一次采样则固定；CFG 置空要单独存一份空文本的嵌入。时间步与噪声在训练步里抽，不受影响。详见[第五章](#五编码每步现算还是预先算好能省下什么)、[第六章](#六预先算好要多存多少)、[第七章](#七预先算好会固定哪些随机量三类样本怎样选)。

[^q1]: 因为存下来的结果比原始数据大得多，省下的算力却很少。一张 1024² 的图解码后 3 MiB，视觉编码器的输出加 3 路 deepstack 特征是 32 MiB；省掉的 ViT 前向在 H100 上只要约 14 ms，要每张卡约 2.3 GiB/s 的读带宽才换得回来。ViT 或 merger 参与训练时权重每步都变，merger 之后的特征存了也会过期。详见[第六章](#六预先算好要多存多少)、[第七章](#七预先算好会固定哪些随机量三类样本怎样选)。

[^q2]: 先问能不能离线：VAE 与文本编码器冻结、又不需要每轮重新裁剪或重采样帧时（Megatron-Bridge 的 Wan），解码与编码都放到离线，训练时只读每样本 11 MiB 的 latent 与嵌入。要在线解码时，按 $$W \ge B \cdot t_\text{cpu} / t_\text{step}$$ 算每 rank 的 worker 数，再算内存（每 worker 至少一段解码后的视频，81 帧 720p 是 213.6 MiB，乘预取深度与每节点读数据的 rank 数）；CPU 核数或内存不够时用 GPU 的 NVDEC（H100 有 7 个），代价是解出的帧占显存、编码格式受限。worker 不够时 GPU 利用率每 $$W$$ 步掉一次底。详见[第三章](#三解码与预处理放在-cpu-还是-gpu)、[第四章](#四数据加载进程要几个哪些卡去读)。

[^q3]: 要存每个 DP rank 的迭代器状态：torchtitan 存 Grain 迭代器的状态（当前打乱窗口的起点、第几个窗口、窗口里交出了几个、处理过几个样本），按 `dp_rank_k` 分键存进 DCP；Energon 存每个 worker 还没打开的 slice 顺序与 RNG、同时打开的各个 slice 各自的全局样本偏移，以及 shuffle 缓冲与打包缓冲里样本的键，Megatron-Bridge 把它写到 checkpoint 目录的 `energon/iter_N/` 下，每 DP rank 一个文件。不能只存一个整数，是因为流式读取的 WebDataset 没有全局的打乱下标数组：各 rank、各 worker 读的是不同的分片或样本区间，打乱窗口或缓冲里还有读出来没交出去的样本。恢复时 torchtitan 重读窗口、用同一个种子打乱；Energon 按键重读缓冲区样本并按样本重设种子，所以 task encoder 必须对每个样本确定。改了 DP 大小，两者都不能直接恢复；Energon 可以先用 `energon checkpoint redist` 离线重分。详见[第八章](#八断点续训的数据状态)。

[^q4]: LLM 的 `.bin` / `.idx` 能按下标随机读，是因为 token 定长、文档可以首尾相接、读到哪由一个整数决定。多模态样本是压缩过的图像或视频，长短不一，一个样本由图、caption、元数据几个文件组成，不能按字节偏移取出其中一部分；所以通用格式是 WebDataset 的 tar 分片，顺序读。要随机访问就得另建索引：Energon 的 `energon prepare` 给每个 tar 写 `.tar.idx`（每个样本起点的字节偏移），再在 `.nv-meta/` 里记每个分片的样本数与切分。详见[第二章](#二样本怎样存webdataset-分片与-energon)。

[^q5]: 把 T5 与 CLIP 对空字符串 `""` 的输出各算一次、全数据集共用一份（T5 的约 4 MiB），数据加载进程按原来的概率（torchtitan 是每个编码器各 0.447，两个都空 20%）把样本的嵌入换成它。编码器对 `""` 的输出是确定的，所以这与每步现算逐位相同。不等价的做法有两种：在预先算好时就决定置空（diffusers SDXL 脚本），同一批样本永远是无条件的；用全零张量代替（Megatron-Bridge 的 FLUX 适配器），全零不是空文本的嵌入。详见[第七章](#七预先算好会固定哪些随机量三类样本怎样选)。
