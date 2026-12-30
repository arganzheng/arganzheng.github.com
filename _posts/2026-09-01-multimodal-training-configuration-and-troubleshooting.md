---
layout: post
series: multimodal-training-infra
title: "多模态与生成模型训练（09）：配置推导与排障——从模型与数据到一份配置"
subtitle: "Configuration and Troubleshooting: From a Model and a Dataset to a Training Config"
date: 2026-09-01
tags: [Multimodal, VLM, Diffusion, DiT, Video Generation, Training, torchtitan, Megatron, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：Megatron-Bridge v0.7.1 → v0.8.0，torchtitan v0.3.0 → v0.5.0。两个算例的配置与数字不变；排障表里 torchtitan 的几行变了：验证时间不再摊进每步时间，VAE 多存的激活只在编码时出现，梯度累积报错与验证图互相覆盖两条已不存在。

前八篇各处理一步训练里的一段：[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)记账，[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)、[《变长样本》](/variable-length-samples-bucketing-and-packing.html)、[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)、[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)分别处理数据、形状、冻结模块与并行，[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)和[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)处理扩散多出来的几样东西，[《三个框架的对照》](/multimodal-training-frameworks-compared.html)把它们落到源码。这一篇把它们变成两件日常工作：**上线前**，给定模型、数据和 GPU，按什么顺序推出一份配置；**上线后**，吞吐上不去、显存突然爆了、恢复后 loss 跳了，各先看什么。

LLM（Large Language Model，大语言模型）训练的这两件事，[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)和[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)讲过：配置按张量并行、流水线并行、数据并行、上下文并行、micro-batch 与重算的顺序推，排障看 step 时间、各 rank 的计时与 hang。多模态训练在这之上多出几个变量：样本的形状不齐，编码器住在哪，数据加载进程要几个，扩散模型的验证与 EMA。本文用两个算例各推一遍：

1. **Qwen3-VL-8B 在 8 张 H100 上做全量 SFT**（Supervised Fine-Tuning，监督微调）：起点是 Megatron-Bridge 的 `qwen3_vl_8b_sft_2gpu_h100_bf16_config`，数据一半是 512 个 token 的纯文本对话，一半是带三张 1024² 图的样本；
2. **Wan2.1-14B 在 32 张 H100 上预训练**：起点是 `wan_14b_pretrain_8gpu_h100_bf16_config`，数据以 720p、81 帧的视频为主，VAE latent 与文本嵌入离线算好。

本文要回答的核心问题是：

> **一个 VLM 训练任务的 GPU 利用率在 40% 到 90% 之间来回跳，怎样区分是数据加载跟不上，还是各卡负载不均？[^q0] 上线前该采集哪些信号？[^q1] 给定模型、数据与 GPU，配置按什么顺序推，上面两个算例各推出什么？[^q2]**

> **LLM 训练里每一步、每张卡都一样重，按一个样本推出的配置、看一个平均数的监控都够用。多模态训练里这一点不成立：配置要按最重的样本推、按算量均衡，排障要按 rank、按样本形状看，否则数据瓶颈、负载不均和慢卡在平均数上长得一样。**

## 一、总览

本文按**先推、后查、再采**来组织。第二章给出配置推导的七步，第三、四章用两个算例各走一遍；第五章把一步训练的时间拆到两个框架的计时器上，这是排障时读数的坐标；第六章按症状给出区分信号与排查路径，第七章列出前面各篇在源码里发现的问题；第八章是上线前要采的信号清单，第九章用模拟日志练习判别。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：本篇主线：从配置推导的七步到排障与信号清单
flowchart TB
    subgraph DERIVE["先推：配置推导与两个算例（第二至四章）"]
        direction TB
        C2["<b>配置推导的七步（第二章）</b><br/>• 模型与分辨率 → 单样本账 → 编码器放法 → 数据加载进程数<br/>• 分桶与打包 → 并行方式 → 验证与 EMA"]
        C3["<b>案例一：Qwen3-VL-8B 在 8 张 H100 上 SFT（第三章）</b><br/>• 给图像定像素上限<br/>• 一图一文配对，TP 2 × DP 4"]
        C4["<b>案例二：Wan2.1-14B 在 32 张 H100 上预训练（第四章）</b><br/>• 离线编码，数据加载进程从 16 降到 2<br/>• 打包容量 75,600，部分重算，各 DP rank 不同种子"]
        C2 -- "按七步推一个 VLM" --> C3
        C3 -- "换成视频 DiT 再推一遍" --> C4
    end
    subgraph LOCATE["后查：计时器、信号与已知问题（第五至七章）"]
        direction TB
        C5["<b>一步训练的时间记在哪（第五章）</b><br/>• 等数据、前向反向、等最慢的 rank、梯度同步、优化器<br/>• 每一段对应哪个计时器"]
        C6["<b>常见问题的信号（第六章）</b><br/>• 利用率周期性掉底、各卡步时间差大、显存突增<br/>• 恢复后 loss 跳变、步时间周期性变长"]
        C7["<b>源码里发现的问题（第七章）</b><br/>• VAE 建反向图、各 DP rank 同一个时间步<br/>• 不报错，只多花资源"]
        C5 -- "哪一段变了，对应哪类问题" --> C6
        C6 -- "前面各篇读源码发现的具体问题" --> C7
    end
    C8["<b>上线前要采的信号（第八章）</b><br/>• 按 rank、按样本形状<br/>• 告警与故障注入"]
    C9["<b>练习（第九章）</b><br/>• 模拟三类故障的日志并判别"]
    C4 -- "配置跑起来，一步的时间花在哪" --> C5
    C7 -- "要事先采到的数" --> C8
    C8 -- "用模拟日志练判别" --> C9
    classDef derive fill:#e3f2fd,stroke:#1565c0;
    classDef locate fill:#fff3e0,stroke:#b45309;
    classDef collect fill:#e8f5e9,stroke:#2e7d32;
    classDef prac fill:#f5f5f5,stroke:#616161;
    class C2,C3,C4 derive;
    class C5,C6,C7 locate;
    class C8 collect;
    class C9 prac;
```

**说明**：

- **配置推导的七步**：七步各回答什么问题、输出什么（[第二章](#二配置推导的七步)）。
- **案例一：Qwen3-VL-8B**：按七步推一个 VLM 的 SFT 配置，数字沿用前八篇（[第三章](#三案例一qwen3-vl-8b-在-8-张-h100-上-sft)）。
- **案例二：Wan2.1-14B**：换成视频 DiT 的预训练再推一遍（[第四章](#四案例二wan21-14b-在-32-张-h100-上预训练)）。
- **一步训练的时间记在哪**：把一步的时间分成五段并对到计时器（[第五章](#五一步训练的时间记在哪些计时器上)）。
- **常见问题的信号**：五类症状的区分信号与排查路径（[第六章](#六常见问题的信号与排查路径)）。
- **源码里发现的问题**：源码里不报错、只多花资源的问题（[第七章](#七前面各篇在源码里发现的问题)）。
- **上线前要采的信号**：信号清单、告警与故障注入（[第八章](#八上线前要采的信号)）。
- **练习**：用一个纯 Python 脚本模拟三类故障的日志，并按第六章的规则判别（[第九章](#九练习模拟三类故障并判别)）。

### 1. 两个算例

| 算例 | 起点配方 | 卡 | 数据 | 训练的部分 | 不训练的部分 |
|---|---|---|---|---|---|
| Qwen3-VL-8B 全量 SFT | `qwen3_vl_8b_sft_2gpu_h100_bf16_config`（2 卡，TP 2） | 8 × H100，1 台 | 一半 512 个 token 的纯文本对话<br/>一半三张 1024² 图加文本，约 4096 个 token | 全部 8.77B | 无 |
| Wan2.1-14B 预训练 | `wan_14b_pretrain_8gpu_h100_bf16_config`（8 卡，TP 2 × CP 4） | 32 × H100，4 台 | 720p、81 帧的视频为主<br/>latent 与 umT5 嵌入离线算好 | DiT 14.3B | umT5 编码器、3D VAE 编码器（离线） |

Table: 本篇的两个算例

硬件与记账口径沿用[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)：H100 SXM，BF16 稠密峰值 989 TFLOPS，80 GB 显存；MFU（Model FLOPs Utilization，模型算力利用率）取 0.4；节点内 NVLink 的有效带宽取 300 GB/s（单向），节点间每卡一块 400 Gb/s 的 [InfiniBand](# "tip: 数据中心常用的 RDMA 网络，这里按每卡一块 400 Gb/s 网卡、单向约 50 GB/s 估算") 网卡，取 50 GB/s（单向）。显存预算取每卡 72 GiB：H100 的 80 GB 约是 79.6 GiB，留出 CUDA 上下文、NCCL 缓冲与碎片。全篇数字按公式估算，不是实测；代码与配置字段以 Megatron-Bridge v0.8.0、torchtitan v0.5.0 为准。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 配置推导的七步 | LLM 的推导顺序<br/>多模态的七步<br/>为什么按这个顺序 |
| 三 | 案例一：Qwen3-VL-8B SFT | 像素上限<br/>单样本账<br/>数据加载进程<br/>一图一文配对<br/>TP 2 × DP 4<br/>验证与 checkpoint<br/>配置 |
| 四 | 案例二：Wan2.1-14B 预训练 | 离线编码<br/>数据加载进程与内存<br/>打包容量<br/>部分重算<br/>验证、EMA 与随机种子<br/>配置 |
| 五 | 一步训练的计时器 | 五段时间<br/>Megatron-Bridge 与 torchtitan 的计时器 |
| 六 | 常见问题的信号 | 周期性掉底<br/>各卡步时间差大<br/>显存突增<br/>恢复后 loss 跳变<br/>周期性变长 |
| 七 | 源码里发现的问题 | 不报错的问题<br/>启动或恢复时报错的问题 |
| 八 | 上线前要采的信号 | 信号清单<br/>告警<br/>故障注入 |
| 九 | 练习 | `triage_sim.py` |
| 十 | 本文小结 | |
| 十一 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、配置推导的七步

### 1. LLM 训练的配置推导

[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)给的顺序是：

1. **TP**（Tensor Parallel，张量并行）：上限是一个 NVLink 域的卡数；
2. **PP**（Pipeline Parallel，流水线并行）：决定每卡的参数份额与在途激活；
3. **DP**（Data Parallel，数据并行）：用满剩下的卡，选 ZeRO-1 还是 [FSDP](# "tip: Fully Sharded Data Parallel，全分片数据并行：把参数、梯度、优化器状态都按数据并行的 rank 切开")；
4. **CP**（Context Parallel，上下文并行）：序列长到一层激活放不下时才开；
5. **micro-batch 与重算**：先按不重算算显存，放不下再加。

输入只有模型规格、序列长度与卡数。打包之后每条序列一样长、一样重，所以按一个样本推出来的配置对每一步、每张卡都成立。

### 2. 多模态训练的七步

多模态训练在并行方式之前多了四步，之后多了一步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：多模态训练配置推导的七步：每一步的输出是下一步的输入
flowchart TB
    IN["<b>输入</b><br/>• 模型：哪些部分训练、哪些冻结<br/>• 数据：分辨率、时长、图像数的分布，数据过几轮<br/>• GPU：卡数、显存、NVLink 与网络带宽"]
    S1["<b>① 模型与分辨率</b><br/>• 给样本定形状上限：像素、帧数、图像数<br/>• 输出：每个样本的 token 数分布与最大值"]
    S2["<b>② 单样本账（《负载画像》）</b><br/>• FLOPs、训练状态、激活、单样本时间<br/>• 输出：一张卡放不放得下一个最重的样本"]
    S3["<b>③ 编码器放法（《冻结模块放在哪》）</b><br/>• 每卡一份、FSDP 分片、offload、预先算好<br/>• 输出：卡上剩多少显存，存储要多少"]
    S4["<b>④ 数据加载进程数（《数据管线》）</b><br/>• W ≥ B · t_cpu / t_step，再算主机内存<br/>• 输出：每个 rank 的 num_workers"]
    S5["<b>⑤ 分桶与打包（《变长样本》）</b><br/>• 打包容量、桶、按算量均衡<br/>• 输出：一个 micro-batch 最重有多重"]
    S6["<b>⑥ 并行方式（《异构模型怎样切》）</b><br/>• TP、PP、CP、DP，micro-batch，重算<br/>• 按最重的 micro-batch 算显存"]
    S7["<b>⑦ 验证、EMA 与随机种子（《扩散训练目标》《评测》）</b><br/>• 验证的频率与放法，EMA 怎样分片<br/>• 各 DP rank 的时间步与噪声是否独立"]
    IN --> S1
    S1 -- "token 数" --> S2
    S2 -- "冻结部分占多少" --> S3
    S3 -- "数据加载进程里要做的活" --> S4
    S4 -- "样本按什么形状进来" --> S5
    S5 -- "最重的 micro-batch" --> S6
    S6 -- "一步多长" --> S7
```

| 步 | 回答的问题 | 输出 | 依据 |
|---|---|---|---|
| ① 模型与分辨率 | 一个样本最多多少个 token | 像素、帧数、图像数的上限 | [《变长样本》](/variable-length-samples-bucketing-and-packing.html)第二章 |
| ② 单样本账 | 一个样本多少 FLOPs、多少显存、算多久 | 单样本时间；一张卡能不能放下一个样本的激活 | [《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html) |
| ③ 编码器放法 | 冻结的编码器放卡上、分片、offload 还是预先算好 | 卡上剩下的显存；存储量 | [《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)、[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html) |
| ④ 数据加载进程数 | 每个 rank 开几个 worker | `num_workers`；主机内存 | [《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)第四章 |
| ⑤ 分桶与打包 | 样本怎样组成 micro-batch，各卡怎样一样忙 | 打包容量；桶；均衡方式 | [《变长样本》](/variable-length-samples-bucketing-and-packing.html) |
| ⑥ 并行方式 | TP、PP、CP、DP 与 micro-batch、重算 | 并行度；每卡显存；一步的时间 | [《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)、[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html) |
| ⑦ 验证、EMA 与随机种子 | 训练中怎样评测，EMA 放哪，随机数怎样分 | 验证频率与放法；EMA 的显存；种子设置 | [《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)、[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html) |

Table: 配置推导七步的问题、输出与依据

### 3. 为什么按这个顺序

1. **并行方式排在第六步。**前五步决定卡上住着什么（编码器在不在）、一个 micro-batch 最重有多重（像素上限、打包容量、怎样组 batch），并行方式要拿这个最重的 micro-batch 算显存。反过来先定并行再调数据，显存账会随数据的改动一起变。
2. **显存按最重的样本算，步时间按算量的分布算。**LLM 打包之后每条序列一样；VLM 一个 micro-batch 有没有图、有几张，激活差十倍，视频差几十倍。平均样本放得下不说明什么，OOM 发生在最重的那一步。
3. **数据加载进程数是一项配置。**LLM 读的是整数，这一步不用想；多模态的 worker 要解码、缩放或读大样本，进程数要按生产与消费速率算，上限常常是主机内存。
4. **第七步是扩散模型特有的。**验证要生成，EMA 多一份权重，随机种子决定一步里有几个独立的时间步；VLM 这一步只剩验证 loss 与 checkpoint。

### 4. 小结

- LLM 的配置推导只看模型、序列长度与卡数；多模态在并行之前多了像素上限、编码器放法、数据加载进程数、分桶与打包四步，之后多了验证、EMA 与随机种子一步。
- 显存按最重的 micro-batch 算，均衡按算量做。

## 三、案例一：Qwen3-VL-8B 在 8 张 H100 上 SFT

### 1. 模型与分辨率：先给图像定像素上限

Qwen3-VL-8B 由视觉编码器（27 层，宽 1152）、merger 与 Qwen3-8B 语言模型组成，全量 SFT 时三部分都训练。SFT 配方走 Hugging Face 数据集路径（`DirectHFSFTDatasetConfig`），图像处理器由 `AutoProcessor.from_pretrained` 按模型目录里的 `preprocessor_config.json` 构造：最小 65,536 像素，最大 16,777,216 像素（4096²），一张图最多 16,384 个 token（[《变长样本》](/variable-length-samples-bucketing-and-packing.html)第二章）。

| 原图 | 默认上限下的尺寸 | token 数 | 视觉编码器前向 | 上限 1024² 下的尺寸 | token 数 | 视觉编码器前向 |
|---|---|---:|---:|---|---:|---:|
| 1024 × 1024 | 1024 × 1024 | 1,024 | 5.8 TFLOPs | 1024 × 1024 | 1,024 | 5.8 TFLOPs |
| 2048 × 2048 | 2048 × 2048 | 4,096 | 48.2 TFLOPs | 1024 × 1024 | 1,024 | 5.8 TFLOPs |
| 4032 × 3024（手机照片） | 4032 × 3008 | 11,844 | 322 TFLOPs | 1152 × 864 | 972 | 5.4 TFLOPs |

Table: Qwen3-VL-8B 一张图在两种像素上限下的 token 数与视觉编码器前向算量（按公式估算）

**说明**：

1. **一张手机照片比整条序列还长。**默认上限下它是 11,844 个 token，配方的 `seq_length` 是 4096；视觉编码器的前向是 1024² 图的 56 倍，激活不切分时约 45 GiB。训练集里只要混进几张这样的图，就有几步的显存与时间突然翻几倍。
2. **第一个决定是给像素定上限。**`dataset.hf_processor_kwargs` 会原样传给 `AutoProcessor.from_pretrained`，把 `size` 的 `longest_edge` 设成 1024² = 1,048,576，每张图不超过约 1,024 个 token，1024² 的图不受影响。Megatron-Bridge 的 Energon 数据路径默认上限是 1,003,520 像素（1024² 的图变成 961 个 token），是同一个思路。

定了上限，样本只剩两类：512 个 token 的纯文本，与三张图（3,072 个图像 token）加文本、约 4096 个 token 的图文样本。

### 2. 单样本账：一个图文样本 253 TFLOPs

数字取自[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)与[《变长样本》](/variable-length-samples-bucketing-and-packing.html)：

| 样本 | 训练 FLOPs | TP 2 的两张卡上的时间 | 激活（不切分、不重算） |
|---|---:|---:|---:|
| 三张 1024² 图 + 文本，4096 token | 253.0 T（视觉编码器前向 17.4 T，语言模型前向 67.0 T，× 3） | 0.320 s | 32.1 GiB（语言模型 16.9、logits 3.5、视觉编码器 11.7） |
| 纯文本，512 token | 23.5 T | 0.030 s | 2.5 GiB |

Table: Qwen3-VL-8B 两类样本的单样本账（按公式估算，MFU 0.4）

训练状态：配方用 Megatron 的分布式优化器、梯度按 fp32 归约（`grad_reduce_in_fp32=True`），每个参数 bf16 权重 2 字节、fp32 主梯度 4 字节，fp32 主参数与 Adam 的两个矩 12 字节按 DP 切。8.77B 参数不切时 147 GiB，一张卡放不下；**两类样本的激活差 13 倍**，这是后面几步的主线。

### 3. 编码器放法：全量 SFT 没有冻结模块

三个冻结开关（`freeze_language_model`、`freeze_vision_model`、`freeze_vision_projection`）在 SFT 配方里都是 `False`。视觉编码器在训练，它的输出每步随参数变，不能预先算好；它和语言模型一起住在卡上，按与语言模型相同的 TP 切（[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)第三章）。这一步的结论是：没有要安放的冻结模块，卡上的显存全部留给训练状态与激活。

### 4. 数据加载进程数：配方的 2 个够用

按[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)的 $$W \ge B \cdot t_\text{cpu} / t_\text{step}$$：

- $$B$$：全局 batch 32，DP 4，每个 DP rank 每步 8 个样本；
- $$t_\text{step}$$：各 rank 4 个图文样本、4 个文本样本时，计算约 $$4 \times 0.320 + 4 \times 0.030 = 1.40$$ s；
- $$t_\text{cpu}$$：Hugging Face 处理器在 worker 里缩放、归一化、切 patch。**假设**一张 1024² 的图 30 ms（要在自己的机器上量，方法见[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)第四章的练习），平均每个样本 1.5 张图，约 45 ms。

$$W \ge 8 \times 0.045 / 1.40 = 0.26$$，配方的 `num_workers=2` 够用。还有两点要算：

1. **TP 组里每个 rank 都读一遍。**Megatron-Bridge 的 `maybe_load_dataloader_state` 的文档字符串写明「each tensor/pipeline/context rank pulls from its own data iterator」：TP 2 的两个 rank 各有一个数据加载器，读同样的样本、各做一遍处理。每节点 8 个 rank × 2 个 worker = 16 个进程。
2. **内存不是约束。**`pixel_values` 是 fp32，一个三图样本 72 MiB；按 PyTorch 默认每个 worker 预取 2 个 batch、每个 batch 是一个 micro-batch 的 2 个样本，每节点最多 $$16 \times 2 \times 2 \times 72$$ MiB = 4.5 GiB。

### 5. 打包与均衡：各 rank 的图文样本数决定步时间

配方的 `defer_in_batch_packing_to_step=True`：一个 micro-batch 的 2 个样本在训练步里拼成一条 [THD](# "tip: token、head、dim 三维的变长布局：几条样本首尾相接成一条序列，用 cu_seqlens 标出边界") 序列，只在 micro-batch 内部拼，不跨 rank。`dataloader_type="cyclic"` 的采样器（`MegatronPretrainingRandomSampler`，`data_sharding=True`）给每个 DP rank 一段自己的样本区间、各自按轮次打乱，所以**一个 rank 一步分到几个图文样本是随机的**：

| 分配 | 最忙的 rank 的图文样本数 | 步时间（计算） | 比均衡多 |
|---|---:|---:|---:|
| 均衡：每个 rank 4 个 | 4 | 1.40 s | 0 |
| 各 rank 独立抽样（模拟 10 万步的平均） | 5.5 | 1.82 s | 30% |

Table: 每个 DP rank 8 个样本、一半是图文样本时，按随机分配与均衡分配的步时间（按公式估算）

**随机分配时，各卡平均约 23% 的时间在梯度同步处等最慢的 rank**；某一步四个 rank 分到 6、4、3、3 个图文样本时，后三个 rank 的计算只占这一步的 68%、54%、54%。监控上看到的就是 Tensor Core 活跃度与 MFU 每步乱跳：忙碌比例在 50% 到 100% 之间；`nvidia-smi` 的 GPU 利用率却一直很高（第六章第 1 节）。

这批数据只有两类样本，最简单的均衡是**一图一文配对**：按样本元数据里的图像数把数据集分成两池，排成「图文、文本、图文、文本……」的顺序，再用顺序采样器（`dataloader_type="single"`）。`single` 只把数据读一遍、不循环（Megatron-Bridge v0.8.0 `loaders.py` 里只有 `cyclic` 与 `batch` 套 `cyclic_iter`），所以各轮次的顺序要事先拼成一个序列，长度够整个训练要读的样本数。`MegatronPretrainingSampler` 每次取连续的 `micro_batch_size × DP` 个下标，rank $$r$$ 拿其中第 $$2r$$、$$2r+1$$ 个，所以每个 micro-batch 恰好一个图文样本、一个文本样本：

```python title="一图一文配对的样本顺序（示意：两池各自打乱后交替排列；每轮换种子，各轮拼成一个序列）"
import random

def paired_order(n_images, num_epochs, seed=1234):
    with_img = [i for i, k in enumerate(n_images) if k > 0]
    text_only = [i for i, k in enumerate(n_images) if k == 0]
    order = []
    for epoch in range(num_epochs):
        g = random.Random(seed + epoch)
        g.shuffle(with_img)
        g.shuffle(text_only)
        for a, b in zip(with_img, text_only):
            order += [a, b]
    return order
```

**说明**：

- 示意代码省掉了两池样本数不相等时的处理（多出来的样本按比例插进去，或者在下一轮补上），也省掉了把 `order` 包成数据集的那一层；Megatron-Bridge v0.8.0 没有现成的按算量均衡，这一层要自己写。
- 它解决的是**跨 rank 的不均**；数据不只两类时，用[《变长样本》](/variable-length-samples-bucketing-and-packing.html)第七章的做法：按估算算量（token 数与各图 patch 数）分包、跨 rank 做 [LPT](# "tip: Longest Processing Time first，最长任务优先：任务按耗时从大到小排，每次分给当前总耗时最小的机器")。
- 配对还顺带压低了最重的 micro-batch，下一节用得上。

### 6. 并行方式：TP 2 × DP 4，显存按最重的 micro-batch 算

8 张卡、8.77B 参数，候选是 TP 1、2、4。不用 PP：流水线会把视觉编码器整个放在第一段，图像越多第一段越慢（[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)第三章），8B 也不需要它。

每卡训练状态 = $$\frac{P}{\text{TP}} \times \left(2 + 4 + \frac{12}{\text{DP}}\right)$$ 字节；激活按[《负载画像》](/multimodal-training-workload-anatomy-and-cost-ledger.html)的每层每 token 字节数，TP 不开 [SP](# "tip: Sequence Parallel，序列并行：开 TP 时把 LayerNorm、dropout 等不切的部分按序列切开，激活再除以 TP") 时语言模型约三分之一不切，视觉编码器的 SP 总是关的（视觉配置强制 `sequence_parallel=False`）。

| 方案 | 训练状态 / 卡 | 最重的 micro-batch | 激活 / 卡 | 合计 / 卡 | 放得下 72 GiB |
|---|---:|---|---:|---:|---|
| TP 1 × DP 8，mbs 1 | 61.2 GiB | 1 个图文样本 | 32.1 GiB | 93.3 GiB | 否 |
| TP 2 × DP 4，mbs 2（配方的形状） | 36.7 GiB | 2 个图文样本 | 41.3 GiB | 78.0 GiB | 否 |
| TP 2 × DP 4，mbs 2，开 SP | 36.7 GiB | 2 个图文样本 | 35.7 GiB | 72.4 GiB | 临界 |
| TP 2 × DP 4，mbs 1 | 36.7 GiB | 1 个图文样本 | 20.6 GiB | 57.4 GiB | 是 |
| TP 4 × DP 2，mbs 2 | 24.5 GiB | 2 个图文样本 | 29.8 GiB | 54.3 GiB | 是 |
| TP 2 × DP 4，mbs 2，一图一文配对 | 36.7 GiB | 1 个图文 + 1 个文本 | 22.3 GiB | 59.0 GiB | 是 |

Table: Qwen3-VL-8B 全量 SFT 在 8 张 H100 上的每卡显存（按公式估算，不重算）

**说明**：

1. **配方的形状只在最重的那几步放不下。**两个文本样本的 micro-batch 只要 40 GiB，两个图文样本的要 78 GiB：随机分配下，每个 micro-batch 有四分之一的概率是后者，OOM 在训练中途随机出现，平均显存却只有一半。
2. **配方自己的 2 卡（DP 1）连训练状态都要 73.5 GiB**；换到 8 卡、DP 4，分布式优化器把 12 字节分成 4 份，训练状态降到 36.7 GiB。
3. **选 TP 2 × DP 4、mbs 2、一图一文配对。**它和 mbs 1 一样放得下，又保留了 2 个样本拼一条序列的打包（512 个 token 的文本单独成 micro-batch 时矩阵太小，算得慢）；TP 4 也放得下，但每层多一倍的 TP 通信。
4. 一步的时间：每个 rank 4 个 micro-batch、各 0.349 s，计算 1.40 s；配方关了梯度通信与反向的重叠（`overlap_grad_reduce=False`），fp32 梯度的 reduce-scatter 约 44 ms、bf16 参数的 all-gather 约 22 ms，合计约 1.46 s。

### 7. 验证与 checkpoint

VLM 不用 EMA，这一步只剩验证与 checkpoint：

- **验证**：配方每 500 步算 10 个迭代的验证 loss，每个迭代是一个全局 batch 的前向，约等于 1/3 步训练，合计约 3.3 步，占 0.67%。基准题（MMMU 一类）放在 checkpoint 上离线跑（[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)第二章）。
- **checkpoint**：每 500 步一次（约 12 分钟的训练），`torch_dist` 格式存 bf16 权重、fp32 主参数与 Adam 两个矩，每参数 14 字节，共 114 GiB，`fully_parallel_save` 让 8 个 rank 各写约 14 GiB。保存时间 = 114 GiB ÷ 存储的写带宽；**假设**整台机器写 2 GB/s，约 1 分钟、42 步，每 500 步多 8%。存储慢时开 `checkpoint.async_save`，或者拉长间隔。
- **垃圾回收**：配方 `manual_gc=True`，关掉 Python 的自动 GC，每 100 步手动回收一次；这一步会比别的步长一点，是第六章第 5 节「周期性变长」的一个已知周期。

### 8. 写成配置

```bash title="Qwen3-VL-8B 在 8 张 H100 上全量 SFT（Megatron-Bridge v0.8.0，示意：省略了数据集路径与检查点路径）"
torchrun --nproc_per_node 8 scripts/training/run_recipe.py \
  --recipe qwen3_vl_8b_sft_2gpu_h100_bf16_config \
  --step_func qwen3_vl_step \
  model.tensor_model_parallel_size=2 \
  train.global_batch_size=32 \
  train.micro_batch_size=2 \
  dataset.num_workers=2 \
  dataset.dataloader_type=single \
  '+dataset.hf_processor_kwargs={size: {longest_edge: 1048576, shortest_edge: 65536}}' \
  logger.timing_log_level=2 \
  logger.log_memory_to_tensorboard=true
```

**说明**：

- `run_recipe.py` 接受 Hydra 风格的 `KEY=VALUE` 覆盖；`dataloader_type=single` 要配上一节那个按配对顺序排好的数据集，否则只是顺序读；
- `timing_log_level=2` 打开 `batch-generator`、`forward-compute`、`backward-compute` 这些逐 micro-batch 的计时器，第五章要用它们区分数据等待与负载不均，代价是计时器本身的同步让步时间略长，稳定后可以降回 1；
- 显存日志与计时器默认按 min / max 跨 rank 汇总（`timing_log_option="minmax"`）。

### 9. 小结

1. **先定像素上限**：默认处理器下一张手机照片 11,844 个 token、视觉编码器前向 322 TFLOPs；上限 1024² 后不超过约 1,024 个。
2. **全量 SFT 没有冻结模块**，视觉编码器与语言模型一起按 TP 切；worker 按公式 2 个够用。
3. **各 rank 自己抽样时，图文样本数随机，步时间多 30%，最重的 micro-batch 要 78 GiB**；一图一文配对同时解决两件事。
4. 配置：TP 2 × DP 4，mbs 2，一图一文配对，每卡约 59 GiB，一步约 1.46 s。

## 四、案例二：Wan2.1-14B 在 32 张 H100 上预训练

### 1. 模型与分辨率：720p 81 帧，一个样本 75,600 个 token

Wan2.1-14B 的 DiT 有 40 层，宽 5120。一段 720p、81 帧的视频经 3D VAE 压成 $$21 \times 90 \times 160$$ 的 latent，再按 $$1 \times 2 \times 2$$ 打 patch，是 $$21 \times 45 \times 80 = 75{,}600$$ 个 token；文本 512 个 token，只进 cross-attention。数据以这种视频为主，也可能混有 720p 的图（3,600 个 token）与更短或更长的片段，第 5 节处理。

### 2. 单样本账：19.6 PFLOPs，一张卡放不下激活

| 项 | 数 |
|---|---:|
| DiT 一次前向 | 6.52 PFLOPs（attention 占 72%） |
| 训练一个样本（3 倍前向） | 19.6 PFLOPs |
| 全量重算时（4 倍前向） | 26.1 PFLOPs |
| 一个副本 8 卡算一个样本（全量重算） | 8.24 s |
| 激活：不重算 / 全量重算（不切分） | 415 GiB / 39 GiB |
| 训练状态（16 字节 / 参数，不切分） | 213 GiB |

Table: Wan2.1-14B 720p 81 帧一个样本的账（按公式估算，取自《负载画像》）

一个样本的激活在任何重算策略下都超过一张卡，**序列必须切到多卡**：配方的 TP 2 × CP 4 正好一台 8 卡机，一个样本在一个副本里算（[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)第六、七章：CP 4 没有流水线气泡，每步计算的时间是搬 K/V 的 14 倍）。

### 3. 编码器放法：离线算好

umT5-XXL 编码器 5.68B、3D VAE 编码器都冻结。在线编码一个样本约 1.94 GPU·秒（VAE 382 TFLOPs，MFU 取 0.2；umT5 4.85 TFLOPs），只占一个副本算一个样本的 66 GPU·秒的 3%。但同一个副本里 8 个 rank 读的是同一个样本（[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)第四章第 3 节），各自在线编码就是 8 遍，约 15.5 GPU·秒、23%，还要在每张卡上放 umT5 的 10.6 GiB 权重。

离线算好（Megatron-Bridge 的 `prepare_dataset_wan.py` 的做法）的代价：每 100 万段视频约 540 GPU·时的编码、10.5 TiB 的存储（每样本盘上 latent 9.23 MiB 加文本嵌入 1.77 MiB；文本在内存中补到 512 个 token 是 4 MiB）。**数据只过一轮也划算**，因为在线编码的浪费来自副本内的 8 倍重复，不来自数据轮数。

### 4. 数据加载进程数：从 16 降到 2

每个 rank 每个 micro-batch 读 1 个样本，$$t_\text{step}$$ 是 8.24 s；worker 的活是从分片里读 11 MiB、在 `encode_sample` 里打 patch、补齐文本，按秒的十分之一以内算，$$W \ge 1 \times 0.1 / 8.24 \approx 0.01$$。配方的 `num_workers=16` 不是为速率开的，而它的内存代价是：

| 每 rank 的 worker | 每个 worker 的缓冲 | 每节点 8 个 rank 合计 |
|---:|---:|---:|
| 16（配方） | 3.6 GiB | 462 GiB |
| 2 | 3.6 GiB | 58 GiB |

Table: Wan 数据加载进程的主机内存（按《数据管线》的缓冲估算：shuffle 100 个样本 × 11 MiB + 打包 200 个样本 × 13 MiB）

**说明**：每个 worker 都有自己的 shuffle 缓冲与打包缓冲，TP、CP 组里 8 个 rank 又各读一遍，内存按 $$W \times 8$$ 涨。降到 2 个，读速率仍是需求的上百倍，主机内存省下 400 GiB。

### 5. 分桶与打包：打包容量与按形状分阶段

Wan 必须打包（`WanTaskEncoder.batch` 只取 `samples[0]`），配方的 `seq_length` 却是 1024。FFD 装箱遇到比容量长的样本会让它自成一包（[《变长样本》](/variable-length-samples-bucketing-and-packing.html)第五章），所以**在 1024 的容量下，每段 720p 视频、甚至每张 720p 的图都各自一包，打包不起作用**。容量要设成最长的样本：75,600，正好是 $$2 \times \text{CP} = 8$$ 的倍数（每个文档要能均分成 $$2 \times \text{CP}$$ 块）。

容量定了，数据里的其他形状就会和 81 帧视频装进同样大的包：

| 一包（75,600 个 token） | 前向 | 与一段 81 帧视频之比 |
|---|---:|---:|
| 1 段 720p、81 帧 | 6.52 PFLOPs | 1 |
| 2 段 480p、81 帧（65,520 个 token） | 3.35 PFLOPs | 0.51 |
| 21 张 720p 的图 | 2.06 PFLOPs | 0.32 |

Table: 打包容量 75,600 时不同形状的包的算量（按公式估算）

**token 数接近时，视频包是图像包的 3.2 倍**：一步里有的 DP rank 拿视频包、有的拿图像包，后者大部分时间在等。再加上 Megatron-Bridge 的扩散训练一包只采一个时间步（[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)第四章），21 张图共用一个 $$\sigma$$。所以这一步的结论是**按形状分阶段或分步**：图像与低分辨率阶段单独训，720p 视频阶段的数据只含同一档时长与分辨率；做不到时至少让同一步里各 DP rank 拿同一类包。超出容量的片段（例如 121 帧，111,600 个 token）在数据准备时就截掉，否则它会自成一包，突破第 6 节按 75,600 算好的显存。

### 6. 并行方式：一个副本 8 卡，部分重算

32 张卡、每副本 TP 2 × CP 4 = 8 张，DP 4。分布式优化器按 DP × CP 的 16 个 rank 切优化器状态；配方的 `mixed_precision` 把梯度归约设成 bf16（第七章说这个覆盖），每卡训练状态 $$7.15\text{B} \times (2 + 2 + 12 / 16) = 31.6$$ GiB。

激活按每卡算：一层不重算时，一个样本的激活除以 TP × CP 的 8 份，每卡 1.30 GiB；重算的层只存输入，每卡 0.09 GiB；反向时还要再展开一层。

| 重算 | 每卡激活 | 合计 / 卡 | 计算的倍数 | 一个 micro-batch |
|---|---:|---:|---:|---:|
| 全量（配方：`recompute_granularity="full"`、`uniform`、1 层） | 4.9 GiB | 36.5 GiB | 4 × 前向 | 8.24 s |
| 11 层重算、29 层不重算（`block`） | 39.9 GiB | 71.5 GiB | 3.275 × 前向 | 6.75 s |
| 不重算 | 51.9 GiB | 83.5 GiB | 3 × 前向 | 放不下 |

Table: Wan2.1-14B 在 TP 2 × CP 4 下三种重算的每卡显存与时间（按公式估算）

**说明**：

1. **配方的全量重算在 32 卡上留下 35 GiB 空着。**DP 从 1 变成 4 后，优化器状态又分薄了 4 倍（配方自己的 8 卡上训练状态是 46.6 GiB）。
2. **用 `block` 只重算一部分层**：`recompute_method="block"`、`recompute_num_layers=11`，前 11 层重算、后 29 层保留激活，合计 71.5 GiB，压在 72 GiB 的预算之内（预算已给 CUDA 上下文、通信缓冲与碎片留了 7.6 GiB），每个 micro-batch 从 8.24 s 降到 6.75 s，快 18%；实测峰值更高时，把 11 往上加，每多重算一层省约 1.2 GiB。
3. **这个账是按 75,600 个 token 算的**，所以第 5 节的容量与截断是它的前提。

全局 batch：每个副本每步 8 个 micro-batch（与 Megatron-Bridge 公布的 128 卡、GBS 128 的性能测试同样是每副本 8 个），GBS 32，一步约 54 s。配方同样关了梯度通信重叠，bf16 梯度的 reduce-scatter 与参数 all-gather 跨 4 台机器、各约 0.27 s，合计占一步的 1%。

### 7. 验证、EMA 与随机种子

- **验证 loss**：配方每 2000 步算 32 个迭代，每个迭代是一个全局 batch 的前向，约 9.8 步训练，占 0.5%。
- **生成**：Megatron-Bridge 训练中不生成（[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)第三章）。一套 50 个 prompt 的代理集，每段 720p、81 帧、50 步、开 CFG 是 100 次前向，共约 23 GPU·时；每 2000 步（约 30 小时）在另一组卡上异步做一次，平均占 0.8 张卡。完整的 VBench 约 2,166 GPU·时，只在里程碑 checkpoint 上跑。
- **EMA**：Megatron-Bridge 没有。要加的话，按分布式优化器同样的方式切：14.3B × 4 字节，TP 2 × 16 个 rank 分，每卡 1.66 GiB，每步更新约 2 ms；checkpoint 从 186 GiB 涨到 239 GiB。
- **随机种子**：配方只设 `RNGConfig(seed=1234)`，各 DP rank 的默认 CUDA 生成器种子相同（[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)第二章）。DP 4 时，同一步里 4 个副本抽到同样的 $$\sigma$$，形状相同的视频连噪声都逐元素相同：32 个样本只有 8 组独立的 $$(\sigma, \epsilon)$$。**扩到多副本时要打开 `rng.data_parallel_random_init`**；同一副本里的 TP、CP rank 仍然共用种子，这正是要的。

### 8. 写成配置

```bash title="Wan2.1-14B 在 32 张 H100 上预训练（Megatron-Bridge v0.8.0，每台机器上执行，示意：省略了多机启动参数与路径）"
torchrun --nnodes 4 --nproc_per_node 8 scripts/training/run_recipe.py \
  --recipe wan_14b_pretrain_8gpu_h100_bf16_config \
  --step_func wan_step \
  dataset.path=/data/wan_720p_81f_wds \
  dataset.seq_length=75600 \
  dataset.num_workers=2 \
  train.global_batch_size=32 \
  train.micro_batch_size=1 \
  model.recompute_method=block \
  model.recompute_num_layers=11 \
  rng.data_parallel_random_init=true \
  logger.timing_log_level=2
```

**说明**：`dataset.seq_length` 覆盖后，`run_recipe.py` 会把 `model.seq_length` 同步成同一个值；`dataset.path` 指向 `energon prepare` 过的分片目录。

### 9. 小结

1. **编码离线算好**：在线编码时一个副本的 8 个 rank 各编码一遍，浪费 23%；离线每 100 万段 540 GPU·时、10.5 TiB。
2. **worker 从 16 降到 2**：速率只需要不到 1 个，16 个的缓冲要 462 GiB 主机内存。
3. **打包容量从 1024 改成 75,600**，否则每个样本各自一包；按形状分阶段，同一步里的包算量才接近。
4. **32 卡上优化器状态分薄，全量重算可以换成 11 层重算**，快 18%；扩到 DP 4 要打开 `data_parallel_random_init`。

## 五、一步训练的时间记在哪些计时器上

### 1. 一步拆成五段

两个算例的一步可以拆成同样的五段：等数据、前向反向、等最慢的 rank、梯度同步、优化器。下图是案例一在随机分配下的一步（某一步两个 rank 分到 6 个与 3 个图文样本），以及案例二一个副本的一步：

![一步训练在各 rank 上的时间分段与计时器：Qwen3-VL-8B 的两个 rank 与 Wan2.1-14B 的一个副本](/img/in-post/multimodal-training-configuration-and-troubleshooting-step-timers.svg)

{% include anim.html name="multimodal-training-configuration-and-troubleshooting-step-timers-steps" title="案例一的一步里各计时器在 rank 0 与 rank 3 上逐个启停的逐步演示" %}

**说明**：

1. **等数据**在每个 micro-batch 的开头，Megatron-Bridge 记在 `batch-generator` 里。这两个配置都不缺 worker，所以图里看不到它；数据跟不上时它出现在所有 rank 的同一个位置。
2. **前向反向**随样本变：案例一里 rank 0 分到 6 个图文样本，四个 micro-batch 合计比 rank 3 多算 0.87 s，这些时间落在 `forward-compute` 与 `backward-compute` 两个计时器里，这两个计时器的 min 与 max 之差就是各卡的不均。
3. **等最慢的 rank** 不在任何一个以它命名的计时器里。Megatron-Core 的 `all-grads-sync` 计时器在开始时做一次屏障（`barrier_with_L1_time` 默认为真），快的 rank 在屏障上等，这段时间算进 `forward-backward`、不算进 `all-grads-sync`。所以 **`forward-backward` 的 min 与 max 几乎相同，看不出不均**；要看 `forward-compute`、`backward-compute`。
4. **梯度同步与优化器**两个算例都只占 1% 到 5%，配方关了重叠，它们是串行的。
5. 案例二的一步是 8 个 micro-batch 依次算完，只有一个副本内的 8 张卡（它们算的是同一个样本的不同部分）；不均出现在 4 个副本之间，按第四章第 5 节，副本拿到的包形状不同时才有。

### 2. 两个框架的计时器

| 段 | Megatron-Bridge（`timing_log_level`） | torchtitan | 多模态里多出什么 |
|---|---|---|---|
| 等数据 | `batch-generator`（2） | `time_metrics/data_loading(s)`、`data_loading(%)` | 解码、缩放、处理器；每个 TP、CP rank 各读一遍 |
| 冻结编码 | 离线时没有；在线时在前向里 | 在 `FluxModel.preprocess_inputs` 里，没有单独计时 | 文本编码器、VAE、冻结的视觉编码器 |
| 前向、反向 | `forward-compute`、`backward-compute`（2） | 没有单独计时 | 随图像数、分辨率、帧数变 |
| 等最慢的 rank | 在 `forward-backward`（1）里，屏障上 | 没有 | 负载不均时出现 |
| 梯度同步 | `all-grads-sync`（1） | 没有单独计时 | 与 LLM 相同 |
| 优化器 | `optimizer`（包住 `params-all-gather`）、`params-all-gather`（1） | 没有单独计时 | EMA 更新加在这之后 |
| 周期性的活 | `eval-time`、`save-checkpoint`（0） | 验证只有 `validation_metrics/throughput(tps)`，保存没有单独计时 | 验证要生成时最长 |
| 显存 | `log_memory_to_tensorboard` | `memory/max_reserved`、`num_alloc_retries`、`num_ooms` | 随样本形状突增 |

Table: 一步训练各段在 Megatron-Bridge v0.8.0 与 torchtitan v0.5.0 里的计时器

**说明**：

- Megatron-Bridge 的计时器默认按 min / max 跨 rank 汇总（`timing_log_option="minmax"`），**一行日志就能看出各 rank 是否一样**；`all` 选项逐 rank 打印。
- torchtitan 的指标默认只有一个 rank 写（`metrics.save_for_all_ranks=False`），数据等待只看得到这一个 rank 的；`end_to_end(s)` 是一个日志窗口（`log_freq`，默认 10 步，`flux_dev` 设 100）的平均，写日志或验证之后的第一步重新开窗，所以**验证以及落在日志步上的保存都不算在里面**：指标平稳，墙钟时间却变长。验证的耗时可以由 `validation_metrics/throughput(tps)` 反推，FLUX 的这一项数的是 latent 元素：每卡 384 个样本 × 16,384 = 629 万个，除以 tps 就是秒数，读数 3.3 万对应约 192 s。
- 两个框架都不记每个 rank 每步的**样本形状**（图像数、patch 数、token 数）。Megatron-Bridge 的 `qwen3_vl_step` 已经为 FLOPs 统计算出了 patch 的一次和与平方和，但只用于日志里的吞吐；把它们按 rank 记下来，是区分负载不均的关键一列（第八章）。

### 3. 小结

- 一步 = 等数据 + 前向反向 + 等最慢的 rank + 梯度同步 + 优化器，周期性地再加验证、checkpoint、GC。
- 看不均要看 `forward-compute` / `backward-compute` 的 min 与 max，不看 `forward-backward`；看数据要看 `batch-generator` 或 `data_loading`；样本形状要自己按 rank 记。

## 六、常见问题的信号与排查路径

五类症状各有一条最短的排查路径，每个分叉都是一条日志或一个面板就能回答的问题：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
%% 图：五类症状的排查路径：每个分叉用一个按 rank 或按样本形状的信号回答
flowchart LR
    A{"利用率周期性掉底<br/>各 rank 同时等数据？"}
    A -- "是" --> A1["<b>数据加载跟不上</b><br/>• 掉底的周期是 worker 数<br/>• 按公式加 worker，再算主机内存"]
    A -- "否" --> A2["<b>不是数据</b><br/>• 转去看各卡的计算时间"]
    B{"各卡步时间差大<br/>最慢的总是同一个 rank？"}
    B -- "是，与形状无关" --> B1["<b>慢卡</b><br/>• 看 SM 时钟、温度、XID、链路<br/>• 总是流水线第一段：视觉编码器"]
    B -- "否" --> B2["<b>负载不均</b><br/>• 计算时间跟着图像数、patch 数走<br/>• 配对、按算量分包、分阶段"]
    C{"显存突增<br/>峰值在样本最重的那一步？"}
    C -- "是" --> C1["<b>样本形状</b><br/>• 像素、帧数、图像数的上限<br/>• 配对、micro-batch、SP、重算"]
    C -- "否" --> C2["<b>不该有的激活或碎片</b><br/>• 冻结模块的输出 requires_grad<br/>• num_alloc_retries 在涨"]
    D{"恢复后 loss 跳变<br/>样本和中断前接得上？"}
    D -- "否" --> D1["<b>数据状态没恢复</b><br/>• 日志：starts from the beginning<br/>• 训练 loss 先降后回升"]
    D -- "是" --> D2["<b>优化器或学习率状态</b><br/>• grad norm 尖峰，loss 上跳<br/>• lr 是否接上"]
    E{"步时间周期性变长<br/>周期等于哪个间隔？"}
    E -- "验证、保存" --> E1["<b>验证与 checkpoint</b><br/>• eval-time、save-checkpoint<br/>• 生成移到异步，保存改异步"]
    E -- "GC、EMA" --> E2["<b>GC 与降频的 EMA</b><br/>• manual_gc_interval、gc_freq<br/>• EMA 每 k 步更新一次"]
```

### 1. GPU 利用率周期性掉底：数据加载还是负载不均

先问是哪个「利用率」。`nvidia-smi` 与 [DCGM](# "tip: NVIDIA Data Center GPU Manager，从驱动读 GPU 指标的守护进程") 的 GPU 利用率（`DCGM_FI_DEV_GPU_UTIL_RATIO`）是「有 kernel 在跑的时间比例」。[NCCL](# "tip: NVIDIA Collective Communications Library，GPU 集合通信库") 的集合通信 kernel 在等对端时一直占着 GPU，所以：

- **等数据时没有 kernel**，GPU 利用率真的掉下来，而且各 rank 同时掉；
- **等最慢的 rank 时 kernel 在自旋**，GPU 利用率仍是 100%，掉的是 Tensor Core 的活跃度（`DCGM_FI_PROF_TENSOR_UTIL_RATIO`）与 MFU。

所以「GPU 利用率在 40% 到 90% 之间来回跳」先指向主机侧：数据、CPU、GC。如果跳的是 MFU 或 Tensor Core 活跃度、GPU 利用率却一直很高，嫌疑换成负载不均与慢卡。两种情况都要再看按 rank 的计时才能定案：

![三类故障在 rank × step 的忙碌比例上的样子（第九章脚本的模拟数据，示意）](/img/in-post/multimodal-training-configuration-and-troubleshooting-signal-grid.svg)

**说明**：

1. **数据加载跟不上：同一列一起掉。**每格是这个 rank 在这一步里真正在算的时间比例。worker 不够时（这里 $$W = 2$$、一个 worker 做一个 batch 要 3 步的时间），每 2 步所有 rank 一起等一步，那一列全是 49%，其余是 95%；`batch-generator` 的 min 与 max 同时变大。
2. **负载不均：掉的格子每步换地方，跟着图像数走。**格子里括号中是这一步这个 rank 分到的图像数，忙碌比例与它同升同降；`forward-compute` 的 max 与 min 差很多，`batch-generator` 为零。
3. **慢卡：总是同一行满、其他行一起低。**rank 2 每步都是 96%，其余三个都是 83%，与图像数无关；这时 rank 2 的 SM 时钟或温度通常有异常（[《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html#三慢的卡定位是谁为什么慢)）。

对到两个算例：案例一如果 worker 降到 0（数据处理在训练进程里同步做），等数据的 0.36 s 会在每步出现，所有 rank 一起；案例一不配对时是第 2 种，忙碌比例（Tensor Core 活跃度）在 50% 到 100% 之间乱跳；案例二的 4 个副本拿到视频包与图像包混杂时也是第 2 种，只是周期以分钟计。

### 2. 各卡步时间差大：负载不均还是慢卡

LLM 训练里「一个 rank 持续偏慢」几乎就是慢卡（[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)）。多模态训练多了一个同样表现为「某些 rank 慢」的原因：它分到的样本重。区分的办法是把**每个 rank 每步的计算时间**和**它这一步的样本形状**放在一起看：

| 现象 | 负载不均 | 慢卡 | 流水线第一段的视觉编码器 |
|---|---|---|---|
| 最慢的 rank | 每步不同 | 总是同一个 | 总是第一段 |
| 与样本形状的相关 | 强：跟着图像数、patch 数、视频长度 | 无 | 强：跟着这个 micro-batch 的图像数 |
| 硬件指标 | 正常 | SM 时钟低、温度高、XID、链路重放 | 正常 |
| 修法 | 配对、按算量分包、按形状分阶段 | 隔离节点 | 少给第一段几层、视觉编码器单独一组卡（[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)第四章） |

Table: 各卡步时间差大的三个原因与区分信号

**说明**：第三列看起来像慢卡（总是同一组 rank 慢），区别在它与图像数相关、硬件正常。Megatron-Bridge 的 `straggler.log_straggler` 按 rank 报告吞吐的最高与最低者，能指出是哪个 rank，但不知道样本形状；判断要靠第八章那一列按 rank 记下的形状。

### 3. 显存随某些样本突增

| 形态 | 原因 | 区分信号 | 修法 |
|---|---|---|---|
| 尖峰出现在少数步，那一步的样本最重 | 没有形状上限（案例一的手机照片）<br/>两个重样本进了同一个 micro-batch（案例一不配对时 78 GiB）<br/>超出打包容量的片段自成一包（案例二的 121 帧） | 峰值显存与这一步的最大 patch 数、最大 token 数同步 | 像素、帧数、图像数的上限（Energon 路径另有 `max_visual_tokens=16384`，超过就跳过样本）<br/>配对<br/>减 micro-batch、开 SP、加重算 |
| 每步都比账高一个常数 | 不该有的激活：冻结模块没关梯度（第七章）<br/>编码器精度意外是 fp32 | 和样本无关；冻结编码器的输出 `requires_grad` 为真 | 关梯度或放进 `no_grad`；显式设精度 |
| 缓慢上涨 | 碎片 | `num_alloc_retries` 在涨，reserved 比 allocated 高很多 | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`；减少形状种类 |

Table: 显存突增的三种形态

**说明**：多模态训练里**形状的种类本身就多**（每个 micro-batch 的图像数、包里各段的长度都不同），碎片比 LLM 更常见；第一行和第三行常常同时出现。先按第一行把形状收住，第三行通常也跟着缓解。

### 4. 恢复训练后 loss 跳变

LLM 的数据位置是一个整数，恢复几乎不会出错（[《训练数据管线》](/training-data-pipeline-sample-to-token.html#2-megatron位置是一个整数)）。多模态的数据位置分散在每个 rank、每个 worker 的迭代器里（[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)第八章），出错的方式更多：

| 方向 | 可能的原因 | 区分信号 |
|---|---|---|
| 训练 loss 先往下跳、再慢慢回升 | 数据从头读了：读到的是见过的样本 | Energon：rank 0 日志里有 `dataloader starts from the beginning`，或 `datamodule.load_state_dict failed` 的 warning<br/>恢复后第一批样本的键与中断前不接续 |
| 训练 loss 往上跳，grad norm 尖峰 | 优化器状态没加载（Adam 的两个矩从零开始） | grad norm 在恢复后头几步远高于中断前 |
| 训练 loss 平移 | 学习率调度没接上（warmup 重来） | 日志里的 lr 与中断前不连续 |
| 训练 loss 平滑，验证指标跳 | EMA 的步数没恢复，衰减从头预热 | 只有用 EMA 权重的评测变了；diffusers 的 `EMAModel` 要恢复 `optimization_step` |
| 不跳，但逐步复现不了 | 随机数状态没存 | torchtitan 不存 torch 的 RNG：恢复后训练步里抽的时间步与噪声和不中断时不同，统计上无影响；裁剪与置空由 Grain 按样本位置给随机数，能接上 |

Table: 恢复后 loss 变化的方向与原因

**说明**：

1. **最危险的是不报错的那两条**：Energon 状态目录不存在时只打一行日志、从头读；扩散数据模块加载状态失败时只打 warning。两者都要做成告警。
2. **改 DP 大小时**，Energon 与 torchtitan 都会拒绝恢复（`RuntimeError` / `ValueError`）；Energon 有离线命令 `energon checkpoint redist`，把一组状态文件重分到新的 rank 数（Megatron-Bridge 能不能直接读它的输出没有验证过）；案例一用的 `cyclic` 采样器不拒绝，它按新的 DP 大小重新划分样本区间，这一轮里会有样本重复或跳过（读源码得出的结论），loss 看不出跳变。
3. **记下恢复后第一批样本的键**（Energon 的 restore key 是「数据集、全局样本序号」），和中断前日志里最后一批对一下，是唯一直接的证据。

### 5. 步时间周期性变长：验证、checkpoint、GC 与 EMA

| 来源 | 案例一（Megatron-Bridge） | 案例二（Megatron-Bridge） | torchtitan `flux_dev` | 计时器 |
|---|---|---|---|---|
| 验证 | 每 500 步，约 3.3 步 | 每 2000 步，约 9.8 步 | 配方不带；配成每 1000 步、每卡 50 张图时约 51 步，第 1 步也做 | `eval-time`；torchtitan 由验证的 tps 反推 |
| checkpoint | 每 500 步，114 GiB | 每 2000 步，186 GiB | 配方不带；`interval` 默认 500 | `save-checkpoint` |
| GC | 每 100 步 | 每 100 步 | 每 50 步（`gc_freq`） | 无 |
| EMA | 无 | 无（加上后每步约 2 ms） | `optim.ema`，默认关；打开后每步约 5 ms | 无 |

Table: 两个算例与 torchtitan `flux_dev` 的周期性开销（按公式估算）

**说明**：

1. **周期对上了，就找到了来源**：步时间的尖峰每 500 步一次就是验证或保存，每 100 步一次就是 GC。验证与保存的间隔相同（案例一都是 500）时两者叠在同一步，要靠 `eval-time`、`save-checkpoint` 分开；torchtitan 没有这两个计时器，`end_to_end(s)` 里又看不到验证，要用相邻两行日志的时间戳相减看总和。
2. **EMA 每步更新时不是周期性的**，它是一个固定的增量（分片时几毫秒，[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)第六章）；放 CPU 时每步多一次 PCIe 往返，降频成每 $$k$$ 步一次时才变成周期性的尖峰。
3. **生成是周期性开销里最大的一项**：torchtitan 按上表的参数验证，一次约 51 步训练；把生成移到另一组卡上异步做（[《评测与训练中的采样》](/generative-model-evaluation-and-in-training-sampling.html)第六章），训练只付保存 checkpoint 的时间。

### 6. 小结

| 症状 | 先看 | 区分信号 | 修法 |
|---|---|---|---|
| 利用率周期性掉底 | `batch-generator` / `data_loading` 的 min 与 max | 各 rank 同时等数据、周期是 worker 数 → 数据；否则看各卡计算时间 | 加 worker、算内存、离线预处理 |
| 各卡步时间差大 | `forward-compute` / `backward-compute` 的 min 与 max，每 rank 的样本形状 | 跟着形状走 → 负载不均；总是同一个 rank → 慢卡 | 配对、按算量分包、分阶段；隔离节点 |
| 显存突增 | 峰值那一步的最大 patch 数、token 数 | 尖峰随形状 → 形状上限；固定偏高 → 不该有的激活；缓涨 → 碎片 | 上限、配对、重算；关梯度；`expandable_segments` |
| 恢复后 loss 跳变 | 恢复日志、第一批样本的键、grad norm、lr | 先降后升 → 数据从头读；上跳加 grad norm 尖峰 → 优化器状态 | 恢复数据状态；检查 checkpoint 内容 |
| 步时间周期性变长 | 尖峰的周期 | 等于验证、保存、GC、EMA 的间隔 | 异步生成、异步保存、错开间隔 |

Table: 五类症状的排查要点

## 七、前面各篇在源码里发现的问题

> **前面各篇读源码时发现的问题，在训练中各有什么信号？[^q3]**

### 1. 不报错、只多花资源或改变训练的问题

| 问题 | 在哪 | 后果 | 信号 | 修法 |
|---|---|---|---|---|
| VAE 没关梯度，编码不在 `no_grad` 里 | torchtitan `load_ae`、`preprocess_data`（[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)第五章） | 每步为 VAE 编码建反向图；256²、每卡 32 个样本时按结构估算约 15 GiB，编码完、进 DiT 之前释放 | 编码那一刻的显存比账高；分辨率或 batch 大时在编码处 OOM；`img_encodings.requires_grad` 为真 | `autoencoder.requires_grad_(False)`；main 分支已经这样改，v0.5.0 里没有 |
| 各 DP rank 抽到同一个时间步与噪声 | Megatron-Bridge 的种子只加 PP rank，`data_parallel_random_init` 默认关（[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)第二章） | 独立的 $$(\sigma, \epsilon)$$ 个数不随 DP 增长 | 各 rank 打印同一步的 $$\sigma$$，完全相同 | `rng.data_parallel_random_init=true`，或按 DP rank 播种的 `torch.Generator` |
| 一包只采一个时间步 | Megatron-Bridge 流匹配的 `batch_size = latents.shape[0]`，打包后是 1（[《变长样本》](/variable-length-samples-bucketing-and-packing.html)第五章） | 包里的样本越多，独立的 $$\sigma$$ 越少 | 每步独立 $$\sigma$$ 的个数 = micro-batch 数 | 控制每包的样本数（视频阶段一包一段）；把每步独立 $$\sigma$$ 的个数记进日志 |
| 打包容量比样本短 | Wan 配方 `seq_length=1024` | 每个样本自成一包，打包不起作用 | 每包的样本数恒为 1 | 容量设成最长样本（第四章） |
| `mixed_precision` 覆盖 DDP 配置 | Wan 配方 DDP 写 `grad_reduce_in_fp32=True`，`mixed_precision` 写 `False`；`update_config_with_precision_overrides` 用后者覆盖，只打 debug 日志 | 实际按 bf16 归约梯度 | 打印最终的 `cfg.ddp` | 要改就改 `mixed_precision` 的字段 |
| 编码器精度随并行方式变 | torchtitan `self._dtype`：FSDP 分片度大于 1 时 bf16，否则 fp32（[《冻结模块放在哪》](/frozen-encoders-placement-and-precompute.html)第七章） | 单卡调试时 T5 权重 17.7 GiB，条件的数值与多卡不同 | 单卡与多卡的显存、loss 对不上 | 显式设编码器精度 |
| 数据处理只有一个后台线程 | torchtitan `GrainDataLoader`，预取 2 个 micro-batch，没有 worker 进程数可调（[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)第四章） | 解码、缩放重时，一个线程供不上，还与训练主线程抢 GIL | `data_loading(%)` 升高 | 把图像提前缩小或预先算好 latent；加大预取只能抹平抖动 |
| CP 下视觉编码器重复算 | Qwen3-VL `vision_dp_when_cp` 默认关（[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)第五章） | 每个 CP rank 都编码全部图像 | 开 CP 后视觉编码器的时间不降 | `vision_dp_when_cp=True` |
| CP 组内各卡抽到不同的时间步与噪声 | torchtitan `FluxTrainer` 的种子按 `cp`、`dp_shard`、`dp_replicate` 都加偏移（[《扩散训练目标对系统的影响》](/diffusion-training-objective-system-costs.html)第二章） | CP 大于 1 时，同一张图的几段按不同的 $$\sigma$$ 加噪（读源码得出） | 同一 CP 组的各 rank 打印 $$\sigma$$，不相同 | 从 `distinct_seed_mesh_axes` 里去掉 `"cp"` |
| 恢复时数据从头读 | Energon 状态目录不存在只打日志；扩散数据模块加载失败只打 warning（[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)第八章） | 重复训练见过的样本 | 第六章第 4 节 | 把这两行日志做成告警 |
| 缓存按位置取 | diffusers `--cache_latents` 按 `latents_cache[step]` 取，数据加载器 `shuffle=True`（[《数据管线》](/multimodal-training-data-pipeline-decoding-and-latent-caching.html)第七章） | 每张图带自己的 caption 时，第二轮起 latent 与 caption 错开 | 只在多轮、逐图 caption 时出现，loss 不报错 | 按样本键取缓存 |

Table: 前面各篇在源码里发现的、不报错的问题

**说明**：这些问题的共同点是**不报错、loss 照样下降**，只有对着账本才看得出来：显存比账高一个常数、独立的时间步比样本少、打包后每包仍是一个样本。所以第八章的信号清单里有几列不是「性能」而是「账」：每步独立 $$\sigma$$ 的个数、每包的样本数、冻结编码器输出的 `requires_grad`。

### 2. 启动或恢复时就报错的问题

| 报错 | 在哪 | 原因 | 修法 |
|---|---|---|---|
| `num_layers % pp` 断言 | Megatron-Core `get_num_layers_to_build` | Qwen3-VL-235B 配方 94 层、PP 16，没有设 embedding / loss 计入切分（[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)第五章，读源码得出） | 设 `account_for_embedding_in_pipeline_split` 与 `account_for_loss_in_pipeline_split`，或给首末段指定层数 |
| deepstack 断言 | Qwen3-VL `pre_process` 段 | 流水线第一段的语言模型层少于 3 层 | 第一段至少 3 层 |
| 数据状态的 DP 大小不符 | Energon：`RuntimeError`；torchtitan：`ValueError` | 改了 DP 大小后恢复 | 不改 DP；Energon 可以试离线的 `energon checkpoint redist`；或接受从头读 |
| Energon 打包的约束 | Megatron-Bridge 打包文档 | 要求物理 micro-batch 为 1、不支持 PP（[《变长样本》](/variable-length-samples-bucketing-and-packing.html)第五章） | 打包时用 TP、CP，不用 PP |
| 分离部署的约束 | Megatron-Bridge `DistTrainConfig` | 视觉与语言分组时不支持 CP 与 Energon 打包（[《异构模型怎样切》](/heterogeneous-model-parallelism-vlm-and-video-dit.html)第四章） | 二选一 |

Table: 启动或恢复时就报错的配置

### 3. 小结

- 不报错的问题靠账本发现：显存的常数偏差、独立时间步的个数、每包的样本数、编码器的精度。
- 报错的问题集中在流水线切分、恢复时的 DP 大小与打包的约束，配置前按上表核一遍。

## 八、上线前要采的信号

### 1. 信号清单

[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)的三层指标（任务层的 loss、grad norm、step 时间，进程层的每 rank 计时与显存，硬件层的 DCGM）照搬。下表只列多模态训练多出来的，以及在这里含义变了的：

| 信号 | 粒度 | 怎么采 | 诊断哪类问题 | 事后补得上吗 |
|---|---|---|---|---|
| 1. 每步数据等待时间 | 每 rank 每步 | Megatron-Bridge `batch-generator`；torchtitan `data_loading`，`save_for_all_ranks` 打开才有每 rank 的 | 数据加载跟不上 | 补不上 |
| 2. 每步前向、反向时间 | 每 rank 每步 | `forward-compute`、`backward-compute`（`timing_log_level=2`） | 负载不均、慢卡 | 补不上 |
| 3. 每步样本形状：图像数、patch 数与平方和、token 数、各段长度 | 每 rank 每步 | 自己在 step 函数里记（Qwen3-VL 的 step 已算出 patch 统计） | 负载不均、显存突增 | 只能按数据顺序重放，打包与 shuffle 缓冲让它很难对上 |
| 4. 冻结编码的时间 | 每 rank 每步 | 在线编码时自己计时 | 编码器放法是否该改 | 补不上 |
| 5. 显存峰值、`num_alloc_retries` | 每 rank 每步 | `log_memory_to_tensorboard`；torchtitan 的 memory 指标 | 显存突增、碎片 | 补不上 |
| 6. 验证、保存、GC、EMA 各自的耗时 | 每次 | `eval-time`、`save-checkpoint`；其余自己计时 | 周期性变长 | 补不上 |
| 7. 每步独立的 $$\sigma$$ 个数与各 rank 的 $$\sigma$$ | 每步 | 在采时间步处记录均值与个数 | 各 DP rank 同种子、一包一个时间步 | 可以：种子与配置都在 |
| 8. 每包的样本数与算量 | 每包 | 打包处记录 | 打包容量不对、包之间算量差 | 补不上 |
| 9. 恢复事件：数据状态是否加载、第一批样本的键 | 每次恢复 | 恢复日志 | 恢复后 loss 跳变 | 只要日志还在 |
| 10. 冻结编码器输出的 `requires_grad` 与精度 | 启动时一次 | 第一步后断言 | 不该有的激活、精度不一致 | 可以 |
| 11. 配置指纹：最终的并行度、精度、种子、打包容量 | 启动时一次 | 打印覆盖之后的完整配置 | 配置被覆盖（如 `grad_reduce_in_fp32`） | 可以，前提是当时打印了 |

Table: 多模态训练上线前要采的信号

**说明**：

1. **第 3 行是这张表里最重要、也是两个框架都没有的一行。**没有它，第 2 行的不均只能看出「有 rank 慢」，分不清是负载不均还是慢卡；有了它，一个相关系数就能定案（第九章的脚本就是这么判的）。
2. **第 7、8、10、11 行不是性能指标，是账**：它们在 loss 曲线上看不出来，只能事先按配置算出应有的值，再在启动或运行时核对。
3. **补得上的只有配置类的几行**；每 rank 每步的计时、形状、显存都是一次性的，故障发生时没采就没有了。

### 2. 告警

- 任一 rank 的数据等待超过步时间的 5%，或各 rank 同时超过；
- `forward-compute` 的 max / min 超过 1.2，并且与样本形状不相关（慢卡）；相关时记为负载不均，不叫人；
- 任一卡显存峰值超过 90%，或 `num_alloc_retries` 大于 0；
- 恢复日志里出现「starts from the beginning」或数据状态加载失败的 warning；
- 恢复后头 10 步的 grad norm 超过中断前均值的 3 倍；
- 每步独立 $$\sigma$$ 的个数小于样本数（扩散模型、不打包时）；
- 周期性尖峰超过配置的验证与保存时间的 1.5 倍。

### 3. 故障注入

上线前在一个小规模的任务上做三次，每次都要在面板上十分钟内定位：

1. **数据**：把 `num_workers` 改成 0，看数据等待是否在所有 rank 上同时出现；
2. **负载不均**：关掉案例一的配对，看 `forward-compute` 的 min / max 与第 3 行的图像数是否同步；
3. **恢复**：中途停掉任务、删掉 `energon/` 目录再恢复，看告警是否响、第一批样本的键是否断开。

### 4. 小结

- LLM 的三层指标照搬；多模态多出按 rank 的数据等待、前向反向、**样本形状**，以及几项要对账的数：独立 $$\sigma$$ 的个数、每包样本数、冻结输出的梯度标志、最终配置。

## 九、练习：模拟三类故障并判别

下面的脚本按案例一的账（每个 DP rank 8 个样本，三图样本 0.320 s、文本样本 0.030 s）生成 4 个 rank × 12 步的日志，分别注入「数据加载跟不上」「负载不均」「慢卡」，再按第六章的规则判别。纯 Python 标准库，任何机器上都能跑；第六章的 rank × step 图就是用 `simulate` 生成的。

```python title="triage_sim.py：三类故障的模拟日志与判别"
"""三类故障的模拟日志与判别（按公式模拟，不是实测）。
4 个 DP rank × 8 个样本；三图样本 0.320 s、文本样本 0.030 s（TP 2，MFU 0.4）。"""
import random

T_IMG, T_TXT = 0.320, 0.030
RANKS, PER_RANK, STEPS = 4, 8, 12
SYNC = 0.07                      # 梯度 reduce-scatter + 参数 all-gather，不与反向重叠


def simulate(fault, seed=0):
    rng = random.Random(seed)
    log = []                     # 每步每 rank 一条记录
    for step in range(STEPS):
        recs = []
        for r in range(RANKS):
            if fault == "imbalance":             # 各 rank 从自己的区间里抽：图文样本数随机
                n = sum(rng.random() < 0.5 for _ in range(PER_RANK))
            else:                                # 一图一文配对：每 rank 4 个
                n = 4
            compute = n * T_IMG + (PER_RANK - n) * T_TXT
            if fault == "straggler" and r == 2:
                compute *= 1.15                  # 一张降频的卡
            wait_data = 0.0
            if fault == "dataloader" and step % 2 == 1:
                wait_data = 4 * T_IMG + 4 * T_TXT    # W = 2，每 2 步空一步
            recs.append(dict(step=step, rank=r, n_img=3 * n,
                             data=wait_data, compute=compute))
        t_ready = max(x["data"] + x["compute"] for x in recs)
        for x in recs:                           # 快的 rank 在梯度同步处等最慢的
            x["sync_wait"] = t_ready - x["data"] - x["compute"]
            x["step_time"] = t_ready + SYNC
        log.extend(recs)
    return log


def corr(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) ** 0.5
    vb = sum((y - mb) ** 2 for y in b) ** 0.5
    if va == 0 or vb == 0:
        return 0.0
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb)


def triage(log):
    steps = sorted({x["step"] for x in log})
    by_step = [[x for x in log if x["step"] == s] for s in steps]
    # !ref sig-data +1
    data_frac = sum(min(x["data"] for x in g) / g[0]["step_time"]
                    for g in by_step) / len(by_step)
    # !ref sig-spread +4
    spread = 0.0
    for g in by_step:
        hi = max(x["compute"] for x in g)
        lo = min(x["compute"] for x in g)
        spread += (hi - lo) / hi / len(by_step)
    # !ref sig-who
    slowest = [max(g, key=lambda x: x["compute"])["rank"] for g in by_step]
    same_rank = max(slowest.count(r) for r in set(slowest)) / len(slowest)
    # !ref sig-shape
    c = corr([x["compute"] for x in log], [x["n_img"] for x in log])
    if data_frac > 0.05:
        verdict = "数据加载跟不上：所有 rank 同时等数据"
    elif spread < 0.05:
        verdict = "各 rank 一样忙：瓶颈不在数据与负载均衡"
    elif same_rank > 0.8 and c < 0.5:
        verdict = f"慢卡：rank {slowest[0]} 总是最慢，与样本形状无关"
    else:
        verdict = "负载不均：最慢的 rank 每步不同，计算时间跟着图像数走"
    return dict(data_frac=round(data_frac, 3), spread=round(spread, 3),
                same_rank=round(same_rank, 2), corr_img=round(c, 2), verdict=verdict)


if __name__ == "__main__":
    for fault in ["none", "dataloader", "imbalance", "straggler"]:
        print(fault, triage(simulate(fault)))
```

**说明**：

1. [`data_frac`](#sig-data) 取每步**所有 rank 里最小的**数据等待：只有所有 rank 同时在等，才是数据加载跟不上；某一个 rank 等数据而别的不等，是那个 rank 的 worker 出了问题。
2. [`spread`](#sig-spread) 是每步各 rank 计算时间的相对极差，对应 `forward-compute` 的 max 与 min。
3. [`same_rank`](#sig-who) 是「最慢的 rank 是同一个」的步数比例，[`corr_img`](#sig-shape) 是计算时间与图像数的相关系数：前者高、后者低是慢卡，后者高是负载不均。
4. 改动的方向：把 `fault` 组合起来（负载不均加慢卡），看规则在哪种组合下误判；把 `T_IMG` 换成第四章 Wan 的视频包与图像包的时间，看副本之间的不均。

有 8 张 H100 的读者，可以按第八章第 3 节在 Megatron-Bridge 上做真实的注入：`dataset.num_workers=0`、关掉配对、删掉 `energon/` 目录，各自导出 `timing_log_option=all` 的逐 rank 计时，把它们和自己记的样本形状一起喂给 `triage`。

## 十、本文小结

1. **配置推导七步**：模型与分辨率 → 单样本账 → 编码器放法 → 数据加载进程数 → 分桶与打包 → 并行方式 → 验证、EMA 与随机种子。并行方式排在第六步，因为**显存要按最重的 micro-batch 算**，而它由前五步决定。
2. **Qwen3-VL-8B 在 8 张 H100 上 SFT**：像素上限 1024²（默认下一张手机照片 11,844 个 token）；全量训练没有冻结模块；worker 2 个够；各 rank 自己抽样时步时间多 30%、最重的 micro-batch 78 GiB 放不下，**一图一文配对**同时解决；TP 2 × DP 4、mbs 2，每卡约 59 GiB，一步约 1.46 s。
3. **Wan2.1-14B 在 32 张 H100 上预训练**：编码离线（在线时一个副本编码 8 遍，浪费 23%）；worker 从 16 降到 2，主机内存省 400 GiB；**打包容量从 1024 改成 75,600** 并按形状分阶段（视频包是图像包的 3.2 倍）；优化器状态分薄后改成 11 层重算，快 18%；打开 `data_parallel_random_init`。
4. **一步 = 等数据 + 前向反向 + 等最慢的 rank + 梯度同步 + 优化器**；不均看 `forward-compute` / `backward-compute` 的 min 与 max，`forward-backward` 被屏障拉平、看不出来。
5. **区分信号**：各 rank 同时等数据 → 数据；最慢的 rank 每步不同、跟着图像数走 → 负载不均；总是同一个 rank、与形状无关 → 慢卡。GPU 利用率掉底先指向主机侧，因为等通信时 NCCL kernel 照样占着 GPU。
6. **源码里的问题多数不报错**：VAE 建反向图、各 DP rank 同一个时间步、一包一个时间步、打包容量比样本短、精度配置被覆盖；只有对着账本才看得出。
7. **上线前要采**：每 rank 每步的数据等待、前向反向、**样本形状**、显存峰值，周期性活的耗时，以及独立 $$\sigma$$ 的个数、每包样本数、冻结输出的梯度标志与最终配置。

## 十一、自测

1. 案例一里，如果不定像素上限，一张 4032 × 3024 的照片是多少个 token？视觉编码器的前向是 1024² 图的几倍？把 `longest_edge` 设成 1,048,576 之后呢？

   <details markdown="1"><summary>答案</summary>
   默认上限（16,777,216 像素）下缩成 4032 × 3008，按 32 像素一个 token 是 $$126 \times 94 = 11{,}844$$ 个，比配方的 `seq_length` 4096 还长；视觉编码器前向约 322 TFLOPs，是 1024² 图（5.8 TFLOPs）的 56 倍。上限 1,048,576 时缩成 1152 × 864，972 个 token，前向约 5.4 TFLOPs。详见[第三章](#三案例一qwen3-vl-8b-在-8-张-h100-上-sft)。
   </details>

2. 案例一的 TP 2 × DP 4、mbs 2，不配对时为什么会在训练中途随机 OOM？给出两种不改 TP 的修法及各自的每卡显存。

   <details markdown="1"><summary>答案</summary>
   训练状态每卡 36.7 GiB；两个图文样本进同一个 micro-batch 时激活 41.3 GiB，合计 78 GiB，超过 72 GiB 的预算，而两个文本样本只要 40 GiB。随机分配下每个 micro-batch 有四分之一的概率是前者，所以 OOM 随机出现。修法：mbs 1，57.4 GiB；或一图一文配对，最重的 micro-batch 是一个图文样本加一个文本样本，59.0 GiB。详见[第三章](#三案例一qwen3-vl-8b-在-8-张-h100-上-sft)。
   </details>

3. Wan 配方的 `seq_length` 是 1024，用 720p、81 帧的数据训练时打包起什么作用？该设成多少，为什么必须是 8 的倍数？

   <details markdown="1"><summary>答案</summary>
   不起作用：每段视频 75,600 个 token、每张 720p 图 3,600 个 token，都比容量长，FFD 让超长样本自成一包，每包恒为一个样本。应设成最长样本的长度 75,600；CP 4 时每个文档要切成 $$2 \times \text{CP} = 8$$ 块做负载均衡的分配，长度必须是 8 的倍数，75,600 正好是。详见[第四章](#四案例二wan21-14b-在-32-张-h100-上预训练)。
   </details>

4. Megatron-Bridge 的日志里，`forward-backward` 的 min 与 max 几乎相等，能说明各卡负载均衡吗？该看什么？

   <details markdown="1"><summary>答案</summary>
   不能。`all-grads-sync` 计时器开始时做一次屏障（`barrier_with_L1_time` 默认为真），快的 rank 在屏障上等最慢的 rank，这段等待算进 `forward-backward`，所以它在各 rank 上几乎相同。要看 `timing_log_level=2` 的 `forward-compute`、`backward-compute` 的 min 与 max。详见[第五章](#五一步训练的时间记在哪些计时器上)。
   </details>

5. 4 个 rank 的计算时间每步都有一个比其他慢 15%，怎样判断是慢卡还是负载不均？流水线并行时第一段总是最慢又说明什么？

   <details markdown="1"><summary>答案</summary>
   看两件事：最慢的是不是每步同一个 rank，它的计算时间和这一步分到的图像数（patch 数）是否相关。同一个 rank、与形状无关、SM 时钟或温度异常 → 慢卡；最慢的 rank 每步不同、跟着图像数走 → 负载不均。流水线第一段总是最慢、且随 micro-batch 的图像数变，是视觉编码器建在第一段造成的，不是慢卡，修法是少给第一段几层或把视觉编码器单独放一组卡。详见[第六章](#六常见问题的信号与排查路径)。
   </details>

6. 一个 Wan 训练任务恢复之后，训练 loss 先比中断前低了一截，几百步后慢慢回到原来的水平，grad norm 正常。最可能是什么原因？去哪找证据？

   <details markdown="1"><summary>答案</summary>
   数据状态没恢复、从头读了：模型见过开头那些样本，在它们上的 loss 更低，读到新数据后回升；优化器状态没恢复会表现为 loss 上跳与 grad norm 尖峰，与此不符。证据：rank 0 的日志里有 `dataloader starts from the beginning`（checkpoint 下没有 `energon/` 状态目录），或扩散数据模块的 `datamodule.load_state_dict failed` warning；恢复后第一批样本的 restore key 与中断前不接续。详见[第六章](#六常见问题的信号与排查路径)。
   </details>

7. 案例二从 8 卡（DP 1）扩到 32 卡（DP 4）、不改随机种子设置，GBS 32 的一步里有几组独立的 $$(\sigma, \epsilon)$$？为什么？

   <details markdown="1"><summary>答案</summary>
   8 组。配方只设 `seed=1234`，`data_parallel_random_init` 默认关，各 DP rank 的默认 CUDA 生成器种子相同；每个副本一步依次算 8 个 micro-batch、每个抽一次，4 个副本抽到的是同样的 8 个 $$\sigma$$，720p 81 帧的视频形状相同，噪声也逐元素相同。打开 `rng.data_parallel_random_init` 后是 32 组。详见[第四章](#四案例二wan21-14b-在-32-张-h100-上预训练)、[第七章](#七前面各篇在源码里发现的问题)。
   </details>

[^q0]: 先分清是哪个利用率：`nvidia-smi` / DCGM 的 GPU 利用率是「有 kernel 在跑」的时间比例，等数据时没有 kernel，它真的掉，而且各 rank 同时掉；等最慢的 rank 时 NCCL kernel 在自旋，它仍是 100%，掉的是 Tensor Core 活跃度与 MFU。所以 GPU 利用率来回跳先指向主机侧（数据、CPU、GC）。再看两个按 rank 的信号定案：一是每步的数据等待（Megatron-Bridge 的 `batch-generator`、torchtitan 的 `data_loading`），所有 rank 同时变大、周期等于 worker 数，就是数据加载跟不上，按 $$W \ge B \cdot t_\text{cpu} / t_\text{step}$$ 加 worker 并算内存；二是各 rank 每步的计算时间（`forward-compute`、`backward-compute` 的 min 与 max，不是被屏障拉平的 `forward-backward`）与这一步分到的样本形状，最慢的 rank 每步不同、计算时间跟着图像数走，就是负载不均（案例一随机分配时步时间多 30%），修法是一图一文配对或按算量分包；总是同一个 rank、与形状无关，是慢卡。详见[第五章](#五一步训练的时间记在哪些计时器上)、[第六章](#六常见问题的信号与排查路径)。

[^q1]: LLM 训练的三层指标照搬，再加：每 rank 每步的数据等待、前向与反向时间、样本形状（图像数、patch 数与平方和、token 数、包里各段长度）、冻结编码的耗时（在线编码时）、显存峰值与 `num_alloc_retries`；验证、checkpoint、GC、EMA 各自的耗时；以及几项要对账的数：每步独立 $$\sigma$$ 的个数与各 rank 的 $$\sigma$$、每包的样本数与算量、恢复时数据状态是否加载与第一批样本的键、冻结编码器输出的 `requires_grad` 与精度、覆盖之后的最终配置。其中样本形状一列两个框架都没有，却是区分负载不均与慢卡的关键；每 rank 每步的计时、形状、显存事后都补不上。详见[第八章](#八上线前要采的信号)。

[^q2]: 七步：① 模型与分辨率（定像素、帧数、图像数上限）→ ② 单样本账（FLOPs、训练状态、激活、时间）→ ③ 编码器放法（每卡一份、分片、offload、预先算好）→ ④ 数据加载进程数（$$W \ge B \cdot t_\text{cpu} / t_\text{step}$$，再算主机内存）→ ⑤ 分桶与打包（容量、桶、按算量均衡）→ ⑥ 并行方式（按最重的 micro-batch 算显存）→ ⑦ 验证、EMA 与随机种子。Qwen3-VL-8B 在 8 张 H100 上全量 SFT：像素上限 1024²；没有冻结模块；worker 2 个；一图一文配对；TP 2 × DP 4、mbs 2，每卡约 59 GiB，一步约 1.46 s；每 500 步验证 loss 约 0.7%、checkpoint 114 GiB。Wan2.1-14B 在 32 张 H100 上预训练：编码离线；worker 从 16 降到 2；打包容量 75,600、按形状分阶段；TP 2 × CP 4 × DP 4，11 层重算，每卡约 72 GiB，一步约 54 s；打开 `data_parallel_random_init`；生成放到异步代理评测，约 0.8 张卡。详见[第二章](#二配置推导的七步)、[第三章](#三案例一qwen3-vl-8b-在-8-张-h100-上-sft)、[第四章](#四案例二wan21-14b-在-32-张-h100-上预训练)。

[^q3]: 多数不报错，只能对着账本发现：torchtitan v0.5.0 的 VAE 没关梯度、编码不在 `no_grad` 里，编码那一刻多约 15 GiB（256²、32 个样本），进 DiT 前释放，冻结编码器的输出 `requires_grad` 为真；torchtitan 打开 CP 后同一样本的几段抽到不同的 $$\sigma$$；Megatron-Bridge 各 DP rank 种子相同，各 rank 打印的 $$\sigma$$ 完全相同；扩散训练一包只采一个时间步，每步独立 $$\sigma$$ 的个数等于 micro-batch 数；Wan 配方 `seq_length=1024`，每包恒为一个样本；Wan 配方的 `mixed_precision` 把 DDP 的 fp32 梯度归约覆盖成 bf16，只打 debug 日志；torchtitan 编码器精度随 FSDP 分片度是否大于 1 变，数据处理只有一个后台线程，解码重时 `data_loading(%)` 升高；CP 下不开 `vision_dp_when_cp` 时视觉编码器的时间不随 CP 降；Energon 数据状态缺失或加载失败时只打日志、从头读。会报错的集中在流水线切分（94 层 / PP 16、deepstack 要求第一段至少 3 层）、恢复时改了 DP 大小与打包的约束。详见[第七章](#七前面各篇在源码里发现的问题)。
