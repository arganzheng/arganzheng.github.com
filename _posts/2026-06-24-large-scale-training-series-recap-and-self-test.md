---
layout: post
series: large-scale-training
title: "大规模训练工程（15）：系列总结与通关自测"
subtitle: "Large-Scale Training Engineering: Series Recap and Final Self-Test"
tags: [Megatron, DeepSpeed, Distributed Training, AI, AI-Infra]
catalog: true
date: 2026-06-24 20:00:00
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文引用的是 Megatron Core 0.21.0、torchtitan v0.5.0、DeepSpeed v0.20.4。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

十四篇正文回答了一个问题：**一个千卡训练任务，怎么配、怎么跑满、怎么跑一个月不倒**。

- **怎么配、怎么跑满**：从[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)到[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html)。先算清一张卡上放什么、每个 step 传什么，再定并行度，最后把实测比预期少的 MFU 找回来。
- **怎么不倒**：从[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)到[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)。把状态存下来，停了能接上，慢了、错了能找到，loss 跳了能处理。

本文不讲新内容，做三件事：

1. 把十四篇压成一张表与十四段回顾。
2. 列出贯穿全系列的四条线。
3. 给一套通关自测：判断与计算、跨篇综合、面试题。

各篇末尾的自测检验的是这一篇读懂了没有，这里检验的是十四篇能不能连起来用。

> **读完这十四篇，你应该能回答哪些问题？[^q0] 哪些数字与结论要记住？[^q1] 怎么判断自己是「读过」还是「掌握」了？[^q2]**

## 一、总览

训练任务的全部状态是四样东西：参数、梯度、优化器状态、激活。并行策略决定它们放在哪张卡上，checkpoint 把其中两样写到存储，容错在一部分卡消失之后重建它们，稳定性保证它们的数值不跑飞。每一篇都是先用公式算，再到源码里找到同一个系数。

| 篇 | 问题 | 一句话结论 | 必记 |
|---|---|---|---|
| [《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html) | 70B 在一张 H100 上要多少字节、多少 FLOP？ | 三种状态跟参数量成正比，激活跟 token 数成正比 | 每参数 16 字节<br/>激活每层 $$34sbh$$<br/>每 token $$6N + 6Lsh$$ |
| [《并行策略全景》](/parallelism-strategies-which-state-to-shard.html) | 每种并行切什么，传多少，走哪条链路？ | 每个「切」对应一种通信；难重叠又量大的放最近 | $$2N$$ 与 $$3N$$ 个元素<br/>气泡 $$\frac{p-1}{vm}$$<br/>TP → CP → PP → DP |
| [《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html) | 一个 bf16 参数存在哪，何时通信？ | 完整参数常驻，只切优化器状态 | 常驻 $$2 + 4 + 12/N_d$$ 字节 |
| [《DeepSpeed》](/deepspeed-architecture-and-source-guide.html) | 同一个参数在 ZeRO-3 里呢？ | 平时只有碎片，用到才拼 | 常驻 $$16/N_d$$ 字节 |
| [《torchtitan》](/torchtitan-architecture-and-source-guide.html) | 同一个参数在 torchtitan 里呢？ | 常驻 fp32 分片，它就是主参数 | 常驻 $$16/N_d$$ 字节 |
| [《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html) | 三家差多少，该选谁？ | 留着完整参数就只传一遍，不留就每个 micro-batch 都传 | 一遍 6、6、8 字节 / 参数 |
| [《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html) | 70B 放进 1024 张 H100，并行度怎么定？ | 按 TP → PP → DP → CP 逐个定，每步都用显存和通信验算 | TP8 / PP4 / DP32<br/>每卡 54.6 GB<br/>预期 42% |
| [《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html) | MFU 只有 32%，缺的 10 个点在哪？ | 拆成七项，先修配置，再查硬件，最后碰结构 | 5.81 s 对 4.43 s |
| [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html) | checkpoint 停多久，多久存一次，换卡数能读吗？ | 停多久看聚合带宽；磁盘上记的是在完整张量里的位置，所以能换卡数 | $$\tau_{opt} = \sqrt{2\delta M}$$<br/>405B 落盘 5.7 TB |
| [《容错与弹性（上）》](/fault-tolerance-fast-recovery.html) | 一次故障丢多少时间，先缩短哪一段？ | 先缩短保存停顿，再看 hang 的比例决定缩短重启还是检测 | $$M = $$ 5 万小时 / 卡数<br/>watchdog 默认 615 s |
| [《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html) | 不报错的慢卡和错卡怎样找？ | 慢看计算时间，错靠重跑 | 校验点在归约之前 |
| [《训练稳定性》](/training-stability-loss-spikes.html) | loss 跳了，怎样归因，怎样处置？ | 五种成因的差别在 loss 之外的曲线上 | 回退约 100 步，跳过 200–500 个 batch |
| [《训练数据管线》](/training-data-pipeline-sample-to-token.html) | 样本号怎样变成 token，重启后怎样接上？ | 每一步都由种子和配置决定，存一个位置就能接上 | `consumed_train_samples` |
| [《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html) | 停住了怎样找到缺席的 rank，变慢了怎样找到原因？ | 信号要在开训前采好；先看 step 还走不走，再分两条路查 | 1 个 MFU 点约 4.4 万美元 |

Table: 十四篇的问题、结论与必记

拿 70B、1024 张 H100 的任务走一遍，上一格的结果是下一格的输入：

![一个 70B、1024 卡任务的账单：每参数 16 字节共 1.13 TB，每卡 54.6 GB，step 下限 1.86 s，预期 4.43 s 即 MFU 42%，保存停顿 10 s 时每 31 分钟存一次，有效训练时间约 98.7%，1 个 MFU 点约 4.4 万美元](/img/in-post/large-scale-training-recap-ledger-chain.svg)

其余各章的安排：

| 章 | 内容 |
|---|---|
| 二 | 逐篇回顾：核心问题、结论、必记、常见误解 |
| 三 | 贯穿全系列的四条线与概念表 |
| 四 | 常见误区 |
| 五 | 通关自测：A 判断与计算 10 题、B 跨篇综合 5 题、C 面试题 8 题、D 掌握判据 |
| 六 | 下一步 |

Table: 本文的章节安排

## 二、逐篇回顾

### 1. 训练任务的状态解剖：显存账与 MFU

**核心问题**：一个 70B 参数、序列长 8192 的模型，参数与优化器状态要多少字节？一层的激活要多少？每个 token 要多少 FLOP？

**结论**：

- **为什么是 16 字节**：bf16 参数 2、bf16 梯度 2、fp32 主参数 4、Adam 两个矩 8。主参数不能省，bf16 存不下每步的小更新。Megatron 默认用 fp32 累加梯度，是 18。
- **激活跟 token 数走**：标准块每层 $$sbh(34 + 5as/h)$$，FlashAttention 去掉第二项。
- **FLOP**：一个参数对一个 token 前向 2、反向 4，再加注意力的 $$6Lsh$$。除以卡数和峰值就是 step 的下限。
- **80 GB 里能放张量的只有 61–72 GiB**，其余给 CUDA context、NCCL 和碎片。

**必记**：

- 8B、70B、405B 的常驻状态：128 GB、1.13 TB、6.49 TB。
- 70B、$$s = 8192$$、$$b = 1$$：每层 2.28 GB；Llama 的块 2.72 GB。
- 449 GFLOP / token；4M token、1024 卡的下限 1.86 s。

**常见误解**：「`nvidia-smi` 显示 78 GB，就是张量占了 78 GB」。它还包含分配器缓存和 CUDA context，张量占多少要看 `memory_allocated`。

### 2. 并行策略全景：每种并行切的是哪种状态

**核心问题**：每种并行把哪种状态切开，因此多了多少通信，走哪条链路，能不能和计算同时进行？

**结论**：

- **DP 系**：ZeRO-1 切优化器状态，ZeRO-2 再切梯度，通信都是每个 step $$2N$$；ZeRO-3 再切参数，每个 micro-batch $$3N$$。都能和计算重叠，可以走节点间。
- **模型并行系**：TP 切矩阵，每层都要同步激活，留在 NVLink 域内（8 卡机器是一个节点，NVL72 是一个机柜）；CP 切序列，传 K、V；PP 按层切，通信最少，代价是气泡；EP 切专家，每层 all-to-all。
- **放哪一层**：难重叠又量大的放最近，能重叠的放远。

**必记**：

- ZeRO-3 有 $$m$$ 个 micro-batch：$$3Nm$$；推迟归约 $$(m+2)N$$；再加前向后不释放 $$2N$$。
- 气泡：不交错 $$\frac{p-1}{m}$$，交错 $$\frac{p-1}{vm}$$。
- 405B（TP 8 / PP 16 / DP 128）每个 step：TP 237 GB 走 NVLink，DP 12.6 GB、PP 1.07 GB 走 IB。

**常见误解**：「长上下文把 TP 开大就行」。TP 切的是隐藏维，已经到了节点内的上限 8；切序列的是 CP。

### 3. Megatron-LM：按模型结构切

**核心问题**：一个 bf16 参数在 Megatron 里存在哪里，什么时候通信，它的 fp32 主副本在哪张卡上？

**结论**：

- **参数**：一个 DP 副本的 bf16 参数全部放进连续 buffer，从不释放。
- **梯度**：累加进 fp32 的 `main_grad`，在最后一个 micro-batch 里逐 bucket 归约，和反向重叠。
- **主副本**：按 buffer 的区间切成 $$1/N_d$$；更新后的 bf16 参数在下一个 step 的前向里补齐。

**必记**：

- 8 路时常驻 7.5 字节 / 参数。
- 每个 step 通信一遍，6 字节 / 参数。

**常见误解**：「参数没有切，所以显存省不下来」。优化器状态占 16 字节里的 12，切掉它就省了大头。

### 4. DeepSpeed：从优化器状态切起

**核心问题**：同一个参数在 ZeRO Stage 3 里存在哪里，什么时候拼回来，什么时候释放？

**结论**：

- **参数**：平时只有 $$1/N_d$$ 的 `ds_tensor`，`param.data` 是空张量。
- **拼回与释放**：module 边界的 hook 触发 all-gather，按第一个 micro-batch 记下的顺序预取；近期不再用就释放。
- **主副本**：在优化器的扁平分区里，每张卡更新自己那段再写回 `ds_tensor`。

**必记**：

- 8 路时常驻 2 字节 / 参数，另加临时的完整参数。
- 每个 micro-batch 通信一遍，6 字节 / 参数。
- 活着的参数达到 1e9 个元素（默认）后停止预取，这不是显存上限：1.5B 模型实测最高 2.44 GB，因为预取是整个参数一起取的。

**常见误解**：「参数不见了」。`param.shape` 读出来是 `(0,)`，是因为在 hook 之外；要看完整的值用 `GatheredParameters`。

### 5. torchtitan：用 PyTorch 原生原语组合并行

**核心问题**：同一个参数在 torchtitan 里存在哪里，什么时候拼回来，什么时候释放？

**结论**：

- **参数**：常驻的是 fp32 分片，每张卡一份，互不重叠；它同时就是主参数。
- **临时的 bf16**：每层前向之前转精度、all-gather，算完释放；反向之前再来一次。
- **声明与执行分开**：TP 的布局写在配置里，流水线先排成一张动作表再执行。

**必记**：

- 8 路时常驻 2 字节 / 参数。
- 每个 micro-batch 通信一遍，8 字节 / 参数，因为梯度按 fp32 归约。

**常见误解**：「FSDP2 比 FSDP1 通信少」。次数和量都一样，变的是每个参数保留了自己的身份，能和 TP、checkpoint 组合。

### 6. 三个框架对比：Megatron-LM、DeepSpeed 与 torchtitan

**核心问题**：同一个模型、同样多的卡，三个框架在显存和通信上各差多少，差在哪一步，该选哪一个？

**结论**：

- **差在哪一步**：完整的 bf16 参数和 fp32 梯度留不留在卡上。留着，每个 step 只传一遍；不留，每个 micro-batch 都传。
- **怎么选**：模型不能改写，选 DeepSpeed；放得下、要跑得最快，选 Megatron；要切参数或者常改并行策略，选 torchtitan。
- **ZeRO-3 和 FSDP2 的条件**：每个 micro-batch 的计算要够长，累积次数多并不能摊薄通信。

**必记**：

- 常驻：7.5、2、2 字节 / 参数。
- 4 个 micro-batch 时每个 step 的通信：6、24、32 字节 / 参数。

**常见误解**：「累积多步就能摊薄 FSDP 的通信」。默认设置下，每个 micro-batch 都要重新取一遍参数。

### 7. 千卡配置与调优（上）：并行度怎样一步步算出来

**核心问题**：70B、1024 张 H100、序列长 8192、每 step 4M token，TP、PP、DP、CP 和 micro-batch 各取多少，要不要重计算，预期多少 MFU？

**结论**：

- **TP 8**：只能走 NVLink，开到节点内的上限。
- **PP 4，每个 stage 交错成 4 块**：放得下，气泡只有 4.7%。
- **DP 32，用 ZeRO-1**：每卡每个 step 只有 4096 个 token，FSDP 的参数通信摊不薄。
- **CP 1，不重计算**：序列长 8192 用不着 CP，显存也够。

**必记**：

- 每卡 54.6 GB = 静态 14.1 + 在途激活 32.5 + 开销 8。
- $$b = 2$$ 时 87.1 GB，放不下。
- 七项预算相加 3.84 s（48%），加 0.59 s 余量，目标 4.43 s（42%）。

**常见误解**：「TP 取 4 可以省通信」。每卡要放的参数翻倍，只有不交错的 PP16 放得下，气泡约 47%。

### 8. 千卡配置与调优（下）：缺的 MFU 怎样找回来

**核心问题**：预期 42%，实测只有 32%，缺的 10 个点去了哪里，先修哪一项？

**结论**：

- **七项**：气泡、没重叠的通信、重计算、数据等待、kernel 效率、CPU 发射、慢卡。前六项一份 trace 就能量，慢卡要比多个 rank。
- **先修哪一项**：先修配置，再查硬件，最后碰结构。
- **怎样藏通信**：DP 的归约与反向重叠；TP 把矩阵乘和通信切成小块交替做，前提是开 SP。

**必记**：

- 构造的例子里，缺的 10 个点：配置约 7，慢卡约 2，气泡和数据等待各约半个。
- FP8 只加快矩阵乘，step 时间降 15–19%。

**常见误解**：「FP8 让训练快一倍」。矩阵乘只占 step 的一半左右，通信、气泡和其他 kernel 都不变。

### 9. 分布式 checkpoint：格式、异步保存与重分片恢复

**核心问题**：405B 的 checkpoint 要让训练停多久？异步写的代价是什么？剩 15 个节点时能不能直接加载？

**结论**：

- **停多久**：每张卡写自己的分片，时间由存储的聚合带宽决定。
- **多久存一次**：$$\tau_{opt} = \sqrt{2\delta M}$$，最小浪费 $$\sqrt{2\delta/M}$$。
- **异步的代价**：主机内存里多一份；改参数之前要拷完；下一次保存之前要写完。
- **15 个节点**：能直接读，磁盘上记的是每一块在完整张量里的位置。要人决定的是 global batch 和数据位置。

**必记**：

- 落盘每参数 14 字节（Megatron）或 12 字节（FSDP2）；405B 是 5.7 TB，16K 卡时每卡 350 MB。
- 写盘：500 GB/s–1 TB/s 时 6–11 s，100 GB/s 时约 57 s，一个 rank 写要 19–95 分钟。
- 各种停顿下的间隔和浪费见[「多久存一次」](/distributed-checkpoint-format-async-save-and-resharding.html#三多久存一次)的表。

**常见误解**：「写完数据文件就算存好了」。提交标记最后才写，没有它的目录不能当 checkpoint 用。

### 10. 容错与弹性（上）：训练停了，怎样最快恢复

**核心问题**：一次故障从发生到追回进度要多久，检测、重启、加载、重算各占多少，先缩短哪一段？

**结论**：

- **一次故障的代价**：检测 $$T_d$$ + 重启 $$T_r$$ + 加载 $$T_l$$ + 平均重算 $$\tau/2$$。
- **有效训练时间**：$$G = \dfrac{1 - (T_d + T_r + T_l + \tau/2)/M}{1 + \delta/\tau}$$。
- **先缩短哪一段**：保存要停几分钟，先缩短 $$\delta$$。到了十秒量级，hang 不到故障的一半先缩短重启，超过一半先缩短检测。
- **三种恢复方式**：整体重启；作业内重启，热备节点顶上；副本组，只停坏的那一组。

**必记**：

- 16K 卡、停顿 10 s：崩溃约 11 分钟，hang 约 21 分钟。
- 16K 卡的 $$G$$：慢存储同步保存 71%–76%，停顿降到十秒量级 87%–92%，再缩短检测与重启 92.6%–93.6%。范围对应 hang 占故障的 100% 到 0。
- 1024 卡同样几种方案是 93.8%–98.8%。

**常见误解**：「作业内重启不用重建进程」。进程、CUDA、communicator 照样全部重建，省的是等超时和等调度器补节点。

### 11. 容错与弹性（下）：训练没停，怎样找出慢的卡和算错的卡

**核心问题**：一张卡慢了，所有 rank 的 step 时间都一样长，怎样知道是哪一张？结果算错了，怎样分清是卡还是数据？

**结论**：

- **慢卡**：step 时间各 rank 都一样。比计算时间，终点取在最后一个梯度算完的时刻。
- **先怀疑什么**：每步换 rank，查数据长短；固定一批，查切分；固定一张卡，才查硬件。
- **算错的卡**：在梯度归约之前校验。用同样的数据和随机数重跑：原地重跑结果变了，是偶尔算错；换卡才变，是原来那张卡坏；都不变，不是硬件。

**必记**：

- Llama 3 的 419 次意外中断里，静默数据错误有 6 次，占 1.4%。

**常见误解**：「重跑结果一样，卡就没问题」。一直算错的卡原地重跑也一样，要换一张卡才看得出。

### 12. 训练稳定性：loss 跳了，怎样归因和处置

**核心问题**：第 137,000 步 loss 从 2.1 跳到 4.8，是数据、学习率还是数值精度？回退到哪一步，跳过多少？

**结论**：

- **五种成因**：学习率看 param norm 的增速；logit 增长看最大 logit；坏数据看最大 loss 在哪个 rank；优化器状态看 grad norm 的低平台；bf16 看梯度里零的个数。
- **曲线给嫌疑，重跑给结论**：每次只改一样。
- **四种处置**：裁剪一直开着；跳过一步挡单个坏 batch；已经造成影响就回退加跳过；学习率、精度、logit 增长要改配置。

**必记**：

- PaLM：回退约 100 步，跳过 200–500 个 batch。
- Megatron 用 `--iterations-to-skip` 跳过的步不推进学习率调度器：数据位置照常前进，学习率晚同样的步数。
- 每 100 步存一次时，一次处置作废约 150–250 步。
- max attention logit 单调升过 100 是 logit 增长的信号。

**常见误解**：「平均 loss 没动，就没有问题」。128 个 rank 里一个是 11.2，平均只从 2.10 升到 2.17，要看各 rank 的最大值。

### 13. 训练数据管线：一个样本号怎样变成 token

**核心问题**：一个样本号经过哪几步变成 GPU 上的一行 token？任务重启或换了卡数，怎样一个不多、一个不少地接上？

**结论**：

- **怎样变成 token**：按权重选来源，查 `shuffle_index`、`sample_index`、`document_index`，得到文档片段，按字节偏移读出 token，再切给各 rank。
- **怎样接上**：存「训练已用掉的样本数」，预取了还没用的不算。Megatron 存一个整数，换卡数也能接；torchtitan 按 DP rank 存迭代器状态，换了 DP 数会报错。
- **什么时候拖慢训练**：需要的带宽只有几 MB/s，慢在读放大或者并发不够。

**必记**：

- 对象存储上整块读，读放大可达 9.5 万倍，先把文件拷到本地。
- 种子、混合比例、行长、数据文件，换了哪一样都不报错，但样本已经不同。

**常见误解**：「存了数据加载器的状态，就能换卡数」。要看存的是全局的样本数，还是每个 rank 的迭代器状态。

### 14. 长时训练的可观测与运维

**核心问题**：开训前要采哪些信号，什么情况才叫醒人？训练停住了，怎样找到缺席的那个 rank？step 从 12 秒变成 40 秒，没有报错，十分钟内怎样找到原因？

**结论**：

- **采什么、什么时候叫醒人**：任务层看最近一步完成的时刻和 MFU，进程层看每个 rank 的计算时间，硬件层看时钟、XID 和链路错误。没人处理就会一直损失 GPU 小时的才叫醒人。
- **停住了**：把各 rank 的 Flight Recorder 记录按序号对齐，第一个对不上的地方就是缺席的那次通信；没有留下记录的 rank 多半就是嫌疑人。
- **变慢了**：先比各 rank 的计算时间。集中在少数 rank，查那几张卡；人人都慢，依次查数据、CPU 侧、网络。

**必记**：

- 按 2.5 美元 / 卡时：1024 卡一天 6.1 万美元；1 个 MFU 点是 30 天任务的 0.71 天，约 4.4 万美元。
- 告警加值班手册，每次 hang 省约 30 分钟；每月最多值 1.9 万美元（1024 卡）或 480 万美元（16K 卡）。

**常见误解**：「日志还在滚，训练就在跑」。hang 的时候所有指标停在最后一个值，不会变坏。

## 三、贯穿全系列的几条线

### 1. 状态线：四种状态在哪里、多少字节、怎样存、怎样重建

任何一个训练系统的问题，都可以先问四句：哪种状态，多少字节，在哪张卡，什么时候动。下图每一行是一种状态，每一列是一篇（或一组）对它做的事：

![四种状态与各篇的关系：四行是参数、梯度、优化器状态、激活，八列是状态解剖、并行策略、框架四篇、分布式 checkpoint、容错与弹性上下篇、训练稳定性、可观测与运维各自对它们做的事](/img/in-post/large-scale-training-recap-state-grid.svg)

- **只有两种状态要存**：参数和优化器状态。梯度和激活每个 step 都会重算，所以落盘是 14 或 12 字节，不是 16。
- **去掉 DP 的复制之后，字节数和并行度无关**：这是换卡数还能读回的前提。
- **第五样东西是数据位置**：它几乎不占字节，但缺了它，重启之后走的就不是同一条曲线。它由[《训练数据管线》](/training-data-pipeline-sample-to-token.html)讲。

### 2. 算账线：从字节算到钱

每一篇往账上加一项：

| 量 | 由什么决定 | 在哪一篇 |
|---|---|---|
| 每卡显存 | 状态字节 + 在途激活 + 开销 | [《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)、[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html) |
| 通信量 | 切哪种状态、每个 step 几个 micro-batch | [《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)、[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html) |
| step 时间与 MFU | 理论下限 + 七项损失 | [《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)、[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html) |
| 保存间隔 $$\tau$$ | 停顿 $$\delta$$ 与故障间隔 $$M$$ | [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html) |
| 有效训练时间 $$G$$ | 检测、重启、加载、重算、保存停顿 | [《容错与弹性（上）》](/fault-tolerance-fast-recovery.html) |
| 钱 | MFU 与 $$G$$ 的乘积 | [《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html) |

Table: 算账线上的六个量

全系列的 $$\delta$$、$$M$$、$$\tau$$ 只有一张表，在[「多久存一次」](/distributed-checkpoint-format-async-save-and-resharding.html#三多久存一次)一章，按单卡 MTBF 5 万小时算：16K 卡 $$M = 3.05$$ h，1024 卡 48.8 h。其他地方用到的间隔和浪费都从那里取。

各量的依赖关系（箭头表示「决定」）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：算账线各量的依赖：状态和激活决定配置，配置决定 MFU；落盘字节决定保存间隔，再决定有效训练时间；两边相乘是钱
flowchart TB
    S["<b>常驻状态</b><br/>• 每参数 16 或 18 字节"] --> P["<b>并行配置</b><br/>• TP、PP、DP、micro-batch"]
    A["<b>激活</b><br/>• 每层 34sbh"] --> P
    P --> C["<b>通信量</b>"]
    P --> B["<b>气泡</b><br/>• (p-1)/(vm)"]
    C --> MFU["<b>MFU</b>"]
    B --> MFU
    S --> K["<b>落盘字节</b><br/>• 每参数 14 或 12 字节"]
    K --> D["<b>保存停顿 $$\delta$$</b><br/>• 同步：写完为止<br/>• 异步：拷到主机内存为止"]
    MT["<b>故障间隔 $$M$$</b><br/>• 单卡 MTBF 除以卡数"] --> T
    D --> T["<b>保存间隔</b><br/>• $$\tau_{opt} = \sqrt{2\delta M}$$"]
    T --> G["<b>有效训练时间 $$G$$</b>"]
    TD["<b>检测、重启、加载</b>"] --> G
    MT --> G
    MFU --> H["<b>GPU 小时与钱</b>"]
    G --> H
```

### 3. 框架线：同一个对象的三个名字

三个框架要做的事是同一套：把四种状态装进容器，把 rank 组织成进程组，把状态写到磁盘，在故障后重建。同一个对象在三家里各有一个名字：

| 对象 | Megatron Core 0.21.0 | DeepSpeed 0.20.4 | torchtitan v0.5.0 | 讲它的篇 |
|---|---|---|---|---|
| 进程组 | `RankGenerator` 枚举，以 `ProcessGroupCollection` 传递 | 委托 `mpu`，或克隆 world | `DeviceMesh` 的几张视图 | 框架四篇 |
| 常驻的参数 | 连续 buffer 里的 bf16 视图，不释放 | $$1/N_d$$ 的 bf16 碎片 `ds_tensor` | $$1/N_d$$ 的 fp32 DTensor | 框架四篇 |
| 梯度 | fp32 `main_grad`，bucket 满了归约 | bf16，填满桶后归约进扁平分区 | 反向后归约成 fp32 分片 | 框架四篇 |
| fp32 主参数 | 按 buffer 区间切成 $$1/N_d$$ | 优化器里的扁平分区 | 就是常驻的那份参数 | 框架四篇 |
| checkpoint | 手写全局坐标；换 TP / PP 要用 `fully_reshardable` | 每 rank 一份，换卡数先转 universal | 直接用 DCP | 《分布式 checkpoint》 |
| 数据位置 | 一个整数，可以换 DP 数 | 只有课程学习有状态 | 每个 DP rank 的迭代器状态，不能换 DP 数 | 《训练数据管线》 |
| 找慢卡 | `StragglerDetector` | 无 | 可接 NVRx 的 `Detector` | 《容错与弹性（下）》 |
| 找错卡 | `RerunStateMachine` | 无 | `SDCReplayer`，默认关 | 《容错与弹性（下）》 |

Table: 同一个对象在三个框架里的名字

对照着看，能分清两类东西：

- **分布式训练本身的要求**：主参数要以 fp32 存在某处；ZeRO 每一级切哪种状态；落盘字节与并行度无关。
- **框架的选择**：用连续 buffer 还是碎片，用命令行参数还是 Python 配置，自己写全局坐标还是让 DTensor 记。

### 4. 运维线：停了、慢了、错了、跳了

后六篇处理的是四种情况，按「有没有报错」分开：

| 情况 | 怎样发现 | 怎样处置 | 在哪一篇 |
|---|---|---|---|
| 停了 | 崩溃几秒就知道；hang 只能靠超时，或者看 step 有没有前进 | 重启，从最近一份完整的 checkpoint 接上 | [《容错与弹性（上）》](/fault-tolerance-fast-recovery.html) |
| 慢了 | 各 rank 的计算时间，不是 step 时间 | 每步换 rank 查数据，固定一张卡查硬件 | [《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html) |
| 算错了 | 归约之前的数值校验 | 重跑两轮分清原因，隔离坏卡 | [《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html) |
| loss 跳了 | loss 之外的几条曲线 | 裁剪、跳过、回退、改配置 | [《训练稳定性》](/training-stability-loss-spikes.html) |

Table: 四种情况的发现与处置

- **四种处置都离不开恢复点**：[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)给出状态，[《训练数据管线》](/training-data-pipeline-sample-to-token.html)给出数据位置。
- **四种发现都离不开事前的采集**：[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)把信号、告警和步骤收进一份值班流程。

### 5. 概念对照

| 概念 | 各篇分别做了什么 |
|---|---|
| 每参数 16 / 18 字节 | 《训练任务的状态解剖》给出系数<br/>《并行策略全景》决定每样切给谁<br/>框架四篇落到三种容器<br/>《分布式 checkpoint》去掉梯度，成 14 / 12 字节 |
| 激活与 micro-batch | 《训练任务的状态解剖》给公式<br/>《并行策略全景》讲在途的 micro-batch 数<br/>《千卡配置与调优（上）》按在途 95 层算出 32.5 GB |
| 通信 $$2N$$ / $$3N$$ | 《并行策略全景》推导，并算梯度累积下的次数<br/>《三个框架对比》换成字节比较<br/>《千卡配置与调优（上）》据此不选 FSDP |
| 气泡 | 《并行策略全景》推导<br/>《千卡配置与调优（上）》用交错压到 4.7%<br/>《千卡配置与调优（下）》在时间线上认出它 |
| MFU | 《训练任务的状态解剖》给定义<br/>《千卡配置与调优》上篇算预期、下篇拆差额<br/>《长时训练的可观测与运维》给每个点标价 |
| $$\delta$$、$$M$$、$$\tau$$ | 《分布式 checkpoint》推导并列表<br/>《容错与弹性（上）》放进有效训练时间的公式 |
| 慢卡 | 《千卡配置与调优（下）》把它列为第七项损失<br/>《容错与弹性（下）》定位是谁、为什么 |
| 换卡数恢复 | 《分布式 checkpoint》：模型和优化器能直接读<br/>《训练数据管线》：数据位置看怎样记 |
| 回退 | 《容错与弹性（上）》：故障后被动回退，平均 $$\tau/2$$<br/>《训练稳定性》：loss 跳了主动回退 |

Table: 贯穿全系列的概念

## 四、常见误区

| 误区 | 为什么错 | 正确的说法 | 出处 |
|---|---|---|---|
| bf16 训练每参数 2 字节，70B 只要 140 GB | 忘了梯度、fp32 主参数与 Adam 的两个矩 | 每参数 16 或 18 字节，70B 是 1.13 TB 起 | [《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html) |
| 开重计算后 MFU 上去了 | 多算的 FLOP 只计入 HFU | 全量重计算时 HFU 是 MFU 的 4/3 倍 | [《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html) |
| TP 通信量最大，所以最贵 | 贵在难和计算重叠，不只在量 | TP 留在节点内；DP 量也不小，但能藏在反向里 | [《并行策略全景》](/parallelism-strategies-which-state-to-shard.html) |
| ZeRO-2 比 ZeRO-1 多通信 | all-reduce 本来就是 reduce-scatter 加 all-gather | 一个 micro-batch 时都是 $$2N$$；ZeRO-3 才是 $$3N$$ | [《并行策略全景》](/parallelism-strategies-which-state-to-shard.html) |
| torchtitan 常驻一份 bf16 参数 | FSDP2 常驻的是 fp32 分片 | bf16 只在用到的那一层临时存在 | [《torchtitan》](/torchtitan-architecture-and-source-guide.html) |
| 三个框架显存不同，是因为算法不同 | 同一级 ZeRO，三家的常驻字节几乎一样 | 差在默认选了哪一级、留不留完整的参数和梯度 | [《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html) |
| 千卡上用 FSDP 代替 PP，没有气泡更快 | 每卡每个 step 只有 4096 个 token，参数通信摊不薄 | 这组规格选 PP + ZeRO-1 | [《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html) |
| PP 切得越深，激活越少 | 第一个 stage 同时留着多个 micro-batch 的激活 | 减少激活的是 micro-batch、SP、CP 和重计算 | [《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html) |
| 重叠的开关打开了，通信就藏住了 | bucket 太大、多余同步、CPU 发得晚都会让它不发生 | 在 trace 上确认 | [《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html) |
| checkpoint 大小随 TP / PP / DP 变 | 并行度只决定切成几块 | 唯一的字节数不变 | [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html) |
| 大任务一定要异步保存 | 最小浪费只看停顿有多长 | 写盘十秒左右时同步就够；存储慢、被共用、要存得更密时才非异步不可 | [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html) |
| 有效训练时间低，就把间隔缩短 | 停顿不变时缩短间隔，只是多付保存的代价 | 先缩短停顿 | [《容错与弹性（上）》](/fault-tolerance-fast-recovery.html) |
| step 时间长的那张卡就是慢卡 | step 时间被集合通信拉齐，各 rank 一样 | 比计算时间 | [《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html) |
| 慢卡就是坏卡，隔离即可 | 多数是数据长短或切分不均 | 先看是不是每步换 rank | [《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html) |
| loss 跳了就是脏数据 | 数据只是五种成因之一 | 看 loss 之外的曲线，再用重跑确认 | [《训练稳定性》](/training-stability-loss-spikes.html) |
| 开了梯度裁剪，坏 batch 就没有影响 | 裁剪限制大小，不管方向，优化器状态仍被改 | 要没有余波，就跳过这一步更新 | [《训练稳定性》](/training-stability-loss-spikes.html) |
| 恢复时没有报错，数据就接上了 | 种子、混合比例、行长或数据文件变了，样本号指向的内容就变了，不会报错 | 恢复时比对启动参数和数据文件的校验和 | [《训练数据管线》](/training-data-pipeline-sample-to-token.html) |
| GPU 利用率 100% 说明训练正常 | hang 时 NCCL kernel 在自旋，利用率照样 100% | 看 step 有没有前进 | [《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html) |

Table: 常见误区与正确说法

## 五、通关自测

### A. 判断与计算（10 题）

1. Llama 3 405B（$$N = 405.85$$B）用 Megatron 默认路径（fp32 累加梯度）训练，常驻状态多少字节？它的 checkpoint 落盘多少？两个数为什么不同？

   <details markdown="1"><summary>答案</summary>

   常驻 $$18N \approx 7.3$$ TB（16 字节口径是 6.49 TB）；落盘 $$14N \approx 5.7$$ TB——checkpoint 不需要梯度（每 step 重算），只存 bf16 参数 + fp32 主参数 + 两个矩。

   </details>

2. Llama 3 8B（$$h = 4096$$、$$a = 32$$）、$$s = 8192$$、$$b = 2$$，按论文的标准层（系数 34）算，用 FlashAttention 时一层激活多少？不用呢？

   <details markdown="1"><summary>答案</summary>

   $$34sbh = 34 \times 8192 \times 2 \times 4096 \approx 2.28$$ GB（$$b = 1$$ 的 1.14 GB 翻倍）；不用 FlashAttention 要加 $$5as/h = 5 \times 32 \times 8192 / 4096 = 320$$，$$(34 + 320)/34 \approx 10$$ 倍，约 24 GB 一层。

   </details>

3. FSDP2 设 `reshard_after_forward=False`，只有一个 micro-batch 时每 step 通信量与每参数显存各变成多少？

   <details markdown="1"><summary>答案</summary>

   通信从 $$3N$$ 个元素回到 $$2N$$（省掉反向前的 all-gather）；有 $$m$$ 个 micro-batch 时还要推迟归约、累积期间不重新分片，一个 step 才是 $$2N$$。显存不再是 $$16/N_d$$，参数在前向后仍完整驻留，等于 ZeRO-2 的 $$2 + 14/N_d$$ 字节 / 参数。

   </details>

4. Llama 3 405B 用 TP 8 / PP 16 / DP 128，global batch 16M token、$$s = 8192$$、$$b = 1$$：$$m$$ 多少？非交错气泡占理想时间与总时间各多少？这与论文在 16384 卡上报告的 41% MFU 相容吗？

   <details markdown="1"><summary>答案</summary>

   16M / 8192 = 2048 条序列，DP 128 每路 16 条，$$m = 16$$；气泡 $$\frac{p-1}{m} = 15/16 = 94\%$$（相对理想时间），占总时间 $$15/31 = 48\%$$——光这一项就让 MFU 的上限只剩 52%，很难相容，stage 要再切成几块交错执行。

   </details>

5. [《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)的候选 B（TP8 / PP2 / DP64，$$v = 4$$）如果把 micro-batch 改成 $$b = 2$$：$$m$$ 与气泡率各多少？显存还放得下吗？

   <details markdown="1"><summary>答案</summary>

   $$m = 512 / (64 \times 2) = 4$$，气泡 $$\frac{1}{4 \times 4} = 6.25\%$$，是 $$b = 1$$ 时 3.1% 的两倍。第一个 stage 在途仍是 90 层，激活翻倍 30.8 → 61.6 GB，加静态 27.3 GB 与开销 8 GB 约 97 GB，80 GB 放不下。这组规格不重计算只能取 $$b = 1$$。

   </details>

6. 同步分片写 $$\delta = 60$$ s：16K 卡（$$M = 3.05$$ h）与 1024 卡（$$M = 48.8$$ h）的 $$\tau_{opt}$$ 与最小浪费各多少？

   <details markdown="1"><summary>答案</summary>

   16K 卡：$$\sqrt{2 \times 60 \times 10986} \approx 1148$$ s ≈ 19 min，浪费 $$\sqrt{120/10986} \approx 10.5\%$$。1024 卡：$$\sqrt{2 \times 60 \times 175781} \approx 4593$$ s ≈ 77 min，浪费 $$\sqrt{120/175781} \approx 2.6\%$$。同一个 $$\delta$$ 在千卡上可以接受；在 16K 卡上要么改异步，要么提高存储的聚合带宽。

   </details>

7. [《容错与弹性（上）》](/fault-tolerance-fast-recovery.html)的场景 A：16K 卡、同步保存 $$\delta = 300$$ s、故障全是 hang 所以 $$T_d = 600$$ s、$$T_r = 300$$ s、$$T_l = 120$$ s，有效训练时间 70.8%。只把 $$T_d$$ 压到 60 s、其余不动，$$G$$ 变成多少？说明了什么？

   <details markdown="1"><summary>答案</summary>

   $$M = 10986$$ s，$$\tau = \sqrt{2 \times 300 \times 10986} \approx 2567$$ s，$$\tau/2 \approx 1284$$ s。分子 $$1 - (60 + 300 + 120 + 1284)/10986 \approx 0.839$$，分母 $$1 + 300/2567 \approx 1.117$$，$$G \approx 75.2\%$$，只多了约 4 个点。把 $$\delta$$ 降到 11 s、其余不动，是 86.5%。保存停顿还是几分钟时，先缩短它。

   </details>

8. 128 个 rank 里，127 个的 loss 是 2.1，一个读到坏数据，是 11.2。日志里的平均 loss 是多少？候选 A（global batch 512 条序列）训练到第 137,000 步，`consumed_train_samples` 是多少？要跳过之后的 200 个 batch，它改成多少？把 DP 从 32 换成 64，它要不要改？

   <details markdown="1"><summary>答案</summary>

   平均是 $$2.1 + (11.2 - 2.1)/128 \approx 2.17$$，几乎看不出，所以要另记各 rank 的最大值。样本数是 $$137000 \times 512 = 70{,}144{,}000$$；跳过 200 个 batch 加上 $$200 \times 512 = 102{,}400$$，是 70,246,400。换 DP 数不用改：它是全局的样本数，每个 rank 取哪几条，恢复时按新的 DP 数重新切。

   </details>

9. 候选 A 一步 4.43 s，其中矩阵乘 2.16 s、全部计算 3.0 s。FP8 让矩阵乘的时间减 30–40%，step 时间降多少？若某配置矩阵乘只占计算的 50%，又是多少？

   <details markdown="1"><summary>答案</summary>

   $$2.16 \times (0.30 \sim 0.40) / 4.43 \approx 15\% \sim 19\%$$。只占 50% 时是 $$1.5 \times (0.30 \sim 0.40) / 4.43 \approx 10\% \sim 14\%$$。其他 kernel、通信、气泡、CPU 开销都不变，矩阵乘占比低的配置，先修的不是精度。

   </details>

10. 单卡 MTBF 5 万小时，假设每次故障都是 hang：只靠 NCCL 10 分钟超时发现与靠"step 停 100 s"告警发现，1024 卡和 16384 卡平均一天各差多少 GPU 小时？按 2.5 美元 / 卡时是多少钱？

    <details markdown="1"><summary>答案</summary>

    每次差 600 − 100 = 500 s。

    - 1024 卡：每次 $$500 \times 1024 / 3600 \approx 142$$ GPU 小时；48.8 小时坏一次，一天 0.49 次，约 70 GPU 小时 ≈ 175 美元。
    - 16384 卡：每次约 2,276 GPU 小时；3.05 小时坏一次，一天 7.9 次，约 1.8 万 GPU 小时 ≈ 4.5 万美元。

    卡数乘 16，每次停的卡和故障次数都乘 16，损失乘 256。这是上限，实际只有一部分故障是 hang。

    </details>

### B. 跨篇综合（5 题）

1. Llama 3 405B 用 TP 8 / PP 16 / DP 128 训练时每卡常驻状态 13 GB，而它的 checkpoint 分片写每卡只有 350 MB。两个数为什么差约 37 倍？

   <details markdown="1"><summary>答案</summary>

   - [《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)：13 GB 是每卡的 bf16 参数 + bf16 梯度（TP × PP 切成 1/128 份、在 128 个 DP 副本上各有一份）+ 被 ZeRO-1 切成 1/128 的 fp32 主参数与两个矩。
   - [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)：checkpoint 去掉 DP 复制（每个参数只写一次）、去掉梯度，5.7 TB 分到 16K 卡才是 350 MB。
   - [《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)：两者都从 $$N$$ 的线性函数出发，只是系数不同（常驻 16 / 18、落盘 14）。

   </details>

2. torchtitan 训练在 16 个节点上跑，一个节点坏了，用剩下 15 个节点从最近的 checkpoint 继续。模型与优化器能不能直接加载？数据能不能不重不漏地接上？有什么替代方案？

   <details markdown="1"><summary>答案</summary>

   - [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)：模型与优化器能直接加载。磁盘上只有每一块在完整张量里的位置，新的分片各自求交集，不需要通信。
   - [《训练数据管线》](/training-data-pipeline-sample-to-token.html)：数据不能。torchtitan 按 DP rank 存迭代器状态，换了 DP 数直接报错。Megatron 存的是一个全局整数，可以；但 global batch 要能被新的 DP 数整除。
   - [《容错与弹性（上）》](/fault-tolerance-fast-recovery.html)：替代方案有两种。热备节点顶上，卡数不变，什么都不用改；或者用副本组，坏的那组退出，其余继续，回来后从活着的副本拷参数。

   </details>

3. 第 137,000 步 loss 跳了，要回退到至少 100 步之前。候选 A（1024 卡、4.43 s / step）的落盘状态约 988 GB。异步保存（按 $$\delta = 2$$ s）与一个 rank 写单文件（5 GB/s，$$\delta \approx 200$$ s），按 Young 公式各多久存一次？够不够回退用？

   <details markdown="1"><summary>答案</summary>

   - [《容错与弹性（上）》](/fault-tolerance-fast-recovery.html)：1024 卡的 $$M = 48.8$$ h = 175,781 s，不是 16K 卡的 3.05 h。
   - [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)：异步 $$\sqrt{2 \times 2 \times 175781} \approx 839$$ s ≈ 14 min；单文件 $$\sqrt{2 \times 200 \times 175781} \approx 8385$$ s ≈ 2.3 h。
   - [《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)：按 4.43 s / step，合约 189 步和 1,893 步。能用的那份 checkpoint 落在跳之前 100–289 步，或者 100–1,993 步。
   - [《训练稳定性》](/training-stability-loss-spikes.html)：千卡上故障少，按 Young 算出的间隔对回退来说太稀，要按回退的需要存得更密。每 100 步（443 s）存一次，异步只占 $$2/443 \approx 0.5\%$$ 的时间，单文件要占 $$200/443 \approx 45\%$$。

   </details>

4. 候选 A 跑出 32%，七项拆解里慢卡占了 2 个点，而且每次都是同一个 rank。接下来按哪几篇的手段查，顺序是什么？

   <details markdown="1"><summary>答案</summary>

   - [《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html)：先确认是慢卡而不是通信慢。比同一个 stage 各 rank 的计算时长，最慢的比其余多出的部分，就是其余 rank 在集合通信里等的时间。
   - [《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html)：总是同一个 rank，先排除切分不均，看同一个 stage 的其他 rank 是不是也慢；都不慢，才查这张卡：降频、ECC、PCIe、网络和主机。确认后隔离，重启时排除它，加入前体检。
   - [《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)：看这个 rank 所在节点 8 张卡的时钟、温度和链路错误，从节点指到卡。
   - 若每步换 rank，就不是硬件：转[《训练数据管线》](/training-data-pipeline-sample-to-token.html)，查打包后各 rank 的序列长短。

   </details>

5. 同一个 70B / 1024 卡任务，用 torchtitan 与用 Megatron 各自默认的写法，DP 侧的通信量、每参数常驻字节、落盘字节各是多少？

   <details markdown="1"><summary>答案</summary>

   - [《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)与[《torchtitan》](/torchtitan-architecture-and-source-guide.html)：Megatron 默认是分布式优化器（ZeRO-1），常驻 $$2 + 4 + 12/N_d$$ 字节；torchtitan 是 FSDP2（ZeRO-3），常驻 $$16/N_d$$ 字节，另加临时的 bf16 参数。
   - [《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)：Megatron 每个 step 一遍、6 字节 / 参数；torchtitan 每个 micro-batch 一遍、8 字节 / 参数。
   - [《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)：候选 A 每卡 2.2B 个参数，$$2.2 \times 6 \approx 13.2$$ GB；FSDP128 每卡 8.82B 个参数、4 个 micro-batch，$$8.82 \times 8 \times 4 \approx 282$$ GB。推迟归约并且不释放能降到 53 GB，但每卡显存 89 GB，放不下。所以这组规格用 torchtitan 也要开 PP。
   - [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)：落盘 Megatron 14 字节（bf16 参数 + fp32 主参数 + 两个矩），torchtitan 12 字节，因为 fp32 分片本身就是主参数。

   </details>

### C. 面试题（8 题）

1. 给你一个 70B dense 模型和 1024 张 H100，序列长 8192，每个 step 4M token。说出你的配置和每个数字的理由。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   - 先算三个与配置无关的数：状态 $$18N \approx 1.27$$ TB；理论 step 1.86 s；每层每个 micro-batch 的激活。
   - TP 8，开 SP：通信难重叠，留在 NVLink 内，取到上限。
   - PP 4，交错成 4 块：气泡从 18.8% 降到 4.7%；每卡 54.6 GB，不需要重计算。
   - DP 32 用 ZeRO-1，不用 FSDP：每卡每个 step 只有 4096 个 token，FSDP 默认要传 282 GB、5.6 s，盖不住。
   - CP 1：序列长到 32K 才需要。
   - 预期：七项预算相加 48%，留余量后目标 42%，即 4.43 s。

   **追问方向**：$$b = 2$$ 会怎样（87.1 GB，放不下，要按层重计算）；TP 取 4 行不行；FSDP 什么时候合适。

   **好答案与一般答案的区别**：一般答案报一组并行度；好答案先算每卡显存、通信量与理论时间，再说每个维度为什么落在那条链路上。

   </details>

2. Megatron-LM、DeepSpeed、torchtitan 三选一，你的判断依据是什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   - 先看模型能不能改写：不能，选 DeepSpeed，任意 `nn.Module` 都能包。
   - 再看每卡放不放得下完整的 bf16 参数和 fp32 梯度：放得下，Megatron 每个 step 只传一遍，跑得最快。
   - 要切参数，或者常改并行策略：选 torchtitan，参数是自带布局的 DTensor。
   - ZeRO-3 和 FSDP2 默认每个 micro-batch 都传一遍，累积多、跨节点带宽紧时要先算通信时间。

   **追问方向**：一个 bf16 参数在三家里各存在哪；FSDP1 与 FSDP2 差在哪；换卡数恢复时三家各要做什么。

   **好答案与一般答案的区别**：一般答案说「Megatron 快、DeepSpeed 易用」；好答案从「一个参数的一生」推出显存和通信的差别。

   </details>

3. checkpoint 该多久存一次？怎么存？给出公式与数字。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   - $$\tau_{opt} = \sqrt{2\delta M}$$，最小浪费 $$\sqrt{2\delta/M}$$；$$M$$ 是单卡 MTBF 除以卡数。
   - 16K 卡、405B：一个 rank 写停 19 分钟，浪费约 46%；分片写到 100 GB/s 的存储停 57 s，浪费 10.2%；500 GB/s 停 11 s，4.5%；异步按 2 s 算 1.9%。
   - 每张卡写自己的分片，文件里记全局位置，提交标记最后写。
   - 存储慢、被共用、计划通信要几秒、要存得比 $$\tau_{opt}$$ 更密：这四种情况非异步不可。
   - 代价：主机内存、保留策略，后台写入要在下一次保存之前完成。

   **追问方向**：为什么必须在改参数之前拷完；换 TP / PP 加载要满足什么；1024 卡上间隔为什么还要按回退的需要缩短。

   **好答案与一般答案的区别**：一般答案说「每小时存一次、用异步」；好答案把 $$\delta$$、$$M$$ 代进公式，说出同步保存在什么带宽下够用。

   </details>

4. 一个 16K 卡任务的有效训练时间是 85%，要提到 95%。你怎么分析、先动哪一段？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   - 写出 $$G$$ 的公式：分母是保存的代价，分子是故障的损失。
   - 先看 $$\delta$$：它同时决定保存停顿和重算两项。停几分钟的话，改异步或提高带宽能拿十几个点。
   - $$\delta$$ 到了十秒量级，从日志里统计 hang 占故障的比例，只有 hang 要等满超时。
   - 不到约一半，先缩短重启：热备节点顶上，不等调度器补节点。超过一半，先缩短检测：按区段设超时。
   - 都做完是 92.6%–93.6%；$$\delta$$ 再降到 2 s，到 95% 上下。再往上要减少故障，或者用副本组。

   **追问方向**：为什么 1024 卡上几种方案差别很小；作业内重启到底省了什么；副本组弹性对并行配置有什么要求。

   **好答案与一般答案的区别**：一般答案说「多存 checkpoint、快点重启」；好答案按公式给顺序，并说出每一步能拿几个点。

   </details>

5. 训练 loss 突然跳升，你排查的顺序是什么？需要哪些事前准备？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   - 先看形态：下一步就回来、几百步才回来，还是一路上去。
   - 再看 loss 之外的曲线：param norm 增速、最大 logit、各 rank 的最大 loss、grad norm 的低平台、梯度里零的个数，各对一种成因。
   - 用重跑确认，每次只改一样。
   - 处置：单个坏 batch 跳过；已经造成影响就回退加跳过；学习率、精度、logit 增长改配置。
   - 事前准备：每步记原始值，能查到 rank；checkpoint 够密；数据能按样本号重放。

   **追问方向**：全局 grad norm 多算一份副本会怎样；裁剪之后为什么还有余波；跳过 batch 时学习率调度器走不走（Megatron 的 `--iterations-to-skip` 不走）。

   **好答案与一般答案的区别**：一般答案说「降学习率、跳过坏数据」；好答案把五种成因和五个信号对上，并说清哪种处置对哪种成因没有用。

   </details>

6. 千卡任务所有进程都活着、GPU 利用率 100%，但 step 计数不动了。你怎么在十分钟内找到原因？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   - 这是 hang。利用率、日志都看不出来，只有 step 有没有前进可靠，要由训练进程之外的程序告警。
   - Flight Recorder 默认开着，超时后每个 rank 自己写一份记录。用分析器对齐，找出哪个 rank 没有到哪次通信。
   - 没有写出文件的 rank 可能就是没发起通信的那个，用 `py-spy` 看它停在哪。
   - 常见成因：某个 rank 走了不同的分支、数据先耗尽、点对点互相等。
   - 记录对得上、找不出差异，就查硬件：XID、网络计数。
   - 定位后隔离节点、重启，复盘时写下检测和恢复各用了多久。

   **追问方向**：记录的文件要事先放到哪里；为什么多数停住的 rank 是受害者；检测从 10 分钟缩到 90 秒值多少。

   **好答案与一般答案的区别**：一般答案说「看日志、重启」；好答案说出为什么只有 step 能发现 hang，以及怎样从一千份记录里找出那一个 rank。

   </details>

7. 任务的 MFU 比设计目标低 10 个点，你怎么找回来？按什么顺序？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   - 先对口径：MFU 不含重计算，别拿 HFU 比。
   - 拿一份完整 step 的 trace 拆前六项，再用多个 rank 的 trace 量慢卡。
   - 每一项和预算表比，看哪一项超了。
   - 先修配置：重叠没发生、小 kernel 太多、CPU 发得晚、不必要的重计算。再查硬件，最后才动 PP、DP。
   - 每次只改一个变量，前后各跑 100 步基准。

   **追问方向**：FP8 能让 step 时间降多少、为什么不是一半；step 时间慢慢变长与一开始就慢有什么不同；8 卡上的结论哪些能直接搬到 1024 卡。

   **好答案与一般答案的区别**：一般答案列一堆可能原因；好答案把 10 个点分到七项各自标价，先修便宜的。

   </details>

8. 一张卡偶尔算错一个数，没有报错，训练照常往下走。怎样发现，怎样确认是这张卡？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   - 发现：校验点放在梯度归约之前。归约之后，错误已经平均进所有副本，看不出是谁。
   - 确认：用同样的数据和随机数重跑两轮。同一张卡再算结果变了，是偶尔算错；没变就换一张卡，变了是原来那张卡一直算错；还是没变，不是硬件。
   - 处置：归因到节点，隔离，重启时排除它，加入前体检；从出错之前的 checkpoint 恢复。
   - 边界：太小的错误不会触发数值校验，要隔一段时间选几步重放来比对。

   **追问方向**：重跑为什么要求控制流确定；重放两遍为什么发现不了一直算错的卡；结果都不变时接着查什么。

   **好答案与一般答案的区别**：一般答案说「换卡重跑」；好答案说出校验点为什么在归约之前，以及每一轮结果各排除了什么。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出十四篇各讲什么<br/>知道每参数 16 字节、$$2N$$ 与 $$3N$$、气泡、Young 公式这些名词 |
| 掌握 | A 组不翻书能算出 8 题以上，B 组能说出每题用了哪几篇的什么<br/>拿到模型与集群规格，能推出配置并算出显存、通信量与 step 时间<br/>拿到一份故障统计，能算出有效训练时间并说出先动哪一段 |
| 能教人 | C 组每题能给出全部要点并预判追问<br/>能解释这些反直觉的结论为什么成立：PP 不减少激活、累积多步摊不薄 FSDP、checkpoint 大小与并行度无关、慢卡多半不是坏卡、GPU 利用率 100% 也可能是 hang |

Table: 掌握程度的判据

通关标准：A 组至少 8 题、B 组至少 4 题、C 组每题能说出一半以上要点。没过的部分回到第二章对应篇的「必记」，再回该篇正文。算不出来的题先回[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)，全系列的数字都从那里的两本账推出来。

## 六、下一步

十四篇讨论的是训练引擎这一层：状态如何被切分、放置、持久化、恢复与监控。以下方向与它紧邻，但不在范围内：

- **集合通信的实现**：NCCL 的算法（Ring、Tree）、protocol、channel、拓扑探测、RDMA 与 GPUDirect、nccl-tests 与调优参数。本系列只使用 all-reduce、all-gather、reduce-scatter、all-to-all、send/recv 的**语义和通信量**，把它们的耗时当作由链路带宽决定的黑盒。
- **kernel 内部**：GEMM、attention、融合算子的实现与优化。本系列把 kernel 效率当作 MFU 损失的一个来源，讨论如何测量它的份额，不讨论如何提高它。
- **模型的算量与显存推导**：Transformer 每一层的 FLOP 与激活字节数的逐项推导。本系列的《训练任务的状态解剖》直接使用它们的结论公式（$$6N$$、激活估算式），不从矩阵形状重新推导。
- **算法与训练配方**：学习率、batch size 的选择、数据配比的算法依据、评测。本系列的《训练稳定性》与《训练数据管线》讨论 loss spike 的**工程**处理与数据管线的**工程**实现，不讨论它们对模型质量的影响。
- **集群资源层**：Kubernetes/Slurm 的调度、gang scheduling、GPU 切分、并行文件系统与对象存储的选型与配置。本系列的《分布式 checkpoint》与《容错与弹性（上）》给出引擎对它们的要求，不讨论它们自身。
- **推理引擎**：训练完成的模型如何被服务。
- **后训练特有的系统问题**：RLHF（reinforcement learning from human feedback，基于人类反馈的强化学习）中生成与训练的协同、多模型的调度。本系列以预训练为主线，SFT 在系统层面与预训练同构；RL 后训练的系统另有[《RL 后训练基础设施：rollout 与训练如何共享一组 GPU》](/rl-post-training-infrastructure.html)。
- 以上方向在本站各自的去处，以及本系列在整张地图上的位置，见[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)。

回到总纲：[《大规模训练工程：从并行策略到容错恢复》](/large-scale-training-from-parallelism-to-fault-tolerance.html)。

[^q0]: 总纲「最终目标」里的十一个问题：

    1. 每张卡上放了哪些状态、多少字节：[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)。
    2. 每个 step 走了多少通信、走哪条链路：[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)。
    3. 这个框架把参数与优化器状态存在哪里：[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)、[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html)、[《torchtitan》](/torchtitan-architecture-and-source-guide.html)，三家的比较在[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)。
    4. 并行度和 micro-batch 怎么定，MFU 应该是多少：[《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html)。
    5. 实际 MFU 差在哪一项：[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html)。
    6. checkpoint 多久存一次，换卡数能不能加载：[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)。
    7. 坏一张卡会损失多少时间，怎么缩短：[《容错与弹性（上）》](/fault-tolerance-fast-recovery.html)。
    8. 哪张卡慢了，哪张卡算错了：[《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html)。
    9. loss 跳了，回退到哪一步、跳过哪些数据：[《训练稳定性》](/training-stability-loss-spikes.html)。
    10. 重启之后，数据从哪个样本接上：[《训练数据管线》](/training-data-pipeline-sample-to-token.html)。
    11. 卡住了或变慢了，按什么顺序查：[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)。

    每一问的答案在[第二章](#二逐篇回顾)。

[^q1]: 先记公式，再记一组例子：每参数 16 字节，激活每层 $$34sbh$$，每 token $$6N + 6Lsh$$；通信 $$2N$$ 与 $$3N$$ 个元素；气泡 $$\frac{p-1}{vm}$$；$$\tau_{opt} = \sqrt{2\delta M}$$。例子是 70B、1024 张 H100：TP8 / PP4 / DP32，每卡 54.6 GB，理论 1.86 s，目标 4.43 s 即 42%。其余见[第一章](#一总览)的总表和[第二章](#二逐篇回顾)各篇的「必记」。

[^q2]: 用第五章的自测：A 组 10 题至少对 8 题，B 组 5 题至少 4 题，C 组 8 题每题说出一半以上要点。「读过 / 掌握 / 能教人」三级的表现见 D 组的表。详见[第五章](#五通关自测)。
