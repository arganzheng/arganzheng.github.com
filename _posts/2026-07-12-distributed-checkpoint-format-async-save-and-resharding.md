---
layout: post
series: large-scale-training
title: "大规模训练工程（08）：分布式 checkpoint——格式、异步保存与重分片恢复"
subtitle: "Distributed Checkpoint: Format, Async Save and Resharding"
tags: [PyTorch, Megatron, DeepSpeed, torchtitan, Checkpoint, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：源码升到 PyTorch 2.13.0 → 2.16.0、Megatron Core 0.18.0 → 0.21.0（异步保存用 NVRx 0.7.1）、DeepSpeed 0.19.2 → 0.20.4、torchtitan v0.3.0 → v0.5.0。变了的结论：Megatron 不再写 `common.pt`，异步保存只剩 NVRx 的常驻 worker；DCP 元数据多了 `strides`，PyTorch 2.14 及更早版本读不了新 checkpoint；DeepSpeed 删掉了 Nebula 引擎；torchtitan 换 DP 度时数据加载器状态不能直接恢复。

前七篇解决的是"怎么配、怎么跑满"。配置定了、MFU 到了预期，任务开始按一个月的日程往前跑。这时候训练引擎面对的第一个可靠性问题不是故障本身，而是一个更朴素的问题：**这一千多 GB 到几 TB 的状态，怎么写到磁盘上，写多久一次，写的时候要不要停**。

Llama 3 论文（Dubey et al. 2024）给出的数字是：16K 张 H100、54 天预训练、466 次任务中断，其中 419 次是意外的。折算下来集群平均每三小时出一次事。每一次事故后，任务从上一个 checkpoint 重来，checkpoint 之后算的那部分全部作废。checkpoint 存得越勤，作废的越少；但每存一次都要花时间。一个 405B 模型的完整训练状态接近 6 TB，同步写要停多久取决于存储的聚合带宽：500 GB/s 时 11 秒，20 GB/s 时近 5 分钟。如果要停几分钟，那么"每小时存一次"和"每十分钟存一次"之间差的不是几个百分点，而是训练任务能不能按时结束。

所以 checkpoint 有两个核心指标。第一个是**保存开销**——存一次训练要停多久，它决定能存多频繁；第二个是**恢复的灵活性**——故障后卡数变了、并行配置变了，还能不能加载。前者靠分片写与异步写解决，后者靠把每个张量的全局形状与每个分片的位置写进元数据、加载时按交集读取来解决。两者加起来就是"分布式 checkpoint"这个词的全部含义，PyTorch 把它做成了 `torch.distributed.checkpoint`（DCP），Megatron 与 torchtitan 都建在它上面，DeepSpeed 走了另一条路。

本篇要回答总纲提出的核心问题：

> **一个 405B 模型、6 TB 状态的 checkpoint，同步写要停训练几分钟？[^q0] 异步写代价是什么？[^q1] 故障后剩 15 个节点而不是 16 个，能不能直接加载？[^q2]**

依照系列惯例：带宽一律取公开标称值（每 GPU 一张 400 Gb/s 网卡即 50 GB/s、PCIe 5.0 x16 单向约 64 GB/s），并行文件系统的聚合带宽随集群而异，正文中给出的是量级与算法而不是某台集群的实测。源码以 PyTorch 2.16.0、Megatron Core 0.21.0、NVRx（nvidia-resiliency-ext）0.7.1、DeepSpeed 0.20.4、torchtitan v0.5.0 为准。

## 一、总览

这一篇按**一次 checkpoint 的生命周期**组织：要存什么、有多少字节 → 为什么不能写成一个文件 → 保存与加载这两条流水线上的对象与算法 → 怎样把训练的停顿挪到后台 → 三个框架各自的实现 → 存多久一次、留多久。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先算清要存什么、为什么必须分片写，再讲 DCP 的保存、重分片加载与异步保存，然后看三个框架的实现，最后定存在哪、存多久一次
flowchart TB
    subgraph WHAT["要存什么、为什么分片写（第二、三章）"]
        direction TB
        C2["<b>checkpoint 里有什么（第二章）</b><br/>• 六类内容，缺一样会怎样<br/>• 优化器状态为什么最难"]
        C3["<b>为什么不能写成一个文件（第三章）</b><br/>• 405B 约 6 TB 的算术<br/>• rank-0 汇总的三个瓶颈与分片写的账"]
        C2 -->|"这些字节有多大"| C3
    end
    subgraph DCP["DCP：保存、加载与异步（第四至六章）"]
        direction TB
        C4["<b>DCP 的对象模型（第四章）</b><br/>• dcp.save 的四步<br/>• Planner、StorageWriter、Metadata"]
        C5["<b>重分片加载（第五章）</b><br/>• 本地块与磁盘块求交集<br/>• 能与不能重分片的边界，15 个节点"]
        C6["<b>异步保存（第六章）</b><br/>• 三段时间线<br/>• staging 的主机内存代价与隐藏成本"]
        C4 -->|"磁盘上带全局坐标的块怎样读回"| C5
        C5 -->|"格式定了，再把写入挪到后台"| C6
    end
    FW["<b>三个框架的实现（第七、八章）</b><br/>• Megatron 的 dist_checkpointing（第七章）<br/>◦ ShardedTensor 与 strategies<br/>◦ 异步保存：NVRx 的常驻 worker<br/>◦ 分布式优化器的四种分片<br/>• DeepSpeed 与 torchtitan（第八章）<br/>◦ CheckpointEngine 与 universal checkpoint<br/>◦ CheckpointManager 怎么包 DCP"]
    C9["<b>多级存储与存多久一次（第九章）</b><br/>• 本地 NVMe → PFS、邻居恢复<br/>• Young 公式代入 Llama 3<br/>• 校验、保留、版本兼容"]
    C3 -->|"分片写要一套格式和协议"| C4
    C6 -->|"同一套机制在框架里的样子"| FW
    FW -->|"能存、能读之后，定存在哪、多久存一次"| C9
    C9 -->|"Young 公式写成代码，第六、五章的两个结论在 8 卡上测一遍"| LED["<b>train-ledger：算间隔、测异步与重分片（第十章）</b><br/>• checkpoint_interval.py 打印第九章那张 δ 表<br/>• async_dcp.py 比 sync / async / async_pinned 的阻塞时间<br/>• reshard_check.py 换 DP×TP 布局加载，比参数与 loss"]
    classDef what fill:#fdecea,stroke:#c62828;
    classDef dcp fill:#e3f2fd,stroke:#1565c0;
    classDef fw fill:#e8f5e9,stroke:#2e7d32;
    classDef ops fill:#fff3e0,stroke:#ef6c00;
    class C2,C3 what;
    class C4,C5,C6 dcp;
    class FW fw;
    class C9 ops;
    classDef led fill:#f3e5f5,stroke:#6a1b9a;
    class LED led;
```

**说明**：

- **checkpoint 里有什么**：参数、优化器状态、调度器、数据位置、RNG、步数六类，缺一样续训就不在原来的轨迹上（[第二章](#二checkpoint-里有什么为什么缺一样都不行)）。
- **为什么不能写成一个文件**：405B 落盘约 5.7 TB，汇总到 rank 0 再写，主机内存、接收带宽和单个写入者的带宽都不够；每个 rank 写自己那一份，写入时间降到十秒量级（[第三章](#三为什么不能写成一个文件405b-的算术)）。
- **DCP 的对象模型**：一次保存分 plan、write 等四步，Planner 决定谁写什么，`.metadata` 最后原子写入（[第四章](#四dcp-的对象模型)）。
- **重分片加载**：每个 rank 拿新的本地块与磁盘块求交集，只读交集那部分，卡数变了也能加载（[第五章](#五重分片加载)）。
- **异步保存**：训练只停在 staging 那一段，写盘挪到后台线程或进程，代价是主机内存和几处隐藏成本（[第六章](#六异步保存)）。
- **Megatron 的 dist_checkpointing**：用 `ShardedTensor` 记全局坐标，底层写入走 DCP，异步保存交给 NVRx 的常驻 worker 进程（[第七章](#七megatron-的-dist_checkpointing)）。
- **DeepSpeed 与 torchtitan**：DeepSpeed 每 rank 一份 `torch.save`、换配置要离线转换；torchtitan 直接包 DCP（[第八章](#八deepspeed-与-torchtitan)）。
- **多级存储与存多久一次**：本地 NVMe 加邻居复制缩短恢复，Young 公式由停顿时间和故障间隔算出最优间隔（[第九章](#九多级存储与存多久一次)）。
- **train-ledger：算间隔、测异步与重分片**：`ledger/checkpoint_interval.py` 算出第九章的 δ 表，`ckpt/` 下两个 torchrun 脚本在 8 卡上验证第六章的阻塞时间与第五章的换布局加载（[第十章](#十train-ledger算保存间隔测异步保存与重分片加载)）。

### 1. 一次 checkpoint 的主线：从 state_dict 到 load

保存与加载各是一条流水线，两条线在磁盘上的目录里汇合：

![保存与加载的两条流水线](/img/in-post/distributed-checkpoint-save-load-pipelines.svg)

**说明**（括号里是本篇展开它的章节）：

- **保存侧 `state_dict()`**（[第二章](#二checkpoint-里有什么为什么缺一样都不行)）：把参数、优化器状态、调度器、数据位置、RNG、步数收进一个 dict，值是本 rank 持有的那一块（Megatron 的 `ShardedTensor` 或 PyTorch 的 DTensor）。
- **staging**（[第六章](#六异步保存)）：把这些块从显存拷进主机内存。同步保存可以不做（边写边拷），异步保存必需——拷完训练就能继续，这段时间就是训练真正停下的 δ。
- **plan：谁写哪一段**（[第四章](#四dcp-的对象模型)）：每个 rank 列出自己要写的块，汇总到 coordinator 去重（同一块在多个 DP 副本上只留一份）再发回。
- **write：每 rank 写数据块，coordinator 最后写 `.metadata`**（[第四章](#四dcp-的对象模型)）：块的字节落进各自的 `__i_k.distcp`，块的全局坐标与全局形状落进 `.metadata`；后者原子写入，它的出现等于"这份 checkpoint 完整"。
- **读 `.metadata`**（[第五章](#五重分片加载)）：加载侧先把元数据读回来——每个张量的全局形状、所有块的坐标、每块在哪个文件的哪个偏移。
- **plan：按新的分片布局重映射**（[第五章](#五重分片加载)）：每个 rank 拿自己的新本地块与磁盘上的块逐维求交集，得到一串 `ReadItem`。这一步是"卡数变了还能加载"的全部机关。
- **read 与 `set_state_dict()`**（[第五章](#五重分片加载)）：只读交集那部分字节，`narrow` 之后 `copy_` 进本地张量，再装回模型与优化器。整个加载没有 rank 间通信。

两条线的交汇点就是中间那个目录：保存写下的数据块和 `.metadata`，正是加载要读的东西。后面的设计都由三点决定：

- **磁盘上是全局张量的一组分片**，而不是某个 rank 的内存映像。所以加载时的分片布局可以与保存时不同。
- **`.metadata` 最后写**，它的出现就等于"这个 checkpoint 完整"，所以写它必须是原子的。
- **只有 staging 必须由训练进程做**，而且要在 GPU 空闲时做；其余步骤都可以挪到后台线程或进程，这就是异步保存。

### 2. 本篇用到的记账符号与结论

[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)建立的符号，本篇只用下面这些，在此复述以求自治：

| 符号 | 含义 |
|---|---|
| N | 参数量（个） |
| N_t N_p N_d N_c | 张量并行 / 流水线并行 / 数据并行 / 上下文并行的并行度；正文中常写作 t, p, d, c |
| δ | 一次 checkpoint 让训练停下的时间（秒）；同步保存时是整个写入时间，异步保存时只是阻塞部分 |
| M | 集群的平均故障间隔 MTBF（秒）；单卡 MTBF 除以卡数 |
| τ | checkpoint 间隔（秒） |

Table: 本篇用到的记账符号

两条结论：

- **训练态每参数 16 字节**：bf16 参数 2 + bf16 梯度 2 + fp32 主参数 4 + Adam 一阶矩 4 + 二阶矩 4（Megatron 用 fp32 累积梯度时为 18）。checkpoint 不需要梯度——它每 step 重算——所以**落盘每参数 14 字节**（Megatron 路径：bf16 参数 + fp32 主参数 + 两个矩）或 **12 字节**（FSDP2 路径：参数本身就是 fp32，bf16 副本是前向时临时 cast 出来的）。405B 模型按 14 字节算是 5.7 TB，这就是总纲说的"约 6 TB"。
- **每参数的 checkpoint 字节与并行配置无关**。TP、PP、DP 决定每个张量被切成几块、放在哪张卡，但去掉 DP 复制之后的**唯一字节数**不变。这是分片 checkpoint 能重分片的前提，也是算写入时间时的分母。

这两条结论，加上写路径的两种选择，合起来就是 405B 的这张账（右半边的数字在第三章展开）：

![405B 一次 checkpoint 的 5.7 TB 拆成四类状态，以及 rank-0 汇总与分片写两条路径的时间账](/img/in-post/distributed-checkpoint-6tb-breakdown.svg)

### 3. 三框架在 checkpoint 上的对照

{: style="overflow-wrap:anywhere"}
| | Megatron Core 0.21.0 | DeepSpeed 0.20.4 | torchtitan v0.5.0 |
|---|---|---|---|
| <span style="white-space:nowrap">分片抽象</span> | `ShardedTensor` / `ShardedObject`（`megatron/core/` `dist_checkpointing/` `mapping.py`） | 无——每 rank 的 state_dict 直接 `torch.save` | DTensor（FSDP2 / TP 原生） |
| <span style="white-space:nowrap">磁盘格式</span> | `torch_dist`（DCP 文件 + `metadata.json`）<br/>也可 `torch` / `torch_dcp` / `fsdp_dtensor` | `mp_rank_XX_model_states.pt` + `zero_pp_rank_X_` `mp_rank_XX_optim_states.pt` | DCP：`step-N/__i_0.distcp` + `.metadata`（可导出 HF safetensors） |
| <span style="white-space:nowrap">底层写入</span> | 同步：DCP `FileSystemWriter`<br/>异步：NVRx 的子类 `FileSystemWriterAsync` | CheckpointEngine：Torch / Fast / Decoupled / DataStates | DCP `FileSystemWriter` |
| <span style="white-space:nowrap">异步保存</span> | `--async-save` + `--use-persistent-ckpt-worker`<br/>NVRx 的常驻 worker 进程 | `writer.decoupled = true`（独立进程） | `checkpointer.async_mode = async / async_with_pinned_mem` |
| <span style="white-space:nowrap">写入去重 / 并行</span> | `FullyParallelSaveStrategyWrapper` 在 DP 副本间分摊写入 | `data_parallel = replica/socket/machine` | DCP `DefaultSavePlanner` 去重 |
| <span style="white-space:nowrap">重分片</span> | 模型：任意 TP/PP/DP<br/>优化器按 `sharding_type`（`dp_reshardable` / `fully_reshardable`） | ZeRO 文件绑定 DP 度<br/>换配置需先转 universal checkpoint（`ds_to_universal.py`） | 任意 DP / TP（DTensor 决定）<br/>PP 需切分点一致 |
| <span style="white-space:nowrap">本地 / 多级存储</span> | `non_persistent_ckpt_type = local` + replication（借 NVRx） | 无内置 | 无内置多级（`folder` 可以是 fsspec 支持的远程地址；`keep_latest_k` 清理） |

Table: 三框架在 checkpoint 上的对照

DeepSpeed 这一列后文只在第八章展开一节：它的 checkpoint 是"每 rank 一份 `torch.save`"的传统模式，重分片依赖离线转换，这与 DCP 的"磁盘上是全局张量"是两种哲学，对照着看正好说明分片 checkpoint 解决了什么。

### 4. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | checkpoint 里有什么 | 六类内容各多少字节、缺了会怎样；三框架各自怎么组装 `state_dict` |
| 三 | 为什么不能写成一个文件 | 405B 的算术：rank-0 汇总的三个瓶颈<br/>分片写的账<br/>三框架的目录与文件 |
| 四 | DCP 的对象模型 | `dcp.save` 的四步<br/>Planner / StorageWriter / Metadata 三组类<br/>`state_dict` 一侧的 API<br/>对象模型图<br/>各对象谁创建、活在哪一侧、活多久 |
| 五 | 重分片加载 | `dcp.load` 的流程<br/>`resharding.py` 怎么算交集（带数字例子）<br/>能与不能重分片的边界<br/>回答"15 个节点" |
| 六 | 异步保存 | 三段时间线<br/>DefaultStager / StagingOptions<br/>线程还是进程<br/>staging 主机内存代价（数字）<br/>隐藏成本 |
| 七 | Megatron 的 `dist_checkpointing` | ShardedTensor<br/>`serialization.save/load`<br/>strategies<br/>异步保存与 NVRx<br/>分布式优化器的四种分片<br/>CheckpointConfig 参数族 |
| 八 | DeepSpeed 与 torchtitan | CheckpointEngine 与 universal checkpoint；torchtitan CheckpointManager 怎么包 DCP |
| 九 | 多级存储与存多久一次 | 本地 NVMe → PFS<br/>邻居恢复<br/>Young 公式推导<br/>代入 Llama 3<br/>校验、保留、版本兼容 |
| 十 | train-ledger：算保存间隔，测异步保存与重分片加载 | `ledger/checkpoint_interval.py` 与输出<br/>`ckpt/async_dcp.py` 三种保存模式<br/>`ckpt/reshard_check.py` 换布局加载 |
| 十一 | 本文小结 | 要点 · 源码位置 |
| 十二 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、checkpoint 里有什么，为什么缺一样都不行

### 1. 六类内容

"精确恢复"的定义是：从 checkpoint 重启后，第 $$k+1$$ 步及之后每一步的 loss 与不中断的那次训练逐位相同（同一硬件、确定性 kernel 下），或至少在数值噪声范围内相同。要做到这一点，下面六样东西一样都不能少：

| 内容 | 每参数字节 | 为什么必需 | 缺了会怎样 |
|---|---|---|---|
| 模型参数 | 2（bf16）或 4 | 前向的输入 | 没有模型 |
| 优化器状态 + fp32 主参数 | 8（Adam m, v）+ 4 | Adam 的更新量 = lr · m / (sqrt(v) + ε)，m、v 是历史梯度的指数平均<br/>fp32 主参数是 bf16 参数无法表示的小更新的累积处 | 从零开始的 m、v 会让前几百步的更新量偏大，loss 明显上翘<br/>bf16 参数上直接累加小更新会被舍掉，训练"停滞" |
| 学习率调度器 | —（几个标量） | 当前 lr、warmup 进度、衰减阶段 | lr 先掉到接近 0，再按 warmup 爬回峰值；续训点已经衰减过的话，峰值比当时该用的 lr 大，等于一次大 lr 冲击 |
| 数据加载器位置 | —（几 KB 到 MB） | 下一个要读的 sample 是谁<br/>shuffle 的 epoch 与 offset | 重复看一遍已训过的数据（过拟合）或跳过一段（欠训练），且不可复现 |
| RNG 状态 | —（每 rank 几 KB） | dropout mask、数据 shuffle、MoE 的随机路由<br/>Megatron 还有 TP 组内的 CUDA RNG tracker | loss 曲线在重启处出现一个小台阶<br/>跨 TP 的 dropout 不一致会直接算错 |
| 迭代计数与累计量 | —（几个标量） | step、已见 token 数、累计 FLOP<br/>决定调度器与数据位置的重建 | 退出条件错<br/>日志与曲线断裂 |

Table: 精确恢复必需的六类内容

前两行是字节的大头：Adam 的两个矩加 fp32 主参数是参数本身的 6 倍（若参数按 bf16 算）。后四行几乎不占空间，但缺了任何一样都不再是"精确恢复"，只是"从一个不错的初始化重新开始"。换成和 fp32 参数（4 字节）比，12 字节是 3 倍。

对照[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)里的[「四种状态与一张卡」](/training-state-anatomy-memory-and-mfu.html#1-四种状态与一张卡)，要存的恰好是其中两种**常驻状态**：

![checkpoint 要存什么：四种状态里的两种常驻状态 + 几样小东西](/img/in-post/distributed-checkpoint-what-to-save.svg)

- **参数和优化器状态是常驻的**，跨 step 存活，丢了就回不来，必须存。
- **激活和梯度是瞬态的**，每个 step 从零产生，step 结束前就被消费掉。checkpoint 发生在两个 step 之间，这时梯度已经清零、激活已经释放，重启后第一步的前向、反向会重新算出来，所以不存。

代入两个模型的落盘字节：

| 内容 | 每参数字节 | Llama 3 8B | Llama 3 405B |
|---|---|---|---|
| bf16 参数 | 2 | 16 GB | 0.81 TB |
| fp32 主参数 | 4 | 32 GB | 1.62 TB |
| Adam m | 4 | 32 GB | 1.62 TB |
| Adam v | 4 | 32 GB | 1.62 TB |
| 合计（Megatron 路径） | 14 | 112 GB | 5.7 TB |
| 合计（FSDP2 路径，没有 bf16 副本） | 12 | 96 GB | 4.9 TB |
| 调度器、数据位置、RNG、计数、配置 | — | 每 rank KB 到 MB 级 | 同左 |

Table: 落盘字节的分布：8B 与 405B

为什么 m、v 不能省？Adam 的更新量是 $$\text{lr} \cdot \hat{m} / (\sqrt{\hat{v}} + \epsilon)$$，其中 $$\hat{m}$$、$$\hat{v}$$ 是做过偏差修正的 m、v。如果重启时 m、v 和步数都从零开始，第一步的偏差修正会让 $$\hat{m} = g$$、$$\hat{v} = g^2$$，更新量就成了 $$\text{lr} \cdot \text{sign}(g)$$：

- 每个参数都按满 lr 走一步，不管它过去的梯度方向稳不稳定。
- 正常训练里，$$\hat{m} / \sqrt{\hat{v}}$$ 看的是梯度的**方向是否一致**，不是梯度大小。训练后期多数参数的梯度以噪声为主，正负来回变，m 里互相抵消，比值远小于 1；重置之后没有历史可抵消，这些参数会被突然推一大步。
- 这就是表里"loss 明显上翘"的来源，要等 m、v 重新积累起来才会恢复。

用两个参数算一遍（$$\beta_1 = 0.9$$、$$\beta_2 = 0.999$$，忽略 $$\epsilon$$）：

| 参数 | 历史梯度 | 跑稳之后的 m̂ / √v̂ | 重置后第一步的 m̂ / √v̂ |
|---|---|---:|---:|
| A | 每步都是 0.001 | 0.001 / 0.001 = 1 | 1 |
| B | +1、−1 交替 | ±0.053 / 1 ≈ ±0.05 | ±1 |

Table: 重置 m、v 对两种参数的影响

A 的梯度虽小但方向稳定，更新量本来就是满 lr，重置没有影响；B 的更新量从 0.05 倍 lr 变成 1 倍，大了约 19 倍。

一个常被忽略的第七项是**训练配置本身**。Megatron 把整个 `args` 存进 checkpoint（`megatron/training/checkpointing.py` 的 `generate_state_dict()` 写 `state_dict['args']`），加载时 `check_checkpoint_args()` 对比关键字段，`--use-checkpoint-args` 可以直接用 checkpoint 里的模型结构参数覆盖命令行。不存配置的后果是三个月后没人知道这份 checkpoint 是用什么 `--num-layers` 训的。

### 2. 三框架各自怎么组装 state_dict

三个框架把这六样东西装进一个 dict 的方式不同，但 key 的种类是一样的。

**Megatron**：`generate_state_dict()`（`megatron/training/checkpointing.py`）

- 产出 `args`、`checkpoint_version`（当前是 3.1）、`iteration`、`model`（PP 多个虚拟 stage 时是 `model0`、`model1`…）、`optimizer`、`opt_param_scheduler`、`rng_state`。
- 可选 `rerun_state_machine`（[《容错与弹性》](/fault-tolerance-and-elastic-training.html)里的 SDC 检测状态）与 `num_floating_point_operations_so_far`。
- `--ckpt-format torch_dist` 时 `model` 与 `optimizer` 来自 `sharded_state_dict()`，值是 `ShardedTensor`；其他格式来自普通 `state_dict()`。
- RNG 由 `get_rng_state()` 收集 Python、NumPy、torch CPU、CUDA 四个生成器，加 TP 组的 `CudaRNGStatesTracker`。在 `torch_dist` 格式下包成一个按 `(pp_rank, tp_rank, dp_cp_rank)` 三维编址的 `ShardedObject`，每个位置各存各的。加载时如果 `(TP, PP)` 或 world size 与 checkpoint 不同，RNG 状态直接不恢复，打印 `Job sharding has changed: RNG state will be ignored`。
- 数据加载器位置走单独的文件（`maybe_save_dataloader_state()`），因为它按 DP rank 分片、与模型无关。

**torchtitan**：`CheckpointManager`（`torchtitan/components/checkpointer/dcp.py`）把 `states` 字典交给 DCP

- `model` 是 `ModelWrapper`，`optimizer` 是 `OptimizersContainer`，`lr_scheduler` 是 `LRSchedulersContainer`。
- `dataloader` 是 `GrainDataLoader`：`state_dict()` 里有 `version`、`dp_world_size` 和本 DP rank 的迭代器状态（key 是 `dp_rank_i`）。
- `train_state` 是 `TrainingEngine`：它实现了 `Stateful` 协议，`state_dict()` 返回 `step` 与 `ntokens_seen`。
- 开了 EMA（默认关）时再多一项 `ema`。
- 这些对象全部实现 `torch.distributed.checkpoint.stateful.Stateful`，DCP 在 `_stateful_to_state_dict()` 里逐个调用它们的 `state_dict()`。

**DeepSpeed**：`DeepSpeedEngine.save_checkpoint()`（`deepspeed/runtime/engine.py`）

- 把模型、优化器、lr scheduler、`global_steps`、`skipped_steps`、`ds_config` 与用户传入的 `client_state` 写成每 rank 一个 `torch.save` 文件。
- 数据加载器位置与 RNG 由用户自己放进 `client_state`，这是它与另两个框架最明显的分工差异。

| 内容 | Megatron | torchtitan | DeepSpeed |
|---|---|---|---|
| 模型参数 | `model`（或 `model0`、`model1`…） | `model` | 模型 |
| 优化器状态 + fp32 主参数 | `optimizer` | `optimizer` | 优化器（ZeRO 时按 DP rank 另存文件） |
| 学习率调度器 | `opt_param_scheduler` | `lr_scheduler` | lr scheduler |
| 数据加载器位置 | 单独文件（`maybe_save_dataloader_state()`） | `dataloader` | 用户放进 `client_state` |
| RNG 状态 | `rng_state`（按 PP/TP/DP 位置分片） | 上面的 `states` 里没有单独一项 | 用户放进 `client_state` |
| 迭代计数与累计量 | `iteration`、`num_floating_point_operations_so_far` | `train_state`（`step`、`ntokens_seen`） | `global_steps`、`skipped_steps` |
| 训练配置 | `args`、`checkpoint_version` | 上面的 `states` 里没有单独一项 | `ds_config` |

Table: 三框架 state_dict 的 key 对照

### 3. 优化器状态为什么最难

参数的 key 是 FQN（`layers.3.attention.wq.weight`），天然全局唯一。优化器状态的 key 却是 `param_groups` 里的**下标**：`state[0]`、`state[1]`……下标只在一个进程的一个 optimizer 对象里有意义。

**例子**：PP = 2，8 层模型，rank 0 持有 layers 0–3，rank 1 持有 layers 4–7。

![优化器状态为什么要按 FQN 重新编址](/img/in-post/distributed-checkpoint-optimizer-fqn.svg)

- 两个 rank 的 `optimizer.state_dict()` 里都有 `state[0]`，rank 0 的指第 0 层的 `wq.weight`，rank 1 的指第 4 层的。直接合并，两份 `state[0]` 会互相覆盖。
- 就算不合并、各存各的，换一种 PP 切法（比如改成 4 个 stage）之后，`state[0]` 又指向别的参数了，旧文件没法对上。
- 按 FQN 编址之后，key 变成 `state["layers.4.attention.wq.weight"]`，和 PP 怎么切、这个参数在哪个 rank 上都无关。

所以难点有三层：

1. key 要从下标换成 FQN。
2. 每个状态张量的形状和分片要跟着对应参数走（FSDP2 下 m、v 与参数一样是 `Shard(0)` 的 DTensor）。
3. 加载时优化器可能还没跑过一步，state 是空的，要先造出来才能往里装。

三个框架都要把优化器状态**重新按 FQN 编址**：

- PyTorch 的 `torch/distributed/checkpoint/state_dict.py` 提供 `get_optimizer_state_dict()`，内部 `_get_optim_state_dict()` 把下标换成参数 FQN，并在 FSDP2 / TP 下让每个状态张量跟随对应参数的 DTensor 布局（`m`、`v` 与参数同形状、同分片）；`set_optimizer_state_dict()` 反向映射，且在优化器尚未跑过一步（state 为空）时先 `_init_optim_state()` 造出零状态再装。
- torchtitan 的 `OptimizersContainer.state_dict()` 调 `torchtitan/components/optim/utils.py` 的 `get_flat_optim_state_dict()`，把多个 optimizer（每个 PP stage 一个）的状态拍平成一个 FQN 键的 dict；`load_flat_optim_state_dict()` 反向。
- Megatron 的 `megatron/core/dist_checkpointing/optimizer.py` 提供 `get_param_id_to_sharded_param_map()` 与 `make_sharded_optimizer_tensor()`：先建 `param id → 模型 ShardedTensor` 的映射，再给每个优化器状态造一个与对应参数**同分片描述**的 `ShardedTensor`（key 加前缀 `optimizer.state.exp_avg.` 等）。分布式优化器的情况更复杂，第七章第 4 节单独讲。

结论：优化器状态在磁盘上必须表达成"参数 X 的 m 的第几块"，而不是"rank 7 的 optimizer 的第 12 个状态"。这一转换做对了，重分片才有可能。

> [!NOTE] Java 经验参照：按名字编址，而不是按顺序编址
>
> `state[0]`、`state[1]` 这种下标编址，和 Java 里 `Serializable` 的默认序列化是同一类问题：写出去的字节绑在类当时的字段布局上，改一次类结构（加字段、换顺序、拆类）旧数据就对不上——这也是后端最终都改成按名字编址（JSON 的字段名、protobuf 的字段号）的原因。`get_optimizer_state_dict()` 把 `state[0]` 换成 `state["layers.4.attention.wq.weight"]`，做的就是这件事。
>
> 失配在两处。一是光有名字不够：每个状态张量还得带上全局形状和这一块在全局张量里的坐标，读的时候才能把几段拼回一个完整张量——对象序列化没有这一层几何信息，所以 Java 侧"改成按字段名就兼容了"的经验在这里只覆盖一半。二是 protobuf 的字段号是人为钉死的稳定 ID，而 FQN 是模块路径，改一层 `nn.Module` 的名字它就变了，所以仍要有兼容逻辑兜着（`dist_ckpt_strictness`、`allow_partial_load`，以及 Megatron 处理旧 QKV 布局的 `fix_query_key_value_ordering()`）。

## 三、为什么不能写成一个文件：405B 的算术

### 1. 6 TB 是怎么来的

Llama 3 405B 在 16384 张 H100 上的训练配置是 TP=8、PP=16、DP=128（$$8 \times 16 \times 128 = 16384$$；长上下文阶段改成 CP=16、DP=8，卡数不变）：

1. **每参数落盘字节**：bf16 参数 2 + fp32 主参数 4 + Adam m 4 + Adam v 4 = 14 字节。梯度不存（第二章第 1 节）。
2. **总量**：$$405 \times 10^9 \times 14 \approx 5.7 \text{ TB}$$。这是去掉所有复制之后的唯一字节数，与并行配置无关。
3. **bf16 参数怎么分布**：TP × PP 把模型切成 $$8 \times 16 = 128$$ 份，每份 $$2 \times 405 \times 10^9 / 128 \approx 6.3 \text{ GB}$$。这 128 份在 128 个 DP 副本上各有一份完全相同的拷贝，checkpoint 只需要其中一份。
4. **优化器状态怎么分布**：分布式优化器（ZeRO-1）把 fp32 主参数和两个矩在 DP 内再切 128 份，所以 16384 张卡每张持有 $$12 \times 405 \times 10^9 / 16384 \approx 0.30 \text{ GB}$$，互不重复。
5. **每卡要写多少**：参数分片的写入也可以在 128 个 DP 副本间均摊，每卡 $$6.3 \text{ GB} / 128 \approx 49 \text{ MB}$$；加上 0.30 GB 的优化器分片，约 350 MB。核对一下：$$5.7 \text{ TB} / 16384 \approx 350 \text{ MB}$$，正好对上。

### 2. rank-0 汇总的三个瓶颈

最朴素的写法是所有 rank 把状态发给 rank 0，rank 0 调一次 `torch.save`。这条路在三个地方同时撞墙：

| 瓶颈 | 算术 | 结论 |
|---|---|---|
| 主机内存 | rank 0 所在节点要装下 5.7 TB<br/>一个 8 卡节点通常配 1–2 TB 内存 | 物理上放不下<br/>即便流式处理也要分几十批 |
| 接收带宽 | 全部数据经 rank 0 的一张网卡进来：5.7 TB / 50 GB/s ≈ 114 s | 仅传输就近两分钟，且期间其他 16383 张卡空转 |
| 写入带宽 | 单个客户端写并行文件系统：标称 2–5 GB/s<br/>torch.save 是单线程 pickle，通常 1 GB/s 上下 | 5.7 TB / 5 GB/s ≈ 19 min<br/>按 1 GB/s ≈ 95 min |

Table: rank-0 汇总的三个瓶颈

第三行是决定性的。即使前两个问题用流式与多网卡绕过去，**单个写入者的带宽**决定了同步写至少要停十几分钟到一个多小时。把这个 δ 代入第九章的 Young 公式：δ = 19 min、M ≈ 3.09 h 时最优间隔约 84 分钟，训练时间的 45% 左右花在存 checkpoint 和回退重算上。这就是"单文件 checkpoint 为什么不可行"的完整回答——不是格式不优雅，是算术不允许。

### 3. 分片写的账

分片写的思路是：每个 rank 写自己唯一持有的那 350 MB，DP 副本之间只写一份。缩小到 4 张卡：

![分片写：每个 rank 只写自己唯一持有的那部分](/img/in-post/distributed-checkpoint-sharded-write.svg)

放大回 405B：2048 个节点每个写 2.8 GB，写入时间由**并行文件系统的聚合带宽**决定：聚合 500 GB/s 时 5.7 TB 要 11 s，1 TB/s 时 6 s。GPU 到主机内存那一段——350 MB 走 PCIe 5.0 x16——不到 10 ms，可以忽略。

这里出现了一个新的瓶颈：**计划阶段的集合通信**。DCP 的每个 rank 要把"打算写哪些张量的哪些块"发给 coordinator 汇总去重，16384 个 rank 每个几千个 `WriteItem`，这一次 gather 的对象序列化与反序列化在 Python 里做，可能比写数据本身还慢。Megatron 与 DCP 都为此加了**计划缓存**：结构不变时只做第一次（Megatron 的 `ckpt_assume_constant_structure`、DCP `DefaultSavePlanner(enable_plan_caching=True)`），第四章会看到实现。

### 4. 三框架的目录长什么样

分片 checkpoint 在磁盘上不是一个文件而是一个目录。三个框架的目录长得不一样，但结构一致——数据文件按写入者分、元数据集中：

| 目录 | 文件 | 内容 | 谁写 |
|---|---|---|---|
| DCP / torchtitan<br/>`step-1000/` | `__0_0.distcp` … `__N_0.distcp` | 数据块的字节 | 每个 rank 写自己的那个（或那几个） |
| ^^ | `.metadata` | 每个 key 的全局形状<br/>所有块的全局坐标<br/>每块在哪个文件的哪个偏移 | coordinator，全部数据文件之后 |
| Megatron `torch_dist`<br/>`iter_0001000/` | `__0_0.distcp` … `__N_0.distcp`、`.metadata` | 同 DCP；`args`、`iteration`、调度器状态等非分片对象合成一个 `common_state`，也存在 `.distcp` 里 | 同 DCP；`common_state` 只由 rank 0 写 |
| ^^ | `metadata.json` | 格式后端与版本（`CheckpointingConfig`） | rank 0，在 finalize 里 |
| ^^ | `../latest_checkpointed_iteration.txt` | 提交标记：加载哪个 iteration | rank 0，在 finalize 里 |
| DeepSpeed ZeRO<br/>`global_step1000/` | `mp_rank_XX_model_states.pt` | 模型参数（bf16），每个 TP/PP 位置一份 | 该位置的 DP 副本中的一个 rank |
| ^^ | `zero_pp_rank_X_` `mp_rank_XX_optim_states.pt` | ZeRO 分片：该 rank 的 fp32 展平缓冲与优化器状态 | 每个 DP rank 各一份 |
| ^^ | `../latest` | 提交标记：指向最新 tag | rank 0，在所有 rank 的 `commit()` 与一次 barrier 之后 |

Table: 三框架的 checkpoint 目录与文件

DCP 的 `__{rank}_{n}.distcp` 文件名里 `n` 是该 rank 的第几个写线程（`FileSystemWriter(thread_count=k)` 时每 rank 产出 k 个文件）。Megatron 的 `torch_dist` 格式**就是** DCP 的目录再加一个 `metadata.json`（旁边还有 `run_config.yaml`、tokenizer 文件之类的配置副本）；这是两者互通的物理基础，第七章展开。DeepSpeed 的文件名把 `mp_rank`（TP×PP 位置）和 `zero_pp_rank`（DP 位置）编进去了——文件与并行布局一一对应，这正是它换布局要先转换的原因。

## 四、DCP 的对象模型

### 1. 一次 `dcp.save` 走过的四步

`torch/distributed/checkpoint/state_dict_saver.py` 的 `save()` 最终调 `_save_state_dict()`，结构是两次集合通信包着四个局部函数：

![_save_state_dict 的四步：每个 rank 与 coordinator](/img/in-post/distributed-checkpoint-save-state-dict-four-steps.svg)

四个局部函数按顺序做的事：

1. **`local_step()`（每个 rank）**
   - `planner.set_up_planner()`、`storage_writer.set_up_storage_writer()`：初始化。
   - `planner.create_local_plan()`：列出本 rank 要写的 `WriteItem`。
   - `storage_writer.prepare_local_plan()`：`FileSystemWriter` 在这里 mkdir、检查是否覆盖。
2. **`global_step()`（coordinator）**
   - `planner.create_global_plan()`：去重，生成 `Metadata`。
   - `storage_writer.prepare_global_plan()`：给每个 rank 的计划分配文件前缀 `__i_`。
3. **`write_data()`（每个 rank）**
   - `planner.finish_plan()`：拿到 coordinator 发回的计划，合并成最终计划。
   - `storage_writer.write_data()`：真正的 I/O，返回 `Future[list[WriteResult]]`。
4. **`finish_checkpoint()`（coordinator）**
   - `storage_writer.finish()`：汇总所有 `WriteResult`，写 `.metadata`。

图里两次跨列的通信是 `_DistWrapper` 的方法：`distW.reduce_scatter("plan", local_step, global_step)` 是"gather 到 coordinator、处理、scatter 回去"，`distW.all_reduce("write", write_data, finish_checkpoint)` 是"gather、处理、broadcast 结果"，都走 `process_group` 参数指定的进程组——异步保存时这个组必须是 gloo 的，因为它在后台线程里跑，不能碰 NCCL。`use_collectives=False` 时跳过全部通信，每个 rank 写自己的 `__{rank}.metadata`，这是标注为实验性的"无协调保存"。

### 2. Planner：谁写什么

`torch/distributed/checkpoint/planner.py` 定义了协议，`default_planner.py` 给了默认实现：

- `WriteItem`：一次写请求，含 `index: MetadataIndex`（fqn + 块在全局张量中的 offset）、`type`（`SHARD` / `TENSOR` / `BYTE_IO`）、`tensor_data: TensorWriteData`（块的 `ChunkStorageMetadata` 与 `TensorProperties`）。`SavePlan` 是 `WriteItem` 的列表加 `storage_data`（存储层塞进来的私有数据，如文件前缀）与 `planner_data`（planner 的私有数据，如嵌套 dict 的展平映射）。
- `SavePlanner` 的四个钩子：`set_up_planner` → `create_local_plan` → `create_global_plan`（仅 coordinator）→ `finish_plan`，再加 `resolve_data(write_item)`——存储层写数据时通过它取到真正的张量或 `BytesIO`。
- `DefaultSavePlanner.set_up_planner()` 先 `flatten_state_dict()` 把嵌套 dict 展平成 `optimizer.state.layers.0.wq.weight.exp_avg` 这样的点分 key（映射存进 `planner_data`），再 `_flatten_sharded_tensors()`；`create_local_plan()` 调 `create_default_local_save_plan()`，对每个值分派：DTensor → `_create_write_items_for_dtensor()`（一个 `WriteItem`，块的 offset 由 DTensor 的 placements 与 mesh 坐标算出）；普通 tensor → 整个张量一个块；非张量对象 → pickle 成 `BYTE_IO`。这两类在**每个 rank** 上都生成 `WriteItem`（源码注释 `Coordinator will decide whether to deduplicate the values based on the keys`），由哪个 rank 写交给下一步的去重决定。
- `create_global_plan()` 先 `dedup_save_plans()`（`_dedup_save_plans.py`）：同一个 `MetadataIndex` 出现在多个 rank 的计划里时，只留给"目前计划写入字节最少"的那个 rank，把负载摊平——这就是 DP 副本只写一份的实现；`dedup_save_to_lowest_rank=True` 时改为总给最小 rank。然后 `create_default_global_save_plan()` 把所有 `WriteItem` 汇成 `Metadata`，`_validate_global_plan()` 检查每个张量的块是否越界或重叠。
- `enable_plan_caching=True`（`DefaultSavePlanner` 的构造参数，默认关）：本地计划与上次相同时发一个空的 `SavePlan(usable=False)`，coordinator 复用缓存的全局计划与 `Metadata`，把每次保存的 gather 从"几千个 WriteItem"降为"几个字节"。

去重按块第一次出现的顺序逐个处理，重复块落到谁手里取决于处理到它时各 rank 已有的计划字节。后文 `08_ckpt_toys.py` 里 4 个 rank 各持有 w、opt.m、opt.v 的一块、`train_state` 每个 rank 一份，`train_state` 因此只落在 rank 1 的文件里：

{% include anim.html name="distributed-checkpoint-format-async-save-and-resharding-dedup-steps" title="coordinator 对 4 个 rank 的 local plan 去重的逐步演示（缩小为 4 个 rank、每 rank 3 块加一份 train_state）" %}

### 3. Storage：怎么写

`torch/distributed/checkpoint/storage.py` 定义 `StorageWriter` / `StorageReader`；`filesystem.py` 的 `FileSystemWriter` 是默认实现：

- `prepare_global_plan()` 给第 `i` 个计划的 `storage_data` 赋 `_StoragePrefix("__i_")`；`write_data()` 按 `thread_count` 用 `_split_by_size_and_type()` 把 `WriteItem` 分桶（先按类型分，再按大小贪心均衡），每桶一个文件 `__i_k.distcp`，`_write_files_from_queue()` 在各线程里顺序 `torch.save` 每个块，写完一个文件后 `flush` 再 `fsync`（底层流不支持 `fsync` 时只告警，不报错）。`per_thread_copy_ahead`（默认 10 MB）控制从 GPU 预拷多少到主机再写——这是同步保存路径下的小型流水线；异步保存时数据已在主机上，`FileSystemWriter.stage()` 把它置 0。
- `finish()` 在 `Metadata` 里填 `version`（`CURRENT_DCP_VERSION`，当前 "1.0.0"）与 `storage_data`（每个 `MetadataIndex` → 文件名、偏移、长度），pickle 到 `.metadata.tmp`，fsync，再 `rename` 成 `.metadata`。`rename` 在 POSIX 文件系统上是原子的，所以"目录里有 `.metadata`"与"checkpoint 完整"等价——加载器只看这个文件。
- `FileSystemWriter` 同时继承 `BlockingAsyncStager`（`staging.py`），所以它既是写入者也是一个 stager；`async_save()` 若发现 `storage_writer` 本身是 `AsyncStager` 且没传单独的 stager，就直接用它做 staging（第六章）。
- `SerializationFormat` 枚举（`TORCH_SAVE` / `SAFETENSORS`）决定每个块的序列化方式；`hf_storage.py` 的 `HuggingFaceStorageWriter` / `HuggingFaceStorageReader` 在其上实现 safetensors 目录格式，torchtitan 的 HF 导出用的就是它。

> [!NOTE] Java 经验参照：提交标记与原子 rename
>
> "先把数据写完并 fsync，再原子地放上一个标记文件"这套协议，Java 后端写配置快照、写索引段时是一样的：`FileChannel.force(true)` 之后 `Files.move(tmp, dst, ATOMIC_MOVE)`，读的一侧只认目标文件在不在，半成品永远看不到。DCP 的 `finish()` 做的正是这两步——`.metadata.tmp` 写完 fsync（`sync_files=True` 时），再 `rename` 成 `.metadata`。
>
> 失配在两处。一是提交是分布式的：数据文件由几千个 rank 各自 fsync，coordinator 要收齐所有 `WriteResult` 才写标记，所以这个"提交点"背后挂着一次集合通信，不是单机的一次系统调用。二是没有回滚：标记没写成的那次保存，已经落盘的 `.distcp` 不会被自动清掉（`finish()` 只会在 rename 前删掉同名的旧 `.metadata`），要靠保留策略或下一次同名保存覆盖——Java 里 `ATOMIC_MOVE` 失败只需删掉那一个临时文件。

### 4. Metadata：磁盘上有什么

`torch/distributed/checkpoint/metadata.py` 里的几个 dataclass 是整个格式的核心：

```text title="Metadata 的 dataclass 结构"
Metadata
 ├─ state_dict_metadata: dict[fqn → TensorStorageMetadata | BytesStorageMetadata]
 │     TensorStorageMetadata
 │      ├─ properties: TensorProperties(dtype, …, strides)
 │      ├─ size: torch.Size                    ← 全局形状
 │      └─ chunks: list[ChunkStorageMetadata]  ← 每一块的 offsets 与 sizes（全局坐标）
 ├─ planner_data                               ← DefaultSavePlanner：展平 key → 原嵌套路径
 ├─ storage_data: dict[MetadataIndex → _StorageInfo(relative_path, offset, length)]
 ├─ storage_meta: StorageMeta(checkpoint_id, save_id, load_id)
 └─ version: "1.0.0"
```

**例子**：TP=2 下保存 `layers.0.attention.wq.weight`（全局 `[4096, 4096]`，按第 0 维切）：

```text title="TP=2 下 wq.weight 的 TensorStorageMetadata"
state_dict_metadata["model.layers.0.attention.wq.weight"] =
  TensorStorageMetadata(
    properties = TensorProperties(dtype=torch.bfloat16),
    size       = torch.Size([4096, 4096]),
    chunks     = [ChunkStorageMetadata(offsets=[0, 0],    sizes=[2048, 4096]),
                  ChunkStorageMetadata(offsets=[2048, 0], sizes=[2048, 4096])])
storage_data[MetadataIndex(fqn, offset=[0, 0])]    = _StorageInfo("__0_0.distcp", offset=…, length=…)
storage_data[MetadataIndex(fqn, offset=[2048, 0])] = _StorageInfo("__1_0.distcp", offset=…, length=…)
```

`.metadata` 里没有任何"rank"、"TP"、"PP" 的概念，只有全局形状与块坐标。这就是加载时可以换并行配置的原因——加载器不需要知道保存时用了什么并行，只需要知道每块在哪。

> [!NOTE] PyTorch 2.14 及更早版本读不了 2.15 之后写的 checkpoint
>
> `TensorProperties` 从 2.15 起多了一个 `strides` 字段，pickle 出来的元组从 5 项变成 6 项。
>
> - **新版读旧文件**：可以。`__setstate__()` 见到 5 项就把 `strides` 置为 `None`。
> - **旧版读新文件**：不行。旧版按 5 项解包，读 `.metadata` 时就抛 `ValueError: too many values to unpack`。
> - **版本号看不出来**：两边写的 `Metadata.version` 都是 "1.0.0"。
>
> 所以训练侧升级 PyTorch 之前，先确认读同一批 checkpoint 的评测、导出、推理环境也升到了 2.15 以上。

### 5. state_dict 一侧：把并行框架的细节藏起来

`dcp.save` 接受的是 `dict[str, Stateful | Any]`。从一个 FSDP2 + TP 包装过的模型和优化器得到"可重分片"的 state_dict，靠的是 `torch/distributed/checkpoint/state_dict.py`：

- `get_model_state_dict(model, options=StateDictOptions(...))`：返回 canonical FQN 键的 dict，值在 FSDP2 / TP 下是 DTensor（保留分片信息），`full_state_dict=True` 时 all-gather 成完整张量，`cpu_offload=True` 时搬到 CPU。
- `get_optimizer_state_dict(model, optimizers, options)`：优化器状态改为按参数 FQN 编址，状态张量跟随参数的 DTensor 布局；`flatten_optimizer_state_dict=True` 时进一步拍平。
- `set_model_state_dict()` / `set_optimizer_state_dict()` / `set_state_dict()`：反向；`broadcast_from_rank0=True` 允许只在 rank 0 有完整 state_dict、逐张量 broadcast 后按本地 DTensor 分片切下来——这是"从单文件 `torch.save` 迁移进 FSDP2"的路径。
- `Stateful` 协议（`stateful.py`）：只要对象有 `state_dict()` / `load_state_dict()`，就能直接放进 `dcp.save` 的 dict 里，DCP 在 `_stateful_to_state_dict()` 里替你调用；`dcp.load` 时反向调 `load_state_dict()`。torchtitan 的模型、优化器、调度器、数据加载器与 `TrainingEngine` 都实现了它。

PyTorch 文档里推荐的写法是把模型与优化器包成一个 `Stateful`：

```python title="把模型与优化器包成 Stateful"
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.checkpoint.stateful import Stateful

class AppState(Stateful):
    def __init__(self, model, optimizer):
        self.model, self.optimizer = model, optimizer

    def state_dict(self):
        model_sd, optim_sd = get_state_dict(self.model, self.optimizer)
        return {"model": model_sd, "optim": optim_sd}

    def load_state_dict(self, state_dict):
        set_state_dict(self.model, self.optimizer,
                       model_state_dict=state_dict["model"], optim_state_dict=state_dict["optim"])
```

这样 `dcp.save({"app": AppState(model, opt), "step": step_holder}, checkpoint_id=path)` 一行就够了。本篇练手项目的 `ckpt/async_dcp.py` 用的就是这个模式。

### 6. 对象模型图

![DCP 的对象模型图](/img/in-post/distributed-checkpoint-dcp-object-model.svg)

### 7. 这些对象谁创建、活在哪一侧、活多久

图里的方框容易被当成"同一层的东西"，其实它们的归属差别很大：有的只在一个 rank 的 Python 堆里活几毫秒，有的要跨保存常驻几十 GB 主机内存，有的一旦落盘就是这份 checkpoint 唯一的真相。

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 | 本篇章节 |
|---|---|---|---|---|---|
| `state_dict` 及其中的 `ShardedTensor` / DTensor | 训练进程调 `state_dict()` / `get_state_dict()`（DCP 在 `_stateful_to_state_dict()` 里替你调） | 显存：值就是本 rank 持有的那一块（`cpu_offload=True` 时才在主机） | 一次保存；staging 之后就可以释放 | 只有本 rank，且只看得到自己的分片 | 二、四 |
| `SavePlan` / `WriteItem` | 每个 rank 的 `planner.create_local_plan()` | 主机：纯 Python 对象 | 一次保存的计划阶段；`enable_plan_caching` / `ckpt_assume_constant_structure` 时跨保存复用 | 本 rank 创建<br/>gather 后 coordinator 看到全部<br/>scatter 回来各 rank 只拿自己那份 | 四 |
| `Metadata`（全局形状 + 块坐标） | coordinator 的 `planner.create_global_plan()`，`storage_writer.finish()` 补上 `storage_data` 与 `version` | 主机 → 磁盘 | 内存副本只活一次保存；落盘后与 checkpoint 同寿 | 内存里只有 coordinator 有<br/>落盘后任何进程都能读 | 四、五 |
| `__i_k.distcp` 数据文件 | 每个 rank 的 `storage_writer.write_data()`（异步保存时在后台线程或 checkpoint 子进程里执行） | 磁盘：PFS 或本地 NVMe | 持久，由保留策略删 | 文件系统上所有 rank 与离线工具 | 三、四、九 |
| `.metadata` 提交标记 | coordinator 的 `finish()`：`.metadata.tmp` → fsync → `rename` | 磁盘 | 与 checkpoint 目录同寿 | 同上；它在不在就是"这份 checkpoint 完不完整" | 四、九 |
| `DefaultStager` 的 pinned / 共享内存缓冲 | 第一次 `stage()` 时由 `StateDictStager` 按 storage 分配 | 主机：pinned（`use_shared_memory=True` 时在 `/dev/shm`） | 跨保存常驻、按 storage 复用，`close()` 才释放；`async_save` 自建的那个用完即关 | 本 rank 的训练进程<br/>共享内存模式下还有同节点的 checkpoint 子进程 | 六 |
| `staging_completion` / `upload_completion` future | `async_save()` 返回时 | 主机：训练进程 | 从本次保存到被 `result()` 等到 | 只有调用者（训练循环主线程） | 六 |
| `LoadPlan` / `ReadItem` | 加载时每个 rank 的 `planner.create_local_plan()`，由本地块 ∩ 磁盘块算出 | 主机：纯 Python 对象 | 一次加载的计划阶段 | 只有本 rank——加载不需要全局计划，也不需要通信 | 五 |

Table: DCP 各对象的创建者、所在侧、生命周期与可见性

**说明**：

1. `Metadata` 的内存副本只在 coordinator 手里，而落盘之后它对谁都可见、且不带任何 rank / TP / PP 信息——这就是下一章重分片的全部前提。
2. stager 的缓冲是唯一"跨保存常驻"的大块内存，它的尺寸等于本 rank 唯一持有的 checkpoint 字节，所以配主机内存时要按它算（第六章第 4 节）。

## 五、重分片加载

### 1. `dcp.load` 的流程

`state_dict_loader.py` 的 `load()` 与保存对称，也是四步：

1. `storage_reader.read_metadata()` 读回 `Metadata`。
2. `local_step()`（每个 rank）：`planner.set_up_planner(state_dict, metadata, is_coordinator)` → `planner.create_local_plan()` → `storage_reader.prepare_local_plan()`。
3. `global_step()`（coordinator）：`create_global_plan()` 的默认实现原样返回——加载不需要去重，每个 rank 读自己要的。
4. `read_data()`（每个 rank）：`storage_reader.read_data(plan, planner)` 按 `ReadItem` 逐个读文件片段，`planner.resolve_tensor(read_item)` 给出目标张量的对应切片（`torch/distributed/_shard/_utils.py` 的 `narrow_tensor_by_index()`），`copy_` 进去，`planner.commit_tensor()` 收尾。

关键在 `DefaultLoadPlanner.create_local_plan()` → `create_default_local_load_plan()`：对 state_dict 里每个 key，取 `metadata.state_dict_metadata[fqn]`，先检查全局形状一致（`md.size != obj.size()` 直接 `ValueError`），再 `_create_read_items(fqn, md, obj)`。若 `obj` 是 DTensor，只在当前 rank 属于其 mesh 时（`device_mesh.get_coordinate() is not None`）生成读请求，并由 `_create_chunk_from_dtensor()` 算出本地块的全局坐标；若是普通 tensor，本地块就是整个张量。

### 2. 交集是怎么算的

`planner_helpers.py` 的 `create_read_items_for_chunk_list(fqn, checkpoint_md, local_chunks)` 是重分片算法本体。输入是磁盘上这个张量的所有块（`checkpoint_md.chunks`）与本 rank 需要的块（`local_chunks`），输出是一组 `ReadItem`。实现是一个扫描线：选延伸最长的维度做 `sweep_dim`，两组块各按该维起点排序，维护一个"活动的已存块"有序列表，对每个本地块只与活动集里的块做逐维判定——把 $$O(S \times L)$$ 的两两比较降到接近线性。逐维判定就是 `resharding.py` 的两个函数：

- `_check_shard_metadata_pair_overlap(shard1, shard2)`：每一维上，若一块的起点 ≥ 另一块的终点则不相交；所有维都相交才算相交（矩形相交的标准判定）。
- `_shards_get_overlap_region_wrt_saved_tensor(saved_shard, current_shard)`：对每一维返回 `(dim, 在已存块内的偏移, 在本地块内的偏移, 长度)`——长度是两段的 `min(终点) - max(起点)`，偏移是各自起点到 `max(起点)` 的距离。

**例子**：上一节那个 `[4096, 4096]` 的权重在 TP=2 下存成两块 `[0:2048]`、`[2048:4096]`。现在换成 FSDP 在 5 个 rank 上按第 0 维切——4096 除不尽 5，DTensor 的分片是 820、820、820、820、816。把两侧的块沿第 0 维并排画出来，重分片就是左右两列的区间求交：

![重分片：磁盘块与加载侧本地块的区间求交](/img/in-post/distributed-checkpoint-resharding-interval-intersection.svg)

rank 0、1、3、4 的本地块各自完全落在一个磁盘块里，一个 `ReadItem` 就够；rank 2 的本地块是 `offsets=[1640, 0], sizes=[820, 4096]`，它跨过了 2048 这条线：

```text title="rank 2 的本地块与两个磁盘块的交集"
与已存块 0 [0:2048]    ：min(2048, 2460) - max(0, 1640) = 408    → ReadItem(storage_offsets=[1640, 0], dest_offsets=[0, 0],   lengths=[408, 4096])
与已存块 1 [2048:4096] ：min(4096, 2460) - max(2048, 1640) = 412 → ReadItem(storage_offsets=[0, 0],    dest_offsets=[408, 0], lengths=[412, 4096])
```

rank 2 发两个读请求，从 `__0_0.distcp` 读 408 行、从 `__1_0.distcp` 读 412 行，拼进自己的 820 行。整个过程没有任何 rank 间通信——每个 rank 只读文件，读的是自己那部分。TP=2 → TP=4 更简单：TP rank 1 的本地块 `[1024:2048]` 完全落在已存块 0 里，一个 `ReadItem`，`storage_offsets=[1024, 0]`。

### 3. 能重分片与不能重分片的边界

重分片能自动发生，条件是：**同一个 FQN、同一个全局形状、分片在磁盘上表达成全局坐标的块**。加载时对 state_dict 里的每个张量，这三个条件是依次检查的，哪一步不满足就落到哪种"额外工作"：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：重分片的三个条件：FQN 在 .metadata 里、全局形状一致、磁盘块带参数的全局坐标，哪一步不满足就落到哪种额外工作
flowchart TB
    S["加载：state_dict 里的一个本地张量"] --> Q1{"FQN 在 .metadata 里？"}
    Q1 -- "否" --> K["<b>key 不一致</b><br/>• PP 虚拟 stage 的 model0 / model1 前缀<br/>• → planner 展平 key（MCoreSavePlanner / ModelWrapper）<br/>• → 或 allow_partial_load / strictness 放行"]
    Q1 -- "是" --> Q2{"全局形状一致？"}
    Q2 -- "否" --> M["<b>Size mismatch</b><br/>• 张量定义随并行度变<br/>• 如 grouped GEMM 的 #91;E_local, …#93; 随 EP 度变<br/>• → ShardedTensorFactory 保存时按专家拆开"]
    Q2 -- "是" --> Q3{"磁盘上的块带参数的全局坐标？"}
    Q3 -- "否" --> N["<b>坐标只在缓冲区里有意义，或没有坐标</b><br/>• Megatron dp_reshardable：坐标是 bucket 内的位置<br/>◦ 能变 DP，不能变 TP / PP<br/>◦ 要变就在保存时用 fully_reshardable<br/>• DeepSpeed ZeRO optim_states：没有坐标<br/>◦ 只能同 DP 度原样读回，或先转 universal"]
    Q3 -- "是" --> OK["<b>自动重分片</b><br/>• 本地块 ∩ 磁盘块 → ReadItem<br/>• DP / FSDP / TP / CP 任意变化，零通信"]
    classDef good fill:#e6f4ea,stroke:#2e7d32;
    classDef work fill:#fff4e5,stroke:#ef6c00;
    classDef q fill:#e3f2fd,stroke:#1565c0;
    class OK good;
    class K,M,N work;
    class Q1,Q2,Q3 q;
```

在三个条件都满足的情况下，DP 度、FSDP 分片数、TP 度、CP 度的任何变化都由上面的交集算法吸收。三种情况需要额外工作：

- **PP 切分点变化**：PP 不切张量，切的是层。`layers.31.wq.weight` 无论在哪个 stage 都叫这个名字，所以 PP 度变化本身没问题；但 Megatron 的 `model0`/`model1` 这种按虚拟 stage 编号的顶层 key 会变，需要 planner 展平（Megatron 的 `MCoreSavePlanner` 用 ShardedTensor 的 `key` 而不是 dict 路径）。torchtitan 通过 `ModelWrapper` 把多个 stage 的 state_dict 合成一个扁平 dict 解决同一问题。
- **优化器状态的分片不跟随参数**：Megatron 分布式优化器默认把 fp32 主参数与矩按"bucket 里的连续字节"切给 DP rank，与参数的逻辑形状无关。磁盘上记的是"bucket b 的第几个元素到第几个元素"，而不是"参数 X 的第几块"：DP 度变了，bucket 还是那个 bucket，重新切一次就行；TP / PP 变了，bucket 里装的东西变了，就读不回来（第七章第 4 节的 `dp_reshardable` vs `fully_reshardable`）。
- **张量本身的定义随并行度变化**：MoE 专家权重在 EP 下按专家切、专家数不变时可重分片；但若使用把多个专家拼成一个 `[E_local, …]` 张量的 grouped GEMM 布局，`E_local` 随 EP 度变，全局形状不一致就直接报 `Size mismatch`。Megatron 用 `ShardedTensorFactory` 把这类张量在保存时拆成每专家一块、加载时合回去。

DeepSpeed 的 ZeRO checkpoint 不满足上面的条件——它的 `zero_pp_rank_X_..._optim_states.pt` 里是该 DP rank 的展平 fp32 缓冲区，不带全局坐标，所以换 DP 度必须先离线转换成 universal checkpoint（第八章）。

### 4. 回答核心问题：15 个节点而不是 16 个

假设原配置 16 节点 128 卡、TP=8、PP=1、FSDP=16。坏了一个节点、只剩 15 个，能不能直接加载？

分两层看。**checkpoint 层**：可以。FSDP 从 16 变 15，每个参数的 DTensor 分片从 16 块变 15 块，`create_read_items_for_chunk_list()` 为每个新块算出与旧块的交集——每个新块都恰好跨两个旧块（新块长 1/15，比旧块的 1/16 长，又不到两个旧块），各发两个读请求；优化器状态跟随参数，同样处理；`train_state`、`lr_scheduler` 是标量，任何 rank 都能读。**训练层**：global batch 是 $$d \times b \times m$$，DP 从 16 变 15 时要么 $$m$$ 或 $$b$$ 跟着变（Megatron 会因 global batch 不能被 $$d \times b$$ 整除而报错），要么接受 global batch 变成原来的 15/16 并相应改 lr。torchtitan 按 token 数算：`gradient_accumulation_steps` = `num_tokens_per_train_step` / (`num_tokens_per_dp_rank` × DP 度)。每个 DP rank 一次前向吃 4 条 8192 token 的序列（32768 token）、每步 4194304 token 时，16 个 DP rank 累积 8 次；变成 15 个后 $$4194304 / (32768 \times 15) \approx 8.53$$ 不是整数，抛 `ValueError`。所以答案是：**DCP 层面直接加载没有问题，需要人为决定的是训练配方在 15/16 规模下怎么办**——这是[《容错与弹性》](/fault-tolerance-and-elastic-training.html)的起点（torchft 的副本组模型允许 DP 副本数动态变化）。

重分片本身可以用一个 4 → 3 的缩小例看清（toy `reshard` 实测的块表）：

![4 rank 存的 24 元素磁盘块与 3 rank 加载块的区间交集](/img/in-post/distributed-checkpoint-reshard-4to3.svg)

`toys/08_ckpt_toys.py` 在 gloo 上起真实的多进程 `torch.distributed.checkpoint`：4 rank 存、3 rank 和 2 rank 加载，每个 rank 的本地块与误差：

<details markdown="1"><summary>08_ckpt_toys.py：save / reshard 实测输出</summary>

```text
== dcp.save → ckpt/（4 rank，每 rank 一个分片文件）
  .metadata  2297 B
  __0_0.distcp  4731 B
  __1_0.distcp  6308 B
  __2_0.distcp  4731 B
  __3_0.distcp  4731 B

== .metadata：storage_data（磁盘块 → 文件内偏移）
  opt.m chunk@(0,)  -> __0_0.distcp off=1577 len=1577
  opt.m chunk@(6,)  -> __1_0.distcp off=1577 len=1577
  opt.m chunk@(12,) -> __2_0.distcp off=1577 len=1577
  opt.m chunk@(18,) -> __3_0.distcp off=1577 len=1577
  opt.v chunk@(0,)  -> __0_0.distcp off=3154 len=1577
  ...
  w chunk@(0,)  -> __0_0.distcp off=0 len=1577
  w chunk@(6,)  -> __1_0.distcp off=0 len=1577
  w chunk@(12,) -> __2_0.distcp off=0 len=1577
  w chunk@(18,) -> __3_0.distcp off=0 len=1577

===== reshard → 3 rank =====
  rank 0: 本地块 w[0:8]  误差 w=0.0e+00 m=0.0e+00 v=0.0e+00
  rank 1: 本地块 w[8:16] 误差 w=0.0e+00 m=0.0e+00 v=0.0e+00
  rank 2: 本地块 w[16:24] 误差 w=0.0e+00 m=0.0e+00 v=0.0e+00

===== reshard → 2 rank =====
  rank 0: 本地块 w[0:12]  误差 w=0.0e+00 m=0.0e+00 v=0.0e+00
  rank 1: 本地块 w[12:24] 误差 w=0.0e+00 m=0.0e+00 v=0.0e+00
```

</details>

注意 `train_state` 这个标量只落在 `__1_0.distcp` 里：planner 去重时 rank 0 已有三块，`train_state` 派给计划字节为 0 且编号最小的 rank 1，四个副本只写一份。每个 `WriteItem` 在文件里占 1577 B，所以 `__1_0.distcp` 是 6308 B，比其余三个多 1577 B。

数据加载器是另一个坑：它的状态按 DP rank 存，16 份状态装到 15 个 rank 里没有自然的映射。torchtitan 的 `GrainDataLoader` 会检查这一点，DP 度变了就抛 `ValueError: cannot resume after changing the effective data-parallel degree`；要继续只能设 `exclude_from_loading=["dataloader"]`，放弃数据位置。Megatron 的 dataloader 状态文件也是按 DP rank 分的。实践中的做法是记录**全局已消费的 sample 数**，重启时用它重建每个 rank 的起点，而不是恢复每个 rank 的私有迭代器状态——[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)的[「Megatron：位置是一个整数」](/training-stability-and-data-pipeline.html#3-megatron位置是一个整数)讲这件事。

## 六、异步保存

### 1. 三段时间线

同步保存的时间线是：训练停 → GPU→主机拷贝 → plan 通信 → 写文件 → fsync → 写 `.metadata` → 训练继续，δ 是全部。异步保存把它切成三段：

![异步保存的三段时间线](/img/in-post/distributed-checkpoint-async-save-three-segments.svg)

δ 从"全部写入时间"变成"staging 时间"，后者只由 PCIe 带宽与要拷的字节数决定。每卡 350 MB（405B/16K 卡）或 1 GB（70B/1024 卡）在标称 64 GB/s 的 PCIe 5.0 上约 5 ms、16 ms；按实际的 25 GB/s 算约 14 ms、40 ms。写入本身在后台进行，只要它在下一次保存开始前完成即可。

### 2. `dcp.async_save` 的实现

`state_dict_saver.py` 的 `async_save()` 的步骤：

1. 检查进程组含 CPU 后端（`torch.device("cpu") in pg._device_types`），否则报错要求用 `cpu:gloo,cuda:nccl` 初始化——后台线程里的 plan 通信不能走 NCCL。
2. 确定 stager，按三条规则依次判断：
   - 传了 `async_stager` 就用它（调用者自己负责最后 `close()`）；
   - 没传但 `storage_writer` 本身是 `AsyncStager`（`FileSystemWriter` 就是），用 `storage_writer`；
   - 两者都没有，创建 `DefaultStager(StagingOptions(False, False, False, False))`，并在保存完成后自动关掉它。注意这四个 `False`：**默认路径不用 pinned memory、不用共享内存、不异步 staging、不用 non-blocking 拷贝**，是最保守也最慢的配置（`StagingOptions` 这个 dataclass 自己的字段默认值反而全是 `True`，所以手写 `DefaultStager()` 拿到的是全开的那一套）。
3. `state_dict = _stateful_to_state_dict(state_dict)`，然后 `async_stager.stage(state_dict)`——这一步在调用线程里跑，是 δ 的主体。
4. 按 `async_checkpointer_type` 选 `_ThreadBasedAsyncCheckpointExecutor` 或 `_ProcessBasedAsyncCheckpointExecutor`，`execute_save()` 把 staged dict 交给它，返回 `Future`。若 stager 返回的是 `Future`（异步 staging），则返回 `AsyncSaveResponse(staging_completion, upload_completion)` 两个 future。

`staging.py` 里有三个 stager：

- `BlockingAsyncStager`：用 `torch/distributed/_state_dict_utils.py` 的 `_create_cpu_state_dict()` + `_copy_state_dict()` 同步拷到 CPU；`cache_staged_state_dict=True` 时保留一份 pinned 的 CPU state_dict 复用，省去每次分配与 pin 的时间（pin 一大块内存本身要几百毫秒），代价是常驻主机内存。`FileSystemWriter(cache_staged_state_dict=...)` 就是把这个参数传给它。
- `DefaultStager(StagingOptions)`：全功能版，四个开关各管一件事。
  - `use_pinned_memory`：用 pinned 内存。
  - `use_shared_memory`：把 CPU 张量放进共享内存（进程式 executor 需要）。
  - `use_async_staging`：在单线程 `ThreadPoolExecutor` 里做拷贝，返回 `Future`。
  - `use_non_blocking_copy`：在单独的 `torch.Stream` 上发 `copy_(non_blocking=True)` 再 `synchronize()`。

  底层是 `_state_dict_stager.py` 的 `StateDictStager`：按 storage 而不是按 tensor 缓存 CPU 副本（`WeakIdKeyDictionary`），同一 storage 的多个视图只拷一次，且**下一次保存时若源 storage 没变则复用已分配的 pinned 缓冲**——这就是 torchtitan `ModelWrapper` 要保证 state_dict 里张量的 storage 稳定的原因。
- `_ReplicationStager`：把 staged dict 同时发给另一个 rank 做副本，是第九章"邻居恢复"在 DCP 里的实验性实现。

### 3. 线程还是进程

`_async_thread_executor.py` 的 `_ThreadBasedAsyncCheckpointExecutor` 在一个单 worker 的 `ThreadPoolExecutor` 里调 `save()`。简单，但线程受 GIL 约束：plan 阶段的 pickle、`torch.save` 的序列化都持 GIL，与训练循环的 Python 部分争抢。训练循环若是 CPU 发射受限的（[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)拆 MFU 损失时的第六项，[「CPU 发射开销」](/thousand-gpu-configuration-and-mfu-tuning.html#7-cpu-发射开销)），后台保存会直接拉长 step 时间。

`_async_process_executor.py` 的 `_ProcessBasedAsyncCheckpointExecutor` 用 `multiprocessing` 的 `spawn` 起一个常驻的 `_AsyncCheckpointProcess`，子进程用 `_ProcessGroupInitInfo` 里的信息自己初始化一个 gloo 进程组（所以所有 rank 的子进程组成了一个平行的"checkpoint 世界"），通过 `Pipe` 接收保存请求；staged dict 必须在共享内存里（`use_shared_memory=True`），子进程直接读，不再拷贝。GIL 问题消失，代价是多一个进程、一套进程组、以及 `/dev/shm` 的容量——容器默认的 64 MB shm 显然不够，得挂大。torchtitan 的 `async_with_pinned_mem` 模式就是 `PROCESS` executor + 四个 `True` 的 `StagingOptions`。

### 4. staging 的主机内存代价

每张卡要 stage 的字节就是它唯一持有的 checkpoint 字节，乘上一个"几份"的系数：

| 配置 | 每卡唯一字节 | 每节点 staging | 双缓冲 / 缓存时 | 备注 |
|---|---|---|---|---|
| 405B / 16384 卡（14 B/参数） | ~350 MB | ~2.8 GB | ~5.6 GB | 节点 1–2 TB 内存，可忽略 |
| 70B / 1024 卡（14 B/参数） | ~1.0 GB | ~7.7 GB | ~15 GB | 同上 |
| 8B / 8 卡 FSDP2（12 B/参数） | ~12 GB | ~96 GB | ~190 GB | 单节点 8 卡、全部状态都在这一个节点上： pinned 内存占掉主机内存的相当一部分 |

Table: staging 的主机内存代价

第三行是练手项目的规模，也是最容易踩坑的规模：8B 模型的 12 字节/参数在 8 卡上摊下来每卡 12 GB，pinned 之后这块内存不能被换出、不能给 page cache、不能给数据加载 worker；`cache_staged_state_dict=True` 或 `StateDictStager` 的缓存复用意味着它常驻。共享内存模式下它还要算进 `/dev/shm` 的限额。千卡规模反而轻松——总字节被摊得很薄。

除了容量，pinned 内存的**分配时间**也要算：`cudaHostAlloc` 几 GB 要几百毫秒到一秒，若每次保存都重新分配，δ 就多了这一秒。这就是 `cache_staged_state_dict` 与 `StateDictStager` 缓存存在的原因。

toy `async` 在 CPU 上量同一件事：`dcp.save` 阻塞 311.6 ms，`dcp.async_save` 返回前只阻塞 20.9 ms（staging），后台写完共 57.6 ms——CPU 数字只说明形状，量级要按 GPU/磁盘的实际带宽换算。

### 5. 异步保存的隐藏成本

异步保存把 δ 从分钟降到亚秒，但四样东西没有消失，只是换了形态：

- **后台 I/O 与训练争资源**。写文件的线程或进程占 CPU 核、占内存带宽、若 PFS 走以太网还占网卡——与数据加载 worker、与 NCCL 的主机侧代理线程争。Megatron 为此给异步 worker 设 nice 值与 I/O 优先级（`async_ckpt_cpu_priority`、`async_ckpt_io_priority`，由 NVRx `async_ckpt/core.py` 的 `_set_process_qos()` 设置：nice 默认 10，I/O 类默认 3，即 idle）。表现是保存期间 step 时间上浮几个百分点，练手项目会测这个数。
- **上一次没写完就到了下一次**。`async_save` 的调用者必须在下一次保存前 `future.result()`（torchtitan 的 `maybe_wait_for_saving()` 在 `_save()` 开头做这件事）。若写入时间 > 保存间隔，训练会在这里等——异步保存的**间隔下限就是后台写入时间**。
- **staging 的正确性窗口**。`use_async_staging=True` 时拷贝在后台线程进行，训练不能在拷贝完成前修改参数——也就是 `optimizer.step()` 之前必须等 `staging_completion`。torchtitan 把 `checkpointer.maybe_wait_for_staging()` 放在 `TrainingEngine.optim_step()` 的开头，之后才裁剪梯度、更新参数：前向反向已经和拷贝重叠过了，只在真正要改参数时才等。这是 δ 能进一步压低的原因：staging 与整个前向反向重叠，训练只在 `optim_step()` 开头等剩余部分。窗口的另一端也要守住：拷贝在 stager 自己的 stream 上跑，不会自动等计算 stream，所以 torchtitan 保存前先调 `staging_stream.wait_stream(torch.accelerator.current_stream())`，否则可能在上一次 `step()` 还没写完时就开始拷。
- **GC**。staged dict 是几万个张量对象，Python 的分代 GC 会在保存期间被触发；torchtitan 在 `_save()` 里手动调 `GarbageCollector.collect()`（`async` 模式保存前后各一次，`async_with_pinned_mem` 只在保存前），NVRx 的 worker 主循环和写盘函数都套着 `_disable_gc()`，处理完一次保存才手动 `gc.collect()`。

把上面两个等待点（`staging_completion` 在 `optimizer.step()` 前、`upload_completion` 在下一次保存前）放到一条时间线上，就是 torchtitan `async_with_pinned_mem` 模式下"谁等谁"的完整关系：

```mermaid
%% 图：异步保存的时间线：staging 在 optimizer.step() 前必须等到，upload 在下一次保存前必须等到，中间与 step k+1 重叠
sequenceDiagram
    participant T as 训练循环（主线程）
    participant ST as staging（拷贝线程 / 拷贝 stream）
    participant EX as 后台 executor（线程或子进程）
    participant FS as 文件系统
    Note over T: step k 结束，调用 async_save
    T->>ST: stage(state_dict)，GPU→pinned host 拷贝开始
    ST-->>T: 立即返回 staging_completion future
    T->>EX: execute_save(staged dict)，得到 upload_completion future
    Note over T,ST: step k+1 的前向、反向与 D2H 拷贝重叠
    T->>T: forward / backward
    ST-->>T: staging_completion 完成
    Note over T: maybe_wait_for_staging，optimizer.step 前必须等到这里
    T->>T: 梯度裁剪、optimizer.step（此后才允许改参数）
    EX->>EX: plan，gloo reduce_scatter（不能碰 NCCL）
    EX->>FS: 写 __i_k.distcp 并 fsync
    EX->>FS: 写 .metadata.tmp 后 rename 为 .metadata
    FS-->>EX: 完成
    EX-->>T: upload_completion 完成
    Note over T: step k+2 … k+n 照常训练
    Note over T,EX: 下一次 async_save 前 maybe_wait_for_saving 等 upload_completion
```

δ 是训练真正停下来等的时间：同步 staging 时是整段拷贝，异步 staging 时只剩 `optimizer.step()` 前等拷贝尾巴的那一小段；后台写入越长，越有可能在最后一行把下一次保存挡住。

## 七、Megatron 的 dist_checkpointing

### 1. ShardedTensor：Megatron 的"全局坐标"

Megatron 早于 DTensor 建立了自己的分片描述。`megatron/core/dist_checkpointing/mapping.py` 的 `ShardedTensor` 是一个 dataclass：`key`（全局唯一名）、`data`（本地张量）、`global_shape`、`global_offset`、`axis_fragmentations`（每个轴被切成几段）、`replica_id`（这个分片在哪些维度上是复制的——DP 副本的 `replica_id` 不同，只有 `is_main_replica()` 为真的那个写）、`prepend_axis_num`（本地张量比全局少几维，PP 下把层号作为前置轴）、`allow_shape_mismatch`（词表 padding 之类允许全局形状不一致的张量）。构造函数 `ShardedTensor.from_rank_offsets()` 从 `(axis, rank, size)` 三元组算出 offset。

同一文件里还有三个类：

- `ShardedObject`：非张量对象的分片版（RNG 状态、数据加载器状态），有 `global_shape` 与 `global_offset` 但内容是 pickle；
- `ShardedTensorFactory`：保存时把一个张量按函数拆成多个 `ShardedTensor`、加载时合回来（MoE 专家、QKV 交错布局用它）；
- `LocalNonpersistentObject`：只在内存里、不落盘的东西。

模型侧的入口是每个 `MegatronModule` 的 `sharded_state_dict()`：TP 切分的 `ColumnParallelLinear` 返回按第 0 维分片的 `ShardedTensor`，`RowParallelLinear` 按第 1 维，LayerNorm 全复制（`replica_id` 含 TP rank），Transformer 层的 key 用全局层号——这一步把并行布局翻译成全局坐标，与 DCP 里 `_create_chunk_from_dtensor()` 做的事一样，只是手写。

### 2. serialization 与 strategies

`megatron/core/dist_checkpointing/serialization.py` 的 `save(sharded_state_dict, checkpoint_dir, sharded_strategy, async_sharded_save, ...)` 分六步：

1. 应用 factories，剥离 `LocalNonpersistentObject`。
2. 抽出所有 `ShardedBase`（`ShardedTensor` 与 `ShardedObject`），剩下的 `args`、`iteration`、调度器状态等是公共状态。
3. 校验分片完整性（`validation.py` 的 `validate_sharding_integrity()`）：每个全局张量的每一块恰好被一个 main replica 覆盖。
4. 把公共状态整个包成一个 key 为 `common_state` 的 `ShardedObject`，`replica_id` 填本 rank 号，于是只有 rank 0 是 main replica、只有它写。
5. 用 `sharded_strategy` 把 `common_state` 和所有分片一起写成 DCP 文件。
6. 各 rank 都写完后，rank 0 写 `metadata.json`（`core.py` 的 `CheckpointingConfig`：`sharded_backend` 与版本）；开了 `verify_integrity` 再写一份哈希清单。

第 4 步让目录里只剩一种数据文件：公共状态不再单独写 `common.pt`。加载侧两种都认，`load_common_state_dict()` 先找 `common.pt`，没有才从 DCP 文件里读 `common_state`，所以旧 checkpoint 照常能加载。自己写的脚本如果直接 `torch.load("common.pt")` 拿 `args`，要改成调这个函数。

`load()` 对称，多一个 `strict` 参数（`validation.py` 的 `StrictHandling` 枚举：`assume_ok_unexpected` / `log_unexpected` / `raise_all` / `return_all` 等八种，对应 `--dist-ckpt-strictness`）。

真正的读写在 `strategies/` 里：

- `strategies/torch.py` 的 `TorchDistSaveShardedStrategy` / `TorchDistLoadShardedStrategy`：后端 `torch_dist`。`mcore_to_pyt_state_dict()` 把 `ShardedTensor` 翻译成 PyTorch 的 `ShardedTensor`（legacy 分片抽象，DCP 支持它）；`MCoreSavePlanner` / `MCoreLoadPlanner` 继承 DCP 的 `DefaultSavePlanner` / `DefaultLoadPlanner`，加上 `replica_id` 感知的去重（`keep_only_main_replica=True`——比 DCP 按字节均衡的去重更贴合 Megatron 的复制语义）与 `allow_shape_mismatch` 处理。同步的 `save()` 直接调 PyTorch 的 `checkpoint.save` + `FileSystemWriter`，异步的 `async_save()` 换成 NVRx 的写入器（下一节）。所以**Megatron `torch_dist` 目录里的 `.distcp` 与 `.metadata` 就是 DCP 的文件**，用 `dcp.load` 或 `FileSystemReader` 能直接读（key 是 Megatron 的 `ShardedTensor.key`）。
- `strategies/fully_parallel.py` 的 `FullyParallelSaveStrategyWrapper`：包在任何 save 策略外面，用 `distribute_main_replicas_with_precomputed_distribution()` 在 DP 组内重新分配"谁是 main replica"——原本 DP rank 0 写全部模型参数、其他 rank 空闲，改成按字节贪心摊到所有 DP rank，让每个 rank 写的量接近均衡。`do_cache_distribution=True` 时缓存分配结果。这是 `--ckpt-fully-parallel-save`（默认开）。`FullyParallelLoadStrategyWrapper` 对称：每个 rank 读一部分，再用 `exchange_utils.py` 的 broadcast / gather 分发给需要的 rank（`--ckpt-fully-parallel-load`，默认关；`ckpt_fully_parallel_load_exchange_algo` 选算法）。
- `strategies/nvrx.py`：检查 NVRx 是否装了、版本够不够（至少 0.7.1），并把写函数、参数、finalize 回调包成 NVRx 的 `AsyncRequest`。

### 3. 异步保存：NVRx 的常驻 worker

Megatron 自己不再带异步写入的实现，`--async-save` 全部交给 NVRx（nvidia-resiliency-ext）的 `checkpointing.async_ckpt`，并且必须同时开 `--use-persistent-ckpt-worker`，否则参数检查直接断言失败。没装 NVRx 时同步保存不受影响，异步保存抛 `ModuleNotFoundError`。

每个训练进程旁边有一个 `spawn` 出来的 worker 进程（`PersistentAsyncCaller`），启动训练时就预热好，之后一直活着。两个进程之间有三条队列：

![Megatron 异步保存时训练进程、NVRx worker 进程与三条队列里的内容](/img/in-post/distributed-checkpoint-nvrx-async-worker.svg)

一次保存按编号走：

1. **plan（训练进程）**：`save_state_dict_async_plan()` 算出本 rank 写哪些块，得到一个 `AsyncRequest`：写函数、参数、finalize 回调，外加一个负责把张量拷到主机的 `preload_fn`。
2. **入队**：`schedule_async_call()` 往 `preload_q` 放一个编号，往 `queue` 放请求。请求里的 GPU 张量只传 CUDA IPC 句柄，不传字节。
3. **等拷贝**：训练主线程停在 `preload_q.join()`。worker 拿到句柄后自己把显存拷进它的主机内存，拷完 `task_done()`，主线程才继续。**δ 就是第 1 步加这段等待**，写盘不在里面。
4. **写盘（worker）**：写 `.distcp` 并 `fsync`，写完把编号放进 `comp_q`。
5. **finalize（训练进程）**：训练循环每步调一次 `maybe_finalize_async_save(blocking=False)`，看 `comp_q` 里有没有编号，再做一次集合通信确认所有 rank 都写完了。都写完才执行回调，依次写 `.metadata`、`metadata.json`、`latest_checkpointed_iteration.txt`。

**说明**：

- **提交标记由训练进程写**。DCP 的 `async_save` 把 `.metadata` 也放在后台写，这里则留到训练循环里某一步的 finalize。worker 写完之后、下一次检查之前任务挂掉，数据文件齐全但没有标记，这份 checkpoint 不算数。
- **等待发生在保存当步**。torchtitan 的 `async_with_pinned_mem` 把拷贝与下一步的前向反向重叠，只在 `optim_step()` 开头等；这里主线程原地等拷贝完，所以不需要另外守"改参数之前"那个窗口。
- **`--async-ckpt-use-cpu-shm`**：改由训练进程先把张量拷进 `/dev/shm`，再把共享内存交给 worker。用在 CUDA IPC 资源紧张的机器（如多节点 NVLink）上，代价是 `/dev/shm` 要放得下本 rank 的全部 checkpoint 字节。

**计划缓存**：第 1 步的 plan 要在所有 rank 之间 gather，规模大了很慢。`--ckpt-assume-constant-structure` 打开后：

1. 进程内第一次保存时，每个 rank 给自己要写的块算哈希，一次 all-reduce 求和，与加载 checkpoint 时拿到的元数据比对。一致就直接复用那份元数据，不一致才 gather 重建。
2. 之后的保存沿用上一次的计划和元数据，不再通信。
3. 每个 rank 仍会在本地重算自己的计划；与上次不同就抛 `RuntimeError: rank N: the local save plan differs from the previous save's…`，不会悄悄写错。

### 4. 分布式优化器的四种分片

`megatron/core/optimizer/distrib_optimizer.py` 的 `DistributedOptimizer.sharded_state_dict()` 按 `metadata['distrib_optim_sharding_type']` 分派到四种实现，这是 Megatron checkpoint 里最能体现"格式决定可重分片性"的地方：

| sharding_type → 实现函数 | 磁盘表达 | 可重分片性 | 代价 |
|---|---|---|---|
| `dp_reshardable`（默认）→ `sharded_param_state_dp_reshardable` | 每个 bucket 是一个一维全局张量（不含桶尾 padding），各 rank 存自己那一段 | 只能变 DP 度 | 零通信、零拷贝 |
| `fully_reshardable`（`--dist-ckpt-optim-fully-reshardable`）→ `sharded_param_state_fully_reshardable` | 每个参数的 fp32 主副本与两个矩按模型张量的分片描述存（与模型参数同坐标） | TP/PP/EP/DP 任意 | 保存时要把连续缓冲按参数切开、加载时合回；额外内存与时间 |
| `fully_sharded_model_space` → `sharded_param_state_fs_model_space` | 同上的旧实现 | 同上 | 标注将废弃 |
| `dp_zero_gather_scatter` → `sharded_param_state_dp_zero` | DP rank 0 gather 全部后写 | 只能变 DP 度 | 通信量大；标注将废弃 |

Table: DistributedOptimizer 的四种分片

两种格式在磁盘上"一块"的含义，以同一个 bucket 为例，`dp_reshardable` 按字节等分给 DP rank，`fully_reshardable` 按参数边界切：

![dp_reshardable 与 fully_reshardable 在 bucket 上的切法](/img/in-post/distributed-checkpoint-optimizer-bucket-sharding.svg)

- `dp_reshardable`：磁盘上一块 = "bucket b 的第 15 到第 29 个元素"。整个 bucket 的 `exp_avg` 是一个一维 `ShardedTensor`，rank 的区间再按参数边界分成几个小块，全局坐标是桶内的位置。DP 变 → 还是同一个一维张量，重新求交集就行；TP 变 → 参数大小与排列变 → 桶内的位置不再对应原来的参数。
- `fully_reshardable`：磁盘上一块 = "p1 的 exp_avg 的第 j 块"（与模型参数同全局坐标）。保存时把 rank 持有的字节区间按参数边界切开、还原成参数形状；加载时反向——多一次切拼，换来 TP/PP/EP/DP 任意变。

默认的 `dp_reshardable` 之所以只能变 DP，是因为 bucket 的边界与切分依赖 `DistributedOptimizer` 内部的参数排列——同一个模型在 TP=4 与 TP=8 下 bucket 里的字节顺序不同。

变 DP 也有一个前提：**两次运行的 bucket 划分要相同**。加载时会断言每个 bucket 的元素数与 checkpoint 里记的一致，而开着 `--overlap-grad-reduce` 时，默认的 bucket 大小是 $$\max(4 \times 10^7,\ 10^6 \times \text{DP 度})$$ 个元素：DP 度不超过 40 时是常数，超过之后随 DP 度变。大规模任务打算换 DP 度恢复，就用 `--ddp-bucket-size` 把它固定下来。

想换 TP/PP 加载，保存时就得用 `fully_reshardable`。`distrib_optim_fully_reshardable_mem_efficient` 是它的省内存变体（gloo 通信、单 rank 写）。`--no-ckpt-fully-parallel-save` 会让 `dp_reshardable` 格式连 DP 都不能变（`CheckpointConfig.fully_parallel_save` 的文档说明如此）。

### 5. `CheckpointConfig` 与参数族

Megatron 的 CLI 参数由 dataclass 生成（[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)讲过 `megatron/training/argument_utils.py` 的 `ArgumentGroupFactory`：字段名下划线换连字符）。checkpoint 相关字段在 `megatron/training/config/training_config.py` 的 `CheckpointConfig`，对应的 CLI：

| 字段（CLI） | 含义 |
|---|---|
| `save` / `load` / `save_interval`（`--save-interval`） | 目录与持久 checkpoint 间隔 |
| `ckpt_format`（`--ckpt-format`） | `torch` \| `torch_dist`（默认）\| `torch_dcp` \| `fsdp_dtensor` |
| `async_save`（`--async-save`） | 异步保存；支持 `torch_dist`、`torch_dcp`、`fsdp_dtensor`，必须同时开 `use_persistent_ckpt_worker` |
| `async_strategy`（`--async-strategy`） | 只剩 `nvrx`，标注将移除 |
| `use_persistent_ckpt_worker` | 常驻后台 worker；`async_ckpt_cpu_priority` / `async_ckpt_io_priority` 调它的 nice 与 I/O 类 |
| `async_ckpt_use_cpu_shm` | 训练进程先拷到 CPU 共享内存再交给 worker（避开 CUDA IPC） |
| `dist_ckpt_workers` | 每个 rank 写几个文件（默认 1），只对异步保存生效 |
| `save_retain_interval` | 每隔多少步永久留一个 checkpoint，其余的存好下一个就删；必须是 `save_interval` 的整数倍 |
| `fully_parallel_save`（`--no-ckpt-fully-parallel-save` 关） | DP 组内分摊写入；`fully_parallel_load`（`--ckpt-fully-parallel-load`） |
| `ckpt_assume_constant_structure` | 结构不变 → 缓存计划与全局元数据 |
| `dist_ckpt_optim_fully_reshardable` | 分布式优化器用 `fully_reshardable` 格式 |
| `dist_ckpt_strictness` | 加载时 key 不匹配的处理（`StrictHandling`） |
| `ckpt_load_validate_sharding_integrity` | 加载时校验每块恰被一个 main replica 访问 |
| `non_persistent_save_interval` / `non_persistent_ckpt_type`（`global` \| `local`；`in_memory` 还没实现，选了断言失败）/ `non_persistent_local_ckpt_dir` / `non_persistent_local_ckpt_algo`（`fully_parallel` \| `atomic`） | 第九章的本地 checkpoint |
| `replication` / `replication_jump` / `replication_factor` | 本地 checkpoint 的跨节点副本（借 NVRx）；要求类型为 `local`，`replication_jump` 必填，`replication_factor` 默认 2；rank 总数要能被两者的乘积整除 |
| `verify_integrity` | 保存时对文件做哈希清单、加载时校验；只支持 `torch_dist` |
| `use_checkpoint_args` / `use_mp_args_from_checkpoint_args` | 从 checkpoint 里恢复模型 / 并行参数 |
| `no_load_optim` / `no_load_rng` / `finetune` | 部分加载 |

Table: CheckpointConfig 的字段与 CLI

`megatron/training/checkpointing.py` 的 `save_checkpoint()` 是把这些串起来的地方：`generate_state_dict()` 组 dict → 按 `ckpt_format` 选路径（`torch_dist` 走 `dist_checkpointing.save()`，可传 `async_sharded_save=True` 得到 `AsyncRequest`）→ `--async-save` 时 `schedule_async_save()`，finalize 回调里写 `latest_checkpointed_iteration.txt`（`get_checkpoint_tracker_filename()`）——这个文件是 Megatron 的"提交标记"，晚于全部数据文件写，加载时 `read_metadata()` 读它决定加载哪个 iteration。`load_checkpoint()` 先 `_load_base_checkpoint()` 按 `_get_checkpoint_format()` 判断目录格式（`auto_detect_ckpt_format`），`torch_dist` 时先用 `load_common_state_dict()` 拿 `args`、再 `generate_state_dict()` 造出带 `ShardedTensor` 的"空"模板（`is_loading=True`）、交给 `dist_checkpointing.load()` 填充。`fix_query_key_value_ordering()` 处理 `checkpoint_version` < 2.0 的 QKV 布局——这是版本兼容在代码里的形状。

## 八、DeepSpeed 与 torchtitan

### 1. DeepSpeed：CheckpointEngine 与 universal checkpoint

DeepSpeed 的 checkpoint 抽象在 `deepspeed/runtime/checkpoint_engine/checkpoint_engine.py` 的 `CheckpointEngine`：`create(info)` / `save(state_dict, path)` / `load(path)` / `commit(info)` 四个方法，加 `is_data_parallel_writer(dp_rank)`（哪些 DP rank 参与写）与 `is_decoupled()`。`utils.py` 的 `create_checkpoint_engine()` 按 JSON 配置选实现：

| 实现 | 选择条件 | 行为 |
|---|---|---|
| TorchCheckpointEngine | 默认 | torch.save / torch.load，写完不 fsync |
| FastCheckpointEngine | checkpoint.writer 配置存在、decoupled=false | 双缓冲 io_buffer_size（默认 256 MB）的流式写，关闭文件前 fsync； data_parallel = replica ∣ socket ∣ machine 决定 DP 副本 内谁写（越粗的单位写的 rank 越少） |
| DecoupledCheckpointEngine | writer.decoupled = true | spawn 一个常驻子进程，save 只是把 state_dict 放进 mp.SimpleQueue，由子进程用 FastCheckpointEngine 写；即 DeepSpeed 的异步保存 |
| DataStatesCheckpointEngine | datastates.enabled | DataStates-LLM 的异步多级引擎；没装它的包就退回 TorchCheckpointEngine |

Table: DeepSpeed CheckpointEngine 的实现与选择条件

`DeepSpeedEngine.save_checkpoint()`（`deepspeed/runtime/engine.py`）的流程：`checkpoint_engine.create(CheckpointCommitInfo(tag, save_dir, save_latest))` → `_save_checkpoint()` 写 `mp_rank_XX_model_states.pt`（`_get_ckpt_name()`，每个 TP×PP 位置一份、DP 副本中一份）→ ZeRO 开启时 `_save_zero_checkpoint()` 写 `zero_pp_rank_X_mp_rank_XX_optim_states.pt`（`_get_zero_ckpt_name()`，**每个 DP rank 一份**）→ 各 rank `checkpoint_engine.commit()` → `dist.barrier()` → rank 0 写 `latest`（先写临时文件、fsync，再 `os.replace`）。

Decoupled 模式的提交往后挪：`save_checkpoint()` 返回时子进程还在写，等到**下一个梯度累积边界**的 `engine.step()`，在更新参数之前等子进程写完（最多 300 s）、barrier、rank 0 写 `latest`。所以它能藏起来的写入时间只有一个 step；写得比一个 step 慢，多出来的部分照样停训练。这与 DCP、NVRx 可以跨很多个 step 慢慢写不同。

ZeRO 文件里是该 rank 的 fp32 展平缓冲区与优化器状态——它们与 DP 度、与 `zero_optimization` 的 partition 方式绑定，换 DP 度加载会因为分片形状对不上而失败。

解法是 **universal checkpoint**（`deepspeed/checkpoint/`）：离线脚本 `ds_to_universal.py` 读一个 ZeRO checkpoint，`extract_zero_shards()` 把每个 DP rank 的展平缓冲按参数切开（`dump_param_fragment()`：每个参数每个状态一个文件片段），`merge_tp_slices()` 把 TP 切片按 `reshape_meg_2d.py` 的规则合成完整张量（ZeRO-3 走 `merge_zero3_slices()`），输出一个"每参数一个目录、每个状态一个 `.pt`"的与并行无关的布局，并写 `latest_universal`。加载时 JSON 配 `"checkpoint": {"load_universal": true}`，`engine.load_checkpoint()` 走 `load_universal_checkpoint()` 分支，`deepspeed/checkpoint/universal_checkpoint.py` 的 `load_hp_checkpoint_state()` 按当前 TP rank / world size 从完整张量切出本 rank 的那份、再装进 ZeRO 的展平缓冲。

对照 DCP：universal checkpoint 也是"磁盘上是全局张量"，只是分两步——先离线合并成全局、再在线切分；DCP 把两步合成加载时的一次交集计算。前者多一次全量读写（5.7 TB 的模型要转几十分钟到几小时），后者零额外 I/O。DeepSpeed 的 `deepspeed_checkpoint.py` 的 `DeepSpeedCheckpoint` 与 `zero_checkpoint.py` 的 `ZeROCheckpoint` 是这套转换的目录解析层。

### 2. torchtitan：`CheckpointManager` 怎么包 DCP

torchtitan 把 checkpoint 放在 `torchtitan/components/checkpointer/`：`base.py` 的 `BaseCheckpointManager`（`load` / `save` / `maybe_wait_for_staging` / `maybe_wait_for_saving` / `close` 五个接口）与 `ModelWrapper`，`dcp.py` 的 `CheckpointManager`（DCP 实现），`torch_checkpointing.py` 的 `TorchCheckpointingManager`（另一套基于外部 `torch_checkpointing` 包的实现，本文不展开）。

`CheckpointManager` 的要点：

- **配置**：`checkpointer=None` 就是不存。`BaseCheckpointManager.Config` 的字段按用途分：
  - 存在哪、多久一次、留几个：`folder`（可以是 fsspec 支持的远程地址）、`interval`（默认 500）、`keep_latest_k`（默认 10，0 是全留）、`enable_first_step_checkpoint`。
  - 从哪加载：`load_step`、`initial_load_path` / `initial_load_model_only` / `initial_load_in_hf`、`exclude_from_loading`。
  - 最后一步怎么存：`last_save_model_only`（默认开）/ `last_save_in_hf`、`export_dtype`。
  - 异步：`async_mode`，取 `disabled` / `async` / `async_with_pinned_mem`。
- **states 字典**：构造时把 `MODEL`、`OPTIMIZER`、`LR_SCHEDULER`（开了 EMA 再加 `EMA`）合进调用者传的 `extra_states`，数据加载器和 `train_state` 就在后者里。`_flattened_model_states_sd()` 在保存前把 `MODEL` 的内容提到顶层（key 直接是参数 FQN），这样导出的 checkpoint 与 HF 格式转换更直接。
- **`dcp_save()`**：`async` 模式调 `dcp.async_save(state_dict, checkpoint_id, process_group=self.pg)`——`self.pg` 是构造时 `dist.new_group(backend="gloo")` 建的；`async_with_pinned_mem` 模式额外传 `async_checkpointer_type=AsyncCheckpointerType.PROCESS` 与 `async_stager=self.stager`，stager 是 `DefaultStager(StagingOptions(use_pinned_memory=True, use_shared_memory=True, use_async_staging=True, use_non_blocking_copy=True))`，第一次保存时懒创建、`close()` 时释放；`disabled` 调 `dcp.save`。`to_hf=True` 时先用 `sd_adapter.to_hf()` 转 key、再用 `HuggingFaceStorageWriter` 写 safetensors，分片写完后 `consolidate_safetensors_files_on_every_rank()` 合并。
- **`_save()`**：`_should_save()` 判定（间隔、首步、末步）→ `maybe_wait_for_saving()` 等上一次的 `save_future` → `_purge_stale_checkpoints()` 腾位置 → `_create_checkpoint_id()` 得到 `folder/step-N` → 按模式保存，记录 `staging_future` / `save_future`。清理排在保存之前：只留 `keep_latest_k - 1` 个完整的 checkpoint，没有提交标记的残缺目录也一并清掉，路径放进 `purge_queue`，由一个 daemon `purge_thread` 在后台删——删除几百 GB 的目录在 PFS 上要几十秒，不能挡训练。
- **最后一步**：默认只存模型参数，写到 `exports/step-N`，**不能用来续训**。打算接着训，就设 `last_save_model_only=False`。
- **训练循环里的位置**：`TrainingEngine.optim_step()` 一开头调 `checkpointer.maybe_wait_for_staging()`，然后才裁剪梯度、更新参数；主循环每步之后调 `TrainingEngine.save_checkpoint(last_step=...)`。第六章第 5 节讲过为什么放这里。
- **`ModelWrapper` 的 storage 稳定性**：`state_dict()` 返回缓存的 dict，值与参数共享 storage；由 hook 产出的新张量（如把融合参数拆开的 hook）用 `copy_` 刷进旧缓冲而不是替换——为的是让 `StateDictStager` 的按 storage 缓存命中，pinned 缓冲跨保存复用。
- **`load()`**：`_find_load_step()` 扫描 `step-*` 目录，只认里面有 `.metadata` 的，取步数最大的；`_states_to_load(model_only)` 决定装哪些 key（`exclude_from_loading` 可排除 `dataloader` 等）；`_load_checkpoint()` 调 `dcp.load(state_dict, checkpoint_id)`，从 HF 权重初始化时换成 HF 的 storage reader 加 `sd_adapter.from_hf()`。

## 九、多级存储与存多久一次

### 1. 多级存储与邻居恢复

并行文件系统或对象存储是 checkpoint 的最终归宿，但它有两个问题：聚合带宽是全集群共享的（几百 GB/s 到 1 TB/s 量级），恢复时 16K 张卡同时读 5.7 TB 要几十秒到几分钟；而且它是共享基础设施，别的任务在写时你的读会变慢。本地 NVMe 每节点几 GB/s、全集群加起来几十 TB/s，且没人跟你争。于是形成两级：

| 层级 | 介质 | 频率 | 写到哪、多快 | 持久性 |
|---|---|---|---|---|
| 一级 | 本地 NVMe，或主机内存 | 每 N₁ 步一次 | 每 rank 写自己的分片到本机，秒级 | 不持久：节点坏了它那份分片就没了 |
| 二级 | 并行文件系统 / 对象存储 | 每 N₂ ≫ N₁ 步一次 | 分片写到共享存储，由聚合带宽决定 | 持久，恢复时从这里读 |

Table: 两级 checkpoint 存储的分工

一级 checkpoint 的问题是"节点坏了它的分片就没了"，解法是**副本**：每个 rank 的本地分片同时发一份给另外一个或几个节点（走 NCCL / RDMA，带宽远高于 PFS）。恢复时坏节点的替代者从持有副本的邻居节点拿数据，其余节点从自己的本地盘读——整个恢复不碰 PFS。Megatron 的 `non_persistent_ckpt_type="local"` 加 `--replication --replication-jump J --replication-factor F` 就是这个模型：`megatron/training/training.py` 从 NVRx 导入 `LocalCheckpointManager` 与 `CliqueReplicationStrategy`，J、F 按 **rank** 计，不按节点计；`non_persistent_local_ckpt_algo` 的 `fully_parallel` / `atomic` 决定本地写法。

NVRx 把全部 rank 分成互不重叠的**复制组**：每组 F 个 rank，相邻两个相差 J，组内每个 rank 都存一份全组的分片。所以 rank 总数必须能被 $$J \times F$$ 整除（`parse_group_sequence()` 里的断言）。J 取每节点的卡数，同组的 rank 就落在不同节点上。以 4 个节点、每节点 8 卡、J=8、F=2 为例：

![本地 checkpoint 的副本放置（4 节点 × 8 卡，replication_jump J=8，replication_factor F=2）](/img/in-post/distributed-checkpoint-local-checkpoint-replica-placement.svg)

恢复路径：节点 1 故障 → 替代节点上线 → 从节点 0 拉回 S8–S15；其余节点从本机 NVMe 读自己的分片。节点 0 和节点 1 同时坏，S0–S15 就一份都不剩，只能回到 PFS 上那个更早的 checkpoint；F 取 3 能多扛一个节点，代价是每个节点存三份。

DCP 侧 `staging.py` 的 `_ReplicationStager` 与 `_pg_transport.py` 的 `PGTransport`（通过进程组直接传 state_dict）是同一思路的构件，仍是内部 API，torchft 用后者做副本组之间的状态同步（[《容错与弹性》](/fault-tolerance-and-elastic-training.html)的[「恢复：从邻居拉参数而不是从存储读」](/fault-tolerance-and-elastic-training.html#4-恢复从邻居拉参数而不是从存储读)）。

多级存储改变了 Young 公式里的两个量：一级 checkpoint 的 δ 更小（本地写），所以 τ₁ 可以更短；二级只需要保证"节点整批丢失"这种低频事件下的恢复，τ₂ 可以按更低的故障率算。

### 2. Young 公式的推导

**例子**：取 δ = 60 s（5.7 TB 写到聚合 100 GB/s 的存储约 57 s，取整）、M = 11135 s（≈ 3.09 h，下一节 Llama 3 的数字），试几个保存间隔，把"存 checkpoint 占掉的比例"和"故障后回退重算占掉的比例"分开算：

| 间隔 τ | 存的开销 δ/τ | 回退的开销 τ/(2M) | 合计浪费 |
|---:|---:|---:|---:|
| 5 min（300 s） | 20.0% | 1.3% | 21.3% |
| 10 min（600 s） | 10.0% | 2.7% | 12.7% |
| 19.3 min（1156 s） | 5.2% | 5.2% | **10.4%** |
| 40 min（2400 s） | 2.5% | 10.8% | 13.3% |
| 80 min（4800 s） | 1.3% | 21.6% | 22.8% |

Table: δ = 60 s、M ≈ 3.09 h 时几个保存间隔的两项开销

**说明**：

1. 存太勤浪费在写上、存太疏浪费在重算上，两头都不划算。
2. 最低点恰好落在两列相等的那一行。

设 checkpoint 间隔 τ、每次开销 δ、故障服从均值为 M 的指数分布（M ≫ τ）。每个周期的长度是 τ + δ，其中有用工作 τ。故障发生时，从上一个 checkpoint 到故障点的工作作废，故障均匀落在周期内，期望作废 τ/2（严格说还要加重启与加载时间 R，[《容错与弹性》](/fault-tolerance-and-elastic-training.html)的[「有效训练时间的五项公式」](/fault-tolerance-and-elastic-training.html#2-有效训练时间的五项公式)把 R 放进来，这里先忽略）。单位时间的浪费由两项组成：

$$
f(\tau) = \frac{\delta}{\tau} + \frac{\tau}{2M}
$$

第一项是 checkpoint 本身占的比例（每 τ 秒花 δ 秒），第二项是回退损失占的比例（每 M 秒损失 τ/2 秒）。对 τ 求导令为零：

$$
-\frac{\delta}{\tau^2} + \frac{1}{2M} = 0 \quad\Longrightarrow\quad \tau_{opt} = \sqrt{2\delta M}
$$

代回去，最小浪费是两项相等时的 $$f_{min} = 2 \cdot \frac{\delta}{\tau_{opt}} = \sqrt{\frac{2\delta}{M}}$$。这个式子的含义是：**最优情况下浪费比例只与 δ/M 的平方根成正比**。δ 缩小 100 倍，浪费缩小 10 倍。Daly 2006 把重启时间 R 和 δ 也算进来，一阶式是 $$\tau = \sqrt{2\delta(M + R)} - \delta$$，在 δ、R ≪ M 时与 Young 几乎一致（论文另有一个带 $$\delta/2M$$ 级数项的高阶式）。

### 3. 代入 Llama 3

Llama 3 论文的 54 天、419 次意外中断给出 $$M \approx 54 \times 24 / 419 \approx 3.09$$ 小时。用[第十章](#十train-ledger算保存间隔测异步保存与重分片加载)的 `ledger/checkpoint_interval.py` 算几个 δ：

| δ | τ_opt | 最小浪费 | 每次故障平均回退 τ/2 | 每天保存次数 | δ 是怎么来的 |
|---|---|---|---|---|---|
| 1140 s（同步、单写入者） | 84 min | 约 45% | 42 min | 17 | rank-0 汇总，5.7 TB / 5 GB/s |
| 120 s（同步、分片写） | 27 min | 14.7% | 14 min | 53 | `dcp.save` 到聚合约 50 GB/s 的 PFS |
| 57 s（同步、分片写） | 19 min | 10.1% | 9 min | 77 | `dcp.save` 到聚合 100 GB/s 的 PFS |
| 11 s（同步、分片写） | 8.2 min | 4.4% | 4 min | 175 | `dcp.save` 到聚合 500 GB/s 的 PFS |
| 6 s（同步、分片写） | 6.1 min | 3.3% | 3 min | 236 | `dcp.save` 到聚合 1 TB/s 的 PFS |
| 2 s（异步） | 3.5 min | 1.9% | 2 min | 409 | 假设值：staging 加计划通信，写入在后台 |

Table: 代入 Llama 3：几个 δ 下的 τ_opt 与浪费

同步那几行的 δ 只算了写数据，没算计划阶段的通信和 fsync，是下限；「每天保存次数」是 24 h / τ_opt。第一行的 τ_opt 已经接近 M 的一半，公式的前提 M ≫ τ 不成立，只看量级。

**说明**：

1. **同步保存亏不亏，看聚合带宽**。写入只要 6–11 s（500 GB/s 到 1 TB/s）时，同步保存也只浪费 3.3%–4.4%，改成异步还能再省 1.4–2.5 个百分点；聚合带宽低于约 100 GB/s 时，无论怎么调间隔都要浪费 10% 以上。
2. **下面几种情况才非异步不可**：存储慢，或者和别的任务共用、写入时间没有保证；计划通信要好几秒，写得再快也降不下来；想存得比 τ_opt 更密（比如为了 loss spike 回退）；规模更大、M 更短。
3. 异步保存把最优间隔压到几分钟，此时约束变成第六章第 5 节的"后台写入时间 < 间隔"：5.7 TB 在 3.5 分钟内写完需要 27 GB/s 的聚合带宽，PFS 做得到；每天 400 次、每次 5.7 TB 是 2.3 PB/天的写入量，**保留策略**必须跟上（下一节）。
4. δ 之外还有 R——检测、重启、加载——[《容错与弹性》](/fault-tolerance-and-elastic-training.html)会看到它在 Llama 3 的规模上是分钟级，与 δ 同量级甚至更大，所以把 δ 压到秒级之后，下一个要压的是 R。

![Young 公式曲线：保存开销 δ/τ 与回退损失 τ/(2M) 的和，最低点 τ_opt = 根号下 2δM](/img/in-post/distributed-checkpoint-young-formula.svg)

### 4. 校验、保留与版本兼容

**校验**。一个 checkpoint 目录"完整"的判据是提交标记的存在：DCP 的 `.metadata`（fsync 后原子 rename）、Megatron 的 `latest_checkpointed_iteration.txt`（异步保存的 finalize 回调里写）、DeepSpeed 的 `latest`（barrier 之后 rank 0 写）。标记要可信，**数据文件必须先 fsync 再写标记**，三家做得不一样：

| 写入路径 | 数据文件 fsync | 标记文件 fsync |
|---|---|---|
| DCP `FileSystemWriter`（torchtitan、Megatron 同步保存） | 默认开（`sync_files=True`） | 是，再原子 `rename` |
| NVRx `FileSystemWriterAsync`（Megatron 异步保存） | 是 | 是，再原子 `rename` |
| DeepSpeed Fast / Decoupled | 是 | 是，再 `os.replace` |
| DeepSpeed 默认的 `TorchCheckpointEngine` | **否** | 是，再 `os.replace` |

Table: 三框架写数据文件与提交标记时的 fsync

前两行的标记指 `.metadata`。最后一行的后果是：节点在写完 `latest` 后不久掉电或内核崩溃，可能留下"标记在、数据不全"的目录；进程自己崩溃没有这个问题，页缓存还在。把 `FileSystemWriter` 的 `sync_files` 关掉也一样。

内容级校验：Megatron 的 `verify_integrity=True` 在保存时 `save_integrity_manifest()` 对每个文件算哈希、加载时 `verify_integrity_manifest()` 比对（`dist_checkpointing/validation.py`）；`ckpt_load_validate_sharding_integrity` 检查每块恰好被一个 main replica 访问。最可靠的校验是**加载一次**：写完后在另一组进程里 `dcp.load` 到 `_EmptyStateDictLoadPlanner`（`default_planner.py`，从 metadata 重建空 state_dict 再填充）并比对若干张量的 checksum——练手项目的 `reshard_check.py` 顺带做这件事。

**保留**。每 3.5 分钟 5.7 TB 不能全留。常见策略是三层：

1. **最近 k 个**：torchtitan 的 `keep_latest_k`，由后台线程删。
2. **每 N 小时留一个**：供 loss spike 回退——[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)里 PaLM 的做法要回退到 spike 前约 100 步。
3. **里程碑永久保留**：每 1000 亿 token 之类。

Megatron 的持久 checkpoint 用 `--save-retain-interval` 对应第 2 层：只有步数落在这个间隔上的永久留下，其余的在新 checkpoint 存好后删掉，不设就全留。非持久的 checkpoint 由 `cleanup_old_non_persistent_checkpoint()` 单独清理。删除本身要异步——`_async_delete_checkpoint_impl()`、torchtitan 的 `purge_thread` 都是为此。

**版本兼容**。三个层次：

1. **格式版本**：DCP 的 `Metadata.version`（"1.0.0"）与 `_version.py` 里对 2.3 以前展平方式的兼容判断。这个版本号不能说明全部：2.15 给 `TensorProperties` 加了 `strides`，2.14 及更早版本读不了新文件，版本号却没变（第四章第 4 节）；Megatron `metadata.json` 的 `sharded_backend` 与 `sharded_backend_version`。
2. **内容版本**：Megatron 的 `checkpoint_version` 3.1，`fix_query_key_value_ordering()` 兼容 < 2.0 的 QKV 交错布局，< 3.1 的分布式优化器状态在加载时转换旧的 dtype key。
3. **框架版本**：`args` 存进 checkpoint，`check_checkpoint_args()` 加载时比对。

实践原则是：checkpoint 目录里必须能找到写它的框架 commit 与配置；升级框架前先用新版本加载旧 checkpoint 跑 10 步比对 loss。`DefaultLoadPlanner(allow_partial_load=True)` 与 Megatron 的 `dist_ckpt_strictness=log_unexpected` 是处理"新版本多了一个 buffer"这类小差异的开关。

## 十、train-ledger：算保存间隔，测异步保存与重分片加载

### 1. 文件与分工

```text title="train-ledger/ckpt/ 目录"
train-ledger/
  ledger/
    checkpoint_interval.py   Young 公式、每次故障的平均回退、集群 MTBF（无 torch 依赖）
  ckpt/
    async_dcp.py             torchrun：FSDP2 小模型 + AdamW，dcp.async_save；测阻塞时间 vs 总时间、保存期间的 step 时间
    reshard_check.py         用另一套 DP×TP 布局加载同一份 checkpoint；比对参数、比对同一 batch 的 loss
```

### 2. 保存间隔：`ledger/checkpoint_interval.py`

`ledger/checkpoint_interval.py` 是第九章那张表的来源，无 torch 依赖，`python3 ledger/checkpoint_interval.py` 直接跑：

```python title="ledger/checkpoint_interval.py"
# train-ledger/ledger/checkpoint_interval.py — Young 公式与每次故障的平均回退（无 torch 依赖）
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CheckpointPlan:
    delta_s: float      # 一次 checkpoint 让训练停下的时间 δ（秒）；异步保存时只算阻塞部分
    mtbf_s: float       # 集群平均故障间隔 M（秒）
    interval_s: float   # 保存间隔 τ（秒）

    @property
    def overhead(self) -> float:
        """训练时间中被 checkpoint 与回退吃掉的比例：δ/τ + τ/(2M)。"""
        return self.delta_s / self.interval_s + self.interval_s / (2 * self.mtbf_s)

    @property
    def expected_lost_work_s(self) -> float:
        """每次故障平均丢掉的已完成工作：故障均匀落在区间内，期望为 τ/2。"""
        return self.interval_s / 2


def young_interval(delta_s: float, mtbf_s: float) -> float:
    """Young (1974)：τ_opt = sqrt(2 δ M)。"""
    return math.sqrt(2.0 * delta_s * mtbf_s)


def daly_interval(delta_s: float, mtbf_s: float) -> float:
    """Daly (2006) 的一阶式，取重启时间 R = 0：τ_opt = sqrt(2 δ M) - δ（δ ≪ M 时与 Young 几乎一致）。"""
    return math.sqrt(2.0 * delta_s * mtbf_s) - delta_s


def cluster_mtbf_s(per_gpu_mtbf_hours: float, n_gpu: int) -> float:
    """单卡 MTBF 除以卡数（独立故障假设）。"""
    return per_gpu_mtbf_hours * 3600.0 / n_gpu


def llama3_mtbf_s() -> float:
    """Llama 3 论文：16K H100、54 天预训练、419 次意外中断。"""
    return 54 * 24 * 3600.0 / 419


def table(mtbf_s: float, deltas_s: list[float]) -> str:
    rows = ["δ(s)     τ_opt      开销    每次故障平均回退   每天 checkpoint 次数"]
    for d in deltas_s:
        tau = young_interval(d, mtbf_s)
        plan = CheckpointPlan(d, mtbf_s, tau)
        rows.append(
            f"{d:7.0f}  {tau/60:7.1f} min  {plan.overhead*100:5.1f}%  "
            f"{plan.expected_lost_work_s/60:8.1f} min          {86400/tau:6.0f}"
        )
    return "\n".join(rows)


if __name__ == "__main__":
    m = llama3_mtbf_s()
    print(f"Llama 3 集群 MTBF ≈ {m/3600:.2f} h")
    print(table(m, [1140, 120, 57, 11, 6, 2]))
    print()
    fixed = CheckpointPlan(1140, m, 3600)
    print(f"δ = 19 min、每小时一次：开销 {fixed.overhead*100:.1f}%")
    print(f"单卡 MTBF 5 万小时：16384 卡 {cluster_mtbf_s(50_000, 16384)/3600:.1f} h，1024 卡 {cluster_mtbf_s(50_000, 1024)/3600:.1f} h")
```

输出：

```text title="checkpoint_interval.py 的输出"
Llama 3 集群 MTBF ≈ 3.09 h
δ(s)     τ_opt      开销    每次故障平均回退   每天 checkpoint 次数
   1140     84.0 min   45.3%      42.0 min              17
    120     27.2 min   14.7%      13.6 min              53
     57     18.8 min   10.1%       9.4 min              77
     11      8.2 min    4.4%       4.1 min             175
      6      6.1 min    3.3%       3.0 min             236
      2      3.5 min    1.9%       1.8 min             409

δ = 19 min、每小时一次：开销 47.8%
单卡 MTBF 5 万小时：16384 卡 3.1 h，1024 卡 48.8 h
```

输出与第九章第 3 节的表逐行对应，表里只是取整。最后一行说明规模的影响：1024 卡的 M 是 48.8 小时，70B 模型的状态约 0.98 TB，写到 100 GB/s 的存储约 10 s，同步保存的最小浪费 $$\sqrt{2 \times 10 / 175781} \approx 1.1\%$$，用不着异步。

[《容错与弹性》](/fault-tolerance-and-elastic-training.html)的 `ledger/availability.py` 会 import 这里的 `CheckpointPlan`，把检测、重启、加载时间 R 加进去得到完整的有效训练时间。

### 3. 异步保存：`ckpt/async_dcp.py`

`ckpt/async_dcp.py` 在单节点 8 卡上测第六章的两个数：`async_save` 返回前的阻塞时间（≈ staging）与 `future.result()` 的总时间，以及保存期间与平时的 step 时间差。模型故意用小的，让现象而不是 I/O 绝对量成为主角。`Model` 是 embedding → 24 个残差 MLP 块（`x + w2(relu(w1(x)))`，$$h = 2048$$、中间宽度 $$4h$$、无 bias）→ 输出头，词表 32000，共约 9.4 亿参数；`Block` / `Model` 两个类只是这个玩具模型的定义，这里不贴：

```python title="ckpt/async_dcp.py"
# train-ledger/ckpt/async_dcp.py — torchrun --nproc_per_node 8 ckpt/async_dcp.py --mode {sync,async,async_pinned}
import argparse, os, time
import torch, torch.nn as nn, torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.staging import DefaultStager, StagingOptions
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.checkpoint.state_dict_saver import AsyncCheckpointerType
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

class AppState(Stateful):                       # 第四章第 5 节的模式
    def __init__(self, model, opt, extra):
        self.model, self.opt, self.extra = model, opt, extra
    def state_dict(self):
        m, o = get_state_dict(self.model, self.opt)
        return {"model": m, "optim": o, **self.extra}
    def load_state_dict(self, sd):
        set_state_dict(self.model, self.opt, model_state_dict=sd["model"], optim_state_dict=sd["optim"])
        self.extra.update({k: v for k, v in sd.items() if k not in ("model", "optim")})

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="async", choices=["sync", "async", "async_pinned"])
    p.add_argument("--out", default="/tmp/ledger_ckpt/step-100")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--save-at", type=int, default=20)
    args = p.parse_args()

    dist.init_process_group("cpu:gloo,cuda:nccl")          # async_save 要求有 CPU 后端
    rank, local = dist.get_rank(), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    mesh = init_device_mesh("cuda", (dist.get_world_size(),), mesh_dim_names=("dp",))

    torch.manual_seed(0)
    model = Model().cuda()
    for b in model.blocks:
        fully_shard(b, mesh=mesh)
    fully_shard(model, mesh=mesh)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    state = {"app": AppState(model, opt, {"step": 0})}

    stager = None
    if args.mode == "async_pinned":
        stager = DefaultStager(StagingOptions(True, True, True, True))    # torchtitan async_with_pinned_mem 的配置

    x = torch.randint(0, 32000, (4, 1024), device="cuda")
    fut, t_block, step_times = None, None, []
    for step in range(1, args.steps + 1):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        loss = model(x).float().logsumexp(-1).mean()
        loss.backward()
        if stager is not None and fut is not None:
            fut.staging_completion.result()                # 等 staging 结束再改参数（torchtitan 放在 optim_step 开头）
        opt.step(); opt.zero_grad()
        torch.cuda.synchronize()                          # 计时，也保证 opt.step 写完了才开始 staging
        step_times.append(time.perf_counter() - t0)

        if step == args.save_at:
            state["app"].extra["step"] = step
            t1 = time.perf_counter()
            if args.mode == "sync":
                dcp.save(state, checkpoint_id=args.out)
            elif args.mode == "async":
                fut = dcp.async_save(state, checkpoint_id=args.out)
            else:
                fut = dcp.async_save(state, checkpoint_id=args.out,
                                     async_checkpointer_type=AsyncCheckpointerType.PROCESS, async_stager=stager)
            t_block = time.perf_counter() - t1
    t_total = None
    if fut is not None:
        t2 = time.perf_counter()
        (fut.upload_completion if hasattr(fut, "upload_completion") else fut).result()
        t_total = t_block + (time.perf_counter() - t2)     # 上界：后台可能早已完成
    if stager is not None:
        stager.close()

    if rank == 0:
        before = sum(step_times[:args.save_at - 1]) / (args.save_at - 1)
        during = sum(step_times[args.save_at:args.save_at + 5]) / 5
        after = sum(step_times[-5:]) / 5
        print(f"mode={args.mode} blocking={t_block:.3f}s total<={t_total if t_total else t_block:.3f}s "
              f"step_before={before*1e3:.1f}ms step_during_save={during*1e3:.1f}ms step_after={after*1e3:.1f}ms "
              f"pinned_host={torch.cuda.host_memory_stats().get('allocated_bytes.current', 0) / 2**30:.2f}GiB")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
```

三个模式要比的是同一组量落在哪一侧（绝对数字随机器与存储而异，这里只说方向）：

1. **`sync`**：`blocking` 等于全部写入时间，`step_during_save` 没有意义。
2. **`async`**：`blocking` 是同步 staging 的时间（这个模型每卡约 1.4 GB 的 fp32 参数 + 两个矩，不 pin 的拷贝要几百毫秒），`step_during_save` 高于 `step_before`——线程式写入在 GIL 上与训练争。
3. **`async_pinned`**：`blocking` 降到几十毫秒（拷贝在后台 stream 上、只在 `opt.step` 前等），`step_during_save` 的上浮更小（写入在另一个进程），代价是 `pinned_host`（`torch.cuda.host_memory_stats()` 报告的 pinned 分配量）多出一份常驻副本。

把 `--steps` 与 `--save-at` 拉大、每隔几步存一次，可以直接测出"后台写入时间"这个异步保存的间隔下限。

### 4. 重分片加载：`ckpt/reshard_check.py`

`ckpt/reshard_check.py` 验证第五章：用不同的 DP×TP 布局加载 `async_dcp.py` 存的 checkpoint，比对参数与 loss。用 `--nproc_per_node 8` 跑，`--tp` 取 1、2、4；也可以用 `--nproc_per_node 6` 跑 `--tp 1`，重现"15 个节点而不是 16 个"的那种不整除分片：

```python title="ckpt/reshard_check.py"
# train-ledger/ckpt/reshard_check.py — torchrun --nproc_per_node N ckpt/reshard_check.py --tp T --ckpt /tmp/ledger_ckpt/step-100
import argparse, os
import torch, torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_model_state_dict, StateDictOptions
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module
from async_dcp import AppState, Model      # 同目录

def build(tp):
    world = dist.get_world_size()
    mesh = init_device_mesh("cuda", (world // tp, tp), mesh_dim_names=("dp", "tp"))
    torch.manual_seed(1)                       # 故意用不同的种子：一切参数都应来自 checkpoint
    model = Model().cuda()
    if tp > 1:
        for b in model.blocks:
            parallelize_module(b, mesh["tp"], {"w1": ColwiseParallel(), "w2": RowwiseParallel()})
    for b in model.blocks:
        fully_shard(b, mesh=mesh["dp"])
    fully_shard(model, mesh=mesh["dp"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    return model, opt

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--ckpt", required=True)
    args = p.parse_args()
    dist.init_process_group("cpu:gloo,cuda:nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

    model, opt = build(args.tp)
    state = {"app": AppState(model, opt, {"step": 0})}
    dcp.load(state, checkpoint_id=args.ckpt)           # 重分片在这里发生：每个本地 DTensor 分片 ∩ 磁盘块

    # 1) 参数一致性：all-gather 成完整张量后与 rank 0 上"参考布局"的 checksum 比较
    full = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if dist.get_rank() == 0:
        digest = {k: (v.double().sum().item(), v.double().abs().sum().item()) for k, v in full.items()}
        ref_path = args.ckpt + ".digest.pt"
        if os.path.exists(ref_path):
            ref = torch.load(ref_path)
            bad = [k for k in digest if not all(abs(a - b) <= 1e-6 * max(1.0, abs(b)) for a, b in zip(digest[k], ref[k]))]
            print(f"tp={args.tp} step={state['app'].extra['step']} params_checked={len(digest)} mismatched={bad}")
        else:
            torch.save(digest, ref_path)              # 第一次运行（任意布局）写下参考
            print(f"tp={args.tp} wrote reference digest for {len(digest)} tensors")

    # 2) 同一个固定 batch 上前向：不同 --tp 之间的 loss 应在数值噪声内相同（checkpoint 是更新参数之后存的，别拿训练日志里的 loss 比）
    torch.manual_seed(0)
    x = torch.randint(0, 32000, (4, 1024), device="cuda")
    with torch.no_grad():
        loss = model(x).float().logsumexp(-1).mean()
    if dist.get_rank() == 0:
        print(f"tp={args.tp} loss_on_fixed_batch={loss.item():.6f}")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
```

`--tp 1`、`--tp 2`、`--tp 4` 三次运行打印的 `loss_on_fixed_batch` 应在 fp32 噪声内相同（TP 改变 GEMM 的归约顺序，最后几位会不同），`mismatched` 应为空；`--nproc_per_node 6 --tp 1` 走的是本文[「交集是怎么算的」](#2-交集是怎么算的)那种"一个本地块跨两个磁盘块"的路径。想看 `ReadItem` 长什么样，给 `dcp.load` 传一个继承 `DefaultLoadPlanner`、在 `create_local_plan()` 里打印 `plan.items` 的 planner 即可。做完这两步，读者手上有：一个能量化"异步保存到底省了多少、代价在哪"的脚本，和一个能证明"换布局加载后模型没变"的脚本——[《容错与弹性》](/fault-tolerance-and-elastic-training.html)的 chaos 演练（kill 一个 rank 后用少一个节点的配置重启）直接复用它们。

## 十一、本文小结

### 1. 要点回顾

- **内容**：参数 + 优化器（m, v, fp32 主参数 = 参数的 6 倍）+ 调度器 + 数据位置 + RNG + 步数（+ 配置）；缺一样就不是精确恢复。优化器状态必须按参数 FQN 重编址（`get_optimizer_state_dict` / `get_flat_optim_state_dict` / `make_sharded_optimizer_tensor`）。
- **字节**：训练态 16 B/参数，落盘 14（Megatron）或 12（FSDP2）；405B → 5.7 TB；与并行配置无关。
- **单文件**：rank-0 汇总撞三堵墙：主机内存放不下、单网卡 114 s、单写入者 19–95 min → 按 19 min 算也要浪费约 45%。
- **分片写**：每卡 350 MB（405B/16K）；由 PFS 聚合带宽决定，秒级；DP 副本去重；计划阶段的集合通信要缓存。
- **DCP**：save = `local_step` → `reduce_scatter` → `write_data` → `all_reduce`；Planner 决定谁写什么、Storage 写文件、Metadata 记全局形状与块坐标。`.metadata` 最后原子写入 = 提交标记；磁盘上没有 rank / TP / PP，只有全局坐标。
- **重分片**：load 时每个本地块 ∩ 磁盘块 → `ReadItem`；`resharding.py` 逐维算交集，`planner_helpers` 扫描线；零通信。条件：同 FQN、同全局形状、块带全局坐标；PP 变需展平 key；Megatron 分布式优化器默认只能变 DP（bucket 划分要相同），换 TP / PP 需 `fully_reshardable`；DeepSpeed 需 universal。
- **异步**：δ 从写入时间变 staging 时间；`DefaultStager` 四个开关（默认全 False）；线程受 GIL、进程要 `/dev/shm`。staging 内存 = 每卡唯一字节 ×（1–2）：8B/8 卡是每卡 12 GB，千卡反而轻；等 staging 放在 `optimizer.step` 前。
- **Megatron**：`ShardedTensor` 手写全局坐标；`torch_dist` = DCP 文件 + `metadata.json`，公共状态是其中的 `common_state`；FullyParallelSave 分摊写；异步只有 NVRx 的常驻 worker，主线程等它拷完显存，`.metadata` 由训练进程在 finalize 里写。
- **DeepSpeed**：CheckpointEngine（Torch / Fast / Decoupled / DataStates），默认的 Torch 引擎不 fsync 数据文件，Decoupled 到下一个累积边界就等写完；ZeRO 文件绑 DP 度；`ds_to_universal` 离线合并成全局再切。
- **torchtitan**：`CheckpointManager` 包 `dcp.async_save`；`async_with_pinned_mem` = PROCESS executor + 全 True 的 `StagingOptions`；gloo 组；`keep_latest_k`；换 DP 度要排除 `dataloader`；最后一步默认只存模型。
- **Young**：τ_opt = sqrt(2δM)，最小浪费 sqrt(2δ/M)；M ≈ 3.1 h 时 δ = 19 min → 约 45%，57 s → 10%，6–11 s → 3.3%–4.4%，2 s → 1.9%。存储够快时同步保存也够用；存储慢或被共用、要存得更密、规模更大时才非异步不可。
- **多级**：本地 NVMe + 邻居副本（NVRx 复制组，rank 总数能被 J × F 整除）秒级、PFS 持久；校验靠提交标记 + fsync + 加载验证；保留三层；版本三层，PyTorch 2.14 及更早读不了 2.15 之后的 checkpoint。

### 2. 本篇涉及的源码位置

| 路径 | 关键符号 / 内容 |
|---|---|
| **PyTorch v2.16.0** | |
| `torch/distributed/` `checkpoint/` `state_dict_saver.py` | save / async_save / _save_state_dict<br/>AsyncCheckpointerType<br/>AsyncSaveResponse<br/>_stateful_to_state_dict<br/>local_step / global_step / write_data / finish_checkpoint |
| `torch/distributed/` `checkpoint/` `state_dict_loader.py` | load；local_step / global_step / read_data |
| `torch/distributed/` `checkpoint/planner.py` | SavePlanner / LoadPlanner<br/>SavePlan / LoadPlan<br/>WriteItem / ReadItem<br/>WriteItemType / TensorWriteData |
| `torch/distributed/` `checkpoint/` `default_planner.py` | DefaultSavePlanner（flatten、dedup、enable_plan_caching）/ DefaultLoadPlanner（allow_partial_load）<br/>_EmptyStateDictLoadPlanner<br/>create_default_local_save_plan / create_default_local_load_plan<br/>_validate_global_plan |
| `torch/distributed/` `checkpoint/` `_dedup_save_plans.py` | dedup_save_plans |
| `torch/distributed/` `checkpoint/` `planner_helpers.py` | create_read_items_for_chunk_list（扫描线）<br/>_create_write_items_for_dtensor<br/>_create_chunk_from_dtensor |
| `torch/distributed/` `checkpoint/` `resharding.py` | _check_shard_metadata_pair_overlap；_shards_get_overlap_region_wrt_saved_tensor |
| `torch/distributed/` `checkpoint/storage.py` | StorageWriter / StorageReader；WriteResult |
| `torch/distributed/` `checkpoint/` `filesystem.py` | FileSystemWriter（继承 _FileSystemWriter + BlockingAsyncStager）/ FileSystemReader<br/>thread_count / single_file_per_rank / sync_files / per_thread_copy_ahead / cache_staged_state_dict<br/>_split_by_size_and_type<br/>_write_files_from_queue<br/>finish 的 .metadata 原子写<br/>DEFAULT_SUFFIX<br/>CURRENT_DCP_VERSION<br/>SerializationFormat |
| `torch/distributed/` `checkpoint/metadata.py` | Metadata / TensorStorageMetadata / ChunkStorageMetadata / BytesStorageMetadata / TensorProperties / MetadataIndex / StorageMeta |
| `torch/distributed/` `checkpoint/staging.py` | AsyncStager<br/>StagingOptions<br/>DefaultStager<br/>BlockingAsyncStager<br/>_ReplicationStager |
| `torch/distributed/` `checkpoint/` `_state_dict_stager.py` | StateDictStager（按 storage 缓存的 pinned / shared CPU 副本） |
| `torch/distributed/` `checkpoint/` `_async_executor.py` | _AsyncCheckpointExecutor |
| `torch/distributed/` `checkpoint/` `_async_thread_executor.py` | _ThreadBasedAsyncCheckpointExecutor；save_wrapper |
| `torch/distributed/` `checkpoint/` `_async_process_executor.py` | _ProcessBasedAsyncCheckpointExecutor<br/>_AsyncCheckpointProcess<br/>_ProcessGroupInitInfo |
| `torch/distributed/` `checkpoint/` `state_dict.py` | StateDictOptions<br/>get_model_state_dict / get_optimizer_state_dict / get_state_dict<br/>set_model_state_dict / set_optimizer_state_dict / set_state_dict<br/>_init_optim_state |
| `torch/distributed/` `checkpoint/stateful.py` | Stateful |
| `torch/distributed/` `checkpoint/` `hf_storage.py` | HuggingFaceStorageWriter / HuggingFaceStorageReader |
| `torch/distributed/` `checkpoint/` `format_utils.py` | dcp_to_torch_save / torch_save_to_dcp；BroadcastingTorchSaveReader |
| `torch/distributed/` `checkpoint/` `_pg_transport.py` | PGTransport（进程组直传 state_dict，内部 API） |
| **Megatron Core 0.21.0** | |
| `megatron/core/` `dist_checkpointing/` `mapping.py` | ShardedTensor（from_rank_offsets、replica_id）/ ShardedObject / ShardedTensorFactory / LocalNonpersistentObject；is_main_replica |
| `megatron/core/` `dist_checkpointing/` `serialization.py` | save / load / load_common_state_dict / load_tensors_metadata / load_sharded_metadata |
| `megatron/core/` `dist_checkpointing/` `core.py` | CheckpointingConfig；metadata.json |
| `megatron/core/` `dist_checkpointing/` `strategies/` `common.py` | 只剩读旧 common.pt 的兼容代码 |
| `megatron/core/` `dist_checkpointing/` `strategies/` `torch.py` | TorchDistSaveShardedStrategy / TorchDistLoadShardedStrategy<br/>MCoreSavePlanner / MCoreLoadPlanner<br/>mcore_to_pyt_state_dict<br/>_check_plan_unchanged |
| `megatron/core/` `dist_checkpointing/` `strategies/` `fully_parallel.py` | FullyParallelSaveStrategyWrapper / FullyParallelLoadStrategyWrapper； distribute_main_replicas_with_precomputed_distribution |
| `megatron/core/` `dist_checkpointing/` `strategies/` `nvrx.py` | NVRX_MIN_VERSION；has_nvrx_async_support；make_nvrx_async_request |
| `megatron/core/` `dist_checkpointing/` `optimizer.py` | get_param_id_to_sharded_param_map<br/>make_sharded_optimizer_tensor<br/>optim_state_to_sharding_state |
| `megatron/core/` `dist_checkpointing/` `validation.py` | StrictHandling<br/>validate_sharding_integrity<br/>save_integrity_manifest / verify_integrity_manifest |
| `megatron/core/` `optimizer/` `distrib_optimizer.py` | DistributedOptimizer.sharded_state_dict；sharded_param_state_dp_reshardable / _fully_reshardable / _fs_model_space / _dp_zero |
| `megatron/training/` `checkpointing.py` | save_checkpoint / load_checkpoint / generate_state_dict / get_rng_state / _load_base_checkpoint / _get_checkpoint_format / get_checkpoint_tracker_filename / read_metadata / check_checkpoint_args / fix_query_key_value_ordering / maybe_save_dataloader_state / cleanup_old_non_persistent_checkpoint |
| `megatron/training/` `async_utils.py` | schedule_async_save / maybe_finalize_async_save / init_persistent_async_worker |
| `megatron/training/` `config/` `training_config.py` | CheckpointConfig（ckpt_format / async_save / async_strategy / fully_parallel_save / …） |
| `megatron/training/` `argument_utils.py` | ArgumentGroupFactory：字段 → CLI |
| `megatron/training/` `training.py` | LocalCheckpointManager / CliqueReplicationStrategy 的接入；每步 maybe_finalize_async_save |
| **NVRx 0.7.1**（`src/nvidia_resiliency_ext/`） | |
| `checkpointing/async_ckpt/` `core.py` | AsyncRequest<br/>PersistentAsyncCaller（schedule_async_call / async_loop）<br/>AsyncCallsQueue<br/>_set_process_qos |
| `checkpointing/async_ckpt/` `filesystem_async.py` | FileSystemWriterAsync（preload_tensors / write_preloaded_data） |
| `checkpointing/async_ckpt/` `state_dict_saver.py` | save_state_dict_async_plan / save_state_dict_async_finalize；CheckpointMetadataCache |
| `checkpointing/utils.py` | _disable_gc |
| **DeepSpeed 0.20.4** | |
| `deepspeed/runtime/` `checkpoint_engine/` `checkpoint_engine.py` | CheckpointEngine；CheckpointCommitInfo |
| `deepspeed/runtime/` `checkpoint_engine/` `utils.py` | create_checkpoint_engine |
| `deepspeed/runtime/` `checkpoint_engine/` `*_checkpoint_engine.py` | torch / fast / decoupled / datastates 四种实现 |
| `deepspeed/runtime/` `model_checkpointing/` `constants.py` | CHECKPOINT_FORMAT（writer 的 JSON 字段）<br/>CheckpointWriterType<br/>CheckpointDataParallel |
| `deepspeed/runtime/` `engine.py` | save_checkpoint / load_checkpoint / _write_latest_tag / _commit_decoupled_checkpoint / _get_ckpt_name / _get_zero_ckpt_name / load_universal_checkpoint |
| `deepspeed/checkpoint/` `ds_to_universal.py` | extract_zero_shards / merge_tp_slices / merge_zero3_slices / dump_param_fragment |
| `deepspeed/checkpoint/` `universal_checkpoint.py` | load_hp_checkpoint_state；enable_universal_checkpoint |
| `deepspeed/checkpoint/` `deepspeed_checkpoint.py` / `zero_checkpoint.py` / `reshape_meg_2d.py` | DeepSpeedCheckpoint / ZeROCheckpoint / 重排规则 |
| **torchtitan v0.5.0** | |
| `torchtitan/components/` `checkpointer/base.py` | BaseCheckpointManager（Config：interval / keep_latest_k / exclude_from_loading …）<br/>load / _find_load_step / _purge_stale_checkpoints / _create_checkpoint_id<br/>ModelWrapper<br/>purge_thread |
| `torchtitan/components/` `checkpointer/dcp.py` | CheckpointManager（Config.async_mode）<br/>AsyncMode<br/>dcp_save / _load_checkpoint / _save / _save_last_step / _maybe_wait_for_staging / _wait_for_saving |
| `torchtitan/components/` `checkpointer/` `torch_checkpointing.py` | TorchCheckpointingManager（另一实现） |
| `torchtitan/components/` `optim/` `optimizer.py` | OptimizersContainer.state_dict / load_state_dict |
| `torchtitan/components/` `optim/utils.py` | init_optim_state / get_flat_optim_state_dict / load_flat_optim_state_dict |
| `torchtitan/components/` `data/loader.py` | GrainDataLoader（state_dict 带 dp_world_size） |
| `torchtitan/training_engine.py` | TrainingEngine 实现 Stateful（step / ntokens_seen）<br/>optim_step 开头的 maybe_wait_for_staging<br/>load_checkpoint / save_checkpoint |
| `torchtitan/tools/` `garbage_collector.py` | GarbageCollector.collect |

Table: 本篇涉及的源码位置

train-ledger 的 `ledger/checkpoint_interval.py` 与 `ckpt/async_dcp.py`、`ckpt/reshard_check.py`：保存间隔的账与 8 卡上的两个验证脚本，见[第十章](#十train-ledger算保存间隔测异步保存与重分片加载)。

checkpoint 解决的是"状态怎么安全落盘、怎么灵活装回"。但 Young 公式里的 M 是给定的，δ 之外的 R——从故障发生到训练恢复的检测、重启、加载时间——本篇一直放在括号里。[《容错与弹性》](/fault-tolerance-and-elastic-training.html)把它们拿出来：16K 张卡平均约三小时坏一张，每次从发现到恢复要多久，哪一段最该缩短。

> **16K 张卡平均约 3 小时坏一张（1024 卡约两天一次）。每次故障从发现到恢复训练要多久？其中检测、重启、加载 checkpoint、回退重算各占多少？把有效训练时间从 85% 提到 95%，最该缩短的是哪一段？**

## 十二、自测

1. 405B 模型 checkpoint 落盘多少字节？rank-0 单文件写与 16K 卡分片写各要多久（量级）？

   <details markdown="1"><summary>答案</summary>

   约 5.7 TB（14 B / 参数）；单文件：单网卡 114 s 起、单写入者 19–95 分钟、且主机内存放不下；分片：每卡 350 MB，聚合 500 GB/s–1 TB/s 时 6–11 s，100 GB/s 时约 57 s。

   </details>

2. Young 公式 $$\tau_{opt} = \sqrt{2\delta M}$$ 里 $$\delta$$、$$M$$ 是什么？$$M = 3.1$$ h 时 $$\delta = 57$$ s、$$11$$ s、$$2$$ s 的最小浪费各多少？什么时候非异步不可？

   <details markdown="1"><summary>答案</summary>

   $$\delta$$ 一次 checkpoint 的开销时间、$$M$$ 集群 MTBF；最小浪费 $$\sqrt{2\delta/M}$$：57 s → 10.1%，11 s → 4.4%，2 s → 1.9%。同步分片写能做到 11 s 时异步只多省 2.5 个百分点；存储聚合带宽低于约 100 GB/s、与别的任务共用、计划通信慢、或者要存得比 $$\tau_{opt}$$ 更密时才非异步不可。

   </details>

3. DCP 的 `save` 四步是什么？`.metadata` 为什么最后写、里面有什么？

   <details markdown="1"><summary>答案</summary>

   `local_step`（每 rank 列出自己要写的块）→ `reduce_scatter`（planner 全局去重、决定谁写什么）→ `write_data` → `all_reduce`（收集结果）；`.metadata` 记全局形状与每块的全局坐标，最后原子写入作为提交标记——没有它就是未完成的 checkpoint。

   </details>

4. TP 8 / PP 16 / DP 128 训的模型，用 TP 4 / PP 8 / DP 32 加载，DCP 要做什么通信？什么情况下做不到？

   <details markdown="1"><summary>答案</summary>

   零通信——每个 rank 读自己新分片与磁盘块的交集；做不到的情况：FQN 变了（PP 变时层编号偏移要展平 key）、全局形状变了、优化器状态没按参数的全局坐标存（Megatron 默认的 `dp_reshardable` 只能变 DP，要换 TP / PP 得在保存时用 `fully_reshardable`；DeepSpeed ZeRO 的文件绑 DP 度，要先 `ds_to_universal`）。

   </details>

5. 异步 checkpoint 的 staging 内存每卡多少？为什么“千卡反而轻”？

   <details markdown="1"><summary>答案</summary>

   每卡唯一字节 ×（1–2 倍）：8B / 8 卡每卡约 12 GB（每卡持有 1/8 的 96 GB 唯一状态）；千卡时同样的状态分到更多卡，每卡唯一字节更少——staging 压力随规模下降，而单文件写随规模上升。

   </details>

[^q0]: 训练态 16 B / 参数、落盘 14（Megatron）或 12（FSDP2）B / 参数，405B 约 5.7 TB。rank-0 汇总写单文件撞三堵墙——主机内存放不下、单网卡 114 s、单写入者 **19–95 分钟**；分片写每卡约 350 MB（16K 卡），由并行文件系统的聚合带宽决定：500 GB/s–1 TB/s 时 **6–11 秒**，100 GB/s 时约一分钟。同步写期间训练停着，按 Young 公式 $$\tau_{opt} = \sqrt{2\delta M}$$、$$M \approx 3.1$$ h，单文件（19 分钟）要浪费约 45%，分片写到 100 GB/s 的存储约 10%，写到 500 GB/s 以上不到 5%。详见[第二章](#二checkpoint-里有什么为什么缺一样都不行)、[第三章](#三为什么不能写成一个文件405b-的算术)。
[^q1]: $$\delta$$ 从写入时间变成 staging 时间（把状态拷到主机内存的时间），按 $$\delta = 2$$ s 算浪费 1.9%；同步分片写若只要 6–11 s，本来也只浪费 3.3%–4.4%，所以存储慢、被共用或要存得更密时异步才是必需。代价是 staging 内存：每卡唯一字节 ×（1–2），8B 模型 8 卡每卡 12 GB、千卡反而轻；线程 staging 受 GIL 影响、进程 staging 要 `/dev/shm`；等 staging 完成的点要放在 `optimizer.step` 之前，否则写出去的是被改过的状态。详见[第六章](#六异步保存)。
[^q2]: **能**，前提是 checkpoint 格式与并行配置无关。DCP 的 `.metadata` 记每个张量的全局形状与每个块的全局坐标——磁盘上没有 rank / TP / PP；加载时每个本地块与磁盘块逐维算交集生成 `ReadItem`，零通信完成重分片。条件：同 FQN、同全局形状、块带全局坐标；PP 变了要展平 key；Megatron 分布式优化器的默认格式能变 DP 度，换 TP / PP 才需 `fully_reshardable`，DeepSpeed 需先 `ds_to_universal` 合并成全局再切。详见[第四章](#四dcp-的对象模型)、[第五章](#五重分片加载)、[第七章](#七megatron-的-dist_checkpointing)、[第八章](#八deepspeed-与-torchtitan)。
