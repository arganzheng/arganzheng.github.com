---
layout: post
series: large-scale-training
title: "大规模训练工程（10）：训练稳定性与数据管线——loss spike、梯度范数、数据混合与流式加载"
subtitle: Training Stability and the Data Pipeline
tags: [Megatron, DeepSpeed, torchtitan, Distributed Training, Data Pipeline, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：torchtitan 从 v0.3.0 更新到 v0.5.0，Megatron Core 从 0.18.0 更新到 0.21.0，PyTorch 从 2.13.0 到 2.16.0，DeepSpeed 从 0.19.2 到 0.20.4。结论有变的几处：torchtitan 的加载器换成基于 Grain 的 `GrainDataLoader`，预取的数据不再需要对齐快照间隔，来源混合是确定性的；它有了输出层 z-loss 与 QK-norm 的配置。Megatron 的多个 epoch 是放在一起打乱的；从对象存储读 `.bin` 有很大的读放大。DeepSpeed 顶层的 `curriculum_learning` 配置已删除，课程学习只能写在 `data_efficiency` 下面。

前两篇处理的敌人是硬件：卡会坏、网会断、算出来的结果会悄悄错。这一篇的敌人不报错、不掉卡、不超时——任务好好地跑着，第 137,000 步 loss 从 2.1 跳到 4.8，梯度范数从 0.3 蹿到 40，然后要么在几百步后慢慢爬回来，要么再也回不来。PaLM 论文（Chowdhery et al. 2022）报告 540B 模型的训练中出现了大约 20 次这样的 spike；OLMo 2 的技术报告用了整整一节讲他们怎么把它压下去。这是长时训练里发生频率仅次于硬件故障、而排查难度远高于硬件故障的一类事件。

难在归因。硬件故障有 XID、有 NCCL 报错、有 rerun 比对；loss spike 只有一条曲线。学习率太高、bf16 精度不够、注意力 logit 长大、某个 batch 里混进了一段乱码、Adam 的二阶矩落后于参数的变化——每一种成因画出来的 loss 曲线都差不多。要把它们分开，靠的不是事后的推理，而是**事前就记下来的一组数值信号**：梯度范数、参数范数、学习率、loss scale、梯度里零的个数、注意力 logit 的最大值。这些信号在 spike 发生前的几十步里各有各的形状，事后对照才知道该改配置、还是该跳过那批数据。

而"跳过那批数据"这一句，把本篇的另一半——数据管线——牵了进来。PaLM 的处理是回退到 spike 前约 100 步的 checkpoint、跳过随后的 200–500 个 batch；这个动作成立的前提是：checkpoint 能精确恢复（[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)）、数据加载器能从**精确的样本位置**继续、并且在任意 rank 上重放出**一样的样本序列**。一个训练任务的数据管线通常被当成"喂数据的"，但它同时是稳定性处理的基础设施：它要能被回放、能被跳过、能被记录进 checkpoint，而且不能成为 MFU 账上那 0.5 个点的"数据等待"。所以这两个题目放在同一篇。

本篇要回答总纲提出的核心问题：

> **第 137,000 步 loss 从 2.1 跳到 4.8。是数据、学习率、还是数值精度？[^q0] 要回答这个问题，需要哪些信号在事前就被记录下来，需要哪些状态能被精确回放？[^q1]**

依照系列惯例：本篇不讨论学习率、batch size、数据配比的算法依据，只讨论它们的**工程**处理——什么信号该记、什么阈值该报、回退多远、跳过多少、数据怎么存怎么读怎么恢复。源码以 Megatron Core 0.21.0、DeepSpeed 0.20.4、torchtitan v0.5.0、PyTorch 2.16.0 为准。

## 一、总览

本篇有两个主题，而它们不是并列的两半：数据管线决定了"这一步喂进去的是哪一批 token"，稳定性这一侧的信号决定了"这一批 token 出了什么事"。所以先把两条线各自的环节摆出来，看清它们在哪里交汇，再按交汇点之后的两种处置分章。

### 1. 本篇的主线：从采样顺序到一次处置

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：数据线给出这一步喂了哪批 token，稳定性线给出它出了什么事，在异常判定处汇合，再分成两侧处置
flowchart TB
    subgraph DATA["数据线：这一步喂进去的是哪一批 token（第六、七章）"]
        direction TB
        C6["<b>存储、索引与混合（第六章）</b><br/>• .bin / .idx：任意文档的任意片段 O(1) 随机访问<br/>• document / sample / shuffle 三个索引由 seed 定<br/>• BlendedDataset 按权重贪心选来源，不是随机采样<br/>• 混合比例在启动参数里，不进 checkpoint"]
        C7["<b>位置 → 这一批 token（第七章）</b><br/>• consumed_train_samples 就是位置，一个整数<br/>• 按 dp_rank 切片，得到本 rank 这一步的 micro-batch<br/>• 预取、恢复与改 DP 度都是对这个整数的操作"]
        C6 -->|"全局样本序列定了，再按位置取"| C7
    end
    subgraph STAB["稳定性线：这一批 token 出了什么事（第二、五章）"]
        direction TB
        C5["<b>每步记下的信号（第五章）</b><br/>• loss 的 avg 与 max、clip 之前的 grad norm<br/>• param norm、max attention logit、num_zeros_in_grad"]
        C2["<b>loss spike：现象与成因（第二章）</b><br/>• 五种成因各自的信号指纹<br/>• 发散与可恢复的 spike 怎么分<br/>• 归因的决策树"]
        C5 -->|"有了事前记下的数值才能判"| C2
    end
    subgraph FIX["汇合之后的两种处置（第三、四章）"]
        direction TB
        C3["<b>预防：数值与配置侧（第三章）</b><br/>• 降 LR、加长 warmup、查调度拐点<br/>• 开 QK-LayerNorm 或 qk_clip<br/>• 核对精度纪律那张检查表"]
        C4["<b>处理：回退与跳过（第四章）</b><br/>• 回退到 spike 前约 100 步的 checkpoint<br/>• 跳过 200–500 个 batch<br/>• 反查到的样本特征加进过滤规则"]
        C3 ~~~ C4
    end
    C7 -->|"喂进这一步，前向反向与优化器更新"| C5
    C7 -. "反查这一步各 rank 拿了哪些样本" .-> C2
    C2 -->|"学习率、logit 增长或 bf16 的指纹"| C3
    C2 -->|"坏数据或优化器状态的指纹"| C4
    C3 -. "改配置后重训一段" .-> C5
    C4 -. "把位置往前拨" .-> C7
    C4 -->|"信号、回放与处置三件事写成脚本，在 8 卡上演练一遍"| LED["<b>train-ledger：信号、回放与一次 spike 处置（第八章）</b><br/>• signals/logger.py 每步写 JSONL，plot.py 标出候选 spike<br/>• data/replay_check.py 校验中断恢复后样本序列不变<br/>• 注入坏 batch，按第四章回退加跳过"]
    classDef dline fill:#deebf7,stroke:#2e75b6;
    classDef sline fill:#e2efda,stroke:#548235;
    classDef fixn fill:#fde9d9,stroke:#c0504d;
    class C6,C7 dline;
    class C5,C2 sline;
    class C3,C4 fixn;
    classDef led fill:#f3e5f5,stroke:#6a1b9a;
    class LED led;
```

**说明**：

- **存储、索引与混合**：离线预处理把文本变成 `.bin`/`.idx`，三个索引把「文档的集合」变成「定长样本的序列」，多来源按权重合成一条全局序列；顺序由 seed 唯一确定，这是「同一步能回放出同一批样本」的全部依据（[第六章](#六数据管线上存储与索引)）。
- **位置 → 这一批 token**：位置是一个整数，采样器从它开始数并按 `dp_rank` 切片；恢复、跳过、改 DP 度都是对这个整数的操作（[第七章](#七数据管线下加载与恢复)）。
- **每步记下的信号**：异常判定只能用事前记下来的数值，所以这一环不是「可观测性的附属品」，而是处置链上必需的一步（[第五章](#五必须记录的信号)）。
- **loss spike：现象与成因**：两条线在这里汇合——信号给出形态与前兆，数据管线给出「这一步各 rank 拿了哪些样本」，两样齐了才能把五种成因分开；判定的顺序见[「归因的方法」](#7-归因的方法)的决策树（[第二章](#二loss-spike现象与成因)）。
- **预防：数值与配置侧**：六种手段都作用在单步更新上，目标是让更新的量级不越过稳定区；改的是配置与结构，常常要回退到异常开始之前重训一段（[第三章](#三预防)）。
- **处理：回退与跳过**：改的是数据位置而不是模型，所以它的可行性完全取决于数据线最后那一环（[第四章](#四处理回退与跳过)）。
- **train-ledger：信号、回放与一次 spike 处置**：第五章的信号、第七章的可恢复要求和第四章的处置流程各写成一个脚本，注入一个坏 batch 把整条链走一遍（[第八章](#八train-ledger记信号校验数据回放演练一次-spike-处置)）。

### 2. 本篇涉及的对象：谁创建、活在哪、活多久、谁能看见

上面每个方框背后都有具体的对象在记状态。稳定性这一侧的对象多是"每步算一次、不记就没了"，数据这一侧的对象多是"启动时建好、整个任务只读"，而两侧真正决定"能不能精确续训"的只有少数几个，后面各章的机制就只是在这些对象上加操作：

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 | 本篇章节 |
|---|---|---|---|---|---|
| clip 之前的全局梯度范数与 `num_zeros_in_grad` | `MixedPrecisionOptimizer.step()` 每步算一次（`clip_grads.py` 的 `get_grad_norm_fp32` / `count_zeros_fp32`） | 在 GPU 上归约成标量，`.item()` 之后只是 CPU 侧的一个数 | 一步。不写进日志或 JSONL 就永远丢了 | 归约组内全部 rank 拿到同一个值<br/>只有写日志的那个 rank 会留档 | 第三、五章 |
| spike 判定的基线（`max_values` / `large_value_counts`） | `RerunStateMachine.is_unexpectedly_large()` 用前 `num_samples`（默认 100）个样本估出每个 context 的最大值 | 每个 rank 的训练进程，CPU 侧的两个字典 | 整个任务：以 `ShardedObject` 随 `rerun_state_machine` 键进 checkpoint，仅 `torch_dist` 格式且 rerun 非 DISABLED 时保存 | 本 rank 自己判断<br/>"要不要拒绝这个结果"经全局归约才生效 | 第四章 |
| 跳过列表 `iterations_to_skip` 与 tracker 文件 | 列表来自 `--iterations-to-skip`；`config/container.py` 再把 tracker 文件里重复出现的迭代号并进来 | 列表在每个 rank 的 `TrainingConfig` 里；tracker 文件在共享文件系统上 | 列表只活一次启动，**不进 checkpoint**<br/>tracker 文件跨任务累积 | 全部 rank 的列表相同<br/>tracker 文件由下一次启动读 | 第四章 |
| loss scale（`DynamicGradScaler`，只有 fp16 有） | 优化器构造时按 `--initial-loss-scale` 等建 | 训练进程里的一个标量；`found_inf` 在 GPU 上归约 | 整个任务：以 `grad_scaler` 键进优化器的 state_dict | 全 rank 一致，因为 inf 判定本身是全局的 | 第三章 |
| 数据混合权重 `blend` | 启动参数 `--data-path` / `--train-data-path` → `BlendedMegatronDatasetConfig` | 启动时每个 rank 的 builder 里，之后只以索引数组的形式存在 | 只活一次启动，**不进 checkpoint**——恢复时换了配比不会报错 | 全部 rank；只能靠把启动参数进版本控制来核对 | 第六章 |
| 三索引与混合两索引的 `.npy` 缓存 | rank 0 调 `helpers.cpp` 构建，其余 rank 等它 | `--data-cache-path` 下的文件；各 rank 用 `numpy.load(mmap_mode="r")` 只读映射 | 跨任务：文件名带 `unique_description_hash`，任一配置变了就重建 | 所有 rank 共享同一份<br/>同一个样本号在任何 rank 上映射到同一批 token | 第六章 |
| 采样器的游标 `consumed_train_samples` | `train()` 在每一步**结束时**加一个 global batch | 每个 rank 的 `TrainState`，CPU 侧的一个整数 | 整个任务：随 `TrainState` 进 checkpoint，恢复后采样器从它重新数 | 全部 rank 相同<br/>可以被人为拨动——这就是"跳过 batch" | 第四、七章 |
| `.bin` 的 mmap 与对象存储客户端（`_MMapBinReader` / `_S3BinReader`） | 每个 DataLoader worker 自己建：`IndexedDataset.__getstate__` 只传路径、dtype 与几个开关，`__setstate__` 调 `initialize()` 重新打开 | worker 进程的地址空间（`persistent_workers` 默认开，worker 与任务同寿） | worker 存活期间；不进 checkpoint | 只有本 worker | 第六、七章 |
| 预取队列里的 batch（Megatron） | DataLoader 的 worker 提前做出 `prefetch_factor × num_workers` 个 | worker 进程产出，经共享内存交给训练进程（`pin_memory` 默认开，落在固定页上） | 到被训练进程取用为止；进程被 kill 时连同队列一起消失 | 只有本 rank 的训练进程<br/>位置按"已消费"而不是"已产出"记，它们消失才不会漏数据 | 第七章 |
| torchtitan 的迭代器状态 | Grain 的后台线程每做好一个 microbatch，就把「交付它之后读到哪」的状态和它一起放进队列 | 各 DP rank 各一份，CPU 侧 | 整个任务：以 `dp_rank_{n}` 键进 DCP，旁边存 `version` 与 `dp_world_size` | 只有同一个 dp_rank（TP/PP/CP 同伴读同样的行）<br/>DP 数变了，`load_state_dict()` 直接抛 `ValueError` | 第七章 |
| tokenizer（torchtitan 的在线路径） | `Trainer` 构造时 `config.tokenizer.build(tokenizer_path=...)`，再传给加载器 | 训练进程；`encode()` 在 Grain 的读取线程里跑，没有单独的 worker 进程 | 整个任务；不进 checkpoint，恢复时也不校验——换了版本，同一份文本的 token 序列就变了 | 本 rank | 第六、七章 |

Table: 稳定性与数据管线里的核心对象及其生命周期

表里有三行决定"能不能精确续训"：**采样器的游标**是位置本身，**三索引缓存**保证同一个游标值在任何 rank、任何时刻映射到同一批 token，**混合权重**是唯一既影响样本序列、又完全不进 checkpoint 的那一个——前两样对上了而第三样被换掉，训练会"看起来正常地"继续，而数据顺序已经断裂。

### 3. 本篇用到的记账符号与前几篇的结论

[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)建立的符号，本篇只用这几个：

| 符号 | 含义 |
|---|---|
| $$N$$ | 参数量 |
| $$N_d, N_t, N_p, N_c$$ | 数据 / 张量 / 流水线 / 上下文并行度，正文常写作 $$d, t, p, c$$ |
| $$s, b, h, a, L$$ | 序列长、micro-batch 内序列数、隐藏维、头数、层数 |
| $$B$$ | global batch，按序列数计 |
| $$\delta$$ | 一次 checkpoint 的开销时间 |
| $$M$$ | 平均故障间隔 |
| $$\tau$$ | checkpoint 间隔，按步计 |
| $$k$$、$$n$$、$$w$$ | 回退的步数、跳过的 batch 数、告警到处置的延迟步数 |

Table: 本篇用到的记账符号

前几篇有三条结论，本篇要反复用到：

**1、为什么有 fp32 主参数与 fp32 优化器状态。** bf16 有 8 位指数、7 位尾数，相对精度约 $$2^{-8} \approx 0.4\%$$。一次 Adam 更新 $$\eta \cdot \hat m / \sqrt{\hat v}$$ 的量级约等于学习率 $$\eta \sim 10^{-4}$$，而参数本身的量级在 $$10^{-2}$$ 到 $$1$$ 之间——更新量与参数之比常常低于 $$2^{-8}$$，直接加到 bf16 参数上会被舍入成零。

所以参数的"真身"必须以 fp32 存一份（主参数），Adam 的一阶矩、二阶矩也以 fp32 存，bf16 参数只是每步从主参数拷出来的计算用副本。这是每参数 16 字节的来源，也是本篇第三章"精度纪律"的出发点：**任何把这条链上的某一环降到 bf16 的做法，都是稳定性的潜在风险**。

**2、checkpoint 里必须有什么才能精确恢复。** 模型参数（fp32 主参数，不是 bf16 副本）、优化器状态、学习率调度器状态、迭代计数、**数据加载器的位置**、随机数状态（Python / NumPy / torch CPU / CUDA，Megatron 还有 TP 组的 RNG tracker）。

缺任何一样，恢复后的 loss 曲线都与不中断的那条不重合。[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)讲了前四样怎么落盘，本篇第七章讲第五样。

**3、回退的思想。** 《容错与弹性》的[「有效训练时间的五项公式」](/fault-tolerance-and-elastic-training.html#2-有效训练时间的五项公式)里有一项"回退损失"：故障后从上一个 checkpoint 重来，checkpoint 之后算过的步全部作废。

本篇把这个机制反过来用：**主动**回退到 spike 之前的 checkpoint，再**主动**改变之后的数据顺序（跳过一段），让训练走上另一条轨迹。它的代价就是《容错与弹性》算过的那笔账：回退 $$k$$ 步等于损失 $$k$$ 步的算力，所以 checkpoint 间隔 $$\tau$$ 决定了"回退到 spike 前约 100 步"这句话能不能精确执行。

### 4. 两条线为什么是一条

![稳定性线与数据线在"那个 batch"处交汇](/img/in-post/training-stability-and-data-pipeline-stability-data-crossing.svg)

两条线在两处相交。第一处是**归因**：排除了学习率和精度之后，剩下的嫌疑人就是数据，而要把嫌疑落实，必须能拿到"第 137,000 步各 rank 各拿了哪些样本"——这要求数据管线的每一步都是确定性的、可回放的。第二处是**处理**：跳过 batch 是通过改数据加载器的位置实现的，而不是改模型；这要求数据加载器的位置是 checkpoint 的一部分，并且能被人为地往前拨。

### 5. 稳定性的三幕与数据管线的五环

**稳定性按三幕展开。** 第二章是现象与成因——spike 的三种形态、五种成因各自的机理与它们在信号上的指纹。第三章是预防，把每一步更新的量级压在稳定区之内。第四章是处理，回退加跳过。贯穿三幕的是第五章的信号清单：三幕里的每一个判断都要有一个事前记下来的数值作依据，所以信号单独立章。

**数据管线按五个环节展开。** 第六章走前四环——存储（离线 tokenize 成 `.bin`/`.idx`）、索引（document / sample / shuffle 三个数组与它们的缓存）、混合（多来源的确定性采样与多阶段配比）、打包（跨文档样本、`reset_attention_mask` 与 `cu_seqlens`）；第七章走最后一环，也是与稳定性耦合最紧的一环——加载与恢复（流式读取、位置怎么进 checkpoint、怎么被人为拨动、以及它什么时候会变成 MFU 账上的"数据等待"）。

### 6. 三框架在"稳定性与数据"面上的对照

| 项目 | Megatron Core 0.21.0 | DeepSpeed 0.20.4 | torchtitan v0.5.0 |
|---|---|---|---|
| 全局梯度范数 | `optimizer/clip_grads.py` `get_grad_norm_fp32`：先在 DP（若 FSDP）再在 grad_stats_parallel_group 上 all-reduce；分布式优化器时该组 = 整个 world | `zero/stage_1_and_2.py` `scaled_global_norm` → `get_grad_norm_direct`（每参数组）→ `unscale_and_clip_grads` | `distributed/utils.py` `clip_grad_norm_`：参数按 mesh 分组，每组 `get_total_norm` 得 DTensor(`_NormPartial`) → `full_tensor()` 归约 → 各组合并 → PP 组再 all-reduce |
| loss scale | fp16：DynamicGradScaler（hysteresis/backoff）；bf16 无 scale | fp16：overflow → `skipped_steps += 1`；bf16_optimizer 无 scale | 无 fp16 路径；bf16 无 scale |
| 异常检测 | RerunStateMachine：`check_for_nan_in_loss_and_grad` / `check_for_spiky_loss` / `check_for_large_grads` | `has_overflow` / `_has_inf_or_nan` → 跳步 | `components/optim/optim.py`：loss 或 grad norm 非有限，在更新参数之前停 |
| 跳过 batch | `--iterations-to-skip`；`--result-rejected-tracker-filename` 自动生成 | 无内建；用户改 sampler | 无内建；加载后手工迭代 dataloader 丢弃 |
| 数据格式 | .bin/.idx（IndexedDataset）；`tools/preprocess_data` | `data_pipeline/data_sampling/indexed_dataset` | 三种 source：HF 随机读、HF streaming、本地 JSONL，在线 tokenize；离线 token 可自写 source |
| 混合 | BlendedDataset + `build_blending_indices` | 无（用户侧） | `components/data/dataset.py` DatasetMixConfig：按权重确定性交错 |
| 打包 | GPTDataset 连续流 + `reset_attention_mask`；SFTDataset `cu_seqlens` → PackedSeqParams(thd) | 无 | `components/data/packing.py`：首尾相接切行或 first-fit；`positions==0` 标文档边界 → FlexAttention 文档 mask / varlen `cu_seqlens` |
| 数据位置进 ckpt | `TrainState.consumed_train_samples`（+ skipped）→ MegatronPretrainingSampler 从该位置续 | 仅 curriculum 下保存 `data_sampler.state_dict`（含 consumed_samples、采样器 RNG） | `GrainDataLoader.state_dict()`：每个 dp_rank 一份迭代器状态，存进 DCP |

Table: 三框架在稳定性与数据面上的对照

### 7. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | loss spike：现象与成因 | 三种形态 · 五种成因（LR / bf16 / logit / 坏数据 / 优化器状态）各自的机理与信号指纹 |
| 三 | 预防 | 全局范数裁剪的三框架实现 · warmup · z-loss 与 QK-LayerNorm · WD 例外 · 精度纪律 · fp16 loss scale |
| 四 | 处理：回退与跳过 | PaLM 的做法 · 三个前提 · Megatron 的 --iterations-to-skip 与 tracker 文件 · 回退多远与跳过多少的账 |
| 五 | 必须记录的信号 | 清单 · 正常与异常形态 · Megatron `training_log` / torchtitan MetricsProcessor / DeepSpeed 的对应 |
| 六 | 数据管线（上）：存储与索引 | 离线 vs 在线 · `.bin`/`.idx` 格式 · document/sample/shuffle 三索引与缓存 · 混合与多阶段 · 打包与 `cu_seqlens` · DeepSpeed 课程学习 |
| 七 | 数据管线（下）：加载与恢复 | 流式读取 · 可恢复的三条要求 · Megatron / torchtitan / DeepSpeed 的恢复语义 · 数据等待与 MFU |
| 八 | train-ledger：记信号、校验数据回放、演练一次 spike 处置 | `signals/logger.py` 与 `plot.py`<br/>`data/replay_check.py` 与要验证的组合<br/>坏 batch 注入与回退 + 跳过演练 |
| 九 | 本文小结 | 要点 · 源码位置 · 回答核心问题 |
| 十 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、loss spike：现象与成因

### 1. 三种形态

同样是"loss 跳升"，在曲线上有三种不同的走法，处置完全不同：

| 形态 | 曲线 | 伴随信号 | 通常的成因 |
|---|---|---|---|
| 瞬时 spike | 单步或几步跳高，几十步内回到原趋势 | grad norm 同步跳一下，被 clip 压住 | 单个坏 batch；bf16 舍入的偶发放大 |
| 可恢复 spike | 跳高后花几百到几千步慢慢爬回，可能留下台阶 | grad norm 先跳后持续偏高；param norm 有折点 | LR 偏高；优化器状态被污染后需要时间"忘掉" |
| 发散 | 跳高后不回头，loss 升到接近 ln(V) 或 NaN | grad norm 爆炸或变 NaN；attention logit 极大 | logit 增长<br/>LR 过高<br/>精度链某环断裂 |

Table: loss spike 的三种形态

三种形态的处置：

1. 瞬时 spike 最常见也最无害，多数时候不需要处理。
2. 可恢复 spike 是本篇的主角，PaLM 描述的就是它。
3. 发散一旦出现只能回退。

它们在发生**之前**的信号上也有区别——这是第五章要讲的：发散往往在几百步前就能从 attention logit 最大值或 grad norm 的缓慢上升中看到，而瞬时 spike 事前没有任何征兆。

### 2. 成因一：学习率

学习率是最常见也最容易排除的嫌疑。它的机理是直接的：更新步长 $$\eta \cdot \hat m / \sqrt{\hat v + \epsilon}$$ 太大，参数越过了损失面的"谷"。三个具体的场景：

- **warmup 太短**。训练初期 Adam 的二阶矩 $$\hat v$$ 还没有可靠的估计，$$\hat m / \sqrt{\hat v}$$ 的分母偏小、比值偏大；此时若 $$\eta$$ 已经到峰值，前几百步就会 spike。warmup 的作用就是让 $$\hat v$$ 先"热起来"。
- **峰值 LR 对模型规模偏高**。同一个 LR 在 1B 模型上稳定，在 70B 上可能不稳定——这是训练配方问题，不在本篇范围；但工程上它的指纹很清楚：spike 在整个训练过程中**周期性**出现，且回退 + 跳过后在附近再次出现。
- **batch 渐增或 LR 调度的拐点**。[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)提到的训练中途加大 batch（Megatron 的 `--step-batch-size-schedule`，在切换点存盘退出再重启）、以及 WSD（warmup-stable-decay）调度进入 decay 段的那一步，都是 LR 与 batch 关系发生变化的时刻；spike 恰好出现在这些拐点后几十步内，就该先查调度。

LR 成因的信号指纹：**param norm 的增长速率在 spike 前变快**（步长大了），grad norm 在 spike 前几十步已经缓慢上升。

### 3. 成因二：bf16 精度

bf16 有 7 位尾数：一个量级在 $$[0.5, 1)$$ 的 bf16 参数，相邻两个可表示值的间距（ulp）是 $$2^{-1} \times 2^{-7} = 2^{-8} \approx 0.0039$$；任何绝对值小于半个 ulp、即约 $$0.002$$ 的加数都会被舍入掉。而一次 Adam 更新的量级约等于学习率——$$3 \times 10^{-4}$$——比 $$0.002$$ 小一个量级。也就是说，**如果参数以 bf16 存放，绝大多数步的更新根本写不进去**；只有参数量级降到 $$10^{-2}$$ 以下的那些元素还能被更新到。这不是"精度略有损失"，而是"训练在多数参数上停止"。bf16 的 7 位尾数在四处会咬人：

**1、主参数。** 更新量小于 $$2^{-8}$$ 倍参数就会丢失，这在所有主流框架里都由 fp32 主参数解决，但要确认没有被关掉。

Megatron 的 `--bf16` 路径走 `Float16OptimizerWithFloat16Params`（`megatron/core/optimizer/optimizer.py`），主参数在 `main_param`。torchtitan 的 FSDP2 用 `MixedPrecisionPolicy(param_dtype, reduce_dtype)`（`torchtitan/distributed/fsdp.py`；`PrecisionConfig.param_dtype` 默认 bfloat16、`reduce_dtype` 默认 float32），分片参数本体保持 fp32，bf16 只是 all-gather 出来的计算副本。DeepSpeed 的 `bf16_optimizer.py` 同理。**用 `--use-precision-aware-optimizer` 一类把主参数或优化器状态压到 bf16/fp8 的选项，是显存与稳定性的交换**，开之前要有 loss 曲线对比。

**2、梯度累积。** $$m$$ 个 micro-batch 的梯度逐个相加，若在 bf16 里累加，后加的小梯度会被前面的大和吞掉。

Megatron 的 `--accumulate-allreduce-grads-in-fp32` 让梯度 buffer 是 fp32（`--bf16` 下自动置 True，除非显式给了 `--grad-reduce-in-bf16`），代价是每参数多 2 字节（《训练任务的状态解剖》的[「混合精度的字节账：16 与 18」](/training-state-anatomy-memory-and-mfu.html#三混合精度的字节账16-与-18)）。torchtitan 的 `PrecisionConfig.reduce_dtype` 默认 `float32`，让 FSDP2 的 reduce-scatter 在 fp32 里做；它也可以设成 `bfloat16`，省一半梯度带宽，代价就是这里说的舍入。

**3、注意力 softmax。** logit 差值大时 $$\exp$$ 在 bf16 里分辨率不够，softmax 输出会出现精确的 0 和 1。Megatron 的 `TransformerConfig.attention_softmax_in_fp32` 默认 True（`apply_query_key_layer_scaling` 时强制 True）；FlashAttention 与 TE fused attention 内部本来就以 fp32 累加。

**4、loss 与 logits。** 最后一层的 $$s \times V$$ logits 若以 bf16 进入交叉熵，log-softmax 的精度不够。Megatron 的 `tensor_parallel/cross_entropy.py` 与 torchtitan 的损失函数都把 logits 提升到 fp32 再算。

bf16 成因的指纹：spike **没有任何前兆**，grad norm 在同一步跳起然后立刻回落，且 `num_zeros_in_grad`（第五章）在该步异常。它更像是"偶发放大"而不是"逐渐失稳"。

### 4. 成因三：注意力 logit 增长

Wortsman et al. 2023（"Small-scale proxies for large-scale Transformer training instabilities"）用小模型复现了大模型的两种不稳定，其中第一种就是**注意力 logit 增长**：$$q \cdot k / \sqrt{d}$$ 的量级随 $$\|W_q\| \|W_k\|$$ 的增长而增长，训练到一定阶段某些头的 logit 达到几百，softmax 饱和成 one-hot，梯度要么穿不过（softmax 的 Jacobian 接近零）要么在 bf16 里失去分辨率。ViT-22B（Dehghani et al. 2023）是最早公开报告靶向这个问题的：在 $$q$$、$$k$$ 上各加一个 LayerNorm 再做点积，把 logit 的量级钉在 $$\sqrt{d}$$ 附近。

这一成因的指纹是**唯一能在事前几百步就看到的**：注意力 logit 最大值单调上升，越过某个阈值（经验上 bf16 下 100 左右开始危险）后 loss 才反应。Megatron 把这个信号做成了可选项：`TransformerConfig.log_max_attention_logit`，开着时 `megatron/core/optimizer/qk_clip.py` 的 `clip_qk(model, log_max_only=True)` 每步遍历各层的 `core_attention.current_max_attn_logits`，在 DP（含 CP）组上取 MAX 后返回全模型的最大 logit，`training.py` 的 `train_step()` 把它返回给 `training_log()`，写进 TensorBoard 的 `max_attention_logit`。同一文件还实现了 MuonClip 风格的 `qk_clip`：`qk_clip_threshold`（默认 100）与 `qk_clip_alpha`（默认 0.5），超过阈值时按 $$\eta = \min(\text{threshold} / \max\text{logit}, 1)$$ 缩放 $$W_q$$、$$W_k$$——这是"处理"而不只是"记录"。

### 5. 成因四：坏数据

"坏"在这里不是质量差，而是**分布上异常到足以在一个 batch 内制造出巨大的梯度**：编码错误产生的乱码、被 tokenizer 切成上万个碎片的二进制块、几千个重复的 token（网页里的导航栏、日志文件的时间戳）、超长的单字符序列。前两种接近随机 token，模型猜不中，loss 接近 $$\ln V$$（词表 12.8 万时约 11.8）甚至更高，梯度也大，会直接把那个 rank 的 loss 抬起来；后两种正好相反，重复的部分太好预测，loss 很低，它们不靠抬高 loss 起作用。如果一个 global batch 里同一来源的这类样本凑在一起，梯度范数就会跳。

OLMo 2 的技术报告（Team OLMo 2024）把"重复 n-gram"列为 spike 的一个确认成因，处理是在数据侧过滤掉重复率过高的文档。工程上，坏数据的指纹是：**可复现**——回退到 spike 前的 checkpoint、用同样的数据顺序重跑，spike 在同一步再次出现；跳过那几个 batch 后消失。这是第四章"回退 + 跳过"能奏效的前提，也是第七章"数据顺序可回放"的价值所在。

### 6. 成因五：优化器状态的时间性

PaLM 论文有一个观察：把 spike 前后的那几批数据拿到**另一个更早的** checkpoint 上训，不会 spike。论文的结论是，spike 不是数据单独造成的，而是**特定数据与当时模型参数状态的组合**。论文没有进一步说是哪一部分状态，下面是一种常见的解释，也是本节的成因五。Adam 的二阶矩 $$\hat v$$ 是梯度平方的指数移动平均，$$\beta_2 = 0.95$$ 时时间常数约 20 步、$$0.999$$ 时约 1000 步；当参数的某个方向上梯度量级突然变大（例如遇到一批分布不同的数据），$$\hat v$$ 要几十到几百步才跟上，这期间 $$\hat m / \sqrt{\hat v}$$ 被放大。$$\epsilon$$ 太小（$$10^{-8}$$）时分母对小 $$\hat v$$ 没有保护。照这个解释，"跳过 200–500 个 batch"有效，不是因为这些 batch 本身都有问题，而是跳过它们让当时的状态与这段数据错开了。

这一成因的指纹是：spike 前 grad norm 有一段**低于正常**的平台（$$\hat v$$ 被压小），随后一批正常量级的梯度就被放大成 spike；参数范数在 spike 处出现折点。

### 7. 归因的方法

五种成因，五种指纹，都要靠事前记录的信号来读：

| 成因 | 事前征兆 | spike 步的信号 | 回退+跳过后 |
|---|---|---|---|
| LR | param norm 增速变快；grad norm 缓升 | grad norm 跳、被 clip；loss 慢慢回 | 附近再现（周期性） |
| bf16 精度 | 无 | grad norm 单步跳、立刻回；num_zeros 异常 | 不再现，但别处偶发 |
| logit 增长 | max attention logit 单调升，越过 ~100 | grad norm 爆；部分层 NaN | 很快再现，除非加 QK-norm |
| 坏数据 | 无 | grad norm 跳；loss 可能先降后升 | 同一步再现；跳过后消失 |
| 优化器状态 | grad norm 有一段低平台 | 正常量级梯度被放大 | 换数据顺序后消失 |

Table: 五种 spike 成因的信号指纹

表是"指纹 → 成因"的对照，真正值班时是按信号一层层排除的。压成决策树，问题的顺序是"哪种成因的信号最独特、最早能看到"：

```mermaid
%% 图：loss spike 归因的决策树：先看是否发散，再依次看 logit 增长、param norm 增速、单 rank 的坏数据、优化器状态
flowchart TB
    S["<b>loss 单步跳升</b><br/>grad norm 同步跳 > 3×"] --> Q0{"loss 已 NaN<br/>或持续上升不回头?"}
    Q0 -->|是| DIV["发散：先回退，再归因"]
    Q0 -->|否| Q1{"spike 前 max attention logit<br/>单调上升、越过 ~100?"}
    DIV --> Q1
    Q1 -->|是| C3["成因三：logit 增长"]
    C3 --> A3["<b>开 QK-LayerNorm / qk_clip</b><br/>回退到上升开始之前"]
    Q1 -->|否| Q2{"param norm 增速变快<br/>且 grad norm 缓升?"}
    Q2 -->|是| C1["成因一：学习率"]
    C1 --> A1["<b>改学习率配置</b><br/>• 降 LR、加长 warmup<br/>• 查调度拐点<br/>• 回退到异常开始之前重训"]
    Q2 -->|否| Q3{"global_max_loss 某个 rank<br/>远高于 avg?"}
    Q3 -->|是| C4["成因四：坏数据"]
    C4 --> A4["<b>反查该 rank 那一步的样本</b><br/>• 回退 + 跳过<br/>• 特征加进过滤规则"]
    Q3 -->|否| Q4{"spike 前 grad norm<br/>有一段低于正常的平台?"}
    Q4 -->|是| C5["成因五：优化器状态"]
    C5 --> A5["<b>回退 + 跳过，让状态与数据错相</b><br/>• 回退 ~100 步<br/>• 跳过 200–500 batch"]
    Q4 -->|否| Q5{"单步跳、立刻回落<br/>num_zeros_in_grad 异常?"}
    Q5 -->|是| C2["成因二：bf16 精度"]
    C2 --> A2["<b>通常不处理</b><br/>核对第三章的精度纪律检查表"]
    Q5 -->|否| W["<b>瞬时 spike：观察窗内等待</b><br/>多数 50–100 步内自行回落"]
    classDef cause fill:#fde9d9,stroke:#c0504d;
    classDef action fill:#e2efda,stroke:#548235;
    classDef ask fill:#fff2cc,stroke:#bf9000;
    class C1,C2,C3,C4,C5,DIV cause;
    class A1,A2,A3,A4,A5,W action;
    class Q0,Q1,Q2,Q3,Q4,Q5 ask;
```

归因的结论决定下一步：

- LR 与 logit 成因：改配置（并可能回退到更早的 checkpoint 重训一段）。
- 坏数据与优化器状态成因：回退 + 跳过。
- bf16 成因：通常不处理，但要检查精度链有没有被误配。

## 三、预防

预防的目标是把每一步更新的方差压在一个阈值之下，让上面五种成因中的任何一种都不足以把参数推出稳定区。六种手段按"必开"到"按需"排列。每种手段对准第二章的哪个成因、付什么代价、三框架里的开关在哪，见下表，各节再展开实现细节：

| 手段 | 对准的成因 | 代价 | Megatron Core 0.21.0 | torchtitan v0.5.0 |
|---|---|---|---|---|
| 全局梯度范数裁剪 | 五种成因的最后一道闸：把单步更新的量级压在阈值下 | 一次全局 all-reduce + 一次 multi-tensor scale；归约组算错会**安静地**过度裁剪 | `--clip-grad`（默认 1.0） | `Optim.Config.max_norm`（默认 1.0） |
| warmup | 成因一（$$\hat v$$ 未建立时步长偏大） | 前几百步 LR 偏低；scheduler 状态必须进 checkpoint | `OptimizerParamScheduler(lr_warmup_steps)` | `LRSchedulersContainer(warmup_steps=200)` |
| QK-LayerNorm / qk_clip | 成因三（注意力 logit 增长） | 每层两个小 norm kernel，MFU 几乎不变 | `qk_layernorm` / `qk_l2_norm`；`qk_clip_threshold` 兜底 | 注意力配置的 `qk_norm`（RMSNorm，默认不加） |
| z-loss | 输出 logit 整体漂移（发散前兆） | 多一项 $$10^{-4}\log^2 Z$$，可忽略 | 仅 MoE 路由 `moe_z_loss_coeff`；输出层要自加 | `CrossEntropyLoss.Config.z_loss_weight`（默认不加） |
| weight decay 例外 | norm gain / bias / embedding 范数被压小后放大相对更新 | 无算力代价，需要参数分组 | 1-D 与 `.bias` 默认 `wd_mult=0`；embedding 需 override | 按参数名的正则 `pattern` 分给不同优化器配置，各设 `weight_decay` |
| 精度纪律 | 成因二（bf16 舍入吞掉更新 / 累积 / softmax / logits） | 每参数多 2–12 字节显存与 reduce 带宽 | `--accumulate-allreduce-grads-in-fp32`、`attention_softmax_in_fp32` | `PrecisionConfig`：`dtype`、`reduce_dtype` 默认 fp32，`param_dtype` 默认 bf16 |
| fp16 loss scale | fp16 梯度下溢（bf16 不需要） | 溢出步整步跳过；scale 本身要进 checkpoint | `DynamicGradScaler` | 无 fp16 路径 |

Table: 六种预防手段对准的成因、代价与开关

### 1. 全局梯度范数裁剪

裁剪本身只有一行数学：$$g \leftarrow g \cdot \min\left(1, \frac{c}{\|g\|_2 + 10^{-6}}\right)$$，$$c$$ 通常取 1.0（Megatron `--clip-grad` 默认 1.0，torchtitan `Optim.Config.max_norm` 默认 1.0）。难点在 $$\|g\|_2$$——它必须是**全模型**的范数，而全模型的梯度被 TP、PP、DP（ZeRO/FSDP 时）切在几百张卡上。数学上这不难：范数的平方是可加的，

$$
\|g\|_2^2 = \sum_{\text{shard } i} \|g_i\|_2^2, \qquad \|g\|_\infty = \max_i \|g_i\|_\infty
$$

每张卡算自己那一片的平方和，在**恰好覆盖所有分片各一次**的进程组上 all-reduce SUM，再开方。麻烦全在"恰好一次"这四个字上：哪些参数在多张卡上有副本（TP 组内复制的 LayerNorm、PP 首尾共享的 embedding、非分布式优化器下 DP 组内完整的梯度副本），哪些参数只在一张卡上有（TP 切开的矩阵、分布式优化器的分片），决定了归约组该是谁、哪些副本该被跳过。

**例子**（"算错一次"的后果）：设 TP = 2，矩阵 W 按 TP 切成两片，梯度范数 3 和 12；LayerNorm 权重 γ 的梯度范数 4，两个 TP rank 各存一份。三个分片的范数是 3、4、12，阈值 $$c = 1.0$$：

| 分片与汇总量 | 正确：每个分片计一次 | 算错：第 2 个分片在 TP 组内有副本，被计了两次 |
|---|---:|---:|
| 分片 1（本地范数 3） | $$3^2 = 9$$ | 9 |
| 分片 2（本地范数 4） | $$4^2 = 16$$ | 16 + 16 = 32 |
| 分片 3（本地范数 12） | $$12^2 = 144$$ | 144 |
| 归约出的平方和 | 169 | 185 |
| 全局范数 $$\lVert g \rVert_2$$ | 13 | 13.60 |
| 裁剪系数 $$c / \lVert g \rVert_2$$ | 0.0769 | 0.0735 |

Table: 一个分片被重复计数时裁剪系数的变化

多算一个 16，全局范数从 13 变成 13.60，裁剪系数小了 4.4%——这一步的每一个参数都被多缩小 4.4%，而没有任何报错、没有任何 NaN，曲线只是比应有的样子慢一点。**范数算错的后果就是这样安静的**：高估范数 → 系数偏小 → 训练变慢。

在 CPU 上实测这个缩放（`10_stab_toys.py clip`）——一次人为的大梯度：

![全局范数裁剪：方向不变，整体缩到阈值](/img/in-post/training-stability-clip-2d.svg)

```text
clip 前全局范数  3315.370
clip 后全局范数  1.000  (max_norm=1.0)
每个参数张量的缩放比（应全是同一个标量，即方向不变）：
  param[0] shape (64, 64)  clip后范数 0.696  缩放比 0.000302
  param[1] shape (64,)     clip后范数 0.089  缩放比 0.000302
  param[2] shape (10, 64)  clip后范数 0.698  缩放比 0.000302
  param[3] shape (10,)     clip后范数 0.143  缩放比 0.000302
```

四个参数张量被**同一个标量**缩放——全局裁剪只改长度不改方向，这就是它能保住更新方向的原因。

**Megatron** 的实现在 `megatron/core/optimizer/clip_grads.py`，三个函数：

- `get_grad_norm_fp32(grads_for_norm, norm_type, grad_stats_parallel_group)` 先用 `multi_tensor_l2norm`（TE 或 Apex 的 multi-tensor kernel，一次 kernel 算一列 tensor 的范数）得到本地范数的平方和，然后在 `grad_stats_parallel_group` 上 all-reduce SUM、开方。
- `clip_grad_by_total_norm_fp32(parameters, max_norm, total_norm)` 用 `multi_tensor_scale` 原地缩放。
- `count_zeros_fp32()` 用同一个组归约梯度中零的个数。

三处细节决定了它的正确性。

**1、哪些梯度参与范数。** `optimizer.py` 的 `MegatronOptimizer.get_grads_for_grad_norm()` 经 `_filter_grads_for_norm()` 过滤掉会被重复计数的参数：

- `param_is_not_shared()`：被首尾 PP stage 共享的 embedding 只算一次。
- `param_is_not_tensor_parallel_duplicate()`：LayerNorm 权重这类在 TP 组内复制的参数，只在 TP rank 0 计入。
- `param_is_not_gtp_duplicate()`：对 generalized tensor parallelism（GTP）组里的副本做同样的事。

漏掉这个过滤，$$\|g\|$$ 会被高估——高估多少就是上面那张三分片小表算的那件事，clip 变得过于激进。这是自己写多维并行时最常见的 bug。

{% include anim.html name="training-stability-and-data-pipeline-grad-norm-steps" title="TP = 2 时全局梯度范数的合成与裁剪系数，以及漏掉 TP 副本过滤时的逐步演示（缩小为两个参数）" %}

**2、在哪个组上归约。** 由 `get_grad_stats_parallel_group()` 决定，两种情形：非分布式优化器时，DP 组的梯度 all-reduce 已经完成、每个 DP rank 手里是完整的 DP 平均梯度，所以只需在**模型并行组**（TP × PP）上归约；分布式优化器（`distrib_optimizer.py` 覆盖此方法）时每个 rank 只持有自己那一分片的主梯度，必须在**整个 world** 上归约。Megatron-FSDP 的 DTensor 梯度还要先在 DP 组上归约（`get_data_parallel_group_if_dtensor()`）。

**3、调用时序。** `MixedPrecisionOptimizer.step()` 的顺序是 `prepare_grads()`（拷到 fp32 主梯度、fp16 时 unscale 并查 inf）→ `clip_grad_norm()` → `count_zeros()`（若 `log_num_zeros_in_grad`）→ `step_with_ready_grads()`，返回 `(success, grad_norm, num_zeros_in_grad)`；`train_step()` 再用 `reduce_max_stat_across_model_parallel_group()` 把没有可训练参数的 rank 上的 None 补齐。

所以 Megatron 日志里的 `grad norm` 是 **clip 之前**的全局范数——这正是要记的那个信号。

**torchtitan** 的 `torchtitan/distributed/utils.py` `clip_grad_norm_(parameters, max_norm, norm_type, error_if_nonfinite, foreach, pp_mesh)` 走 PyTorch 原生路径，分三步：

1. **算范数。** 把参数按所在的 mesh 分组（专家参数与稠密参数的 mesh 不同），每组调 `torch.nn.utils.get_total_norm(grads)`，对一列 DTensor 梯度返回一个 placement 为 `_NormPartial` 的 DTensor（`torch/distributed/tensor/_ops/_math_ops.py`）；`.full_tensor()` 触发按 $$p$$ 范数语义的归约，FSDP 与 TP 两个维度一次搞定，再把各组合并。
2. **补 PP。** PP 不在 DTensor 的 mesh 里，所以显式地在 `pp_mesh` 上 all-reduce $$p$$ 次幂之和。
3. **缩放。** 调 `torch.nn.utils.clip_grads_with_norm_()`。

调用它的是 `torchtitan/components/optim/optim.py` 的 `Optim`：`_update()` 先裁剪，再检查 loss 与 grad norm 是否有限，然后才更新参数。返回值同样是 clip 之前的全局范数，`trainer.py` 把它交给 `MetricsProcessor.log_async()`。

**DeepSpeed** 在 ZeRO-1/2（`deepspeed/runtime/zero/stage_1_and_2.py`）里是 `scaled_global_norm()` → 对每个参数组调 `get_grad_norm_direct(gradients, params)`（在 DP 组上 all-reduce 平方和，提供了 `mpu` 时再在模型并行组上归约）→ `combine_grad_norm_groups()` 合并各组（任一组是 inf / NaN，合并结果就是 inf）→ `unscale_and_clip_grads()`；结果存进 `_global_grad_norm`，通过 `engine.get_global_grad_norm()` 读。Stage 3 同名方法在 `stage3.py`。注意 fp16 下 DeepSpeed 的范数是 loss scale 之后的，读数时要除以 scale（源码里 `_global_grad_norm = scaled_global_grad_norm / prev_scale` 已做）。

### 2. warmup 与学习率调度

warmup 的作用上文已述（让 $$\hat v$$ 先建立起来），工程上的注意点是**它必须进 checkpoint**。Megatron 的 `megatron/core/optimizer_param_scheduler.py` `OptimizerParamScheduler(lr_warmup_steps, lr_decay_steps, lr_decay_style, wd_incr_style, ...)` 的 `state_dict()` 存进 checkpoint 的 `opt_param_scheduler` 键；`lr_decay_style` 支持 `WSD`。torchtitan 的 `torchtitan/components/optim/lr_scheduler.py` `LRSchedulersContainer`（`warmup_steps` 默认 200，`decay_type` 为 linear / sqrt / cosine，`decay_ratio` 控制 WSD（warmup–stable–decay，预热—平稳—衰减三段式学习率调度） 的 decay 段比例，`min_lr_factor` 下限）继承 `Stateful`，被 checkpointer 以 `LR_SCHEDULER` 键保存。恢复后 LR 不对，是"loss 曲线不衔接"最常见的原因之一。

### 3. z-loss 与 QK-LayerNorm

两者都是 Wortsman et al. 2023 确认有效的结构性手段，针对不同的不稳定。

**QK-LayerNorm** 针对注意力 logit 增长：Megatron `TransformerConfig.qk_layernorm`（CLI `--qk-layernorm` 由 `ArgumentGroupFactory` 从字段生成）在 $$q$$、$$k$$ 投影后各加一个 `normalization` 类型的 norm；`qk_l2_norm` 是 Llama 4 风格的 L2 归一化变体。它的代价是每层多两个小 kernel，几乎不影响 MFU；收益是把成因三从"会发生"变成"不会发生"。新开的大模型训练几乎都开着它。torchtitan 在注意力模块的配置里给一个 `qk_norm`（`RMSNorm.Config`），`q_norm`、`k_norm` 就加在两个投影之后。

实测一层注意力在 induction 任务（末位重复一个早先的 token，预测它当时的下一个 token——要解对，注意力必须尖到命中位置）+ Adam lr=0.02 无 weight decay 下的 800 步（`10_stab_toys.py logit`）：

![induction 任务下的 logit 增长与 QK-LayerNorm](/img/in-post/training-stability-logit-qkln.svg)

```text
step    不带: logit  ‖Wq‖‖Wk‖      带: logit  ‖Wq‖‖Wk‖
    0       5.65     22.89          6.95     22.96
   50      29.79     97.92          3.07    116.47
  200     177.52    266.88          0.94    168.76
  400     272.17    392.36          0.42    211.18
  799     723.84    745.13          1.12    294.82
```

两条曲线合在一起正是成因三的机理：**不带 QK-LN 时** $$\|W_q\| \cdot \|W_k\|$$ 随训练一路增大（23 → 745），logit 被它推着越过 ~100 的危险线一路到 724；**带上之后**权重范数照样在涨（23 → 295），但 LayerNorm 把 logit 的量级钉在 norm gain × $$\sqrt{d}$$ 附近——稳态值可能比开局高，关键是**不再增长**。这也正是"max attention logit 单调上升"作为事前指纹的依据：升的是权重范数带动的 logit，不是噪声。

**z-loss** 针对输出 logit 发散：在交叉熵之外加 $$10^{-4} \cdot \log^2 Z$$（$$Z$$ 是 softmax 的归一化项），把 $$\log Z$$ 拉向 0，防止输出 logits 整体漂移。PaLM 用了它，系数就是 $$10^{-4}$$。两个框架的支持不同：

- **torchtitan** 在 `components/loss.py` 的 `CrossEntropyLoss.Config.z_loss_weight` 里给系数，默认 `None`（不加）。开着时交叉熵与 z-loss 分成 `ce_loss/mean`、`z_loss/mean` 两个指标记录，能单独看 $$\log Z$$ 有没有漂。
- **Megatron** 0.21.0 没有输出层的 z-loss 选项，只有 MoE 路由器上的 `moe_z_loss_coeff`（`transformer_config.py`，推荐起始值 $$10^{-3}$$），输出层的要自己在 loss 函数里加。

### 4. weight decay 的例外

weight decay 对 1-D 参数（LayerNorm 的 gain、bias）与 embedding 的作用与对矩阵不同。Megatron 的默认策略在 `megatron/core/optimizer/__init__.py` 的 `get_standard_config_overrides()`：**所有一维参数与名字以 `.bias` 结尾的参数 `wd_mult = 0`**；`apply_wd_to_qk_layernorm` 开着时 QK-LayerNorm 的参数例外（Qwen3-Next 的做法）。**embedding 默认是有 weight decay 的**——它是二维参数。OLMo 2 报告的做法是 embedding 不做 weight decay（防止 embedding 范数被压得过小、进而放大第一层的相对更新），这需要用户通过 `ParamKey(attr="is_embedding_or_output_parameter")` 一类的 override 自己加；同一文件里 `decoupled_lr` 就是用这个属性给 embedding 与输出层设不同 LR 的。torchtitan 的 `OptimizersContainer`（`components/optim/optimizer.py`）接受一列优化器配置，每个配置带一个匹配参数名的正则 `pattern`，按顺序先匹配先得；给 norm、bias、embedding 单独写一条 `weight_decay=0` 的配置，就是同样的例外。

### 5. 精度纪律

把第二章第 3 节的四处 bf16 风险反过来写，就是一份检查表：

- 主参数 fp32（不用 precision-aware optimizer 把它压低，除非有对比实验）
- Adam 一阶矩、二阶矩 fp32
- 梯度累积与 DP reduce 在 fp32（Megatron `--accumulate-allreduce-grads-in-fp32`；torchtitan `PrecisionConfig.reduce_dtype="float32"`）
- 注意力 softmax fp32（`attention_softmax_in_fp32`；或 fused attention 内部 fp32 累加）
- logits → 交叉熵 fp32
- RMSNorm / LayerNorm 的方差计算 fp32（融合 kernel 通常已保证）
- FP8 只在 GEMM 输入上，首尾层保持 bf16（《千卡配置实战》的[「融合、低精度与 torch.compile」](/thousand-gpu-configuration-and-mfu-tuning.html#七融合低精度与-torchcompile)）

每一项都对应显存或带宽的代价，这就是为什么它们都是"可关的"；也是为什么《千卡配置实战》说 FP8 这类数值配置变更的前后基准必须含 loss 曲线。

其中"梯度累积在 fp32"最直观（`10_stab_toys.py bf16`）：向 1.0 累加一万次 1e-3——

```text
真值         1.0 + 10000×0.001 = 11.0000
bf16 累加器  逐次加           = 1.0000
fp32 累加器  逐次加           = 11.0008
fp32 加完再转 bf16            = 11.0000
```

bf16 累加器从第一步起就加不进去（1e-3 小于 1.0 处半个 ulp 0.0039），一万次加法全部丢光。fp32 累加完再转 bf16 只损失 $$8 \times 10^{-4}$$——这正是"存 bf16、算 fp32"这条纪律的依据。

> [!NOTE] Java 经验参照：累加器要比被累加的数宽
>
> Java 里把一大堆小 `float` 累加进一个 `float` 变量，和会越积越大、尾数位越来越不够，后面加的数被整个舍掉——所以求和、求均值的累加器一向用 `double`，再把结果转回 `float`。梯度累积在 fp32 里做是同一件事。
>
> 不一样的地方有两处。一是量级：`float` 有 24 位有效尾数，和要比加数大约 $$2^{24}$$ 倍（一千六百多万倍）才会把它完全吞掉；bf16 只有 8 位，这个倍数是 256，所以上面"1.0 加 0.001"第一步就已经吞掉了。二是对象：`double` → `float` 只影响"存下来的那个和"，而 bf16 主参数影响的是"下一步还能不能被更新"——更新被舍回原值，训练在那些参数上直接停住，不是结果精度差一点。

### 6. fp16 的 loss scale

bf16 训练没有这一项；fp16 训练必须有。fp16 的指数只有 5 位，梯度容易下溢成零，所以把 loss 乘一个大数（scale）再反向，更新前再除回来。scale 太大会上溢成 inf，太小则下溢——动态调整：Megatron `megatron/core/optimizer/grad_scaler.py` 的 `DynamicGradScaler(initial_scale, min_scale, growth_factor, backoff_factor, growth_interval, hysteresis)`，连续 `hysteresis` 次发现 inf/NaN 就把 scale 乘 `backoff_factor`，连续 `growth_interval` 步正常就乘 `growth_factor`；`--initial-loss-scale` 默认 $$2^{32}$$。发现 inf 的那一步**整步跳过**（`MixedPrecisionOptimizer.step()` 在 `prepare_grads()` 返回 `found_inf_flag` 时直接 `return False, None, None`，`train_step()` 记 `skipped_iter = 1`）。DeepSpeed 同理：`stage_1_and_2.py` 的 `has_overflow()` → `engine.py` 里 `self.skipped_steps += 1`，`skipped_steps` 进 checkpoint。**loss scale 与 skipped iterations 因此都是信号**：scale 持续下降说明梯度里的 inf 越来越多，是发散的前兆；skipped iterations 突然增加同理。

## 四、处理：回退与跳过

### 1. PaLM 的做法

PaLM 论文 Training Instability 一节的原话大意是：遇到 spike 时，从 spike 前约 100 步的 checkpoint 重新开始，并跳过 200–500 个数据 batch，覆盖 spike 前后的那段数据；这样做之后 spike 不再在同一位置出现。他们同时验证了把同一段数据放到另一个更早的 checkpoint 上不会 spike，从而把成因归结为特定数据与当时模型参数状态的组合。

这个动作拆开是三个操作：

1. **回退**：加载第 $$(T - k)$$ 步的 checkpoint，$$k \approx 100$$ → 依赖[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)：checkpoint 密度与精确恢复
2. **跳过**：让数据加载器从第 $$(T - k + n)$$ 步的位置开始，$$n \approx 200\text{–}500$$ → 依赖本篇第七章：数据位置可精确设置
3. **继续**：其余一切（LR 调度、RNG、优化器状态）从 $$T - k$$ 的状态自然演进 → 依赖 checkpoint 完整

在 CPU 上完整演练一次（`10_stab_toys.py spike`）：2 层 d=64、词表 128 的小模型跑 300 步（Adam，lr 1e-3，裁剪到 1.0），step 150–155 注入坏 batch：整批换成均匀随机的 token，模拟乱码。然后比三种做法：不处理；只回退到 step 140 的 checkpoint、照原顺序续跑；回退到 step 140 并跳过坏窗口。

![坏 batch 注入后三种处置的 loss 与 grad norm](/img/in-post/training-stability-spike-rollback.svg)

<details markdown="1"><summary>toy 实测输出（seed 0，注入点前后节选）</summary>

```text
run1（不处理，照常喂坏 batch）:
  step 149  loss   0.005  grad_norm   0.02
  step 150  loss  11.894  grad_norm   3.96 <- 坏 batch
  step 155  loss  10.239  grad_norm   3.55 <- 坏 batch
  step 156  loss   0.015  grad_norm   0.04
  step 160  loss   0.039  grad_norm   0.13
  step 165  loss   0.056  grad_norm   0.15
  step 180  loss   0.040  grad_norm   0.10
  step 200  loss   0.016  grad_norm   0.04
  step 250  loss   0.006  grad_norm   0.02

run3（回退到 step 140，不跳过）:
  step 150  loss  11.879  grad_norm   3.95 <- 同一步再现
  step 155  loss   9.656  grad_norm   3.40
  step 160  loss   0.097  grad_norm   0.31
  step 200  loss   0.012  grad_norm   0.03

run2（回退到 step 140，跳过 150–155）:
  step 149  loss   0.005  grad_norm   0.02
  ...（150–155 的 batch 被丢弃，未训练）...
  step 156  loss   0.005  grad_norm   0.01
  step 200  loss   0.003  grad_norm   0.01
  step 250  loss   0.002  grad_norm   0.01
```

</details>

**说明**：

- **坏窗口里**：loss 从 0.005 跳到约 12，比 $$\ln 128 \approx 4.9$$ 还高：模型很自信地猜错了。grad norm 从约 0.02 跳到约 4，是第五章"grad norm 跳 > 3×"的形状。
- **只回退不跳过**：spike 在同一步、以几乎同样的大小再现（数值和 run1 略有差别，CPU 上多线程归约的顺序不固定），这正是坏数据的指纹。
- **回退 + 跳过**：曲线和 spike 前直接接上，坏窗口的痕迹完全没有。
- **不处理也会自己回来**：这个小模型在坏窗口结束后约 55 步（step 210 左右）loss 回到 0.01 以下，但这期间 loss 比 run2 高出一个量级。所以这个 toy 能证明的是"跳过能抹掉坏 batch 的影响、只回退会再撞一次"，**不能证明不处理就回不来**：瞬时 spike 在这里会自愈。大模型上会不会自愈、要多久，要看那次 spike 的成因（第二章）。

第 2 步是关键。它要求数据加载器的"位置"是一个**可以被人为设置的整数**（消费过的样本数），而且给定这个整数，每个 DP rank 拿到的样本是确定的。Megatron 的设计恰好满足：位置就是 `TrainState.consumed_train_samples`，采样器按它从头数。torchtitan 这类"迭代器状态"式的加载器就做不到——它能恢复到保存时的位置，但不能跳到任意位置，"跳过 n 个 batch"只能靠真的迭代 n 个 batch 并丢弃（见第七章）。

### 2. 三个前提

- **checkpoint 够密。** "回退约 100 步"意味着 checkpoint 间隔 $$\tau \le 100$$ 步左右——对一个 5 s/step 的任务是 8 分钟一次。[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)的 Young 公式 $$\tau_{opt} \approx \sqrt{2\delta M}$$ 给的是容错最优的间隔，通常比这个长（$$\delta = 30$$ s 时，16K 卡 $$M \approx 3$$ h 约 13 分钟、160 步；1024 卡 $$M \approx 48.8$$ h 约 54 分钟、650 步），所以要按 spike 的需要再存密一点。若 $$\tau$$ 是 1000 步，"回退 100 步"就变成"回退到 1000 步前"，多损失 900 步的算力。异步保存与本地 NVMe 一级存储（《分布式 checkpoint》的[「多级存储与存多久一次」](/distributed-checkpoint-format-async-save-and-resharding.html#九多级存储与存多久一次)）让密 checkpoint 的代价可承受。
- **数据顺序可确定、可回放。** 第七章的全部内容。
- **能确定 spike 的起点。** 从曲线上看到 spike 的那一步 $$T$$ 未必是问题开始的那一步——成因五的"低平台"可能在 $$T$$ 前几百步就开始了。回退 100 步是经验值，若第五章的信号显示异常更早开始，就回退得更早。

### 3. Megatron 的实现

Megatron 把"跳过"做成了配置项：`TrainingConfig.iterations_to_skip`（`megatron/training/config/training_config.py`，CLI `--iterations-to-skip`，1-indexed 的迭代号列表）。`training.py` 的 `train()` 主循环在每步开头检查 `iteration + 1` 在不在列表里，命中就跳过这一步：

1. 调 `dummy_train_step(train_data_iterator)`：只从 data iterator 取一个 global batch 的数据并丢弃，不做前向反向。
2. `TrainState` 里的 `consumed_train_samples` 与 `skipped_train_samples` 各加一个 global batch，`iteration` 加一，进入下一步。

两个计数器一起加，是为了让**采样器的位置（consumed）与训练的进度（iteration）保持原有的对应关系**：固定 batch 时 `consumed_train_samples` 仍然等于 `iteration × global_batch_size`。`skipped_train_samples` 单独记账，日志与 TensorBoard（`skipped-train-samples`）里能看到跳过了多少。用 sequence packing 的调度器时不支持跳过。

跳过的列表还可以**自动**生成，一共四环：

- **检测**。`check_for_spiky_loss`（`RerunStateMachineConfig`，默认关）在 `megatron/training/losses.py` 的 `_checked_loss()` 里检查 loss：用前 100 步采样出 loss 的最大值，之后任一步超过它 `spiky_loss_factor`（默认 10）倍就拒绝，`fatal=False`。`--check-for-large-grads` 对梯度做同样的 10 倍检查（`param_and_grad_buffer.py` 的 `check_grads()`，在 DP 通信之前、按 bucket 算范数）。
- **重跑确认**。用《容错与弹性》的[「SDC 与确定性」](/fault-tolerance-and-elastic-training.html#九sdc-与确定性)讲的 rerun 机制，区分瞬态硬件错误与可复现的结果。
- **记录**。`--result-rejected-tracker-filename` 指定一个文件，`RerunStateMachine`（`megatron/core/rerun_state_machine.py`）每拒绝一个结果就追加一行，含 jobID、rank、iteration、status。
- **下次启动跳过**。`megatron/training/config/container.py` 调 `get_skipped_iterations_from_tracker_file()`，把同一个 rank 上被记录过两次的迭代号并进 `iterations_to_skip`；如果同一个 job 里多个 rank 都报了同一步，就不跳。

它不会自动回退，回退仍是人的决定：查信号、选 checkpoint、改 `--load`、加 `--iterations-to-skip`、重启。

torchtitan 与 DeepSpeed 没有等价的内建开关。torchtitan 的 `Optim._update()` 在 loss 或 grad norm 非有限时，在更新参数之前用 `torch._assert_async` 停下（只拦 NaN/inf，不拦 spike）；跳过要靠加载 checkpoint 后手工迭代 dataloader 丢弃 $$n$$ 个 batch（第七章第 4 节）。DeepSpeed 的 `skipped_steps` 只覆盖 fp16 overflow 的自动跳步。

### 4. 回退多远、跳过多少：一笔账

设 checkpoint 间隔 $$\tau$$ 步、spike 发生在第 $$T$$ 步、被人发现时已经到了 $$T + w$$ 步（$$w$$ 是告警到处置的延迟，值班响应通常 $$w$$ 在几十到几百步）。回退到 spike 前最近的 checkpoint $$T_c = \tau \lfloor (T - k) / \tau \rfloor$$，损失的算力是 $$T + w - T_c$$ 步；跳过 $$n$$ 个 batch 损失的是 $$n \times B$$ 个样本（不是算力，是数据——这些样本以后不会再见到，对多 epoch 训练可以补回来）。以 $$\tau = 100$$、$$k = 100$$、$$w = 50$$ 为例，$$T - T_c$$ 落在 $$[k,\, k+\tau) = [100,\, 200)$$ 之间，一次处置的算力代价是 $$w + (T - T_c)$$，即约 150–250 步、均值约 200 步，对一个 100 万步的任务是 0.02%；一个训练中 20 次 spike 合计不到 0.5%。**这笔账说明回退 + 跳过是便宜的**——贵的是发现它所需的信号与响应，以及让它成为可能的 checkpoint 密度与数据可回放性。

跳过多少：PaLM 的 200–500 是经验值，论文的说法是它覆盖了 spike 之前和期间见过的那些 batch，没有从优化器参数推出来。PaLM 的 $$\beta_2$$ 也不是常数，而是 $$1 - k^{-0.8}$$（$$k$$ 是步数），第 5 万步时约 0.99983，$$\hat v$$ 的时间常数约 5,700 步，远长于跳过的那几百步。

### 5. 处置流程

前四节压成的值班卡片（[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)的值班手册会引用它）：

1. **确认形态。** loss 单步跳 > 10% 且 grad norm 跳 > 3×，就按 spike 处理。若 loss 已经 NaN 或持续上升不回头，那是发散，直接进入第 4 步。
2. **等一等。** 瞬时 spike 多数在 50–100 步内自行回落。设一个观察窗（例如 100 步），期间不动。
3. **读信号。** 对照第二章第 7 节的指纹表看四样东西：param norm 的斜率、max attention logit 的趋势、grad norm 有没有低平台、`global_max_loss` 指向哪个 rank。
   - 指向 LR 或 logit 增长：改配置（降 LR、开 QK-LayerNorm），回退到异常开始之前的 checkpoint。
   - 指向坏数据或优化器状态：进入第 4 步。
4. **回退 + 跳过。** 选 spike 前约 100 步的 checkpoint。Megatron 加 `--iterations-to-skip` 覆盖 spike 附近 200–500 步；torchtitan 在加载之后手工丢弃 $$n$$ 个 batch。其余参数一律不变——一次只动一个变量。
5. **验证。** 三件事都要对上。
   - 恢复后前 100 步的 loss 与原曲线在回退点衔接。
   - spike 位置不再出现。
   - `replay_check` 确认数据顺序只在跳过处有差异。
6. **留档。** spike 步、成因判断、回退点、跳过范围、样本 id 反查结果写进复盘表。若是坏数据，把它的特征加进过滤规则。

## 五、必须记录的信号

### 1. 清单

下面是每一步都应该记录（不是每 `log_interval` 步）、且要落到可查询存储里的信号。"正常形态"是稠密 Transformer 预训练在 warmup 之后的典型样子：

| 信号 | 来源 | 正常形态 | 异常形态与含义 |
|---|---|---|---|
| loss（global avg） | 全 DP 组按 token 加权平均 | 平滑下降，步间抖动 < 1–2% | 单步跳 > 10%：spike<br/>持续上升：发散<br/>台阶：数据阶段切换或 LR 拐点 |
| loss（global max） | 各 DP rank 本地平均的最大值（torchtitan 有） | 与 avg 差 < 5% | 某 rank 远高于 avg：该 rank 的 batch 有坏样本——直接定位到 rank |
| grad norm（clip 前） | 全局 L2，见第三章第 1 节 | warmup 后缓慢下降至 0.1–1，抖动 < 30% | 跳 > 3×：spike 起点<br/>缓升：LR 偏高或 logit 增长<br/>低平台后跳：优化器状态 |
| param norm | 全部参数的 L2（Megatron --log-params-norm） | 单调缓升，增速递减 | 增速突增：步长过大；折点：spike 已改变轨迹 |
| learning rate | 调度器当前值 | 按调度曲线 | 恢复后与调度不符：scheduler 状态没进 checkpoint |
| loss scale（fp16） | DynamicGradScaler 当前值 | 阶梯状，偶尔 backoff 后回涨 | 持续下降：inf 越来越多，发散前兆 |
| skipped iterations | fp16 overflow / iterations_to_skip 的计数 | 长期为 0 | 连续出现：数值链某环断裂 |
| num_zeros_in_grad | 梯度中精确为零的元素数（Megatron） | 稳定，随模型固定 | 突增：梯度下溢（精度）或某部分参数收不到梯度（数据/mask） |
| max attention logit | 全模型各层 logit 最大值（Megatron log_max_attention_logit） | 缓升后平台，< 50–100 | 单调升过 100：成因三，加 QK-norm 或 qk_clip |
| n_tokens_seen / consumed samples | 数据位置 | 线性增长 | 恢复后不连续：数据位置没进 checkpoint，样本重复或遗漏 |
| step time / data_loading(%) | 《千卡配置实战》的[「MFU 损失的七项拆解」](/thousand-gpu-configuration-and-mfu-tuning.html#六mfu-损失的七项拆解) | 稳定；data_loading < 1% | data_loading 上升：管线跟不上（第七章第 6 节） |

Table: 每步都应记录的信号清单

**补充**：

1. **记 clip 之前的原始值。** clip 之后的 grad norm 恒等于阈值，没有信息量。
2. **grad norm 尽量按 PP stage 或按层分组记。** Megatron 的 `check_grads()` 本来就是按 bucket 算的，可以顺手记下来；分组之后能直接看出是哪一段网络出了问题。
3. **逐步记录、长期保存。** spike 的归因要看它前几百步的形态，`log_interval = 100` 的日志分辨率不够。TensorBoard 事件文件够用，但[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)会讨论为什么要同时进 Prometheus。

### 2. 三框架里在哪

**Megatron** 的 `megatron/training/training.py` `training_log(loss_dict, total_loss_dict, learning_rate, iteration, loss_scale, report_memory_flag, skipped_iter, grad_norm, params_norm, num_zeros_in_grad, max_attention_logit, ...)` 是所有信号的汇合点。TensorBoard 键名：`lm loss`（及 `* vs samples` 变体）、`grad-norm`、`params-norm`、`num-zeros`、`max_attention_logit`、`loss-scale`、`learning-rate`、`batch-size`、`skipped-train-samples`；控制台一行日志里有 `consumed samples`、`grad norm`、`num zeros`、`params norm`、`number of skipped iterations`、`number of nan iterations`。开关：`--log-params-norm`（`calc_params_l2_norm()` 在 `megatron/training/utils/common_utils.py`）、`--log-num-zeros-in-grad`、`--log-max-attention-logit`、`--log-loss-scale-to-tensorboard`（默认开）。grad norm 与 num zeros 默认就算（clip 需要前者），params norm 要单独开，因为多一次全参数的范数计算。

**torchtitan** 的汇合点是 `torchtitan/observability/metrics.py` 的 `MetricsProcessor.log_async(step, global_avg_loss, global_max_loss, grad_norm, extra_metrics, num_flops=...)`。它把数值异步拷回 CPU，到下一次 `flush()` 才写出，这样记日志不会让 GPU 停下来等。

- **默认输出**：`loss_metrics/global_avg_loss`、`loss_metrics/global_max_loss`、`grad_norm`、`throughput(tps)`、`tflops`、`mfu(%)`、`time_metrics/end_to_end(s)`、`time_metrics/data_loading(s)`、`time_metrics/data_loading(%)`、`memory/*`；`extra_metrics` 里有 `n_tokens_seen`。
- **没有的**：param norm、num zeros、attention logit，这三个要自己加（第八章的 `signals/` 给了一个 hook 的写法）。
- **`global_max_loss`** 是 torchtitan 独有的好东西：各 DP rank 本地平均 loss 的最大值，在 `trainer.py` 里用 `dist_utils.dist_max_tensor()` 算出，一眼就能看出 spike 是全局的还是某个 rank 的。
- **默认每 10 步记一次**（`log_freq`）。要逐步记，把它设成 1。

**DeepSpeed** 的 `engine.py` 在 `steps_per_print` 时打 `step=..., skipped=..., lr=..., mom=...`；`get_global_grad_norm()` 返回最近一步的全局范数，`monitor` 子系统（`deepspeed/monitor/`）把 `train_loss`、`lr`、`loss_scale` 写进 TensorBoard / W&B / Comet / CSV。信号的种类是三者中最少的，用 DeepSpeed 的任务通常在自己的训练循环里补。

### 3. 记录的纪律

- **每步都记，不采样**。信号的存储成本是每步几十个浮点数，对任何任务都可以忽略。
- **记原始值**。clip 前的 grad norm、unscale 后的真实梯度量级、按 token 加权的 loss。
- **随 checkpoint 一起留档**。spike 归因要对照"spike 前 100 步的信号"与"那 100 步用了哪些样本"，后者要靠 consumed samples 与数据索引反查，所以信号文件里每一行都要有 step 与 consumed samples 两列。
- **按 rank 可查**。至少 `global_max_loss` 这类聚合要保留是哪个 rank 贡献的极值；[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)会讲 per-rank 可见性的全套。

## 六、数据管线（上）：存储与索引

数据管线的目标有三条：喂得快（不成为 MFU 账上的一项）、可控（混合比例、shuffle、打包都按配方精确执行）、可回放（第七章）。本章讲前两条在 Megatron 里的实现——它是三个框架中最完整的一套——并对照 DeepSpeed 与 torchtitan。

Megatron 整条管线的各个环节**分别在哪里跑**——离线一次、启动时只有 rank 0、每个 rank、DataLoader worker 进程、还是训练进程——以及第七章要用的那个整数 `consumed_train_samples` 插在哪一环，见下图：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Megatron 数据管线各环节在哪跑：离线一次、启动时 rank 0、每个 rank、DataLoader worker、训练进程，consumed_train_samples 插在中间
flowchart TB
    subgraph OFF["离线，一次性（CPU 集群）"]
        J["JSONL 文本"]
        P["<b>tools/preprocess_data.py</b><br/>tokenize + append EOD"]
        BIN["<b>.bin / .idx</b><br/>• .bin：token id 裸字节<br/>• .idx：长度、偏移、文档边界"]
    end
    subgraph R0["启动时，仅 rank 0（helpers.cpp），其余 rank 等待"]
        IDX["<b>GPTDataset 三索引</b><br/>document / sample / shuffle"]
        BL["<b>BlendedDataset 两索引</b><br/>dataset_index / dataset_sample_index"]
        CACHE["<b>path_to_cache/*.npy</b><br/>文件名含全部配置的哈希"]
    end
    subgraph ALL["每个 rank，启动时"]
        MM["<b>映射索引与 .bin</b><br/>• numpy.load(mmap_mode=r) 索引<br/>• memmap .bin<br/>• 两者都只读访问到的页"]
        SMP["<b>MegatronPretrainingSampler</b><br/>• 从 consumed_train_samples 起数<br/>• 切 #91;dp_rank×mbs, (dp_rank+1)×mbs) 给本 rank"]
    end
    subgraph WK["DataLoader worker（每 rank 2–8 个进程）"]
        GI["<b>GPTDataset.__getitem__</b><br/>三索引查表 → .bin O(1) 读 → mask / position_ids"]
        Q["<b>pin_memory 输出队列</b><br/>prefetch_factor × num_workers 个 batch 在飞"]
    end
    subgraph TR["训练进程（PP 首尾 stage 读，TP 组内 broadcast）"]
        GB["get_batch() → H2D → train_step"]
        CNT["<b>更新数据位置</b><br/>• 步末 consumed_train_samples += B<br/>• 随 TrainState 进 checkpoint"]
    end
    J --> P --> BIN --> IDX --> BL --> CACHE --> MM --> SMP --> GI --> Q --> GB --> CNT
    CNT -. 恢复或跳过时只改这个整数 .-> SMP
    classDef once fill:#e7e6e6,stroke:#7f7f7f;
    classDef every fill:#deebf7,stroke:#2e75b6;
    classDef hot fill:#fff2cc,stroke:#bf9000;
    class J,P,BIN,IDX,BL,CACHE once;
    class MM,GI,Q,GB every;
    class SMP,CNT hot;
```

图里三种颜色对应三种节奏：

- 灰色环节在训练开始前或启动时只做一次，其产物（`.bin`/`.idx`、索引缓存）是所有 rank 共享的只读文件。
- 蓝色环节每步都在跑。
- 黄色的两处是同一个整数的生产者与消费者——数据位置进 checkpoint、恢复、跳过 batch，改的都只是它。

### 1. 离线 tokenize 还是在线

| 维度 | 离线（预处理成 token id 的二进制文件） | 在线（训练时从文本 tokenize） |
|---|---|---|
| CPU | 一次性成本；训练时 DataLoader 几乎不占 CPU | 每步都要 tokenize，几十万 token/s/核（按 25 万算，64 核约 1600 万 token/s）；worker 数与 NCCL proxy 线程争 CPU |
| 存储 | token id 通常 2–4 字节/token，比文本小 | 原始文本，大 2–4 倍 |
| 可复现 | token 序列固定；tokenizer 版本变化必须重新预处理 | tokenizer 库版本 / 正则实现的差异会改变 token 序列 |
| 灵活性 | 改 tokenizer、改 EOD 策略要重跑预处理 | 随时换 |
| 随机访问 | .idx 给出每个文档的字节偏移，O(1) 取任意文档 | 迭代器式，只能顺序读 |
| 适用 | 预训练（数据固定、跑几周、要精确回放） | 实验、SFT、数据频繁变化 |

Table: 离线 tokenize 与在线 tokenize 的对照

千卡预训练几乎都是离线。Megatron 的 `tools/preprocess_data.py`：输入 JSONL，`--json-keys` 指定字段，`--tokenizer-type` 与 `--workers` 并行 tokenize，`--append-eod` 在每个文档末尾加 EOD token，`--partitions` 把大文件切成多份并行处理后由 `IndexedDatasetBuilder.add_index()` 合并；`tools/merge_datasets.py` 合并多个已有的 .bin/.idx。`tools/preprocess_data_fast.py` 是同一件事的快速版本。

torchtitan 默认在线：`torchtitan/components/data/text_datasets.py` 的 `TextProcessor` 对每篇文档调 `tokenizer.encode()`，内建的 `c4` 配置用 `HuggingFaceStreamingSource` 直接从 Hub 流式读——这是研究与验证配置的选择，不是千卡预训练的。要用离线 token，就写一个能按下标取数的 source：`components/data/README.md` 里有一个读预先 tokenize 好的 memmap 文件的例子，接上之后，打乱、混合、打包、恢复都用框架自带的。

### 2. `.bin` / `.idx`：IndexedDataset

`megatron/core/datasets/indexed_dataset.py` 定义了格式。`.bin` 是所有文档的 token id 首尾相接的裸字节；`.idx` 由 `_IndexWriter.write(sequence_lengths, sequence_modes, document_indices)` 写出：

| 字段 | 类型 / 大小 | 含义 |
|---|---|---|
| magic | 9 字节 `"MMIDIDX\x00\x00"` | `_INDEX_HEADER` |
| version | u64 | 版本 = 1 |
| dtype 代码 | u8 | `DType.code_from_dtype`：1 u8 · 2 i8 · 3 i16 · 4 i32 · 5 i64 · 6 f32 · 7 f64 · 8 u16 |
| sequence_count | u64 | 序列（文档）数 |
| document_count | u64 | 文档边界数 |
| sequence_lengths | i32[seq] | 每个序列的 token 数 |
| sequence_pointers | i64[seq] | 每个序列在 .bin 里的字节偏移（`_sequence_pointers` 由长度累加得出） |
| document_indices | i64[doc] | 文档边界（多模态时一个文档含多个序列；文本时 = 0..seq） |
| sequence_modes | i8[seq] | 可选，多模态才有 |

Table: .idx 文件的布局（小端，按文件顺序）

`DType.optimal_dtype(vocab_size)`：词表 < 65500 用 `uint16`（2 字节/token），否则 `int32`（4 字节）——Llama 3 的 128256 词表落在 int32，这是 `preprocess_data.py` 里 `IndexedDatasetBuilder(bin_path, dtype=DType.optimal_dtype(tokenizer.vocab_size))` 自动决定的。`GPTDatasetConfig.__post_init__` 用同一规则算出 `token_dtype_code`（4 或 8），供 `--per-dataset-sequences-path` 的快速路径使用。

读的一侧：`IndexedDataset(path_prefix, multimodal, mmap, object_storage_config, ...)` 的 `initialize()` 建一个 `_IndexReader` 读 `.idx` 全部进内存（几十 GB 的 .bin 对应的 .idx 通常几百 MB），再按配置选 `_BinReader`：`_MMapBinReader`（默认，`numpy.memmap` 整个 .bin，靠页缓存）、`_FileBinReader`（`--no-mmap-bin-files`，每次 `pread`，内存占用可控）、`_S3BinReader` / `_MultiStorageClientBinReader`（对象存储，见第七章）。`get(idx, offset, length)` 用 `sequence_pointers[idx] + offset × itemsize` 定位、读 `length` 个元素——**任何文档的任何片段都是 O(1) 随机访问**，这是打包与回放的基础。

### 3. GPTDataset 的三个索引与缓存

`megatron/core/datasets/gpt_dataset.py` 的 `GPTDataset` 把"文档的集合"变成"定长样本的序列"。它不复制任何 token，只造三个 numpy 数组（`_build_document_sample_shuffle_indices()`）：

| 数组 | 形状 / dtype | 含义 |
|---|---|---|
| document_index | 1-D int32 | 文档 id 的序列。[0..D) 重复 num_epochs 份，再放在一起打乱（_build_document_index） |
| sample_index | 2-D int32（文档数超过 2³¹ 时 int64） | (num_samples + 1) × 2：第 i 个样本从 document_index[sample_index[i,0]] 的第 sample_index[i,1] 个 token 开始， 到 sample_index[i+1] 结束——样本是文档流上连续的 s+1 个 token，可以跨文档（helpers.cpp build_sample_idx） |
| shuffle_index | 1-D | [0..num_samples) 的随机排列（_build_shuffle_index）；若最后一个 epoch 不完整则分两段各自 shuffle |

Table: GPTDataset 的三个索引数组

`__getitem__(idx)` → `_query_document_sample_shuffle_indices(idx)`：`idx = shuffle_index[idx]`，查 `sample_index[idx]` 与 `sample_index[idx+1]` 得到起止文档与偏移，对跨越的每个文档调 `dataset.get(document_index[i], offset, length)`，拼接，不足则 pad。然后 `_get_ltor_masks_and_position_ids()` 造 loss mask、position ids 与（可选的）attention mask。

三次查表把一个样本号一路映射到 `.bin` 里的字节区间，中间不复制任何 token（下图取 $$s = 8$$，一个样本是 9 个 token，跨了两个文档）：

![GPTDataset.__getitem__(idx)：三次查表，零拷贝](/img/in-post/training-stability-and-data-pipeline-getitem-three-lookups.svg)

第四章的"反查坏 batch"就是把这条链倒着走：`consumed_train_samples` 加 rank 的切片位置给出 `idx`，三次查表后拿到文档 id，去 `.bin` 里看那几个文档是什么。

**说明**：

**1、确定性。** 三个索引全部由 `numpy.random.RandomState(config.random_seed)` 生成（`--seed`），给定 seed、数据集、`sequence_length`、`num_samples`，索引是确定的。这是"数据顺序可回放"的第一层保证。

**2、缓存。** 索引写到 `path_to_cache`（`--data-cache-path`，缺省是 `.bin` 同目录下的 `cache/GPTDataset_indices/`），文件名带 `unique_description_hash`——数据集路径、split、seed、序列长、样本数等全部配置的哈希，任何一项变了就重新构建。只有 rank 0 构建（`torch.distributed.get_rank() == 0`），其余 rank 等待后 `numpy.load(mmap_mode="r")`。

**缓存目录是 checkpoint 的伴生物。** 恢复训练时若缓存被删，会重建出同样的索引（seed 相同）；但若有人改了数据集——哪怕只是重新预处理了同一份数据、文档顺序变了——`document_index` 就变了，`consumed_train_samples` 指向的是**另一批**样本，训练会"看起来正常地"继续，而实际上数据顺序已经断裂。`--dataloader-fast-cache-load` 与 `--dataloader-defer-npy-index-mmap` 是千卡启动优化：跳过存在性检查、延迟 mmap 到第一次访问。

**3、epoch 的处理。** `num_samples` 由 `train_iters × global_batch_size`（或 `train_samples`）决定，可能超过一个 epoch。`_get_num_epochs()` 算出需要几个 epoch，`_build_document_index()` 把 `[0..D)` 重复这么多份，**放在一起打乱**。所以多 epoch 时没有「第一遍看完再看第二遍」的保证：同一篇文档的两次出现可能挨得很近。

例外只有最后一个 epoch。它若用到的样本不足一个 epoch 的 80%（`threshold = 0.80`），就取 `separate_final_epoch = True`：前面的 epoch 一起打乱，最后一个单独打乱、接在末尾。若不分开，最后只需要一小部分样本，却把整整一遍文档混进前面，各篇文档的出现次数就不均匀了。

**例子**：15T token 的预训练，$$s = 8192$$，平均每篇 1000 token，拆成 10 个来源。每个来源 1.5T token，文档数 $$D \approx 1.5 \times 10^9$$，样本数 $$\approx 1.8 \times 10^8$$：

| 文件 | 每个来源 | 10 个来源 |
|---|---:|---:|
| `document_index`（int32） | 6 GB | 60 GB |
| `sample_index`（2 × int32） | 1.5 GB | 15 GB |
| `shuffle_index`（uint32） | 0.7 GB | 7 GB |
| `.idx` 里的 `sequence_pointers`（int64）与 `sequence_lengths`（int32） | 18 GB | 180 GB |

Table: 15T token 分成 10 个来源时各索引的大小（推算）

拆来源不只是为了按比例混合：`document_index` 固定存成 int32，一个来源的文档数必须小于 $$2^{31}$$（约 21 亿篇），15T 的 150 亿篇放不进一个来源。

这些文件是**每个 rank 都要打开**的。它们靠 `numpy.load(mmap_mode="r")` 与 `memmap` 只把访问到的页读进来，所以实际驻留远小于文件大小；但构建它们是 rank 0 上的单机任务（`helpers.cpp` 的 C++ 循环），15T 规模下要几十分钟到几小时。这就是为什么有 `--per-dataset-sequences-path`（`tools/build_sequences_per_dataset.py` 预先统计每个数据集的序列数与文档数，让 `__len__` 不必打开 `.idx`）、`--dataloader-fast-cache-load` 与 `--dataloader-defer-npy-index-mmap`：千卡任务的启动时间里，数据集构建往往是最大的一项，而每次故障重启都要再付一次。

### 4. 混合与多阶段

多来源按权重采样由两层实现。`BlendedMegatronDatasetBuilder`（`blended_megatron_dataset_builder.py`）读 `BlendedMegatronDatasetConfig.blend`（`--data-path w1 p1 w2 p2 ...`；不给权重则按各数据集的大小推）或 `blend_per_split`（`--train-data-path` / `--valid-data-path` / `--test-data-path` 各自独立的混合），为每个来源建一个 `GPTDataset`，样本数按 `_get_size_per_split_per_dataset(normalized_weights, target_size, surplus)` 分配——`surplus` 默认 0.005（`--mid-level-dataset-surplus`），多建 0.5% 的样本以吸收采样时的取整误差。然后 `BlendedDataset(datasets, weights, size, config)`（`blended_dataset.py`）造两个索引：`dataset_index[i]`（第 i 个样本来自哪个数据集，int16）与 `dataset_sample_index[i]`（在该数据集内的第几个样本），由 `helpers.cpp` 的 `build_blending_indices()` 生成——一个贪心算法：每一步选"当前实际比例落后于目标比例最多"的数据集，误差始终在一个样本以内，不是随机采样。这两个索引同样进 `path_to_cache`。`--data-path` 只给前缀不给权重时走 `build_exhaustive_blending_indices()`：每个数据集精确取完所有样本。

`build_blending_indices()` 逐个样本选来源：第 i 个样本（i 从 0 起）对每个数据集算差值「权重 × max(i, 1) − 已取样本数」，取差值最大的数据集（同样大取编号小的），把它在该数据集里的序号记进 `dataset_sample_index`，再把它的已取数加 1。

{% include anim.html name="training-stability-and-data-pipeline-blend-steps" title="按权重混合的贪心选法的逐步演示（缩小为 3 个数据集、10 个样本）" %}

**多阶段**（不同训练阶段用不同的混合比例，例如 Llama 3 的 annealing 阶段提高高质量数据的比例）由 `--phase-transition-iterations t1,t2,...` 实现：`training.py` 的 `calculate_train_valid_test_num_samples()` 按当前 `iteration` 落在哪个阶段计算该阶段的 `train_samples`，`build_train_valid_test_data_loaders()` 把 `consumed_train_samples_in_current_phase` 设成 `(iteration − last_transition) × global_batch_size`——即**每个阶段的数据集从零开始计数**；到达阶段边界时训练保存 checkpoint 并退出（`should_exit` 路径里 `iteration in args.phase_transition_iterations`），由外层脚本换 `--data-path` 重启。`checkpointing.py` 的 `check_checkpoint_args()` 在多阶段下要求 `global_batch_size` 不变（阶段边界按 iteration 换算 sample 依赖它）。**混合比例本身不进 checkpoint**——它在启动参数里；这意味着"恢复时传了不同的 `--data-path`"不会报错，只会悄悄换数据。把启动参数进版本控制（《千卡配置实战》的[「配置纪律」](/thousand-gpu-configuration-and-mfu-tuning.html#八配置纪律)）是唯一的保护。

torchtitan 的对应物是 `torchtitan/components/data/dataset.py` 的 `DatasetMixConfig`：给一组数据集和权重，由 Grain 的 mix 交错。它也是**确定性**的，不掷骰子：第 $$k$$ 个元素来自哪个来源、是那个来源里的第几个，是 $$k$$ 与权重的纯函数。两点要留意：

- **权重按什么计，看混合放在哪一层。** 先混文档再打包，权重计的是文档篇数；长文档多的来源会占到更多 token。先各自打包成定长行再混，权重计的才是 token。
- **权重不进 checkpoint，恢复时也不校验**，和 Megatron 一样靠配置管理兜底。

DeepSpeed 没有混合的实现。

### 5. 打包与 cu_seqlens

预训练的"打包"在 Megatron 里是隐式的：`GPTDataset` 的样本是文档流上连续的 $$s+1$$ 个 token，天然跨文档，EOD token 是边界。要不要让注意力跨文档，由两个开关决定：`--reset-attention-mask` 让 `_get_ltor_masks_and_position_ids()` 把 EOD 之后的 token 对 EOD 之前的 token 的注意力置零（块对角 mask），`--reset-position-ids` 让每个文档的 position 从 0 重新数。默认两者都关（跨文档注意力，Llama 2 之前的常规做法）；Llama 3 论文说明他们在预训练中使用了文档内注意力，长上下文阶段尤其重要。

用上一节那个跨文档的样本（取其前 $$s = 8$$ 个 token 作输入）画出两种设置下的 attention mask 与 position ids，以及同一布局在显式打包与 torchtitan 里的编码：

![两种设置下的 attention mask 与 position ids](/img/in-post/training-stability-and-data-pipeline-attention-mask-position-ids.svg)

同一布局在另外两种编码里：

- 显式打包（thd，`micro_batch_size = 1`）：`cu_seqlens = [0, 5, 8]`；段 0 = 位置 `[0,5)`，doc 12 的尾；段 1 = 位置 `[5,8)`，doc 3 的头。
- torchtitan：`positions = [0,1,2,3,4,0,1,2]`；`positions == 0` 处即段起点，cumsum 得文档 id → FlexAttention 块对角 mask。

右侧的块对角 mask 就是 `reset_attention_mask` 的效果：`u0` 之后的 token 看不到 EOD 及其之前的任何 token；左侧默认设置下 `u0` 能看到整段 doc 12，模型要自己学会"EOD 之前的内容与后面无关"。

显式的打包——变长序列拼成一条、注意力 kernel 按 `cu_seqlens` 分段——走 `megatron/core/packed_seq_params.py` 的 `PackedSeqParams(qkv_format="thd", cu_seqlens_q, cu_seqlens_kv, cu_seqlens_q_padded, cu_seqlens_kv_padded, max_seqlen_q, max_seqlen_kv, ...)`，传给 TE 的 fused attention 与 RoPE kernel；`thd` 格式（token-major，没有 batch 维）让一个 micro-batch 就是一条打包序列，这就是[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)说"sequence packing 要求 `micro_batch_size = 1`"的原因。造 `cu_seqlens` 的是 SFT 路径：`megatron/training/datasets/sft_dataset.py` 的 `SFTDataset.__getitem__()` 贪心地把对话塞进 `pack_length`，记录每条的累计长度到 `cu_seqlens`，CP 开启时把每条 pad 到 `2 × cp_size` 的倍数（CP 的负载均衡切分要求）；`pretrain_gpt.py` 的 `get_batch()` 拿到 `cu_seqlens` 与 `cu_seqlens_padded` 后构造 `PackedSeqParams`，并调 `update_seqlen_stats_from_cu_seqlens()` 让 FLOPs 计算按真实长度而不是 pad 后长度算——打包后 MFU 的分子要用真实 token 数。

打包省多少（`10_stab_toys.py packing`）：

![padding 与 packing 的利用率对照](/img/in-post/training-stability-packing-vs-padding.svg)

```text
12 条序列（长尾分布，seed=0），容量 4096：
[1758, 924, 628, 507, 469, 451, 417, 379, 378, 166, 124, 73]
pad-to-max(1758)：占用 21096 token 位，利用率 29.7%
贪心打包 2 行：占用 8192 token 位，利用率 76.6%
行 0 的 cu_seqlens = [0, 1758, 2682, 3310, 3817, 3983, 4056]
```

torchtitan 的打包在 `torchtitan/components/data/packing.py`，有两种：

- **`ConcatThenSplitPackingConfig`**：文档首尾相接，按行长切开，一篇放不下就接到下一行。预训练用它，一格不浪费。
- **`FirstFitPackingConfig`**：同时开着几行（`num_packing_bins`，默认 8），每条样本放进第一个装得下的，不切断样本，适合对话这类要保持完整的数据。

两种都输出 `positions`，每个文档从 0 开始。`torchtitan/models/common/attention/attention.py` 的 `get_document_mask_mod(positions)` 用 `positions == 0` 识别文档起点、`cumsum` 得到文档 id、生成 FlexAttention 的块对角 mask；`create_varlen_metadata_for_document(positions)` 从同一信号造 `cu_seqlens` 给 varlen attention。**文档边界信息藏在 position ids 里而不是单独的字段**，所以位置错了，文档 mask 就错了。

### 6. DeepSpeed 的 `data_pipeline/`

`deepspeed/runtime/data_pipeline/` 里有三样东西，都属于"数据效率"而不是"数据加载"：

**1、课程学习**（`curriculum_scheduler.py` 的 `CurriculumScheduler`，`data_sampling/data_sampler.py` 的 `DeepSpeedDataSampler`）：按 `difficulty`（例如序列长度、词频）给样本分簇，训练时按 `fixed_linear` / `fixed_root` / `fixed_discrete` / `custom` 调度逐步放开难度。分簇所需的指标由 `data_analyzer.py` 的 `DataAnalyzer` / `DistributedDataAnalyzer` 离线算出，写成 `index_to_sample` / `index_to_metric` 文件。

这是 DeepSpeed 里**唯一带 `state_dict()` 的采样器**：保存 `consumed_samples`、`curriculum_step`、`current_difficulties`、`data_cluster_current_position`，以及 numpy 全局的和采样器自己的随机数状态（`np_rng_state`、`sampler_rng_state`），`engine.py` 在 `curriculum_learning_enabled()` 时把它以 `data_sampler` 键存进 checkpoint。0.20.2 之前的 checkpoint 没有后一项，加载时会给一条警告：恢复后抽到的样本与不中断地跑不一样。配置写在 `data_efficiency.data_sampling.curriculum_learning` 下；写成顶层的 `curriculum_learning` 会直接报错。

**2、动态 batch**（`data_sampling/variable_batch_size_and_lr.py`）：`batch_by_seqlens()` 按 `max_tokens` 把变长样本组成 token 数近似相等的 micro-batch，`VariableBatchSizeLR` 按 batch 大小缩放 LR。

**3、随机层 token 丢弃**（`data_routing/basic_layer.py` 的 `RandomLayerTokenDrop`）：Random-LTD，训练时随机丢一部分 token 不过某些层。

`deepspeed_io()` 在 `curriculum_learning_enabled()` 时把这些配置传给 `DeepSpeedDataLoader`；否则 DeepSpeed 的数据加载就是普通的 `torch.utils.data.DataLoader` 加 `DistributedSampler`（eval 路径）或用户传入的 sampler——**普通路径下 DeepSpeed 不保存任何数据位置**，恢复后从哪里继续是用户的责任。

## 七、数据管线（下）：加载与恢复

### 1. 流式读取

"流式"有两层意思：数据不在本地盘上（对象存储），或者数据不是预先索引好的文件（HF datasets 的 `streaming=True`）。

**Megatron 的对象存储路径。** `--data-path` 给 `s3://…` 或 `msc://…`，再给 `--object-storage-cache-path`：`.idx` 整个下载到本地缓存，`.bin` 按需读。**随机访问语义不变**：sample / shuffle 索引照常工作，只是 `get()` 从读页缓存变成了发范围请求。按前缀选两种读取器：

| 前缀 | 读取器 | 一次 `get()` 取多少 |
|---|---|---|
| `s3://` | `_S3BinReader` | 内存里只缓存一块。要的字节不在缓存里，就取回包含它的**一整块**（`bin_chunk_nbytes`，默认 256 MiB），替换旧缓存 |
| `msc://` | `_MultiStorageClientBinReader`（NVIDIA Multi-Storage Client） | 只取要的那段字节 |

Table: Megatron 从对象存储读 .bin 的两种读取器

源码注释解释了 256 MiB 的取法：块太小，每次 `read()` 都发请求，固定延迟占主导；块太大，一次请求阻塞太久。这个权衡的前提是**顺序读**，下一次要的字节多半还在这一块里。`GPTDataset` 恰好不是：一个样本由多篇文档拼成，这几篇在 `document_index` 里相邻，在 `.bin` 里却被打乱到各处，`__getitem__()` 对每一篇各调一次 `get()`。

![一个样本里的每篇文档各取一整块 256 MiB](/img/in-post/training-stability-and-data-pipeline-read-amplification.svg)

**例子**：64 张 H100 训练 8B 模型，MFU 取 40%（假设），语料是平均每篇 771 token 的网页，每 token 4 字节。

| 量 | 算式 | 结果 |
|---|---|---:|
| 训练吞吐 | $$64 \times 989 \times 10^{12} \times 40\% \div (6 \times 8 \times 10^9)$$ | 约 52.7 万 token/s |
| 每秒样本数 | $$527{,}467 \div 8192$$ | 64.4 个 |
| 真正需要的带宽 | $$527{,}467 \times 4$$ 字节 | 2.1 MB/s |
| 每个样本跨几篇 | $$8193 \div 771 + 1$$ | 约 11.6 篇 |
| 每秒读请求 | $$64.4 \times 11.6$$ | 约 749 次 |
| 256 MiB 一块时实际读的带宽 | $$749 \times 256$$ MiB | 187 GiB/s，需要量的约 9.5 万倍 |
| 1 MiB 一块 | $$749 \times 1$$ MiB | 749 MiB/s，372 倍 |
| 64 KiB 一块 | $$749 \times 64$$ KiB | 47 MiB/s，23 倍 |

Table: 对象存储上的读放大（读源码推算，没有在集群上测过）

一个约 32 KiB 的样本要取回约 2.9 GiB。块调小，请求数不变，浪费的字节变少。处置有三种：

- **先把 `.bin` 拷到本地 NVMe 或并行文件系统**，走默认的 mmap，没有这个问题。
- **走 `msc://`**，按精确字节范围读。
- **把块调小**。0.21.0 的命令行和 `GPTDatasetConfig` 都没有暴露 `bin_chunk_nbytes`，要改 `GPTDataset.build_low_level_dataset()` 里构造 `ObjectStorageConfig` 的那一行。

**torchtitan 的读取路径。** `GrainDataLoader`（`torchtitan/components/data/loader.py`）把一串 Grain 数据集接起来：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：torchtitan v0.5.0 的数据链：source 到 microbatch，每个 DP rank 各有一条
flowchart TB
    SRC["<b>source（sources.py）</b><br/>• 能按下标取：本地 JSONL、HF 随机读<br/>• 只能顺序读：HF streaming"]
    DS["<b>SingleDatasetConfig（dataset.py）</b><br/>• 过滤 → tokenize → 再过滤<br/>• 打乱、取本 DP rank 的切片、repeat"]
    MIX["<b>DatasetMixConfig（dataset.py，可选）</b><br/>按权重确定性交错"]
    PK["<b>packing.py</b><br/>拼成定长行，每个 rank 各拼各的"]
    BT["<b>collator</b><br/>若干行合成一个 microbatch，pin memory"]
    Q["<b>ThreadPrefetchIterDataset</b><br/>后台线程，默认预取 2 个 microbatch"]
    TR["Trainer.microbatch_generator()"]
    SRC --> DS --> MIX --> PK --> BT --> Q --> TR
    classDef io fill:#deebf7,stroke:#2e75b6;
    classDef cpu fill:#fff2cc,stroke:#bf9000;
    class SRC,DS io;
    class MIX,PK,BT,Q cpu;
```

**混合、打包都在 DP 切片之后，由各 rank 自己做**；过滤也不改变切片的大小：被滤掉的行只留一个 `None` 占位，每个 rank 分到的下标数几乎相同，有效的行数却不同。这个顺序决定了下面两件事：为什么换不了 DP 数，为什么多 rank 时必须 repeat。两类 source 的切法和打乱方式不同：

- **能按下标取的**：先过滤和处理（都是取到那一行时才做），再全局打乱一次，每个 rank 取连续的一段；每过一个 epoch 用 `seed + epoch` 重新打乱。
- **只能顺序读的**：用 HF 的 `split_dataset_by_node()` 按 rank 切分，再在一个窗口里打乱（`streaming_shuffle_buffer_size`，默认 1000 行），是近似的打乱。

> [!NOTE] 多个 DP rank 时为什么必须循环读数据
>
> `dp_world_size > 1` 且 `repeat=False` 时，`GrainDataLoader` 构造时就抛 `ValueError`。切片时各 rank 分到的文档数几乎相同，可是过滤掉几篇、每篇多长各不相同，打包之后的行数就不同。
>
> 假设 rank 0 拼出 100 行、rank 1 拼出 98 行。第 99 步 rank 1 没有数据、退出循环，rank 0 还在等它做梯度 all-reduce，训练卡死。所以多 rank 时数据一律循环，训练到第几步由 `Trainer` 的步数决定。

**另一种做法**：MosaicML 的 StreamingDataset 把数据预先切成固定大小的 shard（MDS 格式，带索引），本地缓存按需下载，`state_dict()` 记录样本级位置，并且**支持恢复时改变 world size**（按样本 id 重新分配）——它的设计目标就是"弹性 + 精确恢复"。

### 2. 可恢复的三条要求

恢复后的数据流要与不中断的运行**逐样本相同**。拆成三条：

| 要求 | 含义 |
|---|---|
| ① 精确位置 | 恢复后第一个 batch 是中断前最后一个已完成 step 的下一个 batch；不多不少 |
| ② 不重不漏 | 中断时加载器已预取但训练未消费的 batch 不能丢（漏），也不能被算作已消费（重） |
| ③ 多 rank 一致 | 所有 DP rank 恢复到同一个 step 的位置；TP/PP/CP 组内各 rank 看到同一份数据 |

Table: 数据流可恢复的三条要求

第 ② 条最容易被忽略：`torch.utils.data.DataLoader` 有 `prefetch_factor × num_workers` 个 batch 在飞，进程被 kill 时它们就没了。所以位置按"dataset 已产出的样本数"记会漏数据，按"训练已消费的样本数"记才安全。第 ③ 条在 PP 下有个细节：只有 PP 首尾 stage 真正读数据（Megatron 的 `get_batch()` 在中间 stage 返回 None），但 `consumed_train_samples` 在所有 rank 上都是同一个值。

### 3. Megatron：位置是一个整数

Megatron 的方案是最简单也最健壮的：**数据位置 = 训练已消费的样本数**，一个整数。在样本号的数轴上，三条要求、跳过、换 DP 都是对这一个数的操作：

![Megatron 的数据位置：样本号数轴上的一个整数](/img/in-post/training-stability-and-data-pipeline-data-position-number-line.svg)

| 操作 | 对这个整数做什么 | 结果 |
|---|---|---|
| 恢复 | sampler = `range(T·B, total)` 重新数 | 第一个 batch 仍是 +0..+7 → 满足 ① ② |
| 跳过 n | `consumed_train_samples += n·B`（`dummy_train_step` 逐个消费） | 位置变成 (T+n)·B |
| 换 DP | d = 8、mbs = 1 时切法变成 8 片各 1 个 | 样本全序不变，仍从 T·B 续 |

Table: 恢复、跳过、换 DP 都是对同一个整数的操作

**1、保存。** 计数器都在 `TrainState`（`megatron/training/state.py`）里：`iteration`、`consumed_train_samples`、`skipped_train_samples`、`consumed_valid_samples` 等。它实现了 `state_dict()` / `load_state_dict()`，以 `train_state_metadata` 键写进 checkpoint。

**不保存 DataLoader 或 sampler 的任何对象状态**：`maybe_save_dataloader_state()` 只对 Megatron Energon 多模态加载器生效，源码注释明确说内建的文本加载器"creates index files upfront"，不需要保存。

**2、恢复。** `load_checkpoint()` 把计数读回 `TrainState`（没有这个键的 checkpoint 从 `args` 里取），并让学习率调度器与 microbatch 数对齐到同一个 `consumed_train_samples`。然后 `build_train_valid_test_data_loaders()` → `build_pretraining_data_loader(dataset, consumed_samples)`（`megatron/training/datasets/data_samplers.py`）→ `MegatronPretrainingSampler(total_samples, consumed_samples, micro_batch_size, data_parallel_rank, data_parallel_size)`。

采样器的 `__iter__()` 就是 `for idx in range(self.consumed_samples, self.total_samples)`：每凑满 `micro_batch_size × data_parallel_size` 个连续的样本号，切出 `[dp_rank × mbs, (dp_rank + 1) × mbs)` 那一片给本 rank。位置、切分、顺序全部由这个整数与 DP 配置决定，而 `GPTDataset.__getitem__` 对同一个样本号在任何 rank、任何时刻返回同一批 token（第六章第 3 节的确定性索引）。

**3、三条要求怎么满足。**

- **① 精确位置**由 `consumed_train_samples` 在每步结束时（`train()` 里 `train_state.consumed_train_samples += iteration_sequences`）才增加来保证——checkpoint 保存在步末，记的是已完成的步。
- **② 不重不漏**：预取中的 batch 不影响这个计数，恢复后采样器从 `consumed` 重新数，自然把它们再产出一遍。
- **③ 多 rank 一致**：所有 rank 的 `TrainState` 计数相同。

**改变 DP 大小也能恢复。** `micro_batch_size × data_parallel_size` 的分块变了，但样本号的全序不变，只是分给各 rank 的方式变了。这是"位置是整数"相对于"位置是迭代器状态"的决定性优势，也是[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)重分片恢复在数据侧的对应物。

**4、代价。** `dataloader_type = 'single'` 意味着单遍顺序扫过 shuffle 后的样本序列，多 epoch 靠 `GPTDataset` 在索引里预先拼好多个 epoch。`'cyclic'` 用 `MegatronPretrainingRandomSampler`（按 `consumed_samples // total_samples` 算 epoch、在 epoch 内以 `data_sharding` 方式随机），位置仍是整数。`'external'` 把一切交给用户。

跳过 batch（第四章）在这套方案里就是让 `consumed_train_samples` 多加 $$n \times B$$——`dummy_train_step()` 做的正是这件事，只不过是通过真的迭代一次来"消费"。

> [!NOTE] Java 经验参照：消费位点
>
> 这正是 Kafka 消费者的位点（offset）模型：位点是分区里单调递增的序号，要在**处理完**之后才提交，拉进客户端缓冲区但还没处理的记录不能算提交（否则重启就漏），`seek()` 能把位点拨到任意值，消费者个数变化后位点依然有效——因为它索引的是分区自身的全序，而不是某个客户端的游标。`consumed_train_samples` 的四条性质与此一一对应。
>
> 不一样的是"那条日志"从哪来。Kafka 的分区是 broker 上一份不可变的、真实存在的记录序列，位点指向哪条就是哪条；Megatron 没有 broker，样本的全序是每个 rank 用同一个 seed 加同一份索引缓存**各自重建**出来的。所以多了一个 Kafka 没有的失效模式：数据集或 seed 被换掉之后，同一个整数指向的是另一批样本，而没有任何一方会报错。另外 DP 度变化不是一次 rebalance 协商，而是 `(整数, dp_rank, dp_size)` 的纯函数重新算一遍切片。

用一个最小 sampler 实测这套机制（`10_stab_toys.py resume`）：

![样本号数轴上的整数位置](/img/in-post/training-stability-resume-number-line.svg)

```text
(a) Megatron 式：位置 = 已消费样本整数
  total=96, mbs=2, dp=4, B=8，第 7 步后中断
  consumed_train_samples=56 → sampler range(56,96)
  恢复后第 1 个 batch = [56, 57, 58, 59, 60, 61, 62, 63]
  与不中断的第 7 步 batch [56, 57, 58, 59, 60, 61, 62, 63] 相同: True
```

### 4. torchtitan：位置是迭代器状态

torchtitan 的方案跟随 PyTorch 生态的 `Stateful` 协议（`torch/distributed/checkpoint/stateful.py`）：任何实现了 `state_dict()` / `load_state_dict()` 的对象都可以放进 DCP 的 state 字典。`Trainer` 把加载器以 `DATALOADER = "dataloader"` 键交给 checkpointer，与 `MODEL`、`OPTIMIZER`、`LR_SCHEDULER`、`train_state`（`{"step", "ntokens_seen"}`）一起保存。

**1、存了什么。** `GrainDataLoader.state_dict()` 只有三个键：

| 键 | 内容 |
|---|---|
| `version` | 状态格式的版本，目前是 1 |
| `dp_world_size` | 保存时的 DP 数（`dp_replicate × dp_shard`） |
| `dp_rank_{n}` | 本 rank 的 Grain 迭代器状态，逐层嵌套：叶子上读到本 rank 切片里的第几篇，混合走到第几个元素，打包时手上那篇文档用掉了多少 |

Table: GrainDataLoader 存进 checkpoint 的三个键

跨行没用完的 token **不存**，存的是「读这篇之前的位置」和「已经用掉多少」，恢复时重读那一篇再跳过去。下图是一个缩小的例子，跟着绿色的 d14 看：第 2 步结束时它用掉了 5 个 token，状态就是 `next_index 2, offset 5`。

![一个 DP rank 的迭代器状态：切片、打包后的行、预取队列与存下的状态](/img/in-post/training-stability-and-data-pipeline-iterator-state.svg)

**2、预取的数据怎么处理。** 不丢弃，也不保存，恢复后重做。后台线程每做好一个 microbatch，就把它和「交付它之后读到哪」的状态**一起**放进队列；训练取走这个 microbatch 时，这份状态才成为加载器的当前状态。图里第 3、4 步的行已经做好，但 `state_dict()` 返回的仍是第 2 步的状态，恢复后从第 3 步重新拼。所以预取多深、checkpoint 间隔多少，两者互不影响。

**3、恢复时校验什么。** `load_state_dict()` 查三项，任一项不对就抛 `ValueError`：

- `version` 是 1。
- `dp_world_size` 与当前的 DP 数相同。
- 有本 rank 的 `dp_rank_{n}` 键。

别的都**不查**：seed、混合权重、打包参数、tokenizer、数据源内容。README 要求恢复时这些都不变，但改了也不会报错，只会从一个对不上的位置继续。这和 Megatron 换 `--data-path` 是同一类风险。

**4、改 DP 数为什么直接报错。** 状态里的 `next_index` 是**本 rank 切片内**的下标，切片的边界由 DP 数决定。20 篇文档、DP = 2 时，rank 0 的切片有 10 篇，「读到下标 2」有明确含义；DP 变成 4，切片只剩 5 篇、起点也变了，同一个下标指向别的文档。打包又是每个 rank 各拼各的，手上那篇读了一半的文档也没法交给新的 rank。

Megatron 能换，是因为它的顺序正好相反：先拼好全局的样本序列，再按 rank 分；位置记的是全局序列上的整数。

**5、实测。** 用一个按上述规则写的纯 Python 小模型验证（`10_stab_toys.py resume` 的 (b)；它模仿的是规则，没有运行 Grain 本身）：

```text
(b) 迭代器状态式：每 rank 切片 → 打包 → 预取队列
  20 篇文档，dp=2，每行 8 个 token；rank 0 的切片 = [19, 5, 14, 4, 9, 13, 15, 18, 6, 12]
  各篇长度 = [7, 12, 6, 3, 7, 3, 7, 5, 10, 10]
  第 0 步的行 = d19[0:7] d5[0:1]
  第 1 步的行 = d5[1:9]
  第 2 步的行 = d5[9:12] d14[0:5]
  第 2 步后 state_dict = {'version': 1, 'dp_world_size': 2, 'dp_rank_0': {'next_index': 2, 'offset': 5}}
  此时后台已读到 {'next_index': 6, 'offset': 2}，队列里 2 行未交付
  恢复后第 1 行 = d14[5:6] d4[0:3] d9[0:4]
  恢复后 5 行与不中断相同: True
  若误存「后台读到哪」：恢复后第 1 行等于原来的第 5 步，漏掉 2 行
  换 seed 恢复：不报错，第 1 行 = d5[5:12] d2[0:1]，与原来相同: False
  换 DP 恢复：ValueError: DP 2 → 4：拒绝恢复
  若绕过校验、把下标 {0: 2, 1: 2} 照搬到 dp=4：没读过却被跳过 [7, 13, 15, 16]，读过又要再读 [1, 14]
```

最后一行就是那道校验挡住的后果：4 篇在这一遍里被漏掉，2 篇要重读，而训练照常进行。

**三条要求的满足方式**：

- **① 精确位置**：状态跟着交付给训练的 microbatch 走，checkpoint 在步末保存，记的就是已完成的步。
- **② 不重不漏**：队列里没交付的不计入状态，恢复后重新生成。
- **③ 多 rank 一致**：每个 DP rank 各存各的，所有 rank 在同一步保存，由 DCP 的集合语义保证；TP/PP/CP 同伴用同一个 `dp_rank`，读同样的行。

跳过 batch 没有「整数加 $$n$$」的捷径：只能加载之后对加载器迭代、丢弃。跳过 $$n$$ 步要丢 $$n \times$$ `gradient_accumulation_steps` $$\times$$ PP microbatch 数 个 microbatch。

### 5. DeepSpeed

上一章已说：只有课程学习的 `DeepSpeedDataSampler` 有状态并进 checkpoint（`data_sampler` 键，含 `consumed_samples` 与随机数状态）。普通路径下 `engine.save_checkpoint()` 存 `global_steps`、`skipped_steps`、`global_samples`（`engine.py` 的 `client_state` 之外的引擎状态），用户可以用 `global_samples` 自己实现 Megatron 式的整数位置——Megatron-DeepSpeed 就是这么做的。

三种方案放在一起，得到一份"可恢复数据加载器"的检查表，自己写加载器或评估第三方加载器时逐条对：

- 位置的定义是"训练已消费的样本数"，而不是"dataset 已产出的样本数"（预取中的 batch 不算已消费）
- 位置随 checkpoint 一起保存，且在同一个 step 边界上（步末计数、步末存盘）
- 给定位置，每个 DP rank 拿到的样本可以离线推算出来（用于反查坏 batch）；这要求 shuffle 由 seed 决定、索引可缓存
- 位置可以被人为设置到任意值（跳过 batch 只是加一个数），而不只是"恢复到保存时的位置"
- 改变 DP 大小后仍能从同一位置继续（样本全序与 rank 分配解耦）——Megatron 可以、torchtitan 不可以、StreamingDataset 可以
- 多 epoch 时打乱的顺序可重放（Megatron 预先把多个 epoch 拼好、一起打乱；torchtitan 每个 epoch 用 `seed + epoch` 重新打乱）
- 跨行没用完的那篇文档也能接上（torchtitan 存读它之前的位置加偏移，恢复时重读；Megatron 没有残余——样本边界预先算在 `sample_index` 里）
- 数据集本身有版本标识（Megatron 的 `unique_description_hash` / 数据文件的校验和），恢复时能发现数据被换过（torchtitan 不校验，要自己加）

### 6. 数据等待与 MFU：谁在等谁

《千卡配置实战》的[「MFU 损失的七项拆解」](/thousand-gpu-configuration-and-mfu-tuning.html#六mfu-损失的七项拆解)里，"数据等待"是 GPU 全空、CPU 线程停在 `DataLoader.__next__` 的那段空隙。反过来的情况——数据早就准备好、在队列里等 GPU——是健康状态，不需要处理。区分两者：

| 现象 | GPU 等数据 | 数据等 GPU（健康） |
|---|---|---|
| profiler 时间线 | step 边界处 GPU 空隙，CPU 在 __next__ 里阻塞 | step 边界处无空隙；__next__ 立即返回 |
| torchtitan time_metrics/data_loading(%) | > 1–2%，且随 step 时间抖动 | ≈ 0 |
| DataLoader 队列 | worker 的输出队列长期为空 | 队列长期满（prefetch_factor × num_workers 个 batch 就位） |
| CPU | worker 进程 100%，或被 NCCL proxy / 主进程挤占 | worker 大部分时间 sleep |
| 对象存储 | 请求延迟抖动直接映射到 step 时间 | 预取深度盖住了延迟 |

Table: GPU 等数据与数据等 GPU 的区分

torchtitan 的 `microbatch_generator()` 用 `time.perf_counter()` 包住 `next(data_iterator)`，累计到 `MetricsProcessor.data_loading_times`，写日志时算出 `data_loading(s)` 与 `data_loading(%)`——这是三个框架里唯一开箱即用的"数据等待"指标。Megatron 没有直接的等价物，但 `--timing-log-level 2` 时 `batch-generator` 计时器（`get_batch()` 外层）给出同样的信息；profiler 是通用手段。

出现等待时的处置顺序，按代价从低到高：

1. 确认 `pin_memory` 开着。Megatron 的 `DataloaderConfig.pin_memory` 默认 True；torchtitan 的 collator 在有加速器时自动 pin。
2. 加并行度。Megatron 的 `--num-workers` 从默认的 2 加到 4–8；torchtitan 没有 worker 进程，加的是 `read_options` 里的读线程数 `num_threads`。
3. 加深预取。Megatron 是每个 worker 的 `prefetch_factor`，torchtitan 是 `read_options.prefetch_buffer_size`（文档）与 `num_prefetch_microbatches`（默认 2）。
4. 查对象存储的读放大：看实际读流量是不是远大于训练需要的（第 1 节的算例）。
5. 最后才是把在线 tokenize 改成离线——它要重跑一遍预处理。

粗算一下：一张 H100 上 Llama 3 8B、$$s = 8192$$、$$b = 1$$，按 MFU 40% 一个 micro-batch 的前向反向约 1 s；DataLoader 只要能在这段时间里从任何地方读出 8192 个 token（int32 下 32 KB）就够了——本地 mmap 是微秒级，对象存储上一次几十 KiB 的范围请求是几十毫秒级，都远小于预算。**除了 256 MiB 整块读那种放大，数据等待几乎从不是带宽问题，而是并发与调度问题**：worker 太少、在线 tokenize 太慢、worker 与 NCCL proxy 线程争同一批核（《容错与弹性》的[「straggler：没有故障但有人拖慢所有人」](/fault-tolerance-and-elastic-training.html#八straggler没有故障但有人拖慢所有人)列的成因之一）。

## 八、train-ledger：记信号、校验数据回放、演练一次 spike 处置

### 1. 文件与分工

```text title="train-ledger/signals/ 与 data/ 目录"
train-ledger/
  ledger/               《训练任务的状态解剖》《并行策略全景》《容错与弹性》已给的账本
  sweep/  mfu_breakdown.py   《千卡配置实战》
  ckpt/                 《分布式 checkpoint》
  chaos/                《容错与弹性》
  signals/
    logger.py           每步信号 → JSONL；纯 PyTorch 循环直接调用，torchtitan 用 hook 接
    plot.py             读 JSONL，画 loss / grad norm / param norm / max logit 四联图并标出 spike
  data/
    replay_check.py     中断 + 恢复后各 rank 的样本 id 序列 == 不中断运行；构造坏 batch；演练回退 + 跳过
```

### 2. 每步信号：`signals/logger.py` 与 `plot.py`

`signals/logger.py` 只依赖标准库与 torch，一个进程一个文件，每步一行 JSON。它做三件框架通常不做的事：

1. 算 clip 前的 grad norm（用 `torch.nn.utils.get_total_norm`，与 torchtitan 同一函数）；
2. 算 param norm；
3. 从注意力模块的 hook 里取 logit 最大值。

```python title="signals/logger.py：每步数值信号写 JSONL"
# train-ledger/signals/logger.py
"""Per-step numerical signal logger -> JSONL.  One file per rank.

用法（纯 PyTorch 循环）：
    sig = SignalLogger("signals/rank0.jsonl", model, rank=0)
    sig.attach_attention_hooks(model, module_filter=lambda n, m: n.endswith("attention"))
    for step, batch in enumerate(loader):
        loss = model(batch).loss; loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)     # 返回 clip 前范数
        opt.step(); sched.step(); opt.zero_grad()
        sig.log(step, loss=loss.item(), grad_norm=gn.item(), lr=sched.get_last_lr()[0],
                consumed_samples=(step + 1) * global_batch, skipped=0, loss_scale=None)
"""
import json, math, time
import torch


class SignalLogger:
    def __init__(self, path, model, rank=0, flush_every=1):
        self.f = open(path, "a", buffering=1)
        self.model, self.rank, self.flush_every = model, rank, flush_every
        self._max_logit = torch.zeros((), device="cuda") if torch.cuda.is_available() else torch.zeros(())
        self._hooks = []

    # --- 注意力 logit 最大值：在 softmax 之前的 scores 上挂 hook ---------------------------------
    def attach_attention_hooks(self, model, module_filter):
        """module_filter(name, module) -> bool；被选中的模块需在 forward 返回值或属性里暴露 scores。
        这里演示最通用的一种：模块把 q、k 作为 forward 的前两个输入（(b, a, s, d)），hook 自己算 max(q·k^T/sqrt(d))。
        对 FlashAttention / TE fused attention 拿不到 scores，用 Megatron 的 log_max_attention_logit 代替。"""
        def pre_hook(mod, args):
            q, k = args[0], args[1]
            with torch.no_grad():
                s = torch.einsum("bahd,bakd->bahk", q[:, :, :512].float(), k[:, :, :512].float()) / math.sqrt(q.shape[-1])
                self._max_logit = torch.maximum(self._max_logit, s.amax())
        for name, m in model.named_modules():
            if module_filter(name, m):
                self._hooks.append(m.register_forward_pre_hook(pre_hook))

    # --- 参数范数与梯度里零的个数 ------------------------------------------------------------------
    @torch.no_grad()
    def param_norm(self):
        return torch.nn.utils.get_total_norm([p.detach() for p in self.model.parameters()], 2.0).item()

    @torch.no_grad()
    def num_zeros_in_grad(self):
        n = 0
        for p in self.model.parameters():
            if p.grad is not None:
                n += (p.grad.numel() - torch.count_nonzero(p.grad)).item()
        return n

    def log(self, step, *, loss, grad_norm, lr, consumed_samples, skipped=0, loss_scale=None, extra=None):
        rec = {
            "t": time.time(), "step": step, "rank": self.rank,
            "loss": loss, "grad_norm": grad_norm, "param_norm": self.param_norm(),
            "lr": lr, "loss_scale": loss_scale, "skipped": skipped,
            "num_zeros_in_grad": self.num_zeros_in_grad(),
            "max_attn_logit": float(self._max_logit) if self._hooks else None,
            "consumed_samples": consumed_samples,
        }
        if extra: rec.update(extra)
        self.f.write(json.dumps(rec) + "\n")
        self._max_logit.zero_()

    def close(self):
        for h in self._hooks: h.remove()
        self.f.close()
```

在 torchtitan v0.5.0 里要接两处，因为裁剪和更新都在 `Optim._update()` 里：

- **裁剪之后、更新之前**：算 `num_zeros_in_grad()`，更新之后梯度可能被清掉。`Optim.Config.gradient_clipper` 是可替换的配置，继承 `GradientClipper`、在 `clip_grad_norm_()` 里调完父类再数零，不用改框架源码。
- **写日志时**：继承 `MetricsProcessor`、重写 `log_async()`，把 `step`、`global_avg_loss`、`global_max_loss`、`grad_norm`、`extra_metrics["n_tokens_seen"]` 抄一份给 `SignalLogger`，再补 `param_norm()`。这几个值还是 GPU 上的张量，`.item()` 会让主机等 GPU；要避免，就先异步拷贝、下一步再写。

`signals/plot.py` 读一个或多个 rank 的 JSONL，画四联图，并用第五章的规则标出候选 spike。下面只留读数与找 spike 的部分；画图是 matplotlib 的四个子图（loss、clip 前 grad norm、param norm、max attention logit，共用 step 轴，每个候选 spike 画一条红色竖线，存成 `signals.png`），这里不贴：

```python title="signals/plot.py：按 grad norm 找候选 spike（节选）"
# train-ledger/signals/plot.py — python plot.py signals/rank0.jsonl [--spike-factor 3] [--window 50]
import argparse, json, statistics

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+"); ap.add_argument("--spike-factor", type=float, default=3.0)
ap.add_argument("--window", type=int, default=50)
a = ap.parse_args()

rows = [json.loads(l) for f in a.files for l in open(f)]
rows.sort(key=lambda r: (r["step"], r["rank"]))
steps = sorted({r["step"] for r in rows})
by = lambda k: [statistics.fmean(r[k] for r in rows if r["step"] == s and r[k] is not None) for s in steps]
loss, gn, pn, lg = by("loss"), by("grad_norm"), by("param_norm"), by("max_attn_logit") if rows[0].get("max_attn_logit") is not None else None

# spike 候选：grad norm 超过前 window 步中位数的 spike_factor 倍
spikes = []
for i in range(a.window, len(steps)):
    med = statistics.median(gn[i - a.window:i])
    if gn[i] > a.spike_factor * med:
        spikes.append(steps[i])

print(f"{len(spikes)} spike candidates: {spikes[:20]}{' ...' if len(spikes) > 20 else ''}")
```

用它做第二章第 7 节那张归因表：spike 前 param norm 的斜率有没有变（LR）、grad norm 有没有低平台（优化器状态）、max logit 有没有单调上升（logit 增长）、spike 步是否孤立（bf16 / 坏数据）。

### 3. 数据回放校验：`data/replay_check.py`

`data/replay_check.py` 三个子命令，都在 8 卡上用 `torchrun` 跑，只依赖 torch 与一个"能报告样本 id"的 dataset。样本 id 是什么由框架决定：Megatron 用 `GPTDataset` 的样本号（`shuffle_index` 之前的 idx，也就是 sampler 产出的整数）；torchtitan 用源文档的编号，要在自己的 processor 与 collator 里把它一路带到 microbatch 上；一行由几篇拼成就带几个，跨行的文档会在相邻两行各出现一次，所以查 rank 间重复之前先在 rank 内去重。核心校验只有一个：

```python title="data/replay_check.py：replay / resume / check"
# train-ledger/data/replay_check.py（核心部分）
"""
replay   跑 N 步，每步把本 rank 拿到的 sample_id 追加到 ids_uninterrupted_rank{r}.txt
resume   跑 K 步存 ckpt，kill 掉进程，从 ckpt 恢复再跑 N-K 步；两段的 sample_id 拼起来写 ids_resumed_rank{r}.txt
check    逐 rank 比较两份文件：长度相等、逐项相等；任一 rank 不等即失败，打印第一个分歧位置
"""
import sys, torch, torch.distributed as dist


def record_ids(loader, steps, path, id_key="sample_id"):
    with open(path, "a") as f:
        it = iter(loader)
        for _ in range(steps):
            batch = next(it)
            ids = batch[id_key].flatten().tolist()
            f.write(" ".join(map(str, ids)) + "\n")


def check(world_size, a="ids_uninterrupted", b="ids_resumed"):
    ok = True
    for r in range(world_size):
        x = open(f"{a}_rank{r}.txt").read().split(); y = open(f"{b}_rank{r}.txt").read().split()
        if x != y:
            ok = False
            k = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
            print(f"rank {r}: MISMATCH at sample #{k}: uninterrupted={x[k:k+3]} resumed={y[k:k+3]} (len {len(x)} vs {len(y)})")
    # 再查 rank 间：同一 step 的样本不应重复（DP 切片不相交）
    per_step = zip(*[open(f"{a}_rank{r}.txt").read().splitlines() for r in range(world_size)])
    for s, lines in enumerate(per_step):
        ids = [i for l in lines for i in set(l.split())]   # 先在 rank 内去重：跨行的文档会出现两次
        if len(ids) != len(set(ids)):
            ok = False; print(f"step {s}: duplicate sample ids across ranks")
    print("OK" if ok else "FAILED"); return ok
```

`resume` 子命令的中断要用 `kill -9`，不能用优雅退出——优雅退出可能让预取的 batch 交付出去，掩盖第七章第 2 节的第 ② 条问题。要验证的组合与按源码推出的预期：

| 框架 | 组合 | 预期 |
|---|---|---|
| Megatron | `--dataloader-type single`，配置不变 | 通过 |
| Megatron | 恢复时改 DP 数 | 逐 rank 比较不同，合起来的样本序列相同：位置是整数 |
| torchtitan | `num_prefetch_microbatches` 取 2 和 8，checkpoint 间隔任意 | 都通过：状态跟着交付走 |
| torchtitan | 恢复时改 seed、混合权重或打包参数 | 不报错，但 `check` **失败**：这些都不校验 |
| torchtitan | 恢复时改 DP 数 | 加载时被 `ValueError` 拒绝 |

Table: replay_check 要验证的组合与预期（按源码推出，没有实跑）

第四行最值得跑一遍：它是线上最容易发生、又没有任何报错的一种。

### 4. 坏 batch 与回退 + 跳过演练

用同一个脚本的第四个子命令 `inject`：在第 $$T$$ 步把某个 DP rank 的 batch 换成均匀随机的 token（模拟乱码：loss 接近 $$\ln V$$ 或更高，梯度大），或换成 8192 个同一 token（loss 很低，用来对照：它不会让 `global_max_loss` 跳）；用 `signals/` 记录，确认 grad norm 在第 $$T$$ 步跳起、`global_max_loss` 指向被注入的 rank；然后按第四章的流程：找到 $$T$$ 前最近的 checkpoint、Megatron 加 `--iterations-to-skip T`（或 torchtitan 手工丢弃一个 batch）重启，用 `replay_check` 确认恢复后的样本序列在 $$T$$ 处正好少了一个 global batch、其余完全一致，并且 spike 不再出现。做完这三样，读者手上有：一份能画出五种成因指纹的信号记录、一个能证明"数据顺序精确恢复"的校验器、以及一次完整的 spike 处置演练。

## 九、本文小结

### 1. 要点回顾

- **三种形态**：瞬时（坏 batch / bf16 偶发）· 可恢复（LR / 优化器状态）· 发散（logit 增长 / 精度链断裂）
- **五种成因**：LR：param norm 增速变快 · bf16：无前兆单步跳 · logit：max logit 单调升过 ~100 · 坏数据：可复现 · 优化器状态：grad norm 低平台后放大
- **预防**：全局范数裁剪（Megatron `clip_grads.py` 三函数、去重 shared 与 TP-duplicate、分布式优化器在 world 上归约、torchtitan `_NormPartial` 按 mesh 分组合并、加 PP all-reduce）· warmup（scheduler 进 ckpt）· QK-LayerNorm（`qk_layernorm` / `qk_clip`）· z-loss（torchtitan `z_loss_weight`；Megatron 只有 MoE 路由的）· WD 例外（Megatron 默认仅 1-D 与 bias）· 精度纪律七项 · fp16 loss scale
- **处理**：
  - PaLM 的做法：回退 ~100 步 + 跳过 200–500 batch。
  - 三个前提：ckpt 密度、数据可回放、能定位起点。
  - Megatron：`--iterations-to-skip` → `dummy_train_step`，consumed 与 skipped 同步加，`--result-rejected-tracker-filename` 加 `check_for_spiky_loss` 自动生成列表，但默认门槛是 10 倍，只抓极端值。
  - 代价约 150–250 步 / 次（均值约 200），20 次不到 0.5%——便宜的是处置，贵的是信号与基础设施。
- **信号**：loss avg/max · grad norm（clip 前）· param norm · LR · loss scale · skipped iters · num_zeros · max attention logit · consumed samples · data_loading% —— 每步记、记原始值、随 ckpt 留档、按 rank 可查
- **存储**：离线 tokenize → `.bin`/`.idx`（`_IndexWriter` 布局、`optimal_dtype` 选 u16 或 i32）· GPTDataset 三索引由 seed 确定、缓存带配置哈希、rank 0 构建
- **混合**：两家都是确定性的——Megatron 贪心 `build_blending_indices`，torchtitan `DatasetMixConfig` 按权重交错· surplus 0.5% · 多阶段 `--phase-transition-iterations` 每阶段从零计数、边界处存盘退出
- **打包**：隐式（连续流 + `reset_attention_mask/position_ids`）· 显式（`cu_seqlens` → PackedSeqParams thd，mbs=1）· torchtitan 两种打包（首尾相接切行、first-fit），用 `positions==0` 编码边界
- **恢复**：
  - Megatron：位置 = `consumed_train_samples` 整数，采样器从该处数，可换 DP。
  - torchtitan：`GrainDataLoader` 按 dp_rank 存迭代器状态，下标是本 rank 切片内的，换 DP 数直接报错；预取未交付的不计入，恢复后重做；seed、权重、tokenizer 变了不报错。
  - DeepSpeed：只有课程学习有状态。
- **等待**：GPU 等数据 vs 数据等 GPU，三个判据是 profiler 空隙 ∩ `__next__`、torchtitan 的 data_loading(%)、队列深度——几乎总是并发问题而不是带宽问题
- **读放大**：Megatron 从 `s3://` 读时每篇文档取一整块 256 MiB，本文算例里是需要量的约 9.5 万倍（推算）；拷到本地或走 `msc://` 就没有

### 2. 本篇涉及的源码位置

| 路径 | 关键符号 / 内容 |
|---|---|
| **Megatron Core 0.21.0** | |
| `megatron/core/optimizer/clip_grads.py` | get_grad_norm_fp32 / clip_grad_by_total_norm_fp32 / count_zeros_fp32 |
| `megatron/core/optimizer/optimizer.py` | MegatronOptimizer.get_grads_for_grad_norm / _filter_grads_for_norm / get_grad_stats_parallel_group / clip_grad_norm / count_zeros<br/>MixedPrecisionOptimizer.prepare_grads / step（返回 success、grad_norm、num_zeros_in_grad）<br/>Float16OptimizerWithFloat16Params（main_param）<br/>state_dict 里的 grad_scaler 键 |
| `megatron/core/optimizer/grad_scaler.py` | DynamicGradScaler（growth_factor / backoff_factor / growth_interval / hysteresis） |
| `megatron/core/optimizer/qk_clip.py` | clip_qk（log_max_only）<br/>current_max_attn_logits 的 DP MAX 归约 |
| `megatron/core/optimizer/__init__.py` | get_standard_config_overrides（1-D 与 bias 的 wd_mult=0、apply_wd_to_qk_layernorm、decoupled_lr） |
| `megatron/core/optimizer_param_scheduler.py` | OptimizerParamScheduler（lr_warmup_steps / lr_decay_style 含 WSD / state_dict） |
| `megatron/core/transformer/transformer_config.py` | qk_layernorm / qk_l2_norm / qk_clip / qk_clip_threshold / qk_clip_alpha<br/>log_max_attention_logit<br/>attention_softmax_in_fp32 / apply_query_key_layer_scaling<br/>moe_z_loss_coeff |
| `megatron/core/distributed/param_and_grad_buffer.py` | check_grads（每 bucket 范数的 NaN/Inf/10× 检查）<br/>DistributedDataParallelConfig.check_for_large_grads |
| `megatron/core/rerun_state_machine.py` | RerunStateMachine.validate_result / is_unexpectedly_large（num_samples 默认 100，max_values / large_value_counts）<br/>get_skipped_iterations_from_tracker_file<br/>state_dict / load_state_dict（ShardedObject，按 rank 分片，仅 torch_dist 格式）<br/>RerunMode / RerunDiagnostic |
| `megatron/training/config/resilience_config.py` | RerunStateMachineConfig（rerun_mode / check_for_nan_in_loss / check_for_spiky_loss / spiky_loss_factor） |
| `megatron/training/config/training_config.py` | TrainingConfig.iterations_to_skip<br/>LoggerConfig：log_params_norm / log_loss_scale_to_tensorboard / timing_log_level |
| `megatron/training/config/container.py` | 启动时读 tracker 文件，并进 iterations_to_skip |
| `megatron/training/losses.py` | _checked_loss（NaN / Inf / spiky loss 检查） |
| `megatron/training/state.py` | TrainState（iteration / consumed_train_samples / skipped_train_samples / consumed_valid_samples） |
| `megatron/training/training.py` | train_step（optimizer.step 的返回值、clip_qk、skipped_iter）<br/>training_log（TensorBoard 键名）<br/>train（iterations_to_skip → dummy_train_step；consumed / skipped_train_samples）<br/>dummy_train_step<br/>calculate_train_valid_test_num_samples / build_train_valid_test_data_loaders（phase_transition）<br/>update_seqlen_stats_from_cu_seqlens |
| `megatron/training/utils/common_utils.py` | calc_params_l2_norm / reduce_max_stat_across_model_parallel_group |
| `megatron/training/checkpointing.py` | generate_state_dict（args / iteration / opt_param_scheduler / rerun_state_machine / rng_state）<br/>load_checkpoint（train_state_metadata → TrainState）<br/>get_rng_state<br/>maybe_save_dataloader_state<br/>check_checkpoint_args |
| `megatron/training/datasets/data_samplers.py` | build_pretraining_data_loader（按 DataloaderConfig：num_workers=2、pin_memory、persistent_workers 默认开）<br/>MegatronPretrainingSampler（consumed_samples 起点、按 dp_rank 切片，自身无状态）<br/>MegatronPretrainingRandomSampler |
| `megatron/training/datasets/sft_dataset.py` | SFTDataset（贪心打包、cu_seqlens、CP pad） |
| `megatron/training/arguments.py` | --data-path / --train-data-path / --phase-transition-iterations / --data-cache-path / --num-workers<br/>--reset-attention-mask / --reset-position-ids<br/>--object-storage-cache-path / --mid-level-dataset-surplus<br/>--check-for-large-grads / --result-rejected-tracker-filename<br/>--clip-grad / --initial-loss-scale |
| `megatron/core/datasets/indexed_dataset.py` | DType.optimal_dtype<br/>_IndexWriter.write / _IndexReader<br/>_MMapBinReader / _FileBinReader / _S3BinReader（只缓存一块）/ _MultiStorageClientBinReader<br/>IndexedDataset.get<br/>`__getstate__` / `__setstate__` → initialize（每个 worker 自己重新打开 mmap）<br/>IndexedDatasetBuilder.add_document / add_index / finalize |
| `megatron/core/datasets/gpt_dataset.py` | GPTDatasetConfig<br/>GPTDataset.build_low_level_dataset（构造 ObjectStorageConfig）/ `_build_document_sample_shuffle_indices` / `_query_document_sample_shuffle_indices`<br/>`_build_document_index` / `_build_shuffle_index`<br/>`_get_ltor_masks_and_position_ids` |
| `megatron/core/datasets/blended_dataset.py` | BlendedDataset（dataset_index / dataset_sample_index） |
| `megatron/core/datasets/blended_megatron_dataset_builder.py` | BlendedMegatronDatasetBuilder；_get_size_per_split_per_dataset |
| `megatron/core/datasets/blended_megatron_dataset_config.py` | blend / blend_per_split / path_to_cache / mid_level_dataset_surplus |
| `megatron/core/datasets/helpers.cpp` | build_sample_idx / build_blending_indices / build_exhaustive_blending_indices |
| `megatron/core/datasets/object_storage_utils.py` | ObjectStorageConfig（path_to_idx_cache / bin_chunk_nbytes） |
| `megatron/core/packed_seq_params.py` | PackedSeqParams（qkv_format="thd" / cu_seqlens_* / *_padded） |
| `tools/preprocess_data.py`、`tools/preprocess_data_fast.py`、`tools/merge_datasets.py` | 离线 tokenize 与合并 |
| `pretrain_gpt.py` | get_batch → PackedSeqParams |
| **DeepSpeed 0.20.4** | |
| `deepspeed/runtime/zero/stage_1_and_2.py` | scaled_global_norm / get_grad_norm_direct / unscale_and_clip_grads<br/>has_overflow / _has_inf_or_nan |
| `deepspeed/runtime/engine.py` | skipped_steps<br/>get_global_grad_norm<br/>deepspeed_io<br/>save / load 的 data_sampler 键 |
| `deepspeed/runtime/data_pipeline/curriculum_scheduler.py` | CurriculumScheduler |
| `deepspeed/runtime/data_pipeline/data_sampling/data_sampler.py` | DeepSpeedDataSampler（state_dict / load_state_dict） |
| `deepspeed/runtime/data_pipeline/data_sampling/data_analyzer.py` | DataAnalyzer / DistributedDataAnalyzer |
| `deepspeed/runtime/data_pipeline/data_sampling/variable_batch_size_and_lr.py` | batch_by_seqlens / VariableBatchSizeLR |
| `deepspeed/runtime/data_pipeline/data_routing/basic_layer.py` | RandomLayerTokenDrop |
| `deepspeed/runtime/data_pipeline/constants.py` | CURRICULUM_LEARNING_* / DYNAMIC_BATCHING_* |
| **torchtitan v0.5.0** | |
| `torchtitan/components/data/loader.py` | GrainDataLoader（state_dict / load_state_dict 的三项校验、repeat 的检查、ThreadPrefetchIterDataset）<br/>DataloaderExhaustedError |
| `torchtitan/components/data/dataset.py` | SingleDatasetConfig（打乱、DP 切片、repeat、过滤）<br/>DatasetMixConfig / DatasetConcatConfig |
| `torchtitan/components/data/packing.py` | ConcatThenSplitPackingConfig / FirstFitPackingConfig |
| `torchtitan/components/data/sources.py`、`text_datasets.py` | IndexedJsonlSource / HuggingFaceRandomAccessSource / HuggingFaceStreamingSource<br/>TextProcessor / ChatProcessor |
| `torchtitan/components/data/README.md` | 自写预 tokenize source 的例子；恢复要求哪些配置不变 |
| `torchtitan/distributed/utils.py` | clip_grad_norm_（按 mesh 分组、DTensor full_tensor、pp_mesh all-reduce）<br/>dist_max_tensor / set_determinism |
| `torchtitan/components/optim/optim.py` | Optim（max_norm / gradient_clipper；裁剪 → 有限性检查 → 更新） |
| `torchtitan/components/optim/optimizer.py`、`lr_scheduler.py` | OptimizersContainer（按 pattern 分组）<br/>LRSchedulersContainer（warmup_steps / decay_type / decay_ratio / min_lr_factor） |
| `torchtitan/components/loss.py` | CrossEntropyLoss（z_loss_weight） |
| `torchtitan/trainer.py` | train_step（global_avg / max_loss → log_async）<br/>microbatch_generator（data_loading_times、DataloaderExhaustedError） |
| `torchtitan/observability/metrics.py` | MetricsProcessor.log_async / flush（全部指标键名） |
| `torchtitan/components/checkpointer/dcp.py`、`base.py` | DATALOADER / MODEL / OPTIMIZER / LR_SCHEDULER 键 |
| `torchtitan/models/common/attention/attention.py` | get_document_mask_mod / create_varlen_metadata_for_document<br/>qk_norm |
| **PyTorch v2.16.0** | |
| `torch/nn/utils/clip_grad.py` | get_total_norm / clip_grads_with_norm_ / clip_grad_norm_ |
| `torch/distributed/tensor/_ops/_math_ops.py` | _NormPartial |
| `torch/distributed/checkpoint/stateful.py` | Stateful 协议 |

Table: 本篇涉及的源码位置

train-ledger 的 `signals/` 与 `data/replay_check.py`：每步信号、数据回放校验与一次 spike 处置演练，见[第八章](#八train-ledger记信号校验数据回放演练一次-spike-处置)。

### 3. 回答核心问题

> 第 137,000 步 loss 从 2.1 跳到 4.8。是数据、学习率、还是数值精度？

看第 136,900 到 137,000 步的信号（下面的数字是演示用的假设，DP 取 128 路）：`param_norm` 的斜率没变、`max_attn_logit` 稳定在 40 以下，排除 LR 与 logit 增长；`grad_norm` 前面没有低平台，在第 136,999 步单步从 0.3 跳到 40。这一步的 `global_max_loss` 显示 DP rank 17 的本地 loss 是 11.2，其余 rank 都在 2.1 附近，全局平均只是 $$2.1 + (11.2 - 2.1)/128 \approx 2.17$$；第 137,000 步全部 rank 的 loss 都到了 4.8 上下：第 136,999 步那次更新把参数带偏了，所以平均 loss 晚一步才跳。嫌疑落在第 136,999 步 rank 17 的 batch。这一步用的样本从 $$(136{,}999 - 1) \times B$$ 开始（$$136{,}999 \times B$$ 是这一步结束后的 `consumed_train_samples`），加 rank 17 的切片位置反查 `shuffle_index → sample_index → document_index`，找到那几个文档：一段被当成文本切开的二进制数据，全是乱码 token，loss 11.2 接近 $$\ln V$$。处置：回退到第 136,900 步的 checkpoint，`--iterations-to-skip 136999`（或多跳几个），重启；`replay_check` 确认其余数据顺序不变；把那几个文档的特征加进数据过滤规则。`check_for_spiky_loss` 抓不到这一次：它的门槛是前 100 步最大 loss 的 10 倍，从头训练时约 118，4.8 和 11.2 都远远够不到。要让下一次更早被发现，靠的是第五章的 `grad_norm` 规则和 `global_max_loss` 告警。

> 需要哪些信号在事前就被记录下来，需要哪些状态能被精确回放？

信号是第五章那张表的每一行，每步一记；状态是 checkpoint 里的那六样东西，其中数据位置还要能被人为拨动。有了这两样，spike 从"一条曲线上的谜"变成"一个有 5 种已知指纹、3 个标准处置的事件"。

剩下的问题是运维的：这些信号怎么进面板、什么阈值该叫醒人、卡住了（不是跳了，是不动了）怎么查——

> **凌晨三点告警：step 时间从 12 秒变成 40 秒，没有报错。十分钟内你要判断是 straggler、数据、通信、还是硬件降频。你需要的每一个信号，在开训前有没有采集？**

## 十、自测

1. loss 单步从 2.1 跳到 4.8，下一步回到 2.1——最可能是哪两种成因？怎么区分？

   <details markdown="1"><summary>答案</summary>

   坏 batch 或 bf16 偶发数值问题（两者都无前兆、瞬时）；区分：seed 和数据顺序都不变，从 spike 前的 checkpoint 重跑，到那个 batch 时改用 fp32 算——loss 仍然异常就是坏数据，恢复正常就是数值问题。不能换 seed：seed 决定打乱顺序，换了以后同一个位置是另一批样本。

   </details>

2. grad norm 曲线在一个低平台待了几千步然后开始放大、loss 随后变坏——指向哪种成因？为什么 warmup 与 $$\beta_2$$ 相关？

   <details markdown="1"><summary>答案</summary>

   优化器状态：Adam 的 $$v$$ 在低梯度期变得很小，梯度一变大更新量 $$m/\sqrt{v}$$ 被放大；$$\beta_2 = 0.95$$ 让 $$v$$ 更快跟上，warmup 让初期 $$v$$ 先学到尺度。

   </details>

3. max attention logit 单调升过 100 意味着什么？两个开关各在哪？

   <details markdown="1"><summary>答案</summary>

   softmax 趋向 one-hot、梯度消失、随后发散——logit 增长型不稳定；QK-LayerNorm（Megatron `qk_layernorm`）在 Q、K 上归一化，或 `qk_clip` 裁剪；z-loss 防的是输出层 $$\log Z$$ 漂移（torchtitan 有 `z_loss_weight`，Megatron 只对 MoE 路由有）。

   </details>

4. Megatron 的 `--iterations-to-skip` 做什么？consumed samples 为什么要同步加？

   <details markdown="1"><summary>答案</summary>

   对指定 step 执行 `dummy_train_step`——只推进数据迭代器与计数、不做前向反向；consumed 与 skipped 同步加是为了恢复时的数据位置与学习率调度仍然对得上，被跳过的 batch 不会在后面重新出现。

   </details>

5. Megatron 从 checkpoint 恢复时怎么定位数据位置？换了 DP 度还能对上吗？torchtitan 呢？

   <details markdown="1"><summary>答案</summary>

   Megatron：位置 = `consumed_train_samples` 一个整数，sampler 从该处开始数，与 DP 度无关，可换；torchtitan：`GrainDataLoader` 存每个 dp_rank 的迭代器状态，里面的下标是本 rank 切片内的位置，DP 数一变切片就变，所以 `load_state_dict()` 比较 `dp_world_size`，不同就抛 `ValueError`。

   </details>

[^q0]: 先看 spike 的形态与前兆：瞬时（下一步就回来：坏 batch 或 bf16 偶发）、可恢复（几百步爬回：学习率或优化器状态）还是发散（一路上去：logit 增长或精度链断裂）。五种成因各有信号：**学习率**——param norm 增速在事前变快；**bf16 数值**——无前兆、单步跳；**logit 增长**——max attention logit 单调升过约 100；**坏数据**——从同一 checkpoint 按原顺序重跑，在同一步再现，跳过后消失；**优化器状态**——grad norm 在低平台后放大。处理：PaLM 的做法——回退约 100 步 + 跳过 200–500 个 batch（Megatron `--iterations-to-skip`），算力代价约 150–250 步 / 次；预防靠全局范数裁剪、warmup、QK-LayerNorm、z-loss、weight decay 例外、精度纪律。详见[第二](#二loss-spike现象与成因)至[四章](#四处理回退与跳过)。
[^q1]: **事前记录**：loss 的 avg 与 max、clip 前的 grad norm、param norm、LR、loss scale、skipped iters、num_zeros、max attention logit、consumed samples、data_loading%——每步记原始值、随 checkpoint 留档、按 rank 可查（[第五章](#五必须记录的信号)）。**精确回放**：要定位到第 137,000 步的 batch，数据管线必须确定性——离线 tokenize 的 `.bin/.idx`、`GPTDataset` 三个索引由 seed 确定、`BlendedDataset` 的贪心混合确定性、恢复位置由 `consumed_train_samples` 整数决定（Megatron 可换 DP 恢复，torchtitan 的 `GrainDataLoader` 按 dp_rank 存，换 DP 数直接报错）；加上足够密的 checkpoint（[第六章](#六数据管线上存储与索引)、[第七章](#七数据管线下加载与恢复)）。便宜的是处置，贵的是信号与基础设施。
