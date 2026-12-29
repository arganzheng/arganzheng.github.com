---
layout: post
series: large-scale-training
title: "大规模训练工程（04）：DeepSpeed——从优化器状态切起的架构与源码导读"
subtitle: "DeepSpeed: Architecture and Source Guide"
tags: [DeepSpeed, Distributed Training, AI, AI-Infra]
catalog: true
date: 2026-07-08
---

> **更新 @2026-12-29**：DeepSpeed v0.19.2 → v0.20.4，PyTorch 2.13.0 → 2.16.0。变了的结论：AutoTP 训练可以与 ZeRO-3 组合；流水线多了 DualPipeV 调度；Apex AMP 这条路径已删除。一处更正：与流水线不兼容的是 Stage 2 和 Stage 3，不只是 Stage 3。

> [!NOTE]
> 本文源码引用以 DeepSpeed v0.20.4、PyTorch 2.16.0 为准。



[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)给了 ZeRO-1/2/3 的字节账与通信账。本篇沿同一条 bf16 参数的生命线进 DeepSpeed 0.20.4 的源码：Stage 3 里 `param.data` 只是一个壳，完整的 bf16 参数在用到前由 hook all-gather 出来、近期不再用就释放，常驻的是每参数 $$1/N_d$$ 的 `ds_tensor` 碎片和扁平 fp32 分区。三个框架并排的对照在[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)，本篇只读 DeepSpeed。

> **一个 bf16 参数在 DeepSpeed Stage 3 里存在哪里、什么时候被 all-gather、什么时候被释放、它的 fp32 主副本在哪张卡上？[^q0]**

## 一、总览

DeepSpeed 是微软开源的训练框架，底座是 ZeRO：它沿着优化器这条轴切状态——优化器状态、梯度、参数分三级切到 $$N_d$$ 份。与 Megatron 不同，模型不需要用它的层写：任意一个 `nn.Module` 包进 `DeepSpeedEngine` 就能用 ZeRO-3。

本文按「先知道为什么长这样，再读代码」组织：第二章讲 ZeRO 从切优化器状态一路切到参数、再 offload 到 CPU 与 NVMe 的过程，第三章把六层抽象的职责、寿命与可见范围摆清楚；第四章给出 8 卡 ZeRO-3 那份可跑的 JSON 配置，第五章说清这份配置里 ZeRO 切的 $$N_d$$ 是哪一组，第六章顺着一个 step 读源码，三级 ZeRO 的差别就落在被切开的对象上。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从 ZeRO 的来龙去脉与六层抽象，到一份 ZeRO-3 配置、进程组与源码导读
flowchart TB
    subgraph WHY["为什么长这样（第二、三章）"]
        direction TB
        C2["<b>来龙去脉（第二章）</b><br/>• ZeRO 三级分片<br/>• ZeRO-Offload 与 ZeRO-Infinity<br/>• ZeRO++、Ulysses、MoE"]
        C3["<b>核心抽象（第三章）</b><br/>• 六层的依赖关系<br/>• 各对象活在哪一侧、活多久、谁能看见<br/>• 三级 ZeRO 的差别就是被切开的行数"]
        C2 -->|"这些做法各自落到哪一层上"| C3
    end
    subgraph CFG["一份 ZeRO-3 配置与它的进程组（第四、五章）"]
        direction TB
        C4["<b>最小任务：runs/deepspeed（第四章）</b><br/>• ZeRO-3、DP=8 的 ds_config.json<br/>• 每个配置项对应哪个对象"]
        C5["<b>进程组（第五章）</b><br/>• 传 mpu 则委托，不传则克隆 world group<br/>• MoE、hpZ、autoTP 各自建组<br/>• DP 组就是 ZeRO 切状态的那一维"]
        C4 -->|"配置里的 DP=8 是哪一组"| C5
    end
    C6["<b>源码导读：按优化器状态切（第六章）</b><br/>• DeepSpeedEngine 包裹用户模型<br/>• Stage 1 / 2 的扁平分区<br/>• Stage 3 的 ds_tensor 与 hook<br/>• 一个 bf16 参数的一生、训练循环"]
    C3 -->|"用一份配置把这些层开起来"| C4
    C5 -->|"进程组定了，顺着一个 step 读源码"| C6
    classDef why fill:#e3f2fd,stroke:#1565c0
    classDef cfg fill:#fff3e0,stroke:#b45309
    classDef src fill:#e8f5e9,stroke:#2e7d32
    class C2,C3 why
    class C4,C5 cfg
    class C6 src
```

**说明**：

- **来龙去脉**：ZeRO 先切优化器状态，再切梯度和参数，之后把状态搬去 CPU 与 NVMe；通信量本身成为要省的对象，长序列与 MoE 各有专门切法（[第二章](#二来龙去脉)）。
- **核心抽象**：进程组、`zero.Init` 与 `ds_tensor`、hook 与参数协调器、ZeRO 优化器包装类、`DeepSpeedEngine`、用户训练循环六层，以及每个对象的创建者、寿命与可见范围（[第三章](#三核心抽象)）。
- **最小任务**：8 卡 ZeRO-3 的 `ds_config.json`，bf16、梯度累积、bucket 与预取大小都在这里（[第四章](#四最小任务runsdeepspeed)）。
- **进程组**：传了 `mpu` 就把模型并行的分组委托出去，没传时 DP 组是整个 world 的克隆；MoE、ZeRO++ 的 hpZ、autoTP 各建各的组（[第五章](#五进程组groupspy-的委托与自建)）。
- **源码导读**：`DeepSpeedEngine` 包住用户的 `nn.Module`，按 stage 挑包装类；Stage 1 / 2 切的是扁平分区，Stage 3 连参数本体也切、靠 module 边界上的 hook 取回；最后跟一个 bf16 参数走完一个 step（[第六章](#六源码导读按优化器状态切)）。

第六章这条主线贯穿全篇：参数在构造时就被切碎，engine 把用户模型连同进程组一起包起来，训练循环的三个调用分别触发取回、归约与更新。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：从 deepspeed.initialize 到 engine.step 的一条主线
flowchart TB
    INIT["<b>deepspeed.zero.Init（第六章第 4 节）</b><br/>• 每个 nn.Module 构造完就分片<br/>• 本 rank 只留 ds_tensor（$$1/N_d$$ 碎片）<br/>• param.data 换成 0 元素空张量，形状记在 ds_shape"]
    PG["<b>进程组：utils/groups.py（第五章）</b><br/>• 传了 mpu 就把模型并行的组委托给它<br/>• 没传时 DP 组是 _clone_world_group()<br/>• DP 组就是 ZeRO 切状态的那一维"]
    ENG["<b>deepspeed.initialize()（第六章第 2 节）</b><br/>• 建 DeepSpeedEngine，持有用户的 nn.Module<br/>• 按 JSON 的 optimizer 段建基础优化器<br/>• 用 _do_optimizer_sanity_check() 挑包装类"]
    STAGE{"zero_optimization.stage"}
    S12["<b>DeepSpeedZeroOptimizer（第六章第 3 节）</b><br/>• Stage 1 / 2：参数每卡仍是整份<br/>• param group 拍平成 bit16_groups_flat<br/>• 本 rank 只持有一段 fp32 分区"]
    S3["<b>DeepSpeedZeroOptimizer_Stage3（第六章第 4 节）</b><br/>• 给每个子 module 注册四个 hook<br/>• 建 bf16 / fp32 扁平分区与梯度分区 buffer<br/>• 参数协调器按 trace 预取"]
    FWD["<b>engine(batch)（第六章第 4、6 节）</b><br/>• pre-forward hook 调 fetch_sub_module<br/>• all-gather 拼出完整 bf16 参数，并预取后面的<br/>• post-forward hook 释放近期不再用的参数"]
    BWD["<b>engine.backward(loss)（第六章第 3、4 节）</b><br/>• 反向前再 all-gather 已释放的参数<br/>• 梯度进 IPG bucket，满则按分区归约<br/>• Stage 3 每个 micro-batch 都归约"]
    STEP["<b>engine.step()（第六章第 6 节）</b><br/>• 不在梯度累积边界就只计数<br/>• 边界上 Adam 更新 fp32 分区<br/>• 新值拷回 ds_tensor，不 all-gather 参数"]
    INIT --> ENG
    PG --> ENG
    ENG --> STAGE
    STAGE -- "1 / 2" --> S12
    STAGE -- "3" --> S3
    S12 --> FWD
    S3 --> FWD
    FWD --> BWD
    BWD --> STEP
    STEP -- "下一个 step 的前向 hook 按需再取回" --> FWD
```

**说明**：

- **`deepspeed.zero.Init`**（[第六章第 4 节](#4-stage-3ds_tensor-与-hook)）：上下文管理器，在每个 `nn.Module` 构造结束时拦截，把参数切成 $$N_d$$ 段，本 rank 只留 `ds_tensor`，完整模型从不在一张卡上出现。
- **进程组**（[第五章](#五进程组groupspy-的委托与自建)）：`deepspeed.initialize(mpu=...)` 传进来的对象接管模型并行的分组，没传时 DP 组就是整个 world 的克隆——ZeRO 切的 $$N_d$$ 就是这一组的大小。
- **`deepspeed.initialize()`**（[第六章第 2 节](#2-deepspeedengine包裹用户模型)）：建 `DeepSpeedEngine`，把用户模型存进 `self.module`，按 JSON 建基础优化器，再决定用哪个包装类。
- **`zero_optimization.stage`**（[第六章第 2 节](#2-deepspeedengine包裹用户模型)）：ZeRO 路径上的分叉点。Stage 1 / 2 与 Stage 3 是两个类、两个文件，不是同一个类里的开关。
- **`DeepSpeedZeroOptimizer`**（[第六章第 3 节](#3-stage-1--2扁平分区)）：Stage 1 / 2 的包装类，参数仍是整份，切的是 fp32 主参数与（Stage 2 的）梯度。
- **`DeepSpeedZeroOptimizer_Stage3`**（[第六章第 4 节](#4-stage-3ds_tensor-与-hook)）：Stage 3 的包装类，连参数本体也切，代价是要在 module 边界上挂 hook 把参数取回来。
- **`engine(batch)`**（[第六章第 4 节](#4-stage-3ds_tensor-与-hook)、[第 6 节](#6-训练循环forward--backward--step)）：前向每进一个 module，hook 就 all-gather 它直接持有的参数，并顺带预取后面的；算完后，近期不再用的参数释放。
- **`engine.backward(loss)`**（[第六章第 3 节](#3-stage-1--2扁平分区)、[第 4 节](#4-stage-3ds_tensor-与-hook)）：反向再取回一次参数，梯度攒进 bucket 后按分区归约，每个 rank 只留自己那一段。Stage 3 每次 `backward()` 都归约，不等梯度累积边界。
- **`engine.step()`**（[第六章第 6 节](#6-训练循环forward--backward--step)）：只在梯度累积边界真的更新；更新后不把参数拼回来，留给下一个 step 的前向 hook。

train-ledger 的 8 卡配置：ZeRO-3、DP=8，模型形状沿用[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html#一总览)的 Llama 3.2 1B（$$L=16$$、$$h=2048$$、$$f=8192$$、$$v=128256$$，总计约 1,498,482,688 个参数）。下面这张 ZeRO-3 分片图画的是每卡常驻什么，以及算到某一层 k 时完整参数从哪里来。

![上排是 W_k 的 8 个常驻分片；下排是前向 pre-hook all-gather 后，每卡临时持有的完整 bf16 W_k](/img/in-post/deepspeed-f1-8-gpus-zero3.svg)

上排每个 rank 的色条是同一个权重 $$W_k$$ 的 1/8 切片；下面三行分别是 bf16 `ds_tensor`、bf16 梯度分区、fp32 主参数与 Adam 的 $$m,v$$，每份也各占 1/8。前向 pre-hook 把 8 片拼成完整 $$W_k$$，所以下排 8 张卡暂时都有一整份 bf16 权重；release 之后回到上排状态。

这 8 张卡上的一个 step 分六步，其中第 2–4 步每个 micro-batch 都做一遍（本篇的 `gradient_accumulation_steps` 是 2，所以做两遍）：

1. `zero.Init` 在构造时把每个参数切成 $$N_d$$ 段，本 rank 只留一段进 `ds_tensor`，`param.data` 换为空壳。
2. 前向到某一层时，pre-forward hook 把该层参数 all-gather 回完整 bf16 权重。
3. 该层算完，post-forward hook 调 `partition()` 释放，`param.data` 又变空壳；`stage3_max_reuse_distance` 之内还要用的参数留着不放。
4. 反向到同一层时再 all-gather 一次；梯度就位后 reduce-scatter，累加进本 rank 的梯度分区。
5. `step()` 时 Adam 更新 fp32 主参数分片，新值拷回 `ds_tensor`。
6. `step()` 不 all-gather 参数；下一个 step 的前向 hook 按需再取回。

第二步到第四步的「每卡只拿 1/8」折成字节，按同一个 Llama 3.2 1B 的参数总量 $$N\approx1.50\times10^9$$ 算：

| 常驻项 | 每参数字节 | 8 卡之和 | 每卡（$$N_d = 8$$） |
|---|---:|---:|---:|
| bf16 参数分片 `ds_tensor` | 2 | 3.00 GB | 375 MB |
| bf16 梯度分区 | 2 | 3.00 GB | 375 MB |
| fp32 主参数 + Adam 的 $$m$$、$$v$$ | 12 | 17.98 GB | 2,248 MB |
| 合计 | 16 | 23.98 GB | 2,997 MB |

Table: ZeRO-3、DP=8 时每卡的常驻字节（$$N \approx 1.50 \times 10^9$$）

每一行都是「每参数字节 × $$N / N_d$$」，所以合计就是 $$16N/N_d$$，约 3.0 GB / 卡。梯度分区那一行是 2 字节而不是 4：0.20.4 里 `data_types.grad_accum_dtype` 默认取模型 dtype（`runtime/engine.py` 的 `get_data_types()`），`bf16.enabled=true` 且不设 `data_types` 时梯度累积分区是 bf16，`grad_partitions_flat_buffer` 按 `gradient_accumulation_dtype` 分配（`stage3.py`）。

表里没有的是临时项：取回后还没释放的完整 bf16 参数。一个 Transformer 层约 60.8M 参数 ≈ 121.6 MB，但同时活着的不止一两层：协调器每进一个 module 就继续往后预取，每次约 `stage3_prefetch_bucket_size`（默认 5e7）个元素，累积到 `stage3_max_live_parameters`（默认 1e9 个元素，bf16 约 2 GB）才停（见[第六章第 4 节](#4-stage-3ds_tensor-与-hook)）。

三框架的异同和取舍放在《三个框架对比》，本篇只读 DeepSpeed。

## 二、来龙去脉

下表按时间列出 DeepSpeed 的几次重要变化。年份和论文按原文、DeepSpeed 官方博客与 release 核过。

| 年 | 谁 | 当时的问题 | 怎么解决 | 效果 | 引入或遗留的问题 |
|---|---|---|---|---|---|
| 2019 | 微软 Samyam Rajbhandari 等 | 显存里最贵的优化器状态、梯度、参数都是整份常驻 | [ZeRO 论文](https://arxiv.org/abs/1910.02054)提出三级分片：Stage 1 切优化器状态、Stage 2 加切梯度、Stage 3 连参数也切 | 论文论证可训练超 100B 参数的模型 | 分片后参数要按层取回，通信模式变复杂 |
| 2020-02 | 微软 DeepSpeed 团队 | 大模型训练需要专门框架，ZeRO 只停在论文 | [DeepSpeed 开源](https://www.deepspeed.ai/2020/02/13/release.html)，自带 ZeRO-1（optimizer state partitioning） | Turing-NLG 17B 用它训练；宣称可到 100B 参数 | 只切了优化器状态 |
| 2020-05 | DeepSpeed 团队 | 梯度和激活的显存仍是整份 | [ZeRO-2 发布](https://www.deepspeed.ai/2020/05/18/zero-stage2.html)：梯度分区 + 激活分区 + 碎片整理 | 官方称可训 170B 参数，速度最高 10 倍 | Stage 1/2 里参数本身仍是整份 |
| 2020-09 | DeepSpeed 团队 | 参数本身还切不了，万亿参数要 3D 并行 | [v0.3.0](https://github.com/deepspeedai/DeepSpeed/releases/tag/v0.3.0) 一批发布：ZeRO-3、3D 并行、ZeRO-Offload 初版、1-bit Adam | 宣称可组合出万亿参数训练 | ZeRO-3 的参数取回时机要按层调度 |
| 2021 | Rajbhandari 等 | 单卡 GPU 装不下的模型只能靠多卡堆 | [ZeRO-Offload 论文](https://arxiv.org/abs/2101.06840)把 fp32 主参数与优化器计算挪到 CPU；3 月又发布 [ZeRO-3 Offload](https://www.deepspeed.ai/2021/03/07/zero3-offload.html) | 官方称单 GPU 可微调 40B 级模型 | CPU↔GPU 带宽成为新瓶颈 |
| 2021 | Rajbhandari 等 | 连 CPU 内存也不够装的状态 | [ZeRO-Infinity 论文](https://arxiv.org/abs/2104.07857)把 offload 扩到 NVMe，参数可放在磁盘上 | 论文称单节点可微调万亿级模型、512 卡 25 PFLOP/s | NVMe 带宽限制实用场景 |
| 2022 | Rajbhandari 等 | MoE 专家数多、单卡装不下，推理也慢 | [DeepSpeed-MoE 论文](https://arxiv.org/abs/2201.05596)：专家并行 + MoE 专用推理 | 论文报 MoE 推理最高快 7.3 倍 | 多了一套专家进程组要配置 |
| 2023 | 微软 | ZeRO-3 每层两次 all-gather 通信量大 | [ZeRO++ 论文](https://arxiv.org/abs/2306.10209)：量化通信 + hpZ 节点内二级参数分区 | 论文报 ZeRO-3 通信量明显下降 | 多一个二级分片副本和一组配置项 |
| 2023 | Jacobs、Tanaka 等 | 已有的序列并行方案通信量随序列长增长 | [DeepSpeed-Ulysses 论文](https://arxiv.org/abs/2309.14509)：attention 时用 all-to-all 换回完整序列的头分片，序列长与设备数同比增大时单卡通信量保持不变 | 论文报可训超长序列，通信近似不随序列长膨胀 | 与 ZeRO、TP 的组合要另外配置 |
| 2023-02 | DeepSpeed 团队 | 推理侧每张卡还要手工配 TP injection policy | [AutoTP 推理教程](https://www.deepspeed.ai/tutorials/automatic-tensor-parallelism/)：不给 policy 时按模型结构自动推 TP 切分 | 推理时免手写切分配置；2025 起同一机制扩展到训练（[AutoTP 训练](https://github.com/deepspeedai/DeepSpeed/tree/master/blogs/huggingface-tp)，deepspeed ≥0.16.4） | 训练侧官方先集成 ZeRO-1/2，与 ZeRO-3 的组合后来才支持（v0.20.4 可用） |

Table: DeepSpeed 的来龙去脉

这张表里能看到方向的变化：先沿优化器轴逐级切状态，再把状态搬出 GPU、搬到 NVMe；随后通信本身变成要省的对象，长序列和推理也各自有了专门的并行切法。

## 三、核心抽象

DeepSpeed 的对象按从下到上的依赖关系读。下面这张依赖关系图把六层叠起来：最下面是进程组与通信，往上依次是构造时分片的参数、hook 与参数协调器、ZeRO 优化器包装类、`DeepSpeedEngine`；最上面是用户自己的训练循环。箭头一律指向下方，含义是「上层调用 / 依赖下层」。

![DeepSpeed 六层抽象的依赖关系，箭头向下表示「上层调用 / 依赖下层」](/img/in-post/deepspeed-f2-abstractions.svg)

- `groups.py` / `pipe/topology.py` / `comm` 提供进程组与通信原语，详见第五章。
- `zero.Init` / `ds_tensor` 让参数从构造起就是分片，详见第六章第 4 节。
- `DeepSpeedZeRoOffload` hooks + `PartitionedParameterCoordinator` 在 module 边界取回、释放、预取完整参数，详见第六章第 4 节。
- `DeepSpeedZeroOptimizer` / `_Stage3` 管梯度分区、fp32 主参数与 step，详见第六章第 3、4 节。
- `DeepSpeedEngine` 包装模型、接入 optimizer 与调度，详见第六章第 2、6 节。
- 用户训练循环只需要 `engine(batch)`、`engine.backward(loss)`、`engine.step()` 三个调用，详见第六章第 6 节。

这六层里真正占内存、决定行为的是下面这些对象。把它们按「谁创建、活在哪一侧、活多久、谁能看见」排开，三级 ZeRO 的差别就是表里被切开的行数不同：

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| `DeepSpeedEngine` | `deepspeed.initialize()`（`deepspeed/__init__.py`） | CPU 上的 Python 对象，持有放在 GPU 上的 `self.module` | 整个训练 | 本 rank 的进程 |
| `param.ds_tensor`（bf16 碎片，Stage 3） | `zero.Init._post_init_method()` → `_partition()` | GPU | 整个训练常驻 | 只有本 rank，其余 $$N_d - 1$$ 段要 all-gather 才看得到 |
| 完整的 `param.data`（Stage 3） | `PartitionedParameterCoordinator.fetch_sub_module()` 里的 `all_gather_coalesced()` | GPU | 从取回或预取开始，到 `release_sub_module()` 释放<br/>`stage3_max_reuse_distance` 之内还要用的不释放<br/>小于 `stage3_param_persistence_threshold` 的参数（`ds_persist`）例外 | DP 组里每个 rank 各有一份相同的完整值 |
| `param.ds_secondary_tensor`（ZeRO++ hpZ） | `_partition()`，设了 `zero_hpz_partition_size` 时 | GPU | 整个训练 | 节点内的二级参数分区组（`_create_zero_param_parallel_group()`） |
| `fp16_partitioned_groups_flat[i]`（Stage 3） | `_create_fp16_partitions_with_defragmentation()`，sub-group 内各 `ds_tensor` 的拼接 | GPU | 整个训练 | 本 rank |
| `fp32_partitioned_groups_flat[i]`（Stage 3 的 fp32 主参数） | `_create_fp32_partitions()` | GPU；`offload_optimizer` 时按 `self.device` 落到 CPU，`pin_memory=true` 则是锁页内存 | 整个训练 | 本 rank 的用户优化器——Adam 只看得到这一段 |
| `grad_partitions_flat_buffer`（Stage 3 的梯度分区） | `_setup_for_real_optimizer()`，长度 = 本 rank 各参数分片元素数之和 | 与 fp32 分区同侧（`self.device`） | 整个训练，一次分配后按参数切成视图 | 本 rank |
| IPG bucket（`IPGBucketZ3`，每种通信 dtype 一个） | Stage 3 构造时；`contiguous_gradients=true` 时在 `_setup_for_real_optimizer()` 预分配 `reduce_bucket_size` 个元素 | GPU | 从第一个梯度就位到 bucket 满、reduce-scatter 完成 | 本 rank |
| `bit16_groups_flat[i]`（Stage 1 / 2） | `DeepSpeedZeroOptimizer` 构造时把一个 param group 拍平拼接 | GPU | 整个训练 | 每个 rank 都是完整一份，各参数的 `.data` 是它的视图 |
| `single_partition_of_fp32_groups[i]`（Stage 1 / 2 的 fp32 主参数） | 同上，取本 rank 那一段做 fp32 克隆 | GPU；`offload_optimizer` 时 CPU | 整个训练 | 本 rank 的用户优化器 |
| `grads_in_partition`（Stage 1 / 2 本 rank 分区梯度的连续缓冲，`contiguous_gradients=true` 时才有） | 做归约的那次反向里，第一次有梯度要拷进来时分配（`offload_optimizer` 时不分配），长度 = 与本 rank 分区有交集的各参数的元素数之和 | GPU | 反向结束引用置 `None`；没有梯度累积时显存由梯度视图留到 `step()`，Stage 2 梯度累积时只有第一次反向的那块留到 `step()` | 本 rank |
| `self.data_parallel_group` | `groups._get_data_parallel_group()`：有 `mpu` 则委托，否则 `_clone_world_group()` | 通信库里的 communicator | 整个训练 | 组内所有 rank |

Table: DeepSpeed 的核心对象：谁创建、活在哪一侧、活多久、谁能看见

从表里看三级的差别：

1. **Stage 1 只切 `single_partition_of_fp32_groups` 那一行。** 参数（`bit16_groups_flat`）和梯度在每张卡上都是整份，梯度累积边界上才归约，`grads_in_partition` 里只是顺便把与本 rank 分区有交集的参数的梯度拷成连续内存。
2. **Stage 2 多切梯度。** bucket 归约后只保留与本 rank 分区有交集的参数的梯度，其余 `param.grad` 立即释放。
3. **Stage 3 才动 `ds_tensor` 与完整 `param.data` 那两行。** 参数本体切成碎片，完整的 `param.data` 从一个常驻对象变成取回后用、用完再放的临时对象。

「谁能看见」这一列跟着变：Stage 1 / 2 里任何 rank 随时都能读到完整参数，Stage 3 里只有参数被取回、还没释放的那段时间才能。

## 四、最小任务：runs/deepspeed

train-ledger 里的练手配置是 ZeRO-3、DP 8，模型形状沿用同一个 Llama 3.2 1B。三个框架并排的对账与预期数字在《三个框架对比》的[「train-ledger：三框架的常驻显存与通信对账」](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html#九train-ledger三框架的常驻显存与通信对账)，这里只留 DeepSpeed 这份配置（`runs/deepspeed/ds_config.json`，键名以 0.20.4 `runtime/constants.py` 与 `zero/config.py` 为准）：

```json title="runs/deepspeed/ds_config.json"
{
  "train_micro_batch_size_per_gpu": 1,
  "gradient_accumulation_steps": 2,
  "gradient_clipping": 1.0,
  "steps_per_print": 1,
  "bf16": { "enabled": true },
  "optimizer": {
    "type": "AdamW",
    "params": { "lr": 3e-4, "betas": [0.9, 0.95], "weight_decay": 0.1 }
  },
  "zero_optimization": {
    "stage": 3,
    "overlap_comm": true,
    "contiguous_gradients": true,
    "reduce_bucket_size": 5e7,
    "stage3_prefetch_bucket_size": 5e7,
    "stage3_param_persistence_threshold": 1e5,
    "stage3_max_live_parameters": 1e9,
    "stage3_max_reuse_distance": 1e9,
    "sub_group_size": 1e9
  },
  "wall_clock_breakdown": true,
  "memory_breakdown": false,
  "flops_profiler": { "enabled": true, "profile_step": 20, "module_depth": -1, "top_modules": 3, "detailed": false }
}
```

JSON 键分四组：

- **批次**：`train_micro_batch_size_per_gpu` × `gradient_accumulation_steps` × DP 数推出 `train_batch_size`（这里 1 × 2 × 8 = 16），`train_batch_size` 本身省略不写。
- **精度与优化器**：`bf16.enabled` 决定模型 dtype，也连带决定默认的梯度累积 dtype（本文第一章的字节账）；`optimizer` 段建 AdamW，`gradient_clipping` 在 step 里做裁剪；这个键不写时默认是 1.0，照样裁剪，要关掉得显式写 0.0。
- **ZeRO 阈值**：这一段的六个键各管一件事。
  - `stage3_prefetch_bucket_size`：每进一个 module 顺带预取多少元素（见第六章第 4 节）。
  - `stage3_param_persistence_threshold`：多小的参数在前向、反向期间一直保持完整（`ds_persist`，见第六章第 4、5 节）。
  - `stage3_max_live_parameters`：同时活着的完整参数达到这个元素数就停止预取，它决定完整参数最多累积到多少。
  - `stage3_max_reuse_distance`：「很快又要用」的距离之内不释放。
  - `reduce_bucket_size`：梯度 IPG bucket 的大小（第六章第 3 节）。
  - `sub_group_size`：把参数切成 sub-group，每个 sub-group 一对 bf16 / fp32 扁平分区（第六章第 4 节）。
- **记录**：`wall_clock_breakdown` 与 `flops_profiler` 打印耗时与 FLOPs，对照本文第一章的每卡字节账与第六章第 5 节的通信过程。

`train_ds.py` 的骨架：

```python title="runs/deepspeed/train_ds.py 的骨架"
"""train-ledger / runs/deepspeed/train_ds.py -- ZeRO-3 on any plain-PyTorch Llama implementation."""
import deepspeed, torch
from probe_memory import MemoryProbe

def main():
    deepspeed.init_distributed()
    cfg = "runs/deepspeed/ds_config.json"
    # zero.Init: parameters are partitioned (ds_tensor) as soon as each module's __init__ returns,
    # so the full 1B model is never materialised on one GPU.
    with deepspeed.zero.Init(config_dict_or_path=cfg, dtype=torch.bfloat16):
        model = build_llama_1b()            # any plain nn.Module Llama (16 layers, h=2048, 32/8 heads, ffn 8192)
    engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=cfg)
    probe = MemoryProbe("deepspeed", profile_steps=range(20, 22))
    for step, batch in enumerate(mock_batches(seq_len=8192, vocab=128256, device=engine.device)):
        with probe.step(step):
            for micro in range(engine.gradient_accumulation_steps()):
                loss = engine(**batch[micro])
                engine.backward(loss)
                engine.step()                # only the accumulation boundary takes a real optimizer step
        if step == 50:
            break
    probe.dump("runs/deepspeed/probe.json")
```

模型实现不限（任何一份纯 PyTorch 的 Llama 都可以），这正是 DeepSpeed 的卖点；`build_llama_1b()` 与 `mock_batches()` 不在本篇给出。

## 五、进程组：groups.py 的委托与自建

并行策略落到代码里的第一件事是进程组：每张卡属于哪一个 TP 组、哪一个 DP 组、哪一个 PP 组。DeepSpeed 的进程组有三个来源：

- **外部 `mpu`**：`deepspeed/utils/groups.py` 的模块级变量 `mpu` 若被设置（用户通过 `deepspeed.initialize(mpu=...)` 传入一个 Megatron 风格的对象，需提供 `get_data_parallel_group()`、`get_model_parallel_group()` 等方法），所有 `_get_data_parallel_group()`、`_get_model_parallel_world_size()` 都转发给它。没有 `mpu` 时，DP 组就是 `_clone_world_group()`——整个世界的一个克隆。这反映了 DeepSpeed 的定位：它自己只负责 DP 系（ZeRO）的那一维，模型并行的进程组由外部框架（历史上是 Megatron-DeepSpeed）提供。
- **`groups.py` 自建**：MoE、ZeRO++ hpZ、autoTP 各建各的组（见下面的展开）。
- **`pipe/topology.py`**：`ProcessTopology` 用一组 `axes` 与 `dims` 描述网格，`PipeModelDataParallelTopology(num_pp, num_mp, num_dp)` 是三维实例，`PipelineParallelGrid` 从中建出 PP、DP、MP 各组，`PipelineEngine` 用它而不是 `groups.py`。

`DeepSpeedEngine._configure_distributed_model()` 里 `self.data_parallel_group`、`self.seq_data_parallel_group`、`self.expert_data_parallel_group` 各自从不同来源取。

<details markdown="1"><summary>源码细节：MoE、hpZ、autoTP 各自建的组</summary>

`groups.py` 自己建的组有三类：

- **MoE**：`_create_expert_and_data_parallel()` / `_create_expert_data_and_model_parallel()` 建 `ep` 与 `expt-dp` 组，按 `ep_size` 命名存进字典（`_get_expert_parallel_group(group_name)`）。
- **ZeRO++ 的 hpZ**：`_create_zero_param_parallel_group()` 按 `zero_hpz_partition_size` 建节点内的「二级参数分区组」，Stage 3 反向时的参数 all-gather 走它（`ds_secondary_tensor`）。
- **autoTP**：`_init_tp_mesh_device()` 为 `tensor_parallel` 配置调用 `dist.initialize_mesh_device()`（`deepspeed/comm/comm.py`），建一个 `(data_parallel, tensor_parallel)` 的二维 DeviceMesh——这是 DeepSpeed 里少数用到 DeviceMesh 的地方。

</details>

## 六、源码导读：按优化器状态切

### 1. 目录地图

```text title="DeepSpeed 目录地图"
deepspeed/
  __init__.py                          initialize(model, optimizer, config, mpu, ...) → (engine, optimizer, dataloader, lr_scheduler)
  runtime/
    engine.py                          DeepSpeedEngine(Module)：forward / backward / step；_configure_distributed_model / _configure_optimizer / _configure_zero_optimizer
    config.py                          DeepSpeedConfig：解析 JSON
    constants.py                       JSON 键名常量：train_batch_size、train_micro_batch_size_per_gpu、gradient_accumulation_steps、bf16 …
    zero/
      config.py                        DeepSpeedZeroConfig：stage、overlap_comm、contiguous_gradients、reduce_bucket_size、stage3_* …
      stage_1_and_2.py                 DeepSpeedZeroOptimizer（Stage 1 / 2）
      stage3.py                        DeepSpeedZeroOptimizer_Stage3
      partition_parameters.py          Init 上下文；_convert_to_deepspeed_param 给参数挂 ds_* 属性与 all_gather / partition 方法
      parameter_offload.py             DeepSpeedZeRoOffload：注册前向 / 反向 hook
      partitioned_param_coordinator.py PartitionedParameterCoordinator：fetch / release / prefetch
    pipe/
      module.py                        PipelineModule、LayerSpec、TiedLayerSpec
      engine.py                        PipelineEngine(DeepSpeedEngine)：train_batch、_exec_* 指令实现
      schedule.py                      TrainSchedule、DualPipeVSchedule 等 PipeSchedule；PipeInstruction 子类
      dualpipev.py                     DualPipeVModule、DualPipeVEngine
      topology.py                      ProcessTopology、PipelineParallelGrid
      p2p.py                           send / recv
  utils/groups.py                      进程组（第五章）
  comm/comm.py                         deepspeed.comm：对 torch.distributed 的封装，可换后端
```

### 2. DeepSpeedEngine：包裹用户模型

**问题**：用户的模型是普通的 `nn.Module`，ZeRO 要在不改模型代码的前提下接管 forward / backward / step。

**直觉**：包一层 engine。DeepSpeed 的入口是 `deepspeed.initialize(model=..., optimizer=..., config=...)`，返回一个 `DeepSpeedEngine`（`runtime/engine.py`）。它继承 `nn.Module`，持有用户的 `self.module`，用户之后调用的是 `engine(batch)`、`engine.backward(loss)`、`engine.step()` 三个方法，模型代码一行不改。构造函数的顺序：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：DeepSpeedEngine 构造时的三步与优化器包装类的挑选
flowchart TB
    MODEL["<b>_configure_distributed_model(model)</b><br/>• 按 bf16 / fp16 转参数 dtype<br/>• 未用 zero.Init 时把 module 移到设备<br/>• 取三个通信组<br/>◦ data_parallel_group<br/>◦ seq_data_parallel_group<br/>◦ expert_data_parallel_group<br/>• 未用 zero.Init 时 _broadcast_model() 对齐初始参数"]
    OPT["<b>_configure_optimizer(client_optimizer, model_parameters)</b><br/>• 用户没传优化器时 _configure_basic_optimizer()<br/>◦ 按 JSON 建 Adam / AdamW / FusedAdam…<br/>• 传了就直接作为 basic_optimizer<br/>• _check_for_duplicates()<br/>◦ 查同一参数是否出现在多个 param group"]
    PICK{"_do_optimizer_sanity_check()"}
    ZSTAGE{"zero_optimization_stage()"}
    S12["<b>DeepSpeedZeroOptimizer</b><br/>stage_1_and_2.py，Stage 1 / 2"]
    S3["<b>DeepSpeedZeroOptimizer_Stage3</b><br/>stage3.py，Stage 3"]
    OTHER["<b>不走 ZeRO 包装类的几条路</b><br/>• bf16 参数 + fp32 梯度累积（ZeRO-1 或流水线）<br/>◦ _configure_bf16_optimizer()<br/>• fp16、或 bf16 参数 + bf16 累积<br/>◦ _configure_fp16_optimizer()<br/>• 纯 fp32：basic_optimizer 原样使用"]
    SCHED["<b>_configure_lr_scheduler()</b>"]
    MODEL --> OPT
    OPT --> PICK
    PICK -- "ZERO_OPTIMIZATION" --> ZSTAGE
    PICK -- "其他返回值" --> OTHER
    ZSTAGE -- "1 / 2" --> S12
    ZSTAGE -- "3" --> S3
    S12 --> SCHED
    S3 --> SCHED
    OTHER --> SCHED
```

所以 DeepSpeed 的「ZeRO 优化器」是一个**优化器包装类**：它接管用户优化器的 `param_groups`，把里面的参数替换成分片；ZeRO 的一切——分片、hook、通信——都在这个包装类里，engine 只在 `backward()` 与 `step()` 里调用它。这与 Megatron（DDP 负责梯度通信、优化器负责参数分片与 all-gather，两个类）和 torchtitan（FSDP 负责一切通信、优化器是普通的）都不同。三种「谁持有分片、谁发起通信」的归属画在一起（黄色 = 分片与集合通信所在的类；Megatron 按打开 `--overlap-param-gather` 画，不开时参数 all-gather 由 `DistributedOptimizer` 在 `step()` 里同步发起）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：三个框架的分工：Megatron 是 DDP + DistributedOptimizer 两个类，DeepSpeed 是 ZeRO 优化器包装类，torchtitan 是 FSDP 负责一切通信
flowchart TB
    subgraph MG["Megatron Core"]
        direction TB
        MG_S["<b>schedules.py</b><br/>经 4 个回调驱动 DDP"]
        MG_D["<b>DistributedDataParallel</b><br/>• _ParamAndGradBuffer<br/>• 梯度 hook / reduce-scatter<br/>• 前向 pre-hook 发起参数 all-gather"]
        MG_O["<b>DistributedOptimizer</b><br/>• fp32 主参数 $$1/N_d$$ 分片<br/>• Adam 后写回本 rank 的 bf16 段"]
        MG_M["<b>模型层：core/transformer</b><br/>必须用它的层写"]
        MG_S --> MG_D
        MG_D <--> MG_O
        MG_D --> MG_M
        MG_O ~~~ MG_M
    end
    subgraph DS["DeepSpeed"]
        direction TB
        DS_E["<b>DeepSpeedEngine</b><br/>• forward / backward / step<br/>• 判断梯度累积边界"]
        DS_Z["<b>ZeRO 优化器包装类</b><br/>• stage_1_and_2 / stage3<br/>• 分片 + hook + 全部通信"]
        DS_U["<b>用户 optimizer</b><br/>只看到 fp32 分区"]
        DS_M["<b>任意 nn.Module，零侵入</b><br/>Stage 3 下参数是空壳"]
        DS_E --> DS_Z
        DS_Z --> DS_U
        DS_E --> DS_M
        DS_U ~~~ DS_M
    end
    subgraph TT["torchtitan"]
        direction TB
        TT_T["<b>Trainer.train_step</b><br/>无显式集合通信"]
        TT_F["<b>fully_shard（FSDP2）</b><br/>• hook 内 unshard / reshard<br/>• reduce-scatter，全部通信"]
        TT_O["<b>torch.optim.AdamW</b><br/>普通优化器，更新 fp32 分片"]
        TT_M["<b>Module 协议 + ShardingConfig</b><br/>参数是 DTensor"]
        TT_T --> TT_F
        TT_T --> TT_O
        TT_F --> TT_M
        TT_F ~~~ TT_O
        TT_O ~~~ TT_M
    end
    classDef comm fill:#fde68a,stroke:#b45309;
    classDef plain fill:#e0f2fe,stroke:#0369a1;
    class MG_D,MG_O,DS_Z,TT_F comm;
    class MG_M,DS_M,DS_U,TT_M,TT_O plain;
```

### 3. Stage 1 / 2：扁平分区

**问题**：Stage 1/2 不切参数本身，参数在每张卡上仍是整份——怎么让「优化器状态切 1/N_d」又不破坏参数的完整地址？

**直觉**：把一个 param group 里所有参数先拍平成一段连续内存，每段切成 $$N_d$$ 份，每个 rank 拿自己那份的 fp32 拷贝去更新；参数的 `.data` 仍是扁平张量里的视图，更新后 all-gather 拼回整段。下面这张扁平分区图用三个参数 A（5 个元素）、B（4 个）、C（5 个）走一遍：总数 14，DP=4 时 pad 到 $$2N_d=8$$ 的倍数 16，每段 4 个元素——分片边界落在参数内部，rank 1 那段第一个元素是 A4，后三个是 B0、B1、B2。

![param group 拍平拼接成 bit16_groups_flat，pad 到 2N_d 的倍数后切成 N_d 段，每个 rank 克隆自己那段的 fp32 副本](/img/in-post/deepspeed-f3-flat-partition.svg)

`stage_1_and_2.py` 的 `DeepSpeedZeroOptimizer` 构造时，对每个 param group：

1. 把组内所有 bf16 参数**拍平拼接**成一个一维张量 `bit16_groups_flat[i]`（`flatten_dense_tensors_aligned()`，pad 到 `2 × dp_size` 的倍数，2 是 `nccl_start_alignment_factor`，让 bf16 下每段的起点落在 4 字节边界上），然后把每个参数的 `.data` 重新指向这个扁平张量里的视图——与 Megatron 的 `param_data` buffer 同一个思路，只是以 param group 而不是 dtype 为单位。
2. `get_data_parallel_partitions()` 把扁平张量均分成 `dp_size` 段，得到 `parallel_partitioned_bit16_groups[i]`。
3. `single_partition_of_fp32_groups[i]` = 本 rank 那一段的 fp32 克隆（`.detach().clone().float()`）——**fp32 主参数**，$$1/N_d$$。用户优化器的 `param_groups[i]['params']` 被替换成这一个 fp32 张量。

梯度路径：`create_gradient_handling_hooks()` 给每个参数注册梯度 hook，`reduce_ready_partitions_and_remove_grads()` 把就位的梯度攒进 IPG（independent partition gradient）bucket（`IPGBucket`，大小 `reduce_bucket_size`，默认 5e8 元素），满了就 `reduce_ipg_grads()` → `average_tensor()`。`contiguous_gradients=True`（默认）时，这一步的通信方式由两个开关决定，与 Stage 无关：

- `reduce_scatter=True`（默认）：把 bucket 按分区归属切片。`use_multi_rank_bucket_allreduce=True`（默认）时各分区的切片拼在一起做一次 all-reduce，本 rank 只把自己分区的切片写回 bucket；设为 false 时改为对每个 owner 各做一次 reduce。
- `reduce_scatter=False`：整个 bucket 直接 all-reduce。

Stage 1 与 Stage 2 的分歧在归约的时机和归约后留什么：

- **Stage 2**（`partition_grads=True`）：每次反向都归约；归约后与本 rank 分区没有交集的参数，`param.grad` 立即释放。
- **Stage 1**：只在梯度累积边界归约（`overlap_comm=False` 时等反向结束，由 `reduce_gradients()` 把所有参数送进 bucket）；此前每个 micro-batch 的梯度在每张卡上整份累积，归约后也要到反向收尾才把 `param.grad` 置空。

另有两个开关改变这条路径的形态：

- `overlap_comm=True`：通信放在单独的 stream 上，与反向计算重叠。
- `contiguous_gradients=True`：本 rank 分区的梯度拷进一段连续内存（`grads_in_partition`）以减少碎片。它在做归约的那次反向里第一次用到时分配（Stage 2 每次反向，Stage 1 只有梯度累积边界那次；`offload_optimizer` 时不分配），按整个参数拷，长度是与本 rank 分区有交集的各参数的元素数之和，通常比分区大；反向结束时引用置 `None`。没有梯度累积时，显存由梯度视图留到 `step()` 拼出 fp32 梯度为止；Stage 2 有梯度累积时，后几次反向的梯度加进第一次那块里，自己的那块随即释放。`data_types.grad_accum_dtype` 设成 `fp32` 而模型是 bf16 时不分配这块缓冲：归约结果直接累加进一段正好等于分区大小的 fp32 张量。

![IPGBucket、param.grad 与 grads_in_partition 在归约前后的指向](/img/in-post/deepspeed-ipg-bucket-grads.svg)

**说明**：

- 图里是 Stage 2、DP=4 的 rank 1，`contiguous_gradients` 与 `reduce_scatter` 都取默认的 true，没有梯度累积。一个 param group 有 A（5 个元素）、B（4 个）、C（7 个），共 16 个，每个分区 4 个，分区 1 是 A4、B0、B1、B2。
- 反向从后往前，所以 bucket 里的次序是 C、B、A，与参数在 `bit16_groups_flat` 里的次序相反，同一个分区的格子不连续。
- `copy_grads_in_partition()` 按整个参数拷贝，`grads_in_partition` 有 9 个元素，多于分区的 4 个；只有绿格是归约后的值，构造 fp32 主参数的 `.grad` 时由 `get_flat_partition()` 切出来。

> [!NOTE] Java 经验参照：IPG bucket 与带缓冲的批量写
>
> 梯度先攒进 bucket、满了才归约，和 `BufferedOutputStream` 攒满缓冲才真正 `write()` 是同一个权衡：调用次数少了、单次大了，总开销下降。不一样的是 flush 的自由度——`BufferedOutputStream` 何时 flush 只由本线程决定，而 bucket 的归约是集合通信，DP 组里各 rank 得刷同一批梯度、顺序一致，所以 `reduce_bucket_size` 不只是缓冲大小，它同时决定了各 rank 的同步点有多密。还有一处：flush 完缓冲就空了，而 bucket 归约完，本 rank 还要把属于自己分区的那一段梯度留下来。

`step()`：检查溢出（fp16 时）→ 梯度裁剪 → 对每个 group `_optimizer_step(i)`：用户优化器在 fp32 分区上更新 → `bit16_partitions[partition_id].data.copy_(fp32_partition.data)`（fp32 → bf16，只写本 rank 那一段）→ `all_gather_dp_groups()` 把各 rank 的 bf16 段拼成完整的 `bit16_groups_flat`。因为参数的 `.data` 是扁平张量的视图，all-gather 完成的瞬间所有参数就是更新后的值。

与 Megatron 的 ZeRO-1 相比，机制几乎一样（扁平 buffer、按字节区间分片、fp32 分片拷贝、更新后 all-gather），差别在于粒度（DeepSpeed 以 param group 为 buffer、以 bucket 为 reduce 单位；Megatron 以 dtype 为 buffer、以 bucket group 为通信单位）和重叠方式（DeepSpeed 的 all-gather 在 `step()` 里同步完成；Megatron 打开 `--overlap-param-gather` 后，由下一 step 的前向 pre-hook 发起，与前向重叠）。

### 4. Stage 3：ds_tensor 与 hook

**问题**：Stage 3 连参数本体也切成 $$1/N_d$$，可算到某一层时需要的是完整权重——谁来决定什么时候把参数拼回来、什么时候再扔掉？

**直觉**：靠 module 边界上的 hook。每个 module 前向前 all-gather 自己直接持有的参数、近期不再用就释放，反向对称；取回的时机按第一个 step 记录的执行顺序预取。整个机制分在四个文件里，按参数的生命周期读。

**分片（`partition_parameters.py`）**。`deepspeed.zero.Init` 是一个上下文管理器（类 `Init`，继承 `InsertPostInitMethodToModuleSubClasses`）：在它里面构造的每个 `nn.Module`，其 `__init__` 结束后会被 `_post_init_method()` 拦截，对每个参数调用 `_convert_to_deepspeed_param()`。这个函数给参数挂上一组 `ds_*` 属性——`ds_status`（`AVAILABLE` / `NOT_AVAILABLE` / `INFLIGHT`）、`ds_shape`、`ds_numel`、`ds_tensor`（**分片**，本 rank 持有的 $$1/N_d$$ 一维碎片）、`ds_process_group`、`ds_persist`（小于 `stage3_param_persistence_threshold` 的参数在前向、反向期间保持完整，只在 step 前后短暂分片）、`ds_secondary_tensor`（hpZ 的节点内二级副本）——以及一组方法：`all_gather()`、`all_gather_coalesced()`、`partition()`、`ds_summary()`。随后 `_partition()` 把参数的完整数据切成 `dp_size` 段、只留本 rank 的一段进 `ds_tensor`，然后 `free_param()` 把 `param.data` 换成一个空张量。**从这一刻起，模型里的 `nn.Parameter` 只是一个壳**：`free_param()` 把 `param.data` 换成 `torch.empty(0)`，所以 `param.shape` 读出来是 `(0,)`，真实形状记在 `ds_shape` 里。若不用 `zero.Init`，`DeepSpeedZeRoOffload.__init__`（`parameter_offload.py`）里的 `_convert_to_zero_parameters()` 会对已构造好的模型做同样的转换，但那要求模型先能完整放进内存。

> [!NOTE] Java 经验参照：ds_tensor 与 Hibernate 的延迟加载
>
> Stage 3 的参数像 Hibernate 的延迟加载代理：对象的壳在手上，值不在，等真正用到时才去取。有两处不一样，而且都会咬人。一是 Hibernate 在 session 关掉后访问字段会抛 `LazyInitializationException`，而 DeepSpeed 不拦截属性访问——窗口之外读 `param.data` 拿到的是 `torch.empty(0)`（`free_param()`），不报错，真实形状只留在 `ds_shape` 里。二是取回不是本地一次查询，而是一次集合通信：`GatheredParameters.__enter__` 调的是 `all_gather`，DP 组里每个 rank 都要以相同顺序进入同一次取回，少一个或顺序不同的后果是死锁，不是变慢（`partition_parameters.py` 里对参数按 `ds_id` 排序，注释写的就是防这件事）。

实验室的 toy（`04_deepspeed_toys.py shards`，4 个 gloo rank）把这一步按参数打印出来——每个参数独立分片，`param.data` 是空壳、`ds_tensor` 是本 rank 的那一段：

```text title="python 04_deepspeed_toys.py shards（节选）"
rank0: W1: param.data=(0,), ds_tensor=(3,)，参数原形状=(3, 4)，numel=12
rank0: W2: param.data=(0,), ds_tensor=(2,)，参数原形状=(4, 2)，numel=8
rank0: b:  param.data=(0,), ds_tensor=(1,)，参数原形状=(2,)，numel=2
```

**取回与释放（`parameter_offload.py` + `partitioned_param_coordinator.py`）**。`DeepSpeedZeRoOffload.setup_zero_stage3_hooks()` 遍历模型的每个子 module，`_register_deepspeed_module()` 给它注册四个 hook：`_pre_forward_module_hook`、`_post_forward_module_hook`、`_pre_backward_module_hook`、`_post_backward_module_hook`。它们分别调用 `pre_sub_module_forward_function()` → `PartitionedParameterCoordinator.fetch_sub_module(sub_module, forward=True)`（把该 module 直接持有的参数 all-gather 回来，`ds_status` 变 `AVAILABLE`，`param.data` 指向拼好的完整张量）、`post_sub_module_forward_function()` → `release_sub_module()`（对不再被任何活跃 module 使用、且非 `ds_persist` 的参数调用 `__release_param()` → `param.partition()`，完整张量释放）；反向对称。

![Stage 3 的参数、协调器与扁平分区里的对象](/img/in-post/deepspeed-stage3-ds-tensor-states.svg)

**说明**：

- 例子沿用上面的 toy：4 个 rank 中的 rank 0，三个参数 W1、W2、b 属于同一个 sub-group；黄格是在三个时刻之间变化的字段。
- 「inflight 登记表」是协调器的 `__inflight_param_registry`，「available 元素数」是 `__n_available_params`。后者在发起 all-gather 时就加上 `ds_numel`，不等数据到齐。
- ③ 的 `data` 是 `torch.cat` 出来的新张量，与 `ds_tensor` 不共用内存，所以 `free_param()` 丢掉它时 `ds_tensor` 不受影响。
- 不 offload 参数时，优化器构造阶段的 `defragment()` 把各 `ds_tensor` 搬进一段连续的 `lp_param_buffer`，`ds_tensor.data` 改成它的切片；step 写回 `fp16_partitioned_groups_flat[0]`，就等于更新了所有 `ds_tensor`。

`PartitionedParameterCoordinator` 里有两个提高效率的机制。**trace**：第一个 step 记录 module 的执行顺序（`record_module()`），之后按这个顺序**预取**——`fetch_sub_module()` 在取回当前 module 的参数时，顺带发起后面几个 module 的 all-gather，每次约 `stage3_prefetch_bucket_size` 个元素；活着的完整参数达到 `stage3_max_live_parameters` 就停止预取，`stage3_max_reuse_distance` 决定「很快又要用」的参数不释放。**coalesced all-gather**：`all_gather_coalesced()`（`partition_parameters.py` 里的 `_all_gather_coalesced()`）把一个 module 的多个参数拼成一次 `all_gather_into_tensor` 调用，返回 `AllGatherCoalescedHandle`，`wait()` 时再拆回各参数。

预取换的是显存。先看最简单的情形：最多提前一层。toy 的 `memory` 子实验在每个 hook 事件后记录活着的完整参数字节数：不预取时峰值是一层的 48 B，预取一层时峰值是两层的 88 B。下图用 toy 的事件序列画出锯齿形状，再把每层按真实的 bf16 大小 121.6 MB 缩放。它是「每次只预取一层」的示意，不是本篇 JSON 配置的行为，默认阈值下会怎样见图后。

![完整参数驻留曲线的示意：每次只预取一层时峰值是两层，按一层 bf16 权重 121.6 MB 缩放，不是默认配置的行为](/img/in-post/deepspeed-f5-live-params-sawtooth.svg)

```text title="python 04_deepspeed_toys.py memory（prefetch_depth=1 节选）"
forward gather layer0     live_full_parameter_bytes=48
forward prefetch layer1   live_full_parameter_bytes=88
forward compute layer0    live_full_parameter_bytes=88
forward release layer0    live_full_parameter_bytes=40
forward compute layer1    live_full_parameter_bytes=40
forward release layer1    live_full_parameter_bytes=0
```

{% include anim.html name="deepspeed-architecture-and-source-guide-stage3-prefetch-steps" title="Stage 3 协调器按 trace 预取、逐层取回、计算、释放并 reduce-scatter 梯度的逐步演示（示意：缩小为 toy 的两层，每次只预取一层）" %}

本篇 JSON 里预取和释放的三个阈值都是默认值，完整参数不会停在两层，而是越积越多。`partitioned_param_coordinator.py` 里有三条规则：

- **每次取回都继续预取**：hook 挂在每个子 module 上，一个 Transformer 层里的七个 `Linear` 各触发一次 `fetch_sub_module()`。每次都从 trace 里接着往后取，凑够 `stage3_prefetch_bucket_size`（默认 5e7 个元素）为止，不管前几次预取的用掉没有。所以取回比释放快。
- **到 `stage3_max_live_parameters` 才停**：活着的完整参数达到默认的 1e9 个元素（bf16 约 2 GB）后不再预取。这个上限只拦预取：当前 module 必须用的参数照样取回，最后一个预取的参数也可以越过去。
- **近期还要用的不释放**：`release_sub_module()` 往后看 `stage3_max_reuse_distance`（默认 1e9）个元素，其间还会用到的参数留着。前向末尾几层很快就要做反向，所以一直留到反向。

本篇的模型约 1.5e9 个元素，默认的预取上限相当于其中三分之二。要把临时显存压到图里那样的一两层，要把 `stage3_max_live_parameters` 和 `stage3_max_reuse_distance` 一起调小，代价是通信更难藏在计算后面、反向要多取回一些参数。真实峰值取决于这些阈值和模型结构，要在自己的配置上测。

四个文件在一层的前向、反向里各自出场的次序如下（`ds_status` 与 `param.data` 的身份随之变化四次）：

<details markdown="1"><summary>源码细节：一层的前向 / 反向里 hook、协调器与优化器的调用顺序</summary>

```mermaid
%% 图：ZeRO Stage 3 一层的前向与反向：pre-hook 让 ParamCoordinator all-gather 参数，post-hook 释放回分片，ds_status 变化四次
sequenceDiagram
    participant FW as 层 k forward / backward
    participant HK as DeepSpeedZeRoOffload
    participant PC as ParamCoordinator
    participant P as 层 k 的 weight
    participant Z3 as Stage3 优化器
    FW->>HK: _pre_forward_module_hook
    HK->>PC: fetch_sub_module(层 k, forward=True)
    PC->>P: all_gather_coalesced：$$N_d$$ 个碎片拼成完整
    Note over P: NOT_AVAILABLE -> INFLIGHT -> AVAILABLE，param.data 指向完整张量
    PC-)PC: 按 trace 顺带预取层 k+1.. 的参数
    FW->>FW: GEMM 读完整 weight
    FW->>HK: _post_forward_module_hook
    HK->>PC: release_sub_module(层 k)
    PC->>P: partition()（非 ds_persist、无活跃 module 使用、近期不再用）
    Note over P: AVAILABLE -> NOT_AVAILABLE，param.data 换回空张量
    FW->>HK: _pre_backward_module_hook
    HK->>PC: fetch_sub_module(层 k, forward=False)
    PC->>P: 已释放的再 all-gather 一次
    FW->>Z3: 梯度 hook reduce_partition_and_remove_grads
    Z3->>Z3: 进 IPG bucket，满则 reduce-scatter，本 rank 段写入 fp32 分区 .grad
    FW->>HK: _post_backward_module_hook
    HK->>PC: release_sub_module(层 k)
    PC->>P: partition()，param.grad = None
```

</details>

**梯度（`stage3.py`）**。`create_reduce_and_remove_grad_hooks()` 给每个参数注册 `reduce_partition_and_remove_grads` hook，每个 micro-batch 的反向都会触发，不判断是不是梯度累积边界；梯度就位后进 IPG bucket（`IPGBucketZ3`），满了 `__reduce_and_partition_ipg_grads()` → `__avg_scatter_grads()`（reduce-scatter）→ `partition_grads()` 把本 rank 分区的梯度写进（之后的 micro-batch 是累加进）梯度分区或 `fp32_partitioned_groups_flat[sub_group].grad`（取决于 `gradient_accumulation_dtype`，默认 bf16 梯度分区），然后 `param.grad = None`。反向结束时该参数本身也已被 `_post_backward_module_hook` 释放。

**fp32 主参数与 step（`stage3.py`）**。参数按 `sub_group_size`（默认 1e9 元素）分成若干 sub-group，每个 sub-group 有一个扁平的 bf16 分区 `fp16_partitioned_groups_flat[i]`（各参数 `ds_tensor` 的拼接）和一个扁平的 fp32 分区 `fp32_partitioned_groups_flat[i]`（`_create_fp32_partitions()`，`offload_optimizer` 时放 CPU pinned memory）。`step()` 对每个 sub-group：`_prepare_fp32_grad_for_sub_group()` → `_optimizer_step(i)`（用户优化器只看到这个 fp32 分区）→ `_reassign_or_swap_out_partitioned_parameters()` 把 fp32 分区拷回 bf16 分区（`fp16_partitioned_groups_flat[i].data.copy_(fp32_partitioned_groups_flat[i].data)`）。`_post_step()` 只 all-gather `persistent_parameters`——其余参数**不在 step 里 all-gather**，等下一 step 前向的 hook 按需取回。这就是《并行策略全景》[「ZeRO-3：切参数，通信 2N → 3N」](/parallelism-strategies-which-state-to-shard.html#3-zero-3切参数通信-2n--3n)里「ZeRO-3 省掉优化器后那次 all-gather」的代码位置。

### 5. 一个 bf16 参数的一生：DeepSpeed Stage 3

**问题**：`param.data` 在一次前反向里变几次身份，每次都因为什么？

**直觉**：它只有「被用到的前后」是完整的。下面这张参数生命周期图把一个 `nn.Linear.weight` 的一次前反向加更新画成三条泳道：上面是计算事件，中间是通信事件，下面是 `param.data` 的身份——空壳 → 完整 → 空 → 完整 → 空。

![一个 Linear.weight 的前向、反向各 all-gather 一次、各释放一次；梯度 reduce-scatter；step 只更新 fp32 shard 不 all-gather](/img/in-post/deepspeed-f4-param-lifecycle.svg)

toy 的 `lifecycle` 子实验用 4 个 rank 真跑这一组事件，输出和上面这张参数生命周期图逐格对应（每个参数两次 gather、两次 release）：

```text title="python 04_deepspeed_toys.py lifecycle（一个参数的轨迹，rank0）"
W1.data: 空壳 -> 完整 (3, 4)（all-gather）
W1.data: 完整 -> 空壳（前向后 release）
W1.data: 空壳 -> 完整 (3, 4)（all-gather）
W1.data: 完整 -> 空壳（反向 reduce-scatter 后 release）
step：Adam 更新各 rank 的 fp32 shard；新值仍留在 ds_tensor，不做全参数 all-gather
末态参数与单进程参考的 max|diff| = 0.00000000
```

逐时刻的版本（含源码位置）收在下面的折叠块里：

<details markdown="1"><summary>源码细节：一个 bf16 参数的一生（DeepSpeed Stage 3）逐时刻表</summary>

以一个 Transformer 层的 `nn.Linear.weight` 为例（`bf16.enabled=true`，`zero_optimization.stage=3`，不 offload）：

| 时刻 | 事件 | 在哪里 |
|---|---|---|
| zero.Init 内构造 | weight 完整构造 → _convert_to_deepspeed_param → _partition<br/>weight.ds_tensor ← 本 rank 的 1/N_d 一维碎片（bf16）；weight.data ← 空张量 | partition_parameters.py Init._post_init_method |
| 优化器构造 | fp16_partitioned_groups_flat[g] ← sub-group 内各 ds_tensor 拼接<br/>fp32_partitioned_groups_flat[g] ← 其 fp32 拷贝（1/N_d） | stage3.py _create_fp16_partitions_with_defragmentation<br/>_create_fp32_partitions |
| step i，该层前向前 | _pre_forward_module_hook → fetch_sub_module<br/>all_gather_coalesced：N_d 个碎片 → weight.data（bf16，完整）；同时预取后面几层 | parameter_offload.py / partitioned_param_coordinator.py |
| 该层前向 | GEMM 读 weight（完整） |  |
| 该层前向后 | _post_forward_module_hook → release_sub_module → weight.partition() | weight.data 又是空张量 |
| 该层反向前 | _pre_backward_module_hook → fetch_sub_module（再 all-gather 一次） |  |
| 该层反向 | dW 生成 → 梯度 hook → 进 IPG bucket → reduce-scatter<br/>本 rank 得到 dW[本 rank 段] → 写进梯度分区；weight.grad = None | stage3.py reduce_partition_and_remove_grads / __avg_scatter_grads |
| 该层反向后 | _post_backward_module_hook → release → weight.partition() |  |
| engine.step | 对每个 sub-group：Adam 更新 fp32 分区（1/N_d）<br/>fp32 分区 → fp16_partitioned_groups_flat（即各 ds_tensor，bf16）<br/>不 all-gather（除 ds_persist 的小参数） | stage3.py step → _optimizer_step<br/>_reassign_or_swap_out_partitioned_parameters<br/>_post_step |
| step i+1，该层前向前 | 再 fetch_sub_module → all-gather | 回到上面 |

Table: 一个 bf16 参数的一生：DeepSpeed Stage 3 源码逐时刻

</details>

**常驻**：bf16 碎片 $$2N/N_d$$、fp32 主参数 + m + v $$12N/N_d$$、梯度分区 $$2N/N_d$$（`grad_accum_dtype` 默认跟模型 dtype，即 bf16）——合计 $$16N/N_d$$；设 `data_types.grad_accum_dtype="fp32"` 则变 $$4N/N_d$$、合计 $$18N/N_d$$。**临时**：已经取回、还没释放的完整 bf16 参数，默认累积到约 `stage3_max_live_parameters` 个元素。**通信**：每个 micro-batch 里，每层前向一次 all-gather、反向一次 all-gather、一次 reduce-scatter，合计 $$3N$$ 个元素；三次都是 bf16，即 $$2+2+2=6$$ 字节 / 参数。

**梯度累积时要乘 $$m$$。** 令 $$m$$ 为 `gradient_accumulation_steps`。Stage 3 每个 micro-batch 的反向都归约梯度，下一个 micro-batch 又重新取回参数，所以一个 step 是 $$3mN$$。本篇 $$m=2$$、$$N_d=8$$，每卡每个 micro-batch 发出 $$6 \times 1.498 \times 10^9 \times 7/8 \approx 7.9$$ GB，一个 step 约 15.7 GB。Megatron 的分布式优化器每个 step 只归约一次、取回一次，同样是 6 字节 / 参数，但不乘 $$m$$。

> [!NOTE] 实际发出的会比 3mN 少一些
>
> $$3mN$$ 按「反向时每个参数都要重新取回」记。默认的 `stage3_max_reuse_distance` 是 1e9 个元素，从一个参数的前向走到它的反向，中间经过的元素不到这个数就不释放，反向也就不用再取。本篇的模型里，末尾约 5e8 个元素（输出层和最后不到四层，约占 $$N$$ 的三分之一）属于这种情况。模型越大，这一部分占比越小。
>
> 另外，把几次 `backward()` 放进 `engine.coalesce_grad_reduction()` 上下文，梯度会留到退出时只归约一次；这时 `reduce_ready_partitions_and_remove_grads()` 直接返回。它只省归约，参数仍然每个 micro-batch 取回。

与 Megatron 的时序放在一起，最大的差别是 **`param.data` 的身份是流动的**：Megatron 的 `weight.data` 从头到尾是 buffer 里同一段视图；DeepSpeed Stage 3 的 `weight.data` 在一次前反向里被替换四次（空 → 完整 → 空 → 完整 → 空），有几个 micro-batch 就重复几遍。这带来 Stage 3 的两个著名代价：

1. **hook 之外访问参数会拿到空张量。** 自定义的权重初始化、`param.data` 的手工操作、把参数当普通张量传给别的函数，都落在窗口之外，要用 `deepspeed.zero.GatheredParameters` 显式取回。
2. **不好调试。** 参数「不在」的那一刻，栈里看不到是谁把它释放的，只能回到 hook 的注册点和协调器的 trace 上找。

`stage3_module_granularity_threshold` 与 `leaf_module` 配置（`DeepSpeedZeroLeafModuleConfig`）让 hook 挂在更粗的 module 上，是对这个代价的折衷。

「前向前 all-gather」这个机制也就是本节说的 pre-forward hook 取回——它与 FSDP1、FSDP2 的逐项并排在《三个框架对比》的[「分片在内存里长什么样」](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html#五分片在内存里长什么样)。

### 6. 训练循环：forward / backward / step

**问题**：ZeRO 要决定什么时候 reduce、什么时候更新，但循环还是用户写的——边界怎么判断？

**直觉**：engine 数 micro-step。DeepSpeed 没有训练循环——用户写循环，engine 提供三个方法。用户要写的全部代码就是下面这几行（真实的 Python，不是伪代码）：

```python title="DeepSpeed 的训练循环：用户写的部分"
for step in range(num_steps):
    for micro in range(gradient_accumulation_steps):
        loss = engine(batch)
        engine.backward(loss)
        engine.step()
```

注意 `engine.step()` 写在内层循环里，每个 micro-step 都调用。三个调用各自在 engine 里做的事：

| 用户调用 | engine 内部做什么 |
|---|---|
| `loss = engine(batch)` | `DeepSpeedEngine.forward`：计时、flops profiler<br/>Stage 3 下是 root hook 的起点，逐层 all-gather 参数从这里开始 |
| `engine.backward(loss)` | loss 除以 `gradient_accumulation_steps`<br/>ZeRO 时先 `optimizer.scale_if_loss`，再 `loss.backward()`<br/>`_backward_epilogue`：ZeRO 时调 `optimizer.backward_epilogue()`（清 IPG bucket、结束 reduce），Stage 3 每次 `backward()` 都归约；非 ZeRO 时在梯度累积边界调 `allreduce_gradients()` |
| `engine.step()` | `is_gradient_accumulation_boundary()` 为真才进 `_take_model_step`：`optimizer.step()`（ZeRO 的 step，含裁剪、更新、all-gather）、`lr_scheduler.step()`、`zero_grad`，`global_steps += 1`<br/>不在边界时只做 `micro_steps += 1` |

Table: DeepSpeed 训练循环的三个调用

以 `gradient_accumulation_steps = 4` 为例，一个 step 里的 12 次调用是这样的：

![gradient_accumulation_steps = 4 时 engine 的三次调用](/img/in-post/deepspeed-grad-accum-boundary.svg)

累积的只是参数更新。ZeRO-3 下，图里 4 次 `engine(batch)` 都要取回参数，4 次 `engine.backward(loss)` 都要归约梯度，所以这个 step 的 DP 通信是 $$4 \times 3N$$。

`gradient_accumulation_steps` 由 JSON 的 `train_batch_size / (train_micro_batch_size_per_gpu × dp_size)` 推出，engine 用 `micro_steps` 计数判断边界——用户不需要自己写 `no_sync`。这个设计让「零侵入」成立：现有的单卡训练脚本只要把 `model` 换成 `engine`、`loss.backward()` 换成 `engine.backward(loss)`、`optimizer.step()` 换成 `engine.step()` 就能用 ZeRO-3。代价是控制权在 engine 手里：什么时候 all-gather、什么时候 reduce、什么时候释放，都由 JSON 里的阈值决定，用户能调的是数字而不是顺序。

### 7. pipe/ 引擎与 JSON 配置的代价

流水线在 DeepSpeed 里是另一个 engine：`runtime/pipe/module.py` 的 `PipelineModule` 要求用户把模型写成一个 `LayerSpec` 列表（每层的类与构造参数），`_partition_layers()` 按 `partition_method`（`"uniform"`、`"parameters"`、`"type:regex"`）把层分给各 stage；`runtime/pipe/engine.py` 的 `PipelineEngine` 继承 `DeepSpeedEngine`，`train_batch()` 取代 forward / backward / step 三步：它构造一个 `TrainSchedule`（`runtime/pipe/schedule.py`），`_exec_schedule()` 逐步执行调度产出的指令。

`TrainSchedule.steps()` 是一个生成器，共 `2 × (micro_batches + stages - 1)` 步，每步 yield 一组 `PipeInstruction`——`RecvActivation`、`ForwardPass`、`SendActivation`、`RecvGrad`、`BackwardPass`、`SendGrad`、`LoadMicroBatch`、最后一步加 `ReduceTiedGrads`、`ReduceGrads`、`OptimizerStep`；`_exec_schedule()` 用 `_INSTRUCTION_MAP` 把每种指令映射到 `_exec_forward_pass()`、`_exec_send_activations()` 等方法。这是介于 Megatron 的过程式与 PyTorch pipelining 的动作表之间的第三种写法：调度是声明的（指令序列），执行是解释的。`num_pipe_buffers()` 返回 `max(2, min(stages - stage_id, micro_batches))`——里面的 `min` 就是 1F1B 在途 micro-batch 数 $$p - i$$，外面的 `max` 让每个 stage 至少有 2 块缓冲（末级 stage 的 $$p - i = 1$$ 也分 2 块）。PP 与 ZeRO 的组合有限制：`_configure_zero_optimizer()` 在 `PipelineModule` 下强制 `overlap_comm=False`；`PipelineEngine` 构造时断言 `zero_optimization_stage() < ZeroStageEnum.gradients`，所以能与流水线组合的只有 Stage 1，Stage 2 和 Stage 3 都不行。

> [!NOTE] DualPipeV：同一个引擎换一张调度表
>
> 调度从 `PipelineEngine._train_schedule()` 取，默认是上面的 `TrainSchedule`。把模型写成 `DualPipeVModule`（`runtime/pipe/dualpipev.py`），`deepspeed.initialize()` 就建 `DualPipeVEngine`，它重写这个方法、返回 `DualPipeVSchedule`。这是 DeepSeek-V3 用的那种双向流水线：模型切成 `2 × stages` 段，每个 rank 拿一去一回的两段，rank 0 既读数据也算 loss。它要求 `gradient_accumulation_steps ≥ 2 × stages`，`num_pipe_buffers()` 返回 `2 × micro_batches`，比 1F1B 的缓冲多。参考实现还把权重梯度推迟计算（zero bubble），DeepSpeed 这版没有做。

JSON 配置是 DeepSpeed 易用性的来源，也是它的代价所在。`runtime/zero/config.py` 的 `DeepSpeedZeroConfig` 有四十多个字段，其中影响 Stage 3 的六个阈值（`stage3_prefetch_bucket_size`、`stage3_param_persistence_threshold`、`stage3_max_live_parameters`、`stage3_max_reuse_distance`、`sub_group_size`、`reduce_bucket_size`）共同决定显存峰值与通信重叠程度，但它们之间的关系不在任何一个地方被算出来——用户要靠经验或 `see_memory_usage` 的日志调。而且配置里有大量隐式耦合：

- `train_batch_size`、`train_micro_batch_size_per_gpu`、`gradient_accumulation_steps` 三者给两个推第三个。
- `bf16.enabled` 与 `fp16.enabled` 互斥。
- `zero_optimization.offload_optimizer` 只在 Stage 1–3 有效，但 Stage 1/2 与 Stage 3 的行为不同。

JSON 无法表达这些约束，只能在 `DeepSpeedConfig` 的校验里报错。

## 七、本文小结

一个 bf16 参数在 DeepSpeed Stage 3 里的一生：常驻 $$1/N_d$$ 碎片（`ds_tensor`），`param.data` 平时是 0 元素的空张量，真实形状记在 `ds_shape`；前向到某个 module 时 hook 触发参数协调器 all-gather 出完整参数，近期不再用就释放回碎片，反向再来一次；fp32 主参数是优化器里的扁平分区，只在 step 时被 Adam 看到——合计常驻约 $$16N/N_d$$，通信每个 micro-batch $$3N$$ 个元素、bf16 下 6 字节 / 参数。取回的完整参数按默认阈值会累积到约 1e9 个元素。`param.data` 身份的流动（一次前反向换四次）是 Stage 3 一切的来源，也是它一切代价的来源。

本篇涉及的源码位置（DeepSpeed 0.20.4，另见各节目录地图）：

| 路径 | 内容 |
|---|---|
| DeepSpeed 0.20.4 `deepspeed/__init__.py`、`runtime/engine.py` | `initialize()`；`DeepSpeedEngine`：`_configure_distributed_model()`、`_configure_optimizer()`、`_configure_zero_optimizer()`、`forward()`、`backward()`、`_backward_epilogue()`、`allreduce_gradients()`、`step()`、`_take_model_step()`、`is_gradient_accumulation_boundary()`、`get_data_types()` |
| DeepSpeed 0.20.4 `deepspeed/runtime/zero/stage_1_and_2.py` | `DeepSpeedZeroOptimizer`：`bit16_groups_flat`、`parallel_partitioned_bit16_groups`、`single_partition_of_fp32_groups`、`create_gradient_handling_hooks()`、`reduce_ready_partitions_and_remove_grads()`、`reduce_ipg_grads()`、`average_tensor()`、`step()`、`_optimizer_step()`、`update_lp_params()`；`IPGBucket` |
| DeepSpeed 0.20.4 `deepspeed/runtime/zero/stage3.py` | `DeepSpeedZeroOptimizer_Stage3`：`_create_fp16_partitions_with_defragmentation()`、`_create_fp32_partitions()`、`create_reduce_and_remove_grad_hooks()`、`reduce_independent_p_g_buckets_and_remove_grads()`、`partition_grads()`、`grad_partitions_flat_buffer`、`step()`、`_optimizer_step()`、`_reassign_or_swap_out_partitioned_parameters()`、`_post_step()`、`_partition_all_parameters()`；`sub_group_size` |
| DeepSpeed 0.20.4 `deepspeed/runtime/zero/partition_parameters.py`、`parameter_offload.py`、`partitioned_param_coordinator.py` | `Init`（`_post_init_method()`、`_convert_to_deepspeed_param()`、`_partition()`）、`ZeroParamStatus`、`free_param()`、`AllGatherCoalescedHandle`<br/>`DeepSpeedZeRoOffload`（`setup_zero_stage3_hooks()`、`_register_deepspeed_module()`、`pre_sub_module_forward_function()` 等四个）<br/>`PartitionedParameterCoordinator`（`fetch_sub_module()`、`release_sub_module()`、`record_module()`、`trace_prologue()`） |
| DeepSpeed 0.20.4 `deepspeed/runtime/zero/config.py`、`runtime/constants.py`、`profiling/constants.py` | `DeepSpeedZeroConfig`（`stage`、`overlap_comm`、`contiguous_gradients`、`reduce_bucket_size`、`allgather_bucket_size`、`prefetch_bucket_size` 等 `stage3_*` 别名、`sub_group_size`、`zero_hpz_partition_size`）；JSON 键常量（`data_types.grad_accum_dtype` 默认 `None` → 取模型 dtype） |
| DeepSpeed 0.20.4 `deepspeed/runtime/pipe/{module,engine,schedule,dualpipev,topology,p2p}.py` | `PipelineModule`、`LayerSpec`、`TiedLayerSpec`、`_partition_layers()`<br/>`PipelineEngine`（`train_batch()`、`_exec_schedule()`、`_exec_forward_pass()` 等）<br/>`TrainSchedule`（`steps()`、`num_pipe_buffers()`）、`DualPipeVSchedule`、`PipeInstruction` 子类<br/>`DualPipeVModule`、`DualPipeVEngine`<br/>`ProcessTopology`、`PipeModelDataParallelTopology`、`PipelineParallelGrid` |
| DeepSpeed 0.20.4 `deepspeed/utils/groups.py`、`comm/comm.py` | `mpu` 委托、`_get_data_parallel_group()`、`_clone_world_group()`、`_create_expert_and_data_parallel()`、`_create_zero_param_parallel_group()`、`_init_tp_mesh_device()`；`initialize_mesh_device()`、`init_distributed()` |
| train-ledger `runs/deepspeed/`、`probe_memory.py` | 本篇练手配置与探针，见第四章 |
| labs `large-scale-training/04_deepspeed_toys.py`、`04_deepspeed_figures.py` | 本篇的 ZeRO-3 toy（shards / lifecycle / memory）与插图生成脚本 |



Table: 本篇涉及的源码位置

## 八、自测

1. DeepSpeed ZeRO-3 的「参数协调器」做什么？trace 预取解决了什么问题？

   <details markdown="1"><summary>答案</summary>

   在 module 的 pre-forward / pre-backward hook 里 all-gather 即将用到的参数、post hook 里释放近期不再用的；第一步记录 module 的执行顺序（trace），之后按顺序提前 all-gather 后面几个 module 的参数——把通信藏在当前 module 的计算后面，否则每层都要停下等参数。

   </details>

2. `deepspeed.zero.Init` 解决了什么问题？不用它会怎样？

   <details markdown="1"><summary>答案</summary>

   它在每个 `nn.Module.__init__` 结束时拦截并把参数切成 `ds_tensor`——模型从构造起就只有分片，完整参数从不占内存。不用它的话 `_convert_to_zero_parameters()` 也能转换已构造好的模型，但要求完整模型先能放进内存，大模型在这一步就 OOM。

   </details>

3. `engine.step()` 为什么不一定真的更新参数？Stage 3 的 step 里为什么不做参数 all-gather？

   <details markdown="1"><summary>答案</summary>

   `is_gradient_accumulation_boundary()` 为真才 `_take_model_step`，其余几次调用只计数，梯度继续累积（Stage 3 每次反向仍会归约）——梯度累积边界由 JSON 推出，用户不用自己写 no_sync。Stage 3 的 step 只 all-gather `ds_persist` 的小参数；完整参数在下一 step 前向被 hook 按需取回，省掉一次全量 all-gather。

   </details>

4. 参数生命周期图里 `param.data` 在一次前反向里变了几次身份？如果一段代码在 forward 之外直接读 `weight.data`，会拿到什么？

   <details markdown="1"><summary>答案</summary>

   四次：空壳 → 完整 → 空 → 完整 → 空。hook 之外读 `param.data` 拿到的是空张量——Stage 3 下要用 `deepspeed.zero.GatheredParameters` 显式取回完整参数。

   </details>

5. 参数驻留示意图里 prefetch=1 的峰值为什么是 prefetch=0 的两倍？默认配置的峰值也是两层吗？

   <details markdown="1"><summary>答案</summary>

   图里每次只预取一层，当前层和下一层的完整参数同时活着，峰值从一层涨到两层。默认配置不是两层：每进一个 module 都继续预取约 `stage3_prefetch_bucket_size`（5e7）个元素，累积到 `stage3_max_live_parameters`（1e9 个元素，bf16 约 2 GB）才停。

   </details>

6. `gradient_accumulation_steps` 从 2 改成 4，ZeRO-3 每个 step 的 DP 通信变成多少？Megatron 的分布式优化器呢？

   <details markdown="1"><summary>答案</summary>

   ZeRO-3 从 $$6N$$ 个元素变成 $$12N$$ 个：每个 micro-batch 都取回两次参数、归约一次梯度。Megatron 仍是 $$2N$$：前几个 micro-batch 只在本地累加，最后一个才归约。

   </details>

[^q0]: bf16 参数常驻 $$1/N_d$$ 碎片（`ds_tensor`），前向到某个 module 时 hook 触发参数协调器 all-gather 完整参数（按 trace 预取，默认累积到约 1e9 个元素），近期不再用就释放回碎片，反向再来一次；fp32 主参数是优化器里的扁平 fp32 分区（[第六章](#六源码导读按优化器状态切)）。
