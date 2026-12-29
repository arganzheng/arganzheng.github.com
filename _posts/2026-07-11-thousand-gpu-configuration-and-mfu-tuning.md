---
layout: post
series: large-scale-training
title: "大规模训练工程（07）：千卡配置实战——并行搭配、micro-batch、激活重计算与 MFU 调优"
subtitle: "Configuring a Thousand-GPU Job: Parallelism, Micro-batch, Recompute and MFU"
tags: [Megatron, torchtitan, Distributed Training, MFU, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：版本换到 Megatron Core 0.21.0、torchtitan v0.5.0、DeepSpeed 0.20.4、PyTorch 2.16.0。变了的结论：注意力 FLOP 按因果 mask 计 $$6Lhs$$，理论 step 时间从 2.0 s 改为 1.86 s，后面的 MFU 数字随之重算；torchtitan 默认几乎不重算矩阵乘法，并支持激活 offload；整 block 编译与 H100 上的 Float8 已从 torchtitan 移除；CUDA graph 支持 PP。账本也重算了几处：候选 A、B 的激活按交错 1F1B 第一个 stage 实际在途的层数计，每卡约 55 GB 与 66 GB；Megatron 的 DP 通信按默认的 fp32 梯度归约计；TP8 + FSDP128 的通信按 torchtitan 梯度累积期间的三档开关分别给出；预期 MFU 写明七项相加约 48%、另留 0.59 s 余量后目标 42%；`mfu_breakdown.py` 改为按 kernel 的发射位置区分前向与反向。

[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)把一个训练任务拆成了四种状态，[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)把并行策略拆成了"复制还是切分"的选择，[《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)把三个框架拆成了"一个 bf16 参数的一生"。这些是零件。本篇把零件装回去：拿到一份模型规格和一份集群规格，坐下来算出一组配置，跑起来，然后面对那个所有人都会遇到的数字——**MFU 比预期低了 10 个点**。

配置一个千卡任务没有搜索空间可以穷举。TP、PP、DP、CP 四个维度、micro-batch、重计算策略、重叠开关、精度、编译，任意组合都要几分钟到几十分钟才能跑出一个 MFU 数字，一千张卡一小时的成本以万美元计。所以配置不是"试出来"的，而是**算出来、再用少量实验校准**的：先用显存账和通信量排除掉放不下和明显亏的组合，剩下两三个候选，各跑一段基准，用 profiler 看损失在哪，再决定。本篇前半部分是这套推导，后半部分是这套校准。

校准的核心是一张"MFU 损失账"。一个 step 的时间由七类东西组成：算力真正干活的时间、流水线气泡、没被计算盖住的通信、重计算多算的那部分、等数据、kernel 本身没跑到峰值、CPU 发射跟不上 GPU，以及有一张卡拖慢所有人。MFU 从 42% 掉到 32%，缺的 10 个点一定分布在这七项里；每一项在 torch.profiler 或 Nsight 的时间线上都有各自的形状和测法。把每一项标上价，才知道先改哪一个。

本篇要回答总纲提出的核心问题：

> **一个 70B dense 模型，1024 张 H100（128 节点 × 8 卡），序列长 8192，global batch 4M token。TP、PP、DP 各多少？[^q0] micro-batch 多大？[^q1] 要不要重计算？[^q2] 预期 MFU 多少？[^q3] 跑出来只有 32%，缺的 10 个点去了哪里？[^q4]**

依照系列惯例，本篇的数字分三类：

- 硬件数字一律取公开标称值：H100 SXM bf16 dense 989 TFLOPS、HBM 80 GB、NVLink 单向 450 GB/s、每 GPU 一张 400 Gb/s 网卡即 50 GB/s。
- 推导出的显存与时间是账本数字，不是实测。
- 第六章那张"32% 是怎么来的"的表是**构造的示例**，用来演示拆解方法，不是任何一台集群的实测。

源码以 Megatron Core 0.21.0、torchtitan v0.5.0、DeepSpeed 0.20.4、PyTorch 2.16.0 为准。

## 一、总览

本篇按**配置的时间顺序**组织：先把一组配置算出来（第二至四章），再把它跑起来、让通信藏进计算（第五章），然后用 profiler 把实测与预期的差距拆成七项并逐项处置（第六、七章），最后把定版的配置留痕（第八章）。下图里三个菱形是要做判断的地方，也是链上三处会折回去改配置的位置：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从一份规格算出配置，跑起来、拆差距、处置，最后定版留痕；三个菱形是会折回去改配置的地方
flowchart TB
    IN["<b>输入：模型规格与集群规格</b><br/>• N、L、h、a、s<br/>• 卡数、节点内卡数、每卡显存<br/>• NVLink 与网卡带宽"]
    subgraph CFG["先算出一组配置（第二到四章）"]
        direction TB
        PAR["<b>四步定并行度（第二章）</b><br/>• TP 锁在 NVLink 域内并开 SP<br/>• PP 放下参数与在途激活<br/>• DP 用满剩下的卡<br/>• CP 只为长序列"]
        BATCH["<b>定 micro-batch 与梯度累积（第三章）</b><br/>• B 由训练配方给定，不可动<br/>• m = B / (d × b)<br/>• b 小 kernel 短，b 大显存与气泡涨"]
        MEM{"每卡显存<br/>放得下吗？"}
        RC["<b>加激活重计算或 offload（第四章）</b><br/>• 按多花的算力从少到多加<br/>• 每档记下多花的 FLOP"]
        PAR -->|"并行度定了才知道每卡摊多少"| BATCH
        BATCH --> MEM
        MEM -- "放不下" --> RC
        RC -->|"重计算改了显存与算力，回去重算"| BATCH
    end
    subgraph TUNE["跑起来，再把差距拆开处置（第五到七章）"]
        direction TB
        OVL["<b>打开重叠开关（第五章）</b><br/>• DP：bucket 与反向、参数 all-gather 与下一次前向<br/>• TP：分块流水，前提是开 SP<br/>• PP：isend/irecv"]
        BASE["<b>跑基准：100 个稳态 step 加一份 trace</b><br/>• step 时间的中位数与 p95<br/>• token/s、MFU、峰值显存"]
        OK{"MFU 到预期区间了吗？"}
        BRK["<b>七项损失拆解（第六章）</b><br/>• 气泡、未重叠通信、重计算<br/>• 数据等待、kernel 效率、CPU 发射<br/>• straggler"]
        FIX{"超支的是哪一类？"}
        HW["<b>隔离坏节点后重跑</b><br/>• 开训前的体检脚本<br/>• 把坏节点换掉"]
        PERF["<b>再榨一层：融合、FP8、编译（第七章）</b><br/>• 融合是无风险基线<br/>• FP8 只快 GEMM<br/>• CUDA graph 只治 CPU 发射"]
        OVL -->|"开关打开，先存一份基准"| BASE
        BASE --> OK
        OK -- "没到" --> BRK
        BRK --> FIX
        FIX -- "配置错误" --> OVL
        FIX -- "硬件" --> HW
        HW --> BASE
        OK -- "到了" --> PERF
    end
    LOCK["<b>定版与留痕（第八章）</b><br/>• 配置进版本控制<br/>• 改一个变量、前后各跑一次基准<br/>• 变更表"]
    IN --> PAR
    MEM -- "放得下" --> OVL
    FIX -- "结构或 batch 不对" --> PAR
    PERF -->|"这份配置要跑几周"| LOCK
    LOCK -->|"第二章的推导与第六章的拆解做成工具，先在 8 卡上验证"| LED["<b>train-ledger：8 卡测七项、外推到 1024 卡（第九章）</b><br/>• sweep：TP × 重计算 × CUDA graph 的配置矩阵<br/>• mfu_breakdown.py 把 trace 按七项分桶<br/>• extrapolate.py 用账本把比率搬到千卡"]
    classDef dec fill:#fff7e0,stroke:#c8a038;
    classDef act fill:#e8f2ff,stroke:#3d6fb4;
    classDef out fill:#e8f5e9,stroke:#2e7d32;
    class MEM,OK,FIX dec;
    class PAR,BATCH,RC,OVL,BRK,PERF act;
    class IN,BASE,HW,LOCK out;
    classDef led fill:#f3e5f5,stroke:#6a1b9a;
    class LED led;
```

**说明**：

- **输入：模型规格与集群规格**：$$N$$、$$L$$、$$h$$、$$a$$、$$s$$ 与卡数、节点内卡数、每卡显存、两条链路的带宽。这十来个数决定了后面每一步的可选集。
- **四步定并行度**（[第二章](#二从规格推配置70b--1024-h100-的完整推导)）：顺序固定为 TP → PP → DP → CP，因为每一步的上限由上一步的结果决定。
- **定 micro-batch 与梯度累积**（[第三章](#三global-batchmicro-batch-与梯度累积)）：$$B$$ 是算法参数，配置只能决定它怎么被切成 $$d \times b \times m$$。
- **每卡显存放得下吗**：唯一的硬约束。放不下只有两条路——加重计算，或退回去换一组并行度。
- **加激活重计算或 offload**（[第四章](#四激活重计算与-offload)）：用算力或 PCIe 带宽换显存，所以改完要回到上一步重算 batch 与气泡。
- **打开重叠开关**（[第五章](#五通信与计算的重叠)）：三类通信各有各的重叠机制和前提，开关打开不等于重叠发生。
- **跑基准**：同一份数据、同一个 seed、100 个稳态 step，外加一份 trace。没有这份存档，后面的拆解无从比较。
- **MFU 到预期区间了吗**：预期区间是算出来的（第二章第 7 节），不是拍的；偏离多少决定要不要开始拆。
- **七项损失拆解**（[第六章](#六mfu-损失的七项拆解)）：一份 trace 测前六项、多 rank 测第七项，每一项在时间线上有自己的形状。
- **超支的是哪一类**：配置错误回到重叠开关，结构或 batch 不对回到并行度，硬件问题交给隔离——这个分叉决定了修复成本的量级。
- **隔离坏节点后重跑**：profiler 只能指出 straggler 存在，修它要换硬件。
- **再榨一层：融合、FP8、编译**（[第七章](#七融合低精度与-torchcompile)）：放在前面几项都正常之后做，顺序颠倒就是在给一份错配置加速。
- **定版与留痕**（[第八章](#八配置纪律)）：千卡任务要跑几周，配置会被改几十次，不留痕就无法归因。
- **train-ledger：8 卡测七项、外推到 1024 卡**（[第九章](#九train-ledger在-8-卡上测七项损失外推到-1024-卡)）：在 8 卡上跑配置矩阵、用脚本把 trace 拆成七项，测到的比率再借《并行策略全景》的账本外推成第二章的千卡预算。

第 4 节那张决策流程图是"四步定并行度"这一步的放大。

### 1. 本篇用到的记账符号与结论

[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)与[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)建立的符号，本篇只用下面这些，在此复述以求自洽：

| 符号 | 含义 |
|---|---|
| N | 参数量（个）；N_bytes 为某精度下的参数字节数 |
| N_t · N_p · N_d · N_c | 张量并行 / 流水线并行 / 数据并行 / 上下文并行的并行度；正文中常写作 t, p, d, c |
| s · b · h · a · L | 序列长 · micro-batch 内序列数 · 隐藏维 · 注意力头数 · 层数 |
| m | 每个 step 每条流水线上的 micro-batch 数（= 梯度累积步数） |
| B | global batch（序列数）；B_tok = B·s 为 token 数 |

Table: 本篇用到的符号

三条结论：

- **每参数 16 字节**：bf16 参数 2 + bf16 梯度 2 + fp32 主参数 4 + Adam 一阶矩 4 + 二阶矩 4。Megatron 默认用 fp32 累积梯度（`--accumulate-allreduce-grads-in-fp32`），梯度项变成 4 字节，合计 18；本篇按 Megatron 的路径用 18，按 FSDP2 的路径用 16。
- **每 token $$6N$$ FLOP**（前向 2、反向 4），再加因果注意力的 $$6Lhs$$。推导见《训练任务的状态解剖》的[「算力账：6N 与注意力项」](/training-state-anatomy-memory-and-mfu.html#六算力账6n-与注意力项)；$$N$$ 只算参与 GEMM 的参数，不含输入 embedding。Megatron `megatron/training/training.py` 的 `num_floating_point_operations()` 与 torchtitan `torchtitan/models/common/flops.py` 都按这个口径算。MFU 按 PaLM 论文的定义，不计重计算的 FLOP。

- **每层激活**：Korthikanti et al. 2022 给出无并行时每层 $$sbh\left(34 + 5\frac{as}{h}\right)$$ 字节；TP 加序列并行后除以 $$t$$；用 FlashAttention 后 $$5as/h$$ 项基本消失，本篇取 $$34sbh/t$$，再乘 1.2 换成 Llama 式层（SwiGLU + GQA 的系数是 40.5，推导见《训练任务的状态解剖》）。**流水线气泡率** $$\frac{p-1}{m}$$，交错（interleaved）调度下再除以每卡的虚拟 stage 数 $$v$$。

四种并行的每 step 每卡通信量（[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)的五元组只取"量"这一列）：

| 并行方式 | 通信量 | 说明 |
|---|---|---|
| DP（all-reduce 梯度） | ≈ 2 N_local 个元素，按梯度精度计字节 | 走节点间；可与反向重叠 |
| DP + ZeRO-1（reduce-scatter+all-gather） | ≈ 2 N_local 个元素：梯度 RS 一次（Megatron 默认 fp32，4 字节）+ bf16 参数 AG 一次（2 字节），合计 6 N_local 字节 | 同上；all-gather 可与下一个前向重叠 |
| ZeRO-3 / FSDP（默认每个 micro-batch 一遍） | ≈ 3 N_local 个元素 × m | 前向 all-gather、反向 all-gather + reduce-scatter；AG 按 bf16、RS 按 fp32 计字节；累积期间可推迟归约、不重新分片（第二章第 4 节） |
| TP + SP（每层每 micro-batch） | 8 × (t-1)/t × sbh × 2 字节 | 走 NVLink；前向 2 AG + 2 RS，反向同 |
| PP（每个 stage 边界每 micro-batch） | 2 × sbh × 2 / t 字节 | 走节点间；量最小，延迟敏感 |

Table: 四种并行的每 step 每卡通信量

其中 N_local 是这张卡上持有的参数（被 TP、PP 切过之后的份额）。

### 2. 配置问题的形状

一个千卡配置有四个自由度和三类约束：

| 项 | 内容 |
|---|---|
| 自由度 | TP · PP · DP · CP 的乘积 = 卡数<br/>micro-batch b<br/>重计算策略<br/>（EP 仅 MoE） |
| 约束 1 | 显存：静态状态 + 在途激活 + 8 GB 开销 ≤ 80 GB<br/>8 GB 是 CUDA context、NCCL buffer、库 workspace 与分配器碎片的预留，约占 80 GB 的一成 |
| 约束 2 | 通信：每类通信量 / 对应链路带宽 ≪ 计算时间，且能被重叠 |
| 约束 3 | 算法：global batch 由训练配方定，不是性能参数 |

Table: 千卡配置的自由度与约束

三类约束的地位不同：

1. **显存是硬约束**：放不下就是放不下。
2. **通信是软约束**：超了只是慢。
3. **global batch 是外部给定的**：配置只能决定它怎么被切成 micro-batch。

所有推导都是在这三条边界内找 MFU 的最大值。

### 3. 本篇涉及的旋钮与量

配置面上来回说的那些名词，一半是人定的旋钮，一半是旋钮决定出来的量。它们住在不同的地方、活不同的时长、也不是都看得见：

| 对象 | 谁决定 / 创建 | 活在哪一侧 | 活多久 | 谁能看见 | 本篇章节 |
|---|---|---|---|---|---|
| global batch $$B$$ | 训练配方（算法侧）给定 | CPU 侧的配置对象，每个 rank 一份相同副本 | 整个训练期恒定（只有 batch 渐增期例外） | 全部 rank 一致 | 三 |
| micro-batch $$b$$ | 配置者按显存、气泡与 kernel 粒度定 | CPU 侧配置 → 决定每次前向张量的第一维 | 一个 micro-batch 的前向加反向 | 同一 DP 副本内的全部 rank | 三 |
| 梯度累积步数 $$m$$ | 由 $$B$$、$$d$$、$$b$$ 算出（Megatron `get_num_microbatches()`、torchtitan `gradient_accumulation_steps`） | CPU 侧调度循环的计数器 | 一个 step | 本 rank 的调度器 | 三 |
| 在途激活 | autograd 在前向时保存 | GPU HBM | 从该层前向到它的反向；1F1B 下第一个 stage 要扛 $$p$$ 个 micro-batch 的量，交错调度下更多（第二章第 3 节） | 本 rank 的 autograd 图 | 二、四 |
| 重计算时重做出来的中间值 | 反向里 checkpoint 重放前向产生 | GPU HBM | 一层（或一组层）的反向之内 | 只有这一段反向 | 四 |
| 优化器分片（fp32 主参数 + 两个动量） | 分布式优化器在初始化时按 DP 组切分 | GPU HBM，常驻 | 整个训练期 | 本 DP 组内只有这一个 rank 持有这一份 | 二 |
| 梯度 bucket | DDP 包装模型时从一段连续 buffer 里切出视图（Megatron `_ParamAndGradBuffer`） | GPU HBM，常驻；内容每 step 刷新 | buffer 整个训练期常驻，一个 bucket 的内容活到它的 reduce-scatter 完成 | 本 DP 组 | 五 |
| 流水线气泡 | 由 $$p$$、$$m$$、$$v$$ 与 stage 是否均衡决定，不由人直接设 | 表现为 GPU 计算 stream 上的空闲 | 集中在每个 step 的 warmup 与 cooldown 两段，稳态里没有 | profiler 时间线上看得见：只有 SendRecv、没有计算 kernel | 二、六 |
| profiler trace | `torch.profiler` 在指定的那几个 step 导出 | CPU 侧的一个 JSON 文件 | 落盘后长期保存，是基准对比的凭据 | 只采样了的那几个 rank | 六、八 |

Table: 本篇的旋钮与量：谁决定、活在哪、活多久、谁能看见

表里前三行是**人定的旋钮**，中间五行是**旋钮决定出来的量**，最后一行是**观测这些量的材料**。一个配置改动引起的连锁反应就是沿这张表往下走：动 $$b$$ 会同时改掉 $$m$$、在途激活和气泡，所以第三章会把这三者放在一张表里一起看。

### 4. 决策流程

四步里每一步的上限各有来源，定完之后剩下的卡才是下一步的可选集：

![四步定并行度的判据：每一步的上限由什么决定、定完之后还剩多少卡给下一步](/img/in-post/thousand-gpu-configuration-parallel-config-decision-flow.svg)

**说明**（细节分别在后面各章）：

- **TP**（[第二章](#二从规格推配置70b--1024-h100-的完整推导)）：上限是 NVLink 域的卡数；开序列并行后激活也除以 $$t$$。
- **PP**（第二章）：决定每卡参数份额与在途激活。$$p$$ 越大显存越松、气泡越大，所以先用交错调度压气泡，而不是先加 $$m$$。
- **DP**（第二章）：用满剩下的卡；选 ZeRO-1 还是 ZeRO-3 / FSDP，看的是每卡每 step 的 token 数。
- **CP**（第二章）：只在 $$s$$ 大到一层激活或注意力放不下时启用。
- **micro-batch 与重计算**（[第三章](#三global-batchmicro-batch-与梯度累积)、[第四章](#四激活重计算与-offload)）：先按不重计算算一遍显存，放不下时再按多花算力从少到多的顺序加重计算。
- **算账与跑基准**（[第六章](#六mfu-损失的七项拆解)）：账本负责筛到两三个候选，基准与 profiler 负责在候选之间定夺。

### 5. 三框架在"配置面"上的对照

同一件事三个框架各有各的名字，本篇正文以 Megatron 和 torchtitan 为主：

| 配置项 | Megatron Core 0.21.0 | DeepSpeed 0.20.4 | torchtitan v0.5.0 |
|---|---|---|---|
| 并行度 | `--tensor-model-parallel-size`<br/>`--pipeline-model-parallel-size`<br/>`--context-parallel-size` | TP 用 AutoTP 或模型侧实现；PP 用 `PipelineModule`<br/>ZeRO stage 决定 DP 形态 | `ParallelismConfig.tensor_parallel_degree` / `pipeline_parallel_degree` / `data_parallel_shard_degree` / `data_parallel_replicate_degree` / `context_parallel_degree` |
| micro-batch | `--micro-batch-size` / `--global-batch-size`<br/>m 由 `num_microbatches_calculator` 算 | `train_micro_batch_size_per_gpu` / `gradient_accumulation_steps` | 按 token 数定：`TrainingConfig.num_tokens_per_microbatch_per_dp_rank` / `num_tokens_per_train_step`<br/>PP 的 micro-batch 个数是 `num_pp_microbatches` |
| 重计算 | `TransformerConfig.recompute_granularity` / `recompute_method` / `recompute_num_layers` / `recompute_modules` | `activation_checkpointing` 段（`partition_activations`、`cpu_checkpointing`） | `activation_remat`：`None` / `DefaultActivationRematConfig` / `FullActivationRematConfig` / 自己点名 region（`activation_remat.py`） |
| 重叠 | `DistributedDataParallelConfig.overlap_grad_reduce` / `overlap_param_gather`<br/>`ModelParallelConfig.tp_comm_overlap` / `overlap_p2p_comm` | ZeRO `overlap_comm`<br/>`stage3_prefetch_bucket_size` | FSDP2 隐式预取 + `set_modules_to_forward_prefetch`<br/>`AsyncTensorParallelTransform` |
| 编译 / 低精度 | `--fp8`（TE）<br/>`cuda_graph_impl` | DeepCompile：`compile.deepcompile`（默认关） | `LocalCompileConfig`（只编译小函数）<br/>`disable_accelerator_graphs`（CUDA graph 默认开）<br/>MXFP8 / NVFP4 要 Blackwell |

Table: 三框架在配置面上的对照

DeepSpeed 这一列后文只在第七章展开 DeepCompile：它的配置面是 JSON，概念与 Megatron 的 ZeRO-1 一致，重计算沿用 `deepspeed/runtime/activation_checkpointing/checkpointing.py`，读者按对照表映射即可。

### 6. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 从规格推配置 | 70B / 1024 H100 的四步推导：TP → PP → DP → CP<br/>三个候选<br/>推导表<br/>预期 MFU 与 step 时间 |
| 三 | global batch、micro-batch 与梯度累积 | 三个量的关系 · micro-batch 的两头约束 · 三框架里它们叫什么 |
| 四 | 激活重计算与 offload | 三种策略的代价 · Megatron 参数族 · `torch.utils.checkpoint` 与 torchtitan 按 region 的重计算 · offload |
| 五 | 通信与计算的重叠 | DP reduce · TP 通信 · PP p2p 各自怎么重叠 · 重叠失败的五种原因 |
| 六 | MFU 损失的七项拆解 | 每项的现象、在 profiler 时间线上的形状、测法与处置 · 回答"缺的 10 个点" |
| 七 | 融合、低精度与编译 | TE FP8 · 融合 kernel · `torch.compile` 编译到哪一层：Local Compile 与 DeepCompile · CUDA graph |
| 八 | 配置纪律 | 版本控制 · 前后基准 · 变更留痕 |
| 九 | train-ledger：8 卡测七项、外推到 1024 卡 | `sweep/` 配置矩阵<br/>`mfu_breakdown.py` 七项分桶与应看到的定性规律<br/>`extrapolate.py` 外推到 1024 卡 |
| 十 | 本文小结 | 要点 · 源码位置 |
| 十一 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、从规格推配置：70B / 1024 H100 的完整推导

![70B 放进 1024 张 H100 的四步：TP、PP、DP、CP 各定了什么，以及最终的五元组与预期 MFU 区间](/img/in-post/thousand-gpu-configuration-70b-four-steps.svg)

### 1. 输入

模型取 Llama 3 70B 的结构：$$L=80$$、$$h=8192$$、$$a=64$$（8 个 KV 头）、FFN 中间维 28672（SwiGLU）、词表 128256，$$N \approx 70.6\text{B}$$，其中输入 embedding 约 1.05B。集群 128 节点 × 8 张 H100 SXM，节点内 NVSwitch，每 GPU 一张 400 Gb/s 网卡。序列长 $$s=8192$$，global batch $$B_{tok} = 4\text{Mi} = 4{,}194{,}304$$ token，即 $$B = 512$$ 条序列。

三个与配置无关的数：

- **静态状态总量**：$$70.6\text{B} \times 18 \approx 1.27\text{ TB}$$（Megatron 路径）；平均到 1024 卡是 1.24 GB/卡——只要状态被充分切分，静态状态不是问题；问题在于**怎么切**决定通信量。
- **每 step FLOP**：每 token $$6 \times 69.5\text{B} + 6 \times 80 \times 8192 \times 8192 \approx 4.17 \times 10^{11} + 0.32 \times 10^{11} = 4.49 \times 10^{11}$$；每 step $$4.49 \times 10^{11} \times 4.19 \times 10^6 \approx 1.88 \times 10^{18}$$。分到 1024 卡、按 989 TFLOPS 标称，**理论下限 1.86 s/step**。MFU 42% 对应 4.43 s/step、约 95 万 token/s；32% 对应 5.81 s/step、约 72 万 token/s。
- **每层每 micro-batch 激活**（$$b=1$$、TP=8 + SP、FlashAttention）：$$34 \times 8192 \times 8192 / 8 \approx 285\text{ MB}$$。34 是标准层（GELU、FFN 宽 $$4h$$）的系数；Llama 式层的 SwiGLU 要存四份 $$3.5h$$ 宽的中间量，《训练任务的状态解剖》推出 70B 的系数是 40.5，约为 34 的 1.2 倍，所以账本里的激活都乘 1.2，每层每 micro-batch 约 342 MB。

### 2. 第一步：TP

上限是 NVLink 域：8。取 $$t=8$$ 后每卡持有 $$N/8 = 8.8\text{B}$$ 参数（PP 再往下切）。TP 通信量：每层每 micro-batch 前向两次 all-gather 加两次 reduce-scatter、反向同样四次，每次搬 $$(t-1)/t \times sbh \times 2 \approx 117\text{ MB}$$，每层每 micro-batch 约 0.94 GB。这个量只能放在 NVLink 上：按 450 GB/s 标称单向带宽，一层一个 micro-batch 要 2 ms 多；一个 step 的总量取决于 PP 和 m（见推导表），是 TP 必须与 GEMM 重叠的原因。

要不要 $$t=4$$？$$t=4$$ 把 TP 通信减半，但每卡参数翻倍，逼着 PP 加深、气泡变大，且 8 卡节点里 4 卡一组会让两组 TP 共享 NVSwitch 却各自跑 PP 的 p2p 出节点。在 8 卡 NVLink 节点上 dense 70B 的常规选择是 $$t=8$$，本篇沿用。开 `--sequence-parallel`（torchtitan 默认 `enable_sequence_parallel=True`）。

### 3. 第二步：PP

$$t=8$$ 后，PP 决定每卡的参数份额 $$N/(8p)$$ 和在途激活。三个候选：

| 候选 | 每卡参数 | bf16 参数 | fp32 梯度 | 优化器分片 (ZeRO-1) | 静态合计 | 每 stage 层数 | 在途层数 | 激活 (×1.2) | logits + 开销 | 总计 |
|---|---|---|---|---|---|---|---|---|---|---|
| C TP8/PP1/DP128 | 8.8 B | 17.6 GB | 35.3 GB | 8.8B×12/128 = 0.8 GB | 53.7 GB | 80 | 80（一次一个 micro-batch） | 27.4 GB | 8 GB | ~89 GB ✗ |
| B TP8/PP2/DP64 | 4.4 B | 8.8 GB | 17.6 GB | 4.4B×12/64 = 0.8 GB | 27.3 GB | 40 | 90（9 个 chunk × 10 层） | 30.8 GB | 8 GB | ~66 GB ✓ |
| A TP8/PP4/DP32 | 2.2 B | 4.4 GB | 8.8 GB | 2.2B×12/32 = 0.8 GB | 14.1 GB | 20 | 95（19 个 chunk × 5 层） | 32.5 GB | 8 GB | ~55 GB ✓ |

Table: PP 的三个候选：每卡参数与激活

在途激活看的是第一个 stage 稳态里同时存着多少层的激活。非交错 1F1B 下它最多存 $$p$$ 个 micro-batch，每个 micro-batch 存本 stage 的 $$L/p$$ 层，合计正好 $$L = 80$$ 层，与 $$p$$ 无关。下一步要用的交错调度（$$v = 4$$）存得更多：Megatron 的 `get_pp_rank_microbatches()` 给第一个 stage 安排 $$(p-1) \times 2 + (v-1) \times p$$ 个 chunk 的 warmup 前向，稳态再多一个，每个 chunk 是 $$L/(pv)$$ 层。候选 A 是 $$3 \times 2 + 3 \times 4 + 1 = 19$$ 个 chunk × 5 层 = 95 层，候选 B 是 $$1 \times 2 + 3 \times 2 + 1 = 9$$ 个 chunk × 10 层 = 90 层。激活列 = 在途层数 × 285 MB × 1.2。**PP 不减少激活总量**：每卡少存了层，却要多存 micro-batch；真正减少激活的是 micro-batch、SP、CP 和重计算。"logits+开销"包括最后一个 stage 的 logits（$$s \times V \times 6 / t \approx 0.8\text{ GB}$$，bf16 一份 fp32 一份）、CUDA context、多个 communicator 的 NCCL buffer、分配器碎片，按 8 GB 预留。

候选 C 不开重计算放不下；候选 A、B 都放得下且**不需要重计算**。这是本篇第一个实质结论：70B / 8192 / 1024 卡这个规格，用 TP8 + PP2 或 PP4，micro-batch 1，激活是放得下的，重计算不是必需的。

### 4. 第三步：DP，以及 ZeRO-1 还是 FSDP

$$d = 1024 / (8p)$$：候选 A 是 32，B 是 64。每条流水线每 step 处理 $$B/d$$ 条序列，$$b=1$$ 时 $$m = B/d$$：A 是 16，B 是 8。

候选 A 的三个维度在 128 个节点上的排布（Megatron `initialize_model_parallel()` 默认 `order="tp-cp-ep-dp-pp"`，TP 变化最快、PP 最慢；torchtitan 的 DeviceMesh 维度顺序 `pp, dp, cp, tp` 结果相同）：

![候选 A 在 128 个节点上的 rank 排布](/img/in-post/thousand-gpu-configuration-candidate-a-rank-layout.svg)

**说明**：

- 一个格子 = 一个 TP 组：节点内 8 卡，走 NVSwitch（0.94 GB/层/micro-batch）。
- 一列 = 一条流水线：节点 k → 32+k → 64+k → 96+k，p2p 走节点间网卡。
- 一行同号 GPU = 一个 DP 组：32 个节点的第 i 张卡，reduce-scatter / all-gather 走节点间网卡；共 8×4 = 32 个 DP 组，每组 32 个 rank。
- v=4 交错时 stage 0 持有层 1–5 / 21–25 / 41–45 / 61–65，其余 stage 类推。

这张图解释了后面所有通信量为什么落在哪条链路上：

- TP 的 300 GB/step 全部在格子内的 NVSwitch 上；
- PP 的 p2p 只在纵向相邻两格之间；
- DP 的 13.2 GB/step（fp32 梯度归约）横跨一行的 32 个节点，且 32 个 DP 组同时在跑，每张网卡都被自己那一组占用。

气泡率：A 非交错 $$3/16 = 18.8\%$$，B 是 $$1/8 = 12.5\%$$——都太高。交错调度取 $$v=4$$（A 每 chunk 5 层，B 每 chunk 10 层）：A 降到 $$3/64 = 4.7\%$$，B 降到 $$1/32 = 3.1\%$$。Megatron 用 `--num-virtual-stages-per-pipeline-rank 4`（或 `--num-layers-per-virtual-pipeline-stage`），调度在 `megatron/core/pipeline_parallel/schedules.py` 的 `forward_backward_pipelining_with_interleaving()`；PyTorch 侧是 `torch/distributed/pipelining/schedules.py` 的 `ScheduleInterleaved1F1B`，torchtitan 通过 `pipeline_parallel_schedule = "Interleaved1F1B"` 选它。

DP 的通信：ZeRO-1（Megatron 的分布式优化器 `--use-distributed-optimizer`）每 step 每卡 reduce-scatter 一次梯度、all-gather 一次更新后的 bf16 参数，各约 $$N_{local}$$ 个元素。Megatron 默认用 fp32 累积并归约梯度，字节数是 $$N_{local} \times (4 + 2)$$：A 是 2.2B × 6 ≈ 13.2 GB、B 是 26.5 GB，按 50 GB/s 网卡分别是 0.26 s 和 0.53 s，占 4.43 s 目标的 6% 和 12%，两段都能重叠（第五章）。加 `--grad-reduce-in-bf16` 后梯度在 bf16 里累积和归约，降到 8.8 GB / 0.18 s 和 17.6 GB / 0.35 s，梯度 buffer 也减半（A 省 4.4 GB、B 省 8.8 GB），代价是 $$m$$ 个 micro-batch 的梯度在 bf16 里累加。

为什么不用 FSDP 代替 PP？torchtitan 的自然写法是 TP8 + FSDP128（候选 C 的 FSDP 版）：静态状态 $$70.6\text{B} \times 16 / 1024 \approx 1.1\text{ GB}$$，没有气泡；$$m = 512/128 = 4$$，一次只有一个 micro-batch 在途，激活是 80 层 × 285 MB × 1.2 ≈ 27.4 GB。代价在通信：每卡持有 TP 份额 $$N_{local} = 8.82\text{B}$$ 个参数，all-gather 一遍是 bf16 的 17.65 GB，reduce-scatter 一遍按 torchtitan 默认的 fp32 归约（`PrecisionConfig.reduce_dtype="float32"`）是 35.3 GB。一个 step 做几遍，取决于梯度累积期间的开关。`torchtitan/training_engine.py` 的 `_forward_backward_body()` 在打开 `fsdp_defer_gradient_reduction` 时，只在最后一个累积步调 `set_requires_gradient_sync(True)` 与 `set_reshard_after_backward(True)`，前面的累积步都是 False：

| 档 | 开关 | 每 step 次数 | 节点间通信 / 卡 | 按 50 GB/s | 每卡显存 |
|---|---|---|---|---|---|
| ① 默认 | `fsdp_defer_gradient_reduction=False` | AG 2m = 8<br/>RS m = 4 | 4 × (17.65 + 17.65 + 35.3) ≈ 282 GB | 5.6 s | 1.1 + 27.4 + 8 ≈ 37 GB |
| ② 推迟归约 | `fsdp_defer_gradient_reduction=True` | AG m + 1 = 5<br/>RS 1 | 5 × 17.65 + 35.3 ≈ 124 GB | 2.5 s | 再加常驻的未分片 fp32 梯度 35.3 GB，≈ 72 GB |
| ③ 再加前向后不重新分片 | 再加 `fsdp_reshard_after_forward="never"` | AG 1<br/>RS 1 | 17.65 + 35.3 ≈ 53 GB | 1.1 s | 再加常驻的完整 bf16 参数 17.65 GB，≈ 89 GB ✗ |
| ③ 且按 bf16 归约 | 再加 `reduce_dtype="bfloat16"` | AG 1<br/>RS 1 | 17.65 + 17.65 ≈ 35 GB | 0.7 s | 未分片梯度减半，≈ 72 GB |

Table: TP8 + FSDP128 每 step 每卡的通信与显存（m = 4）

**说明**：

- **① 的次数**：每个 micro-batch 前向前 all-gather 一遍、前向后释放（`reshard_after_forward` 在不开 PP 时默认为 True），反向前再取一遍，反向后 reduce-scatter 并释放。
- **② 的次数**：前 3 个累积步的反向结束后既不归约也不释放参数，所以下一个 micro-batch 的前向不用再取；但前向结束后仍按默认释放，下一次反向又要取一遍。第 1 个前向取 1 次、4 个反向各取 1 次，共 5 次；梯度在未分片的 fp32 buffer 里累加（FSDP2 让未分片梯度用 `reduce_dtype`），最后一个反向才 reduce-scatter 一次。
- **③ 的次数**：前向后也不释放，第 1 个前向取一次之后完整参数一直留在卡上，直到最后一个反向结束。

三档的结论不同。① 的 5.6 s 比约 3 s 的实际计算还长，怎么重叠都要多出 2 s 以上。② 的 2.5 s 大半能藏进计算，但最后一个反向（约 0.5 s）要盖住 0.7 s 的 fp32 reduce-scatter，显存也到了 72 GB。③ 的通信降到 0.7–1.1 s，可以藏住，代价是要么放不下（89 GB），要么改成 bf16 归约后贴着 80 GB 线（72 GB，8 GB 开销已算在内）。即使取 ③，每卡通信量 35–53 GB 仍多于候选 A 的 13.2 GB 和候选 B 的 26.5 GB，换来的只是省掉 0.09–0.14 s 的气泡。根本原因是**每卡每 step 只有 4096 个 token**：参数切分的通信量按参数算，不随 token 数摊薄；PP 先把每卡参数再除以 $$p$$，ZeRO-1 每 step 只搬一遍。HSDP 把 all-gather 限制在节点内能救一部分，但节点内 8 卡已经被 TP 占了。Llama 3 405B 也是这个算术：8K 序列那一档在 16384 张卡上用 TP8 / CP1 / PP16 / DP128，先用 PP16 把每卡参数降到 TP 份额的 1/16，DP 这一维才用 FSDP，并且前向后不重新分片。

### 5. 第四步：CP

$$s = 8192$$、TP8 + SP 之后一层的激活 285 MB，注意力用 FlashAttention 不存 $$s^2$$ 的分数矩阵，CP 没有必要。到 $$s \ge 32\text{K}$$，激活每层过 1 GB、注意力的计算占比从 7% 升到约四分之一，才需要 CP 把序列切到多卡（Megatron `--context-parallel-size`，torchtitan `context_parallel_degree`）；CP 的卡从 $$d$$ 里扣，走 NVLink 还是节点间取决于 c 放在哪一层。通信随实现不同：Megatron 传的是 K/V，torchtitan 在 K/V all-gather 与 Ulysses 的 all-to-all 之间选。本篇 $$c = 1$$。

### 6. 推导表

| 项目 | 候选 A | 候选 B | 备注 |
|---|---|---|---|
| TP / PP / DP / CP | 8 / 4 / 32 / 1 | 8 / 2 / 64 / 1 | t·p·d = 1024 |
| 虚拟 stage v | 4（每 chunk 5 层） | 4（每 chunk 10 层） | 交错 1F1B |
| micro-batch b | 1 | 1 | b=2 时 m 减半、在途层数不变，激活翻倍：A ~87 GB、B ~97 GB，都要重计算 |
| 每流水线序列数 B/d | 16 | 8 |  |
| 梯度累积步 m | 16 | 8 | m = B/(d·b) |
| 气泡率 (p-1)/(m·v) | 4.7% | 3.1% |  |
| 每卡静态状态 | 14.1 GB | 27.3 GB | ZeRO-1，fp32 梯度累积 |
| 每卡激活（不重计算） | 32.5 GB | 30.8 GB | 285 MB × 在途层数（A 95、B 90）× 1.2 |
| 每卡激活（选择性重计算） | ≈ 32.5 GB | ≈ 30.8 GB | FlashAttention 下 core_attn 已无 s² 项，几乎不省 |
| 每卡激活（全量重计算） | 95 × 16.8 MB ≈ 1.6 GB | 90 × 16.8 MB ≈ 1.5 GB | 只存每层输入 sbh·2/t，不用乘 1.2 |
| 每卡总显存（不重计算） | ~55 GB | ~66 GB | 含 8 GB logits/开销 |
| DP 通信 / step / 卡 | 13.2 GB → 0.26 s | 26.5 GB → 0.53 s | fp32 梯度 RS + bf16 参数 AG，50 GB/s 网卡；可重叠<br/>`--grad-reduce-in-bf16` 时 8.8 / 17.6 GB |
| TP 通信 / step / 卡 | 0.94 GB × 20 层 × 16 = 300 GB | 0.94 GB × 40 层 × 8 = 300 GB | NVLink 450 GB/s → 0.67 s；须与 GEMM 重叠 |
| PP p2p / step / 卡 | 16 × 2 × 16.8 MB × v = 2.1 GB | 8 × 2 × 16.8 MB × v = 1.1 GB | 量小，延迟敏感 |
| 理论计算时间 / step | 1.86 s | 1.86 s | 1.88e18 / 1024 / 989e12 |
| 预期 step 时间 | 4.3–4.5 s | 4.3–4.5 s | 见下节 |
| 预期 MFU 区间 | 41–43% | 41–43% | 七项相加约 48%，另留 0.59 s 余量后目标 42% |

Table: 候选 A 与候选 B 的推导表

A 与 B 的差别在于把显存换成了 DP 通信：B 每卡多 13 GB 静态状态（在途激活少 1.7 GB，总计多约 11 GB）、DP 通信翻倍、气泡略低。两者都是合理的起点。本篇后文以 A 为主线，因为它的显存余量允许后续加 CP 或把 $$s$$ 拉长而不必重新设计。

这套过滤可以在 CPU 上枚举一遍：TP 取 {1, 2, 4, 8}、PP 取整除 L 的值、CP 取 {1, 2}、DP 补满 1024，在途层数按上面的交错规则数（$$v$$ 取不超过 4、且整除每 stage 层数的最大值），按同一张显存公式过滤——`large-scale-training/07_config_toys.py config` 的输出：

<details markdown="1"><summary>07_config_toys.py config：39 组枚举里 12 组过显存线</summary>

```text
===== config =====
70B / 1024 H100，L=80，b=1，过滤口径：static + 在途激活（不重计算，×1.2）+ 8 GB 开销 < 80 GB
 tp  pp   dp  cp  v    m layers | static GB  act GB total GB
  8   8    8   2  2   64    115 |       7.4    19.7     35.1
  8   4   16   2  4   32     95 |      14.1    16.3     38.3
  8  16    4   2  1  128    155 |       4.1    26.5     38.7
  8   2   32   2  4   16     90 |      27.3    15.4     50.7
  8   4   32   1  4   16     95 |      14.1    32.5     54.6  <- 候选 A
  8   8   16   1  2   32    115 |       7.4    39.4     54.8
  4   8   16   2  2   32    115 |      14.1    39.4     61.4
  8  16    8   1  1   64    155 |       4.1    53.0     65.2
  8   2   64   1  4    8     90 |      27.3    30.8     66.1  <- 候选 B
  4   4   32   2  4   16     95 |      27.3    32.5     67.8
  4  16    8   2  1   64    155 |       7.4    53.0     68.5
  8   1   64   2  1    8     80 |      53.7    13.7     75.4

通过过滤 12/39 组；TP8/PP1/DP128（候选 C）89.1 GB 越界
b=2 时候选 A：m=8，在途 95 层，总计 87.1 GB
b=2 时候选 B：m=4，在途 90 层，总计 96.9 GB
```

</details>

表按总显存从小到大排，候选 A、B 都过线。排在 A 前面的四组都开了 CP = 2，$$s = 8192$$ 用不着；排在 A、B 之间的几组 PP 更深或 TP 更小。表只过滤不打分，因为气泡、通信、余量各占多少权重没有统一的口径。候选 C 越界，$$b = 2$$ 时 A、B 也都越界。

### 7. 预期 MFU 区间是怎么来的

"预期 step 时间"一行不是拍的，是按第六章的七项各给一个正常范围加出来的：

| 项 | 正常范围（占理论计算时间 1.86 s 的倍数或绝对值） | 候选 A 的预期 |
|---|---|---|
| kernel 效率 | GEMM 达峰 70–75%，非 GEMM kernel 再占 15–20% | → 计算实际耗时 ≈ 1.86 / 0.62 ≈ 3.0 s，比理论多 1.14 s |
| PP 气泡 | 气泡率 × 前后向时间 | 3.0 × 4.7% ≈ 0.14 s |
| 未重叠通信 | TP 未盖住部分 0.2–0.4 s；DP 尾部 0.05–0.1 s | ≈ 0.3–0.5 s |
| 重计算 | 不开为 0<br/>选择性（core_attn）+2.4% FLOP<br/>全量 +33% FLOP | 0 |
| 数据等待 | 应为 0；预取够深时 < 0.05 s | ≈ 0 |
| CPU 发射开销 | 每 step 0.1–0.3 s（b=1 时 kernel 小而多） | ≈ 0.2 s |
| straggler | 健康集群 < 2% | ≈ 0.1 s |
| 七项合计 |  | 3.0 + 0.14 + 0.3–0.5 + 0.2 + 0.1 ≈ 3.7–3.9 s（中值 3.84 s）→ MFU 47–50% |\n| 七项之外的余量 | 优化器 step、日志、stage 不均衡、抖动 | 0.59 s（约占 4.43 s 的 13%） |\n| 预期 |  | 4.3–4.5 s → MFU 41–43%；设计目标 4.43 s = 42% |

Table: 预期 step 时间的七项加法

七项相加只到 3.84 s 左右，MFU 约 48%，这是一切顺利时的数。另留的 0.59 s 不属于任何一项，是给优化器 step、日志、stage 不均衡这些没有单列的时间和抖动的余量，所以预期区间取 41–43%、设计目标 42%。这张预算表的作用不是给出精确数字，而是给出**每一项的正常范围**——第六章拿实测去对照它，超出范围的那几项就是要改的。Llama 3 论文在 8K–16K 张 H100 上报告 38–43%，Megatron-LM 论文在 A100 上报告 52%；1024 卡 70B dense 做到 42% 是合理目标，做不到 35% 说明有明确的问题。

## 三、global batch、micro-batch 与梯度累积

### 1. 三个量的关系

$$
B = d \times b \times m
$$

![global batch 的积木：一格 micro-batch，m 格叠成一个 DP 副本的一步，d 列拼成 global batch](/img/in-post/thousand-gpu-configuration-batch-blocks.svg)

三个量的身份完全不同：

1. **$$B$$ 是算法参数**：由训练配方定，与卡数无关。卡数变了只能动 $$d$$ 和 $$m$$，不能动 $$B$$。
2. **$$b$$ 是性能参数**：每次前向喂进去的序列数，由显存与 GEMM 效率决定。
3. **$$m$$ 是前两者的商**：它同时是 PP 的 micro-batch 数和梯度累积步数——**在 PP 下这两个概念是同一个数**。Megatron 的 `megatron/core/num_microbatches_calculator.py` 的 `get_num_microbatches()` 返回的就是它；torchtitan 按 token 数算，把两者拆开：`num_tokens_per_train_step // (num_tokens_per_microbatch_per_dp_rank × num_pp_microbatches × dp)` 是梯度累积步数，每个累积步里再走 `num_pp_microbatches` 个流水 micro-batch，两者之积才是这里的 $$m$$；不能整除时直接报错。

等价性有个条件：梯度累积里每一步的 loss 要按累积步数平均，否则梯度会大 $$m$$ 倍。CPU toy 实测（`07_config_toys.py accum`）：

```text
一次 b=16 大 batch 的 loss = 1.018233
micro-batch × 16 累积：每步 loss/16 累加梯度，再一次 opt.step()
两种走法参数最大误差 = 7.45e-09（只有浮点累加顺序的差别）
注意：不除 16 的话梯度是均值的 16 倍——累积里 loss 必须按步数平均
```

### 2. micro-batch 的两头约束

$$b$$ 小的问题不在 GEMM 形状。TP8 + SP 下每卡只存 $$s \cdot b / t = 1024b$$ 个 token 的激活，但进线性层之前先 all-gather 回整条序列，所以 $$b=1$$ 时 GEMM 的 M 维已经是 $$s \cdot b = 8192$$，乘的权重是 $$8192 \times 3584$$（FFN 中间维 28672 / 8），H100 跑得满。$$b$$ 小的代价是 kernel 短、个数多：每个 micro-batch 的 kernel 数与 $$b$$ 无关，一个 step 的 kernel 数随 $$m$$ 反比于 $$b$$，每个 kernel 的时长随 $$b$$ 变短，非 GEMM 小 kernel 与 CPU 发射开销的占比上升（第六章第 7 节）。

$$b$$ 大的问题是**激活与气泡**。激活随 $$b$$ 线性增长（候选 A 的 $$b=2$$ 激活到 65 GB、总计约 87 GB）；$$m = B/(d \cdot b)$$ 随 $$b$$ 反比缩小，气泡率 $$\frac{p-1}{m v}$$ 随之上升——$$b=2$$ 让候选 A 的 $$m$$ 从 16 掉到 8，气泡从 4.7% 翻到 9.4%。把 $$b$$ 从 1 拨到 4，两个候选的三个量一起动：

| $$b$$ | GEMM M 维（AG 后 $$s \cdot b$$） | A：$$m$$ | A：气泡 v=1 → v=4 | A：每卡显存 | B：$$m$$ | B：气泡 v=1 → v=4 | B：每卡显存 |
|---|---|---|---|---|---|---|---|
| 1 | 8192 | 16 | 18.8% → 4.7% | ~55 GB | 8 | 12.5% → 3.1% | ~66 GB |
| 2 | 16384 | 8 | 37.5% → 9.4% | ~87 GB ✗ | 4 | 25% → 6.3% | ~97 GB ✗ |
| 4 | 32768 | 4 | 75% → 18.8% | ~131 GB ✗ | 2 | 50% → 12.5% | ~145 GB ✗ |

Table: micro-batch 大小对气泡与显存的影响

显存按在途层数算：$$b = 2$$ 时 $$m$$ 减半，但第一个 stage 在途的 chunk 数仍是 19（A）和 9（B），激活翻倍；$$b = 4$$ 时 $$m$$ 小到 warmup 排不满，A、B 在途都是 80 层。

所以这组规格下不重计算只能取 $$b = 1$$，$$b = 2$$ 要配按层重计算（第四章第 1 节）。"用更大的 micro-batch 提高 GEMM 效率"在这里本来就不需要——$$b = 1$$ 时 M 已是 8192；$$b$$ 再大，收益只剩把 kernel 拉长、摊薄 CPU 发射，而这条路在 PP 下被显存和气泡堵死：要它就得减小 $$p$$（候选 B）或不用 PP（FSDP，通信见第二章第 4 节）。这是三个约束互相牵制最直接的例子。

![micro-batch 的两头约束：b 太小 kernel 短、CPU 发射占比高，b 太大激活涨、气泡翻；不重计算时可行区只剩 b 等于 1](/img/in-post/thousand-gpu-configuration-microbatch-bounds.svg)

序列打包（[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)）是绕开这个矛盾的手段之一：$$b=1$$ 但一条"序列"里装多个文档，M 维不变、token 利用率上去。Megatron 的 `--micro-batch-size 1` 配 packed sequence 是标准写法（`arguments.py` 里有对应断言：sequence packing 要求 micro_batch_size 为 1）。

### 3. batch 渐增

训练配方常要求前期用小 global batch。Megatron 的 `--rampup-batch-size <start> <increment> <samples>`（`megatron/training/config/training_config.py` 的 `rampup_batch_size` 字段，已标记 deprecated 并指向 `step_batch_size_schedule`）让 $$B$$ 按 sample 数线性增长，$$m$$ 随之变化——意味着渐增期的气泡率比稳态高，MFU 曲线前段偏低是正常的，不要在渐增期做基准对比。

## 四、激活重计算与 offload

### 1. 三种策略与代价

| 策略 | 存什么 | 省多少激活 | 多算多少 |
|---|---|---|---|
| 全量 (full) | 每层（或每 N 层）的输入 sbh·2/t | 每层 285 MB → 16.8 MB（约 94%） | 反向前重做整层前向：+1 次前向 ≈ +33% FLOP，MFU 不计、HFU 计 |
| 选择性 (selective) | 存 GEMM 的输入输出，重算注意力 softmax 等便宜的部分（Korthikanti et al. 2022） | 论文设定下约 60%；FlashAttention 下 s² 项已不存在，几乎不省 | Megatron 的 core_attn 重算注意力核心（QKᵀ、softmax、PV）的前向：+2.4% FLOP（$$s = 8192$$，因果 mask） |
| 按层 N | 前 N 层全量重计算，其余不重计算 | N/L_stage × 94% | N/L_stage × 33% |

Table: 三种重计算策略与代价

选择性重计算的论点是：注意力的 softmax、dropout、分数矩阵占激活的大头（$$5as/h$$ 项）但算力占比小，重算它们几乎不花时间。这个论点在 FlashAttention 普及后要重新审视：FlashAttention 本身就不存分数矩阵，反向时在 kernel 内重算，所以"重算注意力"的收益已经被 kernel 拿走了，选择性重计算剩下的收益很小。Megatron 的 `recompute_modules` 默认仍是 `["core_attn"]`，在 TE fused attention 下开它的收益要用 `torch.cuda.memory_stats` 实测确认，否则只是多花了 2.4% 算力。

按层 N 是显存"差一点"时最经济的手段。候选 A 若把 $$b$$ 提到 2，激活到 65 GB、总计约 87 GB，超了约 7 GB。Megatron 的 `recompute_method="block"` 在每个虚拟 stage 里只重算前 `recompute_num_layers` 层：取 1，每卡 4 个 chunk 各重算 1 层，即每卡 20 层里重算 4 层。在途的 95 层里有 19 层（每个在途 chunk 的第一层）只存输入，每层从 $$570\text{ MB} \times 1.2 \approx 684\text{ MB}$$ 降到 34 MB，省 $$19 \times 650\text{ MB} \approx 12\text{ GB}$$，总计降到约 75 GB；多算 $$4/20 \times 33\% \approx 6.7\%$$ FLOP——比全量重计算便宜五倍。

![三种重计算策略的激活显存与额外计算对比，附 toy recompute 的实测比例](/img/in-post/thousand-gpu-configuration-recompute-bars.svg)

toy `recompute` 在一个标准 Transformer 块上量三种策略：朴素注意力（分数矩阵物化、不带 mask）、4h GELU MLP，$$s = h = 512$$。激活字节用 `saved_tensors_hooks` 量（同一份存储只计一次），FLOP 用 `FlopCounterMode` 量。选择性只重算 `core_attn`（QKᵀ、softmax、PV），对应 Megatron 的 selective。两种重计算各跑两遍：整段重放对应 Megatron 的 checkpoint，early stop 是 PyTorch 非重入 checkpoint 的默认行为：

```text
     none: 反向期保存的激活  116.0 MiB（100.0%），FLOP  45.10 G（100.0%）
selective: 反向期保存的激活   84.0 MiB（ 72.4%），FLOP  47.24 G（104.8%）  整段重放
selective: 反向期保存的激活   84.0 MiB（ 72.4%），FLOP  46.17 G（102.4%）  early stop
     full: 反向期保存的激活   12.0 MiB（ 10.3%），FLOP  60.13 G（133.3%）  整段重放
     full: 反向期保存的激活   12.0 MiB（ 10.3%），FLOP  55.83 G（123.8%）  early stop
```

**说明**：

- **选择性省的是分数矩阵**：朴素注意力把 softmax 输出 $$[b, a, s, s]$$ 存下来，选择性重计算省掉它，激活降到 72.4%。正文的 70B 配置用 FlashAttention，本来就不存它，所以那里选择性几乎不省。
- **选择性多算 4.8%**：注意力两个矩阵乘法的前向是每 token $$4sh$$，整层前向加反向是 $$72h^2 + 12sh$$，$$s = h$$ 时比值是 $$4 / 84 \approx 4.8\%$$；正文 70B 用因果 mask、$$s = h$$，减半为 2.4%。
- **全量多算 33.3%**：整段重放多一次前向，与正文的全量行一致。early stop 只多算 23.8%：反向需要的张量一凑齐就停，块末尾的 PV 与 fc2 不再重算。

### 2. Megatron 的参数族

Megatron 把重计算配置放在 `megatron/core/transformer/transformer_config.py` 的 `TransformerConfig` 里，CLI 参数由 `megatron/training/argument_utils.py` 的 `ArgumentGroupFactory` 从 dataclass 字段自动生成（字段名下划线换连字符），所以 `arguments.py` 里只看得到几个手写的兼容项：

| 字段 / CLI | 含义 |
|---|---|
| recompute_granularity --recompute-granularity | None / 'selective' / 'full' |
| recompute_method --recompute-method | 'uniform'（每 recompute_num_layers 层为一组重算）/ 'block'（每 stage 只重算前 N 层） |
| recompute_num_layers --recompute-num-layers | uniform 时每组层数<br/>block 时每 stage 重算的层数<br/>selective 时必须为 None |
| recompute_modules --recompute-modules | selective 时重算哪些子模块：core_attn / moe_act / layernorm / mla_up_proj / mlp / moe / shared_experts |
| distribute_saved_activations --distribute-saved-activations | 把保存的激活沿 TP 组切分（与 SP 互斥） |
| --recompute-activations | arguments.py 里的快捷方式，等价于 --recompute-granularity selective |
| --checkpoint-activations | 已废弃，arguments.py 会报错并提示改用上面两个 |

Table: Megatron 重计算的参数族

`transformer_config.py` 的 `__post_init__` 做了全部合法性检查，三条最常撞上的是：

- `full` 必须配 `recompute_method` 与 `recompute_num_layers`；
- `selective` 不能带 `recompute_num_layers`；
- `recompute_modules` 里出现 `moe_act` 时要求 grouped GEMM。

实现入口在 `megatron/core/transformer/transformer_block.py` 的 `TransformerBlock`，它调用 `megatron/core/recompute.py` 转发的 `checkpointed_forward()`（定义在 `megatron/core/activation_policy/recompute/recompute.py`，`uniform` 与 `block` 两种分组也在这里），底层是 `megatron/core/tensor_parallel/random.py` 的 `checkpoint()`（`CheckpointFunction`，负责保存并恢复 TP 的 RNG 状态，这是 Megatron 不直接用 `torch.utils.checkpoint` 的原因），或在 TE 可用时用 TE 的 checkpoint。

PP 下还有一个细粒度旋钮：`ModelParallelConfig.num_microbatches_with_partial_activation_checkpoints`——只对前若干个 micro-batch 做重计算（它们在 1F1B 里存活最久），`schedules.py` 的 `forward_step()` 通过 `checkpoint_activations_microbatch` 参数传入。它没有 CLI 参数（`arguments.py` 的 exclude 列表里明确列出），要在代码里设。

### 3. `torch.utils.checkpoint` 与 torchtitan 按 region 的重计算

PyTorch 的 `torch/utils/checkpoint.py` 有两条路径：`use_reentrant=True` 的 `CheckpointFunction`（旧路径，一个 autograd Function 包住整段前向，不支持 `torch.autograd.grad`、与 FSDP 的 hook 有兼容问题）和 `use_reentrant=False` 的非重入路径（用 saved-tensor hooks 实现，推荐）。选择性重计算的接口是 `CheckpointPolicy` 枚举（`MUST_SAVE / PREFER_SAVE / MUST_RECOMPUTE / PREFER_RECOMPUTE`）和 `create_selective_checkpoint_contexts(policy_fn)`，policy 函数按 op 决定存还是重算。`set_checkpoint_early_stop()` 控制重计算是否在拿到所需张量后提前停止。

按 op 决定有一个难处：policy 函数只看得到 `aten::mm` 这样的算子名，看不出这个 mm 是 attention 投影还是路由门。torchtitan 换了一种划分：模型代码给有意义的一段计算起名字，叫 region，例如 `attention.wo.linear` 是一次矩阵乘法，`attention.wo.tp_reduce` 是紧跟着的那次 reduce-scatter；配置只要按名字说这段是保存还是重算。底层是 `torch_remat` 包，仍以 Transformer block 为单位做 checkpoint。

![一个 Llama block 前向的 14 步在四种策略下的去处：不重计算时全部存 GPU；默认策略重算两个 norm、RoPE 与 SwiGLU 激活，其余存 GPU；offload 示例把 block 输入与 attention 的各 region 搬到 CPU；全量策略只存 block 输入](/img/in-post/thousand-gpu-configuration-remat-regions.svg)

配置在 `torchtitan/distributed/activation_remat.py`，常用的四种写法是：

| 写法 | 存什么 | 重算什么 |
|---|---|---|
| `activation_remat=None` | autograd 需要的全部 | 无 |
| `DefaultActivationRematConfig()` | 所有 region | region 之外的 norm、RoPE、激活函数；MoE 的专家 `w13` 投影 |
| `FullActivationRematConfig()` | 每个 block 的输入 | 整个 block，包括矩阵乘法与 TP 通信 |
| `ActivationRematConfig(save_regions=[…], recompute_regions=[…])` | 点名的 region | 其余 |

Table: torchtitan 的四种重计算写法

**说明**：

1. **默认策略在 dense 模型上几乎不多算**：矩阵乘法和 TP 通信都有 region 名，全部保存，重算的只有逐元素运算。它和 Megatron 的 selective 目标不同：Megatron 重算 `core_attn`，torchtitan 恰好把 attention 存下来。
2. **差一点放不下时，点名重算**：从 `save_regions=["*"]` 开始，把最占显存的 region 逐个加进 `recompute_regions`。`BlockRematOverride(blocks=["layers.0", …])` 可以只改某几层，对应上一节的「按层 N」。
3. **先量再选**：`torch_remat` 的 `collect_trace()` 能列出每个 region 保留了多少字节，不用猜。

官方 recipe 里 `llama3_8b()` 用默认策略，`llama3_70b()` 用 `FullActivationRematConfig` 配 TP8——这个默认值对 8 卡是合理的（70B 在 8 卡 TP8 上没有 PP 和 DP 可分显存，只能全量重算），但不是千卡的答案。

### 4. 激活 offload

重计算用算力换显存，offload 用 PCIe 带宽换显存：前向把激活拷到 CPU pinned memory，反向拷回。H100 的 PCIe 5.0 x16 单向约 64 GB/s 标称，一层约 342 MB（285 MB × 1.2）来回要约 11 ms；一层一个 micro-batch 的前向加反向，按标称峰值算是 $$1.86 / (20 \times 16) \approx 5.8$$ ms，按 62% 的实际效率约 9 ms。也就是说整层激活全搬，PCIe 一直占满也跟不上，所以 H100 上通常只挑一部分激活搬，并且只在显存实在放不下时才划算。Megatron 提供两层实现：`ModelParallelConfig.cpu_offloading` 加 `cpu_offloading_num_layers`（`--cpu-offloading-num-layers N`，设了就自动置 `cpu_offloading=True`；`transformer_config.py` 检查它与 PP 和 `recompute_granularity` 互斥），以及细粒度版 `fine_grained_activation_offloading` 加 `offload_modules`（`core_attn / attn_proj / expert_fc1 / moe_act / attn_norm / mlp_norm / qkv_linear` 等，实现在 `megatron/core/pipeline_parallel/fine_grained_activation_offload.py`）。PyTorch 原生是 `torch/autograd/graph.py` 的 `save_on_cpu` saved-tensor hooks。把选择性重计算放进 `save_on_cpu` 里会直接抛 `RuntimeError`，要给 `checkpoint()` 传 `respect_saved_tensors_hooks=` 说清楚想要哪种行为。

torchtitan 的激活 offload（`torchtitan/distributed/activation_offload.py`）是重计算策略的一部分：每个保留下来的 region 除了「存 GPU」，还可以选「搬到 CPU」。官方 recipe `llama3_8b_activation_offload()` 搬走 block 输入和 attention 的全部 region：

```python title="torchtitan_recipes/models/llama3.py：llama3_8b_activation_offload() 的核心配置"
config.activation_remat = DefaultActivationRematConfig(
    offload_block_input=True,
    offload_regions=["attention.*"],
    block_overrides=[
        BlockRematOverride(blocks=[last_block], offload_block_input=False, offload_regions=[]),
    ],
)
```

- **搬运时机**：一个 block 是一组。前向结束后用单独的 stream 拷到 CPU 的 pinned memory，下一个 block 前向完成后释放显存；反向走到后一个 block 时提前拷回。
- **最后一个 block 不搬**：它的前向与反向之间只隔着 loss，没有别的计算可以盖住拷贝。
- **小张量不搬**：不到 1 MiB 的跳过。

recipe 的注释给出一组实测：4 张 GB300、FSDP、每 rank 8K token，开 CUDA graph 并绑定 NUMA，峰值显存少 8.4 GiB，吞吐不变。这组数字不能搬到 H100：GB300 的 CPU–GPU 走 NVLink-C2C，每个方向约 200 GB/s，是 PCIe 5.0 x16 的三倍；H100 上的收益要自己测。

还有一个名字相近的开关，搬的不是激活：`parallelism.fsdp_enable_cpu_offloading` 把 FSDP 的参数、梯度和优化器状态放到 CPU，不能与 TP 或 CP 同开。

本篇的 70B 配置不需要 offload；它的位置是长序列（$$s \ge 64\text{K}$$）或单机微调这类显存极端受限的场景。

## 五、通信与计算的重叠

### 1. DP 梯度 reduce 与反向的重叠

反向是从最后一层往前算的，第 $$L$$ 层的梯度算完时前面 $$L-1$$ 层还在算——这段时间足够把第 $$L$$ 层的梯度 reduce 出去。实现上把参数按反向顺序分到若干 bucket，一个 bucket 的梯度全部就位就发一次 reduce-scatter。Megatron 在 `megatron/core/distributed/distributed_data_parallel_config.py` 的 `DistributedDataParallelConfig` 里有全部旋钮：`overlap_grad_reduce`（`--overlap-grad-reduce`）、`bucket_size` / `num_buckets`（`--ddp-bucket-size` / `--ddp-num-buckets`）、`pad_buckets_for_high_nccl_busbw`（把 bucket 补到 $$2^{16}$$ 的倍数，因为 ring 算法的每卡消息是 bucket_size/dp_size，对齐才有高 busbw）、`average_in_collective`。分布式优化器之后的参数 all-gather 同理与**下一个 step 的前向**重叠：`overlap_param_gather`（`--overlap-param-gather`），`align_param_gather` 让各 PP stage 同时发起以免互相等。

> [!NOTE] Java 经验参照：梯度 bucket 与带缓冲的输出流
>
> `BufferedOutputStream` 把一串小写攒成一大块再落盘，摊薄的是每次系统调用的固定开销；梯度 bucket 攒的是一串小张量，摊薄的是每次集合通信的启动延迟和 ring 算法在小消息上跑不满的带宽——"攒够一批再发一次"这一层是一样的。
>
> 两处不一样。一是这段缓冲不是可以随时换掉的数组：`_ParamAndGradBuffer` 在 DDP 包装模型时就分配好一整段连续显存，每个 bucket 只是它上面的一个视图，大小定下来就不改了。二是"刷"不能 fire-and-forget：优化器更新之前必须等全部 bucket 的通信完成，所以 bucket 大小不只影响吞吐，还决定反向结束后有多少通信没有计算可盖——它既是吞吐旋钮，也是延迟旋钮。

有一个陷阱：梯度累积期间不能 reduce。$$m$$ 个 micro-batch 只有最后一个的反向该触发通信，前 $$m-1$$ 个要关掉——Megatron 在 `schedules.py` 里通过 `no_sync_func` / `disable_grad_sync()` / `enable_grad_sync()` 做这件事；FSDP2 是 `set_requires_gradient_sync(False)`（`torch/distributed/fsdp/_fully_shard/_fully_shard.py` 的 `FSDPModule`），并可用 `set_reshard_after_backward(False)` 让累积期间不重新分片参数、省掉下一次 all-gather。**重叠只在最后一个 micro-batch 的反向里发生**，这段窗口约占一个 step 计算的 $$\frac{2}{3m}$$——$$m$$ 越大，窗口相对越短、越紧。交错调度稍好一些：每个 chunk 在自己最后一个 micro-batch 的反向结束后就可以归约，窗口约是第一个 stage 的 cooldown 段（候选 A 是 18 个 chunk 的反向，约 0.5 s），盖得住 0.18 s 的 fp32 reduce-scatter。同一根时间轴上一个 step 的两条 stream（以 4 个 bucket 为例）：

![一个 step 内计算与通信两条 stream 的时间轴](/img/in-post/thousand-gpu-configuration-compute-comm-two-streams-timeline.svg)

RS = reduce-scatter 梯度，AG = all-gather 更新后的参数；bucket 按反向顺序编号（b3 是最后几层，最先算完）。

**说明**：

1. 前 $$m-1$$ 个 micro-batch 通信流是空的。
2. 最后一个 bucket（b0，最前面几层）算完时反向已经结束，它的 reduce-scatter 没有计算可以盖，是必然暴露的尾部（第二章第 7 节预算里的"DP 尾部 0.05–0.1 s"）。
3. all-gather 要等优化器更新完，所以它盖住的是**下一个 step** 的前向：前向从第 1 层开始算，b0 恰好也是第 1 层附近的参数，顺序天然匹配。
4. b0 自己的 all-gather 盖不住。默认配置（`overlap_param_gather` 打开、`align_param_gather` 不开）下，`DistributedOptimizer.step_with_ready_grads()` 不发 all-gather；下一 step 第一个模块的前向 pre-hook 调 `_ParamAndGradBucketGroup.finish_param_sync()`，发现 b0 还没发出，当场发出并等它完成，然后才异步发出 b1。所以头部也暴露一个 bucket 的 all-gather，从 b1 起才与前向重叠。

### 2. TP 通信与 GEMM 的重叠

TP 的 all-gather / reduce-scatter 夹在 GEMM 之间，数据依赖是直接的：reduce-scatter 的输入就是 GEMM 的输出，all-gather 的输出就是下一个 GEMM 的输入，没有"前面还在算别的"可以借。重叠只能靠**把 GEMM 和通信都切成块**：GEMM 沿 M 维分成若干片，第 $$i$$ 片算完就开始通信，同时算第 $$i+1$$ 片。这需要 GEMM kernel 与通信 kernel 的细粒度协作。

Megatron 走 Transformer Engine 的 userbuffers：`ModelParallelConfig.tp_comm_overlap`（`--tp-comm-overlap`），细项 `tp_comm_overlap_ag / tp_comm_overlap_rs / tp_comm_overlap_rs_dgrad / tp_comm_bulk_*`，`--tp-comm-overlap-cfg` 指向每层每 GEMM 的 YAML 配置。torchtitan 用配置变换 `AsyncTensorParallelTransform`（`torchtitan/config/transform/async_tensor_parallel.py`）：把 `ColumnParallelLinear` / `RowParallelLinear` 换成 `AsyncColumnParallelLinear` / `AsyncRowParallelLinear`，它们的前向是一个融合算子，把 all-gather + matmul、matmul + reduce-scatter 在算子内部切块流水，走 symmetric memory，不经过编译器。打开它要同时传 `disable_inplace_wgrad_accum=True`，因为融合算子自己算 wgrad，不能原地累加。两者都要求 SP 开着（否则通信是 all-reduce，没法分块流水），都只对足够大的 GEMM 有收益——M 太小时分块后每片都跑不满 SM。

### 3. PP 点对点与计算的重叠

1F1B 稳态里每个 stage 每个时间片做一个前向、一个反向，同时要收上游的激活、发下游的激活、收下游的梯度、发上游的梯度。四个 p2p 的量都小（16.8 MB），但如果同步等，每次都是一个网络往返的延迟。Megatron 的 `ModelParallelConfig.overlap_p2p_comm`（默认开，`--no-overlap-p2p-communication` 关）让 `schedules.py` 用 `isend/irecv` 先发再算、算完再 wait；`batch_p2p_comm` 把四个操作打包成一次 `batch_isend_irecv`，与 `overlap_p2p_comm` 互斥。`torch/distributed/pipelining/schedules.py` 的 `_PipelineScheduleRuntime` 系列（`ScheduleInterleaved1F1B`、`ScheduleInterleavedZeroBubble`、`ScheduleZBVZeroBubble`、`ScheduleDualPipeV`）把通信和计算都当作调度动作显式排列，重叠是调度表的一部分。

### 4. 重叠失败的常见原因

重叠开关打开不等于重叠发生。profiler 时间线上通信 kernel 与计算 kernel 不并行，通常是这五种原因之一：

| 现象 | 原因 | 处置 |
|---|---|---|
| DP 的 reduce-scatter 全部堆在反向结束后 | overlap 没开；或 bucket 太大（一个 bucket 覆盖半个模型） | 开 overlap_grad_reduce；bucket 调到 每卡消息 ≥ 拐点大小 即可，不要更大 |
| 一个 bucket 一发就等它完成 | 通信 stream 与计算 stream 之间有多余的同步 | 查 .item()、torch.cuda.synchronize()、日志里的 tensor 打印 |
| 通信 kernel 与计算 kernel 交替而不并行 | 通信 kernel 占了太多 SM，计算 kernel 没有 SM 可用；或计算 kernel 把 SM 占满，通信 kernel 排不进去 | 减 NCCL channel 数；或让 GEMM 留出 SM（TE userbuffers 的做法） |
| TP 的 all-gather 每次都暴露 | 没开 SP（通信是 all-reduce，不可分块）；或 M 太小 | 开 SP<br/>b 或 s 加大<br/>确认 tp_comm_overlap / async TP 实际生效（看日志） |
| p2p 有等待但两边都空闲 | 相邻 stage 的 micro-batch 顺序不一致、或 stage 层数不均 | 查 pipeline 布局；用 --decoder-first/last-pipeline-num-layers 平衡 |
| CPU 侧发射慢，通信虽异步但发得晚 | 每个 step 几千个小 kernel，Python 跟不上 GPU | 第六章第 7 节<br/>CUDA graph<br/>融合 |

Table: 重叠失败的常见原因与处置

关于第三条：GPU 上通信与计算"并行"的前提是两种 kernel 同时驻留在 SM 上。NCCL kernel 每个 channel 占一个 block，几十个 channel 就是几十个 SM；H100 有 132 个 SM，计算 kernel 若是按满 SM 设计的 GEMM，两者只能轮流。这是本系列不展开的 NCCL 侧细节，但它是"重叠没发生"最难查的一种：时间线上两类 kernel 看起来是并行发起的，实际是串行执行的，只有看每个 kernel 的实际时长是否比单独跑时变长才能确认。

## 六、MFU 损失的七项拆解

### 1. 总账与测法总则

$$
\text{MFU} = \frac{T_{ideal}}{T_{step}}, \qquad T_{step} = T_{ideal} + \sum_{i=1}^{7} \Delta_i
$$

$$T_{ideal}$$ 是模型 FLOP 除以标称峰值（候选 A：1.86 s），七个 $$\Delta_i$$ 是本章的七项。每一项的测法都基于同一份材料：**一个 step 的 torch.profiler 时间线**（Chrome trace JSON），要求 `ProfilerActivity.CUDA` 开着、`record_shapes=True`、覆盖至少一个完整的 `ProfilerStep#N` 区间。torchtitan 的 profiler 默认关闭，要显式配 `Profiler.Config(trace=KinetoTraceProfiler.Config(freq=…, warmup=…, active=…))`（`torchtitan/observability/profiler.py`），打开后带 `record_shapes=True` 并导出 Chrome trace；Megatron 用 `--use-pytorch-profiler --profile-step-start 10 --profile-step-end 12 --profile-ranks 0 8 16`（`megatron/training/config/common_config.py` 的 `ProfilingConfig`），或 `--profile` 走 Nsight Systems 的 `cudaProfilerStart/Stop` 区间。

时间线上要看的只有三条泳道：计算 stream 上的 kernel、通信 stream 上的 NCCL kernel（名字以 `ncclDevKernel_` 开头，`SendRecv` 是 p2p，`AllGather / ReduceScatter / AllReduce` 是集合通信）、以及 CPU 线程上的 op 与 `cudaLaunchKernel`。七项就是这三条泳道上七种不同的**空隙形状**：

| 项 | 时间线上的形状 | 测量 |
|---|---|---|
| 1 PP 气泡 | 计算 stream 空，通信 stream 上只有 SendRecv 在等 | p2p 独占时间（无计算 kernel 并行的 SendRecv 时长） |
| 2 未重叠通信 | 计算 stream 空，通信 stream 上是 AllGather/ReduceScatter | 集合通信独占时间 |
| 3 重计算 | 反向里出现与前向同形状的 GEMM/attention kernel | 按发射位置分前向、反向：反向发射的 GEMM 时间 − 2 × 前向发射的 GEMM 时间（正值部分），加反向发射的注意力前向 kernel |
| 4 数据等待 | 两个 step 之间、CPU 线程停在 DataLoader.__next__，GPU 全空 | step 边界处的 GPU 空隙 ∩ DataLoader op 区间 |
| 5 kernel 效率 | kernel 都在跑，但每个 GEMM 的 FLOP/时长 低于峰值；非 GEMM 多 | 计算 kernel 总时长 − T_ideal − 重计算 |
| 6 CPU 发射开销 | 计算 stream 有细碎空隙，CPU 线程在忙（Python / aten 调度） | GPU 全空 且 不在 DataLoader 中 的空隙 |
| 7 straggler | 集合通信 kernel 时长 ≫ 字节数/带宽；跨 rank 计算时间不一致 | 同一 stage 的多 rank trace：最慢 rank 的计算时长 − 本 rank 的，以本 rank 暴露的集合通信时间为上限 |

Table: 时间线上的各项开销与测法

表里的七种形状两两之间容易混：4 与 6 都是"GPU 全空"，只差 CPU 线程当时在干什么；2 与 7 都是"通信 kernel 很长"，只差是带宽不够还是在等别人；3 与 5 都是"计算 kernel 在跑"，只差反向里有没有多出一份前向。把时间线上任意一段空隙归到某一项，走的是下面这棵判定树：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 240}}}%%
%% 图：一段空隙归到七项的判定树：先看计算 stream，再看通信 kernel 是 SendRecv 还是集合通信，GPU 全空时看 CPU 线程停在哪
flowchart TB
    S["<b>取一段 step 内的时间片</b><br/>看三条泳道：计算 / 通信 / CPU"] --> Q1{"计算 stream 有 kernel 在跑？"}
    Q1 -- "是" --> Q5{"反向区间 GEMM 时长<br/>超过前向的 2 倍？"}
    Q5 -- "是，超出部分" --> R3["③ 重计算"]
    Q5 -- "否" --> R5["<b>⑤ kernel 效率</b><br/>GEMM 达峰率 + 非 GEMM 时长"]
    Q1 -- "否" --> Q2{"通信 stream 有 NCCL kernel？"}
    Q2 -- "是" --> Q3{"kernel 名是 SendRecv？"}
    Q3 -- "是" --> R1["① PP 气泡"]
    Q3 -- "否，集合通信" --> Q4{"时长 ≈ 字节数 / 带宽？"}
    Q4 -- "是" --> R2["② 未重叠通信"]
    Q4 -- "否，远超" --> R7["<b>⑦ straggler</b><br/>多 rank trace 比计算时长确认"]
    Q2 -- "否，GPU 全空" --> Q6{"CPU 线程停在 DataLoader？"}
    Q6 -- "是" --> R4["④ 数据等待"]
    Q6 -- "否，在 Python / aten 调度" --> R6["⑥ CPU 发射开销"]
    classDef q fill:#fff7e0,stroke:#c8a038;
    classDef r fill:#e8f2ff,stroke:#3d6fb4;
    class Q1,Q2,Q3,Q4,Q5,Q6 q;
    class R1,R2,R3,R4,R5,R6,R7 r;
```

前六项一个 rank 的 trace 就能测；第七项需要多个 rank。[第九章](#九train-ledger在-8-卡上测七项损失外推到-1024-卡)的 `mfu_breakdown.py` 实现的就是这张表。Nsight Systems 的对应做法：`nsys profile --capture-range=cudaProfilerApi -t cuda,nvtx`，用 `nsys stats --report cuda_gpu_kern_sum` 拿 kernel 分类汇总，用 NVTX（Megatron `--nvtx-ranges`）标出前向/反向/优化器区间；Nsight 的优势是能看到 SM 占用率和多进程的同一时间轴，劣势是文件大、不能按 Python 栈归因。

### 2. PP 气泡

理论值 $$\frac{p-1}{mv} \times T_{fb}$$，$$T_{fb}$$ 是一个 step 全部前向加反向的时间。时间线上气泡出现在 step 开头（warmup：前 $$p-1$$ 个 micro-batch 只有前向）和结尾（cooldown：只有反向），稳态里没有。测法是把没有计算 kernel 并行的 `SendRecv` 时长加起来，与理论值比：**高于理论值**通常是 stage 不均衡——第一个 stage 多了 embedding、最后一个多了 lm_head 和 loss，按层数均分的话首尾 stage 更慢，其他 stage 每个 micro-batch 都要等它们。Megatron 用 `--decoder-first-pipeline-num-layers` / `--decoder-last-pipeline-num-layers`（`TransformerConfig.num_layers_in_first_pipeline_stage / num_layers_in_last_pipeline_stage`）或 `--pipeline-model-parallel-layout` 手工不均分；torchtitan 用 `pipeline_parallel_first_stage_less_layers` / `pipeline_parallel_last_stage_less_layers`（默认各 1）或 `pipeline_parallel_module_fqns_per_model_part` 显式指定。处置顺序：先均衡 stage，再加 $$v$$，最后才是加 $$m$$（要 $$b$$ 更小或 $$d$$ 更小）或减 $$p$$。

### 3. 未重叠的通信

把通信 stream 上没有计算 kernel 并行的集合通信时长加起来，按名字分成 DP（`ReduceScatter / AllGather` 在 DP 组）和 TP（在 TP 组；trace 里区分不了进程组，按 kernel 出现的位置——夹在 GEMM 之间的是 TP，反向尾部和 step 开头的是 DP）。然后与账本比：候选 A 的 DP 通信 0.18 s、TP 通信 0.67 s 是**全部暴露**时的上界，实测的独占时间除以它就是"没被盖住的比例"。DP 独占时间接近上界说明 `overlap_grad_reduce` 没生效（第五章第 4 节的检查表）；TP 独占接近上界说明 `tp_comm_overlap` / async TP 没生效或 SP 没开。TP 部分即使全部生效也不会到零——分块流水的第一块和最后一块总是暴露的——经验上能藏掉一半到三分之二。

### 4. 重计算

反向的 GEMM 时长正常是前向的两倍（dgrad + wgrad）。梯度累积和 1F1B 下前向、反向交替进行，不能按时间切出一个"反向区间"，要按 kernel 是谁发射的来分：kernel 与 CPU 侧的 `cudaLaunchKernel` 共用一个 correlation id，发射点落在 `autograd::engine::evaluate_function` 里的就是反向。全量重计算后反向里会多出一整份前向的 GEMM 和 attention kernel，GEMM 比值变成三倍；Megatron 的 selective 重算 `core_attn`，多出的是出现在反向里的注意力前向 kernel（FlashAttention 的 `flash_fwd`、cuDNN 的 `fprop`）。测法是"反向 GEMM 时间 − 2 × 前向 GEMM 时间"的正值部分，加上反向里发射的注意力前向 kernel 时间。**这项没有"正常范围"，只有"是否必要"**：先用 `torch.cuda.memory_stats()` 的 `allocated_bytes.all.peak` 确认关掉重计算是否真的放不下，再决定；很多任务开着 selective 只是因为示例配置里有。

### 5. 数据等待

两个 `ProfilerStep` 之间、优化器 kernel 结束到下一个 step 第一个 kernel 开始的空隙，且 CPU 线程正处在 DataLoader 的 `__next__`（trace 里是 `enumerate(DataLoader)#_MultiProcessingDataLoaderIter.__next__` 一类的 op），就是数据等待。健康状态下这个空隙应当接近零：DataLoader 有 worker 进程预取，GPU 算这个 step 时下一个 batch 早已就位。出现等待的原因几乎都在 CPU 侧：worker 数不够、在线 tokenize、对象存储的流式读取抖动、`pin_memory` 没开、CPU 被 NCCL proxy 线程和 worker 争抢。数据管线本身归[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)的[「数据管线（上）：存储与索引」](/training-stability-and-data-pipeline.html#六数据管线上存储与索引)；本篇只需要知道怎么把它从 MFU 账里分离出来——它和 CPU 发射开销都是"GPU 全空"，区别只在 CPU 线程当时在做什么。

### 6. kernel 效率与 GEMM 形状

计算 kernel 的总时长减去 $$T_{ideal}$$ 与重计算那一项，是"kernel 层面的损失"，它有两个来源：GEMM 没跑到峰值，以及非 GEMM kernel（norm、RoPE、SwiGLU 激活、residual add、loss、优化器）占的时间——后者在模型 FLOP 里几乎不计，却实实在在占时间。测法：按 kernel 名把计算 kernel 分成 GEMM（名字含 `gemm / cutlass / nvjet / Cijk`）、attention（`flash / fmha / attention`）和其他；GEMM 的达峰率用 `record_shapes` 记录的 `aten::mm` 输入维度算 $$2MNK$$ 除以时长再除以峰值；其他 kernel 的时长直接就是损失。

GEMM 形状不友好的典型：M 维太小（$$s \cdot b$$ 只有几百，短序列时出现；本篇 $$b = 1$$ 时已是 8192）、N 或 K 不是 64/128 的倍数（词表 128256 / 8 = 16032 不是 128 的倍数，lm_head 的 GEMM 会掉一档；Megatron 的 `--make-vocab-size-divisible-by` 就是为此）、GQA 的 KV 投影 N 维只有 $$8 \times 128 / t = 128$$。处置：调整 $$b$$、pad 词表、把 QKV 三个投影融合成一个 GEMM（Megatron 与 torchtitan 都默认 `fuse_qkv`）。非 GEMM 部分的处置是第七章的融合。

### 7. CPU 发射开销

GPU 计算 stream 上有空隙、CPU 线程在忙、又不在 DataLoader 里——GPU 在等 CPU 把下一个 kernel 发出来。一个 70B 模型 80 层每层几十个 op，$$b=1$$ 时每个 kernel 只有几十到几百微秒，而 Python 侧一个 op 的调度开销在 10 µs 量级，几千个 op 就是几十毫秒；再加上 autograd 引擎、FSDP/DDP 的 hook、`DTensor` 的 dispatch，很容易到 0.2–0.3 s。它的特征是**与 GPU 快慢无关、与 $$b$$ 成反比**：把 $$b$$ 翻倍，这项占比减半。处置有三层：融合（减少 op 数）、`torch.compile`（把一串逐元素 op 变成一个 Triton kernel）、CUDA graph（把整个 micro-batch 的发射录下来重放，Megatron `TransformerConfig.cuda_graph_impl` 取 `local / transformer_engine / full_iteration`，torchtitan 默认开启前反向的 CUDA graph 捕获，`TrainingConfig.disable_accelerator_graphs` 可关）。

### 8. straggler

同步训练里最慢的 rank 决定每一次集合通信何时完成。单个 rank 的 trace 上它表现为集合通信 kernel 的时长远超字节数除以带宽——多出来的是在等别人。确认要靠多 rank 的 trace（Megatron 的 `--profile-ranks` 一次采几个不同节点的 rank）：各 rank 计算 kernel 的总时长若相差超过 2–3%，就有 straggler；最慢的那个 rank 的通信时长反而最短（它是被等的那个）。成因在[《容错与弹性》](/fault-tolerance-and-elastic-training.html)的[「straggler：没有故障但有人拖慢所有人」](/fault-tolerance-and-elastic-training.html#八straggler没有故障但有人拖慢所有人)展开（降频、HBM 纠错、PCIe 降速、网络链路差、数据不均衡），本篇只需把它从通信项里分出来：**通信项是"带宽不够或没重叠"，straggler 项是"有人来晚了"**，两者在时间线上都是通信 kernel 变长，靠跨 rank 对比才能区分。

> [!NOTE] Java 经验参照：straggler 与 CyclicBarrier
>
> 同步训练每个 step 末尾（以及每层的 TP 通信）都是一道 `CyclicBarrier`：一组参与者必须会合才能进入下一轮，最慢的那个决定全组何时过关，一张卡慢 20% 全组就慢 20%，而且这道屏障每个 step 都要再付一次。
>
> 不一样的是可见性。`CyclicBarrier` 里谁慢一目了然——快的线程阻塞在 `await()`，慢的那个还在干活；GPU 上恰好相反，慢的那个 rank 的集合通信 kernel 时长**最短**（它是被等的那一个），长的是其他人。所以单个 rank 的 trace 指不出是谁慢，必须采多个 rank 的 trace 比计算时长。

### 9. 回答核心问题：缺的 10 个点去了哪里

候选 A 设计目标 42%（4.43 s/step），假设跑出来 32%（5.81 s/step），多出 1.38 s。下面是一张**构造的**拆解表——数字是按第 1 节的测法从一份假想的 trace 里读出来的，用来演示七项如何加起来正好是 10 个点；它不是任何一次真实测量：

| 项 | 预算（第二章第 7 节） | "实测" | 超出 | 折成 MFU 点 | 现象与归因 | 处置 |
|---|---|---|---|---|---|---|
| 理论计算时间 $$T_{ideal}$$ | 1.86 s | 1.86 s | 0 | 0 | 模型 FLOP / 标称峰值，不随配置变 | — |
| 1 PP 气泡 | 0.14 s | 0.22 s | +0.08 | 0.6 | 首尾 stage 各多算 embedding / lm_head+loss，其余 stage 等 | 首尾 stage 少放 1 层 |
| 2 未重叠通信 | 0.40 s | 0.80 s | +0.40 | 2.9 | --overlap-grad-reduce / --overlap-param-gather 没开，DP 0.26 s 全暴露；<br/>tp_comm_overlap 没开，TP 独占 0.54 s（上界 0.67 s） | 开两个 overlap；开 tp_comm_overlap |
| 3 重计算 | 0 | 0.12 s | +0.12 | 0.9 | 示例配置带着 --recompute-granularity selective，TE fused attention 下白算 | 关掉；用 memory_stats 确认放得下 |
| 4 数据等待 | 0 | 0.05 s | +0.05 | 0.4 | 在线 tokenize，2 个 worker | 离线 tokenize<br/>worker 数 ≥ 4<br/>pin_memory |
| 5 kernel 效率 | 1.14 s | 1.34 s | +0.20 | 1.4 | --no-bias-swiglu-fusion / --no-rope-fusion 被示例脚本带进来；词表未 pad | 去掉两个 no-fusion；--make-vocab-size-divisible-by 128 |
| 6 CPU 发射开销 | 0.20 s | 0.42 s | +0.22 | 1.6 | b=1、无 CUDA graph、每 step 数千个小 kernel | cuda_graph_impl=local |
| 7 straggler | 0.10 s | 0.41 s | +0.31 | 2.2 | 节点 37 一张卡持续降频，所有 DP reduce-scatter 等它 | 隔离该节点（[《容错与弹性》](/fault-tolerance-and-elastic-training.html)）<br/>开训前跑 gpu_sniff_test |
| 七项之外的余量 | 0.59 s | 0.59 s | 0 | 0 | 第二章第 7 节另留的余量：优化器、日志、stage 不均衡、抖动 | 不处理 |
| 合计 | 4.43 s → 42% | 5.81 s → 32% | +1.38 | 10 |  |  |

Table: 缺的 10 个 MFU 点的拆解表（构造）

"折成 MFU 点"一列按 $$\Delta_i / 1.38 \times 10$$ 等比分摊。为什么要分摊、而不是一项一项地算，用四行数就能算清——$$T_{ideal}$$ 固定是 1.86 s，去掉某一项后 MFU 等于 1.86 除以剩下的 step 时间：

| 去掉的项 | 超出 $$\Delta$$ | 去掉后的 step 时间 | 去掉后的 MFU | 比 32.0% 高出 |
|---|---:|---:|---:|---:|
| 2 未重叠通信 | 0.40 s | 5.41 s | 34.4% | +2.4 点 |
| 7 straggler | 0.31 s | 5.50 s | 33.8% | +1.8 点 |
| 6 CPU 发射开销 | 0.22 s | 5.59 s | 33.3% | +1.3 点 |
| 七项的超出全部去掉 | 1.38 s | 4.43 s | 42.0% | +10.0 点 |

Table: 单独去掉一项换来多少 MFU

单项提升加起来（2.4 + 1.8 + 1.3 + …）比 10.0 小：MFU 是 step 时间的倒数，先修掉一项之后分母变小，剩下的每一项能换来的点数反而更多。所以上表那一列用等比分摊，让七项之和正好是那 10 个点。[第九章](#九train-ledger在-8-卡上测七项损失外推到-1024-卡)的 `mfu_breakdown.py` 打印的 "MFU pts" 用的是另一个口径——一阶近似 $$\Delta_i T_{ideal} / T_{step}^2$$（0.40 s 那项算出 2.2 点，与这里的 2.4 点接近），单项够用，七项相加会偏小。

七项按"谁来修"分成四类：

1. **配置错误**：四项（2、3、5、6），加起来约 7 个点，靠读一遍启动脚本就能修。
2. **硬件问题**：一项（7），约 2 个点。profiler 只能指出它存在，修它要靠[《容错与弹性》](/fault-tolerance-and-elastic-training.html)的手段。
3. **结构问题**：一项（1），要改 pipeline 布局。
4. **管线问题**：一项（4），归[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)。

先修配置错误，再查硬件，最后才碰结构——这是从 32% 回到 42% 的顺序。

![缺的 10 个 MFU 点的瀑布图：从目标 42% 逐项扣掉七项损失到实测 32%](/img/in-post/thousand-gpu-configuration-mfu-waterfall.svg)

## 七、融合、低精度与 torch.compile

本章只讨论三样东西**对 MFU 的影响和使用约束**，不讨论它们的实现。

### 1. Transformer Engine 的 FP8

H100 的 FP8 tensor core 峰值是 bf16 的两倍（1979 对 989 TFLOPS 标称）。MFU 按 bf16 峰值算的话，FP8 GEMM 会让 GEMM 部分的"达峰率"看起来超过 100%——更规范的做法是按实际精度的峰值算，或者只比 token/s。FP8 的收益全部在 GEMM：GEMM 时间大约减少 30–40%（不是 50%，因为量化、缩放、转置有开销，且小 GEMM 本来就不受算力限制）；非 GEMM kernel、通信、气泡、CPU 开销一样不变。所以 FP8 对 step 时间的贡献取决于 GEMM 占比：候选 A 的计算时间约 3.0 s，GEMM 约占其中 70%，即 2.1 s；少掉 30–40% 是 0.6–0.8 s，step 时间从 4.43 s 降到 3.6–3.8 s，下降 14–19%，相当于 MFU（按 bf16 峰值）从 42% 到 49–52%——这是它被广泛使用的原因。

H100 上走这条路要靠 Megatron 与 Transformer Engine 的集成。开关是 `--fp8-format hybrid` 这一族与 `TransformerConfig.fp8` / `fp8_recipe`，recipe 有 `tensorwise` / `delayed` / `mxfp8` / `blockwise`；真正让 FP8 生效的层是 `megatron/core/extensions/transformer_engine.py` 的 `TELinear` / `TELayerNormColumnParallelLinear` / `TERowParallelLinear`，不走这几个类的线性层仍然是 bf16。两个细节：

- 首尾层常被留在 bf16（`first_last_layers_bf16`）。
- `delayed` recipe 需要跨 step 的 amax 历史，所以它与 checkpoint 和重计算都有交互：重计算时 amax 不能被统计两次，这件事由 TE 的 checkpoint 路径处理。

torchtitan 的低精度训练在 `torchtitan/quantization/` 下，只有 MXFP8 与 NVFP4 两种，都要 Blackwell 硬件和 torchao；H100 上没有对应的低精度路径，用 torchtitan 训练就是 bf16。

收敛性不在本篇范围，但 FP8 是数值配置的变更，第八章的"前后基准"对它必须包含 loss 曲线对比，不能只看 MFU。

### 2. 融合 kernel

融合的收益全部落在第六章第 6 项的"非 GEMM kernel"和第 7 项的"CPU 发射开销"上：把 bias + GELU/SwiGLU、bias + dropout + residual、RoPE、RMSNorm、softmax 各自融成一个 kernel，op 数减少、显存读写减少。Megatron 默认全开（`--no-bias-swiglu-fusion`、`--no-rope-fusion`、`--no-bias-dropout-fusion`、`--no-masked-softmax-fusion` 是关闭开关——注意示例脚本里若带着它们就是在关融合），TE 还融合了 LayerNorm + 线性层。交叉熵的融合（分块计算、不物化 fp32 logits）对大词表尤其重要：$$s \times V \times 4 = 8192 \times 128256 \times 4 \approx 4.2\text{ GB}$$ 的 fp32 logits 是最后一个 stage 的显存大户；torchtitan 的 `ChunkedLossWrapper` 就是为此。

融合对 MFU 的贡献没有 FP8 那么大——通常是几个点——但它几乎没有约束和风险，是所有配置都应该打开的基线。

### 3. `torch.compile` 编译到哪一层：Local Compile 与 DeepCompile

编译能减少 kernel 数和 CPU 发射，但编译器看到的范围越大，约束也越多：hook、集合通信、重计算都要能放进图里。三个框架停在了不同的位置：

| | torchtitan Local Compile | DeepSpeed DeepCompile | Megatron |
|---|---|---|---|
| 编译范围 | 点名的小函数 | 整个模型的前向与反向图 | 不编译，用 TE 手写的融合 kernel |
| FSDP / ZeRO 的通信 | 在图外，由 hook 发 | 在图内，由编译 pass 插入并排序 | 在图外 |
| 开关 | 模型配置里的 `LocalCompileConfig(regions=[…])` | `compile.deepcompile: true`，再调 `engine.compile()` | — |
| 默认 | Llama 3 开三处 | 关 | — |

Table: 三个框架把编译停在哪一层

**1、torchtitan 只编译小函数。** 模型代码用 `@local_compile("名字")` 标出可以独立编译的函数，配置里的 `regions` 决定编译哪几个（`torchtitan/distributed/local_compile.py`）。Llama 3 默认编译三处：loss、FFN 里 gate 与 up 相乘的激活（`fused_binary_activation`）、RoPE。它们都是一串逐元素运算，融合后各成一个 kernel；每个函数用 `fullgraph=True`，内部不允许 graph break。

矩阵乘法、TP 通信、FSDP hook、重计算的 region 都留在编译范围之外，互不影响。`BaseModel.parallelize()` 的顺序因此很简单：先绑定这些编译过的函数，再做 TP、重计算、FSDP，后三步看到的仍是普通的 module。代价是编译器看不到通信，不能替你把 all-gather 提前；那件事由 FSDP2 的预取和 `AsyncTensorParallelTransform` 负责。

**2、DeepCompile 把 ZeRO 的通信也放进图里。** DeepSpeed 平时靠 hook 在每个 module 前后取参数、放参数；DeepCompile 关掉这些 hook，改由编译 pass 在 FX 图里直接插入 all-gather、释放和 reduce-scatter 节点。ZeRO-3 下的过程是：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：DeepCompile 在 ZeRO-3 下的两轮编译：先插入取参与释放，测过耗时再重排
flowchart TB
    A["<b>engine.compile()</b><br/>• Dynamo 抓出前向图，AOTAutograd 生成反向图<br/>• 关掉 ZeRO-3 的 module hook"]
    B["<b>第一轮：add_z3_gather_release</b><br/>• 在参数第一次使用前插入 all-gather<br/>• 在最后一次使用后插入释放<br/>• 梯度算完插入归约"]
    C["<b>跑几步，记录耗时与显存</b><br/>• 每个算子的时间<br/>• 每个时刻的显存余量"]
    D["<b>第二轮：prefetch 与 selective_gather</b><br/>• 把 all-gather 提前并合并<br/>• 显存有余量时让部分参数不释放"]
    A --> B --> C --> D
    classDef a fill:#e8f2ff,stroke:#3d6fb4;
    classDef b fill:#fff7e0,stroke:#c8a038;
    class A,C a;
    class B,D b;
```

第二轮在第 5 步触发（`deepspeed/compile/init_z3.py` 的 `WARMUP = 5`）。它对应的是第五章的重叠：手工要调 `stage3_prefetch_bucket_size`、`stage3_param_persistence_threshold` 这些阈值，DeepCompile 用测到的时间和显存来定。它支持 ZeRO-1、2、3；关着时仍走原来的 hook 路径，开着时遇到 graph break，断开处的参数按 eager 方式逐个取回。所以基准要跳过前几步，让两轮编译都完成。

**3、Megatron 不走编译器。** 它的路径是 TE 的融合 kernel 加 CUDA graph（`cuda_graph_impl`）。三者的目标都是少 kernel、少发射：一个靠编译器，一个靠手写 kernel 加录制回放。

### 4. CUDA graph

CUDA graph 只解决第 6 项（CPU 发射开销），对 kernel 效率和通信没有帮助：先正常跑几步，把下发给 GPU 的工作录成一张图，之后每步直接重放，Python 不再参与。约束有三条：

- **形状固定**：输入的结构、形状、dtype 每步都一样，所以数据要打包到固定的 token 数。
- **区间内 CPU 不能等 GPU**：不能有 `.item()`、`torch.cuda.synchronize()`、依赖数据的分支。
- **有些并行方式要额外配置**：torchtitan 支持 PP 下录制，会自动配好调度需要的进程组；EP 只支持设了 `non_blocking_capacity_factor` 的 HybridEP，其他 EP 后端在分发时要和 CPU 同步。

它在 torchtitan 里默认开启（`training.disable_accelerator_graphs=False`），在 Megatron 里默认关闭（`cuda_graph_impl="none"`）。它与 `torch.compile` 互相独立（`mode="reduce-overhead"` 是编译器自己的图捕获），可以叠加。

> [!WARNING] 重放时 trace 里没有 Python 侧的事件
>
> 重放不执行 Python，`autograd::engine` 和 `aten::` 这些 CPU 事件不再出现。第六章靠它们区分前向与反向的那几项（重计算、CPU 发射）就分不出来。拆损失时先关掉 CUDA graph 采一份 trace，再打开它比较 step 时间。

## 八、配置纪律

一个千卡任务要跑几周，配置会被改几十次——加一个重叠开关、换一个 bucket 大小、开 FP8、调 checkpoint 间隔。不留痕的话，三周后 MFU 从 42% 掉到 38% 时没有人能说清是哪一次改动造成的。三条纪律：

**配置进版本控制**。启动脚本、环境变量（`NCCL_*`、`TORCH_NCCL_*`、`CUDA_DEVICE_MAX_CONNECTIONS`）、容器镜像 tag、框架 commit、模型配置一起提交，每次训练启动时把 `git rev-parse HEAD` 和完整的 `args` 打进日志开头（Megatron 会打印全部 args；torchtitan 打印 `Trainer.Config`）。torchtitan 的配置就是 Python 函数（放在 `torchtitan_recipes/`，用 `--module X --config f` 选择），命令行不能再逐个改字段，只留 `--override`、`--output-dir`、`--resume-step` 等少数参数——这个方向本身就是配置纪律：一份配置是一个可 import、可 diff、可 code review 的函数，而不是一条几百字符的命令行。

**每次改动前后各跑一段基准**。基准是同一份数据、同一个 seed、至少 100 个稳态 step（跳过 warmup 和 batch 渐增期），记录 step 时间的中位数与 p95、token/s、MFU、`max_memory_allocated`、loss 曲线，加一份 profiler trace 存档。只改一个变量。MFU 变化小于 1 个点视为噪声——千卡任务的 step 时间本身有 1–2% 的抖动。

**变更留痕**。一张表：日期、改了什么、为什么、前后基准的数字、trace 文件的位置、谁批准的。[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)[「运维流程」](/long-running-training-observability-and-operations.html#六运维流程)一节的值班手册会引用这张表，[《容错与弹性》](/fault-tolerance-and-elastic-training.html)的故障复盘也会。

## 九、train-ledger：在 8 卡上测七项损失，外推到 1024 卡

练手项目在 8 卡上跑 Llama 3 8B，对比配置矩阵的 MFU，用 profiler 拆损失，再外推到 1024 卡。

### 1. 文件与分工

```text title="train-ledger/sweep/ 目录"
train-ledger/
  ledger/            显存与算力账本：model.py memory.py flops.py parallel.py
  sweep/
    recipes.py       torchtitan 配置矩阵（Python 配置函数）
    run_sweep.sh     逐个跑、收集日志与 trace
    extrapolate.py   用 ledger.parallel 把 8 卡结论外推到 1024 卡
  mfu_breakdown.py   读 torch.profiler 的 Chrome trace，按七项分桶
```

### 2. 配置矩阵：`sweep/recipes.py`

torchtitan 的配置是返回 `Trainer.Config` 的 Python 函数，用 `--module` 指定模块、`--config` 指定函数名。`sweep/recipes.py` 照着官方的 `llama3_8b()` 搭出矩阵 TP ∈ {1, 2} × 重计算 ∈ {none, default, full} × CUDA graph ∈ {off, on}，FSDP 填满剩余的卡；另加三组，分别看 micro-batch、async TP 与激活 offload。模型里每层的布局由 `ParallelismConfig` 决定，所以要先定并行度，再用它构造模型：

```python title="sweep/recipes.py：torchtitan 配置矩阵"
# train-ledger/sweep/recipes.py -- torchtitan v0.5.0; MODULE=sweep.recipes CONFIG=<name> ./run_train.sh
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import AsyncTensorParallelTransform, apply_transforms
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig, FullActivationRematConfig
from torchtitan.models.llama3 import build_model_config
from torchtitan.observability.profiler import KinetoTraceProfiler, Profiler
from torchtitan.trainer import Trainer
from torchtitan_recipes.data import c4_document_capacity
from torchtitan_recipes.models.llama3 import llama3_8b, llama3_8b_activation_offload

NGPU, SEQ_LEN = 8, 8192
REMAT = {"none": lambda: None, "default": DefaultActivationRematConfig, "full": FullActivationRematConfig}


def _tune(cfg: Trainer.Config, *, graph: bool, batch: int = 1, steps: int = 60) -> Trainer.Config:
    tokens = batch * SEQ_LEN                                    # tokens per microbatch per DP rank
    cfg.training.num_tokens_per_microbatch_per_dp_rank = tokens
    cfg.dataloader.max_num_documents = c4_document_capacity(tokens)
    cfg.training.steps = steps
    cfg.training.disable_accelerator_graphs = not graph
    cfg.profiler = Profiler.Config(trace=KinetoTraceProfiler.Config(freq=50, warmup=3, active=1))
    return cfg


def _base(tp: int, remat: str, graph: bool, **kw) -> Trainer.Config:
    cfg = llama3_8b(SEQ_LEN)
    cfg.parallelism = ParallelismConfig(tensor_parallel_degree=tp, data_parallel_shard_degree=NGPU // tp)
    cfg.model = build_model_config("8B", seq_len=SEQ_LEN, parallelism=cfg.parallelism)
    cfg.activation_remat = REMAT[remat]()
    return _tune(cfg, graph=graph, **kw)


# The matrix: function name = config name, so run_sweep.sh can pick one with CONFIG=...
def tp1_none_eager():     return _base(1, "none", False)
def tp1_none_graph():     return _base(1, "none", True)
def tp1_default_eager():  return _base(1, "default", False)
def tp1_default_graph():  return _base(1, "default", True)
def tp1_full_eager():     return _base(1, "full", False)
def tp1_full_graph():     return _base(1, "full", True)
def tp2_none_eager():     return _base(2, "none", False)
def tp2_none_graph():     return _base(2, "none", True)
def tp2_default_eager():  return _base(2, "default", False)
def tp2_default_graph():  return _base(2, "default", True)
def tp2_full_eager():     return _base(2, "full", False)
def tp2_full_graph():     return _base(2, "full", True)


# Three extras: micro-batch size, async TP, activation offload
def tp1_none_eager_b2():  return _base(1, "none", False, batch=2)
def tp1_offload_graph():  return _tune(llama3_8b_activation_offload(SEQ_LEN), graph=True)
def tp2_none_asynctp():
    cfg = _base(2, "none", False)
    return apply_transforms(cfg, [
        AsyncTensorParallelTransform(enable_sequence_parallel=True, disable_inplace_wgrad_accum=True),
    ])
```

`sweep/run_sweep.sh` 在 torchtitan 仓库根目录下执行（`sweep/` 需在 `PYTHONPATH` 里），逐个配置跑 60 步，从日志里取第 20 步之后的 `mfu(%)` 与 tps 的中位数，trace 落在各自的 `dump_folder`。它只是一个循环加一段日志解析，这里不贴。

### 3. 七项分桶：`mfu_breakdown.py`

`mfu_breakdown.py` 读一个或多个 rank 的 Chrome trace，按第六章第 1 节的表分桶。它只依赖标准库，输入是 `torch.profiler` 导出的 JSON（事件有 `ph / cat / name / ts / dur / args`），定位第一个 `ProfilerStep#N` 区间后在其中做区间并集运算。它有适用条件：eager 模式（CUDA graph 关）、kernel 带 correlation id、多 rank 时传同一个 stage 的 rank，写在脚本开头：

```python title="mfu_breakdown.py：把 trace 按七项分桶"
#!/usr/bin/env python3
"""train-ledger/mfu_breakdown.py — 把一个 step 的 torch.profiler trace 按七项 MFU 损失分桶。

用法：python mfu_breakdown.py --ideal-s 1.86 --trace rank0.json [--trace rank3.json ...]
  --ideal-s   模型 FLOP / 标称峰值 得到的理论计算时间（秒）；由 ledger.flops 算出后传入
  第一个 --trace 是被分析的 rank，其余 rank 只用来比计算时长（同一个 stage 的 rank）
适用条件：eager 模式的 trace（CUDA graph 关）；kernel 与 cudaLaunchKernel 带 correlation id；
  CPU 侧有 autograd::engine::evaluate_function 事件。只统计第一个完整的 ProfilerStep 区间。
分桶（单位：秒；七项加 ideal 正好等于 step 时间）：
  bubble        无计算并行的 p2p(SendRecv) 时间
  comm_exposed  无计算、无 p2p 并行的集合通信时间，扣掉 straggler 那部分
  recompute     反向里发射的 GEMM 时间 − 2 × 前向里发射的 GEMM 时间（正值部分）
                + 反向里发射的注意力前向 kernel（名字含 fwd / fprop）时间
  data_wait     GPU 全空 ∩ CPU 处于 DataLoader.__next__
  kernel_eff    计算 kernel 并集时长 − ideal_s − recompute
  cpu_launch    GPU 全空、且不在 DataLoader 中
  straggler     本 rank 在集合通信里等最慢 rank 的时间：min(各 rank 计算时长 max − 本 rank, comm_exposed)
"""
import argparse, json
from bisect import bisect_right

GEMM = ("gemm", "cutlass", "nvjet", "Cijk", "xmma", "sm90_", "wgmma")
ATTN = ("flash", "fmha", "attention", "sdpa")
ATTN_FWD = ("fwd", "fprop", "forward")
BWD = "autograd::engine::evaluate_function"

def union(iv):
    iv = sorted(iv); out = []
    for s, e in iv:
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out

def total(iv): return sum(e - s for s, e in iv)

def subtract(a, b):
    """区间集合 a 减去 b（两者都已 union 过）。"""
    out = []
    for s, e in a:
        cur = s
        for bs, be in b:
            if be <= cur or bs >= e: continue
            if bs > cur: out.append([cur, bs])
            cur = max(cur, be)
            if cur >= e: break
        if cur < e: out.append([cur, e])
    return out

def intersect(a, b): return subtract(a, subtract(a, b))

def load_step(path):
    ev = [e for e in json.load(open(path))["traceEvents"] if e.get("ph") == "X"]
    steps = sorted((e for e in ev if str(e.get("name", "")).startswith("ProfilerStep#")),
                   key=lambda e: e["ts"])
    if not steps: raise SystemExit(f"{path}: no ProfilerStep annotation")
    t0, t1 = steps[0]["ts"], steps[0]["ts"] + steps[0]["dur"]
    return t0, t1, ev

def phase_of_kernels(kern, ev):
    """按 correlation id 找到发射这个 kernel 的 CPU 调用，看它是否落在同一线程的 autograd 反向节点里。"""
    launch = {e["args"]["correlation"]: e for e in ev
              if e.get("cat") == "cuda_runtime" and "correlation" in e.get("args", {})}
    bwd = {}
    for e in ev:
        if e.get("cat") == "cpu_op" and e["name"].startswith(BWD):
            bwd.setdefault((e["pid"], e["tid"]), []).append((e["ts"], e["ts"] + e["dur"]))
    for k in bwd: bwd[k] = union(bwd[k])
    starts = {k: [s for s, _ in v] for k, v in bwd.items()}
    phase, unmatched = {}, 0
    for k in kern:
        l = launch.get(k.get("args", {}).get("correlation"))
        if l is None: unmatched += 1; continue
        key = (l["pid"], l["tid"]); iv = bwd.get(key, [])
        i = bisect_right(starts.get(key, []), l["ts"]) - 1
        phase[id(k)] = "bwd" if i >= 0 and l["ts"] < iv[i][1] else "fwd"
    return phase, unmatched, bool(bwd)

def classify(t0, t1, ev):
    us = lambda e: [max(e["ts"], t0), min(e["ts"] + e["dur"], t1)]
    inside = [e for e in ev if e["ts"] < t1 and e["ts"] + e.get("dur", 0) > t0 and e.get("dur", 0) > 0]
    kern = [e for e in inside if e.get("cat") == "kernel"]
    nccl = [e for e in kern if "nccl" in e["name"].lower()]
    p2p = [e for e in nccl if "Send" in e["name"] or "Recv" in e["name"]]
    coll = [e for e in nccl if e not in p2p]
    comp = [e for e in kern if e not in nccl]
    gemm = [e for e in comp if any(k in e["name"] for k in GEMM)]
    attn = [e for e in comp if any(k in e["name"].lower() for k in ATTN)]
    comp_u, p2p_u, coll_u = union(map(us, comp)), union(map(us, p2p)), union(map(us, coll))
    idle_u = subtract([[t0, t1]], union(comp_u + p2p_u + coll_u))
    cpu = [e for e in inside if e.get("cat") in ("cpu_op", "user_annotation", "python_function")]
    loader_u = union([us(e) for e in cpu if "DataLoader" in e["name"] or "__next__" in e["name"]])
    phase, unmatched, has_bwd = phase_of_kernels(comp, ev)
    fwd_mm = sum(e["dur"] for e in gemm if phase.get(id(e)) == "fwd")
    bwd_mm = sum(e["dur"] for e in gemm if phase.get(id(e)) == "bwd")
    attn_rec = sum(e["dur"] for e in attn if phase.get(id(e)) == "bwd"
                   and any(k in e["name"].lower() for k in ATTN_FWD))
    r = {"step_s": (t1 - t0) / 1e6, "compute_s": total(comp_u) / 1e6,
         "gemm_s": sum(e["dur"] for e in gemm) / 1e6, "attn_s": sum(e["dur"] for e in attn) / 1e6,
         "bubble": total(subtract(p2p_u, comp_u)) / 1e6,
         "comm_exposed": total(subtract(coll_u, union(comp_u + p2p_u))) / 1e6,
         "recompute": (max(0.0, bwd_mm - 2 * fwd_mm) + attn_rec) / 1e6 if has_bwd else 0.0,
         "data_wait": total(intersect(idle_u, loader_u)) / 1e6,
         "cpu_launch": total(subtract(idle_u, loader_u)) / 1e6,
         "n_kernels": len(comp), "unmatched": unmatched, "has_bwd": has_bwd}
    return r

def breakdown(paths, ideal_s):
    rs = [classify(*load_step(p)) for p in paths]
    r = rs[0]
    wait = max(x["compute_s"] for x in rs) - r["compute_s"]
    straggler = min(max(0.0, wait), r["comm_exposed"])
    rows = [("1 bubble (p2p only)", r["bubble"]), ("2 comm exposed", r["comm_exposed"] - straggler),
            ("3 recompute", r["recompute"]), ("4 data wait", r["data_wait"]),
            ("5 kernel efficiency", r["compute_s"] - ideal_s - r["recompute"]),
            ("6 cpu launch / idle", r["cpu_launch"]), ("7 straggler (multi-rank)", straggler)]
    return r, rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", action="append", required=True)
    ap.add_argument("--ideal-s", type=float, required=True, help="model FLOPs / nominal peak, seconds")
    a = ap.parse_args()
    r, rows = breakdown(a.trace, a.ideal_s)
    print(f"step {r['step_s']:.3f}s  ideal {a.ideal_s:.3f}s  MFU {100*a.ideal_s/r['step_s']:.1f}%  "
          f"kernels {r['n_kernels']}  gemm {r['gemm_s']:.3f}s attn {r['attn_s']:.3f}s")
    if not r["has_bwd"]: print("  warning: no autograd::engine events (CUDA graph on?) -> recompute not measured")
    if r["unmatched"]: print(f"  warning: {r['unmatched']} kernels without a matching launch (no correlation id)")
    for name, v in rows:
        print(f"  {name:<28} {v:7.3f} s   {100*v/r['step_s']:5.1f}% of step   {100*v*a.ideal_s/r['step_s']**2:5.2f} MFU pts")
    acct = a.ideal_s + sum(v for _, v in rows)
    print(f"  ideal + seven = {acct:.3f}s of {r['step_s']:.3f}s step")

if __name__ == "__main__":
    main()
```

**说明**：

1. "MFU pts" 一列按 $$\Delta_i \cdot T_{ideal} / T_{step}^2$$ 折算——把该项归零后 MFU 的一阶提升量。
2. **kernel 效率是余项**：计算 kernel 的并集时长减去 `ideal_s` 与重计算。计算、p2p 独占、集合通信独占、GPU 全空四段正好拼满一个 step，所以最后一行 ideal 加七项恒等于 step 时间——这是账目闭合，不是校验。分得对不对，要看 GEMM、注意力、DataLoader 的名字模式能不能对上你的 trace；kernel 名字随 cuBLAS / TE 版本变，这份列表不是权威。
3. **前向、反向按发射位置分**：每个计算 kernel 按 correlation id 对回 CPU 侧发射它的 `cudaLaunchKernel`，发射点落在同一线程的 `autograd::engine::evaluate_function` 里算反向，否则算前向。梯度累积、1F1B 里前向反向交替、GPU 落后 CPU 几十毫秒，都不会分错。
4. **重计算只认得两种形状**：反向 GEMM 超出前向两倍的部分（`FullActivationRematConfig`、Megatron full），和反向里发射的注意力前向 kernel（Megatron selective）。torchtitan 的默认策略只重算逐元素运算，读数接近 0，代价留在 `kernel_eff` 里。
5. **要用 `*_eager` 那几组的 trace**：`*_graph` 组重放时没有 CPU 事件，脚本会打印警告，只比 step 时间。
6. **straggler 只比同一个 stage**：第一个 `--trace` 是被分析的 rank，其余传同一个 stage 的 rank。最慢 rank 的计算时长比本 rank 多出的部分，就是本 rank 在集合通信里等它的时间，以本 rank 暴露的集合通信时间为上限，从 `comm_exposed` 里扣出来。不同 stage 的计算量本来就不一样，不能混在一起比。
7. **用合成 trace 验证过**：m = 1 与 m = 4 的全量重计算、m = 4 的选择性重计算、不重计算的 m = 4、GPU 落后 CPU 15 ms、两个 `ProfilerStep`、两个 rank 一快一慢，七项都按构造值读出。

在 8 卡上应当能看到五条**定性**规律（数字随机器而异，这里不给）：

1. `tp2` 比 `tp1` 的 `comm_exposed` 明显更高——TP 通信在 8 卡内走 NVLink，但 8B 模型的 GEMM 太小，盖不住它；`asynctp` 能把它压回去一部分。
2. `full` 的 `recompute` 接近一份前向 GEMM 的时间；`default` 与 `none` 的 `recompute` 都接近 0，峰值显存 `default` 更低。
3. `graph` 比同一组的 `eager` 的 step 时间短，差值约等于 `eager` 那组的 `cpu_launch`。
4. `b2` 让 `cpu_launch` 的占比减半。
5. `offload` 比 `default` 的峰值显存低；step 时间变不变取决于拷贝能不能藏在计算后面，这一组就是用来测它的。

### 4. 外推到 1024 卡

8 卡的结论有两类。**比率类**（CUDA graph 减少多少 CPU 开销、全量重计算多算多少、TP 独占能藏多少）随规模基本不变，可以直接搬到千卡的预算表里。**绝对量类**（通信时间、气泡、显存）随并行度变化，要用账本重算。`sweep/extrapolate.py` 做的就是后一件事——它不跑任何 GPU 代码，只调用[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)那一篇留下的 `ledger.parallel`：

```python title="sweep/extrapolate.py：8 卡校准量 + 账本 → 1024 卡预算"
# train-ledger/sweep/extrapolate.py（节选）— 8 卡校准量 + 账本 → 1024 卡预算
from ledger.model import llama3_70b                       # 《训练任务的状态解剖》：结构常量（seq_len=8192）
from ledger.memory import state_bytes                     # 《训练任务的状态解剖》：四类状态字节数
from ledger.flops import step_time_lower_bound            # 《训练任务的状态解剖》：(6N + 6Lhs) / 峰值
from ledger.parallel import ParallelConfig, place, activation_bytes_per_layer  # 《并行策略全景》


def in_flight_layers(cfg, L=80):
    """第一个 stage 在途的层数：Megatron 交错 1F1B 的 warmup chunk 数 + 1（第二章第 3 节）。"""
    if cfg.pp == 1:
        return L
    chunks = min(cfg.num_microbatches * cfg.vp, 2 * (cfg.pp - 1) + (cfg.vp - 1) * cfg.pp + 1)
    return chunks * L // (cfg.pp * cfg.vp)

model = llama3_70b()
st = state_bytes(model, precision="bf16-fp32grad", optimizer="adam")   # 梯度按 fp32 归约：Megatron 与 torchtitan 的默认
B_TOKENS = 4 * 2**20
for cfg in (ParallelConfig(tp=8, pp=4, dp=32, zero_stage=1, micro_batch=1, num_microbatches=16, vp=4),
            ParallelConfig(tp=8, pp=2, dp=64, zero_stage=1, micro_batch=1, num_microbatches=8, vp=4),
            ParallelConfig(tp=8, dp=128, zero_stage=3, micro_batch=1, num_microbatches=4),          # FSDP128 默认档
            ParallelConfig(tp=8, dp=128, zero_stage=3, micro_batch=1, num_microbatches=4,
                           defer_grad_reduction=True, reshard_after_forward=False)):               # 第 ③ 档
    pl = place(model, st, cfg)                            # 每卡常驻状态 + 每 step 分项通信 + 气泡率
    act = activation_bytes_per_layer(model, cfg) * 1.2 * in_flight_layers(cfg)   # Llama 式层 ×1.2，不重计算
    t_ideal = step_time_lower_bound(model, tokens_per_step=B_TOKENS, n_gpus=1024)   # 989 TFLOPS 标称
    ib_bytes = pl.total_bytes("dp") + pl.total_bytes("pp")
    ...  # 把 8 卡测到的比率（TP 藏住比例、CPU 开销/kernel、CUDA graph 收益）乘到 pl.comms 与 t_ideal 上，输出第二章第 7 节那张预算表
```

调用方式就是这几行：`ParallelConfig(tp, pp, dp, cp, ep, zero_stage, micro_batch, num_microbatches, vp)` 描述一种放置，ZeRO-3 再用 `defer_grad_reduction`、`reshard_after_forward` 选第二章第 4 节的三档；`place()` 返回每卡常驻状态、按维度和原语分项的通信量与气泡率，`activation_bytes_per_layer()` 给出标准层的激活，Llama 式层的 1.2 与在途层数写在脚本里；重计算与 offload 的折减是本篇加在这两个数上的系数。账本按 $$(n-1)/n$$ 计集合通信，算出的 DP 量比第二章的估算小约 3%（候选 A 是 12.8 GB 对 13.2 GB），其余与推导表一致。做完这一步，读者手上有：一份在 8 卡上验证过比率、用账本外推到 1024 卡的配置，以及一个能把 eager 模式的 trace 拆成七项的脚本——这是接手一个千卡任务时用来"第一天就知道 MFU 为什么不到预期"的工具。

## 十、本文小结

### 1. 要点回顾

- **推导顺序**：TP（NVLink 域 8，开 SP）→ PP（放下 N/(t·p) + 在途激活，交错调度压气泡）→ DP（用满卡；每卡 token 少选 ZeRO-1 不选 FSDP）→ CP（s ≥ 32K）。
- **70B / 1024 卡**：候选 A：TP8/PP4(v=4)/DP32，b=1，m=16，气泡 4.7%，每卡 ~55 GB 不重计算；候选 B：TP8/PP2(v=4)/DP64，m=8，~66 GB。FSDP128 版的通信看累积期间的开关：默认每 step 每卡 ~282 GB 节点间通信、5.6 s，压不住；推迟归约并且前向后不重新分片能降到 35–53 GB，但每卡显存到 72–89 GB——每卡 4096 token 太少。理论 1.86 s/step；七项预算相加约 3.84 s（48%），另留 0.59 s 余量，目标 42% ≈ 4.43 s ≈ 95 万 token/s。
- **三个 batch**：B = d·b·m；B 是算法参数；PP 下 m 既是 micro-batch 数也是梯度累积步；b 小 kernel 短、CPU 发射占比高，b 大激活与气泡涨；本例不重计算只能 b = 1。
- **重计算**：全量 +33% FLOP 省 94% 激活；Megatron 的选择性（`core_attn`）在 FlashAttention 下几乎不省；torchtitan 按 region 点名，默认只重算逐元素运算；按层 N 是「差一点」时最经济；先确认放不下再开。激活 offload 用 CPU–GPU 带宽换显存，在 H100 的 PCIe 上只适合搬一部分。
- **重叠**：DP 靠 bucket 与反向重叠、all-gather 与下一前向重叠，只在最后一个 micro-batch 发生；TP 靠分块流水（TE userbuffers / async TP），须开 SP；PP 靠 isend/irecv；失败五因：没开 / bucket 太大 / 多余同步 / SM 争抢 / CPU 发得晚。
- **七项拆解**：气泡 · 未重叠通信 · 重计算 · 数据等待 · kernel 效率 · CPU 发射 · straggler；一份 trace 测前六项，多 rank 测第七项。缺的 10 个点（构造示例）：配置错误 ~7（先修）、硬件 ~2（隔离）、结构 ~0.5（布局）、管线 ~0.5（[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)）。
- **FP8 / 融合 / 编译**：FP8 只快 GEMM，step 时间降 14–19%；融合是无风险基线；编译范围各不相同：torchtitan 只编译小函数，DeepCompile 把 ZeRO 的通信也编进图里；CUDA graph 只治 CPU 开销。
- **纪律**：配置进 git、启动时打印全部参数；改一个变量、前后各 100 step 基准 + trace；变更表。

### 2. 本篇涉及的源码位置

{: style="overflow-wrap:anywhere"}
| 项目 | 路径 | 关键符号 / 内容 |
|---|---|---|
| <span style="white-space:nowrap">Megatron Core 0.21.0</span> | `megatron/core/transformer/transformer_config.py` | `TransformerConfig`：`recompute_granularity` / `recompute_method` / `recompute_num_layers` / `recompute_modules` / `distribute_saved_activations`<br/>fp8 / `fp8_recipe`<br/>`fine_grained_activation_offloading` / `offload_modules`<br/>`cuda_graph_impl`<br/>`num_layers_in_first/last_pipeline_stage`<br/>`__post_init__` 的合法性检查 |
| ^^ | `megatron/core/model_parallel_config.py` | `ModelParallelConfig`：`tp_comm_overlap` 及 `tp_comm_overlap_ag/rs/rs_dgrad`<br/>`overlap_p2p_comm`<br/>`batch_p2p_comm`<br/>`cpu_offloading` / `cpu_offloading_num_layers`<br/>`sequence_parallel`<br/>`num_microbatches_with_partial_activation_checkpoints`<br/>`microbatch_group_size_per_vp_stage` |
| ^^ | `megatron/core/distributed/distributed_data_parallel_config.py` | `DistributedDataParallelConfig`：`overlap_grad_reduce` / `overlap_param_gather` / `align_param_gather` / `bucket_size` / `num_buckets` / `pad_buckets_for_high_nccl_busbw` / `average_in_collective` |
| ^^ | `megatron/core/pipeline_parallel/schedules.py` | `get_forward_backward_func`<br/>`forward_backward_pipelining_without_interleaving` / `_with_interleaving`<br/>`forward_step` 的 `checkpoint_activations_microbatch`<br/>`disable/enable_grad_sync`<br/>`get_pp_rank_microbatches`：交错调度的 warmup 数 |
| ^^ | `megatron/core/pipeline_parallel/fine_grained_activation_offload.py` | 细粒度激活 offload |
| ^^ | `megatron/core/recompute.py`、`activation_policy/recompute/recompute.py`、`transformer_block.py` | `checkpointed_forward`（前者转发后者）<br/>`uniform` / `block` 分组<br/>`TransformerBlock` 的重计算入口 |
| ^^ | `megatron/core/tensor_parallel/random.py` | checkpoint / `CheckpointFunction`（带 TP RNG 状态） |
| ^^ | `megatron/core/num_microbatches_calculator.py` | `get_num_microbatches` |
| ^^ | `megatron/core/extensions/transformer_engine.py` | `TELinear` / `TELayerNormColumnParallelLinear` / `TERowParallelLinear` / `TEDotProductAttention` |
| ^^ | `megatron/training/arguments.py` | `--recompute-activations` 快捷方式<br/>`--checkpoint-activations` 废弃提示<br/>`--tp-comm-overlap-cfg`<br/>`--overlap-grad-reduce` / `--overlap-param-gather` / `--ddp-bucket-size`<br/>`--no-overlap-p2p-communication`<br/>`--grad-reduce-in-bf16`<br/>`--decoder-first`/last-pipeline-num-layers<br/>`--cuda-graph-modules`<br/>`--no-bias-swiglu-fusion` 等融合开关<br/>exclude 列表（哪些字段没有 CLI） |
| ^^ | `megatron/training/argument_utils.py` | `ArgumentGroupFactory`：dataclass 字段 → CLI 参数 |
| ^^ | `megatron/training/config/training_config.py`、`common_config.py` | `micro_batch_size` / `global_batch_size` / `rampup_batch_size`<br/>`ProfilingConfig` |
| ^^ | `megatron/training/training.py` | `num_floating_point_operations`<br/>throughput 日志<br/>profiler 区间 |
| ^^ | `megatron/training/theoretical_memory_usage.py` | `compute_weight_and_optimizer_memory` / `compute_activation_memory` / `report_theoretical_memory` |
| <span style="white-space:nowrap">torchtitan v0.5.0</span> | `torchtitan/distributed/activation_remat.py`、`activation_offload.py` | `ActivationRematConfig` / `DefaultActivationRematConfig` / `FullActivationRematConfig`<br/>`BlockRematOverride`<br/>`ActivationOffloader` |
| ^^ | `torchtitan/distributed/local_compile.py`、`accelerator_graph.py` | `LocalCompileConfig` / `local_compile`<br/>CUDA graph 的捕获与重放 |
| ^^ | `torchtitan/distributed/fsdp.py` | `apply_fsdp_to_decoder`<br/>`reshard_after_forward` 策略<br/>EP 下的 `set_modules_to_forward/backward_prefetch` |
| ^^ | `torchtitan/config/transform/async_tensor_parallel.py` | `AsyncTensorParallelTransform` |
| ^^ | `torchtitan/models/base/model.py` | `BaseModel.parallelize`：local compile → TP → 重计算 → FSDP |
| ^^ | `torchtitan_recipes/models/llama3.py` | `llama3_8b` / `llama3_8b_activation_offload` / `llama3_70b` |
| ^^ | `torchtitan/config/configs.py`、`parallelism.py` | `TrainingConfig`（`num_tokens_per_microbatch_per_dp_rank` / `num_tokens_per_train_step` / `disable_accelerator_graphs`）<br/>`ParallelismConfig`（各 degree、`num_pp_microbatches`、`pipeline_parallel_schedule`、`*_stage_less_layers`、`fsdp_reshard_after_forward`、`fsdp_defer_gradient_reduction`、`fsdp_enable_cpu_offloading`）<br/>`PrecisionConfig.reduce_dtype` |
| ^^ | `torchtitan/trainer.py` | `gradient_accumulation_steps` 的推导 |\n| ^^ | `torchtitan/training_engine.py` | `_forward_backward_body`：梯度累积期间只在最后一步打开 `set_requires_gradient_sync` / `set_reshard_after_backward`（`fsdp_defer_gradient_reduction`） |
| ^^ | `torchtitan/observability/profiler.py`、`metrics.py` | `Profiler.Config` / `KinetoTraceProfiler`<br/>mfu 的计算与打印 |
| ^^ | `torchtitan/models/common/flops.py` | `active_parameter_flops_per_token`（$$6N$$）<br/>`quadratic_attention_flops`（因果注意力） |
| <span style="white-space:nowrap">DeepSpeed 0.20.4</span> | `deepspeed/compile/` | `CompileConfig`<br/>`init_z3`：两轮 pass 的安排<br/>`passes/zero3_compile.py` / `prefetch.py` / `selective_gather.py` |
| <span style="white-space:nowrap">PyTorch v2.16.0</span> | `torch/utils/checkpoint.py` | checkpoint（`use_reentrant`）<br/>`CheckpointFunction`<br/>`CheckpointPolicy`<br/>`create_selective_checkpoint_contexts`<br/>`set_checkpoint_early_stop` |
| ^^ | `torch/distributed/fsdp/_fully_shard/_fully_shard.py` | `fully_shard`<br/>`FSDPModule` 的 `set_modules_to_forward_prefetch` / `set_modules_to_backward_prefetch` / `set_requires_gradient_sync` / `set_reshard_after_forward` / `set_reshard_after_backward` / `set_unshard_in_backward` |
| ^^ | `torch/distributed/fsdp/_fully_shard/_fsdp_api.py` | `MixedPrecisionPolicy` / `OffloadPolicy` / `CPUOffloadPolicy` |
| ^^ | `torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py` | `wait_for_unshard` / reshard / `_backward_prefetch` / `_prefetch_unshard` |
| ^^ | `torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py` | `foreach_all_gather` / `foreach_reduce` |
| ^^ | `torch/distributed/pipelining/schedules.py` | `Schedule1F1B` / `ScheduleInterleaved1F1B` / `ScheduleInterleavedZeroBubble` / `ScheduleZBVZeroBubble` / `ScheduleDualPipeV` |
| ^^ | `torch/autograd/graph.py` | `saved_tensors_hooks` / `save_on_cpu` |

Table: 本篇涉及的源码位置

train-ledger 的 `sweep/`、`mfu_breakdown.py` 与 `sweep/extrapolate.py`：8 卡配置矩阵、七项分桶脚本与千卡外推，见[第九章](#九train-ledger在-8-卡上测七项损失外推到-1024-卡)。

配置能算出来、能跑满，只解决了"怎么配、怎么跑满"。接下来是"怎么跑一个月不倒"：第一件事是把这 1.27 TB 的状态安全地写到磁盘上，而且不能让 1024 张卡停下来等。

> **一个 405B 模型、6 TB 状态的 checkpoint，同步写要停训练几分钟？异步写代价是什么？故障后剩 15 个节点而不是 16 个，能不能直接加载？**

## 十一、自测

1. 70B、1024 卡、TP8 / PP4 / DP32、global batch 4M token、$$s = 8192$$、$$b = 1$$：$$m$$ 是多少？气泡率多少（$$v = 4$$）？

   <details markdown="1"><summary>答案</summary>

   每 step 4M / 8192 = 512 条序列，DP32 每路 16 条，$$b = 1$$ 所以 $$m = 16$$；气泡 $$\frac{p-1}{vm} = 3/64 = 4.7\%$$。

   </details>

2. 同样 1024 卡为什么不用 FSDP128 代替 PP？数字说话。

   <details markdown="1"><summary>答案</summary>

   每卡每 step 只有 4096 个 token（4M / 1024）。TP8 + FSDP128 每卡持有 8.82B 参数，torchtitan 默认每个 micro-batch 都 all-gather 两遍（bf16，每遍 17.65 GB）、reduce-scatter 一遍（fp32，35.3 GB），$$m = 4$$ 时每 step 每卡约 282 GB 节点间通信、5.6 s，比约 3 s 的实际计算还长。打开 `fsdp_defer_gradient_reduction` 并设 `fsdp_reshard_after_forward="never"`，一个 step 只取一遍参数、归约一遍梯度，降到约 53 GB（bf16 归约 35 GB），能藏进计算；代价是常驻完整的 bf16 参数和未分片梯度，每卡到 89 GB（bf16 归约 72 GB），而通信仍多于 PP + ZeRO-1 的 13–27 GB。PP 的通信只有层边界激活，候选 A 约 2 GB。每卡 token 少时选 PP + ZeRO-1。

   </details>

3. 全量重计算、选择性重计算、按层重计算各省多少激活、多花多少 FLOP？什么时候该用哪个？

   <details markdown="1"><summary>答案</summary>

   - 全量：+33% FLOP，省 94% 激活。
   - 选择性：Megatron 只重算注意力分数，FlashAttention 下分数矩阵本来就不物化，几乎不省；torchtitan 按 region 选，默认只重算 norm、激活函数这些逐元素运算，几乎不多算。
   - 按层 $$N$$：重算前 $$N$$ 层，线性可调，“差一点放不下”时最经济。

   原则：先确认放不下再开。

   </details>

4. DP 的通信重叠只在什么时候发生？TP 的重叠靠什么、前提是什么？

   <details markdown="1"><summary>答案</summary>

   DP：梯度 bucket 的 reduce-scatter 与反向重叠、参数 all-gather 与下一前向重叠，且只在最后一个 micro-batch（之前的 micro-batch 只累积梯度不通信）；TP：分块流水（TE userbuffers / async TP）把 all-gather 或 reduce-scatter 与 GEMM 分块交错，前提是开 SP。

   </details>

5. FP8 训练让 step 时间降多少？为什么不是 2 倍？CUDA graph 治什么？

   <details markdown="1"><summary>答案</summary>

   GEMM 快约 2 倍但 GEMM 只占 step 的一部分（attention、通信、逐元素、气泡不变），step 时间降 14–19%；CUDA graph 只消除 CPU 发射开销，对 GPU 已经饱和的大模型训练收益小，对小 micro-batch / 小模型有效。

   </details>

[^q0]: 推导顺序 TP → PP → DP → CP。TP 锁在 NVLink 域：**TP 8**、开 SP。PP 要放下 $$N/(t \cdot p)$$ 的参数与在途激活并压气泡：候选 A **TP8 / PP4**（$$v = 4$$）**/ DP32**，$$m = 16$$，气泡 4.7%，每卡约 55 GB 不重计算；候选 B TP8 / PP2 / DP64 约 66 GB。DP 用满剩下的卡，每卡 token 少（4096）时选 ZeRO-1 不选 FSDP——FSDP128 默认每 step 每卡约 282 GB 节点间通信，压不住；调累积期间的开关能降到 35–53 GB，但显存贴近或超过 80 GB。$$s = 8192 < 32$$K 不开 CP。详见[第二章](#二从规格推配置70b--1024-h100-的完整推导)。
[^q1]: $$B = d \cdot b \cdot m$$：$$b$$ 小 kernel 短、CPU 发射占比高，$$b$$ 大激活与气泡涨；本例不重计算只能取 **$$b = 1$$**（$$b = 2$$ 时候选 A 每卡约 87 GB），候选 A 是 $$m = 16$$。PP 下 $$m$$ 既是 micro-batch 数也是梯度累积步。详见[第三章](#三global-batchmicro-batch-与梯度累积)。
[^q2]: 先确认放不下再开。全量重计算 +33% FLOP 省 94% 激活；Megatron 的选择性重计算在 FlashAttention 下几乎不省；「差一点」时按层重计算最经济。候选 A 每卡约 55 GB 放得下，**不需要**。详见[第四章](#四激活重计算与-offload)。
[^q3]: 理论 1.86 s / step；七项预算相加约 3.84 s（MFU 约 48%），另留 0.59 s 余量给优化器、日志、stage 不均衡与抖动，目标 **42%** ≈ 4.43 s / step ≈ 95 万 token/s。详见[第二章](#二从规格推配置70b--1024-h100-的完整推导)与[第六章](#六mfu-损失的七项拆解)。
[^q4]: 按七项拆解——气泡、未重叠的通信、重计算、数据等待、kernel 效率、CPU 发射、straggler——一份 trace 测前六项、多 rank 测第七项。第六章构造示例里的分布：配置错误约 7 个点（重叠没开、bucket 太大、多余同步、SM 争抢、CPU 发得晚——先修）、硬件约 2 个点（降频、坏卡，隔离）、结构约 0.5、管线约 0.5。FP8 只快 GEMM、step 时间降 14–19%；融合是无风险基线；torchtitan 只编译小函数，DeepCompile 把 ZeRO 通信编进图里；纪律：配置进 git、改一个变量、前后各 100 step 基准 + trace。详见[第五](#五通信与计算的重叠)至[八章](#八配置纪律)。
