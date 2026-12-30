---
layout: post
series: large-scale-training
title: "大规模训练工程（05）：torchtitan——用 PyTorch 原生原语组合并行的架构与源码导读"
subtitle: "torchtitan: Architecture and Source Guide"
tags: [torchtitan, PyTorch, Distributed Training, AI, AI-Infra]
catalog: true
date: 2026-07-09
updated: 2026-12-29
---

> **更新 @2026-12-29**：版本从 torchtitan v0.3.0、PyTorch 2.13.0 换到 torchtitan v0.5.0、PyTorch 2.16.0。变了的结论：`ShardingConfig` 只声明和检查布局，TP 的通信写在 module 的 `forward` 里；装配、前反向和更新在 `TrainingEngine`；CP 由配置变换换上专用的 inner attention；FFN 的两个输入投影合成一个 `w13`，FSDP 切它的第 1 维。

> [!NOTE]
> 本文源码引用以 torchtitan v0.5.0、PyTorch 2.16.0 为准。

[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)让完整的 bf16 参数常驻，[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html)把参数切成一维碎片。torchtitan 也切参数，但每一片仍是一个有名字、有形状的张量，记得自己是哪张网格上的哪一块；而且切的是 fp32 主参数本身，没有第二份 bf16 副本常驻。它自己写的代码很少，大部分是把 PyTorch 的几个原语按正确的顺序装起来。本篇读 torchtitan v0.5.0，看这个顺序是什么、为什么。读完应当能回答：

> **一个 bf16 参数在 torchtitan 里存在哪里、什么时候被 all-gather、什么时候被释放、它的 fp32 主副本在哪张卡上？[^q0]**

## 一、总览

### 1. torchtitan 怎样切一个模型

torchtitan 是 PyTorch 官方的预训练框架。TP、FSDP、流水线都用 PyTorch 自带的实现，它负责写模型、写配置，并把这些实现装到模型上。

本篇的 8 卡配置是 FSDP 4 × TP 2，开序列并行（SP），不开流水线，模型取 Llama 3.2 1B。8 张卡排成一张网格，两个方向各切一刀：

![8 张 rank 排成 4×2 的 DeviceMesh，上排 tp0（rank 0/2/4/6）、下排 tp1（rank 1/3/5/7）；卡名下方的彩色横条按 dp_shard 位着色（dp0 蓝、dp1 绿、dp2 橙、dp3 紫）；同一列两张卡是 TP 组，同一行四张卡是 dp_shard 组；每张卡常驻 fp32 参数、梯度和 Adam 状态的分片；下方显示某层 unshard 后沿 dp_shard 临时拼出的 bf16 参数](/img/in-post/torchtitan-f1-device-mesh.svg)

- **同一列的两张卡是 TP 组**：权重矩阵各拿一半，层里的激活在组内通信。
- **同一行的四张卡是 `dp_shard` 组**：手里那一半矩阵再切成四份，每张卡常驻一份，参数和梯度在组内通信。

所以每张卡平时只有矩阵的 1/8，以 fp32 存放。算到某一层时，沿 `dp_shard` 取回四份，拼成 bf16 的半个矩阵，用完释放。

### 2. 每张卡 2.47 GB 的账

每个参数常驻 16 字节：fp32 参数 4、fp32 梯度 4、Adam 的 $$m$$、$$v$$ 共 8。这个系数的来历见《训练任务的状态解剖》的[「混合精度的字节账：16 与 18」](/training-state-anatomy-memory-and-mfu.html#三混合精度的字节账16-与-18)一节。绝大多数参数两个方向都切，除以 8；norm 的权重在 TP 组里是复制的，只除以 4：

| 状态 | 每卡元素数 | 字节/元素 | 每卡字节 |
|---|---:|---:|---:|
| fp32 参数分片 | 154,468,352 | 4 | 617,873,408 |
| fp32 梯度分片 | 154,468,352 | 4 | 617,873,408 |
| Adam 的 $$m,v$$ | 154,468,352 | 8 | 1,235,746,816 |
| TP 复制的 norm 状态（参数 + 梯度 + $$m,v$$） | 16,896 | 16 | 270,336 |
| 合计 | | | 2,471,763,968 |

Table: 8 卡 FSDP 4 × TP 2 下每卡常驻状态的逐项字节

合计约 **2.47 GB / 卡**。

模型共 1,235,814,400 个参数，比前两篇的 1,498,482,688 少一个词表矩阵（128256 × 2048）：torchtitan 的 1B 配置让 embedding 与输出层共用权重（`enable_weight_tying=True`），前两篇的配置不共用。

表里没有临时项：一个 Transformer 层取回之后是约 30.4M 个 bf16 参数，约 60.8 MB。预取会让下一层提前进来，所以同时活着的通常是一到两层。

### 3. 一个 step 的主线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：torchtitan 从一个配置函数到一个 step 结束的主线
flowchart TB
    subgraph INIT["启动时做一次"]
        direction TB
        A["<b>build_mesh()</b><br/>• 8 个 rank 排成 4 × 2 的网格<br/>• 每条轴对应一组进程组"]
        B["<b>meta 设备上构造模型</b><br/>• 只有形状，没有存储"]
        C["<b>model.parallelize()</b><br/>• 先按 TP 切<br/>• 再给每一层套 fully_shard"]
        D["<b>to_empty() + init_weights()</b><br/>• 只按本卡那一片分配显存<br/>• 然后才建优化器"]
        A --> B --> C --> D
    end
    subgraph MB["每个 micro-batch 一遍"]
        direction TB
        F["<b>前向</b><br/>• FSDP hook：转 bf16，all-gather<br/>• 层的 forward 里：TP 组传激活<br/>• 算完释放完整参数"]
        G["<b>反向</b><br/>• 再 all-gather 一次<br/>• 梯度转 fp32，reduce-scatter 回分片"]
        F --> G
    end
    E["<b>optim_step()</b><br/>• 裁剪，检查是否有限<br/>• AdamW 直接更新 fp32 分片，不通信"]
    D --> F
    G --> E
    E -.->|"下一个 step"| F
    classDef init fill:#e3f2fd,stroke:#1565c0
    classDef mb fill:#e8f5e9,stroke:#2e7d32
    classDef st fill:#fff3e0,stroke:#b45309
    class A,B,C,D init
    class F,G mb
    class E st
```

参数的通信藏在 FSDP 的 hook 里，激活的通信写在各层的 `forward` 里，训练循环里两样都看不到。

### 4. 本文的章节安排

先讲两个底层原语，再按启动和执行的顺序往下读，最后讲本篇配置没打开的两种并行：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从网格与布局，到 TP、FSDP2、一个参数的一生，再到流水线与上下文并行
flowchart TB
    subgraph BASE["原语与装配"]
        direction TB
        C2["<b>DeviceMesh 与 DTensor（第二章）</b><br/>• 卡怎么排，张量怎么分<br/>• 换一种布局就是一种集合通信"]
        C3["<b>8 卡配置与装配顺序（第三章）</b><br/>• 一个返回 Trainer.Config 的函数<br/>• meta → 切分 → 分配 → 优化器"]
        C2 -->|"一份配置变成网格和分片"| C3
    end
    subgraph CUT["两种切法"]
        direction TB
        C4["<b>TP（第四章）</b><br/>• 布局写成声明<br/>• 通信写在 forward"]
        C5["<b>FSDP2（第五章）</b><br/>• 一层一个单元<br/>• hook、预取与四条流"]
        C4 -->|"TP 切完的一半，FSDP 再切"| C5
    end
    C6["<b>一个参数的一生与 train_step（第六章）</b><br/>• 跟着 A[0] 走一个 step<br/>• 累积 m 次时通信乘 m，两个开关能省"]
    subgraph MORE["本篇配置没打开的"]
        direction TB
        C7["<b>流水线（第七章）</b><br/>• 调度写成动作表<br/>• 加 FSDP 就是加几行"]
        C8["<b>上下文并行（第八章）</b><br/>• 换掉 inner attention<br/>• 只通信 K、V"]
    end
    C3 -->|"装配里最重要的两步"| C4
    C5 -->|"把一个 step 串起来"| C6
    C6 -->|"参数留到整个 step 结束"| C7
    C6 -->|"参数不变，切序列"| C8
    classDef base fill:#e3f2fd,stroke:#1565c0
    classDef cut fill:#fff3e0,stroke:#b45309
    classDef life fill:#e8f5e9,stroke:#2e7d32
    classDef more fill:#f3e5f5,stroke:#7b1fa2
    class C2,C3 base
    class C4,C5 cut
    class C6 life
    class C7,C8 more
```

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | DeviceMesh 与 DTensor | 来龙去脉；8 张卡的坐标和分组；Shard / Replicate / Partial 与它们之间的转换 |
| 三 | 配置与装配顺序 | 配置函数逐组解释；为什么先切再分配显存 |
| 四 | TP | 一个数值例子；声明、通信、切参数三件事各在哪 |
| 五 | FSDP2 | 怎样划单元；hook 的顺序；前向和反向各怎样预取 |
| 六 | 一个参数的一生 | 数值图；源码时刻表；梯度累积时的通信；训练循环；对象总表 |
| 七 | 流水线 | 切 stage；逐行读 rank 0 的动作表；加上 FSDP 和收发 |
| 八 | 上下文并行 | 三处改动；两种 attention 的做法 |

Table: 本文的章节安排

## 二、DeviceMesh 与 DTensor：一张网格、一份布局

### 1. 四个原语先后出现

| 时间 | 加了什么 | 解决的问题 |
|---|---|---|
| 2022-08 | [DTensor RFC](https://dev-discuss.pytorch.org/t/rfc-pytorch-distributedtensor/740) | TP、FSDP 各自描述张量怎么分，组合不起来 |
| 2023-04 | [FSDP 论文](https://arxiv.org/abs/2304.11277)（FSDP1） | 参数切到各卡；但把一层的参数拍平成一个 FlatParameter，和 TP、checkpoint 组合要专门适配 |
| 2024-01 | [PyTorch 2.2](https://pytorch.org/blog/pytorch2-2/) 的 DeviceMesh | 手工维护多组 ProcessGroup，rank 编号容易错位 |
| 2024-07 | [PyTorch 2.4](https://pytorch.org/blog/pytorch2-4/) 的 FSDP2 与 `torch.distributed.pipelining` | 每个参数各自是一个 DTensor，不再拍平 |
| 2024-10 | [TorchTitan 论文](https://arxiv.org/abs/2410.06511) | 把上面这些装成一个训练框架 |
| 2026-09 至 12 | [v0.3.0](https://github.com/pytorch/torchtitan/releases/tag/v0.3.0) 到 [v0.5.0](https://github.com/pytorch/torchtitan/releases/tag/v0.5.0) | 布局改成声明式的 `ShardingConfig`；预训练与 RL 共用 `TrainingEngine`；激活从 `[B, L, D]` 压成 `[T, D]` |

Table: torchtitan 用到的原语和它们解决的问题

下面先讲卡怎么排（DeviceMesh），再讲张量怎么分（DTensor）。

### 2. DeviceMesh：给每张卡一个坐标

DeviceMesh 是一个 n 维数组，每个格子里放一个 rank，每条轴有一个名字。本篇有两条大于 1 的轴，顺序是 `("dp_shard", "tp")`，TP 在最内维，所以相邻的两个 rank 是一对 TP：

| rank | `dp_shard` 坐标 | `tp` 坐标 | 与谁一起做 TP | 与谁一起做 FSDP all-gather |
|---:|---:|---:|---|---|
| 0 | 0 | 0 | 0、1 | 0、2、4、6 |
| 1 | 0 | 1 | 0、1 | 1、3、5、7 |
| 2 | 1 | 0 | 2、3 | 0、2、4、6 |
| 3 | 1 | 1 | 2、3 | 1、3、5、7 |
| 4 | 2 | 0 | 4、5 | 0、2、4、6 |
| 5 | 2 | 1 | 4、5 | 1、3、5、7 |
| 6 | 3 | 0 | 6、7 | 0、2、4、6 |
| 7 | 3 | 1 | 6、7 | 1、3、5、7 |

Table: 8 卡 FSDP 4 × TP 2 下每个 rank 的 mesh 坐标与所在进程组

**同一条轴上的一组卡就是一个进程组**：`dp_shard` 坐标相同的两张卡组成 TP 组，`tp` 坐标相同的四张卡组成 `dp_shard` 组。代码里只写轴名：`mesh["tp"].get_group()` 拿到的就是本卡所在的那一组，不用自己枚举 rank。

> [!NOTE] 同样 8 张卡，torchtitan 展开了几张网格
>
> `ParallelismContext.build_mesh()` 先建一维的 world mesh，再用 `_unflatten()` 按不同的轴展开成几张视图。原因是不同用途要的轴不同：
>
> - **前反向**：`("pp", "dp", "cp", "tp")`，决定每张卡处理哪些 token。
> - **FSDP 存储**：`("pp", "dp_replicate", "dp_shard", "cp", "tp")`，决定参数按哪些轴切、按哪些轴复制。
> - **loss**：把 `dp` 和 `cp` 压成一维，用来归约 loss 和指标。
> - **sparse**：`("pp", "dp_replicate", "edp_shard", "ep")`，只给 MoE 的专家参数用。
>
> 大小为 1 的轴用 `fake` 后端，不建通信组；`dp_shard` 例外，因为 FSDP 总要有一条分片轴。`parallelism.save_parallelism_folder` 能把每个 rank 看到的全部视图写成 JSON，用来核对分组。

### 3. DTensor：张量、网格和放法

DTensor 是「带着座位图的张量」：除了本卡的数值，还记着它属于哪张网格，以及在每条轴上怎么放。放法（placement）有三种：

- `Shard(d)`：沿第 d 维切开，每张卡一段。
- `Replicate`：每张卡一整份。
- `Partial`：每张卡有一份部分和，加起来才是真正的值。

下图是同一个 4 × 4 张量在两张卡上的三种放法。箭头是 `redistribute()`：只要说「我要换成哪种放法」，该发哪种集合通信就定了。

![4×4 toy 张量在 Shard(0)、Replicate、Partial 三种 placement 下的本地值；箭头标出 all-gather、all-reduce、reduce-scatter](/img/in-post/torchtitan-f3-placements.svg)

- **`Shard(0)` → `Replicate`**：每张卡缺别人的行，all-gather。
- **`Partial` → `Replicate`**：每张卡的数都不完整，all-reduce。
- **`Partial` → `Shard(0)`**：要求和，但只留自己的行，reduce-scatter。

后面两章都是在用这三条。FSDP 取回参数是第一条，梯度归约是第三条；TP 的列切层和行切层也是这两条，只是切的是激活。

### 4. 七层谁调用谁

![配置函数、Trainer、模型并行化、FSDP / PP、DTensor、DeviceMesh 到 ProcessGroup 的七层调用关系，箭头向下表示上层调用或依赖下层](/img/in-post/torchtitan-f2-abstractions.svg)

从上往下读：

- **配置函数**返回 `Trainer.Config`，`Trainer` 管取数和日志，`TrainingEngine` 管装配、前反向和更新（第三、六章）。
- **模型并行化**：`ShardingConfig` 管 TP（第四章），`fully_shard()` 管 FSDP（第五章），`pipeline_llm()` 管流水线（第七章）。
- **DTensor、DeviceMesh** 就是上面两节，最底下由 ProcessGroup 真正发通信。

> [!NOTE] 层里流动的激活不是 DTensor
>
> FSDP 管的参数是 DTensor。激活是普通张量，旁边标一个 SPMD type，用的是同一套 Shard / Replicate / Partial。这样每个算子不用经过 DTensor 的分发，省下 CPU 开销；代价是布局转换要由模型代码显式写出来。

## 三、8 卡配置与装配顺序

### 1. 一次运行是一个 Python 函数

torchtitan 没有 YAML。一次运行就是一个返回 `Trainer.Config` 的函数，`run_train.sh` 用 `MODULE` 和 `CONFIG` 两个环境变量选中它。本篇的配置照着官方 recipe `llama3_8b()` 写：

```python title="runs/titan/ledger_llama3_1b.py"
"""train-ledger / runs/titan/ledger_llama3_1b.py -- Llama 3.2 1B shape, 8 GPUs: FSDP 4 x TP 2.

Run from the torchtitan repo root:
    NGPU=8 MODULE=runs.titan.ledger_llama3_1b CONFIG=llama3_1b_fsdp4_tp2 ./run_train.sh
"""
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import AdamW, LRSchedulersContainer, Optim, OptimizersContainer
from torchtitan.config import PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.llama3 import build_model_config
from torchtitan.observability.metrics import MetricsProcessor, TensorBoardLogger
from torchtitan.observability.profiler import KinetoTraceProfiler, Profiler
from torchtitan.trainer import Trainer
from torchtitan_recipes.data import c4_document_capacity


def llama3_1b_fsdp4_tp2() -> Trainer.Config:
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=4,
        tensor_parallel_degree=2,
        enable_sequence_parallel=True,
        fsdp_reshard_after_forward="default",    # no PP -> reshard after forward -> 3N
    )
    # 16 layers, dim 2048, 32/8 heads, ffn 8192, vocab 128256; layouts depend on parallelism
    model = build_model_config("1B", seq_len=8192, parallelism=parallelism)
    num_tokens = 2 * model.max_context_length    # x FSDP 4 = 8 sequences of 8192 tokens per step
    return Trainer.Config(
        model=model,
        parallelism=parallelism,
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model)),
        ),
        hf_assets_path="./tests/assets/tokenizer",
        precision=PrecisionConfig(
            dtype="float32",                     # sharded params stay fp32 = master copy
            param_dtype="bfloat16",              # all-gather / compute in bf16
            reduce_dtype="float32",              # reduce-scatter in fp32
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=3e-4, weight_decay=0.1)],
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=10, decay_type="cosine", min_lr_factor=0.1,
            ),
        ),
        training=TrainingConfig(num_tokens_per_microbatch_per_dp_rank=num_tokens, steps=50),
        dataloader=GrainDataLoader.Config(
            max_num_documents=c4_document_capacity(num_tokens),
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
        ),
        checkpointer=None,
        activation_remat=DefaultActivationRematConfig(),
        metrics=MetricsProcessor.Config(
            log_freq=1, loggers=[TensorBoardLogger.Config()], save_tb_folder="tb/titan",
        ),
        profiler=Profiler.Config(trace=KinetoTraceProfiler.Config(freq=20, warmup=1, active=2)),
    )
```

**说明**：

- **并行度**：`data_parallel_shard_degree=4` 乘 `tensor_parallel_degree=2` 用满 8 卡。
- **精度**：三个 dtype 分别管三处。`dtype` 是常驻的分片（fp32），`param_dtype` 是取回之后计算用的（bf16），`reduce_dtype` 是归约用的（fp32）。
- **批次**：按 token 数定。每个 DP 副本 16,384 个 token，四个副本合起来每步 8 条序列。没写 `num_tokens_per_train_step`，所以没有梯度累积。
- **`fsdp_reshard_after_forward`**：前向算完要不要释放参数，第五章讲。
- **重计算**：`DefaultActivationRematConfig()` 保存矩阵乘法和 TP 通信的输出，其余在反向时重算。

配置是一棵树：model、optim、dataloader 等每个组件都有自己的 `Config`，`Config.build()` 造出实例。模型的每一层也是如此，所以能精确到某个 `Linear` 用哪种实现，第八章打开上下文并行就靠这一点。

### 2. 先切，再分配显存

模型很大时，不能先在一张卡上建出完整参数再切。torchtitan 的办法是先在 meta 设备上构造：meta 张量只有形状和 dtype，没有存储。切分改的只是形状，全部切完才分配。下图是一个 7,168 个参数的玩具模型，2 个 rank，每一步之后实际占的字节：

![meta 构造、fully_shard、to_empty、init_weights、optimizer.step 五个阶段；2-rank CPU toy 每 rank 参数存储为 0、0、14,336、14,336、参数加 m/v 共 71,680 字节](/img/in-post/torchtitan-f4-meta-stages.svg)

- `fully_shard` 之后仍是 0 字节，只是每个参数的本地形状变小了。
- `to_empty()` 才分配，每张卡 14,336 字节，正好是一半参数的 fp32。
- 优化器最后建，它看到的已经是分片，所以 $$m$$、$$v$$ 也只有一半。

这就是装配顺序的由来，代码里是同样几步：

```text title="Trainer 与 TrainingEngine 的装配顺序"
Trainer.__init__(config)
  engine = TrainingEngine(...)
    init_distributed()                           建 1D 进程组
    ParallelismContext.from_config(...)          → build_mesh()（第二章）
    set_pg_timeouts(init)、GC、set_determinism()
  metrics_processor = config.metrics.build(...)
  gradient_accumulation_steps = 每步 token 数 / (每 DP rank 每 micro-batch token 数 × num_pp_microbatches × dp)
                                                 除不尽直接报错
  tokenizer、dataloader = config.dataloader.build(...)
  engine.initialize(extra_states={dataloader})
    _initialize_model()
      model = config.model.build()  在 meta 设备上    只有形状，没有内存；dtype = precision.dtype（默认 float32）
      开 PP： pp_schedule, model_parts = model.pipeline(...)   → pipeline_llm：切 stage，每个 part 再调 parallelize()
      否则：  model.parallelize(...)
                local_compile → _parallelize（TP）→ activation_remat → FSDP
      model.to_empty(device); model.init_weights()   此时才分配显存、初始化——已经是分片后的形状
    _initialize_optim()                          Optim：优化器、学习率、梯度裁剪、可选 EMA
    _initialize_checkpointer()                   收下 model / optim / dataloader 等状态
    _initialize_forward_backward()               配好 CUDA graph 捕获；默认开，dense 模型在第 3 步捕获
  validator = config.validator.build(...)
```

`Trainer` 管「训练什么」：tokenizer、数据、日志、验证。`TrainingEngine` 管「怎么算」：进程组、模型、优化器、checkpoint、前反向。TitanRL 的训练侧直接用同一个 `TrainingEngine`，所以它不认识数据集。

## 四、TP：布局写声明，通信写 forward

《并行策略全景》的[「张量并行与序列并行」](/parallelism-strategies-which-state-to-shard.html#三张量并行与序列并行)一节讲过列切和行切的配对。torchtitan 把它拆成两件互不替代的事：布局写成声明，通信写成代码。

### 1. 跟着一个 token 走一段 FFN

![TP 2、开 SP 的一段 FFN 数值例子：两个 TP rank 各持 2 个 token，all-gather 后各有 4 个 token，w13 各算一列，w2 各得一份部分和，reduce-scatter 后各拿回 2 个 token；上方是 ShardingConfig 声明的 S(0)、S(-1)、S(0)，下方是 forward 里两次 redistribute](/img/in-post/torchtitan-f6-tp-contract.svg)

跟着第一个 token（蓝色）看：它原来只在 rank 0 上，是 `[1, 0]`；all-gather 之后两个 rank 都有它；`w13` 在 rank 0 得 1、在 rank 1 得 3；`w2` 得到两份部分和 `[1, 2]` 与 `[3, 0]`；reduce-scatter 把它们加成 `[4, 2]`，只发回 rank 0。

图的上方是声明，下方是 `forward` 里真正的通信。下面分开讲。

### 2. 声明：ShardingConfig

每个 module 的 `Config` 上挂一份 `ShardingConfig`，写明参数怎么切（`state_shardings`）、输入和输出各是什么布局（`input_shardings`、`output_shardings`）。布局按网格轴给出：`S(i)`、`R`、`P` 就是第二章的三种放法，另外多一个 `I`，表示各 rank 数值相同、反向也不用再归约。

激活的形状是 `(token, hidden)`，所以 SP 切的是第 0 维。decoder 里几种层的声明是：

| 函数 | 参数在 TP 轴上 | 声明的输入 → 输出（开 SP） |
|---|---|---|
| `stacked_colwise_sharding_config()`（`w13`） | 权重 `[2, F, D]`，`S(1)` | `S(0)` → `S(-1)` |
| `colwise_sharding_config()`（`wqkv`） | 权重 `S(0)` | `S(0)` → `S(-1)` |
| `rowwise_sharding_config()`（`wo`、`w2`） | 权重 `S(1)` | `S(-1)` → `S(0)` |
| `norm_sharding_config()` | 权重 `R` | `S(0)` → `S(0)` |

Table: decoder 里几种 module 的布局声明

`w13` 把 SwiGLU 的两个输入投影叠成一个 `[2, F, D]` 的权重，所以列切落在第 1 维。

### 3. 通信：module 的 forward

`w13`、`wqkv` 用 `ColumnParallelLinear`，`wo`、`w2` 用 `RowParallelLinear`，各写一次显式的 `spmd.redistribute()`：

```python title="torchtitan/models/common/linear/linear.py：两次显式通信（节选，省去 bias 与 remat 包装）"
class ColumnParallelLinear(Linear):
    def forward(self, input):
        # maybe_gather_tp_input(): src = S(0) with SP (all-gather), I without SP (forward no-op)
        return super().forward(maybe_gather_tp_input(self, input))

class RowParallelLinear(Linear):
    def forward(self, input):
        output = self._linear(input, self.weight, self.bias)      # partial sum on every TP rank
        return spmd.redistribute(
            output, tp_group,
            src=spmd.P,
            dst=spmd.S(0) if spmd_dense_sp_enabled() else spmd.I,  # reduce-scatter / all-reduce
        )
```

反向通信由 `redistribute()` 自带的反向给出：`S(0) → R` 的反向是 reduce-scatter，`P → S(0)` 的反向是 all-gather；不开 SP 时 `I → R` 的前向什么都不做，反向是一次 all-reduce。

> [!WARNING] 改声明不会改通信
>
> 把某层的 `output_shardings` 从 `S(0)` 改成 `R`，训练不会多出一次 all-gather：类型检查关着时，这个改动没有任何效果；开着时会报布局不符。要换通信，得换 module 的实现，例如 `AsyncTensorParallelTransform` 把这两个类整个换成边传边算的 `AsyncColumnParallelLinear` 与 `AsyncRowParallelLinear`。

### 4. 谁把参数切开

`Module._parallelize()` 递归走一遍子模块，做两件事：

1. 按 `state_shardings` 把参数切成本 rank 的那一块。此时它是普通张量加一个 SPMD type，下一章的 `fully_shard()` 再把它变成 DTensor。
2. 给 `forward` 包一层边界检查。打开 `debug.spmd_typechecking` 后，实际布局和声明对不上就报错；默认关闭，不影响速度。

> [!NOTE] norm 的梯度还差一次归约
>
> norm 的权重在 TP 组里是复制的。开 SP 时每个 TP rank 只算了自己那一半 token，所以 norm 的梯度在 TP 组内是部分和，还差一次 all-reduce。这次归约由 FSDP 在归约梯度时顺手做掉，模型代码里看不到它。

## 五、FSDP2：一层一个单元

### 1. 怎样划单元

FSDP2 的入口是 `fully_shard(module)`。它把这个 module 里的参数切成 DTensor，并注册 hook：module 要用时一次取回全部参数，用完一起释放。这一组同进同出的参数叫一个 FSDP 单元。

单元划多大，是显存和通信次数的折中：整个模型一个单元，临时显存就是整个模型；每个 Linear 一个单元，通信次数多、每次都很小。`apply_fsdp_to_decoder()` 选择一个 Transformer 层一个单元，三个关键设置是：

- **切在哪**：默认切第 0 维。TP 已经切过一次，所以每个参数是二维网格上的 DTensor。
- **精度**：`MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`，取回时转成 bf16，梯度转成 fp32 再归约。
- **前向后是否释放**：`fsdp_reshard_after_forward` 的 `"default"` 在不开流水线时是释放，开了就不释放，第七章讲为什么。

即使 `dp_shard = 1` 也会调用它，因为混合精度靠它实现。

> [!NOTE] w13 为什么切第 1 维
>
> `w13` 的第 0 维只有 2，而 `dp_shard` 有 4 张卡，切第 0 维会有两张卡分不到东西。`linear_param_shard_placements()` 因此让它切第 1 维：
>
> | 权重 | 完整形状 | TP 2 之后 | FSDP 4 之后（本卡常驻） | FSDP 的放法 |
> |---|---|---|---|---|
> | `w13` | `[2, 8192, 2048]` | `[2, 4096, 2048]` | `[2, 1024, 2048]` | `Shard(1)` |
> | `w2` | `[2048, 8192]` | `[2048, 4096]` | `[512, 4096]` | `Shard(0)` |
>
> Table: FFN 两个权重经 TP 2 与 FSDP 4 切分后的形状

> [!NOTE] 首尾两层不按「一层一个单元」
>
> - **共用权重时**（本篇）：embedding、最后的 norm 和输出层放进同一个单元，否则同一个参数会取回两次。这个单元前向后不释放，因为反向一开始就要用，所以每个 micro-batch 只取回一次。
> - **不共用时**：embedding 自成一个单元。它的反向只需要 token 下标，不读权重，所以设了 `set_unshard_in_backward(False)`，省掉反向那次取回。
> - **根模块**：最后对整个模型再调一次 `fully_shard()`。已经没有剩下的参数可切，它的作用是让根模块把同一组通信流分发给所有单元。

> [!NOTE] Java 经验参照：FlatParameter 与每参数分片
>
> FSDP1 的 `FlatParameter` 相当于把一组字段按 offset 拼进一个 `ByteBuffer` 再整块发出去：传得快，但手上只剩一块字节，谁想按字段读写都得自己带着 offset 元数据——优化器、checkpoint 和 TP 的组合因此都要专门适配。FSDP2 让每个参数保留自己的对象（一个 `Shard(0)` 的 DTensor），只在 `foreach_all_gather()` 里临时拷进连续 buffer，相当于「对象照旧，发送时才打包」。不一样的地方在动机：Java 里拼 buffer 多半为了省 GC 和系统调用，这里省的是集合通信的次数，而且 FSDP2 并没有退回逐参数通信——一个单元仍然只发一次 all-gather。

### 2. 一个单元的五个动作

1. **前向前** `pre_forward()`：`foreach_all_gather()` 把本卡的分片转成 bf16，拷进一段连续 buffer，发一次 all-gather。
2. **等结果** `wait_for_unshard()`：让 GPU 的计算流等这次 all-gather 完成，CPU 不等；再从 buffer 切出每个完整参数，挂到 module 上。
3. **前向后** `post_forward()`：释放完整参数，module 上又换回 fp32 分片。
4. **反向前** `pre_backward()`：再取回一次。
5. **反向后** `post_backward()`：`foreach_reduce()` 把梯度转成 fp32，做一次 reduce-scatter，写进分片的 `.grad`。

一层虽有好几个参数，但拷进同一段 buffer，所以每次只发一个集合通信。

### 3. 对象关系与四条流

GPU 上的一条流（stream）是一个先进先出的队列，不同流上的工作可以同时进行。FSDP2 把拷贝和通信放到计算流之外的四条流上，才有机会和计算重叠：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：FSDP2 的对象关系：fully_shard 装上 FSDPState，FSDPParamGroup 驱动 unshard / reshard，四条专用 stream 做拷入和集合通信
flowchart TB
    FS["<b>fully_shard(block, mesh, mp_policy)</b><br/>block 的类换成 FSDPTransformerBlock"]
    ST["<b>FSDPState</b><br/>• 注册 _pre_forward hook<br/>• 注册 _post_forward hook<br/>• 注册 _pre_backward hook"]
    PG["<b>FSDPParamGroup</b><br/>unshard / reshard / post_backward"]
    PR["<b>FSDPParam × k（wqkv / wo / w13 / w2 ...）</b><br/>• 每个持有一个 fp32 DTensor 分片<br/>• unshard 后临时挂上完整 bf16"]
    CI["<b>all_gather_copy_in_stream</b><br/>foreach_all_gather：分片转 bf16、<br/>拷进连续 buffer"]
    AG["<b>all_gather_stream</b><br/>wait_stream(copy-in 流) 后<br/>发一次 all-gather"]
    RS["<b>reduce_scatter_stream</b><br/>foreach_reduce：bf16 梯度拷进<br/>buffer、fp32 reduce-scatter"]
    AR["<b>all_reduce_stream</b><br/>仅 HSDP：dp_replicate 维 all-reduce"]
    FS --> ST --> PG --> PR
    PR ~~~ CI
    CI -- "wait_stream" --> AG
    AG ~~~ RS
    PG <-- "pre_forward / pre_backward: unshard<br/>wait_for_unshard 后 to_unsharded" --> AG
    PG <-- "post_backward<br/>.grad 写回 fp32 分片" --> RS
    RS --> AR
    classDef stream fill:#fde68a,stroke:#b45309;
    classDef shard fill:#e0f2fe,stroke:#0369a1;
    class CI,AG,RS,AR stream;
    class PR shard;
```

流之间的先后靠 event：通信流做完记一个 event，计算流等这个 event。CPU 只管一路往各条流里放工作，自己不等。

### 4. 预取：前向靠 CPU 领先，反向靠一行代码

要让通信藏在计算后面，下一层的 all-gather 必须在这一层还没算完时就发出。前向和反向的办法不同：

- **前向：不用安排**。CPU 下发比 GPU 计算快。GPU 还在算第 0 层，CPU 已经走到第 1 层的 `pre_forward()`，把它的 all-gather 放进了通信流。这叫隐式预取。
- **反向：`_backward_prefetch()`**。前向时每个单元记下自己的次序；反向进入某个单元时，照这个次序找到前一个单元，提前发它的 all-gather。

下面的动画把四条流上的事件逐个放出来：

{% include anim.html name="torchtitan-architecture-and-source-guide-fsdp2-streams-steps" title="FSDP2 前向与反向里 copy-in、all-gather、计算、reduce-scatter 四条流上的事件与 event 依赖的逐步演示（缩小为 4 rank、2 个块、每块一个 16×16 权重）" %}

> [!NOTE] 什么时候要显式预取
>
> 隐式预取依赖 CPU 一直领先。开了专家并行后，路由要把 GPU 上的计数读回 CPU，CPU 会停下来等，领先就没了。这时 `apply_fsdp_to_decoder()` 用 `set_modules_to_forward_prefetch()`、`set_modules_to_backward_prefetch()` 逐层指定「进这一层时顺便取下一层」。让 all-gather 跑在计算流上（`fsdp_unshard_in_current_stream`）时也要这样设。

## 六、一个参数的一生与 train_step

### 1. 跟着 A[0] 走一个 step

模型、初值、梯度都与[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html#1-跟着-a0-走一个-step)和[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html#1-跟着-a0-走两个-micro-batch)的两张图相同：`A` 是 4 × 3 的矩阵，两张卡，两个 micro-batch，只开 FSDP，前向后释放：

![参数 A 在 torchtitan 的两张卡上走完一个 step：fp32 分片、临时 bf16 参数、梯度分片与六次通信的数值](/img/in-post/torchtitan-architecture-and-source-guide-one-param.svg)

**说明**：

- **①** 卡 0 有 `A` 的第 0、1 行，卡 1 有第 2、3 行，都是 fp32。没有常驻的 bf16 参数，图里少了一行。
- **②** 取回时先转 bf16 再 all-gather，省一半通信。梯度是 bf16，先转 fp32 再归约：0.5 + 0.25 = 0.75。
- **③** 第二个 micro-batch 把三次通信又走了一遍，0.75 加到 0.780。
- **④** AdamW 直接在 fp32 分片上更新，得到 0.499。没有「写回 bf16」这一步，因为没有副本。
- **⑤** 下一次前向转成 bf16，是 0.498。

**和前两篇对一下**：

- **主参数都是 0.499，下一次前向用的 bf16 都是 0.498**。三个框架算的是同一件事。
- **累加后的梯度与 Megatron 一样是 0.78003，不是 DeepSpeed 的 0.78125**。torchtitan 和 Megatron 都用 fp32 累加，DeepSpeed 默认用 bf16，低位被舍掉了。
- **发送的字节最多**。每张卡在这个 step 里发 192 字节，Megatron 是 72，DeepSpeed 是 144。多出来的部分见第 3 节。

### 2. 真实配置的时刻表

以某一层的 `feed_forward.w2.weight` 为例，完整形状 `[2048, 8192]`：

| 时刻 | 参数的状态 | 在哪里 |
|---|---|---|
| meta 构造 | 完整形状，fp32，没有存储 | `TrainingEngine._initialize_model()` |
| `parallelize()` | TP 按 `S(1)` 切成 `[2048, 4096]`；FSDP 再切成 `[512, 4096]`，成为 DTensor；仍在 meta | `models/base/module.py`、`distributed/fsdp.py` |
| `to_empty()` + `init_weights()` | 分配 `[512, 4096]` 的 fp32 并写初值 | `training_engine.py` |
| 该层前向前 | all-gather，临时出现 `[2048, 4096]` 的 bf16 | `_fsdp_state.py` 的 `_pre_forward()` |
| 该层前向后 | 释放 bf16，恢复 fp32 分片 | `_post_forward()` → `reshard()` |
| 该层反向前 | 再 all-gather；通常已由上一个单元预取 | `_pre_backward()`、`_backward_prefetch()` |
| 该层反向后 | 梯度 fp32 reduce-scatter，写进或累加到 `.grad`；bf16 参数和梯度释放 | `post_backward()` → `foreach_reduce()` |
| `optim_step()` | AdamW 更新 fp32 分片，不通信 | `components/optim/` |

Table: feed_forward.w2.weight 在一个 step 里的状态

同一件事画成时间轴，三条泳道分别是计算、通信和参数状态：

![fully_shard 参数生命周期三泳道；fp32 Shard(0) 分片常驻，前向和反向计算使用完整 bf16 临时参数，unshard / reshard 与 reduce-scatter 分别落在通信泳道](/img/in-post/torchtitan-f5-param-lifecycle.svg)

### 3. 梯度累积时通信要乘 m

一个 micro-batch 里，每个参数取回两次、归约一次，是 $$3N$$ 个元素。按字节算是 $$2 + 2 + 4 = 8$$ 字节 / 参数，因为归约走 fp32。默认设置下，累积 $$m$$ 个 micro-batch 就把这三次重复 $$m$$ 遍，一个 step 是 $$8m$$ 字节 / 参数；Megatron 的分布式优化器不管 $$m$$ 是多少都是 6。

两个开关能把它降下来：

| 设置 | all-gather | reduce-scatter | 每 step 每参数字节 | 多占的临时显存 |
|---|---:|---:|---:|---|
| 默认 | $$2m$$ 次 | $$m$$ 次 | $$8m$$ | 一两层的参数 |
| `fsdp_defer_gradient_reduction=True` | $$m + 1$$ 次 | 1 次 | $$2(m+1) + 4$$ | 累积期间，完整的梯度一直留着；参数从反向留到下一次前向 |
| 再加 `fsdp_reshard_after_forward="never"` | 1 次 | 1 次 | 6 | 从第一个前向起，完整的参数也一直留着 |

Table: FSDP 与梯度累积的三种设置

次数为什么是这些，《并行策略全景》的[「m 个 micro-batch 时 all-gather 几次」](/parallelism-strategies-which-state-to-shard.html#32-m-个-micro-batch-时-all-gather-几次)一节一步步推过。最后一行通信量降到和 Megatron 一样，代价也一样：参数和梯度在整个 step 里都是完整的，FSDP 省显存的意义就小了。把 `reduce_dtype` 改成 bf16 也能从 8 降到 6，但归约和累加的精度跟着降低。

> [!NOTE] 本篇的模型实际少于 8 字节
>
> 第五章说过，embedding 和输出层所在的单元每个 micro-batch 只取回一次。这个词表矩阵有 2.63 亿个参数，占全部的 21%，所以平均是 $$8 - 2 \times 21\% \approx 7.6$$ 字节 / 参数。模型越大，词表占比越小，越接近 8。

> [!NOTE] fp32 分片既是模型参数也是主参数
>
> Megatron 和 DeepSpeed 都有一份常驻的 bf16 参数，更新后要从 fp32 主参数拷贝过去。torchtitan 只有一份 fp32：每参数省 2 字节、少一次拷贝，checkpoint 直接存它就行。代价是每次取回之前都要先转一次 bf16。

### 4. 训练循环

`Trainer.train()` 反复调用 `train_step()`，一次是一个 step：

```text title="torchtitan train_step() 的骨架"
Trainer.train_step(data_iterator)
  取 gradient_accumulation_steps × num_pp_microbatches 个 micro-batch，累加本地有效 token 数
  global_loss_token_counts = dist_sum_tensor(本地 token 数, dp mesh)          loss 按全局 token 数归一
  engine.forward_backward(...)
    optim.zero_grad()；预处理 micro-batch（开 CP 时在这里切 token）
    for 每个梯度累积步:
      非 PP：loss = model + loss_fn；loss.backward()
      PP：  pp_schedule.step(...)
  metrics_processor.flush()                                 写出上一次记录的指标，等待与本步的 GPU 计算重叠
  engine.optim_step()
    checkpointer.maybe_wait_for_staging()                   异步 checkpoint 拷完，才能动参数
    grad_norm = clip_grad_norm_(...)                        DTensor 感知：分片范数 + 跨 PP 归约
    检查 loss（跨 loss mesh、pp 归约）与 grad_norm 是否有限      不是有限值就停在更新之前
    optimizers.step(); lr_schedulers.step(); ema.step()     EMA 默认不开
  if should_log: metrics_processor.log_async(...)           归约 loss，不等 GPU 就返回
```

**说明**：

1. **先数 token**：`dist_sum_tensor()` 得到全局有效 token 数，loss 除以它。各卡有效 token 数不同时，这样归一才对；FSDP 自带的「除以卡数」因此被 `disable_fsdp_gradient_division()` 关掉。
2. **累积**：没有 `no_sync`，每个累积步都归约，梯度直接加在分片上。
3. **`optim_step()` 开头先等 staging**：更新会原地改参数和 $$m$$、$$v$$，必须等后台把旧值拷完，否则存下去的是改了一半的参数。
4. **裁剪**：`clip_grad_norm_()` 认识 DTensor，先算分片的范数再跨卡归约。
5. **检查是否有限**：任何一张卡的 loss 或梯度出现 NaN、Inf，所有卡一起停在更新之前。

第一步之后，`set_pg_timeouts()` 把通信超时从 300 秒降到 100 秒：初始化和编译很慢，训练时则希望尽快发现卡住。

> [!NOTE] CUDA graph：第三步起不再走 Python
>
> 在 CUDA 上，`training.disable_accelerator_graphs` 默认是 `False`：前反向先正常跑两步，第三步把下发给 GPU 的全部工作录成一张 graph，之后每步直接重放。重放不再调用 Python 函数，FSDP 的 hook 也不再触发，但 all-gather、计算、reduce-scatter 都已经录在 graph 里，GPU 上的顺序不变。因此在 hook 里加打印只会看到前几步；调试时先把这个开关设为 `True`。

> [!NOTE] Java 经验参照：异步 checkpoint 的等待点
>
> `maybe_wait_for_staging()` 等的是 `staging_future.result()`，和 Java 里用 `future.get()` 守一次后台拷贝是同一回事：后台线程把这一份状态拷进另一块缓冲（这里是 CPU 的 pinned memory），主线程在改这份共享数据之前必须先等拷贝结束，否则存下去的是改了一半的参数。两处不一样：它等的只是「拷出显存」这一步，真正写盘由另一个 future 负责（`maybe_wait_for_saving()`）；而 `async_mode` 默认是 `"disabled"`，此时根本没有 future，这一行直接返回。

### 5. 对象总表

把前面出现的对象放在一起。常驻在 GPU 上的都是分片，完整形状只在一层计算时出现；CPU 上只有描述和游标：

| 对象 | 谁创建 | 放在哪 | 活多久 |
|---|---|---|---|
| `ParallelismContext` 与各张 DeviceMesh | `TrainingEngine` 构造时，`build_mesh()` | CPU，背后是各轴的通信组 | 整个 run |
| `ShardingConfig` | 模型的配置函数 | CPU，挂在每个 module 的 `Config` 上 | 整个 run |
| `FSDPState`、`FSDPParamGroup`、`FSDPParam` | `fully_shard()` | CPU，管 GPU 上的 buffer 和流 | 整个 run |
| fp32 参数分片（DTensor） | `to_empty()` + `init_weights()` | GPU | 整个 run |
| fp32 梯度分片 `.grad` | `foreach_reduce()` | GPU | 反向结束到下一次 `zero_grad()` |
| AdamW 的 $$m$$、$$v$$ | 第一次 `optimizers.step()` | GPU | 整个 run，随 checkpoint 存取 |
| 完整 bf16 参数 | `foreach_all_gather()` | GPU，临时 | 一层的前向；反向再出现一次 |
| 数据游标（Grain 迭代器状态） | `GrainDataLoader` | CPU | 整个 run，进 checkpoint |

Table: torchtitan 的核心对象

> [!NOTE] 改了 DP 度数，数据游标接不上
>
> 游标按 `dp_rank_0`、`dp_rank_1` 分别存，并记着 `dp_world_size`。换一个 DP 度数恢复时，参数能重新切分，游标会直接报 `ValueError`。

## 七、流水线：逐行读动作表

本篇的 8 卡配置没有开流水线。模型更大时，按层切成几段（stage），每段放在不同的卡上。1F1B 调度本身见《并行策略全景》的[「流水线并行」](/parallelism-strategies-which-state-to-shard.html#五流水线并行)一节；Megatron 把它写成[三段循环](/megatron-lm-architecture-and-source-guide.html#2-三段循环)，PyTorch 则能把它写成一张表。

### 1. 先切 stage，再在 stage 里切参数

`pipeline_llm()` 分三步：

1. 按 `pipeline_parallel_layers_per_stage` 决定每个 stage 有哪些层。首尾两段可以少几层，用来平衡 embedding 和输出层。
2. 每个 stage 从完整的 meta 模型深拷贝一份，删去不属于自己的层，包成一个 `PipelineStage`。
3. 对每个 stage 各自执行 `parallelize()`。所以 TP 和 FSDP 都发生在 stage 内部。

### 2. 只有计算的表

2 个 stage、4 个 micro-batch 时，rank 0 要做 8 件事。每个动作写成「stage 编号 + 类型 + micro-batch 编号」，`0F1` 就是 stage 0 对第 1 个 micro-batch 做前向：

| 序 | 动作 | 做什么 | 做完后还有几份激活在等反向 |
|---:|---|---|---:|
| 1 | `0F0` | micro-batch 0 的前向，激活发给 stage 1 | 1 |
| 2 | `0F1` | stage 1 正在算 0，自己不空等，先做 1 的前向 | 2 |
| 3 | `0B0` | 0 的梯度回来了，做它的反向，激活释放 | 1 |
| 4 | `0F2` | 腾出了位置，做 2 的前向 | 2 |
| 5 | `0B1` | 1 的反向 | 1 |
| 6 | `0F3` | 最后一个前向 | 2 |
| 7 | `0B2` | 2 的反向 | 1 |
| 8 | `0B3` | 3 的反向 | 0 |

Table: rank 0 的动作表（PP = 2，4 个 micro-batch）

最后一列始终不超过 2，等于 stage 数。这正是 1F1B 省显存的地方：在途的激活由 stage 数决定，不随 micro-batch 数增长。

### 3. 加上 FSDP：表里多几行

stage 0 的参数也被 FSDP 切开了。要在什么时候取回？如果每个动作前后都取一次、放一次，8 个动作就是 8 次 all-gather。动作表的做法是把取回和释放也写成动作，用一个函数插进表里：

![rank 0 的动作表：先只有 8 个计算动作，再加上 UNSHARD 和 RESHARD，最后加上梯度归约](/img/in-post/torchtitan-architecture-and-source-guide-action-table.svg)

- **`UNSHARD`**：`_add_unshard_reshard()` 往后看，stage 0 第一次要用到时插一个取回。后面每个动作都还要用它，所以一直不释放。
- **`RESHARD`**：再没有动作用到这个 stage 了，才释放。
- **`REDUCE_GRAD`、`WAIT_REDUCE_GRAD`**：四个反向的梯度先在本地累加，最后一个做完才归约一次。

结果是**一个 step 只有一次 all-gather、一次 reduce-scatter**，与 micro-batch 数无关。代价是整个 stage 的完整参数和梯度要留到 step 结束，不过一个 stage 只是模型的 1/p。这也回答了第五章的问题：开了流水线，`"default"` 就不在前向后释放。

最后 `_add_send_recv()` 按依赖关系插进收发，rank 0 的表从 12 行变成 24 行：

```text title="rank 0 的完整动作表（按 schedules.py 里的变换函数生成）"
0UNSHARD
0F0 0SEND_F0   0F1 0SEND_F1
0RECV_B0 0B0 0WAIT_SEND_F0   0F2 0SEND_F2
0RECV_B1 0B1 0WAIT_SEND_F1   0F3 0SEND_F3
0RECV_B2 0B2 0WAIT_SEND_F2
0RECV_B3 0B3 0WAIT_SEND_F3
0REDUCE_GRAD 0WAIT_REDUCE_GRAD 0RESHARD
```

每个前向后面跟一个 `SEND_F`，把激活发给下游；每个反向前面有一个 `RECV_B`，等梯度回来；`WAIT_SEND_F` 确认激活已经发完，可以释放。

> [!NOTE] 1F1B 默认并不查这张表
>
> 执行动作表的是 `_PipelineScheduleRuntime`，交错和 zero-bubble 这些每张卡有多个 stage 的调度走它。单 stage 的 `Schedule1F1B` 走自己的 `_step_microbatches()`，写法和 Megatron 的三段循环几乎一样，把收发合并成一次 `_batch_p2p()`。它的归约也只在最后一个反向之后做一次。上面的表是用同一组变换函数作用在 1F1B 的计算顺序上得到的。

### 4. 换调度就是换一张表

执行器不关心表是怎么来的：

- **交错、zero-bubble**：重写 `_calculate_single_rank_operations()`，生成另一张计算表，后面几步变换照用。zero-bubble 把反向拆成 `I`（对输入求导）和 `W`（对权重求导）两种动作。
- **手写**：`pipeline_parallel_schedule_csv` 指定一个 CSV，由 `_load_csv()` 读进来。

一条 `step` 里谁先谁后完全摆在表上，换调度不用改执行代码。Megatron、DeepSpeed、PyTorch 三种写法的取舍见《三个框架对比》的[「进程组与 1F1B：写在哪一层」](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html#五进程组与-1f1b写在哪一层)一节。

> [!NOTE] 接收 buffer 什么时候分配
>
> 形状在第一个 micro-batch 时推断一次，buffer 本身不提前分配：每次发出接收之前才申请，那个 micro-batch 用完就释放。

## 八、上下文并行：只通信 K、V

序列很长时，可以沿 token 维再切一刀，几张卡合算一条序列，这条轴叫 `cp`。大部分层对每个 token 单独计算，切开互不影响，只有 attention 需要看到别人的 token。所以打开它只要换掉每层的 inner attention：

```python title="给一份配置打开 CP 的写法（示意）"
parallelism = ParallelismConfig(data_parallel_shard_degree=4, context_parallel_degree=2)
config = apply_transforms(config, [
    ContextParallelTransform(inner_attention_map={
        VarlenInnerAttention: AllGatherKVVarlenInnerAttention,   # or an Ulysses variant
    }),
])
```

一共改了三处：

- **输入**：`Decoder` 在预处理时沿 token 维切给各 `cp` rank，默认连续切。
- **attention**：换成下表两种做法之一。
- **参数**：形状不变。`cp` 轴并入 FSDP 的分片轴，参数因此切得更细，梯度归约也覆盖这条轴。

| 做法 | 每层传什么 | 限制 |
|---|---|---|
| `AllGatherKV…` | Q 只留自己那段，K、V 在 `cp` 组里 all-gather 完整；反向是 reduce-scatter | 每张卡放得下完整的 K、V |
| `Ulysses…` | 用 all-to-all 把「按 token 切」换成「按 head 切」，每张卡算完整序列的一部分 head，算完再换回来 | head 数能被 TP × CP 整除 |

Table: torchtitan 两种 CP attention 的区别

第一种为什么只要收齐 K、V：每个 token 用自己的 Q 去查所有 token 的 K、V，所以 Q 各算各的，K、V 要齐。用分组查询注意力时 K、V 的头数少于 Q，要传的更少。通信量的推导见《并行策略全景》的[「上下文并行」](/parallelism-strategies-which-state-to-shard.html#四上下文并行)一节。

> [!NOTE] 因果掩码让各卡的计算量不均
>
> 连续切分时，序列靠后的那段要看更多 token。用 FlexAttention 且走 all-gather 时，可以配 `context_parallel_load_balancer` 给 token 换序，让各卡的计算量更平均。

## 九、本文小结

1. **先切后分配**：meta 上定形状，TP 与 FSDP 决定分片，`to_empty()` 才分配，优化器最后建。
2. **fp32 分片就是主参数**：每卡常驻 $$16N/N_d$$ 字节（再除以 TP 度数），没有第二份 bf16；bf16 只在一层计算时出现。
3. **TP 的布局是声明，通信是代码**：`ShardingConfig` 不发通信，改通信要换 module 的实现。
4. **通信乘 m**：默认每个 micro-batch 都是两次取回、一次 fp32 归约，$$8m$$ 字节 / 参数；推迟归约、前向后不释放，可以降到 6，代价是完整参数和梯度留在显存里。
5. **流水线是一张动作表**：取回、归约、收发都是表里的一行，所以能和 FSDP 自由组合。

三个框架到这里都各自读完了。下一篇 [《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)用同一个模型、同样的卡数，把显存和通信摆在一起比。

本篇涉及的源码位置（torchtitan v0.5.0 与 PyTorch 2.16.0）：

| 路径 | 内容 | 本文 |
|---|---|---|
| `torchtitan/train.py`、`trainer.py`、`training_engine.py` | `Trainer`：取数、日志、`train_step()`<br/>`TrainingEngine`：`initialize()`、`forward_backward()`、`optim_step()` | 第三、六章 |
| `torchtitan/config/` | `TrainingConfig`、`PrecisionConfig`、`ParallelismConfig`、`CommConfig`<br/>`configurable.py`：`Config.build()`<br/>`transform/context_parallel.py`：`ContextParallelTransform` | 第三、八章 |
| `torchtitan/distributed/parallelism_context.py` | `ParallelismContext`：`from_config()`、`build_mesh()`、`get_mesh()` | 第二章 |
| `torchtitan/models/base/{module,sharding,model}.py` | `Module._parallelize()`、`ShardingConfig`<br/>`BaseModel.parallelize()`、`pipeline()` | 第四章 |
| `torchtitan/models/common/decoder_sharding.py`、`linear/linear.py` | 各种层的布局声明<br/>`ColumnParallelLinear`、`RowParallelLinear` | 第四章 |
| `torchtitan/models/llama3/flavors.py`、`torchtitan_recipes/models/llama3.py` | `build_model_config()`、`_1b()`<br/>可以直接跑的 `llama3_8b()`、`llama3_70b()` | 第三章 |
| `torchtitan/distributed/fsdp.py` | `apply_fsdp_to_decoder()`、`get_fsdp_reshard_after_forward_policy()`、`linear_param_shard_placements()` | 第五章 |
| `torchtitan/distributed/pipeline_parallel.py` | `pipeline_llm()`、`_build_pipeline_schedule()`、`_pipeline_module_split()` | 第七章 |
| `torchtitan/models/common/attention/cp_attention.py`、`distributed/context_parallel.py` | `AllGatherKV…InnerAttention`、`Ulysses…InnerAttention`<br/>`cp_all_gather_tensors()`、`shard_tensors()` | 第八章 |
| `torchtitan/components/`、`observability/`、`distributed/utils.py` | 数据、优化器、checkpoint、loss<br/>指标、profiler<br/>`clip_grad_norm_()`、`dist_sum_tensor()`、`set_pg_timeouts()` | 第六章 |
| `torch/distributed/device_mesh.py`、`tensor/_api.py` | `DeviceMesh`、`init_device_mesh()`<br/>`DTensor.redistribute()`、`to_local()`、`full_tensor()` | 第二章 |
| `torch/distributed/fsdp/_fully_shard/` | `_fully_shard.py`：`fully_shard()`、`FSDPModule`<br/>`_fsdp_state.py`：三个 hook<br/>`_fsdp_param_group.py`：`unshard()`、`wait_for_unshard()`、`reshard()`、`_backward_prefetch()`<br/>`_fsdp_collectives.py`：`foreach_all_gather()`、`foreach_reduce()` | 第五、六章 |
| `torch/distributed/pipelining/{schedules,stage,_backward}.py` | `Schedule1F1B`、`_Action`、`_PipelineScheduleRuntime`、`_add_unshard_reshard()`、`_add_reduce_grad()`、`_add_send_recv()`<br/>`PipelineStage` | 第七章 |

Table: 本篇涉及的源码位置

配套代码在 [`ai-learning-labs/large-scale-training/`](https://github.com/arganzheng/ai-learning-labs/tree/main/large-scale-training)：`03_06_one_param.py` 打印第六章小模型的每一步，是单进程模拟；`05_torchtitan_toys.py` 用 CPU 进程真的建网格、转换布局、跑 `fully_shard`，并记录每个 hook 前后参数的形状和精度。都不需要 GPU。

## 十、自测

1. FSDP1 的 `FlatParameter` 与 FSDP2 的每参数 DTensor 通信次数相同，差别在哪？

   <details markdown="1"><summary>答案</summary>

   FSDP1 把一层拍平成一个大张量，优化器、checkpoint、TP 看不到原来的参数，要专门适配。FSDP2 的每个参数仍是独立的 DTensor，只在通信时临时拷进连续 buffer。通信量相近，可组合性不同。

   </details>

2. 模型为什么先在 meta 设备上构造？

   <details markdown="1"><summary>答案</summary>

   meta 张量只有形状，没有存储。先在上面切好，`to_empty()` 才按本卡的分片分配显存，任何一张卡都不用放下完整模型。优化器在这之后建，所以 $$m$$、$$v$$ 也只有分片那么大。

   </details>

3. 把某一层 `ShardingConfig` 的 `output_shardings` 从 `S(0)` 改成 `R`，训练会多一次 all-gather 吗？

   <details markdown="1"><summary>答案</summary>

   不会。`ShardingConfig` 只声明参数怎么切、边界上激活应该是什么布局，不插入通信；类型检查默认关闭，这个改动没有效果，打开后会报布局不符。通信是 `ColumnParallelLinear` 与 `RowParallelLinear` 的 `forward` 里显式的 `spmd.redistribute()`，要改通信得换 module 的实现。

   </details>

4. 为什么 `Shard(0)` → `Replicate` 是 all-gather，而 `Partial` → `Replicate` 是 all-reduce？

   <details markdown="1"><summary>答案</summary>

   前者每张卡缺的是别人的行，拼起来就行。后者每张卡都有完整形状，但数值只是部分和，要逐元素相加。

   </details>

5. 累积 4 个 micro-batch，默认设置下每个参数每 step 发多少字节？打开 `fsdp_defer_gradient_reduction` 后呢？

   <details markdown="1"><summary>答案</summary>

   默认是 $$8 \times 4 = 32$$ 字节。打开后归约只剩一次，参数也不再在每次反向后释放：all-gather 5 次、reduce-scatter 1 次，$$2 \times 5 + 4 = 14$$ 字节。代价是累积期间完整的梯度一直留在显存里，参数也要从反向留到下一次前向。

   </details>

6. 一个 stage 做 8 个 micro-batch，动作表里有几个 `UNSHARD`？

   <details markdown="1"><summary>答案</summary>

   单 stage 的 1F1B 只有一个。参数在第一个动作之前取回，后面每个动作都要用，所以一直留到梯度归约完才 `RESHARD`。

   </details>

[^q0]: 常驻的只有 fp32 分片，它同时就是主参数，每张卡一份，互不重叠。bf16 参数是临时的：每层前向前由 FSDP 的 hook 转精度并 all-gather，前向后释放；反向前再取回一次，反向后连同完整梯度一起释放。更新直接在 fp32 分片上做，不需要写回（[第六章](#六一个参数的一生与-train_step)）。
