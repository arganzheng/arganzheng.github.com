---
layout: post
series: large-scale-training
title: "大规模训练工程（04）：DeepSpeed——从优化器状态切起的架构与源码导读"
subtitle: "DeepSpeed: Architecture and Source Guide"
tags: [DeepSpeed, Distributed Training, AI, AI-Infra]
catalog: true
date: 2026-06-16
updated: 2026-12-30
---

> **更新 @2026-12-29**：DeepSpeed v0.19.2 → v0.20.4，PyTorch 2.13.0 → 2.16.0。变了的结论：AutoTP 训练可以与 ZeRO-3 组合；流水线多了 DualPipeV 调度；Apex AMP 这条路径已删除。一处更正：与流水线不兼容的是 Stage 2 和 Stage 3，不只是 Stage 3。

> [!NOTE]
> 本文源码引用以 DeepSpeed v0.20.4、PyTorch 2.16.0 为准。

[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)把完整的 bf16 参数一直留在卡上。DeepSpeed 的 ZeRO Stage 3 走了另一头：参数在模型构造时就被切碎，`param.data` 平时是一个 0 元素的空张量，前向、反向用到时才临时拼回来。这样每张卡的常驻状态随卡数等比例下降，难处也都在这里：什么时候拼、什么时候扔、最多同时留多少。本篇读 DeepSpeed 0.20.4 怎样回答这几个问题。读完应当能回答：

> **一个 bf16 参数在 DeepSpeed Stage 3 里存在哪里、什么时候被 all-gather、什么时候被释放、它的 fp32 主副本在哪张卡上？[^q0]**

## 一、总览

### 1. DeepSpeed 怎样接管一个模型

DeepSpeed 是微软开源的训练框架，核心是 ZeRO：优化器状态、梯度、参数分三级切到 DP 组的 $$N_d$$ 张卡上。与 Megatron 不同，模型不需要用它的层来写，任意一个 `nn.Module` 包进 `DeepSpeedEngine` 就能用。用户写自己的训练循环，只把三处调用换成 engine 的方法：`engine(batch)`、`engine.backward(loss)`、`engine.step()`。

本篇的配置是 8 卡、ZeRO-3、DP = 8，模型形状与[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html#2-每张卡-450-gb-的账)相同，约 1,498,482,688 个参数。下图上半部分是每张卡常驻的东西，下半部分是算到某一层时临时拼出来的：

![上排是 W_k 的 8 个常驻分片；下排是前向 pre-hook all-gather 后，每卡临时持有的完整 bf16 W_k](/img/in-post/deepspeed-f1-8-gpus-zero3.svg)

- **常驻**：权重 $$W_k$$ 切成 8 片，每张卡一片。bf16 参数、bf16 梯度、fp32 主参数和 Adam 的 $$m$$、$$v$$ 都只有自己那 1/8。
- **临时**：前向到这一层时，8 片拼成完整的 bf16 $$W_k$$，8 张卡上暂时各有一整份；用完就释放。

### 2. 每张卡 3.0 GB 的账

| 常驻项 | 每参数字节 | 8 卡之和 | 每卡（$$N_d = 8$$） |
|---|---:|---:|---:|
| bf16 参数分片 `ds_tensor` | 2 | 3.00 GB | 375 MB |
| bf16 梯度分区 | 2 | 3.00 GB | 375 MB |
| fp32 主参数 + Adam 的 $$m$$、$$v$$ | 12 | 17.98 GB | 2,248 MB |
| 合计 | 16 | 23.98 GB | 2,997 MB |

Table: ZeRO-3、DP=8 时每卡的常驻字节（$$N \approx 1.50 \times 10^9$$）

每一行都是「每参数字节 × $$N / N_d$$」，合计 $$16N/N_d$$，约 3.0 GB / 卡。

梯度是 2 字节而不是 4：`data_types.grad_accum_dtype` 不写时取模型的精度，这里是 bf16。写成 `"fp32"` 就变成 4 字节，合计 $$18N/N_d$$。

表里没有临时项。一个 Transformer 层约 60.8M 个参数，bf16 是 121.6 MB，但预取会让后面几层提前进来，同时活着的不止一层。它由三个阈值控制，这份配置实测最高 2.44 GB，第六章讲规则和测法。

### 3. 一个 step 的主线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：DeepSpeed 从构造模型到一个 step 结束的主线（Stage 3）
flowchart TB
    subgraph INIT["启动时做一次"]
        direction TB
        A["<b>deepspeed.zero.Init</b><br/>• 每个 module 构造完，参数就切成 N_d 段<br/>• 本卡只留一段 ds_tensor<br/>• param.data 换成空张量"]
        B["<b>deepspeed.initialize()</b><br/>• 建 DeepSpeedEngine，持有用户的模型<br/>• 按 stage 挑选 ZeRO 优化器<br/>• 给每个子 module 挂四个 hook"]
        A --> B
    end
    subgraph MB["每个 micro-batch 一遍"]
        direction TB
        C["<b>engine(batch)</b><br/>• 前向 hook：all-gather 参数，顺带预取后面的<br/>• 算完释放近期不再用的"]
        D["<b>engine.backward(loss)</b><br/>• 反向 hook：已释放的参数再 all-gather 一次<br/>• 梯度攒进 bucket，满了就 reduce-scatter"]
        C --> D
    end
    E["<b>engine.step()</b><br/>• 不到梯度累积边界，只计数<br/>• 到了边界，Adam 更新 fp32 分区<br/>• 转成 bf16 写回 ds_tensor"]
    B --> C
    D --> E
    E -.->|"参数不在 step 里取回，等下一次前向"| C
    classDef init fill:#e3f2fd,stroke:#1565c0
    classDef mb fill:#e8f5e9,stroke:#2e7d32
    classDef st fill:#fff3e0,stroke:#b45309
    class A,B init
    class C,D mb
    class E st
```

和 Megatron 相比，通信的位置变了：两次 all-gather 和一次 reduce-scatter 都在「每个 micro-batch 一遍」的框里。

### 4. 本文的章节安排

先认对象、跑起一份配置；再从简单的 Stage 1/2 读到 Stage 3；最后跟着一个参数走一遍，看通信要乘几：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先看 engine 怎样接管训练循环，再从 Stage 1/2 读到 Stage 3，最后把一个参数的一生串起来
flowchart TB
    subgraph BASE["认对象、跑起来"]
        direction TB
        C2["<b>来龙去脉与六层抽象（第二章）</b><br/>• 从切优化器状态到切参数<br/>• 六层谁依赖谁"]
        C3["<b>8 卡任务与 engine 的三个调用（第三章）</b><br/>• JSON 里的批次、精度、stage<br/>• 三个调用各做什么<br/>• DP 组从哪来"]
        C2 -->|"用一份 JSON 把六层开起来"| C3
    end
    C4["<b>Stage 1 与 Stage 2：扁平分区（第四章）</b><br/>• 参数完整，切 fp32 主参数<br/>• 两级差在归约时机和留下什么"]
    subgraph S3["Stage 3：参数也切开"]
        direction TB
        C5["<b>参数怎样变成碎片，何时取回（第五章）</b><br/>• zero.Init 与 ds_tensor<br/>• 四个 hook 取回和释放"]
        C6["<b>预取、释放与停止线（第六章）</b><br/>• 三个旋钮各管什么<br/>• 默认阈值下预取到哪里停"]
        C7["<b>一个参数的一生（第七章）</b><br/>• 跟着 A[0] 走两个 micro-batch<br/>• 通信要乘 m"]
        C5 -->|"等到用时才取，计算会停下来"| C6
        C6 -->|"连起来看，再算通信总账"| C7
    end
    C8["<b>流水线引擎（第八章）</b><br/>• 调度是一串指令<br/>• 只能和 Stage 1 组合"]
    C3 -->|"engine 按 stage 挑优化器类"| C4
    C4 -->|"完整的参数还占着 2N"| C5
    C7 -->|"模型再大，要按层切"| C8
    classDef base fill:#e3f2fd,stroke:#1565c0
    classDef s12 fill:#f3e5f5,stroke:#7b1fa2
    classDef s3 fill:#e8f5e9,stroke:#2e7d32
    classDef pp fill:#fff3e0,stroke:#b45309
    class C2,C3 base
    class C4 s12
    class C5,C6,C7 s3
    class C8 pp
```

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 来龙去脉与六层抽象 | ZeRO 三级、offload、ZeRO++<br/>六层的依赖关系 |
| 三 | 8 卡任务与 engine 的三个调用 | `ds_config.json`、`train_ds.py`<br/>梯度累积边界谁来判断<br/>engine 构造时做什么<br/>进程组的三个来源 |
| 四 | Stage 1 与 Stage 2 | 拍平、均分、克隆成 fp32<br/>两级的差别<br/>一个 bucket 归约前后 |
| 五 | Stage 3（一） | `ds_tensor` 与空壳<br/>hook 与参数的三种状态<br/>梯度和 `step()` |
| 六 | Stage 3（二） | trace 与预取<br/>三个旋钮<br/>六个阈值调大调小会怎样 |
| 七 | 一个参数的一生 | 小模型的数值<br/>真实配置的时刻表<br/>梯度累积时通信乘 m<br/>对象总表 |
| 八 | 流水线引擎 | 指令序列、与 ZeRO 的限制 |
| 九 | 本文小结 | 要点、源码位置、配套代码 |
| 十 | 自测 | 7 道题 |

Table: 本文的章节安排

三个框架的比较在 [《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)，本篇只读 DeepSpeed。

## 二、来龙去脉与六层抽象

### 1. 从切优化器状态到切参数

| 年 | 谁 | 当时的问题 | 怎么解决 | 效果 | 引入或遗留的问题 |
|---|---|---|---|---|---|
| 2019 | 微软 Samyam Rajbhandari 等 | 显存里最贵的优化器状态、梯度、参数都是整份常驻 | [ZeRO 论文](https://arxiv.org/abs/1910.02054)提出三级分片：Stage 1 切优化器状态、Stage 2 加切梯度、Stage 3 连参数也切 | 论文论证可训练超 100B 参数的模型 | 分片后参数要按层取回，通信模式变复杂 |
| 2020-09 | DeepSpeed 团队 | 参数本身还切不了，万亿参数要 3D 并行 | [v0.3.0](https://github.com/deepspeedai/DeepSpeed/releases/tag/v0.3.0) 一批发布：ZeRO-3、3D 并行、ZeRO-Offload 初版、1-bit Adam | 宣称可组合出万亿参数训练 | ZeRO-3 的参数取回时机要按层调度 |
| 2021 | Rajbhandari 等 | 单卡 GPU 装不下的模型只能靠多卡堆 | [ZeRO-Offload 论文](https://arxiv.org/abs/2101.06840)把 fp32 主参数与优化器计算挪到 CPU；3 月又发布 [ZeRO-3 Offload](https://www.deepspeed.ai/2021/03/07/zero3-offload.html) | 官方称单 GPU 可微调 40B 级模型 | CPU↔GPU 带宽成为新瓶颈 |
| 2023 | 微软 | ZeRO-3 每层两次 all-gather 通信量大 | [ZeRO++ 论文](https://arxiv.org/abs/2306.10209)：量化通信 + hpZ 节点内二级参数分区 | 论文报 ZeRO-3 通信量明显下降 | 多一个二级分片副本和一组配置项 |

Table: 本篇涉及的机制各来自哪一步

前两行是本篇的主体：Stage 1/2 在第四章，Stage 3 在第五到七章。offload 和 ZeRO++ 只在用到的地方提一句；把状态再搬到 NVMe 的做法见 [ZeRO-Infinity 论文](https://arxiv.org/abs/2104.07857)。

### 2. 六层谁依赖谁

下图把 DeepSpeed 的对象按依赖关系叠起来，箭头指向被依赖的一方：

![DeepSpeed 六层抽象的依赖关系，箭头向下表示「上层调用 / 依赖下层」](/img/in-post/deepspeed-f2-abstractions.svg)

自下而上：

- **进程组与通信**：`groups.py`、`pipe/topology.py`、`deepspeed.comm`（第三章）。
- **构造时分片的参数**：`zero.Init` 和 `ds_tensor`（第五章）。
- **hook 与参数协调器**：`DeepSpeedZeRoOffload` 在 module 边界挂 hook，`PartitionedParameterCoordinator` 决定取回、预取、释放（第五、六章）。
- **ZeRO 优化器**：`DeepSpeedZeroOptimizer`（Stage 1/2，第四章）和 `DeepSpeedZeroOptimizer_Stage3`（第五章），管梯度分区、fp32 主参数和更新。
- **`DeepSpeedEngine`**：包住模型，接上优化器（第三章）。
- **用户的训练循环**：只有三个调用（第三章）。

## 三、8 卡 ZeRO-3 任务与 engine 的三个调用

### 1. 一份 JSON 配置

练习项目 train-ledger 的 DeepSpeed 配置是 `runs/deepspeed/ds_config.json`：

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

现在只看决定全局的三件事：

- **批次**：每卡每次 1 条，累积 2 次，8 张卡，所以一个 step 是 1 × 2 × 8 = 16 条。三个数里给两个就能推出第三个，`train_batch_size` 省略不写。
- **精度**：`bf16.enabled` 让模型参数是 bf16，梯度也跟着是 bf16。
- **stage**：3，参数、梯度、优化器状态都切。

`zero_optimization` 里其余的键都是阈值，要先知道机制才看得懂，留到[第六章](#4-六个阈值调大调小会怎样)。另外，`gradient_clipping` 不写时默认是 1.0，照样裁剪，要关掉得显式写 0.0。

### 2. 三个调用各做什么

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

模型实现不限，任何一份纯 PyTorch 的 Llama 都可以，`build_llama_1b()` 与 `mock_batches()` 不在本篇给出。

`engine.step()` 写在内层循环里，每个 micro-batch 都调用。它自己数到没到边界，用户不用写 `no_sync`，也不用判断要不要更新：

| 用户调用 | engine 内部做什么 |
|---|---|
| `loss = engine(batch)` | `DeepSpeedEngine.forward`：计时、flops profiler<br/>Stage 3 下是 root hook 的起点，逐层 all-gather 参数从这里开始 |
| `engine.backward(loss)` | loss 除以 `gradient_accumulation_steps`<br/>ZeRO 时先 `optimizer.scale_if_loss`，再 `loss.backward()`<br/>`_backward_epilogue`：ZeRO 时调 `optimizer.backward_epilogue()`（清 IPG bucket、结束 reduce），Stage 3 每次 `backward()` 都归约；非 ZeRO 时在梯度累积边界调 `allreduce_gradients()` |
| `engine.step()` | `is_gradient_accumulation_boundary()` 为真才进 `_take_model_step`：`optimizer.step()`（ZeRO 的 step，含裁剪、更新、all-gather）、`lr_scheduler.step()`、`zero_grad`，`global_steps += 1`<br/>不在边界时只做 `micro_steps += 1` |

Table: DeepSpeed 训练循环的三个调用

以累积 4 次为例，一个 step 里有 12 次调用，只有最后一次 `step()` 真的更新：

![gradient_accumulation_steps = 4 时 engine 的三次调用](/img/in-post/deepspeed-grad-accum-boundary.svg)

累积的只是参数更新。Stage 3 下，图里 4 次 `engine(batch)` 都要取回参数，4 次 `engine.backward(loss)` 都要归约梯度。这件事对通信量的影响在[第七章](#3-梯度累积时通信要乘-m)算。

### 3. engine 构造时做什么

`deepspeed.initialize()` 返回的 `DeepSpeedEngine` 继承 `nn.Module`，用户的模型存在 `self.module` 里。构造时分三步，关键是第三步按配置挑选优化器类：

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

DeepSpeed 的「ZeRO 优化器」是一个**包装类**：它把用户优化器 `param_groups` 里的参数换成自己切好的分片，用户的 Adam 只看得到本卡那一段。分片、hook、通信都在包装类里，engine 只在 `backward()` 和 `step()` 里调用它。

### 4. DP 组从哪来

ZeRO 切的 $$N_d$$ 是 DP 组的大小。DeepSpeed 的进程组有三个来源：

- **什么都不传**：DP 组是整个 world 的克隆（`_clone_world_group()`）。本篇的 8 张卡就是一个 DP 组。
- **传了 `mpu`**：`deepspeed.initialize(mpu=...)` 接受一个 Megatron 风格的对象，分组全部问它要。这反映了 DeepSpeed 的定位：自己只管数据并行那一维，模型并行的组由外部框架提供。
- **流水线**：`pipe/topology.py` 的 `ProcessTopology` 用一组轴和维度描述网格，`PipelineParallelGrid` 从中建出 PP、DP、MP 各组。

<details markdown="1"><summary>源码细节：MoE、hpZ、autoTP 各自建的组</summary>

`groups.py` 自己建的组有三类：

- **MoE**：`_create_expert_and_data_parallel()` / `_create_expert_data_and_model_parallel()` 建 `ep` 与 `expt-dp` 组，按 `ep_size` 命名存进字典（`_get_expert_parallel_group(group_name)`）。
- **ZeRO++ 的 hpZ**：`_create_zero_param_parallel_group()` 按 `zero_hpz_partition_size` 建节点内的「二级参数分区组」，Stage 3 反向时的参数 all-gather 走它（`ds_secondary_tensor`）。
- **autoTP**：`_init_tp_mesh_device()` 为 `tensor_parallel` 配置调用 `dist.initialize_mesh_device()`（`deepspeed/comm/comm.py`），建一个 `(data_parallel, tensor_parallel)` 的二维 DeviceMesh——这是 DeepSpeed 里少数用到 DeviceMesh 的地方。

</details>

## 四、Stage 1 与 Stage 2：扁平分区

### 1. 拍平、均分、克隆成 fp32

Stage 1/2 不切参数，每张卡上都有完整的 bf16 参数，要切的是优化器状态。参数大小不一，按参数分配会分不匀，所以 DeepSpeed 先把一个 param group 里的参数拍平，拼成一段连续内存，再平均切开。

下图用另外三个参数说明：`P`（5 个元素）、`Q`（4 个）、`R`（7 个），一共 16 个，4 张卡，每张卡 4 个。看卡 1：

![Stage 1/2：param group 拍平成 bit16_groups_flat，4 张卡各管一个分区；卡 1 克隆出 fp32 主参数，更新后写回并 all-gather](/img/in-post/deepspeed-architecture-and-source-guide-flat-partition.svg)

**说明**：

- **切点落在参数里面**：分区 1 是 `P` 的最后一个元素和 `Q` 的前三个。
- **参数是视图**：每个参数的 `.data` 指向 `bit16_groups_flat`，all-gather 一完成，所有参数就是新值。
- **补齐**：总数不是 $$2N_d$$ 的倍数时末尾补齐，让 bf16 的每一段都从 4 字节边界开始。

思路和 Megatron 的 `param_data` 一样，差别有两处：DeepSpeed 按 param group 建 buffer，Megatron 按精度；DeepSpeed 的 all-gather 在 `step()` 里同步做完，Megatron 可以推迟到下一个前向。

### 2. 两级差在哪

Stage 1 和 Stage 2 用同一个类 `DeepSpeedZeroOptimizer`，差别是 `partition_grads` 这个开关：

| | Stage 1 | Stage 2 |
|---|---|---|
| 什么时候归约梯度 | 只在梯度累积边界的那次反向 | 每次反向 |
| 边界之前，每张卡上的梯度 | 完整的一份，本地累加 | 只留与本卡分区有交集的参数 |
| 归约之后 | 反向收尾时把 `param.grad` 置空 | 与本卡分区无关的立即释放 |
| m 个 micro-batch 的通信（元素） | 归约 N + 取回 N = 2N | 归约 mN + 取回 N = (m + 1)N |

Table: Stage 1 与 Stage 2 的归约时机和留下的梯度

Stage 2 省下了完整梯度的显存，代价是累积几次就要归约几次。

### 3. 一个 bucket 归约前后

梯度不是一个一个归约的，先攒进 IPG（independent partition gradient）bucket，攒到 `reduce_bucket_size` 个元素再一起发。下图是 Stage 2 的卡 1，`P`、`Q`、`R` 都已就位：

![IPGBucket、param.grad 与 grads_in_partition 在归约前后的指向](/img/in-post/deepspeed-ipg-bucket-grads.svg)

**说明**：

- **次序是反的**：反向从后往前，bucket 里依次是 `R`、`Q`、`P`，所以同一个分区的格子不连续。
- **按分区切片再归约**：卡 1 只写回分区 1 的四个格子。
- **按整个参数拷贝**：`Q`、`P` 与分区 1 有交集，整份梯度拷进 `grads_in_partition`，共 9 个元素，多于分区的 4 个；其中归约过的只有绿格，构造主参数的 `.grad` 时再切出来。

> [!NOTE] 影响这条路径的几个开关
>
> - `overlap_comm=True`：通信放在单独的 stream 上，与反向计算重叠。
> - `reduce_scatter=True`（默认）：按分区切片归约；设为 False 时整个 bucket 做 all-reduce。默认还会把各分区的切片拼在一起做一次 all-reduce（`use_multi_rank_bucket_allreduce`），关掉则对每张卡各做一次 reduce。
> - `contiguous_gradients=True`（默认）：才有 `grads_in_partition` 这段连续内存，用来减少碎片。它在归约的那次反向里第一次用到时分配，反向结束时引用置空，显存由梯度的视图留到 `step()`。
> - 模型是 bf16、`grad_accum_dtype` 设成 fp32：不分配 `grads_in_partition`，归约结果直接加进一段正好等于分区大小的 fp32 张量。

> [!NOTE] Java 经验参照：IPG bucket 与带缓冲的批量写
>
> 梯度先攒进 bucket、满了才归约，和 `BufferedOutputStream` 攒满缓冲才真正 `write()` 是同一个权衡：调用次数少了、单次大了，总开销下降。不一样的是 flush 的自由度——`BufferedOutputStream` 何时 flush 只由本线程决定，而 bucket 的归约是集合通信，DP 组里各 rank 得刷同一批梯度、顺序一致，所以 `reduce_bucket_size` 不只是缓冲大小，它同时决定了各 rank 的同步点有多密。还有一处：flush 完缓冲就空了，而 bucket 归约完，本 rank 还要把属于自己分区的那一段梯度留下来。

### 4. step()

1. 对每个 group，用户的优化器在本卡的 fp32 分区上更新。
2. 转成 bf16，写回 `bit16_groups_flat` 里本卡那一段。
3. `all_gather_dp_groups()` 补齐其他段。

之前还有溢出检查（fp16 时）和梯度裁剪。

## 五、Stage 3（一）：参数怎样变成碎片，何时取回

### 1. 构造时就切碎

Stage 1/2 之后，每张卡还常驻完整的 bf16 参数，$$2N$$ 字节，加卡也不会少。Stage 3 把它也切开。切的时机很早：如果先构造完整模型再切，70B 的模型在切之前就已经放不下了。

`deepspeed.zero.Init` 是一个上下文管理器。在它里面构造的每个 `nn.Module`，`__init__` 一结束就被拦截，对每个参数做三件事：

1. 拉平，补齐，切成 $$N_d$$ 段。
2. 本卡那一段存进 `param.ds_tensor`。
3. `free_param()` 把 `param.data` 换成 `torch.empty(0)`。

**从这一刻起，`nn.Parameter` 只是一个壳**。`param.shape` 读出来是 `(0,)`，真实形状记在 `param.ds_shape` 里，元素个数在 `ds_numel` 里。用[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html#1-参数和梯度各放一段连续内存)里的小模型看：三个参数 `A`（4 × 3）、`B`（2 × 3）、`c`（5 个元素），2 张卡时各自单独切：`A` 每卡 6 个，`B` 每卡 3 个，`c` 补 1 个后每卡 3 个。

注意和 Stage 1/2 的区别：那里是整组参数拼起来再切，这里是**每个参数单独切**，因为取回时要按参数取。

> [!NOTE] Java 经验参照：ds_tensor 与 Hibernate 的延迟加载
>
> Stage 3 的参数像 Hibernate 的延迟加载代理：对象的壳在手上，值不在，等真正用到时才去取。有两处不一样，而且都会咬人。一是 Hibernate 在 session 关掉后访问字段会抛 `LazyInitializationException`，而 DeepSpeed 不拦截属性访问——窗口之外读 `param.data` 拿到的是 `torch.empty(0)`（`free_param()`），不报错，真实形状只留在 `ds_shape` 里。二是取回不是本地一次查询，而是一次集合通信：`GatheredParameters.__enter__` 调的是 `all_gather`，DP 组里每个 rank 都要以相同顺序进入同一次取回，少一个或顺序不同的后果是死锁，不是变慢（`partition_parameters.py` 里对参数按 `ds_id` 排序，注释写的就是防这件事）。

### 2. 四个 hook 取回和释放

模型代码照常调用 `Linear` 的前向，参数却是空的。补上参数的是挂在每个子 module 上的四个 hook：

| hook | 做什么 |
|---|---|
| 前向前 | `fetch_sub_module()`：把这个 module 直接持有的参数 all-gather 回来 |
| 前向后 | `release_sub_module()`：近期不再用的，扔掉完整的那份 |
| 反向前 | 已经扔掉的，再 all-gather 一次 |
| 反向后 | 释放 |

Table: Stage 3 挂在每个子 module 上的四个 hook

「直接持有」的意思是：一个 Transformer 层里有七个 `Linear`，取回和释放是按每个 `Linear` 做的，不是整层一起。

取回是异步的，所以参数有三种状态。下图是 2 张卡中的 rank 0，`A` 从已释放到可用：

![Stage 3 的参数、协调器与扁平分区里的对象](/img/in-post/deepspeed-stage3-ds-tensor-states.svg)

**说明**：

- **黄格是变化的字段**。`ds_tensor` 从头到尾没动过。
- **② 途中**：all-gather 已经发出，`data` 仍是空的，句柄登记在协调器里。「available 元素数」在发起时就加上，不等数据到齐，因为缓冲区这时已经分配了。
- **③ 可用**：`data` 是新拼出来的张量，和 `ds_tensor` 不共用内存，扔掉它不影响 `ds_tensor`。
- **最下面**：各参数的 `ds_tensor` 又被搬进一段连续内存 `fp16_partitioned_groups_flat`，优化器更新后往这一段里一次写回，所有 `ds_tensor` 就都是新值。

一次前反向下来，`param.data` 换了四次：空 → 完整 → 空 → 完整 → 空：

![一个 Linear.weight 的前向、反向各 all-gather 一次、各释放一次；梯度 reduce-scatter；step 只更新 fp32 shard 不 all-gather](/img/in-post/deepspeed-f4-param-lifecycle.svg)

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

### 3. 梯度和 step()

**梯度**：每个参数有一个梯度 hook。梯度算完进 IPG bucket，满了就 reduce-scatter，本卡那一段写进 `grad_partitions_flat_buffer`，然后 `param.grad = None`。第一个 micro-batch 是写入，之后是累加。这个 hook **不判断是不是梯度累积边界**，每次反向都归约，因为完整的梯度没有地方留。

**step()**：Adam 更新本卡的 fp32 分区，转成 bf16 写回 `ds_tensor`，结束。它**不取回完整参数**，等下一次前向的 hook 按需取。这就是《并行策略全景》里[「ZeRO-3 省掉优化器后那次 all-gather」](/parallelism-strategies-which-state-to-shard.html#31-一个-micro-batch2n-怎样变成-3n)的代码位置。

> [!NOTE] sub-group 与常驻的小参数
>
> 参数按 `sub_group_size`（默认 1e9 个元素）分成若干 sub-group，每个 sub-group 一对 bf16 / fp32 扁平分区，逐个更新，offload 到 CPU 或 NVMe 时可以逐个搬。
>
> 小于 `stage3_param_persistence_threshold` 的参数（各层的 norm 之类）标记为 `ds_persist`，前向、反向期间一直保持完整，`step()` 之后只对它们做 all-gather。为几千个元素反复通信不划算。

## 六、Stage 3（二）：预取、释放与停止线

### 1. 为什么要预取

如果每个 module 都等到自己的前向 hook 才发 all-gather，计算就要停下来等参数。解决办法是提前发：算当前 module 时，后面几个 module 的参数已经在路上。

提前发要知道后面是谁。PyTorch 的模型是一段 Python 代码，执行之前看不出顺序。DeepSpeed 让第一个 micro-batch 老实地逐个取，同时记下 module 的执行次序，这份记录叫 **trace**；从第二个 micro-batch 起按 trace 预取。之后每进一个 module，协调器都会核对，次序和 trace 不一致就作废重记。

### 2. 三个旋钮

预取得多，通信藏得好，但完整参数在卡上越积越多。协调器用三个阈值控制，单位都是**元素数**：

| 旋钮 | 管什么 | 默认 |
|---|---|---:|
| `stage3_prefetch_bucket_size` | 每进一个 module，沿 trace 再往后取多少 | 5e7 |
| `stage3_max_live_parameters` | 活着的完整参数到了这个数，就停止预取 | 1e9 |
| `stage3_max_reuse_distance` | 往后看这么远，期间还会用到的参数不释放 | 1e9 |

Table: 控制完整参数驻留的三个阈值（元素数）

三条容易误会的规则：

- **每进一个 module 都继续预取**，不管前几次取来的用掉没有。所以取回比释放快，会越积越多。
- **上限只拦预取**。当前 module 要用的参数照样取回；最后一个预取的参数也可以越过上限。
- **复用距离跨过前向和反向**。trace 是连成一条的，前向末尾的几层紧接着就做反向，会一直留着。

用小模型走一遍。`A`、`B`、`c` 分别是 12、6、5 个元素，各属于一个 module，柱子是计算那一刻活着的完整参数。三行是三种设置，数值按源码的取回、预取、释放规则推算：

![小模型一次前反向里活着的完整参数：不预取峰值 12、只预取一个峰值 18、默认阈值峰值 23](/img/in-post/deepspeed-architecture-and-source-guide-live-params.svg)

**说明**：

- **① 不预取，用完就放**：峰值是最大的一个参数，12。每个参数取两次，共 46 个元素，而且每次都要停下来等。
- **② 只往前预取一个**：前向 `A` 时活着的已经有 12 个，超过上限 11，不预取。反向 `B` 时活着的只有 6 个，还没到上限，于是把 12 个元素的 `A` 整个取来，变成 18。上限是 11，峰值却是 18，这就是「最后一个可以越过去」。
- **③ 默认阈值**：阈值远大于这个模型，第一次进 `A` 就把 `B`、`c` 都取来，前向之后也不放。峰值 23，等于整个模型；反向不用再取，共取回 23 个元素。

下面这个动画是同样的过程，多画了参数状态、句柄登记表和梯度的 bucket。为了看清楚，它把 `B` 和 `c` 放在同一层，每次只预取一层：

{% include anim.html name="deepspeed-architecture-and-source-guide-stage3-prefetch-steps" title="Stage 3 协调器按 trace 预取、逐层取回、计算、释放并 reduce-scatter 梯度的逐步演示（小模型分成两层，每次只预取一层）" %}

### 3. 换回 8 卡配置

本篇的 JSON 用的就是默认阈值，模型约 1.5e9 个元素：

- 每进一个 `Linear` 往后取约 5e7 个元素，比一层的 6e7 略少；而一层有七个 `Linear`，算完一层就往后取了好几层。
- 活着的完整参数达到 1e9 个元素（按 bf16 换算是 2 GB）后停止预取，释放一些才继续。
- 1e9 相当于这个模型的三分之二，所以预取不会因为「已经有一两层了」就停。

所以估临时显存时，不能只按一层的 121.6 MB 算。但 2 GB 也不是显存上限，它只是**预取的停止线**：到线之前的最后一次预取可以越过它，当前 module 自己要用的参数也照取。

这份配置实测的峰值是 **2.44 GB**，越线的正是一个词表矩阵。反向刚开始时，输出层算完释放，活着的降到 2 GB 以下，协调器接着往后预取；轮到 embedding 时，0.53 GB 的矩阵一次取来，就冲到了 2.44 GB。

> [!NOTE] 这些数怎么测的
>
> 取回、预取、释放只数元素个数，与硬件无关，所以不用 GPU 也能测：8 个 CPU 进程跑真的 DeepSpeed 0.20.4，模型每维缩到 1/8、阈值缩到 1/64，结果乘 64 换回原尺寸。脚本是配套仓库的 [`04_06_live_params.py`](https://github.com/arganzheng/ai-learning-labs/blob/main/large-scale-training/04_06_live_params.py)。激活和分配器的碎片不在里面。

要让活着的参数少一些，得把停止线和复用距离一起调小，代价是通信更难藏在计算后面，反向也要多取回一些参数。

### 4. 六个阈值调大调小会怎样

| 键 | 默认 | 调大 | 调小 |
|---|---:|---|---|
| `stage3_prefetch_bucket_size` | 5e7 | 通信更早发出，更容易被计算盖住 | 可能停下来等参数 |
| `stage3_max_live_parameters` | 1e9 | 临时显存涨 | 临时显存降，预取经常被拦 |
| `stage3_max_reuse_distance` | 1e9 | 前向末尾的参数留到反向，少取几次 | 释放得快，反向多取几次 |
| `stage3_param_persistence_threshold` | 1e5 | 更多参数一直保持完整，省去零碎的通信 | 小参数也反复取回 |
| `reduce_bucket_size` | 5e8 | 归约次数少，bucket 本身占更多显存 | 归约次数多，更早能与反向重叠 |
| `sub_group_size` | 1e9 | 每次更新的一段更长 | offload 时一次搬得少 |

Table: 六个阈值的取舍（单位都是元素数）

本篇 JSON 把 `reduce_bucket_size` 写成 5e7，其余与默认相同。

这些键一起决定显存峰值和通信重叠，但没有一个地方会把结果算出来，只能靠推理和 `see_memory_usage` 的日志调。配置之间还有隐式的约束：`bf16.enabled` 与 `fp16.enabled` 互斥，三个批次大小给两个推第三个，offload 在 Stage 1/2 与 Stage 3 下行为不同。JSON 表达不了这些，只能在启动时的校验里报错。这是「不改模型代码」换来的代价：什么时候取回、归约、释放都由 engine 决定，用户能调的是数字，不是次序。

## 七、一个参数的一生

### 1. 跟着 A[0] 走两个 micro-batch

初值、梯度、学习率都与[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html#1-跟着-a0-走一个-step)那张图相同：两张卡，两个 micro-batch，跟踪粗体的 `A[0]`。阈值按「用完就放」处理：

![参数 A 在 DeepSpeed Stage 3 的两张卡上走完一个 step：碎片、临时完整参数、梯度分片、主参数的数值与六次通信](/img/in-post/deepspeed-architecture-and-source-guide-one-param.svg)

**说明**：

- **①** 卡 0 只有 `A` 的前 6 个，bf16 和 fp32 各一份；卡 1 是后 6 个。没有任何一张卡有完整的 `A`。
- **②** 前向前 all-gather，两张卡暂时都有完整的 12 个；前向后扔掉，反向前再取一次。反向之后立刻归约：0.5 + 0.25 = 0.75，留在卡 0。
- **③** 第二个 micro-batch 把三次通信又走了一遍。0.01 + 0.02 = 0.03，加到 0.75 上。
- **④** 更新后的主参数是 0.499，写回 `ds_tensor` 是 0.498。没有通信。
- **⑤** 下一次前向取回来的就是 0.498。

**和 Megatron 对一下**。主参数都是 0.499，取回来的 bf16 都是 0.498，但累加后的梯度不同：Megatron 是 0.78003，这里是 0.78125。原因是精度：Megatron 用 fp32 累加，这里用 bf16，而 bf16 在 0.78 附近的间隔是 0.0039，精确的和落不到格点上。第一步 Adam 的更新量约等于学习率乘梯度的正负号，所以参数没受影响，差异留在 $$m$$ 和 $$v$$ 里（0.0780 对 0.0781）。累积次数很多时，可以把 `grad_accum_dtype` 设成 fp32，每参数多占 $$2/N_d$$ 字节。

### 2. 真实配置的时刻表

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

### 3. 梯度累积时通信要乘 m

**常驻**：bf16 碎片 $$2N/N_d$$、fp32 主参数 + m + v $$12N/N_d$$、梯度分区 $$2N/N_d$$（`grad_accum_dtype` 默认跟模型 dtype，即 bf16）——合计 $$16N/N_d$$；设 `data_types.grad_accum_dtype="fp32"` 则变 $$4N/N_d$$、合计 $$18N/N_d$$。**临时**：已经取回、还没释放的完整 bf16 参数，默认累积到约 `stage3_max_live_parameters` 个元素。**通信**：每个 micro-batch 里，每层前向一次 all-gather、反向一次 all-gather、一次 reduce-scatter，合计 $$3N$$ 个元素；三次都是 bf16，即 $$2+2+2=6$$ 字节 / 参数。

这是一个 micro-batch 的账。下一个 micro-batch 又重新取回、重新归约，所以 $$m$$ 个 micro-batch 是 $$3mN$$ 个元素、$$6m$$ 字节 / 参数。小模型的 24 个数（含补齐）、2 张卡、$$m = 2$$：每次通信每张卡发 12 个 bf16，24 字节；六次共 144 字节。Megatron 是 72 字节，而且 $$m$$ 再大也不变。

本篇的 8 卡配置：

- 一个 micro-batch 每卡最多发出 $$6 \times 1.498 \times 10^9 \times 7/8 \approx 7.9$$ GB。
- $$m = 2$$，一个 step 最多约 15.7 GB，默认阈值下实测 12.3 GB。

> [!NOTE] 3mN 是上界
>
> $$3mN$$ 按「反向时每个参数都重新取回」算。默认的复用距离下，前向后半段取回的参数可能一直留到反向，不用再取，实际通信量不会超过 $$3mN$$。这个 1.5B 模型实测每个 micro-batch 取回 1.34N，加上归约共 2.34N，比上界少两成多。能留到反向的参数大约以停止线的 1e9 个元素为限，所以模型越大，省下的比例越小，越接近 $$3mN$$。
>
> 把停止线调到 6e7、复用距离调到 0，峰值降到 0.64 GB，每个 micro-batch 就要取回整整 2N。
>
> 另外，把几次 `backward()` 放进 `engine.coalesce_grad_reduction()` 上下文，梯度会留到退出时只归约一次。它只省归约，参数仍然每个 micro-batch 取回。

### 4. param.data 会变，代价是什么

Megatron 的 `weight.data` 从头到尾是同一段内存。Stage 3 的 `weight.data` 一次前反向换四次，由此有两个常见的麻烦：

1. **hook 之外访问参数会拿到空张量。** 自定义的权重初始化、`param.data` 的手工操作、把参数当普通张量传给别的函数，都落在窗口之外，要用 `deepspeed.zero.GatheredParameters` 显式取回。
2. **不好调试。** 参数「不在」的那一刻，栈里看不到是谁把它释放的，只能回到 hook 的注册点和协调器的 trace 上找。

如果 hook 太密，可以用 `stage3_module_granularity_threshold` 或 `leaf_module` 配置把 hook 挂在更粗的 module 上，一次取回一整块。

### 5. 对象总表

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| `bit16_groups_flat`（Stage 1/2 的参数） | `DeepSpeedZeroOptimizer` 构造时 | GPU | 常驻 | 每张卡完整一份 |
| `single_partition_of_fp32_groups`（Stage 1/2 的主参数） | 同上 | GPU，offload 时 CPU | 常驻 | 本卡 |
| `param.ds_tensor`（Stage 3 的参数碎片） | `zero.Init` | GPU | 常驻 | 本卡，别的段要 all-gather |
| 完整的 `param.data`（Stage 3） | `fetch_sub_module()` | GPU | 从取回或预取到释放 | 每张卡各一份，内容相同 |
| `fp32_partitioned_groups_flat`（Stage 3 的主参数） | `_create_fp32_partitions()` | GPU，offload 时 CPU | 常驻 | 本卡 |
| `grad_partitions_flat_buffer`（Stage 3 的梯度分区） | `_setup_for_real_optimizer()` | 与主参数同侧 | 常驻，按参数切成视图 | 本卡 |
| IPG bucket | Stage 3 预先分配 `reduce_bucket_size` 个元素 | GPU | 缓冲常驻，内容从第一个梯度就位到归约完成 | 本卡 |
| `param.ds_secondary_tensor`（ZeRO++ 的 hpZ） | `_partition()`，设了 `zero_hpz_partition_size` 时 | GPU | 常驻 | 节点内的二级参数分区组 |

Table: DeepSpeed 的核心对象：位置、寿命与可见范围

三级 ZeRO 的差别可以从表里读出来：Stage 1 只切主参数那一行，Stage 2 多切梯度，Stage 3 让完整的 `param.data` 从常驻变成临时。

## 八、流水线引擎

### 1. 调度是一串指令

流水线是另一个 engine。`PipelineModule` 要求把模型写成一个 `LayerSpec` 列表，`_partition_layers()` 按 `partition_method` 把层分给各 stage；`PipelineEngine` 用一个 `train_batch()` 取代前向、反向、更新三个调用。

调度由 `TrainSchedule.steps()` 产出。它是一个生成器，共 `2 × (micro_batches + stages - 1)` 步，每步给出一组指令，例如「收激活、做前向」；`_exec_schedule()` 查表，逐条执行对应的方法。指令有这几类：

- **收发**：`RecvActivation`、`SendActivation`、`RecvGrad`、`SendGrad`。
- **计算**：`LoadMicroBatch`、`ForwardPass`、`BackwardPass`。
- **收尾**，只在最后一步：`ReduceTiedGrads`、`ReduceGrads`、`OptimizerStep`。

Megatron 把次序写死在三段循环里；DeepSpeed 把次序变成数据，换一种调度只需换一个生成器。

每个 stage 要准备 `num_pipe_buffers()` 块激活缓冲，值是 `max(2, min(stages - stage_id, micro_batches))`。里面的 `min` 就是 1F1B 在途的 micro-batch 数，越靠后的 stage 越少。

### 2. 和 ZeRO 的组合限制

能与流水线组合的**只有 Stage 1**：`PipelineEngine` 构造时断言 stage 小于 2，并强制 `overlap_comm=False`。Stage 2、3 每次反向都要归约，而流水线把多个 micro-batch 的前向和反向交错在一起。

> [!NOTE] DualPipeV：同一个引擎换一张调度表
>
> 调度从 `PipelineEngine._train_schedule()` 取，默认是上面的 `TrainSchedule`。把模型写成 `DualPipeVModule`（`runtime/pipe/dualpipev.py`），`deepspeed.initialize()` 就建 `DualPipeVEngine`，它重写这个方法、返回 `DualPipeVSchedule`。这是 DeepSeek-V3 用的那种双向流水线：模型切成 `2 × stages` 段，每个 rank 拿一去一回的两段，rank 0 既读数据也算 loss。它要求 `gradient_accumulation_steps ≥ 2 × stages`，`num_pipe_buffers()` 返回 `2 × micro_batches`，比 1F1B 的缓冲多。参考实现还把权重梯度推迟计算（zero bubble），DeepSpeed 这版没有做。

## 九、本文小结

1. **参数是空壳**：Stage 3 常驻的是每参数 $$1/N_d$$ 的 bf16 碎片、梯度分区和 fp32 主参数，合计 $$16N/N_d$$ 字节。
2. **hook 在 module 边界取回和释放**：一次前反向里 `param.data` 换四次；在 hook 之外读它，拿到的是空张量。
3. **临时显存由三个阈值决定**：每进一个 module 都再预取至多约 5e7 个元素，活着的达到 1e9 个才停止预取。这是停止线，不是显存上限。
4. **通信乘 m**：每个 micro-batch 最多取回两次、归约一次，上界是 $$6m$$ 字节 / 参数。累积次数多、网络又慢时，这是它输给分布式优化器的地方。
5. **Stage 1/2 是另一套数据结构**：参数完整，拍平后按卡数均分，只切主参数和梯度。

下一篇 [《torchtitan》](/torchtitan-architecture-and-source-guide.html)同样把参数切开，但分片是带名字和形状的张量，不是一维碎片。

本篇涉及的源码位置（DeepSpeed 0.20.4）：

| 路径 | 内容 | 本文 |
|---|---|---|
| `deepspeed/__init__.py`、`runtime/engine.py` | `initialize()`<br/>`DeepSpeedEngine`：`_configure_distributed_model()`、`_configure_optimizer()`、`_configure_zero_optimizer()`、`forward()`、`backward()`、`_backward_epilogue()`、`step()`、`_take_model_step()`、`is_gradient_accumulation_boundary()`、`get_data_types()` | 第三章 |
| `runtime/config.py`、`runtime/constants.py`、`runtime/zero/config.py` | `DeepSpeedConfig` 解析与校验 JSON<br/>`DeepSpeedZeroConfig`：`stage` 与各阈值 | 第三、六章 |
| `runtime/zero/stage_1_and_2.py` | `DeepSpeedZeroOptimizer`：`bit16_groups_flat`、`single_partition_of_fp32_groups`、`reduce_ready_partitions_and_remove_grads()`、`reduce_ipg_grads()`、`average_tensor()`、`step()`、`update_lp_params()`<br/>`IPGBucket` | 第四章 |
| `runtime/zero/partition_parameters.py` | `Init`：`_post_init_method()`、`_convert_to_deepspeed_param()`、`_partition()`<br/>`ZeroParamStatus`、`free_param()`、`AllGatherCoalescedHandle`、`GatheredParameters` | 第五章 |
| `runtime/zero/parameter_offload.py` | `DeepSpeedZeRoOffload`：`setup_zero_stage3_hooks()`、`_register_deepspeed_module()`<br/>不用 `zero.Init` 时的 `_convert_to_zero_parameters()` | 第五章 |
| `runtime/zero/partitioned_param_coordinator.py` | `PartitionedParameterCoordinator`：`fetch_sub_module()`、`release_sub_module()`、`record_module()`、`trace_prologue()` | 第五、六章 |
| `runtime/zero/stage3.py` | `DeepSpeedZeroOptimizer_Stage3`：`_create_fp16_partitions_with_defragmentation()`、`_create_fp32_partitions()`、`create_reduce_and_remove_grad_hooks()`、`__avg_scatter_grads()`、`partition_grads()`、`step()`、`_reassign_or_swap_out_partitioned_parameters()`、`_post_step()` | 第五、七章 |
| `runtime/pipe/{module,engine,schedule,dualpipev,topology,p2p}.py` | `PipelineModule`、`LayerSpec`、`TiedLayerSpec`<br/>`PipelineEngine`：`train_batch()`、`_exec_schedule()`<br/>`TrainSchedule`、`DualPipeVSchedule`、`PipeInstruction` 子类<br/>`ProcessTopology`、`PipelineParallelGrid` | 第三、八章 |
| `utils/groups.py`、`comm/comm.py` | `mpu` 委托、`_clone_world_group()`、`_create_expert_and_data_parallel()`、`_create_zero_param_parallel_group()`、`_init_tp_mesh_device()`<br/>对 `torch.distributed` 的封装 | 第三章 |

Table: 本篇涉及的源码位置（路径从 `deepspeed/` 起）

配套代码在 [`ai-learning-labs/large-scale-training/`](https://github.com/arganzheng/ai-learning-labs/tree/main/large-scale-training)：`03_06_one_param.py` 打印第七章小模型的每一步，是单进程模拟；`04_deepspeed_toys.py` 用 4 个 CPU 进程真的跑一遍分片、取回和归约，并与单进程的结果对数。都不需要 GPU。

## 十、自测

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

4. 如果一段代码在 forward 之外直接读 `weight.data`，会拿到什么？该怎么读？

   <details markdown="1"><summary>答案</summary>

   一个 0 元素的空张量，不报错，真实形状在 `ds_shape` 里。`param.data` 在一次前反向里变四次（空 → 完整 → 空 → 完整 → 空），只有 hook 取回到释放之间是完整的。要读就用 `deepspeed.zero.GatheredParameters`，而且 DP 组里每张卡都要一起进入，因为取回是一次集合通信。

   </details>

5. 小模型的三种设置里，② 的上限是 11 个元素，峰值为什么是 18？本篇的 8 卡配置，临时显存大约是多少？

   <details markdown="1"><summary>答案</summary>

   上限只决定要不要再预取一个，不管这一个有多大。反向 `B` 时活着的只有 6 个，低于 11，于是取来 12 个元素的 `A`，共 18 个。8 卡配置的默认停止线是 1e9 个元素，道理相同：到了线只是不再预取，当前要用的照取；实测最高到 1.22e9 个，也是被一个大矩阵冲过去的。

   </details>

6. `gradient_accumulation_steps` 从 2 改成 4，ZeRO-3 每个 step 的 DP 通信变成多少？Megatron 的分布式优化器呢？

   <details markdown="1"><summary>答案</summary>

   ZeRO-3 从 $$6N$$ 个元素变成 $$12N$$ 个：每个 micro-batch 都取回两次参数、归约一次梯度。Megatron 仍是 $$2N$$：前几个 micro-batch 只在本地累加，最后一个才归约。

   </details>

7. 小模型里，DeepSpeed 累加出的梯度是 0.78125，Megatron 是 0.78003，更新后的参数却一样，为什么？

   <details markdown="1"><summary>答案</summary>

   DeepSpeed 默认用 bf16 累加，0.78 附近的间隔是 0.0039，有舍入。第一步 Adam 的更新量约等于学习率乘梯度的正负号，与梯度大小几乎无关，所以主参数都是 0.499。舍入误差留在 $$m$$、$$v$$ 里，会影响后面的步。

   </details>

[^q0]: 常驻的是每参数 $$1/N_d$$ 的 bf16 碎片 `ds_tensor`；完整的 `param.data` 由 module 边界上的 hook all-gather 出来，前向一次、反向一次，按 trace 提前预取，近期不再用就释放；活着的完整参数达到 1e9 个元素（默认值）后停止预取。fp32 主参数也只有 $$1/N_d$$，在优化器的扁平分区里，每张卡更新自己那段后写回 `ds_tensor`。整条链见[第七章](#七一个参数的一生)。
