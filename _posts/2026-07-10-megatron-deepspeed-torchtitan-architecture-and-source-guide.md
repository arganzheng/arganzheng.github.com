---
layout: post
series: large-scale-training
title: "大规模训练工程（06）：三个框架对比——Megatron-LM、DeepSpeed 与 torchtitan"
subtitle: "Megatron-LM, DeepSpeed and torchtitan Compared"
tags: [Megatron, DeepSpeed, torchtitan, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：版本换到 Megatron Core 0.21.0、DeepSpeed 0.20.4、torchtitan v0.5.0、PyTorch 2.16.0（原为 0.18.0、0.19.2、v0.3.0、2.13.0）。变了的结论：DeepSpeed 自带的 AutoTP 能与 ZeRO-3 组合，流水线多了 DualPipeV 调度；torchtitan 的 `ShardingConfig` 只声明布局，TP 的通信写在模块里；Megatron 的进程组改为显式传递，FSDP 以 v2 为主线。

三个框架各有一篇源码导读，三份结论分别是：

- [《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)：把一个 DP 副本内的所有 bf16 参数拍进一段连续 buffer，梯度也拍进另一个 buffer，优化器只看自己那 $$1/N_d$$ 段。
- [《DeepSpeed》](/deepspeed-architecture-and-source-guide.html)：让每个参数在不用的时候只剩 $$1/N_d$$ 的碎片，用到前临时拼回来、近期不再用就释放。
- [《torchtitan》](/torchtitan-architecture-and-source-guide.html)：根本不保留常驻的 bf16 参数——常驻的是 fp32 分片，bf16 只在一层前向、反向的几十毫秒里存在。

[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)结尾用公式算出过一个数字：Llama 3 405B 用 TP 8 / PP 16 / DP 128 训练时，每张卡常驻的参数、梯度、优化器状态只有 13 GB。但公式不会告诉你：那份 bf16 参数在显存里是一个 `nn.Parameter` 还是一段大 buffer 的切片？fp32 主参数是谁在什么时候分配的？梯度算完之后经过几次拷贝才到达优化器？本篇把三份答案放在一起比：三种回答对应三种显存曲线、三种通信时间线、三种 checkpoint 格式，也对应三个框架各自最擅长的场景。

> **一个 bf16 参数在这三个框架里各自存在哪里、什么时候被 all-gather、什么时候被释放、它的 fp32 主副本在哪张卡上？[^q0] 把这条链追清楚，三个框架的架构差异就全部显现了。**

依照系列惯例，通信原语只用语义和通信量；版本基线是 Megatron Core 0.21.0、DeepSpeed 0.20.4、torchtitan v0.5.0、PyTorch 2.16.0。

## 一、总览：同一个 $$W_k$$，三种住法

同一个参数的同一个字，在三个框架里分别住在显存的什么地方？答案在于**三个框架各自从四种状态中的哪一种出发来组织代码**。

- **Megatron 从模型结构出发**（TP 切矩阵、PP 切层）：bf16 参数是一等公民，全程常驻。
- **DeepSpeed 从优化器状态出发**（ZeRO 逐级切 O → G → P）：bf16 参数是"临时物"，fp32 分区才是持久的。
- **torchtitan 从参数的表示出发**（DTensor 的 placement）：fp32 分片既是模型参数也是主参数，bf16 只是通信和计算时的临时投影。

后面每一章的显存表、通信时间线、checkpoint 差别，都能从这一句话推出来。

本文按「从哪里来 → 跑起来什么样 → 代码里长什么样 → 怎么选」组织：第二章讲三条技术路线各自怎么走到今天，第三、四章看一个 step 里显存与通信的形状，第五、六、七章把分片、进程组、流水线调度三处代码并排读，第八章回到选型，第九章用账本预测三个框架在 8 卡上的常驻显存与通信量，并给出核对的方法。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从三条技术路线到显存与通信的形状，再并排读三处代码，最后回到选型
flowchart TB
    C2["<b>来龙去脉（第二章）</b><br/>• 三条线各自的规模瓶颈与解法<br/>• 都在往「分片成为数据的属性」靠"]
    subgraph RUN["跑起来什么样：显存与通信（第三、四章）"]
        direction TB
        C3["<b>显存：一条平线和两条锯齿（第三章）</b><br/>• Megatron 全程持有完整 bf16 参数<br/>• DeepSpeed 与 torchtitan 用前取回、用后释放"]
        C4["<b>通信：两大块和每层三小块（第四章）</b><br/>• 平线：每个 step 一次 RS、一次 AG，2N 个元素<br/>• 锯齿：每个 micro-batch 每层三次，3N 个元素"]
        C3 -->|"显存曲线的形状对应通信的形状"| C4
    end
    subgraph CODE["代码里长什么样：三处并排读（第五到七章）"]
        direction TB
        C5["<b>分片在内存里长什么样（第五章）</b><br/>• Megatron 切字节区间<br/>• DeepSpeed 的 ds_tensor<br/>• torchtitan 的 DTensor"]
        C6["<b>进程组：同样 8 张卡，三种分组（第六章）</b><br/>• 全局注册表、委托优先、DeviceMesh 视图<br/>• 三者都把 TP 放最内、PP 放最外"]
        C7["<b>1F1B：调度写死在哪一层（第七章）</b><br/>• Megatron 的三段循环<br/>• DeepSpeed 的指令流<br/>• PyTorch 的动作表"]
        C5 -->|"分片要先知道自己属于哪一组卡"| C6
        C6 -->|"进程组之上是谁驱动 micro-batch"| C7
    end
    C8["<b>怎么选（第八章）</b><br/>• 模型能不能改写成框架自己的层<br/>• 极限 MFU 还是可组合性"]
    C2 -->|"三种出发点先在显存上显形"| C3
    C4 -->|"这两种形状由什么样的分片决定"| C5
    C7 -->|"三处差异合起来怎么选"| C8
    C8 -->|"三种住法在 8 卡上各占多少，按账本预测"| LED["<b>train-ledger：三框架的常驻显存与通信对账（第九章）</b><br/>• 同一个 Llama 3.2 1B 形状，三个框架各用最自然的 8 卡配置<br/>• 按账本预测常驻：4.5 GB、3.0 GB、2.47 GB<br/>• 核对方法：probe_memory.py 读 memory_stats 与 NCCL kernel 次数"]
    classDef hist fill:#e3f2fd,stroke:#1565c0
    classDef run fill:#fff3e0,stroke:#b45309
    classDef code fill:#e8f5e9,stroke:#2e7d32
    class C2,C8 hist
    class C3,C4 run
    class C5,C6,C7 code
    classDef led fill:#f3e5f5,stroke:#6a1b9a
    class LED led
```

**说明**：

- **来龙去脉**：Megatron 从切矩阵与切层出发，DeepSpeed 从 ZeRO 逐级切状态出发，torchtitan 从 PyTorch 原生的 DTensor 与 FSDP2 出发；三条线如今都在向「分片是数据自己的属性」靠（[第二章](#二来龙去脉三条线怎么走到今天)）。
- **显存**：一个 step 里完整 bf16 参数在每张卡上占多少、什么时候占——Megatron 是平线，另两个是随层起伏的锯齿（[第三章](#三显存一条平线和两条锯齿)）。
- **通信**：平线对应每 step 两大块、共 $$2N$$ 个元素；锯齿对应每层三小块、每个 micro-batch 共 $$3N$$ 个元素。折成字节，差别主要在次数而不在单次的量（[第四章](#四通信两大块和每层三小块)）。
- **分片在内存里长什么样**：同一个小模型切成两半，在三个框架里分别是连续 buffer 上的字节区间、带 `ds_*` 属性的碎片、自带 mesh 与全局形状的 `DTensor`（[第五章](#五分片在内存里长什么样)）。
- **进程组**：同样 8 张卡，三种数据结构给出三套分组，但 rank 排布的约定一致（[第六章](#六进程组同样-8-张卡三种分组)）。
- **1F1B**：同一个调度分别写成过程式三段循环、一串 PipeInstruction 指令流、一张按时间步排的动作表，决定了改调度要动哪一层（[第七章](#七1f1b调度写死在哪一层)）。
- **怎么选**：先看模型能不能改写成框架自己的层，再看更看重极限 MFU 还是并行策略的可组合性（[第八章](#八怎么选)）。
- **train-ledger：三框架对账**：同一个小模型在三个框架里各用一份 8 卡配置，用[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)的账本预测常驻显存和每 step 的通信量，再说明怎样用探针核对。前面几章的显存与通信数字都是这里的预测值，不是实测（[第九章](#九train-ledger三框架的常驻显存与通信对账)）。

三个框架的差异不是平行的九个格子：它们回答的是同一个问题，分叉在第一层，到了"谁发起通信"这一层 DeepSpeed 与 torchtitan 其实走同一条路，到了 checkpoint 又因为容器不同再次分开。第二到第五、第八章的这四层画在一起是：

```mermaid
%% 图：三个框架从同一个问题分叉、合流、再分叉的四层
flowchart TB
    Q["<b>同一个问题</b><br/>• 一张卡放不下完整的参数、梯度与优化器状态<br/>• 谁来切，切出来的那一份住在什么容器里"]

    Q --> MS
    Q --> DS
    Q --> TS

    MS["<b>Megatron：切字节区间（第五章）</b><br/>• 参数先拍进一段连续 buffer<br/>• 切点按字节落，可落在参数内部<br/>• 容器：_ParamAndGradBuffer"]
    DS["<b>DeepSpeed：切每个参数（第五章）</b><br/>• 每个参数各自 pad 后均分<br/>• 分片是带 ds_* 属性的张量<br/>• 容器：ds_tensor"]
    TS["<b>torchtitan：切每个参数（第五章）</b><br/>• 每个参数沿一维切，多数是 Shard(0)<br/>• 分片自带 mesh 与全局形状<br/>• 容器：DTensor"]

    MS --> MC["<b>通信由优化器与 DDP 发起（第四章）</b><br/>• 反向末尾：reduce-scatter 梯度<br/>• 下一步前向：all-gather 参数<br/>• 每个 step 共 2N 个元素"]
    DS --> HK
    TS --> HK
    MS -.->|"Megatron-FSDP（第二章）"| HK

    HK["<b>通信由每层的 hook 发起（第三、四章）</b><br/>• 前向、反向前取回参数<br/>• 算完释放<br/>• 每个 micro-batch 共 3N 个元素"]

    MC --> MK["<b>checkpoint 按字节区间（第八章）</b><br/>• dist_checkpointing 的 ShardedTensor<br/>• 靠 buffer 偏移重建参数"]
    HK -->|"私有约定"| DK["<b>checkpoint 按 rank（第八章）</b><br/>• ZeRO 分区原样落盘<br/>• 换并行度先转 universal"]
    HK -->|"分片自描述"| TK["<b>checkpoint 按参数名（第八章）</b><br/>• DCP 直接读写 DTensor<br/>• 换并行度就是一次重分片"]
```

**说明**：

- **同一个问题**：三个框架面对的是同一件事——把一份放不下的训练状态切到 $$N_d$$ 张卡上，分歧从"切的单位是什么"开始。
- **Megatron：切字节区间**（[第五章](#五分片在内存里长什么样)）：先把一个 DP 副本的参数拍成一段连续 buffer，再按字节平分，所以切点与参数边界无关。
- **DeepSpeed：切每个参数**（[第五章](#五分片在内存里长什么样)）：每个参数各自补齐后均分，分片是普通张量加一组 `ds_*` 属性。
- **torchtitan：切每个参数**（[第五章](#五分片在内存里长什么样)）：同样按参数切，但分片是 `DTensor`，自带 mesh 与 placement。
- **通信由优化器与 DDP 发起**（[第四章](#四通信两大块和每层三小块)）：参数常驻完整，一个 step 只有反向末尾的 reduce-scatter 和参数 all-gather 两大块。后者在打开 `--overlap-param-gather` 时由下一 step 的前向 pre-hook 发起，不开时在 `step()` 里同步发起。
- **通信由每层的 hook 发起**（[第三章](#三显存一条平线和两条锯齿)、[第四章](#四通信两大块和每层三小块)）：DeepSpeed 与 torchtitan 在这一层是同一条路——每层取回、用完释放，显存随层起伏、通信是每层三小块，每个 micro-batch 都来一遍；Megatron-FSDP（v1 与 v2 都是）打开 `optim_grads_params` 后也走这条路（[第二章](#二来龙去脉三条线怎么走到今天)）。
- **三种 checkpoint 格式**（[第八章](#八怎么选)）：容器决定格式。字节区间要靠偏移重建参数，`ds_tensor` 是私有约定所以要先转换，`DTensor` 自描述所以[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html#五重分片加载)能直接按参数名重分片。

![三个框架各用自己的 8 卡配置时，每卡参数相关的常驻显存（按账本预测）](/img/in-post/compare-f1-resident-memory.svg){: .clickable alt="三根横向堆叠条，每段上方标出该段的 dtype 与名称：Megatron TP2×PP2×DP2 ZeRO-1 分五段（bf16 参数 0.75、fp32 梯度 1.50、fp32 主参数 0.75、Adam m 0.75、Adam v 0.75）合计 4.50 GB；DeepSpeed ZeRO-3 DP8 五段（bf16 参数、bf16 梯度、fp32 主参数、Adam m、Adam v）合计 3.00 GB；torchtitan FSDP4×TP2 四段（fp32 参数＝主参数、fp32 梯度、Adam m、Adam v 各 0.618）合计 2.47 GB（括注不绑定为 3.00）。"}

**说明**：

- **Megatron**：多出来的常驻是完整的 bf16 参数和完整的 fp32 梯度。
- **DeepSpeed**：五项全部除以 $$N_d = 8$$。
- **torchtitan**：没有单独的 bf16 参数，那个 fp32 分片同时就是主参数，所以只有四段。

**这三个合计不能直接比大小。** 三份配置同时变了三样东西：

| | Megatron | DeepSpeed | torchtitan |
|---|---:|---:|---:|
| 并行配置 | TP2 × PP2 × DP2 | DP8 | FSDP4 × TP2 |
| DP 组大小 $$N_d$$ | 2 | 8 | 4 |
| embedding 与输出层 | 不绑定 | 不绑定 | 绑定 |
| 参数总数 | 1,498,482,688 | 1,498,482,688 | 1,235,814,400 |
| 每 step 的样本数 | 16 | 16 | 8 |
| 图中合计 | 4.50 GB | 3.00 GB | 2.47 GB |
| 同为纯 DP、$$N_d = 8$$ 时的字节 / 参数 | 7.5 | 2 | 2 |

Table: 三份 8 卡配置的差别与同口径下的常驻字节

最后一行才是同口径的比较：同一个模型、都用 8 路数据并行时，DeepSpeed 与 torchtitan 每参数同为 $$16/8 = 2$$ 字节，Megatron 是 $$2 + 4 + 12/8 = 7.5$$ 字节。图里 torchtitan 比 DeepSpeed 少的 0.53 GB 全部来自词表绑定，不绑定时两者都是 3.00 GB。

这张图和下面全文都只算 train-ledger 8 卡配置下**常驻**的参数相关显存，激活和每层临时 all-gather 出来的完整参数不算，那是第三章的事。

|  | Megatron-LM | DeepSpeed | torchtitan |
|---|---|---|---|
| 出发点 | 模型结构：TP 切矩阵、PP 切层 | 优化器状态：ZeRO 逐级切 O → G → P | 参数的表示：DTensor 的 placement |
| bf16 参数常驻？ | 是，每张 DP 卡一份完整 N_local | Stage 3 否，只剩 1/N_d 碎片 | 否，常驻的是 fp32 分片 |
| fp32 主参数 | 优化器内部的 1/N_d 切片拷贝 | 扁平 fp32 分区（可放 CPU） | 就是那个 fp32 分片本身，不另存 |

Table: 三种取向的三行浓缩版

<details markdown="1"><summary>完整对照表（对模型代码、状态容器、配置方式等七行）</summary>

|  | Megatron-LM | DeepSpeed | torchtitan |
|---|---|---|---|
| 出发点 | 模型结构：TP 切矩阵、PP 切层 | 优化器状态：ZeRO 逐级切 O → G → P | 参数的表示：DTensor 的 placement |
| 对模型代码 | 模型必须用它的层写 | 包裹任意 nn.Module，零侵入 | 模型用它的 Module 协议写，但层是普通 PyTorch |
| 状态容器 | 连续 buffer（参数一段、梯度一段） | 每参数一个 ds_tensor 碎片 + 扁平分区 | 每参数一个 DTensor，多数是 Shard(0) |
| 默认 DP 策略 | DDP + 分布式优化器（ZeRO-1） | ZeRO-1/2/3 由 JSON 选 | FSDP2 fully_shard（ZeRO-3） |
| bf16 参数常驻？ | 是，每张 DP 卡一份完整 N_local | Stage 3 否，只剩 1/N_d 碎片 | 否，常驻的是 fp32 分片 |
| fp32 主参数 | 优化器内部的 1/N_d 切片拷贝 | 扁平 fp32 分区（可放 CPU） | 就是那个 fp32 分片本身，不另存 |
| 配置方式 | argparse（几百个 --flag） | JSON | Python（Trainer.Config） |

Table: Megatron-LM、DeepSpeed、torchtitan 的架构差异（完整版）

</details>

本篇用到的符号：

| 符号 | 含义 |
|---|---|
| $$N$$ | 参数个数 |
| $$N_d$$、$$N_t$$、$$N_p$$ | 数据 / 张量 / 流水并行度（本篇不涉及上下文与专家并行） |
| $$N_{\text{local}} = N / (N_t \cdot N_p)$$ | 一张卡在 TP×PP 切分后持有的参数份额 |
| $$s$$、$$b$$、$$h$$、$$L$$ | 序列长、micro-batch、隐藏维、层数 |
| $$m$$ | 每个 DP 副本每 step 的 micro-batch 数 |

Table: 本篇用到的符号

三个框架都建在 `torch.distributed` 上，但用到的层次不同。下面用到两个名字：

- **DeviceMesh**：一张给 rank 编号的 n 维网格，每一维有个名字，`mesh["tp"]` 就给出每张卡自己的 TP 组。
- **DTensor**：一个张量加上它所在的 mesh、加上每一维的 placement（`Shard(d)` 沿该维切开 / `Replicate()` 各卡一份 / `Partial()` 各卡一个待归约的部分和），`redistribute` 换摆放方式时它自动发对应的集合通信。

[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)实际在用的就是这两个对象：[「FSDP1 与 FSDP2」](/parallelism-strategies-which-state-to-shard.html#5-fsdp1-与-fsdp2flatparameter-与-per-parameter-dtensor)讲 per-parameter DTensor，[「张量并行与序列并行」](/parallelism-strategies-which-state-to-shard.html#三张量并行与序列并行)的并行组在 torchtitan 里就是 mesh 的一维。

<details markdown="1"><summary>三框架用到的 torch.distributed 层次对照表</summary>

| torch.distributed 层次 | Megatron | DeepSpeed | torchtitan |
|---|---|---|---|
| ProcessGroup（new_group / all_reduce / all_gather_into_tensor …） | ✓ 直接用 | ✓ 经 deepspeed.comm 封装 | 经 DeviceMesh |
| DeviceMesh（torch/distributed/device_mesh.py） | FSDP 路径 | AutoTP 路径 | ✓ 全部并行维度 |
| DTensor（torch/distributed/tensor/）与 placement | FSDP 路径 | — | ✓ 参数与激活 |
| fully_shard / FSDP2（torch/distributed/fsdp/_fully_shard/） | 可选后端 | — | ✓ 默认 DP |
| pipelining（torch/distributed/pipelining/{stage,schedules}.py） | —（自写） | —（自写） | ✓ |

Table: 三框架用到的 torch.distributed 层次

</details>

Megatron 与 DeepSpeed 诞生于 DeviceMesh 和 DTensor 之前，各自手写了进程组管理、集合通信调用和流水线调度；torchtitan 诞生于之后，是这些原生 API 的参考用法。[《torchtitan》](/torchtitan-architecture-and-source-guide.html)讲过，它把布局和通信分成两处写：每个 module 带一份 `ShardingConfig`，声明参数怎么切、输入输出应该是什么布局，并可以按它检查；TP 的 all-gather、reduce-scatter 则由 `ColumnParallelLinear`、`RowParallelLinear` 的 `forward` 显式发出。

源码引用版本：Megatron Core core_v0.21.0、DeepSpeed v0.20.4、torchtitan v0.5.0、PyTorch v2.16.0。各框架的目录地图与逐文件导读在[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html#六源码导读)、[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html#六源码导读按优化器状态切)、[《torchtitan》](/torchtitan-architecture-and-source-guide.html#六源码导读用原生原语组合)各自的「源码导读」一章。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 来龙去脉 | 三条技术路线的演进<br/>都在往「分片成为数据的属性」靠 |
| 三 | 显存 | 一条平线和两条锯齿<br/>完整 bf16 参数什么时候占、占多少 |
| 四 | 通信 | 两大块（每 step 2N）与每层三小块（每个 micro-batch 3N）<br/>元素数、字节数与次数 |
| 五 | 分片在内存里长什么样 | 字节区间、`ds_tensor`、`DTensor` |
| 六 | 进程组 | 从全局注册表到显式传递、委托、DeviceMesh 视图 |
| 七 | 1F1B | 三段循环、指令流、动作表 |
| 八 | 怎么选 | 能不能改写成框架的层<br/>极限 MFU 还是可组合性 |
| 九 | train-ledger：三框架的常驻显存与通信对账 | 用到的文件<br/>先算再跑的预期<br/>三个 run 的配置<br/>`probe_memory.py`<br/>对账的三项 |
| 十 | 本文小结 | 要点 · 源码位置 |
| 十一 | 自测 | 题目与答案 |

Table: 本文的章节安排

## 二、来龙去脉：三条线怎么走到今天

三个框架长成三种样子，是因为它们各自由一条独立的技术路线演进而来，每次演进都在解决当时新的规模瓶颈。三条线各自的完整年表在三篇源码导读的「来龙去脉」一章：[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html#二来龙去脉)、[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html#二来龙去脉)、[《torchtitan》](/torchtitan-architecture-and-source-guide.html#二来龙去脉)。这张泳道图只把每个节点压成一个短标签放在一起看。

![三条线的演进时间线](/img/in-post/compare-f2-timeline.svg){: .clickable alt="三条泳道 2019 到 2026：Megatron 线 2019 TP、2021 1F1B、2022 SP、2023 Core、2024 EP/分布式优化器、2026 Megatron-FSDP；DeepSpeed 线 2019 ZeRO、2020 Stage 1-3、2021 Offload、2022 MoE、2023 ZeRO++、2025 AutoTP；PyTorch+torchtitan 线 2022 DTensor RFC、2023 DTensor、2024 DeviceMesh 与 FSDP2、2024 TorchTitan 论文、2026 v0.3 ShardingConfig。"}

三条线最后都在往同一个方向靠，方向是**分片成为数据的属性**：Megatron 把 FSDP 引进来（四级策略 `no_shard` / `optim` / `optim_grads` / `optim_grads_params`），DeepSpeed 用 DeviceMesh 表达 AutoTP，torchtitan 用 `ShardingConfig` 把布局写成可以检查的声明。各自从不同的起点出发，终点却越来越像。

> [!NOTE] Megatron 的 FSDP 现状（0.21.0）
>
> `--use-megatron-fsdp` 默认仍是 v1，`--megatron-fsdp-version 2` 换成 v2。v2 的接口与 PyTorch 的 `fully_shard` 很像：逐个 module 调用，参数、梯度、优化器状态各写一个 placement。官方计划弃用 v1 和 `--use-torch-fsdp2`；v2 的代码还在 `experimental/` 目录下，而且要求 TP=1。三条路径各自的限制见[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html#7-megatron-fsdp趋势)。

## 三、显存：一条平线和两条锯齿

一个 step 里，"完整 bf16 参数"这个东西在每张卡上占多少显存、什么时候占？Megatron 全程持有，所以它是一条平线；DeepSpeed 和 torchtitan 只在计算前后才需要完整参数，所以它们的占用随前向、反向起伏。[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html#5-一个-bf16-参数的一生deepspeed-stage-3)和[《torchtitan》](/torchtitan-architecture-and-source-guide.html#6-一个-bf16-参数的一生torchtitan)的「一个 bf16 参数的一生」各画过一条，这里把三条排在一起。两条锯齿按「每次只预取一层」画，是示意；DeepSpeed 默认配置的行为不是这样，见图后。

![完整 bf16 参数在一次前反向里的占用（示意：两条锯齿按每次只预取一层画）](/img/in-post/compare-f3-live-parameters.svg){: .clickable alt="三个小面板共享时间轴与 0–800 MB 纵轴：Megatron 一条 750 MB 平线；DeepSpeed 锯齿每层临时完整 bf16 121.6 MB、预取 1 层时峰值两层 243.2 MB；torchtitan 锯齿每层 TP 半片 60.8 MB、峰值两层 121.6 MB。两条锯齿是每次只预取一层的示意，只画 16 个 Transformer 层；Megatron 平线含 embedding 与输出层。"}

锯齿的形状由 labs `06_compare_toys.py saw` 照[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html#5-一个-bf16-参数的一生deepspeed-stage-3)那个 toy 的 hook 事件语义生成（gather → compute → release，预取 1 层时下一层的 gather 与当前层 compute 重叠）。横轴是 toy 的 hook 事件顺序：16 层前向加 16 层反向，中间的虚线是前向与反向的分界，峰值正好两层同时在场。单位 MB（十进制）。两条锯齿只画 16 个 Transformer 层，Megatron 的平线还包含 embedding 或输出层。三条线的高度各是：

- **Megatron**：平线是一张卡在 TP2 × PP2 下持有的全部 bf16 参数（$$N_{\text{local}} \approx 375\text{M}$$ 个元素 × 2 B ≈ 750 MB）。其中 8 层的 TP 半片约 487 MB，其余是 embedding 或输出层的半片。
- **DeepSpeed**：一层完整 bf16 是 60,821,504 个元素 × 2 B ≈ 121.6 MB，图里峰值是两层。
- **torchtitan**：一层的 TP 半片 bf16 约 60.8 MB，图里峰值是两层。

DeepSpeed 的默认阈值下，完整参数不止两层。每进一个 module，协调器都再往后预取约 `stage3_prefetch_bucket_size`（5e7）个元素，不管前几次取回的释放了没有；活着的完整参数累积到 `stage3_max_live_parameters`（1e9 个元素，bf16 约 2 GB）才停止预取。给 DeepSpeed 留显存时，要按这个上限估，不能按两层估。规则的出处见[《DeepSpeed》的「Stage 3：ds_tensor 与 hook」](/deepspeed-architecture-and-source-guide.html#4-stage-3ds_tensor-与-hook)。

叠在常驻上看：**常驻（第一章那张常驻显存图的数字）+ 临时取回的完整参数 ≈ 每卡参数相关显存**。Megatron 的完整参数已经算在常驻里，没有临时项；另两家常驻小，但取回的完整参数要单独预算。

<details markdown="1"><summary>三条时序并排：一个 DP 组内的一个参数（11 行明细表）</summary>

|   | Megatron（DDP + 分布式优化器） | DeepSpeed Stage 3 | torchtitan（FSDP2） |
|---|---|---|---|
| bf16 参数常驻形态 | 完整；param_data buffer 的视图 | 1/N_d 碎片 ds_tensor；param.data 为空 | 无；常驻的是 fp32 Shard(0) DTensor |
| bf16 参数何时完整 | 始终 | 从预取 / 取回到释放（hook 取回） | 该层前向 / 反向期间（unshard） |
| 何时释放 | 从不 | 该层前向后 / 反向后（partition），近期还要用的留着 | 该层前向后 / 反向后（reshard） |
| fp32 主参数在哪 | 优化器私有的 1/N_d 拷贝 | 扁平 fp32 分区（可 CPU） | 就是那个 fp32 分片 |
| 梯度形态 | fp32 完整 main_grad（buffer 视图） | bucket 后 reduce-scatter → 1/N_d 分区 | bf16 临时 → reduce-scatter → fp32 1/N_d 分片 |
| 优化器何时碰它 | step：拷 grad → 更新 → 拷回 bf16 段 | step：每个 sub-group 更新 → 拷回 ds_tensor | step：直接更新 fp32 分片 |
| 更新后 all-gather | 开 overlap（本篇配置）：下一 step 的前向 pre-hook 发起并等<br/>不开：step 内同步发起 | 不做（persist 参数除外）；下一 step 前向取回 | 不做；下一 step 前向 unshard |
| 通信的元素数 | 每个 step：RS(N) + AG(N) = 2N | 每个 micro-batch：AG + AG + RS = 3N | 每个 micro-batch：AG + AG + RS = 3N（不 reshard 则 2N） |
| 通信的字节 / 参数 | 每个 step：4 + 2 = 6 | 每个 micro-batch：2 + 2 + 2 = 6 | 每个 micro-batch：2 + 2 + 4 = 8 |
| 每参数常驻字节 | 2 + 4 + 12/N_d | (2 + 2 或 4 + 12)/N_d | 16/N_d |
| param.data 身份 | 固定 | 一次前反向换四次 | 一次前反向换四次（但 DTensor 自描述） |

Table: 三条时序并排：一个 DP 组内的一个参数

把表里"何时完整""何时释放""更新后 all-gather"三行画到同一条时间轴上（每个 step 一个 micro-batch，Megatron 打开 `--overlap-param-gather`）：

![三框架里一个 DP 组内的一个参数在一个 step 里的时序](/img/in-post/megatron-deepspeed-torchtitan-one-step-timeline.svg)

**例子**：Llama 3 8B（$$N = 8 \times 10^9$$），8 卡纯 DP（$$N_d = 8$$），每卡常驻的训练状态是：

- **Megatron**：$$2 + 4 + 12/8 = 7.5$$ 字节/参数，约 60 GB。bf16 参数和 fp32 梯度都是完整的一份，只有优化器状态被切。
- **DeepSpeed Stage 3**：$$(2 + 2 + 12)/8 = 2$$ 字节/参数，约 16 GB；梯度用 fp32 时是 $$(2 + 4 + 12)/8 = 2.25$$，约 18 GB。另加临时取回的 bf16 完整参数，按默认阈值最多约 1e9 个元素、2 GB。
- **torchtitan FSDP2**：$$16/8 = 2$$ 字节/参数，约 16 GB，同样另加当前层的临时 bf16 参数。

省下来的 40 多 GB 不是白给的：一次前反向通信的元素数从 $$2N$$ 涨到 $$3N$$，有 $$m$$ 个 micro-batch 就要通信 $$m$$ 遍，而 Megatron 每个 step 只有一遍。通信还拆成了每层三小块，要靠预取和计算重叠才藏得住。

</details>

最后两行解释了三个框架的"手感"：

- **Megatron**：`param.data` 可以随便读，checkpoint、日志、调试都直接看。
- **DeepSpeed**：要用 `GatheredParameters` 把参数借出来才读得到。
- **torchtitan**：拿到的是 DTensor，`full_tensor()` 或 `to_local()` 二选一，但它知道自己是什么。

## 四、通信：两大块和每层三小块

显存曲线的形状，在通信时间线上有对应的形状。平线对应两大块：Megatron 在反向末尾 reduce-scatter 梯度、由下一步的前向 pre-hook 发起参数 all-gather，都与计算重叠（按本篇打开两个 `--overlap-*` 开关）；锯齿对应每层三小块：DeepSpeed 与 torchtitan 每层前向 all-gather、反向 all-gather、反向 reduce-scatter。[《并行策略全景》的「数据并行与 ZeRO」](/parallelism-strategies-which-state-to-shard.html#二数据并行与-zero切优化器状态梯度参数)给的公式是 ZeRO-1/2 与 DP 相同（$$2N$$：reduce-scatter + all-gather）、ZeRO-3 涨到 $$3N$$、前向后不释放参数则回到 $$2N$$。

$$2N$$、$$3N$$ 数的是元素，而且默认每个 step 只有一个 micro-batch。比较三个框架要再乘两样东西：每次通信用的 dtype，和一个 step 里通信几遍。

| | 元素数 | 字节 / 参数（默认精度） | 一个 step 几遍 |
|---|---|---|---|
| Megatron（分布式优化器） | RS + AG = $$2N$$ | fp32 梯度 4 + bf16 参数 2 = 6 | 1 遍 |
| DeepSpeed ZeRO-3 | AG + AG + RS = $$3N$$ | bf16 参数 2 + 2 + bf16 梯度 2 = 6 | $$m$$ 遍 |
| torchtitan（FSDP2） | AG + AG + RS = $$3N$$ | bf16 参数 2 + 2 + fp32 梯度 4 = 8 | $$m$$ 遍 |

Table: DP 通信的元素数、字节数与次数（$$m$$ 是每个 DP 副本每 step 的 micro-batch 数）

**说明**：

- 元素多了一半，字节不一定多：DeepSpeed 一次前反向与 Megatron 一样是 6 字节 / 参数，因为它的梯度也走 bf16；torchtitan 的梯度走 fp32，比前两者多三分之一。
- 真正拉开差距的是次数。Megatron 的前 $$m-1$$ 个 micro-batch 只在本地累加，最后一个才归约，参数也只取回一次。ZeRO-3 每个 micro-batch 的反向都归约梯度、下一次前向又重新取回参数；torchtitan 同样每个累积步都来一遍，设 `fsdp_defer_gradient_reduction=True` 可以把归约推迟到最后一个累积步，参数取回不能省。
- 所以梯度累积步数多、DP 组跨节点时，ZeRO-3 与 FSDP2 的通信代价要按 $$m$$ 倍算。

![DP 通信的两种形状：Megatron 每个 step 两大块，另两个框架每个 micro-batch 每层三小块](/img/in-post/compare-f4-communication.svg){: .clickable alt="三条泳道各分前向、反向两半：Megatron 在反向末尾一次 RS 梯度、下一步前向前一次 AG 参数两大块（每卡约 1.1 GB，2N）；DeepSpeed 和 torchtitan 每个 micro-batch 每层 前向 AG / 反向 AG / 反向 RS 三小块（3N）；每卡每 step DeepSpeed m = 2 约 15.7 GB，torchtitan m = 1 约 3.51 GB。"}

图里的每卡字节数按 train-ledger 的 8 卡配置预测（[第九章](#九train-ledger三框架的常驻显存与通信对账)有完整算式）。三份配置的 $$N_d$$、TP / PP 和每 step 样本数都不同，这三个数不能直接比大小：

- **Megatron**：每 step 发出 RS(fp32 梯度 1.5 GB) + AG(bf16 参数 0.75 GB)，$$N_d = 2$$ 各摊一半约 1.1 GB。
- **DeepSpeed**：一个 micro-batch 三次通信各 3 GB，ring 系数 7/8，约 7.9 GB；`gradient_accumulation_steps` 是 2，每 step 约 15.7 GB。
- **torchtitan**：没有梯度累积，每 step 3.51 GB，算式在[第九章](#九train-ledger三框架的常驻显存与通信对账)逐项展开（其中 tied 的 embedding/norm/lm_head 单元不 reshard，反向不再取回，比纯 $$3N$$ 少一点）。

混精度和 Adam 的字节账（每参数常驻 16 字节，fp32 梯度累加时 18 字节）在[《训练任务的状态解剖》的「混合精度的字节账」](/training-state-anatomy-memory-and-mfu.html#三混合精度的字节账16-与-18)推导过，通信量公式在[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html#二数据并行与-zero切优化器状态梯度参数)。

## 五、分片在内存里长什么样

同一个模型、同一个 $$N_d = 2$$，"切成两半"在四个实现里各是什么形状？labs toy 拿同一个三个参数的小模型（`A[4,3]`、`B[2,3]`、`c[5]`，共 23 个元素）在 2 个 gloo rank 上各切一遍：

```text title="06_compare_toys.py shard 输出（节选）"
[rank0] -- a. Megatron 分布式优化器（一段连续 buffer + pad 到 N_d 倍数）
[rank0] buffer 布局（逆序拍平）：[('c', 0, 5), ('B', 5, 11), ('A', 11, 23)]，pad=1
[rank0] 本 rank 区间 [0,12)：['c[0:5]', 'B[0:6]', 'A[0:1]']
[rank0] -- b. DeepSpeed ZeRO-3（每参数各自 pad + 均分，ds_tensor）
[rank0] A: numel=12 pad=0 段长=6，本 rank 拿 A[0:6]
[rank0] B: numel=6 pad=0 段长=3，本 rank 拿 B[0:3]
[rank0] c: numel=5 pad=1 段长=3，本 rank 拿 c[0:3]
[rank0] -- c. FSDP1（整单元拍平成 FlatParameter + pad + 均分）
[rank0] FlatParameter numel=23 pad=1，本 rank [0,12)：['A[0:12]']
[rank0] -- d. FSDP2（真实 DTensor，distribute_tensor Shard(0)）
[rank0] A(4, 3): 全局形状 (4, 3)，本 rank to_local()=(2, 3)
[rank0] B(2, 3): 全局形状 (2, 3)，本 rank to_local()=(1, 3)
[rank0] c(5,): 全局形状 (5,)，本 rank to_local()=(3,)
```

toy 为了能在 23 个元素上画图，只保留了每家的基本规则。与真实实现相比，差别在 Megatron 的 padding。

**1、Megatron 的 buffer 里参数之间还有空隙，不是上图这样首尾相接。** 布局由分布式优化器算好交给 DDP（`optimizer/param_layout.py`）：每个参数的起始偏移对齐到 64 元素边界（`pad_param_start`），每个 bucket 的末尾补到 `lcm(dp_world_size, 128)` 的倍数，打开 `pad_for_high_nccl_busbw` 时是 `lcm(dp_world_size, 128, 2**16)`（`pad_bucket_end`）。

**2、DeepSpeed 那行画的就是真实规则本身。** "每参数各自 pad 到 $$N_d$$ 的倍数"即 `partition_parameters.py` 按 DP 组大小补齐的做法，没有省略。

四种切法四种边界：

![23 个元素的四种切法](/img/in-post/compare-f5-shard-layouts.svg){: .clickable alt="四行条带，每格一个元素：Megatron 把 c、B、A 逆序拍平进一段 buffer、pad 到 24、两半各 12 均分（rank1 拿到 A[1:12] 加 1 个 pad）；DeepSpeed 每个参数各自 pad 均分（c 切成 3 和 2 加一个 pad）；FSDP1 全部拍平成 FlatParameter 再均分（rank0 正好是完整的 A）；FSDP2 每个参数沿第 0 维 DTensor Shard(0)（A 切成 2 和 2 行、B 各 1 行、c 切成 3 和 2）。边框蓝=r0、橙=r1。"}

四行各对应一个取舍：

- **Megatron** 的一段连续 buffer 让 reduce-scatter 和参数 all-gather 都能整块发，但切分边界落在参数内部——`DistributedOptimizer` 只能按字节区间说话，checkpoint 也要靠 buffer 偏移重建参数（[《Megatron-LM》的「DDP 与 ParamAndGradBuffer」](/megatron-lm-architecture-and-source-guide.html#3-ddp-与-paramandgradbuffer两段连续内存)）。
- **DeepSpeed** 每参数独立 pad 独立切，`ds_tensor` 是最灵活的表示（可 offload、可量化、可 hpZ 二级分片），但它是私有约定，PyTorch 的 DCP、TP、`torch.compile` 都不认识 `ds_*` 属性。
- **FSDP1** 的 `FlatParameter` 通信效率最高、实现最简单，但整个单元拍平后**抹掉了参数身份**——同一 dtype、同时冻结的前提下，checkpoint 只是一维段，是它被 FSDP2 取代的原因。
- **FSDP2** 的 `DTensor` 是四者中唯一"自描述"的：分片知道自己在哪个 mesh 的哪一维、全局形状多大，所以 DCP 能按参数名重分片、TP 能在另一维再切、`clip_grad_norm_` 能算对范数——[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html#5-fsdp1-与-fsdp2flatparameter-与-per-parameter-dtensor)说的"可组合性质变"就在这里。

上面四行说的是形状。同一个"分片"落到三个框架里还是三种不同的容器，创建的时机、住的地方、活的长短、谁看得见都不一样（FSDP1 的 `FlatParameter` 已被 FSDP2 取代，不单列）：

| 分片容器 | 谁创建 | 活在哪一侧 | 活多久 | 哪些 rank 看得见 | 本篇章节 |
|---|---|---|---|---|---|
| Megatron 的 `_ParamAndGradBuffer`（bf16 参数段 + fp32 梯度段） | `DistributedDataParallel.__init__` 按 dtype 分组各建一个（`megatron/core/distributed/distributed_data_parallel.py`） | GPU 显存 | 整个训练；`zero_grad_buffer()` 只把梯度段置零，不释放 | 本进程完整可见<br/>同一 DP 组各 rank 的参数段内容相同<br/>梯度段归约后只有自己那 $$1/N_d$$ 区间是最终值 | 三、五 |
| Megatron 的 fp32 主参数与 Adam 状态分片（`shard_fp32_from_float16_groups`） | `DistributedOptimizer.__init__`（`megatron/core/optimizer/distrib_optimizer.py`） | GPU 显存 | 整个训练 | 只有持有该字节区间的那一个 rank | 三、五 |
| DeepSpeed 的 `ds_tensor` | `zero.Init` 的 `_partition_param`，module 的 `__init__` 一返回就切（`deepspeed/runtime/zero/partition_parameters.py`） | 默认 GPU；`remote_device` 取 cpu / nvme 时在主机内存或 SSD | 整个训练 | 各 rank 只有自己那一段<br/>要读完整参数得进 `GatheredParameters` | 三、五 |
| DeepSpeed 的扁平 fp32 分区（`fp32_partitioned_groups_flat`） | `DeepSpeedZeroOptimizer_Stage3._create_fp32_partitions`（`deepspeed/runtime/zero/stage3.py`） | GPU 显存；`offload_optimizer` 时在 CPU | 整个训练 | 只有本 rank 自己那一段 | 三 |
| DeepSpeed 临时取回的完整参数 | 参数协调器的 `fetch_sub_module` → `all_gather_coalesced`（`deepspeed/runtime/zero/partitioned_param_coordinator.py`） | GPU 显存 | 从预取 / 取回到 `release_sub_module` 释放；近期还要用的参数和 `ds_persist` 的小参数除外 | 同一 DP 组各 rank 同时持有同样的内容 | 三 |
| torchtitan 的 fp32 分片（`FSDPParam._sharded_param_data`，即一个 `DTensor`，多数是 `Shard(0)`） | `fully_shard` 包住每层时建（`torchtitan/distributed/fsdp.py` 调用，实现在 `torch/distributed/fsdp/_fully_shard/_fsdp_param.py`） | GPU 显存 | 整个训练 | `to_local()` 看本 rank 分片<br/>`full_tensor()` 触发一次 all-gather | 三、五 |
| torchtitan unshard 出的完整 bf16 参数（`FSDPParam.all_gather_outputs`） | `FSDPParamGroup.unshard()` → `foreach_all_gather`（`torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py`） | GPU 显存 | 这一层前向 / 反向期间，`reshard()` 释放 | 同一分片组各 rank 同时持有同样的内容 | 三、四 |

Table: 三个框架的分片容器：谁创建、活在哪一侧、活多久、谁看得见

> [!NOTE] Java 经验参照：按偏移寻址的分片 vs 自描述的分片
>
> Megatron 的 buffer 像一块按偏移寻址的 `ByteBuffer`：整块读写最快，但"第 12 到 24 字节属于哪个参数的哪一行"只存在于另一份布局表里，换并行度就得重算偏移。`DTensor` 更像一条带 schema 的记录（Avro、Protobuf 那类）：分片自己带着全局形状和 placement，所以换并行度可以按名字重新分配。不一样的地方：`DTensor` 的 schema 是运行时元数据而不是磁盘格式，落盘时仍要经 DCP 转成文件；Java 里带 schema 的记录通常 schema 本身就是序列化格式。

<details markdown="1"><summary>前向前 all-gather 分片参数：Stage 3 vs FSDP1 vs FSDP2（12 行明细表）</summary>

|   | DeepSpeed Stage 3 | FSDP1（FlatParameter） | FSDP2（fully_shard） |
|---|---|---|---|
| 分片单位 | 每个参数各自切成 1/N_d（ds_tensor） | 一个 wrap 单元的所有参数拍平成一个 FlatParameter 再切 | 每个参数各自沿一维切（FSDPParam，默认第 0 维），组成 FSDPParamGroup |
| 触发点 | 每个子 module 的 forward pre-hook<br/>parameter_offload.py _pre_forward_module_hook | wrap 单元的 forward pre-hook<br/>_runtime_utils.py _pre_forward → _pre_forward_unshard | fully_shard 单元的 forward pre-hook<br/>_fsdp_state.py _pre_forward → FSDPParamGroup.pre_forward |
| all-gather 调用 | fetch_sub_module → all_gather_coalesced<br/>一个 module 的多个参数拼成一次通信 | _unshard → FlatParamHandle.unshard → _all_gather_flat_param<br/>一次通信（本来就是一个张量） | unshard → foreach_all_gather（拷进连续 buffer、一次 all_gather_into_tensor）<br/>一次通信 |
| 完整参数如何出现 | param.data 指向拼好的张量 | _use_unsharded_flat_param → _use_unsharded_views：原参数变成 FlatParameter 的视图 | foreach_all_gather_copy_out → FSDPParam.to_unsharded：各参数恢复原形状 |
| dtype 转换 | all-gather 前 get_allgather_dtype | MixedPrecision：拷进低精度 FlatParameter 再 gather | all_gather_inputs 按 mp_policy.param_dtype 转 |
| 预取 | trace 驱动（stage3_prefetch_bucket_size） | forward_prefetch / backward_prefetch（_prefetch_handle） | set_modules_to_forward_prefetch / _backward_prefetch（默认按前向逆序） |
| 前向后释放 | release_sub_module → partition<br/>除 ds_persist | _post_forward_reshard → FlatParamHandle.reshard<br/>除 reshard_after_forward=False | post_forward → reshard → to_sharded<br/>除 reshard_after_forward=False；可重分片到更小组（SHARDED_POST_FORWARD） |
| 分片的类型 | 普通 Tensor + ds_* 属性 | FlatParameter（nn.Parameter 子类）+ 元数据 | DTensor，默认 Shard(0) |
| 参数身份 | 保留（每参数一个 ds_tensor） | 抹掉（同一 dtype、同时冻结、checkpoint 是一维段） | 保留（每参数一个 DTensor） |
| 与 TP 组合 | 自带的 AutoTP，或外部框架 | 需专门适配 | 天然（二维 DTensor） |

Table: 前向前 all-gather 分片参数：Stage 3 vs FSDP1 vs FSDP2

"分片单位"和"参数身份"两行用[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html#5-fsdp1-与-fsdp2flatparameter-与-per-parameter-dtensor)的例子最好理解：一个 wrap 单元里有 W [4, 4] 和 b [4]，切到 2 张卡上。FSDP1 把两者拍平成 20 个元素再对半切，W 被切在第 2 行中间；FSDP2 每个参数各自沿第 0 维切，每段都还是"某个参数的第几行"。DeepSpeed Stage 3 的 `ds_tensor` 也是按参数各自切，但切的是拍平后的一维碎片，不保留行的结构。

![FSDP1 与 FSDP2 的切法](/img/in-post/parallelism-fsdp1-vs-fsdp2.svg)

三者的通信量相同（都是每单元一次 all-gather），差别在**分片的表示**决定了什么能做、什么不能做。Stage 3 的 `ds_tensor` 是最灵活的（每参数独立，可以 offload、可以量化、可以 hpZ 二级分片），但它是 DeepSpeed 私有的约定，PyTorch 的其他组件（DCP、TP、`torch.compile`）都不认识 `ds_*` 属性。FSDP1 的 `FlatParameter` 通信效率最高、实现最简单，但抹掉了参数身份，是它被 FSDP2 取代的原因。FSDP2 的 `DTensor` 是三者中唯一"自描述"的：分片知道自己在哪个 mesh 的哪一维、全局形状多大，所以 DCP 能按参数名重分片（[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html#五重分片加载)）、TP 能在另一维再切、`clip_grad_norm_` 能正确算范数——《并行策略全景》说的"可组合性质变"就在这里。

</details>

三者的通信量相同（都是每单元一次 all-gather），差别在**分片的表示**决定了什么能做、什么不能做。Stage 3 的 `ds_tensor` 最灵活但是私有约定；`FlatParameter` 最省但抹掉身份；`DTensor` 自描述所以最可组合。

## 六、进程组：同样 8 张卡，三种分组

并行策略落到代码里的第一件事是进程组：每张卡属于哪一个 TP 组、哪一个 DP 组、哪一个 PP 组。三个框架用三种方式回答这个问题（三个实现分别在[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html#五进程组)、[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html#五进程组groupspy-的委托与自建)、[《torchtitan》](/torchtitan-architecture-and-source-guide.html#五进程组parallelismcontext-与-devicemesh)的「进程组」一章）：

- **Megatron**：`RankGenerator` 按 `order="tp-cp-ep-dp-pp"` 枚举 rank 建组。`initialize_model_parallel()` 把建好的组装进一个 `ProcessGroupCollection` 返回，由调用方显式往下传；同时也填进 `parallel_state` 的模块级全局变量，那批 `get_*_group()` 读取函数已标为弃用。
- **DeepSpeed**：`groups.py` 是委托优先，`mpu` 在就转发给外部，不在就克隆整个世界。
- **torchtitan**：`ParallelismContext` 持有几张 `DeviceMesh` 视图，`build_mesh()` 把一维 world mesh `_unflatten` 成按名索引的多维网格。

![8 张卡的三种分组](/img/in-post/compare-f6-process-groups.svg){: .clickable alt="三行各 8 个 rank 小卡片，卡内色条含义标在每行右侧：Megatron TP2×PP2×DP2 色条＝TP 组（TP [0,1][2,3][4,5][6,7]、DP [0,2][1,3][4,6][5,7]、PP [0,4][1,5][2,6][3,7]）；DeepSpeed ZeRO-3 色条＝同一 DP 组（DP [0..7]）；torchtitan dp_shard4×TP2 色条＝dp_shard 组（TP [0,1][2,3][4,5][6,7]、dp_shard [0,2,4,6][1,3,5,7]）。"}

第一行与第三行画的是《Megatron-LM》《torchtitan》两篇里 toy 的真实输出：

- **Megatron**：rank 编码是 `rank = tp + 2·dp + 4·pp`，TP 在最内。
- **DeepSpeed**：ZeRO-3 只有一个 DP 组，所以八张卡一个颜色。
- **torchtitan**：mesh 是 `rank = tp + 2·dp_shard`，TP 同样在最内维。

<details markdown="1"><summary>三框架进程组管理的完整对照表</summary>

|   | Megatron Core 0.21.0 | DeepSpeed 0.20.4 | torchtitan v0.5.0 |
|---|---|---|---|
| 数据结构 | ProcessGroupCollection<br/>模块级全局变量 + get_*_group()（弃用中） | 模块级 mpu 委托 + 字典 | ParallelismContext 持有的 DeviceMesh 视图 |
| rank 排布 | RankGenerator(order="tp-cp-ep-dp-pp") | 外部 mpu 决定；pipe 用 ProcessTopology | _unflatten 的维度顺序 (pp, dp_replicate, dp_shard, cp, tp) |
| DP 组 | dp / dp-cp / expt-dp / intra-inter 两层 | world 克隆 或 mpu.get_data_parallel_group() | dp_shard / dp_replicate / loss（dp×cp） |
| TP 组 | tp；expert-tp 可与 dense-tp 不同 | mpu 或 AutoTP 的 mesh | tp |
| PP 组 | pp + embedding / position-embedding 组 | PipelineParallelGrid | pp（stage 之间由 PipelineStage 自己 send/recv） |
| CP 组 | cp；梯度在 dp-cp 上归约 | sequence-parallel 组（Ulysses） | cp；fully_shard 把 dp_shard×cp 合成 shard 维 |
| EP 组 | ep / tp-ep / tp-ep-pp / expt-dp | ep 与 expt-dp，按 ep_size 命名 | ep / edp_shard |
| ZeRO/FSDP 分片组 | intra_distributed_optimizer_instance | dp（Stage 3 另有 hpZ 二级组） | dp_shard（+cp） |
| gloo 孪生 | 每组一个 | — | — |
| 显式传递 | pg_collection，新代码的要求 | mpu 参数 | parallelism_context 到处传 |

Table: 三框架进程组管理的对照表

</details>

三者都把 TP 放在最内、PP 放在最外，都把 CP 视为"切数据、复制参数"的维度并入梯度归约组。差别是历史层次：Megatron 是全局单例正在向对象化过渡，DeepSpeed 把模型并行的进程组交给外部，torchtitan 从一开始就是 mesh。

## 七、1F1B：调度写死在哪一层

同一个 1F1B 调度（[《并行策略全景》的「流水线并行」](/parallelism-strategies-which-state-to-shard.html#五流水线并行)），三个框架各写了一遍，"调度在哪一层被写死"分别是什么？labs toy 拿 PP=2、每 stage m=4 个 micro-batch，三种表示各打一遍（DeepSpeed 那段直接取 v0.20.4 `TrainSchedule.steps()` 的输出）：

```text title="PP = 2、m = 4 的三种调度表示"
-- Megatron：过程式三段循环产生的序列
  stage0: warmup ['F1'] | steady ['F2', 'B1', 'F3', 'B2', 'F4', 'B3'] | cooldown ['B4']
          序列: F1 F2 B1 F3 B2 F4 B3 B4
  stage1: warmup [] | steady ['F1', 'B1', 'F2', 'B2', 'F3', 'B3', 'F4', 'B4'] | cooldown []
          序列: F1 B1 F2 B2 F3 B3 F4 B4
-- DeepSpeed：TrainSchedule(micro_batches=4, stages=2, stage_id=0).steps()，每个 step 一组指令
   step 0: LoadMicroBatch(buffer_id=0) ForwardPass(buffer_id=0)
   step 1: SendActivation(buffer_id=0)
   step 2: LoadMicroBatch(buffer_id=1) ForwardPass(buffer_id=1)
   step 3: RecvGrad(buffer_id=0) SendActivation(buffer_id=1) BackwardPass(buffer_id=0)
   step 4: LoadMicroBatch(buffer_id=0) ForwardPass(buffer_id=0)
   step 5: RecvGrad(buffer_id=1) SendActivation(buffer_id=0) BackwardPass(buffer_id=1)
   step 6: LoadMicroBatch(buffer_id=1) ForwardPass(buffer_id=1)
   step 7: RecvGrad(buffer_id=0) SendActivation(buffer_id=1) BackwardPass(buffer_id=0)
   step 8:
   step 9: RecvGrad(buffer_id=1) BackwardPass(buffer_id=1)
           ReduceTiedGrads() ReduceGrads() OptimizerStep()
-- PyTorch：真实 Schedule1F1B._get_pipeline_order + _format_pipeline_order（CPU 可生成）
        Rank 0            Rank 1
Step 0: 0F0               1F1
Step 1: 0F1               1B0
Step 2: 0B0               1F2
Step 3: 0F2               1B1
Step 4: 0B1               1F3
Step 5: 0F3               1B2
Step 6: 0B2               1F4
Step 7: 0B3               1B3
Step 8: 0REDUCE_GRAD      1REDUCE_GRAD
Step 9: 0WAIT_REDUCE_GRAD 1WAIT_REDUCE_GRAD
```

三份输出是同一个调度的三种写法：

- **Megatron**：`forward_backward_pipelining_without_interleaving()` 是过程式三段循环，收发由 `P2PCommunicator` 合成一次 `batch_isend_irecv`。
- **DeepSpeed**：`TrainSchedule.steps()` 是生成器，每步 yield 一组 `PipeInstruction`，由 `PipelineEngine._exec_schedule` 查表执行。指令的参数是 `buffer_id`，不是 micro-batch 编号：stage 0 的 `num_pipe_buffers()` 是 2，micro-batch 0–3 按 `micro_batch_id % 2` 轮流用缓冲 0、1；stage 0 没有上游，所以没有 `RecvActivation` 和 `SendGrad`；step 8 是空的，stage 0 在等最后一个 micro-batch 的梯度。
- **PyTorch**：`Schedule1F1B` 的过程结构与 Megatron 几乎逐行对应，但调度可以翻译成一张 `_Action` 动作表、由 `_PipelineScheduleRuntime` 解释执行——上面那段是 2.16.0 的 `Schedule1F1B._get_pipeline_order()` 在 CPU 上生成的表，末两行由 `_add_reduce_grad` 自动附加：`REDUCE_GRAD` 发起梯度归约，`WAIT_REDUCE_GRAD` 等它完成。`_add_reduce_grad` 同时丢掉了表示空等的 `None`，所以 Step 是每个 rank 自己的动作序号，不是两个 rank 对齐的时隙。rank 1 的前向编号 `1F1`…`1F4` 错了一位：最后一个 rank 没有 warmup 前向，稳态循环先 `forward_mb += 1` 再写入，而 m = 4 时并没有 micro-batch 4。这只是这张表的编号，`Schedule1F1B` 真正执行走 `_step_microbatches()`，用自己的 `fwd_mb_index` 从 0 数起，不受影响。

两处代码展开分别在[《Megatron-LM》的「1F1B：Megatron 的过程式写法」](/megatron-lm-architecture-and-source-guide.html#七1f1bmegatron-的过程式写法)和[《torchtitan》的「1F1B：PyTorch 的动作表写法」](/torchtitan-architecture-and-source-guide.html#七1f1bpytorch-的动作表写法)。

| | Megatron：过程式 | DeepSpeed：指令流 | PyTorch：动作表 |
|---|---|---|---|
| 调度长什么样 | `forward_backward_pipelining_without_interleaving()` 的 warmup / steady / cooldown 三段循环 | `TrainSchedule.steps()` 生成器，每步 yield 一组 `PipeInstruction` | `_Action` 表（或由 `_load_csv` 载入手写表） |
| 谁执行它 | 函数本身 | `PipelineEngine._exec_schedule` 按 `_INSTRUCTION_MAP` 查表调 `_exec_*` | `_PipelineScheduleRuntime` 逐 `_Action` 解释执行 |
| 通信在哪发出 | `P2PCommunicator._communicate()`，四类收发打包成一次 `batch_isend_irecv` | `_exec_send_activations` 等，走 `pipe/p2p.py` | `PipelineStage.get_fwd_recv_ops()` 等生成 `P2POp`，`_batch_p2p` 合并 |
| 改调度要动什么 | 改代码（interleaved 版本另写了一千行） | 另写一个生成器：`DualPipeVSchedule` 就是新增的一个类，还多加了一条 `CommitP2P` 指令 | 换一张表；PP × FSDP、zero-bubble 都是表变换（`_add_send_recv` / `_add_unshard_reshard` / `_merge_bw`） |

Table: 1F1B 在三个框架里的写法

三种写法各有取舍：

- **Megatron 的过程式快**。每一步做什么在代码里写死，没有解释开销，与自己的 DDP、分布式优化器、interleaved 调度的 `overlap_p2p_comm` 深度耦合（`forward_backward_pipelining_with_interleaving()` 有一千行）。
- **PyTorch 的动作表通用**。新调度只是一张新表，PP 与 FSDP、与 zero-bubble 的组合是表变换，代价是每步的解释与 `_batch_p2p` 的开销。
- **DeepSpeed 的 `TrainSchedule` 在两者之间**。指令序列是声明的，执行器不用重写；但每种调度要各写一个生成器，自带的训练调度只有两种：1F1B 的 `TrainSchedule` 和 DeepSeek-V3 那种双向流水的 `DualPipeVSchedule`（每张卡放首尾对称的两个 stage，用一个方向的计算填另一个方向的气泡）。

> [!NOTE] Java 经验参照：三种调度写法
>
> 这三种写法在 Java 后端里都见过：过程式循环是把流程写死在方法体里；`TrainSchedule.steps()` 是 `Iterator`，把"下一步做什么"交给调用方逐个取；`_Action` 表加 `_PipelineScheduleRuntime` 是解释器那一套——流程变成数据，执行器查表派发，于是改流程只用改数据。不一样的地方：这里的表是启动时一次生成的静态表，不像 JVM 那样有热点编译把解释开销抹掉，所以每步的派发开销是实打实付出的，这正是 Megatron 坚持过程式的理由。

## 八、怎么选

选型不是排行榜，先回答两个问题：

1. 模型能不能改写成框架自己的层？
2. 能改写的话，更看重极限 MFU 还是并行策略的可组合性？

![选型决策图](/img/in-post/compare-f7-decision.svg){: .clickable alt="决策树：问题一「模型能否改写成框架自己的层？」——不能→DeepSpeed（包裹任意 nn.Module；ZeRO-3 / offload 省显存）；能→问题二「更看重什么？」——千卡级极限 MFU→Megatron（手写通信重叠、TP/PP 最成熟），并行策略常改、PyTorch 原生可组合→torchtitan（DTensor + FSDP2，策略写成声明）。"}

三个框架各自适合的场景，只从上面讲过的机制推：

- **追求极限 MFU 的千卡级 dense / MoE 预训练 → Megatron**。它的 bf16 参数全程常驻、通信两大块与计算重叠，手写重叠和 TE / FP8、MoE 全套是三个框架里最深的；代价是模型必须用它的层写，外部模型要转换。
- **已有训练脚本要放大、显存不够、小集群 → DeepSpeed**。它包裹任意 `nn.Module`，零侵入就能把 ZeRO-3 + offload 打开；代价是参数经常"不在"（`GatheredParameters`、Stage 3 的六个阈值靠经验调），Stage 2/3 不能与流水线并行组合。
- **新项目、研究、需要改并行策略 → torchtitan**。代码量最小，并行度是配置里的几个数，参数布局是 `ShardingConfig` 里的声明，通信就写在模块的 `forward` 里、读得到也改得动；DTensor 让它与 DCP、TP、`torch.compile` 天然组合。代价是依赖 PyTorch 侧的实现是否到位，ZeRO-1/2 这类"省事"档没有。

<details markdown="1"><summary>三框架取舍的完整对照表（10 行）</summary>

|   | Megatron Core 0.21.0 | DeepSpeed 0.20.4 | torchtitan v0.5.0 |
|---|---|---|---|
| 强项 | 极致性能：TE / FP8、手写重叠、MoE 全套 | 对模型零侵入；ZeRO-3 + offload 让小集群训大模型 | 可读、可组合；PyTorch 原生功能的参考实现 |
| 模型代码约束 | 必须用 megatron/core/transformer 的层写<br/>外部模型需转换 | 任意 nn.Module<br/>PP 要改写成 LayerSpec 列表 | 用它的 Module 协议 + ShardingConfig<br/>TP 层是显式发通信的 PyTorch 模块 |
| DP 系覆盖 | ZeRO-1（分布式优化器）<br/>Megatron-FSDP（ZeRO-1/2/3）：v2 为主线，v1 与 Torch FSDP 计划弃用 | ZeRO-1/2/3、offload、hpZ | FSDP2（ZeRO-3）、HSDP；无 ZeRO-1/2 |
| 模型并行覆盖 | TP+SP、PP（1F1B / interleaved）、CP、EP 全套 | TP 用 AutoTP 或外部 mpu<br/>自带 PP（1F1B / DualPipeV）<br/>Ulysses CP<br/>EP | TP+SP、PP（pipelining 全部调度）、CP（all-gather K/V 或 Ulysses）、EP |
| 配置 | 几百个 argparse flag，validate_args 做约束检查 | JSON，约束隐式 | Python 函数返回 Trainer.Config，类型检查 |
| 调试 | param.data 随时可读<br/>buffer 布局要懂 | 参数常为空张量<br/>GatheredParameters<br/>日志靠 see_memory_usage | DTensor 自描述<br/>TP 通信在模块代码里能看到<br/>FSDP 通信藏在 hook 里 |
| checkpoint | dist_checkpointing（ShardedTensor）+ torch_dist / fsdp_dtensor 格式 | ZeRO checkpoint 按 rank；universal checkpoint 转换 | DCP（DTensor 原生重分片） |
| 可观测 | timers、log_memory_to_tensorboard、straggler 检测 | wall_clock_breakdown、flops_profiler | MetricsProcessor、DeviceMemoryMonitor、Profiler、Flight Recorder 配置 |
| 代码量与耦合 | 大；DDP ↔ 优化器 ↔ 调度通过回调耦合 | 大；engine ↔ ZeRO 优化器强耦合 | 小；耦合在 PyTorch 侧 |
| 适合 | 千卡 dense / MoE 预训练，追求 MFU | 已有训练脚本要放大<br/>显存不够<br/>小集群 | 新项目、研究、需要改并行策略的场景 |

Table: 三框架取舍表

</details>

三者对同一格子的选择差异，多数可以从"从哪种状态出发"解释：

- **Megatron 从模型结构出发**，所以要求模型用它的层写、并行的每一步都手写，能做到最紧的重叠。
- **DeepSpeed 从优化器状态出发**，所以只需要接管优化器和 hook、对模型零侵入，但"参数不在"成为常态。
- **torchtitan 从参数的表示出发**，所以每种并行都落成参数的一个 placement、代码最少，但依赖 PyTorch 侧的实现是否到位。

三者都在往同一个方向走：分片正在成为数据的属性，而不是框架的秘密。

## 九、train-ledger：三框架的常驻显存与通信对账

这一章用账本预测同一个 Llama 风格的小模型在三个框架里的常驻显存与通信量（取 Llama 3.2 1B 的形状：16 层、$$h = 2048$$、32 头 / 8 个 K/V 头、FFN 8192、词表 128256、$$s = 8192$$），每个框架用它最自然的 8 卡配置，再给出核对的方法：用 `probe_memory.py` 读每卡的 `torch.cuda.memory_stats()`、用 `torch.profiler` 数每 step 各类集合通信的次数与时间，和[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)的 `ledger.parallel.place()` 的预测对照。本章的数字都是预测值，没有在 8 卡上实测。

三份配置的并行度（$$N_d$$ 分别是 2、8、4）、每 step 样本数（16、16、8）和词表绑定都不同，所以下表的合计不能用来比较哪个框架更省，同口径的比较见[第一章](#一总览同一个-w_k三种住法)。词表绑定的差别是：Megatron、DeepSpeed 两份配置不绑定 embedding 与输出层（$$N = 1{,}498{,}482{,}688$$），torchtitan 沿用 v0.5.0 `_1b()` 的默认 `enable_weight_tying=True`（$$N = 1{,}235{,}814{,}400$$，见[《torchtitan》](/torchtitan-architecture-and-source-guide.html#6-一个-bf16-参数的一生torchtitan)）。

### 1. 用到的文件

| `train-ledger/` 下的文件 | 内容 |
|---|---|
| `runs/megatron/run.sh` | TP 2 × PP 2 × DP 2，分布式优化器（ZeRO-1），SP |
| `runs/deepspeed/ds_config.json` | ZeRO-3，DP 8 |
| `runs/deepspeed/train_ds.py` | 约 40 行的循环：zero.Init → deepspeed.initialize → engine(batch) / backward / step |
| `runs/titan/ledger_llama3_1b.py` | FSDP 4 × TP 2，一个返回 `Trainer.Config` 的函数 |
| `probe_memory.py` | 读 memory_stats 与 profiler，写 JSON，与 ledger 对账 |

Table: train-ledger 三框架对账用到的文件

### 2. 预期：先算再跑

用 `ledger.parallel.report()` 对三个配置各算一遍，常驻状态（不含激活与临时 all-gather）大致是：

| 配置 | N_local | 参数（常驻） | 梯度（常驻） | 优化器状态 | 常驻合计 | 每 step DP 系通信（每卡发出） | 其余 |
|---|---|---|---|---|---|---|---|
| Megatron TP2 PP2 DP2 ZeRO-1 | 375M | bf16 0.75 GB | fp32 1.5 GB | 12 × 375M / 2 = 2.25 GB | ≈ 4.5 GB | RS(fp32 梯度 1.5 GB) + AG(bf16 参数 0.75 GB)，N_d = 2 各发一半 → ≈ 1.1 GB | TP ≈ 10.7 GB NVLink<br/>PP ≈ 0.13 GB |
| DeepSpeed ZeRO-3 DP8 | 1.5B | bf16 0.38 GB | bf16 0.38 GB | 12 × 1.5B / 8 = 2.25 GB | ≈ 3.0 GB | 每个 micro-batch：AG(3 GB) + AG(3 GB) + RS(3 GB)，7/8 → ≈ 7.9 GB<br/>m = 2 → ≈ 15.7 GB | — |
| torchtitan FSDP4 TP2（tied） | 618M | fp32 0.618 GB | fp32 0.618 GB | 8 × 618M / 4 = 1.236 GB | ≈ 2.47 GB<br/>（不绑定 3.0 GB） | AG(bf16 TP 半参数) + AG + RS(fp32 梯度)，3/4 → ≈ 3.51 GB | TP ≈ 4.3 GB NVLink |

Table: 三个配置的常驻状态预期（torchtitan 行按 tied N = 1,235,814,400）

torchtitan 行的常驻拆开是：fp32 参数分片 4N/8 = 0.618 GB（它本身就是主参数）、fp32 梯度 4N/8 = 0.618 GB、Adam m+v 8N/8 = 1.236 GB，合计 16N/8 ≈ 2.47 GB；若关闭绑定取 N = 1,498,482,688 则是 3.0 GB。它每 step 的 DP 通信可以逐项算出来（没有梯度累积，$$m = 1$$；$$N = 1{,}235{,}814{,}400$$，TP 2 所以每卡只摊一半参数，dp_shard 4 所以 ring 系数 3/4）：

| 这一项 | 算式 | 每卡字节 |
|---|---|---:|
| 前向 all-gather 本 TP 半片的 bf16 参数 | $$2N/2$$ | 1.236 GB |
| 反向 all-gather 同样一份，减去不 reshard 的 tied 单元 | $$2N/2$$ − 128256 × 2048 B | 0.973 GB |
| reduce-scatter fp32 梯度 | $$4N/2$$ | 2.472 GB |
| 三项小计 | 1.236 + 0.973 + 2.472 | 4.681 GB |
| 乘 ring 系数 3/4 后真正发出的量 | 4.681 × 3/4 | ≈ 3.51 GB |

Table: torchtitan FSDP4×TP2 每 step 的 DP 通信逐项

第二行减掉的 0.263 GB 是 tied 的 tok_embeddings + norm + lm_head 这个单元：它的 `reshard_after_forward=False`（`torchtitan/distributed/fsdp.py` 的 `enable_weight_tying` 分支；policy 为 `"default"` 且无 PP 时 Transformer 层仍然 reshard），前向后不释放，反向就不必再取回，省下 128256 × 2048 × 2 B 的一半。第三行用 fp32，是因为 `PrecisionConfig.reduce_dtype` 默认 `"float32"`（`torchtitan/config/configs.py`）；它也接受 `"bfloat16"`，那样这一行减半，梯度分片也要另算精度。

DeepSpeed 的 15.7 GB 按每个参数都取回两次记。默认的 `stage3_max_reuse_distance` 会让前向末尾的一部分参数留到反向，不再取回，实际发出的字节会比它少（见[《DeepSpeed》的「一个 bf16 参数的一生」](/deepspeed-architecture-and-source-guide.html#5-一个-bf16-参数的一生deepspeed-stage-3)）。

最后一列的 TP、PP 通信这样算：

- **Megatron 的 TP**：SP 下每层 10 次集合通信。前向 4 次：attention 与 FFN 各一次 all-gather、一次 reduce-scatter。反向 6 次：这 4 次各自的反向，加上两个列切层为了算权重梯度，把输入再 all-gather 一遍。每次每卡发出 $$8192 \times 2048 \times 2 \times 1/2 \approx 16.8$$ MB，乘以每 stage 8 层、$$m = 8$$，约 10.7 GB。
- **Megatron 的 PP**：每个 micro-batch，stage 0 的卡发出一份激活，stage 1 的卡发出一份激活梯度，各 16.8 MB（SP 下只有半条序列）。每张卡只往一个方向发，乘以 $$m = 8$$ 约 0.13 GB。
- **torchtitan 的 TP**：没有 PP，每个 DP rank 一次前向就是 2 条序列、16384 个 token 的整批，每次发出 33.6 MB。列切层 all-gather 后的完整输入留到反向，不再取一次，所以每层 8 次，16 层约 4.3 GB。

`allocated_bytes.all.peak` 会比常驻合计大很多——差额是激活、临时 all-gather 的完整层、NCCL buffer 与 allocator 碎片，核对时只要求**常驻部分对得上**（用 step 之间的 `allocated_bytes.all.current` 读，此时激活已释放），激活与峰值的对账留给[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)。

### 3. 三个 run 的配置

**Megatron 配置**（`runs/megatron/run.sh`，参数名以 0.21.0 `arguments.py` 与 `training/config/` 为准）：

```bash title="runs/megatron/run.sh"
#!/bin/bash
# train-ledger / runs/megatron/run.sh -- Llama-3.2-1B shape, 8 GPUs: TP2 x PP2 x DP2, ZeRO-1 (distributed optimizer)
torchrun --nproc_per_node 8 pretrain_gpt.py \
  --use-mcore-models --transformer-impl transformer_engine \
  --num-layers 16 --hidden-size 2048 --ffn-hidden-size 8192 \
  --num-attention-heads 32 --group-query-attention --num-query-groups 8 \
  --seq-length 8192 --max-position-embeddings 8192 --position-embedding-type rope --rotary-base 500000 \
  --swiglu --normalization RMSNorm --disable-bias-linear --untie-embeddings-and-output-weights \
  --attention-dropout 0.0 --hidden-dropout 0.0 \
  --tensor-model-parallel-size 2 --pipeline-model-parallel-size 2 --sequence-parallel \
  --use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather \
  --micro-batch-size 1 --global-batch-size 16 \
  --bf16 --lr 3e-4 --min-lr 3e-5 --lr-decay-style cosine --lr-warmup-iters 10 --train-iters 50 \
  --clip-grad 1.0 --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95 \
  --mock-data --tokenizer-type NullTokenizer --vocab-size 128256 --split 99,1,0 \
  --log-interval 1 --log-memory-to-tensorboard --tensorboard-dir "$PWD/tb/megatron" \
  --use-pytorch-profiler --profile-step-start 20 --profile-step-end 22 --profile-ranks 0 1 2 3 4 5 6 7 \
  --eval-iters 0 --save-interval 1000000 \
  --distributed-timeout-minutes 30
```

`--global-batch-size 16` 与 `--micro-batch-size 1`、DP 2 意味着每个 DP 副本每 step 8 个 micro-batch（$$m = 8$$，PP 2 的气泡 $$1/(8+1) = 11\%$$）。`--log-memory-to-tensorboard` 让 `training_log()` 每步写 `mem-reserved-bytes`、`mem-allocated-bytes`、`mem-max-allocated-bytes`；`--use-pytorch-profiler` 让 `train()` 在第 20–22 步用 `torch.profiler.profile` 记录，trace 写到 tensorboard 目录。要用 `--use-megatron-fsdp --data-parallel-sharding-strategy optim_grads_params` 换成 ZeRO-3 对比，只需去掉 PP 并改 `--ckpt-format fsdp_dtensor`；这样跑的是 v1。再加 `--megatron-fsdp-version 2` 换到 v2 时，还要把 TP 降为 1，并去掉 `--use-distributed-optimizer`。

**DeepSpeed 配置**（`runs/deepspeed/ds_config.json`，键名以 0.20.4 `runtime/constants.py` 与 `zero/config.py` 为准）：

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

`train_batch_size` 省略，由 `1 × 2 × 8 = 16` 推出。`train_ds.py` 的骨架：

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

**torchtitan 配置**（`runs/titan/ledger_llama3_1b.py`，一次运行由一个返回 `Trainer.Config` 的 Python 函数描述）：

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

`MetricsProcessor.log_async()` 每次都调用 `DeviceMemoryMonitor.get_peak_stats()`，下一步 `flush()` 时才输出（日志因此晚一步） `max_active_gib`、`max_reserved_gib` 与 `num_alloc_retries`；`Profiler` 在第 20 步附近写 chrome trace。要对比 HSDP，加 `data_parallel_replicate_degree=2, data_parallel_shard_degree=2`。

### 4. 探针：`probe_memory.py`

`probe_memory.py` 是三个框架都能挂的探针。Megatron 与 torchtitan 自带内存日志与 profiler，探针在那里只作为独立的对照；DeepSpeed 的脚本里它是主要的观测手段。

```python title="probe_memory.py：内存与集合通信探针"
"""train-ledger / probe_memory.py -- per-rank memory + collective-communication probe.

Reads torch.cuda.memory_stats() at step boundaries and, for a few steps, runs
torch.profiler to count NCCL kernels by collective type, so the numbers can be
compared with ledger.parallel.place() from article 2.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

# NCCL device kernels are named like ncclDevKernel_AllGather_RING_LL, ncclDevKernel_ReduceScatter_...,
# ncclDevKernel_AllReduce_..., ncclDevKernel_SendRecv, ncclDevKernel_Broadcast_...
_COLL_RE = re.compile(r"nccl(?:Dev)?Kernel_(AllGather|ReduceScatter|AllReduce|SendRecv|Broadcast|AllToAll)", re.I)
_KEYS = ("allocated_bytes.all.current", "allocated_bytes.all.peak",
         "reserved_bytes.all.current", "reserved_bytes.all.peak",
         "active_bytes.all.peak", "num_alloc_retries", "num_ooms")


class MemoryProbe:
    def __init__(self, tag: str, profile_steps=range(0)):
        self.tag = tag
        self.rank = int(os.environ.get("RANK", "0"))
        self.profile_steps = set(profile_steps)
        self.records: list[dict] = []
        self.comm: dict[int, dict[str, dict]] = {}

    @contextlib.contextmanager
    def step(self, step: int):
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()
        torch.cuda.reset_peak_memory_stats()
        if step in self.profile_steps:
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                yield
            torch.cuda.synchronize()
            self.comm[step] = self._summarise(prof)
        else:
            yield
            torch.cuda.synchronize()
        after = torch.cuda.memory_stats()
        rec = {"step": step, "rank": self.rank}
        for k in _KEYS:
            rec[k] = after.get(k, -1)
        # "resident" = allocated at the step boundary, when activations are gone but
        # params / grads / optimizer states are still there
        rec["resident_before"] = before.get("allocated_bytes.all.current", -1)
        self.records.append(rec)

    @staticmethod
    def _summarise(prof) -> dict[str, dict]:
        out: dict[str, dict] = defaultdict(lambda: {"count": 0, "cuda_us": 0.0})
        for evt in prof.key_averages():
            m = _COLL_RE.search(evt.key)
            if m and evt.device_time_total > 0:
                kind = m.group(1).lower()
                out[kind]["count"] += evt.count
                out[kind]["cuda_us"] += float(evt.device_time_total)
        return dict(out)

    def dump(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path.replace(".json", f".rank{self.rank}.json"), "w") as f:
            json.dump({"tag": self.tag, "records": self.records, "comm": self.comm}, f, indent=1)


def compare_with_ledger(probe_json: str, model, cfg, precision="bf16", optimizer="adam") -> None:
    """Print ledger prediction next to measured resident bytes and collective counts."""
    from ledger.memory import state_bytes
    from ledger.parallel import fmt, place

    data = json.load(open(probe_json))
    st = state_bytes(model, precision, optimizer)
    pl = place(model, st, cfg)
    g = pl.per_gpu
    predicted = g.params_bytes + g.grads_bytes + g.optim_bytes
    steady = [r for r in data["records"] if r["step"] >= 5]
    measured = min(r["resident_before"] for r in steady) if steady else -1
    print(f"[{data['tag']}] resident: ledger {fmt(predicted)}   measured {fmt(measured)}   "
          f"peak allocated {fmt(max(r['allocated_bytes.all.peak'] for r in steady))}")
    for step, comm in data["comm"].items():
        print(f"  step {step} collectives:", {k: v["count"] for k, v in comm.items()})
    print("  ledger per-step comm by kind:", {k: fmt(v) for k, v in pl.by_kind().items()})
```

### 5. 对账的三项

**1、常驻。** 取稳态各步 `resident_before` 的最小值（step 边界、激活已释放）与 ledger 的 `per_gpu` 三项之和比较。Megatron 应当接近 4.5 GB，其中已经包含 1.5 GB 的 fp32 梯度 buffer（`zero_grad_buffer()` 只置零不释放，所以它一直在）；DeepSpeed 应当接近 3.0 GB，torchtitan 应当接近 2.47 GB。若 DeepSpeed 明显更高，看 `stage3_param_persistence_threshold` 下有多少参数被标成 `ds_persist`。

**2、通信次数。** ledger 不给次数只给字节，但次数能验证结构：

- **Megatron**：一个 step 应看到 AllGather 与 ReduceScatter 各约等于 bucket group 数（$$N_{\text{local}}$$ 除以 bucket 大小），加上 TP 的每层 6 次 AllGather、4 次 ReduceScatter（SP 下，前向与反向合计）乘以 $$L_s \cdot m$$（$$L_s$$ 是每个 stage 的层数），加上 PP 的 SendRecv。
- **DeepSpeed Stage 3**：每个 micro-batch 都应看到前向、反向的 AllGather 和反向的 ReduceScatter，本篇 $$m = 2$$，一个 step 看到两轮。次数不等于层数：一次 AllGather 会合并同一批预取的多个参数，ReduceScatter 按 `reduce_bucket_size` 攒满一个 bucket 发一次。
- **torchtitan**：绑定词表时有 17 个 `fully_shard` 单元。16 个 Transformer 层各有前向、反向两次 AllGather 和一次 ReduceScatter；tok_embeddings、norm、lm_head 合成的那个单元前向后不释放，只有一次 AllGather 和一次 ReduceScatter。合计 33 次 AllGather、17 次 ReduceScatter，再加上 TP 的通信。

**3、通信时间。** `cuda_us` 之和除以 step 时间给出通信占比的上界（未重叠部分要看时间线，见[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)）。三个框架里 torchtitan 与 Megatron 的 AllGather 应大部分被计算掩盖，DeepSpeed 的取决于 `stage3_prefetch_bucket_size` 是否足够。

跑完三份 probe，就能给[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html#3-五元组与两条链路)那张五元组表的每一行找到对应的 kernel 名，并拿实测去核对预测的字节数。[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)把这些数字变成时间：给定模型与集群，如何推出 TP / PP / DP / micro-batch 的取值，以及跑出来的 MFU 缺的那几个点去了哪里。

## 十、本文小结

### 1. 要点回顾

- **主线**：一个 bf16 参数住在哪里
  - Megatron 常驻完整，是 buffer 的视图
  - DeepSpeed Stage 3 常驻 1/N_d 碎片，用到时 hook 取回
  - torchtitan 不常驻，由 fp32 分片 unshard 出 bf16
- **fp32 主参数**
  - Megatron：优化器私有的 1/N_d 拷贝
  - DeepSpeed：扁平 fp32 分区
  - torchtitan：就是 fp32 分片本身
- **每参数常驻字节**
  - Megatron：2 + 4 + 12/N_d（默认 fp32 梯度）
  - DeepSpeed：(16 或 18)/N_d，另加临时取回的完整参数，默认最多累积约 1e9 个元素
  - torchtitan：16/N_d，另加临时的一层
- **通信**
  - Megatron：每个 step RS + AG = 2N 个元素、6 字节 / 参数；开 overlap 时 AG 由下一步前向发起
  - DeepSpeed：每个 micro-batch AG + AG + RS = 3N 个元素、6 字节 / 参数
  - torchtitan：每个 micro-batch 3N 个元素、8 字节 / 参数，不 reshard 则回到 2N
- **进程组**
  - Megatron：RankGenerator(order) 建组，装进 ProcessGroupCollection 显式传递
  - DeepSpeed：委托 mpu，没有就克隆整个世界
  - torchtitan：DeviceMesh `_unflatten` 成几张视图
- **Megatron 的四件事**
  - _ParamAndGradBuffer 两段连续内存 + bucket group
  - DDP hook 累加 main_grad，bucket 满则 RS
  - DistributedOptimizer 按字节区间分片
  - 调度经 config 回调与 DDP 交互
- **DeepSpeed 的四件事**
  - engine 包裹 module
  - ZeRO 优化器包裹用户优化器
  - Stage 1/2 扁平分区 + IPG bucket
  - Stage 3 ds_tensor + 四个 module hook + 参数协调器（trace 预取）
- **torchtitan 的三件事**
  - meta 构造 → parallelize → to_empty
  - ShardingConfig 声明布局，TP 通信写在 forward 里
  - fully_shard 每层一个单元，MixedPrecisionPolicy 决定 bf16
- **all-gather 的三种实现**：通信量相同，表示决定可组合性
  - Stage 3：每参数 ds_tensor + coalesced
  - FSDP1：FlatParameter 一次
  - FSDP2：每参数 DTensor 拷进连续 buffer 一次
- **1F1B 的三种写法**
  - Megatron：过程式三段循环
  - DeepSpeed：TrainSchedule 指令生成器
  - PyTorch：_Action 表
- **趋势**：Megatron-FSDP v2 的逐轴 placement、DeepSpeed 的 DeviceMesh、torchtitan 的 ShardingConfig——分片正在成为数据的属性

### 2. 本篇涉及的源码位置

各框架的完整源码位置表在[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html#八本文小结)、[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html#七本文小结)、[《torchtitan》](/torchtitan-architecture-and-source-guide.html#八本文小结)的「本文小结」里，本篇不再重复。

train-ledger 三框架的配置、探针与预测数字见[第九章](#九train-ledger三框架的常驻显存与通信对账)。

> **一个 70B dense 模型，1024 张 H100，序列长 8192，global batch 4M token。TP、PP、DP 各多少？micro-batch 多大？要不要重计算？预期 MFU 多少？跑出来只有 32%，缺的 10 个点去了哪里？**

## 十一、自测

1. 三个框架里 fp32 主参数各在哪？每参数常驻字节各多少（$$N_d$$ 路数据并行）？

   <details markdown="1"><summary>答案</summary>

   Megatron：优化器私有的 $$1/N_d$$ 拷贝，$$2 + 4 + 12/N_d$$（默认 fp32 梯度）；DeepSpeed ZeRO-3：优化器的扁平 fp32 分区，$$(16 或 18)/N_d$$，另加临时取回的完整参数（默认最多累积约 1e9 个元素）；torchtitan：fp32 分片本身就是主参数，$$16/N_d$$ 加临时的 bf16 unshard 参数。

   </details>

2. 同一个"前向前 all-gather 分片参数"，Stage 3、FSDP1、FSDP2 通信次数相同，真正差别在哪一层？

   <details markdown="1"><summary>答案</summary>

   分片的表示。`ds_tensor` 最灵活（可 offload、量化、二级分片）但是 DeepSpeed 私有约定；`FlatParameter` 通信效率最高但抹掉参数身份；`DTensor` 自描述——知道自己在哪个 mesh、全局多大，所以 DCP 能重分片、TP 能叠加、范数能算对。通信量相同，表示决定可组合性。

   </details>

3. 1F1B 的三种写法里，"调度在哪一层被写死"分别是什么？换一种调度各要动什么？

   <details markdown="1"><summary>答案</summary>

   Megatron 写在代码里（interleaved 是另写的一千行）；DeepSpeed 写在指令生成器里，换调度要另写一个生成器（自带 `TrainSchedule` 和 `DualPipeVSchedule` 两种）；PyTorch 写在 `_Action` 表里——新调度只是一张新表，PP×FSDP、zero-bubble 都是表变换。

   </details>

4. 已有 8 卡的小集群要把一个训不动的模型跑起来，选哪个框架？如果是新项目要试几种并行策略呢？

   <details markdown="1"><summary>答案</summary>

   前者 DeepSpeed：零侵入包上就能用 ZeRO-3 + offload。后者 torchtitan：改配置里的并行度就换策略，布局声明和 TP 通信都在模块代码里能读到，与 PyTorch 原生组件组合最好。

   </details>

5. train-ledger 里 torchtitan 的常驻合计为什么是 2.47 GB 而不是 3.0 GB？

   <details markdown="1"><summary>答案</summary>

   因为 v0.5.0 `_1b()` 默认 `enable_weight_tying=True`，tied 的 tok_embeddings/lm_head 只计一份，$$N = 1{,}235{,}814{,}400$$ 而非 1,498,482,688；常驻四项各 N/2（fp32 参数 0.618 + fp32 梯度 0.618 + m+v 1.236）合计 16N/8 ≈ 2.47 GB。同时 tied 单元 reshard_after_forward=False，反向 all-gather 也少 0.263 GB。

   </details>

6. 每个 step 有 4 个 micro-batch，都用纯 DP。Megatron 分布式优化器、DeepSpeed ZeRO-3、torchtitan 的 DP 通信各是多少字节 / 参数（不计 ring 系数）？

   <details markdown="1"><summary>答案</summary>

   Megatron 每个 step 一遍，$$4 + 2 = 6$$；DeepSpeed 每个 micro-batch 一遍，$$(2 + 2 + 2) \times 4 = 24$$；torchtitan 是 $$(2 + 2 + 4) \times 4 = 32$$。元素数 $$2N$$ 与 $$3N$$ 的差别不大，差距主要来自乘 4。

   </details>

[^q0]: **Megatron**：bf16 参数常驻完整，是 `_ParamAndGradBuffer` 连续内存里的一个视图，从不被释放；梯度经 DDP hook 累加进 `main_grad`（默认 fp32），bucket 满了就 reduce-scatter；`DistributedOptimizer` 按字节区间把优化器状态与 fp32 主参数切成 $$1/N_d$$（[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)）。**DeepSpeed ZeRO-3**：bf16 参数常驻 $$1/N_d$$ 碎片（`ds_tensor`），前向到某个 module 时 hook 触发参数协调器 all-gather 完整参数、近期不再用就释放回碎片；fp32 主参数是优化器里的扁平 fp32 分区（[《DeepSpeed》](/deepspeed-architecture-and-source-guide.html)）。**torchtitan（FSDP2）**：bf16 参数不常驻——`fully_shard` 让每层参数成为 fp32 的 DTensor 分片（多数沿第 0 维切），前向前 unshard，fp32 主参数就是那个分片本身（[《torchtitan》](/torchtitan-architecture-and-source-guide.html)）。通信上，Megatron 每个 step $$2N$$ 个元素，参数 all-gather 在打开 `--overlap-param-gather` 时由下一 step 的前向发起；另两个每个 micro-batch $$3N$$ 个元素。按默认精度依次是 6、6、8 字节 / 参数。三者的分片表示与可组合性也不同；进程组一个用 `RankGenerator` 建组后显式传递、一个委托 mpu、一个用 `DeviceMesh` 切视图（[第六章](#六进程组同样-8-张卡三种分组)、[第七章](#七1f1b调度写死在哪一层)）。
