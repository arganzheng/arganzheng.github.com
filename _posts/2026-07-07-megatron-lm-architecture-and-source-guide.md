---
layout: post
series: large-scale-training
title: "大规模训练工程（03）：Megatron-LM——按模型结构切的架构与源码导读"
subtitle: "Megatron-LM: Architecture and Source Guide"
tags: [Megatron, Distributed Training, AI, AI-Infra]
catalog: true
date: 2026-07-07
updated: 2026-12-29
---

> **更新 @2026-12-29**：版本从 Megatron Core 0.18.0 换到 0.21.0，PyTorch 从 2.13.0 换到 2.16.0。变了的结论：`initialize_model_parallel()` 返回 `ProcessGroupCollection`，`parallel_state` 的全局读取函数已弃用；FSDP 有 v1、v2 和 PyTorch FSDP2 三条路径，官方计划弃用 v1 和 PyTorch FSDP2。DDP 缓冲区、分布式优化器和 1F1B 的机制没有变。

> [!NOTE]
> 本文源码引用以 Megatron Core core_v0.21.0、PyTorch 2.16.0 为准。

[《并行策略全景》](/parallelism-strategies-which-state-to-shard.html)给的是公式：每参数几个字节、每个 step 搬几个元素。本篇看 Megatron Core 0.21.0 怎样把这些公式写成代码。它的写法和直觉不太一样：模型的参数不是一个个独立的张量，而是一大段连续显存里的视图；优化器更新的也不是这些参数，而是它自己另存的一份 fp32 拷贝，而且每张卡只存一段。读完应当能回答：

> **一个 bf16 参数在 Megatron 里存在哪里、什么时候被 all-gather、什么时候被释放、它的 fp32 主副本在哪张卡上？[^q0]**

## 一、总览

### 1. Megatron 怎样切一个模型

Megatron-LM 是 NVIDIA 面向大规模 Transformer 训练的框架，做法是顺着模型结构切：层内用张量并行（TP），层间用流水线并行（PP），副本之间用数据并行（DP）。本篇用一份 8 卡配置贯穿全文：TP = 2、PP = 2、DP = 2，模型是 Llama 3.2 1B 的形状。下图是每张卡负责的那一块，以及三种进程组各连哪些卡：

![8 张 GPU 上的 TP、DP、PP 进程组与每卡持有的模型分片](/img/in-post/megatron-f1-8-gpus.svg)

**说明**：

- 16 层分给两个 stage，每个 8 层。stage 0 带输入 embedding，stage 1 带输出层。
- TP 把每层的矩阵切成两半，横向相邻的两张卡合起来才是完整的一层。
- 每个 stage 里有两份一样的副本，它们是 DP 组，各算各的数据。
- 编号规则是 `rank = tp + 2 × dp + 4 × pp`，第三章把每种组的 rank 列表算出来。

### 2. 每张卡 4.50 GB 的账

「每张卡只拿一半矩阵」具体是多少？按 Llama 3.2 1B 的形状算：层数 $$L=16$$、隐藏宽度 $$h=2048$$、FFN 宽度 $$f=8192$$、查询头数 $$n_q=32$$、K/V 头数 $$n_{kv}=8$$、每头宽度 $$d_h=64$$、词表大小 $$v=128256$$，embedding 和输出层不共享参数。所以总量约 1.50B，不等于模型名里的 1B。

**第一步，一层有多少参数。** 一层里有八块权重：

| 矩阵 | 形状 | 参数数 |
|---|---|---:|
| Q 投影 | $$h\times h$$（2048 × 2048） | 4,194,304 |
| K 投影 | $$h\times n_{kv}d_h$$（2048 × 512） | 1,048,576 |
| V 投影 | 同 K 投影 | 1,048,576 |
| O 投影 | 同 Q 投影 | 4,194,304 |
| SwiGLU gate | $$h\times f$$（2048 × 8192） | 16,777,216 |
| SwiGLU up | 同 gate | 16,777,216 |
| SwiGLU down | $$f\times h$$（8192 × 2048） | 16,777,216 |
| 两组 RMSNorm | $$2h$$ | 4,096 |
| 每层合计 | | 60,821,504 |

Table: Llama 3.2 1B 形状下一个 Transformer 层各矩阵的参数数

写成公式就是：Q、K、V、O 四块是 $$2h^2+2h(n_{kv}d_h)$$，SwiGLU 的 gate、up、down 三块是 $$3hf$$，再加两组 RMSNorm 的 $$2h$$，每层共 60,821,504 个参数。《并行策略全景》[「张量并行与序列并行」](/parallelism-strategies-which-state-to-shard.html#三张量并行与序列并行)一节的切分图能把这些矩阵的切法画出来：列切 / 行切改变每卡持有的矩阵块，不改变全模型的参数总数。

**第二步，每张卡有多少参数。**

- 16 层共 973,144,064 个参数；输入 embedding 和输出层各有 $$vh=262,668,288$$ 个参数，再加模型末尾那一组 RMSNorm 的 2,048 个，总计 1,498,482,688。
- PP = 2 后，每个 stage 约有 749.2M 个参数；TP = 2 再把矩阵分成两份，每卡约 374.6M 个参数，记作 $$N_{\text{local}}$$。

**第三步，每个参数常驻几个字节。** 令 $$N_d=2$$ 表示 DP 副本数：

| 状态 | 精度 | 每张卡存多少 | 字节 / 参数 |
|---|---|---|---:|
| 参数 | bf16 | 完整 | 2 |
| 梯度 | fp32 | 完整 | 4 |
| 主参数、Adam 的 $$m$$、$$v$$ | fp32，三份共 12 字节 | 只存 $$1/N_d$$ | 12 / 2 = 6 |
| **合计** | | | **12** |

Table: Megatron 每个本地参数的常驻字节（DP = 2）

374.6M × 12 字节 = 4.50 GB（4.19 GiB）。字节口径与 [《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)一致，激活另算。

### 3. 一个 step 的调用主线

一个 global batch 是 16 条样本，两个 DP 副本各分 8 条，切成 8 个 micro-batch。从启动脚本到更新完参数，代码按下面的顺序走：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Megatron 从启动到一个 step 结束的调用主线
flowchart TB
    subgraph INIT["启动时做一次"]
        direction TB
        A["<b>pretrain()</b><br/>• 解析参数，入口是 torchrun 命令"]
        B["<b>initialize_model_parallel()</b><br/>• 建出 TP、DP、PP 等进程组"]
        C["<b>setup_model_and_optimizer()</b><br/>• TP 层建出切好的参数<br/>• DDP 把参数和梯度放进两段连续内存<br/>• DistributedOptimizer 切出 fp32 主参数"]
        A --> B --> C
    end
    subgraph STEP["train_step()：每个 step 一遍"]
        direction TB
        E["<b>清梯度</b><br/>• grad_data 清零"]
        F["<b>forward_backward_func()：8 个 micro-batch</b><br/>• 1F1B 调度，stage 之间收发激活<br/>• 前向 pre-hook：等参数的 all-gather<br/>• 反向 post-hook：梯度加进 main_grad"]
        G["<b>finalize_model_grads()</b><br/>• 等 reduce-scatter 完成"]
        H["<b>optimizer.step()</b><br/>• Adam 更新本卡那一段 fp32 主参数<br/>• 转成 bf16 写回 param_data"]
        E --> F
        F -->|"最后一个 micro-batch 里逐 bucket 发 reduce-scatter"| G
        G --> H
    end
    C --> E
    H -.->|"参数的 all-gather 由下一个 step 的前向发起"| F
    classDef init fill:#e3f2fd,stroke:#1565c0
    classDef step fill:#e8f5e9,stroke:#2e7d32
    class A,B,C init
    class E,F,G,H step
```

DP 组的两次通信都不在单独的一段时间里做：reduce-scatter 藏在最后一次反向里，all-gather 藏在下一个 step 的前向里。第五、六章讲的就是这两处怎么藏。

### 4. 本文的章节安排

先看有哪些对象、8 张卡怎样编组；再依次读四个机制：TP 层、DDP 的 buffer、分布式优化器、1F1B；中间用一个小模型把数据并行的三个对象串起来跟一遍：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先认对象、编好组，再读数据并行的一条链，最后看流水线和把参数也切开的 FSDP
flowchart TB
    subgraph BASE["认对象、编组"]
        direction TB
        C2["<b>来龙去脉与六个核心对象（第二章）</b><br/>• 五次重要变化各加了什么<br/>• 六个对象的依赖关系"]
        C3["<b>8 卡任务与进程组（第三章）</b><br/>• run.sh 的每一组开关<br/>• RankGenerator 怎样枚举 rank 列表"]
        C2 -->|"用一份配置把对象实例化"| C3
    end
    subgraph DP["一份参数的去处"]
        direction TB
        C4["<b>TP 层（第四章）</b><br/>• 通信写在 autograd.Function 里<br/>• 切好的参数带着标记"]
        C5["<b>DDP 与连续 buffer（第五章）</b><br/>• 参数和梯度各一段连续内存<br/>• bucket 收齐了才归约"]
        C6["<b>DistributedOptimizer（第六章）</b><br/>• 按 buffer 区间切主参数、m、v<br/>• all-gather 推迟到下一个前向"]
        C7["<b>一个参数的一生与 train_step（第七章）</b><br/>• 跟着 A[0] 走完一个 step<br/>• 训练循环怎样把三者接起来"]
        C4 -->|"反向算出的梯度放到哪"| C5
        C5 -->|"归约完的一段交给谁更新"| C6
        C6 -->|"三个对象连起来看"| C7
    end
    subgraph MORE["另外两件事"]
        direction TB
        C8["<b>1F1B：三段循环（第八章）</b><br/>• 收发与前后向的次序<br/>• 归约落在哪段气泡里"]
        C9["<b>Megatron-FSDP（第九章）</b><br/>• 什么时候该把参数也切开<br/>• 三条路径的限制"]
    end
    C3 -->|"组建好了，看层内怎么通信"| C4
    C7 -->|"micro-batch 的先后由谁排"| C8
    C8 -->|"完整的参数还是太占地方"| C9
    classDef base fill:#e3f2fd,stroke:#1565c0
    classDef dp fill:#e8f5e9,stroke:#2e7d32
    classDef more fill:#fff3e0,stroke:#b45309
    class C2,C3 base
    class C4,C5,C6,C7 dp
    class C8,C9 more
```

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 来龙去脉与六个核心对象 | TP、1F1B、序列并行、分布式优化器、FSDP 各解决什么<br/>六个对象谁依赖谁 |
| 三 | 8 卡任务与进程组 | `run.sh` 的三组开关<br/>8 张卡的 TP / DP / PP 组<br/>`RankGenerator` 怎样算出来 |
| 四 | TP 层 | 为什么前向和反向的通信要成对写<br/>切好的参数怎样被认出来<br/>反向里的两段重叠 |
| 五 | DDP 与连续 buffer | `param_data`、`grad_data` 和视图<br/>为什么要攒成 bucket<br/>梯度什么时候发出 |
| 六 | DistributedOptimizer | 切点为什么会落在参数中间<br/>`step()` 的四步<br/>all-gather 的接力<br/>对象总表 |
| 七 | 一个参数的一生与 train_step | 小模型的数值<br/>真实配置的时刻表<br/>四个回调 |
| 八 | 1F1B | 三段循环、收发合并、归约的时机 |
| 九 | Megatron-FSDP | 何时该用、三条路径、v2 的三段内存 |
| 十 | 本文小结 | 要点、源码位置、配套代码 |
| 十一 | 自测 | 6 道题 |

Table: 本文的章节安排

三个框架的比较在 [《三个框架对比》](/megatron-deepspeed-torchtitan-architecture-and-source-guide.html)，本篇只读 Megatron。

## 二、来龙去脉与六个核心对象

### 1. 五次变化各加了什么

Megatron 最初只解决一层怎么切，后来把流水线、序列、优化器状态也纳进来。本篇要读的机制分别来自下面五次变化：

| 年 | 谁 | 当时的问题 | 怎么解决 | 效果 | 引入或遗留的问题 |
|---|---|---|---|---|---|
| 2019 | NVIDIA 的 Mohammad Shoeybi 等 | Transformer 层太宽，单卡显存放不下 | [Megatron-LM 论文](https://arxiv.org/abs/1909.08053)把注意力和 MLP 的矩阵沿层内维度切开，通信仍用 PyTorch 原生操作 | 论文展示 8.3B 参数模型在 512 张 GPU 上训练 | 单层切开后要处理跨层流水和副本扩展 |
| 2021 | NVIDIA 的 Deepak Narayanan 等 | TP 还不足以把超大模型扩到更多 GPU，PP 有气泡 | [Efficient Large-Scale Language Model Training on GPU Clusters](https://arxiv.org/abs/2104.04473)组合 pipeline / tensor / data parallelism，并给出 interleaved 1F1B 与分布式优化器 | 1T 参数模型在 3072 张 GPU 上达到 502 PFLOP/s，约 52% 峰值 | 并行维度变多，组网和调度更难理解 |
| 2022 | NVIDIA 的 Korthikanti 等 | 长序列下激活内存高，直接重算代价大 | [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)提出 sequence parallel 与 selective recomputation | 激活内存降低约 5 倍<br/>相对全量重算，额外计算开销减少约 90%<br/>530B 模型 MFU 为 54.2% | 仍要为不同并行维度配置进程组 |
| 2024 | NVIDIA，Megatron Core v0.6 | DP 梯度归约与每卡保留完整优化器状态的开销 | [NVIDIA 技术博客](https://developer.nvidia.com/blog/train-generative-ai-models-more-efficiently-with-new-nvidia-megatron-core-functionalities/)介绍 distributed optimizer：reduce-scatter 梯度、分片更新，再 all-gather 参数，并与反向 / 前向重叠 | 降低优化器状态占用；大 DP 下可用 bucket 重叠通信 | 参数与梯度 buffer 的切分边界不一定与参数边界对齐 |
| 2026 | NVIDIA，Megatron Core 0.21.0 | v1 的分片策略按整个模型选，难以逐个 module 控制<br/>Muon 这类优化器要求一个参数整块留在一张卡上<br/>全局进程组只能描述一张网格 | [0.21.0 release](https://github.com/NVIDIA/Megatron-LM/releases/tag/core_v0.21.0)的 Megatron-FSDP v2：逐 module 调用 `fully_shard`，参数、梯度、优化器状态各写 placement<br/>建组函数返回 `ProcessGroupCollection` | 官方实测：576 张 GB300 上比 PyTorch FSDP 后端快 10%<br/>256 张 GB300 上与 v1 持平 | v2 还在 `experimental/` 目录，要求 TP=1<br/>v1 与 PyTorch FSDP 后端计划弃用 |

Table: 本篇涉及的机制各来自哪次变化

表里「buffer 的切分边界不一定与参数边界对齐」这一条，是第五、六章的主要内容。

### 2. 六个对象谁依赖谁

读源码时会反复遇到六个对象。下图把它们按依赖关系叠起来，箭头指向被依赖的一方：

![Megatron Core 六个核心抽象的依赖关系](/img/in-post/megatron-f2-abstractions.svg)

自下而上：

- **`parallel_state`** 建出 TP、DP、PP、EP、CP 各种进程组，上面所有对象都要用（第三章）。
- **`tensor_parallel`** 提供切好的线性层和 embedding，用它们搭模型（第四章）。
- **`_ParamAndGradBuffer` / `_ParamAndGradBucketGroup`** 管两段连续内存和通信用的分桶（第五章）。
- **`DistributedDataParallel`** 建这些 buffer，注册 hook，决定梯度什么时候归约（第五章）。
- **`DistributedOptimizer`** 按 buffer 的区间分配 fp32 主参数和 Adam 状态（第六章）。
- **`schedules.py`** 按 micro-batch 调用前向和反向，并在合适的时候回调 DDP（第七、八章）。

## 三、8 卡任务与进程组

### 1. 一份 8 卡的 run.sh

练习项目 train-ledger 的 Megatron 入口是 `runs/megatron/run.sh`，每个 step 每个 DP 副本算 8 个 micro-batch，打开序列并行（SP）和分布式优化器：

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

参数分三组：

- **模型形状**：层数、隐藏宽度、FFN 宽度、注意力头数与 K/V 头数，再加 SwiGLU、RMSNorm、RoPE 和无 bias。
- **并行与批次**：TP = 2、PP = 2、`--sequence-parallel`；`--use-distributed-optimizer` 切优化器状态，两个 `--overlap-*` 让两次 DP 通信与计算重叠。DP = 2 不用写，由 8 / (2 × 2) 得出。global batch 16 除以 2 个副本、再除以 micro-batch 1，每个副本每 step 有 8 个 micro-batch。
- **精度、优化器和记录**：bf16、学习率、Adam 的 beta、梯度裁剪；mock data 让示例不依赖语料；profiler 记第 20–22 步，`--log-memory-to-tensorboard` 每步写显存。

这份配置的气泡率是 $$(p-1)/m = 1/8$$，即每做 8 份活要空等 1 份；按整段时间算，空等占 $$1/(8+1) = 11\%$$，推导见《并行策略全景》的[「流水线并行」](/parallelism-strategies-which-state-to-shard.html#五流水线并行)一节。

> [!NOTE] `GPTModel` 已公告弃用
>
> 这条命令走的是 `GPTModel`。Megatron Core 0.21.0 里它仍可运行，但只修严重错误，构造时会打印弃用警告；新模型用 `HybridModel` 写。两者共用本文讲的 TP 层、DDP、分布式优化器和调度，本文的结论不受影响。

### 2. 8 张卡的三种组

同一张卡同时属于一个 TP 组、一个 DP 组和一个 PP 组。上面这份配置的结果是：

```text title="groups toy：world=8, TP=2, DP=2, PP=2"
TP: [[0, 1], [2, 3], [4, 5], [6, 7]]
DP: [[0, 2], [1, 3], [4, 6], [5, 7]]
PP: [[0, 4], [1, 5], [2, 6], [3, 7]]
```

以 rank 3 为例：它的坐标是 tp = 1、dp = 1、pp = 0。固定另外两个坐标、只变其中一个，就得到它所在的组：

- 只变 tp：rank 2、3，这是它的 TP 组。
- 只变 dp：rank 1、3，这是它的 DP 组。
- 只变 pp：rank 3、7，这是它的 PP 组。

### 3. RankGenerator 怎样枚举

Megatron 把上面这件事写成一个函数。`RankGenerator` 接收各维度的大小和一个顺序字符串，默认是 `"tp-cp-ep-dp-pp"`，写在前面的维度变化最快。要哪种组，就把哪个维度标成「变化」，其余标成「固定」，固定维度每取一组值就得到一个组：

![RankGenerator 的掩码：8 卡 TP2 × DP2 × PP2](/img/in-post/megatron-deepspeed-torchtitan-rank-generator-mask.svg)

默认顺序让 TP 组落在相邻的卡上，因为 TP 的通信躲不开，要走最快的 NVLink；PP 通信量最小，放得最远。理由见《并行策略全景》的[「组合：多维并行与 Llama 3 405B」](/parallelism-strategies-which-state-to-shard.html#七组合多维并行与-llama-3-405b)一节。

<details markdown="1"><summary>源码细节：两套生成器、建组顺序与 ProcessGroupCollection</summary>

`megatron/core/parallel_state.py` 负责建组，也保留了一份由模块级全局变量组成的注册表：`_TENSOR_MODEL_PARALLEL_GROUP`、`_DATA_PARALLEL_GROUP`、`_DATA_PARALLEL_GROUP_WITH_CP` 等几十个变量，各配一个 `get_*_group()` 读取函数。填这些变量的是 `initialize_model_parallel()`，它的签名里有 TP、PP、VP、CP、EP 各维度的大小，以及决定 rank 排布的 `order`，默认 `"tp-cp-ep-dp-pp"`。

`RankGenerator.get_ranks(token)` 对一个形如 `"tp"`、`"dp-cp"`、`"tp-ep-pp"` 的 token 调用 `generate_masked_orthogonal_rank_groups()`：把世界大小按 `order` 拆成一个多维网格，token 里出现的维度是"变化的"、其余维度是"固定的"，枚举固定维度的每一种取值，就得到一个进程组的 rank 列表。torchtitan 的 [`DeviceMesh`](/torchtitan-architecture-and-source-guide.html#二devicemesh-与-dtensor一张网格一份布局)给出的是同一张网格，只是按维度名取组。

这里 $$N_d$$、$$N_c$$、$$N_e$$ 分别表示 DP、CP、EP 的并行度。`initialize_model_parallel()` 里有两个 `RankGenerator`：`token_rank_generator`（tp/cp/dp/pp，ep 固定为 1）和 `expert_decoder_rank_generator`（tp/ep/dp/pp，cp 固定为 1）。这是因为 EP 与 CP 在 Megatron 里被视为互斥的维度（`RankGenerator.__init__` 有 `ep == 1 or cp == 1` 的断言）：专家层的 DP 组 `expt-dp` 大小是 $$N_d N_c / N_e$$，与非专家层的 `dp-cp` 组不同。两套生成器分别为 dense 部分和 MoE 部分建组，而 PP 组必须一致（函数里有对应断言）。

建组的顺序有讲究：`dp-cp` 组最先建，注释说明是为了 SHARP（Scalable Hierarchical Aggregation and Reduction Protocol，在交换机里做归约的技术；`sharp_enabled_group="dp"` 时设置 `NCCL_COLLNET_ENABLE`，只有最先创建的通信器能用交换机内归约）。每个 NCCL 组还有一个 gloo 孪生（`create_gloo_process_groups=True` 时），供 CPU 侧的集合操作（如分布式优化器保存 checkpoint 时的 gather）使用。`num_distributed_optimizer_instances > 1` 时再切出 `intra_distributed_optimizer_instance` 与 `inter_distributed_optimizer_instance` 两层——这是 Megatron 版的 HSDP：优化器状态只在 intra 组内分片，inter 组之间做 all-reduce。

`initialize_model_parallel()` 的返回值是 `process_groups_config.py` 的 `ProcessGroupCollection`：一个把这些进程组打包起来的对象。`DistributedDataParallel`、`_ParamAndGradBuffer`、调度函数都接受 `pg_collection` 参数，不传才退回 `parallel_state` 的全局变量。`parallel_state.py` 的文件头写明这个模块正在弃用，各个 `get_*_group()` 都标了 Deprecated，新功能必须显式传进程组；建组函数 `initialize_model_parallel()` 本身不在弃用之列。原因是全局变量只能描述一张网格：视觉编码器和语言模型并行度不同时，读全局变量会拿到另一张网格的组。`hyper_comm_grid.py` 的 `HyperCommGrid` 是不依赖全局状态的多维网格实现，可以给每个模型各建一张。进程组成为显式传递的对象，这也是 DeviceMesh 的做法。

</details>

## 四、TP 层：通信写在 autograd.Function 里

### 1. 前向和反向的通信成对写

TP 把权重切开之后，前向要通信才能拼出正确的输出，反向也要通信才能得到正确的输入梯度。例如行切的层，前向要把各卡的部分结果 all-reduce 起来，反向却什么都不用做；列切的层正好相反。PyTorch 的 autograd 不知道这些张量是切开的，不会自动补上反向的那次通信。

Megatron 的办法是把每种通信写成一个 `autograd.Function`：`forward()` 里写前向的通信，`backward()` 里写与它配对的反向通信。这样模型代码只管调用，反向传播到这里时通信自然会发生。`mappings.py` 里就是这样一组配好对的函数：

| 函数 | 前向 | 反向 | 用在哪里 |
|---|---|---|---|
| `_CopyToModelParallelRegion` | 原样传下去 | all-reduce | 列切层的输入 |
| `_ReduceFromModelParallelRegion` | all-reduce | 原样传回去 | 行切层的输出 |
| `_GatherFromSequenceParallelRegion` | all-gather | reduce-scatter | 开 SP 时，列切层的输入 |
| `_ReduceScatterToSequenceParallelRegion` | reduce-scatter | all-gather | 开 SP 时，行切层的输出 |

Table: mappings.py 里成对的通信

为什么是这样配对，《并行策略全景》的[「张量并行与序列并行」](/parallelism-strategies-which-state-to-shard.html#三张量并行与序列并行)一节用 2×2 的矩阵手算过。`layers.py` 的 `ColumnParallelLinear`、`RowParallelLinear` 就是矩阵乘加上表里的函数。

### 2. 切好的参数带着标记

TP 分片的参数是普通的 `nn.Parameter`，形状就是切开后的形状，例如列切的权重是 `[out / N_t, in]`，$$N_t$$ 是 TP 组的卡数。那么别的代码怎样知道它是切开的？靠挂在参数上的几个属性：`set_tensor_model_parallel_attributes()` 写上 `tensor_model_parallel=True`、按哪一维切（`partition_dim`）、步长多少（`partition_stride`）。

用得到这些属性的地方有两处：

- **梯度裁剪**：算总范数时，切开的参数每张卡都要算；LayerNorm 这类每张卡都有一份的参数只能算一次。`param_is_not_tensor_parallel_duplicate()` 负责判断。
- **checkpoint**：保存时要知道这一块是全局张量的哪一部分。

torchtitan 用 DTensor 的 placement 携带同样的信息，做法见 [《torchtitan》](/torchtitan-architecture-and-source-guide.html#二devicemesh-与-dtensor一张网格一份布局)。

### 3. 反向里的两段重叠

真正执行矩阵乘的是一个名字很长的 `autograd.Function`：`LinearWithGradAccumulationAndAsyncCommunication`。名字里写了它做的两个优化：

- **梯度累积融合**（`gradient_accumulation_fusion`）：权重的梯度直接加进一块外部的 fp32 内存 `weight.main_grad`，不先生成 `weight.grad` 再加一遍。`main_grad` 从哪来，是下一章的内容。
- **异步通信**：反向要做两次矩阵乘，一次算输入的梯度（dgrad），一次算权重的梯度（wgrad）。通信和其中一次同时进行。

本篇的配置开了 SP，列切层的前向只存了本卡那一段序列，反向就有两次通信要藏：

1. 异步 all-gather 完整的输入，同时算 dgrad。
2. all-gather 完成后，异步 reduce-scatter dgrad，同时算 wgrad 并加进 `main_grad`。

{% include anim.html name="megatron-lm-architecture-and-source-guide-sp-backward-steps" title="开 sequence parallel 时列切线性层反向的两段重叠逐步演示（缩小为 TP = 2、s = 2、h = 2）" %}

两处重叠都要求通信的 kernel 先进队列，矩阵乘的后进。Megatron 靠环境变量 `CUDA_DEVICE_MAX_CONNECTIONS=1` 保证这个次序。

## 五、DDP 与连续 buffer：梯度何时发出

### 1. 参数和梯度各放一段连续内存

一个模型有上百个参数张量。如果每个张量的梯度单独归约，就是上百次集合通信；如果每次先把它们拷到一起再归约，又多一遍拷贝。Megatron 的 `DistributedDataParallel`（与 PyTorch 自带的 DDP 同名，不是同一个东西）从一开始就把它们放在一起：

- 分配一段 `param_data`，把每个参数的 `.data` 换成这段内存上的一个视图。
- 再分配一段一样长的 `grad_data`，给每个参数挂一个 `main_grad` 属性，指向相同偏移的视图。

通信对着整段内存发，不用拷贝；模型代码仍然按参数名读写，感觉不到变化。

下面用一个小模型说明，后面几章和另外两篇框架文章也用它：三个参数 `A`（4 × 3）、`B`（2 × 3）、`c`（5 个元素），共 23 个数，前向依次用到 `A`、`B`、`c`。DP = 2，一个 step 有 2 个 micro-batch。它在 Megatron 里的排布是：

![小模型 A、B、c 在 param_data 与 grad_data 里的排布，以及卡 0 的优化器切出的张量](/img/in-post/megatron-lm-architecture-and-source-guide-buffer-slices.svg)

**说明**（上半部分；下半部分是第六章的内容）：

- **顺序是反的**：`c` 排在最前，`A` 排在最后。反向传播从最后一层开始，`c` 的梯度最先算出来，这样排能让梯度从头部开始依次就位。
- **两段内存独立**：`param_data` 是 bf16，24 个数占 48 字节；`grad_data` 默认是 fp32，占 96 字节。同一个偏移对应同一个参数。
- **末尾补 1 个数**：23 不能被 2 整除，补成 24，两张卡才能平分。真实实现里参数之间也有对齐用的空位，图里省略了。

`--bf16` 训练时，`arguments.py` 默认把 `accumulate_allreduce_grads_in_fp32` 设成 True，所以梯度用 fp32 累加、用 fp32 归约。这就是《训练任务的状态解剖》里[每参数 18 字节的那一档](/training-state-anatomy-memory-and-mfu.html#4-18-字节fp32-梯度)。

> [!NOTE] 一个模型可能有好几对 buffer
>
> 参数先按（参数精度、梯度精度、是不是专家参数）分组，每组各有一对 `param_data` 和 `grad_data`。本篇的配置只有一组。
>
> MXFP8 是例外：参数是 MXFP8 张量、又用分布式优化器时，两段内存共用一块 `shared_buffer`，更新参数时复用已经归约完的梯度空间。

> [!NOTE] Java 经验参照：一大块内存加若干视图
>
> `param_data` 与每个参数的 `.data`，对应的是 `ByteBuffer.allocateDirect()` 一次分配一大块堆外内存、再用 `slice()` 切出若干零拷贝视图的写法：视图不持有自己的内存，改视图就是改底层那块；而真正的 I/O（这里是 NCCL 的集合通信）以整块为单位发起，不是一个视图一次。
>
> 两处不一样。一是视图的语义：`slice()` 只是字节区间，而 PyTorch 的视图带 dtype、形状和 stride，`param_data` 是 bf16、`grad_data` 是 fp32，同一个偏移在两段内存里对应同一个参数。二是谁决定边界：Java 里切 slice 的是调用方，按逻辑对象切；Megatron 的通信分片是把 bucket 的元素数按 `dp_size` 均分，边界可以从一个参数中间切过去，分布式优化器就靠这一点省显存。

### 2. 为什么要攒成 bucket

连续内存解决了「要不要拷贝」，还有一个问题：什么时候发？两个极端都不好：

- **每个参数算完就发**：一次集合通信有固定的启动和同步开销，次数一多，这部分开销就盖过了传输本身。
- **全部算完一起发**：次数最少，但反向已经结束，通信没有计算可以重叠，只能干等。

折中是分段发：把 buffer 切成若干 **bucket**，一个 bucket 里的梯度都算好了就发这一段，同时继续算前面的层。bucket 大小默认是 `max(40000000, 1000000 × dp_size)` 个元素。4000 万个 fp32 是 160 MB；DP 越大切得越大，是因为 NCCL 还要把它分给每张卡，每卡那一份太小时，时间就花在延迟上而不是带宽上。

有两种情况不分桶，整段当一个 bucket：

- 没开 `--overlap-grad-reduce`。反正要等反向结束才发，分桶没有意义。
- 不是第一个 stage。它们的反向比 stage 0 早结束，归约有气泡可用，不在关键路径上。

> [!NOTE] Java 经验参照：gradient bucket 与批量刷盘
>
> `_ParamAndGradBucketGroup` 攒够一桶梯度才发一次集合通信，和 `BufferedOutputStream` 攒满内部数组才 `write()` 一次底层流是同一笔账：把许多次小操作合成一次大操作，摊薄每次固定开销（这里是 NCCL 一次集合通信的启动与同步成本）。
>
> 不一样的地方有两处。一是触发条件：`BufferedOutputStream` 是"写满了"就刷，bucket 是"这一桶里每个参数的梯度都到齐了、而且是本 step 最后一个 micro-batch"才发，所以前几个 micro-batch 只累加、一次都不发。二是分桶时机：bucket 的边界在 DDP 构造时按 `bucket_size` 一次切定，之后每 step 都是同一套边界，而不是随数据流动态决定。

### 3. 梯度什么时候发出

DDP 给每个参数注册一个反向 post-hook。每次反向算到这个参数，hook 做三件事：

1. `param.main_grad.add_(param.grad)`：把 bf16 的梯度加进 fp32 的 `main_grad`。开了梯度累积融合的权重已经直接写进去了，跳过这一步。
2. `param.grad = None`：刚算出来的那份立刻丢掉。
3. `register_grad_ready()`：在所属的 bucket 上记一笔「这个参数到了」。

真正发出归约，要同时满足两个条件：**是本 step 的最后一个 micro-batch**，**这个 bucket 里的参数全都到了**。满足时 `start_grad_sync()` 先把这一段乘上 $$1/N_d$$，再异步发 reduce-scatter：求和之后，每张卡只拿到自己负责的那一段。不用分布式优化器时，这里是 all-reduce。

前 $$m-1$$ 个 micro-batch 不发，是因为调度函数在 `no_sync()` 里跑它们，`is_last_microbatch` 是 False，hook 只累加。所以梯度累积多少次，归约都只有一遍。

全部反向做完后，`finalize_model_grads()` 调 `finish_grad_sync()` 等所有 bucket 完成，再处理一份参数存在于多个 stage 的情形：embedding 与输出层绑定时，首尾两个 stage 还要对它归约一次。

## 六、DistributedOptimizer：按区间切优化器状态

### 1. 切点会落在参数中间

归约之后，每张卡只有自己那一段梯度，自然也只更新那一段参数。`--use-distributed-optimizer` 换上的 `DistributedOptimizer` 就是照这个办法分工：**不按参数分，按 buffer 的区间分**。每个 bucket 平均切成 $$N_d$$ 段，第几号卡管第几段。

回到上面那张图。24 个数从中间切开，切点是 12，正好落在 `A` 里面：

- 卡 0 管 `c` 全部、`B` 全部和 `A` 的第 0 个元素。
- 卡 1 管 `A` 的其余 11 个元素和 1 个补位。

一个参数被两张卡分着更新，这没有问题：Adam 对每个元素单独计算，不需要看到完整的矩阵。按区间切的好处是绝对均匀，不管参数大小多么悬殊。

图的下半部分是卡 0 上优化器持有的张量，来自 `_build_model_and_main_param_groups()`：

- **float16 分片**（`shard_float16_groups`）：三个切片，直接指回 `param_data`，不占新显存。
- **fp32 主参数**（`shard_fp32_from_float16_groups`）：上面的切片 `clone().float()`，是新分配的内存，共 12 个 fp32。
- **主参数的 `.grad`**：指向 `grad_data` 里本卡的那一段。`grad_data` 本来就是 fp32，不需要拷贝。

内部那个 Adam 的 `param_groups` 被换成了 fp32 主参数，它只看得见这 12 个数，所以 `exp_avg`、`exp_avg_sq` 也只有 12 个数。这就是 $$12/N_d$$ 字节的来历。

### 2. step() 的四步

`DistributedOptimizer.step()` 按顺序做：

1. **接上梯度**：`_copy_model_grads_to_main_grads()` 把本卡那一段 `grad_data` 挂成主参数的 `.grad`。
2. **更新**：内部的 Adam 更新 fp32 主参数和 $$m$$、$$v$$，全程 fp32。
3. **写回**：`_copy_main_params_to_model_params()` 把主参数转成 bf16，写回 `param_data` 里本卡那一段。
4. **补齐**：别的段还是旧值，要 all-gather 一次，每张卡才有完整的新参数。

第 4 步可以推迟。不开 `--overlap-param-gather` 时，它在 `step()` 末尾同步做完；本篇的配置开了，`step()` 到第 3 步就返回。

### 3. all-gather 在下一个前向里接力

推迟的 all-gather 由下一个 step 的前向 pre-hook 发起。用到哪个 module，就保证它的参数所在的 bucket 已经补齐：

1. 第一个 module 的 bucket 还没发过，pre-hook **当场发出并等它完成**。
2. 等完之后，**异步发出下一个** bucket 的 all-gather，然后开始算第一个 module。
3. 算到下一个 module 时，它的 bucket 多半已经到了；等完，再发出更下一个。

于是除了第一个 bucket，其余都和前向的计算重叠。下面把第五章的归约和这里的接力放在一起逐步演示。为了看出接力，这次把 `bucket_size` 取成 4，`c`、`B`、`A` 各成一个 bucket；每个 bucket 单独平分，所以切点和上一节只有一个 bucket 时不同：

{% include anim.html name="megatron-lm-architecture-and-source-guide-bucket-relay-steps" title="最后一个 micro-batch 反向里逐 bucket 发 reduce-scatter、下一 step 前向里逐 bucket 接力 all-gather 的逐步演示（小模型 A、B、c，3 个 bucket，DP = 2）" %}

> [!NOTE] 源码注释与实现不一致的一处
>
> `distrib_optimizer.py` 的注释说第一个 all-gather 在下一次 `zero_grad()` 里发，但 0.21.0 的 `zero_grad()` 并不发，发的是前向 pre-hook 里的 `finish_param_sync()`。
>
> 交错流水线（一张卡上有多个 model chunk）的做法也不同：默认打开 `align_param_gather`，由调度函数在一开始对整个 chunk 发 all-gather；再加 `--overlap-param-gather-with-optimizer-step` 时，由 `ChainedOptimizer` 在第一个优化器更新完后就发。

### 4. 对象总表

到这里数据并行的对象都出现过了。下表列出它们各自活在哪里、活多久：

| 对象 | 谁创建 | 活在哪一侧 | 生命周期 | 哪些卡能看见 |
|---|---|---|---|---|
| `param_data`（bf16 参数） | `DistributedDataParallel` | GPU，一段连续内存 | 常驻，从不释放 | 每张卡一份完整的；all-gather 之后 DP 组内相同 |
| `grad_data`（默认 fp32 梯度） | 同上 | GPU，另一段 | 常驻，每个 step 开头清零 | 每张卡一份完整的；归约后只有本卡那一段有效 |
| fp32 主参数分片 | `DistributedOptimizer` | GPU，独立拷贝 | 常驻 | 每张卡只有自己的 $$1/N_d$$ |
| `exp_avg`、`exp_avg_sq` | 内部的 Adam，第一次 `step()` 时 | GPU | 常驻 | 同主参数 |
| `param.grad`（bf16） | autograd | GPU，临时分配 | 最短：加进 `main_grad` 就丢 | 只在本卡，从不通信 |
| bucket 与 bucket group | `_ParamAndGradBuffer` | CPU 上的 Python 对象 | 常驻，每个 step 重置计数 | 只在本卡，但各卡的划分一致 |
| 激活队列 `input_tensors`、`output_tensors` | 1F1B 的调度函数（第八章） | CPU 上的列表，元素是 GPU 张量 | 从一个 micro-batch 的前向到它的反向 | 只在本 stage |
| 进程组 | `initialize_model_parallel()` | CPU 对象，底下是 NCCL 通信器 | 整个任务 | 每张卡拿到自己所属的组 |

Table: Megatron 数据并行一侧的对象：位置、寿命与可见范围

前四行就是第一章那笔 12 字节的账，训练期间从不还给分配器，所以 Megatron 的显存曲线很平。随 step 起落的是 `param.grad` 和激活。

## 七、一个参数的一生与 train_step

### 1. 跟着 A[0] 走一个 step

现在给小模型填上数，只看 `A`，跟踪粗体的 `A[0]`。初值 0.5；两张卡在两个 micro-batch 里算出的梯度是给定的，已经除过 micro-batch 数和卡数，归约时只剩求和。Adam 的学习率取 0.001，$$\beta_1 = 0.9$$，$$\beta_2 = 0.95$$，不加 weight decay：

![参数 A 在 Megatron 的两张卡上走完一个 step：参数、梯度、主参数、m、v 的数值与两次通信](/img/in-post/megatron-lm-architecture-and-source-guide-one-param.svg)

**说明**：

- **①** 两张卡都有完整的 bf16 参数，但 `A[0]` 的 fp32 主参数只在卡 0 上。
- **②** 卡 0 的 `main_grad` 是 0.5 + 0.01 = 0.51，卡 1 是 0.25 + 0.02 = 0.27，前后两次都在本地加。第 2 次反向里归约，0.51 + 0.27 = 0.78，只留在卡 0。
- **③** 卡 0 算 Adam。第一个 step 的偏差修正正好把 $$m$$、$$v$$ 还原成 $$g$$ 和 $$g^2$$，所以更新量约等于学习率：0.5 − 0.001 = 0.499。转成 bf16 写回是 0.498。
- **③ 的最后一行**：卡 1 上的 `A[0]` 还是旧值 0.5。这时如果直接开始前向，两张卡用的就不是同一个模型。
- **④** all-gather 之后，两张卡的 `A` 又一样了。

**为什么要另存一份 fp32 主参数？** 看 `A[2]`：主参数从 1 变成 0.999，写回 bf16 仍然是 1，因为 bf16 在 1 下方的间隔是 0.0039，0.001 的变化放不下。如果直接在 bf16 上更新，这个参数永远不会动；有了 fp32 的那份，小的更新会攒起来，攒够了 bf16 才跟着变。

**字节账**。24 个数：常驻 24 × 2 + 24 × 4 + 12 × 12 = 288 字节，每个数 12 字节，与第一章一致。一个 step 每张卡发出 48 + 24 = 72 字节，与 micro-batch 数无关。

### 2. 真实配置的时刻表

换回 8 卡配置里的一个 `ColumnParallelLinear.weight`，只看 DP 这一维，每个时刻对应的函数是：

| 时刻 | 事件 | 在哪里 |
|---|---|---|
| 初始化 | weight.data ← param_data[a:b] 视图（bf16，完整）<br/>weight.main_grad ← grad_data[a:b] 视图（fp32，完整，置零）<br/>主参数分片 ← weight 的视图[本 rank 段].clone().float()（fp32，1/N_d） | _ParamAndGradBuffer.__init__<br/>DistributedOptimizer._build_model_and_main_param_groups |
| step i 前向 pre-hook | 等 weight 所在 bucket 的 all-gather 完成（第一个 bucket 在这里当场发出，其余由前一个 bucket 等完时接力发出） | DDP._make_forward_pre_hook → finish_param_sync |
| 前向 / 反向 × m 次 | GEMM 读 weight（bf16，完整，全程不释放）<br/>每次反向：dW 累加进 main_grad（fp32）；param.grad 立即丢弃 | LinearWithGradAccumulationAndAsyncCommunication / _make_backward_post_hook |
| 最后一个 micro-batch | bucket 内梯度全部就位 → reduce-scatter grad_data<br/>本 rank 得到 grad_data[本 rank 段] 的归约结果 | _ParamAndGradBucketGroup.start_grad_sync（异步） |
| finalize_model_grads | embedding 等跨 PP / 非 TP 参数的额外 all-reduce | distributed/finalize_model_grads.py |
| optimizer.step | grad_data[本 rank 段] → 主参数分片.grad<br/>Adam 更新主参数分片、m、v（全部 fp32，1/N_d）<br/>主参数分片 → param_data[本 rank 段]（转 bf16）<br/>不发 all-gather，留给 step i+1 的前向 | _copy_model_grads_to_main_grads<br/>_copy_main_params_to_model_params<br/>step_with_ready_grads（should_sync_params 为 False） |
| step i+1 前向 pre-hook | 发出并等 all-gather → weight 又是完整、更新后的 bf16 | finish_param_sync |

Table: 一个 bf16 参数的一生：Megatron

下图把同一个 step 按计算、通信、常驻状态三条泳道排开，看两次通信分别和谁重叠：

![一个 bf16 参数的计算、通信和常驻状态三条泳道](/img/in-post/megatron-f3-step-swimlane.svg)

按《并行策略全景》的口径，一次归约加一次 all-gather 是 $$2N_{\text{local}}$$ 个元素；折成字节是 fp32 的 4 加 bf16 的 2，每参数 6 字节。这个数不随 micro-batch 数增加，因为完整的参数和梯度一直在卡上：Megatron 用常驻显存换来了最少的通信次数。

### 3. 训练循环怎样把它们接起来

`megatron/training/training.py` 是入口。`pretrain()` 建好模型和优化器，`train()` 循环，每轮调一次 `train_step()`：

```text title="pretrain → train → train_step 的骨架"
pretrain()
  initialize_megatron()                       解析参数、init_process_group、parallel_state.initialize_model_parallel()
  setup_model_and_optimizer()
    get_model(model_provider_func)            每个 virtual stage 一个 model chunk；wrap_model_chunks_with_ddp() 套 DistributedDataParallel
    get_megatron_optimizer()                  → DistributedOptimizer / Float16OptimizerWithFloat16Params，多个则 ChainedOptimizer
    get_optimizer_param_scheduler()
  build_train_valid_test_data_iterators()
  train()
    config.no_sync_func / grad_sync_func / param_sync_func ← model_chunk.no_sync / start_grad_sync / start_param_sync
    config.finalize_model_grads_func ← finalize_model_grads
    forward_backward_func = get_forward_backward_func()      按 PP、VP 大小选三个调度函数之一
    while iteration < train_iters:
      train_step()
        model_chunk.zero_grad_buffer(); optimizer.zero_grad()        清 grad_data 与主参数分片的 .grad
        forward_backward_func(forward_step_func, data_iterator, model, num_microbatches, seq_length, micro_batch_size, ...)
        optimizer.step()                                             → update_successful, grad_norm, num_zeros_in_grad
        opt_param_scheduler.step(increment=global_batch)
      training_log()                                                 loss、lr、grad_norm、timers、mem-*（log_memory_to_tensorboard）
      post_training_step_callbacks() / checkpoint_and_decide_exit()
```

调度函数在 `schedules.py` 里，它不 import DDP。两边靠 `train()` 挂在 `config` 上的四个回调联系：

- `no_sync_func`：进入「只累加、不归约」的状态。
- `grad_sync_func`：开始归约。
- `param_sync_func`：开始 all-gather 参数。
- `finalize_model_grads_func`：等归约做完。

所以 `schedules.py` 在没有 DDP 的场合（推理、测试）也能用。按时间顺序看，两处异步是这样穿插的：

```mermaid
%% 图：Megatron train_step 的两处异步：reduce-scatter 在最后一个 micro-batch 的反向里发出，all-gather 在前向 pre-hook 里发出、逐 bucket 接力
sequenceDiagram
    participant TS as train_step
    participant DOPT as DistributedOptimizer
    participant SCH as forward_backward_func
    participant DDP as DDP / BucketGroup
    participant NC as DP 组集合通信
    TS->>TS: model_chunk.zero_grad_buffer()
    TS->>DOPT: zero_grad()
    TS->>SCH: forward_backward_func(...)
    loop m 个 micro-batch
        SCH->>DDP: no_sync_func()（非最后一个时只累加）
        SCH->>DDP: forward pre-hook: finish_param_sync()
        DDP-)NC: 本 bucket 未发则当场发 all-gather（第一个 module 的 bucket）
        DDP-->>NC: 等本 bucket 的 all-gather，再异步发下一个 bucket 的
        SCH->>SCH: forward_step / backward_step
        SCH->>DDP: backward post-hook: main_grad += grad, register_grad_ready()
    end
    Note over SCH,NC: 最后一个 micro-batch，bucket group 内梯度全部就位
    DDP-)NC: reduce-scatter grad_data（异步，与剩余反向重叠）
    SCH->>DDP: finalize_model_grads_func: finish_grad_sync()
    DDP-->>NC: 等 reduce-scatter 完成
    SCH->>NC: finalize_model_grads: embedding 等跨组 all-reduce
    TS->>DOPT: step()
    DOPT->>DOPT: grad_data[本 rank 段] 拷入主参数.grad, Adam 更新, 拷回 param_data
    Note over DOPT,NC: step_with_ready_grads：overlap_param_gather 下不发 all-gather，留给下一 step 的前向 pre-hook
```

> [!NOTE] 两处容易忽略的代码
>
> - `train_step()` 的前后向外面包着 `rerun_state_machine.should_run_forward_backward()` 的循环，正常情况只跑一次。它是重跑机制的入口，见 [《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html)。
> - `training_log()` 写的显存来自 `torch.cuda.memory_stats()`，与第十章提到的 `probe_memory.py` 读的是同一组键。

## 八、1F1B：三段循环

### 1. 谁在什么时候算

PP = 2、8 个 micro-batch 时，stage 0 先做一个前向，再交替做前向和反向，最后补一个反向；stage 1 一直交替。灰色的格子是空等：

![PP=2、8 个 micro-batch 的 1F1B 全局时间轴](/img/in-post/megatron-f4-1f1b-schedule.svg)

为什么这样排能省显存、气泡率是多少，《并行策略全景》的[「流水线并行」](/parallelism-strategies-which-state-to-shard.html#五流水线并行)一节讲过。这里看它怎样写成代码。

### 2. 三段循环

`forward_backward_pipelining_without_interleaving()` 是一个几百行的函数，三段循环就是 1F1B 的三个阶段：

```text title="Megatron 过程式 1F1B：三段循环"
num_warmup_microbatches = min(total_stages - current_stage - 1, num_microbatches)     stage i 预热 p - i - 1 个
num_microbatches_remaining = num_microbatches - num_warmup_microbatches

warmup:   for i in range(num_warmup_microbatches):
            input  = p2p_communicator.recv_forward(shapes)
            output = forward_step(...)
            p2p_communicator.send_forward(output)
            input_tensors.append(input); output_tensors.append(output); deallocate_output_tensor(output)
steady:   input = recv_forward()                                            先收一个
          for i in range(num_microbatches_remaining):
            output = forward_step(input)
            output_grad = p2p_communicator.send_forward_recv_backward(output)     发前向、收反向合成一次通信
            input_tensors.append(input); output_tensors.append(output); deallocate_output_tensor(output)
            input, output = input_tensors.pop(0), output_tensors.pop(0)                先进先出：取最早的一组做反向
            input_grad = backward_step(input, output, output_grad)
            input = p2p_communicator.send_backward_recv_forward(input_grad)        发反向、收前向合成一次通信
cooldown: for i in range(num_warmup_microbatches):
            output_grad = recv_backward(); input_grad = backward_step(...); send_backward(input_grad)
```

**说明**：

- **warmup**：离末尾越远的 stage 预热越多，stage $$i$$ 先做 $$p-i-1$$ 个前向。
- **steady**：每轮一个前向、一个反向。两个列表是先进先出的队列，反向取的是最早做完前向的那个 micro-batch，所以在途的激活数不会超过预热的个数加 1。
- **cooldown**：把预热时欠下的反向补完。

稳态里每轮要发一个激活、收一个梯度。代码不是调两次通信，而是 `send_forward_recv_backward()` 一次完成：`P2PCommunicator._communicate()` 把发和收打包成一次 `batch_isend_irecv`。两个方向同时传，也避免了两边都在等对方先发的死锁。

> [!NOTE] 激活发出去之后还要留着吗
>
> 下游 stage 收到之后，本地只需要在反向时接住梯度，数据本身用不上了。打开 `deallocate_pipeline_outputs`（默认关闭）后，`deallocate_output_tensor()` 会释放它的存储，只留一个空壳挂在 autograd 图上；反向改用 `custom_backward()`，它绕过 PyTorch 对形状的检查，空壳才能当反向的起点。

### 3. 归约落在哪段气泡里

两个 stage 打开梯度归约的时机不同：

- **stage 0**：最后一个反向之前打开，归约与这个反向重叠。
- **后面的 stage**：整个 cooldown 都不归约，做完才调 `grad_sync_func`。这时前面的 stage 还在做最后几个反向，自己本来就要空等，归约正好放进这段气泡。

这也解释了第五章的一条规则：只有第一个 stage 才分桶，后面的 stage 反正是整段一次发。

## 九、Megatron-FSDP：把参数也切开

### 1. 什么时候该用

DDP 加分布式优化器只切优化器状态，完整的 bf16 参数和 fp32 梯度每张卡都要放，每参数 6 字节省不掉，加多少卡都一样。模型大到这 6 字节放不下时，传统的办法是加 TP 或 PP；另一个办法是把参数和梯度也按 DP 切开，也就是 ZeRO-3 / FSDP。

| | DDP + 分布式优化器 | Megatron-FSDP v2 |
|---|---|---|
| 每参数常驻（$$N_d$$ = 8） | 2 + 4 + 12/8 = 7.5 字节 | (4 + 2 + 2 + 8)/8 = 2 字节 |
| 每个 step 每参数通信 | 4 + 2 = 6 字节 | 每个 micro-batch 2 + 2 + 2 = 6 字节，共 6m |

Table: 只切优化器状态与全切开的对比

所以：显存放得下、梯度累积次数多，继续用分布式优化器；放不下、又不想承受 TP 的 NVLink 限制或 PP 的气泡，才换 FSDP。

### 2. 三条路径

0.21.0 里能把参数切开的路径有三条。官方的方向是收敛到 v2，但它还没有稳定，默认版本仍是 v1：

| | Megatron-FSDP v1 | Megatron-FSDP v2 | PyTorch FSDP2 后端 |
|---|---|---|---|
| 打开方式 | `--use-megatron-fsdp` | 再加 `--megatron-fsdp-version 2` | `--use-torch-fsdp2` |
| 现状 | 默认版本，已进入维护模式，计划弃用 | 主线，代码在 `experimental/` 目录 | 没有积极维护，计划弃用 |
| 优化器 | 必须走 `DistributedOptimizer`（没写会自动打开） | 不能开 `--use-distributed-optimizer` | 不用 `DistributedOptimizer` |
| checkpoint 格式 | `fsdp_dtensor` | `fsdp_dtensor` | `torch_dist` 或 `torch_dcp` |
| TP | 可以 | 只能是 1 | 可以 |
| PP、EP | 可以 | 可以 | 都不支持 |
| 梯度累积融合 | 可以，要 TransformerEngine 支持 | 不支持 | 不支持 |

Table: Megatron Core 0.21.0 的三条 FSDP 路径

- **v1** 沿用 buffer 的思路，整个模型选一个 `ShardingStrategy`，更新仍由 `DistributedOptimizer` 完成。
- **v2** 的接口接近 PyTorch 的 `fully_shard`，每个 Transformer 层调用一次，下一节细看。
- **PyTorch 后端**直接调用 `fully_shard`。除了表里的限制，还要求不绑定 embedding 与输出层、不用 fp16。

选的时候先看 TP：要和 TP 一起用，走 v1，或仍用分布式优化器；不用 TP，又需要 Muon 或 MXFP8 参数分片，可以试 v2，并留意接口还会变。

> [!NOTE] 一个环境变量的冲突
>
> 三条路径都要求 `CUDA_DEVICE_MAX_CONNECTIONS` 不等于 1，all-gather、reduce-scatter 才能与计算并行提交。第四章的 TP 重叠却希望它等于 1。在 Hopper 及更早的 GPU 上同时开，Megatron 会打印警告；Blackwell 起没有这个冲突。

### 3. v2 的三段内存

v2 对每种状态各写一个 placement，ZeRO 的四级就成了四种组合：

| `--data-parallel-sharding-strategy` | 参数 | 梯度 | 优化器状态 |
|---|---|---|---|
| `no_shard`（DDP） | `Replicate()` | `Partial("avg")` | `Replicate()` |
| `optim`（ZeRO-1） | `Replicate()` | `Partial("avg")` | `Shard(0)` |
| `optim_grads`（ZeRO-2） | `Replicate()` | `Shard(0)` | `Shard(0)` |
| `optim_grads_params`（ZeRO-3） | `Shard(0)` | `Shard(0)` | `Shard(0)` |

Table: v2 把 ZeRO 四级写成三种状态的 placement

`Partial("avg")` 的意思是每张卡只有自己那份梯度，还没有求平均。数据并行分两层（组内分片、组间复制）时，每层各写一个 placement，混合分片不需要另写一条代码路径。

每次 `fully_shard` 会给这个 module 的参数建三段 `DBuffer`。`DBuffer` 是一段连续内存，里面依次放着这一组参数，切点只落在行与行之间，所以既能整块通信，又能按参数取出 DTensor。下图是 ZeRO-3 下这三段内存在一个 step 里的变化：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Megatron-FSDP v2 一个 FSDP 单元的三段常驻内存与两份临时内存
flowchart TB
    subgraph KEEP["常驻：每张卡只有 1/N_d"]
        direction TB
        MW["<b>main_weight</b><br/>• fp32，优化器更新的就是它<br/>• 每参数 4 / N_d 字节"]
        CW["<b>model_weight</b><br/>• bf16，计算用的那一份<br/>• 每参数 2 / N_d 字节"]
        MG["<b>main_grad</b><br/>• 默认与参数同为 bf16<br/>• 每参数 2 / N_d 字节"]
    end
    subgraph TEMP["临时：只在这一层计算期间存在"]
        direction TB
        FP["<b>完整的 bf16 参数</b><br/>• 前向、反向各取回一次<br/>• 这一层算完就释放"]
        FG["<b>完整的 bf16 梯度</b><br/>• autograd 写出<br/>• 归约后就释放"]
    end
    MW -->|"① step 后转成 bf16"| CW
    CW -->|"② pre-hook：all-gather"| FP
    FP -->|"③ 前向、反向计算"| FG
    FG -->|"④ reduce-scatter"| MG
    MG -->|"⑤ optimizer.step()"| MW
    classDef keep fill:#e3f2fd,stroke:#1565c0
    classDef temp fill:#fff3e0,stroke:#b45309
    class MW,CW,MG keep
    class FP,FG temp
```

**说明**：

- 每参数常驻 $$(4 + 2 + 2 + 8)/N_d = 16/N_d$$ 字节，多出来的 8 是 Adam 的两个 fp32 状态。
- 计算用的 bf16 参数与 fp32 主参数各存一份分片，这一点和 DeepSpeed 相同；torchtitan 只存 fp32 的一份。
- 每个 micro-batch 都要取回两次参数、归约一次梯度。`no_sync()` 只推迟组间复制那一层的归约，组内的不推迟，所以 $$m$$ 个 micro-batch 就是 $$m$$ 遍。

- 切点按行落（不会像第六章那样落在一行中间），是 DTensor 能描述的最小单位；MXFP8 按 32 行一块量化，切点也跟着按 32 行对齐。Muon 要在完整矩阵上做正交化，v2 另有 `TensorAtomic`，把一个参数整块留在一张卡上。

## 十、本文小结

1. **两段连续内存**：参数和梯度各在一段 buffer 里，每个参数只是视图。通信对着整段发，不用拷贝。
2. **bucket 收齐才归约**：只在最后一个 micro-batch 归约一遍，藏在反向里；all-gather 推到下一个 step 的前向里接力。
3. **按区间切优化器状态**：切点可以落在参数中间，每张卡只有自己那一段 fp32 主参数和 $$m$$、$$v$$。
4. **常驻换次数**：每参数 $$2 + 4 + 12/N_d$$ 字节常驻，换来每个 step 只有 6 字节 / 参数的 DP 通信，与 micro-batch 数无关。
5. **6 字节省不掉时**，用 TP / PP 切模型，或者换 Megatron-FSDP 把参数也切开。

下一篇 [《DeepSpeed》](/deepspeed-architecture-and-source-guide.html)用同一个小模型，看把参数也切开之后，参数什么时候取回、什么时候释放。

本篇涉及的源码位置（Megatron Core 0.21.0）：

| 路径 | 内容 | 本文 |
|---|---|---|
| `megatron/core/parallel_state.py` | `initialize_model_parallel()`（`order`、`num_distributed_optimizer_instances`、`create_gloo_process_groups`）<br/>`RankGenerator`、`generate_masked_orthogonal_rank_groups()` | 第三章 |
| `megatron/core/process_groups_config.py`、`hyper_comm_grid.py` | `ProcessGroupCollection`、`HyperCommGrid`：显式传递的进程组 | 第三章 |
| `megatron/core/model_parallel_config.py` | `ModelParallelConfig`：各并行度、`sequence_parallel`、四个回调、`deallocate_pipeline_outputs` | 第七章 |
| `megatron/core/tensor_parallel/layers.py` | `ColumnParallelLinear`、`RowParallelLinear`、`VocabParallelEmbedding`<br/>`LinearWithGradAccumulationAndAsyncCommunication`<br/>`set_tensor_model_parallel_attributes()`、`param_is_not_tensor_parallel_duplicate()` | 第四章 |
| `megatron/core/tensor_parallel/mappings.py` | `_CopyToModelParallelRegion` 等成对的通信<br/>`all_to_all_sp2hp()` / `all_to_all_hp2sp()`（Ulysses 式） | 第四章 |
| `megatron/core/distributed/distributed_data_parallel.py`、`distributed_data_parallel_config.py` | `DistributedDataParallel`：`_make_forward_pre_hook()`、`_make_backward_post_hook()`、`no_sync()`、`start_grad_sync()` / `finish_grad_sync()`、`start_param_sync()`、`zero_grad_buffer()`<br/>`DistributedDataParallelConfig`：两个 `overlap_*`、`bucket_size`、`grad_reduce_in_fp32` | 第五章 |
| `megatron/core/distributed/param_and_grad_buffer.py`、`finalize_model_grads.py` | `_ParamAndGradBuffer`、`_ParamAndGradBucket`、`_ParamAndGradBucketGroup`、`shard_buffer()`、`group_params_for_buffers()`<br/>`finalize_model_grads()` | 第五章 |
| `megatron/core/optimizer/distrib_optimizer.py`、`optimizer.py` | `DistributedOptimizer`：`_build_gbuf_range_map()`、`_build_model_gbuf_param_range_map()`、`_build_model_and_main_param_groups()`、`_copy_model_grads_to_main_grads()`、`_copy_main_params_to_model_params()`、`step_with_ready_grads()`<br/>`MixedPrecisionOptimizer`、`Float16OptimizerWithFloat16Params`、`ChainedOptimizer` | 第六章 |
| `megatron/core/pipeline_parallel/schedules.py`、`p2p_communication.py` | `get_forward_backward_func()`、`forward_backward_no_pipelining()`、`forward_backward_pipelining_without_interleaving()`、`forward_backward_pipelining_with_interleaving()`<br/>`deallocate_output_tensor()`、`custom_backward()`<br/>`P2PCommunicator` | 第八章 |
| `megatron/core/distributed/fsdp/` | `mcore_fsdp_adapter.py` 的工厂函数 `FullyShardedDataParallel()`<br/>`mcore_adapter_v1.py`、`mcore_adapter_v2.py`<br/>`src/megatron_fsdp/fully_shard.py` 的 `ShardingStrategy`、`fully_shard_model()`、`fully_shard_optimizer()`<br/>`megatron_fsdp.py` 的 `MegatronFSDP`<br/>`uneven_dtensor.py` | 第九章 |
| `megatron/core/distributed/torch_fully_sharded_data_parallel.py` | PyTorch FSDP2 后端 | 第九章 |
| `megatron/training/training.py`、`arguments.py`、`config/common_config.py` | `pretrain()`、`setup_model_and_optimizer()`、`wrap_model_chunks_with_ddp()`、`train()`、`train_step()`、`training_log()`<br/>`validate_args()`：`accumulate_allreduce_grads_in_fp32` 的默认值 | 第三、七章 |

Table: 本篇涉及的源码位置

配套代码在 [`ai-learning-labs/large-scale-training/`](https://github.com/arganzheng/ai-learning-labs/tree/main/large-scale-training)：`03_06_one_param.py` 打印第七章小模型的每一步，并核对三个框架得到同样的新参数，是单进程模拟，不需要 GPU；`03_megatron_toys.py` 用两个 CPU 进程真的跑一遍 reduce-scatter 和 all-gather，并生成 rank 列表与 1F1B 次序。

## 十一、自测

1. Megatron 的分布式优化器每 step 做哪两次通信？哪一次能重叠、与什么重叠？

   <details markdown="1"><summary>答案</summary>

   反向时 bucket 满了 reduce-scatter 梯度（与后续层的反向重叠）；更新过的 bf16 参数再 all-gather 回 buffer：开 `--overlap-param-gather`（本篇配置）时由下一 step 的前向 pre-hook 发起，与前向重叠；不开时在 `step()` 里同步完成。合计 $$2N$$ 个元素，按 fp32 梯度、bf16 参数是 6 字节 / 参数。

   </details>

2. `_ParamAndGradBuffer` 里的 `param_data` 与 `grad_data` 是什么关系？为什么参数要按反向顺序排进 buffer？

   <details markdown="1"><summary>答案</summary>

   两段独立内存；每个参数的 `.data` 是 `param_data` 的视图、`main_grad` 是同偏移 `grad_data` 的视图。按反向顺序排（后面的层在前面），反向传播时梯度从 buffer 头部依次就位，bucket 能尽早凑满发起 reduce-scatter。

   </details>

3. 小模型的 buffer 是 `c`、`B`、`A` 加 1 个补位，共 24 个数，DP = 2。`A` 的 12 个元素各归谁？为什么可以把一个参数分给两张卡更新？

   <details markdown="1"><summary>答案</summary>

   切点在第 12 个数，`A` 从第 11 个数开始，所以 `A[0]` 归卡 0，`A[1:12]` 归卡 1。Adam 对每个元素单独计算，不需要完整的矩阵；分片单位是 buffer 的区间，不是参数。

   </details>

4. 第七章的图里，`step()` 之后卡 1 上的 `A[0]` 是 0.5，卡 0 上是 0.498。什么时候变得一致？如果不一致就开始前向会怎样？

   <details markdown="1"><summary>答案</summary>

   下一个 step 的前向 pre-hook 对这个 bucket 做 all-gather 之后（开 `--overlap-param-gather` 时；不开则在 `step()` 末尾）。不补齐就前向，两个副本用的是不同的参数，算出来的梯度不再是同一个模型的梯度。

   </details>

5. `RankGenerator` 的 `order="tp-cp-ep-dp-pp"` 是什么意思？rank 3 在 8 卡配置里属于哪三个组？

   <details markdown="1"><summary>答案</summary>

   写在前面的维度变化最快：TP 组是相邻的卡，PP 组隔得最远。TP 的通信躲不开，要走 NVLink；PP 通信最少，可以放最远。rank 3 的坐标是 tp = 1、dp = 1、pp = 0，属于 TP `[2, 3]`、DP `[1, 3]`、PP `[3, 7]`。

   </details>

6. 一个任务 DP = 8、每个 step 有 8 个 micro-batch。从分布式优化器换成 Megatron-FSDP v2，每参数常驻和每个 step 的 DP 通信各变成多少？

   <details markdown="1"><summary>答案</summary>

   常驻从 2 + 4 + 12/8 = 7.5 字节降到 16/8 = 2 字节。通信从 6 字节涨到 6 × 8 = 48 字节，因为 v2 每个 micro-batch 都要取回两次参数、归约一次梯度。

   </details>

[^q0]: bf16 参数在每张卡上常驻完整的一份，是 `param_data` 这段连续内存里的视图，从不释放。梯度加进 fp32 的 `main_grad`，在最后一个 micro-batch 里逐 bucket 做 reduce-scatter。fp32 主参数按 buffer 的区间切成 $$1/N_d$$，每张卡只存、只更新自己那一段。更新后的 bf16 参数在下一个 step 的前向里 all-gather 补齐（开 `--overlap-param-gather` 时；不开则在 `step()` 里同步做完）。整条链见[第七章](#七一个参数的一生与-train_step)。
