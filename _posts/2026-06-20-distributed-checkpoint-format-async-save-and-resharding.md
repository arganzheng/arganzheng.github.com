---
layout: post
series: large-scale-training
title: "大规模训练工程（09）：分布式 checkpoint——格式、异步保存与重分片恢复"
subtitle: "Distributed Checkpoint: Format, Async Save and Resharding"
tags: [PyTorch, Megatron, DeepSpeed, torchtitan, Checkpoint, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-06-20
---

> **更新 @2026-12-29**：源码升到 PyTorch 2.13.0 → 2.16.0、Megatron Core 0.18.0 → 0.21.0（异步保存用 NVRx 0.7.1）、DeepSpeed 0.19.2 → 0.20.4、torchtitan v0.3.0 → v0.5.0。变了的结论：Megatron 不再写 `common.pt`，异步保存只剩 NVRx 的常驻 worker；DCP 元数据多了 `strides`，PyTorch 2.14 及更早版本读不了新 checkpoint；DeepSpeed 删掉了 Nebula 引擎；torchtitan 换 DP 度时数据加载器状态不能直接恢复。

[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html)之后，配置定了，MFU 到了预期，任务开始按一个月的日程往前跑。这时要解决的第一个可靠性问题是：**几个 TB 的训练状态怎样写到磁盘上，多久写一次，写的时候训练要不要停**。

Llama 3 论文（Dubey et al. 2024）给了一组数字：16K 张 H100，54 天预训练，419 次意外中断，平均约三小时一次。每次中断，任务都从上一个 checkpoint 重来，之后算的全部作废。存得越勤，作废的越少；但每存一次，训练都要停一下。

所以 checkpoint 有两个指标：

- **保存时训练停多久**：它决定能存多勤。靠分片写和异步保存来缩短。
- **恢复时有多灵活**：故障后卡数变了、并行配置变了，还能不能加载。靠把每一块在完整张量里的位置写进元数据来解决。

本篇的核心问题：

> **一个 405B 模型、6 TB 状态的 checkpoint，同步写要停训练多久？[^q0] 异步写代价是什么？[^q1] 故障后剩 15 个节点而不是 16 个，能不能直接加载？[^q2]**

带宽都取公开标称值：每 GPU 一张 400 Gb/s 网卡，单向 50 GB/s；PCIe 5.0 x16 单向约 64 GB/s。并行文件系统（PFS）的聚合带宽随集群而异，文中的时间是按带宽算的账，不是某台集群的实测。GB、TB 都是十进制字节。源码以 PyTorch 2.16.0、Megatron Core 0.21.0、NVRx（nvidia-resiliency-ext）0.7.1、DeepSpeed 0.20.4、torchtitan v0.5.0 为准。

## 一、总览

### 1. 从保存到加载

保存和加载各是一条流水线，在磁盘上的同一个目录里汇合：

![保存与加载的两条流水线](/img/in-post/distributed-checkpoint-save-load-pipelines.svg)

**说明**：

- **磁盘上存的是完整张量的一组分片**，不是某个 rank 的内存映像。所以加载时的切法可以和保存时不同。
- **`.metadata` 最后写**。它记着每个张量的全局形状、每一块在哪个文件；它出现，就表示这份 checkpoint 完整。
- **staging** 是把状态从显存拷到主机内存。异步保存时，训练只需要等这一步，写盘都在后台。

### 2. 本文的章节安排

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先算要存多少字节、停顿多长决定多久存一次，再把停顿一步步缩短，同时让存下来的文件能换卡数读回，最后看框架差别与存放
flowchart TB
    subgraph need["要存多少、多久存一次"]
        direction TB
        C2["<b>存什么（第二章）</b><br/>• 六样东西，缺一样就不是精确恢复<br/>• 每参数 14 字节，405B 是 5.7 TB<br/>• 优化器状态按参数名编址"]
        C3["<b>多久存一次（第三章）</b><br/>• 停顿 δ 由哪几段组成<br/>• 最优间隔 √(2δM)<br/>• 什么条件下同步保存就够"]
        C2 -->|"字节数除以带宽就是停顿"| C3
    end
    subgraph dcp["存下去、读回来、不停训练"]
        direction TB
        C4["<b>分片写（第四章）</b><br/>• 一个 rank 汇总要 19 分钟以上<br/>• 各写各的，11 秒"]
        C5["<b>DCP 怎样保存（第五章）</b><br/>• 四步：列计划、去重、写、提交<br/>• 24 个数的例子"]
        C6["<b>换了卡数怎样读回（第六章）</b><br/>• 本地区间与磁盘块求交集<br/>• 15 个节点能不能加载"]
        C7["<b>异步保存（第七章）</b><br/>• 训练只等 staging<br/>• 主机内存与四处代价"]
        C4 -->|"几千个 rank 各写一块，要有人协调"| C5
        C5 -->|"块带着全局位置，换个切法也能拼"| C6
        C6 -->|"格式定了，再把写盘挪到后台"| C7
    end
    C8["<b>三个框架的差别（第八章）</b><br/>• Megatron、DeepSpeed、torchtitan<br/>• 优化器状态的磁盘格式"]
    C9["<b>存放、保留、校验（第九章）</b><br/>• 本地盘与邻居副本<br/>• 留几份、怎样确认没坏"]
    C3 -->|"停顿太长，先缩短它"| C4
    C7 -->|"同一套机制在框架里的样子"| C8
    C8 -->|"能存能读之后，放在哪、留多久"| C9
    classDef what fill:#fdecea,stroke:#c62828;
    classDef dcpc fill:#e3f2fd,stroke:#1565c0;
    classDef fw fill:#e8f5e9,stroke:#2e7d32;
    classDef ops fill:#fff3e0,stroke:#ef6c00;
    class C2,C3 what;
    class C4,C5,C6,C7 dcpc;
    class C8 fw;
    class C9 ops;
```

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 存什么 | 六样东西<br/>哪些不用存、多少字节<br/>丢了 m、v 会怎样<br/>优化器状态按什么名字存 |
| 三 | 多久存一次 | 停顿 δ 的组成<br/>Young 公式的推导<br/>16K 卡与 1024 卡的间隔表<br/>同步够用的条件 |
| 四 | 分片写 | rank 0 汇总的三个瓶颈<br/>每卡写多少<br/>三框架的目录 |
| 五 | DCP 怎样保存 | 四步<br/>一个张量从显存到 `.metadata`<br/>去重与提交标记<br/>各对象活多久 |
| 六 | 换了卡数怎样读回 | 求交集<br/>能与不能的边界<br/>15 个节点 |
| 七 | 异步保存 | 三段时间线<br/>数据在哪几块内存里<br/>线程还是进程<br/>四处代价 |
| 八 | 三个框架的差别 | 对照表<br/>Megatron、DeepSpeed、torchtitan 各一节 |
| 九 | 存放、保留、校验 | 两级存储与邻居副本<br/>保留策略<br/>fsync 与版本兼容 |
| 十 | 小结 | 要点、源码位置、配套代码 |
| 十一 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、存什么

### 1. 精确恢复需要的六样东西

「精确恢复」指从 checkpoint 重启后，之后每一步的 loss 和不中断的那次训练相同（同一硬件、确定性 kernel 下逐位相同，否则在数值噪声内）。下面六样东西缺一不可：

| 内容 | 每参数字节 | 为什么必需 | 缺了会怎样 |
|---|---|---|---|
| 模型参数 | 2（bf16）或 4 | 前向的输入 | 没有模型 |
| 优化器状态 + fp32 主参数 | 8（Adam m, v）+ 4 | Adam 的更新量 = lr · m / (sqrt(v) + ε)，m、v 是历史梯度的指数平均<br/>fp32 主参数是 bf16 参数无法表示的小更新的累积处 | 从零开始的 m、v 会让前几百步的更新量偏大，loss 明显上翘<br/>bf16 参数上直接累加小更新会被舍掉，训练"停滞" |
| 学习率调度器 | —（几个标量） | 当前 lr、warmup 进度、衰减阶段 | lr 先掉到接近 0，再按 warmup 爬回峰值；续训点已经衰减过的话，峰值比当时该用的 lr 大，等于一次大 lr 冲击 |
| 数据加载器位置 | —（几 KB 到 MB） | 下一个要读的 sample 是谁<br/>shuffle 的 epoch 与 offset | 重复看一遍已训过的数据（过拟合）或跳过一段（欠训练），且不可复现 |
| RNG 状态 | —（每 rank 几 KB） | dropout mask、数据 shuffle、MoE 的随机路由<br/>Megatron 还有 TP 组内的 CUDA RNG tracker | loss 曲线在重启处出现一个小台阶<br/>跨 TP 的 dropout 不一致会直接算错 |
| 迭代计数与累计量 | —（几个标量） | step、已见 token 数、累计 FLOP<br/>决定调度器与数据位置的重建 | 退出条件错<br/>日志与曲线断裂 |

Table: 精确恢复必需的六类内容

前两行占了几乎全部字节。后四行很小，但缺了任何一样，都只能算「从一个不错的初始化重新开始」。

> [!NOTE] 第七样：训练配置
> Megatron 把整个 `args` 存进 checkpoint，加载时用 `check_checkpoint_args()` 比对关键字段，`--use-checkpoint-args` 还能直接用里面的模型结构参数覆盖命令行。不存配置，三个月后就没人知道这份 checkpoint 是用什么 `--num-layers` 训的。

### 2. 哪些不用存

[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)把一张卡上的东西分成[四种状态](/training-state-anatomy-memory-and-mfu.html#1-四种状态与一张卡)。要存的恰好是其中两种常驻的：

![checkpoint 要存什么：四种状态里的两种常驻状态 + 几样小东西](/img/in-post/distributed-checkpoint-what-to-save.svg)

- **参数和优化器状态是常驻的**，跨 step 存活，丢了就回不来，必须存。
- **激活和梯度是瞬态的**，每个 step 从零产生，step 结束前就被消费掉。checkpoint 发生在两个 step 之间，这时梯度已经清零、激活已经释放，重启后第一步的前向、反向会重新算出来，所以不存。

### 3. 一共多少字节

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

FSDP2 路径少 2 字节，因为它的参数本身就是 fp32，bf16 是前向时临时转出来的。

**总字节数与并行配置无关**。TP、PP、DP 决定每个张量切成几块、放在哪张卡；去掉 DP 副本之间的重复之后，要写的字节不变。下面算停顿时，分子就是这 5.7 TB。

### 4. 丢了 m、v 会怎样

参数和 fp32 主参数丢了，模型就没了，这容易理解。m、v 为什么也不能省？

Adam 的更新量是 $$\text{lr} \cdot \hat{m} / (\sqrt{\hat{v}} + \epsilon)$$，$$\hat{m}$$、$$\hat{v}$$ 是做过偏差修正的 m、v。如果重启时 m、v 和步数都从零开始，第一步的偏差修正会得到 $$\hat{m} = g$$、$$\hat{v} = g^2$$，比值 $$\hat{m}/\sqrt{\hat{v}} = \pm 1$$：**每个参数都按满 lr 走一步**。

正常训练时这个比值看的是梯度的方向稳不稳定，和梯度大小无关。用两个参数算一遍（$$\beta_1 = 0.9$$、$$\beta_2 = 0.999$$，忽略 $$\epsilon$$）：

| 参数 | 历史梯度 | 跑稳之后的 m̂ / √v̂ | 重置后第一步的 m̂ / √v̂ |
|---|---|---:|---:|
| A | 每步都是 0.001 | 0.001 / 0.001 = 1 | 1 |
| B | +1、−1 交替 | ±0.053 / 1 ≈ ±0.05 | ±1 |

Table: 重置 m、v 对两种参数的影响

- A 的梯度虽小但方向一致，本来就按满 lr 走，重置没有影响。
- B 的梯度正负来回，m 里互相抵消，更新量只有 0.05 倍 lr。重置后没有历史可抵消，一下变成 1 倍，大了约 19 倍。

训练后期多数参数像 B。所以丢了 m、v，loss 会明显上翘，要等它们重新积累起来才恢复。

### 5. 优化器状态按什么名字存

参数的名字是 FQN（fully qualified name，模块路径加参数名，如 `layers.3.attention.wq.weight`），全局唯一。优化器状态的名字却是**下标**：`state[0]`、`state[1]`……下标只在一个进程的一个 optimizer 对象里有意义。

**例子**：PP = 2，8 层模型，rank 0 持有第 0–3 层，rank 1 持有第 4–7 层。

![优化器状态为什么要按 FQN 重新编址](/img/in-post/distributed-checkpoint-optimizer-fqn.svg)

- 两个 rank 的 `optimizer.state_dict()` 里都有 `state[0]`，rank 0 的指第 0 层的 `wq.weight`，rank 1 的指第 4 层的。直接合并，两份 `state[0]` 会互相覆盖。
- 就算不合并、各存各的，换一种 PP 切法（比如改成 4 个 stage）之后，`state[0]` 又指向别的参数了，旧文件没法对上。
- 按 FQN 编址之后，key 变成 `state["layers.4.attention.wq.weight"]`，和 PP 怎么切、这个参数在哪个 rank 上都无关。

所以三个框架存盘前都要把优化器状态**改成按参数名编址**。磁盘上的说法必须是「参数 X 的 m 的第几块」，不能是「rank 7 的 optimizer 的第 12 个状态」。具体有三件事：

1. key 从下标换成 FQN。
2. 每个状态张量的形状和切法跟着对应的参数走。
3. 加载时优化器可能还没跑过一步，state 是空的，要先造出来才能往里装。

> [!NOTE] 三个框架分别由谁来做
> - PyTorch：`torch/distributed/checkpoint/state_dict.py` 的 `get_optimizer_state_dict()` 换 key，`set_optimizer_state_dict()` 换回来；state 为空时先调 `_init_optim_state()`。
> - torchtitan：`get_flat_optim_state_dict()`，把多个 optimizer（每个 PP stage 一个）的状态拍平成一个 FQN 键的 dict。
> - Megatron：`make_sharded_optimizer_tensor()`，给每个状态造一个与对应参数同样切法的 `ShardedTensor`。它的分布式优化器更复杂，见[第八章](#八三个框架的差别)。

> [!NOTE] Java 经验参照：按名字编址，而不是按顺序编址
>
> `state[0]`、`state[1]` 这种下标编址，和 Java 里 `Serializable` 的默认序列化是同一类问题：写出去的字节绑在类当时的字段布局上，改一次类结构（加字段、换顺序、拆类）旧数据就对不上——这也是后端最终都改成按名字编址（JSON 的字段名、protobuf 的字段号）的原因。`get_optimizer_state_dict()` 把 `state[0]` 换成 `state["layers.4.attention.wq.weight"]`，做的就是这件事。
>
> 失配在两处。一是光有名字不够：每个状态张量还得带上全局形状和这一块在全局张量里的坐标，读的时候才能把几段拼回一个完整张量——对象序列化没有这一层几何信息，所以 Java 侧"改成按字段名就兼容了"的经验在这里只覆盖一半。二是 protobuf 的字段号是人为钉死的稳定 ID，而 FQN 是模块路径，改一层 `nn.Module` 的名字它就变了，所以仍要有兼容逻辑兜着（`dist_ckpt_strictness`、`allow_partial_load`，以及 Megatron 处理旧 QKV 布局的 `fix_query_key_value_ordering()`）。

### 6. 三个框架的 state_dict 里有什么

六样东西都收进一个 dict，叫 `state_dict`，值是本 rank 持有的那一块。三个框架的 key 不同，内容一样：

| 内容 | Megatron | torchtitan | DeepSpeed |
|---|---|---|---|
| 模型参数 | `model`（或 `model0`、`model1`…） | `model` | 模型 |
| 优化器状态 + fp32 主参数 | `optimizer` | `optimizer` | 优化器（ZeRO 时按 DP rank 另存文件） |
| 学习率调度器 | `opt_param_scheduler` | `lr_scheduler` | lr scheduler |
| 数据加载器位置 | 单独文件（`maybe_save_dataloader_state()`） | `dataloader` | 用户放进 `client_state` |
| RNG 状态 | `rng_state`（按 PP/TP/DP 位置分片） | 没有单独一项 | 用户放进 `client_state` |
| 迭代计数与累计量 | `iteration`、`num_floating_point_operations_so_far` | `train_state`（`step`、`ntokens_seen`） | `global_steps`、`skipped_steps` |
| 训练配置 | `args`、`checkpoint_version` | 没有单独一项 | `ds_config` |

Table: 三框架 state_dict 的 key 对照

**说明**：

- DeepSpeed 把数据位置和 RNG 交给用户，要自己放进 `client_state`。
- Megatron 的 RNG 按 TP / PP / DP 位置各存一份。加载时 `(TP, PP)` 或总卡数变了，它就不恢复 RNG，只打印 `Job sharding has changed: RNG state will be ignored`。
- torchtitan 的 `dataloader` 里记着保存时的 DP 度，换 DP 度时不能直接恢复，[第六章](#六换了卡数怎样读回)会用到。

## 三、多久存一次

### 1. 停顿 δ 由哪几段组成

一次保存让训练停下的时间记作 **δ**。同步保存要把下面几段全部等完：

| 段 | 做什么 | 405B、16384 卡上多长 |
|---|---|---|
| 计划 | 所有 rank 商量谁写哪一块，是一次集合通信 | 随 rank 数和张量数增长，结构不变时可以缓存 |
| 拷贝 | 每卡把自己那份从显存拷到主机内存 | 每卡约 350 MB，25 GB/s 下约 14 ms |
| 写盘 | 所有 rank 一起写 5.7 TB | 5.7 TB ÷ 存储聚合带宽 |
| fsync 与提交 | 确认落盘，再写标记文件 | 取决于存储 |

Table: 同步保存的停顿由哪几段组成

写盘这段只看**聚合带宽**，也就是整个存储系统同时能收多少：

- 100 GB/s：57 s
- 500 GB/s：11 s
- 1 TB/s：6 s
- 2 TB/s：3 s（Llama 3 论文给的存储持续带宽就是 2 TB/s）

下文的同步 δ 只算写盘，不含计划和 fsync，所以是下限。

### 2. 存得太勤和太疏各亏在哪

再记 **M** 为集群的平均故障间隔（MTBF），**τ** 为两次保存之间的训练时间。例子取 $$\delta = 57$$ s、$$M = 3.05$$ h（10986 s，下面第 4 节说明怎么来的），试几个 τ：

| 间隔 τ | 存的开销 δ/τ | 重算的开销 τ/(2M) | 合计浪费 |
|---:|---:|---:|---:|
| 5 min（300 s） | 19.0% | 1.4% | 20.4% |
| 10 min（600 s） | 9.5% | 2.7% | 12.2% |
| 18.7 min（1119 s） | 5.1% | 5.1% | **10.2%** |
| 40 min（2400 s） | 2.4% | 10.9% | 13.3% |
| 80 min（4800 s） | 1.2% | 21.8% | 23.0% |

Table: δ = 57 s、M = 3.05 h 时几个保存间隔的两项开销

- 存得太勤，时间花在写上；存得太疏，时间花在重算上。
- 最低点恰好落在两列相等的那一行。

### 3. 最优间隔：Young 公式

把上表的两列写成式子。

- 每训练 τ 秒，花 δ 秒存一次，比例是 $$\delta/\tau$$。
- 平均每 M 秒坏一次。故障落在间隔里的哪一刻都有可能，平均丢掉半个间隔 $$\tau/2$$，比例是 $$\tau/(2M)$$。

$$
f(\tau) = \frac{\delta}{\tau} + \frac{\tau}{2M}
$$

对 τ 求导，令它为零：

$$
-\frac{\delta}{\tau^2} + \frac{1}{2M} = 0 \quad\Longrightarrow\quad \tau_{opt} = \sqrt{2\delta M}
$$

代回去，两项相等，最小浪费是

$$
f_{min} = \frac{2\delta}{\tau_{opt}} = \sqrt{\frac{2\delta}{M}}
$$

用上面的例子核对：$$\sqrt{2 \times 57 \times 10986} = 1119$$ s，$$\sqrt{2 \times 57 / 10986} = 10.2\%$$。

![保存间隔与浪费比例：δ = 57 s 与 11 s 两种停顿，M = 3.05 h](/img/in-post/distributed-checkpoint-format-async-save-and-resharding-young-curves.svg)

**最小浪费和 δ/M 的平方根成正比**：δ 缩小到 1/100，浪费缩小到 1/10。公式成立的前提是 δ、τ 都远小于 M。

> [!NOTE] Daly 的修正，以及这里没算的重启时间
> - Daly（2006）把重启时间 R 和 δ 也算进来，一阶式是 $$\tau = \sqrt{2\delta(M + R)} - \delta$$。δ、R 远小于 M 时，结果与 Young 公式几乎一样。
> - 检测、重启、加载也要时间，但它们不随 τ 变，不影响最优间隔。[《容错与弹性（上）》](/fault-tolerance-fast-recovery.html)把它们加进来，算完整的有效训练时间。

### 4. M 怎么来：16K 卡与 1024 卡

每张卡的故障相互独立时，集群的故障率是单卡的 N 倍，所以

$$
M = \frac{\text{单卡 MTBF}}{\text{卡数}}
$$

Llama 3 的 54 天、419 次给出 $$54 \times 24 / 419 = 3.09$$ h，乘 16384 张卡，单卡约 5 万小时。**全系列统一取单卡 5 万小时**：

- 16384 卡：$$50000 / 16384 = 3.05$$ h
- 1024 卡：$$50000 / 1024 = 48.8$$ h

### 5. 各种 δ 的间隔与浪费

后面几篇凡是用到保存间隔，都查这张表：

| δ | 怎么来的 | 16K 卡：τ_opt | 16K 卡：最小浪费 | 1024 卡：τ_opt | 1024 卡：最小浪费 |
|---:|---|---:|---:|---:|---:|
| 1140 s | 5.7 TB 由一个 rank 写，5 GB/s | 83 min | 46% | 5.6 h | 11% |
| 300 s | 5.7 TB 分片写，慢存储，聚合约 19 GB/s | 43 min | 23% | 2.9 h | 5.8% |
| 57 s | 同上，100 GB/s | 18.7 min | 10.2% | 75 min | 2.5% |
| 11 s | 同上，500 GB/s | 8.2 min | 4.5% | 33 min | 1.1% |
| 10 s | 异步保存，保守的假设 | 7.8 min | 4.3% | 31 min | 1.1% |
| 6 s | 5.7 TB 分片写，1 TB/s | 6.1 min | 3.3% | 24 min | 0.8% |
| 2 s | 异步保存，乐观的假设 | 3.5 min | 1.9% | 14 min | 0.5% |

Table: 不同停顿 δ 下的最优保存间隔与最小浪费（单卡 MTBF 5 万小时）

**说明**：

- 异步的 2 s 和 10 s 是假设值，包括计划通信和拷贝，没有实测。
- 第一行 16K 卡的 τ 已经接近 M 的一半，公式的前提不成立，只看量级。
- δ 是按 5.7 TB 算的。1024 卡通常训更小的模型：70B 的状态约 0.99 TB，写到 100 GB/s 的存储只要 10 s，浪费约 1.1%。

### 6. 同步保存什么时候就够用

从表里可以直接读出条件：

- **够用**：写盘只要 6–11 s（聚合 500 GB/s 到 1 TB/s）时，同步保存在 16K 卡上也只浪费 3.3%–4.5%，改成异步再省 1.4–2.6 个百分点。1024 卡上更不用着急。
- **非异步不可**，有四种情况：
  1. 存储慢。聚合带宽低于约 100 GB/s 时，16K 卡无论怎么选间隔都浪费 10% 以上。
  2. 存储和别的任务共用，写入时间没有保证。
  3. 计划通信要好几秒，写得再快也降不下来。
  4. 想存得比 τ_opt 更密，例如为了在 loss 跳变时能回退到较近的位置。

无论哪种，第一步都是不要让一个 rank 去写全部字节。

## 四、分片写：从 19 分钟到 11 秒

### 1. rank 0 汇总的三个瓶颈

最朴素的写法是所有 rank 把状态发给 rank 0，由它调一次 `torch.save`。405B 会同时撞上三堵墙：

| 瓶颈 | 算术 | 结论 |
|---|---|---|
| 主机内存 | rank 0 所在节点要装下 5.7 TB<br/>一个 8 卡节点通常配 1–2 TB 内存 | 物理上放不下<br/>即便流式处理也要分几十批 |
| 接收带宽 | 全部数据经 rank 0 的一张网卡进来：5.7 TB / 50 GB/s ≈ 114 s | 仅传输就近两分钟，且期间其他 16383 张卡空转 |
| 写入带宽 | 单个客户端写并行文件系统：标称 2–5 GB/s<br/>torch.save 是单线程 pickle，通常 1 GB/s 上下 | 5.7 TB / 5 GB/s ≈ 19 min<br/>按 1 GB/s ≈ 95 min |

Table: rank-0 汇总的三个瓶颈

前两个问题还能靠流式处理、多网卡绕过去，第三个不行：**单个写入者的带宽**决定了至少停 19 分钟。按上一章的表，16K 卡上将近一半的时间会花在存和重算上。

### 2. 每张卡写多少

分片写就是每个 rank 只写自己那份，DP 副本之间重复的只写一次。先看 4 张卡：

![分片写：每个 rank 只写自己唯一持有的那部分](/img/in-post/distributed-checkpoint-sharded-write.svg)

放大到 405B 的配置（TP 8 / PP 16 / DP 128）：

![405B 的 5.7 TB 怎样分到 16384 张卡](/img/in-post/distributed-checkpoint-format-async-save-and-resharding-per-gpu-bytes.svg)

**说明**：

- **bf16 参数**：TP × PP 把模型切成 128 份，每份 $$2 \times 405 \times 10^9 / 128 = 6.3$$ GB。每份在 128 个 DP 副本上各有一份相同的，分摊着写，每卡 $$6.3 \text{ GB} / 128 = 49$$ MB。
- **优化器状态**：ZeRO-1 把它在 DP 维再切 128 份，每卡 $$12 \times 405 \times 10^9 / 16384 = 297$$ MB，互不重复，全部要写。
- 合计每卡约 350 MB，每节点 2.8 GB。单卡这点数据很快就能写出去，瓶颈换成了存储的聚合带宽：500 GB/s 时 11 s。

### 3. 磁盘上的目录

分片 checkpoint 是一个目录：数据文件按写入者分开，元数据集中放。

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

**说明**：

- DCP 的文件名 `__{rank}_{n}.distcp` 里，`n` 是该 rank 的第几个写线程。
- Megatron 的 `torch_dist` 格式就是 DCP 的目录再加一个 `metadata.json`，两者可以互读。
- DeepSpeed 的文件名带着 `mp_rank`（TP × PP 位置）和 `zero_pp_rank`（DP 位置），文件和并行布局一一对应，所以换布局要先转换。

各写各的之后，有两件事需要协调：重复的块由谁写，以及怎么知道所有人都写完了。下一章看 PyTorch 的 DCP（`torch.distributed.checkpoint`）怎样做。

## 五、DCP 怎样保存

### 1. 四步

`dcp.save()` 是两次集合通信夹着四个局部函数：

![_save_state_dict 的四步：每个 rank 与 coordinator](/img/in-post/distributed-checkpoint-save-state-dict-four-steps.svg)

1. **`local_step()`，每个 rank**：列出自己要写哪些块，每块一条 `WriteItem`。
2. **`global_step()`，coordinator**（默认 rank 0）：收齐所有计划，重复的块只留一份，同时得到全局的 `Metadata`。
3. **`write_data()`，每个 rank**：按发回来的计划写自己的文件。
4. **`finish_checkpoint()`，coordinator**：收齐写入结果，最后写 `.metadata`。

### 2. 跟着 24 个数走一遍

用一个小张量看清楚每一步产生什么。`w` 有 24 个 float32，第 $$i$$ 个是 $$0.5i + 1$$，按第 0 维切给 4 个 rank，每个 rank 6 个数。盯住 rank 1 开头的两个数 4.0 和 4.5：

![24 个数从 4 个 rank 存盘，再由 3 个 rank 读回](/img/in-post/distributed-checkpoint-format-async-save-and-resharding-reshard-cells.svg)

这一章只看图的 ① 到 ③：

- **① 列计划**：rank 1 报上一条 `WriteItem`：名字 `w`，从全局第 6 个元素开始，共 6 个。4.0 和 4.5 是全局的第 6、7 个。
- **② 写文件**：4 个块互不重复，各写各的。rank 1 写进 `__1_0.distcp`，4.0 和 4.5 是这一块的第 0、1 个。
- **③ 写 `.metadata`**：记下 `w` 的全局形状 `[24]`，以及 4 块各自的 offset、size、文件名、文件内偏移。

**`.metadata` 里没有 rank、TP、PP**，只有「这一块在完整张量的什么位置」。读的人不需要知道存的时候用了多少张卡。

真实的权重是二维的，记法一样，offset 和 size 各多一个数。TP = 2 下保存 `wq.weight`（全局 `[4096, 4096]`，按第 0 维切）：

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

### 3. 重复的块由谁写

上面的 `w` 每块只有一份。真实训练里很多块有多份：DP 副本上的参数、每个 rank 都有的步数。coordinator 按块第一次出现的顺序处理，**把重复的块派给目前计划字节最少的 rank**，同样少就给编号小的。

下面的例子多存几样东西：4 个 rank 各持有 `w`、`opt.m`、`opt.v` 的一块，再加一个每个 rank 都有的 `train_state`：

{% include anim.html name="distributed-checkpoint-format-async-save-and-resharding-dedup-steps" title="coordinator 对 4 个 rank 的 local plan 去重的逐步演示（缩小为 4 个 rank、每 rank 3 块加一份 train_state）" %}

这个例子在 CPU 上用 4 个 gloo 进程真的跑过，磁盘上的结果是：

```text title="4 个 rank 保存后的文件，与 .metadata 里的偏移（节选）"
  .metadata  2297 B
  __0_0.distcp  4731 B
  __1_0.distcp  6308 B
  __2_0.distcp  4731 B
  __3_0.distcp  4731 B

  w chunk@(6,)     -> __1_0.distcp off=0 len=1577
  opt.m chunk@(6,) -> __1_0.distcp off=1577 len=1577
```

- `train_state` 只写了一份，落在 rank 1 的文件里，所以 `__1_0.distcp` 比别人多 1577 字节。
- 每块单独调一次 `torch.save`，6 个 float32 只有 24 字节，加上文件头尾就成了 1577 字节。真实的块有几十 MB，这点开销可以忽略。

> [!NOTE] 去重的两个开关与计划缓存
> - `dedup_save_to_lowest_rank=True`：重复的块总给编号最小的 rank，不做均衡。
> - 规模大了，计划阶段的 gather 会成为瓶颈：16384 个 rank 每个几千条 `WriteItem`，都在 coordinator 的 Python 里反序列化。`DefaultSavePlanner(enable_plan_caching=True)`（默认关）让每个 rank 发现计划和上次相同时只发一个空计划，coordinator 直接用缓存。

### 4. 怎样算「存完了」

几千个文件不可能同时写完。中途断电时，目录里会有一部分文件。读的人靠什么判断？DCP 的做法是**最后才写 `.metadata`，而且一步到位**：

1. 每个 rank 写完自己的文件，`flush`，再 `fsync`。
2. coordinator 收齐全部写入结果。
3. 把元数据写进 `.metadata.tmp`，`fsync`。
4. `rename` 成 `.metadata`。`rename` 在 POSIX 文件系统上是原子的，别人要么看不到它，要么看到完整的。

所以「目录里有 `.metadata`」就等于「这份 checkpoint 完整」。

> [!NOTE] Java 经验参照：提交标记与原子 rename
>
> "先把数据写完并 fsync，再原子地放上一个标记文件"这套协议，Java 后端写配置快照、写索引段时是一样的：`FileChannel.force(true)` 之后 `Files.move(tmp, dst, ATOMIC_MOVE)`，读的一侧只认目标文件在不在，半成品永远看不到。DCP 的 `finish()` 做的正是这两步——`.metadata.tmp` 写完 fsync（`sync_files=True` 时），再 `rename` 成 `.metadata`。
>
> 失配在两处。一是提交是分布式的：数据文件由几千个 rank 各自 fsync，coordinator 要收齐所有 `WriteResult` 才写标记，所以这个"提交点"背后挂着一次集合通信，不是单机的一次系统调用。二是没有回滚：标记没写成的那次保存，已经落盘的 `.distcp` 不会被自动清掉（`finish()` 只会在 rename 前删掉同名的旧 `.metadata`），要靠保留策略或下一次同名保存覆盖——Java 里 `ATOMIC_MOVE` 失败只需删掉那一个临时文件。

### 5. 怎样从模型得到 state_dict

`dcp.save` 接收一个 dict。FSDP2 或 TP 包装过的模型，用 `torch/distributed/checkpoint/state_dict.py` 的函数取：值是 DTensor，带着切法；优化器状态已经改成按参数名编址。官方文档推荐把模型和优化器包成一个 `Stateful`，保存和加载时 DCP 会自动调它的两个方法：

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

之后 `dcp.save({"app": AppState(model, opt)}, checkpoint_id=path)` 一行就能存。

> [!NOTE] 几个常用选项
> - `full_state_dict=True`：all-gather 成完整张量，用于导出；`cpu_offload=True`：顺便搬到 CPU。
> - `set_model_state_dict(..., broadcast_from_rank0=True)`：只有 rank 0 有完整权重时，逐张量广播，再各自切下本地那块。从单文件 `torch.save` 迁移到 FSDP2 走这条路。

### 6. 各对象在哪里、活多久

![DCP 的对象模型图](/img/in-post/distributed-checkpoint-dcp-object-model.svg)

`SavePlanner` 决定谁写什么，`StorageWriter` 决定怎么写，两者都可以换实现。图里的方框归属差别很大：

| 对象 | 谁创建 | 在哪里 | 活多久 |
|---|---|---|---|
| `state_dict` 里的 DTensor / `ShardedTensor` | 训练进程 | 显存，本 rank 的那一块 | 一次保存 |
| `SavePlan` / `WriteItem` | 每个 rank 的 planner | 主机内存，Python 对象 | 计划阶段；开了计划缓存则跨保存复用 |
| `Metadata` | coordinator | 先在主机内存，再落盘 | 落盘后与 checkpoint 同寿，谁都能读 |
| `__i_k.distcp` | 每个 rank 的 `write_data()` | 磁盘 | 由保留策略决定 |
| staging 用的 pinned / 共享内存 | 第一次 staging 时分配 | 主机内存 | 跨保存常驻，`close()` 才释放 |
| `LoadPlan` / `ReadItem` | 加载时每个 rank 的 planner | 主机内存，Python 对象 | 一次加载 |

Table: DCP 各对象在哪里、活多久

跨保存常驻的大块内存只有 staging 缓冲，第七章会算它要多少主机内存。

> [!NOTE] PyTorch 2.14 及更早版本读不了 2.15 之后写的 checkpoint
>
> `TensorProperties` 从 2.15 起多了一个 `strides` 字段，pickle 出来的元组从 5 项变成 6 项。
>
> - **新版读旧文件**：可以。`__setstate__()` 见到 5 项就把 `strides` 置为 `None`。
> - **旧版读新文件**：不行。旧版按 5 项解包，读 `.metadata` 时就抛 `ValueError: too many values to unpack`。
> - **版本号看不出来**：两边写的 `Metadata.version` 都是 "1.0.0"。
>
> 所以训练侧升级 PyTorch 之前，先确认读同一批 checkpoint 的评测、导出、推理环境也升到了 2.15 以上。

## 六、换了卡数怎样读回

### 1. 求一次交集

磁盘上有 4 块，现在只有 3 个 rank，每个 rank 要 8 个数。每个 rank 各自做三件事，互相不通信：

1. 读 `.metadata`，拿到 `w` 的全局形状和 4 块的位置。
2. 用自己要的区间，和每一块求交集。
3. 打开命中的文件，取出交集那一段，拷进自己的张量。

交集的算法很简单。磁盘块占 $$[a, b)$$，本地要 $$[c, d)$$，

$$
\text{重叠} = [\max(a, c),\ \min(b, d))
$$

左端小于右端才算命中。重叠部分减去 $$a$$，是从块里的第几个开始取；减去 $$c$$，是放到本地的第几个。多维张量逐维做一遍，每一维都有重叠才算命中。

**例子**：新 rank 0 要全局的 $$[0, 8)$$。

| 磁盘块 | 重叠 | 从块里第几个取 | 取几个 | 放到本地第几个 |
|---|---|---:|---:|---:|
| 块 0，$$[0, 6)$$ | $$[0, 6)$$ | 0 | 6 | 0 |
| 块 6，$$[6, 12)$$ | $$[6, 8)$$ | 0 | 2 | 6 |
| 块 12，$$[12, 18)$$ | 无 | | | |
| 块 18，$$[18, 24)$$ | 无 | | | |

Table: 新 rank 0 的区间与四个磁盘块求交集

每个命中的块产生一条 `ReadItem`，就是表里的一行。回到上一章那张图的 ④：4.0 和 4.5 在块 6 的第 0、1 个，被放到新 rank 0 的第 6、7 个。

在 CPU 上用 3 个进程加载这份 4 个进程存的 checkpoint，把每个 rank 的 `ReadItem` 打印出来，和图里一致：

```text title="3 个 rank 的读计划与读回的数据（CPU、gloo、PyTorch 2.2.2）"
rank 0: 从 chunk@0 的第 0 个起读 6 个，写到本地第 0 个起
rank 0: 从 chunk@6 的第 0 个起读 2 个，写到本地第 6 个起
rank 1: 从 chunk@6 的第 2 个起读 4 个，写到本地第 0 个起
rank 1: 从 chunk@12 的第 0 个起读 4 个，写到本地第 4 个起
rank 2: 从 chunk@12 的第 4 个起读 2 个，写到本地第 0 个起
rank 2: 从 chunk@18 的第 0 个起读 6 个，写到本地第 2 个起
rank 0: 本地 w = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
rank 1: 本地 w = [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5]
rank 2: 本地 w = [9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5]
```

换成 2 个 rank 加载也一样，每个 rank 正好命中两整块。

> [!NOTE] 从文件里读的是整块，不只是交集
> `FileSystemReader.read_data()` 先用 `torch.load` 把命中的那一块整个读进主机内存，再切出需要的一段。上例的新 rank 0 只要块 6 的 2 个数，也会读完 6 个。所以换卡数加载时，从存储读的总字节会比 checkpoint 本身大：4 换 3 时每个 rank 读 12 个数，合计 36 个，是 24 个的 1.5 倍。
>
> 求交集的代码在 `planner_helpers.py` 的 `create_read_items_for_chunk_list()`。磁盘块和本地块都很多时，它先按起点排序再扫描，不用两两比较。

### 2. 放大到真实权重

`wq.weight` 是 `[4096, 4096]`，TP = 2 时存成两块。现在换成 FSDP 切给 5 个 rank。4096 除不尽 5，前 4 个 rank 各 820 行，最后一个 816 行：

![重分片：磁盘块与加载侧本地块的区间求交](/img/in-post/distributed-checkpoint-resharding-interval-intersection.svg)

rank 2 跨过了 2048 这条线，命中两块：

- 与块 0：$$\min(2048, 2460) - \max(0, 1640) = 408$$ 行，从块里第 1640 行取，放到本地第 0 行。
- 与块 1：$$\min(4096, 2460) - \max(2048, 1640) = 412$$ 行，从块里第 0 行取，放到本地第 408 行。

其余 4 个 rank 的区间都落在一块之内，一条 `ReadItem` 就够。从 TP 换成 FSDP、从 2 份换成 5 份，对算法来说没有区别。

### 3. 什么时候能换，什么时候不能

自动重分片要满足三个条件：**名字相同、全局形状相同、磁盘块带着在完整参数里的位置**。加载时依次检查：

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

三个条件都满足时，DP、FSDP、TP、CP 怎么变都行。需要额外处理的有三种：

- **PP 变了**：PP 不切张量，切的是层。`layers.31.wq.weight` 在哪个 stage 都叫这个名字，本身没问题。但 Megatron 会按虚拟 stage 加 `model0`、`model1` 前缀，要由它的 planner 去掉。torchtitan 的 `ModelWrapper` 把多个 stage 合成一个扁平 dict，解决同一个问题。
- **优化器状态没有跟着参数切**：Megatron 分布式优化器默认按「bucket 里的第几个元素」存，换 DP 可以，换 TP / PP 就对不上（[第八章](#八三个框架的差别)画出来看）。DeepSpeed 的 ZeRO 文件根本不带位置，换 DP 度也要先离线转换。
- **张量形状本身随并行度变**：把多个专家拼成一个 `[E_local, …]` 张量时，EP 度变了，全局形状也变，直接报 `Size mismatch`。Megatron 用 `ShardedTensorFactory` 在保存时拆成每专家一块，加载时合回去。

### 4. 剩 15 个节点，能不能直接加载

原来 16 个节点 128 张卡，TP = 8、PP = 1、FSDP = 16。坏了一个节点，FSDP 变成 15。要分三层看。

#### 4.1 checkpoint：能装

每个参数从 16 块变成 15 块。新块长 $$1/15$$，比旧块的 $$1/16$$ 长，又不到两个旧块，所以**每个新块都恰好跨两个旧块**，和 4 换 3 的例子一样，各发两条读请求。优化器状态跟着参数切，同样处理。步数、lr 调度器是标量，谁都能读。

#### 4.2 global batch：除不尽，要人决定

每个 step 的 token 数是 DP 度 × 每次前向的 token 数 × 累积次数。torchtitan 由前两个反算累积次数：

- 每 step 4194304 个 token，每个 DP rank 一次前向 4 条 8192 的序列，即 32768 个 token。
- 16 个 DP rank：$$4194304 / (32768 \times 16) = 8$$ 次。
- 15 个 DP rank：$$4194304 / (32768 \times 15) = 8.53$$，不是整数，抛 `ValueError`。

Megatron 同样会因为 global batch 除不尽报错。只能改 micro-batch、改累积次数，或者接受 global batch 变成 15/16，并相应调整 lr。

#### 4.3 数据位置：不能照搬

数据加载器的状态按 DP rank 各存一份，16 份装不进 15 个 rank。torchtitan 的 `GrainDataLoader` 检查到 DP 度变了就抛 `ValueError: cannot resume after changing the effective data-parallel degree`。要继续，只能设 `exclude_from_loading=["dataloader"]`，放弃数据位置。更好的做法是只记**全局已消费的样本数**，重启时由它算出每个 rank 从哪里开始，见[《训练数据管线》](/training-data-pipeline-sample-to-token.html)。

所以答案是：**checkpoint 能直接加载，要人决定的是 15/16 的规模下训练配方怎么办**。

## 七、异步保存

### 1. 训练只等 staging

同步保存时，训练要等拷贝、计划、写盘、提交全部做完。异步保存把它们拆开：

![异步保存的三段时间线](/img/in-post/distributed-checkpoint-async-save-three-segments.svg)

**训练只等 staging，写盘在后台做**，δ 从「写完 5.7 TB」变成「把本卡那份拷到主机内存」。每卡 350 MB（405B / 16K 卡）或 1 GB（70B / 1024 卡），按 25 GB/s 算是 14 ms 和 40 ms。真实的 δ 比这长，因为还有计划通信、取 state_dict 和各 rank 之间的等待，所以第三章的表按 2 s 和 10 s 两档假设来算。

### 2. 一份张量依次在哪几块内存里

`dcp.async_save()` 有两种后台写法，差别在于数据经过哪几块内存：

![异步保存时一份张量依次在哪几块内存里](/img/in-post/distributed-checkpoint-format-async-save-and-resharding-staging-memory.svg)

- **pinned 内存**：锁定在物理内存里、不会被换出的主机内存，GPU 可以直接 DMA，拷得快。
- **`/dev/shm`**：Linux 的共享内存目录，两个进程可以映射同一块内存。
- 上半张图是 `async_save()` 什么都不传时的行为：四个开关全关，最保守也最慢。下半张是四个开关全开，torchtitan 的 `async_with_pinned_mem` 就是这一档。

> [!NOTE] 开关的默认值有两套
> `StagingOptions` 这个 dataclass 自己的默认值全是 `True`，所以手写 `DefaultStager()` 得到的是全开；`async_save()` 没收到 stager 时，自己创建的却是 `StagingOptions(False, False, False, False)`。另外，如果传进来的 `storage_writer` 本身就能做 staging（`FileSystemWriter` 就是），会直接用它，同步拷到 CPU。
>
> `async_save()` 还要求进程组带 CPU 后端（`cpu:gloo,cuda:nccl`）：计划通信在后台做，不能和训练抢 NCCL。

### 3. 写盘用线程还是进程

| | 线程 | 进程 |
|---|---|---|
| 怎样起 | 单 worker 的 `ThreadPoolExecutor` | `spawn` 一个常驻子进程，自己建一套 gloo 进程组 |
| 数据怎样交过去 | 同一进程，直接读 | 必须放在 `/dev/shm`，子进程直接读 |
| 和训练抢什么 | GIL：序列化和计划阶段的 pickle 都要持有它 | 只抢 CPU 核和内存带宽 |
| 额外代价 | 训练若受 CPU 发射限制，step 会变长 | 多一个进程；容器默认的 64 MB `/dev/shm` 不够，要挂大 |

Table: 后台写盘用线程与用进程的差别

[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html)讲过 CPU 发射开销。如果那一项本来就高，后台线程会直接拖慢训练，应该用进程。

### 4. 要占多少主机内存

每张卡 staging 的字节，就是它唯一持有的 checkpoint 字节。为了不每次重新分配，这块内存通常跨保存留着：

| 配置 | 每卡 | 每节点（8 卡） | 缓存两份时 |
|---|---:|---:|---:|
| 405B / 16384 卡（14 B/参数） | 346 MB | 2.8 GB | 5.5 GB |
| 70B / 1024 卡（14 B/参数） | 965 MB | 7.7 GB | 15 GB |
| 8B / 8 卡 FSDP2（12 B/参数） | 12 GB | 96 GB | 192 GB |

Table: staging 占用的主机内存

**卡越少，反而越紧张**：8B 模型的全部状态都压在一个节点上，96 GB 的 pinned 内存不能换出，也不能给数据加载用。千卡规模下总字节被摊得很薄，几乎不用操心。

pinned 内存的分配本身也慢，几 GB 要几百毫秒到一秒。`cache_staged_state_dict` 和 DCP 按 storage 复用缓冲的缓存，都是为了只付一次。复用的前提是下次保存时张量还在同一块 storage 上，torchtitan 的 `ModelWrapper` 因此用 `copy_` 刷新旧张量，不换成新张量。

### 5. 停顿变短之后的四处代价

两个「必须等到」的时刻，决定了异步保存哪里会重新停下来：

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

#### 5.1 改参数之前必须拷完

拷贝和下一步的前向反向重叠时，参数不能变。所以 `optimizer.step()` 之前要等 `staging_completion`，否则写出去的是一半旧、一半新的参数。torchtitan 把 `maybe_wait_for_staging()` 放在 `optim_step()` 开头。另一头也要守：拷贝在单独的 stream 上跑，开始前要先等计算 stream 写完上一次的参数更新。

#### 5.2 上一次没写完，下一次就要等

`async_save` 之前必须等上一次的 `upload_completion`。后台写入时间比保存间隔长，训练就会停在这里，**所以间隔的下限是后台写入时间**。例如 δ = 2 s 时最优间隔 3.5 分钟，5.7 TB 要在这段时间里写完，需要 27 GB/s 的聚合带宽。

#### 5.3 后台写盘和训练抢资源

写盘占 CPU 核和内存带宽，存储走以太网时还占网卡，保存期间 step 会变长一些。Megatron 用的 NVRx worker 默认把自己的 nice 调到 10、I/O 类调到 idle，对应 `async_ckpt_cpu_priority` 和 `async_ckpt_io_priority`。

#### 5.4 Python 的 GC 可能在保存时触发

`state_dict` 有几万个张量对象，保存期间容易触发一次全量回收。torchtitan 在保存前后手动调 `GarbageCollector.collect()`，NVRx 的 worker 在写盘时关掉 GC，写完再手动回收。

### 6. 动手：量一次停顿

`async_save` 返回前阻塞多久，就是 δ 里能看见的那部分。下面这段是 torchtitan 那一档的最小写法，等待点标了出来：

```python title="ckpt/async_dcp.py：四个开关全开的异步保存（节选）"
stager = DefaultStager(StagingOptions(True, True, True, True))
fut = None
for step in range(1, steps + 1):
    loss = train_forward(model, x)
    loss.backward()
    if fut is not None:
        fut.staging_completion.result()      # ① 改参数之前，必须等拷贝完成
    opt.step()
    opt.zero_grad()
    if step % save_every == 0:
        if fut is not None:
            fut.upload_completion.result()   # ② 下一次保存之前，必须等上一次写完
        torch.cuda.synchronize()             # ③ 参数更新写完了，才能开始拷
        t0 = time.perf_counter()
        fut = dcp.async_save(state, checkpoint_id=f"{out}/step-{step}",
                             async_checkpointer_type=AsyncCheckpointerType.PROCESS,
                             async_stager=stager)
        blocked = time.perf_counter() - t0   # 返回前阻塞了多久
fut.upload_completion.result()
stager.close()
```

这段没有在 8 卡上跑过，所以不给数字。在 CPU 上比较过默认的那一档（4 个 gloo 进程，约 8 MB 的张量）：`dcp.save` 阻塞 311.6 ms；`dcp.async_save` 返回前阻塞 20.9 ms，后台共 57.6 ms 写完。这组数只说明「阻塞的只剩拷贝」，换算不到 GPU 集群上。

## 八、三个框架的差别

### 1. 对照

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

下面只讲各自和 DCP 不一样的地方。

### 2. Megatron：块的位置手写，异步交给 NVRx

#### 2.1 ShardedTensor：和 DTensor 同样的信息

Megatron 比 DTensor 更早有了自己的分片描述 `ShardedTensor`（`megatron/core/dist_checkpointing/mapping.py`）。最关键的字段是 `key`、`data`、`global_shape`、`global_offset`，对应第五章 `.metadata` 里的一行。每个层的 `sharded_state_dict()` 自己填：`ColumnParallelLinear` 按第 0 维切，`RowParallelLinear` 按第 1 维切，层号用全局的。

DP 副本靠 `replica_id` 区分，只有主副本才写。默认打开的 `--ckpt-fully-parallel-save` 会在 DP 组里重新分配谁是主副本，让每个 rank 写的量接近均衡。

保存时它把 `ShardedTensor` 翻译成 PyTorch 能认的分片张量，写盘走 DCP。`args`、迭代数、调度器等不分片的东西合成一个 `common_state`，也写进 `.distcp`。

> [!NOTE] 自己写的脚本别再直接读 common.pt
> 公共状态在 `common_state` 里，目录里没有 `common.pt`。脚本要拿 `args`，调 `load_common_state_dict()`，它对两种目录都有效。

#### 2.2 异步保存：常驻 worker

`--async-save` 全部交给 NVRx，并且必须同时开 `--use-persistent-ckpt-worker`。每个训练进程旁边有一个常驻的 worker 进程：

![Megatron 异步保存时训练进程、NVRx worker 进程与三条队列里的内容](/img/in-post/distributed-checkpoint-nvrx-async-worker.svg)

1. **计划**：训练进程算出本 rank 写哪些块。
2. **入队**：把请求交给 worker。GPU 张量只传 CUDA IPC 句柄，不传字节。
3. **等拷贝**：训练主线程停住，等 worker 把显存拷进它的主机内存。**δ 是第 1 步加这段等待**。
4. **写盘**：worker 写 `.distcp` 并 `fsync`。
5. **提交**：训练循环每步检查一次；所有 rank 都写完后，由训练进程写 `.metadata`、`metadata.json`、`latest_checkpointed_iteration.txt`。

和 DCP 的 `async_save` 有两点不同：

- **提交标记由训练进程写**。worker 写完之后、下一次检查之前任务挂了，数据文件齐全也不算数。
- **拷贝不和下一步重叠**。主线程原地等拷完，所以不用再守「改参数之前」那个窗口。

> [!NOTE] 两个相关参数
> - `--ckpt-assume-constant-structure`：缓存计划。之后的保存沿用上一次的，不再通信；每个 rank 仍会在本地重算自己的计划，发现不同就报错，不会悄悄写错。
> - `--async-ckpt-use-cpu-shm`：改由训练进程先拷进 `/dev/shm`，再交给 worker。用在 CUDA IPC 资源紧张的机器上。

#### 2.3 优化器状态的两种磁盘格式

[《Megatron-LM》](/megatron-lm-architecture-and-source-guide.html)讲过，分布式优化器把一批参数拍平进一个 bucket，再按元素等分给各个 DP rank。存盘时可以记两种位置：

![dp_reshardable 与 fully_reshardable 在 bucket 上的切法](/img/in-post/distributed-checkpoint-optimizer-bucket-sharding.svg)

- **`dp_reshardable`**（默认）：记「bucket 里的第 15 到第 29 个元素」。保存最快，不用拆。
- **`fully_reshardable`**（`--dist-ckpt-optim-fully-reshardable`）：记「参数 p1 的 m 的第几块」。保存时要按参数边界切开，加载时再拼回去。

为什么前者换了 TP 就读不回来？看同一段位置在两种 TP 下是谁：

![同一段 bucket 位置在 TP = 2 和 TP = 4 下对应不同的参数](/img/in-post/distributed-checkpoint-format-async-save-and-resharding-bucket-position.svg)

| 格式 | 能换什么 | 代价 |
|---|---|---|
| `dp_reshardable` | 只能换 DP 度，且 bucket 的划分要相同 | 无 |
| `fully_reshardable` | TP / PP / EP / DP 都能换 | 切开和拼回的时间与内存；不能用于本地 checkpoint |

Table: 分布式优化器两种磁盘格式的比较

> [!NOTE] 换 DP 度恢复时，把 bucket 大小固定下来
> 开着 `--overlap-grad-reduce` 时，默认 bucket 是 $$\max(4 \times 10^7,\ 10^6 \times \text{DP 度})$$ 个元素。DP 度超过 40 之后它会跟着变，加载时的断言就过不去。打算换 DP 度，用 `--ddp-bucket-size` 固定它。另外，`--no-ckpt-fully-parallel-save` 会让 `dp_reshardable` 连 DP 度都不能换。源码里还有两种旧格式（`fully_sharded_model_space`、`dp_zero_gather_scatter`），都标注将废弃。

#### 2.4 常用参数

| 要做什么 | 参数 |
|---|---|
| 存在哪、多久存一次 | `--save`、`--load`、`--save-interval` |
| 异步 | `--async-save --use-persistent-ckpt-worker` |
| 以后要换 TP / PP 加载 | `--dist-ckpt-optim-fully-reshardable` |
| 加载时让 DP 副本分摊读 | `--ckpt-fully-parallel-load`（默认关） |
| 隔多久永久留一份 | `--save-retain-interval` |
| 加载时 key 对不上怎么办 | `--dist-ckpt-strictness` |

Table: Megatron 常用的 checkpoint 参数

其余字段都在 `megatron/training/config/training_config.py` 的 `CheckpointConfig`，参数名由字段名生成。

### 3. DeepSpeed：每个 rank 一份 torch.save，换配置先离线转换

#### 3.1 四种写入引擎

| 实现 | 选择条件 | 行为 |
|---|---|---|
| TorchCheckpointEngine | 默认 | torch.save / torch.load，写完不 fsync |
| FastCheckpointEngine | checkpoint.writer 配置存在、decoupled=false | 双缓冲 io_buffer_size（默认 256 MB）的流式写，关闭文件前 fsync； data_parallel = replica ∣ socket ∣ machine 决定 DP 副本 内谁写（越粗的单位写的 rank 越少） |
| DecoupledCheckpointEngine | writer.decoupled = true | spawn 一个常驻子进程，save 只是把 state_dict 放进 mp.SimpleQueue，由子进程用 FastCheckpointEngine 写；即 DeepSpeed 的异步保存 |
| DataStatesCheckpointEngine | datastates.enabled | DataStates-LLM 的异步多级引擎；没装它的包就退回 TorchCheckpointEngine |

Table: DeepSpeed CheckpointEngine 的实现与选择条件

默认的 Torch 引擎是同步的。Decoupled 是它的异步保存，但**只能藏一个 step**：`save_checkpoint()` 返回后子进程继续写，到下一个梯度累积边界、更新参数之前，训练会等它写完（最多 300 s），再写 `latest`。写得比一个 step 慢，多出来的部分照样停训练。

#### 3.2 universal checkpoint

ZeRO 文件里是该 DP rank 的一段展平缓冲，不带在完整参数里的位置，所以换 DP 度读不回来。办法是先离线转成与并行无关的格式：

| 转换前：按 rank 分 | 转换后：按参数分 |
|---|---|
| `zero_pp_rank_0_mp_rank_00_optim_states.pt`<br/>`zero_pp_rank_1_mp_rank_00_optim_states.pt`<br/>… | 每个参数一个目录，目录里主参数、m、v 各一个 `.pt` |

Table: ds_to_universal.py 转换前后的目录

1. `ds_to_universal.py` 把每个 rank 的展平缓冲按参数切开，再把同一参数的各段合成完整张量。
2. 加载时配 `"checkpoint": {"load_universal": true}`，每个 rank 从完整张量里切出自己那份。

它和 DCP 的目标一样，都是让磁盘上的内容不依赖并行布局。差别在于 DeepSpeed 分两步，先离线合并、再在线切，多一次全量读写；DCP 在加载时求一次交集就够了。

### 4. torchtitan：直接包一层 DCP

`CheckpointManager`（`torchtitan/components/checkpointer/dcp.py`）没有自己的格式，直接调 `dcp.save` / `dcp.async_save`。常用配置：

| 字段 | 默认 | 作用 |
|---|---|---|
| `interval` | 500 | 每多少步存一次 |
| `async_mode` | `disabled` | `disabled` / `async`（线程）/ `async_with_pinned_mem`（进程，四个开关全开） |
| `keep_latest_k` | 10 | 留最近几份，0 是全留 |
| `last_save_model_only` | 开 | 最后一步只存模型 |
| `exclude_from_loading` | 空 | 加载时跳过哪些，如 `dataloader` |

Table: torchtitan checkpoint 的常用配置

**最后一步默认只存模型参数**，写到 `exports/step-N`，不能用来续训。打算接着训，设 `last_save_model_only=False`。

## 九、存放、保留、校验

### 1. 两级存储

并行文件系统可靠，但全集群共享带宽，几千张卡同时读写要排队。本地 NVMe 每节点几 GB/s，没人争，但节点坏了数据就没了。两级配合着用：

| 层级 | 介质 | 频率 | 写到哪、多快 | 持久性 |
|---|---|---|---|---|
| 一级 | 本地 NVMe，或主机内存 | 每 N₁ 步一次 | 每 rank 写自己的分片到本机，秒级 | 不持久：节点坏了它那份分片就没了 |
| 二级 | 并行文件系统 / 对象存储 | 每 N₂ ≫ N₁ 步一次 | 分片写到共享存储，由聚合带宽决定 | 持久，恢复时从这里读 |

Table: 两级 checkpoint 存储的分工

一级的弱点用**邻居副本**补上：每个 rank 的分片同时存一份到别的节点。节点坏了，替代它的节点从邻居拿，其余节点读自己的本地盘，不用碰并行文件系统。

Megatron 配 `--non-persistent-ckpt-type local` 加 `--replication` 就是这样做的，底层是 NVRx。它把全部 rank 分成互不重叠的**复制组**：每组 F 个 rank，相邻两个相差 J，组内每个 rank 都存一份全组的分片。J 和 F 都按 rank 计，总卡数必须能被 $$J \times F$$ 整除。J 取每节点的卡数，同组的 rank 就落在不同节点上：

![本地 checkpoint 的副本放置（4 节点 × 8 卡，replication_jump J=8，replication_factor F=2）](/img/in-post/distributed-checkpoint-local-checkpoint-replica-placement.svg)

- 节点 1 坏了：替代节点从节点 0 拉回 S8–S15。
- 节点 0 和 1 同时坏：S0–S15 一份都不剩，只能回到并行文件系统上那份更早的。F 取 3 能多扛一个节点，代价是每个节点存三份。

两级各有自己的 δ 和 M：一级写得快、为常见的单节点故障准备，间隔短；二级只为整批丢失准备，间隔可以长得多。都用第三章的公式算。

### 2. 留几份

间隔 3.5 分钟、每次 5.7 TB，一天是 2.3 PB，不可能全留。常见的是三层：

1. **最近几份**：故障恢复用。torchtitan 的 `keep_latest_k`。
2. **每隔几小时留一份**：loss 跳变时回退用，见[《训练稳定性》](/training-stability-loss-spikes.html)。Megatron 的 `--save-retain-interval`，只有步数落在这个间隔上的永久留下。
3. **里程碑永久留**：例如每 1000 亿 token 一份。

删除也要放到后台：在并行文件系统上删几百 GB 的目录要几十秒。

### 3. 怎样确认没坏

#### 3.1 标记文件要可信，数据必须先落盘

三个框架都靠一个最后写的标记文件判断「完整」。如果数据还在页缓存里、标记却已经落盘，这时掉电，就会留下「标记在、数据不全」的目录：

| 写入路径 | 数据文件 fsync | 标记文件 fsync |
|---|---|---|
| DCP `FileSystemWriter`（torchtitan、Megatron 同步保存） | 默认开（`sync_files=True`） | 是，再原子 `rename` |
| NVRx `FileSystemWriterAsync`（Megatron 异步保存） | 是 | 是，再原子 `rename` |
| DeepSpeed Fast / Decoupled | 是 | 是，再 `os.replace` |
| DeepSpeed 默认的 `TorchCheckpointEngine` | **否** | 是，再 `os.replace` |

Table: 三框架写数据文件与提交标记时的 fsync

最后一行就有这个风险。只是进程崩溃则没事，页缓存还在。

#### 3.2 内容对不对

- Megatron 的 `--verify-integrity`：保存时给每个文件算哈希，加载时比对。
- 最可靠的办法是**加载一次**：在另一组进程里换一种切法读回来，比较参数的校验和与同一个 batch 的 loss。

```python title="ckpt/reshard_check.py：换一种 DP × TP 切法读回来（节选）"
mesh = init_device_mesh("cuda", (world // tp, tp), mesh_dim_names=("dp", "tp"))
torch.manual_seed(1)                          # 故意换种子：参数都应该来自 checkpoint
model = Model().cuda()
for b in model.blocks:
    if tp > 1:
        parallelize_module(b, mesh["tp"], {"w1": ColwiseParallel(), "w2": RowwiseParallel()})
    fully_shard(b, mesh=mesh["dp"])
fully_shard(model, mesh=mesh["dp"])
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
dcp.load({"app": AppState(model, opt)}, checkpoint_id=ckpt)   # 重分片在这里发生
```

用 `tp` = 1、2、4 各加载一次，同一个 batch 的 loss 应当只差最后几位。不要拿它和训练日志里的 loss 比：checkpoint 是更新参数之后存的，那一步的 loss 是更新之前算的。这段需要多卡，没有实跑。

#### 3.3 换了版本还能不能读

- **格式版本**：DCP 的 `Metadata.version` 一直是 "1.0.0"，不能只看它。第五章讲过，PyTorch 2.14 及更早读不了 2.15 之后的文件。
- **内容版本**：Megatron 的 `checkpoint_version`，加载旧版本时会自动转换 QKV 的排列和优化器状态的 key。
- **配置**：checkpoint 目录里要能找到写它的代码版本和参数。升级框架之前，先用新版本加载旧 checkpoint，跑 10 步比对 loss。
- **多了或少了一个 buffer**：`DefaultLoadPlanner(allow_partial_load=True)` 或 Megatron 的 `--dist-ckpt-strictness log_unexpected` 可以放行。

## 十、本文小结

### 1. 要点回顾

1. **要存的是常驻状态**：参数、fp32 主参数、m、v，每参数 14 字节（FSDP2 是 12），405B 是 5.7 TB；再加四样很小但不能缺的东西。
2. **多久存一次由停顿决定**：$$\tau_{opt} = \sqrt{2\delta M}$$，最小浪费 $$\sqrt{2\delta/M}$$。16K 卡（M = 3.05 h）上，δ = 57 s 浪费 10.2%，11 s 是 4.5%，2 s 是 1.9%。
3. **分片写把停顿从 19 分钟降到 11 秒**（500 GB/s）。写盘只要十秒左右时，同步保存就够用；存储慢、被共用、计划通信慢或者要存得更密，才非异步不可。
4. **磁盘上记的是「在完整张量里的位置」**，没有 rank，所以加载时求一次交集就能换卡数。优化器状态也必须这样记才行。
5. **异步保存让训练只等拷贝**，但改参数之前要拷完，下一次保存之前要写完。

checkpoint 解决了状态怎样安全地存、灵活地读。故障发生后，从发现到重新跑起来的时间还没有算：

> **16K 张卡平均约 3 小时坏一张（1024 卡约两天一次）。每次故障从发现到恢复训练要多久？其中检测、重启、加载 checkpoint、回退重算各占多少？把有效训练时间从 85% 提到 95%，最该缩短的是哪一段？**

这是[《容错与弹性（上）》](/fault-tolerance-fast-recovery.html)的内容。

### 2. 本篇涉及的源码位置

| 路径 | 内容 |
|---|---|
| PyTorch 2.16.0 `torch/distributed/checkpoint/state_dict_saver.py`、`state_dict_loader.py` | `save` / `async_save` 的四步；`load` |
| PyTorch 2.16.0 `torch/distributed/checkpoint/default_planner.py`、`_dedup_save_plans.py`、`planner_helpers.py` | 列计划、去重、求交集 `create_read_items_for_chunk_list()` |
| PyTorch 2.16.0 `torch/distributed/checkpoint/filesystem.py`、`metadata.py` | 写文件与提交标记；`Metadata` 的结构 |
| PyTorch 2.16.0 `torch/distributed/checkpoint/staging.py`、`_async_thread_executor.py`、`_async_process_executor.py` | `DefaultStager`、`StagingOptions`；线程与进程两种后台写法 |
| PyTorch 2.16.0 `torch/distributed/checkpoint/state_dict.py` | `get_state_dict` / `set_state_dict`，优化器状态按 FQN 编址 |
| Megatron Core 0.21.0 `megatron/core/dist_checkpointing/mapping.py`、`strategies/torch.py`、`strategies/fully_parallel.py` | `ShardedTensor`；与 DCP 的对接；DP 副本间分摊读写 |
| Megatron Core 0.21.0 `megatron/core/optimizer/distrib_optimizer.py` | `sharded_param_state_dp_reshardable` / `_fully_reshardable` |
| Megatron Core 0.21.0 `megatron/training/checkpointing.py`、`config/training_config.py` | `save_checkpoint` / `load_checkpoint`；`CheckpointConfig` |
| NVRx 0.7.1 `checkpointing/async_ckpt/core.py`、`checkpointing/local/replication/` | `PersistentAsyncCaller`；复制组 |
| DeepSpeed 0.20.4 `deepspeed/runtime/checkpoint_engine/`、`deepspeed/checkpoint/ds_to_universal.py` | 四种写入引擎；universal 转换 |
| torchtitan v0.5.0 `torchtitan/components/checkpointer/base.py`、`dcp.py` | `CheckpointManager` 与配置 |

Table: 本篇涉及的源码位置

### 3. 配套代码

[`ai-learning-labs/large-scale-training/`](https://github.com/arganzheng/ai-learning-labs/tree/main/large-scale-training) 里的 `08_ckpt_toys.py` 是本篇的小实验：`save`、`reshard`、`async` 用 gloo 在 CPU 上跑真实的 DCP，`young` 打印第三章的公式表。都不需要 GPU。第七章和第九章的两段节选需要多卡。

## 十一、自测

1. 405B 模型的 checkpoint 有多少字节？一个 rank 写和 16K 卡分片写各要多久？

   <details markdown="1"><summary>答案</summary>

   每参数 14 字节，约 5.7 TB。一个 rank 写，1–5 GB/s，19–95 分钟，而且它的主机内存放不下；分片写每卡约 350 MB，由聚合带宽决定：500 GB/s–1 TB/s 时 6–11 s，100 GB/s 时约 57 s。

   </details>

2. $$M = 3.05$$ h，δ = 57 s、11 s、2 s 时最小浪费各多少？什么时候非异步不可？

   <details markdown="1"><summary>答案</summary>

   $$\sqrt{2\delta/M}$$：10.2%、4.5%、1.9%。同步写能做到 11 s 时，异步只多省 2.6 个百分点；存储的聚合带宽低于约 100 GB/s、和别的任务共用、计划通信慢，或者要存得比最优间隔更密时，才非异步不可。

   </details>

3. `.metadata` 里记了什么？为什么要最后写？

   <details markdown="1"><summary>答案</summary>

   每个张量的全局形状，每一块在完整张量里的 offset 和 size，以及它在哪个文件的哪个偏移。最后写并用 `rename` 原子放上，它在就表示所有数据文件都已写完；没有它的目录是没存完的。

   </details>

4. 一个 24 个元素的张量由 4 个 rank 各存 6 个，现在 3 个 rank 加载。新 rank 1 从哪几块读、各读几个？要和别的 rank 通信吗？

   <details markdown="1"><summary>答案</summary>

   它要 $$[8, 16)$$。与块 $$[6, 12)$$ 重叠 $$[8, 12)$$，从块里第 2 个起取 4 个，放到本地第 0 个；与块 $$[12, 18)$$ 重叠 $$[12, 16)$$，从第 0 个起取 4 个，放到本地第 4 个。不需要通信，各读各的。

   </details>

5. 用 TP 8 / PP 16 / DP 128 训的模型，想用 TP 4 / PP 8 / DP 32 继续训。Megatron 保存时要注意什么？

   <details markdown="1"><summary>答案</summary>

   要开 `--dist-ckpt-optim-fully-reshardable`。默认的 `dp_reshardable` 记的是「bucket 里的第几个元素」，TP / PP 变了之后同一个位置对应别的参数，只能换 DP 度。模型参数本身按完整张量的位置存，怎么换都行。

   </details>

[^q0]: 看存储的**聚合带宽**。405B 每参数落盘 14 字节，共 5.7 TB；每卡只写约 350 MB，500 GB/s–1 TB/s 时停 **6–11 秒**，100 GB/s 时约一分钟，20 GB/s 时近 5 分钟。如果由一个 rank 汇总写单文件，要 19–95 分钟。16K 卡（M = 3.05 h）上按最优间隔存，对应的浪费是 3.3%–4.5%、10.2%、23%、46%。详见[第三章](#三多久存一次)、[第四章](#四分片写从-19-分钟到-11-秒)。
[^q1]: 训练只等拷贝，δ 降到秒级，换来四处代价：每卡唯一持有的字节要在**主机内存**里留一份（8B / 8 卡时每节点 96 GB，千卡反而轻）；改参数之前必须拷完；上一次没写完，下一次保存就要等，所以间隔不能短于后台写入时间；写盘和训练抢 CPU 与内存带宽。同步写本来只要十秒左右时，异步只多省 1–3 个百分点。详见[第七章](#七异步保存)。
[^q2]: checkpoint **能直接加载**。磁盘上记的是每一块在完整张量里的位置，新的 15 个分片各自求交集，每个恰好跨两个旧块，不需要通信。要人决定的是训练配方：global batch 除不尽 15，数据加载器按 DP rank 存的状态也不能照搬。换 TP / PP 时还要看优化器状态的格式：Megatron 要用 `fully_reshardable`，DeepSpeed 要先转成 universal checkpoint。详见[第六章](#六换了卡数怎样读回)、[第八章](#八三个框架的差别)。
