---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（03）：编程模型与样本通路——单控制器、worker 组与同步 ①"
subtitle: "The Programming Model and the Sample Path: Single Controller, Worker Groups and the First Sync"
tags: [RL, verl, Ray, Distributed Training, AI, AI-Infra]
catalog: true
---

[《一步 RL 的结构》](/rl-step-anatomy-rollout-reward-train.html)把一步 RL 拆成三个作业加两次同步，[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)算了每个作业的 FLOP、字节和秒。这两篇里三个作业是并排摆着的，没有说谁来指挥它们：生成由谁发起，打分的结果交给谁，训练器怎么知道样本齐了。也没有说**同步 ①**——样本从推理引擎进训练器——具体走哪条路。8B 推理场景的一步有 8192 条回答、6700 万个 token，加上每个 token 的 logprob、mask 和每条回答的 reward，几百 MB 到几 GB；它们由 64 个推理实例产生，被训练器的 64 个 rank 消费，中间还要经过两到三次前向，每次都往样本上添一列。

这一篇分前后两半，后一半回答前一半留下的问题：

1. **编程模型（谁指挥）**：RL 的一步写成程序是什么样。多数框架用的是 HybridFlow（verl 的论文）的**单控制器 + 多 worker 组**——一个进程写算法流程，每个作业交给一组 worker 去算。这样写有代价：控制器对 worker 组的每次调用，参数由控制器发出，返回值收回控制器。一步里生成、几次前向、更新各是一次调用，样本如果作为参数和返回值，就要在控制器上进出好几遍。
2. **样本通路（数据怎么走）**：样本存在哪、谁写哪一列、训练器怎么取。verl v1 把样本放在一个键值存储（TransferQueue）里，控制器调用 worker 组时只传键和标签，张量由用它的进程按键去取，前一半留下的代价就落不到控制器上。这条通路就是同步 ①。

这两半和选共置、分离还是异步无关：三种形态用的是同一份控制流和同一条样本通路，差别只在 worker 组落在哪些卡上（[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)）。

本篇的核心问题：

> **8B 推理场景的一步里，8192 条回答、6700 万个 token 的样本，从 64 个推理实例到训练器的各个 rank，要经过哪些进程？[^q0] 控制器上流过多少字节？[^q1]**

本篇沿用[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的符号与 8B 推理场景（$$B = 512$$、$$G = 16$$、$$\bar L = 8\text{K}$$、64 × H100）。源码引用以 verl v0.9.0 为准。

## 一、总览

### 1. 一条样本从采样到被训练经过谁

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：一条样本从采样到被训练经过的进程：张量存在 TransferQueue，调用里只传键与标签
flowchart TB
    ENG["<b>推理引擎（vLLM server）</b><br/>• 采样出回答的 token<br/>• 算 logits 时顺手得到推理侧 logprob"]
    AL["<b>AgentLoopWorker（CPU 侧 Ray actor）</b><br/>• 提交请求、收回回答<br/>• 每完成一条轨迹写进 TransferQueue"]
    subgraph TQ["TransferQueue（CPU 侧 Ray actor）"]
        direction LR
        META["<b>元数据服务</b><br/>键 → 标签、状态"]
        STORE["<b>存储单元</b><br/>键 → 张量字典"]
    end
    DRV["<b>driver（单控制器）</b><br/>• ReplayBuffer 只读标签，选出这一步要训练的组<br/>• 调用 worker 组时只传 KVBatchMeta（键 + 标签）<br/>• 自己读回结果列，做改名、优势与指标"]
    WK["<b>hybrid worker（每张卡一个进程）</b><br/>• 进方法时按键取自己那一片<br/>• 算完把新的列写回"]
    ENG -- "回答" --> AL
    AL -- "轨迹的张量与标签" --> TQ
    META -- "标签" --> DRV
    DRV -- "KVBatchMeta（Ray RPC）" --> WK
    STORE <-- "取输入，写回 log_probs、entropy" --> WK
    STORE <-. "读回结果列，写回 old_log_probs、ref_log_prob、advantages" .-> DRV
```

**说明**：

1. 推理引擎只管生成。回答由 `AgentLoopWorker` 收回，每完成一条轨迹写进 TransferQueue：张量进存储单元，状态标签进元数据服务。reward 由 `RewardWorker` 异步打分后写到同一个键上。
2. driver 上的 `ReplayBuffer` 只读标签，凑够 $$B$$ 个完成的组，返回一个 `KVBatchMeta`。driver 把它传给 worker 组，走的是 Ray RPC。
3. 每个 hybrid worker 进方法时按键从存储单元取自己那一片张量，算完把新的列（`log_probs`、`entropy`）写回去。模型的输入不经过 driver。
4. driver 自己也读列：把 worker 算出的 `log_probs` 改名成 `old_log_probs` / `ref_log_prob`，算 GRPO 的组内归一化优势，算指标。它读的是结果列，读完写回，不替 worker 转手。

### 2. 样本通路上的对象

| 对象 | 住在哪个进程 | 里面是什么 | 控制器能看见吗 |
|---|---|---|---|
| 回答的 token、推理侧 logprob | 先在推理引擎，再进存储单元 | 张量 | 调用里不带；算优势和指标时读回 |
| TransferQueue 的存储单元 | CPU 侧 Ray actor | 键 → 张量字典 | 按需读回结果列（logprob、mask、reward 等） |
| TransferQueue 的元数据服务 | CPU 侧 Ray actor | 键 → 标签、状态 | 能，`ReplayBuffer` 每轮来读 |
| `ReplayBuffer` | driver | 组的状态、取样与淘汰逻辑 | 它就在控制器里 |
| `KVBatchMeta` | driver 内存，随调用传给 worker | 键与标签 | 调用的参数和返回值只有它 |

Table: 样本通路上的五个对象：住在哪个进程、里面是什么、控制器怎么接触它

### 3. 本文的章节安排

前半（第二章）讲谁指挥，结尾留下单控制器的两个代价：数据经过控制器，每次调用是一个同步点。后半讲数据怎么走：第三至五章处理第一个代价（样本有哪些字段、存在哪、怎么取），第六章处理第二个，第七章给同步 ① 记账。

| 部分 | 章 | 内容 | 回答的问题 |
|---|---|---|---|
| 前半：谁指挥 | 二 | 编程模型 | 单控制器 + worker 组是什么，为什么换算法、换形态都不用改另一层，这样写的代价是什么 |
| 后半：数据怎么走 | 三 | 一条样本的字段 | 样本上有哪几列，各多少字节 |
| ^^ | 四 | TransferQueue | 样本存在哪，一步里谁读写哪一列，调用里传的是什么 |
| ^^ | 五 | `ReplayBuffer` | 训练器按什么单位取样，为什么样本通路不区分形态 |
| ^^ | 六 | rollout 的 server 模式 | 生成为什么不能是控制器的一次调用 |
| ^^ | 七 | 同步 ① 的账 | 字节、秒各多少，它贵在哪 |
| — | 八 | 小结 | 要点、源码位置、下一篇 |

Table: 本文的章节安排

## 二、编程模型：单控制器与 worker 组

### 1. 两种写法

把 RL 一步的数据流写成程序，有两种做法。**多控制器**（multi-controller，也叫 SPMD 全程）：每个 GPU 进程跑同一份代码，代码里既有生成又有训练，靠 rank 判断自己该做什么，进程之间用集合通信交换数据——预训练就是这样写的，DeepSpeed-Chat 的 RLHF 实现也是。**单控制器**（single-controller）：一个中心进程持有 RL 算法的数据流（先生成、再打分、再算优势、再更新），把每一段派给一组 worker 执行，worker 组内部仍是 SPMD 的分布式计算。

多控制器的问题在 RL 里特别突出：生成、参考前向、训练三段的并行配置不同（推理引擎 TP = 1 或 2，训练器 FSDP 或 TP × PP），同一份 SPMD 代码要在三种并行布局之间切换，每加一个角色（价值模型、奖励模型）或换一种算法（PPO → GRPO → 加蒸馏 teacher），rank 逻辑就要重写。HybridFlow（Sheng 等 2024，verl 的论文）的贡献是把两层分开：**算法的数据流在单控制器里、每个作业的分布式计算在各自的 worker 组里**，中间用一层"分发 / 收集"装饰器接起来。

### 2. HybridFlow 的三层

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200, "nodeSpacing": 16}}}%%
%% 图：HybridFlow 的三层：单控制器写算法流程，worker 组各自 SPMD，资源池决定共置与分离
flowchart TB
    subgraph C[单控制器（driver 进程）]
        direction LR
        S1[生成] --> S2[打分] --> S3[old / ref logprob] --> S4[优势] --> S5[更新] --> S6[同步权重]
    end
    subgraph WG[worker 组（各自 SPMD）]
        direction LR
        R["<b>rollout 组</b><br/>• vLLM / SGLang<br/>• TP × DP 实例"]
        A["<b>actor 组</b><br/>• FSDP / Megatron<br/>• TP × PP × DP"]
        F["<b>ref 组</b><br/>只前向"]
        M["<b>critic / RM 组</b><br/>若有"]
    end
    subgraph P[资源池（Ray placement group）]
        direction LR
        G1["<b>训练池</b><br/>共置时是全部 64 张卡"]
        G2["<b>rollout 池</b><br/>分离时才有"]
    end
    S1 -.派发.-> R
    S3 -.-> A
    S3 -.-> F
    S5 -.-> A
    S5 -.-> M
    S6 -.-> A
    S6 -.-> R
    A -.-> G1
    F -.-> G1
    M -.-> G1
    R -. 共置：与 actor 同一池 .-> G1
    R -. 分离：单独一池 .-> G2
```

**说明**：

- **控制器**只写算法：`generate → reward → old_log_prob → ref_log_prob → advantage → update_actor → update_weights`，每一步是对某个 worker 组的一次调用。verl v0.9 的 v1 trainer 里就是 `PPOTrainer._step_once()` 这十来行，三种 trainer 模式**共享这一份**。
- **worker 组**（`RayWorkerGroup`）是一组 Ray actor，每个 actor 是一个 GPU 进程；组内按 SPMD 跑 FSDP / Megatron 或推理引擎。控制器对组的一次调用被 `@register(dispatch_mode=...)` 装饰器展开：`ONE_TO_ALL` 把同一份参数广播给全组（比如"更新权重"），`DP_COMPUTE` 把一个 batch 按数据并行切给各 rank 再收回来（比如"算这批的 logprob"），`RANK_ZERO` 只发给一个 rank。算法代码不知道组里有几张卡、什么并行。
- **资源池**（`RayResourcePool`，底下是 Ray placement group）决定 worker 组落在哪些 GPU 上。**共置**就是几个角色映射到同一个资源池——verl 用 `create_colocated_worker_cls` 把 actor、rollout、ref 合成一个 worker 类放进同一组进程；**分离**就是给 rollout 单开一个池。三种形态的差别全部在这一层，[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)从这里接着讲。

### 3. 角色与组的映射

verl 里的角色（`Role`）与它们默认落在哪个组：

| 角色 | 做什么 | 默认组 | 共置 / 分离 |
|---|---|---|---|
| ActorRolloutRef | actor 训练 + rollout 引擎 + ref | 同一个 hybrid worker | 共置：三者一组进程 |
| Critic | 价值模型（PPO） | 独立 worker 组 | 与 actor 同池 |
| RewardModel | 奖励模型（若有） | 独立池或共置 | separate_async 下必须独立池 |
| Rollout（standalone） | 分离形态的推理实例 | 独立池，rollout.nnodes 指定 | 分离 / 异步 |

Table: verl 的角色与默认所在的组

`ActorRolloutRef` 是共置形态的具体形状：**一个进程里既有 FSDP 的 actor、又有 vLLM 引擎、还有 ref 模型**，三者轮流占显存，[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)讲这一块显存怎么换手。分离形态多出的是独立池上的 standalone rollout 实例，通过 checkpoint engine 跨机接收权重，这是[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)的内容。

### 4. 单控制器的两个代价

算法流程集中写在一个进程里，换来的是换算法、换形态互不干扰；付出的是控制器成了每次调用的必经之处。

| 代价 | 从哪来 | 本篇哪里处理 |
|---|---|---|
| 数据经过控制器 | 对 worker 组的一次调用，参数由控制器切分后发给各 rank，返回值收回控制器再拼起来。样本如果作为参数和返回值，生成、old logprob、ref logprob、更新每调一次就在控制器上进出一遍 | [第三章](#三一条样本长什么样)到[第五章](#五按组取样replaybuffer)：样本多大、存在哪、怎么取 |
| 每次调用是一个同步点 | 控制器发出一次调用，要等全组返回才发下一次 | [第六章](#六从一次调用到常驻服务rollout-的-server-模式) |

Table: 单控制器的两个代价，以及本篇后半在哪里处理

## 三、一条样本长什么样

一条样本是一条回答加上后面各个作业往它上面添的数。按 8B 推理场景算（一条回答平均 8K token）：

| 列 | 谁写的 | 一条回答多大 | 8192 条合计 |
|---|---|---|---|
| prompt 与回答的 token id | 推理引擎的采样器 | 8K × 4 字节 = 32 KB | 6700 万个 token id，几百 MB |
| 推理侧逐 token logprob | 推理引擎，算 logits 时顺手得到 | 8K × 4 字节 | 约 270 MB |
| mask、长度、结束原因 | `AgentLoopWorker` | 随 token 数 | — |
| reward（`rm_scores`） | 验证器 / 奖励服务算分，`AgentLoopWorker` 随轨迹写入 | 每条回答一个分数 | 8192 个分数 |
| `old_log_probs` | 训练器的一次前向算出，driver 改名写回 | 8K × 4 字节 | 约 270 MB |
| `ref_log_prob` | ref 的一次前向算出，driver 改名写回 | 8K × 4 字节 | 约 270 MB |
| `advantages`、`returns` | driver，组内归一化 | 由 reward 与 mask 算出 | — |

Table: 8B 推理场景下一条样本上的列：谁写的、多大

**说明**：

- 前四行在生成和打分结束时就有了；后三行是训练前的几次前向与一次归一化添上去的。同一批 token 上最后挂着三份 logprob。
- 合计几百 MB 到几 GB。和权重（$$2N = 16$$ GB）比小一个数量级，和 KV（9.33 TB）比可以忽略。
- 每一列的写入者都不一样，而且不在同一个进程里。所以样本不能是「某个进程内存里的一个对象」，得放在大家都够得着的地方——第四章。

## 四、张量不随调用走：TransferQueue

### 1. 数据随调用经过控制器的代价

单控制器的第一个代价是数据要在控制器与 worker 组之间搬运。一步的样本（8192 条 × 8K token 的 id、logprob、mask、reward）几百 MB 到几 GB，如果每一段都收回控制器再发出去，控制器成了瓶颈，Ray 的对象存储也会溢出（[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)的故障表里有这一条）。verl v1 的做法是 **TransferQueue**：样本以 key-value 形式存在分布式存储单元里，控制器只拿 `KVBatchMeta`——键与状态标签——worker 组按键自己去取。调用的参数和返回值里只有元数据。

### 2. 元数据服务与存储单元

TransferQueue 是一个外部包（`transfer_queue`，Ascend 开源）：一个**元数据服务**（键 → 标签、状态）加若干**存储单元**（键 → 张量字典），都是 Ray actor。一步里它被用到六次：

1. `tq.init(config.transfer_queue)` 起这些 actor；
2. `AgentLoopWorkerTQ` 把每条轨迹写进存储单元（`tq.async_kv_batch_put`），把组的状态标签写进元数据服务（`tq.async_kv_put`）；
3. `ReplayBuffer` 只查元数据服务，选出这一步要训练的键；
4. worker 组的方法被 `tqbridge` 装饰器（`verl/utils/transferqueue_utils.py`，由 `@register` 套上）包了一层：进函数前按键取出自己那一片张量，出函数后把输出写回；
5. driver 在自己要算东西的地方 `tq.kv_batch_get` 读回几列，算完 `tq.kv_batch_put` 写回（下一节的表）；
6. 步末 `tq.kv_clear`。

> [!NOTE] Java 经验参照：消息里只带 id，不带数据
>
> 控制器调用 worker 组时只传 `KVBatchMeta`（键与状态标签），张量留在存储单元里由 worker 按键自取——这就是把大对象放进共享存储、消息里只带一个 id 的老做法，目的一样：别让编排层变成数据瓶颈。不成立的地方在取的那一端。Java 里 `get(id)` 是一对一的，拿到的就是那个对象，失败就重试或报错；这里「按键自取」是几十个 GPU 进程同时去取**同一个键的不同切片**，键的分配必须和并行布局对得上——算错了不是找不到数据，是取到了别人该拿的那一片，静默地训错。所以这一层的接口不是 `get(id)`，而是「给我这个键里属于我这个 dp rank 的那一段」。

样本不随调用在 driver 与 worker 之间来回，是 verl v1 能把 `sync` 与异步两类 trainer 模式统一的前提——**异步的本质是样本的生产与消费解耦，解耦点就是这个 KV 存储**。

### 3. 调用里传的 KVBatchMeta，以及谁读写哪一列

控制器调用 worker 组时传的 `batch` 是 `KVBatchMeta`：`partition_id`（"train" / "val"）、`keys`（`{uid}_{session}_{index}` 列表）、`tags`（每条的元数据），另有 `fields`（这批数据的列名）和 `extra_info`（随调用带的开关，如采样温度）。张量在 TransferQueue 的存储单元里。worker 的方法进来时由 `tqbridge` 按键取出自己那一片，算完把新的列写回；`compute_log_prob` 这类逐条样本出结果的方法，返回给控制器的仍是 `KVBatchMeta`，`update_actor` 返回的是训练指标。

driver 自己也读列，但不是替 worker 转手：它读的是 worker 算出来的结果，用来改名、算优势、算指标。

![KVBatchMeta 与 TransferQueue 存储单元里的「键 × 列」表：谁在哪个阶段写哪一列](/img/in-post/rl-sample-path-record-columns.svg)

**说明**：

- driver 调用 worker 组时传的只有 `KVBatchMeta`：键、标签和几个开关。`keys` 里的每个键指向存储单元里的一行，张量都在那张表里。
- worker 的方法由 `tqbridge` 包着，进方法时按键取出要用的列，出方法时把输出的列写回。
- 表里的列分三拨写入：`AgentLoopWorker` 在 rollout 时写轨迹列和 `rm_scores`；hybrid worker 在第 4、5 阶段写 `log_probs`、`entropy`；driver 把结果读回来，写 `old_log_probs`、`ref_log_prob`、`advantages`、`returns`。
- `log_probs` 是暂存的一列：第 4 阶段写入的是当前策略的结果，覆盖 prompt 加回答整段，driver 截出回答段另存为 `old_log_probs`；第 5 阶段同一列被 ref 的结果覆盖，再另存为 `ref_log_prob`。

一步里各阶段读写哪些列（阶段编号是 `PPOTrainer._step_once` 的，列名是 verl v0.9.0 的字段名）：

| 阶段 | 谁在读写 | 读 | 写 |
|---|---|---|---|
| rollout（步前） | `AgentLoopWorker` | — | `prompts`、`responses`、`response_mask`、`rollout_log_probs` 等轨迹列；有奖励 worker 时连 `rm_scores` 一起写；组的状态标签 |
| 1 取样 | driver（`ReplayBuffer`） | 只读标签 | 返回 `KVBatchMeta` |
| 2 [可选] 共置 RM 打分（没有奖励 worker 时） | driver（`_compute_reward_colocate`） | `prompts`、`responses`、`raw_prompt` | `rm_scores` |
| 4 old_log_prob | hybrid worker（`compute_log_prob`） | 模型输入的各列 | `log_probs`、`entropy` |
| ^^ | driver | `log_probs`、`entropy`、`response_mask` | `old_log_probs`、`entropy` |
| 5 [可选] ref | hybrid worker 或 ref 组 | 模型输入的各列 | `log_probs`（覆盖第 4 阶段那一列） |
| ^^ | driver | `log_probs`、`response_mask` | `ref_log_prob` |
| 7 优势 | driver（`_compute_advantage`） | `uid`、`response_mask`、`rm_scores`、`rollout_log_probs`、`old_log_probs`、`ref_log_prob`、`values` | `advantages`、`returns` |
| 9 update_actor | hybrid worker（`update_actor`） | 训练要用的各列 | —（只更新参数） |
| 指标 | driver（`_compute_metrics`） | `prompts`、`responses`、`response_mask`、`advantages`、`returns`、`rm_scores` 等 | — |
| 步末 | driver | — | `kv_clear` 删掉这一步的全部键 |

Table: 一步里各阶段对 TransferQueue 列的读写

**说明**：

- worker 与 worker 之间、driver 与 worker 之间，调用里都不带张量。模型前向要的输入（token id、mask）由 worker 自己取，不经 driver。
- driver 读回的是逐 token 的结果列。8B 推理场景下这样的一列约 270 MB（按每 token 4 字节算），一步里 driver 读回十几列次，合计是几 GB 的量级（估算）。这些读发生在 CPU 侧，不占 GPU。
- 上表按默认配置（重算 `old_log_probs`）列。`rollout_correction.bypass_mode` 打开时不做第 4 阶段的前向，driver 直接把 `rollout_log_probs` 改名成 `old_log_probs`。

## 五、按组取样：ReplayBuffer

### 1. 键、标签与组状态

verl v1 的 `ReplayBuffer`（`verl/trainer/ppo/v1/replay_buffer.py`）建在 TransferQueue 上：推理侧完成一条进一条，训练侧取满一个 batch 训一次。键是 `{uid}_{session_id}_{index}`（prompt、GRPO 组内第几条、第几个输出），值是 token id / logprob / mask 等，**标签**（status、global_steps 等）单独存在元数据服务器上——训练器选样本只看标签，不搬数据。组的状态记在另一个键上：prompt 键 `{uid}` 的 `status` 依次是 `pending`、`running`、`finished` / `failure`；轨迹键的 `status` 只有 `success`。

### 2. GRPO 的组约束

GRPO 的组约束让缓冲以**组**为单位：一个 prompt 的 $$G$$ 条要全部结束（都成功记 `finished`，至少一条失败记 `failure`）才成为"终态组"，才可能被取（异步模式下 `failure` 组直接淘汰）；组内归一化的优势要 $$G$$ 条齐了才能算。所以缓冲的深度按组数计，一个组的完成时间由它最慢的那条决定——**组内的长尾**是任何形态都吞不掉的，异步也不例外（它比批的长尾小得多：$$G = 16$$ 条里最长的 vs 8192 条里最长的）。

### 3. 取样，以及为什么样本通路不区分形态

三种 trainer 模式（`sync`、`colocate_async`、`separate_async`）共用这一个 `ReplayBuffer`：

- agent loop 每完成一条轨迹，以 `{uid}_{session_id}_{index}` 为键写入，标签里的 `status` 是 `success`；同一 prompt 的 $$G$$ 条构成一个组，组的状态记在 prompt 键 `{uid}` 的标签上：`pending → running → finished / failure`；
- 训练器 `sample(global_steps, batch_size)` 取 $$B$$ 个**终态的组**（异步模式下 `failure` 组直接淘汰，只取 `finished` 的）；`sync` 模式下 staleness 策略是 NO-OP（严格 on-policy），异步模式下按 `max_off_policy_threshold`（默认 8 个版本）用 `drop`（丢弃跨度超过阈值的 `finished` 组、补发新 prompt）或 `wait`（阻塞到跨度已达阈值的在飞组完成、训练它而不丢）处理；
- DAPO 过滤（组内 reward 全同的组淘汰并补发）、失败组的处理都在同一个淘汰 / 补发矩阵里，[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的「样本缓冲」一章逐条讲。

也就是说，**样本通路不区分形态**——共置同步的"整批"只是"缓冲里恰好有 $$B$$ 个组、全部来自当前版本"的特例。这是 v1 统一 trainer 的核心设计：形态是资源池与钩子的事，控制流与样本通路只有一份。

## 六、从一次调用到常驻服务：rollout 的 server 模式

第二个代价是**同步点**：控制器发出一次调用要等全组返回，才发下一次。共置形态下这正好是它需要的（三段本来就要轮流）；异步形态下它是障碍——生成不能是"一次调用"，得是持续运行的服务。verl 的解法是把 rollout 做成 **server 模式**：推理引擎作为独立服务常驻，agent loop 通过 HTTP 提交请求、样本完成一条进一条 TransferQueue，控制器从 replay buffer 取满一个 batch 就训练。

持续生成之后样本会过期、缓冲要淘汰，这些是[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的内容；本篇只需要记住：**样本通路从一开始就是「生产者写、消费者按键取」的形状，同步形态只是其中生产与消费恰好对齐的那种用法**。

## 七、同步 ① 的账

| 账 | 同步 ①（样本进训练器） | 对照：同步 ②（权重回推理引擎） |
|---|---|---|
| 字节 | 几百 MB 到几 GB，走 CPU 内存 | $$2N = 16$$ GB，走 NVLink / 网络 |
| 机制 | 键值存取，调用里只传键 | 分片布局要重新映射 |
| 等待 | 严格 on-policy 下训练器等最后一条回答 | 推理引擎等新权重到位 |

Table: 两次同步在字节、机制与等待上的对照

**说明**：

- 同步 ① 的字节数可以忽略，搬运本身不花时间。
- 它贵在**等**：严格 on-policy 下，训练器要等这一步的全部 rollout 完成才能开始。8B 推理场景生成 602 秒，其中 196 秒是长尾——只剩少数几条长回答在生成，训练器在这段时间里什么都做不了。
- 这堵墙和样本存在哪无关，只和「取样条件是不是要求这一步的样本全部到齐」有关。把条件放松成「缓冲里有 $$B$$ 个完成的组就取」，墙就拆了，换来的是样本不再全部来自当前策略。

## 八、本文小结

### 1. 要点回顾

- **单控制器 + worker 组**把 RL 的一步分成两层：算法的数据流写在一个 driver 进程里，每个作业的分布式计算在各自的 worker 组里。换算法只改上层，换并行配置只改下层，换形态只改 worker 组到资源池的映射。代价有两个：每次调用的参数和返回值经过控制器，每次调用是一个同步点。
- 一条样本上的列由不同进程先后写入：推理引擎写 token 与推理侧 logprob，奖励服务写 reward，训练器与 ref 各写一份 logprob，driver 写优势。8B 推理场景合计几百 MB 到几 GB。
- 第一个代价由 **TransferQueue** 处理：元数据服务存键 → 标签，存储单元存键 → 张量。控制器调用 worker 组时只传 `KVBatchMeta`，worker 按键自取模型输入；driver 只读回结果列，用来改名、算优势和指标。
- **`ReplayBuffer` 以 GRPO 组为单位取样**：一个 prompt 的 $$G$$ 条全部结束才可取。三种 trainer 模式共用它，同步形态的「整批」只是「缓冲里恰好有 $$B$$ 个组、全部来自当前版本」的特例。
- 第二个代价由 **server 模式**处理：生成做成常驻服务，样本完成一条进一条，这是异步形态能成立的前提。
- 同步 ① 字节少、机制简单，贵在等待：严格 on-policy 下训练器等最后一条回答。

### 2. verl 源码位置

| 内容 | 位置 |
|---|---|
| `@register`、分发与收集模式 | `verl/single_controller/base/decorator.py` |
| `KVBatchMeta` 与张量的互换 | `verl/utils/transferqueue_utils.py` 的 `tqbridge` |
| worker 组的句柄、组方法的绑定 | `verl/single_controller/base/worker_group.py` |
| 资源池、Ray 上的 worker 组、角色合并 | `verl/single_controller/ray/base.py`（`RayResourcePool`、`RayWorkerGroup`、`create_colocated_worker_cls`） |
| 一步的控制流 | `verl/trainer/ppo/v1/trainer_base.py` 的 `PPOTrainer._step_once` |
| 取样、淘汰与补发 | `verl/trainer/ppo/v1/replay_buffer.py` |
| 轨迹写入 | `verl/trainer/ppo/v1/agent_loop_tq.py` 的 `AgentLoopWorkerTQ` |
| 样本存储 | 外部包 `transfer_queue` |

Table: 编程模型与样本通路在 verl v0.9.0 里的位置

这些类怎样连成一步，在[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html)里顺着代码走一遍。

### 3. 下一篇

两次同步讲完了一次。另一次的字节数大十倍，但难处不在字节：训练器里的权重按训练的并行方式切成分片，推理引擎里的权重按推理的并行方式切成另一种分片，名字、形状、切法都对不上。

> **训练器是 Megatron TP=4、PP=2、EP=8 的 671B MoE，推理引擎是 vLLM TP=8、EP=4 的 FP8 副本，两边在不同机器。一次同步要做哪几步映射、传多少字节、走哪条链路、至少几秒？增量同步能省多少？**

下一篇：权重同步——从训练分片到推理分片。

**实践建议**：读 `verl/single_controller/` 的四个文件，找出 `update_actor`、`compute_log_prob`、`update_weights` 各用的是哪种分发模式；再在 8 卡上用 `sync` 模式跑几步，在 `_step_once` 里打印传给 worker 组的 `batch`，确认它是 `KVBatchMeta` 而不是张量，再数一数 `_compute_advantage` 里 `tq.kv_batch_get` 取了哪几列。

## 九、自测

1. 单控制器的写法里，换一种 RL 算法（PPO 换成 GRPO）和换一种并行配置（训练器 TP 从 1 改成 2）各改哪一层？

   <details markdown="1"><summary>答案</summary>

   换算法只改控制器里的数据流（哪几步、什么顺序）；换并行配置只改对应 worker 组内部，控制器对组的调用不变。多控制器写法下两者都要改同一份带 rank 判断的 SPMD 代码。

   </details>

2. 8B 推理场景下，一步的样本大约多大？和同步 ② 的权重比差多少？

   <details markdown="1"><summary>答案</summary>

   8192 条 × 8K token：token id 每条 32 KB、合计几百 MB，每份 logprob 约 270 MB，整体几百 MB 到几 GB。权重是 $$2N = 16$$ GB，样本比它小一个数量级。

   </details>

3. verl v1 里，控制器调用 `update_actor` 时传给 worker 组的是什么？张量在哪？

   <details markdown="1"><summary>答案</summary>

   传的是 `KVBatchMeta`：`partition_id`、键的列表和标签。张量在 TransferQueue 的存储单元里，每个 worker 进方法时由 `tqbridge` 按键取出自己那一片。

   </details>

4. 一步里 driver 读不读张量？读的是什么？

   <details markdown="1"><summary>答案</summary>

   读，但只读结果列，不替 worker 转手输入：worker 算完 `log_probs` 后 driver 读回来改名成 `old_log_probs` / `ref_log_prob`；算优势时读 `rm_scores`、几份 logprob 和 `response_mask`，写回 `advantages`、`returns`；算指标时再读一次。模型前向的输入由 worker 自己按键取。

   </details>

5. 为什么 `ReplayBuffer` 以组而不是以单条回答为单位取样？这带来什么等待？

   <details markdown="1"><summary>答案</summary>

   GRPO 的优势是组内归一化的，一个 prompt 的 $$G$$ 条回答要齐了才能算。所以一个组的完成时间由它最慢的那条决定，这段组内的长尾任何形态都要等；它比整批的长尾小得多（$$G = 16$$ 条里最长的，对 8192 条里最长的）。

   </details>

6. 同步 ① 的字节数可以忽略，为什么它仍然是一步里的一堵墙？

   <details markdown="1"><summary>答案</summary>

   严格 on-policy 下取样条件是这一步的样本全部到齐，训练器要等最后一条回答。8B 推理场景生成 602 秒里有 196 秒是长尾，这段时间训练器闲着。墙来自取样条件，不来自搬运。

   </details>

[^q0]: 四类进程。推理引擎生成回答；`AgentLoopWorker`（CPU 侧 Ray actor）收回回答，把每条轨迹 `kv_put` 进 TransferQueue；driver 上的 `ReplayBuffer` 只读元数据服务里的标签，凑够 $$B$$ 个完成的组，把 `KVBatchMeta` 经 Ray RPC 传给 worker 组；每个 hybrid worker 按键从存储单元取自己那一片，算完写回新的列。详见[第一章](#一总览)、[第四章](#四张量不随调用走transferqueue)。
[^q1]: 分两种。调用里流过的只有 `KVBatchMeta`，也就是键与标签，样本的张量（几百 MB 到几 GB）不随调用走，模型输入由 worker 自己取。driver 自己要算的东西会读回结果列：改名 `old_log_probs` / `ref_log_prob`、算优势、算指标，每列约 270 MB，一步合计几 GB 的量级（估算）。详见[第三章](#三一条样本长什么样)、[第四章](#四张量不随调用走transferqueue)。
