---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（03）：样本通路——TransferQueue、ReplayBuffer 与同步 ①"
subtitle: "The Sample Path: TransferQueue, ReplayBuffer and the First Sync"
tags: [RL, verl, Ray, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：源码引用以 verl v0.10.0（2026-12-03 发布）和 TransferQueue 0.1.12 为准，发布于本文日期之后。这一版的 verl 只剩经过 TransferQueue 的 trainer；存储单元默认不再限制条数。

[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html)把一步 RL 拆成三个作业加两次同步，[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)讲了谁来指挥它们：单控制器写算法流程，每个作业交给一组 worker 去算。它留下了[单控制器的两个代价](/rl-programming-model-separating-control-plane-and-data-plane.html#5-留下的两个代价)：

1. **数据经过控制器**：控制器对 worker 组的每次调用，参数由控制器发出，返回值收回控制器。一步里生成、几次前向、更新各是一次调用，样本如果作为参数和返回值，就要在控制器上进出好几遍。
2. **每次调用是一个同步点**：控制器要等全组返回才发下一次调用，生成没法一直跑下去。

这一篇讲**同步 ①**——样本从推理引擎进训练器——具体走哪条路，以及这条路怎样绕开这两个代价。8B 推理场景的一步有 8192 条回答、6700 万个 token，加上每个 token 的 logprob、mask 和每条回答的 reward，几百 MB 到几 GB；它们由 64 个推理实例产生，被训练器的 64 个 rank 消费，中间还要经过两到三次前向，每次都往样本上添一列。

verl 的做法有三处：样本放在一个键值存储（TransferQueue）里，控制器调用 worker 组时只传键和标签，张量由用它的进程按键去取；训练器经 ReplayBuffer 按 GRPO 组取样；生成做成常驻服务（server 模式），样本完成一条进一条。这条通路和选共置、分离还是异步无关：三种形态用的是同一条样本通路，差别只在 worker 组落在哪些卡上（[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)）。

本篇的核心问题：

> **8B 推理场景的一步里，8192 条回答、6700 万个 token 的样本，从 64 个推理实例到训练器的各个 rank，要经过哪些进程？[^q0] 控制器上流过多少字节？[^q1]**

本篇沿用[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html#1-从一道题放大到一步)的符号与 8B 推理场景（$$B = 512$$、$$G = 16$$、$$\bar L = 8\text{K}$$、64 × H100）。源码引用以 verl v0.10.0 为准。

## 一、总览

本篇按**单控制器的两个代价**组织：第二章先列出样本上有哪些列；第三、四章处理第一个代价（数据经过控制器），样本存进 TransferQueue、按组经 ReplayBuffer 取样；第五章处理第二个代价（每次调用是同步点），生成变成常驻服务；第六章给同步 ① 记账。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先看样本有哪些列，再依次绕开单控制器的两个代价，最后给同步 ① 记账
flowchart TB
    C2["<b>一条样本长什么样（第二章）</b><br/>• 每一列由谁写<br/>• 一条回答、8192 条各多少字节"]
    subgraph COST1["代价一：数据经过控制器（第三、四章）"]
        direction TB
        C3["<b>TransferQueue（第三章）</b><br/>• 样本随调用走：整批张量经过控制器<br/>• 元数据服务与存储单元<br/>• 调用里只传 KVBatchMeta"]
        C4["<b>ReplayBuffer（第四章）</b><br/>• 键与标签，组的状态<br/>• GRPO 的组约束<br/>• 样本通路不区分形态"]
        C3 -- "样本存进去了，训练器按什么单位取" --> C4
    end
    C5["<b>rollout 的 server 模式（第五章）</b><br/>• 生成作为一次阻塞调用<br/>• verl：提交即返回，等待挪到取样<br/>• 三种模式在哪里等"]
    C6["<b>同步 ① 的账（第六章）</b><br/>• 字节与等待<br/>• 存储单元要放多少主机内存"]
    C2 -- "这些列在进程之间怎么走" --> C3
    C4 -- "代价二：每次调用是同步点" --> C5
    C5 -- "通路定了，算字节与秒" --> C6
    classDef cost1 fill:#e3f2fd,stroke:#1565c0;
    classDef cost2 fill:#fff8e1,stroke:#f9a825;
    classDef acct fill:#f5f5f5,stroke:#616161;
    class C3,C4 cost1;
    class C5 cost2;
    class C2,C6 acct;
```

**说明**：

- **样本的字段**：一条回答加上各个作业往上添的列（logprob、mask、reward 等），8192 条合计的字节数（[第二章](#二一条样本长什么样)）。
- **TransferQueue**：样本随调用走时，每步整批张量进出控制器好几遍；verl 把张量存进键值存储，调用里只传键和标签，worker 按键取自己那一片（[第三章](#三张量不随调用走transferqueue)）。
- **ReplayBuffer**：driver 只读标签，按 GRPO 组凑够一批再取；组的状态由谁改，为什么共置、分离、异步用同一条通路（[第四章](#四按组取样replaybuffer)）。
- **server 模式**：生成从控制器的一次阻塞调用变成提交即返回的常驻服务，等待挪到取样那一侧（[第五章](#五从一次调用到常驻服务rollout-的-server-模式)）。
- **同步 ① 的账**：这一步的字节与等待各多少、贵在哪，TransferQueue 的存储单元要多少主机内存（[第六章](#六同步--的账)）。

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

1. 推理引擎只管生成。回答由 `AgentLoopWorker` 收回，每完成一条轨迹写进 TransferQueue：张量进存储单元，状态标签进元数据服务。reward 在写入之前由奖励 worker（reward loop）算好，随轨迹一起写入。
2. driver 上的 `ReplayBuffer` 只读标签，凑够 $$B$$ 个完成的组，返回一个 `KVBatchMeta`。driver 把它传给 worker 组，走的是 Ray RPC。
3. 每个 hybrid worker 进方法时按键从存储单元取自己那一片张量，算完把新的列（`log_probs`、`entropy`）写回去。模型的输入不经过 driver。
4. driver 自己也读列：把 worker 算出的 `log_probs` 改名成 `old_log_probs` / `ref_log_prob`，算 GRPO 的组内归一化优势，算指标。它读的是结果列，读完写回，不替 worker 转手。

### 2. 样本通路上的对象

| 对象 | 住在哪个进程 | 里面是什么 | 控制器能看见吗 |
|---|---|---|---|
| 回答的 token、推理侧 logprob | 先在推理引擎，再进存储单元 | 张量 | 调用里不带；算优势和指标时读回 |
| TransferQueue 的存储单元 | CPU 侧进程，由 Ray 启动，读写走 ZMQ | 键 → 张量字典 | 按需读回结果列（logprob、mask、reward 等） |
| TransferQueue 的元数据服务 | CPU 侧 Ray actor | 键 → 标签、状态 | 能，`ReplayBuffer` 每轮来读 |
| `ReplayBuffer` | driver | 组的状态、取样与淘汰逻辑 | 它就在控制器里 |
| `KVBatchMeta` | driver 内存，随调用传给 worker（切分时先转成同样只有键的 `BatchMeta`） | 键与标签 | 调用的参数和返回值只有它 |

Table: 样本通路上的五个对象：住在哪个进程、里面是什么、控制器怎么接触它

### 3. 本文的章节安排

先看一条样本上有哪些列（第二章），再看第一个代价怎么处理：样本随调用走时整批张量怎样经过控制器，verl 把样本存在哪、谁读写哪一列（第三章），一个组从提交到被取走经过哪些状态（第四章）；然后是第二个代价：生成怎样从一次阻塞调用变成提交即返回的常驻服务（第五章）；最后给同步 ① 记账，包括存储单元要放多少（第六章）。

| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | 一条样本的字段 | 样本上有哪几列，各多少字节 |
| 三 | TransferQueue | 样本随调用走，每步经过控制器多少字节；verl 把样本存在哪，一步里谁读写哪一列，调用里传的是什么 |
| 四 | `ReplayBuffer` | 键上存什么，一个组的状态由谁改，训练器按什么单位取样，为什么样本通路不区分形态 |
| 五 | rollout 的 server 模式 | 生成为什么不能是控制器的一次阻塞调用；一条 prompt 从提交到写进 TransferQueue 经过哪些组件 |
| 六 | 同步 ① 的账 | 字节、秒各多少，它贵在哪；TransferQueue 要多少主机内存 |
| 七 | 小结 | 要点、源码位置、下一篇 |
| 八 | 自测 | — |

Table: 本文的章节安排

## 二、一条样本长什么样

一条样本是一条回答加上后面各个作业往它上面添的数。按 8B 推理场景算（一条回答平均 8K token）：

| 列 | 谁写的 | 一条回答多大 | 8192 条合计 |
|---|---|---|---|
| prompt 与回答的 token id | 推理引擎的采样器 | 8K × 8 字节（int64）= 64 KB | 6700 万个 token id，约 540 MB；verl 存两遍 |
| 推理侧逐 token logprob | 推理引擎，算 logits 时顺手得到 | 8K × 4 字节 | 约 270 MB |
| mask、长度、结束原因 | `AgentLoopWorker` | 随 token 数 | — |
| reward（`rm_scores`） | 验证器 / 奖励服务算分，`AgentLoopWorker` 随轨迹写入 | 每条回答一个分数，存成和回答等长的一列：分数放在最后一个 token，其余填 0 | 约 270 MB |
| `old_log_probs` | 训练器的一次前向算出，driver 改名写回 | 8K × 4 字节 | 约 270 MB |
| `ref_log_prob` | ref 的一次前向算出，driver 改名写回 | 8K × 4 字节 | 约 270 MB |
| `advantages`、`returns` | driver，组内归一化 | 由 reward 与 mask 算出 | — |

Table: 8B 推理场景下一条样本上的列：谁写的、多大

**说明**：

- 前四行在生成和打分结束时就有了；后三行是训练前的几次前向与一次归一化添上去的。同一批 token 上最后挂着三份 logprob。
- 训练非要不可的只有 token id 和一份 logprob，按 4 字节的 id 算约 0.5 GB；verl 连同位置、mask 等列实际存 3.3–5.0 GB（[第六章](#六同步--的账)）。权重（verl 的 FSDP 训练侧默认按 fp32 发，$$4N = 32$$ GB）是它的 6–10 倍，和 KV（9.33 TB）比可以忽略。
- 每一列的写入者都不一样，而且不在同一个进程里。所以样本不能是「某个进程内存里的一个对象」，得放在大家都够得着的地方——第三章。

## 三、张量不随调用走：TransferQueue

### 1. 样本随调用走：整批张量经过控制器

单控制器最直接的写法，是把样本作为调用的参数和返回值，OpenRLHF v0.12.0 和 NeMo RL v0.8.0 的默认配置都属于这一类。用 verl 的数据结构和分发函数来写，一步里是这样传的：

1. **生成**：driver 调一次生成，把按 $$G$$ 复制好的 8192 行切给各个 agent loop worker，等全部回答写完，`DataProto.concat` 拼成整批收回 driver。
2. **old logprob、ref logprob、更新**：每次调用前，driver 把整批 `DataProto` 转成 `TensorDict`、去掉 padding，作为参数发出去；分发函数（`make_nd_compute_dataproto_dispatch_fn`）按数据并行切成几片，经 Ray 的对象存储送到各 rank；返回的 `log_probs` 收回 driver，补回 padding，再 `union` 进整批。
3. **优势**：在 driver 上算，整批就在它的内存里。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：两种样本通路：样本随调用走时整批张量每次进出 driver，verl 的调用里只有键与标签
flowchart LR
    subgraph OLD["样本随调用走"]
        direction TB
        AL1["<b>agent loop worker</b><br/>写完整批才返回"]
        D1["<b>driver</b><br/>• 内存里放着整批 DataProto<br/>• 优势在这里算"]
        W1["<b>worker 组</b><br/>old logprob、ref、更新"]
        AL1 -- "整批轨迹，约 3 GB" --> D1
        D1 -- "整批 TensorDict，三次，每次约 3 GB 起" --> W1
        W1 -- "log_probs 等结果列" --> D1
    end
    subgraph NEW["verl（PPOTrainer + TransferQueue）"]
        direction TB
        AL2["<b>AgentLoopWorkerTQ</b><br/>每完成一条写一条"]
        TQ2["<b>TransferQueue</b><br/>• 元数据服务：键 → 标签<br/>• 存储单元：键 → 张量"]
        D2["<b>driver</b><br/>• 只拿键与标签<br/>• 读回结果列算优势、指标"]
        W2["<b>worker 组</b><br/>按键自取输入，写回结果列"]
        AL2 -- "轨迹" --> TQ2
        TQ2 -- "标签" --> D2
        D2 -- "KVBatchMeta" --> W2
        W2 <-- "ZMQ" --> TQ2
        D2 <-. "结果列，约 8 GB" .-> TQ2
    end
    OLD ~~~ NEW
```

**说明**：

- 左边的每条实线都带着张量，走 Ray 的对象存储；右边 driver 与 worker 之间只有键与标签，张量在 worker、driver 与存储单元之间直接走 ZMQ。
- 右边 driver 读回的是算优势和指标要用的列（第 3 节的表），worker 前向的输入不由它转手。

按 8B 推理场景估算一步经过 driver 的字节（每条 prompt 500 token、回答 8192 token；token id、位置、mask 按 int64，logprob 一类的列按 fp32，一列约 270–285 MB）：

| 调用 | 样本随调用走 | verl（TransferQueue） |
|---|---|---|
| 生成 | 收回整批：prompt 与回答的 token id、`input_ids`、`attention_mask`、`position_ids`、`response_mask`、推理侧 logprob，约 3.1 GB | 不经过 driver |
| old logprob | 发出整批约 3.1 GB，收回 `log_probs`、`entropy` 约 0.6 GB | 只发 `KVBatchMeta`；读回 5 列、写回 2 列，约 2.4 GB |
| ref logprob | 发出整批约 3.1 GB，收回约 0.3 GB | 读回、写回约 1.1 GB |
| 优势 | 在 driver 内存里算 | 读回 `response_mask`、`rm_scores` 和三份 logprob，写回 `advantages`、`returns`、`response_mask`，约 2.7 GB |
| 更新 | 发出整批，再加上几份 logprob 和优势，约 4.2 GB | 只发 `KVBatchMeta` |
| 指标 | 在 driver 内存里算 | 读回约 1.9 GB |
| 合计 | 约 14 GB，driver 一直拿着整批 | 约 8 GB，都是 driver 自己要用的列，不转手模型输入 |

Table: 8B 推理场景一步经过 driver 的字节：样本随调用走与 TransferQueue（估算）

**说明**：

- 字节数只少了四成多。TransferQueue 改变更大的是另外三点：模型的输入（token id、位置，最大的几列）不再经过 driver；张量不走 Ray 的对象存储（它会溢出，[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)的故障表里有这一条）；生成不必整批收回，样本完成一条就能被取到（第五章）。
- 样本随调用走时，它在 driver 内存中是一个对象；在 TransferQueue 里它是存储单元里的一行，谁用谁去取。下面两节讲这一行存在哪、谁读写哪一列。

### 2. 元数据服务与存储单元

TransferQueue 是一个外部包（`transfer_queue`，Ascend 开源）：一个**元数据服务**（键 → 标签、状态）加若干**存储单元**（键 → 张量字典）。两者都由 Ray 启动（`TransferQueueController`、`SimpleStorageUnit`，各占 1 个 CPU），读写走它们自己的 ZMQ 套接字，不经过 Ray 的对象存储。一步里它被用到六次：

1. `tq.init(config.transfer_queue)` 起这些 actor；
2. `AgentLoopWorkerTQ` 把每条轨迹写进存储单元（`tq.async_kv_batch_put`），把组的状态标签写进元数据服务（`tq.async_kv_put`）；
3. `ReplayBuffer` 只查元数据服务，选出这一步要训练的键；
4. worker 组的方法被 `tqbridge` 装饰器（`verl/utils/transferqueue_utils.py`，由 `@register` 套上）包了一层：进函数前按键取出自己那一片张量，出函数后把输出写回；
5. driver 在自己要算东西的地方 `tq.kv_batch_get` 读回几列，算完 `tq.kv_batch_put` 写回（下一节的表）；
6. 步末 `tq.kv_clear`。

> [!NOTE] Java 经验参照：消息里只带 id，不带数据
>
> 控制器调用 worker 组时只传 `KVBatchMeta`（键与状态标签），张量留在存储单元里由 worker 按键自取——这就是把大对象放进共享存储、消息里只带一个 id 的老做法，目的一样：别让编排层变成数据瓶颈。不成立的地方在取的那一端。Java 里 `get(id)` 是一对一的，拿到的就是那个对象，失败就重试或报错；这里一批键要先按数据并行切成几份：不同 dp rank 拿**不同的键**，各取整行；同一个 dp 组里的几个 TP rank 拿**相同的键**，取相同的行。键的分配必须和并行布局对得上——分错了不是找不到数据，是取到了别的 rank 该训的样本，静默地训错。所以这一步不由 worker 自己决定，而由分发函数（`make_nd_compute_dataproto_dispatch_fn`）按 dp rank 切键列表。

样本不随调用在 driver 与 worker 之间来回，是 verl 能把 `sync` 与异步两类 trainer 模式统一的前提——**异步的本质是样本的生产与消费解耦，解耦点就是这个 KV 存储**。

### 3. 调用里传的 KVBatchMeta，以及谁读写哪一列

控制器调用 worker 组时传的 `batch` 是 `KVBatchMeta`：`partition_id`（"train" / "val"）、`keys`（`{uid}_{session}_{index}` 列表）、`tags`（每条的元数据），另有 `fields`（这批数据的列名）和 `extra_info`（随调用带的开关，如采样温度）。张量在 TransferQueue 的存储单元里。worker 的方法进来时由 `tqbridge` 按键取出自己那一片，算完把新的列写回；`compute_log_prob` 这类逐条样本出结果的方法，返回给控制器的仍是 `KVBatchMeta`，`update_actor` 返回的是训练指标。

driver 自己也读列，但不是替 worker 转手：它读的是 worker 算出来的结果，用来改名、算优势、算指标。

![KVBatchMeta 与 TransferQueue 存储单元里的「键 × 列」表：谁在哪个阶段写哪一列](/img/in-post/rl-sample-path-record-columns.svg)

**说明**：

- driver 调用 worker 组时传的只有 `KVBatchMeta`：键、标签和几个开关。`keys` 里的每个键指向存储单元里的一行，张量都在那张表里。
- worker 的方法由 `tqbridge` 包着，进方法时按键取出要用的列，出方法时把输出的列写回。
- 表里的列分三拨写入：`AgentLoopWorker` 在 rollout 时写轨迹列和 `rm_scores`；hybrid worker 在第 4、5 阶段写 `log_probs`、`entropy`；driver 把结果读回来，写 `old_log_probs`、`ref_log_prob`、`advantages`、`returns`。
- `log_probs` 是暂存的一列：第 4 阶段写入的是当前策略的结果，覆盖 prompt 加回答整段，driver 截出回答段另存为 `old_log_probs`；第 5 阶段同一列被 ref 的结果覆盖，再另存为 `ref_log_prob`。

一步里各阶段读写哪些列（阶段编号是 `PPOTrainer._step_once` 的，列名是 verl v0.10.0 的字段名）：

| 阶段 | 谁在读写 | 读 | 写 |
|---|---|---|---|
| rollout（步前） | `AgentLoopWorker` | — | `prompts`、`responses`、`response_mask`、`rollout_log_probs` 等轨迹列；有奖励 worker 时连 `rm_scores` 一起写；组的状态标签 |
| 1 取样 | driver（`ReplayBuffer`） | 只读标签 | 返回 `KVBatchMeta` |
| 2 [可选] 共置 RM 打分（没有奖励 worker 时） | driver（`_compute_reward_colocate`） | `prompts`、`responses`、`raw_prompt` | `rm_scores` |
| 4 old_log_prob | hybrid worker（`compute_log_prob`） | 模型输入的各列 | `log_probs`、`entropy` |
| ^^ | driver | `log_probs`、`entropy`、`response_mask`，加上 `responses`、`rollout_log_probs`（算训推 logprob 差的指标） | `old_log_probs`、`entropy` |
| 5 [可选] ref | hybrid worker 或 ref 组 | 模型输入的各列 | `log_probs`（覆盖第 4 阶段那一列） |
| ^^ | driver | `log_probs`、`response_mask` | `ref_log_prob` |
| 7 优势 | driver（`_compute_advantage`） | `uid`、`response_mask`、`rm_scores`、`rollout_log_probs`、`old_log_probs`、`ref_log_prob`；有 critic 时加 `values` | `advantages`、`returns`、`response_mask` |
| 9 update_actor | hybrid worker（`update_actor`） | 训练要用的各列 | —（只更新参数） |
| 指标 | driver（`_compute_metrics`） | `prompts`、`responses`、`response_mask`、`advantages`、`returns`、`rm_scores`、`num_turns` | — |
| 步末 | driver | — | `kv_clear` 删掉这一步的全部键 |

Table: 一步里各阶段对 TransferQueue 列的读写

**说明**：

- worker 与 worker 之间、driver 与 worker 之间，调用里都不带张量。模型前向要的输入（token id、mask）由 worker 自己取，不经 driver。
- driver 读回的是逐 token 的结果列。8B 推理场景下 fp32 的一列约 270 MB，int64 的一列（`responses`、`response_mask`）约 540 MB，一步里读回加写回约 8 GB（估算）。这些读发生在 CPU 侧，不占 GPU。
- 上表按默认配置（重算 `old_log_probs`、`calculate_log_probs` 打开）列。第 7 阶段写回 `response_mask`，是因为 rollout correction 的拒绝采样可能改它。`rollout_correction.bypass_mode` 打开时不做第 4 阶段的前向，driver 直接把 `rollout_log_probs` 改名成 `old_log_probs`。

{% include anim.html name="rl-sample-path-transferqueue-and-replay-buffer-columns-steps" title="一步里各阶段往「键 × 列」表里读写的逐步演示（缩小为一个组 2 条回答、prompt 2 个 token、回答 3 个 token）" %}

## 四、按组取样：ReplayBuffer

### 1. 键与标签

verl 的 `ReplayBuffer`（`verl/trainer/ppo/v1/replay_buffer.py`）建在 TransferQueue 上：推理侧完成一条进一条，训练侧取满一个 batch 训一次。训练器选样本只看元数据服务里的标签，不搬数据。键有两种：

| 键 | 格式 | 标签 | 值（存储单元里） |
|---|---|---|---|
| prompt 键 | `{uid}`，`uid` 是取 prompt 时生成的 uuid4 | `is_prompt`、`status`、`global_steps`（提交时的步号） | 异步模式下存 prompt 的字段，补发、重发时用；同步模式下只有标签 |
| 轨迹键 | `{uid}_{session_id}_{index}`：哪个 prompt、组内第几条（0 到 $$G-1$$）、agent loop 的第几个输出 | `status`（只有 `success`）、`prompt_len`、`response_len`、`seq_len`、`global_steps`、`min_global_steps`、`max_global_steps` | token id、mask、推理侧 logprob、reward 等，即第二章的列 |

Table: ReplayBuffer 的两种键：格式、标签与值

**说明**：

- prompt 键的 `status` 就是这个组的状态。轨迹键没有失败状态：出错的 session 不写轨迹键。
- 过期按 prompt 键的 `global_steps` 算（当前步号 − 提交时的步号 + 1）。轨迹键上的 `min_global_steps` / `max_global_steps` 记的是生成这条轨迹时权重的起止版本，`ReplayBuffer` 自己不读。

### 2. 一个组从提交到被取走

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：一个 GRPO 组的 prompt 键在 verl 里的状态，以及每一步由谁写
flowchart TB
    PEND["<b>pending</b><br/>• driver 的 _submit_batch_to_rollout 写入<br/>• 标签带上提交时的 global_steps"]
    RUN["<b>running</b><br/>• AgentLoopWorkerTQ._run_prompt 开始时写入<br/>• 随后起 G 个 session"]
    TRAJ["<b>轨迹键 {uid}_{session_id}_{index}</b><br/>• 每个 session 结束时写入，status = success<br/>• 不等同组的其他 session"]
    FIN["<b>finished</b><br/>G 个 session 都成功"]
    FAIL["<b>failure</b><br/>至少一个 session 出错"]
    TAKE["<b>被取走</b><br/>• ReplayBuffer.sample 选中这个组<br/>• 删掉 prompt 键，返回它的全部轨迹键"]
    CLR["<b>步末清除</b><br/>PPOTrainer.fit 里 tq.kv_clear 删掉这一步的轨迹键"]
    PEND --> RUN
    RUN -- "每个 session 结束" --> TRAJ
    RUN -- "G 个都结束" --> FIN
    RUN -- "G 个都结束" --> FAIL
    FIN --> TAKE
    FAIL -- "sync 模式：默认也可取" --> TAKE
    TAKE --> CLR
```

**说明**：

- 写状态的有两方：driver 只写 `pending`，`running`、`finished`、`failure` 都由 agent loop worker 写。
- `sync` 模式下 `failure` 组默认也可取，缺的轨迹在下游补 padding；打开 `sync_refill_failed_groups` 时，一条轨迹也没有的失败组会补发。异步模式下 `failure` 组一律淘汰、补发，过期组按策略淘汰或等待，过程见[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的「样本缓冲」一章。
- prompt 键在取样时就删掉了，轨迹键留到步末，训练完一起删。

{% include anim.html name="rl-sample-path-transferqueue-and-replay-buffer-group-steps" title="sync 模式下两个组从提交到被取走的逐步演示（缩小为 B = 2、G = 4）" %}

### 3. GRPO 的组约束

GRPO 的组约束让缓冲以**组**为单位：一个 prompt 的 $$G$$ 条要全部结束才成为「终态组」，才可能被取；组内归一化的优势要 $$G$$ 条齐了才能算。所以缓冲的深度按组数计，一个组的完成时间由它最慢的那条决定——**组内的长尾**是任何形态都吞不掉的，异步也不例外（它比批的长尾小得多：$$G = 16$$ 条里最长的 vs 8192 条里最长的）。

### 4. 取样，以及为什么样本通路不区分形态

三种 trainer 模式（`sync`、`colocate_async`、`separate_async`）共用一套取样逻辑：`sync` 用 `ReplayBuffer`，两种异步模式用它的子类 `ReplayBufferAsync`。

- `sample(global_steps, partition_id, batch_size)` 每隔 `trainer.v1.sampler.poll_interval`（默认 2 秒）读一次全部标签（`tq.kv_list`），从终态的组里按提交步号从旧到新挑 $$B$$ 个，返回这些组的全部轨迹键（一个 `KVBatchMeta`）。
- `sync` 模式下过期策略不起作用（严格 on-policy）；异步模式下按 `trainer.v1.sampler.max_off_policy_threshold`（默认 8 个版本，设成 `null` 就不管过期）用 `drop`（默认，丢弃跨度超过阈值的 `finished` 组、补发新 prompt）或 `wait`（阻塞到跨度已达阈值的在飞组完成、训练它而不丢）处理。
- DAPO 过滤（组内 reward 全同的组淘汰并补发）、失败组的处理都在同一个淘汰 / 补发矩阵里，[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的「样本缓冲」一章逐条讲。

也就是说，**样本通路不区分形态**——共置同步的「整批」只是「缓冲里恰好有 $$B$$ 个组、全部来自当前版本」的特例。这是 verl 统一 trainer 的核心设计：形态是资源池与钩子的事，控制流与样本通路只有一份。

## 五、从一次调用到常驻服务：rollout 的 server 模式

第二个代价是**同步点**：控制器发出一次调用要等全组返回，才发下一次。共置形态下这正好是它需要的（三段本来就要轮流）；异步形态下它是障碍——生成不能是「一次调用」，得是持续运行的服务。

### 1. 生成作为一次阻塞调用

把生成写成控制器的一次调用，driver 就要把 8192 行切给各个 agent loop worker，等所有 worker 返回，再拼成整批。verl 的基类 `AgentLoopManager.generate_sequences` 就是这个写法（`asyncio.gather` 加 `DataProto.concat`）。这次调用要等最后一条回答写完才返回。返回之前 driver 发不了下一个调用，训练器也拿不到任何一条样本，哪怕其余 8191 条早已写完。8B 推理场景生成 602 秒，最后 196 秒只剩少数长回答在跑（[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)）。

### 2. verl：提交即返回，等待挪到取样

verl 的 trainer 用的是它的子类 `AgentLoopManagerTQ`：生成仍由 driver 发起，但调用在任务派出去之后就返回。一条 prompt 经过这些组件：

| 组件 | 在哪个进程 | 做什么 |
|---|---|---|
| `AgentLoopManagerTQ` | driver | 把一批 prompt 按 worker 数切开，发给各个 `AgentLoopWorkerTQ`，任务派出即返回 |
| `AgentLoopWorkerTQ` | CPU 侧 Ray actor，共 `rollout.agent.num_workers` 个 | 每个 prompt 起一个异步任务 `_run_prompt`，里面再起 $$G$$ 个 session |
| `LLMServerClient` | agent loop worker 内 | session 经它向推理服务发请求；异步模式换成 `FullyAsyncLLMServerClient`，被中断的请求能接着生成 |
| `GlobalRequestLoadBalancer` | Ray actor | 给每个请求选一个推理服务：同一个 `request_id` 粘在同一个服务上，否则选负载最小的。可用 `rollout.router_config_path` 换成自己的实现 |
| `vLLMHttpServer` | 每个推理实例一个 Ray actor | `generate`：token id 进、token id 出，调 vLLM 引擎 |

Table: server 模式下一条 prompt 经过的组件

请求走的是 Ray actor 调用（`server.generate.remote(...)`），不是 HTTP。`vLLMHttpServer` 也起了 OpenAI 兼容的 HTTP 接口，agent loop 发 token 请求不走它。

![一条 prompt 在 server 模式下的一程：driver 提交即返回，G 个 session 各自请求推理服务、各自写进 TransferQueue](/img/in-post/rl-sample-path-one-prompt-server-mode.svg)

**说明**（图里 $$G = 4$$ 只为画得下，8B 推理场景是 16）：

1. **图中 ①②**：driver 的 `_submit_batch_to_rollout` 给每个 prompt 写一个 prompt 键，`status` 为 `pending`，再调 `generate_sequences`。调用在任务派出后就返回，driver 接着进 `ReplayBuffer.sample` 等。
2. **③**：`AgentLoopWorkerTQ` 为这个 prompt 起 `_run_prompt`，先把 prompt 键改成 `running`，再起 $$G$$ 个 session。
3. **四条 session**：每个 session 经负载均衡器选一个推理服务，调它的 `generate`。回答长短不同，结束时间也不同。
4. **④**：每个 session 结束时算好 reward，把轨迹写成一个轨迹键（`async_kv_batch_put`），不等同组的其他 session。
5. **⑤**：$$G$$ 个 session 都结束后，`_run_prompt` 把 prompt 键改成 `finished`（有一个出错就是 `failure`）。
6. **⑥**：`ReplayBuffer.sample` 默认每 2 秒读一次标签，凑够 $$B$$ 个终态的组就返回 `KVBatchMeta`，这一步开始训练。

### 3. 三种模式在哪里等

| 模式 | 生成怎么跑 | driver 在哪里等 |
|---|---|---|
| `sync` | 提交一批，取到后让推理实例睡眠（`sleep_replicas`），步末同步权重 | `sample` 等这一批的 $$B$$ 个组全部到终态 |
| `colocate_async` | 开训前多投一批（`num_warmup_batches`，默认 1，可以是小数），生成领先训练一批；取样后中断在飞请求（`abort_replicas`）并让出显存，步末同步权重后续上被中断的请求 | `sample` 等缓冲里够 $$B$$ 个终态的组 |
| `separate_async` | 推理实例在单独的卡上一直生成，开训前同样多投 `num_warmup_batches` 批；训练卡默认不参与生成 | `sample`；一步分成 `parameter_sync_step`（默认 4）次取样，每次 $$B/4$$ 个组，四次之后同步一次权重 |

Table: 三种 trainer 模式下生成怎么跑、driver 在哪里等

三种模式的等待都落在同一个地方：`ReplayBuffer.sample` 等缓冲里够数的终态组。差别只在等的时候生成停没停。

持续生成之后样本会过期、缓冲要淘汰，这些是[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的内容；本篇只需要记住：**样本通路从一开始就是「生产者写、消费者按键取」的形状，同步形态只是其中生产与消费恰好对齐的那种用法**。

## 六、同步 ① 的账

### 1. 字节与等待

| 账 | 同步 ①（样本进训练器） | 对照：同步 ②（权重回推理引擎） |
|---|---|---|
| 字节 | 几百 MB 到几 GB，走 CPU 内存 | 按 fp32 发 $$4N = 32$$ GB，走 NVLink / 网络 |
| 机制 | 键值存取，调用里只传键 | 分片布局要重新映射 |
| 等待 | 严格 on-policy 下训练器等最后一条回答 | 推理引擎等新权重到位 |

Table: 两次同步在字节、机制与等待上的对照

**说明**：

- 同步 ① 的字节数可以忽略，搬运本身不花时间。
- 它贵在**等**：严格 on-policy 下，训练器要等这一步的全部 rollout 完成才能开始。8B 推理场景生成 602 秒，其中 196 秒是长尾——只剩少数几条长回答在生成，训练器在这段时间里什么都做不了。
- 这堵墙和样本存在哪无关，只和「取样条件是不是要求这一步的样本全部到齐」有关。把条件放松成「缓冲里有 $$B$$ 个完成的组就取」，墙就拆了，换来的是样本不再全部来自当前策略。

### 2. 存储单元要放多少

一步的样本在 TransferQueue 里住到步末。按 8B 推理场景估算（每条 prompt 500 token、回答 8192 token）：

| 列 | 类型与覆盖范围 | 一条轨迹 |
|---|---|---|
| `prompts` 与 `responses`、`input_ids`、`position_ids` | int64，prompt 加回答 | 3 × 8 × 8692 字节 ≈ 209 KB |
| `response_mask`、`loss_mask` | int64，回答 | 2 × 8 × 8192 字节 ≈ 131 KB |
| `rollout_log_probs`、`rm_scores` | fp32，回答 | 2 × 4 × 8192 字节 ≈ 66 KB |
| **写入时合计** | | **≈ 405 KB** |
| `log_probs`、`entropy`（worker 写） | fp32，prompt 加回答 | ≈ 70 KB |
| `old_log_probs`、`ref_log_prob`、`advantages`、`returns`（driver 写） | fp32，回答 | ≈ 131 KB |
| **步末合计** | | **≈ 606 KB** |

Table: 8B 推理场景下一条轨迹在存储单元里占多少（估算）

| 形态 | 同时住在 TransferQueue 里的样本 | 主机内存（估算） |
|---|---|---|
| `sync` | 一步：8192 个轨迹键加 512 个 prompt 键 | 写入时约 3.3 GB，步末约 5.0 GB |
| `colocate_async` | 约两步：训练中的一批，加上领先一批的生成 | 约 8 GB |
| `separate_async` | 也是约两步：每步提交一批、取走一批，淘汰一组补发一组，领先量由 `num_warmup_batches`（默认 1）决定 | 约 8 GB，`num_warmup_batches` 每加 1 约多 3.3 GB |

Table: 三种形态下 TransferQueue 要放多少样本、多少主机内存（估算）

**说明**：

- 配置在 `verl/trainer/config/transfer_queue/transfer_queue.yaml`。`SimpleStorage` 默认不设上限（`total_storage_size: null`）；设了也只限条数、不限字节，主机内存要按上表自己估。
- 主机内存不够时可以打开 `ssd_offload`（默认关）：单条样本的一个字段编码后达到 `threshold_bytes`（默认 1 MiB）才写到本地 SSD。8B 推理场景单个字段最大约 70 KB，用默认阈值一个也不会落盘。
- 默认 `num_data_storage_units: 8`，配置里建议不少于节点数的 2 倍。8B 推理场景 64 卡是 8 个节点，按建议要 16 个。
- 存储单元（`SimpleStorageUnit`）是由 Ray 启动的独立进程，每个占 1 个 CPU；读写走它自己的 ZMQ 套接字，不经过 Ray 的对象存储。

## 七、本文小结

### 1. 要点回顾

- 单控制器的写法有两个代价：每次调用的参数和返回值经过控制器，每次调用是一个同步点（[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html#5-留下的两个代价)）。样本通路就是为绕开这两个代价设计的。
- 一条样本上的列由不同进程先后写入：推理引擎写 token 与推理侧 logprob，奖励服务写 reward，训练器与 ref 各写一份 logprob，driver 写优势。8B 推理场景合计几百 MB 到几 GB。
- 样本随调用走时，每次调用把整批张量作为参数发出、把结果收回 driver，走 Ray 的对象存储；8B 推理场景一步经过 driver 约 14 GB（估算）。
- 第一个代价由 **TransferQueue** 处理：元数据服务存键 → 标签，存储单元存键 → 张量，读写走 ZMQ，不经过 Ray 的对象存储。控制器调用 worker 组时只传 `KVBatchMeta`，worker 按键自取模型输入；driver 只读回结果列，用来改名、算优势和指标，约 8 GB（估算）。字节数只少四成多，更大的变化是模型输入不再经过 driver、生成不必整批收回。
- **`ReplayBuffer` 以 GRPO 组为单位取样**：prompt 键的状态由 driver 写 `pending`，由 `AgentLoopWorkerTQ` 写 `running`、`finished` / `failure`；一个 prompt 的 $$G$$ 条全部结束才可取。三种 trainer 模式共用它，同步形态的「整批」只是「缓冲里恰好有 $$B$$ 个组、全部来自当前版本」的特例。
- 第二个代价由 **server 模式**处理：driver 提交一批 prompt 后立即返回，每个 prompt 是 agent loop worker 里的一个异步任务，经负载均衡器以 Ray actor 调用找推理服务；样本完成一条进一条。driver 的等待从生成调用挪到了 `ReplayBuffer.sample` 的轮询上，这是异步形态能成立的前提。
- 一步的样本写入时约 3.3 GB，步末约 5.0 GB（估算），存在 TransferQueue 的主机内存里；默认不限条数，两种异步模式各约两步的量。
- 同步 ① 字节少、机制简单，贵在等待：严格 on-policy 下训练器等最后一条回答。

### 2. verl 源码位置

| 内容 | 位置 |
|---|---|
| `KVBatchMeta` 与张量的互换 | `verl/utils/transferqueue_utils.py` 的 `tqbridge` |
| 一步的控制流 | `verl/trainer/ppo/v1/trainer_base.py` 的 `PPOTrainer._step_once` |
| 取样、淘汰与补发 | `verl/trainer/ppo/v1/replay_buffer.py` |
| 轨迹写入 | `verl/trainer/ppo/v1/agent_loop_tq.py` 的 `AgentLoopWorkerTQ` |
| 整批的切分与拼接 | `verl/single_controller/base/decorator.py` 的 `make_nd_compute_dataproto_dispatch_fn` |
| 提交 prompt、写 `pending` | `verl/trainer/ppo/v1/trainer_base.py` 的 `PPOTrainer._submit_batch_to_rollout` |
| 一个 prompt 的 $$G$$ 个 session | `verl/trainer/ppo/v1/agent_loop_tq.py` 的 `AgentLoopWorkerTQ._run_prompt` |
| 选推理服务 | `verl/workers/rollout/router.py` 的 `GlobalRequestLoadBalancer` |
| 发请求 | `verl/workers/rollout/llm_server.py` 的 `LLMServerClient` |
| 推理服务 | `verl/workers/rollout/vllm_rollout/vllm_async_server.py` 的 `vLLMHttpServer.generate` |
| TransferQueue 的配置 | `verl/trainer/config/transfer_queue/transfer_queue.yaml` |
| 样本存储 | 外部包 `transfer_queue`（0.1.12）的 `SimpleStorageUnit`、`TransferQueueController` |

Table: 样本通路在 verl v0.10.0 里的位置

这些类怎样连成一步，在[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html)里顺着代码走一遍。

### 3. 下一篇

两次同步讲完了一次。另一次的字节数大 6–10 倍，但难处不在字节：训练器里的权重按训练的并行方式切成分片，推理引擎里的权重按推理的并行方式切成另一种分片，名字、形状、切法都对不上。

> **训练器是 Megatron TP=4、PP=8、EP=32 的 671B MoE，推理引擎是 vLLM TP=8、DP=4、EP=32 的 FP8 副本，两边在不同机器。一次同步要做哪几步映射、传多少字节、走哪条链路、至少几秒？增量同步能省多少？**

下一篇：[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)。

**实践建议**：在 8 卡上用 `sync` 模式跑几步，在 `_step_once` 里打印传给 worker 组的 `batch`，确认它是 `KVBatchMeta` 而不是张量，再看 `_compute_advantage` 里 `tq.kv_batch_get` 取了哪几列。

## 八、自测

1. 8B 推理场景下，一步的样本大约多大？和同步 ② 的权重比差多少？

   <details markdown="1"><summary>答案</summary>

   8192 条 × 8K token：token id 按 int64 每条 64 KB、合计约 540 MB，每份 logprob 约 270 MB；verl 连同位置、mask 等列写入时约 3.3 GB、步末约 5.0 GB。权重按 verl 默认的 fp32 发是 $$4N = 32$$ GB，是样本的 6–10 倍。

   </details>

2. verl 里，控制器调用 `update_actor` 时传给 worker 组的是什么？张量在哪？

   <details markdown="1"><summary>答案</summary>

   传的是 `KVBatchMeta`：`partition_id`、键的列表和标签。张量在 TransferQueue 的存储单元里，每个 worker 进方法时由 `tqbridge` 按键取出自己那一片。

   </details>

3. 一步里 driver 读不读张量？读的是什么？

   <details markdown="1"><summary>答案</summary>

   读，但只读自己要用的列，不替 worker 转手输入：worker 算完 `log_probs` 后 driver 读回来改名成 `old_log_probs` / `ref_log_prob`；算优势时读 `rm_scores`、几份 logprob 和 `response_mask`，写回 `advantages`、`returns`；算指标时再读一次。模型前向的输入由 worker 自己按键取。

   </details>

4. 为什么 `ReplayBuffer` 以组而不是以单条回答为单位取样？这带来什么等待？

   <details markdown="1"><summary>答案</summary>

   GRPO 的优势是组内归一化的，一个 prompt 的 $$G$$ 条回答要齐了才能算。所以一个组的完成时间由它最慢的那条决定，这段组内的长尾任何形态都要等；它比整批的长尾小得多（$$G = 16$$ 条里最长的，对 8192 条里最长的）。

   </details>

5. 同步 ① 的字节数可以忽略，为什么它仍然是一步里的一堵墙？

   <details markdown="1"><summary>答案</summary>

   严格 on-policy 下取样条件是这一步的样本全部到齐，训练器要等最后一条回答。8B 推理场景生成 602 秒里有 196 秒是长尾，这段时间训练器闲着。墙来自取样条件，不来自搬运。

   </details>

6. 样本随调用走和用 TransferQueue，8B 推理场景一步经过 driver 的字节各约多少？TransferQueue 改变最大的是什么？

   <details markdown="1"><summary>答案</summary>

   样本随调用走约 14 GB：生成收回整批约 3 GB，old logprob、ref、更新三次调用各发出整批，再收回结果列，都走 Ray 的对象存储。用 TransferQueue 约 8 GB，是 driver 读回、写回的结果列（估算）。字节只少四成多；改变更大的是模型输入不再经过 driver、张量不走 Ray 的对象存储、生成不必整批收回。

   </details>

7. 一个 GRPO 组的 prompt 键，`pending`、`running`、`finished` / `failure` 各由谁写？`sync` 模式下 `failure` 组会被取吗？

   <details markdown="1"><summary>答案</summary>

   `pending` 由 driver 的 `_submit_batch_to_rollout` 写；`running` 由 `AgentLoopWorkerTQ._run_prompt` 开始时写；$$G$$ 个 session 都结束后同一个函数写 `finished`，有一个出错就写 `failure`。`sync` 模式下 `failure` 组默认也可取，缺的轨迹在下游补 padding；异步模式下一律淘汰、补发。

   </details>

8. verl 里 driver 调 `generate_sequences` 什么时候返回？driver 在哪里等？agent loop 向推理服务发请求走 HTTP 吗？

   <details markdown="1"><summary>答案</summary>

   任务派给各个 `AgentLoopWorkerTQ` 之后就返回，不等回答写完。driver 的等待在 `ReplayBuffer.sample`：默认每 2 秒读一次标签，凑够终态的组才返回。请求不走 HTTP，是对 `vLLMHttpServer` 的 Ray actor 调用（`server.generate.remote`），由 `GlobalRequestLoadBalancer` 选服务。

   </details>

9. 8B 推理场景一步的样本在 TransferQueue 里约占多少主机内存？默认配置限制放多少吗？

   <details markdown="1"><summary>答案</summary>

   一条轨迹写入时约 405 KB，步末约 606 KB；一步 8192 条，写入时约 3.3 GB，步末约 5.0 GB（估算）。默认不限制：`total_storage_size` 是 `null`。设了它也只限条数，不限字节，主机内存要自己估。

   </details>

[^q0]: 五类进程。推理引擎生成回答；`AgentLoopWorker`（CPU 侧 Ray actor）收回回答，把每条轨迹 `kv_put` 进 TransferQueue；TransferQueue 自己的存储单元和元数据服务是独立的 CPU 侧进程；driver 上的 `ReplayBuffer` 只读元数据服务里的标签，凑够 $$B$$ 个完成的组，把 `KVBatchMeta` 经 Ray RPC 传给 worker 组；每个 hybrid worker 按键从存储单元取自己那一片，算完写回新的列。详见[第一章](#一总览)、[第三章](#三张量不随调用走transferqueue)。
[^q1]: 分两种。调用里流过的只有 `KVBatchMeta`，也就是键与标签，样本的张量（3–5 GB）不随调用走，模型输入由 worker 自己取。driver 自己要算的东西会读回结果列：改名 `old_log_probs` / `ref_log_prob`、算优势、算指标，一步合计约 8 GB（估算）。详见[第二章](#二一条样本长什么样)、[第三章](#三张量不随调用走transferqueue)。
