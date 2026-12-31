---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（03）：样本通路——TransferQueue、ReplayBuffer 与同步 ①"
subtitle: "The Sample Path: TransferQueue, ReplayBuffer and the First Sync"
tags: [RL, verl, Ray, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-07-16
---

> **更新 @2026-12-30**：源码引用以 verl v0.10.0（2026-12-03 发布）和它固定的 TransferQueue 0.1.12 为准。这一版的 verl 只剩经过 TransferQueue 的 trainer；存储单元默认不限制条数。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html)把一步 RL 拆成三个作业加两次同步，[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)讲了谁来指挥它们：一个控制器（driver）写算法流程，每个作业交给一组 worker 去算。它留下了[单控制器的两个代价](/rl-programming-model-separating-control-plane-and-data-plane.html#5-留下的两个代价)：

1. **数据经过控制器**：样本作为调用的参数和返回值，一步里要在 driver 上进出好几遍。
2. **每次调用是一个同步点**：driver 要等全组返回才发下一次调用，生成没法一直跑下去。

这一篇讲**同步 ①**：样本从推理引擎进训练器，具体走哪条路，怎样绕开这两个代价。

本篇的核心问题：

> **8B 推理场景的一步里，8192 条回答、6700 万个 token 的样本，从 64 个推理实例到训练器的各个 rank，要经过哪些进程？[^q0] driver 上流过多少字节？[^q1]**

本篇沿用[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html#1-从一道题放大到一步)的符号与 8B 推理场景（$$B = 512$$、$$G = 16$$、$$\bar L = 8\text{K}$$、64 × H100）。

## 一、总览

本篇跟着一条样本走：它长什么样，存在哪，谁写进来，谁取走、怎样分给各个 rank。两个代价分别在第三、四章拆掉，在第五章汇合：driver 的等待最后落在「取样」这一处。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：跟着一条样本走，长什么样、存在哪、谁写进来、谁取走，最后给同步 ① 记账
flowchart TB
    C2["<b>一条样本长什么样（第二章）</b><br/>• 2 条回答、每条 3 个 token，逐列填上数<br/>• 8192 条合计：写入时 3.3 GB，步末 5.0 GB"]
    subgraph COST1["代价一：数据经过控制器"]
        C3["<b>样本存在哪：TransferQueue（第三章）</b><br/>• 随调用走，每步约 14 GB 经过 driver<br/>• 一次写入、一次读取的代码<br/>• 一个键落在哪个存储单元<br/>• 调用里只传键，谁读写哪一列"]
    end
    subgraph COST2["代价二：每次调用是一个同步点"]
        C4["<b>样本怎样一条一条写进来：server 模式（第四章）</b><br/>• 提交即返回，G 个 session 各写各的<br/>• 组的状态：pending → running → finished"]
    end
    C5["<b>样本怎样取出来、分给各个 rank（第五章）</b><br/>• ReplayBuffer 按 GRPO 组取样<br/>• 按长度重排、切键、各 rank 自己去取<br/>• 样本通路不区分形态"]
    C6["<b>同步 ① 的账（第六章）</b><br/>• 搬得快、等得久<br/>• 存储单元要多少主机内存"]
    C2 -->|"各进程写的列，放在哪"| C3
    C3 -->|"有地方存了，谁写、何时写"| C4
    C4 -->|"凑够一批，训练器怎样取"| C5
    C5 -->|"通路定了，算字节与秒"| C6
    classDef a fill:#e3f2fd,stroke:#1565c0;
    classDef b fill:#fff8e1,stroke:#f9a825;
    classDef c fill:#e8f5e9,stroke:#2e7d32;
    classDef d fill:#f5f5f5,stroke:#616161;
    class C2 a;
    class C3 b;
    class C4,C5 c;
    class C6 d;
```

**说明**：

- **样本**：一条回答加上各个进程先后往上添的列：mask、分数、几份 logprob、优势（[第二章](#二一条样本长什么样)）。
- **TransferQueue**：样本放进一个键值存储，调用里只传键，张量由用它的进程按键去取（[第三章](#三样本存在哪transferqueue)）。
- **server 模式**：生成做成常驻服务，driver 提交就返回，样本写完一条进一条（[第四章](#四样本怎样一条一条写进来server-模式)）。
- **取样与分发**：`ReplayBuffer` 按组凑够一批；driver 把键按长度重排、切开，各个 rank 拿着自己的键去取张量（[第五章](#五样本怎样取出来分给各个-rank)）。
- **账**：搬运只要几秒，等待要几百秒；存储单元要几 GB 主机内存（[第六章](#六同步--的账)）。

### 1. 一条样本经过哪些进程

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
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

1. **写**：推理引擎只管生成。`AgentLoopWorker` 收回回答，写完一条就存进 TransferQueue。
2. **选**：driver 上的 `ReplayBuffer` 只看标签，凑够一批就把键交给 worker 组，走的是 Ray RPC（远程过程调用）。
3. **取**：hybrid worker 是训练器的进程，一张卡一个。它按键取自己的那几行，算完把新的列写回。
4. driver 自己也读几列算好的结果，用来算优势和指标。模型的输入不经过它。

### 2. 本文的章节安排

| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | 一条样本的字段 | 样本上有哪几列，各多少字节 |
| 三 | TransferQueue | 样本存在哪，调用里传的是什么，一步里谁读写哪一列，driver 上流过多少字节 |
| 四 | server 模式 | 生成为什么不能是一次阻塞调用；一条 prompt 从提交到写完经过什么 |
| 五 | 取样与分发 | 训练器按什么单位取样；几十个 rank 怎么知道各取哪几行 |
| 六 | 同步 ① 的账 | 字节、秒各多少，贵在哪；要多少主机内存 |
| 七 | 小结 | 要点、源码位置 |
| 八 | 自测 | — |

Table: 本文的章节安排

## 二、一条样本长什么样

### 1. 两条回答，逐列填上数

一条样本是一条回答，加上各个进程往它上面添的数。沿用[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html#二一步-grpo-在算什么一道题四条回答)里「1+1=」这道题，取两条回答，每条 3 个 token：

![同一道题的两条回答在存储单元里的样子：一行一个字段，一格一个 token](/img/in-post/rl-sample-path-two-responses.svg)

**说明**：

- 图里的数是为了好看取的。左边答对，右边答错，加粗的是最后一个 token 上的数。
- **采样时的 logprob**（`rollout_log_probs`）：模型给「2」的概率是 0.60，取对数是 −0.51；给「3」的概率是 0.10，取对数是 −2.30。
- **分数**（`rm_scores`）：一条回答只有一个分数。verl 把它存成和回答等长的一列，放在最后一个 token 上，其余填 0。
- **重算的 logprob**（`old_log_probs`）：训练器用同一份权重再算一遍，和采样时的差一点。
- **优势**（`advantages`）：两条的分数是 1 和 0，均值 0.5，标准差 0.71（`torch.std`，除以 $$G - 1$$），得到 +0.71 和 −0.71。同一条回答的每个 token 用同一个优势。
- 键 `u2_0_0` 的三段是：哪个 prompt、组内第几条回答、这条回答的第几段输出。多数任务一条回答只有一段，第三段恒为 0；多轮或拆成几段的任务才有 1、2。

写入者各不相同，而且在不同的进程里。所以样本不能是「某个进程内存里的一个对象」，得放在大家都够得着的地方，这是第三章的事。

### 2. 放大到一步：8192 条各列多少字节

8B 推理场景一条回答平均 8K token：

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
- 训练非要不可的只有 token id 和一份 logprob，按 4 字节的 id 算约 0.5 GB。verl 连同位置、mask 等列，写入时存 3.3 GB，步末 5.0 GB（算式在[第六章第 2 节](#2-存储单元要多少主机内存)）。
- 权重按 verl 的 FSDP 训练侧默认的 fp32 发是 $$4N = 32$$ GB，是样本的 6–10 倍。和 KV（9.33 TB）比，样本小到可以忽略。

## 三、样本存在哪：TransferQueue

### 1. 样本随调用走：一步约 14 GB 经过 driver

先看不用 TransferQueue 会怎样。最直接的写法是把样本作为调用的参数和返回值：生成返回整批，driver 收下；算旧策略 logprob、算参考 logprob、更新，每次把整批切开发给各 rank，再把结果收回来。OpenRLHF v0.12.0 和 NeMo RL v0.8.0 的默认配置都属于这一类。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 230}}}%%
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

- 左边的每条实线都带着张量，走 Ray 的对象存储。右边 driver 与 worker 之间只有键与标签，张量在 worker、driver 与存储单元之间直接走 ZMQ（一个轻量的消息库，直接收发 socket）。
- 右边 driver 读回的是算优势和指标要用的列（第 5 节的表），worker 前向的输入不由它转手。

「整批约 3.1 GB」是这样加出来的。一条 prompt 500 个 token，回答 8192 个，8192 条：

| 列 | 每个 token | 覆盖范围 | 合计 |
|---|---|---|---:|
| `prompts` 加 `responses` | int64，8 字节 | prompt 加回答 | 0.57 GB |
| `input_ids`、`attention_mask`、`position_ids` | int64，8 字节 | prompt 加回答 | 3 × 0.57 GB |
| `response_mask` | int64，8 字节 | 回答 | 0.54 GB |
| 推理侧 logprob | fp32，4 字节 | 回答 | 0.27 GB |
| 合计 | | | 约 3.1 GB |

Table: 随调用走时一整批样本的字节（估算）

更新那一次还要带上两份 logprob、优势和回报，再加 4 × 0.27 GB，约 4.2 GB。逐个调用算下来：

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

字节数只少了四成多，变化更大的是另外三点：

1. **模型的输入不再经过 driver**。token id、位置是最大的几列，由 worker 自己取。
2. **张量不走 Ray 的对象存储**。它放不下时会溢出到磁盘，[《可观测与排障》](/rl-observability-and-troubleshooting-detect-locate-recover.html)的故障表里有这一条。
3. **生成不必整批收回**。样本完成一条就能被取到（第四章）。

### 2. 一次写入、一次读取长什么样

TransferQueue 是一个独立的包（`transfer_queue`，Ascend 开源），由两种进程组成：

- **元数据服务**：一个进程，记每个键的标签（状态、长度）和它存在哪；
- **存储单元**：若干个进程，存张量。可以把它看成一张表，一行一个键，一列一个字段。

下面用内存字典写一个简化版，把第二章的两条回答存进去、再取出来。函数名和真实的包一致，只是真实的包隔着网络、存的是张量：

```python title="简化版 TransferQueue：写两行、读一列、加一列"
UNITS = 2
index, tags = {}, {}                 # 元数据服务：键 → 全局序号，键 → 标签
units = [{} for _ in range(UNITS)]   # 存储单元：全局序号 → {列名: 值}

def row(key):                        # ① 第一次见到的键领下一个序号，序号 % 单元数 = 存在哪
    g = index.setdefault(key, len(index))
    return units[g % UNITS].setdefault(g, {})

def kv_batch_put(keys, fields=None, new_tags=None):
    for i, k in enumerate(keys):
        for col, vals in (fields or {}).items():
            row(k)[col] = vals[i]    # ② 按列写；同名的列直接覆盖
        if new_tags:
            index.setdefault(k, len(index))
            tags[k] = new_tags[i]

def kv_batch_get(keys, select_fields):
    return {c: [row(k)[c] for k in keys] for c in select_fields}   # ③ 只取要用的列

# AgentLoopWorker：两条回答写完，各写一行
kv_batch_put(["u2"], new_tags=[{"status": "running"}])
kv_batch_put(["u2_0_0", "u2_1_0"],
             {"responses":  [[11, 12, 13], [11, 12, 14]],
              "rollout_log_probs": [[-0.22, -0.05, -0.51], [-0.22, -0.05, -2.30]],
              "rm_scores":  [[0, 0, 1], [0, 0, 0]]},
             [{"status": "success", "seq_len": 5}, {"status": "success", "seq_len": 5}])
kv_batch_put(["u2"], new_tags=[{"status": "finished"}])

# driver：只看标签，挑出这个组的轨迹键
keys = [k for k in tags if k.startswith("u2_")]
print("调用里传的键:", keys)

# driver：读回分数列，算组内优势，写成新的一列
from statistics import mean, stdev
r = [sum(s) for s in kv_batch_get(keys, ["rm_scores"])["rm_scores"]]
adv = [(x - mean(r)) / stdev(r) for x in r]
kv_batch_put(keys, {"advantages": [[round(a, 2)] * 3 for a in adv]})

for u, rows in enumerate(units):
    for g, cols in rows.items():
        print(f"单元 {u} 序号 {g}: 列 {list(cols)}")
print("advantages:", kv_batch_get(keys, ["advantages"])["advantages"])
```

```text title="输出"
调用里传的键: ['u2_0_0', 'u2_1_0']
单元 0 序号 2: 列 ['responses', 'rollout_log_probs', 'rm_scores', 'advantages']
单元 1 序号 1: 列 ['responses', 'rollout_log_probs', 'rm_scores', 'advantages']
advantages: [[0.71, 0.71, 0.71], [-0.71, -0.71, -0.71]]
```

**说明**：

- ① 每个键领一个序号，序号决定它存在哪个单元。下一节细讲。
- ② 按列写。driver 后来补的 `advantages` 直接成为这一行的新列，不用把别的列搬动一遍。
- ③ 读的时候写明要哪几列。driver 算优势只取 `rm_scores`，没有碰 token。
- 标签和张量分开存：选样本只看标签，不搬张量。

真实的 verl 一步里，这些函数用在六处：

| 顺序 | 谁调用 | 函数 | 做什么 |
|---:|---|---|---|
| 1 | driver，训练开始前一次 | `tq.init(config.transfer_queue)` | 由 Ray 启动两种进程（`TransferQueueController`、`SimpleStorageUnit`），各占 1 个 CPU |
| 2 | `AgentLoopWorkerTQ` | `tq.async_kv_batch_put`、`tq.async_kv_put` | 前者写一条轨迹的张量，后者写组的状态标签 |
| 3 | `ReplayBuffer` | `tq.kv_list` | 只读标签，选出这一步要训练的键 |
| 4 | worker 组的方法 | 由 `tqbridge` 装饰器代劳 | 进方法前按键取张量，出方法后把输出写回 |
| 5 | driver | `tq.kv_batch_get`、`tq.kv_batch_put` | 读回几列，算完写回 |
| 6 | driver，步末 | `tq.kv_clear` | 删掉这一步的键 |

Table: 一步里用到 TransferQueue 的六处

### 3. 一个键落在哪个存储单元

存储单元有多个（默认 8 个），分在不同的机器上。下面是 2 个存储单元、两个组各 4 条回答的情形：

![一个键落在哪个存储单元：元数据服务给键编序号，序号对单元数取余](/img/in-post/rl-sample-path-key-to-unit.svg)

**说明**：

- 键第一次写入时，元数据服务给它一个整数序号（源码里叫 `global_idx`），`序号 % 单元数` 就是它住的单元。取的时候先问元数据服务要序号，再直接找那个单元，张量不经过元数据服务。
- 序号按写入的先后发，所以 `u2_2_0` 排在 `u2_1_0` 前面：它先写完。
- 发序号时挑这一批里行数最少的单元，各单元的行数总是接近。
- `u1`、`u2` 是组的键，同步模式下只有标签，没有张量。它们记什么在[第四章](#3-组的状态记在-prompt-键上)讲。

> [!NOTE] 存储后端可以换
>
> 上面说的是默认的 `SimpleStorage`：存储单元是普通进程，张量在主机内存，读写走 ZMQ。`storage_backend` 还可以选 `MooncakeStore`，由 Mooncake 管内存，支持 RDMA。NeMo RL v0.8.0 的可选数据通路（`data_plane.enabled`，默认关）用的也是 TransferQueue，后端同样是这两种可选。

### 4. 调用里传什么：KVBatchMeta

driver 调用 worker 组时，参数是一个 `KVBatchMeta`：

![KVBatchMeta 与 TransferQueue 存储单元里的「键 × 列」表：谁在哪个阶段写哪一列](/img/in-post/rl-sample-path-record-columns.svg)

**说明**：

- `KVBatchMeta` 的字段：`partition_id` 是 "train" 或 "val"；`keys` 是键的列表，每个键指向存储单元里的一行；`tags` 是每个键的标签；`extra_info` 是随调用带的开关，如采样温度。另有 `fields`，记这批数据有哪些列。
- worker 的方法由 `tqbridge`（`verl/utils/transferqueue_utils.py`，由 `@register` 套上）包着：进方法前按键取出张量，出方法后把输出的列写回。`compute_log_prob` 这类逐条出结果的方法，还给 driver 的仍是 `KVBatchMeta`；`update_actor` 返回的是训练指标。
- 表里的列分三拨写入：`AgentLoopWorker` 在 rollout 时写轨迹列和 `rm_scores`；hybrid worker 在第 4、5 阶段写 `log_probs`、`entropy`；driver 把结果读回来，写 `old_log_probs`、`ref_log_prob`、`advantages`、`returns`。
- `log_probs` 是暂存的一列：第 4 阶段写入的是当前策略的结果，覆盖 prompt 加回答整段，driver 截出回答段另存为 `old_log_probs`；第 5 阶段同一列被参考模型的结果覆盖，再另存为 `ref_log_prob`。

### 5. 一步里谁读写哪一列

阶段编号是 `PPOTrainer._step_once` 的，列名是 verl v0.10.0 的字段名。第 6、8 阶段是 PPO 的价值模型（算 values、更新 critic），GRPO 没有，表里不列：

| 阶段 | 谁在读写 | 读 | 写 |
|---|---|---|---|
| rollout（步前） | `AgentLoopWorker` | — | `prompts`、`responses`、`response_mask`、`rollout_log_probs` 等轨迹列；有奖励 worker 时连 `rm_scores` 一起写；组的状态标签 |
| 1 取样 | driver（`ReplayBuffer`） | 只读标签 | 返回 `KVBatchMeta` |
| 2 [可选] 共置奖励模型打分（没有奖励 worker 时） | driver（`_compute_reward_colocate`） | `prompts`、`responses`、`raw_prompt` | `rm_scores` |
| 3 均衡 | driver（`_balance_batch`） | 只看标签里的 `seq_len` | 重排键的顺序（[第五章](#3-键怎样分给各个-rank)） |
| 4 old_log_prob | hybrid worker（`compute_log_prob`） | 模型输入的各列 | `log_probs`、`entropy` |
| ^^ | driver | `log_probs`、`entropy`、`response_mask` | `old_log_probs`、`entropy` |
| 5 [可选] ref | hybrid worker 或 ref 组 | 模型输入的各列 | `log_probs`（覆盖第 4 阶段那一列） |
| ^^ | driver | `log_probs`、`response_mask` | `ref_log_prob` |
| 7 优势 | driver（`_compute_advantage`） | `uid`、`response_mask`、`rm_scores`、`rollout_log_probs`、`old_log_probs`、`ref_log_prob`；有 critic 时加 `values` | `advantages`、`returns`、`response_mask` |
| 9 update_actor | hybrid worker（`update_actor`） | 训练要用的各列 | —（只更新参数） |
| 指标 | driver（`_compute_metrics`） | `advantages`、`returns`、`rm_scores` 等 7 列 | — |
| 步末 | driver | — | `kv_clear` 删掉这一步的全部键 |

Table: 一步里各阶段对 TransferQueue 列的读写

**说明**：

- worker 与 worker 之间、driver 与 worker 之间，调用里都不带张量。
- driver 读回的是逐 token 的结果列。fp32 的一列约 270 MB，int64 的一列约 540 MB，一步里读回加写回约 8 GB（估算）。这些读发生在 CPU 侧，不占 GPU。
- 第 4 阶段 driver 还多读 `responses`、`rollout_log_probs`，算两边 logprob 之差的指标。算指标读的 7 列是 `prompts`、`responses`、`response_mask`、`advantages`、`returns`、`rm_scores`、`num_turns`。
- 第 7 阶段写回 `response_mask`，是因为 rollout correction 的拒绝采样可能改它。
- 上表按默认配置（重算 `old_log_probs`）列。打开 `rollout_correction.bypass_mode` 就不做第 4 阶段的前向，driver 直接把 `rollout_log_probs` 改名成 `old_log_probs`。

{% include anim.html name="rl-sample-path-transferqueue-and-replay-buffer-columns-steps" title="一步里各阶段往「键 × 列」表里读写的逐步演示（缩小为一个组 2 条回答、prompt 2 个 token、回答 3 个 token）" %}

### 6. 小结：样本通路上的对象

| 对象 | 住在哪个进程 | 里面是什么 | 控制器能看见吗 |
|---|---|---|---|
| 回答的 token、推理侧 logprob | 先在推理引擎，再进存储单元 | 张量 | 调用里不带；算优势和指标时读回 |
| TransferQueue 的存储单元 | CPU 侧进程，由 Ray 启动，读写走 ZMQ | 键 → 张量字典 | 按需读回结果列（logprob、mask、reward 等） |
| TransferQueue 的元数据服务 | CPU 侧 Ray actor | 键 → 标签、状态 | 能，`ReplayBuffer` 每轮来读 |
| `ReplayBuffer` | driver | 组的状态、取样与淘汰逻辑 | 它就在控制器里 |
| `KVBatchMeta` | driver 内存，随调用传给 worker（切分时先转成同样只有键的 `BatchMeta`） | 键与标签 | 调用的参数和返回值只有它 |

Table: 样本通路上的五个对象：住在哪个进程、里面是什么、控制器怎么接触它

样本不随调用来回，是 verl 能把同步与异步统一成一个 trainer 的前提：**异步就是样本的生产与消费解耦，解耦点就是这个键值存储**。

> [!NOTE] Java 经验参照：消息里只带 id，不带数据
>
> 控制器只传键，张量留在存储单元里由 worker 自取，就是把大对象放进共享存储、消息里只带一个 id 的老做法，目的一样：别让编排层变成数据瓶颈。不同的在取的那一端。Java 里拿着 id 取到的就是那个对象，取错了会报错。这里一批键要先按数据并行切成几份，不同的 dp rank 拿不同的键。分错了不会报错，只是取到了别的 rank 该训的样本，静默地训错。所以键由 driver 统一切，不由 worker 自己决定，切法在[第五章](#3-键怎样分给各个-rank)。

## 四、样本怎样一条一条写进来：server 模式

第二个代价是**同步点**：driver 发出一次调用要等全组返回，才发下一次。三个作业轮流占用同一组卡时，这正好是需要的；想让生成和训练同时跑，它就成了障碍。

### 1. 生成作为一次阻塞调用

把生成写成一次调用，driver 要把 8192 行切给各个 worker，等所有 worker 返回，再拼成整批。verl 的基类 `AgentLoopManager.generate_sequences` 就是这个写法（`asyncio.gather` 加 `DataProto.concat`）。

这次调用要等最后一条回答写完才返回。返回之前 driver 发不了下一个调用，训练器也拿不到任何一条样本，哪怕其余 8191 条早已写完。8B 推理场景生成 602 秒，最后 196 秒只剩少数长回答在跑（按最长的回答 32K token 估算，[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)）。

### 2. 提交即返回：一条 prompt 的一程

verl 的 trainer 用的是子类 `AgentLoopManagerTQ`：生成仍由 driver 发起，但任务派出去就返回，等待挪到了取样那一侧。一个 prompt 的 $$G$$ 条回答各是一个 **session**，各自请求推理服务、各自写结果：

![一条 prompt 在 server 模式下的一程：driver 提交即返回，G 个 session 各自请求推理服务、各自写进 TransferQueue](/img/in-post/rl-sample-path-one-prompt-server-mode.svg)

**说明**（图里 $$G = 4$$ 只为画得下，8B 推理场景是 16）：

- **①** driver 给这个 prompt 写一个键 `u`，状态是 `pending`（`_submit_batch_to_rollout`）。
- **②** driver 调 `generate_sequences`，任务派出就返回，接着进 `ReplayBuffer.sample` 等。
- **③** `AgentLoopWorkerTQ` 为这个 prompt 起一个异步任务 `_run_prompt`，把状态改成 `running`，再起 $$G$$ 个 session。每个 session 选一个推理服务，调它的 `generate`，回答长短不同，结束时间也不同。
- **④** 每个 session 结束时算好分数，把这条轨迹写成一行，不等同组的其他 session。
- **⑤** $$G$$ 个 session 都结束，状态改成 `finished`。
- **⑥** `sample` 每 2 秒读一次标签，凑够 $$B$$ 个组就返回键，这一步开始训练。

经过的组件：

| 组件 | 在哪个进程 | 做什么 |
|---|---|---|
| `AgentLoopManagerTQ` | driver | 把一批 prompt 按 worker 数切开，发给各个 `AgentLoopWorkerTQ`，任务派出即返回 |
| `AgentLoopWorkerTQ` | CPU 侧 Ray actor，共 `rollout.agent.num_workers` 个 | 每个 prompt 起一个异步任务 `_run_prompt`，里面再起 $$G$$ 个 session |
| `LLMServerClient` | agent loop worker 内 | session 经它向推理服务发请求；异步模式换成 `FullyAsyncLLMServerClient`，被中断的请求能接着生成 |
| `GlobalRequestLoadBalancer` | Ray actor | 给每个请求选一个推理服务：同一个 `request_id` 粘在同一个服务上，否则选负载最小的。可用 `rollout.router_config_path` 换成自己的实现 |
| `vLLMHttpServer` | 每个推理实例一个 Ray actor | `generate`：token id 进、token id 出，调 vLLM 引擎 |

Table: server 模式下一条 prompt 经过的组件

请求走的是 Ray actor 调用（`server.generate.remote(...)`），不是 HTTP。`vLLMHttpServer` 也起了 OpenAI 兼容的 HTTP 接口，agent loop 发 token 请求不走它。

### 3. 组的状态记在 prompt 键上

上图出现了两种键，存的东西不同：

| 键 | 格式 | 标签 | 值（存储单元里） |
|---|---|---|---|
| prompt 键 | `{uid}`，`uid` 是取 prompt 时生成的 uuid4 | `is_prompt`、`status`、`global_steps`（提交时的步号） | 异步模式下存 prompt 的字段，补发、重发时用；同步模式下只有标签 |
| 轨迹键 | `{uid}_{session_id}_{index}`：哪个 prompt、组内第几条（0 到 $$G-1$$）、agent loop 的第几个输出 | `status`（只有 `success`）、`prompt_len`、`response_len`、`seq_len`、`global_steps`、`min_global_steps`、`max_global_steps` | token id、mask、推理侧 logprob、reward 等，即第二章的列 |

Table: 两种键：格式、标签与值

**说明**：

- prompt 键的 `status` 就是这个组的状态，变化是 `pending → running → finished`；有一个 session 出错就是 `failure`。driver 只写 `pending`，其余三个都由 `AgentLoopWorkerTQ` 写。
- 轨迹键没有失败状态：出错的 session 不写轨迹键。
- 轨迹键上的 `min_global_steps` / `max_global_steps` 记的是生成这条轨迹时权重的起止版本，`ReplayBuffer` 自己不读，留给异步形态的修正用。

## 五、样本怎样取出来、分给各个 rank

### 1. 以组为单位取样

GRPO 的优势是组内归一化的，一个 prompt 的 $$G$$ 条齐了才能算。所以 verl 的 `ReplayBuffer`（`verl/trainer/ppo/v1/replay_buffer.py`）以**组**为单位：$$G$$ 条全部结束，这个组才可能被取走。

一个组什么时候可取，由它最慢的那条决定。这段**组内的长尾**在任何形态下都要等，异步也不例外。它比整批的长尾小得多：一个是 $$G = 16$$ 条里最长的，一个是 8192 条里最长的。

### 2. 取够一批：ReplayBuffer.sample

`sample(global_steps, partition_id, batch_size)` 每隔 2 秒（`trainer.v1.sampler.poll_interval`）读一次全部标签，从已结束的组里按提交的步号从旧到新挑 $$B$$ 个，返回这些组的全部轨迹键。

{% include anim.html name="rl-sample-path-transferqueue-and-replay-buffer-group-steps" title="sync 模式下两个组从提交到被取走的逐步演示（缩小为 B = 2、G = 4）" %}

**说明**：

- 动画里 u1 先齐，但 $$B = 2$$，还差一个组，`sample` 睡 2 秒再读。u2 最慢的一条写完后两个组才一起取走。
- 取走时删掉 prompt 键，轨迹键留到步末，训练完由 `PPOTrainer.fit` 一起删。
- 同步模式下，`failure` 的组默认也可取，缺的轨迹在下游补 padding；打开 `sync_refill_failed_groups` 时，一条轨迹也没有的失败组会补发一个新 prompt。
- 过期的组怎样淘汰、全对或全错的组要不要过滤（DAPO）、异步模式下失败的组怎样补发，都在[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html#七偏离三样本缓冲)里讲。同步模式没有过期一说，样本全部来自当前策略。

### 3. 键怎样分给各个 rank

取样得到的是一份键的列表。训练器有很多个 rank，每个 rank 该取哪几行？

![8 个键怎样分给 2 个 dp 组、4 个 rank：先按长度重排，再对半切开](/img/in-post/rl-sample-path-keys-to-ranks.svg)

例子是上面动画里的两个组、8 条回答，训练器 4 个 rank：数据并行（dp）2 组，每组张量并行（tp）2 个 rank。

1. **重排**：直接对半切，两组分到 41 和 19 个 token，dp 1 早早算完，等 dp 0。driver 的 `_balance_batch` 看标签里的 `seq_len`，重排键的顺序，让每份条数相同、token 数接近，得到 30 和 30。这一步只动键，不碰张量。
2. **切开**：分发函数（`make_nd_compute_dataproto_dispatch_fn`）把键列表切成 dp 份，第 $$i$$ 份发给 `dp_rank` 为 $$i$$ 的 rank。
3. **各自去取**：dp 不同的 rank 拿**不同的键**；同一个 dp 组里的两个 tp rank 拿**相同的键**，取相同的整行。它们切的是模型，不是数据，所以输入要一样。

这就是前面说的「worker 按键取自己那几行」。

> [!NOTE] 源码里的两处细节
>
> - 重排比的不是长度本身，而是估算的计算量 $$24576 \cdot s + s^2$$（$$s$$ 是序列长度，`calculate_workload`），分组用 Karmarkar-Karp 算法：反复把差距最大的两份反着合并。图里的结果就是用这个函数算的。
> - 条数不能被 dp 数整除时，先补几条 padding 样本。切开时 `KVBatchMeta` 先换成 `BatchMeta`，里面带着已经查好的序号，省得每个 rank 再去问一遍元数据服务。

### 4. 三种模式在哪里等；样本通路为什么不区分形态

| 模式 | 生成怎么跑 | driver 在哪里等 |
|---|---|---|
| `sync` | 提交一批，取够后停下来，把显存让给训练 | `sample`：等这一批的 $$B$$ 个组全部结束 |
| `colocate_async` | 领先训练一批；训练时中断在飞的请求，同步权重后接着写 | `sample`：等缓冲里够 $$B$$ 个结束的组 |
| `separate_async` | 在单独的卡上一直生成 | `sample`：一步分 4 次取，每次 $$B/4$$ 个组 |

Table: 三种 trainer 模式下生成怎么跑、driver 在哪里等

三种模式的等待都落在同一个地方：`ReplayBuffer.sample` 等缓冲里够数的组。差别只在等的时候生成停没停。各模式的时间线和 `parameter_sync_step` 在[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)，预热批数 `num_warmup_batches` 怎么选在[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)。

所以**样本通路不区分形态**：从一开始就是「生产者写、消费者按键取」，同步形态的「整批」只是「缓冲里恰好有 $$B$$ 个组、全部来自当前版本」的特例。选哪种形态，改的是 worker 组落在哪些卡上、什么时候让出显存；控制流和样本通路只有一份。

## 六、同步 ① 的账

### 1. 搬得快，等得久

**搬运**：写入时的 3.3 GB 摊到 8 台机器，每台约 0.4 GB，和 602 秒的生成重叠在一起，不占额外时间。最慢的一段是 driver 单个进程读写约 8 GB：假设每秒收发 2 GB，要 4 秒左右（估算）。

**等待**：严格 on-policy 下，训练器要等这一步的全部回答写完才能开始。生成 602 秒里有 196 秒是长尾，只剩少数几条长回答在跑，训练器在这段时间里什么都做不了。

所以同步 ① 贵在等，不在搬。这堵墙和样本存在哪无关，只和「取样条件是不是要求这一步的样本全部到齐」有关。把条件放松成「缓冲里有 $$B$$ 个结束的组就取」，墙就拆了，换来的是样本不再全部来自当前策略。和同步 ② 的对照在[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html#4-两次同步各搬什么)。

### 2. 存储单元要多少主机内存

一步的样本在 TransferQueue 里住到步末。按每条 prompt 500 token、回答 8192 token 估算：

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

乘上 8192 条，写入时约 3.3 GB，步末约 5.0 GB。三种模式同时住着的样本不一样多：

| 模式 | 同时住在 TransferQueue 里的样本 | 主机内存（估算） |
|---|---|---|
| `sync` | 一步：8192 个轨迹键加 512 个 prompt 键 | 写入时约 3.3 GB，步末约 5.0 GB |
| `colocate_async` | 约两步：训练中的一批，加上领先一批的生成 | 3.3 + 5.0 ≈ 8 GB |
| `separate_async` | 也是约两步：每步提交一批、取走一批，领先量由 `num_warmup_batches`（默认 1）决定 | 约 8 GB，`num_warmup_batches` 每加 1 约多 3.3 GB |

Table: 三种模式下 TransferQueue 要放多少样本、多少主机内存（估算）

> [!NOTE] 存储单元的三个配置
>
> 配置在 `verl/trainer/config/transfer_queue/transfer_queue.yaml`：
>
> - `total_storage_size` 默认 `null`，不设上限。设了也只限条数、不限字节，主机内存要按上表自己估。
> - `num_data_storage_units` 默认 8，建议不少于节点数的 2 倍。8B 推理场景 64 卡是 8 个节点，按建议要 16 个。
> - `ssd_offload` 默认关。打开后，一条样本的一个字段编码后达到 `threshold_bytes`（默认 1 MiB）才写到本地 SSD。8B 推理场景单个字段最大约 70 KB，用默认阈值一个也不会落盘。

## 七、本文小结

### 1. 要点回顾

- 一条样本是存储单元里的一行，列由不同进程先后写入：`AgentLoopWorker` 写 token、采样 logprob 和分数，hybrid worker 写重算的 logprob，driver 写优势。
- 样本随调用走，一步约 14 GB 经过 driver；放进 **TransferQueue** 后，调用里只传 `KVBatchMeta`，driver 只读写自己要算的列，约 8 GB。字节只少四成多，更大的变化是模型输入不再经过 driver、生成不必整批收回。
- 元数据服务记键的标签和序号，存储单元存张量，`序号 % 单元数` 决定住在哪个单元；读写走 ZMQ，不经过 Ray 的对象存储。
- **server 模式**下 driver 提交就返回，每个 session 写完一条存一条。driver 的等待从生成调用挪到了 `ReplayBuffer.sample` 的轮询上，这是异步形态能成立的前提。
- `ReplayBuffer` 以 GRPO 组为单位取样，一个组由它最慢的一条决定何时可取。
- driver 按长度重排键再切成 dp 份：不同 dp 拿不同的键，同一 dp 的各个 tp rank 拿相同的键。
- 三种 trainer 模式共用这条通路，差别只在等的时候生成停没停。
- 同步 ① 贵在等：搬运几秒，长尾 196 秒。一步的样本占主机内存 3.3–5.0 GB，异步模式约 8 GB。

**落地顺序**：

1. 在 8 卡上用 `sync` 模式跑几步，在 `_step_once` 里打印传给 worker 组的 `batch`，确认它是 `KVBatchMeta` 而不是张量。
2. 看 `_compute_advantage` 里 `tq.kv_batch_get` 取了哪几列，和第三章的表对一遍。
3. 按第六章的算式估一遍自己任务的主机内存，再定 `num_data_storage_units`。

### 2. verl 源码位置

| 内容 | 位置 |
|---|---|
| 一步的控制流、按长度重排键 | `verl/trainer/ppo/v1/trainer_base.py` 的 `PPOTrainer._step_once`、`_balance_batch` |
| 一个 prompt 的 $$G$$ 个 session、轨迹写入 | `verl/trainer/ppo/v1/agent_loop_tq.py` 的 `AgentLoopWorkerTQ` |
| 取样、淘汰与补发 | `verl/trainer/ppo/v1/replay_buffer.py` |
| 键与张量的互换 | `verl/utils/transferqueue_utils.py` 的 `tqbridge` |
| 键的切分与分发 | `verl/single_controller/base/decorator.py` 的 `make_nd_compute_dataproto_dispatch_fn` |
| 样本存储 | 外部包 `transfer_queue`（0.1.12）的 `TransferQueueController`、`SimpleStorageUnit` |

Table: 样本通路在 verl v0.10.0 里的位置

负载均衡、推理服务等其余的类，以及它们怎样连成一步，在[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html)里顺着代码走一遍。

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

10. 8 条回答的 `seq_len` 依次是 13、11、9、8、5、3、5、6，训练器 dp = 2、tp = 2。为什么不能直接对半切？切好之后，4 个 rank 一共有几份不同的键？

    <details markdown="1"><summary>答案</summary>

    直接对半切是 41 对 19，token 少的那组要等另一组。先按长度重排键，得到 13 + 8 + 3 + 6 = 30 和 11 + 9 + 5 + 5 = 30。4 个 rank 只有 2 份不同的键：同一个 dp 组里的两个 tp rank 切的是模型，输入必须相同，所以拿同一份。

    </details>

[^q0]: 五类进程。推理引擎生成回答；`AgentLoopWorker`（CPU 侧 Ray actor）收回回答，写完一条就存进 TransferQueue；TransferQueue 自己的元数据服务和存储单元是独立的 CPU 侧进程；driver 上的 `ReplayBuffer` 只读标签，凑够 $$B$$ 个结束的组，把键按长度重排、切开，经 Ray RPC 传给 worker 组；每个 hybrid worker 按键从存储单元取自己那几行，算完写回新的列。详见[第一章](#一总览)、[第三章](#三样本存在哪transferqueue)、[第五章](#五样本怎样取出来分给各个-rank)。
[^q1]: 分两种。调用里流过的只有 `KVBatchMeta`，也就是键与标签，样本的张量（3.3–5.0 GB）不随调用走。driver 自己要算的东西会读回结果列：改名 `old_log_probs` / `ref_log_prob`、算优势、算指标，一步合计约 8 GB（估算）；样本随调用走则约 14 GB。详见[第三章](#三样本存在哪transferqueue)。
