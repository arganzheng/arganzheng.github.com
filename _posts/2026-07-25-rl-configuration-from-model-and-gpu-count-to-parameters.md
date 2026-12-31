---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（12）：配置推导——从模型与卡数到一组参数"
subtitle: "Deriving an RL Training Configuration from Model Size and GPU Count"
tags: [RL, verl, vLLM, Megatron, FSDP, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-07-25
---

> **更新 @2026-12-30**：本文的配置项以 verl v0.10.0 为准；推理侧是 vLLM v0.35.0，训练侧的 Megatron 分组以 Megatron Core 0.21.0 为准。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

手上有一个 32B 的模型、128 张 H100，要做 GRPO。配置文件里等着填的有几十项：用哪种 trainer 模式，两个池各分几张卡，训练和推理各切几份，多久同步一次权重，样本最多允许旧几个版本。

常见的做法是找一份别人的配置改。模型、卡数、回答长度变了之后，那份配置为什么是那些值，就没人说得清。前面各篇已经把每一项背后的账算过一遍，这一篇把它们连成一个顺序：每一步的输出是下一步的输入，从模型和卡数一直推到一份能抄的 YAML。

本篇的核心问题：

> **给定模型和卡数，形态、卡的配比、两套并行、同步和异步参数怎样一步步算出来？[^q0] 按这份配置，整个集群该跑多快，差得远时先调哪里？[^q1]**

版本：verl v0.10.0、vLLM v0.35.0、Megatron Core 0.21.0。**两个算例都是估算**，用的是[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的公式，不是在这么多卡上跑出来的结果。

## 一、总览

本篇先给出六步的顺序和两套并行的原则，再用两个规模各走一遍。第一遍是 32B，六步顺着走完；第二遍是 671B，走到第二步会撞上显存，要折回来重分卡。配置定了之后，它对应一份资源申请和一个预期速度。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先讲六步和两套并行的原则，再用 32B 与 671B 各走一遍，得到资源申请和预期速度
flowchart TB
    C2["<b>推导的六步（第二章）</b><br/>• 九个符号<br/>• 账 → 形态与配比 → 训练侧 → 推理侧 → 同步 → 异步参数"]
    C3["<b>两套并行怎样定（第三章）</b><br/>• 训练侧：放得下状态，通信少<br/>• 推理侧：给 KV 多留显存<br/>• 32B 用 TP=1，KV 只剩 6 GB；TP=2 每卡 39 GB"]
    subgraph G["用两个规模各走一遍（第四、五章）"]
        direction TB
        C4["<b>算例一：32B，128 卡（第四章）</b><br/>• 每步：公式 → 代入 → 得数 → 选什么<br/>• 80 张推理 + 48 张训练，一步 1170 秒<br/>• 一份可以抄的 YAML"]
        C5["<b>算例二：671B，512 卡（第五章）</b><br/>• 按时间配是 352 : 160<br/>• 160 张卡放不下训练状态<br/>• 退到 256 : 256，瓶颈换到生成"]
        C4 -->|"换成 MoE，哪一步会变"| C5
    end
    C6["<b>向平台要什么（第六章）</b><br/>• 两个 GPU 池、一个沙箱池、跨池网络<br/>• 一起启动、故障域"]
    C7["<b>全步 MFU：该跑多快（第七章）</b><br/>• 分母是全部 GPU<br/>• 100% → 52.0% → 27.8% → 13.3% → 13.2%<br/>• 跑起来后先修最慢的一段"]
    C2 -->|"第三、四步各有自己的原则"| C3
    C3 -->|"原则齐了，代入真实规模"| C4
    C5 -->|"配置变成一份资源申请"| C6
    C6 -->|"资源到位，该跑多快"| C7
    classDef a fill:#e3f2fd,stroke:#1565c0;
    classDef b fill:#fff8e1,stroke:#f9a825;
    classDef c fill:#e8f5e9,stroke:#2e7d32;
    class C2,C3 a;
    class C4,C5 b;
    class C6,C7 c;
```

**说明**：

- **推导的六步**：每一步要什么、给出什么、依据在哪篇（[第二章](#二推出配置的六步)）。
- **两套并行怎样定**：训练侧和推理侧的目标不同，所以同一个模型切法不同（[第三章](#三两套并行怎样定)）。
- **算例一**：32B dense 模型，六步都顺，末尾是一份 YAML（[第四章](#四算例一32b128-张-h100)）。
- **算例二**：671B MoE，按时间算出的卡数放不下训练状态，形态和配比都要重想（[第五章](#五算例二671b-moe512-张-h100)）。
- **向平台要什么**：RL 任务申请的是一组不同的资源，不是「N 张卡」（[第六章](#六向平台要什么)）。
- **全步 MFU**：先有预期值，才知道实测差多少、差在哪一段（[第七章](#七全步-mfu这份配置该跑多快)）。

### 1. 本文的章节安排

| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | 推出配置的六步 | 按什么顺序算，每步的输入从哪来 |
| 三 | 两套并行 | 训练侧和推理侧为什么切法不同 |
| 四 | 算例一：32B / 128 卡 | 六步各得什么数，怎样写进 YAML |
| 五 | 算例二：671B / 512 卡 | 按时间配的卡数放不下时怎么办 |
| 六 | 向平台要什么 | 这份配置对应哪些资源和服务 |
| 七 | 全步 MFU | 该跑多快，慢了先调哪里 |
| 八 | 小结 | 要点、速查表、落地顺序 |
| 九 | 自测 | — |

Table: 本文的章节安排

## 二、推出配置的六步

### 1. 九个符号

| 符号 | 意思 | 算例一里的值 |
|---|---|---|
| $$N$$ | 模型参数量 | 32.8 B |
| $$B$$、$$G$$ | 一步的 prompt 数、每个 prompt 的回答数 | 512、16 |
| $$P$$、$$\bar L$$、$$L_{max}$$ | prompt 长度、回答的平均长度、回答的长度上限（token） | 1 K、8 K、32 K |
| $$T_{thr}$$ | 生成的吞吐部分：所有卡都写满时，写完全部 token 要多久 | 650 s |
| $$T_{tail}$$ | 生成的长尾：大部分回答已写完，还在等最长几条的时间 | 400 s |
| $$T_{fwd}$$、$$T_{train}$$ | 前向打分（参考模型、旧策略）和训练的时间；两者之和记作 $$T_t$$ | 150 s、290 s |
| $$f$$ | 长尾占生成时间的比例，$$T_{tail} / (T_{thr} + T_{tail})$$ | 38% |
| $$c$$ | 一个推理实例同时能写几条回答，由 KV 池大小决定 | 58 |
| $$T_{mb}$$、$$T_{sync}$$、$$k$$ | 训练一个 mini-batch 的时间、一次权重同步的时间、每训几个 mini-batch 同步一次 | 292 s、15 s、2 |

Table: 本篇用到的符号

$$T_{thr}$$、$$T_{tail}$$、$$T_t$$ 都先假设**全部卡都来做这一段**，这样形态还没定时就能算。分卡之后再按各自的卡数换算。

另外两个记号：$$n_r$$、$$n_t$$ 是推理池和训练池的卡数；$$16N$$ 字节是训练状态的大小（bf16 的参数和梯度各 2 字节，fp32 的主权重 4 字节，Adam 两份动量 8 字节）。

### 2. 六步的输入和输出

| 步 | 输入 | 输出 | 依据 |
|---|---|---|---|
| 1 | 模型规格 · B / G / P / L̄ / L_max · 卡数 · 任务形态 | 三段时间 T_thr / T_tail / T_fwd / T_train · KV 与并发 · 长尾占比 f | [《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的账 |
| 2 | f · 卡数 · 模型大小 · 是否 Agent | 形态（sync / colocate_async / separate_async）· 配比 n_r : n_t · 沙箱数 | [《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html) + [《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html) |
| 3 | 模型大小 · n_t · 序列长度 | 训练侧：FSDP 或 Megatron<br/>TP / PP / EP / CP<br/>offload<br/>动态 token batch | [《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html) + [《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) |
| 4 | 模型大小 · n_r · L_max · 并发目标 | 推理侧：TP / EP / DP 实例数<br/>gpu_memory_utilization<br/>max_num_seqs<br/>CUDA graph 尺寸<br/>dtype | [《大模型推理系统揭秘》](/deep-dive-into-vllm.html) + [《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) |
| 5 | 形态 · 模型大小 · 训练后端 | 同步后端：naive / nccl / nixl / sharded_nixl / delta_sharded<br/>bucket<br/>量化传输<br/>LoRA 只传 adapter | [《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html) |
| 6 | 形态 · T_sync · T_mb | 异步参数：parameter_sync_step · max_off_policy_threshold · drop / wait · warmup · gen_batch_size · rollout_correction | [《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html) |

Table: 从账推配置的六步：输入、输出与依据

前一步没定，后一步就没法算：第 3、4 步要先知道每个池几张卡，第 6 步要先知道一次同步几秒。反过来也有一条回路：第 3 步发现训练状态放不下，就要回第 2 步重分，第五章会碰到。

## 三、两套并行怎样定

### 1. 两边的目标不同

|  | 训练侧 | 推理侧 |
|---|---|---|
| 目标 | 放下 16N + 激活；通信 / 计算比最低 | 每卡 token/s 最高 = 并发 c 最大 → 权重副本占得越少越好 |
| TP | 尽量小（NVLink 内），dense 32B 以下不用 | dense：让 (M − 权重/tp) 最大化 KV，同时 TP 通信不进 decode 关键路径 → 8B tp=1、32B tp=2、70B tp=4 |
| PP | 大模型放不下时用；RL 的样本长短不一，流水线的空档（气泡）更大 | 不用（延迟） |
| EP | MoE 的一种分片方式，是否开启及分组规则取决于后端；不要和普通 DP 重复乘卡数 | 本文 vLLM 启用 EP 的口径：context parallel = 1 时，EP = TP × DP；不是额外一维 |
| DP | 静态 CP 下，普通 DP = 总卡数 / (TP × PP × CP)；专家 EDP 另算 | PP = 1 时，组数 = n_r / (TP × DP)，每组有 DP 个请求副本；不是 n_r / (TP × EP) |
| CP | L_max ≥ 32 K 时训练侧要；RL 的变长序列让 dynamic CP 有价值 | 不用（KV 按序列分配即可） |
| dtype | bf16 或 FP8（MoE） | FP8 优先（权重副本减半 → KV 池变大 → c 变大） |
| batch | 按 token 打包（dynamic bsz）；mini-batch 数 = B / mini_bs | max_num_seqs 按 c 设；chunked prefill 开 |

Table: 训练侧与推理侧并行配置的选法

- **训练侧先保证放得下**。参数、梯度、优化器状态共 $$16N$$ 字节，摊到 $$n_t$$ 张卡上，再给激活留空间。放得下之后，切得越少，通信越少。
- **推理侧先保证 KV 池够大**。每张卡的 decode 吞吐由同时写几条决定，KV 池装得下几条，就能同时写几条。权重占得越少，KV 池越大。

### 2. 代入 32B：推理侧为什么是 TP = 2

一张 H100 有 80 GB，`gpu_memory_utilization = 0.9` 时 vLLM 能用 72 GB。32B 的 bf16 权重是 66 GB：

![32B 模型用 TP = 1 与 TP = 2 时，每张卡的显存分给权重和 KV 池各多少](/img/in-post/rl-configuration-tp1-tp2-kv.svg)

**说明**：

- **TP = 1**：一张卡放完整的权重，KV 池只剩 72 − 66 = 6 GB。一条在飞的回答平均占 1.3 GB，只能同时写 4 条。
- **TP = 2**：每张卡放一半权重 33 GB，剩 39 GB 给 KV 池。两张卡合起来 78 GB，能同时写 58 条，平均每张卡 29 条，是 TP = 1 的 7 倍。
- **TP = 4** 的 KV 池更大，但每个 decode 步都要在 4 张卡之间通信，TP = 2 的并发也已经够用。70B 才需要它。

每条 1.3 GB 是这样来的：每个 token 的 KV 是 256 KiB，在飞的回答平均写到一半，加上 prompt 是 1 K + 4 K = 5 K 个 token。

### 3. 切法不同的代价

训练侧的 32B 用 FSDP，不切 TP；推理侧是 TP = 2。同一个参数两边的分片对不上，所以每次同步权重都要重新拼、重新切，这就是[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)里布局映射的来源。两边都要按专家切的 MoE 最复杂，第五章的 671B 就是。

## 四、算例一：32B，128 张 H100

任务：Qwen3-32B 规格的推理模型，GRPO，规则奖励。$$B = 512$$、$$G = 16$$，一步 8192 条回答；$$P = 1$$ K、$$\bar L = 8$$ K、$$L_{max} = 32$$ K。128 张卡是 16 台 8 卡机器。

### 1. 第 1 步：算账

先假设 128 张卡全部做每一段，推理按 TP = 2，共 64 个实例。

| 要算的 | 公式 | 代入 | 得数 |
|---|---|---|---|
| 一步的 token 数 | $$BG(P + \bar L)$$ | 8192 × 9 K | 74 M |
| 一步的 FLOP | $$12N \times$$ token 数 | 12 × 32.8 B × 74 M | 29 EFLOP |
| 每实例并发 $$c$$ | KV 池 ÷ 每条的 KV | 78 GB ÷ 1.3 GB | 58 |
| 总并发 | 实例数 × $$c$$ | 64 × 58 | 3700 条，8192 条分 2.2 波 |
| 一个 decode 步 | 要读的字节 ÷ 有效带宽 | (66 + 78) GB ÷ (2 × 3.35 TB/s × 0.6) | 36 ms |
| 每卡 decode 吞吐 | $$c$$ ÷ TP ÷ 步时 | 58 ÷ 2 ÷ 0.036 | 800 token/s |
| $$T_{thr}$$ | 回答 token ÷ 总吞吐 | 67 M ÷ (128 × 800) | 650 s |
| $$T_{tail}$$ | 最长比平均多写的步数 × 低并发时的步时 | 24.6 K × 66 GB ÷ 4 TB/s | 400 s |
| $$T_{fwd}$$ | $$4N \times$$ token ÷ 算力（MFU 50%） | 4 × 32.8 B × 74 M ÷ (128 × 989 T × 0.5) | 150 s |
| $$T_{train}$$ | $$6N \times$$ token ÷ 算力（MFU 40%） | 6 × 32.8 B × 74 M ÷ (128 × 989 T × 0.4) | 290 s |

Table: 算例一第 1 步：从规格到三段时间

共置同步时四段接着做，加上约 5 秒的切换，一步约 **1500 秒**。长尾占生成的 $$f = 400 / 1050 = 38\%$$。

### 2. 第 2 步：选形态，分卡

**形态**：长尾占 38%，异步能把它省掉。[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)里有两种异步：`colocate_async` 和 `separate_async`，等卡数下差不多快（verl 官方在 35B-A3B 上测得 1.55 倍和 1.62 倍）。这里选 `separate_async`，因为两边的并行配置互不迁就，推理池也可以单独加卡。

**配比**：两边同时跑，时间相等才没有人等。按 $$T_{thr} : T_t = 650 : 440 \approx 3 : 2$$ 分，是 76 : 52。

**按整机取整**：76 和 52 都不是 8 的倍数，附近有两种分法：

| 推理 : 训练 | 推理池写完一批 | 训练池训完一批 | 一步 |
|---|---|---|---|
| 76 : 52（理想值） | 650 × 128 / 76 = 1095 s | 440 × 128 / 52 = 1085 s | 1095 s |
| 80 : 48（选它） | 650 × 128 / 80 = 1040 s | 440 × 128 / 48 = 1170 s | 1170 s |
| 72 : 56 | 1155 s | 1005 s | 1155 s |

Table: 128 张卡的三种分法

两种整机分法只差 1%。选 80 : 48 是因为训练中回答通常越来越长，先不够用的会是推理池，给它留一点余量。

![128 张卡切成 80 张推理和 48 张训练，一步的墙钟从 1500 秒降到 1170 秒](/img/in-post/rl-configuration-split-80-48.svg)

**说明**：

- 共置同步：四段都用 128 张卡，但要一段接一段。长尾的 400 秒里，几条回答占着全部的卡。
- 分离异步：每一侧的卡少了，单段变慢，但两条同时走，长尾也不再挡着训练。一步由慢的那条决定，1170 秒，快 1500 / 1170 ≈ 1.28 倍。
- 训练池比推理池慢 130 秒，成了瓶颈。这是取整的代价。

> [!NOTE] 最常见的算错：把总时间按比例缩短
>
> 「推理池分到 3/5 的卡，所以一步是 650 × 3/5 = 390 秒」是错的。分卡之后，每一侧能用的卡变少，时间只会变长。正确的算法是**用每一侧自己的卡数各算一遍，再取较大的那个**：推理 650 × 128 / 76，训练 440 × 128 / 52，约 1090 秒。

> [!NOTE] 回答变长之后，异步还划算吗
>
> 平均长度从 8 K 涨到 12 K、上限仍是 32 K 时，$$c$$ 降到 41，$$T_{thr}$$ 约 1370 秒；最长与平均只差 20 K 步，$$T_{tail}$$ 约 340 秒，$$f$$ 反而降到 20%。共置约 2360 秒，异步约 2020 秒，只快 1.17 倍。
>
> 上限也涨到 64 K 时，$$f$$ 才回到 39%，快 1.4 倍。**决定异步收益的是最长与平均的差，不是平均长度。**

### 3. 第 3 步：训练侧

训练状态 $$16N$$ = 525 GB，摊到 48 张卡是每卡 **11 GB**，离 80 GB 很远。于是：

- **并行**：FSDP2 就够，不用 TP、PP，也不用 offload。8 K 的序列加上重计算，激活也放得下。
- **打包**：`use_dynamic_bsz`、`use_remove_padding`、`use_fused_kernels` 默认都开着，不用改。`ppo_max_token_len_per_gpu` 从 16 K 起，按剩余显存试到 24 K。
- **mini-batch**：`ppo_mini_batch_size = 128`（按 prompt 数计），512 个 prompt 分 4 个 mini-batch。
- **参考模型**：只做前向，设 `param_offload = True` 放在主机内存里。fp32 权重 131 GB，每卡 2.7 GB，前向时逐层搬上来，约 0.1 秒。

### 4. 第 4 步：推理侧

- **并行**：TP = 2（第三章算过），80 张卡是 40 个实例。
- **显存**：推理池独占这些卡，`gpu_memory_utilization = 0.9`。CUDA graph 的尺寸列表用默认的，不用为省显存去减。
- **并发上限**：`max_num_seqs = 128`。它比 $$c = 58$$ 大，真正限住并发的是 KV 池。
- **chunked prefill** 默认开着。

FP8 值得试：权重每卡降到 16 GB，KV 池从 78 GB 涨到 110 GB，$$c$$ 从 58 涨到 85。开关是 `rollout.quantization.linear=FP8_BLOCK`，由训练器导出权重时量化。开之前先做一次固定 prompt 的对比，做法见[《可观测与排障》](/rl-observability-and-troubleshooting-detect-locate-recover.html)的开训前检查。

### 5. 第 5 步：同步

两个池不在同一批卡上，默认的 `naive` 后端用不了。集群固定、不会中途加减实例，选 `nccl`：

- FSDP 按 fp32 发，全量 131 GB，跨机约 **15 秒**（verl 在 32B 上实测 14–18 秒）。
- bucket 用默认的 2048 MB。同时有两块在用，每卡占 4 GB。
- 这 15 秒占同步间隔的多少，由下一步的 $$k$$ 决定。占得太多时再考虑只传变化的 `delta_sharded`，它要求推理引擎换成 SGLang。

### 6. 第 6 步：异步参数

训练池 1170 秒训 4 个 mini-batch，$$T_{mb} \approx 292$$ 秒。取 $$k = 2$$，每 585 秒同步一次，推理池每次停 15 秒，占 15 / 600 = 2.5%。

![算例一异步一步的时间线：训练池跑 4 个 mini-batch，每 2 个同步一次，推理池只在同步时停下](/img/in-post/rl-configuration-async-timeline.svg)

**说明**：

- 训练池一直在训，每 2 个 mini-batch 推出一版新权重。verl 把这 2 个算作一个 `global_steps`，所以 `data.train_batch_size` 要填 2 × 128 = 256，不是 512。
- 推理池一直在写。同步时停下，换好权重后接着写没写完的回答。
- 一条平均长度的回答要写约 300 秒，多半在同一版权重里写完；写满 32 K 的那条要 32 K × 36 ms ≈ 1180 秒，中间换了两次权重。

其余参数：

- `max_off_policy_threshold = 4`：最长的回答跨 2 个版本，写完后在缓冲里最多再等 1 个左右，取 4 留了余量。
- `max_off_policy_strategy = wait`：超过上限时等它，不丢。长回答最容易超，丢掉它们会让训练数据偏短。
- `num_warmup_batches = 1`；`gen_batch_size` 不用设，异步下固定为 1。
- 修正用 decoupled 路径（`bypass_mode = false`），`rollout_is = token`，权重上限 2.0。为什么这样选见[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)。

**预期的全步 MFU**：29 EFLOP ÷ (128 × 989 TFLOPS × 1170 s) ≈ **20%**。

### 7. 写成一份 YAML

```yaml title="算例一的配置（verl v0.10.0，每项注明来自第几步）"
algorithm:
  adv_estimator: grpo
  rollout_correction:
    bypass_mode: false              # 第 6 步：decoupled，用重算的旧策略 logprob
    rollout_is: token               # 第 6 步
    rollout_is_threshold: 2.0       # 第 6 步

data:
  train_batch_size: 256             # 第 6 步：必须等于 k × ppo_mini_batch_size
  max_prompt_length: 1024           # 任务：P
  max_response_length: 32768        # 任务：L_max

trainer:
  nnodes: 6                         # 第 2 步：48 张训练卡
  n_gpus_per_node: 8
  v1:
    trainer_mode: separate_async    # 第 2 步
    separate_async:
      parameter_sync_step: 2        # 第 6 步：k
      num_warmup_batches: 1         # 第 6 步
    sampler:
      max_off_policy_threshold: 4   # 第 6 步
      max_off_policy_strategy: wait # 第 6 步

actor_rollout_ref:
  actor:
    strategy: fsdp2                 # 第 3 步：每卡 11 GB，不用 TP / PP
    use_kl_loss: true               # 任务：带参考模型的 KL
    ppo_mini_batch_size: 128        # 第 3 步：512 个 prompt 分 4 份
    ppo_max_token_len_per_gpu: 16384  # 第 3 步：按剩余显存往上试
  ref:
    fsdp_config:
      param_offload: true           # 第 3 步：参考模型放主机内存
  rollout:
    name: vllm
    n: 16                           # 任务：G
    nnodes: 10                      # 第 2 步：80 张推理卡
    n_gpus_per_node: 8
    tensor_model_parallel_size: 2   # 第 4 步
    gpu_memory_utilization: 0.9     # 第 4 步：独占
    max_num_seqs: 128               # 第 4 步
    max_model_len: 33792            # P + L_max
    checkpoint_engine:
      backend: nccl                 # 第 5 步
      update_weights_bucket_megabytes: 2048   # 第 5 步
```

这里没写的都用默认值。模型路径、数据文件和奖励函数要自己补上。

## 五、算例二：671B MoE，512 张 H100

换成 DeepSeek-V3 规格：总参数 671 B，一次前向只激活 37 B。任务是代码题，沙箱跑测试给分。$$B$$、$$G$$、$$P$$、$$\bar L$$ 与算例一相同。

这个算例要说明一件事：**按时间配出来的卡数，显存可能放不下**。算例一每张训练卡只占 11 GB，第 3 步是一带而过；671B 在这一步会被挡回去。

### 1. 第 1 步：算账

推理侧 32 张卡一个引擎组，组内 TP = 8、DP = 4，专家跨 32 张卡切。账用[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的脚本算：

```bash title="算例二的账"
python rl_ledger.py --model dsv3 --tp 32 --dp 4 --gpus 512 --P 1024
```

| 量 | 值（512 张卡全部做每一段） |
|---|---|
| 一步的 FLOP | 33 EFLOP（按激活的 37 B 算） |
| 每组能装下的并发 | 567 条（每张卡 51 GB KV 池，每个 token 69 KiB） |
| 总并发 | 16 组，装得下全部 8192 条，一波写完 |
| $$T_{thr}$$ | 273 s |
| $$T_{tail}$$ | 256 s |
| $$T_{fwd}$$、$$T_{train}$$ | 44 s、83 s，合计 $$T_t = 127$$ s |
| 训练状态 $$16N$$ | 10.7 TB |

Table: 算例二第 1 步的账

和 32B 比，FLOP 差不多，要存的字节却多了 20 倍。共置同步一步是 273 + 256 + 127 + 切换 2 + 同步 27 ≈ 685 秒，其中同步按 400 Gb/s 网卡的标称带宽算，实际会更长。

### 2. 第 2 步：按时间配是 352 : 160

长尾占生成的 48%，异步的收益比算例一更大。先试 `separate_async`：

$$n_r : n_t = 273 : 127 \approx 2.1 : 1$$

推理池要是 32 的倍数，凑整是 **352 : 160**。两边分别是 386 秒和 406 秒，只看时间很合适。

### 3. 第 3 步：160 张卡放不下

训练侧用 Megatron，TP = 4、DP = 8，PP 随卡数变，专家跨 TP × DP = 32 张卡切。每张卡的训练状态有两部分：

- **专家**：约 654 B 参数，全部训练卡均摊，$$654 \times 16 / n_t$$ GB；
- **其余参数**：约 17 B，只按 TP × PP 切，8 个 DP 副本各存一份，$$17 \times 16 / (4 \times PP)$$ GB。

[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)给过一条经验线：训练状态加激活不超过 70 GB，剩下 10 GB 留给通信缓冲、CUDA 上下文和碎片。四种分法对照：

| 推理 : 训练 | PP | 专家 | 其余 | 每卡状态 | 留给激活 | 推理池 | 训练池 | 一步 |
|---|---|---|---|---|---|---|---|---|
| 352 : 160 | 5 | 65 GB | 14 GB | 79 GB | 放不下 | 386 s | 406 s | — |
| 320 : 192 | 6 | 55 GB | 11 GB | 66 GB | 4 GB | 424 s | 338 s | 424 s |
| 288 : 224 | 7 | 47 GB | 10 GB | 56 GB | 14 GB | 471 s | 290 s | 471 s |
| 256 : 256 | 8 | 41 GB | 8.5 GB | 49 GB | 21 GB | 530 s | 254 s | 530 s |

Table: 四种分法的显存与时间

![四种分法下每张训练卡的状态大小，对照 80 GB 的卡和 70 GB 的经验线](/img/in-post/rl-configuration-671b-train-memory.svg)

**说明**：

- 352 : 160 只看均摊是 67 GB，好像能放下；加上在 DP 间复制的那部分，是 79 GB，已经顶到卡的上限。
- 320 : 192 只剩 4 GB 给激活，太紧。
- **先用 256 : 256 起跑**，量出真实的激活峰值，有余量再换 288 : 224，一步能从 530 秒降到 471 秒。

于是瓶颈从两边平衡变成了**生成**：训练池一半时间在等样本。一步 530 秒，仍比共置同步的 685 秒快 1.29 倍，全步 MFU 约 12%。

> [!NOTE] 另一条路：共置加异步
>
> 分离形态多给训练池的卡，不是因为它忙，是因为它装不下。`colocate_async` 没有这个问题：训练状态摊到全部 512 张卡，每卡约 29 GB，生成时挪到主机内存。按同一本账，一步是 273 + 127 + 切换 2 + 同步几十秒，约 430–480 秒，比 256 : 256 还快。
>
> 代价是同步时每张卡的专家要按推理侧的切法重新分一遍，以及推理和训练只能用同一批卡。DeepSeek-V4.1-Flash 选的就是共置加异步，做法见[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的[第八章第 5 节](/async-rl-staleness-partial-rollout-and-off-policy-correction.html#5-deepseek-v41共置也能异步)。两条路都值得作候选，用实测的同步时间来定。

> [!NOTE] 这个算例的假设和源码依据
>
> - **32 张卡是一个引擎组**，不是 TP 再乘一个独立的 EP。verl 的 [`RolloutConfig.__post_init__`](https://github.com/verl-project/verl/blob/v0.10.0/verl/workers/config/rollout.py) 要求 `expert_parallel_size = tensor_model_parallel_size × data_parallel_size`，[`RolloutReplica`](https://github.com/verl-project/verl/blob/v0.10.0/verl/workers/rollout/replica.py) 的组规模是 TP × DP × PP；vLLM 的 [`FusedMoEParallelConfig`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/fused_moe/config.py) 也按 TP、DP 形成专家组。写成 TP = 8、EP = 4 不行。
> - **每卡 51 GB 的 KV 池是估算**：72 GB 减去 FP8 权重的均摊 21 GB。没有扣非专家权重在 DP 间的复制和运行时的峰值。真实值看启动日志：vLLM 预热、捕获 CUDA graph 之后，按实测的剩余显存决定 KV 池大小（[`GPUWorker`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu_worker.py)）。启动时有别的进程占着显存也不报错，只是 KV 池变小、并发变低。
> - **KV 不能再除以 TP**：MLA 每层只存 512 + 64 个数，每个 rank 各存一份，61 层的 bf16 是 70,272 字节 / token。依据是 [`ModelConfig.get_num_kv_heads`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/model.py) 在 MLA 下返回 1，[`MLAAttentionSpec`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py) 按压缩后的部分计字节。
> - **16 字节 / 参数是粗算**：FP8 指推理侧的权重。训练侧就算用 FP8 做计算，主权重和优化器状态仍是 fp32。
> - **PP 不能整除 61 层**，要给出不均匀的分层，按层数最多的那一级再核一次显存。
> - 模型尺寸取自 [DeepSeek-V3 的固定配置](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/config.json)。不启用 MTP。

### 4. 训练侧的分组不能随便换

256 张卡写成 Megatron 的参数是 TP = 4、PP = 8、DP = 8，ETP = 1、EP = 32。这里有两套计数：普通参数按 TP × PP × DP = 256，专家按 ETP × EP × PP × EDP = 1 × 32 × 8 × 1 = 256。EP 不能在普通 DP 之外再乘一次（见 Megatron Core 的 [`initialize_model_parallel`](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.21.0/megatron/core/parallel_state.py)）。

EDP 是专家的副本数，不能大。换成 PP = 2、ETP = 4、EP = 8，EDP 就是 4，专家状态存 4 份，每卡约 160 GB。

$$L_{max} = 32$$ K 时可能还要按序列切（CP）。verl 的 [`_check_dcp_unsupported_features`](https://github.com/verl-project/verl/blob/v0.10.0/verl/workers/engine/megatron/transformer_impl.py) 不允许 dynamic CP 和 FP8 训练同时开。

### 5. 第 4 到 6 步

**第 4 步，推理侧**：256 张卡是 8 个引擎组，32 个 DP 副本。并发 8 × 567 ≈ 4500 条，8192 条要写 1.8 波。

```yaml title="算例二的推理侧"
actor_rollout_ref.rollout:
  tensor_model_parallel_size: 8
  data_parallel_size: 4
  expert_parallel_size: 32          # 必须等于 TP × DP
  quantization:
    linear: FP8_BLOCK
```

**第 5 步，同步**：FP8 的 671 GB，有效带宽按[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)的 8.5–21.7 GB/s，纯传输 **30–80 秒**，还没算量化、重排和装载。后端没有多少选择：[`delta_sharded`](https://github.com/verl-project/verl/blob/v0.10.0/docs/advance/delta_weight_sync.md) 只接 SGLang，也不支持 Megatron 到 vLLM FP8；[`sharded_nixl`](https://github.com/verl-project/verl/blob/v0.10.0/docs/advance/sharded_nixl_weight_sync.md) 遇到量化配置启动时就报错。剩下 `nccl` 和 `nixl`，都要端到端验证一次量化的 scale 有没有传到。

**第 6 步，异步参数**：一步 530 秒、4 个 mini-batch，平均每 132 秒训完一个。

| $$k$$ | 多久同步一次 | 推理池每次停 30–80 秒，占 | 最长的回答（1170 秒）跨几版 |
|---|---|---|---|
| 1 | 132 s | 18%–38% | 9 |
| 2 | 265 s | 10%–23% | 4–5 |
| 4 | 530 s | 5%–13% | 2–3 |

Table: 算例二里同步间隔的取舍

推理池已经是瓶颈，再停下来等同步最不划算，所以从 $$k = 4$$ 起，`max_off_policy_threshold` 取 4–8，策略用 `wait`。这组值没有在这个规模上验证过，要按 staleness 和 reward 曲线回调。修正仍走 decoupled；MoE 另外要开路由回放，或者用 MIS 挡掉路由翻转的 token。

### 6. 沙箱要多少个

沙箱的数量用 Little 定律算：**同时占着的个数 = 每秒来几个 × 每个占多久**。256 : 256 时每 530 秒写完 8192 条，每秒 15.5 条。

| 任务 | 每条轨迹占沙箱多久 | 要同时开几个 |
|---|---|---|
| 写完再跑一次测试 | 30 s | 15.5 × 30 ≈ 460 |
| Agent，每条调用 20 次、每次 30 s | 600 s | 15.5 × 600 ≈ 9300 |

Table: 两种代码任务的沙箱并发

这是稳态的平均值，启动时间和突发要另留余量。第二行还有一处要当心：每条轨迹多等 600 秒，这段时间里它的 KV 要么占着、要么挪走再搬回来，生成时间就不是上面的 530 秒了，要按[《Agentic rollout》](/agentic-rollout-what-changes-on-the-gpu-side.html)的账重算。

## 六、向平台要什么

配置定了，要的资源也就定了。**RL 任务是「训练 + 服务 + 批处理」三合一的负载**：训练池像训练任务，推理池像在线服务，沙箱像批处理。它向调度器要的是一组不同的资源加几个服务，不是「N 张卡」。调度器要么把它当成三个任务，上面加一层编排，Ray 现在做的就是这件事；要么把「一组不同的资源一起启动」做成自己的能力。

本节只列引擎这一侧的要求：

| 资源 | 要求 | 与预训练任务的差别 |
|---|---|---|
| GPU 池 × 2 | 训练池 + rollout 池（+ 可选 RM 池），可以不同卡型；rollout 池要能弹性增减 | 预训练一个池、固定 |
| CPU 池 | 沙箱：每 GPU 几十到上百个容器的并发<br/>按排队深度弹性<br/>隔离级别（gVisor / microVM） | 预训练几乎不要 CPU |
| 主机内存 | 训练池：主机内存 = offload 字节 + 快照 + 异步 checkpoint 缓冲（32B/8 卡 > 500 GB / 机，其中锁页的是参考模型与快照） | 预训练的主机内存需求小 |
| 网络 | 训练池内 IB（集合通信）· rollout 池内 NVLink / IB（TP）· 两池之间 IB / RDMA（权重同步，几十 GB 到 TB 每步）· rollout ↔ 沙箱 HTTP（高并发小请求） | 预训练只有池内 |
| gang scheduling | 训练池 + rollout 池 + TransferQueue + agent loop worker 要同时起（否则首次同步 / 预热卡住）；沙箱池可以晚到 | 预训练只有一个 gang |
| 弹性 | rollout 实例可加可减（nixl 一类同步后端）<br/>训练池不能变卡数<br/>沙箱按需 | 预训练弹性 = 重启 |
| 抢占 | rollout 实例被抢占 → 在飞轨迹重发（成本 = 已生成部分）；训练池被抢占 = 重启 | 预训练被抢占 = 重启 |
| 故障域 | 一个 rollout 实例挂 → 只丢它的在飞<br/>一个训练 rank 挂 → 整步重来<br/>沙箱挂 → 该轨迹 failure | 预训练任一 rank 挂 = 重启 |
| 存储 | checkpoint（大模型分钟级写入要异步）· rollout trace · 沙箱镜像仓库带宽 | 预训练只有 checkpoint |

Table: 引擎对平台的要求

**一起启动**那一行（gang scheduling）最容易出事：推理池没起来，训练池的首次同步就一直等；训练池没起来，推理池拿不到权重。两边必须要么一起分到卡，要么都不分。沙箱可以晚一点。

> [!NOTE] 还有两样：端口和镜像
>
> | 资源 | 要求 | 与预训练任务的差别 |
> |---|---|---|
> | 端口 / 服务发现 | 每实例一个 HTTP 端口 + ZMQ IPC 套接字<br/>agent loop 要能找到实例<br/>网关要能被 harness 访问 | 预训练只有 MASTER_ADDR |
> | 镜像 | 训练镜像 + 推理镜像（可不同）+ 沙箱镜像（按任务，几千个） | 预训练一个镜像 |
>
> Table: 端口与镜像的要求

## 七、全步 MFU：这份配置该跑多快

### 1. 分母是全部 GPU，跟自己的预期值比

$$U = \frac{\sum_{\text{三段}} \text{FLOP}}{n_{\text{全部 GPU}} \cdot F_{peak} \cdot T_{step}}$$

分子是一步里生成、前向、训练的全部有用 FLOP，分母是**所有卡**（推理池 + 训练池 + 奖励模型池）的峰值算力乘墙钟。它和训练侧的 MFU（40% 上下）、decode 的 MFU（个位数）都不是一回事。

全步 MFU 的上限本来就低，8B 共置同步的场景只有 13%。所以跟别人的数字比没有意义，要跟**自己这份配置的预期值**比：算例一预期 20%，假如实测只有 12%，就有四成的时间花在账本之外，再逐项去找。

verl 的 `perf/throughput`（token / 秒 / GPU）和 `perf/time_per_step` 是它的原料。`separate_async` 的 `_get_n_gpus_for_throughput` 已经把独立推理池的卡算进了分母。

### 2. 从 100% 到 13%：损失瀑布

用[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的 8B 场景：64 张卡，共置同步，一步 810 秒。

![8B 共置同步场景的全步 MFU 瀑布：从 100% 逐项扣到 13.2%](/img/in-post/rl-configuration-mfu-waterfall.svg)

| 项 | 全步 MFU 的变化 | 计算口径 | 能动什么 |
|---|---|---|---|
| 峰值起点 | 100% | 全部卡全程按峰值算 | — |
| decode 是 memory-bound | −48.0 个百分点 | `405.3 × (1 − 0.04) / 810` | 结构性，只能靠更大的 c / 更好的 kernel / MLA / FP8 缩短这段 |
| 长尾 | −24.2 个百分点 | `196 / 810`：几条序列占着 64 张卡，近似空转 | [《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)、[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)：`colocate_async` / `separate_async` / 部分 rollout |
| 前向与训练未达峰值 | −14.5 个百分点 | `[72 × (1 − 0.5) + 136 × (1 − 0.4)] / 810` | [《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)的调优 |
| 切换 + 同步 | 约 −0.1 个百分点 | [《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)、[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)的亚秒级开销；810 s 已取整，这里只记量级 | 几乎不值得优化 |
| 模型估算的上限 | ≈ 13% | `100 − 48.0 − 24.2 − 14.5 − 0.1 ≈ 13.2` | 再减实际运行的开销 |

Table: 8B 推理场景的 MFU 损失分解（64 卡、共置同步、一步 810 秒）

**说明**：

- 每一项扣的是**全步 MFU 的百分点**，都除以同一个 810 秒。
- 生成的 602 秒拆成吞吐部分 405.3 秒和长尾 196.4 秒。4% 是吞吐部分的 MFU，不是整个生成段的。长尾按近似空转计，不在 decode 那一项里重复扣。
- 13.2% 之下还有账本没算的开销：Python 与调度、TransferQueue 读写、等奖励、验证、保存 checkpoint。实测常在 8%–10%。

同一个任务换成 `separate_async`（42 : 22），长尾那一项归零，一步 618 秒，$$6.80 \times 10^{18} / (64 \times 989 \times 10^{12} \times 618) \approx 17\%$$。

从瀑布图能读出优化的顺序：**先砍长尾，再提 decode 的并发，最后才是训练的 MFU**。和预训练正好相反。

### 3. 三个容易高估的地方

- **分母只算训练池**：上面的 42 : 22，只除以 22 张训练卡，MFU 会高估 64 / 22 ≈ 2.9 倍，17% 变成 50%。
- **只看总 token**：Agent 任务里八成 token 是环境返回的。它们的前向和反向都真实花了算力，分子里要算；但真正用来训练的只有两成。两个数字都要报。
- **漏掉验证和保存**：`test_freq = 5` 时，每 5 步多一次完整的生成，异步下还会和训练用的生成抢卡。32B 的 checkpoint 是 525 GB，每次几十秒到几分钟。它们进墙钟，不进分子。

### 4. 跑起来以后先调哪里

预期值是算出来的，跑起来总有差距。调的顺序是固定的循环：**给每一段计时 → 只改最慢的那段 → 重新计时**。改完一段，最慢的往往换成了另一段。

| 最慢的一段 | 怎样确认 | 先动什么 |
|---|---|---|
| 生成，卡没写满 | 每实例在飞请求数低于 $$c$$，或 KV 池占用很低 | 提高在飞的 prompt 数；检查 `max_num_seqs`、agent loop 的协程数 |
| 生成，卡写满了 | KV 池占用接近 100%，出现抢占 | FP8、调 TP、投机解码（MTP）；再不够就加推理卡 |
| 生成，等长尾 | `timing_s/gen` 里大半时间只有几条在写 | 换成异步的 trainer 模式 |
| 训练 | `timing_s/update_actor` 最大 | 提高 `ppo_max_token_len_per_gpu`；去掉不需要的 offload；把卡往训练池挪 |
| 同步 | `timing_s/update_weights` 超过步时间的 10% | 换后端，或增大 $$k$$ |

Table: 最慢的一段在哪，先动哪几项

Nebius 在 2026 年 11 月公布过一组[自动调参的结果](https://nebius.com/blog/posts/rl-auto-tuner-faster-training-steps-same-gpus)：4 个模型（Qwen3.8-27B、Qwen3.6-35B-A3B、GLM-5.3-Flash、DeepSeek-V4.1-Flash），数学和代码两类任务，共 8 个作业，8–40 张 B300。卡数不变，只改配置，单步快了 1.42–4.93 倍，中位约 3.5 倍；最大的一例是 GLM-5.3-Flash 的代码任务，从 2125 秒降到 431 秒。

省下的时间来自哪里，随任务变：

- **代码任务**：多数作业里异步占了 51%–62%，因为等沙箱和长尾的时间最长；DeepSeek-V4.1-Flash 上只占 24%。
- **数学任务**：有两例投机解码（MTP）占了 84% 和 73%，因为瓶颈就是逐个 token 写得慢。

这是厂商自己测的，对照的是没调过的默认配置，倍数不能直接搬到调过的系统上。能搬的是那个循环：先计时，再动最慢的一段。

## 八、本文小结

- **六步有先后**：账 → 形态与配比 → 训练侧 → 推理侧 → 同步 → 异步参数。每步用上一步的输出（[第二章](#二推出配置的六步)）。
- **两套并行各有目标**：训练侧先放得下 $$16N$$ 和激活，推理侧先给 KV 池留够显存。32B 用 TP = 2，每张卡的并发是 TP = 1 的 7 倍（[第三章](#三两套并行怎样定)）。
- **分卡之后用每侧自己的卡数重算**，一步是两边较慢的那个。128 张卡切成 80 : 48，一步从 1500 秒降到 1170 秒（[第四章](#四算例一32b128-张-h100)）。
- **按时间配完，还要过显存这一关**。671B 按时间是 352 : 160，每张训练卡要放 79 GB；退到 256 : 256，瓶颈换成生成（[第五章](#五算例二671b-moe512-张-h100)）。
- **一份配置对应一份资源申请**：两个 GPU 池、一个沙箱池、跨池网络，GPU 部分要一起启动（[第六章](#六向平台要什么)）。
- **全步 MFU 跟自己的预期值比**。优化顺序是先长尾、再并发、最后训练；每次只改最慢的一段（[第七章](#七全步-mfu这份配置该跑多快)）。

| 要定的 | 怎样算 | 32B / 128 卡 | 671B / 512 卡 |
|---|---|---|---|
| 形态 | 长尾占比 $$f$$ | 38% → `separate_async` | 48% → 两种异步都作候选 |
| 配比 | $$T_{thr} : T_t$$，按整机或整组取整，再过显存 | 80 : 48 | 352 : 160 放不下 → 256 : 256 |
| 训练侧 | $$16N / n_t$$ + 激活 ≤ 70 GB | FSDP2，每卡 11 GB | TP 4 × PP 8 × DP 8，每卡 49 GB |
| 推理侧 | $$c$$ = KV 池 ÷ 每条的 KV | TP 2，$$c = 58$$ | TP 8 × DP 4，每组 567 条 |
| 同步 | 字节 ÷ 有效带宽 | 131 GB，15 s | 671 GB，30–80 s |
| $$k$$ | 同步耗时占间隔几个百分点到一成 | 2 | 4 |
| 版本上限 | 最长回答跨几版，再加缓冲等待 | 4 | 4–8 |
| 一步 / 全步 MFU | 两边取较慢的 | 1170 s / 20% | 530 s / 12% |

Table: 两个算例的配置速查

**落地顺序**：

1. 量出你的任务的 $$\bar L$$ 和 $$L_{max}$$，用 `rl_ledger.py` 算出三段时间。
2. 按第二章的六步走一遍，每一步写下公式和得数，填进第四章的 YAML。
3. 核对训练侧的每卡状态：别忘了在 DP 间复制的那部分。
4. 用小规模跑几步，把实测的 KV 池大小、激活峰值、$$T_{sync}$$ 填回去重算。
5. 开跑后给生成、训练、同步三段计时，每次只改最慢的一段。

## 九、自测

1. 64 张卡，$$T_{thr} = 400$$ s、$$T_t = 200$$ s。按最优配比做分离异步，一步多久？有人算出 400 × 2/3 ≈ 267 s，错在哪？

   <details markdown="1"><summary>答案</summary>

   配比 2 : 1，约 43 : 21。推理池 400 × 64 / 43 ≈ 595 s，训练池 200 × 64 / 21 ≈ 610 s，一步约 610 s（不取整时是 $$T_{thr} + T_t = 600$$ s）。267 s 是把总时间按分到的卡的比例缩短了；卡变少，时间只会变长。

   </details>

2. 32B 模型的推理侧，为什么 TP = 1 装得下却不用？

   <details markdown="1"><summary>答案</summary>

   权重 66 GB，72 GB 可用显存里只剩 6 GB 给 KV 池，每条在飞的回答平均占 1.3 GB，只能同时写 4 条。TP = 2 每卡剩 39 GB，两张卡合起来写 58 条，每卡 29 条。decode 的吞吐由并发决定，差 7 倍。

   </details>

3. 671B 按时间配的是 352 : 160。$$16N / 160 = 67$$ GB，小于 80 GB，为什么还是放不下？

   <details markdown="1"><summary>答案</summary>

   67 GB 假设所有参数都均摊。专家确实均摊（65 GB），但其余约 17 B 参数只按 TP × PP 切，每个 DP 副本各存一份，TP 4 × PP 5 时每卡 14 GB，合计 79 GB。还没有算激活、通信缓冲和碎片。

   </details>

4. 全步 MFU 瀑布怎么做？上限 13% 到实测 8% 之间的差通常拆成哪几项？

   <details markdown="1"><summary>答案</summary>

   从 100% 逐项减到模型上限 13%：decode 受内存带宽限制（−48.0 个百分点）、长尾（−24.2）、前向与训练未达峰值（−14.5）、切换与同步（−0.1）。13% 到 8% 之间是模型没有算进去的运行开销：Python 与调度、TransferQueue 读写、等 reward、验证、保存 checkpoint。每项用 `marked_timer` 的阶段时间与推理引擎指标算出来。

   </details>

5. 算例二里 $$k$$ 从 2 改成 4，换来什么，付出什么？

   <details markdown="1"><summary>答案</summary>

   同步间隔从 265 s 变成 530 s，推理池停下来的时间从 10%–23% 降到 5%–13%。付出的是推理侧用的权重更旧：每一版权重要用 4 个 mini-batch 的时间。注意按版本号数的 staleness 反而变小（最长回答从跨 4–5 版变成 2–3 版），因为版本号每次同步才加一，不能只看这个数判断样本新不新。

   </details>

[^q0]: **六步**：先按「全部卡都做这一段」算出生成的吞吐部分、长尾、前向加训练三个时间；长尾占比决定要不要异步，$$T_{thr} : T_t$$ 决定配比；再分别定训练侧的切法（$$16N / n_t$$ 加激活不超过 70 GB）和推理侧的切法（让 KV 池最大）；然后由字节数和带宽定同步后端；最后由同步耗时和每个 mini-batch 的时间定 $$k$$，由最长回答跨几个版本定 staleness 上限。32B / 128 卡得到 80 : 48、FSDP2、TP = 2、`nccl`、$$k = 2$$、上限 4（[第四章](#四算例一32b128-张-h100)）。671B / 512 卡按时间是 352 : 160，每张训练卡 79 GB 放不下，退到 256 : 256（[第五章](#五算例二671b-moe512-张-h100)）。
[^q1]: **该跑多快**：两侧各用自己的卡数算时间，取较慢的，再用一步的 FLOP 除以全部卡的峰值乘墙钟。32B 算例一步 1170 秒、全步 MFU 20%；671B 算例 530 秒、12%。**差得远时**给生成、训练、同步三段计时，只改最慢的一段，再重新计时；多数情况下顺序是先长尾、再 decode 的并发、最后训练（[第七章](#七全步-mfu这份配置该跑多快)）。
