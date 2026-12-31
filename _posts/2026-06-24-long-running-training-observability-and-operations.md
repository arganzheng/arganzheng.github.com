---
layout: post
series: large-scale-training
title: "大规模训练工程（14）：长时训练的可观测与运维——从指标到 hang 排查"
subtitle: Observability and Operations for Long-Running Training
tags: [PyTorch, Megatron, torchtitan, Observability, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-06-24
---

> **更新 @2026-12-30**：版本为 PyTorch 2.16.0、Megatron Core 0.21.0、torchtitan v0.5.0、NVRx 0.7.1，DCGM 指标用 dcgm-exporter 4.10.0 的名字和单位。与本篇有关的变化：PyTorch 新的 NCCL 后端超时不再广播，每个 rank 自己发现超时、自己写 dump，约 15 秒后退出，所以可能有 rank 没有 dump；命名管道没有了，手动 dump 用 `_dump_fr_trace(backend="nccl2")` 或调试服务。

凌晨三点，1024 张卡上的训练从 12 秒一步变成 40 秒一步。没有报错，进程都活着，GPU 利用率还是 100%。值班的人被叫醒，有十分钟判断是哪张卡、哪根线、哪份数据出了问题。

这十分钟里能查到什么，开训之前就定下了：没有采的信号，这时候补不上。本篇先讲采什么、什么事值得叫醒人，再分两条路排查：**停住了**，和**变慢了**。

本篇要回答的核心问题是：

> **开训前要采哪些信号，什么情况才叫醒人？[^q0] 训练停住了，怎样找到缺席的那个 rank？它没有留下 dump 怎么办？[^q1] step 时间从 12 秒变成 40 秒，没有报错，十分钟内怎样找到原因？[^q2] 一次事故值多少钱，先修什么？[^q3]**

## 一、总览

### 1. 本篇用的任务

除特别说明，数字都来自同一个构造的任务 run42，为了便于计算取了整：

| 项 | 取值 |
|---|---|
| 模型与规模 | 405B dense，1024 张 H100，128 个节点 |
| 并行布局 | TP 8 × PP 16 × DP 8；一个节点的 8 张卡正好是一个 TP 组 |
| 每步 | 约 210 万 token，12 秒，MFU 42% |
| checkpoint | 每 120 步存一次，约 24 分钟 |
| 故障频率 | 单卡平均 5 万小时坏一次，1024 卡约 48.8 小时一次 |

Table: run42 的基本数字（示意）

### 2. 停住和变慢是两件事

两种事故都不报错，看上去很像，区别在 step 计数还动不动：

| | 停住（hang） | 变慢 |
|---|---|---|
| step 计数 | 不动 | 还在走，只是慢 |
| 发生了什么 | 有 rank 没来参加某次集合通信，其余的一直等 | 每步都等最慢的那一个，或者人人都多花了时间 |
| 要回答 | 谁缺席，缺席了哪一次 | 多出来的 28 秒花在哪，是谁花的 |
| 主要工具 | Flight Recorder、py-spy | 每个 rank 的计算时间、DCGM |

Table: 停住与变慢的区别

GPU 利用率在两种情况下都帮不上忙。NCCL kernel 等对端时在 GPU 上自旋，利用率照样是 100%。

### 3. 本篇的主线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先采集，再告警，按 step 计数分成停住与变慢两条路，最后落到值班流程与成本
flowchart TB
  COL["<b>采集（第二章）</b><br/>• 任务层：一个任务一份<br/>• 进程层：每个 rank 一份<br/>• 硬件层：每张卡一份"]
  AL["<b>告警（第三章）</b><br/>• 什么事叫醒人，什么事只记录<br/>• 一次事故只发一条消息"]
  Q{"step 计数还在走吗？"}
  HANG["<b>停住（第四章）</b><br/>• 对齐各 rank 的通信记录<br/>• 缺一份记录时怎么办<br/>• 演练一次 hang"]
  SLOW["<b>变慢（第五章）</b><br/>• 四个查询排除四种原因<br/>• 从节点指到卡<br/>• 渐渐变慢时两份 trace 做差"]
  OPS["<b>值班与成本（第六章）</b><br/>• 开训清单、值班手册、复盘<br/>• 折成 GPU 小时，决定先修什么"]
  COL -->|"信号写进 Prometheus"| AL
  AL --> Q
  Q -->|"不走了"| HANG
  Q -->|"在走，慢了"| SLOW
  HANG -->|"某个 rank 的某次通信"| OPS
  SLOW -->|"某张卡的某个计数器"| OPS
  OPS -.->|"复盘发现缺的信号，下次开训前补上"| COL
  classDef collect fill:#e3f2fd,stroke:#1e6bb8;
  classDef judge fill:#fff8e1,stroke:#c58a00;
  classDef tool fill:#e8f5e9,stroke:#2e7d32;
  classDef ops fill:#fde9d9,stroke:#c0504d;
  class COL collect;
  class AL,Q judge;
  class HANG,SLOW tool;
  class OPS ops;
```

**说明**：

- **采集**：三层指标各由谁写、写到哪里（[第二章](#二采集开训前就要写下来的信号)）。
- **告警**：只分「叫醒人」和「记下来」两级（[第三章](#三告警什么事值得叫醒人)）。
- **停住**：找第一个对不上的集合通信（[第四章](#四停住找到缺席的那个-rank)）。
- **变慢**：用 12 秒变 40 秒这一次事故走完全程（[第五章](#五变慢step-从-12-秒变成-40-秒)）。
- **值班与成本**：把前面的排查写成手册，用 GPU 小时排优先级（[第六章](#六值班与成本)）。

### 4. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 一 | 总览 | 贯穿的任务 · 停住与变慢的区别 |
| 二 | 采集：开训前就要写下来的信号 | 一个数怎样走到告警 · 任务、进程、硬件三层 · 两个框架各给什么 · 从 rank 找到卡 |
| 三 | 告警：什么事值得叫醒人 | 两级边界 · 四条关键规则 · 一次事故一条消息 · 任务状态 |
| 四 | 停住：找到缺席的那个 rank | 决策树 · 完整走查 · 缺 dump 怎么办 · 赶在退出前取证 · 成因 · 演练 |
| 五 | 变慢：step 从 12 秒变成 40 秒 | 四种原因的样子 · 四个查询 · 从节点到卡 · 渐渐变慢 · 两份 trace 做差 |
| 六 | 值班与成本 | 开训清单 · 值班手册 · 复盘 · 一次事故多少钱 · 先修什么 |
| 七 | 本文小结 | 要点 · 源码位置 · 配套代码 |
| 八 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、采集：开训前就要写下来的信号

### 1. 一个数怎样走到告警

以 rank 517 为例。它每跑完一步，往所在节点的本地文件追加一行 JSON。节点上另有一个 exporter 进程读这个文件，把数字变成带 rank 标签的指标，Prometheus 定时来取：

![一个数从训练进程走到告警。rank 517 写下 step_time_s 39.9、compute_time_s 37.2、data_wait_s 0.1、mfu 12.6；exporter 把它们变成 train_compute_time_s 与 train_mfu 两个指标；人用 topk 查出 8 个 rank 是 37.2、其余 9.3；规则发现平均 MFU 12.6 低于基准 42 的一半，持续 5 分钟就叫人](/img/in-post/long-running-training-observability-signal-path.svg)

训练进程只管写文件，不等任何人，所以采集本身不会拖慢或卡住训练。exporter 是另一个进程，这一点对 hang 很要紧：**训练进程自己卡住时，不会报告自己卡住了**，要由外面的人发现「这个文件很久没有新行」。

放到整个任务上看，每个节点一个 exporter，全任务一个写曲线的 rank：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 245}}}%%
%% 图：三层指标的分工：训练进程写本地 JSONL，sidecar 暴露给 Prometheus，DCGM 不经训练进程；TensorBoard / W&B 看按 step 的曲线
flowchart TB
  subgraph node1["每个节点上（×128）"]
    RK["<b>rank 0..7 训练进程</b><br/>• 训练循环算任务层指标<br/>• memory_stats 等进程层指标"]
    JS["<b>本地 JSONL</b><br/>• signals/、structured_logs/<br/>• 每 rank 一个文件，追加写"]
    EXP["<b>jsonl_exporter.py（sidecar）</b><br/>• 监听 :9400<br/>• tail 本节点 8 个文件<br/>• gauge 带 rank 标签"]
    DCGM["<b>dcgm-exporter</b><br/>• 从驱动读 DCGM_FI_*（硬件层）<br/>• 不经过训练进程"]
    RK -->|"每 step 追加一行"| JS --> EXP
  end
  MR["<b>metrics rank（全任务一个）</b><br/>print_rank_last / _get_metrics_rank"]
  TBW["<b>TensorBoard / W&B</b><br/>• 按 step 的曲线<br/>• loss、grad norm、MFU<br/>• 算法与训练工程师看"]
  PROM["<b>Prometheus</b><br/>• 每 15–60 s 抓取<br/>• 标签 run / rank / host / gpu<br/>• 一个节点一个抓取目标"]
  AM["<b>Alertmanager</b><br/>• group_by run<br/>• inhibit_rules"]
  PAGE["page → 值班的人"]
  GF["Grafana 面板（dash/panels.md）"]
  RK -.->|"loss 跨 DP 归约后<br/>仅一个 rank 写"| MR --> TBW
  EXP -->|"抓取"| PROM
  DCGM -->|"抓取"| PROM
  PROM --> AM --> PAGE
  PROM --> GF
  classDef proc fill:#e3f2fd,stroke:#1e6bb8;
  classDef store fill:#fff8e1,stroke:#c58a00;
  classDef view fill:#e8f5e9,stroke:#2e7d32;
  class RK,MR proc;
  class JS,EXP,DCGM,PROM store;
  class TBW,AM,PAGE,GF view;
```

**说明**：

- **要按 rank 看、要告警的，进 Prometheus**：它按时间抓取，会漏掉一些 step，但能按 rank、节点、GPU 分组查询。
- **要和上次实验比曲线的，进 TensorBoard / W&B**：它们按 step 记，看 loss 的形状合适，但没有告警。
- **为什么不让训练进程自己开端口**：那样是 1024 个抓取目标，重启一次端口全变；一个节点一个 exporter，只有 128 个，重启不影响。

三层指标按「谁能采」来分：

![四件运维基本功和三层指标：任务层由训练循环自己算，进程层每个 rank 一份，硬件层由 DCGM 从驱动读；写入 TensorBoard 与 Prometheus，再到告警、排查、流程](/img/in-post/long-running-training-observability-three-layers.svg)

### 2. 任务层：一个任务一份

| 指标 | 正常 | 异常说明什么 |
|---|---|---|
| **最近一步完成的时刻** | 每 12 秒更新一次 | 不更新 = 停住 |
| step 时间，p50 与 p95 | 抖动 1–2% | p95/p50 > 1.2：有一阵一阵的慢步 |
| MFU、token/s | 平直 | 慢慢下滑 = 性能回归；突然掉 = 有卡变慢 |
| loss 平均与最大、grad norm、跳过的步数 | 见[《训练稳定性》](/training-stability-loss-spikes.html#二看曲线每一步该记哪些信号) | 数值问题 |
| checkpoint 保存时长与成败 | 稳定 | 失败 = 之后跑的都可能白跑 |
| 已用掉的样本数 | 单调增加 | 回退或重复 = 恢复时数据没接上 |

Table: 任务层的指标

「最近一步完成的时刻」是发现 hang 的可靠办法。hang 时其余指标不会变坏，只是停在最后一个值上，看上去一切正常。

### 3. 进程层：每个 rank 一份

| 指标 | 从哪来 | 用来发现 |
|---|---|---|
| 计算时间（尽量不含等通信） | Megatron 的 `forward-compute` + `backward-compute` 计时器，或梯度 hook 计时 | 慢的卡 |
| 等通信的时间 | 集合通信耗时减去理论传输时间 | 慢的卡等得最短；网络慢则人人都长 |
| 等数据的时间 | 取 batch 前后计时 | 数据跟不上 |
| `inactive_split_bytes`、`num_alloc_retries` | `torch.cuda.memory_stats()` | 显存碎片 |
| allocated / reserved 峰值 | 同上 | 显存余量 |
| CPU 利用率、主机内存 | node exporter | 泄漏、抢核 |

Table: 进程层的指标

**为什么每个 rank 都要采计算时间，而不是 step 时间？** 4 个 rank 跑 20 步，让 rank 1 从第 8 步起每步多算 30 ms（实测）：

![rank 与 step 的 compute 时间热力图：rank 1 从第 8 步起明显变深，其余三个 rank 不变](/img/in-post/long-running-training-rank-step-heatmap.svg)

| 第 8 步 | rank 0 | rank 1 | rank 2 | rank 3 |
|---|---:|---:|---:|---:|
| 计算时间（ms） | 16.3 | **56.2** | 16.5 | 16.7 |
| step 时间（ms） | 57.4 | 57.5 | 57.5 | 57.6 |

Table: 同一步里，计算时间认得出慢的 rank，step 时间认不出

快的 rank 都在 all_reduce 里等 rank 1，step 时间被拉齐了。计时的终点该选在哪、为什么会这样，见[《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html#二慢的卡为什么-step-时间看不出来)。

计算时间也有盲区：TP 组内每一层都要互相等，一张卡慢，同组 8 张卡的计算时间会一起变长。它能指到一个 TP 组，再往下要靠硬件层。

### 4. 硬件层：每张卡一份

硬件指标由 NVIDIA 的 DCGM 从驱动读，再由 dcgm-exporter 交给 Prometheus，不经过训练进程；训练崩了也还在。

| 看什么 | 字段（都以 `DCGM_FI_` 开头） | 默认开 | 异常 |
|---|---|---|---|
| SM 时钟 | `DEV_SM_CLOCK_HERTZ` | 是 | H100 SXM 满载约 1.98e9；低于 1.5e9 = 降频 |
| 温度、功耗 | `DEV_GPU_TEMP_CELSIUS`、`DEV_BOARD_POWER_WATTS` | 是 | 某卡功耗明显低 = 没在干活 |
| 降频的原因 | `DEV_GPU_THERMAL_THROTTLE_SECONDS_TOTAL`、`DEV_GPU_POWER_THROTTLE_SECONDS_TOTAL` | **否** | 哪个在涨，就是哪个原因 |
| 在不在算矩阵 | `PROF_TENSOR_UTIL_RATIO` | 是 | 与 MFU 同趋势 |
| XID 错误 | `DEV_XID_ERROR` | 是 | 值是最近一次的编号；79、48、95 等是硬件类 |
| ECC 双比特错误 | `DEV_ECC_DBE_VOL_TOTAL` | **否** | 出现就隔离 |
| HBM 行重映射待生效 | `DEV_ROW_REMAP_PENDING` | **否** | 任务结束后重置 GPU |
| NVLink 错误与重放 | `DEV_NVLINK_CRC_ERROR_TOTAL`、`DEV_NVLINK_REPLAY_TOTAL` | **否** | 增长 = 链路差 |

Table: 排查时用到的 DCGM 字段

**说明**：

- **默认关着的字段要自己开**。在 exporter 配置的 `metrics[].fields` 里列出来，这个列表会整个替换默认表，要给全。漏了不报错，只是对应的告警永远不响。
- **名字和单位随版本变**。`_RATIO` 是 0–1，`_HERTZ` 是赫兹。4.9.0 之前的名字和单位都不同，抄来的告警规则两样都要核对。
- **`PROF_*` 与 Nsight 抢同一组硬件计数器**。给某几张卡做 Nsight 采样时，这几张卡的 `PROF_*` 会缺，属正常。
- **XID 以内核日志为准**（`dmesg` 里的 `NVRM: Xid`），DCGM 只留最近一个编号。
- **InfiniBand 不在 DCGM 里**。`port_rcv_errors`、`symbol_error`、`link_downed` 和重传计数，要用 node exporter 另采。

### 5. Megatron 与 torchtitan 各给了什么

| | Megatron Core 0.21.0 | torchtitan v0.5.0 |
|---|---|---|
| 每步日志 | `training_log()`：step 时间、loss、grad norm、跳过与 NaN 的步数；加 `--log-throughput` 才有每卡 TFLOPS | `MetricsProcessor`：loss、grad norm、显存、token/s、MFU |
| 每个 rank 的计时 | `--timing-log-level 2` 加 `--timing-log-option minmax`（报最快最慢的 rank）或 `all` | 每 rank 一个 JSONL，默认开；`generate_gantt_trace()` 合成一张所有 rank 的甘特图 |
| 找慢卡 | `--log-straggler`；只包住取数据和前向 | 无，靠 JSONL 事后比 |
| 显存 | `--log-memory-to-tensorboard` | 每行日志都有，另有重试与 OOM 次数 |
| 写到哪里 | TensorBoard、W&B、OpenTelemetry（可选） | TensorBoard、W&B、MLflow |

Table: 两个框架自带的观测能力

DeepSpeed 的计时（`wall_clock_breakdown`）与监控后端（`deepspeed/monitor/`）和 Megatron 同类，不再展开。**三家都没有 Prometheus 指标**，图里的 exporter 要自己加。

读这些日志时有几处容易误会：

- **Megatron 的 `forward-backward` 不能用来找慢卡**：它含等 DP 梯度归约的时间，各 rank 被拉齐。要看 `forward-compute` 与 `backward-compute`。
- **Megatron 的 loss 是 NaN 时，那一行没有 loss 字段**，要看末尾的 `number of nan iterations`。
- **torchtitan 的日志晚一步出现**：第 N 步的那一行，要到第 N+1 步的前向反向发出之后才打印。hang 时日志的最后一行可能比真正停住的位置早，要看 JSONL 里的 `step` 记录。
- **torchtitan 的 step 时间不含存 checkpoint**：计时窗口在保存之后重新开始。checkpoint 拖慢了训练，要看 `checkpoint_save` 那一段。
- **torchtitan 的指标不一定在 rank 0 上**：不开 PP 时由 rank 0 写；开了 PP，只有最后一个 stage 算 loss，所以由最后一个 stage 的第一个 rank 写。例外是 `ZBVZeroBubble` 与 `DualPipeV` 两种 V 形调度，loss 回到 rank 0，也由 rank 0 写。
- **千卡下不要开 torchtitan 的 `save_for_all_ranks`**：每个 rank 各写一个 TensorBoard 子目录，会有上千个。要看每个 rank 的数，用上面的 JSONL 或自己加的 Prometheus 指标。
- **两家的 MFU 不能直接比**：torchtitan 按 mask 里真正可见的位置数算 attention 的 FLOP，文档越短算出来越小；开了 FP8 则显示 `N/A`。

> [!NOTE] NaN 可以不靠告警
>
> torchtitan 在更新参数之前检查 loss 与 grad norm 是否有限，不是就直接报错退出，坏掉的更新不会写进参数。它比告警快，代价是重启要由外层负责。

### 6. 从 rank 号找到那张卡

指标说「rank 517 有问题」之后，要在一分钟内走到那台机器上。开训时准备好三样：

- **映射表**：每个 rank 启动时打印主机名、本地 GPU 编号和 GPU 的 UUID，存进任务目录。run42 里 517 = 64 × 8 + 5，是第 65 个节点 node065 的 gpu 5。
- **每个 rank 一份日志**：torchrun 的 `--log-dir` 按 rank 分目录，`--redirects 3` 把标准输出和标准错误都写进去。全部留存，平时只看其中几个。
- **日志行带 rank**：PyTorch 自己的 C++ 日志以全局 rank 开头（`[rank3]:`），其余的用 `--log-line-prefix-template "${hostname}:${rank}: "` 补上。

## 三、告警：什么事值得叫醒人

### 1. 只有两级

告警只分 **page**（马上叫醒人）和 **record**（记下来，白天看）。中间再加一级「警告」没有用，没有人会为它起床。判断只问一句：**如果没人处理，接下来一小时会不会一直损失 GPU 小时？**

| page | record |
|---|---|
| step 停住：超过 3 倍正常 step 时间，且超过 90 秒 | 某个 rank 的计算时间超出中位数 20% |
| MFU 掉到基准的一半以下，持续 5 分钟 | MFU 比基准低不到 5% |
| MFU 比基准低 15% 以上，持续 30 分钟 | 某张卡的 SM 时钟低 |
| loss 是 NaN / Inf | grad norm 单次 spike，自己恢复了 |
| 30 分钟内重启 3 次 | 重启一次就成功 |
| checkpoint 保存失败 | checkpoint 保存慢慢变长 |
| 硬件类 XID、ECC 双比特错误 | ECC 单比特错误增长、行重映射待生效 |
| 24 小时的有效训练时间低于 85% | 等数据的时间超过 step 的 5% |

Table: page 与 record 的边界

其中三条的理由：

- **硬件类 XID 要叫人，即使训练还在跑**。这张卡已经不可信，趁它还没把任务拖停，主动换掉更便宜。13、31、43 多半是程序错误，不隔离节点。
- **MFU 的两条规则管两种事**。掉 15% 要等 30 分钟，免得短波动叫人；掉一半不会是波动，等 5 分钟就够。12 秒变 40 秒属于后一种：MFU 从 42% 变成 42 × 12 ÷ 39.9 = 12.6%。
- **等数据只记录**。它通常慢慢恶化，处理它多半要重启任务，白天做更合适。

### 2. 四条关键规则

{% raw %}
```yaml title="dash/alerts.yml 里最要紧的四条 page 规则（节选）"
- alert: TrainingStepStalled              # 停住
  expr: |
    (time() - max by (run) (train_last_step_completed_timestamp_seconds)) > 3 * max by (run) (train_step_time_seconds_p50)
    and (time() - max by (run) (train_last_step_completed_timestamp_seconds)) > 90
- alert: TrainingMfuCollapsed             # 突然变慢
  expr: avg by (run) (train_mfu) < 0.5 * avg by (run) (train_mfu_baseline)
  for: 5m
- alert: TrainingLossNotFinite
  expr: min by (run) (train_loss_is_finite) == 0
- alert: GpuXidError                      # 值是最近一次的编号，不是次数；去掉不必隔离的几种
  expr: DCGM_FI_DEV_XID_ERROR > 0 != 13 != 31 != 43 != 63 != 94
```
{% endraw %}

把 12 秒变 40 秒代进前两条：

- **`TrainingStepStalled` 不响**。3 × 12 = 36 秒，40 秒的步确实超过了，但没超过 90 秒的下限。它不该响，训练没有停。90 秒的下限是给 step 只有 1 秒的小任务留的，免得一次 GC 就叫人。
- **`TrainingMfuCollapsed` 响**。12.6 < 21，持续 5 分钟后发出。没有这一条，就要等 `TrainingMfuDegraded` 的 30 分钟。

`train_mfu_baseline` 是开训时跑 100 步量到的基准，作为常数写进指标。

### 3. 一次事故只发一条消息

一张卡掉了，会连着触发一串：XID 报错，其余 1023 个 rank 等到超时，全部进程重启。不加处理就是几千条消息。三条做法：

1. **任务级的指标先按任务聚合**再告警，不按 rank。
2. **同一个任务的告警合并**：Alertmanager 里设 `group_by: [run]`。
3. **已知的结果不再报**：正在重启时，抑制同一任务的 `TrainingStepStalled`；某节点已有 XID 时，抑制它的时钟告警。

凌晨三点应该只收到一条：「run42 停在第 51,359 步，node037 的 gpu 5 报 XID 79，第 1 次自动重启进行中」。

下面这个模拟把 `for:` 和抑制放在一条时间轴上（模拟规则的求值，不是真的 Prometheus）。吞吐在 10:00–15:00 掉了 20%，23:30 起不再出新的 step，25:00–28:00 在自动重启：

![告警规则评估的时间轴：5 分钟的吞吐下降只让 MfuDegraded 进入 pending，没有触发；23:30 停住后 StepStalled 触发，但落在重启窗口里被抑制](/img/in-post/long-running-training-alert-timeline.svg)

<details markdown="1"><summary>规则评估输出（for: 语义 + inhibit 的模拟）</summary>

```text
规则：
  TrainingStepStalled  page   for:0m   time-last_step>90
  ThroughputDip        record for:2m   throughput<850 持续 2 分钟
  TrainingMfuDegraded  page   for:30m  throughput<850 持续 30 分钟
  inhibit：TrainingRestarting 活跃时抑制 TrainingStepStalled

  10:00  [record]          ThroughputDip  pending
  10:00  [  page]    TrainingMfuDegraded  pending
  12:00  [record]          ThroughputDip  firing
  15:00  [record]          ThroughputDip  resolved
  15:00  [  page]    TrainingMfuDegraded  pending 消失（expr 不再成立）
  25:15  [  page]    TrainingStepStalled  pending
  25:15  [  page]    TrainingStepStalled  firing（被 TrainingRestarting 抑制）
```

</details>

- 掉 20% 只持续了 5 分钟，`MfuDegraded` 进了等待，没熬到 30 分钟，不叫人。
- `StepStalled` 立刻触发，但这时正在重启，被抑制，也不叫人。

### 4. 告警对应任务的哪个状态

从值班的角度，一个任务只有几个状态。每条告警只在某个状态下有意义，每次状态变化要么是自动的，要么得有人决定：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 225}}}%%
%% 图：任务状态与告警的对应：红色会 page，蓝色是自动迁移，黄色必须有人决定
flowchart TB
    RUN["<b>正常训练</b><br/>step 前进，restarts 计数不变"]
    STALL["<b>停滞</b><br/>• TrainingStepStalled<br/>• page<br/>• 等通信超时<br/>• 写 FR dump 后退出"]
    NAN["<b>数值异常</b><br/>• TrainingLossNotFinite<br/>• page<br/>• 框架内建停止或人工停"]
    XID["<b>单卡硬件异常</b><br/>• GpuXidError（page）<br/>• 任务可能仍在跑"]
    RESTART["<b>自动重启中</b><br/>• TrainingRestarting 活跃<br/>• 抑制同 run 的 StepStalled"]
    RESUME["<b>从 checkpoint 恢复</b><br/>• 加载 + 回退重算<br/>• 数据位置校验"]
    ESC["<b>升级到二线</b><br/>人工介入：排除节点 / 修代码 / 回退数据"]
    STOP["<b>停任务</b><br/>连续 K 次重启失败（page）<br/>或 checkpoint 无法保存"]

    RUN -->|"step N 分钟未前进"| STALL
    RUN -->|"loss NaN / Inf"| NAN
    RUN -->|"XID / DBE"| XID
    STALL -->|"rank 崩溃或超时<br/>launcher 自动拉起"| RESTART
    NAN -->|"人工选 NaN 前 ≥100 步的 checkpoint<br/>跳过数据区间"| RESTART
    XID -->|"任务未受影响：<br/>下一 checkpoint 后主动排除节点"| RESTART
    XID -->|"已拖成 hang"| STALL
    RESTART --> RESUME
    RESUME -->|"loss 衔接、数据顺序一致<br/>restarts +1"| RUN
    RESUME -->|"30 min 内再次停滞"| ESC
    RESUME -->|"连续 K = 2–3 次失败"| STOP
    ESC -->|"处置后重启"| RESTART
    ESC -->|"无法归因"| STOP

    classDef ok fill:#dcfce7,stroke:#15803d;
    classDef page fill:#fee2e2,stroke:#b91c1c;
    classDef auto fill:#dbeafe,stroke:#1d4ed8;
    classDef human fill:#fef3c7,stroke:#b45309;
    class RUN ok;
    class STALL,NAN,XID,STOP page;
    class RESTART,RESUME auto;
    class ESC human;
```

红色会叫人，蓝色自动进行，黄色要人决定。「从 checkpoint 恢复」有三条出边，就是手册里的升级条件：回到正常；30 分钟内又停，说明根因没除，叫二线；连着失败 3 次，停掉任务，再拉起也只是反复重算。

## 四、停住：找到缺席的那个 rank

同步训练里，一个 rank 没有发起某次集合通信，其余的就会在那里一直等，直到 PyTorch 的 watchdog 判定超时（默认 10 分钟，torchtitan 训练期默认 100 秒）。报超时的都是**在等的** rank，不是肇事的那个。

**Flight Recorder**（FR）就是为此准备的：每个 rank 把最近 2000 次集合通信的操作、形状、状态和调用栈记在内存里，超时后写成一个文件，叫 dump。把各 rank 的 dump 按序号对齐，第一个对不上的地方就是答案。记哪些字段、有哪些环境变量、分析器怎样对齐，见[《通信调优与排障（下）》](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html#五flight-recorder按序号对齐各-rank-的记录)；超时到进程退出的过程，见[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html#八错误处理与超时watchdog-与-abort-hook)。本章讲值班时怎样用它。

### 1. 先看有没有超时

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：从 step 停止到归因的决策树：先看有没有通信超时，有就数 dump，齐的跑分析器，缺的先查缺席的 rank；没有超时就 py-spy
flowchart TB
  S["<b>step 计数停止</b><br/>（TrainingStepStalled）"] --> Q1{"stderr 里有<br/>Operation timed out after？"}
  Q1 -->|"否"| Q2{"restarts 面板 +1？"}
  Q2 -->|"是"| R["<b>不是 hang，是重启中</b><br/>恢复链路见《容错与弹性（上）》"]
  Q2 -->|"否（未到超时或<br/>卡在 NCCL 之外）"| PS["py-spy dump 全部 rank<br/>或调试服务 /stacks"]
  PS --> Q3{"停在哪里？"}
  Q3 -->|"全部在 ncclCommInitRank"| C2["<b>通信初始化卡住</b><br/>• TCPStore<br/>• SOCKET_IFNAME<br/>• 网卡"]
  Q3 -->|"少数在 .item / print<br/>/ 锁 / DataLoader"| C1["<b>代码或数据问题</b><br/>• 去掉同步点<br/>• 换日志 handler<br/>• 数据侧见《训练数据管线》"]
  Q1 -->|"是（约 15 s 后<br/>进程退出）"| N{"comm_traces/ 里<br/>每个 rank 都有文件？"}
  N -->|"都有"| Q4{"torchfrtrace 结论"}
  N -->|"缺几个 rank"| ND["<b>先查缺的那几个 rank</b><br/>• 还活着：py-spy、/stacks<br/>• 已退出：存下的 stacks、退出码<br/>• dmesg 有 XID / oom-kill：隔离节点后重启"]
  ND -->|"停在代码里"| C1
  Q4 -->|"missing ranks /<br/>TYPE_MISMATCH"| C3["<b>代码问题</b><br/>• rank 相关分支<br/>• dataloader 耗尽<br/>• micro-batch 数不一致"]
  Q4 -->|"SIZE_OR_SYNTAX"| C4["<b>代码问题</b><br/>• 变长输入未 pad<br/>• PP 收发配对错"]
  Q4 -->|"No errors found"| HW{"dmesg XID / DCGM DBE /<br/>IB 计数器异常？"}
  HW -->|"有"| C5["<b>硬件：隔离节点</b><br/>从 checkpoint 重启"]
  HW -->|"无"| C6["<b>网络或未知：查 IB 连通性</b><br/>无结论则整体重启"]
  classDef q fill:#fff8e1,stroke:#c58a00;
  classDef code fill:#e3f2fd,stroke:#1e6bb8;
  classDef env fill:#fdecea,stroke:#c62828;
  class Q1,Q2,Q3,Q4,HW,N q;
  class C1,C3,C4 code;
  class C2,C5,C6 env;
```

蓝色是代码问题，在 8 卡上复现就能修；红色是环境问题，先隔离节点、重启，白天再找根因。

先看超时、再看重启次数，是因为 hang 超时后进程会自己退出，再被 launcher 拉起。重启次数加一，可能正是这次 hang 的结果，dump 还在目录里。

### 2. 完整走一遍

换一个小任务：8 卡 FSDP，第 41 步开始 step 计数不动。下面的日志和输出按源码里的格式写成，是示意，不是一次真实运行。

100 秒后，每个 rank 的标准错误里出现几行，rank 3 的是：

```text title="rank 3 的超时日志（示意，时间与数字为假设）"
[rank3]:[E1220 03:14:24.118201337 WorkNCCL.cpp:379] [TC][rank=3][name=0] Operation timed out after 100214 ms
[rank3]:[E1220 03:14:24.118460112 FlightRecorderHook.cpp:606] FlightRecorderHook: dumping trace on collective failure
[rank3]:[E1220 03:14:25.902117540 ProcessGroupNCCL.cpp:720] [TC][rank=3][name=0] Aborting process on rank 3 due to timeout - timeout watchdog detected operation timeout
[rank3]:[E1220 03:14:25.902288006 ProcessGroupNCCL.cpp:725] [TC][rank=3][name=0] Waiting 15000ms for health check and flight recorder dump before aborting
```

日志只说超时了，没说是哪一次通信。检索日志用 `Operation timed out after`。

**第一步，数文件。** `comm_traces/` 下有 `rank_0` 到 `rank_7`，八个都在。写成功时默认没有日志，数文件是唯一的确认办法。

**第二步，跑分析器。**

```text title="torchfrtrace 的输出（示意，长行已折）：序号 2891 上 rank 5 的操作类型不同"
$ torchfrtrace /work/drill/comm_traces -p rank_
Collective sequence number: 2891 has errors
internal record id: 2890
group info: 0:default_pg
collective: nccl2:_all_gather_base
input sizes: [[2097152]]
output sizes: [[16777216]]
world size: 8
expected ranks: {0, 1, 2, 3, 4, 5, 6, 7}
collective state: scheduled
error msg: Culprit rank 5; Error type: COLLECTIVE_TYPE_MISMATCH,
  Expected collective type: '_all_gather_base' does not match found collective type: 'all_reduce'
collective stack trace:
  all_gather_into_tensor at .../torch/distributed/distributed_c10d.py
  foreach_all_gather at .../torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py
  unshard at .../torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py
  ...
```

第 2891 次集合通信上，7 个 rank 发的是 all-gather，已发出、没完成；**rank 5 发的是 all_reduce**。

**第三步，看 rank 5 在做什么。**

```text title="只看 rank 5 的记录（示意）"
$ torchfrtrace /work/drill/comm_traces -p rank_ -j --selected-ranks 5 --print_stack_trace | tail -8
Rank 5
--------------------------------------------------------------
_all_gather_base(input_sizes=[[2097152]], state=completed)
_reduce_scatter_base(input_sizes=[[16777216]], state=completed)
all_reduce(input_sizes=[[1]], state=scheduled)
  stack_id  frame_stack
        17  all_reduce at .../torch/distributed/distributed_c10d.py
            _check_batch at .../train.py
```

这个 1 个元素的 `all_reduce` 来自 `train.py` 的 `_check_batch`：只在遇到坏样本时才执行的一段校验代码。rank 5 碰上了，别人没有。rank 5 等别人来做 all_reduce，别人等 rank 5 来做 all-gather。

把 8 个 rank 的记录按序号对齐，就是分析器看到的：

| seq | rank 0,1,2,3,4,6,7 | rank 5 | 匹配结果 |
|---|---|---|---|
| 2889 | `_all_gather_base` completed | `_all_gather_base` completed | FULLY_MATCHED |
| 2890 | `_reduce_scatter_base` completed | `_reduce_scatter_base` completed | FULLY_MATCHED |
| **2891** | **`_all_gather_base` scheduled** | **`all_reduce` [1] scheduled** | **case 4: COLLECTIVE_TYPE_MISMATCH，Culprit rank 5** |
| 2892 | （未发起，阻塞在 2891） | （未发起，等 7 rank） | — |

Table: 8 个 rank 的环形缓冲按 seq 对齐

FR 能给的到此为止：哪一次、什么操作、多大、从哪行代码发起、谁不一样。为什么 rank 5 走进那个分支，回到代码和数据里找。修法是让校验结果先在本地算好，再由**所有** rank 无条件做同一次 all_reduce。

第二步还可能给出另外几种结论：

| 输出 | 意思 | 下一步 |
|---|---|---|
| `SIZE_OR_SYNTAX_MISMATCH` | 操作相同，尺寸不同 | 查变长输入有没有补齐 |
| `missing ranks: {5}` | rank 5 有 dump，但没有这个序号 | 它少发了一次，看它最后一条记录的栈 |
| `we missed FR dumps from ranks ({5})` | rank 5 没有 dump | 见下一节 |
| `No errors found` | 通信层面没有不一致 | 查 dmesg、XID、网卡计数器 |

Table: torchfrtrace 的其他几种输出

> [!NOTE] 第一个 rank 是比较的基准
>
> 分析器拿遍历到的第一个 rank 当标准。如果肇事的正好是它，其余 rank 会全部被报成 culprit。看到「一大片都错了」，先怀疑剩下的那一个。

在 CPU 上可以真跑一次。4 个 gloo rank，rank 3 跳过第 5 次 all_reduce，每个 rank 写出 FR 记录，交给 `torchfrtrace`：

![各 rank 的 FR 环形缓冲按 seq 对齐](/img/in-post/long-running-training-fr-rings.svg)

<details markdown="1"><summary>toy 输出：每 rank 的 FR 记录与 fr_trace 的诊断</summary>

```text
4 个 gloo rank；rank 3 跳过第 5 次 all_reduce；超时 4 s
  rank 0: 6 条，seq [1, 2, 3, 4, 5, 6]
  rank 1: 6 条，seq [1, 2, 3, 4, 5, 6]
  rank 2: 6 条，seq [1, 2, 3, 4, 5, 6]
  rank 3: 5 条，seq [1, 2, 3, 4, 5]

===== torchfrtrace 的分析 =====
Not all ranks joining collective, sequence number: 6
collective: gloo:all_reduce
missing ranks: {3}
world size: 4
collective state: scheduled
collective stack trace:
 all_reduce at .../distributed_c10d.py
 _fr_worker at .../11_obs_toys.py
```

</details>

分析器报的是第 6 次，不是第 5 次。NCCL 和 gloo 都按发起的顺序配对，rank 3 少发一次之后，它的下一次顶了上来，要到别人多出一次时才露馅。**报错的序号可能比出问题的代码晚**，读栈时要往前看。

（图里已完成的 all_reduce 也显示 scheduled，是因为这次运行用的 PyTorch 早于 2.16，当时 gloo 不回填完成时刻。）

### 3. 有 rank 没留下 dump

八个文件只有七个，缺 rank 5 的。先别当成部署问题：**缺席本身就是线索**。

```mermaid
%% 图：同一次 hang 里三个 rank 的经过：rank 0 与 rank 3 各自超时、各写一份 dump，rank 5 停在 Python 里，没有等待中的通信，可能没有 dump
sequenceDiagram
  participant A as rank 0
  participant B as rank 3
  participant C as rank 5
  participant FS as dump 目录
  A->>A: 发出 all_gather，等其余 rank
  B->>B: 发出 all_gather，等其余 rank
  C->>C: 停在 Python 里（如 DataLoader）<br/>没有发出通信
  Note over A,B: 各等满 timeout<br/>（默认 10 min，torchtitan 100 s）
  A->>FS: rank 0 的 watchdog 写 prefix + 0
  B->>FS: rank 3 的 watchdog 写 prefix + 3
  Note over C,FS: rank 5 的 watchdog 也在检查<br/>没有未完成的通信，不会超时
  Note over A,B: 各自再等 15 s
  A->>A: abort()，SIGABRT
  B->>B: abort()，SIGABRT
  Note over C: 可能随后因 NCCL 报错补写一份<br/>也可能先被 torchrun 停掉
```

每个 rank 只在**自己**等超时后写自己的那一份，没有人通知别人。rank 5 停在 DataLoader 里，没有在等任何通信，它的 watchdog 看不到异常，也就不写。（这一条由源码推出，没有在 GPU 上实测。）

缺一份也能分析一半：

```text title="缺 rank 5 的 dump 时 torchfrtrace 的输出（示意，长行已折）"
$ torchfrtrace /work/drill/comm_traces -p rank_ --allow-incomplete-ranks
We cannot decide what's wrong with this collective entry because we missed
  FR dumps from ranks ({5}) so we don't have enough information.
  If you want to debug further use -j to dump all raw trace
```

分析器定不了性，但用 `-j` 能看出其余 rank 停在哪一次通信，也就是缺的那个该来而没来的那一次。再按下表查它自己：

| 为什么没有 dump | 怎么确认 | 下一步 |
|---|---|---|
| 停在 Python 或 CUDA 里，没有未完成的通信 | 还活着：`py-spy dump --native`；已退出：看之前存下的栈 | 按栈处理：DataLoader、锁、`.item()` |
| 进程早就没了：掉卡、内存不足被杀 | 退出码；`dmesg` 里的 XID 与 oom-kill | 硬件类就隔离节点 |
| 同节点别的 rank 先退出，torchrun 把它一起停了 | 它的日志里没有 `Operation timed out after` | 看之前存下的栈 |
| 想写没写成 | 日志里有 `Error opening file for writing` 或 `did not finish within` | 查目录权限和存储 |
| 没开 | `TORCH_FR_BUFFER_SIZE=0`、`TORCH_FR_DUMP_ON_TIMEOUT=0`、`TORCH_NCCL_BLOCKING_WAIT=1`、`TORCH_DISTRIBUTED_DEBUG=DETAIL` | 改启动脚本 |

Table: 没有 dump 的 rank：原因、确认方法与下一步

（最后一行的 `DETAIL` 是按源码推断的：它给进程组套的那层校验没有把「支持超时回调」转达出去，没有实测。）

### 4. 赶在进程退出之前留下栈

上表第一行最常见，也最赶时间：其余 rank 超时后约 15 秒就退出，torchrun 随即停掉 rank 5，它的栈就没了。告警在停住约 100 秒后发出，torchtitan 的超时也是 100 秒，人来不及登上去。三个办法，选一个：

| 办法 | 怎么做 | 代价 |
|---|---|---|
| 每分钟自动存一次所有 rank 的栈 | PyTorch 的调试服务 | 实验功能，没有鉴权，只能放在内网 |
| 杀进程之前先取栈 | NVRx 的 timeout dump | 要用 `ft_launcher` 启动 |
| 把超时放宽到 5–10 分钟 | 改超时参数 | 没人处理时多空转几分钟 |

Table: 留住现场的三种办法

第一种最省事，每个 rank 在训练入口加几行：

```python title="每 60 秒把所有 rank 的 Python 栈存盘"
from torch.distributed.debug import start_debug_server

start_debug_server(
    port=25999,                       # rank 0 上网页前端的端口
    start_method="spawn",             # 用了 CUDA 时官方建议 spawn
    dump_dir="/work/run42/debug",     # 不设就不落盘
    dump_interval=60.0,
    enabled_dumps={"stacks"},         # 周期性落盘的 fr_trace 不含 NCCL 的记录，不开
)
```

人在场时，打开 rank 0 的 `/stacks` 看全部 rank 的栈，或访问 `/fr_dump_file?backend=nccl2` 让每个 rank 立刻写一份 FR 记录，都不打断训练。`backend=nccl2` 要自己写上，不写看到的是 gloo 的。

第二种由 NVRx 的监控进程动手。它按「段」计时，某一段太久没结束，先取栈再终止，不要求有未完成的通信，正好补上卡在 Python 里的情形：

```bash title="NVRx 0.7.1 的 timeout dump（默认关，要显式打开）"
ft_launcher \
  --ft-timeout-dump-tools=pyspy,gdb \
  --ft-timeout-dump-gdb-command-file=/work/config/gdb-timeout.txt \
  --ft-timeout-dump-sections=step \
  --ft-nvrx-logfile=/work/run42/nvrx/logs/launcher.log \
  --ft-per-cycle-applog-prefix=/work/run42/logs/training.log \
  ... train.py
```

- **输出**：每个 rank 每个工具一个文件，在 `<nvrx-root>/diags/`。
- **选中的段要配了超时**，在 `rank_section_timeouts` 里；心跳超时不触发。
- **取证一共 30 秒**，几个工具平分，时间到了照常终止。
- **缺一样就整个节点不取证**：工具没装、命令文件读不到，训练照跑，只有节点 0 记一条错误。上线前要演练。
- **不含 DataLoader worker** 和异步保存进程。

拿到栈之后看分布：多数 rank 停在同一处等通信，少数停在别处，那少数就是嫌疑人。五种分布的画法见[《通信调优与排障（下）》](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html#1-看栈py-spygdbcuda-gdb)。

### 5. 常见原因

| 原因 | FR 或栈的表现 | 修法 |
|---|---|---|
| 只有部分 rank 会进的分支里有集合通信 | `COLLECTIVE_TYPE_MISMATCH` 或 missing ranks | 标志先在本地算，再由所有 rank 无条件归约 |
| 某个 rank 的数据用完或抛了异常 | 它可能没有 dump；别人停在这一步的第一次通信 | 每个 rank 的样本数一致；用完时归约一个结束标志 |
| 变长输入没补齐 | `SIZE_OR_SYNTAX_MISMATCH` | 补齐，或先交换尺寸 |
| PP 收发配错、各 rank 的 micro-batch 数不同 | 序号错位，或收发的对端对不上 | micro-batch 数由全局配置算，不由本地数据量算 |
| 停在 `.item()`、日志锁、GIL | 可能没有 dump；栈停在那里 | 去掉同步点，换异步日志 |
| 通信初始化卡住 | FR 没有记录；栈在 `ncclCommInitRank` | 查 TCPStore、`NCCL_SOCKET_IFNAME`、网卡 |
| 硬件：卡掉了，网卡掉了 | `No errors found`，或缺那个 rank 的 dump；dmesg 有 XID | 隔离节点，重启 |

Table: hang 的常见原因

前四行是代码问题，在 8 卡上开 `TORCH_DISTRIBUTED_DEBUG=DETAIL` 就能抓到：每次通信之前先校验各 rank 的操作与形状，不一致立刻报错。每次多一轮 CPU 通信，只用于复现，不上生产。

### 6. 开训前设好三个变量

FR 默认就开着。要改的是下面三个：

```bash title="启动脚本里与 Flight Recorder 有关的三行"
export TORCH_FR_DUMP_TEMP_FILE=/work/run42/comm_traces/rank_   # 默认在 $HOME/.cache 下，容器一退就没了
export TORCH_FR_BUFFER_SIZE=20000                              # 默认 2000，每步几百次通信时只够几步
export TORCH_NCCL_ASYNC_ERROR_HANDLING=3                       # 不设的话，torchrun 会替你设成 1
```

第三个的 1 和 3 都会终止进程，1 会先清理 communicator，而通信已经卡住时，清理自己也可能卡住。torchtitan 三个都替你设好了（缓冲 20000，路径在 `<dump_folder>/comm_traces/`）。

> [!NOTE] 几个已经没用的变量
>
> `TORCH_NCCL_ENABLE_MONITORING`、`TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC`、`TORCH_NCCL_COORD_CHECK_MILSEC`、`TORCH_NCCL_PROPAGATE_ERROR`、`TORCH_NCCL_DESYNC_DEBUG`、`TORCH_NCCL_DEBUG_INFO_PIPE_FILE` 只属于旧的 NCCL 后端。设了不报错，也没有效果。启动脚本里还留着就删掉，免得以为有保护。

### 7. 对应演练：故意停一次

演练不是测 FR 能不能用，而是测**你的部署能不能拿到 dump、读懂它**。`fr_hang_drill.py` 让 8 卡里的 rank 5 在第 3 步捣乱，超时设 30 秒，三种方式：

| 方式 | rank 5 做什么 | 预期 |
|---|---|---|
| `--mode size` | 同样 all_reduce，尺寸不同 | 八个文件；`Culprit rank 5; SIZE_OR_SYNTAX_MISMATCH` |
| `--mode skip` | 少发一次 all_reduce | 八个文件；`COLLECTIVE_TYPE_MISMATCH`，序号比出问题的代码晚一格 |
| `--mode stall` | 停在 `time.sleep` 里 | 可能只有七个文件，缺 `rank_5`；检验有没有办法拿到它的栈 |

Table: 三种 hang 演练与预期（由源码推出，没有在集群上跑过）

跑通之后做两件事。把 dump 路径换成生产用的那一个再跑一遍，看文件由谁收、1024 个要收多久。再故意不设路径跑一遍，看进程退出后文件还在不在：很多团队的第一次真实 hang 就是这样丢掉了 dump。

## 五、变慢：step 从 12 秒变成 40 秒

### 1. 四种原因，step 时间一模一样

03:02 起 run42 每步 39.9 秒。最先想到的是查哪个 rank 的 step 时间最长，查不出来：1024 个 rank 全是 39.9。要看这 39.9 秒在每个 rank 上花在哪里：

![同样从 12 秒变 40 秒，四种原因的时间去向。平时计算 9.3、等通信 2.4。一张卡降频：rank 512–519 计算 37.2、等通信 2.4，其余 1016 个计算 9.3、等通信 30.3。数据跟不上：全部 rank 等数据 28.0。网络变慢：全部 rank 等通信 30.3。CPU 侧变慢：全部 rank 的 CPU 空隙 28.1](/img/in-post/long-running-training-observability-twelve-to-forty.svg)

最容易弄混的是「一张卡降频」和「网络变慢」：随便挑一个 rank 看，两种情况都是计算 9.3、等通信 30.3。区别在有没有那么几个 rank **算得久、等得短**。所以第一个查询必须把所有 rank 放在一起比。

### 2. 四个查询，按这个顺序

| 时刻 | 查询 | 平时 | 这一次 | 结论 |
|---|---|---|---|---|
| 03:08 | 收到 `TrainingMfuCollapsed` | 42% | 12.6% | step 还在走，是变慢 |
| 03:09 | `topk(8, train_compute_time_s)` | 全部 9.3 | **512–519 是 37.2**，其余 9.3 | 少数 rank 拖住全体，在 node065 |
| 03:10 | node065 的 SM 时钟、温度、NVLink 错误 | 1.98 GHz，约 62 ℃，0 | **gpu 5：0.495 GHz，91 ℃**，0 | 温度降频 |
| 03:10 | `train_data_wait_s / train_step_time_s` | 0.8% | 0.3% | 不是数据 |
| 03:11 | `increase(train_num_alloc_retries[10m])` | 0 | 0 | 不是显存碎片 |

Table: run42 从告警到定位（构造的示例）

从收到告警到定位，三分钟。后两个查询本可以不做，做它们是为了确认没有第二个原因。

如果第一个查询里所有 rank 一样长，就跳过硬件，先看数据，再看 CPU 侧，都正常才怀疑网络：查 InfiniBand 的错误与重传计数，和各 rank 等通信的时间是不是一起涨了。

### 3. 从节点指到卡

第一个查询给出的是 8 个 rank，不是 1 个：

![node065 的 8 张卡：计算时间都是 37.2 秒；SM 时钟只有 gpu 5 是 0.495 GHz，其余 1.98；gpu 5 温度 91 度、每分钟累计 60 秒温度降频；NVLink 错误没有增长](/img/in-post/long-running-training-observability-node065.svg)

时钟降到四分之一，计算时间变成四倍，对得上。（只有时间都花在 SM 上的 kernel 才正好成反比，受显存带宽限制的 kernel 慢得少一些；这里为了好算取整。）

**怎么处理。** 每过一小时，损失约 1024 × (1 − 12 ÷ 39.9) ≈ 716 GPU 小时，所以现在就换：

1. **先存一份 checkpoint 再停。** 每 120 步存一次，现在每步 39.9 秒，等下一次最多要 80 分钟。Megatron 开了 `--exit-signal-handler`，收到 SIGTERM 会先存再退出，不用等。
2. **把 node065 加进排除列表**，用备用节点补上，从刚存的 checkpoint 恢复。
3. **第一个查询再跑一遍**，确认所有 rank 回到 9.3 秒。
4. **白天查机房**：风扇、散热、进风温度。同一机柜的其他节点一起看。

如果时钟正常而 NVLink 错误在涨，是链路问题，同样换节点；如果硬件全部正常，看那几个 rank 的栈，多半是日志、GC 或别的进程抢 CPU。更细的原因和特征见[《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html#2-各种原因长什么样)。

### 4. 决策树

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：step 变慢时的查询顺序：先看计算时间是不是集中在少数 rank，再分硬件、数据、CPU、网络
flowchart TB
  S["<b>step 时间变长</b><br/>step 计数还在走"] --> Q1{"计算时间<br/>集中在少数 rank？"}
  Q1 -->|"是：它们拖住全体"| Q2{"那几张卡的 DCGM"}
  Q2 -->|"时钟低 / 温度高"| A1["<b>降频</b><br/>• 换节点<br/>• 报机房"]
  Q2 -->|"链路错误在涨"| A2["<b>链路</b><br/>换节点，查线缆与端口"]
  Q2 -->|"都正常"| A3["<b>主机侧</b><br/>看这几个 rank 的 py-spy 栈"]
  Q1 -->|"否：人人都慢"| Q3{"等数据的时间涨了？"}
  Q3 -->|"是"| A4["<b>数据源变慢</b><br/>见《训练数据管线》第七章"]
  Q3 -->|"否"| Q4{"分配器重试 /<br/>日志量 /<br/>checkpoint 时长涨了？"}
  Q4 -->|"是"| A5["<b>CPU 侧</b><br/>• 显存碎片<br/>• 日志过多<br/>• 存储变慢"]
  Q4 -->|"否"| Q5{"网卡错误、重传涨了？"}
  Q5 -->|"是"| A6["<b>网络</b><br/>查交换机与链路"]
  Q5 -->|"否"| A7["<b>两份 trace 做差</b><br/>看哪一项变了"]
  classDef q fill:#fff8e1,stroke:#c58a00;
  classDef hw fill:#fdecea,stroke:#c62828;
  classDef sw fill:#e3f2fd,stroke:#1e6bb8;
  class Q1,Q2,Q3,Q4,Q5 q;
  class A1,A2,A6 hw;
  class A3,A4,A5,A7 sw;
```

数据侧的处理见[《训练数据管线》](/training-data-pipeline-sample-to-token.html#七吞吐与读放大)。

### 5. 渐渐变慢：三天里从 12 秒到 13.5 秒

另一种变慢没有突然的那一下，三天里一点点涨上去，MFU 从 42% 滑到 37%。原因也是那几类，多数落在 CPU 侧：

| 原因 | 怎么拖慢的 | 看哪个指标 | 处理 |
|---|---|---|---|
| 显存碎片 | 找不到连续的大块，反复向驱动还了再要，每次都要同步 | `inactive_split_bytes` 一直涨，`num_alloc_retries` > 0 | `PYTORCH_ALLOC_CONF=expandable_segments:True`；固定形状 |
| 日志过多 | 某个 warning 每步触发几千次，主线程忙着写 | 每步的日志字节数 | 限流，只在 rank 0 打 |
| 数据源变慢 | 对象存储限流，队列变空 | 等数据的时间占比 | 加 worker、加预取 |
| 温度慢慢升高 | 时钟一点点降 | SM 时钟、温度降频秒数 | 换节点 |
| checkpoint 变慢 | 存储忙，异步保存拖住 step | 保存时长 | 查存储 |
| 主机内存泄漏 | 涨到开始换页 | 进程的常驻内存 | 找每步增长的对象 |

Table: step 时间渐渐变长的原因

分阶段计时能直接看出是哪一段在变厚。一个计时循环，data 从第 60 步起每步多 2 ms，检测器在最近 20 步的中位数比基准高 10% 时报警（实测）：

![step 时间的分阶段堆叠：data 一层从第 60 步起越来越厚，其余三层不变，检测器在第 76 步报警](/img/in-post/long-running-training-step-time-phases.svg)

| 步 | 总时间（ms） | data | 前向 | 反向 | 优化器 |
|---|---:|---:|---:|---:|---:|
| 30 | 100.2 | 11.8 | 29.8 | 48.5 | 10.2 |
| 76（报警） | 133.5 | **44.5** | 30.6 | 48.5 | 9.9 |
| 120 | 222.5 | **133.5** | 30.6 | 48.5 | 9.9 |

Table: 只有 data 一段在涨

检测器只管报「慢了」，不用知道原因；是哪一段，看堆叠图。

### 6. 两份 trace 做差

指标都看不出来时，拿现在的 profiler trace 和开训时的那一份比。两份各用[《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html#二七项各在时间线上什么样)的办法拆成七项：

| 项（秒） | 开训第 100 步 | 三天后 | 差 |
|---|---:|---:|---:|
| 理想计算 | 5.04 | 5.04 | 0 |
| ① 气泡 | 0.50 | 0.50 | 0 |
| ② 未重叠的通信 | 1.60 | 1.62 | +0.02 |
| ③ 重计算 | 0 | 0 | 0 |
| ④ 数据等待 | 0.10 | 0.10 | 0 |
| ⑤ kernel 效率 | 4.26 | 4.29 | +0.03 |
| **⑥ CPU 发射** | **0.20** | **1.62** | **+1.42** |
| ⑦ straggler | 0.30 | 0.33 | +0.03 |
| 合计 | 12.00 | 13.50 | +1.50 |
| MFU | 42.0% | 37.3% | −4.7 点 |

Table: 两份 trace 的七项之差（示意）

涨的几乎全在 CPU 发射：GPU 空着，CPU 在忙，又不是在等数据。再看 `num_alloc_retries` 也在涨，就是显存碎片。涨在别的项上，各指一个方向：

- **kernel 效率涨，只在少数 rank 上** → 降频或硬件。
- **数据等待涨** → 数据源。
- **未重叠的通信涨** → 网络。

这一步能不能做，取决于开训时有没有存那一份 trace。生产任务上平时怎么采：torchtitan 的 profiler 每隔固定步数采一次；Megatron 的 `--profile-step-start` 与 `--profile-step-end` 只采一段，要换一段得重启。每小时一次、只采 3–4 个 rank，一周几十 GB。

> [!NOTE] 还不够时：在少数 rank 上开 Nsight Systems
>
> torch.profiler 看不到系统调用，也不能把几个进程放在一条时间轴上。Nsight Systems 可以，但更重，只开一个 TP 组加一个跨节点的 rank：
>
> ```bash
> if [[ " 0 1 2 3 4 5 6 7 512 " == *" $RANK "* ]]; then
>   exec nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi --capture-range-end=stop \
>        --cuda-graph-trace=node -o "/work/run42/nsys/rank${RANK}" "$@"
> else
>   exec "$@"
> fi
> ```
>
> `cudaProfilerApi` 让它只在代码里 `torch.cuda.profiler.start()` 与 `stop()` 之间记录，平时几乎没有开销。`osrt` 记下系统调用，写日志、抢锁在这一条泳道上直接可见。

## 六、值班与成本

### 1. 开训前的检查清单

| 项 | 通过标准 | 出处 |
|---|---|---|
| 每张卡自检 | 算力达标、节点内一致，无 XID | [《容错与弹性（下）》](/fault-tolerance-stragglers-and-silent-corruption.html#六换掉这张卡归因隔离开训前体检) |
| 节点间带宽 | 与标称差不到 15%，没有特别慢的节点 | [《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html#二怎样测nccl-tests) |
| 时钟 | 满载 5 分钟，时钟贴近最大值，降频秒数不涨 | 本篇[第二章](#4-硬件层每张卡一份) |
| 显存 | 实测峰值在计算值 ±10% 内，留 10% 余量 | [《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html) |
| MFU 基准 | 跑 100 步，MFU 在预期内，p95/p50 < 1.15；存一份 trace | [《千卡配置与调优（上）》](/thousand-gpu-configuration-deriving-parallelism.html#六预期-mfu七项各留多少) |
| 存 checkpoint、杀掉、恢复 | loss 接得上，样本顺序一致 | [《训练数据管线》](/training-data-pipeline-sample-to-token.html#八对应演练杀掉再恢复样本序列要一样) |
| 换卡数加载 | 能加载，loss 一致 | [《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html#六换了卡数怎样读回) |
| 故障注入 | 杀一个 rank 能自动重启；拖慢一个 rank、改坏一个梯度能被发现 | [《容错与弹性（上）》](/fault-tolerance-fast-recovery.html)、[（下）](/fault-tolerance-stragglers-and-silent-corruption.html) |
| **hang 演练** | 在等的 rank 都写出 dump 且收得到；卡在 Python 里的有栈可查 | 本篇[第四章](#7-对应演练故意停一次) |
| **告警通路** | 人为停住 step，2 分钟内手机响 | 本篇[第三章](#三告警什么事值得叫醒人) |
| 日志与映射表 | 每个 rank 一份日志；从 rank 号查得到物理卡 | 本篇[第二章](#6-从-rank-号找到那张卡) |
| 配置留痕 | 脚本、镜像、commit 进 git | [《千卡配置与调优（下）》](/thousand-gpu-tuning-finding-lost-mfu.html#1-改一个变量前后各跑基准) |
| 值班 | 手册已更新，值班表已排 | 下一节 |

Table: 开训前的检查清单

加粗的两项最常被跳过，也最常在第一次事故里暴露：dump 写进了容器，随进程一起没了；规则写好了，Prometheus 却从来没抓到过那个指标。只有真的停一次才能发现。

### 2. 值班手册

手册按症状写，每个症状四段：**检查、处理、什么时候叫二线、对应的面板**。每一步都是能直接复制执行的命令，凌晨三点没有人能从原则推出命令。

| 症状 | 五分钟内查什么 | 处理 | 升级 |
|---|---|---|---|
| step 停住 | [第四章的决策树](#1-先看有没有超时) | 硬件：排除节点重启；代码：记下序号与栈，重启，白天修 | 重启后 30 分钟内又停 |
| 突然变慢、MFU 下滑 | [第五章的四个查询](#2-四个查询按这个顺序) | 换节点；碎片、数据类留到白天 | 2 小时还没找到原因 |
| loss 是 NaN | NaN 前 100 步的 grad norm 与最大 logit | 按[《训练稳定性》](/training-stability-loss-spikes.html#五处置裁剪跳过回退改配置)回退或跳过 | 同一位置再次 NaN：找数据负责人；换了位置：找算法负责人 |
| checkpoint 存不下 | 存储空间与健康、后台保存进程还在不在 | 修好后手动存一次确认 | 两个间隔内修不好就停任务 |
| XID、ECC 双比特错误 | 编号是哪一类；节点在不在任务里 | 任务还在跑：存一份 checkpoint，主动换节点 | 已经拖停：走第一行 |

Table: 值班手册的五个症状

### 3. 复盘

每次叫醒人的事故都写半页复盘，结构固定。下面是一次 hang 的例子（示意）：

- **标题**：run42 停在第 51,359 步，node037 的 gpu 5 报 XID 79。
- **影响**：停机 02:58–03:26；退回第 51,240 步，重算 119 步，24 分钟。合计 51 分钟 × 1024 卡 ≈ 870 GPU 小时。
- **时间线**（北京时间）：

| 时刻 | 事件 |
|---|---|
| 02:58:12 | node037 的内核日志出现 XID 79（GPU 掉线） |
| 02:58:40 | 最后一步完成 |
| 03:00:20 | 收到 `TrainingStepStalled`，停住后 100 秒 |
| 03:00:22 | 其余 rank 陆续超时、写 dump，约 15 秒后退出 |
| 03:07 | 数出 1023 份 dump，缺 rank 293，正是 node037 的 gpu 5 |
| 03:11 | 排除 node037，换备用节点，重启 |
| 03:19 | 1024 个 rank 重新集合 |
| 03:26 | checkpoint 加载完，从第 51,240 步继续 |
| 03:50 | 回到第 51,359 步 |

Table: 一次 hang 的时间线（示意）

- **做得好的**：缺的那一份 dump 直接指向坏节点。
- **要改的**：XID 比告警早两分钟，若 XID 直接触发换节点，9 分钟的人工判断可以省掉；集合用了 8 分钟，偏长，查镜像拉取。
- **行动项**：每条写上负责人和日期。

最有用的是把停机时间拆开：检测、判断、重启、加载、重算各多少。它们就是[《容错与弹性（上）》](/fault-tolerance-fast-recovery.html#2-有效训练时间的公式)那个公式里的各项，复盘要决定的是下次缩短哪一项。

### 4. 一次事故多少钱

统一折成 GPU 小时。假设每张 H100 每小时 2.5 美元（**为了算例设的，不是报价**），1024 张卡每小时 2,560 美元，30 天约 184 万美元。

**一个 MFU 点。** 基准 42%，一个点是吞吐的 1/42 ≈ 2.4%，30 天的任务合 0.71 天，约 4.4 万美元。

**一次 hang。** 上面那次 51 分钟，约 2,180 美元。没有告警、没有手册会多花多久？检测要等 NCCL 默认的 10 分钟超时，判断要 30 分钟以上：

![有无告警与 runbook 的两条事故时间线：没有时检测 10 分钟、判断 30 分钟以上，共约 81 分钟；有时检测 2 分钟、判断 9 分钟，共约 52 分钟；其余几段相同](/img/in-post/long-running-training-observability-incident-timelines.svg)

每次省约 30 分钟，512 GPU 小时，1,280 美元。30 天约坏 15 次，**一个月约 1.9 万美元**。这是上限，假设每次都是 hang、都要人处理。（图里每段按整分钟取整，合计比 51 分钟略大。）

**checkpoint 间隔。** 按[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html#三多久存一次)的 Young 公式，每次保存拖慢训练 45 秒，48.8 小时坏一次，最佳间隔是 $$\sqrt{2 \times 45 \times 175{,}781} \approx 3{,}977$$ 秒，约 66 分钟，run42 的 24 分钟太密：

| 一个月（30 天，约 15 次故障） | 间隔 24 min | 间隔 66 min | 差 |
|---|---:|---:|---:|
| 保存次数 | 1,800 | 652 | 少 1,148 次 |
| 保存停顿（× 45 s） | 22.5 h | 8.1 h | 省 14.4 h |
| 回退重算（τ/2 × 14.7 次） | 2.9 h | 8.1 h | 多 5.2 h |
| 合计 | 25.4 h | 16.3 h | **净省 9.2 h** |

Table: 1024 卡上把 checkpoint 间隔从 24 分钟拉长到 66 分钟的一个月账

净省 9.2 小时，约 2.3 万美元。代价是遇到 loss spike 要退得更远，见[《训练稳定性》](/training-stability-loss-spikes.html#五处置裁剪跳过回退改配置)，两边要取舍。

### 5. 先修什么

| 做什么 | 投入 | 每月省（1024 卡） |
|---|---|---|
| 修 1 个 MFU 点 | 一天到数周，看原因 | ≈ 4.4 万美元 |
| checkpoint 间隔 24 → 66 分钟 | 1 天 | ≈ 2.3 万美元 |
| 停住告警 + 手册 | 2–3 人日 | ≈ 1.9 万美元（上限） |
| XID 自动换节点、自动重启 | 1–2 周 | ≈ 0.3–0.6 万美元 |
| dump 路径 + hang 演练 | 半天 | 不直接省钱；让找不出原因的 hang 从几小时缩到十分钟 |

Table: 五项改进的投入与收益

换成 16K 卡，同样的告警与手册每月值约 480 万美元：每次停的卡多 16 倍，坏的次数也多 16 倍（约 3 小时一次），排到第一。规模越大，这一项涨得越快。

## 七、本文小结

### 1. 要点回顾

- **采集**：训练进程只往本地文件写，节点上另一个进程交给 Prometheus。任务层看最近一步完成的时刻，进程层看每个 rank 的计算时间，硬件层看时钟、XID 和链路错误。
- **step 时间找不出慢的卡**，各 rank 被集合通信拉齐；要比计算时间。
- **告警只有两级**，标准是没人处理会不会一直亏。突然变慢要有单独一条规则。
- **停住**：先看有没有超时，再数 dump。齐的跑 `torchfrtrace`，找第一个对不上的序号；缺的那个 rank 多半就是嫌疑人。
- **dump 由每个 rank 自己写**，没有跨 rank 通知；没在等通信的 rank 可能没有，要靠平时存下的栈。
- **变慢**：先问是少数 rank 还是全体。少数看硬件，全体依次看数据、CPU 侧、网络。
- **渐渐变慢**：两份 trace 拆成七项做差，前提是开训时存了一份。
- **成本**：1024 卡上一次 hang 约 2,000 美元，一个 MFU 点一个月约 4.4 万美元。

### 2. 本篇涉及的源码位置

| 路径 | 关键符号 |
|---|---|
| **PyTorch v2.16.0** | |
| `torch/csrc/distributed/c10d/hooks/FlightRecorderHook.cpp` | `onPre`、`onResult`、`onAbort` |
| `torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCLUtils.cpp`、`ProcessGroupNCCL.cpp` | `timeoutWatchdog`、`handleWatchdogFailure`、`abortProcess` |
| `torch/distributed/flight_recorder/fr_trace.py`、`components/` | `torchfrtrace` 的入口、对齐与报错 |
| `torch/distributed/debug/` | `start_debug_server` |
| `torch/distributed/run.py`、`torch/distributed/elastic/agent/server/local_elastic_agent.py` | 日志参数；替 worker 设 `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` |
| `torch/cuda/memory.py` | `memory_stats` |
| **Megatron Core 0.21.0** | |
| `megatron/core/timers.py`、`megatron/core/utils.py` | `Timers`、`StragglerDetector` |
| `megatron/training/training.py` | `training_log`；收到信号先存 checkpoint 再退出 |
| **torchtitan v0.5.0** | |
| `torchtitan/observability/metrics.py`、`structured_logger/` | `MetricsProcessor`、每 rank 的 JSONL、`generate_gantt_trace` |
| `torchtitan/components/optim/optim.py` | `Optim._update`：更新前检查是否有限 |
| `torchtitan/distributed/utils.py` | `init_distributed`：三个 FR 变量 |
| **NVRx 0.7.1** | |
| `src/nvidia_resiliency_ext/fault_tolerance/timeout_dump/` | 终止前取栈 |

Table: 本篇涉及的源码位置

### 3. 配套代码

[`ai-learning-labs/large-scale-training/`](https://github.com/arganzheng/ai-learning-labs/tree/main/large-scale-training) 里的 `train-ledger/` 是本篇的完整文件：

- `dash/`：`jsonl_exporter.py`、全部告警规则 `alerts.yml`、面板清单 `panels.md`。
- `chaos/`：8 卡 hang 演练 `fr_hang_drill.py`；不等超时就让每个 rank 写一份 FR 记录的 `fr_watch.py`。
- `runbook.md`：五个症状的值班手册。

同一目录的 `11_obs_toys.py` 是文中四个 CPU 小实验：`ranks`、`alert`、`fr`、`timers`。

到这里，一个训练任务从算显存、选并行、调 MFU，到存 checkpoint、扛故障、稳数值、接数据，再到有人看着它，全部走完了。全系列的回顾见[《大规模训练工程：总结与自测》](/large-scale-training-series-recap-and-self-test.html)。

## 八、自测

1. hang 时 GPU 利用率 100%，loss 曲线也没有异常。靠什么发现它停了？为什么不能由训练进程自己报告？

   <details markdown="1"><summary>答案</summary>

   靠「最近一步完成的时刻」距现在多久。NCCL kernel 等对端时在自旋，利用率照样满；loss 只是停在最后一个值。训练进程的主线程自己卡在等待里，报告不了，要由外面的 exporter 和 Prometheus 判断。

   </details>

2. step 时间从 12 秒变成 40 秒。`topk(8, train_step_time_s)` 为什么没有用？该查什么？

   <details markdown="1"><summary>答案</summary>

   快的 rank 都在集合通信里等慢的，所有 rank 的 step 时间都是 40 秒。该查每个 rank 的计算时间：有少数几个明显长，就是它们拖住全体；人人都一样，再看等数据的时间、CPU 侧和网络。

   </details>

3. 随便挑一个 rank，看到计算 9.3 秒、等通信 30.3 秒。能断定是网络变慢吗？

   <details markdown="1"><summary>答案</summary>

   不能。一张卡降频时，其余的 rank 也是这个样子。要看有没有另外几个 rank 计算特别长、等通信特别短：有，是那几张卡的问题；没有，人人都等 30.3 秒，才怀疑网络。

   </details>

4. 8 卡任务 hang 了，收到 7 份 dump，缺 rank 5 的。下一步做什么？

   <details markdown="1"><summary>答案</summary>

   先查 rank 5。每个 rank 只在自己等通信超时后才写，没写多半是它没在等：停在 Python 里，或者进程已经没了。看平时存下的栈、退出码和 `dmesg`。同时用 `torchfrtrace -j` 看其余 7 个停在哪一次通信，就知道 rank 5 缺席的是哪一次。

   </details>

5. `torchfrtrace` 报第 6 次 all_reduce 缺 rank 3。问题一定出在 rank 3 的第 6 次吗？

   <details markdown="1"><summary>答案</summary>

   不一定。通信按发起顺序配对，rank 3 若少发了第 5 次，它的下一次会顶上来，形状相同就照常完成，直到别人多出一次才对不上。要从报错的序号往前看。

   </details>

6. 1024 卡任务每 24 分钟存一次 checkpoint，每次拖慢 45 秒，约 48.8 小时坏一次。该改密还是改疏？什么情况下不改？

   <details markdown="1"><summary>答案</summary>

   改疏。最佳间隔约 $$\sqrt{2 \times 45 \times 175{,}781} \approx 3{,}977$$ 秒，66 分钟；一个月少停 14.4 小时，多重算 5.2 小时，净省 9.2 小时。如果训练还不稳，经常要退到 spike 之前约 100 步，就留密一些。

   </details>

[^q0]: 三层：任务层看最近一步完成的时刻、MFU、loss；进程层看每个 rank 的计算时间、等通信、等数据、分配器计数；硬件层看时钟、温度、XID、ECC、链路错误，其中降频原因、ECC、NVLink 错误默认没开。没人处理就会一直损失 GPU 小时的才叫醒人：停住、突然变慢、NaN、反复重启、checkpoint 失败、硬件类 XID。详见[第二章](#二采集开训前就要写下来的信号)、[第三章](#三告警什么事值得叫醒人)。
[^q1]: 每个在等的 rank 超时后写一份 Flight Recorder 记录，`torchfrtrace` 按序号对齐，第一个对不上的地方指出谁缺席、谁发错了。没有 dump 的 rank 多半没在等通信，本身就是嫌疑人；靠调试服务每分钟存的栈、NVRx 终止前取的栈、退出码和 `dmesg` 来查。详见[第四章](#四停住找到缺席的那个-rank)。
[^q2]: 先比每个 rank 的计算时间，不比 step 时间。集中在少数 rank，查那几张卡的时钟、温度和链路错误；人人都慢，依次查等数据、分配器重试与日志量、网卡错误。run42 的例子里三分钟定位到 node065 的 gpu 5 温度降频。详见[第五章](#五变慢step-从-12-秒变成-40-秒)。
[^q3]: 按每卡每小时 2.5 美元的假设，1024 卡一次 51 分钟的 hang 约 2,180 美元，一个 MFU 点一个月约 4.4 万美元。这个规模上修 MFU、调 checkpoint 间隔收益更大，告警与手册投入小、也值得先做；到 16K 卡，告警与手册排第一。详见[第六章](#4-一次事故多少钱)。
