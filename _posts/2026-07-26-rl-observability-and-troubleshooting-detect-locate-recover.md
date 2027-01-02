---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（13）：可观测与排障——训练出了问题，怎样发现、定位和恢复"
subtitle: "Observability and Troubleshooting: Detecting, Locating and Recovering from Failures in RL Training"
tags: [RL, verl, vLLM, Observability, Debugging, Distributed Training, AI, AI-Infra]
catalog: true
date: 2026-07-26
updated: 2027-01-02
---

> **更新 @2026-12-30**：本文以 verl v0.10.0、vLLM v0.35.0、PyTorch v2.14.0 为准。verl v0.10.0 里旧 trainer 已删除，两次完整训练的 reward 曲线不能再做到逐位相同，确定性回归要改成「回放同一批轨迹，只比训练侧」。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

<style>
.post-container .table-responsive .async-rl-table th,
.post-container .table-responsive .async-rl-table td { white-space: normal; overflow-wrap: anywhere; }
.post-container #async-rl-diagnostic { min-width: 640px; }
.post-container .table-tools-anchor:has(> .async-rl-table) > .table-tools {
  position: static; width: max-content; margin: 0 0 16px auto; opacity: 1;
}
</style>

凌晨两点，告警：reward 曲线从上升变成平台，步时间没变，日志里没有报错。这是一个 32B 推理模型的 GRPO，128 张卡，`separate_async`，训到了第 400 步。可能的原因至少四个：

1. **样本变旧了**：回答变长、同步没跟上，staleness 涨了；
2. **训推不一致变大了**：某个推理实例扩容后，vLLM 的版本和别的不同；
3. **某个沙箱池挂了**：它上面的任务 reward 全是零；
4. **权重同步漏了**：一个实例的 `update_weights` 超时，还在用旧权重。

它们在 reward 曲线上长得一样，要靠别的信号分开。有些信号当时没记，事后就再也补不上。

本篇的核心问题：

> **凌晨告警：reward 变成平台，步时间没变，没有报错。先看什么，怎样在十分钟内分出是哪一种原因？[^q0] 找到原因之后，从哪里接着跑，怎样让它下次在开训前就暴露？[^q1]**

版本：verl v0.10.0（`docs/advance/determinism.md`、`skip_manager.rst`、`rl_insight.md`、`grafana_prometheus.md`、`checkpoint.rst`；`trainer/ppo/metric_utils.py`）、vLLM v0.35.0、PyTorch v2.14.0、RL-Insight 0.4.0。场景沿用[《配置推导》](/rl-configuration-from-model-and-gpu-count-to-parameters.html)的算例一。

## 一、总览

本篇分两半。前一半是出了问题怎么办：平时采哪些信号，信号对应哪些故障，告警来了按什么顺序看。后一半是怎样接着跑、怎样少出事：从 checkpoint 恢复，复现问题，再把前面这些故障做成开训前的检查。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先用信号发现和定位故障，再恢复、复现，最后做成开训前的检查
flowchart TB
    subgraph G1["出了问题：发现、定位（第二到四章）"]
        direction TB
        C2["<b>必采信号（第二章）</b><br/>• 十五个要告警的数，每个对应哪类故障<br/>• 三样事后补不上，要存进样本<br/>• 面板、日志与 trace"]
        C3["<b>常见故障（第三章）</b><br/>• 十四类，分三组：卡住、OOM、reward 异常<br/>• 用 Flight Recorder 查是哪个 rank 没到<br/>• 同步换成异步后 reward 变缓"]
        C4["<b>十分钟排查（第四章）</b><br/>• 四个信号，最便宜的先看<br/>• 决策树与各分支的动作"]
        C2 -->|"信号对到故障"| C3
        C3 -->|"告警来了先看哪一个"| C4
    end
    subgraph G2["接着跑、下次少出（第五到七章）"]
        direction TB
        C5["<b>checkpoint 与恢复（第五章）</b><br/>• 训练状态之外还要存什么<br/>• 恢复后哪些样本还能用<br/>• 多久存一次"]
        C6["<b>确定性（第六章）</b><br/>• 随机性从哪来<br/>• 回放同一批轨迹，复现问题<br/>• 让训练器与推理引擎算出同一个 logprob"]
        C7["<b>开训前的检查（第七章）</b><br/>• 同步校验、一致性基线、确定性回归<br/>• 恢复演练、告警演练"]
        C5 -->|"接上了，怎样复现那个问题"| C6
        C6 -->|"把这些做成开训前的检查"| C7
    end
    C4 -->|"找到原因，从哪里接着跑"| C5
    classDef a fill:#fff3e0,stroke:#ef6c00;
    classDef b fill:#e3f2fd,stroke:#1565c0;
    class C2,C3,C4 a;
    class C5,C6,C7 b;
```

**说明**：

- **必采信号**：先认识要看的数，以及哪几个必须提前存进样本（[第二章](#二必采信号)）。
- **常见故障**：只讲 RL 系统特有的十四类，给出信号、原因和处理（[第三章](#三常见故障)）。
- **十分钟排查**：开头的四个原因各有一个决定性的信号，按便宜到贵的顺序看（[第四章](#四reward-变平台十分钟排查)）。
- **checkpoint 与恢复**：除了模型和优化器，还有缓冲里的样本和正在写的回答（[第五章](#五checkpoint-与恢复)）。
- **确定性**：样本是模型自己采的，一步的差异会越滚越大，要复现得把样本固定住（[第六章](#六确定性)）。
- **开训前的检查**：五项检查，每一项提前查掉第三章里的一类故障（[第七章](#七开训前的检查)）。

### 1. 本文的章节安排

| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | 必采信号 | 看哪些数，告警线设在哪，哪些数事后补不上 |
| 三 | 常见故障 | 信号对应哪类故障，怎样处理 |
| 四 | 十分钟排查 | reward 变平台时先看什么 |
| 五 | checkpoint 与恢复 | 存什么、多久存一次，恢复后曲线会怎样偏 |
| 六 | 确定性 | 怎样复现一个问题，怎样比较两次改动 |
| 七 | 开训前的检查 | 哪几类故障能提前查掉 |
| 八 | 小结 | 要点、速查表、落地顺序 |
| 九 | 自测 | — |

Table: 本文的章节安排

## 二、必采信号

### 1. 哪些数要告警

下面十五个数接进告警。**告警线都是起始值**，先在自己的任务上跑出基线，再改成相对基线的变化量。最右一列的编号是[第三章](#三常见故障)的故障。

| 信号 | 从哪来 | 起始告警线 | 对应故障 |
|---|---|---|---|
| **按数据源分的 reward** | 自己加，最重要的一个 | 某个源整体掉到 0 | ⑫ |
| **每个推理实例的权重版本** | 推理 server 的 `global_steps` | 落后于应到的版本 ≥ 1 | ⑪ |
| **训推的概率差** | `training/rollout_probs_diff_max` | 相对同步形态的基线突然跳高 | ⑨ ⑩ |
| **样本的 staleness** | `training/off_policy/trajectory_staleness/mean` | 超过版本上限的一半 | 见第三章第 5 节 |
| 逐 token 的 logprob 差 | `training/rollout_logprobs_diff_max` | 出现大于 1 的尖峰（MoE 路由翻转） | ⑩ |
| PPO 的 clip 触发比例 | `actor/pg_clipfrac` | 比基线翻倍 | 见第三章第 5 节 |
| 回答的平均长度 | `response_length/mean` | 单步涨 20% 以上 | ③ ⑦ |
| 写满上限的回答比例 | `response_length/clip_ratio` | 大于 0.2 | ③ |
| 同步耗时 | `timing_s/update_weights` | 超过步时间的 10% | ① ⑪ |
| 两个池的空闲比例 | 训练池：`timing_s/gen` ÷ `perf/time_per_step`<br/>推理池：在飞请求数低于并发上限的时间占比（自己算） | 一侧空闲超过 30%，持续 10 步 | 配比不对 |
| 显存碎片 | `reserved` − `allocated` | 持续增长 | ⑧ |
| KV 池不够 | vLLM 的 `num_preemptions` | 大于 0 | ③ ⑦ |
| 活跃沙箱数 | 沙箱平台 | 接近上限 | ④ |
| 沙箱执行的超时率 | 沙箱平台 | 大于 5% | ④ ⑫ |
| 专家负载不均（MoE） | `rollout/moe/max_vio/max`：最忙专家的负载 ÷ 均值 − 1 | 大于 2，即均值的三倍 | — |

Table: 要告警的十五个数

**说明**：

- **训练池的空闲**：异步模式下，`timing_s/gen` 量的就是训练器等样本的时间。
- **推理引擎的指标默认不输出**，要设 `rollout.disable_log_stats=False`。
- `clip_ratio` 高有两种可能：长度上限设小了，或者模型在刷长度。

告警响了之后要翻的数更多。它们不用设告警线，但要在面板上：

| 组 | 指标 |
|---|---|
| 三段时间与吞吐 | `timing_s/{gen, reward, old_log_prob, ref, adv, update_actor, update_weights, save_checkpoint, testing}`<br/>`perf/total_num_tokens`、`perf/time_per_step`、`perf/throughput`（分母含全部卡）、全步 MFU（自己算）<br/>`response_length/{mean, max, min, clip_ratio}`、`prompt_length/*` |
| 权重同步 | 传输的字节数、`delta_sharded` 的 `changed_ratio` 与校验失败数<br/>每次同步打断的请求数与它们已写的 token 数（自己加） |
| 形态与配比 | 每个推理实例的在飞请求数、每秒 token 数 |
| 显存 | 每张卡的 `memory_allocated` / `reserved`，在 `Before resume weights`、`After update_weights`、`After resume kv_cache` 三处<br/>vLLM 的 `kv_cache_usage_perc` |
| off-policy | `training/off_policy/{evicted_samples, evicted_samples_staleness, trajectory_staleness, trajectory_spans}`；`trajectory_spans` 是一条轨迹跨了几版权重<br/>`training/rollout_probs_diff_{mean, std}`、`rollout_logprobs_diff_mean`、`rollout_logprobs_mismatch_count`<br/>`actor/ppo_kl`、重要性权重的统计与 mask 比例<br/>`training/filter_groups/evicted_samples`（DAPO 过滤）、`training/rollout_failure/evicted_samples`（失败组）<br/>staleness 直方图、被训样本与生成样本的长度、被淘汰组的长度（自己加） |
| 环境 | 每轮耗时的 p50 / p99、轨迹轮数、沙箱队列深度、容器启动时间、失败率<br/>各数据源 reward 为 0 的比例<br/>前缀缓存命中率：`vllm:prefix_cache_hits` ÷ `vllm:prefix_cache_queries` |
| MoE | `rollout/moe/{max_vio, avg_vio}/{max, avg}` 与逐层的值、`routed_expert_assignments` |

Table: 排查时要翻的指标，按组

### 2. 三样事后补不上，要存进样本

计时器、显存、沙箱数，忘了采，补上再看趋势就行。有三样不同：**它们只在产生的那一刻存在，没存就永远没有**。

![一条样本要带的字段：三样只在产生的那一刻存在，各支撑一种诊断](/img/in-post/rl-observability-sample-fields.svg)

**说明**：

- **生成时的权重版本**：推理 server 写这段 token 时用的是第几版权重。没有它，staleness 算不出来。verl 存成 `min_global_steps` 和 `max_global_steps`，因为一条回答可能跨几版。
- **采样时的逐 token logprob**：推理引擎算 logits 时顺手得到。没有它，`rollout_probs_diff` 没法算，训推不一致无从判断。
- **数据源标签**：数据进来时打上，跟着样本走到奖励服务再回来。没有它，某个沙箱池挂了，只能看到总 reward 变低。

所以「开训前要采什么」首先是**样本里要有哪几列**，不是加几个计时器。除了这三样，每条轨迹最好还带上完成时间、进缓冲的时间、被哪一版训练用掉、为什么被淘汰，排查样本缓冲时要用。

每个数由谁产生、能不能事后补，列在一起：

| 要看的数 | 谁产生 | 在哪一侧 | 能不能事后补 | 不采的后果 |
|---|---|---|---|---|
| 三段时间（`timing_s/gen`、`old_log_prob`、`update_actor`） | driver 的计时器 | driver | 能，加上就有 | 全步 MFU 拆不出损失在哪一项 |
| 全步 MFU | driver 按总 FLOP ÷（卡数 × 峰值 × 墙钟）算 | driver | 能 | 只能看绝对值，看不出与预期的差 |
| **每条样本的生成版本号** | 推理 server 的 `global_steps`，随样本走 | 产生在推理 server，必须存进样本 | **不能**——那一刻没记就永远没有 | staleness 算不出来，四个原因的第一个直接变成不可观测 |
| **采样时的逐 token logprob** | 推理引擎算 logits 时顺手得到 | 产生在推理 server，必须存进样本 | **不能** | `rollout_probs_diff` 无从计算，训推不一致无法判断（故障 ⑩） |
| **staleness 分布** | trainer 的 `_compute_metrics`（均值 / 最大 / 最小），要样本的生成版本号在 | driver | 样本带着生成版本号就能算 | 异步的第一类原因看不见 |
| **reward 的数据源标签** | 数据侧打上，奖励服务带回 | 产生在数据侧 | **不能**——标签要在数据进来时就打 | 某个沙箱池挂了看不出，只看到总 reward 变平（故障 ⑫） |
| 每个实例当前的 `global_steps` | 推理 server 自己暴露 | 推理 server | 当前值能，历史趋势不能 | 版本漂移发现得晚（故障 ⑪） |
| 三类淘汰计数 | `ReplayBuffer` 分别累加 | driver | 能 | 分不清有效 batch 变小是谁筛的（故障 ⑭） |
| 活跃沙箱容器数与租约年龄 | 沙箱服务或平台 | CPU 集群 | 能 | 沙箱泄漏要等到集群耗尽才发现（故障 ④） |
| 每实例 token/s 与 `response_length` 的 p50 / p99 | 推理 server | 推理 server | 能 | 长尾突增分不清是模型变了还是某台机器慢（故障 ③） |
| `reserved` 与 `allocated` 显存 | 各 worker | 训练与推理 worker | 能 | 碎片累积型 OOM 事前没有预警（故障 ⑧） |

Table: 要看的十一个数：谁产生、在哪一侧、能不能事后补、不采的后果

第四个原因「同步漏了」看的是每个实例的版本号。当前值随时能查，历史趋势查不到，所以也要按时间记下来。

### 3. 面板

verl 有两条现成的路：

**1、RL-Insight**（0.4.0 起）。它把 Prometheus、Tempo、Grafana 打包在一起，附带现成的面板：

```bash title="起 RL-Insight，再让训练把指标发过去"
pip install "rl-insight>=0.4.0"
rl-insight server install && rl-insight server start     # 在监控机上

export RL_INSIGHT_SERVER_URL="http://<监控机 IP>:18080"   # 在训练机上；多机写进 Ray 的 runtime_env
python3 -m verl.trainer.main_ppo \
    trainer.logger='["console","rl_insight"]' \
    actor_rollout_ref.rollout.disable_log_stats=False \
    transfer_queue.metrics.enabled=True ...
```

- 第一行 `trainer.logger` 送出训练指标和各 worker 的状态时间线；后两行分别打开推理引擎和 TransferQueue 的指标。
- 端口：RL-Insight 18080、Prometheus 9090、Tempo 3200、Grafana 3000。
- 再加 `rollout.trace.enable_otel=True`，每个 vLLM 请求也会成为一条 trace，只有元数据，没有文本。
- CPU、内存、网络这些硬件指标要另装采集器。

**2、自己接 Prometheus**，按 `docs/advance/grafana_prometheus.md`。vLLM 与 SGLang 本来就有 `/metrics`，加上 verl 的训练指标和沙箱平台的指标，三个来源进一个面板。

不管走哪条，**第一屏放那四个信号**：按源的 reward、每实例版本、`rollout_probs_diff`、staleness 加长度加同步耗时。告警来了先看这一屏。按源的 reward 和每实例版本两样现成面板里没有，要自己加。

### 4. 日志与 trace

聚合指标看不到单条轨迹和单个函数，这三样补上：

- **rollout trace**（`docs/advance/rollout_trace.rst`）：每条轨迹的每一轮，请求、响应、工具调用、耗时，都存成可检索的记录。`rollout.trace.backend` 可选 weave、mlflow、trackio。reward 异常时抽几条看原文，常常比看指标快。
- **显存日志**：设 `VERL_LOGGING_LEVEL=DEBUG`，`log_gpu_memory_usage` 会在切换路径的每个点打出显存。
- **时间线**：Ray timeline（`ray_kwargs.timeline_json_file`）和 torch profiler（`global_profiler.steps`），把一步的耗时对到函数。函数在哪见[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html)。

## 三、常见故障

只列 RL 系统特有的十四类，按现象分成三组。预训练和推理服务各自的故障在各自的系列里。

### 1. 卡住或越跑越慢

| 故障 | 信号 | 原因 | 排查 / 处理 |
|---|---|---|---|
| ① 集合通信卡住 | 一步卡在 `update_weights` 或 `update_actor`<br/>GPU 利用率 100% 但没有进展<br/>`nccl_timeout`（默认 600 s）后报错 | 某个 rank 没进入这一次集合通信：异常退出，或 abort 的时机不对<br/>训练器的进程组、推理引擎的 TP 组、同步用的临时组在同一批卡上，次序交错<br/>异步下推理引擎正在 decode 时收到广播 | 用 Flight Recorder 找出是谁没到（见下）<br/>`py-spy dump` 看每个进程停在哪<br/>`NCCL_DEBUG=INFO`<br/>确认 `abort_replicas` 在 `build_process_group` 之前<br/>分离形态可以换 `nixl`，不用建组 |
| ② 缓冲永远填不满 | gen 段一直等<br/>缓冲深度不涨<br/>无报错 | 某些 prompt 卡在 running（一条 session 死在环境里）→ 组不终态<br/>DAPO 过滤淘汰过多、补发跟不上<br/>agent loop worker 协程数不够 | 轨迹级超时<br/>看 TransferQueue 里 running 状态的年龄<br/>filter_groups/evicted_samples<br/>加 agent.num_workers |
| ③ 长尾突增 | timing_s/gen 单步翻倍；response_length/max 打满 | 模型学到"越长越好"<br/>某实例慢（网卡 / 降频）<br/>L_max 太大 | clip_ratio 告警<br/>每实例 token/s<br/>部分 rollout |
| ④ 沙箱泄漏 | 活跃容器数单调上升<br/>CPU 集群逐渐耗尽<br/>新轨迹排队 | abort / 超时 / 异常路径没调 tool.release<br/>容器的子进程未回收<br/>镜像层堆积 | release 放 finally<br/>沙箱服务侧按轨迹 id 做租约（TTL）<br/>定期 GC 孤儿容器 |
| ⑤ Ray 对象存储溢出 / spill | driver 内存涨<br/>日志 "object store is full"<br/>步时间逐渐变长 | 自定义代码把整批 DataProto 拉回 driver<br/>validation 的大 batch<br/>日志里存了整批 generations | 样本留在 TransferQueue，driver 只传 key<br/>rollout_data_dir 分步落盘<br/>val batch 分块 |

Table: 卡住或越跑越慢的五类故障

**故障 ①：找出是谁没到。**集合通信要求组里每个 rank 都到场。有一个没来，其余的就一直等，GPU 利用率还显示 100%。这时最想知道的是**谁没到**。

PyTorch 的 **Flight Recorder** 就是记这个的。每个 rank 在内存里留着最近 2000 次集合通信的记录：是哪个进程组的第几次、什么操作、多大、从哪行代码发起。它默认就开着，集合通信超时的时候把记录写成文件。拿到所有 rank 的文件，逐条对一遍，第一处对不上的地方就是答案：

```bash title="用 Flight Recorder 查是谁没到（PyTorch v2.14.0）"
export TORCH_FR_DUMP_TEMP_FILE=/shared/fr/train_rank_     # 开训前设：文件名会接上 rank 号
# ……超时之后，把各机器的文件收到一个目录
torchfrtrace /shared/fr -p train_rank_
torchfrtrace /shared/fr -p train_rank_ -j --selected-ranks 3 7   # 只打印这两个 rank 的记录
```

用之前要知道三件事：

- **每组进程用自己的文件名前缀。**默认都写到 `~/.cache/torch/comm_lib_trace_rank_<rank>`。同一台机器上训练器的 rank 0 和推理引擎的 rank 0 会互相覆盖。
- **它只记 PyTorch 自己的进程组。**训练侧的 FSDP、Megatron 和 vLLM 的 TP 通信都在内。verl 的 `nccl` 同步后端走的是 Ray 的 collective 加 CuPy，不经过 PyTorch，所以卡在 `update_weights` 的广播上时，它查不到，要靠 `py-spy` 和 `NCCL_DEBUG=INFO`。
- **先有超时，才有文件。**`nccl_timeout` 太长，静默的时间就长。等不及时可以预先设 `TORCH_NCCL_DEBUG_INFO_PIPE_FILE`，往那个管道里写任意内容就会立刻导出。这个变量只对 v2.14.0 的默认 NCCL 后端有效，升到 v2.16.0 以后设了也没有作用，要改用 [PyTorch 的调试服务](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html#4-定期落盘让掉队的-rank-也留下记录)主动取。

> [!NOTE] Java 经验参照：集合通信挂住不是死锁
>
> 故障 ① 的形状很像死锁：两边各等对方，整体静默停住。Java 的死锁有 `jstack` 兜着，锁的持有者和等待者都登记在 JVM 里，一打就能看到谁在等谁。
>
> 集合通信没有这样的中心登记。每个 rank 只知道自己进了第几次，不知道别人到没到。`py-spy` 打出来的也只是各自停在哪一行。所以排查方式是**对账**：把所有 rank 的记录放在一起，找出那个没进来的。Flight Recorder 记的就是这本账，`torchfrtrace` 负责对。

### 2. OOM

| 故障 | 信号 | 原因 | 排查 / 处理 |
|---|---|---|---|
| ⑥ 同步中途 OOM | update_weights 期间 OOM，训练与生成单独都不 OOM | 峰值 = 训练器 fp32 分片 + 推理权重区域 + 2 bucket + 一个完整参数（MoE 专家堆叠几 GB）+ caching allocator 保留段；expandable_segments 没关 | 缩 bucket<br/>确认 empty_cache 与 set_expandable_segments(False) 在 resume 之前<br/>layered_summon=True（逐层 gather）<br/>MoE 大张量走 split_weight_chunks |
| ⑦ 第 N 步才 OOM | 前几十步正常，回答变长后 OOM | dynamic bsz 的 token 上限没随长度调<br/>KV 池碎片<br/>激活峰值随最长序列涨 | ppo_max_token_len_per_gpu 留余量<br/>L_max 设硬上限<br/>response_length/max 告警 |
| ⑧ 显存碎片累积 | reserved 涨、allocated 不涨；几十步后 OOM | 两个 allocator 交替；expandable_segments 开关时机错 | 步末 empty_cache；核对开关顺序（[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)） |

Table: 三类 OOM

三类的区别在**什么时候 OOM**：只在同步那几秒，是两份权重加 bucket 同时在卡上；跑了几十步、回答变长之后，是上限没留余量；回答没变长、`reserved` 却一直涨，是碎片。

### 3. reward 异常

| 故障 | 信号 | 原因 | 排查 / 处理 |
|---|---|---|---|
| ⑨ sleep / wake 后静默错误 | reward 骤降到随机水平但无报错；greedy 输出乱码 | level 2 丢掉了全部模型参数，同步漏写的那几个就是坏的：量化 scale 漏传、MTP 草稿权重没有跟着同步、tied embedding 只更新一处；醒后没重置 prefix cache，命中旧权重算出的 KV | 同步后用固定 prompt greedy 生成与训练器前向 argmax 对比；第 0 步逐参数与快照比（[第七章第 1 节](#1-权重同步校验)） |
| ⑩ 训推差异 → NaN / reward 崩塌 | rollout_probs_diff_max 尖峰 → 几步后 pg_loss NaN 或 reward 掉到 0 | FP8 推理 + bf16 训练<br/>MoE 路由翻转<br/>采样 logprob 取错（温度前 / 后）<br/>chat template 不一致（Agent） | 开 TIS / MIS<br/>MoE 开 router replay<br/>核对 logprob 定义<br/>token 连续性检查（[《Agentic rollout》](/agentic-rollout-what-changes-on-the-gpu-side.html)） |
| ⑪ 实例版本漂移 | 某实例 global_steps 落后；该实例的样本 probs_diff 偏大 | 同步对该实例超时 / 失败但版本号推进了；弹性扩容的新实例没走首次全量同步 | 每实例版本告警；同步失败必须回滚版本号或强制重同步 |
| ⑫ reward 全零（某源） | 按源分组的 reward 某一源掉到 0，其他正常 | 该源的沙箱池 / 验证服务挂了<br/>镜像拉取失败<br/>某工具的 API 配额用尽 | 源级告警；reward 服务返回错误码而不是 0（0 是合法 reward，不能当错误用） |
| ⑬ 重启后 reward 断点 | 恢复后几步 reward 跳变、staleness 下降 | _reissue_inflight_prompts 重发在飞的 prompt → 这部分样本从头用恢复后的权重生成；checkpoint 里没有 transfer_queue 目录时缓冲也是空的，全是 fresh 样本 | 前者是预期行为，标注即可；缓冲为空就查 checkpoint 是不是 sync 模式或旧版本存的 |
| ⑭ DAPO 过滤饥饿 | filter_groups/evicted_samples 每步单调上升<br/>有效 batch 变小<br/>生成负担涨 | 模型变强、全对率升 | 调过滤阈值<br/>课程（换更难的数据）<br/>把过滤比例做成指标 |

Table: reward 异常的六类故障

⑨ 和 ⑪ 都是「同步出了问题」，但信号不同：⑪ 的版本号落后，一眼能看到；⑨ 的版本号正常，参数却不全，只能靠[第七章第 1 节](#1-权重同步校验)的校验查出来。

### 4. 排查的一般顺序

1. **先看数据**：按源的 reward、长度分布、DAPO 过滤与失败组的计数。
2. **再看版本**：每实例的 `global_steps`、同步耗时与失败、`rollout_probs_diff` 有没有突然跳高。
3. **再看异步**：staleness 的分布、clip 比例、被丢掉的样本有多长。
4. **最后看实现**：Flight Recorder、`py-spy`、NCCL 日志、显存日志、抽几条轨迹。

前三步都是看面板，各两分钟；第四步才要登机器。反过来先登机器，最容易浪费时间。

### 5. 同步换成异步后 reward 变缓

这是换形态时最常见的情况：每步快了，reward 却涨得慢了。样本过期、训推不一致、样本被筛掉，三者的机制在[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)里。$$k \le 2$$ 时，按下面的顺序看：

{: .async-rl-table #async-rl-diagnostic}
| 顺序 | 信号 | 判读与处理 |
|---|---|---|
| **先看不一致**<br/>与异步无关的基线 | `training/rollout_probs_diff_{mean,max}`<br/>同时检查 `rollout_probs_diff_valid = 1` | 这是概率差，不是 logprob 差。先做同权重对照；若比同步基线高，检查是否同时换了 FP8 / 引擎版本 / MoE 路由。 |
| ^^ | `training/rollout_logprobs_diff_{mean,max}`<br/>序列级 $$\sum\lvert\Delta\log\pi\rvert$$ 的分布（另记） | 看长回答的累计差；MoE 看专家命中一致率。确认同权重下不一致涨了，先统一精度、确定性或开 TIS / MIS，再看异步。 |
| **再看 staleness**<br/>分布与偏置 | `trajectory_staleness/{mean,max}`（训练样本）<br/>训练样本的 staleness 直方图（另记）<br/>`evicted_samples_staleness/{mean,max}`（仅过期淘汰组，按[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的换算口径） | 训练样本均值 > 2 或最大 > 阈值一半，可先作告警线，具体阈值要用本任务验证。查生成用时、缓冲等待和参数漂移；不要把淘汰组的统计当成训练样本的分布，也不能据此断定同步频率 k 太大。 |
| ^^ | 被 drop 的组数<br/>被 drop 组的平均长度 vs 全体 | 前者高且后者长：drop 在筛长回答，换 `wait` 或放宽阈值。 |
| ^^ | 被训练样本的长度分布 vs 生成侧的长度分布 | 两者分离：缓冲在偏置数据，查 drop 或超时。 |
| ^^ | PPO clip 触发比例<br/>ρ 的分布 | 比同步基线高一倍以上：有效梯度可能在减少；先排除不一致，再结合版本差确认是不是 staleness。 |
| **再看淘汰规则** | `filter_groups/evicted_samples`<br/>`rollout_failure/evicted_samples` | 随训练上升：过滤损耗、生成负担在涨。补发跟得上时训练 batch 不一定缩小。 |
| ^^ | 缓冲深度（终态组数）<br/>`timing_s/gen` 占步时间的比例 | 深度接近 0 且 `timing_s/gen` 占比高：生成跟不上，训练器在等；深度过大：检查等待时间与 staleness 是否同涨。 |
| ^^ | `require_batches` / 取样顺序 | 看流式下先短后长的周期性。 |
| **最后看同步本身** | `update_weights` 耗时<br/>每实例的 `global_steps` | 某实例版本落后：同步漏了；耗时占比 > 10%：考虑增量 / 多源。 |
| ^^ | 续接的重 prefill token 数 | 同步过频时重 prefill 开销会上升。 |

Table: 诊断表：同步 → 异步后 reward 变缓

`rollout_probs_diff` 在同步形态下就要开着。没有那条基线，后面几行都没法比。

三种典型的样子：

{: .async-rl-table}
| 模式 | 最像的原因 | 确认方式 |
|---|---|---|
| reward 斜率缓、clip 比例翻倍、staleness 均值 3+ | staleness | 缩短生成 / 缓冲等待，或用 `wait` 控制过期；固定其它条件对照 reward 斜率，不要把 k 减半：版本号每 k 个 mini-batch 才加一，k 减半，同样的生成用时会跨更多版本 |
| reward 斜率缓、`rollout_logprobs_diff_max` 出现 > 1 的尖峰、MoE | 不一致（路由翻转） | 同权重的同步形态下复现同样的尖峰，结合专家命中一致率确认；再对照 MIS 屏蔽前后效果。`probs_diff_max` 是概率差，不会 > 1 |
| reward 斜率缓、训练样本平均长度比生成短 30% | drop 偏置 | 换 wait，长度分布应对齐（训练器会变慢——那是收益的一部分还回去） |

Table: 三个典型模式

## 四、reward 变平台：十分钟排查

### 1. 四个信号，最便宜的先看

回到开头的告警。四个原因在 reward 曲线上分不开，在四个信号上可以：

![四个信号在正常时与出事时的曲线](/img/in-post/rl-observability-four-signals.svg)

**说明**：

- **① 按源的 reward**：某一条掉到 0，其余照常，是那个源的沙箱池或验证服务挂了。
- **② 每实例的版本**：正常时所有实例一起上台阶；有一条平着走，是同步漏了它。要和**它应该到的版本**比，不是和正在更新的训练器比。
- **③ 训推的概率差**：正常时围着基线抖；突然跳高并停在高处，是训推不一致。和 ② 同时出现，先查版本；单独出现，查引擎或精度有没有变过，也查参数是不是漏传了。
- **④ staleness**：和回答长度、同步耗时一起涨，超过版本上限的一半，是样本变旧了。

看这四个信号各需要什么，都要在开训前备好：

| 信号 | 完整的指标 | 需要什么 |
|---|---|---|
| ① 按源的 reward | 自己加 | 样本带数据源标签，按源聚合 |
| ② 每实例的版本 | 推理 server 的 `global_steps` | 每个实例都暴露，按时间记下来 |
| ③ 概率差 | `training/rollout_probs_diff_{mean, max}` | 同步形态下的基线（[第七章第 2 节](#2-训推一致性基线)） |
| ④ staleness | `training/off_policy/trajectory_staleness/{mean, max}`<br/>`response_length` 的 p50 / p99<br/>`timing_s/update_weights` | 样本带生成时的权重版本 |

Table: 四个信号各需要什么

④ 有两处容易看错。`trajectory_staleness` 按一条轨迹**最后**用到的版本算，跨了几版的轨迹，最早那段落后多少要看 `trajectory_staleness_worst`。另外，`training/off_policy/evicted_samples_staleness/mean` 只统计 `drop` 策略下因过期被丢掉的样本，不是整体的均值；用 `wait` 时它没有值。口径见 [`ReplayBuffer._evict_terminal_groups` 与 `ReplayBufferAsync._stale_terminal_keys`](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/replay_buffer.py)。

### 2. 决策树与各分支的动作

```mermaid
%%{init: {"flowchart": {"curve": "linear", "rankSpacing": 24, "nodeSpacing": 24, "wrappingWidth": 380}}}%%
%% 图：reward 变平台的十分钟诊断流程
flowchart TB
    A["<b>告警：reward 平台</b><br/>步时间不变，无报错"] --> R{"看按源的 reward<br/>某源 → 0，其余正常？"}
    R -->|是| RF["<b>沙箱池 / 验证服务（故障 ⑫）</b><br/>隔离该源、补池，必要时回滚 checkpoint"]
    R -->|否| V{"看每实例版本<br/>有实例落后于同步目标？"}
    V -->|是| VF["<b>同步漏了（故障 ⑪）</b><br/>查 update_weights 日志，强制全量重同步"]
    V -->|否| P{"看 probs_diff<br/>突然跳高？"}
    P -->|是| PF["<b>训推不一致（故障 ⑩，或 ⑨ 漏参）</b><br/>查引擎 / 精度变更与同步漏参，开 TIS / MIS"]
    P -->|否| S{"看 staleness、长度、同步耗时<br/>三者都涨？"}
    S -->|是| SF["<b>样本变旧</b><br/>缩短生成和缓冲等待，换 wait，配比往 rollout 侧挪"]
    S -->|否| N["<b>不在这四类里</b><br/>转查算法 / 数据 / 学习率 / 课程"]
    RF ~~~ VF ~~~ PF ~~~ SF
```

1. **沙箱池 / 验证服务**：查该源的环境错误率与容器数。先隔离该源（数据过滤）、补池；如果已经用全零的 reward 训了几步，回滚到平台之前的 checkpoint。
2. **同步漏了**：查该实例的 `update_weights` 日志，是超时还是校验失败。强制全量重同步，该实例写的样本按过期样本处理。
3. **训推不一致**：最近改过引擎版本、精度、镜像或模型吗？MoE 尤其要查。也查同步有没有漏参数，不只看版本号。先开 TIS / MIS 止损。Agent 任务还要检查 chat template 与 token 的连续性。
4. **样本变旧**：先缩短生成和缓冲等待，或换 `wait`、给推理池加卡。`parameter_sync_step` **不要减半**：版本号推进得更快，同样的生成用时会跨更多版本。看被 `drop` 的样本有多长，确认有没有偏置。
5. **都不是**：转给算法同事查数据、学习率、课程，附上这四项都正常的截图。

最后一枝也有价值：十分钟里把范围缩小了。但四项正常**不等于系统没有问题**：故障 ⑨ 那种版本号正常、参数却不全的，这四个信号可能看不出来，怀疑同步时要补做参数校验或固定 prompt 对比。

## 五、checkpoint 与恢复

### 1. 训练状态之外还要存什么

预训练的 checkpoint 是模型、优化器、dataloader 的位置和随机数状态。RL 多出来的是**还没训练的样本**：写完了在缓冲里等着的，和写了一半的。

| 状态 | 在哪 | 存不存 | 不存的后果 |
|---|---|---|---|
| 训练状态（16N） | 训练器 | 存（引擎的 save_checkpoint） | — |
| dataloader 位置 | driver | 存 | 重复 / 跳过 prompt |
| RNG（采样种子、DP 的 shuffle） | driver / worker | 存 | 不可复现（[第六章](#六确定性)） |
| 样本缓冲里已完成未训练的样本 | TransferQueue | verl 的异步模式存（`global_step_<N>/transfer_queue`）；sync 模式没有遗留 | 丢弃：那些 rollout 白算（异步下可能是几千条） |
| 在飞的 prompt（pending / running） | TransferQueue 标签 + 推理引擎 | verl 的异步模式存 prompt 与标签、恢复时重发 | 这些 prompt 已从 dataloader 取出，不存就永远跳过；重发 = 用恢复后的权重从头生成，这些样本 staleness 归零 |
| 推理引擎里正在生成的请求 | vLLM 调度器 | 不存 | 同上 |
| 各实例的权重版本 | server | 随重启重同步 | — |
| 策略版本（每条样本的 `min_global_steps` / `max_global_steps`） | 样本元数据 | 随样本 | — |
| 沙箱状态（容器里的文件系统） | 沙箱集群 | 不存 | 在飞轨迹全部作废，重发从第一轮开始 |

Table: RL 系统的状态：存不存，不存会怎样

verl 的 `_save_checkpoint` 写出这样一个目录，`_load_checkpoint` 再读回来：

![从第 400 步的 checkpoint 恢复：目录里存了什么，恢复之后各自变成什么](/img/in-post/rl-observability-checkpoint-restore.svg)

**说明**：

- 前三样三种 trainer 模式都存。`transfer_queue` 只有两种异步模式存，由 `tq.save_checkpoint` 写出、`tq.load_checkpoint` 读回；`sync` 每步的样本当步用完，没有遗留。
- `latest_checkpointed_iteration.txt` 最后才写。写到一半崩溃，它还指着上一个完整的 checkpoint，`resume_mode: auto` 就从那里接。Megatron 开了 `async_save` 时，写盘在后台，verl 在这里跳过这个文件。
- 正在写的回答不存。它们的 prompt 存在 TransferQueue 里，标签是 `pending` 或 `running`；恢复后 `fit()` 开头调 `_reissue_inflight_prompts()`，清掉已有的部分轨迹，从头再写。

### 2. 恢复之后，样本还能用吗，曲线会怎样偏

**写完的样本照常能用。**它们连同版本标签一起回来，恢复后的 `global_steps` 就是存盘时那个值，staleness 不变，不会因为重启多丢样本。

**重写的样本变新了。**写到一半的作废，用恢复后的权重从头写，staleness 归零。

**所以曲线会偏几步。**正在写的里面长回答居多，它们全都重来，恢复后几步的样本长度、staleness 和 reward 都会偏一下（故障 ⑬）。这是预期的，在面板上标出断点就行。如果偏得很久，去查 checkpoint 里有没有 `transfer_queue` 目录：没有的话缓冲是空的，样本要从头攒。

各种情形合起来：

| 模式 | 恢复语义 |
|---|---|
| sync 模式 | 恢复 = 训练状态 + dataloader 位置 → 下一步重新 rollout 整批；无遗留 |
| colocate_async | 恢复 → 从 checkpoint 载入 TransferQueue，finished 的原样保留；`_reissue_inflight_prompts` 重发 pending / running，它们已有的部分轨迹清掉 |
| separate_async | 同上 + standalone 实例重新拉起、首次全量同步（`on_init_end` 的两次 `update_weights`） |
| Agent | 同上 + 沙箱：在飞轨迹的容器已回收，重发从头开始；`tool.release` 要在 abort 路径上也被调（否则泄漏，故障 ④） |

Table: 四种模式的恢复语义

### 3. 多久存一次

| 模型 | 训练状态 | 写入（并行文件系统 10 GB/s） | 每 20 步一次的占比（步 900 s） |
|---|---|---|---|
| 8B | 128 GB | 13 s | 0.07% |
| 32B | 525 GB | 53 s | 0.3% |
| 671B | 10.7 TB | 18 min | 6% —— 必须异步保存或降频 |

Table: 三种规模写一次 checkpoint 的代价

32B 以下几乎不用考虑代价。大模型要**异步保存**：先拷到主机的锁页内存，后台写盘，训练继续。verl 的开关是 `actor.checkpoint.async_save`，默认关，目前只对 Megatron 有效；LoRA 训练可以用 `save_lora_only` 只存 adapter。

异步保存、[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)的 offload、[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)里 decoupled 修正的权重快照，三者都要锁页内存，要一起算。

## 六、确定性

### 1. 为什么 RL 要专门讲复现

改了一个配置，reward 变了，是配置的作用还是运气？预训练两次运行的 loss 只差一点噪声；RL 的样本是模型自己采的，一步的差异会被下一步放大：采到不同的回答 → 不同的梯度 → 不同的下一批回答。两次运行的 reward 曲线可以差出一个「结论」。

没有确定性，这个问题要靠跑三五次取平均来回答，每次几天。

### 2. 随机性从哪来

| 来源 | 在哪 | 消除办法 | 代价 |
|---|---|---|---|
| 采样 | 推理引擎 | 固定 seed（每实例 replica_rank + seed） | 无 |
| batch 组成 / 完成顺序 | TransferQueue 按完成顺序收 | verl 的 trainer 只按完成顺序收，消不掉；回放存下来的轨迹可以绕开 | 回放时不再生成，只能查训练侧 |
| kernel 非确定性（atomics、split-K、reduce 顺序） | 训练器 + 推理引擎 | torch.use_deterministic_algorithms；确定性的 attention / GEMM 选择 | 训练变慢，幅度看模型和算子 |
| batch 不变性（同一序列在不同 batch 里算出不同 logits） | 推理引擎 | vLLM 的 batch-invariant kernel（官方文档列了验证过的模型，仍标 beta）；不覆盖的模型 max_num_seqs=1 | 后者吞吐掉一个量级 |
| MoE 路由的并列翻转 | 两侧 | 确定性 top-k + 上面两项 | — |
| 沙箱 / 环境 | 环境 | 固定测试顺序、禁网络、固定时钟 | 取决于环境 |
| Python 的 dict / set 顺序、多协程调度 | agent loop | 固定种子、有序数据结构 | — |

Table: 随机性的七个来源

> [!NOTE] Java 经验参照：固定种子不够
>
> 「想复现就把随机种子固定住」——这条经验在 Java 里基本够用：种子定了、并发关了，两次运行给出同一个结果。这里不够，上面那张表里固定种子只消掉了第一行。剩下的随机性来自两处 Java 没有的地方：一是 GPU kernel 的浮点归约顺序（atomics、split-K）本身不保证可重复，二是**同一条序列在不同 batch 里会算出不同的 logits**——于是「两次运行一致」要连 batch 的组成都固定下来，而 RL 的 batch 组成取决于哪些轨迹先写完。所以确定性在这里不是一个开关，而是一笔要付吞吐的交易（训练会变慢），而且「哪些轨迹先写完」这一项付了吞吐也固定不住，只能把轨迹存下来回放。

### 3. verl 的确定性开关

verl 把它拆成几个引擎级的开关，每个只管自己那一段：

```yaml title="verl 的确定性配置"
actor_rollout_ref.rollout.full_determinism: true    # 推理侧：每个请求固定 seed（replica_rank + seed）+ batch-invariant kernel
actor_rollout_ref.rollout.seed: 42
actor_rollout_ref.actor.fsdp_config.full_determinism: true    # 训练侧：确定性算法；FSDP / VeOmni / TorchTitan / AutoModel 引擎有，Megatron 引擎没接
actor_rollout_ref.ref.fsdp_config.full_determinism: true
reward.reward_model.rollout.full_determinism: true   # 生成式 RM 同理
# 模型不在 vLLM batch-invariance 覆盖内时：actor_rollout_ref.rollout.max_num_seqs: 1
```

**全开也不等于两次训练的 reward 曲线逐位相同。**这些开关保证的是同一个请求采出同样的 token、同一个 batch 算出同样的梯度。但 trainer 按完成顺序取样本，哪几条先写完取决于延迟，两次运行不一样，batch 的组成就不一样。`docs/advance/determinism.md` 写明现在的 trainer 不保证端到端可复现；一定要整条曲线对齐，只能退回 verl v0.9.1 和它的旧 trainer。

### 4. 回放同一批轨迹

绕开的办法是把样本固定住。`skip.rollout_tq` 把某几步的轨迹存盘，再跑时直接注入 TransferQueue，不再生成。三种 trainer 模式都能用：

```yaml title="缓存并回放前 3 步的轨迹"
skip.rollout_tq.enable: true
skip.rollout_tq.dump_dir: /shared/rollout_cache
skip.rollout_tq.steps: [1, 2, 3]
skip.rollout_tq.action: cache     # 有这一步的缓存就回放，没有就正常生成并存下来
```

`action` 有两种：

- `cache`：这一步有完整的缓存就回放，没有就正常生成并存下来。
- `repeat`：这一步没有时，借用之前最近的一步；之前也没有，借用之后最早的一步。适合只想要「有样本可训」、不在意是哪一步的场合，比如单测训练侧的性能。

于是整条链拆成两半各自验证：

- **生成**：固定一组 prompt，单独比 token；
- **训练**：回放同一批轨迹，比 `pg_loss`、`grad_norm`。

代价是确定性 kernel 的吞吐损失，不被 batch-invariant kernel 覆盖的模型还要逐条推理。它是**调试与回归测试的模式**，不是生产模式。具体步骤见[第七章第 3 节](#3-小配置确定性回归)。

### 5. 让训练器和推理引擎算出同一个 logprob

前面说的是「两次运行一致」。这里是另一件事：**同一次运行里，训练器和推理引擎对同一个 token 给出同一个 logprob**，也就是消掉训推不一致。

开关是 `actor.fsdp_config.batch_invariant: true`。它让 actor 的前向用上 vLLM 那套 batch-invariant kernel，logprob 也按 vLLM 采样器的公式算（fp32 的 logits 除以温度，再做 fp32 的 `log_softmax`）。对没对齐，看 `training/rollout_logprobs_mismatch_count`，它数的是不相等的 token。限制有三条：

- 只支持 FSDP；
- 要关掉 `use_fused_kernels`，它默认是开的，不关会直接报错；
- attention、归一化、MoE 这些算子还要按模型另外对齐，开了这个开关不等于计数归零。

### 6. 生产上能开哪些

不回放轨迹，只固定采样种子、用确定性的训练算法，也有价值：两次运行的差异缩小到「只来自 batch 的组成」，大多数时候足以分清是配置的作用还是运气。

这时 `rollout_probs_diff` 应当只剩精度差：逐 token 的 logprob 差在 $$10^{-3}$$ 量级，概率差不超过这个数。它同时就是训推不一致的基线，怎么测、怎么存见[第七章第 2 节](#2-训推一致性基线)。

## 七、开训前的检查

第三章的故障，有几类不用等它发生：同步漏参数、训推不一致、恢复接不上、告警不响，都能在开训前查出来。五项检查按依赖顺序做，每一项都在真实的这套部署上跑：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：开训前的五项冒烟检查：前一项通过，后一项的结论才可信
flowchart TB
    W["<b>① 权重同步校验（第 1 节）</b><br/>• 参数名全覆盖、字节数对账<br/>• 第 0 步逐参数与快照比、固定 prompt greedy 对比"]
    B["<b>② 训推一致性基线（第 2 节）</b><br/>• 同步形态跑几步，记下 rollout_probs_diff"]
    D["<b>③ 小配置确定性回归（第 3 节）</b><br/>• 回放同一批轨迹，训练侧指标逐步对齐"]
    R["<b>④ 恢复演练（第 4 节）</b><br/>• 杀实例、杀训练 rank、从 checkpoint 恢复"]
    A["<b>⑤ 告警演练（第 5 节）</b><br/>• 人为造出某源 reward 全零、某实例版本落后"]
    GO["<b>开训</b>"]
    W -->|"权重对了，probs_diff 才只剩精度差"| B
    B -->|"有了基线，确定性回归才有参照"| D
    D -->|"能复现，才分得清恢复后的断点是预期的"| R
    R -->|"故障演过一遍，再看告警响不响"| A
    A --> GO
```

**说明**：

- 顺序有依赖：同步漏了参数，`rollout_probs_diff` 的基线就是错的；没有确定性，恢复后的 reward 断点分不清是预期的还是新问题。
- 每一项不通过，都对应第三章的一类故障，在开训前就修掉。

### 1. 权重同步校验

同步日志里的「成功」只说明字节传完了，不说明名字映射覆盖了全部参数。漏掉的参数在推理侧保持原值，不报错，输出却是错的（故障 ⑨）。[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html#4-权重之外的权重)列过最常漏的几样：量化 scale、MTP 草稿头、tied embedding。校验分三层，从便宜到贵：

**1、名字与字节数对账。**推理侧在 `load_weights` 里记下收到的每个参数名，和推理模型自己的 `named_parameters()` 比，差集就是映射漏掉的；收到的总字节数与桶数，和「推理侧全部参数的元素数 × 每元素字节」比。verl delta 同步里每个 flush 带的校验和（`verl/checkpoint_engine/delta_sync/encode.py` 的 `checksum`）是另一回事：发送端和接收端对同一块字节各算一次，查的是传输中损坏，查不出映射漏了谁；`sharded_nixl` 给每个切片带的哈希也是这个用途。

**2、第 0 步逐参数与快照比。**开训时训练器的权重和推理引擎从磁盘加载的是同一份 checkpoint，这给了一个已知的正确答案。slime v0.4.0 的 `--check-weight-update-equal` 就是这么做的：推理引擎加载完先存快照，再把参数改掉（`reset_tensors`），训练器做一次同步，最后逐个参数与快照比（`slime/ray/placement_group.py`、`train.py`）。漏掉的参数同步后还是改掉的值，一比就出来：

![开训前的权重同步比对：快照、改掉、同步、与快照比（示意）](/img/in-post/rl-config-weight-sync-check.svg)

**说明**：

- 只能在第 0 步做：第 1 步之后训练器的权重变了，没有现成的正确答案可比。
- verl v0.10.0 没有内置这一步，要自己在 rollout server 里加一个快照与比对的调用；做法与 slime 相同。
- 改掉的值要和原值明显不同（清零或随机），否则漏掉的参数碰巧还是原值，比对看不出来。

**3、固定 prompt 的 greedy 对比。**前两层查的是参数，这一层查行为：同步后让推理引擎对一组固定 prompt 做 greedy 生成，再把生成的序列送进训练器做一次前向，逐位置比训练器的 argmax 和推理侧选的 token。bf16 下两边的 logits 有精度差，个别位置不一致是正常的；大面积不一致、或输出乱码，就是故障 ⑨ 那类静默错误（有参数在 sleep level 2 之后没被重写）。这一层要在每次改动同步路径（换引擎版本、开 FP8、开 sleep level 2）后重做。

### 2. 训推一致性基线

`training/rollout_probs_diff_{mean, max, std}` 是推理侧采样时的逐 token 概率和训练器重算的概率之差的绝对值（`verl/utils/debug/metrics.py` 的 `calculate_debug_metrics`，要求 rollout 返回 logprob，即 `calculate_log_probs: True`，默认就是）。同一个函数还给出原始 logprob 的差 `training/rollout_logprobs_diff_{mean, max}` 和不相等的个数 `training/rollout_logprobs_mismatch_count`：概率差会盖住低概率 token 上的偏差，logprob 差不会。它不为零：同一个 token，推理引擎和训练器的 kernel、batch 组成都不同。所以单看一个值说明不了什么，要有基线：

1. 用开训的同一套模型、引擎版本、精度（KV dtype、是否 FP8），先在**同步形态**跑几步，没有 staleness 干扰；
2. 记下每一步的 `rollout_probs_diff_mean` / `max`、`rollout_logprobs_diff_mean` / `max` 和 `rollout_actor_probs_pearson_corr`，连同引擎版本和精度配置一起存档；
3. 开训后的告警按「相对这条基线突然跳高」设，而不是一个固定阈值（[第二章第 1 节](#1-哪些数要告警)）。

换引擎版本、换精度、开关 batch-invariant kernel，基线都要重测：它刻画的是「这套配置下训推之间的正常差距」。

### 3. 小配置确定性回归

第六章的 `full_determinism` 和 `skip.rollout_tq` 是这一项的工具。做法：

1. 选一个小配置：同架构的小模型、几十条 prompt、几步，`trainer_mode: sync`，按[第六章第 3 节](#3-verl-的确定性开关)打开 `full_determinism`；
2. 在改动前的代码上先跑一次，把这几步的轨迹存下来；再回放两次，逐步比 `pg_loss`、`grad_norm`、`old_log_prob` 相关的指标。两次回放应当相同；不同，说明确定性没开全（随机性的来源表里还有一项没消掉），先记下差的量级当噪声线；
3. 在改动后的代码上再回放一次，和第 2 步比：相同，说明改动没有改变训练侧的数值；超出噪声线，看第一次出现差异的那一步和那个指标，它指向改动影响到的那一段（`old_log_prob`、advantage、更新）；
4. 改动碰到了生成或打分，回放查不出来，要单独比：同一组固定 prompt、同一份权重，改动前后各生成一次，token 逐个相同。

验证集的生成不走回放，比较时关掉或不看。

改动本来就该改数值（换 loss、换 advantage 估计）时，这一项只用来确认「差异从预期的那一段开始」。

### 4. 恢复演练

第五章的恢复语义是从代码推出来的，要在这套部署上实际看一次：

| 演练 | 怎么造 | 要确认的 |
|---|---|---|
| 杀一个 rollout 实例 | 删掉一个推理 server 的 Pod 或进程 | 作业是整体失败重启，还是该实例被重新拉起；拉起后是否先做首次全量同步、版本号追上，它上面的在飞 prompt 是否被重发 |
| 杀一个训练 rank | 杀掉一个训练 worker 进程 | 其余 rank 卡在 collective 上，要多久（`nccl_timeout`）才变成报错；作业是否按 `resume_mode: auto` 从最近的 checkpoint 接上 |
| 从 checkpoint 恢复 | 停掉作业再启动 | `global_steps` 接着上次；dataloader 不重复、不跳过 prompt；异步模式下日志里恢复的 prompt 组数与存盘时相符、在飞的 prompt 被重发；reward 与 staleness 在恢复点的波动像故障 ⑬ 那样只有几步 |

Table: 开训前的三个恢复演练

**说明**：

- 第一行的结果取决于部署方式（Ray 的容错设置、Pod 的重启策略），这正是要演练的原因：出事前就知道是哪一种。
- 记下每个演练从故障到恢复训练的时间，它就是这套部署的恢复代价，和第五章 checkpoint 频率的账放在一起算。
- 断点要在面板上标出来，免得开训后有人把预期的断点当成新问题查。

### 5. 告警演练

第四章的四个信号要在出事时真的响。开训前人为造两种故障，看告警有没有、多久到：

1. **某个数据源的 reward 全零**：把一个沙箱池或验证服务指向一个不可用的地址。期望看到按源的 reward 告警，而不是只有总 reward 变低；也确认奖励服务返回的是错误码，不是合法的 0（故障 ⑫）。
2. **某个实例版本落后**：让一个实例跳过一次 `update_weights`（比如在它的同步路径上注入一次失败）。期望看到每实例版本告警，并且第 1 节的同步校验能指出是哪一个实例。

每次演练记下从注入到告警送达值班人的时间。十分钟能不能定位，取决于这个时间加上看面板的时间，只有演练才量得出来。

### 6. 开训验收清单

| 检查 | 什么时候做 | 通过标准 | 不通过对应的故障 |
|---|---|---|---|
| 名字与字节数对账 | 每次改同步路径 | 差集为空，字节数相符 | ⑨ 静默错误 |
| 第 0 步与快照比 | 开训时 | 所有参数与快照相等 | ⑨ 静默错误 |
| 固定 prompt greedy 对比 | 改同步路径、换精度或 sleep 级别后 | 只有零星位置不一致 | ⑨ 静默错误、⑩ 训推差异 |
| 训推一致性基线 | 换引擎版本或精度后 | 基线已存档，告警按它设 | ⑩ 训推差异 |
| 确定性回归 | 每次改训练代码 | 改动前两次回放相同（或差在噪声线内），改动后的差异从预期的那一段开始 | 改动引入的数值变化 |
| 恢复演练 | 新部署、改容错配置后 | 三个演练都按预期恢复，断点已标注 | ⑪ 版本漂移、⑬ 恢复断点 |
| 告警演练 | 新部署、改面板或告警后 | 两种故障都触发告警，记下送达时间 | ⑪ 版本漂移、⑫ 某源 reward 全零 |

Table: 开训验收清单

## 八、本文小结

- **样本里要有三列**：生成时的权重版本、采样时的 logprob、数据源标签。它们只在产生的那一刻存在，没存就补不上（[第二章](#二必采信号)）。
- **十四类故障分三组**：卡住、OOM、reward 异常。集合通信卡住时，用 Flight Recorder 对账，找出没到的 rank；它不记 verl `nccl` 同步后端的广播（[第三章](#三常见故障)）。
- **reward 变平台时看四个信号**：按源的 reward → 每实例版本 → 概率差 → staleness。四项都正常，只说明不在这四类里（[第四章](#四reward-变平台十分钟排查)）。
- **异步的 checkpoint 要带上样本**。写完的恢复后照用，写了一半的从头重写，曲线因此会偏几步（[第五章](#五checkpoint-与恢复)）。
- **要复现，就回放同一批轨迹**。固定种子管不住样本到达的顺序（[第六章](#六确定性)）。
- **五项检查在开训前做**：同步校验、一致性基线、确定性回归、恢复演练、告警演练（[第七章](#七开训前的检查)）。

| 现象 | 先看 | 最可能的故障 |
|---|---|---|
| 一步不动，GPU 100% | Flight Recorder、`py-spy` | ① 集合通信卡住 |
| 一直等样本 | `running` 状态的样本有多老 | ② 缓冲填不满 |
| 只在同步时 OOM | 同步路径的显存日志 | ⑥ 同步中途 OOM |
| 几十步后 OOM | 回答长度；`reserved` − `allocated` | ⑦ 长度、⑧ 碎片 |
| reward 骤降到随机水平 | 固定 prompt 的输出是不是乱码 | ⑨ 睡醒后的静默错误 |
| reward 崩塌或 NaN | `rollout_probs_diff_max` 有没有尖峰 | ⑩ 训推差异 |
| reward 变平台 | 四个信号 | ⑩ ⑪ ⑫ 或样本变旧 |
| 重启后 reward 跳几步 | checkpoint 里有没有 `transfer_queue` | ⑬ 预期的断点 |

Table: 从现象到故障的速查

**落地顺序**：

1. 先确认样本里有那三列，没有就先加上，再开训。
2. 接好面板，第一屏放四个信号。
3. 设好 `TORCH_FR_DUMP_TEMP_FILE`，训练和推理各用一个前缀。
4. 在小规模上做完第七章的五项检查，把一致性基线存档。
5. 开训后每次告警都记下最后查到的原因，拿它修正告警线。

## 九、自测

1. reward 全零、loss 正常、步时间不变——最可能是什么？哪个指标一眼确认？

   <details markdown="1"><summary>答案</summary>

   reward 服务或沙箱池故障（超时全部返回 0）——GPU 照常生成与训练，只是奖励没有信号；看按来源拆分的 reward 分布与沙箱执行的成功 / 超时 / 错误计数，某个池的超时率 100% 即确认。

   </details>

2. `rollout_probs_diff` 为什么要在同步形态下就开着？它跳升的三种可能原因？

   <details markdown="1"><summary>答案</summary>

   它量的是训推不一致，同步形态下也存在（bf16 的逐 token logprob 差约 $$10^{-3}$$，概率差不超过这个量级），有了基线才知道异步后的增量是 staleness 还是不一致；跳升：推理引擎升级 / 换 kernel、开了 FP8 或量化、MoE 路由翻转增多——或者权重同步漏了部分参数（持续偏大而非跳变）。

   </details>

3. RL 任务的 checkpoint 要比预训练多存什么？漏了会怎样？

   <details markdown="1"><summary>答案</summary>

   异步模式要多存样本缓冲：已完成未训练的样本，连同它们的生成版本标签；还有在飞的 prompt。漏了前者，那些 rollout 白算；漏了后者，这些 prompt 已经从 dataloader 取出，会被永远跳过。推理实例的权重版本随重启重新同步，沙箱里的文件系统状态不存，在飞的轨迹恢复后从第一轮重发。

   </details>

4. 验证权重同步没漏参数，最便宜的做法是什么？为什么不能只看“同步成功”的日志？

   <details markdown="1"><summary>答案</summary>

   最便宜的是名字与字节数对账：推理侧记下 `load_weights` 收到的参数名，与自己的 `named_parameters()` 求差集，收到的字节数与「全部参数元素数 × 每元素字节」比。更彻底的是在第 0 步逐参数与快照比：推理引擎加载完存快照、把参数改掉、训练器同步一次、再与快照比，漏掉的参数还是改掉的值（slime 的 `--check-weight-update-equal`）。日志的“成功”只说字节传完了，不说映射表覆盖了全部参数；verl delta 同步每个 flush 的校验和查的也只是传输损坏。新加的层（量化 scale、MTP 头、tied embedding）常被映射漏掉而没有任何报错。

   </details>

5. 开训前的告警演练里，人为让一个沙箱池全部失败，面板上只看到总 reward 下降，没有按源的告警。说明缺了什么？还要顺带确认奖励服务的哪个行为？

   <details markdown="1"><summary>答案</summary>

   缺 reward 的数据源标签和按源聚合的告警：标签要在数据进来时就打，事后补不上。还要确认奖励服务在沙箱失败时返回错误码，而不是返回 0：0 是合法的 reward，混进去就分不出是模型答错还是环境挂了。

   </details>

6. 训练卡住，`nccl_timeout` 之后报错。怎样找出是哪个 rank 没到？如果卡在 verl 的 `nccl` 同步后端上，同样的办法还行吗？

   <details markdown="1"><summary>答案</summary>

   PyTorch 的 Flight Recorder 默认记着每个 rank 最近 2000 次集合通信，超时时写成文件。收齐所有 rank 的文件，用 `torchfrtrace` 对账，第一处对不上的就是出问题的地方。`nccl` 同步后端走 Ray 的 collective 加 CuPy，不经过 PyTorch 的进程组，Flight Recorder 没有记录，要用 `py-spy` 看各进程停在哪，再配合 `NCCL_DEBUG=INFO`。

   </details>

[^q0]: 看四个信号，按便宜到贵的顺序。**先看按源的 reward**：某个源掉到 0、其余正常，是它的沙箱池或验证服务挂了；步时间不变，是因为 GPU 照常在写、在训。**再看每个推理实例的版本**：有一个落后，是同步漏了，强制重新同步。**再看训推的概率差**：相对同步形态的基线突然跳高，是训推不一致，查引擎版本、精度、MoE 路由，也查参数有没有漏传。**最后看 staleness、回答长度和同步耗时**：三者一起涨，是样本变旧了。四项都正常，转查算法与数据。前提是样本里存了数据源标签、采样时的 logprob 和生成时的权重版本，这三样事后补不上。详见[第二章](#二必采信号)、[第四章](#四reward-变平台十分钟排查)。
[^q1]: **接着跑**：从最近的 checkpoint 恢复。异步模式连同样本缓冲一起存，写完的样本照用，写了一半的从头重写，所以恢复后几步的曲线会偏一下（[第五章](#五checkpoint-与恢复)）。要确认修好了，回放同一批轨迹，比训练侧的数值（[第六章](#六确定性)）。**下次提前暴露**：开训前做五项检查：同步校验、训推一致性基线、确定性回归、恢复演练、告警演练（[第七章](#七开训前的检查)）。
