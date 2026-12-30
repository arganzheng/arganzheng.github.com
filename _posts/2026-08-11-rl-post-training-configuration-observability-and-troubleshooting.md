---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（12）：配置、可观测与排障——从一张卡的比例到一条 hang 的排查"
subtitle: "Configuration, Observability and Troubleshooting for RL Post-Training Systems"
tags: [RL, verl, vLLM, Observability, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：以 verl v0.10.0（2026-12-02）为准，两处结论与旧版本不同：
> - 旧 trainer 已删除，两次完整训练的 reward 曲线不再能做到 bitwise 对齐；确定性回归改成「回放同一批轨迹，只比训练侧」。
> - 异步模式的 checkpoint 连样本缓冲一起存，恢复后只重发在飞的 prompt。

<style>
.post-container .table-responsive .async-rl-table th,
.post-container .table-responsive .async-rl-table td { white-space: normal; overflow-wrap: anywhere; }
.post-container #async-rl-diagnostic { min-width: 640px; }
.post-container .table-tools-anchor:has(> .async-rl-table) > .table-tools {
  position: static; width: max-content; margin: 0 0 16px auto; opacity: 1;
}
</style>

凌晨两点，告警：reward 曲线从上升变成平台，步时间没变，日志里没有报错。这一步是训到第 400 步的 32B 推理模型 GRPO，128 张卡，`separate_async`。可能的原因至少四个：

1. **staleness 涨了**：回答变长、同步没跟上；
2. **训推不一致变大了**：某个实例的 vLLM 在上一次弹性扩容后版本不同；
3. **某个沙箱池挂了**：它上面的任务 reward 全是零；
4. **上一次权重同步漏了一部分参数**：一个实例的 `update_weights` 超时，版本号却推进了。

它们在 reward 曲线上长得一样。十分钟内区分它们，靠的不是这十分钟里的机智，是开训前采集了哪些信号。

前面各篇讲了一步怎么跑（[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html)、[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)、[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)、[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)）、这一步的账（[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)）、把这一步放到卡上的三种形态（[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)、[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)、[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）、多了环境的生成作业（[《Agentic rollout》](/agentic-rollout-what-changes-on-the-gpu-side.html)、[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)）和代码（[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html)）。这一篇把它们变成两件可以照着做的事：**开训前**——给定模型、GPU 数、任务形态，按固定顺序推出系统形态、配比、两套并行配置、同步方式与异步参数，算出全步 MFU 的预期值并逐项拆解损失，为 RL 特有的状态设计 checkpoint，决定要不要为确定性付吞吐的代价，在真实部署上做一轮冒烟检查（同步校验、一致性基线、确定性回归、恢复与告警演练），列出必须采集的指标；**开训后**——一张故障表，每一类只有 RL 系统才有的故障（跨引擎的 NCCL hang、同步中途的 OOM、sleep 之后的静默错误、训推差异导致的 reward 崩塌、沙箱泄漏、Ray 对象存储溢出）的信号与排查路径，以及回到开头那十分钟的排查顺序。引擎对平台的要求接在配置推导之后：形态和配比定了，向平台要哪些资源也就定了。

本篇的核心问题：

> **凌晨两点告警：reward 曲线从上升变成平台，步时间没变，没有报错。十分钟内你要判断是 staleness 涨了、是训推不一致、是某个沙箱池挂了导致 reward 全为零、还是权重同步漏了一部分参数。你需要的每一个信号，在开训前有没有采集？[^q0]**

版本：verl v0.10.0（`docs/advance/determinism.md`、`skip_manager.rst`、`rl_insight.md`、`grafana_prometheus.md`、`checkpoint.rst`；`trainer/ppo/metric_utils.py`）、vLLM v0.35.0。数字沿用前面各篇的场景。

## 一、总览

本篇按开训的时间点分成两半。开训前（第二到七章）先在纸上算：推出配置，看这套配置要向平台要什么资源、全步 MFU 预期多少，为出事准备 checkpoint 和确定性；第七章再到真实部署上做一轮冒烟检查。开训后（第八到十章）是靠信号的事：先定哪些数要采、哪些事后补不上，再把信号对到 RL 特有的故障，最后回到开头的告警，用这些信号在十分钟内分出四个原因。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：开训前推出配置、资源、MFU 预期、checkpoint 与确定性并做冒烟检查，开训后靠信号对到故障，再分诊开头的告警
flowchart TB
    subgraph PRE["开训前：在纸上算，再到部署上验（第二到七章）"]
        direction TB
        C2["<b>配置的推导顺序（第二章）</b><br/>• 六步：账 → 形态与配比 → 两套并行 → 同步 → 异步参数<br/>• 算例：32B / 128 卡、671B / 512 卡"]
        C3["<b>引擎对平台的要求（第三章）</b><br/>• 两个 GPU 池、一个沙箱 CPU 池、跨池网络<br/>• 异质 gang scheduling、弹性与故障域"]
        C4["<b>全步 MFU（第四章）</b><br/>• 分母是全部 GPU<br/>• 损失瀑布：decode、长尾、训练、切换"]
        C5["<b>RL 状态的 checkpoint（第五章）</b><br/>• 训练状态之外：缓冲、在飞 prompt、版本、沙箱<br/>• 频率与代价、四种模式的恢复语义"]
        C6["<b>确定性（第六章）</b><br/>• 随机性的七个来源<br/>• 固定样本后对齐训练侧：调试与回归测试的模式"]
        C2 -->|"配置定了，向平台要资源"| C3
        C3 -->|"资源到位，预期能跑多快"| C4
        C4 -->|"跑得久，出事要能接上"| C5
        C7N["<b>开训前的冒烟检查（第七章）</b><br/>• 权重同步校验、训推一致性基线<br/>• 确定性回归、恢复演练、告警演练"]
        C5 -->|"接得上，还要能复现"| C6
        C6 -->|"在真实部署上把检查跑一遍"| C7N
    end
    subgraph POST["开训后：靠信号排障（第八到十章）"]
        direction TB
        C7["<b>可观测（第八章）</b><br/>• 必采指标，按前面各篇一篇一组<br/>• 三样数事后补不上，要存进样本"]
        C8["<b>常见故障（第九章）</b><br/>• 十四类 RL 特有故障：信号、原因、排查<br/>• 同步换成异步后 reward 变缓的诊断表"]
        C9["<b>reward 变平台的十分钟排查（第十章）</b><br/>• 四个信号，最便宜的先看<br/>• 决策树：按源 → 版本 → probs_diff → staleness"]
        C7 -->|"信号对到故障"| C8
        C8 -->|"告警时按代价排序分诊"| C9
    end
    C7N -->|"开训：验过的信号接进面板"| C7
    classDef pre fill:#e3f2fd,stroke:#1565c0;
    classDef post fill:#fff3e0,stroke:#ef6c00;
    class C2,C3,C4,C5,C6,C7N pre;
    class C7,C8,C9 post;
```

**说明**：

- **配置的推导顺序**：给定模型、卡数、任务形态，按六步推出形态、配比、训练侧与推理侧两套并行配置、同步后端和异步参数，每一步的输出是下一步的输入（[第二章](#二配置的推导顺序)）。
- **引擎对平台的要求**：RL 任务申请的不是「N 张卡」，而是两个 GPU 池、一个沙箱 CPU 池、跨池网络和一组要同时起的服务（[第三章](#三引擎对平台的要求)）。
- **全步 MFU**：分母是全部 GPU，理论上限本来就低，要看的是它与预期值的差、差在哪几项（[第四章](#四全步-mfu)）。
- **RL 状态的 checkpoint**：训练状态之外还有缓冲里的样本、在飞的 prompt、各实例的版本和沙箱状态，verl 的异步模式存训练状态与样本缓冲、重发在飞（[第五章](#五rl-状态的-checkpoint)）。
- **确定性**：样本由模型自己采，一步的差异被下一步放大；`full_determinism` 管住单个请求和训练侧的算子，管不住样本到达的顺序，所以回归测试要回放同一批轨迹（[第六章](#六确定性)）。
- **开训前的冒烟检查**：在真实部署上验五件事——权重同步没漏参数、训推一致性有基线、确定性回归能跑通、恢复按预期、告警会响；每一项对应后面故障表里的一类故障（[第七章](#七开训前的冒烟检查)）。
- **可观测**：必采指标按前面各篇分组；其中样本的生成版本号、采样 logprob、reward 数据源标签三样事后补不上（[第八章](#八可观测)）。
- **常见故障**：只列 RL 系统特有的十四类故障，以及同步换成异步后 reward 变缓的诊断表（[第九章](#九常见故障)）。
- **reward 变平台的十分钟排查**：开头的四个原因各有一个决定性信号，按 reward 按源、每实例版本、`rollout_probs_diff`、staleness 与长度的顺序看（[第十章](#十reward-变平台的十分钟排查)）。


### 1. 配置与运维的分工

| 开训前（本篇二到七章） | 开训后（八到十章） |
|---|---|
| 按账推形态与配比 → 两套并行配置 → 同步方式 → 异步参数 | 指标面板：三段时间、rollout 分布、同步、off-policy、MoE、环境 |
| 全步 MFU 的预期值与损失拆解 | 故障表：信号 → 原因 → 排查 |
| RL 状态的 checkpoint 方案 | 恢复语义：保留已完成的样本、重发在飞 |
| 确定性：要不要、代价多少 | 复现：回放同一批轨迹，对齐训练侧 |
| 冒烟检查：同步校验、一致性基线、确定性回归、恢复与告警演练 | 告警阈值按基线设；恢复断点已知 |
| 必采指标清单 → 面板 → 告警阈值 | 十分钟决策树 |

Table: 配置（开训前）与运维（开训后）的分工

### 2. 本文的章节安排

| 章 | 内容 |
|---|---|
| 二 | 配置的推导顺序：一个 32B / 128 卡与一个 671B / 512 卡的算例 |
| 三 | 引擎对平台的要求：GPU 池、沙箱、网络、gang scheduling、弹性与故障域 |
| 四 | 全步 MFU：定义、预期值、损失瀑布 |
| 五 | RL 状态的 checkpoint：训练状态之外还有什么 |
| 六 | 确定性：来源、verl 的 `full_determinism` 与轨迹回放、代价 |
| 七 | 开训前的冒烟检查：权重同步校验、训推一致性基线、确定性回归、恢复演练、告警演练 |
| 八 | 可观测：必采指标、哪些数事后补不上、面板与 trace |
| 九 | 常见故障：信号、原因、排查；同步换成异步后 reward 变缓的诊断表 |
| 十 | reward 变平台的十分钟排查：四个信号与决策树 |
| 十一 | 本文小结 |
| 十二 | 自测：6 道题 |

Table: 本文的章节安排

## 二、配置的推导顺序

### 1. 推出配置的六步

| 步 | 输入 | 输出 | 依据 |
|---|---|---|---|
| 1 | 模型规格 · B / G / P / L̄ / L_max · 卡数 · 任务形态 | 三段时间 T_thr / T_tail / T_fwd / T_train · KV 与并发 · 长尾占比 f | [《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的账 |
| 2 | f · 卡数 · 模型大小 · 是否 Agent | 形态（sync / colocate_async / separate_async）· 配比 n_r : n_t · 沙箱数 | [《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html) + [《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html) |
| 3 | 模型大小 · n_t · 序列长度 | 训练侧：FSDP 或 Megatron<br/>TP / PP / EP / CP<br/>offload<br/>动态 token batch | [《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html) + [《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) |
| 4 | 模型大小 · n_r · L_max · 并发目标 | 推理侧：TP / EP / DP 实例数<br/>gpu_memory_utilization<br/>max_num_seqs<br/>CUDA graph 尺寸<br/>dtype | [《大模型推理系统揭秘》](/deep-dive-into-vllm.html) + [《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) |
| 5 | 形态 · 模型大小 · 训练后端 | 同步后端：naive / nccl / nixl / sharded_nixl / delta_sharded<br/>bucket<br/>量化传输<br/>LoRA 只传 adapter | [《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html) |
| 6 | 形态 · T_sync · T_mb | 异步参数：parameter_sync_step · max_off_policy_threshold · drop / wait · warmup · gen_batch_size · rollout_correction | [《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html) |

Table: 从账推配置的六步：输入、输出与依据

每一步的输出是下一步的输入，且都能在开训前算出来；第九章的故障有一半是某一步的输出与实际不符。

### 2. 算例一：32B 推理模型，128 × H100

任务：Qwen3-32B 规格，GRPO，$$B = 512$$、$$G = 16$$、$$P = 1\text{K}$$、$$\bar L = 8\text{K}$$、$$L_{max} = 32\text{K}$$，规则奖励。

```text title="算例一：32B 推理模型，128 × H100"
1  账（128 卡全部做每段）
   T_all = 8192 × 9 K = 74 M token；FLOP = 12 × 32.8e9 × 74 M = 29 EFLOP
   KV：k_kv = 256 KiB → 每条在飞 (1 K + 4 K) × 256 KiB = 1.3 GB；TP = 2 一实例 2 × 80 × 0.9 − 66 GB 权重 = 78 GB KV 池 → c ≈ 58；64 实例 × 58 = 3700 并发，2.2 波
   decode 步 ≈ 读 (66 + 78) GB / (2 × 3.35 TB/s × 0.6) ≈ 36 ms（填满 HBM 的老规律）→ 每卡 58 / 2 / 0.036 ≈ 800 token/s
   T_thr = 67 M / (128 × 800) ≈ 650 s；T_tail = 24.6 K 步 × 66 GB / 4 TB/s ≈ 400 s；T_fwd = 2 × 2 × 32.8e9 × 74 M / (128 × 989e12 × 0.5) ≈ 150 s；T_train = 6 × … / (… × 0.4) ≈ 290 s
   共置同步一步 ≈ 650 + 400 + 150 + 290 + 切换 ~5 ≈ 1500 s；f = 400 / 1050 = 38%
2  形态
   f 38% + 128 卡 → separate_async；配比按 T_thr : (T_fwd + T_train) = 650 : 440 ≈ 3 : 2 → 76 : 52
   预期一步 ≈ 650 × 3/5 ≈ 390 s？—— 不对：配比只是分卡，每侧要用自己的卡数重算：T_gen(76) = 650 × 128/76 ≈ 1095 s，T_train(52) = 440 × 128/52 ≈ 1085 s，重叠后一步 ≈ 1090 s；比共置 1500 s 快 1.38×（按节点凑整后是 1.28×，见第 3 步）
   colocate_async 同样吞长尾，等卡数下差不多快（verl 官方 35B-A3B 三种模式对比：1.55× 对 1.62×）；这里选分离，图的是两侧并行配置独立、可分开扩容
   若 L̄ 涨到 12 K、L_max 仍是 32 K：c 降到 41，T_thr ≈ 1370 s；最长与平均只差 20 K 步，T_tail ≈ 340 s，f 反而降到 20%
   → 共置 ≈ 2360 s，异步 ≈ 2020 s，只快 1.17×；L_max 也涨到 64 K 时 f 才回到 39%、快 1.4×。决定异步收益的是最长与平均的差，不是平均长度
3  训练侧（52 卡按节点凑整取 48 = 6 节点；于是 80 : 48，T_gen(80) ≈ 1040 s、T_train(48) ≈ 1170 s，一步 ≈ 1170 s，比共置快 1500 / 1170 ≈ 1.28×——凑整让训练侧成了瓶颈，这是可以接受的取舍）
   16N = 525 GB → 每卡 11 GB，不需要 offload；FSDP2 即可（32B dense 不需要 TP / PP）；激活：8 K 序列 + 重计算，每卡放得下
   use_dynamic_bsz、use_remove_padding、use_fused_kernels 默认都开，不用改；ppo_max_token_len_per_gpu = 16 K–24 K（按显存试）；ppo_mini_batch_size = 128 → 4 个 mini-batch / 步
   ref：param_offload=True（只前向用；fp32 的 4N = 131 GB，每卡 2.7 GB，前向时逐层 H2D，约 0.1 s）
4  推理侧（80 卡 = 10 节点）
   TP = 2（33 GB 权重每卡，KV 池 78 GB）→ 40 实例；gpu_memory_utilization = 0.9（独占）；max_num_seqs = 128；bf16（FP8 可把 KV 池提到 110 GB、c 到 85，值得试：rollout.quantization.linear=FP8_BLOCK，由训练器导出时量化；开之前按第七章的 greedy 对比验一遍）
   cudagraph_capture_sizes 默认（独占不用省）；enable_chunked_prefill 开
5  同步
   nccl 后端（固定集群），bucket 用默认 2048 MB（双缓冲占 4 GB / 卡）；FSDP 训练侧按 fp32 发，131 GB 全量跨机 ~15 s（verl 在 32B 上实测 14–18 s）；若 T_sync / (k T_mb) 太大再上 delta_sharded（需换 SGLang）
6  异步
   T_mb ≈ 1170 / 4 ≈ 290 s；parameter_sync_step = 2（verl 要求 data.train_batch_size = 2 × ppo_mini_batch_size，即 256）→ 同步间隔 580 s，rollout 空转 15 / 595 ≈ 2.5%
   max_off_policy_threshold = 4，策略 wait（保长回答）；num_warmup_batches = 1；gen_batch_size 不设（异步下固定为 1）
   rollout_correction：bypass_mode = false（decoupled，3 份 logprob）；rollout_is = token，threshold 2.0；开 rollout_probs_diff 监控
预期全步 MFU：29 EFLOP / (128 × 989e12 × 1170) ≈ 20%
```

（第 2 步里 390 s 那个算法不对：配比算出来之后要**用每侧自己的卡数重算两侧的时间**，一步的墙钟是两侧的最大值，不是按比例缩短的总时间。这是最常见的算错。）

### 3. 算例二：671B MoE，512 × H100

DeepSeek-V3 规格，$$B = 512$$、$$G = 16$$、$$P = 1\text{K}$$、$$\bar L = 8\text{K}$$，代码任务（沙箱奖励）。

**这是容量估算，不是跑过 512 张 H100 的配置。** 用它演示配比怎样撞上显存约束。源码能确定分组规则和 KV 的存储口径，不能替这组硬件给出吞吐、KV 池或同步耗时。本例的假设：

- 本例的 K 按 1000、GB 按 $$10^9$$ B 算。推理 PP = 1，prefill / decode context parallel 都取 1；FP8 指权重量化，MLA KV 仍按 BF16 算，不启用 MTP。模型尺寸取 [DeepSeek-V3 的固定配置](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/config.json)。
- **32 卡是一个引擎组，不是 TP 再乘一个独立的 EP 维度**：TP = 8、组内 DP = 4，开启 EP 后专家跨这 32 卡分片，EP = 32；组内有 4 个处理不同请求的 DP 副本。verl v0.10.0 的 [`RolloutConfig.__post_init__`](https://github.com/verl-project/verl/blob/v0.10.0/verl/workers/config/rollout.py) 会校验 `expert_parallel_size = tensor_model_parallel_size × data_parallel_size`，[`RolloutReplica`](https://github.com/verl-project/verl/blob/v0.10.0/verl/workers/rollout/replica.py) 的组规模是 TP × DP × PP。vLLM v0.35.0 的 [`FusedMoEParallelConfig`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/fused_moe/config.py) 也按 TP / DP 形成专家组，不支持把这里写成 TP = 8、EP = 4。
- **45 GB KV 池是给每个 rank 留的预算，不是实测值**：先按 `gpu_memory_utilization = 0.9`，名义 80 GB 卡留 72 GB；再用 `671 / 32 ≈ 21 GB` 的理想权重均摊和约 6 GB 其余开销，暂记 `72 − 21 − 6 ≈ 45 GB`。这忽略了非专家权重在 DP 间的复制、未量化参数、scale 和运行时峰值，21 GB 也不等于真实的每卡权重占用。最终要用启动后的实际块数重算：vLLM 默认先预留地址空间，预热并捕获 CUDA graph 之后才按实测剩余显存定下 KV 池大小（[`GPUWorker`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu_worker.py)），`gpu_memory_utilization` 只是上限；启动时显存被别的进程占了一块，也不报错，只是 KV 池变小、c 变低。
- **这里的 c 按组内的一个 DP 请求副本计，不是整个 32 卡组的并发**。61 层 MLA 的 BF16 KV 原始载荷为 `61 × (512 + 64) × 2 = 70,272 B/token/rank`；平均在飞上下文假设为 `P + L̄/2 = 5 K`，每条约 `0.351 GB/rank`。所以 `c = floor(45 / 0.35136) = 128`，粗略记作 130。vLLM 的 [`ModelConfig.get_num_kv_heads`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/model.py) 在 MLA 下每 rank 返回 1，[`MLAAttentionSpec.real_page_size_bytes`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py) 按压缩 latent 和 RoPE 部分计字节；这里不能再把 KV 除以 TP 或 EP。该平均上下文假设没有计入 block 取整、长尾和调度限制，也不是承诺能一直维持 128 条在飞序列。
- `16N` 是训练状态的粗算口径：BF16 参数与梯度、FP32 主权重及两份 Adam 状态各占 2、2、4、8 B/参数，暂按理想分片均摊。实际还有复制、激活、通信缓冲和量化副本；**FP8 计算不等于 FP8 优化器状态**。以下卡数只是待 profiling 的候选，不能据此保证放得下。

```text title="算例二：671B MoE，512 × H100（估算 / 示例口径）"
1  账（先假设 512 卡全部做每段）
   FLOP 按 37B 激活参数的简化模型算：12 × 37e9 × (8192 × 9 K) ≈ 33 EFLOP，不含 MoE 路由等额外开销
   推理：TP = 8、DP = 4、EP = 32 → 32 卡 / 组；c ≈ 128 / DP 副本（粗略记 130），不是 130 / 32 卡组
   512 卡 = 16 组 × 4 DP 副本；容量账为 16 × 4 × 128 = 8192 并发，约 1 波，不能漏掉组内 DP 这一层
   时延另作输入假设：有效输出吞吐 100 token/s/GPU → T_thr = 8192 × 8 K / (512 × 100) ≈ 1300 s；T_tail 暂取 300 s
   这两个时间都不是上面的并发数推出来的，也不是实测；沙箱暴露在关键路径上的等待另计，f 不能直接写成 > 60%
   训练状态：16N ≈ 10.7 TB → 理想均摊约 21 GB / 卡（512 卡），再加激活等开销
2  形态与资源（候选，不是 MoE 唯一能用的形态）
   暂试 separate_async；若另假设 T_thr : (T_fwd + T_train) ≈ 3 : 1，初分 384 推理 : 128 训练
   128 张训练卡仅状态均摊就约 84 GB / 卡，已超名义 80 GB → 候选改为 256 : 256，理想均摊约 42 GB / 训练卡，实际按第 3 步的切法算
   若吞吐随推理卡数线性变化，T_thr 暂估翻倍到 2600 s；不是已经验证的缩放规律，也不能由此宣布 256 张训练卡足够
   沙箱另作稳态估算：假设每 1300 s 完成 8192 条轨迹，每条 20 次调用、每次占一个沙箱 30 s
   并发 ≈ (8192 / 1300) × 20 × 30 ≈ 3800（粗略 4000）；若周期变 2600 s 则约 1900，启动与长尾余量另留
3  训练侧（256 卡的分组候选，静态 CP = 1）
   Megatron：TP = 4、PP = 8、DP = 8 → 4 × 8 × 8 = 256 卡；ETP = 1、EP = 32 时，EP 32 × PP 8 = 256，专家数据并行 EDP = 1
   每卡状态：专家约 654 B 参数 × 16 / 256 ≈ 41 GB，其余约 17 B 参数按 TP × PP 切、在 DP 间复制 → 17 B × 16 / 32 ≈ 8.5 GB，合计约 50 GB，80 GB 的卡还剩约 30 GB 给激活和通信缓冲
   EDP 不能大：EDP = 4（例如 PP = 2、ETP = 4、EP = 8）时专家状态要复制 4 份，每卡约 160 GB，放不下
   主训练状态按 BF16 / FP32 口径保留；FP8 计算另核 kernel 和 bridge 支持。L_max 未定，CP 也待重算；不同时开启 dynamic CP 与 FP8
4  推理侧（256 卡的分组候选）
   rollout.tensor_model_parallel_size = 8；rollout.data_parallel_size = 4；rollout.expert_parallel_size = 32
   256 卡 = 8 个 32 卡引擎组 = 32 个 DP 请求副本；同一 KV 预算下约 32 × 128 = 4096 并发、约 2 波，仅是容量账
   FP8 权重、BF16 MLA KV；检查 EP 负载均衡与调度上限，再用实测 KV 池和上下文分布回填 c
5  同步（未实测的带宽模型）
   Megatron → vLLM FP8：先核量化 scheme、scale 和布局映射；FP8 由训练器导出时量化（rollout.quantization）；delta_sharded 只接 SGLang，sharded_nixl 遇到量化配置启动时就报错，剩下 nccl / nixl，需端到端验证
   假设只传一份 671 GB 权重、有效带宽取《权重同步》的 8.5–21.7 GB/s → 纯传输约 30–80 s；不含量化、重排、扇出与装载
   用实测 T_sync / (k × T_mb) 决定是否需要重叠与增大 k，不能把 30–80 s 当成这组配置的同步保证
6  异步（只列待试起点，不宣称已验证）
   先测 T_mb；parameter_sync_step = 1–2、max_off_policy_threshold = 8 + wait 可作试验起点，按 staleness / reward 回调
   decoupled 路径；router replay 或 MIS 按路由翻转与后端支持另选
```

训练分组口径见 Megatron-Core [core_v0.21.0 的 `initialize_model_parallel`](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.21.0/megatron/core/parallel_state.py)：普通 DP 和专家 EDP 是两套计数，EP 不能在普通 DP 之外再乘一次。verl v0.10.0 的 [`_check_dcp_unsupported_features`](https://github.com/verl-project/verl/blob/v0.10.0/verl/workers/engine/megatron/transformer_impl.py) 明确拒绝 dynamic CP 与 FP8 训练同时启用；[delta sync 的当前支持范围](https://github.com/verl-project/verl/blob/v0.10.0/docs/advance/delta_weight_sync.md) 不包含 Megatron → vLLM FP8，[sharded_nixl](https://github.com/verl-project/verl/blob/v0.10.0/docs/advance/sharded_nixl_weight_sync.md) 也不接量化后的 rollout。

**按时间分卡之后，还得用每卡实际显存校验**：384 : 128 的初分在训练卡上放不下。但 256 : 256 只是下一个候选，不是从 `16N / 256` 就能证明可运行的答案。

### 4. 两套并行配置的原则

训练侧与推理侧各有一套并行配置，同一模型两边选法不同：

|  | 训练侧 | 推理侧 |
|---|---|---|
| 目标 | 放下 16N + 激活；通信 / 计算比最低 | 每卡 token/s 最高 = 并发 c 最大 → 权重副本占得越少越好 |
| TP | 尽量小（NVLink 内），dense 32B 以下不用 | dense：让 (M − 权重/tp) 最大化 KV，同时 TP 通信不进 decode 关键路径 → 8B tp=1、32B tp=2、70B tp=4 |
| PP | 大模型放不下时用；RL 的 batch 变长让 PP 气泡更大 | 不用（延迟） |
| EP | MoE 的一种分片方式，是否开启及分组规则取决于后端；不要和普通 DP 重复乘卡数 | 本文 vLLM 启用 EP 的口径：context parallel = 1 时，EP = TP × DP；不是额外一维 |
| DP | 静态 CP 下，普通 DP = 总卡数 / (TP × PP × CP)；专家 EDP 另算 | PP = 1 时，组数 = n_r / (TP × DP)，每组有 DP 个请求副本；不是 n_r / (TP × EP) |
| CP | L_max ≥ 32 K 时训练侧要；RL 的变长序列让 dynamic CP 有价值 | 不用（KV 按序列分配即可） |
| dtype | bf16 或 FP8（MoE） | FP8 优先（权重副本减半 → KV 池变大 → c 变大） |
| batch | 按 token 打包（dynamic bsz）；mini-batch 数 = B / mini_bs | max_num_seqs 按 c 设；chunked prefill 开 |

Table: 训练侧与推理侧并行配置的选法

两边的 TP / EP 不同是权重同步布局映射的来源（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)）；两边都要 EP 的 MoE 是最复杂的组合。

## 三、引擎对平台的要求

第二章推出的形态、配比与两套并行配置，决定了要向平台申请什么。RL 任务向调度器申请的不是"N 张卡"，是一组异质资源加几个服务。本篇只列引擎侧的要求，平台怎么满足属于《集群与资源》系列：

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
| 端口 / 服务发现 | 每实例一个 HTTP 端口 + ZMQ IPC 套接字<br/>agent loop 要能找到实例<br/>网关要能被 harness 访问 | 预训练只有 MASTER_ADDR |
| 镜像 | 训练镜像 + 推理镜像（可不同）+ 沙箱镜像（按任务，几千个） | 预训练一个镜像 |
| 存储 | checkpoint（大模型分钟级写入要异步）· rollout trace · 沙箱镜像仓库带宽 | 预训练只有 checkpoint |

Table: 引擎对平台的要求

**RL 任务是平台上第一种"训练 + 服务 + 批处理"三合一的工作负载**，调度器要么把它当三个任务加一层编排（Ray 在做的事），要么把"异质 gang"做成一等公民。

## 四、全步 MFU

### 1. 定义

$$U = \frac{\sum_{\text{三段}} \text{FLOP}}{n_{\text{全部 GPU}} \cdot F_{peak} \cdot T_{step}}$$

分子是一步的全部有用 FLOP（生成 + 前向 + 训练，[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的 12N × token 数），分母是**全部** GPU（rollout 池 + 训练池 + RM 池）× 峰值 × 墙钟。它是整个 RL 步的利用率，与训练侧的 MFU（40% 上下）、decode 的 MFU（个位数）都不是一回事——**它才是要优化的数字**，而且它的理论上限本来就低（[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)：13% 上限的配置很常见），所以看它的绝对值意义不大，看**它与预期值的差**、以及**差拆到哪几项**才有意义。

verl 的 `perf/throughput`（token / 秒 / GPU）与 `perf/time_per_step` 是它的原料；`separate_async` 的 `_get_n_gpus_for_throughput` 把 standalone rollout 卡数也算进分母（否则会高估）。

### 2. 损失瀑布

从 100% 到实际值，8B 推理场景（64 卡、共置同步、810 秒）：

这里扣的是**全步 MFU 的百分点**，每项都除以同一个 810 s。生成 602 s = 吞吐部分 405.3 s + 长尾 196.4 s；4% 是吞吐部分的 MFU，不是整个生成段的 MFU（[《负载画像》第四章「秒的账」](/rl-step-ledger-flops-bytes-seconds.html#四秒的账为什么生成占四分之三)、[《系统形态》第二章「共置：时分复用」](/rl-system-topologies-colocate-disaggregate-async.html#二共置时分复用)）。长尾按近似空转计，避免把它的损失又算进 decode 一次。

| 项 | 全步 MFU 的变化 | 计算口径 | 能动什么 |
|---|---|---|---|
| 峰值起点 | 100% | 全部卡全程按峰值算 | — |
| decode 是 memory-bound | −48.0 个百分点 | `405.3 × (1 − 0.04) / 810` | 结构性，只能靠更大的 c / 更好的 kernel / MLA / FP8 缩短这段 |
| 长尾 | −24.2 个百分点 | `196 / 810`：几条序列占着 64 张卡，近似空转 | [《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)、[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)：`colocate_async` / `separate_async` / 部分 rollout |
| 前向与训练未达峰值 | −14.5 个百分点 | `[72 × (1 − 0.5) + 136 × (1 − 0.4)] / 810` | [《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)的调优 |
| 切换 + 同步 | 约 −0.1 个百分点 | [《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)、[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)的亚秒级开销；810 s 已取整，这里只记量级 | 几乎不值得优化 |
| 模型估算的上限 | ≈ 13% | `100 − 48.0 − 24.2 − 14.5 − 0.1 ≈ 13.2` | 再减实际运行的开销 |

Table: 8B 推理场景的 MFU 损失分解

再减：Python / 调度开销、TransferQueue 读写、reward 计算等待、验证（`test_freq`）、checkpoint 保存……实测常在 8–10%。

同一配置换 `separate_async`（42 : 22）：长尾等待项归零，用[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)的 618 s 墙钟重算，`6.80e18 / (64 × 989e12 × 618) ≈ 17%`。训练池还包含 MFU 50% 的前向，不能只拿训练段的 40% 当整池 MFU 来加权。**先砍长尾（一档形态），再看 decode 的 c（gpu_memory_utilization、FP8、TP），最后才是训练 MFU**——与预训练的优化顺序相反。

### 3. 三个容易高估的地方

- **只算训练池**：`separate_async` 下如果分母漏了 rollout 卡，MFU 会翻倍地好看。
- **只算有梯度的 token**：Agent RL 里八成 token 是环境的，它们的前向 + 反向 FLOP 是真实消耗（分子里要算），但"有效训练 token"只有两成——两个数字都要报。
- **忽略验证与保存**：`test_freq` 每 5 步一次的验证是一次完整的 rollout（在 rollout 池上，异步下会挤占生成）；`save_freq` 每 20 步一次的 checkpoint 32B 是 525 GB 的写入、几十秒到几分钟——它们进墙钟，不进分子。

## 五、RL 状态的 checkpoint

### 1. 训练状态之外

预训练的 checkpoint 是模型 + 优化器 + dataloader 位置 + RNG（random number generator，随机数生成器）。RL 系统多出的状态：

| 状态 | 在哪 | 存不存 | 不存的后果 |
|---|---|---|---|
| 训练状态（16N） | 训练器 | 存（引擎的 save_checkpoint） | — |
| dataloader 位置 | driver | 存 | 重复 / 跳过 prompt |
| RNG（采样种子、DP 的 shuffle） | driver / worker | 存 | 不可复现（第六章） |
| 样本缓冲里已完成未训练的样本 | TransferQueue | verl 的异步模式存（`global_step_<N>/transfer_queue`）；sync 模式没有遗留 | 丢弃：那些 rollout 白算（异步下可能是几千条） |
| 在飞的 prompt（pending / running） | TransferQueue 标签 + 推理引擎 | verl 的异步模式存 prompt 与标签、恢复时重发 | 这些 prompt 已从 dataloader 取出，不存就永远跳过；重发 = 用恢复后的权重从头生成，这些样本 staleness 归零 |
| 推理引擎里正在生成的请求 | vLLM 调度器 | 不存 | 同上 |
| 各实例的权重版本 | server | 随重启重同步 | — |
| 策略版本（每条样本的 `min_global_steps` / `max_global_steps`） | 样本元数据 | 随样本 | — |
| 沙箱状态（容器里的文件系统） | 沙箱集群 | 不存 | 在飞轨迹全部作废，重发从第一轮开始 |

Table: 训练状态之外

verl 的做法（`_save_checkpoint` / `_load_checkpoint` / `_reissue_inflight_prompts`）是**存训练状态、dataloader 位置和整个 TransferQueue，恢复时保留已完成的样本、重发在飞的 prompt**（两种异步模式都这样；sync 模式每步的样本当步用完，不存缓冲）。已完成的样本连版本标签一起回来，恢复后的 `global_steps` 就是存盘时那个值，staleness 照旧，不会因为重启多丢样本。不连续的只剩在飞的那部分：已经生成一半的回答作废，从头用恢复后的权重再生成，staleness 归零。在飞的里面长回答居多，所以重启后几步的样本长度和 staleness 分布仍会偏一下，看 reward 曲线时要知道断点在哪。

### 2. 频率与代价

| 模型 | 训练状态 | 写入（并行文件系统 10 GB/s） | 每 20 步一次的占比（步 900 s） |
|---|---|---|---|
| 8B | 128 GB | 13 s | 0.07% |
| 32B | 525 GB | 53 s | 0.3% |
| 671B | 10.7 TB | 18 min（!） | 6% —— 必须异步保存或降频 |

Table: 频率与代价

大模型的 checkpoint 要**异步**（先拷到 CPU pinned 内存、后台写盘，训练继续）——verl 的开关是 `actor.checkpoint.async_save`，默认关、目前只对 Megatron 有效；`save_lora_only` 让 LoRA 训练只存 adapter。异步保存与[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)的 offload、[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的 decoupled 快照三者都要 pinned 内存，要一起算。

### 3. 恢复语义

| 模式 | 恢复语义 |
|---|---|
| sync 模式 | 恢复 = 训练状态 + dataloader 位置 → 下一步重新 rollout 整批；无遗留 |
| colocate_async | 恢复 → 从 checkpoint 载入 TransferQueue，finished 的原样保留；_reissue_inflight_prompts 重发 pending / running，它们已有的部分轨迹清掉 |
| separate_async | 同上 + standalone 实例重新拉起、首次全量同步（on_init_end 的两个 update_weights） |
| Agent | 同上 + 沙箱：在飞轨迹的容器已回收，重发从头开始；tool.release 要在 abort 路径上也被调（否则泄漏，第九章） |

Table: 四种模式的恢复语义

## 六、确定性

### 1. 为什么 RL 对随机性敏感

预训练两次运行 loss 曲线的差是噪声级；RL 的 reward 曲线两次运行可以差出一个"结论"——因为样本是模型自己采的，一步的差异被下一步放大（采到不同的回答 → 不同的梯度 → 不同的下一批回答）。排障的前提是能复现：改一个配置，reward 变了，是配置的作用还是运气？没有确定性，这个问题要靠跑三五次取平均回答，每次几天。

### 2. 随机性的来源

| 来源 | 在哪 | 消除办法 | 代价 |
|---|---|---|---|
| 采样 | 推理引擎 | 固定 seed（每实例 replica_rank + seed） | 无 |
| batch 组成 / 完成顺序 | TransferQueue 按完成顺序收 | verl 的 trainer 只按完成顺序收，消不掉；回放存下来的轨迹可以绕开 | 回放时不再生成，只能查训练侧 |
| kernel 非确定性（atomics、split-K、reduce 顺序） | 训练器 + 推理引擎 | torch.use_deterministic_algorithms；确定性的 attention / GEMM 选择 | 训练变慢，幅度看模型和算子 |
| batch 不变性（同一序列在不同 batch 里算出不同 logits） | 推理引擎 | vLLM 的 batch-invariant kernel（官方文档列了验证过的模型，仍标 beta）；不覆盖的模型 max_num_seqs=1 | 后者吞吐掉一个量级 |
| MoE 路由的并列翻转 | 两侧 | 确定性 top-k + 上面两项 | — |
| 沙箱 / 环境 | 环境 | 固定测试顺序、禁网络、固定时钟 | 取决于环境 |
| Python 的 dict / set 顺序、多协程调度 | agent loop | 固定种子、有序数据结构 | — |

Table: 随机性的来源

> [!NOTE] Java 经验参照：固定种子不够
>
> 「想复现就把随机种子固定住」——这条经验在 Java 里基本够用：种子定了、并发关了，两次运行给出同一个结果。这里不够，上面那张表里固定种子只消掉了第一行。剩下的随机性来自两处 Java 没有的地方：一是 GPU kernel 的浮点归约顺序（atomics、split-K）本身不保证可重复，二是**同一条序列在不同 batch 里会算出不同的 logits**——于是「两次运行一致」要连 batch 的组成都固定下来，而 RL 的 batch 组成取决于哪些轨迹先写完。所以确定性在这里不是一个开关，而是一笔要付吞吐的交易（训练会变慢），而且「哪些轨迹先写完」这一项付了吞吐也固定不住，只能把轨迹存下来回放。

### 3. verl 的 `full_determinism`

verl 把确定性拆成几个引擎级开关，每个只管自己那一段：

```yaml title="verl 的确定性配置"
actor_rollout_ref.rollout.full_determinism: true    # 推理侧：每个请求固定 seed（replica_rank + seed）+ batch-invariant kernel
actor_rollout_ref.rollout.seed: 42
actor_rollout_ref.actor.fsdp_config.full_determinism: true    # 训练侧：确定性算法；FSDP / VeOmni / TorchTitan / AutoModel 引擎有，Megatron 引擎没接
actor_rollout_ref.ref.fsdp_config.full_determinism: true
reward.reward_model.rollout.full_determinism: true   # 生成式 RM 同理
# 模型不在 vLLM batch-invariance 覆盖内时：actor_rollout_ref.rollout.max_num_seqs: 1
```

**全开也不等于两次训练的 reward 曲线 bitwise 相同。**这些开关保证的是同一个请求采出同样的 token、同一个 batch 算出同样的梯度；而 trainer 从 TransferQueue 里按完成顺序取样本，哪几条先写完取决于每个请求的延迟，两次运行不一样，batch 的组成就不一样。`docs/advance/determinism.md` 写明：现在的 trainer 不保证端到端可复现，一定要整条曲线对齐，只能退回 verl v0.9.1 和它的旧 trainer。

绕开的办法是把样本固定住。`skip.rollout_tq` 把某几步取到的轨迹存盘，再跑时直接注入 TransferQueue，不再生成：

```yaml title="缓存并回放前 3 步的轨迹"
skip.rollout_tq.enable: true
skip.rollout_tq.dump_dir: /shared/rollout_cache
skip.rollout_tq.steps: [1, 2, 3]
skip.rollout_tq.action: cache     # 有这一步的缓存就回放，没有就正常生成并存下来
```

于是整条链拆成两半各自验证：生成那一半，用固定 prompt 单独比 token；训练那一半，回放同一批轨迹，比 `pg_loss`、`grad_norm`。代价是确定性 kernel 的吞吐损失、不被覆盖的模型要串行推理。所以它是**调试与回归测试的模式**，不是生产模式。具体步骤见[第七章第 3 节](#3-小配置确定性回归)。

**训推之间的对齐**是另一个开关：`actor.fsdp_config.batch_invariant: true` 让 actor 的前向用上 vLLM 那套 batch-invariant kernel，logprob 也按 vLLM 采样器的公式算（fp32 的 logits 除以温度，再做 fp32 的 `log_softmax`）。它的目标是训推 logprob 逐位相同，用 `training/rollout_logprobs_mismatch_count`（逐 token logprob 不相等的个数）检查。限制有三条：只支持 FSDP；要关掉 `use_fused_kernels`（默认是开的，不关会直接报错）；attention、归一化、MoE 这些算子还得按模型另外对齐，开了这个开关不等于计数归零。

### 4. 部分确定性

生产上不回放轨迹，只开固定采样种子 + 确定性训练算法也有价值：不能 bitwise 对齐，但能让两次运行的差异缩到"只来自 batch 组成"——足以区分"配置的作用"与"运气"的大部分情形。`rollout_probs_diff` 在确定性开启时应只剩纯精度差（它是概率差，不超过逐 token logprob 差的 $$10^{-3}$$ 量级），它同时是训推不一致的基线（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)；怎么测、怎么存见[第七章第 2 节](#2-训推一致性基线)）。

## 七、开训前的冒烟检查

第二到六章都是在纸上算的：配置、资源、MFU 预期、checkpoint 方案、要不要确定性。真正开训之前还缺一步：在真实的这套部署上，把后面排障要依赖的几件事各验一次。它们散在各章里（第九章故障④的「开训前就做一次」、第十章的「同步形态下先开着」、第六章的回归测试模式），合起来是五项检查，按依赖顺序做：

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
- 每一项不通过，都对应第九章故障表里的一类故障，在开训前就修掉。

### 1. 权重同步校验

同步日志里的「成功」只说明字节传完了，不说明名字映射覆盖了全部参数。漏掉的参数在推理侧保持原值，不报错，输出却是错的（第九章故障④）。[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html#4-权重之外的权重)列过最常漏的几样：量化 scale、MTP 草稿头、tied embedding。校验分三层，从便宜到贵：

**1、名字与字节数对账。**推理侧在 `load_weights` 里记下收到的每个参数名，和推理模型自己的 `named_parameters()` 比，差集就是映射漏掉的；收到的总字节数与桶数，和「推理侧全部参数的元素数 × 每元素字节」比。verl delta 同步里每个 flush 带的校验和（`verl/checkpoint_engine/delta_sync/encode.py` 的 `checksum`）是另一回事：发送端和接收端对同一块字节各算一次，查的是传输中损坏，查不出映射漏了谁；`sharded_nixl` 给每个切片带的哈希也是这个用途。

**2、第 0 步逐参数与快照比。**开训时训练器的权重和推理引擎从磁盘加载的是同一份 checkpoint，这给了一个已知的正确答案。slime v0.4.0 的 `--check-weight-update-equal` 就是这么做的：推理引擎加载完先存快照，再把参数改掉（`reset_tensors`），训练器做一次同步，最后逐个参数与快照比（`slime/ray/placement_group.py`、`train.py`）。漏掉的参数同步后还是改掉的值，一比就出来：

![开训前的权重同步比对：快照、改掉、同步、与快照比（示意）](/img/in-post/rl-config-weight-sync-check.svg)

**说明**：

- 只能在第 0 步做：第 1 步之后训练器的权重变了，没有现成的正确答案可比。
- verl v0.10.0 没有内置这一步，要自己在 rollout server 里加一个快照与比对的调用；做法与 slime 相同。
- 改掉的值要和原值明显不同（清零或随机），否则漏掉的参数碰巧还是原值，比对看不出来。

**3、固定 prompt 的 greedy 对比。**前两层查的是参数，这一层查行为：同步后让推理引擎对一组固定 prompt 做 greedy 生成，再把生成的序列送进训练器做一次前向，逐位置比训练器的 argmax 和推理侧选的 token。bf16 下两边的 logits 有精度差，个别位置不一致是正常的；大面积不一致、或输出乱码，就是第九章故障④那类静默错误（有参数在 sleep level 2 之后没被重写）。这一层要在每次改动同步路径（换引擎版本、开 FP8、开 sleep level 2）后重做。

### 2. 训推一致性基线

`training/rollout_probs_diff_{mean, max, std}` 是推理侧采样时的逐 token 概率和训练器重算的概率之差的绝对值（`verl/utils/debug/metrics.py` 的 `calculate_debug_metrics`，要求 rollout 返回 logprob，即 `calculate_log_probs: True`，默认就是）。同一个函数还给出原始 logprob 的差 `training/rollout_logprobs_diff_{mean, max}` 和不相等的个数 `training/rollout_logprobs_mismatch_count`：概率差会盖住低概率 token 上的偏差，logprob 差不会。它不为零：同一个 token，推理引擎和训练器的 kernel、batch 组成都不同。所以单看一个值说明不了什么，要有基线：

1. 用开训的同一套模型、引擎版本、精度（KV dtype、是否 FP8），先在**同步形态**跑几步，没有 staleness 干扰；
2. 记下每一步的 `rollout_probs_diff_mean` / `max`、`rollout_logprobs_diff_mean` / `max` 和 `rollout_actor_probs_pearson_corr`，连同引擎版本和精度配置一起存档；
3. 开训后的告警按「相对这条基线的阶跃」设，而不是一个固定阈值（第八章「必采指标」里 off-policy 一组的告警）。

换引擎版本、换精度、开关 batch-invariant kernel，基线都要重测：它刻画的是「这套配置下训推之间的正常差距」。

### 3. 小配置确定性回归

第六章的 `full_determinism` 和 `skip.rollout_tq` 是这一项的工具。做法：

1. 选一个小配置：同架构的小模型、几十条 prompt、几步，`trainer_mode: sync`，按第六章第 3 节打开 `full_determinism`；
2. 在改动前的代码上先跑一次，把这几步的轨迹存下来；再回放两次，逐步比 `pg_loss`、`grad_norm`、`old_log_prob` 相关的指标。两次回放应当相同；不同，说明确定性没开全（第六章「随机性的来源」表里还有一项没消掉），先记下差的量级当噪声线；
3. 在改动后的代码上再回放一次，和第 2 步比：相同，说明改动没有改变训练侧的数值；超出噪声线，看第一次出现差异的那一步和那个指标，它指向改动影响到的那一段（`old_log_prob`、advantage、更新）；
4. 改动碰到了生成或打分，回放查不出来，要单独比：同一组固定 prompt、同一份权重，改动前后各生成一次，token 逐个相同。

验证集的生成不走回放，比较时关掉或不看。

改动本来就该改数值（换 loss、换 advantage 估计）时，这一项只用来确认「差异从预期的那一段开始」。

### 4. 恢复演练

第五章的恢复语义是推出来的，要在这套部署上实际看一次。三个演练：

| 演练 | 怎么造 | 要确认的 |
|---|---|---|
| 杀一个 rollout 实例 | 删掉一个推理 server 的 Pod 或进程 | 作业是整体失败重启，还是该实例被重新拉起；拉起后是否先做首次全量同步、版本号追上，它上面的在飞 prompt 是否被重发 |
| 杀一个训练 rank | 杀掉一个训练 worker 进程 | 其余 rank 卡在 collective 上，要多久（`nccl_timeout`）才变成报错；作业是否按 `resume_mode: auto` 从最近的 checkpoint 接上 |
| 从 checkpoint 恢复 | 停掉作业再启动 | `global_steps` 接着上次；dataloader 不重复、不跳过 prompt；异步模式下日志里恢复的 prompt 组数与存盘时相符、在飞的 prompt 被重发；reward 与 staleness 在恢复点的波动像第九章故障⑩那样只有几步 |

Table: 开训前的三个恢复演练

**说明**：

- 第一行的结果取决于部署方式（Ray 的容错设置、Pod 的重启策略），这正是要演练的原因：出事前就知道是哪一种。
- 记下每个演练从故障到恢复训练的时间，它就是这套部署的恢复代价，和第五章 checkpoint 频率的账放在一起算。
- 断点要在面板上标出来，免得开训后有人把预期的断点当成新问题查。

### 5. 告警演练

第十章的四个信号要在出事时真的响。开训前人为造两种故障，看告警有没有、多久到：

1. **某个数据源的 reward 全零**：把一个沙箱池或验证服务指向一个不可用的地址。期望看到按源的 reward 告警，而不是只有总 reward 变低；也确认奖励服务返回的是错误码，不是合法的 0（第九章故障⑪）。
2. **某个实例版本落后**：让一个实例跳过一次 `update_weights`（比如在它的同步路径上注入一次失败）。期望看到每实例版本告警，并且第 1 节的同步校验能指出是哪一个实例。

每次演练记下从注入到告警送达值班人的时间。第十章「那十分钟」能不能做到，取决于这个时间加上看面板的时间；它是演练量出来的，不是事先定的。

### 6. 开训验收清单

| 检查 | 什么时候做 | 通过标准 | 不通过对应的故障 |
|---|---|---|---|
| 名字与字节数对账 | 每次改同步路径 | 差集为空，字节数相符 | ④ 静默错误 |
| 第 0 步与快照比 | 开训时 | 所有参数与快照相等 | ④ 静默错误 |
| 固定 prompt greedy 对比 | 改同步路径、换精度或 sleep 级别后 | 只有零星位置不一致 | ④ 静默错误、⑤ 训推差异 |
| 训推一致性基线 | 换引擎版本或精度后 | 基线已存档，告警按它设 | ⑤ 训推差异 |
| 确定性回归 | 每次改训练代码 | 改动前两次回放相同（或差在噪声线内），改动后的差异从预期的那一段开始 | 改动引入的数值变化 |
| 恢复演练 | 新部署、改容错配置后 | 三个演练都按预期恢复，断点已标注 | ⑨ 版本漂移、⑩ 恢复断点 |
| 告警演练 | 新部署、改面板或告警后 | 两种故障都触发告警，记下送达时间 | ⑨ 版本漂移、⑪ 某源 reward 全零 |

Table: 开训验收清单

## 八、可观测

### 1. 必采指标

按前面各篇的顺序，一篇一组；括号里是 verl 现成的名字，没有的要自己加：

- **[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html) · 三段时间与吞吐**
  - timing_s/{gen, reward, old_log_prob, ref, adv, update_actor, update_weights, save_checkpoint, testing}
  - perf/total_num_tokens · perf/time_per_step · perf/throughput（含全部 GPU 的分母）· 全步 MFU（自算）
  - response_length/{mean, max, min, clip_ratio}（打满 L_max 的比例）· prompt_length/*
  - → 告警：response_length/mean 单步涨 > 20%；clip_ratio > 0.2（大量打满：L_max 设小了或模型在刷长度）
- **[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html) · 同步**
  - timing_s/update_weights · 传输字节 · 每实例 global_steps（版本）· delta 的 changed_ratio 与校验失败数
  - 每次同步中断的请求数与已生成 token 数（自加）
  - → 告警：任一实例版本落后 ≥ 1；同步耗时 > 步时间 10%
- **[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html) · 形态与配比**
  - 训练池等样本的比例 = timing_s/gen ÷ perf/time_per_step（异步模式下 gen 段就是在等缓冲）· rollout 池的空闲 = 每实例在飞请求数低于并发上限的时间占比（自算）
  - 每个 rollout 实例的在飞请求数 · 每实例 token/s
  - → 告警：一侧空闲 > 30% 持续 10 步 → 配比漂了
- **[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) · 显存**
  - 每卡 memory_allocated / reserved 在 "Before resume weights / After update_weights / After resume kv_cache" 三点
  - vLLM 的 kv_cache_usage_perc · num_preemptions（KV 池不够时的抢占；要先设 `rollout.disable_log_stats=False`，默认不出这些指标）
  - → 告警：reserved − allocated 持续增长（碎片）；preemption > 0
- **[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html) · off-policy**
  - training/off_policy/evicted_samples · evicted_samples_staleness/{mean, max} · trajectory_staleness/{mean, max} · trajectory_spans/{mean, max}（一条轨迹跨了几版权重）· staleness 直方图（自加）
  - training/rollout_probs_diff_{mean, max, std}（概率差，范围 0–1）· training/rollout_logprobs_diff_{mean, max}（逐 token logprob 差）· rollout_logprobs_mismatch_count
  - actor/pg_clipfrac · actor/ppo_kl · rollout_correction 的 IS 权重统计与 mask 比例
  - 被训练样本长度 vs 生成样本长度（自加）· 被淘汰组的长度分布（自加）· training/filter_groups/evicted_samples（DAPO 过滤）· training/rollout_failure/evicted_samples（失败组）
  - 随每条轨迹存：每段的生成版本 · 推理侧逐 token logprob · 完成时间 · 进缓冲时间 · 被训练版本 · 淘汰原因（若有）
  - → 告警：rollout_probs_diff_max 相对同步基线阶跃上升；rollout_logprobs_diff_max 出现 > 1 的尖峰（MoE 路由翻转）；staleness mean 超阈值一半；clipfrac 比基线翻倍
- **[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html) · 环境**
  - 每轮环境耗时分布（p50 / p99）· 轨迹轮数分布 · 沙箱队列深度 · 容器启动时间 · 执行超时率 · 失败率 · 活跃容器数 vs 上限
  - 按数据源分组的 reward（自加，最重要的一个）· reward 为 0 的比例按源
  - 前缀缓存命中率（vllm:prefix_cache_hits / queries）
  - → 告警：某源 reward 全零；活跃容器接近上限；超时率 > 5%
- **MoE（[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)、[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）**
  - rollout/moe/{max_vio, avg_vio}/{max, avg} 与逐层（专家负载不均：max_vio = 最忙专家的负载 / 均值 − 1）· routed_expert_assignments
  - → 告警：max_vio/max > 2（一个专家的负载是均值三倍）

### 2. 哪些数事后补不上

[第十章](#十reward-变平台的十分钟排查)的四个信号缺任何一条，那十分钟就变成一个小时；但这句话对不同的指标并不同样成立。下表按**能不能事后补**把要看的数分成两类：

| 要看的数 | 谁产生 | 在哪一侧 | 能不能事后补 | 不采的后果 |
|---|---|---|---|---|
| 三段时间（`timing_s/gen`、`old_log_prob`、`update_actor`） | driver 的计时器 | driver | 能，加上就有 | 全步 MFU 拆不出损失在哪一项 |
| 全步 MFU | driver 按总 FLOP ÷（卡数 × 峰值 × 墙钟）算 | driver | 能 | 只能看绝对值，看不出与预期的差 |
| **每条样本的生成版本号** | 推理 server 的 `global_steps`，随样本走 | 产生在推理 server，必须存进样本 | **不能**——那一刻没记就永远没有 | staleness 算不出来，四个原因的第一个直接变成不可观测 |
| **采样时的逐 token logprob** | 推理引擎算 logits 时顺手得到 | 产生在推理 server，必须存进样本 | **不能** | `rollout_probs_diff` 无从计算，训推不一致无法判断（故障 ⑤） |
| **staleness 分布** | trainer 的 `_compute_metrics`（均值 / 最大 / 最小），要样本的生成版本号在 | driver | 样本带着生成版本号就能算 | 异步的第一类原因看不见 |
| **reward 的数据源标签** | 数据侧打上，奖励服务带回 | 产生在数据侧 | **不能**——标签要在数据进来时就打 | 某个沙箱池挂了看不出，只看到总 reward 变平（故障 ⑪） |
| 每个实例当前的 `global_steps` | 推理 server 自己暴露 | 推理 server | 当前值能，历史趋势不能 | 版本漂移发现得晚（故障 ⑨） |
| 三类淘汰计数 | `ReplayBuffer` 分别累加 | driver | 能 | 分不清有效 batch 变小是谁筛的（故障 ⑫） |
| 活跃沙箱容器数与租约年龄 | 沙箱服务或平台 | CPU 集群 | 能 | 沙箱泄漏要等到集群耗尽才发现（故障 ⑥） |
| 每实例 token/s 与 `response_length` 的 p50 / p99 | 推理 server | 推理 server | 能 | 长尾突增分不清是模型变了还是某台机器慢（故障 ⑬） |
| `reserved` 与 `allocated` 显存 | 各 worker | 训练与推理 worker | 能 | 碎片累积型 OOM 事前没有预警（故障 ⑭） |

Table: 要看的十一个数：谁产生、在哪一侧、能不能事后补、不采的后果

**结论**：

1. **只有三样东西事后补不上**：样本的生成版本号、采样时的 logprob、reward 的数据源标签。它们的共同点是都只在产生的那一刻存在，而且都必须**存进数据结构**（样本里、数据集里），不是加一个计时器就能有的。
2. **它们对应那十分钟里四个原因中的三个**：staleness、训推不一致、沙箱池故障；第四个（同步漏了）看每个实例的 `global_steps`，要开训前就按时间记下来。所以「开训前采集」这件事不是运维阶段的清单，是数据结构设计：样本结构里少一个字段，排障路径就少一条。
3. **其余几行只要面板上有就行**，它们对应的是[第九章故障表](#1-故障表)里 ⑥ ⑨ ⑫ ⑬ ⑭ 那几类**单调变化型**故障——看趋势而不是看阈值，所以补上就能用，不需要重跑。

### 3. 面板

verl 有两条现成路径：`trainer.logger` 加 `rl_insight` 并设 `RL_INSIGHT_SERVER_URL`，得到统一的 Grafana 面板（训练指标、RL 状态轨迹；再设 `rollout.disable_log_stats=False` 和 `transfer_queue.metrics.enabled=True`，才有推理引擎与 TransferQueue 的指标）；或者按 `docs/advance/grafana_prometheus.md` 自己接 Prometheus——vLLM 与 SGLang 本来就暴露 Prometheus 指标（`/metrics`，同样要先设 `disable_log_stats=False`），加上 verl 的训练指标与沙箱平台的指标，三个来源进一个面板。**面板的组织按[第十章](#十reward-变平台的十分钟排查)的四个信号**：一屏能同时看到 reward 按源、每实例版本、probs_diff、staleness + 长度 + 同步耗时——那十分钟就是看这一屏。

### 4. 日志与 trace

指标之外，三样东西在排障时不可替代：

- **rollout trace**（`docs/advance/rollout_trace.rst`）：每条轨迹的每一轮——请求、响应、工具调用、耗时——落成可检索的记录（`rollout.trace.backend` 可选 weave / mlflow / trackio）。reward 异常时抽几条看轨迹，比任何聚合指标都快。
- **`log_gpu_memory_usage`** 打开（`VERL_LOGGING_LEVEL=DEBUG`）：切换路径上每个点的显存。
- **Ray timeline**（`ray_kwargs.timeline_json_file`）与 torch profiler（`global_profiler.steps`）：一步的时间线对到函数——[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html)的实践建议。

## 九、常见故障

### 1. 故障表

只列 RL 系统特有的；预训练与推理服务各自的故障在各自的系列。

| 故障 | 信号 | 原因 | 排查 / 处理 |
|---|---|---|---|
| ① 跨引擎 NCCL hang | 一步卡在 update_weights 或 update_actor<br/>GPU 利用率 100% 但无进展<br/>nccl_timeout（默认 600 s）后报错 | 训练器的进程组、推理引擎的 TP 组、同步用的临时组在同一批卡上<br/>某个 rank 没进入 collective（异常退出、abort 时机不对）<br/>异步下推理引擎正在 decode 时收到广播 | py-spy dump 每个 worker 看卡在哪个 collective<br/>NCCL_DEBUG=INFO<br/>确认 abort_replicas 在 build_process_group 之前<br/>分离形态用 nixl 避免建组 |
| ② 同步中途 OOM | update_weights 期间 OOM，训练与生成单独都不 OOM | 峰值 = 训练器 fp32 分片 + 推理权重区域 + 2 bucket + 一个完整参数（MoE 专家堆叠几 GB）+ caching allocator 保留段；expandable_segments 没关 | 缩 bucket<br/>确认 empty_cache 与 set_expandable_segments(False) 在 resume 之前<br/>layered_summon=True（逐层 gather）<br/>MoE 大张量走 split_weight_chunks |
| ③ 第 N 步才 OOM | 前几十步正常，回答变长后 OOM | dynamic bsz 的 token 上限没随长度调<br/>KV 池碎片<br/>激活峰值随最长序列涨 | ppo_max_token_len_per_gpu 留余量<br/>L_max 设硬上限<br/>response_length/max 告警 |
| ④ sleep / wake 后静默错误 | reward 骤降到随机水平但无报错；greedy 输出乱码 | level 2 丢掉了全部模型参数，同步漏写的那几个就是坏的：量化 scale 漏传、MTP 草稿权重没有跟着同步、tied embedding 只更新一处；醒后没重置 prefix cache，命中旧权重算出的 KV | 同步后用固定 prompt greedy 生成与训练器前向 argmax 对比；第 0 步逐参数与快照比（第七章第 1 节） |
| ⑤ 训推差异 → NaN / reward 崩塌 | rollout_probs_diff_max 尖峰 → 几步后 pg_loss NaN 或 reward 掉到 0 | FP8 推理 + bf16 训练<br/>MoE 路由翻转<br/>采样 logprob 取错（温度前 / 后）<br/>chat template 不一致（Agent） | 开 TIS / MIS<br/>MoE 开 router replay<br/>核对 logprob 定义<br/>token 连续性检查（[《Agentic rollout》](/agentic-rollout-what-changes-on-the-gpu-side.html)） |
| ⑥ 沙箱泄漏 | 活跃容器数单调上升<br/>CPU 集群逐渐耗尽<br/>新轨迹排队 | abort / 超时 / 异常路径没调 tool.release<br/>容器的子进程未回收<br/>镜像层堆积 | release 放 finally<br/>沙箱服务侧按轨迹 id 做租约（TTL）<br/>定期 GC 孤儿容器 |
| ⑦ Ray 对象存储溢出 / spill | driver 内存涨<br/>日志 "object store is full"<br/>步时间逐渐变长 | 自定义代码把整批 DataProto 拉回 driver<br/>validation 的大 batch<br/>日志里存了整批 generations | 样本留在 TransferQueue，driver 只传 key<br/>rollout_data_dir 分步落盘<br/>val batch 分块 |
| ⑧ 缓冲永远填不满 | gen 段一直等<br/>缓冲深度不涨<br/>无报错 | 某些 prompt 卡在 running（一条 session 死在环境里）→ 组不终态<br/>DAPO 过滤淘汰过多、补发跟不上<br/>agent loop worker 协程数不够 | 轨迹级超时<br/>看 TransferQueue 里 running 状态的年龄<br/>filter_groups/evicted_samples<br/>加 agent.num_workers |
| ⑨ 实例版本漂移 | 某实例 global_steps 落后；该实例的样本 probs_diff 偏大 | 同步对该实例超时 / 失败但版本号推进了；弹性扩容的新实例没走首次全量同步 | 每实例版本告警；同步失败必须回滚版本号或强制重同步 |
| ⑩ 重启后 reward 断点 | 恢复后几步 reward 跳变、staleness 下降 | _reissue_inflight_prompts 重发在飞的 prompt → 这部分样本从头用恢复后的权重生成；checkpoint 里没有 transfer_queue 目录时缓冲也是空的，全是 fresh 样本 | 前者是预期行为，标注即可；缓冲为空就查 checkpoint 是不是 sync 模式或旧版本存的 |
| ⑪ reward 全零（某源） | 按源分组的 reward 某一源掉到 0，其他正常 | 该源的沙箱池 / 验证服务挂了<br/>镜像拉取失败<br/>某工具的 API 配额用尽 | 源级告警；reward 服务返回错误码而不是 0（0 是合法 reward，不能当错误用） |
| ⑫ DAPO 过滤饥饿 | filter_groups/evicted_samples 每步单调上升<br/>有效 batch 变小<br/>生成负担涨 | 模型变强、全对率升 | 调过滤阈值<br/>课程（换更难的数据）<br/>把过滤比例做成指标 |
| ⑬ 长尾突增 | timing_s/gen 单步翻倍；response_length/max 打满 | 模型学到"越长越好"<br/>某实例慢（网卡 / 降频）<br/>L_max 太大 | clip_ratio 告警<br/>每实例 token/s<br/>部分 rollout |
| ⑭ 显存碎片累积 | reserved 涨、allocated 不涨；几十步后 OOM | 两个 allocator 交替；expandable_segments 开关时机错 | 步末 empty_cache；核对开关顺序（[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)） |

Table: RL 系统特有的故障：信号、原因与排查

> [!NOTE] Java 经验参照：集合通信挂住不是死锁，但更难看
>
> 故障 ① 的形状很像死锁：两个参与方各等对方，整体静默停住。但 Java 的死锁有工具兜着——`jstack` 一打就能看到两个线程各持一把锁等对方，JVM 甚至会在输出里直接写 "Found one Java-level deadlock"，因为锁的持有者和等待者都登记在运行时里。集合通信没有这样的登记：它要求组里每个 rank 都到场，而「谁没到」这件事没有任何一方知道——`py-spy` 打出来的是每个 rank 各自停在哪个 collective 上，看不出谁在等谁。所以这一类故障的排查方式是**对账**（比较各 rank 分别进到了哪一次 collective，找出那个根本没进来的），而不是读栈；而且要先靠 `nccl_timeout` 把静默挂住变成一个报错，否则连「出事了」都是靠步时间不动看出来的。

### 2. 排查的一般顺序

- **1**：先看是不是"数据的问题"：reward 按源 · 长度分布 · DAPO 过滤与失败组的计数 —— 它们不需要读代码
- **2**：再看是不是"版本的问题"：每实例 global_steps · 同步耗时 / 失败 · probs_diff 的阶跃
- **3**：再看是不是"异步的问题"：staleness 分布 · clipfrac · 被 drop 的长度
- **4**：最后才是"实现的问题"：py-spy · NCCL 日志 · 显存日志 · rollout trace 抽样

前三步都是看面板，各两分钟；第四步才要登机器。这个顺序反过来（先 py-spy）是最常见的浪费时间的方式。

### 3. 同步换成异步后 reward 变缓

staleness、训推不一致、缓冲淘汰三处偏离各自的机制在[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)里。同步 → 异步（$$k \le 2$$）后 reward 斜率变缓，按下面的顺序看信号：

{: .async-rl-table #async-rl-diagnostic}
| 顺序 | 信号 | 判读与处理 |
|---|---|---|
| 第一步：不一致有没有变？<br/>与异步无关的基线 | `training/rollout_probs_diff_{mean,max}`<br/>同时检查 `rollout_probs_diff_valid = 1` | 这是概率差，不是 logprob 差。先做同权重对照；若比同步基线高，检查是否同时换了 FP8 / 引擎版本 / MoE 路由。 |
| ^^ | `training/rollout_logprobs_diff_{mean,max}`<br/>序列级 $$\sum\lvert\Delta\log\pi\rvert$$ 的分布（另记） | 看长回答的累计差；MoE 看专家命中一致率。确认同权重下不一致涨了，先统一精度、确定性或开 TIS / MIS，再看异步。 |
| 第二步：staleness 的分布与偏置 | `trajectory_staleness/{mean,max}`（训练样本）<br/>训练样本的 staleness 直方图（另记）<br/>`evicted_samples_staleness/{mean,max}`（仅过期淘汰组，按[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的换算口径） | 训练样本均值 > 2 或最大 > 阈值一半，可先作告警线，具体阈值要用本任务验证。查生成用时、缓冲等待和参数漂移；不要把淘汰组的统计当成训练样本的分布，也不能据此断定同步频率 k 太大。 |
| ^^ | 被 drop 的组数<br/>被 drop 组的平均长度 vs 全体 | 前者高且后者长：drop 在筛长回答，换 `wait` 或放宽阈值。 |
| ^^ | 被训练样本的长度分布 vs 生成侧的长度分布 | 两者分离：缓冲在偏置数据，查 drop 或超时。 |
| ^^ | PPO clip 触发比例<br/>ρ 的分布 | 比同步基线高一倍以上：有效梯度可能在减少；先排除不一致，再结合版本差确认是不是 staleness。 |
| 第三步：淘汰规则 | `filter_groups/evicted_samples`<br/>`rollout_failure/evicted_samples` | 随训练上升：过滤损耗、生成负担在涨。补发跟得上时训练 batch 不一定缩小。 |
| ^^ | 缓冲深度（终态组数）<br/>`timing_s/gen` 占步时间的比例 | 深度接近 0 且 `timing_s/gen` 占比高：生成跟不上，训练器在等；深度过大：检查等待时间与 staleness 是否同涨。 |
| ^^ | `require_batches` / 取样顺序 | 看流式下先短后长的周期性。 |
| 第四步：同步本身 | `update_weights` 耗时<br/>每实例的 `global_steps` | 某实例版本落后：同步漏了；耗时占比 > 10%：考虑增量 / 多源。 |
| ^^ | 续接的重 prefill token 数 | 同步过频时重 prefill 开销会上升。 |

Table: 诊断表：同步 → 异步后 reward 变缓

**没有第一步的基线，后面都没法比**：`rollout_probs_diff` 在同步形态下就要开着。

{: .async-rl-table}
| 模式 | 最像的原因 | 确认方式 |
|---|---|---|
| reward 斜率缓、clip 比例翻倍、staleness 均值 3+ | staleness | 缩短生成 / 缓冲等待，或用 `wait` 控制过期；固定其它条件对照 reward 斜率，不要把 k 减半：版本号每 k 个 mini-batch 才加一，k 减半，同样的生成用时会跨更多版本 |
| reward 斜率缓、`rollout_logprobs_diff_max` 出现 > 1 的尖峰、MoE | 不一致（路由翻转） | 同权重的同步形态下复现同样的尖峰，结合专家命中一致率确认；再对照 MIS 屏蔽前后效果。`probs_diff_max` 是概率差，不会 > 1 |
| reward 斜率缓、训练样本平均长度比生成短 30% | drop 偏置 | 换 wait，长度分布应对齐（训练器会变慢——那是收益的一部分还回去） |

Table: 三个典型模式

## 十、reward 变平台的十分钟排查

### 1. 四个信号，最便宜的先看

回到开头的告警：reward 曲线变平台，步时间没变，没有报错。第八章的信号和第九章的故障表合起来，按"最便宜的先看"排成下表：

| 看什么 | 两分钟内能确认的 | 若是，做什么 |
|---|---|---|
| ① reward 按数据源 / 任务池分组的曲线 | 某一个池整体掉到 0，其余正常 → 沙箱池 / 验证服务故障的嫌疑最大 | 隔离该池（数据过滤），补沙箱；必要时把已训的几步回滚到 checkpoint |
| ② 每个推理实例的 `global_steps`（版本号） | 有实例落后于应到达的同步版本 → 同步漏了 | 对该实例强制全量同步；查 `update_weights` 超时日志 |
| ③ `rollout_probs_diff_mean` / `rollout_probs_diff_max` | 阶跃上升，且与 ② 同时 → 先查版本<br/>与 ② 无关 → 查引擎 / 精度变化，也查参数是否漏传 | 前者同 ②；后者查最近的镜像 / 配置变更与同步校验，开 TIS / MIS |
| ④ `trajectory_staleness` 的均值 / 最大（直方图自加）<br/>过期淘汰样本的 staleness 均值<br/>回答长度 p50 / p99<br/>`update_weights` 耗时 | 长度涨、同步耗时涨、整体 staleness 均值 > 阈值一半 → 样本变旧<br/>淘汰样本均值只统计 `drop` 策略下因过期而淘汰的样本，不能当整体均值 | 缩短生成和缓冲等待、换 `wait`、加 rollout 卡 |

Table: 那十分钟：四个原因、四个信号、四个动作

③ 的完整指标名是 `training/rollout_probs_diff_mean` / `training/rollout_probs_diff_max`；④ 的 `trajectory_staleness` 在 `training/off_policy/` 下，过期淘汰样本均值是 `training/off_policy/evicted_samples_staleness/mean`。

② 要和该实例应到达的同步版本比，不是直接和仍在更新的训练器比。版本号正常也不能证明参数完整：第九章故障④的静默错误还要靠同步校验或固定 prompt 对比排除。④ 的整体分布与淘汰样本指标也要分开看，`wait` 不会产生过期淘汰指标；口径见 verl v0.10.0 的 [`ReplayBuffer._evict_terminal_groups` 与 `ReplayBufferAsync._stale_terminal_keys`](https://github.com/verl-project/verl/blob/v0.10.0/verl/trainer/ppo/v1/replay_buffer.py)。

四条都要在**开训前**接进面板：

1. ① 需要 reward 带数据源标签、按源聚合；
2. ② 需要每个实例暴露版本号；
3. ③ 需要在同步形态下就开着 `rollout_probs_diff`，存下基线（[第七章第 2 节](#2-训推一致性基线)）；
4. ④ 需要 staleness 与长度分布逐步记录。

缺任何一条，那十分钟就变成一个小时。接好之后还要演练一次，确认告警真的会响（[第七章第 5 节](#5-告警演练)）。

从同步换成异步之后 reward 变缓，有一张专门的诊断表，在[第九章「同步换成异步后 reward 变缓」](#3-同步换成异步后-reward-变缓)。

### 2. 决策树与各分支的动作

```mermaid
%%{init: {"flowchart": {"curve": "linear", "rankSpacing": 24, "nodeSpacing": 24, "wrappingWidth": 380}}}%%
%% 图：reward 变平台的十分钟诊断流程
flowchart TB
    A["<b>告警：reward 平台</b><br/>步时间不变，无报错"] --> R{"看 reward 按源<br/>某源 → 0，其余正常？"}
    R -->|是| RF["<b>① ⑪ 沙箱池 / 验证服务</b><br/>隔离该源、补池，必要时回滚 checkpoint"]
    R -->|否| V{"看每实例版本<br/>有实例落后于同步目标？"}
    V -->|是| VF["<b>② ⑨ 同步漏了</b><br/>查 update_weights 日志，强制全量重同步"]
    V -->|否| P{"看 probs_diff<br/>阶跃上升？"}
    P -->|是| PF["<b>③ ⑤ 训推不一致</b><br/>查引擎 / 精度变更与同步漏参，开 TIS / MIS"]
    P -->|否| S{"看 staleness / 长度 / 同步耗时<br/>三者都涨？"}
    S -->|是| SF["<b>④ staleness</b><br/>缩短生成和缓冲等待，换 wait，配比往 rollout 侧挪"]
    S -->|否| N["<b>⑤ 未命中这四类常见系统故障</b><br/>转查算法 / 数据 / 学习率 / 课程"]
    RF ~~~ VF ~~~ PF ~~~ SF
```

每个分支的动作（⑪、⑨、⑤ 对应第九章故障表）：

1. **沙箱池 / 验证服务**：查该源的环境错误率与容器数。隔离该源、补池，必要时回滚到平台前的 checkpoint。
2. **同步漏了**：查该实例 `update_weights` 日志——超时？校验失败？强制全量重同步，该实例的样本按 staleness 处理。
3. **训推不一致**：最近改了引擎版本 / 精度 / 模型（MoE？）？也查权重同步是否漏参数，不只看版本号。开 TIS / MIS；若同时是 Agent，检查 template / token 连续性。
4. **staleness**：长度涨、同步耗时涨、staleness 均值升时，先缩短生成和缓冲等待，或换 `wait`；配比往 rollout 侧挪。`parameter_sync_step` 不要减半：版本号推进得更快，同样的生成用时会跨更多版本。看被 `drop` 的长度分布，确认偏置。
5. **都不是**：交给算法同事继续查算法 / 数据 / 学习率 / 课程，附上以上四项都正常的截图。它们只说明没命中这四类故障，不能排除第九章故障④那种版本号正常、参数却不完整的静默错误；怀疑同步时，补做参数校验或固定 prompt 对比。

"都不是"这一枝很重要：**十分钟先把排查范围缩小**。四项信号正常的截图比猜测有用，但不是"系统没有问题"的证明。

## 十一、本文小结

开训前：

1. 配置按六步推：账 → 形态与配比 → 训练侧并行 → 推理侧并行 → 同步后端 → 异步参数。配比算完要用每侧自己的卡数重算两侧时间，算出的训练卡数还要用显存再校验（[第二章](#二配置的推导顺序)）。
2. 形态和配比定了，向平台申请的是一组异质资源加几个服务：训练池、rollout 池、沙箱 CPU 池、跨池的同步网络，而且要作为一个 gang 同时起（[第三章](#三引擎对平台的要求)）。
3. 全步 MFU 的分母是全部 GPU。8B 共置同步的场景模型上限约 13%，实测常在 8–10%；优化顺序是先砍长尾，再看 decode 的并发，最后才是训练 MFU（[第四章](#四全步-mfu)）。
4. RL 的 checkpoint 要考虑缓冲、在飞 prompt、版本和沙箱。verl 的异步模式连缓冲一起存、只重发在飞，重启后的断点只来自重发的那部分；671B 的训练状态写一次 18 分钟，必须异步保存（[第五章](#五rl-状态的-checkpoint)）。
5. `full_determinism` 固定单个请求的采样和训练侧的算子，固定不住样本到达的顺序，所以两次完整训练的曲线对不齐；要对齐就回放同一批轨迹、只比训练侧。训练会变慢，是调试与回归测试的模式，不是生产模式（[第六章](#六确定性)）。
6. 开训前在真实部署上做五项冒烟检查：权重同步校验（名字与字节对账、第 0 步与快照比、固定 prompt greedy 对比）、训推一致性基线、小配置确定性回归、恢复演练、告警演练；告警送达要多久由演练量出来（[第七章](#七开训前的冒烟检查)）。

开训后：

1. 只有三样数事后补不上：样本的生成版本号、采样时的 logprob、reward 的数据源标签。它们要存进样本和数据集，是数据结构设计，不是加一个计时器（[第八章](#八可观测)）。
2. 故障表只列 RL 特有的十四类；排查顺序是数据 → 版本 → 异步 → 实现，前三步看面板，第四步才登机器（[第九章](#九常见故障)）。
3. reward 变平台时按 reward 按源 → 每实例版本 → `rollout_probs_diff` → staleness、长度与同步耗时的顺序看；四项都正常只说明没命中这四类故障，不能证明系统没问题（[第十章](#十reward-变平台的十分钟排查)）。

## 十二、自测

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

4. 全步 MFU 瀑布怎么做？上限 13% 到实测 8% 之间的差通常拆成哪几项？

   <details markdown="1"><summary>答案</summary>

   从 100% 逐项减到模型上限 13%：decode 是 memory-bound（−48.0 个百分点）、长尾（−24.2）、前向与训练未达峰值（−14.5）、切换与同步（−0.1）。13% 到 8% 之间是模型没有算进去的运行开销：Python 与调度、TransferQueue 读写、等 reward、验证、保存 checkpoint。每项用 `marked_timer` 的阶段时间与推理引擎指标算出来。

   </details>

5. 验证权重同步没漏参数，最便宜的做法是什么？为什么不能只看“同步成功”的日志？

   <details markdown="1"><summary>答案</summary>

   最便宜的是名字与字节数对账：推理侧记下 `load_weights` 收到的参数名，与自己的 `named_parameters()` 求差集，收到的字节数与「全部参数元素数 × 每元素字节」比。更彻底的是在第 0 步逐参数与快照比：推理引擎加载完存快照、把参数改掉、训练器同步一次、再与快照比，漏掉的参数还是改掉的值（slime 的 `--check-weight-update-equal`）。日志的“成功”只说字节传完了，不说映射表覆盖了全部参数；verl delta 同步每个 flush 的校验和查的也只是传输损坏。新加的层（量化 scale、MTP 头、tied embedding）常被映射漏掉而没有任何报错。

   </details>

6. 开训前的告警演练里，人为让一个沙箱池全部失败，面板上只看到总 reward 下降，没有按源的告警。说明缺了什么？还要顺带确认奖励服务的哪个行为？

   <details markdown="1"><summary>答案</summary>

   缺 reward 的数据源标签和按源聚合的告警：标签要在数据进来时就打，事后补不上。还要确认奖励服务在沙箱失败时返回错误码，而不是返回 0：0 是合法的 reward，混进去就分不出是模型答错还是环境挂了。

   </details>

[^q0]: 靠开训前就采集好的信号，每个嫌疑一个决定性指标。**staleness 涨了**：每个 mini-batch 的 staleness 分布与 `drop` / `wait` 比例——分布右移、被丢样本偏长 → 是它，检查 rollout 池是否变慢。**训推不一致**：`rollout_probs_diff` 的均值与最大值——在同步形态下就开着作基线，跳升说明推理引擎版本、量化、MoE 路由出了变化。**沙箱池挂了**：按 reward 来源（规则 / 沙箱 / 生成式 RM）分开的 reward 分布与失败率、沙箱执行的成功 / 超时 / 错误计数——reward 全零而 loss 正常、`response_length` 正常，是环境侧；步时间没变是因为 GPU 照常跑。**权重同步漏了**：每个实例的 `global_steps` 有没有落后；版本号正常但参数不全的，靠参数名差集和第 0 步的快照对比查，`rollout_probs_diff` 会持续偏大。这些校验和 probs_diff 的基线都要在开训前跑通（[第七章](#七开训前的冒烟检查)）。**十分钟决策树**：先看 reward 按来源拆分 → 某源全零走环境路径；再看每实例版本 → 落后就强制重新同步；再看 `rollout_probs_diff` → 跳升走不一致 / 同步校验；再看 staleness 分布与淘汰比例 → 走异步配置；四项都正常，只说明没命中这四类故障，再转查算法与数据。详见[第八章](#八可观测)、[第九章](#九常见故障)、[第十章](#十reward-变平台的十分钟排查)。
