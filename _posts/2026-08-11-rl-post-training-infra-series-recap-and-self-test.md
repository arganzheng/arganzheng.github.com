---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（14）：系列总结与通关自测"
subtitle: "RL Post-Training Infrastructure: Series Recap and Final Self-Test"
tags: [RL, verl, vLLM, Megatron, Distributed Training, AI, AI-Infra]
catalog: true
date: 2026-08-11 20:00:00
updated: 2026-12-29
---

> **更新 @2026-12-29**：全系列以 verl v0.10.0、vLLM v0.35.0 为准，都发布于本文日期之后。结论有变的是三处：权重同步多了分片直写，端到端的 bitwise 复现不再可行，异步恢复时已完成的样本会保留。

[《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html)先讲 Actor 与组预留。RL 主线回答了一个问题：**一个 RL 后训练任务同时是一个推理服务和一个训练任务，这两样东西怎样共享一组 GPU，而不让任何一方在等另一方**。前四篇讲一步怎么跑，和选哪种形态无关：[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html)把一步 RL 拆成三个作业加两次同步、指出两道墙在哪、谁等谁，[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)讲谁指挥这三个作业、样本和权重走哪条路，[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)讲样本怎样从推理引擎进训练器（同步 ①），[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)讲新权重怎样从训练器回推理引擎（同步 ②）。中间四篇讲把这一步放到卡上：[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)先算清 FLOP / 字节 / 秒三本账，[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)把共置、分离、异步放在同一张账上比较时间模型、长尾与配比，[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)讲只有共置才有的显存换手，[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)讲只有异步才有的样本过期。接着两篇是负载变了，生成作业里多了环境：[《Agentic rollout》](/agentic-rollout-what-changes-on-the-gpu-side.html)看 GPU 侧，[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)看环境侧。最后两篇落地：[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html)让一步在 verl 的函数与进程上走一整圈，[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)把前面各篇变成配置推导、指标面板与故障表。RL 主线反复回到同一个场景算账：Llama-3-8B、$$B = 512$$、$$G = 16$$、$$\bar L = 8\text{K}$$、64 × H100，一步 810 秒、全步 MFU 13%。

本文不讲新内容，做三件事：把各篇压成一张表并逐篇回顾，把贯穿各篇的几条线拎出来，然后给一套三段式的通关自测——判断与计算、跨篇综合、面试题。各篇末尾的自测检验的是"这一篇读懂了没有"，这里检验的是"各篇能不能连起来用"。

> **读完这个系列，你应该能回答哪些问题？[^q0] 哪些数字与结论必须能脱口而出？[^q1] 怎么判断自己是"读过"还是"掌握"了？[^q2]**

下图是整个系列，从 Ray 前置篇开始，RL 主线分成四个部分；箭头是**推导或前置上的依赖**（箭头尾端的结论被箭头头端当作前提），不是阅读顺序：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 170}}}%%
%% 图：RL 后训练基础设施全景：Ray 前置（00）、一步怎么跑（01–04）、放到卡上（05–08）、负载升级（09–10）、落地（11–12）
flowchart TB
    R0["00 Kubernetes 上的 Ray"]
    subgraph P1["一、一步怎么跑（和形态无关）"]
        direction LR
        R1["<b>01 一步 RL 的结构</b><br/>• 三个作业 + 两次同步<br/>• 两道墙：t2、t3"]
        R02["<b>02 RL 框架的编程模型</b><br/>• 单控制器 + worker 组<br/>• 控制面与数据面逐步分离"]
        R2["<b>03 样本通路</b><br/>• 同步 ①：样本进训练器<br/>• 调用里只传键与标签"]
        R3["<b>04 权重同步</b><br/>• 同步 ②：新权重回推理引擎<br/>• 训练分片 → 推理分片"]
        R1 --> R02
        R02 --> R2
        R1 --> R3
    end
    subgraph P2["二、放到卡上"]
        direction LR
        R4["<b>05 负载画像</b><br/>• 三本账：FLOP、字节、秒<br/>• 全步 MFU 13%"]
        R5["<b>06 系统形态</b><br/>共置 / 分离 / 异步"]
        R6["<b>07 共置</b><br/>训练状态与 KV 池怎么共存"]
        R7["<b>08 异步与 off-policy</b><br/>拆掉墙之后要补什么"]
        R4 --> R5
        R5 --> R6
        R5 --> R7
    end
    subgraph P3["三、负载升级"]
        direction LR
        R8["<b>09 Agentic rollout</b><br/>• GPU 侧怎样变<br/>• 前缀缓存与 KV 逐出"]
        R81["<b>10 沙箱与环境服务</b><br/>• 几千个环境怎样建、怎样管<br/>• 沙箱是第三个池"]
        R8 --> R81
    end
    subgraph P4["四、落地"]
        direction LR
        R9["<b>11 verl 源码导读</b><br/>每个机制在哪个 worker"]
        R10["12 配置、可观测与排障"]
        R9 --> R10
    end
    R0 -. "Worker 组与资源池" .-> P1
    P1 --> P2
    P2 --> P3
    P3 --> P4
```

## 一、总览：系列回答的问题与主线

系列的主张是：**RL 训练的一步是三个形态不同的作业加两次同步，把它们的算力、显存、时间与两次同步的字节数追踪清楚，系统形态、权重同步、异步、环境调度都是在这张账上做交换**。生成是 memory-bound 的 decode、训练是 compute-bound 的 GEMM，两者对 GPU 的用法相反、对显存的要求互斥，中间还隔着两道同步的墙——公开报告里 rollout 占墙钟的 60–80%、GPU 利用率常在 30% 以下，全部来自这个结构。Ray 前置篇之后，RL 主线分四个部分。第一部分讲一步怎么跑，和选哪种形态无关：三个作业与两次同步、谁指挥三个作业，同步 ①（样本从推理引擎进训练器），同步 ②（新权重从训练器回推理引擎）。第二部分讲把这一步放到卡上：先算三个作业的账，再看各种排法的时间模型、长尾与配比，只有共置才有的显存换手，只有异步才有的样本过期。第三部分是负载变了，生成作业里多了环境，一篇看 GPU 侧，一篇看环境侧。第四部分是源码与运维。账本线（FLOP · 字节 · 秒）、形态线（共置 / 分离、同步 / 异步）、框架线（verl，末尾对照 slime 与 AReaL）三条线索交织。

| 篇 | 回答的问题 | 一句话结论 | 必记的数字 / 公式 |
|---|---|---|---|
| [《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html) | 什么工作值得引入 Ray？ | Kubernetes 放 Pod，Ray 在 Pod 里放 Task 与 Actor，并在它们之间传结果<br/>placement group 整组预留，放不下就一张不占 | 不超过 100 KiB 的结果随回复回到调用方，大结果进对象存储、不经 Driver<br/>两节点各一张卡：STRICT_SPREAD 可放，STRICT_PACK 不可放 |
| [第一篇：一步 RL 的结构](/rl-step-anatomy-from-one-prompt-to-two-syncs.html) | 一步 RL 在算什么？一步 GRPO 里有哪几个作业、各在什么时候跑、谁等谁？一步里产生了哪些东西，谁产生、谁消费、活多久？生成和训练为什么不能简单地放在同一组卡上一起跑？ | 分数 → 优势 → 比值 × 优势 → 更新；权重一变样本就过期，所以每步都要重新生成<br/>一步 = 三个作业 + 两次同步<br/>墙 ① 在 t2：训练器等生成加打分；墙 ② 在 t3：推理引擎等新权重<br/>瓶颈、显存主体、并行配置三处不同，所以三个作业不能同时跑在一组卡上 | 分数 1、0、0、1 → 优势 ±1；比值裁到 $$[0.8, 1.2]$$<br/>十样东西里只有优化器状态活整个作业<br/>同一批 token 上三份 logprob<br/>全部序列的 KV 约 9.33 TB，必须分波<br/>同步 ① 约 0.5 GB（verl 实存 3–5 GB）、同步 ② 按 fp32 发 $$4N$$ = 32 GB<br/>PPO 每 token 约 $$12N$$ → $$20N$$ |
| [第二篇：RL 框架的编程模型](/rl-programming-model-separating-control-plane-and-data-plane.html) | 这一步写成程序时，控制和数据各放在哪些进程里？一次调用怎样变成几十张卡上的计算？主流框架为什么要把两者分开、各走到了哪一步？ | 单控制器只写算法、worker 组各自 SPMD，形态只是 worker 组到资源池的映射<br/>代价是数据经过控制器、每次调用是一个同步点<br/>两步拆掉：样本离开 driver，生成离开逐步驱动 | 一次组调用：按 DP 切，同一 TP 组拿同样的行，每个 DP 组收一份<br/>分发模式 `ONE_TO_ALL` / `make_nd_compute_dataproto_dispatch_fn`<br/>随调用走一步约 14 GB 经过 driver<br/>权重从单控制器起就直连 |
| [第三篇：样本通路](/rl-sample-path-transferqueue-and-replay-buffer.html) | 8B 推理场景的一步里，8192 条回答、6700 万个 token 的样本，从 64 个推理实例到训练器的各个 rank，要经过哪些进程？控制器上流过多少字节？ | 样本以键值存在 TransferQueue，调用里只传 `KVBatchMeta`（键与标签），worker 按键自取<br/>`ReplayBuffer` 以 GRPO 组为单位取样<br/>同步 ① 字节少（最少 0.5 GB，verl 实存 3–5 GB），但它是控制流的同步点 | 8192 条 × 8K token，每条 token id 64 KB（int64）<br/>键 `{uid}_{session_id}_{index}`<br/>组状态 `pending → running → finished / failure`<br/>driver 只读回结果列：改名、优势、指标 |
| [第四篇：权重同步](/weight-sync-from-training-shards-to-inference-shards.html) | Megatron TP4 / PP8 / EP32 的 671B → vLLM TP8 / DP4 / EP32 的 FP8 副本，跨机一次同步做哪几步、传多少、几秒？增量省多少？ | 同步 = 布局 + 传输两半，中间是 HF 名字的 `(name, tensor)` 流<br/>"谁持有完整模型"比链路快慢重要<br/>增量让没有人持有完整模型 | FP8 传 $$N$$ = 671 GB<br/>朴素经 rank 0 30–80 s（理论下界 13 s）、经 CPU 的 P2P 约 20 s<br/>bf16 副本分片直写：235B 6.35 s（经 rank 0 约 21 s）<br/>235B（fp32）全量 246–266 s vs delta 11–15 s（21×）<br/>dense 每步 1–3% 变化、MoE 0.02–0.05%<br/>bucket 默认 2048 MB、峰值 2 bucket<br/>bubble $$= T_{sync} / (k T_{mb} + T_{sync})$$ |
| [第五篇：负载画像](/rl-step-ledger-flops-bytes-seconds.html) | 8B、$$B = 512$$、$$G = 16$$、$$\bar L = 8\text{K}$$、64 张 H100 做 GRPO：生成多少 token、多少 KV、分几波？三段各多少 GPU·秒？利用率上限？ | 三本账：FLOP 上训练占一半、生成六分之一，时间上生成占四分之三——decode 每步把整块 HBM 读一遍 | 每 token 约 $$12N_a$$<br/>一步 6.8 EFLOP<br/>KV 9.3 TB、分 1.4 波<br/>decode 步 ≈ 36 ms<br/>生成 602 s（长尾 196）+ 前向 72 + 训练 136 = 810 s<br/>全步 MFU 13%（对话场景 29%） |
| [第六篇：系统形态](/rl-system-topologies-colocate-disaggregate-async.html) | 同样 64 卡，共置同步、分离与异步各种排法各是多少墙钟与利用率？长尾变大时哪种先撑不住？ | 两个独立的选择：等不等最长的回答、分不分两个池<br/>同步分离比共置更差<br/>异步 ≈ 共置同步 − 长尾，一个池两个池都一样<br/>共置同步对长尾线性敏感、异步不敏感 | 共置同步 810 s / 13%，分离同步 1500 s / 7%，一步流水 764 s / 14%，共置异步 613 s / 17.5%，分离异步 618 s / 17.4%<br/>$$f$$ 从 10% 到 70%，异步 / 共置 1.07× → 2.55×<br/>verl 实验 1.55–1.62×（35B MoE）、1.92–2.66×（7B、28K 上限，不全来自长尾）<br/>异步配比 $$n_r / n_t = T_{gen}^{(n)} / T_{train}^{(n)}$$，2 : 1（42 : 22）；一步流水要解方程，46 : 18 |
| [第七篇：共置](/colocated-trainer-and-rollout-engine-memory-handoff.html) | 32B 在 8 卡共置，每步两次显存换手搬多少字节、走哪条链路、几秒？是 2% 还是 20%？ | 让渡有搬 / 丢 / 不动三种<br/>sleep 摘物理页、保虚拟地址<br/>切换约 3% 以内，更大的一笔是常驻部分挤掉的 KV 池 | 每步约 164 GB、9 s（4 s 是进出 `train_mode` 的往返）<br/>`gpu_memory_utilization` 0.5 → 0.85 让 8B 生成 745 → 610 s<br/>主机内存 32B/8 卡 525 GB，其中锁页 131 GB<br/>边界 $$16N / n \le 70$$ GB |
| [第八篇：异步与 off-policy](/async-rl-staleness-partial-rollout-and-off-policy-correction.html) | 同步的墙拆掉之后，进入训练的样本在哪几处偏离了当前策略？为了量出并修正每一处，系统要多记什么、多算什么，各付多少代价？ | "样本过期"是三处偏离：staleness、训推不一致、缓冲淘汰<br/>要多记每 token 的推理侧 logprob 与生成版本号<br/>修正 = 重要性采样，系统要求是 logprob 的份数<br/>verl 默认会重算、不乘权重，切到异步要自己打开 `rollout_is` | $$s \approx \lfloor (\text{生成用时} + \text{等待}) / T_{int} \rfloor$$（同步间隔），长回答 $$s$$ 更大<br/>阈值默认 8<br/>$$s \le 2$$–4 配修正无损<br/>不一致 dense $$10^{-3}$$、FP8 $$10^{-2}$$、MoE 路由翻转单 token > 1<br/>TIS $$\min(w, 2)$$<br/>部分 rollout 每次同步重 prefill ≈ 一步 FLOP 的 4%，4 次约 15%<br/>decoupled PPO 3 份 logprob |
| [第九篇：Agentic rollout](/agentic-rollout-what-changes-on-the-gpu-side.html) | rollout 多了环境之后，GPU 侧的工作量怎样变，卡为什么反而不够？在推理引擎这一侧能做什么？ | 等环境时卡在算别的轨迹，在跑的轨迹变多<br/>KV 池放不下，LRU 下几乎不命中，每轮从头算<br/>主要出路是把 KV 卸载到主机内存 | 每卡 56 条在跑、14 条在生成，KV 要 147 GB、池子 50 GB<br/>每卡 530 token/s<br/>32 卡 decode ≈ 1880 s、prefill 160–1600 s；30 分钟做完要 36–62 张<br/>训练侧 12.8 EFLOP，八成 token 来自环境 |
| [第十篇：沙箱与环境服务](/sandboxes-and-environment-services-building-and-running-thousands.html) | 一个沙箱从创建到销毁要经过什么，怎样保证模型刷不了分？几千个一起跑时，坏了的怎么算，要配多少台机器？ | 沙箱的边界就是 reward 的边界，判分换一个干净的沙箱<br/>模型的错记 0 分，平台的错作废重跑<br/>沙箱是第三个池，环境的方差让异步成为必需 | 一步 8 万次执行、667–1300 CPU·h<br/>1300–1800 个沙箱、约 45 台机器<br/>建一个：镜像在本机 4.1 s，要拉 17.4 s<br/>轨迹跨约 5 个权重版本 |
| [第十一篇：verl 源码导读](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html) | 一步在 verl 里走一整圈：一条样本从推理引擎进训练器，一个参数从优化器更新完成到推理引擎用它生成下一个 token，各经过哪些函数、进程、链路？slime 和 AReaL 在这一圈的哪一段做了不同的选择？ | 一步走一整圈：样本经 TransferQueue 进训练器，权重十二步回推理引擎；四类进程、三条链路<br/>共置 = 同一张卡上两个进程轮流用显存<br/>TransferQueue 是同步与异步统一的解耦点<br/>slime 薄、AReaL 异步优先 | `@register` 只挂属性、`_bind_worker_method` 生成组方法<br/>`_step_once` 九个阶段<br/>non-naive 同步七步<br/>`create_colocated_worker_cls` + `spawn`<br/>三家趋同的四段是必然 |
| [第十二篇：配置、可观测与排障](/rl-post-training-configuration-observability-and-troubleshooting.html) | 凌晨两点 reward 平台、步时间不变、无报错：十分钟内区分四个嫌疑，信号开训前采了没有？ | 六步推导、全步 MFU 瀑布、RL 状态的 checkpoint、确定性、开训前的冒烟检查、必采指标、故障表<br/>排查顺序是数据 → 版本 → 异步 → 实现<br/>staleness、训推不一致、缓冲淘汰在 reward 曲线上不可分，靠事前记录的信号区分 | 32B / 128 卡算例：80 : 48、一步 ≈ 1170 s（1.28×）、MFU ≈ 20%<br/>瀑布 100% − 48.0 − 24.2 − 14.5 − 0.1 个百分点 ≈ 13%<br/>671B checkpoint 10.7 TB 写 18 分钟<br/>端到端不能 bitwise 复现，回放同一批轨迹只比训练侧 |

Table: 各篇的核心问题、结论与必记公式

### 1. 本文的章节安排

| 章 | 内容 |
|---|---|
| 二 | 逐篇回顾：核心问题、结论、必记、常见误解 |
| 三 | 贯穿 RL 主线的五条线（长尾、谁持有完整模型、版本号与 logprob 份数、配比按时间且会漂、推理引擎的三个接口），以及全系列的对象总表 |
| 四 | 常见误区表 |
| 五 | 通关自测：A 判断与计算 10 题、B 跨篇综合 5 题、C 面试题 8 题、D 掌握判据 |
| 六 | 下一步 |

Table: 本文的章节安排

## 二、逐篇回顾

### 0. Kubernetes 上的 Ray

- **核心问题**：什么时候需要在作业内另加一层分布式调度；一个 RL 作业的进程怎样放到机器上，Task 和 Actor 怎样执行并传递结果。
- **结论**：不同资源要求的动态调用和常驻服务可以交给 Ray；固定训练 rank 用 `torchrun` 就能启动。Driver 拿 ObjectRef 就能提交下一个调用：不超过 100 KiB 的结果随回复回到调用方，大结果放进对象存储、不经过 Driver。placement group 分准备、提交两个阶段预留整组 bundle，Worker 是否就绪是另一件事。
- **必记**：两个节点各一张卡，两个单卡 bundle 能分散，不能严格同机。Kubernetes 先放 Worker Pod，Ray 再把 Actor 放到 Worker。
- **四种丢失**：Task 重试；Actor 可以重建，`self` 上的状态要应用自己从 checkpoint 读回；对象字节丢了按血缘重算，Owner 退出就找不回来；Head 重启后集群还在，要先开 GCS 容错。
- **常见误解**：Actor 重建与应用状态恢复是两件事；资源预留也不会替框架切换显存。Ray Core 可单独使用，Ray Serve 等库按负载选用。

原文：[《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html)。

### 1. 第一篇：一步 RL 的结构——从一道题到两次同步

**核心问题**：一步 RL 在算什么？一步 GRPO 里有哪几个作业、各在什么时候跑、谁等谁？一步里产生了哪些东西，谁产生、谁消费、活多久？生成和训练为什么不能简单地放在同一组卡上一起跑？

**结论**：一步在算的是：用当前权重采样并记下 $$\log \pi_{old}$$，打分，分数在同组里归一化成优势，用正在训练的权重重算 $$\log \pi_\theta$$，比值乘优势、裁剪，再加可选的 KL，然后更新。权重一变，比值就偏离 1，样本开始过期，所以每一步都要重新生成。在线 RL 的一步是三个形态不同的作业加两次同步——生成是 serving 作业（decode 为主，受 HBM 带宽限制，按序列数扩展），打分是一次前向或一个外部服务，训练是常规分布式训练步（受算力限制，按 token 数扩展）；同步 ① 是样本从推理引擎进训练器，同步 ② 是新权重从训练器回推理引擎。按时间展开：t0 推理引擎持有 $$\theta_t$$，先 prefill 再 decode，直到最后一条回答结束；t1 样本交给打分；t2 样本与 reward 交给训练器（同步 ①），做参考前向、旧策略前向、优势与更新；t3 $$\theta_{t+1}$$ 发回推理引擎（同步 ②）。两道墙就在 t2 和 t3：墙 ① 是训练器从 t0 空到 t2，严格 on-policy 下要等这一步的样本全部生成（等最后一条回答）并打完分；墙 ② 是推理引擎从 t1 空到下一步的 t0，要等新权重训完并同步回来。共置、分离、异步付的都是这两道墙的钱，只是付在不同的地方。一步里产生十样东西：只活一步的有 prompt、回答 token、推理侧与重算的 $$\log \pi_{old}$$、$$\log \pi_{ref}$$、reward 与 advantage、新权重；在飞序列的 KV（一条写完即释放）和梯度（更新完即释放）活得更短；活整个作业的只有优化器状态。三个作业不能简单放在同一组卡上一起跑，原因有三处：瓶颈不同（带宽对算力）、显存主体不同（KV 池对 $$16N$$ 训练状态）、并行配置不同（两边分片布局不一样，所以同步 ② 不是简单的拷贝）。在线 RL 是唯一把 serving 作业放进训练循环的负载；本系列不重讲训练器与推理引擎的内部，只讲两者之间的两条线，以及两者要暴露的接口：推理引擎的批量生成、让渡显存、加载权重，训练器的按并行配置跑一步、导出分片权重。

**必记**：

- 手算的例子：分数 1、0、0、1 → 优势 +1、−1、−1、+1；概率 0.60 → 0.66 时比值 1.10；超出 $$[0.8, 1.2]$$ 的部分被裁掉，不再有梯度。
- 时间线：t0 生成 → t1 打分 → t2 同步 ① 与训练 → t3 同步 ②；墙 ① 在 t2（训练器等生成加打分），墙 ② 在 t3（推理引擎等新权重）。rollout 在本系列里只指生成，不含打分。
- 8B 推理场景的十样东西：回答 token 8192 条 × 8K = 6700 万个 token id；每份 logprob 约 270 MB；KV 每条约 1.06 GiB、全部 8192 条约 9.33 TB，64 张 H100 的 5.1 TB 显存放不下，必须分波；梯度（fp32）$$4N$$ = 32 GB；优化器状态（Adam 两个动量）$$8N$$ = 64 GB，64 卡均分每卡 1 GB；新权重在训练器里是 fp32 $$4N$$ = 32 GB、按 fp32 发出，推理引擎里是 bf16 $$2N$$ = 16 GB。
- 同一批 token 上挂三份 logprob：采样时的 $$\log \pi_{old}$$、重算的 $$\log \pi_{old}$$、参考模型的 $$\log \pi_{ref}$$；PPO 再加一份价值估计。
- 同步 ①：最少约 0.5 GB（token id 加一份 logprob），verl 实存 3.3–5.0 GB，难在经过哪些进程；同步 ②：verl 的 FSDP 训练侧默认按 fp32 发，$$4N$$ 字节（Megatron 训练侧 bf16 是 $$2N$$，量化成 FP8 再发是 $$N$$），难在两边切法不同。
- 三个作业对照：生成 MFU 个位数到 10% 出头、前向 40–50%、训练 40% 上下；生成的时间由最长的序列决定，前向与训练由 token 总数决定。
- PPO 多一个同规模的价值模型：每 token FLOP 约 $$12N$$ → $$20N$$，显存多一整套 $$16N$$ 训练状态；$$\mu$$ 轮更新只让训练 FLOP 乘 $$\mu$$，常见配方 $$\mu = 1$$。

**常见误解**："RL 就是在训练循环里多调一次 generate"——生成是一个完整的 serving 作业（请求、批、KV 池、独立的权重副本），瓶颈、显存主体、并行配置都与训练不同。另一个："墙 ① 只是在等生成"——训练器等的是生成加打分，打分走代码沙箱时要几十秒到几分钟。还有一个："loss 是 0 说明没学到东西"——优势一正一负会抵消，要看 reward。

### 2. 第二篇：RL 框架的编程模型——控制面与数据面怎样分开

**核心问题**：这一步写成程序时，控制和数据各放在哪些进程里？一次调用怎样变成几十张卡上的计算？主流框架为什么要把两者分开、各走到了哪一步？

**结论**：这一步写成程序时，HybridFlow 的单控制器 + worker 组把算法数据流与分布式计算分开：控制器只写算法（一步里谁先谁后、样本怎么流），各个 worker 组各自用 SPMD 跑自己的分布式计算，形态的差别只在 worker 组到资源池的映射，换形态不改算法代码。代价有两个：每次调用的参数和返回值经过控制器，每次调用是一个同步点。之后两步各拆掉一个代价：调用里只传键或引用，样本离开 driver；推理引擎做成常驻服务，样本完成一条进一条，生成离开逐步驱动。

**必记**：

- 编程模型三层：控制器（driver）、worker 组（`RayWorkerGroup`）、资源池（`RayResourcePool`）；分发模式 `ONE_TO_ALL`（广播）/ `make_nd_compute_dataproto_dispatch_fn`（按 device mesh 的数据并行切分），只在 rank 0 执行用 `execute_mode=Execute.RANK_ZERO`；`create_colocated_worker_cls` 把同一资源池的训练侧角色合进同一组进程；推理引擎是同一张卡上的另一个进程。
- 单控制器的两个代价：数据经过控制器（TransferQueue 让调用里只传键与标签）、每次调用是一个同步点（server 模式绕开）。
- 编程模型的四个阶段：多控制器（DeepSpeed-Chat、TRL）→ 单控制器（OpenRLHF、NeMo RL 的默认配置）→ 样本离开 driver（verl、slime、AReaL）→ 生成离开逐步驱动（verl 异步模式、slime 的 `fully_async_rollout`、AReaL）；权重从单控制器起就在 worker 组之间直连。
- 一次组调用：按 DP 切成几份，同一个 TP 组的 rank 拿同样的行，每个 DP 组只收一份，按顺序拼回去；driver 不知道组里有几张卡。

**常见误解**："换形态要改算法代码"——形态只是 worker 组到资源池的映射，控制器里的算法不动。另一个："server 模式消除了长尾"——同步形态仍要等最长的那条回答，只有异步才不等。

### 3. 第三篇：样本通路——TransferQueue、ReplayBuffer 与同步 ①

**核心问题**：8B 推理场景的一步里，8192 条回答、6700 万个 token 的样本，从 64 个推理实例到训练器的各个 rank，要经过哪些进程？控制器上流过多少字节？

**结论**：单控制器的第一个代价（数据经过控制器）由 TransferQueue 处理。样本不随调用走：它们以键值存在 TransferQueue 的存储单元里，控制器调用 worker 组时只传 `KVBatchMeta`（键与标签），各阶段的 worker 凭键去读、去写；`ReplayBuffer` 以 GRPO 组为单位取样，一组的状态记在元数据里。driver 自己只读回结果列，用来改名 `old_log_probs` / `ref_log_prob`、算优势和指标。第二个代价（每次调用是一个同步点）由 server 模式处理：生成做成常驻服务，样本完成一条进一条，这是异步形态能成立的前提；三种 trainer 模式共用同一条样本通路。同步 ①（样本从推理引擎进训练器）的字节很少——最少约 0.5 GB，verl 实存 3.3–5.0 GB——但它是控制流的同步点，是一步里两道同步的墙中的第一道。

**必记**：

- 8B 推理场景的样本：8192 条 × 8K token；每条 token id 按 int64 是 64 KB，存两遍；权重 32 GB 是它的 6–10 倍。
- 键 `{uid}_{session_id}_{index}`；调用里只传 `KVBatchMeta`（键与标签）。
- 组状态 `pending → running → finished / failure`；`ReplayBuffer` 以 GRPO 组为单位取样。
- driver 只读回结果列（改名、优势、指标），模型输入由 worker 自己取。
- server 模式：推理引擎常驻，driver 提交即返回，agent loop 经 Ray actor 调用（不是 HTTP）请求推理服务，样本完成一条进一条 TransferQueue；driver 的等待在 `ReplayBuffer.sample`。
- 样本随调用走，一步经过 driver 约 14 GB，走 Ray 对象存储；用 TransferQueue 约 8 GB 结果列，走 ZMQ，模型输入不经过 driver。
- TransferQueue 一步的样本：写入时约 3.3 GB，步末约 5.0 GB；默认不限条数，异步模式约放两步、8 GB。

**常见误解**："样本张量随调用在控制器与 worker 之间来回"——调用里只有键与标签，张量留在存储单元里，谁用谁取。另一个："同步 ① 字节少，所以不重要"——它是控制流的同步点，是一步里的第一道墙。

### 4. 第四篇：权重同步——从训练分片到推理分片

**核心问题**：训练器是 Megatron TP=4、PP=8、EP=32 的 671B MoE，推理引擎是 vLLM TP=8、DP=4、EP=32 的 FP8 副本，两边在不同机器。一次同步要做哪几步映射、传多少字节、走哪条链路、至少几秒？增量同步能省多少？

**结论**：同步是两件事。**布局**把训练分片翻译成 HF 名字与形状的张量流——Megatron-Bridge 做 mcore → HF（拆交错的 QKV、拆 gate / up、专家本地编号 → 全局编号、PP 层号偏移），FSDP 只需 concat；专家在 EP rank 上本来就完整，天然是点对点的形态。**传输**把这个 `(name, tensor)` 流送到每张推理卡：CUDA IPC（同卡）、NCCL 广播（固定集群、进程组默认复用）、NIXL / Mooncake 的 RDMA 环（弹性、异构，仍是单源）、`sharded_nixl` 分片直写（每个训练 rank 直接写给需要的推理 worker，没有人收齐完整张量）、经 CPU 的 P2P + 节点内广播（MoonshotAI checkpoint-engine）、经 checkpoint 中转。默认的路「逐参数收齐 → rank 0 广播」的代价是全模型经过一个点：一张网卡加 rank 0 物化，235B 在 VeOmni、fp32 下要四分多钟，Megatron、bf16 下约 21 秒，加训练卡也不会变快。分桶（默认 2048 MB）让通信次数与峰值显存都与模型大小无关，双缓冲让填 / 传 / 装重叠。量化传输在训练侧按推理 scheme 在线量化，字节减半，scale 是必须一起传的权重。增量同步 `delta_sharded` 让每个 rank 对自己的分片做 bit-exact diff、稀疏 gather、原地覆盖——省的不只是字节，是"没有人持有完整模型"。verl v0.10.0 里推理侧是 FP8 时，分片直写和增量都用不了，只能走全量；这是实现的限制，已有公开实现在 1T 模型上直接发给 FP8 推理侧，1.3 秒完成。训练和推理不在同一个机房时，增量可以经对象存储发布。

**必记**：

- 671B FP8 传 $$N$$ ≈ 671 GB（bf16 是 $$2N$$ = 1.34 TB）；朴素经 rank 0 30–80 s（理论下界 671 / 50 = 13 s，实测有效 8.5–21.7 GB/s）；经 CPU 中转的 P2P 约 20 s（checkpoint-engine 报告 1T 模型、几千张 GPU 约 20 s）；改用 bf16 副本，分片直写外推 8–9 s。
- verl 基准：Qwen3-30B-A3B 61 GB 跨 4 节点 IB，NCCL 与 NIXL 各约 7 s（8–9 GB/s）。
- delta vs 全量：7B 3.9–4.9 vs 5.5–6.0 s；32B 11.2–11.9 vs 17.7–18.1 s；72B 12–13 vs 28.5–29.1 s；235B 11.4–14.9 vs 246–266 s（约 21×）；32B 到 235B 几乎持平。
- 变化比例：dense 每步 1–3%，235B MoE 早期 0.02–0.05%（bf16 在 0.5 附近相邻两个数差 0.0039，一步的改动约 $$10^{-6}$$，舍入后不变；fp32 主权重照样累积）。
- 同步形态下占步时间 10% 以上就该上分片直写或增量（671B 一步约 1000 s：FP8 全量 30–80 s 是 3%–8%，bf16 的 62–158 s 是 6%–14%）；异步空转 $$= T_{sync} / (k T_{mb} + T_{sync})$$：32B 全量 15 s、$$T_{mb} = 60$$ s，$$k = 1$$ 时 20%、增量 6 s 时 9%。
- 桶：2048 MB 装 Qwen3-32B 一层多一点；总时间 ≈ 桶数 × 最慢的一步 + 首尾。
- QKV 按 query group 交错（`q0 q1 k0 v0 q2 q3 k1 v1`），按顺序切不报错但内容是错的。
- LoRA adapter：层数 × rank × $$\sum(d_{in} + d_{out})$$，8B、rank 64 约 1.68 亿个参数、bf16 约 340 MB。
- 权重之外的权重：量化 scale、MTP 草稿、LoRA 合并态、tied embeddings、MLA 吸收后的张量、KV / prefix cache；版本号只在同步成功后推进。

**常见误解**："同步慢是因为网络慢"——换更快的网只快一张卡，瓶颈是谁持有完整张量。另一个："增量同步只在大模型上有意义"——0.5B 上也快 1.3 倍，因为全量 all-gather 与 rank 0 物化这两项固定开销消失了。

### 5. 第五篇：负载画像——FLOP、字节、秒三本账

**核心问题**：一个 8B 策略模型，$$B = 512$$、$$G = 16$$、$$\bar L = 8\text{K}$$，在 64 张 H100 上做 GRPO：一步生成多少 token、多少 KV、要分几波？三段各要多少 GPU·秒？GPU 平均利用率的理论上限是多少？

**结论**：三个作业各有一本 FLOP 账和一本字节账，加起来再算一本秒的账。FLOP 账每 token 约 $$12N_a$$：生成 $$2N_a$$、旧策略重算与参考两个前向各 $$2N_a$$、训练 $$6N_a$$（用奖励模型再加 $$2N_a$$）——训练占一半、生成只占六分之一。但时间不按 FLOP 分：KV 池填满后一个 decode 步就是把整块 HBM 读一遍，$$t_{step} \approx 0.9M / (BW \cdot \eta_{bw}) \approx 36$$ ms，与模型大小和序列长度无关，长思维链下 decode MFU 只有个位数；加上长尾——最后一波里最长的回答多走 $$L_{max} - \bar L$$ 步——生成占了一步的四分之三。字节账上训练状态 $$16N$$ 均分后不是问题，KV cache（$$T_{all} \times k_{kv}$$）是集群显存的近两倍，rollout 必须分波。8B 推理场景一步 810 秒，全步 MFU 上限 13%；回答越长比例越极端。账是动态的：回答长度随训练变长，配比不能一次定死。

**必记**：

- 8B 推理场景：$$S = 8192$$ 条序列、回答 6710 万 token；FLOP 6.8 EFLOP（生成 15.9%、两个前向各 16.8%、训练 50.5%）；PPO 再加 $$8N_a$$。
- KV 9.33 TB 对 64 卡 5.1 TB 显存；单实例并发 $$c = \lfloor (0.9tM - \text{权重副本}) / ((P + \bar L/2) k_{kv}) \rfloor \approx 92$$，分 1.4 波。
- 时间：生成 602 s（吞吐 405.3 + 长尾 196.4）、前向 72 s、训练 136 s、切换 0.2 s、同步 0.6 s；一步 810 s；生成 74%、训练 17%、前向 9%。
- 全步 MFU $$= F / (n \cdot F_{peak} \cdot T_{step}) = 13\%$$；对话场景 29%、32B 推理 18%、DeepSeek-V3 规格 12%（一步约 1000 s，每实例并发 632 条）。
- 前缀缓存对单轮 RL 省 KV 不省 FLOP；旧策略重算是六分之一 FLOP、4.5% 时间，为训推不一致而付。
- 卡数翻倍墙钟只降 35%（810 → 523 s）：长尾 196 s 不随卡数缩短。

**常见误解**："训练 FLOP 占一半，所以训练是瓶颈"——时间上生成占四分之三，RL 系统的效率由 rollout 决定，FLOP 一侧几乎没有杠杆。另一个："全步 MFU 越高越好"——PPO 加价值模型让 MFU 从 13.3% 升到 18.1%，墙钟却多 22%；看效率要看墙钟。

### 6. 第六篇：系统形态——共置、分离与异步

**核心问题**：同样 64 张卡、同样的 GRPO 配置，共置同步、分离与异步各种排法下，一步的墙钟与 GPU 利用率各是多少？回答长度的方差从小变大时，哪种形态先撑不住？

**结论**：形态由两个独立的选择决定。分不分两个池：共置用显存切换换「每个阶段用满全部卡」，分离用固定配比和跨机同步换「两侧各用合适的并行配置、可以重叠」。等不等最长的回答：异步用样本过期换「没有人等」，一个池两个池都能做。把 64 张卡切成两池、两边仍一步一步同步地轮流，是最差的安排——任一时刻只有一个池在干活，46 : 18 时一步 1500 秒；分离的价值只在重叠，而重叠至少引入一步 off-policy。异步把批的概念在 rollout 侧拆掉，完成一条进一条缓冲，训练器取满就更新，没写完的下次接着写：共置异步一步 613 秒，分离异步 618 秒——从 810 省下的几乎就是长尾的 196 秒，**异步 ≈ 共置同步 − 长尾**。所以共置同步对长尾线性敏感、一步流水几乎同样敏感、异步不敏感，且卡越多共置的长尾浪费越大。verl v1 的 `sync` / `colocate_async` / `separate_async` 共享控制流与 replay buffer，`sync` 到 `colocate_async` 只多 `abort` / `resume` 两个调用。

**必记**：

- 8B 推理场景：共置同步 810 s / 13%；分离同步 1500 s / 7%；分离 + 一步流水 764 s / 14%；共置异步 613 s / 17.5%；分离异步（42 : 22）618 s / 17.4%。
- 长尾占比 $$f = T_{tail} / (T_{thr} + T_{tail})$$，异步收益 $$\approx 1 / (1 - f \cdot T_{gen} / (T_{gen} + T_{train}))$$；$$f$$ 10% → 1.07×、33% → 1.32×、50% → 1.66×、70% → 2.55×、85% → 4.9×。
- verl 内置模式（Qwen3.5-35B-A3B、4 节点）：`colocate_async` 1.55×、`separate_async` 1.62×，提速来自不等长尾，不来自分离。verl-recipe 的 `fully_async_policy`（7B、28K 上限、DAPO）：2.66× / 1.92× / 2.35×，其中生成时间全部去掉也只到 1.7–2.0×，其余来自旧策略前向的口径和两侧重叠；共置 32 → 128 卡步时间只从 790 降到 356 s。
- 最优配比 $$n_r / n_t = T_{gen}^{(n)} / T_{train}^{(n)}$$，按时间不按 FLOP（FLOP 会得出 1 : 3，时间是 2 : 1，方向相反）；这个式子只对异步成立，一步流水的长尾不随卡数缩短，要解 $$T_{thr} n / n_r + T_{tail} = T_{train} n / n_t$$；随回答变长而漂，看 `timing_s/gen` 动态调。
- `separate_async` 的断言：`train_batch_size == parameter_sync_step × ppo_mini_batch_size`——"一步"被重新定义为 $$k$$ 次 mini-batch 更新 + 一次同步。

**常见误解**："分离总比共置省时间"——同步分离比共置慢将近一倍。另一个："按 FLOP 定 rollout : train 的配比"——会把 rollout 池配得严重不足。

### 7. 第七篇：共置——训练器与推理引擎在同一组 GPU 上共存

**核心问题**：一个 32B 模型在 8 卡共置，每步生成前要把 16 字节/参数的训练状态搬走、把 KV 池建起来，训练前再反过来。每个动作搬多少字节、走哪条链路、要几秒？步时间 5 分钟时这是 2% 还是 20%？

**结论**：一张卡在一步里换两次主人：训练时 $$16N$$ 均分的训练状态加参考模型，生成时推理权重副本加 KV 池，32B/8 卡两侧合计约 126 GB。让渡只有三种做法——搬到 CPU（FSDP / Megatron 的 offload、vLLM sleep level 1 的权重）、丢弃再重建（level 2 的权重、KV 池，新权重反正要来）、不动（CUDA graph 池、NCCL 缓冲、CUDA context）。vLLM 用 CUDA 虚拟内存 API 把物理页摘下而保留虚拟地址（权重归 `CuMemAllocator`，KV 池归 `ExtensibleKVCache`），所以 CUDA graph、模型对象、KV 块表都不用重建，按标签 `weights` / `kv_cache` 可以分开唤醒——verl 的顺序是先挂权重、同步、offload 训练器参数、最后挂 KV 池。搬运时间在任何合理配置下都只有约 3% 或更少，更大的一笔是两方常驻的东西挤掉的 KV 池：块数在启动预热后按实测定死，`gpu_memory_utilization` 是上限，共置默认 0.5 让 8B 的生成时间多四分之一。

**必记**：

- 32B / 8 卡：verl 默认训练器参数 fp32，每卡 fp32 参数分片 16.4 GB、Adam 状态 32.8 GB、参考模型 16.4 GB，按锁页内存的 25 GB/s 算，一步约 164 GB、至少 9 s，其中 4 s 是进出 `train_mode` 的 49.2 GB 往返；步时间 5 分钟时约 3%。actor 的 offload 落在可换页内存，实际更慢，这些秒数是下限。
- 8B / 64 卡 2.5 GB × 2、0.2 s；DeepSeek-V3 规格 / 256 卡 52 GB × 2、4.2 s（占一步的 0.4%）。
- `gpu_memory_utilization` 1.0 / 0.85 / 0.7 / 0.5：8B 生成 602 / 610 / 645 / 745 s；能开多大看训练侧留在卡上多少：两个 offload 都开可到 0.85；都不开时 8B / 8 卡约 0.75，32B / 8 卡只有 0.2–0.3。
- sleep level：0 只停调度、1 权重备份到 CPU、2 丢掉全部参数、其余 buffer 由 vLLM 备份（RL 默认；LoRA、MTP 草稿、NPU 退回 1）。
- 主机内存：8 卡 × (16.4 + 32.8 + 16.4) GB = 525 GB，其中锁页的只有参考模型的 131 GB；70B 在 8 卡上 $$16N = 1.1$$ TB 放不下。
- 常驻部分每卡约 5–8 GB（CUDA graph 池、NCCL 缓冲、CUDA context）。vLLM v0.35.0 有实验特性能把它们也让出去：用 CUDA checkpoint 把整个进程的显存搬到主机内存。
- 共置同步走同卡 CUDA IPC：逐参数 all-gather → 2048 MB bucket → CUDA IPC，峰值一个 bucket 加一个完整参数；按 verl 默认的 fp32 发送，8B 0.6 s、32B 2 s、几百 B 的 MoE 几十秒。

**常见误解**："共置的代价是切换耗时"——它排在隐性代价的最后一位，第一位是 KV 池上限。另一个："sleep 之后 CUDA graph 要重捕获"——虚拟地址不变，图仍有效，这正是每步只花几秒而不是几分钟的前提。

### 8. 第八篇：异步与 off-policy——把同步的墙拆掉之后要补什么

**核心问题**：同步的墙拆掉之后，进入训练的样本在哪几处偏离了当前策略？为了量出并修正每一处，系统要多记什么、多算什么，各付多少代价？

**结论**："样本过期"是三个不同的东西。旧样本还能用，靠的是**重要性采样**：每个样本乘「新概率 / 旧概率」，权重越散，有效样本越少，所以过期要有上限。**staleness**：样本由 $$t - k$$ 步的权重生成，$$\rho$$ 偏离 1、clip 大量触发、有效 batch 变小；它与回答长度正相关（长回答生成慢），所以 `drop` 策略系统性地丢长回答，`wait` 不丢长回答但训练器要等；部分 rollout 让同步不必等长回答写完、后写的段更新，但跨度从提交时算起，治不了 drop 的偏置，代价是续接时对已生成前缀重 prefill 与分段的 $$\pi_{old}$$（强制用推理侧 logprob）。**训推不一致**：同一份权重，推理引擎与训练器算出的 $$\log \pi$$ 本来就不同，同步形态下也存在，只是被重算藏起来了；FP8 与 MoE 路由翻转让它从无害噪声变成系统偏差，修正是 token 级的 TIS（截断）或 MIS（屏蔽）。**缓冲淘汰**：drop / wait、DAPO 过滤、失败组，每一类都改变分布且比例随训练变化，流式的完成顺序（先短后长）是第三种偏置。三者在 reward 曲线上不可分、在事前记录的信号上可分。算法修正的系统要求是 logprob 的份数：不重算（2 份，两种偏离都进比值，但占掉裁剪区间，旧样本大量失去梯度）、重算不加权（2 份，过期没有修正）、decoupled PPO（3 份 behave / prox / $$\theta$$，过期的部分做成权重乘在外面，裁剪只管这一轮的步子，verl 用 CPU 快照切换实现）。另一条路是让训练器和推理引擎逐位一致，权重里就只剩过期这一项。

**必记**：

- $$s = \lfloor (\tau_i + w_i) / T_{int} \rfloor$$（$$T_{int}$$ 是同步间隔）；8B 场景 $$T_{int} \approx 150$$ s 时 2K / 8K / 32K 回答的典型 $$s$$ 为 0 / 1 / 4——阈值 2 配 `drop`，32K 几乎全丢。
- 三种上限：verl `max_off_policy_threshold`（版本数，默认 8，消费端）、AReaL `max_head_offpolicyness`（准入端，建议 2–8）、meituan `staleness_threshold`（比例）。
- 公开消融：AReaL decoupled 后 $$s = 4$$ 基本无损、8 略降，最高 2.77× 加速；verl 0 / 0.1 / 0.3 / 0.5 档 400 步 25.9 / 20.0 / 17.3 / 17.4 小时。结论 $$s \le 2$$–4 配修正基本安全，换任务要重验。
- 不一致量级：浮点顺序与 kernel $$10^{-3}$$（无害）、FP8 $$10^{-2}$$ 起、MoE 路由翻转单 token 可到 1 以上（1–5% 的 token）；TIS $$\min(w_t, 2)$$；`rollout_logprobs_diff` 在同步形态下就要开着作基线。
- 部分 rollout 重 prefill：8B 场景（42 : 22）在飞约 3900 条 × 平均 4K ≈ 0.25 EFLOP，一步 FLOP 的 4%；一步同步 4 次，合计约 15%。
- verl 默认 `bypass_mode: false` 会重算 $$\pi_{old}$$，`rollout_is: null` 又不乘重要性权重：过期没有被修正，也不会报错。切到异步时要自己打开 `rollout_is`，或设 `bypass_mode: true`。
- 逐位一致（vLLM 2026-11 的博客自报，1.5B）：落后 8 个版本准确率 48.53%，同步 48.91%；大模型还没有长跑。
- 共置也能异步：DeepSeek-V4.1-Flash 在同一批卡上分时生成和训练，停在 token 级、KV 留着，按样本补 prompt。
- $$k$$ 越大同步越少、版本数意义的 staleness 越小，但每版本的参数变化越大——两种计法都要看。

**常见误解**："drop 掉过期样本是中性的"——它按长度筛，对以更长思维链为目标的训练是直接偏置。另一个："训推不一致是异步带来的"——它在同步形态下就有，异步只是更倾向于不重算、让它直接进了重要性比。

### 9. 第九篇：Agentic rollout——多了环境，GPU 侧怎样变

**核心问题**：rollout 多了环境之后，GPU 侧的工作量怎样变，卡为什么反而不够？在推理引擎这一侧能做什么？

**结论**：一条样本是几十轮、几万 token 的轨迹，八成 token 来自环境（`response_mask = 0`，不进 loss 但过前向和反向）。等环境的 30 秒里卡去算别的轨迹，所以在跑的轨迹很多，KV 池只放得下三分之一；LRU 总是先扔下一个要回来的，下一轮整个上下文从头算，prefill 差十倍。把 KV 留住的主要出路是卸载到主机内存 / 外部存储；少放轨迹会让 decode 变慢，本例里得不偿失。粘性路由是命中的前提，也是负载不均的来源。低并发加长上下文让 decode 变成 KV 带宽受限。PD 分离解决的是 prefill 打断 decode，命中率越高越不需要。**token 连续性**（只编码新增的消息、直接拼 id）是 Agent RL 特有的训推不一致。

**必记**：

- 32 张卡：生成 32M token、decode ≈ 1880 s；prefill 全命中 160 s、全重算 1600 s，默认接近后者；合计 2040–3480 s，30 分钟做完要 36–62 张卡。
- 每卡 56 条在跑、14 条在生成，上下文 20K：每步读 16 GB 权重 + 37 GB KV，26 ms，530 token/s，是单轮的五分之一。
- 56 条轨迹 × 2.6 GB = 147 GB，KV 池 50 GB。LRU 下命中率接近零，不是三分之一。
- 做完同一步：每卡 56 条 109 K 卡·秒，降到 20 条 151 K，56 条加 KV 卸载 65 K。
- 训练要过 160M token，12.8 EFLOP，约 1010 s，是单轮 8B 场景同口径（5.7 EFLOP）的两倍多；rollout : train 是 2 : 1 到 3.4 : 1。
- 等环境多久不影响同时在生成的条数，只影响挂着多少条轨迹、要留多少 KV。
- verl：`AgentLoopBase.run` 每条轨迹一个协程，`LLMServerClient` 粘性路由；工具返回默认只留 256 个字符（`max_tool_response_length`），要调大。

**常见误解**："四分之三的时间在等环境，GPU 应该很闲"——等的是轨迹，不是卡。另一个："开了前缀缓存 prefill 就是线性的"——命中率由 KV 驻留决定，默认配置下接近全重算。

### 10. 第十篇：沙箱与环境服务——几千个环境怎样建、怎样管

**核心问题**：一个沙箱从创建到销毁要经过什么，怎样保证模型刷不了分？几千个一起跑时，坏了的怎么算，要配多少台机器？

**结论**：沙箱只要五个操作（创建、执行、读写文件、快照、销毁），难点在状态：同一条轨迹二十轮都要回到同一个沙箱。会话表记着「轨迹 → 沙箱 → 推理实例」，租约保证没人用的会被收回。建沙箱的时间主要花在镜像上，镜像按任务，分发是主要工程量。**沙箱边界就是 reward 边界**：判分在另一个干净的沙箱里做，只带过去源码的补丁。环境、reward、模型都做成服务后，现成的 agent 不改代码就能接进训练，由网关把请求拼回轨迹（uni-agent 网关）。失败先分是谁的错：模型的错记 0 分，平台的错作废重跑；有副作用的命令不能盲目重发。长尾来自环境方差，$$f$$ 轻易到 0.8 以上，同步形态不可用；部分 rollout 能切在生成中或两轮之间，沙箱执行中不能。**沙箱数是第三个配比变量**。

**必记**：

- 4000 条轨迹 × 20 轮 = 8 万次执行；667 CPU·h（1 核）/ 1300（2 核）；一条轨迹墙钟 ≈ 800 s；30 分钟内做完，整条占着要 1800 个沙箱，两轮之间释放要 1300 个；约 45 台 80 核机器对 4 台 8 卡机器。
- 换成 5 轮测试 + 15 轮轻操作：执行 183 CPU·h、沙箱约 810 个。轻操作为主时 CPU 可以超卖，先不够的是内存。
- 环境的钱占多少看任务：本例很重，大致与 GPU 相当；Amazon 的 Sandman 训练里只有 GPU 的 1.7%–4.0%。
- 建一个沙箱：镜像在本机 4.1 s，要拉镜像 17.4 s，从热池领 0.12 s（Sandman 实测）。
- 轨迹跨版本 ≈ 轨迹墙钟 / 同步间隔 = 800 / 150 ≈ 5。
- verl：`BaseTool` 有 create / execute / calc_reward / release 四个方法，内置 loop 每次工具调用都新建和释放，跨轮保留沙箱要自己写；工具抛出的异常会被当成输出交给模型。生成式 RM 在 `separate_async` 下必须独立池。

**常见误解**："测试没过就是 0 分"——沙箱没起来也会没过，那是平台的错，记 0 分等于教错。另一个："在模型用过的沙箱里直接跑测试就行"——测试文件和运行环境都可能被它改过。

### 11. 第十一篇：verl 源码导读——从一个 GRPO 配置追到每个 worker

**核心问题**：一步在 verl 里走一整圈：一条样本从推理引擎进训练器，一个参数从优化器更新完成到推理引擎用它生成下一个 token，各经过哪些函数、哪些进程、哪条链路？slime 和 AReaL 在这一圈的哪一段做了不同的选择？

**结论**：样本一程：agent loop 把回答写进 TransferQueue → `ReplayBuffer` 取样只拿 `KVBatchMeta` → worker 按键取张量、把结果列写回 → driver 读回结果列算优势 → `update_actor`。权重一程：十二步、四类进程（driver、hybrid worker、vLLM server / EngineCore、AgentLoopWorker）、三条链路（Ray RPC、NVLink all-gather、CUDA IPC + ZMQ）。`@register(dispatch_mode)` 只在方法上挂属性，`RayWorkerGroup._bind_worker_method` 把它变成"切 / 发 / 收"的组方法，`nd_compute(mesh_name)` 让 FSDP 与 Megatron 共用分发；`create_colocated_worker_cls` 把同一资源池的训练侧角色（如 actor 与 critic）合进一个进程、`spawn` 拆成多个句柄；训练与推理的共置是同一张卡上的两个进程，hybrid worker 里只有推理引擎的句柄。`ActorRolloutRefWorker` 三层（角色 / `TrainingWorker` / `BaseEngine`），RL 侧只调引擎的六七个方法，这就是本系列把训练器当黑盒的边界。rollout 是 `RolloutReplica`（等价一条 `vllm serve`）+ `vLLMHttpServer` + `LLMServerClient`；`_step_once` 九个阶段各一个 `marked_timer`，RL 算法全部在 `core_algos.py`。TransferQueue（元数据 + 存储）是 v1 能统一 sync 与 async 的前提——异步的本质是样本生产与消费解耦，解耦点就是这个 KV 存储；`ReplayBuffer.sample` 同一份代码两种节律。三家框架趋同的段落（服务化推理引擎、HF 张量流、缓冲、agent 函数）是这类系统的必然；不同的（抽象厚度、默认形态、staleness 控制点、修正是否默认、后端组合自由度）是取舍。

**必记**：

- 十二步：`train_batch` → `on_step_end` → `CheckpointEngineManager.update_weights`（naive）→ `ActorRolloutRefWorker.update_weights` → `wake_up(["weights"])` → `get_per_tensor_param`（all-gather）→ `BucketedWeightSender`（IPC + ZMQ）→ `update_weights_from_ipc` → `load_weights` → `set_global_steps` → `wake_up(["kv_cache"])` + `reset_prefix_cache` → agent loop 请求 → EngineCore decode（CUDA graph 地址未变）。
- 两个默认值决定形态：`trainer.v1.trainer_mode: sync`、`hybrid_engine: true`；trainer 只有一个（`use_v1` 已不起作用），rollout 只有 server 模式。
- 一个 worker = 一张卡 = 一个进程；placement group `STRICT_PACK`，每 bundle `{"CPU": 3, "GPU": 1}`（3 是 `max_colocate_count` 的默认值）。
- non-naive 同步七步：abort → 临时组包住 replica → 释放 KV → 建进程组 → send ∥ receive → finalize → 恢复 KV、resume。
- driver 在四处读回结果列：`_compute_old_log_prob`、`_compute_ref_log_prob`（改名写回）、`_compute_advantage`、`_compute_metrics`；模型输入不经过它。
- slime：只绑 Megatron + SGLang、参数透传、`train.py` 不到 200 行；AReaL：异步分离默认、准入端控制、官方 GRPO 示例打开 decoupled PPO（代码默认关）。

**常见误解**："共置是训练器和推理引擎在同一个进程里"——是同一张卡上的两个进程轮流用显存：hybrid worker 进程持有训练器、参考模型和推理引擎的句柄，推理权重与 KV 池在 vLLM 的 worker 进程里。另一个："选框架是选哪个更快"——三家在各自默认场景上吞吐接近，选的是取舍。

### 12. 第十二篇：配置、可观测与排障——从一张卡的比例到一条 hang 的排查

**核心问题**：凌晨两点告警：reward 曲线从上升变成平台，步时间没变，没有报错。十分钟内要判断是 staleness 涨了、是训推不一致、是某个沙箱池挂了导致 reward 全为零、还是权重同步漏了一部分参数。需要的每一个信号，在开训前有没有采集？

**结论**：开训前按六步推导——账 → 形态与配比 → 训练侧并行 → 推理侧并行 → 同步后端 → 异步参数——每一步的输出是下一步的输入，故障有一半是某一步的输出与实际不符；两个最常见的算错是"配比算完要用每侧自己的卡数重算两侧时间"与"配比算出的训练卡数要用显存再校验"。全步 MFU 的分母是全部 GPU（含 rollout 池与 RM 池）× 峰值 × 墙钟，看它与预期值的差、差拆到哪几项才有意义，优化顺序是先砍长尾、再看 decode 的并发、最后才是训练 MFU——与预训练相反。RL 的 checkpoint 多出缓冲、在飞 prompt、各实例版本、沙箱状态，verl 的做法是存训练状态，异步模式再存一份 TransferQueue：已完成的样本保留，在飞的 prompt 重发。确定性是调试模式：`full_determinism` 固定单个请求的采样和训练侧的算子，固定不住样本到达的顺序，所以回归测试用 `skip.rollout_tq` 回放同一批轨迹，只比训练侧。开训前的冒烟检查把故障表里能提前暴露的那几类在第 0 步就查掉，五项有先后依赖：权重同步校验（名字与字节对账、第 0 步与快照逐参数比、固定 prompt 的 greedy 对比）→ 同步形态下记一条训推一致性基线（之后的告警按相对它的阶跃设）→ 小配置确定性回归 → 恢复演练（量出每种故障的恢复时间）→ 告警演练（注入故障，确认告警能送到）。那十分钟是一棵决策树：先看 reward 按源、再看每实例版本、再看 `rollout_probs_diff`、再看 staleness + 长度 + 同步耗时，都正常，就可以排除这四个嫌疑、转去查算法；它只说明这些信号覆盖到的地方没坏，不能证明系统完全没问题。

**必记**：

- 算例一（32B、128 卡）：共置一步 ≈ 1500 s、$$f = 38\%$$ → `separate_async`，配比 650 : 440 ≈ 3 : 2，凑整 80 : 48，一步 ≈ 1170 s（1.28×），预期 MFU ≈ 20%；`parameter_sync_step = 2`，空转 2.5%。
- 算例二（671B、512 卡）：按时间 384 : 128 但训练侧每卡 84 GB 放不下 → 256 : 256；沙箱并发按 1300 s 的周期约 3800，周期 2600 s 时约 1900；同步 30–80 s，要不要与生成重叠看实测的 $$T_{sync} / (k T_{mb})$$。
- 瀑布（8B、64 卡，单位是全步 MFU 的百分点）：100 − 48.0（decode memory-bound）− 24.2（长尾）− 14.5（前向与训练未达峰值）− 0.1（切换 + 同步）≈ 13%；实测常在 8–10%。
- checkpoint：8B 128 GB 13 s、32B 525 GB 53 s、671B 10.7 TB 18 分钟——大模型必须异步保存。
- 确定性来源七项；`full_determinism` 是引擎级开关（Megatron 引擎没接），两次完整训练的曲线对不齐；不被 batch-invariant 覆盖的模型 `max_num_seqs: 1`。`actor.fsdp_config.batch_invariant` 只管 actor 前向与推理侧对齐。
- 排查顺序：数据（reward 按源、长度、filtered 计数）→ 版本（每实例 `global_steps`、同步耗时）→ 异步（staleness、clipfrac、被 drop 的长度）→ 实现（py-spy、NCCL 日志）；前三步各两分钟看面板。

**常见误解**："reward 为 0 说明环境出错了"——0 是合法 reward，服务应返回错误码而不是 0，否则沙箱池挂了看起来就是"模型变差了"。另一个："先 py-spy"——实现问题排在最后，先看不需要读代码的三步。

## 三、贯穿全系列的几条线

### 1. 长尾：从一个数字到一种形态的判据

[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)给出长尾的定义与量：最后一波里最长的回答多走 $$L_{max} - \bar L$$ 步，602 秒里 196 秒，且它不随卡数缩短——64 → 128 卡墙钟只降 35%，这是账里唯一不能用钱买的项。[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)把它变成形态的判据：异步 ≈ 共置 − 长尾，收益几乎全部来自这一项，$$f$$ 从 10% 到 70% 对应 1.07× 到 2.55×，共置对它线性敏感、异步不敏感。[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)给出共置的换挡阈值 $$f > 0.4$$ 至少换 `colocate_async`。

[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)是长尾的另一面：吞掉长尾的手段——部分 rollout、流式缓冲——各自带来 staleness 的长度偏置、重 prefill、分段的 $$\pi_{old}$$；`wait` 策略不丢长回答，但等的就是长尾，把异步的收益又还回去一部分。[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)把长尾的来源从回答长度换成环境耗时，$$f > 0.8$$，共置同步在《系统形态》的表里是 3013 秒对 613 秒，异步从优化变成必需。[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)的 MFU 瀑布里长尾是 −24.2 个百分点那一项，排在 decode memory-bound 的 −48.0 之后、任何训练侧优化之前——先砍长尾，与预训练的优化顺序相反。

### 2. 谁持有完整模型：字节账的一条暗线

[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的字节账说训练状态 $$16N$$ 均分后每卡 2 GB 不是问题，问题是推理权重副本每实例一份完整、KV 是集群显存的近两倍——"哪里放着一份完整的东西"从这里开始成为主线。[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)里它是同步慢的原因：朴素同步慢不是因为网络慢，是"全模型经过 rank 0 一张网卡并在它上面物化"；分桶让峰值显存与 $$N$$ 无关；增量同步的本质不是省字节，是没有任何 rank 持有完整模型，所以 0.5B 也快 1.3 倍、235B 快 21 倍且从 32B 到 235B 持平。

[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)里，两方都要"尽量大"的那块显存（KV 池 vs 训练状态 + 激活）只能换手，常驻的部分（CUDA graph 池、两套 NCCL 缓冲、allocator 保留段）谁也让不出去，它们挤掉的 KV 池才是共置最大的一笔代价；主机内存（32B/8 卡 525 GB，其中锁页的只有参考模型的 131 GB）停着训练状态在 CPU 上的那份完整拷贝。[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)的算例二把它变成配置约束：按时间算出的 384 : 128 在显存上放不下（训练侧每卡 84 GB），要取两个约束的交集——671B 这个规模显存约束几乎总是先到；pinned 内存要把 offload、decoupled 快照、异步 checkpoint 缓冲三者合算。

### 3. 版本号与 logprob 的份数：正确性的两根线

[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)记下一笔：多数框架默认重算旧策略 logprob，付 $$2N_a$$、4.5% 的时间，为的是训推不一致——推理引擎算出的 $$\log \pi$$ 与训练器的不同。[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)在同步的末尾加上 `set_global_steps`：同步是版本号唯一的推进点，同步失败一半而版本号推进了比同步慢危险得多。[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)把两根线接起来：staleness 按版本数算（$$s = \lfloor (\tau + w) / T_{int} \rfloor$$），版本号错一步全部统计错一步；修正的系统要求是 logprob 的份数——不重算 2 份，两种偏离都进比值、占掉裁剪区间；重算不加权 2 份，过期没有修；decoupled 3 份，两者都修——而部分 rollout 下重算是错的（分段的 behave 策略只有推理侧逐 token 记录的 logprob 才对），所以异步下要么不重算、让不一致直接进重要性比，要么用 decoupled 的三份。verl 的默认是重算而不加权，切到异步时要自己改。

[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)让轨迹跨的版本数更多（≈ 5），decoupled 接近必需；[《Agentic rollout》](/agentic-rollout-what-changes-on-the-gpu-side.html)还加了一种不是数值的不一致——token 序列本身不一致（重新 tokenize 不幂等、chat template 轮边界）。[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html)把版本号一路带到 TransferQueue 的 tag，让 trainer 能算 staleness；AReaL 的分歧点正在这里——版本对齐是 API 的一部分，官方示例默认用三份 logprob。[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)的十分钟决策树里，"每实例版本"是第二步，`rollout_logprobs_diff` 是第三步，正常时它应接近纯精度差 $$10^{-3}$$；故障表里"实例版本漂移"与"sleep / wake 后静默错误"都是这两根线的断点。

### 4. 配比按时间、且会漂

[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)结尾就说账是动态的：R1 一类的训练里回答长度从几百涨到上万，第一步适用的配比到第五百步可能让训练器空转一半。[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)给出同步时间对配比的约束：$$T_{sync} / (k T_{mb} + T_{sync})$$ 决定 $$k$$ 能开多细，同步越快 staleness 越低而不多付空转。[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)给出静态解 $$n_r / n_t = T_{gen} / T_{train}$$，强调按时间不按 FLOP（方向相反：FLOP 1 : 3、时间 2 : 1），并给出动态调的两条路——弹性 rollout 实例、训练池兼职 rollout（`HybridEngineMode`），后者意味着分离形态的训练池自己就是一个小共置系统。

[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)说 $$k$$ 与 staleness 的关系有两种计法（版本数 vs 参数距离），[《Agentic rollout》](/agentic-rollout-what-changes-on-the-gpu-side.html)算出 Agent RL 里 rollout : train 是 2 : 1 到 3.4 : 1，命中率越低越往 rollout 侧挪；[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)加进第三个配比变量——沙箱数，以及生成式 RM 这份额外的 GPU 负载。[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)把它们收成六步推导，并留下两个常犯的错：配比算完要用每侧自己的卡数重算两侧时间（一步是两侧的最大值，不是按比例缩短的总时间），以及用显存校验训练卡数。

### 5. 推理引擎的三个接口

[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html)划定边界：本系列只用推理引擎的三个接口——批量生成、让渡显存、加载权重——与它的吞吐特性。[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html#四样本怎样一条一条写进来server-模式)让"批量生成"变成 server 模式的持续服务，绕开单控制器的同步点。[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)是"让渡显存"：sleep / wake_up 按 `weights` / `kv_cache` 标签分区，`CuMemAllocator` 保虚拟地址，SGLang 的 `torch_memory_saver` 同一机制。[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)是"加载权重"：`load_weights` 接 HF 名字的张量流、按自己的 TP / EP 切出分片，加上 `reset_prefix_cache` 与版本号。[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)让"批量生成"再长出 OpenAI / Anthropic 兼容的一面，现成 harness 接进来，网关重建 token 序列。[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html)的结论是这三个接口在三家框架里写法趋同——是必然，不是 verl 的选择；[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)说趋势是 vLLM 与 SGLang 把它们做成一等 API，训练框架的适配层会变薄。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：RL 系统几个量的依赖关系：回答长度决定在飞 KV 与长尾占比，进而决定并发、形态、配比与 staleness，最后落到 logprob 的份数与修正
flowchart TB
    L["回答长度 $$\bar L$$ 与 $$L_{max}$$，随训练变长"] --> KV[在飞 KV 量]
    L --> F[长尾占比 f]
    KV --> C[单实例并发 c]
    U["gpu_memory_utilization 与常驻部分"] --> C
    C --> TG["生成吞吐时间 $$T_{thr}$$"]
    F --> TOPO[形态：sync / colocate_async / separate_async]
    TG --> R["配比 $$n_r : n_t$$"]
    TOPO --> S[staleness 分布]
    TS["同步时间 $$T_{sync}$$"] --> K[parameter_sync_step k]
    K --> S
    S --> LP["logprob 份数与修正：2 份 / 3 份、TIS / MIS、wait"]
```

| 概念 | 出现的篇 | 关系 |
|---|---|---|
| 两次同步与两道墙（t2、t3） | 01、03、04、06、08 | 01 给时间线与谁等谁<br/>03 是墙 ① 所在的同步 ①<br/>04 是墙 ② 所在的同步 ②<br/>06 是各种排法把墙的钱付在哪<br/>08 是拆掉墙之后要补什么 |
| 长尾 $$L_{max} - \bar L$$、$$f$$ | 05、06、07、08、10、12 | 05 定义与量<br/>06 变成形态判据<br/>07 给换挡阈值<br/>08 给吞掉它的代价<br/>10 换成环境方差<br/>12 进 MFU 瀑布 |
| decode 步 ≈ 36 ms、并发 $$c$$ | 05、07、09、12 | 05 建带宽模型<br/>07 说 `gpu_memory_utilization` 决定 $$c$$<br/>09 说长上下文让 KV 主导每步<br/>12 给推理侧并行配置的原则 |
| $$16N$$ 训练状态、KV 池、主机内存 | 04、05、07、12 | 04 算 bucket 峰值与 rank 0 物化<br/>05 算四份显存<br/>07 算换手与常驻<br/>12 用显存校验配比、合算主机内存 |
| HF 张量流 `(name, tensor)` | 04、07、11 | 04 给布局映射与跨机传输<br/>07 在共置下 all-gather + IPC<br/>11 落到 `get_per_tensor_param` 与 checkpoint engine |
| 版本号 `global_steps` | 04、08、10、11、12 | 04 说只在同步成功后推进<br/>08 按它算 staleness<br/>10 说轨迹跨约 5 个版本<br/>11 带到 tag<br/>12 是十分钟的第二步 |
| logprob 份数与 `rollout_probs_diff` | 01、04、05、08、11、12 | 01 说同一批 token 上挂三份 logprob<br/>04 说 FP8 量化是来源<br/>05 说重算为不一致而付<br/>08 给 2 / 3 份与 TIS / MIS<br/>11 在 `_compute_old_log_prob` 算差<br/>12 是十分钟的第三步 |
| 配比 $$n_r : n_t$$ | 04、05、06、10、12 | 04 给 $$T_{sync}$$ 对 $$k$$ 的约束<br/>05 说账动态<br/>06 给时间比与动态调<br/>10 加沙箱与 RM<br/>12 给六步与两个常错 |
| 部分 rollout（abort → update → resume） | 04、06、07、08、10、11 | 04 说同步时必须 abort 或 drain<br/>06 是异步的最后一档<br/>07 说续接要重 prefill<br/>08 算代价与分段 $$\pi_{old}$$<br/>10 说边界只能在轮间<br/>11 是 checkpoint engine 的七步 |
| 单控制器 + worker 组、TransferQueue | 02、03、11 | 02 给编程模型与两个代价<br/>03 给 TransferQueue、`ReplayBuffer` 与 server 模式<br/>11 给 `@register`、`_bind_worker_method`、`KVBatchMeta` 的实现 |
| 沙箱与环境服务 | 05、10、12 | 05 说八成 token 来自环境、加一列 CPU·小时<br/>10 算环境账与配比<br/>12 进 checkpoint、故障表与平台要求 |

Table: 贯穿各篇的概念及其关系（编号同开头的全景图）

### 6. 全系列的对象总表

各篇各有一张「这一篇新引入的东西住在哪、活多久」的表。把它们合起来，一个 RL 后训练作业从头到尾只有下面这些对象——每一篇其实都在改其中一到两行的归属或寿命：

| 对象 | 谁持有 | 在哪一侧 | 活多久 | 哪一篇管它 |
|---|---|---|---|---|
| 训练状态（verl 的 FSDP 默认 fp32 参数 + fp32 梯度 + Adam 两个动量；Megatron 是 bf16 参数加 fp32 主参数与 Adam 状态） | 训练器（FSDP 或 Megatron） | 训练侧，按 DP / TP / PP 切片 | 整个作业（梯度只活一步） | [《负载画像》](/rl-step-ledger-flops-bytes-seconds.html) 算它<br/>[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) 换手<br/>[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html) 用它校验训练卡数 |
| 推理引擎的权重副本 | 推理引擎 | 推理侧，按推理 TP / EP 切片 | 整个作业，每步被整体覆写一次 | [《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html) |
| KV 池 | 推理引擎的块管理器 | 推理侧 | 整个作业；共置下每步释放再重建 | [《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) 的换手<br/>[《Agentic rollout》](/agentic-rollout-what-changes-on-the-gpu-side.html) 的跨轮驻留 |
| 参考模型权重 | ref worker | 常驻 CPU，算 KL 时搬上卡 | 整个作业 | [《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)、[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) |
| CUDA Graph 池、两套 NCCL 缓冲、CUDA context | 两套引擎各一份 | 卡上，谁也让不出去 | 整个作业 | [《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)（第三层代价） |
| 主机内存里的训练状态副本（可换页） | FSDP / Megatron 的 offload | CPU 内存 | 整个作业 | [《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)；[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html) 要和 checkpoint 缓冲、decoupled 快照合算 |
| 一波 rollout 的在飞请求与它们的 KV | 推理引擎的调度器 | 推理侧 | 一波生成；部分 rollout 下跨步存活 | [《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html) |
| 回答 token + 采样时的 logprob + 生成版本号 | 推理引擎产生，存进样本 | CPU 内存（TransferQueue） | 一步；异步下进缓冲可活 $$k$$ 步 | [《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)、[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)、[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html) |
| 重算的 logprob、参考 logprob、decoupled 的第三份 | 训练器的前向 | 训练侧 | 一步 | [《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html)、[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)、[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html) |
| 上一版权重的 CPU 快照 | `DetachActorWorker` | CPU 内存 | 一步到整个作业 | [《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)（增量 diff）、[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)（decoupled） |
| 一次同步的中间对象（完整张量、bucket、量化 scale、IPC handle） | checkpoint engine | 两侧 | **一次同步之内** | [《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html) |
| 沙箱容器与它的会话 | 沙箱网关 | CPU 集群，几千个 | 一条轨迹 | [《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html) |
| replay buffer 里的组、三类淘汰计数 | driver 的 `ReplayBuffer` | driver | 组：入队到取出或淘汰<br/>计数：整个作业 | [《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)、[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)、[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html) |
| 权重版本号 `global_steps` | 推理 server | 推理 server，并随样本走 | 整个作业，每步加一 | [《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)、[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)、[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html) |
| checkpoint（训练状态 + 数据进度 + 样本缓冲 + 在飞 prompt + 版本号） | 训练器与 driver | 持久存储 | 跨作业 | [《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html) |

Table: 全系列的十五类对象：谁持有、在哪一侧、活多久、哪一篇管它

这张表能直接读出四条结论，它们是各篇合起来才看得见的：

1. **寿命只有四档**：整个作业、一波 rollout、一步、一次同步之内。跨档的只有三个特例——部分 rollout 的在飞轨迹、异步下滞留在缓冲里的样本、上一版权重的 CPU 快照。前两个是 RL 的 checkpoint 比预训练多存的东西；快照每个同步周期重新存一份，不用进 checkpoint。
2. **「在哪一侧」只有五个取值**：训练侧、推理侧、CPU 内存、CPU 集群、持久存储。整个系列讲的就是对象在前两者之间**换手**（《共置》）、在前两者之间**复制**（《权重同步》），以及 CPU 内存怎样同时充当中转站（offload、快照、样本队列）和瓶颈。
3. **同一个模型的权重在系统里同时存在四到五份**：训练分片、推理副本、参考模型、offload 到 CPU 的那份，开了 decoupled 或增量同步时还有上一版的快照。这是 RL 系统的显存账与纯训练、纯推理最根本的差别——也是为什么「两边都要尽量大」这件事在这里无解，只能换手。
4. **每步都在动的只有三行**：训练状态换手、新权重覆写推理副本、样本进出缓冲。其余十二行要么常驻整个作业，要么在一次同步内就消失。所以「优化一个 RL 后训练系统」几乎总是在优化这三行——这也解释了为什么有四篇（《权重同步》《共置》《异步与 off-policy》《Agentic rollout》）都在讲同一件事的不同侧面。

## 四、常见误区

| 误区 | 为什么错 | 正确的说法 | 出处 |
|---|---|---|---|
| RL 就是在训练循环里多调一次 generate | 生成是完整的 serving 作业：请求、批、KV 池、独立的权重副本 | 三个作业的瓶颈、显存主体、并行配置都不同，不能简单放在一组卡上一起跑；中间隔着两道墙 | [《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html) |
| 权重同步慢是网络带宽不够 | 朴素路径让全模型经 rank 0 一张网卡并在它上面物化 | 235B 全量 246–266 s 大部分与网络无关；多源 / 增量才是解 | [《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html) |
| 增量同步省的是传输字节 | 0.5B 上也快 1.3 倍，字节比例解释不了 | 省的是"没有人持有完整模型"——全量 all-gather 与 rank 0 物化消失 | [《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html) |
| 训练 FLOP 占一半，所以 RL 的瓶颈在训练 | decode 是 memory-bound、MFU 个位数，时间不按 FLOP 分 | 时间上生成占四分之三，效率由 rollout 决定 | [《负载画像》](/rl-step-ledger-flops-bytes-seconds.html) |
| 加卡就能按比例缩短 rollout | 长尾取决于最长那条序列，不取决于卡数 | 64 → 128 卡墙钟只降 35%，长尾 196 s 一秒不少 | [《负载画像》](/rl-step-ledger-flops-bytes-seconds.html) |
| 全步 MFU 越高系统越好 | PPO 多出的价值模型 FLOP 是"好算的活"，MFU 升、墙钟也升 | 看墙钟，MFU 只是分母的注脚（13.3% → 18.1%，墙钟 +22%） | [《负载画像》](/rl-step-ledger-flops-bytes-seconds.html) |
| 分离比共置省时间 | 两池同步地轮流，任一时刻只有一个池在干活 | 同步分离 1500 s 比共置 810 s 更差；分离的价值只在重叠 | [《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html) |
| rollout : train 按 FLOP 配 | FLOP 上训练是生成的 3 倍，时间上生成是训练的 2 倍 | 按时间配，异步 2 : 1；且随回答变长而漂 | [《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html) |
| 共置的代价是显存切换的秒数 | 任何合理配置下切换只有约 3% 或更少 | 更大的一笔是 KV 池只有半张卡：0.5 让 8B 生成 602 → 745 s | [《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) |
| sleep 之后 CUDA graph 要重捕获、KV 块表要重建 | vLLM 只摘物理页、虚拟地址不变 | 图、模型对象、块表都幸存，buffer 由 vLLM 自己恢复；调用方要做的是把每个参数重写一遍、重置 prefix cache | [《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) |
| 异步的代价只是"样本过期一点" | staleness、训推不一致、缓冲淘汰三者机制不同、信号不同 | 在 reward 曲线上不可分，要事前记录三组信号 | [《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html) |
| drop 掉过期样本是中性的随机丢弃 | staleness 与回答长度正相关 | drop 系统性地丢长回答；用 wait 或放宽阈值（部分 rollout 不改变整条的跨度） | [《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html) |
| 开了前缀缓存，多轮的 prefill 就是线性的 | 命中要 KV 块还在显存；等环境的 30 秒里被逐出 | 默认配置下接近全重算（1600 s 对 160 s）；KV 卸载是出路 | [《Agentic rollout》](/agentic-rollout-what-changes-on-the-gpu-side.html) |
| reward 为 0 就是环境出错 | 0 是合法 reward | 服务应返回错误码；reward 要按源分组监控 | [《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html) |
| 测试没过就给 0 分 | 沙箱没起来、镜像没拉到，测试也会没过 | 先分是谁的错：模型的错记 0 分，平台的错作废重跑、单独计数 | [《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html) |
| 在模型用过的沙箱里直接跑测试 | 测试文件、依赖、运行环境都可能被模型改过 | 换一个干净的沙箱，只带过去源码的补丁 | [《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html) |

Table: 常见误区与正确说法

## 五、通关自测

### A. 判断与计算（10 题）

1. 严格 on-policy 的 8B 推理场景：生成 602 s、参考与旧策略前向 72 s、训练 136 s、权重同步 0.6 s，再假设打分走代码沙箱要 60 s。两道墙各在哪个时刻、谁在等什么？各自空等多久？

   <details markdown="1"><summary>答案</summary>

   墙 ① 在 t2（同步 ①）：训练器从 t0 空到 t2，等这一步的样本全部生成（602 s，由最后一条回答决定）并打完分（60 s），约 662 s。墙 ② 在 t3（同步 ②）：推理引擎从 t1 空到下一步的 t0，等打分、前向、训练与同步，约 60 + 72 + 136 + 0.6 ≈ 269 s。rollout 只指生成，墙 ① 等的是生成加打分；规则奖励时打分几乎不占时间，墙 ① 就是生成的 602 s。见[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html)。

   </details>

2. 8B 模型 GRPO，$$B = 256$$、$$G = 32$$、$$P = 500$$、$$\bar L = 4\text{K}$$，重算旧策略、规则奖励：回答 token 数、前向要过的 token 数、一步 FLOP 各多少？生成占多少？

   <details markdown="1"><summary>答案</summary>

   $$S = 8192$$ 条；$$T_{resp} = 8192 \times 4096 = 3.36 \times 10^7$$；$$T_{all} = 8192 \times 4596 = 3.77 \times 10^7$$；FLOP $$\approx 12 \times 8.03 \times 10^9 \times 3.77 \times 10^7 = 3.6$$ EFLOP；生成 $$2N_a T_{resp} = 0.54$$ EFLOP，约 15%——序列数与[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的基线相同，token 减半、FLOP 减半，比例不变。

   </details>

3. 一张 H200（141 GB、4.8 TB/s），$$\eta_{bw} = 0.6$$，KV 池填满：一个 decode 步多少毫秒？比 H100 的 36 ms 长还是短，为什么吞吐反而更高？

   <details markdown="1"><summary>答案</summary>

   $$0.9 \times 141 / (4.8 \times 0.6) \approx 44$$ ms，比 36 ms 长——显存涨了 76%、带宽只涨 43%，每步读的字节更多；但一步里在飞的序列多 76%，每卡 token/s 更高。decode 步时间由容量 / 带宽决定，与模型无关。

   </details>

4. 32B、vLLM TP = 2、$$P = 1\text{K}$$、$$\bar L = 8\text{K}$$、$$k_{kv} = 256$$ KiB：`gpu_memory_utilization` 0.9（独占）与 0.5（共置默认）下单实例并发各多少？

   <details markdown="1"><summary>答案</summary>

   每条在飞 $$(1\text{K} + 4\text{K}) \times 256$$ KiB ≈ 1.3 GB；0.9：$$2 \times 80 \times 0.9 - 66 = 78$$ GB → $$c \approx 58$$；0.5：$$2 \times 80 \times 0.5 - 66 = 14$$ GB → $$c \approx 10$$。并发差近 6 倍、波数差近 6 倍——32B 共置下这个比例不开到 0.7 以上不可用，这是[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)"该换分离"的第一个信号。

   </details>

5. 某配置全部卡上 $$T_{gen} = 1000$$ s、长尾占比 $$f = 0.7$$、$$T_{train} = 300$$ s：异步相对共置的加速约多少？异步的一步墙钟是多少？

   <details markdown="1"><summary>答案</summary>

   $$1 / (1 - 0.7 \times 1000 / 1300) = 1 / (1 - 0.538) \approx 2.2\times$$；验算：共置 1300 s，异步 $$= T_{thr} + T_{train} = 300 + 300 = 600$$ s，$$1300 / 600 \approx 2.2$$。省下的 700 s 正是长尾。

   </details>

6. 接上题，64 张卡：异步形态与一步流水的最优配比各是多少？

   <details markdown="1"><summary>答案</summary>

   异步按 $$T_{thr} : T_{train} = 300 : 300 = 1 : 1$$ → 32 : 32；一步流水的长尾不随卡数缩短，解 $$300 \times 64 / n_r + 700 = 300 \times 64 / (64 - n_r)$$，得约 47 : 17。长尾越重，一步流水的配比越偏向 rollout 侧，而它仍要等长尾——这是[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)说一步流水"几乎和共置一样敏感"的另一面。

   </details>

7. Qwen3-235B-A22B 用朴素 NCCL 广播同步，训练侧是 verl 的 VeOmni 引擎（默认 `mixed_precision: true`，参数 fp32，线上 $$4N$$ = 940 GB）：单张 400 Gb/s 网卡的理论下界与按实测有效带宽 8–10 GB/s 的传输时间各多少？verl 实测的 246–266 s 多出来的是什么？

   <details markdown="1"><summary>答案</summary>

   理论 $$940 / 50 = 18.8$$ s；按 8–10 GB/s 是 94–118 s；实测 246–266 s 里多出的 130–170 s 是全模型 all-gather 与 rank 0 物化——与网络无关的固定开销。同一模型 `delta_sharded` 是 11.4–14.9 s；换成 Megatron 训练侧、bf16，经 rank 0 是 21.7 s，分片直写 6.35 s。

   </details>

8. 异步形态，全量同步 $$T_{sync} = 20$$ s、一个 mini-batch 训练 $$T_{mb} = 100$$ s：$$k = 1, 2, 5$$ 时 rollout 池的空转各多少？换增量同步 8 s 后 $$k = 1$$ 是多少？

   <details markdown="1"><summary>答案</summary>

   $$T_{sync} / (k T_{mb} + T_{sync})$$：$$k = 1$$ 20 / 120 ≈ 17%；$$k = 2$$ 20 / 220 ≈ 9%；$$k = 5$$ 20 / 520 ≈ 4%；增量 8 s、$$k = 1$$：8 / 108 ≈ 7%。同步越快 $$k$$ 能越小（staleness 越低）而不多付空转。

   </details>

9. 同步间隔 $$T_{int} = 200$$ s，忽略缓冲等待，回答 4K / 16K / 32K 的生成用时约 80 / 320 / 640 s：各自的 staleness 是多少？`max_off_policy_threshold = 2` 配 `drop` 会丢掉哪些？

   <details markdown="1"><summary>答案</summary>

   $$s = \lfloor \tau / T_{int} \rfloor$$ = 0 / 1 / 3；32K 的回答全部被 drop，训练看到的长度分布被截断——不是随机丢样本，是按长度筛。换 `wait`（训练器等）或放宽阈值；部分 rollout 帮不上，verl 的跨度从 prompt 提交时算起，续接几次都不变。

   </details>

10. Agent 任务：1000 个任务 × $$G = 4$$ × 30 轮，每次执行 20 s × 2 核，每轮生成 10 s，目标 20 分钟完成一步：容器执行次数、CPU·小时、可释放与有状态两种沙箱的并发数各多少？

    <details markdown="1"><summary>答案</summary>

    执行 $$4000 \times 30 = 12$$ 万次；CPU $$120000 \times 20 \times 2 / 3600 \approx 1333$$ 核·小时；可释放：$$120000 \times 20 / 1200 = 2000$$ 个；有状态：轨迹墙钟 $$30 \times (10 + 20) = 900$$ s，$$4000 \times 900 / 1200 = 3000$$ 个。有状态比可释放多一半——沙箱在等模型生成的 10 秒里空转。

    </details>

### B. 跨篇综合（5 题）

1. 8B 推理场景从 `sync` 换成 `colocate_async`：省下的是哪一部分时间、要改多少代码？新付出的三笔账各来自哪一篇？

   <details markdown="1"><summary>答案</summary>

   [《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)：省的是训练器等长尾的 196 s，rollout 与训练仍在同一组卡上轮流；代码上只多 `abort` / `resume` 与一个预热。[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)：prefix cache 每步重置，被中断的序列续接时已生成前缀要重 prefill。[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)：重 prefill 每次同步约一步 FLOP 的 4%、一步 4 次约 15%；一条序列由几个版本生成，$$\pi_{old}$$ 必须用推理侧 logprob，训推不一致也就进了重要性比；`drop` 策略偏向短回答。

   </details>

2. 32B 在 8 卡共置，`gpu_memory_utilization` 只能开到 0.5、`timing_s/gen` 占步时间七成：先调什么？调不动后换分离，新增哪几笔账？

   <details markdown="1"><summary>答案</summary>

   《共置》：先开训练侧 param + optimizer offload、缩 `cudagraph_capture_sizes`，把比例提到 0.7–0.85（8B 上 745 → 610 s 的差）；步与步之间 OOM 时有时无、长尾占四成以上、卡数上百是换分离的信号。换分离后：[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)的跨机同步（32B 按 fp32 131 GB 全量 14–18 s、增量 11–12 s；同步形态下占步时间 10% 以上就上增量）；《系统形态》的配比（按时间定、会漂）与至少一步 off-policy；换来 KV 池开到 0.9、CUDA graph 常驻无所谓、两侧并行配置独立。

   </details>

3. 671B MoE 的 RL 任务：为什么共置几乎不可能、权重同步必须多源或增量、同步频率 $$k$$ 不能小？

   <details markdown="1"><summary>答案</summary>

   [《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)：训练状态 10.7 TB、推理 FP8 671 GB 要 32 卡一个实例，FLOP 与字节脱钩。《共置》：两侧的 PP、TP 切法不同，一张推理卡要的层和专家散在多个训练 stage 上，每步都要重切；共置能跑但同步几十秒，多数团队分离。《权重同步》：朴素同步 671 GB 经 rank 0 30–80 s，对约 1000 s 的步是 3%–8%；推理侧保持 FP8 只能走全量，要快就把推理侧换成 bf16，用分片直写（外推 8–9 s）或增量（外推 12–15 s）。[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)：按时间的配比 384 : 128 在显存上放不下 → 256 : 256；$$T_{sync}$$ 大则 $$T_{sync} / (k T_{mb} + T_{sync})$$ 要 $$k$$ 不小才能把空转压住。

   </details>

4. Agent RL 里为什么沙箱执行到一半时不能做部分 rollout，这怎样反过来要求 decoupled PPO？AReaL 在这一点上与 verl 差在哪？

   <details markdown="1"><summary>答案</summary>

   [《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)：一条轨迹的"在飞"可能是沙箱正在跑测试，推理引擎侧无请求可 abort，沙箱执行不可中断续接（状态在容器里），所以能切的只有生成中与两轮之间；轨迹墙钟 800 s 对同步间隔 150 s，跨约 5 个版本。《异步与 off-policy》：分段的 behave 策略只能用推理侧逐 token 记录的 logprob，重算是错的；staleness 大且分段，要 3 份 logprob（behave / prox / $$\theta$$）的 decoupled 修正。[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html)：AReaL 把 interruptible generation 当引擎的一等能力、示例配置打开 decoupled、准入端控制 staleness，系统与算法一起设计；verl 是 `separate_async` + `bypass_mode=false` + `wait` 近似它，选项要用户自己配对。

   </details>

5. 一次 `update_weights` 之后 reward 掉到随机水平、没有报错：链路上哪些东西可能漏了？在《verl 源码导读》的十二步里哪一步加校验最便宜？

   <details markdown="1"><summary>答案</summary>

   《共置》：level 2 sleep 丢掉全部模型参数，buffer 由 vLLM 自己恢复，所以同步漏写任何一个参数，它就停在未定义的内容上，没有报错。《权重同步》的"权重之外的权重"：量化 scale、MTP 草稿、LoRA 合并态、tied embeddings、MLA 吸收后的张量、prefix cache 与外挂 connector。《verl 源码导读》：在 #8 `load_weights` 完成后、#7 末尾 `set_global_steps` 推进版本号之前加校验。最便宜的是名字与字节对账：收到的参数名与推理模型自己的 `named_parameters()` 求差集，差集就是漏掉的。更彻底的是第 0 步逐参数与快照比。传输的校验和只查得出字节损坏，查不出漏了谁。《配置、可观测与排障》：同步失败必须回滚版本号或强制重同步，否则 staleness 统计全错、`rollout_probs_diff` 持续偏大。

   </details>

### C. 面试题（8 题）

1. 给你一个 RL 后训练任务（模型规格、卡数、任务形态），你怎么决定共置、分离还是异步？给出判据与数字。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先算账：三段时间 $$T_{thr}$$ / $$T_{tail}$$ / $$T_{fwd}$$ / $$T_{train}$$、长尾占比 $$f$$、KV 与并发；(2) $$f < 0.3$$、≤ 64 卡、7B–32B → 共置同步，异步收益 < 1.3× 不值得引入 staleness；(3) $$f > 0.4$$ 先 `colocate_async`（两行代码吃长尾），卡数上百、需要两套并行配置、MoE、Agent → `separate_async`；(4) 异步 ≈ 共置 − 长尾，收益 $$\approx 1 / (1 - f \cdot T_{gen} / (T_{gen} + T_{train}))$$；(5) 配比按时间不按 FLOP，算完用每侧卡数重算、再用显存校验；(6) 从同步开始，每加一档拿 reward 曲线对照。
   **追问方向**：同步分离为什么更差；卡越多为什么越该分离；配比漂了怎么动态调（`timing_s/gen`、`enable_switch`）。
   **好答案与一般答案的区别**：一般答案说"大模型分离、小模型共置"；好答案先算出 $$f$$ 与各种排法的墙钟，再分开说「不等长尾」和「分两个池」各买到什么。

   </details>

2. RL 后训练的 GPU 利用率为什么常常只有 10–20%？能优化到多少，杠杆在哪？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 一步里生成是 memory-bound 的 decode，每步把整块 HBM 读一遍约 36 ms，MFU 个位数，时间占四分之三；(2) 全步 MFU 是时间加权：8B 推理场景上限 13%，瀑布 −48.0（decode）−24.2（长尾）−14.5（前向与训练未达峰值）−0.1（切换 + 同步）个百分点；(3) 三个杠杆：生成时训练器不闲着（分离 / 异步）、砍长尾（部分 rollout、异步）、提高 decode 带宽效率（更大的 $$c$$：FP8 权重、MLA、`gpu_memory_utilization`）；(4) FLOP 一侧没有杠杆，能省的只有旧策略重算的 $$2N$$；(5) 优化顺序与预训练相反：先长尾、再并发、最后训练 MFU；(6) 看墙钟不只看 MFU（PPO 的 MFU 更高但更慢）。
   **追问方向**：为什么 decode 步时间与模型大小无关；卡数翻倍为什么只快 35%；Agent 场景 prefill 为什么可能比 decode 贵。
   **好答案与一般答案的区别**：一般答案说"推理慢"；好答案给出带宽模型、把损失拆成瀑布、说清哪一项能用什么手段拿回来。

   </details>

3. 训练器与推理引擎共置在同一张卡上，显存是怎么管理的？代价在哪？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 两方各要"尽量大"的一块（KV 池 vs $$16N$$ + 激活），每步换手两次；(2) 三种让渡：搬到 CPU（FSDP offload、sleep level 1）、丢弃再重建（level 2 权重、KV 池）、不动（CUDA graph 池、NCCL 缓冲）；(3) vLLM 用 cuMemUnmap / cuMemMap 摘物理页保虚拟地址，CUDA graph、模型对象、KV 块表不重建，按 tag 分开唤醒；(4) 顺序（verl v0.10.0 默认）：退出 `train_mode` 时参数 + 优化器状态 D2H → empty_cache → wake weights → 参数分片逐个 H2D、all-gather + IPC 同步 → wake kv_cache → reset_prefix_cache；(5) 搬运 32B/8 卡 9 s、< 3%；更大的代价是 KV 池被常驻部分挤掉（0.5 → 0.85 差 22% 生成时间）、主机内存 525 GB（锁页 131 GB）、两个 allocator 的碎片与 `expandable_segments` 冲突。
   **追问方向**：level 1 与 2 什么时候各用；为什么先挂权重再挂 KV 池；`engine.wake_up` 与 `collective_rpc("wake_up")` 的坑；何时换分离。
   **好答案与一般答案的区别**：一般答案说"offload 到 CPU"；好答案说出虚拟地址不变这一步为什么关键，并指出代价不在切换秒数而在 KV 池上限。

   </details>

4. 新权重从训练器进推理引擎，每步怎么做？大模型上怎么加速？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 两半：布局（分片 → HF 名字与形状的张量流，Megatron-Bridge 拆交错 QKV、拆 gate / up、专家编号；FSDP 只需 concat）与传输（IPC / NCCL 广播 / NIXL、Mooncake 环 / `sharded_nixl` 分片直写 / 经 CPU P2P / checkpoint 中转）；(2) 分桶（默认 2048 MB）双缓冲，峰值与 $$N$$ 无关；(3) 朴素路径全模型经 rank 0，加训练卡不会变快；(4) 加速三招：分片直写（每张网卡各发自己那片，MoE 专家天然点对点，235B 21.7 → 6.35 s）、量化传输（字节减半，scale 一起传）、增量（bit-exact diff、稀疏 gather，32B–235B 持平 12–15 s，MoE 每步只变 0.02–0.05%），FP8 副本用不了第一招和第三招；(5) 正确性：同步时 abort 或 drain、权重之外的权重、版本号只在成功后推进。
   **追问方向**：为什么中间要过一遍"完整"，`sharded_nixl` 怎样绕开；异步下同步频率与 staleness 的关系（bubble 公式）。
   **好答案与一般答案的区别**：一般答案说"NCCL 广播"；好答案把布局与传输分开，说出"谁持有完整模型"才是慢的原因。

   </details>

5. 异步 RL 引入了哪些问题？系统要为算法修正提供什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 三个来源：staleness（时间）、训推不一致（实现，同步下也有）、缓冲淘汰（筛选）；(2) staleness 与长度正相关，`drop` 偏短，`wait` 不丢但要等，部分 rollout 让同步不等长回答、但不改变跨度且要重 prefill；$$s \le 2$$–4 配修正基本无损；(3) logprob 份数：重算 2 份、不重算 2 份、decoupled 3 份（behave / prox / $$\theta$$），verl 用 CPU 快照切换、AReaL 的示例默认打开；verl 默认重算但不乘权重，切到异步要自己开 `rollout_is`；(4) 不一致量级 $$10^{-3}$$ / FP8 $$10^{-2}$$ / MoE 路由翻转 > 1，TIS 截断或 MIS 屏蔽，MoE 路由回放；(5) 系统要存：每 token 推理侧 logprob 与版本、每 batch 的 staleness 分布、各类淘汰计数、被 drop 的长度分布——`rollout_logprobs_diff` 在同步下就开着作基线；(6) $$k$$ 越大同步越少、版本数意义的 staleness 越小但每版本变化更大。
   **追问方向**：消费端与准入端控制 staleness 的差别；流式"先短后长"的顺序效应；异步 checkpoint 恢复的语义（重发在飞、reward 断点）。
   **好答案与一般答案的区别**：一般答案说"用重要性采样修正"；好答案把三个来源分开、说清每种修正需要哪几份 logprob、哪些信号必须事前记。

   </details>

6. Agent RL 的基础设施与单轮 RL 有什么本质不同？集群怎么配？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) rollout 变成分布式系统：推理服务 + agent loop 协程 + 工具网关 + 沙箱集群 + reward 服务 + 缓冲；(2) 账的组成变了：八成 token 来自环境（不进 loss 但过前向反向，训练 FLOP 反而更多）、prefill 与 decode 并列、加一列 CPU·小时；(3) 前缀缓存从省显存变成省 FLOP（十倍），但 KV 驻留决定命中率，默认接近全重算，KV 卸载是出路；粘性路由是前提；(4) 沙箱有状态、隔离高于 CI（沙箱边界 = reward 边界）、镜像按任务；判分换干净的沙箱，平台的错不记 0 分；沙箱数是第三个配比变量，CPU 机器数可以是 GPU 的十倍，钱占多少看任务；(5) 长尾来自环境方差 $$f > 0.8$$，异步必需，沙箱执行中不能中断，轨迹跨约 5 个版本；(6) 服务化让现成 harness 直接接进训练（uni-agent 网关重建轨迹）；token 连续性是新的训推不一致。
   **追问方向**：核心问题的数字（8 万次、667–1300 CPU·h、1300–1800 沙箱）；生成式 RM 为什么是第四个 GPU 负载、`separate_async` 下为什么必须独立池；reward hacking 的系统侧。
   **好答案与一般答案的区别**：一般答案讲"多轮工具调用的 loop"；好答案把环境账、KV 驻留与沙箱配比算出来，指出三段都重、外加一个 CPU 集群。

   </details>

7. 讲讲 verl 的架构：单控制器、worker 组、三种形态怎么共用一套代码？与 slime、AReaL 的分歧在哪？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) HybridFlow：算法数据流在 driver，`_step_once` 按阶段调各 worker 组（取样与 advantage 在 driver 上做，权重同步在 `on_step_end` 钩子里）；`@register` 挂属性、`_bind_worker_method` 生成"切 / 发 / 收"的组方法、`nd_compute(mesh)` 让 FSDP / Megatron 共用分发；(2) 形态只在资源池映射与几个钩子：共置是训练进程与推理引擎进程在同一张卡上轮流用显存，分离是另起 standalone 池，`sync` → `colocate_async` 只多 `abort` / `resume`；(3) rollout 是 server 模式的 `RolloutReplica` + `vLLMHttpServer` + 粘性客户端；(4) TransferQueue 让控制器只拿 `KVBatchMeta`，是同步与异步统一的解耦点，`ReplayBuffer.sample` 一份代码两种节律；(5) checkpoint engine：naive 同卡 IPC、vLLM 原生后端、其他后端七步；(6) slime 赌"少一层抽象"（只绑 Megatron + SGLang、参数透传），AReaL 赌"异步是主线"（准入控制、decoupled）；三家趋同的四段是必然。
   **追问方向**：一个参数的十二步；`engine.wake_up` 与 `collective_rpc` 的差别；driver 在哪几个阶段读回张量、读的是哪些列；为什么两次完整训练做不到 bitwise 对齐。
   **好答案与一般答案的区别**：一般答案背目录结构；好答案能说出形态切换落在哪一层、共置在代码里是什么形状、以及哪些设计是必然哪些是取舍。

   </details>

8. 上线一个持续两周的 RL 任务，你会监控什么、怎么设计 checkpoint、出问题怎么排？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 按篇各一组指标：三段 `timing_s/*` 与全步 MFU（分母含全部 GPU）、`response_length` 分布与 clip_ratio、`timing_s/gen` 占步时间的比例、切换点显存、`update_weights` 耗时与每实例 `global_steps`、staleness 分布与 `rollout_probs_diff`、被训练样本长度 vs 生成长度、环境耗时与按源分组的 reward、MoE 的 `max_vio`；(2) checkpoint 多出缓冲、在飞 prompt、各实例版本、沙箱状态；verl 的异步模式连 TransferQueue 一起存，已完成的样本保留、在飞的重发；671B 10.7 TB 写 18 分钟必须异步；(3) 确定性作为调试模式：端到端对不齐，回放同一批轨迹、只比训练侧；(4) 排查顺序：数据 → 版本 → 异步 → 实现，前三步看面板各两分钟；(5) 十分钟决策树：reward 按源 → 每实例版本 → `rollout_probs_diff` → staleness + 长度 + 同步耗时 → 都正常交给算法；(6) 典型故障：跨引擎 NCCL hang、同步中途 OOM、sleep 后静默错误、沙箱泄漏、Ray 对象存储溢出、DAPO 过滤饥饿。
   **追问方向**：reward 为 0 与错误码的区别；`_reissue_inflight_prompts` 为什么让 staleness 归零；异质 gang 对调度器的要求。
   **好答案与一般答案的区别**：一般答案列监控项；好答案说出每个信号对应哪个嫌疑、为什么开训前不接进面板那十分钟就变成一小时。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出各篇各讲什么；知道三个作业与两道墙、$$12N$$、36 ms、共置 / 分离 / 异步、sleep / wake、`delta_sharded`、staleness、TransferQueue 这些名词 |
| 掌握 | A 组能不翻书算出 8 题以上<br/>B 组能说出每题用了哪几篇的什么<br/>拿到一个 RL 任务的配置能算出三段时间、长尾占比、推荐形态与配比、全步 MFU 预期值，并解释它的利用率为什么是这个数 |
| 能教人 | C 组每题能给出全部要点并预判追问<br/>能解释各篇的反直觉结论（同步分离更差、切换不是共置的代价、同步慢与网络无关、drop 偏短、开了前缀缓存 prefill 仍接近二次）为什么成立<br/>能在 verl 里定位并修改显存让渡、权重同步、异步控制、agent loop 中的任一段 |

Table: 掌握程度的判据

通关标准：A 组至少 8 题、B 组至少 4 题、C 组每题能说出一半以上要点。这对应总纲的三种能力——算账（《负载画像》《系统形态》《配置、可观测与排障》）、实现（[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)、《样本通路》《权重同步》，以及《共置》到《verl 源码导读》）、运维（《异步与 off-policy》《配置、可观测与排障》）。没过的部分回到[第二章](#二逐篇回顾)对应那一篇的"必记"，再回该篇正文。

## 六、下一步

Ray 前置篇之后，主线讲的是在线 RL 后训练的**系统**：生成、打分、训练三段怎样共享 GPU、怎样同步、怎样调度。趋势每条对应一篇：

1. **推理引擎的 RL 接口在标准化**：sleep / wake、按 tag 分区、`update_weights_from_*`、版本号、abort / resume 成为一等 API；
2. **权重同步向"没有完整模型"收敛**：增量、多源、点对点；
3. **异步成为大规模任务的默认**：准入控制与 decoupled loss 内建；
4. **环境成为公司级平台**：训练与部署用同一个 agent；
5. **可观测的对象从训练器扩到整个循环**。

机制层已经稳定，实现层还在每个版本变——读者拿到的应该是前者。

以下方向与它紧邻，但不在范围内：

- **RL 算法本身**：目标函数、PPO / GRPO 及其变体、奖励模型、可验证奖励、Agent RL 的公式与 mask。它们是算法地图 L5 的[《后训练：从 SFT 到可验证奖励》](/post-training-from-sft-to-verifiable-rewards.html)（八篇）；本系列只使用"一步里生成多少 token、要几个模型、样本怎样进 loss"这些结论，[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)讨论 off-policy 修正时只讨论它对系统的要求，不评价它对效果的影响。
- **训练引擎内部**：并行策略、FSDP / Megatron 的实现、分布式 checkpoint 的格式、容错与弹性。它们在[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)；本系列把训练器当作"一个能按给定并行配置跑一步、能导出分片权重"的黑盒。
- **推理引擎内部**：调度、KV cache 管理、连续批处理、PagedAttention、投机解码、<span class="inline-tip" data-tip="prefill–decode，prefill 与 decode 放在不同实例">PD</span> 分离。它们在[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)；本系列只使用推理引擎的三个接口——批量生成、让渡显存、加载权重——与它的吞吐特性。
- **集合通信的实现**：NCCL 的算法与调优、RDMA。本系列只用广播、all-gather、点对点的语义与带宽。
- **集群资源层**：Kubernetes / Ray 的调度、gang scheduling、容器运行时、沙箱平台的实现，属于《集群与资源》系列；[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)与[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)给出 RL 任务对它们的要求，不讨论它们自身。
- **SFT 与离线方法**：SFT、DPO 一族在系统上与预训练同构（读数据、训练），没有 rollout；蒸馏里的 on-policy 蒸馏与在线 RL 同构，《异步与 off-policy》会提及。
- **多模态与 VLA（vision-language-action，视觉-语言-动作模型）的 RL**：图像输入让 rollout 多一个 vision encoder、环境多一类观测，系统形态不变；正文在涉及处标注，不单列。
- 本系列在 Infra 学习路径里的位置，以及训练与推理两条主线为什么在这里会合，见[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)。地图上与它相邻的下一块是扩散模型的推理基础设施——没有 KV cache、每步全量前向，是另一张完全不同的账。

回到总纲：[《RL 后训练基础设施：rollout 与训练如何共享一组 GPU》](/rl-post-training-infrastructure.html)。

[^q0]: 与总纲的"最终目标"一一对应：一步由哪几个作业和几次同步组成、各在什么时候跑、谁等谁、由谁指挥（三个作业、两道墙与单控制器）；样本怎样从推理引擎进训练器、控制器上流过多少字节（样本通路）；新权重怎么进推理引擎、传多少、走哪条链路、几秒（布局映射与传输）；一步里生成、打分、训练各花多少 GPU·秒、上限是多少（三段的账）；该共置、分离还是异步、GPU 怎么分（两个独立的选择）；每步的显存切换搬多少字节、要几秒（让渡接口与切换代价）；异步之后 reward 曲线变了是 staleness 还是训推不一致（off-policy 的信号）；Agent 训练里 GPU 为什么反而不够（KV 逐出与 GPU 账）；几千个沙箱怎样建、怎样判分、要多少并发（环境账与失败分类）；verl 把权重同步与样本通路实现在哪（源码导读）；利用率差在哪一项、坏了从哪查（全步 MFU 与排障）。详见[第二章](#二逐篇回顾)。
[^q1]: 一步 = 三个作业 + 两次同步，墙 ① 在 t2（训练器等生成加打分）、墙 ② 在 t3（推理引擎等新权重）；每 token 约 $$12N_a$$、训练占一半生成六分之一；decode 步 ≈ 36 ms 与模型无关；8B 推理场景一步 810 s（生成 602、长尾 196、前向 72、训练 136）、全步 MFU 13%；共置同步 810 / 分离同步 1500 / 一步流水 764 / 共置异步 613 / 分离异步 618 s，异步 ≈ 共置同步 − 长尾，$$f$$ 70% 时 2.55×；配比 $$n_r / n_t = T_{gen} / T_{train}$$ 按时间不按 FLOP；32B/8 卡切换 9 s < 3%，`gpu_memory_utilization` 0.5 → 0.85 让生成 745 → 610 s；671B FP8 同步经 rank 0 30–80 s、235B 全量 246–266 s（fp32）vs 增量 11–15 s，bf16 经 rank 0 21.7 s vs 分片直写 6.35 s；dense 每步 1–3%、MoE 0.02–0.05% 参数变化；bubble $$= T_{sync} / (k T_{mb} + T_{sync})$$；$$s \le 2$$–4 配修正无损，不一致 $$10^{-3}$$ / $$10^{-2}$$ / MoE > 1；Agent 8 万次执行、667–1300 CPU·h、1300–1800 沙箱、prefill 160–1600 s；MFU 瀑布 100 − 48.0 − 24.2 − 14.5 − 0.1 ≈ 13%。详见[第一章](#一总览系列回答的问题与主线)、[第三章](#三贯穿全系列的几条线)。
[^q2]: 用第五章的三段自测：A 组 10 题判断与计算（至少 8 题）、B 组 5 题跨篇综合（至少 4 题）、C 组 8 道面试题（每题说出一半以上要点）；D 组的表给出"读过 / 掌握 / 能教人"三级的表现。详见[第五章](#五通关自测)。
