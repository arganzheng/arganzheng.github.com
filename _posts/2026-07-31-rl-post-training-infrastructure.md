---
layout: post
title: RL 后训练基础设施：rollout 与训练如何共享一组 GPU（总纲）
subtitle: "RL Post-Training Infrastructure: How Rollout and Training Share the Same GPUs"
tags: [RL, verl, vLLM, Megatron, Distributed Training, AI, AI-Infra]
catalog: true
date: 2026-07-31
updated: 2026-12-29
---


## 内容简介

> **更新 @2026-12-29**：全系列的源码引用以 verl v0.10.0、vLLM v0.35.0、Ray 2.61.0、KubeRay v1.8.0 为准，都发布于本文日期之后。verl 从 v0.10.0 起只有一个 trainer；大 MoE 的权重同步多了分片直写（`sharded_nixl`），235B 从二十多秒降到 6.35 秒；两次完整训练的 reward 曲线不再能做到 bitwise 对齐。

《RL 后训练基础设施：rollout 与训练如何共享一组 GPU》是一组系列文章，面向已经理解大规模训练引擎（并行策略、FSDP / Megatron、checkpoint）和 LLM 推理引擎（vLLM 的调度、KV cache、权重加载）的工程师，系统讲解 RLHF / GRPO 一类**在线强化学习后训练**的系统是如何组织的：一个 RL 训练步里的**生成（rollout）、打分（reward）、更新（train）**三段各花多少算力与显存，训练框架与推理引擎怎样在同一组 GPU 上共存或分离，每一步的新权重怎样从训练器的分片布局搬进推理引擎，异步与 off-policy 怎样把 GPU 的等待压掉，Agent 训练的沙箱集群与长尾轨迹怎样调度，以及 verl 这个当前的事实标准框架怎样把这些机制组织成一个系统。

它回答的问题是：

> **一个 RL 后训练任务，同时是一个推理服务和一个训练任务。这两样东西怎样共享一组 GPU，而不让任何一方在等另一方？[^q0]**

这个问题在预训练和 SFT 里不存在：那里只有训练，模型从数据里读 token；在线 RL 里 token 是模型**自己生成**的，每一步先要跑一次推理——批量、长序列、decode 为主——再拿生成的样本训练，然后把新权重送回推理引擎生成下一批。生成是 memory-bound 的 decode，训练是 compute-bound 的 GEMM，两者对 GPU 的用法相反，对显存的要求互斥（一个要 KV cache，一个要参数 + 梯度 + 优化器状态），而且每一步之间有一道同步的墙。公开报告里 rollout 占 RL 训练墙钟时间的 60–80%，GPU 平均利用率常在 30% 以下——**优化 RL 后训练 = 让训练循环里的推理引擎不闲着，也不让训练器等它**。

系列的组织原则来自这个负载自身的结构：**RL 训练的一步是三个形态不同的作业加两次同步**。生成是一个 serving 作业，打分是一次或几次前向（或一个外部服务），训练是一个常规的分布式训练步；两次同步是"样本从推理引擎到训练器"与"权重从训练器到推理引擎"。把三个作业的算力、显存、时间和两次同步的字节数与耗时追踪清楚，就是理解 RL 基础设施的全部；系统形态（共置 / 分离 / 异步）、权重同步的传输方式、Agent 环境的调度，都是在这张账上做交换。

![一步 RL 的三个作业与两次同步：推理引擎、打分组件、训练器各自的组件和显存](/img/in-post/rl-step-anatomy-from-one-prompt-to-two-syncs-three-jobs.svg)

系列以一个框架为源码阅读对象：**verl**（ByteDance Seed 发起、社区维护，HybridFlow 论文的开源实现）。选它不是因为它唯一，而是因为它是当前的事实标准，且**一套代码覆盖了本系列要讲的全部形态**——共置 / 分离 / 异步三种 trainer 模式、FSDP 与 Megatron 两种训练后端、vLLM 与 SGLang 两种推理后端、NCCL / NIXL、分片直写、增量几种权重同步方式、agent loop 与沙箱网关。每一篇的机制都能在 verl 里找到对应的实现，8 卡实践也全部用它。[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html)末尾用一节对照两个取向相反的框架——**slime**（智谱，只绑 Megatron + SGLang、参数原样透传、刻意不做抽象，GLM 系列的 RL 框架）与 **AReaL**（蚂蚁，只有完全异步一种形态，论文把异步的算法修正写得最清楚）——看同一个问题上它们与 verl 的分歧点在哪，以此分清哪些是这类负载的必然，哪些是 verl 的选择。OpenRLHF 只引论文里的数字，不引源码。


## 缩写

{% include glossary-table.html series="rl-post-training-infra" %}

## 为什么写这个系列？

### RL 后训练是当前增长最快的一类 AI-Infra 负载

前沿模型的能力增量主要来自后训练里的强化学习：可验证奖励的推理模型（DeepSeek-R1 一族）、多轮工具调用的 Agent 训练、以及在此之上的蒸馏。它们的算力开销已经不是"预训练之后的一点微调"：一个推理模型的 RL 训练，一步 rollout 几千万到几亿 token，总算力到 $$10^{22}$$–$$10^{23}$$ FLOPs，与一个小模型的预训练相当；Agent 训练每一步还要驱动几千个沙箱容器跑测试。集群里为 RL 预留的 GPU 份额在快速上升，而它的系统问题——推理引擎与训练框架的共存、权重同步、异步、环境调度——在预训练和推理服务两条主线里都没有对应物。

### 它是两条主线的组合，但组合本身是新问题

这个方向的每个**组件**都已在别处覆盖：训练器是 FSDP / Megatron，推理引擎是 vLLM / SGLang，通信是 NCCL，调度是 Ray / Kubernetes。但把它们放进一个循环之后出现的问题，任何一个组件里都没有：

| 问题 | 内容 |
|---|---|
| 显存归属 | 同一张卡上，训练状态（16 字节/参数）与 KV cache 轮流占据显存，切换要多久？ |
| 权重布局 | FSDP 的 DTensor 分片、Megatron 的 TP/PP/EP 分片 → vLLM 的 TP/EP 分片（可能还要量化成 FP8），怎么搬？ |
| 同步的墙 | 严格 on-policy 要求"生成完 → 训练 → 同步权重 → 再生成"，长尾的一条轨迹让所有 GPU 等它 |
| 异步的代价 | 生成用 k 步前的权重，样本过期，重要性比修正的边界在哪？ |
| 环境 | Agent 轨迹里八成 token 来自环境，等环境时 KV 留不住，GPU 反而不够；几千个沙箱是第三个池，三个池怎么配比？ |

Table: 把组件放进 RL 循环之后才出现的五个问题

这些问题的答案决定了一个 RL 集群的利用率是 30% 还是 70%。它们是编排问题，但编排不等于简单。

### 框架的现状：机制稳定，实现仍在变

这个领域的机制是稳定的：verl 的 HybridFlow 编程模型（单控制器 + 多 worker 组）是多数框架的共同形态，各框架正沿着控制面与数据面分离的方向演进；"共置 / 分离 / 异步"三种系统形态都有生产实现，并且可以在同一个框架里切换；权重同步的传输方式（NCCL 广播、CUDA IPC、NIXL / Mooncake、分片直写、增量同步）与推理引擎的显存让渡接口（vLLM 的 sleep / wake_up、SGLang 的 memory saver）都已定型；异步训练的算法修正（重要性比、staleness 上限、部分 rollout）在 AReaL、verl、slime 里的写法基本一致。机制稳定、实现仍在变，所以正文以机制为主，源码只在必要处引用，版本随文标注。

### 现有材料的断层

- **论文**（HybridFlow、AReaL、DeepSeek-R1、Kimi k1.5 的系统章节）给出了设计与数字，但不讲一个具体的任务怎么配、卡怎么分、慢在哪；
- **框架文档**告诉你每个配置项是什么，不告诉你在给定模型、GPU 数与 rollout 长度下应该选共置还是分离、rollout 与训练的 GPU 比例多少；
- **博客与教程**大多停在"用 verl 跑通一个 GSM8K 的 GRPO"，很少触及权重同步的字节数、显存切换的耗时、异步的 staleness 边界、沙箱集群的调度；
- **一线团队的经验**散落在各框架的 release note、issue 与内部文档里。

本系列讲的是从"能跑通一个 7B 的 GRPO"到"能为一个几百卡的 RL 任务做出系统形态与资源配比的决策、并解释它的利用率为什么是这个数"之间的那段路。


## 适合哪些读者？

### 负责 RL 训练任务的系统工程师

你的团队在做推理模型或 Agent 的 RL 训练，任务能跑，但 GPU 利用率低、一步的墙钟时间大半在等 rollout、权重同步一次要几十秒、规模再扩大就 OOM 或 hang。你需要知道时间去了哪、每一项的理论下界是多少、哪种系统形态对你的负载合适。本系列是为这个阶段准备的。

### 训练平台与调度团队

你负责让 RL 任务和预训练、SFT 任务在同一个集群上跑。RL 任务对平台的要求与它们不同：一个任务里有两类形态相反的 GPU 负载、可能还有一个几千容器的沙箱集群、一个 reward 服务、一个 Ray 集群；它的弹性、checkpoint 与故障恢复语义也不同。本系列的[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)、[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)与[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)是引擎对平台提出的要求。

### 想读懂 verl 源码的开发者

verl 的核心目录是本系列的源码阅读线。读完后你应该能在 `verl/trainer/ppo/`、`verl/workers/`、`verl/single_controller/` 与 checkpoint engine 里定位任何一个系统环节——rollout 引擎的启动与显存让渡、权重同步、样本缓冲、异步控制、agent loop——并有能力修改它；读 slime 或 AReaL 时也知道该找什么。

### 做后训练算法、想知道系统在限制什么的算法工程师

你在设计 RL 配方，需要知道哪些算法选择对系统有多大代价：$$G$$ 与回答长度决定 rollout 的 KV 量与长尾，价值模型多占一个模型的显存，严格 on-policy 与异步之间差多少倍的吞吐，多轮 Agent 环境为什么让异步成为必需。本系列的[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)、[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)、[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)与[《Agentic rollout》](/agentic-rollout-what-changes-on-the-gpu-side.html)是这些问题的系统侧答案；算法本身（目标函数、奖励、配方）在算法地图的[《后训练：从 SFT 到可验证奖励》](/post-training-from-sft-to-verifiable-rewards.html)。


## 系列的整体主线

全系列只有一个核心模型：**一步 RL = 三个作业（生成、打分、训练）+ 两次同步**——同步 ① 是样本从推理引擎进训练器，同步 ② 是新权重从训练器回推理引擎。前置篇[《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html)讲 worker 从哪来、怎样分卡；RL 主线按这个模型分成四个部分：

| 部分 | 篇 | 回答什么 |
|---|---|---|
| 前置 | [《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html) | 一个 RL 作业的进程怎样放到机器上（Kubernetes 放 Pod、Ray 放 Actor · Task、Actor 与对象存储 · 整组预留 GPU · 四种丢失怎样恢复） |
| 一、一步怎么跑 | [《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html) | 一步 RL 在算什么，三个作业与两次同步各在什么时候发生、谁等谁（一道题四条回答手算一遍 · 十样东西各活多久 · 时间线与两道墙 · 三个作业为什么互斥） |
| ^^ | [《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html) | 谁来指挥三个作业，样本和权重走哪条路（多控制器 → 单控制器 → 控制面与数据面分离 · 一次组调用怎样切、发、收 · 九个框架走到了哪一步） |
| ^^ | [《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html) | 样本怎样进训练器，即同步 ①（一条样本的字段与字节数 · TransferQueue 与 ReplayBuffer · rollout 的 server 模式） |
| ^^ | [《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html) | 新权重怎样回推理引擎，即同步 ②（名字与切法 · 收齐、分桶、发送 · 每个训练 rank 直接写 · 量化与增量 · 几秒、选哪种 · 怎样安全地换） |
| 二、放到卡上 | [《负载画像》](/rl-step-ledger-flops-bytes-seconds.html) | 三个作业各做多少 FLOP、占多少显存、花多少秒（FLOP、字节、秒三本账 · KV 放不下与分波 · 为什么生成占四分之三 · 全步 MFU） |
| ^^ | [《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html) | 等不等最长的回答、分不分两个池，五种排法各几分钟（时分复用与空分复用 · 长尾敏感性 · 两个池的 GPU 配比 · verl 的三种 trainer 模式） |
| ^^ | [《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) | 只有共置才有的显存换手（虚拟地址与物理页 · sleep / wake_up 与 offload · 一步的 14 个动作 · KV 池变小等隐性代价） |
| ^^ | [《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html) | 只有异步才有的样本过期（重要性采样 · staleness 上限 · 部分 rollout · 训推不一致与五种修正 · 样本缓冲） |
| 三、负载升级 | [《Agentic rollout》](/agentic-rollout-what-changes-on-the-gpu-side.html) | 生成作业里多了环境，GPU 侧怎样变（一条轨迹怎样生成 · 前缀缓存与 KV 逐出 · PD 分离 · GPU 账） |
| ^^ | [《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html) | 几千个环境怎样建、怎样管（沙箱的一生 · 隔离、判分与镜像 · 黑盒 agent 与网关 · 失败分类 · 三个池的配比 · 选型） |
| 四、落地 | [《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html) | 一步在 verl 里走一整圈，经过哪些函数、进程与链路；末尾对照 slime 与 AReaL（单控制器 · worker 组 · rollout server · checkpoint engine · 样本通路 · 两个反例的分歧点） |
| ^^ | [《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html) | 从账推配置，从信号推原因（GPU 配比 · 两套并行配置 · 全步 MFU · RL 状态的 checkpoint · 确定性 · 开训前的冒烟检查 · 常见故障） |

Table: Ray 前置篇与 RL 正文的四个部分

**说明**：

- **第一部分讲一步怎么跑**，和选哪种形态无关：三个作业与两次同步的时间线、谁指挥三个作业，同步 ①、同步 ②。这三篇的内容在共置、分离、异步下都成立。
- **第二部分讲把这一步放到卡上**：先算三本账，知道每一段多长、占多少显存；再是各种排法的时间模型、长尾与配比，再是只有共置才有的显存换手、只有异步才有的样本过期。分离不单开一篇：它的配比在[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)与[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)，跨机同步在[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)。
- **第三部分是负载升级**：Agent 训练让生成作业里多了环境。前一篇看 GPU 侧，后一篇看环境侧。
- **第四部分是落地**：源码与运维。

三条交织的线索：

- 账本线：FLOPs · 显存 · 字节数 · 秒 —— 每篇都把新引入的机制记进同一张账
- 形态线：共置 / 分离、同步 / 异步 —— 每个机制在各种形态下是什么样
- 框架线：每个机制在 verl 里的实现位置；[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html)对照 slime 与 AReaL

### 一步的结构是固定的，形态是可选的

RL 机制之间的依赖不是一条链。三个作业和两次同步在任何形态下都有，所以第一部分的三篇都不依赖形态：结构在前，两次同步建立在它上面。形态是把这一步放到一组卡上时的选择，选之前先要用三本账算出每一段多长：共置和异步各带出一个只有它才有的机制，各占一篇；分离要解决的配比和跨机同步已经在别的篇里。Agent 负载改的是「生成」这个作业本身，同时把环境耗时的方差放大到让异步成为必需：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：Ray 前置篇与 RL 正文之间的依赖：一步怎么跑、放到卡上、负载升级与落地
flowchart TB
    RAY["<b>Kubernetes 上的 Ray</b><br/>• Task 与 Actor<br/>• Placement group 先预留再启动"]
    subgraph P1["第一部分：一步怎么跑，与形态无关"]
        direction TB
        JOB["<b>三个作业与两次同步（《一步 RL 的结构》《RL 框架的编程模型》）</b><br/>• 生成：memory-bound 的 decode，要 KV 池<br/>• 打分：几次前向，或一个外部服务<br/>• 训练：compute-bound 的 GEMM，要参数、梯度与优化器状态<br/>• 生成与训练用法相反、显存互斥，中间两道墙<br/>• 单控制器写算法流程，每个作业交给一组 worker"]
        S1["<b>同步 ①（《样本通路》）</b><br/>• 样本从推理引擎进训练器<br/>• 样本存进 TransferQueue，调用里只传键与标签<br/>• ReplayBuffer 按组取样"]
        S2["<b>同步 ②（《权重同步》）</b><br/>• 新权重从训练分片回推理分片<br/>• 名字、形状、切法三套都不一样，中间要一张映射表<br/>• 代价是一次 all-gather 加一次广播，几秒到几十秒"]
        JOB -- "生成的样本" --> S1
        JOB -- "训练出的新权重" --> S2
    end
    subgraph P2["第二部分：把这一步放到卡上"]
        direction TB
        LEDGER["<b>三本账（《负载画像》）</b><br/>• FLOP：每 token 约 12N，训练占一半、生成占六分之一<br/>• 字节：全部序列的 KV 放不下，rollout 要分波<br/>• 秒：生成占四分之三，全步 MFU 约 13%"]
        LEDGER -- "三段的秒数" --> SHAPE
        SHAPE["<b>两个独立的选择（《系统形态》）</b><br/>• 分不分两个池：共置要换手显存，分离要定配比、跨机同步<br/>• 等不等最长的回答：同步被长尾拖住，异步的样本会过期<br/>• 8B、64 卡：共置同步 810 秒，两种异步都是 610 多秒"]
        MEM["<b>显存换手（《共置》）</b><br/>• 只有共置才有<br/>• 一步内搬两次：让出 KV 池 → 装入优化器状态 → 再换回来<br/>• 代价是秒级的卸载、重载与 CUDA Graph 重捕获"]
        DIS["<b>分离不单开一篇</b><br/>• 配比：《系统形态》与《配置、可观测与排障》<br/>• 跨机同步：《权重同步》"]
        OFF["<b>样本过期（《异步与 off-policy》）</b><br/>• 只有异步才有<br/>• staleness 上限、部分 rollout、重要性比<br/>• 代价是多存几份 logprob，和一条不再单调的 reward 曲线"]
        SHAPE -- "共置" --> MEM
        SHAPE -- "分离" --> DIS
        SHAPE -- "异步" --> OFF
        MEM ~~~ DIS ~~~ OFF
    end
    subgraph P3["第三部分：负载升级"]
        direction TB
        ENV["<b>生成作业里多了环境（《Agentic rollout》《沙箱与环境服务》）</b><br/>• 一条轨迹是几十轮模型与环境交替<br/>• 环境耗时的方差远大于回答长度的方差"]
    end
    subgraph P4["第四部分：落地"]
        direction TB
        CODE["<b>一步在 verl 里走一整圈（《verl 源码导读》）</b><br/>• 一个配置文件怎样变成一组 Ray worker<br/>• 一步数据流的九个阶段，每个机制对应哪个类"]
        OPS["<b>从账推配置、从信号推原因（《配置、可观测与排障》）</b><br/>• 配比、两套并行配置、同步方式怎么定<br/>• 全步 MFU 差在哪一项，一条 hang 从哪开始查"]
        CODE --> OPS
    end
    RAY -. "worker 组与资源池" .-> JOB
    JOB -- "每段多少 FLOP、字节、秒" --> LEDGER
    S1 --> SHAPE
    S2 --> SHAPE
    OFF ~~~ ENV
    ENV -- "长尾从「有点浪费」变成「不异步就跑不动」" --> OFF
    ENV -. "改的是「生成」这个作业" .-> JOB
    ENV ~~~ CODE
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef pick fill:#fff8e1,stroke:#f9a825;
    classDef only fill:#e3f2fd,stroke:#1565c0;
    classDef load fill:#fce4ec,stroke:#ad1457;
    classDef land fill:#e8f5e9,stroke:#2e7d32;
    class JOB,S1,S2,LEDGER base;
    class SHAPE,DIS pick;
    class MEM,OFF only;
    class ENV load;
    class CODE,OPS land;
```

**说明**：

- **三个作业与两次同步**：生成与训练的矛盾只有三条：用法相反（一个吃带宽，一个吃算力）、显存互斥（一个要 KV 池，一个要优化器状态）、中间有墙（训练器等样本生成并打完分，推理引擎等新权重）。其中「显存互斥」是硬的——不是变慢，是装不下。三个作业由一个单控制器指挥，每个作业交给一组 worker；编程模型的演进方向是控制面与数据面分离：先把样本、再把生成的逐步驱动从 driver 上拿掉，各框架走到了不同的阶段。时间线与两道墙详见[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html)，编程模型详见[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)。
- **同步 ①**：样本的字节数小，难点在它经过哪些进程。单控制器对 worker 组的调用如果带着样本走，一步里样本要在控制器上进出好几遍；所以样本存进 TransferQueue，由各 worker 按键自取，控制器上只流过键与标签，详见[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)。
- **同步 ②**：哪种形态都绕不开，因为训练器和推理引擎对同一份权重的切法不同。共置下它走同卡的 CUDA IPC，分离下它走跨机的 RDMA，异步下它还要带一个版本号，详见[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)。
- **三本账**：全系列的记账单位。三个作业的 FLOPs、显存与秒数，加上两次同步的字节数与耗时，就是这个系统的全部开销，推导在[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)。
- **两个独立的选择**：全系列要做的形态决定只有这两个，四种组合都能排出来。省时间靠「不等最长的回答」，分池换来的是两侧各用自己的并行配置、可以单独加卡。[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)给每种排法算出一步几分钟，再写成一张决策表。
- **显存换手**：只有共置形态需要，分离形态不存在这个问题。搬运只占步时间的 3% 以内，更大的一笔是推理引擎的 KV 池开不满，详见[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)。
- **样本过期**：只有异步形态需要，而且它是全系列唯一一个**算法上的**代价——别的机制只影响一步要多久，这一个影响训出来的模型，详见[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)。
- **环境**：Agent 训练不引入新的形态，但它把长尾放大一到两个数量级，于是异步从「可以考虑」变成「必须」，详见[《Agentic rollout》](/agentic-rollout-what-changes-on-the-gpu-side.html)与[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)。
- **落地**：[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html)按「配置 → worker → 一步数据流」把前面的机制串回一个系统，[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)反过来从一个异常信号倒推回它出在哪个机制上。

### 一个 RL 作业跑起来后，这组卡上住着什么

上面这些机制其实都是同一个问题的不同侧面：**同一块显存上住着好几样生命周期不同的东西，而它们互相挤占**。下面这张表是全系列的对象清单，每一篇都在改其中一到两行的归属或寿命：

| 对象 | 谁持有 | 在哪一侧 | 活多久 | 一步之间会不会换手 |
|---|---|---|---|---|
| 训练状态（每参数 16 字节：verl 的 FSDP 默认 fp32 参数 + fp32 梯度 + Adam 两个动量；Megatron 是 bf16 参数加 fp32 主参数与 Adam 状态） | 训练器（FSDP 或 Megatron） | 训练侧，按 DP / TP / PP 切片 | 整个作业 | **会**：共置下训练段搬进显存、生成段搬回 CPU（[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)） |
| 推理引擎的权重副本（bf16 或 FP8） | 推理引擎（vLLM 或 SGLang） | 推理侧，按推理 TP 切片 | 整个作业 | 不换手，但每步被整体覆写一次（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)） |
| KV 池 | 推理引擎的块管理器 | 推理侧 | 整个作业；共置下每步被释放再重建 | **会**：生成段独占，训练段整块让出（[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)） |
| 参考模型权重（算 KL 用） | ref worker | 训练侧 | 整个作业 | 常驻 CPU，要算 KL 时才搬上卡 |
| 奖励模型权重，或外部奖励服务 | RM worker，或集群里的另一批机器 | 看奖励的形态：生成式 RM 在卡上，规则校验与代码沙箱完全不在 GPU 上 | 整个作业 | 不换手（[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)） |
| 一波 rollout 的在飞请求与它们的 KV | 推理引擎的调度器 | 推理侧 | 一波生成 | 部分 rollout 会让没写完的轨迹跨步存活（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)） |
| 一步的训练样本（token、logprob、advantage） | 单控制器与样本队列 | CPU 内存，按 DP 维切给各 worker | 一步；异步下进 replay buffer 后可活 $$k$$ 步 | 不换手，但会跨步滞留——这就是 staleness（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)） |
| 沙箱容器与它的会话状态 | 沙箱网关 | 集群里的 CPU 节点，几千个容器 | 一条轨迹 | 不在 GPU 上，但它让轨迹的 KV 白占着显存（[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)） |
| checkpoint（训练状态 + 数据进度 + 样本缓冲 + 版本号） | 训练器与控制器 | 持久存储 | 跨作业 | 恢复语义比预训练多三样东西（[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)） |

Table: 一个 RL 作业跑起来后，一组 GPU 与它周边住着的九样东西

**说明**：

1. **寿命只有三档**：整个作业、一波 rollout、一步。跨档的只有两个特例——部分 rollout 的在飞轨迹，和异步下滞留在缓冲里的样本，而这两个特例正是[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)全篇要处理的东西。
2. **一张卡上有两份权重**。训练侧一份、推理侧一份，格式和切法都不同，还要每步对齐一次——这是 RL 系统与纯训练、纯推理系统最根本的差别，也是[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)存在的理由。
3. **真正会换手的只有两行**：训练状态和 KV 池。其余的要么常驻、要么根本不在 GPU 上。所谓「共置的切换代价」，说到底就是这两行在一步里各搬两次。
4. **有三样东西完全不在 GPU 上**：沙箱容器、规则类奖励、样本队列。它们一分 GPU 显存都不占，却能让一整组卡闲着——[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)算的就是这笔账。

> [!NOTE] Java 经验参照：在线服务与批处理混部
>
> 一组卡上既要跑一个推理服务又要跑一个训练任务，和在一组机器上把在线服务与离线批处理混部，是同一类资源问题。差别在兜底上：混部时操作系统和 JVM 会按时间片调度，两边都慢一点，但都能跑下去，内存不够还有换页和 GC 顶着；GPU 显存既没有分页也没有换页，两套引擎的常驻显存加起来超了，结果不是变慢而是起不来。所以这里没有「调度器帮你让一让」这回事——让出显存必须是业务代码的显式动作（调用 `sleep` 把 KV 池整块释放、把优化器状态搬去 CPU），而让多少、什么时候让，写在配置文件里。

> [!NOTE] Java 经验参照：一步的墙钟等于最慢那条回答
>
> 一波 rollout 要等全部回答写完才能进训练，墙钟由最长的那条决定——这和 `CompletableFuture.allOf` 或 `CountDownLatch` 等一批任务的行为一样，长尾直接变成等待。不成立的地方在于处置方式：线程池里的慢任务可以超时取消、重试，结果丢了不影响正确性；这里的长回答不能丢，因为丢掉就改变了训练样本的长度分布，而最长的那批往往恰好是推理链最完整、信息量最大的样本。所以[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的办法不是超时丢弃，而是把没写完的轨迹存下来、下一轮接着写（verl 里 KV 要用新权重重新 prefill）。


## 章节结构与分章导读

### 0. Kubernetes 上的 Ray：编程模型、两级调度与 KubeRay

[《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html)从一个 RL 作业的两层放置讲起：Kubernetes 把 Pod 放到机器上，Ray 在 Pod 里放推理、打分、训练的进程，并给出一段能在笔记本上跑的 `train_grpo.py`。

这一篇会覆盖：

- 什么时候需要 Ray，什么时候 `torchrun` 或 Kubernetes Job 就够；
- Task、Actor、ObjectRef：谁能提交调用，一个 Actor 同时执行几个方法；小结果随回复返回，大结果放进对象存储、不经过 Driver；
- KubeRay 怎样把一份 YAML 变成 Pod，RayCluster、RayJob、RayService 各管什么；
- 整组预留：两个作业逐个启动会互相等卡，placement group 怎样用两个阶段避免；四种策略把 bundle 放到哪些节点；vLLM 和 verl 怎样用它；
- 故障恢复：Task、Actor、对象、集群元数据丢了各怎么办，哪些要应用自己从 checkpoint 读回。

核心问题是：

> **8 个推理进程、8 个训练进程和几百次打分，要放到两台 8 卡机器上：谁决定放在哪、数据怎样传、少一张卡或挂一个进程时会怎样？**

### 1. 一步 RL 的结构：从一道题到两次同步

这一篇只讲结构，不算账，也不涉及任何框架。先用一道题、四条回答把一步 GRPO 手算一遍，再放大到 64 张卡，看它分成哪几个作业。系列的底图（三个作业与两次同步）就在这一篇。

这一篇会覆盖：

- 一步 GRPO 在算什么：采样、打分、组内归一化得优势、三份 logprob、比值与裁剪、KL；为什么权重一变样本就过期，每一步都要重新生成；
- 三个作业加两次同步：生成是 serving 作业（decode，受 HBM 带宽限制），打分是一次前向或一个外部服务（规则验证器、代码沙箱、生成式 RM），训练是常规的分布式训练步；同步 ① 是样本进训练器，同步 ② 是新权重回推理引擎；
- 一步里产生的十样东西：谁产生、谁消费、活多久；同一批 token 上挂着三份 logprob，唯一放不下的是 KV，两次同步一次是 3–5 GB 的样本、一次是 32 GB 的权重；
- 一步的时间线：t0 推理引擎先 prefill 再 decode，直到最后一条回答结束；t1 打分；t2 样本与 reward 交给训练器，做参考前向、旧策略前向、优势与更新；t3 新权重发回推理引擎。两道墙在 t2 与 t3——训练器等样本全部生成并打完分，推理引擎等新权重训完并同步回来；共置、分离、异步付的都是这两道墙的代价；
- 三个作业为什么互斥：瓶颈不同（带宽对算力）、显存主体不同（KV 池对 $$16N$$ 训练状态）、并行配置不同（所以同步 ② 不是简单的拷贝）；
- 换一种算法，结构变什么：PPO 的价值模型、$$\mu$$ 轮更新、在线蒸馏的 teacher；RL 与预训练、推理服务的分工，两半各自要暴露哪些接口。

核心问题是：

> **一步 GRPO 里有哪几个作业、各在什么时候跑、谁等谁？[^q1] 一步里产生了哪些东西，谁产生、谁消费、活多久？[^q2] 生成和训练为什么不能简单地放在同一组卡上一起跑？[^q3]**

实践：跑一遍正文里 25 行的手算代码，改分数、改概率，看优势和裁剪怎么变。再读 `verl/trainer/ppo/` 的一步控制流，只看阶段划分，把每个阶段对上时间线的 t0–t3。

### 2. RL 框架的编程模型：控制面与数据面怎样分开

上一篇的作业流换哪个框架都一样；写成程序时，由谁决定下一步（控制面）、张量走哪条路（数据面），各家就不同了。这一篇按演进讲：每一种写法解决上一种的问题，又留下新的代价。

这一篇会覆盖：

- 多控制器：预训练的写法，每个 rank 跑同一份脚本；放进 RL 有资源绑死、布局切换写进同一份代码、改流程要改每个 rank 的代码三处问题；
- 单控制器：HybridFlow（verl 的论文）的**单控制器**负责作业流（一步里谁先谁后），**多个 worker 组**（actor、rollout、ref、critic、RM）各自用 SPMD 方式跑分布式计算，**资源池**决定 worker 组落在哪些卡上；换算法与换形态互不干扰；
- 控制器上的一次调用怎样变成一组卡上的计算：按 DP 切、同一个 TP 组拿同样的行、每个 DP 组收一份；verl 用 `@register` 装饰器声明切法；
- 单控制器的两个代价：数据经过控制器，每次调用是一个同步点；分别由「样本离开 driver」和「生成离开逐步驱动」拆掉；
- 九个框架各走到了哪一步：TRL、OpenRLHF、NeMo RL、SkyRL、verl、slime、Miles、AReaL、prime-rl。

核心问题是：

> **这一步写成程序时由谁指挥三个作业，这样写有什么代价？[^q4]**

实践：读 `verl/single_controller/`，找出 `update_actor`、`compute_log_prob`、`update_weights` 各用哪种分发模式。

### 3. 样本通路：TransferQueue、ReplayBuffer 与同步 ①

这一篇讲两次同步里的第一次：**样本怎样从推理引擎进训练器。**[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)留下单控制器的两个代价：控制器对 worker 组的每次调用，参数和返回值都经过控制器，样本如果随调用走，一步里要在控制器上进出好几遍；每次调用又是一个同步点。样本通路就是为绕开这两个代价设计的。它和选哪种形态无关，共置、分离、异步用的是同一条样本通路。

这一篇会覆盖：

- 一条样本的字段与字节数：token id、推理引擎算的 $$\log \pi_{old}$$、reward、长度与结束原因，以及训练前几次前向往上添的列，8192 条 × 8K token 合计多少；
- 对照：样本随调用走时，整批张量是调用的参数和返回值，一步经过 driver 约 14 GB；用 TransferQueue 约 8 GB，只剩 driver 自己要用的结果列；
- TransferQueue：样本以键值存进存储单元，控制器调用 worker 组时只传键与标签，张量由各 worker 按键自取；一个键落在哪个存储单元，一步里谁读写哪一列；
- rollout 的 server 模式：推理引擎作为独立服务常驻，driver 提交 prompt 后立即返回，agent loop 经负载均衡器以 Ray actor 调用请求推理服务，样本完成一条进一条；driver 的等待挪到取样上；两种键上存什么，一个组的状态由谁改；
- 取样与分发：ReplayBuffer 怎样让同一个 prompt 的 $$G$$ 条回答作为一组进入训练，一批键怎样按长度分给各个训练 rank，为什么样本通路不区分形态；
- 同步 ① 的账：字节多少、走哪里，它贵在等最后一条回答；TransferQueue 要放多少主机内存。

核心问题是：

> **8B 推理场景的一步里，8192 条回答、6700 万个 token 的样本，从 64 个推理实例到训练器的各个 rank，要经过哪些进程？控制器上流过多少字节？[^q5]**

实践：这一篇没有配套脚本。把一步里 TransferQueue 的几次调用逐个找出来，对上每一次是谁在存、谁在取。

### 4. 权重同步：从训练分片到推理分片

这一篇讨论两次同步里的第二次，任何形态都绕不开：**训练器更新后的权重怎样进入推理引擎。**它是 RL 系统里最"Infra"的一段——纯粹的布局映射与字节搬运。

这一篇会覆盖：

- 问题的两半：**布局**（训练器按 FSDP 的 DTensor 或 Megatron 的 TP / PP / EP 切分，推理引擎按自己的 TP / EP 切分，两边的切法、rank 数、甚至参数名都不同）与**传输**（字节从训练卡到推理卡走哪条链路）；
- 名字与形状的映射：Hugging Face 的参数名 ↔ Megatron 的融合权重（QKV 合并、gate/up 合并、专家堆叠）；Megatron-Bridge 做的就是这层映射；交错的 QKV 为什么不能按顺序切；
- 默认的路：逐个参数收成完整张量、分桶、发送；一个桶里装着什么，双缓冲怎样让填、传、装重叠；同卡走 CUDA IPC，跨机走 **NCCL 广播**、**NIXL / Mooncake** 环、CPU 或 checkpoint 中转；为什么「全模型经过 rank 0」在大模型上太慢；
- **不收齐**：每个训练 rank 怎样算出自己手里的哪几段是谁要的，直接写过去（`sharded_nixl`）；1T 级模型几秒换完权重的公开结果；
- **量化传输**：推理引擎用 FP8 / MXFP4 权重时，同步路径上要做在线量化——scale 怎么算、与推理侧的量化格式怎样对齐；
- **增量同步**：每步只有一部分权重变化明显（LoRA 时更极端——只传 adapter）；verl 的 `delta_sharded` checkpoint engine 让每个训练 rank 只对自己的分片做字节 diff、只传变化的位置，7B–72B 上比全量 NCCL 广播快 1.3–2.3 倍、235B 上快 21 倍；训练和推理不在同一个机房时怎样经对象存储发增量；
- 一次同步多少秒：8B 按 verl 的 FSDP 默认 fp32 发是 32 GB，NVLink 内一秒以内、跨机 InfiniBand 几秒；405B（Megatron，bf16）的 810 GB、DeepSeek-V3 规格的 671B MoE 经 rank 0 发是几十秒到几分钟，每个训练 rank 直接写给推理 worker 能压到几秒（要求推理侧是 bf16）——与步时间相比值不值、异步下同步频率怎么定；
- 怎样安全地换：同步中途推理引擎不能生成，换到一半失败怎么办，怎样确认换对了；MTP 草稿模型、LoRA 合并、量化 scale 这些"权重之外的权重"漏同步的后果。

核心问题是：

> **训练器是 Megatron TP=4、PP=8、EP=32 的 671B MoE，推理引擎是 vLLM TP=8、DP=4、EP=32 的 FP8 副本，两边在不同机器。一次同步要做哪几步映射、传多少字节、走哪条链路、至少几秒？增量同步能省多少，FP8 副本用不用得上？**

实践：不依赖框架，写一个最小的 FSDP2 → vLLM 权重同步：从 DTensor 分片 gather 一个 bucket、按名字映射、经 NCCL 广播、用 `collective_rpc` 加载进 vLLM；测量各段耗时，与账本对照。

### 5. 负载画像：FLOP、字节、秒三本账

前四篇讲清了一步怎么跑；把这一步放到卡上之前，先要知道每一段多长。这一篇建立全系列的记账框架。它不讨论任何系统形态，只回答一个问题：**一个 GRPO / PPO 训练步里，生成、打分、训练三段各做多少 FLOP、占多少显存、在什么 MFU 下花多少秒？**

这一篇会覆盖：

- FLOP 的账：生成 $$2N$$、参考前向 $$2N$$、旧策略前向 $$2N$$、RM 前向 $$2N_{RM}$$、策略训练 $$6N$$，合计约 $$12N$$ 每 token；PPO 再加价值网络约 $$8N$$；prompt、前缀缓存与旧策略要不要重算各占多少；**按 FLOP 训练占一半、生成只占六分之一**；
- 字节的账：四份显存——训练状态（每参数 16 字节，公式来自[《大规模训练工程》的《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)）、参考模型、推理引擎的权重副本、KV cache；8B 推理场景全部序列的 KV 是 9.33 TB，是 64 张卡全部显存（5.1 TB）的近两倍——**rollout 必须分波**，单实例并发约 92 条、分 1.4 波；共置形态下的显存冲突与分离形态下的显存；
- 秒的账：decode 每步把整块 HBM 读一遍（约 36 毫秒），8B 推理场景 decode MFU 只有 4%、对话场景 19%（算上长尾是 2.8% 与 9%）；训练与前向是大 GEMM，MFU 取 40% 与 50%；再加长尾——最长的回答决定这一波何时结束，602 秒的生成里 196 秒是长尾——**按时间生成占四分之三**，HybridFlow（verl）与 OpenRLHF 的论文都报告 rollout 占 60–80%；
- 全步 MFU：总 FLOP 除以卡数 × 峰值 × 一步墙钟，8B 推理场景上限 13%、对话场景 29%；三个杠杆（生成时训练器不闲着、砍长尾、提高 decode 带宽效率）；
- 三个放大器：长思维链（从对话到推理模型）要付两次代价，token 多了、每条的 KV 也长了，KV 池填满后回答长度翻倍、decode 步数要翻约 4 倍；Agent 轨迹里八成 token 来自环境，每个有效训练 token 的代价是单轮的约 5 倍，账上多一列 CPU·小时；MoE 让 FLOP 按激活参数算、字节按总参数算；
- 公开配方的账：DeepSeekMath、DeepSeek-R1-Zero、Kimi k1.5、HybridFlow 的配置代进账本，以及账为什么随训练推进而变。

核心问题是：

> **一个 8B 策略模型，$$B = 512$$、$$G = 16$$、$$\bar L = 8\text{K}$$，在 64 张 H100 上做 GRPO。一步生成多少 token、多少 KV、要分几波？[^q6] 三段各要多少 GPU·秒？[^q7] GPU 平均利用率的理论上限是多少？[^q8] ——这一步之后每一篇要解决的，就是实际值与这个上限之间的差。**

实践：用配套的一步账本脚本（`rl_ledger.py`）改参数看结果：输入模型规格、$$B / G / \bar L$$、硬件与各段的 MFU 假设，输出三段的 FLOPs、显存、KV、时间与利用率上限。它是全系列唯一的配套脚本，后面各篇把新引入的机制记进同一张账。

### 6. 系统形态：共置、分离与异步

这一篇讨论三个用法相反的作业怎样放到一组 GPU 上。形态由**两个互相独立的选择**决定：等不等最长的回答（同步 / 异步），分不分两个池（共置 / 分离）。同一个场景按五种排法各算一遍，看时间省在哪、代价是什么。

这一篇会覆盖：

- **共置（colocate）**：所有角色在同一组 GPU 上**时分复用**——生成时显存归推理引擎，训练时归训练器；优点是每个阶段都能用满全部 GPU、权重同步在卡内完成；代价是显存要在两种状态之间切换、阶段之间无法重叠；同步时长尾拖住所有卡，64 卡、8B 一步 810 秒；
- **分离（disaggregate）**：rollout 与训练在不同的 GPU 池上**空分复用**；优点是两种负载各用适合自己的并行配置、可以重叠；代价是配比要事先定好、权重同步要跨机器。两池轮流干活反而更慢（1500 秒），要让样本晚一步、两池重叠才到 764 秒；
- **异步（async）**：凑够一批完成的回答就训练，没写完的下次接着写。一个池（613 秒）和两个池（618 秒）都能这样做，省下的就是长尾的 196 秒；代价是样本过期与它的算法修正（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）；
- 时间与利用率模型：把[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的三段时间代入每一种排法；再把长尾从生成时间的 10% 放大到 85%，看哪种先撑不住，与公开实验的加速对照；
- rollout : train 的 GPU 配比怎么定：由两侧的时间比决定，而时间比随训练推进变化（回答变长、KV 变多），所以生产系统里配比是可调的——verl 的动态资源调度（trainer 节点的 GPU 按策略在 rollout 与训练之间切换）；
- verl 的三种 trainer 模式：`sync`（共置同步）、`colocate_async`（共置异步）、`separate_async`（分离异步）；它们共享一套控制流、样本缓冲与指标，所以换形态只是换配置。

核心问题是：

> **同样 64 张卡、同样的 GRPO 配置，共置同步、分离（46 : 18）与异步各种排法下，一步的墙钟时间与 GPU 利用率各是多少？回答长度的方差从小变大时，哪种形态先撑不住？**

实践：给账本加系统形态维度：输入形态与配比，输出各阶段的 GPU 利用率、气泡与一步的墙钟；用[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的公开配方验证。

### 7. 共置：训练器与推理引擎在同一组 GPU 上共存

这一篇进入共置形态的核心机制：**同一张卡上的显存怎样在训练状态与 KV cache 之间切换，切一次要多久。**

这一篇会覆盖：

- 显存归属的问题：训练器需要每参数 16 字节加激活，推理引擎需要权重副本加尽可能大的 KV 池；两者加起来远超 80 GB，所以生成时训练状态要让出去、训练时 KV 池要让出去；
- 推理引擎的让渡接口：谁记着显存地址，为什么不能直接释放再分配；虚拟地址与物理页分开管，只还物理页、地址不变；vLLM 的 **sleep mode** 由此而来——level 1 把权重拷到 CPU、释放 KV 池，level 2 连权重也丢弃（唤醒后重新同步）；SGLang 的 `torch_memory_saver` 走同一条路；
- 训练器一侧的让渡：FSDP 的参数与优化器状态 offload 到 CPU、`torch.cuda.empty_cache`、Megatron 的 offload 路径；两侧让渡的顺序与主机内存的用量；
- 一步里的 14 个动作：谁先让、谁后要，为什么是这个顺序；32B、8 卡一步搬 164 GB、至少 9 秒，约占 3%；
- 隐性代价：常驻部分（CUDA graph 池、通信缓冲、CUDA context）让不掉，`gpu_memory_utilization` 开不高，KV 池变小让 8B 的生成从 610 秒变成 745 秒；prefix cache 每步清空；
- 共置下的权重同步：训练器与推理引擎在同一张卡上——`update_weights` 走 CUDA IPC，不走网络；verl 的 `ActorRolloutRefWorker`——同一个 worker 同时持有训练器与推理引擎的句柄——与 hybrid engine 的实现；
- 两个 allocator：训练与推理各管各的，一方缓存着不还，另一方就 OOM；`empty_cache` 与 `expandable_segments` 各解决什么；
- 共置形态的适用边界：每卡训练状态、主机内存、两侧并行配置三条硬边界，何时应换分离。

核心问题是：

> **一个 32B 模型在 8 卡共置。每步开始生成前要把 16 字节/参数的训练状态搬走、把 KV 池建起来，训练前再反过来。每个动作搬多少字节、走哪条链路、要几秒？步时间 5 分钟时这是 2% 还是 20%？**

实践：在 8 卡上用 verl 跑一个共置的 GRPO，用 `torch.cuda.memory_stats` 与 profiler 记录每次切换前后的显存归属与耗时，与计算对账；对比 sleep level 1 与 2 的差别。

### 8. 异步与 off-policy：把同步的墙拆掉之后要补什么

这一篇讨论异步形态引入的算法与系统问题。它的前提是[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)的结论：只要回答长度有方差，同步形态就有大量的等待；拆掉同步墙能换回利用率，但样本不再严格 on-policy。

这一篇会覆盖：

- 重要性采样：旧策略的样本凭什么还能用，权重什么时候会失控；
- staleness 的定义与控制：训练用第 $$t$$ 步的权重更新，样本由第 $$t-k$$ 步的权重生成；$$k$$ 的上限（AReaL 的 `max_head_offpolicyness`、verl 的 `max_off_policy_threshold` 与 `drop` / `wait` 两种策略）；$$k = 1$$–$$4$$ 在多数报告里几乎无损；
- **部分 rollout**（Kimi k1.5、AReaL）：给每步的生成设 token 或时间上限，没生成完的序列暂停、下一步用新权重继续——一条轨迹跨越多个策略版本；它把长尾截平的代价是同一条序列的不同段来自不同策略；
- 算法修正：重要性比 $$\rho = \pi_\theta / \pi_{old}$$ 与 clip 在 off-policy 下的行为；AReaL 的 decoupled PPO loss（把"生成策略"与"近端策略"分开）；按 token 记录 $$\log \pi_{old}$$ 与策略版本号的系统开销；
- **训推不一致**（training-inference mismatch）：推理引擎（vLLM / SGLang，可能 FP8、不同的 kernel 与 reduce 顺序）算出的 $$\log \pi$$ 与训练器（FSDP / Megatron，bf16）算出的不同，本身就是一种 off-policy；TIS（truncated importance sampling）等修正，以及让两边逐位一致；
- 样本通路：rollout 完成一条就进**样本缓冲**（replay buffer），训练器取够一个 batch 就更新；缓冲的淘汰规则（过期、DAPO 式过滤掉全对 / 全错的组、失败的 rollout）；流式数据加载与"变长 global batch"；
- 异步下的权重同步频率与方式：不再是"每步一次、全员停下"，而是推理引擎在请求之间换权重、或多个推理实例轮流更新；正在生成的请求怎么办——中断重来、还是记下版本继续；
- verl 的 `colocate_async` / `separate_async` 里这些机制的实现：replay buffer、staleness 策略、流式 dataloader、异步 checkpoint 恢复；AReaL 的完全异步设计（rollout controller + 样本缓冲 + 版本管理）在[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html)对照。

核心问题是：

> **同步的墙拆掉之后，进入训练的样本在哪几处偏离了当前策略？为了量出并修正每一处，系统要多记什么、多算什么，各付多少代价？**

实践：在 8 卡上用 verl 的 `colocate_async` 模式跑一个小模型的 GRPO，对比 $$k = 0, 1, 2, 4$$ 的吞吐与 reward 曲线；记录两侧 logprob 的差并人为放大（推理侧换 FP8）观察影响。

### 9. Agentic rollout：多了环境，GPU 侧怎样变

rollout 不再是「推理引擎批量生成」，而是「模型与环境交替几十轮」。这一篇只把环境当成「平均等 30 秒」，看它给推理引擎带来什么。

这一篇会覆盖：

- 一条轨迹怎样生成：模型写一段、解析工具调用、环境执行、结果接回上下文；几万 token，八成来自环境，不进 loss；
- **token 连续性**：只编码新增的消息、直接拼 id，把旧的解码再编码会得到另一串 id；
- **前缀缓存与 KV 逐出**：命中时每轮只算新增的，不命中时整个上下文从头算，差十倍；KV 池只放得下三分之一的轨迹时，LRU 下几乎不命中；
- 把 KV 留住的办法（卸载到主机内存、粘性路由），以及 rollout 的 **PD 分离**；
- GPU 账：32 张卡做这一步要多少秒，换一种任务哪些数会变；
- verl 的 agent loop：组件、一条轨迹经过的路、多模态。

核心问题是：

> **rollout 多了环境之后，GPU 侧的工作量怎样变，卡为什么反而不够？在推理引擎这一侧能做什么？**

实践：用 verl 的 agent loop 在小模型上跑多轮 RL，看前缀缓存命中率；把在跑的轨迹数翻倍，看命中率和 prefill 时间怎样变。

### 10. 沙箱与环境服务：几千个环境怎样建、怎样管

上一篇的「等 30 秒」里，是一个容器在跑模型写的代码。这一篇把它打开。

这一篇会覆盖：

- 一个沙箱的一生：最小接口、会话表、租约、热池，建一个要多久；
- 隔离与判分：沙箱的边界就是 reward 的边界，判分换一个干净的沙箱；镜像按任务，分发是主要工程量；
- 环境与 reward 做成服务：现成的 agent（Claude Code、mini-SWE-agent）不改代码接进训练，由网关把请求拼回轨迹；规则、沙箱、生成式 RM 三种 reward 走一条通路；
- 失败怎么处理：模型的错记 0 分，平台的错作废重跑；有副作用的命令不能盲目重发；
- 长尾与调度：环境耗时的方差让异步成为必需，沙箱执行中不能中断；
- rollout GPU、训练 GPU、沙箱 CPU 三个池的配比；
- 选型：自建、托管服务、环境协议，以及 DeepSeek 的 DSec 和 Amazon 的 Sandman。

核心问题是：

> **一个沙箱从创建到销毁要经过什么，怎样保证模型刷不了分？几千个一起跑时，坏了的怎么算，要配多少台机器？**

实践：搭一个最小的沙箱服务，判分放在另一个干净的沙箱里；杀掉训练进程，确认沙箱会被收回；测量每轮的环境耗时分布，算出要多少沙箱。

### 11. verl 源码导读：从一个 GRPO 配置追到每个 worker

这一篇进入源码。前面各篇的每个机制在 verl 里都有实现，这一篇按"一个配置文件怎样变成一组 Ray worker、一步训练怎样在它们之间流动"的顺序把它们串起来，末尾用一节看两个取向相反的框架在哪里与 verl 分道。

这一篇会覆盖：

- **控制流**：`verl/trainer/ppo/` 的单控制器训练循环——v1 统一 trainer 下 `sync` / `colocate_async` / `separate_async` 共享一套控制流、replay buffer 与指标；从 `main_ppo` 的入口读到一步里 generate → reward → old logprob / ref → advantage → update 的每个阶段各由哪个 worker 组执行、数据以什么形态（tensordict）在控制器与 worker 之间搬运；
- **worker 组织**：`verl/single_controller/` 的 `RayWorkerGroup` 与 `@register` 分发装饰器（单控制器怎样把一次调用广播到一组 SPMD 进程并收回结果）；`verl/workers/` 的角色（actor / rollout / ref / critic / RM）与 model engine 抽象（FSDP、Megatron、VeOmni 后端在同一个 `TrainingWorker` 接口后面）；Ray 的资源池与 placement group 怎样表达共置与分离；
- **rollout 的接入**：server 模式——vLLM / SGLang 作为独立服务启动，agent loop 经 Ray actor 调用它的 `generate`（OpenAI 兼容的 HTTP 接口也起着）；`sleep` / `wake_up` 在哪里被调用、CUDA graph 与 KV 池的重建发生在哪一步；
- **权重同步**：checkpoint engine 的几条路（NCCL 广播、NIXL / Mooncake、`sharded_nixl` 分片直写、`delta_sharded`）在代码里怎样被选择、分桶与流水在哪一层、量化传输的 scale 在哪算；Megatron-Bridge 的参数名映射怎样被调用；
- **样本通路与异步**：replay buffer 的入队 / 淘汰 / 取 batch、staleness 的 `drop` / `wait`、流式 dataloader、异步 checkpoint 恢复——[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的机制各落在哪个类；
- **agent loop**：多轮 rollout 的循环、工具调用的解析、continuous token 的边界处理、uni-agent 网关的会话；
- **对照一节**：**slime** 与 verl 的分歧点——不做后端抽象、只绑 Megatron + SGLang 并原样透传参数（`--sglang-*`），`generate`、`train`、`update_weights` 三次调用；为什么"少一层抽象"在这类系统里可以是优点，代价是什么。**AReaL** 与 verl 的分歧点——只有完全异步一种形态：rollout controller、样本缓冲、`generate` / `update_weights` 两类请求交错、部分 rollout 与版本管理是核心而不是可选项；它的 decoupled PPO loss 为什么必须与系统一起设计。

核心问题是：

> **一步在 verl 里走一整圈：一条样本从推理引擎进训练器，一个参数从优化器更新完成到推理引擎用它生成下一个 token，各经过哪些函数、哪些进程、哪条链路？slime 和 AReaL 在这一圈的哪一段做了不同的选择？**

实践：在 8 卡上用 verl 跑一个小模型的 GRPO，打开 Ray dashboard 与 profiler，把一步的时间线对到本篇讲的每个函数上；把[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)、[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)与[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)量到的切换、同步、等待各落在时间线的哪一段标出来。

### 12. 配置、可观测与排障：从一张卡的比例到一条 hang 的排查

这一篇把前面各篇变成决策与运维：给定模型、GPU 数与任务形态，推出系统形态与配置；跑起来后看什么、坏了怎么查。

这一篇会覆盖：

- 配置的推导顺序：先按[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)算三段的时间 → 按[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)选形态与配比 → 训练侧的并行配置（FSDP / Megatron 的 TP / PP / EP / CP，与预训练相同的逻辑但 batch 形态不同——变长、按 token 数打包）→ 推理侧的并行配置（vLLM 的 TP / EP / DP、KV 池大小、最大并发）→ 权重同步方式；MoE 模型两侧都要 EP，长上下文训练侧要 CP；
- 全步 MFU：把三段的 FLOPs 除以全部 GPU 的峰值 × 墙钟，得到整个 RL 步的利用率——它才是要优化的数字；逐项拆解损失（rollout 长尾、切换、同步、训练 MFU、环境等待）；
- **RL 状态的 checkpoint**：除了训练状态，还有样本缓冲、数据集位置、rollout 引擎里正在生成的请求、异步下的策略版本表；恢复时重放还是丢弃进行中的 rollout；异步 trainer 的恢复语义；
- **确定性**：RL 的 reward 曲线对随机性极敏感，排障的前提是两次运行能对齐——vLLM 的确定性推理、训练侧的确定性算法、采样种子；开关能固定单个请求和训练侧的算子，固定不住样本到达的顺序，所以回归测试要回放同一批轨迹；
- **开训前的冒烟检查**：权重同步校验（名字与字节对账、第 0 步逐参数与快照比、固定 prompt greedy 对比）、同步形态下的训推一致性基线、小配置的确定性回归、恢复演练与告警演练；
- 常见故障：跨引擎的 NCCL 进程组 hang（训练与推理各自的通信在同一批卡上交叉）、权重同步中途的显存峰值 OOM、sleep / wake_up 之后的 CUDA graph 失效、训推 logprob 差异过大导致的 NaN 与 reward 崩塌、沙箱泄漏耗尽 CPU 集群、Ray 的对象存储溢出；每一类的信号与排查路径；
- 可观测：三段各自的 token/s 与 GPU 时间、每步的切换与同步耗时、off-policy 指标、rollout 长度分布与长尾、MoE 的专家负载均衡、环境的排队与失败率；哪些该告警；
- 异步的信号与诊断：staleness 分布、$$\rho$$ 的分布、被裁掉的比例、缓冲区深度、两侧的等待时间、训练器与推理引擎两侧 logprob 的差（verl / slime 把它做成了测试项）；换成异步后 reward 曲线的斜率变缓，怎样用这些信号区分 staleness、训推不一致与缓冲区淘汰规则；
- 与平台的接口：一个 RL 任务向调度器申请的是"两类 GPU 池 + 一个 CPU 池 + 若干服务"，gang scheduling、弹性与抢占的语义与预训练任务不同；本篇只给出引擎侧的要求。

核心问题是：

> **凌晨两点告警：reward 曲线从上升变成平台，步时间没变，没有报错。十分钟内你要判断是 staleness 涨了、是训推不一致、是某个沙箱池挂了导致 reward 全为零、还是权重同步漏了一部分参数。你需要的每一个信号，在开训前有没有采集？**

实践：为练手项目搭起完整的指标面板；人为制造三类故障（拖慢一个推理实例、关掉一半沙箱、跳过一个 bucket 的权重同步）并用面板定位；写出这个任务的配置推导记录与值班手册。

### 14. 系列总结与通关自测

最后一篇不讲新内容：把各篇正文压成一张「问题 → 结论 → 必记数字」的表并逐篇回顾，拎出贯穿全系列的几条线与常见误区，然后给一套三段式通关自测——十道判断与计算、五道跨篇综合、若干道面试题，答案各自折叠，附「读过 / 掌握 / 能教人」的判据。各篇末尾的自测检验的是一篇读懂了没有，这一篇检验的是各篇能不能连起来用；读完正文再做。

## 贯穿全系列的实践线

系列的练手线是**一张能算到几百卡的账，和一个在 8 卡上能验证它的 GRPO 配置**。几百卡的 RL 集群不是每个读者都能拿到的，但账是可以在 8 卡上验证、再用数学外推的。各篇末尾的"实践"是给读者的动手建议，对应的是：

| 篇 | 练手内容 | 要点 |
|---|---|---|
| [《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html) | 在笔记本上跑通 `train_grpo.py` 与一个 placement group 例子 | 传 ObjectRef，只在最后取结果 · 放不下的 bundle 整组等待 |
| [第一篇：一步 RL 的结构](/rl-step-anatomy-from-one-prompt-to-two-syncs.html) | 手算一步 GRPO，再读 verl 一步的阶段划分 | 一道题、四条回答的 25 行代码（在正文里） · `verl/trainer/ppo/` 的各阶段对上 t0–t3 |
| [第二篇：RL 框架的编程模型](/rl-programming-model-separating-control-plane-and-data-plane.html) | 读 verl 的单控制器（无配套脚本） | `verl/single_controller/` 的分发模式 · 控制器一步发几次调用 |
| [第三篇：样本通路](/rl-sample-path-transferqueue-and-replay-buffer.html) | 读 verl 的样本通路（无配套脚本） | 一步里 TransferQueue 的几次调用 · 谁存、谁取 |
| [第四篇：权重同步](/weight-sync-from-training-shards-to-inference-shards.html) | 最小的 FSDP2 → vLLM 权重同步 | gather · 映射 · NCCL 广播 · collective_rpc · 各段耗时 |
| [第五篇：负载画像](/rl-step-ledger-flops-bytes-seconds.html) | RL 一步账本 | 三段 FLOPs · 显存 · KV · 时间 · 利用率上限（配套脚本 `rl_ledger.py`） |
| [第六篇：系统形态](/rl-system-topologies-colocate-disaggregate-async.html) | 账本加系统形态 | 共置 / 分离 / 异步 · 配比 · 气泡与墙钟 |
| [第七篇：共置](/colocated-trainer-and-rollout-engine-memory-handoff.html) | 8 卡共置 GRPO | 切换耗时与显存归属对账 · sleep level 对比 |
| [第八篇：异步与 off-policy](/async-rl-staleness-partial-rollout-and-off-policy-correction.html) | 异步对比实验 | k = 0 / 1 / 2 / 4 · 吞吐与 reward · 训推 logprob 差 |
| [第九篇：Agentic rollout](/agentic-rollout-what-changes-on-the-gpu-side.html) | 多轮 RL 的前缀缓存 | 命中率 · 在跑的轨迹数 · prefill 时间 |
| [第十篇：沙箱与环境服务](/sandboxes-and-environment-services-building-and-running-thousands.html) | 最小的沙箱服务 | 干净沙箱判分 · 租约回收 · 环境耗时分布 |
| [第十一篇：verl 源码导读](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html) | verl 一步的时间线对函数 | Ray dashboard · profiler · 切换 / 同步 / 等待各落在哪一段 |
| [第十二篇：配置、可观测与排障](/rl-post-training-configuration-observability-and-troubleshooting.html) | 面板、故障注入与值班手册 | 全步 MFU · 三类故障定位 · 配置推导记录 |

Table: 各篇末尾「实践」对应的动手内容

只有[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的账本有配套脚本（`ai-learning-labs` 的 `rl-post-training-infra/`），其他各篇把新引入的机制直接用公式与表格记进这张账，不再单独给脚本——它们要验证的东西（切换耗时、同步秒数、staleness 曲线）都要在真实 GPU 上量，纸面模型给出的是量之前该期待的数字。读完[《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html)，读者手上有三样东西：

1. 一套算法：对任意模型、任务形态与 GPU 数，给出三段时间、利用率上限与推荐的系统形态；
2. 一份配置：在 8 卡上验证过、有外推依据的 GRPO 配置；
3. 一套运行方案：包含权重同步、异步控制、环境调度、checkpoint 与告警。

与它平行的源码阅读线：

| 篇 | 项目 | 源码位置与看点 |
|---|---|---|
| [《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html) | Ray · KubeRay | Task／Actor 提交接口 · placement group · RayCluster、RayJob、RayService 的类型定义 |
| [第一篇：一步 RL 的结构](/rl-step-anatomy-from-one-prompt-to-two-syncs.html) | verl | `verl/trainer/ppo/` 的一步控制流（只看阶段划分）· `verl/trainer/ppo/core_algos.py` 的优势与损失 |
| [第二篇：RL 框架的编程模型](/rl-programming-model-separating-control-plane-and-data-plane.html) | verl | `verl/single_controller/base/decorator.py` 的 `@register` · `verl/trainer/ppo/v1/trainer_base.py` 的 `_step_once` |
| [第三篇：样本通路](/rl-sample-path-transferqueue-and-replay-buffer.html) | verl | `verl/trainer/ppo/v1/replay_buffer.py` · `verl/utils/transferqueue_utils.py` 的 `tqbridge` · 外部包 `transfer_queue` |
| [第四篇：权重同步](/weight-sync-from-training-shards-to-inference-shards.html) | verl | checkpoint engine（NCCL / NIXL / sharded_nixl / delta_sharded）· 权重名映射；Megatron-Bridge |
| [第四篇：权重同步](/weight-sync-from-training-shards-to-inference-shards.html) | vLLM | collective_rpc 与 load_weights 路径 |
| [第六篇：系统形态](/rl-system-topologies-colocate-disaggregate-async.html) | verl | `verl/trainer/ppo/v1/` 三种 trainer 模式 · Ray 资源池 |
| [第七篇：共置](/colocated-trainer-and-rollout-engine-memory-handoff.html) | vLLM | `vllm/device_allocator/cumem.py` · sleep / wake_up 路径；SGLang `torch_memory_saver` |
| [第七篇：共置](/colocated-trainer-and-rollout-engine-memory-handoff.html) | verl | `verl/workers/` 的 hybrid engine 与 sleep / wake_up 调用点 |
| [第八篇：异步与 off-policy](/async-rl-staleness-partial-rollout-and-off-policy-correction.html) | verl | replay buffer 与 staleness 策略 · 流式 dataloader · 异步 checkpoint 恢复 |
| [第九篇：Agentic rollout](/agentic-rollout-what-changes-on-the-gpu-side.html) | verl | agent loop · continuous token · 粘性路由 · vLLM PD 副本 |
| [第十篇：沙箱与环境服务](/sandboxes-and-environment-services-building-and-running-thousands.html) | verl、slime | `BaseTool` 与 reward loop · uni-agent 网关 · slime 的 `Sandbox` 接口 |
| [第十一篇：verl 源码导读](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html) | verl | main_ppo 入口 · `verl/single_controller/` · `verl/workers/` · `verl/trainer/ppo/v1/`；对照 slime 的三段通路与 AReaL 的 rollout controller |
| [第十二篇：配置、可观测与排障](/rl-post-training-configuration-observability-and-troubleshooting.html) | verl | off-policy 与 MoE 负载指标 · 异步 checkpoint 恢复；vLLM 确定性推理 |

Table: 与实践线平行的源码阅读线


## 前置要求与说明

### 前置要求

- 理解分布式训练的状态与并行：知道 FSDP / Megatron 把参数、梯度、优化器状态切在哪、每参数 16 字节从哪来、TP / PP / DP / EP 各是什么（[《大规模训练工程》](/large-scale-training-from-parallelism-to-fault-tolerance.html)前两篇的内容）；
- 理解 LLM 推理引擎的基本机制：prefill 与 decode 的形态差别、KV cache 的字节数、连续批处理、TP 部署（[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)的[《Scheduler》](/scheduler-batch-and-fairness.html)、[《KV Cache》](/kv-cache-memory-core.html)与[《Multi-GPU》](/multi-gpu-scaling-strategies.html)等篇的内容）；
- 知道 GRPO / PPO 一步在做什么：采样、打分、更新，参考模型与 KL，重要性比与 clip（[《后训练》的《在线 RL》](/online-rl-ppo-grpo-and-the-rlhf-trio.html)讲的内容；本系列[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html)会用一道题手算一遍，复述所需的最小集）；
- 能读 Python 源码、用 profiler 看时间线；
- 至少一台 8 卡 GPU 机器（Ampere 或更新）用于实践；几百卡的内容以计算外推与公开数据为主。

不要求：

- 用过 verl；
- 了解 RL 算法的推导；
- 了解 NCCL 内部或 CUDA 编程。

### 框架与版本基线

- **Ray 2.61.0**、**KubeRay v1.8.0**：用于前置篇的进程、调度与 Kubernetes API；
- **verl v0.10.0**（2026-12-03）为全系列的源码对象：统一的 v1 trainer（`sync` / `colocate_async` / `separate_async`）、model engine（FSDP / Megatron / VeOmni）、rollout server 模式、checkpoint engine（含 `sharded_nixl`、`delta_sharded`）、agent loop 与 uni-agent；移到 verl-recipe 的 `fully_async_policy`、`one_step_off_policy` 引用提交 `fa64d1c`；
- 对照框架出现在三处：[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)按演进对照各框架走到了哪一步，[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html)末节对照实现，个别机制处点到为止。版本：**slime v0.4.0**（2026-10-09）；**AReaL v2.1.2**（2026-12-05），异步机制另以其论文（Fu 等 2025，arXiv 2505.24298）为准；**OpenRLHF v0.12.0**（2026-11-27）、**NeMo RL v0.8.0**（2026-11-06）、**TRL v1.21.0**（2026-12-29）、NeMo-Aligner v0.7.0 与 DeepSpeed-Chat（DeepSpeedExamples 2025-07 的提交），和 **SkyRL v0.5.0**（2026-11-16）、**prime-rl v0.13.0**（2026-12-21）、**Miles v0.2.1**（2026-12-23）一起，只在《RL 框架的编程模型》里出现；
- 推理引擎以 **vLLM v0.35.0** 为主（与《大模型推理系统揭秘》一致；verl v0.10.0 发布时默认配的是 0.34.0，两者的组合本系列只核对了源码，没有在 GPU 上跑过），SGLang 作为对照；训练器以 **PyTorch 2.14.0**（vLLM v0.35.0 依赖的版本）的 FSDP2 与 **Megatron Core 0.21.0** 为准；
- 硬件以 **H100 SXM**（80 GB HBM3，BF16 dense 约 989 TFLOPS）为默认分析对象，节点内 8 卡 NVLink、节点间 InfiniBand；模型以 **Llama-3-8B / Qwen3-32B** 规格的 dense 模型与 **DeepSeek-V3** 规格的 MoE 为主要算例；给出的公开数字均注明来源（HybridFlow、AReaL、DeepSeek-R1、Kimi k1.5、各框架的 release note），实测会因集群与版本而异。

这个领域的框架仍在快速迭代，正文以**机制**为主：显存让渡、布局映射、传输方式、staleness 控制、环境服务化——这些在四个框架里的写法已经趋同，比任何一个框架的配置项稳定。源码引用只到目录与关键函数，不引用行号。

### 关于"几百卡"

正文中的"几百卡"指 64–512 张 GPU 量级，这是当前开源框架公开配方（7B–70B dense、几百 B 的 MoE）的常见规模；千卡以上的 RL 任务在方法上相同，差别在权重同步的带宽压力与沙箱集群的规模再高一个量级，正文会在相关位置标注。




## 最终目标

读完这套系列之后，面对任何一个 RL 后训练任务——无论是自己配的、别人交接的、还是利用率上不去要接手排查的——读者应该能够回答：

| 读者带着的问题 | 去哪一篇 | 那一篇给的答案 |
|---|---|---|
| 一步 RL 在算什么？有哪几个作业、谁等谁？生成和训练为什么不能放在一组卡上一起跑？ | [《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html) | 一道题手算到更新，一步的时间线与两道墙，三个作业在瓶颈、显存、并行配置上的三点不同 |
| 谁来指挥三个作业？样本和权重走哪条路？ | [《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html) | 从多控制器到控制面与数据面分离的四个阶段，九个框架各走到哪 |
| 一步的样本从推理引擎到训练器经过哪些进程？控制器上流过多少字节？ | [《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html) | 样本存进 TransferQueue，只以键与标签经过控制器 |
| 新权重怎么进推理引擎？传多少、走哪条链路、几秒？ | [《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html) | 布局映射的三套命名，与四类传输方式的耗时 |
| 一步里生成、打分、训练各花多少 GPU·秒？上限是多少？ | [《负载画像》](/rl-step-ledger-flops-bytes-seconds.html) | 三段的 FLOPs、显存与秒数，和它们之间的比例 |
| 这个任务该共置、分离还是异步？GPU 怎么分？ | [《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html) | 等不等最长的回答、分不分两个池，一张决策表 |
| 每步的显存切换搬多少字节、要几秒？ | [《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html) | 让渡接口与一次切换的时间线 |
| 拆掉同步墙之后，样本在哪几处偏离当前策略？修正各要多少代价？ | [《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html) | 每一处偏离的来源，要多记的量、修正与代价 |
| Agent 训练里 GPU 为什么反而不够？ | [《Agentic rollout》](/agentic-rollout-what-changes-on-the-gpu-side.html) | KV 逐出、低并发 decode 与 GPU 账 |
| 几千个沙箱怎样建、怎样判分、要配多少台机器？ | [《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html) | 沙箱的一生、失败分类与三个池的配比 |
| verl 把权重同步、样本通路实现在哪？ | [《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html) | 从一个 GRPO 配置追到每个 worker |
| 利用率差在哪一项？reward 曲线变缓或任务坏了从哪开始查？ | [《配置、可观测与排障》](/rl-post-training-configuration-observability-and-troubleshooting.html) | 全步 MFU 的损失分解，异步的诊断信号与三类故障的信号 |

Table: 读者带着的十个问题各去哪一篇

最终目标是三种能力：

1. **算账能力**：给定模型、任务形态（对话 / 推理 / Agent）与 GPU 数，算出三段的时间与显存、推荐系统形态与配比，并解释利用率的理论上限；
2. **实现能力**：读懂并修改 verl（或同类框架）里的显存让渡、权重同步、异步控制与环境接入，或不依赖框架把这几段自己写出来；
3. **运维能力**：为一个持续数天到数周的 RL 任务设计 checkpoint、确定性、监控与告警方案，让它在推理引擎、训练器、沙箱集群三方都可能出问题的前提下把全步利用率维持在可解释的水平。

这是 AI-Infra 引擎层里训练与推理两条主线**会合**的那一块：训练引擎与推理引擎不再各管一段，而是在同一个循环里、同一组 GPU 上轮流工作。

[^q0]: 把 RL 一步看成**三个形态不同的作业加两次同步**：生成（serving 作业，memory-bound 的 decode，要 KV cache）、打分（几次前向或外部服务）、训练（compute-bound 的分布式训练步，要参数 + 梯度 + 优化器状态），同步是「样本从推理引擎到训练器」与「权重从训练器到推理引擎」。共享 GPU 有两个独立的选择。**分不分两个池**：共置是同一组卡上两套引擎分时复用，切换时卸载 / 重载显存，权重同步走同卡 CUDA IPC；分离是推理与训练各占一组卡，权重同步走跨机的 RDMA / NCCL，要按两边时间相等定配比。**等不等最长的回答**：同步要等，长尾拖住全部卡；异步凑够一批就训练，允许样本落后几个版本，用 off-policy 修正补上。verl 一套代码覆盖这些组合，系列沿它读源码并给每种形态算算力、显存、时间与同步字节数的账。
[^q1]: 三个作业加两次同步，按时间是：t0 推理引擎持有 $$\theta_t$$，先 prefill 再 decode，直到最后一条回答结束；t1 样本交给打分（规则 / 验证器几乎不占时间，代码沙箱几十秒到几分钟，奖励模型是一次前向）；t2 样本与 reward 交给训练器（同步 ①），做参考前向、旧策略前向、优势和更新；t3 新权重发回推理引擎（同步 ②）。两道墙：训练器从 t0 空到 t2，等这一步的样本全部生成并打完分；推理引擎从 t1 空到下一步的 t0，等新权重训完并同步回来。详见[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html#四一步的时间线与两道墙)。
[^q2]: 十样东西。只活一步的：prompt、回答 token、推理侧与重算的 $$\log \pi_{old}$$、$$\log \pi_{ref}$$、reward 与 advantage、新权重；活得更短的：在飞序列的 KV（一条写完即释放）、梯度（更新完即释放）；活整个作业的只有优化器状态。回答 token 由推理引擎的采样器产生，供打分、旧策略与参考前向、训练消费；新权重由训练器的优化器更新产生，供推理引擎消费。8B 推理场景下回答 token 几百 MB、每份 logprob 约 270 MB、新权重按 fp32 发是 32 GB，全部序列的 KV 放不下，所以必须分波。详见[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html#3-一步里产生的十样东西谁产生谁消费活多久)。
[^q3]: 三点不同。瓶颈：decode 受 HBM 带宽限制，训练受算力限制，同一张卡同一时刻只能被一种用法用满；显存主体：生成要尽量大的 KV 池，训练要放下 $$16N$$ 训练状态与激活，两者争同一块显存；并行配置：推理引擎与训练器的分片布局不一样，所以同步 ② 不是简单的拷贝。共置、分离、异步是三种不同的应对。详见[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html#五三个作业为什么互斥)。
[^q4]: 单控制器加 worker 组（HybridFlow）。一个 driver 进程写算法流程，每一步是对某个 worker 组的一次调用；worker 组内部按 SPMD 跑分布式计算；资源池决定 worker 组落在哪些卡上，共置和分离的差别只在这一层。代价有两个：每次调用的参数和返回值经过控制器，每次调用是一个同步点。演进方向是控制面与数据面分离：样本离开 driver（verl v1 只传键），生成离开逐步驱动（server 模式与异步）。详见[《RL 框架的编程模型》](/rl-programming-model-separating-control-plane-and-data-plane.html)。
[^q5]: 推理实例生成的样本以键值存进 TransferQueue 的存储单元；控制器调用 worker 组时只传 `KVBatchMeta`（键与标签），训练器的各个 rank、ref worker 等按键自取张量。8192 条 × 8K token 的样本是几百 MB 到几 GB，不随调用走；driver 自己只读回结果列，用来改名、算优势和指标。详见[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)。
[^q6]: 生成 $$B \times G \times \bar L = 512 \times 16 \times 8\text{K}$$，约 6700 万 token；KV 每 token 128 KiB、每条序列 prompt + 回答约 8.7K token，全部序列的 KV 是 9.33 TB，而 64 张 H100 的全部显存只有 5.1 TB，所以 rollout 必须分波：单实例并发约 92 条，64 个实例共 5900 条并发，8192 条序列分 1.4 波。详见[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html#三字节账四份显存与放不下的-kv)。
[^q7]: 按 64 张卡轮流做每一段算：生成 602 秒（吞吐 405.3 秒 + 长尾 196.4 秒）、参考与旧策略前向 72 秒、训练 136 秒，一步墙钟 810 秒，**生成 74%、训练 17%、前向 9%**。FLOP 上训练占一半、生成只占六分之一，时间却反过来，因为 decode 每步把整块 HBM 读一遍（约 36 毫秒），MFU 只有个位数，还有长尾。详见[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html#四秒的账为什么生成占四分之三)。
[^q8]: 全步 MFU = 一步总 FLOP ÷（卡数 × 峰值 × 一步墙钟）= $$6.80 \times 10^{18} / (64 \times 989 \times 10^{12} \times 810)$$ ≈ **13%**（生成阶段 4%、训练阶段 40%，按时间加权）；对话场景回答短，上限 29%。它是上限而不是估计：每段都按理想值算，没算任何等待与搬运。详见[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html#5-一步的墙钟与全步-mfu)。
