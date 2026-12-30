---
layout: slides
title: "RL 后训练基础设施：rollout 与训练如何共享一组 GPU"
subtitle: "系列精华 · Ray 前置与 RL 主线，一本账：FLOP · 字节 · 秒"
permalink: /slides/rl-post-training-infra.html
series: rl-post-training-infra
date: 2026-08-11 23:30:00 +0800
author: arganzheng
description: "《RL 后训练基础设施》系列的分享用幻灯片：Ray 的任务、进程与组预留，一步 RL 的三个作业、两次同步与单控制器、样本通路、权重同步从训练分片到推理分片、FLOP / 字节 / 秒三本账、共置 / 分离、同步 / 异步各种排法的墙钟与利用率、共置的显存换手、异步的 staleness 与 off-policy 修正、Agentic rollout 的 KV 与 GPU 账、沙箱与环境服务、verl 源码、配置推导、可观测与排障。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> RL 训练的一步是**三个形态不同的作业加两次同步**；把它们的算力、显存、时间与两次同步的字节数追踪清楚，系统形态、权重同步、异步、环境调度都是在**这张账上做交换**。

| 作业 | 形态 | 对 GPU 的用法 |
|---|---|---|
| 生成（rollout） | decode，**memory-bound** | 权重 + 大 KV 池 |
| 打分 + 前向 | prefill，compute-bound | 三个模型的 logprob |
| 训练 | GEMM，**compute-bound** | 16 B / 参数的训练状态 |

两者对显存的要求互斥、中间隔两道同步的墙——公开报告里 rollout 占墙钟 60–80%、GPU 利用率常在 30% 以下，全部来自这个结构。

<aside class="notes" markdown="1">
总纲：/rl-post-training-infrastructure.html。三条线索：账本线（FLOP · 字节 · 秒）、形态线（共置 / 分离 / 异步）、框架线（verl，末尾对照 slime 与 AReaL）。
</aside>

---

## RL 主线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：RL 主线的四个部分：一步怎么跑、放到卡上、负载升级、落地
flowchart LR
    subgraph P1["一步怎么跑"]
        direction TB
        R1["01 一步的结构"] --> R02["02 编程模型"]
        R02 -- "同步 ①" --> R2["03 样本通路"]
        R02 -- "同步 ②" --> R3["04 权重同步"]
    end
    subgraph P2["放到卡上"]
        direction TB
        R4["05 负载画像"] -- "记账" --> R5["06 系统形态"]
        R5 -- "只有共置" --> R6["07 共置"]
        R5 -- "只有异步" --> R7["08 异步"]
    end
    subgraph P3["负载升级"]
        direction TB
        R8["09 Agentic rollout"] --> R81["10 沙箱与环境服务"]
    end
    subgraph P4["落地"]
        direction TB
        R9["11 verl 源码"] --> R10["12 配置推导"] --> R11["13 可观测与排障"]
    end
    P1 --> P2
    P2 --> P3
    P3 --> P4
```

<aside class="notes" markdown="1">
先用 Ray 的 Task、Actor 与 placement group 解释 worker 组怎样落到卡上。核心模型：一步 RL = 三个作业（生成、打分、训练）+ 两次同步（① 样本从推理引擎进训练器，② 新权重从训练器回推理引擎）。四个部分：01–04 讲一步怎么跑，和选哪种形态无关——01 三个作业与两次同步的时间线、两道墙，02 谁指挥三个作业（单控制器 + worker 组），03 同步 ①（样本通路），04 同步 ②（权重同步）；05–08 讲把这一步放到卡上——05 先算三个作业的账，06 各种排法的时间模型、长尾、配比，07 只有共置才有的显存换手，08 只有异步才有的样本过期；分离不单开一篇，配比在 06、12，跨机同步在 04。09、10 是负载变了，生成作业里多了环境：09 看 GPU 侧（KV 留不住，卡反而不够），10 看环境侧（几千个沙箱怎样建、怎样管），长尾放大到让异步从「可以考虑」变成「必须」。11 是源码，12 从模型和卡数推出一份配置，13 讲出了问题怎样发现、定位和恢复。
</aside>

---

## 00 · Kubernetes 上的 Ray

**集群调度作业，Ray 调度作业内的调用。**
{: .concl}

![两个单卡 bundle 在四种策略下放到哪里](/img/in-post/ray-actors-placement-groups-and-kuberay-pg-strategies.svg)

<aside class="notes" markdown="1">
固定训练 rank 用 torchrun 就能启动。一个程序要动态分派 CPU/GPU 工作、复用常驻模型时才考虑 Ray。Task 是一次执行，Actor 留住进程状态；ObjectRef 让程序不等结果就能把它交给下一个调用。图中情形甲的两张空卡分居两台节点，给不了需要同机的两个 Worker，STRICT_PACK 整组等待，一张卡也不占；placement group 先预留，vLLM 和 verl 再绑定 Actor。原文：[《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html)。

故障时，Actor 重建不恢复应用状态。部署时是两级调度：Kubernetes 放 Worker Pod，Ray 在 Pod 申报的资源里放 Task 和 Actor。Data、Train、Tune、Serve 和 RLlib 这些上层库与 PyTorch、vLLM、verl 这些外部框架并列在 Core 之上：Serve 可以部署 vLLM，verl 则直接调用 Core。
</aside>

<!-- v -->

## 00 · Ray on Kubernetes：大房东与二房东

**Kubernetes 放 Pod，Ray 在 Pod 里放函数和模型进程。**
{: .concl}

| | Spark on K8s | Flink on K8s | Ray on K8s |
|---|---|---|---|
| 向 K8s 要什么 | Executor Pod | TaskManager Pod | Head Pod 与 Worker Pod |
| 拿到后自己排什么 | task 排进 core | subtask 排进 slot | Task、Actor 排进 CPU、GPU |
| 调度对象 | 同构的数据处理 task | 提交前定好的拓扑 | 任意 Python 函数与常驻模型进程 |

Table: 三种框架与 Kubernetes 的搭配

<aside class="notes" markdown="1">
例子：两台 8 卡机器跑 GRPO。Kubernetes 放 3 个 Pod：Head（num-cpus=0）和两个 8 卡 Worker Pod；开了 autoscaler 时，Ray 缺资源会回头让 KubeRay 加 Pod，空闲的再删掉。Ray 在里面放 8 个 vLLM Actor、8 个训练 Actor，每个 Actor 只看得见自己那张卡。每轮按生成 → 打分 → 训练走：回答的 ObjectRef 同时交给打分 Task 和训练 Actor，打分 Task 借空闲 CPU Worker、只返回分数。全交给 Kubernetes 不行：每次调用起一个容器以秒计，容器之间传不了内存对象，也管不到 Pod 里哪个进程用哪张卡。整组调度两层都要：Volcano、Kueue 让一个 Ray 集群的 Pod 整组起来，placement group 让集群里的一组 Actor 整组占到资源。
</aside>

<!-- v -->

## 00 · KubeRay：从 YAML 到 Pod

**你写 RayCluster，KubeRay 建 Pod 并在里面执行 `ray start`。**
{: .concl}

![一份 RayCluster 经 KubeRay 调和成 Head Pod、Service 和 Worker Pod](/img/in-post/ray-actors-placement-groups-and-kuberay-raycluster.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
KubeRay 是 Kubernetes Operator：headGroupSpec 变成 Head Pod（ray start --head，开了 enableInTreeAutoscaling 时多一个 autoscaler sidecar），workerGroupSpecs 变成 Worker Pod（init 容器 wait-gcs-ready 等 GCS 就绪，再 ray start --address=<集群名>-head-svc:6379）。rayStartParams 没写的项按容器 limits 补，所以 8 卡 Worker Pod 向 Ray 申报 {"CPU": 64, "GPU": 8}。RayJob、RayService 在 RayCluster 之上再管一次作业或一个在线服务。原文：[《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html#五kuberay在-kubernetes-上建-ray-集群)。
</aside>

<!-- v -->

## 00 · 一个 Ray 程序的运行视图

**Driver 拿引用提交调用；大结果在 Worker 之间直接传，不经过 Driver。**
{: .concl}

![示例程序的运行视图](/img/in-post/ray-actors-placement-groups-and-kuberay-run-view.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
Driver 是执行 python main.py 的进程。两个 lengths Task 各借一个池里的 Worker 同时执行，返回后 Worker 回池；Counter Actor 是常驻进程，self.tokens 在两次 add 之间保留。Driver 把 ref1、ref2 两个 ObjectRef 交给 add，不用等它们算完，只在最后 ray.get 一次。这里的 [2, 1]、[3] 不超过 100 KiB，随回复回到 Driver；大结果留在节点的对象存储里，由要用它的 Worker 直接去取，不经过 Driver。同一调用方对一个 Actor 的方法按提交顺序执行；要先处理先算完的批次，用 ray.wait。
</aside>

<!-- v -->

## 00 · Owner 怎样记账和回收一个对象

**所有引用者都放手，Owner 才让节点释放副本。**
{: .concl}

![Owner 引用表里 ref1 那一行从创建到删除](/img/in-post/ray-actors-placement-groups-and-kuberay-ownership-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /ray-actors-placement-groups-and-kuberay.html 四.3，原文里这张图可以逐步播放。两台节点：Task 1 在节点一算出大结果 ref1，Counter 在节点二。Driver 是 Owner，引用表里 ref1 那一行：lengths.remote 返回时 pending_creation_ = true、local_ref_count = 1；Task 1 完成后 pending_creation_ = false、locations = {节点一}；提交 add(ref1) 让 submitted_task_ref_count 0 → 1；Object Manager 复制到节点二，locations = {节点一, 节点二}；add 执行完 self.tokens = 3、submitted_task_ref_count 回到 0；del ref1 后 local_ref_count = 0，OutOfScope() 成立；Owner 给 locations 里的每台节点直接发释放请求，这一行删除。源码 Ray 2.61.0 src/ray/core_worker/reference_counter.cc。
</aside>

<!-- v -->

## 00 · 两个作业抢两张卡：placement group 整组预留

**全部 bundle 找到位置才占卡，否则整组等待、一张不占。**
{: .concl}

![两个作业抢两张卡：逐个启动与 placement group 整组预留](/img/in-post/ray-actors-placement-groups-and-kuberay-pg-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /ray-actors-placement-groups-and-kuberay.html 六.3，原文里这张图可以逐步播放。两张空卡，作业甲、乙各要两个单卡 Actor。逐个启动：甲1 占 GPU0、乙1 占 GPU1，甲2、乙2 都在等，死锁。换成 placement group：甲的两个 bundle 都找到位置才一起预留；乙剩 0 张卡，整组等待、稍后重试；甲的两个 Actor 用 PlacementGroupSchedulingStrategy 绑到 bundle 0、1；甲移除组后乙整组预留成功（先 prepare 再 commit）。源码 Ray 2.61.0 src/ray/gcs/gcs_placement_group_scheduler.cc。
</aside>

---

## 01 · 一步 RL 的结构：三个作业与两次同步

**三个作业用法相反、显存互斥，中间隔着两道墙**

![一步 RL 的三个作业与两次同步：推理引擎、打分组件、训练器各自的组件和显存](/img/in-post/rl-step-anatomy-from-one-prompt-to-two-syncs-three-jobs.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /rl-step-anatomy-from-one-prompt-to-two-syncs.html。
生成是 serving 作业（decode，受 HBM 带宽限制，按序列数扩展），打分是 prefill 形态的前向或外部服务，训练是受算力限制的分布式训练步。同步 ① 样本进训练器，8B 推理场景最少约 0.5 GB、verl 实存 3.3–5.0 GB；同步 ② 新权重回推理引擎，verl 的 FSDP 训练侧默认按 fp32 发，4N 字节。一步里产生十样东西：同一批 token 上挂着三份 logprob（采样时的、重算的、参考模型的）；唯一按 token 数线性增长、又放不下的是 KV。谁来指挥这三个作业，见 02。
</aside>

<!-- v -->

### 一道题、四条回答：一步在算什么

![一道题、四条回答在一步 GRPO 里的数值](/img/in-post/rl-step-anatomy-from-one-prompt-to-two-syncs-one-question.svg){: style="max-height: 460px"}

分数 → 优势 → 比值 × 优势 → 更新；权重一变，样本就过期

<aside class="notes" markdown="1">
原文 /rl-step-anatomy-from-one-prompt-to-two-syncs.html#二一步-grpo-在算什么一道题四条回答。
四条回答的分数是 1、0、0、1，同组归一化后优势是 +1、−1、−1、+1。训练时用正在更新的权重重算同一批 token 的 logprob，和采样时记下的相减取指数得到比值，乘优势，再把比值裁到 [0.8, 1.2]。第一次更新前比值都是 1；更新之后比值偏离 1，样本就开始过期，所以每一步都要用新权重重新生成，这就是同步 ② 的来历。loss 为 0 不等于没学到东西：优势一正一负会抵消，要看 reward。
</aside>

<!-- v -->

### 一步里产生的十样东西

![一步里的十样东西各活多久](/img/in-post/rl-step-anatomy-from-one-prompt-to-two-syncs-lifetimes.svg){: style="max-height: 460px"}

三份 logprob 挂在同一批 token 上；只有 KV 放不下，要分波生成

<aside class="notes" markdown="1">
原文 /rl-step-anatomy-from-one-prompt-to-two-syncs.html#3-一步里产生的十样东西谁产生谁消费活多久。
按产生的先后看：prompt、response、采样时的 logprob、KV 来自生成；分数来自打分；重算的 logprob、参考 logprob、优势、梯度和新权重来自训练。大多数在一步之内就用完，优化器状态活整个作业。
</aside>

<!-- v -->

### 一步的时间线与两道墙

![GRPO 严格 on-policy 的一步](/img/in-post/rl-step-anatomy-from-one-prompt-to-two-syncs-grpo-step-timeline.svg){: style="max-height: 420px"}

墙 ①（t2）训练器等样本生成并打完分；墙 ②（t3）推理引擎等新权重

<aside class="notes" markdown="1">
t0 推理引擎先 prefill 再 decode，直到最后一条回答结束；t1 打分；t2 样本与 reward 交给训练器（同步 ①），做参考前向、旧策略前向、优势与更新；t3 新权重发回推理引擎（同步 ②）。共置、分离、异步付的都是这两道墙的钱：共置是每步两次显存切换，分离是墙的一侧空转，异步把两道墙都拆掉、代价是样本过期。
</aside>

<!-- v -->

### 三个作业为什么互斥

| 特征 | 生成 | 训练 |
|---|---|---|
| 瓶颈 | HBM 带宽 | 算力 |
| 显存主体 | KV 池（越大越好） | 16N 训练状态 + 激活 |
| 并行配置 | TP / EP，按延迟与显存定 | TP / PP / DP / CP / EP，按 16N 与通信定 |
| 时间由什么决定 | 最长的序列 | token 总数 |

两边的分片布局不同，所以同步 ② 不是简单的拷贝

---

## 02 · RL 框架的编程模型

**先集中控制，再拿掉样本，最后拿掉逐步驱动**
{: .concl}

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 230, "nodeSpacing": 14}}}%%
%% 图：编程模型的四个阶段：控制面与数据面逐步分离
flowchart LR
    S1["<b>① 多控制器</b><br/>• 控制：每个 rank 各一份<br/>• 样本：rank 间集合通信<br/>• DeepSpeed-Chat、TRL"]
    S2["<b>② 单控制器</b><br/>• 控制：集中到 driver<br/>• 样本：随调用经过 driver<br/>• 权重：组间直连"]
    S3["<b>③ 样本离开 driver</b><br/>• 调用里只传键或引用<br/>• verl v1、slime、AReaL"]
    S4["<b>④ 生成离开逐步驱动</b><br/>• 推理服务常驻，样本进缓冲<br/>• verl 异步模式、AReaL"]
    S1 -- "三处问题" --> S2
    S2 -- "代价一" --> S3
    S3 -- "代价二" --> S4
```

<aside class="notes" markdown="1">
原文 /rl-programming-model-separating-control-plane-and-data-plane.html。
控制面：谁决定下一步做什么；数据面：张量走哪条路。多控制器里每个 rank 两者兼任。单控制器把控制集中到 driver，但样本仍随调用经过 driver（一步约 14 GB），每次调用还是一个同步点。之后两步依次拆掉这两个代价。权重从单控制器起就不经过 driver。到 ④ 时 driver 接近控制面，但仍是命令式、按步推进的，不像 SDN、Kubernetes 那样下发一次期望状态就不管。
</aside>

<!-- v -->

### 从多控制器到单控制器

**预训练的写法放进 RL 有三处问题，混合写法各交给一层**

| 问题 | 多控制器（DeepSpeed-Chat） | 单控制器 + 组内多控制器 |
|---|---|---|
| 资源绑死 | 所有角色同一组卡 | 资源池：每组单独落卡 |
| 布局切换 | 训推两种布局写在同一份脚本 | worker 组：各用各的布局 |
| 改流程 | 改每个 rank 的代码 | 控制器：只改作业流 |

<aside class="notes" markdown="1">
原文 /rl-programming-model-separating-control-plane-and-data-plane.html#二多控制器每个-rank-都是控制器。
多控制器是预训练的写法：torchrun 每卡一个进程，跑同一份脚本，靠 rank 分工、集合通信交换数据。DeepSpeed-Chat 在每个 rank 上建 `DeepSpeedRLHFEngine`（actor、ref、critic、reward），用 Hybrid Engine 每步把 actor 在 ZeRO-3 训练布局与推理布局之间切换。多控制器没有退出：TRL v1.21.0 的 `GRPOTrainer` 仍是这种写法，适合单机、只训 actor 的场景。大规模 RL 框架（verl、OpenRLHF、NeMo RL、SkyRL、slime、AReaL）都是单控制器管作业流、组内保留 SPMD。
</aside>

<!-- v -->

### 四个阶段里，样本和权重各走哪条路

![四个阶段里样本和权重各走哪条路](/img/in-post/rl-programming-model-separating-control-plane-and-data-plane-four-paths.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /rl-programming-model-separating-control-plane-and-data-plane.html#1-四个阶段。
从左到右看样本那条线：先在 rank 之间集合通信，再经过 driver，然后只剩键或引用经过 driver，最后推理服务自己往缓冲里写。权重从单控制器起就在 worker 组之间直连。
</aside>

<!-- v -->

### 编程模型：单控制器与 worker 组

**控制器只写算法，换形态只改 worker 组到资源池的映射**

| 层 | 是什么 | 只有它要改的时候 |
|---|---|---|
| 控制器 | driver 进程，`_step_once` 写一步的作业流 | 换算法（PPO → GRPO） |
| worker 组 | `RayWorkerGroup`，组内 SPMD | 换并行配置 |
| 资源池 | `RayResourcePool`（Ray placement group） | 换形态（共置 / 分离） |

代价两个：数据经过控制器、每次调用是一个同步点

<aside class="notes" markdown="1">
原文 /rl-programming-model-separating-control-plane-and-data-plane.html#三单控制器控制集中到-driver。
HybridFlow：多控制器（每个 GPU 进程跑同一份 SPMD 代码、靠 rank 判断角色）在 RL 里每加一个角色、换一种算法都要重写 rank 逻辑；单控制器把作业流放在 driver 里，每个作业的分布式计算留在各自的 worker 组里。对组的一次调用由 `@register(dispatch_mode=...)` 展开：`ONE_TO_ALL` 广播、`make_nd_compute_dataproto_dispatch_fn(mesh_name)` 按 device mesh 的数据并行切再收回；只在 rank 0 执行用 `execute_mode=Execute.RANK_ZERO`。共置是训练进程（actor、ref 加一个推理引擎的句柄）与推理引擎进程在同一张卡上轮流用显存；分离是给 rollout 单开一个池。两个代价怎样拆掉，后面的样本通路细讲：TransferQueue 让调用里只传键与标签，server 模式让生成常驻。
</aside>

<!-- v -->

### 一次组调用怎样变成一组卡上的计算

![一次组调用怎样切、发、算、收](/img/in-post/rl-programming-model-separating-control-plane-and-data-plane-group-call.svg){: style="max-height: 460px"}

按 DP 切；同一个 TP 组拿同样的行；每个 DP 组只收一份

<aside class="notes" markdown="1">
原文 /rl-programming-model-separating-control-plane-and-data-plane.html#2-一次组调用怎样展开。
driver 只写一行调用，不知道组里有几张卡。切法由 worker 方法上的 `@register(dispatch_mode=...)` 声明。
</aside>

<!-- v -->

### 换形态：只改 worker 组落在哪个资源池

![同一份 driver 代码，worker 组落到卡上的两种方式](/img/in-post/rl-programming-model-separating-control-plane-and-data-plane-resource-pools.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /rl-programming-model-separating-control-plane-and-data-plane.html#3-资源池共置和分离的差别只在这里。
共置是训练进程和推理引擎进程落在同一个池，在同一张卡上轮流用显存；分离是给 rollout 单开一个池。控制器里的算法不动。
</aside>

<!-- v -->

### 对照 Spark：Driver / Executor 与单控制器 / worker 组

**分层一样；执行进程有状态、一次调用要全组在场**

| 对应项 | Spark | HybridFlow（verl） |
|---|---|---|
| 一次调度的单位 | task，互不等待 | 组调用，组内集合通信（类似 barrier 模式） |
| 执行进程里放着什么 | 缓存的分区，可按血缘重算 | 权重、优化器状态，只能从 checkpoint 恢复 |
| 失败了怎么办 | 单个 task 重试 | 整组重启 |
| 数据回不回控制进程 | 只有 `collect()` 才回 | 阶段 ② 每次调用都回 |

<aside class="notes" markdown="1">
原文 /rl-programming-model-separating-control-plane-and-data-plane.html#三单控制器控制集中到-driver。
相同的是分层：控制集中在一个进程，执行分散在一组进程，资源向下一层要（cluster manager ↔ Ray placement group）。不同有三处：一次组调用相当于 Spark 2.4 的 barrier 执行模式，组内 rank 必须同时在场；worker 组常驻权重和优化器状态，不能像 Executor 那样动态增减；阶段 ② 的单控制器相当于每步对整批样本 `collect()` 再切回去，「样本离开 driver」就是改成 driver 只拿键或引用。
</aside>

<!-- v -->

### 主流框架走到了哪一步

**控制大多集中到 driver；样本、生成离开的进度不同**

|  | 样本 | 生成 |
|---|---|---|
| OpenRLHF、NeMo RL、SkyRL | 默认经过控制器 | 默认同步，异步可选 |
| verl v0.10.0 | TransferQueue，只传键 | server 模式；两种异步模式 |
| slime、Miles | 只传引用 | 默认同步，异步可选 |
| AReaL v2.1.2 | 只传 `RTensor` | 默认异步 |
| prime-rl v0.13.0 | 留在环境 worker，trainer 自取 | 默认异步 |

<aside class="notes" markdown="1">
原文 /rl-programming-model-separating-control-plane-and-data-plane.html#六主流框架走到了哪一步。
权重各家都在 worker 组之间直连。verl 的时间线：v0.5.0 引入 AgentLoop 与 server 化的异步 rollout，v0.7.0 起 rollout 默认 server 模式，v0.8.0 引入带 TransferQueue 的 sync trainer（发布说明原话 "decouple control flow and data flow in the single controller"），v0.9.0 把 V1 trainer 设为默认，v0.10.0 起只剩它。AReaL：v0.5.0 从 SPMD 改为单控制器，v0.5.1 加入 `RTensor`。NVIDIA：NeMo-Aligner（多控制器 actor + PyTriton 服务）停止维护，改用 Ray 上的单控制器 NeMo RL。slime 一步只有 `generate`、`train`、`update_weights` 三次调用，控制器最薄；Miles 是它的分支。prime-rl 没有总指挥：orchestrator 和 trainer 是两个独立的循环，不用 Ray。
</aside>

---

## 03 · 样本通路：调用里只传键

**样本张量不随调用走：调用里只传键与标签，按 GRPO 组取样**

| 对象 | 住在哪 | 控制器怎么接触它 |
|---|---|---|
| 样本张量 | 存储单元（TransferQueue） | 调用里不带，只读回结果列 |
| 键与标签 `KVBatchMeta` | driver | 调用的参数和返回值 |
| 组状态 | 元数据服务 | `ReplayBuffer` 每轮来读 |

<aside class="notes" markdown="1">
原文 /rl-sample-path-transferqueue-and-replay-buffer.html。
这一篇处理单控制器的两个代价。数据经过控制器：样本以键值存在 TransferQueue，调用里只传 `KVBatchMeta`（键与标签），键是 `{uid}_{session_id}_{index}`；`ReplayBuffer` 以 GRPO 组为单位取样，组状态 pending → running → finished / failure。driver 只读回结果列，用来改名、算优势和指标；模型输入由 worker 自己取。每次调用是一个同步点：rollout 做成 server 模式，driver 提交即返回、等待挪到 ReplayBuffer.sample，agent loop 经 Ray actor 调用请求推理服务，推理引擎常驻，样本完成一条进一条，这是异步形态的前提；三种 trainer 模式共用同一条样本通路。
8B 推理场景：8192 条 × 8K token，每条 token id 64 KB（int64）；同步 ① 字节少（几百 MB 到几 GB），但它是控制流的同步点——两道同步的墙里的第一道。
</aside>

<!-- v -->

### 一条样本：各个进程先后填上的列

![两条回答、每条 3 个 token：轨迹、分数、几份 logprob、优势逐列填上数](/img/in-post/rl-sample-path-two-responses.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /rl-sample-path-transferqueue-and-replay-buffer.html 二.1。同一个 prompt 的两条回答，token 级的列在 mask 为 1 的位置上才有意义；分数和优势按组算。
</aside>

<!-- v -->

### 样本随调用走与 TransferQueue：一步经过 driver 的字节

**字节只少四成多，变化在模型输入不经过 driver、生成不必整批收回**

| | 样本随调用走 | verl（TransferQueue） |
|---|---|---|
| 调用里带什么 | 整批 `TensorDict` | `KVBatchMeta`（键与标签） |
| 一步经过 driver | 约 14 GB | 约 8 GB，只有结果列 |
| 走哪条路 | Ray 对象存储 | ZMQ 直连存储单元 |
| 生成 | 整批写完才返回 | 完成一条写一条 |

<aside class="notes" markdown="1">
原文 /rl-sample-path-transferqueue-and-replay-buffer.html#三样本存在哪transferqueue。
8B 推理场景估算：样本随调用走时，生成收回整批约 3.1 GB，old logprob、ref、更新三次调用各发出整批约 3 GB 起，再收回结果列；用 TransferQueue 时 driver 只读回、写回 logprob、mask、优势等结果列。存储单元一步的样本写入时约 3.3 GB、步末约 5.0 GB，默认不限条数。
</aside>

<!-- v -->

### 一步里谁读写哪一列

![TransferQueue 键 × 列表在一步里的读写：两条回答 u2_0_0、u2_1_0，各阶段写入的列与被覆盖、删除的格子](/img/in-post/rl-sample-path-transferqueue-and-replay-buffer-columns-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /rl-sample-path-transferqueue-and-replay-buffer.html 三.5，原文里这张图可以逐步播放。一个组 2 条回答 u2_0_0、u2_1_0，prompt 2 个 token、回答 3 个 token。rollout 时 AgentLoopWorker 写轨迹列和 rm_scores；取样返回只含两个键的 KVBatchMeta；阶段 4 hybrid worker 写 log_probs、entropy（[2+3]），driver 截回答段 [3] 写 old_log_probs、改写 entropy；阶段 5 ref 的结果覆盖 log_probs，driver 写 ref_log_prob；阶段 7 driver 读 7 列，用同组两条的 rm_scores 写 advantages、returns；阶段 9 update_actor 只读；指标阶段读回结果列；步末 kv_clear 删掉两个键。
</aside>

<!-- v -->

### 一个组从提交到被取走

![sync 模式下两个 GRPO 组从提交到被取走：prompt 键的状态、轨迹键的写入与删除、ReplayBuffer 的两次轮询](/img/in-post/rl-sample-path-transferqueue-and-replay-buffer-group-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /rl-sample-path-transferqueue-and-replay-buffer.html 五.2，原文里这张图可以逐步播放。sync 模式，B = 2 个组 u1、u2，G = 4，global_steps = 5。driver 写两个 pending 的 prompt 键；_run_prompt 改成 running；session 结束一个写一个轨迹键；u1 先 finished，轮询（每 2 秒）时终态组 1 个 < 2，继续等；u2 finished 后下一次轮询按 global_steps 从旧到新取 u1、u2，删掉两个 prompt 键，返回含 8 个轨迹键的 KVBatchMeta；on_sample_end 调 sleep_replicas；步末 kv_clear 删掉 8 个轨迹键。
</aside>

<!-- v -->

### 一条 prompt 在 server 模式下的一程

![一条 prompt 在 server 模式下的一程：driver 提交即返回，G 个 session 各自请求推理服务、各自写进 TransferQueue](/img/in-post/rl-sample-path-one-prompt-server-mode.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /rl-sample-path-transferqueue-and-replay-buffer.html#四样本怎样一条一条写进来server-模式。
① driver 写 pending；② 派出任务，调用立即返回；③ AgentLoopWorkerTQ 写 running，起 G 个 session；④ 每个 session 结束写一个轨迹键；⑤ G 个都结束写 finished（有一个出错写 failure）；⑥ ReplayBuffer.sample 每 2 秒读标签，读到 finished 取走。请求是对 vLLMHttpServer 的 Ray actor 调用，不走 HTTP。
</aside>

<!-- v -->

### 一批键怎样分给各个训练 rank

![8 条样本按长度重排后切给两个 rank，两边的 token 数相等](/img/in-post/rl-sample-path-keys-to-ranks.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /rl-sample-path-transferqueue-and-replay-buffer.html 五.3。长度 13、11、9、8、5、3、5、6：按到达顺序对半切是 41 对 19，重排后 30 对 30。driver 只重排、切分键，张量由各个 rank 自己去取。
</aside>

---

## 04 · 权重同步：从训练分片到推理分片

**「谁持有完整模型」比链路快慢重要——分片直写和增量同步都不需要**

| Megatron TP4 / PP8 / EP32 → vLLM TP8 / DP4 / EP32，671B FP8 | 时间 |
|---|---|
| 默认的路：全模型收齐到 rank 0 再发 | 30–80 s（理论下界 13 s） |
| 235B、bf16：经 rank 0 vs 分片直写（`sharded_nixl`） | 21.7 s vs **6.35 s** |
| 235B、fp32：全量 vs delta | 246–266 s vs **11–15 s（21×）** |
| 全量线上字节 | verl 的 FSDP / VeOmni 默认 fp32 发 4N（32B 131 GB，14–18 s）；Megatron bf16 2N |
| 每步变化的参数 | dense 1–3%、MoE 0.02–0.05% |

<aside class="notes" markdown="1">
原文 /weight-sync-from-training-shards-to-inference-shards.html。
结论原文：同步 = **布局 + 传输**两半，中间是 HF 名字的 `(name, tensor)` 流；「**谁持有完整模型**」比链路快慢重要；**分片直写和增量同步让没有人持有完整模型**。verl v0.10.0 里 FP8 的推理副本这两种都用不了，只能走全量。两组 235B 数据的训练后端、精度和机器都不同，不能互相比。
</aside>

<!-- v -->


### 两类参数，两条路

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
flowchart LR
    A["<b>注意力 / dense</b><br/>TP = 4 切分"] --> AG["跨 PP 广播<br/>TP 组内 all-gather<br/>→ 拆 QKV"]
    E["<b>路由专家</b><br/>每 EP rank 每层 8 个完整专家"] --> M2["跨 PP 广播<br/>EP 组内 all-gather<br/>→ 改编号"]
    AG & M2 --> Q["bf16 → FP8<br/>rank 0 分桶传输"]
    Q --> V["<b>vLLM TP = 8、DP = 4、EP = 32</b><br/>取自己的 TP 切片<br/>专家从 8 个 PP stage 收齐全部层"]
```

专家占 95% 以上的参数，单个专家本来就完整，默认的路却照样收齐；直写（`sharded_nixl`）才用上这一点

<aside class="notes" markdown="1">
注意力一侧必须有人 gather 出完整张量才能拆交错的 QKV；专家一侧本可以由每个训练 EP rank 直接发给需要的推理 rank，但全量路径仍在 EP 组内收齐，推理侧是 FP8 时只能走这条；推理侧没有 PP，一张卡要全部层，所以它的专家散在 8 个 PP stage 上。
</aside>

<!-- v -->

### 要点

- 默认的桶 2048 MB、峰值 2 个桶，总时间 ≈ 桶数 × 最慢的一步 + 首尾
- LoRA 只传 adapter：8B、rank 64 约 340 MB
- 换权重时引擎要停；失败就停着，版本号只在成功后推进
- rollout 池空转 = $$T_{sync} / (kT_{mb} + T_{sync})$$

<!-- v -->


### QKV 是交错的：按顺序切不报错，内容是错的

![同样 8 行权重在 Megatron、HF、vLLM 里的顺序](/img/in-post/weight-sync-qkv-interleave.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /weight-sync-from-training-shards-to-inference-shards.html 二.2。2 个 query group，每组 2 行 q、1 行 k、1 行 v。先还原出组这一维再拆；TP = 2 时一个 rank 拿一组，HF 的 q_proj 横跨两个 rank，所以要先收齐。
</aside>

<!-- v -->

### 一个参数的三种样子

![同一个权重参数的三种样子：FSDP2 的行分片、完整张量、vLLM 的列分片](/img/in-post/weight-sync-one-param-three-forms.svg){: style="max-height: 400px"}

<!-- v -->

### 一个桶里装着什么

![2048 MiB 的桶：Qwen3-32B 第 0 层七个矩阵加第 1 层的 q 与 k，以及随桶发出的 bucket_meta](/img/in-post/weight-sync-bucket-layout.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /weight-sync-from-training-shards-to-inference-shards.html 四.2。桶里只有裸字节，接收侧靠 bucket_meta 的 offset、shape、dtype 切出每个张量。装到 2040 MiB 时下一个是 20 MiB 的 v，放不下，就发走。
</aside>

<!-- v -->

### 双缓冲：填、传、装轮流用两块缓冲

![NCCL 引擎的双缓冲：发送侧 A / B、接收侧 X / Y 上填、传、装轮换，传首尾相接](/img/in-post/weight-sync-from-training-shards-to-inference-shards-double-buffer-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /weight-sync-from-training-shards-to-inference-shards.html 四.2，原文里这张图可以逐步播放。5 个桶，填 2 格、传 3 格、装 2 格：b0 填满（t = 2）后 synchronize、发起广播、交换缓冲，b1 填进 B；之后每个桶填满都要先等上一次广播完成才发起，所以传 b0–b4 从 t = 2 到 17 首尾相接，整次到 t = 19。接收侧收完一桶先 synchronize 再交出张量、交换缓冲，装 b(k) 与收 b(k+1) 重叠。真实每桶 2048 MB，32B 按 verl 默认的 fp32 是 131 GB、62 个桶。
</aside>

<!-- v -->

### 不收齐：每个训练 rank 直接写

![sharded_nixl：2 个训练 rank 各写两段，2 个推理 TP rank 各收两段](/img/in-post/weight-sync-sharded-nixl-slices.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /weight-sync-from-training-shards-to-inference-shards.html 五.1。两边的切法都写成在完整张量里占哪些字节，求交集得到写入计划。235B 从 21.7 秒降到 6.35 秒，瓶颈转到推理侧装桶。
</aside>

<!-- v -->

### 1T 级模型几秒换完权重：公开结果

**去掉单点之后都是几秒；机器与口径不同，不能互相比**

| 来源 | 规模 | 原来 | 之后 |
|---|---|---|---|
| Perplexity fabric-lib | Kimi-K2，256 → 128 张 GPU（FP8） | 未给 | **1.3 s** |
| Prime Intellect | GLM-5.2，8 → 4 节点 | 86.1 s | **3.9 s** |
| SGLang P2P | Kimi-K2 FP8，32 + 32 节点 | 53.3 s | **7.2 s** |
| vLLM RDT | Kimi K2 bf16，32 + 16 节点 | 未给 | **7.53 s** |

<aside class="notes" markdown="1">
原文 /weight-sync-from-training-shards-to-inference-shards.html 五.5。fabric-lib 直接发给 FP8 推理侧，说明 verl v0.10.0 不支持只是还没有实现。传得够快之后，瓶颈转到让所有推理实例一致地暂停。
</aside>

<!-- v -->

### FP8 块量化：scale 是权重的一部分

![4 × 4 的权重按 2 × 2 分四块，每块除以自己的 scale](/img/in-post/weight-sync-fp8-block-scale.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /weight-sync-from-training-shards-to-inference-shards.html 六.1。e4m3 最大 448，scale = 块内最大绝对值 ÷ 448。漏传 scale 不报错，输出全是噪声。真实的块是 128 × 128，scale 约占万分之二。
</aside>

<!-- v -->

### 增量同步：比较、gather、NaN 掩码覆盖

![delta_sharded 一次增量同步：两个 rank 按整数位比较出 2、7、10，稀疏 gather 成一个 DeltaFlush，推理侧校验后用 NaN 掩码张量只覆盖三个位置](/img/in-post/weight-sync-from-training-shards-to-inference-shards-delta-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /weight-sync-from-training-shards-to-inference-shards.html 七.2，原文里这张图可以逐步播放。参数 [4, 3]，两个 rank 各持两行，offset 0 与 6：按整数位比较得 lidx [2] 与 [1, 4]，随即用本步分片刷新快照，加 offset 得 2 与 7、10；counts [1] 与 [2]，补齐到 2 个再 gather 到 rank 0，拼成 positions [2, 7, 10]（12 字节）、values [b2, b7, b10]（6 字节）加 checksum；NCCL 广播后推理侧先校验 checksum，再建 12 个元素的 NaN 掩码张量，torch.where 只改写 2、7、10。
</aside>

<!-- v -->


### 常见误区

- 「权重同步慢是网络带宽不够」——大部分与网络无关；「增量省的是传输字节」——0.5B 上也快 1.3 倍，省的是全量 all-gather 与 rank 0 物化

---

## 05 · 负载画像：FLOP、字节、秒三本账

**FLOP 训练占一半、时间上生成占四分之三；全步 MFU 13%**

| 账 | 8B 推理场景，64 张 H100 |
|---|---|
| FLOP | 每 token 约 $$12N_a$$，一步 6.8 EFLOP；训练 50.5%、生成 15.9% |
| 字节 | 全部序列的 KV 9.33 TB，集群显存 5.1 TB；每实例并发 92 条，分 1.4 波 |
| 秒 | 生成 602 s（长尾 196 s）+ 前向 72 s + 训练 136 s = 810 s |
| 全步 MFU | 13%（对话场景 29%） |

<aside class="notes" markdown="1">
原文 /rl-step-ledger-flops-bytes-seconds.html。「放到卡上」的第一篇：后面每个形态决定都要用这三本账。decode 每步把整块 HBM 读一遍，步长 ≈ 36 ms，8B 推理场景 decode MFU 4%；生成 74%、训练 17%、前向 9%。配套脚本 rl_ledger.py 是全系列唯一的脚本。
</aside>

<!-- v -->

### 吞吐段与长尾段

**并发从 92 降到几条，每步仍读一遍权重：602 s 里 196 s 在等最长的回答**

![1 个实例、4 个并发槽生成 10 条回答：吞吐段与长尾段](/img/in-post/rl-step-ledger-flops-bytes-seconds-tail-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /rl-step-ledger-flops-bytes-seconds.html 四、秒的账 §2，原文里这张图可以逐步播放。缩小示意：4 个槽、10 条回答平均 4 最长 16，完成一条补一条；吞吐段 8 步（在飞 4→3→2），长尾段 12 步只剩一条。真实规模 64 实例 × 92 并发：吞吐 11398 步 × 35.56 ms = 405.3 s，长尾 24576 步 × 7.99 ms = 196.4 s。
</aside>

<!-- v -->

### 三个误区

- 「训练 FLOP 占一半，所以瓶颈在训练」——decode 是 memory-bound、MFU 个位数，时间不按 FLOP 分
- 「加卡就能按比例缩短 rollout」——长尾取决于最长那条序列：64 → 128 卡墙钟只降 35%，长尾 196 s 一秒不少
- 「全步 MFU 越高越好」——PPO 多出的价值模型 FLOP 是「好算的活」，MFU 13.3% → 18.1% 而墙钟 +22%；看墙钟

---

## 06 · 系统形态：等不等长尾，分不分两个池

**分离同步比共置更差；异步 ≈ 共置同步 − 长尾，一个池两个池都一样**

| 64 卡 | 墙钟 | 利用率 |
|---|---|---|
| 共置同步 | 810 s | 13% |
| 分离同步 | **1500 s** | 7% |
| 分离 + 一步流水 | 764 s | 14% |
| 共置异步 | **613 s** | 17.5% |
| 分离异步 | **618 s** | 17.4% |

<aside class="notes" markdown="1">
原文 /rl-system-topologies-colocate-disaggregate-async.html。
两个选择互相独立：等不等最长的回答决定省多少时间，分不分两个池决定并行配置、扩容和要不要跨机同步。**分离同步比共置更差**（两池轮流、任一时刻只有一个池在干活）；**异步 ≈ 共置同步 − 长尾**；共置同步对长尾线性敏感、异步不敏感；rollout : train **按时间配**不按 FLOP，异步 2 : 1。
另一条值得单独说的：off-policy 的账在「让两池重叠」这一步就已经记下了，不是异步才有的代价——一步流水就已经是过期一步。异步做的只是把过期量从固定的 1 步变成可调的 k 步并把它控制住。
</aside>

<!-- v -->


### 要点

- 长尾占比 f 从 10% 到 70%：异步 / 共置 1.07× → 2.55×；verl 实验 1.55–1.62×（35B MoE）、1.92–2.66×（7B、28K 上限，不全来自长尾）
- 配比 $$n_r / n_t = T_{gen}^{(n)} / T_{train}^{(n)}$$；FLOP 上训练是生成的 3 倍、时间上生成是训练的 2 倍——且随回答变长而漂


<!-- v -->

## 06 · separate_async：训练器不等长尾

**只取已完成的组，按提交步从旧到新；长尾跨过权重同步续接。**
{: .concl}

![separate_async 一步里的流式生成、按提交步取样与权重同步](/img/in-post/rl-system-topologies-colocate-disaggregate-async-separate-async-steps.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /rl-system-topologies-colocate-disaggregate-async.html 四.3，原文里这张图可以逐步播放。B = 4、k = parameter_sync_step = 2，每次取 2 个组。第二次取样时已完成 c、d、e，按提交步取 c、d，最早完成的 e 留到下一步；k 次更新后 update_weights(2)：abort → 释放 KV cache → 收发 v2 → finalize → resume。h 一共生成 22 + 7 = 29 个单位，跨 v1、v2（min 1、max 2），训练器一次也没等它。
</aside>

<!-- v -->

## 06 · colocate_async：取够就中断，训练后续接

**同一组卡轮流用：取够 B 个组就 abort + sleep，没生成完的下一步续接。**
{: .concl}

![colocate_async 头两步：取够 B 个组就 abort 与 sleep，训练后续接](/img/in-post/rl-system-topologies-colocate-disaggregate-async-colocate-async-steps.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /rl-system-topologies-colocate-disaggregate-async.html 四.2，原文里这张图可以逐步播放。B = 2、预热 1 批：t = 10 取 a、c，on_sample_end abort 中断 b、d 并 sleep；同一组卡训练 10–20、naive 同步 20–22，resume 后 b、d 用 v1 续接（min 0、max 1）；t = 26 按提交步取 b、d，e 留下。b 生成 10 + 2 = 12 个单位，第 1 步没等它。
</aside>

---

## 07 · 共置：两次显存换手搬多少字节

**切换只占约 3%，更大的一笔是 KV 池变小**

| 32B、8 卡 | 数 |
|---|---|
| 每步换手 | 约 164 GB、至少 9 s（4 s 是进出 train_mode 的往返） |
| 主机内存 | 525 GB，其中锁页 131 GB |
| `gpu_memory_utilization` 0.85 → 0.5 | 8B 生成 610 → **745 s**——KV 池只有半张卡 |
| 边界 | $$16N / n \le 70$$ GB 才能共置 |

<aside class="notes" markdown="1">
原文 /colocated-trainer-and-rollout-engine-memory-handoff.html。
结论原文：让渡有**搬 / 丢 / 不动**三种；`CuMemAllocator` 摘物理页保虚拟地址——CUDA graph 里记的地址、模型对象、块表都仍然有效；**切换只占约 3%，更大的一笔是常驻部分挤掉的 KV 池**。verl 默认训练器参数 fp32：每卡参数 16.4 + 梯度 16.4 + Adam 32.8 GB。
</aside>

<!-- v -->


### CUDA graph 里记着地址：为什么不能直接 free

**还掉物理页、留着虚拟地址，图、模型对象、块表都不用重建**

![CUDA graph 的节点里记着参数的地址：直接释放会失效，只摘物理页仍然有效](/img/in-post/colocated-graph-node-address.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /colocated-trainer-and-rollout-engine-memory-handoff.html 三.1、三.2。录制 CUDA graph 时，每个节点把参数和 KV 的地址写死在里面。直接 free 再分配，新地址和图里记的不一样。sleep mode 用 CUDA 虚拟内存 API：物理页摘下还给驱动，虚拟地址保留，唤醒时把新的物理页挂回原地址。
</aside>

<!-- v -->

### 一张卡上的显存：六个阶段

![32B、8 卡共置：一张卡在一步各阶段的显存占用](/img/in-post/colocated-trainer-rollout-memory-per-phase.svg){: style="max-height: 470px"}

update_actor 贴着 80 GB；生成时空着三十多 GB——KV 池被 0.5 定死

<aside class="notes" markdown="1">
fp32 参数、梯度各 16.4 GB，Adam 状态 32.8 GB 只在 update_actor 期间上卡，所以 32B/8 卡必须开 optimizer_offload。生成那一列的空白就是 gpu_memory_utilization = 0.5 的代价：训练器让出的显存推理引擎用不上。
</aside>

<!-- v -->

### 一步的 14 个动作：物理页摘下又挂回

![一张卡的 HBM 与主机内存在共置一步里的 14 个动作](/img/in-post/colocated-trainer-and-rollout-engine-memory-handoff-step-timeline.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /colocated-trainer-and-rollout-engine-memory-handoff.html 五.2「一步的 14 个动作与先后的理由」，原文里这张图可以逐步播放。
0xA…（bf16 权重 8.2 GB）、0xB…（KV 池 30 GB）的虚拟地址整步不变：sleep(level=2) 摘物理页，wake weights / kv_cache 用原 handle 映射回来。训练器侧全走 PCIe：进出 eval_mode 各 16.4 GB，ref 逐层 16.4 GB，进出 train_mode 各 49.2 GB，同步时 fp32 分片再上卡 16.4 GB，合计 164 GB；update_actor 峰值约 75 GB。
</aside>

<!-- v -->

### `gpu_memory_utilization` 怎么切一张卡

![gpu_memory_utilization 取 0.5 与 0.85 时一张 80 GB 卡的划分（8B、TP = 1）](/img/in-post/colocated-gpu-memory-utilization-split.svg){: style="max-height: 330px"}

<!-- v -->


### 常见误区

- 「sleep 之后 CUDA graph 要重捕获、块表要重建」——只摘物理页，buffer 由 vLLM 恢复；调用方要重写每个参数、重置 prefix cache

---

## 08 · 异步：样本在三处偏离当前策略

**样本在三处偏离当前策略；修正要的是 logprob 的份数**

| 量 | 数 |
|---|---|
| staleness $$s \approx \lfloor(\text{生成用时} + \text{等待}) / T_{int}\rfloor$$（同步间隔） | 长回答 s 更大；阈值默认 8；s ≤ 2–4 配修正无损 |
| 训推不一致（logprob 差） | dense $$10^{-3}$$、FP8 $$10^{-2}$$、MoE 路由翻转单 token > 1 |
| TIS 修正 | $$\min(w, 2)$$ |
| 部分 rollout 重 prefill | 每次同步 ≈ 一步 FLOP 的 4%，4 次约 15% |
| decoupled PPO | 3 份 logprob（推理引擎记的、训练器重算的、当前的） |

<aside class="notes" markdown="1">
原文 /async-rl-staleness-partial-rollout-and-off-policy-correction.html。
结论原文：同步的墙拆掉之后，样本在三处偏离当前策略——**staleness、训推不一致、缓冲淘汰**，三者机制不同；系统要多记每 token 的推理侧 logprob 与生成版本号，修正的系统要求是 **logprob 的份数**。三者怎么在信号上分开，放在 12 的子页。
</aside>

<!-- v -->

### 旧样本为什么还能用：重要性采样

![用旧策略的 10 次采样估计新策略的平均奖励](/img/in-post/async-rl-importance-sampling.svg){: style="max-height: 420px"}

每个样本乘「新概率 / 旧概率」；权重越散，有效样本越少

<aside class="notes" markdown="1">
原文 /async-rl-staleness-partial-rollout-and-off-policy-correction.html 二。旧策略采多了的样本权重小于 1，采少了的大于 1。整条序列的权重是逐 token 权重的连乘，很快失控，所以修正多在 token 级，过期要有上限。
</aside>

<!-- v -->


### staleness 与回答长度

![staleness 与回答长度：不做部分 rollout 与做部分 rollout](/img/in-post/async-rl-staleness-and-partial-rollout.svg){: style="max-height: 420px"}

越长越晚完成、跨越的同步越多；部分 rollout 让一条回答分段由 v0–v3 生成，每段先重 prefill；整条的跨度不变

<aside class="notes" markdown="1">
8B 推理场景，T_int ≈ 150 s：2K s = 0、8K s = 1、32K s = 4；阈值 2 + drop 只丢 32K。部分 rollout 的代价是重 prefill（每次同步约一步 FLOP 的 4%）和分段的 π_old。
</aside>

<!-- v -->

### drop 与 wait：同一批组怎样推进

![drop 与 wait 下同一批三个组按 global_steps 推进](/img/in-post/async-rl-staleness-partial-rollout-and-off-policy-correction-drop-wait-steps.svg){: style="max-height: 460px"}

drop 第 5 步丢掉跨度 5 的 32K 组；wait 第 2 步就拦住，多等 450 s

<aside class="notes" markdown="1">
原文 /async-rl-staleness-partial-rollout-and-off-policy-correction.html 三、3，原文里这张图可以逐步播放。三个组在 global_steps = 1 提交，2K / 8K / 32K 用时 40 / 150 / 600 s，阈值 2。跨度 = 当前 global_steps − 组提交时的 global_steps + 1。drop 只判完成的组、用 `>`：b 跨度 2 取走，c 第 5 步完成、5 > 2 淘汰并补发。wait 判在飞的组、用 `>=`：第 2 步 c 跨度 2 就阻塞，600 s 完成后 b、c 按标签从旧到新取走、跨度 2；第 5 步从 1050 s 开始，drop 是 600 s。
</aside>

<!-- v -->

### decoupled PPO：GPU 参数与 CPU 快照交替

![decoupled PPO 下 GPU 参数与 CPU 快照在三个 mini-batch 里的交替](/img/in-post/async-rl-staleness-partial-rollout-and-off-policy-correction-cpu-snapshot-steps.svg){: style="max-height: 460px"}

每个 mini-batch 都切回 θ0 算 old_log_prob，π_prox 整步不变

<aside class="notes" markdown="1">
原文 /async-rl-staleness-partial-rollout-and-off-policy-correction.html 六、6，原文里这张图可以逐步播放。parameter_sync_step = 3：mb0 save(0) 存 θ0、直接算、更新得 θ1；mb1 save(1)、restore(0)、算、restore(1)、clear(1)、更新得 θ2；mb2 同样；步末 update_weights 同步 θ3。快照只存参数分片、不含优化器状态：32B、fp32 参数合计约 131 GB，8 卡每卡约 16 GB；mb1 起每个 mini-batch 一次 D2H、两次 H2D，按 PCIe 25 GB/s 单向约 2 s。例子 token：0.20 / 0.30 / 0.33，权重 1.5、比值 1.1。
</aside>

<!-- v -->

### 三份 logprob 与三种比值

![一条跨版本轨迹上每个 token 带的三份 logprob，与三种比值各用哪两列](/img/in-post/async-rl-per-token-logprob-columns.svg){: style="max-height: 440px"}

<!-- v -->

### 五种做法，verl 默认是第二种

| 做法 | verl 的开关 | 过期修了吗 |
|---|---|---|
| 一、不重算 | `bypass_mode: true` | 修了，但占掉裁剪区间 |
| 二、重算，不乘权重 | 默认 | **没修，也不报错** |
| 三、decoupled PPO | `rollout_is: token` | 修了 |
| 四、加 TIS | `rollout_is_threshold: 2` | 修了，极端权重截断 |
| 五、再加 MIS | `rollout_rs: token_k1` | 修了，极端 token 屏蔽 |

切到异步时，要自己打开 `rollout_is`

<aside class="notes" markdown="1">
原文 /async-rl-staleness-partial-rollout-and-off-policy-correction.html 六、2 与 六、5。同步形态下默认值没有问题，两份旧策略是同一个版本。另一条路是让训练器和推理引擎逐位一致（vLLM 2026-11 的博客，1.5B 落后 8 个版本 48.53%，同步 48.91%），权重里只剩过期这一项；大模型还没有长跑。
</aside>

<!-- v -->


### 常见误区

- 「drop 掉过期样本是中性随机丢弃」——staleness 与回答长度正相关，drop 系统性地丢长回答；用 wait 或放宽阈值

---

## 09 · Agentic rollout：等环境时，卡反而更不够

**等环境时 KV 留不住，下一轮从头算**

| 32 卡，目标 30 分钟 | 数 |
|---|---|
| 同时在跑 | 约 1800 条，每卡 56 条；其中 14 条在生成 |
| decode | ≈ 1880 s，每卡 530 token/s——光这一项就超过 30 分钟 |
| prefill | 160 s（KV 命中）—— **1600 s**（默认配置接近全重算） |
| 要多少卡 | 36–62 张，看命中率 |
| 训练侧 | 12.8 EFLOP，八成 token 来自环境 |

<aside class="notes" markdown="1">
原文 /agentic-rollout-what-changes-on-the-gpu-side.html。
例子：8B、32 张 H100 做 rollout，500 任务 × G = 8 × 20 轮，每轮生成 400 token（约 10 s）、环境 30 s、返回 1600 token。容易以为四分之三时间在等环境、GPU 应该很闲；实际等的是轨迹，不是卡，卡去算别的轨迹，在跑的轨迹变多，KV 池放不下。等环境多久不改变同时在生成的条数，只改变挂着多少条、要留多少 KV。
</aside>

<!-- v -->

### 一条轨迹在 ToolAgentLoop 里怎样长出来

![ToolAgentLoop 跑一条两轮轨迹：状态机与 prompt_ids、response_mask、response_logprobs 一起增长](/img/in-post/agentic-rollout-what-changes-on-the-gpu-side-tool-agent-loop-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /agentic-rollout-what-changes-on-the-gpu-side.html 二、1，原文里这张图可以逐步播放。缩小示意：prompt 4 个 token，第 1 轮生成 3 个（含 tool_call），工具输出 = turn_separator 1 个 + 3 个，第 2 轮生成 2 个后结束；真实规模 prompt 约 2K、每轮生成约 400、工具输出约 1600、20 轮。PENDING → GENERATING → PROCESSING_TOOLS → GENERATING → TERMINATED；response_mask = 1,1,1,0,0,0,0,1,1，环境 token 的 logprob 补 0.0；第 1 轮负载均衡器选在飞请求最少的实例并记下 request_id，第 2 轮回到同一实例；收尾按 len(response_mask) = 9 切出 4 个 prompt_ids、9 个 response_ids，num_turns = 1 + 2 + 1 = 4，extra_fields 只记 min / max_global_steps。源码 verl v0.10.0 tool_agent_loop.py、router.py。
</aside>

<!-- v -->

### token 连续性：只编码新增的

![把已生成的 token 解码后再编码，会得到另一串 id](/img/in-post/agentic-rollout-retokenize-boundary.svg){: style="max-height: 420px"}

旧的 token 直接拼 id，不解码再编码；否则训练用的序列和采样时不同

<aside class="notes" markdown="1">
原文 /agentic-rollout-what-changes-on-the-gpu-side.html 二、2。用 Qwen3 的分词器实跑的例子：采样得到 9207、198 两个 token，解码成文字再编码会合并成 16707 一个。verl 的 Continuous Token 只编码新增的消息，轮边界按模型家族补。
</aside>

<!-- v -->

### KV 逐出：差一格，全不中

![LRU 逐出：池子差一格，命中从全中变成全不中](/img/in-post/agentic-rollout-lru-eviction.svg){: style="max-height: 440px"}

每卡 56 条要 147 GB，池子 50 GB：命中率接近零，不是三分之一

<aside class="notes" markdown="1">
原文 /agentic-rollout-what-changes-on-the-gpu-side.html 三、2 与 三、3。LRU 总是先扔下一个要回来的。做完同一步要的卡·秒：每卡 56 条 109 K；降到 20 条，命中率上来了但 decode 变慢，151 K；56 条加 KV 卸载 65 K。所以主要出路是把 KV 卸载到主机内存。粘性路由是命中的前提。
</aside>

<!-- v -->

### prefill 打断 decode：拆到两组卡

![prefill 与 decode 混在一起，和拆到两组卡](/img/in-post/agentic-rollout-pd-disaggregation.svg){: style="max-height: 420px"}

命中率越高越不需要拆；先留住 KV，再考虑 PD 分离

<aside class="notes" markdown="1">
原文 /agentic-rollout-what-changes-on-the-gpu-side.html 三、6。verl v0.10.0 支持单机内多 P 多 D。命中率低时 prefill 卡要得多，命中率上来后 P 只要很少几张。
</aside>

<!-- v -->

### 常见误区

- 「四分之三的时间在等环境，GPU 应该很闲」——等的是轨迹，不是卡
- 「开了前缀缓存，多轮 prefill 就是线性的」——命中要 KV 块还在显存；等环境的 30 秒里被逐出

---

## 10 · 沙箱与环境服务：几千个环境怎样建、怎样管

**沙箱的边界就是 reward 的边界**

| 一步，500 任务 × 8 条 × 20 轮 | 数 |
|---|---|
| 执行 | 8 万次，667–1300 CPU·h |
| 沙箱 | 整条占着 1800 个，两轮之间释放 1300 个 |
| 机器 | 约 45 台 80 核，对 4 台 8 卡 |
| 建一个 | 镜像在本机 4.1 s，要拉镜像 17.4 s |
| 一条轨迹 | 800 s，跨约 5 个权重版本 |

<aside class="notes" markdown="1">
原文 /sandboxes-and-environment-services-building-and-running-thousands.html。
沙箱是第三个池，沙箱数是第三个配比变量。「每轮都跑测试」偏重：换成 5 轮测试 + 15 轮轻操作，执行降到 183 CPU·h、沙箱约 810 个，CPU 可以超卖，先不够的是内存。环境的钱占多少看任务，Amazon 的 Sandman 训练里只有 GPU 的 1.7%–4.0%。建沙箱的时间也来自 Sandman 的实测。大规模案例还有 DeepSeek 的 DSec。
</aside>

<!-- v -->

### 会话表：轨迹、沙箱、推理实例

![会话表：一条轨迹同时粘在一个沙箱和一个推理实例上](/img/in-post/sandboxes-and-environment-services-session-table.svg){: style="max-height: 420px"}

二十轮都要回到同一个沙箱；租约到期没人续，就收回

<aside class="notes" markdown="1">
原文 /sandboxes-and-environment-services-building-and-running-thousands.html 二、3。五个操作：创建、执行、读写文件、快照、销毁。用过的沙箱不还回热池。verl 内置的 ToolAgentLoop 每次工具调用都 create / execute / release，跨轮保留沙箱要自己写 agent loop，或在 execute 里按轨迹找回。
</aside>

<!-- v -->

### 在干净的沙箱里判分

![在一个干净的沙箱里判分，只带过去补丁](/img/in-post/sandboxes-and-environment-services-clean-container-grading.svg){: style="max-height: 420px"}

模型用过的沙箱里，测试文件和运行环境都可能被改过

<aside class="notes" markdown="1">
原文 /sandboxes-and-environment-services-building-and-running-thousands.html 三、2。训练在鼓励模型想办法让测试通过，所以隔离要求高于 CI。只把源码的补丁带到干净的沙箱里跑测试。
</aside>

<!-- v -->

### 网关：现成的 agent 不改代码接进训练

![网关怎样把一串请求拼成训练用的轨迹](/img/in-post/sandboxes-and-environment-services-gateway-rebuild.svg){: style="max-height: 420px"}

请求是上一次的延长就接上；历史被改写，就断成两条

<aside class="notes" markdown="1">
原文 /sandboxes-and-environment-services-building-and-running-thousands.html 四、2。Claude Code、mini-SWE-agent 这类 agent 只会发 messages，网关认出同一条会话、拼回 token 轨迹。
</aside>

<!-- v -->

### 失败先分是谁的错

| 谁的错 | 例子 | 怎么处理 |
|---|---|---|
| 模型 | 测试没过、命令超时、写坏了文件 | 记 0 分，照常训练 |
| 平台 | 沙箱没起来、镜像没拉到、机器掉了 | 作废重跑，单独计数 |

平台的错记成 0 分，等于教错

<aside class="notes" markdown="1">
原文 /sandboxes-and-environment-services-building-and-running-thousands.html 五、1 与 五、2。verl 内置的 loop 把工具抛出的异常都当成输出交给模型，不区分两类，要在自己的工具里处理。有副作用的命令不能盲目重发，要做成幂等。
</aside>

---

## 11 · verl 源码导读：一步在 verl 里走一整圈

**一条样本走一程，一个参数走一程，首尾相接**

| 8 张卡，512 个 prompt × 5 条 | 数 |
|---|---|
| 每张卡的进程 | 一个 hybrid worker，一个 vLLM worker |
| 一次组调用 | 2560 个键切成 8 份，每个 worker 320 个 |
| 一步 | `_step_once` 九个阶段 |
| 一个参数 | 十二步，四类进程，三条链路 |

<aside class="notes" markdown="1">
原文 /verl-source-walkthrough-from-a-grpo-config-to-every-worker.html。
全篇跟同一个例子：Qwen3-4B、8 张卡、GRPO。样本跟题目 a1 的 5 条回答，权重跟第 0 层的 q_proj。共置是同一张卡上两个进程轮流用显存；TransferQueue 是同步与异步统一的解耦点；slime 薄、AReaL 异步优先，三家趋同的四段是必然。
</aside>

<!-- v -->

### 8 张卡上有哪些进程

![8 张卡上的进程：CPU 侧的 Ray actor，每张卡一个 hybrid worker 和一个 vLLM worker](/img/in-post/verl-source-walkthrough-processes.svg){: style="max-height: 450px"}

driver 只发命令；生成走常驻服务；张量走 TransferQueue

<aside class="notes" markdown="1">
原文 /verl-source-walkthrough-from-a-grpo-config-to-every-worker.html 三。每 2 张卡一个推理实例，各有一个 vLLMHttpServer 和一个 EngineCore 进程。vLLM 的进程不向 Ray 申请 GPU，Ray 的账上看不到它。
</aside>

<!-- v -->

### 题目 a1 的五行，逐列填满

![TransferQueue 里 a1 的五行：每个阶段多出一列](/img/in-post/verl-source-walkthrough-tq-rows.svg){: style="max-height: 420px"}

reward 1、0、1、0、0 → 优势 1.095、−0.730、1.095、−0.730、−0.730

<aside class="notes" markdown="1">
原文 /verl-source-walkthrough-from-a-grpo-config-to-every-worker.html 五。均值 0.4，标准差 0.548。a1 的 5 条被分到 5 个 worker 上，所以优势要由 driver 先算好。
</aside>

<!-- v -->

### `q_proj` 走一圈

![q_proj 从 8 个训练分片到推理分片，形状在每一步怎样变](/img/in-post/verl-source-walkthrough-qproj-journey.svg){: style="max-height: 450px"}

8 份收齐成一整个，再按推理侧的 TP 切开

<aside class="notes" markdown="1">
原文 /verl-source-walkthrough-from-a-grpo-config-to-every-worker.html 六。训练侧每个 rank [512, 2560]，all-gather 成 [4096, 2560]，推理侧再切成 TP = 2。取一个参数才聚合一个参数。
</aside>

---

## 12 · 配置推导：从模型与卡数到一组参数

**每一步的输出，是下一步的输入**

| 要定的 | 32B / 128 卡 | 671B / 512 卡 |
|---|---|---|
| 形态与配比 | 异步，80 : 48 | 352 : 160 放不下 → 256 : 256 |
| 训练侧 | FSDP2，每卡 11 GB | TP 4 × PP 8 × DP 8，每卡 49 GB |
| 推理侧 | TP 2，每实例 58 条 | TP 8 × DP 4，每组 567 条 |
| 同步 | 15 s，每 2 个 mini-batch 一次 | 30–80 s，每 4 个一次 |
| 一步 / 全步 MFU | 1170 s / 20% | 530 s / 12% |

<aside class="notes" markdown="1">
原文 /rl-configuration-from-model-and-gpu-count-to-parameters.html。
六步：账 → 形态与配比 → 训练侧 → 推理侧 → 同步 → 异步参数。两个算例都是估算。第四章末尾有一份能抄的 YAML，每一项注明来自第几步。
</aside>

<!-- v -->

### 推理侧为什么是 TP = 2

![32B 模型用 TP = 1 与 TP = 2 时，每张卡的显存分给权重和 KV 池各多少](/img/in-post/rl-configuration-tp1-tp2-kv.svg){: style="max-height: 400px"}

权重占得越少，KV 池越大，同时写的回答越多

<aside class="notes" markdown="1">
原文 /rl-configuration-from-model-and-gpu-count-to-parameters.html 三、2。每条在飞的回答平均占 1.3 GB。TP = 1 每卡 4 条，TP = 2 每卡 29 条，差 7 倍。
</aside>

<!-- v -->

### 128 张卡：80 + 48

![128 张卡切成 80 张推理和 48 张训练，一步的墙钟从 1500 秒降到 1170 秒](/img/in-post/rl-configuration-split-80-48.svg){: style="max-height: 400px"}

分卡之后，每一侧用自己的卡数重算，一步是较慢的那个

<aside class="notes" markdown="1">
原文 /rl-configuration-from-model-and-gpu-count-to-parameters.html 四、2。最常见的算错是把总时间按分到的卡的比例缩短：650 × 3/5 = 390 秒。卡变少，时间只会变长。
</aside>

<!-- v -->

### 按时间配出来的卡数，显存放不下

![四种分法下每张训练卡的状态大小，对照 80 GB 的卡和 70 GB 的经验线](/img/in-post/rl-configuration-671b-train-memory.svg){: style="max-height: 420px"}

专家能均摊，其余参数在 8 个 DP 副本里各存一份

<aside class="notes" markdown="1">
原文 /rl-configuration-from-model-and-gpu-count-to-parameters.html 五、3。只看均摊 160 张卡是 67 GB，好像放得下；加上复制的 14 GB 是 79 GB。先用 256 : 256 起跑，量出激活峰值再试 288 : 224。共置加异步没有这个约束，也值得作候选，DeepSeek-V4.1 用的就是它。
</aside>

<!-- v -->

### 全步 MFU：从 100% 到 13%

![8B 共置同步场景的全步 MFU 瀑布：从 100% 逐项扣到 13.2%](/img/in-post/rl-configuration-mfu-waterfall.svg){: style="max-height: 400px"}

先砍长尾，再提并发，最后才是训练的 MFU

<aside class="notes" markdown="1">
原文 /rl-configuration-from-model-and-gpu-count-to-parameters.html 七。分母是全部 GPU。跟自己的预期值比，不跟别人比。跑起来以后给生成、训练、同步三段计时，每次只改最慢的一段；Nebius 2026-11 用这个办法在 8 个作业上把单步加快 1.42–4.93 倍，厂商自测，对照的是没调过的默认配置。
</aside>

---

## 13 · 可观测与排障：发现、定位、恢复

**reward 变平台，四种原因在曲线上长得一样**

| 先看什么 | 出事时的样子 | 原因 |
|---|---|---|
| 按源的 reward | 某个源掉到 0 | 沙箱池或验证服务挂了 |
| 每实例的版本 | 有一个落后 | 权重同步漏了 |
| 训推的概率差 | 突然跳高 | 训推不一致 |
| staleness | 超过上限的一半 | 样本变旧了 |

<aside class="notes" markdown="1">
原文 /rl-observability-and-troubleshooting-detect-locate-recover.html。
排查的一般顺序是数据 → 版本 → 异步 → 实现，前三步看面板，第四步才登机器。四项都正常只说明不在这四类里，不等于系统没有问题。
</aside>

<!-- v -->

### 三样事后补不上

![一条样本要带的字段：三样只在产生的那一刻存在，各支撑一种诊断](/img/in-post/rl-observability-sample-fields.svg){: style="max-height: 400px"}

「开训前采什么」首先是样本里要有哪几列

<aside class="notes" markdown="1">
原文 /rl-observability-and-troubleshooting-detect-locate-recover.html 二、2。生成时的权重版本、采样时的 logprob、数据源标签。计时器、显存、沙箱数忘了采，补上再看趋势就行。另一个误区是「reward 为 0 就是环境出错」：0 是合法的 reward，服务应返回错误码，reward 按源分组监控。
</aside>

<!-- v -->

### 四个信号：正常与出事

![四个信号在正常时与出事时的曲线](/img/in-post/rl-observability-four-signals.svg){: style="max-height: 480px"}

最便宜的先看

<aside class="notes" markdown="1">
原文 /rl-observability-and-troubleshooting-detect-locate-recover.html 四、1。版本要和它应该到的版本比，不是和正在更新的训练器比。
</aside>

<!-- v -->

### 同步换成异步，reward 变缓：三种原因

**三者在 reward 曲线上不可分——要事前记录三组信号**

| 嫌疑 | 看哪组信号 |
|---|---|
| staleness | staleness 分布、clipfrac、被 drop 的长度 |
| 训推不一致 | `rollout_probs_diff`（同步形态下就开着作基线） |
| 缓冲淘汰 | 各类淘汰计数、被训练样本长度 vs 生成长度 |

<aside class="notes" markdown="1">
异步之后 reward 斜率变缓，staleness、训推不一致、缓冲淘汰三个原因在 reward 曲线上看不出差别，在事前记录的信号上才分得开。十分钟决策树的顺序：reward 按源 → 每实例版本 → `rollout_probs_diff` → staleness + 长度 + 同步耗时，都正常就交给算法。机制见 /async-rl-staleness-partial-rollout-and-off-policy-correction.html。
</aside>

<!-- v -->

### 卡住时：找出是谁没到

- 集合通信要求每个 rank 都到场，少一个，其余的一直等，GPU 利用率还显示 100%
- PyTorch 的 Flight Recorder 默认记着每个 rank 最近 2000 次调用
- 超时后收齐所有 rank 的文件，`torchfrtrace` 逐条对账，第一处对不上的就是答案
- 它不记 verl `nccl` 同步后端的广播，那里要靠 `py-spy`

<aside class="notes" markdown="1">
原文 /rl-observability-and-troubleshooting-detect-locate-recover.html 三、1。十四类故障分三组：卡住或变慢、OOM、reward 异常。每组进程要用自己的文件名前缀（TORCH_FR_DUMP_TEMP_FILE），否则训练和推理的 rank 0 会互相覆盖。verl 的 nccl 后端走 Ray 的 collective 加 CuPy，不经过 PyTorch。
</aside>

<!-- v -->

### 从 checkpoint 接着跑

![从第 400 步的 checkpoint 恢复：目录里存了什么，恢复之后各自变成什么](/img/in-post/rl-observability-checkpoint-restore.svg){: style="max-height: 480px"}

写完的样本照用；写了一半的从头重写，所以曲线会偏几步

<aside class="notes" markdown="1">
原文 /rl-observability-and-troubleshooting-detect-locate-recover.html 五。671B 的训练状态 10.7 TB，按 10 GB/s 写一次 18 分钟，必须异步保存。要复现问题，回放同一批轨迹、只比训练侧；两次完整训练的曲线对不齐。
</aside>

<!-- v -->

### 开训前的五项检查

1. 权重同步校验：参数名、字节数，第 0 步逐个参数比
2. 训推一致性基线：同步形态跑几步，存档
3. 确定性回归：回放同一批轨迹，比训练侧
4. 恢复演练：杀实例、杀训练 rank、从 checkpoint 起
5. 告警演练：造出两种故障，看告警多久到

前一项通过，后一项的结论才可信

<aside class="notes" markdown="1">
原文 /rl-observability-and-troubleshooting-detect-locate-recover.html 七。同步日志里的「成功」只说明字节传完了，不说明名字映射覆盖了全部参数。
</aside>

<!-- v -->

---

## 每个对象活多久：只有四档

| 寿命 | 住着什么 |
|---|---|
| 整个作业 | 训练状态、两份权重副本、参考模型、KV 池、常驻的 CUDA Graph 与 NCCL 缓冲、主机内存里的副本 |
| 一波 rollout | 在飞请求与它们的 KV |
| 一步 | 回答 token、三到四份 logprob、样本 batch |
| 一次同步之内 | 完整张量、bucket、量化 scale、IPC handle |

**跨档的只有三个：在飞轨迹、缓冲里的样本、上一版快照——正好是 checkpoint 要多存的三样。**

<aside class="notes" markdown="1">
全系列对象总表见系列总结第三章。另外三条读法：「在哪一侧」只有五个取值（训练侧、推理侧、CPU 内存、CPU 集群、持久存储）；同一个模型的权重在系统里同时存在四到五份（训练分片、推理副本、参考模型、offload 的那份，开 decoupled 或增量同步时还有上一版快照）；每步真正在动的只有三行——训练状态换手、新权重覆写推理副本、样本进出缓冲。
</aside>

---

## 几个量的依赖：回答长度决定一切

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 220}}}%%
flowchart TB
    L["回答长度 L̄ 与 Lₘₐₓ<br/>随训练变长"] --> KV["在飞 KV 量"]
    L --> F["长尾占比 f"]
    KV --> C["单实例并发 c"]
    U["gpu_memory_utilization 与常驻"] --> C
    C --> TG["生成吞吐时间"]
    F --> TOPO["形态<br/>sync / colocate_async / separate_async"]
    TG --> R["配比 nᵣ : nₜ"]
    TOPO --> S["staleness 分布"]
    TS["同步时间 Tₛync"] --> K["sync_step k"] --> S
    S --> LP["logprob 份数与修正<br/>2 份 / 3 份 · TIS / MIS"]
```

---

## 常见误区（一）

- 「训练 FLOP 占一半所以瓶颈在训练」——时间上生成占四分之三
- 「加卡按比例缩短 rollout」——长尾一秒不少
- 「全步 MFU 越高越好」——看墙钟
- 「权重同步慢是网络不够」——是谁持有完整模型
- 「增量省的是字节」——省的是 all-gather 与物化
- 「分离比共置省时间」——同步分离更差；价值只在重叠
- 「rollout : train 按 FLOP 配」——按时间配，2 : 1
{: .fragments}

---

## 常见误区（二）

- 「共置的代价是切换的秒数」——是 KV 池只有半张卡
- 「sleep 后要重捕获 CUDA graph」——只摘物理页
- 「异步的代价只是样本过期一点」——三个机制三组信号
- 「drop 过期样本是中性的」——系统性丢长回答
- 「开了前缀缓存多轮 prefill 就线性」——等环境时被逐出
- 「测试没过就给 0 分」——先分是模型的错还是平台的错
{: .fragments}

---

## 各篇要点

| 篇 | 一个数 / 一个公式 |
|---|---|
| 00 | 两个单卡 bundle：全局两卡不等于单机两卡 |
| 01 | 三个作业 + 两次同步；墙 ① 在 t2、墙 ② 在 t3；三份 logprob |
| 02 | 单控制器 + worker 组；随调用走一步约 14 GB 经过 driver |
| 03 | 8192 条 × 8K token；每条 token id 64 KB；调用里只传 `KVBatchMeta` |
| 04 | 671B FP8 30–80 s；235B 直写 21.7 → 6.35 s；delta 21×；bucket 2048 MB |
| 05 | 602 + 72 + 136 = 810 s；MFU 13%；每 token 12N_a |
| 06 | 共置同步 810 / 分离同步 1500 / 共置异步 613 / 分离异步 618 s；配比按时间 2 : 1 |
| 07 | 换手 164 GB、9 s、< 3%；0.5 → 745 s；16N/n ≤ 70 GB |
| 08 | $$s \approx \lfloor(\text{gen} + \text{wait})/T_{int}\rfloor$$；TIS min(w, 2)；3 份 logprob |
| 09 | 每卡 56 条在跑、530 token/s；prefill 160 vs 1600 s；36–62 张卡 |
| 10 | 8 万次执行；1300–1800 沙箱；判分换干净沙箱；平台的错不记 0 分 |
| 11 | 十二步、四类进程、三条链路；TransferQueue |
| 12 | 32B：80 : 48、1170 s、20%；671B：352 : 160 放不下 → 256 : 256；瀑布 100 − 48.0 − 24.2 − 14.5 ≈ 13% |
| 13 | 三样事后补不上；数据 → 版本 → 异步 → 实现；671B checkpoint 10.7 TB、18 分钟 |

---

## 下一步

- **算法侧**：《后训练》的《在线 RL》《推理模型与可验证奖励》《Agentic RL》——这套系统在训的目标函数是什么
- **往下**：《vLLM 源码》——被 sleep / wake 的那个引擎；《大规模训练》——训练侧的那一半；《通信与互联》的《推理侧的通信》——权重同步走的链路
- **往上**：《集群与资源》——沙箱池是第三个资源池
- 原文总纲：`/rl-post-training-infrastructure.html`；通关自测在系列总结
