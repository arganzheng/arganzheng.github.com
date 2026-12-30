---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（02）：RL 框架的编程模型——控制面与数据面怎样分开"
subtitle: "The RL Programming Model: Separating Control Plane and Data Plane"
tags: [RL, verl, vLLM, GRPO, Distributed Training, AI, AI-Infra]
catalog: true
date: 2026-08-02 12:00:00
updated: 2026-12-30
---

> **更新 @2026-12-30**：源码引用以 verl v0.10.0 为准，对照的框架是 slime v0.4.0、Miles v0.2.1、AReaL v2.1.2、SkyRL v0.5.0、prime-rl v0.13.0、OpenRLHF v0.12.0、NeMo RL v0.8.0、TRL v1.21.0，都发布于本文日期之后。verl 从这一版起只有一个 trainer（`verl/trainer/ppo/v1/`），`trainer.use_v1` 不再起作用。

[《一步 RL 的结构》](/rl-step-anatomy-from-one-prompt-to-two-syncs.html)讲的作业流与实现无关：一步是生成、打分、训练三个作业加两次同步，换哪个框架都一样。写成程序时，还有两件事要定：

- **控制面**：谁决定下一步做什么；
- **数据面**：样本和权重这些张量走哪条路。

最直接的写法是照搬预训练：每张卡一个进程，都跑同一份脚本。大规模 RL 框架没有停在这里，几年里把控制和数据一步步拆开，拆到最后，样本不再由指挥的进程转手，生成也不再等它发令。本篇讲每一步为什么要拆、怎么拆、还剩什么问题。

> **这一步写成程序时，控制和数据各放在哪些进程里？[^q0] 单控制器把一次调用怎样变成几十张卡上的计算？[^q1] 主流框架为什么要把控制和数据分开，各自走到了哪一步？[^q2]**

## 一、总览

本篇按**问题推着做法往前走**组织：每一种写法解决上一种的问题，又留下新的代价，由下一章拆掉。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从每个 rank 都是控制器，到控制集中，再把样本和生成从 driver 上拿掉
flowchart TB
    C2["<b>多控制器（第二章）</b><br/>• 每个 rank 跑同一份脚本<br/>• 放进 RL 的三处问题"]
    C3["<b>单控制器（第三章）</b><br/>• driver、worker 组、资源池三层<br/>• 一次组调用怎样切、发、收<br/>• 留下两个代价"]
    subgraph G["两个代价怎样拆掉（第四、五章）"]
        direction TB
        C4["<b>样本离开 driver（第四章）</b><br/>调用里只传键或引用"]
        C5["<b>生成离开逐步驱动（第五章）</b><br/>推理服务常驻，样本进缓冲"]
        C4 -->|"第一个代价拆掉，还剩同步点"| C5
    end
    C6["<b>主流框架走到哪一步（第六章）</b><br/>• 控制、样本、权重、生成四列对照<br/>• 调用切多细"]
    C2 -->|"把控制集中到一个进程"| C3
    C3 -->|"数据经过 driver"| C4
    C5 -->|"四个阶段齐了，对照各框架"| C6
    classDef a fill:#e3f2fd,stroke:#1565c0;
    classDef b fill:#fff8e1,stroke:#f9a825;
    classDef d fill:#f5f5f5,stroke:#616161;
    class C2,C3 a;
    class C4,C5 b;
    class C6 d;
```

**说明**：

- **多控制器**：预训练的写法，每个 rank 既指挥自己也干活（[第二章](#二多控制器每个-rank-都是控制器)）。
- **单控制器**：控制集中到一个 driver 进程，计算留在 worker 组里（[第三章](#三单控制器控制集中到-driver)）。
- **样本离开 driver**：调用里只传键或引用，张量走另一条路（[第四章](#四样本离开-driver)）。
- **生成离开逐步驱动**：推理引擎做成常驻服务，driver 不再逐批等它（[第五章](#五生成离开逐步驱动)）。
- **框架对照**：九个框架各在哪个阶段（[第六章](#六主流框架走到了哪一步)）。

### 1. 四个阶段

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300, "rankSpacing": 40}}}%%
%% 图：编程模型的四个阶段：控制面与数据面逐步分离
flowchart TB
    S1["<b>① 多控制器</b><br/>• 控制：每个 rank 各跑一份作业流<br/>• 样本：rank 之间集合通信<br/>• 权重：同一进程里换布局<br/>• DeepSpeed-Chat、TRL"]
    S2["<b>② 单控制器</b><br/>• 控制：集中到 driver<br/>• 样本：随调用经过 driver<br/>• 权重：worker 组之间直连<br/>• OpenRLHF、NeMo RL（默认配置）"]
    S3["<b>③ 样本离开 driver</b><br/>• 调用里只传键或引用<br/>• 张量留在产生它的进程<br/>• verl、slime、AReaL"]
    S4["<b>④ 生成离开逐步驱动</b><br/>• 推理服务常驻，样本进缓冲<br/>• driver 只管版本与取样<br/>• verl 异步模式、AReaL、slime 全异步"]
    S1 -- "三处问题" --> S2
    S2 -- "代价一：数据经过 driver" --> S3
    S3 -- "代价二：每次调用是同步点" --> S4
```

**说明**：

- 每个框里写的是：控制在哪，样本、权重各走哪条路，以及处在这一阶段的代表框架。
- 箭头上是推动这一步的问题：①→② 的三处问题在第二章，后面两个代价在第三章末。

同样四个阶段，画出样本（橙色）和权重（蓝色）各走哪条路：

![四个阶段里样本和权重各走哪条路](/img/in-post/rl-programming-model-separating-control-plane-and-data-plane-four-paths.svg)

**说明**：

- **橙色的样本**：① 在 rank 之间收发；② 每次都绕到 driver 上再下来；③ 走 driver 之外的存储；④ 同样走存储，只是完成一条进一条。
- **蓝色的权重**：从 ② 起就在两个组之间直连。每步要发 $$4N$$ 字节，8B 模型按 fp32 是 32 GB，绕到 driver 上再发一遍代价太大。
- **灰色虚线**：driver 发出的调用。从 ③ 起，调用里没有大块张量；verl 的 driver 还会另外读回几列来算优势和指标（[第四章](#四样本离开-driver)）。

### 2. 本文的章节安排

| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | 多控制器：每个 rank 都是控制器 | 预训练的写法是什么样，放进 RL 有哪三处问题 |
| 三 | 单控制器：控制集中到 driver | 三层怎样分工；一次组调用怎样展开；留下哪两个代价 |
| 四 | 样本离开 driver | 三种不经过 driver 的做法差在哪 |
| 五 | 生成离开逐步驱动 | 每次调用一个同步点怎样拆掉 |
| 六 | 主流框架走到了哪一步 | 九个框架的控制、样本、权重、生成 |
| 七 | 小结 | 要点、源码位置 |
| 八 | 自测 | — |

Table: 本文的章节安排

verl 的论文（HybridFlow）把作业流这张图叫数据流（dataflow）：节点是一段模型计算，边是数据依赖。本系列叫它作业流，因为除了数据怎么流，还要讲三个作业按什么顺序跑、谁等谁。

## 二、多控制器：每个 rank 都是控制器

### 1. 预训练的写法

预训练用的是**多控制器**（multi-controller，也叫 SPMD，单程序多数据）写法：`torchrun` 在每张卡上起一个进程，每个进程跑同一份脚本，靠自己的编号（rank）判断负责哪一片，进程之间用集合通信交换数据。没有哪个进程指挥别人，每个 rank 既是控制面也是数据面。

把 RL 的一步照这个写法搬过来，大致是这样（示意代码，只留骨架）：

```python title="多控制器：每张卡的进程都从头跑到尾"
rank = dist.get_rank()
engine = RLHFEngine()                            # actor、ref、critic、reward 的分片都在本进程

for prompts in my_share_of(prompt_loader, rank):
    engine.actor.to_inference_layout()           # 全组一起换布局
    answers = engine.actor.generate(prompts)
    engine.actor.to_training_layout()            # 再换回来

    rewards = engine.reward(answers)
    old = engine.actor.log_prob(answers)
    ref = engine.ref.log_prob(answers)
    engine.train(answers, rewards, old, ref)     # 梯度在 rank 之间合并

    if rank == 0:
        log_metrics()                            # 只该做一次的事，要自己判断 rank
```

四张卡上，每个进程里装着这些东西：

![多控制器写一步 RL：四个进程各装着什么](/img/in-post/rl-programming-model-separating-control-plane-and-data-plane-multi-controller.svg)

**说明**：

- 四个进程一模一样，区别只在拿到第几片。
- actor 要两种布局：训练时按 ZeRO-3 一类的方式切，生成时按推理的 TP 切。每步换过去、再换回来，全靠进程之间的集合通信。

DeepSpeed-Chat（2023）就是这样写的。第三阶段（`training/step3_rlhf_finetuning/main.py`）在每个 rank 上建一个 `DeepSpeedRLHFEngine`，四个模型都在里面。`DeepSpeedPPOTrainer.generate_experience` 先让 actor 生成，再让另外三个模型前向，然后同一批进程接着训练 actor 和 critic；换布局由 Hybrid Engine（`enable_hybrid_engine`）完成。

### 2. 放进 RL 的三处问题

| 问题 | 多控制器下是什么样 |
|---|---|
| 资源绑死 | 所有角色在同一组进程里，用同样的卡。不能给生成单开一组卡，也不能按负载给生成和训练分不同的卡数 |
| 布局切换写进同一份代码 | 两种布局之间搬权重的集合通信和算法写在同一份脚本里，换一个训练或推理后端就要重写 |
| 改流程要改每个 rank 的代码 | 加一个角色（critic、奖励模型、蒸馏 teacher）或换一种算法，改的是每个 rank 都跑的那份带 rank 判断的代码；样本也靠集合通信在 rank 之间收发 |

Table: 多控制器写一步 RL 的三处问题

### 3. 什么时候它仍然最简单

单机几张卡、只训练 actor 一个模型时，这三处都不成问题：不用分卡，角色只有一个。这种写法没有中心进程，启动也最简单。

TRL v1.21.0 的 `GRPOTrainer` 仍是这样：经 accelerate 每卡一个进程，默认 `vllm_mode="colocate"`，vLLM 就在训练进程里。改成 `"server"` 模式时，rank 0 用 `gather_object` 收齐各 rank 的 prompt，请求独立的 vLLM server，再用 `broadcast_object_list` 把结果发回各 rank（`trl/generation/vllm_generation.py`）。

## 三、单控制器：控制集中到 driver

### 1. 三层：控制器、worker 组、资源池

HybridFlow（Sheng 等 2024，verl 的论文）把一步拆成两层：

- **作业流写在一个单控制器里**（single-controller）：一个 driver 进程，持有「先生成、再打分、再算优势、再更新」；
- **每个作业的分布式计算留在各自的 worker 组里**：组内仍是多控制器，跑 FSDP / Megatron 或推理引擎。

论文名里的 hybrid 指的就是这两种控制方式的组合：控制流集中，计算分布。再加上一层**资源池**，决定每个 worker 组落在哪些卡上，就是三层：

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

driver 里的代码变成这样（示意代码，对应阶段 ② 最直接的写法）：

```python title="单控制器：只有 driver 跑这段"
for prompts in prompt_loader:
    answers = rollout_wg.generate(prompts)            # 一次组调用，等全组返回
    rewards = verify(answers)

    old = actor_wg.compute_log_prob(answers)
    ref = ref_wg.compute_log_prob(answers)
    adv = normalize_in_group(rewards)                 # 小计算，就在 driver 上做

    actor_wg.update_actor(answers, old, ref, adv)
    update_weights(actor_wg, rollout_wg)              # 两个组之间直连
```

和第二章的代码对比：没有 `rank` 判断，没有换布局，也看不出每组有几张卡、怎么切。上一章的三处问题各落到一层：

| 问题 | 在哪一层解决 |
|---|---|
| 资源绑死 | 资源池：每个 worker 组落在哪些卡上单独决定 |
| 布局切换 | worker 组：每组用自己的并行布局，两组之间只在同步权重时换布局，见[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html) |
| 改流程 | 控制器：加角色、换算法只改 driver 里的作业流，worker 组不动 |

Table: 多控制器的三处问题在混合写法里由哪一层解决

> [!NOTE] NVIDIA 的两代框架跨过了这一步
>
> NeMo-Aligner（v0.7.0）的 PPO 是一个 actor 作业，每个 rank 跑同一份 `train_gpt_ppo_actor.py`，critic 与奖励模型作为 PyTriton 服务供它调用。2025 年 5 月起它不再维护，README 推荐改用以 Ray 为调度骨架的 NeMo RL，后者的设计文档写作 "single-process head controller"。

### 2. 一次组调用怎样展开

driver 里的一行 `actor_wg.compute_log_prob(batch)`，要变成一组进程上的计算。用 8 行样本看一遍：2 道题、每题 4 条回答，第 0 题就是上一篇手算的那道「1+1=」。actor 组有 4 张卡，DP = 2（数据分两份），TP = 2（每份由两张卡各持一半权重一起算）：

![一次组调用怎样切、发、算、收](/img/in-post/rl-programming-model-separating-control-plane-and-data-plane-group-call.svg)

**说明**：

1. **切**：按 DP 切成两份，第 0–3 行和第 4–7 行。
2. **发**：同一个 TP 组的两个 rank 拿**同样的** 4 行。它们各持一半权重，缺一个都算不出结果。
3. **算**：组内按 SPMD 执行，rank 之间做集合通信。
4. **收**：TP 组两个 rank 的结果相同，每个 DP 组只收一份。
5. **拼**：按 DP 顺序拼回 8 行。橙色的第 0 行又回到第 0 个位置，值是 −0.51。

driver 不知道组里有几张卡、什么并行，它只交出 8 行、收回 8 行。换成 DP = 4、TP = 1，driver 的代码一个字不用改。

verl 里，worker 的方法用 `@register(dispatch_mode=...)` 声明自己要哪种切法：

| 分发方式 | 怎么发 | 用在哪 |
|---|---|---|
| `make_nd_compute_dataproto_dispatch_fn(mesh_name="actor")` | 就是上图：按 actor 的 device mesh 切给各 DP 组，再每组收一份 | 算 logprob、更新 |
| `ONE_TO_ALL` | 同一份参数广播给全组 | 更新权重 |
| 另加 `execute_mode=Execute.RANK_ZERO` | 只在 rank 0 上执行 | 只需做一次的事 |

Table: verl 的分发方式

### 3. 资源池：共置和分离的差别只在这里

**资源池**（`RayResourcePool`，底下是 Ray placement group）决定 worker 组落在哪些 GPU 上。同一份 driver 代码，可以有两种落法：

![同一份 driver 代码，worker 组落到卡上的两种方式](/img/in-post/rl-programming-model-separating-control-plane-and-data-plane-resource-pools.svg)

**说明**：

- **共置**：几个 worker 组映射到同一个池。每张卡上有两个进程：一个是训练侧的 worker，里面是 FSDP 的 actor 和 ref；另一个是 vLLM 引擎。双方轮流占这张卡的显存，怎么换手见[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)。
- **分离**：给 rollout 单开一个池。图里 6 : 2 只是示意，8B 推理场景的 64 张卡怎么分，在[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)里算。

### 4. 对应到 verl 的类

- **控制器**：入口 `verl/trainer/main_ppo.py` 起一个 Ray actor `TaskRunnerV1` 当 driver，按 `trainer.v1.trainer_mode` 选出 `PPOTrainer` 的一个子类，主循环在 `PPOTrainer.fit()`。每一步的 `step()` 先用 `prepare_step()` 把一批 prompt 提交给推理服务，再调 `_step_once()`，最后在 `on_step_end` 钩子里做权重同步 `update_weights`。
- **worker 组**（`RayWorkerGroup`）：一组 Ray actor，每个 actor 是一个 GPU 进程。
- **资源池**（`RayResourcePool`）：同一个池里还有价值模型时，`create_colocated_worker_cls` 把它的 worker 合进同一组进程。

`_step_once()` 只有十来行，三种 trainer 模式共用这一份，权重同步的时机才随模式不同：

| 顺序 | 做什么 | 何时有 |
|---|---|---|
| `replay_buffer.sample` | 取一批生成完的样本 | 总有 |
| `reward` | 打分 | 没有独立奖励 worker 时 |
| `_balance_batch` | 按长度重排，让各 DP 组的活差不多 | 总有 |
| `old_log_prob` | 旧策略前向 | 总有 |
| `ref_log_prob`、`values` | 参考模型、价值模型前向 | 视配置 |
| `advantage` | 在 driver 上算优势 | 总有 |
| `update_critic` | 更新价值模型 | 视配置 |
| `update_actor` | 更新策略 | 总有 |

Table: `PPOTrainer._step_once()` 的一步

各个角色默认在哪个组、哪个池：

| 角色 | 做什么 | 默认组 | 共置 / 分离 |
|---|---|---|---|
| ActorRolloutRef | actor 训练 + rollout 引擎 + ref | 同一个 hybrid worker | 共置：actor、ref 在 worker 进程里，推理引擎在同卡的另一个进程（`sync`、`colocate_async`） |
| Actor | 只训练 actor；有 ref 时 ref 是单独的 RefPolicy 角色 | 训练池 | separate_async 的默认：训练卡上不建推理副本 |
| Critic | 价值模型（PPO） | 独立 worker 组 | 与 actor 同池 |
| RewardModel | 奖励模型（若有） | 独立池或共置 | separate_async 下必须独立池 |
| Rollout（standalone） | 分离形态的推理实例 | 独立池，rollout.nnodes 指定 | 分离 / 异步 |

Table: verl 的角色与默认所在的组

hybrid worker 进程里是 actor 和 ref 模型，外加一个指向推理引擎的句柄；推理引擎自己在同卡的另一个进程里。分离形态的生成交给独立池上的 standalone rollout 实例，通过 checkpoint engine 跨机接收权重，这是[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)的内容。

> [!NOTE] Spark 经验参照：Driver / Executor 与单控制器 / worker 组
>
> 上面三层图的分工和 Spark 很像：Driver 持有作业流程，一组 Executor 进程干活，Executor 从 cluster manager 要来。下图两边的框放在相同位置，差别在执行进程里常驻什么、数据回不回控制进程。
>
> ```mermaid
> %%{init: {"flowchart": {"wrappingWidth": 220, "nodeSpacing": 18}}}%%
> %% 图：Spark 与 HybridFlow 的运行视图：都是一个控制进程加一组执行进程，差在执行进程里放着什么、数据回不回控制进程
> flowchart LR
>     subgraph SP["Spark"]
>         direction TB
>         SD["<b>Driver</b><br/>• main() + SparkContext<br/>• 作业 → stage → task"]
>         subgraph SG["Executor（cluster manager 分配：YARN / Kubernetes）"]
>             direction LR
>             SE1["<b>Executor 1</b><br/>• 几个 task 槽<br/>• 缓存的分区"]
>             SE2["<b>Executor 2</b><br/>• 几个 task 槽<br/>• 缓存的分区"]
>             SE1 <-- "shuffle" --> SE2
>         end
>         SD -- "task" --> SG
>         SG -. "只有 collect() 回到 Driver" .-> SD
>     end
>     subgraph VE["HybridFlow（verl）"]
>         direction TB
>         VD["<b>driver</b><br/>• _step_once 里的作业流<br/>• 每步一串组调用"]
>         subgraph VG["worker 组（资源池分配：Ray placement group）"]
>             direction LR
>             VA["<b>actor 组</b><br/>• rank 0…n，组内集合通信<br/>• 常驻权重、优化器状态"]
>             VR["<b>rollout 组</b><br/>• vLLM 实例<br/>• 常驻权重、KV cache"]
>             VA -- "权重" --> VR
>         end
>         VD -- "组调用" --> VG
>         VG -. "阶段 ②：每次调用的样本都回到 driver" .-> VD
>     end
>     SP ~~~ VE
> ```
>
> | 对应项 | Spark | HybridFlow（verl） |
> |---|---|---|
> | 控制进程 | Driver：`main()` 与 SparkContext，把作业切成 stage，再切成 task | driver：`_step_once` 里的作业流，每步发一串组调用 |
> | 执行进程 | Executor（JVM），有几个 task 槽，跑完一个 task 接下一个 | worker 组里的 Ray actor，一张 GPU 一个进程，整次训练常驻 |
> | 资源由谁分配 | cluster manager（Standalone / YARN / Kubernetes） | Ray placement group（`RayResourcePool`） |
> | 一次调度的单位 | task：一个分区上的一段计算，task 之间互不等待 | 一次组调用：组内每个 rank 一起执行，中间有集合通信 |
> | 大块数据走哪 | Executor 之间 shuffle，不经过 Driver；只有 `collect()` 把结果拉回 Driver | 权重在 worker 组之间直连；阶段 ② 的样本随每次调用进出 driver |
> | 执行进程里放着什么 | 缓存的分区，丢了可以按血缘（lineage）重算 | 模型权重、优化器状态、KV cache，几十 GB，丢了只能从 checkpoint 恢复 |
> | 失败了怎么办 | 单个 task 重试；Executor 丢了，它的 task 换到别的 Executor 上 | 一个 rank 挂了，其余 rank 卡在集合通信上，整组从 checkpoint 重启 |
>
> Table: Spark 与 HybridFlow 的对应项
>
> **说明**：
>
> 1. **相同的是分层**：控制集中在一个进程，执行分散在一组进程，资源向下一层要。加角色、换算法只改 driver 里的作业流，就像在 Spark 里改 `main()`，Executor 不用动。
> 2. **一次组调用对应的不是普通 stage**，而是 Spark 2.4 为分布式训练加的 [barrier 执行模式](# "tip: RDD.barrier()：一个 stage 的 task 全部同时启动，任何一个失败，整个 stage 重跑")：组内的 rank 必须同时在场，少一个整组等着。worker 组的每一次调用都是这种语义。
> 3. **Executor 可以随时加减，worker 组不行**：Spark 的动态分配按排队的 task 增减 Executor，因为 Executor 里的东西丢了能重算。worker 组的进程里常驻着权重和优化器状态，组的大小和并行布局是一起定下来的，改卡数等于重新切分片。
> 4. **数据面差在样本回不回控制进程**：阶段 ② 的单控制器，相当于每一步都对整批样本 `collect()` 一次再切回去，在 Spark 里这是要避免的写法。第四章的「样本离开 driver」就是往 Spark 的做法靠：driver 只拿键或引用，数据留在产生它的进程里。

### 5. 留下的两个代价

控制集中之后，样本还跟着调用走：每次调用把整批样本切给各 rank，返回值收回 driver 再拼起来。上面 8 行的例子换成 8192 行，生成、旧策略前向、参考前向、更新各调一次，样本就在 driver 上进出几遍。按 8B 推理场景估算，一步约 14 GB 经过 driver。

| 代价 | 从哪来 | 由哪一步拆掉 |
|---|---|---|
| 数据经过 driver | 参数由 driver 切分后发给各 rank，返回值收回 driver 再拼起来 | 第四章：样本离开 driver |
| 每次调用是一个同步点 | driver 发出一次调用，要等全组返回才发下一次；生成要等最长的那条回答 | 第五章：生成离开逐步驱动 |

Table: 单控制器的两个代价，以及由哪一步拆掉

第二个代价要分清：等最长的回答，是同步执行本身带来的，多控制器也要等。单控制器的问题在于，这个等待落在 driver 的一次阻塞调用上，它等着的时候什么都不能做。

OpenRLHF v0.12.0 和 NeMo RL v0.8.0 的默认配置停在这一阶段：前者把各组前向的结果 `ray.get` 回控制器，后者在控制器上切好数据再逐份 `ray.put`。NeMo RL 的设计文档写明，数据要么经过单控制器，要么走控制器建立的通信（NCCL 集合通信、多进程队列）。

## 四、样本离开 driver

拆掉第一个代价的做法是：样本存在 driver 之外，调用里只传键或引用，用的一方自己去取。各家的差别在传的是什么、张量存在哪：

| 框架 | 调用里传什么 | 张量在哪 |
|---|---|---|
| verl | `KVBatchMeta`：键与标签 | TransferQueue 的存储单元，读写走 ZMQ |
| slime | `ObjectRef` | `RolloutManager` 按数据并行切好后 `ray.put` 进 Ray 对象存储；v0.4.0 可用 `--rollout-data-transport straw` 改放共享文件系统 |
| AReaL | `RTensor`：分片的元数据 | 产生它的 worker 上，用时经 HTTP 取 |

Table: 样本离开 driver 的三种做法

**说明**：

- **传键**（verl）：样本按列存，谁都可以凭键读某几列、再写回新的一列。old logprob、ref logprob 算完直接加一列，不用把整批样本搬来搬去。
- **传引用**（slime）：一批样本是一个整体，切好之后交给训练侧，训练侧在一次调用里做完全部前向和更新。
- **传分片元数据**（AReaL）：张量留在产生它的进程里，元数据写明哪一片在哪个 worker 上。

> [!NOTE] driver 不是完全不碰张量
>
> verl 的 driver 不再替 worker 转手模型的输入，但仍读回、写回算优势和指标要用的列。8B 推理场景一步约 8 GB，样本随调用走则约 14 GB（都是估算）。这些列随批大小增长，所以它只是不再转手，并没有离开数据。逐个调用的字节账在[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html#三张量不随调用走transferqueue)。

> [!NOTE] 各家是什么时候做到的
>
> - verl v0.8.0 引入带 TransferQueue 的 sync trainer，发布说明写作 "decouple control flow and data flow in the single controller"；v0.9.0 设为默认，v0.10.0 起是唯一的 trainer。
> - slime v0.3.0 已是传 `ObjectRef`。
> - AReaL 先集中控制、紧接着拿掉数据：v0.5.0 从 SPMD 改为单控制器，下一个版本 v0.5.1 就加了 `RTensor`。
> - NeMo RL v0.8.0 带了一条 TransferQueue 通路（`nemo_rl/data_plane/`），`data_plane.enabled` 默认 `false`；打开后同步训练换成 `grpo_train_sync`，样本张量不再经过 driver。

## 五、生成离开逐步驱动

样本离开 driver 之后，driver 仍然一步一步发调用：发出生成，等这一批全部写完，再发下一次。拆掉第二个代价要两步：

1. **推理引擎做成常驻服务**（server 模式）：driver 提交 prompt 就返回，样本完成一条就进一条缓冲，训练从缓冲里按组取。等待从 driver 的一次阻塞调用，挪到了「从缓冲里取够一批」。
2. **取多少、等不等，由取样的规则决定**：同步形态仍然等这一步的样本全到齐，长尾照样要等；异步形态只要缓冲里够一批就训，生成一直在跑，driver 只管权重的版本号和取样。

所以 server 模式本身不消除长尾，它是异步能成立的前提。verl 的三种模式各在哪里等，见[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html#五从一次调用到常驻服务rollout-的-server-模式)；异步带来的样本过期和修正，见[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)。

| 框架 | 生成怎样离开逐步驱动 |
|---|---|
| verl | rollout 默认是 server 模式；`sync`、`colocate_async`、`separate_async` 三种模式共用一份 `PPOTrainer._step_once`，等待在 `ReplayBuffer.sample` |
| AReaL | 默认就是异步：`RolloutController` 不断派发任务，派发时按版本落后量放行 |
| OpenRLHF | `PPOTrainerAsync`：生成与训练是两个 Ray actor（`GenerateSamplesActor`、`TrainingActor`），经 Ray 的 `Queue` 交接 |
| NeMo RL | `async_grpo_train`：轨迹收集器把轨迹放进 replay buffer（`nemo_rl/algorithms/async_utils/`），`max_trajectory_age_steps` 限制能用多旧的轨迹。另有 beta 的 Single Controller（`examples/run_grpo_single_controller.py`），rollout 与训练两个循环同时跑，经 TransferQueue 交接 |
| slime | 仍用 `train.py`，把 `--rollout-function-path` 换成 `slime.rollout.fully_async_rollout.generate_rollout_fully_async`：后台 worker 跨步保持固定数量的在飞生成，driver 每步的 `generate` 只从完成队列里取够 `rollout_batch_size` 组 |

Table: 生成离开逐步驱动的几种做法

> [!NOTE] driver 与 SDN、Kubernetes 的控制面差在哪
>
> 到这一步，driver 接近网络里常说的控制面：只做决定和调度，数据在 worker 之间直接流动。差别在于它仍是命令式、按步推进的。SDN、Kubernetes 的控制面下发一次期望状态，数据面就自己一直跑；RL 的 driver 每一步都要发出训练和权重同步，driver 停了，训练就停了。

> [!NOTE] verl 的 server 模式从哪一版开始
>
> v0.5.0 引入 AgentLoop 与基于 server 的异步 rollout，v0.7.0 起 rollout 默认是 server 模式。

## 六、主流框架走到了哪一步

### 1. 九个框架对照

| 框架 | 控制 | 一步几次调用 | 样本 | 权重 | 生成 |
|---|---|---|---|---|---|
| TRL v1.21.0 | 每个 rank（多控制器） | — | 集合通信：rank 0 收齐再广播 | 同进程或发给 vLLM server | 每步由训练循环发起 |
| OpenRLHF v0.12.0 | 一个 Ray actor | 按段：生成、前向、训练、同步权重 | 经过控制器 | NCCL 发到 vLLM，同卡时走 CUDA IPC | 同步，或 `PPOTrainerAsync` |
| NeMo RL v0.8.0 | driver | 按段 | 默认经过控制器，可选 TransferQueue | worker 组之间直连 | 同步，或 `async_grpo_train` |
| SkyRL v0.5.0 | driver（`RayPPOTrainer`） | 按段 | 经过控制器：切好后 `ray.put` 给各 DP 组 | worker 组之间直连，NCCL 或 CUDA IPC | 同步，或 `FullyAsyncRayPPOTrainer` |
| verl v0.10.0 | driver | 每段一次 | 只传键 | worker 组之间直连 | server 模式；两种异步模式 |
| slime v0.4.0 | driver | 三次：生成、训练、同步权重 | 只传 `ObjectRef` | worker 组之间直连 | 同步，或 `fully_async_rollout` |
| Miles v0.2.1 | driver（slime 的分支） | 三次：生成、训练、同步权重 | 只传引用，存在 Ray 对象存储或 Mooncake | worker 组之间直连 | 同步，`train_async.py`，或 `--fully-async` |
| AReaL v2.1.2 | driver | 每段一次，经 HTTP `/call` | 只传 `RTensor` | worker 组之间直连 | 默认异步 |
| prime-rl v0.13.0 | orchestrator 与 trainer 两个独立的循环，不用 Ray | 不发组调用，两边经 ZMQ 交接 | 留在产生它的环境 worker 里，trainer 各 rank 凭引用自取 | NCCL 广播，可改走文件系统 | 默认异步 |

Table: 主流框架在控制面与数据面分离上走到了哪一步

**说明**：

- **从上往下走得越来越远**：TRL 是阶段 ①；OpenRLHF、NeMo RL（默认配置）、SkyRL 是阶段 ②，样本还经过控制器；verl、slime、Miles、AReaL 到了阶段 ③。
- **生成一侧**，除了 TRL，各家都提供异步的拆法，AReaL 和 prime-rl 默认就是异步。
- **prime-rl 走得最远**：没有一个进程指挥全部。orchestrator 管 rollout、算优势、把一批样本的引用交出去；trainer 是另一组进程，自己循环着取下一批、训练、广播权重。
- **Miles 是 slime 的分支**，由 RadixArk 维护，推理引擎是 SGLang，调用的粒度与 slime 相同。

作业流写在哪个文件里：

| 框架 | 作业流的位置 |
|---|---|
| verl | `PPOTrainer._step_once`（`verl/trainer/ppo/v1/trainer_base.py`） |
| slime、Miles | `train.py` 的主循环 |
| AReaL | `areal/trainer/rl_trainer.py` 的 `PPOTrainer.train` |
| OpenRLHF | `openrlhf/trainer/ppo_trainer.py` 里加了 `@ray.remote` 的 `PPOTrainer` |
| NeMo RL | `nemo_rl/algorithms/grpo.py` 的 `grpo_train` |
| SkyRL | `skyrl/train/trainer.py` 的 `RayPPOTrainer.train` |
| prime-rl | `src/prime_rl/orchestrator/` 与 `src/prime_rl/trainer/rl/train.py` 各一半 |

Table: 各框架的作业流写在哪

权重同步、异步与后端绑定上的实现差别，见[《verl 源码导读》](/verl-source-walkthrough-from-a-grpo-config-to-every-worker.html#十对照slime-与-areal-在哪里分道)的对照一章。

### 2. 调用切多细

同是单控制器，一步发几次调用差别很大：

- **切得粗**：slime 一步的主要调用是 `generate`、`train`、`update_weights` 三次。ref / old logprob、优势、更新都在 Megatron actor 的 `train` 里，ref 靠在同一个模型上换权重来算。控制器最薄，样本也只交接一次；代价是换算法要改 actor。
- **切得细**：verl、AReaL 每段一次调用，换算法改控制器，和第三章说的分层一致。代价是样本要被多次读写，所以更需要 TransferQueue、`RTensor` 这样的数据面。AReaL 的 `TrainController` 只把切好的 batch 发给每个 DP 组的首 rank。

## 七、本文小结

### 1. 要点回顾

- **两件事**：控制面是谁决定下一步，数据面是张量走哪条路。大规模 RL 框架的演进，就是把两者一步步分开。
- **多控制器**：每个 rank 跑同一份脚本，既指挥也干活。放进 RL 有三处问题：资源绑死、布局切换写进同一份代码、改流程要改每个 rank 的代码。单机、只训 actor 时它仍最简单。
- **单控制器**：作业流写在 driver 里，分布式计算留在 worker 组里，资源池决定落在哪些卡上。换算法只改控制器，换并行配置只改 worker 组，换形态只改资源池映射。
- **一次组调用**：按 DP 切，同一个 TP 组拿同样的行，每个 DP 组收一份，按顺序拼回去。driver 不知道组里有几张卡。
- **两个代价**：数据经过 driver，每次调用是一个同步点。前一个靠「调用里只传键或引用」拆掉，后一个靠常驻的推理服务加样本缓冲拆掉。
- **权重**从单控制器起就在 worker 组之间直连，不经过 driver。

### 2. verl 源码位置

| 内容 | 位置 |
|---|---|
| `@register`、分发与收集模式 | `verl/single_controller/base/decorator.py` |
| worker 组的句柄、组方法的绑定 | `verl/single_controller/base/worker_group.py` |
| 资源池、Ray 上的 worker 组、角色合并 | `verl/single_controller/ray/base.py`（`RayResourcePool`、`RayWorkerGroup`、`create_colocated_worker_cls`） |
| 入口与 driver | `verl/trainer/main_ppo.py` 的 `TaskRunnerV1` |
| 主循环 | `verl/trainer/ppo/v1/trainer_base.py` 的 `PPOTrainer.fit` |
| 一步的控制流 | `verl/trainer/ppo/v1/trainer_base.py` 的 `PPOTrainer._step_once` |

Table: 编程模型在 verl v0.10.0 里的位置

**实践建议**：读 `verl/single_controller/` 下的 `base/decorator.py`、`base/worker_group.py`、`ray/base.py`，找出 `update_actor`、`compute_log_prob`、`update_weights` 各用的是哪种分发模式；再对照 `PPOTrainer._step_once`，看控制器一步里对 worker 组发了几次调用。

### 3. 留给下一篇的问题

两次同步里，样本这一次字节数小，却正好撞上单控制器的第一个代价：8192 条回答散在 64 个推理实例上，要交到训练器的各个 rank 手里，中间隔着一个控制器，还要经过两到三次前向，每次往样本上添一列：

> **8B 推理场景的一步里，8192 条回答、6700 万个 token 的样本，从 64 个推理实例到训练器的各个 rank，要经过哪些进程？控制器上流过多少字节？**

这是[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)要回答的。

## 八、自测

1. 单控制器的写法里，换一种 RL 算法（PPO 换成 GRPO）和换一种并行配置（训练器 TP 从 1 改成 2）各改哪一层？

   <details markdown="1"><summary>答案</summary>

   换算法只改控制器里的作业流（哪几步、什么顺序）；换并行配置只改对应 worker 组内部，控制器对组的调用不变。多控制器写法下两者都要改同一份带 rank 判断的 SPMD 代码。

   </details>

2. 共置和分离在编程模型的哪一层有区别？

   <details markdown="1"><summary>答案</summary>

   资源池这一层。共置是几个角色映射到同一个资源池（verl 里训练进程与推理引擎是同一张卡上的两个进程，轮流用显存）；分离是给 rollout 单开一个池。控制器里的算法流程、worker 组内部的分布式计算都不变。

   </details>

3. verl、slime、AReaL、OpenRLHF、NeMo RL 在控制面与数据面分离上各走到了哪一步？

   <details markdown="1"><summary>答案</summary>

   控制都已集中到一个进程（OpenRLHF 是一个 Ray actor，其余是 driver）。样本：verl 只传键（TransferQueue），slime 只传 `ObjectRef`，AReaL 只传 `RTensor`；OpenRLHF 的样本仍经过控制器，NeMo RL 默认也是，可选 TransferQueue。权重都在 worker 组之间直连。生成：verl（server 模式加两种异步模式）、AReaL（默认异步）、OpenRLHF（`PPOTrainerAsync`）、NeMo RL（`async_grpo_train`）、slime（`fully_async_rollout`）都能让生成离开逐步驱动。

   </details>

4. DeepSpeed-Chat 这样的多控制器写法放到 RL 里有哪三处问题？单控制器 + worker 组各在哪一层解决？

   <details markdown="1"><summary>答案</summary>

   资源绑死：所有角色在同一组进程、同样的卡上，不能给生成单开卡。由资源池解决，每个 worker 组落在哪些卡上单独决定。布局切换写进同一份代码：生成和训练的并行布局不同，搬权重的通信和算法混在一份脚本里。由 worker 组解决，每组用自己的布局，只在同步权重时换布局。改流程要改每个 rank 的代码：加角色、换算法都动那份带 rank 判断的 SPMD 代码。由控制器解决，只改 driver 里的作业流。

   </details>

5. actor 组 8 张卡，DP = 4、TP = 2。driver 用一次组调用发 16 行样本算 logprob，每个 rank 拿到几行？一共有几个 rank 把结果交回 driver？

   <details markdown="1"><summary>答案</summary>

   按 DP 切成 4 份，每份 4 行；同一个 TP 组的两个 rank 拿同样的 4 行。每个 DP 组只收一份，所以 4 个 rank 交回结果，拼成 16 行。

   </details>

6. 把推理引擎做成常驻服务之后，同步形态还要等最长的那条回答吗？

   <details markdown="1"><summary>答案</summary>

   要。同步形态规定这一步的样本全到齐才训，等待只是从 driver 的一次阻塞调用挪到了从缓冲取样的地方。只有改成异步，缓冲里够一批就训，才不等长尾。

   </details>

[^q0]: 按演进看分四个阶段。多控制器：每个 rank 跑同一份脚本，既是控制面也是数据面。单控制器（HybridFlow）：作业流集中到 driver，计算在各自的 worker 组里，资源池决定落卡；样本随调用经过 driver，权重在组之间直连。样本离开 driver：调用里只传键或引用。生成离开逐步驱动：推理服务常驻，样本进缓冲，driver 只管版本与取样。详见[第一章第 1 节](#1-四个阶段)。
[^q1]: 切、发、算、收、拼五步：driver 把样本按 DP 切成几份，同一个 TP 组的 rank 拿同样的一份，组内按 SPMD 一起算，每个 DP 组只收一份结果，再按顺序拼回去。driver 不知道组里有几张卡、什么并行。详见[第三章第 2 节](#2-一次组调用怎样展开)。
[^q2]: 控制和数据合在每个 rank 上，资源绑死、布局切换与算法混写、改流程要改每个 rank 的代码；集中到 driver 后又有两个代价：8B 推理场景一步约 14 GB 样本经过 driver，每次调用是一个同步点。TRL 仍是多控制器；OpenRLHF、NeMo RL（默认）、SkyRL 是单控制器，样本经过它；verl、slime、Miles、AReaL 的样本已离开 driver；prime-rl 连统一的 driver 也没有。除 TRL 外都提供异步。详见[第三章第 5 节](#5-留下的两个代价)和[第六章](#六主流框架走到了哪一步)。
