---
layout: post
series: large-scale-training
title: "大规模训练工程（09）：容错与弹性——故障率数学、straggler、SDC 与弹性训练"
subtitle: "Fault Tolerance and Elasticity: Failure Math, Stragglers, SDC and Elastic Training"
tags: [PyTorch, Megatron, torchft, Fault Tolerance, Distributed Training, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：源码换到 PyTorch 2.16.0、Megatron Core 0.21.0、NVRx 0.7.1、torchft 0.3.1、torchtitan 0.5.0。随版本改变的结论：NVRx 0.7.1 不再提供进程内重启，第五章讲作业内重启；NCCL 超时由各 rank 自己写 dump 后 `abort()`。

Llama 3 论文（Dubey et al. 2024，*The Llama 3 Herd of Models*）第 3.3.4 节给了一组很少有训练团队愿意公开的数字：405B 模型在 16K 张 H100 上预训练，54 天的统计窗口里发生了 466 次任务中断，其中 47 次是计划内的（固件升级、数据集切换），**419 次是意外的**；意外中断里约 78% 归因于确认或疑似的硬件问题，GPU 本身（含 HBM3）占 58.7%；有 6 次（1.4%）是 silent data corruption——GPU 算错了但没有任何报错。同一节接着说：他们仍然维持了超过 90% 的有效训练时间，54 天里只有 3 次中断需要显著的人工介入。

419 次除以 54 天，平均每 3.1 小时一次。这个频率下，"故障"不再是异常事件而是训练循环的一部分：一个万卡任务的工程设计必须把"每几小时坏一次"当作已知输入（1024 卡按同样的单卡故障率算，约两天一次），像对待 step 时间和显存一样去算它。[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)算了其中一半——checkpoint 该多久存一次（Young 公式），异步保存什么时候才是必需的。本篇算另一半：**故障发生之后，从"有一张卡坏了"到"训练重新在跑"之间的每一秒去了哪里，哪一段最值得压缩。**

这条时间线有四段：**检测**（多久之后所有 rank 知道出事了）、**重启**（把进程组重新拉起来要多久）、**加载**（读回上一个 checkpoint）、**回退**（从上一个 checkpoint 到故障点之间白算的那段）。四段加起来是一次故障的代价，乘以故障频率就是丢掉的训练时间。每一段都对应一组具体的机制和源码：

- **检测**靠 NCCL watchdog、心跳和 step 时间告警；
- **重启**靠 `torchrun` 的 elastic agent 与 rendezvous，或者 NVRx 的作业内重启（in-job restart，用热备节点顶上坏节点）；
- **加载**是《分布式 checkpoint》的内容；
- **回退**由 checkpoint 间隔决定。

在这四段之外还有三个不能被这条时间线涵盖的问题：卡数变了怎么继续（弹性训练与 torchft 的副本组模型）、一张卡慢了怎么办（straggler）、一张卡算错了怎么发现（SDC）。

本篇要回答总纲提出的核心问题：

> **16K 张卡平均约 3 小时坏一张（1024 卡约两天一次）。每次故障从发现到恢复训练要多久？[^q0] 其中检测、重启、加载 checkpoint、回退重算各占多少？[^q1] 把有效训练时间从 85% 提到 95%，最该缩短的是哪一段？[^q2]**

依照系列惯例，本篇数字的来源是：

- 论文数字注明出处；
- 本篇的时间数字（检测多少秒、重启多少分钟）是**量级估计**，用来演示公式的用法，不是任何一台集群的实测；
- `ledger/availability.py` 的输出是模型计算结果，输入的时长是假设值。

源码以 PyTorch 2.16.0、Megatron Core 0.21.0、NVIDIA Resiliency Extension（下文简称 NVRx）0.7.1、torchft 0.3.1、torchtitan 0.5.0 为准；其中 torchft 0.3.1 官方只测到 PyTorch 2.15。通信原语仍当黑盒，只用语义。

## 一、总览

容错的机制分散在六处——PyTorch 的 NCCL watchdog、torchrun 的 elastic agent、NVRx 的监视进程、torchft 的 Lighthouse、Megatron 的重跑状态机、调度器的节点排除列表——但它们串在同一条线上：故障发生、被某个超时或某次校验发现、被判成哪一类、交给哪条处置路径、最后落到"丢了多少训练时间"这笔账上。本篇按这条线组织。

### 1. 本篇的主线：从一次故障到训练重新在跑

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：故障被发现、判成哪一类、交给三条恢复路径或两类慢与错的处置，最后落到时间账
flowchart TB
    F["<b>故障发生</b><br/>• 卡坏 / 进程崩 / 链路断<br/>• 某个 rank 卡住，或只是变慢<br/>• 某次计算的结果是错的"]
    DET["<b>怎么被发现（第三章）</b><br/>• 进程退出码、dmesg Xid、NCCL 报错<br/>• NCCL watchdog 超时（默认 600 s）<br/>• NVRx 心跳与 section 超时<br/>• 梯度与 loss 校验：NaN、Inf、范数异常"]
    Q1{"判成哪一类？"}
    Q2{"走哪条恢复路径？"}
    subgraph REC["三条恢复路径（第四到六章）"]
        direction TB
        R1["<b>torchrun 重启（第四章）</b><br/>• agent 杀掉本节点全部 worker<br/>• rendezvous 重新集合<br/>• 进程、CUDA、NCCL communicator 全部重建"]
        R2["<b>作业内重启（第五章）</b><br/>• ft_launcher 终止全部 worker，做健康检查<br/>• rendezvous 选节点，热备节点顶上<br/>• 进程仍全部重建，world size 不变"]
        R3["<b>副本组弹性（第六章）</b><br/>• 坏副本退出 quorum<br/>• 其余副本以更小的 DP 度继续<br/>• 回归的副本从邻居拉参数"]
        R1 ~~~ R2 ~~~ R3
    end
    subgraph SLOW["没停，但慢了或算错了（第八、九章）"]
        direction TB
        ST["<b>定位慢的那个 rank（第八章）</b><br/>• 判据：计算时间长、通信等待短<br/>• 每步换 rank → 查数据长度与 PP 布局<br/>• 一直是同一批 rank → 查硬件"]
        SD["<b>重跑比对定责（第九章）</b><br/>• 原地重跑：结果不同 = 瞬时错误<br/>• 换卡重跑：结果不同 = 这张卡持久坏<br/>• 两次都相同 = 不是硬件问题"]
        ST ~~~ SD
    end
    ISO["<b>坏卡隔离与开训前自检（第七章）</b><br/>• 归因到具体的 rank 与节点<br/>• 重启时排除它<br/>• 下次开训前先跑微基准"]
    LD["<b>回到哪个 checkpoint</b><br/>• torchrun 重启与作业内重启：读最近一个 checkpoint<br/>• 副本组弹性：不读 checkpoint，从活着的副本拷参数"]
    ACC["<b>这次故障的代价（第二章）</b><br/>• 检测 + 重启 + 加载 + 平均回退 τ/2<br/>• 乘以故障频率 1/M 就是丢掉的训练时间<br/>• 哪一项最大，决定下一步缩短哪一段"]
    F --> DET
    DET --> Q1
    Q1 -->|"训练停了或不再前进"| Q2
    Q1 -->|"没停，只是变慢：straggler"| ST
    Q1 -->|"算错但不报错：SDC"| SD
    Q2 -->|"没有热备节点"| R1
    Q2 -->|"作业里有热备节点"| R2
    Q2 -->|"并行度里有复制维"| R3
    ST -->|"归因到 rank 与节点"| ISO
    SD -->|"归因到 rank 与节点"| ISO
    R1 --> LD
    R2 --> LD
    R3 --> LD
    LD --> ACC
    ISO --> ACC
    ACC -->|"代价公式写成代码算四个场景，四类故障各演练一次"| LED["<b>train-ledger：算有效时间、演练四类故障（第十章）</b><br/>• availability.py 算出第二章的场景表与最大项<br/>• chaos/：kill、拖慢、篡改梯度、杀一个副本组<br/>• 每个演练对着第三至九章的一条路径看日志"]
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef step fill:#e3f2fd,stroke:#1565c0;
    classDef slow fill:#fff3e0,stroke:#b45309;
    classDef ok fill:#e8f5e9,stroke:#2e7d32;
    class F bad;
    class DET,ISO,R1,R2,R3 step;
    class ST,SD slow;
    class LD,ACC ok;
    classDef led fill:#f3e5f5,stroke:#6a1b9a;
    class LED led;
```

**说明**：

- **故障发生**：硬件坏、进程崩、链路断只是其中一种形态，"卡住"与"算错"同样是故障，而且更难发现。
- **怎么被发现**（[第三章](#三三类故障与检测手段矩阵)）：没有一个统一的检测器，只有一组超时与校验；检测时间 $$T_d$$ 由其中最短的那个决定。
- **判成哪一类**（[第三章](#三三类故障与检测手段矩阵)）：显式与隐式故障走恢复路径，变慢与算错不走——这是本篇后半把 straggler 与 SDC 单独立章的原因。
- **走哪条恢复路径**（[第四](#四重启torchrunelastic-agent-与-rendezvous)至[六章](#六弹性训练torchft-的副本组模型)）：前两条重建全部进程，区别在怎样检测、有没有热备节点顶上；第三条只让坏的副本退出。
- **torchrun 重启**（[第四章](#四重启torchrunelastic-agent-与-rendezvous)）：`torchrun` 的 agent 加 rendezvous，什么都不保留，所以 $$T_r$$ 是分钟级。
- **作业内重启**（[第五章](#五作业内重启)）：NVRx 的 `ft_launcher` 重启全部 worker，用预留的热备节点换掉坏节点；$$T_r$$ 仍是分钟级，省的是等替换节点的时间。
- **副本组弹性**（[第六章](#六弹性训练torchft-的副本组模型)）：坏的那一个 DP 副本退出，其余副本连重启都不需要。
- **定位慢的那个 rank**（[第八章](#八straggler没有故障但有人拖慢所有人)）：straggler 不触发任何超时，只能靠跨 rank 比较计算时间与等待时间。
- **重跑比对定责**（[第九章](#九sdc-与确定性)）：静默错误没有报错可看，只能靠"再算一遍，比一比"把瞬时错误、持久坏卡与真实的数值问题分开。
- **坏卡隔离与开训前自检**（[第七章](#七坏卡隔离与开训前自检)）：归因的产出不是重启，而是让同一张卡不再参与下一轮。
- **回到哪个 checkpoint**：加载时间 $$T_l$$ 与回退量 $$\tau/2$$ 由[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)的保存方式和间隔决定，本篇只用它的结论。
- **这次故障的代价**（[第二章](#二故障率数学从-mtbf-到有效训练时间)）：四段时间乘以故障频率就是有效训练时间的损失，这笔账决定前面每一个选择值不值得。
- **train-ledger：算有效时间、演练四类故障**：`ledger/availability.py` 把第二章的公式写成代码，`chaos/` 的四个演练把崩溃、straggler、SDC 和副本组弹性各走一遍，读出每一段时间有多长（[第十章](#十train-ledger算有效训练时间演练四类故障)）。

### 2. 容错机制里的几个对象：谁创建、活在哪、活多久、谁能看见

上面每个方框背后都有一个具体的对象在记状态。它们分散在训练进程、监视进程、协调服务和存储里，生命周期也不一样；后面各章的机制只是在这些对象上加操作：

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 | 本篇章节 |
|---|---|---|---|---|---|
| 集合通信记录 `WorkNCCL` 与 watchdog 线程 | `ProcessGroupNCCL`：每发一次集合通信记一条 | 训练进程内，每个 rank 一份<br/>watchdog 是进程里的独立线程 | 一次集合通信从 enqueue 到完成或超时<br/>watchdog 线程与进程同生死 | 只有本 rank 的 watchdog 线程<br/>超时后写 Flight Recorder 文件并终止本进程 | 第三章 |
| NVRx 的 `RankMonitorServer` 与心跳 / section 计时 | `ft_launcher` 在拉起 worker 之前 fork，每个 local rank 一个 | 节点上的独立 CPU 进程，与训练进程用 IPC socket 通信 | 整个任务：worker 重启它不重启，只收到新的 cycle 号 | 只有它负责的那一个 rank<br/>超时后由它杀掉该 rank | 第三章 |
| NVRx rendezvous 的轮次与 slot 键（`round_done_N`、`slot_k` 等） | 各节点的 `ft_launcher` agent 加入时写<br/>编号由 store 所在节点写 | rendezvous store（一个 `TCPStore`），在 `--rdzv-endpoint` 指定的节点上 | 整个作业：每重启一次轮次加一 | 所有节点的 agent，包括热备节点<br/>worker 只拿到结果 | 第五章 |
| rendezvous 的成员视图 `_RendezvousState` | 第一个加入的节点 agent 写进 rendezvous 后端 | 后端里：c10d 的 `TCPStore`（host 节点）或 etcd<br/>每个 agent 本地有一份 `sync()` 来的快照 | 整个 run id：worker 重启只让 `round` 递增 | 所有节点的 agent<br/>worker 进程只拿到结果（rank / world_size / store） | 第四章 |
| torchft 的心跳表与 quorum | 每个副本组 rank 0 的 `ManagerServer` 发心跳，Lighthouse 维护 `heartbeats` 与上一轮 quorum | Lighthouse 进程：整个任务一个，不在任何训练进程里 | 整个任务：quorum 每变一次 `quorum_id` 加一 | 全部 `ManagerServer`<br/>副本内其他 rank 只看到自己 Manager 给的结果 | 第六章 |
| `RerunStateMachine` 的重跑状态 | 训练进程里的 `initialize_rerun_state_machine()`，进程级单例 | 每个 rank 一份，在 CPU 侧<br/>"要不要重跑"经 all-reduce 成为全局决定 | 跨任务重启：状态进 checkpoint，换卡重启后接着比对 | 本 rank 的训练循环<br/>归因结果写进 tracker 文件 | 第九章 |
| 可疑节点 / 设备记录与节点排除列表 | `RerunStateMachine` 记 `suspicious_node` / `suspicious_device`<br/>排除列表由调度器维护 | 文件与调度器侧，不在训练进程里 | 比一次任务更长：跨任务累计 | 运维与调度器<br/>引擎只负责把故障归因到 rank 与节点 | 第七、九章 |
| 最近一个 checkpoint | 全部 rank 各写自己的分片<br/>异步保存时先进 pinned memory，再由后台线程落盘 | 存储：本地 NVMe 或并行文件系统<br/>staging 期间还有一份在主机内存 | 由保留策略决定，通常留最近几个 | 任何一次后续运行，包括卡数变化后的重分片加载 | 第二章 |

Table: 容错机制里的核心对象及其生命周期

**说明**：

1. **检测这一侧的对象全是"每个 rank 各自一份"**，所以任何一个 rank 的判断都要经过一次全局归约或一次上报才能变成全体动作。
2. **协调这一侧的对象全在训练进程之外**（rendezvous 后端、Lighthouse、监视进程、调度器），因为训练进程本身就是可能死掉的那个。

### 3. 本篇用到的记账符号与《分布式 checkpoint》的结论

[《训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)与[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)建立的符号，本篇只用下面这些，在此复述以求自治：

| 符号 | 含义 |
|---|---|
| N | 集群的 GPU 数 |
| M_gpu | 单卡的平均故障间隔（MTBF，小时）；集群 MTBF M = M_gpu / N |
| δ | 一次 checkpoint 对训练造成的停顿时间（同步保存是完整写入时间，异步保存是 staging 拷贝时间） |
| τ | checkpoint 间隔（两次 checkpoint 之间的训练时间） |
| T_d T_r T_l | 一次故障的检测时间 · 重启时间 · checkpoint 加载时间 |

Table: 本篇用到的符号

[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)的三条结论：

- **Young 公式**：在"每 τ 时间付 δ 的保存代价"与"故障时平均丢 τ/2 的进度"之间取最小，得最优间隔 $$\tau_{opt} \approx \sqrt{2\delta M}$$。
- **异步保存**把 δ 从"写完 6 TB 的时间"（聚合 1 TB/s 时 6 秒，20 GB/s 时近 5 分钟）变成"把状态拷进 pinned memory 的时间"（本篇连计划通信一起按几秒算），代价是每卡多一份主机内存里的状态副本和一个后台写线程。存储越慢，它省得越多；存储本来就快时，同步保存也够用。
- **重分片加载**（DCP 的 metadata 与 resharding、Megatron `dist_checkpointing`）让"剩 15 个节点而不是 16 个"时仍能加载同一份 checkpoint——这是弹性训练在存储层的前提。

### 4. 故障是常态：把 Llama 3 的数字放进一张表

| 项 | 数字 | 说明 |
|---|---|---|
| 规模 | 16,384 × H100 | 54 天统计窗口 |
| 中断 | 466 次，其中 47 次计划内、419 次意外 | 平均每 3.1 小时一次意外中断 |
| 归因 | ~78% 确认/疑似硬件；GPU（含 HBM3）58.7% | 剩下 ~22% 软件、网络、维护、依赖 |
| SDC | 6 次，1.4% | 不报错的错误结果，只能靠校验发现 |
| 结果 | >90% 有效训练时间；3 次需要显著人工介入 | 其余 416 次由自动化处理 |
| 反推 | 集群 MTBF ≈ 3.1 h | 单卡 MTBF ≈ 3.1 × 16384 ≈ 5.1 万小时 ≈ 5.8 年 |

Table: Llama 3 405B 预训练的中断统计（Dubey et al. 2024，§3.3.4）

看最后一行：单卡 5.8 年的 MTBF 是相当可靠的硬件，但 16K 张放在一起就是每三小时坏一张。**故障率随卡数线性增长**，而每次故障的代价（检测、重启、加载、回退）与卡数关系不大——所以同一套容错方案，在 1024 卡上有效训练时间 98% 以上，到 16K 卡就只剩 87%–92%（第二章的场景 B）。第二章的公式就是把这句话写成算式。

### 5. 容错的四个环节：一次故障的时间线

主线图给的是分支，下图给的是时长："检测 → 重启 → 加载 → 回退"在同一条时间轴上，每一段各自有多长、各自有哪些可选做法。

![故障之后的四个环节：检测、重启、加载、回退](/img/in-post/fault-tolerance-four-stages.svg)

平行于这条时间线的三件事：**坏卡隔离**（让同一张卡不要连续制造故障）、**straggler**（没有故障但有人拖慢所有人）、**SDC**（没有故障但结果是错的）。

### 6. 三框架在容错面上的对照

| 环节 | Megatron Core 0.21.0 / Megatron-LM | DeepSpeed 0.20.4 | torchtitan 0.5.0 |
|---|---|---|---|
| 启动 / 重启 | torchrun 或 NVRx `ft_launcher` | deepspeed launcher | torchrun（`run_train.sh`） |
| 检测 | `--enable-ft-package` → `training/ft_integration.py`（NVRx `RankMonitorClient` 心跳与 section 超时） | 依赖 torchrun / NCCL watchdog | 依赖 torchrun / NCCL watchdog |
| 作业内重启 | 用 `ft_launcher` 启动，`--nnodes=MIN:MAX` 留热备节点 | 无 | 无 |
| 弹性 / 副本组 | 无（world size 固定；重分片加载靠 `dist_checkpointing`） | 无 | `experiments/torchft/`：`TorchFTManager`、`FaultTolerantTrainer`（HSDP 副本组 + torchft） |
| straggler | `core/utils.py` `StragglerDetector`（`--log-straggler`） | 无内置 | 无内置（用 NVRx `attribution/straggler`） |
| SDC / 重跑 | `core/rerun_state_machine.py` `RerunStateMachine` | 无 | `observability/sdc_replayer.py` `SDCReplayer`（默认关闭） |
| 故障注入 | `core/fault_injector.py`（走 NVRx `inject_fault`） | 无 | 无 |
| 预检 | `training/gpu_sniff_test.py`（`--gpu-sniff-test-interval`） | 无 | 无 |

Table: 三框架在容错面上的对照

三个框架在本篇的分量差别很大：

- **Megatron 是主角**：它和 NVRx 一起覆盖了检测、作业内重启、straggler、SDC、故障注入、开训前预检六件事；
- **torchtitan 的角色是 torchft 的集成示范**：弹性那一章的 HSDP 路径就是读它；它另有一个重放比对的 SDC 检查；
- **DeepSpeed 在容错上基本依赖 torchrun 和外部系统**，后文不再展开。

### 7. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 故障率数学 | 集群 MTBF · 有效训练时间的五项公式 · Young 公式的位置 · Llama 3 数字代入 · 85%→95% 该缩短哪一段 |
| 三 | 三类故障 × 检测手段 | 显式 / 隐式 / 静默 · 检测矩阵 · NCCL watchdog 的超时路径 · NVRx `fault_tolerance` 与 Megatron `ft_integration` |
| 四 | 重启：torchrun 与 rendezvous | `run.py` → `launcher/api.py` → elastic agent · rendezvous 的 c10d/etcd 后端与 `min:max` · `--max-restarts` · 一次重启的时间账 |
| 五 | 作业内重启 | 省哪一段 · `ft_launcher` 与热备节点 · 一次重启的六步 · rendezvous store 的键 · 与 torchrun 重启的差别 · T_r 的假设 |
| 六 | 弹性训练：torchft | 副本组模型 · Lighthouse 的 quorum 规则（Rust） · Manager 的 `start_quorum` / allreduce / `should_commit` · 恢复 · DDP/HSDP 与 torchtitan · LocalSGD/DiLoCo |
| 七 | 坏卡隔离与预检 | 从日志到排除列表 · `gpu_sniff_test` · NVRx 健康检查 |
| 八 | straggler | 成因 · 计算时间 vs 等待时间 · Megatron StragglerDetector · NVRx attribution/straggler · what-if 论文的结论 |
| 九 | SDC 与确定性 | 为什么危险 · 冗余与校验 · RerunStateMachine 的机制与三种模式 · torchtitan `SDCReplayer` · `fault_injector` · 确定性 |
| 十 | train-ledger：算有效训练时间，演练四类故障 | `ledger/availability.py` 与各场景的输出<br/>`chaos/` 四个演练：kill 一个 rank、拖慢一个 rank、篡改一个梯度、torchft 两个副本组 |
| 十一 | 本文小结 | 要点 · 源码位置 · 从"不倒"到"不飞" |
| 十二 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、故障率数学：从 MTBF 到有效训练时间

### 1. 集群 MTBF

把每张卡的故障看作独立的泊松过程，单卡故障率 $$1/M_{gpu}$$，$$N$$ 张卡的总故障率是 $$N/M_{gpu}$$，于是

$$
M = \frac{M_{gpu}}{N}
$$

"每张卡"在这里是一个记账单位：网卡、交换机、主机、软件 bug 造成的中断都按比例摊到卡上。Llama 3 的 78% 硬件、58.7% GPU 说明 GPU 确实是大头，但 $$M_{gpu}$$ 应当理解为"每张卡份额的所有原因 MTBF"，用集群的实际中断频率反推（上一章表末行的 5.1 万小时就是这样得来的），而不是从 GPU 的数据手册抄。

一个推论：$$M$$ 与卡数 $$N$$ 成反比，所以**同样的容错方案在不同规模下的有效训练时间不同**。1024 卡的集群 MTBF 是 16K 卡的 16 倍，同样每次故障丢 20 分钟，前者丢 0.7% 的时间，后者丢 11%。

### 2. 有效训练时间的五项公式

**例子**：观察 10 小时（600 分钟）训练，其间坏了 4 次，checkpoint 每 10 分钟存一次、每次让训练停 30 秒，一次故障从发生到重新训练要等检测 4 分钟、重启 5 分钟、加载 1 分钟。

| 要算的量 | 取值 | 怎么来的 |
|---|---:|---|
| 墙钟时间 T_total | 600 min | 观察窗口 |
| 窗口内故障次数 | 4 次 | 集群 MTBF M = 600 / 4 = 150 min |
| 一次故障的损失 L | 15 min | 检测 4 + 重启 5 + 加载 1 + 平均回退 τ/2 = 5 |
| 故障损失合计 | 60 min | 4 × 15 |
| checkpoint 停顿合计 | 25.7 min | 有用时间 514.3 min ÷ τ = 51.4 次，每次 0.5 min |
| 有用计算 T_useful | 514.3 min | 600 − 60 − 25.7 |
| 有效训练时间 G | 85.7% | 514.3 / 600 |

Table: 有效训练时间的一个纸笔算例（10 小时窗口、4 次故障）

三项加起来正好 600 分钟。同一个结果也可以不数次数直接算出来：$$1 - L/M = 1 - 15/150 = 0.9$$ 是故障吃掉的比例，$$1 + \delta/\tau = 1 + 0.5/10 = 1.05$$ 是 checkpoint 摊进来的比例，$$0.9 / 1.05 = 0.857$$。

写成一般形式：设训练在墙钟时间 $$T_{total}$$ 里做了 $$T_{useful}$$ 的有用计算。三类时间不是有用计算：

- **checkpoint 停顿**：每 τ 的有用时间付一次 δ，共 $$T_{useful} \cdot \delta/\tau$$；
- **故障损失**：故障按 $$1/M$$ 的频率发生，每次损失 $$L = T_d + T_r + T_l + \tau/2$$——检测、重启、加载三段是纯等待，$$\tau/2$$ 是平均回退量（故障时刻在间隔内均匀分布）；共 $$T_{total} \cdot L/M$$；
- 二阶项（重启期间又坏、回退重算期间再存 checkpoint）忽略。

于是 $$T_{total} = T_{useful}(1 + \delta/\tau) + T_{total} \cdot L/M$$，解出**有效训练时间**（goodput）：

$$
G = \frac{T_{useful}}{T_{total}} = \frac{1 - \dfrac{T_d + T_r + T_l + \tau/2}{M}}{1 + \dfrac{\delta}{\tau}}
$$

分子是故障损失，分母是保存代价。六个可动的量各在一处：

| 哪一项 | 出现在 | 由谁决定 | 量级（本篇假设，非实测） |
|---|---|---|---|
| 1/M 故障频率 | 分子的分母 | 硬件质量 × 卡数<br/>坏卡隔离能降一点 | 1024 卡 ~2 天一次<br/>16K 卡 ~3 小时一次 |
| T_d 检测 | 分子 | watchdog 超时 / 心跳 / step 告警 | 显式故障秒级<br/>hang 靠超时：默认 10 分钟<br/>平均值取决于 hang 占多少 |
| T_r 重启 | 分子 | 有没有热备节点、是否走弹性 | torchrun 重启 2–5 分钟<br/>作业内重启同为分钟级，少了等替换节点<br/>弹性 ~0 |
| T_l 加载 | 分子 | checkpoint 放在哪、多大、多少 rank 并行读 | 本地 NVMe 几十秒<br/>远端并行文件系统几分钟 |
| τ/2 回退 | 分子 | checkpoint 间隔 | τ_opt = √(2δM)，异步保存下几分钟 |
| δ/τ 保存代价 | 分母 | 同步 vs 异步保存；存储的聚合带宽 | 同步几秒到几分钟 / τ<br/>异步几秒 / τ |

Table: 有效训练时间公式里的六个量

### 3. Young 公式在这个式子里的位置

只看与 τ 有关的两项 $$\delta/\tau + \tau/(2M)$$，对 τ 求导取零得 $$\tau_{opt} = \sqrt{2\delta M}$$，这就是[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)的 Young 公式——它是上面 G 表达式在忽略 $$T_d, T_r, T_l$$ 时的一阶最优解。代回去，τ 两项的最小总代价是 $$\sqrt{2\delta/M}$$：

| 保存方式与 δ | 集群 MTBF M | τ_opt | τ 两项合计 |
|---|---|---|---|
| δ = 300 s（同步保存 5.7 TB，慢存储，聚合约 19 GB/s） | M = 3.05 h | τ_opt = √(2·300·10986) ≈ 43 min | τ 两项合计 ≈ 23% |
| δ = 11 s（同步保存 5.7 TB，快存储，聚合约 500 GB/s） | M = 3.05 h | τ_opt = √(2·11·10986) ≈ 8.2 min | τ 两项合计 ≈ 4.5% |
| δ = 10 s（异步保存，保守的假设） | M = 3.05 h | τ_opt = √(2·10·10986) ≈ 7.8 min | τ 两项合计 ≈ 4.3% |

Table: 三种 δ 下的最优 checkpoint 间隔与开销

起作用的是 **δ 的大小**，不是"同步还是异步"。存储慢、δ = 300 s 时，16K 卡无论怎么选 τ 都要付掉 20% 以上，而且 δ 越大 τ_opt 越大、回退也越大，这时改异步最划算。存储快、同步写完只要 11 s 时，这两项本来就在 5% 以内。压到 5% 以内之后，剩下的 $$T_d + T_r + T_l$$ 才成为主要矛盾。

### 4. 把 Llama 3 的数字代进去

用[第十章](#十train-ledger算有效训练时间演练四类故障)的 `ledger/availability.py`（无 torch 依赖）算四个场景，单卡 MTBF 统一取 5 万小时（Llama 3 反推值），τ 取 Young 最优。

先要定 $$T_d$$。**只有 hang 才要等满超时**；进程崩溃、CUDA 报错这类显式故障，几秒内 agent 就知道了。设 hang 占故障的比例为 $$h$$，平均检测时间是

$$
T_d = h \cdot T_{hang} + (1 - h) \cdot 5 \text{ s}
$$

$$T_{hang}$$ 取 600 s 时，$$h$$ = 0、1.7%、20%、50%、100% 对应 $$T_d$$ = 5、15、124、302、600 s。Llama 3 把 1.7% 的中断归因为 NCCL watchdog 超时，但那是按根因分的类：别的硬件故障也可能先表现成 hang、最后由超时发现。所以这里把 $$h$$ 当变量，不取定值。

| 场景 | 参数 | 1024 卡（M = 48.8 h） | 16K 卡（M = 3.05 h） |
|---|---|---|---|
| A | 同步保存、慢存储 δ=300s<br/>hang 等 600s（watchdog）<br/>T_r=300s（torchrun 重启）<br/>T_l=120s | τ_opt 171 min<br/>G 93.8%–94.1% | τ_opt 43 min<br/>G：75.6%（h=0）、74.6%（20%）、70.8%（100%）<br/>最大项：回退 11.7%，其次保存 8%–9% |
| A2 | 同步保存、快存储 δ=11s<br/>其余同 A | τ_opt 33 min<br/>G 98.3%–98.7% | τ_opt 8.2 min<br/>G：91.8%、90.8%、86.5%<br/>最大项同 B |
| B | 异步保存 δ=10s<br/>其余同 A | τ_opt 31 min<br/>G 98.4%–98.7% | τ_opt 7.8 min<br/>G：92.0%、91.0%、86.7%<br/>最大项：h 低于约一半时是重启 2.7%，高于一半时是检测（h=100% 时 5.5%） |
| C | 异步保存 δ=10s<br/>hang 等 120s（section 超时）<br/>T_r=180s（作业内重启）<br/>T_l=60s（本地） | τ_opt 31 min<br/>G 98.7%–98.8% | τ_opt 7.8 min<br/>G：93.6%、93.4%、92.6%<br/>最大项：回退 2.1%、保存 2.0%、重启 1.6% |

Table: Llama 3 数字代入的四个场景（时长都是假设值）

![16K 卡上损失时间的五项构成，随 hang 占比变化](/img/in-post/fault-tolerance-five-terms.svg)

场景 C 的三个时长这样取：

- **hang 等 120 秒**：NVRx 文档示例给训练 step 设的 section 超时（`step:120`），文档说明它只是起点，要按实际 step 时间调；
- **T_r = 180 秒**：场景 B 的 300 秒减去 `last_call` 的 30 秒和等替换节点的 90 秒，拆法见[第五章](#五作业内重启)；
- **T_l = 60 秒**：checkpoint 放在本地 NVMe。

16K 卡的 M = 50000 × 3600 / 16384 ≈ 10986 秒，τ = √(2 × 10 × 10986) ≈ 469 秒，全部故障都是 hang（$$h$$ = 100%）时，一次故障的损失 L = 120 + 180 + 60 + 234 = 594 秒，于是

$$
G = \frac{1 - 594/10986}{1 + 10/469} \approx 92.6\%
$$

每个场景、每个 hang 占比下五项各占多少，见[第十章](#十train-ledger算有效训练时间演练四类故障)的输出。

**说明**：

- **1024 卡上几个场景差别不大**（93.8% → 98.8%）：M 长达两天，每次故障丢 20 分钟也无所谓。这是为什么很多团队在千卡以下感受不到容错工程的价值——数学上它确实不值多少。
- **16K 卡上 A → B 提升约 16 个点，全部来自 δ**：从 300 s 降到 10 s。降 δ 有两条路，把存储的聚合带宽提到 500 GB/s（A2），或者改异步（B），两者结果几乎一样。Llama 3 用的存储持续带宽 2 TB/s、峰值 7 TB/s，5.7 TB 写完约 3 秒。
- **B 里最大的一项随 hang 占比变**：h 低于约一半时是重启（2.7%），高于约一半时才是检测。交叉点在 $$T_d = T_r = 300$$ s，即 $$h = (300 - 5)/(600 - 5) \approx 50\%$$。
- **B → C 提升 1.6 到 5.9 个点**：重启少等替换节点拿走 1.1 个点，checkpoint 放本地拿走 0.5 个点，这两份与 h 无关；检测从 600 s 压到 120 s 拿走的那份，h = 20% 时是 0.9 个点，h = 100% 时是 4.4 个点。
- **C 里最大的三项已经接近**（回退 2.1%、保存 2.0%、重启 1.6%）。T_r 每多 60 秒，G 约降 0.5 个点。

### 5. 回答核心问题：85% → 95%，该缩短哪一段

公式给出的顺序是明确的：

1. **先看 δ**：它同时决定保存和回退两项，是唯一能一次拿走十几个点的量。同步写要几分钟，就改异步，或者提高存储的聚合带宽；同步写只要十来秒，这一步已经做完了。
2. **δ 降到十秒量级之后，看 hang 占故障的比例 h**：
   - h 低于约一半：最大的是 **T_r**。NCCL communicator 初始化和 CUDA context 创建每次都要重做，能省的是等替换节点的时间，办法是在作业里预留热备节点。
   - h 高于约一半：最大的是 **T_d**。把 hang 的检测从默认的 10 分钟压到 2 分钟。
3. **T_l 通常最小**：本地 checkpoint 加上并行读。

h 不用猜：翻自己集群最近几十次中断的日志，统计有多少次是等到超时才发现的。缩短 hang 超时只是改一个参数，占比不高也值得顺手做，只是不要指望它拿回很多。

回退项 τ/2 在 δ 压下去之后自动变小，不需要单独动。

所以"85% 提到 95%"的答案是有条件的：**保存要停几分钟，先缩短 δ；δ 已经只有十秒左右，hang 不到一半就先缩短重启，超过一半才先缩短检测**。按本篇的假设，这几步走完 16K 卡是 92.6%–93.6%；再把 δ 从 10 s 降到 2 s，能到 95% 上下（h = 20% 时 95.7%）。还想更高，就要降低故障频率，或者改用副本组弹性。本篇第三到五章按这个顺序展开三段的机制。

## 三、三类故障与检测手段矩阵

### 1. 显式、隐式、静默

同一个硬件问题在软件层可以有三种表现：

- **显式故障**：有人报错。进程收到信号退出、CUDA 调用返回错误（Xid 在 `dmesg` 里同时出现）、NCCL 返回 `ncclRemoteError` / `ncclSystemError`、Python 异常未捕获。检测时间是秒级——错误一出现就有人知道。
- **隐式故障**：没人报错但训练不前进。一个 rank 死在某个 kernel 里、NIC 链路断了但没有报错、某个 rank 的数据加载卡住、死锁——其他 rank 在下一次集合通信上安静地等。**没有任何机制能在等待中区分"对方慢"和"对方死了"**，只能靠超时；检测时间就是超时值。变慢（straggler）是隐式故障的温和形态，它连超时都不触发。
- **静默故障**：训练在前进、没有报错、结果是错的。SDC——GPU 算出错误的数、错误的梯度通过 all-reduce 污染所有副本；或者 NaN/Inf 出现但没被检查。检测时间取决于有没有校验：没有就是"永远"，有也只能在校验点发现。

Llama 3 的 419 次里，前两类占了绝大部分，第三类 6 次；但第三类每一次都可能让此前若干小时的训练作废（污染了参数），单位代价最高。

### 2. 检测矩阵

| 层 | 显式（崩溃 / Xid / NCCL 报错） | 隐式（hang / 变慢） | 静默（算错不报错） |
|---|---|---|---|
| <span style="white-space:nowrap">进程层</span> | 进程退出码<br/>torchrun agent 的 `_monitor_workers` 每 `monitor_interval` 轮询 | agent 只知道进程活着，不知道它在做什么 | 无 |
| <span style="white-space:nowrap">通信层</span> | NCCL 的异步错误由 watchdog 轮询到，写 dump 后终止进程 | watchdog：每个集合通信从发起时计时，超过 timeout 视为 hang → 写 dump、`abort()`（默认 10 分钟） | 无（归约结果正确性无法在通信层判断） |
| <span style="white-space:nowrap">框架层</span> | Python 异常 → 进程退出 | NVRx RankMonitor 心跳 / section 超时（分钟级，在命令行里给定） | `RerunStateMachine` 重跑一个 iteration 比对<br/>NaN/Inf/spiky loss 校验<br/>梯度范数校验 |
| <span style="white-space:nowrap">应用层</span> | — | step 时间告警（每 rank 计算时间 vs 等待） | loss 曲线人工/规则告警（[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)） |
| <span style="white-space:nowrap">硬件层</span> | dmesg Xid<br/>DCGM 事件 | DCGM 温度/频率/功耗<br/>网卡 link_down 计数 | ECC 计数上升是 SDC 的前兆之一 |

Table: 检测矩阵：显式 / 隐式 / 静默 × 五层

**隐式故障的检测时间由最短的那个超时决定**。NCCL watchdog 默认 10 分钟是"最后一道防线"，不是设计目标；框架层的心跳（NVRx）和应用层的 step 告警都是为了把它压到分钟级。

### 3. NCCL watchdog：超时之后发生什么

PyTorch 的 NCCL 后端（`torch/csrc/distributed/c10d/nccl2/`）对每一次集合通信记一个 `WorkNCCL`，每个进程组有一个 watchdog 线程看着这些记录。watchdog 的作用是把隐式故障**转化为显式故障**：hang 住的进程自己退出，agent 就能看到。从 hang 到进程退出有四步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：NCCL 超时的路径：watchdog 每秒检查，超时的 rank 自己写 Flight Recorder 文件，等 15 秒后 abort 进程
flowchart TB
    W["<b>① watchdog 每 1 s 醒一次</b><br/>• timeoutWatchdog() 逐个检查未完成的 WorkNCCL"]
    Q{"② 从发起到现在<br/>超过 timeout？"}
    D["<b>③ 本 rank 写 dump</b><br/>• runAbortHooks() 写 Flight Recorder 文件<br/>• 等 15 s，给写文件留时间"]
    K["<b>④ ::abort()</b><br/>• 进程收到 SIGABRT，退出码 −6<br/>• agent 看到 worker 失败，开始重启"]
    N["<b>不退出，直接返回</b><br/>• 错误处理模式不拆除<br/>• 或进程组开了 enable_reconfigure"]
    W --> Q
    Q -->|"没有"| W
    Q -->|"超时，或 NCCL 报错"| D
    Q -->|"超时，但属于例外"| N
    D --> K
    classDef step fill:#e3f2fd,stroke:#1565c0;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef wait fill:#fff8e1,stroke:#f9a825;
    class W step;
    class D wait;
    class K bad;
```

**说明**：

- **timeout 从哪来**：`init_process_group(timeout=)`，默认值是 `NCCLCommon.hpp` 的 `kProcessGroupNCCLDefaultTimeout`，10 分钟。
- **dump 是每个 rank 各写各的**：没有 rank 之间的广播。一个 rank 卡在 Python 里、手上没有未完成的集合通信时，它的 watchdog 没有东西可超时，**可能**留不下 dump（由代码推出，未实测）；缺哪个 rank 的文件，本身就是线索。dump 怎么读见[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)。
- **例外之一是 `enable_reconfigure`**：开了它的进程组超时后只撤销 communicator，把处理权交给上层，这是[第六章](#六弹性训练torchft-的副本组模型) torchft 要的行为。

与本篇相关的变量有三个：

| 变量 | 默认 | 作用 |
|---|---|---|
| TORCH_NCCL_ASYNC_ERROR_HANDLING | 代码默认 3<br/>torchrun 在没设时设成 1<br/>torchtitan 强制设 3 | 超时 / 错误的处理模式：<br/>0：不退出，训练会一直挂着<br/>1：先 abort communicator，再退出进程<br/>2：只 abort communicator<br/>3：跳过 abort communicator，直接退出进程 |
| TORCH_FR_DUMP_ON_TIMEOUT | 开 | 超时时写 Flight Recorder 文件 |
| TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC | 15000 | 写完 dump 到 `abort()` 之间等多久 |

Table: 与 NCCL 超时相关的三个环境变量

一次 hang 的检测时间因此是 timeout 加 15 秒。toy `watchdog` 在 gloo 上演示同一件事：2 个 rank、进程组超时 3 秒，rank 1 在 all-reduce 前睡 6 秒，rank 0 的实测是——

```text
rank 1: 睡 6s 模拟 hang（不进 all_reduce）
rank 0: 3.0s 后捕获 RuntimeError: [gloo/transport/uv/unbound_buffer.cc:65]
        Timed out waiting 3000ms for recv operation to complete
rank 1: 醒来，此时 rank 0 已超时
```

这是 gloo 的 recv 超时，以异常的形式抛给调用方；NCCL 的 watchdog 是同一思路，但它结束的是整个进程。**把 `timeout=` 调短是最便宜的 T_d 优化**：一个 step 若稳定在 5 秒，timeout 设 2 分钟足够覆盖 checkpoint 保存和偶发抖动；但要记住[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)的提醒，同步 checkpoint 保存和数据加载卡顿会让其他 rank 在下一次集合通信上等，timeout 必须大于这些操作的最长时间。

### 4. 心跳与 section 超时：NVRx `fault_tolerance` 与 Megatron `ft_integration.py`

NCCL watchdog 只能盯集合通信。一个 rank 在 Python 里死循环、在数据加载里卡住、在 checkpoint 保存里卡住，都要等到别人的下一次集合通信超时才暴露。NVRx 的 `fault_tolerance` 模块从训练循环外面盯：

- **启动器**：`ft_launcher`（`src/nvidia_resiliency_ext/fault_tolerance/launcher.py`，入口 `main`）是 `torchrun` 的替代品，参数兼容并追加 `--ft-*` 一族，自带一个 `LocalElasticAgent`（同文件，继承 torch 的 `SimpleElasticAgent`）。它在拉起 worker **之前**就为每个 local rank fork 出一个 `RankMonitorServer` 子进程（`LocalElasticAgent.setup_rank_monitors_early()` → `rank_monitor_server.py` 的 `RankMonitorServer.run_in_subprocess()`），这些监视进程不随 worker 重启而重建——`_start_workers()` 每次只用 `_send_cycle_to_rank_monitors()` 把新的 cycle 号发给它们，任务结束时才 `shutdown_rank_monitors()`。监视者比被监视者活得长，是这类设计的通例。
- **客户端**：训练进程里的 `RankMonitorClient`（`rank_monitor_client.py`）通过 IPC socket 连到自己的监视进程，两种上报方式：`send_heartbeat()`（周期心跳）或 `start_section(name)` / `end_section(name)`（把训练循环划成命名区段，每段各自的超时）。
- **超时**：`FaultToleranceConfig`（`config.py`）里的 `rank_heartbeat_timeout`、`rank_section_timeouts`、`rank_out_of_section_timeout`；NVRx 建议在 `ft_launcher` 命令行里写固定值。`TimeoutsCalc`（`timeouts_calc.py`）也能按实测区段时长乘 `safety_factor`（默认 5.0）算出来，但仍是实验功能。监视进程发现超时后，`RankMonitorServer._shutdown_rank()` 用 `rank_termination_signal`（默认 `SIGKILL`）杀掉该 rank——同样是把隐式故障转成显式故障，交给 agent 重启。**默认没有任何超时生效**，不设就等于没有这层检测。
- **状态机**：`rank_monitor_state_machine.py` 的 `RankMonitorState` 有 `UNINITIALIZED / INITIALIZE / HANDLING_START / HANDLING_PROCESSING / HANDLING_COMPLETED / FINALIZED / ABORTED`，是监视进程对"这个 rank 现在在干什么"的记录。

Megatron 的集成在 `megatron/training/ft_integration.py`（`--enable-ft-package`，训练必须用 `ft_launcher` 启动）。它用 section 模式，把训练循环划成几个命名区段，剩下的时间归一个隐式区段：

- `setup()` 打开 `"setup"` 区段，在第一次训练或评估迭代之前关掉；
- `on_training_step_start()` / `on_training_step_end()` 在若干 warmup step 之后把每个训练 step 包进 `"step"` 区段——前几步本来就慢，不计进去，`"step"` 的超时才能设得短；
- `on_checkpointing_start()` / `on_checkpointing_end()` 把保存（含异步保存的 finalize）包进 `"checkpointing"` 区段；
- 记录张量统计的那段时间单独归 `"tensor_metrics"` 区段，没给超时就不监视；
- 不在任何区段里的时间（包括那几个 warmup step）归 `rank_out_of_section_timeout`。

超时值在 `ft_launcher` 的命令行里给。NVRx 0.7.1 文档的示例是：

```text title="NVRx 文档示例的固定超时"
--ft-rank-section-timeouts=setup:900,step:120,checkpointing:600
--ft-rank-out-of-section-timeout=180
```

也就是 **step 卡住 2 分钟就杀**，是 NCCL watchdog 10 分钟的五分之一，第二章场景 C 里 hang 的检测时间取的就是它。

**说明**：

- 这组值只是起点：`step` 要大于最慢的一次正常 step，`checkpointing` 要大于最慢的一次保存。
- 训练脚本的前几个 iteration（Megatron 的 `--ft-num-warmup-iters`，默认 5）不进 `"step"` 区段。这几步里的 hang 不受 `step` 超时约束。
- `--calc-ft-timeouts` 按观测值自动更新超时，存进 checkpoint 目录的 `ft_state.json`。下次启动只要这个文件还在，就会被读回来，**可能覆盖命令行里给的值**；用固定超时时要确认目录里没有它。
- 参数只能走命令行。只设环境变量 `PET_FT_CFG_PATH` 指向 YAML 文件的作业，会用默认值跑起来而且不报错。
- `maybe_setup_simulated_fault()` 能在某个 rank 上模拟一次故障（延迟若干秒后杀掉或 hang），用于演练。

step 时间告警是同一件事的应用层版本：每个 rank 记录 step 的计算时间与集合通信等待时间（第八章第 2 节），超过阈值上报；它不杀进程，但能在 straggler 阶段就发出信号，比等到超时早得多。

## 四、重启：torchrun、elastic agent 与 rendezvous

### 1. 从 `torchrun` 到 agent 的调用链

`torchrun` 是 `torch/distributed/run.py` 的 `main()`：`get_args_parser()` 解析 `--nnodes`、`--nproc-per-node`、`--rdzv-backend`、`--rdzv-endpoint`、`--rdzv-id`、`--rdzv-conf`、`--max-restarts`、`--monitor-interval`、`--standalone` 等参数，`config_from_args()` 把它们变成 `torch/distributed/launcher/api.py` 的 `LaunchConfig`，`elastic_launch` 调用 `launch_agent()`：创建 rendezvous handler，构造 `WorkerSpec`（入口、每节点进程数、rdzv handler、`max_restarts`、`monitor_interval`），实例化 `torch/distributed/elastic/agent/server/local_elastic_agent.py` 的 `LocalElasticAgent`，调 `agent.run()`。

**每个节点一个 agent，agent 管本节点的 worker 进程**。agent 之间不直接通信，只通过 rendezvous 后端（一个共享的 store）协调。这个结构决定了重启的粒度：一个 worker 挂了，**它所在节点的 agent 会杀掉本节点全部 worker，其他节点的 agent 通过 rendezvous 得知并跟着重启自己的 worker**——因为 NCCL communicator 是全局的，少了一个成员其他成员的下一次集合通信都会失败或超时，与其等它们各自超时，不如统一重启。

### 2. agent 的主循环与 `--max-restarts`

`torch/distributed/elastic/agent/server/api.py` 的 `SimpleElasticAgent._invoke_run()` 是核心循环：

```text title="SimpleElasticAgent._invoke_run 的主循环"
_initialize_workers(worker_group)           ← _rendezvous() 拿到 group_rank / world_size / store，_start_workers() 拉起进程
while True:
    sleep(monitor_interval)                 ← 默认 0.1 s
    result = _monitor_workers(worker_group) ← LocalElasticAgent 里检查每个子进程的存活与退出码
    SUCCEEDED   → _exit_barrier()，返回
    UNHEALTHY / FAILED
        remaining_restarts > 0 → remaining_restarts -= 1；_restart_workers()（= _stop_workers + _initialize_workers）
        否则                  → _stop_workers()，返回 FAILED
    HEALTHY
        rdzv_handler.num_nodes_waiting() > 0 → 有新节点在等着加入：_restart_workers()（成员变化不计入 restarts）
```

**说明**：

1. `--max-restarts` 默认是 **0**：不加它，任何一个 worker 挂掉整个任务就结束，"torchrun 自动重启"必须显式打开。
2. 重启计数是 agent 本地的：每个 agent 各自数自己的 `_remaining_restarts`，通过 rendezvous 同步的是"要不要重新集合"而不是"还剩几次"。
3. "有新节点在等"也触发重启——这就是弹性的入口：`--nnodes=min:max` 时，一个节点退出后其余节点在 min 以上仍可继续，一个节点回来后大家重启一次把它接进来。

重启后的进程能拿到一些环境变量（`local_elastic_agent.py` 的 `_start_workers()` 设置）：`TORCHELASTIC_RESTART_COUNT`（第几次重启）、`TORCHELASTIC_MAX_RESTARTS`、`TORCHELASTIC_RUN_ID`，以及照常的 `RANK / LOCAL_RANK / WORLD_SIZE / MASTER_ADDR / MASTER_PORT / GROUP_RANK`。**训练脚本不需要知道自己是不是被重启的**——它只需要"启动时若有 checkpoint 就加载"这一条逻辑，这是所有自动重启方案对应用代码的唯一要求。[第十章](#十train-ledger算有效训练时间演练四类故障)的 `chaos/kill_rank.py` 用 `TORCHELASTIC_RESTART_COUNT` 决定只在第一次运行时制造故障。

### 3. rendezvous：c10d / etcd 后端、`min:max` 与四个超时

rendezvous 回答一个问题：**这一轮参与训练的是哪些节点，各自的 group_rank 是多少，共用哪个 store**。`torch/distributed/elastic/rendezvous/` 下：

- `api.py`：`RendezvousHandler` 抽象（`next_rendezvous()` 返回 `RendezvousInfo`：store、rank、world_size、bootstrap store 信息）、`RendezvousParameters`、`RendezvousHandlerRegistry`；
- `dynamic_rendezvous.py`：`DynamicRendezvousHandler`，真正的算法。状态 `_RendezvousState`（参与者、等待列表、冗余列表、round、是否完成/关闭、各节点最后心跳）存在后端里；`_DistributedRendezvousOpExecutor.run()` 驱动 `_RendezvousJoinOp`、`_RendezvousExitOp`、`_RendezvousCloseOp`、`_RendezvousKeepAliveOp` 这几个操作，每一步先 `sync()` 从后端拿最新状态、算下一个 `_Action`（加入参与者 / 加入等待列表 / 标记完成 / 睡一会再看……）、写回；
- `c10d_rendezvous_backend.py` 的 `C10dRendezvousBackend`：后端用 PyTorch 自己的 `TCPStore`（也支持 `FileStore`），`--rdzv-backend=c10d --rdzv-endpoint=host:port`，rank 0 所在节点起 store，**不需要额外服务**；
- `etcd_rendezvous_backend.py` 的 `EtcdRendezvousBackend`：后端用 etcd，适合 store 节点自己也可能坏的场景（c10d 的 TCPStore 在 host 节点挂掉时整个 rendezvous 不可用；etcd 是高可用的）；`etcd_rendezvous.py` 是旧的独立实现；
- `static_tcp_rendezvous.py`：`--rdzv-backend=static`（默认值），固定 `MASTER_ADDR/PORT`，不支持弹性。

`--nnodes=min:max` 由 `run.py` 的 `parse_min_max_nnodes()` 解析，进入 `RendezvousSettings` 的 `min_nodes / max_nodes`。`_RendezvousJoinOp` 的规则有三条：

1. 参与者达到 `max_nodes`，立即完成；
2. 达到 `min_nodes` 但未到 `max_nodes`，从达到 min 的时刻起再等 `last_call` 超时（默认 30 秒，`RendezvousTimeout` 的 `_DEFAULT_TIMEOUTS`），期间有新节点来就接纳，超时后以当前成员完成；
3. 一直不到 min，等 `join` 超时（默认 600 秒）后失败。

另两个超时是 `close`（30 秒）与 `heartbeat`（5 秒，一次心跳操作的时限）：节点用 `_keep_alive()` 每 `keep_alive_interval`（默认 5 秒）更新一次自己在状态里的时间戳，`_sanitize()` 把超过 `keep_alive_interval × keep_alive_max_attempt`（默认 5 × 3 = 15 秒）没有心跳的节点从参与者里剔掉。这四个值通过 `--rdzv-conf join_timeout=…,last_call_timeout=…` 调整。完成的那一刻 `_mark_rendezvous_complete()` 把参与者排序后依次编号，这就是各节点的 `group_rank`。

![_RendezvousState 在节点掉线前后的变化与各 agent 的快照](/img/in-post/fault-tolerance-rendezvous-state.svg)

**说明**：

- 例子取 `min_nodes` = 2、`max_nodes` = 4，三个节点 n0、n1、n2；黄格是与左边一列不同的字段，心跳写成相对秒数。
- ② 里 n2 的心跳过期，被 `_sanitize()` 移出；n0 的 worker 已经先失败、agent 先一步重启（`--max-restarts` ≥ 1），`_RendezvousExitOp` 把它移出 `participants`，再进入时这一轮仍是 `complete`，只能排进 `wait_list`。n1 看到 `num_nodes_waiting()` > 0，也会重启。
- ③ 里 n1 退出后 `participants` 变空，`complete` 置回 False、`round` 加 1；n0、n1 重新加入，序号先都记 0，达到 `min_nodes` 时才设 `deadline`，完成那一刻再统一编号。
- 每个 agent 只改自己的 `_state` 快照。写回时带着令牌 `_token`：c10d 用 `compare_set` 比对上一版状态，etcd 用 `prevIndex` 比对版本号；比对失败的一方丢掉本地改动，在新状态上重算下一个 `_Action`。

把 `_RendezvousJoinOp` 的分支与四个超时画在一起（每次 `sync()` 后重新走一遍判断）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：rendezvous 的分支与四个超时：到 max 立即完成，到 min 后再等 last_call，join 超时则 FAILED
flowchart TB
    S["<b>节点启动 / 重启</b><br/>• _RendezvousJoinOp 写入参与者列表<br/>• 每 5 s _keep_alive 刷新心跳"] --> Q1{"参与者数 ≥ max_nodes？"}
    Q1 -->|"是"| DONE["<b>完成</b><br/>• complete = True，分配 group_rank / world_size / store<br/>• worker 运行中，_sanitize 剔除 15 s 无心跳的节点"]
    Q1 -->|"否"| Q2{"参与者数 ≥ min_nodes？"}
    Q2 -->|"是"| LC["<b>last_call 等待</b><br/>• 从达到 min 起等 last_call（默认 30 s）<br/>• 期间新节点可继续加入"]
    LC -->|"又有节点来"| Q1
    LC -->|"last_call 超时"| DONE
    Q2 -->|"否，未到 join 超时：sleep 后 sync() 再看"| Q1
    Q2 -->|"否，join 超时（默认 600 s）"| FAIL["<b>RendezvousTimeoutError</b><br/>agent 返回 FAILED"]
    DONE -->|"num_nodes_waiting > 0：有新节点在等"| RS["<b>agent _restart_workers()</b><br/>• 成员变化不计入 max_restarts<br/>• 参与者全部退出后 round += 1"] --> S
    classDef ok fill:#e8f5e9,stroke:#2e7d32;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef wait fill:#fff8e1,stroke:#f9a825;
    class DONE ok;
    class FAIL bad;
    class LC wait;
```

`last_call` 是 T_r 里一个容易被忽视的固定开销：**弹性模式下每次重启至少多等 30 秒**，等"可能还有节点要来"。集群规模确定、不打算弹性时把 `min:max` 设成相等，达到 max 立即完成，省掉这 30 秒。

> [!NOTE] Java 经验参照：rendezvous 与 ZooKeeper 式的成员管理
>
> rendezvous 做的事，和用 ZooKeeper / etcd 管一组进程的成员关系很像：成员写在一个共享存储里，每个成员定期续约（`_keep_alive()` 相当于临时节点的心跳），续约超时就被摘掉，成员变化后所有人拿到新的一轮配置（`round` 相当于一个版本号）。不一样的有两处：**它不选主**——谁是 rank 0 是 rendezvous 完成时按节点排序顺次编号的结果，没有竞选过程；**默认后端不是高可用的**——c10d 把状态放在 rank 0 节点的 `TCPStore` 里，这个节点挂了整个 rendezvous 就不可用，所以才另有 etcd 后端。也正因为它没有多数派约束，防脑裂要靠别的机制：[第六章](#六弹性训练torchft-的副本组模型)里 torchft 的 quorum 才加上了"参与者必须超过活着的一半"这一条。

### 4. 一次 torchrun 重启的时间账

把 T_r 拆开（数字是量级，非实测）：

| 阶段 | 量级 | 省它的办法 |
|---|---|---|
| agent 发现 worker 退出 | &lt; 1 s | `monitor_interval` 默认 0.1 s |
| 杀掉本节点其余 worker（SIGTERM → 等待 → SIGKILL） | 秒级 | — |
| rendezvous：写状态、等其他节点、last_call | 5–40 s | min == max<br/>c10d 后端<br/>调 `last_call_timeout` |
| 拉起新进程：Python 解释器、import torch 与框架 | 10–30 s | 镜像与依赖放本地盘 |
| CUDA context、加载 kernel、TE/Triton JIT | 10–60 s | 预编译 kernel 缓存 |
| `init_process_group` + 各并行组的 NCCL communicator（TP/PP/DP/CP/EP 每组一个，每个要 bootstrap 与拓扑探测） | 20 s–数分钟 | 减少进程组数量<br/>NCCL 的懒初始化让第一次通信才建 comm（把成本挪到 T_l 之后） |
| 数据集索引、tokenizer、数据加载器 worker 进程 | 10–60 s | 索引预先建好并缓存 |
| 坏节点要换掉时：等调度器补一个节点 | 取决于集群 | 作业里预留热备节点（第五章） |
| **合计（不含等节点）** | **2–5 分钟** | |

Table: 一次 torchrun 重启的时间账（数字是量级，非实测）

![一次 hang 的三种恢复路径在同一条分钟轴上（时长取第二章的假设值）](/img/in-post/fault-tolerance-restart-lanes.svg)

千卡下最不可控的是 NCCL communicator 初始化：进程组越多、成员越多越慢，且任何一个 rank 慢都拖住所有人。这一项加上进程和 CUDA 的固定开销，是"重启至少几分钟"的来源。torchrun 还有两件事不管：hang 只能等 NCCL 超时，坏节点没有人顶上。下一章的作业内重启补的就是这两件。

## 五、作业内重启

### 1. 作业内重启省哪一段，不省哪一段

一次训练作业是调度器分给它的一组节点。**作业内重启（in-job restart）** 指这组节点不还给调度器：NVRx 的 `ft_launcher` 终止全部 worker 进程，把坏节点排除，用作业里预先多要的热备节点（hot spare）顶上，再拉起新进程，从最近完成的 checkpoint 恢复。

它和上一章的 torchrun 重启一样**重建全部进程**。NVRx 的文档写明不保留失败 worker 的模型和优化器内存，也不保证固定的重启时延。省下的时间在别处：

| 一次故障里的一段 | torchrun 重启 | 作业内重启 | 省不省 |
|---|---|---|---|
| hang 的检测 | 等 NCCL watchdog，默认 10 分钟 | 第三章的 section 超时，可以设到 2 分钟 | 省 |
| 换掉坏节点 | 没有热备：少一个节点继续，或等调度器补一个 | 热备节点已经在作业里等着 | 省 |
| 等其他节点加入 | `min < max` 时 `last_call` 默认 30 秒 | `last_call` 默认 1 秒 | 省 |
| 拉起进程、import、CUDA context | 全部重做 | 全部重做 | 不省 |
| NCCL communicator 初始化 | 全部重做 | 全部重做 | 不省 |
| 读 checkpoint、回退重算 | 要 | 要 | 不省 |

Table: 作业内重启相对 torchrun 重启省下的时间

### 2. 参与的四个对象

- **`ft_launcher`**：每个节点一个，是 `torchrun` 的替代品。里面的 `LocalElasticAgent` 管本节点的 worker 进程，本章的每一步都由它发起。
- **`RankMonitorServer`**：每个 local rank 一个独立 CPU 进程，发现心跳或 section 超时就杀掉这个 rank（[第三章](#三三类故障与检测手段矩阵)）。它把 hang 变成 agent 能看见的进程退出。
- **rendezvous store**：一个 `TCPStore`，由 `--rdzv-endpoint` 指定的节点持有。各节点的 agent 不直接通信，只读写这里的键。
- **热备节点**：同样运行 `ft_launcher`，但没有训练进程，agent 停在 rendezvous 里等下一轮打开。

热备节点的数量由 `--nnodes=MIN:MAX` 定，它的含义和 torchrun 不同：**`MIN` 是参与训练的节点数，固定不变；`MAX − MIN` 是热备节点数**。world size 恒等于 `MIN × nproc_per_node`，并行度不用改，checkpoint 也不用重分片。

```bash title="作业内重启的启动命令（示意）：6 个训练节点加 2 个热备"
# 在 8 个节点上各执行一次；48 个 worker 参与训练
ft_launcher --nnodes=6:8 --nproc-per-node=8 \
  --rdzv-backend=c10d --rdzv-endpoint=$HOST:29500 --rdzv-id=$JOB_ID \
  --max-restarts=10 \
  --ft-rank-section-timeouts=setup:900,step:120,checkpointing:600 \
  --ft-rank-out-of-section-timeout=180 \
  --ft-checkpoint-iteration-file=$CKPT/latest_checkpointed_iteration.txt \
  pretrain_gpt.py --enable-ft-package --load $CKPT --save $CKPT ...
```

### 3. 一次作业内重启的六步

代码在 NVRx 的 `fault_tolerance/launcher.py` 和 `ft_rendezvous_barrier.py`：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：作业内重启的六步：发现故障、判断还能不能重启、终止 worker 组、健康检查、rendezvous 选出 active 节点、拉起新进程读 checkpoint
flowchart TB
    T["<b>训练中</b><br/>• active 节点的 agent 每 0.3 s 看一次进程<br/>• 热备节点等下一轮打开"]
    A["<b>① 发现故障</b><br/>• 进程退出：agent 直接看到<br/>• hang：RankMonitorServer 超时，SIGKILL 该 rank"]
    B{"② 还能重启吗？"}
    STOP["<b>作业结束</b><br/>• 重启次数用完<br/>• 或连续 3 轮没有新 checkpoint"]
    C["<b>③ 打开下一轮，终止 worker 组</b><br/>• 写 round_done_N+1 = 0，其他节点跟着停<br/>• SIGTERM，15 s 后 SIGKILL<br/>• 等显存降到 512 MB 以下，最多 50 s"]
    D{"④ 本节点健康吗？"}
    BAD["<b>坏节点退出</b><br/>• 不加入这一轮<br/>• unhealthy_count 加 1"]
    E["<b>⑤ rendezvous</b><br/>• 健康节点与热备节点各占一个 slot<br/>• 按 infra rank 排序，前 MIN 个是 active"]
    S["<b>standby</b><br/>• 继续当热备，等再下一轮"]
    F["<b>⑥ 拉起新进程</b><br/>• 重建 CUDA context 与 communicator<br/>• 加载最近完成的 checkpoint"]
    T --> A
    A --> B
    B -->|"不能"| STOP
    B -->|"能"| C
    C --> D
    D -->|"不健康"| BAD
    D -->|"健康"| E
    E -->|"group rank < MIN"| F
    E -->|"group rank ≥ MIN"| S
    F --> T
    classDef run fill:#e8f5e9,stroke:#2e7d32;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef step fill:#e3f2fd,stroke:#1565c0;
    classDef wait fill:#fff8e1,stroke:#f9a825;
    class T,F run;
    class STOP,BAD bad;
    class A,C,E step;
    class S wait;
```

**说明**：

1. **发现故障**：agent 按 `--monitor-interval`（命令行默认 0.3 秒）检查子进程。监视进程每 5 秒检查一次超时，超时就对那个 rank 发 `SIGKILL`，agent 随后看到它退出。
2. **判断还能不能重启**：`--max-restarts` 默认是 0，必须显式给。设了 `--ft-checkpoint-iteration-file` 后，连续 `max_no_progress_cycles`（默认 3）轮没有产生新的 checkpoint 就停止作业，避免一个每次必现的错误把重启次数耗光。
3. **终止 worker 组**：最先发现故障的 agent 写 `round_done_{N+1} = 0`，这个键一出现就表示「第 N+1 轮打开」。其他 active 节点的 agent 在自己的循环里看到它，也终止本节点的 worker；它们没有坏，但**同样消耗一次重启次数**。
4. **健康检查**：`ensure_node_is_healthy()` 在加入之前检查 GPU 与网卡链路，按配置再检查存储。没过的节点抛 `UnhealthyNodeException`，它的 `ft_launcher` 以非零码退出。
5. **rendezvous**：store 所在节点等到有 `MIN` 个健康节点加入；上一轮的 active 节点还没到齐时，再等 `last_call`（1 秒）。然后排序、编号、关闭这一轮。
6. **拉起新进程**：`_start_workers()` 先把新的轮次号发给监视进程，再启动 worker。训练脚本照常走「有 checkpoint 就加载」这条逻辑。

`unhealthy_count` 在整个作业里只增不减。它超过 `MAX − MIN` 时，剩下的健康节点已经凑不够 `MIN` 个，rendezvous 永久关闭，作业结束。

> [!NOTE] 持有 store 的节点是单点
>
> 默认部署里，rendezvous store 在 `--rdzv-endpoint` 指定的那个节点上。坏的正好是它时，store 随 `ft_launcher` 进程一起消失，这一次作业内重启做不成，要靠调度器重新提交作业。NVRx 0.7.1 有一个把 store 放到作业外的控制面 `nvrx-control`，仍标注为实验功能。

### 4. 热备节点顶上坏节点：store 里的键怎样变

「第几轮、谁加入了、谁是几号」全部记在 store 的一组键里（前缀 `ft_rendezvous_barrier:{run_id}`）：

| 键 | 内容 | 谁写 |
|---|---|---|
| `round_done_N` | 不存在：第 N 轮没打开<br/>0：打开，可以加入<br/>1：已关闭，正在训练 | 0 由发现故障的 agent 写<br/>1 由 store 所在节点写 |
| `join_count_N` | 第 N 轮有几个节点加入，原子加一 | 每个加入的节点 |
| `slot_k` | 第 k 个加入者的地址、infra rank、写入时的轮次 | 第 k 个加入者 |
| `slot_k_rank` | 分给第 k 个加入者的 group rank | 先由加入者写 −1，再由 store 所在节点写结果 |
| `unhealthy_count` | 累计多少个节点没过健康检查 | 没过检查的节点 |

Table: 作业内重启的 rendezvous store 里的键

infra rank 是节点在作业里的固定编号，通常取自 SLURM 的进程编号或 `GROUP_RANK`，group rank 是它在这一轮里的编号。下图取 `--nnodes=2:3`、每节点 8 卡：n0 与 n1 训练，n2 热备，store 在 n0 上，n1 的 GPU 出错。

![一个节点被热备顶上：rendezvous store 里的键在三个时刻的值](/img/in-post/fault-tolerance-injob-restart-store.svg)

**说明**：

- 黄格是与左边一列不同的键。`join_count` 每轮一个键，图里只画当前这一轮的。
- ② 里 n2 没有进程要停，先占到 `slot_1`；n0 停完 worker 才来，占 `slot_2`。n1 没过检查，不占 slot。
- `slot_3` 没人重写，还是第 0 轮的值。值里带着轮次号，读的人看到轮次不对就忽略。
- ③ 里 slot 的先后不决定编号：按 infra rank 排序，n0（0）是 group rank 0，n2（2）是 group rank 1。store 所在节点**先写完所有 `slot_k_rank`，最后才把 `round_done_1` 写成 1**，所以任何节点看到 1 时，自己的编号一定已经写好。
- world size 前后都是 16。n1 上的 rank 8–15 换到 n2 上，从 checkpoint 读回自己的分片。

同一个例子按时间排开：

```mermaid
%% 图：作业内重启的时序：n1 的 GPU 出错，n1 打开第 1 轮，n0 停掉 worker 后加入，热备 n2 拿到 group rank 1
sequenceDiagram
    participant B as n1 agent（坏节点）
    participant S as rendezvous store（在 n0 上）
    participant H as n0 agent（健康，持有 store）
    participant P as n2 agent（热备）
    Note over P: 停在 rendezvous，等 round_done_1 出现
    Note over B: worker 退出，重启次数减 1
    B->>S: round_done_1 = 0
    par n1 停 worker
        Note over B: 终止 worker，等显存回收
    and n0 停 worker
        S-->>H: 看到 round_done_1 = 0
        Note over H: 重启次数减 1，终止 worker，等显存回收
    and 热备加入
        S-->>P: 看到 round_done_1 = 0
        P->>S: 健康检查通过，占 slot_1
    end
    B->>S: GPU 检查没过：unhealthy_count + 1，进程退出
    H->>S: 健康检查通过，占 slot_2
    Note over H: 已有 2 个健康节点，n1 没回来，再等 last_call 1 s
    H->>S: 写 slot_1_rank = 1、slot_2_rank = 0
    H->>S: round_done_1 = 1
    S-->>P: group rank 1
    Note over H: 拉起 rank 0–7
    Note over P: 拉起 rank 8–15
    Note over H,P: 新进程建 communicator，读 checkpoint
```

如果坏的只是一个进程、节点本身健康，三个节点都会加入第 1 轮，排序结果和第 0 轮一样：n0、n1 继续训练，n2 仍是热备。

### 5. 与 torchrun 重启的差别

| 维度 | torchrun（第四章） | 作业内重启（`ft_launcher`） |
|---|---|---|
| hang 的检测 | 只有 NCCL watchdog | 每个 rank 一个监视进程，按 section 设超时 |
| 其他节点怎样得知 | 看到 `num_nodes_waiting()` > 0 | 看到 `round_done_{N+1}` 出现 |
| 其他节点跟着重启算不算次数 | 不算，成员变化不计入 `max_restarts` | 算，每个 agent 都减一次 |
| `--nnodes=min:max` | 训练节点数在 min 与 max 之间变，world size 跟着变 | 训练节点数固定为 min，多出来的是热备 |
| 够数之后还等多久 | `last_call` 30 秒 | `last_call` 1 秒，只为等上一轮的 active 节点 |
| 加入前的检查 | 无 | GPU、网卡链路，可选存储 |
| 终止旧进程之后 | 直接进 rendezvous | 先等显存降到 512 MB 以下 |
| 什么时候放弃 | 重启次数用完 | 重启次数用完，或连续 3 轮没有新 checkpoint |
| `TORCHELASTIC_RESTART_COUNT` | 本 agent 已用的重启次数 | 整个作业的轮次号 |

Table: torchrun 重启与作业内重启的差别

### 6. 作业内重启的 T_r 取多少

NVRx 没有公布重启时延，本篇也没有实测。第二章的场景 C 取 $$T_r = 180$$ 秒，这是一个**假设**，由场景 B 的 300 秒推出来：

| 组成 | torchrun 重启（场景 B） | 作业内重启（场景 C） |
|---|---:|---:|
| 停旧进程、拉起新进程、CUDA 与 communicator 初始化、数据集索引 | 180 s | 180 s |
| `last_call` 等待 | 30 s | 约 1 s，忽略 |
| 等一个替换节点 | 90 s | 0，热备已在作业里 |
| **合计 T_r** | **300 s** | **180 s** |

Table: 场景 B 与场景 C 的重启时间怎样拆（全部是假设，非实测）

这笔账也说明了它的边界：没有坏节点、只是一个进程崩掉时，两种重启的 $$T_r$$ 差不多，作业内重启的收益主要在检测那一段。它的代价是热备节点平时空着：6 个训练节点配 2 个热备，就有四分之一的节点不产出。

> [!NOTE] 进程内重启：想再省掉进程重建，现在没有可用的实现
>
> 上表的 180 秒里，解释器、import、CUDA context 和数据集索引在故障前后没有变化。**进程内重启（in-process restart）** 想省的就是它们：不退出进程，只 abort 通信、清掉 GPU 上的训练状态，在原进程里重新进入训练函数。难点在 abort：卡住的 communicator 要能可靠地解开，训练代码的全局状态也要能销毁重建。
>
> 承担这件事的 NVRx `inprocess` 模块不在 0.7.1 里。Megatron Core 0.21.0 还留着 `--inprocess-restart` 参数，但按 `training/inprocess_restart.py` 的代码，导入不到 `nvidia_resiliency_ext.inprocess` 时它只发一条 `In-process restart is not available` 警告，然后原样返回训练函数：**训练照常跑，实际没有任何保护**。用 0.7.1 时不要靠这个参数。

## 六、弹性训练：torchft 的副本组模型

### 1. 问题：卡数变了怎么继续

前两章的重启都假设 world size 不变（弹性重启靠 `min:max`，但重启后仍是所有 rank 一起重建全部进程组）。torchft 换了一个思路：**把数据并行的每个副本当作可独立失败的单元**。一个 DP 副本内部（TP/PP/FSDP 分片）仍是普通的 PyTorch 进程组，不容错；副本之间的梯度 all-reduce 由 torchft 接管，某个副本消失时其余副本用更小的 DP 度继续，消失的副本恢复后从活着的副本拉参数重新加入——**没有全局重启，也没有 checkpoint 加载**（参数直接从邻居拷）。

![torchft 副本组三格：全组 all-reduce、副本 1 掉线缩 quorum、heal 回归](/img/in-post/fault-tolerance-replica-groups.svg)

这个模型的约束是：并行度里必须有一维是"复制"（DDP 或 HSDP 的 replicate 维），且一个副本组不能太大（一个副本组内部任何故障都让整组退出）。拿 Llama 3 在 16K 卡上的配置（TP8/PP16/DP128，序列长 8K，不开 CP）来算：如果 DP 这一维是复制，就有 128 个副本、每个 128 卡，一张卡坏只影响 1/128 的算力。论文的 DP 维用的是 FSDP，参数分片在各个 DP rank 上，没有可以独立退出的副本；要用 torchft，得改成 HSDP，留出一维 replicate。

### 2. Lighthouse 与 quorum（Rust）

torchft 0.3.1 的协调服务 Lighthouse 是 Rust 实现（`src/lighthouse.rs`，二进制入口 `src/bin/lighthouse.rs`，通过 `pyproject.toml` 暴露为 `torchft_lighthouse` 命令），gRPC 接口在 `proto/torchft.proto`：`LighthouseService` 有 `Quorum` 与 `Heartbeat` 两个 RPC，`ManagerService` 有 `Quorum / CheckpointMetadata / ShouldCommit / Kill`。每个副本组的 rank 0 运行一个 `ManagerServer`（`src/manager.rs`，Python 侧类型在 `torchft/_torchft.pyi`）作为副本的代表向 Lighthouse 发心跳和 quorum 请求；副本内其他 rank 通过 `ManagerClient` 找自己的 `ManagerServer`。

三层角色的关系——注意副本组**内部**仍是普通的、不容错的 NCCL 进程组，torchft 只接管副本**之间**的那一维：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：torchft 的三层角色：Lighthouse 算 quorum，每个副本组的 rank 0 是 ManagerServer，副本内部仍是普通 NCCL 进程组
flowchart TB
    LH["<b>Lighthouse（Rust，torchft_lighthouse）</b><br/>• LighthouseService：Quorum / Heartbeat<br/>• 每 quorum_tick_ms 100 ms 跑一次 quorum_compute"]
    subgraph rg0["副本组 0 = 一个 DP 副本"]
        direction TB
        M0["<b>rank 0：ManagerServer</b><br/>副本代表，发心跳与 quorum 请求"]
        W0["<b>rank 1..k：ManagerClient</b><br/>副本内 TP / PP / FSDP：普通 ProcessGroupNCCL"]
        M0 --- W0
    end
    subgraph rg1["副本组 1 … N-1（结构相同）"]
        direction TB
        M1["rank 0：ManagerServer"]
        W1["<b>rank 1..k：ManagerClient</b><br/>普通 ProcessGroupNCCL"]
        M1 --- W1
    end
    LH <-->|"Heartbeat（超时 5 s）<br/>Quorum RPC"| M0
    LH <-->|"Heartbeat / Quorum"| M1
    rg0 <-.->|"副本间梯度 all-reduce<br/>torchft 可重配置进程组，随 quorum_id 重建<br/>heal 时经 HTTP / PG transport 拉参数"| rg1
    classDef svc fill:#fff8e1,stroke:#f9a825;
    classDef mgr fill:#e3f2fd,stroke:#1565c0;
    classDef wk fill:#f5f5f5,stroke:#616161;
    class LH svc;
    class M0,M1 mgr;
    class W0,W1 wk;
```

`LighthouseOpt` 四个参数：`--min_replicas`（多少副本才成 quorum）、`--join_timeout_ms`（默认 60000：等还在心跳但没来参加的副本多久）、`--quorum_tick_ms`（默认 100：多久检查一次）、`--heartbeat_timeout_ms`（默认 5000：多久没心跳算死）。`quorum_compute()` 是核心规则，按下面的顺序逐条判断，谁先命中就按谁的结果返回：

| 顺序 | 判断 | 结果 |
|---:|---|---|
| 0 | 先算两个集合：<br/>`healthy_replicas` = 最近 `heartbeat_timeout_ms` 内有心跳的副本<br/>`healthy_participants` = 其中已经发了 quorum 请求（"我准备进入下一步"）的副本 | 后面每一条都在这两个集合上判断 |
| 1 | 上一轮 quorum 存在，且它的全部成员都还在 `healthy_participants` 里 | **Fast quorum**：立即以当前候选者成立，不等任何人 |
| 2 | `healthy_participants` 少于 `min_replicas` | 不成立，继续等 |
| 3 | `healthy_participants` 不超过 `healthy_replicas` 的一半 | 不成立：防脑裂，必须有超过一半活着的副本来参加 |
| 4 | 还有活着但没来参加的副本，且距第一个参加者加入不到 `join_timeout_ms` | 不成立：先留一段时间给这些 straggler |
| 5 | 以上都不拦 | 成立：成员列表按 `replica_id` 排序后广播 |

Table: Lighthouse `quorum_compute()` 的判定顺序

第 1、5 条成立之后，`_quorum_tick()` 只在成员与上一轮不同、或有参与者报告过 commit 失败时把 `quorum_id` 加一；稳态的 fast quorum 成员不变，`quorum_id` 也不变，Manager 不重建进程组。

还有一条贯穿全表的过滤：只要上一轮 quorum 存在、且任一参与者带 `shrink_only`，候选成员就先被过滤成上一轮成员的子集——只缩不扩。

**Fast quorum 那一条决定了稳态开销**：没人掉线时每一步的 quorum 都走快速路径，不用等任何超时。**等 straggler 那一条决定了掉线后的恢复延迟**：一个副本死了、心跳还没超时的那几秒里，其余副本被这一条拦着等它；心跳一超时（默认 5 秒）它就不再算"活着"，"活着的都来了"随之成立，新 quorum 立刻形成；`join_timeout_ms`（默认 60 秒）是这段等待的上限。算 T_d 还要加上前面一段：其余副本得先从坏掉的那次副本间 all-reduce 里出来。对端进程死了、连接断开，通常很快报错；对端卡住不动，就要等到副本间进程组的超时（torchtitan 推荐 60 秒）。所以 torchft 的 T_d 从几秒到一分多钟不等。`_quorum_tick()` 每 100 ms 调一次 `quorum_compute()`。

`src/manager.rs` 的 `ManagerServer` 收到 Lighthouse 的 quorum 后算出本副本的 `ManagerQuorumResponse`：`replica_rank / replica_world_size`（在新 quorum 里的位置）、`max_step`（参与者中最大的 step）、`heal`（本副本的 step 落后于 max_step 或 step 0 需要同步 → 需要从别人拉参数）、`recover_src_replica_rank / recover_src_manager_address`（从谁拉）、`recover_dst_replica_ranks`（要给谁发）、`reconfigure_handles`（新 quorum 里每个副本的进程组句柄，按 `replica_rank` 排好序）。恢复源的分配在这里做：处于 max_step 的副本排成 `up_to_date` 列表，第 i 个落后副本取其中第 `(i + group_rank) % len` 个，副本组内不同 rank 从不同的副本拉，分摊带宽。

### 3. Manager：`start_quorum` / `allreduce` / `should_commit`

Python 侧 `torchft/manager.py` 的 `Manager` 是训练循环看到的全部接口。它的构造参数就是这套机制的全部旋钮，最重要的几个：

| 构造参数 | 默认值 | 作用 |
|---|---|---|
| `pg` | 必填 | 一个支持 `reconfigure()` 的进程组：torchft 自己的（见本节末），或以 `enable_reconfigure=True` 创建的原生进程组 |
| `min_replica_size` | 必填 | 成 quorum 至少要几个副本 |
| `use_async_quorum` | `True` | quorum 在后台线程里算，与前向重叠 |
| `timeout` | 60 s | 集合通信、`should_commit` RPC、checkpoint 传输的默认超时 |
| `quorum_timeout` | 60 s | 等 quorum 完成的超时，要长于一个 step；文档说明 LocalSGD / DiLoCo 下可能要设到 1 小时量级 |
| `world_size_mode` | `DYNAMIC` | `DYNAMIC`：用上全部可用副本，梯度按副本数归一化<br/>`FIXED_WITH_SPARES`：活跃副本固定为 `min_replica_size`，多出来的备用副本贡献零梯度 |
| `checkpoint_transport` | `HTTPTransport` | heal 时怎么把 state dict 送给落后的副本；另有 `PGTransport` 走进程组 |
| `replica_id` · `lighthouse_addr` | 无 · 取环境变量 `TORCHFT_LIGHTHOUSE` | 本副本的标识与 Lighthouse 地址，都只有副本组的 rank 0 用 |
| `heartbeat_interval` | 100 ms | 向 Lighthouse 发心跳的间隔 |
| `max_retries` | `None`（无限重试） | 连续多少次 `should_commit` 失败就抛异常 |

Table: `Manager` 的关键构造参数（torchft 0.3.1）

一个 step 的三次交互：

- **`start_quorum()`**：在前向之前调（`torchft/optim.py` 的 `OptimizerWrapper.zero_grad()` 就是调它）。它把 `_async_quorum()` 提交到单线程 executor，`use_async_quorum=True` 时立刻返回让前向先跑，quorum 在后台算。`_async_quorum()` 向 `ManagerServer` 发 `_quorum()`，请求里带上本进程组的句柄 `get_reconfigure_handle()`（标识、rendezvous store 地址、global rank）；拿到结果后若 `quorum_id` 变了，就用 Lighthouse 收齐的那组句柄调 `self._pg.reconfigure(opts)` **重建副本间进程组**，自己的句柄排在第几个，新的 rank 就是几；随后重置 Flight Recorder 的记录路径；若 `heal`，在专用的 recovery stream 上从 `recover_src` 拉 checkpoint（`_checkpoint_transport.recv_checkpoint()`），存为 `_pending_state_dict`，等安全时刻再 `_apply_pending_state_dict()`；若 `recover_dst_replica_ranks` 非空，把自己的 state dict 发给它们。
- **`allreduce(tensor)`**：DDP 的 comm hook 调它（`torchft/ddp.py` 的 `DistributedDataParallel._comm_hook` → `state.allreduce(bucket.buffer())`）。它先等 quorum future，若本 step 已经 `errored()` 则返回一个不做事的 `_DummyWork`；否则在重配置过的进程组上发 all-reduce，`wrap_future()` 把结果按 `num_participants()` 归一化，**任何异常被捕获并记进 `report_error()` 而不抛出**——一个副本挂掉时其他副本的 all-reduce 会失败，但训练循环不崩，只是这一步作废。`should_quantize=True` 时走 `torchft/collectives.py` 的 `allreduce_quantized()`（Triton 实现的量化 all-reduce）。
- **`should_commit()`**：反向之后、optimizer step 之前调（`OptimizerWrapper.step()` 只在它返回 True 时真正 step）。它同步 recovery stream、检查进程组有没有错、若在 healing 就应用 pending state dict，然后把"本 rank 这步是否成功"（有足够副本且没错）发给 `ManagerServer`，`ManagerServer` 在副本内做一致性决定：**副本内任一 rank 失败则整个副本这步不提交**。返回 True 时 `_step += 1`、`_batches_committed += num_participants()`；`max_retries` 次连续失败则抛异常。

一个 step 里这三次交互与前向反向的重叠关系（`use_async_quorum=True`；heal 分支只在本副本落后时走）：

```mermaid
%% 图：一个 step 里 Manager 与 Lighthouse 的三次交互：start_quorum 与前向重叠，quorum_id 变了就重建进程组，落后则 heal
sequenceDiagram
    participant T as 训练循环 / OptimizerWrapper
    participant M as Manager (Python)
    participant S as ManagerServer (副本 rank 0)
    participant L as Lighthouse
    participant P as 恢复源副本
    T->>M: zero_grad() → start_quorum()
    Note over M: _async_quorum() 提交到后台线程，立即返回
    par 前向与 quorum 重叠
        T->>T: forward 先跑
    and
        M->>S: _quorum(step, reconfigure_handle)
        S->>L: Quorum RPC（副本代表）
        L-->>S: Quorum(quorum_id, 成员列表)
        S-->>M: replica_rank / max_step / heal / recover_src / reconfigure_handles
        Note over M: quorum_id 变了 → pg.reconfigure() 重建副本间进程组
    end
    opt heal：本副本 step 落后于 max_step
        M->>P: recv_checkpoint()（HTTPTransport / PGTransport，recovery stream）
        P-->>M: state_dict → 存为 _pending_state_dict
    end
    T->>M: backward 中 comm hook → allreduce(grad)
    Note over M: 先等 quorum future，出错则 report_error() 并返回 _DummyWork
    M-->>T: 按 num_participants() 归一化的梯度
    T->>M: step() → should_commit()
    Note over M: 同步 recovery stream，healing 则 _apply_pending_state_dict()
    M->>S: should_commit(本 rank 这步是否成功)
    Note over S: 副本内任一 rank 失败 → 整个副本这步不提交
    S-->>M: True / False
    M-->>T: True 才 optimizer.step()，_step += 1
```

{% include anim.html name="fault-tolerance-and-elastic-training-quorum-heal-steps" title="副本 1 掉线到 heal 回归的逐步演示（缩小为 3 个副本、标量参数 w）" %}

进程组类都在 `torchft/process_group.py`：

- `ProcessGroup` 基类在 PyTorch 的接口上增加了 `set_rank_info()` / `get_reconfigure_handle()` / `reconfigure()` / `abort()` / `errored()` / `shutdown()`；
- `ProcessGroupWrapper` 包一个真实后端，并在 `reconfigure()` 时把它 abort 掉再重建；
- `ProcessGroupGloo` / `ProcessGroupNCCL` / `ProcessGroupXCCL` 是对应的后端实现；
- `ProcessGroupBaby*`（`ProcessGroupBabyNCCL` 等）把后端放进**子进程**——NCCL 的 abort 可能卡住或搞坏 CUDA context，放在子进程里坏了就杀掉重开，张量用共享内存传；
- `ManagedProcessGroup` 让 FSDP / HSDP 这类不走 comm hook 的代码也能用 torchft：它的 `allreduce()` 直接调 `manager.allreduce()`，`size()` 返回 `manager.num_participants()`；
- `ErrorSwallowingProcessGroupWrapper` 与 `FakeProcessGroupWrapper` 用于测试与故障注入。

### 4. 恢复：从邻居拉参数而不是从存储读

healing 用 `torchft/checkpointing/` 的 `CheckpointTransport`：`HTTPTransport` 在恢复源上起 HTTP 服务、恢复方按 `checkpoint_metadata` 拉取 state dict；`PGTransport` 用一个临时进程组直接传张量（支持 DTensor 的 `_DTensorMeta`）。传的是 `Manager.state_dict()` 与用户通过 `register_state_dict_fn()` 注册的全部 state dict（模型、优化器、以及 `_manager_state_dict()` 里的 step 与 batches_committed）。这就是 T_l 的另一种形态：不是从并行文件系统读 6 TB，而是从同一集群里的另一台机器拷一份副本的分片——带宽是节点间网络，时间是秒到几十秒。

torchft 不取代周期性 checkpoint（全部副本同时坏、或整个任务被抢占时仍需要它），`Manager` 的文档明确要求把 `Manager.state_dict()` 一起存进周期 checkpoint，否则恢复后 step 计数不一致。

### 5. 与 DDP / HSDP 的配合，以及 torchtitan 的 `experiments/torchft/`

DDP 路径最简单：`torchft.DistributedDataParallel(manager, module)`（`torchft/ddp.py`，继承 `torch.nn.parallel.DistributedDataParallel`，用 `manager` 做 comm hook 的 state）、`torchft.Optimizer`（`OptimizerWrapper`）、`torchft/data.py` 的 `DistributedSampler`（按 `num_replica_groups × replica_rank` 切数据，让副本组之间不重复）。仓库根目录的 `train_ddp.py` 是完整示例，README 给出了单机两副本组的启动方式：先 `torchft_lighthouse --min_replicas 1 --quorum_tick_ms 100 --join_timeout_ms 10000`，再在两个 shell 里以 `REPLICA_GROUP_ID=0/1`、`NUM_REPLICA_GROUPS=2`、`TORCHFT_LIGHTHOUSE=http://localhost:29510` 各起一个 `torchrun --nnodes=1 --nproc_per_node=1`。

HSDP 路径是 torchtitan 0.5.0 的 `torchtitan/experiments/torchft/`，四个文件各管一件事。

**1、`manager.py`：把 torchft 的 Manager 包成 torchtitan 的一个组件。** `TorchFTManager` 是一个 `Configurable`，配置类 `TorchFTManager.Config` 有 `enable / process_group（gloo|nccl|mccl，默认 gloo）/ process_group_timeout_ms / timeout_ms / replica_id / group_size / min_replica_size / semi_sync_method / use_async_quorum`。`enable=True` 时它构造 `torchft.Manager(pg=..., min_replica_size, use_async_quorum=..., replica_id=f"torchtitan_ft_{replica_id}", timeout=...)`（用了 `semi_sync_method` 时 `use_async_quorum` 一律为 False），并建一个 `ManagedProcessGroup` 注册为 `"dp_replicate"`。`get_dp_info(dp_degree, dp_rank)` 把数据加载器看到的 DP 度扩成 `dp_degree × group_size`、rank 偏移 `dp_degree × replica_id`——**每个 torchtitan 实例只知道自己副本组内的 FSDP 分片维，副本维由 torchft 提供**。`maybe_set_all_reduce_hook()` 给每个 `FSDPModule` 的参数组装上 `_all_reduce_hook`，把 reduce-scatter 之后的梯度在 `replicate_pg` 上再做一次 `all_reduce(AVG)`——这就是 HSDP 的副本维 all-reduce，只是走了可重配置的进程组。

**2、`optimizer.py`：把优化器的两个调用点接到 quorum 上。** `TorchFTOptimizersContainer` 继承 torchtitan 的 `OptimizersContainer`，在 `zero_grad()` 里调 `start_quorum()`，在 `step()` 里先问 `should_commit()`；外面一层 `TorchFTOptim` 在 loss 或梯度范数不是有限值时调 `report_error()`，让这一步作废而不是让进程崩掉。

**3、`checkpoint.py`：决定谁来存周期 checkpoint。** `TorchFTCheckpointManager` 让 replica_id 最小的存活副本负责保存（README 说明），并管理一个 `_ft_folder()` 存 torchft 自己的状态。

**4、`trainer.py`：把上面三件装进训练循环。** `FaultTolerantTrainingEngine` 用 `fault_tolerance.build()` 构造 `TorchFTManager`，装上 all-reduce hook 和优化器；`FaultTolerantTrainer` 用 `maybe_semi_sync_training()` 上下文包住训练循环。配置在 `torchtitan_recipes/torchft/llama3.py`，每个副本组一个 recipe 函数：`llama3_torchft_replica_0()` 与 `llama3_torchft_replica_1()`。

README 的例子是 8 卡单机两副本组、每组 FSDP 4 卡：先起 Lighthouse，再起两个 torchtitan 实例，分别选 `CONFIG=llama3_torchft_replica_0` 与 `CONFIG=llama3_torchft_replica_1`。副本号、副本组数、FSDP 分片数都写在 recipe 里，不走命令行参数。

> [!NOTE] 仓库自带的 recipe 不是每步同步
>
> 这两个 recipe 设了 `semi_sync_method="diloco"`、`sync_steps=10`：两个副本组每 10 步才同步一次，quorum 也只在同步步计算（下一节）。要得到上面讲的「每步 quorum、每步副本间 all-reduce」，得自己写一个 `semi_sync_method=None` 的 recipe，[第十章](#十train-ledger算有效训练时间演练四类故障)的演练 4 就是这样做的。

副本间和副本内有两套超时，长短必须排好，否则副本间的一次超时会先触发副本内的 watchdog，把整个副本组杀掉。README 推荐的顺序是：

| 超时 | 推荐值 | 管什么 |
|---|---:|---|
| `fault_tolerance.process_group_timeout_ms` | 60 s | 副本间 all-reduce 卡住多久算出错，torchft 接住并作废这一步 |
| `comm.train_timeout_seconds` | 120 s | 副本内的 NCCL 进程组；到这一步就是 watchdog 终止进程 |
| `comm.init_timeout_seconds` | 180 s | 同上，用于初始化阶段 |
| `TORCHFT_TIMEOUT_SEC` | 180 s | 一次 Manager 操作的总时限 |
| `TORCHFT_QUORUM_TIMEOUT_SEC` | 3600 s | 等 quorum 的时限，要盖住补一个节点的时间 |

Table: torchtitan README 推荐的超时顺序（自上而下变长）

### 6. LocalSGD / DiLoCo 在容错语境下的位置

`torchft/local_sgd.py` 提供两个上下文管理器。`LocalSGD(manager, model, optimizer, sync_every)`：副本各自训练 `sync_every` 步，然后对参数做一次 all-reduce 平均；quorum 只在每 `sync_every` 步算一次，期间任何副本失败都让这 `sync_every` 步作废并重算 quorum。`DiLoCo(manager, model_fragments, inner_optimizer, outer_optimizer, sync_every, ...)`：实现 DiLoCo（Douillard et al. 2023）与 Streaming DiLoCo（2025）——各副本用内层优化器本地训练，每 `sync_every` 步把"伪梯度"（全局参数与本地参数之差）all-reduce 后交给外层优化器，Streaming 版本把模型分成 fragment 错开同步；它在 CPU 上保留一份参数备份（`backup_device`），同步失败时回退到上一次同步的参数。

它们在容错语境下的意义是：**把副本之间的同步频率从每步一次降到每几十几百步一次**，于是副本间进程组的重配置、quorum、甚至跨数据中心的慢链路都变得可以承受。torchtitan 的 `semi_sync_method = "local_sgd" | "diloco"` 就是走这条路（`maybe_semi_sync_training()`，此时 `use_async_quorum=False`，quorum 在同步步里算，训练等它算完）。代价是算法层面的：LocalSGD/DiLoCo 与同步 SGD 不是同一个优化过程，收敛性要单独验证——这超出本系列范围，本篇只指出它们在容错光谱上的位置：同步训练 + torchft 是"每步都要 quorum"，DiLoCo + torchft 是"每 H 步一次 quorum"，后者对故障的容忍度更高、对算法的改动也更大。

`toys/09_ft_toys.py` 的 `elastic` 子命令用 3 个进程模拟这套机制（注意：这是机制的模拟——quorum、按副本数归一化、heal 从邻居拉参数三件事是真实行为，协调走共享文件而不是 Lighthouse）：

```text
step 0: quorum=[0, 1, 2]  rank0 w=-0.2000
step 1: quorum=[0, 1, 2]  rank0 w=-0.3800
step 2: quorum=[0, 1, 2]  rank0 w=-0.5420
step 3: quorum=[0, 2]     rank0 w=-0.6878   # 副本 1 掉线，DP 度 3→2
step 4: quorum=[0, 2]     rank0 w=-0.8190
rank 1: step 5 heal，从 rank 0 拉参数 w=-0.8190
step 5: quorum=[0, 1, 2]  rank0 w=-0.9371
收尾：三副本 w = ['-0.9371', '-0.9371', '-0.9371']  最大差 = 0.00e+00
```

掉线期间梯度按 2 个副本归一化继续；回归副本的 heal 只复制一份参数，之后三副本完全一致。

### 7. 代价与边界

torchft 不是免费的，代价有五处：

- 每步一次 quorum RPC（快速路径下几毫秒，与前向重叠）；
- `allreduce` 多一层 Python wrapper 和 future 回调；
- 进程组重配置时 NCCL communicator 要重建——同一个 T_r 里的大头，但只重建副本维那一个 communicator，其他副本组不受影响；
- `FIXED_WITH_SPARES` 要多养备用副本；
- `DYNAMIC` 模式下副本数变化意味着 global batch 变化，训练配方要能容忍。

`ProcessGroupNCCL` 的 abort 路径在源码里仍带着可能死锁的警告（Baby 进程组就是为它的不可靠而设计的），torchtitan 的集成也放在 experiments 目录里。升级时 Lighthouse 和全部副本要一起换版本：quorum 请求里的进程组句柄是 0.3 才有的字段。它解决的是"DP 副本级"的容错；副本内部（TP/PP/FSDP）的故障仍然要靠前几章的重启。

第四、五、六章的三种恢复方式按故障单元从大到小排列。前两种二选一（都是启动器），第三种可以和其中任何一种叠加：副本组内部仍由 torchrun 或 `ft_launcher` 负责重启。

| 维度 | torchrun 重启 | 作业内重启（NVRx `ft_launcher`） | 副本组弹性（torchft） |
|---|---|---|---|
| 故障单元 | 整个任务：任一 worker 挂，所有节点的 worker 全部重启 | 同左；坏节点由热备节点换掉 | 一个 DP 副本组：坏组退出 quorum，其余组不停 |
| 保留什么 | 节点上的 agent | 节点上的 agent 与监视进程 | 其余副本组的全部状态 |
| 重建什么 | 进程 + CUDA + 全部 NCCL communicator + 数据集 | 同左 | 只重建副本维那一个 communicator（`pg.reconfigure()`） |
| T_d（hang） | NCCL watchdog 600 s | section 超时，示例值 `step` 120 s | 副本间 all-reduce 超时（torchtitan 推荐 60 s）<br/>+ `heartbeat_timeout_ms` 5 s |
| T_r 量级 | 2–5 分钟，另加等替换节点 | 分钟级，不等替换节点（假设 3 分钟） | ≈ 0（其余组不重启；坏组回来时 heal 秒到几十秒） |
| T_l | 从存储加载 checkpoint | 从存储或本地 checkpoint | 从活着的副本拉 state dict |
| world size | `min:max` 之间可变，变了要重分片 | 固定为 `MIN × nproc_per_node`，靠热备节点补位 | 动态：`DYNAMIC` 改 DP 度，或 `FIXED_WITH_SPARES` 养备用副本 |
| 对训练代码的要求 | 启动时有 checkpoint 就加载 | 同左；要 section 超时还得接 `RankMonitorClient` | 并行度必须含 replicate 维<br/>副本间通信交给 Manager / ManagedProcessGroup |
| 覆盖不了的 | 没有热备；hang 只能等 NCCL 超时 | 健康节点少于 `MIN`，或持有 store 的节点坏了：重新提交作业 | 副本内部（TP/PP/FSDP）故障：整组退出，再靠前两种重启 |
| 框架支持 | 三框架皆可 | Megatron `--enable-ft-package` 接 section 超时 | torchft 原生 DDP<br/>torchtitan `experiments/torchft/`（HSDP） |

Table: 三种恢复方式的对照

## 七、坏卡隔离与开训前自检

### 1. 从故障日志到排除列表

Llama 3 的"3 次人工介入"背后是自动化的坏卡处理：一张卡坏了，重启之后如果它还在，很可能再坏一次——第二章公式里的 $$1/M$$ 不是常数，它有一部分是"同一张卡反复坏"贡献的。隔离流程在引擎侧只有两个要求：**每次故障能归因到具体的 rank / 节点**（日志里的 rank 标记、Xid 与 hostname 的对应、NCCL 错误消息里的对端信息、NVRx 的 `attribution/` 模块从日志和 Flight Recorder 归因），以及**重启时能排除这个节点**（进程重启时由调度器换节点；作业内重启时没过健康检查的节点不加入 rendezvous；torchft 里坏副本组不再加入 quorum）。调度器侧的排除列表、节点驱逐策略不在本系列范围。

实用规则：同一节点在 24 小时内造成两次不明原因中断就隔离送检。它建立在归因之上——没有按 rank 的日志与指标（[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)），隔离就无从谈起。

### 2. 预检：`gpu_sniff_test.py` 与 NVRx 的健康检查

坏卡最好在开训前发现。Megatron 的 `megatron/training/gpu_sniff_test.py` 跑五个微基准并跨 rank 比较：GEMM（TFLOP/s）、全局进程组 all-reduce、TP 组 reduce-scatter、EP 组 all-to-all、DP 组两两 send/recv（各报 busbw），**任何一个 rank 偏离中位数超过阈值就标为 outlier**（阈值取 MAD 和中位数的 10% 里较大的那个；MAD 是各 rank 与中位数之差的中位数）。两种用法：独立运行 `torchrun --nproc_per_node=N megatron/training/gpu_sniff_test.py`，或 `--gpu-sniff-test-interval N`（`training_config.py` 的 `gpu_sniff_test_interval`）让 `training.py` 的 `_run_gpu_sniff_test()` 每 N 个 iteration 跑一次——后者能抓到训练中途开始降频的卡，是第八章 straggler 检测的粗粒度版本。

NVRx 的 `shared_utils/health_check.py` 提供 `GPUHealthCheck`（<span class="inline-tip" data-tip="NVIDIA Management Library，查询 GPU 状态与拓扑的管理库">NVML</span>：ECC、Xid、温度、功耗状态）、`NVLHealthCheck`（NVLink 状态）、`NicHealthCheck` 与 `NicLinkStateHealthCheck`（网卡 link_downed 计数与链路状态）、`DistributedStorageHealthCheck`（存储可写）`NVLinkWindowHealthCheck`（一段时间窗内的 NVLink 错误）、`StoragePathHealthCheck`（指定路径能否访问），以及调用外部检查服务的 `NodeHealthCheck`。`ft_launcher` 在每次加入 rendezvous 之前跑其中的一部分，也就是启动和每次重启各一次：GPU 与网卡链路状态默认检查（`enable_nic_healthcheck` 默认 True），存储按配置打开；`enable_nic_monitor`（默认关）在训练中周期监视 link_down。预检发现的坏卡在开训前就被排除，不进入 $$1/M$$。

[《长时训练的可观测与运维》](/long-running-training-observability-and-operations.html)的开训检查清单会把这些与 NCCL 带宽测试、小规模 dry-run、checkpoint 恢复演练放在一起。

## 八、straggler：没有故障但有人拖慢所有人

### 1. 成因

同步训练里每一次集合通信都要等最慢的参与者。一张卡慢 20%，全部卡慢 20%。[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)把它列为 MFU 七项损失之一并给了测法（多 rank trace 的计算时长 max − median），本篇看成因与检测机制：

| 类别 | 成因 | 特征 |
|---|---|---|
| 硬件 | GPU 降频（温度、功耗封顶、时钟策略） | 持续<br/>该 rank 计算 kernel 一致变慢<br/>nvidia-smi 频率低 |
| 硬件 | HBM ECC 纠错频繁（坏 memory 的前兆） | 持续或阵发<br/>ECC 计数上升 |
| 硬件 | PCIe 链路降速（x16 → x8，Gen5 → Gen4） | H2D/D2H 与 GDR 慢<br/>数据加载与 PP p2p 受影响 |
| 硬件 | 网络链路差（误码、重传、拥塞） | 该节点所有跨机通信慢<br/>ibstat 计数器 |
| 主机 | CPU 侧数据加载慢（worker 不够、被抢占、NUMA 错） | step 边界处等待<br/>只影响那个节点 |
| 主机 | Python GC、日志、监控 agent 抢 CPU | 阵发<br/>与 GPU 无关 |
| 负载 | 序列长度 / packing 不均导致每 rank 计算量不同 | 每步换 rank<br/>不是"一张慢卡"而是"这一步谁的数据多" |
| 负载 | PP 的 stage 不均衡、MoE 的专家负载不均 | 结构性<br/>同一批 rank 一直慢 |

Table: straggler 的成因与特征

### 2. 检测原理：每 rank 的计算时间 vs 等待时间

判据只有一条：**慢的 rank 计算时间长、通信等待时间短；被拖的 rank 反之**。所以检测需要每个 rank 各自记录"本 step 花在计算 kernel 上的时间"与"花在集合通信里的时间"，然后跨 rank 比较——单个 rank 的时间线分不清"自己慢"和"在等别人"。

![一个 step 内各 rank 的时间线（rank 5 是 straggler）](/img/in-post/fault-tolerance-straggler-timeline.svg)

toy `straggler` 验证这个判据：4 个 rank，rank 2 每步多睡 50 ms，跑 3 步，下面是 3 步合计的实测（CPU、gloo）：

```text
rank 0: 计算  17.2 ms   all_reduce 内等待 171.8 ms
rank 1: 计算  16.3 ms   all_reduce 内等待 171.9 ms
rank 2: 计算 183.5 ms   all_reduce 内等待   5.0 ms
rank 3: 计算  15.9 ms   all_reduce 内等待 171.9 ms
```

慢的 rank（2）计算时间长、等待时间几乎为零；被拖的三个 rank 反之——正是本节判据。

从单个快 rank 的视角，"等待"和"通信"都发生在同一个 all-reduce 调用里，看起来只是通信变慢了；只有把所有 rank 的计算时间并排比较，才能看出谁把大家拖住了。

> [!NOTE] Java 经验参照：straggler 与同步屏障上的慢线程
>
> 同步训练的每一步集合通信相当于一次 `CyclicBarrier.await()`：一轮的时长由最慢的参与者决定，快的参与者只能在屏障上等，这一点完全一样。不一样的是两件事。**等的代价不同**：Java 线程阻塞在屏障上会让出 CPU，而 GPU 的集合通信是一个在设备上轮询等待的 kernel，这段时间整张卡被占着、做不了别的事——所以 straggler 浪费的是全部卡的算力，不只是时间。**超时的后果不同**：`await(timeout)` 抛一个 `TimeoutException`，调用方可以重试；NCCL 的超时（默认 10 分钟）之后 watchdog 直接终止整个进程，调用方没有机会接住，只能由 agent 重新拉起。

**计时的终点要选对**。直接给整个 step 或 `backward()` 计时量不出谁慢：DDP 的 `Reducer::finalize_backward()` 在 `backward()` 返回之前，会对每个 bucket 的 all-reduce 调 `wait()`，快的 rank 在这里等慢的，所有 rank 的数字都被拉齐。能量到计算时间的办法有三种：

| 办法 | 怎么量 | 局限 |
|---|---|---|
| 最后一个梯度算完的时刻 | 给每个参数挂梯度 hook，每次重新 `record()` 同一个 CUDA event；最后留下的那次就是反向算完的时刻，还没开始等通信 | 只避开了 DP 归约的等待。TP / CP 组内的集合通信、PP 的收发、FSDP 的 all-gather 都夹在计算中间，仍会把同组的 rank 拉齐，只能定位到组 |
| 前向、反向各自的计时器 | Megatron 的 `forward-compute`、`backward-compute`（`--timing-log-level 2`） | 同上；计时器会 `cuda.synchronize()`，适合抽样开 |
| 对 kernel 求和 | profiler / CUPTI 里只加计算 kernel，去掉 NCCL kernel | 开销最大。CPU 侧的慢表现为 kernel 之间的空隙，不在求和里，要另外看 |

Table: 量每个 rank 计算时间的三种办法

[第十章](#十train-ledger算有效训练时间演练四类故障)的演练 2 用第一种办法实测了一次：`backward()` 的总时长 4 个 rank 几乎一样，只有计算时间能指出慢的那个。

检测的实现有两个层次。轻量的：用上面前两种办法之一计时，每 N 步 all-gather 各 rank 的计时，算 min/max/中位数；重的：CUPTI 拿到每个 kernel 的实际执行时间，按 kernel 名聚合，能把"GEMM 慢了"和"数据加载慢了"分开。

### 3. Megatron 的 `StragglerDetector`

`megatron/core/utils.py` 的 `StragglerDetector` 是轻量方案的实现：一个单例，文档在 `megatron/core/README_STRAGGLER.md`，用 `--log-straggler` 打开，配置类是 `training/config/resilience_config.py` 的 `StragglerDetectionConfig`（`log_straggler / straggler_ctrlr_port / straggler_minmax_count / disable_straggler_on_startup`）。五个方法的分工：

- `configure()` 设 world、rank、报告的 min/max 数量、控制端口；
- `start_method()` / `stop_method()` 用 CUDA event 给一段代码计时（也可以当上下文管理器用）。`pretrain_gpt.py` 只用它包了取数据和模型**前向**两段，反向不在里面，所以只在反向里变慢的卡它看不出来；
- `elapsed()` 返回 `(delta, batch_delta, temp, power, util, clock)`——计时之外还顺手读了 `torch.cuda.temperature() / power_draw() / utilization() / clock_rate()`，**把"慢"和"降频"直接放在一行里对照**；
- `report(total_flops, log_interval)` 每 `log_interval` 步 gather 全部 rank 的数据，打印 `MnRtt/Rnk`（最短往返时间与 rank）、`MxRtt/Rnk`、`MnEtpt/Rnk`（最低估算吞吐 TF/s 与 rank）、`MxEtpt/Rnk`，以及 `Bottom N Ranks with lowest Etpt` / `Top N Ranks with highest Etpt` 两行；
- `_controller()` 在 `straggler_ctrlr_port` 上监听，运行中可以开关检测（`_check_toggle()`），因为计时本身有开销。

它的输出是"哪个 rank 最慢、慢多少、当时的频率与温度"，足以回答"有没有 straggler、是不是降频"，回答不了"慢在哪个 kernel"。

### 4. NVRx `attribution/straggler` 的 `Detector`

`src/nvidia_resiliency_ext/attribution/straggler/straggler.py` 的 `Detector` 是重方案（也是类方法单例）。`Detector.initialize(scores_to_compute, gather_on_rank0, profiling_interval, report_time_interval, node_name)` 之后，两种标记方式：`Detector.detection_section(name)` 上下文管理器包住一段代码，或 `Detector.wrap_callables(callable_ids)` 直接给函数打桩（`CallableId(obj, "name")`，`restore_original_callables()` 撤销）。底层 `cupti.py` 的 `CuptiManager` 用 CUPTI（C++ 扩展在 `cupti_src/`）采集区段内每个 kernel 的执行时间；`reporting.py` 的 `ReportGenerator` 算两类分数（每个 rank 对每个区段 / kernel 取执行时间的中位数，再算比值）：**relative perf score**——最快 rank 的中位数除以本 rank 的中位数，0.5 表示本 rank 比最快的慢一倍，找出相对慢的 rank；**individual perf score**——本 rank 历史最好的中位数除以当前中位数，找出"自己变慢了"的 rank，即使所有 rank 一起变慢也能发现。`Report` 里有 `gpu_relative_perf_scores`、`section_relative_perf_scores`、`gpu_individual_perf_scores`、`section_individual_perf_scores` 四组，`Report.identify_stragglers(gpu_rel_threshold=0.75, section_rel_threshold=0.75, ...)` 按阈值给出 straggler 列表。`generate_report_if_interval_elapsed()` 按 `report_time_interval`（默认 60 秒，`ReportIntervalTracker` 让各 rank 同步）出报告。

两套工具的分工：Megatron 的检测器零依赖、开销小、适合常开；NVRx 的检测器要 CUPTI、开销大、按 `profiling_interval` 抽样，适合定位到 kernel 级或做长期基线。

### 5. what-if 分析论文的结论

Lin et al.（OSDI 2025，*Understanding Stragglers in Large Model Training Using What-if Analysis*，ByteDance Seed 与 NYU）用五个月、3079 个 LLM 预训练任务（128 到 5K+ 卡）的 trace 做了一件事：按每个 rank 的操作时间线，把每个操作的时长替换成"无 straggler 时应有的值"（计算取各 rank 的均值、通信取中位数），按依赖关系重放模拟，得到"如果没有 straggler 这个任务会多快"，与实际对比。结论与本章直接相关：

- **普遍且代价高**：42.5% 的任务因 straggler 至少慢 10%；尾部任务浪费 45% 的资源；
- **多数 straggler 不是硬件故障**：作者明确说"straggler 不是简单地总由硬件故障造成"——数据层面的序列长度不均衡（每个 DP rank 拿到的 token 数不同，每步的慢 rank 都在换）、PP 的 stage 划分不均、以及 CPU 侧的干扰（如 GC）是重要成因；持续慢的"坏卡"是少数；
- **时空模式**：硬件型 straggler 在空间上集中（同一节点）、时间上持续；负载型 straggler 空间上分散、时间上阵发。

这改变了处置顺序：看到 straggler 先看它是不是每步换 rank——是的话去查数据 packing（[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)）与 PP 的 stage 布局（[《千卡配置实战》](/thousand-gpu-configuration-and-mfu-tuning.html)），不是的话再查硬件（本章第 3、4 节的检测器加 `gpu_sniff_test`）。把 straggler 全部归因于"坏卡"并隔离节点，会浪费好节点而不解决问题。

## 九、SDC 与确定性

### 1. 为什么静默错误最贵

SDC（silent data corruption）是硬件在没有报错的情况下算出错误结果：一个 SM 的某个运算单元老化、电压边缘、宇宙射线翻转了没有 ECC 保护的寄存器或 SRAM（static random-access memory，GPU 片上的小而快的存储）。GPU 的 HBM 有 ECC，但计算路径上大量状态没有。Llama 3 的 6 次（1.4%）是**被发现的**次数——发现它需要校验，没被发现的不在统计里。

训练对 SDC 尤其敏感的原因是数据并行的 all-reduce：一张卡的错误梯度被平均进所有副本的参数里，之后每一个 checkpoint 都带着这个错误。发现得晚，就要回退到污染前的 checkpoint——如果还留着的话。loss 曲线上它可能表现为一次 spike，也可能什么都看不出来（错误足够小），后者最危险。

### 2. 检测手段

| 手段 | 原理 | 代价 | 覆盖 |
|---|---|---|---|
| 数值校验 | loss / 梯度里有 NaN、Inf、异常大的值 → 拒绝这一步 | 几乎为 0 | 只抓"错得离谱"的 |
| 冗余计算 | 同一计算在两张卡上各算一遍比对（或用 CPU 算一遍关键量） | 算力翻倍或抽样翻倍 | 全覆盖但太贵，只能抽样 |
| 重跑比对（rerun） | 发现可疑结果后在同一张卡重算一次<br/>结果不同 → 瞬时错误<br/>结果相同 → 换一张卡再算：不同 → 那张卡持久坏，相同 → 不是硬件 | 只在可疑时付一次 step 的代价 | 依赖"可疑"的触发条件 |
| 周期性确定性校验 | 固定输入、固定 seed，定期跑一个已知答案的 kernel 集合 | 抽样开销 | 抓持久坏卡，抓不到瞬时错误 |
| ECC / Xid 关联 | HBM ECC 纠错计数上升与 SDC 事件时间相关 | 0 | 前兆而非检测 |

Table: 静默错误的检测手段

Megatron 实现的是"数值校验触发 + 重跑比对归因"这一条路；torchtitan 的 `SDCReplayer` 不等可疑结果出现，按步数主动重跑比对（第 4 节）。

### 3. `RerunStateMachine`：机制与三种模式

`megatron/core/rerun_state_machine.py` 的 `RerunStateMachine`（单例，`initialize_rerun_state_machine()` 创建、`get_rerun_state_machine()` 获取、`destroy_rerun_state_machine()` 销毁）把 train step 包成一个可重入的循环。训练代码的改动只有三处（`megatron/training/training.py` 的 `train_step()` 已经这么写了）：

```python title="RerunStateMachine 包住 train step 的三处改动"
rerun_state_machine = get_rerun_state_machine()
while rerun_state_machine.should_run_forward_backward(data_iterator):   # 首次 True；需要重跑时再 True
    optimizer.zero_grad()
    ... forward / backward ...                                            # 里面调 validate_result()
should_checkpoint, should_exit, exit_code = rerun_state_machine.should_checkpoint_and_exit()
if should_checkpoint: save_checkpoint(...)
if should_exit: sys.exit(exit_code)
optimizer.step()
```

- **`should_run_forward_backward(data_iterator)`**：第一次进入时保存状态（Python/NumPy/PyTorch/CUDA 的 RNG、可选的 `state_save_func()` 返回的自定义状态）并把 data iterator 包成 `RerunDataIterator`（记录取出的 batch，`rewind()` 可以倒回去重放同一批数据）；若上一轮有 rank 请求重跑（`rerun_requested` 经 `_reduce_any()` 在全局 all-reduce），恢复状态、倒回 iterator、返回 True 再跑一遍。
- **`validate_result(result, rejection_func, message, comparison_func, tolerance, fatal)`**：在前向/反向里调用。`rejection_func(result)` 为 True 时标记可疑并请求重跑；重跑时对同一个调用点（按 `Caller` 与调用计数定位）用 `comparison_func` 比较两次结果，`tolerance=0` 要求逐位一致（前向计算在 Megatron 里是确定性的，所以可以）。`megatron/training/losses.py` 的 `_checked_loss()` 里有三处：`torch.isnan` 与 `torch.isinf`（`--check-for-nan-in-loss-and-grad`，`fatal=True`）、`is_unexpectedly_large(threshold=spiky_loss_factor)`（`--check-for-spiky-loss`，`fatal=False`，倍数默认 10）；`megatron/core/distributed/param_and_grad_buffer.py` 在梯度 reduce 前对每个 bucket 做 NaN/Inf 检查与 `--check-for-large-grads` 的 `is_unexpectedly_large(threshold=10)`——**这就是 SDC 校验点：错误梯度在被 all-reduce 污染所有副本之前被拦下**。
- **状态机**（`RerunState`）：两轮比对，中间隔着一次"存盘退出、换卡重启"。
  - **第一轮，同一张卡**（`NOT_RUNNING_YET → INITIAL_RUN → RERUNNING_IN_PLACE`）：重跑结果与初次**不同** → 归因 `TRANSIENT_ERROR`（瞬时错误，记一条 `RerunDiagnostic`），之后按 `fatal` 决定退出还是继续；**相同**且 `fatal=True`（NaN / Inf）→ 进入 `WILL_RERUN_FROM_CHECKPOINT`，`should_checkpoint_and_exit()` 返回 `(True, True, EXIT_CODE_RESUME_TO_DISAMBIGUATE)`，保存 checkpoint 并退出，**由外部调度器在另一张 GPU 上重启**；**相同**但 `fatal=False`（spiky loss、large grads）→ 只记一条 `FIRST_RERUN_REPRODUCIBLE`，回到 `NOT_RUNNING_YET` 继续训练，不换卡复核。
  - **第二轮，另一张卡**（`RERUNNING_FROM_CHECKPOINT`）：与初次**不同** → `PERSISTENT_ERROR`，原来那张卡持久坏，`suspicious_node` / `suspicious_device` 记的就是它；**相同** → `CORRECT_RESULT`，不是硬件问题，是数据或算法导致的真实 NaN / spike。若重启又落回同一张卡，先进 `RERUNNING_AGAIN_FROM_CHECKPOINT` 重来一次。
  - **留痕**：每次事件连同 `RerunValidationStatus`（`FIRST_RERUN_REPRODUCIBLE` 等）写进 `result_rejected_tracker_filename` 指定的文件，`get_skipped_iterations_from_tracker_file()` 让[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)的"跳过坏 batch"能读它。
- **三种模式**（`RerunMode`，配置 `resilience_config.py` 的 `RerunStateMachineConfig.rerun_mode`，默认 `validate_results`）：`DISABLED`；`VALIDATE_RESULTS`（上述全部逻辑）；`REPORT_DETERMINISM_STATS`——不触发重跑，而是每隔 `REPORTING_INTERVAL_ITERATIONS` 步**主动**重跑并用 `QuickStats` 统计两次结果的相对差异，报告这个模型在这套配置下有多不确定。它的用途是校准：如果 `tolerance=0` 下正常的非确定性就会让比较失败，`VALIDATE_RESULTS` 模式会误报，先用它测出正常的差异范围。
- **注入**：`RerunErrorInjector(error_injection_rate, error_injection_type)`（配置 `error_injection_rate`，如 1000 表示每 1000 次校验注入一次；`error_injection_type` 取 `correct_result / transient_error / persistent_error`）在 `validate_result()` 里按概率篡改结果或让比较失败，用来演练整条归因链路。

`RerunState` 的完整转移——两次比对、三种结论，中间隔着一次"存盘退出、换卡重启"：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：RerunStateMachine 的状态转移：原地重跑比对一次，换卡重跑再比对一次，得出瞬时错误、持久错误或结果可疑
flowchart TB
    S0["NOT_RUNNING_YET"] --> S1["<b>INITIAL_RUN</b><br/>保存 RNG 状态，包装 data iterator"]
    S1 --> V{"validate_result：rejection_func 为 True？<br/>（NaN / Inf / spiky loss / large grad）"}
    V -->|"否"| OK["<b>正常</b><br/>• should_checkpoint_and_exit 返回 False<br/>• optimizer.step()"]
    V -->|"任一 rank 为是（_reduce_any）"| S2["<b>RERUNNING_IN_PLACE</b><br/>• 恢复 RNG<br/>• rewind iterator<br/>• 同一张卡重跑本 step"]
    S2 --> C1{"两次结果经 comparison_func<br/>在 tolerance 内一致？"}
    C1 -->|"不一致"| TR["<b>TRANSIENT_ERROR（瞬时错误）</b><br/>记录到 tracker 文件，fatal 则退出，否则继续"]
    C1 -->|"一致，非 fatal"| CT["<b>继续训练</b><br/>spiky loss / large grad：记录到 tracker 文件"]
    C1 -->|"一致，fatal（NaN / Inf）"| S3["<b>WILL_RERUN_FROM_CHECKPOINT</b><br/>• should_checkpoint_and_exit → 存 checkpoint 并退出<br/>• EXIT_CODE_RESUME_TO_DISAMBIGUATE"]
    S3 --> SCHED["外部调度器重启任务"]
    SCHED --> SAME{"落回同一张卡？"}
    SAME -->|"是"| AGAIN["<b>RERUNNING_AGAIN_FROM_CHECKPOINT</b><br/>再存盘退出"] --> SCHED
    SAME -->|"否"| S4["<b>RERUNNING_FROM_CHECKPOINT</b><br/>在另一张卡上重跑同一 step"]
    S4 --> C2{"与初次结果一致？"}
    C2 -->|"不一致"| PE["<b>PERSISTENT_ERROR</b><br/>原卡持久坏：记 suspicious_node / suspicious_device"]
    C2 -->|"一致"| CR["<b>CORRECT_RESULT</b><br/>不是硬件：数据或算法导致的真实 NaN / spike"]
    classDef ok fill:#e8f5e9,stroke:#2e7d32;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef st fill:#e3f2fd,stroke:#1565c0;
    class OK,CR ok;
    class TR,PE bad;
    class S1,S2,S3,S4,AGAIN st;
```

文档里有两条假设：控制流必须确定（重跑要产生相同序列的 `validate_result` 调用），但**计算不必确定**（通过 `tolerance` 容忍）；以及它只能重跑当前 step——上一步算错、这一步才表现为 spike 的情况抓不到。

### 4. torchtitan 的 `SDCReplayer`：按步数主动重放

`RerunStateMachine` 要先看到可疑的值才重跑，数值上看不出异常的错误会漏过去。torchtitan 的 `torchtitan/observability/sdc_replayer.py` 走另一条路：选定的 step 把前向反向**原样再跑一遍**，逐项比较两次结果。

一个被检查的 step 有四步：

1. 记下 RNG 状态和模型的 buffer；
2. 跑一次前向反向，对 loss、每个梯度、每个 buffer 各算一个 hash，作为参考；
3. 恢复第 1 步的状态，再跑一次，算同样一组 hash；
4. 任何一项不同，就在**全部 rank** 上抛 `SDCReplayMismatch`，指出第一个不同的张量名和 rank；这发生在梯度裁剪和 optimizer step 之前，错误不会进参数。

它的边界：

- **默认关闭**。打开后默认只查每次启动（或加载 checkpoint）后的第一个 step，`num_steps=-1` 才是每步都查；
- 被查的 step 多一次前向反向，时间约为原来的两倍；
- 必须开 `debug.deterministic`，并且不能是只警告的模式，否则正常的非确定性就会被报成错误；
- 只能抓到两次结果不同的瞬时错误。一张卡每次都错得一样，两次 hash 相同，它看不出来；这种持久坏卡要靠换卡重跑或开训前自检。

### 5. `fault_injector.py`：演练用的故障注入

`megatron/core/fault_injector.py` 不是 SDC 专用，它是对 NVRx `shared_utils/inject_fault.py` 的封装（`_require_nvidia_resiliency_ext()`），用于第十章那种"往一个训练任务里注入故障看恢复路径"的演练。`FaultInjectorConfig`：`fault_injector_ranks` 或 `fault_injector_num_ranks`（在哪些 / 多少个随机 rank 上注入）、`fault_injector_fault_types`（NVRx 的 `Fault` 枚举：`GPU_ERROR / GPU_SLEEP / WORKLOAD_EXC / ASYNC_EXC / SIGNAL_EXC / OS_ABORT / LOCK_GIL / SEGFAULT / SIGINT / SIGKILL / SIGTERM / SIGSTOP`）、`fault_injector_fault_probabilities`、`fault_injector_fault_delay` 或 `fault_injector_mtti_seconds`（固定延迟或按平均注入间隔随机）、`fault_injector_delay_start_iteration`、`fault_injector_seed`。`setup_fault_injection(config)` 在选中的 rank 上起一个定时器，到点执行 `get_fault()` 抽出的故障。`GPU_SLEEP` 是 straggler 演练，`LOCK_GIL` 是 hang 演练，`SIGKILL` 是崩溃演练，`GPU_ERROR` 是显式 CUDA 错误——第三章矩阵里的每一格都能注入。

### 6. 确定性

重跑比对、回退重放、坏 batch 定位（[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)）都依赖一件事：**同样的输入、同样的状态，再跑一遍得到同样的结果**。三个层面：

- **kernel 层**：`torch.use_deterministic_algorithms(True)` 让 PyTorch 对有非确定性实现的 op 选确定性版本或报错；cuBLAS 需要 `CUBLAS_WORKSPACE_CONFIG=:4096:8`；`torch.backends.cudnn.deterministic = True; benchmark = False`。Megatron 的 `--deterministic-mode`（检查在 `megatron/training/determinism.py`：不能与融合交叉熵、TP 通信重叠同用，FlashAttention 可以用；环境变量没设时自动补成 `NCCL_ALGO=Ring`、`CUBLAS_WORKSPACE_CONFIG=:4096:8` 等确定性取值）和 torchtitan 的 `debug.deterministic`（`torchtitan/distributed/utils.py` 里做上述设置，并关掉 `fill_uninitialized_memory` 以避开与通信 stream 的竞争）都是这一层的开关。
- **通信层**：浮点归约的结果依赖顺序，而 NCCL 的归约顺序随算法、channel 数、消息大小变化——同一份梯度两次 all-reduce 可能差最后一位。要逐位可复现就得把算法固定（Megatron 把 `NCCL_ALGO` 默认补成 `Ring`、接受 `CollnetDirect` 与 `CollnetChain`、不接受 `Tree`，就是为此），或者像 torchtitan 的 `debug.batch_invariant` 那样用"确定性归约顺序"的实现。本系列不展开通信实现，只需知道：**默认配置下跨 step 的逐位可复现是没有保证的**，`RerunStateMachine` 的 `tolerance` 参数就是给这个留的。
- **数据层**：数据顺序与 RNG 状态可从 checkpoint 精确恢复（[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)存了、[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)讨论数据加载器的有状态恢复）。

确定性的代价是性能：某些 scatter / index op 只能换成更慢的实现，融合交叉熵和 TP 通信重叠要关掉，`NCCL_ALGO` 固定后通信也可能变慢；慢多少取决于模型和集群，要自己测。生产训练通常不开全局确定性，而是保证**控制流确定 + 数据顺序确定 + 校验带 tolerance**——这正是 `RerunStateMachine` 文档里那两条假设的工程含义。

## 十、train-ledger：算有效训练时间，演练四类故障

### 1. 文件与分工

```text title="train-ledger/chaos/ 目录"
train-ledger/
  ledger/
    availability.py     无 torch 依赖：N、单卡 MTBF、T_d / T_r / T_l、δ、τ → 集群 MTBF、τ_opt、有效训练时间、各项占比、主导项
  chaos/                演练 1、4 要 8 卡；演练 2、3 没有 GPU 也能用 gloo 在 CPU 上跑
    common.py           一个几层 Linear 的小模型 + DDP 训练循环 + 每 K 步存本地 checkpoint + 启动时有则加载
    kill_rank.py        演练 1：某 rank 在第 N 步 os._exit；torchrun --max-restarts 重启并从 checkpoint 续跑
    slow_rank.py        演练 2：某 rank 的 forward pre-hook 里忙等；每 rank 用梯度 hook 量计算时间，再 gather 比较
    corrupt_grad.py     演练 3：某 rank 的梯度 hook 里放大一个梯度；用全局梯度范数与每 rank 范数比对拦下，并用确定性重算比对归因
    torchft_demo.sh     演练 4：Lighthouse + 两个副本组（torchtitan recipe），杀一个再拉起
    ft_recipe.py        演练 4 的 recipe：在 torchtitan 自带 recipe 上改成每步同步
```

### 2. 有效训练时间：`ledger/availability.py`

`ledger/availability.py` 完整如下（第二章第 4 节的表就是它的输出整理而来）：

```python title="ledger/availability.py"
"""train-ledger/ledger/availability.py -- goodput model for long-running training (no torch dependency).

Model
  cluster MTBF          M = M_gpu / N
  checkpoint overhead   delta / tau per unit of useful time (delta = exposed cost of one checkpoint)
  mean detection time   t_detect = h * t_hang + (1 - h) * t_explicit  (h = share of failures that are hangs)
  loss per failure      L = t_detect + t_restart + t_load + tau / 2   (rollback ~ half an interval)
  goodput               G = (1 - L / M) / (1 + delta / tau)
  Young's interval      tau_opt = sqrt(2 * delta * M)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

HOUR = 3600.0


@dataclass(frozen=True)
class Cluster:
    n_gpus: int
    gpu_mtbf_hours: float          # per-GPU MTBF (all failure sources attributed per GPU)

    @property
    def mtbf_s(self) -> float:      # cluster MTBF in seconds
        return self.gpu_mtbf_hours * HOUR / self.n_gpus


@dataclass(frozen=True)
class Recovery:
    t_detect_s: float               # failure -> all ranks know, averaged over failures (see mean_detect_s)
    t_restart_s: float              # process teardown + relaunch + rendezvous + NCCL comm init
    t_load_s: float                 # checkpoint load + warmup to first step
    delta_s: float                  # exposed (training-stalling) cost of one checkpoint


@dataclass(frozen=True)
class Goodput:
    mtbf_s: float
    tau_s: float
    goodput: float
    ckpt_overhead: float            # delta / tau  (fraction of useful time)
    loss_per_failure_s: float
    terms: dict                     # fraction of wall-clock lost to each term
    dominant: str

    def as_row(self) -> str:
        t = self.terms
        return (f"goodput {100*self.goodput:6.2f}%  "
                f"| ckpt {100*t['checkpoint']:5.2f}  detect {100*t['detect']:5.2f}  restart {100*t['restart']:5.2f}  "
                f"load {100*t['load']:5.2f}  rollback {100*t['rollback']:5.2f}  | dominant: {self.dominant}")


def young_interval(delta_s: float, mtbf_s: float) -> float:
    """tau_opt = sqrt(2 * delta * M): minimises delta/tau + tau/(2M)."""
    return math.sqrt(2.0 * delta_s * mtbf_s)


def goodput(cluster: Cluster, rec: Recovery, tau_s: float | None = None) -> Goodput:
    M = cluster.mtbf_s
    tau = tau_s if tau_s is not None else young_interval(rec.delta_s, M)
    L = rec.t_detect_s + rec.t_restart_s + rec.t_load_s + tau / 2.0
    if L >= M:
        raise ValueError(f"loss per failure {L:.0f}s >= cluster MTBF {M:.0f}s: training never makes progress")
    ovh = rec.delta_s / tau
    G = (1.0 - L / M) / (1.0 + ovh)
    # wall-clock fractions: useful G; checkpointing G*ovh; failures L/M split by component
    terms = {
        "checkpoint": G * ovh,
        "detect": rec.t_detect_s / M,
        "restart": rec.t_restart_s / M,
        "load": rec.t_load_s / M,
        "rollback": (tau / 2.0) / M,
    }
    dominant = max(terms, key=terms.get)
    return Goodput(M, tau, G, ovh, L, terms, dominant)


def mean_detect_s(hang_frac: float, t_hang_s: float, t_explicit_s: float) -> float:
    """Only hangs wait for the timeout; crashes and CUDA/NCCL errors are seen within seconds."""
    return hang_frac * t_hang_s + (1.0 - hang_frac) * t_explicit_s


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-mtbf-hours", type=float, default=50_000.0,
                    help="per-GPU MTBF; Llama 3: 16384 GPUs, 54 days, 419 unexpected interruptions -> ~50,700 h")
    ap.add_argument("--detect-hang", type=float, default=600.0, help="seconds; NCCL watchdog default is 600")
    ap.add_argument("--detect-explicit", type=float, default=5.0, help="seconds; process exit / CUDA error -> agent notices")
    ap.add_argument("--hang-frac", type=float, nargs="+", default=[0.0, 0.017, 0.2, 0.5, 1.0],
                    help="share of failures that are only found by a timeout")
    ap.add_argument("--restart", type=float, default=300.0, help="seconds; process relaunch + rendezvous + NCCL init")
    ap.add_argument("--load", type=float, default=120.0, help="seconds; checkpoint load")
    ap.add_argument("--delta", type=float, default=300.0, help="seconds; exposed checkpoint cost (sync ~minutes, async ~seconds)")
    ap.add_argument("--gpus", type=int, nargs="+", default=[1024, 16384])
    a = ap.parse_args()
    for n in a.gpus:
        c = Cluster(n, a.gpu_mtbf_hours)
        print(f"== {n} GPUs, cluster MTBF {c.mtbf_s/HOUR:.2f} h, tau_opt {young_interval(a.delta, c.mtbf_s)/60:.1f} min; "
              f"hang {a.detect_hang:.0f}s explicit {a.detect_explicit:.0f}s restart {a.restart:.0f}s "
              f"load {a.load:.0f}s delta {a.delta:.0f}s")
        for h in a.hang_frac:
            t_d = mean_detect_s(h, a.detect_hang, a.detect_explicit)
            g = goodput(c, Recovery(t_d, a.restart, a.load, a.delta))
            print(f"  hang {100*h:5.1f}%  Td {t_d:5.0f}s  " + g.as_row())
```

五次运行对应第二章的四个场景，最后一次是在 C 上再把 δ 降到 2 s（节选：1024 卡只留 hang 占比 0 和 100% 两行）：

```text title="availability.py 各场景的输出（节选）"
# 场景 A：慢存储上的同步保存
$ python ledger/availability.py --delta 300
== 1024 GPUs, cluster MTBF 48.83 h, tau_opt 171.2 min; hang 600s explicit 5s restart 300s load 120s delta 300s
  hang   0.0%  Td     5s  goodput  94.09%  | ckpt  2.75  detect  0.00  restart  0.17  load  0.07  rollback  2.92  | dominant: rollback
  hang 100.0%  Td   600s  goodput  93.76%  | ckpt  2.74  detect  0.34  restart  0.17  load  0.07  rollback  2.92  | dominant: rollback
== 16384 GPUs, cluster MTBF 3.05 h, tau_opt 42.8 min; hang 600s explicit 5s restart 300s load 120s delta 300s
  hang   0.0%  Td     5s  goodput  75.61%  | ckpt  8.84  detect  0.05  restart  2.73  load  1.09  rollback 11.68  | dominant: rollback
  hang   1.7%  Td    15s  goodput  75.53%  | ckpt  8.83  detect  0.14  restart  2.73  load  1.09  rollback 11.68  | dominant: rollback
  hang  20.0%  Td   124s  goodput  74.64%  | ckpt  8.72  detect  1.13  restart  2.73  load  1.09  rollback 11.68  | dominant: rollback
  hang  50.0%  Td   302s  goodput  73.19%  | ckpt  8.55  detect  2.75  restart  2.73  load  1.09  rollback 11.68  | dominant: rollback
  hang 100.0%  Td   600s  goodput  70.76%  | ckpt  8.27  detect  5.46  restart  2.73  load  1.09  rollback 11.68  | dominant: rollback

# 场景 A2：快存储上的同步保存
$ python ledger/availability.py --delta 11
== 16384 GPUs, cluster MTBF 3.05 h, tau_opt 8.2 min; hang 600s explicit 5s restart 300s load 120s delta 11s
  hang   0.0%  Td     5s  goodput  91.84%  | ckpt  2.05  detect  0.05  restart  2.73  load  1.09  rollback  2.24  | dominant: restart
  hang   1.7%  Td    15s  goodput  91.75%  | ckpt  2.05  detect  0.14  restart  2.73  load  1.09  rollback  2.24  | dominant: restart
  hang  20.0%  Td   124s  goodput  90.78%  | ckpt  2.03  detect  1.13  restart  2.73  load  1.09  rollback  2.24  | dominant: restart
  hang  50.0%  Td   302s  goodput  89.19%  | ckpt  2.00  detect  2.75  restart  2.73  load  1.09  rollback  2.24  | dominant: detect
  hang 100.0%  Td   600s  goodput  86.54%  | ckpt  1.94  detect  5.46  restart  2.73  load  1.09  rollback  2.24  | dominant: detect

# 场景 B：异步保存
$ python ledger/availability.py --delta 10
== 1024 GPUs, cluster MTBF 48.83 h, tau_opt 31.2 min; hang 600s explicit 5s restart 300s load 120s delta 10s
  hang   0.0%  Td     5s  goodput  98.70%  | ckpt  0.53  detect  0.00  restart  0.17  load  0.07  rollback  0.53  | dominant: rollback
  hang 100.0%  Td   600s  goodput  98.36%  | ckpt  0.52  detect  0.34  restart  0.17  load  0.07  rollback  0.53  | dominant: rollback
== 16384 GPUs, cluster MTBF 3.05 h, tau_opt 7.8 min; hang 600s explicit 5s restart 300s load 120s delta 10s
  hang   0.0%  Td     5s  goodput  92.03%  | ckpt  1.96  detect  0.05  restart  2.73  load  1.09  rollback  2.13  | dominant: restart
  hang   1.7%  Td    15s  goodput  91.94%  | ckpt  1.96  detect  0.14  restart  2.73  load  1.09  rollback  2.13  | dominant: restart
  hang  20.0%  Td   124s  goodput  90.97%  | ckpt  1.94  detect  1.13  restart  2.73  load  1.09  rollback  2.13  | dominant: restart
  hang  50.0%  Td   302s  goodput  89.38%  | ckpt  1.91  detect  2.75  restart  2.73  load  1.09  rollback  2.13  | dominant: detect
  hang 100.0%  Td   600s  goodput  86.73%  | ckpt  1.85  detect  5.46  restart  2.73  load  1.09  rollback  2.13  | dominant: detect

# 场景 C：异步 + section 超时 + 作业内重启 + 本地 checkpoint
$ python ledger/availability.py --delta 10 --detect-hang 120 --restart 180 --load 60
== 1024 GPUs, cluster MTBF 48.83 h, tau_opt 31.2 min; hang 120s explicit 5s restart 180s load 60s delta 10s
  hang   0.0%  Td     5s  goodput  98.80%  | ckpt  0.53  detect  0.00  restart  0.10  load  0.03  rollback  0.53  | dominant: rollback
  hang 100.0%  Td   120s  goodput  98.74%  | ckpt  0.53  detect  0.07  restart  0.10  load  0.03  rollback  0.53  | dominant: rollback
== 16384 GPUs, cluster MTBF 3.05 h, tau_opt 7.8 min; hang 120s explicit 5s restart 180s load 60s delta 10s
  hang   0.0%  Td     5s  goodput  93.64%  | ckpt  2.00  detect  0.05  restart  1.64  load  0.55  rollback  2.13  | dominant: rollback
  hang   1.7%  Td     7s  goodput  93.62%  | ckpt  2.00  detect  0.06  restart  1.64  load  0.55  rollback  2.13  | dominant: rollback
  hang  20.0%  Td    28s  goodput  93.43%  | ckpt  1.99  detect  0.25  restart  1.64  load  0.55  rollback  2.13  | dominant: rollback
  hang  50.0%  Td    62s  goodput  93.13%  | ckpt  1.99  detect  0.57  restart  1.64  load  0.55  rollback  2.13  | dominant: rollback
  hang 100.0%  Td   120s  goodput  92.61%  | ckpt  1.98  detect  1.09  restart  1.64  load  0.55  rollback  2.13  | dominant: rollback

# C 再把 δ 降到 2 s
$ python ledger/availability.py --delta 2 --detect-hang 120 --restart 180 --load 60
== 16384 GPUs, cluster MTBF 3.05 h, tau_opt 3.5 min; hang 120s explicit 5s restart 180s load 60s delta 2s
  hang   0.0%  Td     5s  goodput  95.90%  | ckpt  0.91  detect  0.05  restart  1.64  load  0.55  rollback  0.95  | dominant: restart
  hang   1.7%  Td     7s  goodput  95.88%  | ckpt  0.91  detect  0.06  restart  1.64  load  0.55  rollback  0.95  | dominant: restart
  hang  20.0%  Td    28s  goodput  95.69%  | ckpt  0.91  detect  0.25  restart  1.64  load  0.55  rollback  0.95  | dominant: restart
  hang  50.0%  Td    62s  goodput  95.38%  | ckpt  0.91  detect  0.57  restart  1.64  load  0.55  rollback  0.95  | dominant: restart
  hang 100.0%  Td   120s  goodput  94.86%  | ckpt  0.91  detect  1.09  restart  1.64  load  0.55  rollback  0.95  | dominant: restart
```

`dominant` 一列就是"最该缩短哪一段"的机器答案：场景 A 是回退（τ 被 δ 逼大了）；A2 和 B 在 hang 不到约一半时是重启，超过一半才是检测；场景 C 是回退，但保存和重启紧跟其后，没有哪一项能单独拿走很多。此时再想提升要靠更小的 δ（最后一组）、更少的故障（坏卡隔离），或者改用不需要全局重启的副本组弹性。第二章第 4 节的场景表就是这里取一位小数。读者可以把自己集群的实际中断频率、checkpoint 停顿、超时配置代进去，得到自己的主导项。

### 3. 四个故障演练：`chaos/`

`chaos/` 的四个演练：1 和 4 只给关键片段与预期日志形状（按源码推出，没有实跑），2 和 3 给了 CPU 上的实测输出。公共部分 `common.py`：几层 `Linear` 的模型、DDP、每 `--ckpt-every` 步 `torch.save` 到本地目录、启动时若目录里有 checkpoint 就加载（模型、优化器、step、RNG），并用 `TORCHELASTIC_RESTART_COUNT` 判断是不是重启后的运行。

**演练 1：kill 一个 rank，torchrun 弹性重启。**

```python title="chaos/kill_rank.py"
# train-ledger/chaos/kill_rank.py（节选）
import os, torch, torch.distributed as dist
from common import build, train_steps, save_ckpt, load_ckpt

def main():
    dist.init_process_group("nccl")
    rank, restart = dist.get_rank(), int(os.environ.get("TORCHELASTIC_RESTART_COUNT", "0"))
    model, opt, step = build(); step = load_ckpt(model, opt, step)
    def maybe_fail(s):
        if restart == 0 and rank == 3 and s == 25:            # 只在首次运行、rank 3、第 25 步制造故障
            print(f"[rank {rank}] injecting crash at step {s}", flush=True)
            os._exit(1)                                       # 模拟进程崩溃：不经 Python 清理，agent 会看到退出码 1
    train_steps(model, opt, start=step, n=60, ckpt_every=10, hook=maybe_fail)
```

```bash title="演练 1：torchrun --max-restarts=2 启动"
# 8 卡，允许重启 2 次；timeout 设短，做 hang 变体时不用等默认的 10 分钟
torchrun --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=2 chaos/kill_rank.py --ckpt-dir /tmp/ckpt --timeout-s 60
```

预期日志形状（按源码推出，没有在 8 卡上实跑）：

1. 第 25 步 rank 3 打印 injecting crash，以退出码 1 退出；
2. agent 每 0.1 秒检查一次子进程，马上看到它，打印 `Worker group FAILED. 2/2 attempts left; will restart worker group`，然后终止其余 7 个进程。它们这时正卡在下一次 all-reduce 上，**等不到自己的超时**；
3. 全部 8 个进程重新拉起，`TORCHELASTIC_RESTART_COUNT=1`，每个 rank 打印 loading checkpoint at step 20，从 20 继续到 60。

**观察点**：从 crash 到第一条"resumed at step 20"日志之间的墙钟时间就是这次演练里的 T_d + T_r + T_l；被丢掉的 5 步（20 → 25）是回退。

再把 `os._exit(1)` 换成 `time.sleep(3600)` 模拟 hang，过程就不同了：

1. 没有进程退出，agent 一直认为 worker 健康；
2. 60 秒后，其余 rank 的 watchdog 打印 `Operation timed out after … ms` 和 `Aborting process on rank N due to …`，写 Flight Recorder 文件，再等 15 秒；
3. 进程以 SIGABRT 结束，agent 看到退出码 −6，这才开始重启。

T_d 从不到 1 秒变成 timeout 加 15 秒——这是第三章"隐式故障只能靠超时"的直观演示。

**演练 2：拖慢一个 rank，用计算 vs 等待时间找到它。**

```python title="chaos/slow_rank.py：拖慢一个 rank"
# train-ledger/chaos/slow_rank.py（节选）；没有 GPU 时用 gloo 在 CPU 上跑
import statistics, time
import torch, torch.distributed as dist
from common import build

def spin(ms):                                                   # 忙等：time.sleep 的唤醒时刻不准
    t = time.perf_counter()
    while (time.perf_counter() - t) * 1e3 < ms: pass

class StepTimer:
    """每个 rank 量自己的计算时间：从 step 开头到最后一个梯度算完。"""
    def __init__(self, model):
        self.cuda = torch.cuda.is_available()
        self.t0, self.ready, self.back = (torch.cuda.Event(enable_timing=True) if self.cuda else [0.0] for _ in range(3))
        for p in model.parameters():
            p.register_hook(lambda g: self.mark(self.ready))    # 每算完一个梯度就重记一次，留下的是最后一个
    def mark(self, e):
        if self.cuda: e.record()
        else: e[0] = time.perf_counter()
    def ms(self, a, b):
        return a.elapsed_time(b) if self.cuda else (b[0] - a[0]) * 1e3

def timed_step(model, opt, batch, t):
    t.mark(t.t0); model(batch).pow(2).mean().backward(); t.mark(t.back)   # DDP：backward 返回前要等全部 all_reduce
    opt.step(); opt.zero_grad()
    if t.cuda: torch.cuda.synchronize()
    return t.ms(t.t0, t.ready), t.ms(t.ready, t.back)            # 计算；等通信

def report(rows):                                                # rows：若干步的 (compute, wait)
    med = torch.tensor([statistics.median(c) for c in zip(*rows)], device="cuda" if torch.cuda.is_available() else "cpu")
    out = [torch.zeros_like(med) for _ in range(dist.get_world_size())]; dist.all_gather(out, med)
    if dist.get_rank() == 0:
        mid = statistics.median(o[0].item() for o in out)
        for r, (c, w) in enumerate(o.tolist() for o in out):
            print(f"rank {r}: compute {c:6.1f} ms  wait {w:6.1f} ms  sum {c + w:6.1f} ms{'  <-- straggler' if c > 1.2 * mid else ''}")

def main(slow_rank=2, ms=50, steps=14):
    dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    model, opt, _ = build(); t = StepTimer(model)
    if dist.get_rank() == slow_rank:
        model.module[1].register_forward_pre_hook(lambda m, i: spin(ms))   # CPU 侧拖 50 ms，GPU 随之空转
    x = torch.randn(64, 512, device=next(model.parameters()).device)
    rows = [timed_step(model, opt, x, t) for _ in range(steps)]
    report(rows[2:]); dist.destroy_process_group()

if __name__ == "__main__":
    main()
```

下面是没有 GPU 的机器上的实测（CPU、gloo、4 个进程、PyTorch 2.2.2，rank 2 每步多忙等 50 ms，12 步取中位数）：

```text title="slow_rank.py 的输出（CPU、gloo）"
rank 0: compute   16.2 ms  wait   83.3 ms  sum   99.5 ms
rank 1: compute   16.5 ms  wait   81.4 ms  sum   97.9 ms
rank 2: compute   78.7 ms  wait   21.2 ms  sum   99.9 ms  <-- straggler
rank 3: compute   17.0 ms  wait   80.9 ms  sum   97.9 ms
```

**说明**：

- **sum 一列就是 `backward()` 返回的时刻**，4 个 rank 都在 98–100 ms。拿整步时间或 `backward()` 的时长去比，找不出谁慢。
- **compute 一列只有 rank 2 高出约 60 ms**，wait 一列它最短，正是第八章的判据。
- GPU 上走代码里的 CUDA event 分支，做法相同，这里没有实测。把 `spin` 换成 `torch.cuda._sleep()`（GPU 侧空转）可以模拟降频型 straggler。

**演练 3：篡改一个梯度，用范数校验拦下并归因。**

```python title="chaos/corrupt_grad.py：篡改一个梯度"
# train-ledger/chaos/corrupt_grad.py（节选）；没有 GPU 时用 gloo 在 CPU 上跑
import torch, torch.distributed as dist
from common import build

def register_corruption(model, rank, bad_rank=2, at_step=30, scale=1e8):
    p = next(model.parameters()); state = {"calls": 0}
    def hook(grad):
        state["calls"] += 1
        if rank == bad_rank and state["calls"] == at_step:       # 只在第 30 次反向生效一次：瞬时错误
            g = grad.clone(); g.view(-1)[0] *= scale; return g    # 一个元素放大 1e8：约等于指数位翻转
        return grad
    p.register_hook(hook)

def local_grads(model, opt, batch):
    opt.zero_grad()
    with model.no_sync():                                         # 不让 DDP 在反向里 all_reduce
        model(batch).pow(2).mean().backward()
    return torch.norm(torch.stack([p.grad.norm() for p in model.parameters()]))

def check_before_reduce(local, threshold=10.0):
    # 在梯度进入 all_reduce 之前比较每个 rank 的局部范数
    out = [torch.zeros_like(local) for _ in range(dist.get_world_size())]; dist.all_gather(out, local)
    norms = torch.stack(out); med = norms.median()
    return norms, med, (norms > threshold * med).nonzero().flatten().tolist()

def main(steps=32):
    dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    rank = dist.get_rank(); model, opt, _ = build(); register_corruption(model, rank)
    dev = next(model.parameters()).device
    for step in range(1, steps + 1):
        x = torch.randn(64, 512, device=dev, generator=torch.Generator(dev).manual_seed(1000 * step + rank))
        norms, med, bad = check_before_reduce(local_grads(model, opt, x))
        if bad:                                                   # 全部 rank 看到同一份范数，决定一致
            again, _, still = check_before_reduce(local_grads(model, opt, x))    # 同一批数据、同一张卡重算
            if rank == 0:
                r = bad[0]; verdict = "still bad: 换卡重算" if still else "TRANSIENT"
                print(f"step {step}: rank {r} grad norm {norms[r]:.2e} vs median {med:.2e} -> rejected; "
                      f"rerun on same device -> {again[r]:.2e} -> {verdict}")
        for p in model.parameters():                              # 重算后的梯度没问题才归约、更新
            dist.all_reduce(p.grad); p.grad /= dist.get_world_size()
        opt.step()
        if rank == 0 and step >= steps - 3: print(f"step {step}: median local grad norm {med:.2e}")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
```

流程：用 `model.no_sync()` 跑反向（不让 DDP 在反向里 reduce）→ `check_before_reduce()` 比较各 rank 的局部范数，发现 rank 2 远高于中位数，本步的梯度作废 → 归因：用同一批数据、在同一张卡上**重算一次反向**。范数恢复正常，说明第一次是瞬时错误，用重算的梯度继续；若仍异常，就要换卡重算，才能区分持久坏卡与真实的坏数据。这就是 `RerunStateMachine` 三阶段归因的手工版。实测（环境同演练 2）：

```text title="corrupt_grad.py 的输出（CPU、gloo）"
step 29: median local grad norm 1.98e-02
step 30: rank 2 grad norm 1.31e+03 vs median 1.99e-02 -> rejected; rerun on same device -> 1.99e-02 -> TRANSIENT
step 30: median local grad norm 1.99e-02
step 31: median local grad norm 2.01e-02
step 32: median local grad norm 2.03e-02
```

**范数校验只抓得到大的错**。被改的那个元素原来约 1.3e-5，放大 1e8 倍才成了 1.3e3；如果只放大 1e4 倍，它是 0.13，整个范数约为中位数的 6.6 倍，低于 10 倍的门槛，会被放过去。小的错误要靠第九章的重跑比对。

读者也可以直接在 Megatron 上用 `RerunStateMachineConfig(error_injection_rate=..., error_injection_type="transient_error")` 触发同一条链路，观察 `result_rejected_tracker_filename` 里的记录。

**演练 4：torchft 两个副本组。**

仓库自带的 recipe 每 10 步才同步一次，这里先写一个每步同步的：

```python title="chaos/ft_recipe.py：每步 quorum 的两个副本组"
# train-ledger/chaos/ft_recipe.py：在 torchtitan 0.5.0 自带的 recipe 上改三个字段
from torchtitan_recipes.torchft.llama3 import llama3_torchft_replica_0, llama3_torchft_replica_1

def _per_step(config):
    config.fault_tolerance.semi_sync_method = None          # 每步 quorum、每步副本间 all-reduce
    config.fault_tolerance.process_group_timeout_ms = 60000 # 副本间先超时
    config.comm.train_timeout_seconds = 120                 # 副本内的 watchdog 后超时
    return config

def replica_0(): return _per_step(llama3_torchft_replica_0())
def replica_1(): return _per_step(llama3_torchft_replica_1())
```

```bash title="chaos/torchft_demo.sh：两个副本组"
# train-ledger/chaos/torchft_demo.sh — 8 卡：两个副本组，各 4 卡（HSDP，副本内 FSDP=4），任一组可被杀掉再拉起
# 在 torchtitan 0.5.0 仓库根目录执行；PYTHONPATH 让 ft_recipe 能被导入
export PYTHONPATH=$TRAIN_LEDGER/chaos:$PYTHONPATH TORCHFT_LIGHTHOUSE=http://localhost:29510
# shell 0：Lighthouse（min_replicas=1：剩一个组也继续；join_timeout 10 s：掉线后最多等 10 s 成立新 quorum）
RUST_BACKTRACE=1 torchft_lighthouse --min_replicas 1 --quorum_tick_ms 100 --join_timeout_ms 10000
# shell 1 / shell 2：两个 torchtitan 实例，副本号写在 recipe 里
NGPU=4 CUDA_VISIBLE_DEVICES=0,1,2,3 MODULE=ft_recipe CONFIG=replica_0 ./run_train.sh
NGPU=4 CUDA_VISIBLE_DEVICES=4,5,6,7 MODULE=ft_recipe CONFIG=replica_1 ./run_train.sh
# 演练：Ctrl-C 杀掉 shell 2；等 shell 1 的日志显示新 quorum 后再重新执行 shell 2 的命令
```

预期日志形状（按源码的日志语句推出，没有实跑）：

1. 两组启动后 Lighthouse 打印 `Valid quorum found [2/2 participants healthy]…`，两组各自打印 `reconfiguring for quorum_id=1`，之后每步是 `Fast quorum found!`；
2. 杀掉组 1：组 0 这一步的副本间 all-reduce 出错或等到 60 秒超时，这一步作废；
3. 组 1 的心跳过期（5 秒）之后，Lighthouse 给出只含组 0 的成员列表，组 0 打印 `reconfiguring for quorum_id=2`，`should_commit` 恢复为 True，DP 度变为 1，训练继续；
4. 组 1 重新拉起后报到，新 quorum 成立，它的日志出现 `healing required, fetching checkpoint metadata from ...` 与 `fetching checkpoint from recover_src_replica_rank=0`，随后 `applying pending state dict`，step 计数跳到与组 0 一致。

**组 0 全程没有重启进程，组 1 回来时也没有从存储加载 checkpoint**。对照 `torchft/manager.py` 的 `_async_quorum()` 与 `should_commit()` 的日志语句读这段输出，第六章第 3 节的三次交互就全部落到实处。同样的演练也可以用 torchft 仓库自带的 `train_ddp.py` 加 `REPLICA_GROUP_ID / NUM_REPLICA_GROUPS` 做，每组 1 卡。

四个演练做完，读者对第二章公式里的每一项都有了一次"亲眼看到它多长"的经验：T_d 在显式与隐式故障下差两个量级，T_r 在全体重启与副本组切换下差两个量级，回退由 τ 决定，而 SDC 的校验点必须在梯度 reduce 之前。

## 十一、本文小结

### 1. 要点回顾

- **故障率**
  - M = M_gpu / N；
  - Llama 3：16K 卡 54 天 419 次意外中断 → M ≈ 3.1 h，反推单卡 ≈ 5 万小时；
  - 归因：78% 硬件、58.7% GPU、1.4% SDC；
  - 结果：>90% 有效训练时间，只有 3 次需要显著人工介入。
- **有效时间**
  - G = (1 − (T_d + T_r + T_l + τ/2)/M) / (1 + δ/τ)，τ_opt = √(2δM) 是忽略前三项的一阶最优；
  - T_d 按 hang 占比 h 加权：只有 hang 才等满超时；
  - 16K 卡、保存要停 300 s：怎么选 τ 都亏 20% 以上（71%–76%）；
  - 异步，或同步写只要 11 s → 87%–92%，最大项在 h 低于约一半时是重启，高于一半才是检测；
  - 再压检测、重启、加载 → 92.6%–93.6%（hang 120 s、T_r 180 s、T_l 60 s 的假设下），δ 再降到 2 s 约 95%；
  - 1024 卡上几个场景差别不大。
- **顺序**：先 δ（改异步，或提高存储带宽）；δ 到十秒量级后看 hang 占比，不到一半先缩 T_r（预留热备节点，不等替换节点），超过一半先缩 T_d（hang 的检测从 10 分钟到 2 分钟）；T_l 最后。
- **三类故障**
  - 显式：秒级；
  - 隐式：只能靠超时（NCCL watchdog 10 min · NVRx section 分钟级，示例值 `step` 2 min）；
  - 静默：靠校验。
- **检测**
  - NCCL watchdog 每秒检查一次，超时的 rank 自己写 Flight Recorder 文件，等 15 s 后 `abort()`；
  - NVRx RankMonitor：每 rank 一个监视进程，心跳或 section 两种上报方式；
  - Megatron `ft_integration` 的 section：setup / step / checkpointing，超时在 `ft_launcher` 命令行里写固定值。
- **重启**
  - 调用链：torchrun → `LaunchConfig` → `LocalElasticAgent`；
  - `_invoke_run` 循环：某 worker FAILED 且有剩余 restarts → 全部重启；`--max-restarts` 默认 0；
  - rendezvous：c10d（TCPStore，无外部服务）或 etcd（高可用）；min:max + last_call 30 s、join 600 s、心跳 5 s 一次、15 s 无心跳剔除；
  - torchrun 重启 2–5 分钟：进程 + CUDA + NCCL comm init + 数据集，NCCL comm 是千卡下最不可控的一项。
- **作业内重启**
  - `ft_launcher`：发现故障 → 判断还能不能重启 → 终止 worker 组 → 健康检查 → rendezvous → 拉起新进程读 checkpoint；
  - `--nnodes=MIN:MAX`：MIN 个节点训练，其余是热备，world size 不变；
  - 进程、CUDA、communicator 仍全部重建，省的是 hang 的检测时间和等替换节点的时间；
  - 进程内重启在 NVRx 0.7.1 里没有实现可用，Megatron 的 `--inprocess-restart` 只剩一条警告。
- **弹性**
  - torchft 把每个 DP 副本当作独立的失败单元；
  - Lighthouse（Rust）的 quorum：fast quorum / min_replicas / 半数防脑裂 / join_timeout 等 straggler；
  - Manager：`start_quorum`（异步，`reconfigure()` 重建进程组、拉参数 heal）→ `allreduce`（吞错、按参与数归一）→ `should_commit`（副本内一致才 step）；
  - HSDP 集成走 `ManagedProcessGroup` + FSDP 的 all-reduce hook，torchtitan 在 `experiments/torchft`；
  - LocalSGD / DiLoCo 把 quorum 频率降到每 H 步一次。
- **隔离与预检**
  - 归因到 rank / 节点 → 重启时排除它；
  - `gpu_sniff_test` 五个微基准跨 rank 找 outlier；
  - NVRx 的 GPU / NVLink / NIC / 存储健康检查在启动与重启前跑。
- **straggler**
  - 判据：计算时间长、等待时间短；
  - Megatron `StragglerDetector`（CUDA event + 温度 / 频率 / 功耗）；
  - NVRx `Detector`（CUPTI，relative 与 individual 两种分数）；
  - what-if 论文：42.5% 的任务慢 ≥ 10%、尾部任务浪费 45% 的资源，多数 straggler 不是硬件而是序列长度与 stage 不均——先看是不是每步换 rank。
- **SDC**
  - 校验点在梯度 reduce 之前；
  - `RerunStateMachine`：可疑 → 原地重跑（不同 = 瞬时）→ 存盘换卡重跑（不同 = 持久，相同 = 非硬件）；
  - 三种模式：disabled / validate_results / report_determinism_stats；
  - torchtitan `SDCReplayer`：按步数原样重放一次前向反向，逐项比 hash，默认关闭；
  - `RerunErrorInjector` 做演练，`fault_injector` 能注入 12 种故障。
- **确定性**
  - 控制流必须确定，计算可以带 tolerance；
  - 全局确定性（`use_deterministic_algorithms` + 固定 `NCCL_ALGO`）有性能代价，通常只在校准与排查时开。

### 2. 本篇涉及的源码位置

| 项目 | 路径 | 关键符号 / 内容 |
|---|---|---|
| PyTorch 2.16.0 | `torch/csrc/distributed/c10d/NCCLCommon.hpp` | kProcessGroupNCCLDefaultTimeout（10 min）<br/>ErrorHandlingMode |
|  | `torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.cpp` · `ProcessGroupNCCLUtils.cpp` | timeoutWatchdog<br/>handleWatchdogFailure<br/>abortProcess |
|  | `torch/csrc/distributed/c10d/nccl2/WorkNCCL.cpp` | WorkNCCL::checkStatus |
|  | `docs/source/torch_nccl_environment_variables.md` | TORCH_NCCL_* / TORCH_FR_* 变量说明 |
|  | `torch/distributed/run.py` | get_args_parser（`--nnodes` / `--rdzv-*` / `--max-restarts` / `--monitor-interval` / `--standalone`）<br/>parse_min_max_nnodes<br/>config_from_args<br/>main |
|  | `torch/distributed/launcher/api.py` | LaunchConfig<br/>elastic_launch<br/>launch_agent |
|  | `torch/distributed/elastic/agent/server/api.py` | WorkerSpec / WorkerGroup / WorkerState<br/>SimpleElasticAgent：\_invoke_run、\_rendezvous、 \_restart_workers、\_monitor_workers、\_exit_barrier |
|  | `torch/distributed/elastic/agent/server/local_elastic_agent.py` | LocalElasticAgent：\_start_workers（TORCHELASTIC_RESTART_COUNT / MAX_RESTARTS / RUN_ID）、\_monitor_workers |
|  | `torch/distributed/elastic/rendezvous/api.py` | RendezvousHandler<br/>RendezvousInfo<br/>RendezvousParameters<br/>RendezvousHandlerRegistry |
|  | `torch/distributed/elastic/rendezvous/dynamic_rendezvous.py` | DynamicRendezvousHandler<br/>RendezvousTimeout（join 600 / last_call 30 / close 30 / heartbeat 5）<br/>RendezvousSettings<br/>\_RendezvousState<br/>\_DistributedRendezvousOpExecutor<br/>\_RendezvousJoinOp |
|  | `torch/distributed/elastic/rendezvous/c10d_rendezvous_backend.py` | C10dRendezvousBackend<br/>create_backend |
|  | `torch/distributed/elastic/rendezvous/etcd_rendezvous_backend.py` | EtcdRendezvousBackend |
|  | `torch/distributed/elastic/rendezvous/static_tcp_rendezvous.py` | 静态 rendezvous（`--rdzv-backend` 默认 static） |
| NVRx 0.7.1 | `fault_tolerance/launcher.py` | ft_launcher 入口 main<br/>LocalElasticAgent（NVRx 版）：\_handle_restart_decision / \_stop_workers / \_wait_for_gpu_memory_reclaim / \_start_workers<br/>`--ft-*` 参数 |
|  | `fault_tolerance/ft_rendezvous_barrier.py` | \_RendezvousBarrierState：perform_rendezvous / \_host_close_round / \_assign_group_ranks / open_rendezvous<br/>FtRendezvousBarrierHandler：ensure_node_is_healthy |
|  | `fault_tolerance/progress_tracker.py` | TrainingProgressTracker（连续几轮没有新 checkpoint 就停） |
|  | `fault_tolerance/rank_monitor_server.py` · `rank_monitor_client.py` | RankMonitorServer（每 local rank 一个子进程）<br/>RankMonitorClient：send_heartbeat / start_section / end_section |
|  | `fault_tolerance/config.py` · `timeouts_calc.py` | FaultToleranceConfig<br/>TimeoutsCalc（safety_factor 5.0） |
|  | `fault_tolerance/rank_monitor_state_machine.py` | RankMonitorState / RankMonitorStateMachine |
|  | `attribution/straggler/straggler.py` · `reporting.py` · `cupti.py` | Detector（initialize / detection_section / wrap_callables / generate_report）<br/>Report / ReportGenerator<br/>CuptiManager |
|  | `shared_utils/health_check.py` | GPUHealthCheck / NVLHealthCheck / NVLinkWindowHealthCheck / NicHealthCheck / NicLinkStateHealthCheck / DistributedStorageHealthCheck / StoragePathHealthCheck / NodeHealthCheck |
|  | `shared_utils/inject_fault.py` | Fault 枚举<br/>inject_fault |
| Megatron Core 0.21.0 | `megatron/training/ft_integration.py` | setup<br/>on_training_step_start/end<br/>on_checkpointing_start/end<br/>\_maybe_update_timeouts<br/>maybe_setup_simulated_fault |
|  | `megatron/training/inprocess_restart.py` | inprocess_restart：导入不到 NVRx 的 inprocess 模块时只发警告 |
|  | `megatron/training/arguments.py` | `--enable-ft-package` / `--calc-ft-timeouts`<br/>`--check-for-large-grads`<br/>`--no-check-for-nan-in-loss-and-grad` |
|  | `megatron/training/determinism.py` | `--deterministic-mode` 的检查与自动补齐的环境变量 |
|  | `megatron/training/config/resilience_config.py` | FaultToleranceConfig<br/>RerunStateMachineConfig（rerun_mode / spiky_loss_factor / error_injection_rate / error_injection_type / check_for_spiky_loss）<br/>StragglerDetectionConfig |
|  | `megatron/core/rerun_state_machine.py` | RerunStateMachine：should_run_forward_backward / validate_result / should_checkpoint_and_exit / is_unexpectedly_large<br/>RerunMode / RerunState / RerunDiagnostic / RerunValidationStatus<br/>RerunDataIterator<br/>RerunErrorInjector<br/>QuickStats |
|  | `megatron/core/distributed/param_and_grad_buffer.py` | 梯度 reduce 前的 validate_result 调用（NaN/Inf/large grads） |
|  | `megatron/training/losses.py` | \_checked_loss 里的 validate_result（isnan / isinf / spiky loss） |
|  | `megatron/core/fault_injector.py` | FaultInjectorConfig<br/>get_fault_ranks / get_fault / get_fault_delay / setup_fault_injection |
|  | `megatron/core/utils.py` | StragglerDetector：configure / start_method / stop_method / elapsed / report |
|  | `megatron/training/gpu_sniff_test.py` · `training.py` | run_gpu_sniff_test<br/>\_run_gpu_sniff_test<br/>gpu_sniff_test_interval |
|  | `megatron/core/model_parallel_config.py` | deterministic_mode |
| torchft 0.3.1 | `src/lighthouse.rs` · `src/bin/lighthouse.rs` | Lighthouse<br/>LighthouseOpt（min_replicas / join_timeout_ms / quorum_tick_ms / heartbeat_timeout_ms）<br/>quorum_compute<br/>\_quorum_tick |
|  | `src/manager.rs` | ManagerServer 的 quorum 响应：max_step / heal / recover_src_* / recover_dst_replica_ranks |
|  | `proto/torchft.proto` | LighthouseService（Quorum / Heartbeat）<br/>ManagerService（Quorum / CheckpointMetadata / ShouldCommit / Kill） |
|  | `torchft/manager.py` | Manager：start_quorum / wait_quorum / \_async_quorum / allreduce / should_commit / report_error / state_dict<br/>WorldSizeMode<br/>TORCHFT_LIGHTHOUSE / TORCHFT_*\_TIMEOUT_SEC 环境变量 |
|  | `torchft/process_group.py` | ProcessGroup（get_reconfigure_handle / reconfigure / abort / errored）<br/>ProcessGroupWrapper<br/>ProcessGroupGloo / NCCL / XCCL<br/>ProcessGroupBaby*<br/>ManagedProcessGroup<br/>ErrorSwallowingProcessGroupWrapper |
|  | `torchft/ddp.py` · `optim.py` · `data.py` | DistributedDataParallel（comm hook → manager.allreduce）<br/>OptimizerWrapper（zero_grad → start_quorum，step → should_commit）<br/>DistributedSampler |
|  | `torchft/checkpointing/` | CheckpointTransport<br/>HTTPTransport<br/>PGTransport |
|  | `torchft/local_sgd.py` | LocalSGD<br/>DiLoCo<br/>\_StreamingDiLoCoFragment |
|  | `torchft/collectives.py` | allreduce_quantized |
| torchtitan 0.5.0 | `torchtitan/experiments/torchft/manager.py` | TorchFTManager（Config：enable / process_group / replica_id / group_size / min_replica_size / semi_sync_method）<br/>get_dp_info<br/>maybe_set_all_reduce_hook<br/>maybe_semi_sync_training |
|  | `torchtitan/experiments/torchft/optimizer.py` · `checkpoint.py` | TorchFTOptimizersContainer<br/>TorchFTOptim<br/>TorchFTCheckpointManager |
|  | `torchtitan/experiments/torchft/trainer.py` · `torchtitan_recipes/torchft/llama3.py` | FaultTolerantTrainingEngine<br/>FaultTolerantTrainer<br/>llama3_torchft_replica_0 / llama3_torchft_replica_1 |
|  | `torchtitan/observability/sdc_replayer.py` | SDCReplayer<br/>SDCReplayMismatch |
|  | `torchtitan/distributed/utils.py` · `config/configs.py` | debug.deterministic 的实现<br/>batch_invariant |

Table: 本篇涉及的源码位置

train-ledger 的 `ledger/availability.py` 与 `chaos/` 四个演练见[第十章](#十train-ledger算有效训练时间演练四类故障)。

### 3. 从"不倒"到"不飞"

到这里，硬件层面的长时问题——坏、慢、错——都有了检测与恢复的路径。但训练还可能在硬件一切正常的情况下失败：第 137,000 步 loss 从 2.1 跳到 4.8，没有任何 rank 报错、没有 straggler、梯度范数校验也没拦下什么。这是[《训练稳定性与数据管线》](/training-stability-and-data-pipeline.html)的问题：数值为什么会跑飞，哪些信号必须在事前记录，数据管线如何做到精确回放让"回退到 spike 前 100 步、跳过后面 200 个 batch"成为可能。

> **第 137,000 步 loss 从 2.1 跳到 4.8。是数据、学习率、还是数值精度？要回答这个问题，需要哪些信号在事前就被记录下来，需要哪些状态能被精确回放？**

## 十二、自测

1. 单卡 MTBF 5 万小时，16K 卡集群平均多久坏一次？1024 卡呢？

   <details markdown="1"><summary>答案</summary>

   $$M = M_{gpu} / N$$：16K 卡约 3.1 h（Llama 3 实测 419 次 / 54 天）；1024 卡约 49 h——所以千卡以下容错的收益小，万卡是必需。

   </details>

2. 16K 卡、$$M = 3.05$$ h，重启 300 s、加载 120 s，hang 要等 600 s、其余故障 5 s。保存停顿 $$\delta = 10$$ min 时最优 $$\tau$$ 多少、有效时间多少？$$\delta = 2$$ s 呢？哪一项最大？

   <details markdown="1"><summary>答案</summary>

   $$\tau_{opt} = \sqrt{2 \times 10 \times 183} \approx 60$$ min，保存加回退约 33%，有效时间 64%（全是 hang）到 68%（几乎没有 hang），最大项是回退。$$\delta = 2$$ s 时 $$\tau_{opt} \approx 3.5$$ min，两项合计 1.9%，有效时间 89% 到 94%；hang 不到一半时最大项是重启，超过一半是检测。

   </details>

3. 三类故障——显式、隐式、静默——各怎么检测？隐式故障的默认检测时间是多少？

   <details markdown="1"><summary>答案</summary>

   显式（进程崩、CUDA 错误）秒级；隐式（hang）只能靠超时：NCCL watchdog 默认 10 min、NVRx section 超时分钟级（示例值 step 2 min）；静默（SDC，1.4%）靠校验——loss 异常、参数校验和、重算对比。

   </details>

4. `torchrun --max-restarts 3` 的重启流程是什么？为什么要 2–5 分钟？换成 `ft_launcher` 的作业内重启，省下的是哪几段？

   <details markdown="1"><summary>答案</summary>

   LocalElasticAgent 的 `_invoke_run` 循环：某 worker FAILED 且有剩余 restarts → 全部 worker 重启 → rendezvous（c10d TCPStore 或 etcd，min:max、last_call 30 s）→ 重新 init；耗时在进程启动 + CUDA context + NCCL comm init（千卡下最不可控）+ 数据集 / 模型构造。作业内重启同样重建全部进程，这些一样不省；省的是 hang 的检测（section 超时代替 NCCL 的 10 分钟，只对 hang 有用）、30 s 的 `last_call`，以及等调度器补节点的时间（热备节点已经在作业里）。

   </details>

5. torchft 的“DP 副本为独立失败单元”意味着什么？quorum 怎么防止脑裂？`should_commit` 做什么？

   <details markdown="1"><summary>答案</summary>

   一个副本（一组 TP / PP 卡）挂了，其他副本继续训练，不需要全体重启；Lighthouse 收集心跳形成 quorum，要求超过半数副本参与并满足 `min_replicas`，避免两组各自以为自己是全体；`should_commit` 在副本内确认这一步的 all-reduce 没有错误、参与数一致才 `optimizer.step`，否则丢弃这一步。

   </details>

[^q0]: 一次故障的损失 = 检测 $$T_d$$ + 重启 $$T_r$$ + 加载 $$T_l$$ + 平均回退重算 $$\tau/2$$，有效时间 $$G = (1 - (T_d + T_r + T_l + \tau/2)/M) / (1 + \delta/\tau)$$。Llama 3 的数字：16K 卡 54 天 419 次意外中断，$$M \approx 3.1$$ h（单卡约 5 万小时），78% 硬件、58.7% GPU。16K 卡、保存停顿 10 s 时，显式故障从发生到追回进度约 **11 分钟**，hang 约 **21 分钟**；保存要停几分钟时，回退那段还要再长十几分钟。详见[第二章](#二故障率数学从-mtbf-到有效训练时间)。
[^q1]: 默认配置：检测要分两类——显式故障几秒，hang 等 NCCL watchdog 的 10 分钟，平均值由 hang 占比决定；重启 2–5 分钟（进程 + CUDA + NCCL comm init + 数据集，NCCL comm 是千卡下最不可控的一项）；加载几十秒到几分钟；回退 $$\tau/2$$ 取决于 checkpoint 间隔，保存停顿 10 s 时约 4 分钟，停顿 300 s 时约 21 分钟、是最长的一段。详见[第三章](#三三类故障与检测手段矩阵)、[第四章](#四重启torchrunelastic-agent-与-rendezvous)。
[^q2]: 看条件。保存要停几分钟（慢存储上的同步保存），先缩短 $$\delta$$：改异步，或提高存储的聚合带宽，16K 卡从 71%–76% 到 87%–92%。$$\delta$$ 已经在十秒量级时，看 hang 占故障的比例：不到约一半，最大的是**重启**，用 NVRx `ft_launcher` 的作业内重启，热备节点顶上坏节点，不等调度器补节点；超过一半，最大的才是**检测**，用 section 超时把 hang 的检测从 10 分钟压到 2 分钟。$$T_l$$ 最后。都做完，按本篇假设的时长是 92.6%–93.6%；$$\delta$$ 再从 10 s 降到 2 s，到 95% 上下。弹性是另一条路：torchft 把 DP 副本当独立失败单元，坏一个其他继续。详见[第四](#四重启torchrunelastic-agent-与-rendezvous)至[六章](#六弹性训练torchft-的副本组模型)。
