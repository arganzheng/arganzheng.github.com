---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（00）：Kubernetes 上的 Ray——编程模型、两级调度与 KubeRay"
subtitle: "Ray for AI Infrastructure: Actors, Placement Groups and KubeRay"
tags: [RL, Ray, vLLM, Kubernetes, AI-Infra]
catalog: true
date: 2026-07-13
updated: 2026-12-30
---

> **更新 @2026-12-30**：本文按 Ray 2.61.0、KubeRay v1.8.0、Kueue v0.21.2、vLLM v0.35.0、verl v0.10.0 核对。Ray 2.61 起 token 认证默认打开，手动建集群要先生成 token（[第四章](#1-节点进程与集群元数据)）；KubeRay 建的集群默认不开（[第五章](#1-从-yaml-到-pod)）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

一个 Python 程序要在 CPU 上准备样本，让几份常驻 GPU 模型处理样本，再按结果决定下一批工作派给谁。容器平台能把进程启动起来，但不知道哪个函数依赖哪个结果，也不会替程序把下一次调用送到已经加载好模型的进程。Ray Core 解决的是这段运行时的问题：在多台机器上提交函数和方法调用，按资源与依赖分派，把结果交给后续计算。

本篇的核心问题：

> **哪类程序值得引入 Ray，哪类直接用已有的训练或作业工具就够？[^q0] Ray 怎样执行函数、维护状态并传递结果？[^q1] 为什么逐个启动两个 Actor 与先预留两张卡再启动，不是同一件事？[^q2] 在 Kubernetes 上，多一个推理副本为什么有时需要多一个 Pod，甚至多一个节点？[^q3]**

Ray 源码以 [ray-2.61.0](https://github.com/ray-project/ray/tree/ray-2.61.0) 为准，KubeRay API 以 [v1.8.0](https://github.com/kuberay-project/kuberay/tree/v1.8.0) 为准。vLLM 与 verl 只用来对照它们怎样使用这些接口。

## 一、总览

本篇先划清集群平台、Ray 和计算框架各管什么，再从编程模型追到运行时：谁提交调用、对象放在哪、KubeRay 怎样把集群建在 Kubernetes 上、Worker 放到哪台节点、出错后能恢复什么。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先定 Ray 管什么，再从编程模型一路追到运行时的架构、集群、调度与恢复
flowchart TB
    C2["<b>Ray 的定位与选型（第二章）</b><br/>• 四个词：Driver、Task、Actor、ObjectRef<br/>• 一个 RL 作业：Kubernetes 放 Pod，Ray 在 Pod 里放调用<br/>• Ray Core、上层库与外部框架<br/>• 什么时候引入 Ray"]
    C3["<b>编程模型（第三章）</b><br/>• Driver、Task、Actor 与 ObjectRef<br/>• ray.wait 按完成顺序处理<br/>• Worker 的运行环境"]
    C4["<b>架构与对象（第四章）</b><br/>• Head 与 Worker 节点上的进程<br/>• 对象随回复返回或进对象存储<br/>• Owner 记账与回收"]
    C5["<b>KubeRay（第五章）</b><br/>• RayCluster YAML 变成 Pod 与 Service<br/>• RayCluster、RayJob、RayService"]
    C6["<b>资源调度（第六章）</b><br/>• Ray 与 Kubernetes 的两级调度<br/>• Placement Group 整组预留，四种策略<br/>• vLLM、verl 的用法，副本到节点扩容"]
    C7["<b>故障恢复（第七章）</b><br/>• Task 重试与 Actor 重建<br/>• 对象与集群元数据的恢复"]
    C2 -- "要调度的是程序里的调用：用 Ray Core" --> C3
    C3 -- "调用和结果落在哪些进程上" --> C4
    C4 -- "节点就是 Pod：集群怎样建出来" --> C5
    C5 -- "Pod 起来了，调用放到哪张卡" --> C6
    C6 -- "放好的进程出错了，能恢复什么" --> C7
```

**说明**：

- **定位与选型**：Kubernetes 管 Pod，Ray 在 Pod 申报的资源里放 Task 和 Actor；需要调度的是程序里的调用而不是整个作业时才引入 Ray（[第二章](#二ray-的定位与选型)）。
- **编程模型**：Driver 提交调用，Task 借池里的 Worker 执行一次，Actor 把状态留在专属进程，ObjectRef 让程序不等结果就能把它交给下一个调用（[第三章](#三编程模型)）。
- **架构与对象**：每台节点上的进程分工，对象的字节放在哪、Owner 怎样记账和回收（[第四章](#四架构与对象)）。
- **KubeRay**：一份 RayCluster YAML 怎样被调和成 Head Pod、Worker Pod 和 Service，RayJob、RayService 在它之上再管什么（[第五章](#五kuberay在-kubernetes-上建-ray-集群)）。
- **资源调度**：单个调用怎样选节点，placement group 怎样整组预留，它和 Volcano、Kueue 怎样分工；vLLM、verl 怎样用这些接口（[第六章](#六资源调度)）。
- **故障恢复**：重试、重建 Actor、重建对象各恢复到哪一步，应用状态要自己从 checkpoint 恢复（[第七章](#七故障恢复)）。

| 章 | 主题 | 用在哪里 |
|---|---|---|
| 二 | Ray 的定位与选型 | 先认识四个词；用一个两台 8 卡机器的 RL 例子和一段能跑的程序，看 Kubernetes 和 Ray 各放什么；分清 Ray Core、Ray 上层库与外部框架，按负载选用；判断需要调度的是整个作业，还是程序里的调用 |
| 三 | 编程模型 | Driver、Task、Actor 与 ObjectRef；一个示例程序的运行视图；按完成顺序处理结果；把依赖送到远端 Worker |
| 四 | 架构与对象 | Head 节点与 Worker 节点怎样组成集群；每台节点上有哪些进程；对象的字节放在哪、Owner 怎样记账和回收 |
| 五 | KubeRay：在 Kubernetes 上建 Ray 集群 | 一份 RayCluster YAML 怎样变成 Head Pod、Worker Pod 和 Service；RayCluster、RayJob、RayService 三种对象 |
| 六 | 资源调度 | Ray 与 Kubernetes 的两级调度；单个调用怎样选节点；整组预留，以及它和 Volcano、Kueue 的分工；对照 vLLM 和 verl；推理副本从 Serve 到节点扩容的链路 |
| 七 | 故障恢复 | 区分重试、重建 Actor、重建对象与恢复应用状态 |
| 八、九 | 本文小结、自测 | — |

Table: 本文的章节安排

## 二、Ray 的定位与选型

Ray Core 是通用的分布式计算运行时。它接的是 Python 层的调用：可以把一次无须常驻状态的函数派到另一个进程，也可以把多次调用送到同一个有状态进程。上一批陆续返回后，程序可以再提交不同数量、不同资源要求的工作；不必在启动时就列出整张任务图。调用要有足够的计算量来摊掉调度和序列化成本；把每个短函数都改成远程调用，通常只会让程序更慢、更难排查。

### 1. 先认识四个词

后面的例子会反复用到下面四个词，这里先各说一句，[第三章](#1-drivertaskactor-与-objectref)再细讲：

| 词 | 是什么 | 代码里长什么样 |
|---|---|---|
| Driver | 你启动的那个 Python 进程，负责提交调用 | `python train_grpo.py` |
| Task | 派到别的进程执行一次的**函数**，执行完不留状态 | `calc_reward.remote(...)` |
| Actor | 常驻在自己进程里的**对象**，状态留在 `self` 上 | `gen = Generator.remote(...)`，之后 `gen.generate.remote(...)` |
| ObjectRef | 一次调用的结果的引用。调用立即返回它，结果可能还没算完 | `ref = calc_reward.remote(...)`，要值时 `ray.get(ref)` |

Table: Ray 的四个基本概念

### 2. 一个 RL 作业的两层放置

用一个 RL 训练作业看 Kubernetes 和 Ray 各做什么。GRPO（Group Relative Policy Optimization）是一种强化学习训练方法：同一道题让模型答很多遍，每遍打分，再让模型朝高分的回答靠拢。训练作业里有三类工作：

1. **生成**：8 个 vLLM 推理进程，每个占一张卡，常驻，负责生成回答。
2. **打分**：纯 CPU 的打分函数。每生成一批回答，临时派几十个，算完就结束。
3. **训练**：8 个 PyTorch 训练进程，每个占一张卡，常驻，用回答和分数更新权重。

三步循环往复：训练完把新权重同步给 vLLM，再生成下一批。集群里有两台 8 卡 GPU 机器，另有一些普通 CPU 机器。

#### 2.1 Kubernetes 放 Pod

- 你提交一个 RayJob 的 YAML，里面写着：1 个 Head Pod，`num-cpus` 设为 `"0"`，不要 GPU；2 个 Worker Pod，每个申请 8 张 GPU 和 64 个 CPU。
- KubeRay 是 Ray 官方的 Kubernetes 控制器，它把 YAML 变成 3 个 Pod（[第五章](#五kuberay在-kubernetes-上建-ray-集群)细讲）。kube-scheduler 把两个 Worker Pod 各放到一台 8 卡机器上，Head Pod 放到一台 CPU 机器上。
- 每个 Pod 启动后执行 `ray start`。Worker Pod 里的 Ray 守护进程（raylet）向 Head（集群里管总账的那个节点）报到，申报 `{"CPU": 64, "GPU": 8}`；Head 申报的 CPU 是 0，Ray 不会往它上面放计算。
- Kubernetes 的工作到此为止。在它眼里只有 3 个长期运行的 Pod，里面跑什么它一概不知。

#### 2.2 Ray 在 Pod 里放进程和函数

- RayJob 在 Head 上执行 `python train_grpo.py`，这个进程就是 Driver。Ray 手里的资源是两个 Worker Pod 申报的 16 张卡和 128 个 CPU。
- Driver 创建 8 个 `num_gpus=1` 的 vLLM Actor。Ray 把它们放进 Worker Pod 1，每个 Actor 分一张卡，并把这个进程的 `CUDA_VISIBLE_DEVICES` 设成这张卡的编号（例如 `"5"`），进程里只看得见这一张卡。8 个训练 Actor 同样放进 Worker Pod 2。
- 训练循环开始，每轮四步：
  1. **生成**：Driver 调用 vLLM Actor 的生成方法，拿回一批回答的 ObjectRef。
  2. **打分**：Driver 在一个 `for` 循环里提交 50 个 `calc_reward.remote(...)`，参数是回答的 ObjectRef。Ray 在两个 Worker Pod 的空闲 CPU 上借出已经启动好的 Python Worker 进程来执行，不需要新建容器。打分 Task 只返回分数。
  3. **训练**：Driver 把回答和分数的 ObjectRef 一起交给训练 Actor。训练要用回答本身算 loss，所以回答不经打分 Task 转手，打分和训练各自凭 ObjectRef 去取。
  4. **同步权重**：训练 Actor 把新权重发给 vLLM Actor。权重有几十 GB，走 GPU 之间的网络直接传，不进对象存储（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)）。
- 大的结果放在生成它的 Pod 的**对象存储**里（每个 Ray 节点上的一块共享内存），另一个 Pod 要用时由 Ray 在节点间复制，Driver 不经手（见[对象的两条路径：随回复返回或放进对象存储](#2-对象的两条路径随回复返回或放进对象存储)）。

![两台 8 卡机器跑 GRPO 的运行视图](/img/in-post/ray-actors-placement-groups-and-kuberay-rl-run-view.svg)

#### 2.3 Driver 执行的程序：`train_grpo.py`

把上面的作业缩小成一个能在笔记本 CPU 上跑的程序：2 个生成 Actor、1 个训练 Actor；「模型」只有一个数 `weight`，正确答案是题目加 5，训练要让 `weight` 从 0 走到 5 附近。注释 ①–④ 和上图的编号对应：

```python title="train_grpo.py：两个 Actor 类、一个 Task、四步主循环"
import random

import ray

@ray.remote(num_cpus=1)                  # 集群里改成 num_gpus=1，里面是一个 vLLM 引擎
class Generator:
    def __init__(self, seed):
        self.rng, self.weight = random.Random(seed), 0.0

    def generate(self, question, n):     # 同一道题答 n 遍：围绕当前权重随机取值
        return [question + self.rng.gauss(self.weight, 1.0) for _ in range(n)]

    def load_weight(self, weight):
        self.weight = weight

@ray.remote(num_cpus=1)                  # Task：打完分就结束，不保留状态
def calc_reward(question, answers):
    return [-abs(a - (question + 5)) for a in answers]  # 正确答案是 题目 + 5

@ray.remote(num_cpus=1)                  # 集群里改成 num_gpus=1，里面是训练框架
class Trainer:
    def __init__(self):
        self.weight = 0.0

    def update(self, question, answers, rewards):
        mean = sum(rewards) / len(rewards)              # GRPO：和同一道题的平均分比
        grad = sum((r - mean) * (a - question - self.weight)
                   for a, r in zip(answers, rewards)) / len(answers)
        self.weight += 0.5 * grad
        return self.weight

if __name__ == "__main__":
    ray.init()                                          # 连到集群；没有集群就在本机起一个
    generators = [Generator.remote(seed) for seed in range(2)]
    trainer = Trainer.remote()
    for step in range(40):
        for generator, question in zip(generators, [10, 20]):
            answers = generator.generate.remote(question, 8)           # ① 生成
            rewards = calc_reward.remote(question, answers)            # ② 打分
            weight = trainer.update.remote(question, answers, rewards) # ③ 训练
        ray.get([g.load_weight.remote(weight) for g in generators])    # ④ 同步权重
        if step % 10 == 9:
            print(f"step {step + 1}: weight = {ray.get(weight):.2f}")  # 逐渐靠近 5
```

在一台没有 GPU 的笔记本上跑一次的输出（用的是 Ray 2.49.2，程序只用到基本接口）：

```text title="输出"
step 10: weight = 5.36
step 20: weight = 4.72
step 30: weight = 4.60
step 40: weight = 4.81
```

**说明**：

- **Driver 只经手引用**。`answers`、`rewards`、`weight` 都是 ObjectRef，① 到 ③ 的 `.remote()` 立即返回；Ray 按参数里的引用安排先后，`calc_reward` 等 `answers` 就绪，`update` 等 `rewards` 就绪。
- **只有 ④ 那一行在等**：`ray.get` 等两个生成 Actor 都换上新权重，下一轮才开始。这是 RL 训练的一步里「训练完再生成」的那道边界。
- **搬到集群上改什么**：把两个 Actor 类的 `num_cpus=1` 换成 `num_gpus=1`，类里面换成真正的 vLLM 和训练框架，`weight` 换成走 GPU 网络的权重同步。四步的骨架不变。

#### 2.4 为什么要两层

Ray 既叫分布式运行时，又有资源调度，容易让人以为它在和 Kubernetes 抢活。可以这么理解：

- **Kubernetes 是大房东**：把整套房子（Pod）租出去。它只认容器和硬件配额，不知道房子里住了谁。
- **Ray 是二房东**：租下几套房子，再把里面的房间（CPU、GPU）分给一个个租客。常驻的 Actor 是长租客，用完就走的 Task 是钟点客。房间不够时回去找大房东加租，空出来的房子退掉（开了 autoscaler 时，见[服务副本、Worker Pod 与节点扩容](#7-服务副本worker-pod-与节点扩容)）。二房东还负责在租客之间递东西：一个调用的结果交给下一个调用。

**全交给 Kubernetes 不行吗？** 设想把每次打分都做成一个 Kubernetes Job：

- **太慢**：每次调用都要创建 Pod、拉镜像、启动容器再销毁，开销以秒计，镜像没缓存时更久。Ray 复用已经启动好的 Python Worker 进程，派一个小 Task 的开销通常在毫秒级。Knative 这类 Serverless 平台保留预热好的实例，也是为了省掉这笔开销；但下面两条它们同样解决不了。
- **传不了对象**：容器 A 算出的 Python 列表或张量，没法直接作为参数交给容器 B 里的函数，只能自己落盘或走消息队列。Ray 用 ObjectRef 把结果交给下一个调用，写起来和单机传变量一样。
- **管不到进程**：Kubernetes 默认的 GPU 插件按整卡把 GPU 分给容器，一个 8 卡 Pod 里的 8 个进程各用哪张卡，它管不着。哪个进程用哪张卡、两个角色能否共用一张卡（`num_gpus=0.5`），要靠 Ray 在进程一级分配。

反过来，全交给 Ray 也不行：多租户的配额与排队、机器的上下线、和非 Ray 负载共用集群，这些是 Kubernetes（或 Slurm）的强项，Ray 不管。所以分工是：

- **Kubernetes 管机器和容器**：分钟到小时级才变一次，向物理集群要资源，划出几个大框。
- **Ray 管代码里的函数和模型进程**：每次 `.remote()` 都可能做一次决定，在 Kubernetes 划好的框里把函数和常驻模型放到具体的 CPU、GPU 上，并替它们传数据。

这个例子做了简化：verl 常让训练和生成共用同一组卡（见[verl：资源池放 Worker，Worker 组分发调用](#6-verl资源池放-workerworker-组分发调用)），Kubernetes 层还可以加上 Kueue 或 Volcano 管排队和整组启动（见[Kubernetes 层的成组调度与 Placement Group](#4-kubernetes-层的成组调度与-placement-group)）。

> [!NOTE] 大数据经验参照：Spark、Flink、Ray 与 Kubernetes 的搭配
>
> Spark、Flink 跑在 Kubernetes 上也是同一个套路：先向 Kubernetes 要一批容器，再自己决定把成千上万个任务塞进哪个容器。
>
> | 对比项 | Spark on Kubernetes | Flink on Kubernetes | Ray on Kubernetes |
> |---|---|---|---|
> | 向 Kubernetes 要什么 | Driver 申请 Executor Pod | JobManager 申请 TaskManager Pod | KubeRay 按 YAML 建 Head Pod 和 Worker Pod |
> | 拿到容器后自己调度什么 | 把 task 排进 Executor 的 core | 把 subtask 排进 TaskManager 的 slot | 把 Task、Actor 排进每个 Pod 申报的 CPU、GPU |
> | 调度的对象长什么样 | 同一个 stage 里同构的数据处理 task | 提交时就确定的算子拓扑 | 任意 Python 函数和常驻进程，程序边跑边提交 |
> | 有没有常驻的 GPU 进程 | 一般没有 | 一般没有 | 有：加载好模型的 vLLM、训练进程都是 Actor |
>
> Table: Spark、Flink、Ray 与 Kubernetes 的搭配方式
>
> 这张表比的是资源怎么来、容器里排什么；[Driver、Task、Actor 与 ObjectRef](#1-drivertaskactor-与-objectref)一节的「流计算经验参照」比的是编程模型：计算图什么时候确定、状态怎么恢复。
>
> vLLM、PyTorch 拿到卡以后也自己调度，但排的东西不一样：
>
> - **vLLM** 排的是请求和 KV cache 块，决定每一步把哪些请求凑成一批。
> - **PyTorch 分布式训练**让每个 rank 跑同一段代码，靠集合通信对齐，基本不在运行时派活。
> - 两者的进程数都在启动时定死。Spark、Flink、Ray 排的是用户写的任意计算，进程还能在多台机器间增减。
>
> 在本节的例子里三层是套着的：Kubernetes 放 Pod，Ray 在 Pod 里放 Actor，vLLM 和 PyTorch 在各自的 Actor 里排请求、跑训练步。

### 3. Ray 在 AI 软件栈里的位置

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Ray 的分层架构：上层库与外部框架并列在 Ray Core 之上
flowchart TB
    subgraph TOP["Ray Core 之上：两块并列"]
        direction LR
        LIBS["<b>Ray 上层库（Ray 自带）</b><br/>• Ray Data：批数据处理<br/>• Ray Train：分布式训练编排<br/>• Ray Tune：试验与超参搜索<br/>• Ray Serve：在线服务<br/>• RLlib：强化学习算法"]
        ENGINES["<b>外部框架与引擎</b><br/>• PyTorch：模型计算与 collective<br/>• vLLM：推理与请求批处理<br/>• verl、OpenRLHF：RL 训练流程"]
        LIBS <-. "可以组合：<br/>Serve 部署 vLLM<br/>Train 启动 PyTorch" .-> ENGINES
    end
    subgraph MID["分布式运行时"]
        direction TB
        CORE["<b>Ray Core</b><br/>• Task、Actor、ObjectRef<br/>• 在 Ray 节点上放置调用、传递对象"]
    end
    subgraph BOTTOM["集群与资源"]
        direction TB
        CLUSTER["<b>Kubernetes、Slurm</b><br/>• 管节点、配额<br/>• 决定 Pod 或作业落在哪台机器"]
    end
    TOP -- "调用 Task、Actor 接口" --> MID
    MID -- "运行在集群分配的机器上" --> BOTTOM
```

**说明**：

- 最上层的两块是并列的，都直接建在 Ray Core 之上，区别只在来源：左边是 Ray 项目自带的库，右边是 Ray 之外的框架。
- 外部框架用 Ray 有两种方式：
  1. **直接用 Core**：verl 和 [OpenRLHF v0.12.0 的训练入口](https://github.com/OpenRLHF/OpenRLHF/blob/v0.12.0/openrlhf/cli/train_ppo_ray.py)用 Actor 组织训练、生成、打分等角色；vLLM 的 Ray 后端用 Ray 在多台节点上放置 rank。这条路不经过任何上层库，所以用 verl 并不需要 RLlib。
  2. **由上层库承载**：Ray Serve 用 `ray.serve.llm` 把 vLLM 部署成在线服务，Serve 管副本数和请求路由，vLLM 管推理；Ray Data 用 `ray.data.llm` 调 vLLM 做离线批量推理；Ray Train 的 `TorchTrainer` 启动一组 Worker 并建好 PyTorch 进程组。这时是上层库调用外部框架，外部框架本身不依赖上层库。
- 外部框架各自的职责不交给 Ray：PyTorch 的进程组负责 collective，vLLM 的 Scheduler 决定一轮推理处理哪些请求。图中的外部框架也不是都离不开 Ray，单机 vLLM、`torchrun` 启动的 PyTorch 训练都不需要它。
- Anyscale 是托管 Ray 的平台，不是另一套 Actor 编程接口。

### 4. 什么时候引入 Ray

| 负载 | 先考虑 | 什么时候再引入 Ray |
|---|---|---|
| 固定数量的 rank 跑同一份 PyTorch 训练代码 | `torchrun` 启动进程组；需要排队时用 Kubernetes 或 Slurm | 训练只是流程的一段，还要在线派发生成、打分等不同角色，且要复用常驻模型 |
| 一批可独立启动、结束的容器作业 | Kubernetes Job；队列和配额交给 Kueue，或在 HPC（High-Performance Computing，高性能计算）集群用 Slurm | 要在一次作业内反复派发函数、传递结果和复用 Actor。Ray 可以跑在作业里面，不替代集群队列 |
| 数据仓库的批量抽取、转换和加载 | Spark；已有 Python 数组、表或任务图，先评估 Dask | 流水线要直接衔接 CPU／GPU 模型和常驻推理进程时，比较 Ray Core 或 Ray Data |
| Web 请求之后发邮件、生成报表等后台任务 | Celery 等消息队列式任务系统 | 主要开销来自跨节点的计算依赖、数据移动和有状态 Worker，而不是消息投递 |

Table: 按调度对象选工具，不按是否用了 GPU 选

已经决定用 Ray 之后，再选用哪一层：

| 负载 | 用哪一层 | 它负责什么 |
|---|---|---|
| 离线处理一批记录 | Ray Data | 把数据切块、分派给 Worker、控制在途的数据量 |
| 把模型暴露成在线接口 | Ray Serve | 副本数、请求路由和按负载扩缩容；已有 vLLM 引擎时，Serve 在外层接入它，推理仍由 vLLM 负责 |
| 只需要把 vLLM 的多个 rank 放到多台节点上 | vLLM 的 Ray 后端 | 放置 rank，不需要 Serve |
| RL 训练 | verl、OpenRLHF 这类框架 | 框架直接用 Core 的 Actor 和 placement group，不经过 RLlib |

Table: 按负载选上层库或外部框架

## 三、编程模型

### 1. Driver、Task、Actor 与 ObjectRef

第二章的四个词，这里说清每一种在哪个进程运行、什么时候结束：

| 角色 | 代码里怎么出现 | 在哪个进程运行 | 什么时候结束 |
|---|---|---|---|
| Driver | 你执行 `python main.py`，脚本里调用 `ray.init()` | 你启动的这个进程本身 | 脚本退出 |
| Task | 用 `@ray.remote` 修饰一个**函数**；`f.remote(...)` 每调用一次就是一个 Task | Ray 从池里借出的一个空闲 Worker 进程 | 函数返回；Worker 回到池里，接下一个 Task |
| Actor | 用 `@ray.remote` 修饰一个**类**；`C.remote(...)` 创建一个 Actor | Ray 为它单独启动的 Worker 进程，之后它的方法都在这里执行 | 所有句柄都失效，或创建它的进程退出，或被 `ray.kill` |
| ObjectRef | `.remote(...)` 的返回值；调用立即返回，不等计算完成 | 引用在调用方手里，结果的字节由 Ray 保管 | 没有任何进程再持有这个引用 |

Table: Ray 程序里的四种角色

- **Driver** 是提交调用的入口进程，最后也是它取回结果。在笔记本上 `ray.init()` 时，Ray 在本机启动一个单节点集群，Driver 就跑在这台机器上；连到多节点集群时，Driver 所在的机器只是其中一台节点。
- **Worker 进程**是 Ray 在每台节点上启动的 Python 进程，真正执行函数和方法的是它们，不是 Driver。
- **Task** 不保留状态：同一个函数调用两次，可能落在两个不同的 Worker 上，第二次看不到第一次的局部变量。
- **Actor** 保留状态：构造函数在它的专属进程里执行一次，`self` 上的字段在之后的每次方法调用中都还在。适合放加载好的模型、计数器、连接池这类初始化很贵的东西。
- **ObjectRef** 指向一个尚未或已经算出的结果。可以把它交给下一个调用，Ray 等结果就绪再执行那个调用；也可以用 `ray.get(ref)` 阻塞等待并取回值。

> [!NOTE] 流计算经验参照：Flink、Storm
>
> 把计算拆成节点、按依赖分到集群上跑，Ray 和 Flink、Storm 确实相像；Actor 也像 Flink 里带状态的算子。区别在下面三处：
>
> | 对比项 | Flink、Storm | Ray |
> |---|---|---|
> | 计算图什么时候确定 | 提交前先声明拓扑（Flink 的 JobGraph、Storm 的 topology），运行中结构不变 | Python 程序边跑边提交调用，上一步的结果可以决定下一步派几个 Task、发给哪个 Actor |
> | 流过的是什么 | 持续到来的记录流，每个算子逐条或逐窗口处理 | 一次调用产出一个不可变对象，下一次调用拿它当参数 |
> | 状态丢了怎么办 | 框架负责：Flink 定期给算子状态做 checkpoint，失败后从最近的 checkpoint 恢复并重放之后的数据 | Ray 能重建 Actor 进程，但不替 Actor 存 `self` 上的状态，checkpoint 由应用自己做（见[故障恢复](#七故障恢复)） |
>
> Table: Ray 与 Flink、Storm 的区别

### 2. 示例程序：两个 Task 与一个 Actor

下面的例子只用 CPU。两个 Task 分别统计一批样本里每条样本的 token 数，一个 Actor 把这些长度累加成总数。两批之间没有依赖，可以同时算；每次累加都要等对应批次的长度就绪。

```python title="两个 Task 把结果交给一个常驻 Actor"
import ray

ray.init(num_cpus=3)  # 本机单节点集群，3 个逻辑 CPU：Actor 占 1 个，两个 Task 各 1 个

# Task：@ray.remote 修饰函数，每次 .remote() 调用就是一个 Task
@ray.remote(num_cpus=1)
def lengths(samples):
    return [len(sample) for sample in samples]

# Actor：@ray.remote 修饰类，Counter.remote() 启动一个常驻进程
@ray.remote(num_cpus=1)
class Counter:
    def __init__(self):
        self.tokens = 0

    def add(self, batch_lengths):
        self.tokens += sum(batch_lengths)
        return self.tokens

counter = Counter.remote()               # ① 创建 Actor，返回句柄
ref1 = lengths.remote([[10, 20], [30]])  # ② Task 1：批 1 有两条样本，结果是 [2, 1]
ref2 = lengths.remote([[40, 50, 60]])    # ② Task 2：批 2 有一条样本，结果是 [3]
total1 = counter.add.remote(ref1)        # ③ 传的是引用，不是 [2, 1]
total2 = counter.add.remote(ref2)        # ③ 同一调用方提交，排在 total1 之后执行
assert ray.get(total2) == 6              # Driver 只在这一行等待
ray.shutdown()
```

前面每一行 `.remote()` 都立即返回，Driver 不等任何计算，只在 `ray.get` 那一行等待[^driver-get]。`add` 的参数写的是 `ref1`，执行时收到的却是 `[2, 1]`：Ray 先等 Task 1 算完，再把值交给方法[^top-level-ref]。同一个调用方对一个普通 Actor（一次只执行一个方法）先后提交的方法，按提交顺序执行[^actor-order]，所以 `add(ref1)` 一定在 `add(ref2)` 之前。

![示例程序的运行视图](/img/in-post/ray-actors-placement-groups-and-kuberay-run-view.svg)

**说明**：

- ① Driver 创建 Actor。Ray 为 Counter 单独启动一个 Worker 进程并执行 `__init__`；Driver 拿到的是句柄 `counter`，不是对象本身。
- ② Driver 提交两个 Task，各拿到一个 ObjectRef。两个 Task 借两个空闲 Worker 同时执行，执行完 Worker 回到池里。
- ③ Driver 提交两次 `add`，参数写的是 `ref1`、`ref2`。程序不停下来等值，这两个调用先挂着。
- ④ 两个 Task 算完，`[2, 1]` 和 `[3]` 随「执行完成」的回复回到 Driver 进程，存在它自己的内存里。
- ⑤ 引用就绪后，Ray 把值放进挂着的 `add` 调用，发给 Actor。`self.tokens` 先变成 3，再变成 6。
- ⑥ 返回值 3、6 同样随回复回来，`ray.get(total2)` 取到 6。

取值、把值填进参数这些事由 Driver 进程里的 Ray 运行时在后台做，你的代码只碰引用。结果大于 100 KiB 时走另一条路：字节放进对象存储，不经过 Driver，见[对象的两条路径](#2-对象的两条路径随回复返回或放进对象存储)。

### 3. 按完成顺序处理结果：`ray.wait`

上面的程序有一个问题：假设 Task 1 要 10 秒、Task 2 只要 1 秒。`add(ref2)` 排在 `add(ref1)` 之后，即使 `ref2` 在第 1 秒就绪，Actor 也要等到第 10 秒以后才处理它。RL 的生成阶段正是这种情况：同一批里有的回答很短，有的很长，先算完的应该先交给下游。

`ray.wait` 解决这个问题：给它一组 ObjectRef，它返回已就绪的和仍在计算的两组引用。

![按提交顺序处理与用 ray.wait 处理的时间轴](/img/in-post/ray-actors-placement-groups-and-kuberay-wait-timeline.svg)

和上一段程序相比，`lengths` 多了一个 `seconds` 参数，提交 `add` 的地方换成了 `while` 循环：

```python title="谁先算完先交给 Actor"
import time

import ray

ray.init(num_cpus=3)

@ray.remote(num_cpus=1)
def lengths(samples, seconds):
    time.sleep(seconds)  # 模拟耗时不同的批次
    return [len(sample) for sample in samples]

@ray.remote(num_cpus=1)
class Counter:
    def __init__(self):
        self.tokens = 0

    def add(self, batch_lengths):
        self.tokens += sum(batch_lengths)
        return self.tokens

counter = Counter.remote()
refs = [
    lengths.remote([[10, 20], [30]], 10),  # 批 1：要 10 秒
    lengths.remote([[40, 50, 60]], 1),     # 批 2：只要 1 秒
]
pending = list(refs)
order = []
while pending:
    # 等任意一个结果就绪；fetch_local=False：不把结果拉到 Driver 所在节点
    ready, pending = ray.wait(pending, num_returns=1, fetch_local=False)
    order.append(refs.index(ready[0]))
    total_ref = counter.add.remote(ready[0])
assert order == [1, 0]  # 批 2 先交给 Actor
assert ray.get(total_ref) == 6
ray.shutdown()
```

**说明**：

- `num_returns=1` 表示凑够一个就绪的引用就返回。循环每转一圈，就把刚就绪的那一批交给 Actor。按上面的假设，第 1 秒交出批 2，第 10 秒交出批 1。
- `ray.wait` 默认会把就绪对象的字节拉到 Driver 所在的节点，方便接下来 `ray.get`。这里 Driver 只是把引用转交给 Actor，自己不读值，所以用 `fetch_local=False` 省掉这次传输。
- 批次源源不断时，不要一次提交全部 Task：给 `pending` 的长度设个上限，满了就先 `ray.wait` 等一个完成再补交一个，免得在途的结果占满对象存储。

### 4. 调用方、Actor 并发与生命周期

#### 4.1 谁能提交调用
Task 和 Actor 也能提交调用，Driver 不是唯一的调用方。例如一个 rollout Task 内部可以再给奖励模型的 Actor 发 `score.remote(...)`。前面说的「按提交顺序执行」只对同一个调用方成立：Driver 和这个 rollout Task 各自发给同一个 Actor 的方法，互相之间不保证先后。

#### 4.2 一个 Actor 同时执行几个方法

有三种模式：

![同一个 Actor 收到两个方法调用时怎样执行](/img/in-post/ray-actors-placement-groups-and-kuberay-actor-concurrency.svg)

| 模式 | 怎么声明 | 同时执行几个方法 | 修改 `self` 时要注意什么 |
|---|---|---|---|
| 普通 Actor | 方法用普通 `def` | 一个，后到的排队 | 无需加锁，所有方法串行 |
| Async Actor | 方法写成 `async def` | 多个在一个事件循环里交错，默认上限 1000，用 `max_concurrency` 调整 | 一个方法在 `await` 处让出时，另一个方法可能改了 `self` |
| Threaded Actor | 普通 `def`，创建时 `.options(max_concurrency=N)` | 最多 N 个，在线程池里真正并发 | 要自己加锁 |

Table: Actor 的三种并发模式

推理服务这类大部分时间在等 I/O 的 Actor 常写成 Async Actor，一个进程同时挂着上千个在途请求；训练 Worker 一般用普通 Actor，一次只做一件事。「按提交顺序执行」只对普通 Actor 成立，后两种不保证先后。

#### 4.3 Actor 活多久、怎么被找到

默认情况下，所有句柄都失效（例如变量被回收），或者创建它的进程退出，Actor 就会被终止。两个选项改变这一点：

- `name="counter"`：给 Actor 起名。同一个 namespace（命名空间，`ray.init(namespace=...)` 指定；不指定时每个作业各有一个匿名的）里的其他程序可以用 `ray.get_actor("counter")` 拿到句柄。命名不延长寿命，创建它的作业退出，Actor 照样终止。
- `lifetime="detached"`：Actor 的寿命脱离创建它的作业，作业退出后它仍在运行，直到有人调用 `ray.kill`。一个作业启动常驻的服务 Actor、另一个作业按名字找它时，两个选项一起用。

### 5. Worker 的运行环境

远端 Worker 得有调用所需的软件和文件。在 Driver 的 Python 里能 import 一个包，不代表其他节点的 Worker 也装了它：例如 Driver 节点装了 `transformers`，另一台节点没装，Task 落到那台节点时才报 `ModuleNotFoundError`。

有两种办法：

1. 长期不变的依赖预装进镜像或集群环境，每台节点都一样。
2. 用 `runtime_env` 在提交时分发：`working_dir` 把本地工作目录上传给所有 Worker，`pip` 列出要装的包；可以对整个作业声明，也可以给单个 Task 或 Actor 单独声明。

```python title="为整个作业分发工作目录和 Python 包"
ray.init(runtime_env={"working_dir": ".", "pip": ["requests"]})
```

> [!NOTE] 大数据经验参照：把依赖送到远端进程
>
> Spark、Flink 遇到的是同一个问题，常见的办法是把依赖和代码打成一个 fat jar 一起提交：
>
> | 对比项 | Spark | Flink | Ray |
> |---|---|---|---|
> | 常见做法 | 打成 assembly jar（uber jar），连同 `--jars` 列出的 jar 随提交传到集群；在 Kubernetes 上也常打进镜像 | 打成 fat jar；Kubernetes 的 Application 模式常把它打进镜像，用 `local://` 指向 | 打进镜像，或用 `runtime_env` |
> | Python 依赖 | `--py-files` 分发 `.py`、`.zip`、`.egg`；`--archives` 分发打包好的虚拟环境 | PyFlink 用 `-pyfs` 分发文件，`-pyarch` 分发虚拟环境压缩包 | `runtime_env` 的 `pip`、`uv`、`conda`、`working_dir` |
> | 一份依赖管多大范围 | 整个应用 | 整个作业 | 整个作业，也可以给单个 Task 或 Actor 另配一份 |
> | 什么时候装到远端 | 提交时随应用分发 | 提交时随作业分发 | 默认在某个 Task 或 Actor 第一次用到时，在它落到的节点上安装，之后缓存复用 |
>
> Table: Spark、Flink、Ray 怎样把依赖送到远端进程
>
> **说明**：
>
> - 依据：Spark v4.2.0 的 [`submitting-applications.md`](https://github.com/apache/spark/blob/v4.2.0/docs/submitting-applications.md) 与 [`python_packaging.rst`](https://github.com/apache/spark/blob/v4.2.0/python/docs/source/tutorial/python_packaging.rst)，Flink 2.3.0 的 [`cli.md`](https://github.com/apache/flink/blob/release-2.3.0/docs/content/docs/deployment/cli.md) 与 [`native_kubernetes.md`](https://github.com/apache/flink/blob/release-2.3.0/docs/content/docs/deployment/resource-providers/native_kubernetes.md)，Ray 2.61.0 的 [`handling-dependencies.md`](https://github.com/ray-project/ray/blob/ray-2.61.0/doc/source/core/handling-dependencies.md)。
> - Ray 多出来的是按调用配环境：同一个集群里，一个 Actor 用 vLLM 需要的包，另一个 Task 用另一版 `transformers`，互不干扰。代价是第一次调用要等安装，大的依赖仍建议打进镜像。

## 四、架构与对象

### 1. 节点、进程与集群元数据

一个 Ray 集群由一个 Head 节点和零个或多个 Worker 节点组成。

**Head 节点**首先也是一台普通的 Ray 节点：它有自己的 raylet、对象存储和 Worker 进程，也能跑 Task 和 Actor。它比 Worker 节点多跑一组整个集群只有一份的进程：

- **GCS**：集群元数据的总账，见下表。其他节点执行 `ray start --address=<Head 地址>:6379` 加入集群，连的就是它。
- **Dashboard 与作业提交服务**：`ray job submit` 和 KubeRay 的 RayJob 都把作业交到这里，作业的 Driver 默认就在 Head 上运行。
- **Autoscaler**：看还有哪些资源需求没被满足，决定加减 Worker 节点（见[服务副本、Worker Pod 与节点扩容](#7-服务副本worker-pod-与节点扩容)）。在 KubeRay 里，它是 Head Pod 里的一个 sidecar 容器，名为 `autoscaler`。

因为这些进程只有一份，Head 退出时整个集群随之失效，除非开启 GCS 容错（见[对象和集群元数据的恢复](#2-对象和集群元数据的恢复)）。集群大了以后，常把 Head 的 `num-cpus` 设为 0（KubeRay 的示例 YAML [`ray-cluster.autoscaler.yaml`](https://github.com/kuberay-project/kuberay/blob/v1.8.0/ray-operator/config/samples/ray-cluster.autoscaler.yaml) 就这么写），让 Ray 不往 Head 上放 Task 和 Actor，免得计算负载拖慢 GCS。

![Ray 集群的组成：一个 Head 节点与若干 Worker 节点](/img/in-post/ray-actors-placement-groups-and-kuberay-cluster.svg)

**说明**：

- 虚线是控制面：每台节点的 raylet 启动时向 GCS 注册，之后持续上报资源。Head 自己的 raylet 也一样，图里省略了。
- 粗线是数据面：对象在节点的对象存储之间直接复制，不经过 Head。
- Driver 提交 Task、调用 Actor 方法时，直接找各节点的 raylet 和 Actor 进程，图里没有画出这些箭头；本节后面的流程图画的就是这一段。

**怎样把集群建起来**：单机上 `ray.init()` 会顺手启动一个本地 Ray。多节点时要先把集群起起来，再让程序连上去。手动启动的过程如下：

1. 执行 `ray get-auth-token --generate` 生成 token（默认存在 `~/.ray/auth_token`），把它复制到每台机器和每个客户端。
2. 在一台机器上执行 `ray start --head`，它成为 Head，运行 GCS。
3. 在其他机器上执行 `ray start --address=<Head 地址>:6379`，每台机器启动自己的 raylet，向 GCS 注册并申报资源。
4. 程序里用 `ray.init(address="auto")` 或通过 Ray Jobs 提交，连到这个集群。

> [!NOTE] 手动建集群要先有 token
>
> 第 1 步是因为 token 认证默认打开：没有 token 时 `ray start --head` 直接报错退出，token 不对的节点和客户端连不上。不需要认证时，在每台机器和每个客户端上设 `RAY_AUTH_MODE=disabled`。单机上 `ray.init()` 启动本地集群时会自己生成 token，前面的示例程序不用改（[`token-auth.md`](https://github.com/ray-project/ray/blob/ray-2.61.0/doc/source/ray-security/token-auth.md)）。

在 Kubernetes 上，这几步由 KubeRay 代劳，一个 Ray 节点就是一个 Pod，见[KubeRay：在 Kubernetes 上建 Ray 集群](#五kuberay在-kubernetes-上建-ray-集群)。

每台节点上运行着下面这些进程和组件：

| 组件 | 在哪 | 管什么 | 在示例程序里做什么 |
|---|---|---|---|
| Driver | 运行入口脚本的那台节点，常常是 Head | 提交调用、持有结果引用 | 提交两个 Task、创建 Counter、最后 `ray.get` |
| raylet | 每台节点一个 | 本节点的资源账、Worker 进程池；进程内还有对象存储和 Object Manager | 收到「要一个 Worker 跑 lengths」时，看本节点还有没有空闲 CPU |
| Worker 进程 | 每台节点若干个 | 执行 Task，或承载一个 Actor | 跑 `lengths`；承载 Counter |
| 对象存储（Plasma） | 每台节点一份，raylet 进程里的共享内存 | 存放大结果 | 存放一个大的 `lengths` 结果 |
| Object Manager | 每台节点一个，在 raylet 进程里 | 在节点之间传输对象 | 把节点一上的结果传到节点二 |
| GCS（Global Control Service，全局控制服务） | Head 上一个 | 节点列表、Actor 和 placement group 等集群元数据；创建 Actor 时参与选节点 | 为 Counter 选节点；之后的 `add` 调用不经过它 |

Table: Ray 节点上的进程与组件

Driver 可以运行在 Head 上，但不是 Head 的另一种叫法。GCS 也不是每次函数调用或对象传输的中转站：普通 Task 由调用方和 raylet 直接安排，Actor 的方法调用从调用方直接发到 Actor 进程。

下图把[示例程序：两个 Task 与一个 Actor](#2-示例程序两个-task-与一个-actor)一节的程序放到两台节点上：Task 落在节点一，Counter 落在节点二。

![一次 Task 的结果交给另一节点上的 Actor](/img/in-post/ray-actors-placement-groups-and-kuberay-cross-node.svg)

**说明**：

- ①② 创建 Actor 时，Driver 把请求交给 GCS。GCS 选一个资源够的节点（这里是节点二），让那台节点的 raylet 启动一个 Worker 进程来承载 Counter。
- ③ 普通 Task 不经过 GCS：Driver 直接向 raylet 要一个 Worker，raylet 把本节点的空闲 Worker 借给它（借不到时怎么办见[逻辑资源与单个调用的放置](#2-逻辑资源与单个调用的放置)）。
- ④ 之后每次 `counter.add.remote(...)`，Driver 都直接发给节点二上的 Actor 进程。已经创建的 Actor 不会因为另一台节点更空就迁过去。
- ⑤⑥⑦ `lengths` 的大结果先写入节点一的对象存储；Actor 要用时，Object Manager 把它复制到节点二，Actor 从本节点的对象存储读取。

### 2. 对象的两条路径：随回复返回或放进对象存储

一次调用的结果有两种去处：

1. **小结果随回复返回。** 不超过 100 KiB（`max_direct_call_object_size` 的默认值）的结果，随执行完成的回复直接交给调用方，存在调用方进程自己的内存里。示例程序里的 `[2, 1]`、`3`、`6` 都走这条路。
2. **大结果放进对象存储。** 更大的结果写入执行节点的 Plasma 对象存储，调用方只记下「在哪台节点」。一批图像张量、一份打分结果表通常走这条路。

![一次调用的结果走哪条路](/img/in-post/ray-actors-placement-groups-and-kuberay-object-paths.svg)

对象存储有几个特性：

- 每台节点一份，是共享内存。同一台节点上的多个 Worker 读同一个 NumPy 数组时可以零拷贝，直接映射同一块内存。
- 对象写入后不可变，所以可以放心地在多个节点各存一份副本。远端消费者用到时，Object Manager 才把它复制过去。跨节点不是零拷贝。GPU 张量默认要先拷到 CPU 内存，才能放进对象存储。
- 共享内存吃紧时，Ray 把对象溢写到磁盘（Object Spilling），用到时再读回。溢写只是为了腾内存，不是应用的 checkpoint。

> [!NOTE] GPU 张量的第三条路：Ray Direct Transport
>
> Ray 2.61.0 提供了实验性的 [Ray Direct Transport](https://github.com/ray-project/ray/blob/ray-2.61.0/doc/source/core/direct-transport/index.md)（alpha）：给返回张量的 Actor 方法加上 `@ray.method(tensor_transport="nccl")`（或 `"gloo"`、`"nixl"`），返回的 `torch.Tensor` 就留在原来的 GPU 上，Ray 只记引用；这个引用传给另一个 Actor 时，张量在两个 Actor 之间直接传，不经过 CPU 和对象存储。
>
> - 只支持 `torch.Tensor`，只支持 Actor，不支持普通 Task。
> - 用 NCCL、Gloo 时要先把相关的 Actor 建成一个 collective group；NIXL 不用。
> - 这样的对象是**可变**的：Ray 只持有引用，发送方在传输前原地改了张量，接收方会看到改后的值。
>
> vLLM v0.35.0 的权重传输引擎 `sharded_rdt` 就建在它上面：每个推理 worker 通过 NIXL，从训练侧的 Actor 里拉取自己那一片权重；verl 里对应的后端叫 `vllm_sharded_rdt`（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)）。

### 3. 对象的所有权与回收

每个对象都有一个 **Owner（所有者）**：发起那次 `.remote()` 调用的进程。示例程序里，`ref1` 的 Owner 是 Driver，尽管算出结果的是 Task Worker，结果的字节也可能在另一台节点上。Owner 为它拥有的每个对象记三件事：

- 结果是否已就绪；
- 字节在哪些节点上有副本；
- 还有谁持有这个引用：Owner 自己的变量、已提交但还没执行的调用、把引用转交出去后的其他进程。

最后一项就是分布式引用计数。计数归零后，Ray 释放所有副本。按两台节点的情形，`ref1` 的一生如下：

| 时刻 | Owner（Driver）记着什么 | 字节在哪 |
|---|---|---|
| `lengths.remote()` 返回 | `ref1` 未就绪；Driver 的变量持有 1 个引用 | 还没有 |
| Task 1 在节点一完成 | `ref1` 已就绪，位置：节点一 | 节点一的对象存储 |
| `counter.add.remote(ref1)` 提交 | 引用者多了一个：等着它的 `add` 调用 | 不变 |
| `add` 在节点二执行 | 位置：节点一、节点二 | 两台节点各一份 |
| `add` 完成，Driver 执行 `del ref1` | 没有引用者了 | 两份副本都被释放 |

Table: 一个大结果从创建到回收

表里第四行那一刻，Owner 进程里的记录如下。字段名取自 Ray 2.61.0 的 [`reference_counter.h`](https://github.com/ray-project/ray/blob/ray-2.61.0/src/ray/core_worker/reference_counter.h)：

![Owner 进程里的引用表：ref1 在 add 执行时的记录](/img/in-post/ray-actors-placement-groups-and-kuberay-ownership.svg)

**说明**：

- `local_ref_count` 数本进程里的变量，`submitted_task_ref_count` 数还没执行完、参数里带着这个引用的调用。`add` 执行完，后者减到 0；Driver 执行 `del ref1`，前者减到 0。
- `borrowers` 记的是把引用存下来的其他进程，例如 Actor 把 `ref1` 存进 `self`。它们放手时要通知 Owner，Owner 才能从这里删掉它们。
- `locations` 让需要这份字节的节点知道去哪里拉取；调用方为参数里带 `ref1` 的 Task 申请租约时，也按它挑存有字节的节点（见[逻辑资源与单个调用的放置](#2-逻辑资源与单个调用的放置)）。回收时 Owner 也按它逐个通知：给 `locations` 里的每台节点直接发释放请求。

{% include anim.html name="ray-actors-placement-groups-and-kuberay-ownership-steps" title="ref1 在 Owner 引用表里那一行从创建到删除的逐步演示（两台节点：Task 1 在节点一，Counter 在节点二）" %}

一个 Worker 丢掉自己的引用，不表示其他消费者也不再需要这个对象；只有 Owner 记录的所有引用者都放手，对象才会被回收。Owner 进程退出带来的后果见[对象和集群元数据的恢复](#2-对象和集群元数据的恢复)。

## 五、KubeRay：在 Kubernetes 上建 Ray 集群

### 1. 从 YAML 到 Pod

KubeRay 是 Kubernetes [Operator](# "tip: 一个常驻的控制器程序，监视某类自定义对象，把集群的实际状态调和成对象里声明的样子")。[节点、进程与集群元数据](#1-节点进程与集群元数据)一节里手动执行的几步，它在 Kubernetes 上替你做：你写一份 RayCluster，它建出 Head Pod、Worker Pod 和 Service，在每个 Pod 里执行 `ray start`。Ray 的 Task、Actor 和 placement group 仍由 Ray 自己管理。在云主机上做同样事情的是 VM Cluster Launcher。

下面是 [一个 RL 作业的两层放置](#2-一个-rl-作业的两层放置)一节 RL 例子里的集群（RayJob 的 `rayClusterSpec` 里写的就是这些字段），按 KubeRay 的示例 [`ray-cluster.autoscaler.yaml`](https://github.com/kuberay-project/kuberay/blob/v1.8.0/ray-operator/config/samples/ray-cluster.autoscaler.yaml) 删减：

```yaml title="一个 Head 加一组 8 卡 Worker 的 RayCluster"
apiVersion: ray.io/v1
kind: RayCluster
metadata:
  name: rl
spec:
  rayVersion: "2.61.0"
  enableInTreeAutoscaling: true      # Head Pod 里加一个 autoscaler sidecar
  autoscalerOptions:
    idleTimeoutSeconds: 60           # Worker 空闲 60 秒后删掉
  headGroupSpec:
    rayStartParams:
      num-cpus: "0"                  # 不往 Head 上放 Task 和 Actor
    template:
      spec:
        containers:
        - name: ray-head
          image: rayproject/ray:2.61.0
          resources:
            limits: {cpu: "4", memory: 16Gi}
  workerGroupSpecs:
  - groupName: gpu
    replicas: 2
    minReplicas: 0                   # autoscaler 在 min 与 max 之间加减
    maxReplicas: 4
    rayStartParams: {}               # 留空：按下面的 limits 补 --num-cpus、--num-gpus
    template:
      spec:
        containers:
        - name: ray-worker
          image: rayproject/ray:2.61.0-gpu
          resources:
            limits: {cpu: "64", memory: 512Gi, nvidia.com/gpu: "8"}
```

**说明**：

- **Pod 向 Ray 申报多少资源**：`rayStartParams` 没写的项，KubeRay 按 Ray 容器的 `limits` 补上 `--num-cpus`、`--num-gpus` 和 `--memory`（[`pod.go`](https://github.com/kuberay-project/kuberay/blob/v1.8.0/ray-operator/controllers/ray/common/pod.go)）。所以每个 Worker Pod 向 Ray 申报 `{"CPU": 64, "GPU": 8}`；Head 显式写了 `num-cpus: "0"`，申报的 CPU 是 0。
- **扩缩容**：`enableInTreeAutoscaling`、`minReplicas`／`maxReplicas`、`idleTimeoutSeconds` 三处配合，Ray autoscaler 才会在缺资源时加 Worker Pod、空闲时删掉。它不是作业提交器，也不替程序调节并发；整条链路见[服务副本、Worker Pod 与节点扩容](#7-服务副本worker-pod-与节点扩容)。
- **认证**：这份 YAML 没有写 `authOptions`，KubeRay v1.8.0 就给每个 Ray 容器加上 `RAY_AUTH_MODE=disabled`，建出来的集群不带 token 认证。要打开，在 `spec` 下写 `authOptions: {mode: token}`：KubeRay 生成 token 存进 Secret，并替各容器设好环境变量。
- **整组调度**：这份 YAML 没有配。要交给 Kueue 排队，在 `metadata.labels` 里加队列标签；用 Volcano 等批调度器时，Operator 要以 `--batch-scheduler` 启动。见[Kubernetes 层的成组调度与 Placement Group](#4-kubernetes-层的成组调度与-placement-group)。

![一份 RayCluster 经 KubeRay 调和成 Head Pod、Service 和 Worker Pod](/img/in-post/ray-actors-placement-groups-and-kuberay-raycluster.svg)

**这些 Pod 怎样建出来：**

- **角色写在 YAML 里。** RayCluster 分开写 `headGroupSpec` 和 `workerGroupSpecs`，KubeRay 按这两部分分别建 Pod。不是先要来一批 Pod、再从中挑一个当 Head。
- **启动命令不同。** Head Pod 执行 `ray start --head`；Worker Pod 执行 `ray start`，KubeRay 替它补上 `--address=<Head 的 Service>:6379`（[`pod.go`](https://github.com/kuberay-project/kuberay/blob/v1.8.0/ray-operator/controllers/ray/common/pod.go)），Worker 启动后去找 Head 报到。Service 名默认是 `<集群名>-head-svc`，这里是 `rl-head-svc`。Worker Pod 里默认还有一个 init 容器 `wait-gcs-ready`，等 Head 上的 GCS 就绪才放行 `ray start`。
- **Pod 逐个建出来，不保证同时到齐**，所以 Kubernetes 层要整组调度，见[Kubernetes 层的成组调度与 Placement Group](#4-kubernetes-层的成组调度与-placement-group)。
- **集群建好后还会变。** 开了 autoscaler 时，Ray 缺资源就让 KubeRay 加 Worker Pod，Worker 空闲超过 `idleTimeoutSeconds` 就删掉，见[服务副本、Worker Pod 与节点扩容](#7-服务副本worker-pod-与节点扩容)。这样缩到最后还剩一个 Head Pod；要连它一起回收，写 `idleTerminationOptions`：没有 Driver 连接的时间超过 `timeoutSeconds`，整个 RayCluster 就挂起（默认）或删除，它要求 autoscaler v2 和 Ray 2.60.0 以上。用 RayJob 时，提交作业才建集群；设了 `shutdownAfterJobFinishes`，作业结束集群就删掉。

### 2. RayCluster、RayJob、RayService

| KubeRay 对象 | 声明什么 | 控制器管理什么 |
|---|---|---|
| RayCluster | `headGroupSpec`、`workerGroupSpecs`、Pod 模板与副本数 | 调和 head／worker Pod 和相关 Service |
| RayJob | `entrypoint`；`rayClusterSpec` 或指向已有集群的 `clusterSelector` | 在目标 Ray 集群提交一次作业并跟踪状态 |
| RayService | `rayClusterConfig`、`serveConfigV2` | 管理 RayCluster、部署 Ray Serve 应用和服务入口 |

Table: KubeRay 的三种声明对象

- **RayCluster**：一个长期存在的 Ray 集群，多个作业轮流连上去用。
- **RayJob**：一次训练作业。KubeRay 按 `rayClusterSpec` 建一个集群，在里面执行 `entrypoint`（例如 `python train.py`），作业结束后可以把集群删掉；也可以用 `clusterSelector` 提交到已有集群。
- **RayService**：一个长期在线的推理服务。KubeRay 建集群并部署 `serveConfigV2` 里的 Serve 应用；`rayClusterConfig` 变了时，它先建好新集群、等 Serve 应用就绪再切换流量。

## 六、资源调度

### 1. Ray 与 Kubernetes 的两级调度

Kubernetes 和 Ray 都在「把东西放到机器上」，但放的东西不同，所以在 Kubernetes 上跑 Ray 时有两级调度：

| 对比项 | Kubernetes | Ray |
|---|---|---|
| 调度什么 | Pod（一组容器） | Task、Actor、placement group |
| 资源从哪来 | 节点上报的 CPU、内存、`nvidia.com/gpu` 等容量 | 每个 Ray 节点（KubeRay 下即每个 Pod）启动时申报的逻辑资源 |
| 多久做一次决定 | 创建 Pod 时；一个 Pod 通常运行几小时到几天 | 每次 `.remote()` 调用；一个作业里可以有成千上万次 |
| 看不见什么 | Pod 里在跑哪个 Task、哪个 Actor | 物理节点上没有分给 Ray Pod 的资源 |

Table: Kubernetes 与 Ray 的调度对象

[一个 RL 作业的两层放置](#2-一个-rl-作业的两层放置)一节的 RL 例子就是这两级：Kubernetes 把两个 8 卡 Worker Pod 放到两台机器上，Pod 启动后各向 Ray 申报 `{"GPU": 8}`；之后 Ray 把 16 个 Actor 各放到其中一张卡上，并在每轮训练中派发打分 Task。不用 Kubernetes 时，第一级由 Slurm 分配节点，或者由人在每台机器上执行 `ray start`。两级各自怎样做整组调度见[Kubernetes 层的成组调度与 Placement Group](#4-kubernetes-层的成组调度与-placement-group)，两级之间怎样联动扩容见[服务副本、Worker Pod 与节点扩容](#7-服务副本worker-pod-与节点扩容)。

### 2. 逻辑资源与单个调用的放置

`num_cpus=1`、`num_gpus=1` 是 Ray 调度器账上的**逻辑资源请求**，不是对进程的限制。以一台申报 `{"CPU": 4, "GPU": 1}` 的节点为例：

- **CPU**：最多同时放下 4 个 `num_cpus=1` 的 Task。如果某个 Task 实际开了 8 个线程，Ray 不会绑核也不会限流，只是账上记 1。
- **GPU**：给 `num_gpus=1` 的 Actor 分到 0 号卡时，Ray 在它的进程里设置 `CUDA_VISIBLE_DEVICES=0`，PyTorch 在这个进程里看到的 `cuda:0` 就是这张卡。
- **小数 GPU**：两个 `num_gpus=0.5` 的 Actor 可以分到同一张卡，但显存并不隔离。一个进程把显存用满，另一个照样 OOM，调度器不会替它留出空间。

节点也能声明自定义资源，例如在有本地索引的节点上申报 `{"index_cache": 1}`，让需要该索引的 Task 请求它；Ray 不会替节点安装索引。判断能否放下分两步：先看节点的总资源，判断**能不能放**（feasible）；再看剩余资源，判断**现在能不能放**（available）。没有节点申报这项资源和节点上这项资源正忙，都会让调用等待，但解决的办法不同：前者要加节点或改申报，后者等占用的调用结束就行。

**普通 Task 怎样找到 Worker。** 普通 Task 的放置是分布式的，不经过 GCS：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：调用方为一个 Task 申请 Worker 租约的过程
flowchart TB
    S["<b>调用方提交 Task</b><br/>例如 lengths.remote(...)，请求 1 个 CPU"]
    L["<b>选一台节点的 raylet，申请 Worker 租约</b><br/>• 参数已在某些节点上：选参数字节最多的节点<br/>• 否则：本节点的 raylet"]
    C{"剩余资源够吗？"}
    G["<b>raylet 借出一个空闲 Worker</b><br/>• 调用方把 Task 直接推给这个 Worker<br/>• 资源要求相同的后续 Task 可沿用这份租约"]
    P["<b>raylet 回复 spillback</b><br/>按它掌握的集群资源视图，指向另一台节点"]
    R["<b>调用方改向那台节点的 raylet 申请</b><br/>那台 raylet 同样先看本节点资源"]
    S --> L --> C
    C -- "够" --> G
    C -- "不够" --> P --> R --> C
```

![调用方为一个 Task 申请 Worker 租约的运行视图](/img/in-post/ray-actors-placement-groups-and-kuberay-lease.svg)

**说明**：

- ①② `lengths` 的参数里没有已在别处的对象，调用方先向本节点的 raylet A 申请；A 剩余 CPU 为 0，回复 spillback，指向它掌握的集群资源视图里还有空闲的节点 B。
- ③④ 调用方改向 raylet B 申请，B 借出 Worker W；若 B 也放不下，同样回复 spillback。
- ⑤ 之后 Task 由调用方直接推给 W，不再经过 raylet。
- **租约（lease）** 是 raylet 把一个 Worker 连同它占用的资源暂时借给调用方。调用方拿到租约后直接把 Task 发给这个 Worker，不必每个 Task 都问一次 raylet；租约空闲一段时间后还给 raylet。
- **选哪台 raylet**：调用方第一次申请时按数据局部性选。参数里有已在某些节点上的对象时，选存有最多参数字节的那台节点，减少数据传输；没有时找本节点。
- **spillback** 是 raylet 不能在本地放下时，告诉调用方去找哪台节点，由 raylet 按它掌握的集群资源视图决定。
- Actor 的创建不走这条路，由 GCS 参与选节点（见[节点、进程与集群元数据](#1-节点进程与集群元数据)一节的跨节点图）。创建之后的方法调用直接发到那个 Actor 进程，不会为每次调用重新选节点。
- 单个调用可以选 `SPREAD` 尽量分散，或用 `NodeAffinitySchedulingStrategy` 指定节点。这两种都只管单个调用，不为一组调用预留资源。

### 3. Placement Group 与整组预留

#### 3.1 逐个启动会互相等卡

集群一共两张空卡，作业甲和作业乙都要启动两个单卡 Actor 组成一组训练进程。两个作业同时开始，各自先启动一个 Actor，各占一张卡；接下来两个作业的第二个 Actor 都在等对方释放卡，谁也凑不齐两张，谁也不会退出。单个调用的调度看不到「这几个 Actor 要么一起放下，要么都别放」。

#### 3.2 整组预留：bundle 与两阶段预留

[Placement group](https://github.com/ray-project/ray/blob/ray-2.61.0/python/ray/util/placement_group.py)（资源预留组）解决的就是这个问题：一次提交若干 **bundle（资源包）**，每个 bundle 是一份资源需求，例如 `{"GPU": 1, "CPU": 1}`。规则有两条：

- 一个 bundle 内的资源必须在同一个 Ray 节点上满足；
- 组里的 bundle 全部找到位置才完成预留，否则一张卡也不占。

上面的例子换成两个作业各申请一个含两个单卡 bundle 的组，就只有一个作业能预留成功，另一个作业整组等待，不会先占一张卡。

「要么全占住，要么一张不占」分两个阶段做到（[`gcs_placement_group_scheduler.cc`](https://github.com/ray-project/ray/blob/ray-2.61.0/src/ray/gcs/gcs_placement_group_scheduler.cc)）：

1. **准备（prepare）**：GCS 为每个 bundle 选好节点，向这些节点的 raylet 各发一个准备请求，raylet 把资源先扣下。
2. **提交（commit）**：所有节点都答应了，GCS 再逐个通知提交，bundle 正式可用。只要有一个节点拒绝，GCS 就让已经扣下资源的节点全部退回，这个组回到等待队列，稍后重试。

{% include anim.html name="ray-actors-placement-groups-and-kuberay-pg-steps" title="两个作业抢两张卡的逐步演示：逐个启动与 placement group 整组预留（缩小为一台节点两张卡、每个作业两个单卡 Actor）" %}

#### 3.3 预留之后再绑定 Actor

下面的例子在笔记本上就能跑，用 1 个逻辑 CPU 代替一张卡；在集群里把 bundle 换成 `{"GPU": 1, "CPU": 1}`，Actor 加上 `num_gpus=1`：

```python title="预留两个 bundle，再把两个 Actor 绑上去"
import ray
from ray.util.placement_group import placement_group, remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

ray.init(num_cpus=2)  # 本机 2 个逻辑 CPU，当作两张卡

@ray.remote
class TrainWorker:
    def __init__(self, rank):
        self.rank = rank

    def node(self):
        return self.rank, ray.get_runtime_context().get_node_id()

pg = placement_group([{"CPU": 1}] * 2, strategy="STRICT_PACK")
ray.get(pg.ready())  # 两个 bundle 都占住以后才返回

workers = [
    TrainWorker.options(
        num_cpus=1,
        scheduling_strategy=PlacementGroupSchedulingStrategy(
            placement_group=pg, placement_group_bundle_index=rank
        ),
    ).remote(rank)
    for rank in range(2)
]
(rank0, node0), (rank1, node1) = ray.get([w.node.remote() for w in workers])
assert node0 == node1  # STRICT_PACK：同一个节点

remove_placement_group(pg)  # 归还两个 bundle；组里的 Actor 随之被终止
ray.shutdown()
```

预留和启动是两步：`pg.ready()` 返回只说明资源占住了，Actor 还要通过 `PlacementGroupSchedulingStrategy` 绑定到组内的某个 bundle，它的资源请求必须装得进这个 bundle。**组就绪不表示 Actor 已初始化，更不表示它们同时进入 collective。**

#### 3.4 四种策略：bundle 放到哪些节点

`strategy` 决定组里的 bundle 怎样分布到节点上。两个 bundle 各要一张 GPU，两个节点各有 2 张卡，CPU 足够：

![两个单卡 bundle 在四种策略下放到哪里](/img/in-post/ray-actors-placement-groups-and-kuberay-pg-strategies.svg)

| 策略 | 对 bundle 的约束 | 情形甲：两张空卡分居两节点 | 情形乙：四张卡全空 |
|---|---|---|---|
| `PACK` | 尽量用少的节点，可以拆开 | 两边各放一个 | 都放在一个节点 |
| `STRICT_PACK` | 必须全部同节点 | 等待某个节点空出两张卡 | 都放在一个节点 |
| `SPREAD` | 尽量分散，必要时可同节点 | 两边各放一个 | 两边各放一个 |
| `STRICT_SPREAD` | 必须每个 bundle 在不同节点 | 两边各放一个 | 两边各放一个 |

Table: 两个单卡 bundle 的组预留策略

若改成一个 `{"GPU": 2}` 的 bundle，四种策略都无法把它拆到两台机器。排障时先看组是不是还在等 bundle，而不是只看全局空卡数；组已经就绪但 Actor 仍没启动，再看它的资源请求是否装得进指定 bundle。

> [!NOTE] 要求落在同一个 NVLink 域
>
> 这四种策略只管「同节点还是分散」。一组 Actor 要跨多台节点、又必须落在同一个 NVLink 域（例如一个 GB300 NVL72 机柜）时，不传 `strategy`，改传 `topology_strategy={"ray.io/gpu-domain": "STRICT_PACK"}`：Ray 选一个放得下整组的域，再在域内放 bundle。这个参数还是 alpha，节点的 `ray.io/gpu-domain` 标签要自己用 `ray start --labels` 配好。

### 4. Kubernetes 层的成组调度与 Placement Group

上一节互相等卡的问题，在 Kubernetes 层还有一份：两个作业各要一个 RayCluster（1 个 Head Pod 加 2 个 8 卡 Worker Pod），同时提交后各起来一个 Worker Pod，各占 8 张卡等第二个，谁也凑不齐。Kubernetes 生态用 Volcano、Kueue 这类组件解决这个问题，原理见[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)。KubeRay v1.8.0 和它们的对接方式不同，差别在怎样算「齐」、由谁放行：

- **Volcano**：Operator 用 `--batch-scheduler=volcano` 启动。KubeRay 为每个 RayCluster 或 RayJob 建一个 Volcano PodGroup，`minMember` 是 1 个 Head 加上 Worker 的期望副本数（开了自动扩缩容时取最小副本数），整组 Pod 都放得下，Volcano 才一起调度（[`volcano_scheduler.go`](https://github.com/kuberay-project/kuberay/blob/v1.8.0/ray-operator/controllers/ray/batchscheduler/volcano/volcano_scheduler.go)）。
- **Kueue**（[v0.21.2](https://github.com/kubernetes-sigs/kueue/tree/v0.21.2/pkg/controller/jobs/rayjob)）：给 RayJob 或 RayCluster 加标签 `kueue.x-k8s.io/queue-name`。Kueue 先把对象挂起（`spec.suspend`），按队列配额整体判断 Head 和所有 Worker 的资源够不够，够了才放行，KubeRay 这时才创建 Pod。Kueue 管的是准入和配额，Pod 落到哪台机器仍由 kube-scheduler 决定。

> [!NOTE] 其他批调度器与两个细节
>
> - **YuniKorn、scheduler-plugins**：同样用 `--batch-scheduler` 选定，再给 RayCluster 加标签 `ray.io/gang-scheduling-enabled`，才开启整组调度。KubeRay 还支持 KAI Scheduler。
> - **Volcano 的 `subGroupPolicy`**：KubeRay 为 Head 和每个 worker group 各写一条，某个 group 没到最小副本数时，别的 group 多出来的 Pod 不能替它凑数（要 Volcano v1.14 以上）。
> - **Kueue 的 `waitForPodsReady`**：要求「Pod 在限定时间内全部就绪，否则退回队列」时，需要另外开启它。

| 对比项 | Volcano、Kueue（Kubernetes 层） | Placement group（Ray 层） |
|---|---|---|
| 成组的是什么 | 一个 RayCluster 的全部 Pod | 一组 bundle |
| 解决什么 | Ray 集群要么整个起来，要么整个排队；团队之间的队列与配额 | 已有的 Ray 集群里，一组 Actor 的资源一次占齐；bundle 同节点或分散的约束 |
| 什么时候决定 | 创建 RayCluster 或 RayJob 时，一次 | 程序运行中，每创建一组 Actor 时 |
| 看不见什么 | Pod 里哪几个 Actor 要一起放 | 还没加入 Ray 集群的机器 |

Table: Kubernetes 层与 Ray 层的成组调度

Pod 已经由 Kubernetes 整组分好，还需要 placement group 吗？需要，原因有四条：

1. **一个 Ray 集群里常有好几组 Actor。** [一个 RL 作业的两层放置](#2-一个-rl-作业的两层放置)里的 8 个 vLLM Actor 和 8 个训练 Actor 就是两组；一个长期存在的 RayCluster 上还可能先后跑多个作业。Pod 早已就位，组与组之间照样会出现上一节那种各占一半、互相等卡的情况。
2. **放置约束只有 Ray 层表达得了。** 要求一组训练 Actor 在同一台机器上、走机内 NVLink（`STRICT_PACK`），Kubernetes 只能约束 Pod 落在哪台机器，管不到 Pod 里的进程。
3. **扩容需求从这里来。** 放不下的 bundle 会被 Ray autoscaler 看到，再由它让 KubeRay 加 Worker Pod（见[服务副本、Worker Pod 与节点扩容](#7-服务副本worker-pod-与节点扩容)）。
4. **框架本身就用它。** vLLM、verl 都用 placement group 放进程（下面两节）。

反过来，只有 placement group 也不够：Kubernetes 层不整组调度时，一个 RayCluster 可能只起来一部分 Worker Pod，这些 Pod 占着卡，placement group 却永远等不齐剩下的 bundle。所以生产上常见的组合是：Kueue 或 Volcano 管 Pod 这一层的排队和整组启动，placement group 管 Ray 里面这一层。

### 5. vLLM：Placement Group 放 rank，MessageQueue 发指令

张量并行把一个模型切到多张卡上，每张卡上一个进程，叫一个 rank；rank 之间每层都要做 collective（all-reduce 等集合通信）交换部分结果。vLLM 用 Ray 把这些 rank 进程放到多台节点上。

vLLM v0.35.0 的 [`RayExecutorV2._init_executor`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/executor/ray_executor_v2.py) 先取得 placement group，再把每个 rank 的 `RayWorkerProc` Actor 绑定到指定 bundle。分工如下：

- **启动阶段**用 Ray：建进程、查每个进程分到哪张卡、初始化 Worker。
- **执行阶段**不再走 Ray 的方法调用：每一步的执行指令通过 vLLM 自己的 [MessageQueue](# "tip: vLLM 基于共享内存（跨节点时用 ZeroMQ）的广播队列，一次把指令发给所有 rank") 下发，张量并行的 collective 在 Worker 之间直接执行。

Ray 决定的是这些进程放在哪，不替 vLLM 的 Scheduler 选本轮处理哪些请求。以张量并行 4、流水线并行 2 的两台节点为例：

![vLLM 用 Ray 放置 rank、用 MessageQueue 发指令](/img/in-post/ray-actors-placement-groups-and-kuberay-vllm.svg)

**说明**：

- EngineCore 进程在节点一，`RayExecutorV2` 在里面。启动时它取得 placement group，把 8 个 `RayWorkerProc` Actor 各绑到一个 bundle 上。
- ① 每一步的指令写进 `rpc_broadcast_mq`，8 个 rank 都收到。同节点的 rank 0–3 读共享内存，节点二的 rank 4–7 走 TCP。
- ②③ 是 rank 之间的通信：节点内 4 个 rank 每层做 all-reduce，流水线前一段把激活值交给后一段。这两种都由 NCCL 在 GPU 之间直接做，不经过 Ray。
- ④ 执行模型那一步，EngineCore 只读最后一段的 TP rank 0（这里是 rank 4）的 `worker_response_mq`，见 [`multiproc_executor.py`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/executor/multiproc_executor.py) 的 `_get_output_rank`。

### 6. verl：资源池放 Worker，Worker 组分发调用

verl v0.10.0 的 [`RayResourcePool.get_placement_groups`](https://github.com/verl-project/verl/blob/v0.10.0/verl/single_controller/ray/base.py) 用每个节点的进程数构造一组 placement group。例如配置 `[2, 2]` 时有两个组，每组两个单卡 bundle；默认对**组内**使用 `STRICT_PACK`，不是对两个组使用 `STRICT_SPREAD`。这样每组的两个进程一定在同一台机器上，组内通信可以走机内的高速互联。

RayWorkerGroup 持有一组 Actor 句柄，每个句柄对应一个 rank。控制器调用一次组方法，例如更新一次策略，RayWorkerGroup 就按这个方法声明的分发方式，把输入切开或原样分给各 rank 的 Actor，等它们都返回后合并结果，或者直接返回各 rank 结果的引用。

![verl 的资源池与 Worker 组](/img/in-post/ray-actors-placement-groups-and-kuberay-verl.svg)

**说明**：

- 图里画的是 `update_actor`、`compute_log_prob` 这类方法，用 `make_nd_compute_dataproto_dispatch_fn` 分发。参数是 `KVBatchMeta`，里面是这批样本的键和少量元信息；`dispatch_fn` 按 rank 在数据并行里的编号，把 8 个键切成 4 份；每个 rank 按自己那份键从样本存储里取张量，算完写回；`collect_fn` 把返回的键拼回一批。张量不经过控制器（[《样本通路》](/rl-sample-path-transferqueue-and-replay-buffer.html)，[`decorator.py`](https://github.com/verl-project/verl/blob/v0.10.0/verl/single_controller/base/decorator.py)）。
- 每个 bundle 是 `{CPU: 3, GPU: 1}`：3 是 `max_colocate_count` 的默认值，一张卡最多给 3 组 Worker 共用，每个 Actor 占一个 CPU。
- 两个 placement group 各占一台节点，是 `STRICT_PACK` 的结果：同组的两个 bundle 必须落在同一台机器上。两个组之间没有约束，资源够时也可能落在同一台机器上。

共置（colocate）指训练和生成等多个角色共用同一组 GPU，不是给同一个 bundle 再分配一张卡。verl 里一张卡上有两个进程：Worker 进程持有训练用的模型分片和一个指向推理引擎的句柄，vLLM 推理引擎跑在另一个进程里；训练侧的几个角色（如策略模型与价值模型）则可以放进同一个 Worker 进程。placement group 只决定进程能看到哪张卡，两边怎样轮流使用显存由框架负责，见[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)。

### 7. 服务副本、Worker Pod 与节点扩容

Ray Serve 用 deployment 描述服务及其副本；副本由 Ray Actor 承载，不是 Kubernetes Deployment 的 Pod 副本。若副本要两张 GPU，Ray 只能使用已经落位、已经加入 Ray 集群的 Worker Pod 报出的资源。Kubernetes 先按 Pod 的资源请求把 Pod 放到物理节点，Ray 再按自己的资源请求把 Actor 放到 Ray 节点。它们不会替对方做决定。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：推理负载如何从 Serve 副本传到 Ray Worker Pod 与 Kubernetes 节点
flowchart TB
    S["<b>Ray Serve autoscaler</b><br/>增加 Actor 副本"]
    R["<b>Ray autoscaler</b><br/>缺逻辑资源时增加 Worker"]
    K["<b>KubeRay Controller</b><br/>调和新增 Worker Pod"]
    Q["<b>kube-scheduler</b><br/>为 Worker Pod 选节点"]
    N["<b>节点扩容器（如已部署）</b><br/>为放不下的 Pod 补容量"]
    W["<b>Worker Pod 加入 Ray 集群</b><br/>上报逻辑资源"]
    S --> R --> K --> Q
    Q -- "放得下" --> W
    Q -- "放不下" --> N
    N -- "新节点可用后重试" --> Q
    W --> A["Ray 放置等待资源的 Actor"]
```

举一个例子：一个 vLLM 服务每个副本要 2 张 GPU，现在有 2 个副本，跑在一个 4 卡的 Worker Pod 上。请求量上涨后：

1. **Ray Serve autoscaler** 根据每个副本的在途请求数，把目标副本数从 2 调到 3，要再创建一个 `num_gpus=2` 的 Actor。
2. 现有 Ray 节点上已经没有空闲 GPU，这个 Actor 进入等待。**Ray autoscaler** 看到这项未满足的需求，决定给对应的 Worker Group 加一个 Pod。
3. **KubeRay Controller** 把 Worker Group 的副本数加一，创建新的 Worker Pod。
4. **kube-scheduler** 为这个 Pod 找有足够空闲 GPU 的节点。找到了，Pod 启动、加入 Ray 集群，申报它的 GPU；Ray 把等待中的 Actor 放上去，第三个副本开始服务。
5. 找不到时 Pod 处于 Pending。如果集群部署了节点扩容器（如 Cluster Autoscaler 或 Karpenter），它会新加一台 GPU 机器，kube-scheduler 再把 Pod 放上去；没有部署的话，Pod 一直 Pending，Actor 一直等待。

![多一个推理副本，卡从哪来](/img/in-post/ray-actors-placement-groups-and-kuberay-scale-out.svg)

**说明**：

- 对训练，扩容需求可以直接来自一个放不下的 placement group，不需要 Ray Serve，从第 2 步开始。
- 启用 KubeRay 的 [`enableInTreeAutoscaling`](https://github.com/kuberay-project/kuberay/blob/v1.8.0/ray-operator/apis/ray/v1/raycluster_types.go) 后，第 2、3 步才会自动发生：Ray autoscaler 在 Worker Group 的最小和最大副本数之间申请容量，Operator 再调和 Pod。
- 排障时按链路定位：Worker Pod 已经 Pending，就查 Kubernetes 的调度事件和节点池；还没出现新的 Worker Pod，先查 Ray 的资源需求与 Worker Group 的副本上限。

## 七、故障恢复

资源调度解决「还有没有地方运行」。故障恢复还要看丢的是一次执行、进程里的状态、对象字节，还是集群元数据。重新拿到 Worker 不等于把这些东西一起恢复。

![四种丢失：丢的是什么，谁来恢复](/img/in-post/ray-actors-placement-groups-and-kuberay-failures.svg)

第一行在第 1 节讲，后三行在第 2 节讲。

### 1. Task 重试与 Actor 重建

| 故障 | Ray 能做的事 | 作业还要做的事 |
|---|---|---|
| 普通 Task 的 Worker 进程异常退出 | 根据 `max_retries` 重新执行；应用抛出的异常是否重试另由 `retry_exceptions` 决定 | 有外部写入的 Task 要防止重复执行造成重复写入 |
| Actor 进程退出 | 配置 `max_restarts` 后可以重建 Actor、重跑构造函数；方法重试另看 `max_task_retries` | 从 checkpoint 恢复模型与业务状态；一次方法可能已经写了外部状态、但结果没返回 |
| 一个 GPU rank 丢失 | Ray 能报告 Actor 故障，也能重新安排资源 | 分布式训练或推理要重建进程组；重新拿到一张卡不会恢复 collective 或当前训练步 |

Table: Ray 的故障恢复与应用状态的边界

**说明**：

- **重复写入**：一个 Task 往数据库插入一行后、返回之前进程崩溃，Ray 只知道它没完成，按 `max_retries` 重跑，数据库里就多了一行。这类 Task 要写成可重复执行而结果不变的形式，例如插入前按主键去重。
- **重建 Actor 不等于恢复状态**：以示例程序的 Counter 为例，它的进程在 `self.tokens == 3` 时崩溃，配置了 `max_restarts` 的 Actor 会被重建，但重建只是重新执行 `__init__`，`self.tokens` 回到 0。训练 Actor 也一样，模型参数和优化器状态得在构造函数或专门的方法里从 checkpoint 读回。
- **rank 丢失**：张量并行或数据并行的一组 rank 里少了一个，其余 rank 会卡在下一次 collective 上。Ray 重建这个 Actor 后，应用还要让整组 rank 重新建立进程组，并回到最近的 checkpoint。

### 2. 对象和集群元数据的恢复

接着[节点、进程与集群元数据](#1-节点进程与集群元数据)一节的两节点示例，看三种丢失：

- **对象字节丢了，Owner 还在。** 节点一宕机，`ref1` 在那里的唯一一份字节没了，但 Owner（Driver）还活着。Ray 先找有没有其他副本（例如节点二上已经复制过去的那份）；没有的话，Owner 记得这个对象是哪次 Task 调用、用哪些参数生成的，就重新执行 `lengths(批 1)` 把它算回来，这叫 lineage reconstruction（血缘重建）。用 `ray.put` 放进去的值不是 Task 算出来的，没有可重放的调用，字节全丢就找不回来。
- **对象的 Owner 退出。** Owner 是记账的一方：位置、引用者、血缘都在它那里。假如 `ref1` 是某个 Task 内部提交生成的，Owner 就是那个 Task 的 Worker，这个 Worker 一退出，账就没了。即使字节还在某台节点上，其他持有 `ref1` 的进程再取值也会报错。所以长期要用的大对象，最好由寿命长的进程（Driver 或常驻 Actor）发起生成。
- **GCS 退出。** GCS 默认把集群元数据存在内存里，不容错：它退出，整个 Ray 集群随之失效。启用 [GCS 容错](https://github.com/ray-project/ray/blob/ray-2.61.0/doc/source/core/fault-tolerance/gcs.md)后，GCS 把元数据写到持久存储，重启时读回。存储有两种：外部高可用 Redis，或者 Head Pod 持久卷上的 RocksDB。后者不用另外维护一套 Redis，但还是 alpha。恢复期间已有的 Task、Actor 和对象照常可用，但不能创建新的 Actor、placement group，也不能加入新节点。GCS 容错只恢复元数据，不恢复对象字节或应用状态。

## 八、本文小结

- 需要在一个程序内调度不同资源要求的函数与常驻状态时，再考虑 Ray。只需启动同构训练 rank 或排一批独立作业时，先用已有工具。
- Ray 上层库和外部框架并列在 Ray Core 之上；外部框架可以直接用 Core，也可以由上层库承载。
- Driver 提交调用；Task 是一次执行，借池里的 Worker；Actor 是驻留在专属 Worker 进程里的有状态对象。ObjectRef 指向结果，程序不用等它算完就能传给下一个调用。不超过 100 KiB 的结果随回复回到调用方，大结果放进对象存储，不经过 Driver。
- 对象的账记在 Owner（发起调用的进程）那里：字节丢了可以按血缘重算，Owner 退出就找不回来。Actor 可以重建，`self` 上的状态要应用自己从 checkpoint 读回。
- 全局有足够 GPU，不表示每个 bundle 都能放下。placement group 用准备、提交两个阶段整组预留资源，应用自己负责进程初始化、通信和恢复。
- KubeRay 把一份 RayCluster 调和成 Head Pod、Worker Pod 和 Service，在 Pod 里执行 `ray start`；每个 Pod 向 Ray 申报的资源默认取自容器的 `limits`。RayJob、RayService 在 RayCluster 之上再管一次作业或一个在线服务。
- Ray 是 Kubernetes 上的二房东：Kubernetes 放 Pod，Ray 在 Pod 申报的资源里放 Task 和 Actor，并在它们之间传结果；开了 autoscaler 时，资源不够还会回头让 KubeRay 加 Pod。整组调度两层都要：Volcano、Kueue 让一个 Ray 集群的 Pod 整组起来，placement group 让集群里的一组 Actor 整组占到资源；Serve 的副本目标、Ray 的 Worker 目标和节点池的容量分别由不同控制循环处理。

| 要做的事 | 用什么 |
|---|---|
| 执行一次、不留状态 | Task：`@ray.remote` 修饰函数 |
| 常驻、有状态、初始化很贵 | Actor：`@ray.remote` 修饰类 |
| 先完成的先处理 | `ray.wait(refs, num_returns=1)` |
| 同一份大数据交给很多调用 | 先 `ray.put`，再传引用 |
| 一组 Actor 一起占到资源 | `placement_group` + `PlacementGroupSchedulingStrategy` |
| 一组 Actor 必须在同一台机器 | `strategy="STRICT_PACK"` |
| Ray 集群的 Pod 整组起来 | Volcano 或 Kueue |
| 一次训练作业、用完即删 | RayJob + `shutdownAfterJobFinishes` |
| Head 重启后集群还在 | GCS 容错（Redis，或 alpha 的 RocksDB） |

Table: Ray 与 KubeRay 速查表

**落地顺序**：

1. 先判断要不要用 Ray：只是固定 rank 的训练，用 `torchrun`；只是一批独立作业，用 Kubernetes Job 加 Kueue。
2. 在笔记本上把 `train_grpo.py` 跑通，再把两个 Actor 类换成自己的生成和训练代码。
3. 用 RayJob 提交到 Kubernetes：Head 的 `num-cpus` 设为 0，Worker Pod 按整机申请 GPU。
4. 需要一起启动的 Actor 用 placement group 预留；多团队共用集群时，再加 Kueue 或 Volcano。
5. 训练 Actor 定期写 checkpoint，演练一次 Actor 崩溃和一次节点下线，确认能从 checkpoint 继续。

## 九、自测

1. 任务只是在八个固定 rank 上跑同一个 PyTorch 脚本，已有办法申请八张卡。这件事本身是否需要 Ray？

   <details markdown="1"><summary>答案</summary>

   不需要。用 `torchrun` 启动进程组即可；没有要另外分派的动态 Task，也没有要在运行时单独组织的 Actor。

   </details>

2. 示例程序里，Task 1 要 10 秒，Task 2 要 1 秒。按 `add(ref1)`、`add(ref2)` 的顺序提交，Actor 最早什么时候开始处理批 2？怎样让它先处理批 2？

   <details markdown="1"><summary>答案</summary>

   第 10 秒以后、`add(ref1)` 执行完之后。同一调用方对一个 Actor 提交的方法按提交顺序执行。改用 `ray.wait` 按完成顺序提交 `add`，第 1 秒就能交出批 2。

   </details>

3. 两台 Ray 节点各有一张空卡，CPU 充足。两个 bundle 各要一张卡，`STRICT_PACK` 和 `STRICT_SPREAD` 哪个能就绪？

   <details markdown="1"><summary>答案</summary>

   只有 `STRICT_SPREAD`。它要求两个 bundle 分居不同节点；`STRICT_PACK` 要求一台节点有两张空卡。

   </details>

4. 一个训练 Actor 崩溃，Ray 已把它重建。重启后上个训练步的优化器状态还在吗？

   <details markdown="1"><summary>答案</summary>

   不在重建的进程里。构造函数重新执行，优化器状态需要从 checkpoint 恢复。

   </details>

5. 作业用 Kueue 排队，RayCluster 的 Head 和两个 8 卡 Worker Pod 已经整组起来。程序里还需要为 8 个训练 Actor 建 placement group 吗？

   <details markdown="1"><summary>答案</summary>

   需要。Kueue 只保证这些 Pod 一起被放行；集群里的 16 张卡怎样分给训练组和推理组、训练组是否必须在同一台机器上，是 Ray 层的事。不建组时，两组 Actor 可能各占一部分卡互相等待。

   </details>

6. Ray 要增加 GPU Worker，KubeRay 已建出 Pod。Pod 的事件是 `Insufficient nvidia.com/gpu`。此时先查 Ray 的 Actor 配置还是 Kubernetes 的调度事件？

   <details markdown="1"><summary>答案</summary>

   先查 Kubernetes 节点的 GPU 容量、已分配请求和 Pod 的放置约束。Pod 尚未加入 Ray，修改 Actor 的放置策略不会给该 Pod 增加可用节点。

   </details>

7. 一个 Task 返回几十字节的列表，另一个 Task 返回 1 MB 的数组。Driver 拿到这两个 ObjectRef 后，各自的字节在哪里？

   <details markdown="1"><summary>答案</summary>

   几十字节的列表随执行完成的回复返回，存在 Driver 进程自己的内存里。1 MB 超过 100 KiB，写进执行节点的对象存储，Driver 只记下它在哪个节点；另一个节点的进程用到时，在两个节点的对象存储之间复制，不经过 Driver。

   </details>

8. 一个 rollout Task 在内部提交了 `gen.remote()`，把得到的 ObjectRef 返回给 Driver，然后结束。它所在的 Worker 进程随后退出，Driver 再 `ray.get` 这个引用会怎样？

   <details markdown="1"><summary>答案</summary>

   会报错。这个对象的 Owner 是发起调用的 rollout Task 所在的 Worker，不是 Driver。Owner 退出，对象的位置、引用者和血缘都没了，即使字节还在某个节点上也取不回来。要长期使用的对象，应由 Driver 或常驻 Actor 发起生成。

   </details>

[^driver-get]: 如果先在 Driver 里 `ray.get(ref1)` 取到 `[2, 1]` 再传给 `add`，Driver 的代码要停下来等 Task 1。结果很大时，字节还要先传到 Driver、再从 Driver 传给 Actor，多走一段；直接传引用时，Actor 所在节点从结果所在节点取数据，Driver 不经手。反过来，数据本来就在 Driver 里、又要交给很多个调用时（例如一份几百 MB 的配置表交给 100 个 Task），先用 `ref = ray.put(data)` 放进对象存储一次，再把 `ref` 传给每个调用；直接传 `data` 会让每次调用都序列化一份。
[^top-level-ref]: 只有直接作为参数的 ObjectRef 会被自动换成值，这叫顶层参数。如果把引用装进列表再传，例如 `counter.add.remote([ref1])`，`add` 收到的是一个装着 ObjectRef 的列表，需要自己在方法里 `ray.get`；Ray 也不会等这个引用就绪才开始执行方法。
[^actor-order]: 例外有两个：给 Actor 配置了 `max_task_retries` 且真的发生重试，或者打开了 `allow_out_of_order_execution`。见 [`task-orders.md`](https://github.com/ray-project/ray/blob/ray-2.61.0/doc/source/core/actors/task-orders.md)。

[^q0]: 当程序需要在运行中派发不同资源要求的 Task、复用有状态 Actor，或跨节点传递这些调用的结果时，可以用 Ray。只有固定 rank 或独立作业时，`torchrun` 或集群作业系统通常已足够。详见[Ray 的定位与选型](#二ray-的定位与选型)。
[^q1]: Driver 提交调用。Task 把函数交给池里的某个 Worker 执行一次；Actor 把模型等状态留在一个专属 Worker 进程，方法调用都回到这个进程。提交返回 ObjectRef；把引用作为下一个调用的顶层参数，消费者就能在依赖就绪后取值，Driver 的代码不必停下来等。详见[编程模型](#三编程模型)。
[^q2]: 逐个启动时，第一个 Actor 可以先占一张卡再等另一个；两个作业各占一张时会互相等死。Placement group 把若干 bundle 作为一个预留请求，只有整组满足才完成预留，否则一张也不占；Actor 启动与通信另由应用协调。详见[Placement Group 与整组预留](#3-placement-group-与整组预留)。
[^q3]: Serve 要加的是 Actor 副本。Ray 没有足够逻辑资源时，可由 Ray autoscaler 请求更多 Worker，由 KubeRay 生成 Pod；Pod 如果又放不下，才由配置好的节点扩容器补节点。详见[服务副本、Worker Pod 与节点扩容](#7-服务副本worker-pod-与节点扩容)。
