---
layout: post
series: model-serving-platform
title: "模型服务（01）：推理副本与扩缩容——8 分钟才就绪的副本，要提前多久扩"
subtitle: "Inference Replicas and Autoscaling: LeaderWorkerSet, Cold Start, Draining and KEDA"
tags: [Kubernetes, GPU, LeaderWorkerSet, KEDA, vLLM, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-10-12
---

> **更新 @2026-12-31**：本文基于 LeaderWorkerSet v1.1.0、KEDA v2.21.2、vLLM v0.35.0 和 dcgm-exporter 4.9.0 起的指标名，它们比文章日期新。

一个常见的事故是这样的：某个 70B 模型的推理服务用 Deployment 部署了 2 个副本，每个副本 TP=4 占一台 4 卡机器，HPA 按 CPU 利用率 70% 扩容。晚高峰到来，用户侧 TTFT 从 1 秒涨到 20 秒，`kubectl get hpa` 却显示 CPU 只有 12%——vLLM 的 CPU 几乎全在等 GPU，KV cache 早已占满、几百个请求在引擎内部的等待队列里排队，而 K8s 对此一无所知。值班同学手动把副本改成 6，新 Pod 调度、拉镜像、从对象存储拉 140 GB 权重、加载到显存、做 CUDA graph 捕获，8 分钟后第一个新副本才开始接流量，此时高峰已经过去一半。第二天有人把副本常驻改成 6，于是 16 张 H100 在高峰之外的 20 多个小时里几乎空转。

要避免这场事故，得先说清四件事：一个副本是几个 Pod，从创建到能接流量为什么要 8 分钟，用什么指标判断「快满了」，要提前多久动手。前一个系列[《集群与资源》](/gpu-cluster-and-resources.html)把 GPU、网络、存储组织成了可以调度的池子，本篇在它上面讲推理服务的最小单位：**副本**。

本篇要回答的核心问题：

> **一个 TP=4 的 70B 模型服务，晚高峰要从 2 副本扩到 6 副本，每个副本从调度到能接流量要 8 分钟。扩缩容指标选什么、阈值定多少、提前多久触发，才能在高峰到来前就绪而不在平时浪费 16 张卡？[^q0]**

文中的 CRD 与源码以 **LeaderWorkerSet v1.1.0、KEDA v2.21.2、K8s v1.38** 为准，引擎是 vLLM v0.35.0，请求入口的行为以 llm-d-router v1.1.0 为准。硬件与时间数字是量级估算，标注「非实测」；核心问题里的「8 分钟」是题设。

## 一、总览

扩缩容要算的是「提前多久」，而这个数由副本本身决定。所以本篇先讲一个副本长什么样，再讲它上线、下线各要多久，最后才讲扩缩容：看什么指标、阈值怎样从 8 分钟倒推出来、怎样写成配置。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：副本长什么样 → 上线下线各要多久 → 提前多久扩
flowchart TB
    subgraph GF["副本形态：一个副本是几个 Pod，用什么对象表达（第二、三章）"]
        direction TB
        C2["<b>一个副本是什么（第二章）</b><br/>• 一份完整权重加上服务它的进程组，占 TP × PP 张卡<br/>• 单 Pod 单卡、单 Pod 多卡、多 Pod 一副本、PD 分离<br/>• 就绪的定义：引擎端点返回 200 才接流量"]
        C3["<b>LeaderWorkerSet（第三章）</b><br/>• group、leader、worker：N 个 Pod 算一个副本<br/>• TP=8 × PP=2：两台机器怎样组成一个引擎<br/>• 按组重启、按组滚动、按组计数<br/>• DisaggregatedSet：prefill 与 decode 各是一个角色"]
        C2 -->|"多 Pod 一副本要一个对象来表达"| C3
    end
    subgraph GL["副本的进出：上线要等多久，下线要等多久（第四、五章）"]
        direction TB
        C4["<b>冷启动：8 分钟花在哪（第四章）</b><br/>• 调度、拉镜像、拉权重、加载到显存、预热<br/>• 权重的四条路：直接挂载、每次下载、打进镜像、节点缓存<br/>• 前三段靠平台缩短，后两段靠引擎缩短"]
        C5["<b>按组 drain（第五章）</b><br/>• 缩容、升级都从删 leader 开始，这时流式请求还没写完<br/>• 入口先摘除，vLLM 再排空，宽限期兜底<br/>• 节点维护为什么不能直接 kubectl drain"]
        C4 -->|"进来慢，出去也不能直接删"| C5
    end
    subgraph GS["扩缩容：看什么、提前多久、怎样写成配置（第六至八章）"]
        direction TB
        C6["<b>指标与 HPA 的算法（第六章）</b><br/>• 为什么 CPU 利用率没有意义：负载在队列和 KV cache 里<br/>• 饱和点：一个副本最多扛多少在途请求<br/>• HPA 怎样从指标算出副本数：容忍度、稳定窗口<br/>• HPA 自定义指标与 KEDA 两条链路"]
        C7["<b>核心问题的数值推演（第七章）</b><br/>• 从 9 分钟提前量倒推阈值：41<br/>• 阈值提前的代价：每天多占约 112 卡时<br/>• 预测触发 + 指标兜底 + 缩容慢：约 13 卡时"]
        C8["<b>写成配置，再压测（第八章）</b><br/>• 完整的 ScaledObject，每个数都来自第七章<br/>• 缩零适合哪些服务<br/>• PD 分离时两侧各看各的指标<br/>• scale-bench.py 量出每次扩容的就绪耗时"]
        C6 -->|"把 8 分钟冷启动代进去"| C7
        C7 -->|"阈值和提前量落到 YAML"| C8
    end
    C9["<b>代价与边界（第九章）</b><br/>• 每个机制要付什么<br/>• 什么时候用不上这些"]
    C3 -->|"形态有了，多久能接流量"| C4
    C5 -->|"单个副本说清了，几个才够"| C6
    C8 -->|"这些做法的代价"| C9
    classDef shape fill:#e3f2fd,stroke:#1565c0;
    classDef life fill:#e8f5e9,stroke:#2e7d32;
    classDef scale fill:#fff3e0,stroke:#ef6c00;
    classDef wrap fill:#f5f5f5,stroke:#616161;
    class C2,C3 shape;
    class C4,C5 life;
    class C6,C7,C8 scale;
    class C9 wrap;
```

**说明**：

- **副本形态 ① 一个副本是什么**：可能是一个 Pod 的几张卡，也可能是两台机器上的一组 Pod；各用什么 K8s 对象，什么时候算就绪（[第二章](#二一个副本是什么)）。
- **副本形态 ② LeaderWorkerSet**：把「N 个 Pod 是一个副本」写成对象，按组重启、按组滚动、按组计数；PD 分离用 DisaggregatedSet（[第三章](#三leaderworkerset多-pod-一副本)）。
- **副本的进出 ① 冷启动**：8 分钟分成五段，权重有四条路可以走，哪几段能缩短、靠谁缩短（[第四章](#四冷启动8-分钟花在哪)）。
- **副本的进出 ② 按组 drain**：缩容和升级都会删掉一个组，怎样让它手上的流式请求先写完（[第五章](#五按组-drain缩容与升级时排空在途请求)）。
- **扩缩容 ① 指标与算法**：负载在引擎的队列和 KV cache 里；HPA 拿到指标后怎样算出副本数（[第六章](#六指标与-hpa-的算法)）。
- **扩缩容 ② 数值推演**：指标、阈值和提前量怎样定，留余量的代价是什么（[第七章](#七核心问题的数值推演)）。
- **扩缩容 ③ 写成配置**：完整的 `ScaledObject`、缩零、PD 分离的独立扩缩，以及压测脚本（[第八章](#八写成配置再压测)）。
- **代价与边界**：每个机制要付什么，什么时候用不上（[第九章](#九代价与边界)）。

本文的章节安排：

| 章 | 主题 |
|---|---|
| 二 | 副本的定义<br/>四种部署形态各用什么 K8s 对象<br/>就绪的定义 |
| 三 | LeaderWorkerSet 的对象模型<br/>两台机器怎样组成一个引擎，对应的 YAML<br/>会改变行为的字段、按组滚动<br/>DisaggregatedSet、扩缩容接口 |
| 四 | 扩容时间的五段分解<br/>冷启动要重建哪些东西<br/>权重到达新副本的四条路<br/>缩短冷启动的办法 |
| 五 | 排空的四个条件<br/>worker 为什么活得比 leader 久<br/>YAML 要加的三处、两个容易漏掉的情形 |
| 六 | 为什么 CPU 利用率没有意义<br/>饱和点<br/>HPA 一次同步怎样算、缩容稳定窗口<br/>HPA 自定义指标与 KEDA 两条链路 |
| 七 | 假设<br/>从提前量倒推阈值<br/>领先阈值的代价<br/>定时触发加指标兜底的组合 |
| 八 | 完整的 `ScaledObject` 与 KEDA 字段<br/>缩零、PD 分离下的独立扩缩<br/>用 `scale-bench.py` 验证 |
| 九 | 各机制的代价<br/>什么时候用不上 |
| 十、十一 | 小结与自测 |

Table: 本文的章节安排

## 二、一个副本是什么

### 1. 副本的定义

**副本是一份完整的模型权重加上服务它的进程组**，它是扩缩容的最小单位。一个副本的 GPU 数等于 `TP × PP`（数据并行 DP 在 vLLM 里是多个引擎共用一个 API server，扩缩容视角下仍算一个副本但容量是 DP 倍）。副本的 Pod 数取决于这些 GPU 分布在几台机器上：TP 要求节点内高带宽互联，所以 TP 组几乎总在一台机器内；跨机靠 PP（或 DP/EP）。

### 2. 四种部署形态

| 形态 | 引擎参数（vLLM v0.35.0） | Pod 数 / 副本 | 副本对象 | 稳定网络标识 | 扩缩容目标 | 典型模型 |
|---|---|---|---|---|---|---|
| 单 Pod 单卡 | 默认 | 1 | Deployment | 不需要 | Deployment `/scale` | 7B–14B |
| 单 Pod 多卡 | `--tensor-parallel-size N`（N ≤ 节点卡数） | 1 | Deployment | 不需要（进程组在 Pod 内） | Deployment `/scale` | 32B–70B（TP=2–8） |
| 多 Pod 一副本 | `--tensor-parallel-size 8 --pipeline-parallel-size 2 --nnodes 2 --node-rank i --master-addr <leader>`，非 0 号节点加 `--headless` | `nnodes` | `LeaderWorkerSet`（`leaderworkerset.x-k8s.io/v1`） | headless Service，`LWS_LEADER_ADDRESS` 注入 | LWS `/scale`（按 group 计数） | 405B、DeepSeek-R1 |
| PD 分离 | prefill 与 decode 各一组，`--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":...}'` | 两个独立的副本集合 | 两个 Deployment / 两个 LWS<br/>或 `DisaggregatedSet`（`disaggregatedset.x-k8s.io/v1`） | 每组各自的 Service / InferencePool | 两个 `/scale`，指标不同 | 中大模型、长输入 |

Table: 四种部署形态与 K8s 对象

「Pod 数 / 副本」这一列决定用哪种对象：Pod 数为 1 就用 Deployment，其余都需要 LWS 或建立在 LWS 之上的抽象。「扩缩容目标」一列是 HPA / KEDA 能否工作的前提：只要对象有 `/scale` 子资源，扩缩容层就不关心它是 Deployment 还是 LWS。

PD 分离是把 prefill 与 decode 拆到两组 Pod 上，中间传 KV cache。它们混在一张卡上会互相干扰：一个长 prompt 的 prefill，会让正在 decode 的请求都卡一下。拆开以后，两组的负载也不一样，所以要分别扩缩（[第八章第 4 节](#4-pd-分离下的独立扩缩)）。

### 3. 就绪的定义

四种形态共用同一个就绪判据：引擎的 HTTP 端点返回 200。vLLM 的 `/health` 在引擎初始化完成后返回；KServe 的 `kserve-vllmserver` runtime（`config/runtimes/kserve-vllmserver.yaml`）用 `/v1/models` 做探针，注释说明它"只在模型注册后返回 200"，并给了 `startupProbe` 60 × 30 s 的宽限——大模型加载要以半小时为上限来配探针，否则 kubelet 会在权重还没读完时杀掉容器，进入一个永远起不来的循环。多 Pod 副本只探 leader（API server 只在 leader 上），worker 的健康由 LWS 的组重启策略兜底。

> [!NOTE] Java 经验参照：起不来就让它重启
>
> 探针配短、失败就重启，在后端是对的：一个起不来的实例越早重启越好，反正启动只要几秒，重启一百次也不贵。推理副本把这条经验的前提拿掉了——启动要几分钟到半小时，其中大头是读一百多 GB 权重。默认探针会在权重读到一半时判失败、杀掉容器，而重启后**又要从头读一遍**，于是进入一个越重启越慢、永远起不来的循环，日志里还什么错都没有。
>
> 所以这一层第一个要改的参数不是副本数，是 `startupProbe` 的宽限（KServe 的 vLLM runtime 给的是 60 × 30 s）。这也解释了为什么"重启一下试试"在这一层常常是坏建议。

## 三、LeaderWorkerSet：多 Pod 一副本

Deployment 和 StatefulSet 的单位都是 Pod。`replicas: 4` 是 4 个 Pod，不是「2 组、每组 2 个」；滚动升级也是一个 Pod 一个 Pod 地换，会把一个 TP 组里的一半进程换成新版本，整个组就坏了。LeaderWorkerSet（下称 LWS）补的就是「组」这个单位。

### 1. 对象模型

一个 **group** 由一个 leader 和 M 个 worker 组成，共 `size = M + 1` 个 Pod；`replicas` 是 group 的数量；group 的索引 `leaderIndex` 从 0 到 N−1，leader Pod 名为 `<lws>-<leaderIndex>`，worker 名为 `<lws>-<leaderIndex>-<workerIndex>`（workerIndex 从 1 到 M，leader 自己的 workerIndex 为 0）。控制器为每个 group 建一个 leader Pod 加一个管理 worker 的 StatefulSet，所以 group 内部的名字稳定、顺序可控。这是默认的 `groupIdentity: Ordinal`，本篇的图和例子都按它讲；另一种 `Hash` 见第 4 节。

以 `replicas: 2, size: 3` 为例，控制器实际创建的对象及它们之间的关系如下：leader 由一个 StatefulSet 统一管理（所以 `<lws>-0`、`<lws>-1` 名字稳定），而每个 group 的 worker 各有一个自己的 StatefulSet，HPA 与 Service 都只"看见"leader：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：LeaderWorkerSet 的对象模型：leader 由一个 StatefulSet 统一管理，每个 group 的 worker 各有自己的 StatefulSet，HPA 与 Service 只看见 leader
flowchart TB
    LWS["<b>LeaderWorkerSet vllm</b><br/>• replicas: 2<br/>• size: 3"]
    LSTS["<b>leader StatefulSet vllm</b><br/>• replicas = 2"]
    SVC["<b>headless Service vllm</b><br/>• subdomainPolicy: Shared"]
    LWS --> LSTS
    LWS --> SVC
    subgraph g0["group 0（一个副本）"]
        L0["<b>leader Pod vllm-0</b><br/>• worker-index=0<br/>• API server + rank 0"]
        WS0["<b>worker StatefulSet vllm-0</b><br/>• replicas = 2"]
        W01["<b>Pod vllm-0-1</b><br/>• --node-rank 1"]
        W02["<b>Pod vllm-0-2</b><br/>• --node-rank 2"]
        L0 --> WS0
        WS0 --> W01
        WS0 --> W02
    end
    subgraph g1["group 1（另一个副本）"]
        L1["<b>leader Pod vllm-1</b><br/>• worker-index=0<br/>• API server + rank 0"]
        WS1["<b>worker StatefulSet vllm-1</b><br/>• replicas = 2"]
        W11["<b>Pod vllm-1-1</b><br/>• --node-rank 1"]
        W12["<b>Pod vllm-1-2</b><br/>• --node-rank 2"]
        L1 --> WS1
        WS1 --> W11
        WS1 --> W12
    end
    LSTS --> L0
    LSTS --> L1
    HPA["<b>HPA / KEDA</b><br/>hpaPodSelector: worker-index=0"]
    HPA -. "只统计 leader 的指标" .-> L0
    HPA -. " " .-> L1
    SVC -. "DNS: vllm-0.vllm / vllm-0-1.vllm<br/>= LWS_LEADER_ADDRESS" .-> W01
    classDef leader fill:#dbeafe,stroke:#1d4ed8;
    classDef worker fill:#f1f5f9,stroke:#64748b;
    classDef ctl fill:#fef3c7,stroke:#b45309;
    class L0,L1 leader;
    class W01,W02,W11,W12 worker;
    class LWS,LSTS,WS0,WS1,SVC,HPA ctl;
```

图里有两个事实对扩缩容与故障恢复重要：

1. `RecreateGroupOnPodRestart` 的作用域是一个 group 子图——`vllm-0-2` 的容器重启会让 `vllm-0` 与 `vllm-0-1` 一起重建，但不影响 group 1；
2. `replicas` 从 2 改成 1 时删掉的是整个 group 1（leader Pod 与它的 worker StatefulSet），而不是某几个 Pod。

Pod 上注入的标签与环境变量：

- **leaderworkerset.sigs.k8s.io/name**：所属 LWS
- **leaderworkerset.sigs.k8s.io/group-index**：group 编号（leaderIndex）
- **leaderworkerset.sigs.k8s.io/worker-index**：组内编号，leader 为 0
- **leaderworkerset.sigs.k8s.io/group-key**：同组 Pod 共享的 hash
- **LWS_LEADER_ADDRESS**：leader Pod 的地址（headless Service 下的 DNS 名）
- **LWS_GROUP_SIZE**：size
- **LWS_WORKER_INDEX**：组内编号

`LWS_LEADER_ADDRESS` 与 `LWS_WORKER_INDEX` 正好是 vLLM 多节点启动需要的 `--master-addr` 与 `--node-rank`，这是下文 YAML 能写得很短的原因。

### 2. 两台机器怎样组成一个引擎

以 405B 模型为例：TP=8 × PP=2 共 16 张卡，占两台 8 卡机器，一个 group 是一个 leader Pod 加一个 worker Pod。vLLM 自带的多进程（mp）后端就能跨机，不需要 Ray：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM 多进程后端跨两台机器启动：两个 Pod 各起 8 个 WorkerProc，只有 leader 有 API server 和调度器
flowchart TB
    REQ["推理请求"]
    subgraph L["leader Pod：--node-rank 0"]
        direction TB
        API["<b>API server</b><br/>• 监听 8000"]
        EC["<b>EngineCore</b><br/>• 调度器决定每步算哪些 token<br/>• MultiprocExecutor 起本机 8 个进程"]
        W0["<b>WorkerProc rank 0–7</b><br/>• 8 张卡，PP 第 0 段"]
        API --> EC
        EC -->|"调度结果：共享内存"| W0
    end
    subgraph K["worker Pod：--node-rank 1 --headless"]
        direction TB
        H["<b>run_headless</b><br/>• 没有 API server，没有调度器<br/>• MultiprocExecutor 起本机 8 个进程"]
        W1["<b>WorkerProc rank 8–15</b><br/>• 8 张卡，PP 第 1 段"]
        H -->|"起进程并监控"| W1
    end
    REQ --> API
    EC -->|"调度结果：跨机 socket"| W1
    W0 -->|"hidden states"| W1
    W1 -->|"采样出的 token"| EC
    classDef ctl fill:#e3f2fd,stroke:#1565c0;
    classDef gpu fill:#e8f5e9,stroke:#2e7d32;
    class API,EC,H ctl;
    class W0,W1 gpu;
```

**说明**：

- **各起各的进程**。每个 Pod 只起自己机器上的 8 个 `WorkerProc`，全局 rank = 8 × node rank + 本地序号，所以 worker 上是 8–15（`vllm/v1/executor/multiproc_executor.py`）。Ray 后端里由 Ray 把 actor 放到各台机器上，这里由 LWS 把 Pod 放好，vLLM 不需要再管放置。
- **在 master 地址会合**。16 个进程都连 `LWS_LEADER_ADDRESS:29501`，组成一个 `torch.distributed` 进程组。先起来的会等，所以 `startupPolicy` 用默认的 `LeaderCreated` 就行，不必等 leader 就绪；反过来，leader 要等 worker 到齐才能就绪，用 `LeaderReady` 会互相等死（两者都是下一节 YAML 里的字段）。
- **每一步怎么走**。leader 的调度器把这一步要算什么广播给 16 个进程，本机走共享内存，跨机走 socket；PP 第 0 段的 hidden states 经 `torch.distributed` 传给第 1 段，第 1 段算完采样，结果送回 leader。
- **坏了怎么办**。vLLM 不会把少了一半的引擎补回来。worker 上任何一个 `WorkerProc` 退出，`vllm serve --headless` 跟着退出，容器重启触发 `RecreateGroupOnPodRestart`，整个 group 重建。

> [!NOTE] 还想用 Ray
>
> 要显式写 `--distributed-executor-backend ray`，并且不写 `--nnodes`（它不能和 Ray 后端一起用）；镜像里要有 Ray，leader 先起 Ray head、worker 加入，脚本是 vLLM 仓库的 `examples/ray_serving/multi-node-serving.sh`。只写 TP 和 PP、两样都不写，本机卡数又不够时，vLLM 直接报错，不会自动去找 Ray。

### 3. 完整的 YAML：TP=8 × PP=2 的 405B

上图落到 YAML 上，是两份几乎一样的 Pod 模板，只差 `--node-rank` 和 `--headless`。LWS 仓库的示例 `docs/examples/leaderworkerset/basic/vllm.yaml` 也是这个写法。权重放在一个 ReadOnlyMany 的 PVC 上，避免每个 group 各自下载。练手时可以换成集群放得下的模型，比如 2 节点 × 2 卡的 70B，`--tensor-parallel-size 2 --pipeline-parallel-size 2`，机制不变。

```yaml title="serve/lws-vllm.yaml：TP=8 × PP=2 的 405B"
# mini-platform/serve/lws-vllm.yaml —— 一个副本 = 2 台 8 卡机器；replicas 是副本数
apiVersion: leaderworkerset.x-k8s.io/v1
kind: LeaderWorkerSet
metadata:
  name: vllm-405b
  namespace: serve
spec:
  replicas: 2
  placementPolicy:
    type: ExclusiveTopology            # 一个 group 的两台机器在同一机柜，一个机柜只放一个 group
    topology: cloud.provider.com/topology-rack   # 换成自己的机柜标签；加上 maxSurge 要 3 个机柜
  startupPolicy: LeaderCreated
  rolloutStrategy:
    type: RollingUpdate
    rollingUpdateConfiguration:
      maxUnavailable: 0                # 默认是 1：更新一开始就允许先停 1 个 group，容量会少一半
      maxSurge: 1                      # 先起 1 个新 group，就绪后再换旧的，滚动期间容量不降
  networkConfig:
    subdomainPolicy: Shared
  leaderWorkerTemplate:
    size: 2                            # leader + 1 worker = --nnodes 2
    restartPolicy: RecreateGroupOnPodRestart
    leaderTemplate:
      metadata:
        labels:
          app: vllm-405b
          role: leader
      spec:
        containers:
        - name: vllm
          image: vllm/vllm-openai:v0.35.0
          command: ["sh", "-c"]
          args:
          - >-
            exec vllm serve /models/Llama-3.1-405B-Instruct
            --served-model-name llama-405b --port 8000
            --tensor-parallel-size 8 --pipeline-parallel-size 2
            --nnodes $(LWS_GROUP_SIZE) --node-rank 0 --master-addr $(LWS_LEADER_ADDRESS)
            --gpu-memory-utilization 0.9
          ports:
          - containerPort: 8000
            name: http
          startupProbe:                # 权重加载 + CUDA graph 捕获，给 30 分钟
            httpGet: { path: /health, port: 8000 }
            periodSeconds: 30
            failureThreshold: 60
          readinessProbe:
            httpGet: { path: /health, port: 8000 }
            periodSeconds: 10
          resources:
            limits:
              nvidia.com/gpu: "8"
              rdma/rdma_shared_device_a: 1        # 《RDMA 进容器》：PP 跨机走 RDMA
          securityContext:
            capabilities:
              add: ["IPC_LOCK"]
          volumeMounts:
          - { name: models, mountPath: /models, readOnly: true }
          - { name: dshm, mountPath: /dev/shm }
        volumes:
        - name: models
          persistentVolumeClaim:
            claimName: llama-405b-weights           # ReadOnlyMany，《存储与 checkpoint I/O》的并行文件系统
        - name: dshm
          emptyDir: { medium: Memory, sizeLimit: 32Gi }
    workerTemplate:
      metadata:
        labels:
          app: vllm-405b
          role: worker
      spec:
        containers:
        - name: vllm
          image: vllm/vllm-openai:v0.35.0
          command: ["sh", "-c"]
          args:
          - >-
            exec vllm serve /models/Llama-3.1-405B-Instruct
            --tensor-parallel-size 8 --pipeline-parallel-size 2
            --nnodes $(LWS_GROUP_SIZE) --node-rank $(LWS_WORKER_INDEX) --master-addr $(LWS_LEADER_ADDRESS)
            --headless
          resources:
            limits:
              nvidia.com/gpu: "8"
              rdma/rdma_shared_device_a: 1
          securityContext:
            capabilities:
              add: ["IPC_LOCK"]
          volumeMounts:
          - { name: models, mountPath: /models, readOnly: true }
          - { name: dshm, mountPath: /dev/shm }
        volumes:
        - name: models
          persistentVolumeClaim:
            claimName: llama-405b-weights
        - name: dshm
          emptyDir: { medium: Memory, sizeLimit: 32Gi }
---
apiVersion: v1
kind: Service
metadata:
  name: vllm-405b
  namespace: serve
spec:
  selector:
    leaderworkerset.sigs.k8s.io/name: vllm-405b
    role: leader                        # 只把流量给 leader（API server 在 leader 上）
  ports:
  - { name: http, port: 8000, targetPort: 8000 }
```

**说明**：

1. 两个 Pod 跑的是同一条 `vllm serve`，模型和并行参数必须一致，只差 `--node-rank` 和 `--headless`。`LWS_WORKER_INDEX` 从 1 起，正好是 worker 的 node rank。
2. `--master-addr` 直接用 `LWS_LEADER_ADDRESS` 这个 DNS 名，vLLM 文档的 LWS 部署页就是这样写的；端口用默认的 `--master-port 29501`。
3. 每台机器的卡数是 `TP × PP / nnodes` = 8 × 2 / 2 = 8，除不尽会直接报错。

### 4. 会改变行为的六个字段

下面六个字段决定了副本坏了、升级、缩容时会发生什么。最后两个上面的 YAML 没写，用的是默认值：

- **`restartPolicy`**：枚举 `RecreateGroupOnPodRestart`（默认）、`RecreateGroupAfterStart`、`None`（另有一个已弃用的 `Default`）。默认值的注释说：组内任一 Pod 被重建、或任一容器（含 init 容器）重启，整组全部重建，"以保证组内所有 Pod/容器同时启动"。这是 TP/PP 进程组需要的语义：一个 rank 死了，其他 rank 会在下一次集合通信上挂住，重建整组比等待超时快。`RecreateGroupAfterStart` 是它的"等首次全部就绪再启用"版本，避免调度阶段一个 Pod Pending 触发无意义的重建。
- **`startupPolicy`**：`LeaderCreated`（默认，leader 创建后立刻建 worker）或 `LeaderReady`（leader 就绪后再建 worker）。vLLM 的 mp 多节点模式 worker 要连 leader 的 `--master-addr`，用默认值即可——进程会重试；如果 leader 要先起一个 Ray head 再让 worker 加入，`LeaderReady` 更稳。
- **`placementPolicy`**：`type: ExclusiveTopology` 加 `topology`（一个节点标签键），控制器为同一 group 注入 pod affinity / anti-affinity：一个 group 的 Pod 落在同一个拓扑域里，**一个域也只放一个 group**——[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)拓扑感知的推理版。所以标签选得越大，能放下的 group 越少：选可用区，三个可用区最多放三个 group。改这个字段会触发一次滚动更新。同样含义的注解 `leaderworkerset.sigs.k8s.io/exclusive-topology` 还能用，但已弃用。
- **`rolloutStrategy`**：滚动的单位是 group，不是 Pod。`maxUnavailable` 默认 1，`maxSurge` 默认 0，怎样取值见下一节。
- **`groupIdentity`**：创建后不能改。`Ordinal`（默认）用 StatefulSet 管 leader，缩容只能删序号最大的 group，哪怕它是健康的、坏的是另一个。`Hash` 改用 Deployment 管 leader，group 之间没有序号，缩容优先删还没就绪的 group，适合挂在扩缩容后面的推理服务；代价是不支持 `partition` 与 `volumeClaimTemplates`，group 重建后名字和 DNS 地址都会变。
- **`podTerminationPolicy`**：创建后不能改。`Sequential`（默认）让 worker 等 leader 删完再终止，`Parallel` 让两者同时终止。推理要用默认值，原因见[第五章](#五按组-drain缩容与升级时排空在途请求)。

### 5. 按组滚动升级

换镜像时，LWS 从序号最大的 group 往小换，一次换一个，换完的就绪了才换下一个。能不能做到容量不降，看两个参数。上面的 YAML 写的是 `maxUnavailable: 0`、`maxSurge: 1`，2 个 group 的服务这样换：

![按组滚动：maxUnavailable 0、maxSurge 1 时两个 group 的替换顺序](/img/in-post/inference-replicas-and-autoscaling-rolling-by-group.svg)

**说明**：

- **先加后换。**①里先用新版本多起一个 group 2。它就绪之后，才轮到 group 1，再轮到 group 0。每个时刻都有 2 个 group 能接请求。
- **代价是多占一组卡。**滚动期间要多 16 张空闲卡；用了 `ExclusiveTopology`，还要多一个空机柜，否则 group 2 一直 Pending，滚动停在①。
- **用默认值会掉容量。**`maxUnavailable: 1`、`maxSurge: 0` 时没有 group 2，直接换 group 1，再换 group 0，中间一直只剩 1 个 group 能接请求。
- **时间不短。**每一步都要等旧的排空、新的就绪，按 8 分钟就绪算，2 个 group 换完要将近半小时。

`partition` 用来停在半路：只更新序号从 `partition` 到最后的 group。比如 `replicas: 4`、`partition: 3`，只有 group 3 换成新版本，观察没问题再把它改小。注意它和 `maxSurge` 一起用时，多起的 group 会一直留到 `partition` 改回 0。怎样借它做灰度、看哪些指标决定放量，见[《模型评测与发布》](/model-evaluation-and-release.html)。

### 6. DisaggregatedSet：prefill 与 decode 作为一个对象

PD 分离的服务是两组 LWS。分开建也能用，但滚动升级和放置要自己协调。LWS 项目另有一个对象 `DisaggregatedSet`（`disaggregatedset.x-k8s.io/v1`）把它们写在一起：

![DisaggregatedSet 的 roles 与 slices](/img/in-post/inference-replicas-and-autoscaling-roles-and-slices.svg)

**说明**：

- **`roles`**：1–10 个 `DisaggregatedRoleSpec`，每个有 `name`（如 `prefill`、`decode`）、可选的 `scaling`，并内联一个 `LeaderWorkerSetTemplateSpec`（即一个完整的 LWS `metadata` + `spec`）。每个角色就是一个 LWS；限制是 `rolloutStrategy.type` 必须为 RollingUpdate 且不能设 `partition`，因为跨角色的滚动由 DisaggregatedSet 统一编排。一个角色还可以再拆成几个 `subRoles`：共用这个角色的模板，各有各的副本数。
- **`slices`**：整套角色拓扑的独立副本数，默认 1。一个 slice 是"8 个 prefill + 2 个 decode"这样一份完整拓扑；改 `slices` 只增减份数、不触发滚动。
- **`placementPolicy`**：`type` 为 `None` / `ExclusiveSlice`（一个 slice 的所有角色放进同一拓扑域，slice 之间分散）/ `ExclusiveTopology`（再加一个域最多一个 slice），`topology` 是节点标签键。注入方式仍是 pod affinity。
- **副本数的校验**：非 External、也没有 `subRoles` 的角色，`replicas` 要么全为 0、要么全大于 0——不能只留 decode 不留 prefill。

`scaling.mode` 为 `External` 时，控制器为该角色自动创建一个 `DisaggregatedSetRoleScaler`（名字 `<ds>-<role>`）。它只有一个 `spec.replicas`，带 `/scale` 子资源，`status.selector` 只选每个 group 的 leader（`leaderworkerset.sigs.k8s.io/worker-index=0`）。这样 HPA、KEDA 或任何认 `/scale` 的控制器就能**分别**改 prefill 与 decode 的副本数，[第八章第 4 节](#4-pd-分离下的独立扩缩)会用到。

llm-d 的 PD 分离与 wide-EP 两条配方直接用 DisaggregatedSet 部署（`llm-d guides/pd-disaggregation/modelserver/gpu/vllm/base/disaggregatedset.yaml`、`guides/wide-ep/modelserver/gpu/vllm/base/disaggregatedset.yaml`），prefill 与 decode 各是一个 role。

### 7. 扩缩容接口

LWS 有 `/scale` 子资源，HPA 和 KEDA 可以直接改它的 `replicas`，加减的单位是 group。状态里的 `hpaPodSelector` 只选 **leader Pod**，所以 HPA 看的是 leader 的指标。对 vLLM 这正好：指标端点在 leader 的 API server 上，`vllm:num_requests_waiting` 天然是整个副本的数字。缩容时删除 leader 与它的 worker StatefulSet，整组一起消失。

### 8. 其余字段

前面没用到、但可能遇到的字段：

- **`leaderTemplate` / `workerTemplate`**：两个 `PodTemplateSpec`。leader 可以不写，此时与 worker 相同；典型用法是 leader 多开一个服务端口、多一个 readinessProbe，worker 只跑引擎进程。
- **`size`**：每组 Pod 数，默认 1；为 1 时只有 leader，worker StatefulSet 副本为 0——也就是说单 Pod 副本也可以用 LWS 表达，只是没有必要。
- **`subGroupPolicy`**：`subGroupSize` 把一个 group 再切成子组，`subGroupPolicyType` 为 `LeaderWorker`（leader 计入第一个子组）或 `LeaderExcluded`。配合下面的 `placementPolicy.subGroup`，可以表达"一个副本跨两台机器，每台机器内的 Pod 是一个子组、要落在同一拓扑域"。这是 TPU 多 host 与 GPU 跨机 DP/EP 部署用到的字段。
- **`volumeClaimTemplates` / `persistentVolumeClaimRetentionPolicy`**：与 StatefulSet 相同语义，给每个 Pod 一块自己的 PVC，可用于节点本地的权重缓存。
- **`maxGroupRestarts` / `restartBackoff`**：都是可选。前者限制一个 group 最多重建几次，后者给两次重建之间加指数退避（`baseSeconds` 默认 10、`capSeconds` 默认 300），避免启动参数写错的 group 无休止地重建。
- **`networkConfig.subdomainPolicy`**：`Shared`（默认，所有 group 共用一个 headless Service，主机名形如 `my-lws-0.my-lws`、`my-lws-0-1.my-lws`）或 `UniquePerReplica`（每个 group 一个 headless Service，`my-lws-0-1.my-lws-0`）。后者在 group 很多时避免一个 Service 后面挂几百个 endpoint。
- **`scheduling`**（Alpha）：写 `scheduling: {}`，每个 group 就是一个 gang，Pod 要么一起调度要么都不调度，由 K8s 原生的 `Workload` / `PodGroup` 实现。默认关闭，两边都要打开：K8s 1.37 起在 apiserver、controller-manager、scheduler 上开 `GenericWorkload`，apiserver 再加 `--runtime-config=scheduling.k8s.io/v1beta1=true`；LWS 开 `WorkloadAwareScheduling`，并把 `gangSchedulingManagement.schedulerProvider` 设为 `kubernetes`。它不能和 group 级的 `ExclusiveTopology` 同时用。

## 四、冷启动：8 分钟花在哪

### 1. 扩容时间的五段

一个 70B TP=4 副本从 HPA 改 `replicas` 到 readinessProbe 通过，时间花在五段（量级估算，非实测，依赖具体存储与网络）：

| 阶段 | 做什么 | 决定因素 | 典型量级 | 怎么缩短 |
|---|---|---|---|---|
| 调度 | 找到一台有 4 张空闲卡的节点并绑定 | 是否有空闲节点；否则要等 cluster autoscaler 加节点 | 有空闲节点：秒级；云上加节点：3–10 分钟 | 预留缓冲节点<br/>节点池 warm pool<br/>[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)的队列优先级 |
| 拉镜像 | vLLM 镜像 10 GB 量级 | 节点是否已缓存；镜像仓库带宽 | 已缓存：0；未缓存 100–200 MB/s：1–2 分钟 | 节点预拉（DaemonSet）、镜像瘦身（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)）、P2P 分发 |
| 拉权重 | 140 GB 到本地盘或直接读 | 存储路径：对象存储 / 并行文件系统 / 节点 NVMe 缓存 / 镜像 | 对象存储 1 GB/s：2–3 分钟<br/>并行文件系统 5 GB/s：30 秒<br/>本地缓存：≈0 | `pvc://` 直挂、`LocalModelCache`、`oci://`、[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)的分发方案 |
| 加载到显存 | safetensors 读取、反序列化、<span class="inline-tip" data-tip="host to device，主机内存拷到显存">H2D</span> 拷贝 | 磁盘/文件系统读带宽、PCIe、CPU 解码 | 1–3 分钟 | 直接从并行文件系统 mmap；更快的 load format |
| 预热 | CUDA graph 捕获、`torch.compile`、profile run 决定 KV block 数 | 模型、`--max-num-seqs`、编译缓存 | 1–3 分钟 | 持久化 compile cache（llm-d 的 recipe 挂 `/.cache` 卷）；`--enforce-eager` 换吞吐 |

Table: 一个 70B TP=4 副本扩容时间的分解

![一个 70B TP=4 副本从扩容决策到就绪的时间构成](/img/in-post/inference-replicas-and-autoscaling-scaleup-time-breakdown.svg)

**说明**：

- 每段取上表区间的中值。第一条是镜像未缓存、权重从对象存储拉：1.5 + 2.5 + 2 + 2 = 8 分钟就绪，加上 1 分钟信号链路，从决策算起 9 分钟，就是[第七章](#七核心问题的数值推演)用的 T\_ready 与 T\_signal。
- 第二、三条把平台能缩短的两段压掉：镜像预拉、权重放并行文件系统或节点本地缓存，就绪时间降到 4.5 和 4 分钟。
- 剩下的加载到显存和预热共 4 分钟，换存储、预拉镜像都缩短不了，要靠引擎一侧的办法：换更快的加载格式、持久化编译缓存，或者用本章第 4 节的 sleep/wake 跳过这两段。

五段加起来正是题设的 8 分钟量级。前三段是平台能优化的（调度、镜像和权重分发，机制在[《集群与资源》](/gpu-cluster-and-resources.html)里），后两段是引擎的。**扩缩容策略的所有"提前多久"都是这个总时间加上信号链路的延迟**：Prometheus 抓取间隔（15–30 秒）+ HPA 同步周期（15 秒，同步时经 KEDA 现查 Prometheus）+ 控制器建 Pod 的几秒，取整约 1 分钟。

### 2. 冷启动要重建哪些东西

为什么每扩一个副本都要重新等一遍？把「副本」拆开看，它是下面这些东西同时就位的状态，各有各的寿命：

| 对象 | 谁创建 | 住在哪里 | 活多久 |
|---|---|---|---|
| 服务的声明（`LeaderWorkerSet`、`Deployment`，或上一层平台的 CRD） | 用户 | etcd | 服务的一生——它是声明，不是副本 |
| LeaderWorkerSet 生成的一组 Pod（leader 加 worker） | LWS 控制器 | etcd | **一个副本的一生，而这个"副本"跨多个 Pod** |
| 节点上的镜像层与权重缓存 | 一次拉取 | 节点磁盘 | 到被 GC 或淘汰；它在不在，决定下一次扩容这两段是 0 还是三五分钟 |
| 显存里的权重 | 引擎加载 | 显存 | Pod 的一生 |
| CUDA graph 与编译产物 | 引擎预热时捕获 | 进程内存与显存 | Pod 的一生；把 compile cache 挂到卷上才能跨 Pod 复用 |
| KV cache 的 block 池 | profile run 定下块数后一次划定 | 显存 | Pod 的一生；重启即清空 |
| readiness / startupProbe 的判定 | kubelet | Pod 的 status | 每次探测一次；大模型要按半小时量级配 `startupProbe`，否则权重还没读完容器就被杀 |
| `replicas` 这个数 | KEDA → HPA | etcd | 到下一次同步，约 15 秒 |
| 扩缩容所依据的指标采样 | Prometheus 抓取 | 时序库 | 一个抓取间隔，15–30 秒 |
| 在途请求 | 客户端 | 副本进程的内存 | 一个请求；流式可达分钟级，drain 时要等它 |

Table: 一个推理副本就位时，各处出现的东西

**说明**：

**1、"一个副本"在这一层不是一个 Pod。**LeaderWorkerSet 下它是一组 Pod，PD 分离下它是两组角色不同的 Pod。于是所有按 Pod 设计的 K8s 动作——滚动升级、驱逐、HPA 改 `replicas`——都要换成"按组"做。这就是 LeaderWorkerSet 和 `DisaggregatedSet` 存在的全部理由：给"副本"这个单位找一个对象。

**2、冷启动就是 Pod 档的东西要重建，节点档没缓存的也要现拉。**Pod 档三样：显存里的权重、编译产物、空的 KV block 池；节点没缓存时还要现拉两样节点档的：镜像和权重——再加上调度，正是那 8 分钟。能跨 Pod 保住的只有两样：节点磁盘上的缓存，和挂到卷上的 compile cache。所以**"缩短冷启动"翻译过来就是：把尽量多的东西从 Pod 档搬到节点档**。本章第 4 节的手段（预拉镜像、节点缓存、持久化编译缓存）全是这一件事的不同做法。

**3、最短的两行决定了扩缩容的质量上限。**扩容的提前量不能小于"信号链路约 1 分钟加上冷启动 8 分钟"，缩容的 grace period 不能小于最长的在途请求（怎么排空见[第五章](#五按组-drain缩容与升级时排空在途请求)）。两头都远大于 K8s 的默认值，所以第六、七章的重点不是「怎么配 HPA」，而是「怎么比需求早 9 分钟以上知道」。负载信号只存在于引擎内部，而且只在一个采样间隔内有效；平台拿不到它，就只能退回去看 CPU。

**4、唯一一个丢了不报错、只变慢的是缓存。**KV block 池清空之后服务照样正确，只是 TTFT 变长、吞吐下降。它在指标上看得见，在告警上通常看不见——一次滚动升级之后"没坏但是慢了"，多半就是这一行。

### 3. 权重到达新副本的四条路

五段里差别最大的是「拉权重」：同样 140 GB，可以是 3 分钟，也可以是 0。区别在于权重提前放到了哪里：

![140 GB 权重到达新副本的四条路](/img/in-post/inference-replicas-and-autoscaling-weight-paths.svg)

**说明**：

1. **直接挂载**：权重已经在并行文件系统上，PVC 直接挂进 Pod，没有单独的下载。30 秒是把 140 GB 读一遍的时间；引擎边读边往显存拷时，它和「加载到显存」会重叠，实际更短。
2. **每次下载**：Pod 里先跑一个 init 容器，把权重下到 Pod 自己的临时卷（emptyDir），引擎再读。配置最简单，但每个副本都要完整下一遍，扩 4 个副本就是同时从源上拉 560 GB。
3. **打进镜像**：把权重做成 OCI 镜像，用 image volume 挂载。分发交给镜像仓库和节点的镜像缓存，同一个节点上第二次起就不用再拉；没有缓存的节点仍要拉完整的 140 GB。
4. **节点缓存**：提前把权重拉到一组节点的本地盘，Pod 调度到这些节点时直接用。代价是占盘，还要管好「哪些节点上有哪个版本」。

四条路在 KServe 里各对应一种 `storageUri` 或一个 CRD，写法见[《Serving 平台选型》](/choosing-a-serving-platform-kserve-llm-d-dynamo.html#5-权重从哪来)。各要读多久、并发扩容时源上的热点怎么办，见[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html#四推理侧的权重分发)。

### 4. 缩短冷启动的办法

1. **拿掉「拉镜像」和「拉权重」**：节点预拉镜像，权重走上一节的第 1、3、4 条路。8 分钟能降到约 4 分钟。
2. **拿掉「加载到显存」和「预热」**：llm-d 的 Fast Model Actuation 用 vLLM 的 sleep/wake，让模型张量退到主机内存，GPU 由一个占位 Pod 预留，再次需要时秒级唤醒，文档称为 hot start。如果只提前加载好 Python 模块、vLLM 实例仍要重建，叫 warm start。
3. **不让冷启动发生在用户面前**：平时留够扛基线的副本数，不缩到 0（[第八章第 3 节](#3-缩零)）。

做完第 1 条还剩约 4 分钟，仍然远长于 HPA 的反应时间。所以「提前多久扩」这个问题绕不开。

## 五、按组 drain：缩容与升级时排空在途请求

### 1. 一次缩容里发生什么

缩容删掉一个 group，滚动升级换掉一个 group，都从删除这个 group 的 leader Pod 开始：缩容时 leader StatefulSet 删掉序号最大的 leader Pod，升级时它按 `partition` 逐个删掉旧版本的 leader Pod 再按新模板重建。这时 leader 上还挂着几条流式请求，每条可能还要写一两分钟。要让它们写完，三件事都得对：新请求不再进来、引擎肯等在途请求、worker 在这段时间里一直活着。

下面以[第三章第 3 节](#3-完整的-yamltp8--pp2-的-405b)的 `vllm-405b` 从 2 个 group 缩到 1 个为例，删掉的是 group 1（leader `vllm-405b-1`、worker `vllm-405b-1-1`）：

![缩掉 group 1 时一组 Pod 的排空时间线（示意）](/img/in-post/inference-replicas-and-autoscaling-group-drain-timeline.svg)

**说明**：

- **请求入口先摘掉 leader。**leader Pod 一有 `deletionTimestamp`，EndpointSlice 就把它的地址标成 `ready: false`、`terminating: true`，Service 不再给它新连接；llm-d-router 的 EPP 判断 Pod 能否接请求时，有 `deletionTimestamp` 的直接算不就绪（`pkg/epp/util/pod/pod.go` 的 `IsPodReady`），不再选它。但摘除和 kubelet 发 SIGTERM 是并行发生的，网关、kube-proxy 看到变化要几秒；`preStop` 里 sleep 几秒，让入口先摘干净再发信号。
- **vLLM 默认不等在途请求。**`--shutdown-timeout` 默认 0：API server 收到 SIGTERM 后，EngineCore 把所有未完成的请求以 `FINISHED_ABORTED` 结束，流式响应提前结束（`vllm/v1/engine/core.py` 的 `_handle_shutdown`）。设成大于 0 才进入 drain：新到的请求直接拒绝，已在跑的继续 step，没有剩余工作就退出，最多等这么多秒。
- **宽限期按最长的流式请求定。**`terminationGracePeriodSeconds` 从删除那一刻算起，`preStop` 的时间也算在里面；到期 kubelet 发 SIGKILL，不管请求写没写完。所以 leader 的宽限期要大于 `preStop` sleep 加 `--shutdown-timeout`，`--shutdown-timeout` 要大于最长的流式请求。worker 收到 SIGTERM 时已经没有请求，用默认的 30 秒就行。

### 2. worker 为什么活得比 leader 久

TP 组里少一个 rank，请求就断了。所以 leader 排空的那几分钟里，worker 必须一直在。这一点靠的是 owner 引用：

![删掉一个 group 时三个对象的先后](/img/in-post/inference-replicas-and-autoscaling-drain-owner-chain.svg)

**说明**：

- worker StatefulSet 的 `ownerReferences` 指向 leader Pod（LWS `pkg/controllers/pod_controller.go` 的 `setControllerReferenceWithStatefulSet`）。
- **①排空中**：StatefulSet 控制器删 Pod 用默认的后台级联。leader Pod 在优雅终止期间对象还在，垃圾回收器认为这条引用有效，不删 worker StatefulSet，8 个 rank 照常跑。
- **②写完了**：leader 退出，Pod 对象真正删掉，垃圾回收器才回收 worker StatefulSet 和它的 Pod。
- **对照行**：`podTerminationPolicy` 设成 `Parallel` 时，LWS 在 leader 开始终止时就删 worker StatefulSet，在途请求跟着断。推理服务要用默认的 `Sequential`。

### 3. YAML 上要加的三处

落到第三章的 YAML 上，只改 leader 模板的三处（数值示意：假设 `max_tokens` 上限 4096、每个 token 30 ms，最长一条约 2 分钟）：

```yaml title="leaderTemplate 里为排空加的三处"
    leaderTemplate:
      spec:
        terminationGracePeriodSeconds: 180     # > 10 s sleep + 150 s drain，留余量
        containers:
        - name: vllm
          args:
          - >-
            exec vllm serve /models/Llama-3.1-405B-Instruct
            ...
            --shutdown-timeout 150
          lifecycle:
            preStop:
              sleep: {seconds: 10}             # 先让 EndpointSlice / EPP 摘掉这个 leader
```

`preStop` 的 `sleep` 动作是 K8s 的稳定字段，镜像里不需要有 `sleep` 命令。

### 4. 两个容易漏掉的情形

1. **节点维护不要直接 `kubectl drain`。**它驱逐节点上的每个 Pod；驱逐的若是某个 group 的 worker，`RecreateGroupOnPodRestart` 会立刻以前台级联删掉 leader，worker StatefulSet 和 leader 一起被删，上面的顺序全被绕过，这个 group 的在途请求全断。先 `kubectl cordon` 节点，再删落在这台节点上的那些 group 的 leader Pod，让它们按上面的顺序排空后到别的节点上重建，最后再 drain。
2. **排空中的 group 占着卡却不接新请求。**它在宽限期里仍占着 16 张卡，同名的新 leader 要等旧 Pod 对象删掉才建得出来。缩容时这几分钟里能接新请求的只剩 group 0；滚动升级时这段空档由 `maxSurge: 1` 多起的那个 group 补上。缩容的节奏（[第六章第 4 节](#4-缩容稳定窗口)的稳定窗口、每次缩几个）要把这段时间算进去。

## 六、指标与 HPA 的算法

### 1. 为什么 CPU 利用率没有意义

vLLM 进程的 CPU 做三件事：HTTP 与 tokenizer、调度器每步的簿记、向 GPU 提交 kernel 并等待。GPU 满载时 CPU 可能只有百分之十几；GPU 空转时 CPU 也差不多——CPU 与负载几乎解耦。内存同理：KV cache 在显存里，host 内存基本不随并发变化。`nvidia.com/gpu` 是整数资源，K8s 没有"GPU 利用率"这个指标；DCGM 的 `DCGM_FI_DEV_GPU_UTIL_RATIO`（0–1）只表示"有 kernel 在跑"，一个请求就能让它到 1。这是 dcgm-exporter 4.9.0 起（GPU Operator v26.7.3 起自带）的名字，更早的版本名字和单位不同。

真正的负载在引擎内部，vLLM 在 `vllm/v1/metrics/loggers.py` 里注册（标签是 `model_name` 与 `engine`）：

- **vllm:num_requests_running**：正在被批处理执行的请求数（gauge）
- **vllm:num_requests_waiting**：等待调度的请求数（gauge）——排队即饱和
- **vllm:num_requests_waiting_by_reason**：按原因分的等待数（capacity 等）
- **vllm:kv_cache_usage_perc**：KV cache 占用比例，1 = 100%；网关选副本也看它
- **vllm:time_to_first_token_seconds**：TTFT 直方图
- **vllm:inter_token_latency_seconds**：token 间延迟直方图
- **vllm:request_time_per_output_token_seconds**：每请求的 TPOT 直方图
- **vllm:e2e_request_latency_seconds**：端到端延迟直方图
- **vllm:request_queue_time_seconds**：请求在队列里的时间直方图
- **vllm:prefix_cache_queries / vllm:prefix_cache_hits**：前缀缓存的查询与命中计数，看得出同前缀请求去同一副本有多少收益
- **vllm:num_preemptions**：因 KV 不足被抢占的请求数

这些指标由引擎定义、由平台消费，扩缩容、网关和可观测都用它们。采集周期、聚合方式和阈值，每一处都会影响扩容有多快。

选哪个作为扩缩容信号，要看它是**领先**还是**滞后**：`num_requests_waiting` 只在副本已经满了之后才非零，是滞后指标——适合做"必须扩"的兜底；`num_requests_running` 与 `kv_cache_usage_perc` 随负载线性上升，可以在饱和之前触发，是领先指标；TTFT 直方图是用户体验本身，但它是结果而不是原因，并且直方图分位数在低流量时噪声很大。llm-d 的 EPP 在 Router 侧也导出汇总指标，请求都从它这里过，一条序列就是整个池的数，不用逐个 Pod 加总（`docs/architecture/autoscaling/keda-epp.md`）：

- **llm_d_epp_inflight_requests**：池里的在途请求数，llm-d 默认推荐的扩缩容信号，意义和 `num_requests_running` + `num_requests_waiting` 相当，不需要额外打开什么
- **llm_d_epp_flow_control_queue_size**：Flow Control 队列里等待后端容量的请求数，配 `llm_d_epp_request_running` 一起用；只有开了 Flow Control、且池已饱和时才有请求，和 `num_requests_waiting` 一样偏滞后
- **llm_d_epp_flow_control_pool_saturation**：池的饱和度，0–1 以上，实验性，也要开 Flow Control

> [!NOTE] Java 经验参照：扩容看 CPU 利用率
>
> 后端服务的扩缩容信号几乎总是 CPU：它是瓶颈，而且在进程外就能量到，不需要应用配合。推理副本两条都不成立。CPU 基本是空的——活都在 GPU 上；GPU 的"利用率"也不行——decode 阶段 kernel 连续发射，`DCGM_FI_DEV_GPU_UTIL_RATIO` 贴着 1，但离饱和还很远。真正能说明"该扩了"的数只在引擎进程内部：等待队列长度、KV 使用率、抢占次数。
>
> 换成 Java 的说法：相当于不看机器 CPU，改去读 `ThreadPoolExecutor.getQueue().size()` 然后据此加机器。区别在于这个数要先从引擎的 `/metrics` 出来、进 Prometheus，再等 HPA 下一次同步时经 KEDA 查到——这条链路总共约 1 分钟，正是[第七章](#七核心问题的数值推演)里「提前量」要算进去的那一截。

### 2. 饱和点：一个副本最多扛多少

阈值要和「一个副本的容量」比才有意义。**饱和点 C 是一个副本在延迟目标内最多能同时处理的请求数**，用压测得到：逐步加并发，看 TPOT 的 p95 在哪个并发上碰到目标。

它可能由两样东西决定，取先到的那个：

- **算力**：每一步要算的 token 越多，每个 token 的间隔越长。本篇的例子里，并发到 64 时 TPOT 碰到目标，C = 64。
- **显存**：KV cache 放满之后，新请求只能排队。本篇的例子里显存约能放 110 个并发，所以先到的是算力。上下文变长时会反过来。

超过 C 以后，`running` 不再涨，多出来的请求都进 `waiting`。例子里把引擎的并发上限 `--max-num-seqs` 也设成 64，两者对齐。怎样压测、怎样找拐点，见[《如何衡量一个 LLM Serving 系统？》](/how-to-measure-llm-serving.html)。

### 3. HPA 一次同步怎样算出副本数

HPA 每 15 秒同步一次。用「每副本平均值」（`AverageValue`）做目标时，算法只有两步：

1. 算比值：总数 ÷（当前副本数 × 阈值）。在 0.9 到 1.1 之间就不动，这是默认 10% 的**容忍度**，避免来回抖动。
2. 出了这个范围，期望副本数 = ceil(总数 ÷ 阈值)。多个指标各算一个，取最大的。

![HPA 一次同步怎样算出副本数](/img/in-post/inference-replicas-and-autoscaling-hpa-one-sync.svg)

**说明**：

- **触发点比阈值高 10%。**阈值 41、3 个副本，不是总数到 123 就扩，要超过 1.1 × 123 ≈ 135 才扩。推演阈值时要把这一段算进去。
- **第三行的 `running` 封顶了。**3 个副本最多跑 192 个，另外 108 个在排队，`running` 看不见它们。这时实际并发是 300，需要 ceil(300 ÷ 64) = 5 个副本，HPA 只算出 4 个。所以阈值不能贴着饱和点，等到满了才触发就会一步一步慢慢加。
- **`waiting` 补的就是这个缺口**：108 ÷ 4 = 27，会直接把期望副本数推到上限。它反应晚，但不会低估。

### 4. 缩容稳定窗口

扩容要快，缩容要慢：缩错一个，再加回来又是 8 分钟。HPA 的做法是**稳定窗口**：记住过去一段时间里每次算出的期望副本数，缩容时取其中最大的。下面是高峰回落的一段，阈值 56、窗口 15 分钟、一开始有 6 个副本：

![缩容稳定窗口：取过去 15 分钟里最大的期望副本数](/img/in-post/inference-replicas-and-autoscaling-stabilization-window.svg)

**说明**：

- 23:40 算出来已经只要 5 个，但往回看 15 分钟里还有 6，所以不动。到 23:55，窗口里的 6 都过期了，才缩第一个。
- 效果是每一档都比负载晚 15 分钟。中途并发又涨回来，副本还在，不用重新等冷启动。
- 23:55 当时算出的是 3，但采用的是 5，因为窗口里最大的是 5。

### 5. HPA 自定义指标与 KEDA 两条链路

HPA 要用引擎指标，需要一个实现了 `custom.metrics.k8s.io` 或 `external.metrics.k8s.io` 的 API 服务（通常是 prometheus-adapter），在它的配置里把 PromQL 映射成指标名，再在 HPA 的 `metrics[].type: Pods` 或 `External` 里引用。链路是 Prometheus → adapter → HPA，配置分散在三处，adapter 的规则语法与 PromQL 之间还有一层翻译。HPA 本身有两个硬约束：`minReplicas` 通常 ≥ 1（`HPAScaleToZero` 从 v1.37 起是 beta、默认开启，允许写 0，但必须带 Object / External 指标），且默认的同步周期 15 秒、scaleDown 稳定窗口 5 分钟等参数在 `behavior` 里调。

KEDA 把这一层收敛成一个 CRD：`ScaledObject`。
KEDA 的工作方式是**生成并拥有一个 HPA**：它自己实现 `external.metrics.k8s.io`，把每个 trigger 变成 HPA 的一个 External 指标，HPA 的比例计算（desired = ceil(current × metric / target)）与 behavior 仍是 K8s 的；KEDA 额外做的是 0 ↔ 1 的激活（`activationThreshold`）、多触发器、cron 与 fallback。

两条链路粗看都是"Prometheus → 某个 metrics API → HPA → `/scale`"，差别在谁拥有 HPA、PromQL 写在哪、以及 0 ↔ 1 这一步由谁做。图中括号里是信号延迟的两段来源：抓取最多 30 秒、同步 15 秒，加上控制器建 Pod 的几秒，取整为 `T_signal ≈ 1 分钟`：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：HPA + prometheus-adapter 与 KEDA 两条扩缩容链路：差别在谁拥有 HPA、PromQL 写在哪、0 ↔ 1 由谁做
flowchart TB
    VLLM["<b>vLLM Pod /metrics</b><br/>• vllm:num_requests_running 等"]
    PROM["<b>Prometheus</b><br/>• 抓取间隔 15–30 s"]
    VLLM --> PROM
    subgraph hpaPath["路径 A：HPA + prometheus-adapter"]
        AD["<b>prometheus-adapter</b><br/>• 规则文件：PromQL → 指标名<br/>• 实现 custom.metrics.k8s.io"]
        HPA1["<b>HPA（用户手写）</b><br/>• type: Pods 或 External<br/>• ceil(cur × metric / target)<br/>• minReplicas ≥ 1"]
        AD --> HPA1
    end
    subgraph kedaPath["路径 B：KEDA ScaledObject"]
        SO["<b>ScaledObject（用户手写）</b><br/>• triggers：prometheus、cron<br/>• fallback<br/>• idleReplicaCount"]
        KM["<b>KEDA</b><br/>• 实现 external.metrics.k8s.io<br/>• HPA 来问时现查 Prometheus"]
        HPA2["<b>HPA（KEDA 生成并拥有）</b><br/>• 每个 trigger 一个 External 指标<br/>• 多个指标取最大值<br/>• behavior 原样拷入"]
        SO --> KM
        SO -- "生成" --> HPA2
        KM --> HPA2
        KM -- "0 ↔ 1：KEDA 直接改" --> SCALE
    end
    PROM --> AD
    PROM --> KM
    HPA1 -- "同步周期 15 s" --> SCALE
    HPA2 -- "同步周期 15 s" --> SCALE
    SCALE["<b>/scale 子资源</b><br/>• Deployment<br/>• LWS<br/>• DisaggregatedSetRoleScaler"]
    SCALE --> VLLM
    classDef src fill:#f1f5f9,stroke:#64748b;
    classDef a fill:#fef3c7,stroke:#b45309;
    classDef b fill:#dbeafe,stroke:#1d4ed8;
    class VLLM,PROM,SCALE src;
    class AD,HPA1 a;
    class SO,KM,HPA2 b;
```

`SCALE → VLLM` 这条回边是闭环里最慢的一段：改了 `replicas` 之后新副本要 8 分钟才开始上报指标，这期间流量还在涨、`ceil(total / target)` 只会算出更大的 desired。这个控制回路的死区（dead time）约 9 分钟，远大于 HPA 的 15 秒同步周期，所以扩容侧不应再加稳定窗口或分步试探（`scaleUp.stabilizationWindowSeconds: 0`，一次最多加 4 个），而缩容侧要用 15 分钟窗口把"回落是不是暂时的"这个判断拖到有把握为止。

KServe 和 llm-d 都选了 KEDA：KServe 有 `scaling.keda` 字段，llm-d 的配方（`guides/workload-autoscaling/keda-epp/`）直接给一个读 EPP 指标的 `ScaledObject`，prometheus-adapter 那条路已被它弃用。本篇后面也用 KEDA。

## 七、核心问题的数值推演

### 1. 假设

把核心问题变成可以算的形式，需要补几条假设（全部是假设，替换成自己的压测数字即可）：

| 假设 | 取值与推导 |
|---|---|
| 副本 | 70B BF16，TP=4，4 × 80 GB。权重 140 GB → 每卡 35 GB；`--gpu-memory-utilization 0.9` → 每卡 72 GB 可用，KV 约 37 GB/卡、148 GB/副本。<br/>Llama-3-70B 每 token KV 320 KB（80 层 × 2 × 8 KV head × 128 × 2 B）→ 约 46 万 token 的 KV；平均上下文 4k → 显存上能放约 110 个并发 |
| 饱和点 C | 压测得到：并发到 64 时 TPOT p95 触到 SLO（假设，显存够但算力不够）；引擎的 `--max-num-seqs` 也设成 64，再往上 waiting 开始增长<br/>→ 一个副本的"容量"是 64 个在途请求 |
| 高峰 | 20:00 起 40 分钟内并发从 100 线性爬到 350，持续到 23:30，之后 30 分钟内回落<br/>→ 峰值需要 ceil(350 / 64) = 6 个副本；爬升速率 r = (350 − 100) / 40 ≈ 6.25 并发/分钟 |
| 就绪时间 T\_ready | 8 分钟（题设） |
| 信号延迟 T\_signal | 抓取 30 s + HPA 同步 15 s + 建 Pod 几秒，取整 1 分钟 |

Table: 扩缩容算例的假设

### 2. 反应式：从提前量倒推阈值

扩容决策在 t 时刻做出，新副本在 t + T_signal + T_ready = t + 9 分钟就绪。这 9 分钟里并发增加 Δ = r × 9 ≈ 56。要在新副本就绪前不出现排队，触发时刻现有副本必须还有 56 个并发的余量。HPA 什么时候触发，由阈值 τ 和默认 10% 的容忍度一起决定：每副本在途请求超过 1.1τ，也就是 D > 1.1·N·τ 时才动。两件事合起来：

$$
N \cdot C - 1.1\,N\tau \ge r \,(T_{\text{signal}} + T_{\text{ready}})
$$

式子里的 N 是第一次触发时的副本数，也就是平时的副本数；而平时的副本数又由阈值决定：N = ceil(100 / τ)。两者要同时成立：

- **N = 2 不可能**：两个副本要在 D ≤ 72 时就触发，可平时的 D 就是 100。平时只留 2 个副本的纯反应式，爬升期一定排队。
- **N = 3**：3 × 64 − 3.3τ ≥ 56 → τ ≤ 41；而 ceil(100 / 41) = 3，自洽。之后每多一个副本余量只会更大（N = 4 时在 D ≈ 180 触发，余量 76）。

所以 **`vllm:num_requests_running` 的 AverageValue 阈值取 41**，约为饱和点的 64%，纯反应式的基线是 3 个副本而不是 2 个。按这个阈值推演，3 → 8 的五次扩容如下，爬升期没有一分钟排队；阈值取 42 起开始出现排队：

| 触发时刻 | 副本数 | 触发时的并发（1.1 × 41 × N） | 新副本就绪 | 就绪前的并发 | 原有副本的容量（64 × N） |
|---|---|---:|---|---:|---:|
| 20:06 | 3 → 4 | 135 | 20:15 | 192 | 192 |
| 20:13 | 4 → 5 | 180 | 20:22 | 237 | 256 |
| 20:20 | 5 → 6 | 226 | 20:29 | 282 | 320 |
| 20:27 | 6 → 7 | 271 | 20:36 | 327 | 384 |
| 20:35 | 7 → 8 | 316 | 20:44 | 350 | 448 |

Table: 阈值 41 时的五次扩容

用 `kv_cache_usage_perc` 表达是同一个数除以显存能放的并发：41 / 110 ≈ 0.37——注意这个换算依赖平均上下文长度，长上下文流量下 KV 会先于算力饱和，两个指标应该都挂上取大者。

`num_requests_waiting` 不能做主指标：它非零的时刻就是现有副本已经满了的时刻，此后 9 分钟里每分钟多 6 个请求进队列，TTFT 直线上升。它的正确位置是兜底：阈值 4 意味着"任一副本持续有几个请求在排队"，触发后 HPA 会按比例再加副本。

### 3. 代价：领先阈值等于峰值过配

阈值 41 有个直接后果。峰值 D = 350 时 HPA 停在 **8** 个副本（350 / (8 × 41) ≈ 1.07，落在容忍度内）、32 张卡，而不是 6 个副本、24 张卡。这不是参数没调好，而是反应式扩缩容的结构性代价：**为 9 分钟的就绪时间预留的 36% headroom，在稳态高峰时也被保留下来**。两个可选的缓解都不完美——把阈值抬到 58（90%），平时回到 2 个副本、高峰 6 个，但爬升期 20:04–20:44 之间累计约 35 分钟在排队：第一次触发时 2 个副本已经满了，`running` 封顶之后每次只算出多 1 个（[第六章第 3 节](#3-hpa-一次同步怎样算出副本数)图里的第三行），而每加一个要再等 9 分钟；用 `scaleUp.policies` 限制每步最多加几个副本只能约束速度、不能改变 HPA 算出的目标值。

下面的卡时账全部用同一个口径：**多占的卡时 = (占卡副本数 − ceil(D / 64)) × 4 张卡，对时间积分**。Pod 从创建起就占着卡，所以 8 分钟的启动期也算在内。表里的数是按第 1 节的假设逐分钟推演的结果，不是实测：

| 策略 | 卡时账 |
|---|---|
| 反应式，阈值 41 | 平时 3 副本而不是 2 → 约 77 卡时/天<br/>高峰 8 副本而不是 6 → 约 23 卡时/天<br/>爬升与回落段 → 约 12 卡时/天<br/>合计约 112 卡时/天 |
| 反应式，阈值 58 | 平时 2 副本、高峰 6 副本，几乎不多占（约 2 卡时/天）；但爬升期累计约 35 分钟在排队，TTFT 劣化 |
| 常驻 6 副本 | 高峰之外多 4 个副本（16 张卡 × 约 20.5 h），合计约 329 卡时/天——总纲说的"浪费 16 张卡" |

Table: 三种扩缩容策略的卡时账（每天一个 3.5 小时的高峰）

### 4. 组合方案：预测触发 + 指标兜底 + 缩容慢

每天固定时间的高峰是**可预测**的，可预测的负载不应该用反应式指标去追。组合方案是四条规则，写成 YAML 就是[第八章](#八写成配置再压测)的 `ScaledObject`：

- **cron 触发器**在 19:48 把期望副本抬到 6：20:00 开始爬升、20:40 到峰值。新 Pod 19:49 创建、19:57 就绪，比第一个额外副本被需要的时刻（D 超过 128，约 20:04）早 7 分钟。代价是从 19:49 起 6 个副本就占着卡，而需要的副本数要到 20:35 才涨到 6：这段多占约 8 卡时/天。cron 的 `end: 23:30` 之后地板回到 `minReplicaCount: 2`，但实际缩容由 HPA 的 `scaleDown` behavior 控制。
- **`num_requests_running` 触发器**仍然保留，负责 cron 没覆盖的意外流量，但阈值不能沿用 41：它在正常高峰里算出的 desired 是 ceil(350 / 41) = 9——**这会覆盖 cron 的 6**（HPA 取最大值）。所以在有 cron 的方案里，反应式阈值抬到接近饱和：取 **56**（88%），此时它在预期高峰内不动（350 / (6 × 56) ≈ 1.04，落在容忍度内，保持 6 个副本），只在 D 超过 1.1 × 6 × 56 ≈ 370、即比预测高出约 6% 时介入，往上最多扩到 `maxReplicaCount: 8`。
- **预测失败时**（那天 cron 没覆盖，只有 2 个副本，running 56、waiting 4、`maxReplicaCount: 8`）：running 在 D ≈ 123 时触发；新副本 9 分钟后才就绪，这期间排队一直在涨，waiting 触发器在 20:10 左右就把副本抬到上限 8。第一批新副本就绪后 waiting 归零，多扩的 2 个过了稳定窗口再缩掉，高峰期停在 6 个。整个爬升期累计约 9 分钟在排队。作为"预测失败时的代价"可以接受，但它说明 running 阈值贴近饱和时只能当兜底，不能单独承担爬升。
- **缩容慢**：`scaleDown.stabilizationWindowSeconds: 900` 加每 5 分钟缩 1 个。稳定窗口取过去 15 分钟里最大的期望副本数，所以每一档都比负载晚 15 分钟：23:30 之后负载用 30 分钟回落，6 → 2 约在 00:14 走完，比紧跟负载缩容多留约 1.2 副本·时，即约 5 卡时/天，换来的是回落期一次二次高峰不需要再等 8 分钟。

![三种扩缩方案在同一时间轴上的对照](/img/in-post/inference-replicas-and-autoscaling-scaling-timeline.svg)

**说明**：

- 时间轴只画爬升（19:40–20:50）和回落（23:25–00:20）两段，中间 350 并发的平台期省略。最上面一条是第 1 节假设的并发 D。
- 每行的虚线是按饱和点算的需要副本数 ceil(D / 64)，实线是**占卡**副本数（Pod 创建起算），点线是**就绪**副本数。实线与虚线之间的色块就是多占的副本，面积乘 4 张卡就是那一行的卡时；点线始终不低于虚线，就是不排队。
- 反应式一行：▲ 是 20:06 的第一次扩容决策，之后每 7 分钟左右加一个，到 8 个停住；回落段按 HPA 默认的 5 分钟缩容稳定窗口画。
- 组合方案一行：19:48 的 ▲ 是 cron 触发，19:57 就绪；23:53 的 ▼ 是第一档缩容，之后 00:00、00:07、00:14 各缩一个。

组合方案的两项合计每天约 13 卡时的额外开销（抬高的 running 阈值在预期高峰内不增加副本），对比纯反应式的 112 卡时与常驻的 329 卡时。剩下的不确定性在预测本身：高峰提前、周末形态不同、营销活动——这些要靠日常的容量规划，用最近的流量曲线去修正 cron 的时间与 `desiredReplicas`。

### 5. 结论

| 项 | 结论 |
|---|---|
| 指标 | 主：cron（可预测的日高峰）<br/>辅：`vllm:num_requests_running` AverageValue（领先，意外流量）<br/>兜底：`vllm:num_requests_waiting` AverageValue（滞后，任何排队都扩）<br/>长上下文流量再挂 `vllm:kv_cache_usage_perc` |
| 阈值 | 无 cron 的纯反应式：τ ≤ (N·C − r·(T\_signal + T\_ready)) / (1.1·N)，N 是平时的副本数，且要满足 N = ceil(D\_平时 / τ)；本例 N = 3、τ = 41/副本，代价是平时 3 副本、峰值 8 副本<br/>有 cron：running 抬到 ~0.9 C（本例 56），waiting 取 4 |
| 提前多久 | cron 提前 T\_signal + T\_ready + 余量 ≈ 12 分钟；反应式的"提前"就是阈值与饱和点之间的差 ÷ 爬升速率 |
| 不浪费 | 缩容 15 分钟稳定窗口 + 每 5 分钟 1 个；idle 时段 minReplicaCount 2 而不是 0（8 分钟冷启动不能对用户暴露） |

Table: 扩缩容结论：指标、阈值、提前多久

这个推演里最不该被跳过的一步是**测出 C 与 r**：C 来自对单副本的压测（怎样压测、怎样找拐点见[《如何衡量一个 LLM Serving 系统？》](/how-to-measure-llm-serving.html)），r 来自历史流量曲线。没有这两个数，任何阈值都是猜的。

## 八、写成配置，再压测

### 1. 完整的 ScaledObject

目标是一个 LWS（核心问题的 70B TP=4 单节点服务，写成 `size: 1`，名字 `vllm-70b`，命名空间 `serve`；Pod 模板带 `app: vllm-llama-70b`、`variant: bf16` 两个标签，[《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)的 `InferencePool` 用它们选 Pod）。三个触发器：领先指标 `num_requests_running`、滞后兜底 `num_requests_waiting`、以及一个按预测高峰的 cron。56、4、19:48 和 8 都来自[第七章](#七核心问题的数值推演)。

```yaml title="serve/keda-scaledobject.yaml：三个触发器"
# mini-platform/serve/keda-scaledobject.yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: vllm-70b
  namespace: serve
spec:
  scaleTargetRef:
    apiVersion: leaderworkerset.x-k8s.io/v1
    kind: LeaderWorkerSet
    name: vllm-70b                       # 也可以是 apps/v1 Deployment，或 disaggregatedset.x-k8s.io/v1 DisaggregatedSetRoleScaler
  minReplicaCount: 2                     # ≥ 1 又没有 idleReplicaCount：不用写 pollingInterval / cooldownPeriod，写了也不起作用
  maxReplicaCount: 8                     # 比预测的高峰多留 2 个；写成 6，流量超出预测时就扩不动了
  fallback:
    failureThreshold: 4                  # 连续失败超过 4 次 → 保持当前副本数（不要因为监控挂了而缩容）
    replicas: 2
    behavior: currentReplicasIfHigher
  advanced:
    restoreToOriginalReplicaCount: false
    horizontalPodAutoscalerConfig:
      name: vllm-70b
      behavior:
        scaleUp:
          stabilizationWindowSeconds: 0  # 扩容不等
          selectPolicy: Max
          policies:
          - type: Pods
            value: 4                     # 一步最多加 4 个副本：2 → 6 一次到位
            periodSeconds: 60
        scaleDown:
          stabilizationWindowSeconds: 900  # 15 分钟内的指标最高值决定缩容，避免高峰中的短暂低谷触发缩容
          policies:
          - type: Pods
            value: 1                     # 每 5 分钟最多缩 1 个：缩掉再扩回来要 8 分钟
            periodSeconds: 300
  triggers:
  - type: prometheus
    name: running
    metricType: AverageValue             # 总数 / 副本数 与 threshold 比
    metadata:
      serverAddress: http://prometheus-k8s.monitoring.svc:9090
      query: sum(vllm:num_requests_running{namespace="serve", model_name="llama-70b"})
      threshold: "56"                    # 每副本 56 个在途请求 ≈ 饱和点 64 的 88%；没有 cron 触发器时取 41，推导见第七章
      activationThreshold: "1"
  - type: prometheus
    name: waiting
    metricType: AverageValue
    metadata:
      serverAddress: http://prometheus-k8s.monitoring.svc:9090
      query: sum(vllm:num_requests_waiting{namespace="serve", model_name="llama-70b"})
      threshold: "4"                     # 任一副本出现持续排队即扩：滞后兜底
  - type: cron
    name: evening-peak
    metadata:
      timezone: Asia/Shanghai
      start: "48 19 * * *"               # 高峰 20:00 开始爬升，提前 12 分钟把地板抬到 6
      end: "30 23 * * *"
      desiredReplicas: "6"
```

几处与 LLM 相关的选择：

- `metricType: AverageValue` 让阈值是"每副本"的数字，副本数变化时语义不变；
- `scaleUp.policies` 用 `Pods: 4`：K8s 默认的扩容限速是每 15 秒加 4 个或翻倍、取大者，2 → 6 本身不会被截断；显式写出来是把"每分钟最多加 4 个副本"固定下来，副本多了以后默认的翻倍一次就会加 6 个、8 个；
- `scaleDown` 的 15 分钟稳定窗口加每 5 分钟缩 1 个，是因为**缩错的代价是 8 分钟**——一个副本缩掉后再需要它，用户要等 8 分钟；
- `fallback` 用 `currentReplicasIfHigher`，监控故障时宁多勿少；
- `scaleUp` 的稳定窗口取 0，而 llm-d 的示例扩容窗口也取 300 秒。它防的是启动期间请求积压、在途总数虚高，多扩出几个副本；本例的阈值留了余量，爬升期不排队，等 5 分钟反而会错过提前量；
- **扩出来的副本不一定接得到流量**。路由按前缀缓存亲和选副本时，新副本缓存是空的，请求可能继续挤在老副本上。llm-d 文档里的一次实测（Qwen3-30B-A3B，512 个并发共享 8 个前缀，2 扩到 8 个副本），默认路由配置下新副本就绪后一个请求也没分到，换成按预测延迟路由后分到约 74%。扩容后要看每个副本各自的 `num_requests_running`，不能只看副本数。

副本由 KServe 的 `LLMInferenceService` 生成时，不要再手写 `ScaledObject`，把同样的触发器写进它的 `scaling.keda`，写法见[《Serving 平台选型》](/choosing-a-serving-platform-kserve-llm-d-dynamo.html#6-把扩缩容写进同一份声明)。

### 2. KEDA 的字段

`ScaledObjectSpec` 的字段，上面没用到的也列在这里：

- `scaleTargetRef`：`name`、`apiVersion`、`kind`——任何带 `/scale` 子资源的对象（Deployment、LWS、DisaggregatedSetRoleScaler…）
- `pollingInterval`：KEDA 自己轮询触发器的间隔（秒，默认 30）。只在 KEDA 要亲自改副本数时有用：`minReplicaCount` 为 0、设了 `idleReplicaCount`，或某个触发器开了 `useCachedMetrics`。其余情况由 HPA 每次同步时经 KEDA 现查，这个字段不起作用
- `cooldownPeriod`：最后一个触发器变为不活跃后、缩到 0（或 `idleReplicaCount`）前等待的秒数；只管缩零，普通缩容由生成的 HPA 的 behavior 管
- `initialCooldownPeriod`：对象刚创建后的等待
- `idleReplicaCount`：所有触发器都不活跃时的副本数（缩零就是 0）；必须 < `minReplicaCount`
- `minReplicaCount` / `maxReplicaCount`
- `triggers[]`：`type`（prometheus、cron、…）、`name`、`metricType`（Value / AverageValue；external 指标不支持 Utilization）、`metadata`（各 scaler 自己的键）、`authenticationRef`、`useCachedMetrics`
- `advanced.horizontalPodAutoscalerConfig.behavior`：原样拷进生成的 HPA（scaleUp / scaleDown 的 `stabilizationWindowSeconds` 与 `policies`）
- `advanced.horizontalPodAutoscalerConfig.name`：生成的 HPA 名
- `advanced.restoreToOriginalReplicaCount`：删 ScaledObject 时是否恢复原副本数
- `advanced.scalingModifiers`：`formula` / `target` / `activationTarget` / `metricType`——多个触发器的组合公式
- `fallback`：连续取指标失败超过 `failureThreshold` 次后的副本数 `replicas` 与 `behavior`（static / currentReplicas / currentReplicasIfHigher / …）

Prometheus scaler 的 metadata 键在 `pkg/scalers/prometheus_scaler.go` 的 `prometheusMetadata`：`serverAddress`、`query`（必须聚合成一个数）、`threshold`、`activationThreshold`（可选，超过它才算"活跃"，用于缩零判断）、`namespace`、`queryParameters`、`customHeaders`、`ignoreNullValues`（默认 true）、`unsafeSsl`、`timeout`。cron scaler（`cron_scaler.go`）的键是 `start`、`end`、`timezone`、`desiredReplicas`。多个触发器同时存在时，HPA 取各指标算出的期望副本数的最大值。

### 3. 缩零

缩到零省的是空闲时段的全部 GPU；代价是第一个请求要等一个完整的冷启动——对 70B 就是 8 分钟，没有用户会等。所以缩零只适合三类服务：内部工具与实验模型（可以等）、小模型（冷启动 30 秒以内）、以及有预热机制的平台。KEDA 的缩零由 `idleReplicaCount: 0` / `minReplicaCount: 0` 加 `activationThreshold` 实现，指标从 0 变为非 0 时 KEDA 直接把副本改成 `minReplicaCount`，再交给 HPA；这一步靠 KEDA 自己轮询，`pollingInterval` 在这里才起作用。副本为 0 时请求要有地方等：llm-d 靠 EPP 的 Flow Control 把请求排在内存里，EPP 重启就丢。Knative 用自己的 activator 缓冲请求，同样躲不开权重加载。

### 4. PD 分离下的独立扩缩

prefill 与 decode 的饱和信号不同：prefill 是算力受限，主指标用输入 token 到达率，除以单副本的 prefill 吞吐就是需要的副本数；prefill 副本自己的 `vllm:num_requests_waiting` 只做兜底，理由和不分离时一样，它非零时已经在排队了（EPP 侧的 `llm_d_epp_inflight_requests`、`llm_d_epp_flow_control_queue_size` 是池级的，不分角色，只能做整体需求信号）；decode 是并发与 KV 受限，指标是 `vllm:num_requests_running` 或 `vllm:kv_cache_usage_perc`。对象层需要两个独立的 `/scale` 目标：两个 Deployment / LWS 各挂一个 ScaledObject；`DisaggregatedSet` 用 `scaling.mode: External` 为每个角色生成 `DisaggregatedSetRoleScaler`。

一个约束：xPyD 的比例不是任意的。prefill 副本产生的 KV 要能被 decode 副本吸收，NixlConnector 还要求 decode 的 TP 不小于 prefill 的 TP，反过来多数模型不支持（llm-d `docs/operations/disaggregation/vllm.md`）。实践中通常固定比例、按同一比例扩缩，或者只让一侧弹性、另一侧按容量上限配死。

### 5. 用 scale-bench.py 验证

配置写好后，要在真实集群上看它是不是按推演的时间动作。下面的脚本线性爬升并发，每 15 秒打印一行：当前并发、`spec.replicas`、已创建和已就绪的副本数，以及 vLLM 的 running、waiting 和 KV 占用。

```python title="serve/scale-bench.py：爬升并发并记录副本就绪"
# mini-platform/serve/scale-bench.py —— 线性爬升并发，记录 vLLM 队列、副本数与每个副本的就绪耗时
# 用法：python3 scale-bench.py --url http://<gateway-or-svc>:8000 --model llama-70b \
#          --target vllm-70b --kind lws --namespace serve --ramp-min 40 --peak 200 --base 40
# 只依赖标准库；副本状态通过 kubectl 读取（kind: lws | deploy | dsrs）。
import argparse, json, random, subprocess, threading, time, urllib.request

def chat(url, model, prompt_tokens=512, max_tokens=128):
    # 每个请求的词都不同：prompt 相同会命中前缀缓存，prefill 的压力就测不出来
    words = " ".join(random.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(prompt_tokens))
    body = json.dumps({"model": model, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": words}]}).encode()
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            r.read()
        return time.time() - t0, None
    except Exception as e:                       # 超时/5xx 也要计数，它们就是饱和的表现
        return time.time() - t0, type(e).__name__

def kube_replicas(kind, name, ns):
    """返回 (spec.replicas, status.replicas, status.readyReplicas)。lws 与 dsrs 都有这三项。"""
    out = subprocess.run(["kubectl", "get", kind, name, "-n", ns, "-o", "json"],
                         capture_output=True, text=True, check=True).stdout
    o = json.loads(out)
    return (o["spec"].get("replicas", 0), o["status"].get("replicas", 0),
            o["status"].get("readyReplicas", 0))

def scrape(url, name, model):
    """从 /metrics 取一个 gauge 的所有 engine 之和；经网关时这只是被路由到的那个副本，仅作参考。"""
    try:
        text = urllib.request.urlopen(f"{url}/metrics", timeout=5).read().decode()
    except Exception:
        return float("nan")
    total = 0.0
    for line in text.splitlines():
        if line.startswith(name + "{") and f'model_name="{model}"' in line:
            total += float(line.rsplit(" ", 1)[1])
    return total

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--target", required=True); ap.add_argument("--kind", default="lws")
    ap.add_argument("--namespace", default="serve")
    ap.add_argument("--base", type=int, default=40); ap.add_argument("--peak", type=int, default=200)
    ap.add_argument("--ramp-min", type=float, default=40); ap.add_argument("--hold-min", type=float, default=20)
    args = ap.parse_args()

    stop = threading.Event(); lat = []; errs = []; lock = threading.Lock()
    def worker():
        while not stop.is_set():
            d, e = chat(args.url, args.model)
            with lock:
                (errs if e else lat).append(d)
    threads = []
    def set_concurrency(n):                      # 只增不减：爬升阶段并发单调
        while len(threads) < n:
            t = threading.Thread(target=worker, daemon=True); t.start(); threads.append(t)

    t_start = time.time(); ramp_s = args.ramp_min * 60; hold_s = args.hold_min * 60
    scale_events = {}                            # spec.replicas 增加的时刻 → readyReplicas 追上的时刻
    last_spec = None
    print(f"{'t_min':>6} {'conc':>5} {'spec':>4} {'cur':>4} {'ready':>5} {'running':>8} {'waiting':>8} {'kv%':>6} {'p50_s':>6} {'err':>4}")
    while True:
        el = time.time() - t_start
        if el > ramp_s + hold_s:
            break
        conc = args.base + int((args.peak - args.base) * min(el / ramp_s, 1.0))
        set_concurrency(conc)
        spec, cur, ready = kube_replicas(args.kind, args.target, args.namespace)
        if last_spec is not None and spec > last_spec:
            scale_events[spec] = [el, None]      # 记录扩容决策时刻
        for k, v in scale_events.items():
            if v[1] is None and ready >= k:
                v[1] = el                        # 记录就绪时刻
        last_spec = spec
        running = scrape(args.url, "vllm:num_requests_running", args.model)
        waiting = scrape(args.url, "vllm:num_requests_waiting", args.model)
        kv = scrape(args.url, "vllm:kv_cache_usage_perc", args.model)
        with lock:
            s = sorted(lat[-200:]); p50 = s[len(s) // 2] if s else float("nan"); ne = len(errs); errs.clear()
        print(f"{el/60:6.1f} {conc:5d} {spec:4d} {cur:4d} {ready:5d} {running:8.0f} {waiting:8.0f} {kv*100:6.1f} {p50:6.1f} {ne:4d}")
        time.sleep(15)
    stop.set()
    print("\nscale-out events (spec.replicas -> minutes from decision to all ready):")
    for k, (t0, t1) in sorted(scale_events.items()):
        print(f"  -> {k}: {'%.1f min' % ((t1 - t0) / 60) if t1 else 'not ready before end'}")

if __name__ == "__main__":
    main()
```

预期看到的形态（定性，取决于你的 C 与 r）：`conc` 线性上升的同时，`waiting` 在 `running` 阈值触发前应该保持 0；`spec` 跳变的那一行就是 KEDA/HPA 的决策时刻，之后 `cur` 立刻跟上（Pod 已创建）而 `ready` 要过几分钟才增加——两者之间的差就是[第四章](#四冷启动8-分钟花在哪)那张表里五段之和，脚本末尾按每次扩容打印这个差。若把 `running` 触发器去掉只留 `waiting`，会看到 `waiting` 先涨、`p50_s` 随之抬升、`spec` 才变——这是滞后指标的形状。把 cron 触发器的 `start` 设在脚本开始前 12 分钟再跑一次，`spec` 应在爬升开始前就到 6，`waiting` 全程为 0，而 `ready` 的 6 在爬升开始时已经就位。把三次的 `ready` 曲线与 `p50_s` 曲线叠在一起，就是第九章推演的实测版。

## 九、代价与边界

### 1. 每个机制要付什么

| 机制 | 解决什么 | 代价 |
|---|---|---|
| LeaderWorkerSet | 多个 Pod 作为一个副本，同起同停、名字稳定 | 一个 Pod 挂，整组重建（几分钟）<br/>group 级 gang 要配合[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)的调度器，或打开 Alpha 的 `spec.scheduling`<br/>leader 单点承载 API |
| DisaggregatedSet | prefill 与 decode 两组副本，各有生命周期 | prefill 与 decode 的比例受 KV 传输约束<br/>两组各自的 8 分钟就绪<br/>需要 RDMA（[《RDMA 进容器》](/rdma-networking-in-containers.html)） |
| 按组滚动 | 升级时容量不降 | `maxSurge` 期间多占一组卡<br/>`partition` 需要人工推进 |
| 按组 drain | 缩容、升级时流式请求写完 | 排空中的组占卡不接请求，缩容要多等几分钟<br/>宽限期按最长的请求定<br/>节点维护要先按组迁走，不能直接 `kubectl drain` |
| 权重提前就位 | 冷启动少 2–3 分钟 | 直接挂载依赖并行文件系统<br/>镜像巨大，版本管理复杂<br/>节点缓存占盘 |
| KEDA 与引擎指标 | 按引擎内部的负载扩缩 | 领先的阈值让高峰时多占副本<br/>滞后的阈值会排队<br/>缩零把冷启动暴露给用户<br/>多依赖 KEDA 和 Prometheus |

Table: 副本与扩缩容各机制的代价

### 2. 什么时候用不上

- **一个 7B 模型、一个团队、一台机器**：Deployment + Service + 一个手写的 HPA（或者不扩缩）就够了。副本是单 Pod，用不到 LWS。
- **不能接受任何排队、也没有可预测的曲线**：反应式扩缩容无解，只能按峰值常驻（并用[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)的切分把空闲容量借给别的负载），或者接受第七章算出的过配。
- **模型小到冷启动 30 秒以内**：不需要本篇大部分的复杂度，缩零是合理的；反过来，70B 以上不要缩零。
- **PD 分离**：短输入短输出（200 ISL / 200 OSL）的流量不会受益，反而多付 KV 传输和两组副本的固定成本；llm-d 的 PD 文档明确把它限定在中大模型、长输入、稀疏 MoE。

## 十、本文小结

回到核心问题：TP=4 的 70B 服务，从 2 副本扩到 6 副本，每个副本 8 分钟就绪。

- **副本**：一份完整权重加上服务它的进程组。单 Pod 用 Deployment，多 Pod 用 LeaderWorkerSet，PD 分离用两组或 DisaggregatedSet。
- **LeaderWorkerSet**：重启、滚动、扩缩都按 group。两个 Pod 各跑一条 `vllm serve`，在 leader 地址会合，不需要 Ray。容量不降要写 `maxUnavailable: 0`、`maxSurge: 1`。
- **冷启动**：调度、拉镜像、拉权重、加载到显存、预热，合计约 8 分钟；再加约 1 分钟信号延迟，从决策算起 9 分钟。前三段靠平台缩短，后两段靠引擎。
- **按组 drain**：入口先摘除，vLLM 的 `--shutdown-timeout` 大于 0 才排空，宽限期大于两者之和；worker 靠 owner 引用活到 leader 删除之后。
- **指标**：`running` 和 KV 占用领先，`waiting` 滞后，CPU 和 GPU 利用率都没用。
- **HPA 的算法**：超过阈值的 1.1 倍才动，按 ceil(总数 ÷ 阈值) 算；缩容取稳定窗口里的最大值。
- **阈值与提前量**：纯反应式要取 41（饱和点的 64%），平时 3 个、高峰 8 个副本，每天多占约 112 卡时。用定时触发提前 12 分钟抬到 6 个，`running` 抬到 56、`waiting` 取 4 做兜底，缩容慢一点，每天只多占约 13 卡时；常驻 6 个副本是 329 卡时。

**落地顺序**：

1. 压测单副本，得到饱和点 C；从历史曲线得到爬升速率 r。
2. 量出自己的就绪时间，先把镜像和权重提前放好。
3. 按第七章的式子算阈值和提前量，写进 `ScaledObject`。
4. 加上 drain 的三处配置，再打开自动缩容。
5. 跑一遍 `scale-bench.py`，对照触发时刻、就绪耗时和 `waiting`。

本篇的对象都要自己写。谁来替你生成这些对象，KServe、llm-d、Dynamo 各管到哪一步，见[《Serving 平台选型》](/choosing-a-serving-platform-kserve-llm-d-dynamo.html)。

本文涉及的源码位置：

| 内容 | 位置 |
|---|---|
| LWS 的字段与滚动更新 | `lws api/leaderworkerset/v1/leaderworkerset_types.go`<br/>`pkg/controllers/leaderworkerset_controller.go`：`planRollingUpdate`、`rollingUpdatePartitionWithFloor` |
| worker 的 owner 引用 | `lws pkg/controllers/pod_controller.go`：`setControllerReferenceWithStatefulSet` |
| DisaggregatedSet | `lws api/disaggregatedset/v1/disaggregatedset_types.go`、`disaggregatedsetrolescaler_types.go` |
| vLLM 跨机启动 | `vllm/entrypoints/cli/serve.py`：`run_headless`<br/>`vllm/v1/executor/multiproc_executor.py`：`MultiprocExecutor`<br/>`docs/deployment/frameworks/lws.md` |
| vLLM 的排空与指标 | `vllm/v1/engine/core.py`：`_handle_shutdown`<br/>`vllm/v1/metrics/loggers.py` |
| KEDA | `keda apis/keda/v1alpha1/scaledobject_types.go`：`ScaledObjectSpec`、`IsPollingIntervalRelevant`<br/>`pkg/scalers/prometheus_scaler.go`、`cron_scaler.go` |

Table: 本文涉及的源码位置

## 十一、自测

1. 405B 模型用 TP=8 × PP=2 跨两台 8 卡机器，一个副本在 K8s 里用什么对象表达？为什么 Deployment 不够？70B TP=4 的单节点副本呢？

   <details markdown="1"><summary>答案</summary>

   LeaderWorkerSet：一个 group = 1 个 leader Pod + 1 个 worker Pod，`size: 2`，注入 `LWS_LEADER_ADDRESS` / `LWS_GROUP_SIZE` / `LWS_WORKER_INDEX`，`RecreateGroupOnPodRestart` 让一个 Pod 挂了整组重建；两个 Pod 各跑一条 `vllm serve`，worker 加 `--headless`，在 leader 地址上会合成一个引擎，不需要 Ray。Deployment 的副本是单 Pod、互不相知，表达不了“2 个 Pod 是一个副本”。70B TP=4 是一个 Pod 占 4 张卡，Pod 数为 1，用 Deployment 就够（写成 `size: 1` 的 LWS 也可以）。

   </details>

2. 为什么 GPU 利用率不能做推理扩缩容的指标？引擎的哪些指标是领先的、哪个是滞后的？

   <details markdown="1"><summary>答案</summary>

   `DCGM_FI_DEV_GPU_UTIL_RATIO` 只表示有 kernel 在跑，一个请求就能让它到 1，与容量无关。领先的是 `vllm:num_requests_running` 与 `vllm:kv_cache_usage_perc`，随负载线性上升，可以在饱和前触发；`vllm:num_requests_waiting` 只在副本已经满了之后才非零，是滞后指标，只做兜底。

   </details>

3. 3 个副本，`running` 阈值 41，某次同步时总数是 134。HPA 会扩吗？总数变成 170 呢，扩到几个？

   <details markdown="1"><summary>答案</summary>

   134 ÷（3 × 41）= 1.09，在 10% 容忍度内，不扩。170 ÷ 123 = 1.38，超出容忍度，ceil(170 ÷ 41) = 5，扩到 5 个。

   </details>

4. 就绪 8 分钟的副本，纯反应式的 running 阈值为什么只能取到饱和点的 64% 左右？这个阈值的代价是什么，缩容侧怎么配？

   <details markdown="1"><summary>答案</summary>

   从决策到新副本就绪要 9 分钟（信号 1 分钟 + 就绪 8 分钟），这期间并发再涨 6.25 × 9 ≈ 56。平时 2 个副本做不到：容量 128，要在 D ≤ 72 时就触发，可平时的 D 就是 100。平时 3 个副本时，HPA 在 D > 3.3τ 才触发（含 10% 容忍度），192 − 3.3τ ≥ 56 → τ ≤ 41，约饱和点 64 的 64%，而 ceil(100 / 41) = 3 正好自洽。代价是这份余量在稳态也留着：平时 3 个副本而不是 2 个，高峰停在 8 个而不是 6 个，按占卡口径每天多约 112 卡时。缩容侧用 15 分钟稳定窗口加每 5 分钟缩 1 个，因为缩错一次要再等 8 分钟。

   </details>

5. 4 个副本同时扩出来，权重 140 GB。用「每次下载」和「节点缓存」，各要从源上拉多少？冷启动各是多久？

   <details markdown="1"><summary>答案</summary>

   每次下载：每个副本各拉一遍，共 560 GB，按对象存储 1 GB/s 每个副本要 2–3 分钟，整个冷启动约 8 分钟（镜像未缓存）。节点缓存：权重提前拉好，扩容时拉 0；镜像也预拉的话，只剩加载到显存和预热，约 4 分钟。

   </details>

6. `vllm-405b` 从 2 个 group 缩到 1 个，group 1 上有一条还要写 90 秒的流式请求。只用第三章第 3 节的 YAML（没有 `preStop`、没有 `--shutdown-timeout`、宽限期默认 30 秒），这条请求会怎样？要它写完，最少改哪几处？worker `vllm-405b-1-1` 会不会先被删？

   <details markdown="1"><summary>答案</summary>

   leader 一收到 SIGTERM，vLLM 按 `--shutdown-timeout 0` 直接中止所有在途请求，这条流立刻断掉，30 秒的宽限期也用不上。要它写完：leader 加 `--shutdown-timeout`（大于 90 秒）、`terminationGracePeriodSeconds` 大于 `preStop` 加 drain 的时间，再加一个几秒的 `preStop` sleep，让 EndpointSlice 和 EPP 先摘掉这个 leader。worker 不会先被删：worker StatefulSet 的 owner 是 leader Pod，leader 的 Pod 对象删掉之前，垃圾回收器不回收它。

   </details>

7. LWS `replicas: 2`，用默认的 `maxUnavailable: 1`、`maxSurge: 0` 换镜像，每个 group 就绪要 8 分钟。升级期间容量是多少？怎样改才不降，要多准备什么？

   <details markdown="1"><summary>答案</summary>

   先换 group 1，再换 group 0，中间一直只有 1 个 group 能接请求，容量减半，持续 16 分钟以上。改成 `maxUnavailable: 0`、`maxSurge: 1`：先多起一个新 group，就绪后再逐个替换。要多准备一组卡（本例 16 张）；用了 `ExclusiveTopology` 还要多一个空机柜。

   </details>

[^q0]: **指标**：不选 CPU（与负载几乎解耦）和 GPU 利用率（一个请求就能到 100%，不代表满载）。可预测的日高峰用定时（KEDA cron scaler）做主；意外流量用领先指标 `vllm:num_requests_running`（长上下文流量再挂 `vllm:kv_cache_usage_perc`）；`vllm:num_requests_waiting` 只在副本满了之后才非零，是滞后指标，只做兜底。这些指标经 Prometheus 由 KEDA 生成的 HPA 驱动副本对象的 `/scale`：70B TP=4 是单 Pod 4 卡，用 Deployment 或 `size: 1` 的 LeaderWorkerSet（[第二章](#二一个副本是什么)、[第六章](#六指标与-hpa-的算法)）。**阈值**：从提前量倒推——决策到就绪共 9 分钟，这期间并发涨约 56，平时 2 个副本做不到不排队；平时 3 个副本、计入 HPA 10% 容忍度时，纯反应式的 running 阈值只能取每副本 41（饱和点 64 的 64%），代价是高峰过配到 8 个；有 cron 时把 running 抬到 56（约 0.9 倍饱和点），waiting 取 4。**提前多久**：cron 在高峰前 12 分钟（信号 1 分钟 + 就绪 8 分钟 + 余量）把副本从 2 抬到 6；再把 8 分钟本身压短：镜像预拉，权重直接挂载、打进镜像或提前拉到节点本地盘（[第四章](#四冷启动8-分钟花在哪)）。**不浪费 16 张卡**：高峰过后用 15 分钟稳定窗口、每 5 分钟缩 1 个回到 2 副本，全部额外开销每天约 13 卡时，对比纯反应式的 112 卡时与常驻 6 副本的 329 卡时。详见[第七章](#七核心问题的数值推演)、[第八章](#八写成配置再压测)。
