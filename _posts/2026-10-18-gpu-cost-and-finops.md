---
layout: post
series: model-release-and-operations
title: "模型上线与运维（04）：GPU 成本与 FinOps——账单怎样分，下个月改什么"
subtitle: "GPU Cost and FinOps: Allocating the Bill and Acting on It"
tags: [Kubernetes, GPU, FinOps, OpenCost, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-10-18 19:00:00
---

> **更新 @2026-12-31**：本文基于 OpenCost v1.122.0、DCGM Exporter 4.10.0、vLLM v0.35.0、Kueue v0.21.2、llm-d-router v1.1.0，它们比文章日期新。

[《GPU 利用率》](/gpu-utilization-where-did-fifty-points-go.html)把一个 64 卡集群上「分配了但没算」的 50 个点拆成了七项。财务看完还是同一个问题：上个月 115,200 美元，该谁付？

平台组把账单发到群里，没有一个团队认领。训练团队说自己只用了一半的卡；推理团队说卡是给峰值留的；开发环境不属于任何人；还有 15% 的卡根本没分给谁。模型的负责人问的又是另一件事：我们自己跑，比调 API 便宜吗？

利用率回答的是「算得满不满」，这里要的是「多少钱、谁付、怎样变少」。本篇要回答的核心问题：

> **64 张卡一个月 115,200 美元，怎样分到每个团队、每个模型、每个租户头上？[^q0] 账单出来之后，下个月改哪几个参数、该预留多少张卡？[^q1]**

版本锚点：OpenCost v1.122.0；指标来自 DCGM Exporter 4.10.0、vLLM v0.35.0、Kueue v0.21.2、llm-d-router v1.1.0。单价、吞吐和各团队的构成全部是标注为假设的算例，不是任何供应商的报价或实测。

下面反复用到三个数：分配率 A = 85%，已分配卡的使用率 U = 41%，有效利用率 E ≈ A × U = 35%，定义见[《GPU 利用率》](/gpu-utilization-where-did-fifty-points-go.html#三三个数分配率使用率有效利用率)。

## 一、总览

先定一条规则：一张卡的钱按什么算给谁。训练到团队就结束了；推理还要多走一步，因为一个模型被很多租户共用，得先换算成每百万 token 的成本，再按 token 分下去。账单上看不见的钱另外算。算清楚之后才有得改：每个异常的数对应一个参数，长期的曲线对应该买多少卡。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先把钱算到人，再用账单决定改什么、买多少
flowchart TB
    subgraph GC["钱算到谁头上（第二至五章）"]
        direction TB
        C2["<b>卡时到团队（第二章）</b><br/>• 按分配计费：分给你就算你的<br/>• Pod → 团队、队列、模型<br/>• 64 卡一个月的账单"]
        C3["<b>模型到租户（第三章）</b><br/>• 每百万 token 多少钱<br/>• 按 token 再分一次，输入怎样折算<br/>• 和 API 报价比"]
        C4["<b>账单上看不见的钱（第四章）</b><br/>• 闲置、排队、冷启动"]
        C5["<b>用什么算（第五章）</b><br/>• OpenCost 能算到哪<br/>• 缺的三样由 allocate.py 补"]
        C2 -->|"推理的卡是大家共用的，还要再分"| C3
        C3 --> C4
        C4 --> C5
    end
    subgraph GA["拿账单做决定（第六、七章）"]
        direction TB
        C6["<b>改哪个参数（第六章）</b><br/>• 每个异常的数对应一个动作<br/>• 每月一圈，月末看三个数变没变"]
        C7["<b>预留多少张卡（第七章）</b><br/>• 从 SLO 反推副本数<br/>• 负载历时曲线和按需的差价<br/>• 训练与推理错峰"]
        C6 -->|"参数改到位了，才看得出真实需要"| C7
    end
    C8["<b>代价与边界（第八章）</b><br/>• 单价是约定，不是测量<br/>• 按分配计费会误伤谁"]
    C5 -->|"账有了"| C6
    C7 --> C8
    classDef cost fill:#fff3e0,stroke:#ef6c00;
    classDef act fill:#e8f5e9,stroke:#2e7d32;
    classDef wrap fill:#f5f5f5,stroke:#616161;
    class C2,C3,C4,C5 cost;
    class C6,C7 act;
    class C8 wrap;
```

**说明**：

- **卡时到团队**：按分配计费，不按使用率计费，闲置才会有主；归属靠 Pod 的 label（[第二章](#二一张卡的钱算给谁)）。
- **模型到租户**：租户没有卡时，只有 token 数，要先换算成每百万 token 的成本（[第三章](#三推理从卡时到每个租户)）。
- **账单上看不见的钱**：闲置、排队、冷启动各怎样量（[第四章](#四账单上看不见的三种成本)）。
- **用什么算**：OpenCost 给出卡时、闲置和每个模型的 token 成本；使用率、队列、租户要自己补（[第五章](#五用什么算opencost-与-allocatepy)）。
- **改哪个参数**：成本数据回到配额、切分、扩缩容（[第六章](#六账单出来之后改哪个参数)）。
- **预留多少张卡**：从 SLO 算副本，从历史曲线算预留（[第七章](#七预留多少张卡)）。
- **代价与边界**（[第八章](#八代价与边界)）。

本文的章节安排：

| 章 | 主题 |
|---|---|
| 二 | 按分配还是按使用计费<br/>五个分摊维度与分摊链路<br/>64 卡一个月的账单 |
| 三 | 每百万 token 的公式与例子<br/>按 token 分到租户，输入怎样折算<br/>量化、PD 分离、批大小<br/>与 API 报价的打平点 |
| 四 | 闲置、排队、冷启动 |
| 五 | OpenCost 的卡时与闲置、推理成本<br/>怎样让它取到使用率、它不做什么<br/>`allocate.py` |
| 六 | 观察 → 动作对照表<br/>一个月的闭环 |
| 七 | 从 SLO 到卡数<br/>预留与按需的分界<br/>训练与推理错峰 |
| 八 | 单价、口径与误伤 |
| 九、十 | 小结与自测 |

Table: 本文的章节安排

## 二、一张卡的钱算给谁

### 1. 按分配计费，不按使用计费

$$
\text{GPU 成本} = \sum_{\text{卡},\ \text{时间}} \text{单价}(\text{卡型},\ \text{计费方式}) \times \text{分配时长}
$$

分配时长按 Pod 的 `requests` 与生命周期算，不按使用率算——**一张卡分给了你就是你的成本，不管你算了没算**。只有这样，闲置才会出现在某个团队的账上，才有人去处理它；按使用率计费，闲置就成了没人负责的公共成本。使用率作为第二列展示（"你花了 1000 GPU 小时，平均 SM_UTIL_RATIO 30%"），用来施加压力，不用来定价。

单价分几层：

- **整卡**按卡型（H100 / A100 / L4）每小时一个价。
- **MIG 实例**按 profile 折算，`1g.10gb` 大约是整卡的 1/7，是否严格按比例由平台决定。
- **HAMi** 的显存、算力份额按比例。
- **CPU、内存、本地盘**要么摊进 GPU 单价，要么单列。
- **同一种卡可以有几个价**：按需、预留、竞价、自建折旧。

### 2. 归到谁：五个维度

成本要能按团队、项目、模型、环境切分，维度来自 K8s 对象：

| 维度 | 来源 | 说明 |
|---|---|---|
| namespace | Pod 所在的 namespace | 最粗但最可靠；很多平台一个团队一个 namespace |
| Pod label | `team` / `project` / `cost-center` 一类的 label | 要进 DCGM Exporter 的 `pod_labels.allow` 与 `kube_pod_labels` |
| 队列 | `kueue.x-k8s.io/queue-name` label；Volcano 的 queue | 训练侧的天然维度；配额与账单用同一个键 |
| 模型 | vLLM 的 `model_name`；InferencePool 名 | 推理侧的天然维度；同一模型多版本时加 `target_model_name` |
| 租户 | EPP 的 `fairness_id` | 请求层；只有 token 数，没有 GPU 小时——要靠[第三章](#三推理从卡时到每个租户)换算 |

Table: 成本分摊的维度

训练只走一步：Pod 的卡时按 label 归到团队或队列。推理要走两步：副本的卡时先归到模型，再按各租户的 token 占比分到租户。下图实线是钱的归属，虚线是两种可选的「摊回去」：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 270}}}%%
%% 图：GPU 成本的分摊链路：资产成本分成已分配与未分配，已分配按 Pod label 归到团队或模型，模型再按 token 占比二次分摊到租户
flowchart TB
    ASSET["<b>资产成本</b><br/>• 全部 GPU 小时 × 单价<br/>• 64 卡 × 720 h<br/>• 按卡型 / MIG profile 取价"]
    ASSET --> ALLOC["<b>已分配：带 pod 标签</b><br/>• 按 UUID + pod 积分<br/>• 得到每段分配的 GPU 小时"]
    ASSET --> UNALLOC["<b>未分配：pod 标签为空</b><br/>• 1 − A<br/>• 碎片、坏节点、配额过紧"]
    UNALLOC --> IDLE["<b>平台闲置成本</b><br/>• OpenCost 的 gpuIdleCost<br/>• 可用 shareIdle 摊给各团队"]
    ALLOC --> TRAINPOD["<b>训练 Pod</b><br/>• label: team<br/>• label: kueue queue-name"]
    ALLOC --> SERVEPOD["<b>推理副本 Pod</b><br/>• label: app<br/>• label: model_name"]
    ALLOC --> SHAREDPOD["<b>平台自身的 GPU Pod</b><br/>• 不一定有"]
    TRAINPOD --> TEAM["<b>团队 / 队列账单</b><br/>• 按分配计费<br/>• 闲置 (1 − U) 只作展示列"]
    SERVEPOD --> MODEL["<b>模型账单</b><br/>• 由 GPU 小时算出<br/>• 每百万 token 成本（第三章）"]
    MODEL -->|"按 fairness_id 的<br/>token 占比二次分摊<br/>数据：EPP 或网关日志"| TENANT["<b>租户账单</b><br/>• 只有 token 数<br/>• 没有 GPU 小时"]
    SHAREDPOD --> SHARED["<b>共享成本 SharedCost</b><br/>• 按各团队 GPU 小时比例摊<br/>• 或者单列"]
    SHARED -.-> TEAM
    IDLE -.-> TEAM
    classDef money fill:#fff4e0,stroke:#c98a1a;
    classDef idle fill:#f3f3f3,stroke:#888,stroke-dasharray:4 2;
    class TEAM,MODEL,TENANT money;
    class UNALLOC,IDLE,SHARED idle;
```

没有直接归属的两种钱要定一个规则：

- **没分配出去的卡**：摊回各团队，或者作为平台成本单列。OpenCost 里对应 `shareIdle` 开还是不开。
- **平台自己占的资源**（采集、网关）：按各团队卡时的比例摊，或者单列。

### 3. 一个月的账单

把规则用到这个集群上。**全部数字为假设**：每卡每小时 2.5 美元，一个月 720 小时，A = 85%，E = 35%，四个团队的构成是编出来凑这两个数的：

| 归属 | 分配 GPU 小时 | 账单（按分配） | U（SM_UTIL_RATIO） | 忙的 GPU 小时 | 闲置成本（展示列，不计费） | 闲置主要去向 |
|---|---|---|---|---|---|---|
| team-a（训练） | 20,000 | $50,000 | 55% | 11,000 | $22,500 | 通信 / 数据等待、checkpoint 停顿、排队占位、测量上限 |
| serving（推理） | 12,000 | $30,000 | 30% | 3,600 | $21,000 | 低峰空转、扩容冷启动、decode 的测量上限 |
| dev（开发 / notebook） | 5,000 | $12,500 | 4% | 200 | $12,000 | 长期占用 |
| research-b（训练） | 2,168 | $5,420 | 60% | 1,301 | $2,168 | 通信等待 |
| **已分配合计** | 39,168（A = 85%） | $97,920 | 41% | 16,101 | $57,668（≈ 50 个点） | A − E |
| 未分配（碎片 · 坏节点 · 配额过紧） | 6,912（1 − A = 15%） | $17,280 | — | — | $17,280（15 个点） | 1 − A；OpenCost 的 gpuIdleCost |
| **集群合计** | 46,080（64 × 720 h） | $115,200 | E = 35% | 16,101 | $74,948（65 个点） | |

Table: 64 卡集群一个月的分配账单与闲置成本

**说明**：

1. 账单一列的合计是 97,920 而不是 115,200：未分配的 17,280 美元没有主，要么按 `shareIdle` 摊回各团队，要么作为平台成本单列——两种做法都会让某个人对这 15 个点负责。
2. 闲置成本一列合计 74,948 美元，是全部账单的 65%，正是 `1 − E`；其中 dev 的 12,000 美元几乎全是闲置。
3. serving 一行还能往下算：12,000 GPU 小时是 3,000 个 TP=4 副本小时，若副本平均负载为满载的 40%（下一章的 $$L$$），输出约 8,640 M token，每百万 token 3.47 美元，下一章会算到它。

账单里的每一行由两组时序积分而来：

![allocate.py 的输入记录与账单行的对应](/img/in-post/gpu-cost-and-finops-allocate-records.svg)

**说明**：

- ① 和 ② 是两组时序，键都是 `(UUID, namespace, pod)`（MIG 实例再加 `GPU_I_ID`）：一张卡先后给两个 Pod 时是两条时序，各算各的那一段。① 的值是 1 或 0，积分得分配 GPU 小时；② 的值是 `SM_UTIL_RATIO`，积分得忙的 GPU 小时。
- 团队、队列这些归属维度是 ① 上的标签（`team`、`kueue_x_k8s_io_queue_name`），按标签求和就得到表里的一行；Pod 上没有这个 label，这段卡时就进 `unlabeled`。
- ③ 的单价按 ① 的 `modelName` 取，带 `GPU_I_PROFILE` 的 MIG 实例按 profile 取；账单 = 分配 GPU 小时 × 单价，与 ② 无关。
- ④ 是集群全部卡的卡时，减去已分配合计就是没有主的那 6,912 卡时。

## 三、推理：从卡时到每个租户

serving 那一行的 30,000 美元还要往下分。租户没有卡时，只有 token 数，所以先算每百万 token 多少钱。

### 1. 每百万 token 的成本

$$
C_{1M} = \frac{P_{\text{GPU}} \times N_{\text{GPU}}}{T \times 3600 \times L} \times 10^{6}
$$

$$P_{\text{GPU}}$$ 是每卡每小时单价，$$N_{\text{GPU}}$$ 是一个副本的卡数，$$T$$ 是该副本满载时的输出吞吐（token/s），$$L$$ 是实际负载相对满载的比例（不是 `SM_UTIL_RATIO`，所以不用 U 表示）。三个因子分别由采购（价）、引擎（吞吐）、平台（利用率）决定——**平台能动的只有 $$L$$**，而它常常是三个里最差的。

例子（数字为假设）：H100 每卡每小时 2.5 美元，TP=4 的 70B 服务一个副本 10 美元/小时；满载输出吞吐 2,000 token/s（假设值，随模型、量化、批大小变化很大）；则满载时 $$C_{1M} = 10 / (2000 \times 3600) \times 10^6 \approx 1.39$$ 美元。$$L = 40\%$$（按峰值常驻、平均负载四成）时 $$C_{1M} \approx 3.47$$ 美元。**同一套硬件、同一个引擎，负载从 100% 掉到 40%，每百万 token 贵 2.5 倍**。输入 token 通常另计一个更低的价（prefill 吞吐远高于 decode），公式同构。

### 2. 按 token 再分一次到租户

模型的成本有了，按各租户用掉的 token 分。只数输出，还是连输入一起算？同一笔 30,000 美元，结果差得很远：

![同一笔模型成本，按两种权重分到三个租户](/img/in-post/gpu-cost-and-finops-tenant-split.svg)

**说明**：

- **只按输出分**，租户 Z 只付 2,917 美元，因为它几乎不输出；可它发来的 600 亿输入 token 一样要占 prefill 的算力。
- **输入按 0.1 折算之后**，Z 要付 12,482 美元，是原来的四倍多，X 和 Y 相应变少。
- **0.1 从哪来**：看 prefill 和 decode 各花了多少 GPU 时间。用 `vllm:request_prefill_time_seconds_sum` 与 `vllm:request_decode_time_seconds_sum` 之比，把模型成本拆成输入和输出两份，再各除以 token 数，两个单价之比就是它。
- **命中缓存的输入更便宜**，要再给一个更低的权重，数据来自 `llm_d_epp_request_cached_tokens`。

数据源是网关侧按 `fairness_id` 记的 token 数，和引擎侧对得上才能用（[《GPU 利用率》](/gpu-utilization-where-did-fifty-points-go.html#8-请求层epp-与网关)）。

### 3. 三个杠杆：量化、PD 分离、批大小

- **量化**：FP8 / INT8 权重让同一张卡的权重占用减半、KV cache 空间增加、decode 的带宽需求下降，$$T$$ 上升（幅度以引擎实测为准，通常在 1.3–2 倍之间）；代价是一次精度评测和一次灰度（[《评测与发布》](/model-evaluation-and-release.html)）。$$C_{1M}$$ 按 $$T$$ 的倍数下降。
- **PD 分离**：prefill 与 decode 放在不同的 Pod 组（[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)的 `DisaggregatedSet` 形态），各自按自己的饱和点扩缩。它不一定降低单副本的 $$T$$，但**把 goodput 提上去**——decode 不再被突发的长 prefill 打断，TPOT 稳定，同样的卡数能承诺更严的 SLO；也让两侧可以用不同的卡型（prefill 用算力强的、decode 用带宽大的），改变 $$P_{\text{GPU}}$$ 的构成。
- **批大小**：并发上限（vLLM 的 `--max-num-seqs`、`--max-num-batched-tokens`，以 v0.35.0 文档为准）越大 $$T$$ 越高，但 TPOT 随之上升；在 SLO 内取最大批，就是饱和点。`vllm:iteration_tokens_total` 直方图显示实际每步的 token 数，与配置的上限比就知道批有没有填满——填不满是负载不够（$$L$$ 的问题），不是引擎的问题。

### 4. 和 API 报价比，什么时候打平

两边的数口径不同，只能比**量级**：

- API 报价里有毛利，也有很多租户凑出来的高利用率、自研 kernel 与专用硬件，还有免费额度与阶梯价；
- 自建的数字里没有人力、机房和网络出口。

一个粗略的判断办法：实际负载是 $$L$$ 时，自建的成本是满载时的 $$1/L$$ 倍，所以满载时的 $$C_{1M}$$ 要低到 API 报价的 $$L$$ 倍以下才打平。

用前面的例子：满载 1.39 美元，$$L$$ = 40%，API 报价高于 3.47 美元自建才便宜；把 $$L$$ 提到 70%，打平点降到 1.98 美元。这还没有算人力和机房。达不到这个差距，自建的理由要从数据合规、延迟、定制模型里找，不是成本。这个对比每季度做一次——API 价格在降，硬件价格也在降，结论会变。

## 四、账单上看不见的三种成本

这三种钱不会单列，要自己算：

- **闲置成本**：`Σ 单价 × 分配时长 × (1 − SM_UTIL_RATIO)`，按团队算。它就是 `A − E` 那 50 个点换成的钱，每一项去了哪见[《GPU 利用率》](/gpu-utilization-where-did-fifty-points-go.html#六回答核心问题50-个点去了哪里)。
- **排队成本**：任务等资源的时间不占 GPU，但占人的时间与项目进度。度量是排队的卡数对时间积分，用 `kueue_cluster_queue_resource_pending`；`kueue_admission_wait_time_seconds` 不带每个任务的卡数，只能看等了多久，算不出卡时。它与闲置成本是同一枚硬币的两面：闲置在 A 团队的卡，就是 B 团队在排的队。两者同时高，说明配额（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）切得不对或 cohort 借用没开。
- **冷启动成本**：推理副本从调度到就绪的时间里卡已分配但没服务；训练任务启动期同理。`(就绪时间 − 调度时间) × 卡数 × 单价 × 次数`。缩容到零省的是常驻成本，付的是每次冷启动——两者的比值决定该不该缩零（[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)）。

冷启动那一条用数字比一下。一个 TP=4 的副本每小时 10 美元，每次冷启动 8 分钟，花 1.33 美元。夜间 8 小时没有请求时缩到零，省 80 美元，早上付一次冷启动，很划算；要是夜里每 10 分钟就来一个请求，副本几乎一直在启动，既没省下钱，每个用户还要等 8 分钟。

## 五、用什么算：OpenCost 与 allocate.py

### 1. OpenCost 怎样算卡时和闲置

OpenCost 是 CNCF 的 Kubernetes 成本工具。它给每段分配记下 `GPUHours`、`GPUCost`、`GPUCostIdle` 等字段（`core/pkg/opencost/allocation.go` 的 `Allocation`），算法在 `pkg/costmodel/allocation_helpers.go`：

| 算什么 | 怎样算 | 数据从哪来 |
|---|---|---|
| 卡时 | 请求的卡数 × 小时，按分配不按使用 | `kube_pod_container_resource_requests{resource="nvidia_com_gpu"}`，或它自己导出的 `container_gpu_allocation` |
| 钱 | 卡时 × 每卡每小时单价 | `node_gpu_hourly_cost`，来自云厂商的定价 API 或 `configs/*.json` 的自定义价；`default.json` 里 `"GPU": "0.95"`，竞价卡是另一个键 `SpotGPU` |
| 使用率 | 按容器取平均与最大值 | DCGM 的 `GR_ENGINE` 字段，按旧名查，见[第 3 节](#3-让-opencost-取到使用率) |
| 闲置 | 节点上 GPU 的总成本 − 分配出去的 | 就是 1 − A 那一块；分配了但没算的不在它的闲置里 |
| 共享的卡 | 标记 `IsGPUShared` | `nvidia.com/gpu.shared` 资源名与节点的 `nvidia.com/gpu.count` 标签 |

Table: OpenCost 怎样算 GPU 成本

用 `/allocation/compute` 查询，参数有 `window`、`aggregate`（`namespace`、`label:team` 这样的形式）、`includeIdle`、`shareIdle`、`idleByNode`。使用率靠 `namespace` / `pod` 对到分配，所以依赖 DCGM Exporter 的 Pod 映射；`pod_uid` 不开也能对上。

### 2. OpenCost 的推理成本：每个模型每百万 token

设 `INFERENCE_COST_ENABLED=true`（默认关闭）之后，OpenCost 会按模型算第三章的那个数。它读 vLLM 的 token 计数和 prefill、decode 耗时，把 Pod 的 `llm-d.ai/model` 标签和 vLLM 的 `model_name` 对上，两边的值必须相同。标签名可以用 `INFERENCE_MODEL_LABEL` 换。

结果导出成 `llm_cost_per_million_tokens`，有两种口径：

| `cost_basis` | 算进去什么 | 用在哪 |
|---|---|---|
| `allocation` | 分配的卡 + 分摊的闲置 + 分摊的共享组件（EPP、网关） | 和账单对得上，用来分账 |
| `usage` | 只算实际用掉的 | 和账单对不上，用来比较负载本身的效率 |

Table: OpenCost 推理成本的两种口径

**输入和输出怎样拆**，看指标的 `allocation_method` 标签：

- `compute_time`：按 vLLM 的 prefill 与 decode 耗时之比拆，就是第三章求折算比例的办法。
- `multiplier`：拿不到耗时时，按输出是输入的 2.5 倍拆。看到这个值，说明耗时指标没采到。
- `prefix_caching_off`：同样按耗时拆，并且引擎关了前缀缓存。

另有 `llm_cache_savings_fraction`，是输入 token 里命中缓存的比例。

**只要每个模型的 token 成本，开这个功能就够了。**它不读 EPP 的 `fairness_id`，分不到租户。

### 3. 让 OpenCost 取到使用率

OpenCost v1.122.0 按旧名字查 DCGM：使用率查 `DCGM_FI_PROF_GR_ENGINE_ACTIVE`，设备信息查 `DCGM_FI_DEV_DEC_UTIL`。exporter 用默认字段表时两个都没有，`GPUUsageAverage` 就没有值，也不报错。补上有两种办法，差别在谁管字段表：

| 办法 | 怎么做 | 对哪种数据源有效 |
|---|---|---|
| 在 exporter 的字段表里写旧名 | 把 `GR_ENGINE` 那一行的名字写成 `DCGM_FI_PROF_GR_ENGINE_ACTIVE`，并加一行 `DCGM_FI_DEV_DEC_UTIL` | Prometheus 与内置 collector 都有效 |
| 在 Prometheus 里用记录规则起别名 | `record: DCGM_FI_PROF_GR_ENGINE_ACTIVE`，`expr: DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO`；`DCGM_FI_DEV_DEC_UTIL` 同理，表达式再乘 100 | 只对 Prometheus 有效，内置 collector 直接抓 exporter，看不到记录规则 |

Table: 让 OpenCost 取到 GPU 使用率的两种办法

**说明**：

- 能改字段表就用第一种，[《GPU 利用率》](/gpu-utilization-where-did-fifty-points-go.html#1-dcgm-exporter-的-values)的 `dcgm-values.yaml` 就是这样写的。`GR_ENGINE` 的新旧两名是同一个字段编号，只能写其中一个；`DEC_UTIL` 是两个编号，新旧可以都留。
- 写了旧名，自己的看板和规则也要按旧名查这一个指标。它的取值没有变，仍是 0–1。
- 字段表归别的团队管、改不动时用第二种。ServiceMonitor 的 `metricRelabelings` 不行：它只能改名，不能多复制一份，改完按新名查的看板就断了。

### 4. OpenCost 不做什么

- **使用率是另一个字段**：它用 `GR_ENGINE_UTIL_RATIO`，和本系列的 `SM_UTIL_RATIO` 数值不同，对账时要说清看的是哪个。
- **MIG 要自己算**：`nvidia_com_mig_*` 这类资源名不会被它的查询匹配到，要么改资源名，要么自己算。
- **没有队列维度**：它不认识 Kueue。
- **没有租户**：token 成本只到模型。

### 5. `allocate.py`：补上使用率、队列和租户

**`cost/allocate.py`**——从 Prometheus 拉一个时间窗内按 label 的分配时序与 token 计数，配一张单价表，输出每团队的 GPU 小时、成本、闲置比例，以及每模型 / 每租户的每百万 token 成本。它做的是 OpenCost 分配模型的一个子集（按分配计费、按 label 聚合），加上 OpenCost 没有的三样：`SM_UTIL_RATIO` 作为使用率、队列维度、按租户的二次分摊。

{% raw %}
```python title="cost/allocate.py：按 label 分摊 GPU 成本"
#!/usr/bin/env python3
"""mini-platform/cost/allocate.py —— 按 label 分摊 GPU 成本，并算每百万 token 成本。

用法：
  python3 allocate.py --prom http://prometheus:9090 --start 2026-09-01T00:00:00Z --end 2026-09-08T00:00:00Z \
      --team-label team --prices prices.json [--tenant-metric llm_d_epp_request_output_tokens_sum]

prices.json（单价是假设值，不是报价）：
  {"default": 2.5, "NVIDIA H100 80GB HBM3": 2.5, "NVIDIA A100-SXM4-80GB": 1.4,
   "mig": {"1g.10gb": 0.36, "3g.40gb": 1.07}}
数据源：DCGM Exporter（Pod 映射与 pod label 已开）、vLLM /metrics、EPP /metrics，均已被 Prometheus 抓取。
"""
import argparse
import json
import sys
import urllib.parse
import urllib.request
from collections import defaultdict

def query_range(prom, expr, start, end, step):
    q = urllib.parse.urlencode({"query": expr, "start": start, "end": end, "step": step})
    with urllib.request.urlopen(f"{prom}/api/v1/query_range?{q}", timeout=120) as resp:
        body = json.load(resp)
    if body.get("status") != "success":
        raise RuntimeError(f"prometheus error for {expr!r}: {body}")
    return body["data"]["result"]

def integrate(values, step_s):
    """把 (ts, value) 采样序列按 step 积分成 '值 × 小时'。缺失的采样点视为 0。"""
    total = 0.0
    for _, v in values:
        try:
            total += float(v) * step_s / 3600.0
        except ValueError:  # NaN
            pass
    return total

def series_key(labels):
    return tuple(labels.get(k, "") for k in ("UUID", "GPU_I_ID", "namespace", "pod"))

def workload(labels):
    """namespace/工作负载名：LWS 的 Pod 取它的名字 label，其余去掉 Pod 名末段的后缀"""
    name = labels.get("leaderworkerset_sigs_k8s_io_name") or labels.get("pod", "").rsplit("-", 1)[0]
    return labels.get("namespace", "") + "/" + name

def price_for(series_labels, prices):
    profile = series_labels.get("GPU_I_PROFILE", "")
    if profile:
        return prices.get("mig", {}).get(profile, prices["default"] / 7.0)
    return prices.get(series_labels.get("modelName", ""), prices["default"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prom", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--step", default="5m")
    ap.add_argument("--team-label", default="team")
    ap.add_argument("--prices", required=True)
    ap.add_argument("--tenant-metric", default="llm_d_epp_request_output_tokens_sum",
                    help="EPP 侧按租户的输出 token 累计（histogram 的 _sum）；为空则跳过按租户分摊")
    a = ap.parse_args()
    step_s = int(a.step.rstrip("m")) * 60 if a.step.endswith("m") else int(a.step.rstrip("s"))
    prices = json.load(open(a.prices))
    tl = a.team_label

    # 1. 每张已分配的卡：是否分配（1/0）、SM_UTIL_RATIO、归属。按 UUID + pod 保留一条时序，
    #    这样一张卡先后给两个 Pod 时各自只算自己那段。FB_USED_BYTES 是实例级字段，MIG 实例各有一条；
    #    MIG 实例共用物理卡的 UUID，所以键里要带 GPU_I_ID。
    alloc = query_range(
        a.prom,
        f'max by (UUID, GPU_I_ID, GPU_I_PROFILE, modelName, namespace, pod, {tl}, '
        f'kueue_x_k8s_io_queue_name, leaderworkerset_sigs_k8s_io_name) '
        f'(DCGM_FI_DEV_FB_USED_BYTES{{pod!=""}} >= bool 0)',
        a.start, a.end, a.step)
    active = query_range(
        a.prom,
        f'avg by (UUID, GPU_I_ID, namespace, pod) (DCGM_FI_PROF_SM_UTIL_RATIO{{pod!=""}})',
        a.start, a.end, a.step)
    active_by_key = {series_key(s["metric"]): s["values"] for s in active}
    total_gpus = query_range(a.prom, "count(DCGM_FI_DEV_FB_USED_BYTES)", a.start, a.end, a.step)
    cluster_gpu_hours = integrate(total_gpus[0]["values"], step_s) if total_gpus else 0.0

    team = defaultdict(lambda: {"gpu_hours": 0.0, "cost": 0.0, "busy_gpu_hours": 0.0})
    queue = defaultdict(lambda: {"gpu_hours": 0.0, "cost": 0.0})
    workload_cost = defaultdict(float)  # 同一个 Deployment / LWS 的 Pod 归成一个工作负载，下一步再对到模型
    workload_of = {}  # (namespace, pod) → 工作负载；LWS 的 label 只在 DCGM 样本上有，vLLM 的样本靠它对过来
    for s in alloc:
        m = s["metric"]
        hours = integrate(s["values"], step_s)
        if hours == 0:
            continue
        cost = hours * price_for(m, prices)
        busy = integrate(active_by_key.get(series_key(m), []), step_s)  # Σ SM_UTIL_RATIO × Δt：'忙的 GPU 小时'
        t = m.get(tl, "unlabeled")
        team[t]["gpu_hours"] += hours
        team[t]["cost"] += cost
        team[t]["busy_gpu_hours"] += min(busy, hours)
        q = m.get("kueue_x_k8s_io_queue_name")
        if q:
            queue[q]["gpu_hours"] += hours
            queue[q]["cost"] += cost
        w = workload_of[(m.get("namespace"), m.get("pod"))] = workload(m)
        workload_cost[w] += cost

    # 2. 每模型的 token 数（引擎侧），用于每百万 token 成本
    gen = query_range(a.prom, "sum by (namespace, pod, model_name) (increase(vllm:generation_tokens_total[%s]))" % a.step,
                      a.start, a.end, a.step)
    tokens_by_model = defaultdict(float)
    workloads_by_model = defaultdict(set)  # 用集合：一个工作负载有几个副本，成本也只加一次
    for s in gen:
        m = s["metric"]
        tok = sum(float(v) for _, v in s["values"] if v not in ("NaN", "+Inf"))
        tokens_by_model[m.get("model_name", "?")] += tok
        w = workload_of.get((m.get("namespace"), m.get("pod")), workload(m))
        workloads_by_model[m.get("model_name", "?")].add(w)
    cost_by_model = {name: sum(workload_cost.get(w, 0.0) for w in ws) for name, ws in workloads_by_model.items()}

    # 3. 每租户的 token 占比（网关侧），把模型成本二次分摊到租户
    tenant_tokens = defaultdict(float)
    if a.tenant_metric:
        try:
            # 用 target_model_name：model_name 是客户端写的名字，经过重写后和引擎侧的 model_name 对不上
            ten = query_range(a.prom, "sum by (fairness_id, target_model_name) (increase(%s[%s]))" % (a.tenant_metric, a.step),
                              a.start, a.end, a.step)
            for s in ten:
                m = s["metric"]
                tenant_tokens[(m.get("fairness_id", "?"), m.get("target_model_name", "?"))] += \
                    sum(float(v) for _, v in s["values"] if v not in ("NaN", "+Inf"))
        except Exception as e:  # EPP 未部署时跳过
            print(f"# tenant breakdown skipped: {e}", file=sys.stderr)

    # 4. 输出
    allocated_hours = sum(t["gpu_hours"] for t in team.values())
    print(f"# window {a.start} .. {a.end}; cluster GPU-hours {cluster_gpu_hours:.1f}; "
          f"allocated {allocated_hours:.1f} (A={allocated_hours / cluster_gpu_hours:.1%})"
          if cluster_gpu_hours else "# no DCGM data")
    print(f"{'team':<16}{'gpu_hours':>12}{'cost':>12}{'U(sm_util)':>14}{'idle_share':>12}")
    for t, v in sorted(team.items(), key=lambda kv: -kv[1]["cost"]):
        u = v["busy_gpu_hours"] / v["gpu_hours"] if v["gpu_hours"] else 0.0
        print(f"{t:<16}{v['gpu_hours']:>12.1f}{v['cost']:>12.2f}{u:>14.1%}{1 - u:>12.1%}")
    if queue:
        print(f"\n{'cluster/local queue':<32}{'gpu_hours':>12}{'cost':>12}")
        for q, v in sorted(queue.items(), key=lambda kv: -kv[1]["cost"]):
            print(f"{q:<32}{v['gpu_hours']:>12.1f}{v['cost']:>12.2f}")
    if tokens_by_model:
        print(f"\n{'model':<40}{'M tokens':>12}{'cost':>12}{'$/M tok':>10}")
        for mname, tok in sorted(tokens_by_model.items()):
            c = cost_by_model[mname]
            per_m = c / (tok / 1e6) if tok else float("nan")
            print(f"{mname:<40}{tok / 1e6:>12.2f}{c:>12.2f}{per_m:>10.2f}")
    if tenant_tokens:
        print(f"\n{'tenant':<24}{'model':<32}{'M tokens':>10}{'share':>8}{'cost':>10}")
        by_model_total = defaultdict(float)
        for (tenant, mname), tok in tenant_tokens.items():
            by_model_total[mname] += tok
        for mname in sorted(set(by_model_total) - set(cost_by_model)):
            print(f"# {mname}: 引擎侧没有这个模型名，成本按 0 算，先查两边的名字", file=sys.stderr)
        for (tenant, mname), tok in sorted(tenant_tokens.items()):
            share = tok / by_model_total[mname] if by_model_total[mname] else 0.0
            print(f"{tenant:<24}{mname:<32}{tok / 1e6:>10.2f}{share:>8.1%}{share * cost_by_model.get(mname, 0.0):>10.2f}")

if __name__ == "__main__":
    main()
```
{% endraw %}

**说明**：脚本分四步。

1. 按 `UUID + pod` 积分（MIG 实例再加 `GPU_I_ID`），得到每段分配的 GPU 小时（按分配计费）；
2. 按卡型与 MIG profile 取单价；
3. 用 `SM_UTIL_RATIO` 的积分算每团队"忙的 GPU 小时"与闲置比例；
4. 用 `vllm:generation_tokens_total` 的增量算每模型的每百万 token 成本，再用 EPP 的 `fairness_id` 把模型成本按 token 占比分到租户。

脚本把一个 MIG 实例和一张整卡都算作 1，集群总卡时和 A 在两者混布时会偏；要准确，先按 profile 的份额折算再求和。

跑在这样的集群上，结果的形状（不给假测量，读者代入自己的数字）应当是：训练团队 GPU 小时多、U 在 40%–60%；推理服务 U 随负载变化大，压测时段每百万 token 成本比空闲时段低一个数量级；`unlabeled` 一行如果不为零，说明有 GPU Pod 没打 `team` label——这是准入策略（ValidatingAdmissionPolicy 或网关的 webhook）该拦下的。

租户的二次分摊默认只按输出 token。要像第三章那样把输入也折算进去，用 `--tenant-metric` 分别查 `llm_d_epp_request_input_tokens_sum` 和输出，加权之后再算占比。

## 六、账单出来之后，改哪个参数

### 1. 一个数异常，对应一个动作

账单本身不省钱，省钱的是它引出来的改动：

| 观察到什么 | 动作 | 改的是哪篇的机制 |
|---|---|---|
| 某 ClusterQueue 的 `resource_usage / nominal_quota` 长期 < 30%，且其他队列 `pending_workloads` 持续非零 | 缩它的 `nominalQuota`<br/>开 cohort 借用<br/>或把 `borrowingLimit` 放开 | [《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)：ClusterQueue 配额与 cohort |
| 某推理服务 `vllm:kv_cache_usage_perc` 的峰值长期 < 20%、`SM_UTIL_RATIO` < 25%（不能看 `FB_USED_BYTES`：vLLM 启动时就把剩余显存预留给 KV，它总是接近满） | 确认权重加所需的 KV 放得下后，迁到 MIG 3g.40gb 或 HAMi 按显存切；整卡让给训练 | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)：切分与隔离 |
| 某服务 E 有明显日夜周期、低峰 U < 15% | `minReplicaCount` 降到 1 或 0，缩零前算冷启动成本<br/>阈值定得过低的要调高：副本数 = 总量 / 阈值，往下调只会加副本 | [《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)：扩缩容与冷启动 |
| 某 namespace 全天 A 不变、E ≈ 0 | 开发环境改时间片；notebook 加空闲超时回收 | [《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)时间片；[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)配额与超时 |
| 训练 job 的 checkpoint 竖条宽度 × 频率 > 5% 时间 | 异步 checkpoint<br/>存储带宽扩容<br/>间隔拉长 | [《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html) |
| 某租户 token 占比高但 SLO 达成率低 | 提高该租户的 priority 或独立 InferencePool | [《多租户与配额》](/multi-tenancy-and-token-quotas.html)：租户优先级与配额 |

Table: 成本回流到配置的观察与动作

### 2. 一个月走一圈

每一行的左边是一条 recording rule 或一个看板面板，右边是一个 PR。回路的周期按月：月初出账单与分解表，月中改配置，月末看三个数字的变化。和只出报表的区别在最后一条边：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：成本回流到配置的月度闭环：四层指标 → recording rules → 账单与分解表 → 对账 → 改配额、切分、扩缩容或采购
flowchart TB
    M["<b>四层指标</b><br/>• DCGM<br/>• kube-state-metrics<br/>• Kueue<br/>• vllm:*<br/>• llm_d_epp_*"]
    M --> R["<b>recording rules</b><br/>• A / U / E<br/>• 按团队 / 队列<br/>• TTFT p95<br/>• token 速率"]
    R --> BILL["<b>月初：账单 + 分解表</b><br/>• allocate.py / OpenCost：GPU 小时 × 单价<br/>• 按团队 / 模型 / 租户<br/>• 50 个点去了哪里"]
    BILL --> REVIEW["<b>月初：与各团队对账</b><br/>• 闲置列<br/>• 排队成本<br/>• 每百万 token 成本"]
    REVIEW --> KQ["<b>改配额（《AI 任务调度》）</b><br/>• ClusterQueue nominalQuota<br/>• cohort 借用"]
    REVIEW --> KS["<b>改切分（《GPU 共享与切分》）</b><br/>• MIG profile<br/>• HAMi 份额<br/>• 时间片"]
    REVIEW --> KA["<b>改扩缩容（《推理副本与扩缩容》）</b><br/>• KEDA 阈值<br/>• minReplica<br/>• 缩零"]
    REVIEW --> KP["<b>改采购</b><br/>• 按历时曲线定预留（第七章）<br/>• 高出预留的部分 → 按需"]
    KQ --> APPLY["月中：PR 合并生效"]
    KS --> APPLY
    KA --> APPLY
    KP --> APPLY
    APPLY --> CHECK["<b>月末：A / U / E 与 SLO 变了多少</b><br/>同一组 recording rules，同一张看板"]
    CHECK -->|"下一个月"| M
    classDef knob fill:#fff4e0,stroke:#c98a1a;
    class KQ,KS,KA,KP knob;
```

## 七、预留多少张卡

### 1. 从 SLO 算到副本，再到卡

先算一个服务需要多少卡。以[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)核心问题的 70B / TP=4 服务为例（数字是假设）：单副本饱和点是 64 个在途请求（TPOT p95 触到 SLO 时的并发，叫**饱和点**），晚高峰并发 350 → ceil(350 / 64) = 6 副本 → 24 张卡；平时并发 100 → 2 副本 → 8 张卡。差额 16 张卡 × 每天约 20.5 小时的非高峰时段 ≈ 329 GPU 小时/天，按每卡每小时 2.5 美元就是一天约 820 美元，是缩容能省的钱。而每次扩容要 8 分钟，其间新增流量会越线——所以要提前 12 分钟触发；提前的代价是从 19:49 起 6 个副本就占着卡，而需要的副本数要到 20:35 才涨到 6，约 8 GPU 小时/天。扩缩容的参数由四个数决定：SLO、饱和点、扩容时间、单价。

### 2. 预留多少，按需补多少

把所有服务和训练加在一起，占卡数每个小时都在变。该预留到哪一条线？把一天 24 小时按占卡多少从高到低排，就是**负载历时曲线**：

![负载历时曲线：把一天 24 小时按占卡多少从高到低排](/img/in-post/gpu-cost-and-finops-load-duration.svg)

假设按需每卡每小时 2.5 美元，预留 1.6 美元。预留的卡不管用不用都要付 24 小时，所以一张卡只有**一天里用到它的时间超过 1.6 / 2.5 = 64%，也就是 15.4 小时**，预留才比按需便宜。图上占卡数不低于 52 的有 16 小时，不低于 60 的只有 12 小时，所以预留 52 张：

| 预留 | 预留的钱 / 天 | 按需补的钱 / 天 | 合计 / 天 |
|---:|---:|---:|---:|
| 0 | 0 | 3,280.0 | 3,280.0 |
| 40（谷底） | 1,536.0 | 880.0 | 2,416.0 |
| **52** | 1,996.8 | 320.0 | **2,316.8** |
| 60 | 2,304.0 | 80.0 | 2,384.0 |
| 64（峰值） | 2,457.6 | 0 | 2,457.6 |

Table: 预留不同张数时一天的花费（美元；价格与曲线为假设）

**说明**：

- **谷底是下限。**分配卡数的 p5（95% 的时间都不低于它）以下的卡一直有人用，肯定该预留。
- **不要按 p95 预留**：只有 5% 的时间用得到那么多。
- **差价越大，预留线越高。**预留打五折时，用到一半的时间就值得。
- **排队会把真实需要藏起来。**卡不够时曲线顶在 64 张不动，要把 `kueue_cluster_queue_resource_pending` 的积分加回去再看。
- **先改参数，再买卡。**开发环境占着不放、低峰不缩，曲线的谷底就是虚高的，照着它买等于把浪费固定下来。

### 3. 训练与推理错峰

训练与推理的错峰是 GPU 平台特有的机会：推理的低峰（夜间）正是训练可以借卡的时段。Kueue 的 cohort 借用与抢占（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）能把推理队列夜间释放的配额借给训练队列，前提是训练任务能被抢占并从 checkpoint 恢复（[《存储与 checkpoint I/O》](/storage-and-checkpoint-io.html)），且推理的扩缩容真的在夜间缩了副本（[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)）。做到这一步，E 的日夜周期会被填平，A 与 E 的差距缩小——这是调度、checkpoint 和扩缩容三处的机制都到位后才能出现的形状。

## 八、代价与边界

| 机制 | 换来什么 | 代价 |
|---|---|---|
| 按分配计费 | 闲置有人负责 | 被平台耽误的团队也要付钱，要人工冲销 |
| 按 label 分摊 | 能分到团队、队列、模型 | 没打 label 的卡时没有主；准入策略要拦 |
| 按 token 二次分摊 | 能分到租户 | 输入输出的折算比例是约定；网关侧要记全 |
| OpenCost | 不用自己写定价和分配 | 没有队列和租户，MIG 要自己算，使用率要按旧名供数 |
| 每月一圈的回路 | 成本数据真的改动配置 | 要有人负责；改动到见效隔一个月 |

Table: 成本核算各机制的代价

**说明**：

- **单价是输入，不是测量结果。**自建集群的折旧口径、电费、机房、网络怎样摊，是财务的约定；换一种口径，每百万 token 的成本可以差一倍。
- **按分配计费会误伤。**任务被调度到坏节点上等了两小时，也算它自己的卡时，这类要靠人工冲销，OpenCost 里对应 `GPUCostAdjustment`。
- **公式里的吞吐 $$T$$ 依赖压测条件。**真实流量的输入输出长度和压测不同，它就不准。
- **不替代财务系统。**平台产出按团队的 GPU 小时与 token 数，定价、结算、预算是财务的流程。

## 九、本文小结

回到核心问题：115,200 美元怎样分，下个月改什么、预留多少。

- **规则**：按分配计费，使用率只作展示。分给你的卡就是你的成本，闲置才有主。
- **到团队**：97,920 美元分到四个团队，17,280 美元是没分配出去的卡，摊回去或单列，都要有人负责。
- **到模型**：每百万输出 token 的成本 = 副本单价 ÷（满载吞吐 × 负载）。负载从 100% 掉到 40%，贵 2.5 倍。
- **到租户**：按 token 占比再分一次。只按输出还是把输入折算进去，同一个租户能差四倍多。
- **看不见的钱**：闲置（A − E）、排队、冷启动，要自己算。
- **工具**：OpenCost 算卡时、闲置和每个模型的 token 成本；使用率、队列、租户用 `allocate.py` 补。
- **改什么**：配额、切分、扩缩容、空闲回收，一个月一圈，月末看 A、U、E 变没变。
- **预留多少**：一张卡被用到的时间比例超过「预留价 ÷ 按需价」才值得预留。例子里是 52 张。

**落地顺序**：

1. 用准入策略保证每个 GPU Pod 都有 `team` label。
2. 出第一份按团队的账单，附使用率，先不收钱。
3. 和各团队对一次账，处理没有主的那部分。
4. 开 OpenCost 的推理成本，给每个模型一个每百万 token 的数。
5. 每月挑闲置最多的两三项改参数。
6. 连续两三个月曲线稳定之后，再谈预留。

本文涉及的源码位置：

| 项目 | 路径 | 关键符号 / 内容 |
|---|---|---|
| OpenCost v1.122.0 | `core/pkg/opencost/allocation.go` | `Allocation`：`GPUHours` · `GPUCost` · `GPUCostAdjustment` · `GPUCostIdle` · `GPUAllocation{IsGPUShared, GPUUsageAverage, GPURequestAverage}` |
| ^^ | `core/pkg/opencost/allocationprops.go` | `AllocationLabelProp`（`"label:"`） |
| ^^ | `pkg/costmodel/allocation_helpers.go` | `applyGPUsAllocated`（GPUHours = request × hours）· `applyGPUUsageAvg` / `Max` · `applyGPUUsageShared` · `applyNodeCostPerGPUHr`（GPUCost） |
| ^^ | `pkg/costmodel/costmodel.go` | `nvidia.com/gpu.count` / `gpu.shared` 的节点解析；`gpuIdleCost` = 资产 − 分配 |
| ^^ | `pkg/costmodel/metrics.go` · `router.go` · `aggregation.go` | `node_gpu_hourly_cost` · `container_gpu_allocation`；`/allocation/compute` 的 `aggregate` / `includeIdle` / `shareIdle` |
| ^^ | `modules/prometheus-source/pkg/prom/metricsquerier.go` | `queryFmtGPUsRequested`（`nvidia_com_gpu`）· `queryFmtGPUsUsageAvg`（`DCGM_FI_PROF_GR_ENGINE_ACTIVE`）· `queryFmtNodeCostPerGPUHr` |
| ^^ | `pkg/cloud/models/models.go` · `configs/default.json` | `CustomPricing` 的 `GPU` / `SpotGPU` 键；默认 `"GPU": "0.95"` |
| ^^ | `pkg/inferencecost/`、`docs/inference-cost-tracking.md` | `llm_cost_per_million_tokens`、`cost_basis`、`allocation_method`；`calculateComputeTimeSplit`、`calculateMultiplierSplit` |

Table: 本文涉及的源码位置

## 十、自测

1. 为什么按分配计费，而不是按使用率计费？

   <details markdown="1"><summary>答案</summary>

   按使用率计费，占着不用的卡就不在任何团队的账上，成了公共成本，没有人去处理。按分配计费让占卡的团队付钱，它才有动力释放；使用率作为展示列放在旁边，说明钱花得值不值。代价是被平台耽误的任务也要付钱，要人工冲销。

   </details>

2. 租户 Z 每月发来 600 亿输入 token，只输出 8.4 亿。只按输出分摊，它的账单会怎样？该怎样改？

   <details markdown="1"><summary>答案</summary>

   它只会分到不到 10%，而长输入的 prefill 花掉了大量算力，相当于别的租户替它付钱。要按 prefill 与 decode 的耗时之比，把模型成本拆成输入和输出两份，得到输入相对输出的折算比例，再按加权 token 分。例子里按 0.1 折算，它的份额从约 10% 变成约 42%。

   </details>

3. OpenCost 要拿到每个 Pod 的 GPU 使用率，dcgm-exporter 要满足哪两个条件？看板按团队切分还要开什么？`SM_UTIL_RATIO` 默认为什么看不到？

   <details markdown="1"><summary>答案</summary>

   一是 Pod 映射（`enrichment.kubernetes`，在集群里默认开）：它查 kubelet 的 pod-resources，给指标加上 `namespace` / `pod` / `container`，OpenCost 靠前两个标签把使用率对到分配。二是名字：OpenCost v1.122.0 查的是旧名 `DCGM_FI_PROF_GR_ENGINE_ACTIVE`，字段表里要把这一行写成旧名，或者在 Prometheus 里用记录规则起别名。按团队切分要开 `sources.kubernetes.pod_labels`，并在 `allow` 里只放 `team` 一类的 label。`SM_UTIL_RATIO` / `SM_OCCUPANCY_RATIO` 在默认字段表里被注释掉了，要在 `config.metrics[].fields` 里列出来（且必须给完整表）。

   </details>

4. 按需每卡每小时 2.5 美元，预留 1.25 美元。同样的历时曲线（8 小时 64 张、4 小时 60 张、4 小时 52 张、4 小时 48 张、4 小时 40 张），该预留多少张？

   <details markdown="1"><summary>答案</summary>

   打平点是 1.25 / 2.5 = 50%，即一天 12 小时。占卡数不低于 60 的恰好有 12 小时，第 53 到 60 张预留和按需一样贵，不低于 64 的只有 8 小时。所以预留 52 张或 60 张花费相同，都比预留 64 张便宜。

   </details>

5. FinOps 回路一个月走一圈：月初出什么、对账看什么、改什么、月末看什么？为什么只报总账单没用？

   <details markdown="1"><summary>答案</summary>

   月初出账单（GPU 小时 × 单价，按团队 / 模型 / 租户分摊，靠 Pod label 与 DCGM 的 `pod` 标签）和分解表（没算的卡时去了哪里）；对账看闲置列、排队成本、每百万 token 成本；改的是配额（《AI 任务调度》）、切分（《GPU 共享与切分》）、扩缩容（《推理副本与扩缩容》），或采购；月末看分配率、使用率、有效利用率三个数的变化。总账单分不到人、分不到原因，没人能对应到要改的那个配置。

   </details>

[^q0]: 分三步。**到团队**：按分配计费，每个 Pod 占的卡时 × 单价，按 `team`、队列等 label 求和；例子里 97,920 美元分到四个团队，17,280 美元是没分配出去的卡，摊回各团队或作为平台成本单列。**到模型**：推理副本的卡时归到模型，除以输出的 token 数，得到每百万 token 的成本，例子里是 3.47 美元。**到租户**：租户没有卡时，按网关记的 token 占比把模型成本再分一次，输入要按 prefill 与 decode 的耗时折算进去。OpenCost 能做到模型这一步，队列和租户要自己补。详见[第二章](#二一张卡的钱算给谁)、[第三章](#三推理从卡时到每个租户)、[第五章](#五用什么算opencost-与-allocatepy)。
[^q1]: 改参数看哪个数异常：队列配额长期用不满而别的队列在排队，缩 `nominalQuota` 或开 cohort 借用；KV 和 `SM_UTIL_RATIO` 都低的服务，迁到切分的卡上；低峰不缩的，降 `minReplicaCount`；全天占着不动的开发环境，改时间片加空闲回收。预留多少看历时曲线和差价：一张卡被用到的时间比例超过「预留价 ÷ 按需价」就该预留，例子里是 64 张中的 52 张，其余按需补。先改参数再买卡，否则会把浪费固定下来。详见[第六章](#六账单出来之后改哪个参数)、[第七章](#七预留多少张卡)。
