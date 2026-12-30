---
layout: post
series: gpu-cluster-and-resources
title: "集群与资源（03）：GPU 共享与切分——MIG、时间片、MPS 与 HAMi"
subtitle: "Sharing and Partitioning GPUs: MIG, Time-Slicing, MPS and HAMi"
tags: [Kubernetes, GPU, MIG, HAMi, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-10-06
---

> **更新 @2026-12-29**：HAMi v2.10.0 → v2.11.1，Kubernetes v1.37.0 → v1.38.0，vLLM v0.28.0 → v0.35.0，device plugin v0.20.0 → v0.20.2，GPU Operator v26.7.0 → v26.7.3。变了的结论：HAMi 的资源名、超卖等配置只能写在 `devices.nvidia` 下，旧键安装时报错；分到整卡的容器默认不装拦截库；动态 MIG 在 Pod 结束后保留实例待复用；vLLM 不设 `--gpu-memory-utilization` 时默认用满整卡；DCGM 指标换成新名和新单位。

月底看账单，推理平台上一张 80 GB 的 H100 每小时几美元，一个月跑满是四位数。再看 [DCGM](# "tip: Data Center GPU Manager，NVIDIA 的 GPU 监控与管理组件。dcgm-exporter 把它采到的指标导出给 Prometheus，指标名以 DCGM_FI_ 开头。") 的曲线，这张卡上唯一的服务是一个 7B 模型的 vLLM 副本：

- **显存**：`DCGM_FI_DEV_FB_USED_BYTES` 常年 22 GB 左右。它启动时设了 `--gpu-memory-utilization 0.28`，80 GB × 0.28 ≈ 22 GB；不设的话 vLLM 会把整张卡占满。
- **算力**：`DCGM_FI_PROF_SM_UTIL_RATIO`（[SM](# "tip: Streaming Multiprocessor，流式多处理器：GPU 上执行 kernel 的计算单元。A100 有 108 个，H100 SXM 有 132 个。") 忙碌的时间占比，取值 0–1）白天峰值不到 0.3，夜里几乎是零。

这张卡四分之三的显存和七成以上的算力在付费但没有产出。集群里这样的卡有几十张：每个团队的每个小模型都要「一张卡」，因为 `nvidia.com/gpu: 1` 是 device plugin 唯一听得懂的请求。

> [!NOTE] 这两个指标名从哪个版本起能用
>
> dcgm-exporter 4.9.0 起用这套名字，GPU Operator v26.7.3 起自带；更早的版本名字和单位不同。`DCGM_FI_PROF_SM_UTIL_RATIO` 在 4.10.0 默认的 `etc/default-counters.csv` 里是注释掉的，要自己在 counters CSV 里打开，做法见《可观测、成本与 FinOps》。

于是有人把两个服务塞到同一张卡上——直接在 Pod 里不声明 GPU、用 `hostPath` 挂上 `/dev/nvidia*`。省了一半的钱，也带来了新的事故：后启动的服务没设 `--gpu-memory-utilization`，vLLM 启动时把剩下的显存全划给 [KV cache](# "tip: 推理时每个请求每一层的 Key / Value 张量，按 token 累积，生成越长占的显存越多。vLLM 启动时就把剩余显存整块预留给它。")，整卡用到 79 GB，先启动的那个服务下一次 `cudaMalloc` 就抛出 [OOM](# "tip: Out Of Memory，这里指显存不够：cudaMalloc 返回 out of memory。") 崩掉；两个服务的进程在同一张卡上轮转，尾延迟从 80 ms 涨到 300 ms，而且没人能说清楚哪个服务该为这 220 ms 负责。

这就是本篇的问题：**一张 GPU 怎样才能安全地给多个工作负载用？[^q0]**"安全"有三个含义——显存隔离（一个进程的 OOM 不影响另一个）、算力隔离（一个进程的高负载不拖慢另一个）、故障隔离（一个进程触发的 GPU 错误不带倒另一个）。不同的共享机制在这三条上做到的程度完全不同，价格也不同：从"什么都不做"到 MIG 的硬件分区，隔离越强，灵活性和总利用率就越低。

NVIDIA 与开源社区给出了四层答案：不隔离的裸共享、驱动层的时间片、CUDA [MPS](# "tip: Multi-Process Service，CUDA 的多进程服务：几个进程的 kernel 可以同时跑在一张卡的不同 SM 上，不用轮转，还可以给每个客户端设显存上限和 SM 比例。第二章第 4 节。") 的多进程并发、MIG 的硬件分区；在 K8s 上，时间片与 MPS 通过 NVIDIA device plugin 的 `sharing` 配置暴露成可请求的资源，[HAMi](# "tip: Heterogeneous AI Computing Virtualization Middleware，CNCF 孵化项目：在容器里拦截 CUDA 调用，按 MB 限显存、按百分比限算力，并带一个按剩余显存选卡的调度器扩展。第五章。") 这类第三方方案在时间片之上加显存与算力配额，MIG 通过 GPU Operator 的 MIG Manager 与 device plugin 的 `migStrategy` 接入。本篇逐一拆开这四层的机制、它们在 K8s 里的接线方式、对推理引擎吞吐的影响，最后回答总纲给本篇的核心问题：

> **同一张 A100 40 GB 上跑三个小模型的推理服务，用 MIG `3g.20gb` + `3g.20gb`、用 HAMi 按显存切三份、用时间片开三个副本——三种方案在隔离性、总吞吐、故障影响范围上各自怎样？[^q1] 哪种方案下一个服务的 OOM 会拖垮另外两个？[^q2]**

本篇源码与配置以 NVIDIA k8s-device-plugin v0.20.2、NVIDIA GPU Operator v26.7.3、mig-parted / k8s-mig-manager v0.15.2、HAMi v2.11.1（拦截库 HAMi-core 取它引用的提交 `3909484`）、Kubernetes v1.38.0、vLLM v0.35.0（CLI 参数与显存预留逻辑）为准。MIG 的几何约束、MPS 的语义、[NCCL](# "tip: NVIDIA Collective Communications Library，多卡之间做 all_reduce 等集合通信的库，分布式训练和多卡推理都靠它。") 对 MIG 的支持等硬件与驱动层事实，来自 NVIDIA 的 MIG 用户指南与 MPS 文档，正文中标为"以 NVIDIA 文档为准"，不写成实测。

## 一、总览：四层共享机制与 HAMi

一张卡给几个进程用，隔离由弱到强有四层：**不隔离、时间片、MPS、MIG**。HAMi 不是第五层：它跑在时间片上，用软件补上显存与算力配额。这四层加 HAMi 就是本篇的全部选项，按「机制 → 接线 → 影响」往下讲：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从 CUDA context 推出四个共享层次，三种接线并列，再看对引擎的影响、回答核心问题，最后是代价与实践
flowchart TB
C2["<b>共享的四个层次（第二章）</b><br/>• CUDA context：页表只管访问，不管配额<br/>• 时间片轮转 context，MPS 让几个进程的 kernel 同时跑<br/>• MIG 先在硬件上切开，再各建 context<br/>• 四层对照：隔离、开销、故障域"]
subgraph G35["K8s 里的三种接线（第三到五章）"]
direction TB
C3["<b>MIG（第三章）</b><br/>• slice、profile 与合法几何<br/>• mig.config 标签 → mig-parted → device plugin<br/>• 重新配置前要清空 GPU<br/>• 训练为什么仍不用 MIG"]
C4["<b>时间片与 MPS（第四章）</b><br/>• sharing 配置：一张卡报成 N 个，节点级生效<br/>• 时间片没有任何隔离<br/>• MPS 控制守护进程：给每个客户端设显存、SM 上限"]
C5["<b>HAMi（第五章）</b><br/>• gpumem / gpucores 请求模型<br/>• libvgpu.so 拦截层：超出配额的分配直接失败<br/>• scheduler extender：按每张卡的剩余显存选卡<br/>• 动态 MIG：按 Pod 的请求现切实例"]
end
C6["<b>切分对引擎的影响（第六章）</b><br/>• 1/7 的实例不等于 1/7 的吞吐<br/>• decode 看带宽份额，prefill 看 SM 份额<br/>• 几个 vLLM 先后启动，显存怎样分完"]
C7["<b>回答核心问题（第七章）</b><br/>• 一张 A100 40 GB、三个小模型<br/>• MIG、HAMi、时间片三种方案对照<br/>• 一个 OOM 会不会拖垮另外两个：只有时间片会<br/>• 按负载类型选方案的决策树"]
C8["<b>代价与边界（第八章）</b><br/>• 隔离越硬，改一次配比要停的东西越多<br/>• 共同的边界：训练不切分，一个节点池一种策略<br/>• 虚拟机场景：商业 vGPU"]
C9["<b>实践（第九章）</b><br/>• 同一张卡：MIG、HAMi、时间片三份配置<br/>• 压测与 OOM 演练"]
C2 -->|"硬件切开"| C3
C2 -->|"进程分着用"| C4
C2 -->|"在时间片上加配额"| C5
C3 --> C6
C4 -->|"切开之后，引擎的吞吐剩多少"| C6
C5 --> C6
C6 -->|"拿三个小模型比一遍"| C7
C7 -->|"每种方案要付的代价"| C8
C8 -->|"落到配置与压测"| C9
classDef b fill:#e3f2fd,stroke:#1565c0;
classDef c fill:#fff8e1,stroke:#f9a825;
classDef e fill:#e8f5e9,stroke:#2e7d32;
classDef r fill:#fdecea,stroke:#c62828;
class C2 b;
class C3,C4,C5 c;
class C6,C7 e;
class C8,C9 r;
```

**说明**：

- **[第二章](#二共享的四个层次)是后面几章的底子**：一个进程在 GPU 上的状态都挂在 CUDA context 上，几种共享方式的差别，就是各自改了 context 的什么。
- **[第三章](#三mig硬件分区与-k8s-的接线)、[第四章](#四时间片与-mpsdevice-plugin-的-sharing-配置)、[第五章](#五hami软件层的显存与算力配额)是并列的选项**：一台节点只会用其中一种，可以只读用得上的那一章。
- **[第六章](#六切分对引擎的影响)、[第七章](#七回答核心问题三个小模型与一张-a100)把几种方式放到一起比**：先看引擎的吞吐和显存怎样变，再用三个小模型比出结论，最后给决策树。
- **[第八章](#八代价与边界)、[第九章](#九实践同一张卡上比三种方案)是用起来以后的事**：改一次配比要停多少东西，以及同一张卡上三种方案的配置与压测。

### 1. 引擎的需求

推理引擎对一张 GPU 的需求可以拆成三个量：

- **显存**是硬约束。vLLM 启动时把权重之外的显存全部划给 KV cache，划完就不再归还，总量由 `--gpu-memory-utilization` 限定。这个参数不设时，v0.35.0 在 CUDA 上按 1.0 算，也就是整张卡都归自己（显存怎样分完见第六章第 2 节）。两个 vLLM 进程在同一张卡上都用默认值，后启动的那个必然失败；即使调低到各 45%，任何一个进程的显存越界（CUDA graph 捕获、临时缓冲、碎片）都会撞到对方。引擎需要的是**一个不会被别人侵占、也不会侵占别人的显存上限**。
- **算力**是软约束。同一模型在 30% 算力和 100% 算力下都能跑，差别是吞吐和延迟。引擎需要的是**可预期的算力份额**——不是绝对数字，而是"邻居的负载变化不会让 [P99](# "tip: 99 分位延迟：把一段时间内的请求按耗时排序，第 99% 位置的那个耗时。") 翻三倍"。
- **故障域**是运维约束。一个进程触发的 GPU 错误（[Xid](# "tip: NVIDIA 驱动给 GPU 错误编的号，记在内核日志里（dmesg 里的 NVRM: Xid 一行）。例如 Xid 79 表示 GPU 从总线上掉了。")、非法地址访问、[ECC](# "tip: Error Correcting Code，显存的纠错码。不可纠正的错误会让驱动终止用到那块显存的进程，严重时要重置 GPU。") 错误）是否会让同卡的其他进程一起被杀，决定了两个服务能不能放在一张卡上而不把 [SLA](# "tip: Service Level Agreement，服务等级约定，如 P99 延迟不超过 200 ms、可用性 99.9%。") 绑在一起。

训练任务的需求正好相反：它要**整张卡**，而且要卡之间的 NVLink 与 RDMA。切分对训练没有意义——一个被切掉一半 SM 的 GPU 只会让 all_reduce 等待更久。本篇讨论的共享全部针对推理服务与开发环境。

### 2. K8s 的空缺

Kubernetes 用 device plugin 把 GPU 表达为**整数个扩展资源**：节点上报 `nvidia.com/gpu: 8`，Pod 请求 `nvidia.com/gpu: 1`，kubelet 从空闲列表里挑一个设备 ID 交给容器。这套模型有三个洞：

1. **不可分割**：扩展资源只能是整数，请求 `0.5` 会被 API server 拒绝。没有"半张卡"。CPU 不受这个限制：它是 kubelet 原生管理的资源，按千分之一核计量，`cpu: 500m` 就是半核，多个容器靠 [CFS](# "tip: Linux 的完全公平调度器。cgroup 给每个容器每 100 ms 一段可用的 CPU 时间，500m 就是每 100 ms 用 50 ms。") 的时间配额分着用一颗核；GPU 走的是扩展资源这条路，K8s 不知道怎么把一张卡分给两个容器，只能整张给。
2. **不可超卖**：一个设备 ID 同时只属于一个容器。kubelet 不知道 GPU 可以时间片共享，也无法表达"给这个容器 20 GB 显存"。
3. **没有属性**：device plugin 上报的只有 ID 与健康状态，调度器看不到显存大小、已用显存、SM 数量，无法按"剩余显存 ≥ 20 GB"选卡。[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)讲的 [DRA](# "tip: Dynamic Resource Allocation，动态资源分配：K8s 用 API 对象描述设备的属性与容量，Pod 按条件申请，调度器按属性分配，用来取代只能计数的 device plugin。") 补上了属性，也能切卡（见[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html)），但 NVIDIA 官方栈的主流路径仍是 device plugin，本篇讲的都是这条路径。

所以所有共享方案在 K8s 侧的做法都是同一个技巧的变体：**让一张物理卡在 device plugin 里上报成 N 个逻辑设备**（时间片、MPS、HAMi 是把同一张卡复制 N 份，MIG 是每个 [GI](# "tip: GPU Instance，MIG 切出来的一个实例，有自己的 SM、L2、显存与带宽。第二章第 5 节。") 上报一个设备），让整数计数模型继续工作，再在底层用某种机制（驱动时间片、MPS、软件拦截、硬件分区）决定这 N 个逻辑设备如何分享物理卡。差别在于底层机制提供多强的隔离。

### 3. 平台的机制（全局图）

![同一张 A100 40 GB 上的四种共享做法：时间片、MPS、MIG、HAMi 各把什么切开](/img/in-post/gpu-sharing-and-partitioning-mig-mps-hami-four-schemes.svg)

**说明**：

- 图用第七章的题设：一张 A100 40 GB，三个推理服务。每行左边是 Pod 请求的资源名，中间是三个服务的进程与 CUDA context，右边是 40 GB 显存的分法。
- 时间片和 HAMi 各有三个 context，由驱动轮转；MPS 的三个客户端各有自己的地址空间，kernel 直接提交、同时跑在 SM 上，server 只管连接和上限；MIG 把卡分成两个 GPU Instance，第三个服务没有位置。
- 显存条上的虚线是软件上限（越界的分配被拒绝），粗实线是硬件隔离。时间片的显存条上没有线：三个 12 GB 是各服务自己把 `--gpu-memory-utilization` 压到 0.3 得到的，没有人强制。
- 每份 12–13 GB 放得下 3B 级的 [FP16](# "tip: 16 位浮点格式，每个参数 2 字节：3B 参数的权重约 6 GB，7B 约 14 GB。INT4 量化后每个参数半字节，7B 约 4 GB。") 模型（权重约 6 GB），放不下 7B 的（权重约 14 GB，连 KV cache 要 15–18 GB）。7B 要三个共卡，得用量化权重或换 80 GB 卡。
- 逐项对照（隔离、开销、配置位置、硬件要求）在第二章第 6 节的表里。

HAMi 是第三方方案，资源名是 `nvidia.com/gpu` + `nvidia.com/gpumem` + `nvidia.com/gpucores`。它和前三种的关系：

- **显存上限**和 MPS 一样是分配时拒绝，越界者自己失败；
- **故障域**和时间片一样是整卡；
- **请求**比两者都细：按 MB 而不是按 1/N，由每个 Pod 自己写，不要求整个节点统一配置；调度器扩展按每张卡的剩余显存选卡。

### 4. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 四个层次 | CUDA context 里挂着什么<br/>每一层的机制、隔离强度、故障域、开销<br/>为什么「不隔离」也是一个选项 |
| 三 | MIG | GI / CI 与几何约束<br/>A100 / H100 的 profile<br/>改配置为什么要清空 GPU<br/>K8s 接线：`mig.config` 标签 → MIG Manager（mig-parted）→ device plugin single / mixed<br/>训练为什么仍不用 MIG |
| 四 | 时间片与 MPS | device plugin 的 `sharing` 配置（完整 ConfigMap）<br/>节点级生效与互斥<br/>MPS 控制守护进程做了什么 |
| 五 | HAMi | 请求模型（gpumem / gpucores）与完整 Pod<br/>`libvgpu.so` 拦截层与算力节流<br/>scheduler extender 与打分策略<br/>与官方插件互斥<br/>动态 MIG |
| 六 | 切分对引擎的影响 | 1/7 的 MIG 实例不等于 1/7 的吞吐<br/>几个 vLLM 先后启动，显存怎样分完 |
| 七 | 核心问题 | 三种方案对照表<br/>一个服务 OOM，另外两个会怎样：启动时与运行时<br/>决策树 |
| 八 | 代价与边界 | 切分之后多出哪些对象，改它们各要付什么<br/>每种机制带来的新问题<br/>虚拟机场景：商业 vGPU |
| 九 | 实践 | 同一张 A100 40 GB、同一个模型：MIG、HAMi、时间片各配一遍，再压测与 OOM 演练 |
| 十 | 小结 | 四种方式一张表 |
| 十一 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、共享的四个层次

### 1. CUDA context：进程在一张 GPU 上的那份状态

一个进程第一次调用 CUDA 时（PyTorch 里通常是第一次把张量放到 `cuda:0`），驱动在这张卡上为它建一个 CUDA context。此后这个进程在这张卡上的一切都挂在 context 上；进程退出，context 销毁，挂在上面的显存一起释放。一个进程用一张卡通常只有一个 context（CUDA Runtime 的 primary context，进程里的线程共用）。可以这么理解：context 之于 GPU，相当于进程之于 CPU。

![一张 GPU 上三个进程各一个 CUDA context：context 里挂着什么、显存页归谁、SM 此刻在跑谁](/img/in-post/gpu-sharing-and-partitioning-mig-mps-hami-cuda-contexts.svg)

**说明**：

- context 里挂着四样东西：
  1. 页表：这个进程看到的 GPU 虚拟地址映射到哪些显存页；
  2. 显存分配：`cudaMalloc` 分到的块，vLLM 的权重和 KV cache 都在这里；
  3. module：加载到卡上的 kernel 代码；
  4. stream：进程提交了、还没执行的 kernel 排成的队列。
- **页表只管能不能访问，不管能分多少。**A 的指针在 B 的页表里没有映射，B 读不到 A 的数据；但驱动不给 context 设显存上限，A 可以一直分到把 40 GB 用完，B 的下一次分配就 OOM。
- **SM 在 context 之间轮流用。**默认计算模式下，不同 context 的 kernel 不会同时跑在 SM 上，驱动按时间片切换，切换时保存与恢复正在跑的 kernel 的状态。
- **出错的影响可能跨 context。**一个 context 触发致命错误（Xid）时，驱动有时要重置整张卡，同卡其他 context 一起失败。

[全局图](#3-平台的机制全局图)里的四种做法，就是对这三件事各改了什么，本章后面几节逐层展开：

- **时间片**：什么都不改，就是上图；device plugin 只是把一张卡报成 N 份。
- **MPS**：每个进程仍有自己的地址空间和显存，但 kernel 不用再轮流，可以同时跑在不同的 SM 上；每个客户端还可以设显存上限，超过的分配失败。
- **MIG**：先把卡在硬件上切成几个 GPU Instance，每个进程在自己那一份上建 context，SM、显存都是各用各的。
- **HAMi**：context 的安排和时间片一样；容器里的 `libvgpu.so` 拦下显存分配和 kernel 提交，在 context 之外补上显存上限和算力节流。

### 2. 不隔离：多进程直接共用

CUDA 从来不禁止多个进程同时打开一张 GPU。默认计算模式（`Default`）下，每个进程创建自己的 CUDA context，驱动在这些 context 之间做时间片轮转。所以"不隔离"和"时间片"在硬件层面是同一件事——差别只在 K8s 侧：不隔离指的是绕过 device plugin，在 Pod 里用 `hostPath` 挂 `/dev/nvidia*` 或直接设 `NVIDIA_VISIBLE_DEVICES`，让 kubelet 完全不知道这个 Pod 用了 GPU。

它的代价不在 GPU 上，在调度上：kubelet 的资源账本里这张卡是空的，调度器可以把一个 `nvidia.com/gpu: 1` 的 Pod 也放上来，与这些"隐形"进程争抢；节点扩缩容、驱逐、成本分摊都看不到它们。这是开发机上的做法，不是平台的做法。本篇后面不再讨论它，但**时间片方案的 GPU 行为与它完全一样**，只是多了 kubelet 的账本。

> [!NOTE] Java 经验参照：装进两个容器就互不干扰
>
> 后端部署的默认假设：两个服务各自一个容器，CPU 由 cgroup 按份额分，内存有上限，一个进程 OOM 内核只杀它自己，文件系统互相看不见。这套假设在 GPU 上几乎整条落空——两个容器里的 CUDA 进程共用同一个驱动、同一张卡的显存地址空间，**容器边界在这里什么都没拦住**：显存没有 cgroup，超了是自己 `cudaMalloc` 失败（或者更糟，把邻居挤掉）；一个进程触发的 Xid 或非法地址访问可以把同卡的另一个进程一起带走。
>
> 在 CPU 世界里"隔离"是部署方式的免费附赠，在 GPU 世界里它是一个要单独选型、单独付代价的功能——而本篇四层里只有 MIG 是硬件级的那种隔离。

### 3. 时间片：驱动层的轮转

多个 CUDA context 共享一张 GPU 时，驱动按时间片调度：一个 context 的 kernel 跑完一个片就切换到下一个，切换时保存与恢复上下文状态。这是 GPU 的默认行为，不需要任何配置。它的性质：

- **没有显存隔离**。每个 context 都能看到整卡显存、都能 `cudaMalloc` 到用尽为止。谁先分谁得，后来者 OOM。
- **没有算力份额**。轮转是公平的，但一个 context 提交了大 kernel 就占满自己的片，另一个 context 只能等；跑三个进程时每个进程的墙钟时间大致拉长三倍，且随邻居负载波动。
- **单一故障域**。一个进程触发 Xid 错误（非法内存访问、ECC 不可纠正错误）时，驱动的处理通常是重置受影响的 context 或整个 GPU；后一种情形下同卡所有进程一起死。NVIDIA k8s-device-plugin 的 README（"Shared Access to GPUs"）直接写明：时间片下的工作负载"runs in the same fault-domain as of all the others (meaning if one workload crashes, they all do)"。
- **有切换开销**。context 切换要保存寄存器、共享内存等状态，粒度是毫秒级时间片；对延迟敏感的推理请求，这个开销体现为尾延迟抖动。

时间片适合的场景是**算力需求稀疏、互相不在乎**的负载：开发环境的 notebook、偶尔跑一下的测试、夜间批处理。它不适合两个都在线的推理服务。

### 4. MPS：几个进程的 kernel 同时跑

CUDA Multi-Process Service 换了一种思路：不让多个 context 轮转，而是让几个进程的 kernel 真正同时跑在不同的 SM 上，没有 context 切换。为此节点上要起一个 MPS server 进程，用 MPS 的进程都是它的客户端。Volta 起的分工是这样（以 NVIDIA MPS 文档为准）：

- **提交 kernel**：客户端直接向 GPU 提交，不经过 server；
- **地址空间**：每个客户端有自己的 GPU 地址空间，读不到别的客户端的显存；
- **server**：接纳客户端、管理上限、调解剩下的那部分共享资源，不在提交 kernel 的路径上。

> [!NOTE] Volta 以前的 MPS：经 server 转交，合成一个 context
>
> 更早的架构上，客户端的工作都交给 MPS server，由它在自己的一个 context 里提交，几个客户端共用一个 GPU 地址空间。不少资料讲的还是这个模型；本文提到的数据中心卡都是 Volta 之后的，按上面的分工理解。

MPS 提供两个限制手段：

- `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`（或控制命令 `set_default_device_pinned_mem_limit`）：每个客户端能分配的显存上限；
- `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`（或 `set_default_active_thread_percentage`）：每个客户端可用的 SM 比例。

时间片与 MPS 的结构差别在 kernel 怎样上卡：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：时间片与 MPS 的结构差别：时间片由驱动轮转各进程的 context，MPS 的客户端直接提交、kernel 同时跑，server 只做管理
flowchart TB
    subgraph ts["时间片：每个进程一个 context，驱动轮转"]
        direction TB
        tsA["<b>进程 A</b><br/>• 自己的 CUDA context"] --> ctxA["<b>CUDA context A</b><br/>• 显存各自分配，无上限"]
        tsB["<b>进程 B</b><br/>• 自己的 CUDA context"] --> ctxB["<b>CUDA context B</b><br/>• 显存各自分配，无上限"]
        ctxA --> tsGPU["<b>GPU</b><br/>• 驱动按时间片切换 context"]
        ctxB --> tsGPU
    end
    subgraph mps["MPS：客户端直接提交，kernel 同时跑"]
        direction TB
        ctl["<b>nvidia-cuda-mps-control -d</b><br/>• 拉起 server，下发默认上限"] -. "set_default_*" .-> server["<b>nvidia-cuda-mps-server</b><br/>• pinned mem limit<br/>• active thread %"]
        server -. "经 pipe 连接，受上限约束" .- mpsA["<b>进程 A（客户端）</b><br/>• 独立 GPU 地址空间<br/>• CUDA_MPS_PIPE_DIRECTORY"]
        server -. "经 pipe 连接，受上限约束" .- mpsB["<b>进程 B（客户端）</b><br/>• 独立 GPU 地址空间<br/>• CUDA_MPS_PIPE_DIRECTORY"]
        mpsA -->|"直接提交 kernel"| mpsGPU["<b>GPU</b><br/>• A、B 的 kernel 同时占不同的 SM<br/>• EXCLUSIVE_PROCESS：不经 MPS 的进程打不开"]
        mpsB -->|"直接提交 kernel"| mpsGPU
    end
    ts ~~~ mps
    classDef proc fill:#e3f2fd,stroke:#1565c0;
    classDef ctx fill:#fff3e0,stroke:#ef6c00;
    classDef gpu fill:#e8f5e9,stroke:#2e7d32;
    classDef srv fill:#fce4ec,stroke:#c62828;
    class tsA,tsB,mpsA,mpsB proc;
    class ctxA,ctxB ctx;
    class tsGPU,mpsGPU gpu;
    class server,ctl srv;
```

两个限制都是**软限制**，管得住显存越界，管不住致命错误：

- **显存上限**：越界的 `cudaMalloc` 返回 OOM，只有越界的那个客户端失败，不蔓延到别人。
- **算力比例**：限制的是客户端可占用的 SM 上限，不给它预留，不保证下限。
- **故障域是整张卡**：一个客户端触发致命错误（非法地址访问一类）时，这个错误会报告给出错那张卡上的**所有**客户端，它们都要退出；server 等它们全部退出后重建状态，才接受新的客户端。不受影响的只有别的 GPU 上的客户端。MPS server 自己崩溃也会带走全部客户端。

NVIDIA 推荐把用 MPS 的 GPU 设为 `EXCLUSIVE_PROCESS` 计算模式，device plugin 的 MPS 守护进程就是这么做的（第四章第 3 节）。这个模式下，不经 MPS 的进程打不开这张卡，所以**MPS 与直接使用 GPU 的进程互斥**，开关 MPS 要先清空 GPU 上的进程。

### 5. MIG：硬件分区

Multi-Instance GPU 是 Ampere 及更新架构的数据中心 GPU（A30、A100、H100、H200、B200 等）的硬件特性：把一张 GPU 划成最多 7 个 **GPU Instance（GI）**，每个 GI 拥有独立的 SM 集合、独立的 L2 cache slice、独立的显存分区与显存控制器（因此带宽也独立）、独立的 copy engine 等。GI 之间没有任何共享的执行资源，一个 GI 上的进程无论做什么——占满 SM、打满带宽、触发致命错误——另一个 GI 都不受影响。这是四层中唯一提供**硬件级**显存、算力、故障三重隔离的机制。

每个 GI 内部还可以再划 **Compute Instance（CI）**：多个 CI 共享同一个 GI 的显存与带宽，但各自有独立的 SM。CI 之间显存不隔离，用途是让同一显存分区里的两组 kernel 并行。K8s 侧默认每个 GI 一个 CI（device plugin `mixed` 策略只上报 `C == G` 的 profile，第三章第 3 节），本篇不展开 CI。

MIG 的代价来自"硬"：分区几何是固定的枚举（第三章），改几何要清空 GPU，切下来的 SM 与带宽不能借给邻居；一个 GI 空闲时它的资源就是空闲的，没有超卖。它把利用率问题从"谁来抢"变成了"分几块"。

三种机制下，两个进程的 kernel 在 SM 上的占用有"轮转"、"并发"、"分区"的差别：

![时间片、MPS、MIG 下 kernel 在 SM 上的占用](/img/in-post/gpu-sharing-and-partitioning-mig-mps-hami-sm-occupancy.svg)

### 6. 四层对照

| | 不隔离 | 时间片 | MPS | MIG |
|---|---|---|---|---|
| 机制 | 多进程直接共用 GPU | 驱动层按时间片轮转各进程的 CUDA context | 各进程的 kernel 直接提交、在不同 SM 上同时跑，server 管理上限 | 硬件分区：独立 SM、L2 slice、显存与带宽 |
| 显存隔离 | 无 | 无 | 有上限（pinned mem limit，软） | 物理隔离 |
| 算力隔离 | 无 | 轮转，无份额 | SM 比例上限（active thread percentage，软） | SM 物理划分 |
| 故障域 | 整卡 | 整卡 | 整卡：致命错误让同卡全部客户端退出；server 也是单点 | 单个 GI |
| 性能开销 | context 切换 | context 切换 | 几乎无切换 | 无切换；资源固定切走 |
| 配置位置 | Pod `hostPath`（不推荐） | device plugin `sharing.timeSlicing` | device plugin `sharing.mps` + mps-control-daemon | MIG Manager 标签 → mig-parted；device plugin `migStrategy` |
| 生效范围 | 单 Pod | 节点级，所有卡 | 节点级，所有卡 | 单卡可不同（mig-parted `devices` 列表） |
| 硬件要求 | 任意 | 任意 | Volta+（客户端有独立地址空间） | Ampere+ 数据中心卡（A30 / A100 / H100 / H200 / B200 等） |
| 与其他机制 | — | 与 MPS 互斥 | 与时间片互斥；device plugin 不支持叠在 MIG 设备上 | MIG 设备上可再叠时间片 |
| 动态调整 | — | 改 ConfigMap，重启 plugin | 改 ConfigMap，重启 plugin 与 MPS | 清空 GPU 后重新 apply |
| K8s 资源 | — | `nvidia.com/gpu` ×N（或 `.shared`） | `nvidia.com/gpu` ×N（或 `.shared`） | `nvidia.com/gpu`（single）<br/>`nvidia.com/mig-3g.20gb`（mixed） |

Table: 四层共享机制的对照（从左到右隔离由弱到强）

「与其他机制」一行有两个细节：device plugin 的 README 明确"Time-slicing and MPS are mutually exclusive"、"Sharing with MPS is currently not supported on devices with MIG enabled"（这是插件的限制，MPS 本身可以跑在 MIG 实例上）；而时间片可以叠在 MIG 设备上——README 列出 A100 上可时间片化的资源包括 `nvidia.com/mig-1g.5gb` 等。第七章回答核心问题时会用到这一点。

这几种方式是先后接进 K8s 的：

| 版本 | 变化 |
|---|---|
| k8s-device-plugin v0.7.0 | MIG 策略 `none` / `single` / `mixed` |
| k8s-device-plugin v0.12.0 | `sharing.timeSlicing`：一张卡报成 N 个设备 |
| k8s-device-plugin v0.15.0 | `sharing.mps`（到 v0.20.2 仍标为实验性） |
| HAMi v2.5.0（2025-02） | 动态 MIG（第五章第 5 节） |
| HAMi v2.8.0（2026-01）/ v2.9.0（2026-05） | HAMi-DRA 加入；v2.9.0 的 CHANGELOG 写 "HAMi-DRA for NVIDIA is ready for use" |

Table: GPU 共享在 device plugin 与 HAMi 上的演进

它们都是 device plugin 上的技巧。用 DRA 切卡、按显存分卡是另一条路，见[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html)。

## 三、MIG：硬件分区与 K8s 的接线

### 1. 几何：slice、profile 与合法组合

MIG 把 GPU 的资源切成 **slice**：A100 有 7 个计算 slice（每个 14 个 SM，对应 [GFD](# "tip: GPU Feature Discovery，NVIDIA 的一个 DaemonSet：读每张卡的型号、显存、驱动版本，写成节点标签，如 nvidia.com/gpu.product。") 标签 `nvidia.com/gpu.multiprocessors: 14` 的样例值）和 8 个显存 slice（40 GB 卡每片 5 GB，80 GB 卡每片 10 GB）。一个 **profile** 是"几个计算 slice + 几个显存 slice"的组合，命名为 `<计算 slice 数>g.<显存 GB>gb`。以下为 NVIDIA MIG 用户指南列出的常用 profile（以 NVIDIA 文档为准，SM 数与实例数随驱动版本可能微调）：

| Profile | 计算 slice | 显存 slice | 最多实例数 | 备注 |
|---|---|---|---|---|
| A100 40 GB：`1g.5gb` | 1 | 1 | 7 | 最小单元 |
| A100 40 GB：`1g.10gb` | 1 | 2 | 4 | 显存加倍的 1g |
| A100 40 GB：`2g.10gb` | 2 | 2 | 3 | |
| A100 40 GB：`3g.20gb` | 3 | 4 | 2 | 两个共占 6 个计算 slice，剩 1 个无法使用 |
| A100 40 GB：`4g.20gb` | 4 | 4 | 1 | |
| A100 40 GB：`7g.40gb` | 7 | 8 | 1 | 整卡 |
| A100 80 GB / H100 80 GB：`1g.10gb` | 1 | 1 | 7 | |
| A100 80 GB / H100 80 GB：`1g.20gb` | 1 | 2 | 4 | |
| A100 80 GB / H100 80 GB：`2g.20gb` | 2 | 2 | 3 | |
| A100 80 GB / H100 80 GB：`3g.40gb` | 3 | 4 | 2 | |
| A100 80 GB / H100 80 GB：`4g.40gb` | 4 | 4 | 1 | |
| A100 80 GB / H100 80 GB：`7g.80gb` | 7 | 8 | 1 | 整卡 |

Table: MIG 的 profile 与合法组合

这张表与 GPU Operator v26.7.3 自带的默认 mig-parted 配置 `default-mig-parted-config` 里 `all-1g.5gb`（`"1g.5gb": 7`）、`all-3g.20gb`（`"3g.20gb": 2`）、`all-1g.10gb`（H100/A100 80 GB 为 `"1g.10gb": 7`）等条目一致。带 `+me` 后缀的 profile（如 `1g.5gb+me`）额外带上视频编解码等媒体引擎，本篇不涉及。

三条几何规则决定了什么组合合法：

1. **计算 slice 总数 ≤ 7，显存 slice 总数 ≤ 8**。`3g.20gb × 2` 用掉 6 个计算 slice 与全部 8 个显存 slice；两个实例只能从位置 0 和 4 起，中间位置 3 的计算 slice 没有显存可配，被浪费。这是核心问题里 `3g.20gb + 3g.20gb` 只能得到**两个**实例的原因。
2. **每个 profile 只能放在固定的位置**（placement）。GI 不是任意排列：`4g.20gb` 只能占前四个 slice，`3g.20gb` 有两个合法起点，`2g.10gb` 有三个。一张卡上先创建的 GI 会限制后续 GI 的可选位置，产生碎片。
3. **混合几何合法但受上述约束**。A100 40 GB 上 `3g.20gb + 2g.10gb + 1g.5gb`（6 计算 / 7 显存）和 `4g.20gb + 3g.20gb`（7 / 8）都合法；GPU Operator 的 `all-balanced` 配置在 80 GB 卡上用的是 `1g.10gb × 2 + 2g.20gb × 1 + 3g.40gb × 1`。

把 A100 40 GB 的 7 个计算 slice 与 8 个显存 slice 画成一排格子，几个常见几何的占位如下（placement 以 NVIDIA MIG 用户指南为准，此处为示意）：

![A100 40 GB 的 slice 与常见几何占位（示意）](/img/in-post/gpu-sharing-and-partitioning-mig-mps-hami-mig-geometry.svg)

### 2. 重新配置为什么要清空 GPU

MIG 的两级操作各有前提（以 NVIDIA MIG 用户指南为准）：

- **开关 MIG 模式**（`nvidia-smi -mig 1/0`）要求 GPU 上没有任何进程，包括 DCGM 这类占着驱动的守护进程。之后按架构不同：
  - **A100 / A30**：要重置 GPU 才生效，有些直通虚拟机里要重启虚拟机；设置写在卡上的 InfoROM 里，节点重启后还在。
  - **Hopper 及以后（H100、H200、B200）**：开启不需要重置 GPU；但设置只在驱动加载期间有效，节点重启或驱动模块重新加载后就没了。
- **创建 / 销毁 GI 与 CI** 要求受影响的 GI 上没有进程。理论上一张卡上有空闲位置时可以只增删一个 GI 而不动其他 GI；但 MIG Manager 采用的是"整卡几何"模型——一个配置名对应整张卡（或按 `devices` 列表选定的几张卡）的完整布局，切换配置就是把这些卡上的所有 GI 销毁重建，所以实际操作上要先把这些卡上的 Pod 全部驱逐。

**节点重启后**，两种架构上 GI 和 CI 都不保留，要重新创建。MIG Manager 的 Pod 起来后会读节点上的 `nvidia.com/mig.config` 标签，按它重新应用一遍（模式没开就先开，再建 GI），所以用标签管理的节点不需要人工补；手工用 `nvidia-smi` 切的，重启后要自己重来。

这决定了 MIG 在平台上的使用方式：**几何是提前规划的、按节点池固定的**，不是随每个 Pod 的请求动态调整的。一个节点池全部切成 `all-1g.10gb` 给小模型，另一个池 `all-3g.40gb` 给中等模型，第三个池不开 MIG 给训练。改布局是一次运维变更，要排空节点。HAMi 的动态 MIG 试图改变这一点（第五章第 5 节）。

### 3. K8s 接线：从节点标签到 `nvidia.com/mig-3g.20gb`

GPU Operator v26.7.3 把 MIG 的生命周期拆给三个组件：

![MIG 生命周期的三个组件](/img/in-post/gpu-sharing-and-partitioning-mig-mps-hami-mig-lifecycle.svg)

三个组件各管一段：

- **ClusterPolicy**：`spec.mig.strategy` 取 `none` / `single` / `mixed`，同时传给 GFD 与 device plugin；`spec.migManager.enabled` 打开 MIG Manager；`spec.migManager.config.name` 指定自定义的 mig-parted 配置 ConfigMap，注释写明不指定时 "MIG configuration will be dynamically generated from hardware"；`spec.migManager.config.default` 是节点没有 `nvidia.com/mig.config` 标签时的默认配置，只允许 `all-disabled` 或空。Helm values 里 `mig.strategy` 默认 `single`，`migManager.enabled` 默认 `true`，MIG Manager 镜像为 `k8s-mig-manager` v0.15.2。
- **节点标签**：GPU Operator 在容器工作负载模式下给 `nvidia.com/mig.capable=true` 的节点自动加 `nvidia.com/gpu.deploy.mig-manager=true`，MIG Manager DaemonSet 只落在这些节点上。用户写 `nvidia.com/mig.config=<配置名>` 选切法；MIG Manager 自己把进度写回 `nvidia.com/mig.config.state`，取值 `pending` / `rebooting` / `success` / `failed`（这个标签由 mig-parted 定义，GPU Operator 里没有它）。
- **配置名从哪来**：没有自定义 ConfigMap 时，MIG Manager v0.15.2 启动时按硬件生成配置：`all-disabled`、`all-enabled`、`all-balanced`，以及每个 profile 一条 `all-<profile>`；Operator 自带的 `default-mig-parted-config` 只在硬件发现不到 profile 时作回退。每个配置名都是一个可用的标签值，条目用 `device-filter` 按 PCI 设备 ID 区分 A100 40 GB / 80 GB / H100 / H200 / B200。
- **重配前要停的服务**：Operator 的 `default-gpu-clients` ConfigMap 列出重新配置前要停掉的宿主机服务（`nvidia-dcgm.service`、`dcgm-exporter.service` 等），MIG Manager 重配时先停它们。

device plugin（v0.20.2）把 GI 变成 K8s 资源，看 `migStrategy`：

- **`single`**：所有 MIG 设备都上报为 `nvidia.com/gpu`。要求节点上所有 MIG 设备属性完全一致（否则报 "more than one MIG device type present on node"），且不允许 MIG 卡与非 MIG 卡混在同一节点（"all devices on the node must be configured with the same migEnabled value"）。GFD 把 `nvidia.com/gpu.product` 改写为 `A100-SXM4-40GB-MIG-1g.5gb`、`gpu.count` 改为 GI 总数、`gpu.memory` 改为单个 GI 的显存，并加 `nvidia.com/gpu.slices.gi` / `slices.ci` / `multiprocessors` / `engines.*` 等标签。
- **`mixed`**：每种 profile 一个资源名，由下面这段决定：

  ```go title="k8s-device-plugin internal/rm/rm.go：AddDefaultResourcesToConfig 的 mixed 分支（节选）"
  return devicelib.VisitMigProfiles(func(p device.MigProfile) error {
      info := p.GetInfo()
      if info.C != info.G {
          return nil
      }
      resourceName := strings.ReplaceAll("mig-"+p.String(), "+", ".")
      return config.Resources.AddMIGResource(p.String(), resourceName)
  })
  ```

  `info.C != info.G` 跳过 CI 没有占满整个 GI 的 profile，所以 K8s 上只看得到"一个 GI 一个 CI"的实例；资源名是 `mig-` 加 profile 名、`+` 换成 `.`，这就是 `nvidia.com/mig-3g.20gb`、`nvidia.com/mig-1g.5gb.me` 的来源。GFD 为每种 profile 生成 `nvidia.com/mig-3g.20gb.count` 等一组标签，`nvidia.com/mig.strategy` 标出策略。
- 开了 MIG 的整卡不再作为 `nvidia.com/gpu` 上报（`migStrategy: none` 除外）。

`single` 与 `mixed` 的选择是平台侧的一个真实取舍：`single` 让用户继续写 `nvidia.com/gpu: 1`，不需要知道 MIG 的存在，但要求全节点统一几何，而且用户拿到的"一张卡"可能只有 5 GB 显存——他们要靠 `nodeSelector` 选 `gpu.product` 标签才能确定拿到什么；`mixed` 让请求显式（`nvidia.com/mig-3g.20gb: 1`），允许一个节点上混合几何，但每一种 profile 都是独立的配额与队列，容量规划要按 profile 做。

### 4. 训练为什么仍不用 MIG

MIG 实例之间能不能通信，以 NVIDIA MIG 用户指南和 NCCL 2.32.3 的文档为准：

- **GPU 到 GPU 的 P2P**：R570 驱动起，同一张卡上的实例之间支持；跨卡的实例之间、实例与没开 MIG 的卡之间不支持。
- **CUDA IPC**：跨 GI 不支持。
- **NCCL**：2.31 起**实验性**支持把多个 MIG 实例组成一个通信组。条件是每个 rank 用不同的实例、CUDA 驱动 13.0 以上、设 `NCCL_MNNVL_ENABLE=0`；文档写明只在 8 张卡、每张 7 个实例的规模上跑过 nccl-tests，没有在大规模上充分测试。

所以数据并行、[张量并行](# "tip: 把模型每一层的矩阵切到多张卡上一起算，每层都要在卡之间交换中间结果，靠 NCCL。TP=2 就是切到两张卡上。")、流水并行在 MIG 实例上已经不是完全跑不起来，但训练仍然用整卡：

- **切碎再拼回去没有收益**：同一张卡上的 7 个实例加起来，算力不超过整卡，却多出 rank 之间的通信；
- **跨卡变慢**：没有 P2P，卡间数据走不了 NVLink 直连，而多卡训练每一步都要在卡间交换梯度；
- **仍是实验性的**：不适合拿来跑几天几周的任务。

只需要 5 GB 显存的实验，单进程跑在一个 GI 里就好；要多个进程，就拿整卡。

MIG 节点池与训练节点池也因此要分开：一张开了 MIG 的卡不再作为整卡上报，混在训练池里只会让 gang scheduling（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）凑不齐卡。

### 5. 怎么查、怎么修

**怎么查**：

- **改了标签，切法没变**：先看 `nvidia.com/mig.config.state`，它是重配过程唯一能看到的进度：`pending` / `rebooting` 说明重配还没完成，`failed` 去看 MIG Manager Pod 的日志。再确认标签值是生成的或自定义的配置里的某个名字。
- **切好了，资源名不对**：`kubectl describe node` 看 `Capacity`。`single` 下是 `nvidia.com/gpu: <GI 总数>`，`mixed` 下是 `nvidia.com/mig-<profile>: <个数>`。device plugin 在 `single` 下起不来，日志里多半是上一节那两句一致性检查的报错。
- **卡上实际是什么切法**：宿主机或驱动容器里 `nvidia-smi mig -lgi` 列出 GI，`nvidia-smi -L` 列出每个 MIG 设备的 UUID。
- **故障有没有被关在实例里**：`DCGM_FI_DEV_XID_ERROR`（最近一次 Xid 的编号，dcgm-exporter 默认采集）按设备看，再对照同卡其他实例上的 Pod 有没有重启。

**怎么修**：

- 改切法前先 `kubectl drain` 节点，等 `mig.config.state` 变为 `success` 再 `uncordon`（第九章第 1 节）；
- 需要同节点混合几何（部分卡切、部分卡不切），用 `mixed` 策略，配置里按 `devices` 分组；
- 想让用户请求不变、又不想全节点统一几何，`single` 做不到，只能分节点池。

### 6. 小结

MIG 把一张卡在硬件上切成 GI，每个 GI 有自己的 SM、L2、显存与显存控制器，显存、算力、故障三条都隔离。代价来自"硬"：几何是枚举，`3g.20gb × 2` 浪费一个计算 slice；改几何要清空卡；跨卡的实例之间没有 P2P，NCCL 的支持还是实验性的，训练不切。K8s 上，节点标签 `nvidia.com/mig.config` 驱动 MIG Manager 切卡，device plugin 按 `single` / `mixed` 把每个 GI 报成设备。

## 四、时间片与 MPS：device plugin 的 `sharing` 配置

### 1. 配置模型：sharing 的三个字段

k8s-device-plugin v0.20.2 的配置文件有四段：`version: v1` 之下的 `flags`、`resources`、`sharing`、`imex`。共享相关的是 `sharing`，下面有 `timeSlicing` 和 `mps` 两个键，结构相同，每个键下面三个字段：

| 字段 | 含义 |
|---|---|
| `resources` | 要复制的资源列表。每项 `name`（如 `nvidia.com/gpu`，或 MIG 的 `nvidia.com/mig-1g.5gb`）和 `replicas`（每张卡报成几个，必须 ≥ 2）。还有 `rename` 和 `devices`（只复制部分卡）两个字段，但 v0.20.2 读配置时把 `rename` 和非 `all` 的 `devices` 忽略并打一行警告，**只能对节点上全部的卡统一复制** |
| `renameByDefault` | 为 `true` 时，复制出来的资源以 `<原名>.shared` 上报，如 `nvidia.com/gpu.shared`，让用户知道自己拿到的是共享访问权而非独占卡 |
| `failRequestsGreaterThanOne` | 为 `true` 时，一个容器请求超过 1 个共享资源，Pod 在节点上以 `UnexpectedAdmissionError` 失败，报错 "maximum request size for shared resources is 1"。时间片默认 `false`；MPS 没写这个字段时插件把它置为 `true` |

Table: device plugin 的 sharing 配置字段

README 建议打开 `failRequestsGreaterThanOne`：请求 2 个副本不会得到两倍算力，只是同一张卡的两份访问权。`timeSlicing` 和 `mps` 两个键同时写时，插件按 MPS 处理；README 的立场是两者互斥，不要同时写。

插件读到 `replicas: 4` 后怎么生成设备，看它的复制循环（节选）：

```go title="k8s-device-plugin internal/rm/device_map.go：updateDeviceMapWithReplicas 的复制循环"
for _, id := range ids {
	for i := 0; i < r.Replicas; i++ {
		annotatedID := string(NewAnnotatedID(id, i))
		original := oDevices[r.Name][id]
		replicatedDevice := Device{
			Device: pluginapi.Device{
				ID:       annotatedID,
				Health:   original.Health,
				Topology: original.Topology,
			},
			Paths:             original.Paths,
			Index:             original.Index,
			TotalMemory:       original.TotalMemory,
			ComputeCapability: original.ComputeCapability,
			Replicas:          r.Replicas,
		}
		devices.insert(name, &replicatedDevice)
	}
}
```

**说明**：

- 每个副本只有 `ID` 是新的：原 UUID 加副本序号，如 `GPU-aaaa::0` 到 `GPU-aaaa::3`。
- `Paths`（要交给容器的设备文件）、`Index`、`TotalMemory` 全部照抄原卡：4 个副本背后是同一个 `/dev/nvidia0`、同一份显存。没有任何字段记录"这个副本能用多少"，时间片没有隔离，在这里就定了。
- `Replicas` 记下副本总数，MPS 的控制守护进程后面靠它算每个客户端的上限（第 3 节）。

kubelet 看到的就是 4 倍数量的健康设备。分配时，默认的 `distributed` 策略把新请求摊到被用得最少的物理卡上；启动参数 `--shared-devices-allocation-policy=packed` 则先填满一张卡。

![时间片与 MPS 把一张卡上报成 4 个逻辑设备：物理卡、device plugin 的设备表、kubelet 的设备账](/img/in-post/gpu-sharing-and-partitioning-mig-mps-hami-replicas-device-map.svg)

**说明**：

- ① device plugin 为每张物理卡生成 4 个设备，ID 是原 UUID 加 `::0` 到 `::3`；除 ID 之外的字段都复制自原卡，所以 4 个设备背后是同一份显存、同一组 SM。
- ② kubelet 只看到 32 个健康的 `nvidia.com/gpu.shared`，它的账只有计数，不知道哪几个设备其实是同一张卡。
- ③ `Allocate` 把副本后缀去掉再交给容器运行时，容器拿到的是整张卡。时间片到此为止；MPS 另外挂上 pipe 目录，上限由 MPS server 按 1/4 均分。
- 图里 Pod a、Pod b 落在两张不同的卡上是 `distributed` 策略的结果；`packed` 会先把 `GPU-aaaa` 的 4 个副本发完。

### 2. 时间片：完整 ConfigMap

下面是一份可直接 `kubectl apply` 的 ConfigMap，配合 GPU Operator 使用时由 `ClusterPolicy.spec.devicePlugin.config` 的 `name` / `default` 引用；裸 Helm 部署时对应 chart 的 `config.name` / `config.default`：

```yaml title="时间片的 device-plugin-config ConfigMap"
apiVersion: v1
kind: ConfigMap
metadata:
  name: device-plugin-config
  namespace: gpu-operator
data:
  # 默认：不共享
  default: |-
    version: v1
    flags:
      migStrategy: none
  # 开发环境节点：每张卡 4 个时间片副本，改名为 nvidia.com/gpu.shared
  time-slicing-4: |-
    version: v1
    flags:
      migStrategy: none
    sharing:
      timeSlicing:
        renameByDefault: true
        failRequestsGreaterThanOne: true
        resources:
        - name: nvidia.com/gpu
          replicas: 4
```

```yaml title="ClusterPolicy 引用 device plugin 配置"
apiVersion: nvidia.com/v1
kind: ClusterPolicy
metadata:
  name: cluster-policy
spec:
  devicePlugin:
    enabled: true
    config:
      name: device-plugin-config
      default: default
  # ……其余字段（driver、toolkit、dcgmExporter 等）省略
```

哪个节点用哪份配置由节点标签 `nvidia.com/device-plugin.config=<键名>` 决定（README "Catalog of Labels"），例如 `kubectl label node dev-1 nvidia.com/device-plugin.config=time-slicing-4`。device plugin Pod 里有一个 `config-manager` 容器监听这个标签：标签一变，它把对应的配置写到插件读取的路径，再给插件进程发 `SIGHUP`，插件重新加载。生效后看 `kubectl describe node dev-1` 的这几行：

```text title="节点上与时间片有关的标签和容量（示例值：8 卡、每卡 4 个副本）"
Labels:    nvidia.com/gpu.replicas=4
           nvidia.com/gpu.sharing-strategy=time-slicing
Capacity:
  nvidia.com/gpu.shared:  32        # 8 × 4
```

`nvidia.com/gpu.sharing-strategy` 与 `nvidia.com/gpu.replicas` 是 GFD 在共享模式下追加的标签；若没有打开 `renameByDefault`（资源名仍是 `nvidia.com/gpu`），GFD 会给 `nvidia.com/gpu.product` 追加 `-SHARED` 后缀以示区别，改名后则不加。

三个要点，全部来自 README "Shared Access to GPUs" 一节（含 "With CUDA Time-Slicing"）：

1. **节点级生效**："the same sharing method is applied to all GPUs on a node. You cannot configure sharing on a per-GPU basis"。一台机器要么全部时间片，要么全部不。
2. **没有隔离**：plugin "simply creates 10 references to each GPU and indiscriminately hands them out"。显存、算力、故障域与第二章第 3 节描述的裸时间片完全相同。
3. **可叠在 MIG 上**：`resources[].name` 可以是 `nvidia.com/mig-1g.5gb` 这类 `mixed` 策略产生的资源，即一个 GI 再切成若干时间片副本。

### 3. MPS：ConfigMap 与控制守护进程

MPS 的配置形状与时间片相同，只是键换成 `mps`：

```yaml title="MPS 的 device-plugin-config ConfigMap"
apiVersion: v1
kind: ConfigMap
metadata:
  name: device-plugin-config
  namespace: gpu-operator
data:
  mps-4: |-
    version: v1
    flags:
      migStrategy: none
    sharing:
      mps:
        renameByDefault: true
        resources:
        - name: nvidia.com/gpu
          replicas: 4
```

不同的是背后多了一个进程，来自随 device plugin 一起部署的 `nvidia-device-plugin-mps-control-daemon` DaemonSet。宿主机上的 MPS 目录由 `ClusterPolicy.spec.devicePlugin.mps.root` 指定，默认 `/run/nvidia/mps`（插件侧对应 `flags.mpsRoot`）。这个守护进程启动时做四件事：

1. 用 `nvidia-smi -i <uuid> -c EXCLUSIVE_PROCESS` 把每张卡设为独占进程模式；
2. 以 `CUDA_MPS_PIPE_DIRECTORY` 等环境变量启动 `nvidia-cuda-mps-control -d`；
3. 对每张卡下发 `set_default_device_pinned_mem_limit <index> <总显存/replicas>M`：**每个客户端的显存上限是均分的**，没有按需分配；
4. 下发 `set_default_active_thread_percentage <100/replicas>`：算力也是均分。

显存上限是怎么算出来的：

```go title="k8s-device-plugin cmd/mps-control-daemon/mps/daemon.go：perDevicePinnedDeviceMemoryLimits"
func (m *Daemon) perDevicePinnedDeviceMemoryLimits() map[string]string {
	totalMemoryInBytesPerDevice := make(map[string]uint64)
	replicasPerDevice := make(map[string]uint64)
	for _, device := range m.Devices() {
		index := device.Index
		totalMemoryInBytesPerDevice[index] = device.TotalMemory
		replicasPerDevice[index] += 1
	}

	limits := make(map[string]string)
	for index, totalMemory := range totalMemoryInBytesPerDevice {
		if totalMemory == 0 {
			continue
		}
		replicas := replicasPerDevice[index]
		limits[index] = fmt.Sprintf("%vM", totalMemory/replicas/1024/1024)
	}
	return limits
}
```

**说明**：

- `m.Devices()` 是第 1 节复制出来的副本设备。同一张卡的副本 `Index` 相同，循环按 `Index` 数出每张卡有几个副本。
- 上限 = 整卡显存 ÷ 副本数，没有任何输入能让某个客户端多拿一点：MPS 的"均分"不是配置选项，而是算法本身。

容器这一侧，device plugin 的 `Allocate` 在响应里注入环境变量 `CUDA_MPS_PIPE_DIRECTORY`，并挂载 MPS 的 pipe 目录与 `/dev/shm`，容器内的 CUDA 运行时据此连接到宿主机的 MPS server。资源里含 MIG 设备时插件直接报错 "sharing using MPS is not supported for MIG devices"。

![MPS 在一台节点上：守护进程、pipe 目录、容器里的客户端与独占模式的卡](/img/in-post/gpu-sharing-and-partitioning-mig-mps-hami-mps-node.svg)

**说明**：

- ① 客户端容器从 `Allocate` 拿到两样东西：环境变量 `CUDA_MPS_PIPE_DIRECTORY=/mps/nvidia.com/gpu.shared/pipe`（中间一段是资源名，上面的 ConfigMap 开了 `renameByDefault`，所以带 `.shared`），以及宿主机 `/run/nvidia/mps` 下 pipe 目录和 `shm` 的挂载（`shm` 挂成容器里的 `/dev/shm`）。
- ② 容器里的 CUDA 运行时经 pipe 连到 MPS server；③ 连上之后，客户端直接向卡提交 kernel，不经过 server。卡在 `EXCLUSIVE_PROCESS` 模式下，不经 MPS 的进程打不开它。
- ④ 每客户端 20 GB、25% 是守护进程按 `replicas: 4` 均分后用 `set_default_*` 下发的。server 是单点，挂了同卡的四个客户端一起受影响；任何一个客户端的致命错误也会让四个一起退出。

三条边界，来自 README "With CUDA MPS"：

- "As of v0.15.0 of the device plugin, MPS support is considered experimental"（v0.20.2 README 原文）；
- "Sharing with MPS is currently not supported on devices with MIG enabled"；
- "the only supported resource available for MPS are `nvidia.com/gpu` resources and only with full GPUs"。

MPS 比时间片多出的是显存上限与 SM 比例；比 HAMi 少的是粒度（只能 1/N 均分）与灵活性（节点级、需要独占计算模式、开关要清空 GPU）。它在 K8s 上的位置比较尴尬：要隔离就直接上 MIG，要弹性就用 HAMi。它最适合的场景是**同一模型的多个相同副本**共卡——例如一张 H100 上跑四个 7B 服务副本，每个副本的显存与算力需求一样，均分正好。

### 4. 怎么查、怎么修

**怎么查**：

- **节点上没有 `nvidia.com/gpu.shared`**：先看节点标签 `nvidia.com/device-plugin.config` 的值是不是 ConfigMap 里的某个键，再看 device plugin Pod 里 `config-manager` 容器的日志，确认它读到了标签、写了配置。
- **Pod 以 `UnexpectedAdmissionError` 失败**：`kubectl describe pod` 里是 "maximum request size for shared resources is 1"，说明请求了不止 1 个共享资源，而 `failRequestsGreaterThanOne` 是 `true`。改成 1。
- **只想给部分卡配副本、或者改名，配置不生效**：v0.20.2 忽略 `rename` 和非 `all` 的 `devices`，插件日志里有一行警告。只能整节点统一，不同的配比放到不同的节点上。
- **MPS 没生效**：节点标签 `nvidia.com/mps.capable` 应为 `true`、`nvidia.com/gpu.sharing-strategy` 应为 `mps`；`nvidia-device-plugin-mps-control-daemon` 的 Pod 在不在这台节点上；宿主机上 `nvidia-smi -q -d COMPUTE` 看计算模式是不是 `Exclusive_Process`；容器里 `echo $CUDA_MPS_PIPE_DIRECTORY` 应有值。
- **有 Pod 绕过了 device plugin**：查谁在 `hostPath` 里挂了 `/dev/nvidia*`。

**怎么修**：

- 时间片和 MPS 下，vLLM 看到的是整卡显存，不设参数就会全部划走：每个服务手动把 `--gpu-memory-utilization` 压到 1/N 以下并留出余量；
- 不让 Pod 绕过 device plugin：Pod Security Standards 的 `baseline` 级别禁止 `hostPath` 卷，给推理服务的命名空间打上 `pod-security.kubernetes.io/enforce: baseline`；
- 开关 MPS、改 `replicas` 前先清空这台节点上的 GPU 负载。

### 5. 小结

时间片与 MPS 都是 device plugin 的 `sharing` 配置：把一张卡报成 N 个设备，节点级生效、对全部卡统一复制、两者互斥。时间片到此为止，没有任何隔离；MPS 多一个控制守护进程，把卡设成独占模式、按 1/N 给每个客户端下发显存上限与 SM 比例，越界的分配只让越界者失败，代价是只能均分、致命错误波及同卡全部客户端、仍是实验性。

## 五、HAMi：软件层的显存与算力配额

### 1. 请求模型

HAMi（Heterogeneous AI Computing Virtualization Middleware，CNCF 孵化项目）把一张 NVIDIA GPU 表达成五个资源。名称可以改，对应的键都在 chart `values.yaml` 的 `devices.nvidia` 下：

| 键（`devices.nvidia.*`） | 默认资源名 | 含义 |
|---|---|---|
| `resourceCountName` | `nvidia.com/gpu` | 需要几张物理卡（每张卡上一个 vGPU） |
| `resourceMemoryName` | `nvidia.com/gpumem` | 每张卡分给容器的显存，单位 MB |
| `resourceMemoryPercentageName` | `nvidia.com/gpumem-percentage` | 每张卡显存的百分比，与 `gpumem` 二选一 |
| `resourceCoreName` | `nvidia.com/gpucores` | 每张卡算力的百分比（0–100） |
| `resourcePriorityName` | `nvidia.com/priority` | 任务优先级，注入 `CUDA_TASK_PRIORITY` |

Table: HAMi 的五个资源

> [!WARNING] 旧的 values 键会让安装直接失败
>
> 资源名和切分参数只认 `devices.nvidia` 下的键。values 里还留着顶层的 `resourceName`、`resourceMem`、`resourceCores`，或者 `devicePlugin.deviceSplitCount`、`devicePlugin.deviceMemoryScaling` 这类写法时，chart 渲染会报错退出，错误信息逐条列出该换成哪个键。升级前先用 `helm template` 渲染一遍自己的 values。

一个完整的、按显存共卡的 vLLM Pod（第九章的 `svc-a`，一张 A100 40 GB 上给它 16000 MB 和 40% 算力）：

```yaml title="按显存共卡的 vLLM Pod"
apiVersion: v1
kind: Pod
metadata:
  name: svc-a
  annotations:
    hami.io/gpu-scheduler-policy: binpack      # 可选：卡内优先装满
spec:
  containers:
  - name: vllm
    image: vllm/vllm-openai:v0.35.0
    args:
    - --model=Qwen/Qwen2.5-3B-Instruct
    - --max-model-len=8192
    - --gpu-memory-utilization=0.9
    - --port=8000
    ports:
    - containerPort: 8000
    resources:
      limits:
        nvidia.com/gpu: 1            # 一张物理卡上的一个 vGPU
        nvidia.com/gpumem: 16000     # 单位 MB
        nvidia.com/gpucores: 40      # 40% 算力
```

请求语义与 device plugin 的 `replicas` 有本质区别：时间片 / MPS 的"副本"是**均分**（1/N），HAMi 的 `gpumem` 是**按需**——一张 80 GB 卡可以放一个 24 GB 加一个 50 GB 的服务，调度器按剩余显存而非剩余副本数做决定。

### 2. 拦截层：`libvgpu.so`

#### 2.1 注入：把 `libvgpu.so` 放进容器

HAMi 在容器内强制显存与算力上限的方式是 **CUDA 驱动 API 拦截**。核心库 `libvgpu.so` 来自独立仓库 HAMi-core，HAMi 主仓库把它作为子模块引入，自己负责**注入**：HAMi 的 device plugin 在 `Allocate` 时（非 MIG 模式）给容器加三样东西：

- 环境变量：`CUDA_DEVICE_MEMORY_LIMIT_<i>=<gpumem>m`（每张分配到的卡一个）、`CUDA_DEVICE_SM_LIMIT=<gpucores>`、`CUDA_DEVICE_MEMORY_SHARED_CACHE=<路径>`（本容器的用量记账文件，每个容器一份，宿主机目录是 `<hookPath>/vgpu/containers/<Pod UID>_<容器名>/`）；`deviceMemoryScaling > 1` 时加 `CUDA_OVERSUBSCRIBE=true`；`gpuCorePolicy` 不是 `default` 时加 `GPU_CORE_UTILIZATION_POLICY=<策略>`（见下文）；
- 挂载：宿主机的 `libvgpu.so` 挂到容器 `<hookPath>/vgpu/libvgpu.so`（`hookPath` 即 chart 的 `global.gpuHookPath`，默认 `/usr/local`），记账目录与 `/tmp/vgpulock`；默认还把上限写成一个文件，只读挂到 `/overrideEnv`（`devices.nvidia.limitDelivery: file`），让 SSH、cron 这类没有继承容器环境变量的进程也受限；
- **`/etc/ld.so.preload`**：插件把一个只有一行 `/usr/local/vgpu/libvgpu.so` 的 `ld.so.preload` 挂进容器。

`ld.so.preload` 有两种情况不挂，这时容器里没有拦截层：

- 容器显式设了 `CUDA_DISABLE_CONTROL=true`；
- 容器分到的每张卡都是**整卡**：显存是整卡的量，`gpucores` 没写或是 100，节点也没有超卖。没有配额要执行，插件自己注入 `CUDA_DISABLE_CONTROL=true`，省掉拦截的开销和兼容风险，用量由 vGPUmonitor 改从 [NVML](# "tip: NVIDIA Management Library，NVIDIA 的管理库，nvidia-smi 就建在它上面：查显存、利用率、进程，也能开关 MIG。") 读。这个行为由 `devicePlugin.monitor.disableHAMiCoreForWholeGPU` 控制，默认 `true`；容器自己写了 `CUDA_DISABLE_CONTROL=false` 时仍然挂。

挂上之后，容器里任何进程加载 `libcuda.so` 时，`libvgpu.so` 已先被动态链接器预加载。它导出同名的 CUDA 驱动 API 符号，应用的调用先到它这里：

```mermaid
%% 图：一次 CUDA 调用在 HAMi 容器里的路径：ld.so.preload 装入 libvgpu.so，cuMemAlloc 查显存配额，cuLaunchKernel 按利用率节流
flowchart TB
    app["<b>容器内进程（vLLM / PyTorch）</b><br/>调用 cuMemAlloc、cuLaunchKernel、cuMemGetInfo"]
    preload["动态链接器读 /etc/ld.so.preload<br/>= /usr/local/vgpu/libvgpu.so"]
    vgpu["<b>libvgpu.so（HAMi-core）</b><br/>导出与 libcuda 同名的驱动 API 符号"]
    memchk{"cuMemAlloc：累计用量 +<br/>本次 ≤ CUDA_DEVICE_MEMORY_LIMIT_i ?"}
    oom["返回 CUDA_ERROR_OUT_OF_MEMORY<br/>只有本容器失败，邻居无感"]
    smchk{"cuLaunchKernel：限制已打开且<br/>利用率超过 CUDA_DEVICE_SM_LIMIT ?"}
    throttle["延迟提交（节流）"]
    query["cuMemGetInfo：按配额改写返回值<br/>vLLM 看到的总显存 = gpumem"]
    cache[("CUDA_DEVICE_MEMORY_SHARED_CACHE<br/>本容器的用量记账文件")]
    libcuda["<b>真实 libcuda.so → 驱动 → GPU</b><br/>（时间片轮转，故障域仍是整卡）"]

    app --> preload --> vgpu
    vgpu --> memchk
    vgpu --> smchk
    vgpu --> query
    memchk -- "否" --> oom
    memchk -- "是" --> libcuda
    smchk -- "是" --> throttle --> libcuda
    smchk -- "否" --> libcuda
    query --> libcuda
    memchk -. "读写累计用量" .-> cache

    classDef hook fill:#fff3e0,stroke:#ef6c00;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef real fill:#e8f5e9,stroke:#2e7d32;
    classDef appc fill:#e3f2fd,stroke:#1565c0;
    class preload,vgpu,memchk,smchk,query,throttle,cache hook;
    class oom bad;
    class libcuda real;
    class app appc;
```

`ld.so.preload` 没挂时，图中橙色的拦截层就不存在，容器直接看到整卡。所以在共卡的容器里手动设 `CUDA_DISABLE_CONTROL=true` 等于取消配额：它只适合临时调试，也说明限制完全依赖预加载生效。

#### 2.2 显存：分配时检查，查询时改写

- **分配**：在 `cuMemAlloc`、`cuMemCreate`（先保留虚拟地址、再提交物理页的那条路，vLLM 的 KV cache 默认走它）上检查累计用量，超过 `CUDA_DEVICE_MEMORY_LIMIT` 就返回 OOM 错误。
- **查询**：`cuMemGetInfo` 的总量改写成配额，空闲量改写成配额减去已用。所以上面的 Pod 里，vLLM 的 `--gpu-memory-utilization=0.9` 是相对 16000 MB 算的，不是相对 40 GB。

#### 2.3 算力：邻居活跃时才节流

算力限制做在 kernel 提交路径上：利用率超过 `CUDA_DEVICE_SM_LIMIT` 时，延迟后续提交。什么时候节流，由 `gpuCorePolicy`（chart 的 `devices.nvidia.gpuCorePolicy`）决定：

| 取值 | 什么时候限制 |
|---|---|
| `default`（默认） | 只在同一张卡上有同级或更高优先级的其他容器活跃时限制 |
| `force` | 总是限制，邻居空闲时也到不了 `gpucores` 以上 |
| `disable` | 从不限制 |

Table: HAMi 的 gpuCorePolicy 三种取值

「邻居活跃」由节点上的 vGPUmonitor 判断（它是 HAMi device plugin DaemonSet 里的一个容器）。每个容器有一份共享记账区，就是前面 `CUDA_DEVICE_MEMORY_SHARED_CACHE` 指向的那个文件，拦截库和 vGPUmonitor 都能读写。两边只靠其中两个字段配合：

- `recentKernel`：拦截库每次提交 kernel 时写成 2，表示「我刚用过卡」；
- `utilizationSwitch`：vGPUmonitor 写，1 表示要节流，0 表示放行；拦截库提交 kernel 时按它决定要不要等。

两个容器共卡时，前后两轮的变化如下：

![HAMi 的共享记账区：两个容器前后两轮，recentKernel 与 utilizationSwitch 怎样变](/img/in-post/gpu-sharing-and-partitioning-mig-mps-hami-hami-shared-region.svg)

**说明**：

- 第 1 轮两个容器都活跃，同优先级的计数是 2，两边都打开限制，各回到自己的份额。
- 第 2 轮 `svc-b` 已经停了，计数只剩 `svc-a` 自己的 1，限制关掉。这就是默认策略下 `gpucores: 40` 的容器在邻居空闲时能用满整卡的原因。
- `recentKernel` 从 2 开始减，要连续两轮没有提交才减到 0。一轮 5 秒，所以邻居停下来之后，限制过几秒到十秒才放开。

对应的代码是 vGPUmonitor 每 5 秒调用一次的 `Observe`，它分两遍走一遍本节点所有容器：

```go title="HAMi cmd/vGPUmonitor/feedback.go：Observe（节选）"
for _, c := range containers {
	recentKernel := c.Info.GetRecentKernel()
	if recentKernel > 0 {
		recentKernel--
		if recentKernel > 0 {
			for i := range c.Info.DeviceMax() {
				// ……跳过无效设备
				uuid := c.Info.DeviceUUID(i)
				p := c.Info.GetPriority()
				// ……p < 0 时跳过；utSwitchOn[uuid] 没建过就先建
				utSwitchOn[uuid][p]++
			}
		}
		c.Info.SetRecentKernel(recentKernel)
	}
}
for idx, c := range containers {
	priority := c.Info.GetPriority()
	// ……CheckBlocking：更高优先级活跃时暂停本容器
	if CheckPriority(utSwitchOn, priority, c) {
		c.Info.SetUtilizationSwitch(1)
	} else {
		c.Info.SetUtilizationSwitch(0)
	}
}
```

```go title="HAMi cmd/vGPUmonitor/feedback.go：CheckPriority"
func CheckPriority(utSwitchOn map[string]UtilizationPerDevice, p int, c *nvidia.ContainerUsage) bool {
	for i := range c.Info.DeviceMax() {
		uuid := c.Info.DeviceUUID(i)
		counts, ok := utSwitchOn[uuid]
		if ok {
			for priority, count := range counts {
				if priority < p && count > 0 {
					return true
				}
			}
			if counts[p] > 1 {
				return true
			}
		}
	}
	return false
}
```

**说明**：

- 第一遍把每个容器的 `recentKernel` 减一，减完仍大于 0 的计入 `utSwitchOn[卡][优先级]`：这张卡上、这个优先级有几个活跃容器。
- 第二遍由 `CheckPriority` 对每张卡看两件事：编号比自己小的优先级（更高优先级）有没有活跃容器；和自己同优先级的活跃容器是不是多于 1 个（这个数包含自己）。任一成立就打开限制。
- `CheckBlocking` 管的是优先级：更高优先级（`nvidia.com/priority`）的容器活跃时，把低优先级容器的 `recentKernel` 写成 -1，拦截库看到负数就停在提交前等，直到它被写回 0。
- `force` 与 `disable` 不看这个开关：总是限制、从不限制。

> [!WARNING] 共卡的服务都要写 gpucores
>
> 拦截库发现 `gpucores` 没写、是 0 或 100 时直接放行，连 `recentKernel` 也不写。这样的容器自己不受限，也不会被算作活跃的邻居：和它同卡的服务会以为卡是空的，跟着放开限制，两边就抢起来了。上面的暂停对它同样不起作用。

#### 2.4 软件拦截管得住什么

- 它是**软件层、用户态**的限制。显存上限是"分配时拒绝"，不是硬件保护——一个进程若绕过 CUDA 驱动 API（静态链接、直接 ioctl）就不受限。对于用标准 CUDA 运行时的推理引擎，这在实践中足够。
- 显存 OOM 被**限制在越界的容器内**：它自己的 `cudaMalloc` 失败，邻居不受影响。这是 HAMi 相对时间片最重要的改进。
- 算力份额是**节流**而非分区：默认策略下，`gpucores: 40` 的容器在邻居空闲时可以用满整卡，邻居一活跃就回到 40%；`force` 策略下邻居空闲时也到不了 40% 以上。带宽与 L2 不切，邻居忙时照样要分。
- **故障域仍是整卡**：拦截库管不住 Xid。一个容器触发 GPU 重置，同卡所有容器一起死。

> [!NOTE] Java 经验参照：限一下就能超卖，紧张时再挤一挤
>
> cgroup 的 `cpu.shares` 是相对权重：邻居闲着时你可以用满整台机器，大家都忙时按权重分。靠这条，一台机器塞下 `-Xmx` 之和远超物理内存的几个 JVM 是常态。GPU 这边要分两头看。
>
> **算力侧部分相似**：HAMi 默认策略下，邻居空闲时可以用满整卡，邻居一忙就回到 `gpucores` 的份额；但这个份额是上限而不是权重，`force` 策略下邻居空着也到不了。MIG 更彻底，切走的 SM 就是切走了，一个 GI 空闲时它的资源就闲着。**显存侧完全不成立**：没有"回收"这个动作，所以超卖的后果不是"紧张时慢一点"，而是第二个进程直接起不来。planning 的方式因此不一样——CPU 上按峰值的一个分位数规划，显存上只能按确定要用的那个数加起来不超过 1。

### 3. 调度：scheduler extender

按显存选卡需要调度器知道每张卡的剩余显存，kube-scheduler 不知道。HAMi 用 **scheduler extender**（kube-scheduler 在过滤和绑定时回调的一个外部 HTTP 服务）补上：

![HAMi scheduler extender 的链路](/img/in-post/gpu-sharing-and-partitioning-mig-mps-hami-hami-chain.svg)

1. **MutatingWebhook**：Pod 提交后，检测到 `nvidia.com/gpu*` 资源 → 改 `schedulerName` 为 `hami-scheduler`。chart 默认 `scheduler.forceOverwriteDefaultScheduler: true`，所以原本写着 `default-scheduler` 的 Pod 也会被改；显式指定了其他调度器的 Pod 不动。
2. **kube-scheduler**（hami-scheduler Pod 内附带一个，`kubeScheduler.enabled`）：常规过滤 → 调 extender 的 filter 与 bind。
3. **extender Filter**：
   - 从节点注解 `hami.io/node-nvidia-register` 读每张卡的总显存 / 总算力 / 型号
   - 从已调度 Pod 的注解累加每张卡的已用显存与算力
   - 对每个节点逐卡试装 → 通过则打分
   - 选出最高分节点后写 Pod 注解 `hami.io/vgpu-node` 与 `hami.io/vgpu-devices-to-allocate`、`hami.io/vgpu-devices-allocated`
4. **extender Bind**：先对节点加锁（`hami.io/mutex.lock` 注解），写 Pod 注解 `hami.io/bind-phase=allocating`，再调 API 绑定。
5. **节点上 HAMi device plugin 的 Allocate**：读 `hami.io/vgpu-devices-to-allocate` 得知该给哪张卡多少显存 → 注入环境变量与挂载；成功后 `bind-phase` 置 `success`，释放节点锁。

这条链路上"每张卡还剩多少"的账分散在注解、调度器内存和容器里，用第九章 `hami/pod.yaml` 的两个服务（16000 MB / 40% 与 20000 MB / 60%，同一张 A100 40 GB）画出来：

![HAMi 的每卡账本：节点注解、Pod 注解、调度器里的 DeviceUsage 与容器里的环境变量](/img/in-post/gpu-sharing-and-partitioning-mig-mps-hami-hami-ledger.svg)

**说明**：

- ① 总量来自节点注解，每张卡一条：`count` 是 `deviceSplitCount`（这里是 10，每张卡最多分给几个容器），`devmem` 是卡的显存 MB 数（40 GB 卡是 40960）。
- ② 已用量来自 Pod 注解：每个已调度的 Pod 带一条 `UUID,类型,显存,算力`。每次 Filter 都把它们累加成内存里的每卡用量，调度器自己不落盘。
- 图中这张卡已用 36000 MB、算力 100%，第三个请求 13000 MB 的服务在逐卡试装时不通过。
- ③ 节点上的 device plugin 按同一条 Pod 注解给容器注入上限。调度器的账管"能不能放"，容器里的拦截库管"放进去之后不越界"，两边的数出自同一条注解。

打分有两级，各有 `binpack`（先装满）/ `spread`（摊开）两种策略：

- **节点级**（`nodeSchedulerPolicy`，默认 `binpack`）：把节点上已用的卡数比例、算力比例、显存比例相加乘以权重；`binpack` 选分高的（装满一台再开下一台），`spread` 选分低的。
- **卡级**（`gpuSchedulerPolicy`，默认 `spread`）：在节点内决定用哪张卡；除 `binpack` / `spread` 外还有 `topology-aware`（多卡请求时按 NVLink 拓扑选组合）、`mutex`（只用空闲卡）、`numa`。

默认组合"节点 binpack + 卡 spread"的含义是：集群层面尽量把共享负载集中到少数节点，把整卡留给训练；节点内部把负载摊到各卡，减少单卡上的争抢。Pod 可以用注解 `hami.io/node-scheduler-policy` 与 `hami.io/gpu-scheduler-policy` 覆盖，也可以用 `nvidia.com/use-gputype` / `nvidia.com/nouse-gputype` / `nvidia.com/use-gpuuuid` 限定卡型与 UUID。

### 4. 与官方 device plugin 互斥

HAMi 自带的 device plugin（从 NVIDIA 插件分叉）向 kubelet 注册的资源名就是 `nvidia.com/gpu`，数量为物理卡数 × `deviceSplitCount`（chart 默认 10）。kubelet 对同一个资源名只接受一个 device plugin，后注册者覆盖先注册者，所以 **HAMi 的 device plugin 与 NVIDIA 官方 device plugin 不能在同一节点上同时运行**。

和 GPU Operator 一起用时，分工是 Operator 继续管驱动、Container Toolkit、DCGM，HAMi 管设备上报与调度：

- **HAMi 落在哪些节点**：chart 的 `devicePlugin.nvidiaNodeSelector`，默认 `gpu: "on"`。
- **官方插件让出这些节点**：给节点打 `nvidia.com/gpu.deploy.device-plugin=false`，Operator 只在这个标签缺失时才补成 `true`，不会改回来；整个集群都用 HAMi，就设 `ClusterPolicy.spec.devicePlugin.enabled=false`。
- **共卡的 Pod 要走 nvidia 运行时**：HAMi 默认用环境变量把卡交给容器运行时（`devices.nvidia.deviceListStrategy: envvar`），而 Operator 的 CDI 模式不把 nvidia 设成默认运行时。把 `devices.nvidia.runtimeClassName` 设为 `nvidia`，webhook 会给没写 `runtimeClassName` 的 GPU Pod 补上。
- **标签**：GFD 的 `nvidia.com/gpu.count` 等标签在 HAMi 节点上不再由官方栈维护。

### 5. 动态 MIG：按 Pod 的请求现切实例

HAMi 还有一种**动态 MIG** 模式：不用拦截库，按 Pod 的请求现切 GI。它要解决的是第三章第 2 节的问题，不必为换几何而排空节点。

- **打开**：在节点配置（`devicePlugin.nodeConfiguration.config`）里给节点设 `operatingmode: mig`；
- **请求**：Pod 仍然写 `nvidia.com/gpu` 加 `nvidia.com/gpumem`，再加注解 `nvidia.com/vgpu-mode: mig` 表示只去 MIG 节点。

一个实例的一生：

1. **选位置**：调度器在 `devices.nvidia.migProfileAllowlist` 允许的 profile（chart 默认列出 A30 / A100 / H100 / H200 / B200 等型号）里，选显存够用、还有合法位置的最小一个，把 GPU、profile 与位置写进 Pod 注解 `hami.io/vgpu-mig-allocations`。
2. **复用或创建**：device plugin 在 `Allocate` 时先看这个位置上有没有同规格的空闲实例，有就直接复用；没有才创建 GI / CI。
3. **留作缓存**：Pod 结束后实例不销毁，只标为空闲。
4. **让位时销毁**：新 Pod 选中的位置与空闲实例重叠时，才销毁挡路的那几个，再创建新的。

![HAMi 动态 MIG：新 Pod 到来前后，slice 上哪些实例在用、空闲保留、被销毁](/img/in-post/gpu-sharing-and-partitioning-mig-mps-hami-dynamic-mig-slices.svg)

**说明**：

- ① 空闲保留的实例不算占位，调度器当它们不存在，所以 4–7 都能选。
- ② 真正动手的是节点上的 device plugin，只销毁挡路的两个；在用的 `3g.20gb` 全程没有被碰到，它上面的 Pod 不用驱逐。这是它和 MIG Manager 整卡重建的差别。
- ③ 节点上没有 Pod 时，`nvidia-smi mig -lgi` 仍可能列出实例，那是留着待复用的，不是泄漏。

它不改变 MIG 的硬件约束：

- 碎片仍会让大 profile 放不下，HAMi 不会搬动正在用的实例；
- 开关 MIG 模式的要求不变（A100 / A30 要重置 GPU，见第三章第 2 节），首次转换前要排空；
- **MIG Manager 与 HAMi 动态 MIG 不能管同一张卡**，迁移时要先停掉 MIG Manager 对目标节点的 reconcile。

### 6. 怎么查、怎么修

**怎么查**：

- **Pod 一直 Pending**：`kubectl get pod <名字> -o jsonpath='{.spec.schedulerName}'` 应是 `hami-scheduler`；节点上有没有 `hami.io/node-nvidia-register` 注解（没有说明 HAMi 的 device plugin 没落到这台节点，多半是缺 `gpu=on` 标签）；再看 hami-scheduler Pod 的日志里 Filter 为什么没通过。
- **两个 Pod 落在哪张卡上**：Pod 注解 `hami.io/vgpu-devices-allocated` 里是 `UUID,类型,显存,算力`（第九章第 2 节）。
- **OOM 还在蔓延**：容器里 `env | grep CUDA_DEVICE_MEMORY_LIMIT` 应有值，`cat /etc/ld.so.preload` 应是 `libvgpu.so` 那一行。缺了先看这个容器分到的是不是整卡（整卡默认不挂，插件会注入 `CUDA_DISABLE_CONTROL=true`）；不是整卡，就是 Pod 自己设了这个变量。
- **vLLM 的预留不对**：容器里 `torch.cuda.mem_get_info()` 返回的总量就是 vLLM 计算预留的基数，HAMi 下应约等于 `gpumem`。
- **延迟随邻居波动**：容器里 `env | grep -E 'CUDA_DEVICE_SM_LIMIT|GPU_CORE_UTILIZATION_POLICY'` 看份额和策略（后者只在策略不是 `default` 时注入）；再把服务的 P99 与这张卡的 `DCGM_FI_PROF_DRAM_UTIL_RATIO`（显存接口忙碌的时间占比，dcgm-exporter 默认采集）放在一起看，同涨说明是带宽之争，`gpucores` 管不了。

**怎么修**：

- 对延迟敏感的服务给更大的 `gpucores`，或用 `nvidia.com/priority` 提高优先级；带宽之争只能把峰值重合的服务拆到不同的卡，或者换 MIG；
- 显存还有余、却放不下新 Pod：看是不是 `deviceSplitCount` 的位置用完了；
- 升级 HAMi 前对照 HAMi-core 的兼容说明确认 CUDA 版本。

### 7. 小结

HAMi 让每个 Pod 按 MB 写显存配额、按百分比写算力份额：webhook 把 Pod 交给自己的调度器扩展，扩展按每张卡的剩余显存选卡并写进注解，节点上的 device plugin 照注解注入上限并预加载 `libvgpu.so`，拦截库在分配时拒绝越界、在查询时按配额改写总量，算力按 `gpuCorePolicy` 节流（默认只在邻居活跃时）。显存 OOM 被关在越界的容器里，但带宽与 L2 不切，故障域仍是整卡。它与官方 device plugin 互斥。动态 MIG 模式不用拦截库，按请求现切 GI，隔离回到硬件级。

## 六、切分对引擎的影响

### 1. 1/7 的实例不等于 1/7 的吞吐

一个 MIG `1g.5gb` 实例拿到 A100 的 1/7 SM、1/8 显存、1/8 显存带宽、1/8 L2。一个推理服务在它上面的吞吐是整卡的几分之一，取决于服务的瓶颈在哪里：

- **decode 阶段是 memory-bound**：每生成一个 token 要把全部权重从显存读一遍，时间 ≈ 权重字节数 ÷ 显存带宽。在 1/8 带宽的实例上，单请求的每 token 延迟约为整卡的 8 倍。同一个模型切成 7 份来跑，总吞吐也不会更高，见下面的算式。
- **prefill 阶段是 compute-bound**：长 prompt 的首 token 延迟由 SM 算力决定，1g 实例约为整卡的 1/7。一个 prompt 很长、输出很短的服务（[RAG](# "tip: Retrieval-Augmented Generation，检索增强生成：先检索出相关文档拼进 prompt，再让模型回答，所以 prompt 往往很长。") 摘要、分类）切到 1g 上 [TTFT](# "tip: Time To First Token，从请求到达到返回第一个 token 的时间，主要由 prefill 决定。") 会差 7 倍，很难接受。
- **显存是硬门槛**：模型权重 + 最小 KV cache 放不进 5 GB 就什么都谈不上。7B 模型 FP16 权重 14 GB，在 A100 40 GB 上至少要 `3g.20gb`；INT4 量化后约 4 GB 可勉强进 `1g.5gb`，但 KV cache 几乎没有空间，并发只能是个位数。

把 7 个请求放在整卡上一起跑，和切成 7 个 `1g.5gb`、每个实例跑 1 个请求，decode 的总吞吐差多少？设权重 W、整卡带宽 B：

| | 整卡，批大小 7 | 7 个 `1g.5gb`，各批大小 1 |
|---|---|---|
| 生成一步 | 权重读 1 遍，7 个请求共用 | 每个实例各读 1 遍自己的权重 |
| 一步的时间 | W ÷ B | W ÷ (B ÷ 8) = 8W ÷ B |
| 一步得到的 token | 7 | 7 × 1 = 7 |
| 总吞吐 | 7B ÷ W | 7B ÷ 8W |
| 代入 7B INT4（W = 4 GB）、A100 40 GB（B = 1555 GB/s） | 一步 2.6 ms，约 2700 token/s | 一步 20.6 ms，约 340 token/s |

Table: 同一个模型用整卡跑与切成 7 份跑的 decode 总吞吐（按带宽推算的上限，非实测）

**说明**：

- 整卡是切开后的 **8 倍**：7 个实例把同一份权重读了 7 遍，还有 1/8 的带宽没人用（7 个计算 slice 只配了 7 个显存 slice）。
- 所以切分**不提高同一个模型的总吞吐**。它的收益在另一种情形：几个不同的服务各自都吃不满整卡，切开后共用一张卡，互不影响。
- 这个算式只在 decode 受带宽限制时成立。批很大、瓶颈转到算力时，7 个实例合起来的 SM 与整卡相同，差距会缩小。

对 `3g.20gb` 的推演类似：3/7 的 SM，但 4/8 的带宽——decode 只慢到整卡的一半左右，prefill 慢到 3/7。**profile 的显存 slice 与计算 slice 比例不同**，是选 profile 时容易忽略的一点：`3g.20gb` 对 decode 密集的对话服务比对 prefill 密集的服务更划算。

HAMi 与 MPS 的情况不同，它们不切带宽与 L2：

- **HAMi**：邻居空闲时不节流（默认策略），两个阶段都接近整卡。邻居活跃时，`gpucores: 40` 靠推迟 kernel 提交把容器压到 40% 的时间，decode 的 kernel 一样被推迟，所以两个阶段都约为整卡 ÷ 0.4 = 2.5 倍的延迟。
- **MPS**：限制的是同时占用的 SM 数，prefill 受它限制；decode 等的是显存，邻居空闲时接近整卡，邻居也在 decode 时两边分带宽。

HAMi 在推理场景总吞吐通常高于 MIG，原因是邻居空闲时它的算力和带宽可以借用，MIG 的不能；延迟波动更大也是同一个原因：邻居一忙，借来的就要还回去。

把各方案拿到的资源份额与两个阶段的瓶颈对上（A100 40 GB，定性推演，非实测）：

| 方案 | SM 份额 | 显存带宽 / L2 份额 | 显存上限 | prefill（compute-bound）延迟 ≈ | decode（memory-bound）每 token 延迟 ≈ | 邻居忙时的波动 |
|---|---|---|---|---|---|---|
| MIG `1g.5gb` | 1/7（固定） | 1/8（固定） | 5 GB（硬） | 整卡 × 7 | 整卡 × 8 | 无 |
| MIG `3g.20gb` | 3/7（固定） | 4/8（固定） | 20 GB（硬） | 整卡 × 7/3 | 整卡 × 2 | 无 |
| HAMi `gpucores: 40`（默认策略） | 邻居空闲时不限<br/>邻居活跃时 ≤ 40% | 整卡（不切，与邻居共享） | `gpumem`（软） | 邻居空闲时 ≈ 整卡<br/>邻居忙时 ≈ 整卡 × 2.5 | 邻居空闲时 ≈ 整卡<br/>邻居忙时 ≈ 整卡 × 2.5 | 节流生效，带宽与 L2 也被邻居分走 |
| MPS `replicas: 2` | ≤ 50%（上限） | 整卡（共享） | 1/2（软） | 整卡 × 2 | 邻居空闲时 ≈ 整卡<br/>邻居也在 decode 时 ≈ 整卡 × 2 | 带宽与 L2 被邻居分走时上升 |
| 时间片 `replicas: 2` | 轮转，无保证 | 轮到时整卡 | 无 | 随邻居 | 随邻居 | 最大，含 context 切换抖动 |

Table: 各共享方案的资源份额与两个阶段的延迟

表里 MIG 两行的 SM 与带宽份额**不成比例**（`3g.20gb` 是 3/7 对 4/8），HAMi / MPS 的带宽列是"整卡"——前者决定了同一 profile 对 prefill 密集与 decode 密集的服务划算程度不同，后者说明带宽没有切开：邻居空闲时能借用，邻居忙时要分。

### 2. 几个 vLLM 先后启动，显存怎样分完

vLLM 启动时就把 KV cache 一次划定，之后不再归还。它按多大的显存去划，要看两件事：参数怎么设，容器看到多少显存。

v0.35.0 在 CUDA 上默认用**可扩展 KV cache**：先只保留一段虚拟地址，等权重加载、预热和 CUDA graph 捕获都做完，再按卡上实际剩下的显存提交物理页。提交多少：

- KV cache = min（总显存 × 比例 − 已占用，空闲显存 − 余量）− 临时峰值
- **比例**是 `--gpu-memory-utilization`，不设时按 1.0 算；
- **已占用**是本进程的权重和常驻部分（CUDA context、CUDA graph 等）；
- **余量** = max（1 GB，0.75 × 临时峰值），留给之后的临时分配。

拿时间片下的三个服务代进去：一张 A100 40 GB，三个 Qwen2.5-3B-Instruct（FP16 权重 6.2 GB），常驻部分和临时峰值各假设 1.0 GB。

![时间片下三个 vLLM 先后启动，40 GB 显存怎样分完](/img/in-post/gpu-sharing-and-partitioning-mig-mps-hami-vllm-start-memory.svg)

**说明**：

- 图里的数由上面的公式推算，不是实测；GB 与 GiB 没有细分。
- **都不设参数**：第一个启动的把卡占到只剩 2.0 GB，后两个连权重都装不下。谁先启动谁活。
- **各设 0.3**：每个常驻 11.0 GB，三个都能起来，空着的 7.0 GB 没有归属。任何一个进程都可以把它分走，之后别人的临时分配就会失败。
- 0.3 是每个服务自己写在启动参数里的，没有人强制。只要有一个忘了设，就回到做法一。

> [!NOTE] 另一种定大小的做法：按估计
>
> 驱动不支持虚拟内存管理，或者显式关掉可扩展 KV cache 时，vLLM 在启动时按比例预留，不设参数按 0.92 算。这种做法会先检查空闲显存，不够就直接抛 `ValueError` 退出；默认的做法不检查，后启动的服务要到加载权重时才报 CUDA OOM。

换成别的共享方式，公式不变，变的是「总显存」和「空闲显存」读到多少：

| 共享方式 | 容器看到的显存 | 不设 `--gpu-memory-utilization` 会怎样 |
|---|---|---|
| MIG | GI 的显存 | 用满自己的 GI，没有问题 |
| HAMi | `gpumem` 配额（拦截库改写） | 用满自己的配额，没有问题 |
| MPS | 整卡 | 按整卡去划，越过 1/N 的分配被 pinned memory limit 拒绝 |
| 时间片 | 整卡 | 把当时空闲的显存全划走，同卡的下一个服务起不来 |

Table: 四种共享方式下 vLLM 默认的显存预留

所以时间片与 MPS 下必须给每个服务显式设 `--gpu-memory-utilization`，压到 `1/N` 以下并留出余量。

## 七、回答核心问题：三个小模型与一张 A100

题设：一张 A100 40 GB，三个推理服务，模型都取 Qwen2.5-3B-Instruct（FP16 权重 6.2 GB，加上常驻部分和一点 KV cache，一个服务要 11 GB 左右）。三种方案都按这张卡、这个模型来比，显存的算法见第六章第 2 节。

### 1. 三种方案放在一起比

| | MIG `3g.20gb` × 2 | HAMi 按显存切三份 | 时间片 `replicas: 3` |
|---|---|---|---|
| 能放几个服务 | **两个**。`3g.20gb × 2` 用尽 8 个显存 slice，第三个服务没有位置 | 三个，`gpumem` 各 13000 MB | 三个，每个手动设 `--gpu-memory-utilization 0.3`（12 GB） |
| 每个服务的 KV cache（推算） | 20 − 7.2 − 2.0 = 10.8 GB | 12.7 − 7.2 − 2.0 = 3.5 GB | 12 − 7.2 − 1.0 = 3.8 GB |
| 显存隔离 | 硬件。一个 GI 用满 20 GB 也碰不到另一个 | 软件。拦截库在越界的 `cudaMalloc` 上返回 OOM，只有越界者失败 | 无。谁先分谁得 |
| 算力隔离 | 硬件。各 3/7 SM、1/2 带宽，互不影响 | 软件节流。`gpucores` 上限；带宽与 L2 共享，邻居忙时延迟上升 | 无。三个 context 轮转，每个服务的 P99 随邻居负载波动 |
| 总吞吐（定性） | 两个服务各拿固定资源<br/>位置 3 的计算 slice 浪费<br/>decode 各约整卡一半，prefill 各约 3/7 | 三个服务分享整卡带宽，邻居空闲时不节流，空着的算力能被有请求的服务用上；总吞吐通常最高 | 与 HAMi 接近，但 context 切换开销与无节流导致抖动更大 |
| Xid 的影响范围 | 单个 GI。一个服务的 Xid 只重置它自己的 GI | 整卡，三个服务一起死 | 整卡，三个服务一起死 |
| 调整配比 | 排空节点后改 `nvidia.com/mig.config` | 改 Pod 的 `gpumem` 重新调度即可 | 改 ConfigMap 重启 plugin |
| 用户看到的请求 | `nvidia.com/mig-3g.20gb: 1`（mixed）或 `nvidia.com/gpu: 1`（single） | `nvidia.com/gpu: 1` + `nvidia.com/gpumem: 13000` | `nvidia.com/gpu.shared: 1` |

Table: 三个小模型与一张 A100 的三种方案

题设本身有一个几何陷阱：`3g.20gb + 3g.20gb` 装不下三个服务。三个都要跑、又要 MIG 的隔离，有三种做法：

- **切成 `2g.10gb × 3`**：3B 勉强放得下，但 KV cache 只剩 10 − 7.2 − 2.0 = 0.8 GB。这个模型每个 token 的 KV 是 36 KiB，约 2.2 万个 token，并发很低。7B FP16 放不进去。
- **两个服务合用一个 `3g.20gb`，叠时间片**：配置写 `sharing.timeSlicing.resources[].name: nvidia.com/mig-3g.20gb`、`replicas: 2`，挑两个对延迟要求低的放进去。这两个之间没有显存隔离，与第三个服务之间有。各设 0.45，KV cache 也只有 9 − 7.2 − 1.0 = 0.8 GB。
- **换 80 GB 的卡，切成三个 `2g.20gb`**：6 个计算 slice、6 个显存 slice，每个服务各得 20 GB，7B FP16 也放得下。

### 2. 一个服务 OOM，另外两个会怎样

OOM 发生在启动时还是运行时，结果不一样；Xid 又是另一回事：

| 出了什么事 | MIG | HAMi | 时间片 |
|---|---|---|---|
| **启动时**：一个服务没压低显存预留 | 只能占满自己的 GI | 只能占满自己的 `gpumem` | 剩余显存全被划走，**后启动的加载权重时 OOM，起不来** |
| **运行时**：都启动之后，一个服务又多要显存 | 它自己 OOM | 它自己 OOM | **另外两个的下一次新分配失败**（CUDA graph 捕获、临时缓冲、重启）；已经占住的 KV cache 不受影响，正在处理的请求多半能做完 |
| **Xid 级的 GPU 错误** | 只影响自己的 GI | 三个一起死 | 三个一起死 |

Table: 一个服务出事时，三种方案下另外两个服务的结果

所以核心问题的后半句，答案是**时间片**：只有它没有显存隔离，一个服务的 OOM 会拖垮另外两个。HAMi 能把 OOM 关在越界的容器里，关不住 Xid；MIG 两样都关得住，代价是这张卡上只放得下两个服务。

### 3. 按负载类型选方案

上面是一个具体场景。换成别的负载，按下面几个问题依次选：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：切分方案决策树
flowchart TB
    Q1{"这个负载是训练<br/>或要跨多卡通信？"}
    Q1 -- "是" --> A1["<b>不切分</b><br/>• 整卡<br/>• 节点池不开 MIG（第三章第 4 节）"]
    Q1 -- "否" --> Q2{"推理服务，还是<br/>开发 / notebook / 批处理？"}
    Q2 -- "开发 / notebook / 批处理<br/>（对延迟不敏感、互不在乎）" --> A2["<b>时间片</b><br/>• sharing.timeSlicing<br/>• replicas 按并发人数<br/>• 提醒用户显存不隔离<br/>• 或叠在 MIG 1g 实例上<br/>◦ 得到显存隔离"]
    Q2 -- "推理服务" --> Q3{"硬件支持 MIG<br/>且需要 SLA 隔离？"}
    Q3 -- "是" --> Q4{"模型大小与 profile 匹配，<br/>几何可按节点池固定？"}
    Q4 -- "是" --> A3["<b>MIG</b><br/>• 支持 MIG 的卡<br/>◦ A30、A100、H100、H200、B200<br/>• GPU Operator MIG Manager 固定几何<br/>• mixed 策略让请求显式<br/>• 多副本同 profile 时 single 也可"]
    Q4 -- "否：需要按需分配显存、<br/>模型大小参差、几何会频繁变" --> A4["<b>HAMi（可选动态 MIG 模式）</b><br/>接受故障域是整卡"]
    Q3 -- "否（非 MIG 卡，<br/>或不需要硬隔离）" --> Q5{"同一模型的<br/>相同副本共卡？"}
    Q5 -- "是" --> A5["MPS（均分即可）或 HAMi"]
    Q5 -- "否" --> A6["HAMi（按 gpumem 差异化分配）"]
```

一条横切的原则：**共享节点池与独占节点池分开**。时间片和 MPS 是节点级配置，MIG 是节点池级规划，HAMi 的 device plugin 与官方插件互斥——这三个事实都指向同一个结论：一台节点只能有一种共享策略，把策略绑在节点池标签上，让调度器（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)的 Kueue `ResourceFlavor`，即按节点标签划出的一类卡，配额按它分开记；或 Volcano 队列）按池分派。

## 八、代价与边界

### 1. 切分之后多出什么对象，改它们各要付什么

每种切分会在系统里留下一个配置对象，这个对象住在哪一层、改它要停什么，决定了一个集群能多频繁地调整切分比例。

| 对象 | 谁创建 | 住在哪里 | 活多久 / 改它要付什么 |
|---|---|---|---|
| MIG 的 GI / CI 几何 | mig-parted，由节点标签 `nvidia.com/mig.config` 触发 | GPU 的硬件配置 | 到下一次重配或节点重启（重启后由 MIG Manager 按标签重建）；重配要求受影响的卡上没有进程，实际操作上先驱逐这些卡上的全部 Pod |
| `nvidia.com/mig.config.state` 标签 | MIG Manager 自己回写 | 节点对象 | 与上一行同步；`pending` / `rebooting` / `success` / `failed` 是重配过程**唯一**能看到的进度 |
| `nvidia.com/mig-3g.20gb` 这类资源名 | device plugin 按 `migStrategy` 上报 | 节点 `allocatable` | 插件进程期；从 `single` 换到 `mixed`，资源名变了，所有 Pod 的 requests 都要跟着改 |
| 时间片的 N 个副本设备 | device plugin 的 `sharing.timeSlicing` | 节点 `allocatable` | 插件进程期；**节点级、所有卡一起**，改 ConfigMap 后插件重启 |
| MPS 的 control daemon 与它拉起的 server | mps-control-daemon | 节点上的常驻进程 | 守护进程的一生；server 挂了，这张卡上所有客户端一起挂 |
| HAMi 的 `gpumem` / `gpucores` 请求 | 用户写在 Pod spec 里 | Pod 对象 | Pod 的一生；**每个 Pod 自己说了算**，不用动节点配置 |
| HAMi 注入容器的 `libvgpu.so` | HAMi 的组件在创建容器时注入 | 容器内 | Pod 的一生；它在容器里拦 CUDA 调用，换版本要重建 Pod |
| HAMi 调度器里的每卡显存与算力账 | scheduler extender | 调度器内存，结果写回节点注解 | 随调度实时加减 |
| 引擎一次划走的那块显存 | vLLM 启动时按 `--gpu-memory-utilization` | 显存 | 进程的一生——**划完不归还** |

Table: 四种切分各自留下的配置对象，以及改一次要付什么

**说明**：

**1、隔离越硬，配置对象离硬件越近，改它的影响半径越大。**HAMi 的配额写在 Pod spec 里，改一个 Pod；时间片和 MPS 写在 device plugin 的 ConfigMap 里，改一次是整个节点的所有卡；MIG 写在硬件上，改之前要先把卡清空。所以"选哪一层隔离"同时是在选"多久能改一次配比、改一次要停多少东西"——一个季度调一次的集群和一天换几次模型的集群，合适的答案不一样。这一条在只看隔离强度的对照表（第二章第 6 节）上看不出来。

**2、显存那一行是所有共卡事故的源头。**引擎在启动时一次划定、划完不归还，不存在运行时协商。所以同卡的两个引擎必须在**启动之前**就把各自的 `--gpu-memory-utilization` 之和压到 1 以下——没有任何一层机制会在运行时把显存要回来，MIG 不会，HAMi 的 `gpumem` 也只是在分配时记账。

**3、MPS 的守护进程和 server 是表里唯一"自己挂了会拖垮别人"的对象。**它们是节点级的单点，服务的却是 Pod 级的客户端。再加上任何一个客户端的致命错误也会让同卡的其他客户端一起退出（第二章第 4 节），用 MPS 换吞吐，等于把同卡几个服务的可用性绑在一起。

**4、MIG 重配是一次跨档位的动作，而它几乎不可观测。**它要同时动硬件（销毁重建 GI）、节点服务（先停 DCGM 一类的 GPU 客户端）和 Pod（驱逐），但没有任何 API 对象描述这个过程——只有 `mig.config.state` 这一个标签在跳。排这类故障时第一件事就是看它停在哪个值上。

### 2. 引擎需求 → K8s 空缺 → 平台机制 → 代价

| 引擎需求 | K8s 空缺 | 平台机制 | 代价 |
|---|---|---|---|
| 小模型只用整卡的 1/3，希望与别人共卡 | 扩展资源只能整数，一个设备 ID 只给一个容器 | device plugin `sharing.timeSlicing` 把一张卡复制成 N 个 `nvidia.com/gpu(.shared)` | 无显存 / 算力 / 故障隔离<br/>节点级均分<br/>用户要自己调低显存预留 |
| 共卡但显存上限要被强制、邻居 OOM 不能波及自己 | kubelet 不理解显存，无法表达"20 GB" | MPS（`sharing.mps`，1/N pinned memory limit）；HAMi（`nvidia.com/gpumem` + `libvgpu.so` 拦截） | MPS 实验性、均分、独占计算模式；HAMi 软件隔离、故障域整卡、替换调度器与 device plugin |
| 有 SLA 的服务要硬隔离：算力、带宽、故障都不受邻居影响 | 无任何硬件分区概念 | MIG：MIG Manager + `nvidia.com/mig.config` + mig-parted；device plugin `migStrategy=single/mixed` 上报 `nvidia.com/mig-<profile>` | 几何枚举与碎片<br/>改配置要排空节点<br/>跨卡无 P2P，NCCL 支持是实验性的，多卡并行仍用整卡<br/>仅数据中心卡 |
| 调度器按"剩余显存 ≥ X"选卡 | 默认调度器只计数 | HAMi scheduler extender（Filter / Bind，binpack / spread） | extender 是额外的调度跳与单点；DRA 的做法见[《DRA》](/dra-gpus-slices-nics-and-nvlink-domains.html) |
| 训练要整卡与 NCCL | — | 不切分；MIG 节点池与训练池分开 | 训练卡的利用率问题只能靠调度与排队解决（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)、《可观测、成本与 FinOps》） |

Table: 引擎需求、K8s 空缺、平台机制与代价

### 3. 每种机制带来的新问题

前几章的小结已经写过各自的隔离边界和变更代价，这里只列还没讲到的：

**MIG**

- **按 profile 分的容量是一个个小池子**：一张卡上空着的 `1g` 位置放不下 `2g` 请求；集群层面，每种 profile 各是一个池子，都可能「整体空闲但单个不够」。负载结构变化快的团队会发现自己在不停地做 MIG 迁移，或者干脆固定一个「够用就行」的几何，放弃精细匹配。
- **模型要整个放进一个实例**：一个 13B 模型 FP16 权重约 26 GB，整张 A100 40 GB 放得下，但超过最大的 20 GB 实例。要进 MIG 就量化，不建议跨两个实例做 TP=2（第三章第 4 节）。
- **监控与计费的粒度变了**：DCGM 对 MIG 实例的指标支持随版本变化，`DCGM_FI_PROF_*` 一类 profiling 指标在 MIG 设备上的可用性以 DCGM 文档为准；成本分摊要按 GI 而非按卡。

**时间片与 MPS**

- **时间片的 `nvidia.com/gpu.shared: 1` 不代表任何确定的资源量**：`failRequestsGreaterThanOne` 又默认是 `false`，请求 2 个副本的用户会误以为自己拿到了两倍算力。
- **MPS 会挡住调试工具与监控 agent**：守护进程把卡设成 `EXCLUSIVE_PROCESS`，凡是不经 MPS、自己开 context 的进程都打不开这张卡。

**HAMi**

- **多一条要跟着升级的线**：拦截库按 CUDA 驱动 API 版本适配，升级 HAMi 或 HAMi-core 要与 CUDA 版本对齐；调度器和 webhook 也换成了它的。这是官方栈没有的维护面。
- **拦截层有开销与兼容风险**：CUDA graph、特定的内存池实现（如 PyTorch 的 `expandable_segments`）、新 CUDA 版本的 API 都可能与拦截逻辑产生边角问题，以 HAMi-core 的兼容说明为准。
- **`deviceSplitCount` 也是一道上限**：每张卡默认最多 10 个 vGPU，显存还有余、10 个位置用完，就不能再放。

**共同的边界**

- **训练不切分**：所有方案对多卡 NCCL 负载都没有意义。
- **共享策略是节点级的**：时间片 / MPS 的 ConfigMap、MIG 的几何、HAMi 的 device plugin 都以节点为单位生效，所以一个节点池一种策略。
- **利用率的收益上限由负载的互补性决定**：两个都在高峰打满算力的服务共卡，任何机制都只是让它们各拿一半；共享的收益来自负载的时间错峰与资源维度互补（一个吃显存不吃算力，一个反之）。决定切分之前，先用《可观测、成本与 FinOps》的 `SM_UTIL_RATIO` 与 `FB_USED_BYTES` 曲线确认这种互补确实存在。
- **成本分摊与容量规划变复杂**：账单要按 GI、按 `gpumem` 而不是按卡算，队列配额要按 profile 或按显存 MB 设（Kueue 的写法见[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html#2-五个对象)）。这些都要在调度器的队列配置与《可观测、成本与 FinOps》的成本模型里同步改。

### 4. 虚拟机场景：商业 vGPU

NVIDIA vGPU（含面向计算的 vCS/vComputeServer 许可）在 hypervisor 层把一张物理 GPU 切成若干虚拟 GPU 分给虚拟机：每个 vGPU 有固定的显存配额（按 profile，如 A100 的 `A100-10C`），算力按时间片或 MIG 后端调度；需要宿主机安装 vGPU Manager 驱动、虚拟机内安装 guest 驱动，并购买许可。它解决的是**虚拟机之间**的 GPU 共享——VDI、云厂商的 GPU 实例、多租户强隔离场景。

容器场景下它不是主流，原因有三：

1. 容器与宿主机共享内核与驱动，不存在 hypervisor 这一层来做切分；
2. vGPU 的时间片后端在隔离上并不比 MIG 强，在灵活性上不如 HAMi；
3. 许可成本与运维复杂度都高于开源方案。

GPU Operator 对它的支持面向 [KubeVirt](# "tip: 在 K8s 上以 Pod 的形式运行虚拟机的项目。") 这类"K8s 上跑虚拟机"的场景：`ClusterPolicy.spec.sandboxWorkloads`、`spec.vgpuManager`，节点标签 `nvidia.com/gpu.workload.config` 取 `container` / `vm-passthrough` / `vm-vgpu`；device plugin 侧的 GFD 会在虚拟机内打出 `nvidia.com/vgpu.present`、`nvidia.com/vgpu.host-driver-version` 标签（README "Catalog of Labels"）。如果平台的租户边界是虚拟机而不是命名空间，vGPU 是那一层的答案；本系列的主线是容器，不再展开。

## 九、实践：同一张卡上比三种方案

[`ai-learning-labs/gpu-cluster-and-resources/share`](https://github.com/arganzheng/ai-learning-labs/tree/main/gpu-cluster-and-resources/share) 里有 MIG、HAMi、时间片三份配置与一个压测脚本。三种方案用**同一张卡、同一个模型、同样两个服务**，这样结果可以横着比：

- **卡**：节点 `a100-1` 上的一张 A100 40 GB。节点名是占位，换成你集群里的。
- **服务**：`svc-a`、`svc-b`，都跑 `Qwen/Qwen2.5-3B-Instruct`。
- **版本**：GPU Operator v26.7.3、k8s-device-plugin v0.20.2、HAMi v2.11.1、vLLM v0.35.0。

两个服务的 Pod 在三种方案下只差这几行，完整清单见第 2 节的 `hami/pod.yaml`：

| | MIG | HAMi | 时间片 |
|---|---|---|---|
| `limits`：`svc-a` | `nvidia.com/mig-3g.20gb: 1` | `nvidia.com/gpu: 1`<br/>`nvidia.com/gpumem: 16000`<br/>`nvidia.com/gpucores: 40` | `nvidia.com/gpu.shared: 1` |
| `limits`：`svc-b` | `nvidia.com/mig-3g.20gb: 1` | `nvidia.com/gpu: 1`<br/>`nvidia.com/gpumem: 20000`<br/>`nvidia.com/gpucores: 60` | `nvidia.com/gpu.shared: 1` |
| `--gpu-memory-utilization` | 都是 0.9，相对自己的 GI | 都是 0.9，相对自己的 `gpumem` | 0.4 与 0.5，相对整卡 |
| HAMi 的调度注解 | 不写 | `hami.io/gpu-scheduler-policy: binpack` | 不写 |

Table: 同样两个服务在三种方案下的差别

一张卡同一时刻只能用一种方案。换下一种之前，先删掉两个 Pod，再还原：

| 从哪种方案换走 | 还原 |
|---|---|
| MIG | `kubectl label node a100-1 nvidia.com/mig.config=all-disabled --overwrite`，等 `nvidia.com/mig.config.state` 变为 `success` |
| HAMi | `kubectl label node a100-1 gpu- nvidia.com/gpu.deploy.device-plugin=true --overwrite`，让 HAMi 退出、官方插件回来 |
| 时间片 | `kubectl label node a100-1 nvidia.com/device-plugin.config-` |

Table: 换方案之前怎样还原这张卡

命令和脚本都没有实跑，下面只写该看哪个字段、它说明什么。

### 1. `mig-config.yaml`：节点标签与自定义几何

```yaml title="share/mig-config.yaml：自定义 mig-parted 配置"
# 自定义 mig-parted 配置：在默认配置之外加一个 "two-services" 几何
# 由 ClusterPolicy.spec.migManager.config.name 引用；键名必须是 config.yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: custom-mig-parted-config
  namespace: gpu-operator
data:
  config.yaml: |-
    version: v1
    mig-configs:
      all-disabled:
        - devices: all
          mig-enabled: false
      # A100 40GB：两个 3g.20gb（核心问题的方案一，本章用这个）
      two-services:
        - devices: all
          mig-enabled: true
          mig-devices:
            "3g.20gb": 2
      # 4 卡节点：只切第 0 张卡，其余整卡留给训练（同节点混合，本章不用）
      gpu0-only:
        - devices: [0]
          mig-enabled: true
          mig-devices:
            "3g.20gb": 2
        - devices: [1, 2, 3]
          mig-enabled: false
---
apiVersion: nvidia.com/v1
kind: ClusterPolicy
metadata:
  name: cluster-policy
spec:
  mig:
    strategy: mixed          # 上报 nvidia.com/mig-3g.20gb 而非 nvidia.com/gpu
  migManager:
    enabled: true
    config:
      name: custom-mig-parted-config
      default: all-disabled
  # ……其余字段省略
```

应用步骤：

```bash title="应用 MIG 配置的步骤"
kubectl apply -f share/mig-config.yaml
# 排空目标节点（MIG Manager 会停掉 GPU 客户端，但用户 Pod 要自己驱逐）
kubectl cordon a100-1 && kubectl drain a100-1 --ignore-daemonsets --delete-emptydir-data
kubectl label node a100-1 nvidia.com/mig.config=two-services --overwrite
kubectl get node a100-1 -o jsonpath='{.metadata.labels}' | tr ',' '\n' | grep mig
kubectl uncordon a100-1        # 等 nvidia.com/mig.config.state 变为 success 之后再执行
kubectl describe node a100-1 | grep nvidia.com/mig
```

| 看哪个字段 | 说明什么 |
|---|---|
| 标签 `nvidia.com/mig.config.state` | `success` 才算切完；停在 `pending` 或 `failed` 按第三章第 5 节查 |
| `Capacity` 里的 `nvidia.com/mig-3g.20gb` | 是 2，说明切成了两个 GI，`mixed` 策略也生效了；`single` 策略下看的是 `nvidia.com/gpu` |

Table: MIG 配置生效后看什么

注意 `gpu0-only` 这种同节点混合几何只在 `mixed` 策略下可用：`single` 策略下 device plugin 会因 "all devices on the node must be configured with the same migEnabled value" 的一致性检查而拒绝启动（第三章第 3 节）。

### 2. `hami/values.yaml` 与 `hami/pod.yaml`：两个 vLLM 共卡

`hami/values.yaml`（只列改动项，其余取 chart 默认）：

```yaml title="share/hami/values.yaml"
# helm install hami hami-charts/hami -n kube-system --version 2.11.1 -f share/hami/values.yaml
scheduler:
  defaultSchedulerPolicy:
    nodeSchedulerPolicy: binpack     # 共享负载集中到少数节点
    gpuSchedulerPolicy: spread       # 节点内摊到各卡
devicePlugin:
  nvidiaNodeSelector:
    gpu: "on"                        # 只接管打了 gpu=on 的节点
devices:
  nvidia:
    deviceSplitCount: 10             # 每张卡最多 10 个 vGPU
    deviceMemoryScaling: 1           # 不超卖显存
    gpuCorePolicy: default
    runtimeClassName: nvidia         # Operator 的 CDI 模式不把 nvidia 设成默认运行时
```

安装前先让官方插件让出这台节点，再交给 HAMi（第五章第 4 节）：

```bash title="把节点从官方 device plugin 交给 HAMi"
kubectl label node a100-1 nvidia.com/gpu.deploy.device-plugin=false --overwrite
kubectl label node a100-1 gpu=on
```

`hami/pod.yaml`：两个服务的配额不对称，16000 MB / 40% 与 20000 MB / 60%，合计 36000 MB，模拟真实平台上的差异化请求：

```yaml title="share/hami/pod.yaml：两个 vLLM 共卡"
apiVersion: v1
kind: Pod
metadata:
  name: svc-a
  labels:
    app: svc-a
  annotations:
    hami.io/gpu-scheduler-policy: binpack   # 覆盖默认的 spread，让两个 Pod 落在同一张卡
spec:
  containers:
  - name: vllm
    image: vllm/vllm-openai:v0.35.0
    args:
    - --model=Qwen/Qwen2.5-3B-Instruct
    - --max-model-len=8192
    - --gpu-memory-utilization=0.9
    - --port=8000
    ports:
    - containerPort: 8000
    resources:
      limits:
        nvidia.com/gpu: 1
        nvidia.com/gpumem: 16000
        nvidia.com/gpucores: 40
---
apiVersion: v1
kind: Pod
metadata:
  name: svc-b
  labels:
    app: svc-b
  annotations:
    hami.io/gpu-scheduler-policy: binpack   # 覆盖默认的 spread，让两个 Pod 落在同一张卡
spec:
  containers:
  - name: vllm
    image: vllm/vllm-openai:v0.35.0
    args:
    - --model=Qwen/Qwen2.5-3B-Instruct
    - --max-model-len=32768
    - --gpu-memory-utilization=0.9
    - --port=8000
    ports:
    - containerPort: 8000
    resources:
      limits:
        nvidia.com/gpu: 1
        nvidia.com/gpumem: 20000
        nvidia.com/gpucores: 60
---
apiVersion: v1
kind: Service
metadata:
  name: svc-a
spec:
  selector:
    app: svc-a
  ports:
  - port: 8000
---
apiVersion: v1
kind: Service
metadata:
  name: svc-b
spec:
  selector:
    app: svc-b
  ports:
  - port: 8000
```

节点上有多张卡时，`values.yaml` 里节点内的策略 `spread` 会把第二个 Pod 放到另一张卡。这里要看的是共卡，所以两个 Pod 都用注解 `hami.io/gpu-scheduler-policy: binpack` 覆盖它。确认两者真的共用一张卡：

```bash title="查两个 Pod 分到哪张卡、容器里看到多少显存"
kubectl get pod svc-a svc-b -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.metadata.annotations.hami\.io/vgpu-devices-allocated}{"\n"}{end}'
kubectl exec svc-a -- python3 -c 'import torch; f,t=torch.cuda.mem_get_info(); print(t>>20, "MiB total")'
```

| 看哪个字段 | 说明什么 |
|---|---|
| 注解 `hami.io/vgpu-devices-allocated`，格式 `<UUID>,<类型>,<显存 MB>,<算力 %>`，多卡用 `:` 分隔、多容器用 `;` 分隔 | 两行的 UUID 相同，才是共用一张卡；后两项就是两个服务各自的配额 |
| `mem_get_info()` 的总量 | 接近 `gpumem` 的值，说明拦截库生效；是整卡的显存，说明没装上，按第五章第 6 节查 |

Table: HAMi 共卡生效后看什么

### 3. `timeslicing-config.yaml`：device plugin ConfigMap

即第四章第 2 节的 ConfigMap 与 `ClusterPolicy.spec.devicePlugin.config` 片段，加一个节点标签步骤：

```bash title="应用 timeslicing-config.yaml 并打节点标签"
kubectl apply -f share/timeslicing-config.yaml
kubectl label node a100-1 nvidia.com/device-plugin.config=time-slicing-4 --overwrite
kubectl describe node a100-1 | grep -E 'gpu.shared|sharing-strategy|gpu.replicas'
```

| 看哪个字段 | 说明什么 |
|---|---|
| `Capacity` 里的 `nvidia.com/gpu.shared` | 等于卡数 × 4，这台单卡节点上是 4 |
| 标签 `nvidia.com/gpu.sharing-strategy`、`nvidia.com/gpu.replicas` | 是 `time-slicing` 和 4，说明 GFD 也读到了这份配置 |

Table: 时间片配置生效后看什么

两个 Pod 按本章开头的表改。`--gpu-memory-utilization` 要自己算好：0.4 + 0.5 = 0.9，留 10% 给临时分配。这一步没有人强制，也正是时间片方案的问题所在。

### 4. `bench.sh`：两服务压测与 OOM 演练

```bash title="share/bench.sh：两服务压测与 OOM 演练"
#!/usr/bin/env bash
# bench.sh -- 两个共卡推理服务的压测与 OOM 隔离演练
# 用法: bench.sh <scheme: mig|hami|ts> <svc-a-url> <svc-b-url>
# 依赖: vllm bench（vllm/vllm-openai 镜像自带）或任意 OpenAI 兼容压测器；kubectl
set -euo pipefail
SCHEME=$1; A=$2; B=$3
MODEL=Qwen/Qwen2.5-3B-Instruct
OUT=results/$SCHEME; mkdir -p "$OUT"

bench() {  # bench <url> <tag> <concurrency> [extra vllm bench args...]
  local url=$1 tag=$2 conc=$3; shift 3
  vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
    --base-url "$url" --model "$MODEL" \
    --dataset-name random --random-input-len 512 --random-output-len 256 \
    --num-prompts 200 --max-concurrency "$conc" \
    --save-result --result-dir "$OUT" --result-filename "$tag.json" "$@"
}

echo "== phase 1: A alone (baseline)";      bench "$A" a-alone 16
echo "== phase 2: A + B concurrently";      bench "$A" a-shared 16 & bench "$B" b-shared 16; wait

echo "== phase 3: OOM drill inside B's container"
# vLLM 启动时就把 KV cache 预留完，运行期很少再分配；所以用一个显式的分配器在 B 的容器里
# 以 1 GiB 为步长吃显存直到失败，模拟"B 的显存越界"。分配器在后台跑，占满后保持 60 秒，
# 期间压 A：等它退出再压，显存已经还回去，测不到影响。
kubectl exec svc-b -- python3 -u -c '
import time, torch
xs = []
try:
    while True:
        xs.append(torch.empty(1 << 30, dtype=torch.uint8, device="cuda")); print(len(xs), "GiB")
except RuntimeError as e:
    print("allocator stopped:", str(e).splitlines()[0])
time.sleep(60)
' > "$OUT/drill.log" 2>&1 &
DRILL=$!
while kill -0 "$DRILL" 2>/dev/null && ! grep -q "allocator stopped" "$OUT/drill.log"; do sleep 1; done
echo "-- is A still serving while B holds the memory?"
curl -sf "$A/v1/models" >/dev/null && echo "A: alive" || echo "A: DEAD"
bench "$A" a-during-drill 16 --num-prompts 100 || echo "A failed under drill"   # 少发一些，争取在 60 秒内跑完
wait "$DRILL" || echo "drill process exited non-zero"
cat "$OUT/drill.log"
kubectl get pod -l 'app in (svc-a,svc-b)' -o wide
echo "-- last GPU-level error (Xid), from dcgm-exporter on the same node:"
NODE=$(kubectl get pod svc-a -o jsonpath='{.spec.nodeName}')
EXP=$(kubectl get pod -n gpu-operator -l app=nvidia-dcgm-exporter --field-selector "spec.nodeName=$NODE" -o name)
kubectl get --raw "/api/v1/namespaces/gpu-operator/pods/${EXP#pod/}:9400/proxy/metrics" | grep '^DCGM_FI_DEV_XID_ERROR' || echo none

echo "== phase 4: A after drill";             bench "$A" a-after 16
```

三种方案各跑一遍，对照下表看结果。各阶段的判断由前面几章的机制推出，不是实测：

| 阶段 | 看什么 | MIG | HAMi | 时间片 |
|---|---|---|---|---|
| phase 1 → 2：B 也开始压 | `a-alone.json` 与 `a-shared.json` 里的 `output_throughput`、`p99_ttft_ms`、`p99_tpot_ms`（[TPOT](# "tip: Time Per Output Token，生成阶段平均每个输出 token 的耗时，主要由 decode 决定。")） | 几乎不变：B 在另一个 GI | 吞吐下降、P99 上升：A 被节流到 40%，带宽与 L2 也要分；B 同样被节流到 60% | P99 上升且波动大 |
| phase 3：B 的容器里有进程吃显存 | `drill.log` 里分配器停在第几 GiB | 停在 B 的 GI 用尽处 | 停在 B 的 `gpumem` 配额处 | 停在**整卡**用尽处 |
| 同上 | `A: alive` 与 `a-during-drill.json` 里有没有失败的请求 | A 不受影响 | A 不受影响；B 的 vLLM 自己可能因后续分配失败报错 | A 的 KV cache 已经占住，多半还能服务；碰上新的分配（CUDA graph 捕获、临时缓冲、重启）就失败 |
| phase 4：分配器退出之后 | `a-after.json` 与 `a-alone.json` 比 | 恢复 | 恢复 | A 还活着就恢复，已经退出就要重启 |

Table: bench.sh 各阶段看什么，三种方案该有什么不同

演练没有覆盖 Xid。B 触发的如果是非法访问一类的 Xid 错误而不是 OOM，HAMi 与时间片下 A 会一起死，只有 MIG 下 A 不受影响。

最后把 `results/{mig,hami,ts}/*.json` 里的 `p99_ttft_ms`、`p99_tpot_ms`、`output_throughput` 三列并排，用来检验第七章的结论：谁的 OOM 波及邻居，谁的吞吐随邻居波动。比的时候注意配额不同：MIG 下两个服务各 20 GB、3/7 的 SM，HAMi 下是 40% 与 60%。

## 十、本文小结

| | 时间片 | MPS | MIG | HAMi |
|---|---|---|---|---|
| 怎样切 | 不切，驱动轮转各进程的 context | 几个进程的 kernel 直接提交、同时跑在不同 SM 上 | 硬件切成 GI，SM、L2、显存、带宽各用各的 | 底下是时间片，`libvgpu.so` 拦截 CUDA 驱动 API |
| 显存 / 算力 | 都没有上限 | 按 1/N 均分的软上限 | 硬件隔离 | 按 MB 的配额；算力节流，默认只在邻居活跃时 |
| 一个服务 OOM | 拖垮同卡的服务 | 只有自己失败 | 只有自己失败 | 只有自己失败 |
| Xid、致命错误 | 整卡 | 整卡；server 崩溃也一样 | 单个 GI | 整卡 |
| K8s 怎样接 | `sharing.timeSlicing`，节点级，一张卡报成 N 个 | `sharing.mps` + 控制守护进程，节点级，实验性 | `nvidia.com/mig.config` 标签 → MIG Manager → `single` / `mixed` 上报 | webhook、scheduler extender、自己的 device plugin，与官方插件互斥 |
| Pod 请求什么 | `nvidia.com/gpu.shared: 1` | `nvidia.com/gpu.shared: 1` | `nvidia.com/mig-3g.20gb: 1`（mixed） | `nvidia.com/gpu` + `gpumem` + `gpucores` |
| 改一次配比 | 改 ConfigMap，插件重启 | 改 ConfigMap，并清空卡上的进程 | 排空节点，重建几何 | 改 Pod 的请求 |
| vLLM 的显存预留 | 手动压到 1/N 以下 | 手动压到 1/N 以下 | 自动按 GI 算 | 自动按配额算 |
| 适合 | 开发环境 | 同一模型的相同副本 | 有 SLA 的推理 | 模型大小参差、要弹性的推理 |

Table: 四种共享方式一览

三条跨方案的结论：

- **切分不提高同一个模型的总吞吐**。它的收益是让几个吃不满整卡的服务共用一张卡。MIG 实例上 decode 看显存 slice 的比例，prefill 看计算 slice 的比例，`3g.20gb` 是 1/2 带宽加 3/7 算力。
- **三个小模型共用一张 A100 40 GB**：时间片下一个服务的 OOM 会拖垮另外两个；HAMi 关得住 OOM，关不住 Xid；MIG 都关得住，但 `3g.20gb × 2` 只放得下两个。
- **训练不切分，一个节点池一种策略**。

## 十一、自测

1. A100 的 MIG 有几个计算 slice、几个显存 slice？`3g.20gb × 2` 用了多少、浪费什么？能再放一个 `1g.5gb` 吗？

   <details markdown="1"><summary>答案</summary>

   7 个计算 slice、8 个显存 slice；两个 `3g.20gb` 用 6 个计算 + 8 个显存 slice——显存 slice 用尽、浪费 1 个计算 slice；不能，没有显存 slice 剩下。

   </details>

2. 同一张卡上三种共享方式下，一个服务 OOM 各影响谁？一个 Xid 硬件错误各影响谁？

   <details markdown="1"><summary>答案</summary>

   | | OOM | Xid |
   |---|---|---|
   | 时间片 | 启动时：后启动的起不来；运行时：其他服务的下一次新分配失败 | 整卡 |
   | HAMi | 只有越界的容器 | 整卡 |
   | MIG | 只有自己的 GI | 只有自己的 GI |

   Table: 三种共享方式下 OOM 与 Xid 的影响范围

   </details>

3. MIG `3g.20gb` 跑 decode 与 prefill 各能拿到整卡的几分之几？为什么不一样？

   <details markdown="1"><summary>答案</summary>

   decode memory-bound 看显存 slice：4/8 = 1/2 的带宽；prefill compute-bound 看计算 slice：3/7 的算力。MIG 按两种 slice 独立切分，工作负载的瓶颈决定它感受到的份额。

   </details>

4. `migStrategy: single` 与 `mixed` 各怎么上报资源？各要求什么？

   <details markdown="1"><summary>答案</summary>

   `single`：所有 MIG 实例都上报为 `nvidia.com/gpu`，要求全节点几何一致（Pod 拿到哪个都一样）；`mixed`：每种 profile 一个资源名 `nvidia.com/mig-3g.20gb`，允许一个节点混几种几何，Pod 按 profile 申请。

   </details>

5. MPS 与时间片在 K8s 里怎么配？两者为什么互斥、只能节点级生效？

   <details markdown="1"><summary>答案</summary>

   device plugin 的 `sharing.mps` / `sharing.timeSlicing`，`replicas ≥ 2`、`renameByDefault` 加 `.shared` 后缀、`failRequestsGreaterThanOne` 拒绝多副本请求；MPS 要 `mps-control-daemon` 把 GPU 设为 `EXCLUSIVE_PROCESS` 并按 `1/replicas` 下发 pinned memory limit，与时间片的默认模式冲突；配置是节点级、对全部设备统一复制。

   </details>

6. 一张 A100 40 GB 用时间片，三个 vLLM 都不设 `--gpu-memory-utilization`，依次启动，会怎样？都设 0.3 之后还剩什么风险？

   <details markdown="1"><summary>答案</summary>

   第一个启动的把权重之外的显存几乎全划给 KV cache，卡上只剩约 2 GB，后两个加载权重时就 OOM，起不来。都设 0.3 后三个都能起来（每个常驻约 11 GB），但空着的约 7 GB 没有归属：任何一个进程把它分走，另外两个的下一次临时分配就会失败。

   </details>

[^q0]: 靠隔离与利用率之间的取舍，K8s 侧都是让一张卡在 device plugin 里上报成 N 个逻辑设备，底层机制不同：**不隔离与时间片**（驱动级轮转，无隔离）、**MPS**（软显存上限 + SM 比例均分，同模型相同副本）、**MIG**（硬件分区：独立的 SM、L2、显存与带宽）；**HAMi** 在时间片之上用 `libvgpu.so` 拦截 CUDA 驱动 API，加按 MB 的显存配额与算力节流，故障域和时间片、MPS 一样仍是整卡。「安全」的程度取决于显存是否有硬边界、故障域是整卡还是分区、带宽与 L2 是否被切。决策：训练不切；有 SLA 的推理在 MIG 卡上用 MIG、需要弹性用 HAMi；开发环境用时间片；一个节点池一种策略。详见[第二章](#二共享的四个层次)、[第七章](#七回答核心问题三个小模型与一张-a100)。
[^q1]: **MIG `3g.20gb × 2`**：隔离性最好，故障域是 GI，一个服务 OOM 或 Xid 只影响自己；总吞吐份额由瓶颈决定——decode 看显存 slice 比例 1/2，prefill 看计算 slice 3/7；但 A100 只有 7 个计算 slice、8 个显存 slice，`3g.20gb × 2` 用尽显存 slice 且浪费一个计算 slice，**只能放两个服务**，第三个没地方；改几何要清空 GPU，跨卡的 MIG 实例之间没有 P2P（[第三章](#三mig硬件分区与-k8s-的接线)）。**HAMi 按显存切三份**：超过配额的 `cudaMalloc` 在越界容器内失败，OOM 被限制在自己；但不切带宽、不切 L2，延迟随邻居波动；故障域仍是整卡——一个 Xid 三个全挂；总吞吐通常比 MIG 高（[第五章](#五hami软件层的显存与算力配额)）。**时间片三个副本**：无任何隔离，显存先到先得，context 切换有开销；每个服务要手动把 `--gpu-memory-utilization` 压到 0.3；40 GB 卡上这一种和 HAMi 都放得下三个 3B，三个 7B FP16 放不下（[第四章](#四时间片与-mpsdevice-plugin-的-sharing-配置)）。vLLM 的 `--gpu-memory-utilization` 在 MIG 与 HAMi 下自动按配额算，时间片与 MPS 下要手动调。详见[第七章](#七回答核心问题三个小模型与一张-a100)。
[^q2]: **时间片**：显存先到先得、没有配额，分两个阶段看：启动时一个服务多占了显存，后启动的加载权重就 OOM，起不来；都启动之后，一个服务再多要显存，另外两个的下一次新分配失败，已经占住的 KV cache 不受影响。MPS 有软显存上限，越界的分配只让越界者失败；但致命错误会让同卡全部客户端一起退出，MPS server 崩溃也一样；HAMi 把 OOM 限制在越界容器内；MIG 连 Xid 都隔离。详见[第四章](#四时间片与-mpsdevice-plugin-的-sharing-配置)、[第七章](#七回答核心问题三个小模型与一张-a100)。
