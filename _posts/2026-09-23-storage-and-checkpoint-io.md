---
layout: post
series: gpu-cluster-and-resources
title: "集群与资源（07）：存储与 checkpoint I/O——条带化、带宽与容量、数据与权重的读"
subtitle: "Storage and Checkpoint I/O: Striping, Bandwidth and Capacity, and Reading Data and Weights"
tags: [Kubernetes, GPU, 存储, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-09-23
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.16.0、GPU Operator v26.7.3 发布于本文日期之后。

训练任务每半小时写一次 checkpoint，在单机 NVMe 上几十秒写完；上了集群改写共享文件系统，一次 checkpoint 十几分钟，训练在这十几分钟里停着。没有报错，只是慢。推理服务扩容一个副本要拉 140 GB 权重，"扩容"这个动作的大部分时间花在了 I/O 上。

这与[《RDMA 进容器》](/rdma-networking-in-containers.html)里 NCCL 静默回落到 Socket 是同一类故障：引擎不报错，只是等。本篇讲存储这条管道在 Kubernetes 上怎么铺：先看一个文件怎样铺到多台存储服务器上，再把 checkpoint、训练数据、权重三类负载各要的带宽和容量算清楚，最后回到开头这个故障，看怎样找出慢在哪。

> **一个 8 节点 64 卡的训练任务，训练状态约 1 TB，每 30 分钟写一次 checkpoint，要求训练为此停顿不超过 1 分钟。存储要提供多少聚合写带宽？每个 rank 各写自己的分片、先拷到主机内存再后台写，这两种做法各自改变了哪个数字，代价是什么？[^q0]**

本篇讲到「文件怎样铺到服务器上」为止，不进具体存储产品的源码。checkpoint 里有什么、DCP 怎样保存和换卡数加载，在[《分布式 checkpoint》](/distributed-checkpoint-format-async-save-and-resharding.html)；本篇只接它的结论：要写多少字节、分成多少个文件。PyTorch 用 v2.16.0，GPUDirect Storage 的开关以 NVIDIA GPU Operator v26.7.3 为准，存储产品的行为按各自的公开文档，Lustre 按 Lustre wiki。带宽都是推算，只有第八章那段输出是跑出来的，环境写在原处。

## 一、总览

存储这一层先要懂一个机制：并行文件系统把文件切开，铺到多台服务器上（第三章）。带宽从这里来，「有时只有一台的速度」也是从这里来。三类负载再各取所需：checkpoint 要写得快、放得下（第四章），训练数据要缓存（第五章），权重要很多副本同时读（第六章）。第七章把这些卷接进 Pod，第八章验收和排查。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先列三类负载各要什么，再讲文件怎样铺到多台服务器，三类负载各用它一部分，最后接进 Pod、验收与排查
flowchart TB
    C2["<b>三类需求与方案定位（第二章）</b><br/>• 数据集、checkpoint、权重三种 I/O 画像：带宽、容量、重复读几遍<br/>• 并行文件系统、对象存储、缓存层、本地 NVMe 各接哪一类"]
    C3["<b>一个文件怎样铺到多台服务器（第三章）</b><br/>• 条带化：第 i 块给第 i mod n 个存储目标<br/>• 最忙的那个目标决定要写多久<br/>• checkpoint 目录和权重目录要设不同的条带"]
    subgraph GF["三条大流量"]
        direction TB
        C4["<b>checkpoint 的写与读（第四章）</b><br/>• 70B 的状态有多大、要多少聚合带宽<br/>• 分片与异步各改变哪个数<br/>• 一天 48 TB：留几份，恢复时怎样读"]
        C5["<b>训练数据的读（第五章）</b><br/>• 三种数据格式各要多少带宽<br/>• 对象存储 + 缓存层：命中、预热、淘汰<br/>• 缓存在哪台节点，调度器不知道"]
        C6["<b>推理侧的权重分发（第六章）</b><br/>• 扩容时间被 I/O 主导<br/>• 直挂、缓存、镜像、P2P、流式加载<br/>• GPUDirect Storage 什么时候值得"]
    end
    C7["<b>卷怎样进 Pod（第七章）</b><br/>• RWX PVC、本地盘、主机内存、存储网<br/>• Pod 重建之后哪些数据还在"]
    C8["<b>验收与排查（第八章）</b><br/>• dcp-bench.py：单文件、同步、异步三个数<br/>• 十几分钟的 checkpoint 慢在哪"]
    C9["<b>代价与边界（第九章）</b><br/>• 各留下什么、活多久<br/>• 每个机制引入的新问题"]
    C2 -->|"带宽要靠多台服务器一起出"| C3
    C3 -->|"写得最猛的一类先算账"| C4
    C3 -->|"读一遍还是很多遍"| C5
    C3 -->|"很多副本读同一份"| C6
    C4 --> C7
    C5 --> C7
    C6 --> C7
    C7 -->|"上线之前先量一次"| C8
    C8 --> C9
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef flow fill:#e3f2fd,stroke:#1565c0;
    classDef key fill:#fff3e0,stroke:#ef6c00;
    class C2,C7,C8,C9 base;
    class C4,C5,C6 flow;
    class C3 key;
```

**说明**：

- **三类需求**：三类负载的带宽、容量和重复读的次数差得很远，各落到不同的存储（[第二章](#二三类需求与方案定位)）。
- **条带化**：1 TB 写成一个文件，只有一台服务器在干活，要 13 分钟；写成 64 个文件铺开，50 秒（[第三章](#三一个文件怎样铺到多台服务器)）。
- **checkpoint**：从 70B 模型的训练状态算出聚合写带宽和容量，再看分片、异步各改变哪个数；核心问题在这里回答（[第四章](#四checkpoint-的写与读)）。
- **训练数据**：语言模型的语料、预先算好的特征、原始小文件是三种读法，缓存层只对反复读的有用（[第五章](#五训练数据对象存储加缓存层)）。
- **权重分发**：推理副本扩容的时间大半花在读权重上，几种方案各省掉哪一段（[第六章](#六推理侧的权重分发)）。
- **进 Pod、验收**：卷、本地盘、主机内存、存储网怎样写进 Pod，上线前量哪几个数，慢了怎样找（[第七章](#七卷怎样进-pod)、[第八章](#八验收与排查)）。

### 1. 引擎的需求

训练框架与推理引擎在存储这一层的需求，可以从 dataloader、PyTorch 的 checkpoint 路径和推理副本的加载过程倒推出来：

| 需求 | 来源 | 不满足时的表现 |
|---|---|---|
| 数据集：小块随机读，常要反复读 | dataloader 多进程读 | GPU 等 I/O，利用率锯齿 |
| checkpoint：大块顺序写、突发 | 每 N 步一次，写完才继续 | 训练停顿；写不完就下一次开始 |
| 权重：一次写多次读、并发读 | 推理副本扩容 | 扩容时间被 I/O 主导 |

Table: 存储层的引擎需求

三条的共同点是不满足时都不报错：dataloader 读不够，GPU 就等；`dcp.save` 写不完，训练就停着；权重没读完，副本就不 Ready。慢是唯一的症状，所以带宽需求要事先算出来。

### 2. K8s 的空缺

存储只有 PV/PVC 的接口。CSI 把"挂一个卷"标准化了，三类负载各自缺的东西都在它之上：

- **PVC 不表达带宽和并发写**：K8s 不知道这个卷是 Lustre 还是 NFS、带宽多少、能不能被 8 个 Pod 里的 64 个 rank 同时写。`VolumeAttributesClass`（v1.34 起 GA）能把 IOPS、吞吐这类参数交给支持它的 CSI 驱动，但调度器不据此判断带宽够不够。多数并行文件系统的带宽来自条带和服务器数量，也不靠这个字段。checkpoint 要的聚合写带宽只能由平台事先算出来、选对存储。
- **FUSE 挂载进程的寿命不归使用者**：缓存层的 FUSE 客户端是 DaemonSet 或 per-PVC 的 mount Pod，它重启时所有用这个卷的 Pod 的 I/O 一起中断，而这些 Pod 的 spec 里看不到它。数据集读取走的就是这条路。
- **节点上的缓存不进调度**：权重有没有缓存在某台节点的 NVMe 上，调度器不知道，副本可能被放到一台要冷读 140 GB 的节点上。

### 3. 平台的机制（全局图）

![存储这一层的全局图：数据集读、checkpoint 写、权重读三条路径](/img/in-post/storage-and-checkpoint-io-platform-overview.svg)

**说明**：

- ① 数据集读：dataloader 读缓存层 PVC，FUSE 客户端先查节点 NVMe 缓存，未命中才从对象存储拉，拉回后回填缓存。
- ② checkpoint 写：每个 rank 把自己的状态经 checkpoint 卷和并行文件系统客户端写成一个文件，64 个 rank 文件加一个 `.metadata`。图里画的是异步模式（`dcp.async_save`），状态先从显存拷到主机内存副本，训练继续，后台再写；同步模式（`dcp.save`）没有主机内存这一步。
- ③ 权重读有两种挂法：权重已经在并行文件系统上时只读直挂；源在对象存储时走缓存层，路径与 ① 相同。

### 4. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 三类需求与方案定位 | 数据集 / checkpoint / 权重的 I/O 画像 · 五类存储方案 |
| 三 | 一个文件怎样铺到多台服务器 | 条带化 · 1 TB 的三种铺法 · 目录的默认布局 |
| 四 | checkpoint 的写与读 | 70B 的状态有多大 · 聚合带宽 · 分片与异步 · 容量账 · 恢复时的读 · 回答核心问题 |
| 五 | 训练数据：对象存储加缓存层 | 三种数据格式 · 一次 `read()` 的路径 · 命中、预热与淘汰 · 缓存与调度 |
| 六 | 推理侧的权重分发 | 直挂、本地缓存、镜像、P2P、流式加载 · GPUDirect Storage 何时值得 |
| 七 | 卷怎样进 Pod | RWX PVC · 本地盘与 Pod 重建 · 主机内存 · 存储网 · GDS 的开关 |
| 八 | 验收与排查 | `dcp-bench.py` · 十几分钟的 checkpoint 慢在哪 |
| 九 | 代价与边界 | 对象住在哪里、活多久 · 每个机制引入的新问题 |
| 十 | 本文小结 | 要点 · 四栏表 · 源码位置 |
| 十一 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、三类需求与方案定位

### 1. 三类负载，三种 I/O 画像

训练与推理对存储提出三类完全不同的要求，混在一个"共享存储"上是大多数存储问题的根源：

| 负载 | 访问模式 | 带宽 | 容量 | 重复读几遍 |
|---|---|---|---|---|
| 数据集读取 | 多进程并发随机读、只读<br/>一次几 KiB（语料）到几 MiB（预先算好的特征） | 每秒几 MB 到每节点几百 MB，见[第五章](#1-三种数据格式三种读法) | TB～PB | 预训练语料常常只读一遍<br/>图像、视频每个 epoch 一遍 |
| checkpoint 写 | 每 rank 一个大文件顺序写、突发 | 每次几百 GB～几 TB，要在一两分钟内写完 | 每天几十 TB，要删旧的 | 几乎不读，恢复时全部 rank 一起读一次 |
| 权重分发 | 一次写、多次读；扩容时 N 个副本同时读同一份 | 每个副本几 GB/s，乘以同时扩容的副本数 | 每个模型几十～几百 GB | 每起一个副本读一遍 |

Table: 三类负载的 I/O 画像

### 2. 三类负载各放在哪种存储

| 方案类别 | 代表（公开文档） | 接口 | 擅长 | 不擅长 / 代价 |
|---|---|---|---|---|
| 并行文件系统 | 自建：Lustre · IBM Storage Scale (GPFS) · WEKA · BeeGFS<br/>云上托管：Amazon FSx for Lustre · Azure Managed Lustre · Google Cloud Managed Lustre | POSIX | 高聚合吞吐、大文件顺序读写、多客户端并发写 → checkpoint 的首选 | 小文件元数据（Lustre 尤甚）<br/>自建的运维重，托管的价格高<br/>需要专用客户端/内核模块 |
| 对象存储 | 云厂商的 S3 及兼容服务<br/>自建：Ceph RGW · SeaweedFS | S3 API | 便宜、无限扩展、跨集群共享、权重与数据集的"源" | 不是 POSIX<br/>小对象延迟高<br/>直接当训练读路径太慢 |
| 缓存 / 加速层 | JuiceFS · Alluxio · Fluid（K8s 上的数据编排，CNCF 孵化项目，下面接 JuiceFS、Alluxio 等） | POSIX（FUSE/CSI） | 把对象存储包装成有本地缓存的文件系统<br/>反复读的数据集与权重分发 | FUSE 开销<br/>缓存一致性<br/>首次读仍受对象存储限制<br/>元数据服务是新的单点 |
| 节点本地 NVMe | hostPath / local PV / emptyDir | POSIX | 最高带宽与 IOPS，零网络 | 不共享、随节点丢失<br/>只能做缓存或暂存 |
| NFS | 通用 NFS 服务 | POSIX | 简单、通用 | 单服务器带宽上限<br/>不适合 checkpoint 突发 |

Table: 存储方案定位

> [!NOTE] 自建对象存储为什么没有列 MinIO
>
> MinIO 社区版的 GitHub 仓库 2026 年已归档，不再更新，也不再修安全问题。已经在用的要规划迁移，新建的不要再选它。

把三类负载映射到方案：

- **数据集**：源放对象存储，前面放缓存层，缓存落节点本地 NVMe。反复读多个 epoch 时缓存命中率高；只读一遍的语料收益小，直接放并行文件系统或先拷到本地盘。
- **checkpoint**：并行文件系统直写，或先落本地 NVMe 再异步上传对象存储（[第四章](#四checkpoint-的写与读)）。关键是聚合写吞吐，元数据不重要。
- **权重**：已经放在并行文件系统上时，副本用只读 PVC 直接挂载；源在对象存储时，分发靠缓存层或节点本地缓存 + 预热（[第六章](#六推理侧的权重分发)）。

## 三、一个文件怎样铺到多台服务器

### 1. 条带化：打开文件时要到一张布局

并行文件系统有两类服务器：**元数据服务器**（Lustre 里叫 MDS）记文件名、权限和布局；**存储目标**（Lustre 里叫 OST，一个目标通常是一组磁盘）放数据，一套系统有几个到几百个。文件怎样分到各个目标上，由两个数决定：

- **stripe_size（条带大小）**：文件按多大切块。
- **stripe_count（条带数）**：这些块轮流放到几个目标上。

设条带大小 $$S$$、条带数 $$n$$，文件里偏移 $$x$$ 处的字节在第 $$\lfloor x/S \rfloor$$ 块，这一块放在布局里的第 $$\lfloor x/S \rfloor \bmod n$$ 个目标上。代入一个 32 MiB 的文件：

![条带化：客户端拿到布局后，把文件的 8 块轮流写到 4 个存储目标](/img/in-post/storage-and-checkpoint-io-striping.svg)

**说明**：

- ①② 只在打开文件时发生一次，拿到的布局只有几个数。
- ③ 之后的读写由客户端直接和存储目标通信，不再经过元数据服务器。所以大文件的带宽随目标个数增长；小文件每次 `open` 都要问一次元数据服务器，瓶颈在那里。
- 颜色是目标：0、4 在目标 0，1、5 在目标 1。4 个目标同时写，这个文件的带宽就是单个目标的 4 倍。
- 条带数是 1 时，整个文件都在一个目标上。这是 Lustre 自己的默认值，下一节的问题就出在这里。

### 2. 最忙的那个目标，决定要写多久

一次 checkpoint 要等所有字节都落盘才算完，所以时间由分到数据最多的那个目标决定：

$$
T = \frac{\text{最忙的目标分到的字节}}{\text{单个目标的带宽}}
$$

设一套存储有 16 个目标，每个写 1.25 GB/s，合起来 20 GB/s（示意数字）。同样是 1 TB，三种铺法差 16 倍：

![1 TB 的三种铺法：格子里是每个存储目标分到多少，最忙的那个决定时间](/img/in-post/storage-and-checkpoint-io-ost-load.svg)

**说明**：

- **① 13 分钟**：rank 0 汇总全部状态写一个文件，条带数是默认的 1。存储标称 20 GB/s，只有一个目标在干活。开头那个"十几分钟"，多半就是这样来的。
- **② 50 秒**：64 个 rank 各写一个文件，条带数还是 1，但 64 个文件轮流落在 16 个目标上。不用改条带，分片本身就把数据铺开了。
- **③ 100 秒**：文件个数一样，落点碰巧不匀，有的目标分到 8 个文件。Lustre 在各目标剩余空间差不多时轮流分配（②），差得多了改成按剩余空间加权随机，就会变成 ③。快写满的文件系统变慢，有一部分是这个原因。

把条带数调大，能把不匀抹平一些。下面是 `stripe.py` 算的（两种落点各代表一个极端，随机那列是 2000 次的平均）：

| 文件数 | 条带数 | 轮流分配 | 随机落点 |
|---|---:|---:|---:|
| 1 个 1 TB | 1 | 800 s | 800 s |
| ^^ | 4 | 200 s | 200 s |
| ^^ | 16 | 50 s | 50 s |
| 64 个 15.6 GB | 1 | 50 s | 98 s |
| ^^ | 4 | 50 s | 70 s |
| ^^ | 16 | 50 s | 50 s |

Table: 16 个存储目标、每个 1.25 GB/s 时写完 1 TB 要多久（推算）

### 3. checkpoint 和权重，条带要分开设

Lustre 文件的布局在创建时就定了，之后改不了，要改只能重新拷一遍（`lfs migrate`）。目录可以设默认布局，新建的文件都继承它，已有的文件不变。所以办法是**按目录设，先设好再写**：

```bash title="按目录设默认布局（Lustre 的 lfs 命令）"
lfs setstripe -c 4  /lustre/ckpt        # checkpoint：文件本来就多，4 个目标够了
lfs setstripe -c -1 /lustre/weights     # 单个大权重文件：铺满所有目标
lfs getstripe /lustre/ckpt/step-1000/__0_0.distcp    # 看一个文件实际落在哪几个目标上
```

- **checkpoint 目录**：每次写几十到上千个文件，文件之间已经铺开了，条带数设小一点。条带数越大，一个文件要和越多的目标打交道，任何一个目标慢都会拖住它。
- **权重目录**：140 GB 如果是一个文件，条带数 1 要读 112 秒，16 只要 7 秒，前提是客户端的网卡跟得上 20 GB/s。Hugging Face 格式的权重通常已经拆成几十个 5 GB 左右的文件，情况和 checkpoint 一样；麻烦的是合并成单个大文件的那种。
- **先看默认值**：各站点改过的默认值不一样，用 `lfs getstripe -d <目录>` 看。2023 年 8 月之后建的 Amazon FSx for Lustre 默认用渐进式布局（progressive file layout）：文件前 100 MiB 条带数 1，到 10 GiB 是 8，到 100 GiB 是 16，再往后是 32，多数情况下不用改。

其他并行文件系统也把文件切块铺开，只是叫法不同、多数不用手工设，以各自文档为准。要问供应商的问题是同一个：**一个文件最多能用上几台服务器。**

## 四、checkpoint 的写与读

### 1. 一个 70B 模型的训练状态有多大

混合精度 + Adam 的训练状态，每个参数：

| 状态 | 每参数字节 |
|---|---|
| BF16 参数 | 2 字节 |
| FP32 主参数（master） | 4 字节 |
| Adam 一阶动量 m（FP32） | 4 字节 |
| Adam 二阶动量 v（FP32） | 4 字节 |
| **合计** | **14 字节 / 参数** |

Table: 70B 模型每个参数的训练状态

70B 参数 × 14 字节 ≈ 980 GB，取整就是 **1 TB 量级**（不含 dataloader 状态、<span class="inline-tip" data-tip="random number generator，随机数生成器">RNG</span> 状态和可选的梯度）。这个数字与并行策略无关：无论 TP/PP/DP 怎么切，整个任务的状态总量就是这么多，只是分布在不同 rank 上。ZeRO（Zero Redundancy Optimizer，DeepSpeed 的分片优化器）/FSDP（Fully Sharded Data Parallel，把参数、梯度、优化器状态切到各卡的数据并行） 把优化器状态分片后，每个 rank 持有的是 1/DP 份，合起来仍是 1 TB。

FSDP2 直接用 FP32 参数训练、不另存一份 BF16，是 12 字节 / 参数，70B 约 840 GB。两种情况各自怎么来，见[《分布式 checkpoint》的「一共多少字节」一节](/distributed-checkpoint-format-async-save-and-resharding.html#3-一共多少字节)。

### 2. 聚合带宽

核心问题的设定：两次 checkpoint 之间训练 30 分钟，写要在 1 分钟内完成。

$$
B_{\text{agg}} = \frac{1\,\text{TB}}{60\,\text{s}} \approx 16.7\,\text{GB/s} \approx 133\,\text{Gb/s}
$$

分摊到 8 个节点，每节点 ≈ 2.1 GB/s 的持续写；分摊到 64 个 rank，每 rank ≈ 260 MB/s。这三个数字分别对应存储系统的聚合吞吐、每节点网卡/客户端吞吐、每个进程的写吞吐。

**为什么是 1 分钟。** 同步 checkpoint 期间训练是停的。训练 30 分钟停 1 分钟，约 3% 的时间开销；写要 15 分钟时，每 45 分钟里只有 30 分钟在训练，有效吞吐掉三分之一。这就是开头那个"一次 checkpoint 十几分钟"的成本，它直接从任务级的 MFU 里扣。

**为什么是 30 分钟。** 这是题设。间隔决定故障时丢多少进度：64 卡 30 分钟，最坏丢 32 卡·小时，平均丢半个间隔、16 卡·小时。只按硬件故障算，不用存这么密：单卡平均 5 万小时坏一次，64 卡约 781 小时坏一次，写一次停 60 秒时，最优间隔约 5 小时（[怎么算](/distributed-checkpoint-format-async-save-and-resharding.html#3-最优间隔young-公式)）。实际的集群里，被抢占、调试、节点维护打断的次数比硬件故障多得多，间隔要按「多久被打断一次」来定。

### 3. 分片：让每个 rank 写自己的那份

不分片时，rank 0 把全部状态收过来再 `torch.save`：1 TB 先汇聚到一个节点，再由一个进程写一个文件。主机内存放不下，单个写入者写不快，文件还可能只落在一个存储目标上（[第三章第 2 节](#2-最忙的那个目标决定要写多久)的 ①）。

PyTorch 的 Distributed Checkpoint（DCP）让**每个 rank 只写自己持有的分片**。总量还是 1 TB，写压力从一个进程摊到 64 个进程、从一个节点摊到 8 个节点。每 rank 260 MB/s 是每个进程都做得到的数字，瓶颈回到存储的聚合吞吐上。

![1 TB 训练状态的构成，以及分片后一个 rank 文件里是什么](/img/in-post/storage-and-checkpoint-io-rank-shard-layout.svg)

**说明**：

- 上面两条是总量：每个参数 14 字节，70B 参数约 1 TB，其中 140 GB 是 BF16 参数，其余 840 GB 是 FP32 主参数和 Adam 的两份动量。
- 中间一行是 `dcp.save` 写出的目录：默认每个 rank 一个 `__<rank>_0.distcp`，外加一个全局的 `.metadata`。
- 最下面是一个 rank 文件，约 15.6 GB。后面的两个数都从它来：同步写 1 分钟写完是每 rank 约 260 MB/s，异步写要每节点约 125 GB 主机内存。

`FileSystemWriter`（`torch/distributed/checkpoint/filesystem.py`）有两个参数直接影响存储：

- **`thread_count`（默认 1）**：每个 rank 用几个线程写，也就是最多写成几个文件。设成 4，64 个 rank 就写 256 个文件，铺得更匀，元数据操作也多 4 倍。
- **`sync_files`（默认 True）**：写完每个文件都 `fsync`，确认落盘才算写完。关掉会快，但掉电时可能留下不完整的文件。

分片还给平台带来一个后果：**恢复时 rank 数可以变**。16 节点存的 checkpoint 可以用 8 节点恢复，这对[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)讲的抢占与恢复很重要。

### 4. 异步：把 1 分钟变成秒级

同步写的 1 分钟里 GPU 是空转的。异步 checkpoint 把"写"拆成两步：先把状态从显存拷到主机内存（stage），训练立刻继续；再由后台线程或进程把主机内存里的副本写到存储（upload）。怎样调用、数据经过哪几块内存、哪里会重新停下来，见[《分布式 checkpoint》的「异步保存」一章](/distributed-checkpoint-format-async-save-and-resharding.html#七异步保存)。对存储来说，要紧的是写被摊到了整个间隔上：

![同步与异步 checkpoint 的时间线](/img/in-post/storage-and-checkpoint-io-sync-async-timeline.svg)

同步模式下存储在 1 分钟里被压满、其余时间空闲，带宽需求由"停顿能忍多久"决定；异步模式下训练只在 stage 期间停，存储写被摊到整个间隔上，带宽需求由"下一次 checkpoint 之前写得完"决定，但 host 内存里的副本要一直驻留到 upload 结束。于是算术变成：

| 项目 | 同步 `dcp.save` | 异步 `dcp.async_save` |
|---|---|---|
| 训练停顿 | 写完为止：1 TB / `B_agg` | D2H 拷贝：每 rank ~15.6 GB（1 TB / 64）经 PCIe 到 host 内存，秒级（PCIe 带宽以硬件为准）；异步 stage 时更短 |
| 对存储的带宽要求 | 16.7 GB/s（1 分钟写完） | 只需在下一次 checkpoint 之前写完：1 TB / 30 min ≈ 0.56 GB/s 聚合；实际留余量，取 2～3 GB/s |
| 新增的资源需求 | 无 | 每 rank ~15.6 GB pinned host 内存 × 8 rank/节点 ≈ 125 GB/节点；后台写与训练争 CPU 与网卡（若存储走同一张网卡） |
| 故障窗口 | 写完即持久 | host 内存里的副本在节点宕机时丢失；上一份仍在 |

Table: 同步与异步 checkpoint 的算术

> [!NOTE] Java 经验参照：异步化就是把活扔给线程池
>
> Java 里把一次 IO 异步化几乎是免费的：`executor.submit(() -> write(data))`，主线程立刻返回，多出来的只是队列里一个任务对象。异步 checkpoint 的"扔"这个动作本身就很贵——要先把状态从显存拷到 host 内存，而这份副本是每节点上百 GB 的 pinned memory，还要一直驻留到上传结束。
>
> 于是它改变的不只是时序，还有三样容量规划里的东西：训练 Pod 的 `requests.memory` 要算上这一份；后台上传会和训练抢 CPU 和网卡（所以存储网最好与 RDMA 网分开）；多了一个"最新一份还没落盘"的故障窗口。这不是 fire-and-forget，是拿内存和一致性换时间。

异步 checkpoint 把存储带宽需求从 16.7 GB/s 降到 0.56 GB/s，约 30 倍；按留余量后的 2～3 GB/s 算是 6～8 倍。代价是每节点上百 GB 的 host 内存和"最新一份可能还没落盘"的语义。平台要做的三件事在[第七章](#七卷怎样进-pod)：主机内存、存储网，以及监控 upload 的完成时间是否一直小于 checkpoint 间隔——一旦超过就会积压。

![checkpoint 的聚合写带宽，以及分片把它摊给谁](/img/in-post/storage-and-checkpoint-io-write-bandwidth.svg)

**说明**：

- 上半是存储要提供的聚合写带宽：同步写 16.7 GB/s，异步写的下限 0.56 GB/s，留余量后 2～3 GB/s。
- 下半是同步写的 16.7 GB/s 由谁来写：不分片时压在 rank 0 一个进程上，还要 1 TB 主机内存；分片后每个节点 2.1 GB/s、每个 rank 约 260 MB/s，总量不变。

### 5. 规模变了，哪个数跟着变

把同一套算术（14 字节/参数、30 分钟一次、同步要求 1 分钟写完）推到别的规模上，能看出哪一项随什么变化。下面全是推算，不是实测：

| 任务规模 | 状态总量 | 同步：聚合写 | 同步：每节点 | 同步：每 rank | 异步：聚合写（30 min 内） | 异步：pinned host 内存 / 节点 |
|---|---|---|---|---|---|---|
| 7B，8 卡 1 节点 | ≈ 0.1 TB | 1.6 GB/s | 1.6 GB/s | 204 MB/s | 0.05 GB/s | ≈ 98 GB（整份状态压在一个节点） |
| 70B，64 卡 8 节点（本文设定） | ≈ 1 TB | 16.7 GB/s | 2.1 GB/s | 260 MB/s | 0.56 GB/s | ≈ 125 GB |
| 70B，1024 卡 128 节点（DP 扩到千卡） | ≈ 1 TB（总量与并行策略无关） | 16.7 GB/s | 0.13 GB/s | 16 MB/s | 0.56 GB/s | ≈ 8 GB |
| 405B，1024 卡 128 节点 | ≈ 5.7 TB | 95 GB/s | 0.74 GB/s | 92 MB/s | 3.2 GB/s | ≈ 44 GB |

Table: 不同任务规模下 checkpoint 的写带宽需求

**说明**：

1. **聚合写带宽只跟状态总量挂钩**，与卡数无关——同一个 70B 从 64 卡扩到 1024 卡，存储侧的 16.7 GB/s 一分不少，只是摊到每节点、每 rank 的份额变小了；
2. **千卡训练更大的模型时，同步写要的聚合带宽（这里 95 GB/s）对大多数集群配套的并行文件系统都是很高的要求**（能否达到以具体部署为准），异步才把它拉回到几 GB/s 的量级——这是"千卡任务默认异步 checkpoint"的算术依据；
3. **异步的 host 内存代价随节点数摊薄**：每节点要放的副本 = 状态总量 ÷ 节点数，前提是每份状态只有一个 rank 持有（FSDP、ZeRO 分片就是这样），多个 rank 重复持有的部分要另外加上。本文设定每节点约 125 GB；单节点跑 7B，整份约 0.1 TB 的状态都压在这一台上，也要近 100 GB；128 节点时 70B 只剩约 8 GB。

### 6. 容量：一天写 48 TB，留几份

带宽之外，选型还要一个数：放得下吗。每 30 分钟一份、每份 1 TB，一天 48 份就是 48 TB，跑 30 天全留要 1.44 PB。不可能全留，通常留三层：

| 留什么 | 用来做什么 | 份数 | 占多少 |
|---|---|---:|---:|
| 最近 3 份 | 故障恢复 | 3 | 3 TB |
| 最近 7 天，每 4 小时一份 | loss 跳变时退回去 | 42 | 42 TB |
| 里程碑，每天一份，永久留 | 评测、分支实验 | 30 | 30 TB |

Table: 70B 任务跑 30 天的 checkpoint 容量（示意的保留策略）

合计约 75 TB，再加写到一半的那一份。几件容易漏的事：

- **一套存储通常不止一个任务在写。** 几个团队共用时要给每个目录设配额，否则一个任务写满，所有任务的 checkpoint 一起失败。
- **长期留的移到对象存储。** 里程碑只写不改、很少读，不用占并行文件系统。
- **删除也要时间，也要元数据操作。** 每份几十到上千个文件，在并行文件系统上删一个大目录要几十秒，要放到后台。
- **不要写满。** 快满时新文件的落点会变得不匀（[第三章第 2 节](#2-最忙的那个目标决定要写多久)的 ③），写会变慢。

### 7. 恢复：所有 rank 同时读

checkpoint 平时不读，一读就是全体一起读：任务重启后，64 个 rank 同时加载。

- **每份状态只有一个 rank 持有时**（FSDP2），读的总量和写一样，1 TB 在 16.7 GB/s 下也要 1 分钟。
- **多个 DP 副本各要一份参数时**，读比写多。64 卡按 TP 8 × DP 8 切，BF16 参数 140 GB 写的时候只写一份，读的时候 8 个副本各读一份，是 1.12 TB，加上 840 GB 的 FP32 主参数和动量，一共约 2 TB，要 2 分钟。
- 这段时间整个任务的卡都在等，还要加上检测和重新调度，见[《容错与弹性（上）》](/fault-tolerance-fast-recovery.html)。

所以验收时读和写都要测。读带宽低于写的存储并不少见，本地盘上留一份最近的 checkpoint，能让大多数节点不用从共享存储读（[《分布式 checkpoint》的「两级存储」一节](/distributed-checkpoint-format-async-save-and-resharding.html#1-两级存储)）。

> [!NOTE] 市面上的存储能到多少
>
> MLPerf Storage v3.0（2026 年 9 月）有 checkpoint 一项，模拟 Llama 3 不同规模的保存和加载。[StorageReview 整理的结果](https://www.storagereview.com/news/mlperf-storage-v3-0-877-gib-s-checkpoints-a-cloud-first-and-a-leaderboard-turned-over)里，70B 这一档有一套 3 节点的全闪系统写 307 GiB/s、读 540 GiB/s；云上托管的 Azure Managed Lustre 用 4096 TiB 的容量跑出 642 GiB/s 的写。这些是厂商各自调到最好的成绩，用来看上限；自己的集群能到多少，要按[第八章](#八验收与排查)自己测。

### 8. 回答核心问题：两种做法各改变了哪个数

题设：8 节点 64 卡、训练状态约 1 TB、每 30 分钟一次、停顿不超过 1 分钟。

| 做法 | 改变的数 | 不变的数 | 代价 |
|---|---|---|---|
| 同步写，不分片 | —— | 聚合写 16.7 GB/s 全压在 rank 0 一个进程、一张网卡上 | 要 1 TB 主机内存汇聚；单进程写不到 16.7 GB/s，停顿远超 1 分钟 |
| 每个 rank 写自己的分片（`dcp.save`） | 谁来写：每节点 2.1 GB/s、每 rank 约 260 MB/s | 聚合写 16.7 GB/s，存储侧一分不少 | 存储要真有 16.7 GB/s 的聚合吞吐，文件还要铺得匀；恢复时多一步按 `.metadata` 重新分片 |
| 先拷到主机内存再后台写（`dcp.async_save`） | 停顿从 1 分钟降到秒级的显存到主机内存拷贝；聚合写降到 0.56 GB/s，留余量 2～3 GB/s | 状态总量 1 TB、每 rank 约 15.6 GB | 每节点约 125 GB pinned 主机内存；后台写与训练争 CPU 和网卡；upload 完成前节点宕机，最新一份丢失 |

Table: 核心问题的答案：同步、分片、异步各改变了哪个数

三个数都在[第 4 节](#4-异步把-1-分钟变成秒级)那张带宽图上：分片改变的是图的下半（谁来写），异步改变的是上半（要多大的聚合带宽）。两者叠加用：分片让每个进程写得动，异步让存储不必为 1 分钟的峰值配带宽。

## 五、训练数据：对象存储加缓存层

### 1. 三种数据格式，三种读法

训练数据要多少带宽，差别来自格式：

| 格式 | 一次读多少 | 要多少带宽 | 读几遍 | 放哪里 |
|---|---|---|---|---|
| **语言模型语料**：离线分好词的几个大 `.bin` | 几 KiB，在大文件里随机跳 | 很小：64 张 H100 训 8B，[约 2.1 MB/s、每秒约 750 次读](/training-data-pipeline-sample-to-token.html#七吞吐与读放大) | 常常一遍 | 并行文件系统，或先拷到本地 NVMe |
| **预先算好的特征**：图像、视频的 latent，打成 tar 分片 | 顺序读，每样本几 MiB | 大：每节点[约 309 MiB/s](/multimodal-training-data-pipeline-decoding-and-latent-caching.html#5-训练时要读多少字节)，32 个节点就是 10 GB/s | 每个 epoch 一遍 | 对象存储 + 缓存层 |
| **原始小文件**：一张图一个文件 | 几十到几百 KiB，每个文件一次 `open` | 不大，但元数据操作多 | 每个 epoch 一遍 | 先打成 tar 分片再训；打不了就用元数据独立的缓存层 |

Table: 三种训练数据的读法

**说明**：

- 语料的带宽小到任何存储都给得起，慢往往是因为**读放大**：要几 KiB，客户端却从对象存储取回一整块几百 MiB。所以语料要用能按字节随机读的存储。
- 小文件的瓶颈在元数据服务器，不在带宽。打成 tar 分片之后，几千个文件变成一次 `open` 加顺序读。

### 2. 一次 `read()` 经过哪些组件

缓存层（JuiceFS、Alluxio，或用 Fluid 管理它们）在 Pod 里也只是一个 PVC，但一次 `read()` 在节点上要经过的组件比并行文件系统多得多——元数据和数据分两条路，数据又按缓存命中与否分两条：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：缓存层文件系统里一次 read() 的路径：FUSE 客户端分元数据与数据两条路，数据再按本地缓存命中与否分两条
flowchart TB
    subgraph podside["训练 Pod"]
        DL["<b>dataloader worker</b><br/>open / stat / read"]
        Mount["PVC 挂载点（FUSE 文件系统）"]
    end
    subgraph nodeside["同一节点上的 CSI node 侧"]
        FUSE["<b>FUSE 客户端进程</b><br/>• DaemonSet 或 per-PVC mount Pod<br/>• 占节点 CPU / 内存<br/>• 重启时使用者 I/O 中断"]
        Hit{"数据块在<br/>本地缓存？"}
        Cache["<b>本地 NVMe 缓存目录 → 数据沿原路返回 Pod</b><br/>• hostPath / local PV<br/>• 容量与驱逐策略决定命中率"]
    end
    Meta["<b>元数据引擎</b><br/>• JuiceFS：Redis / TiKV 等<br/>• Alluxio：master<br/>• open / stat 全走这里：小文件性能的来源，也是新的单点"]
    Obj["<b>对象存储（S3 及兼容实现）</b><br/>数据集与权重的源"]

    DL --> Mount --> FUSE
    FUSE -- "元数据请求" --> Meta
    FUSE -- "数据请求" --> Hit
    Hit -- "命中：本地 NVMe 带宽" --> Cache
    Hit -- "未命中：首次读受对象存储吞吐限制" --> Obj
    Obj -- "回填缓存，再从缓存返回" --> Cache

    classDef hot fill:#e3f4e1,stroke:#2e7d32;
    classDef cold fill:#fde2e2,stroke:#c0392b;
    classDef spof fill:#fff4d6,stroke:#b7791f;
    class Cache hot;
    class Obj cold;
    class Meta,FUSE spof;
```

绿色是命中后的热路径（数据集第二个 epoch 起、权重第二个副本起走的路），红色是冷路径，黄色是平台要额外运维的两个进程——图里的它们的代价在[第 5 节](#5-fuse-进程谁在运维它)。

### 3. 缓存里有哪些块：命中、预热与淘汰

缓存的单位不是文件，是**块**。以 JuiceFS 社区版为例，文件按 4 MiB 切块（可在建文件系统时改），每块是对象存储里的一个对象，也是本地缓存的一个单位。每个节点各缓存各的，互不相通。把一个文件画成 8 块：

![缓存层里各节点有哪些块：读了一会儿、预热之后、缓存盘放不下时](/img/in-post/storage-and-checkpoint-io-cache-blocks.svg)

**说明**：

- **① 命中看块、看节点**：节点 2 有块 1，节点 1 读块 1 还是要回源。JuiceFS 社区版的缓存只在本机，企业版和 Alluxio 能让节点之间互相取。
- **② 预热**：开训前把数据读进缓存，第一个 epoch 就不用等。JuiceFS 用 `juicefs warmup`，Fluid 用一个 `DataLoad` 对象，声明哪个数据集、哪个路径。
- **③ 缓存盘要放得下整个数据集**。按最近使用淘汰的缓存遇上「从头到尾反复读」，差一点放不下就几乎全不命中：读到末尾时开头已经被淘汰，下一遍从头又要回源。随机打乱时好一些，命中率大约等于缓存容量除以数据集大小。

所以给缓存盘定容量时，要问的是「这个节点上的几个任务，各要读多大的数据集」，不是「数据集一共多大」。放不下时，换成每个节点只读固定的几个分片，比加大共享存储管用。

### 4. 缓存在哪台节点，调度器不知道

任务重启后换了一批节点，缓存就白热了。Kubernetes 的调度器不看缓存在哪，要平台把它写成节点亲和性：

- **自己写**：预热任务跑完给节点打标签，训练 Pod 用 `preferredDuringSchedulingIgnoredDuringExecution` 优先选这些节点。
- **用 Fluid**：它给有缓存的节点打 `fluid.io/s-<命名空间>-<数据集>` 标签，再由 webhook 给用这个数据集的 Pod 自动加上亲和性。默认是「优先」，给 Pod 打上 `fluid.io/dataset.<数据集>.sched: required` 标签，就变成「必须」。

用「优先」还是「必须」，看缓存和卡哪个更稀缺。训练任务要凑齐一整组卡，写成「必须」常常让任务排不上，一般只用「优先」。这条偏好也会和[拓扑约束](/ai-job-scheduling-gang-queue-topology.html#七拓扑感知调度)竞争，拓扑应当排在前面：慢一个 epoch 的读，比每一步 all-reduce 都慢划算。

### 5. FUSE 进程：谁在运维它

缓存层把文件系统的实现放在一个用户态进程里（FUSE），它跑在节点上，不在使用者的 Pod 里。两件事要平台管：

- **进程跑在哪、谁会重启它。** JuiceFS、Alluxio 的 CSI 通常以 DaemonSet 或 per-PVC 的 mount Pod 运行这个进程。它的 CPU 和内存是平台开销；升级 CSI 或 mount Pod 重启期间，用着这个卷的训练 Pod 的 I/O 可能中断（各产品的平滑升级能力以其文档为准）。
- **缓存目录放在哪块盘。** 用 `hostPath` 还是 `local` PV 影响 Pod 的可迁移性；和系统盘共用一块时，缓存写满会触发 kubelet 的磁盘压力驱逐，把 Pod 赶走。

## 六、推理侧的权重分发

### 1. 问题：扩容时间被 I/O 主导

一个 70B BF16 模型的权重约 140 GB。推理副本扩容时，从对象存储拉到本地、加载进显存，这一步的时间由"读 140 GB 的吞吐"决定：1 GB/s 要两分多钟，200 MB/s 要十几分钟。而扩容往往是并发的——高峰来了要同时起 4 个副本，4 个副本同时读同一份文件，对象存储或文件系统的热点就出现了。《推理副本与扩缩容》讲扩缩容时会把这一段计入"扩容时间分解"；本篇讨论平台能做什么。

权重已经放在并行文件系统上时不需要分发：副本用只读 PVC 直接挂载，按 5 GB/s 的读吞吐算，140 GB 约 30 秒读完，是最快的路径。代价是推理节点也要装并行文件系统的客户端，而且推理读与训练的 checkpoint 写共用同一套存储的带宽。下一节的几种方案针对源在对象存储的情况。这些方案在 KServe 里怎么配（`pvc://` 直挂、`storage-initializer` 下载、`oci://` modelcar、`LocalModelCache` 预拉）见《Serving 平台选型》；本篇只算各条路径的读取时间、给出选择顺序。

### 2. 几种方案与 GPUDirect Storage

| 方案 | 做法 | 适合 | 代价 / 边界 |
|---|---|---|---|
| 节点本地 NVMe 缓存 | 权重第一次读时落到节点 NVMe（缓存层 CSI 自动做，或 `DaemonSet` 预热），后续副本直接本地读 | 同一模型在同一批节点上反复扩缩（最常见的情况） | 首个副本仍要冷读<br/>缓存占盘<br/>节点池变动后要重新预热<br/>缓存驱逐策略 |
| 权重进镜像 | 把权重打进容器镜像的一层，靠镜像仓库与节点镜像缓存分发（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)的镜像预热与 P2P 分发同样适用） | 模型固定、版本少、节点数多（边缘/固定部署） | 镜像几十～上百 GB：仓库压力、拉取时间、版本更新要重打镜像；同一镜像在一台节点上只存一份，但换一版权重，这一层就要整层重拉<br/>用 image volume（Kubernetes v1.36 起 GA）把权重做成单独的镜像挂进来，换权重就不用重打推理镜像 |
| P2P 分发 | 节点之间互相传（Dragonfly 这类 P2P 镜像/文件分发，或缓存层自带的节点间读） | 大规模并发扩容（几十副本同时起） | 需要额外的 P2P 组件<br/>首个种子仍是冷读<br/>占用节点间网络（要与 RDMA 网分开） |
| 流式加载 | 边从对象存储下载边写进显存，不先落盘，多个连接并发读。vLLM v0.35.0 的 `--load-format runai_streamer`；`modelexpress` 走 ModelExpress 服务，由它缓存和分发 | 首个副本的冷读；节点没有大块本地盘 | 不落盘，下一个副本还要再读一遍源<br/>对象存储的出口带宽成为上限 |
| GPUDirect Storage（GDS） | 存储 → 显存的 DMA 路径（`nvidia-fs` 驱动，GPU Operator `spec.gds.enabled` 部署），绕过 host 内存 | 单节点本地 NVMe 或支持 GDS 的并行文件系统上、CPU 成为瓶颈时 | 需要 GDS 支持的文件系统与驱动<br/>引擎要用 `cuFile` API 读<br/>GPU Operator 里标为实验性 |

Table: 权重加载的几种方案

![推理副本读 140 GB 权重的几条路径：经过哪些位置、读完要多久](/img/in-post/storage-and-checkpoint-io-weight-paths.svg)

**说明**：

- 每一行是一条路径，格子是权重经过的位置，右边是读完 140 GB 的时间；只有 ① ② 两行正文给得出数，③ 到 ⑥ 的快慢取决于节点本地盘和节点间网络。
- ①② 的速度按一个副本独占算。4 个副本同时扩容时它们读的是同一份文件，源上出现热点，速度要由同一套存储分摊；① 还要和训练的 checkpoint 写共用带宽。
- ③④ 是第一次之后的路径（绿色）：首个副本仍走 ② 冷读，之后从本地缓存或邻居节点拿。⑥ 只省掉主机内存那一跳，对 ② 这种受网络限制的场景没有帮助。

选择顺序通常是：先用缓存层 + 本地 NVMe（覆盖大多数场景）；首个副本等不起就加流式加载；并发扩容规模大了加 P2P；只有模型固定且节点多才考虑权重进镜像。

GDS 解决的是另一个瓶颈——当 NVMe 已经很快而 host 内存拷贝与 CPU 成为限制时，它把存储读直接送进显存；对"从对象存储拉权重"这类受网络限制的场景没有帮助。GDS 是否值得用，加载权重时用 `top` 看 CPU、用 `iostat` 看 NVMe：CPU 打满而 NVMe 还有余量，才是它的场景。

## 七、卷怎样进 Pod

### 1. 共享卷：RWX 的 PVC

checkpoint 卷和数据集卷在 Pod 里都是一个 PVC，差别在 StorageClass 背后是谁：

```yaml title="两个共享卷：checkpoint 接并行文件系统，数据集接缓存层"
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: ckpt
spec:
  accessModes: ["ReadWriteMany"]     # 8 个 Pod 里的 64 个 rank 同时写同一个目录
  storageClassName: parallel-fs      # 换成集群里并行文件系统的 StorageClass
  resources:
    requests:
      storage: 100Ti                 # 第四章第 6 节的容量账，加余量
---
apiVersion: storage.k8s.io/v1
kind: StorageClass
metadata:
  name: juicefs-dataset
provisioner: csi.juicefs.com         # 参数以 JuiceFS CSI Driver 的文档为准
reclaimPolicy: Retain
parameters:
  csi.storage.k8s.io/provisioner-secret-name: juicefs-secret       # 元数据引擎与对象存储的地址
  csi.storage.k8s.io/provisioner-secret-namespace: kube-system
  csi.storage.k8s.io/node-publish-secret-name: juicefs-secret
  csi.storage.k8s.io/node-publish-secret-namespace: kube-system
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: dataset
spec:
  accessModes: ["ReadWriteMany"]     # 导入数据的任务写；训练 Pod 挂载时设 readOnly: true
  storageClassName: juicefs-dataset
  resources:
    requests:
      storage: 10Ti
```

**说明**：

- `ReadWriteMany` 是硬要求：`ReadWriteOnce` 的卷只能挂在一台节点上，第二个 Pod 会一直停在 `ContainerCreating`。
- `requests.storage` 会不会真的限制用量，取决于 CSI 驱动有没有把它变成配额。没有的话，要在文件系统里另设。
- 很多集群不走 CSI，直接在节点上挂好并行文件系统，再以 `hostPath` 进 Pod。它绕过了 CSI 的生命周期管理，但对全集群共享、长期不变的文件系统是常见做法。

### 2. 本地盘：Pod 重建之后数据还在不在

本地 NVMe 有三种挂法，差别在 Pod 没了之后：

| 挂法 | 容器重启 | Pod 重建，回到同一台节点 | Pod 重建，换了节点 | 适合 |
|---|---|---|---|---|
| `emptyDir` | 在 | **没了** | 没了 | 单个 Pod 的临时空间 |
| `hostPath` | 在 | 在 | 留在旧节点上，新 Pod 看不到 | 缓存目录、本地 checkpoint；要自己清理 |
| `local` PV + PVC | 在 | 在 | **换不了**：PV 的节点亲和性把 Pod 钉在原来的节点上 | 每台节点固定跑一个 Pod 的服务 |

Table: 本地盘的三种挂法，数据活多久

放本地 checkpoint 时，`emptyDir` 等于没存：训练任务重启一般会重建 Pod。用 `hostPath`，回到原节点的 rank 能直接读自己那份，换了节点的从邻居副本拿。`local` PV 不适合训练任务：那台节点坏了，Pod 就一直 Pending。

### 3. 主机内存：异步 checkpoint 的那一份

异步 checkpoint 在每个节点上多占约 125 GB 主机内存，要写进 Pod：

```yaml title="给异步 checkpoint 留主机内存（片段）"
resources:
  requests:
    memory: 400Gi          # 训练本身 + 约 125 GB 的副本 + 页缓存余量
  limits:
    memory: 400Gi
volumeMounts:
- {name: shm, mountPath: /dev/shm}
# ...
volumes:
- name: shm
  emptyDir: {medium: Memory, sizeLimit: 160Gi}    # 用后台进程写时，副本放在 /dev/shm 里
```

- 少算这一份，表现是**第一次 checkpoint 时 Pod 被 OOMKilled**，前面训练一直正常。
- `medium: Memory` 的 `emptyDir` 也计入容器的内存上限，不是另外的一份。

### 4. 存储网和 RDMA 网分开

后台写 checkpoint 时，训练还在做 all-reduce。两者走同一张网卡就会互相拖慢，而且只在写的那几分钟里慢，很难查。做法是存储走另一张网卡：并行文件系统的客户端按服务器地址选路，把存储服务器放在单独的网段即可，不用给 Pod 加网卡。网卡不够时，在交换机上给存储流量单独的优先级。

### 5. GPUDirect Storage 的开关

GPU Operator 部署它的方式：`ClusterPolicy` 的 `spec.gds.enabled`（`GPUDirectStorageSpec`）在驱动 DaemonSet 里加一个 `nvidia-fs-ctr` 容器加载 `nvidia-fs` 驱动，并给 device plugin 设 `GDS_ENABLED` 与 `MOFED_ENABLED`，让请求 GPU 的容器同时挂入 `/dev/nvidia-fs` 与 `/dev/infiniband`。

## 八、验收与排查

### 1. 上线之前量三个数

配套代码 [`storage/dcp-bench.py`](https://github.com/arganzheng/ai-learning-labs/tree/main/gpu-cluster-and-resources/storage) 是一个 torchrun 脚本，在挂好的 PVC 上量三个数：

- **单文件写**：只有 rank 0 写一个文件，单个写入者能到多少。
- **同步的 `agg`**：所有 rank 一起 `dcp.save`，存储的聚合写带宽。
- **异步的 `stage`**：`dcp.async_save` 返回之前，训练被挡住多久。

```python title="dcp-bench.py：同步和异步各怎样计时（节选）"
def run_sync(state, path, threads):
    writer = FileSystemWriter(path, thread_count=threads, sync_files=True)
    t0 = barrier_time()
    dcp.save(state, storage_writer=writer)
    t1 = barrier_time()
    return t1 - t0


def run_async(state, path, threads):
    writer = FileSystemWriter(path, thread_count=threads, sync_files=True)
    t0 = barrier_time()
    fut = dcp.async_save(state, storage_writer=writer)
    t_stage = time.perf_counter() - t0  # 训练线程被阻塞的时间（stage）
    # v2.16.0：返回 Future 或 AsyncSaveResponse（有 upload_completion）
    upload = getattr(fut, "upload_completion", fut)
    upload.result()
    t1 = barrier_time()
    return t_stage, t1 - t0
```

`async_save` 会检查进程组有没有 CPU 后端，没有就报错 `A CPU backend must be enabled for async save`，所以 GPU 上要初始化成 `cpu:gloo,cuda:nccl`，不能只写 `nccl`。

下面是 GitHub Actions 的虚拟机上跑的结果：4 个进程、没有 GPU、只有一块系统盘。带宽没有参考意义，看的是三个数之间的关系：

```console title="4 个 rank 各写 0.5 GB，PyTorch 2.16.0，CPU + gloo"
$ torchrun --nproc-per-node=4 dcp-bench.py --path /home/runner/bench --gb-per-rank 0.5 --threads 1 --rounds 2
world=4 backend=gloo total=2.0 GB threads=1 path=/home/runner/bench
single file        total=   2.84s  rate=  0.18 GB/s
round 0 sync     total=  11.68s  agg=  0.17 GB/s
round 0 async    stage=  0.29s  total=  11.27s  agg=  0.18 GB/s
round 1 sync     total=  10.66s  agg=  0.19 GB/s
round 1 async    stage=  0.29s  total=  10.93s  agg=  0.18 GB/s
```

**说明**：

- **4 个 rank 一起写，还是 0.18 GB/s**，和一个文件一样快。因为只有一块盘，4 个文件都落在它上面。在并行文件系统上看到「聚合 ≈ 单文件」，说明文件没有铺开。
- **异步只挡住训练 0.29 秒**，后台仍要写 11 秒。存储没有变快，训练不用等了。
- `--threads 4` 时每个 rank 写 4 个文件，目录里一共 16 个 `.distcp`，同一块盘上变化不大（0.21 GB/s）。

在真集群上，`--gb-per-rank` 设成真实任务每个 rank 的状态大小，`--nnodes` 设成真实节点数，和下面的标准比：

| 量什么 | 标准（本篇的例子） | 不达标先查什么 |
|---|---|---|
| 同步的 `agg` | ≥ 16.7 GB/s；只用异步时 ≥ 3 GB/s | 下一节 |
| 异步的 `stage` | 明显小于一个 step，或只占间隔的 1% 以内 | 主机内存是不是 pinned、NUMA 亲和 |
| 单文件写 | ≥ 每 rank 需要的 260 MB/s | 客户端配置、单目标带宽 |
| 加载一次的时间 | 不超过写的 2 倍 | 参数有没有在 DP 副本之间重复读 |

Table: 存储验收的四项

运行起来之后，持续看两个数：**upload 用了多久**（要一直小于 checkpoint 间隔）和**文件系统剩余空间**。

### 2. 一次 checkpoint 十几分钟，慢在哪

回到开头的故障。单机几十秒，上集群十几分钟，没有报错。按下面的顺序查，每一步都把范围缩小一半：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：checkpoint 写得慢的排查顺序：先看写了几个文件，再看聚合和单文件的关系，再看是否一直慢
flowchart TB
    Q1{"目录里有几个大文件？"}
    A1["<b>不分片</b><br/>• rank 0 汇总后写一个文件<br/>• 改用 dcp.save"]
    Q2{"dcp-bench 的聚合带宽，<br/>和单文件差不多？"}
    A2["<b>文件没有铺开</b><br/>• lfs getstripe 看落在几个目标上<br/>• 改目录的默认条带，重新写<br/>• NFS：只有一台服务器，换存储"]
    Q3{"dcp-bench 达标，<br/>训练里却慢？"}
    A3["<b>和别的流量抢</b><br/>• 别的任务同时在写同一套存储<br/>• 存储和 RDMA 走同一张网卡"]
    Q4{"只有个别 rank 慢？"}
    A4["<b>某个目标或某台节点慢</b><br/>• 慢的文件都在同一个目标上：坏盘或快写满<br/>• 都在同一台节点上：客户端或网卡"]
    A5["<b>整套存储就这么快</b><br/>• 改异步，把写摊到整个间隔<br/>• 或加存储目标"]
    Q1 -->|"1 个"| A1
    Q1 -->|"每 rank 一个"| Q2
    Q2 -->|"是"| A2
    Q2 -->|"否，高得多"| Q3
    Q3 -->|"是"| A3
    Q3 -->|"否，一样慢"| Q4
    Q4 -->|"是"| A4
    Q4 -->|"否"| A5
    classDef ask fill:#e3f2fd,stroke:#1565c0;
    classDef ans fill:#fff3e0,stroke:#ef6c00;
    class Q1,Q2,Q3,Q4 ask;
    class A1,A2,A3,A4,A5 ans;
```

**说明**：

- 前两步的判断都不用登录存储服务器，`ls` 目录和跑一次 `dcp-bench.py` 就够。
- 「单机几十秒、集群十几分钟」最常见的是前两种：单机写的是本地 NVMe，一个文件也很快；换成并行文件系统，一个文件只用上一个存储目标。1 TB 除以 1.25 GB/s，正好是 13 分钟。
- 第三步要对时间：把慢的那几次 checkpoint 和别的任务的写入时间对在一起看。

## 九、代价与边界

### 1. 在节点、内存和持久存储上各留下什么

存储这一层留下的东西，寿命从"Pod 的一生"到"跨集群、跨重建"都有，分布在容器、节点、主机内存和持久存储上。

| 对象 | 谁创建 | 住在哪里 | 活多久 |
|---|---|---|---|
| PVC 与挂载点 | CSI driver | 容器 | Pod 的一生 |
| FUSE 客户端进程（缓存层的挂载实现） | DaemonSet 或 per-PVC 的 mount Pod | 节点 | 到它重启为止；重启时使用者的 I/O 中断 |
| 节点本地 NVMe 上的缓存块 | 缓存层 | 节点磁盘 | 到被淘汰；它在不在，决定下一次读是本地速度还是对象存储速度 |
| 异步 checkpoint 的 host 内存副本 | 训练进程 stage 的那一步 | 主机内存，每节点上百 GB | 从 stage 到 upload 结束——**这段时间里节点宕机，这一份就没了** |
| checkpoint 分片文件 | 每个 rank 写自己那一份 | 并行文件系统或对象存储 | 比写它的作业活得长 |
| 模型权重 | 一次写 | 对象存储 | 跨集群、跨重建，是推理扩容的"源" |

Table: 存储这一层在节点、内存和持久存储上留下的东西

**说明**：

**1、四个地方，四种可见性。**PVC 是 API 对象，`kubectl` 就能看；节点那一档（FUSE 客户端、NVMe 上的缓存块）要上节点看；持久存储那一档（checkpoint、权重）是文件，看得见也数得清；最麻烦的是 host 内存里那份还没上传的副本——它不在任何 API 对象里，`kubectl` 看不到，只能从指标里倒推。

**2、异步 checkpoint 换掉的不只是带宽，还换掉了一段寿命。**同步写是"存储在 1 分钟里被压满"，异步写是"每节点上百 GB 的 host 内存驻留到上传完成"。所以它有两个容易被漏掉的后果：训练 Pod 的 `requests.memory` 要算上这一份；多了一个故障窗口——节点在 upload 完成前宕机，最新那份就没了，只能退回上一份。

**3、表里要长期保留的数据只有两样：checkpoint 和权重。**缓存块丢了可以重新拉，host 内存副本只是中间态。这一层的全部工作——聚合写带宽、分片、异步、缓存、预热——都是在为这两样的读写路径服务。

### 2. 每个机制引入的新问题

| 机制 | 引入的新问题 | 不该用 / 要小心的场景 |
|---|---|---|
| 并行文件系统 | 运维重、专用客户端、内核模块与节点 OS 耦合<br/>贵 | 小集群、预算有限时，改用对象存储 + 缓存层 + 本地 NVMe 暂存 |
| 大条带数 | 一个文件要和更多目标打交道，任何一个慢都拖住它<br/>某个目标写满，跨它的文件都写不进去 | 大量小文件 |
| 缓存层（JuiceFS/Alluxio/Fluid） | FUSE 开销<br/>元数据服务是新单点<br/>缓存一致性<br/>mount Pod 重启影响所有使用者 | 频繁写的工作负载（缓存层对写的加速有限） |
| 流式加载权重 | 每个副本都重新读一遍源 | 同一批节点上反复扩缩（用本地缓存） |
| 异步 checkpoint | 每节点上百 GB pinned host 内存<br/>后台写抢 CPU/网卡<br/>"最新一份可能未落盘" | host 内存本来就紧张的节点（例如 CPU offload 的训练）<br/>存储网与 RDMA 网共用一张网卡 |
| 权重进镜像 | 镜像巨大，仓库与拉取压力 | 模型频繁更新、多版本共存 |
| GPUDirect Storage | 文件系统与驱动支持面窄<br/>实验性 | 网络受限的加载场景（没有帮助） |

Table: 每个机制引入的新问题

### 3. Kubernetes 管不到的部分

CSI 只是接口；带宽、并发、元数据这些属性全在存储系统本身。平台能做的是把三类负载分开、把需求算清楚、把条带设对、把缓存放对地方，而不是靠一个 StorageClass 解决所有问题。

## 十、本文小结

### 1. 要点回顾

- **三类负载**
  - 数据集：读得碎，常反复读；checkpoint：写得猛，几乎不读；权重：很多副本同时读同一份。
  - 并行文件系统给 checkpoint，对象存储加缓存层给数据集与权重，本地 NVMe 做缓存和暂存。
- **条带化**
  - 第 i 块放在第 i mod n 个存储目标上，n 是条带数，文件创建时就定了。
  - 写完的时间由最忙的那个目标决定：1 TB 一个文件要 800 秒，64 个文件铺匀要 50 秒，落点不匀要 100 秒。
  - 按目录设默认布局，先设好再写。
- **checkpoint 的账**
  - 70B × 14 字节 ≈ 1 TB；1 分钟写完要 16.7 GB/s，每节点 2.1 GB/s，每 rank 260 MB/s。
  - 分片改变谁来写，异步改变要多大的带宽（0.56 GB/s 起），代价是每节点约 125 GB 主机内存。
  - 一天 48 TB，分三层保留；恢复时所有 rank 一起读，有 DP 副本时读得比写多。
- **训练数据**
  - 语料要的带宽很小，怕读放大；预先算好的特征要的带宽大；小文件先打包。
  - 缓存按块、按节点算命中，缓存盘放不下整个数据集时，顺序反复读几乎全不命中。
- **权重分发**
  - 权重已在并行文件系统上：只读 PVC 直挂，按 5 GB/s 读 140 GB 约 30 秒。
  - 源在对象存储：本地 NVMe 缓存（默认）→ 流式加载（首个副本）→ P2P（大规模并发扩容）→ 权重进镜像（模型固定）。
  - GDS 只在 CPU 成为瓶颈时值得。
- **进 Pod 与验收**
  - `emptyDir` 随 Pod 消失，`hostPath` 留在节点上，`local` PV 把 Pod 钉在节点上。
  - 上线前量单文件、同步聚合、异步 stage 三个数；聚合和单文件一样快，就是没铺开。

### 2. 引擎需求 → K8s 空缺 → 平台机制 → 代价

| 引擎需求 | K8s 的空缺 | 平台机制 | 代价 |
|---|---|---|---|
| checkpoint 大块突发写 | PVC 不表达带宽和并发写 | 并行文件系统 RWX PVC，按目录设条带；DCP 分片 + 异步 | 存储贵/运维重；异步要 host 内存 |
| 数据集小块随机读 | FUSE 挂载进程的寿命不归使用者 | 对象存储 + 缓存层（JuiceFS/Alluxio/Fluid）+ NVMe | FUSE 开销<br/>元数据单点<br/>缓存一致性 |
| 权重并发读 | 节点上的缓存不进调度 | 本地 NVMe 缓存 / 流式加载 / P2P / 权重进镜像 / GDS | 缓存预热<br/>P2P 组件<br/>镜像巨大 |

Table: 引擎需求 → K8s 空缺 → 平台机制 → 代价：存储

### 3. 本篇涉及的源码位置

| 项目 | 路径 | 关键符号 / 内容 |
|---|---|---|
| PyTorch v2.16.0 | `torch/distributed/checkpoint/state_dict_saver.py` | `save` · `async_save` · `AsyncCheckpointerType`（`THREAD/PROCESS`）· `AsyncSaveResponse` |
| ^^ | `torch/distributed/checkpoint/filesystem.py` | `FileSystemWriter`（`single_file_per_rank/sync_files/thread_count/per_thread_copy_ahead`） |
| ^^ | `torch/distributed/checkpoint/staging.py` | `BlockingAsyncStager` · `DefaultStager` · `StagingOptions` |
| ^^ | `torch/distributed/checkpoint/state_dict.py` | `get_state_dict` · `StateDictOptions`（`full_state_dict/cpu_offload`） |
| ^^ | `torch/distributed/checkpoint/resharding.py` | 恢复时按元数据重新分片 |
| vLLM v0.35.0 | `vllm/config/load.py` | `load_format` 的取值：`runai_streamer` · `modelexpress` 等 |
| 配套代码 | [`storage/`](https://github.com/arganzheng/ai-learning-labs/tree/main/gpu-cluster-and-resources/storage) | `stripe.py`（铺法与时间）· `dcp-bench.py`（验收）· `expected/`（输出） |
| NVIDIA GPU Operator v26.7.3 | `api/nvidia/v1/clusterpolicy_types.go` | `GPUDirectStorageSpec`（`gds`） |
| ^^ | `controllers/object_controls.go` · `assets/state-driver/0500_daemonset.yaml` | `GDS_ENABLED` / `MOFED_ENABLED`；`nvidia-fs-ctr` |

Table: 本篇涉及的源码位置

## 十一、自测

1. 数据集读取、checkpoint 写、权重分发三类负载，各自对存储的首要要求是什么？各自映射到哪类方案？

   <details markdown="1"><summary>答案</summary>

   数据集：看格式。语料是大文件里的小块随机读，带宽很小，要能按字节随机读；预先算好的特征要大带宽，且每个 epoch 重复读，源放对象存储，前面放缓存层，缓存落节点本地 NVMe；小文件要元数据性能，最好先打包。checkpoint：每 rank 一个大文件顺序写、突发，要聚合写吞吐——并行文件系统直写，或先落本地 NVMe 再异步上传对象存储。权重：一次写、多次读，扩容时多个副本同时读同一份文件，要并发读吞吐——源在对象存储，分发靠缓存层或节点本地缓存加预热。

   </details>

2. 一个 70B 模型混合精度 + Adam 的训练状态为什么是 1 TB 量级？把同一个任务从 64 卡扩到 1024 卡，同步 checkpoint 要的聚合写带宽变不变？

   <details markdown="1"><summary>答案</summary>

   每个参数 14 字节：BF16 参数 2、FP32 主参数 4、Adam 一阶和二阶动量各 4；70B × 14 字节 ≈ 980 GB。状态总量与并行策略无关，所以 1 分钟写完要的聚合带宽仍是 16.7 GB/s，一分不少；变的是分摊：每节点从 2.1 GB/s 降到 0.13 GB/s，每 rank 从 260 MB/s 降到 16 MB/s。

   </details>

3. 每 30 分钟一次的同步 checkpoint，写 1 分钟和写 15 分钟，训练各损失多少时间？间隔为什么不能随便拉长？

   <details markdown="1"><summary>答案</summary>

   写 1 分钟：训练 30 分钟停 1 分钟，约 3% 的时间开销。写 15 分钟：每 45 分钟里只有 30 分钟在训练，有效吞吐掉三分之一。间隔决定故障时丢多少进度：64 卡 30 分钟，最坏 32 卡·小时、平均 16 卡·小时的重算。频率是"写开销"与"重算损失"之间的权衡，两者都和存储带宽挂钩。

   </details>

4. 把 `dcp.save` 换成 `dcp.async_save` 之后，哪个数字变小了？平台要为此多做哪三件事？

   <details markdown="1"><summary>答案</summary>

   训练停顿从"写完为止"变成显存到 host 内存的拷贝（每 rank 约 15.6 GB，秒级）；存储的带宽需求从 16.7 GB/s 降到 1 TB / 30 min ≈ 0.56 GB/s，留余量取 2～3 GB/s。平台要做的：训练 Pod 的 `resources.requests.memory` 算上每节点约 125 GB 的 pinned host 内存；存储网与 RDMA 网分开，否则后台写和 all_reduce 抢带宽；监控 upload 的完成时间是否一直小于 checkpoint 间隔，超过就会积压。另外多了一个故障窗口：节点在 upload 完成前宕机，最新那份就没了，只能退回上一份。

   </details>

5. 推理副本从对象存储拉 140 GB 权重很慢，开 GPUDirect Storage 有没有帮助？它适合什么场景？

   <details markdown="1"><summary>答案</summary>

   没有帮助：这个场景受网络限制，GDS 解决的是另一个瓶颈——NVMe 已经很快，而 host 内存拷贝与 CPU 成为限制时，把存储读直接送进显存。判断方法是加载权重时用 `top` 看 CPU、用 `iostat` 看 NVMe：CPU 打满而 NVMe 还有余量才是它的场景。拉权重慢的常规顺序是先用缓存层加本地 NVMe，首个副本等不起就加流式加载，并发扩容规模大了加 P2P，只有模型固定且节点多才考虑权重进镜像。

   </details>

6. 存储标称 20 GB/s，`dcp-bench.py` 的同步聚合却只有 1.2 GB/s，和单文件写的带宽一样。最可能是什么问题？怎么确认、怎么改？

   <details markdown="1"><summary>答案</summary>

   文件没有铺开，所有数据都落在一个存储目标上。用 `lfs getstripe` 看几个 `.distcp` 文件各在哪个目标上：都在同一个，或整套存储其实只有一台服务器（NFS），都会这样。前者改目录的默认布局再重新写，已有的文件不会跟着变；后者要换存储。

   </details>

7. 数据集 10 TB，每台节点的缓存盘 8 TB，每个 epoch 按固定顺序从头读到尾。缓存命中率大约是多少？怎么改？

   <details markdown="1"><summary>答案</summary>

   接近 0。按最近使用淘汰时，读到末尾 2 TB，开头的 2 TB 已经被淘汰；下一遍从头读，读一块就回源一块，又把后面还没读到的淘汰掉。办法：让每台节点只读固定的几个分片，它要的数据就放得下；或者换一块放得下 10 TB 的盘；或者打乱顺序读，命中率约等于 8/10。

   </details>

[^q0]: 同步写要在 60 秒内写完 1 TB：聚合写带宽 1 TB / 60 s ≈ 16.7 GB/s（约 133 Gb/s），摊到 8 个节点每节点约 2.1 GB/s，摊到 64 个 rank 每 rank 约 260 MB/s（[第四章第 2 节](#2-聚合带宽)）。存储标称够还不行，文件要铺到足够多的存储目标上，写完的时间由最忙的那个目标决定（[第三章第 2 节](#2-最忙的那个目标决定要写多久)）。**每个 rank 写自己的分片**（`dcp.save`）不改变总量，改变的是谁来写：从一个进程、一个节点、一个文件变成 64 个进程、8 个节点、64 个文件，瓶颈回到存储系统的聚合吞吐上（[第四章第 3 节](#3-分片让每个-rank-写自己的那份)）。**先拷到主机内存再后台写**（`dcp.async_save`）把训练停顿从"写完为止"降到秒级的显存到主机内存拷贝，存储只需在下一次 checkpoint 之前写完：1 TB / 30 min ≈ 0.56 GB/s，留余量取 2～3 GB/s；代价是每节点约 125 GB 的 pinned 主机内存、后台写与训练争 CPU 和网卡，以及节点在 upload 完成前宕机时最新一份丢失、只能退回上一份（[第四章第 4 节](#4-异步把-1-分钟变成秒级)）。
