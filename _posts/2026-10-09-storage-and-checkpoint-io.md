---
layout: post
series: gpu-cluster-and-resources
title: "集群与资源（07）：存储与 checkpoint I/O——三类需求、写入带宽与权重分发"
subtitle: "Storage and Checkpoint I/O: Three Workloads, Write Bandwidth and Weight Distribution"
tags: [Kubernetes, GPU, 存储, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-10-09
---

训练任务每半小时写一次 checkpoint，在单机 NVMe 上几十秒写完；上了集群改写共享文件系统，一次 checkpoint 十几分钟，训练在这十几分钟里停着。没有报错，只是慢。推理服务扩容一个副本要拉 140 GB 权重，"扩容"这个动作的大部分时间花在了 I/O 上。

这与[《RDMA 进容器》](/rdma-networking-in-containers.html)里 NCCL 静默回落到 Socket 是同一类故障：引擎不报错，只是等。本篇讲存储这条管道在 Kubernetes 上怎么铺：按三类负载（数据集、checkpoint、权重）选方案，并把 checkpoint I/O 的带宽需求算清楚。

> **一个 8 节点 64 卡的训练任务，训练状态约 1 TB，每 30 分钟写一次 checkpoint，要求训练为此停顿不超过 1 分钟。存储要提供多少聚合写带宽？每个 rank 各写自己的分片、先拷到主机内存再后台写，这两种做法各自改变了哪个数字，代价是什么？[^q0]**

依照系列惯例，本篇不讲存储系统的内部实现，只讨论三类负载各自要什么、带宽怎么算、卷怎么进 Pod。PyTorch v2.16.0 只用到 `torch.distributed.checkpoint` 的公开 API；GPUDirect Storage 的开关以 NVIDIA GPU Operator v26.7.3 为准。存储产品（Lustre、Storage Scale、WEKA、BeeGFS、JuiceFS、Alluxio、Fluid、GPUDirect Storage）按公开文档描述定位，本篇不给任何实测数字。

## 一、总览

本篇按存储这一层的三类需求组织。第二章先把数据集、checkpoint、权重三类负载放到并行文件系统、对象存储、缓存层上定位；第三、四章展开两条最大的流量：训练侧 checkpoint 的突发写和推理侧权重的并发读；第五、六章是代价与实践。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先给三类需求定位存储方案，再算 checkpoint 写和权重读两条大流量，最后是代价与实践
flowchart TB
    C2["<b>三类需求与方案定位（第二章）</b><br/>• 数据集、checkpoint、权重三种 I/O 画像<br/>• 并行文件系统、对象存储、缓存层各接哪一类<br/>• 训练数据的读路径：CSI 挂载与缓存层"]
    GF["<b>两条大流量（第三、四章）</b><br/>• checkpoint I/O 的算术（第三章）<br/>◦ 70B 的状态有多大、要多少聚合带宽<br/>◦ 分片与异步各改变哪个数<br/>• 推理侧的权重分发（第四章）<br/>◦ 扩容时间被 I/O 主导<br/>◦ 三种方案与 GPUDirect Storage"]
    C5["<b>代价与边界（第五章）</b><br/>每个机制引入的新问题"]
    C6["<b>实践（第六章）</b><br/>RWX PVC 与 dcp-bench.py"]
    C2 -->|"写得最猛的一类先算账"| GF
    GF -->|"每个机制要付什么"| C5
    C5 -->|"在 mini-platform 里测一遍"| C6
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef flow fill:#e3f2fd,stroke:#1565c0;
    class C2,C5,C6 base;
    class GF flow;
```

**说明**：

- **三类需求与方案定位**：数据集是小块随机读、checkpoint 是突发大块写、权重是一次写多次并发读，各自落到哪种存储；训练数据经 CSI 挂进 Pod 后，一次 `read()` 怎样走缓存层的冷热两条路（[第二章](#二三类需求与方案定位)）。
- **大流量 ① checkpoint**：从 70B 模型的训练状态算出聚合写带宽，再看每个 rank 写自己的分片、先拷到主机内存再后台写各改变了哪个数；核心问题在这里回答（[第三章](#三checkpoint-io-的算术)）。
- **大流量 ② 权重分发**：推理副本扩容的时间大半花在读权重上，本地 NVMe 缓存、权重进镜像、P2P 三种方案，以及 GPUDirect Storage 什么时候值得（[第四章](#四推理侧的权重分发)）。
- **代价与边界**：每个机制引入的新问题与不该用的场景（[第五章](#五代价与边界)）。
- **实践**：`mini-platform/storage/` 的 RWX PVC 和 `dcp-bench.py`（[第六章](#六实践mini-platformstorage)）。

### 1. 引擎的需求

训练框架与推理引擎在存储这一层的需求，可以从 dataloader、PyTorch 的 checkpoint 路径和推理副本的加载过程倒推出来：

| 需求 | 来源 | 不满足时的表现 |
|---|---|---|
| 数据集：小块随机读、可缓存 | dataloader 多进程读 | GPU 等 I/O，利用率锯齿 |
| checkpoint：大块顺序写、突发 | 每 N 步一次，写完才继续 | 训练停顿；写不完就下一次开始 |
| 权重：一次写多次读、并发读 | 推理副本扩容 | 扩容时间被 I/O 主导 |

Table: 存储层的引擎需求

三条的共同点是不满足时都不报错：dataloader 读不够，GPU 就等；`dcp.save` 写不完，训练就停着；权重没读完，副本就不 Ready。慢是唯一的症状，所以带宽需求要事先算出来。

### 2. K8s 的空缺

存储只有 PV/PVC 的接口。CSI 把"挂一个卷"标准化了，三类负载各自缺的东西都在它之上：

- **PVC 不表达带宽和并发写**：K8s 不知道这个卷是 Lustre 还是 NFS、带宽多少、能不能被 8 个 Pod 里的 64 个 rank 同时写。`VolumeAttributesClass`（v1.34 起 GA）能把 IOPS、吞吐这类参数交给支持它的 CSI 驱动，但调度器不据此判断带宽够不够。checkpoint 要的聚合写带宽只能由平台事先算出来、选对存储。
- **FUSE 挂载进程的寿命不归使用者**：缓存层的 FUSE 客户端是 DaemonSet 或 per-PVC 的 mount Pod，它重启时所有用这个卷的 Pod 的 I/O 一起中断，而这些 Pod 的 spec 里看不到它。数据集读取走的就是这条路。
- **节点上的缓存不进调度**：权重有没有缓存在某台节点的 NVMe 上，调度器不知道，副本可能被放到一台要冷读 140 GB 的节点上。

### 3. 平台的机制（全局图）

![存储这一层的全局图：数据集读、checkpoint 写、权重读三条路径](/img/in-post/storage-and-checkpoint-io-platform-overview.svg)

**说明**：

- ① 数据集读：dataloader 读缓存层 PVC，FUSE 客户端先查节点 NVMe 缓存，未命中才从对象存储拉，拉回后回填缓存。
- ② checkpoint 写：每个 rank 把自己的状态经 checkpoint 卷和并行文件系统客户端写成一个文件，64 个 rank 文件加一个 `.metadata`。图里画的是异步模式（`dcp.async_save`），状态先从显存拷到主机内存副本，训练继续，后台再写；同步模式（`dcp.save`）没有主机内存这一步。
- ③ 权重读有两种挂法：权重已经在并行文件系统上时只读直挂；源在对象存储时走缓存层，路径与 ① 相同。

### 4. 这一层在节点、内存和持久存储上各留下什么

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

### 5. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 三类需求与方案定位 | 数据集 / checkpoint / 权重 × 并行文件系统 / 对象存储 / 缓存层 · 训练数据的读路径（CSI 挂载与缓存层） |
| 三 | checkpoint I/O 的算术 | 70B 的状态有多大 · 聚合带宽 · 分片与异步如何降需求 · DCP 的 API · 回答核心问题 |
| 四 | 推理侧的权重分发 | 本地 NVMe 缓存 · 权重进镜像 · P2P · GPUDirect Storage 何时值得 |
| 五 | 代价与边界 | 每个机制引入的新问题与不该用的场景 |
| 六 | 实践：`mini-platform/storage/` | RWX PVC · `dcp-bench.py` 与一步验证 |
| 七 | 本文小结 | 要点 · 四栏表 · 源码位置 |
| 八 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、三类需求与方案定位

### 1. 三类负载，三种 I/O 画像

训练与推理对存储提出三类完全不同的要求，混在一个"共享存储"上是大多数存储问题的根源：

| 负载 | 访问模式 | 规模 | 对存储的要求 |
|---|---|---|---|
| 数据集读取 | 图像、音频是海量小文件，语言模型语料是大文件内的随机小块；多进程并发随机读、只读 | TB～PB；每个 epoch 全量读一遍，有的语料总共只读一遍 | 元数据性能（open/stat）· 随机读 IOPS · 可缓存（数据不变，反复读时节点本地缓存收益高） |
| checkpoint 写 | 每 rank 一个大文件顺序写、突发、写完之后很少读（恢复时读一次） | 每次几百 GB～几 TB；每 30 分钟一次 | 聚合写吞吐（第三章算）· 写完即可，不要求低延迟 · 保留最近 N 份就删 |
| 权重分发 | 一次写、多次读；推理扩容时 N 个副本同时读同一份文件 | 每个模型几十～几百 GB | 并发读吞吐 · 冷启动延迟 · 热点文件（同一份权重） |

Table: 三类负载的 I/O 画像

### 2. 三类负载各放在哪种存储

| 方案类别 | 代表（公开文档） | 接口 | 擅长 | 不擅长 / 代价 |
|---|---|---|---|---|
| 并行文件系统 | Lustre · IBM Storage Scale (GPFS) · WEKA · BeeGFS | POSIX | 高聚合吞吐、大文件顺序读写、多客户端并发写 → checkpoint 的首选 | 小文件元数据（Lustre 尤甚）<br/>运维重<br/>价格高<br/>需要专用客户端/内核模块 |
| 对象存储 | S3 及兼容实现（MinIO、云厂商） | S3 API | 便宜、无限扩展、跨集群共享、权重与数据集的"源" | 不是 POSIX<br/>小对象延迟高<br/>直接当训练读路径太慢 |
| 缓存 / 加速层 | JuiceFS · Alluxio · Fluid（K8s 数据编排） | POSIX（FUSE/CSI） | 把对象存储包装成有本地缓存的文件系统<br/>数据集读与权重分发的首选 | FUSE 开销<br/>缓存一致性<br/>首次读仍受对象存储限制<br/>元数据服务是新的单点 |
| 节点本地 NVMe | hostPath / local PV / emptyDir | POSIX | 最高带宽与 IOPS，零网络 | 不共享、随节点丢失<br/>只能做缓存或暂存 |
| NFS | 通用 NFS 服务 | POSIX | 简单、通用 | 单服务器带宽上限<br/>不适合 checkpoint 突发 |

Table: 存储方案定位

把三类负载映射到方案：

- **数据集**：源放对象存储，前面放缓存层（JuiceFS/Alluxio/Fluid），缓存落节点本地 NVMe。数据只读，反复读多个 epoch 时缓存命中率高，只读一遍的语料收益小；小文件用 JuiceFS 这类有独立元数据引擎的方案比直接 S3 好几个量级（定性判断，以各产品文档为准）。
- **checkpoint**：并行文件系统直写，或先落本地 NVMe 再异步上传对象存储（第三章）。关键是聚合写吞吐，元数据不重要。
- **权重**：已经放在并行文件系统上时，副本用只读 PVC 直接挂载；源在对象存储时，分发靠缓存层或节点本地缓存 + 预热（第四章）。

### 3. 训练数据的读路径：CSI 挂载与缓存层

所有这些在 Pod 里的样子都一样：一个 PVC。差别在 StorageClass 的 provisioner 和参数。JuiceFS CSI Driver 的 provisioner 是 `csi.juicefs.com`，StorageClass 参数通过 Secret 指向元数据引擎与对象存储（字段名以 JuiceFS CSI Driver 文档为准）；mini-platform 的 `storage/juicefs-pvc.yaml` 是数据集卷：

```yaml title="storage/juicefs-pvc.yaml"
apiVersion: storage.k8s.io/v1
kind: StorageClass
metadata:
  name: juicefs-dataset
provisioner: csi.juicefs.com
reclaimPolicy: Retain
parameters:
  csi.storage.k8s.io/provisioner-secret-name: juicefs-secret
  csi.storage.k8s.io/provisioner-secret-namespace: kube-system
  csi.storage.k8s.io/node-publish-secret-name: juicefs-secret
  csi.storage.k8s.io/node-publish-secret-namespace: kube-system
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: dataset
  namespace: default
spec:
  accessModes: ["ReadWriteMany"]     # 导入数据的任务写；训练 Pod 挂载时设 readOnly: true
  storageClassName: juicefs-dataset
  resources:
    requests:
      storage: 10Ti
```

checkpoint 卷也是一个 PVC，但接的是并行文件系统，不走缓存层（[第六章](#六实践mini-platformstorage)的 `ckpt-pvc.yaml`）。`ReadWriteMany` 是它的硬要求——8 个 Pod 里的 64 个 rank 同时写同一个目录。并行文件系统（Lustre、Storage Scale、WEKA、BeeGFS）各有自己的 CSI 驱动，也有很多集群直接在节点上挂好文件系统再以 `hostPath` 进 Pod——后者绕过了 CSI 的生命周期管理，但对静态、全集群共享的并行文件系统是常见做法。

缓存层这一类方案（JuiceFS/Alluxio/Fluid）在 Pod 里也只是一个 PVC，但一次 `read()` 在节点上要经过的组件比并行文件系统多得多——元数据和数据分两条路，数据又按缓存命中与否分两条：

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
    Obj["<b>对象存储（S3 / MinIO）</b><br/>数据集与权重的源"]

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

绿色是命中后的热路径（数据集第二个 epoch 起、权重第二个副本起走的路），红色是冷路径，黄色是平台要额外运维的两个进程——图里的每个黄框都对应下面的一条注意点。

两个平台层的注意点：

- **FUSE 客户端跑在哪**。JuiceFS/Alluxio 的 CSI 通常在节点上以 DaemonSet 或 per-PVC 的 mount Pod 运行 FUSE 进程；它的 CPU/内存是平台开销，而且升级 CSI 或 mount Pod 重启期间，用着这个卷的训练 Pod 的 I/O 可能中断（各产品的平滑升级能力以其文档为准）。
- **缓存盘的容量与驱逐**。节点本地 NVMe 做缓存时，一个节点上跑几个任务、每个任务的数据集多大、缓存驱逐策略是什么，决定命中率；缓存目录用 `hostPath` 还是 `local` PV 也影响 Pod 的可迁移性。

## 三、checkpoint I/O 的算术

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

### 2. 聚合带宽

核心问题的设定：每 30 分钟一次，要求 1 分钟内写完。

$$
B_{\text{agg}} = \frac{1\,\text{TB}}{60\,\text{s}} \approx 16.7\,\text{GB/s} \approx 133\,\text{Gb/s}
$$

分摊到 8 个节点，每节点 ≈ 2.1 GB/s 的持续写；分摊到 64 个 rank，每 rank ≈ 260 MB/s。这三个数字分别对应存储系统的聚合吞吐、每节点网卡/客户端吞吐、每个进程的写吞吐。

为什么是 1 分钟而不是随便多久：同步 checkpoint 期间训练是停的。训练 30 分钟停 1 分钟，约 3% 的时间开销；如果写要 15 分钟，每 45 分钟里只有 30 分钟在训练，有效吞吐掉三分之一。这就是开头那个"一次 checkpoint 十几分钟"的成本，它直接从任务级的 MFU 里扣。反过来，为什么是 30 分钟：间隔决定故障时丢多少进度：64 卡 30 分钟，最坏丢 32 卡·小时，平均丢半个间隔、16 卡·小时（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)按平均算）。checkpoint 频率是"写开销"与"重算损失"之间的权衡，两者都和存储带宽挂钩。

### 3. 分片 checkpoint：让每个 rank 写自己的那份

不分片时，rank 0 `all_gather` 全部状态再 `torch.save`：1 TB 先汇聚到一个节点再由一个进程写，单节点网卡与单进程写吞吐成为瓶颈，而且需要 1 TB 的 host 内存。PyTorch 的 Distributed Checkpoint（DCP）让**每个 rank 只写自己持有的分片**：

- `torch.distributed.checkpoint.save(state_dict, checkpoint_id=path)`（`torch/distributed/checkpoint/state_dict_saver.py`）：各 rank 调用 planner 生成写计划，`ShardedTensor`/`DTensor` 只保存本地分片，由 coordinator rank 去重后各自写文件；
- `FileSystemWriter(path, single_file_per_rank=True, sync_files=True, thread_count=1, per_thread_copy_ahead=10_000_000)`（`filesystem.py`）：默认每 rank 一个文件加一个全局 `.metadata`；`thread_count` 决定每个 rank 的 I/O 并发，大于 1 时每个 rank 的数据分成最多 `thread_count` 个文件，`sync_files` 决定是否 `fsync`；
- `torch.distributed.checkpoint.state_dict.get_state_dict(model, optimizers, options=StateDictOptions(...))` 把 FSDP/DDP 模型与优化器的状态取成 DCP 能处理的形式。

分片 checkpoint 不改变总量（还是 1 TB），但把写压力从一个进程摊到 64 个进程、从一个节点摊到 8 个节点，让"每 rank 260 MB/s"成为一个每个进程都能轻松做到的数字，瓶颈回到存储系统的聚合吞吐上。它还带来一个平台层的后果：**恢复时 rank 数可以变**——DCP 按元数据重新分片（`resharding.py`），16 节点存的 checkpoint 可以用 8 节点恢复。这对[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)讲的抢占与恢复很重要。

![1 TB 训练状态的构成，以及分片后一个 rank 文件里是什么](/img/in-post/storage-and-checkpoint-io-rank-shard-layout.svg)

**说明**：

- 上面两条是总量：每个参数 14 字节，70B 参数约 1 TB，其中 140 GB 是 BF16 参数，其余 840 GB 是 FP32 主参数和 Adam 的两份动量。
- 中间一行是 `dcp.save` 写出的目录：`FileSystemWriter` 默认每个 rank 一个 `__<rank>_0.distcp`，外加一个全局的 `.metadata`。
- 最下面是一个 rank 文件，约 15.6 GB。后面两节的两个数都从它来：同步写 1 分钟写完是每 rank 约 260 MB/s，异步写要每节点约 125 GB 主机内存。

### 4. 异步 checkpoint：把 1 分钟变成秒级

同步写的 1 分钟里 GPU 是空转的。异步 checkpoint 把"写"拆成两步：先把状态从显存拷到 host 内存（stage），训练立刻继续；再由后台线程/进程把 host 内存里的副本写到存储（upload）。

- `torch.distributed.checkpoint.async_save(state_dict, checkpoint_id=..., storage_writer=..., async_checkpointer_type=AsyncCheckpointerType.THREAD, async_stager=None)`（`state_dict_saver.py`）：`AsyncCheckpointerType` 有 `THREAD` 与 `PROCESS` 两种；返回一个 `Future`，或者在提供了支持异步 stage 的 stager 时返回 `AsyncSaveResponse`（`staging_completion` 与 `upload_completion` 两个 future）。
- `FileSystemWriter` 本身实现了 `BlockingAsyncStager`（`staging.py`）：stage 是同步的 D2H 拷贝（可用 pinned memory 加速），upload 在后台。
- `DefaultStager(StagingOptions(use_pinned_memory=True, use_shared_memory=True, use_async_staging=True, use_non_blocking_copy=True))`：把 stage 也做成异步，训练几乎不停。

两种模式在一个 checkpoint 间隔内的时间线（横轴不按比例）——关键差别是训练在哪个时刻可以继续、存储写占据的是哪一段：

![同步与异步 checkpoint 的时间线](/img/in-post/rdma-networking-storage-and-checkpoint-io-checkpoint-sync-async-timeline.svg)

同步模式下存储在 1 分钟里被压满、其余 29 分钟空闲，带宽需求由"停顿能忍多久"决定；异步模式下训练只在 stage 期间停，存储写被摊到整个间隔上，带宽需求由"下一次 checkpoint 之前写得完"决定，但 host 内存里的副本要一直驻留到 upload 结束。于是算术变成：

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

异步 checkpoint 把存储带宽需求从 16.7 GB/s 降到 0.56 GB/s，约 30 倍；按留余量后的 2～3 GB/s 算是 6～8 倍。代价是每节点上百 GB 的 host 内存和"最新一份可能还没落盘"的语义。平台要做的是：给训练 Pod 留够 host 内存（`resources.requests.memory` 要算上这一份）、存储网与 RDMA 网分开（否则后台写会和 all_reduce 抢带宽）、并监控 upload 的完成时间是否一直小于 checkpoint 间隔——一旦超过就会积压。

![checkpoint 的聚合写带宽，以及分片把它摊给谁](/img/in-post/storage-and-checkpoint-io-write-bandwidth.svg)

**说明**：

- 上半是存储要提供的聚合写带宽：同步写 16.7 GB/s，异步写的下限 0.56 GB/s，留余量后 2～3 GB/s。
- 下半是同步写的 16.7 GB/s 由谁来写：不分片时压在 rank 0 一个进程上，还要 1 TB 主机内存；分片后每个节点 2.1 GB/s、每个 rank 约 260 MB/s，总量不变。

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

### 5. `dcp-bench.py`：测这两个数字

mini-platform 的 `storage/dcp-bench.py` 是一个 torchrun 脚本，在指定路径（挂进 Pod 的 PVC）上对同一份人造状态字典分别跑 `dcp.save` 与 `dcp.async_save`，报告每次的墙钟时间与聚合吞吐。它是工具，不附带任何结果：

```python title="storage/dcp-bench.py：对比 dcp.save 与 async_save"
#!/usr/bin/env python3
"""mini-platform/storage/dcp-bench.py — 对比 dcp.save 与 dcp.async_save 的写入耗时。

用法（每个 rank 写 GB_PER_RANK GB 的人造状态，键带 rank 后缀以模拟分片）：
  torchrun --nnodes=$NNODES --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=$MASTER:29500 \
      dcp-bench.py --path /ckpt/bench --gb-per-rank 4 --threads 4 --rounds 2
输出：每轮 save / async_save 的 stage 时间、总时间、聚合 GB/s（以 rank 0 统计，各 rank 用 barrier 对齐）。
"""
import argparse
import os
import shutil
import time

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemWriter


def make_state(gb: float, rank: int, device: torch.device) -> dict:
    # 每个 rank 的键唯一，DCP 不会跨 rank 去重，因此每个 rank 写自己的全部数据（模拟 FSDP/ZeRO 分片）
    n = int(gb * (1 << 30) // 2)  # bf16
    chunks = 8
    per = n // chunks
    return {f"shard_r{rank}_{i}": torch.randn(per, dtype=torch.bfloat16, device=device) for i in range(chunks)}


def barrier_time() -> float:
    dist.barrier()
    return time.perf_counter()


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    ap.add_argument("--gb-per-rank", type=float, default=2.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=2)
    args = ap.parse_args()

    # async_save 要求进程组带 CPU 后端
    backend = "cpu:gloo,cuda:nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend)
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", rank % torch.cuda.device_count()) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    state = make_state(args.gb_per_rank, rank, device)
    total_gb = args.gb_per_rank * world

    def log(msg):
        if rank == 0:
            print(msg, flush=True)

    log(f"world={world} backend={backend} total={total_gb:.1f} GB threads={args.threads} path={args.path}")
    for r in range(args.rounds):
        for mode in ("sync", "async"):
            sub = os.path.join(args.path, f"{mode}-{r}")
            if rank == 0:
                shutil.rmtree(sub, ignore_errors=True)
                os.makedirs(sub, exist_ok=True)
            dist.barrier()
            if mode == "sync":
                t = run_sync(state, sub, args.threads)
                log(f"round {r} sync     total={t:7.2f}s  agg={total_gb / t:6.2f} GB/s")
            else:
                t_stage, t = run_async(state, sub, args.threads)
                log(f"round {r} async    stage={t_stage:6.2f}s  total={t:7.2f}s  agg={total_gb / t:6.2f} GB/s")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

`async_save` 会检查进程组有没有 CPU 后端，没有就报错 `A CPU backend must be enabled for async save`，所以 GPU 上要初始化成 `cpu:gloo,cuda:nccl`，不能只写 `nccl`。

用它能回答三个问题：

1. 这个 PVC 的聚合写吞吐是多少（同步模式的 `agg`）；
2. 异步模式下训练实际被阻塞多久（`stage`）；
3. 线程数（`--threads`，即 `FileSystemWriter.thread_count`）和每 rank 数据量怎样影响这两个数字。

把 `--gb-per-rank` 设成真实任务每 rank 的状态大小、`--nnodes` 设成真实节点数，得到的就是这个集群上这个任务的 checkpoint 时间下界。

### 6. 回答核心问题：两种做法各改变了哪个数

题设：8 节点 64 卡、训练状态约 1 TB、每 30 分钟一次、停顿不超过 1 分钟。

| 做法 | 改变的数 | 不变的数 | 代价 |
|---|---|---|---|
| 同步写，不分片 | —— | 聚合写 16.7 GB/s 全压在 rank 0 一个进程、一张网卡上 | 要 1 TB 主机内存汇聚；单进程写不到 16.7 GB/s，停顿远超 1 分钟 |
| 每个 rank 写自己的分片（`dcp.save`） | 谁来写：每节点 2.1 GB/s、每 rank 约 260 MB/s | 聚合写 16.7 GB/s，存储侧一分不少 | 存储要真有 16.7 GB/s 的聚合吞吐；恢复时多一步按 `.metadata` 重新分片 |
| 先拷到主机内存再后台写（`dcp.async_save`） | 停顿从 1 分钟降到秒级的显存到主机内存拷贝；聚合写降到 0.56 GB/s，留余量 2～3 GB/s | 状态总量 1 TB、每 rank 约 15.6 GB | 每节点约 125 GB pinned 主机内存；后台写与训练争 CPU 和网卡；upload 完成前节点宕机，最新一份丢失 |

Table: 核心问题的答案：同步、分片、异步各改变了哪个数

答案的三个数在第 4 节那张带宽图上：分片改变的是图的下半（谁来写），异步改变的是上半（要多大的聚合带宽）。两者叠加用：分片让每个进程写得动，异步让存储不必为 1 分钟的峰值配带宽。

## 四、推理侧的权重分发

### 1. 问题：扩容时间被 I/O 主导

一个 70B BF16 模型的权重约 140 GB。推理副本扩容时，从对象存储拉到本地、加载进显存，这一步的时间由"读 140 GB 的吞吐"决定：1 GB/s 要两分多钟，200 MB/s 要十几分钟。而扩容往往是并发的——高峰来了要同时起 4 个副本，4 个副本同时读同一份文件，对象存储或文件系统的热点就出现了。《Serving 平台》讲扩缩容时会把这一段计入"扩容时间分解"；本篇讨论平台能做什么。

权重已经放在并行文件系统上时不需要分发：副本用只读 PVC 直接挂载，按 5 GB/s 的读吞吐算，140 GB 约 30 秒读完，是最快的路径。代价是推理节点也要装并行文件系统的客户端，而且推理读与训练的 checkpoint 写共用同一套存储的带宽。下一节的三种方案针对源在对象存储的情况。这些方案在 KServe 里怎么配（`pvc://` 直挂、`storage-initializer` 下载、`oci://` modelcar、`LocalModelCache` 预拉）见《Serving 平台》；本篇只算各条路径的读取时间、给出选择顺序。

### 2. 三种方案与 GPUDirect Storage

| 方案 | 做法 | 适合 | 代价 / 边界 |
|---|---|---|---|
| 节点本地 NVMe 缓存 | 权重第一次读时落到节点 NVMe（缓存层 CSI 自动做，或 `DaemonSet` 预热），后续副本直接本地读 | 同一模型在同一批节点上反复扩缩（最常见的情况） | 首个副本仍要冷读<br/>缓存占盘<br/>节点池变动后要重新预热<br/>缓存驱逐策略 |
| 权重进镜像 | 把权重打进容器镜像的一层，靠镜像仓库与节点镜像缓存分发（[《容器里的 GPU》](/gpu-in-containers-driver-cuda-device-plugin.html)的镜像预热与 P2P 分发同样适用） | 模型固定、版本少、节点数多（边缘/固定部署） | 镜像几十～上百 GB：仓库压力、拉取时间、版本更新要重打镜像；同一镜像在一台节点上只存一份，但换一版权重，这一层就要整层重拉 |
| P2P 分发 | 节点之间互相传（Dragonfly 这类 P2P 镜像/文件分发，或缓存层自带的节点间读） | 大规模并发扩容（几十副本同时起） | 需要额外的 P2P 组件<br/>首个种子仍是冷读<br/>占用节点间网络（要与 RDMA 网分开） |
| GPUDirect Storage（GDS） | 存储 → 显存的 DMA 路径（`nvidia-fs` 驱动，GPU Operator `spec.gds.enabled` 部署），绕过 host 内存 | 单节点本地 NVMe 或支持 GDS 的并行文件系统上、CPU 成为瓶颈时 | 需要 GDS 支持的文件系统与驱动<br/>引擎要用 `cuFile` API 读<br/>GPU Operator 里标为实验性 |

Table: 权重加载的三种方案与 GPUDirect Storage

![推理副本读 140 GB 权重的几条路径：经过哪些位置、读完要多久](/img/in-post/storage-and-checkpoint-io-weight-paths.svg)

**说明**：

- 每一行是一条路径，格子是权重经过的位置，右边是读完 140 GB 的时间；只有 ① ② 两行正文给得出数，③ 到 ⑥ 的快慢取决于节点本地盘和节点间网络。
- ①② 的速度按一个副本独占算。4 个副本同时扩容时它们读的是同一份文件，源上出现热点，速度要由同一套存储分摊；① 还要和训练的 checkpoint 写共用带宽。
- ③④ 是第一次之后的路径（绿色）：首个副本仍走 ② 冷读，之后从本地缓存或邻居节点拿。⑥ 只省掉主机内存那一跳，对 ② 这种受网络限制的场景没有帮助。

选择顺序通常是：先用缓存层 + 本地 NVMe（覆盖大多数场景），并发扩容规模大了加 P2P，只有模型固定且节点多才考虑权重进镜像。GDS 解决的是另一个瓶颈——当 NVMe 已经很快而 host 内存拷贝与 CPU 成为限制时，它把存储读直接送进显存；对"从对象存储拉权重"这类受网络限制的场景没有帮助。GDS 是否值得用，加载权重时用 `top` 看 CPU、用 `iostat` 看 NVMe：CPU 打满而 NVMe 还有余量，才是它的场景。

GPU Operator 部署它的方式：`ClusterPolicy` 的 `spec.gds.enabled`（`GPUDirectStorageSpec`）在驱动 DaemonSet 里加一个 `nvidia-fs-ctr` 容器加载 `nvidia-fs` 驱动，并给 device plugin 设 `GDS_ENABLED` 与 `MOFED_ENABLED`，让请求 GPU 的容器同时挂入 `/dev/nvidia-fs` 与 `/dev/infiniband`。

## 五、代价与边界

每个机制都在填一个洞，也都挖了新的：

| 机制 | 引入的新问题 | 不该用 / 要小心的场景 |
|---|---|---|
| 并行文件系统 | 运维重、专用客户端、内核模块与节点 OS 耦合<br/>贵 | 小集群、预算有限时，改用对象存储 + 缓存层 + 本地 NVMe 暂存 |
| 缓存层（JuiceFS/Alluxio/Fluid） | FUSE 开销<br/>元数据服务是新单点<br/>缓存一致性<br/>mount Pod 重启影响所有使用者 | 频繁写的工作负载（缓存层对写的加速有限） |
| 异步 checkpoint | 每节点上百 GB pinned host 内存<br/>后台写抢 CPU/网卡<br/>"最新一份可能未落盘" | host 内存本来就紧张的节点（例如 CPU offload 的训练）<br/>存储网与 RDMA 网共用一张网卡 |
| 权重进镜像 | 镜像巨大，仓库与拉取压力 | 模型频繁更新、多版本共存 |
| GPUDirect Storage | 文件系统与驱动支持面窄<br/>实验性 | 网络受限的加载场景（没有帮助） |

Table: 代价与边界：每个机制挖的新洞

**存储选型不是 K8s 的问题。**CSI 只是接口；带宽、并发、元数据这些属性全在存储系统本身。平台能做的是把三类负载分开、把需求算清楚（第三章）、把缓存放对地方，而不是靠一个 StorageClass 解决所有问题。

## 六、实践：`mini-platform/storage/`

```text title="mini-platform/storage/ 目录"
mini-platform/
└── storage/
    ├── juicefs-pvc.yaml             数据集卷：StorageClass（csi.juicefs.com）+ PVC
    ├── ckpt-pvc.yaml                checkpoint 卷：接并行文件系统的 RWX PVC
    └── dcp-bench.py                 第三章的 torchrun 脚本：dcp.save vs dcp.async_save 的 stage/总时间/聚合 GB/s
```

`storage/ckpt-pvc.yaml` 只有一个 PVC，StorageClass 由所用并行文件系统的 CSI 驱动提供：

```yaml title="storage/ckpt-pvc.yaml"
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: ckpt
  namespace: default
spec:
  accessModes: ["ReadWriteMany"]
  storageClassName: parallel-fs      # 换成集群里并行文件系统的 StorageClass
  resources:
    requests:
      storage: 10Ti
```

验证步骤：

1. `kubectl apply -f storage/ckpt-pvc.yaml`，把 PVC 挂到一个 torchrun Job 的 `/ckpt`；
2. 运行 `torchrun … dcp-bench.py --path /ckpt/bench --gb-per-rank <真实每 rank 状态 GB>`；
3. 同步的 agg 与第三章的 16.7 GB/s 比，异步的 stage 与训练 step time 比。

`net/` 目录与 nccl-tests 的验证剧本见[《RDMA 进容器》](/rdma-networking-in-containers.html#九实践mini-platformnet)。

## 七、本文小结

### 1. 要点回顾

- **三类负载与方案**
  - 三类负载：
    - 数据集：小块随机读，要缓存
    - checkpoint：大块顺序写，要聚合吞吐
    - 权重：一写多读，要并发
  - 并行文件系统给 checkpoint（权重已在上面时可只读直挂），对象存储 + 缓存层给数据集与权重，本地 NVMe 做缓存与暂存
  - CSI 只是接口
- **算术**
  - 70B × 14 B/参数 ≈ 1 TB
  - 30 分钟一次、1 分钟写完 → 16.7 GB/s 聚合、2.1 GB/s 每节点、260 MB/s 每 rank
  - 分片（`dcp.save` + `FileSystemWriter`）把压力摊到每个 rank
  - 异步（`dcp.async_save`）把停顿变成 D2H 拷贝，带宽需求降到 1 TB / 30 min ≈ 0.56 GB/s，代价是每节点 ~125 GB host 内存
- **权重分发**
  - 权重已在并行文件系统上：只读 PVC 直挂，按 5 GB/s 读 140 GB 约 30 秒
  - 源在对象存储：本地 NVMe 缓存（默认）→ P2P（大规模并发扩容）→ 权重进镜像（模型固定）
  - GDS 只在 CPU 成为瓶颈时值得

### 2. 引擎需求 → K8s 空缺 → 平台机制 → 代价

| 引擎需求 | K8s 的空缺 | 平台机制 | 代价 |
|---|---|---|---|
| checkpoint 大块突发写 | PVC 不表达带宽和并发写 | 并行文件系统 RWX PVC；DCP 分片 + 异步 | 存储贵/运维重；异步要 host 内存 |
| 数据集小块随机读 | FUSE 挂载进程的寿命不归使用者 | 对象存储 + 缓存层（JuiceFS/Alluxio/Fluid）+ NVMe | FUSE 开销<br/>元数据单点<br/>缓存一致性 |
| 权重并发读 | 节点上的缓存不进调度 | 本地 NVMe 缓存 / P2P / 权重进镜像 / GDS | 缓存预热<br/>P2P 组件<br/>镜像巨大 |

Table: 引擎需求 → K8s 空缺 → 平台机制 → 代价：存储

### 3. 本篇涉及的源码位置

| 项目 | 路径 | 关键符号 / 内容 |
|---|---|---|
| PyTorch v2.16.0 | `torch/distributed/checkpoint/state_dict_saver.py` | `save` · `async_save` · `AsyncCheckpointerType`（`THREAD/PROCESS`）· `AsyncSaveResponse` |
| ^^ | `torch/distributed/checkpoint/filesystem.py` | `FileSystemWriter`（`single_file_per_rank/sync_files/thread_count/per_thread_copy_ahead`） |
| ^^ | `torch/distributed/checkpoint/staging.py` | `BlockingAsyncStager` · `DefaultStager` · `StagingOptions` |
| ^^ | `torch/distributed/checkpoint/state_dict.py` | `get_state_dict` · `StateDictOptions`（`full_state_dict/cpu_offload`） |
| ^^ | `torch/distributed/checkpoint/resharding.py` | 恢复时按元数据重新分片 |
| NVIDIA GPU Operator v26.7.3 | `api/nvidia/v1/clusterpolicy_types.go` | `GPUDirectStorageSpec`（`gds`） |
| ^^ | `controllers/object_controls.go` · `assets/state-driver/0500_daemonset.yaml` | `GDS_ENABLED` / `MOFED_ENABLED`；`nvidia-fs-ctr` |

Table: 本篇涉及的源码位置

## 八、自测

1. 数据集读取、checkpoint 写、权重分发三类负载，各自对存储的首要要求是什么？各自映射到哪类方案？

   <details markdown="1"><summary>答案</summary>

   数据集：海量小文件或大文件内小块的并发随机读，要元数据性能与随机读 IOPS，且可缓存——源放对象存储，前面放缓存层，缓存落节点本地 NVMe。checkpoint：每 rank 一个大文件顺序写、突发，要聚合写吞吐——并行文件系统直写，或先落本地 NVMe 再异步上传对象存储。权重：一次写、多次读，扩容时多个副本同时读同一份文件，要并发读吞吐——源在对象存储，分发靠缓存层或节点本地缓存加预热。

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

   没有帮助：这个场景受网络限制，GDS 解决的是另一个瓶颈——NVMe 已经很快，而 host 内存拷贝与 CPU 成为限制时，把存储读直接送进显存。判断方法是加载权重时用 `top` 看 CPU、用 `iostat` 看 NVMe：CPU 打满而 NVMe 还有余量才是它的场景。拉权重慢的常规顺序是先用缓存层加本地 NVMe，并发扩容规模大了加 P2P，只有模型固定且节点多才考虑权重进镜像。

   </details>

[^q0]: 同步写要在 60 秒内写完 1 TB：聚合写带宽 1 TB / 60 s ≈ 16.7 GB/s（约 133 Gb/s），摊到 8 个节点每节点约 2.1 GB/s，摊到 64 个 rank 每 rank 约 260 MB/s（[第三章第 2 节](#2-聚合带宽)）。**每个 rank 写自己的分片**（`dcp.save` + `FileSystemWriter`）不改变总量，改变的是谁来写：从一个进程、一个节点变成 64 个进程、8 个节点，每 rank 260 MB/s 是每个进程都能做到的数字，瓶颈回到存储系统的聚合吞吐上（[第三章第 3 节](#3-分片-checkpoint让每个-rank-写自己的那份)）。**先拷到主机内存再后台写**（`dcp.async_save`）把训练停顿从"写完为止"降到秒级的显存到 host 内存拷贝，存储只需在下一次 checkpoint 之前写完：1 TB / 30 min ≈ 0.56 GB/s，留余量取 2～3 GB/s；代价是每节点约 125 GB 的 pinned host 内存、后台写与训练争 CPU 和网卡，以及 host 内存里的副本在节点宕机时丢失、只能退回上一份的故障窗口（[第三章第 4 节](#4-异步-checkpoint把-1-分钟变成秒级)）。
