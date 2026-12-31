---
layout: post
series: communication-and-interconnect
title: "通信与互联（11）：MoE 的通信——all-to-all、DeepEP 与 GPU 发起的通信"
subtitle: "Communication for MoE: All-to-All, DeepEP and GPU-Initiated Networking"
tags: [NCCL, RDMA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-06-12
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.16.0、Megatron Core 0.21.0、NCCL 2.32.3 发布于本文日期之后。

前面各篇里的通信有一个共同点：每张卡发多少、收多少，在调用之前就定了。all_reduce 每张卡拿同样大的 buffer，KV 传输要搬哪些 block 也由 scheduler 事先算好。

MoE 不是这样。每个 token 由 router 选出几个专家，专家分散在不同的卡上，token 要先送过去（**dispatch**），算完再送回来（**combine**）。发给谁、发多少，要等 router 算完才知道，而且每一步都不一样。[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html#三集合通信原语语义组合与下界)把这种形状叫 all_to_all，说它「是 MoE 训练最难对付的通信模式」。

本篇回答：

> **EP=64、跨 8 台机器时，一层 MoE 要搬多少字节，用多少时间？[^q0] NCCL 能不能直接用，缺了什么？[^q1] prefill 怎样少过几次网卡？[^q2] decode 的一千多条小消息怎样在两百微秒内发完？[^q3] 今天该用哪一种实现？[^q4]**

本文的源码以 NCCL 2.32.3、PyTorch 2.16.0、vLLM 0.35.0、Megatron Core 0.21.0 为准；DeepEP 用到两个版本，第四、五章用 v1.2.1，第六章用 V2，选用的原因写在各章开头。算例用 DeepSeek-V3/R1 的形状：hidden 7168、256 个专家、每个 token 选 8 个。时间是用公开标称值推算的，只有注明「DeepEP 官方」的是 DeepSeek 在 H800 加 400 Gb/s 网卡上测的。

## 一、总览：一层 MoE 要搬两次 token

### 1. 四步：路由、dispatch、专家、combine

EP（专家并行）把一层的专家分给 $$n$$ 张卡，每张卡持有几个。一层 MoE 有四步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一层 MoE 的四步：router 算出 topk，dispatch 按 topk_idx 把 token 发到专家所在 rank，本地专家做 grouped GEMM，combine 把结果发回
flowchart TB
    subgraph rank["每个 EP rank 上的一层 MoE（EP = n，每 rank e = E/n 个专家）"]
        direction TB
        IN["hidden [T, H]"]
        R["router"]
        D["dispatch：all_to_all 的形状"]
        G["<b>对本地 e 个专家各做一次 grouped GEMM</b><br/>收到的 token 数各不相同"]
        C["combine：dispatch 的镜像"]
        OUT["output [T, H]"]
        IN --> R
        R -- "topk_idx [T, k]、topk_weights [T, k]" --> D
        IN -- "token" --> D
        D --> G --> C --> OUT
    end
```

- **dispatch**：每个 token 复制 $$k$$ 份，分别送到它选中的专家所在的卡。
- **combine**：专家的输出沿原路送回来，按路由权重加起来。谁发给谁多少，正好是 dispatch 反过来。所以 dispatch 会留下一个 handle 记住这些信息，combine 直接用，不再算一次。

训练的反向传播也用这两个操作：dispatch 的反向是一次 combine，combine 的反向是一次 dispatch。

### 2. 贯穿全篇的小例子：4 张卡、8 个专家

真实规模的数字太大，先看一个能数清楚的。4 张卡，每张 2 个专家、2 个 token，每个 token 选 2 个专家（和[《现代 LLM 结构（06）：MoE 的路由、激活参数量与通信形态》](/moe-compute-and-communication.html#五专家并行与-all-to-all)用的是同一个例子）：

![4 张卡、8 个专家的小例子：从路由结果到流量矩阵](/img/in-post/moe-communication-small-example.svg)

**说明**：

- **每张卡发 4 份，这是固定的**：2 个 token，每个复制 2 份。
- **收多少不固定**：rank0 收 5 份，rank1 只收 3 份。换一批 token，这几个数就变了。
- **combine 是同一张表的转置**：rank0 收了 5 份，算完就要发回 5 份。

后面每一种做法，都用这 16 份来看它怎样搬。

### 3. 本篇的主线

先算清楚要搬多少，再看现成的 NCCL 差在哪里，然后看两种专门的做法，最后回到框架怎样选。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先算要搬多少，再看 NCCL 缺什么，然后是 DeepEP 的两种做法、换成 NCCL GIN 的新版本、框架里的选择与排障
flowchart TB
    B["<b>算账（第二章）</b><br/>• 每个 token 170～230 KB，7/8 要过网卡<br/>• EP=64：prefill 一层几毫秒，decode 几百微秒"]
    N["<b>NCCL 怎样搬（第三章）</b><br/>• 先交换份数，CPU 停下来等一次<br/>• 发给同一对端的合并成一段，由一个 CPU 线程提交<br/>• decode 上多付五项"]
    subgraph DEEP["DeepEP 的两种做法：一种少过网卡，一种少等待（用 v1.2.1 讲）"]
        direction TB
        H["<b>先到同号 GPU，再转发（第四章）</b><br/>• 去同一台机器的几份，只过一次网卡<br/>• 机器内用环形队列接力<br/>• CPU 仍要等一次"]
        L["<b>逐份直写（第五章）</b><br/>• 接收位置按最坏情况留好，不用先交换份数<br/>• 1024 条小消息，由 GPU 自己通知网卡<br/>• 发完 kernel 就退出"]
        H -->|"decode：再去掉 CPU 等待"| L
    end
    V["<b>底座换成 NCCL GIN（第六章）</b><br/>• DeepEP V2：一个接口，两种走法<br/>• NCCL 的 nccl_ep、PyTorch 的 all_to_all_vdev<br/>• 几种实现放在一起比"]
    W["<b>框架里怎样接（第七章）</b><br/>• Megatron 的三种 dispatcher<br/>• vLLM 的 all2all 后端<br/>• 和 TP、DP 叠加，热门专家放副本"]
    Q["<b>测一测与排障（第八章）</b><br/>• 专家热点怎样变成通信时间<br/>• 慢、卡住各查什么"]
    B -->|"现成的 NCCL 能做到哪"| N
    N -->|"prefill：网卡是瓶颈，先少过几次网卡"| H
    L -->|"V1 自己写网卡队列，新版交给 NCCL"| V
    V -->|"框架在这些实现之间选"| W
    W -->|"跑起来以后"| Q
    classDef acct fill:#f5f5f5,stroke:#616161;
    classDef nccl fill:#e3f2fd,stroke:#1565c0;
    classDef deep fill:#fde2e2,stroke:#c0392b;
    classDef lib fill:#f3e5f5,stroke:#7b1fa2;
    classDef fw fill:#e8f5e9,stroke:#2e7d32;
    classDef diag fill:#fff3e0,stroke:#ef6c00;
    class B acct;
    class N nccl;
    class H,L deep;
    class V lib;
    class W fw;
    class Q diag;
```

**说明**：

- **算账**：prefill 的时间花在网卡搬字节上，decode 除了字节，还怕条数多、等待多。后面分成两种做法，原因就在这里（[第二章](#二算账每个-token-搬多少字节多少要过网卡)）。
- **NCCL 怎样搬**：能用，但要先交换份数、CPU 要等，发送也要经过 CPU 线程（[第三章](#三nccl-怎样搬先交换份数再合并发送)）。
- **先到同号 GPU，再转发**：适合 prefill 和训练，省的是网卡上的字节（[第四章](#四先到同号-gpu再转发deepep-的-normal-kernel)）。
- **逐份直写**：适合 decode，省的是等待（[第五章](#五逐份直写deepep-的-low-latency-kernel)）。
- **底座换成 NCCL GIN**：思路没有变，GPU 操作网卡的部分改由 NCCL 提供，两种做法也合成了一个接口（[第六章](#六底座换成-nccl-gindeepep-v2nccl_ep-与-all_to_all_vdev)）。
- **框架里怎样接**：通信库只管搬，怎样排列 token、和 TP / DP 怎样配合由框架负责（[第七章](#七框架里怎样接megatron-与-vllm)）。
- **测一测与排障**：先分清是负载不均还是链路慢（[第八章](#八测一测与排障)）。

### 4. 一份 token 从出发到回来

上面是各章的关系。换成一份 token 的角度，它会依次经过这些地方：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 350}}}%%
%% 图：一份 token 从 router 到专家再回来：同节点走 NVLink，跨节点过网卡，可以直达目标卡，也可以先到同号 GPU 再转发
flowchart TB
    R["<b>router 选出 k 个专家</b><br/>流量矩阵每一步都不同"]
    L["<b>对端怎样知道会收到多少</b><br/>• NCCL：先交换份数，CPU 等一次（第三章）<br/>• normal kernel：GPU 之间交换，CPU 仍等一次（第四章）<br/>• low-latency kernel：不交换，位置按最坏情况留好（第五章）"]
    S["<b>本卡准备数据</b><br/>可以转成 FP8，少搬一半字节"]
    NVL["<b>同一台机器：NVLink</b><br/>均匀路由时占 1/N"]
    NIC["<b>不同机器：网卡，单向约 50 GB/s</b><br/>• 全程最窄的一段<br/>• 由 CPU 线程提交（第三章），或由 GPU 提交（第四、五、六章）"]
    FWD["<b>对方机器的同号 GPU</b><br/>再经 NVLink 转发给真正的目标（第四章）"]
    E["<b>目标卡收齐</b><br/>按本地专家分组，做 grouped GEMM"]
    C["<b>combine：原路返回</b><br/>BF16，按权重求和"]
    R --> L --> S
    S -- "同机" --> NVL --> E
    S -- "跨机" --> NIC
    NIC -- "直达" --> E
    NIC -- "先转一手" --> FWD --> E
    E --> C
    classDef net fill:#fde2e2,stroke:#c0392b;
    classDef nvl fill:#e3f2e1,stroke:#2e7d32;
    class NIC,FWD net;
    class NVL,E nvl;
```

**说明**：

- **对端怎样知道会收到多少**：各种做法差别最大的地方。要不要先问一次、CPU 要不要停下来等，决定了 decode 能不能快。
- **网卡这一段**：最窄，所以 prefill 要减少过网卡的份数；发起也最费事，所以 decode 要换一个发起者。
- **目标卡收齐**：收到的份数各不相同，整层的时间由收得最多的那张卡决定（[第八章](#1-专家热点怎样变成通信时间)）。

### 5. 本文的章节安排

| 章 | 主题 | 回答的问题 |
|---|---|---|
| 二 | 算账 | 每个 token 搬多少字节，多少过网卡<br/>EP=64 的 prefill 和 decode 各要多久 |
| 三 | NCCL 怎样搬 | 为什么要先交换份数<br/>`ncclAlltoAll` 内部是什么，decode 上多付什么 |
| 四 | 先到同号 GPU，再转发 | 怎样让一份数据只过一次网卡<br/>机器内的队列怎样工作 |
| 五 | 逐份直写 | 不交换份数怎样收<br/>GPU 怎样自己通知网卡 |
| 六 | 底座换成 NCCL GIN | DeepEP V2 变了什么<br/>还有哪些实现，各适合什么 |
| 七 | 框架里怎样接 | Megatron 和 vLLM 各在通信前后做什么<br/>和 TP、DP 叠加时多出什么通信 |
| 八 | 测一测与排障 | 热点、慢、卡住各怎样查 |
| 九 | 本文小结 | 回到开头的问题，怎样选，算账脚本与源码位置 |
| 十 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、算账：每个 token 搬多少字节，多少要过网卡

### 1. 每个 token 多少字节

一个 token 复制 $$k$$ 份，每份多大看数据类型：

| 每份拷贝 | 字节数计算 | 字节数 |
|---|---|---|
| BF16 | H × 2 | 14,336 B |
| FP8 + per-128 scale | H × 1 + (H / 128) × 4 | 7,168 + 224 = 7,392 B |
| DeepEP LL 的消息 | 再加 16 B 的 int4 头（源 token 下标） | 7,408 B（FP8）/ 14,352 B（BF16） |
| combine（BF16） | H × 2 | 14,336 B |

Table: 一份 dispatch 拷贝的字节数随 dtype 的变化（H = 7168）

- **dispatch 可以用 FP8**：每 128 个数共用一个 4 字节的 scale，字节数差不多减半。
- **combine 用 BF16**：送回来的结果还要求和，精度不能再降。low-latency kernel 另有一个可选的 10 bit 压缩格式（`use_logfmt`）。

$$k = 8$$ 时，每个 token 每层 dispatch 约 59 KB（BF16 是 115 KB），combine 115 KB，合计 170～230 KB。作为对比，普通 dense 层的 TP all_reduce 每个 token 约 50 KB（两次、hidden 7168、BF16）。**MoE 层搬的字节是它的 3～5 倍。**

### 2. 有多少要过网卡

8 台机器、每台 8 张卡，专家均匀分布时，一份 token 落在本机的概率是 1/8，所以 7/8 要过网卡。每个 token 的 8 份里，期望有 7 份。

这 7 份能不能少一点？如果有两份去的是同一台机器，只让一份过网卡，到了那边再复制就行。能省多少，取决于 8 份会落在几台不同的机器上。

先看能手算的情形：2 台机器 A、B，每个 token 选 2 份，自己在 A。四种情况概率相同：

| 两份去哪 | (A, A) | (A, B) | (B, A) | (B, B) | 期望 |
|---|---|---|---|---|---|
| 直接发：过网卡几份 | 0 | 1 | 1 | 2 | 1 |
| 同机合并：过网卡几份 | 0 | 1 | 1 | **1** | 0.75 |

Table: 2 台机器、选 2 份时过网卡的份数

只有最后一种情况省了一份。推广到 $$N$$ 台机器、选 $$k$$ 份：$$k$$ 份覆盖的机器数期望是 $$N\left(1 - (1 - 1/N)^k\right)$$，再乘 $$1 - 1/N$$ 去掉本机。代入 $$N = k = 2$$，得到 $$1.5 \times 0.5 = 0.75$$，和表里一致。

EP=64、8 台机器时：

| 方式 | 每个 token 过网卡的份数 | 每张卡的网卡字节<br/>（4096 token，FP8 dispatch） |
|---|---|---|
| 每份直接发 | 8 × 7/8 = 7.00 | 212 MB |
| 去同一台机器的合并 | 8 × (1 − (7/8)⁸) × 7/8 ≈ 4.59 | 139 MB |
| 合并，且每个 token 最多去 4 台机器 | 4 × (1 − (3/4)⁸) × 7/8 ≈ 3.15 | 95 MB |

Table: 8 台机器、每个 token 选 8 个专家时过网卡的份数与字节

第三行是 DeepSeek-V3 的做法：训练时就限制路由，先选 4 台机器，再在其中选 8 个专家。**网卡上的字节从 7 份降到约 3 份**，代价是到了对方机器还要经 NVLink 再走一段。NVLink 快得多，这笔交换划算。

### 3. all_to_all 的时间怎样估

[《集合通信原语与代价模型》](/collective-communication-primitives-and-cost-model.html#二α-β-模型)的公式是：时间 = 步数 × 固定开销 α + 字节数 ÷ 带宽 β。用在 all_to_all 上有两处不同。

**步数只有一轮，但一轮里有很多条消息。** 每张卡同时发给所有对端，不像 ring 那样一步等一步。可是每条消息都要有人去发起。一个 CPU 线程逐条发起，和几百个 GPU 线程一起发起，时间差很多。

**NVLink 和网卡同时在搬，时间看慢的那个**：

$$
T_{\text{a2a}} \approx \alpha + \max\!\left(\frac{B_{\text{NIC}}}{\beta_{\text{NIC}}},\ \frac{B_{\text{NVL}}}{\beta_{\text{NVL}}}\right)
$$

本文的取值：

| 参数 | 取值 | 依据 |
|---|---|---|
| 网卡带宽 | 50 GB/s | NDR 400 Gb/s 单向 |
| NVLink 带宽 | 150 GB/s | DeepEP 官方在 H800 上单机跑出 153 GB/s<br/>H100 的 NVLink 更宽，这个值偏保守 |
| 固定开销 α | 机内 5 µs，跨机 20 µs | 模型的假设：参照 NCCL 调优表里网络每步 14 µs 取整 |
| 走 NVLink 的字节 | 按全部份数算 | 转发时几乎每份都要过一遍 NVLink，取上界 |

Table: 估算 all_to_all 时间用的参数

### 4. EP=64 跨 8 台机器：prefill 与 decode

prefill 每张卡 4096 个 token，decode 每张卡 128 个。用第九章的脚本算出来：

| 形态 | 实现 | 网卡字节 | 网卡时间 | NVLink 时间 | dispatch | combine | 一层 |
|---|---|---|---|---|---|---|---|
| prefill | 每份直接发 | 212 MB | 4.24 ms | 1.61 ms | 4.26 ms | 8.24 ms | 12.5 ms |
| ^^ | 同机合并 | 139 MB | 2.78 ms | 1.61 ms | 2.80 ms | 5.42 ms | 8.2 ms |
| ^^ | 同机合并，最多 4 台机器 | 95 MB | 1.91 ms | 1.61 ms | 1.93 ms | 3.72 ms | 5.6 ms |
| decode | 每份直接发 | 6.6 MB | 132 µs | 50 µs | 152 µs | 277 µs | 429 µs |
| ^^ | DeepEP 官方（H800） | — | — | — | 173 µs | 314 µs | 487 µs |

Table: EP=64、8 台机器时一层 MoE 的通信时间（FP8 dispatch、BF16 combine；字节和分项时间是 dispatch 方向的）

**说明**：

- **prefill 卡在网卡上**：网卡时间是 NVLink 的 1.2～2.6 倍。60 层这样的 MoE，一次前向要花 0.3～0.75 秒通信，所以要尽量和计算同时进行。
- **decode 也有一大半是字节**：6.6 MB 过网卡就要 132 µs，占 173 µs 的四分之三。剩下约 40 µs 才是固定开销。
- **decode 一层 487 µs 看着不多，但有几十层**：DeepSeek-V3 有 58 个 MoE 层，合计约 28 ms，和一步 decode 的预算是同一个量级。

### 5. prefill 与 decode 要的东西不一样

| 形态 | 每张卡发出 | 时间花在哪 | 要做的 | DeepEP v1 的 kernel |
|---|---|---|---|---|
| prefill / 训练 | 242 MB（dispatch）、470 MB（combine） | 网卡搬字节 | 少过几次网卡，把链路跑满，和计算重叠 | normal |
| decode | 7.6 MB，分成 1024 份 | 字节，加上发起、等待 | 去掉交换份数和 CPU 等待，多个线程一起发起 | low-latency |

Table: prefill 与 decode 的要求

这和[《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html#二算账decode-的-all_reduce-时间花在哪)里 decode 的 all_reduce 也不同。那里一次只有一条 128 KB 的消息，时间全花在互相等待上；这里每张卡有上千份几 KB 的数据，还多了一个问题：**谁来发起这么多条**。

## 三、NCCL 怎样搬：先交换份数，再合并发送

### 1. 发之前先交换份数，CPU 等一次

PyTorch 做变长 all_to_all 的接口是 `all_to_all_single(output, input, output_split_sizes, input_split_sizes)`。两个 split 参数的意思是：发给每个对端多少行，从每个对端收多少行。

发多少行自己知道。收多少行却要问对端，因为那是对端的 router 决定的：

![变长 all_to_all 之前先交换份数：每张卡把一行发出去，收到一列](/img/in-post/moe-communication-counts-exchange.svg)

所以每次 dispatch 实际上有四步：

| 步 | 做什么 | 小例子里的 rank0 |
|---|---|---|
| 1 | 数出发给每个对端多少份 | 1、1、1、1 |
| 2 | 和所有对端交换这个数 | 得到 1、1、2、1 |
| 3 | 把结果拷到主机内存，**CPU 停下来等它** | Python 列表 `[1, 1, 2, 1]` |
| 4 | 按总数开接收 buffer，再发 token | 开 5 行 |

Table: 用 all_to_all_single 做 dispatch 的四步

多付的代价：

- **第 2 步**：多一次集合通信，跨机器要十几到几十微秒（典型量级）。
- **第 3 步**：CPU 本来可以连续提交后面的 kernel，现在要停下来等 GPU 算完。
- **不能录进 CUDA Graph**：录制时没有地方可以「等一下再决定大小」。而 decode 几乎全靠回放录好的图（见[《推理侧的通信（上）》](/inference-communication-small-all-reduce-bypassing-nccl.html#六录进-cuda-graph对端地址怎样填进去)），这一层只能退出来。

combine 没有这个问题：它收发的份数就是 dispatch 的份数对调。所以 NCCL 路径上，一层 MoE 是**三次集合通信加一次 CPU 等待**。

> [!WARNING] 两边的 split 对不上会卡住
> 我发给你 2 行，你却只准备收 1 行，结果是 hang 或数据错位。这是 MoE 里最常见的一类 hang，排查方法见[第八章](#4-卡住或超时)。

### 2. ncclAlltoAll 就是 n 对 send / recv

NCCL 2.28 起有 `ncclAlltoAll`，但它**只支持每个对端份数相同**，2.32.3 的公共头文件里仍然没有变长版本。它在内部也没有专门的算法，只是展开成一组 send / recv：

```cpp title="enqueue.cc：taskAppend 把 ncclAlltoAll 展开为 send/recv"
// src/enqueue/enqueue.cc，taskAppend，有删节
if (info->coll == ncclFuncAlltoAll) {
  // allowUB：收发两块 buffer 都注册过（或在捕获 CUDA Graph）时，可以不经中转 buffer
  allowUB = captured || (sendLocalValid && recvLocalValid);
  for (int r = 0; r < comm->nRanks; r++) {
    NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncSend, collAPI,
                            (void*)((char*)info->sendbuff + r * info->count * ncclTypeSize(info->datatype)),
                            info->count, info->datatype, r, allowUB));
    NCCLCHECK(p2pTaskAppend(comm, info, ncclFuncRecv, collAPI,
                            (void*)((char*)info->recvbuff + r * info->count * ncclTypeSize(info->datatype)),
                            info->count, info->datatype, r, allowUB));
  }
}
```

所以 PyTorch 的两种用法最后是一样的：

```mermaid
%% 图：PyTorch 的 all_to_all_single 按份数是否相等分两条路，最后都是 n 对 send / recv
flowchart TB
    A["<b>all_to_all_single</b>"]
    E["<b>每个对端份数相同</b><br/>调用一次 ncclAlltoAll"]
    U["<b>份数不同</b><br/>自己循环 n 次 ncclSend、ncclRecv，放在一个 group 里"]
    P["<b>n 对 send / recv 任务</b><br/>合成一次 kernel 启动"]
    A -- "两个 split 都不传" --> E --> P
    A -- "传了 split" --> U --> P
```

- **份数为 0 的对端也照常发一次**，这样两边的 send 和 recv 总能配对。
- **FP8 可以搬**：all_to_all 不求和，所以不受「FP8 求和要 Hopper 以上」的限制。但转成 FP8、算 scale 要另写 kernel。

> [!NOTE] 一条例外：单机内用拷贝引擎
> 单机、两块 buffer 都是对称内存、并且指定了「不占 SM」（`NCCL_CTA_POLICY_ZERO`）时，NCCL 会用 GPU 的 copy engine 来搬（`src/ce_coll.cc`，要求 CUDA 12.5 以上）。all_to_all 不用求和，本来就不需要 SM。跨机器的 MoE 用不上这条路。

### 3. 跨机的每一块都由一个 CPU 线程发

n 对任务会被排成很多轮，每轮换一批对端，避免所有卡同时打向同一张卡。然后合成一次 kernel 启动。

- **同机的对端**：kernel 直接读写对方显存。
- **跨机的对端**：kernel 把数据写进中转 buffer，推一下计数器；CPU 上的 proxy 线程看到后调用网卡发送。这条链在[《NCCL 架构（下）》](/nccl-architecture-execution-how-one-all-reduce-runs.html#七proxy跨机时谁来操作网卡)讲过。

每张卡只有**一个** proxy 线程，它轮流照看所有对端。decode 时它要发多少次？

![合并发送与逐份直写：NCCL 路径一次 dispatch 约 224 次网络发送，逐份直写是 1024 次](/img/in-post/moe-communication-merge-vs-direct.svg)

- **NCCL 会合并**：框架先把发给同一个对端的 16 份排在一起，约 118 KB；NCCL 切成 4 块，56 个远端共约 224 次发送（按源码默认参数推算，均匀路由）。
- **224 次也不快**：每次都要「GPU 推计数器 → proxy 看到 → 提交给网卡 → 完成 → 通知对端」。提交一次按 1 µs 算，一共约 0.2 ms，而 DeepEP 整个 dispatch 才 173 µs。

图的下半部分是第五章的做法。它的条数更多，却更快，因为换了发起者。

### 4. decode 上多付的五项

| NCCL 路径多付的 | 后面怎样去掉 |
|---|---|
| 先交换份数，CPU 等一次，不能录进 CUDA Graph | 接收位置按最坏情况留好，份数跟着数据一起到 |
| 每次跨机发送都经过同一个 CPU 线程 | GPU 自己提交给网卡，几百个 warp 一起 |
| 数据先进中转 buffer，再拷到目的地 | 直接写到对端的接收位置 |
| 发之前按对端排序，收到后按专家排序 | 转 FP8、找位置、发送在一个 kernel 里做完 |
| kernel 从头到尾占着 SM 等对端 | 发完就退出，收的时候再启动一次 |

Table: NCCL 路径在 decode 上多付的五项

prefill 对这五项不太敏感，它的问题是网卡上的字节太多。所以 DeepEP 有两种做法，下面先看 prefill 用的。

## 四、先到同号 GPU，再转发：DeepEP 的 normal kernel

DeepEP 是 DeepSeek 开源的 MoE 通信库，提供 dispatch 和 combine 两类 kernel。

> [!NOTE] 第四、五章为什么用 DeepEP v1.2.1
> DeepEP 现在的主线是 V2，但这两章用 **v1.2.1（2025-09-15 发布）** 来讲，有三个原因：
>
> - 它是 DeepEP 目前唯一打了 tag 的版本，代码不会再变。
> - 「先转一手」和「逐份直写」在它里面是两套分开的 kernel，GPU 操作网卡的代码也在仓库里，能从头读到尾。V2 把两者合进一个接口，网卡部分交给了 NCCL。
> - vLLM 0.35.0 的 `deepep_high_throughput` 和 `deepep_low_latency` 用的仍是这套接口。
>
> V2 改了什么，见[第六章](#六底座换成-nccl-gindeepep-v2nccl_ep-与-all_to_all_vdev)。后来的版本（V2.5，2026-09-29）已经删掉 V1 的代码，新项目应直接用 V2。

### 1. 为什么能少过网卡

把小例子的 4 张卡放进 2 台机器，只看两个 token：

![先到同号 GPU，再在节点内转发：t5 只过一次网卡，t1 多走一段 NVLink](/img/in-post/moe-communication-same-index-forward.svg)

「同号」指在各自机器里的编号相同。这里 rank0 和 rank2 都是 0 号，rank1 和 rank3 都是 1 号。跨机时只在同号的卡之间发，到了对方机器再转给真正的目标。

为什么是同号，而不是随便哪张：

- **连接少**：每张卡只和其他机器的同号卡建连接，8 台机器只要 7 个对端，不是 56 个。
- **网络近**：很多集群把各台机器的同号网卡接在同一台交换机上（[rail-optimized 设计](/hardware-interconnect-pcie-nvlink-and-topology.html#2-rail-optimized-设计)），同号之间只过一跳。

NCCL 的 [PXN](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#5-pxn借邻居的网卡) 也是在机器内多走一段 NVLink，不过它转的是发送端。

换成真实规模里一个 token 的三份，两种走法的对比是：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：平坦 all_to_all 与 DeepEP normal kernel：前者三份各自过网卡，后者按节点去重网卡只过一份、节点内 NVLink 分发
flowchart TB
    subgraph flat["平坦 all_to_all（NCCL send/recv、DeepEP low-latency）：3 份各自过网卡"]
        S1["<b>节点 0 · GPU 2</b><br/>token t 的 3 个目标专家分别在节点 1 的 GPU 1 / 3 / 5"]
        S1 -- "RDMA ①" --> F1["节点 1 · GPU 1"]
        S1 -- "RDMA ②" --> F3["节点 1 · GPU 3"]
        S1 -- "RDMA ③" --> F5["节点 1 · GPU 5"]
    end
    subgraph dedup["DeepEP normal kernel：按节点去重，网卡只过 1 份，节点内 NVLink 分发"]
        S2["<b>节点 0 · GPU 2</b><br/>• kRDMASender：写本地 RDMA 发送队列<br/>• nvshmemi_ibgda_put_nbi_warp"]
        S2 -- "RDMA ①（发往同号 GPU）" --> R2["<b>节点 1 · GPU 2</b><br/>• 对称 RDMA buffer（rdma_channel_data）<br/>• kRDMAAndNVLForwarder 读 SourceMeta 决定去向"]
        R2 -- "NVLink 写 NVL buffer" --> D1["<b>节点 1 · GPU 1</b><br/>kNVLReceivers → recv_x"]
        R2 -- "NVLink 写 NVL buffer" --> D3["<b>节点 1 · GPU 3</b><br/>kNVLReceivers → recv_x"]
        R2 -- "NVLink 写 NVL buffer" --> D5["<b>节点 1 · GPU 5</b><br/>kNVLReceivers → recv_x"]
    end
    F3 ~~~ S2
    classDef nic fill:#fde2e2,stroke:#c0392b;
    classDef nvl fill:#e3f2e1,stroke:#2e7d32;
    classDef src fill:#e8eef7,stroke:#34495e;
    class S1,S2 src;
    class F1,F3,F5,R2 nic;
    class D1,D3,D5 nvl;
```

红色的是经网卡到达的，绿色的是经 NVLink 到达的。上面三份各过一次网卡，下面只过一次。[第二章](#2-有多少要过网卡)里「7 份降到 4.59 份」就是对所有 token 求的平均。

### 2. 两块 buffer：机器内一块，跨机一块

要让别的卡直接写进来，得先有一块对方知道地址的显存。DeepEP 建两块：

| | NVLink buffer | RDMA buffer |
|---|---|---|
| 给谁写 | 同一台机器的 8 张卡 | 其他机器的卡 |
| 怎样让对方找到 | 各自分配，用 CUDA IPC 交换句柄，每张卡存一张 8 个指针的表 | 从 NVSHMEM 的**对称堆**分配：每张卡同样大、偏移相同，知道自己的地址和对方编号就能算出对方的地址 |
| 要求 | 机器内两两有 NVLink | 网卡能让 GPU 直接操作（IBGDA，[第五章](#5-gpu-自己敲网卡的门铃)） |

Table: DeepEP v1 的两块通信 buffer

NVLink 这一块和 [custom all-reduce](/inference-communication-small-all-reduce-bypassing-nccl.html#三custom-all-reduce直接读对端显存) 用的是同一套机制。NVSHMEM 是 NVIDIA 的一个通信库，让 GPU 上的线程可以直接读写其他 GPU 的显存。

完整的对象清单放在这里，后面遇到名字可以回来查：

| 对象 | 谁创建 | 活在哪 | 谁能看见 | 活多久 |
|---|---|---|---|---|
| NVLink buffer（`num_nvl_bytes`） | `Buffer::Buffer` 的一次 `cudaMalloc`（尾部另加 barrier 信号与两张指针表） | 本卡 HBM | 同节点的 8 张卡：`Buffer::sync` 里各自 `cudaIpcOpenMemHandle` 打开对端句柄后可直接 store | 到 `destroy()`：`cudaIpcCloseMemHandle` + `cudaFree` |
| IPC 指针表<br/>（`buffer_ptrs_gpu`、`barrier_signal_ptrs_gpu`） | `Buffer::sync` 用 `cudaMemcpy` 把 8 个指针写进 NVL buffer 的尾部 | 本卡 HBM | 只有本卡的 kernel（作为 kernel 入参） | 同 NVL buffer |
| RDMA buffer（`num_rdma_bytes`） | `Buffer::sync` → `internode::alloc` → `nvshmem_align`，从 NVSHMEM 对称堆分配 | 本卡 HBM，在每个 PE 的堆里偏移相同 | 所有 PE：normal 模式的 PE 集合是各节点的同号 GPU，low-latency 模式是全部 rank；对端用「本地指针 + PE 号」寻址 | 到 `destroy()`：`internode::free` + `finalize` |
| channel 环形队列与 head / tail<br/>（`nvl_channel_x`、`channel_head_idx`、`channel_tail_idx`） | dispatch kernel 自己在 NVL buffer 上按「channel × 对端 rank」切指针 | **接收方**的 NVL buffer（源码注释：stored on the receiver side） | 发送方远程写数据与 tail，接收方本地读 tail、写 head | 一次 kernel 调用；显存本身一直在，语义每次重新划分 |
| LL 的接收槽位与计数<br/>（`rdma_recv_x`、`rdma_recv_count`） | host 侧 `LowLatencyLayout` 在 RDMA buffer 上切分，奇偶各一份 | 接收方的对称堆 | 任何来源 rank 的 warp 直接写 `rdma_recv_x[本地专家][来源 rank][槽位]` | 只有两组 buffer，最多同时持有两次 LL 调用的结果 |
| pinned 计数器<br/>（`moe_recv_counter` 等三个） | 构造函数里 `cudaMallocHost(..., cudaHostAllocMapped)` + `cudaHostGetDevicePointer` | 主机内存，同时映射进 GPU 地址空间 | GPU kernel 写，host 自旋读——normal kernel「CPU 等 GPU」的载体 | 整个 `Buffer` 的生命期 |
| RC QP（IBGDA） | NVSHMEM 在 `internode::init` 时按 `NVSHMEM_IBGDA_NUM_RC_PER_PE` 建好 | 队列上下文在网卡上，WQ / DBR / doorbell 映射进 GPU 地址空间（设备端 `state->globalmem.rcs`） | 本卡任何一个 warp：`ibgda_get_rc(dst_pe, qp_id)` 取到就能写 | NVSHMEM 会话期间 |
| dispatch 返回的 `handle` | `Buffer.dispatch`（`rank_prefix_matrix`、`channel_prefix_matrix`、`recv_src_idx`、`is_token_in_rank`、`send_head`） | 本卡 HBM，由 Python 持引用 | 调用方框架 | 到 combine 与反向传播用完 |
| `comm_stream` | 构造函数 `at::cuda::getStreamFromPool(true)` | host 侧的 stream 句柄 | 框架通过 `get_comm_stream` 拿去做 event 依赖 | 整个 `Buffer` 的生命期 |

Table: DeepEP 的对象：谁创建、活在哪、谁能看见、活多久

### 3. 机器内：接收方显存里的环形队列

发送方一边读 token 一边写给对方，对方一边收一边搬走，中间需要一个队列。DeepEP 每 2 个 SM 组成一条 channel，一个发，一个收。每条 channel 给每个来源留一段环形队列：

![NVLink channel 的环形队列：队列在接收方显存里，发送方远程写数据并推 tail，接收方轮询 tail 读走再推 head](/img/in-post/moe-communication-nvl-channel-queue.svg)

- **tail 归发送方管**：写完一批 token，把 tail 往后推，表示「这些可以读了」。
- **head 归接收方管**：读走以后把 head 往后推，表示「这些位置空出来了」。
- **队列在接收方的显存里**：发送方跨 NVLink 写，接收方只看自己的显存，等待时不占链路。

发送前先算 `tail − head` 是否还有一批的空位，没有就等。所以每批的大小必须小于队列容量，`Config` 的构造函数里有这条断言。

{% include anim.html name="moe-communication-nvl-queue-steps" title="channel 队列上发送方推 tail、接收方推 head 的逐步演示（缩小为 8 个槽、每批 3 个 token）" %}

> [!NOTE] Java 经验参照：ArrayBlockingQueue 与 channel 队列
> `ArrayBlockingQueue` 是定长数组加两个下标：生产者推进 `putIndex`，消费者推进 `takeIndex`，到头回到 0。这里 tail 就是 `putIndex`，head 就是 `takeIndex`。
>
> 对不上的有两处：
>
> - **内存在消费者那边**：生产者是跨 NVLink 的远程写，消费者轮询不跨链路。
> - **没有锁，也没有 `Condition`**：两边都靠反复读对方的下标。tail 用 release 写、acquire 读，保证接收方看到新 tail 时数据已经写完；head 晚一点看到只会多等一会儿，不会出错。

一批多少个 token、队列多长，由 `Config` 决定。默认值按卡数查表（2 到 160），不在表里的卡数会直接报错。源码注释写着「TODO: automatically tune」，README 建议在自己的集群上跑测试来调。

### 4. 跨机：五种 warp 接力

跨机的 kernel 里，一个 block 的 32 个 warp 分成五种角色：

| 角色 | 在哪张卡上 | 做什么 |
|---|---|---|
| `kRDMASender` | 源卡 | 读 token，按目标机器分块，经网卡写到对方机器的同号卡 |
| `kRDMASenderCoordinator` | 源卡 | 推 RDMA 队列的 tail，凑够一批再提交 |
| `kRDMAAndNVLForwarder` | 同号卡 | 等数据到，看 token 自带的信息决定给本机哪几张卡，经 NVLink 写过去 |
| `kForwarderCoordinator` | 同号卡 | 推 RDMA 队列的 head，告诉对方可以覆盖了 |
| `kNVLReceivers` | 目标卡 | 从机器内的队列读出来，放到最终位置 |

Table: 跨机 dispatch 的五种 warp 角色

跨机的这段也是环形队列，和上一节一样有 tail 和 head，只是写入改成了 RDMA。小例子里的 t5 就是：rank2 的 sender → rank0 的 forwarder → rank1 的 receiver。

combine 反过来走，而且中途就开始求和：目标机器先把 8 张卡上属于同一个 token 的结果加起来，再过网卡送回。所以 combine 过网卡的份数和 dispatch 一样少。

> [!NOTE] adaptive routing 要不要开
> 交换机的 adaptive routing 会让同一条流的包走不同的路。Megatron 的代码注释说必须关掉；DeepEP 的 README 说重负载时建议开，可以避开拥塞，轻负载时用静态路由，延迟低。两处说法不同，说明它和版本、集群有关。
>
> 值得留意的原因是：RDMA 队列靠「先写数据，再推 tail」的顺序工作，依赖[同一条 QP 上的写按顺序到达](/rdma-and-gpudirect.html#三verbs-对象pdqp-与-cq)。跨机 dispatch 偶尔超时的时候，路由模式是要查的一项。

### 5. 发之前仍要等一次 CPU

一次 dispatch 其实启动三个 kernel：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
%% 图：normal kernel 一次 dispatch 的三步在 host 与 device 之间的往返，中间是 CPU 自旋等 pinned 计数器
flowchart TB
    H1["<b>host：启动 get_dispatch_layout</b><br/>在 Buffer 自己的 comm_stream 上"]
    D1["<b>device：get_dispatch_layout</b><br/>topk_idx → num_tokens_per_rank、num_tokens_per_rdma_rank、num_tokens_per_expert、is_token_in_rank"]
    H2["<b>host：把 pinned 计数器置 −1，启动 notify_dispatch</b><br/>总数与每个本地专家各一个计数器"]
    D2["<b>device：notify_dispatch</b><br/>• 把要发给每个对端的 token 数写进对端 buffer<br/>• barrier_block 同步<br/>• 算出本 rank 会收到多少、每个本地专家多少、channel_prefix_matrix<br/>• 把总数写进 pinned 的 moe_recv_counter"]
    W["<b>host：自旋等计数器变为非负</b><br/>• 整条路径上唯一的 host 同步<br/>• 超时抛 DeepEP error: CPU recv timeout<br/>• 它让这一层退出 CUDA Graph"]
    H3["<b>host：按总数分配 recv_x、recv_topk_idx 等输出</b><br/>再启动数据 kernel"]
    D3["<b>device：dispatch</b><br/>• 节点内走 channel 环形队列（第 3 节）<br/>• 跨节点先 RDMA 到同号 GPU 再 NVLink 转发（第 4 节）<br/>• 返回 handle 供 combine 与反向复用"]
    H1 --> D1 --> H2 --> D2 --> W --> H3 --> D3
    classDef host fill:#e8eef7,stroke:#34495e;
    classDef dev fill:#e3f2e1,stroke:#2e7d32;
    classDef wait fill:#fff4d6,stroke:#b9770e;
    class H1,H2,H3 host;
    class D1,D2,D3 dev;
    class W wait;
```

- **第一个 `get_dispatch_layout`**：看路由结果，数出发给每张卡、每台机器、每个专家多少份，并标出哪些可以合并。
- **第二个 `notify_dispatch`**：把份数直接写到对端显存，等所有人写完，算出自己一共会收到多少，再写进一个 CPU 能看到的计数器。
- **CPU 在这里等**：拿到总数才能分配接收 buffer。
- **第三个 `dispatch`**：真正搬 token。

和 NCCL 路径比，交换份数由 GPU 之间直接完成，省了一次集合通信。**但 CPU 仍然要等，所以这一层还是不能录进 CUDA Graph。** vLLM 用这个后端并且 DP 大于 1 时，会直接关掉 CUDA Graph。

参数 `num_worst_tokens` 可以绕开等待：直接告诉它最多收多少。不过文档写明只支持单机。

### 6. 占多少 SM，送到以后怎样排

**占多少 SM**。默认 20 个，剩下的给计算。这是一个要权衡的数：太少跑不满链路，太多抢了计算。官方数字：

| 卡数 | dispatch | combine | 卡在哪 |
|---|---|---|---|
| 8（单机） | 153 GB/s | 158 GB/s | NVLink（H800 最多约 160 GB/s） |
| 16 | 43 GB/s | 43 GB/s | 网卡（最多约 50 GB/s） |
| 32 | 58 GB/s | 57 GB/s | 网卡 |
| 64 | 51 GB/s | 50 GB/s | 网卡 |

Table: DeepEP v1.2.1 normal kernel 的官方带宽（H800 + CX7 400 Gb/s，4096 token，每 token 最多 4 台机器）

跨机时已经接近网卡的极限。要再快只能少搬字节，这正是第二章算的那笔账。

**送到以后怎样排**。`recv_x` 按来源 rank 连续排列，每个 token 带着自己选了哪些专家、权重是多少。专家计算要的是按专家排列，这一步 DeepEP 不做，留给框架（[第七章](#七框架里怎样接megatron-与-vllm)）。

## 五、逐份直写：DeepEP 的 low-latency kernel

### 1. 再去掉三样东西

normal kernel 对 decode 仍然太重：

- CPU 要等一次，不能录进 CUDA Graph。
- 从发到收一直占着 SM。
- 队列、分批、协调这些步骤是为几 MB 的消息设计的，每份只有 7 KB 时全是额外开销。

low-latency kernel 把它们都去掉，也不再转手，每一份直接写到目标卡：

| 去掉什么 | 换成什么 | 代价 |
|---|---|---|
| 先交换份数，CPU 等 | 接收位置按最坏情况留好，份数跟着数据到 | 多占显存 |
| 队列和分批 | 每个 warp 写完一份就自己发 | 条数多：EP=64 一次 1024 条 |
| 一直占着 SM | 发完就退出，收的时候再启动一次 | 框架要多管一步 |
| 经同号卡转一手 | 直接到目标卡 | 网卡字节多：7 份，不是 4.59 份 |

Table: low-latency kernel 去掉了什么，换成了什么

最后一行说明了为什么要有两种做法：decode 的字节少，多过几次网卡换来少等几次，划算；prefill 正好相反。

### 2. 接收位置按最坏情况留好，份数跟着数据走

不知道会收到几份，那就按最多的情况留位置。每个本地专家，为每个来源 rank，留出「一张卡最多能发的 token 数」个位置：

![low-latency 的接收槽位与计数：rank0 的 16 个位置用了 5 个](/img/in-post/moe-communication-ll-slots.svg)

- **发送方自己就能算出写到哪**：第几个专家、我是几号、这是我发给它的第几份，三个数定出位置，不用问对方。
- **发完再补一个计数**：负数减 1 的写法是为了区分「一份都没有」（−1）和「还没到」（0）。
- **接收方等计数**：看到不是 0，就知道有几份、在哪几个位置。

真实规模下这要多少显存：256 个专家 × 128 token × 14,352 字节 ≈ **470 MB**。而且要备两份轮换，让下一次 dispatch 不用等上一次用完，合计近 1 GB。README 因此建议每张卡每次的 token 数不超过 256。

> [!WARNING] 最多同时持有两次结果
> 只有两份 buffer，所以任何时刻最多保留两次 low-latency 调用的输出。第三次调用会覆盖第一次的结果。

逐步看小规模下一次 dispatch 的计数怎样凑齐：

{% include anim.html name="moe-communication-ll-count-steps" title="LL dispatch 领槽号、凑齐完成计数器、发 −n−1、接收方解码的逐步演示（缩小为 2 个 rank、每 rank 2 个专家、3 个 token、top-2）" %}

### 3. 一次 dispatch：发送、退出、接收

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一次 LL dispatch 的数据流：token warp 写发送槽，NVLink 可达则直写对端显存，否则 IBGDA 发 RDMA，最后原子加计数
flowchart TB
    subgraph send["send 阶段：LOW_LATENCY_SEND_PHASE"]
        A["<b>token warp：读一行 BF16</b><br/>• kUseFP8 时每 128 通道求 amax、转 FP8<br/>• 写本地发送槽（16 B 头 + 数据 + scale）"]
        B["<b>前 top-k 个 warp 各管一个目标专家</b><br/>• 算 dst_rank、dst_expert_local_idx<br/>• 目标槽位 = recv_x#91;dst_expert#93;#91;src_rank#93;#91;slot#93;"]
        C{"nvshmemi_get_p2p_ptr 非零？"}
        D["<b>NVLink 可达</b><br/>UNROLLED_WARP_COPY 直写对端显存"]
        E["<b>nvshmemi_ibgda_put_nbi_warp</b><br/>• warp 自己写 WQE、敲 doorbell<br/>• qp_id = dst_expert_local_idx"]
        F["<b>负责该专家的 warp group：等本专家发完</b><br/>• 完成计数器到 2 × FINISHED_SUM_TAG<br/>• 向 (dst_rank, expert) 原子加 rdma_recv_count = -num_sent - 1"]
        A --> B --> C
        C -- "是" --> D --> F
        C -- "否" --> E --> F
    end
    G["<b>kernel 退出，SM 全部释放</b><br/>• RDMA 在网卡与对端显存之间继续<br/>• return_recv_hook=True 时框架稍后调用 hook()"]
    subgraph recv["recv 阶段：LOW_LATENCY_RECV_PHASE（hook 再启动同一 kernel）"]
        H["<b>每个 warp group 负责一个 (local_expert, src_rank)</b><br/>• 一个 lane 用 ld_acquire 自旋等 rdma_recv_count 非零<br/>• clock64 计时累加进 dispatch_wait_recv_cost_stats"]
        I["<b>解码 n = -count - 1</b><br/>atomicAdd(packed_recv_count#91;expert#93;, n) 领一段输出下标"]
        J["<b>把 n 个槽拷到 packed_recv_x#91;expert#93;#91;...#93;</b><br/>输出天然按本地专家分组，不再 permute"]
        H --> I --> J
    end
    F --> G --> H
    classDef phase fill:#e8eef7,stroke:#34495e;
    classDef net fill:#fde2e2,stroke:#c0392b;
    classDef idle fill:#fff4d6,stroke:#b9770e;
    class A,B,C,D,F,H,I,J phase;
    class E net;
    class G idle;
```

**发送阶段**，每个 token 由一组 warp 处理：

1. 读一行 BF16，需要时转成 FP8，写进本地的发送位置，前面加 16 字节，记下它是第几个 token。
2. 前 $$k$$ 个 warp 各管一个目标专家，算出位置后直接写：对方在同一台机器就走 NVLink，否则由网卡写。
3. 某个专家的份全部发完，再给对方加上计数。怎样知道「全部发完」：一个 warp 先数出总共该发几份，其他 warp 每发一份记一次，两边对上就是发完了。

**接收阶段**，每组 warp 负责一个（专家，来源 rank）：等计数、领一段输出位置、把数据拷过去。输出直接就是**按本地专家分组**的，框架不用再排序。

> [!NOTE] warp 怎样分工
> 256 个专家、132 个 SM 的 H100 上，每个 block 分成 2 组 warp，用 128 个 block，正好每组负责一个专家。组数、block 数由专家数和 SM 数算出（`ceil(num_experts / num_device_sms)`）。

combine 的结构相同，方向相反：专家的输出写回来源卡的位置，再置一个标志；来源卡等到自己的 $$k$$ 个标志都到了，按权重相加。打开 `zero_copy` 时，专家可以把结果直接算进发送 buffer，省一次拷贝。

### 4. 发完就退出：SM 让给另一个 batch

上图黄色那一格是这套设计的一个关键：**数据在网络上飞的时候，GPU 上没有任何通信 kernel。** 参数 `return_recv_hook=True` 时，发送和接收拆成两次启动：

```cpp title="low_latency_dispatch：return_recv_hook 的分支"
auto launch_stream = return_recv_hook ? compute_stream : comm_stream;
launcher(return_recv_hook ? LOW_LATENCY_SEND_PHASE : (LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE));
// ...
if (return_recv_hook) recv_hook = [=]() { launcher(LOW_LATENCY_RECV_PHASE); };
```

框架拿到一个 `hook`，等真正需要结果时再调用它。空出来的时间可以算别的，比如把一个 batch 拆成 A、B 两半交错执行：

![双 micro-batch 重叠的时间轴（LL kernel + return_recv_hook）](/img/in-post/moe-communication-ll-two-microbatch-overlap.svg)

蓝色是 batch A，橙色是 batch B，深色是通信 kernel，虚线框是网卡上正在传的数据。块的宽度只是示意。

- **A 发完就退出**，B 的 attention 立刻用上全部 SM。
- **B 算完 attention**，A 的数据也到了，调用 A 的 `hook()` 收下来。
- **接着发 B 的数据**，它在 A 的专家计算期间传输。

normal kernel 做不到这样：它从发到收一直占着约定数量的 SM。

### 5. GPU 自己敲网卡的门铃

到这里还有一个问题没有回答：1024 条消息由谁提交给网卡？

**平时由 CPU 提交**。[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html#1-work-requestcompletion-queue-与轮询)讲过，发起一次 RDMA 写要三步：往队列里写一条工作请求（WQE），更新一个「写到第几条了」的记录（DBR），再写网卡上的**门铃**寄存器。这三样东西默认只映射给 CPU，所以 NCCL 要有 proxy 线程。

**IBGDA**（InfiniBand GPUDirect Async）把这三样映射进 GPU 的地址空间，GPU 线程对它们的写入，在 PCIe 上看和 CPU 写没有区别。于是每个 warp 可以自己提交：

```cpp title="ibgda_device.cuh：nvshmemi_ibgda_put_nbi_warp"
// csrc/kernels/ibgda_device.cuh，有删节
nvshmemi_ibgda_put_nbi_warp(uint64_t req_rptr, uint64_t req_lptr, size_t bytes, int dst_pe, int qp_id, int lane_id, int message_idx) {
    // !ref ibgda-qp
    auto qp = ibgda_get_rc(dst_pe, qp_id);
    // 每个 lane 取一段：查 lkey / rkey（ibgda_get_lkey_and_rkey），一条消息最多切成 num_wqes 段
    // ...
    // !ref ibgda-reserve
    if (lane_id == 0) base_wqe_idx = ibgda_reserve_wqe_slots(qp, num_wqes);
    base_wqe_idx = __shfl_sync(0xffffffff, base_wqe_idx, 0);
    if (lane_id < num_wqes)
        // !ref ibgda-wqe
        ibgda_write_rdma_write_wqe(qp, my_laddr, my_lkey, my_raddr, my_rkey, my_chunk_size, wqe_idx, &wqe_ptr);
    __syncwarp();
    // !ref ibgda-submit
    if (lane_id == 0) ibgda_submit_requests<kAlwaysDoPostSend>(qp, base_wqe_idx, num_wqes, message_idx);
}
```

- **[选一条队列](#ibgda-qp)**：到每个对端有几条队列。low-latency 模式用目标专家的编号选，所以队列数要等于每张卡的专家数。
- **[先占位置](#ibgda-reserve)**：很多 warp 同时往一条队列写，用一次原子加领到各自的位置。
- **[写工作请求](#ibgda-wqe)**：每个 lane 写一条。
- **[按顺序提交](#ibgda-submit)**：等前面位置的都写好了，再更新 DBR、敲门铃。为了少写几次 PCIe，默认每 4 条敲一次。

{% include anim.html name="moe-communication-ibgda-doorbell-steps" title="多个 warp 在一条 QP 上占 WQE 槽、按序提交、每 4 条敲一次门铃的逐步演示（缩小为 8 个 WQE 槽、5 条消息）" %}

> [!NOTE] 最后不满 4 条的怎么办
> 不会漏掉。每个专家发完以后还要发一次计数，它走同一条队列，而且必定敲门铃。这一下会把前面攒着的几条一起交出去。

**要让 GPU 能写网卡，有两种开法**（DeepEP 的 `third-party/README.md`）：

- **传统 IBGDA**：改 NVIDIA 驱动参数 `PeerMappingOverride=1`，允许 GPU 写另一个 PCIe 设备的寄存器。
- **CPU 协助**：装 [GDRCopy](/rdma-and-gpudirect.html#1-gdrcopycpu-直接读写显存)，GPU 仍然写工作请求，门铃由 CPU 代敲，稍慢一点。

> [!NOTE] IBRC 与 IBGDA
> NVSHMEM 自己也有两种发起方式。IBRC 是 GPU 把请求放进队列，由主机上的线程取出来提交，和 NCCL 的 proxy 是一回事。DeepEP 要求用 IBGDA，环境变量是 `NVSHMEM_IB_ENABLE_IBGDA=1`，由它自己设置。DeepEP 没有调用 NVSHMEM 的公开接口，而是把其中 IBGDA 的设备端函数复制出来做了简化。

### 6. 省掉了哪些等待，哪些省不掉

同一条跨机消息，两种发起方式各经过谁：

```mermaid
%% 图：NCCL NET 与 IBGDA 的参与者对比：前者两端各过一次 CPU proxy，后者 CPU 不在路径上、每个 warp 自己写 WQE 敲 doorbell
sequenceDiagram
    participant GK as GPU kernel
    participant PX as CPU proxy
    participant NW as NIC / 网络
    participant RPX as 对端 proxy
    participant RGK as 对端 GPU
    Note over GK,RGK: NCCL NET：两端各过一次 CPU，proxy 串行服务所有 channel
    GK->>GK: 写 channel buffer，推 tail
    PX->>GK: 轮询到 tail（PCIe 读 / GDRCopy）
    PX->>NW: ibv_post_send 写 WQE、DBR、doorbell
    NW->>RPX: CQ 完成，对端 proxy 轮询到
    RPX->>RGK: 推对端 tail
    RGK->>RGK: 轮询到 tail，读 channel buffer
    Note over GK,RGK: IBGDA（DeepEP LL）：CPU 不在路径上，每个 warp 独立发起
    GK->>GK: warp 写 WQE、更新 DBR（GPU 内存）
    GK->>NW: warp 写 doorbell（一次 PCIe 写）
    NW->>RGK: 数据 + 原子加计数落在对端显存
    RGK->>RGK: warp 轮询本地 rdma_recv_count
```

| 环节 | NCCL NET（proxy）一条消息的发起 | IBGDA 一条消息的发起 |
|---|---|---|
| <span style="white-space:nowrap">第 1 步</span> | GPU kernel 写数据到 buffer、推 tail（显存或 sysmem） | warp 写 WQE（GPU 内存里的 WQ） |
| <span style="white-space:nowrap">第 2 步</span> | proxy 线程轮询到 tail（跨 PCIe 读，或 GDRCopy） | warp 写 DBR（GPU 内存） |
| <span style="white-space:nowrap">第 3 步</span> | proxy 调 `ibv_post_send`：写 WQE、DBR、doorbell（CPU → NIC） | warp 写 doorbell（GPU → NIC，一次 PCIe 写） |
| <span style="white-space:nowrap">发起者</span> | 一个 progress 线程串行服务本 rank 所有 channel × 对端 | 每个 warp 独立，发起并发度 = 活跃 warp 数 |
| 完成 | proxy 轮询 CQ → 推对端 tail → 对端 kernel 轮询到 | 数据与计数直接落在对端显存，对端 warp 轮询本地 |

Table: 一条跨节点消息的发起：NCCL NET 与 IBGDA

**省掉的**：

- proxy 发现「有新数据」的等待。
- CPU 上调用网卡库的时间。
- 最重要的是**排队**。1024 条要在 173 µs 内发完，平均每微秒 6 条。一个线程每条花 1 µs，就要 1 ms；几百个 warp 一起发才做得到。

**省不掉的**：网卡处理请求、线缆和交换机的延迟、写入对方显存。用官方数字减去搬字节的时间，剩下的固定开销是：

| 卡数 | dispatch 官方 | 其中搬字节 | 剩下 | combine 官方 | 其中搬字节 | 剩下 |
|---|---|---|---|---|---|---|
| 8（单机） | 77 µs | 50 µs | 27 µs | 114 µs | 98 µs | 16 µs |
| 16 | 118 µs | 76 µs | 42 µs | 195 µs | 147 µs | 48 µs |
| 64 | 173 µs | 132 µs | 41 µs | 314 µs | 257 µs | 57 µs |

Table: 从 DeepEP 官方延迟里减去搬字节的时间

跨机以后剩下 40～60 µs，包括 kernel 启动、网卡和网络、接收端等待。它随卡数变化不大，**再往下降就要靠少搬字节了**。

## 六、底座换成 NCCL GIN：DeepEP V2、nccl_ep 与 all_to_all_vdev

第四、五章的 DeepEP 自带一整套「GPU 操作网卡」的代码，依赖 NVSHMEM。后来 NCCL 自己提供了这个能力，叫 **GIN**（GPU-Initiated Networking），几个 MoE 通信库都改建在它上面。思路没有变，变的是谁来写网卡队列。

> [!NOTE] 本章的 DeepEP V2 用哪个版本
> 用提交 `a56d6156febcd9976e55adc85b5155bfac9f28f8`（2026-09-16）。这一版 V2 没有打 tag，只能指定提交。选这一个，是因为 vLLM 0.35.0 的安装脚本锁定的就是它，本文讲的行为和 vLLM 用户实际装到的一致。之后的 V2.5（2026-09-29）把 `ElasticBuffer` 改名为 `EPBuffer`，并删掉了 V1 的代码。
>
> 自己安装时要留意：vLLM 的安装脚本还给这个提交打了一个补丁，修正 GIN barrier 只在第一条网卡队列上发完成信号、可能漏掉其他队列的问题。直接从 GitHub 装这个提交，拿到的是没打补丁的版本。

### 1. GIN：NCCL 把操作网卡的能力交给用户的 kernel

以前 NCCL 只能从 CPU 调用：`ncclAllReduce` 提交一个 NCCL 自己的 kernel。现在它另有一套**设备端 API**，可以在自己写的 kernel 里直接发起通信：

1. 在 CPU 上，从已有的 communicator 创建一个能传进 kernel 的对象（`ncclDevCommCreate`），并登记一块对称内存。
2. 在 kernel 里，`put` 把一段数据写到某个对端。
3. 写完时顺便给对端的**信号**加一，对端等这个信号就知道数据到了。

信号分两种：strong 表示「之前发给它的都到了」，weak 只表示「这一条到了」。和第五章的「最后补一个计数」是同一个用途。

`put` 下面由谁真正提交，有几种后端：

| 后端 | 谁提交给网卡 | 什么时候用 |
|---|---|---|
| GDAKI | GPU 自己写网卡队列，基于 NVIDIA 的 DOCA GPUNetIO | Mellanox / NVIDIA 网卡 |
| EFA GDA | GPU 自己写 | AWS 的 EFA 网卡 |
| proxy | GPU 把请求放进队列，CPU 线程代发 | 网卡不支持 GPU 直接操作时兜底 |

Table: GIN 常用的几种后端

默认自动选，`NCCL_GIN_TYPE` 可以指定，`NCCL_GIN_ENABLE=0` 关闭。GDAKI 和第五章的 IBGDA 是一回事，只是换成由 NCCL 来初始化。**kernel 里写的是同一句 `put`，不用再自己维护网卡队列的代码。**

注意：这套 API 不会让 `ncclAlltoAll` 变快。从 CPU 调用的集合通信仍然走 proxy。

### 2. DeepEP V2：一个接口，两种走法

V2 把 normal 和 low-latency 两套接口合成一个 `ElasticBuffer`。第四章的「先转一手」和第五章的「直接写」都还在，变成一个参数 `allow_hybrid_mode`：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：DeepEP V2 的两种走法：多台机器且允许 hybrid 时先到同号卡再转发，否则直接写到目标卡，最后都由另一个 kernel 压紧
flowchart TB
    A["<b>ElasticBuffer.dispatch</b><br/>num_sms、num_qps 不填就按公式算"]
    H["<b>hybrid：先到同号卡，再转发</b><br/>• 思路同第四章<br/>• 跨机走 GIN put，机器内走 NVLink"]
    D["<b>direct：直接写到目标卡</b><br/>• 思路同第五章<br/>• 能走 NVLink 就走，否则 GIN put"]
    E["<b>copy epilogue：第二个 kernel</b><br/>把收到的 token 拷成连续的 recv_x"]
    A -- "多台机器，且 allow_hybrid_mode" --> H --> E
    A -- "只有一个 NVLink 域，或关掉了 hybrid" --> D --> E
```

和 V1 相比：

| | V1（v1.2.1） | V2（a56d6156） |
|---|---|---|
| GPU 操作网卡 | NVSHMEM 的 IBGDA，代码复制进仓库 | NCCL GIN，可以直接用框架已有的 communicator |
| 接口 | normal、low-latency 各一套 | 统一的 `ElasticBuffer` |
| 用几个 SM | 默认 20，或自己试 | 按公式算，V3 这类训练 4～6 个 |
| 同一张卡上选中两个专家 | low-latency 发两份 | 只发一份 |
| CPU 要不要等 | normal 要，low-latency 不要 | 可选（`do_cpu_sync`） |
| 传输时完全不占 SM | low-latency 的 hook 可以 | **不再支持** |
| 规模 | normal 最多 160 张卡 | README 称支持到 2048 |
| kernel 编译 | 安装时编译 | 运行时编译（JIT） |

Table: DeepEP V2 相对 V1 的变化

第六行是 V2 失去的能力：跨机的低延迟 EP 不能再「发完就退出，一个 SM 都不占」。它的回答是把占用降下来，跨机时按公式只要几个 SM，但不是零。所以第五章第 4 节那种双 batch 交错，vLLM 0.35.0 在 NVIDIA 卡上只支持 V1 的两个后端和 `nixl_ep`、`mooncake_ep`，不支持 `deepep_v2`。

### 3. V2 直接写：接收区只按来源分

V2 的 direct 模式和第五章很像，但接收区的排法不同：

![DeepEP V2 直发模式的接收区：只按来源 rank 分段，每格自带专家编号](/img/in-post/moe-communication-v2-direct-slots.svg)

- **不按专家分**：同样的 rank0，第五章要 16 个位置，这里 8 个。每张卡有 4 个专家时，就是四分之一。
- **一个 token 去同一张卡只写一份**：它选了哪几个专家，写在数据后面。
- **代价是多一次拷贝**：收到的位置中间有空，要再启动一个 kernel 挤到一起。

核心的几行代码：

```cpp title="dispatch.cuh：V2 direct 模式怎样发一个 token"
// deep_ep/include/deep_ep/impls/dispatch.cuh（a56d6156），有删节
// !ref v2-dedup
if (ptx::deduplicate(stored_dst_rank_idx, lane_idx) and stored_dst_rank_idx >= 0)
    // !ref v2-slot
    stored_dst_slot_idx = atomicAdd(workspace_layout.get_scaleup_atomic_sender_counter() + stored_dst_rank_idx, 1);
// ...
const auto dst_ptr = stored_dst_slot_idx >= 0 ?
    gin.get_sym_ptr<team_t>(recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(), stored_dst_rank_idx) :
    nullptr;
if (dst_ptr != nullptr)
    // !ref v2-nvlink
    ptx::tma_store_1d(dst_ptr, tma_buffer.get_base_ptr(), tma_buffer.get_num_bytes<false>());
// ...
if (stored_dst_slot_idx >= 0 and dst_ptr == nullptr) {
    // !ref v2-put
    gin.put<team_t>(recv_buffer.get_token_buffer(stored_dst_slot_idx).get_base_ptr(),
                    send_buffer_ptr, tma_buffer.get_num_bytes<false>(), stored_dst_rank_idx);
}
```

- **[去重](#v2-dedup)**：$$k$$ 个目标里，去同一张卡的只留一个。
- **[领位置](#v2-slot)**：每个目标 rank 一个计数器，加一就得到自己是第几份。
- **[走 NVLink](#v2-nvlink)**：对方在同一个 NVLink 域，直接写。用的是 TMA（Hopper 起的整块拷贝引擎），一条指令写一整行，所以几个 SM 就够。
- **[走网卡](#v2-put)**：否则交给 GIN。第五章占位置、写 WQE、敲门铃的那几十行，在这里是一句 `put`。

份数由同一个 kernel 里另外几个 warp 同时发给对端。全部发完后，所有卡用 GIN 信号做一次 barrier，确认数据都到了。

**CPU 要不要等，由调用方决定。** `do_cpu_sync=True` 时 CPU 等份数，`recv_x` 开得刚好；设为 `False` 就不等，`recv_x` 按最坏情况开。vLLM 用的是后一种，所以不需要为它关掉 CUDA Graph。

### 4. V2 怎样算出要用几个 SM

V1 的 20 个 SM 是试出来的。V2 按带宽算：**GPU 喂数据的速度，只要跟得上最慢的那条链路就够了。**

$$
\text{SM 数} = 1.25 \times \frac{\text{每秒要读写的显存字节}}{\text{一个 SM 每秒能读写的字节}}
$$

源码里一个 SM 每秒读 200 GB、写 50 GB；1.25 是余量；结果向上取偶数，最少 4 个。代入 V3 的形状（256 个专家、每个 token 选 8 个、网卡 50 GB/s、每台 8 张卡、hybrid 模式）：

| 机器数 | 每收到 1 字节，过网卡多少 | 网卡跑满时每秒收到 | 每收到 1 字节，要写显存多少 | 需要的 SM | 加余量、取偶数 |
|---|---|---|---|---|---|
| 2 | 0.153 | 327 GB/s | 1.31 | 8.5 | **12** |
| 4 | 0.373 | 134 GB/s | 1.26 | 3.4 | **6** |
| 8 | 0.604 | 83 GB/s | 1.22 | 2.0 | **4** |

Table: 按 V2 的公式算跨机 dispatch 要用几个 SM

- **机器越多，要的 SM 越少**：同一台机器里的重合变少，更多字节要过网卡，网卡更早成为瓶颈，GPU 不用喂那么快。
- **和官方配置一致**：下面的官方表里，2 台机器用 12 个、4 台用 6 个。

| GPU | 规模 | dispatch | combine | SM 数 |
|---|---|---|---|---|
| Hopper | 2 台 × 8 卡 | 90 GB/s | 81 GB/s | 12 |
| Hopper | 4 台 × 8 卡 | 61 GB/s | 61 GB/s | 6 |
| Blackwell | 2 台 × 8 卡 | 90 GB/s | 91 GB/s | 12 |
| Blackwell | 单机 8 卡 | 726 GB/s | 740 GB/s | 64（性能最高） |
| ^^ | ^^ | 643 GB/s | 675 GB/s | 24（最省 SM） |

Table: DeepEP V2 的官方带宽（CX7 网卡，8192 token、hidden 7168、每个 token 选 8 个）

> [!WARNING] 这些带宽不能和 V1 的表直接比
> V2 的数字是「逻辑带宽」，把发给自己这台机器的那部分也算进去了，所以会超过网卡的 50 GB/s。V1 的表用的是 4096 token，并且限制每个 token 最多去 4 台机器。README 自己的结论是：峰值最多快 1.3 倍，SM 最多省到四分之一。

这个公式假设专家负载均匀。源码注释写明，用 V3 那种「最多去 4 台机器」的路由时不要用它，要自己指定 `num_sms`。

### 5. nccl_ep：NCCL 团队自己的 EP 库

`nccl_ep` 建在同一套设备端 API 上，提供 `ncclEpDispatch` 和 `ncclEpCombine`，也分两种算法：

| | 思路 | 输出排列 |
|---|---|---|
| Low-Latency | 直接写，同第五章；可以只发送（`send_only`），稍后再收 | 按专家 `[专家数, 收到的 token 数, hidden]`，或按来源 rank |
| High-Throughput | 机器内用 NVLink 汇集，跨机用 RDMA，同第四章 | 一段连续的 token，或按专家分组 |

Table: nccl_ep 的两种算法

它是 C 接口，不依赖 PyTorch。2.32.3 的源码里在 `contrib/nccl_ep`，之后的开发移到了 NVIDIA/nccl-extensions 仓库。PyTorch 2.16.0 带了绑定，Megatron 可以通过 TransformerEngine 使用它。

README 给出的 low-latency 数字（H100、128 token、BF16、基于 NCCL 2.29）：8、16、32、64 张卡的 dispatch 分别是 224、77、54、49 GB/s。硬件和数据类型都和 DeepEP 的表不同，只能看趋势：同样是跨机以后就卡在网卡上。

### 6. PyTorch 的 all_to_all_vdev：接收方来读

前面几种都是为 MoE 专门写的。PyTorch 另外提供了一组**通用的**变长 all_to_all，名字里的 vdev 表示「份数在设备上」：

| 算子 | 做什么 |
|---|---|
| `symm_mem.all_to_all_vdev` | 变长 all_to_all，份数是显存里的张量，不是 Python 列表 |
| `symm_mem.all_to_all_vdev_2d` | 按（rank，专家）给份数，收到后直接按专家排好，用于 dispatch |
| `symm_mem.all_to_all_vdev_2d_offset` | 上一个的逆操作，用于 combine |

Table: PyTorch 2.16.0 的三个设备端变长 all_to_all 算子

它们建在 NVSHMEM 上，用之前要 `set_backend("NVSHMEM")`。做法是两个 kernel 接连启动，中间没有 CPU 等待。第一个交换份数：

```cpp title="nvshmem_extension.cu：exchangeSplitAndOffset"
// torch/csrc/distributed/c10d/symm_mem/nvshmem_extension.cu（PyTorch 2.16.0），有删节
__global__ void exchangeSplitAndOffset(int64_t* input_splits, int64_t* out_splits_offsets, nvshmem_team_t team) {
  int mype = nvshmem_team_my_pe(team);
  int npes = nvshmem_team_n_pes(team);
  auto output_splits = out_splits_offsets;
  auto source_offsets = out_splits_offsets + npes;
  int tid = threadIdx.x;
  __shared__ int64_t peer_offsets[THREADS_PER_BLOCK];

  // Scan input splits to get the source offsets
  // !ref vdev-scan
  prefixSum(peer_offsets, input_splits, npes);
  __syncthreads();
  if (tid < npes) {
    int peer_global = nvshmem_team_translate_pe(team, tid, NVSHMEM_TEAM_WORLD);
    // !ref vdev-put
    nvshmem_int64_p(source_offsets + mype, peer_offsets[tid], peer_global);
    nvshmem_int64_p(output_splits + mype, input_splits[tid], peer_global);
  }

  // This barrier ensures that all remote PEs see the updated values
  // !ref vdev-barrier
  nvshmemx_barrier_block(team);
}
```

- **[算起点](#vdev-scan)**：小例子里的 rank2 发给 4 个对端 2、1、1、0 份，前缀和得到起点 0、2、3、4。
- **[告诉对端两个数](#vdev-put)**：「我有 2 份给你，从我的第 0 行开始」。一个线程负责一个对端。
- **[等所有人写完](#vdev-barrier)**：这时每张卡都知道该去哪里、取几份，全程没有经过 CPU。

第二个 kernel 照着这张表**去对端读**，而不是等对端写过来。各张卡从不同的对端开始读，避免都挤到同一张卡上。跨机时最多用 16 个 block，因为瓶颈在网卡，多开只会多占 SM。

代价也是显存：接收 buffer 要按最坏情况开。好处是它是普通的 PyTorch 算子，`torch.compile` 看得见；不好的地方是不做 FP8 转换、不去重、不求和、不经同号卡转发，这些要自己补。

### 7. 几种实现放在一起

| | NCCL proxy | DeepEP V1 normal | DeepEP V1 low-latency | DeepEP V2 | nccl_ep | PyTorch vdev |
|---|---|---|---|---|---|---|
| 谁提交给网卡 | CPU 线程 | GPU | GPU | GPU（GIN） | GPU（GIN） | GPU 发起<br/>底层由 NVSHMEM 决定 |
| 底座 | NCCL | NVSHMEM | NVSHMEM | NCCL | NCCL | NVSHMEM |
| 同机的几份只过一次网卡 | 否 | 是 | 否 | hybrid 是<br/>direct 否 | HT 是<br/>LL 否 | 否 |
| 份数怎样知道 | 先交换，CPU 等 | GPU 交换，CPU 等 | 跟着数据到 | GPU 交换，CPU 可不等 | LL 不用先知道<br/>HT 可选 | GPU 交换 |
| 接收显存 | 刚好 | 刚好，加队列 | 最坏情况 × 专家数 | 最坏情况 | LL 最坏情况 | 最坏情况 |
| 能录进 CUDA Graph | 否 | 否 | 是 | CPU 不等时可以 | LL 可以 | 中间没有 CPU 等待 |
| 转 FP8、求和 | 自己做 | 求和 | 都做 | 求和 | 求和 | 自己做 |
| 适合 | 规模小，不想装别的库 | prefill、训练 | decode | 两者都行，新项目首选 | 不用 PyTorch，或已在 NCCL 生态 | 想用 `torch.compile` 自己拼 |

Table: 几种 MoE 通信实现的对照

从左到右看，变化有两条：发起者从 CPU 换成 GPU，底座从 NVSHMEM 换成 NCCL 自己。

> [!NOTE] GPUDirect RDMA 和 GPU 发起是两件事
> [GPUDirect RDMA](/rdma-and-gpudirect.html#八gpudirect-rdma) 说的是**数据怎样走**：网卡直接读写显存，不经主机内存。上面每一种都用了它，包括 NCCL proxy。
>
> GPU 发起说的是**谁下命令**：由 CPU 还是由 GPU 告诉网卡「去搬」。两件事互相独立，本篇后半讲的都是第二件。

## 七、框架里怎样接：Megatron 与 vLLM

通信库只管把 token 搬过去。框架还要做三件事：搬之前把 token 排好，搬完按专家重排，以及处理 EP 和 TP、DP 叠加的情况。Megatron 和 vLLM 各有一层封装，先看 Megatron。

Megatron 用 `moe_token_dispatcher_type` 选一种 dispatcher：`allgather`、`alltoall`（默认）或 `flex`。

### 1. Megatron allgather：全收下来再挑

最简单的办法是不挑：每张卡把所有 token 都收下来，再选出自己的专家要用的。combine 时，每张卡交出一份完整大小的结果，不归自己算的位置填 0，用 reduce_scatter 加起来并切回各自的一段。

![allgather 与 alltoall 各收多少：小例子里是 24 份对 11 份](/img/in-post/moe-communication-allgather-vs-alltoall.svg)

两者之比是 **n ÷ k**（卡数除以每个 token 选的专家数）：

- **EP=8、选 8 个**：一样多。反正每个 token 几乎要去所有卡。
- **EP=64、选 8 个**：allgather 多收 8 倍。

它的好处是每张卡发多少是固定的，不用交换份数。但 CPU 仍要等一次：挑出来以后要知道每个专家有几个 token，才能开输出 buffer。另一个代价是每张卡都要在全部 token 里挑，显存和计算随卡数增长。**所以它适合卡少，或者每个 token 选的专家占比很高的模型。**

> [!NOTE] 推理时 Megatron 另有一个 allgather
> `transformer_impl='inference_optimized'` 时，Megatron 不用上面三种，而是用 `inference_moe_token_dispatcher_type`，默认 `nvls`：由 NVSwitch 把一份数据[多播](/inference-communication-small-all-reduce-bypassing-nccl.html#四让-nvswitch-帮忙多播和交换机求和)给所有卡。多收的那几倍由交换机复制，不占发送方的链路，所以在一个 NVLink 域内，「全收下来」也可以很快。

### 2. Megatron alltoall：七步，token 的排列怎样变

这就是第三章的 NCCL 路径。库只负责中间搬的那一步，前后的排列都由 Megatron 做：

![alltoall dispatcher 七步里 token 的排列怎样变](/img/in-post/moe-communication-megatron-seven-steps.svg)

| 步 | 方法 | 做什么 |
|---|---|---|
| 1 | `preprocess` | 算两组 splits，定下 CPU 在哪一步等 |
| 2 | `dispatch_preprocess` | permute：按目标 rank 排成连续的段 |
| 3 | `token_dispatch` | EP 组上的 all_to_all，token 和权重各一次 |
| 4 | `dispatch_postprocess` | TP > 1 时先在 TP 组 all_gather，再按专家排序 |
| 5 | `combine_preprocess` | 还原排序；TP > 1 时在 TP 组 reduce_scatter |
| 6 | `token_combine` | EP 组上的 all_to_all，收发对调 |
| 7 | `combine_postprocess` | 放回原来的位置，同一个 token 的结果相加 |

Table: Megatron alltoall dispatcher 的七步

- **两次重排是必须的**：发送要求「去同一张卡的连续」，专家计算要求「同一个专家的连续」，两个顺序不同。DeepEP 的 low-latency kernel 直接写到按专家分好的位置，才省掉了第二次。
- **交换份数用的是 all_gather**：每张卡发出「我给每个专家多少个」，大家都拿到完整的一张表。第 4 步排序时也要用它。
- **共享专家插在中间算**：token 发出去以后、权重发出去以前，先启动共享专家的第一段计算。它不需要通信，正好和 token 的传输[同时进行](/pytorch-communication-stack-processgroupnccl-and-streams.html#六async_optrue-与计算通信重叠)。

> [!NOTE] 不想交换份数：固定容量
> 打开 `moe_pad_expert_input_to_capacity` 后，每个专家收固定个数的 token，多的丢掉，少的补零。份数成了常数，不用交换，CPU 也不用等。代价是丢了 token，还要搬补的零。

### 3. Megatron 的同步点：CPU 在等哪个数

第三章说「CPU 要停下来等一次」。Megatron 会根据配置把这次等待放到尽量晚的位置，让更多 kernel 先提交出去。放在哪里，取决于哪一步最先需要一个 CPU 上的数：

| 什么情况 | 要等的数 | 最晚在哪里等 |
|---|---|---|
| 会丢 token，或为量化补齐过 | 一共要发多少份 | 第 2 步 permute 之前：不知道输出多大 |
| EP > 1 或 TP > 1 | 两组 splits | 第 3 步 all_to_all 之前：PyTorch 要 Python 列表 |
| 每张卡多个专家，且没有用融合版 permute | 每个来源给每个专家多少个 | 第 4 步排序之前 |
| EP = 1 且 TP = 1 | 每个专家多少个 token | 最后交给专家之前 |

Table: Megatron alltoall dispatcher 在哪里等 GPU

- **同时满足几条时，取最早的那一个**，一次把所有要的数都拷过来。
- **不丢 token 时，第一行不用等**：一共发多少份就是 token 数 × $$k$$，是常数。
- **拷贝在单独的 stream 上做**，主 stream 上的计算不停，到了要用的地方才等它。
- **开了 CUDA Graph 时**，拷贝推迟到 all_to_all 之前才开始，这样第 1、2 步可以录进图里。all_to_all 本身仍然录不进去。

### 4. Megatron flex：把 TP 和 EP 合成一个组

专家很大时，一个专家自己也会切到几张卡上（TP）。这时一个 token 要送到专家的每一片。`alltoall` 分两次送，`flex` 一次送完：

![flex 把 TP 和 EP 合成一个组：一次 dispatch 送到专家的两半](/img/in-post/moe-communication-flex-one-group.svg)

`flex` 下面可以换通信库，由 `moe_flex_dispatcher_backend` 决定：

| 后端 | 是什么 | 对应 |
|---|---|---|
| `deepep`（默认） | DeepEP V1 的 normal kernel | [第四章](#四先到同号-gpu再转发deepep-的-normal-kernel) |
| `deepepv2` | DeepEP V2 的 `ElasticBuffer` | [第六章第 2 节](#2-deepep-v2一个接口两种走法) |
| `ncclep` | nccl_ep，经 TransformerEngine 调用 | [第六章第 5 节](#5-nccl_epnccl-团队自己的-ep-库) |
| `hybridep` | 目前唯一支持 NVLink 跨主机（GB200 一类）的 | — |

Table: Megatron flex dispatcher 的四种后端

用 `deepep` 时，SM 数由 `moe_flex_dispatcher_num_sms` 设，不设就是 20；用 `deepepv2` 时不设就按[公式算](#4-v2-怎样算出要用几个-sm)。DeepEP 送到以后按来源排列，按专家重排由 Megatron 接着做。还有一个限制：DeepEP 只接受 fp32 的路由权重，别的类型会先转换并打一条警告。

「CPU 要等一次」在这里也看得到，注释直接写了原因：

```python title="fused_a2a.py：FusedDispatch.forward"
# megatron/core/transformer/moe/fused_a2a.py，FusedDispatch.forward，有删节
# NOTES: the CPU will wait for GPU's signal to arrive, so this is not compatible with CUDA graph
recv_x, recv_token_indices, recv_token_probs, num_recv_tokens_per_expert_list, handle, after_event_overlap = \
    buffer.dispatch(x, topk_idx=token_indices, topk_weights=token_probs, ...)
```

`num_recv_tokens_per_expert_list` 是一个 Python 列表，和第三章的 `output_split_sizes` 一样，必须等 GPU 算完才有。

### 5. Megatron 三种做法对照

| | allgather | alltoall | flex + deepep |
|---|---|---|---|
| 通信 | 在 TP×EP 组上 all_gather、reduce_scatter | EP 组上 all_to_all<br/>TP 组上 all_gather、reduce_scatter | TP×EP 组上一次 dispatch、一次 combine |
| 每张卡收多少 | $$(n-1) \times T$$ 份，和 $$k$$ 无关 | 约 $$T \times k$$ 份 | 同左，但跨机的合并，可用 FP8 |
| 交换份数 | 不用 | 用 all_gather | GPU 之间直接交换 |
| CPU 等 | 1 次，等每个专家的 token 数 | 1 次，等 splits | 1 次，等接收总数 |
| 适合 | 卡少，$$k$$ 接近 $$n$$ | 中等规模，只用 NCCL | 卡多、跨机器 |

Table: Megatron 三种 dispatcher 的对照

三种都要等一次 CPU，所以训练时 MoE 的通信部分都录不进 CUDA Graph。

### 6. vLLM 的 all2all 后端

vLLM 用 `--all2all-backend` 选择实现，一个进程只用一种，启动时定下来。这和 [TP 的 all_reduce](/inference-communication-small-all-reduce-bypassing-nccl.html#五每次调用选哪个后端) 不同，那里是每次调用现选。

| 选项 | 是什么 | 对应 |
|---|---|---|
| `auto`（默认） | 启动时换成下面某一个 | 见下 |
| `allgather_reducescatter` | 全收下来再挑，只用 NCCL | [本章第 1 节](#1-megatron-allgather全收下来再挑) |
| `flashinfer_nvlink_one_sided` | FlashInfer 的 NVLink 直写，单边 | 只在 NVLink 能到的范围内<br/>GB200 一类可以跨主机 |
| `flashinfer_nvlink_two_sided` | 同上，双边 | ^^ |
| `deepep_high_throughput` | DeepEP V1 normal | [第四章](#四先到同号-gpu再转发deepep-的-normal-kernel) |
| `deepep_low_latency` | DeepEP V1 low-latency | [第五章](#五逐份直写deepep-的-low-latency-kernel) |
| `deepep_v2` | DeepEP V2，要求 NCCL ≥ 2.30.4 | [第六章第 2 节](#2-deepep-v2一个接口两种走法) |
| `nixl_ep`、`mooncake_ep` | 基于 NIXL、Mooncake 的 EP kernel | 前者支持运行中增减卡 |
| `moonep` | 只在 NVLink 内，自带动态的热门专家副本 | — |
| `mori` | AMD 平台（ROCm）的 EP 库 | — |
| `alltoall_batched` | 用 `all_to_all_single`，在 Intel GPU 上使用 | [第三章](#三nccl-怎样搬先交换份数再合并发送) |

Table: vLLM 0.35.0 的 all2all 后端

**`auto` 选什么**：

- **选 `flashinfer_nvlink_one_sided`**：开了 EP、没开弹性 EP，机器是 GB200 / GB300 / VR200，或单台 HGX B200 / B300；权重是 BF16 / FP16、NVFP4 或 128×128 分块的 FP8，不带 LoRA。
- **其余一律选 `allgather_reducescatter`**，包括 H100，也包括跨多台 HGX 机器。

> [!WARNING] 多台 H100 上默认值不合适
> `auto` 只保证能用，不会选 DeepEP。EP=64 跨 8 台机器时，allgather 要多收 8 倍数据，而且都过网卡。这种规模要自己指定 DeepEP 的某个后端。

### 7. vLLM 各后端传给通信库的参数

这些参数决定通信用多少资源，每一个都对应前面讲过的一件事：

| 参数 | deepep_high_throughput | deepep_low_latency | deepep_v2 | 为什么 |
|---|---|---|---|---|
| 缓冲大小 | 机器内、跨机各 1 GB<br/>（`VLLM_DEEPEP_BUFFER_SIZE_MB`） | 按最坏情况算：token 上限 × 专家数 | 按 token 上限 × 卡数算 | 前者是[队列](#3-机器内接收方显存里的环形队列)，后两者是[预留的位置](#2-接收位置按最坏情况留好份数跟着数据走) |
| 每个对端几条网卡队列 | `num_sms / 2` = 10 | 每张卡的专家数 | direct 模式最多 9 | 一条 channel 或一个专家[用一条](#5-gpu-自己敲网卡的门铃) |
| 占几个 SM | 20 | 上报 0：传输时不占 | 至少 64；<br/>`VLLM_DEEPEP_V2_PREFER_OVERLAP=1` 时按[公式](#4-v2-怎样算出要用几个-sm)算 | 和计算同时进行时，剩下的给计算 |
| 发送和接收分开 | 否 | 是，返回 hook 和接收函数 | 否 | [发完就退出](#4-发完就退出sm-让给另一个-batch) |
| CPU 等 | 是 | 否 | 否 | [一个等总数](#5-发之前仍要等一次-cpu)，后两个按上限开 |
| CUDA Graph | DP > 1 时自动关掉 | 可以 | 可以 | 同上 |

Table: vLLM 的 DeepEP 后端传给通信库的主要参数

- **双 batch 交错在 vLLM 里叫 DBO**（`enable_dbo`）：给通信留的 SM 取 `VLLM_DBO_COMM_SMS`（默认 20）和表里「占几个 SM」中较小的那个，其余给计算。用 low-latency 时就是 0，计算可以用全部 SM。
- **FP8 dispatch 不用手动开**：模型本身是 FP8 量化、分块大小正好 128 时，V1 的两个后端自动用 FP8 传，少搬一半。源码注释：「We may want to use FP8 dispatch just to reduce data movement」。
- **hidden 有固定的几档**：V1 low-latency 的 kernel 只编译了 2048、2560、3072、4096、5120、6144、7168、8192，其他值向上取到最近一档，多传一点零。
- **V2 默认允许 hybrid**：`VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE=1`，跨机时走同号卡转发。

### 8. vLLM 里 TP、DP 与 EP 叠加

推理时常见的配法是：attention 用 DP 或 TP，MoE 用 EP。vLLM 的 EP 组就是 **DP × TP 的全部卡**。专家怎样分到这些卡上由 `expert_placement_strategy` 决定：`linear`（默认）按编号连续分，`round_robin` 轮流分。

只有 DP 时很自然：每张卡处理自己的请求，到 MoE 层时所有卡一起收发。TP 也大于 1 时，多出一个问题：

![vLLM 里 TP、DP 与 EP 叠加：同一个 DP 里的两张卡先各分一半 token](/img/in-post/moe-communication-vllm-tp-dp-ep.svg)

同一个 DP 里的两张卡拿着相同的 token。如果都发出去，专家会算两遍。所以进 MoE 之前先分工，出来以后再收齐。vLLM 的判断条件是：

```python title="ParallelConfig：use_sequence_parallel_moe"
# vllm/config/parallel.py
@property
def use_sequence_parallel_moe(self) -> bool:
    return (self.all2all_backend in ("allgather_reducescatter", "deepep_high_throughput", "deepep_low_latency",
                                     "deepep_v2", "flashinfer_nvlink_one_sided", "passthrough",
                                     "mori_high_throughput", "mori_low_latency", "mori", "nixl_ep", "mooncake_ep")
            and self.enable_expert_parallel and self.tensor_parallel_size > 1 and self.data_parallel_size > 1)
```

于是一层里有三种通信，各走各的路：

| 通信 | 在哪个组 | 多大 | 谁来做 |
|---|---|---|---|
| attention 的 all_reduce | TP 组，一台机器内 | 几十到几百 KB，要求和 | [custom all-reduce 等后端](/inference-communication-small-all-reduce-bypassing-nccl.html#五每次调用选哪个后端) |
| dispatch、combine | EP 组，可以跨机器 | 几 MB 到几百 MB，要重排 | all2all 后端 |
| MoE 之后收齐 | TP 组 | 每张卡一半的 token | all_gather |

Table: vLLM 一个 MoE 层里的三种通信

**各 DP 的 token 数不一样**时，不同后端处理方式也不同：

- `allgather_reducescatter` 和 `deepep_high_throughput` 按实际个数收。
- `deepep_low_latency` 按上限留位置，所以上限要取所有 DP 里最大的。一个 DP 突然来了长请求，会让所有卡都多占显存。

### 9. 热门专家放副本（EPLB）对通信的影响

有些专家天生更受欢迎，持有它的卡收得最多，所有卡都等它。通信库改变不了这件事，要靠框架把热门专家多放几份。vLLM 用 `enable_eplb` 打开，每隔一段时间（默认 3000 步）按最近 1000 步的统计重排：

![给热门专家放副本以后，各卡收到的份数从 2.1 倍降到 1.1 倍](/img/in-post/moe-communication-eplb-replicas.svg)

图里是按 vLLM 默认策略算出来的：先把多出的 4 个位置依次给「每份负载最高」的专家，这里 4 次都是 e7；再从大到小，每次放到当前负载最轻的卡上。

对通信有三个影响：

- **目标卡变均匀**：最忙的卡从平均的 2.1 倍降到 1.1 倍，整层的通信和计算时间跟着降。
- **发之前多一次查表**：router 给出的是专家编号，要换成「第几个副本」。vLLM 按 token 的序号散列，同一个专家的 token 均匀分到各副本。
- **重排时要在卡之间搬权重**，默认在后台做。

多台机器时，策略会尽量把一组专家放在同一台机器上，副本也在机器内复制，这样[同机合并](#2-有多少要过网卡)才能继续省网卡。

怎样挑重排的时机、怎样平滑统计，属于推理引擎的调度，不在本系列展开。

## 八、测一测与排障

先判断一件事：**是负载不均，还是链路慢？** 两者在 profiler 里都表现为「通信时间长」，处理方法完全不同。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：MoE 通信变慢时的判断顺序：先和理论值比，再看各卡收到的份数是否均匀，最后查实现和链路
flowchart TB
    A{"实测和理论值差多少？<br/>（第九章的脚本）"}
    B["<b>接近理论值</b><br/>• 字节本来就这么多<br/>• 减少过网卡的份数，或用 FP8"]
    C{"各卡收到的份数均匀吗？"}
    D["<b>不均匀：专家热点</b><br/>• 训练看 aux loss<br/>• 推理开 EPLB"]
    E["<b>均匀但某张卡慢</b><br/>查它的网卡、拓扑、QP 状态"]
    F["<b>都慢</b><br/>查走了哪种实现、是否由 GPU 发起"]
    A -- "差不多" --> B
    A -- "慢几倍" --> C
    C -- "不均匀" --> D
    C -- "均匀，只有一张卡慢" --> E
    C -- "均匀，所有卡都慢" --> F
```

### 1. 专家热点怎样变成通信时间

一次 all_to_all 什么时候结束，由收得最多的那张卡决定。假设某一步的份数是这样：

| `C[i][j]` | rank0 收 | rank1 收 | rank2 收 | rank3 收 | 行和（发出） |
|---|---|---|---|---|---|
| rank0 发 | 120 | 90 | 40 | 262 | 512 |
| rank1 发 | 110 | 85 | 45 | 272 | 512 |
| rank2 发 | 115 | 95 | 35 | 267 | 512 |
| rank3 发 | 105 | 90 | 50 | 267 | 512 |
| 列和（收到） | 450 | 360 | 170 | **1068** | |

Table: dispatch 的通信矩阵：`C[i][j]` = rank i 发给 rank j 的 token 拷贝数（EP=4 示意，T=64、k=8，每 rank 发出 512 份；rank3 持有一个热门专家）

平均每张卡收 512 份，rank3 收了 1068 份，是 2.1 倍。它收得久、算得久，combine 时发回去也久，其他三张卡都在等。

在 profiler 里的样子是：dispatch 的时长忽长忽短，各卡不一致，combine 之前有一段空等。要确认是热点，有几个现成的数：

- **每张卡收多少**：DeepEP V1 的 `get_dispatch_layout` 返回发给每张卡、每个专家的份数。把各卡的加起来，最大值 ÷ 平均值就是「最忙的卡慢多少」。
- **每个专家累计收多少**：DeepEP 的 `cumulative_local_expert_recv_stats`，V1、V2 都有，一直累加，适合在线监控。
- **等每个来源花了多久**：V1 low-latency 的 `dispatch_wait_recv_cost_stats` 和 `combine_wait_recv_cost_stats`，是一张「我等了谁多久」的表。**哪一列一直偏大，慢的就是那张卡**，不管它是热点、网卡降速，还是自己也在等别人。
- **框架的统计**：vLLM 打开 EPLB 的 `log_balancedness` 会定期打印均衡度；Megatron 的 `track_moe_metrics` 记录 aux loss。

### 2. prefill 或训练慢

1. **算理论值**：用 `moe_a2a_model.py`，和 profiler 里 dispatch 加 combine 的时间比。
2. **看用了哪种实现**：
   - `allgather` 在卡多时要多收 n ÷ k 倍。
   - `alltoall` 每层多一次份数交换和 CPU 等待。
   - 设了 `flex`，确认 DeepEP 真的装上了，没有退回别的实现。
3. **看网卡有没有跑满**：[`nvidia-smi topo -mp`](/hardware-interconnect-pcie-nvlink-and-topology.html#六读拓扑两个设备之间走哪条路) 确认每张 GPU 有自己的近网卡；[`ib_write_bw --use_cuda`](/rdma-and-gpudirect.html#十测一测与排障诊断工具) 测出上限。400 Gb/s 网卡上，DeepEP 官方能跑到 43～58 GB/s。
4. **看 SM 够不够**：V1 太小时链路跑不满。V2 设 `EP_BUFFER_DEBUG=1` 会打印它算出的 SM 数和依据。
5. **看网络**：[adaptive routing](#4-跨机五种-warp-接力) 的设置；用 `NVSHMEM_IB_SL` 把几类流量分开；RoCE 查 [PFC 和 ECN](/rdma-and-gpudirect.html#七链路层与多路径infinibandroce-v2多-qp-与-mrc)。

### 3. decode 慢

1. **看用了哪个后端**：vLLM 的 `auto` 不会选 DeepEP。跨机而又没指定的话，走的是 allgather。
2. **看是不是真的由 GPU 发起**：
   - V1：需要驱动参数 `PeerMappingOverride` 或 gdrdrv 模块。
   - V2：GIN 不可用时 vLLM 会直接报错 `DeepEPv2 requires NCCL GIN`。
3. **先对准期望值**：EP=64、128 个 token 时，单是字节就要 132 µs（dispatch）和 257 µs（combine），不要期待几十微秒。
4. **和官方数字差一倍以上时**：
   - 队列数是否等于每张卡的专家数。
   - 同机的对端是否走了 NVLink（`allow_nvlink_for_low_latency_mode`）。
   - hook 是否一拿到就调用了，那样等于没有重叠。
5. **看是否退出了 CUDA Graph**：这一层里有没有 `.item()`、`.tolist()` 这类让 CPU 等的操作。

### 4. 卡住或超时

| 现象 | 先查什么 |
|---|---|
| `all_to_all_single` 卡住 | 两边的 split 对不上<br/>[Flight Recorder](/communication-debugging-finding-the-missing-rank-with-flight-recorder.html#五flight-recorder按序号对齐各-rank-的记录) 能指出卡在哪一次，但只记总形状，看不到每个对端的 split，要在调用前打印出来对照 |
| `DeepEP error: CPU recv timeout` | 有一张卡没有进入 dispatch，或者它写份数时网卡出了问题 |
| low-latency 接收一直等不到计数 | 一份都没有也会发 −1，所以不会是「没有数据」<br/>只可能是对端没执行发送，或 RDMA 没完成：查对端卡在哪、网卡计数器和 QP 状态 |
| low-latency 结果是错的 | 同时持有了三次以上的结果，[被覆盖了](#2-接收位置按最坏情况留好份数跟着数据走) |
| V2 打印 `Gin barrier timeout` | 信息里有本卡编号和等的是谁的信号，去查那张卡 |
| 网卡资源不够，NVSHMEM 初始化失败 | GPU 直接操作的每条队列都要占一个门铃页。[KV 传输](/inference-communication-kv-cache-transfer-across-machines.html#七传输库怎样选路)和 MoE 在同一台机器上时会互相挤，减少一边的线程或队列数 |

Table: MoE 通信卡住或出错时先查什么

### 5. 配置速查

<details markdown="1"><summary>DeepEP V1、V2、vLLM、Megatron、NCCL 的配置项</summary>

| 配置 | 位置 | 含义与影响 |
|---|---|---|
| `Buffer.num_sms` / `set_num_sms` | `deep_ep/buffer.py`<br/>Megatron `moe_flex_dispatcher_num_sms`（不设时 20）<br/>vLLM `DeepEPAll2AllManagerBase.num_sms`（20） | normal kernel 用的 SM 数，必须偶数<br/>每 2 个 SM 一个 channel<br/>太少跑不满链路，太多抢计算<br/>LL kernel 不受它控制 |
| `Config`（`get_dispatch_config` / `get_combine_config`） | `deep_ep/buffer.py` | 按 rank 数查表的 chunk / 队列深度；rank 数不在表里直接 assert<br/>README 建议在自己集群上跑 tests 调优 |
| `num_nvl_bytes` / `num_rdma_bytes` | `Buffer.__init__`<br/>vLLM `VLLM_DEEPEP_BUFFER_SIZE_MB`（默认 1024） | 两块对称 buffer 的大小<br/>normal 按 `get_*_buffer_size_hint` 算<br/>LL 按 `get_low_latency_rdma_size_hint` 算（与 max tokens、专家数成正比） |
| `num_qps_per_rank` | `Buffer.__init__` → `NVSHMEM_IBGDA_NUM_RC_PER_PE` | normal = channel 数（`num_sms / 2`）；LL = 本地专家数 |
| `num_max_dispatch_tokens_per_rank` | `low_latency_dispatch`<br/>vLLM `moe.max_num_tokens`<br/>README 建议 < 256 | LL 接收 buffer 的每来源 rank 槽位数；越大显存越多 |
| `allow_nvlink_for_low_latency_mode` | `Buffer.__init__` → `NVSHMEM_DISABLE_P2P` | LL 模式下节点内对端走 NVLink 直写；文档提醒它"与 hook 式重叠有些不兼容"，且 PCIe 连接会有内存序问题 |
| `use_fp8` / `round_scale` / `use_ue8m0` | `low_latency_dispatch` | FP8 dispatch 与 scale 格式；vLLM 按量化配置自动决定 |
| `expert_alignment` / `num_worst_tokens` | `Buffer.dispatch`（normal） | 每专家 token 数对齐；给出上限可免 CPU 同步（仅节点内） |

Table: DeepEP 的配置项

| 配置 | 在哪 | 说明 |
|---|---|---|
| `allow_hybrid_mode` | V2 `ElasticBuffer`<br/>vLLM `VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE` | 跨机时是否先到同号卡再转发，默认开 |
| `prefer_overlap_with_compute` | V2 `ElasticBuffer`<br/>vLLM `VLLM_DEEPEP_V2_PREFER_OVERLAP`（默认 0） | 为真时按公式用最少的 SM；为假时至少 64 个 |
| `num_sms`、`num_qps` | V2 `dispatch` / `combine` | 0 表示按公式算 |
| `do_cpu_sync` | V2 `dispatch` | 是否让 CPU 等份数 |
| `EP_BUFFER_DEBUG=1` | V2 环境变量 | 打印 NCCL 版本、队列数、SM 估算的依据 |
| `EP_OVERRIDE_RDMA_SL` | V2 环境变量 | 指定 RDMA 的虚通道，和其他流量隔开 |
| `EP_DISABLE_GIN=1` | V2 环境变量 | 关掉 GIN |

Table: DeepEP V2 的配置项

- **NVSHMEM**（V1 用，由 DeepEP 自己设置）
  - `NVSHMEM_IB_ENABLE_IBGDA=1`：让 GPU 发起 RDMA，必须。
  - `NVSHMEM_IBGDA_NUM_RC_PER_PE`：每个对端几条队列，等于 `num_qps_per_rank`。
  - `NVSHMEM_QP_DEPTH`：默认 1024，要大于同时在传的请求数，kernel 里因此省掉了「队列满没满」的检查。
  - `NVSHMEM_DISABLE_P2P`：同机的对端是否走 NVLink。
  - `NVSHMEM_MAX_TEAMS=7`、`NVSHMEM_DISABLE_NVLS=1`、`NVSHMEM_CUMEM_GRANULARITY=2^29`、`NVSHMEM_DISABLE_MNNVL=1`。
  - `NVSHMEM_IB_SL`：用不同的虚通道隔离流量，由用户设置。
- **DeepEP V1 编译**
  - `NVSHMEM_DIR`：不设就没有跨机和 low-latency 功能。
  - `DISABLE_SM90_FEATURES`、`TORCH_CUDA_ARCH_LIST`、`DISABLE_AGGRESSIVE_PTX_INSTRS`：最后一个用于非 Hopper 平台出错时关掉激进的指令。
- **NVIDIA 驱动**：`NVreg_EnableStreamMemOPs=1 NVreg_RegistryDwords="PeerMappingOverride=1;"`，或装 GDRCopy。
- **vLLM**：`--all2all-backend`、`VLLM_DEEPEP_BUFFER_SIZE_MB`、`VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE`、`VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL`。
- **Megatron**：`--moe-token-dispatcher-type`、`--moe-flex-dispatcher-backend`、`--moe-flex-dispatcher-num-sms`、`--moe-router-dtype fp32`。
- **NCCL**：`NCCL_GIN_ENABLE`、`NCCL_GIN_TYPE`；走 `all_to_all_single` 时还有 `NCCL_P2P_NET_CHUNKSIZE`（默认 128 KB）、`NCCL_P2P_LL_THRESHOLD`（默认 16 KB），以及[《通信调优与排障（上）》](/communication-tuning-finding-the-slow-layer-with-nccl-tests.html#六参数改哪一个)里的通用参数。

</details>

## 九、本文小结

### 1. 回到开头的问题

- **要搬多少**：每个 token 约 170～230 KB，8 台机器时 7/8 要过网卡。一层 MoE，prefill 几毫秒，decode 约 0.5 毫秒，大部分是网卡搬字节的时间。
- **NCCL 缺什么**：份数要先问一圈，CPU 要等一次，所以录不进 CUDA Graph；跨机的发送都由一个 CPU 线程提交。
- **prefill 怎样少过网卡**：去同一台机器的几份只发一份，先到同号的卡，再经 NVLink 分发。7 份降到 4.6 份，限制路由后约 3 份。
- **decode 怎样发完一千多条**：接收位置提前留好，每个 warp 自己把请求写进网卡队列、敲门铃，几百个一起发。
- **现在用哪种**：思路就是上面两种，新版把它们合成一个接口，底座换成 NCCL 的 GIN。

### 2. 怎样选

| 场景 | 建议 | 原因 |
|---|---|---|
| 单机 8 卡，每个 token 选 8 个左右 | allgather 即可 | 收的数据不比 all_to_all 多，不用装别的库 |
| 单台 B200 / B300，或 GB200 一类机柜内 | vLLM 用默认的 `auto` | NVLink 直达，FlashInfer 的 one-sided 更快 |
| 多台机器，训练或 prefill | DeepEP V2 的 hybrid，或 V1 normal | 网卡是瓶颈，先少过网卡 |
| 多台机器，decode | `deepep_low_latency` 或 `deepep_v2` | 前者传输时不占 SM，可以双 batch 交错；后者要占 SM，但接收位置按卡数留，不按专家数 |
| 网卡不支持 GPU 直接操作 | NCCL 的 all_to_all，或 GIN 的 proxy 后端 | 能用，但发起仍靠 CPU |
| 新写一个通信 kernel | 建在 NCCL 设备端 API 上 | 不用自己维护网卡队列的代码 |

Table: MoE 通信按场景怎样选

### 3. 算账工具：moe_a2a_model.py

把第二章的公式写成脚本：输入模型形状、卡数和带宽，输出每个方向的字节、网卡和 NVLink 各自的时间，并和 DeepEP 的官方数字对照。不需要 GPU。

输出（β 和 α 都是假设的输入，不是实测）：

```text title="moe_a2a_model.py 默认参数下的输出"
$ python3 moe_a2a_model.py
hidden=7168 topk=8 groups=- dispatch=7392 B/copy combine=14336 B/copy beta_nvl=150.0 GB/s beta_nic=50.0 GB/s

[prefill/normal] 4096 tokens/rank -> 32768 token-copies/rank per direction, node-dedup=on
  EP nodes  NICcp  disp MB  NIC MB   NIC us   NVL us  dispatch   combine    layer  nccl+cnt  readme d/c alpha_eff
   8     1   0.00    242.2     0.0      0.0   1614.8    1619.8    3136.7   4756.6    4826.6           -         -
  16     2   1.00    242.2    30.2    603.2   1614.8    1634.8    3151.7   4786.6    4886.6           -         -
  64     8   4.59    242.2   139.1   2782.4   1614.8    2802.4    5416.1   8218.4    8318.4           -         -

[decode/low-latency] 128 tokens/rank -> 1024 token-copies/rank per direction, node-dedup=off
  EP nodes  NICcp  disp MB  NIC MB   NIC us   NVL us  dispatch   combine    layer  nccl+cnt  readme d/c alpha_eff
   8     1   0.00      7.6     0.0      0.0     50.5      55.5     102.9    158.3     228.3      77/114     27/16
  16     2   4.00      7.6     3.8     75.7     50.5      95.7     166.8    262.5     362.5     118/195     42/48
  64     8   7.00      7.6     6.6    132.5     50.5     152.5     276.9    429.4     529.4     173/314     41/57

$ python3 moe_a2a_model.py --ep 64 --groups 4          # DeepSeek-V3 的 4 节点 group-limited routing
[prefill/normal] ...
  64     8   3.15    242.2    95.4   1907.3   1614.8    1927.3    3718.9   5646.2    5746.2           -         -

$ python3 moe_a2a_model.py --ep 64 --no-dedup-prefill   # 平坦 all_to_all（NCCL 路径）的 prefill
[prefill/normal] ...
  64     8   7.00    242.2   211.9   4238.9   1614.8    4258.9    8240.8  12499.7   12599.7           -         -
```

- **EP=16 时瓶颈在 NVLink**：只有一台远端机器，合并后每个 token 只过一次网卡，网卡反而比 NVLink 快。所以机器内的那一段也不是免费的。
- **EP=64 时换成网卡**：同机合并让一层少 4.3 ms（12.5 → 8.2）。
- **`nccl+cnt` 一列**：NCCL 路径多付的份数交换和 CPU 等待，约 100 µs，还没有算 proxy 逐条提交的时间。
- **`alpha_eff` 一列**：官方延迟减去搬字节的时间，就是[第五章第 6 节](#6-省掉了哪些等待哪些省不掉)那张表。它和输入的 α 不是一个量，里面还有 kernel 启动和接收端的等待。

<details markdown="1"><summary>moe_a2a_model.py 完整代码</summary>

```python title="comm-probe/moe_a2a_model.py"
#!/usr/bin/env python3
"""comm-probe / moe_a2a_model.py -- alpha-beta model for one MoE layer's dispatch + combine.

Per rank, uniform routing:
  copies_out      = T * k                    (token-copies leaving the rank, one per selected expert)
  bytes_dispatch  = copies * (H * b_d + scales)     bytes_combine = copies * H * b_c
  flat a2a (NCCL, DeepEP low-latency): NIC copies = k * (1 - 1/nodes)
  node-dedup (DeepEP normal kernel: one RDMA copy per destination node, NVLink forward inside):
                                       NIC copies = E[distinct remote nodes] = G*(1-(1-1/G)^k)*(1-1/nodes),
                                       G = nodes, or --groups for group-limited routing
  T_one_way = alpha_step + max(NIC bytes / beta_nic, NVLink bytes / beta_nvl)   (links run in parallel)
  NCCL path adds a count-exchange collective + a D2H sync before each data all_to_all.
All numbers are theoretical lower bounds / typical orders of magnitude, not measurements.
"""
import argparse

# DeepEP v1.2.1 README, low-latency kernels, H800 + CX7 400 Gb/s, 128 tokens, hidden 7168, top-8,
# FP8 dispatch / BF16 combine. Official numbers, quoted only to back out alpha_eff.
DEEPEP_README_LL_US = {8: (77, 114), 16: (118, 195), 32: (155, 273), 64: (173, 314)}

def nic_copies(k, nodes, dedup, groups):
    if nodes == 1:
        return 0.0
    if not dedup:
        return k * (1.0 - 1.0 / nodes)
    G = min(groups or nodes, nodes)
    return G * (1.0 - (1.0 - 1.0 / G) ** k) * (1.0 - 1.0 / nodes)

def one_way(T, k, per_copy, ep, ppn, beta_nvl, beta_nic, alpha, dedup, groups):
    nodes = max(ep // ppn, 1)
    nvl_bytes = T * k * per_copy                       # every copy crosses NVLink at least once (forwarding or direct)
    nic_bytes = T * nic_copies(k, nodes, dedup, groups) * per_copy
    t_nic, t_nvl = nic_bytes / beta_nic, nvl_bytes / beta_nvl
    return alpha + max(t_nic, t_nvl), nic_bytes, t_nic, t_nvl

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ep", type=int, nargs="+", default=[8, 16, 64])
    p.add_argument("--ppn", type=int, default=8, help="ranks per node (NVLink domain)")
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--groups", type=int, default=None, help="group-limited routing: max nodes per token")
    p.add_argument("--prefill-tokens", type=int, default=4096)
    p.add_argument("--decode-tokens", type=int, default=128)
    p.add_argument("--dispatch-bytes", type=float, default=1.0, help="bytes/elem for dispatch (1 = FP8)")
    p.add_argument("--combine-bytes", type=float, default=2.0, help="bytes/elem for combine (2 = BF16)")
    p.add_argument("--beta-nvl", type=float, default=150.0, help="per-GPU NVLink egress actually usable, GB/s")
    p.add_argument("--beta-nic", type=float, default=50.0, help="per-GPU NIC unidirectional, GB/s (NDR 400G)")
    p.add_argument("--alpha-intra", type=float, default=5.0, help="one a2a step inside a node, us")
    p.add_argument("--alpha-inter", type=float, default=20.0, help="one a2a step across nodes, us")
    p.add_argument("--alpha-sync", type=float, default=30.0,
                   help="NCCL path: count-exchange collective + D2H/host sync before the data a2a, us")
    p.add_argument("--no-dedup-prefill", action="store_true", help="model prefill as flat a2a instead of DeepEP normal")
    a = p.parse_args()

    scales = a.hidden // 128 * 4 if a.dispatch_bytes < 2 else 0     # DeepEP: one fp32 scale per 128 channels
    per_copy_d = a.hidden * a.dispatch_bytes + scales
    per_copy_c = a.hidden * a.combine_bytes
    beta_nvl, beta_nic = a.beta_nvl * 1e9, a.beta_nic * 1e9
    print(f"hidden={a.hidden} topk={a.topk} groups={a.groups or '-'} dispatch={per_copy_d:.0f} B/copy "
          f"combine={per_copy_c:.0f} B/copy beta_nvl={a.beta_nvl} GB/s beta_nic={a.beta_nic} GB/s")

    phases = (("prefill/normal", a.prefill_tokens, not a.no_dedup_prefill), ("decode/low-latency", a.decode_tokens, False))
    for name, T, dedup in phases:
        print(f"\n[{name}] {T} tokens/rank -> {T * a.topk} token-copies/rank per direction, "
              f"node-dedup={'on' if dedup else 'off'}")
        print(f"{'EP':>4} {'nodes':>5} {'NICcp':>6} {'disp MB':>8} {'NIC MB':>7} {'NIC us':>8} {'NVL us':>8} "
              f"{'dispatch':>9} {'combine':>9} {'layer':>8} {'nccl+cnt':>9} {'readme d/c':>11} {'alpha_eff':>9}")
        for ep in a.ep:
            nodes = max(ep // a.ppn, 1)
            alpha = (a.alpha_inter if nodes > 1 else a.alpha_intra) * 1e-6
            td, nicb, tnic, tnvl = one_way(T, a.topk, per_copy_d, ep, a.ppn, beta_nvl, beta_nic, alpha, dedup, a.groups)
            tc, _, _, _ = one_way(T, a.topk, per_copy_c, ep, a.ppn, beta_nvl, beta_nic, alpha, dedup, a.groups)
            layer = td + tc
            nccl = layer + 2 * (alpha + a.alpha_sync * 1e-6)
            readme, aeff = "-", "-"
            if (name.startswith("decode") and ep in DEEPEP_README_LL_US and a.hidden == 7168 and a.topk == 8
                    and a.dispatch_bytes == 1.0 and a.combine_bytes == 2.0 and T == 128 and a.ppn == 8):
                rd, rc = DEEPEP_README_LL_US[ep]
                readme = f"{rd}/{rc}"
                # README latency minus the pure byte term = everything the model lumps into alpha
                aeff = f"{rd - (td - alpha) * 1e6:.0f}/{rc - (tc - alpha) * 1e6:.0f}"
            print(f"{ep:>4} {nodes:>5} {nic_copies(a.topk, nodes, dedup, a.groups):>6.2f} "
                  f"{T * a.topk * per_copy_d / 1e6:>8.1f} {nicb / 1e6:>7.1f} {tnic * 1e6:>8.1f} {tnvl * 1e6:>8.1f} "
                  f"{td * 1e6:>9.1f} {tc * 1e6:>9.1f} {layer * 1e6:>8.1f} {nccl * 1e6:>9.1f} {readme:>11} {aeff:>9}")
    print("\nunits: us. NICcp = RDMA copies per token; 'layer' = dispatch + combine, each = alpha + max(NIC, NVLink) "
          "byte term; 'nccl+cnt' adds a count exchange + host sync per direction; 'alpha_eff' = README latency - byte term.")

if __name__ == "__main__":
    main()
```

</details>

### 4. 测一测：a2a_bench.py

用 `torch.distributed.all_to_all_single` 模拟 dispatch，对每个 token 数测三种情况：

- **`equal`**：每个对端份数相同，直接走 `ncclAlltoAll`。
- **`v_only`**：份数不同，但已经知道。
- **`v_2step`**：先交换份数、CPU 等、再发数据，这是框架真正要付的。

怎样看结果：

- `equal` 和 `v_only` 在字节相同时应该接近，因为内部都是 send / recv。
- **`v_2step` 减 `v_only` 就是交换份数加 CPU 等待的代价**，可以填进上一节脚本的 `--alpha-sync`。
- 加 `--skew 0.3` 把一部分 token 多发给 rank 0，所有列都会变慢，虽然只有 rank 0 收得多。
- 单机测不出网卡的瓶颈，至少要两台。

<details markdown="1"><summary>a2a_bench.py 完整代码</summary>

```python title="comm-probe/a2a_bench.py"
#!/usr/bin/env python3
"""comm-probe / a2a_bench.py -- torch.distributed.all_to_all_single as a MoE dispatch stand-in.

torchrun --nproc_per_node 8 a2a_bench.py --tokens 128 4096 --hidden 7168 --topk 8
Measures, per (tokens, hidden, topk):
  equal      : fixed split, one all_to_all_single            (ncclAlltoAll since NCCL 2.28, else send/recv group)
  v_only     : variable split, splits known                  (data all_to_all only; PyTorch expands to send/recv)
  v_2step    : counts all_to_all + D2H sync + data all_to_all (what a framework must do every layer)
Compare with moe_a2a_model.py (theory) and nccl-tests alltoall_perf (fixed split).
"""
import argparse, os, torch, torch.distributed as dist

def bench(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(); dist.barrier()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000 / iters                      # us / call

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="+", default=[128, 4096])
    ap.add_argument("--hidden", type=int, default=7168)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp8"])
    ap.add_argument("--skew", type=float, default=0.0,
                    help="route this extra fraction of copies to rank 0 (hot expert); 0 = uniform")
    a = ap.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float8_e4m3fn
    esize = torch.tensor([], dtype=dtype).element_size()
    if rank == 0:
        print(f"world={world} hidden={a.hidden} topk={a.topk} dtype={a.dtype} skew={a.skew}")
        print(f"{'tokens':>6} {'MB/rank':>8} {'equal_us':>9} {'v_only_us':>10} {'v_2step_us':>11} {'algbw GB/s':>11}")
    for T in a.tokens:
        copies = T * a.topk                                       # token-copies leaving this rank
        base = copies // world
        counts = torch.full((world,), base, dtype=torch.int64, device="cuda")
        counts[0] += int(copies * a.skew)                          # hot expert on rank 0
        counts[-1] = max(0, counts[-1] - int(copies * a.skew))
        in_splits = counts.tolist()
        x = torch.empty(sum(in_splits), a.hidden, dtype=dtype, device="cuda")
        # equal split: pad so every rank sends the same amount
        xe = torch.empty(world * base, a.hidden, dtype=dtype, device="cuda")
        ye = torch.empty_like(xe)
        def equal():
            dist.all_to_all_single(ye, xe)
        # variable split with splits already known on the host
        out_counts = torch.empty_like(counts)
        dist.all_to_all_single(out_counts, counts)               # exchange counts once
        out_splits = out_counts.tolist()
        y = torch.empty(sum(out_splits), a.hidden, dtype=dtype, device="cuda")
        def v_only():
            dist.all_to_all_single(y, x, output_split_sizes=out_splits, input_split_sizes=in_splits)
        # the full two-step path a framework pays each layer
        def v_2step():
            oc = torch.empty_like(counts)
            dist.all_to_all_single(oc, counts)                  # step 1: counts (fixed split)
            os_ = oc.tolist()                                    # D2H + host sync
            yy = torch.empty(sum(os_), a.hidden, dtype=dtype, device="cuda")
            dist.all_to_all_single(yy, x, output_split_sizes=os_, input_split_sizes=in_splits)
        te, tv, t2 = bench(equal), bench(v_only), bench(v_2step)
        mb = sum(in_splits) * a.hidden * esize / 1e6
        if rank == 0:
            print(f"{T:>6} {mb:>8.1f} {te:>9.1f} {tv:>10.1f} {t2:>11.1f} {mb * 1e6 / (tv * 1e-6) / 1e9:>11.1f}")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
```

</details>

要和 DeepEP 比，直接跑它自带的 `tests/test_low_latency.py`、`test_internode.py`。

### 5. 源码与工具位置

<details markdown="1"><summary>按内容查源码</summary>

| 内容 | 位置 |
|---|---|
| NCCL all_to_all | NCCL 2.32.3 `src/nccl.h.in`：`ncclAlltoAll`<br/>`src/collectives.cc`：`ncclAlltoAll`<br/>`src/enqueue/enqueue.cc`：`taskAppend`（展开为 `p2pTaskAppend`）、`scheduleP2pTasksToPlan`、`NCCL_P2P_LL_THRESHOLD`<br/>`src/init.cc`：`ncclP2pSchedule`、`NCCL_P2P_NET_CHUNKSIZE`<br/>`src/ce_coll.cc`：`ncclCeImplemented`、`ncclLaunchCeColl`<br/>`src/device/sendrecv.h` |
| NCCL GIN | `src/include/nccl_device/`：`gin.h`、`ll_a2a.h`、`net_device.h`（`NCCL_NET_DEVICE_GIN_PROXY` / `GIN_GDAKI`）、`README.md`<br/>`src/dev_runtime.cc`：`ncclDevCommCreate`<br/>`src/gin/gin_host.cc`：`NCCL_GIN_ENABLE`<br/>`src/gin/gin_host_proxy.cc`<br/>`src/transport/net_ib/gin.cc`：`NCCL_GIN_TYPE`<br/>`src/transport/net_ib/gdaki/gin_host_gdaki.cc`<br/>`contrib/nccl_ep` |
| nccl-tests | `src/alltoall.cu`：`AlltoAllGetBw`（busbw 系数 $$(n-1)/n$$），有 `ncclAlltoAll` 时用它，否则 send/recv group |
| PyTorch all_to_all | `torch/distributed/distributed_c10d.py`：`all_to_all_single`、`all_to_all`<br/>`torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCLBackend.cpp`：`alltoall_base`、`alltoall`<br/>`torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.cpp`：`allToAllSingleImpl`、`all_to_all_v_single`、`all_to_all` |
| PyTorch 对称内存 a2a | `torch/csrc/distributed/c10d/symm_mem/nvshmem_extension.cu`：`all_to_all_vdev`、`all_to_all_vdev_2d`、`all_to_all_vdev_2d_offset`、`exchangeSplitAndOffset`、`allToAllV`、`get_a2a_nblocks`<br/>`SymmetricMemory.cpp`（schema）<br/>`NVSHMEMSymmetricMemory.cpp`<br/>`torch/distributed/_symmetric_memory/__init__.py`：`set_backend`、Meta 实现<br/>`test/distributed/test_nvshmem.py`：`test_all_to_all_vdev` |
| Megatron dispatcher | `megatron/core/transformer/moe/token_dispatcher.py`：`MoETokenDispatcher`、`MoEAllGatherTokenDispatcher`、`MoEAlltoAllTokenDispatcher`（`preprocess`、`cuda_sync_point`、`_maybe_dtoh_and_synchronize`）、`MoEFlexTokenDispatcher`（`_initialize_metadata`）、`_DeepepManager`、`_DeepepV2Manager`、`_HybridEPManager`、`_NCCLEPManager`<br/>`moe_layer.py`（按 `moe_token_dispatcher_type` 选择）<br/>`transformer_config.py`：`moe_token_dispatcher_type`、`moe_flex_dispatcher_backend`、`moe_flex_dispatcher_num_sms` |
| Megatron DeepEP 封装 | `megatron/core/transformer/moe/fused_a2a.py`：`get_buffer`、`get_hidden_bytes`、`FusedDispatch`、`FusedCombine`、`set_deepep_num_sms`、`HybridEPDispatch`<br/>`moe_utils.py`：`permute`、`unpermute`、`sort_chunks_by_idxs`、`get_capacity`、`pad_routing_map`、`track_moe_metrics`<br/>`megatron/core/tensor_parallel/mappings.py`：`_AllToAll`、`all_to_all` |
| DeepEP Python | `deep_ep/buffer.py`：`Buffer.__init__`（NVSHMEM 环境变量）、`set_num_sms`、`get_dispatch_config` / `get_combine_config`、`get_low_latency_rdma_size_hint`、`get_dispatch_layout`、`dispatch`、`combine`、`internode_dispatch` / `internode_combine`、`low_latency_dispatch`、`low_latency_combine`、`clean_low_latency_buffer`、`get_next_low_latency_combine_buffer`、`get_comm_stream`；`deep_ep/utils.py`：`check_nvlink_connections`、`EventOverlap` |
| DeepEP host | `csrc/deep_ep.cpp`：`Buffer::Buffer`（`cudaMalloc` + `cudaIpcGetMemHandle`、pinned 计数器）、`Buffer::sync`（`cudaIpcOpenMemHandle`、`internode::init` / `alloc`）、`intranode_dispatch` / `internode_dispatch`（CPU 等 `moe_recv_counter`，`NUM_CPU_TIMEOUT_SECS`）、`low_latency_dispatch` / `low_latency_combine`（`phases`、`recv_hook`）；`csrc/config.hpp`：`Config`、`get_nvl_buffer_size_hint` / `get_rdma_buffer_size_hint`、`LowLatencyBuffer`、`LowLatencyLayout`、`get_low_latency_rdma_size_hint` |
| DeepEP kernel | `csrc/kernels/configs.cuh`：`NUM_MAX_NVL_PEERS`、`NUM_MAX_RDMA_PEERS`、`LOW_LATENCY_SEND_PHASE` / `RECV_PHASE`<br/>`layout.cu`：`get_dispatch_layout`<br/>`intranode.cu`：`notify_dispatch`、`dispatch`、`combine`、`barrier_block`<br/>`internode.cu`：`dispatch`（`WarpRole::kRDMASender` / `kRDMASenderCoordinator` / `kRDMAAndNVLForwarder` / `kForwarderCoordinator` / `kNVLReceivers`）、`combine`（`kNVLSender` / `kNVLAndRDMAForwarder` / `kRDMAReceiver` / `kCoordinator`）、`SymBuffer` / `AsymBuffer`<br/>`internode_ll.cu`：`dispatch<kUseFP8, kUseUE8M0, kHidden>`、`combine<kUseLogFMT, ...>`、`clean_low_latency_buffer`、`logfmt_encode`<br/>`runtime.cu`：`internode::init`（`nvshmemx_init_attr`）、`alloc`（`nvshmem_align`）、`barrier` |
| IBGDA | `csrc/kernels/ibgda_device.cuh`：`ibgda_get_rc`、`ibgda_reserve_wqe_slots`、`ibgda_write_rdma_write_wqe`、`ibgda_write_rdma_write_inl_wqe`、`ibgda_write_amo_add_wqe`、`ibgda_update_dbr`、`ibgda_ring_db`、`ibgda_post_send`、`ibgda_submit_requests`、`nvshmemi_ibgda_put_nbi_warp`、`nvshmemi_ibgda_amo_nonfetch_add`、`nvshmemi_ibgda_rma_p`、`ibgda_poll_cq`、`nvshmemi_ibgda_quiet` |
| DeepEP 文档 | `README.md`：性能表（H800 + CX7，官方数字）、Network configurations（`NVSHMEM_IB_SL`、adaptive routing）、示例代码、Undefined-behavior PTX usage；`third-party/README.md`：NVSHMEM 3.3.9+、IBGDA 的两种启用方式 |
| vLLM all2all | `vllm/config/parallel.py`：`All2AllBackend`、`_resolve_all2all_backend`、`ParallelConfig.all2all_backend`、`use_sequence_parallel_moe`、`use_batched_dp_moe`、`enable_eplb` / `EPLBConfig`<br/>`vllm/distributed/device_communicators/cuda_communicator.py`：`CudaCommunicator.__init__`（按后端建 manager）、`dispatch_router_logits` / `dispatch` / `combine`<br/>`all2all.py`：`AgRsAll2AllManager`、`DeepEPAll2AllManagerBase`、`DeepEPHTAll2AllManager`、`DeepEPLLAll2AllManager`、`NixlEPAll2AllManager`、`FlashInferNVLinkTwoSidedManager` / `OneSidedManager`、`MoriAll2AllManager`<br/>`base_device_communicator.py`：`All2AllManagerBase`<br/>`vllm/envs.py`：`VLLM_DEEPEP_BUFFER_SIZE_MB`、`VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE`、`VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL` |
| DeepEP V2（a56d6156） | `deep_ep/buffers/elastic.py`：`ElasticBuffer`（`dispatch`、`combine`、`get_theoretical_num_sms`、`get_theoretical_num_qps`）<br/>`deep_ep/include/deep_ep/impls/`：`dispatch.cuh`、`hybrid_dispatch.cuh`、`dispatch_copy_epilogue.cuh`、`combine.cuh`<br/>`deep_ep/include/deep_ep/common/`：`layout.cuh`（接收区与每格的内容）、`comm.cuh`（GIN barrier）<br/>`csrc/kernels/backend/nccl.cu`（创建设备端 communicator、登记窗口） |
| vLLM 的 DeepEP V2 封装 | `all2all.py`：`DeepEPV2All2AllManager`<br/>`prepare_finalize/deepep_v2.py`<br/>`tools/ep_kernels/`（锁定的 DeepEP 提交） |
| vLLM prepare / finalize | `vllm/model_executor/layers/fused_moe/all2all_utils.py`：`maybe_make_prepare_finalize`（`use_fp8_dispatch` 的判定）<br/>`prepare_finalize/deepep_ht.py`：`DeepEPHTPrepareAndFinalize._do_dispatch` / `prepare` / `finalize`<br/>`prepare_finalize/deepep_ll.py`：`DeepEPLLPrepareAndFinalize`（`SUPPORTED_HIDDEN_SIZES`、`prepare_async`、`_receiver`、`finalize_async`）<br/>`prepare_finalize/naive_dp_ep.py`、`nixl_ep.py`、`flashinfer_nvlink_*.py` |
| vLLM EPLB | `vllm/distributed/eplb/eplb_state.py`：`EplbState`、`EplbStats`<br/>`policy/default.py`：`DefaultEplbPolicy.rebalance_experts`、`rebalance_experts_hierarchical`<br/>`rebalance_execute.py`：`rearrange_expert_weights_inplace` |
| 工具 | nccl-tests `alltoall_perf`<br/>`ib_write_bw --use_cuda`（《RDMA 与 GPUDirect》）<br/>`nvidia-smi topo -mp`（《硬件互联》）<br/>torch profiler<br/>comm-probe `moe_a2a_model.py`、`a2a_bench.py`（下） |

Table: 本篇涉及的源码与工具位置

</details>

本系列各篇的示例代码合起来叫 comm-probe，随文给出，由读者自己存成文件：`cost_model.py` 算理论值，`topo_map.py` 画拓扑，`rdma_write.c` 验证 GDR，`nccl_log_reader.py` 读 NCCL 的决策，`overlap_bench.py` 检查重叠，`sweep.sh` 与 `hang_lab/` 跑曲线和 hang 剧本，`tp_ar_bench.py` 与 `kv_xfer/` 测推理侧的两种通信，`moe_a2a_model.py` 与 `a2a_bench.py` 算 MoE 的账。

## 十、自测

1. 小例子里，rank0 发出 4 份，收到几份？为什么发之前不知道？

   <details markdown="1"><summary>答案</summary>

   收到 5 份：t0（自己的）、t2、t4、t5、t6。收多少由其他卡的 router 决定，要问过它们才知道。combine 时就不用问了，正好是 dispatch 反过来。

   </details>

2. hidden 7168、每个 token 选 8 个专家、EP=64 跨 8 台机器，每个 token 直接发要过几次网卡？同机合并后呢？

   <details markdown="1"><summary>答案</summary>

   直接发：$$8 \times 7/8 = 7$$ 份。合并后：$$8 \times (1 - 0.875^8) \times 0.875 \approx 4.6$$ 份。再限制每个 token 最多去 4 台机器，约 3.2 份。

   </details>

3. 变长 all_to_all 为什么录不进 CUDA Graph？

   <details markdown="1"><summary>答案</summary>

   PyTorch 要求 `output_split_sizes` 是 Python 列表，这个数在 GPU 上算出来，CPU 必须等它拷回来，再按总数开接收 buffer。录制时没有办法表达「等一个值，再决定大小」。

   </details>

4. NCCL 一次 dispatch 约 224 次网络发送，DeepEP low-latency 有 1024 条，为什么后者反而快？

   <details markdown="1"><summary>答案</summary>

   224 次由一个 CPU 线程逐次提交，之前还要排序、交换份数、等 CPU。1024 条由几百个 warp 一起提交，不排序、不交换、不等。条数多不是问题，排队才是。

   </details>

5. low-latency kernel 怎样区分「这个来源一份都没有」和「还没到」？为此付出了什么？

   <details markdown="1"><summary>答案</summary>

   计数写成「负的份数减 1」：0 表示还没到，−1 表示到了但一份都没有。为了不提前知道份数，每个专家要为每个来源留满位置，EP=64、128 token 时一份约 470 MB，还要两份。

   </details>

6. IBGDA 省掉了什么，省不掉什么？

   <details markdown="1"><summary>答案</summary>

   省掉了 proxy 发现新数据的等待、CPU 调用网卡库的时间，以及一个线程逐条提交的排队。省不掉网卡处理、线缆和交换机、写对端显存的时间。从官方数字反推，跨机后还剩 40～60 µs 固定开销。

   </details>

7. 同样是直接写，DeepEP V2 的 direct 模式比 V1 low-latency 少用很多接收位置，怎么做到的？多付了什么？

   <details markdown="1"><summary>答案</summary>

   接收区只按来源 rank 分，不再按专家分。token 去同一张卡只写一份，选了哪些专家写在数据后面。多付的是：收到以后要再启动一个 kernel 压紧，专家编号也要自己再查；另外传输期间要占几个 SM，不能像 V1 那样完全不占。

   </details>

[^q0]: 每个 token 复制 8 份，每份 7,392 字节（FP8）或 14,336 字节（BF16），dispatch 加 combine 约 170～230 KB，其中 7/8 过网卡。prefill（每卡 4096 token）一层 5.6～12.5 ms，看有没有同机合并；decode（每卡 128 token）理论约 429 µs，DeepEP 官方测到 487 µs。两者都有一大半时间是网卡在搬字节。详见[第二章](#二算账每个-token-搬多少字节多少要过网卡)。
[^q1]: 能用，但每次 dispatch 要先交换份数，CPU 停下来等结果，所以录不进 CUDA Graph；跨机的数据合并后约 224 次发送，由一个 CPU 线程逐次提交；数据还要先排序、经中转 buffer、再排序。详见[第三章](#三nccl-怎样搬先交换份数再合并发送)。
[^q2]: 去同一台机器的几份只发一份：先经网卡到对方机器的同号卡，再经 NVLink 分给真正的目标。每个 token 过网卡从 7 份降到约 4.6 份；训练时再限制每个 token 最多去 4 台机器，降到约 3.2 份。代价是 NVLink 上多走一段。详见[第四章](#四先到同号-gpu再转发deepep-的-normal-kernel)。
[^q3]: 两件事一起做。一是不问份数：每个专家为每个来源留满位置，发送方自己算出地址直接写，最后补一个计数。二是换发起者：把网卡的队列和门铃映射进 GPU 的地址空间，几百个 warp 各自提交，不再经过 CPU 线程。1024 条在 173 µs 内发完，约每微秒 6 条。详见[第五章](#五逐份直写deepep-的-low-latency-kernel)。
[^q4]: 单机或 NVLink 机柜内，用 allgather 或 FlashInfer 的 NVLink 实现，vLLM 的默认值就是这样选的。跨多台机器要自己指定：DeepEP V2 把两种做法合成一个接口，底座是 NCCL 的 GIN，是新项目的首选；要在传输时完全不占 SM，还得用 V1 的 low-latency。详见[第六章](#六底座换成-nccl-gindeepep-v2nccl_ep-与-all_to_all_vdev)、[第七章](#七框架里怎样接megatron-与-vllm)和[怎样选](#2-怎样选)。
