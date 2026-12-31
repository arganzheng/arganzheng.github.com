---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（06）：KV Cache：LLM Serving 的第一号内存问题
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2026-12-29
date: 2026-06-30
---

> **更新 @2026-12-26**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0（2026-12-07）发布于本文日期之后。

> **版本说明**：文件路径、类名和函数名以 vLLM v0.35.0（tag `4cc0dd4`）为准。

一张 80 GB 的卡，同时来了 100 个请求。第一个最后只生成 300 个 token，第二个生成 3000 个，第三个一路写到 20K。这三个数字，在请求到达的那一刻一个都不知道。

如果给每个请求划一块连续显存来放 KV Cache，就只能按「最坏情况」预留，也就是按模型支持的最大长度划。于是那个只生成 300 个 token 的请求，占着一块够装 32K 个 token 的地。100 个请求这么一摊，卡就满了，真正装了有效数据的可能不到三成。

PagedAttention 的做法是不再预留：把 KV Cache 切成固定大小的 block，用多少申请多少，block 之间不要求相邻。总长度不用预判，写满当前 block 再要下一个就行。这就是操作系统虚拟内存的分页。

> **这些请求已经计算过的历史状态（KV Cache），应该放在哪里、如何复用、何时释放，才能不让「不确定性」吃掉显存？[^q0]**

## 一、总览：从分页管理到瘦身

### 1. 五个请求的例子，从 block 的角度再看一遍

[《Scheduler》](/scheduler-batch-and-fairness.html)用五个请求走了 7 步：每个 block 放 4 个 token，KV 池有 7 个 block。那里看的是每一步算谁，这里换个角度，看每个 block 的一生：

![五个请求走 7 步时，7 个 block 先后归谁、写了几格](/img/in-post/kv-cache-memory-core-five-requests-by-block.svg)

**说明**：

- **用多少要多少**：R1 的 prompt 有 5 个 token，step 1 只拿两个 block，写了 4 + 1 格。没有人知道它最后有多长，也不需要知道。
- **一格一格往里写**：block 1 从 1/4 写到 4/4 用了四步。生成阶段每步只写一格，写满了才要新的 block。
- **不要求相邻**：R1 用的是 block 3 和 1，R2 用的是 block 4 和 2。
- **还回来，再给别人**：R0 的 block 2 在 step 4 被收回，转给了 R2；R1 结束后，它的 block 1 又给了 R0。
- **浪费只在最后一个 block**：R3 一共写了 7 格，占两个 block，空 1 格。

这个例子没有打开 Prefix Cache。打开以后，还回来的 block 里的内容还能被后来的请求接着用，第四章讲。

### 2. 本篇的主线：一张卡能同时装多少请求

本篇讲的所有机制，最后都落在同一个数上：一张卡能同时装多少请求。

$$
\text{能同时装多少请求} = \frac{\text{KV 池容量}}{\text{一个请求实际要存的 token 数} \times \text{每个 token 的字节数}}
$$

用 Llama-3-70B、8 张 H100 代入：每张卡约 50 GiB 留给 KV，每个 token 在每张卡上占 40 KiB，一个 2050 + 300 的请求要存 2350 个 token，约 92 MiB，所以大约能放 550 个。如果按 32K 的最大长度预留，每个请求要 1.25 GiB，只能放 40 个。

分页、复用、分组、瘦身，各自在压缩分母里的一项：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：一张卡能同时装多少请求，由四件事依次压缩
flowchart TB
    Q["<b>要回答的那个数：能同时装多少请求</b><br/>• = KV 池容量 ÷ 单请求实际占的字节<br/>• 单请求字节 = 实际要存的 token 数 × 每 token 字节"]
    subgraph G1["一、不再按最坏情况预留（第二、三章）"]
        direction TB
        F1a["<b>PagedAttention：按 block 分页（第二章）</b><br/>• 切成固定大小的 block，用多少要多少<br/>• block table 就是页表，block 不相邻也无妨<br/>• 浪费只剩最后一个 block 没写满那点"]
        F1b["<b>一个 KV block 的生命周期（第三章）</b><br/>• 分配：BlockPool 与 allocate_slots()<br/>• 写入与读取：kernel 只认 Block Table<br/>• 归还：引用计数归零，进空闲队列等复用"]
        F1a -->|"一个 block 怎样被分配、写入、读取、归还"| F1b
    end
    Q --> F1a
    F1b -->|"归还的 block 还能被别的请求命中"| F2["<b>二、相同前缀只存一份（第四章）</b><br/>• 按 block 内容哈希，命中的 block 引用计数加一<br/>• 归零的 block 进空闲队列，仍可被命中复活<br/>• 高负载下能当缓存的空闲 block 变少"]
    F2 --> F3["<b>三、有些层不必存整条序列（第五章）</b><br/>• 滑窗层只留窗口内的 block<br/>• 按规格分组，统一页大小共用一个 KV 池"]
    F3 --> F4["<b>四、每 token 的字节本身可以更小（第六章）</b><br/>• 结构级：GQA / MQA 少存 KV head，MLA 存低维 latent<br/>• 数值级：KV 量化把每个元素压到一字节"]
    F4 --> OUT["<b>四件事做完还是不够</b><br/>• 往下一层存：CPU 内存或外部 KV 存储<br/>• 或者交给调度器抢占，丢掉再重算"]
    classDef q fill:#f5f5f5,stroke:#616161;
    classDef f fill:#e3f2fd,stroke:#1565c0;
    classDef o fill:#fff8e1,stroke:#f9a825;
    class Q q;
    classDef g1 fill:#e8f5e9,stroke:#2e7d32;
    class F1a,F1b g1;
    class F2,F3,F4 f;
    class OUT o;
```

**说明**：

- **能同时装多少请求**：这个数决定了吞吐的上限，也决定了调度器会不会频繁抢占——[《Scheduler》](/scheduler-batch-and-fairness.html)里「预算有余而 block 不够」的那个分叉，根源就在这里。
- **PagedAttention：按 block 分页**（[第二章](#二pagedattention-的数学本质与源码实现)）：分页把「要存多少」从「可能最长多少」变成「已经有多少」。上面的例子里，这一件事就把 40 个变成了 550 个。
- **一个 KV block 的生命周期**（[第三章](#三一个-kv-block-的完整生命周期分配写入读取归还)）：block 从 BlockPool 分配，Prefill 批量写、Decode 逐 slot 追加，kernel 只按 Block Table 读；请求结束后引用计数归零、block 进空闲队列，下一件事「复用」就从这里接上。
- **相同前缀只存一份**（[第四章](#四prefix-cache命中怎么找谁先被驱逐)）：复用减少的既是显存也是计算——命中的那段 prefill 一个 token 都不用算。代价是命中率不稳定，第 6 节列出它塌掉的五种负载。
- **有些层不必存整条序列**（[第五章](#五混合-kv一个模型里有几种注意力)）：这一项只对混合注意力的模型有效，但效果很大（Gemma-3-27B 的 32K 请求差 5.2 倍）；代价是分组会留下一些空位，有的功能也不支持。
- **每 token 的字节本身可以更小**（[第六章](#六kv-cache-还能更小吗结构与数值)）：结构级的 GQA / MLA 是模型选型时就定下的，推理侧只能接受；数值级的量化是启动参数，代价是精度要自己验证。
- **还是不够**（[第六章第 4 节](#4-还是放不下重算或者从别处取回)）：抢占靠重算，被驱逐的前缀可以从 CPU 取回。两者都不是「省显存」，而是把显存压力换成别的开销；怎样取、取回值不值得，见[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)。

### 3. 显存域里的几个对象：谁创建、活在哪一侧、活多久、谁能看见

参与的对象不多，寿命差别很大：有的跟实例一样长，有的随一次 `allocate_slots()` 生灭。后面各章都是在这些对象上加操作。

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 | 本篇章节 |
|---|---|---|---|---|---|
| KV 张量本身（整个 KV 池是一段连续显存，每层看到其中一段） | Worker 在预热后按实测的剩余显存定下大小 | GPU 显存 | 整个实例，定下后大小不变 | 只有 attention kernel 按 block_id 与 slot 读写 | 第二章第 3 节 |
| `KVCacheBlock`：block_id、引用计数、block hash | 启动时随 KV 池一次性建好，之后只改字段不新建 | CPU 侧，引擎进程里 | 整个实例 | 只有调度器一侧<br/>Worker 完全看不到引用计数与哈希 | 第二、三章 |
| 空闲 block 队列 | KV 池维护，按最久未用排序 | CPU 侧 | 整个实例 | 只有 KV 池自己 | 第三章第 4 节 |
| block hash 表（内容 → block） | 一个 block 写满时登记 | CPU 侧 | 跨请求，直到该 block 被逐出 | 只有调度器<br/>所以命中与否 Worker 不知情 | 第四章 |
| 某个请求的 block_id 列表 | `allocate_slots()` 按需追加 | CPU 侧；block_id 随订单下发给 Worker | 请求活着期间；结束或被抢占时整批归还 | 调度器看到 block 对象，Worker 只看到整数 | 第三章 |
| Worker 侧的 block table（一行一个请求） | Worker 按每步订单的增量更新 | CPU 侧的常驻张量，再拷到 GPU | 从首次调度到请求结束 | 只有本 Worker 进程 | 第三章第 3 节 |
| KV cache group 与各组的规格 | 启动时按各层的规格分组 | CPU 侧的配置对象 | 整个实例 | 调度器按组各配一个管理器 | 第五章 |
| 量化用的 `k_scale` / `v_scale` | 按张量量化时从权重文件读；按 token 与 head 量化时写 cache 的 kernel 现算 | 前者是小标量，后者从 KV 池里划出一个 block | 整个实例 / 随 block | 写 cache 与读 cache 的 kernel | 第六章第 3 节 |

Table: 显存域里的核心对象及其生命周期

**说明**：

1. **真正的 KV 张量一经分配就再不变动**，本篇讲的全部机制——分配、复用、驱逐、抢占——都只是在改 CPU 侧那些 block 对象的字段和 block_id 列表，没有一次显存拷贝。
2. **引用计数和 block hash 从不过进程边界**，所以 Worker 既不知道哪些 block 是命中来的，也不知道某个 block 现在被几个请求共用。

### 4. 分页之后的三件事

block 切好以后，还有三件事决定一张卡最终能装下多少请求：

1. **block 能不能被别的请求复用**：成百上千个请求共享同一段 system prompt 时，Prefix Cache 让它们共用同一份物理 block；命中怎么查、显存紧张时先丢谁，决定了这份复用在高负载下还剩多少。
2. **一个模型里的 KV 不止一种**：Gemma-3、gpt-oss 这类模型一部分层是全注意力、一部分是滑窗注意力，Mamba 混合模型还有固定大小的递归状态。各层要存的 token 数和存活时间都不同，一张 block table 管不了，vLLM 用「KV cache group」把它们分开管理、共用一个 KV 池。
3. **每个 token 本身要占多少字节**：GQA / MLA 从模型结构上减少要存的量，KV 量化（FP8 等）把每个元素压小。

四类数据（请求、调度结果、KV block、模型）怎样靠 `request_id` 和 `block_id` 对上，见[《vLLM 整体架构》](/vllm-architecture-overview.html#3-核心数据对象四个域两个-id)，这里只展开 KV block。

### 5. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | PagedAttention 的数学本质与源码实现 | 碎片灾难<br/>页表思想的映射<br/>核心数据结构（对象关系、block_id 到显存） |
| 三 | 一个 KV block 的完整生命周期 | 分配（BlockPool、allocate_slots）<br/>写入、读取<br/>归还与复用（空闲队列、引用计数、驱逐） |
| 四 | Prefix Cache：命中怎么找、谁先被驱逐 | block hash 与 extra_keys<br/>find_longest_cache_hit 与容量检查<br/>五个请求共享 system prompt 的逐步推演<br/>驱逐顺序、命中率为什么会塌 |
| 五 | 混合 KV：一个模型里有几种注意力 | 各类层的 KV 形状与寿命、KVCacheSpec 家族<br/>KV cache group 与页大小统一<br/>滑窗组的 block table、混合模型的命中查找<br/>Gemma-3-27B 算账与代价 |
| 六 | KV Cache 还能更小吗：结构与数值 | GQA / MQA、MLA<br/>KV 量化（dtype、scale、后端支持、容量算账）<br/>放不下时重算或取回 |
| 七 | 本文小结 | |
| 八 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、PagedAttention 的数学本质与源码实现

### 1. 痛点：传统显存分配的碎片灾难

在 PagedAttention 出现之前，每个请求的 KV Cache 必须在 GPU 显存中预分配一段**连续内存**，其长度等于模型支持的最大序列长度。这造成了两类碎片：

![按 max_len 预留连续空间造成的两类碎片](/img/in-post/kv-cache-memory-core-fragmentation.svg)

| 碎片类型 | 成因 | 后果 |
|---|---|---|
| **内部碎片** | 按最大长度预留，实际用不了那么多 | 主要浪费来源 |
| **外部碎片** | 已释放的空间不连续 | 总量够却无法分配给新请求 |

Table: 传统显存分配的两类碎片

PagedAttention 论文（SOSP'23）测得当时的 SOTA 系统中，**真正存放有效 KV 的显存只占 20.4% ~ 38.2%**——也就是约 60% ~ 80% 被碎片和预留吃掉了。

### 2. 页表思想的映射：操作系统虚拟内存在推理系统中的重现

#### 2.1 逻辑上连续，物理上分散

PagedAttention 的灵感直接来自操作系统的虚拟内存管理。核心思想是将连续的逻辑地址空间映射到不连续的物理页框：

| | 操作系统虚拟内存 | PagedAttention |
|---|---|---|
| 连续的逻辑视图 | 虚拟地址空间（Page 0,1,2,3…） | 逻辑 token 序列（Blk 0,1,2…，每个 block 64 个 token） |
| 映射表 | Page Table（VP → PF） | **Block Table**（虚拟 block → 物理 block） |
| 不连续的物理载体 | 物理页框 Physical Frame | **物理 KV block** Physical Block（GPU HBM 上） |
| 分配单位 | 一页（如 4 KB） | 一个 block（`block_size` 个 token 的 K/V） |
| 好处 | 进程看到连续内存，实际零散存放 | 请求看到连续序列，KV 实际零散存放 |

Table: 操作系统虚拟内存与 PagedAttention 的对应

映射关系如下图，物理 block_id 完全不需要连续：

```mermaid
%% 图：页表思想的映射：逻辑 block 连续，Block Table 把它们映到不连续的物理 KV block
graph LR
    subgraph LOG["逻辑视图（连续）"]
        B0["<b>Blk 0</b><br/>$$t_1$$–$$t_{64}$$"] --- B1["<b>Blk 1</b><br/>$$t_{65}$$–$$t_{128}$$"] --- B2["<b>Blk 2</b><br/>$$t_{129}$$–$$t_{192}$$"]
    end
    subgraph BT["Block Table"]
        T["VB0 → PB7<br/>VB1 → PB13<br/>VB2 → PB21"]
    end
    subgraph PHY["物理 KV block（不连续）"]
        P7["PB 7"]
        P13["PB 13"]
        P21["PB 21"]
    end
    B0 --> T
    B1 --> T
    B2 --> T
    T --> P7 & P13 & P21
```

> [!NOTE] Java 经验参照：分块的堆，但永不移动
>
> 「把一大块内存切成固定大小的小块、按需分配」这件事，在 JVM 里也做过——G1 把堆切成大小相同的 region，分配和回收都以 region 为单位。差别在最关键的一步：G1 会**移动对象**，靠复制存活对象来消除碎片，所以应用必须容忍停顿和引用更新。这里的 block 一旦分出去就永不移动——block_id 直接是显存大张量的下标，kernel 按 block_id 寻址，移动一个 block 等于改掉所有引用它的 block table，收益为零。代价是碎片不能被整理，只能被避免：所以 block 切得小（默认 64 个 token），浪费被限制在「每个请求最后一个 block 没写满」这一处，与请求长度无关。换句话说，这里不是「可整理的分块的堆」，而是「页大小选得足够小、因此不需要整理的分页」。

#### 2.2 一个物理 block 在显存里是什么样

每个物理 block（Physical Block）存储固定数量 token 的 K 和 V 张量：

```python title="KV Cache 物理 block 的张量布局（单层，FlashAttention 后端，简化）"
# vllm/v1/worker/utils.py → allocate_kv_cache()：先分配一整段显存，再给每层切出自己的视图
buf = torch.zeros(raw_size, dtype=torch.int8, device=device)
kv_caches[layer] = view(buf)   # 每层的逻辑形状 [B, H, N, C]
#   B = num_blocks，H = num_kv_heads，N = block_size，C = 2 * head_size（K 和 V 拼在最后一维）
#   例：Llama-3-70B TP8 每张卡 1 个 KV head：(20480, 1, 64, 256)，BF16

# vllm/v1/attention/backends/flash_attn.py：用的时候再把 K 和 V 分开
key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
```

所有层共用一段连续显存，各看各的一段；`block_id` 是第一维的下标，同一个 `block_id` 在每一层里都指向同一个位置。

### 3. 源码解密：核心数据结构

#### 3.1 有哪些对象，谁引用谁

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：KV Cache 的核心对象：Request 只记进度，KVCacheManager 按请求记 block，BlockPool 持有全部 block 的元数据
flowchart TB
    REQ["<b>Request（逻辑层，不碰显存）</b><br/>• request_id<br/>• num_computed_tokens<br/>• block_hashes"]
    KVM["<b>KVCacheManager</b><br/>Scheduler 经它分配、释放 block"]
    CO["<b>KVCacheCoordinator</b><br/>每个 KV Cache Group 配一个 SingleTypeKVCacheManager"]
    STM["<b>SingleTypeKVCacheManager</b><br/>• req_to_blocks：request_id → #91;KVCacheBlock, …#93;"]
    KCB["<b>KVCacheBlocks（分配结果）</b><br/>• blocks#91;i#93;#91;j#93;：第 i 个 Group 的第 j 个 block"]
    BP["<b>BlockPool（全局一份）</b><br/>• blocks：全部 KVCacheBlock<br/>• free_block_queue：ref_cnt == 0 的 block<br/>• cached_block_hash_to_block：hash → block"]
    BLK["<b>KVCacheBlock（只有元数据）</b><br/>• block_id<br/>• ref_cnt<br/>• block_hash（写满并缓存后才有）<br/>• prev_free_block / next_free_block"]
    REQ -->|"按 request_id 记账"| STM
    KVM --> CO
    CO -->|"每个 Group 一个"| STM
    CO -->|"共享"| BP
    KVM -->|"allocate_slots() 返回"| KCB
    STM -->|"引用"| BLK
    KCB -->|"引用"| BLK
    BP -->|"持有全部"| BLK
    classDef logic fill:#ffffff,stroke:#a9b6c4,color:#243447
    classDef mgr fill:#eef5ff,stroke:#5880b4,color:#1d3557
    classDef data fill:#eff9f4,stroke:#4b9477,color:#1f4a37
    class REQ logic
    class KVM,CO,STM mgr
    class KCB,BP,BLK data
```

**说明**：

- **Request 是逻辑层**，只记 token 和进度，不直接碰显存。Scheduler 通过 KVCacheManager 给它分配 block。
- **SingleTypeKVCacheManager 记着每个请求持有哪些 block**，记在 `req_to_blocks` 里。KVCacheManager 内部经 KVCacheCoordinator，为每个 KV Cache Group 配一个。Group 是 KV 形状相同的一组层：普通模型只有一个，混合了滑窗注意力或 Mamba 层的模型才有多个，第五章讲。
- **KVCacheBlocks 是一次分配的结果**，交给 Scheduler。`blocks[i][j]` 是第 i 个 Group 的第 j 个 block。
- **BlockPool 全局只有一份，持有全部 KVCacheBlock 对象**。
- **KVCacheBlock 只是元数据**，任一时刻只在一个地方：
  - 有请求在用（`ref_cnt > 0`）时，在请求的 block 序列里；
  - 没有请求在用（`ref_cnt` 为 0）时，靠前后两个指针串进 `free_block_queue`，等着重新分配，或者被 Prefix Cache 命中（[第三章第 4 节](#4-归还与复用)）。

#### 3.2 `block_id` 怎样对上显存

![block_id 直接当 kv_cache 的下标](/img/in-post/kv-cache-memory-core-block-id-to-hbm.svg)

**说明**：

- **`block_id` 直接当下标**，索引到 GPU HBM 上 `kv_cache` 的一格，每格放一整个 block，也就是 `block_size` 个 token 的 K 和 V。逻辑上相邻的 block，物理上可以相隔很远。
- **block 0 不分给请求**。`BlockPool` 初始化时把它从空闲队列里摘出来，当 `null_block`：block table 里有的位置只要占位、不需要真实数据（第五章的滑窗层），就指向它。所以可分配的 block 是 1 到 `num_gpu_blocks − 1`，`get_usage()` 算占用率时也把它扣掉。
- **一共两层映射**：请求 → block 序列，`block_id` → 显存。后面的 Prefix Cache 复用和 Preemption 释放，改的都是第一层，显存里的数据不动。

#### 3.3 代入例子：一个请求要几个 block，一张卡放得下几个

还是 Llama-3-70B、8 张 H100，请求是 2050 个 token 的 prompt 加 300 个输出：

1. 刚读完 prompt：`⌈2050 / 64⌉ = 33` 个 block，前 32 个装满 2048 个 token，第 33 个只装 2 个。
2. 生成完 300 个：序列长 2350，`⌈2350 / 64⌉ = 37` 个 block。
3. 一个 block 在每张卡上占 64 × 40 KiB = 2.5 MiB，50 GiB 的 KV 池有 50 × 1024 ÷ 2.5 = 20,480 个。
4. 扣掉 block 0，能同时放 `20479 // 37 = 553` 个这样的请求。

如果 prompt 开头是一段 2000 个 token 的 system prompt，它占 31 个写满的 block（31 × 64 = 1984 个 token），再多 16 个 token。**只有写满的 block 才会被缓存**，所以别的请求能复用的是前 1984 个 token；剩下的 16 个和用户输入挤在同一个 block 里，每次都要重算。第四章用这一点算账。

## 三、一个 KV block 的完整生命周期：分配、写入、读取、归还

一个 block 的一生：从 BlockPool 里分配出来，被 Prefill 或 Decode 写入，被 attention kernel 读取，最后在请求完成或被抢占时归还，留在空闲队列里等待复用或被驱逐。写入、读取、归还三步的全景如下：

![KV Cache 生命周期全景](/img/in-post/kv-cache-memory-core-kv-cache-lifecycle.svg)

### 1. 分配：BlockPool 与 `allocate_slots()`

#### 1.1 BlockPool：空闲的 block 都在一条队列里

`BlockPool`（`vllm/v1/core/block_pool.py`）管理所有物理 block 的分配和回收，**没有单独的"缓存 block"集合**。所有 `ref_cnt == 0` 的 block——无论是从未用过的空 block，还是刚被请求释放、但仍带着 block hash 的"缓存 block"——都挂在同一条 `free_block_queue` 双向链表上，按释放时间排序。带 hash 的 block 同时还被 `cached_block_hash_to_block` 索引着，供 Prefix Cache 查找。

```python title="block_pool.py：BlockPool 的数据结构"
# vllm/v1/core/block_pool.py (简化)
class BlockPool:
    def __init__(self, num_gpu_blocks: int, enable_caching: bool, ...):
        self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)   # 所有 ref_cnt==0 的 block，LRU 序
        self.cached_block_hash_to_block = BlockHashToBlockMap()         # hash → block（Prefix Cache 索引）

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        # 不够就直接报错——调用方（KVCacheManager.allocate_slots）在调用前已确认数量足够
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(...)
        ret = self.free_block_queue.popleft_n(num_blocks)   # 从链表头取：最久未用的先被拿走
        for block in ret:
            self._maybe_evict_cached_block(block)   # 若这个 block 还挂着 hash，摘掉 → 这就是"驱逐"
            block.ref_cnt += 1
        return ret

    def free_blocks(self, ordered_blocks, evict_first=False):
        # ref_cnt--，归零则放回链表：没 hash 的 block 插到头部（先被分走），
        # 有 hash 的 block 追加到尾部（尽量保留）；hash 不清除，block 仍可被 Prefix Cache 命中
        ...

    def touch(self, blocks):
        # Prefix Cache 命中：把 ref_cnt==0 的 block 从空闲链表摘出来复用，ref_cnt++
        ...

    def cache_full_blocks(self, request, blocks, ...):
        # 将写满的 block 的 hash 注册到 cached_block_hash_to_block
        ...
```

#### 1.2 `allocate_slots()`：把一个请求的 token 分成五段

Scheduler 排到一个请求时，调 `allocate_slots()` 给它要 block。它先把这个请求的 token 从左到右分成五段（引自源码注释）：

![allocate_slots() 的 block 布局](/img/in-post/kv-cache-memory-core-allocate-slots-layout.svg)

- `computed`：这个请求前几步已经算过的，KV 就在它自己的 block 里。
- `new_computed`：这一步刚查到的 Prefix Cache 命中，block 是现成的，只要把 `ref_cnt` 加 1。
- `external`：KV 在外部，由 connector 传过来（例如 PD 分离），要分 block 来接。
- `new`：这一步要算的，要分 block 来写。投机解码时，待验证的 draft token 也算在里面。
- `lookahead`：排在 `new` 后面、留给 draft 模型写 KV 的位置，提前占好。只有 EAGLE 这类自己也有 KV 的 draft 模型才需要。

#### 1.3 五种场景各有哪几段

这五段不会同时出现。仍用 2000 token 的 system prompt + 50 token 用户输入，看五种常见场景下各段是多少：

![allocate_slots() 的五种常见场景](/img/in-post/kv-cache-memory-core-allocate-slots-scenarios.svg)

| 场景 | 非零的段 | 本轮要算 | 本轮要分配 | 说明 |
|---|---|---|---|---|
| 1 首个请求，前缀无命中 | `new` = 2050 | 2050 | 33 个 block | 所有 token 都是新的，`computed` 为 0 |
| 2 第二个请求，前缀命中 31 个 block | `new_computed` = 1984，`new` = 66 | 66 | 2 个 block | 31 个 block 复用，`ref_cnt++`；它们算 `new_computed` 而不是 `computed`，因为是本轮刚查出来的命中 |
| 3 长 Prompt 的第二个 chunk | `computed` = 2048，`new` = 2048 | 2048 | 32 个 block | 上一轮算完的 2048 已经在请求自己的 block 里，这才是 `computed` |
| 4 Decode + 投机解码（EAGLE，K=3） | `computed` = 2050+t，`new` = 4，`lookahead` = 3 | 1 + 3 个候选 | 最多 1 个 block | 上一步猜的 3 个候选要验证，算在 `new` 里；draft 模型接着猜下 3 个，它自己也要写 KV，位置就是 `lookahead` |
| 5 PD 分离的 Decode 实例首轮 | `external` = 2049，`new` = 1 | 1 | 33 个 block | KV 由 Prefill 实例传来，最后一个 token 由 Decode 端自己算以产生 logits |

Table: allocate_slots() 五种场景下各段的取值

所以 `allocate_slots()` 不需要知道来的是「prefill 请求」还是「decode 请求」。五种场景用的是同一套分段，只是各段的长短不同，这和 [Scheduler 只看差几个 token](/scheduler-batch-and-fairness.html#3-每个请求有多少-token-还没算)是一致的。

### 2. 写入：Prefill 批量写、Decode 逐 slot 追加

两个阶段的写法完全不同：

| 阶段 | 写入方式 | 例子 |
|---|---|---|
| Prefill | 批量写入若干整个 block | `Block 0: t₁~t₆₄`、`Block 1: t₆₅~t₁₂₈`、`Block 2: t₁₂₉~tₙ` |
| Decode | 每步增量追加 1 个 slot | `Block 2` 尾部追加 `tₙ₊₁`，写满了才要新 block |

Table: Prefill 与 Decode 阶段的 KV 写入方式

### 3. 读取：kernel 只认 Block Table

kernel 拿到的只有 Block Table 和 HBM 上的 `kv_cache`，没有"请求"这个概念。这带来两个直接后果：

- 读多少由上下文长度决定。一个 2050 token 的请求要遍历 33 个 block，每个 block 取出最多 64 个 token 的 K/V；Decode 每多一个 token，要读的 block 数最多加 1，所以 Decode 的显存读取量随上下文线性增长，这是 Decode 受带宽限制的直接来源。
- 写和读走两套索引。写入用 `slot_mapping`（token → 物理 slot，每轮由执行层算好），读取用 `block_table`（请求 → 物理 block 列表）。kernel 不要求 block 连续，也不关心相邻的 block 属于谁，所以不同请求的 block 可以在同一次 forward 里混着读——这是 Continuous Batching 能把 Prefill 和 Decode 塞进一个 batch 的前提。

读取的过程用伪代码写出来是：

``` title="Attention kernel 通过 Block Table 读 KV"
Block Table:  req_42 → [PB_7, PB_13, PB_21]

for each query position:
    for block_id in block_table[req]:
        K_block = key_cache[block_id]     # [num_kv_heads, block_size, head_size]
        V_block = value_cache[block_id]
        scores += Q @ K_blockᵀ
    attn_out = softmax(scores) @ V_blocks
```

### 4. 归还与复用

#### 4.1 归还时排到队列的哪一头

请求完成或被抢占时，`KVCacheManager.free(request)` 把它的每个 block 的 `ref_cnt` 减 1。减到 0 的才真正回到 `free_block_queue`，排在哪一头，看它有没有 hash：

| block | 排到哪 | 后果 |
|---|---|---|
| 写满过，有 `block_hash` | 追加到队尾 | hash 保留，还能被 Prefix Cache 命中 |
| 没写满，没有 hash | 插到队首 | 不可能被命中，最先被分走 |
| `ref_cnt` 减完还大于 0 | 不进队列 | 别的请求还在用 |

Table: 归还时 block 的三种去向

- **只有写满的 block 才会被缓存**，所以 Prefix Cache 的命中粒度是 `block_size`，不是单个 token。
- **被抢占也走同一条路**：归还全部 block，再把 `num_computed_tokens` 置为 0。之后要重算，但命中的部分可以跳过。

#### 4.2 驱逐：分配时顺手做

LRU 驱逐不是一个单独的步骤，也没有后台线程：

- **驱逐**：队首的 block 就是最久没被用过的。`get_new_blocks()` 把它分出去时，顺手摘掉它的 hash，它的缓存就没有了。
- **命中**：命中一个 `ref_cnt` 为 0 的 block 时，`touch()` 把它从队列里摘出来，它就不会被驱逐。

所以「空闲 block」和「缓存 block」用的是同一份容量：当前没人用的显存，都能当缓存。

下图用一个只有 6 个 block 的小池子，把四个动作在链表上走一遍（`get_new_blocks` / `free_blocks` / 驱逐 / `touch`），可以看到"空闲"和"缓存"怎样共享同一条队列：

![6 个 block 小池子上的 free_block_queue 演变](/img/in-post/kv-cache-memory-core-free-block-queue.svg)

**说明**：

**1、T2：同一个请求里，靠后的 block 先被淘汰。**

`KVCacheManager.free()` 把请求的 block**反序**交给 `free_blocks()`，于是同一个请求里越靠后的 block 越靠近 head、越先被淘汰，而前缀 block 尽量留到最后——这和 Prefix Cache "命中总是从前缀开始"的访问模式是配套的。block 3 也排在 head，原因却不同：它没写满、没有 hash，`free_blocks()` 把这类 block 直接插到 head，让它们最先被分走。

**2、T4：命中了，不一定能用上。**

命中的 block 1 还躺在空闲队列里，把它摘走和分配一个新 block 一样要占用空闲容量，容量不够时整个请求等待，block 1 不会被 touch，下一轮可能已经被别人驱逐（第四章第 2 节）。

#### 4.3 `ref_cnt`：一个 block 正被几个请求用

「减到 0 才归还」，是因为一个物理 block 可能同时被多个请求持有。沿着贯穿全文的例子，跟踪那 31 个 system prompt block 的引用计数怎样随事件变化：

| 时刻 | 事件 | 31 个前缀 block 的 `ref_cnt` | block 此刻在哪 |
|---|---|---|---|
| ① | Req A 到达，`allocate_slots()` → `get_new_blocks()` | 0 → **1** | 从 `free_block_queue` 头部弹出，归 A |
| ② | 同一次 `allocate_slots()` 的末尾，这一步会写满这些 block → `cache_full_blocks()` | 1 | hash 注册进 `cached_block_hash_to_block` |
| ③ | Req B 到达，`get_computed_blocks()` 命中 → `touch()` | 1 → **2** | 同一份物理 block 被 A、B 共享，不复制 |
| ④ | A 完成（或被抢占），`free()` | 2 → **1** | **不归还**——B 还在用 |
| ⑤ | B 完成，`free()` | 1 → **0** | 追加到 `free_block_queue` 尾部，hash 保留，仍可命中 |
| ⑥a | Req C 带同样 system prompt 到来 → `touch()` | 0 → **1** | 从链表中间摘出，缓存续命 |
| ⑥b | 或者 Req D 要新 block，`get_new_blocks()` 弹到它 | 0 → **1** | `_maybe_evict_cached_block()` 摘掉 hash，缓存被驱逐 |

Table: 31 个前缀 block 引用计数的变化

所以两件事互相独立：`ref_cnt` 只回答「有几个请求正在用」；能不能复用，看 hash 还在不在。第四章就建立在这一点上。

> [!NOTE] KV 用量 70%，不等于有 30% 白白空着
>
> 线上的 KV 用量是「1 − 空闲队列长度 ÷ 总 block 数」，而空闲队列里的 block 可能大多还装着有用的缓存。这时接纳一个新请求，从队首取走的可能正是这些 block，别人的前缀命中率就会下降。

> [!NOTE] Java 经验参照：引用归零不等于被回收
>
> block 的引用计数归零时，内容还留着，之后有请求命中它，引用计数加一就又能用了。对着 JVM 的经验，这像是软引用缓存：强引用没了但对象还在，内存吃紧时才真被丢掉。两处不一样。第一，**能不能复用是确定的**：命中由 block 内容的哈希决定，查到就一定能复用，不像软引用那样「GC 说了算」。第二，**没有后台回收线程**：什么时候真的丢掉，由分配压力决定，不由时间决定。

## 四、Prefix Cache：命中怎么找、谁先被驱逐

在生产环境中，大量请求共享相同的 System Prompt（几千 token 的系统指令、工具定义、few-shot 示例），多轮对话的每一轮又把前几轮原样带上。如果两个请求的前缀 token 完全相同，它们算出来的 K、V 也完全相同，可以共享同一份物理 block。第三章已经看到，block 写满后会挂上 `block_hash`、归还后留在空闲队列里等着被命中。这一章回答剩下的问题：

> **后来的请求怎样找到可以复用的 block？显存紧张时先丢哪些 block，什么样的负载会让命中率塌下去？[^q1]**

### 1. block hash：链式哈希与 `extra_keys`

#### 1.1 为什么要把前面的 block 也算进 hash

同样的 64 个 token 放在不同的前文之后，算出来的 K、V 不同，因为 attention 依赖全部前文。所以查表用的键必须代表**整个前缀**，不能只看本 block 的 token。

vLLM 的做法是链式哈希：算一个 block 的 hash 时，把前一个 block 的 hash 也放进去。前面任何一个 token 不同，后面所有 block 的 hash 就都不同。下图把三种情况摆在一起：B 与 A 共享前缀（命中 + 分叉），C 只在第一个 token 上与 A 不同（全部未命中）：

![链式哈希：三个请求的命中与分叉](/img/in-post/kv-cache-memory-core-chained-hash-fork.svg)

**说明**：

1. **A 先算，写满的 block 登记进 hash 表**：Blk 0 的 hash 是 0xABC1，Blk 1 的 hash 由 0xABC1 和自己的 64 个 token 算出，是 0xDEF2，一路到 Blk 30。
2. **B 从链头逐个查**：B 第一次被调度时，Scheduler 调用 `get_computed_blocks()`，0xABC1 命中，0xDEF2 命中，……31 个全中，`ref_cnt` 各加 1，不复制。
3. **从 Blk 31 开始分叉**：里面有 system prompt 剩下的 16 个 token 和各自的用户输入。A 的是 "Hi"，B 的是 "Bye"，各用各的 block。B 省下了 1984 个 token 的计算和 31 个 block 的显存。
4. **C 只有第一个 token 不同**，后面再像也没用：链头变了，整条链都变了。

所以命中不是单个 block 的比对，而是从链头开始的一段连续匹配。

#### 1.2 hash 由三样东西算出

```python title="kv_cache_utils.py：hash_block_tokens 签名"
# vllm/v1/core/kv_cache_utils.py (签名照抄, 函数体简化)
def hash_block_tokens(
    hash_function: Callable[[Any], bytes],
    parent_block_hash: BlockHash | None,
    curr_block_token_ids: Sequence[int],
    extra_keys: tuple[Any, ...] | None = None,
) -> BlockHash:
    """链式哈希：当前 block hash = f(前一个 block 的 hash, 本 block token ids, 额外键)"""
    if not parent_block_hash:
        parent_block_hash = NONE_HASH  # 首 block 的哈希起点
    return BlockHash(
        hash_function((parent_block_hash, tuple(curr_block_token_ids), extra_keys))
    )
```

1. **前一个 block 的 hash**。第一个 block 没有前一个，用固定的起点 `NONE_HASH`。
2. **本 block 的 token id**。
3. **`extra_keys`**。有时 token 完全相同，KV 也不能共用，例如用了不同的 LoRA adapter。这些差别不在 token id 里，要另外放进来，由 `generate_block_hash_extra_keys()` 收集：

| 差别来自 | 放进 `extra_keys` 的内容 | 放进哪些 block |
|---|---|---|
| LoRA | adapter 的名字和路径 | 每个 block |
| 图片等多模态输入 | 输入内容的哈希，加上它在本 block 里的起始偏移 | 含有这份输入的 block |
| prompt embeds | 本 block embedding 的 SHA-256 | 每个 block |
| `cache_salt` | 请求带来的 salt | 只有第一个 block |

Table: extra_keys 里放什么

`cache_salt` 用来隔开不同的租户，不让他们互相命中，也就没法靠响应快慢去猜别人发过什么 prompt。它只放进第一个 block 就够了：链式哈希会把它带到后面每个 block。

> [!NOTE] hash 函数和起点怎样选
>
> - **hash 函数**由 `CacheConfig.prefix_caching_hash_algo` 指定，不是 Python 内建的 `hash()`。默认 `sha256`（pickle 序列化后取 SHA-256），可选 `sha256_cbor`、`xxhash`、`xxhash_cbor`。CBOR 两种的序列化结果可以跨进程、跨语言复现；xxhash 更快，但不是密码学哈希，多租户场景下碰撞的风险要自己权衡。
> - **起点 `NONE_HASH`**：用 `sha256`、`sha256_cbor` 时，由固定的种子 `"vllm-none-hash"` 算出，不同实例算出的 block hash 天然能对上，PD 分离和外部 KV 缓存不用额外配置。用 `xxhash`、`xxhash_cbor` 时，默认每个进程随机取一个，要跨进程对上，得设置相同的 `PYTHONHASHSEED`。
> - 起点默认是固定值，所以它起不到隔离租户的作用，隔离要靠上面的 `cache_salt`。

#### 1.3 什么时候算，什么时候登记

1. **请求创建时、每次追加 token 时，算 hash**。`get_request_block_hasher()` 返回的函数只为**写满**的 block 算，追加到 `request.block_hashes`。
2. **调度时，登记进 hash 表**。`allocate_slots()` 末尾的 `cache_blocks()` 把这一步算完后会写满的 block 登记进 `cached_block_hash_to_block`。没验证的 draft token 可能被拒绝，不登记。

登记的时候 KV 还没有算出来，后到的请求却已经能命中。这样不会读到空的 block：B 最早也是和 A 在同一次 forward 里，而每一层都是先把整个 batch 的 K、V 写进 cache，再算 attention。

> [!NOTE] 同一个 hash 可以挂多个 block
>
> 登记时不去重。同一个 hash 已经有 block 了，新写满的 block 照样登记，`BlockHashToBlockMap` 的一个键可以挂多个 block。源码注释给的理由是，已经分配的 block_id 不能变，block table 只追加。

### 2. 查找：`find_longest_cache_hit` 与两条容易忽略的规则

#### 2.1 从链头往后查，第一个没命中就停

请求第一次被调度时，Scheduler 调 `KVCacheManager.get_computed_blocks()`，经 Coordinator 落到 `FullAttentionManager.find_longest_cache_hit()`（单一注意力类型的模型由 `UnitaryKVCacheCoordinator` 直接转发）：

```python title="single_type_kv_cache_manager.py：全注意力的命中查找（简化）"
# FullAttentionManager.find_longest_cache_hit（简化）
computed_blocks = []
# !ref scan
for block_hash in block_hashes[: max_length // block_size]:
    cached = block_pool.get_cached_block(block_hash, kv_cache_group_ids)
    if not cached:
        # !ref stop
        break
    computed_blocks.append(cached)
hit_length = len(computed_blocks) * block_size
```

从链头往后逐 block 查 hash 表，[第一个 block 未命中就停](#stop)——链式哈希保证后面的 block 不可能再命中，所以这是 O(命中 block 数) 的扫描。[扫描上限](#scan) `max_length` 来自调用方，取值见下一小节。

#### 2.2 规则一：最后一个 token 一定要重算

`get_computed_blocks()` 传入的上限是 `request.num_tokens - 1`。哪怕整个 prompt 都在缓存里，最后一个 token 也要重新算一遍，因为采样下一个 token 要用它的 logits。

命中长度又必须对齐到 block，所以实际要重算的是最后一整个 block。例如 2048 个 token 的 prompt 和缓存完全一致：

1. 上限是 2048 − 1 = 2047。
2. 能命中 `2047 // 64 = 31` 个 block，1984 个 token。
3. 剩下 2048 − 1984 = 64 个 token 重算。

#### 2.3 规则二：命中的 block 也可能占用空闲容量

命中只是查表，还没有真正拿到 block。真正拿到，是在 `allocate_slots()` 确认容量够、调用 `touch()` 之后。

命中的 block 分两种：`ref_cnt > 0` 的有别的请求在用，加 1 就行；`ref_cnt` 为 0 的还躺在空闲队列里，把它摘走，空闲的 block 就少一个，和分配一个新 block 一样。所以要的容量是：

$$
\text{要的空闲 block} = \text{新 block 数} + \text{命中的 block 里 ref\_cnt 为 0 的个数}
$$

第三章那张 6 个 block 的图里，T4 就是这种情况：B 要 2 个新 block，命中的 block 1 也在空闲队列里，一共要 2 + 1 = 3 个，而空闲只有 1 个。这时 `allocate_slots()` 返回 `None`，请求留在 waiting 队列，命中的 block 一个都不 touch，下一轮可能已经被别人驱逐。

### 3. 一个走完的例子：五个请求与一段 system prompt

为了让表格放得下，取 `block_size = 4`，KV 池 9 个 block：block 0 是 null_block，可分配的是 1–8。system prompt `S` 正好 8 个 token、2 个写满的 block，它的两个 block hash 记作 `h1 = H(NONE_HASH, s1..s4)`、`h2 = H(h1, s5..s8)`。`3*` 表示 block 3 还挂着 hash。

| 时刻 | 事件 | 各请求的 block table | hash 表 | free_block_queue（head → tail） |
|---|---|---|---|---|
| t0 | 启动 | — | 空 | 1 2 3 4 5 6 7 8 |
| t1 | A 到达：S + a1 a2 a3，共 11 token<br/>查 h1 未命中<br/>分 3 个 block；`cache_blocks` 登记 2 个写满的 block | A：1 2 3 | h1→1<br/>h2→2 | 4 5 6 7 8 |
| t2 | A 继续 decode：第 12 个 token 写满 block 3，登记 h3A<br/>第 13 个 token 新分 block 4 | A：1 2 3 4 | + h3A→3 | 5 6 7 8 |
| t3 | B 到达：S + b1 b2，共 10 token<br/>上限 9 token → 最多查 2 个 block，h1、h2 都命中<br/>需 1 个新 block + 0 个空闲的命中 block，容量够<br/>touch block 1、2（ref_cnt 2），新分 block 5 | A：1 2 3 4<br/>B：1 2 5 | 不变 | 6 7 8 |
| t4 | A 完成，按 4 3 2 1 反序归还<br/>block 4 没有 hash → 插到 head<br/>block 3 有 hash → 追加到 tail<br/>block 1、2 还被 B 用（ref_cnt 1） | B：1 2 5 | 不变 | 4 6 7 8 3* |
| t5 | C 到达（A 那段对话的下一轮）：S + a1..a4 + c1，共 13 token<br/>h1 h2 h3A 全中，12 个 token 免算<br/>需 1 个新 block + 1 个空闲的命中 block（block 3）= 2 ≤ 5<br/>block 3 直接从链表里摘出（它此刻在 tail，摘哪一个 block 都是 O(1)）；新 block 取 head 的 block 4，它没有 hash，无需驱逐 | B：1 2 5<br/>C：1 2 3 4 | 不变 | 6 7 8 |
| t6 | B 完成（13 token，KV 写到第 12 个，block 5 已写满并登记 h3B）<br/>按 5 2 1 反序归还：block 5 追加到 tail，block 1、2 还被 C 用 | C：1 2 3 4 | + h3B→5 | 6 7 8 5* |
| t7 | D 到达：前缀完全不同的 14 token，要 4 个 block<br/>popleft 6 7 8 5*；分到 block 5 时摘掉 h3B<br/>`cache_blocks` 登记 D 的 3 个写满的 block | C：1 2 3 4<br/>D：6 7 8 5 | − h3B（被驱逐）<br/>+ hD1→6、hD2→7、hD3→8 | 空 |
| t8 | E 到达（B 那段对话的下一轮）：S + b1..b4 + e1，共 13 token<br/>h1、h2 命中，h3B 未命中<br/>还要 2 个新 block，空闲 0 → `allocate_slots` 返回 None，E 等待 | 不变 | 不变 | 空 |

Table: block_size 为 4 的 KV 池上，五个请求的 Prefix Cache 状态

{% include anim.html name="kv-cache-memory-core-prefix-walk-steps" title="五个请求走过 KV 池时，block table、hash 表与 free_block_queue 的逐步演示（block_size 为 4，可分配 block 1–8）" %}

**说明**：

1. **共享靠 `ref_cnt`，不复制**：t3 之后 block 1、2 被 A、B 同时持有，t5 之后被 B、C 同时持有，物理上始终只有一份。
2. **多轮对话天然命中**：C 是 A 那段对话的下一轮，它的前缀就是 A 的 prompt 加 A 的输出，A 的输出 block（block 3）在 A 完成后仍挂着 hash，于是 C 只算 1 个 token。
3. **没写满的 block 最先被重新分配**：A 的尾部 block 4 在 t4 被插到 head，t5 第一个被拿走，反正它不可能被命中，用掉它不损失任何缓存。
4. **驱逐不看「这个 block 以后还有没有用」**：block 5 是 t6 才释放的，是整条链表里最新的，但 t7 的 D 要 4 个 block 而空闲只有 4 个 block，它照样被拿走；t8 B 的下一轮 E 因此只能命中 2 个 block，而且连这 2 个 block 的命中都兑现不了——池子空了，E 只能等。

### 4. 驱逐顺序：LRU，且同一请求里链尾先走

第三章第 4 节和上面的例子已经走过这个顺序，合起来是三条：

| 哪些 block | 归还时排在哪 | 例子里的哪一步 | 为什么 |
|---|---|---|---|
| 没有 hash（没写满） | 队首，最先被分走 | t4 的 block 4 | 不可能被命中，用掉它不损失缓存 |
| 有 hash，先归还的 | 靠近队首 | t7 先取 6、7、8 | LRU：最久没用过的先走 |
| 有 hash，同一个请求一起归还的 | 链尾在前，链头在后 | t6 按 5 2 1 归还 | 丢链尾只损失最后几个 block；丢链头，后面的还在也查不到 |

Table: free_block_queue 的驱逐顺序

- **顺序由归还的一方决定**：`SingleTypeKVCacheManager.free()` 用 `reversed()` 把 block 交给 `free_blocks()`，队列本身不排序。
- **驱逐没有单独的线程**：`get_new_blocks()` 从队首取 block 时，由 `_maybe_evict_cached_block()` 顺手把它的 hash 从 `cached_block_hash_to_block` 里删掉。
- **权重更新后要整体清空**：RLHF 训练里很常见，旧的 KV 全部作废，要调 `reset_prefix_cache()`。除 null_block 之外的 block 都已归还时，它才会成功。

### 5. 代入例子：命中省下多少

2000 token 的 system prompt 是 31 个写满的 block。第一个请求跑完后它们都在缓存里，第二个请求带着同样的 system prompt 来，31 个 block 全部命中，只要算剩下的 2050 − 1984 = 66 个 token：

| | 第一个请求 | 第二个请求 | 省下 |
|---|---:|---:|---:|
| 要 prefill 的 token | 2050 | 66 | 1984（97%） |
| 这一步 prefill 至少要多久 | 37 ms | 5.3 ms | 约 32 ms |
| 新分配的 block | 33 | 2 | 31 |
| 每张卡新占的显存 | 82.5 MiB | 5 MiB | 77.5 MiB，8 张卡共 620 MiB |

Table: 2000 token 的 system prompt 命中后省下的计算和显存

时间按[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)的算法估：算 66 个 token 只要约 1.2 ms，但权重照样要读一遍，所以落在 5.3 ms。

在多租户服务里，一段 system prompt 往往被成百上千个请求共用，这些 block 始终只有一份。

### 6. 命中率为什么会塌

Prefix Cache 的收益完全取决于负载。vLLM 用 `vllm:prefix_cache_queries` / `vllm:prefix_cache_hits` 两个计数器统计命中的 token 数（被抢占后重新调度的请求单独计），再配合 `vllm:kv_cache_usage_perc` 看 KV 池的占用。命中率往下掉，常见的是下面五种原因。

#### 6.1 前缀的开头有会变的内容

链式哈希只认从第一个 token 开始的完全一致。把当前时间、请求 ID、用户名放在 system prompt 的开头，第一个 block 就各不相同，后面再长的公共部分也全部失效。拿 2000 个 token 的 system prompt 来说，时间写在第一行，31 个 block 一个也命不中；挪到末尾，31 个全中。

`cache_salt`、LoRA adapter 也会把同一段 token 分成互不命中的几份。这是有意的隔离，但会按租户数或 adapter 数摊薄命中率。

#### 6.2 轮流用的前缀比 KV 池大

LRU 遇到「按顺序轮流用」的负载，只要装不下，哪怕只差一份，也会一次都不命中：

![LRU 遇到轮转访问：装得下时第二轮起全部命中，多一份就一次也不命中](/img/in-post/kv-cache-memory-core-lru-cycle.svg)

下半张里，第 4 次放进 D，挤掉的是最久没用过的 A，而第 5 次要用的正是 A。

换成真实的大小。[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)的 Llama-3-70B / 8×H100，每卡的 KV 池有 20,480 个 block。一个 RAG 服务轮流引用 64 份文档做前缀，每份 32K 个 token：

1. 一份文档要 32,768 ÷ 64 = 512 个 block。
2. KV 池装得下 20,480 ÷ 512 = 40 份。
3. 要轮流用 64 份，装不下。命中率接近 0，而不是 40 ÷ 64 ≈ 60%。

#### 6.3 负载越高，留给缓存的 block 越少

缓存只能占用 `ref_cnt` 为 0 的 block。正在跑的请求持有的 block 越多，空闲队列越短，缓存 block 被新分配挤掉得越快。`kv_cache_usage_perc` 在 90% 时，能当缓存的只剩 10% 的 block。所以在最需要省 prefill 的高峰期，命中率反而最低。

#### 6.4 抢占，和不看前缀的多实例路由

- **抢占**：被抢占的请求 `num_computed_tokens` 归零、block 全部归还，恢复时能省多少，看那些 block 是否还没被驱逐。
- **多实例**：路由层按轮询或随机分请求时，同一段前缀的请求被打散到 N 个实例上，每个实例都要各自 prefill 一遍。怎样按前缀路由、怎样跨实例共享，见[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)。

#### 6.5 只能按整个 block 命中

- **没写满的 block 不进缓存**：2000 个 token 的 system prompt，最后 16 个每次都要重算。
- **最后一个 token 一定重算**：prompt 完全相同时，最后一整个 block 也要重算（[本章第 2 节](#2-查找find_longest_cache_hit-与两条容易忽略的规则)的规则一）。
- **太短的前缀命不中**：短于 64 个 token 的公共前缀，一个 block 都凑不满。`block_size` 越大，这几种损失越大。

## 五、混合 KV：一个模型里有几种注意力

到这里为止，默认了模型的每一层都要为每个 token 存一份同样形状的 K、V，从第一个 token 存到请求结束——Llama 系列确实如此。但越来越多的模型不是这样：

> **一个模型里各层要存的 KV 形状不同、存活时间也不同时，怎样在同一个 KV 池里管理它们，又能省下多少？[^q2]**

### 1. 各类层的 KV：形状与寿命

#### 1.1 六类层各存什么、留多少

| 层的类型 | 例子 | 每个 token 存什么 | 一个请求要留多少 | 由谁管理 |
|---|---|---|---|---|
| 全注意力 | Llama 全部层；Gemma-3 每 6 层中的 1 层 | K、V 各 `num_kv_heads × head_dim` | 全部 token，直到请求结束 | `FullAttentionManager` |
| 滑窗注意力 | Gemma-3 其余 5/6 的层（窗口 1024）；gpt-oss 的偶数层（窗口 128） | 同上 | 只有最近 w 个 token | `SlidingWindowManager` |
| chunked local attention | Llama 4 的局部层 | 同上 | 当前 chunk 内的 token | `ChunkedLocalAttentionManager` |
| MLA | DeepSeek-V2 / V3 | 一个 latent 向量（512 + 64 维） | 全部 token | `FullAttentionManager` |
| Mamba / 线性注意力 | Nemotron-H、Qwen3-Next 等混合模型的递归层 | 不按 token 存，每个请求一份固定大小的状态 | 一份状态，开 Prefix Cache 时再留少数检查点 | `MambaManager` |
| 跨层共享 | Gemma 3n 的后若干层复用前面某层的 KV | 不存 | — | 不单独管理，挂到目标层所在的组 |

Table: 各类注意力层的 KV 形状、寿命与 v0.35.0 的管理器

#### 1.2 spec 管一个 block 多大，manager 管留多久

vLLM 把「一个 block 有多大」和「一个 block 留多久」分成两件事，每一层各有一份（`vllm/v1/kv_cache_interface.py`）：

- **多大，由 spec 回答**。`AttentionSpec` 记着 `num_kv_heads`、`head_size`、`dtype`、`kv_quant_mode`，一层里一个 block 占一页，页大小是 `block_size × num_kv_heads × 2 × head_size × dtype 字节`（量化时公式略有变化，见第六章）。MLA 用 `MLAAttentionSpec`，没有那个 2；Mamba 用 `MambaSpec`，页大小由状态张量的形状决定，和 `block_size` 无关。
- **留多久，由 manager 回答**。`ManagerConfig` 指定这一层归哪个 manager 管，带上它的参数，例如滑窗的 `sliding_window`。

全注意力和滑窗的 spec 可以完全相同，区别只在 manager。同一个请求最多占多少 block，也由 manager 决定：

- 全注意力：`⌈max_model_len / block_size⌉` 个。
- 滑窗：`⌈(w − 1 + 在途 token 数) / block_size⌉ + 1` 个，与 `max_model_len` 无关。「+1」是因为窗口不一定从 block 边界开始。源码注释的例子是 `block_size` 为 4 时，4 个 token 的 `[CDEF]` 要占两个 block：`[XXCD][EF]`。

> [!NOTE] 跨层共享的层怎样处理
>
> 它们不产生 spec，KV cache 管理完全看不到；之后 `add_kv_sharing_layers_to_kv_cache_groups()`（`vllm/v1/worker/utils.py`）把它挂进目标层所在的组，attention 计算时读目标层的 KV。省下的就是这些层的全部 KV。

### 2. 分组：KV cache group 与页大小统一

#### 2.1 什么时候要分组，为什么每组层数要相同

各层留的 block 不同，一张 block table 就不够用了。`get_kv_cache_groups()`（`vllm/v1/core/kv_cache_planning.py`）把层分成若干个 KV cache group，每组一张 block table：

1. **所有层的管理方式相同**（Llama）：一个组。各层 KV head 数不同也不要紧，大小按层分别算。
2. **不同**（Gemma-3 的全注意力 + 滑窗）：先把每层的页大小统一，再由 `_get_kv_cache_groups_uniform_page_size()` 按「每组层数相同」切组。

每组的层数要相同，是因为所有组共用一个 `BlockPool`、一套 `block_id`。同一个 block 这会儿归全注意力组，过一会儿可能归滑窗组，所以它在每个组里占的字节数必须一样，也就是**每组层数相同、每层页大小相同**。

#### 2.2 Gemma-3-27B：62 层分成 7 组

![Gemma-3-27B 的 62 层分成 7 个 KV cache group，共用一个 KV 池](/img/in-post/kv-cache-memory-core-gemma-groups.svg)

**说明**：

1. **按管理方式分开**：第 5、11、…、59 层是全注意力，共 10 层；其余 52 层是窗口 1024 的滑窗。
2. **定每组的层数**：取层数最少的那一类，也就是 10。如果最多的一类不到最少的 1.5 倍，就取最多的那个数，免得空位太多。
3. **切组**：全注意力正好 1 组。滑窗切成 `⌈52 / 10⌉ = 6` 组，用 `layers[i::6]` 交错取层，每组 9、9、9、9、8、8 层，一共空 8 层。启动日志会警告 「Add 8 padding layers, may waste at most 15.38% KV cache memory」，15.38% 就是 8 / 52。
4. **叠在同一段显存上**：KV 池是一段连续显存，按层分成 10 段。每组的第 i 层都放在第 i 段，靠 `block_id` 错开，互不覆盖：block 41 归全注意力组，10 段都写；block 43 归滑窗组 5，只写 8 段，另外 2 段空着。

| 组 | manager | 层数 | 用到的段 |
|---|---|---:|---|
| 全注意力组 | `FullAttentionManager` | 10 | 0–9 |
| 滑窗组 1–4 | `SlidingWindowManager`（w = 1024） | 各 9 | 0–8 |
| 滑窗组 5–6 | 同上 | 各 8 | 0–7 |

Table: Gemma-3-27B 的 7 个 KV cache group 与各自用到的显存段

#### 2.3 各层页大小不同时，怎样统一

Gemma-3 的两种层 `num_kv_heads`、`head_dim`、`block_size` 都相同，页大小天然相等。不相等的模型，由 `unify_kv_cache_spec_page_size()` 处理：

- 页小的层，如果能整除最大的页，就把它的 `block_size` 放大到同样的字节数。页小一半的层，每个 block 装两倍的 token。
- 不能整除的注意力层，把页填充到最大（`page_size_padded`）。
- Mamba 层的页大小由状态形状决定，没法靠 `block_size` 调，就反过来：启动时 `Platform.update_block_size_for_backend()` 把注意力层的 `block_size` 调大到「注意力页 ≥ Mamba 页」，再把 Mamba 页填充到一样大，日志里会打印 「Setting attention block size to N tokens」。所以 Mamba 混合模型的 `block_size` 往往是几百甚至上千，而不是 64。

### 3. 一个请求在各组里怎么分 block

分好组之后，`HybridKVCacheCoordinator`（`vllm/v1/core/kv_cache_coordinator.py`）给每个组配一个 `SingleTypeKVCacheManager` 子类：全注意力和 MLA 用 `FullAttentionManager`，滑窗用 `SlidingWindowManager`，Mamba 用 `MambaManager`。`allocate_slots()` 的每一步对各组分别算要几个 block、分别分配，block 都从同一个 `BlockPool` 取。

各组的差别，在于 `allocate_slots()` 里调用的 `remove_skipped_blocks()`。它做两件事：

1. **问管理器，有多少个 token 以后不会再被 attention 读到**（`get_num_skipped_tokens()`）。全注意力返回 0，什么都不释放；滑窗返回 `num_computed_tokens − (w − 1)`。
2. **整个 block 都不会再被读到的，归还 KV 池**，block table 里的那一项换成 `null_block`。

![同一个请求在全注意力组和滑窗组里的 block table 随时间的变化](/img/in-post/kv-cache-memory-core-hybrid-block-tables.svg)

图里用 256 个 token 的窗口示意（Gemma-3 是 1024）。拿 T2 算一遍：

1. 已算 512 个 token，跳过 512 − (256 − 1) = 257 个。
2. 257 ÷ 64 = 4 余 1，整个被跳过的是前 4 个 block，也就是 5–8，换成 `null_block`。
3. 本步要写第 513 个 token，block table 一共 `⌈513 / 64⌉ = 9` 项，减去 4 个，实际持有 5 个。

所以全注意力组的 block table 随序列一直变长；滑窗组始终只持有窗口里的约 5 个 block。

被换下来的 block 走 `free_blocks()`，按第三章的规则排队：登记过 hash 的接到队尾，还能被命中；没登记的插到队首，最先被重新分走。哪些会登记，见下一节。

block table 本身的长度不变，第 i 项永远对应第 i 个 64 token，所以 Worker 照常按位置索引，`null_block` 不会被读到。

> [!NOTE] 在途的 token 不算「已算」
>
> 释放时看的是 `total_computed_tokens − num_in_flight_tokens`，也就是只按已经算完并确认的 token 释放。异步调度时上一步还在 GPU 上跑，它的窗口还要读这些 block；投机解码被拒的 token 也可能让位置回退。

### 4. 混合模型的 Prefix Cache 命中

#### 4.1 三类组各要哪些 block 在缓存里

要从位置 L 接着算：

- 全注意力组要 `[0, L)` 的每一个 block 都在缓存里，从左往右查，第一个未命中就停。
- 滑窗组只要 L 之前一个窗口的 block，即连续 `⌈(w − 1) / block_size⌉` 个，Gemma-3 是 `⌈1023 / 64⌉ = 16` 个。更早的用 `null_block` 占位。所以它**从右往左**查，找到第一段连续 16 个就停。
- Mamba 组只要 L 处的那一份状态，也从右往左找。

#### 4.2 各组怎样对齐到同一个长度

一个请求只能从一个位置接着算，所以各组要取一个都满足的 L。`HybridKVCacheCoordinator.find_longest_cache_hit()` 这样找：

1. 全注意力组先查，得到一个上界。
2. 其他组在上界以内查。
3. 谁把长度缩短了，就用新长度再查一遍其他组，直到不再变化。

#### 4.3 滑窗组只留两处的 block

每个位置都可能是后来请求的 L，但全留下来太占地方，而且大多数位置不会有人从那里接着算。默认（`prefix_cache_retention_interval` 为 0）只登记两处：

1. **prompt 的末尾**：再发一遍同样的 prompt，或者对话的下一轮，都从这里接着算。
2. **公共前缀的末尾**：发现有别的请求和自己在这里分叉，才补登记。

`prefix_cache_retention_interval` 可以改：设成正整数（`block_size` 的倍数），除了上面两处，每隔这么多 token 再留一个窗口；设成 `None`，每个写满的 block 都登记。留得越密，能接上的位置越多，占的缓存也越多。

#### 4.4 例子：公共前缀到第三个请求才命中

三个请求共用一段 2000 个 token 的 system prompt：

![滑窗组只留少数位置时，三个请求各命中多少](/img/in-post/kv-cache-memory-core-sliding-window-hit.svg)

**说明**：

- **A 只留下 prompt 末尾的一个窗口**：滑窗组登记 block 16–31，共 16 个。
- **B 的全注意力组命中 1984 个 token，合起来却是 0**：
  1. 全注意力组从左往右查，0–30 命中，31 不同，上界是 31 × 64 = 1984；
  2. 滑窗组在 1984 以内从右往左查，30、29、…、16 命中，连续 15 个，再往左的 15 没有登记，凑不满 16 个；
  3. 更左边也没有，滑窗组是 0，合起来就是 0。
- **B 没有白算**：查找时两组的结果不一样长，`get_computed_blocks()` 就把较长的那个位置记进 `shared_prefix_boundary`；B 算完后，`SlidingWindowManager.reachable_block_mask()` 会把这个位置之前的一个窗口也登记上。
- **从 C 开始，后面的请求都能命中**。所以混合模型的公共前缀要到第三个请求才见效，看命中率时要留意。

#### 4.5 滑窗组的缓存先被驱逐

滑窗组登记过的 block 还有一个弱点：请求还在跑，它们滑出窗口就先归还了，在 LRU 队列里排在全注意力组前面，显存紧张时先被驱逐。连续 16 个里只要缺一个，这个位置就接不上，尽管全注意力组的 31 个一个都没丢。

### 5. 算账：Gemma-3-27B 的一个 32K 请求

Gemma-3-27B 有 62 层：10 层全注意力，52 层滑窗，窗口 1024。每层 16 个 KV 头，`head_dim` 是 128，BF16。

#### 5.1 decode 时：3.0 GiB，不区分窗口要 15.5 GiB

请求的上下文有 32,768 个 token，正在写第 32,769 个。

1. **一页多大**：每个 token 每层 `2 × 16 × 128 × 2 B = 8 KiB`，一个 block 64 个 token，一页 512 KiB。
2. **全注意力组几个 block**：`⌈32769 / 64⌉ = 513` 个。
3. **滑窗组几个 block**：跳过的 token 有 32768 − (1024 − 1) = 31745 个，`31745 // 64 = 496`，前 496 个 block 已经归还，剩 513 − 496 = 17 个。
4. **一个 block 几页**：分组以后，每个 block 都是 10 页，也就是 5 MiB。如果不区分窗口（`--disable-hybrid-kv-cache-manager`），`unify_hybrid_kv_cache_specs()` 把滑窗层也按全注意力管理，62 层合成一个组，每个 block 62 页，也就是 31 MiB。滑窗层的**计算**仍只看窗口，但**显存**按全长分配。

两种管理方式放在一起：

| 量 | 不区分窗口<br/>（`--disable-hybrid-kv-cache-manager`） | 窗口感知（默认） |
|---|---:|---:|
| 全注意力 10 层 | 513 个 block × 10 页 = 2.5 GiB | 2.5 GiB |
| 滑窗 52 层 | 513 个 block × 52 页 = 13.0 GiB | 17 个 block × 52 页 = 442 MiB |
| 加上分组留下的空位 | 没有空位 | 6 组 × 17 个 block × 10 页 = 510 MiB |
| 合计 | 513 × 62 页 = 15.5 GiB | (513 + 6 × 17) × 10 页 = 3.0 GiB |
| 每 token 平均 | 497 KiB | 96 KiB |
| 15 GiB 的 KV 池能放几个 | 0.97（一个都放不下） | 5.0 |

Table: Gemma-3-27B 一个 32K 请求的 KV 占用，不区分窗口与窗口感知两种管理方式

- **省下来的几乎全是滑窗层**：52 层只为最近 1024 个 token 存 KV，这个请求的 KV 缩到 1/5.2。上下文越长，省得越多，4K 上下文时约 2.4 倍。
- **15 GiB 的 KV 池**按单张 80 GB 的 H100 估：BF16 权重约 55 GB，再去掉激活和 CUDA Graph。实际大小由 vLLM 预热后实测，以启动日志为准。不区分窗口时一个 32K 请求都放不下，启动时的显存检查会直接报错，要求调小 `max_model_len`。

> [!NOTE] gpt-oss-120b：全注意力和滑窗各一半
>
> 36 层里 18 层全注意力、18 层滑窗，窗口只有 128，每 token 每层 `2 × 8 × 64 × 2 B = 2 KiB`。长上下文下滑窗层几乎不占显存，每 token 的 KV 从 36 × 2 = 72 KiB 降到约 18 × 2 = 36 KiB，正好一半。

#### 5.2 读长 prompt 时：滑窗组要 273 个 block

读 prompt 时占得更多：滑窗组要同时持有「上一个窗口」和「已经排进去、还没算完的 token」。

1. 上一个窗口：1024 − 1 = 1023 个 token。
2. 在途的 token：在线服务每步最多 8192 个，async scheduling 默认打开，最多有两步在途，2 × 8192 = 16384 个。
3. 准入时按 `⌈(1023 + 16384) / 64⌉ + 1 = 273` 个 block 检查，是 decode 时 17 个的 16 倍。

所以长 prompt 的准入门槛，比它 decode 时的实际占用高得多。

### 6. 代价与开关

混合管理器不是没有代价：

1. **分组填充**：Gemma-3-27B 的滑窗组每个 block 空 1–2 页，滑窗部分最多 15% 的显存是空的。
2. **有的功能不支持**：decode context parallel 不支持滑窗组。命中查找要让多组对齐，也更慢。
3. **KV connector 要支持 HMA**：PD 分离、CPU offload 的 connector 如果没有实现 `SupportsHMA`，`VllmConfig` 会自动关掉混合管理器（HMA，hybrid KV cache manager）并打警告——滑窗模型照样能跑，只是退回上面左列的显存占用；Nemotron-H 这类 Mamba 混合模型则必须有 HMA，直接启动失败。
4. **Mamba 的 block 要清零**：`KVCacheConfig.needs_kv_cache_zeroing` 在有 Mamba 层或混合精度 KV 时为真，新分配的 block 要先清零。

开关是 `--disable-hybrid-kv-cache-manager`：默认 `None`，由 vLLM 按平台、KV connector 和模型自动决定；显式设成 `False` 而配置又不支持时会报错。

## 六、KV Cache 还能更小吗：结构与数值

前面几章都是在「已经要存这么多」的前提下管好显存。这一章换个方向：本来要存的量能不能更少，每个元素能不能更小。三个层面互不冲突，可以叠加：

| 层级 | 手段 | 解决的问题 |
|------|------|-----------|
| 系统管理层 | PagedAttention、Prefix Cache、混合 KV 管理 | 已经要存这么多，**显存怎么管才不浪费** |
| 模型架构层 | MQA / GQA / MLA、滑窗与跨层共享 | **本来到底需要存多少** |
| 数值层 | FP8 / INT8 / FP4 量化 | 每个 KV 元素**占几个字节** |

Table: KV Cache 瘦身的三个层级

### 1. GQA / MQA：模型结构级 KV Cache 瘦身

KV Cache 的大小与 KV head 数量成正比。Grouped-Query Attention (GQA) 和 Multi-Query Attention (MQA) 通过减少 KV head 数来缩减 KV Cache：

以 8 个 Query head 为例，三种变体的差别只在于**几个 Q head 共享一份 K/V**：

| 变体 | Q heads | K/V heads | 每 token 每层 KV 大小 | 相对 MHA |
|---|---|---|---|---|
| **MHA** | 8 | 8（一对一） | `2 × 8 × d` 个元素 | 100% |
| **GQA** | 8 | 2~4（分组共享） | `2 × G × d` 个元素 | 1/4 ~ 1/2 |
| **MQA** | 8 | 1（全部共享） | `2 × 1 × d` 个元素 | 1/8 |

Table: MHA、GQA 与 MQA 的 KV 大小

![MHA / GQA / MQA 的 Q 与 K/V 头对应](/img/in-post/kv-cache-memory-core-mha-gqa-mqa-heads.svg)

代价是表达能力：K/V head 越少，KV Cache 越小，但模型区分不同注意力模式的自由度也越低。GQA 是两者之间的折中，Llama 3 全系都用它。

| 模型 | 注意力类型 | num_heads | num_kv_heads | KV Cache 比例 |
|------|-----------|-----------|-------------|--------------|
| GPT-3 175B | MHA | 96 | 96 | 100% |
| Llama 3 70B | GQA | 64 | 8 | 12.5% |
| Llama 3 8B | GQA | 32 | 8 | 25% |
| Falcon 7B | MQA | 71 | 1 | 1.4% |
| DeepSeek V3 | MLA | 128 | - | ~2%（存 576 维 latent，相对 128 头 × 128 维的 MHA） |

Table: 主流模型的注意力类型与 KV Cache 比例

### 2. MLA：从 KV Cache 到 Latent Cache

#### 2.1 存一个 576 维的 latent，不存 K 和 V

DeepSeek V2/V3 提出的 Multi-head Latent Attention (MLA) 是一种更激进的 KV Cache 压缩方案。它不存储完整的 K、V 张量，而是存储一个低维的 latent 向量：

| | 传统 MHA / GQA | MLA（DeepSeek） |
|---|---|---|
| 存的是什么 | `K [Hkv, d]` + `V [Hkv, d]` | `c_kv [kv_lora_rank]` + `k_pe [qk_rope_head_dim]` |
| 每 token 每层 | `2 × Hkv × d × sizeof(dtype)` | `(kv_lora_rank + qk_rope_head_dim) × sizeof(dtype)` |
| 实例 | Llama-70B（GQA-8）：`2×8×128×2B` = **4 KiB** | DeepSeek V3：`(512+64)×2B` ≈ **1.1 KiB** |

Table: MHA / GQA 与 MLA 的对比

表里的 576 维分两部分：

- **`c_kv`，512 维**：由 hidden 压缩出来，K 和 V 的内容都从它还原。
- **`k_pe`，64 维**：带位置信息的一小段 K，所有头共用，不压缩，单独存。

> [!NOTE] 位置信息为什么要单独存
>
> RoPE 按 token 的位置旋转 K。如果旋转夹在 query 和还原矩阵之间，下一小节的两个矩阵就没法预先乘到一起。所以 DeepSeek-V2 把 K 拆成两段，只让 `k_pe` 这一小段带 RoPE，`c_kv` 不带（论文 2.1.3 节，Decoupled RoPE）。算分数时，两段各自点积，再加起来。

最直接的用法分两步——**存的时候压缩，用的时候还原**：

```mermaid
%% 图：MLA 的两步：Prefill 时经 kv_a_proj 压成低维 latent 存进 KV Cache，Decode 时经 kv_b_proj 还原全维 K、V
graph LR
    subgraph E["编码（Prefill）"]
        H[hidden] -->|kv_a_proj| C["c_kv（低维 latent）"] --> KV[("<b>KV Cache</b><br/>只存 latent")]
    end
    subgraph D["解码（Decode，朴素做法）"]
        KV2[("KV Cache")] --> C2[c_kv] -->|kv_b_proj| KVF["K, V（恢复全维）"] --> AT[Attention]
    end
    
    %% 关键：表达 KV Cache 的传递，完美解决排版问题
    KV -.->|读取/复用| KV2
```

#### 2.2 吸收：不还原，也能算出一样的分数

朴素做法的问题是：**每一步 Decode 都要把全部历史 token 的 latent 还原成全维的 K、V**。显存是省了，每步要算、要读写的反而更多。

DeepSeek 的办法叫「吸收」（Absorbing）：把还原矩阵 $$W_{uk}$$ 乘到 query 这一边。分三步看：

1. 分数是 query 和 key 的点积，$$q_t = W_q h_t$$，$$k_s = W_{uk} c_s$$。
2. 代进去，用矩阵乘法的结合律换一个先后顺序：

   $$
   q_t^\top k_s = q_t^\top (W_{uk}\, c_s) = (W_{uk}^\top q_t)^\top c_s
   $$

3. 左边是先还原 $$c_s$$，每个历史 token 都要做；右边是先算 $$q_{\text{latent}} = W_{uk}^\top q_t$$，只有新 token 要做，然后直接和缓存里的 $$c_s$$ 点积。

![MLA 的朴素做法与吸收：还原矩阵乘在历史 token 上，还是乘在新 token 的 query 上](/img/in-post/kv-cache-memory-core-mla-absorb.svg)

V 这一侧同理。V 要按权重 $$a_s$$ 加权求和，还原矩阵可以提到求和外面：$$\sum_s a_s\, W_{uv} c_s = W_{uv} \sum_s a_s\, c_s$$。先在 512 维上求和，最后只还原一次，而且 $$W_{uv}$$ 可以并进输出投影 $$W_o$$。

这样 Decode 时从 KV Cache 读的只有 latent，不再还原历史 token 的 K、V（见 [DeepSeek-V2 论文](https://arxiv.org/abs/2405.04434) 2.1.2 节）。

#### 2.3 压缩了多少

每个 token 每层，BF16：

| | 算式 | 大小 |
|---|---|---:|
| 同样 128 个头的 MHA | `2 × 128 × 128 × 2 B` | 64 KiB |
| Llama 式的 GQA-8 | `2 × 8 × 128 × 2 B` | 4 KiB |
| MLA | `(512 + 64) × 2 B` | 1.1 KiB |

Table: DeepSeek V3 的 MLA 与 MHA、GQA-8 的每 token 每层 KV 大小

MLA 是 GQA-8 的约 1/3.6，是同规模 MHA 的约 1/57。

> [!NOTE] vLLM 把 latent 当成一种特殊的 KV
>
> vLLM 里 MLA 层是 `MLAAttention`（`vllm/model_executor/layers/attention/mla_attention.py`，模型侧经 `vllm/model_executor/layers/mla.py` 的 `MultiHeadLatentAttentionWrapper` 接入）。它的 `get_kv_cache_config()` 给出的规格是 `MLAAttentionSpec(num_kv_heads=1, head_size=576)`：只有 1 个头、576 维、K 和 V 不分开，页大小是 `block_size × 576 × dtype 字节`，没有全注意力公式里那个 2。这一层由 `FullAttentionManager` 管理，所以分页、Prefix Cache、驱逐都和普通模型完全一样，变的只是每页的字节数。

### 3. KV 量化：每个元素占几个字节

GQA 和 MLA 要改模型、要重新训练；量化 KV 不改模型，只改存法。问题是：

> **把 KV 存成 FP8 能多装多少请求，scale 从哪来、哪些后端支持，代价是什么？[^q3]**

#### 3.1 v0.35.0 能选的 `kv_cache_dtype`

`--kv-cache-dtype` 的取值定义在 `vllm/config/cache.py` 的 `CacheDType`，`vllm/v1/kv_cache_interface.py` 的 `get_kv_quant_mode()` 再把字符串映射成后端分派用的 `KVQuantMode`：

| `kv_cache_dtype` | `KVQuantMode` | 每元素 | scale 的粒度与来源 |
|---|---|---|---|
| `auto` / `bfloat16` / `float16` | `NONE` | 2 B | 无（`auto` 跟模型 dtype 走） |
| `fp8` / `fp8_e4m3` / `fp8_e5m2` | `FP8_PER_TENSOR` | 1 B | 每层一对标量 `k_scale` / `v_scale`，从 checkpoint 读，没有就是 1.0 |
| `fp8_per_token_head` / `int8_per_token_head` | `*_PER_TOKEN_HEAD` | 1 B | 每个 token 的每个 KV 头一个 scale，写 cache 时在 kernel 里动态算 |
| `int4_per_token_head` | `INT4_PER_TOKEN_HEAD` | 0.5 B | 同上，两个 int4 打包进一个字节 |
| `nvfp4` / `nvfp4_4over6` | `NVFP4` | 约 0.56 B | FP4 数据 + 每 16 个元素一个 FP8 scale；`4over6` 为每 16 个元素在两种 scale 里挑误差小的 |
| `turboquant_*` / `octave_*` / `ultraquant_4bit` | 各自的模式 | 3–4 bit 级 | 各有专用的 attention 后端，`turboquant_*` 和 `octave_*` 先做 Hadamard 旋转再量化 |
| `fp8_ds_mla` / `nvfp4_ds_mla` | MLA 专用布局 | 每 token 656 B / 352 B | DeepSeek 稀疏 MLA 的自定义格式 |

Table: v0.35.0 的 kv_cache_dtype 取值、每元素字节与 scale 来源

CUDA 上 `fp8` 就是 `fp8_e4m3`。E4M3 有 3 位尾数、最大值 448，E5M2 只有 2 位尾数但范围大得多；KV 的数值范围不大，精度更要紧，所以默认用 E4M3。硬件厂商还可以用 `register_kv_cache_dtype()` 注册自己的格式。所有 FP8 格式在张量层面都存成 `torch.uint8`（`STR_DTYPE_TO_TORCH_DTYPE`），kernel 读的时候再按 FP8 解释。

#### 3.2 scale 起什么作用

E4M3 只有 8 位，能表示的最小非零数约 0.002，最大 448。写入时先除以 scale，取最近的 E4M3 存下来；读取时再乘回 scale。为的是把这一层的数挪进能表示的范围。拿 5 个数走一遍（数值为示意）：

![5 个 BF16 数存成 E4M3 再读回来，scale 为 1.0 与 0.02 的对比](/img/in-post/kv-cache-memory-core-fp8-values.svg)

**说明**：

- **范围以内的数，误差和 scale 关系不大**：3 位尾数决定了单个数最多差约 6%，两种 scale 下都是百分之几。
- **范围以外的数，全看 scale**：0.0007 太小，scale 为 1.0 时存成了 0。scale 为 0.02 时，0.0007 ÷ 0.02 = 0.035，存成最近的 0.03516，读回来 0.03516 × 0.02 ≈ 0.0007，就保住了。反过来，超过 448 的数会被截到 448。

#### 3.3 scale 从哪来、存在哪

| | 按张量（`fp8*`） | 按 token × 头（`*_per_token_head`） |
|---|---|---|
| 几个 scale | 每层一对标量，K、V 各一个 | 每个 token 的每个 KV 头一对 |
| 从哪来 | checkpoint，没有就是 1.0 | 写 cache 时由 kernel 现算 |
| 存在哪 | 跟着模型权重走，不占 KV 池 | 放在 KV 旁边，占 KV 池 |

Table: 两种 scale 的来源与存放位置

**1、按张量。**

`vllm/model_executor/layers/quantization/kv_cache.py` 的 `BaseKVCacheMethod` 给每个 attention 层建 `k_scale`、`v_scale`（还有 `q_scale`、`prob_scale`），初值 −1 表示「没加载到」。`process_weights_after_loading()` 的规则：

1. checkpoint 里有 `k_scale`、`v_scale`：直接用；只有一个合并的 `kv_scale` 时，K、V 用同一个值。
2. 都没有：用 1.0，并打警告 「Using KV cache scaling factor 1.0 for fp8_e4m3」。scale 为 1 就是把 BF16 的值直接舍入成 E4M3：KV 的值通常远小于 448，不会被截断，但很小的数会变成 0。
3. scale 必须是标量，否则报错 「Only support per-tensor scaling factor for fp8 KV cache」。

写入时 `reshape_and_cache_flash()` 拿 `layer._k_scale` / `_v_scale` 把 K、V 除以 scale 再存；读取时 FlashAttention 把它们作为 `k_descale` / `v_descale` 传进 kernel，在 kernel 内反量化，显存里从头到尾都是 1 字节。

**2、按 token × 头。**

scale 在写 cache 时动态计算，checkpoint 里的 scale 一律不用。每个 token 的每个 KV 头，K 后面跟一个 float32 的 scale，V 后面也跟一个，所以显存从 KV 池里出。Llama-3-70B TP8 每卡 1 个 KV 头：每 token 每层数据 `2 × 128 × 1 B = 256 B`，scale `2 × 4 B = 8 B`，多 3%。

#### 3.4 哪些后端支持

| 后端 | 支持的量化 KV | 条件 |
|---|---|---|
| FlashAttention | `fp8`、`fp8_e4m3` | Hopper（SM90）用 FA3，Blackwell（SM100）用 FA4；不支持 `fp8_e5m2`（`flash_attn_supports_kv_cache_dtype()`） |
| FlashInfer | `fp8`、`fp8_e4m3`、`fp8_e5m2`、`nvfp4`、`nvfp4_4over6` | — |
| Triton | `fp8`、`fp8_e4m3`、`fp8_e5m2`、三种 `*_per_token_head` | — |
| MLA 后端（FlashMLA、CUTLASS MLA、FlashInfer MLA、Triton MLA） | `fp8`、`fp8_e4m3` | — |

Table: v0.35.0 主要 attention 后端的 supported_kv_cache_dtypes

每个后端类的 `supported_kv_cache_dtypes` 列出它接受的取值，后端选择时不匹配的直接排除。所以 per-token-head 量化只能走 Triton 后端；在 H100 上用默认的 FlashAttention 时，能选的只有 E4M3 按张量量化。FlashAttention 的 FP8 路径连 query 也一起量化（没有 `q_scale` 时用 `k_scale` 代替，会打警告），attention 的乘法在 FP8 上做。

#### 3.5 算账：Llama-3-70B / 8×H100 能多装多少

沿用[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)的例子。每卡留给 KV 多少由 vLLM 实测：装好权重、跑完预热和 CUDA Graph 捕获以后，量一下还剩多少显存，其余都给 KV 池（`gpu_memory_utilization` 在 CUDA 上通常默认就是 1.0）。实际大小看启动日志，这里仍按约 50 GiB 算。TP8 下每卡只有 1 个 KV 头，每 token 每卡 40 KiB（BF16）或 20 KiB（FP8），每个 block 64 个 token，即 2.5 MiB 或 1.25 MiB：

| 场景 | BF16 | FP8（E4M3） |
|---|---:|---:|
| 每卡 KV 池 | 20,480 个 block，131 万 token | 40,960 个 block，262 万 token |
| 2,350 token 的请求（37 个 block）能并发几个 | 553 | 1,107 → 被 `max_num_seqs` 的默认值 1,024 截住 |
| 8K 上下文（128 个 block） | 160 | 320 |
| 32K 上下文（512 个 block） | 40 | 80 |

Table: Llama-3-70B / 8×H100 每卡 50 GiB KV 池在 BF16 与 FP8 下的并发上限

- 8K、32K 两行按 KV 池的 block 总数直接整除，没有扣掉 null_block 和生成部分。
- `max_num_seqs` 在 80 GB 级、非 A100 的卡上默认 1,024，见 `vllm/engine/arg_utils.py` 的 `get_batch_defaults()`。

容量翻倍只是一半收益。Decode 受带宽限制，[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)算过 Batch=256 时每步要读 24 GB 的 KV、已经超过权重本身；KV 减半，这部分读取也减半，长上下文、大 batch 的 decode 每步时间跟着下降。

把这一章的两种手段叠起来，Llama-3-70B 每个 token 的 KV（80 层、8 张卡合计）是：

1. 64 个头的 MHA、BF16：`2 × 64 × 128 × 2 B × 80 = 2.5 MiB`。
2. 换成 GQA-8，头数是 1/8：320 KiB。
3. 再存成 FP8，每个元素减半：160 KiB。

一共缩小 16 倍。

#### 3.6 代价与相互影响

1. **精度**：K 的误差直接进入 $$q^\top k$$，softmax 的指数会放大 logit 之间的差，长上下文时被加权平均的 token 越多，误差越难预料；V 的误差只是线性地混进输出。按张量的 FP8 用一个标量覆盖整层所有 token 和头，某些头的离群值会挤占其他头的精度。scale 为 1.0 时（checkpoint 没给）风险最大，上线前要在自己的评测集上对比。`--kv-cache-dtype-skip-layers` 可以让指定层（按层号，或 `sliding_window` 这类注意力类型）保持原精度，代价是混合精度的 KV 池：页大小要对齐、新 block 要清零（`KVCacheConfig.has_mixed_precision_kv_cache`）。
2. **Prefix Cache**：block hash 不包含 dtype，因为一个实例里所有 block 的 dtype 相同，命中的 block 直接可用；量化只是让同样的显存能多缓存一倍的前缀。但改了 `kv_cache_dtype` 的实例之间不能共享缓存的 KV。
3. **PD 分离**：NIXL connector 握手时比对的兼容性哈希（`compute_nixl_compatibility_hash()`）把 `cache_dtype` 算了进去，`enforce_handshake_compat` 默认开启，Prefill 和 Decode 两端的 `kv_cache_dtype` 必须一致；一致时每个请求要传的字节数减半。
4. **Offload**：存到 CPU 的是 block 的原始字节，FP8 的 block 在 CPU 上也只占一半，PCIe 搬运量同样减半。

### 4. 还是放不下：重算，或者从别处取回

显存满了，block 就要离开。vLLM 在两个场合的处理不同：

- **抢占**：`Scheduler._preempt_request()` 归还全部 block，把 `num_computed_tokens` 置零，恢复时重算。归还的 block hash 还在，大部分前缀仍能命中，实际重算的很少；
- **前缀驱逐**：默认直接丢弃。设置 `--kv-offloading-size` 后，block 在 CPU 内存里还有一份副本，被驱逐之后能取回来，不必重算。这要求 connector 支持混合 KV（第五章第 6 节），否则滑窗模型会退回不区分窗口的显存占用。

副本还可以放到磁盘或别的机器。每一层取回要多久、什么时候不如重算、多个实例怎样共享，见[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)。

<details markdown="1">
<summary><b>📂 本章源码导航</b></summary>

**KV Cache 与 PagedAttention**

| 想看什么 | 从哪开始 |
|---|---|
| **block 的分配与释放（核心）** | `vllm/v1/core/kv_cache_manager.py` → `KVCacheManager.allocate_slots()`、`get_computed_blocks()`、`free()` |
| 物理 KV 池、null_block、LRU 驱逐、Prefix Cache 注册 | `vllm/v1/core/block_pool.py` → `BlockPool.get_new_blocks()`、`free_blocks()`、`touch()`、`cache_full_blocks()`；`BlockHashToBlockMap` |
| 空闲队列、block 元数据 | `vllm/v1/core/kv_cache_utils.py` → `FreeKVCacheBlockQueue`、`KVCacheBlock` |
| block hash、`extra_keys`、`NONE_HASH` | `vllm/v1/core/kv_cache_utils.py` → `hash_block_tokens()`、`generate_block_hash_extra_keys()`、`get_request_block_hasher()`、`init_none_hash()` |
| 命中查找、各类层的 block 管理 | `vllm/v1/core/single_type_kv_cache_manager.py` → `FullAttentionManager`、`SlidingWindowManager`、`MambaManager` 的 `find_longest_cache_hit()` / `remove_skipped_blocks()` |
| 多组协调 | `vllm/v1/core/kv_cache_coordinator.py` → `get_kv_cache_coordinator()`、`UnitaryKVCacheCoordinator`、`HybridKVCacheCoordinator.find_longest_cache_hit()` |
| 各类 KV spec、manager 配置、量化模式 | `vllm/v1/kv_cache_interface.py` → `KVCacheSpec` 及其子类、`ManagerConfig`、`KVCacheLayerConfig`、`KVQuantMode`、`KVCacheConfig` |
| 分组与页大小统一 | `vllm/v1/core/kv_cache_planning.py` → `get_kv_cache_groups()`、`unify_kv_cache_spec_page_size()`、`_get_kv_cache_groups_uniform_page_size()`、`get_kv_cache_config_from_groups()` |
| Mamba 混合模型的 block 大小对齐 | `vllm/platforms/interface.py` → `Platform.update_block_size_for_backend()` |
| MLA 层 | `vllm/model_executor/layers/attention/mla_attention.py` → `MLAAttention.get_kv_cache_config()` |
| KV 量化的 scale | `vllm/model_executor/layers/quantization/kv_cache.py` → `BaseKVCacheMethod` |
| 各后端支持的 KV dtype | `vllm/v1/attention/backends/*.py` → `supported_kv_cache_dtypes` |
| 相关配置 | `vllm/config/cache.py` → `CacheConfig`（`block_size`、`cache_dtype`、`enable_prefix_caching`、`prefix_caching_hash_algo`、`prefix_cache_retention_interval`、`kv_offloading_size`） |

Table: KV Cache 与 PagedAttention 源码导航

</details>

## 七、本文小结

- 请求的最终长度在到达时未知，按最坏情况预留连续显存会造成大量内部碎片，有效数据可能不到三成。
- PagedAttention 把 KV Cache 切成固定大小的 block，用多少申请多少、block 间不要求相邻——这就是操作系统虚拟内存分页在推理系统中的重现；vLLM 中对应 `KVCacheManager`、`BlockPool`、`KVCacheBlock` 与 Block Table 这组数据结构，block 0 是永不分配的 null_block。
- 一次请求的 KV 生命周期是：Prefill 批量写入 → Decode 逐 slot 追加 → 完成或被抢占时归还；block 只有"写满"才会进入 Prefix Cache，所以复用粒度是 `block_size` 而不是单个 token。
- Prefix Cache 用链式哈希做键（`extra_keys` 隔离 LoRA、多模态、`cache_salt`），从链头逐 block 查到第一个未命中为止，命中上限是 `num_tokens - 1`；命中的 block 若还在空闲队列里，要算进本次分配的容量。空闲 block 按 LRU 排队、同一请求的链尾先走，驱逐是分配时顺手做的。前缀不稳定、工作集超过 KV 池、高负载、抢占与多实例、整个 block 粒度，都会让命中率塌下去。
- 混合模型里各层的 KV 寿命不同：vLLM 把层分成层数相同、页大小相同的 KV cache group，共用一个 KV 池；滑窗组每步把窗口外的 block 换成 null_block 归还，默认只在 prompt 末尾和公共前缀末尾留下可命中的 block。Gemma-3-27B 的 32K 请求因此从 15.5 GiB 降到约 3 GiB；代价是分组填充、部分功能不支持，以及 KV connector 必须支持 HMA。
- 让 KV Cache 更小有三个正交层面：系统管理层（分页、Prefix Cache、混合 KV 管理）、模型架构层（MQA / GQA / MLA）、数值层（KV 量化）。H100 默认的 FlashAttention 后端只支持 E4M3 按张量量化，scale 是每层一对标量；Llama-3-70B 换成 FP8 后每卡并发上限翻倍，PD 两端的 `kv_cache_dtype` 必须一致。
- 显存不够时 vLLM 抢占用重算；CPU 层是 Prefix Cache 的二级缓存，不是抢占时的换出目的地（[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)）。

## 八、自测

1. `block_size` 为 64、Llama-3-70B TP8：一个 block 多大？一个 2050 token 的请求要几个 block、最后一个 block 浪费多少？

   <details markdown="1"><summary>答案</summary>

   每卡每 token 320 KiB / 8 = 40 KiB，一个 block 2.5 MiB；$$\lceil 2050 / 64 \rceil = 33$$ 个 block，最后一个只用 2 格、空 62 格。分页后每个请求最多浪费不到一个 block，不是整个最大长度。

   </details>

2. Prefix Cache 的键为什么是“链式哈希”而不是本 block token 的哈希？`cache_salt` 为什么只加在第一个 block 上？

   <details markdown="1"><summary>答案</summary>

   同样的 64 个 token 在不同前缀之后的 K、V 不同（attention 依赖全部前文），只有“前缀完全相同”的 block 才能复用；链式哈希 = hash(前一个 block hash, 本 block token, extra_keys)，天然编码了整个前缀。`cache_salt` 进了第一个 block 的哈希，就会沿链传到后面每个 block，加一次就隔离了整条链。

   </details>

3. 2000 token 的 system prompt + 50 token 用户问题，第二个请求命中多少个 block、还要 prefill 多少 token？如果第二个请求和第一个的 2048 token prompt 一字不差呢？

   <details markdown="1"><summary>答案</summary>

   第一种：31 个写满的 block 命中，即 1984 个 token，还要 prefill 66 个：system prompt 剩下的 16 个，加上用户的 50 个。第二种：命中上限是 `num_tokens - 1 = 2047`，也只能命中 31 个 block，最后一整个 block 的 64 个 token 重算，因为要算出最后一个 token 的 logits。

   </details>

4. 请求完成时它的 block 按什么顺序回到空闲队列？一个新请求命中了 3 个 block、其中 1 个 block 已在空闲队列里，还需要 2 个新 block，空闲队列只剩 2 个 block，能调度吗？

   <details markdown="1"><summary>答案</summary>

   反序归还：链尾的 block 先进队列、先被驱逐；没写满、没 hash 的 block 直接插到队首。第二问不能：命中但 `ref_cnt == 0` 的 block 也要从空闲队列里摘走，所需容量是 2 + 1 = 3 > 2，`allocate_slots` 返回 None，请求留在 waiting，命中的 block 不被 touch。

   </details>

5. Gemma-3-27B（62 层、5 滑窗 : 1 全注意力、窗口 1024、每 token 每层 8 KiB）：vLLM 把它分成几个 KV cache group？一个 32K 请求在 decode 时，滑窗组和全注意力组各占多少个 block，总共多少显存？

   <details markdown="1"><summary>答案</summary>

   7 组：10 层全注意力 1 组，52 层滑窗按每组 10 层切成 6 组（9、9、9、9、8、8 层，空 8 层）。全注意力组 513 个 block，每个滑窗组 17 个；每个 block 10 页 × 512 KiB = 5 MiB，共 (513 + 102) × 5 MiB ≈ 3.0 GiB，不区分窗口时是 15.5 GiB。

   </details>

6. Llama-3-70B / 8×H100，每卡约 50 GiB 留给 KV：8K 上下文的请求在 BF16 和 FP8 下各能并发几个？用默认的 FlashAttention 后端开 `--kv-cache-dtype fp8`、checkpoint 里没有 KV scale，会发生什么？

   <details markdown="1"><summary>答案</summary>

   每卡每 token 40 KiB → 20 KiB，KV 池 20,480 → 40,960 个 block；8K 请求 128 个 block，并发 160 → 320。FlashAttention 在 H100 上走 FA3，只支持 E4M3 按张量量化；没有 scale 时 `k_scale = v_scale = 1.0` 并打警告，很小的数会变成 0，上线前要在评测集上对比。

   </details>

[^q0]: **放在哪里**：按 block 放。请求到达时不知道它会生成 300 还是 20K 个 token，按最坏情况预留连续显存会让有效数据不到三成；PagedAttention 把每个请求的 KV 切成固定大小（`block_size`，默认 64 个 token）的 block，用多少申请多少、block 之间不要求相邻——`KVCacheManager` 管每个请求的 block 列表、`BlockPool` 管空闲 block 与引用计数、Block Table 是逻辑 block 到物理 block 的映射，attention kernel 经它查地址（[第二章](#二pagedattention-的数学本质与源码实现)）。**如何复用**：Prefix Cache——block 写满才进缓存，用链式哈希（前一个 block 的哈希 + 本 block token + extra_keys）做键、`ref_cnt` 让多个请求共享同一物理 block；2000 token 的 system prompt 里有 31 个写满的 block，第二个请求全部命中，只要算 66 个 token（[第四章](#四prefix-cache命中怎么找谁先被驱逐)）。混合模型里各层寿命不同，滑窗层只留窗口里的 block（[第五章](#五混合-kv一个模型里有几种注意力)）。**何时释放**：Prefill 批量写入 → Decode 每步追加一个 slot、block 满了再申请 → 完成或被抢占时反序归还；`ref_cnt` 为零的 block 进空闲队列、仍可被后来者命中，直到被分配时顺手驱逐（[第三章](#三一个-kv-block-的完整生命周期分配写入读取归还)）。让 KV 更小还有结构（GQA / MLA）和数值（FP8）两层，显存不够时 V1 用重算而不是换出（[第六章](#六kv-cache-还能更小吗结构与数值)）。
[^q1]: **怎么找**：请求侧在 token 追加时为每个写满的 block 算链式哈希，`find_longest_cache_hit` 从链头逐 block 查 `cached_block_hash_to_block`，第一个 block 未命中就停；上限是 `num_tokens - 1`，所以 prompt 完全相同时最后一整个 block 也要重算。命中的 block 若 `ref_cnt == 0`（还在空闲队列里），要和新 block 一起算进容量，容量不够就整个请求等待、不 touch。**先丢哪些**：空闲队列按 LRU 排序，同一请求归还的 block 链尾在前（`free()` 用 `reversed()`），没 hash 的 block 直接插到队首；驱逐发生在 `get_new_blocks()` 从队首取 block 时。**什么负载会塌**：前缀开头有变化的内容、工作集超过 KV 池（轮转访问时 LRU 命中率接近 0）、高负载下空闲 block 少、抢占与不感知前缀的多实例路由、整个 block 粒度。详见[第四章](#四prefix-cache命中怎么找谁先被驱逐)。
[^q2]: vLLM 按每层的管理方式分桶，再切成层数相同、页大小相同的 KV cache group，所有组共用一个 `BlockPool`；同一个 `block_id` 此刻归哪个组，就放哪个组的各层。滑窗组每步把窗口外的 block 换成 null_block 归还，Mamba 组每个请求只留一份状态；命中查找由 `HybridKVCacheCoordinator` 对齐到各组共同的长度，滑窗组默认只在 prompt 末尾和公共前缀末尾可命中。Gemma-3-27B 一个 32K 请求从 15.5 GiB 降到约 3.0 GiB（5.2 倍）；代价是分组填充（滑窗部分最多 15%）、有的功能不支持、KV connector 必须支持 HMA。详见[第五章](#五混合-kv一个模型里有几种注意力)。
[^q3]: FP8 每个元素从 2 字节降到 1 字节：Llama-3-70B / 8×H100 每卡 50 GiB 的 KV 池从 20,480 个 block 变成 40,960 个 block，8K 请求的并发上限从 160 到 320，decode 每步读的 KV 也减半。按张量的 FP8 用每层一对标量 `k_scale` / `v_scale`，从 checkpoint 读、没有就是 1.0；per-token-head 模式在写入时动态算 scale，多占约 3% 显存，只有 Triton 后端支持。H100 上默认的 FlashAttention（FA3）只支持 E4M3。代价是精度（K 的误差经 softmax 放大，scale 为 1.0 时风险最大），PD 分离两端的 `kv_cache_dtype` 必须一致。详见[第六章第 3 节](#3-kv-量化每个元素占几个字节)。
