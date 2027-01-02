---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（11）：KV 分层与共享：显存放不下的 KV 去哪里
date: 2026-07-05
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2027-01-02
---

> **更新 @2026-12-24**：本文引用的是 vLLM v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

> **版本说明**：实现以 vLLM v0.35.0（tag `4cc0dd4`）为准。算例都是注明假设的估算，不是实测。

[《KV Cache》](/kv-cache-memory-core.html)里，Prefix Cache 复用的是还留在显存里的 block。显存满了，最久没用的 block 就被驱逐，下次同样的前缀只能重算。[《PD 分离》](/prefill-decode-disaggregation.html)里，KV 第一次离开了产生它的实例，但交接完就结束，不留给别的请求。

本篇把这两件事接起来：KV 被赶出显存后放到 CPU 内存、磁盘或别的机器上，以后的请求、别的实例都能取回来用。

> **显存留不住的 KV，有哪几种处理办法，怎么选？[^q0] 一段前缀在别处有副本时，取回来和重算哪个快？[^q1] vLLM 怎样存、怎样找、怎样取，取的时候请求在等什么？[^q2] 多个实例怎样用上同一份 KV，请求又该发给谁？[^q3]**

## 一、总览：从一张卡的显存到一组实例共用的 KV

### 1. 本篇的主线：先判断值不值得取，再看怎样取、怎样共享

本篇按一段前缀离开显存之后的去向组织：先看有哪几种处理办法，再算每一层取回来要多久，然后看 vLLM 怎样实现，最后把范围从一个实例扩大到一组实例。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：显存留不住 → 取回还是重算 → vLLM 怎样存取 → 多个实例怎样共享
flowchart TB
    subgraph ONE["一个实例之内（第二到四章）"]
        direction TB
        C2["<b>显存留不住时的三种处理（第二章）</b><br/>• 常驻、换出、丢弃重算<br/>• 例子：智能体等工具返回"]
        C3["<b>取回还是重算（第三章）</b><br/>• 四层存储各放什么<br/>• 2000 token 的前缀在每一层要取多久<br/>• 短前缀输在固定开销上"]
        C4["<b>vLLM 怎样存、找、取（第四章）</b><br/>• block 算满就拷到 CPU<br/>• 从左往右逐个 block 查，每个 block 从近到远<br/>• 取回期间请求留在等待队列"]
        C2 -- "换出要有地方放：放哪一层" --> C3
        C3 -- "取回更快时，由谁来做" --> C4
    end
    subgraph MANY["多个实例之间（第五章）"]
        C5["<b>共享与路由（第五章）</b><br/>• 按内容哈希认同一段前缀<br/>• 共享目录、对象存储、点对点<br/>• 路由时把命中量和负载一起算"]
    end
    ONE -- "别的实例也能取到这份副本" --> MANY
    classDef one fill:#eff9f4,stroke:#4b9477
    classDef many fill:#eef5ff,stroke:#5880b4
    class C2,C3,C4 one
    class C5 many
```

**说明**：

- [第二章](#二显存留不住时的三种处理)比较三种处理办法各付什么代价；
- [第三章](#三取回还是重算每一层要多久)把代价算成时间，得出每一层适合放什么；
- [第四章](#四vllm-怎样存怎样找怎样取)跟着 8 个 block 的前缀走一遍 vLLM 的查找和取回；
- [第五章](#五多个实例共享一份-kv)看副本怎样跨实例共享，路由怎样利用它。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 显存留不住时的三种处理 | 常驻、换出、丢弃重算<br/>抢占和前缀驱逐各用哪一种 |
| 三 | 取回还是重算：每一层要多久 | 四层存储的容量与带宽<br/>2000 token 的前缀在每一层的取回时间<br/>查找树与短前缀的固定开销 |
| 四 | vLLM 怎样存、怎样找、怎样取 | 打开哪些参数，CPU 开多大<br/>什么时候拷出去<br/>一次工具调用前后，block 在哪<br/>CPU 这一层在内存里长什么样<br/>8 个 block 的前缀查三次<br/>取回时请求的状态 |
| 五 | 多个实例共享一份 KV | 哈希和配置要一致<br/>三种共享方式<br/>感知缓存的路由 |
| 六 | 本文小结 |  |
| 七 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、显存留不住时的三种处理

### 1. 一个等工具返回的请求

智能体的一次任务会反复走「生成一段 → 调用工具 → 等待 → 继续生成」。等工具可能要几秒到几分钟，这段时间模型不计算，但继续生成时需要前面全部上下文的 KV。这些 KV 在等待期间怎么处理，有三种办法：

![三种 KV 处理策略下显存占用随时间的变化](/img/in-post/tiered-and-shared-kv-cache-strategies-hbm-timeline.svg)

图里画的是一般做法：同一个请求停下来等，KV 一直归它。vLLM 里是另一种情形，请求在调用工具时就结束了，见[本章第 2 节](#2-vllm-在两个场合分别用哪一种)。

| 处理办法 | 等待期间 | 继续生成时 | 代价 |
|---|---|---|---|
| **A 常驻** | KV 留在显存 | 直接接着算 | 占着显存，别的请求排队 |
| **B 换出** | KV 搬到 CPU 内存或磁盘 | 搬回显存再算 | 两次搬运的带宽，加恢复时的一段延迟 |
| **C 丢弃重算** | 直接释放，只留 token | 把整段上下文重新 prefill | GPU 算力，加更长的 TTFT |

Table: 三种 KV 处理办法的代价

怎么选看两件事：

- **等多久**：等待只有几百毫秒，A 最省事；等几分钟还占着显存，就挤掉了本可以同时服务的请求；
- **上下文多长**：上下文短，C 重算一遍也很快；上下文越长，B 越合算。具体到多长，[第三章](#三取回还是重算每一层要多久)来算。

> [!NOTE] 先量化再换出
>
> 换出之前可以先量化，搬的字节数减半，代价是多一份精度损失。量化本身见[《KV Cache》第六章第 3 节](/kv-cache-memory-core.html#3-kv-量化每个元素占几个字节)。

### 2. vLLM 在两个场合分别用哪一种

vLLM 里有两个场合会让 KV 离开显存，处理办法不同：

| 场合 | 发生了什么 | vLLM 的处理 |
|---|---|---|
| **抢占** | block 不够了，正在生成的请求被请出去 | 丢弃重算（C）：归还全部 block，`num_computed_tokens` 置 0 |
| **前缀驱逐** | 请求早已结束，留着备用的 block 被新请求占用 | 默认丢弃；打开 KV offloading 后，block 在驱逐之前已经有一份副本在 CPU（B） |

Table: vLLM 里 KV 离开显存的两个场合

#### 2.1 抢占为什么选重算

被抢占的请求归还了 block，但这些 block 还在空闲队列里、哈希还在。请求很快被重新调度时，大部分前缀仍能命中，实际重算的很少。打开 offloading 后，已经拷出去的 block 也能在恢复时取回。和换出相比差多少，见[《Scheduler》](/scheduler-batch-and-fairness.html#54-为什么选重算)。

#### 2.2 等工具的请求属于哪一种

vLLM 没有「这个请求正在等工具」这种状态。模型输出工具调用后，这个请求就**结束**了；工具返回后，客户端带着更长的对话发来一个**新请求**。

所以对 vLLM 来说，智能体的等待就是上表的第二种：旧请求留下的 block 还在不在，新请求能不能找到它们。每个 block 具体去了哪里，见[第四章第 2 节](#2-存block-算满就拷不等到驱逐)的例子。

## 三、取回还是重算：每一层要多久

### 1. 四层存储，各放什么

离开显存的 KV 有三个去处，加上显存一共四层。越往下容量越大、取回越慢：

| 层 | 典型容量 | 搬进显存的带宽（单向） | 适合放的 KV |
|---|---|---|---|
| **GPU 显存** | 单卡 80–192 GB | 已在本地，读取 3–8 TB/s | 正在生成的请求，最热的前缀 |
| **CPU 内存** | 单机 1–2 TB | PCIe Gen5 x16，约 64 GB/s | 刚被挤出去、几分钟内会回来的前缀 |
| **本地 SSD** | 单机数 TB 到数十 TB | NVMe 单盘 7–14 GB/s | 隔很久才回来的会话、长文档 |
| **远端内存、分布式缓存** | 集群共用 | RDMA 单网卡 400–800 Gb/s，即 50–100 GB/s | 要给多个实例用的前缀 |

Table: 四层存储的容量、带宽与适合存放的 KV

**说明**：远端内存排在 SSD 下面，不是因为带宽低，它的带宽往往更高。它的问题是网络共用、排队时间不可控，而且要先问一次「谁那里有」。

### 2. 算一笔账：2000 token 的前缀

用全系列的例子：Llama-3-70B，8 张 H100，一段 2000 token 的 system prompt。

#### 2.1 这段 KV 有多大

- 一个 token：80 层 × 8 个 KV Head × 128 维 × 2（K 和 V）× 2 字节 = 320 KiB；
- 2000 个 token：约 655 MB；
- 分到 8 张卡：每张约 82 MB。

#### 2.2 重算要多久

prefill 的计算量约为 2 × 参数量 × token 数，除以有效算力就是时间：

- 一个 token：2 × 70 G ≈ 140 GFLOP；
- 8 张 H100 按 40% 的利用率（已经把卡间通信的时间折算进去）：8 × 989 TFLOPS × 40% ≈ 3165 TFLOPS；
- 一个 token 约 45 µs，2000 个约 89 ms。

#### 2.3 取回要多久

取回的时间是字节数除以带宽。CPU 内存有 8 条 PCIe 同时搬，每张卡只搬自己的 82 MB；另外两层按一张网卡、一块盘搬全部 655 MB 算：

| 从哪里来 | 搬多少、多快 | 时间 | 和重算比 |
|---|---|---|---|
| CPU 内存 | 每卡 82 MB ÷ 64 GB/s | 约 1.3 ms | 快约 70 倍 |
| 远端内存（一张 400 Gb/s 网卡） | 655 MB ÷ 50 GB/s | 约 13 ms | 快约 7 倍 |
| 本地 SSD（一块 7 GB/s 的盘） | 655 MB ÷ 7 GB/s | 约 94 ms | 差不多 |
| 重算 | 2000 × 45 µs | 约 89 ms | — |

Table: 2000 token 的前缀，取回和重算各要多久

取回的三个数都是按带宽算的下界：拷贝要先排队、发起，实际会长一些。从 CPU 取的 1.3 ms 最短，这部分固定开销占的比例也最大。

从这张表能得出两条：

- **CPU 这一层几乎总是值得开**，条件是容量要比显存里的 KV 池大（原因见[第四章第 1 节](#11-只加-cpu-内存)）。取回的时间比重算小一到两个数量级；
- **一块 SSD 只能打平**。但取回只占带宽，不占 GPU 算力，省下的算力能给别的请求用；多块盘并行，时间也会按块数缩短。

### 3. 短前缀输在固定开销上

#### 3.1 多长的前缀才值得取

上面两种时间都随 token 数成比例增长，所以前缀变短，快慢的比例并不变。改变结果的是**固定开销**：查索引、建连接、排队，这些不随长度变化。

```text title="两种时间怎样算"
取回时间 = 固定开销 + 字节数 / 带宽
重算时间 = 每 token 45 µs × token 数
```

以走 RDMA 为例，假设固定开销是 5 ms（示意）：

1. 传一个 token：320 KiB ÷ 50 GB/s ≈ 6.6 µs；
2. 比重算省：45 − 6.6 ≈ 38 µs；
3. 要把 5 ms 赚回来：5 ms ÷ 38 µs ≈ 131 个 token。

短于 131 个，重算更快。前缀越长，取回的优势越明显：32K token 的 KV 约 10 GB，传输约 0.2 秒，重算约 1.5 秒。

#### 3.2 从近到远判断

固定开销和 GPU 的忙闲都随时在变，所以「取回还是重算」只能在运行时判断。判断的顺序是从近到远：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：分层 KV Cache 的查找树：本机显存 → 本机内存 / 磁盘 → 远端副本，只有远端有副本时才比较传输与重算
flowchart TB
    Q["<b>某请求需要一段前缀的 KV</b><br/>新一轮对话 / 工具返回 / 换了实例"] --> H{"本机显存有没有"}
    H -->|"有"| USE["<b>直接复用</b><br/>代价 ≈ 0"]
    H -->|"没有"| L{"本机内存 / 磁盘有没有"}
    L -->|"有"| LOAD["<b>搬进显存</b><br/>代价 ≈ 字节数 / PCIe 或 SSD 带宽"]
    L -->|"没有"| R{"远端有没有"}
    R -->|"没有"| RC["<b>重新 prefill</b><br/>代价 ≈ 2 × 参数量 × token 数 / 有效算力"]
    R -->|"有"| CMP{"固定开销 + 传输时间<br/>是否低于重算时间"}
    CMP -->|"是"| TX["<b>跨节点传输</b><br/>远端 → 显存"]
    CMP -->|"否"| RC

    classDef hit fill:#e8f5e9,stroke:#2e7d32;
    classDef move fill:#e3f2fd,stroke:#1565c0;
    classDef comp fill:#fff3e0,stroke:#ef6c00;
    classDef dec fill:#f5f5f5,stroke:#616161;
    class USE hit;
    class LOAD,TX move;
    class RC comp;
    class H,L,R,CMP dec;
```

#### 3.3 vLLM 实际做到哪一步

上面这棵树是理想的判断。vLLM v0.35.0 只做了前半部分：从近到远查找，找到就取，不比较时间。

要避免短前缀去慢的一层取，由调用方在请求里用 `kv_transfer_params.max_load_tokens` 限制最多取多少 token，设为 0 就完全不取。

## 四、vLLM 怎样存、怎样找、怎样取

### 1. 打开哪些参数

#### 1.1 只加 CPU 内存

一个参数就够：

```bash title="把 KV 多存一份到 CPU 内存"
vllm serve meta-llama/Meta-Llama-3-70B-Instruct \
  --tensor-parallel-size 8 \
  --kv-offloading-size 800      # GiB，8 个 Worker 合计
```

**开多大**：要比 8 张卡的 KV 池加起来还大。block 一写满就拷到 CPU，CPU 比显存小的话，里面放的就是显存里已有的那些 block，多不出命中。代入这个例子：

1. 显存里的 KV 池：每张卡约 50 GiB，8 张共 400 GiB，能放 400 GiB ÷ 320 KiB ≈ 131 万个 token；
2. CPU 开 800 GiB：能放 800 GiB ÷ 320 KiB ≈ 262 万个 token；
3. 前 131 万个可能和显存重复，多出来的约 131 万个，就是被显存挤掉以后还能取回的。

配了磁盘这样的二级层时，这条限制不再是必须的，CPU 大一些仍然能少读磁盘。

它接在[《PD 分离》](/prefill-decode-disaggregation.html)讲过的 KV connector 接口上：默认的后端 `native` 会配置一个 `OffloadingConnector`，角色是 `kv_both`，既存也取。换成 `--kv-offloading-backend lmcache` 则交给 LMCache。

#### 1.2 在 CPU 下面再加一层

这时要直接写 connector 配置。下面在 CPU 之外，再加一层文件系统：

```bash title="CPU 内存加文件系统，两层"
vllm serve meta-llama/Meta-Llama-3-70B-Instruct \
  --tensor-parallel-size 8 \
  --kv-transfer-config '{
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "spec_name": "TieringOffloadingSpec",
      "cpu_bytes_to_use": 858993459200,
      "secondary_tiers": [{"type": "fs", "root_dir": "/mnt/kv_cache"}]
    }
  }'
```

`cpu_bytes_to_use` 的单位是字节，这里就是上面的 800 GiB。`spec_name` 决定有哪几层：

| `spec_name` | 有哪几层 | 数据怎样走 |
|---|---|---|
| `CPUOffloadingSpec`（默认） | CPU 内存 | 显存 ↔ CPU |
| `TieringOffloadingSpec` | CPU 内存，加一个或多个二级层：文件系统 `fs`、对象存储 `obj`、点对点 `p2p` 等 | 显存 ↔ CPU ↔ 二级层 |
| `FSOffloadingSpec` | 文件 | 显存 ↔ 文件，用 GPUDirect Storage，不经过 CPU 内存 |

Table: 三种 offloading 配置

`TieringOffloadingSpec` 里只有 CPU 这一层能和显存直接交换，二级层的数据都要先到 CPU。

### 2. 存：block 算满就拷，不等到驱逐

#### 2.1 什么时候拷，由谁来拷

一个 block 写满之后，connector 就安排一次异步拷贝，把它复制到 CPU。这时显存里的那份仍在正常使用。配了二级层时，CPU 那份写完，再往下存一份。存是往下走，取是往上走，一共四种搬运：

![KV 在显存、CPU 内存和二级层之间的四次搬运，以及各由谁动手](/img/in-post/tiered-and-shared-kv-cache-dataflow.svg)

**说明**：

- **CPU 内存是中转**。Worker 进程只管显存和 CPU 之间，EngineCore 进程只管 CPU 和二级层之间，两边读写的是同一块共享内存。
- **四种搬运都在后台做**，GPU 照常算别的请求。
- **没有二级层时**，只有 ① 和 ④。

#### 2.2 为什么不等到驱逐时再拷

驱逐发生在新请求要用这块显存的时候。那时再搬，新请求就要等旧 block 搬完。提前拷好，驱逐时直接覆盖。偶尔这个 block 还没拷完就要分给别人，Worker 会先等它拷完再覆盖。

#### 2.3 哪些 block 会存

- **只存 prompt 的 block**（`offload_prompt_only` 默认为 `true`）。模型生成的那部分不存。多轮对话里，上一轮的回答会成为下一轮 prompt 的一部分，那时才会存；
- **CPU 层满了按 LRU 淘汰**（`eviction_policy`，默认 `lru`，可换 `arc`）。上层如果知道某段 KV 一会儿还要用，可以请引擎多留一段时间，见[《Serving Infra 的下一站》](/from-inference-engine-to-ai-serving-os.html#2-kv-hints告诉引擎这段-kv-还要不要用)。

#### 2.4 例子：一次工具调用前后，block 在哪

请求 1 的 prompt 占 4 个 block（`b0` 到 `b3`），输出的工具调用写满了第 5 个 block `b4`。工具返回后，请求 2 带着全部对话再来：

![一次工具调用前后，5 个 block 在显存和 CPU 内存里的变化](/img/in-post/tiered-and-shared-kv-cache-tool-call-blocks.svg)

**说明**：

- **② 请求 1 结束**，block 变成空闲，内容和哈希都还在，这时来的请求可以直接命中。
- **③ 等待期间**，别的请求来要显存。同一个请求的 block 从尾部开始让出，所以先丢的是 `b4`、`b3`、`b2`。
- **④ 请求 2 到来**，`b0`、`b1` 在显存命中，`b2`、`b3` 从 CPU 搬回来，只有 `b4` 和新增的 `b5` 要算。没有打开 offloading 的话，`b2`、`b3` 也要重算。

#### 2.5 CPU 这一层在内存里长什么样

把上面第 ④ 步停在搬运的那一刻，看 `b2` 是怎样被找到、又怎样分给两张卡的。一个 block 64 个 token，按每 token 320 KiB 算是 20 MiB：

![CPU 这一层的内存：查找表给出行号，共享内存一行一个 block，两个 Worker 各搬自己那一片](/img/in-post/tiered-and-shared-kv-cache-cpu-tier-memory.svg)

**说明**：

- **查找表**在 EngineCore 进程里，键是 block hash，值是一个 `ChunkStatus`。`chunk_id` 是这个 block 在共享内存的第几行；`ref_cnt` 是有几次搬运正在读它；`lease` 是 `lease_cnt`，上层请求多留一会儿时才大于 0，淘汰时尽量先让别的 block 走。
- **共享内存**放在 `/dev/shm`，EngineCore 和各个 Worker 映射的是同一块。它按行切开，一行放一个 block，行内按 Worker 分片。
- **显存这边**，`b2` 原来的位置已经给了别人，所以调度器分了一个新 block 41。两张卡用同一个 block id，各自搬各自的一片。
- **搬完以后**，`b2`、`b3` 的 `ref_cnt` 回到 0，又可以被淘汰；CPU 这份副本不会因为取过一次就删掉。

### 3. 找：从左往右，逐个 block 查

#### 3.1 每个 block 从近到远查

一个新请求进来，调度器先查显存里的 Prefix Cache，再问 connector：「在这之后，你还能提供多少 token？」对应的方法是 `get_num_new_matched_tokens()`。下图是一个请求的 8 个 block 的前缀：

![一次前缀查找：8 个 block 分别落在 GPU 显存、CPU 内存、磁盘和未命中](/img/in-post/tiered-and-shared-kv-cache-lookup-walk.svg)

**说明**：

- `b0`、`b1` 在显存里，直接用；
- `b2` 到 `b4` 在 CPU 里，可以搬进显存；
- `b5` 只在磁盘上，要先搬到 CPU，才能搬进显存；
- `b6` 哪一层都没有，查找到此为止。`b7` 即使某一层有，也用不上，因为前缀必须从头连续。

#### 3.2 一个 block 的查找有四种结果

调度器在每一步里查找，不能停下来等磁盘。所以二级层的查找也放到后台，当时没有答案，就先返回「还不知道」。于是一个 block 有四种结果：

| 结果 | 含义 | 接下来 |
|---|---|---|
| `HIT` | 在 CPU 里，能取 | 计数加 1，查下一个 block |
| `HIT_PENDING` | 找到了，正在写进 CPU | 计数加 1，查下一个 block，但这次不给结论 |
| `RETRY` | 二级层还没查完 | 继续查后面的 block，让它们也开始查；这次不给结论 |
| `MISS` | 哪一层都没有 | 停下 |

Table: 一个 block 的四种查找结果

对应的代码很短。只要有一个 block「还没好」，整次查找就返回 `None`：

```python title="逐个 block 查找的循环（简化）"
# vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py
# OffloadingConnectorScheduler._maximal_prefix_lookup
hit_count, defer_lookup = 0, False
for key in keys:
    match self.manager.lookup(key, req_context):
        case LookupResult.HIT:
            hit_count += 1
        case LookupResult.HIT_PENDING:
            hit_count += 1; defer_lookup = True
        case LookupResult.RETRY:
            defer_lookup = True
        case LookupResult.MISS:
            break                         # 跳出整个 for 循环，后面的 block 不再查
return None if defer_lookup else hit_count
```

### 4. 取：请求在等什么

#### 4.1 查找的返回值决定下一步

| 返回 | 含义 | 请求怎样 |
|---|---|---|
| `None` | 二级层还没查完，或者有 block 还在往 CPU 搬 | 留在等待队列，调度器先看下一个请求，以后再问 |
| `0` | 别处也没有 | 按普通请求 prefill |
| 大于 0 | CPU 里有这么多 token 可取 | 分好显存 block，状态变为 `WAITING_FOR_REMOTE_KVS`，后台开始搬 |

Table: connector 的查找结果怎样影响请求

#### 4.2 例子：8 个 block 的前缀，查了三次

沿用上面的 8 个 block 的前缀，`b0`、`b1` 在显存，`b2` 到 `b4` 在 CPU，`b5` 在磁盘：

![同一个请求的三次查找：每次每个 block 的结果，以及两次之间后台在做什么](/img/in-post/tiered-and-shared-kv-cache-three-lookups.svg)

1. **第 1 次查找**：`b5` 到 `b7` 不在 CPU，要去磁盘上查，还没有答案，返回 `None`。请求留在队列；
2. **第 2 次查找**：查到 `b5` 有文件，开始往 CPU 搬；`b6` 没有，到此为止。`b5` 还没搬完，仍然返回 `None`；
3. **第 3 次查找**：`b5` 到了 CPU，`b2` 到 `b5` 都能取，返回 4 个 block；
4. **搬进显存**：调度器分配显存 block，请求进入 `WAITING_FOR_REMOTE_KVS`，4 个 block 从 CPU 异步搬进来；
5. **开始算**：搬完后请求重新可调度，从 `b6` 开始 prefill。

如果 8 个 block 都在显存和 CPU 里，第 1 次查找就有结论，不用等。

#### 4.3 等待的代价由谁付

等待期间，GPU 一直在算别的请求，所以取 KV 不会拖住这一步的批次。代价是这个请求至少晚一步才能开始。

> [!NOTE] 命中很少时，可以在一步之内取完
>
> 命中量小、CPU 带宽充裕时，可以用 `sync_load_budget_bytes` 允许一步之内同步取完，省掉这一步的等待。它是每一步最多同步取多少字节，默认是 0，也就是不启用。

## 五、多个实例共享一份 KV

### 1. 怎样认出是同一段前缀

#### 1.1 键由内容决定

block 的键是从头到这个 block 的链式哈希（[《KV Cache》第四章](/kv-cache-memory-core.html#四prefix-cache命中怎么找谁先被驱逐)），由内容决定。两个实例处理同一段 prompt，会算出同一串键。所以磁盘上的文件直接用哈希命名，另一个实例按同样的名字去找就行。

以 `fs` 为例，三个实例挂同一个目录：

![三个实例挂同一个 fs 目录：A 写、B 读到，C 的并行方式不同所以找不到](/img/in-post/tiered-and-shared-kv-cache-shared-dir.svg)

**说明**：

- **目录名是「模型名 + 配置摘要」**，摘要由数据类型、block size、并行方式等算出来。配置一样，才会走到同一个目录。
- **一个 block 一个文件**，里面依次放着各个 Worker 的片。TP = 2 时，KV Head 分成两半，一个文件就是两片。
- **实例 C 是 TP = 4**，它的一个 block 是四片，和 A 的文件对不上，所以分到另一个目录。

#### 1.2 要共享，哈希和配置都要一致

- **哈希一致**：默认的 sha256 类算法，链头的起始值是固定的。换成 `xxhash` 这类算法时起始值随进程随机，要给每个实例设同一个 `PYTHONHASHSEED`；
- **配置一致**：模型、数据类型、block size、并行方式，任何一项不同，就各存各的。

并行度不同也想共享，可以打开 `canonical_layout`，存的是切分之前的完整 block。TP=2 和 TP=4 的实例就能读同一份，代价是每次存取多一次拆拼。

### 2. 三种共享方式

| 二级层 | 副本放在哪 | 怎样知道去哪取 | 适合 |
|---|---|---|---|
| `fs` | 共享文件系统的一个目录 | 按 block hash 拼出文件名 | 几个实例挂同一块存储，最容易搭 |
| `obj` | 对象存储 | 按 block hash 拼出对象名 | 副本要保留很久、跨机房 |
| `p2p` | 各实例自己的 CPU 内存，通过 RDMA 互取 | 路由在每个请求的 `kv_transfer_params` 里写 `remote_kv_source`，指明去哪个实例取；没写就当没有 | 副本很热、要快，不想多维护一套存储 |

Table: `TieringOffloadingSpec` 的三种共享方式

`p2p` 和另外两种不同，副本不在公共的地方，要先问再取。下面实例 B 收到一个请求，前缀有 6 个 block，路由知道实例 A 有它的前几个 block：

![p2p 二级层：实例 B 问实例 A 有哪些 block，A 把 4 个 block 写进 B 的 CPU 内存，B 再搬进显存](/img/in-post/tiered-and-shared-kv-cache-p2p-fetch.svg)

**说明**：

- **① 路由指明来源**。`remote_kv_source` 里有三项：`kv_request_id`、`remote_host`、`remote_port`。没写这一项，B 查 `p2p` 直接得到 `MISS`。
- **②、③ 都在后台进行**，请求留在 B 的等待队列里，GPU 照常算别的请求。两个实例第一次通信要先握手，没握好之前也按 `MISS` 处理。
- **③ 是 A 往 B 写**，不是 B 去读。A 只查自己的 CPU 内存，显存里有、CPU 里没有的 block 不算。

每个二级层可以单独设 `access_mode`。例如让一个实例只写（`write`），提前把公共文档的 KV 算好放进共享目录，其他实例只读（`read`）。

### 3. 请求发给谁：感知缓存的路由

#### 3.1 命中和负载一起算

用 `fs` 或 `obj` 共享时，请求发给哪个实例都能取到 KV；用 `p2p` 时，路由还要指明去哪个实例取。不管哪种，从自己显存里命中仍然最快。所以路由要同时看两件事：**谁那里已经有**，**谁现在比较闲**。

例如一个 2050 token 的请求，前 2000 个是公共的 system prompt。每个实例要多久才能出第一个 token，等于排队 + 取回 + 重算，重算每 token 45 µs，取回的时间来自[第三章第 2 节](#2-算一笔账2000-token-的前缀)：

| 实例 | 前面排队 | 已有的前缀 | 还要算 | 合计 |
|---|---|---|---|---|
| 1 | 30 ms | 2000 token，在显存 | 50 token，约 2 ms | **约 32 ms** |
| 2 | 0 ms | 没有 | 2050 token，约 92 ms | 约 92 ms |
| 3 | 0 ms | 2000 token，在远端内存 | 取回约 13 ms，再算约 2 ms | **约 15 ms** |

Table: 把同一个请求发给三个实例，各要多久（排队时间为示意）

- 只看负载，会在实例 2、3 之间随便选，选到 2 就慢；
- 只看命中，会选实例 1，排队越长越吃亏；
- 两个一起算，才选得到实例 3。

这种路由叫 **cache-aware scheduling（感知缓存的调度）**。PD 分离时，P 和 D 要各选一次，见[《PD 分离》](/prefill-decode-disaggregation.html#五系统如何协同从单请求正确到集群高效)；集群里由谁来做这个选择，见[《Serving Infra 的下一站》](/from-inference-engine-to-ai-serving-os.html#2-选实例一起算排队取回和重算)。

#### 3.2 路由怎样知道每个 block 在哪

路由在 vLLM 外面，它要知道每个实例有哪些 block。vLLM 可以用 `--kv-events-config` 打开 KV 事件：存入一个 block 发 `BlockStored`，去掉一个 block 发 `BlockRemoved`，都带上 block hash 和所在的层（`GPU`、`CPU` 或 `STORAGE`）。路由订阅这些事件，就能维护一份全局索引。

以实例 1 的 `b0` 为例，从写满到被显存挤掉，路由会收到这些事件：

| 发生了什么 | 事件 | 路由索引里，`b0` 在实例 1 的哪几层 |
|---|---|---|
| `b0` 在显存里写满 | `BlockStored`，`GPU` | 显存 |
| 拷到 CPU 内存 | `BlockStored`，`CPU` | 显存、CPU |
| 写进 `fs` 目录 | `BlockStored`，`STORAGE` | 显存、CPU、磁盘 |
| 显存里的 `b0` 被驱逐 | `BlockRemoved`，`GPU` | CPU、磁盘 |
| CPU 里的 `b0` 被淘汰 | `BlockRemoved`，`CPU` | 磁盘 |

Table: 跟着一个 block 的 KV 看路由收到的事件

到最后一行，实例 1 仍能从磁盘取回 `b0`，但要多花时间。路由按所在的层估取回时间，就会把它排在显存里还有 `b0` 的实例后面。

**说明**：

- **`STORAGE` 这一层要另外打开**：在 `fs`、`obj` 自己的配置里写 `enable_kv_events: true`。它只报存入，不报去掉；`p2p` 没有这个选项。
- **CPU 层的事件默认只有 block hash**，`token_ids` 是空的。路由需要 token 内容时，打开 `self_describing_kv_events`。

除了命中和负载，实际的路由还会考虑会话粘性（同一会话尽量去同一实例）、网络拓扑，以及热前缀要不要多放几份。

## 六、本文小结

- **三种处理**：显存留不住的 KV 可以常驻、换出或丢弃重算。等待越长、上下文越长，换出越合算。vLLM 抢占时丢弃重算；前缀被驱逐时默认也丢弃，打开 KV offloading 后在 CPU 留有副本。
- **取回还是重算**：Llama-3-70B 在 8 张 H100 上，2000 token 的前缀重算约 89 ms，从 CPU 取约 1.3 ms，从远端内存取约 13 ms，从单块 SSD 取约 94 ms。短前缀输在固定开销上。
- **存**：block 写满就异步拷到 CPU，驱逐时不用再搬。默认只存 prompt 的 block。只有 CPU 一层时，容量要大过各卡 KV 池的总和，否则只是显存的镜像。
- **找和取**：从左往右逐个 block 查，第一个 block 哪里都没有就停。磁盘上的 block 要先在后台查到、再搬到 CPU，这期间查找返回 `None`，请求留在队列；从 CPU 往显存搬时，请求处于 `WAITING_FOR_REMOTE_KVS`，GPU 照常算别的请求。
- **共享**：键是内容哈希，配置一致的实例能读同一份副本。路由把命中量、取回时间和排队时间一起算，KV 事件告诉它每个 block 在哪。
- 再往前一步，上层要能告诉引擎一段 KV 还用不用、该留多久，见[《Serving Infra 的下一站》](/from-inference-engine-to-ai-serving-os.html#四管理内存kv-留多久放在哪)。

## 七、自测

1. 一个智能体请求调用工具，工具 2 分钟后返回。vLLM 会一直替它留着 KV 吗？下一轮怎样才能不重算？

   <details markdown="1"><summary>答案</summary>

   不会。输出工具调用后请求就结束了，它的 block 变成可驱逐的缓存。工具返回后是一个新请求。block 没被挤掉时在显存命中；被挤掉了，要打开 `--kv-offloading-size`，从 CPU 的副本取回。上一轮生成的那部分默认没有存（`offload_prompt_only`），显存里没有时要重算。

   </details>

2. 每 token 320 KiB、重算每 token 45 µs。一个 block 顺序读 14 GB/s 的 SSD，取回比重算快吗？

   <details markdown="1"><summary>答案</summary>

   快约一倍。每 token 取回要 320 KiB ÷ 14 GB/s ≈ 23 µs，低于 45 µs。这个比例和前缀长度无关，只有前缀很短、固定开销占主导时才会反过来。

   </details>

3. 查找时 `b0` 到 `b3` 在 CPU，`b4` 哪里都没有，`b5` 在 CPU。能取回几个 block？

   <details markdown="1"><summary>答案</summary>

   4 个 block。前缀必须从头连续，查到 `b4` 未命中就停，`b5` 用不上，和 `b4` 一起重算。

   </details>

4. 为什么 block 一写满就拷到 CPU，而不是等到要驱逐时再拷？

   <details markdown="1"><summary>答案</summary>

   驱逐发生在新请求要用这块显存的时候。那时再拷，新请求就要等拷完。提前拷好，驱逐时直接覆盖；只有拷贝还没完成时才要等一下。代价是有些 block 拷了却再也没人用，浪费一点 PCIe 带宽和 CPU 内存。

   </details>

5. 两个实例一个 TP=2、一个 TP=4，挂同一个 `fs` 目录，默认能互相命中吗？

   <details markdown="1"><summary>答案</summary>

   不能。默认存的是各个 Worker 的切片，TP=2 是两片，TP=4 是四片；并行方式算进了目录名，两边目录不同。两边都打开 `canonical_layout`，存完整的 block，才能共享。

   </details>

[^q0]: 三种：**常驻**，恢复最快，但等待期间占着显存；**换出**到 CPU 内存或磁盘，付两次搬运的带宽；**丢弃重算**，付一次 prefill 的算力。等待短选常驻，上下文短选重算，上下文长又要等很久选换出。vLLM 抢占时重算；前缀驱逐默认丢弃，打开 `--kv-offloading-size` 后 CPU 上留有副本。详见[第二章](#二显存留不住时的三种处理)。
[^q1]: 看在哪一层。Llama-3-70B、8 张 H100、2000 token 的前缀（约 655 MB）：重算约 89 ms；从 CPU 内存取约 1.3 ms，从 50 GB/s 的远端内存取约 13 ms，都比重算快；从一块 7 GB/s 的 SSD 取约 94 ms，和重算打平。两种时间都随长度成比例增长，短前缀输在查索引、建连接的固定开销上：固定开销 5 ms 时，走 RDMA 要 131 个 token 以上才合算。详见[第三章](#三取回还是重算每一层要多久)。
[^q2]: **存**：block 写满就异步拷到 CPU，默认只存 prompt 的 block。**找**：显存之后问 connector，从左往右逐个 block 查 CPU 和二级层，第一个 block 未命中就停。**取**：block 在磁盘上要先在后台查到、再搬到 CPU，这期间查找返回 `None`，请求留在等待队列；都到了 CPU，就分好显存 block，请求进入 `WAITING_FOR_REMOTE_KVS`，等异步拷贝完成再调度。GPU 不停，照常算别的请求。详见[第四章](#四vllm-怎样存怎样找怎样取)。
[^q3]: 键是从头算起的内容哈希，哈希算法、模型、block size、并行方式都一致的实例，能通过共享文件系统、对象存储或 RDMA 点对点取同一份；并行度不同时要开 `canonical_layout`。路由把排队时间、取回时间和剩下要算的时间加起来，选合计最小的实例；每个 block 在哪由 KV 事件（`BlockStored` / `BlockRemoved`）告诉它。详见[第五章](#五多个实例共享一份-kv)。
