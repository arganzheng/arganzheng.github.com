---
layout: post
series: communication-and-interconnect
title: "通信与互联（10）：推理侧的通信（下）——KV cache 怎样跨机传输"
subtitle: "Communication in Inference, Part 2: Moving the KV Cache Across Machines"
date: 2026-06-11 12:00:00
tags: [NCCL, RDMA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、NIXL v1.5.2 发布于本文日期之后。

[上篇](/inference-communication-small-all-reduce-bypassing-nccl.html)讲的是一台机器里的小消息：decode 每层两次 all_reduce，每次几十到几百 KB，要省的是一次次等待。

推理里还有另一类通信，几乎处处相反。**PD 分离**把 prefill 和 decode 放到两组机器上，prefill 算出来的 KV cache 要整个搬过去：一个请求就有 1 GB 多，对端是哪台机器要等请求来了才知道，不需要求和，搬的时候两边的 GPU 还在忙别的请求。

本篇回答：

> **一个 4096 token 的请求，KV cache 有多大，搬一次要多久？[^q0] 两边的卡数不一样，谁搬给谁？[^q1] 为什么不用 NCCL，而是让网卡直接读写显存？[^q2] 由哪一边发起，prefill 侧怎样知道可以释放显存了？[^q3] 传得慢时，先查什么？[^q4]**

本文的源码以 vLLM v0.35.0 为准，它的安装依赖里是 NIXL 1.5.2 和 Mooncake Transfer Engine 0.3.14。时间都是用公开标称值推算的，不是实测。

## 一、总览：从上篇接过来

### 1. 同一把尺子，相反的结论

两篇用的是同一个问题：**时间花在每次调用的固定开销上，还是花在搬字节上？**

- 上篇的 128 KB：搬字节最多 2 µs，固定开销十几微秒，所以少等几次。
- 本篇的 1.25 GiB：搬字节要几毫秒到几十毫秒，固定开销可以忽略，所以要把所有网卡都用满。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：推理侧通信总图（下篇视角）：蓝色的 KV cache 传输是本篇的内容，灰色的 all_reduce 上篇已经讲完
flowchart TB
  subgraph UP["上篇：decode 的 all_reduce，省的是每次调用的固定开销"]
    direction TB
    A1["<b>算账</b><br/>• 128 KB 搬过去只要 0.5～2 µs<br/>• 时间花在一次次握手上"]
    A2["<b>换 kernel</b><br/>• 直接读对端显存<br/>• 让 NVSwitch 多播、求和"]
    A3["<b>用起来</b><br/>• 每次选一个后端<br/>• 录进 CUDA Graph"]
    A1 -->|"少握手，不必少传字节"| A2 -->|"不止一种，各有适合的大小"| A3
  end
  subgraph DOWN["下篇：KV cache 传输，要的是跑满网卡、不占 GPU"]
    direction TB
    B1["<b>算账</b><br/>• 一个请求 1.25 GiB<br/>• 8 张网卡并行约 3.4 ms"]
    B2["<b>交给网卡</b><br/>• 单边 RDMA：READ 或 WRITE<br/>• 双方的 GPU 继续算别的"]
    B3["<b>用起来</b><br/>• 注册、握手、传输、通知<br/>• 传输库怎样选路"]
    B1 -->|"一对一、不求和、不打扰计算"| B2 -->|"谁发起、怎样知道传完了"| B3
  end
  UP ~~~ DOWN
  classDef on fill:#dbeafe,stroke:#1d4ed8,stroke-width:3px;
  classDef off fill:#f3f4f6,stroke:#9ca3af,color:#6b7280;
  class B1,B2,B3 on;
  class A1,A2,A3 off;
```

### 2. 本篇的主线

先弄清要搬什么，再决定由谁来搬，最后看 vLLM 里两种具体做法和它们下面的传输库。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先算要搬多少、谁搬给谁，再定下单边 RDMA，然后看 pull 与 push 两种做法，最后是传输库的选路与排障
flowchart TB
  subgraph WHAT["要搬什么（第二、三章）"]
    direction TB
    C2["<b>要搬多少（第二章）</b><br/>• 4096 token 是 1.25 GiB<br/>• 8 张网卡都用上才是 3.4 ms"]
    C3["<b>什么时候搬、谁搬给谁（第三章）</b><br/>• 一个请求搬一次<br/>• 按 KV head 找对端"]
    C2 -->|"分摊到每张卡"| C3
  end
  C4["<b>为什么是单边 RDMA（第四章）</b><br/>• 对端随时变、不求和、不能占 GPU<br/>• NCCL 三条都不合适"]
  subgraph DO["两种做法（第五、六章）"]
    direction LR
    C5["<b>pull：decode 来读（第五章）</b><br/>• 注册、握手、READ、通知<br/>• 块编号变成地址对"]
    C6["<b>push：prefill 来写（第六章）</b><br/>• decode 先登记地址<br/>• 算完就写过去"]
  end
  subgraph UNDER["下面的传输库与排障（第七、八章）"]
    direction TB
    C7["<b>传输库怎样选路（第七章）</b><br/>• NIXL、UCX、Mooncake<br/>• 选错路只是变慢，不报错"]
    C8["<b>传得慢怎么查（第八章）</b><br/>• 先看走了哪条路<br/>• 再看是不是挤在一张网卡上"]
    C7 --> C8
  end
  C3 -->|"一堆地址对，由谁来搬"| C4
  C4 -->|"谁发起"| C5
  C4 --> C6
  C5 --> C7
  C6 --> C7
  classDef what fill:#fce4ec,stroke:#ad1457;
  classDef why fill:#fff8e1,stroke:#f9a825;
  classDef how fill:#e3f2fd,stroke:#1565c0;
  classDef under fill:#e8f5e9,stroke:#2e7d32;
  class C2,C3 what;
  class C4 why;
  class C5,C6 how;
  class C7,C8 under;
```

**说明**：

- **要搬多少**：KV cache 的大小、理论最短时间，以及为什么值得搬（[第二章](#二要搬多少一个请求-125-gib)）。
- **什么时候搬、谁搬给谁**：整个请求搬一次；两边卡数不同时，按 KV head 找对端（[第三章](#三什么时候搬谁搬给谁)）。
- **为什么是单边 RDMA**：把需求逐条和 NCCL 对照（[第四章](#四为什么用单边-rdma不用-nccl)）。
- **pull**：vLLM 的默认做法，decode 侧发起 READ（[第五章](#五pulldecode-侧来读)）。
- **push**：prefill 侧发起 WRITE（[第六章](#六pushprefill-侧来写)）。
- **传输库怎样选路**：同样的调用，下面可能走 RDMA，也可能悄悄退到 TCP（[第七章](#七传输库怎样选路)）。
- **传得慢怎么查**：从路径查到网卡亲和（[第八章](#八排障kv-传得慢)）。

### 3. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 要搬多少 | 为什么分开 prefill 和 decode、KV 的字节数、3.4 ms 与 27 ms |
| 三 | 什么时候搬、谁搬给谁 | 一次性、按层、按请求三种时机；KV head 的对应关系 |
| 四 | 为什么用单边 RDMA | 四条需求与 NCCL 逐条对照 |
| 五 | pull | KVConnector 的两个角色、四个步骤、块编号到地址、租约 |
| 六 | push | 登记与配对、NixlPushConnector 与 Mooncake、pull 与 push 怎样选 |
| 七 | 传输库怎样选路 | NIXL、UCX、Mooncake Transfer Engine、经主机内存中转 |
| 八 | 排障 | 从理论值到网卡亲和的检查顺序 |
| 九 | 本文小结 | 本篇要点、测试脚本、两篇合起来的结论 |
| 十 | 自测 | 6 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、要搬多少：一个请求 1.25 GiB

### 1. 为什么把 prefill 和 decode 分开

prefill 一次算几千个 token，占住 GPU 一百多毫秒；decode 一步只要十几毫秒，用户盯着屏幕等下一个 token。两种活放在同一组卡上，新请求的 prefill 一来，正在生成的请求就停住：

![为什么把 prefill 和 decode 放到两组卡上：放在一起时请求 A 会停住，分开后 A 不受影响](/img/in-post/inference-communication-kv-why-disaggregate.svg)

分开以后互不打扰，两边还能各自选卡数和 batch 大小。**代价就是 KV cache 要搬一次**。

> [!NOTE] 另一种办法：把 prefill 切成小段
> 不分开部署也能缓解：把长 prompt 切成几段，每段和 decode 拼在同一个 batch 里算（chunked prefill），vLLM 默认就这样做。这时没有 KV 传输，但 decode 每一步仍会被拖慢一点。两种办法怎样选，是部署问题，本篇只讲分开之后怎样搬。

### 2. KV cache 有多少字节

每个 token 在每一层留下一份 K 和一份 V：

$$
B = 2 \times \text{KV head 数} \times \text{head 维度} \times \text{每元素字节数}
$$

Llama-3-70B 有 80 层、8 个 KV head、每个 head 128 维，用 BF16：

| 项 | 计算 | 结果 |
|---|---|---:|
| 每 token 每层 | 2 × 8 × 128 × 2 B | 4 KB |
| 每 token 全部层 | 4 KB × 80 | 320 KB |
| 4096 token 的请求 | 320 KB × 4096 | 1.25 GiB |
| 8192 token 的请求 | 320 KB × 8192 | 2.5 GiB |
| 4096 token、8 卡 TP，每张卡 | 1 个 KV head | 160 MiB |

Table: Llama-3-70B 的 KV cache 大小

> [!NOTE] MLA 模型的 KV 小得多
> DeepSeek-V3 一类用 MLA 的模型，每 token 每层只存一个 512 维的压缩向量加 64 维的位置部分，BF16 下 1152 字节，61 层约 70 KB，比上面的 320 KB 少 4～5 倍。但 TP 的每张卡存的是**同一份**，不再按 head 切开，下一章会用到这一点。

### 3. 最短要多久

按一张 GPU 配一张 400 Gb/s 网卡算，单向 50 GB/s：

| 场景 | 时间 |
|---|---:|
| 8 张卡各传 160 MiB，走各自的网卡 | 约 3.4 ms |
| 1.25 GiB 全挤到一张网卡 | 约 27 ms |

Table: 一个 4096 token 请求的 KV 传输时间下界（按线速推算）

实际到不了线速，大块传输按九成算是 3.7 ms。

和 prefill 本身比：4096 token 的 70B 前向约 $$2 \times 70 \times 10^9 \times 4096 \approx 5.7 \times 10^{14}$$ 次浮点运算，8 张 H100（每张标称 989 TFLOPS）利用率按 50% 算是 145 ms，按 30%～36% 算约 200 ms。3.4 ms 不到它的 3%，值得搬；挤到一张网卡上的 27 ms，就占到一成多了。

![KV 传输的账：8 张网卡并行 3.4 ms，挤到一张 27 ms](/img/in-post/inference-communication-kv-transfer-budget.svg)

**所以这笔账看的是带宽，而且是「每张网卡是不是都用上了」。**

## 三、什么时候搬，谁搬给谁

### 1. 什么时候搬：按请求，不按层

有三种时机：

![KV 什么时候传：一次性、按层流水与请求粒度](/img/in-post/inference-communication-kv-transfer-timing.svg)

- **prefill 结束后一次搬完**：最简单，但这段时间全部算进首个 token 的等待里。
- **按层流水**：第 l 层算完就开始搬第 l 层，和后面各层的计算重叠，只暴露最后一层的时间。代价是一次变成 80 次，每张卡每次 2 MB，每次都要提交和通知。
- **按请求搬，重叠发生在请求之间**：vLLM 自带的两种 connector 都这样做。网卡搬请求 A 的时候，prefill 侧在算请求 B，decode 侧在给别的请求生成 token。单个请求多等几毫秒，但两边的 GPU 都没有闲着。

vLLM 的接口给按层流水留了位置，但 NIXL 和 Mooncake 的实现都是空的：

```python title="NixlConnector 的按层钩子是空实现"
def wait_for_layer_load(self, layer_name: str) -> None:
    """NixlConnector does not do layerwise saving."""
    pass

def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs) -> None:
    """NixlConnector does not save explicitly."""
    pass
```

默认的做法是 decode 侧来读，prefill 侧根本不「发送」，按层就没有人来发起。

### 2. 谁搬给谁：按 KV head 对应

prefill 和 decode 可以用不同的卡数：prefill 吃算力，适合多用几张卡；decode 吃显存带宽，适合拆成更多的小实例。TP 按 head 把 KV 切到各张卡上，所以卡数不同时，**要按 head 找对端**：

![异构 TP 下的 KV head 映射（8 个 KV head）：两边卡数不同时，每个 decode rank 读哪些 prefill rank 的哪一段](/img/in-post/inference-communication-kv-head-mapping.svg)

- **(a) decode 的卡更多**（2 → 8）：每个 decode rank 只找一个 prefill rank，读其中属于自己的那一个 head。4 张卡一起读同一张卡，正好让 4 张网卡同时工作。
- **(b) prefill 的卡更多**（8 → 2）：每个 decode rank 要找 4 个 prefill rank，把 head 拼齐。
- **(c) head 比卡还少**（4 个 head、8 张卡）：有几张 prefill 卡存着同一个 head，只读其中一份。

源码在 `compute_tp_mapping` 里算这张对应表，两边第一次握手时算一次：

```python title="compute_tp_mapping：本地 rank 该读哪几个远端 rank"
# vllm/distributed/kv_transfer/kv_connector/v1/nixl/tp_mapping.py，有删节
if is_mla or tp_size >= remote_tp_size:
    # !ref map-one
    attn_ranks = [tp_rank * remote_tp_size // tp_size]
else:
    abs_tp = remote_tp_size // tp_size
    start = tp_rank * abs_tp
    heads = np.arange(start, start + abs_tp) * total_num_kv_heads // remote_tp_size
    # !ref map-dedup
    _, unique_idx = np.unique(heads, return_index=True)
    attn_ranks = (start + np.sort(unique_idx)).tolist()
```

- [只找一个](#map-one)：对应 (a)。用 (a) 里的 decode rank 5 代进去：5 × 2 ÷ 8 = 1，读 prefill rank 1；另有一个偏移量 `rank_offset_factor` = 5 % 4 = 1，表示读其中的第 2 个 head，也就是 h5。
- [去重](#map-dedup)：对应 (c)。decode rank 0 要的 4 个远端 rank 上，head 编号是 0、0、1、1，去重后只读 rank 0 和 rank 2。
- **MLA** 也走第一个分支：每张卡存的都一样，读一份就够，按 rank 分散到不同的对端，免得都去读同一张卡。

每个 rank 只和自己要读的那几个 rank 建立连接。

## 四、为什么用单边 RDMA，不用 NCCL

要搬的东西已经清楚了：一批「从对端的这个地址，搬到我的那个地址」。NCCL 也有点对点的 send / recv，为什么不用？

![为什么 KV 传输不用 NCCL：成员变化与失败隔离](/img/in-post/inference-communication-why-not-nccl.svg)

**1、对端随时会变。** NCCL 的 communicator 要所有成员一起建（[《NCCL 架构（上）》](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#二bootstrap各个-rank-怎样互相找到)），加一个 prefill 实例，大家都得重来。而每个请求发给哪台机器，是路由临时决定的。

**2、只是搬，不求和。** NCCL 的 send / recv 要两边同时调用，数据经 channel buffer 中转，由 GPU 上的 kernel 来搬。这里只需要[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html#六发送与完成单边与双边操作)讲的单边操作：一方给出地址，网卡直接读写两边的显存，**对端的 CPU 和 GPU 都不参与**。

**3、不能打扰正在跑的计算。** decode 实例正在回放 CUDA Graph，往里面插一个通信 kernel 就会打断它，还要占 GPU 的计算单元（[《PyTorch 的通信栈》](/pytorch-communication-stack-processgroupnccl-and-streams.html#六async_optrue-与计算通信重叠)讲过这种争抢）。网卡搬数据时，GPU 不知道有传输发生，由 CPU 线程查询有没有搬完。

**4、一个实例出错，不能连累别人。** NCCL 里一个 rank 出错，整个 communicator 都要 abort。RDMA 的连接是两两独立的，一条断了，只影响用到它的请求。

> [!NOTE] 传输失败的请求怎样处理
> 由 `kv_load_failure_policy` 决定：默认 `fail`，这个请求直接报错结束；设成 `recompute`，decode 侧自己把缺的部分重新算一遍。

所以 KV 传输需要的是三样东西：

1. **注册内存**：启动时把整个 KV cache 登记给网卡，只做一次。
2. **单边 READ / WRITE**：一次提交一批地址对。
3. **完成通知**：告诉对端「搬完了，可以释放了」。

NIXL、UCX、Mooncake Transfer Engine 提供的都是这三样。剩下的问题是谁来发起：接收方来读，叫 **pull**；发送方去写，叫 **push**。

## 五、pull：decode 侧来读

这是 vLLM 的默认做法，由 `NixlConnector` 实现。

### 1. 两个角色：决定搬什么，执行怎样搬

vLLM 里所有的 KV 传输方式都实现同一个基类 `KVConnectorBase_V1`。同一个类会建两种实例：

![KVConnectorBase_V1：scheduler 侧决定传什么，worker 侧执行怎样传](/img/in-post/inference-communication-kvconnector-roles.svg)

- **scheduler 侧**：决定哪个请求要搬、搬哪些块，结果装进 `KVConnectorMetadata`，跟着每一步的调度结果发给 worker。
- **worker 侧**：每张卡一个。把块编号变成地址，发起传输，查有没有搬完，再报告回去。

本篇讲 worker 侧。scheduler 侧只要知道它给出的是「本地块编号、远端块编号、远端在哪里」。

### 2. 主干四步

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：NixlConnector 的 pull 分四步：注册只在启动时做，握手只在第一次遇到对端时做，READ 和通知每个请求一次
flowchart TB
  subgraph once["只做一次"]
    direction TB
    S1["<b>① 注册</b><br/>• 启动时，两边各自做<br/>• 整个 KV cache 登记给网卡"]
    S2["<b>② 握手</b><br/>• 第一次遇到某个 prefill 实例时<br/>• 拿到对端的地址、块大小、块数"]
    S1 --> S2
  end
  subgraph each["每个请求一次"]
    direction TB
    S3["<b>③ READ</b><br/>• decode 分好空块，算出地址对<br/>• 交给网卡，马上返回"]
    S4["<b>④ 通知</b><br/>• 搬完自动告诉 prefill 侧<br/>• prefill 侧释放这些块"]
    S3 --> S4
  end
  S2 --> S3
  classDef a fill:#e3f2fd,stroke:#1565c0;
  classDef b fill:#e8f5e9,stroke:#2e7d32;
  class S1,S2 a;
  class S3,S4 b;
```

**① 注册。** 网卡要读写显存，得先知道这块显存在哪、不会被挪走，这就是[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html#四内存注册mr-与-mr-cache)讲的内存注册。KV cache 是启动时一次分配好的大块显存，所以整块登记一次，以后不再付这个开销：

```python title="register_kv_caches：向 NIXL 登记整块 KV cache"
descs = self.nixl_wrapper.get_reg_descs(ranges_for_mem_type, mem_type)   # "VRAM" 或 "DRAM"
self.nixl_wrapper.register_memory(descs, backends=self.nixl_backends)
```

**② 握手。** 两边互相要知道对方的情况：网络地址、每层 KV 从哪个地址开始、一块多大、一共多少块。prefill 侧用一个普通的 ZMQ 端口对外提供这些信息（`VLLM_NIXL_SIDE_CHANNEL_HOST` / `PORT`，默认 `localhost:5600`）。decode 侧第一次遇到这个实例时来取，先比对一个兼容性 hash，不一致就拒绝，再算出上一章的对应表，建立连接。**这个端口只传控制信息，KV 不走这里。**

**③ READ。** 每个 decode step 开始时，`start_load_kv` 处理新到的请求：

```python title="_read_blocks：把一批块交给网卡去读"
# vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py，有删节

# !ref rb-notif
notif_id = f"{remote_request_id}:{expected_consumers}".encode()
# ...

# !ref rb-desc
remote_block_descs_ids = self._compute_desc_ids(block_ids=remote_block_ids, ...)
local_block_descs_ids = self._compute_desc_ids(block_ids=local_block_ids, ...)
handle = self.nixl_wrapper.make_prepped_xfer(
    "READ",
    local_xfer_side_handle, local_block_descs_ids,
    remote_xfer_side_handle, remote_block_descs_ids,
    notif_msg=notif_id,
)
# !ref rb-go
self.nixl_wrapper.transfer(handle)
self._recving_transfers[request_id].append(handle)
```

- [`_compute_desc_ids`](#rb-desc) 把块编号变成地址对的编号，下一小节细看。
- [`transfer`](#rb-go) 交给网卡就返回，不等搬完。以后每一步用 `check_xfer_state(handle)` 查一次。

**④ 通知。** 搬完时 NIXL 自动把 [`notif_id`](#rb-notif) 发给 prefill 侧，内容是「请求编号:一共有几个 rank 来读」。卡数不同时，几个 decode rank 会读同一个 prefill rank，**数够这个数，才能释放**。如果 decode 侧已经有这段前缀的缓存，什么都不用读，就直接发通知。

> [!NOTE] NIXL 的线程数为什么要限制
> NIXL 的 UCX 线程默认 4 个。每个线程都要占网卡上的一种寄存器页（UAR，写它就能通知网卡开工），占太多，同一台机器上别的组件就分不到了，例如 DeepEP 用的 NVSHMEM 会初始化失败，报 `mlx5dv_devx_alloc_uar` 错误。改大 `num_threads` 前要想到这一点。

### 3. 块编号怎样变成地址对

vLLM 把 KV cache 分成固定大小的块，默认一块放 64 个 token。每一层都有自己的一大片显存，按块编号排列。所以一个块编号，在 80 层里对应 80 个地址：

![block 编号怎样变成网卡要搬的地址对：按位置配对，每层展开一次](/img/in-post/inference-communication-kv-block-to-address.svg)

- 注册之后，本地所有「层 × 块」的地址已经交给 NIXL 准备好；握手之后，远端的也准备好了。**每次传输只要给出两串编号**，不再传地址。
- 一块在一张卡上是 64 token × 512 字节 = 32 KB。K 和 V 在 v0.35.0 里紧挨着放，所以一层的一块就是一段。
- 4096 token 是 64 块，80 层就是 5120 段，合计 160 MiB。

> [!NOTE] 为什么布局里 head 排在 token 前面
> NIXL connector 要求 KV cache 按「层、块、head、token、内容」的顺序存放。同一个 head 的 64 个 token 连在一起，两边卡数不同时，要读的那个 head 在块里正好是连续的一段；token 在前，就会碎成 64 小段。

### 4. 一个请求从头到尾

把两边的 scheduler、worker 和前面的路由放到同一张时间图上。编号对应图下的说明，蓝色的 1～3 只在第一次发生：

![NixlConnector 一个请求的生命周期：1～3 握手，4～7 prefill，8～17 decode 侧读取、通知、开始生成](/img/in-post/inference-communication-nixl-request-timeline.svg)

| 阶段 | 编号 | 发生了什么 |
|---|---|---|
| 握手 | 1 | decode worker 向 prefill 侧的 ZMQ 端口要信息 |
| ^^ | 2 | prefill scheduler 返回网络地址、每层起始地址、块数与块大小 |
| ^^ | 3 | decode worker 算出对应表，建立连接，准备好远端的地址 |
| prefill | 4 | 路由把请求 A 发给 prefill 实例 |
| ^^ | 5、6 | prefill 算完，KV 留在显存里 |
| ^^ | 7 | 返回首个 token，以及块编号和自己的位置 |
| 搬运 | 8 | 路由把请求 A 连同这些信息发给 decode 实例 |
| ^^ | 9、10 | decode scheduler 分好空块，把两边的块编号交给 worker |
| ^^ | 11 | decode worker 发起 READ。这时 prefill 侧在算请求 B，decode 侧在给别的请求生成 token |
| ^^ | 12 | decode worker 每一步查一次有没有搬完 |
| 收尾 | 13、14 | 搬完，通知 prefill worker；数够了就算发送完成 |
| ^^ | 15 | prefill scheduler 释放请求 A 的块 |
| ^^ | 16、17 | decode scheduler 知道 KV 到齐，请求 A 开始生成 |

Table: 一个请求在 pull 方式下的 17 步

### 5. 没有人来读怎么办：租约

prefill 侧算完以后，块不能马上释放，要等 decode 侧读走。但 decode 实例可能崩溃，请求可能取消，通知也就永远不来。所以每个请求的块有一个**租约**：

![P 侧的 block 保留多久：每 5 秒心跳续期，没有心跳则 30 秒到期收回](/img/in-post/inference-communication-kv-lease.svg)

- 初始 30 秒（`kv_lease_duration`），decode 侧每 5 秒发一次心跳，把到期时间往后推到「现在 + 20 秒」。请求还在 decode 侧排队，心跳也照发。
- 到期还没有人来，块就收回，指标 `vllm:nixl_num_kv_expired_reqs` 加 1。
- decode 侧也记着到期时间，太晚了就不再去读，免得读到已经分给别的请求的块。

## 六、push：prefill 侧来写

反过来，也可以由 prefill 侧算完就写过去，用的是 RDMA WRITE：

![NIXL 的 READ 与 Mooncake 的 WRITE：谁发起](/img/in-post/inference-communication-read-vs-write.svg)

写的一方要知道往哪里写，所以 decode 侧得先分好空块，把编号告诉 prefill 侧。vLLM 里有两种实现。

### 1. NixlPushConnector：先登记，再配对

把 `kv_connector` 设成 `NixlPushConnector`，或者给 `NixlConnector` 加上 `"transfer_mode": "push"`。注册、握手、块编号变地址，都和 pull 一样，不同的是由谁发起：

1. 路由把请求**同时**发给两边。
2. decode 侧分好空块，用一条 NIXL 通知（`PUSH_REG`）告诉 prefill 侧：我是谁，请求编号是什么，块编号有哪些。
3. prefill 侧算完，找到这个登记，发起 WRITE。
4. 写完通知 decode 侧，decode 侧开始生成；prefill 侧自己知道写完了，直接释放。

登记和算完，哪个先到不一定。prefill 侧用两张表来配对：

![push 时 P 侧怎样把两边配上：先到的记在表里，后到的查另一张表](/img/in-post/inference-communication-kv-push-match.svg)

这些事由一个单独的后台线程（`nixl-push-writer`）来做，不占用跑模型的主线程。

### 2. MooncakeConnector

[Mooncake](https://github.com/kvcache-ai/Mooncake) 是月之暗面开源的 KV 缓存与传输项目。vLLM 的 `MooncakeConnector` 用它的 Transfer Engine，也是 prefill 侧写：

- 启动时用 `batch_register_memory` 登记整个 KV cache，对应 NIXL 的 `register_memory`。
- decode 侧把请求和自己的块地址发给 prefill 侧。prefill 侧等这个请求算完，把两边都连续的块合并成更长的段，再发起一批 WRITE。
- WRITE 是同步调用，会等到写完，所以放在一个线程池里做（`num_workers`，默认 10 个），主线程不受影响。
- 传输协议由 `mooncake_protocol` 指定，默认 `rdma`，也可以用 `tcp`。

### 3. pull 与 push 怎样选

| | pull（READ） | push（WRITE） |
|---|---|---|
| 谁发起 | decode 侧 | prefill 侧 |
| 什么时候能开始 | prefill 算完，decode 侧收到请求并分好块之后 | prefill 一算完，前提是 decode 侧已经登记 |
| decode 侧的显存 | 要读的时候才分 | 提前分好，等 prefill 的时候占着 |
| 谁来等 | prefill 侧等对方来读，用租约兜底 | decode 侧等对方来写，用超时兜底 |
| 路由 | 先发 prefill，拿到结果再发 decode | 两边同时发 |
| 实现 | `NixlConnector`（默认） | `NixlPushConnector`、`MooncakeConnector` |

Table: pull 与 push 的对照

**说明**：

- **push 少一个来回**：pull 要等 prefill 的结果经路由转到 decode 侧，才能开始读；push 时地址已经在手里，算完马上写。
- **pull 省 decode 的显存**：空块不用提前占着。decode 显存紧、排队长的时候，这一点更要紧。
- **搬运本身没有差别**：都是网卡直接读写显存，走的带宽也一样。

先用默认的 pull；首个 token 的等待里，「prefill 算完到开始传」这一段明显时，再试 push。

## 七、传输库怎样选路

前两章的 READ 和 WRITE 都是调用传输库。库下面到底走哪条路，调用者看不出来：走错了**功能完全正常，只是慢一个数量级**。

### 1. NIXL 与 UCX

![NIXL 的层次与 UCX 的自动选路](/img/in-post/inference-communication-nixl-ucx-stack.svg)

**NIXL** 是 NVIDIA 为推理搬数据写的库。它统一的是接口：注册内存、描述地址、READ / WRITE、通知。显存、主机内存、本地磁盘、对象存储，上层都用同一套代码。真正搬数据的是下面的插件，vLLM 默认只用 UCX。

**UCX** 是高性能计算领域的通用通信库，Open MPI 默认也用它。它知道很多种传输方式，会按两端的位置自动选一种：

| 两端在哪里 | 选的传输方式 | 数据怎样走 |
|---|---|---|
| 同一台机器 | `cuda_ipc` | NVLink，和上篇 custom all-reduce 用的是同一种能力 |
| 跨机器，GPUDirect RDMA 可用 | `rc_mlx5` / `dc_mlx5` | 网卡直接读写显存 |
| 跨机器，GPUDirect RDMA 不可用 | 加上 `cuda_copy` | 先拷到主机内存，再走网卡 |
| 没有可用的 RDMA | `tcp` | 走普通网络 |

Table: UCX 按两端位置选的传输方式

后两行就是「慢但不报错」的来源。用 UCX 自己的环境变量控制和观察（具体取值以安装的 UCX 版本为准）：

- `UCX_TLS=rc,cuda_copy,cuda_ipc`：只允许这几种，不让它退到 TCP。
- `UCX_NET_DEVICES`：只用哪几张网卡。
- `UCX_LOG_LEVEL=info`：打印实际选了什么。

> [!NOTE] 和 NCCL 的网络传输有什么不同
> 两者都在 verbs 之上组织 RDMA 请求。NCCL 为集合通信设计：proxy 线程配合 GPU kernel，只用 WRITE 往前推。UCX 面向通用场景：可以读、可以写、可以发消息，GPU 只是内存的一种。

> [!NOTE] 握手线程要先绑定 GPU
> UCX 初始化时如果当前线程没有绑定 GPU，会把 `cuda_ipc` 关掉，同一台机器里也不走 NVLink。vLLM 的握手在后台线程里做，所以源码里先调 `set_device`。自己写 connector 时容易漏掉这一步。

### 2. Mooncake Transfer Engine

它自己管多网卡：把一次传输切成片，按拓扑选离 GPU 近的网卡，一条路失败了换另一条重试。这些事 UCX 要靠配置，它内置在库里。用 `device_name` 可以限定网卡，不设就由它自己选。

### 3. GPUDirect 用不了时：经主机内存中转

`kv_buffer_device` 决定登记的是显存还是主机内存：

![kv_buffer_device：显存直传与经主机内存中转两条路径](/img/in-post/inference-communication-kv-host-buffer.svg)

- `cuda`（默认）：登记显存，网卡直接读写。
- `cpu`：在主机内存里开一份同样形状的缓冲区。prefill 侧先拷出来，搬过去以后 decode 侧再拷回显存，多两次 PCIe 拷贝，每次约 2.6 ms。

云主机不支持 GPUDirect RDMA、驱动受限的时候，`cpu` 是可用的退路。

### 4. 几条路放在一起

| | NCCL send / recv（对照） | NixlConnector | MooncakeConnector | NIXL + 主机内存 |
|---|---|---|---|---|
| 谁发起 | 两边同时调用 | decode 侧 READ（push 时 prefill 侧 WRITE） | prefill 侧 WRITE | 同 NIXL |
| 谁来搬 | GPU kernel 加 proxy 线程 | 网卡 | 网卡 | 网卡，加两次 PCIe 拷贝 |
| 建立连接 | 全体成员一起 | 两两，第一次遇到时 | 两两，第一次遇到时 | 同 NIXL |
| 登记什么 | 不用登记，经 channel buffer 中转 | 整个 KV cache（显存） | 整个 KV cache（显存） | 主机内存缓冲区 |
| 会不会打扰计算 | 会，占 stream 和计算单元 | 不会 | 不会 | 拷贝占一点 |
| 出错影响谁 | 整个 communicator | 这一个请求 | 这一个请求 | 这一个请求 |
| 依赖什么 | NCCL | GPUDirect RDMA，或同机 NVLink | 同左 | 不依赖 GPUDirect |

Table: KV 传输各种做法与 NCCL 的对照

> [!NOTE] 其他 connector
> 同一个接口下还有别的实现：LMCache、FlexKV、Mooncake Store 把 KV 存到主机内存或远端存储，给以后的请求复用；MoRI 是 AMD 平台上的 RDMA 传输；`MultiConnector` 把几种组合起来用。它们解决的多是「存在哪里」，搬运用的仍是本章讲的这几条路。

## 八、排障：KV 传得慢

### 1. 先看指标

现象通常是 decode 侧首个 token 等得久。v0.35.0 有几个指标可以直接看：

| 指标 | 说明什么 |
|---|---|
| `vllm:nixl_xfer_time_seconds` | 每次传输用了多久，不含握手和排队 |
| `vllm:nixl_bytes_transferred` | 每次传了多少字节，除以上一行就是带宽 |
| `vllm:nixl_post_time_seconds` | 提交一次传输花了多久，块多时会变长 |
| `vllm:nixl_num_failed_transfers` | 失败次数 |
| `vllm:nixl_num_kv_expired_reqs` | 没人来读、租约到期的请求数 |

Table: NIXL connector 的主要指标

日志里也有一行汇总，看其中的 `Throughput (MB/s)`。**先算理论值**：每张卡要传的字节 ÷ 每张卡的网卡带宽。达到 70%～90% 是正常的，不到一半就往下查。

### 2. 从路径查到亲和

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：KV 传得慢的判别树：先看是不是经主机内存，再看 UCX 走了哪条路，再看网卡亲和，最后和 ib_write_bw 比
flowchart TB
    START["<b>KV 传得慢</b><br/>• 先算理论值<br/>• 再看 Throughput 差多少"]
    START --> Q1{"kv_buffer_device<br/>是什么？"}
    Q1 -->|"cpu"| HOST["<b>经主机内存中转</b><br/>• 两端各多一次 PCIe 拷贝<br/>• GPUDirect 可用时改回 cuda"]
    Q1 -->|"cuda"| Q2{"UCX 走了哪条路？"}
    Q2 -->|"tcp 或 cuda_copy"| DEG["<b>GPUDirect 没生效</b><br/>• 查 nvidia_peermem 或 DMA-BUF<br/>• 跑一次 ib_write_bw --use_cuda"]
    Q2 -->|"rc_mlx5 / dc_mlx5"| Q3{"每张卡用的是<br/>离自己近的网卡？"}
    Q3 -->|"不是"| AFF["<b>网卡亲和不对</b><br/>• 用 UCX_NET_DEVICES 指定<br/>• 免得 8 张卡挤到一张网卡"]
    Q3 -->|"是"| Q4{"接近 ib_write_bw 吗？"}
    Q4 -->|"差得远"| SW["<b>软件这一侧</b><br/>• 段太多太小<br/>• 几张卡读同一张卡"]
    Q4 -->|"接近"| LINK["<b>已经到上限</b><br/>• 要再快只能加网卡"]
    classDef dec fill:#fff8e1,stroke:#f9a825;
    classDef leaf fill:#e3f2fd,stroke:#1565c0;
    classDef bad fill:#ffebee,stroke:#c62828;
    class Q1,Q2,Q3,Q4 dec;
    class HOST,LINK leaf;
    class DEG,AFF,SW bad;
```

每一步怎样查：

1. **UCX 走了哪条路**：设 `UCX_LOG_LEVEL=info`，看启动后打印的选择。
2. **GPUDirect 有没有生效**：`lsmod | grep nvidia_peermem`，或者确认内核支持 DMA-BUF。再看启动日志 `Registering KV_Caches` 后面有没有登记失败；登记显存失败时，UCX 会不声不响地退到 `cuda_copy`。
3. **网卡亲和**：`nvidia-smi topo -mp` 看每张 GPU 到网卡是 `PIX` / `PXB` 还是 `SYS`（读法见[《硬件互联》](/hardware-interconnect-pcie-nvlink-and-topology.html#六读拓扑两个设备之间走哪条路)）。
4. **这条路的上限**：两台机器之间跑 `ib_write_bw -d <网卡> --use_cuda=<gpu> -s 32768 -q 4`，消息大小用 32 KB，和一段 KV 一样大（用法见[《RDMA 与 GPUDirect》](/rdma-and-gpudirect.html#十测一测与排障诊断工具)）。NIXL 和它的差距就是软件开销。
5. **段太多太小**：一个请求几千段，每段都有处理开销，每段太小时带宽会掉到线速的一两成。加大 `--block-size` 会让每段变大，代价是前缀缓存的粒度变粗。
6. **两边卡数不同**：decode 的卡更多时，几张卡读同一张 prefill 卡，那张卡的网卡出口是共用的，看它的计数器。

### 3. 不是慢，是没传成

| 现象 | 先查 |
|---|---|
| 第一个请求就失败，日志有 `NIXL compatibility hash mismatch` | 两边的 vLLM 版本、模型、attention 后端、pull / push 设置是否一致 |
| 握手连不上 | `VLLM_NIXL_SIDE_CHANNEL_HOST` 默认是 `localhost`，跨机器要改成本机 IP |
| `num_kv_expired_reqs` 一直涨 | decode 侧排队太久，或者路由没有把请求转过去 |
| 请求直接报错结束 | `kv_load_failure_policy` 默认是 `fail`，想让它自己重算就改成 `recompute` |

Table: KV 没有传成时的检查项

## 九、本文小结

### 1. 回到开头的问题

- **要搬多久**：Llama-3-70B、4096 token 是 1.25 GiB。8 张网卡都用上约 3.4 ms，挤到一张约 27 ms。
- **谁搬给谁**：按 KV head 对应。decode 的卡多，几张卡分读一张；prefill 的卡多，一张卡读几张再拼起来。
- **为什么用网卡直接读写**：对端随时变、不求和、不能打扰正在跑的计算、出错不能连累别人，四条 NCCL 都做不到。
- **由谁发起**：默认 decode 侧来读，读完通知；也可以让 prefill 侧来写。没人来读时，租约到期自动收回。
- **慢了先查什么**：先查走了哪条路，再查每张卡是不是用了自己的网卡。

### 2. 用的时候怎样决定

- **要不要分开部署**：每张 GPU 都有自己的网卡、GPUDirect RDMA 可用，传输只占 prefill 的几个百分点，才值得。否则先用 chunked prefill。
- **用哪个 connector**：先用默认的 `NixlConnector`（pull）。等 KV 的时间明显时试 push；已经在用 Mooncake 存 KV 的，用 `MooncakeConnector`。
- **上线前**：跑一次 `ib_write_bw --use_cuda`，记下上限，以后变慢了有得比。

### 3. 测一测：kv_xfer

一台机器上起两个 vLLM 实例，各用 4 张卡，一个只做 prefill，一个只做 decode：

```bash title="comm-probe/kv_xfer/run_pd.sh"
# comm-probe/kv_xfer/run_pd.sh —— 单机两实例示意；跨机时把 VLLM_NIXL_SIDE_CHANNEL_HOST 设成本机 IP
MODEL=${MODEL:-meta-llama/Llama-3.1-70B-Instruct}
KV_P='{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_buffer_device":"cuda"}'
KV_D='{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_buffer_device":"cuda"}'
# UCX 自己的变量：限定传输方式与网卡，按 nvidia-smi topo -mp 给每个实例选网卡
export UCX_TLS=${UCX_TLS:-rc,cuda_copy,cuda_ipc}
export UCX_LOG_LEVEL=${UCX_LOG_LEVEL:-info}
CUDA_VISIBLE_DEVICES=0,1,2,3 UCX_NET_DEVICES=${P_NICS:-all} VLLM_NIXL_SIDE_CHANNEL_PORT=5600 \
  vllm serve $MODEL --port 8100 --tensor-parallel-size 4 --kv-transfer-config "$KV_P" &
CUDA_VISIBLE_DEVICES=4,5,6,7 UCX_NET_DEVICES=${D_NICS:-all} VLLM_NIXL_SIDE_CHANNEL_PORT=5601 \
  vllm serve $MODEL --port 8200 --tensor-parallel-size 4 --kv-transfer-config "$KV_D" &
wait
```

另开一个终端，起代理、发请求、读指标。代理用 vLLM 仓库里的 `tests/v1/kv_connector/nixl_integration/toy_proxy_server.py`，它先把请求发给 prefill 实例，拿到块的位置，再发给 decode 实例：

```bash title="comm-probe/kv_xfer/send.sh：经代理发请求，再读 decode 侧的指标"
MODEL=${MODEL:-meta-llama/Llama-3.1-70B-Instruct}
python toy_proxy_server.py --port 8000 --prefiller-hosts localhost --prefiller-ports 8100 \
  --decoder-hosts localhost --decoder-ports 8200 &
until curl -sf localhost:8000/healthcheck >/dev/null; do sleep 1; done
vllm bench serve --model $MODEL --port 8000 --dataset-name random \
  --random-input-len 4096 --random-output-len 64 --num-prompts 32
python probe.py localhost:8200 400 45.2      # 网卡 Gb/s、ib_write_bw --use_cuda 实测的 GB/s
```

{% raw %}
```python title="comm-probe/kv_xfer/probe.py"
# comm-probe/kv_xfer/probe.py —— 取 decode 侧 /metrics 里的 NIXL 直方图算带宽，与理论值、ib_write_bw 对照
import re, sys, urllib.request
def hist_sum(text, name):                 # prometheus 直方图的 _sum
    m = re.search(rf'^{name}_sum(?:{{[^}}]*}})? ([0-9.e+-]+)', text, re.M)
    return float(m.group(1)) if m else 0.0
metrics = urllib.request.urlopen(f"http://{sys.argv[1]}/metrics").read().decode()
secs, byts = hist_sum(metrics, "vllm:nixl_xfer_time_seconds"), hist_sum(metrics, "vllm:nixl_bytes_transferred")
nic_gbps, ib_write_bw_gbs = float(sys.argv[2]), float(sys.argv[3])   # 例：400  45.2（ib_write_bw --use_cuda 实测 GB/s）
print(f"NIXL:        {byts/1e9:.2f} GB in {secs:.3f} s → {byts/secs/1e9:.1f} GB/s per rank (avg over transfers)")
print(f"theory:      {nic_gbps/8:.1f} GB/s per NIC (unidirectional)   ib_write_bw: {ib_write_bw_gbs:.1f} GB/s")
print(f"efficiency:  {byts/secs/1e9/(nic_gbps/8)*100:.0f}% of NIC, {byts/secs/1e9/ib_write_bw_gbs*100:.0f}% of ib_write_bw")
```
{% endraw %}

**怎样看结果**：

- 单机两个实例之间走的是 `cuda_ipc`（NVLink），会比网卡快。要测网卡，把两个实例放到两台机器上，或者用 `UCX_TLS=rc,cuda_copy` 去掉 `cuda_ipc`。
- 走网卡时，比 `ib_write_bw` 低一两成是正常的软件开销。低一倍以上，按[上一章的顺序](#2-从路径查到亲和)查，多数是退到了 `cuda_copy` 或 `tcp`，或者几张卡挤在一张网卡上。

### 4. 源码与工具位置

<details markdown="1"><summary>展开：本篇涉及的源码文件与工具</summary>

| 内容 | 位置 |
|---|---|
| connector 接口 | vLLM `vllm/distributed/kv_transfer/kv_connector/v1/base.py`：`KVConnectorBase_V1`、`KVConnectorRole`、`KVConnectorMetadata` |
| 注册与配置 | `kv_connector/factory.py`：`KVConnectorFactory`；`vllm/config/kv_transfer.py`：`KVTransferConfig` |
| NIXL 共用部分 | `v1/nixl/base_worker.py`：`register_kv_caches`、`_nixl_handshake`、`add_remote_agent`、`_compute_desc_ids`、`_handle_heartbeat`；`base_scheduler.py`；`metadata.py`；`stats.py` |
| pull | `v1/nixl/pull_worker.py`：`start_load_kv`、`_read_blocks`、`_get_new_notifs`；`pull_scheduler.py`：`request_finished` |
| push | `v1/nixl/push_worker.py`：`_push_writer_loop`、`_xfer_blocks`；`push_scheduler.py`；设计文档 `docs/design/nixl_kv_push_connector.md` |
| 两边卡数不同时的对应 | `v1/nixl/tp_mapping.py`：`compute_tp_mapping`、`TPMapping` |
| Mooncake | `v1/mooncake/mooncake_connector.py`：`MooncakeConnectorWorker`；`v1/mooncake/transfer/te.py`：`TransferEngineBackend` |
| KV 大小 | `vllm/v1/kv_cache_interface.py`：`AttentionSpec`、`MLAAttentionSpec` |
| 环境变量 | `VLLM_NIXL_SIDE_CHANNEL_HOST`、`VLLM_NIXL_SIDE_CHANNEL_PORT`；UCX 的 `UCX_TLS`、`UCX_NET_DEVICES`、`UCX_LOG_LEVEL` |
| 工具 | `ib_write_bw --use_cuda`、`nvidia-smi topo -mp`、`tests/v1/kv_connector/nixl_integration/toy_proxy_server.py` |

Table: 本篇涉及的源码与工具位置

</details>

### 5. 两篇合起来

推理侧的两类通信都绕开了 NCCL 的常规路径，用的是同一个判断过程：

| 问自己 | decode 的 all_reduce（上篇） | KV cache 传输（本篇） |
|---|---|---|
| 时间花在哪 | 等待：14 次握手 | 搬字节：1.25 GiB |
| 要省什么 | 少等几次，多搬字节没关系 | 用满每张网卡，多等几微秒没关系 |
| 由谁搬 | GPU 上的小 kernel，直接读写对端显存 | 网卡，GPU 不参与 |
| 数据到没到怎么知道 | flag，或者数据本身变了 | 完成通知 |
| 去掉了 NCCL 的什么 | 跨机器、大消息、多种算子 | 固定成员、集合语义、求和 |
| 退路 | PyNccl | 经主机内存，或者自己重算 |

Table: 推理侧两类通信的判断过程

**NCCL 解决的是通用问题**：任意大小、任意拓扑、固定的一组卡。推理的这两个场景各有特殊之处，专门写一条路就能更快。换一个新场景，也可以先问表里的前三个问题。

还有一类通信两头都不占：MoE 模型每层两次的 all-to-all。它发给谁由路由结果决定，消息从几 KB 到几 MB，又要跨机器，等待和字节都不能忽略。[《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)讲它。

## 十、自测

1. Llama-3-70B、8 卡 TP，一个 4096 token 的请求，KV 一共多大？每张卡传多少？每卡一张 400 Gb/s 网卡，最短要多久？

   <details markdown="1"><summary>答案</summary>

   每 token 320 KB，× 4096 = 1.25 GiB。8 张卡各一个 KV head，每张 160 MiB。160 MiB ÷ 50 GB/s ≈ 3.4 ms。

   </details>

2. prefill 用 2 张卡，decode 用 8 张卡，一共 8 个 KV head。decode rank 6 读谁的哪一段？

   <details markdown="1"><summary>答案</summary>

   6 × 2 ÷ 8 = 1，读 prefill rank 1，它存着 h4～h7。偏移是 6 % 4 = 2，也就是其中第 3 个，h6。

   </details>

3. KV 传输为什么不用 NCCL 的 send / recv？说出两条。

   <details markdown="1"><summary>答案</summary>

   任选两条：成员要固定，加减实例得全体重建；要两边同时调用，由 GPU kernel 来搬，会打断 decode 的 CUDA Graph 回放；一个 rank 出错，整个 communicator 都要 abort；不需要求和，集合语义用不上。

   </details>

4. pull 方式下，decode 实例读到一半崩溃了，prefill 侧的块会一直占着吗？

   <details markdown="1"><summary>答案</summary>

   不会。没有心跳续期，最后一次心跳之后 20 秒（一次都没有发过则是 30 秒）到期，块收回，`vllm:nixl_num_kv_expired_reqs` 加 1。

   </details>

5. push 比 pull 少等了什么，多付了什么？

   <details markdown="1"><summary>答案</summary>

   少等「prefill 的结果经路由转到 decode 侧、decode 侧再来读」这个来回。多付的是 decode 侧的显存：空块要提前分好，prefill 期间一直占着。

   </details>

6. KV 传输没有报错，带宽只有网卡的十分之一。最可能是什么，怎样确认？

   <details markdown="1"><summary>答案</summary>

   UCX 退到了 `tcp`，或者经 `cuda_copy` 从主机内存中转。设 `UCX_LOG_LEVEL=info` 看实际选了什么；再查 `nvidia_peermem` 或 DMA-BUF，跑 `ib_write_bw --use_cuda` 确认 GPUDirect 可用。

   </details>

[^q0]: Llama-3-70B 每 token 320 KB，4096 token 是 1.25 GiB。8 张卡各传 160 MiB、各用一张 400 Gb/s 网卡，最短约 3.4 ms，不到 prefill 本身的 3%；全挤到一张网卡上约 27 ms。详见[第二章](#二要搬多少一个请求-125-gib)。
[^q1]: 按 KV head 对应。decode 的卡更多时，几张 decode 卡各读同一张 prefill 卡里属于自己的 head；prefill 的卡更多时，一张 decode 卡从几张 prefill 卡读，再拼起来；有重复的 head 只读一份。详见[第三章](#三什么时候搬谁搬给谁)。
[^q2]: 对端由路由临时决定，NCCL 的成员却是固定的；只是搬数据，不需要求和；decode 的 GPU 正在回放 CUDA Graph，不能插进通信 kernel；一个实例出错不能连累别的请求。单边 RDMA 由网卡直接读写两边的显存，四条都满足。详见[第四章](#四为什么用单边-rdma不用-nccl)。
[^q3]: 默认是 decode 侧来读（pull），读完后 NIXL 自动发通知，prefill 侧数够所有读的 rank 才释放；一直没人来读，30 秒的租约到期就收回。也可以让 prefill 侧算完就写过去（push），写完它自己就知道可以释放。详见[第五章](#五pulldecode-侧来读)、[第六章](#六pushprefill-侧来写)。
[^q4]: 先看走了哪条路：是不是设成了经主机内存中转，UCX 有没有退到 `tcp` 或 `cuda_copy`，这两种都不报错，只是慢。再看每张 GPU 用的是不是离自己最近的网卡，最后和 `ib_write_bw --use_cuda` 对照。详见[第八章](#八排障kv-传得慢)。
