---
layout: post
series: operator-development
title: "算子开发（06）：attention 后端与 KV cache（上）——KV 怎样排、写、读"
subtitle: "Attention Backends and the KV Cache, Part 1: How K and V Are Laid Out, Written and Read"
tags: [Operator, Kernel, vLLM, Attention, KV-Cache, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-08-23
---

> **更新 @2026-12-30**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布）。Triton kernel 的运行输出取自 Triton 3.9.0 的解释器（kernel 按 3.8.0 写）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

Llama 3 8B 的一层 decoder 里，attention 在模型代码里只有一行：

```python title="vllm/model_executor/models/llama.py：LlamaAttention.forward（v0.35.0，节选）"
qkv, _ = self.qkv_proj(hidden_states)
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
q, k = self.rotary_emb(positions, q, k)
attn_output = self.attn(q, k, v)
output, _ = self.o_proj(attn_output)
```

`self.attn` 是 vLLM 的 `Attention` 层。它接到的 `q`、`k`、`v` 只有**本步新 token** 的那几行：decode 时每个请求 1 行。可是 attention 要用到这个请求**全部历史 token** 的 K、V。历史的 K、V 放在一块跨步存在的显存里，叫 [KV cache](# "tip: 把每个历史 token 在每一层算出的 K、V 存下来的缓存；下一步直接读，不用把历史重算一遍。第二章讲它为什么存在。")。所以这一行调用背后有两个动作：先把本步的 K、V 写进 KV cache，再读出全部历史来算。

vLLM 把「写 KV、读 KV、算 attention」这一组实现叫 **attention 后端**（backend），启动时为每个 attention 层选定一个，之后整个进程都用它。v0.35.0 的登记表 `AttentionBackendEnum` 里有 54 个名字，实现在 `vllm/v1/attention/backends/` 的 32 个 Python 文件和 `mla/` 子目录的 24 个里。用 `--attention-backend FLASHINFER` 把 H100 上默认的 `FLASH_ATTN` 换掉时，换掉的不只是那个算 attention 的 kernel，还有每步给它准备参数的代码、它能接受的 KV cache 块大小和数据类型。本文的核心问题是：

> **为什么换 attention 实现要整个后端一起换？[^q0] 一个 GPU kernel 怎样在分页的 KV cache 里直接找到一个请求的全部历史？[^q1]**

> **attention 的 kernel 读的是一块别人替它写好的显存。显存怎么排、谁来写、每步告诉 kernel 去哪里读，这三件事必须和 kernel 对得上，所以它们和 kernel 一起构成一个后端，要换只能一起换。**

读完本文，应该能自己写出一个直接读分页 KV cache 的 decode kernel，并说得出 FlashAttention、FlashInfer、Triton、CPU、ROCm、FlexAttention 和 MLA 几类后端在排法、写法、读法、元数据上各差在哪。启动时选哪个后端、怎样把自己的后端接进 vLLM，在[《attention 后端与 KV cache（下）——怎样选、怎样接进 vLLM》](/attention-backends-selection-and-integration.html)。

## 一、总览

### 1. 两篇合起来回答什么

两篇围绕一个问题：**一个 attention 后端由什么组成，怎样自己写一个并用起来**。按「kernel 本身」和「引擎怎样用它」分开：上篇只看 kernel 和它读写的那块显存，讲 KV 的排法、写法、读法，写出的 kernel 用脚本就能跑；下篇看引擎，讲启动时怎样选中一个后端、每一步怎样调到它。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：上、下两篇的主线：从 KV cache 的排法、写法、读法，到选后端和接进 vLLM
flowchart TB
    subgraph U["上篇：KV 怎样排、写、读"]
        direction TB
        A1["<b>算什么</b><br/>• 一行 q 对全部历史的 K、V<br/>• 历史存进 KV cache，按块分页"]
        A2["<b>四样东西</b><br/>• 一块显存、写的函数、读的 kernel、每步的元数据<br/>• 两两之间有约定"]
        A3["<b>各后端的取舍</b><br/>• 同一个逻辑形状，排法、写法、读法、元数据各不同<br/>• 结论：要换就整个后端一起换"]
        A1 -- "写成代码" --> A2
        A2 -- "真实后端怎样做这四样" --> A3
    end
    subgraph D["下篇：怎样选、怎样接进 vLLM"]
        direction TB
        B1["<b>启动时选谁</b><br/>• 平台给优先级表，后端自己检查<br/>• 都不合格就报错，没有兜底"]
        B2["<b>一个后端交什么</b><br/>• 三个类：声明、每步的元数据、每层的读写<br/>• CUDA Graph 对它们的约束"]
        B3["<b>自己写一个</b><br/>• 把上篇的 Triton kernel 接进去<br/>• 登记、选中、验收"]
        B1 -- "选中之后，引擎调哪些方法" --> B2
        B2 -- "逐个方法填上" --> B3
    end
    A3 -- "这么多后端，启动时用哪个" --> B1
    classDef b fill:#e3f2fd,stroke:#1565c0
    classDef e fill:#e8f5e9,stroke:#2e7d32
    class A1,A2,A3 b
    class B1,B2,B3 e
```

| 篇 | 回答的问题 | 读完能做什么 |
|---|---|---|
| 上（本文） | KV 在显存里怎样排，本步的怎样写进去，历史怎样读出来；为什么不能只换其中一样 | 写一个直接读分页 KV cache 的 kernel |
| [下](/attention-backends-selection-and-integration.html) | 启动时选中哪个后端；一个后端要实现哪些方法，各在什么时候被调 | 把这个 kernel 接成一个能选中的 vLLM 后端 |

表：上、下两篇的分工

### 2. 本篇主线

本篇按**从算法到真实实现**的顺序走：先手算，再写最小实现，再看真实的显存怎样排，写出 GPU 上的读取 kernel，最后逐个看 vLLM 的后端，以及 KV 存得更小、块表里内容变了时怎样读。

全文用同一批请求：**R0 刚进来，prefill 3 个 token；R1 到 R4 已经跑了几步，各 decode 1 个 token**，本步一共 7 个 token。它们和[《LoRA》](/lora-operators.html#2-一批请求怎样拼成行)里的是同一批，这里补上每个请求的历史：R1 已有 6 个 token，R2 有 3 个，R3 有 4 个，R4 有 1 个。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：本篇主线：从手算一步 attention，到读懂 vLLM 各后端怎样排、写、读 KV
flowchart TB
    subgraph GA["算什么、怎么写（第二、三章）"]
        direction TB
        C2["<b>一步 attention 与分页 KV cache（第二章）</b><br/>• 一行 q 对 3 个历史 token 手算<br/>• KV cache 为什么存在、为什么分页<br/>• 5 个请求的块表、slot 与元数据"]
        C3["<b>最小实现（第三章）</b><br/>• 分配 KV cache、按 slot_mapping 写、按 block_table 读<br/>• prefill、decode、混合 batch 与不分页的结果对照<br/>• 四样东西两两之间有约定"]
        C2 -- "把例子写成代码" --> C3
    end
    subgraph GB["在 GPU 上怎样排、怎样读（第四、五章）"]
        direction TB
        C4["<b>KV cache 在显存里怎样排（第四章）</b><br/>• 整个模型一块缓冲区，每层一个视图<br/>• 逻辑形状固定 [B, H, N, C]，物理布局有 6 种<br/>• 同一个 K 在两种布局下的地址<br/>• 后端在哪三处提要求"]
        C5["<b>Triton decode kernel（第五章）</b><br/>• 逐页查块表，用步长算地址<br/>• online softmax 边读边累加<br/>• 和第三章的结果对拍"]
        C4 -- "有了步长，kernel 就能自己找到每一页" --> C5
    end
    subgraph GC["现有实现（第六到八章）"]
        direction TB
        C6["<b>现有后端各怎么做（第六章）</b><br/>• FlashAttention、FlashInfer、Triton、CPU<br/>• ROCm、FlexAttention、MLA<br/>• 对比：为什么不能只换读取 kernel"]
        C7["<b>FP8 与 NVFP4 KV cache（第七章）</b><br/>• scale 从哪来<br/>• 两种读法：先还原，或把 scale 并进分数"]
        C8["<b>滑动窗口与 prefix caching（第八章）</b><br/>• 窗口外的整块换成 0 号块<br/>• 命中的 token 不进本步的 query"]
        C6 -- "一个格子里存得更小时" --> C7
        C7 -- "块表里的内容变了时" --> C8
    end
    C3 -- "两个张量换成一整块显存" --> C4
    C5 -- "真实 kernel 还多做了什么" --> C6
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#f3e5f5,stroke:#7b1fa2
    classDef c fill:#fff3e0,stroke:#b45309
    class C2,C3 a
    class C4,C5 b
    class C6,C7,C8 c
```

**说明**：

- **算什么**：手算一个 decode 步，再讲分页 KV cache 的五个名词和每步的元数据（[第二章](#二一步-attention-算什么与分页-kv-cache)）；
- **最小实现**：同一个例子写成 100 行 PyTorch，和不分页的结果对照（[第三章](#三自己实现一个带分页-kv-cache-的-attention)）；
- **显存里怎样排**：一个逻辑形状加六种物理布局，换布局只换步长（[第四章](#四kv-cache-在显存里怎样排)）；
- **Triton kernel**：在 kernel 里查块表、逐页读，和 PyTorch 版对拍（[第五章](#五按块表逐页读的-triton-decode-kernel)）；
- **各后端**：在排法、写入、读取、元数据上各有不同（[第六章](#六现有后端各是怎么做的)）；
- **存得更小**：FP8、NVFP4 的 KV 怎样写、怎样读（[第七章](#七fp8-与-nvfp4-kv-cache)）；
- **块表变了**：滑动窗口和 prefix caching 时 kernel 读到什么（[第八章](#八滑动窗口与-prefix-cachingkernel-读到什么)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一步 attention 与分页 KV cache | 公式与手算<br/>KV cache 为什么存在<br/>为什么分页<br/>block、block_size、block_table、slot_mapping<br/>每步的元数据 |
| 三 | 最小实现 | 分配 KV cache<br/>算 slot_mapping 并写入<br/>按块表读历史并计算<br/>和不分页的实现对照<br/>和真实后端差在哪 |
| 四 | KV cache 在显存里怎样排 | 整个模型一块缓冲区<br/>五个维度与六种布局<br/>同一个 K 在两种布局下的地址<br/>后端在三处提要求 |
| 五 | Triton decode kernel | 逐页读的难点<br/>program 的分工与地址<br/>完整代码<br/>和 PyTorch 版对拍 |
| 六 | 现有后端 | `FLASH_ATTN`<br/>`FLASHINFER`<br/>`TRITON_ATTN`<br/>`CPU_ATTN`<br/>ROCm 的几种<br/>`FLEX_ATTENTION`<br/>MLA 类<br/>对比表 |
| 七 | FP8 与 NVFP4 KV cache | scale 从哪来<br/>四个数的写入与两种读法<br/>各后端怎样读<br/>NVFP4 的一个格子<br/>两种读法的误差 |
| 八 | 滑动窗口与 prefix caching | 窗口外的块换成 0 号块<br/>命中的 token 不重算 |
| 九 | 本文小结 |  |
| 十 | 自测 | 9 道题 |

表：本文的章节安排

版本：vLLM v0.35.0；练习代码在 PyTorch 2.2.2（CPU）上写成。真实尺寸都用 Llama 3 8B：32 层，每层 32 个 query head、8 个 KV head，每个 head 128 维，激活和 KV cache 都是 bf16。

## 二、一步 attention 算什么与分页 KV cache

### 1. 公式与一个手算例子

decode 的一步里，一个请求只有一个新 token。对一个 [head](# "tip: attention 把一个 token 的向量切成若干段，每段各算一次注意力，一段叫一个 head。Llama 3 8B 每层 32 个 head，每个 128 维。")，它的 query 向量 $$q$$ 和这个请求全部 $$L$$ 个 token（含它自己）的 key 向量逐个做点积，除以 $$\sqrt{d}$$（$$d$$ 是 head 的维数），过 softmax 得到 $$L$$ 个权重，再用权重对 $$L$$ 个 value 向量加权求和：

$$
o = \mathrm{softmax}\!\left(\frac{q K^\top}{\sqrt{d}}\right) V
$$

其中 $$K$$、$$V$$ 各是 $$L \times d$$ 的矩阵，一行一个 token。写成循环：

```python title="decode 时一个请求、一个 head 的 attention（纯 Python 循环）"
s = [sum(q[j] * K[t][j] for j in range(d)) / d ** 0.5 for t in range(L)]   # L 个分数
m = max(s)
e = [math.exp(x - m) for x in s]
p = [x / sum(e) for x in e]                                                # L 个权重，和为 1
o = [sum(p[t] * V[t][j] for t in range(L)) for j in range(d)]              # d 个数
```

先看 R0 的最后一行：它的历史是 t0、t1，加上自己 t2，一共 3 个 token（head 维数取 2）：

![一行 q 和三个历史 token 怎样算出输出](/img/in-post/attention-backends-and-kv-cache-operators-one-query.svg)

- **从左往右走一遍**：q 和每个 K 做点积，得 1、2、2；除以 $$\sqrt{2}$$ 再过 softmax，得到加起来是 1 的三个权重；用权重把三行 V 加起来，就是输出；
- **q 用完就丢，K、V 下一步还要用**：下一个 token 来的时候，要和 t0 到 t3 四行 K 做点积。q 只有 1 行，K、V 却会越来越长。

一个 token 有多个 head，各算各的，最后把输出接起来。再给一个 head 1，自己验一遍：

| | q | K（t0、t1、t2） | V（t0、t1、t2） | 权重 | 输出 |
|---|---|---|---|---|---|
| head 0（图里的） | [1, 1] | [1, 0]、[0, 2]、[1, 1] | [1, 0]、[0, 1]、[3, 1] | 0.1978、0.4011、0.4011 | [1.4011, 0.8022] |
| head 1 | [2, 0] | [1, 1]、[0, 1]、[−1, 0] | [0, 1]、[1, 0]、[1, 1] | 0.7679、0.1867、0.0454 | [0.2321, 0.8133] |

表：两个 head 的输入与结果

[prefill](# "tip: 请求进来后的第一步：把整个 prompt 的所有 token 一次算完。之后每步只算一个新 token，叫 decode。") 时一个请求一次进来多个 token，q 有多行。第 i 行只能看到位置不超过自己的那些 token，这条限制叫[因果掩码](# "tip: causal mask：位置 i 的 token 只能对位置 0 到 i 的 token 做注意力，看不到后面的。实现上是把看不到的位置的分数设成负无穷，softmax 后权重为 0。")。R0 正在 prefill，3 行 q 一起算：t1 那一行只看 t0、t1，t0 那一行只看自己。

真实模型里 query head 和 KV head 的数目可以不同。Llama 3 8B 每层 32 个 query head、8 个 KV head，每 4 个 query head 共用一组 K、V，这叫 [GQA](# "tip: Grouped-Query Attention，分组查询注意力：几个 query head 共用一个 KV head，KV cache 按 KV head 数存，省显存。")。KV cache 的大小只和 KV head 数有关。

### 2. KV cache 为什么存在

一个 token 在某一层的 K、V，是这一层的输入向量过 `qkv_proj` 再过 RoPE 得到的。因果掩码保证了一件事：**一个 token 在每一层的输入只取决于它自己和它前面的 token**。后面再来多少 token，前面 token 的 K、V 都不变。所以算过一次就可以存下来。

存与不存，差在每步要算几个 token：

![不存与存：每步要算几个 token 的 K、V](/img/in-post/attention-backends-and-kv-cache-operators-why-cache.svg)

不存的代价：每生成一个 token，都要把这个请求的全部历史 token 重新过一遍 32 层，才能得到它们的 K、V。已有 2048 个 token 时，生成第 2049 个要做 2049 个 token 的前向，而不是 1 个。

存的代价是显存。Llama 3 8B 一个 token 在一层里存 8 个 KV head 的 K 和 V，各 128 个 bf16：

- 一层：8 × (128 + 128) × 2 字节 = 4096 字节；
- 32 层：131072 字节，即 128 KiB；
- 一个 2048 token 的请求：256 MiB。

attention 的 kernel 因此面对的是一块**别的调用写好、自己只读**的显存，这是它和 RMSNorm、线性层最大的不同：RMSNorm 的输入输出都在这一次调用里；线性层多读一份加载时排好的权重（见[《低比特线性层》](/low-bit-linear-layer-operators.html)），之后不再变；attention 读的东西每一步都在变长。

### 3. KV cache 为什么分页

请求会生成多少 token 事先不知道。如果每个请求的 KV 要占一段连续显存，就得按上限预留：

![同样 36 个位置：连续预留与分页各放得下几个请求](/img/in-post/attention-backends-and-kv-cache-operators-why-paging.svg)

- **连续预留**：上限 12，三个请求就把 36 个位置占满，其中 20 个空着，别人用不了；
- **分页**：把显存切成固定大小的**块**（block），请求长到哪里就再要一块，块不必相邻，用一张表记下自己占了哪些。浪费的最多是最后一块的零头。这和操作系统的分页内存是同一个办法。

块由调度器一侧的 `BlockPool` 分配和回收，前缀相同的请求还可以共用块；这些管理逻辑见[《KV Cache：LLM Serving 的第一号内存问题》](/kv-cache-memory-core.html#三一个-kv-block-的完整生命周期分配写入读取归还)，本文只讲 attention 后端这一侧：拿到块号之后怎么写、怎么读。

### 4. block、block_size、block_table、slot_mapping

| 名词 | 是什么 | 谁产生 | 谁用 |
|---|---|---|---|
| block（块） | KV cache 里固定大小的一段，能放 `block_size` 个 token 的 K、V | 启动时一次分配全部块 | 调度器按块分配，kernel 按块读 |
| `block_size` | 一块放几个 token。v0.35.0 的默认值是 64（`CacheConfig.DEFAULT_BLOCK_SIZE`），可以用 `--block-size` 改 | 配置 | 所有人 |
| `block_table` | 每个请求一行，按顺序记这个请求占的块号。第 i 列是位置 i × `block_size` 到 (i + 1) × `block_size` − 1 所在的块 | 调度器分配块，model runner 每步取出本步请求的那几行 | **读**：kernel 顺着它找到一个请求的全部历史 |
| slot | 一个 token 在 KV cache 里的位置。slot 号 = 块号 × `block_size` + 块内偏移 | | |
| `slot_mapping` | 本步每个新 token 一个 slot 号 | model runner 每步由 `block_table` 和 token 的位置算出 | **写**：把本步的 K、V 写到这些 slot |

表：分页 KV cache 的五个名词

5 个请求在一层 KV cache 里占的块，以及本步 7 个新 token 写到哪：

![5 个请求的块表，和本步 7 个 token 写到的 slot（每块 4 个）](/img/in-post/attention-backends-and-kv-cache-operators-paging.svg)

- **R1 走一遍**：新 token 在位置 6，6 // 4 = 1，查块表 R1 行第 1 列得块 1；6 % 4 = 2，是块内第 2 格；slot = 1 × 4 + 2 = 6。它的历史在块 3 和块 1，两块不相邻；
- **R3 刚好要一块新的**：前 4 个 token 填满了块 5，位置 4 落进新分到的块 6；
- **R0 是 prefill**：3 个 token 写进块 2 的前三格；
- 块 0 不分给任何请求：vLLM 的 `BlockPool` 把它留作空块（`null_block`），块表里没用到的格子填 0；
- 一层一块这样的 KV cache，各层用同一张块表和同一份 `slot_mapping`：同一个 token 在每一层都写到同一个 slot 号。

**写用 `slot_mapping`，读用 `block_table`**。写的是本步的几个 token，按 token 给地址最直接；读的是一个请求的全部历史，按块给地址，kernel 才能一次搬一整块。

### 5. 每步的元数据

一个 batch 里各请求本步的 token 数不同（prefill 的有几百上千个，decode 的只有 1 个）。vLLM 不把它们补齐成矩形，而是让所有请求的 token 首尾相接排成一个张量，另外用几个小数组说明哪几行属于哪个请求。这些小数组合称这一步的**注意力元数据**（attention metadata）。5 个请求这一步的元数据，在内存里就是这几个数组：

![一步 attention 的元数据在内存里是哪几个数组](/img/in-post/attention-backends-and-kv-cache-operators-metadata.svg)

- **行的顺序**：decode 的请求在前、prefill 的在后，model runner 每步都这样排（`vllm/v1/worker/gpu/model_runner.py` 的 `sort_batch_req_ids`），所以 R0 在最后。这样排是为了**让 decode 和 prefill 各占连续的一段**：
  - 有的后端对两段用不同的 kernel（第六章的 `FLASHINFER`），只要知道 decode 有几行，切一刀就分开：第 0 到 3 行归 decode，第 4 到 6 行归 prefill。混着排的话，得先按下标把两种行各挑出来，算完再放回原位；
  - 排序集中在 model runner 做一次，各后端都按这个约定来。切分用的公共函数 `split_decodes_and_prefills`（`vllm/v1/attention/backends/utils.py`）就要求 decode 在前；
- **`query_start_loc`** 是前缀和：第 r 个请求占第 `[r]` 到 `[r+1]` − 1 行。R0 是第 4 到 6 行；
- **`seq_lens`** 是算完本步后的总长度，历史加本步。R1 是 6 + 1 = 7；
- **`block_table`** 是请求数 × 每请求最多块数的矩阵，短的补 0；
- 另有两个标量 `max_query_len` = 3、`max_seq_len` = 7，kernel 用来选分支和分配工作区。

这几个数组怎样被用，只看 R1 一个请求：

![元数据怎样被用：以 R1 为例，按 slot_mapping 写，按 block_table 读](/img/in-post/attention-backends-and-kv-cache-operators-write-read.svg)

- **写只用 `slot_mapping`**：每行去自己的 slot，不需要知道谁是谁；
- **读用另外三个**：`query_start_loc` 找到自己的 q（R1 是第 0 行），`block_table` 说去哪几块读，`seq_lens` 说读到第几个为止。

这几个字段在 v0.35.0 里是 `CommonAttentionMetadata` 的成员（`vllm/v1/attention/backend.py`，其中块表的字段名是 `block_table_tensor`），由 model runner 每步填好，再交给各后端加工成自己的格式。加工的过程在[下篇](/attention-backends-selection-and-integration.html#3-attentionmetadatabuilder每步把公共元数据加工成自己的)讲。

## 三、自己实现一个带分页 KV cache 的 attention

这一章用 PyTorch 在 CPU 上把第二章的例子写成代码，验证的是算得对，不是跑得快。代码分四段：

1. 分配 KV cache；
2. 算 `slot_mapping`，按它写入本步的 K、V；
3. 按 `block_table` 读出每个请求的历史并计算；
4. 和不分页的实现对照。

### 1. 分配 KV cache

K、V 各一块四维张量，形状是 `[块数, 每块 token 数, KV head 数, head 维数]`：

```python title="(a) 分配 KV cache"
def alloc_kv_cache(num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float32):
    """K、V 各一块：[num_blocks, block_size, num_kv_heads, head_dim]。"""
    shape = (num_blocks, block_size, num_kv_heads, head_dim)
    return torch.zeros(shape, dtype=dtype), torch.zeros(shape, dtype=dtype)
```

这块张量一次分配、整个进程不再变大小。前两维合起来就是 slot 号：`view(num_blocks * block_size, ...)` 之后，第 s 行就是 slot s。

### 2. 算 slot_mapping 并写入 K、V

```python title="(b) 算 slot_mapping，按它把本步的 K、V 写进去"
PAD_SLOT_ID = -1  # 补齐出来的 token 没有 slot，写入时跳过

def compute_slot_mapping(block_table, query_start_loc, positions, block_size):
    """每个本步 token 一个 slot 号：slot = 块号 * block_size + 块内偏移。"""
    slot_mapping = torch.full((positions.shape[0],), PAD_SLOT_ID, dtype=torch.long)
    for r in range(query_start_loc.shape[0] - 1):
        start, end = int(query_start_loc[r]), int(query_start_loc[r + 1])
        pos = positions[start:end]
        # !ref lab-lookup
        block_numbers = block_table[r, pos // block_size]
        # !ref lab-slot
        slot_mapping[start:end] = block_numbers * block_size + pos % block_size
    return slot_mapping

def write_kv(key_cache, value_cache, key, value, slot_mapping):
    """把本步的 K、V 原地写进 cache。token 数以 slot_mapping 的长度为准。"""
    num_blocks, block_size, num_kv_heads, head_dim = key_cache.shape
    # !ref lab-flat +1
    k_flat = key_cache.view(num_blocks * block_size, num_kv_heads, head_dim)
    v_flat = value_cache.view(num_blocks * block_size, num_kv_heads, head_dim)
    n = slot_mapping.shape[0]
    # !ref lab-valid
    valid = slot_mapping >= 0
    slots = slot_mapping[valid]
    # !ref lab-scatter +1
    k_flat[slots] = key[:n][valid]
    v_flat[slots] = value[:n][valid]
```

![按 slot_mapping 把本步的 K、V 散写进 KV cache](/img/in-post/attention-backends-and-kv-cache-operators-scatter-write.svg)

- `positions` 是本步每个 token 在自己请求里的位置（第几个 token）。[用位置除以块大小查 `block_table`](#lab-lookup) 得到块号，[再乘回去加上偏移](#lab-slot)得到 slot；
- 写入时把 cache 的[前两维合成一维](#lab-flat)，[按 slot 号散写](#lab-scatter)。这是一次原地写：函数没有返回值，结果留在 `key_cache`、`value_cache` 里，下一步还在；
- [`slot_mapping` 里的负数跳过](#lab-valid)。vLLM 为了 CUDA Graph 会把 batch 补齐到固定的几档大小，补出来的行在 `slot_mapping` 里填 −1。真实的写入 kernel 也是这个约定，第六章会看到。

### 3. 按块表读历史并计算

```python title="(c) 按 block_table 取出一个请求的历史，算带因果掩码的 attention"
def gather_history(cache, block_ids, seq_len):
    """按一个请求的块号把它的前 seq_len 个 token 取出来：[seq_len, num_kv_heads, head_dim]。"""
    block_size = cache.shape[1]
    num_used = (seq_len + block_size - 1) // block_size
    # !ref lab-pages
    pages = cache[block_ids[:num_used]]
    return pages.reshape(num_used * block_size, *cache.shape[2:])[:seq_len]

def attend(q, k, v, scale, context_len):
    """q: [Lq, Hq, D]，第 i 行的位置是 context_len + i；k、v: [Lk, Hkv, D]。"""
    num_q, num_q_heads, _ = q.shape
    num_k, num_kv_heads, _ = k.shape
    group = num_q_heads // num_kv_heads  # GQA：group 个 q head 共用一个 KV head
    # !ref lab-gqa +1
    k = k.repeat_interleave(group, dim=1)
    v = v.repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, k) * scale
    q_pos = context_len + torch.arange(num_q).unsqueeze(1)
    k_pos = torch.arange(num_k).unsqueeze(0)
    # !ref lab-mask
    scores = scores.masked_fill(k_pos > q_pos, float("-inf"))  # 因果掩码
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("hqk,khd->qhd", probs, v)

def paged_attention(query, key_cache, value_cache, block_table, query_start_loc,
                    seq_lens, scale):
    """一个 batch 的 attention。query 可以带补齐行，补齐行的输出保持 0。"""
    out = torch.zeros_like(query)
    for r in range(seq_lens.shape[0]):
        start, end = int(query_start_loc[r]), int(query_start_loc[r + 1])
        seq_len = int(seq_lens[r])
        k = gather_history(key_cache, block_table[r], seq_len)
        v = gather_history(value_cache, block_table[r], seq_len)
        # !ref lab-ctx
        context_len = seq_len - (end - start)
        out[start:end] = attend(query[start:end], k, v, scale, context_len)
    return out
```

![按块表取回历史，再决定每行 q 能看哪些位置](/img/in-post/attention-backends-and-kv-cache-operators-gather-and-mask.svg)

- [`cache[block_ids[:num_used]]`](#lab-pages) 按块号取出若干整块，接起来再截到 `seq_len`。R1 是块 3、块 1，接成位置 0 到 7，截到 7 个；
- [`context_len`](#lab-ctx) 是本步之前已有的 token 数。本步第 i 个 token 的位置是 `context_len + i`，[它只能看到位置不超过自己的 K、V](#lab-mask)。R1 是 6，R0 是 0；
- 因为 `write_kv` 先执行，本步 token 自己的 K、V 已经在 cache 里，`gather_history` 读出来的历史包含它们。**先写后读**这个顺序是算对的前提；
- [GQA](#lab-gqa) 在这里直接复制：把每个 KV head 复制 `group` 份。真实 kernel 不复制，而是让几个 query head 读同一段 K、V。

### 4. 和不分页的实现对照

对照实现不用 KV cache：每个请求把自己全部的 K、V 连续存在一个列表里，每步接上新的几行，再交给 PyTorch 自带的 `scaled_dot_product_attention`：

```python title="(d) 对照：连续存放的历史 + PyTorch 自带的 attention"
def reference_attention(q, k_full, v_full, scale, context_len):
    """用 PyTorch 自带的 scaled_dot_product_attention 在连续的历史上算。"""
    num_q, num_q_heads, _ = q.shape
    group = num_q_heads // k_full.shape[1]
    k = k_full.repeat_interleave(group, dim=1).transpose(0, 1)  # [Hq, Lk, D]
    v = v_full.repeat_interleave(group, dim=1).transpose(0, 1)
    q_pos = context_len + torch.arange(num_q).unsqueeze(1)
    k_pos = torch.arange(k_full.shape[0]).unsqueeze(0)
    mask = k_pos <= q_pos  # True 表示看得见
    out = F.scaled_dot_product_attention(
        q.transpose(0, 1), k, v, attn_mask=mask, scale=scale
    )
    return out.transpose(0, 1)
```

驱动代码扮演调度器和 model runner：维护 `block_table`，每步算出元数据，先写后读，再和对照比。它跑三步，用的就是第二章那 5 个请求（4 个 query head、2 个 KV head、每个 head 8 维，KV cache 9 块、每块 4 个 token）：

```python title="驱动：三步（prefill、混合 batch、补齐的 decode）"
block_table[1, :2] = torch.tensor([3, 1])  # R1：6 个 token，要 2 块
block_table[2, 0], block_table[3, 0], block_table[4, 0] = 4, 5, 7
step("prefill R1–R4", reqs=[1, 2, 3, 4], query_lens=[6, 3, 4, 1])
block_table[3, 1] = 6                      # R3 的第 5 个 token 要新块
block_table[0, 0] = 2                      # 新请求 R0
step("混合：R1–R4 decode + R0 prefill", reqs=[1, 2, 3, 4, 0], query_lens=[1, 1, 1, 1, 3])
block_table[2, 1] = 8                      # R2 的第 5 个 token 要新块
step("decode（5 行补齐到 8 行）", reqs=[1, 2, 3, 4, 0], query_lens=[1] * 5, pad_to=8)
```

`step` 里按顺序做这几件事：

1. 由各请求已算过的 token 数拼出 `positions`、`query_start_loc`、`seq_lens`，调 `compute_slot_mapping`；
2. 生成随机的 q、k、v（`pad_to` 不为空时在后面补全零行）；
3. `write_kv`，再 `paged_attention`；
4. 把本步的 k、v 接到对照用的连续历史后面，调 `reference_attention`；
5. 打印 `slot_mapping` 和两个结果的最大绝对误差，并断言误差小于 1e-5。

```text title="paged_attention.py 在 PyTorch 2.2.2 CPU 上的输出（节选）"
== 手算例子 ==
head 0: 分数 [0.7071, 1.4142, 1.4142]  权重 [0.1978, 0.4011, 0.4011]  输出 [1.4011, 0.8022]
head 1: 分数 [1.4142, 0.0, -1.4142]  权重 [0.7679, 0.1867, 0.0454]  输出 [0.2321, 0.8133]
== 分页 attention 对照 ==
prefill R1–R4: slot_mapping=[12, 13, 14, 15, 4, 5, 16, 17, 18, 20, 21, 22, 23, 28] seq_lens=[6, 3, 4, 1] 最大误差=4.77e-07
混合：R1–R4 decode + R0 prefill: slot_mapping=[6, 19, 24, 29, 8, 9, 10] seq_lens=[7, 4, 5, 2, 3] 最大误差=3.58e-07
decode（5 行补齐到 8 行）: slot_mapping=[7, 32, 25, 30, 11] seq_lens=[8, 5, 6, 3, 4] 最大误差=3.58e-07
```

**说明**：

- 第二步就是第二章的那一步，`slot_mapping` 和图里手算的 7 个数相同；
- 第三步 5 个请求都在 decode。R2 的第 5 个 token 落进新块 8，slot 是 8 × 4 = 32；补齐出来的 3 行没有 slot，也没有写任何地方；
- 最大误差在 $$10^{-7}$$ 量级，是 float32 两种计算顺序之间的舍入差。随机种子固定为 0，重跑输出不变。

### 5. 最小实现和真实后端差在哪

最小实现有了一个后端的全部要素：

1. 一块形状约定好的显存；
2. 一个按 `slot_mapping` 写的函数；
3. 一个按 `block_table` 读并计算的函数；
4. 每步要有人准备好 `query_start_loc`、`seq_lens`、`block_table`、`slot_mapping`。

**这四样两两之间都有约定**：写入函数把 K、V 分开存在两个张量里、token 维在 head 维前面，读取函数就得按同样的形状取；读取函数要 `seq_lens`，元数据里就得有。换掉其中一样，另外几样要跟着改。这就是开头那个问题的雏形。

真实后端在这四样上各自多做了什么：

| | 最小实现 | 真实后端 |
|---|---|---|
| 读取 | 每个请求一个 Python 循环，先把历史拷成连续的一份再算 | 一个 kernel 处理整个 batch，直接按 `block_table` 在分页显存上读，不拷贝；分块读，用 online softmax 边读边更新 |
| 写入 | PyTorch 的索引赋值 | 专门的 kernel，一个 token 一个线程块；可以顺手做量化 |
| 显存 | K、V 两个 float32 张量 | 整个模型所有层共用一块大缓冲区，K、V 的排法因后端而异；bf16、FP8 或更低比特 |
| 元数据 | 四个数组原样使用 | 各后端加工成 kernel 要的格式，有的还要提前做一次规划 |
| 运行环境 | 每步重新分配输出 | 输出预分配，整个前向可以被 CUDA Graph 录下来重放 |

表：最小实现与真实后端的差别

读取 kernel 的内层循环（分块、online softmax）在[《Attention Kernel——FlashAttention 与 PagedAttention》](/attention-kernels-flashattention-and-pagedattention.html#三flashattention中间结果只活一个-tile)里讲过，本文不重复。表里第一行的「直接按 `block_table` 在分页显存上读」是这一类算子独有的一层，第五章用 Triton 写出来。写之前要先知道第三行说的那块大缓冲区里，K、V 是怎样排的。

## 四、KV cache 在显存里怎样排

### 1. 整个模型一块缓冲区，每层一个视图

最小实现里 K、V 是两个张量。vLLM v0.35.0 不这样分：**整个模型所有层的 KV cache 是一块一维的字节缓冲区**，每一层拿到的是这块缓冲区上的一个四维视图。

[视图](# "tip: view：和原张量共用同一份存储的另一个张量，形状和步长不同，不拷贝数据。写进视图就是写进原来那块显存。")只是另一种看法，不拷贝数据。所以层 0 的块 0 放在缓冲区的哪里、层 0 的块 1 又放在哪里，可以有不同的排法：

![同一块缓冲区里，两层的 KV cache 怎样放](/img/in-post/attention-backends-and-kv-cache-operators-layer-views.svg)

- 图里的 `LBNHC`、`BLNHC` 是两种排法的名字，每个字母是一个维度，从外到内排：第一个字母是 L（层）的，一层的所有块连成一段；第一个字母是 B（块）的，同一个块号在各层的数据挨在一起；
- 后端看不到这种差别。它拿到的是自己那一层的视图，形状都一样，块号照样从 0 数起。

### 2. 五个维度与六种布局

每一层的 KV cache 视图的**逻辑形状**对所有后端都一样，四个维度依次是：

| 维 | 含义 | Llama 3 8B、默认配置下的大小 |
|---|---|---:|
| B | 块（block） | 启动时按可用显存算出 |
| H | KV head（或后端自己定义的「head 槽」） | 8 |
| N | 块内的 token | 64 |
| C | 一个（head，token）格子的内容，默认是 K 的 `head_size` 个数接 V 的 `head_size_v` 个数 | (128 + 128) × 2 = 512 字节，按 bf16 看是 256 个数 |

表：一层 KV cache 视图的逻辑形状

一个块在一层里占 8 × 64 × 512 = 262144 字节（256 KiB），源码里把它叫一页（page）。再加上层这一维 L，一共五个逻辑维 `[L, B, H, N, C]`。**物理布局**说的是这五维在显存里从外到内按什么顺序排，由一个枚举给出：

```python title="vllm/v1/kv_cache_layout.py：KVCacheLayout（v0.35.0，节选）"
class KVCacheLayout(Enum):
    LBHNC = (0, 1, 2, 3, 4)  # [L, B, H, N, C] (identity)
    LBNHC = (0, 1, 3, 2, 4)  # [L, B, N, H, C]
    LHBNC = (0, 2, 1, 3, 4)  # [L, H, B, N, C]
    BLHNC = (1, 0, 2, 3, 4)  # [B, L, H, N, C]
    BLNHC = (1, 0, 3, 2, 4)  # [B, L, N, H, C]
    BHLNC = (1, 2, 0, 3, 4)  # [B, H, L, N, C]
```

节选省略了类的文档字符串和几个判断属性（`is_block_compact` 等）。

**说明**：

- `LBNHC`：每层一段连续显存，层内按块排，块内先排 token 再排 head。它就是以前说的 NHD 布局，也是没有后端提要求时的默认值；
- `LBHNC`：块内先排 head 再排 token，即以前的 HND；
- `LHBNC`：head 排在块的外面，每个 head 的数据跨所有块连成一片；
- `B` 开头的三种：同一个块号在所有层的数据挨在一起。

### 3. 换布局只换步长

逻辑形状不变、物理顺序可变，靠的是 PyTorch 张量的 [stride](# "tip: 步长：张量每一维的下标加 1 时，在底层存储里要跳过多少个元素。改 stride 不改数据，就能让同一块存储按不同的维度顺序被访问。")：

```python title="vllm/v1/kv_cache_interface.py：create_kv_cache_views（v0.35.0，节选）"
logical_shape = (num_layers, *shape_bytes)
strides = compute_layout_strides(
    spec,
    num_blocks,
    num_layers,
    layout,
    kernel_block_size,
    fixed_strides=(layer_stride, block_stride, None, None, None),
)
dtype = getattr(spec, "dtype", None)

# !ref asstrided +5
view_5d = torch.as_strided(
    raw,
    size=logical_shape,
    stride=strides,
    storage_offset=raw.storage_offset() + kv_cache_tensor.offset,
)

views = []
for layer_idx in range(num_layers):
    cache_logical = view_5d[layer_idx]
    if dtype is not None:
        # !ref viewdtype
        cache_logical = cache_logical.view(dtype)
    views.append(cache_logical)
return views
```

节选省略了函数开头处理「一个调度块拆成几个 kernel 块」的部分。

**说明**：

- `raw` 是那块一维的 int8 缓冲区。[`as_strided`](#asstrided) 按布局算出的步长，把它看成 `[L, B, H, N, C 字节]` 的五维张量，不拷贝数据；
- 每层切出一个四维视图，[再按 `spec.dtype` 重新解释最后一维](#viewdtype)：512 字节变成 256 个 bf16；
- 这个四维视图经 `bind_kv_cache` 存进每个 attention 层的 `self.kv_cache`，后端的写入和读取函数拿到的 `kv_cache` 参数就是它。

### 4. 同一个 K 在两种布局下的地址

用一个小例子看块内的差别（2 块、2 个 KV head、每块 4 个 token、head 维 2，缓冲区里每个元素的值就是它自己的下标）：

```python title="同一块缓冲区按 LBNHC 与 LBHNC 两种布局看成 [B, H, N, C]"
B, H, N, D = 2, 2, 4, 2  # 块数、KV head 数、每块 token 数、head_dim
C = 2 * D                # 一个（head，token）格子：K 的 D 个数接 V 的 D 个数

def logical_view(buf, physical_order):
    """把一维缓冲区看成逻辑形状 [B, H, N, C]；physical_order 是物理上从外到内的维度顺序。"""
    size = {"B": B, "H": H, "N": N, "C": C}
    stride, step = {}, 1
    for dim in reversed(physical_order):  # 最内层的维度步长为 1
        stride[dim] = step
        step *= size[dim]
    return torch.as_strided(buf, (B, H, N, C), tuple(stride[d] for d in "BHNC"))

def show(name, physical_order):
    buf = torch.arange(B * H * N * C)  # 每个元素的值就是它在显存里的下标
    kv = logical_view(buf, physical_order)
    print(f"== {name}：物理顺序 {physical_order}，逻辑 stride {tuple(kv.stride())} ==")

    # FlashAttention、Triton、FlashInfer、FlexAttention 的拆法：K、V 在最后一维各占一半
    # !ref demo-split
    key_cache, value_cache = kv.transpose(1, 2).split(D, dim=-1)  # 各 [B, N, H, D]
    print("块 1、token 2、head 1 的 K 在", key_cache[1, 2, 1].tolist(),
          "V 在", value_cache[1, 2, 1].tolist())
    print("块 1、token 2 的两个 head 的 K 相差",
          (key_cache[1, 2, 1, 0] - key_cache[1, 2, 0, 0]).item(), "个元素")

    # CPU 后端的拆法：把 [B, H, N, 2D] 重新看成 [B, H, 2N, D]，前 N 行当 K，后 N 行当 V
    try:
        # !ref demo-cpu
        k_rows, v_rows = kv.view(B, H, 2 * N, D).chunk(2, dim=2)
        print("CPU 拆法：块 1、head 1 的 K 占", k_rows[1, 1].flatten().tolist())
    except RuntimeError as e:
        print("CPU 拆法不能用：", str(e).split(".")[0])

show("LBNHC（旧称 NHD）", "BNHC")
show("LBHNC（旧称 HND）", "BHNC")
```

```text title="kv_layouts.py 在 PyTorch 2.2.2 CPU 上的输出"
== LBNHC（旧称 NHD）：物理顺序 BNHC，逻辑 stride (32, 4, 8, 1) ==
块 1、token 2、head 1 的 K 在 [52, 53] V 在 [54, 55]
块 1、token 2 的两个 head 的 K 相差 4 个元素
CPU 拆法不能用： view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces)
== LBHNC（旧称 HND）：物理顺序 BHNC，逻辑 stride (32, 16, 4, 1) ==
块 1、token 2、head 1 的 K 在 [56, 57] V 在 [58, 59]
块 1、token 2 的两个 head 的 K 相差 16 个元素
CPU 拆法：块 1、head 1 的 K 占 [48, 49, 50, 51, 52, 53, 54, 55]
```

![两种布局下，同一个 K 在显存的哪里](/img/in-post/attention-backends-and-kv-cache-operators-strides.svg)

- 手算 `LBNHC`：物理顺序 B、N、H、C，步长从内到外是 C = 1、H = 4、N = 8、B = 32。块 1、token 2、head 1 的格子从 32 + 16 + 4 = 52 开始：K 在 [52, 53]，V 在 [54, 55]；同一个 token 的两个 head 相差 4 个元素；
- 手算 `LBHNC`：步长是 C = 1、N = 4、H = 16、B = 32。同一个格子从 32 + 16 + 8 = 56 开始；两个 head 相差 16 个元素；
- [`transpose(1, 2).split(D, dim=-1)`](#demo-split) 这一行在两种布局下都能用，得到的 `key_cache`、`value_cache` 逻辑形状都是 `[B, N, H, D]`，只是步长不同。v0.35.0 的 `FLASH_ATTN`、`TRITON_ATTN`、`FLASHINFER`、`FLEX_ATTENTION` 都是这样把 K、V 拆出来的，所以它们的写入 kernel 必须按步长寻址，不能假设数据连续；
- [`view(B, H, 2 * N, D)`](#demo-cpu) 要求一个（块，head）的 N × C 个元素在显存里连续，只有 head 排在 token 外面的布局才满足。`LBNHC` 下这一行会抛 `RuntimeError`。`CPU_ATTN` 用的正是这种拆法，所以它声明只接受 `LBHNC`。

### 5. 后端在三处提要求，全模型只取一种布局

一个后端可以在三处对 KV cache 的形状提要求，都是 `AttentionBackend` 的类方法：

| 方法 | 回答什么 | 默认 |
|---|---|---|
| `customize_spec(spec)` | H、C 两维要不要改。比如把 K、V 拆成两个 head 槽，或者在 C 里多留几个字节放量化的 scale | 原样返回：H = KV head 数，C = K 接 V |
| `supported_kv_cache_layouts()` | kernel 能读哪几种物理布局，最想要的排前面 | `None`：都能读 |
| `get_supported_kernel_block_sizes()` | kernel 一块能放几个 token：一个列表，元素是整数或 `MultipleOf(n)` | `[MultipleOf(1)]` |

表：后端在 KV cache 形状上的三个方法

**一个模型只有一种物理布局**。各 worker 把自己用到的后端能接受的布局报给 `EngineCore`，`resolve_kv_cache_layout`（`vllm/v1/attention/backends/utils.py`）取交集后选一个，日志里打一行 `Using LBNHC KV cache layout.`（名字随结果变）。交集为空时启动失败。可以用环境变量 `VLLM_KV_CACHE_LAYOUT` 指定，指定的布局不在交集里同样启动失败。

## 五、按块表逐页读的 Triton decode kernel

### 1. 逐页读，难在看不到全部分数

第三章的 `paged_attention` 读历史时先用 `gather_history` 把一个请求的几块拷成一份连续的 K、V，再交给 `attend`。GPU 上的读取 kernel 不做这次拷贝：它在 kernel 里自己查 `block_table`，一块一块地直接读分页的显存。这一章写一个五十多行的 [Triton](# "tip: OpenAI 的 GPU kernel 语言：用 Python 语法写按块处理的 kernel，由编译器生成 PTX。NVIDIA、AMD、Intel 的 GPU 上都能编译。") kernel，只做 decode（每个请求本步 1 个 query token），只抓这一类算子在 GPU 上真正多出来的那一层：**按 `block_table` 间接寻址**。分块和 online softmax 是 FlashAttention 的通用技巧，推导见[《Attention Kernel——FlashAttention 与 PagedAttention》的「每个 tile 做什么」](/attention-kernels-flashattention-and-pagedattention.html#1-每个-tile-做什么)，这里只用它的结论。

softmax 的分母是所有分数取 exp 的和，kernel 却是一页一页读的。办法是边读边维护三个量（online softmax）：

- `m`：目前见过的最大分数；
- `l`：每个分数减 `m` 再取 exp 的和；
- `acc`：同样的权重乘 V 的和，先不除分母。

跟着 R1 读两页（1 个 head，head 维数 2）：

{% include anim.html name="attention-backends-and-kv-cache-operators-triton-page-steps" title="Triton decode kernel 逐页读 R1 的 7 个 token：查块表、算分数、更新 m、l、acc" %}

- **关键在第 6 步**：第 1 页出现了更大的分数，`m` 变了。旧的 `l`、`acc` 是按旧 `m` 算的，先乘 `exp(旧 m − 新 m)` 换算过来，再加这一页的；
- 读完后 `acc / l` 得 (0.85, 0.61)，和把 7 个分数放在一起做 softmax 的结果相同（`paged_attention.py` 里两种都算了一遍）。

### 2. program 的分工与地址

**一个 program 负责（请求，query head）**，grid 是 `(请求数, query head 数)`。Llama 3 8B 一个 decode batch 有 64 个请求时是 64 × 32 = 2048 个 program。每个 program：

- 只有两层间接寻址：先用 `(r, j)` 查块表得物理块号 `blk`，再用 `blk` 和三个步长算出这一页的地址：`blk × stride_kb + n × stride_kn + kvh × stride_kh + d`。三个步长就是第四章第 4 节图里的那三个。块号查一次就能读一整页（[《Attention Kernel》的「地址：先查 block table」](/attention-kernels-flashattention-and-pagedattention.html#1-地址先查-block-table)）；
- [GQA](#lab-gqa) 不复制 K、V：query head `h` 读第 `h // GROUP` 个 KV head，`GROUP` = query head 数 ÷ KV head 数。

### 3. 完整代码

```python title="triton_paged_decode.py：分页 decode kernel 与启动函数"
import torch
import triton
import triton.language as tl

@triton.jit
def paged_decode_kernel(q_ptr, k_ptr, v_ptr, bt_ptr, seq_lens_ptr, o_ptr, scale,
                        stride_qt, stride_qh, stride_kb, stride_kn, stride_kh,
                        stride_vb, stride_vn, stride_vh, stride_bt, stride_ot, stride_oh,
                        GROUP: tl.constexpr, BLOCK_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr):
    # !ref pd-pid +1
    req = tl.program_id(0)                       # 第几个请求，也是 q 的第几行
    qh = tl.program_id(1)                        # 第几个 query head
    # !ref pd-gqa
    kvh = qh // GROUP                            # GQA：GROUP 个 query head 共用一个 KV head
    seq_len = tl.load(seq_lens_ptr + req)
    offs_n = tl.arange(0, BLOCK_SIZE)            # 页内第几个 token
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(q_ptr + req * stride_qt + qh * stride_qh + offs_d).to(tl.float32)
    # !ref pd-init +2
    m = tl.full((1,), float("-inf"), tl.float32)  # 目前见过的最大分数
    l = tl.zeros((1,), tl.float32)                # sum(exp(分数 - m))
    acc = tl.zeros((HEAD_DIM,), tl.float32)       # sum(exp(分数 - m) * v)，未归一化
    # !ref pd-loop
    for j in range(0, tl.cdiv(seq_len, BLOCK_SIZE)):            # 第 j 页
        # !ref pd-bt
        blk = tl.load(bt_ptr + req * stride_bt + j).to(tl.int64)  # 逻辑页 j -> 物理块号
        # !ref pd-valid
        valid = j * BLOCK_SIZE + offs_n < seq_len               # 最后一页可能不满
        # !ref pd-kv +5
        k = tl.load(k_ptr + blk * stride_kb + offs_n[:, None] * stride_kn
                    + kvh * stride_kh + offs_d[None, :],
                    mask=valid[:, None], other=0.0).to(tl.float32)  # [BLOCK_SIZE, HEAD_DIM]
        v = tl.load(v_ptr + blk * stride_vb + offs_n[:, None] * stride_vn
                    + kvh * stride_vh + offs_d[None, :],
                    mask=valid[:, None], other=0.0).to(tl.float32)
        # !ref pd-score +1
        s = tl.sum(k * q[None, :], axis=1) * scale                # [BLOCK_SIZE] 个分数
        s = tl.where(valid, s, float("-inf"))
        # !ref pd-online +5
        m_new = tl.maximum(m, tl.max(s, axis=0))
        alpha = tl.exp(m - m_new)                                 # 旧的 l、acc 要缩小的倍数
        p = tl.exp(s - m_new)
        l = l * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m = m_new
    # !ref pd-out
    out = acc / tl.where(l > 0, l, 1.0)          # seq_len = 0 时 acc 是 0，输出 0
    tl.store(o_ptr + req * stride_ot + qh * stride_oh + offs_d, out.to(o_ptr.dtype.element_ty))

def paged_decode_triton(query, key_cache, value_cache, block_table, seq_lens, scale, out=None):
    """query: [R, Hq, D]（每个请求 1 行）；key_cache、value_cache: [B, N, Hkv, D] 的视图；
    block_table: [R, 每请求最多页数] int32；seq_lens: [R] int32。"""
    R, Hq, D = query.shape
    _, N, Hkv, _ = key_cache.shape
    # !ref pd-assert +1
    assert Hq % Hkv == 0 and key_cache.stride(3) == 1 and value_cache.stride(3) == 1
    assert query.stride(2) == 1 and D == triton.next_power_of_2(D) and N == triton.next_power_of_2(N)
    if out is None:                              # vLLM 会传进预分配好的 output
        out = torch.empty_like(query)
    # !ref pd-grid +6
    paged_decode_kernel[(R, Hq)](
        query, key_cache, value_cache, block_table, seq_lens, out, scale,
        query.stride(0), query.stride(1),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
        block_table.stride(0), out.stride(0), out.stride(1),
        GROUP=Hq // Hkv, BLOCK_SIZE=N, HEAD_DIM=D)
    return out
```

**说明**：

- **program 与 grid**：[两个下标](#pd-pid)是请求号和 query head 号，[grid](#pd-grid) 是 `(R, Hq)`；[`kvh`](#pd-gqa) 由 query head 号整除 `GROUP` 得到，对应 CPU 参考里 [`repeat_interleave`](#lab-gqa) 的效果，但没有复制任何数据；
- **页的循环**：[循环次数](#pd-loop)是 `cdiv(seq_len, BLOCK_SIZE)`，由每个请求自己的 `seq_len` 决定，不同 program 循环次数不同；
- **查块表**：[`blk`](#pd-bt) 对应 CPU 参考里 [`cache[block_ids[:num_used]]`](#lab-pages) 的下标。转成 int64 再乘步长：Llama 3 8B 上 `stride_kb` 是 131072 个元素（第六章第 1 节），块号到 16384 时乘积就是 $$2^{31}$$，超出 int32；
- **指针与步长**：[读 K、V](#pd-kv) 的地址是 `blk × stride_kb + n × stride_kn + kvh × stride_kh + d`，三个步长都由[启动函数](#pd-grid)从视图的 `stride()` 读出，所以 `LBNHC`、`LBHNC` 两种布局、K 和 V 拼在一个格子里还是分开存，kernel 都能读。最后一维必须连续，这是[断言](#pd-assert)里检查的；
- **掩码管什么**：[`valid`](#pd-valid) 盖住最后一页里位置不小于 `seq_len` 的 token，对应 CPU 参考里 `gather_history` 末尾的 `[:seq_len]`。被盖住的行读成 0，分数设成 −∞，`exp` 之后权重是 0；那些槽位里可能是别的请求留下的旧数据，不能读进来；
- **算分数与 online softmax**：[分数](#pd-score)是 `q` 和这一页每个 K 的点积乘 `scale`。decode 只有 1 行 query，用逐元素乘加 `tl.sum` 就够了，不需要 `tl.dot`；[更新](#pd-online)这五行就是上面的递推；三个量的[初值](#pd-init)是 −∞、0、0。第一页里总有一个有效的 token，`m_new` 一定是有限数，`exp(m − m_new)` 是 0 而不是 NaN；
- **`seq_len` 为 0 的请求**：CUDA Graph 补齐出来的请求 `seq_lens` 是 0（[下篇的「batch 只有录过的几档大小」](/attention-backends-selection-and-integration.html#2-batch-只有录过的几档大小)）。这时循环一次都不跑，`l` 是 0、`acc` 是 0，[输出](#pd-out)前把分母换成 1，写出的是 0，不是 0 ÷ 0 的 NaN；
- **累加精度**：K、V、q 读进来就转成 fp32，`m`、`l`、`acc` 都是 fp32，最后转回输出的类型。

### 4. 和 PyTorch 版对拍

对拍时把整块 KV cache 填满随机数：没用到的槽位、块 0 里也有值，掩码或步长错了结果就会错。两组配置分别用 `LBNHC` 和 `LBHNC`，都按第四章第 4 节的 `transpose(1, 2).split(D, dim=-1)` 拆出视图：

```python title="triton_paged_decode.py：和 paged_attention.py 对拍"
import math

from paged_attention import paged_attention

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def check(name, layout, seq_lens, num_q_heads, num_kv_heads, head_dim, block_size,
          num_blocks, seed):
    g = torch.Generator().manual_seed(seed)
    R, D = len(seq_lens), head_dim
    # 块表：0 号块留作空块；每个请求按需要的页数分到互不相同的物理块，顺序是乱的
    pages = [math.ceil(s / block_size) for s in seq_lens]
    perm = (torch.randperm(num_blocks - 1, generator=g) + 1).tolist()
    block_table = torch.zeros(R, max(pages), dtype=torch.int32)
    for r, n in enumerate(pages):
        block_table[r, :n] = torch.tensor(perm[:n], dtype=torch.int32)
        perm = perm[n:]
    # 整块 KV cache 都填随机数：没用到的槽位也有值，掩码错了结果就会错
    if layout == "LBNHC":   # 物理顺序 B、N、H、C
        phys = torch.randn(num_blocks, block_size, num_kv_heads, 2 * D, generator=g)
    else:                   # LBHNC：物理顺序 B、H、N、C
        phys = torch.randn(num_blocks, num_kv_heads, block_size, 2 * D, generator=g)
    query = torch.randn(R, num_q_heads, D, generator=g)
    lens = torch.tensor(seq_lens, dtype=torch.int32)
    scale = 1 / math.sqrt(D)

    def split_kv(buf):
        kv = buf.permute(0, 2, 1, 3) if layout == "LBNHC" else buf   # 逻辑形状 [B, H, N, C]
        return kv.transpose(1, 2).split(D, dim=-1)                   # 各 [B, N, H, D]，不连续

    key_cache, value_cache = split_kv(phys)
    # !ref pd-ref +1
    ref = paged_attention(query, key_cache, value_cache, block_table.long(),
                          torch.arange(R + 1), lens.long(), scale)   # 每个请求 1 行 query
    # 先把整块缓冲区搬到设备上再拆，kernel 看到的才是真实的步长
    # !ref pd-dev
    key_dev, value_dev = split_kv(phys.to(DEVICE))
    out = paged_decode_triton(query.to(DEVICE), key_dev, value_dev,
                              block_table.to(DEVICE), lens.to(DEVICE), scale).cpu()
    err = (out - ref).abs().max().item()
    ok = torch.allclose(out, ref, rtol=1e-4, atol=1e-5)
    pad_zero = all(out[r].abs().max().item() == 0 for r in range(R) if seq_lens[r] == 0)
    ...                                       # 打印布局、步长、块表第 0 行、误差、ok、pad_zero

print(f"device = {DEVICE}")
check("GQA 每组 2 个", "LBNHC", [7, 4, 9, 13, 0], num_q_heads=4, num_kv_heads=2,
      head_dim=8, block_size=4, num_blocks=16, seed=0)
check("GQA 每组 4 个", "LBHNC", [1, 8, 17, 0, 30], num_q_heads=8, num_kv_heads=2,
      head_dim=16, block_size=8, num_blocks=12, seed=1)
```

没有 NVIDIA 显卡时用 Triton 的解释器跑：`TRITON_INTERPRET=1 python triton_paged_decode.py`。解释器在 CPU 上逐个 program 执行，所以尺寸取得很小。

```text title="triton_paged_decode.py 在 TRITON_INTERPRET=1 下的输出（PyTorch 2.14.0 CPU、Triton 3.9.0）"
device = cpu
GQA 每组 2 个：LBNHC，key_cache 步长 (128, 32, 16, 1)，4 个 query head / 2 个 KV head，block_size 4
  seq_lens [7, 4, 9, 13, 0]，block_table 第 0 行 [15, 5, 0, 0]
  最大绝对误差 2.38e-07，allclose(rtol=1e-4, atol=1e-5): True，seq_len=0 的行全为 0: True
GQA 每组 4 个：LBHNC，key_cache 步长 (512, 32, 256, 1)，8 个 query head / 2 个 KV head，block_size 8
  seq_lens [1, 8, 17, 0, 30]，block_table 第 0 行 [1, 0, 0, 0]
  最大绝对误差 2.38e-07，allclose(rtol=1e-4, atol=1e-5): True，seq_len=0 的行全为 0: True
```

**说明**：

- [参考](#pd-ref)是第三章的 `paged_attention`：`query_start_loc` 取 `[0, 1, …, R]`，每个请求 1 行；它先 gather 再算，和 kernel 走的是两条路；
- 覆盖的边界：`seq_lens` 里 7、9、13、17、30 都不是块长的整数倍，4、8 正好整块，1 只有一个 token；两组各有一个 `seq_len` = 0 的补齐请求，另外检查它的输出全为 0；GQA 每组 2 个和 4 个各一次；
- 两组布局下 `key_cache` 的步长分别是 (128, 32, 16, 1) 和 (512, 32, 256, 1)，都不连续。[先搬整块缓冲区再拆视图](#pd-dev)：直接对拆好的视图调 `.to("cuda")` 会得到一份连续的拷贝，kernel 就测不到真实的步长了。

这个 kernel 已经能直接读 vLLM 的 KV cache，下篇会把它[接成一个 attention 后端](/attention-backends-selection-and-integration.html#六把-triton-decode-kernel-接成一个后端)。

## 六、现有后端各是怎么做的

每个后端按同样的五项看：形状与布局、写入、读取、元数据、特性。

### 1. `FLASH_ATTN`：K、V 拼在最后一维，按 `block_table` 读

**形状与布局**：不改 spec，不声明布局。Llama 3 8B 上逻辑形状是 `[B, 8, 64, 256]`，落在默认的 `LBNHC` 上。

**写入**：

```python title="vllm/v1/attention/backends/flash_attn.py：FlashAttentionImpl.do_kv_cache_update（v0.35.0，节选）"
        # Scatter write into the KV cache using slot_mapping indices.
        # No TMA kernel is invoked here, so stride canonicalization is not needed.
        # (B, H, N, 2*D) -> ((B, N, H, D), (B, N, H, D))
        # !ref fla-split
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)

        # Reshape the input keys and values and store them in the cache.
        # Skip this if sharing KV cache with an earlier attention layer.
        # NOTE(woosuk): Here, key and value are padded while slot_mapping is
        # not padded. However, we don't need to do key[:num_actual_tokens]
        # and value[:num_actual_tokens] because the reshape_and_cache_flash
        # op uses the slot_mapping's shape to determine the number of
        # actual tokens.
        # !ref fla-write
        reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )
```

节选省略了方法开头对 encoder 类型的判断（encoder attention 不用 KV cache，直接返回）。

源码注释说 `slot_mapping` 没有补齐，这在 v0.35.0 里已经过时：它和 `key`、`value` 一样补到固定大小，补出来的位置是 −1，靠下面 kernel 开头那个判断跳过。

[`reshape_and_cache_flash`](#fla-write) 是 vLLM 自己的 CUDA kernel，一个 CUDA 线程块处理一个 token：

```cpp title="csrc/cache_kernels.cu：reshape_and_cache_flash_kernel 的开头（v0.35.0，节选）"
  const int64_t token_idx = blockIdx.x;
  const int64_t slot_idx = slot_mapping[token_idx];
  // NOTE: slot_idx can be -1 if the token is padded
  // !ref cu-skip +2
  if (slot_idx < 0) {
    return;
  }
  // !ref cu-locate +1
  const int64_t block_idx = slot_idx / block_size;
  const int64_t block_offset = slot_idx % block_size;
  const int n_elems = num_heads * head_size;

  // pointers to the beginning of the source row for this token.
  const scalar_t* __restrict__ key_src = key + token_idx * key_stride;
  const scalar_t* __restrict__ value_src = value + token_idx * value_stride;

  // find the start position inside the kv-cache for this token.
  // !ref cu-addr +3
  cache_t* __restrict__ key_dst =
      key_cache + block_idx * block_stride + block_offset * page_stride;
  cache_t* __restrict__ value_dst =
      value_cache + block_idx * block_stride + block_offset * page_stride;

  // this is true for the NHD layout where `head_stride == head_size`
  // !ref cu-contig
  const bool is_contiguous_heads = (head_stride == head_size);
```

**说明**：

- 和最小实现的 `write_kv` 是同一件事：[负的 slot 跳过](#cu-skip)，[slot 号拆回块号和块内偏移](#cu-locate)，[算出目标地址](#cu-addr)；
- 地址用的是步长，不是形状。C++ 一侧的启动函数从 `key_cache.stride(0)`、`stride(1)`、`stride(2)` 读出 `block_stride`、`page_stride`、`head_stride`。Llama 3 8B、`LBNHC` 下，[拆出来的 `key_cache`](#fla-split) 三个步长是 131072、2048、256 个 bf16；
- K、V 拼在同一个格子里，相邻 head 的 K 相差 256 而不是 128，[`is_contiguous_heads`](#cu-contig) 为假，kernel 走按 head 拷贝的分支：每个 [warp](# "tip: CUDA 里 32 个线程一组，同一个 warp 的线程执行同一条指令。")负责一个 head，把它的 K 和 V 各 128 个数拷到 `key_dst + head * head_stride`、`value_dst + head * head_stride`；
- 最后两个参数 `layer._k_scale`、`layer._v_scale` 是 FP8 KV cache 用的缩放系数：`--kv-cache-dtype fp8` 时，kernel 在拷贝的同时把 bf16 量化成 FP8。

**读取**：一个 kernel 算完整批 7 行，prefill 和 decode 不分开：

![FLASH_ATTN：一个 kernel 算完 prefill 和 decode 的 7 行](/img/in-post/attention-backends-and-kv-cache-operators-flash-attn.svg)

```python title="vllm/v1/attention/backends/flash_attn.py：FlashAttentionImpl.forward 的主路径（v0.35.0，节选）"
cu_seqlens_q = attn_metadata.query_start_loc
seqused_k = attn_metadata.seq_lens
max_seqlen_q = attn_metadata.max_query_len
max_seqlen_k = attn_metadata.max_seq_len
block_table = attn_metadata.block_table
scheduler_metadata = attn_metadata.scheduler_metadata
...
_FA4_DENSE_ATTENTION_KERNEL(
    q=query[:num_actual_tokens],
    # !ref fla-kv +1
    k=key_cache,
    v=value_cache,
    out=output[:num_actual_tokens],
    cu_seqlens_q=cu_seqlens_q,
    max_seqlen_q=max_seqlen_q,
    seqused_k=seqused_k,
    max_seqlen_k=max_seqlen_k,
    softmax_scale=self.scale,
    causal=causal,
    alibi_slopes=self.alibi_slopes,
    window_size=sliding_window_size,
    # !ref fla-bt
    block_table=block_table,
    softcap=self.logits_soft_cap,
    # !ref fla-sched
    scheduler_metadata=scheduler_metadata,
    fa_version=self.vllm_flash_attn_version,
    ...
)
```

节选省略了 FP8 的 descale、滑动窗口、多模态前缀掩码、上下文并行的分支，以及调用的其余关键字参数。

**说明**：

- `_FA4_DENSE_ATTENTION_KERNEL` 是一层包装，它的 `kernel` 方法直接转调 `flash_attn_varlen_func`。这个函数来自 `vllm.vllm_flash_attn`：vLLM 自己维护的一份 FlashAttention，随 wheel 一起编译，不是 PyPI 上的 `flash-attn`；
- 参数 [`k`、`v`](#fla-kv) 不是本步算出的 K、V，而是整个 KV cache 的两个视图。kernel 按 [`block_table`](#fla-bt) 自己去分页显存里读，本步的 K、V 已经由上面的写入函数放进去了；
- prefill 和 decode 是同一次调用，差别全在 `cu_seqlens_q`（即 `query_start_loc`）和 `seqused_k`（即 `seq_lens`）里；
- 用 FlashAttention 的哪一版由 `fa_utils.get_flash_attn_version` 决定：compute capability 主版本是 9（Hopper）且支持时用第 3 版，是 10（Blackwell）且支持时用第 4 版，其余用第 2 版；配置项 `AttentionConfig.flash_attn_version` 可以覆盖。

**元数据**：`FlashAttentionMetadata` 除了公共的那几个字段，多一个 [`scheduler_metadata`](#fla-sched)。FlashAttention 第 3 版在算之前要决定「每个请求的 KV 切成几段并行算」，这个决定每步在进模型之前做一次（`get_scheduler_metadata`），结果是一个 GPU 上的小张量，32 层的 kernel 启动时直接读，不用每层重新规划。第 4 版不做这一步，字段是 `None`；第 3 版在模型有几种滑动窗口、或设了 `VLLM_BATCH_INVARIANT` 时也不做。

**为什么要把一个请求的 KV 切成几段**：decode 时一个请求只有 1 行 q，默认由一个[线程块](# "tip: thread block：GPU 上一起调度的一组线程，在一个核（SM）上跑。Triton 里叫 program。")从头读到尾。batch 里请求很少、历史又很长时，GPU 上大半的核没有活干，时间全花在等那几个线程块读完。把历史切成几段，每段一个线程块同时算，再合并：

![把一个请求的 KV 切成两段并行算，再合并](/img/in-post/attention-backends-and-kv-cache-operators-split-kv.svg)

- 每段各自得到一组 `m`、`l`、`acc`，办法和第五章的 online softmax 相同；
- **合并就是第五章翻页时的那次换算**：m 取最大的，其他段的 `l`、`acc` 先乘 exp(自己的 m − 最大的 m) 再相加；
- 请求多的时候不切：核已经排满，切开只多出合并的开销。

**特性**（都来自 `FlashAttentionBackend` 的类方法）：

- KV cache 数据类型：`auto`、`float16`、`bfloat16`、`fp8`、`fp8_e4m3`；
- head 维数：8 的倍数且不超过 256，第 4 版可用时放宽到 512；
- 块大小：16 的倍数；
- 支持滑动窗口、非因果、encoder 和 cross attention；
- compute capability 不低于 8.0。

### 2. `FLASHINFER`：先把 batch 分成 decode 和 prefill 两段，各用一套 kernel

**形状与布局**：普通数据类型下不改 spec，K、V 同样拼在最后一维。布局随硬件不同：

```python title="vllm/v1/attention/backends/flashinfer.py：FlashInferBackend.supported_kv_cache_layouts（v0.35.0）"
@classmethod
def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
    capability = current_platform.get_device_capability()
    if capability is not None and capability.major == 10:
        # The trtllm-gen kernels consume head-major block interiors; the L/B
        # nesting outside the block is immaterial to them.
        return (KVCacheLayout.LBHNC, KVCacheLayout.BLHNC)
    # FlashInfer addresses a layer's cache as NHD or HND pages, so it cannot
    # consume LHBNC, which puts the head dim outside the block dim.
    return get_flashinfer_kv_cache_layouts()
```

Blackwell 上它要求块内 head 在外（`LBHNC` 或 `BLHNC`）；其他 GPU 上接受默认顺序里除 `LHBNC` 以外的五种，排第一的仍是 `LBNHC`。`--kv-cache-dtype nvfp4` 时 `customize_spec` 把 H 改成 2 × KV head 数，一页的前一半放 K，后一半放 V。

**写入**：和 `FLASH_ATTN` 是同一个 kernel，`torch.ops._C_cache_ops.reshape_and_cache_flash`，拆 K、V 的那一行也相同。

**读取**：[FlashInfer](# "tip: 面向 LLM 推理的 kernel 库，提供 attention、采样等 kernel。vLLM v0.35.0 的 requirements/cuda.txt 钉的是 flashinfer-python==0.7.6.post1。") 的 kernel 分 prefill 和 decode 两类。它自己的 wrapper（下文叫原生 wrapper）要先 `plan` 再 `run`，走这条路时，每步进模型之前要先做两件事：

![FLASHINFER：先切成 decode 和 prefill 两段，再把块表压成三个数组](/img/in-post/attention-backends-and-kv-cache-operators-flashinfer.svg)

元数据因此比 `FLASH_ATTN` 复杂得多：

```python title="vllm/v1/attention/backends/flashinfer.py：FlashInferMetadata（v0.35.0，节选）"
@dataclass
class FlashInferMetadata:
    kv_cache_layout: KVCacheLayout
    num_actual_tokens: int
    """Total number of tokens in the batch (excluding padding)."""

    slot_mapping: torch.Tensor
    """Tensor for writing K/V to the cache. Shape: [num_actual_tokens]"""

    # The data types of the query for prefill and decode.
    # On SM90, these two data types may be different.
    q_data_type_prefill: torch.dtype
    q_data_type_decode: torch.dtype

    # !ref fi-split +3
    num_decodes: int
    num_decode_tokens: int
    num_prefills: int
    num_prefill_tokens: int
    causal: bool | torch.Tensor

    # !ref fi-prefill
    prefill: FIPrefill | TRTLLMPrefill | None
    """
    Holds the metadata for the prefill portion of the batch.
    Will be `None` if `num_prefill_tokens == 0`.
    """

    # !ref fi-decode
    decode: FIDecode | FlashInferTrtllmAPIDecode | None
    """
    Holds the metadata for the decode portion of the batch.
    Will be `None` if `num_decode_tokens == 0`.
    """
```

节选省略了末尾三个多模态前缀掩码用的字段。

**说明**：

- model runner 总是把 decode 请求排在前面，所以[四个计数](#fi-split)就能把一个 batch 切成两段；
- [`prefill`](#fi-prefill) 和 [`decode`](#fi-decode) 都可能是 FlashInfer 原生的 wrapper（`BatchPrefillWithPagedKVCacheWrapper`、`BatchDecodeWithPagedKVCacheWrapper`），也可能是另一套接口（`trtllm_batch_context_with_kv_cache`、`trtllm_batch_decode_with_kv_cache`）。后者在 CC 10.x 上两段都有，用 TRTLLM kernel；Hopper 和 CC 12.x 上只有 decode，用 XQA kernel。它的 kernel 要从 NVIDIA 的服务器下载，连不上或设了 `VLLM_BATCH_INVARIANT` 时用原生 wrapper；
- 图里的三个数组就是压缩行格式，原生 wrapper 只认它，不认 `block_table` 这种矩形表。有一段要走原生 wrapper 时，builder 才在 `_compute_flashinfer_kv_metadata` 里从 `block_table` 和 `seq_lens` 转出这三个数组，再调 wrapper 的 `plan`。TRTLLM 和 XQA 直接读 `block_table`；

**特性**：

- KV cache 数据类型比 `FLASH_ATTN` 多 `fp8_e5m2`、`nvfp4`、`nvfp4_4over6`；
- head 维数只有 64、128、256、512 四种；
- 块大小是 16、32、64 三个固定值，Blackwell 上满足条件时再加 128 到 1024；
- compute capability 在 8.0 到 12.1 之间。

### 3. `TRITON_ATTN`：读写都用 Triton 写，不依赖任何 C++ 扩展

**形状与布局**：K、V 拼在最后一维，不声明布局，和 `FLASH_ATTN` 相同。区别在量化：`--kv-cache-dtype` 是 `int8_per_token_head`、`fp8_per_token_head`、`int4_per_token_head` 时，每个（token，head）有自己的 scale，`customize_spec` 把 C 加大，在 K、V 的数据后面各留一个 fp32 的位置放它。

**写入**：`triton_reshape_and_cache_flash`（`vllm/v1/attention/ops/triton_reshape_and_cache_flash.py`），和 CUDA 版做同一件事，用 Triton 写成。

**读取**：`unified_attention`（`vllm/v1/attention/ops/triton_unified_attention.py`），调用形式和 `flash_attn_varlen_func` 几乎一样：`k`、`v` 是整个 KV cache 的视图，另给 `cu_seqlens_q`、`seqused_k`、`block_table`。prefill 和 decode 同一个 kernel。它的结构见[《Attention Kernel——FlashAttention 与 PagedAttention》](/attention-kernels-flashattention-and-pagedattention.html#5-现役的-triton-版一个-kernel-管两种阶段)。

**元数据**：公共字段之外多几个预分配的工作区（`softmax_segm_output`、`softmax_segm_max`、`softmax_segm_expsum`）和一个阈值 `seq_threshold_3D`：batch 里的请求数不超过这个阈值时，kernel 按第 1 节那张图把每个请求的 KV 切成几段（默认 16 段）并行算。三个工作区放的就是各段的 `acc`、`m`、`l`，全部算完后由另一个 kernel（`reduce_segments`）合并。阈值是 128 ÷ KV head 数，Llama 3 8B 上是 16 个请求。

**特性**：

- 激活的数据类型多一个 `float32`；
- KV cache 数据类型最多：`auto`、`float16`、`bfloat16`、`fp8`、`fp8_e4m3`、`fp8_e5m2`，加三种按 token 按 head 量化的类型；
- head 维数不小于 32；块大小是 16 的倍数；
- 不限 compute capability，NVIDIA、AMD、Intel GPU 上都能选到。CUDA 的优先级表里它排在 FlashAttention 和 FlashInfer 后面，前两个都不能用时轮到它。

**和第五章的 kernel 比**：`unified_attention` 启动的 kernel 叫 `kernel_unified_attention`，它在分页寻址之外还做了这些：

| 方面 | 第五章的 kernel | `kernel_unified_attention` | 位置（`vllm/v1/attention/ops/triton_unified_attention.py`） |
|---|---|---|---|
| program 的分工 | 一个（请求，query head），同一个 KV head 的 K、V 被 `GROUP` 个 program 各读一遍 | 一个（若干 query token，KV head）：同一组的全部 query head 排成 `BLOCK_M` 行，一页 K、V 读一次给整组用 | `443–444`、`479–482` |
| 算分数 | 逐元素乘再 `tl.sum` | `tl.dot(Q, K)`，`BLOCK_M` 行一起算，用得上 Tensor Core | `687–689`、`729`、`739` |
| 块长与循环步长 | 一次读一整页，`BLOCK_SIZE` 要是 2 的幂 | 每次读 `TILE_SIZE` 个 token，每个 token 各查一次块表，循环步长和块长分开 | `571–573` |
| 一个请求很长、batch 很小时 | 一个 program 从头读到尾 | 请求数不超过 `seq_threshold_3D` 时把一个请求的 KV 切成几段并行算（3D grid），再由 `reduce_segments` 合并 | `445`、`460–465`、`840`；判断在 `1282–1298` |
| prefill 与混合 batch | 只做 decode | 同一个 kernel 处理每个请求多个 query token，带因果掩码 | `443`、`479` |
| 量化的 KV cache | 只支持 fp16 / bf16 / fp32 | FP8 KV cache 的 scale、按 token 按 head 的 scale | `645–654`、`687` |
| 其他特性 | 无 | 滑动窗口、softcap、sink、ALiBi | 参数在 `316`、`333–334`；分支在 `691`、`711` |

表：第五章的最小 kernel 与 vLLM v0.35.0 的 kernel_unified_attention 的差别

第一行是 GQA 在 kernel 层真正省下的东西：同一个 KV head 的 K、V 只从显存读一次（[《Attention Kernel》的「GQA」一节](/attention-kernels-flashattention-and-pagedattention.html#3-gqa把同一份-kv-的几个-head-放进一个-tile)）。decode 时读 K、V 是主要开销（[《Attention Kernel》的「decode：Q 只有一行，缺带宽」](/attention-kernels-flashattention-and-pagedattention.html#2-decodeq-只有一行缺带宽)），第五章的分工在 Llama 3 8B 上让每个 KV head 的 K、V 被 4 个 program 各读一遍。

### 4. `CPU_ATTN`：每个 head 里 K 一段、V 一段

**形状与布局**：只接受 `LBHNC`。逻辑形状仍是 `[B, H, N, 2D]`，但读写时换了一种看法：

```python title="vllm/v1/attention/backends/cpu_attn.py：CPUAttentionBackendImpl.do_kv_cache_update（v0.35.0，节选）"
num_blocks, num_kv_heads, block_size, _ = kv_cache.size()
kv_cache = kv_cache.view((num_blocks, num_kv_heads, block_size * 2, -1))
key_cache, value_cache = kv_cache.chunk(2, dim=2)
ops.cpu_attn_reshape_and_cache(
    key,
    value,
    key_cache,
    value_cache,
    slot_mapping,
    layer.isa,  # type: ignore
    k_scale=layer._k_scale_float,
    v_scale=layer._v_scale_float,
    kv_cache_dtype=self.kv_cache_dtype,
)
```

前三行就是第四章第 4 节小例子里的「CPU 拆法」：一个（块，head）的区域里，前一半放这一块所有 token 的 K，后一半放所有 token 的 V。`FLASH_ATTN` 则是每个 token 的 K、V 挨在一起。**同样的逻辑形状、同样的字节数，里面的排法不同**；写入和读取都在这个后端内部，两边用同一种看法，所以没有问题。

**写入与读取**：`ops.cpu_attn_reshape_and_cache` 和 `ops.cpu_attention_with_kv_cache`，C++ 实现在 `csrc/cpu/cpu_attn.cpp`。它们多一个参数 [`isa`](# "tip: 启动时由 _get_attn_isa 定下来：x86 上有 AMX 且激活是 bf16、块大小是 32 的倍数时用 amx；ARM 上用 neon；RISC-V、s390x、POWER 各有 rvv、vxe、vsx；其余用通用的 vec 或 vec16。")，表示用哪套指令集的实现。

**元数据**：公共字段加一个 `scheduler_metadata`，由 `ops.cpu_attn_get_scheduler_metadata` 算出，和 FlashAttention 的同名字段一样，是提前算好、原样交给 kernel 的调度信息。

**特性**：

- 块大小是 32 的倍数；
- head 维数是固定的 11 种（32 到 512）；
- KV cache 可以是 FP8，但要求 CPU 支持 AVX-512 或 AMX；
- 不涉及 CUDA Graph。

### 5. ROCm 的几种：`ROCM_ATTN` 把 K、V 拆成两个平面

AMD GPU 上有好几个后端，差别最大的是 `ROCM_ATTN`。

**形状与布局**：

```python title="vllm/v1/attention/backends/rocm_attn.py：RocmAttentionBackend.customize_spec（v0.35.0）"
@classmethod
def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
    """K and V as two head groups so the native HIP kernels address each side
    as one contiguous region (x-packed interior applied in split_kv_cache)."""
    if spec.state_content_bytes is not None:
        return spec
    assert spec.head_size == spec.head_size_v, (
        "Separate K/V head groups require symmetric K/V head sizes."
    )
    return replace(
        spec,
        # !ref rocm-slots
        num_head_slots=2,
        # !ref rocm-content +2
        state_content_bytes=spec.num_kv_heads
        * spec.head_size
        * get_dtype_size(spec.dtype),
    )
```

**说明**：

- [H 维被改成 2](#rocm-slots)：槽 0 是 K，槽 1 是 V。KV head 这一维[挪进了 C](#rocm-content)：一个格子放一个 token 全部 head 的 K（或 V）。Llama 3 8B 上逻辑形状是 `[B, 2, N, 1024]`；
- 它首选的布局是 `LHBNC`：H 排在 B 外面，于是 K 是一个跨所有块的平面，V 是另一个。读写前先 `kv_cache.transpose(0, 1)` 把两个平面取出来，再由 `PagedAttention.split_kv_cache` 把每个平面看成 kernel 要的形状：K 是 `[块数, KV head 数, head_size // x, block_size, x]`，V 是 `[块数, KV head 数, head_size, block_size]`，其中 `x = 16 // 元素字节数`。块内 head 排在最外面；
- 这是 vLLM 最早的 PagedAttention kernel 用的布局，kernel 的写法见[《Attention Kernel——FlashAttention 与 PagedAttention》](/attention-kernels-flashattention-and-pagedattention.html#七decode-怎样读分页的-kv)。

**写入**：块大小是 16 或 32、且显存是这种原生布局时，用 `ops.reshape_and_cache`（`csrc/cache_kernels.cu` 里的 `reshape_and_cache`，不带 `_flash` 的那个）；其他情况用 Triton 版的写入函数。

**读取**：`chunked_prefill_paged_decode`（`vllm/v1/attention/ops/chunked_prefill_paged_decode.py`）。和 `FLASH_ATTN` 不同，它 prefill、decode 分两个 kernel：本步有多 token 的请求时先跑一个 Triton 的 prefill kernel（`context_attention_fwd`，带 `skip_decode=True`，跳过只有 1 个 token 的请求），再跑 decode kernel。decode kernel 有原生的 HIP 版（`ops.paged_attention_rocm`）和 Triton 版（`kernel_paged_attention_2d`）两个，`use_rocm_custom_paged_attention` 按 head 维数、块大小等条件决定用哪个。

另外两个常见的 ROCm 后端：

- `ROCM_AITER_FA`（类名 `AiterFlashAttentionBackend`）：调 AMD 的 [AITER](# "tip: AMD 的 AI Tensor Engine for ROCm：AMD 为自家 GPU 写的一组推理 kernel。") 库。prefill 用 `flash_attn_varlen_func`，decode 用 paged attention。块大小只能是 16 或 32，head 维数只能是 64、128、256；
- `ROCM_AITER_UNIFIED_ATTN`：调 AITER 里 Triton 写的 `unified_attention`，K、V 仍拼在最后一维，接受 `LBHNC` 和 `LHBNC`。

### 6. `FLEX_ATTENTION`：把整个 KV cache 当成一条长序列，用掩码表达分页

**形状与布局**：只接受 `LBNHC`。原因在读取的方式里。

**写入**：`torch.ops._C_cache_ops.reshape_and_cache_flash`，和 `FLASH_ATTN` 相同。

**读取**：它不用任何专门的分页 kernel，用的是 PyTorch 自带的 `torch.nn.attention.flex_attention`。这个函数接受连续的 K、V 和一个 [`BlockMask`](# "tip: flex_attention 的稀疏掩码：把 query 和 key 各按固定大小分块，记录哪些（query 块，key 块）对需要计算，其余整块跳过。")：

```python title="vllm/v1/attention/backends/flex_attention.py：FlexAttentionImpl.forward 的 decoder 分支（v0.35.0，节选）"
            assert self.attn_type == AttentionType.DECODER
            kv_cache = kv_cache.transpose(1, 2)
            hs = self.head_size
            key_cache, value_cache = kv_cache.split(hs, dim=-1)

            # Flatten (num_blocks, block_size) into a single token dim.
            # !ref flex-flat +1
            key_cache = key_cache.view(-1, self.num_kv_heads, self.head_size)
            value_cache = value_cache.view(-1, self.num_kv_heads, self.head_size)
```

![FLEX_ATTENTION：用一张掩码代替查块表](/img/in-post/attention-backends-and-kv-cache-operators-flex-mask.svg)

- [这两行](#flex-flat)把 `[B, N, H, D]` 的前两维合并：**整个 KV cache 的所有 slot 被当成一条长度为 B × N 的序列**，下标就是 slot 号。合并要求 B、N 两维在显存里相邻，只有 `LBNHC` 满足，所以它只接受这一种布局；
- 「哪个请求的 query 能看哪些 slot」由 `BlockMask` 表达。builder 每步用 `block_table` 建一张「slot 号 → 属于哪个请求、是它的第几个 token」的反查表，再据此构造掩码：一个 query 只看自己请求的、位置不超过自己的那些 slot；
- 好处是不用写 kernel：`flex_attention` 由 `torch.compile` 生成代码。代价是每步要重建掩码，而且 `flex_attention` 没有「写到指定输出」的形式，结果要再拷一次到 `output`。

**特性**：激活可以是 `float32`；KV cache 只支持 `auto`、`float16`、`bfloat16`；不限 head 维数。它在 CUDA 的优先级表里排在 `TRITON_ATTN` 后面，能从实现推出的原因见下篇的[「优先级为什么这么排」](/attention-backends-selection-and-integration.html#8-优先级为什么这么排)。

### 7. MLA 类后端：每个 token 只存一个潜向量

DeepSeek-V2、V3 用的 [MLA](# "tip: Multi-head Latent Attention：每个 token 只存一个低维的潜向量，用的时候再投影出各个 head 的 K、V。结构见《现代 LLM 结构》的《Attention 变体与 KV cache》。") 不存每个 head 的 K、V，只存一个所有 head 共用的潜向量 `kv_c`（DeepSeek-V3 是 512 维）和一段位置编码 `k_pe`（64 维）：

![一个 token 在一层里占的 KV cache：普通 attention 与 MLA](/img/in-post/attention-backends-and-kv-cache-operators-mla-bytes.svg)

它在 vLLM 里是另一个层类 `MLAAttention`（`vllm/model_executor/layers/attention/mla_attention.py`），后端也是另一组。

**形状与布局**：

```python title="vllm/model_executor/layers/attention/mla_attention.py：MLAAttention.get_kv_cache_config（v0.35.0，节选）"
common_kwargs = dict(
    block_size=vllm_config.cache_config.block_size,
    # !ref mla-h
    num_kv_heads=1,
    max_tp_shards=1,
    # !ref mla-c
    head_size=self.head_size,
    dtype=kv_cache_dtype,
    cache_dtype_str=self.kv_cache_dtype,
    kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
    ...
)
```

节选省略了 `state_content_bytes` 一项（几种 MLA 专用量化格式的字节数）。

[H 固定是 1](#mla-h)；[`head_size`](#mla-c) 在层构造时算好，是 `kv_lora_rank + qk_rope_head_dim`，DeepSeek-V3 上是 576；`MLAAttentionSpec` 把 `head_size_v` 的默认值改成 0，表示没有单独的 V。逻辑形状是 `[B, 1, N, 576]`，bf16 下一个 token 在一层里占 576 × 2 = 1152 字节，和 head 数无关。

**写入**：所有 MLA 后端默认共用基类 `MLAAttentionImpl.do_kv_cache_update`，它调 `ops.concat_and_cache_mla`（`csrc/cache_kernels.cu`）：把 `kv_c` 和 `k_pe` 接起来，按 `slot_mapping` 写进去。

**读取**：实现类的接口和普通后端不同。`AttentionImpl` 只有一个 `forward`，`MLAAttentionImpl` 有两个：

- `forward_mha`：prefill 用。把潜向量投影回每个 head 的 K、V，按普通的多头注意力算，计算量小；
- `forward_mqa`：decode 用。不展开 K、V，把投影矩阵吸收到 query 一侧，所有 head 直接对同一份潜向量算，读显存少。

两条路径的推导见[《Attention 变体与 KV cache》](/attention-variants-and-kv-cache.html#四mla把-kv-压成一个-latent)。v0.35.0 里 dense MLA 的后端有这几个：

| 后端 | decode kernel 来自 | 块大小 | compute capability |
|---|---|---|---|
| `TRITON_MLA` | vLLM 自己的 Triton kernel | 16 的倍数 | 不限 |
| `FLASHMLA` | DeepSeek 的 FlashMLA | 64 | 主版本 9 或 10 |
| `FLASH_ATTN_MLA` | vLLM 的 FlashAttention | 16 的倍数 | 主版本 9 |
| `FLASHINFER_MLA` | FlashInfer | 32 或 64 | 主版本 10 |
| `CUTLASS_MLA` | vLLM 用 CUTLASS 写的 kernel | 128 | 主版本 10 |
| `CPU_MLA`、`AMX_MLA` | vLLM 的 CPU 实现 | | CPU |
| `ROCM_AITER_MLA` | AMD 的 AITER | | AMD GPU |

表：v0.35.0 里的 dense MLA 后端

块大小这一列差别很大：64、128、16 的倍数。同一个 DeepSeek-V3，换一个 MLA 后端，KV cache 的块大小可能就得跟着换，这是「KV cache 的形状跟着后端走」最直接的例子。

### 8. 各后端对比：为什么不能只换读取 kernel

![同一块 KV cache 在各后端下的显存排列（2 个 KV head、每块 4 个 token 的小例子）](/img/in-post/attention-backends-and-kv-cache-operators-layouts.svg)

| 后端 | 逻辑形状里的 H、C | 接受的布局（首选在前） | 写入 | 读取 | 元数据里多出来的 |
|---|---|---|---|---|---|
| `FLASH_ATTN` | H = KV head 数<br/>C = K 接 V | 不声明 | `reshape_and_cache_flash`（CUDA） | `flash_attn_varlen_func`，一个 kernel 管 prefill 和 decode | `scheduler_metadata`（第 3 版） |
| `FLASHINFER` | 同上；NVFP4 时 H 翻倍 | Blackwell：`LBHNC`、`BLHNC`<br/>其他：除 `LHBNC` 外的五种 | 同上 | prefill、decode 各用原生 wrapper，或 TRTLLM、XQA 接口 | decode / prefill 的切分<br/>原生 wrapper 另要：压缩行格式的块号表、已 `plan` 好的 wrapper |
| `TRITON_ATTN` | 同 `FLASH_ATTN`；按 token 按 head 量化时 C 里多两个 fp32 | 不声明 | `triton_reshape_and_cache_flash`（Triton） | `unified_attention`（Triton） | 分段 softmax 的工作区 |
| `CPU_ATTN` | 同 `FLASH_ATTN`，但每个 head 内 K 一段、V 一段 | `LBHNC` | `cpu_attn_reshape_and_cache`（C++） | `cpu_attention_with_kv_cache`（C++，按指令集分实现） | `scheduler_metadata` |
| `ROCM_ATTN` | H = 2（K、V 各一槽）<br/>C = 全部 head 的 K（或 V） | `LHBNC`、`LBHNC` | `reshape_and_cache`（原生）或 Triton 版 | prefill 一个 Triton kernel，decode 一个 HIP 或 Triton kernel | 无 |
| `FLEX_ATTENTION` | 同 `FLASH_ATTN` | `LBNHC` | `reshape_and_cache_flash`（CUDA） | `torch.nn.attention.flex_attention` | `BlockMask`<br/>slot 到请求的反查表 |
| MLA 类 | H = 1<br/>C = `kv_c` 接 `k_pe` | 不声明（稀疏的几个除外） | `concat_and_cache_mla` | `forward_mha`（prefill）与 `forward_mqa`（decode）各一套 | decode / prefill 的切分<br/>各后端自己的规划结果 |

表：七类后端在形状、布局、写入、读取、元数据上的差别

**说明**：

- 表里没有两行是完全一样的。把 `FLASH_ATTN` 的读取 kernel 单独换成 `ROCM_ATTN` 的，它会按「K 一个平面、V 一个平面」去读一块「K、V 拼在一起」的显存，读到的全是错的；把 `FLEX_ATTENTION` 的读取放到 `LBHNC` 上，那行 `view` 直接报错；
- 写入函数的种类比读取 kernel 少。几个后端能共用 `reshape_and_cache_flash`，是因为它们对「一个格子里是 K 接 V」这件事看法一致，并且写入 kernel 按步长寻址；
- 元数据一列说明第三件要一起换的东西：FlashInfer 的原生 wrapper 要压缩行格式的块号表和提前 `plan`，FlexAttention 要掩码，FlashAttention 第 3 版要调度表。这些都得在每步进模型之前算好。

`vllm/v1/attention/backends/` 下还有一些这里没有展开的后端，按用途分：

- **两个后端拼成一个**：`TRITON_FLASH_ATTN`、`TRITON_FLASHINFER`（`composite.py`）。多模态前缀要双向注意力的 batch 走 Triton，其余走 FlashAttention 或 FlashInfer，两者共用一块 KV cache，所以要求两个后端的 `customize_spec` 结果相同、布局有交集；
- **K、V 维数不同的模型**：`FLASH_ATTN_DIFFKV`、`TRITON_ATTN_DIFFKV`，C 是 `head_size + head_size_v`；
- **更低比特的 KV cache**：`TURBOQUANT`、`ULTRAQUANT`、`ROCM_OCTAVE`，各自把 K、V 压成 3 到 8 bit 存进一个格子，`customize_spec` 给出压缩后的字节数；
- **绑定某类硬件或模型的**：`B12X`（compute capability 12.x）、`HPC_ATTN`（腾讯 hpc-ops 的算子，注释写明只支持 Hopper、块大小 64）、`FLASHINFER_TS`（投机解码的草稿模型用）；
- **不是 attention 的状态层**：`mamba_attn.py`、`linear_attn.py`、`gdn_attn.py` 等。Mamba 一类的层也有跨步的状态，vLLM 让它们复用了同一套「后端、builder、块表」的框架，登记在另一个枚举 `MambaAttentionBackendEnum` 里。

## 七、FP8 与 NVFP4 KV cache

`--kv-cache-dtype fp8` 让 KV cache 的每个数只占 1 字节（E4M3，它的格子怎么分布见[《低比特线性层》的「FP8：E4M3 与手算」](/low-bit-linear-layer-operators.html#7-fp8e4m3-与手算)），同样的显存能放两倍的 token。写入一侧[第六章第 1 节](#1-flash_attnkv-拼在最后一维按-block_table-读)已经看到：`reshape_and_cache_flash` 拷贝时用 `layer._k_scale`、`layer._v_scale` 把 bf16 量化成 FP8。还剩两个问题：这两个 scale 从哪来、多细；读取时各后端怎样用它们。

### 1. scale 从哪来

加载权重之后，`Attention` 层上挂的 `BaseKVCacheMethod` 决定 `_k_scale`、`_v_scale` 的值：

```python title="vllm/model_executor/layers/quantization/kv_cache.py：BaseKVCacheMethod.process_weights_after_loading（v0.35.0，节选）"
# !ref kvs-pth
if kv_cache_uses_per_token_head_scales(layer.kv_cache_dtype):
    layer._k_scale.copy_(1.0)
    ...
    return
...
if is_quantized_kv_cache(layer.kv_cache_dtype):
    # !ref kvs-ckpt
    if layer.k_scale > 0.0 and layer.v_scale > 0.0:
        # We prefer to use separate k_scale and v_scale if present
        k_scale = layer.k_scale.to("cpu").tolist()
        v_scale = layer.v_scale.to("cpu").tolist()
        ...
    # !ref kvs-default
    elif layer.k_scale < 0.0 and layer.v_scale < 0.0:
        # If no scales were loaded (both scales are invalid negative
        # values), use the default value of 1.0
        k_scale = 1.0
        v_scale = 1.0
    else:
        # !ref kvs-dup
        # If we find a single kv_scale in the checkpoint, we remap
        # kv_scale to k_scale during weight loading, and duplicate
        # k_scale to v_scale here
        ...
```

**说明**：

- [checkpoint 里有 `k_scale`、`v_scale`](#kvs-ckpt) 就用它们。它们是量化工具（如 llm-compressor）用校准数据事先算好的，**静态**，整个张量一个数；[只有一个 `kv_scale`](#kvs-dup) 时 K、V 共用；
- [都没有时取 1.0](#kvs-default)，并打一条告警「Using KV cache scaling factor 1.0 for fp8_e4m3」。v0.35.0 的文档 `docs/features/quantization/quantized_kvcache.md` 把「不校准、scale 全为 1.0」列为默认做法，推荐的是用 llm-compressor 校准。下面的脚本会看到 1.0 对数值很小的层有多不利；
- Q 的 scale 同理来自 checkpoint 的 `q_scale`，没有时按 1.0，并打「Using uncalibrated q_scale」的告警。它只在后端把 Q 也量化成 FP8 时用到；
- **按 KV head 的 scale**：compressed-tensors 格式的 `kv_cache_scheme` 里 `strategy` 是 `attn_head` 时，`k_scale`、`v_scale` 每个 KV head 一个，`Attention` 层把 `use_per_head_quant_scales` 交给选择器。v0.35.0 里只有 `FLASH_ATTN` 声明支持（`supports_per_head_quant_scales`，FlashAttention 第 3 版起），文档也写明这种粒度只有 Flash Attention 后端可用；
- **按 token 按 head 的 scale**（`int8_per_token_head` 等三种，只有 `TRITON_ATTN` 支持）：[scale 不从 checkpoint 来](#kvs-pth)，写入时由 kernel 对每个（token，head）现算，存在 KV cache 格子的后面（第六章第 3 节说的 C 加大）。这是 v0.35.0 里唯一动态求的 KV scale。

### 2. 四个数的写入与两种读法

![FP8 KV cache：四个数从写入到两种读法](/img/in-post/attention-backends-and-kv-cache-operators-fp8-two-reads.svg)

- **写入**：K 除以 `k_scale`，舍入到 FP8 能表示的数。16 到 32 之间的格子间隔是 2，所以 26.5 存成 26；128 到 256 之间间隔 16，155 存成 160；
- **读法一**：每个数先乘回 scale，再用 bf16 点积；
- **读法二**：FP8 的数直接点积，最后乘一次 scale。整个张量只有一个 scale，可以从求和里提出来。kernel 把它并进 softmax 前那个 $$1/\sqrt{d}$$，V 的 scale 同理并到输出上；
- 两种读法都得 0.57。Q 也量化成 FP8（除以 `q_scale`）时，矩阵乘就能整个在 FP8 的 Tensor Core 上做，分数再乘 `q_scale × k_scale / √d`。

Q 由谁量化：`Attention.__init__` 在后端的 `supports_quant_query_input` 为真、KV cache 是 `fp8*` 或 `nvfp4*`（按 token 按 head 的除外）时建一个 `QuantFP8`，`forward` 里先把 query 量化成 FP8 再交给后端。MLA 的层在 decode 的 `forward_mqa` 之前做同样的事（几个 MLA 后端共用的基类 `MLACommonImpl` 把 `supports_quant_query_input` 设为真，`TRITON_MLA` 在 FP8 时把它改成假）。

### 3. 各后端怎样读 FP8 的 KV

| 读法 | 谁这么读 | 具体怎么做 |
|---|---|---|
| 读法一：Q 是 bf16，先把 K、V 还原 | `TRITON_MLA` | `supports_quant_query_input` 设为假，kernel 读入时反量化（源码注释：dequantize to BF16 on load） |
| | `TRITON_ATTN`，Q 不是 FP8 时（ROCm 的 gfx90a、gfx11） | 每读一块就乘 scale，还原成 Q 的精度（`_cast_kv_tile`） |
| | `FLASH_ATTN`，Hopper 上 FlashAttention 第 4 版、head 512 | 这条路径不接 FP8 的 Q，由 kernel 读 KV 时反量化 |
| | `FLASHINFER` 的 TRTLLM prefill，Q 是 bf16 时 | TRTLLM 的 prefill 不接「bf16 Q + FP8 KV」，先用一个 Triton kernel 把本步用到的块还原进一块临时的 bf16 缓冲区再算 |
| 读法二：Q 也是 FP8，scale 并进分数和输出 | `FLASH_ATTN` | K、V 的视图转成 FP8 交给 kernel，Q 已在 `Attention` 层量化，`q_descale`、`k_descale`、`v_descale` 作为张量传入 |
| | `TRITON_ATTN`（CUDA 上默认） | 分数乘 `sm_scale × q_scale × k_scale`，累加完再乘 `v_scale` |
| | `FLASHINFER` 的 TRTLLM 路径 | scale 是主机上的浮点数，并成 `bmm1_scale = sm_scale × q_scale × k_scale`、`bmm2_scale = v_scale` |
| | `FLASHMLA` | decode 调 `flash_mla_with_kvcache_fp8`，传 `descale_q`、`descale_k` |
| | `FLASHINFER_MLA` | `bmm1_scale = scale × q_scale × k_scale`，`bmm2_scale = k_scale`：V 也是那份潜向量，用同一个 scale |
| 两种都不是 | `CUTLASS_MLA` | `q_scale` 或 `k_scale` 不是 1.0 时，decode 抛 `NotImplementedError` |

表：各后端怎样读 FP8 KV cache（vLLM v0.35.0）

`FLASHINFER` 上 Q 是什么精度，由 `get_q_data_type` 按硬件定：Hopper 的 prefill 和 Blackwell 上是 FP8；Hopper 和 CC 12.x 的 XQA decode，以及只有 FA2 路径的卡（如 CC 8.9），Q 保持模型精度，scale 传给 FlashInfer，由它的 kernel 处理。

上面说的都是按张量给一个 scale。**`TRITON_ATTN` 还支持按 token 按 head 的动态 scale**，写入时现算：每个 token、每个 head 各有一个 K 的 scale 和一个 V 的 scale，读取时 K 的 scale 逐列乘到分数 S 上，V 的 scale 乘到概率 P 上。

能不能用，还要看硬件和 checkpoint 里的 scale 是什么粒度：

| 后端 | 支持的量化 KV 类型 | 硬件条件 | scale 的来源与粒度 |
|---|---|---|---|
| `FLASH_ATTN` | `fp8`、`fp8_e4m3` | Hopper 上用 FlashAttention 第 3 版（第 4 版限 head 512）；Blackwell 上用第 4 版。A100 上的第 2 版不行（`flash_attn_supports_kv_cache_dtype`） | 静态，来自 checkpoint；按张量，或按 KV head（第 3 版起） |
| `FLASHINFER` | `fp8`、`fp8_e4m3`、`fp8_e5m2`<br/>`nvfp4`、`nvfp4_4over6` | 见上一段 | FP8 是静态的，来自 checkpoint，按张量（`_k_scale_float` 等）；NVFP4 见下一节 |
| `TRITON_ATTN` | `fp8`、`fp8_e4m3`、`fp8_e5m2`<br/>三种按 token 按 head 的类型 | CUDA 上要 CC 8.9 起 | 按张量的静态，来自 checkpoint；按 token 按 head 的动态，写入时现算 |
| `FLASHMLA`、`FLASHINFER_MLA` | `fp8`、`fp8_e4m3` | | 静态，按张量；潜向量只有 `_k_scale` 一个 |
| `TRITON_MLA` | 同上 | CUDA 上要 CC 8.9 起 | 同上 |
| `CUTLASS_MLA` | 同上 | | 只能是 1.0 |
| `FLASH_ATTN_MLA` | 无 | | |

表：各后端支持的量化 KV 类型、硬件条件与 scale（vLLM v0.35.0）

> [!NOTE] MLA 的 prefill 可以和 decode 读法不同
> MLA 的 prefill（`forward_mha`）要把历史的潜向量取出来，投影回每个 head 的 K、V。取的时候调 `ops.gather_and_maybe_dequant_cache`，用 `k_scale` 把 FP8 反量化进一块 bf16 的工作区（走 FP8 prefill 的配置除外）。

### 4. NVFP4：4 bit 的数后面接一段块 scale

FP8 是一整个张量共用一个 scale。NVFP4 每 16 个数一组，每组一个 scale，scale 和数据存在一起：

![一个 token、一个 head 的 K 按 bf16、FP8、NVFP4 各占多少字节](/img/in-post/attention-backends-and-kv-cache-operators-nvfp4-cell.svg)

- **一个格子**：`head_size // 2` 字节的 4 bit 数，后面接 `head_size // 16` 字节的 FP8 块 scale（`nvfp4_kv_cache_full_dim`）。Llama 3 8B 的 head 是 128 维，一个 head 的 K 从 bf16 的 256 字节变成 64 + 8 = 72 字节；
- **K、V 怎样放**：`customize_spec` 把 H 翻倍，一页的前一半字节放 K、后一半放 V。块内 head 在外时，正好是前一半 head 槽和后一半 head 槽（第六章第 2 节）；
- **写入**：块 scale 由写入函数现算，不来自 checkpoint。FA2 路径的写入函数是 `nvfp4_quantize_append_paged_kv_cache_with_slot_mapping`，它同时拿到 `_k_scale`、`_v_scale`；
- **读取**：只有 `FLASHINFER` 支持。Blackwell 上走 TRTLLM 的 kernel，要求 Q 是 FP8（源码里有断言）；CC 8.x、9.x、12.x 上走 FlashInfer 的 FA2 路径，Q 保持模型精度。4 bit 数在 FlashInfer 的 kernel 里怎样解，vLLM 源码看不到。

### 5. 两种读法的误差，与 scale 取 1.0 的代价

用一个 decode 步验证两种读法，再看 scale 取 1.0 的代价（K、V 是标准差 0.002 的随机数，64 个历史 token、2 个 head）：

```python title="fp8_kv_cache.py：两种读法（节选）"
def to_fp8(x, scale):
    """写入侧：除以 scale、截到 ±448、舍入到最近的 E4M3 数。"""
    return (x / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)

def fp8_paths(q, k, v, k_scale, v_scale, q_scale, sm_scale):
    k8, v8 = to_fp8(k, k_scale), to_fp8(v, v_scale)
    # !ref fp8-dq
    out_dequant = decode_attention(q, k8.float() * k_scale, v8.float() * v_scale, sm_scale)
    q8 = to_fp8(q, q_scale)
    # !ref fp8-fold +1
    s = torch.einsum("hd,lhd->hl", q8.float(), k8.float()) * (sm_scale * q_scale * k_scale)
    p = torch.softmax(s, dim=-1)
    out_fold = torch.einsum("hl,lhd->hd", p, v8.float()) * v_scale
    return out_dequant, out_fold
```

```text title="fp8_kv_cache.py 在 PyTorch 2.2.2 CPU 上的输出"
== 手算例子 ==
k / k_scale        : [26.5, -60.0, 3.7, 155.0]
存下的 E4M3 数      : [26.0, -60.0, 3.75, 160.0]
读回 = 存的数 × 0.02: [0.52, -1.2, 0.075, 3.2]
读法一 先反量化再点积: 0.5700
读法二 点积 28.5 再 × 0.02: 0.5700
原始 k 的点积       : 0.5570
== 一个 decode token 对 64 个历史 token ==
校准过的 scale: k_scale=1.83e-05 v_scale=1.66e-05  先反量化 相对误差=0.0314  FP8 Q 并 scale 相对误差=0.0314
默认 scale 1.0: k_scale=1 v_scale=1  先反量化 相对误差=0.3076  FP8 Q 并 scale 相对误差=0.3076
```

**说明**：

- 手算例子的四行和第 2 节的图一致；
- [读法一](#fp8-dq)和[读法二](#fp8-fold)的误差相同到小数点后四位：误差来自把 K、V 舍入到 E4M3，不来自在哪一步乘 scale。CPU 上没有 FP8 矩阵乘，脚本先把 FP8 数无损转回 float32 再乘，数值上等于 FP8 相乘、FP32 累加；
- 校准过的 scale（绝对值最大的数 ÷ 448）下平均相对误差 0.0314；scale 取默认的 1.0 时涨到 0.3076。标准差 0.002 的数除以 1.0 还是 0.002 左右，落在 E4M3 最小的正规数 $$2^{-6} \approx 0.0156$$ 以下，只剩次正规数那几个间隔 $$2^{-9} \approx 0.00195$$ 的格子。这就是那条「Using KV cache scaling factor 1.0」告警要提醒的事。

## 八、滑动窗口与 prefix caching：kernel 读到什么

前面的例子里，一个请求的块表列出它的全部历史，kernel 从头读到尾。有两种情况块表里的内容会变：滑动窗口层把旧的块还回去；prefix caching 命中时，前几块是别的请求写的。

### 1. 滑动窗口：窗口外的整块换成 0 号块

**滑动窗口层和全注意力层分在不同的 KV cache 组**。[滑动窗口](# "tip: sliding window attention：每个 token 只对它自己和前面 sliding_window − 1 个 token 做注意力，更早的看不到。")层只需要最后 `sliding_window` 个 token 的 K、V，更早的块可以还回去；全注意力层要留住一个请求的全部历史。两种层对块的需求不同，不能共用一张块表。vLLM 把层分成若干 **KV cache 组**（`KVCacheGroup`，`vllm/v1/kv_cache_interface.py`）：一组共用一张块表，组内的层分配策略（`ManagerConfig`）和块大小相同。`vllm/v1/core/kv_cache_planning.py` 里 `_get_kv_cache_groups_uniform_page_size` 的注释给了分组的例子：

- 10 个全注意力层、20 个滑动窗口层的模型，可以看成（1 个全注意力，2 个滑动窗口）这个模式重复 10 次，分成 3 组，每组 10 层；
- 所有组的一个块在显存里占的字节必须相同，因为块来自同一个池；
- 同一组里的层必须是同一种 attention 类型。

每一步，model runner 为每个组各准备一份元数据：`query_start_loc`、`seq_lens` 各组相同，`block_table` 和 `slot_mapping` 各组各一份。

**窗口外的块在块表里是 0 号块**。滑动窗口组的分配器（`SlidingWindowManager`，`vllm/v1/core/single_type_kv_cache_manager.py`）每步把窗口外的整块还回去，在这个请求的块表里换成 `null_block`，也就是第二章说的 0 号块。按它的 `get_num_skipped_tokens`，窗口为 W、已算 n 个 token 时，前 $$n - (W - 1)$$ 个 token 已在窗口外。例子（要看到「整块在窗口外」，历史得长一些，所以换一个已算 10 个 token 的请求）：

![同一个请求在两个组里的块表：窗口外的整块被换成 0 号块](/img/in-post/attention-backends-and-kv-cache-operators-sliding-window.svg)

10 − (4 − 1) = 7，位置 0 到 6 都在窗口外。还得回去的只有整块，所以换掉的是位置 0 到 3 那一块。滑动窗口组的 `seq_lens` 仍是 11，不会因为还了块而变短。

这对后端有两条要求：

1. `supports_sliding_window()` 要返回真，否则能力检查不通过，这个后端选不上（基类默认是假）；
2. 读取 kernel 要真的按窗口算，窗口外的位置不能进结果：块表里窗口外的格子是 0 号块，里面不是这个请求的数据。`FLASH_ATTN` 在 `__init__` 里把窗口换成 FlashAttention 的写法 `(sliding_window - 1, 0)`，前向时作为 `window_size` 传进去。

用第三章的最小实现验证第二条：把块表换成 [0, 4, 7]，往 0 号块里填 100，一种按窗口从块表第 1 列开始读，一种不管窗口、照旧读整张块表：

```python title="prefix_and_window.py：按窗口读（节选）"
def gather_window(cache, block_ids, start, seq_len):
    """取位置 start..seq_len-1：从 start 所在的块开始读，前面的块一个都不碰。"""
    # !ref sw-first
    first_block = start // BLOCK
    last_block = (seq_len + BLOCK - 1) // BLOCK
    pages = cache[block_ids[first_block:last_block]]
    flat = pages.reshape(-1, *cache.shape[2:])
    return flat[start - first_block * BLOCK: seq_len - first_block * BLOCK]

def windowed_paged_attention(q, k_cache, v_cache, block_ids, seq_len, window):
    """decode 一个 token（位置 seq_len - 1），只看最后 window 个位置。"""
    # !ref sw-start
    start = max(seq_len - window, 0)
    k = gather_window(k_cache, block_ids, start, seq_len)
    v = gather_window(v_cache, block_ids, start, seq_len)
    return attend(q, k, v, SCALE, context_len=k.shape[0] - 1)
```

[窗口起点](#sw-start)是 11 − 4 = 7，[从第 7 // 4 = 1 列开始读块表](#sw-first)，第 0 列的 0 号块不读。输出：

```text title="prefix_and_window.py 在 PyTorch 2.2.2 CPU 上的输出（滑动窗口一段）"
块表 [0, 4, 7]，窗口 4，本步位置 10，读位置 7..10
按窗口读（从块表第 1 列开始）: 最大误差=0.00e+00
不按窗口读（整张块表）      : 最大误差=1.00e+02
```

按窗口读和「连续历史上只取位置 7 到 10」逐位相同；不管窗口的那一种把 0 号块里的 100 当成了位置 0 到 3 的 K、V，误差是 100。最小实现是直接不读窗口外的块；真实 kernel 的做法各有不同，但窗口外的位置都不能进 softmax。

### 2. prefix caching：命中的 token 不进本步的 query

prefix caching 命中时，attention 只算没命中的 token。prefix caching 的管理在调度器一侧（见[《KV Cache：LLM Serving 的第一号内存问题》](/kv-cache-memory-core.html)），落到 attention 算子上有三条可以核实的规则：

1. **按整块命中**。块的哈希只对填满的块算（`kv_cache_utils.py` 的注释：We only hash full blocks），命中的 token 数是块大小的整数倍；
2. **最后一个 token 一定重算**。`KVCacheManager.get_computed_blocks` 把命中长度上限设成 prompt 长度减 1，因为要算出最后一个位置的 logits；又因为命中必须按块对齐，有时要重算一整块（源码注释）；
3. **命中的 token 不进本步的 query**。调度器从命中的位置开始排 token，attention 看到的这个请求是「已有 context、本步再来几个 token」，和 chunked prefill 的后一段形状相同。

两个 prompt 前 8 个 token 相同的请求：

![prefix cache 命中：两张块表指向同样的两块](/img/in-post/attention-backends-and-kv-cache-operators-prefix-cache.svg)

- 不命中时 B 要算 10 行，`query_start_loc` 是 [0, 10]，三块都是自己的；命中后只算 2 行，context_len 是 10 − 2 = 8；
- kernel 不需要为命中做任何事：它本来就按 `seq_lens` 和 `block_table` 读全部历史，按 context_len 放因果掩码。块 3、1 被两个请求的块表同时引用，读取时没有区别；写入只发生在 `slot_mapping` 指向的新 slot，不会改到共用的块。

```text title="prefix_and_window.py 在 PyTorch 2.2.2 CPU 上的输出（prefix caching 一段）"
B 的元数据: block_table=[[3, 1, 6]] query_start_loc=[0, 2] seq_lens=[10]
           slot_mapping=[24, 25] context_len=8
命中后只算 2 行 与 整段 prefill 的最后 2 行: 最大误差=1.19e-07
```

命中后只算 2 行的结果，和 B 不命中、10 个 token 整段 prefill 时的最后 2 行相差 $$10^{-7}$$ 量级，是 float32 计算顺序不同的舍入差。

## 九、本文小结

- **算什么**：一步 attention 是本步的 q 对这个请求全部历史的 K、V 做「点积、缩放、softmax、加权求和」。历史的 K、V 不随后来的 token 变，所以存进 KV cache；请求长度不定，所以 KV cache 分页。
- **四样东西**：一块形状约定好的显存、按 `slot_mapping` 写的函数、按 `block_table` 读并计算的 kernel、每步的元数据。它们两两之间有约定，所以绑成一个后端，要换一起换。
- **v0.35.0 的约定**：每层的 KV cache 是一块共享缓冲区上的视图，逻辑形状固定为 `[B, H, N, C]`，物理布局是六种之一，全模型统一。后端通过 `customize_spec`、`supported_kv_cache_layouts`、`get_supported_kernel_block_sizes` 提要求。
- **GPU 上的读取 kernel**：不先把历史拷成连续的一份，而是在 kernel 里查 `block_table` 得到物理块号、按三个步长算地址，一页一页地读 K、V，用 online softmax 累加；GQA 靠 `h // GROUP` 选 KV head，不复制数据；最后一页用掩码盖住超出 `seq_len` 的位置，`seq_len` 为 0 的补齐请求输出 0。第五章的 Triton kernel 一个 program 负责（请求，query head），vLLM 的 `kernel_unified_attention` 一个 program 负责一整组 query head，同一页 K、V 只读一次。
- **现有后端的差别**：`FLASH_ATTN`、`TRITON_ATTN`、`FLEX_ATTENTION` 把 K、V 拼在最后一维；`CPU_ATTN` 每个 head 里 K、V 各一段；`ROCM_ATTN` 把 K、V 拆成两个平面；MLA 只存一个潜向量。读取上，`FLASH_ATTN` 和 `TRITON_ATTN` 一个 kernel 管 prefill 和 decode，`FLASHINFER`、`ROCM_ATTN`、MLA 分两条路。元数据上，FlashInfer 的原生 wrapper 要压缩行格式的块号表并提前 `plan`，FlexAttention 要掩码。**表里没有两行完全一样，所以只能整个后端一起换**。
- **FP8 与 NVFP4 KV cache**：按张量的 `k_scale`、`v_scale` 是静态的，来自 checkpoint，没有就取 1.0（数值小的层误差会大很多）；按 KV head 的只有 `FLASH_ATTN` 支持，按 token 按 head 的只有 `TRITON_ATTN`，后者是写入时现算的。读取有两种做法：读入时乘 scale 反量化（`TRITON_MLA`，Q 不是 FP8 时的 `TRITON_ATTN`），或者 Q 也量化成 FP8、把 scale 并进分数和输出（`FLASH_ATTN`、CUDA 上的 `TRITON_ATTN`、`FLASHMLA`、`FLASHINFER_MLA`，以及 Q 是 FP8 时的 `FLASHINFER`）。NVFP4 KV cache 只有 `FLASHINFER` 支持。
- **滑动窗口与 prefix caching**：滑动窗口层和全注意力层分在不同的 KV cache 组，每组一张块表、一份 `slot_mapping`，`query_start_loc` 和 `seq_lens` 共用；窗口外的块在块表里换成 0 号块，kernel 必须按窗口算。prefix caching 按整块命中、最后一个 token 一定重算；命中的 token 不进本步的 query，attention 看到的是「已有 context、再来几个 token」，块表前几列和别的请求共用。

**落地顺序**（写一个新的读取 kernel 时）：

1. 先定 KV 的排法：能沿用「K、V 拼在最后一维」就沿用，写入可以直接用 `reshape_and_cache_flash`；
2. 写一份 CPU 参考：按块表取出历史再算，和连续历史上的结果对照；
3. 写 decode kernel：按步长寻址，查块表，online softmax 累加；用填满随机数的 KV cache 对拍，两种布局各测一次；
4. 再加 prefill 和混合 batch，最后才考虑切段、低比特和滑动窗口。

**留给下篇的问题**：54 个名字里，启动时怎样选中一个；写好了 kernel，还要交出哪些方法，引擎才会每步来调它。见[《attention 后端与 KV cache（下）——怎样选、怎样接进 vLLM》](/attention-backends-selection-and-integration.html)。

**配套代码**：`ai-learning-labs` 仓库的 `operator-development/attention-backend/`。`paged_attention.py`（第二、三章）、`kv_layouts.py`（第四章第 4 节）、`fp8_kv_cache.py`（第七章）和 `prefix_and_window.py`（第八章）只依赖 PyTorch，CPU 上即可运行；`triton_paged_decode.py`（第五章）要装 Triton 3.8 以上，有 NVIDIA 显卡时直接运行，没有时用 `TRITON_INTERPRET=1` 在 CPU 上解释执行。本文涉及的真实后端里，`CPU_ATTN` 可以在没有 GPU 的机器上跑；`FLASH_ATTN`、`FLASHINFER`、各 MLA 后端需要 NVIDIA 显卡，`ROCM_ATTN` 需要 AMD 显卡。

## 十、自测

1. 第二章的手算例子里，如果只有 t0、t1 两个 token（t1 是本步的新 token），head 1 的两个权重各是多少？

   <details markdown="1"><summary>答案</summary>
   点积是 2、0，除以 1.4142 得 1.4142、0，取 exp 得 4.1133、1，和为 5.1133，权重是 0.8044、0.1956。
   </details>

2. `block_size` = 4，一个请求的 `block_table` 行是 [5, 2, 7]，已有 9 个 token。它下一步 decode 的新 token 写到哪个 slot？再下三步呢？

   <details markdown="1"><summary>答案</summary>
   新 token 的位置是 9：9 // 4 = 2，第 2 列是块 7，偏移 1，slot = 7 × 4 + 1 = 29。之后两步是位置 10、11，slot 30、31。再下一步位置 12 要第 3 列，块表里还没有，调度器得先分配一个新块；slot 号取决于分到哪一块。
   </details>

3. Llama 3 8B（8 个 KV head，head 128 维，bf16）在默认块大小 64 下，一层里一个块占多少字节？`LBNHC` 布局下，`FLASH_ATTN` 拆出来的 `key_cache` 相邻两个 token 相差多少个 bf16？

   <details markdown="1"><summary>答案</summary>
   一个块：8 × 64 × (128 + 128) × 2 = 262144 字节，即 256 KiB。相邻 token 相差 8 × 256 = 2048 个 bf16（一个 token 的 8 个 head，每个 head 是 K 的 128 个接 V 的 128 个）。
   </details>

4. 为什么 `CPU_ATTN` 只接受 `LBHNC`，`FLEX_ATTENTION` 只接受 `LBNHC`？

   <details markdown="1"><summary>答案</summary>
   `CPU_ATTN` 把 `[B, H, N, 2D]` 用 `view` 重新看成 `[B, H, 2N, D]`，要求一个（块，head）的全部数据在显存里连续，只有块内 head 在外的布局满足。`FLEX_ATTENTION` 把 `[B, N, H, D]` 的前两维用 `view` 合并成一条 slot 序列，要求块和 token 两维在显存里相邻，只有 `LBNHC` 满足。
   </details>

5. 第五章的 decode kernel 里，请求的 `seq_len` 是 9、`block_size` 是 4。这个 program 循环几次？最后一次的 `valid` 是什么？如果把 `out = acc / tl.where(l > 0, l, 1.0)` 改成 `out = acc / l`，`seq_len` 为 0 的补齐请求会输出什么？

   <details markdown="1"><summary>答案</summary>
   循环 $$\lceil 9 / 4 \rceil = 3$$ 次；最后一次是第 2 页，位置 8 到 11，`valid` 是 [是, 否, 否, 否]，只有位置 8 有效。改成 `acc / l` 后，`seq_len` 为 0 时循环一次不跑，`acc`、`l` 都是 0，输出 0 ÷ 0 = NaN。
   </details>

6. 第六章把 R1 的历史切成两段时，段 0 的 `m` 是 1.41、`l` 是 2.99，段 1 的 `m` 是 2.12、`l` 是 1.74。合并时为什么不能直接把两个 `l` 相加？

   <details markdown="1"><summary>答案</summary>
   `l` 是「分数减去本段的 m 再取 exp」之和，两段减的 m 不同，数的单位就不同。先把段 0 换算到 m = 2.12：2.99 × exp(1.41 − 2.12) = 1.47，再加 1.74，得 3.21，和不切时的 `l` 相同。
   </details>

7. `k_scale` = 0.5，一个 K 值是 −3.3，写进 FP8 E4M3 的 KV cache 存下的是哪个数？读回来是多少？（E4M3 在 4 到 8 之间的间隔是 0.5）

   <details markdown="1"><summary>答案</summary>
   −3.3 ÷ 0.5 = −6.6，落在 4 到 8 之间，相邻的可表示数是 −6.5 和 −7，−6.5 更近，存 −6.5。读回 −6.5 × 0.5 = −3.25，误差 0.05。
   </details>

8. 一个 FP8 checkpoint 没带 `k_scale`、`v_scale`，用 `--kv-cache-dtype fp8` 启动。KV cache 用的 scale 是多少？A100 上的 `FLASH_ATTN` 能读这块 KV cache 吗？

   <details markdown="1"><summary>答案</summary>
   scale 取 1.0，启动时打一条「Using KV cache scaling factor 1.0 for fp8_e4m3」的告警。A100 上不能：`FLASH_ATTN` 的 FP8 KV cache 只在 Hopper 的 FlashAttention 第 3 版（第 4 版限 head 512）和 Blackwell 的第 4 版上可用，A100 用的是第 2 版，`supports_kv_cache_dtype` 返回假，启动时不会选它。
   </details>

9. 块大小 16，请求 B 的 prompt 有 40 个 token，前 32 个和一个已缓存的请求完全相同。B 的第一步 `query_start_loc`、`seq_lens`、`slot_mapping` 的长度各是多少？如果 B 的 prompt 正好是那 32 个 token，命中几个？

   <details markdown="1"><summary>答案</summary>
   命中两整块、32 个 token，本步只算 8 个：`query_start_loc` 是 [0, 8]，`seq_lens` 是 [40]，`slot_mapping` 长度 8。prompt 正好 32 个 token 时，命中上限是 32 − 1 = 31，按块对齐只能命中 1 块、16 个 token，后 16 个（包括最后一个）重算。
   </details>

[^q0]: 因为 attention 的 kernel 读的是一块跨步存在、由别的调用写好的显存，它对这块显存有四方面的假设，换 kernel 时这些假设都会变。一，形状与布局：K、V 是拼在一个格子里（`FLASH_ATTN`）、每个 head 内各一段（`CPU_ATTN`）、各一个平面（`ROCM_ATTN`），还是只有一个潜向量（MLA）；块内先排 token 还是先排 head；一块能放几个 token。二，写入函数：必须按读取 kernel 认的排法写。三，每步的元数据：FlashAttention 第 3 版要调度表，FlashInfer 的原生 wrapper 要压缩行格式的块号表和提前 `plan`，FlexAttention 要掩码。四，对 CUDA Graph 的支持程度。KV cache 启动时按选中后端的要求分配一次，运行中不能改，所以后端在层构造时选定，整个进程不换。详见[第三章第 5 节](#5-最小实现和真实后端差在哪)和[第六章第 8 节](#8-各后端对比为什么不能只换读取-kernel)。

[^q1]: 靠两层间接寻址。每步 model runner 给 kernel 一张 `block_table`（每个请求一行，按顺序列出它占的物理块号）和 `seq_lens`（每个请求的总长度）。kernel 里一个 program 负责一个（请求，query head）：先用（请求号，第几页）查块表得物理块号，再用块号和三个步长算出这一页的地址，把 K、V 直接从分页的显存读进寄存器，不先拷成连续的一份。布局不同只是三个步长不同，所以同一个 kernel 能读 `LBNHC` 和 `LBHNC`。分数一页一页地出来，用 online softmax 维护 `m`、`l`、`acc` 三个量，读完再除。最后一页用 `seq_lens` 算出的掩码盖住超出长度的位置；长度为 0 的补齐请求输出 0。详见[第五章](#五按块表逐页读的-triton-decode-kernel)。
