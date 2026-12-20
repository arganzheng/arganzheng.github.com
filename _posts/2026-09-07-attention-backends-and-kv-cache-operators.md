---
layout: post
series: operator-development
title: "算子开发（05）：attention 后端与 KV cache"
subtitle: "Attention Backends and the KV Cache: Layout, Per-Step Write and Read, Metadata and Integration"
tags: [Operator, Kernel, vLLM, Attention, KV-Cache, AI-Infra]
catalog: true
updated: 2026-12-20
---

> **更新 @2026-12-19**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。Triton kernel 的运行输出取自 Triton 3.9.0 的解释器（kernel 按 3.8.0 写，3.9.0 晚于本文日期）。

Llama 3 8B 的一层 decoder 里，attention 在模型代码里只有一行：

```python title="vllm/model_executor/models/llama.py：LlamaAttention.forward（v0.35.0，节选）"
qkv, _ = self.qkv_proj(hidden_states)
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
q, k = self.rotary_emb(positions, q, k)
attn_output = self.attn(q, k, v)
output, _ = self.o_proj(attn_output)
```

`self.attn` 是 vLLM 的 `Attention` 层。它接到的 `q`、`k`、`v` 只有**本步新 token** 的那几行：decode 时每个请求 1 行。可是 attention 要用到这个请求**全部历史 token** 的 K、V。历史的 K、V 放在一块跨步存在的显存里，叫 [KV cache](# "tip: 把每个历史 token 在每一层算出的 K、V 存下来的缓存；下一步直接读，不用把历史重算一遍。本文第二章讲它为什么存在。")。所以这一行调用背后有两个动作：先把本步的 K、V 写进 KV cache，再读出全部历史来算。

vLLM 把「写 KV、读 KV、算 attention」这一组实现叫 **attention 后端**（backend）。v0.35.0 的 `vllm/v1/attention/backends/` 目录下有 32 个 Python 文件，`mla/` 子目录下还有 24 个，登记表 `AttentionBackendEnum` 里有 54 个名字；启动时为每个 attention 层选定一个后端，之后整个进程都用它。用 `--attention-backend FLASHINFER` 把 H100 上默认的 `FLASH_ATTN` 换掉时，换掉的不只是那个算 attention 的 kernel，还有每步给它准备参数的代码、它能接受的 KV cache 块大小和数据类型、它对 CUDA Graph 的支持程度。本文的核心问题是：

> **为什么换 attention 实现要整个后端一起换？[^q0] 一个后端要交出哪几样东西，各在什么时候被调用？[^q1]**

> **attention 的 kernel 读的是一块别人替它写好的显存。显存怎么排、谁来写、每步告诉 kernel 去哪里读，这三件事必须和 kernel 对得上，所以它们和 kernel 一起构成一个后端，要换只能一起换。**

读完本文，应该能自己给 vLLM 写一个 attention 后端，并说得出现有的 FlashAttention、FlashInfer、Triton、CPU、ROCm、FlexAttention 和 MLA 几类后端各是怎么做的、什么时候选哪种。

## 一、总览

本文按**一类算子从算什么到接进引擎**的顺序组织，和本系列其他几篇讲具体算子的文章用同一个骨架：第二章用几个数手算一步 attention，讲清 KV cache 和分页；第三章用 PyTorch 在 CPU 上写一个带分页 KV cache 的最小实现；第四章读 vLLM v0.35.0 里几个有代表性的后端，比较它们的 KV 布局、写入、读取和元数据；第五章讲各平台按什么顺序选后端、选不到时报什么错；第六章讲一个后端由哪几个类组成、每个方法什么时候被调、怎样登记；第七章讲测试。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：本篇主线：从一步 attention 的计算到一个接进 vLLM 的后端
flowchart TB
    subgraph GA["算什么、怎么写（第二、三章）"]
        direction TB
        C2["<b>一步 attention 与分页 KV cache（第二章）</b><br/>• 手算 2 个 head、3 个 token 的 decode<br/>• KV cache 为什么存在、为什么分页<br/>• block、block_table、slot_mapping"]
        C3["<b>最小实现（第三章）</b><br/>• 分配、按 slot_mapping 写、按 block_table 读<br/>• prefill、decode、混合 batch 与不分页的结果对照<br/>• Triton decode kernel：逐页查块表、online softmax"]
        C2 -- "把例子写成代码" --> C3
    end
    subgraph GB["现有实现与选择（第四、五章）"]
        direction TB
        C4["<b>现有后端各怎么做（第四章）</b><br/>• 统一的逻辑形状与 6 种物理布局<br/>• FlashAttention、FlashInfer、Triton、CPU、ROCm、FlexAttention、MLA<br/>• FP8、NVFP4 KV cache：scale 从哪来、读取时谁反量化"]
        C5["<b>什么时候选哪种（第五章）</b><br/>• 各平台的优先级表与能力检查<br/>• 手动指定与报错文本<br/>• 优先级为什么这么排"]
        C4 -- "这么多个，启动时怎么挑" --> C5
    end
    subgraph GC["接进引擎与验收（第六、七章）"]
        direction TB
        C6["<b>一个后端的三个类（第六章）</b><br/>• AttentionBackend、MetadataBuilder、AttentionImpl<br/>• 登记、Attention 层、每步的调用顺序、CUDA Graph<br/>• 滑动窗口与 prefix caching 时后端看到的输入"]
        C7["<b>测试（第七章）</b><br/>• 和参考实现比、容忍度<br/>• 选择逻辑与写入 kernel 的测试"]
        C6 -- "写完怎么验" --> C7
    end
    C3 -- "真实后端在同样三步上各有取舍" --> C4
    C5 -- "自己写一个要实现什么" --> C6
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    classDef c fill:#e8f5e9,stroke:#2e7d32
    class C2,C3 a
    class C4,C5 b
    class C6,C7 c
```

**说明**：

- **算什么 ① 一步 attention 与分页 KV cache**：手算一个 decode 步，再讲 KV cache 的四个名词（[第二章](#二一步-attention-算什么与分页-kv-cache)）。
- **算什么 ② 最小实现**：同一个例子写成 100 行 PyTorch，和不分页的结果对照；再写一个在 kernel 里按 `block_table` 逐页读 K、V 的 Triton decode kernel，和 PyTorch 版对拍（[第三章](#三自己实现一个带分页-kv-cache-的-attention)）。
- **现有实现 ① 各后端怎么做**：v0.35.0 统一了 KV cache 的逻辑形状，各后端在布局、写入函数、读取 kernel、元数据上各有不同；KV cache 是 FP8 或 NVFP4 时，各后端读取时的做法也不同（[第四章](#四现有后端各是怎么做的)）。
- **现有实现 ② 怎么选**：平台给优先级表，后端自己检查配置，全部检查完取排位最靠前的；表的顺序有哪些写明了原因（[第五章](#五什么时候选哪种后端)）。
- **接进引擎 ① 三个类**：每个要实现的方法什么时候被调、收到什么、返回什么；模型里有滑动窗口层、请求命中 prefix cache 时，元数据怎样变（[第六章](#六接进-vllm一个后端的三个类)）。
- **接进引擎 ② 测试**：v0.35.0 的测试文件怎样组织（[第七章](#七测试与验收)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一步 attention 与分页 KV cache | 公式与手算<br/>KV cache 为什么存在<br/>为什么分页<br/>block、block_size、block_table、slot_mapping<br/>每步的元数据 |
| 三 | 最小实现 | 分配<br/>算 slot_mapping 并写入<br/>读取并计算<br/>和不分页的实现对照<br/>和真实后端差在哪<br/>用 Triton 写 GPU 版 |
| 四 | 现有后端 | 统一的逻辑形状与物理布局<br/>`FLASH_ATTN`<br/>`FLASHINFER`<br/>`TRITON_ATTN`<br/>`CPU_ATTN`<br/>ROCm 的几种<br/>`FLEX_ATTENTION`<br/>MLA 类<br/>对比表<br/>FP8 与 NVFP4 KV cache |
| 五 | 什么时候选哪种 | 选择的输入<br/>CUDA 的优先级表<br/>能力检查<br/>报错文本<br/>手动指定<br/>ROCm、CPU、XPU<br/>判断表<br/>优先级的依据 |
| 六 | 接进 vLLM | `AttentionBackend`<br/>`AttentionMetadataBuilder`<br/>`AttentionImpl`<br/>登记<br/>`Attention` 层<br/>启动与每步的时间线<br/>CUDA Graph<br/>滑动窗口与 prefix caching |
| 七 | 测试与验收 | 正确性测试<br/>选择测试<br/>写入 kernel 的测试<br/>确认选中了谁 |
| 八 | 本文小结 |  |
| 九 | 自测 | 12 道题 |

表：本文的章节安排

版本：vLLM v0.35.0；练习代码在 PyTorch 2.2.2（CPU）上写成。贯穿全文的真实例子是 Llama 3 8B：32 层，每层 32 个 query head、8 个 KV head，每个 head 128 维，激活和 KV cache 都是 bf16。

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

**手算例子**：2 个 head，每个 head 2 维（$$\sqrt{d} = 1.4142$$），请求已有 token t0、t1，本步的新 token 是 t2，所以 $$L = 3$$。

| | q | K（t0、t1、t2） | V（t0、t1、t2） |
|---|---|---|---|
| head 0 | [1, 1] | [1, 0]、[0, 2]、[1, 1] | [1, 0]、[0, 1]、[3, 1] |
| head 1 | [2, 0] | [1, 1]、[0, 1]、[−1, 0] | [0, 1]、[1, 0]、[1, 1] |

表：手算例子的输入

| 步骤 | head 0 | head 1 |
|---|---|---|
| 点积 $$q \cdot k_t$$ | 1、2、2 | 2、0、−2 |
| 除以 1.4142 | 0.7071、1.4142、1.4142 | 1.4142、0、−1.4142 |
| 取 exp | 2.0281、4.1133、4.1133 | 4.1133、1、0.2431 |
| 求和 | 10.2546 | 5.3564 |
| 权重 p | 0.1978、0.4011、0.4011 | 0.7679、0.1867、0.0454 |
| 输出 $$\sum_t p_t v_t$$ | [1.4011, 0.8022] | [0.2321, 0.8133] |

表：手算例子的逐步结果

**说明**：

- head 0 输出的第一个数：0.1978 × 1 + 0.4011 × 0 + 0.4011 × 3 = 1.4011；第二个数：0.1978 × 0 + 0.4011 × 1 + 0.4011 × 1 = 0.8022；
- head 1 输出的第一个数：0.7679 × 0 + 0.1867 × 1 + 0.0454 × 1 = 0.2321；第二个数：0.7679 × 1 + 0.1867 × 0 + 0.0454 × 1 = 0.8133；
- 「求和」一行用的是没有舍入的 exp 值，所以 head 0 的 10.2546 比表里三个数直接相加小 0.0001；
- 两个 head 的 4 个数接起来，就是这个 token 在这一层的 attention 输出；
- 本步的 q 只有 1 行，K、V 却有 3 行。**q 用完就丢，K、V 下一步还要用**：下一个 token t3 来的时候，要和 t0、t1、t2、t3 四行 K 做点积。

[prefill](# "tip: 请求进来后的第一步：把整个 prompt 的所有 token 一次算完。之后每步只算一个新 token，叫 decode。") 时一个请求一次进来多个 token，q 有多行。第 i 行只能看到位置不超过自己的那些 token，这条限制叫[因果掩码](# "tip: causal mask：位置 i 的 token 只能对位置 0 到 i 的 token 做注意力，看不到后面的。实现上是把看不到的位置的分数设成负无穷，softmax 后权重为 0。")。例子里如果 t0、t1、t2 三个 token 一起 prefill，t1 那一行只对 t0、t1 算：head 0 上分数是 0.7071、1.4142，权重 0.3302、0.6698。

真实模型里 query head 和 KV head 的数目可以不同。Llama 3 8B 每层 32 个 query head、8 个 KV head，每 4 个 query head 共用一组 K、V，这叫 [GQA](# "tip: Grouped-Query Attention，分组查询注意力：几个 query head 共用一个 KV head，KV cache 按 KV head 数存，省显存。")。KV cache 的大小只和 KV head 数有关。

### 2. KV cache 为什么存在

一个 token 在某一层的 K、V，是这一层的输入向量过 `qkv_proj` 再过 RoPE 得到的。因果掩码保证了一件事：**一个 token 在每一层的输入只取决于它自己和它前面的 token**。后面再来多少 token，前面 token 的 K、V 都不变。所以算过一次就可以存下来。

不存的代价：每生成一个 token，都要把这个请求的全部历史 token 重新过一遍 32 层，才能得到它们的 K、V。已有 2048 个 token 时，生成第 2049 个要做 2049 个 token 的前向，而不是 1 个。

存的代价是显存。Llama 3 8B 一个 token 在一层里存 8 个 KV head 的 K 和 V，各 128 个 bf16：

- 一层：8 × (128 + 128) × 2 字节 = 4096 字节；
- 32 层：131072 字节，即 128 KiB；
- 一个 2048 token 的请求：256 MiB。

attention 的 kernel 因此面对的是一块**别的调用写好、自己只读**的显存，这是它和 RMSNorm、线性层最大的不同：RMSNorm 的输入输出都在这一次调用里；线性层多读一份加载时排好的权重（见[《低比特线性层》](/low-bit-linear-layer-operators.html)），之后不再变；attention 读的东西每一步都在变长。

### 3. 为什么分页

请求会生成多少 token 事先不知道。如果每个请求的 KV 要占一段连续显存，就得按最大长度预留：上限 8192 的请求只生成到 2100 个 token，预留的 6000 多个位置全部浪费，而且别的请求用不了。

vLLM 的做法和操作系统的分页内存一样：把 KV cache 切成固定大小的**块**（block），请求长到哪里就再要一块，块在显存里不必相邻，每个请求用一张表记下自己占了哪些块。一个请求最多浪费最后一块里没用完的位置。块由调度器一侧的 `BlockPool` 分配和回收，前缀相同的请求还可以共用块；这些管理逻辑见[《KV Cache：LLM Serving 的第一号内存问题》](/kv-cache-memory-core.html#三一个-kv-块的完整生命周期分配写入读取归还)，本文只讲 attention 后端这一侧：拿到块号之后怎么写、怎么读。

### 4. block、block_size、block_table、slot_mapping

| 名词 | 是什么 | 谁产生 | 谁用 |
|---|---|---|---|
| block（块） | KV cache 里固定大小的一段，能放 `block_size` 个 token 的 K、V | 启动时一次分配全部块 | 调度器按块分配，kernel 按块读 |
| `block_size` | 一块放几个 token。v0.35.0 的默认值是 64（`CacheConfig.DEFAULT_BLOCK_SIZE`），可以用 `--block-size` 改 | 配置 | 所有人 |
| `block_table` | 每个请求一行，按顺序记这个请求占的块号。第 i 列是位置 i × `block_size` 到 (i + 1) × `block_size` − 1 所在的块 | 调度器分配块，model runner 每步取出本步请求的那几行 | **读**：kernel 顺着它找到一个请求的全部历史 |
| slot | 一个 token 在 KV cache 里的位置。slot 号 = 块号 × `block_size` + 块内偏移 | | |
| `slot_mapping` | 本步每个新 token 一个 slot 号 | model runner 每步由 `block_table` 和 token 的位置算出 | **写**：把本步的 K、V 写到这些 slot |

表：分页 KV cache 的五个名词

**例子**：`block_size` = 4，KV cache 共 6 块。两个请求：

- 请求 A 的 prompt 有 6 个 token，调度器分给它块 3（放位置 0 到 3）和块 1（放位置 4 到 7）；
- 请求 B 的 prompt 有 3 个 token，分到块 4。

prefill 之后，两个请求各 decode 一步：A 的新 token 在位置 6，B 的在位置 3。

![两个请求的 block_table、slot 号与一个 decode 步写入的位置（block_size = 4）](/img/in-post/attention-backends-and-kv-cache-operators-paging.svg)

**说明**：

- A 的位置 6：6 // 4 = 1，查 `block_table` 的 A 行第 1 列，得块 1；块内偏移 6 % 4 = 2；slot = 1 × 4 + 2 = 6；
- B 的位置 3：第 0 列是块 4，偏移 3，slot = 4 × 4 + 3 = 19；
- 本步的 `slot_mapping` 是 [6, 19]，长度等于本步的 token 数；
- B 再 decode 一步时位置是 4，块 4 已满，调度器在这一步之前会再分给它一块（比如块 2），`block_table` 的 B 行变成 [4, 2]，新 token 的 slot 是 2 × 4 + 0 = 8；
- 块 0 不分配给任何请求：vLLM 的 `BlockPool` 把 0 号块留作空块（`null_block`），`block_table` 里没用到的格子填 0；
- 一层一块这样的 KV cache，各层用同一张 `block_table` 和同一份 `slot_mapping`：同一个 token 在每一层都写到同一个 slot 号。

**写用 `slot_mapping`，读用 `block_table`**。写的是本步的几个 token，按 token 给地址最直接；读的是一个请求的全部历史，按块给地址，kernel 才能一次搬一整块。

### 5. 每步的元数据

一个 batch 里各请求本步的 token 数不同（prefill 的有几百上千个，decode 的只有 1 个）。vLLM 不把它们补齐成矩形，而是让所有请求的 token 首尾相接排成一个张量，另外用几个小数组说明哪几行属于哪个请求。这些小数组加上上一节的两张表，合称这一步的**注意力元数据**（attention metadata）：

| 字段 | 形状 | 含义 | 例子里 decode 步的值 |
|---|---|---|---|
| `query_start_loc` | 请求数 + 1 | 前缀和：第 r 个请求本步的 token 占第 `[r]` 到 `[r+1]` − 1 行 | [0, 1, 2] |
| `seq_lens` | 请求数 | 每个请求算完本步后的总长度（历史加本步） | [7, 4] |
| `block_table` | 请求数 × 每请求最多块数 | 见上节 | [[3, 1, 0], [4, 0, 0]] |
| `slot_mapping` | 本步 token 数 | 见上节 | [6, 19] |
| `max_query_len`、`max_seq_len` | 标量 | 上面两个数组里的最大值，kernel 用来选分支和分配工作区 | 1、7 |

表：一步 attention 的公共元数据

这几个字段在 v0.35.0 里是 `CommonAttentionMetadata` 的成员（`vllm/v1/attention/backend.py`，其中块表的字段名是 `block_table_tensor`），由 model runner 每步填好，再交给各后端加工成自己的格式。第六章讲这个加工过程。

## 三、自己实现一个带分页 KV cache 的 attention

这一章先用 PyTorch 在 CPU 上把第二章的例子写成代码（第 1 到 5 节），验证的是算得对，不是跑得快；再用 Triton 写一个 GPU 上的 decode kernel（第 6 节），在 kernel 里按 `block_table` 直接读分页的 KV cache。PyTorch 的代码分四段：

1. 分配 KV cache；
2. 算 `slot_mapping`，按它写入本步的 K、V；
3. 按 `block_table` 读出每个请求的历史并计算；
4. 和不分页的实现对照。

### 1. 分配

K、V 各一块四维张量，形状是 `[块数, 每块 token 数, KV head 数, head 维数]`：

```python title="(a) 分配 KV cache"
def alloc_kv_cache(num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float32):
    """K、V 各一块：[num_blocks, block_size, num_kv_heads, head_dim]。"""
    shape = (num_blocks, block_size, num_kv_heads, head_dim)
    return torch.zeros(shape, dtype=dtype), torch.zeros(shape, dtype=dtype)
```

这块张量一次分配、整个进程不再变大小。前两维合起来就是 slot 号：`view(num_blocks * block_size, ...)` 之后，第 s 行就是 slot s。

### 2. 算 slot_mapping 并写入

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

**说明**：

- `positions` 是本步每个 token 在自己请求里的位置（第几个 token）。[用位置除以块大小查 `block_table`](#lab-lookup) 得到块号，[再乘回去加上偏移](#lab-slot)得到 slot；
- 写入时把 cache 的[前两维合成一维](#lab-flat)，[按 slot 号散写](#lab-scatter)。这是一次原地写：函数没有返回值，结果留在 `key_cache`、`value_cache` 里，下一步还在；
- [`slot_mapping` 里的负数跳过](#lab-valid)。`key`、`value` 的行数可以比 `slot_mapping` 长：vLLM 为了 CUDA Graph 会把 batch 补齐到固定的几档大小，补出来的行没有 slot。真实的写入 kernel 也是这个约定，第四章会看到。

### 3. 读取并计算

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

**说明**：

- [`cache[block_ids[:num_used]]`](#lab-pages) 按块号取出若干整块，接起来再截到 `seq_len`。例子里 A 的 `block_ids` 是 [3, 1]，取出来的顺序是块 3、块 1，也就是位置 0 到 7，截到 7 个；
- [`context_len`](#lab-ctx) 是本步之前已有的 token 数。本步第 i 个 token 的位置是 `context_len + i`，[它只能看到位置不超过自己的 K、V](#lab-mask)。decode 时本步只有 1 个 token，它的位置是最后一个，掩码不起作用；prefill 时掩码是一个下三角；
- 因为 `write_kv` 先执行，本步 token 自己的 K、V 已经在 cache 里，`gather_history` 读出来的历史包含它们。**先写后读**这个顺序是算对的前提；
- [GQA](#lab-gqa) 在这里用最直白的办法实现：把每个 KV head 复制 `group` 份。真实 kernel 不复制，而是让几个 query head 读同一段 K、V。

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

驱动代码扮演调度器和 model runner：维护 `block_table`，每步算出元数据，先写后读，再和对照比。它跑四步，沿用第二章的例子（4 个 query head、2 个 KV head、每个 head 8 维，KV cache 8 块、每块 4 个 token）：

```python title="驱动：四步（prefill、补齐的 decode、要新块的 decode、混合 batch）"
block_table[0, :2] = torch.tensor([3, 1])  # 请求 A：6 个 token，要 2 块
block_table[1, :1] = torch.tensor([4])     # 请求 B：3 个 token，要 1 块
step("prefill A、B", reqs=[0, 1], query_lens=[6, 3])
step("decode  A、B（补齐到 4 行）", reqs=[0, 1], query_lens=[1, 1], pad_to=4)
block_table[1, 1] = 2                      # B 的第 5 个 token 要新块
step("decode  A、B", reqs=[0, 1], query_lens=[1, 1])
block_table[0, 2] = 7                      # A 的第 9 个 token 要新块
block_table[2, :2] = torch.tensor([5, 6])  # 新请求 C：5 个 token
step("混合：A、B decode + C prefill", reqs=[0, 1, 2], query_lens=[1, 1, 5])
```

`step` 里按顺序做这几件事：

1. 由各请求已算过的 token 数拼出 `positions`、`query_start_loc`、`seq_lens`，调 `compute_slot_mapping`；
2. 生成随机的 q、k、v（`pad_to` 不为空时在后面补全零行）；
3. `write_kv`，再 `paged_attention`；
4. 把本步的 k、v 接到对照用的连续历史后面，调 `reference_attention`；
5. 打印 `slot_mapping` 和两个结果的最大绝对误差，并断言误差小于 1e-5。

四步的 `slot_mapping` 可以先用手算核对：

| 步 | 各请求本步的位置 | `slot_mapping` |
|---|---|---|
| prefill A、B | A：0 到 5；B：0 到 2 | [12, 13, 14, 15, 4, 5, 16, 17, 18] |
| decode A、B | A：6；B：3 | [6, 19] |
| decode A、B | A：7；B：4（新块 2） | [7, 8] |
| 混合 | A：8（新块 7）；B：5；C：0 到 4（块 5、6） | [28, 9, 20, 21, 22, 23, 24] |

表：四步里 slot_mapping 的手算值

```text title="paged_attention.py 在 PyTorch 2.2.2 CPU 上的输出"
== 手算例子 ==
head 0: 分数 [0.7071, 1.4142, 1.4142]  权重 [0.1978, 0.4011, 0.4011]  输出 [1.4011, 0.8022]
head 1: 分数 [1.4142, 0.0, -1.4142]  权重 [0.7679, 0.1867, 0.0454]  输出 [0.2321, 0.8133]
== 分页 attention 对照 ==
prefill A、B: slot_mapping=[12, 13, 14, 15, 4, 5, 16, 17, 18] seq_lens=[6, 3] 最大误差=4.77e-07
decode  A、B（补齐到 4 行）: slot_mapping=[6, 19] seq_lens=[7, 4] 最大误差=1.79e-07
decode  A、B: slot_mapping=[7, 8] seq_lens=[8, 5] 最大误差=2.98e-07
混合：A、B decode + C prefill: slot_mapping=[28, 9, 20, 21, 22, 23, 24] seq_lens=[9, 6, 5] 最大误差=2.38e-07
```

**说明**：

- 手算例子的两行和第二章第 1 节的表一致：分数、权重、输出都对到小数点后 4 位；
- 四步的 `slot_mapping` 和上表的手算值逐个相同，`seq_lens` 是各请求算完这一步后的总长度；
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
| 读取 | 每个请求一个 Python 循环，先把历史拷成连续的一份再算 | 一个 kernel 处理整个 batch，直接按 `block_table` 在分页显存上读，不拷贝；分块读、边读边更新 softmax |
| 写入 | PyTorch 的索引赋值 | 专门的 kernel，一个 token 一个线程块；可以顺手做量化 |
| 显存 | K、V 两个 float32 张量 | 整个模型所有层共用一块大缓冲区，K、V 的排法因后端而异；bf16、FP8 或更低比特 |
| 元数据 | 四个数组原样使用 | 各后端加工成 kernel 要的格式，有的还要提前做一次规划 |
| 运行环境 | 每步重新分配输出 | 输出预分配，整个前向可以被 CUDA Graph 录下来重放 |

表：最小实现与真实后端的差别

读取 kernel 的内层循环（分块、online softmax）在[《Attention Kernel——FlashAttention 与 PagedAttention》](/attention-kernels-flashattention-and-pagedattention.html#三flashattention分块--online-softmax--不物化-s)里讲过，本文不重复。表里第一行的「直接按 `block_table` 在分页显存上读」是这一类算子独有的一层，下一节用 Triton 写出来。

### 6. 用 Triton 写 GPU 版：按 block_table 逐页读的 decode kernel

第 3 节的 `paged_attention` 读历史时先用 `gather_history` 把一个请求的几块拷成一份连续的 K、V，再交给 `attend`。GPU 上的读取 kernel 不做这次拷贝：它在 kernel 里自己查 `block_table`，一块一块地直接读分页的显存。这一节写一个五十多行的 [Triton](# "tip: OpenAI 的 GPU kernel 语言：用 Python 语法写按块处理的 kernel，由编译器生成 PTX。NVIDIA、AMD、Intel 的 GPU 上都能编译。") kernel，只做 decode（每个请求本步 1 个 query token），只抓这一类算子在 GPU 上真正多出来的那一层：**按 `block_table` 间接寻址**。分块和 online softmax 是 FlashAttention 的通用技巧，推导见[《Attention Kernel——FlashAttention 与 PagedAttention》的「每个 tile 做什么」](/attention-kernels-flashattention-and-pagedattention.html#2-每个-tile-做什么)，本节只用它的结论。

**online softmax 在这里维护的三个量**。kernel 一页一页地看分数，看不到全部分数之前没法算 softmax 的分母，所以边读边维护：

- `m`：目前见过的最大分数，初值 −∞；
- `l`：目前见过的每个分数减 `m` 再取 exp 的和，初值 0；
- `acc`：同样的权重乘 V 的和，长度 `HEAD_DIM`，初值 0，没有除以分母。

每读一页，先求新的最大值 `m_new`，旧的 `l`、`acc` 乘 `exp(m − m_new)` 换到新的基准上，再加上这一页的贡献；全部读完后输出 `acc / l`。结果和先拼成连续历史再做 softmax 相同。

**一个 program 负责（请求，query head）**。grid 是 `(请求数, query head 数)`。Llama 3 8B 一个 decode batch 有 64 个请求时是 64 × 32 = 2048 个 program。program 读的是哪个 KV head、哪几块：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：decode kernel 里一个 program（请求 r，query head h）读分页 KV cache 的过程
flowchart TB
    subgraph META["每步的元数据（第二章第 5 节）"]
        direction LR
        SL["<b>seq_lens#91;r#93;</b><br/>• 要读几个 token<br/>• 页数 = cdiv(seq_len, BLOCK_SIZE)"]
        BT["<b>block_table#91;r, j#93;</b><br/>• 逻辑页 j 在哪个物理块"]
    end
    subgraph KV["KV cache 视图 key_cache、value_cache"]
        direction LR
        KC["<b>#91;B, N, H, D#93;，按步长寻址</b><br/>• 块 blk、页内第 n 个、KV head kvh<br/>• blk × stride_kb + n × stride_kn + kvh × stride_kh + d"]
    end
    subgraph PROG["program (r, h) 的寄存器"]
        direction TB
        Q["<b>q</b><br/>• 第 r 行、第 h 个 head，HEAD_DIM 个数<br/>• kvh = h // GROUP"]
        L["<b>第 j 页</b><br/>• 读 BLOCK_SIZE × HEAD_DIM 个 K、V<br/>• 超出 seq_len 的位置分数设为 −∞"]
        U["<b>online softmax</b><br/>• 更新 m、l、acc"]
        O["<b>输出</b><br/>• acc / l，seq_len 为 0 时写 0"]
        Q --> L --> U
        U -- "还有下一页" --> L
        U -- "读完" --> O
    end
    SL -- "循环次数" --> L
    BT -- "物理块号 blk" --> L
    KC -- "一页的 K、V" --> L
```

**说明**：

- 地址只有两层间接：先用 `(r, j)` 查 `block_table` 得到物理块号 `blk`，再用 `blk` 和三个步长算出这一页 `BLOCK_SIZE` 个 token 的 K、V 地址。块号查一次就能读一整页（[《Attention Kernel》的「block table 间接寻址」](/attention-kernels-flashattention-and-pagedattention.html#1-block-table-间接寻址)）；
- [GQA](#lab-gqa) 不复制 K、V：query head `h` 读第 `h // GROUP` 个 KV head，`GROUP` = query head 数 ÷ KV head 数；
- 第二章例子里请求 A 的 `block_table` 行是 [3, 1, 0]，`seq_len` 是 7，`block_size` 是 4。program 读 2 页：第 0 页在块 3，4 个 token 都有效；第 1 页在块 1，页内第 0 到 2 个有效，第 3 个（位置 7）还没写入，分数设成 −∞。块表第 2 列的 0 不会被读到。

用第 3 节的配置（2 个 KV head、head 维 8、`block_size` 4，`LBNHC` 布局）把请求 A、query head 3 的地址算出来。按第四章第 1 节的拆法，`key_cache` 的步长是 (128, 32, 16, 1)，`value_cache` 的步长相同、起点多 8 个元素（一个格子里 K 占前 8 个、V 占后 8 个）：

| 页 j | `block_table[A, j]` | 页内 n | 位置 | 有效 | K 的起始下标 $$\text{blk} \times 128 + n \times 32 + 1 \times 16$$ |
|---:|---:|---:|---:|---|---:|
| 0 | 3 | 0 | 0 | 是 | 400 |
| ^^ | ^^ | 1 | 1 | 是 | 432 |
| ^^ | ^^ | 2 | 2 | 是 | 464 |
| ^^ | ^^ | 3 | 3 | 是 | 496 |
| 1 | 1 | 0 | 4 | 是 | 144 |
| ^^ | ^^ | 1 | 5 | 是 | 176 |
| ^^ | ^^ | 2 | 6 | 是 | 208 |
| ^^ | ^^ | 3 | 7 | 否，掩掉 | 240 |

表：请求 A（seq_len 7）、query head 3（读 KV head 1）在 LBNHC 布局下读到的 K 地址

**说明**：

- query head 3 在 `GROUP` = 2 时读 KV head $$3 \div 2 = 1$$（整除），所以每个地址多 $$1 \times 16$$；
- 同一页的 4 个 token 相差 32 个元素（`stride_kn`，即 H × C = 2 × 16），两页之间按块号跳：块 3 从 384 开始，块 1 从 128 开始；
- 换成 `LBHNC` 布局，三个步长变成 (128, 16, 64, 1)，kernel 代码不用改，只是传进来的步长不同。

完整代码：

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


def paged_decode_triton(query, key_cache, value_cache, block_table, seq_lens, scale):
    """query: [R, Hq, D]（每个请求 1 行）；key_cache、value_cache: [B, N, Hkv, D] 的视图；
    block_table: [R, 每请求最多页数] int32；seq_lens: [R] int32。"""
    R, Hq, D = query.shape
    _, N, Hkv, _ = key_cache.shape
    # !ref pd-assert +1
    assert Hq % Hkv == 0 and key_cache.stride(3) == 1 and value_cache.stride(3) == 1
    assert query.stride(2) == 1 and D == triton.next_power_of_2(D) and N == triton.next_power_of_2(N)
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
- **查块表**：[`blk`](#pd-bt) 对应 CPU 参考里 [`cache[block_ids[:num_used]]`](#lab-pages) 的下标。转成 int64 再乘步长：Llama 3 8B 上 `stride_kb` 是 131072 个元素（第四章第 2 节），块号到 16384 时乘积就是 $$2^{31}$$，超出 int32；
- **指针与步长**：[读 K、V](#pd-kv) 的地址是 `blk × stride_kb + n × stride_kn + kvh × stride_kh + d`，三个步长都由[启动函数](#pd-grid)从视图的 `stride()` 读出，所以 `LBNHC`、`LBHNC` 两种布局、K 和 V 拼在一个格子里还是分开存，kernel 都能读。最后一维必须连续，这是[断言](#pd-assert)里检查的；
- **掩码管什么**：[`valid`](#pd-valid) 盖住最后一页里位置不小于 `seq_len` 的 token，对应 CPU 参考里 `gather_history` 末尾的 `[:seq_len]`。被盖住的行读成 0，分数设成 −∞，`exp` 之后权重是 0；那些槽位里可能是别的请求留下的旧数据，不能读进来；
- **算分数与 online softmax**：[分数](#pd-score)是 `q` 和这一页每个 K 的点积乘 `scale`。decode 只有 1 行 query，用逐元素乘加 `tl.sum` 就够了，不需要 `tl.dot`；[更新](#pd-online)这五行就是上面的递推；三个量的[初值](#pd-init)是 −∞、0、0。第一页里总有一个有效的 token，`m_new` 一定是有限数，`exp(m − m_new)` 是 0 而不是 NaN；
- **`seq_len` 为 0 的请求**：CUDA Graph 补齐出来的请求 `seq_lens` 是 0（第六章[「CUDA Graph 对后端的约束」](#8-cuda-graph-对后端的约束)）。这时循环一次都不跑，`l` 是 0、`acc` 是 0，[输出](#pd-out)前把分母换成 1，写出的是 0，不是 0 ÷ 0 的 NaN；
- **累加精度**：K、V、q 读进来就转成 fp32，`m`、`l`、`acc` 都是 fp32，最后转回输出的类型。

对拍时把整块 KV cache 填满随机数：没用到的槽位、块 0 里也有值，掩码或步长错了结果就会错。两组配置分别用 `LBNHC` 和 `LBHNC`，都按第四章第 1 节的 `transpose(1, 2).split(D, dim=-1)` 拆出视图：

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

- [参考](#pd-ref)是第 3 节的 `paged_attention`：`query_start_loc` 取 `[0, 1, …, R]`，每个请求 1 行；它先 gather 再算，和 kernel 走的是两条路；
- 覆盖的边界：`seq_lens` 里 7、9、13、17、30 都不是块长的整数倍，4、8 正好整块，1 只有一个 token；两组各有一个 `seq_len` = 0 的补齐请求，另外检查它的输出全为 0；GQA 每组 2 个和 4 个各一次；
- 两组布局下 `key_cache` 的步长分别是 (128, 32, 16, 1) 和 (512, 32, 256, 1)，都不连续。[先搬整块缓冲区再拆视图](#pd-dev)：直接对拆好的视图调 `.to("cuda")` 会得到一份连续的拷贝，kernel 就测不到真实的步长了。

**和 vLLM 的 Triton 读取 kernel 还差什么**。`TRITON_ATTN` 的读取 kernel 是 `kernel_unified_attention`（第四章第 4 节），它在分页寻址之外还做了这些：

| 方面 | 本节的 kernel | `kernel_unified_attention` | 位置（`vllm/v1/attention/ops/triton_unified_attention.py`） |
|---|---|---|---|
| program 的分工 | 一个（请求，query head），同一个 KV head 的 K、V 被 `GROUP` 个 program 各读一遍 | 一个（若干 query token，KV head）：同一组的全部 query head 排成 `BLOCK_M` 行，一页 K、V 读一次给整组用 | `443–444`、`479–482` |
| 算分数 | 逐元素乘再 `tl.sum` | `tl.dot(Q, K)`，`BLOCK_M` 行一起算，用得上 Tensor Core | `687–689`、`729`、`739` |
| 块长与循环步长 | 一次读一整页，`BLOCK_SIZE` 要是 2 的幂 | 每次读 `TILE_SIZE` 个 token，每个 token 各查一次块表，循环步长和块长分开 | `571–573` |
| 一个请求很长、batch 很小时 | 一个 program 从头读到尾 | 请求数低于 `seq_threshold_3D` 时把一个请求的 KV 切成几段并行算（3D grid），再由 `reduce_segments` 合并 | `445`、`460–465`、`840`；判断在 `1282–1298` |
| prefill 与混合 batch | 只做 decode | 同一个 kernel 处理每个请求多个 query token，带因果掩码 | `443`、`479` |
| 量化的 KV cache | 只支持 fp16 / bf16 / fp32 | FP8 KV cache 的 scale、按 token 按 head 的 scale | `645–654`、`687` |
| 其他特性 | 无 | 滑动窗口、softcap、sink、ALiBi | 参数在 `316`、`333–334`；分支在 `691`、`711` |

表：本节的最小 kernel 与 vLLM v0.35.0 的 kernel_unified_attention 的差别

第一行是 GQA 在 kernel 层真正省下的东西：同一个 KV head 的 K、V 只从显存读一次（[《Attention Kernel》的「GQA 在 kernel 层的含义」](/attention-kernels-flashattention-and-pagedattention.html#3-gqa-在-kernel-层的含义)）。decode 时读 K、V 是主要开销（[《Attention Kernel》的「decode：Q 只有一行，每 token 读全部 KV」](/attention-kernels-flashattention-and-pagedattention.html#2-decodeq-只有一行每-token-读全部-kv)），本节的分工在 Llama 3 8B 上让每个 KV head 的 K、V 被 4 个 program 各读一遍。下一章看真实后端在布局、写入、元数据上的其他取舍。

## 四、现有后端各是怎么做的

### 1. v0.35.0 的统一约定：一个逻辑形状加一种物理布局

最小实现里 K、V 是两个张量。vLLM v0.35.0 的做法不同：**整个模型所有层的 KV cache 是一块一维的字节缓冲区**，每一层拿到的是这块缓冲区上的一个四维视图。视图的**逻辑形状**对所有后端都一样，四个维度依次是：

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

**一个模型只有一种物理布局**。各 worker 把自己用到的后端能接受的布局报给 `EngineCore`，`resolve_kv_cache_layout`（`vllm/v1/attention/backends/utils.py`）取交集后选一个，日志里打一行 `Using LBNHC KV cache layout.`（名字随结果变）。交集为空时启动失败。可以用环境变量 `VLLM_KV_CACHE_LAYOUT` 指定，指定的布局不在交集里同样启动失败。

一个后端在 KV cache 的形状上有三个发言的地方，都是 `AttentionBackend` 的类方法：

| 方法 | 回答什么 | 默认 |
|---|---|---|
| `customize_spec(spec)` | H、C 两维要不要改。比如把 K、V 拆成两个 head 槽，或者在 C 里多留几个字节放量化的 scale | 原样返回：H = KV head 数，C = K 接 V |
| `supported_kv_cache_layouts()` | kernel 能读哪几种物理布局，最想要的排前面 | `None`：都能读，不表态 |
| `get_supported_kernel_block_sizes()` | kernel 一块能放几个 token：一个列表，元素是整数或 `MultipleOf(n)` | `[MultipleOf(1)]` |

表：后端在 KV cache 形状上的三个方法

同一个逻辑视图在两种布局下的差别，用一个小例子看（2 块、2 个 KV head、每块 4 个 token、head 维 2，缓冲区里每个元素的值就是它自己的下标）：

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

**说明**：

- 手算 `LBNHC`：物理顺序 B、N、H、C，步长从内到外是 C = 1、H = 4、N = 8、B = 32。块 1、token 2、head 1 的格子从 32 + 16 + 4 = 52 开始：K 在 [52, 53]，V 在 [54, 55]；同一个 token 的两个 head 相差 4 个元素；
- 手算 `LBHNC`：步长是 C = 1、N = 4、H = 16、B = 32。同一个格子从 32 + 16 + 8 = 56 开始；两个 head 相差 16 个元素；
- [`transpose(1, 2).split(D, dim=-1)`](#demo-split) 这一行在两种布局下都能用，得到的 `key_cache`、`value_cache` 逻辑形状都是 `[B, N, H, D]`，只是步长不同。v0.35.0 的 `FLASH_ATTN`、`TRITON_ATTN`、`FLASHINFER`、`FLEX_ATTENTION` 都是这样把 K、V 拆出来的，所以它们的写入 kernel 必须按步长寻址，不能假设数据连续；
- [`view(B, H, 2 * N, D)`](#demo-cpu) 要求一个（块，head）的 N × C 个元素在显存里连续，只有 head 排在 token 外面的布局才满足。`LBNHC` 下这一行会抛 `RuntimeError`。`CPU_ATTN` 用的正是这种拆法，所以它声明只接受 `LBHNC`。

### 2. `FLASH_ATTN`：K、V 拼在最后一维，按 `block_table` 读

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

**读取**：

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

**元数据**：`FlashAttentionMetadata` 除了公共的那几个字段，多一个 [`scheduler_metadata`](#fla-sched)。FlashAttention 第 3、4 版在算之前要决定「每个请求的 KV 切成几段并行算」，这个决定可以提前在 `build` 里做好（`get_scheduler_metadata`），结果是一个 GPU 上的小张量，kernel 启动时直接读，省掉每层重新规划一次。

**特性**（都来自 `FlashAttentionBackend` 的类方法）：

- KV cache 数据类型：`auto`、`float16`、`bfloat16`、`fp8`、`fp8_e4m3`；
- head 维数：8 的倍数且不超过 256，第 4 版可用时放宽到 512；
- 块大小：16 的倍数；
- 支持滑动窗口、非因果、encoder 和 cross attention；
- compute capability 不低于 8.0。

### 3. `FLASHINFER`：先把 batch 分成 decode 和 prefill 两段，各用一套 kernel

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

Blackwell 上它要求块内 head 在外（`LBHNC` 或 `BLHNC`）；其他 GPU 上接受默认顺序里除 `LHBNC` 以外的五种，排第一的仍是 `LBNHC`。`--kv-cache-dtype nvfp4` 时 `customize_spec` 把 H 改成 2 × KV head 数：前一半槽放 K，后一半放 V。

**写入**：和 `FLASH_ATTN` 是同一个 kernel，`torch.ops._C_cache_ops.reshape_and_cache_flash`，拆 K、V 的那一行也相同。

**读取**：[FlashInfer](# "tip: 面向 LLM 推理的 kernel 库，提供 attention、采样等 kernel。vLLM v0.35.0 的 requirements/cuda.txt 钉的是 flashinfer-python==0.7.6.post1。") 的 kernel 分 prefill 和 decode 两类，各自要先 `plan` 再 `run`。所以这个后端的元数据比 `FLASH_ATTN` 复杂得多：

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

- builder 把类属性 `reorder_batch_threshold` 设成 1，要求 model runner 把 batch 排成「decode 请求在前、prefill 请求在后」，于是[四个计数](#fi-split)就能把一个 batch 切成两段；
- [`prefill`](#fi-prefill) 和 [`decode`](#fi-decode) 各有两种可能：FlashInfer 原生的 wrapper（`BatchPrefillWithPagedKVCacheWrapper`、`BatchDecodeWithPagedKVCacheWrapper`），或者 Blackwell 上的 TRTLLM 接口（`trtllm_batch_context_with_kv_cache`、`trtllm_batch_decode_with_kv_cache`）；
- 原生 wrapper 不认 `block_table` 这种矩形表，要的是压缩行格式：`paged_kv_indptr`（每个请求的块号从第几个开始）、`paged_kv_indices`（所有请求的块号接在一起）、`paged_kv_last_page_len`（每个请求最后一块用了几个 token）。builder 每步在 `_compute_flashinfer_kv_metadata` 里从 `block_table` 和 `seq_lens` 转出这三个数组，再调 wrapper 的 `plan`；
- 例子里 decode 步的 `block_table` 是 [[3, 1, 0], [4, 0, 0]]、`seq_lens` 是 [7, 4]，转出来是 `paged_kv_indptr` = [0, 2, 3]、`paged_kv_indices` = [3, 1, 4]、`paged_kv_last_page_len` = [3, 4]。

**特性**：

- KV cache 数据类型比 `FLASH_ATTN` 多 `fp8_e5m2`、`nvfp4`、`nvfp4_4over6`；
- head 维数只有 64、128、256、512 四种；
- 块大小是 16、32、64 三个固定值，Blackwell 上满足条件时再加 128 到 1024；
- compute capability 在 8.0 到 12.1 之间。

### 4. `TRITON_ATTN`：读写都用 Triton 写，不依赖任何 C++ 扩展

**形状与布局**：K、V 拼在最后一维，不声明布局，和 `FLASH_ATTN` 相同。区别在量化：`--kv-cache-dtype` 是 `int8_per_token_head`、`fp8_per_token_head`、`int4_per_token_head` 时，每个（token，head）有自己的 scale，`customize_spec` 把 C 加大，在 K、V 的数据后面各留一个 fp32 的位置放它。

**写入**：`triton_reshape_and_cache_flash`（`vllm/v1/attention/ops/triton_reshape_and_cache_flash.py`），和 CUDA 版做同一件事，用 Triton 写成。

**读取**：`unified_attention`（`vllm/v1/attention/ops/triton_unified_attention.py`），调用形式和 `flash_attn_varlen_func` 几乎一样：`k`、`v` 是整个 KV cache 的视图，另给 `cu_seqlens_q`、`seqused_k`、`block_table`。prefill 和 decode 同一个 kernel。它和第三章第 6 节的最小 kernel 差在哪，见那一节末尾的表。它的结构见[《Attention Kernel——FlashAttention 与 PagedAttention》](/attention-kernels-flashattention-and-pagedattention.html#八triton-版-flashattention-与-cuda-版的结构对照)。

**元数据**：公共字段之外多几个预分配的工作区（`softmax_segm_output`、`softmax_segm_max`、`softmax_segm_expsum`）和一个阈值 `seq_threshold_3D`：batch 里的请求数低于这个阈值时，kernel 把一个请求的 KV 切成几段并行算，各段的中间结果先写进这几个工作区，再合并。

**特性**：

- 激活的数据类型多一个 `float32`；
- KV cache 数据类型最多：`auto`、`float16`、`bfloat16`、`fp8`、`fp8_e4m3`、`fp8_e5m2`，加三种按 token 按 head 量化的类型；
- head 维数不小于 32；块大小是 16 的倍数；
- 不限 compute capability，NVIDIA、AMD、Intel GPU 上都能选到。CUDA 的优先级表里它排在 FlashAttention 和 FlashInfer 后面，前两个都不能用时轮到它。

### 5. `CPU_ATTN`：每个 head 里 K 一段、V 一段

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

前三行就是上一节小例子里的「CPU 拆法」：一个（块，head）的区域里，前一半放这一块所有 token 的 K，后一半放所有 token 的 V。`FLASH_ATTN` 则是每个 token 的 K、V 挨在一起。**同样的逻辑形状、同样的字节数，里面的排法不同**；写入和读取都在这个后端内部，两边用同一种看法，所以没有问题。

**写入与读取**：`ops.cpu_attn_reshape_and_cache` 和 `ops.cpu_attention_with_kv_cache`，C++ 实现在 `csrc/cpu/cpu_attn.cpp`。它们多一个参数 `isa`，表示用哪套指令集的实现。builder 构造时由 `_get_attn_isa` 定下来：x86 上有 AMX 且激活是 bf16、块大小是 32 的倍数时用 `amx`；ARM 上用 `neon`；RISC-V、s390x、POWER 各有 `rvv`、`vxe`、`vsx`；其余用通用的 `vec` 或 `vec16`。

**元数据**：公共字段加一个 `scheduler_metadata`，由 `ops.cpu_attn_get_scheduler_metadata` 算出，和 FlashAttention 的同名字段一样，是提前算好、原样交给 kernel 的调度信息。

**特性**：

- 块大小是 32 的倍数；
- head 维数是固定的 11 种（32 到 512）；
- KV cache 可以是 FP8，但要求 CPU 支持 AVX-512 或 AMX；
- builder 没有改 `_cudagraph_support`，取基类的默认值 `NEVER`。

### 6. ROCm 的几种：`ROCM_ATTN` 把 K、V 拆成两个平面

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
- 这是 vLLM 最早的 PagedAttention kernel 用的布局，kernel 的写法见[《Attention Kernel——FlashAttention 与 PagedAttention》](/attention-kernels-flashattention-and-pagedattention.html#六pagedattention分页-kv-cache-的-kernel-侧)。

**写入**：块大小是 16 或 32、且显存是这种原生布局时，用 `ops.reshape_and_cache`（`csrc/cache_kernels.cu` 里的 `reshape_and_cache`，不带 `_flash` 的那个）；其他情况用 Triton 版的写入函数。

**读取**：`chunked_prefill_paged_decode`（`vllm/v1/attention/ops/chunked_prefill_paged_decode.py`）。和 `FLASH_ATTN` 不同，它 prefill、decode 分两个 kernel：本步有多 token 的请求时先跑一个 Triton 的 prefill kernel（`context_attention_fwd`，带 `skip_decode=True`，跳过只有 1 个 token 的请求），再跑 decode kernel。decode kernel 有原生的 HIP 版（`ops.paged_attention_rocm`）和 Triton 版（`kernel_paged_attention_2d`）两个，`use_rocm_custom_paged_attention` 按 head 维数、块大小等条件决定用哪个。

另外两个常见的 ROCm 后端：

- `ROCM_AITER_FA`（类名 `AiterFlashAttentionBackend`）：调 AMD 的 [AITER](# "tip: AMD 的 AI Tensor Engine for ROCm：AMD 为自家 GPU 写的一组推理 kernel。") 库。prefill 用 `flash_attn_varlen_func`，decode 用 paged attention。块大小只能是 16 或 32，head 维数只能是 64、128、256；
- `ROCM_AITER_UNIFIED_ATTN`：调 AITER 里 Triton 写的 `unified_attention`，K、V 仍拼在最后一维，接受 `LBHNC` 和 `LHBNC`。

### 7. `FLEX_ATTENTION`：把整个 KV cache 当成一条长序列，用掩码表达分页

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

**说明**：

- [这两行](#flex-flat)把 `[B, N, H, D]` 的前两维合并：**整个 KV cache 的所有 slot 被当成一条长度为 B × N 的序列**，下标就是 slot 号。合并要求 B、N 两维在显存里相邻，只有 `LBNHC` 满足，所以它只接受这一种布局；
- 「哪个请求的 query 能看哪些 slot」由 `BlockMask` 表达。builder 每步用 `block_table` 建一张「slot 号 → 属于哪个请求、是它的第几个 token」的反查表，再据此构造掩码：一个 query 只看自己请求的、位置不超过自己的那些 slot；
- 好处是不用写 kernel：`flex_attention` 由 `torch.compile` 生成代码。代价是每步要重建掩码，而且 `flex_attention` 没有「写到指定输出」的形式，结果要再拷一次到 `output`。

**特性**：激活可以是 `float32`；KV cache 只支持 `auto`、`float16`、`bfloat16`；不限 head 维数。它在 CUDA 的优先级表里排在 `TRITON_ATTN` 后面，能从实现推出的原因见第五章[「优先级为什么这么排」](#8-优先级为什么这么排)。

### 8. MLA 类后端：每个 token 只存一个潜向量

DeepSeek-V2、V3 用的 [MLA](# "tip: Multi-head Latent Attention：每个 token 只存一个低维的潜向量，用的时候再投影出各个 head 的 K、V。结构见《现代 LLM 结构》的《Attention 变体与 KV cache》。") 不存每个 head 的 K、V，只存一个所有 head 共用的潜向量 `kv_c`（DeepSeek-V3 是 512 维）和一段位置编码 `k_pe`（64 维）。它在 vLLM 里是另一个层类 `MLAAttention`（`vllm/model_executor/layers/attention/mla_attention.py`），后端也是另一组。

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

### 9. 各后端对比

![同一块 KV cache 在各后端下的显存排列（2 个 KV head、每块 4 个 token 的小例子）](/img/in-post/attention-backends-and-kv-cache-operators-layouts.svg)

| 后端 | 逻辑形状里的 H、C | 接受的布局（首选在前） | 写入 | 读取 | 元数据里多出来的 |
|---|---|---|---|---|---|
| `FLASH_ATTN` | H = KV head 数<br/>C = K 接 V | 不声明 | `reshape_and_cache_flash`（CUDA） | `flash_attn_varlen_func`，一个 kernel 管 prefill 和 decode | `scheduler_metadata` |
| `FLASHINFER` | 同上；NVFP4 时 H 翻倍 | Blackwell：`LBHNC`、`BLHNC`<br/>其他：除 `LHBNC` 外的五种 | 同上 | prefill、decode 两套 wrapper 或 TRTLLM 接口 | decode / prefill 的切分<br/>压缩行格式的块号表<br/>已 `plan` 好的 wrapper |
| `TRITON_ATTN` | 同 `FLASH_ATTN`；按 token 按 head 量化时 C 里多两个 fp32 | 不声明 | `triton_reshape_and_cache_flash`（Triton） | `unified_attention`（Triton） | 分段 softmax 的工作区 |
| `CPU_ATTN` | 同 `FLASH_ATTN`，但每个 head 内 K 一段、V 一段 | `LBHNC` | `cpu_attn_reshape_and_cache`（C++） | `cpu_attention_with_kv_cache`（C++，按指令集分实现） | `scheduler_metadata` |
| `ROCM_ATTN` | H = 2（K、V 各一槽）<br/>C = 全部 head 的 K（或 V） | `LHBNC`、`LBHNC` | `reshape_and_cache`（原生）或 Triton 版 | prefill 一个 Triton kernel，decode 一个 HIP 或 Triton kernel | 无 |
| `FLEX_ATTENTION` | 同 `FLASH_ATTN` | `LBNHC` | `reshape_and_cache_flash`（CUDA） | `torch.nn.attention.flex_attention` | `BlockMask`<br/>slot 到请求的反查表 |
| MLA 类 | H = 1<br/>C = `kv_c` 接 `k_pe` | 不声明（稀疏的几个除外） | `concat_and_cache_mla` | `forward_mha`（prefill）与 `forward_mqa`（decode）各一套 | decode / prefill 的切分<br/>各后端自己的规划结果 |

表：七类后端在形状、布局、写入、读取、元数据上的差别

**说明**：

- 表里没有两行是完全一样的。把 `FLASH_ATTN` 的读取 kernel 单独换成 `ROCM_ATTN` 的，它会按「K 一个平面、V 一个平面」去读一块「K、V 拼在一起」的显存，读到的全是错的；把 `FLEX_ATTENTION` 的读取放到 `LBHNC` 上，那行 `view` 直接报错；
- 写入函数的种类比读取 kernel 少。几个后端能共用 `reshape_and_cache_flash`，是因为它们对「一个格子里是 K 接 V」这件事看法一致，并且写入 kernel 按步长寻址；
- 元数据一列说明第三件要一起换的东西：FlashInfer 要压缩行格式的块号表和提前 `plan`，FlexAttention 要掩码，FlashAttention 要调度表。这些都得在每步进模型之前算好。

`vllm/v1/attention/backends/` 下还有一些这里没有展开的后端，按用途分：

- **两个后端拼成一个**：`TRITON_FLASH_ATTN`、`TRITON_FLASHINFER`（`composite.py`）。多模态前缀要双向注意力的 batch 走 Triton，其余走 FlashAttention 或 FlashInfer，两者共用一块 KV cache，所以要求两个后端的 `customize_spec` 结果相同、布局有交集；
- **K、V 维数不同的模型**：`FLASH_ATTN_DIFFKV`、`TRITON_ATTN_DIFFKV`，C 是 `head_size + head_size_v`；
- **更低比特的 KV cache**：`TURBOQUANT`、`ULTRAQUANT`、`ROCM_OCTAVE`，各自把 K、V 压成 3 到 8 bit 存进一个格子，`customize_spec` 给出压缩后的字节数；
- **绑定某类硬件或模型的**：`B12X`（compute capability 12.x）、`HPC_ATTN`（腾讯 hpc-ops 的算子，注释写明只支持 Hopper、块大小 64）、`FLASHINFER_TS`（投机解码的草稿模型用）；
- **不是 attention 的状态层**：`mamba_attn.py`、`linear_attn.py`、`gdn_attn.py` 等。Mamba 一类的层也有跨步的状态，vLLM 让它们复用了同一套「后端、builder、块表」的框架，登记在另一个枚举 `MambaAttentionBackendEnum` 里。

### 10. FP8 与 NVFP4 KV cache：scale 从哪来，读取时谁来反量化

`--kv-cache-dtype fp8` 让 KV cache 的每个数只占 1 字节（E4M3，它的格子怎么分布见[《低比特线性层》的「FP8：E4M3 与手算」](/low-bit-linear-layer-operators.html#6-fp8e4m3-与手算)），同样的显存能放两倍的 token。写入一侧第 2 节已经看到：`reshape_and_cache_flash` 拷贝时用 `layer._k_scale`、`layer._v_scale` 把 bf16 量化成 FP8。还剩两个问题：这两个 scale 从哪来、多细；读取时各后端怎样用它们。

**scale 从哪来**。加载权重之后，`Attention` 层上挂的 `BaseKVCacheMethod` 决定 `_k_scale`、`_v_scale` 的值：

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
- **按 token 按 head 的 scale**（`int8_per_token_head` 等三种，只有 `TRITON_ATTN` 支持）：[scale 不从 checkpoint 来](#kvs-pth)，写入时由 kernel 对每个（token，head）现算，存在 KV cache 格子的后面（第 4 节说的 C 加大）。这是 v0.35.0 里唯一动态求的 KV scale。

**一个手算例子**。K 的 4 个数，`k_scale` = 0.02：

| 下标 | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| k | 0.53 | −1.20 | 0.074 | 3.1 |
| k ÷ 0.02 | 26.5 | −60 | 3.7 | 155 |
| 存下的 E4M3 数 | 26 | −60 | 3.75 | 160 |
| 读回 = 存的数 × 0.02 | 0.52 | −1.20 | 0.075 | 3.2 |
| q | 1 | 0.5 | −2 | 0.25 |

表：四个 K 值按 k_scale = 0.02 存成 FP8 E4M3 再读回

26.5 在 16 到 32 之间，格子间隔 2，离 26 更近；3.7 在 2 到 4 之间，间隔 0.25，舍入到 3.75；155 在 128 到 256 之间，间隔 16，舍入到 160。

读取时算 $$q \cdot k$$ 有两种做法，结果相同：

```text title="FP8 KV cache 上的一次点积：两种读法"
读法一 先反量化：  1 × 0.52 + 0.5 × (-1.20) + (-2) × 0.075 + 0.25 × 3.2
                 = 0.52 - 0.60 - 0.15 + 0.80 = 0.57
读法二 scale 后乘：(1 × 26 + 0.5 × (-60) + (-2) × 3.75 + 0.25 × 160) × 0.02
                 = 28.5 × 0.02 = 0.57
原始 k：          0.53 - 0.60 - 0.148 + 0.775 = 0.557
```

读法二里 `k_scale` 是整个张量一个数，可以从求和里提出来，乘一次就够。kernel 把它并进 softmax 前那个缩放系数：分数本来就要乘 $$1/\sqrt{d}$$，现在改乘 `k_scale` ÷ √d。V 的 scale 同理并到输出上。如果 Q 也量化成 FP8（除以 `q_scale`），QKᵀ 就能整个在 FP8 的 Tensor Core 上做，分数再乘 `q_scale × k_scale / √d`。这里的 q 都是 2 的整数次幂，`q_scale` = 1 时量化不丢精度。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：FP8 KV cache 的一个数从写入到参与 QKᵀ 的两种读法
flowchart TB
    W["<b>写入（do_kv_cache_update）</b><br/>• k ÷ k_scale，舍入到 E4M3<br/>• 1 字节写进 slot"]
    C["KV cache 里的 FP8 字节"]
    R1["<b>读法一：读入时反量化</b><br/>• 每读一块：FP8 × k_scale，转成 Q 的精度<br/>• QKᵀ 在 bf16 上算<br/>• TRITON_MLA；Q 不是 FP8 时的 TRITON_ATTN"]
    R2["<b>读法二：scale 并进分数和输出</b><br/>• Q 也量化成 FP8（÷ q_scale）<br/>• QKᵀ 直接在 FP8 上算<br/>• 分数 × q_scale × k_scale ÷ √d，输出 × v_scale<br/>• FLASH_ATTN、TRITON_ATTN（CUDA）、FLASHMLA、FLASHINFER_MLA<br/>• FLASHINFER 在 Q 是 FP8 时"]
    W --> C
    C -- "Q 保持 bf16" --> R1
    C -- "Q 量化成 FP8" --> R2
```

Q 由谁量化：`Attention.__init__` 在后端的 `supports_quant_query_input` 为真、KV cache 是 `fp8*` 或 `nvfp4*`（按 token 按 head 的除外）时建一个 `QuantFP8`，`forward` 里先把 query 量化成 FP8 再交给后端。MLA 的层在 decode 的 `forward_mqa` 之前做同样的事（几个 MLA 后端共用的基类 `MLACommonImpl` 把 `supports_quant_query_input` 设为真，`TRITON_MLA` 在 FP8 时把它改成假）。

**各后端的做法**：

| 后端 | 支持的量化 KV 类型 | 读取时怎样处理 | scale 的来源与粒度 |
|---|---|---|---|
| `FLASH_ATTN` | `fp8`、`fp8_e4m3`；只在 Hopper 上用 FlashAttention 第 3 版（第 4 版限 head 512）、Blackwell 上用第 4 版时可用（`flash_attn_supports_kv_cache_dtype`），A100 上的第 2 版不行 | 读法二：K、V 的视图转成 FP8 交给 kernel，Q 已在 `Attention` 层量化，`q_descale`、`k_descale`、`v_descale` 作为张量传入。例外：Hopper 上第 4 版、head 512 的路径不接 FP8 的 Q，由 kernel 读 KV 时反量化 | 静态，来自 checkpoint；按张量，或按 KV head（第 3 版起） |
| `FLASHINFER` | `fp8`、`fp8_e4m3`、`fp8_e5m2`、`nvfp4`、`nvfp4_4over6` | Q 的精度由 `get_q_data_type` 按硬件定：Hopper 的 prefill、Blackwell 上 Q 是 FP8；Hopper、12.x 的 XQA decode 和只有 FA2 路径的卡（如 89）上 Q 保持模型精度。scale 作为主机上的浮点数传给 FlashInfer；TRTLLM 路径并成 `bmm1_scale = sm_scale × q_scale × k_scale`、`bmm2_scale = v_scale`。TRTLLM 的 prefill 不接「bf16 Q + FP8 KV」，这时先用一个 Triton kernel 把本步用到的块反量化进一块临时的 bf16 缓冲区再算 | 静态，来自 checkpoint；按张量（`_k_scale_float` 等） |
| `TRITON_ATTN` | `fp8`、`fp8_e4m3`、`fp8_e5m2`，CUDA 上要算力 89 起；三种按 token 按 head 的类型 | 按张量：Q 是 FP8 时（CUDA 上默认）走读法二，分数乘 `sm_scale × q_scale × k_scale`、累加后乘 `v_scale`；Q 不是 FP8 时（ROCm 的 gfx90a、gfx11）每读一块就乘 scale 反量化成 Q 的精度（`_cast_kv_tile`）。按 token 按 head：K 的 scale 逐列乘到分数 S 上，V 的 scale 乘到概率 P 上 | 按张量的：静态，来自 checkpoint。按 token 按 head 的：动态，写入时现算 |
| `FLASHMLA` | `fp8`、`fp8_e4m3` | decode 调 `flash_mla_with_kvcache_fp8`，传 `descale_q`、`descale_k` | 静态，按张量；潜向量只有 `_k_scale` 一个 |
| `FLASHINFER_MLA` | 同上 | `bmm1_scale = scale × q_scale × k_scale`，`bmm2_scale = k_scale`（V 也是那份潜向量，用同一个 scale） | 同上 |
| `TRITON_MLA` | 同上，CUDA 上要算力 89 起 | 读法一：`supports_quant_query_input` 设为假，Q 保持 bf16，kernel 读入时反量化（源码注释：dequantize to BF16 on load） | 同上 |
| `CUTLASS_MLA` | 同上 | `q_scale` 或 `k_scale` 不是 1.0 时 decode 抛 `NotImplementedError` | 只能是 1.0 |
| `FLASH_ATTN_MLA` | 无 | | |

表：各后端对量化 KV cache 的读取（vLLM v0.35.0）

**说明**：

- MLA 的 prefill（`forward_mha`）要把历史的潜向量取出来投影回每个 head 的 K、V，取的时候调 `ops.gather_and_maybe_dequant_cache`，用 `k_scale` 把 FP8 反量化进一块 bf16 的工作区（走 FP8 prefill 的配置除外）。所以同一个 MLA 后端，decode 和 prefill 的读法可以不同；
- **NVFP4 KV cache 只有 `FLASHINFER` 支持**。一个（token，head）的 K 存 `head_size // 2` 字节的 4 bit 数，后面接 `head_size // 16` 字节的 FP8 块 scale（每 16 个数一个，`nvfp4_kv_cache_full_dim`）；`customize_spec` 把 H 翻倍，前一半槽放 K、后一半放 V（第 3 节）。Llama 3 8B 的 head 128 维，一个 head 的 K 从 bf16 的 256 字节变成 64 + 8 = 72 字节。块 scale 由写入函数现算（FA2 路径是 `nvfp4_quantize_append_paged_kv_cache_with_slot_mapping`，同时拿到 `_k_scale`、`_v_scale`）；读取时，Blackwell 上走 TRTLLM 的 kernel，要求 Q 是 FP8（源码里有断言），算力 8.x、9.x、12.x 上走 FlashInfer 的 FA2 路径，Q 保持模型精度。4 bit 数在 FlashInfer 的 kernel 里怎样解，vLLM 源码看不到。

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

- 手算例子的四行和上面的表一致；
- [读法一](#fp8-dq)和[读法二](#fp8-fold)的误差相同到小数点后四位：误差来自把 K、V 舍入到 E4M3，不来自在哪一步乘 scale。CPU 上没有 FP8 矩阵乘，脚本先把 FP8 数无损转回 float32 再乘，数值上等于 FP8 相乘、FP32 累加；
- 校准过的 scale（绝对值最大的数 ÷ 448）下平均相对误差 0.0314；scale 取默认的 1.0 时涨到 0.3076。标准差 0.002 的数除以 1.0 还是 0.002 左右，落在 E4M3 最小的正规数 $$2^{-6} \approx 0.0156$$ 以下，只剩次正规数那几个间隔 $$2^{-9} \approx 0.00195$$ 的格子。这就是那条「Using KV cache scaling factor 1.0」告警要提醒的事。

## 五、什么时候选哪种后端

选后端发生在模型构造时：每个 `Attention` 层在 `__init__` 里调一次 `get_attn_backend`，拿到一个后端**类**。

### 1. 选择的输入

```python title="vllm/model_executor/layers/attention/attention.py：Attention.__init__ 里选后端的一段（v0.35.0）"
if attn_backend is None:
    self.attn_backend = get_attn_backend(
        head_size,
        dtype,
        kv_cache_dtype,
        use_mla=False,
        has_sink=self.has_sink,
        use_mm_prefix=self.use_mm_prefix,
        use_per_head_quant_scales=use_per_head_quant_scales,
        attn_type=attn_type,
        has_sliding_window=sliding_window is not None,
    )
else:
    self.attn_backend = attn_backend
```

`get_attn_backend`（`vllm/v1/attention/selector.py`）把层传进来的参数和全局配置合成一个 `AttentionSelectorConfig`。它有 19 个字段，按来源分两组：

| 来源 | 字段 |
|---|---|
| 这一层自己 | `head_size`<br/>`dtype`（激活的数据类型）<br/>`kv_cache_dtype`<br/>`use_mla`<br/>`has_sink`<br/>`use_sparse`<br/>`use_mm_prefix`<br/>`use_per_head_quant_scales`<br/>`attn_type`<br/>`has_sliding_window` |
| 全局配置 | `block_size`（只有用户写了 `--block-size` 才有值，否则是 `None`）<br/>`use_non_causal`<br/>`use_batch_invariant`（环境变量 `VLLM_BATCH_INVARIANT`）<br/>`use_kv_connector`<br/>`use_pcp`、`use_dcp`（上下文并行）<br/>`use_adaptive_verification`<br/>`use_rswa`<br/>`use_hisparse` |

表：AttentionSelectorConfig 的 19 个字段

**说明**：

- 这 19 个字段是选择的**全部输入**：只有配置，没有权重的数值，也没有某一步的 batch 大小。所以选择可以在加载权重之前做完；
- 选择的结果被 `functools.cache` 记住：`_cached_get_attn_backend` 以（指定的后端，`AttentionSelectorConfig`，head 数，KV cache 数据类型）为键。Llama 3 8B 的 32 层配置相同，只有第一层真的走了一遍选择；
- 构造层时直接传 `attn_backend=` 可以跳过选择。枚举里登记在 `vllm/models/` 下的那些后端，注释写明是由模型自己的层选定的，不经过这里的自动选择；
- 选择器自己不知道有哪些后端可选，它把问题交给当前平台：`current_platform.get_attn_backend_cls(backend, attn_selector_config, num_heads)`，返回一个类的路径字符串。平台返回空串时，选择器抛 `ValueError: Invalid attention backend for <设备名>`。

### 2. CUDA 的优先级表

`CudaPlatformBase` 先按 GPU 的 [compute capability](# "tip: NVIDIA 给每代 GPU 架构的版本号：A100 是 8.0，H100 是 9.0，B200 是 10.0。") 和是否 MLA 给出一张有序表：

```python title="vllm/platforms/cuda.py：_get_backend_priorities 的非 MLA 分支（v0.35.0）"
    else:
        # SM100f defaults to FlashInfer for TRTLLM causal attention, but its non-causal
        # cutlass path (used for dflash attention) is known to have problems.
        # So prefer FlashAttention when non-causal on SM100f.
        if device_capability.major == 10 and not use_non_causal:
            return [
                *([AttentionBackendEnum.TRITON_FLASHINFER] if use_mm_prefix else []),
                AttentionBackendEnum.FLASHINFER,
                AttentionBackendEnum.FLASH_ATTN,
                AttentionBackendEnum.TRITON_ATTN,
                AttentionBackendEnum.FLEX_ATTENTION,
                AttentionBackendEnum.TURBOQUANT,
            ]
        else:
            return [
                *(
                    [AttentionBackendEnum.TRITON_FLASH_ATTN]
                    if device_capability.major == 9 and use_mm_prefix
                    else []
                ),
                AttentionBackendEnum.FLASH_ATTN,
                AttentionBackendEnum.FLASHINFER,
                AttentionBackendEnum.TRITON_ATTN,
                AttentionBackendEnum.FLEX_ATTENTION,
                AttentionBackendEnum.TURBOQUANT,
            ]
```

MLA 模型另有三张表：

| compute capability 主版本 | dense MLA 的顺序 |
|---|---|
| 10（Blackwell） | `FLASHINFER_MLA`、`TOKENSPEED_MLA`、`CUTLASS_MLA`、`FLASH_ATTN_MLA`、`FLASHMLA`、`TRITON_MLA` |
| 12 | `TRITON_MLA` |
| 其他（含 Hopper） | `FLASH_ATTN_MLA`、`FLASHMLA`、`FLASHINFER_MLA`、`TRITON_MLA` |

表：CUDA 上 dense MLA 后端的优先级

每张表后面还接着几个稀疏 MLA 的后端（`use_sparse` 为真的层用），这里从略。

### 3. 能力检查：每个后端自己说行不行

表里的每个后端都要过一遍 `validate_configuration`。它是 `AttentionBackend` 基类的方法，把 `AttentionSelectorConfig` 的每个字段交给一个 `supports_*` 类方法，收集所有不合格的原因：

| 检查 | 问的方法 | 不合格时记下的原因 |
|---|---|---|
| head 维数 | `supports_head_size` | `head_size not supported` |
| 激活的数据类型 | `supports_dtype` | `dtype not supported` |
| KV cache 的数据类型 | `supports_kv_cache_dtype` | `kv_cache_dtype not supported` |
| 用户指定的块大小 | `supports_block_size` | `block_size not supported` |
| 是不是 MLA | `is_mla` | `MLA not supported` 或 `non-MLA not supported` |
| GPU 架构 | `supports_compute_capability` | `compute capability not supported` |
| attention 类型 | `supports_attn_type` | `attention type <类型> not supported` |
| 滑动窗口 | `supports_sliding_window` | `sliding window not supported` |
| 非因果 | `supports_non_causal` | `non-causal attention not supported` |
| batch 不变性 | `supports_batch_invariance` | `batch invariance not supported` |
| KV 传输 | `supports_kv_connector` | `KV connector not supported` |
| 几项之间的组合 | `supports_combination` | 后端自己写的一句话 |

表：validate_configuration 的主要检查项与原因文本

表里列了 12 项，源码里还有 attention sink、稀疏、多模态前缀、按 head 的量化 scale、上下文并行等检查，形式相同。`supports_combination` 留给单项查不出来的限制，比如 `FLASH_ATTN` 的这一条：compute capability 9.0 上 head 维数 512 加 FP8 KV cache 时，用户指定的块大小必须是 64 的倍数（`SM90 d512 FP8 KV requires a block size divisible by 64`）。

平台把表里的后端**全部检查一遍**，再取合格的里排位最靠前的：

```python title="vllm/platforms/cuda.py：CudaPlatformBase.get_valid_backends 的循环（v0.35.0，节选）"
for priority, backend in enumerate(backend_priorities):
    try:
        backend_class = _get_attn_backend_class(backend)
        invalid_reasons_i = backend_class.validate_configuration(
            device_capability=device_capability,
            **attn_selector_config._asdict(),
        )
    # !ref sel-import +4
    except (ImportError, OSError) as e:
        logger.debug(
            "Attention backend %s is unavailable", backend.name, exc_info=True
        )
        invalid_reasons_i = [f"{type(e).__name__}: {e}"]
    if invalid_reasons_i:
        invalid_reasons[backend] = (priority, invalid_reasons_i)
    else:
        valid_backends_priorities.append(
            _BackendCandidate(backend_class, backend, priority)
        )
```

**说明**：

- 后端类是按需导入的。[导入失败也算一条不合格的原因](#sel-import)：没装 FlashInfer 的环境里，`FLASHINFER` 的原因就是 `ImportError: ...`，选择继续往下走；
- 全部检查而不是遇到第一个合格的就停，是为了报错和日志里能列出**每一个**被拒的后端和原因。

把几个配置代进 H100（compute capability 9.0）上的表：

| 配置 | `FLASH_ATTN` | `FLASHINFER` | `TRITON_ATTN` | 选中 |
|---|---|---|---|---|
| Llama 3 8B，bf16，head 128 | 合格 | 合格 | 合格 | `FLASH_ATTN` |
| 同上，但激活是 float32 | `dtype not supported` | `dtype not supported` | 合格 | `TRITON_ATTN` |
| float32，head 16 | `dtype not supported` | `head_size not supported`、`dtype not supported` | `head_size not supported` | `FLEX_ATTENTION` |

表：H100 上三个配置的选择结果（假设 FlashInfer 已安装）

第三行是 v0.35.0 测试里的用例（`tests/kernels/attention/test_attention_selector.py` 的 `test_fp32_fallback`）：`TRITON_ATTN` 要求 head 维数不小于 32，于是落到不限 head 维数的 `FLEX_ATTENTION`。同样的 Llama 3 8B 换到 B200（10.0）上，表的第一项是 `FLASHINFER`，选中的就是它。

### 4. 选不到与指定错时的报错

**一个合格的都没有**：

```python title="vllm/platforms/cuda.py：CudaPlatformBase.get_attn_backend_cls（v0.35.0，节选）"
if len(valid_backends_priorities) == 0:
    raise ValueError(
        f"No valid attention backend found for {cls.device_name} "
        f"with {config_str}. Reasons: {reasons_str}."
    )
```

`config_str` 是 `AttentionSelectorConfig` 的全部 19 个字段，`reasons_str` 的形式是 `{FLASH_ATTN: [原因, 原因], FLASHINFER: [原因], ...}`。没有静默的回退：attention 后端没有一个「什么配置都能跑」的参考实现垫底。

**用户指定的后端不合格**：指定了后端时，平台只检查这一个，不看优先级表：

```python title="vllm/platforms/cuda.py：CudaPlatformBase.get_attn_backend_cls 的指定分支（v0.35.0，节选）"
if selected_backend is not None:
    try:
        backend_class = _get_attn_backend_class(selected_backend)
        invalid_reasons = backend_class.validate_configuration(
            device_capability=device_capability,
            **attn_selector_config._asdict(),
        )
    except (ImportError, OSError) as e:
        raise ValueError(
            f"Selected backend {selected_backend} is not valid for "
            f"this configuration. Reason: [{type(e).__name__}: {e}]"
        ) from e
    if invalid_reasons:
        raise ValueError(
            f"Selected backend {selected_backend} is not valid for "
            f"this configuration. Reason: {invalid_reasons}"
        )
```

不会退回自动选择。部署者写明了要哪个后端，换成别的会让他以为在用 FlashInfer，而性能、数值和 KV 布局其实来自另一个后端。attention 的这套选择和 vLLM 里其他几套（`CustomOp`、低比特线性层的候选表）放在一起的比较，见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

**名字写错**：`AttentionBackendEnum["FLASHATTN"]` 抛 `ValueError: Unknown attention backend: 'FLASHATTN'. Valid options are: ...`，后面列出全部合法名字。

**`--block-size` 挡住了更好的后端**：用户指定了块大小、没指定后端，而排位更靠前的后端只因为块大小被拒时，vLLM 照常选排在后面的，但打一条 warning：`--block-size <n> precluded higher-priority backend(s) <名字>. Using <名字> instead, which may result in reduced performance. Consider removing --block-size to auto-select the optimal block size.`

### 5. 手动指定的几种写法

| 写法 | 作用 |
|---|---|
| `--attention-backend FLASH_ATTN` | 指定全局的后端。名字是 `AttentionBackendEnum` 的成员名，不分大小写；`auto` 等于不指定 |
| `--attention-config.backend FLASH_ATTN`，或 `-ac.backend` | 同上，结构化配置的写法。和上一种同时写会报 `attention_backend and attention_config.backend are mutually exclusive` |
| `AttentionConfig.backend_per_kind` | 按 KV cache 的种类分别指定，键是 `full_attention`、`sliding_window`、`mla_attention` 等。Gemma 3 这类一个模型里有两种 attention 的可以各用一个后端 |
| `--kv-cache-dtype fp8` | 不直接选后端，但会把不支持这种数据类型的后端筛掉 |
| `--block-size 32` | 同上，筛掉不支持这个块大小的 |
| `VLLM_KV_CACHE_LAYOUT=LBHNC` | 指定物理布局；必须是所有用到的后端都接受的 |

表：影响后端选择的开关

### 6. ROCm、CPU、XPU 的做法

三个平台的 `get_attn_backend_cls` 写法各不相同：

**ROCm**（`vllm/platforms/rocm.py`）：和 CUDA 一样是「优先级表 + 全部检查 + 取最靠前」。表是动态拼的：

1. `ROCM_ATTN`（开了 KV 传输时不加）；
2. `ROCM_AITER_FA`（AITER 的多头注意力开关打开时才加）；
3. `ROCM_AITER_UNIFIED_ATTN`（装了 AITER 时才加）；
4. `TRITON_ATTN`；
5. `TURBOQUANT`、`ROCM_OCTAVE`、`ULTRAQUANT`。

在 gfx1201 和 gfx1100 两种架构上（KV cache 不是 `fp8_e5m2` 时），`TRITON_ATTN` 和 `ROCM_ATTN` 的位置对调。一个都不合格时，报错文本和 CUDA 相同，后面多一句提示：如果有后端是因为 KV cache 数据类型被拒的，列出它们支持的类型（`Supported kv_cache_dtype values: ...`）。

**CPU**（`vllm/platforms/cpu.py`）：没有表。MLA 模型在有 AMX 的 x86 上用 `AMX_MLA`，否则用 `CPU_MLA`；其余一律 `CPU_ATTN`。用户指定了别的后端时，它不报错，打一条 info 日志 `Cannot use <名字> backend on CPU.`，然后照样返回 CPU 的后端。KV cache 数据类型不支持时抛 `ValueError`，稀疏注意力抛 `NotImplementedError`。

**XPU**（Intel GPU，`vllm/platforms/xpu.py`）：一串 if-else。默认是 `FLASH_ATTN`（那里的 `flash_attn_varlen_func` 是 SYCL 实现）；激活是 float32、开了 batch 不变性时改用 `TRITON_ATTN`，各打一条 warning 或 info；MLA 默认 `FLASH_ATTN_MLA`，检查不过时退到 `TRITON_MLA`。

三种写法对「用户指定了一个用不了的后端」的态度不同：CUDA 和 ROCm 报错，CPU 换掉并提示。写新平台的 `get_attn_backend_cls` 时要先想清楚这一点。

### 7. 判断表

| 硬件 | 模型与配置 | 自动选到 | 依据 |
|---|---|---|---|
| NVIDIA，compute capability 8.x、9.x | 普通 attention，fp16 或 bf16 | `FLASH_ATTN`（9.x 上是 FlashAttention 第 3 版，8.x 上是第 2 版） | `cuda.py` 的优先级表；`fa_utils.get_flash_attn_version` |
| NVIDIA，10.x（Blackwell） | 同上，因果 | `FLASHINFER` | 同上；注释说明它在这一代上用 TRTLLM 的 kernel |
| NVIDIA，10.x | 同上，但开了非因果 | `FLASH_ATTN` | 表里的条件 `not use_non_causal` |
| NVIDIA | 激活是 float32 | `TRITON_ATTN` | 前两个的 `supported_dtypes` 没有 float32 |
| NVIDIA | KV cache 按 token 按 head 量化 | `TRITON_ATTN` | 表里只有它的 `supported_kv_cache_dtypes` 列了这三种 |
| NVIDIA | KV cache 是 NVFP4 | `FLASHINFER`（还要过它自己对硬件的检查） | 表里只有它列了 `nvfp4` |
| NVIDIA，9.x | MLA 模型 | `FLASH_ATTN_MLA` | MLA 的优先级表 |
| NVIDIA，10.x | MLA 模型 | `FLASHINFER_MLA` | 同上 |
| AMD | 普通 attention | `ROCM_ATTN`（gfx1201、gfx1100 上是 `TRITON_ATTN`） | `rocm.py` |
| Intel GPU | 普通 attention | `FLASH_ATTN`（float32 时 `TRITON_ATTN`） | `xpu.py` |
| CPU | 普通 attention / MLA | `CPU_ATTN` / `AMX_MLA` 或 `CPU_MLA` | `cpu.py` |

表：各硬件与配置下自动选到的后端

**什么时候手动换**：

1. 怀疑默认后端的 kernel 算错时，换成 `TRITON_ATTN` 对照。它不依赖厂商库，数据类型支持最全；
2. 要 batch 不变性（同一个请求和谁拼 batch 结果都一样）时，设 `VLLM_BATCH_INVARIANT`，不支持的后端会被自动筛掉；`FLASH_ATTN`、`TRITON_ATTN`、`FLEX_ATTENTION` 声明了支持；
3. 想比较两个后端的性能时。换后端可能连带换掉块大小和布局，比较前先看启动日志。

**什么时候要自己写一个后端**（而不是在现有后端里加分支）：

1. 一块新硬件，有自己的 attention kernel；
2. 一种新的 KV cache 存法（新的量化格式、新的排列），现有读取 kernel 读不了；
3. 一种新的 attention 结构（像 MLA 那样，存的东西和读的方式都变了）。

三种情况下「布局、写入、读取、元数据」至少要动两样，放进一个新后端比在旧后端里处处加判断清楚。

### 8. 优先级为什么这么排

第 2 节的表给出了顺序，没有给出理由。下表的原因取自源码注释、代码里的条件和 v0.35.0 文档；注释没写、但能从后端的实现推出的，标明是推断；两样都没有的，照实写「没有注释」。

| 现象 | 原因 | 出处 |
|---|---|---|
| 9.x（H100）上 `FLASH_ATTN` 排在 `FLASHINFER` 前面 | 非 MLA 分支只有一段注释（`cuda.py:155–157`），讲的是 10.x 上为什么默认 FlashInfer、非因果时为什么换回 FlashAttention；9.x 走的 `else` 分支（`cuda.py:167–179`）没有注释。`docs/design/attention_backends.md` 的优先级表由脚本从代码生成，也不写理由。两个后端在 9.x 上都合格，仓库里没有比较它们的基准 | `vllm/platforms/cuda.py` 的 `_get_backend_priorities` |
| 9.x 上用了多模态前缀时 `TRITON_FLASH_ATTN` 排第一 | 文档：这个组合后端在当前 query 需要对图像做双向注意力时用 Triton，其余的因果 prefill 和 decode 用 FlashAttention，两者共用 KV cache | `docs/design/attention_backends.md` 的「Triton/FlashAttention Composite」 |
| 10.x（Blackwell）上因果 attention 默认 `FLASHINFER` | 注释：10.x 上默认用 FlashInfer 做 TRTLLM 的因果 attention；它的非因果路径（cutlass 实现，dflash 用）有已知问题，所以非因果时 `FLASH_ATTN` 排在前面。TRTLLM 的 kernel 为什么更好，注释没有讲 | `cuda.py` 非 MLA 分支的注释 |
| `TRITON_ATTN` 排在 FlashAttention、FlashInfer 后面 | 排序本身没有注释。代码条件上它是兜底：`supports_compute_capability` 无条件为真，数据类型和 KV cache 类型支持得最全 | `v1/attention/backends/triton_attn.py` |
| T4（7.5）上落到 `TRITON_ATTN` | 代码条件：`FLASH_ATTN` 要算力 8.0 起；`FLASHINFER` 本身支持 7.5，但注释写明它在 Turing 上坏了（FlashInfer 的 issue 3620，修复是 PR 3621），暂时把下限提到 8.0，修复合入后再改回 7.5 | `flash_attn.py`、`flashinfer.py` 的 `supports_compute_capability` |
| `FLEX_ATTENTION` 排在 `TRITON_ATTN` 后面 | 没有注释。从实现可以推出它适合排在 `TRITON_ATTN` 之后（推断）：<br/>每步的 `build` 要建「物理块 → 逻辑块」的反查表并构造 `BlockMask`，层的滑动窗口或多模态前缀和上一层不同时 `forward` 里还要重建；<br/>`flex_attention` 没有写到指定输出的形式，结果要再 `copy_` 一次到 `output`（注释 `Flex doesn't have an out variant today`）；<br/>KV cache 只支持 16 bit，`TRITON_ATTN` 还支持 FP8 和按 token 的 int4、int8 | `flex_attention.py:1077`、`1139–1146`、`1303–1337`、`1404–1405`；两个后端的 `supported_kv_cache_dtypes`（`flex_attention.py:97–101`、`triton_attn.py:326–334`） |
| `TURBOQUANT` 排在最后 | 代码条件：它只接四种 `turboquant_*` KV cache 类型，别的类型下 `supports_kv_cache_dtype` 不过；只有用这几种类型时前面的才都不合格、轮到它 | `turboquant_attn.py` |
| 10.x 上 MLA：`FLASHINFER_MLA` 第一，`TOKENSPEED_MLA` 第二 | `TOKENSPEED_MLA` 一行的注释：它只接 R1 的维度加 FP8 KV cache，其余配置由 `supports_combination` 拒绝；batch 大于约 8 时比 `FLASHINFER_MLA` 快，不大于 2 时变慢，所以排在后面。`FLASHINFER_MLA` 为什么排第一，注释没有讲 | `cuda.py` MLA 分支的注释 |
| 10.x 上稀疏 MLA 的顺序 | 注释给出 benchmark 的出处：vLLM 的 issue 35807。FP8 KV cache 时 FlashInfer 优先；bf16 KV cache 时 query head 不多于 16 的优先 FA4，否则优先 FlashMLA（FlashMLA 对少 head 要补齐） | `cuda.py` MLA 分支的注释；`attention_backends.md` 的脚注 |
| 12.x 上 dense MLA 只有 `TRITON_MLA` | 代码条件：别的 dense MLA 后端的 `supports_compute_capability` 都不含 12：`FLASHMLA` 是 9、10，`FLASH_ATTN_MLA` 是 9，`FLASHINFER_MLA`、`CUTLASS_MLA`、`TOKENSPEED_MLA` 是 10 | 各 MLA 后端文件 |
| 9.x 及其他算力上 MLA：`FLASH_ATTN_MLA` 在 `FLASHMLA` 前 | 没有注释。这张表里的 `FLASHINFER_MLA` 只认 10，在这些算力上不会合格；A100（8.0）上前两个也不合格（分别只认 9 和 9、10），落到 `TRITON_MLA` | `cuda.py` 与各 MLA 后端文件 |
| ROCm 的 gfx1201、gfx1100 上 `TRITON_ATTN` 和 `ROCM_ATTN` 对调 | 对调本身的理由注释没有写，只解释了例外：KV cache 是 `fp8_e5m2` 时不对调，因为 `Attention` 层对接受 FP8 query 的后端拒绝 `fp8_e5m2`，gfx1201 上的 `TRITON_ATTN` 正是这样 | `vllm/platforms/rocm.py` |
| ROCm 上开了 KV 传输时不放 `ROCM_ATTN` | 注释：它的原生 K、V 视图不对称，KV connector 的传输语义还没验证过 | `rocm.py` |
| ROCm 上 encoder-decoder 模型去掉 `ROCM_ATTN` | 注释：它还在用 K、V 在最外一维的旧布局，和 encoder 后端的布局不兼容，而 encoder 和 decoder 的布局必须一致 | `rocm.py` |

表：attention 后端优先级的依据（vLLM v0.35.0，源码注释、代码条件与文档）

**说明**：

- 能找到原因的大多是「为什么某个后端在某代硬件上不合格」，即代码条件；「两个都合格时为什么这个在前」写明理由的只有 Blackwell 的因果 attention、`TOKENSPEED_MLA` 和稀疏 MLA 三处，`FLEX_ATTENTION` 排在 `TRITON_ATTN` 后能从实现推出。部署者要比较 `FLASH_ATTN` 和 `FLASHINFER` 在 H100 上谁快，只能自己测；
- `AttentionBackendEnum` 里有一个 `TORCH_SDPA`，值是空串，注释写明只给 ViT 用；它不在任何平台的优先级表里。

## 六、接进 vLLM：一个后端的三个类

### 1. 三个类各管什么

一个后端由三个类加一个元数据的数据类组成，基类都在 `vllm/v1/attention/backend.py`：

| 类 | 实例有几个 | 什么时候创建 | 管什么 |
|---|---|---|---|
| `AttentionBackend` 的子类 | 没有实例，只用类方法 | | 声明能力（选择时用），指出另外两个类是谁，对 KV cache 的形状提要求 |
| `AttentionMetadataBuilder` 的子类 | 每组配置相同的层一个 | KV cache 初始化时 | 每步把公共元数据加工成本后端的元数据 |
| `AttentionImpl` 的子类 | 每个 attention 层一个 | 层构造时 | 写 KV，算 attention |
| 元数据的数据类 | 每步每组一个 | `build` 里 | builder 交给 impl 的东西 |

表：一个 attention 后端的组成

「每组配置相同的层」在源码里叫 `AttentionGroup`（`vllm/v1/worker/utils.py`）：后端类、KV cache spec、query head 数都相同的层归为一组，共用一个 builder 和每步的一份元数据。Llama 3 8B 的 32 层是一组。

### 2. `AttentionBackend`：声明

必须实现的只有三个静态方法：

| 方法 | 返回 | 什么时候被调 |
|---|---|---|
| `get_name()` | 后端的名字，字符串 | 日志、报错；`Attention.__init__` 里用它查枚举：`AttentionBackendEnum[self.attn_backend.get_name()]`，所以**名字必须是枚举里有的成员名** |
| `get_impl_cls()` | 实现类 | `Attention.__init__` |
| `get_builder_cls()` | builder 类 | `AttentionGroup.create_metadata_builders` |

表：AttentionBackend 必须实现的三个方法

其余都有默认值，按需要覆盖：

| 成员 | 默认 | 含义 |
|---|---|---|
| `supported_dtypes` | fp16、bf16 | 激活的数据类型 |
| `supported_kv_cache_dtypes` | `auto`、`float16`、`bfloat16` | KV cache 的数据类型 |
| `forward_includes_kv_cache_update` | `True` | `forward` 里是否自己写 KV。本文讲的后端都设成了 `False`：写入由单独的 `do_kv_cache_update` 做 |
| `get_supported_kernel_block_sizes()` | `[MultipleOf(1)]` | kernel 一块能放几个 token |
| `get_supported_head_sizes()` | 空列表，表示不限 | |
| `supports_compute_capability(cap)` | `True` | |
| `supports_attn_type(t)` | 只支持 decoder | |
| `is_mla()`、`is_sparse()` | `False` | |
| `supports_sliding_window()`、`supports_non_causal()`、`supports_sink()`、`supports_mm_prefix()`、`supports_batch_invariance()` | `False` | 各项特性 |
| `supports_kv_connector()` | `True` | |
| `supports_combination(...)` | `None` | 返回一句原因表示不支持这个组合 |
| `customize_spec(spec)` | 原样返回 | 见第四章 |
| `supported_kv_cache_layouts()` | `None` | 见第四章 |

表：AttentionBackend 可以覆盖的声明

默认值都偏保守（特性默认不支持），一个新后端什么都不覆盖时，只会被选来跑最普通的配置：decoder、fp16 或 bf16、没有滑动窗口。

`get_name()` 那条约束解释了一个现象：ROCm 上的 `AiterFlashAttentionBackend` 登记在枚举的 `ROCM_AITER_FA` 名下，它的 `get_name()` 返回的却是 `"FLASH_ATTN"`。

### 3. `AttentionMetadataBuilder`：每步把公共元数据加工成自己的

| 成员 | 什么时候被调 | 收到什么 | 要做什么 |
|---|---|---|---|
| `__init__(kv_cache_spec, layer_names, vllm_config, device)` | 启动时，KV cache 分配之前 | 这一组层的 spec 和名字 | 记下 head 数、块大小等；**预分配每步要用的缓冲区** |
| `build(common_prefix_len, common_attn_metadata, fast_build=False)` | 每步一次，在模型前向之前 | `CommonAttentionMetadata` | 返回本后端的元数据对象。`common_prefix_len` 已废弃，恒为 0 |
| `build_for_cudagraph_capture(common_attn_metadata)` | 录 CUDA Graph 时 | 一份假的公共元数据 | 默认转调 `build`；可以改成对录制更友好的值 |
| `update_block_table(metadata, blk_table, slot_mapping)` | 几个 KV cache 组只有块表不同时 | 已建好的元数据和新的块表 | 返回换了块表的副本。只有 `supports_update_block_table` 为真才需要 |
| 类属性 `_cudagraph_support` | 启动时，经 `get_cudagraph_support()` 读 | | 声明对 CUDA Graph 的支持程度，默认 `NEVER` |
| 类属性 `reorder_batch_threshold` | 启动时 | | 不为 `None` 时，要求 model runner 把本步 token 数不超过它的请求排到 batch 前面 |

表：AttentionMetadataBuilder 的成员

最简单的 `build` 就是把公共字段原样搬过去，`TRITON_ATTN` 的大致如此：

```python title="vllm/v1/attention/backends/triton_attn.py：TritonAttentionMetadataBuilder.build（v0.35.0，节选）"
num_actual_tokens = common_attn_metadata.num_actual_tokens
max_query_len = common_attn_metadata.max_query_len

max_seq_len = common_attn_metadata.max_seq_len
query_start_loc = common_attn_metadata.query_start_loc
seq_lens = common_attn_metadata.seq_lens
block_table_tensor = common_attn_metadata.block_table_tensor
slot_mapping = common_attn_metadata.slot_mapping

attn_metadata = TritonAttentionMetadata(
    num_actual_tokens=num_actual_tokens,
    max_query_len=max_query_len,
    query_start_loc=query_start_loc,
    max_seq_len=max_seq_len,
    seq_lens=seq_lens,
    block_table=block_table_tensor,
    slot_mapping=slot_mapping,
    causal=common_attn_metadata.causal,
    # !ref tri-ws +4
    seq_threshold_3D=self.seq_threshold_3D,
    num_par_softmax_segments=self.num_par_softmax_segments,
    softmax_segm_output=self.softmax_segm_output,
    softmax_segm_max=self.softmax_segm_max,
    softmax_segm_expsum=self.softmax_segm_expsum,
)
```

节选省略了之后处理多模态前缀和 R-SWA 的两段。[最后五行](#tri-ws)交出去的工作区是 `__init__` 里分配好的，每步都是同一块。

**`build` 在哪里跑很关键**：它在模型前向之外、每步只跑一次，所有层共用结果。凡是每层都一样、又不便在 kernel 里做的事都放在这里：FlashInfer 的 `plan`、FlashAttention 的调度表、FlexAttention 的掩码。

### 4. `AttentionImpl`：写 KV 和算 attention

**`__init__`**：层构造时被调，参数是固定的十个位置参数（`num_heads`、`head_size`、`scale`、`num_kv_heads`、`alibi_slopes`、`sliding_window`、`kv_cache_dtype`、`logits_soft_cap`、`attn_type`、`kv_sharing_target_layer_name`），外加模型传的额外关键字参数。把它们存成成员即可。

**`do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)`**：每层每步一次，在 `forward` 之前。

| 参数 | 形状 | 说明 |
|---|---|---|
| `layer` | | 所在的 `Attention` 层，从它身上读量化的 scale（`layer._k_scale` 等） |
| `key` | `[token 数, KV head 数, head_size]` | 本步的 K；行数可能含补齐 |
| `value` | `[token 数, KV head 数, head_size_v]` | 本步的 V |
| `kv_cache` | 逻辑形状 `[B, H, N, C]` | 这一层的 KV cache 视图 |
| `slot_mapping` | `[真实 token 数]` | 写到哪些 slot；负数跳过 |

表：do_kv_cache_update 的参数

没有返回值，结果原地写进 `kv_cache`。这个方法不在基类 `AttentionImpl` 里；后端声明了 `forward_includes_kv_cache_update = False` 就必须提供它，调用处用 `hasattr` 断言。

**`forward(layer, query, key, value, kv_cache, attn_metadata, output, output_scale=None, output_block_scale=None)`**：每层每步一次。

| 参数 | 形状 | 说明 |
|---|---|---|
| `query` | `[token 数, query head 数, head_size]` | 本步的 q |
| `key`、`value` | 同上一个方法 | KV 已经写过了，多数后端在这里不再用它们 |
| `kv_cache` | `[B, H, N, C]` | 读全部历史 |
| `attn_metadata` | | 本后端的 builder 这一步 `build` 出来的对象；显存 profiling 的试跑里是 `None` |
| `output` | `[token 数, query head 数, head_size_v]` | **预分配好的输出**，结果写进去 |
| `output_scale`、`output_block_scale` | | 只有开了「attention 输出量化融合」的编译 pass 才不为空 |

表：forward 的参数

要点有三个：

1. 只处理前 `attn_metadata.num_actual_tokens` 行，后面是补齐；
2. 结果写进 `output`，不新建张量；
3. `attn_metadata is None` 时直接 `return output.fill_(0)`，`FLASH_ATTN`、`TRITON_ATTN` 都是这么写的。

基类里还有一组默认返回 `False` 的方法（`fused_output_quant_supported`、`fused_rope_kvcache_supported`、`fused_qk_norm_rope_kvcache_supported`）和对应的 `do_*` 方法。它们是给编译期的融合 pass 用的：后端如果有一个能把「RoPE + 写 KV」合成一步的 kernel，就在这里声明并实现，pass 才会把图里的两个算子换成一个。新后端可以先不管。

### 5. 登记：`AttentionBackendEnum` 与 `register_backend`

`vllm/v1/attention/backends/registry.py` 的 `AttentionBackendEnum` 是登记表：成员名是后端的名字，值是类的完整路径，用到时才导入（`get_class()`）。树内的后端直接在枚举里加一行。树外的包不能改这个文件，用 `register_backend`：

```python title="用 register_backend 登记一个树外后端（三种写法，依据 registry.py 的文档字符串）"
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

# 写法一：占用预留的 CUSTOM 名字
@register_backend(AttentionBackendEnum.CUSTOM)
class MyBackend(AttentionBackend): ...

# 写法二：用一个新名字，枚举里会动态多出一个成员
@register_backend("MY_ATTN")
class MyBackend(AttentionBackend): ...

# 写法三：顶替一个已有的名字
@register_backend(AttentionBackendEnum.FLASH_ATTN)
class MyFlashAttn(AttentionBackend): ...
```

**说明**：

- 登记只是让名字能解析到你的类。写法一、二登记的后端**不在任何平台的优先级表里**，自动选择选不到它，要把 `AttentionConfig.backend` 指定成这个名字；`get_name()` 要返回同一个名字；
- 写法三顶替之后，优先级表里的 `FLASH_ATTN` 解析到的就是你的类，自动选择也会用它；
- 给一块新硬件做适配时走的是另一条路：写一个平台插件，在自己的 `Platform.get_attn_backend_cls` 里返回后端类的路径。选择器只认平台的返回值，这样连优先级表都由你定；
- 登记的代码要在模型构造之前执行。vLLM 启动时会加载 `vllm.general_plugins` 这个 entry point 组里的插件，把登记放在插件的入口函数里。

把前面几节合起来，一个最小后端的骨架如下。它借用现成的写入 kernel，读取留空：

```python title="一个树外 attention 后端的骨架（示意，未在 vLLM 里运行）"
# 基类都从 vllm.v1.attention.backend 导入：AttentionBackend、AttentionCGSupport、
# AttentionImpl、AttentionMetadataBuilder、AttentionType
@dataclass
class MyMetadata:
    num_actual_tokens: int
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor


class MyBuilder(AttentionMetadataBuilder[MyMetadata]):
    _cudagraph_support = AttentionCGSupport.NEVER   # 先不支持，跑通再说

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        m = common_attn_metadata
        return MyMetadata(m.num_actual_tokens, m.query_start_loc, m.seq_lens,
                          m.block_table_tensor)


class MyImpl(AttentionImpl[MyMetadata]):
    def __init__(self, num_heads, head_size, scale, num_kv_heads=None,
                 alibi_slopes=None, sliding_window=None, kv_cache_dtype="auto",
                 logits_soft_cap=None, attn_type=AttentionType.DECODER,
                 kv_sharing_target_layer_name=None):
        self.num_heads, self.head_size, self.scale = num_heads, head_size, scale
        self.num_kv_heads = num_kv_heads or num_heads
        self.kv_cache_dtype = kv_cache_dtype

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        # (B, H, N, 2D) -> 两个 (B, N, H, D) 的视图，和 FLASH_ATTN 相同的排法
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        torch.ops._C_cache_ops.reshape_and_cache_flash(
            key, value, key_cache, value_cache, slot_mapping,
            self.kv_cache_dtype, layer._k_scale, layer._v_scale,
        )

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        if attn_metadata is None:          # 显存 profiling 的试跑
            return output.fill_(0)
        n = attn_metadata.num_actual_tokens
        ...  # 调自己的 kernel：按 block_table、seq_lens 读 kv_cache，结果写进 output[:n]
        return output


@register_backend("MY_ATTN")
class MyBackend(AttentionBackend):
    forward_includes_kv_cache_update = False

    @staticmethod
    def get_name() -> str:
        return "MY_ATTN"

    @staticmethod
    def get_impl_cls():
        return MyImpl

    @staticmethod
    def get_builder_cls():
        return MyBuilder
```

`forward` 里省略的那一段，逻辑就是第三章的 `paged_attention`；真实后端把它换成一个 kernel。

### 6. `Attention` 层：先写 KV 再算

模型代码调的 `self.attn(q, k, v)` 走到 `Attention.forward`。去掉查询量化和形状整理，主干是这样：

```python title="vllm/model_executor/layers/attention/attention.py：Attention.forward 的主干（v0.35.0，节选）"
# !ref attn-out
output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
...
kv_cache_dummy_dep = None
if self.use_direct_call:
    ...
else:
    # Skip this if sharing KV cache with an earlier attention layer.
    encoded = _encode_layer_name(self.layer_name)
    if (
        not self.attn_backend.forward_includes_kv_cache_update
        and self.kv_sharing_target_layer_name is None
        and key is not None
        and value is not None
    ):
        # !ref attn-write +2
        kv_cache_dummy_dep = torch.ops.vllm.unified_kv_cache_update(
            key, value, encoded
        )
    # !ref attn-read +7
    torch.ops.vllm.unified_attention_with_output(
        query,
        key,
        value,
        output,
        encoded,
        kv_cache_dummy_dep=kv_cache_dummy_dep,
    )
return output.view(-1, hidden_size)
```

**说明**：

- 层[先分配输出](#attn-out)，再把它作为参数传下去。后端的 `forward` 只管往里写；
- [`unified_kv_cache_update`](#attn-write) 和 [`unified_attention_with_output`](#attn-read) 是两个 PyTorch 自定义算子，用 `direct_register_custom_op` 注册在 `torch.ops.vllm` 下。它们的函数体很短：前者调 `impl.do_kv_cache_update`，后者调 `impl.forward`。注册成算子，是为了让 `torch.compile` 把整个 attention 当成一个不透明的调用，不去追踪里面的 Python；怎样注册一个自定义算子见[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)；
- 两个算子的参数里**没有** `kv_cache`、`attn_metadata`、`slot_mapping`，只有一个层的名字。函数体里用 `get_attention_context(layer_name)` 从[前向上下文](# "tip: ForwardContext：model runner 每步进模型前设置的一个全局对象，里面有本步的 attn_metadata、slot_mapping 和所有 attention 层的引用。")里按名字取出这三样，每步变化的元数据不出现在算子的参数里；
- `kv_cache_dummy_dep` 是一个空张量。写 KV 的算子返回它，算 attention 的算子接收它，两者之间就有了一条数据依赖，编译器重排算子时不会把读排到写前面。**先写后读的顺序是靠这个假依赖保证的**；
- 层声明了 `forward_includes_kv_cache_update = True` 的后端不走第一个算子，要在 `forward` 里自己写 KV；
- `use_direct_call` 为真时不经过 `torch.ops`，直接调同名的两个 Python 函数。v0.35.0 里 CUDA、ROCm、CPU、XPU 四个平台的 `opaque_attention_op()` 都返回 `True`，所以都走上面的算子路径。

### 7. 时间线：启动一次，每步一轮

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：一个 attention 后端从引擎启动到每步前向被调用的顺序（vLLM v0.35.0）
flowchart TB
    subgraph BOOT["引擎启动（一次）"]
        direction TB
        S1["<b>① 构造模型</b><br/>• 每个 Attention 层调 get_attn_backend，得到后端类<br/>• 用 get_impl_cls 建出这一层的 impl"]
        S2["<b>② worker 上报</b><br/>• get_kv_cache_layer_configs：每层经 customize_spec 的 spec<br/>• get_supported_kv_cache_layouts：后端接受的布局"]
        S3["<b>③ EngineCore 定全局</b><br/>• resolve_kv_cache_layout 选一种物理布局<br/>• 按可用显存算出块数，生成 KVCacheConfig"]
        S4["<b>④ model runner 的 initialize_kv_cache</b><br/>• init_attn_backend：层分组，每组建一个 builder<br/>• 汇总各组的 CUDA Graph 支持程度，定录制模式<br/>• init_kv_cache：分配缓冲区，建每层的视图并绑定"]
        S5["<b>⑤ 录 CUDA Graph</b><br/>• 每档 batch 大小跑一遍前向<br/>• 元数据来自 build_for_cudagraph_capture"]
        S1 --> S2 --> S3 --> S4 --> S5
    end
    subgraph STEP["每步（循环）"]
        direction TB
        T1["<b>⑥ 调度</b><br/>• 定下本步跑哪些请求、各几个 token<br/>• 给要变长的请求分配新块"]
        T2["<b>⑦ prepare_attn</b><br/>• gather_block_tables：取出本步请求的块表行<br/>• compute_slot_mappings：算本步每个 token 的 slot"]
        T3["<b>⑧ build_attn_metadata</b><br/>• 填 CommonAttentionMetadata<br/>• 每组调一次 builder.build<br/>• 结果按层名放进字典"]
        T4["<b>⑨ 进模型</b><br/>• set_forward_context：元数据和 slot_mapping 进前向上下文<br/>• 整图模式下直接重放"]
        T5["<b>⑩ 每层</b><br/>• unified_kv_cache_update 调 impl.do_kv_cache_update<br/>• unified_attention_with_output 调 impl.forward"]
        T1 --> T2 --> T3 --> T4 --> T5
    end
    S5 -- "开始服务" --> T1
    T5 -. "下一步" .-> T1
```

**说明**：

- ① 在 ③ 之前：层和后端要先建出来，才报得出 spec 和能接受的布局。所以后端类的那些类方法不能依赖实例，也不能依赖 KV cache 已经存在；
- ④ 里 `init_attn_backend` 在 `init_kv_cache` 之前：builder 的 `__init__` 运行时 KV cache 还没分配，不能在里面读 `kv_cache`；
- ⑦ 的两个函数在 `vllm/v1/worker/gpu/block_table.py`，各是一个 Triton kernel。`compute_slot_mappings` 里算 slot 的那一行是 `slot_ids = block_numbers * kv_block_size + block_offsets`，和第三章的 `compute_slot_mapping` 相同；补齐的位置写 −1；
- ⑧ 在 `vllm/v1/worker/gpu/attn_utils.py` 的 `build_attn_metadata`。每个组只 `build` 一次，组里所有层在字典里指向同一个元数据对象；
- ⑩ 每层两次调用，Llama 3 8B 一步是 32 次写、32 次读，用的是同一份元数据。

### 8. CUDA Graph 对后端的约束

[CUDA Graph](# "tip: CUDA 的一个功能：把一串 kernel 调用连同它们的参数录下来，之后一次提交重放，省掉每个 kernel 单独从 CPU 发起的开销。录下来的参数包括每个张量的地址。") 把一次前向里的所有 kernel 调用录成一张图，之后每步重放。它为什么省时间见[《GPU 执行：如何让每个 Token 算得更快？》](/gpu-execution-kernels-and-graphs.html#三gpu-为什么在空转-kernel-launch-与-cuda-graph)。对 attention 后端来说，重放意味着三条约束：

**1、张量的地址和形状在录制时就定死了。** 重放时 kernel 还是去录制时的那些地址读参数。所以每步变化的东西只能**原地改写内容**，不能换一个新张量：

- `slot_mapping`、`block_table`、`query_start_loc`、`seq_lens` 都放在 model runner 预分配的缓冲区里，每步覆盖写；
- builder 自己产出的张量同样要这样。`FLASH_ATTN` 的调度表就是先算出来，再拷进一块固定的缓冲区：

```python title="vllm/v1/attention/backends/flash_attn.py：FlashAttentionMetadataBuilder._store_scheduler_metadata（v0.35.0）"
def _store_scheduler_metadata(
    self, scheduler_metadata: torch.Tensor | None
) -> torch.Tensor | None:
    if self.use_full_cuda_graph and scheduler_metadata is not None:
        n = scheduler_metadata.shape[0]
        assert self.scheduler_metadata is not None
        self.scheduler_metadata[:n] = scheduler_metadata
        # NOTE(woosuk): We should zero out the rest of the scheduler
        # metadata to guarantee the correctness. Otherwise, some thread
        # blocks may use the invalid scheduler metadata and overwrite the
        # output buffer.
        self.scheduler_metadata[n:] = 0
        return self.scheduler_metadata[:n]
    return scheduler_metadata
```

**2、batch 的大小只有录过的那几档。** 真实的 token 数落在两档之间时，model runner 把 batch 补齐到上面一档。补出来的行要对结果没有影响：

- `slot_mapping` 里补的是 −1，写入 kernel 看到负数直接返回；
- `key`、`value` 的行数是补齐后的，`slot_mapping` 的长度是真实的，写入 kernel 以后者为准；
- 补出来的请求 `seq_lens` 是 0，读取 kernel 要能处理长度为 0 的请求。

**3、`forward` 里不能有随数据变的 Python 分支，也不能把 GPU 上的值取回 CPU。** 录下来的只有 kernel 调用，Python 代码重放时不执行。凡是要看本步数据才能决定的事（FlashInfer 的 `plan`、选哪个 kernel 变体）都得挪到 `build` 里，而 `build` 在图外面、每步真的执行。

不是每个后端都能在任何 batch 下满足这三条。后端用 builder 的 `_cudagraph_support` 声明自己能到哪一级：

| 级别 | 含义 | v0.35.0 里谁声明了它 |
|---|---|---|
| `ALWAYS` | 任何 batch 都能整图重放，包括 prefill 和 decode 混在一起的 | `FLASH_ATTN`（FlashAttention 第 3、4 版）、`TRITON_ATTN`、`FLEX_ATTENTION`、`ROCM_ATTN`、`FLASHINFER_MLA` |
| `UNIFORM_BATCH` | 只有各请求本步 token 数相同的 batch 能重放 | `FLASH_ATTN`（第 2 版）、`FLASHINFER`（视硬件与配置）、`ROCM_AITER_FA`、`TRITON_MLA`、`FLASHMLA` |
| `UNIFORM_SINGLE_TOKEN_DECODE` | 只有纯 decode（每个请求 1 个 token）的 batch 能重放 | `FLASHINFER`（其余情况）、`CUTLASS_MLA` |
| `NEVER` | 不能整图重放 | 基类的默认值；`CPU_ATTN` |

表：AttentionCGSupport 的四个级别

model runner 取所有组里**最低**的一级（`get_attn_cg_support`），交给 `CompilationConfig.resolve_cudagraph_mode_and_sizes` 决定录制模式：

- 用户要的是整图（`FULL`），而最低级别不是 `ALWAYS`：降成 `FULL_AND_PIECEWISE` 或 `FULL_DECODE_ONLY`，纯 decode 的 batch 仍用整图，混合 batch 改用分段图或不用图，并打一条 warning：`CUDAGraphMode.FULL is not supported with <后端> backend (support: <级别>); setting cudagraph_mode=...`；
- 用户要的是 `FULL`，而最低级别是 `NEVER`：抛 `ValueError`，提示改用 `PIECEWISE`；
- 用户要的是 `FULL_AND_PIECEWISE` 这类组合模式，而最低级别是 `NEVER`：降成 `PIECEWISE` 或 `NONE`，打 warning。

分段图（`PIECEWISE`）模式下，attention 不在图里：图在每个 attention 处断开，attention 由 Python 直接调用。这时上面三条约束对 `forward` 都不成立，但 `forward` 里的 Python 开销每层每步都要付一次，`FlashAttentionImpl.forward` 里有一段注释专门提醒这一点：「`view` and `slice` (or `[:n]`) operations are surprisingly slow even in the case they do not invoke any GPU ops」。

`build_for_cudagraph_capture` 给后端一个机会，在录制时换一份更合适的元数据。`TRITON_ATTN` 和 `ROCM_ATTN` 都在这里把 `seq_lens` 填成 1，注释写明原因：按最大长度录，录制本身会非常慢。

### 9. 滑动窗口与 prefix caching：后端看到的输入怎样变

**滑动窗口层和全注意力层分在不同的 KV cache 组**。[滑动窗口](# "tip: sliding window attention：每个 token 只对它自己和前面 sliding_window − 1 个 token 做注意力，更早的看不到。")层只需要最后 `sliding_window` 个 token 的 K、V，更早的块可以还回去；全注意力层要留住一个请求的全部历史。两种层对块的需求不同，不能共用一张块表。vLLM 把层分成若干 **KV cache 组**（`KVCacheGroup`，`vllm/v1/kv_cache_interface.py`）：一组共用一张块表，组内的层分配策略（`ManagerConfig`）和块大小相同。`vllm/v1/core/kv_cache_planning.py` 里 `_get_kv_cache_groups_uniform_page_size` 的注释给了分组的例子：

- 10 个全注意力层、20 个滑动窗口层的模型，可以看成（1 个全注意力，2 个滑动窗口）这个模式重复 10 次，分成 3 组，每组 10 层；
- 所有组的一个块在显存里占的字节必须相同，因为块来自同一个池；
- 同一组里的层必须是同一种 attention 类型。

每一步，model runner 为每个组各建一份 `CommonAttentionMetadata`（`vllm/v1/worker/gpu/attn_utils.py` 的 `build_attn_metadata`）：`query_start_loc`、`seq_lens` 各组相同，`block_table_tensor` 和 `slot_mapping` 各组各一份。第 1 节的 `AttentionGroup` 在组内再按后端类分，每个 `AttentionGroup` 一个 builder，所以一个后端的 `build` 拿到的永远是某一个组的块表。

**窗口外的块在块表里是 0 号块**。滑动窗口组的分配器（`SlidingWindowManager`，`vllm/v1/core/single_type_kv_cache_manager.py`）每步把窗口外的整块还回去，在这个请求的块表里换成 `null_block`，也就是第二章说的 0 号块。按它的 `get_num_skipped_tokens`，窗口为 W、已算 n 个 token 时，前 $$n - (W - 1)$$ 个 token 已在窗口外。例子：块大小 4、窗口 4，一个请求已算 10 个 token，本步 decode 位置 10：

| 组 | 这个请求的块表 | 本步读哪些位置 |
|---|---|---|
| 全注意力组 | [5, 1, 6]：位置 0–3、4–7、8–11 | 0 到 10 |
| 滑动窗口组 | [0, 4, 7]：位置 0–3 的块 2 已还回去，换成 0 号块 | 7 到 10 |

表：一个请求在两个 KV cache 组里的块表（块大小 4、窗口 4、本步位置 10）

`10 - (4 - 1) = 7`，位置 0 到 6 在窗口外，其中 0 到 3 是一整块，被换掉；4 到 6 和窗口里的 7 同在一块，那一块留着。滑动窗口组的 `seq_lens` 仍是 11，不会因为还了块而变短。

这对后端有两条要求：

1. `supports_sliding_window()` 要返回真，否则 `validate_configuration` 记下 `sliding window not supported`，这个后端选不上（基类默认是假）；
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

[窗口起点](#sw-start)是 11 − 4 = 7，[从第 7 // 4 = 1 列开始读块表](#sw-first)，第 0 列的 0 号块不读。输出见本节末尾。

**prefix caching 命中时，attention 只算没命中的 token**。prefix caching 的管理在调度器一侧（见[《KV Cache：LLM Serving 的第一号内存问题》](/kv-cache-memory-core.html)），落到 attention 算子上有三条可以核实的规则：

1. **按整块命中**。块的哈希只对填满的块算（`kv_cache_utils.py` 的注释：We only hash full blocks），命中的 token 数是块大小的整数倍；
2. **最后一个 token 一定重算**。`KVCacheManager.get_computed_blocks` 把命中长度上限设成 prompt 长度减 1，因为要算出最后一个位置的 logits；又因为命中必须按块对齐，有时要重算一整块（源码注释）；
3. **命中的 token 不进本步的 query**。调度器从命中的位置开始排 token，attention 看到的这个请求是「已有 context、本步再来几个 token」，和 chunked prefill 的后一段形状相同。

例子：块大小 4，请求 A 的 prompt 有 10 个 token，占块 3、1、5；请求 B 的 prompt 也是 10 个 token，前 8 个和 A 相同。B 命中 A 的块 3、1（两整块，8 个 token），调度器再给它一块 6，本步只算位置 8、9：

| 字段 | B 这一步的值 | 和不命中时的差别 |
|---|---|---|
| `query_start_loc` | [0, 2] | 不命中时是 [0, 10] |
| `seq_lens` | [10] | 相同 |
| context_len = `seq_lens` − query 长度 | 8 | 不命中时是 0 |
| `block_table` | [[3, 1, 6]]：前两块和 A 共用 | 不命中时三块都是 B 自己的 |
| `slot_mapping` | [24, 25]（块 6 的偏移 0、1） | 不命中时 10 个 |

表：请求 B 命中两块 prefix cache 时这一步的元数据（块大小 4）

kernel 不需要为命中做任何事：它本来就按 `seq_lens` 和 `block_table` 读全部历史，按 context_len 放因果掩码。块 3、1 被两个请求的块表同时引用，读取时没有区别；写入只发生在 `slot_mapping` 指向的新 slot，不会改到共用的块。

```text title="prefix_and_window.py 在 PyTorch 2.2.2 CPU 上的输出"
== prefix caching 命中 ==
B 的元数据: block_table=[[3, 1, 6]] query_start_loc=[0, 2] seq_lens=[10]
           slot_mapping=[24, 25] context_len=8
命中后只算 2 行 与 整段 prefill 的最后 2 行: 最大误差=1.19e-07
== 滑动窗口 ==
块表 [0, 4, 7]，窗口 4，本步位置 10，读位置 7..10
按窗口读（从块表第 1 列开始）: 最大误差=0.00e+00
不按窗口读（整张块表）      : 最大误差=1.00e+02
```

**说明**：

- prefix caching：命中后只算 2 行的结果，和 B 不命中、10 个 token 整段 prefill 时的最后 2 行相差 $$10^{-7}$$ 量级，是 float32 计算顺序不同的舍入差；
- 滑动窗口：按窗口读和「连续历史上只取位置 7 到 10」逐位相同；不管窗口的那一种把 0 号块里的 100 当成了位置 0 到 3 的 K、V，误差是 100。最小实现是直接不读窗口外的块；真实 kernel 的做法各有不同，但窗口外的位置都不能进 softmax。

## 七、测试与验收

### 1. 正确性：和连续历史上的参考实现比

`tests/v1/attention/test_attention_backends.py` 是普通 attention 后端的正确性测试，做法和第三章的对照是同一个思路：

1. 为每个请求随机生成完整的 Q、K、V；
2. 参考结果：在**连续**的 K、V 上，用 PyTorch 的 `flex_attention` 加一个因果掩码算出；
3. 把每个请求的历史 K、V 预先写进一块分页的 KV cache，块号打乱（`randomize_blocks=True`）；
4. 用被测后端的 builder `build` 出元数据，把本步的 q、k、v 交给 impl 的 `forward`；
5. `torch.testing.assert_close(backend_output, sdpa_output, rtol=rtol, atol=atol)`。

| 项目 | 值 |
|---|---|
| 被测后端 | `FLASH_ATTN`、`FLASHINFER`、`FLEX_ATTENTION`、`TRITON_ATTN` |
| batch 形状 | `BATCH_SPECS` 里的十几种，从 `small_decode`（两个请求，长 32 和 40，各 1 个新 token）到 `large_decode`（32 个请求，各长 2048） |
| 容忍度 | 默认 `atol=1e-2`、`rtol=1e-2`；KV cache 是 FP8 时放宽到 `atol` 不小于 6e-2、`rtol` 不小于 1e-1 |
| 其他参数 | 张量并行 1、2、4；KV cache 数据类型 `auto`、`fp8`、`fp8_e4m3` |

表：test_causal_backend_correctness 的配置

容忍度比逐元素算子的测试宽。可以这么理解：各后端内部的计算顺序不同（分块的大小、softmax 分几段再合并），低精度下累加顺序不同，结果就有可见的差别。MLA 后端有同样结构的 `test_mla_backends.py`。

### 2. 选择逻辑

`tests/kernels/attention/test_attention_selector.py` 不跑 kernel，只测选择：把 `current_platform` 换成某个平台类，调 `get_attn_backend`，断言返回的后端名字。第五章用到的 `test_fp32_fallback` 在这里；另有 `test_invalid_backend`（名字不存在时抛 `ValueError`）、`test_auto_backend_string`（`auto` 等于不指定）等。写新后端时，如果改了优先级表，要在这里加用例。

### 3. 写入 kernel

`tests/kernels/attention/test_cache.py` 单独测写入：`test_reshape_and_cache_flash` 对 CUDA 和 Triton 两个实现、NHD 和 HND 两种布局分别跑，期望值是用 Python 循环按 `slot_mapping` 逐个 token 写出来的一份拷贝，不量化时要求逐元素相等（`assert_close` 的默认容忍度），FP8 时先反量化再比（`atol=0.001`、`rtol=0.1`）。`test_concat_and_cache_mla` 对 MLA 的写入做同样的事。

同一个目录下还有各 kernel 自己的测试：`test_flash_attn.py`、`test_triton_unified_attention.py`、`test_cpu_attn.py`、`test_flashinfer.py` 等。v0.35.0 里 `tests/kernels/attention/` 有 74 个文件，`tests/v1/attention/` 有 81 个文件。

### 4. 确认运行时选中了谁

| 看什么 | 在哪里 |
|---|---|
| 选中的后端 | debug 级日志：`Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', ...].` |
| 被拒的后端与原因 | debug 级日志：`Some attention backends are not valid for cuda with AttentionSelectorConfig(...). Reasons: {...}.` |
| 物理布局 | info 级日志：`Using LBNHC KV cache layout.` |
| 某一层实际用的实现类 | 打印模型：`Attention` 层的 `extra_repr` 里有 `backend=FlashAttentionImpl` |
| CUDA Graph 模式被降级 | warning 级日志，见第六章第 8 节 |

表：确认 attention 后端选择结果的几个位置

CUDA 上选中后端的那条日志是 debug 级，默认看不到。要确认时把日志级别调到 debug，或者直接打印模型。

一个新后端的验收清单：

1. 写入：按 `slot_mapping` 写完后，逐 slot 和期望值相等；补齐的 −1 没有写任何地方；
2. 正确性：纯 decode、纯 prefill、混合 batch 三种形状下，和连续历史上的参考实现在容忍度内一致；块号打乱时仍然一致；
3. 声明：`validate_configuration` 对自己不支持的配置能说出原因；
4. 选择：指定名字时能选中；不该选中时不被选中；
5. CUDA Graph：声明的级别和实际一致。整图模式下连续跑若干步不同长度的 batch，结果和不开图时相同。

## 八、本文小结

- **算什么**：一步 attention 是本步的 q 对这个请求全部历史的 K、V 做「点积、缩放、softmax、加权求和」。历史的 K、V 不随后来的 token 变，所以存进 KV cache；请求长度不定，所以 KV cache 分页。
- **四样东西**：一块形状约定好的显存、按 `slot_mapping` 写的函数、按 `block_table` 读并计算的 kernel、每步的元数据。它们两两之间有约定，所以绑成一个后端，要换一起换。
- **v0.35.0 的约定**：每层的 KV cache 是一块共享缓冲区上的视图，逻辑形状固定为 `[B, H, N, C]`，物理布局是六种之一，全模型统一。后端通过 `customize_spec`、`supported_kv_cache_layouts`、`get_supported_kernel_block_sizes` 提要求。
- **GPU 上的读取 kernel**：不先把历史拷成连续的一份，而是在 kernel 里查 `block_table` 得到物理块号、按三个步长算地址，一页一页地读 K、V，用 online softmax 累加；GQA 靠 `h // GROUP` 选 KV head，不复制数据；最后一页用掩码盖住超出 `seq_len` 的位置，`seq_len` 为 0 的补齐请求输出 0。第三章的 Triton kernel 一个 program 负责（请求，query head），vLLM 的 `kernel_unified_attention` 一个 program 负责一整组 query head，同一页 K、V 只读一次。
- **现有后端的差别**：`FLASH_ATTN`、`TRITON_ATTN`、`FLEX_ATTENTION` 把 K、V 拼在最后一维；`CPU_ATTN` 每个 head 里 K、V 各一段；`ROCM_ATTN` 把 K、V 拆成两个平面；MLA 只存一个潜向量。读取上，`FLASH_ATTN` 和 `TRITON_ATTN` 一个 kernel 管 prefill 和 decode，`FLASHINFER`、`ROCM_ATTN`、MLA 分两条路。元数据上，FlashInfer 要压缩行格式的块号表并提前 `plan`，FlexAttention 要掩码。
- **怎么选**：层构造时，平台给优先级表，每个后端的 `validate_configuration` 说行不行，全部检查后取最靠前的。H100 上默认 `FLASH_ATTN`，B200 上默认 `FLASHINFER`。一个都不合格，或者指定的不合格，都是 `ValueError`，没有兜底。
- **接进引擎**：`AttentionBackend`（声明）、`AttentionMetadataBuilder`（每步一次 `build`）、`AttentionImpl`（每层每步一次 `do_kv_cache_update` 和 `forward`）。`Attention` 层用两个自定义算子和一个假依赖保证先写后读。
- **CUDA Graph**：每步变化的张量只能原地改写；补齐的行不能影响结果；看数据才能定的事放进 `build`。后端用 `_cudagraph_support` 声明能到哪一级，全模型取最低的。
- **FP8 与 NVFP4 KV cache**：按张量的 `k_scale`、`v_scale` 是静态的，来自 checkpoint，没有就取 1.0（数值小的层误差会大很多）；按 KV head 的只有 `FLASH_ATTN` 支持，按 token 按 head 的只有 `TRITON_ATTN`，后者是写入时现算的。读取有两种做法：读入时乘 scale 反量化（`TRITON_MLA`，Q 不是 FP8 时的 `TRITON_ATTN`），或者 Q 也量化成 FP8、把 scale 并进分数和输出（`FLASH_ATTN`、CUDA 上的 `TRITON_ATTN`、`FLASHMLA`、`FLASHINFER_MLA`，以及 Q 是 FP8 时的 `FLASHINFER`）。NVFP4 KV cache 只有 `FLASHINFER` 支持。
- **优先级的依据**：能在源码里找到的原因大多是「某个后端在某代硬件上不合格」：T4 上 `FLASH_ATTN` 要 8.0 起、`FLASHINFER` 因为一个已知问题把下限提到 8.0，于是落到 `TRITON_ATTN`；12.x 上 dense MLA 只有 `TRITON_MLA` 合格。H100 上两者都合格时的先后没有注释，见[第五章第 8 节](#8-优先级为什么这么排)。
- **滑动窗口与 prefix caching**：滑动窗口层和全注意力层分在不同的 KV cache 组，每组一张块表、一份 `slot_mapping`，`query_start_loc` 和 `seq_lens` 共用；窗口外的块在块表里换成 0 号块，kernel 必须按窗口算。prefix caching 按整块命中、最后一个 token 一定重算；命中的 token 不进本步的 query，attention 看到的是「已有 context、再来几个 token」，块表前几列和别的请求共用。

**落地顺序**（自己写一个后端时）：

1. 先定 KV 的排法：能沿用「K、V 拼在最后一维」就沿用，写入可以直接用 `reshape_and_cache_flash`；
2. 写 `do_kv_cache_update` 和它的测试；
3. 写读取 kernel 和 `forward`，用连续历史上的参考实现对照，先过纯 decode，再过 prefill 和混合 batch；
4. 写 builder，先把公共字段原样搬过去，`_cudagraph_support` 先设 `NEVER`；
5. 写 `AttentionBackend` 的声明，登记，用 `--attention-backend` 指定着跑通一个小模型；
6. 再处理 CUDA Graph：把 `forward` 里的分配和分支挪进 `build`，逐级提高声明的级别；
7. 最后才考虑进优先级表、加量化、加融合。

**配套代码**：`ai-learning-labs` 仓库的 `operator-development/attention-backend/` 下有五个脚本，`paged_attention.py`（第二、三章）、`kv_layouts.py`（第四章第 1 节）、`fp8_kv_cache.py`（第四章第 10 节）和 `prefix_and_window.py`（第六章第 9 节）只依赖 PyTorch，CPU 上即可运行；`triton_paged_decode.py`（第三章第 6 节）要装 Triton 3.8 以上，有 NVIDIA 显卡时直接运行，没有时用 `TRITON_INTERPRET=1` 在 CPU 上解释执行。本文涉及的真实后端里，`CPU_ATTN` 可以在没有 GPU 的机器上跑；`FLASH_ATTN`、`FLASHINFER`、各 MLA 后端需要 NVIDIA 显卡，`ROCM_ATTN` 需要 AMD 显卡。

## 九、自测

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

5. 在一台没装 FlashInfer 的 H100 机器上启动 Llama 3 8B，不指定后端，会选中哪个？如果加上 `--attention-backend FLASHINFER` 呢？

   <details markdown="1"><summary>答案</summary>
   不指定：选中 `FLASH_ATTN`。它在表里排第一而且合格；`FLASHINFER` 导入失败，只是在被拒原因里多一条 `ImportError`，不影响结果。指定 `FLASHINFER`：导入失败，抛 `ValueError: Selected backend AttentionBackendEnum.FLASHINFER is not valid for this configuration. Reason: [ImportError: ...]`，不会退回自动选择。
   </details>

6. 一个后端的 `get_supported_head_sizes` 返回 `[64, 128]`，`supported_dtypes` 是 fp16、bf16，其他都用基类默认值。它能被选来跑一个带滑动窗口的层吗？

   <details markdown="1"><summary>答案</summary>
   不能。基类的 `supports_sliding_window` 默认返回 `False`，`validate_configuration` 会记下 `sliding window not supported`。要支持就得覆盖这个方法，并在读取 kernel 里真的实现窗口。
   </details>

7. `builder.build` 和 `impl.forward` 在 Llama 3 8B 的一步里各被调几次？FlashInfer 的 `plan` 应该放在哪个里面，为什么？

   <details markdown="1"><summary>答案</summary>
   `build` 一次（32 层是同一个组），`forward` 32 次。`plan` 放在 `build` 里：它的结果 32 层通用，放进 `forward` 会重复做 32 次；而且它要看本步的数据、有 CPU 上的逻辑，整图 CUDA Graph 重放时 `forward` 里的 Python 不会执行。
   </details>

8. 一个模型有两组 attention 层，一组用的后端声明 `ALWAYS`，另一组声明 `UNIFORM_SINGLE_TOKEN_DECODE`。用户要求 `FULL` 模式的 CUDA Graph，结果是什么？

   <details markdown="1"><summary>答案</summary>
   全模型取最低级别 `UNIFORM_SINGLE_TOKEN_DECODE`。它不是 `ALWAYS`，也不是 `NEVER`，所以不报错：模式被降成 `FULL_AND_PIECEWISE` 或 `FULL_DECODE_ONLY`，并打一条 warning。纯 decode 的 batch 用整图，prefill 和 decode 混合的 batch 用分段图或不用图。
   </details>

9. `k_scale` = 0.5，一个 K 值是 −3.3，写进 FP8 E4M3 的 KV cache 存下的是哪个数？读回来是多少？（E4M3 在 4 到 8 之间的间隔是 0.5）

   <details markdown="1"><summary>答案</summary>
   −3.3 ÷ 0.5 = −6.6，落在 4 到 8 之间，相邻的可表示数是 −6.5 和 −7，−6.5 更近，存 −6.5。读回 −6.5 × 0.5 = −3.25，误差 0.05。
   </details>

10. 一个 FP8 checkpoint 没带 `k_scale`、`v_scale`，用 `--kv-cache-dtype fp8` 启动。KV cache 用的 scale 是多少？在 A100 上会选到 `FLASH_ATTN` 吗？

    <details markdown="1"><summary>答案</summary>
    scale 取 1.0，启动时打一条「Using KV cache scaling factor 1.0 for fp8_e4m3」的告警。A100 上不会选到 `FLASH_ATTN`：它的 FP8 KV cache 只在 Hopper 的 FlashAttention 第 3 版（第 4 版限 head 512）和 Blackwell 的第 4 版上可用，A100 用的是第 2 版，`supports_kv_cache_dtype` 返回假，选择继续往下走。
    </details>

11. 块大小 16，请求 B 的 prompt 有 40 个 token，前 32 个和一个已缓存的请求完全相同。B 的第一步 `query_start_loc`、`seq_lens`、`slot_mapping` 的长度各是多少？如果 B 的 prompt 正好是那 32 个 token，命中几个？

    <details markdown="1"><summary>答案</summary>
    命中两整块、32 个 token，本步只算 8 个：`query_start_loc` 是 [0, 8]，`seq_lens` 是 [40]，`slot_mapping` 长度 8。prompt 正好 32 个 token 时，命中上限是 32 − 1 = 31，按块对齐只能命中 1 块、16 个 token，后 16 个（包括最后一个）重算。
    </details>

12. 第三章第 6 节的 decode kernel 里，请求的 `seq_len` 是 9、`block_size` 是 4。这个 program 循环几次？最后一次的 `valid` 是什么？如果把 `out = acc / tl.where(l > 0, l, 1.0)` 改成 `out = acc / l`，`seq_len` 为 0 的补齐请求会输出什么？

   <details markdown="1"><summary>答案</summary>
   循环 $$\lceil 9 / 4 \rceil = 3$$ 次；最后一次是第 2 页，位置 8 到 11，`valid` 是 [是, 否, 否, 否]，只有位置 8 有效。改成 `acc / l` 后，`seq_len` 为 0 时循环一次不跑，`acc`、`l` 都是 0，输出 0 ÷ 0 = NaN。
   </details>

[^q0]: 因为 attention 的 kernel 读的是一块跨步存在、由别的调用写好的显存，它对这块显存有四方面的假设，换 kernel 时这些假设都会变。一，形状与布局：K、V 是拼在一个格子里（`FLASH_ATTN`）、每个 head 内各一段（`CPU_ATTN`）、各一个平面（`ROCM_ATTN`），还是只有一个潜向量（MLA）；块内先排 token 还是先排 head；一块能放几个 token。二，写入函数：必须按读取 kernel 认的排法写。三，每步的元数据：FlashAttention 要调度表，FlashInfer 要压缩行格式的块号表和提前 `plan` 好的 wrapper，FlexAttention 要掩码。四，对 CUDA Graph 的支持程度。KV cache 启动时按选中后端的要求分配一次，运行中不能改，所以后端在层构造时选定，整个进程不换。详见[第三章第 5 节](#三自己实现一个带分页-kv-cache-的-attention)和[第四章第 9 节](#四现有后端各是怎么做的)。

[^q1]: 三个类。`AttentionBackend` 的子类只有类方法：`get_name`、`get_impl_cls`、`get_builder_cls` 必须实现，其余是能力声明（数据类型、head 维数、块大小、各项特性）和对 KV cache 形状的要求（`customize_spec`、`supported_kv_cache_layouts`），在层构造时的选择和启动时的 KV cache 规划里被调。`AttentionMetadataBuilder` 的子类每组层一个实例，启动时构造并预分配缓冲区，每步在模型前向之前被调一次 `build`，把 `CommonAttentionMetadata` 加工成本后端的元数据；录 CUDA Graph 时被调 `build_for_cudagraph_capture`。`AttentionImpl` 的子类每层一个实例，层构造时创建，每步被调一次 `do_kv_cache_update`（按 `slot_mapping` 把本步的 K、V 原地写进 `kv_cache`）和一次 `forward`（读 `kv_cache`，结果写进预分配的 `output`）。详见[第六章](#六接进-vllm一个后端的三个类)。
