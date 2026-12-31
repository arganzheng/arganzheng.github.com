---
layout: post
series: operator-development
title: "算子开发（09）：线性注意力与 SSM（下）——状态的存放、回退与接入"
subtitle: "Linear Attention and SSM Operators, Part 2: Where the State Lives, How to Roll It Back, and Adding a Layer to vLLM"
date: 2026-08-24 12:00:00
tags: [Operator, vLLM, Mamba, Linear-Attention, SSM, KV-Cache, Prefix-Caching, Speculative-Decoding, AI-Infra]
catalog: true
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《线性注意力与 SSM（上）——递推式与 prefill、decode 两套 kernel》](/linear-attention-and-ssm-prefill-and-decode-kernels.html)讲了这类层怎样算：每个请求有一份定长的状态，每来一个 token 就读出来、衰减、写入新内容、再写回去；prefill 按块算，decode 一次一步，两套 kernel 读写同一个槽位。

kernel 会算了，状态还没有着落。普通 attention 的 KV cache 是**追加**写的：第 8 个 token 的 K、V 一直在原处，要从那里接着算，只读前 8 个就行。这类层的状态是**覆盖**写的，算完第 9 个 token，「算完第 8 个时」的状态就没了。可是推理引擎里有两件事要回到过去：[prefix caching](# "tip: 多个请求有相同的开头（如同一段 system prompt）时，后来的请求直接复用先来的请求算好的缓存，从相同部分的末尾接着算。") 要从两个请求相同开头的末尾接着算，[投机解码](# "tip: 先用一个小模型或额外的头一次猜出 K 个 token，再让大模型一步验证这 K 个 token，接受前面猜对的那几个。")要在猜错时退回去。

本文的核心问题是：

> **这类层和 attention 后端一样要连「状态布局 + 每步元数据」一起交，它们差在哪里？[^q0] 状态大小固定，KV cache 却随序列增长，两种东西怎样放进同一个显存池？[^q1] 状态每步都被覆盖，prefix caching 和投机解码要回到过去的某个时刻，怎么办？[^q2]**

读完本文，应该能算出一个混合模型里状态占多少显存、块大小为什么是那个数，说得出三种回退办法各多存什么，并知道把一种新的这类层接进 vLLM 要实现哪些方法、怎样验收。

## 一、总览

### 1. 本文用到上篇的两样东西

| 上篇的结论 | 内容 | 本文哪里用到 |
|---|---|---|
| [两份状态](/linear-attention-and-ssm-prefill-and-decode-kernels.html#4-短卷积与-conv_state) | 一个请求在一个 GDN 层有 conv_state（最近 3 个卷积输入）和 ssm_state（每个 value head 一个 $$d_v \times d_k$$ 的矩阵），大小都和序列长度无关 | [第二章](#二状态放在哪) |
| [按槽位读、改、写回](/linear-attention-and-ssm-prefill-and-decode-kernels.html#1-读槽位更新写回) | decode 每步从 `state[slot]` 读出、更新、原地写回；prefill 只在最后把末状态写进槽位；槽位号由外面传进来，0 号是空槽位 | [第三](#三怎样回到过去的状态)、[四章](#四接进-vllm) |

表：本文用到上篇的两样东西

### 2. 本篇主线

本篇跟着一份状态走：先看它放在哪，再看被覆盖以后怎样找回来，最后看引擎怎样分配、传递和验收。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：下篇主线：状态放在哪、怎样回到过去、怎样接进引擎
flowchart TB
    C2["<b>状态放在哪（第二章）</b><br/>• 一个请求的状态有多少字节<br/>• 每种层一个槽位的形状<br/>• 和 KV cache 共用块池：页怎样对齐到 576 个 token"]
    C3["<b>怎样回到过去的状态（第三章）</b><br/>• prefix caching：在块边界存快照<br/>• 投机解码：每个草稿 token 一个槽位<br/>• ReplaySSM：检查点加重放"]
    C4["<b>接进 vLLM（第四章）</b><br/>• 和 attention 后端对照：只有两个类<br/>• 层要实现的方法、每步的元数据<br/>• CUDA Graph、加一种新层的清单"]
    C5["<b>测试与验收（第五章）</b><br/>• 和逐 token 递推比、容忍度<br/>• 确认选中了哪个 kernel"]
    C2 -- "每步原地覆盖，旧状态就没了" --> C3
    C3 -- "这些槽位由引擎分配、传给 kernel" --> C4
    C4 -- "写完怎样验" --> C5
    classDef c fill:#e8f5e9,stroke:#2e7d32
    class C2,C3,C4,C5 c
```

**说明**：

- **放在哪**：先算一个请求占多少字节，再看它怎样和 KV cache 共用一个块池，页为什么要对齐到 576 个 token（[第二章](#二状态放在哪)）；
- **回到过去**：三种办法各多存什么、能回到哪里（[第三章](#三怎样回到过去的状态)）；
- **接进引擎**：后端只有两个类，计算写在层里；层要实现的方法、每步的元数据、CUDA Graph 的约束（[第四章](#四接进-vllm)）；
- **验收**：和谁比、容忍度多大、怎样确认选中了哪个 kernel（[第五章](#五测试与验收)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 状态放在哪 | 一个请求占多少字节<br/>每种层一个槽位的形状<br/>和 KV cache 共用块池：一页装什么、占几块、怎样对齐、怎样分组 |
| 三 | 怎样回到过去的状态 | prefix caching<br/>投机解码<br/>ReplaySSM：记什么、怎样重建、何时写回、省了多少、有哪些限制<br/>三种办法对比 |
| 四 | 接进 vLLM | 和 attention 后端对照<br/>层要实现的方法<br/>每步的元数据<br/>CUDA Graph<br/>加一种新层的清单 |
| 五 | 测试与验收 | 和逐 token 递推比<br/>测试文件<br/>确认选中了哪个 kernel |
| 六 | 本文小结 | 本篇<br/>两篇合起来 |
| 七 | 自测 | 9 道题 |

表：本文的章节安排

**两个例子**和上篇相同：

- **小例子**：5 个请求、7 个 token。R1 到 R4 在 decode，各 1 个 token；R0 在 prefill，有 3 个 token（t0、t1、t2）。状态是 2 × 2 的矩阵，处理完三个 token 后依次是

  $$
  S_1 = \begin{bmatrix}1&0\\0&0\end{bmatrix},\qquad
  S_2 = \begin{bmatrix}0.5&0\\0&2\end{bmatrix},\qquad
  S_3 = \begin{bmatrix}3.25&1\\3&2\end{bmatrix}
  $$

- **真实尺寸**：Qwen3-Next-80B-A3B，48 层，每 4 层 1 层 attention，即 36 层 GDN、12 层 attention；GDN 层 16 个 key head、32 个 value head，head 维都是 128，卷积宽 4；attention 层 2 个 KV head，head 维 256；bf16（取自[官方配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/raw/main/config.json)）。

## 二、状态放在哪

### 1. 一个请求的状态有多少字节

![一层里一个请求：attention 的 KV 与 GDN 的状态各占多少](/img/in-post/linear-attention-and-ssm-operators-state-vs-kv.svg)

一个 GDN 层、一个请求、bf16、[TP](# "tip: Tensor Parallelism，张量并行：把一层按 head 切到多张卡上，每张卡只存自己那几个 head 的权重和状态。") = 1：

- **conv_state**：最近 3 个卷积输入。q、k、v 拼在一起过卷积，一共 $$128 \times 16 \times 2 + 128 \times 32 = 8192$$ 个通道，$$3 \times 8192 \times 2 = 49{,}152$$ 字节；
- **ssm_state**：32 个 value head，各一个 $$128 \times 128$$ 的矩阵，$$32 \times 128 \times 128 \times 2 = 1{,}048{,}576$$ 字节，正好 1 MiB；
- **合计** 1,097,728 字节，约 1.05 MiB。一个 attention 层每个 token 的 K、V 是 $$2 \times 2 \times 256 \times 2 = 2048$$ 字节，所以一个 GDN 层的状态相当于 536 个 token 的 KV。

把 36 层加起来，和不同长度的 KV 比：

```python title="一个 GDN 层的状态字节数，和一个 attention 层每 token 的 KV 比"
BF16 = 2
layers, full_interval = 48, 4
n_full = layers // full_interval            # 12 层 full attention
n_gdn = layers - n_full                     # 36 层 GDN
nk, nv, dk, dv, conv_k = 16, 32, 128, 128, 4
kv_heads, head_dim = 2, 256

# 一个 GDN 层的两份状态
conv_dim = dk * nk * 2 + dv * nv            # q、k、v 三段拼在一起过卷积
conv_shape = (conv_k - 1, conv_dim)         # 默认 SD 布局：[width-1, dim]
ssm_shape = (nv, dv, dk)                    # [value head, V, K]
conv_bytes = (conv_k - 1) * conv_dim * BF16
ssm_bytes = nv * dv * dk * BF16
page = conv_bytes + ssm_bytes
print(f"conv_state {conv_shape}: {conv_bytes:,} B")
print(f"ssm_state  {ssm_shape}: {ssm_bytes:,} B")
print(f"一个 GDN 层一个请求：{page:,} B = {page / 2**20:.3f} MiB")
print(f"36 层 GDN 一个请求：{n_gdn * page:,} B = {n_gdn * page / 2**20:.2f} MiB，与序列长度无关")

# 同样一个 attention 层每个 token 的 KV
kv_per_tok = 2 * kv_heads * head_dim * BF16
print(f"一个 attention 层每 token 的 KV：{kv_per_tok:,} B")
print(f"一个 GDN 层的状态 = 一个 attention 层 {page / kv_per_tok:.0f} 个 token 的 KV")
print()
print(f"{'上下文':>8} {'12 层 KV':>12} {'36 层 GDN 状态':>14} {'若 48 层全是 attention':>22}")
for ctx in (1024, 4096, 32768, 262144):
    kv12 = n_full * kv_per_tok * ctx
    kv48 = layers * kv_per_tok * ctx
    print(f"{ctx:>8} {kv12 / 2**20:>9.0f} MiB {n_gdn * page / 2**20:>11.1f} MiB {kv48 / 2**20:>19.0f} MiB")
```

```text title="Python 3.12 上的输出"
conv_state (3, 8192): 49,152 B
ssm_state  (32, 128, 128): 1,048,576 B
一个 GDN 层一个请求：1,097,728 B = 1.047 MiB
36 层 GDN 一个请求：39,518,208 B = 37.69 MiB，与序列长度无关
一个 attention 层每 token 的 KV：2,048 B
一个 GDN 层的状态 = 一个 attention 层 536 个 token 的 KV

     上下文      12 层 KV    36 层 GDN 状态     若 48 层全是 attention
    1024        24 MiB        37.7 MiB                  96 MiB
    4096        96 MiB        37.7 MiB                 384 MiB
   32768       768 MiB        37.7 MiB                3072 MiB
  262144      6144 MiB        37.7 MiB               24576 MiB
```

**说明**：

- 一个 attention 层每 token 的 KV 是 K、V 各 $$2 \times 256$$ 个 bf16，2048 字节；一个 GDN 层的状态相当于 536 个 token 的 KV。短请求（几百个 token）上 GDN 状态反而比 KV 大，过了几千个 token 才明显省；
- 36 层 GDN 的状态和上下文长度无关，一直是 37.7 MiB；随上下文增长的只剩 12 层 attention 的 KV，是 48 层全 attention 的 1/4；
- ssm_state 占一个 GDN 层状态的 95.5%。它的数据类型默认跟模型一致（bf16），可以用 `--mamba-ssm-cache-dtype float32` 单独改成 fp32，那时 ssm_state 翻倍。

### 2. 每种层一个槽位的形状

GDN 有两份状态，别的层不一定。每种层的形状都由 `MambaStateShapeCalculator`（`mamba_utils.py`）给出，TP 切分时按 head 切：

| 层 | 状态 | 每个槽位的形状 | 默认数据类型 |
|---|---|---|---|
| GDN（`QwenGatedDeltaNetAttention`） | conv_state<br/>ssm_state | `[w − 1 + K, 2·n_k·d_k + n_v·d_v]`<br/>`[n_v, d_v, d_k]` | 模型的数据类型；ssm_state 可单独设 |
| Mamba2（`MambaMixer2`） | conv_state<br/>ssm_state | `[w − 1 + K, intermediate + 2·groups·d_state]`<br/>`[heads, head_dim, d_state]` | 同上 |
| Lightning（`BailingMoELinearAttention`） | 状态 | `[heads, head_dim, head_dim]` | 模型的数据类型 |
| 短卷积（`ShortConv`） | conv_state | `[w − 1 + K, dim]` | 同上 |

表：各类层每个槽位的状态形状（TP 切分前；K 是投机解码的草稿 token 数，不开时为 0；conv_state 为默认的 SD 布局）

### 3. 和 KV cache 共用一个块池

#### 3.1 一页里装什么

这些状态不单独分配显存，而是和 attention 的 K、V 放在同一个 KV cache 池里：一个层的一个状态槽位就是池里的一页，槽位号就是块号。Qwen3-Next 的情况是：

![混合模型里同一块显存装两种东西：attention 的 K、V 与 GDN 的定长状态](/img/in-post/linear-attention-and-ssm-operators-state-layout.svg)

**说明**：

- KV cache 默认的 [LBNHC](# "tip: KV cache 的一种物理布局，维度依次是层、块、token、head、通道：每层一段连续显存，层内按块排，块内先排 token 再排 head。") 布局下，每层（这里是「每组里的第 l 层」）一段连续显存，段内按块号排成一页一页；
- 块号此刻归哪个组，这一页就按那个组的方式解读：归 attention 组时是 576 个 token 的 K、V，归 GDN 组时是一个请求的 conv_state + ssm_state，后面补零到和 attention 页一样大；
- 建 KV cache 之后，层把自己的一页看成字节数组，按 `get_state_shape()`、`get_state_dtype()` 依次切出 conv_state、ssm_state 两个视图（`MambaBase.bind_kv_cache`）。层里的 `self.kv_cache[0]`、`self.kv_cache[1]` 就是这两个视图，形状是 `[num_blocks, …]`，第一维的下标就是块号，也就是状态槽位号。

#### 3.2 一个请求占几块

层用 `MambaSpec` 上报需求：每份状态的形状和类型，页大小是各份字节数之和（每份按 `state_alignment` 对齐）。分配由 `MambaManager` 管：

| 配置 | `mamba_block_size` | 一个请求同时占几块 | 依据 |
|---|---|---|---|
| 不开 prefix caching | `max_model_len` | $$1 + K$$ | `models/config.py`<br/>`single_type_kv_cache_manager.py` |
| 开 prefix caching | 等于 attention 的 `block_size` | 最多 $$2 + K + 1$$（多出的 1 块给 prefill 检查点，层能导出检查点时才有） | ^^ |

表：一个请求在一个 Mamba 组里占几块（K 是投机解码的草稿 token 数）

不开 prefix caching 时，一块代表整个序列，请求从头到尾就用这一块，块号不变，每步原地改写。开了以后为什么要多占几块，见[第三章第 1 节](#1-prefix-caching按块边界留状态快照)。

#### 3.3 页怎样对齐到 576 个 token

所有 KV cache 组共用一个块池、一套块号，同一个块号在不同组里占同样多的字节，这要求各组的页一样大（[《KV Cache：LLM Serving 的第一号内存问题》的「分组」](/kv-cache-memory-core.html#2-分组kv-cache-group-与页大小统一)一节讲了这套分组）。

两种页的大小由不同的东西决定：

- GDN 的页由状态形状定死，1,097,728 字节，改不了；
- attention 的页等于 `block_size` 乘每个 token 的 2048 字节，`block_size` 可以调。

所以只能调 `block_size`。它要是 64 的整数倍（默认的块大小就是 64），每次加 64 个 token，加到一页装得下 GDN 的状态为止：

$$
\Big\lceil \frac{1{,}097{,}728}{64 \times 2048} \Big\rceil = \lceil 8.375 \rceil = 9,\qquad 9 \times 64 = 576
$$

![attention 的页每次加 64 个 token，加到装得下一份 GDN 状态为止](/img/in-post/linear-attention-and-ssm-state-and-integration-page-align.svg)

- 512 个 token 的页是 1,048,576 字节，正好装下 ssm_state，还差 conv_state；
- 576 个 token 的页是 1,179,648 字节，够了。GDN 的页再补 81,920 字节，两边一样大，浪费 7.46%。

源码就是这个算式，平台在启动时做一次：

```python title="vllm/platforms/interface.py：Platform._align_hybrid_block_size（v0.35.0，节选）"
# Use minimum block size that satisfies both backend alignment and
# mamba page size compatibility
attn_block_size = kernel_block_alignment_size * cdiv(
    mamba_page_size,
    kernel_block_alignment_size * attn_page_size_1_token,
)
attn_block_size = backend_block_alignment * cdiv(
    attn_block_size, backend_block_alignment
)
...
if cache_config.block_size < attn_block_size:
    cache_config.block_size = attn_block_size
...
# Pad mamba page size to exactly match attention page size
attn_page_size = cache_config.block_size * attn_page_size_1_token
...
    cache_config.mamba_page_size_padded = attn_page_size
```

`kernel_block_alignment_size` 是「attention kernel 要求的最小块」和当前 `block_size` 里较大的一个，这里是 max(16, 64) = 64。照公式算一遍：

```python title="照 _align_hybrid_block_size 的公式算 Qwen3-Next 的块大小（接上一段代码）"
from math import ceil
# 混合模型的块大小：让 attention 的一页装得下一个 GDN 页（_align_hybrid_block_size）
default_block, kernel_min = 64, 16          # CacheConfig.DEFAULT_BLOCK_SIZE；FLASH_ATTN 是 MultipleOf(16)
align = max(kernel_min, default_block)
attn_block = align * ceil(page / (align * kv_per_tok))
padded = attn_block * kv_per_tok
print()
print(f"attention 块大小调到 {attn_block} 个 token，一页 {padded:,} B；"
      f"GDN 页补齐 {100 * (padded - page) / page:.2f}%")
```

```text title="Python 3.12 上的输出"
attention 块大小调到 576 个 token，一页 1,179,648 B；GDN 页补齐 7.46%
```

块变大有代价：prefix caching 默认按整块命中，两个请求相同的开头不到 576 个 token 就用不上缓存。要更细，可以用 `--prefix-match-unit` 把匹配单位调小。

#### 3.4 怎样分组

36 层 GDN、12 层 attention，按「每组层数相同」切成 4 组：attention 1 组、GDN 3 组，各 12 层。显存是一整块，4 个组从第 0 字节起重叠着看它；一个块号同一时刻只归一个组，所以重叠是安全的。3.1 的图画的就是这个。

三个 GDN 组的元数据只差块表。GDN 的 builder 声明了 `supports_update_block_table`：第一组 `build`，后两组只调 `update_block_table` 换掉 `state_indices`。

> [!NOTE] 源码位置
>
> - 层的方法：`vllm/model_executor/layers/mamba/abstract.py`（`bind_kv_cache` 在 37–51 行）；形状：同目录 `mamba_utils.py`（`gated_delta_net_state_shape` 在 266 行）；
> - `MambaSpec`：`vllm/v1/kv_cache_interface.py` 550 行；`MambaManager`：`vllm/v1/core/single_type_kv_cache_manager.py` 1852 行；
> - 分组：`vllm/v1/core/kv_cache_planning.py` 的 `_get_kv_cache_groups_uniform_page_size`（280 行）和 `get_kv_cache_config_from_groups`（513 行）。

> [!NOTE] 另一种存法：SGLang 给状态单开一个池
>
> vLLM 让两种页一样大、共用一套块号，显存在两者之间自动流动，代价是 `block_size` 变大。SGLang v1.0.0 默认把两者分开：
>
> - 状态放在单独的 `MambaPool`（`mem_cache/memory_pool.py`），attention 的 KV 池不用迁就它；
> - 两个池的比例启动时定下，由 `--mamba-full-memory-ratio`（默认 0.9，状态显存与 KV 显存之比）或 `--max-mamba-cache-size` 决定，比例不合适时一边会先用完；
> - 加 `--enable-unified-memory` 时改成一整块字节缓冲，在 KV 和状态之间动态划分。
>
> 两家的设计说明见 [vLLM 的混合模型博客](https://pytorch.org/blog/hybrid-models-as-first-class-citizens-in-vllm/)和 [SGLang 的混合模型博客](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/)。

## 三、怎样回到过去的状态

递推状态是**覆盖写**的，有两件事却要回到过去：

- **prefix caching**：另一个请求的开头和它相同，想从相同部分的末尾接着算；
- **投机解码**：一口气往前算了几个草稿 token，后来发现其中几个猜错了。

办法都是提前多存一点，差别在存什么。还用 R0 的 3 个 token，现在要回到处理完 t1 时的 $$S_2$$：

![要回到处理完 t1 时的状态：三种办法](/img/in-post/linear-attention-and-ssm-operators-three-ways-back.svg)

图里最后一行说的「倒着减」，是指从 $$S_3$$ 减去 t2 写入的内容、再除以衰减。看右下角的元素：t2 时它是 $$0.5 \times 2 + 1 = 2$$，倒推 $$(2 - 1) \div 0.5 = 2$$，还能得回来。衰减到 $$10^{-9}$$ 时，$$1 + 0.000000002$$ 在 fp32 里就是 1，倒推只能得 0。

### 1. prefix caching：按块边界留状态快照

#### 1.1 先拷贝再算，旧槽位就是快照

请求可能在任何位置分叉，不可能每个位置都存一份，所以约定**只在块边界存**。用块长 4 看：

![prefix caching：跨块之前先拷一份，旧槽位就是快照](/img/in-post/linear-attention-and-ssm-operators-prefix-snapshot.svg)

**说明**：

- 第一行：R1 算完 8 个 token，8 是 4 的倍数，槽位 3 里此刻存的正好是「算完 8 个」的状态；
- 第二行：第 9 个 token 属于第 2 列，要换一个槽位。**先拷贝再算**：槽位 3 的 conv_state 和 ssm_state 拷进槽位 6，之后只改槽位 6，槽位 3 就成了快照；
- 第三行：R1 不再需要槽位 3，把它还给块池。内容还在，被挪作他用之前都能命中。

#### 1.2 vLLM 的五处配合

真实的 `block_size` 不是 4，Qwen3-Next 上是 576。上面的做法要调度器、块管理和 model runner 一起配合：

| 谁 | 做什么 | 源码 |
|---|---|---|
| 配置 | 开 prefix caching 时 `mamba_block_size` 等于 attention 的 `block_size`，约定「第 p 块里存的是恰好算完 $$(p+1) \times 576$$ 个 token 时的状态」 | `vllm/model_executor/models/config.py` |
| 块管理 | 一个请求的块表按位置排，一行有 $$\lceil \text{max\_model\_len} / 576 \rceil$$ 项；同时只有 $$2 + K$$ 块是活的，更早的位置换成空块。从 `(seq_len − 1) // block_size` 那一列起取 $$1 + K$$ 块当 `state_indices` | `MambaManager.max_num_blocks_per_req`<br/>`mamba_get_block_table_tensor` |
| model runner | decode 走到新的一块时，在前向之前把上一块里的状态拷进新块；kernel 照常从新块读、往新块写，旧块留作快照，算 hash 后可以被别的请求命中 | `vllm/v1/worker/mamba_utils.py` 的 `precopy_mamba_align_fused_kernel` |
| 调度器 | 把 prefill 的每一段裁到块边界结束，因为状态只在一段结束时写出 | `scheduler.py` 的 `_mamba_block_aligned_split` |
| 查缓存 | 命中时从右往左找最近的快照，只要命中位置那一块的状态，更早的块用空块占位 | `MambaManager.find_longest_cache_hit` |

表：prefix caching 下保存和找回状态的五处配合（v0.35.0）

**prefill 的最后一段可以不切**，前提是层能在一次 prefill 内部导出中间状态：分块 kernel 走到块边界时，另写一份检查点。能导出的位置由 `get_cache_checkpoint_alignment` 报告：

- GDN 的 FLA、FlashInfer、AITER FlyDSL、SYCL 路径都要求是 64 个 token 的整数倍，因为它们的块长是 64；
- Mamba2 任意位置都行，builder 把一个块边界放在检查点上；
- 返回 `None` 表示导不出，只能靠调度器切。

> [!NOTE] 默认开不开
>
> prefix caching 对混合的生成模型默认打开，对纯 Mamba 一类没有 attention 层的模型默认关闭（`ModelConfig.is_prefix_caching_supported`）。

### 2. 投机解码：每个草稿 token 一个状态槽位

投机解码一步验证 $$1 + K$$ 个 token，可能只接受其中前几个，算之前不知道是几个。v0.35.0 的做法是**每个 token 的状态都留一份**：

![投机解码：每个 token 的状态各写一格，接受几个就读第几格](/img/in-post/linear-attention-and-ssm-operators-spec-slots.svg)

**说明**：

- 图里 $$K = 2$$，这个请求占 3 个槽位，三个 token 处理完的状态就是[总览](#2-本篇主线)里列的 $$S_1$$、$$S_2$$、$$S_3$$；
- 验证后接受了 t0、t1，下一步从第 1 列读，t2 那一列作废，不用清理，下一步直接覆盖。

落到源码里是四件事：

- **多分块**：每个请求多分 $$K$$ 块（`num_speculative_blocks = num_speculative_tokens`），`state_indices_tensor_d` 是 `[num_decodes, 1 + K]`；
- **写**：单步 kernel 处理第 $$i$$ 个 token 后，把状态写进第 $$i$$ 列的槽位（`fused_recurrent.py` 的 `INPLACE_FINAL_STATE` 分支）；
- **读**：下一步从第 `num_accepted_tokens − 1` 列读初始状态。接受了几个，就从那一份接着走；
- **卷积输入**：conv_state 多留 $$K$$ 个输入（形状里的 `w − 1 + K`），回退时按接受数错开读。

开 prefix caching 时，验证后的状态位置可能不在块边界上，model runner 在步后再拷一次，把运行中的状态放回块对齐的位置（`postprocess_mamba_fused_kernel`）。

代价是每个草稿 token 多占一整份状态：Qwen3-Next 上 $$K = 3$$，每个请求每个 GDN 层多占 3 页，约 3.4 MiB。下一节的办法能省掉它。

### 3. ReplaySSM：输入环形缓冲加低频检查点

#### 3.1 平时记什么

decode 每步都把整份状态读进来、再整份写回去；投机解码还要给每个草稿 token 多留一整份状态。两件事花的都是「整份状态」的读写和显存。可是一个 token 对状态的改动，只由它的 k、v 和衰减决定，几个小向量就能说清。ReplaySSM 平时只记这几个小向量：

![ReplaySSM：平时只往环里记一格，环满了才写回整份状态](/img/in-post/linear-attention-and-ssm-operators-replayssm-ring.svg)

显存里因此有两样东西：

- **检查点**：槽位里的 ssm_state 不再每步更新，存的是上次写回时的状态 $$S_0$$；
- **输入环形缓冲**：每步把这个 token 写进状态的那几样东西追加进一个长 $$L$$ 的环，GDN 是 $$u_t$$、$$k_t$$、$$g_t$$。

环和检查点在同一页里：conv_state、ssm_state 后面再加三份形状 `[HV, L, V]`、`[H, L, K]`、`[HV, L]`，切视图的办法不变。bf16 模型的 `u`、`k` 环用 fp16，`g` 环用 fp32。

开关是 `--use-replayssm`，默认关，接口的注释写明还是实验性的；环长是 `--replayssm-buffer-len`，默认 16。

#### 3.2 要用时怎样重建

从检查点出发，把环里的 $$m$$ 个条目重放一遍：

$$
S = e^{\sum_{j=1}^{m} g_j}\, S_0 + \sum_{j=1}^{m} e^{\sum_{l > j} g_l}\; k_j u_j^\top
$$

拿 R0 的数代一遍：检查点是 $$S_1$$ = [[1, 0], [0, 0]]，环里记着 t1 的 k = (0, 1)、写入值 (0, 2)、衰减 0.5。重放一个条目：$$0.5 \times S_1$$ 是 [[0.5, 0], [0, 0]]，加上外积 [[0, 0], [0, 2]]，得到 [[0.5, 0], [0, 2]]，就是 $$S_2$$。

条目多时不用一个个来：右边第二项是一次 $$[d_k, m] \times [m, d_v]$$ 的小矩阵乘。GDN 的 kernel 里这一步的注释就是这个式子，`S = total_decay * S_0 + d_scaled . k_cache`（kernel 按 $$[d_v, d_k]$$ 存，环里的 `d` 就是 $$u$$）。

#### 3.3 什么时候写回

写回叫 flush：把重建出的状态加上本步的更新存成新的检查点，环从头开始。两种情况会触发：

- 环攒满 $$L$$ 步；
- 开了 prefix caching，而且走到块边界。这时槽位里必须是完整的状态，才能当快照。

每步该不该写回由 `plan_replayssm_decode` 在 GPU 上排好，kernel 按结果走「写回」或「只追加一格」两个分支。

#### 3.4 省了多少，环多长合适

按 Qwen3-Next 的维度算一个 GDN 层、一个请求、不写回的一步（Qwen3-Next 本身没有声明支持 ReplaySSM，这里只借它的维度）：

| | 每步整份写回 | ReplaySSM，$$L = 16$$ |
|---|---|---|
| 每步写 | $$32 \times 128 \times 128 = 524{,}288$$ 个数 | $$32 \times 128 + 16 \times 128 + 32 = 6{,}176$$ 个数 |
| 每步读 | 整份状态 | 整份检查点，加环里已有的条目 |
| 多占显存 | 0 | $$32 \times 16 \times 128 \times 2 + 16 \times 16 \times 128 \times 2 + 32 \times 16 \times 4 = 198{,}656$$ 字节 |

表：ReplaySSM 一步省了什么、多花了什么

写省了，读没有省。环越长，写回越少，但每步重放的条目越多。GDN 的环最长 32：源码的注释写明，环再长就会寄存器溢出、重放的代价超过省下的写回，在 B200 上从 $$L = 64$$ 起比基线还慢；超过 32 时构造层就报错。

#### 3.5 哪些层能用，各有什么限制

| 对比项 | GDN | Mamba2 |
|---|---|---|
| kernel | `fused_recurrent_gated_delta_rule_replayssm` | 标准 decode：`selective_state_update_replayssm_output_only`<br/>投机解码：`selective_state_update_replayssm_spec` |
| 环里存什么 | $$u$$：`[HV, L, V]`<br/>$$k$$：`[H, L, K]`<br/>$$g$$：`[HV, L]` | $$x$$：`[heads, L, P]`<br/>$$\Delta$$：`[heads, L]`<br/>$$B$$：`[groups, L, N]` |
| 环长 | $$L \le 32$$ | 标准 decode $$L$$；投机解码或 FlashInfer 后端 $$L + 1 + K$$ |
| 投机解码 | 不支持，开了报错 | 支持，要求 $$L \ge 1 + K$$；整个验证窗口从一个检查点出发 |
| 其他限制 | `--mamba-backend triton`<br/>不支持 `linear_allow_neg_eigval`<br/>不支持状态的随机舍入（`--enable-mamba-cache-stochastic-rounding`）<br/>不支持流水线并行 | `--mamba-backend triton` 或 `flashinfer`（后者 $$L \le 16$$）<br/>不支持流水线并行 |
| v0.35.0 里的模型 | Qwen3.5、Qwen4Exp | Nemotron-H 一类 |
| 源码 | `qwen_gdn_linear_attn.py`<br/>`mamba_utils.py` | `mamba_utils.py`<br/>`selective_state_update_replayssm_spec.py` |

表：ReplaySSM 在 GDN 与 Mamba2 上的落点（v0.35.0）

两类层都不能和 KV connector（把 KV cache 搬到别的机器或存储）一起用。

**Mamba2 的投机解码**最能看出这个记法的好处：

1. 一步验证 $$1 + K$$ 个 token 时，kernel 先从检查点重放上一步接受了的那几个环条目；
2. 再逐个扫这一步的 $$1 + K$$ 个 token，把它们追加进环；
3. 下一步按新的接受数决定重放到哪一条。没被接受的条目不再被重放。

所以不用给草稿 token 多留状态块，开 ReplaySSM 时 `get_mamba_num_speculative_blocks` 返回 0。环里已有的条目加上这一步的窗口快装不下时，先把重放到的状态存成新的检查点。

**用 KDA 的 Kimi Linear 和 Kimi K3** 也声明了支持，但走的是另一条路，叫 RecoverSSM，而且 `--use-replayssm` 只能和投机解码一起开，单独开会报错：

- 验证时检查点不动，只记下本步 $$1 + K$$ 个 token 的写入值、key 和衰减；
- 采样得出接受了几个之后，把接受的那几个折进检查点。

它没有跨步的环，每步结束时检查点就是最新的状态，省的是草稿 token 的状态块，不省写回。

### 4. 三种办法对比

| 办法 | 多存什么 | 能回到哪里 | 平时每步多做什么 | vLLM 用在哪 |
|---|---|---|---|---|
| 存快照 | 整份状态，每个块边界一份 | 只有块边界 | 只在跨块时拷贝一次 | prefix caching |
| 每个 token 一个槽位 | $$K$$ 份整状态 | 本步的任意一个 token | 每个 token 都整份写一次 | 投机解码（默认） |
| 检查点 + 重放 | 一个长 $$L$$ 的环，每格几个向量 | 检查点之后的任意一个 token | 读的时候现算 | `--use-replayssm` |

表：回到过去的状态的三种办法

## 四、接进 vLLM

### 1. 和 attention 后端对照：后端只有两个类

| | attention 后端 | 线性注意力 / SSM 后端 |
|---|---|---|
| 后端类 | `AttentionBackend` 子类：声明能力、指出另外两个类 | 同一个基类，`is_ssm()` 返回 `True`，只实现 `get_name`、`get_builder_cls` |
| builder | 每步把公共元数据加工成 kernel 要的 | 同左；基类 `BaseMambaAttentionMetadataBuilder`（`mamba_attn.py`），GDN 的单独写（`gdn_attn.py`） |
| 计算 | `AttentionImpl`：每层一个 | **没有 Impl**，计算写在层自己的 `forward` 里 |
| 状态 | 每 token 一份 K、V，随序列增长，按块分页 | 每请求一份定长状态，占一块；原地改写 |
| 每步元数据 | `slot_mapping`、`block_table`、`seq_lens` | `state_indices`、`has_initial_states`、`query_start_loc`、块边界 |
| 选择 | 优先级表 + `validate_configuration` | `mamba_type` 一对一；kernel 在层内选 |
| 选不到 | `ValueError`，没有兜底 | 有 Triton 兜底；显式指定的不可用时视 kernel 而定 |

表：attention 后端与线性注意力 / SSM 后端的对照（v0.35.0）

`AttentionBackend.get_impl_cls` 是抽象方法，`GDNAttentionBackend`、`Mamba2AttentionBackend` 都没实现它。这不出错，因为后端类从来不实例化，而这类层的构造函数里也不调 `get_impl_cls`。

### 2. 层要实现的方法

这类层都继承 `MambaBase`（`vllm/model_executor/layers/mamba/abstract.py`），它本身是 `AttentionLayerBase` 的子类，所以 model runner 收集 attention 层时会一并收集它们：

| 方法 | 什么时候被调 | 返回什么 |
|---|---|---|
| `get_state_shape()` | 启动时建 `MambaSpec`、`bind_kv_cache` 切视图 | 每份状态的形状，如 `(conv_shape, ssm_shape)` |
| `get_state_dtype()` | 同上 | 每份状态的数据类型 |
| `mamba_type`（属性） | `get_attn_backend` 查枚举；worker 按它找状态拷贝函数 | `MambaAttentionBackendEnum` 的一个成员 |
| `get_kv_cache_config(vllm_config)` | 启动时上报 KV cache 需求 | 基类已实现：用上面三项建 `MambaSpec`，交给 `MambaManager` |
| `get_attn_backend()` | 启动时分组、建 builder | 基类已实现：`get_mamba_attn_backend(self.mamba_type)` |
| `bind_kv_cache(kv_cache)` | KV cache 分配后 | 基类已实现：把 `[B, 1, 1, C]` 的字节页切成各份状态的视图，存进 `self.kv_cache` |
| `get_cache_checkpoint_alignment()` | 开 prefix caching 时 | 能在一次 prefill 里导出中间状态的 token 对齐粒度；导不出返回 `None`（默认） |

表：MambaBase 的方法（v0.35.0）

层自己还要做三件事：

1. **在构造函数里把自己登记进 `compilation_config.static_forward_context[prefix]`**。每步的元数据是一个以层名为键的字典，层在 `forward` 里用 `forward_context.attn_metadata[self.prefix]` 取自己那份；
2. **把「卷积 + 递推」包成一个注册过的 PyTorch 算子**，如 `vllm::mamba_mixer2`、`vllm::qwen_gdn_attention_core`。算子名要在 `CompilationConfig._attention_ops` 里，编译时图在这里断开，算子在分段图之外每步真的执行；
3. **模型类实现 `IsHybrid`**，要写三个类方法：`get_mamba_state_shape_from_config`、`get_mamba_state_dtype_from_config`、`get_mamba_state_copy_func`。第二个不在 `IsHybrid` 协议的声明里，但平台代码会直接调它，漏了会报错。前两个让平台在**模型构造之前**就算出状态页多大（[第二章第 3 节](#3-和-kv-cache-共用一个块池)的对齐要用），第三个给 prefix caching 和投机解码拷贝状态用。

### 3. 每步的元数据

#### 3.1 几个小数组

builder 的 `build` 每步每组跑一次，产出的就是几个小数组：

![一步的状态元数据在内存里是哪几个数组](/img/in-post/linear-attention-and-ssm-operators-metadata.svg)

- **上半**是贯穿全文的那一步：4 个 decode 请求的槽位号和 1 个 prefill 请求的槽位号分成两个数组，两套 kernel 各拿各的；
- **下半**是下一步，R0 的 prompt 还剩 7 个 token。上一步在位置 3 停下，离块边界还差 1 个，所以先补 1 个，再切整块。这样不管 prefill 分几次做，块的划分都一样。

`BaseMambaAttentionMetadata`（`mamba_attn.py`）里的主要字段：

| 字段 | 形状 | 含义 |
|---|---|---|
| `num_decodes`、`num_decode_tokens` | 标量 | 前多少个请求、多少个 token 是 decode |
| `num_prefills`、`num_prefill_tokens` | 标量 | 其余是 prefill |
| `state_indices_tensor_d` | `[num_decodes, 1 + K]` | decode 请求的状态槽位（块号）；第 1 列是当前状态，其余 K 列给草稿 token |
| `state_indices_tensor_p` | `[num_prefills]` | prefill 请求的状态槽位 |
| `query_start_loc_p` | `[num_prefills + 1]` | prefill 段里每个请求的起止（从 0 数） |
| `has_initial_states_p` | `[num_prefills]` | 这次 prefill 之前已有状态吗（chunked prefill 续算、命中 prefix cache） |
| `num_accepted_tokens` | `[num_decodes]` | 投机解码：上一步接受了几个 token，决定从哪一列读状态 |
| `cu_chunk_seqlen_p`、`last_chunk_indices_p`、`seq_idx_p` | 每块一项 | Mamba2：块的起止、每个请求的最后一块、每块属于哪个请求 |

表：BaseMambaAttentionMetadata 与 Mamba2 元数据的主要字段

GDN 的元数据（`GDNAttentionMetadata`）字段名不同，内容相同，另外多了投机解码用的 `spec_*` 一组和 FLA 的 `chunk_indices`、`chunk_offsets`。

#### 3.2 块边界怎样切

规则有两条（`BaseMambaAttentionMetadataBuilder._compute_chunk_metadata`）：一个块只装一个请求的 token；块边界落在请求自己的绝对位置的 `chunk_size` 整数倍上。去掉检查点那部分后是：

```python title="按 _compute_chunk_metadata 的规则切块（去掉了检查点分段），再算一个 batch 的元数据"
def compute_chunk_metadata(chunk_size, num_computed, query_start_loc_p):
    cu_chunk_seqlen, seq_idx, last_chunk_indices = [], [], []
    pos = 0
    for r in range(len(num_computed)):
        computed = num_computed[r]
        new = query_start_loc_p[r + 1] - query_start_loc_p[r]
        # !ref cm-fill +5
        if computed % chunk_size != 0:                       # 先把上一个块补满
            seq_idx.append(r)
            cu_chunk_seqlen.append(pos)
            n = min(-(-computed // chunk_size) * chunk_size - computed, new)
            pos += n
            new -= n
        for _ in range(-(-new // chunk_size)):
            seq_idx.append(r)
            cu_chunk_seqlen.append(pos)
            n = min(chunk_size, new)
            pos += n
            new -= n
        last_chunk_indices.append(len(cu_chunk_seqlen) - 1)
    cu_chunk_seqlen.append(pos)
    return cu_chunk_seqlen, seq_idx, last_chunk_indices


def build(names, query_lens, seq_lens, slots, chunk_size):
    query_lens, seq_lens = torch.tensor(query_lens), torch.tensor(seq_lens)
    block_table = torch.tensor(slots)[:, None]       # 不开 prefix caching：每请求 1 列 = 状态槽位
    num_decodes = int((query_lens == 1).sum())
    query_start_loc = torch.cat([torch.zeros(1, dtype=torch.long), query_lens.cumsum(0)])
    num_decode_tokens = int(query_start_loc[num_decodes])
    state_d, state_p = torch.split(block_table, [num_decodes, len(names) - num_decodes])
    query_start_loc_p = query_start_loc[num_decodes:] - num_decode_tokens
    num_computed = (seq_lens - query_lens)[num_decodes:]
    print("query_start_loc       ", query_start_loc.tolist())
    print("num_decodes / tokens  ", num_decodes, num_decode_tokens)
    print("state_indices_tensor_d", state_d.tolist())
    print("state_indices_tensor_p", state_p[:, 0].tolist())
    print("query_start_loc_p     ", query_start_loc_p.tolist())
    print("has_initial_states_p  ", (num_computed > 0).tolist())
    cu, seq_idx, last = compute_chunk_metadata(chunk_size, num_computed.tolist(),
                                               query_start_loc_p.tolist())
    print("cu_chunk_seqlen_p     ", cu)
    print("seq_idx_p             ", seq_idx)
    print("last_chunk_indices_p  ", last)


names, slots = ["R1", "R2", "R3", "R4", "R0"], [3, 4, 5, 7, 2]   # decode 在前、prefill 在后
print("第 n 步：R0 算 prompt 的前 3 个 token")
build(names, [1, 1, 1, 1, 3], [7, 4, 5, 2, 3], slots, chunk_size=4)
print("第 n + 1 步：R0 接着算后 7 个（它的 prompt 一共 10 个）")
build(names, [1, 1, 1, 1, 7], [8, 5, 6, 3, 10], slots, chunk_size=4)
```

```text title="PyTorch 2.2.2 CPU 上的输出"
第 n 步：R0 算 prompt 的前 3 个 token
query_start_loc        [0, 1, 2, 3, 4, 7]
num_decodes / tokens   4 4
state_indices_tensor_d [[3], [4], [5], [7]]
state_indices_tensor_p [2]
query_start_loc_p      [0, 3]
has_initial_states_p   [False]
cu_chunk_seqlen_p      [0, 3]
seq_idx_p              [0]
last_chunk_indices_p   [0]
第 n + 1 步：R0 接着算后 7 个（它的 prompt 一共 10 个）
query_start_loc        [0, 1, 2, 3, 4, 11]
num_decodes / tokens   4 4
state_indices_tensor_d [[3], [4], [5], [7]]
state_indices_tensor_p [2]
query_start_loc_p      [0, 7]
has_initial_states_p   [True]
cu_chunk_seqlen_p      [0, 1, 5, 7]
seq_idx_p              [0, 0, 0]
last_chunk_indices_p   [2]
```

**说明**：


- 块表就是状态槽位：不开 prefix caching 时，`mamba_get_block_table_tensor` 把块表原样当成 `state_indices` 返回；
- 第 n + 1 步 R0 已经算了 3 个 token，块边界在绝对位置 4、8 上，所以本步的 7 个 token 先[补满上一个块](#cm-fill)（1 个），再切成 4 + 2，对应 `cu_chunk_seqlen_p` 的 [0, 1)、[1, 5)、[5, 7)；
- `has_initial_states_p` 告诉卷积和 SSD 的 kernel：第 n 步从全 0 开始，第 n + 1 步要从槽位 2 读初始状态；
- `prepare_chunk_indices` 一类要把 GPU 张量拷回 CPU 的计算都放在 `build` 里，用 builder 手里的 CPU 副本（`query_start_loc_cpu`）做，不在 `forward` 里同步。这和 attention 后端「看数据才能定的事放进 `build`」是同一条规矩。

### 4. CUDA Graph：只有纯 decode 能整图重放

| builder | `_cudagraph_support` | 依据 |
|---|---|---|
| `BaseMambaAttentionMetadataBuilder`（Mamba2、短卷积） | `UNIFORM_BATCH` | `mamba_attn.py` |
| `GDNAttentionMetadataBuilder` | `UNIFORM_BATCH` | `gdn_attn.py` |
| `LinearAttentionMetadataBuilder` | `UNIFORM_SINGLE_TOKEN_DECODE` | `linear_attn.py` |
| `BailingLinearAttentionMetadataBuilder` | `UNIFORM_BATCH` | ^^ |

表：这类后端声明的 CUDA Graph 支持程度（v0.35.0）

级别的含义见[《attention 后端与 KV cache（下）》的「CUDA Graph 对后端的约束」](/attention-backends-selection-and-integration.html#五cuda-graph-对后端的约束)：model runner 取所有组里最低的一级，所以混合模型里只要有一个 GDN 层，整图重放就只能用在每个请求 token 数相同的 batch 上，实际就是纯 decode（含草稿 token）的 batch。`build_for_cudagraph_capture` 里直接断言了这一点：「Mamba only supports decode-only full CUDAGraph capture」。

三条约束在这类后端上的落法：

- **地址不变**：`state_indices_tensor_d`、`num_accepted_tokens` 都是 builder 在 `__init__` 里按最大 batch 预分配的缓冲区，每步拷进去；
- **补齐的行不影响结果**：补出来的请求的槽位号填 `NULL_BLOCK_ID`，kernel 见到 0 号直接返回，不会改写任何真实请求的状态；
- **分段图里在图外执行**：混合 batch 用分段图，`vllm::mamba_mixer2`、`vllm::qwen_gdn_attention_core` 等算子在断点列表里，每步由 Python 真的调用，prefill 的分块 kernel 可以按本步的长度自由启动。

### 5. 加一种新的这类层要实现什么

1. **层类**：继承 `MambaBase`（需要被树外插件替换的，再加 `PluggableLayer` 并 `@PluggableLayer.register(…)`），实现 `get_state_shape`、`get_state_dtype`、`mamba_type`；能在 prefill 内导出中间状态的，实现 `get_cache_checkpoint_alignment`；
2. **构造函数**：登记 `static_forward_context[prefix]`；按平台和开关选好 prefill、decode 用的 kernel；
3. **forward**：包一个 `direct_register_custom_op` 注册的算子，算子里从 forward context 取自己的元数据和 `self.kv_cache`，按 decode、prefill 两段调 kernel，prefill 的末状态写回 `state_indices_tensor_p` 指的槽位；新算子名加进 `CompilationConfig._attention_ops`；
4. **后端**：能复用现有的就复用（新层算的是 Mamba2 式的递推，用 `MAMBA2`；GDN 式的用 `GDN_ATTN`）。要新的：写 `AttentionBackend` 子类（`get_name`、`get_builder_cls`、`is_ssm` 返回 `True`）和 builder（多半继承 `BaseMambaAttentionMetadataBuilder`，在 `build` 里补自己要的字段），用 `register_backend(MambaAttentionBackendEnum.CUSTOM, "<类路径>", is_mamba=True)` 登记，层的 `mamba_type` 返回 `CUSTOM`；
5. **模型类**：实现 `IsHybrid` 和三个类方法（含协议里没声明的 `get_mamba_state_dtype_from_config`）；状态拷贝函数用 `MambaStateCopyFuncCalculator` 里现成的（`get_conv_copy_spec` 按接受数错开、`get_temporal_copy_spec` 取对应列）；
6. **测试**：[第五章](#五测试与验收)。

> [!NOTE] 源码位置
>
> - 元数据：`vllm/v1/attention/backends/mamba_attn.py`（字段 37 行，`_compute_chunk_metadata` 283 行，预分配缓冲区 142–155 行，CUDA Graph 断言 247–253 行，补齐 656 行）、`gdn_attn.py`（字段 150 行，builder 204 行，`update_block_table` 273–279 行）；
> - 断点列表：`vllm/config/compilation.py` 971–995 行；登记函数：`vllm/v1/attention/backends/registry.py` 360 行；
> - `IsHybrid`：`vllm/model_executor/models/interfaces.py` 1036 行；状态拷贝函数：`vllm/model_executor/layers/mamba/mamba_utils.py` 357–418 行。

## 五、测试与验收

### 1. 和逐 token 递推比

参考实现就是上篇[第三章第 1 节](/linear-attention-and-ssm-prefill-and-decode-kernels.html#1-参考答案逐-token-递推)的 `recurrent`：一个 for 循环，每个 token 一步，fp32 或 fp64。被测的 kernel 有三类，各比不同的东西：

| 被测 | 和谁比 | 比什么 |
|---|---|---|
| 单步 kernel | 逐 token 递推 | 每步的输出，**以及写回槽位的状态** |
| 分块 kernel | 逐 token 递推，或 SSD 论文的最小实现 | 输出和末状态；切成几段 chunked prefill 与一次算完 |
| prefill + decode 接力 | 一口气算完 | 分块 kernel 留下的状态让单步 kernel 接着走，输出一致 |

表：线性注意力与 SSM kernel 的三类正确性测试

容忍度按数据类型和「是不是分块」分两档，取自 v0.35.0 的测试：

| 测试 | fp32 输入 | bf16 输入 |
|---|---|---|
| `selective_state_update` 对参考（`test_mamba_ssm.py`） | rtol 3e-4，atol 1e-3 | rtol 1e-2，atol 5e-2（ROCm、XPU、SM90 上 atol 再翻倍） |
| SSD 分块对最小实现（`test_mamba_ssm_ssd.py`） | atol 8e-3，rtol 5e-3 | atol 5e-2，rtol 5e-2 |
| 短卷积（`test_causal_conv1d.py`） | rtol 3e-4，atol 1e-3 | rtol 1e-2，atol 5e-2 |
| GDN 分块 prefill 对逐步 decode（`test_replayssm_prefill_decode_equivalence_gdn.py`） | —（分块 kernel 只收 bf16 的 q、k、v） | rtol 6e-2，atol 1e-1（状态 fp32、bf16 或 fp16） |
| FLA 分块 kernel 中途导出的检查点，对「只算到那里」的末状态（`tests/kernels/fla/test_chunk_gated_delta_rule.py`） | — | atol = rtol = 0（状态 fp32 或 bf16；q、k、v 为 bf16） |

表：v0.35.0 测试里的容忍度

**说明**：

- 分块与逐步两条路径的舍入顺序不同，GDN 那条测试的注释写明「Prefill (a chunked scan) and decode (a step recurrence) are different code paths, so they differ numerically」，所以容忍度比单步对参考宽；
- 检查点那条要求逐位相等：同一个 kernel、同一个舍入顺序，在中途存出的状态必须和「只算到那里」的末状态完全一样，否则 prefix caching 命中后接着算的结果会和不命中时不同；
- 只比输出不够：状态写错了，本步输出可能还对，下一步才错。单步 kernel 的测试都同时断言输出和状态。

### 2. v0.35.0 的测试文件

| 位置 | 测什么 |
|---|---|
| `tests/kernels/mamba/test_mamba_ssm.py` | `selective_state_update`：单个、变长、带槽位号、带接受数 |
| `tests/kernels/mamba/test_mamba_ssm_ssd.py` | SSD 分块：对 `ssd_minimal_discrete`、连续 batch、chunked prefill 切段 |
| `tests/kernels/mamba/test_causal_conv1d.py` | 卷积的 prefill、decode、按槽位取、变长 |
| `tests/kernels/fla/` | FLA 的分块 GDN（检查点）、门控预处理、packed decode、sigmoid 门控单步 |
| `tests/kernels/mamba/test_gdn_prefill_flashinfer.py`、`test_gdn_prefill_cutedsl.py`、`test_gdn_chunked_rocm.py` | GDN 的各个 prefill kernel |
| `tests/kernels/mamba/test_replayssm_*.py` | ReplaySSM 与基线 decode、分块 prefill 的等价 |
| `tests/v1/attention/test_mamba_metadata_builder.py`、`test_gdn_metadata_builder.py`、`test_mamba_align_block_table.py` | builder 产出的元数据；prefix caching 时块表到 `state_indices` 的换算 |
| `tests/models/language/generation/test_hybrid.py` | 整模型：和 Hugging Face 比 [logprobs](# "tip: 模型给每个候选 token 的对数概率；拿它对比，比只对比生成的文字更灵敏。")；batch 大小、chunked prefill、CUDA Graph 补齐、prefix caching 开关前后输出一致 |

表：v0.35.0 里线性注意力与 SSM 的测试文件

`test_hybrid.py` 里的 `test_same_mamba_output_apc_on_vs_off` 一类测试直接对应[第三章第 1 节](#1-prefix-caching按块边界留状态快照)：同一组 prompt，开和不开 prefix caching，输出必须相同。

### 3. 确认选中了哪个 kernel

启动日志里有三处可以对（下面是源码里的格式串）：

- `Using %s GDN prefill kernel (requested=%s, head_k_dim=%s).`：GDN 的 prefill 选了谁，第一个 `%s` 是 `FlashInfer`、`CuteDSL`、`AITER FlyDSL`、`HIP`、`Triton/FLA` 之一（CPU 上另有一行，XPU 上不打）。H100 上跑 Qwen3-Next、不加开关时，按选择规则应是 `FlashInfer`；
- `Using %s Mamba SSU backend.`：Mamba2 的单步 kernel，`%s` 是 `triton`、`flashinfer` 或 `cpu`；
- `Setting attention block size to %d tokens to ensure that attention page size is >= mamba page size.` 和 `Padding mamba page size by %.2f%% …`：混合模型的页对齐。按第二章第 3 节的公式，Qwen3-Next 在默认配置下这两个数应是 576 和 7.46。

选择规则本身见上篇的[「什么时候选哪种」](/linear-attention-and-ssm-prefill-and-decode-kernels.html#七什么时候选哪种)。

## 六、本文小结

### 1. 本篇

- **占多少**：Qwen3-Next 一个 GDN 层一个请求 1,097,728 字节，和上下文长度无关，相当于 536 个 token 的 KV。短请求上比 KV 大，过了几千个 token 才明显省；
- **放在哪**：和 KV cache 共用一个块池，一个状态槽位就是一页。为了让页一样大，把 attention 的 `block_size` 调到 576，再把状态页补齐 7.46%。不开 prefix caching 时每个请求一块、原地改写；
- **怎样回到过去**：覆盖式的状态回不去，要提前多存。prefix caching 在块边界存快照；投机解码给每个草稿 token 留一个槽位；ReplaySSM 存「检查点 + 最近几步的输入」，用时重放；
- **怎样接入**：后端只有声明类和 builder 两个类，计算写在层里；层继承 `MambaBase`，给出状态的形状、类型和 `mamba_type`，模型类实现 `IsHybrid`；
- **CUDA Graph** 只在纯 decode 的 batch 上整图重放；
- **怎样验收**：单步 kernel 同时比输出和写回的状态；分块 kernel 比输出、末状态和分段一致；中途导出的检查点要逐位相等。

**落地顺序**（把一种新的这类层接进 vLLM 时）：

1. 先有两套对拍过的 kernel（上篇的[落地顺序](/linear-attention-and-ssm-prefill-and-decode-kernels.html#八本文小结)）；
2. 层类继承 `MambaBase`，给出状态形状和类型，选 `mamba_type`，把计算包成注册过的算子并加进断点列表；
3. 模型类实现 `IsHybrid`；
4. 测单步（输出和状态）、分块（对参考、切段对不切段）、prefill 接 decode；
5. 整模型开关 prefix caching，输出一致；再打开投机解码和 CUDA Graph。

### 2. 两篇合起来

两篇围绕的问题是：一个「状态定长、每步原地改写」的层，在推理引擎里怎样算、状态怎样管。

1. **算什么**：每个 head 一个定长状态矩阵，每 token 先衰减、再写入、再读出；逐 token、整段矩阵、按块三种算法结果相同（上篇[第二章](/linear-attention-and-ssm-prefill-and-decode-kernels.html#二这类层算什么)）；
2. **怎样写**：prefill 按块，块内解一个方程组，沿块只排队传状态；decode 按槽位读、更新、写回（上篇[第三章](/linear-attention-and-ssm-prefill-and-decode-kernels.html#三自己写-prefill按块)、[第四章](/linear-attention-and-ssm-prefill-and-decode-kernels.html#四自己写-decode一步)）；
3. **现成的和怎样选**：GDN 六步、Mamba2 五步，后端由层类型定，kernel 按平台和开关选（上篇[第五](/linear-attention-and-ssm-prefill-and-decode-kernels.html#五vllm-的-gdn-是怎么做的)到[第七章](/linear-attention-and-ssm-prefill-and-decode-kernels.html#七什么时候选哪种)）；
4. **状态放在哪**：和 KV cache 共用块池，页对齐（[第二章](#二状态放在哪)）；
5. **怎样回到过去**：快照、多槽位、检查点加重放（[第三章](#三怎样回到过去的状态)）；
6. **怎样接进引擎、怎样验收**：两个后端类加层自己的方法；和逐 token 递推比（[第四章](#四接进-vllm)、[第五章](#五测试与验收)）。

**配套代码**：[`operator-development/linear-attention-ssm/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/linear-attention-ssm) 下，本文用到 `state_bytes.py`（第二章第 1、3 节，只用标准库）、`mamba_metadata.py`（第四章第 3 节）和 `linear_attn_hand.py`（第三章的几种回退办法），都在 CPU 上跑。ReplaySSM 等真实 kernel 需要 GPU，本文只读它们的源码，没有运行。

## 七、自测

1. Qwen3-Next 一个 GDN 层一个请求的 ssm_state 是什么形状，bf16 下占多少字节？上下文从 4K 涨到 32K，它变不变？
   <details markdown="1"><summary>答案</summary>

   `[32, 128, 128]`（value head 数，$$d_v$$，$$d_k$$），$$32 \times 128 \times 128 \times 2 = 1{,}048{,}576$$ 字节，即 1 MiB。不变：它和上下文长度无关，随上下文增长的只有 attention 层的 KV。

   </details>

2. 不开 prefix caching、不开投机解码时，一个请求在一个 GDN 组里占几块？块号在请求生命周期里会变吗？
   <details markdown="1"><summary>答案</summary>

   1 块（$$1 + K$$，$$K = 0$$）。不变：`mamba_block_size` 等于 `max_model_len`，一块覆盖整个序列，每步在这一块里原地改写。

   </details>

3. Qwen3-Next 在 vLLM 里 attention 的 `block_size` 为什么是 576 而不是默认的 64？如果 ssm_state 改用 fp32，按同一个公式是多少？
   <details markdown="1"><summary>答案</summary>

   所有组共用一套块号，各组的页必须一样大。GDN 的页是 1,097,728 字节，attention 每 token 2048 字节，取 64 的整数倍、使 attention 页 ≥ GDN 页：$$64 \times \lceil 1{,}097{,}728 / (64 \times 2048) \rceil = 64 \times 9 = 576$$。GDN 页再补齐到 1,179,648 字节。ssm_state 改 fp32 后一页是 $$49{,}152 + 2{,}097{,}152 = 2{,}146{,}304$$ 字节，$$\lceil 2{,}146{,}304 / 131{,}072 \rceil = 17$$，块大小是 $$17 \times 64 = 1088$$。

   </details>

4. 块长 4，R1 算完第 8 个 token，状态在槽位 3。第 9 个 token 到来时，为什么先把状态拷到槽位 6 再算，而不是算完再拷？
   <details markdown="1"><summary>答案</summary>

   kernel 是原地改写的，算完第 9 个，「算完 8 个」的状态就被覆盖了，再拷只能拷到新的。先拷再算，之后只改槽位 6，槽位 3 里留下的就是块边界时刻的快照，别的请求可以命中。

   </details>

5. 投机解码一步验证 4 个 token（K = 3），只接受了前 2 个。下一步 GDN 的单步 kernel 从哪里读初始状态？
   <details markdown="1"><summary>答案</summary>

   从这个请求 `state_indices_tensor_d` 的第 `num_accepted_tokens − 1 = 1` 列（从 0 数）指的槽位读：上一步处理第 2 个 token 后，kernel 把状态写进了这一列的槽位。

   </details>

6. ReplaySSM 省的是读还是写？环是不是越长越好？
   <details markdown="1"><summary>答案</summary>

   省的是写：不写回的一步只往环里追加几个向量，检查点每步照样整份读，还要多读环里的条目。环越长，写回越少，但每步重放的条目越多；GDN 的环最长 32，源码注释写明 B200 上从 64 起比基线还慢。

   </details>

7. 用 Qwen3.5（GDN）做投机解码，能不能加 `--use-replayssm`？换成 Kimi K3（KDA）呢？
   <details markdown="1"><summary>答案</summary>

   GDN 不支持，开了报错。Kimi K3 正好相反，`--use-replayssm` 只能和投机解码一起用：验证时检查点不动，只记本步各 token 的写入，采样后把接受的折进检查点（RecoverSSM）。

   </details>

8. R0 已经算了 3 个 token，这一步再算 7 个，`chunk_size` = 4。这 7 个 token 切成几块，各几个？为什么不从头切成 4 + 3？
   <details markdown="1"><summary>答案</summary>

   切成 1 + 4 + 2 三块。块边界落在请求自己的绝对位置 4、8 上，所以先补 1 个把上一个块补满。这样不管 prefill 分几次做，块的划分都一样，数值也一样。

   </details>

9. 混合模型里只要有一个 GDN 层，含 prefill 的 batch 还能整图重放 CUDA Graph 吗？为什么？
   <details markdown="1"><summary>答案</summary>

   不能。GDN 的 builder 声明 `UNIFORM_BATCH`，model runner 取各组最低的一级，整图只用于每个请求 token 数相同的 batch（纯 decode，含草稿 token）；Mamba 的 `build_for_cudagraph_capture` 也断言只录 decode。含 prefill 的 batch 走分段图，GDN 算子在断点处、图外执行。

   </details>

[^q0]: 相同的是三样一起交：一种状态布局（从 KV cache 池里分页）、每步由 builder 建的元数据（哪些请求 decode、哪些 prefill、各自的状态槽位）、按这两样读写的 kernel，换实现要一起换。差别有四点：状态定长，不随序列增长，不开 prefix caching 时每个请求只占 1 块；每步原地改写，不是追加；后端只有声明类和 builder，计算写在层里，层类型一对一决定后端，不走优先级表；prefill 和 decode 是两套 kernel。详见[第四章](#四接进-vllm)。
[^q1]: 让两种页一样大，共用一个块池、一套块号。GDN 的页由状态形状定死，attention 的页随 `block_size` 变，所以启动时把 `block_size` 按 64 的倍数往上调，直到一页装得下一份状态，再把状态页补齐。Qwen3-Next 上是 576 个 token、1,179,648 字节一页。一个块号此刻归哪个组，这一页就按那个组的方式解读。详见[第二章第 3 节](#3-和-kv-cache-共用一个块池)。
[^q2]: 只能提前另存。prefix caching：`mamba_block_size` 对齐到 attention 的 `block_size`，块 p 存算完 $$(p+1) \times$$ `block_size` 个 token 时的状态，decode 跨块时先把状态拷进新块、旧块留作快照，prefill 切在块边界（或由 kernel 在块边界导出检查点），命中时取最近的一份快照。投机解码：每个草稿 token 多分一块，单步 kernel 把每个 token 后的状态写进各自的槽位，下一步按接受数选一份读；conv_state 多留 K 个输入。开 `--use-replayssm` 时另存的是「检查点 + 最近若干步的输入」：任何时刻的状态都由检查点重放环里的条目得到，Mamba2 的投机解码因此不再多分状态块。详见[第三章](#三怎样回到过去的状态)。
