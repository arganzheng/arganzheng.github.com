---
layout: post
series: operator-engineering
title: "算子工程（01）：推理侧算子"
subtitle: "Inference-Side Operators: Per-Operator Sources of a Prefill and a Decode Step, Shapes, and Inference-Only Contracts"
tags: [Operator, Kernel, vLLM, FlashAttention, FlashInfer, CUDA, AI-Infra]
catalog: true
date: 2026-09-02
---

> **更新 @2026-12-25**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

《算子开发》的[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)拆的是一个 RMSNorm，那个系列后面几篇各讲一类算子怎样实现、怎样接进引擎。这一篇把范围放大到一步推理，看这些算子合在一起的样子：vLLM v0.35.0 用 [bf16](# "tip: bfloat16，16 位浮点：8 位指数、7 位尾数，指数范围与 fp32 相同。") 服务一个 Llama 3 8B，一步 prefill 和一步 decode 各调用了哪些算子、这些算子来自哪些库，推理又给它们加了哪些前向 kernel 本身没有的要求。

全文用同一个例子：

- 模型：Llama 3 8B，32 层，bf16 权重；
- 硬件：一块 H100 SXM，bf16 稠密算力 989 TFLOPS，[HBM](# "tip: High Bandwidth Memory，高带宽显存。H100 SXM 的 HBM3 带宽为 3.35 TB/s。") 带宽 3.35 TB/s；
- 引擎：vLLM v0.35.0 的默认配置：开编译（Inductor 后端，编译模式 `VLLM_COMPILE`），[CUDA Graph](# "tip: CUDA 的一种执行方式：把一串 kernel 启动连同参数和显存地址录成一张图，之后一次提交整张图重放，省掉逐个启动的 CPU 开销。") 模式 `FULL_AND_PIECEWISE`，在线服务时一步最多 8192 个 token；
- 一步 prefill：4 个新请求，每个 prompt 2048 个 token，合计 8192 个 token；
- 一步 decode：64 个请求，每个请求本步只算 1 个新 token，各自已有 2048 个 token 的上下文。

**prefill 与 decode**：推理引擎生成文本分两个阶段，以一段 2048 个 token 的提示词为例。

- **prefill** 一次处理整段提示词：2048 个 token 一起过 32 层，每层为每个 token 算出 K、V 存进 KV cache，最后预测第一个新 token；
- **decode** 每一步给每个请求生成 1 个新 token：这个 token 过 32 层，每层只为它自己算 K、V，写进缓存后，和缓存里的 2049 个 token 做 attention。

vLLM 每一步把若干请求拼成一个 batch 做一次前向，本文说的「一步」就是这样一次前向。prefill 步的 batch 是 4 × 2048 = 8192 行，decode 步每个请求只贡献 1 行，64 个请求是 64 行。

**算子、图节点与 kernel**：

- **算子**（operator，简称 op）是有名称、有输入输出约定的操作，例如 RMSNorm；
- **图节点**是计算图里对算子的一次调用；
- **kernel** 是 GPU 上实际启动执行的函数。

三者不是一一对应：一次算子调用可能落到一个 kernel，也可能展开成多个；编译器还可以把多个调用融合成一个 kernel。[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)用 RMSNorm 走了一遍参考实现和各个具体实现，schema 与注册在[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html)。本文追的是一步里实际会调用哪些 kernel、各来自哪个库。

本文的核心问题是：

> **一个 8B 模型在 H100 上做 decode，batch 为 64 时投影 GEMM 的算术强度是多少，为什么 prefill 和 decode 能用同一个 cuBLAS 调用、却要分开捕获 CUDA Graph？[^q0] 推理算子比前向 kernel 多出的五类契约，各是为了什么？[^q1]**

## 一、总览

本文分三步：

1. **列清单**（第二章）：一步 prefill 与一步 decode 的每个算子来自哪个库。这张表是全文的骨架；
2. **看差别**（第三到五章）：表里两个阶段的差别都落在形状上，各看一种——GEMM 的行数 M、attention 的 Q 长度与分页 KV、张量并行时 all-reduce 的消息大小；
3. **归纳约定**（第六章）：把前几章碰到的特殊要求归成推理特有的五类契约。

每一类算子内部怎样实现，放在《算子开发》系列对应的那一篇里，各节末尾给出链接。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从一步推理的来源表到推理特有的五类契约
flowchart TB
    C2["<b>逐算子来源（第二章）</b><br/>• 一层 decoder 的算子序列<br/>• 开编译与不开编译两条路径<br/>• prefill 与 decode 的来源表"]
    subgraph GS["形状的差别（第三到五章）"]
        direction TB
        C3["<b>GEMM 的形状（第三章）</b><br/>• 算术强度由 M 决定<br/>• decode 在拐点下，prefill 在拐点上"]
        C4["<b>attention 与分页 KV（第四章）</b><br/>• Hopper 上的 FLASH_ATTN<br/>• 同一次 flash_attn_varlen_func<br/>• 写入用 slot_mapping，读取用 block_table<br/>• decode 读 KV 比读权重还多"]
        C5["<b>张量并行的 all-reduce（第五章）</b><br/>• decode 512 KiB，prefill 64 MiB<br/>• 逐个问接不接，按卡数和大小定<br/>• 开编译时与 RMSNorm 融合"]
    end
    C6["<b>五类契约（第六章）</b><br/>• 输出预分配<br/>• 跨步的持久状态<br/>• 低比特权重格式<br/>• 采样<br/>• 可被 CUDA Graph 捕获"]
    C2 -- "投影差在行数 M" --> C3
    C2 -- "attention 差在 Q 长度" --> C4
    C2 -- "多卡时多出通信" --> C5
    C3 -- "带宽受限，引出低比特格式" --> C6
    C4 -- "KV 跨步保留" --> C6
    C5 -- "图里的通信要固定地址" --> C6
    classDef src fill:#f5f5f5,stroke:#616161
    classDef shape fill:#e3f2fd,stroke:#1565c0
    classDef ctr fill:#fff8e1,stroke:#f9a825
    class C2 src
    class C3,C4,C5 shape
    class C6 ctr
```

**说明**：

- **逐算子来源**：从 Llama 一层的源码出发，列出每个算子最终调用的 kernel 和它来自哪个库，开编译与不开编译分开列，最后合成 prefill 与 decode 的来源表（[第二章](#二一步推理的逐算子来源)）。
- **形状差 ① GEMM**：投影 GEMM 的算术强度由行数 M 决定，decode 在拐点下，prefill 在拐点上（[第三章](#三gemm-的算术强度由-m-决定)）。
- **形状差 ② attention 与分页 KV**：prefill 与 decode 走同一次 `flash_attn_varlen_func`，差在 Q 长度；KV 写入用 `slot_mapping`，读取用 `block_table`；decode 步读 KV 的字节比读权重还多（[第四章](#四attention-与分页-kv-cache)）。
- **形状差 ③ 张量并行的 all-reduce**：两卡张量并行时多出的通信，decode 与 prefill 的消息差 128 倍，五种实现按卡数和消息大小选，开编译时与 RMSNorm 融合（[第五章](#五张量并行的-all-reduce-按消息大小选实现)）。
- **五类契约**：把前几章的特殊要求归成五类契约，每类说清它是什么、为什么推理才有、违反时的后果，并举一个例子（[第六章](#六推理特有的五类契约)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一步推理的逐算子来源 | Llama 3 8B 一层的形状<br/>一层 decoder 的算子序列<br/>开编译与不开编译时各算子的 kernel<br/>logits 与采样<br/>prefill 与 decode 的来源表 |
| 三 | GEMM 的算术强度 | 手算一个小矩阵乘<br/>一般形式<br/>五个投影在屋顶模型上的位置<br/>同一个 `F.linear`，两种瓶颈 |
| 四 | attention 与分页 KV cache | 后端的选择<br/>共用的 `flash_attn_varlen_func`<br/>写入用 `slot_mapping`，读取用 `block_table`<br/>KV cache 的代价 |
| 五 | 张量并行的 all-reduce | 消息大小<br/>五种实现，逐个问接不接 |
| 六 | 推理特有的五类契约 | 输出预分配<br/>跨步的持久状态<br/>低比特权重格式，与攒 batch 的取舍<br/>采样<br/>可被 CUDA Graph 捕获<br/>汇总 |
| 七 | 本文小结 |  |
| 八 | 自测 | 9 道题 |

Table: 本文的章节安排

## 二、一步推理的逐算子来源

> **一层 decoder 的每个算子最终调用哪个库的 kernel？开编译与不开编译有什么不同？[^q2]**

### 1. Llama 3 8B 一层的形状

| 量 | 值 |
|---|---:|
| 层数 | 32 |
| hidden size | 4096 |
| query head 数 | 32 |
| KV head 数（[GQA](# "tip: Grouped-Query Attention，分组查询注意力：多个 query head 共用一组 K、V head。Llama 3 8B 是 32 个 query head 共用 8 个 KV head。")） | 8 |
| head 维度 | 128 |
| MLP 中间维度 | 14336 |
| 词表大小 | 128256 |

Table: Llama 3 8B 的结构参数

**这些量的意思**：

- hidden size 4096：每个 token 在层与层之间传的是一个 4096 维向量，一步 T 个 token 就是一个 `[T, 4096]` 的张量；
- attention 把这 4096 维切成 32 个 head，每个 128 维（32 × 128 = 4096）。每个 head 独立算一遍 attention，结果再拼回 4096 维；
- GQA 让 K、V 只有 8 个 head：每 4 个 query head 共用一组 K、V，所以 K、V 各只有 8 × 128 = 1024 维。KV cache 存的正是 K、V，head 少了，缓存就小了四倍；
- MLP 先把 4096 维升到 14336 维，过激活函数，再降回 4096 维；
- 词表 128256：最后一层输出的 4096 维向量要乘一个 `[128256, 4096]` 的矩阵，得到每个词的一个分数。

一层里的矩阵乘全是线性层。vLLM 把 q、k、v 三个投影合成一个 `qkv_proj`，把 MLP 的 gate 与 up 合成一个 `gate_up_proj`，每个都是一次 [GEMM](# "tip: General Matrix Multiply，通用矩阵乘。线性层 y = xWᵀ 就是一次 GEMM。")。按 `F.linear(x, W)` 的写法，输入 `x` 是 `[M, K]`，权重 `W` 是 `[N, K]`，输出是 `[M, N]`；M 是本步的 token 数：

| 投影 | K（输入维） | N（输出维） | 权重参数量 |
|---|---:|---:|---:|
| `qkv_proj` | 4096 | 6144（4096 + 1024 + 1024） | 25.2 M |
| `o_proj` | 4096 | 4096 | 16.8 M |
| `gate_up_proj` | 4096 | 28672（14336 × 2） | 117.4 M |
| `down_proj` | 14336 | 4096 | 58.7 M |
| `lm_head`（只在最后一层之后） | 4096 | 128256 | 525.3 M |

Table: Llama 3 8B 一层的四个投影与 lm_head 的形状

合成一个投影的做法，拿 `qkv_proj` 看：q、k、v 三个权重按行拼成一个 `[6144, 4096]` 的矩阵，输入 `x` 只乘一次，输出 `[T, 6144]` 再按列切成三段。

![qkv_proj 的合并权重、split 与 GQA 分组（Llama 3 8B，T 为本步 token 数）](/img/in-post/inference-side-operators-qkv-split.svg)

**说明**：

- 三个投影分开算要启动三个 GEMM、读三遍 `x`；合成一个只启动一次、读一遍。`split` 和之后按 head 切分都是视图（改形状和步长，不拷数据）；
- k、v 各只有 1024 列，是 GQA 的结果：q head 0 到 3 都和 k head 0、v head 0 做 attention；
- `gate_up_proj` 同理：`[28672, 4096]` 的权重前一半是 gate、后一半是 up，激活函数在输出上按列切开。

**参数量**：第三章算 decode 的代价时要用到「每步读一遍的权重」有多大，这里先算好。

| 部分 | 算式 | 参数个数 |
|---|---|---:|
| 一层四个投影 | 4096 × 6144 + 4096 × 4096 + 4096 × 28672 + 14336 × 4096 | 218.1 M |
| 32 层 | 32 × 218.1 M | 6.98 B |
| `lm_head` | 4096 × 128256 | 0.525 B |
| 合计 |  | 7.50 B |

Table: Llama 3 8B 每步要读一遍的权重

bf16 每个 2 字节，合计 15.0 GB。词嵌入表也是 0.525 B 个参数，但它按 token id 查表，一步只读几行，不计在内；算上它是 8.03 B，就是名字里的 8B。

### 2. 一层 decoder 的算子序列

#### 2.1 模型代码里看得见的算子

```python title="vllm/model_executor/models/llama.py：LlamaAttention 与 LlamaMLP 的 forward（v0.35.0，节选）"
class LlamaMLP(nn.Module):
    def forward(self, x):
        x, _ = self.gate_up_proj(x)
        x = maybe_fused_act_quant(self.act_fn, x, self.down_proj)
        x, _ = self.down_proj(x)
        return x


class LlamaAttention(nn.Module):
    def forward(self, positions, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        # !ref rope
        q, k = self.rotary_emb(positions, q, k)
        # !ref attn
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output
```

节选去掉了类型注解和 `__init__`。`LlamaDecoderLayer.forward` 在两段前面各调一次 RMSNorm，第二次起带残差。

**说明**：

- 模型代码里看得见的算子只有投影、[RoPE](# "tip: Rotary Position Embedding，旋转位置编码：按 token 的位置把 q、k 的每两个分量旋转一个角度。")、`self.attn` 和激活；
- [`self.attn`](#attn) 是 vLLM 的 `Attention` 层，它在里面又做了两件事：把本步的 K、V 写进 KV cache，再算 attention。这两件事在第四章展开；
- [`rotary_emb`](#rope) 只改 q、k，不改 v；
- `maybe_fused_act_quant` 看 `down_proj` 的输入要不要量化：要量化、又有合适的融合 kernel，就把激活和量化合成一次做完。本文是 bf16 权重，不量化，它就是 `self.act_fn(x)`。

#### 2.2 attention 算什么

对一个 token 的每个 q head，分三步算：

1. 拿它的 q（128 维）和这个请求所有已有 token 的 k 逐个做点积，得到一串分数；
2. 分数除以 $$\sqrt{128}$$ 后做 softmax，变成加起来为 1 的权重；
3. 用这些权重对同样那些 token 的 v 加权求和，得到这个 head 的 128 维输出。

32 个 head 的输出拼起来是 4096 维，交给 `o_proj`。prefill 时还要加因果掩码：第 i 个 token 只看位置 0 到 i，不看后面的。

#### 2.3 激活与残差

**激活 `SiluAndMul`**：`gate_up_proj` 的输出 `[T, 28672]` 前一半是 gate、后一半是 up，激活算 $$\text{silu}(g) \times u$$，其中 $$\text{silu}(g) = g \cdot \text{sigmoid}(g)$$，输出 `[T, 14336]`。用 6 个数手算一行（gate = [1, −1, 2]，up = [3, 4, 5]）：silu(gate) = [0.7311, −0.2689, 1.7616]，乘 up 得 [2.1932, −1.0758, 8.8080]（PyTorch 2.2.2 CPU 上 `F.silu(x[:3]) * x[3:]` 的输出）。

**残差**：每个半层的输出不直接往下传，而是加到一个 `residual` 张量上，下一个 RMSNorm 对「加完残差的和」做归一化。vLLM 把「加残差」和 RMSNorm 合成一个算子，所以下图里看不到单独的加法。

#### 2.4 一层至少启动 10 个 kernel

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Llama 3 8B 一层 decoder 的算子序列与 kernel 来源（vLLM v0.35.0，H100，默认开编译）
flowchart LR
    subgraph ATT["attention 半层"]
        direction TB
        A1["<b>input_layernorm</b><br/>• RMSNorm，第二层起带残差<br/>• Inductor 生成的 Triton kernel"]
        A2["<b>qkv_proj</b><br/>• F.linear → cuBLAS<br/>• [T, 4096] → [T, 6144]"]
        A3["<b>rotary_emb</b><br/>• 原地旋转 q、k<br/>• Inductor 生成的 Triton kernel"]
        A4["<b>unified_kv_cache_update</b><br/>• reshape_and_cache_flash（vLLM）<br/>• 写入本步 T 个 token 的 K、V"]
        A5["<b>unified_attention_with_output</b><br/>• flash_attn_varlen_func（FA3）<br/>• 按 block_table 读分页 KV"]
        A6["<b>o_proj</b><br/>• F.linear → cuBLAS<br/>• [T, 4096] → [T, 4096]"]
        A1 -- "x" --> A2
        A2 -- "q、k" --> A3
        A3 -- "k、v" --> A4
        A4 -- "先写后读" --> A5
        A5 -- "[T, 4096]" --> A6
    end
    subgraph MLP["MLP 半层"]
        direction TB
        B1["<b>post_attention_layernorm</b><br/>• 加残差后做 RMSNorm<br/>• Inductor 生成的 Triton kernel"]
        B2["<b>gate_up_proj</b><br/>• F.linear → cuBLAS<br/>• [T, 4096] → [T, 28672]"]
        B3["<b>act_fn（SiluAndMul）</b><br/>• silu(gate) × up<br/>• Inductor 生成的 Triton kernel"]
        B4["<b>down_proj</b><br/>• F.linear → cuBLAS<br/>• [T, 14336] → [T, 4096]"]
        B1 -- "x" --> B2
        B2 -- "[T, 28672]" --> B3
        B3 -- "[T, 14336]" --> B4
    end
    ATT -- "attention 输出" --> MLP
```

**说明**：

- T 是本步的 token 数：prefill 步是 8192，decode 步是 64。图里每一个方框，prefill 与 decode 走的都是同一个 kernel 来源；
- 一层里的 kernel 有四种来源：[cuBLAS](# "tip: NVIDIA 随 CUDA 提供的稠密线性代数库，矩阵乘的标准实现；PyTorch 在 CUDA 上的 F.linear 默认调用它。")（四个投影）、vLLM 自己的 CUDA kernel（KV 写入）、vLLM 维护的 FlashAttention 分支（attention）、[Inductor](# "tip: torch.compile 的默认后端：把捕获到的计算图编译成 GPU 代码，逐元素和规约类算子生成 Triton kernel，矩阵乘通常留给 cuBLAS。") 现场生成的 [Triton](# "tip: OpenAI 开源的 GPU 编程语言，用 Python 写按块计算的 kernel，由编译器生成 GPU 机器码。") kernel（归一化、RoPE、激活）；
- 按图里的方框数，一层至少 10 个 kernel（未用 profiler 实测），32 层就是 320 个，再加 embedding、最后一次归一化、`lm_head` 和采样。

### 3. 开编译与不开编译时各算子的 kernel

#### 3.1 两种运行方式

vLLM 有两种运行方式，同一个模型因此有两套 kernel：

- **不开编译**（`--enforce-eager`）：模型代码逐行在 Python 里执行。H100 上带残差的 RMSNorm 会调用 vLLM 手写的 `_C.fused_add_rms_norm`，这一个 kernel 同时做残差相加和归一化；
- **开编译**（默认）：vLLM 用 `torch.compile` 把整个模型的前向捕获成一张计算图，交给 Inductor 编译。归一化等层这时走 `forward_native`，也就是只用 PyTorch 原语写的参考实现。Inductor 把相邻的几个算子「融合」成一个 Triton kernel，中间结果留在寄存器里，不写回显存再读出来。

#### 3.2 逐个算子对照

| 算子 | 不开编译（`--enforce-eager`） | 开编译（默认） | 来源 |
|---|---|---|---|
| `embed_tokens` | ATen 的 `embedding` | Inductor 生成 | PyTorch |
| 两次 RMSNorm、最后的 `norm` | `_C.rms_norm`、`_C.fused_add_rms_norm` | 参考实现 `forward_native` 进图，由 Inductor 融合 | vLLM 或 Inductor |
| 四个投影 | `F.linear` → cuBLAS | 同左：Inductor 把矩阵乘留作外部调用 | cuBLAS |
| `rotary_emb` | `_C.rotary_embedding`，原地改 q、k | `forward_native`，由 Inductor 融合 | vLLM 或 Inductor |
| KV 写入 | `_C.reshape_and_cache_flash` | 同左，图在这里切开 | vLLM |
| attention | `flash_attn_varlen_func` | 同左，图在这里切开 | vLLM 维护的 FlashAttention 分支 |
| `act_fn` | `_C.silu_and_mul` | `F.silu(x[..., :d]) * x[..., d:]`，由 Inductor 融合 | vLLM 或 Inductor |
| `lm_head` | `F.linear` → cuBLAS | 同左，在编译图之外 | cuBLAS |
| 采样 | [FlashInfer](# "tip: 面向 LLM 推理的 kernel 库。不只有 attention，还有采样、通信融合等 kernel；vLLM 可以 attention 用别家、采样用它。") 的采样 kernel（`flashinfer.sampling` 的 top-k / top-p），或 vLLM 的 Triton kernel | 同左，在编译图之外 | FlashInfer 或 vLLM |

Table: Llama 一层与一步首尾的算子在两种运行方式下调用的 kernel（vLLM v0.35.0，CUDA）

**说明**：

- **投影、KV 写入和 attention 的调用路径不变**。变化集中在归一化、激活和 RoPE：在这个例子里，不开编译时调用 vLLM 手写实现，开编译时由 Inductor 把这些运算及相邻的加残差融成少数几个 Triton kernel；
- FlashInfer 是一个 kernel 库，既有 attention，也有采样。两者独立选择：这里的 attention 用 FlashAttention，采样仍可按条件使用 `flashinfer.sampling`（`vllm/v1/sample/ops/topk_topp_sampler.py` 里调用 `top_k_top_p_sampling_from_logits` 等函数）；
- 开编译时矩阵乘仍是 cuBLAS，Inductor 把它留作外部调用。

> [!NOTE] 什么时候 Inductor 会自己生成矩阵乘
> Inductor 有一个自动调优开关 `max_autotune`，打开后会拿几种 Triton 写法和 cuBLAS 比，选最快的。vLLM 只在编译某一个固定大小时才打开它；`compile_sizes` 默认为空，编译的是一整段大小范围，所以默认用不到：
>
> ```python title="vllm/compilation/compiler_interface.py：只对单一大小打开自动调优（v0.35.0）"
> def set_inductor_config(config: dict[str, Any], compile_range: Range) -> None:
>     if compile_range.is_single_size():
>         # for a specific batch size, tuning triton kernel parameters
>         # can be beneficial
>         config["max_autotune"] = envs.VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE
>         config["coordinate_descent_tuning"] = (
>             envs.VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING
>         )
> ```

#### 3.3 编译图在哪里切开

KV 写入和 attention 在编译图里是两个不透明的自定义算子 `vllm::unified_kv_cache_update` 与 `vllm::unified_attention_with_output`：编译器只知道它们的输入输出形状，看不到里面。它们在 `splitting_ops`（「在这些算子处把图切开」的列表）里，图在这两处切开，切出来的每一段单独编译，这两个算子留在段与段之间照常调用。第六章第 5 节讲为什么要这样切。

图的左列按一层的逻辑数据流从上到下排，不是 GPU kernel 的时间线。先由 `qkv_proj` 生成投影，再切出 Q、K、V，最后 `rotary_emb` 旋转 Q、K。切分在这里是张量视图，不单列为一个 kernel。

![一层 decoder 的 10 个算子在两种运行方式下的 kernel 与编译图的切分（vLLM v0.35.0，H100）](/img/in-post/inference-side-operators-compile-pieces.svg)

**说明**：

- 左列从上到下就是一层里数据流过的顺序。`rotary_emb` 排在 `qkv_proj` 之后，是因为 RoPE 旋转的是 Q 和 K，而 Q、K 要等 `qkv_proj` 把输入投影出来才有；它不像 GPT-2 的位置表那样在输入处加上去（两者的区别见[《从 GPT-2 到 Llama——五处改动与参数量》](/gpt2-to-llama-five-changes-and-parameter-count.html#2-位置表--rope)）；
- 切口每层两处，32 层的模型于是有 33 个编译段（不算切出去的 64 次自定义算子调用）：每段从上一层的 `o_proj` 开始，经过 MLP 半层，到下一层的 RoPE 为止；第一段从 `embed_tokens` 开始，最后一段以最后的 `norm` 结束；
- 段内的逐元素、按行算子（绿色）具体融成几个 Triton kernel，由 Inductor 按依赖决定；投影（蓝色）在两条路径上都是 cuBLAS；
- `splitting_ops` 的默认值来自 `CompilationConfig.set_splitting_ops_for_v1`：先放 attention 类算子，再追加 `unified_kv_cache_update`。同时追加的还有 MLA 用的 `unified_mla_kv_cache_update`，Llama 用不到。源码注释说 KV 写入带一个字符串参数（层名），放在图里会让 Inductor 没法让 32 层共用同一份编译结果，所以也切出去。

### 4. logits 与采样只算每个请求的最后一个位置

**logits**：最后一层（再经过一次 `norm`）输出每个 token 的 4096 维向量，乘 `lm_head` 的 `[128256, 4096]` 权重，得到 128256 个分数，词表里每个词一个，这就是 logits；采样从 logits 里挑出下一个 token。

prefill 步的 8192 个 token 都要过 32 层，因为每个 token 的 K、V 都要算出来存进缓存；但只有每个 prompt 的最后一个位置需要预测下一个 token。vLLM 的 model runner（负责组 batch、调用模型、采样的 GPU 端组件）在算 logits 之前先挑行：

```python title="vllm/v1/worker/gpu/model_runner.py：GPUModelRunner.sample 的开头（v0.35.0，节选）"
sample_hidden_states = hidden_states[input_batch.logits_indices]
logits = self.model_state.compute_sample_logits(sample_hidden_states)
```

`logits_indices` 记的是每个请求最后一个 token 在 batch 里的行号，也就是结束行号减 1（没有投机解码时）：

- prefill 步四个请求的结束行号是 2048、4096、6144、8192，只有 4 行进 `lm_head`；
- decode 步每个请求只有 1 行，64 行全选。

![logits_indices 只把每个请求的最后一行送进 lm_head（Llama 3 8B）](/img/in-post/inference-side-operators-logits-gather.svg)

**说明**：

- 挑行省下的是 `lm_head` 这个最大的投影：8192 行全算要 $$2 \times 8192 \times 4096 \times 128256 = 8.61 \times 10^{12}$$ FLOP，只算 4 行省掉其中的 8188 行，按 989 TFLOPS 算约 8.7 ms；
- 采样拿到的是 `[请求数, 128256]` 的 logits，prefill 与 decode 一样，每个请求一行。

### 5. prefill 与 decode 的来源表

| 计算 | 调用什么 | prefill 步的形状（4 × 2048 = 8192 个 token） | decode 步的形状（64 个请求 × 1 个 token） |
|---|---|---|---|
| 投影 | `F.linear` → cuBLAS | 输入 8192 行 | 输入 64 行 |
| 归一化、激活、RoPE | Inductor 生成的 Triton kernel | 8192 行 | 64 行 |
| KV 写入 | `reshape_and_cache_flash` | 写 8192 个 token 的 K、V | 写 64 个 token 的 K、V |
| attention | `flash_attn_varlen_func` | 每个请求 Q 长 2048 | 每个请求 Q 长 1，读 2049 个 token 的 KV |
| logits | `lm_head`，`F.linear` → cuBLAS | 4 行 | 64 行 |
| 采样 | 满足条件时用 FlashInfer 的 top-k / top-p，否则用 vLLM 的 Triton kernel | 4 行 | 64 行 |
| 两卡张量并行时的 all-reduce | 见第五章 | 每次 64 MiB | 每次 512 KiB |

Table: 一步 prefill 与一步 decode 的算子来源与形状（vLLM v0.35.0，Llama 3 8B，H100，默认配置）

**说明**：

- **两步用的是同一组调用**：vLLM v1 把 prefill 和 decode 放进同一个 batch、同一次 attention 调用里算，引擎不为两种阶段各备一套算子。同一个调用下面，cuBLAS 这样的库仍可能按形状挑不同的 kernel；
- 差的是形状：投影的行数、attention 的 Q 长度、all-reduce 的消息大小。下面三章各看一个，形状带来的后果在[第七章](#七本文小结)汇总。

## 三、GEMM 的算术强度由 M 决定

### 1. 手算一个 2 × 4 × 3 的矩阵乘

取 M = 2、K = 4、N = 3，`x` 是 2 × 4，`W` 是 3 × 4，算 `y = x Wᵀ`：

```python title="y = x Wᵀ 的三重循环（示意）"
for m in range(M):              # 2 行
    for n in range(N):          # 3 列
        acc = 0.0
        for k in range(K):      # 4 次乘加
            acc += x[m][k] * w[n][k]
        y[m][n] = acc
```

代入具体的数：`x` = [[1, 2, 3, 4], [0, 1, 0, 1]]，`W` = [[1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 1, 1]]，PyTorch 2.2.2 CPU 上 `F.linear(x, W)` 得 [[5, 5, 10], [1, 1, 2]]。

![2 × 4 × 3 矩阵乘的数值、计算量与读写量](/img/in-post/inference-side-operators-gemm-toy.svg)

**说明**：

1. 最内层每次做一个乘、一个加，共 2 FLOP（floating-point operation，一次浮点运算）；循环跑 M × N × K = 24 次，合计 $$2MKN = 48$$ FLOP；
2. 每个矩阵至少读或写一遍：`x` 8 个元素、`W` 12 个、`y` 6 个，共 26 个，bf16 每个 2 字节，合计 52 字节；
3. 算术强度（arithmetic intensity）= FLOP ÷ 字节 = 48 ÷ 52 = 0.92 FLOP/B，意思是每从显存搬 1 字节，能做多少次运算；
4. 算术强度高低取决于复用：`W` 的每个元素读进来一次，被 `x` 的 M 行各用一次。M 越大，读一遍权重摊到的运算越多。

### 2. 算术强度的一般形式

把上面的计数写成一般形式：

$$\text{FLOP} = 2MKN,\qquad \text{字节} = 2\,(MK + KN + MN)$$

$$\text{算术强度} = \frac{MKN}{MK + KN + MN} = \frac{1}{\dfrac{1}{M} + \dfrac{1}{K} + \dfrac{1}{N}}$$

**说明**：

1. 算术强度小于 M、K、N 中最小的那个。三个倒数里哪个最大，哪个维度就说了算；
2. 投影的 K、N 是几千到十几万，decode 的 M 是几十。M 远小于 K、N 时，$$\frac{1}{K}$$ 和 $$\frac{1}{N}$$ 可以忽略，算术强度接近 M。`down_proj` 在 M = 64 时是 $$1 / (\frac{1}{64} + \frac{1}{14336} + \frac{1}{4096}) = 62.7$$；
3. 字节数按「每个矩阵只读写一遍」算，是下限。真实 kernel 分块时会重复读一部分输入，算术强度只会更低。

**屋顶模型**：一个 kernel 的耗时有两个下限，算不完和搬不完：

$$t \ge \frac{\text{FLOP}}{989\ \text{TFLOPS}},\qquad t \ge \frac{\text{字节}}{3.35\ \text{TB/s}}$$

两个取大的那个。换成「每秒能做多少 FLOP」：可达算力 = min(989 TFLOPS, 3.35 TB/s × 算术强度)。两条线相交的地方叫拐点，在 989 ÷ 3.35 = 295 FLOP/B。**算术强度低于 295 时，算子的速度由显存带宽决定（带宽受限）；高于 295 时由算力决定（算力受限）**。

**例子**：`down_proj` 在 M = 64 时算术强度 62.7，可达算力最多 3.35 × 62.7 = 210 TFLOPS，是峰值 989 的 21%；剩下 79% 的算力在等数据。

更完整的推导见[《现代 LLM 结构（02）：前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)。

### 3. Llama 3 8B 的五个投影在屋顶模型上的位置

| 投影 | M = 1 | M = 8 | M = 64 | M = 512 | M = 2048 | M = 8192 | 越过拐点 295 需要的 M |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qkv_proj` | 1.0 | 8.0 | 62.4 | 424 | 1117 | 1891 | 336 |
| `o_proj` | 1.0 | 8.0 | 62.1 | 410 | 1024 | 1638 | 345 |
| `gate_up_proj` | 1.0 | 8.0 | 62.9 | 448 | 1303 | 2493 | 322 |
| `down_proj` | 1.0 | 8.0 | 62.7 | 441 | 1247 | 2294 | 325 |
| `lm_head` | 1.0 | 8.0 | 63.0 | 454 | 1351 | 2674 | 319 |

Table: 五个投影在不同 M 下的算术强度（FLOP/B，bf16）

![down_proj（K = 14336，N = 4096，bf16）在 H100 屋顶模型上的位置](/img/in-post/inference-side-operators-roofline.svg)

**说明**：

- 表里每个数都用上一节的公式算：`qkv_proj` 在 M = 64 时是 $$1 / (\frac{1}{64} + \frac{1}{4096} + \frac{1}{6144}) = 62.4$$；
- M ≤ 64 时，五个投影的算术强度都几乎等于 M，与 K、N 无关；
- 最后一列解 $$1 / (\frac{1}{M} + \frac{1}{K} + \frac{1}{N}) = 295$$ 得到：`down_proj` 是 $$\frac{1}{M} = \frac{1}{295} - \frac{1}{14336} - \frac{1}{4096}$$，M = 325。越过拐点要 M ≥ 319 到 345。**decode 的 M 是本步的请求数，64 个请求时算术强度约 63，只有拐点的五分之一；prefill 的 M 是本步的 token 数，8192 时在拐点的 5 倍以上**；
- 一个 batch 里 prefill 与 decode 混在一起时，M 是两者的 token 数之和。

### 4. 同一个 `F.linear`，两种瓶颈

把一步里全部投影加起来（32 层的四个投影，加上 `lm_head`）：

| | decode 步（M = 64） | prefill 步（M = 8192，`lm_head` 只算 4 行） |
|---|---:|---:|
| 读权重 | 15.0 GB，按 3.35 TB/s 至少 4.48 ms | 15.0 GB，至少 4.48 ms |
| 计算 | 0.96 TFLOP，按 989 TFLOPS 至少 0.97 ms | 114 TFLOP，至少 116 ms |
| 瓶颈 | 读权重 | 计算 |

Table: 一步里全部投影的访存与计算下限（Llama 3 8B，bf16，H100）

表里的数：读权重 15.0 GB ÷ 3.35 TB/s = 4.48 ms；decode 计算 2 × 7.50 B × 64 = 0.96 TFLOP，÷ 989 TFLOPS = 0.97 ms。把 M 从 1 扫到 1024，两个下限画在一起：

![一步全部投影的时间下限随 M 的变化（Llama 3 8B，bf16，H100）](/img/in-post/inference-side-operators-batch-bound.svg)

**说明**：

- **decode 的投影时间由读一遍权重决定**，算力只用了约五分之一。batch 从 64 涨到 128，权重还是读一遍，计算翻倍（0.97 ms → 1.94 ms），单步下限仍是 4.48 ms，每个 token 摊到的时间从 70 µs 降到 35 µs：这是推理服务要攒大 batch 的原因，也是第六章低比特权重格式的出发点；
- 两条线在 M ≈ 295 处相交，正好是 H100 的拐点：全部投影合起来看，也是 M 超过拐点才转为算力受限。M = 512 时下限变成计算的 7.77 ms；
- prefill 的投影是标准的算力受限问题，和训练的前向形状相近；
- 两者调用的都是 `F.linear`，**换形状不换调用**。按形状挑 [tile](# "tip: GEMM kernel 把输出矩阵切成固定大小的块（如 128 × 128），每个线程块算一块；块大小决定片上存储的用量和输入的复用次数。") 和 kernel 的是 cuBLAS 自己的启发式，对 vLLM 不可见。

> [!NOTE] 换一块卡，小批就可能换 kernel
> M 小到个位数时，cuBLAS 不一定挑得好，vLLM 用 CuTe DSL 写了一个专给「瘦」矩阵用的 GEMM，并附一张实测表：哪种显卡、哪种权重形状、几个 token 时它比 cuBLAS 快 5% 以上，才记进表里。拿 `qkv_proj`（权重 `[6144, 4096]`）看：
>
> | 本步 token 数 M | H100 | B200 |
> |---:|---|---|
> | 1、2 | cuBLAS | vLLM 的 skinny GEMM |
> | 4、64、8192 | cuBLAS | cuBLAS |
>
> Table: `qkv_proj` 在两种显卡上用哪个 GEMM（vLLM v0.35.0，bf16，无 bias，`skinny_gemm_plans.py`）
>
> 表里只有 B200、B300 和 DGX Spark 的条目，没有 H100，所以本文的例子全部走 `F.linear`。

## 四、attention 与分页 KV cache

> **prefill 和 decode 的 attention 在 H100 上是同一次调用吗？decode 步读 KV 的字节数和读权重相比谁多？[^q3]**

### 1. Hopper 上的 attention 后端是 `FLASH_ATTN`

vLLM 把 attention 的实现叫**后端**（backend）。同一个 `Attention` 层，背后可以是 FlashAttention、[FlashInfer](# "tip: 面向 LLM 推理的 kernel 库，提供 attention、采样、通信融合等 kernel，vLLM 和 SGLang 都在用。")、Triton 等几家的 kernel，各自要求的 KV cache 布局不同，所以构造层时选定一个，之后整个进程都用它。

怎样选？按 GPU 的 [compute capability](# "tip: NVIDIA 给每代 GPU 架构的版本号：A100 是 8.0，H100 是 9.0，B200 是 10.0。kernel 用到的硬件指令（如 Hopper 的 TMA、WGMMA）只在对应版本上有。") 取一张有序的候选表，每个后端检查自己能不能做，合格的里面取排位最靠前的：

![Llama 3 8B 在 H100 与 B200 上选到哪个 attention 后端（候选表只画前三项）](/img/in-post/inference-side-operators-backend-pick.svg)

用 `--attention-backend` 指定了后端时只检查那一个，不合格就报错。

| GPU | compute capability | 第一候选 | 实际 kernel |
|---|---|---|---|
| H100 | 9.0 | `FLASH_ATTN` | FlashAttention 第 3 版（FA3） |
| B200 | 10.0 | `FLASHINFER` | FlashInfer 的 attention kernel |

Table: H100 与 B200 上默认的 attention 后端（Llama 类 dense 模型）

**说明**：

- `FLASH_ATTN` 用的 [FlashAttention](# "tip: 一种分块计算 attention 的 kernel：把 Q、K、V 按块读进片上存储，在块内做 online softmax，不把 T × T 的分数矩阵写回显存。") 不是上游的 `flash-attn` 包，而是 `vllm.vllm_flash_attn`：`cmake/external_projects/vllm_flash_attn.cmake` 在构建时从 `vllm-project/flash-attention` 这个分支拉取一个钉死的提交（`1b32c5ca…`）编进 vLLM 的 wheel；
- `fa_utils.get_flash_attn_version` 在 compute capability 9.0 上默认选第 3 版，10.0 上选第 4 版，其他选第 2 版；
- vLLM v0.35.0 的 `csrc/` 下没有给 CUDA 用的 paged attention kernel，`paged_attention` 只在 `csrc/rocm/` 下有实现，给 ROCm 后端用。**H100 上 attention 的 kernel 来自一个 vLLM 维护的外部分支，KV 写入的 kernel 来自 vLLM 自己**。

候选表的完整顺序、每个后端的能力检查和选不到时的报错，见[《attention 后端与 KV cache（下）》的「什么时候选哪种后端」](/attention-backends-selection-and-integration.html#二什么时候选哪种后端)；各后端的做法与 KV cache 布局见同一篇的[「现有后端各是怎么做的」](/attention-backends-layout-write-and-read.html#六现有后端各是怎么做的)。

### 2. prefill 与 decode 共用一次 `flash_attn_varlen_func`

#### 2.1 长短不一的请求怎样拼成一次调用

一个 batch 里各请求的 query 行数不同（prefill 2048，decode 1），补齐成矩形会浪费计算。`flash_attn_varlen_func` 的办法是首尾相接，再用几个数组说明怎样切开：

- `cu_seqlens_q`：每个请求的 query 从哪一行到哪一行；
- `seqused_k`：每个请求的 KV 有多长；
- `block_table`：每个请求的 KV 存在哪些块里。

参数 `k`、`v` 传的是整个 KV cache，不是本步算出的 K、V：kernel 按 `block_table` 自己去缓存里读，本步新写入的已经在里面。用一个混合 batch 看：

![一次 flash_attn_varlen_func 怎样同时算 decode 与 prefill 请求（混合 batch 示例）](/img/in-post/inference-side-operators-varlen.svg)

**说明**：

- A、B 是两个 decode 请求：A 已有 20 个 token，KV 在块 7 和块 3；B 已有 5 个 token，KV 在块 5。D 是一个刚进来的 6 token 请求，被分到块 4；
- `cu_seqlens_q` = [0, 1, 7, 8]：第 0 行属于 A，第 1–6 行属于 D，第 7 行属于 B；
- D 的打分矩阵是下三角（因果掩码），A、B 只有一行，看得到自己全部的历史。

#### 2.2 两步的差别全在元数据里

| 元数据 | prefill 步 | decode 步 |
|---|---|---|
| `query_start_loc`（`cu_seqlens_q`） | [0, 2048, 4096, 6144, 8192] | [0, 1, 2, …, 64] |
| `max_query_len` | 2048 | 1 |
| `seq_lens`（`seqused_k`） | 每个请求 2048 | 每个请求 2049 |
| `block_table` | 4 行，每行 32 个块号 | 64 行，每行 33 个块号 |

Table: 例子里两步 attention 的元数据（每块 64 个 token，v0.35.0 的默认值）

#### 2.3 batch 再大，读 KV 也摊不薄

投影的权重由整个 batch 共用；decode 的 attention 不同，每个请求读的是自己的 KV。一层里每个 KV head 的一个 token 占 K、V 各 128 个 bf16，共 512 字节；它被 4 个 query head 共用，每个 query head 对它做一次点积和一次加权求和，各 128 次乘加、256 FLOP，4 个 head 合计 4 × 2 × 256 = 2048 FLOP：

![decode attention 中一个历史 token 的一个 KV head 被 4 个 q head 共用（Llama 3 8B）](/img/in-post/inference-side-operators-gqa-reuse.svg)

**decode attention 的算术强度 = 2048 ÷ 512 = 4 FLOP/B，与 batch 大小无关**，比 M = 64 的投影还低一个数量级。投影里一份权重被 batch 里所有 token 共用，attention 里一份 KV 只被它所属请求的那一个 token 用（GQA 让它多被 4 个 head 用）。

这次调用的全部参数、`FLASH_ATTN` 的 KV cache 物理布局，见[《attention 后端与 KV cache（上）》的「`FLASH_ATTN`：K、V 拼在最后一维，按 `block_table` 读」](/attention-backends-layout-write-and-read.html#1-flash_attnkv-拼在最后一维按-block_table-读)。

### 3. KV 写入用 `slot_mapping`，读取用 `block_table`

请求会生成多少 token 事先不知道，按最大长度给每个请求预留一段连续显存会大量浪费。所以 vLLM 把 KV cache 切成固定大小的块：

- 一块放 `block_size` 个 token（v0.35.0 默认 64），请求长到哪里就要一块，块在显存里不必相邻；
- 每个请求在 `block_table` 里有一行，记下自己的块号；
- 一个 token 在缓存里的位置叫 slot，slot 号 = 块号 × `block_size` + 块内偏移。

一步里这两张表由四个来源不同的环节写和读：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一步推理里 block_table 与 slot_mapping 的写读顺序（vLLM v0.35.0）
flowchart TB
    S1["<b>调度器（CPU）</b><br/>• 给新 token 分配块<br/>• 块号追加到请求的 block_table 行"]
    S2["<b>_compute_slot_mappings_kernel</b><br/>• vLLM 的 Triton kernel<br/>• 每步算一次，32 层共用<br/>• 输出 slot_mapping，补齐行写 -1"]
    S3["<b>reshape_and_cache_flash（每层一次）</b><br/>• vLLM 的 CUDA kernel<br/>• 按 slot_mapping 写本步的 K、V，见 -1 跳过"]
    S4["<b>flash_attn_varlen_func（每层一次）</b><br/>• vLLM 维护的 FlashAttention 分支<br/>• 按 block_table 读全部历史 K、V"]
    S1 -- "block_table 拷到 GPU" --> S2
    S2 -- "slot_mapping" --> S3
    S3 -- "先写后读" --> S4
    S1 -- "block_table、seq_lens" --> S4
```

**说明**：

- `slot_mapping` 只在每步开始时算一次，32 层共用；每层各调一次写入和一次 attention；
- **写入用 slot_mapping，读取用 block_table**：写的是本步的几个 token，按 token 寻址最直接；读的是一个请求的全部历史，按块寻址才能让 kernel 一次搬一整块；
- 写入的 kernel 来自 vLLM，读取的 kernel 来自 FlashAttention 分支，两者必须对 KV cache 的布局有同样的理解。这是第六章第 2 节的契约。

`slot_mapping` 的逐个 token 的算法、KV cache 的形状和步长、写入 kernel 的源码，见[《attention 后端与 KV cache（上）》的「block、block_size、block_table、slot_mapping」](/attention-backends-layout-write-and-read.html#4-blockblock_sizeblock_tableslot_mapping)与[「自己实现一个带分页 KV cache 的 attention」](/attention-backends-layout-write-and-read.html#三自己实现一个带分页-kv-cache-的-attention)。

下面用 `block_size` = 16 走一遍，格子少一些，算法和 64 完全相同：

{% include anim.html name="inference-side-operators-slot-mapping-steps" title="slot_mapping 的合成、KV 写入与按 block_table 读回的逐步演示（KV cache 只画用到的 5 个块）" %}

### 4. KV cache 的代价

一个 token 在一层里存 8 个 KV head 的 K、V 各 128 个 bf16：8 × 2 × 128 × 2 = 4096 字节；32 层共 128 KiB。

| | prefill 步 | decode 步 |
|---|---:|---:|
| 本步写入 | 8192 × 128 KiB = 1 GiB | 64 × 128 KiB = 8 MiB |
| 本步 attention 读 | 每个请求读自己 prompt 的 KV，在 kernel 内分块复用 | 64 × 2049 × 128 KiB = 16.0 GiB |
| 一个 2048 token 请求常驻 | 256 MiB | 256 MiB |

Table: 例子里两步的 KV cache 读写量（32 层合计）

decode 步把权重和 KV 加在一起，换几个上下文长度：

![64 个请求的 decode 步从显存读的字节随上下文长度的变化（Llama 3 8B，bf16，H100）](/img/in-post/inference-side-operators-decode-bytes.svg)

**说明**：

- decode 步读 KV 的 16.0 GiB（17.2 GB）比读权重的 15.0 GB 还多，按 3.35 TB/s 至少 5.1 ms。**上下文越长，decode 的时间越由读 KV 决定**：已有 4096 个 token 时 KV 占一步读量的七成，下限从 4.48 ms 涨到 14.74 ms；
- 这个代价是用显存换计算：不存 KV，每步就要把每个请求的全部历史 token 重算一遍 K、V 投影。

## 五、张量并行的 all-reduce 按消息大小选实现

> **假设把单卡换成两卡张量并行（TP=2），一步 decode 与一步 8K prefill 的 all-reduce 各走哪个实现？[^q4]**

Llama 3 8B 一块 H100 就放得下。这一章假设把它换成两卡 [TP](# "tip: Tensor Parallelism，张量并行：把一层的权重按列或按行切到多张卡上，每张卡算一部分，再用集合通信合并。")，看多出来的通信算子。

### 1. 一步里的 all-reduce 消息多大

vLLM 的 Llama 用两种切法交替：

- `qkv_proj`、`gate_up_proj` 是列并行：按输出维切，每张卡拿一半的 head 和一半的 MLP 中间维，各算各的，不需要通信；
- `o_proj`、`down_proj` 是行并行：按输入维切，每张卡算出的是完整形状 `[T, 4096]` 的**部分和**，两张卡的部分和相加才是正确结果。

**all-reduce** 是一种集合通信：每张卡拿出一个同形状的张量，通信后每张卡都得到所有卡的张量逐元素相加的和。用 4 个数的输入、2 个数的输出手算一遍：

![两卡 RowParallelLinear 的部分和与 all-reduce（玩具数值与真实规模）](/img/in-post/inference-side-operators-row-parallel.svg)

**说明**：

- 不切分时 `y` = [1 + 0 + 6 + 4, 0 + 2 + 3 − 4] = [11, 1]；
- 切成两半后，GPU 0 只算得出前两列的贡献 [1, 2]，GPU 1 算出后两列的 [10, −1]，哪一份单独拿去做归一化都是错的，加起来才对；
- 部分和的形状和完整结果一样，所以消息大小由 `[T, 4096]` 决定，和卡数无关。

`o_proj` 和 `down_proj` 每层各一次，嵌入层 `VocabParallelEmbedding` 在 TP > 1 时也要一次（每张卡只有一半词表，查不到的行填 0，再相加），每次的消息都是完整的 `[T, 4096]`；一步 1 + 32 × 2 = 65 次：

| | prefill 步（T = 8192） | decode 步（T = 64） |
|---|---:|---:|
| 一次 all-reduce 的消息 | 8192 × 4096 × 2 B = 64 MiB | 64 × 4096 × 2 B = 512 KiB |
| 一步的次数 | 65 | 65 |

Table: 两卡张量并行时一次 all-reduce 的消息大小（bf16）

### 2. 同一个 all-reduce 的五种实现

两步的消息差 128 倍。小消息比谁发起得快，大消息比谁搬得快，没有一种实现两头都快，所以 vLLM v0.35.0 在 H100 上备了五种：

| 实现 | 来自哪里 | 什么时候用（H100，默认配置） | 两卡上限 | 四卡上限 |
|---|---|---|---|---|
| all-reduce + 加残差 + RMSNorm 融成一个 kernel | FlashInfer | 开编译时 | 64 MiB（8192 个 token） | 2 MiB（256 个 token） |
| 单独的 all-reduce | FlashInfer | 没融合的 | 64 MiB | 2 MiB |
| custom all-reduce | vLLM 自己的 `csrc/custom_all_reduce.cuh` | 上一项不接 | 小于 8 MiB | 小于 8 MiB |
| 对称内存 all-reduce | PyTorch 的 `torch.ops.symm_mem` | 上一项不接；[多播](# "tip: multicast：NVSwitch 提供的硬件功能，一次写可以同时送到多张卡，一次读可以在交换机里把多张卡的值相加（NVLink SHARP）。")可用 | 64 MiB | 32 MiB |
| NCCL | NVIDIA 的集合通信库，vLLM 用 `ctypes` 直接调 | 前面都不接 | 不限 | 不限 |

Table: 一次 all-reduce 在 H100 上的五种实现与各自的条件（vLLM v0.35.0）

没被融合的 all-reduce，每次调用都按表里的顺序逐个问「这个张量你接不接」，第一个答应的执行：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：没融合的 all-reduce 每次调用怎样选实现（vLLM v0.35.0，H100，两卡与四卡）
flowchart TB
    IN["<b>一次 all-reduce</b><br/>• 消息 = token 数 × 4096 × 2 字节"]
    Q1{"FlashInfer：两卡不超过 64 MiB，四卡不超过 2 MiB？"}
    Q2{"vLLM custom：小于 8 MiB？"}
    Q3{"对称内存：两卡不超过 64 MiB，四卡不超过 32 MiB？"}
    FI["<b>FlashInfer 单独的 all-reduce</b><br/>• 两卡：512 KiB、4 MiB、64 MiB 都在这里<br/>• 四卡：512 KiB"]
    CU["<b>custom all-reduce</b><br/>• 四卡：4 MiB"]
    SY["<b>对称内存 all-reduce</b><br/>• 四卡：8 到 32 MiB"]
    NC["<b>NCCL</b><br/>• 四卡：64 MiB"]
    IN --> Q1
    Q1 -- "接" --> FI
    Q1 -- "不接" --> Q2
    Q2 -- "接" --> CU
    Q2 -- "不接" --> Q3
    Q3 -- "接" --> SY
    Q3 -- "不接" --> NC
```

拿三种批大小走一遍。两卡时，不管开不开编译，三种都由 FlashInfer 接；换成四卡，FlashInfer 的上限降到 2 MiB，后面几种才轮得到：

| 本步 token 数 | 消息 | 两卡，开编译（默认） | 两卡，不开编译 | 四卡，开编译（默认） | 四卡，不开编译 |
|---:|---:|---|---|---|---|
| 64（本文的 decode） | 512 KiB | 融合 kernel | FlashInfer 单独的 all-reduce | 融合 kernel | FlashInfer 单独的 all-reduce |
| 512 | 4 MiB | 融合 kernel | FlashInfer 单独的 all-reduce | 不融合，vLLM custom all-reduce | vLLM custom all-reduce |
| 8192（本文的 prefill） | 64 MiB | 融合 kernel | FlashInfer 单独的 all-reduce | 不融合，NCCL | NCCL |

Table: 三种批大小的 all-reduce 各走哪个实现（Llama 3 8B，H100，FlashInfer 可用）

**说明**：

- **不开编译时每次调用都重新选**，代码在 `CudaCommunicator.all_reduce`。所以四卡时，同一个进程里的 decode 步和 prefill 步会走不同的实现；
- **开编译时提前选好**：编译 pass 在图里找「all-reduce 之后紧跟加残差和 RMSNorm」的地方，换成 FlashInfer 的融合 kernel，通信、加残差、归一化一次做完，中间的 `[T, 4096]` 不落显存。Llama 的每一次 all-reduce 后面都正好是下一个 RMSNorm，65 次全部符合；
- FlashInfer 的上限随卡数变，融合和单独的 all-reduce 查的是同一张表：两卡 64 MiB，四卡 2 MiB（256 个 token），八卡 0.5 MiB（64 个 token）。四卡、八卡时，8192 个 token 的 prefill 都超过上限，不融合，all-reduce 回到逐个问的那条路。

三类数据通路和每种实现的做法见[《通信算子——all-reduce 及其与计算的重叠》的「现有实现：数据在卡之间的三种走法」](/communication-operators-all-reduce-and-overlap.html#四现有实现数据在卡之间的三种走法)，每次调用的判断链见[「每次调用怎样选」](/communication-operators-all-reduce-and-overlap.html#五每次调用怎样选)，融合 pass 的模式、替换与上限见[「编译：和后面的 RMSNorm 合成一个 kernel」](/communication-operators-all-reduce-and-overlap.html#3-编译和后面的-rmsnorm-合成一个-kernel)。

## 六、推理特有的五类契约

前四章里，有些算子的 schema 和调用方式与一个普通的前向函数不一样：输出由调用者传进来，KV cache 被原地改写，权重有自己的存储格式，采样只承诺分布相同，kernel 要能被录进图里。这五类要求不属于数学语义，属于推理引擎与算子之间的约定，本文把它们叫推理特有的契约。最后一类训练也有一部分，第 6 节逐条说明。每一类在这里说清它是什么、为什么推理才有，并举一个例子；实现放在《算子开发》系列里对应的那一篇。

### 1. 输出预分配，作为可变参数传入

```cpp title="csrc/torch_bindings.cpp：silu_and_mul 的 schema（v0.35.0）"
ops.def("silu_and_mul(Tensor! result, Tensor input) -> ()");
```

```python title="vllm/model_executor/layers/activation.py：SiluAndMul.forward_cuda（v0.35.0）"
def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    output_shape = x.shape[:-1] + (d,)
    out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
    self.op(out, x)
    return out
```

attention 也是这样：`Attention.forward` 先 `torch.empty` 出 `output`，再把它传给自定义算子 `unified_attention_with_output`，这个算子注册时声明 `mutates_args=["output", "output_block_scale"]`，返回 `None`。

**说明**：

- `Tensor!` 表示 kernel 原地写这个参数，`-> ()` 表示没有返回值：**内存由调用者分配，kernel 只往里写**；
- 第一个理由是调用者能决定输出放在哪：attention 的 `output` 先按 `[T, 32 × 128]` 分配，再 `view` 成 `[T, 32, 128]` 传进去，`flash_attn_varlen_func` 只写前 `num_actual_tokens` 行（整图 CUDA Graph 时这个数已经含补齐的行）；
- 第二个理由是 CUDA Graph。`unified_attention_with_output` 上的装饰器 `eager_break_during_capture` 的文档写明：被它装饰的算子必须写进调用者提供的输出，「返回一个新张量，每次重放地址都会变，下游的图段就会失效」；
- 代价是正确性压到了调用者身上：形状、步长、数据类型分配错了，kernel 不一定报错。

拿一个 50 个请求的 decode 步看（CUDA Graph 把它补齐到 56，第 5 节讲补齐）：

![decode 50 个请求补齐到 56 时 attention 的输出缓冲区由谁分配、谁写](/img/in-post/inference-side-operators-attn-output.svg)

**说明**：

- `output` 按补齐后的 56 行分配，attention 只写真实的 50 行；补齐的 6 行内容未定义，后面的 `o_proj` 照样把它们算一遍，结果在采样前被 `logits_indices` 丢掉；
- 调用者分配、算子只写，和[《算子接入——把 kernel 接进 PyTorch 和 vLLM》的「schema：调用者分配输出」](/operator-integration-pytorch-and-vllm.html#2-schema调用者分配输出)里 `_C.rms_norm` 的 `Tensor! result` 是同一种 schema；不同的是这里的输出缓冲区还要在 CUDA Graph 重放之间保持地址不变。

### 2. 跨步的持久状态：原地写 KV cache

```cpp title="csrc/torch_bindings.cpp：reshape_and_cache_flash 的 schema（v0.35.0）"
ops.def(
    "reshape_and_cache_flash(Tensor key, Tensor value,"
    "                        Tensor! key_cache,"
    "                        Tensor! value_cache,"
    "                        Tensor slot_mapping,"
    "                        str kv_cache_dtype,"
    "                        Tensor k_scale, Tensor v_scale) -> ()");
```

**说明**：

- schema 把 `key_cache`、`value_cache` 标成 `Tensor!`：**KV cache 是一个跨步存在的状态，每一步原地追加，直到请求结束才释放**。推理逐个 token 生成，历史 token 的 K、V 每一步都要再读；训练一次前向处理整条序列，K、V 在本步反向用完就释放，没有这类算子；
- 契约的内容有三条：只写 `slot_mapping` 指定的位置，-1 跳过；按后端定义的 KV cache 形状与步长顺序写，读写两端理解一致；KV 用 FP8 存储时，按 `k_scale`、`v_scale` 量化；
- 为了什么：decode 步只为 64 个新 token 算 K、V 投影，而不是为 64 × 2049 个；代价是每个 token 128 KiB 常驻显存（第四章第 4 节）；
- 违反的后果是悄悄出错：布局理解不一致或不跳过 -1，会写坏别的请求的 KV，不报任何错。写入与 attention 的先后也属于这条契约：attention 排到写入前面，本步新 token 的 K、V 还没进缓存，读到的是那个 slot 里的旧数据。

`Attention` 层怎样保证先写后读、开编译时这个顺序靠什么维持，见[《attention 后端与 KV cache（下）》的「`Attention` 层：先写 KV 再算」](/attention-backends-selection-and-integration.html#2-attention-层先写-kv-再算)；一个后端要实现哪些方法见同一篇的[「一个后端的三个类」](/attention-backends-selection-and-integration.html#三一个后端的三个类)。

### 3. 低比特权重格式

#### 3.1 少读字节：4 bit 存，用时解回来

第三章算过，decode 的投影时间由读权重决定。权重从 bf16 换成 4 bit，要读的字节变成约四分之一（不计 scale 时 3.75 GB，读权重的下限约 1.12 ms）：一组权重（常见的组大小是沿输入维相邻的 128 个）除以一个共同的缩放系数 scale，取整成 16 个整数之一存下来，kernel 在乘之前从显存读出整数、在寄存器里乘回 scale，解量化后的 bf16 权重从不写回显存。拿 8 个权重算一遍：

![8 个 bf16 权重量化成 4 bit、打包成一个 int32 再解量化的逐步数值](/img/in-post/inference-side-operators-int4-pack.svg)

16 字节变成 4 字节，外加这一组共用的一个 scale；代价是解出来的数和原值差一点，最多差 0.019。精度上的影响见[《高效推理与压缩（03）：训练后量化：误差模型、GPTQ、AWQ 与旋转》](/post-training-quantization-gptq-awq-and-rotation.html)。

| 权重格式 | 每个权重 | 一步读的权重 | 读权重的下限（3.35 TB/s） |
|---|---:|---:|---:|
| bf16 | 16 bit | 15.0 GB | 4.48 ms |
| 4 bit，组大小 128，每组一个 bf16 的 scale | 4 + 16 ÷ 128 = 4.125 bit | 15.0 GB × 4.125 ÷ 16 = 3.87 GB | 1.15 ms |

Table: Llama 3 8B 的权重换成 4 bit 后 decode 步读权重的下限（H100）

#### 3.2 权重格式属于选中的 kernel

- **显存里的权重格式属于选中的 kernel**，不是 checkpoint 的格式。同一种量化格式有多个实现，按性能排成候选表，加载模型时逐个检查，第一个能做的胜出；选中之后，权重被重排成这个 kernel 自己的布局，换 kernel 就要重新重排；
- 例子：H100 上一个对称 4 bit、组大小 128、bf16 激活的 GPTQ 模型，候选表第一项 `CutlassW4A8LinearKernel` 要求 FP8 激活，拒绝；第二项 `MacheteLinearKernel` 接受，加载后调用 `machete_prepack_B` 重排权重；
- 这是推理侧独有的：训练要对权重求梯度、更新权重，权重必须保持在可以直接运算的格式里；推理的权重只读，可以为某一个 kernel 重排到最适合它读取的样子。

#### 3.3 换成 4 bit 之后，batch 还要不要攒大

少读字节和攒大 batch 都是为了不让读权重拖住时间。拿 `gate_up_proj`（K = 4096，N = 28672）算两种权重各攒到多少才转为算力受限：

| 权重 | batch | 读写的下限 | 计算的下限 | 谁决定时间 |
|---|---:|---:|---:|---|
| bf16 | 64 | 71.4 µs | 15.2 µs | 读写 |
| bf16 | 256 | 约 75 µs（其中权重 70 µs） | 61 µs | 读写 |
| 4 bit（不计 scale） | 64 | 18.8 µs | 15.2 µs | 两者接近 |
| 4 bit（不计 scale） | 256 | 约 22 µs | 61 µs | 计算 |

Table: `gate_up_proj` 在两种权重格式、两种 batch 下的时间下限（H100，计算按 bf16）

**说明**：

- bf16 的转折点在 322 个请求。没到之前，多一个请求几乎不增加时间，值得继续攒；
- 4 bit 只读四分之一的权重，转折点降到约 81。再往上，每多一个请求就多一份计算时间；
- **少读字节和攒大 batch 解决的是同一件事，做了一样，另一样的收益就变小**。

量化与打包的手算、各 kernel 的权重布局见[《低比特线性层》的「低比特线性层算什么」](/low-bit-linear-layer-operators.html#二低比特线性层算什么)与[「现有实现的做法」](/low-bit-linear-layer-operators.html#四现有实现的做法)，候选表与选择循环见[「vLLM 怎样选 kernel」](/low-bit-linear-layer-operators.html#六vllm-怎样选-kernel)与[「把自己的 kernel 接进 vLLM」](/low-bit-linear-layer-operators.html#七把自己的-kernel-接进-vllm)。

### 4. 采样：结果按分布定义，不逐位可比

采样是生成的最后一步，训练里没有对应的算子。它把每个请求的一行 logits（`[请求数, 128256]`）变成一个 token id：先按 temperature 缩放，再按 top-k、top-p 过滤，最后从过滤后的分布里随机抽一个。用只有 5 个 token 的词表看：

![5 个 token 的词表上 top-k、top-p 与 Gumbel-max 抽样（temperature 1）](/img/in-post/inference-side-operators-sampling-toy.svg)

最右一列是抽 20 万次的频率：0.7336 和 0.2664，与过滤后的概率 0.7311、0.2689 很接近，但不会逐位相等。单看一次抽样，抽到 token 0 还是 token 1 都不算错。

契约和前向算子不同：**前向算子的「对」用容忍度定义，采样算子的「对」用分布定义**。`Sampler.sample` 在两个实现之间选：

- FlashInfer 的采样 kernel（`flashinfer.sampling` 的 top-k / top-p）。`flashinfer_sample` 的文档写着：它和 PyTorch 原生的 `random_sample`「在统计上等价」，用拒绝采样避免对整张 logits 排序，但不保证逐个 token 输出相同；
- vLLM 自己的 Triton kernel `gumbel_sample`：给每个 logit 加 Gumbel 噪声再取 argmax。噪声的随机数由请求的 seed 和 token 位置决定，同一个 seed 重跑得到同一个 token。

每一步都要重新判断走哪个：这一批里没有请求用 top-k 或 top-p、有贪心请求、有显式指定 seed 的请求、要返回处理后的 logprobs，四种情况任何一种出现就不走 FlashInfer。

**指定了 seed 的请求为什么不能走 FlashInfer**：它的随机数由 seed、偏移和这个请求**在 batch 里的行号**一起决定。同一个请求这一步排第 0 行、重跑时排第 5 行，拿到的就是另一组随机数，seed 相同也抽到不同的 token。`gumbel_sample` 不看行号，只看请求自己的 seed 和位置，和谁同批、排第几行都不影响。**需要可复现的请求因此落到 vLLM 自己的 kernel 上**。

四步的手算与 Gumbel-max 的原理见[《采样算子——每步按请求选实现》的「采样算什么」](/sampling-operators.html#二采样算什么)，两个实现与每步的排除条件见[「每步怎样选实现」](/sampling-operators.html#五每步怎样选实现)。采样参数的语义（temperature、top-k、top-p、惩罚项）在[《大模型推理系统揭秘（13）：输出形态的扩展：采样参数与结构化输出》](/output-shapes-sampling-and-structured-output.html)里讲过。

### 5. 可被 CUDA Graph 捕获

#### 5.1 省掉几百次启动，代价是一切固定

decode 一步有三百多次 kernel 启动（一层约 10 个，32 层），每个 kernel 只算 64 行。启动一个 kernel，CPU 要走完 Python 层、PyTorch 的分发、CUDA 驱动的参数打包，才把它放进 GPU 的队列；GPU 算得比 CPU 发得快时，就在两个 kernel 之间空等。

CUDA Graph 把一步里的 kernel 启动、参数和显存地址录下来，之后一次提交整张图重放。代价是**图里的一切都固定了**：kernel、启动参数、每个张量的地址和形状。

训练框架也用 CUDA Graph，但形状固定，一张图就够。推理的 token 数每步不同，要为一组大小各录一张、把实际大小补齐上去。两边的对照见[《训练算子与推理算子的对比》](/training-vs-inference-operators.html#四根源二m-变不变两边怎样录-cuda-graph)。

#### 5.2 按 51 个大小录，每步向上补齐

vLLM 默认在启动时按 51 个 token 数捕获：1、2、4，8 到 248 每隔 8 一个，256 到 512 每隔 16 一个（最大值是 `min(max_num_seqs × 2, 512)` 再和 `max_num_batched_tokens` 取小）。B200 这一代（CC 10.x）不共用一张表：prefill 按 token 数另排，最大到 8192；decode 按请求数另排，最大到 `max_num_seqs`。下面以 H100 为例。一步的 token 数向上补齐到最近的捕获大小：50 个请求的 decode 步用大小为 56 的那张图，多出的 6 行是补齐行：

![decode 50 个请求补齐到 56 时 CUDA Graph 读的预分配缓冲区（vLLM v0.35.0）](/img/in-post/inference-side-operators-cudagraph-buffers.svg)

> [!NOTE] 常见的坑：并发涨过某个值，每步时间跳一截
> - 原因：这一步的 token 数超过了最大的捕获大小（默认 512），不再用图，每个 kernel 由 CPU 逐个启动；
> - 怎么改：调大 `max_cudagraph_capture_size`，代价是启动时多录几张图、多占一些显存；或者把 `max_num_seqs` 限制在最大捕获大小以内，代价是并发上限变低。

#### 5.3 录整张还是分段

`FULL_AND_PIECEWISE` 模式下按 batch 的样子选图：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：FULL_AND_PIECEWISE 模式下一步推理怎样选 CUDA Graph（vLLM v0.35.0）
flowchart TB
    IN["<b>一步的 batch</b><br/>• token 数 T，请求数 R"]
    D1{"T 不超过最大捕获大小 512？"}
    D2{"每个请求都只有 1 个 token？"}
    NONE["<b>不用 CUDA Graph</b><br/>• 编译好的代码逐个启动 kernel<br/>• 例子里的 8192 token prefill"]
    FULL["<b>FULL：整张图重放</b><br/>• 含 KV 写入与 attention<br/>• 请求数也补齐，例子里的 64 请求 decode"]
    PW["<b>PIECEWISE：分段重放</b><br/>• 每层的投影、归一化等录成图段<br/>• KV 写入与 attention 在图外逐个启动"]
    IN --> D1
    D1 -- "否" --> NONE
    D1 -- "是" --> D2
    D2 -- "是" --> FULL
    D2 -- "否，含 prefill" --> PW
```

**说明**：

- 纯 decode 的 batch 每个请求都是 1 个 token，attention 的元数据只随请求数变化，按请求数补齐后能和其余算子一起录进整张图；
- 含 prefill 的 batch 里，每个请求的 Q 长度、`max_query_len`、FlashAttention 的调度元数据每步都不同，分段模式把 attention 和 KV 写入留在图外。第二章的 `splitting_ops` 切的就是这两处。

#### 5.4 算子要满足的四条

一个算子要能进图，要满足下面四条：

1. **地址固定**：输入输出用预分配的缓冲区，即本章第 1 节的契约。`input_ids`、`positions`、`slot_mapping` 都在启动时按 `max_num_batched_tokens` = 8192 分配一次，每步只改写前缀；
2. **补齐的行不产生副作用**：`slot_mapping` 的补齐行是 -1，`reshape_and_cache_flash` 见到 -1 直接返回，不会把补齐行的垃圾写进别人的 KV；
3. **不做主机同步，不在图里做 CPU 到 GPU 的拷贝**：FlashAttention 元数据里一个滑动窗口 attention 用的张量（`rswa_window_tensor`），注释写明要在 `build()` 里预分配，「这样捕获期间 `forward()` 里不需要 CPU 到 CUDA 的拷贝」；
4. **集合通信用预注册的缓冲区**：custom all-reduce 在捕获时走 `registered=True` 的分支，直接用输入张量的地址，捕获结束后由 `register_graph_buffers` 把这些地址跨进程注册。

attention 后端怎样声明自己支持哪一级捕获、元数据怎样按最大大小预分配，见[《attention 后端与 KV cache（下）》的「CUDA Graph 对后端的约束」](/attention-backends-selection-and-integration.html#五cuda-graph-对后端的约束)；捕获方式、切口与手写 kernel 要满足的条件见[《算子的运行与排障》的「与 CUDA Graph 的配合」](/operator-runtime-and-troubleshooting.html#七与-cuda-graph-的配合)。

### 6. 五类契约汇总

| 契约 | 为了什么 | 违反时的后果 | 训练要不要 | 实现见 |
|---|---|---|---|---|
| 输出预分配，作为可变参数传入 | 调用者决定输出放在哪；CUDA Graph 重放时地址不变 | 返回新张量的算子在图里地址漂移，下游图段读到旧地址 | 不要。返回新张量，输入还要留给反向 | [《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html) |
| 跨步的持久状态 | 不为历史 token 重算 K、V | 布局理解不一致或不跳过 -1，写坏别的请求的 KV，输出悄悄出错 | 没有 KV cache。跨步的是优化器状态 | [《attention 后端与 KV cache（上）》](/attention-backends-layout-write-and-read.html) |
| 低比特权重格式 | 带宽受限的 decode 少读字节 | 选不到实现时加载阶段报错；换实现要重新重排权重 | 不要。权重每步要更新，不能只读 | [《低比特线性层》](/low-bit-linear-layer-operators.html) |
| 采样按分布定义 | 生成的最后一步，要从分布里抽一个 | 指定了 seed 的请求走了只保证统计等价的实现，结果不可复现 | 没有这一步，最后算的是损失 | [《采样算子——每步按请求选实现》](/sampling-operators.html) |
| 可被 CUDA Graph 捕获 | 省掉每步几百次 kernel 启动的 CPU 开销 | 捕获失败，或重放时用了捕获那一刻的地址和参数 | **也要**：地址固定、不做主机同步。形状不变，不用补齐，也不用按大小录很多张 | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html) |

Table: 推理特有的五类契约

**这五类契约都不在算子的数学语义里**。前四类训练不需要；第五类两边都有，推理多出来的是补齐和分段。它们来自推理的三个特点：权重只读、状态跨步保留、每步很小而且大小多变。训练侧多出来的是另一组要求（反向、保存激活、优化器状态），见[《训练侧算子》](/training-side-operators.html)；两组放在一起对照，见[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)。

## 七、本文小结

prefill 与 decode 调用的是同一组算子，差在形状。形状带来的后果：

| | prefill 步（8192 个 token） | decode 步（64 个请求） | 哪一章 |
|---|---|---|---|
| 投影的瓶颈 | 算力 | 读权重的带宽 | 三 |
| attention 读 KV | 在 kernel 内分块复用 | 16.0 GiB，比权重还多 | 四 |
| 两卡 all-reduce 一次 | 64 MiB | 512 KiB | 五 |
| CUDA Graph | 超过最大捕获大小 512，不用图 | 用大小 64 的整张图 | 六 |

Table: 同一组算子在两种形状下的后果（Llama 3 8B，H100，vLLM v0.35.0 默认配置）

1. **一步推理的算子来自五处**：cuBLAS（投影与 `lm_head`）、Inductor 现场生成的 kernel（开编译时的归一化、激活、RoPE）、vLLM 自己的 kernel（KV 写入等）、vLLM 维护的 FlashAttention 分支（H100 上的 attention）、FlashInfer（采样，以及张量并行时的 all-reduce）。
2. **prefill 与 decode 用同一组调用，差在形状**：投影的 M 从 8192 变成 64，attention 的 Q 长度从 2048 变成 1，两卡 all-reduce 的消息从 64 MiB 变成 512 KiB。唯一不同的选择是 CUDA Graph：64 请求的 decode 录整张图，8192 token 的 prefill 超过最大捕获大小 512，不用图。
3. **GEMM 的算术强度 = 1 / (1/M + 1/K + 1/N)**，M 远小于 K、N 时接近 M。decode batch 64 时 `down_proj` 是 62.7 FLOP/B，远低于 H100 的拐点 295，读一遍 15.0 GB 权重至少要 4.48 ms；8192 token 的 prefill 是 2294 FLOP/B，算力受限。越过拐点需要 M 在 319 到 345 之间。
4. **attention 在 H100 上是同一次 `flash_attn_varlen_func`**：Q 首尾相接，`cu_seqlens_q` 分段，`block_table` 指向分页 KV；KV 写入用 `slot_mapping`，读取用 `block_table`。decode attention 的算术强度 = 4 FLOP/B，与 batch 无关；64 个请求、2048 token 上下文的 decode 步读 KV 17.2 GB，比读权重的 15.0 GB 还多，上下文越长 decode 的时间越由读 KV 决定。
5. **张量并行的 all-reduce 有五种实现**：开编译时用 FlashInfer 的 all-reduce + RMSNorm 融合 kernel（H100 两卡上限 8192 token）；不开编译时每次调用依次问 FlashInfer 单独的 all-reduce、vLLM 的 custom all-reduce、PyTorch 对称内存、NCCL。两卡时 64 MiB 以内都由 FlashInfer 接；四卡时它只接 2 MiB 以内，小于 8 MiB 归 custom，32 MiB 以内归对称内存，再大归 NCCL。
6. **推理特有的五类契约**：输出预分配、跨步的持久状态、低比特权重格式、采样（按分布定义「对」）、可被 CUDA Graph 捕获。前四类训练不需要；CUDA Graph 训练也用，推理多出来的是补齐和分段。

每一类算子怎样实现、怎样接进引擎，按上面各节给出的链接读《算子开发》系列。

## 八、自测

1. decode batch 从 64 涨到 128（单卡），`gate_up_proj`（K = 4096，N = 28672）的算术强度是多少？它还是带宽受限吗？读权重的时间怎么变？

   <details markdown="1"><summary>答案</summary>
   $$1 / (\frac{1}{128} + \frac{1}{4096} + \frac{1}{28672}) = 123.6$$ FLOP/B，仍低于拐点 295，带宽受限。权重还是读一遍，读权重的下限不变（全部投影仍是 15.0 GB、4.48 ms），计算量翻倍但仍低于读权重的时间，所以单步时间几乎不变、吞吐接近翻倍。
   </details>

2. prefill 步有 4 个请求共 8192 个 token。`lm_head` 的 GEMM 的 M 是多少？如果不挑行，要多算多少 FLOP？

   <details markdown="1"><summary>答案</summary>
   M = 4：model runner 先按 `logits_indices` 取每个请求最后一个位置的隐藏状态再算 logits。不挑行要多算 8188 行：$$2 \times 8188 \times 4096 \times 128256 = 8.60 \times 10^{12}$$ FLOP，按 989 TFLOPS 约 8.7 ms。
   </details>

3. 默认开编译时，一层里的 RMSNorm、`qkv_proj`、KV 写入、attention 各调用哪里来的 kernel？换成 `--enforce-eager`，哪几个会变？

   <details markdown="1"><summary>答案</summary>
   开编译：RMSNorm 是 Inductor 生成的 Triton kernel（与相邻的加残差融合），`qkv_proj` 是 `F.linear` → cuBLAS，KV 写入是 vLLM 的 `reshape_and_cache_flash`，attention 是 vLLM 维护的 FlashAttention 分支里的 `flash_attn_varlen_func`（H100 上是 FA3）。`--enforce-eager` 时只有 RMSNorm 变，改成 vLLM 手写的 `_C.rms_norm` / `_C.fused_add_rms_norm`；投影、KV 写入和 attention 的调用路径不变。
   </details>

4. 64 个请求的 decode 步，每个请求已有 4096 个 token 的上下文。这一步 attention 要读多少 KV？加上权重，按 3.35 TB/s 的下限是多少？KV 占一步读量的几成？

   <details markdown="1"><summary>答案</summary>
   每个 token 32 层共 128 KiB，64 × 4097 × 128 KiB = 32.0 GiB，即 34.4 GB。加上 15.0 GB 权重共 49.4 GB，÷ 3.35 TB/s = 14.74 ms。KV 占 34.4 ÷ 49.4 ≈ 七成。
   </details>

5. 两卡张量并行、`--enforce-eager`，一步 decode 64 个 token 与一步 prefill 8192 个 token 的 all-reduce 消息各多大？各走哪个实现？换成四卡呢？默认开编译时呢？

   <details markdown="1"><summary>答案</summary>
   decode：64 × 4096 × 2 B = 512 KiB；prefill：8192 × 4096 × 2 B = 64 MiB。两卡时 FlashInfer 单独的 all-reduce 上限是 64 MiB，两步都由它接。四卡时它的上限是 2 MiB：decode 仍由它接；prefill 超过 FlashInfer、custom all-reduce（小于 8 MiB）和对称内存（32 MiB）的上限，走 pynccl。默认开编译时，H100 两卡的融合上限是 64 MiB（8192 个 token），两步的 all-reduce 都被换成 FlashInfer 的 all-reduce + 加残差 + RMSNorm 融合 kernel。
   </details>

6. 某个 decode 步有 50 个请求、没有 prefill。它用哪种 CUDA Graph？图读到的补齐行有几行，KV 写入对它们做什么？

   <details markdown="1"><summary>答案</summary>
   捕获大小里大于等于 50 的最小值是 56，用大小为 56 的 FULL 图（纯 decode，每个请求 1 个 token）。第 50 到 55 行是补齐行，共 6 行；它们在 `slot_mapping` 里是 -1，`reshape_and_cache_flash` 对它们直接返回。
   </details>

7. 有人给一个新 attention 后端写的 `forward` 不往传进来的 `output` 里写，而是返回一个新分配的张量。不开编译和开编译 + 分段 CUDA Graph 时各会出什么问题？

   <details markdown="1"><summary>答案</summary>
   `unified_attention_with_output` 注册时声明 `output` 是可变参数、返回 `None`，`Attention.forward` 返回的是自己预先 `torch.empty` 出来的 `output`。不开编译时，新张量被丢掉，`output` 里是未初始化的内存，后面的 `o_proj` 读到垃圾。开编译 + 分段捕获时，下游图段录下的是 `output` 的地址，返回新张量同样被丢掉；`eager_break_during_capture` 的文档明确要求被装饰的算子写进调用者提供的输出。
   </details>

8. 把 Llama 3 8B 换成对称 4 bit、组大小 128（每组一个 bf16 scale）的 GPTQ 权重。一层的 `qkv_proj` 在显存里占多少字节？bf16 时是多少？为什么训练侧不能用这种格式存权重？

   <details markdown="1"><summary>答案</summary>
   参数 4096 × 6144 = 25,165,824 个，每个 4 + 16 ÷ 128 = 4.125 bit：25,165,824 × 4.125 ÷ 8 = 12,976,128 字节，约 13.0 MB；bf16 时 × 2 字节 = 50.3 MB，约为 4 bit 的 3.9 倍。训练要对权重求梯度、每步更新权重，权重必须保持在可以直接运算的格式里；推理的权重只读，才可以为选中的 kernel 重排成它自己的布局。
   </details>

9. decode 的 batch 是 64，`gate_up_proj` 用 bf16 权重。攒到 256，这个 GEMM 的时间下限涨多少？换成 4 bit 权重（不计 scale）再攒到 256 呢？

   <details markdown="1"><summary>答案</summary>
   bf16：batch 64 时读写要 71.4 µs，计算 15.2 µs；256 时读写约 75 µs，计算 61 µs，仍由读写决定，只涨约 5%。4 bit：64 时读写 18.8 µs、计算 15.2 µs；256 时读写约 22 µs，计算 61 µs，变成算力受限，涨到 3 倍多。转折点从 322 降到约 81。
   </details>

[^q0]: 投影 GEMM 的算术强度 = $$1 / (\frac{1}{M} + \frac{1}{K} + \frac{1}{N})$$，M 远小于 K、N 时接近 M。batch 为 64 时，`down_proj`（K = 14336，N = 4096）是 62.7 FLOP/B，五个投影都在 62 到 63 之间，远低于 H100 的拐点 295，带宽受限；8192 token 的 prefill 是 2294，算力受限。两者能用同一个调用，是因为 vLLM 在 H100 上对未量化线性层一律调用 `F.linear`，按形状挑 kernel 是 cuBLAS 内部的事。CUDA Graph 却要把 kernel、参数、地址和形状全部固定：纯 decode 的 batch 每个请求 1 个 token，按请求数补齐后能录整张图；含 prefill 的 batch 每个请求的 Q 长度每步不同，默认用分段捕获，KV 写入和 attention 留在图外；token 数超过最大捕获大小 512（例子里的 8192 token prefill）时不用图。详见[第三章](#三gemm-的算术强度由-m-决定)和[第六章第 5 节](#5-可被-cuda-graph-捕获)。

[^q1]: 输出预分配并作为可变参数传入（`silu_and_mul(Tensor! result, Tensor input) -> ()`），是为了让调用者决定输出放在哪，并让地址在 CUDA Graph 重放时不变；跨步的持久状态（`reshape_and_cache_flash` 原地写 `Tensor! key_cache`）是为了不重算已处理 token 的 K、V；低比特权重格式是为了在带宽受限的 decode 上少读字节，组大小 128 的 4 bit 权重把读权重的下限从 4.48 ms 降到 1.15 ms，代价是权重被重排成选中 kernel 自己的格式；采样是生成的最后一步，训练里没有，它的「对」按分布定义，FlashInfer 的实现只保证统计上等价；可被 CUDA Graph 捕获是为了省掉 decode 每步三百多次 kernel 启动的 CPU 开销，要求地址固定、补齐行无副作用、不做主机同步、通信缓冲区预注册。详见[第六章](#六推理特有的五类契约)。

[^q2]: 投影和 `lm_head` 调用 `F.linear`，走 cuBLAS；KV 写入调用 vLLM 自己的 `reshape_and_cache_flash`；attention 调用 vLLM 维护的 FlashAttention 分支里的 `flash_attn_varlen_func`（H100 上是 FA3）；采样在条件满足时用 FlashInfer 的 top-k / top-p kernel，否则用 vLLM 的 Triton kernel。这几项开不开编译都一样。不同的是归一化、激活、RoPE：不开编译时分别是 vLLM 的 `_C.rms_norm`、`_C.fused_add_rms_norm`、`_C.silu_and_mul`、`_C.rotary_embedding`；开编译时 这几层都改用 PyTorch 原语写的参考实现，被 Inductor 和前后的加残差融合成 Triton kernel。详见[第二章](#二一步推理的逐算子来源)。

[^q3]: 是同一次。H100（compute capability 9.0）上候选表的第一项是 `FLASH_ATTN`，用的是 vLLM 从 `vllm-project/flash-attention` 分支构建的 FA3；prefill 与 decode 都调用 `flash_attn_varlen_func`，区别只在元数据：`cu_seqlens_q` 给出每个请求的 Q 长度（例子里 2048 或 1），`seqused_k` 给出 KV 长度，`block_table` 给出 KV 所在的块。读 KV 更多：每个 token 的 KV 32 层共 128 KiB，64 个请求各 2049 个 token，一步读 16.0 GiB（17.2 GB），多于 15.0 GB 的权重；decode attention 的算术强度只有 4 FLOP/B，与 batch 大小无关，上下文越长 decode 的时间越由读 KV 决定。详见[第四章](#四attention-与分页-kv-cache)。

[^q4]: 消息是 `[T, 4096]` 的 bf16：decode 64 个 token 是 512 KiB，8K prefill 是 64 MiB，每层两次加嵌入层一次，一步 65 次。默认开编译时，H100 两卡上 FlashInfer 的 all-reduce + 加残差 + RMSNorm 融合上限是 64 MiB，即 8192 个 token，两步的 all-reduce 都被融进 FlashInfer 的 `allreduce_fusion` kernel。不开编译时，`CudaCommunicator.all_reduce` 依次问，排在最前的 FlashInfer 两卡上限也是 64 MiB，两步都由它单独的 all-reduce 接；它用不了时才轮到 custom all-reduce（小于 8 MiB）、PyTorch 对称内存和 NCCL。详见[第五章](#五张量并行的-all-reduce-按消息大小选实现)。
