---
layout: post
series: operator-engineering
title: "算子工程（04）：推理侧算子"
subtitle: "Inference-Side Operators: Per-Operator Sources of a Prefill and a Decode Step, Shapes, and Inference-Only Contracts"
tags: [Operator, Kernel, vLLM, FlashAttention, FlashInfer, CUDA, AI-Infra]
catalog: true
---

[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)拆的是一个 RMSNorm。这一篇把范围放大到一步推理：vLLM v0.28.0 用 [bf16](# "tip: bfloat16，16 位浮点：8 位指数、7 位尾数，指数范围与 fp32 相同。") 服务一个 Llama 3 8B，一步 prefill 和一步 decode 各调用了哪些算子、这些算子来自哪些库，推理又给它们加了哪些前向 kernel 本身没有的要求。

全文用同一个例子：

- 模型：Llama 3 8B，32 层，bf16 权重；
- 硬件：一块 H100 SXM，bf16 稠密算力 989 TFLOPS，[HBM](# "tip: High Bandwidth Memory，高带宽显存。H100 SXM 的 HBM3 带宽为 3.35 TB/s。") 带宽 3.35 TB/s；
- 引擎：vLLM v0.28.0 的默认配置：开编译（Inductor 后端，编译模式 `VLLM_COMPILE`），[CUDA Graph](# "tip: CUDA 的一种执行方式：把一串 kernel 启动连同参数和显存地址录成一张图，之后一次提交整张图重放，省掉逐个启动的 CPU 开销。") 模式 `FULL_AND_PIECEWISE`，在线服务时一步最多 8192 个 token；
- 一步 prefill：4 个新请求，每个 prompt 2048 个 token，合计 8192 个 token；
- 一步 decode：64 个请求，每个请求本步只算 1 个新 token，各自已有 2048 个 token 的上下文。

**prefill 与 decode**：推理引擎生成文本分两个阶段。prefill 一次处理整段提示词：2048 个 token 一起过 32 层，每层为每个 token 算出 K、V 存进 KV cache，最后预测第一个新 token。decode 每一步给每个请求生成 1 个新 token：这个 token 过 32 层，每层只为它自己算 K、V，写进缓存后，和缓存里的 2048 + 1 = 2049 个 token 做 attention。所以 prefill 步一个请求贡献 2048 行，decode 步一个请求只贡献 1 行。vLLM 每一步把若干请求拼成一个 batch 做一次前向，本文说的「一步」就是这样一次前向：prefill 步的 batch 是 4 × 2048 = 8192 行，decode 步是 64 × 1 = 64 行。

**算子、图节点与 kernel**：算子（operator，简称 op）是框架或计算图里有名称、有输入输出约定和语义的操作，例如 RMSNorm。图节点是对算子的一次调用；GPU kernel 是设备上实际启动执行的函数。同一个算子调用既可能落到一个 kernel，也可能展开为多个 kernel，编译器还可以把多个调用融合成一个 kernel。算子的粒度由框架或图的表示决定：一次 attention 可以保留为一个算子，也可以拆成矩阵乘、softmax 等操作。[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#五vllm-ir-算子的契约参考实现容忍度schema)用 RMSNorm 对照了算子的 schema、参考语义和具体实现。本文追的是一步里实际会调用哪些 kernel、各来自哪个库。

本文的核心问题是：

> **一个 8B 模型在 H100 上做 decode，batch 为 64 时投影 GEMM 的算术强度是多少，为什么 prefill 和 decode 能用同一个 cuBLAS 调用、却要分开捕获 CUDA Graph？[^q0] 推理算子比前向 kernel 多出的五类契约，各是为了什么？[^q1]**

> **prefill 与 decode 调用的库几乎一样，差在形状。形状决定一个算子受算力还是带宽限制，也决定它怎样被录进 CUDA Graph；推理算子在前向 kernel 之外还要守五类契约，每一类都对应推理的一个特点。**

## 一、总览

本文按**一步推理从「用到哪些算子」到「这些算子要守什么约定」**来组织。第二章列出一步 prefill 与一步 decode 的逐算子来源，这张表是全文的骨架。表里 prefill 与 decode 的差别都落在形状上，第三到第五章各看一种：GEMM 的行数 M、attention 的 Q 长度与分页 KV、张量并行时 all-reduce 的消息大小。第六章把前几章碰到的特殊要求归成推理特有的五类契约。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从一步推理的来源表到推理特有的五类契约
flowchart TB
    C2["<b>逐算子来源（第二章）</b><br/>• 一层 decoder 的算子序列<br/>• 开编译与不开编译两条路径<br/>• prefill 与 decode 的来源表"]
    subgraph GS["形状的差别（第三到五章）"]
        direction TB
        C3["<b>GEMM 的形状（第三章）</b><br/>• 算术强度由 M 决定<br/>• decode 在拐点下，prefill 在拐点上"]
        C4["<b>attention 与分页 KV（第四章）</b><br/>• Hopper 上的 FLASH_ATTN<br/>• 同一次 flash_attn_varlen_func<br/>• slot_mapping 与 KV 写入"]
        C5["<b>张量并行的 all-reduce（第五章）</b><br/>• 按消息大小选实现<br/>• 开编译时与 RMSNorm 融合"]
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
- **形状差 ② attention 与分页 KV**：prefill 与 decode 走同一次 `flash_attn_varlen_func`，差在 Q 长度；KV 经 `slot_mapping` 写进分页 cache（[第四章](#四attention-与分页-kv-cache)）。
- **形状差 ③ 张量并行的 all-reduce**：两卡张量并行时多出的通信，按消息大小选实现，开编译时与 RMSNorm 融合（[第五章](#五张量并行的-all-reduce-按消息大小选实现)）。
- **五类契约**：把前几章的特殊要求归成五类契约，每类给出源码证据和违反时的后果（[第六章](#六推理特有的五类契约)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一步推理的逐算子来源 | Llama 3 8B 一层的形状<br/>一层 decoder 的算子序列<br/>开编译与不开编译时各算子的 kernel<br/>logits 与采样<br/>prefill 与 decode 的来源表 |
| 三 | GEMM 的算术强度 | 手算一个小矩阵乘<br/>一般形式<br/>五个投影在屋顶模型上的位置<br/>同一个 `F.linear`，两种瓶颈 |
| 四 | attention 与分页 KV cache | 后端的选择<br/>共用的 `flash_attn_varlen_func`<br/>`slot_mapping` 与 `reshape_and_cache_flash`<br/>KV cache 的代价 |
| 五 | 张量并行的 all-reduce | 消息大小<br/>不开编译时的逐个尝试<br/>开编译时与 RMSNorm 融合 |
| 六 | 推理特有的五类契约 | 输出预分配<br/>跨步的持久状态<br/>低比特权重格式<br/>采样<br/>可被 CUDA Graph 捕获<br/>汇总 |
| 七 | 本文小结 |  |
| 八 | 自测 | 8 道题 |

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

**参数量**：一层四个投影是 4096 × 6144 + 4096 × 4096 + 4096 × 28672 + 14336 × 4096 = 218.1 M 个参数，32 层 6.98 B，加上 `lm_head` 的 4096 × 128256 = 0.525 B，共 7.50 B 个，bf16 每个 2 字节，15.0 GB。词嵌入表 `embed_tokens` 也是 0.525 B 个参数，但它是按 token id 查表，一步只读本步 token 对应的那几行，不计入「每步读一遍的权重」；算上它，模型共 8.03 B 个参数，就是名字里的 8B。第三章算 decode 的代价时要用 15.0 GB 这个数。

### 2. 一层 decoder 的算子序列

```python title="vllm/model_executor/models/llama.py：LlamaAttention 与 LlamaMLP 的 forward（v0.28.0，节选）"
class LlamaMLP(nn.Module):
    def forward(self, x):
        x, _ = self.gate_up_proj(x)
        x = self.act_fn(x)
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
- [`rotary_emb`](#rope) 只改 q、k，不改 v。

**attention 算什么**：对一个 token 的每个 q head，拿它的 q（128 维）和这个请求所有已有 token 在对应 KV head 上的 k 逐个做点积，得到一串分数；分数除以 $$\sqrt{128}$$ 后做 softmax，变成加起来为 1 的权重；再用这些权重对同样那些 token 的 v 加权求和，得到这个 head 的 128 维输出。32 个 head 的输出拼起来是 4096 维，交给 `o_proj`。prefill 时还要加因果掩码：第 i 个 token 只看位置 0 到 i，不看后面的。

**激活 `SiluAndMul`**：`gate_up_proj` 的输出 `[T, 28672]` 前一半是 gate、后一半是 up，激活算 $$\text{silu}(g) \times u$$，其中 $$\text{silu}(g) = g \cdot \text{sigmoid}(g)$$，输出 `[T, 14336]`。用 6 个数手算一行（gate = [1, −1, 2]，up = [3, 4, 5]）：silu(gate) = [0.7311, −0.2689, 1.7616]，乘 up 得 [2.1932, −1.0758, 8.8080]（PyTorch 2.2.2 CPU 上 `F.silu(x[:3]) * x[3:]` 的输出）。

**残差**：每个半层的输出不直接往下传，而是加到一个 `residual` 张量上，下一个 RMSNorm 对「加完残差的和」做归一化。vLLM 把「加残差」和 RMSNorm 合成一个算子，所以图里看不到单独的加法。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Llama 3 8B 一层 decoder 的算子序列与 kernel 来源（vLLM v0.28.0，H100，默认开编译）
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

vLLM 有两种运行方式，同一个模型因此有两套 kernel：

- **不开编译**（`--enforce-eager`）：模型代码逐行在 Python 里执行。以本文 H100 上的带残差 RMSNorm 为例：默认不开批不变时，`forward_cuda` 转到 `forward_native`，由 vLLM 的 IR 算子选中 `vllm_c`，再调用 `_C.fused_add_rms_norm`。这一个手写 kernel 同时做残差相加和归一化；
- **开编译**（默认）：vLLM 先用 `torch.compile` 把整个模型的前向捕获成一张计算图，交给 Inductor 编译。这时 `CustomOp` 默认关闭，归一化等层走 `forward_native`，也就是只用 PyTorch 原语写的参考实现（RMSNorm 的参考实现见[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)）。Inductor 把相邻的逐元素、按行算子「融合」成一个 Triton kernel：几个算子的中间结果留在寄存器里，不写回显存再读出来。

逐个算子看：

| 算子 | 不开编译（`--enforce-eager`） | 开编译（默认） | 来源 |
|---|---|---|---|
| `embed_tokens` | ATen 的 `embedding` | Inductor 生成 | PyTorch |
| 两次 RMSNorm、最后的 `norm` | `_C.rms_norm`、`_C.fused_add_rms_norm` | IR 参考实现被替换进图，由 Inductor 融合 | vLLM 或 Inductor |
| 四个投影 | `F.linear` → cuBLAS | 同左：Inductor 把矩阵乘留作外部调用 | cuBLAS |
| `rotary_emb` | `_C.rotary_embedding`，原地改 q、k | `forward_native`，由 Inductor 融合 | vLLM 或 Inductor |
| KV 写入 | `_C.reshape_and_cache_flash` | 同左，图在这里切开 | vLLM |
| attention | `flash_attn_varlen_func` | 同左，图在这里切开 | vLLM 维护的 FlashAttention 分支 |
| `act_fn` | `_C.silu_and_mul` | `F.silu(x[..., :d]) * x[..., d:]`，由 Inductor 融合 | vLLM 或 Inductor |
| `lm_head` | `F.linear` → cuBLAS | 同左，在编译图之外 | cuBLAS |
| 采样 | [FlashInfer](# "tip: 面向 LLM 推理的 kernel 库。不只有 attention，还有采样、通信融合等 kernel；vLLM 可以 attention 用别家、采样用它。") 的采样 kernel（`flashinfer.sampling` 的 top-k / top-p），或 vLLM 的 Triton kernel | 同左，在编译图之外 | FlashInfer 或 vLLM |

Table: Llama 一层与一步首尾的算子在两种运行方式下调用的 kernel（vLLM v0.28.0，CUDA）

**说明**：

- **投影、KV 写入和 attention 的调用路径不变**。变化集中在归一化、激活和 RoPE：在这个例子里，不开编译时调用 vLLM 手写实现，开编译时由 Inductor 把这些运算及相邻的加残差融成少数几个 Triton kernel；
- FlashInfer 是一个 kernel 库，既有 attention，也有采样。两者独立选择：这里的 attention 用 FlashAttention，采样仍可按条件使用 `flashinfer.sampling`（`vllm/v1/sample/ops/topk_topp_sampler.py` 里调用 `top_k_top_p_sampling_from_logits` 等函数）；
- 开编译时矩阵乘仍是 cuBLAS。vLLM 只在编译某一个固定大小时才让 Inductor 自动调优（`max_autotune`），`compile_sizes` 默认为空，编译的是一整段大小范围，Inductor 于是把 `mm` 留作对 cuBLAS 的外部调用：

```python title="vllm/compilation/compiler_interface.py：只对单一大小打开自动调优（v0.28.0）"
def set_inductor_config(config: dict[str, Any], compile_range: Range) -> None:
    if compile_range.is_single_size():
        # for a specific batch size, tuning triton kernel parameters
        # can be beneficial
        config["max_autotune"] = envs.VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE
        config["coordinate_descent_tuning"] = (
            envs.VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING
        )
```

- KV 写入和 attention 在编译图里是两个不透明的自定义算子 `vllm::unified_kv_cache_update` 与 `vllm::unified_attention_with_output`：编译器只知道它们的输入输出形状，看不到里面。它们在 `splitting_ops`（「在这些算子处把图切开」的列表）里，图在这两处切开，切出来的每一段单独编译，这两个算子留在段与段之间照常调用，第六章第 5 节讲为什么要这样切。

图的左列按一层的逻辑数据流从上到下排，不是 GPU kernel 的时间线。先由 `qkv_proj` 生成投影，再切出 Q、K、V，最后 `rotary_emb` 旋转 Q、K。切分在这里是张量视图，不单列为一个 kernel。

![一层 decoder 的 10 个算子在两种运行方式下的 kernel 与编译图的切分（vLLM v0.28.0，H100）](/img/in-post/inference-side-operators-compile-pieces.svg)

**说明**：

- 左列从上到下就是一层里数据流过的顺序。`rotary_emb` 排在 `qkv_proj` 之后，是因为 RoPE 旋转的是 Q 和 K，而 Q、K 要等 `qkv_proj` 把输入投影出来才有；它不像 GPT-2 的位置表那样在输入处加上去（两者的区别见[《从 GPT-2 到 Llama——五处改动与参数量》](/gpt2-to-llama-five-changes-and-parameter-count.html#2-位置表--rope)）；
- 切口每层两处，32 层的模型于是有 33 个编译段（不算切出去的 64 次自定义算子调用）：每段从上一层的 `o_proj` 开始，经过 MLP 半层，到下一层的 RoPE 为止；第一段从 `embed_tokens` 开始，最后一段以最后的 `norm` 结束；
- 段内的逐元素、按行算子（绿色）具体融成几个 Triton kernel，由 Inductor 按依赖决定；投影（蓝色）在两条路径上都是 cuBLAS；
- `splitting_ops` 的默认值来自 `CompilationConfig.set_splitting_ops_for_v1`：先放 attention 类算子，再追加 `unified_kv_cache_update`。源码注释说 KV 写入带一个字符串参数（层名），放在图里会让 Inductor 没法让 32 层共用同一份编译结果，所以也切出去。

### 4. logits 与采样只算每个请求的最后一个位置

**logits**：最后一层（再经过一次 `norm`）输出每个 token 的 4096 维向量，乘 `lm_head` 的 `[128256, 4096]` 权重，得到 128256 个分数，词表里每个词一个，这就是 logits；采样从 logits 里挑出下一个 token。

prefill 步的 8192 个 token 都要过 32 层，因为每个 token 的 K、V 都要算出来存进缓存；但只有每个 prompt 的最后一个位置需要预测下一个 token。dense 模型在 v0.28.0 默认走 Model Runner V2（vLLM v1 引擎里负责组 batch、调用模型、采样的 GPU 端组件的第二版实现），它在算 logits 之前先挑行：

```python title="vllm/v1/worker/gpu/model_runner.py：GPUModelRunner.sample 的开头（v0.28.0，节选）"
sample_hidden_states = hidden_states[input_batch.logits_indices]
logits = self.model.compute_logits(sample_hidden_states)
```

`logits_indices` 由一个 Triton kernel（`_combine_sampled_and_draft_tokens_kernel`）填写：每个请求从 `query_end - num_logits` 开始取 `num_logits` 行，`query_end` 是这个请求在 batch 里的结束行号；没有投机解码时 `num_logits` 为 1，就是只取 `query_end - 1` 这一行。prefill 步四个请求的结束行号是 2048、4096、6144、8192，于是只有 4 行进 `lm_head`；decode 步每个请求只有 1 行，64 行全选。

![logits_indices 只把每个请求的最后一行送进 lm_head（Llama 3 8B）](/img/in-post/inference-side-operators-logits-gather.svg)

**说明**：

- 挑行省下的是 `lm_head` 这个最大的投影：8192 行全算要 $$2 \times 8192 \times 4096 \times 128256 = 8.61 \times 10^{12}$$ FLOP，只算 4 行省掉其中的 8188 行，按 989 TFLOPS 算约 8.7 ms；
- 采样拿到的是 `[请求数, 128256]` 的 logits，prefill 与 decode 一样，每个请求一行。

### 5. prefill 与 decode 的来源表

| 计算 | prefill 步（4 × 2048 = 8192 个 token） | decode 步（64 个请求 × 1 个 token） |
|---|---|---|
| 投影 | `F.linear` → cuBLAS，M = 8192，算力受限 | 同一个调用，M = 64，带宽受限 |
| 归一化、激活、RoPE | Inductor 生成的 Triton kernel，8192 行 | 同一组 kernel，64 行 |
| KV 写入 | `reshape_and_cache_flash`，写 8192 个 slot | 同一个 kernel，写 64 个 slot |
| attention | `flash_attn_varlen_func`，每个请求 Q 长 2048 | 同一个调用，每个请求 Q 长 1，读 2049 个 token 的 KV |
| logits | `lm_head` 只算 4 行 | 64 行 |
| 采样 | 满足采样条件时用 FlashInfer 的 top-k / top-p，否则用 vLLM 的 Triton 采样 kernel | 同左 |
| CUDA Graph | 8192 个 token 超过最大捕获大小 512，不用图 | 录整张图（FULL），大小 64 |
| 两卡张量并行时的 all-reduce | 每次 64 MiB | 每次 512 KiB |

Table: 一步 prefill 与一步 decode 的算子来源（vLLM v0.28.0，Llama 3 8B，H100，默认配置）

**说明**：

- **除了 CUDA Graph 那一行，两列用的都是同一批 kernel**：vLLM v1 把 prefill 和 decode 放进同一个 batch、同一次 attention 调用里算，引擎不为两种阶段各备一套算子；
- 差的是形状：投影的 M、attention 的 Q 长度、all-reduce 的消息大小。下面三章各看一个。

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
- 两者调用的都是 `F.linear`：vLLM 在 CUDA 上的 `dispatch_unquantized_gemm()` 直接返回 `torch.nn.functional.linear(x, weight, bias)`，**换形状不换调用**。按形状挑 [tile](# "tip: GEMM kernel 把输出矩阵切成固定大小的块（如 128 × 128），每个线程块算一块；块大小决定片上存储的用量和输入的复用次数。") 和 kernel 的是 cuBLAS 自己的启发式，对 vLLM 不可见。vLLM 自己写的瘦矩阵 GEMM（`kernels/linear/cute_dsl/`）只用在 MoE 的 router 等少数地方，dense 模型的投影不经过它。

## 四、attention 与分页 KV cache

> **prefill 和 decode 的 attention 在 H100 上是同一次调用吗？新 token 的 K、V 怎样写进分页的 KV cache？[^q3]**

### 1. Hopper 上的 attention 后端是 `FLASH_ATTN`

vLLM 把 attention 的实现叫后端（backend）：同一个 `Attention` 层，背后可以是 FlashAttention、[FlashInfer](# "tip: 面向 LLM 推理的 kernel 库，提供 attention、采样、通信融合等 kernel，vLLM 和 SGLang 都在用。")、Triton 等几家的 kernel，各自要求的 KV cache 布局和元数据也不同。层构造时选定一个后端，之后整个进程都用它。CUDA 平台按 GPU 的 [compute capability](# "tip: NVIDIA 给每代 GPU 架构的版本号：A100 是 8.0，H100 是 9.0，B200 是 10.0。kernel 用到的硬件指令（如 Hopper 的 TMA、WGMMA）只在对应版本上有。") 给出一张候选表：

```python title="vllm/platforms/cuda.py：_get_backend_priorities 的非 MLA 分支（v0.28.0）"
        # SM100f defaults to FlashInfer for TRTLLM causal attention, but its non-causal
        # cutlass path (used for dflash attention) is known to have problems.
        # So prefer FlashAttention when non-causal on SM100f.
        if device_capability.major == 10 and not use_non_causal:
            return [
                AttentionBackendEnum.FLASHINFER,
                AttentionBackendEnum.FLASH_ATTN,
                AttentionBackendEnum.TRITON_ATTN,
                AttentionBackendEnum.FLEX_ATTENTION,
                AttentionBackendEnum.TURBOQUANT,
            ]
        else:
            return [
                AttentionBackendEnum.FLASH_ATTN,
                AttentionBackendEnum.FLASHINFER,
                AttentionBackendEnum.TRITON_ATTN,
                AttentionBackendEnum.FLEX_ATTENTION,
                AttentionBackendEnum.TURBOQUANT,
            ]
```

`get_valid_backends` 按这个顺序逐个调用后端的 `validate_configuration`（检查 head 维度、KV 的数据类型、compute capability 等），没有报出不合格原因的后端里排位最靠前的被选中。用户用 `--attention-backend` 指定了后端时，只检查那一个，不合格就报错。把例子代进去：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：H100 上 Llama 3 8B 的 attention 后端怎样选出来（vLLM v0.28.0）
flowchart TB
    IN["<b>Attention 层构造</b><br/>• head_size 128，KV cache bf16<br/>• compute capability 9.0"]
    D0{"指定了后端？"}
    ONE["<b>只检查指定的那一个</b><br/>• 不合格就报错"]
    LIST["<b>9.0 的候选表</b><br/>• FLASH_ATTN、FLASHINFER、TRITON_ATTN、…"]
    V1{"FLASH_ATTN 合格？"}
    SEL["<b>选中 FLASH_ATTN</b><br/>• fa_utils 在 9.0 上选 FA3"]
    NEXT["<b>检查下一个候选</b><br/>• FLASHINFER，依次往后"]
    IN --> D0
    D0 -- "--attention-backend" --> ONE
    D0 -- "没指定（默认）" --> LIST
    LIST --> V1
    V1 -- "没报不合格原因" --> SEL
    V1 -- "报了原因" --> NEXT
```

| GPU | compute capability | 第一候选 | 实际 kernel |
|---|---|---|---|
| H100 | 9.0 | `FLASH_ATTN` | FlashAttention 第 3 版（FA3） |
| B200 | 10.0 | `FLASHINFER` | FlashInfer 的 attention kernel |

Table: H100 与 B200 上默认的 attention 后端（Llama 类 dense 模型）

**说明**：

- `FLASH_ATTN` 用的 [FlashAttention](# "tip: 一种分块计算 attention 的 kernel：把 Q、K、V 按块读进片上存储，在块内做 online softmax，不把 T × T 的分数矩阵写回显存。") 不是上游的 `flash-attn` 包，而是 `vllm.vllm_flash_attn`：`cmake/external_projects/vllm_flash_attn.cmake` 在构建时从 `vllm-project/flash-attention` 这个分支拉取一个钉死的提交（`f3e1a4f7…`）编进 vLLM 的 wheel；
- `fa_utils.get_flash_attn_version` 在 compute capability 9.0 上默认选第 3 版，10.0 上选第 4 版，其他选第 2 版；
- vLLM v0.28.0 的 `csrc/` 下已经没有给 CUDA 用的 paged attention kernel，唯一的 `paged_attention` 实现在 `csrc/rocm/attention.cu`，给 ROCm 后端用。**H100 上 attention 的 kernel 来自一个 vLLM 维护的外部分支，KV 写入的 kernel 来自 vLLM 自己**。

### 2. prefill 与 decode 共用一次 `flash_attn_varlen_func`

decode 步里一个请求、一个 KV head 上的 attention，写成循环是这样（GQA：4 个 q head 共用这组 K、V）：

```python title="decode 时一个请求、一个 KV head 组的 attention（示意：纯 Python 循环）"
# q: [4][128]，这个 KV head 对应的 4 个 q head；K、V: [L][128]，L = 2049 个 token
for h in range(4):
    s = [dot(q[h], K[t]) / 128 ** 0.5 for t in range(L)]   # 每个 t：128 次乘加
    p = softmax(s)
    o[h] = [sum(p[t] * V[t][d] for t in range(L)) for d in range(128)]   # 每个 t：128 次乘加
```

prefill 时 q 不止一行，第 i 行只对 t ≤ 自己位置的那些 token 算（因果掩码）。FlashAttention 把这几步合在一个 kernel 里，按块读 K、V，边读边更新 softmax，分数矩阵不写回显存。

**变长（varlen）**：一个 batch 里各请求的 query 行数不同（prefill 2048，decode 1），如果补齐成矩形会浪费计算。`flash_attn_varlen_func` 让所有请求的 query 首尾相接排成一个张量，另给一个前缀和数组 `cu_seqlens_q` 标出每个请求的起止行。用一个混合 batch 看：

![一次 flash_attn_varlen_func 怎样同时算 decode 与 prefill 请求（混合 batch 示例）](/img/in-post/inference-side-operators-varlen.svg)

**说明**：

- A、B 是第四章第 3 节例子里的两个 decode 请求（已有 20 个、5 个 token），D 是一个刚进来的 6 token 请求，被分到块 4；
- `cu_seqlens_q` = [0, 1, 7, 8]：第 0 行属于 A，第 1–6 行属于 D，第 7 行属于 B；
- D 的打分矩阵是下三角（因果掩码），A、B 只有一行，看得到自己全部的历史。

```python title="vllm/v1/attention/backends/flash_attn.py：FlashAttentionImpl.forward 的主路径（v0.28.0，节选）"
# !ref kvsplit
key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
...
cu_seqlens_q = attn_metadata.query_start_loc
seqused_k = attn_metadata.seq_lens
max_seqlen_q = attn_metadata.max_query_len
max_seqlen_k = attn_metadata.max_seq_len
block_table = attn_metadata.block_table
...
# !ref flash-attn-call
flash_attn_varlen_func(
    q=query[:num_actual_tokens],
    k=key_cache,
    v=value_cache,
    out=output[:num_actual_tokens],
    cu_seqlens_q=cu_seqlens_q,
    max_seqlen_q=max_seqlen_q,
    seqused_k=seqused_k,
    max_seqlen_k=max_seqlen_k,
    softmax_scale=self.scale,
    causal=causal,
    block_table=block_table,
    scheduler_metadata=scheduler_metadata,
    fa_version=self.vllm_flash_attn_version,
    ...
)
```

节选省略了 FP8 的 descale、滑动窗口、多模态前缀掩码、上下文并行和级联 attention 的分支，以及其余关键字参数；第一行原有一行注释 `(B, H, N, 2*D) -> ((B, N, H, D), (B, N, H, D))`，说明 K、V 拼在最后一维，这里移到正文。

**说明**：

- 这是一次「变长」调用：一个 batch 里所有请求的 query 首尾相接排成一个张量，`cu_seqlens_q` 给出每个请求从第几行开始；`seqused_k` 给出每个请求的 KV 有多长；`block_table` 给出每个请求的 KV 存在哪些块里；
- 参数 `k`、`v` 不是本步算出的 K、V，[而是整个 KV cache 的两个视图](#kvsplit)：kernel 按 `block_table` 自己去分页缓存里读，本步新写入的 K、V 已经在里面；
- prefill 与 decode 走的是[同一次调用](#flash-attn-call)，差别全在元数据里：

| 元数据 | prefill 步 | decode 步 |
|---|---|---|
| `query_start_loc`（`cu_seqlens_q`） | [0, 2048, 4096, 6144, 8192] | [0, 1, 2, …, 64] |
| `max_query_len` | 2048 | 1 |
| `seq_lens`（`seqused_k`） | 每个请求 2048 | 每个请求 2049 |
| `block_table` | 4 行，每行 128 个块号 | 64 行，每行 129 个块号 |

Table: 例子里两步 attention 的元数据

decode 的 attention 有一个和投影不同的性质：每个请求读的是自己的 KV，batch 再大也摊不薄。一层里每个 KV head 的一个 token 占 K、V 各 128 个 bf16，共 512 字节；它被 4 个 query head 共用，每个 query head 对它做一次点积和一次加权求和（上面循环里的两行），各 256 FLOP，合计 2048 FLOP：

![decode attention 中一个历史 token 的一个 KV head 被 4 个 q head 共用（Llama 3 8B）](/img/in-post/inference-side-operators-gqa-reuse.svg)

**decode attention 的算术强度 = 2048 ÷ 512 = 4 FLOP/B，与 batch 大小无关**，比 M = 64 的投影还低一个数量级。投影里一份权重被 batch 里所有 token 共用，attention 里一份 KV 只被它所属请求的那一个 token 用（GQA 让它多被 4 个 head 用）。

### 3. KV 写入：`slot_mapping` 与 `reshape_and_cache_flash`

**为什么分页**：请求的长度事先不知道，生成多少 token 由模型决定。如果每个请求的 KV 要放在一段连续显存里，就得按最大长度预留：最大长度 8192 的请求只生成到 2100 个 token，预留的 6000 多个位置全浪费。vLLM 借用操作系统分页内存的办法：KV cache 切成固定大小的块，请求长到哪里就要一块，块在显存里不必相邻，每个请求用一张表记下自己的块号。这样一个请求最多浪费最后一块里没用完的 15 个位置。

KV cache 按块分页：vLLM 默认每块 16 个 token（`CacheConfig.DEFAULT_BLOCK_SIZE = 16`，FlashAttention 后端接受 16 的倍数），调度器给每个请求分配若干块，块号记在这个请求在 `block_table` 里的那一行。一个 token 在缓存里的位置叫 slot，slot 号 = 块号 × 16 + 块内偏移。

**例子**：三个请求在某个 decode 步各算 1 个新 token，batch 为 CUDA Graph 补齐到 4：

- 请求 A：prompt 20 个 token，占块 7（位置 0 到 15）和块 3（位置 16 到 19），本步新 token 的位置是 20；
- 请求 B：prompt 5 个 token，占块 5，本步位置是 5；
- 请求 C：prompt 16 个 token，正好占满块 2，本步位置 16 需要新块，调度器分给它块 9。

![一个 decode 步里 slot_mapping 的计算与 KV cache 的写入位置（block_size = 16）](/img/in-post/inference-side-operators-slot-mapping.svg)

**说明**：

- 上层是两个输入：`block_table` 每个请求一行，`positions` 每个 token 一格；
- 中层的 Triton kernel 对每个 token 查表：A 的位置 20 落在第 20 // 16 = 1 列，块号 3，块内偏移 4，slot = 52；补齐的第 4 个 token 写 -1；
- 下层是一层的 KV cache：每格一个 slot，存 8 个 KV head 的 K 和 V。浅色是历史 token，深色框是本步写入的三格。

算 `slot_mapping` 的是 Model Runner V2 的一个 Triton kernel：

```python title="vllm/v1/worker/gpu/block_table.py：_compute_slot_mappings_kernel（v0.28.0，节选）"
if batch_idx == tl.num_programs(1) - 1:
    # !ref pad
    # Pad remaining slots to -1. This is needed for CUDA graphs.
    actual_num_tokens = tl.load(query_start_loc + batch_idx)
    for i in range(actual_num_tokens, max_num_tokens, TRITON_BLOCK_SIZE):
        offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
        tl.store(slot_mapping_ptr + offset, PAD_ID, mask=offset < max_num_tokens)
    return
...
for i in range(start_idx, end_idx, TRITON_BLOCK_SIZE):
    offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
    positions = tl.load(pos + offset, mask=offset < end_idx, other=0)
    block_indices = positions // (block_size * CP_SIZE)
    block_offsets = positions % (block_size * CP_SIZE)
    block_numbers = tl.load(
        block_table_ptr + req_state_idx * block_table_stride + block_indices
    )
    if CP_SIZE == 1:
        # Common case: Context parallelism is not used.
        # !ref slot
        slot_ids = block_numbers * block_size + block_offsets
    ...
    tl.store(slot_mapping_ptr + offset, slot_ids, mask=offset < end_idx)
```

节选省略了加载 `block_table` 指针的几行和上下文并行（`CP_SIZE > 1`）的分支。

写入 KV cache 的是 vLLM 自己的 CUDA kernel，一个 CUDA block 处理一个 token：

```cpp title="csrc/libtorch_stable/cache_kernels.cu：reshape_and_cache_flash_kernel 的开头（v0.28.0，节选）"
const int64_t token_idx = blockIdx.x;
const int64_t slot_idx = slot_mapping[token_idx];
// NOTE: slot_idx can be -1 if the token is padded
// !ref skip
if (slot_idx < 0) {
  return;
}
// !ref locate +1
const int64_t block_idx = slot_idx / block_size;
const int64_t block_offset = slot_idx % block_size;
...
cache_t* __restrict__ key_dst =
    key_cache + block_idx * block_stride + block_offset * page_stride;
cache_t* __restrict__ value_dst =
    value_cache + block_idx * block_stride + block_offset * page_stride;
```

**说明**：

- Triton kernel 把[块号和块内偏移合成 slot](#slot)，CUDA kernel 再[拆回来](#locate)，用 KV cache 的步长算出写入地址。两个 kernel 之间只传一个 int64 数组，写入端不需要知道 `block_table`；
- 补齐的 token [在 Triton kernel 里写成 -1](#pad)，[在 CUDA kernel 里直接返回](#skip)。C++ 侧 `reshape_and_cache_flash` 的注释说明了为什么要这样：v1 里 `key` 的行数包含为 CUDA Graph 补齐的行，`slot_mapping` 的长度才是真实的 token 数；
- FlashAttention 后端的 KV cache 逻辑形状是 `(num_blocks, num_kv_heads, block_size, 2 * head_size)`，K 和 V 拼在最后一维；默认的 `NHD` 布局下物理顺序是 `(num_blocks, block_size, num_kv_heads, 2 * head_size)`，图里一格就是这里的一个 `block_size` 下标。写入的 kernel 和读的 FlashAttention 必须对这个布局有同样的理解，这是第六章第 2 节的契约之一。

把这个布局展开到元素，算一下 slot 52（块 3、块内偏移 4）写到哪里。`FlashAttentionImpl.do_kv_cache_update` 把 `kv_cache` 在最后一维切成 `key_cache`、`value_cache` 两个视图，它们的步长相同：块与块相差 16 × 8 × 256 = 32768 个元素（`block_stride`），slot 与 slot 相差 8 × 256 = 2048（`page_stride`），head 与 head 相差 256（`head_stride`）。C++ 侧直接从 `key_cache.stride(0)`、`stride(1)`、`stride(2)` 读出这三个数：

![FlashAttention 后端一层 KV cache 的物理布局与 slot 52 的写入地址（NHD，bf16）](/img/in-post/inference-side-operators-kv-layout.svg)

**说明**：

- 一个 slot 4 KiB：8 个 KV head × (128 + 128) 个 bf16 × 2 字节；一块 16 个 slot，64 KiB；
- K、V 拼在同一个 slot 里，`head_stride` 是 256 而不是 128。kernel 里的判断 `is_contiguous_heads = (head_stride == head_size)` 因此为假，走按 head 拷贝的分支：一个 CUDA block 512 个线程，每个 warp（32 个线程）负责一个 head，把它的 K 和 V 各 128 个数拷到 `key_dst + h × 256`、`value_dst + h × 256`；8 个 head 用掉 16 个 warp 里的 8 个；
- 一层一个这样的张量，32 层各有一个，`slot_mapping` 32 层共用：同一个 token 在每一层都写到 slot 52。

一步里两张表的读写顺序：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一步推理里 block_table 与 slot_mapping 的写读顺序（Model Runner V2）
flowchart TB
    S1["<b>调度器（CPU）</b><br/>• 给新 token 分配块<br/>• 块号追加到请求的 block_table 行"]
    S2["<b>_compute_slot_mappings_kernel</b><br/>• 每步算一次，32 层共用<br/>• 输出 slot_mapping，补齐行写 -1"]
    S3["<b>reshape_and_cache_flash（每层一次）</b><br/>• 按 slot_mapping 写本步的 K、V"]
    S4["<b>flash_attn_varlen_func（每层一次）</b><br/>• 按 block_table 读全部历史 K、V"]
    S1 -- "block_table 拷到 GPU" --> S2
    S2 -- "slot_mapping" --> S3
    S3 -- "先写后读" --> S4
    S1 -- "block_table、seq_lens" --> S4
```

**说明**：

- `slot_mapping` 只在每步开始时算一次，32 层共用；每层各调一次写入和一次 attention；
- **写入用 slot_mapping，读取用 block_table**：写的是本步的几个 token，按 token 寻址最直接；读的是一个请求的全部历史，按块寻址才能让 kernel 一次搬一整块。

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
- 每个 token 128 KiB 的算法：一层 8 个 KV head × (K 128 + V 128) × 2 字节 = 4 KiB，32 层 128 KiB；
- 这个代价是用显存换计算：不存 KV，每步就要把每个请求的全部历史 token 重算一遍 K、V 投影。

## 五、张量并行的 all-reduce 按消息大小选实现

> **假设把单卡换成两卡张量并行（TP=2），一步 decode 与一步 8K prefill 的 all-reduce 各走哪个实现？[^q4]**

Llama 3 8B 一块 H100 就放得下。这一章假设把它换成两卡 [TP](# "tip: Tensor Parallelism，张量并行：把一层的权重按列或按行切到多张卡上，每张卡算一部分，再用集合通信合并。")，看多出来的通信算子。

### 1. 一步里的 all-reduce 消息多大

**两卡怎么切一层**：vLLM 的 Llama 用两种切法交替：

- `qkv_proj`、`gate_up_proj` 是列并行（`QKVParallelLinear`、`MergedColumnParallelLinear`）：按输出维切，每张卡拿一半的 head（16 个 q head、4 个 KV head）和一半的 MLP 中间维（7168），各算各的，不需要通信。attention 本来就按 head 独立，所以每张卡只算自己那 16 个 head；
- `o_proj`、`down_proj` 是行并行（`RowParallelLinear`）：按输入维切。上一步每张卡手里正好是输入的一半（自己那 16 个 head 的输出，或 7168 维中间结果），乘上权重对应的一半列，得到的是完整形状 `[T, 4096]` 的**部分和**，两张卡的部分和相加才是正确结果。

**all-reduce**：一种集合通信，每张卡拿出一个同形状的张量，通信后每张卡都得到所有卡的张量逐元素相加的和。用 4 个数手算一次行并行：

![两卡 RowParallelLinear 的部分和与 all-reduce（玩具数值与真实规模）](/img/in-post/inference-side-operators-row-parallel.svg)

`x` = [1, 2, 3, 4]，`W` = [[1, 0, 2, 1], [0, 1, 1, −1]]，不切分时 `F.linear(x, W)` = [11, 1]；两卡各算一半得 [1, 2] 和 [10, −1]，相加同样是 [11, 1]（PyTorch 2.2.2 CPU）。

`o_proj` 和 `down_proj` 每层各一次 all-reduce，嵌入层 `VocabParallelEmbedding` 在 TP > 1 时也要一次（每张卡只有一半词表，查不到的行填 0，再相加），每次的消息都是完整的 `[T, 4096]`；一步 1 + 32 × 2 = 65 次：

| | prefill 步（T = 8192） | decode 步（T = 64） |
|---|---:|---:|
| 一次 all-reduce 的消息 | 8192 × 4096 × 2 B = 64 MiB | 64 × 4096 × 2 B = 512 KiB |
| 一步的次数 | 65 | 65 |

Table: 两卡张量并行时一次 all-reduce 的消息大小（bf16）

### 2. 不开编译：`CudaCommunicator` 逐个尝试

一张卡怎样拿到另一张卡的数据，有几种做法，vLLM 在 H100 上会用到三种：

1. **vLLM 的 custom all-reduce**：启动时每张卡分配一块缓冲区，用 CUDA IPC（进程间共享显存句柄）把地址告诉其他卡。H100 之间有 NVLink，一张卡的 kernel 可以直接读另一张卡的显存。两卡时 `custom_all_reduce.cuh` 固定走 `cross_device_reduce_1stage`：每张卡的 kernel 把两张卡缓冲区里同一位置的数读进来相加，写进自己的输出，一个 kernel 做完；
2. **PyTorch 的对称内存（symmetric memory）all-reduce**：每张卡在同一个虚拟地址布局下分配一块显存，借助 NVSwitch 的[多播](# "tip: multicast：NVSwitch 提供的硬件功能，一次写可以同时送到多张卡，一次读可以在交换机里把多张卡的值相加（NVLink SHARP）。")做规约，适合大消息；
3. **NCCL**（NVIDIA Collective Communications Library）：NVIDIA 的通用集合通信库，按消息大小和拓扑自己选算法。vLLM 的 `pynccl` 是用 `ctypes` 直接调 NCCL 的封装，不经过 `torch.distributed`。

`CudaCommunicator.all_reduce` 按顺序试：

```python title="vllm/distributed/device_communicators/cuda_communicator.py：CudaCommunicator.all_reduce（v0.28.0，节选）"
def all_reduce(self, input_):
    ...
    # always try quick reduce first, then flashinfer, then the AITER or vLLM
    # custom allreduce, and then pynccl. (quick reduce just for ROCM MI3*)
    ...
    ca_comm = self.ca_comm
    if (
        ca_comm is not None
        and not ca_comm.disabled
        and ca_comm.should_custom_ar(input_)
    ):
        out = ca_comm.custom_all_reduce(input_)
        assert out is not None
        return out
    symm_mem_comm = self.symm_mem_comm
    if symm_mem_comm is not None and symm_mem_comm.should_use_symm_mem(input_):
        out = symm_mem_comm.all_reduce(input_)
        assert out is not None
        return out
    pynccl_comm = self.pynccl_comm
    ...
    out = pynccl_comm.all_reduce(input_)
```

节选省略了排在前面的三项：NCCL 对称内存（`VLLM_USE_NCCL_SYMM_MEM`，默认关）、ROCm 的 quick reduce、FlashInfer 的单独 all-reduce（`VLLM_ALLREDUCE_USE_FLASHINFER`，默认关）和 AITER 的 custom all-reduce（ROCm），以及最后的 PyTorch 兜底。

```python title="vllm/distributed/device_communicators/custom_all_reduce.py：should_custom_ar（v0.28.0）"
def should_custom_ar(self, inp: torch.Tensor):
    if self.disabled or self.world_size > 8:
        return False
    inp_size = inp.numel() * inp.element_size()
    # custom allreduce requires input byte size to be multiples of 16
    if inp_size % 16 != 0:
        return False
    if not is_weak_contiguous(inp):
        return False
    # for 4 or more non NVLink-capable GPUs, custom allreduce provides
    # little performance improvement over NCCL.
    if self.world_size == 2 or self.fully_connected:
        # !ref ar-max
        return inp_size < self.max_size
    return False
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：不开编译时 H100 上一次 all-reduce 的实现选择（vLLM v0.28.0，CUDA）
flowchart TB
    IN["<b>一次 all-reduce</b><br/>• 消息 S 字节，bf16"]
    D1{"S 小于 custom all-reduce 的上限？"}
    D2{"对称内存可用且 S 不超过它的上限？"}
    CA["<b>vLLM 的 custom all-reduce</b><br/>• csrc/custom_all_reduce.cuh<br/>• 两卡上限 8 MiB"]
    SM["<b>PyTorch 对称内存 all-reduce</b><br/>• torch.ops.symm_mem 的 two-shot / multimem<br/>• 9.0 上两卡、八卡上限 64 MiB"]
    NC["<b>pynccl</b><br/>• vLLM 用 ctypes 直接调 NCCL"]
    IN --> D1
    D1 -- "是" --> CA
    D1 -- "否" --> D2
    D2 -- "是" --> SM
    D2 -- "否" --> NC
```

**说明**：

- custom all-reduce 的默认上限是 `max_size=8192 * 1024`，即 8 MiB，[比较用的是小于号](#ar-max)。对称内存通信器启用时，上限还要和 `CUSTOM_ALL_REDUCE_MAX_SIZES` 取小：compute capability 9.0 上两卡、四卡不变，六卡 512 KiB，八卡 256 KiB；
- PyTorch 对称内存这一档默认打开（`VLLM_ALLREDUCE_USE_SYMM_MEM` 默认为 1），但初始化时要求多播（multicast）可用，否则通信器标成不可用，直接落到 NCCL；
- 例子里两卡、不开编译：decode 的 512 KiB 走 custom all-reduce；prefill 的 64 MiB 不小于 8 MiB，多播可用时走对称内存，否则走 NCCL。

### 3. 开编译：all-reduce 与 RMSNorm 融成一个 FlashInfer kernel

开编译时还有一层。默认优化级别 O2 打开 `fuse_allreduce_rms`，条件是 TP > 1、CUDA、装了 FlashInfer、compute capability 为 9.0 或 10.x。这个 pass 在编译图里找「all-reduce 之后紧跟加残差和 RMSNorm」的模式，替换成 FlashInfer 的 `allreduce_fusion`（模式码 `kARResidualRMSNorm`）：通信、加残差、归一化在一个 kernel 里做完。Llama 的每一次 all-reduce 后面都正好是下一个 RMSNorm，全部符合这个模式。

替换前后的写法：

```python title="vllm/compilation/passes/fusion/allreduce_rms_fusion.py：AllReduceFusedAddRMSNormPattern（v0.28.0，节选）"
def pattern(residual, input, weight):
    allreduce_output = tensor_model_parallel_all_reduce(input)
    rms, residual = vllm.ir.ops.fused_add_rms_norm(
        allreduce_output, residual, weight, self.epsilon
    )
    return rms, residual

def replacement(residual, input, weight):
    allreduce = auto_functionalized(
        flashinfer_trtllm_fused_allreduce_norm,
        allreduce_in=input,
        residual=residual,
        # !ref norm-none
        norm_out=None,
        ...
        pattern_code=flashinfer_comm.AllReduceFusionPattern.kARResidualRMSNorm,
        ...
    )
    # allreduce_in, residual
    return allreduce[1], allreduce[2]
```

节选去掉了类型注解和量化相关的参数。

`norm_out` [传的是 `None`](#norm-none)，调用处见到 `None` 就令 `norm_out = allreduce_in`、`residual_out = residual`：结果原地写回两个输入缓冲区。接着上一节的玩具数（GPU 0 的部分和 [1, 2]、另一张卡 [10, −1]，residual = [1, 1]，weight = [1, 1]）：

![all-reduce、加残差、RMSNorm 融合前后 GPU 0 上的缓冲区（玩具数值）](/img/in-post/inference-side-operators-ar-fusion.svg)

**说明**：

- 拆开时 all-reduce 要把和 [11, 1] 写成一个新张量，RMSNorm 再把它读回来；融合后这个中间张量不存在；
- 加残差得 [12, 2]，均方根 $$\sqrt{(144 + 4) / 2} = 8.602$$，归一化得 [1.395, 0.233]（PyTorch 2.2.2 CPU，fp32）；
- decode 一次 all-reduce 的消息 512 KiB，拆开时多一次 512 KiB 的写和读，还多一次 kernel 启动；一步 65 次，每一次后面都紧跟一个 RMSNorm（嵌入层之后是第 0 层不带残差的那次），都能融合。

这个融合有大小上限，由 `FI_ALLREDUCE_FUSION_MAX_SIZE_MB` 按 compute capability 和卡数给出，换算成 token 数后，超过的那段编译范围不做替换：

| 卡数（compute capability 9.0） | 融合上限 | 换算成 token 数（hidden 4096，bf16） | 例子里的 prefill（8192） | 例子里的 decode（64） |
|---:|---:|---:|---|---|
| 2 | 64 MB | 8192 | 融合 | 融合 |
| 4 | 2 MB | 256 | 不融合 | 融合 |
| 8 | 0.5 MB | 64 | 不融合 | 融合 |

Table: FlashInfer all-reduce 融合在 H100 上的上限（vLLM v0.28.0）

**说明**：

- 表里的「MB」在源码里按 `MiB = 1024 * 1024` 换算，两卡的上限 64 × 2²⁰ ÷ (4096 × 2) = 8192 个 token，正好等于 `max_num_batched_tokens`；
- 不融合的那段范围，all-reduce 回到上一节的逐个尝试；
- **同一个「all-reduce」在 v0.28.0 的默认配置下有四种实现**：FlashInfer 的融合 kernel、vLLM 的 custom all-reduce、PyTorch 的对称内存、NCCL。选哪个取决于是否开编译、卡数、消息大小和硬件能力。

## 六、推理特有的五类契约

前四章里，有些算子的 schema 和调用方式与一个普通的前向函数不一样：输出由调用者传进来，KV cache 被原地改写，权重有自己的存储格式，采样只承诺分布相同，kernel 要能被录进图里。这五类要求不属于数学语义，属于推理引擎与算子之间的约定，本文把它们叫推理特有的契约。

### 1. 输出预分配，作为可变参数传入

```cpp title="csrc/libtorch_stable/torch_bindings.cpp：silu_and_mul 的 schema（v0.28.0）"
ops.def("silu_and_mul(Tensor! result, Tensor input) -> ()");
```

```python title="vllm/model_executor/layers/activation.py：SiluAndMul.forward_cuda（v0.28.0）"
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
- 第一个理由是调用者能决定输出放在哪：attention 的 `output` 先按 `[T, 32 × 128]` 分配，再 `view` 成 `[T, 32, 128]` 传进去，`flash_attn_varlen_func` 只写前 `num_actual_tokens` 行，补齐的行留着不管；
- 第二个理由是 CUDA Graph。`unified_attention_with_output` 上的装饰器 `eager_break_during_capture` 的文档写明：被它装饰的算子必须写进调用者提供的输出，「返回一个新张量，每次重放地址都会变，下游的图段就会失效」；
- 代价是正确性压到了调用者身上：形状、步长、数据类型分配错了，kernel 不一定报错。

拿一个 50 个请求的 decode 步看（CUDA Graph 把它补齐到 56，第 5 节讲补齐）：

![decode 50 个请求补齐到 56 时 attention 的输出缓冲区由谁分配、谁写](/img/in-post/inference-side-operators-attn-output.svg)

**说明**：

- `output` 按补齐后的 56 行分配，attention 只写真实的 50 行；补齐的 6 行内容未定义，后面的 `o_proj` 照样把它们算一遍，结果在采样前被 `logits_indices` 丢掉；
- 调用者分配、算子只写，和[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)里 `_C.rms_norm` 的 `Tensor! result` 是同一种 schema；不同的是这里的输出缓冲区还要在 CUDA Graph 重放之间保持地址不变。

### 2. 跨步的持久状态：原地写 KV cache

```cpp title="csrc/libtorch_stable/torch_bindings.cpp：reshape_and_cache_flash 的 schema（v0.28.0）"
ops.def(
    "reshape_and_cache_flash(Tensor key, Tensor value,"
    "                        Tensor! key_cache,"
    "                        Tensor! value_cache,"
    "                        Tensor slot_mapping,"
    "                        str kv_cache_dtype,"
    "                        Tensor k_scale, Tensor v_scale) -> ()");
```

```python title="vllm/model_executor/layers/attention/attention.py：unified_kv_cache_update 与它的注册（v0.28.0，节选）"
def unified_kv_cache_update(key, value, layer_name):
    """
    Returns a dummy that is passed to unified_attention to signal a side effect and
    the data dependency between them to ensure torch.compile preserves ordering.
    """
    layer_name = _resolve_layer_name(layer_name)
    # !ref ctx
    _, attn_layer, kv_cache, layer_slot_mapping = get_attention_context(layer_name)
    if layer_slot_mapping is not None:
        attn_layer.impl.do_kv_cache_update(
            attn_layer, key, value, kv_cache, layer_slot_mapping,
        )
    # !ref dummy
    return key.new_empty(0)


direct_register_custom_op(
    op_name="unified_kv_cache_update",
    op_func=unified_kv_cache_update,
    fake_impl=unified_kv_cache_update_fake,
    # !ref noarg
    mutates_args=[],
)
```

节选去掉了类型注解和一条断言。

**说明**：

- C++ 算子的 schema 把 `key_cache`、`value_cache` 标成 `Tensor!`：**KV cache 是一个跨步存在的状态，每一步原地追加，直到请求结束才释放**；
- 到了编译图这一层，KV cache 干脆不是参数：它[从前向上下文里取](#ctx)，所以注册时[不声明任何可变参数](#noarg)。为了不让编译器把写入和 attention 的顺序调乱，写入算子[返回一个空张量](#dummy)，作为 `kv_cache_dummy_dep` 传给 attention，造出一条数据依赖；
- **前向上下文**（`ForwardContext`）是 vLLM 每一步开始时设置的一个全局对象，装着这一步的 attention 元数据、`slot_mapping`（按层名索引的字典）和不参与编译的层对象；`get_attention_context(layer_name)` 从里面取出这一层的 `Attention` 对象、它的 `kv_cache` 张量和 `slot_mapping`。编译图里只传层名这个字符串，张量不进图；
- 契约的内容有三条：只写 `slot_mapping` 指定的位置，-1 跳过；按后端 `get_kv_cache_shape` 与步长顺序定义的布局写，读写两端理解一致；KV 用 FP8 存储时，按 `k_scale`、`v_scale` 量化；
- 为了什么：decode 步只为 64 个新 token 算 K、V 投影，而不是为 64 × 2049 个；代价是每个 token 128 KiB 常驻显存（第四章第 4 节）。

编译图里两个算子和 KV cache 的关系：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：编译图里 KV 写入与 attention 的顺序靠一个空张量维持（一层）
flowchart TB
    KV["<b>k、v</b><br/>• 本步 T 个 token，qkv_proj 的输出切出来"]
    UPD["<b>unified_kv_cache_update</b><br/>• 参数：k、v、层名<br/>• mutates_args=[]<br/>• 按 slot_mapping 写 kv_cache<br/>• 返回空张量 dummy"]
    ATT["<b>unified_attention_with_output</b><br/>• 参数：q、k、v、output、层名<br/>• 多一个 kv_cache_dummy_dep=dummy<br/>• 按 block_table 读 kv_cache，写 output"]
    CTX["<b>ForwardContext（图外）</b><br/>• 层名 → Attention 对象 → kv_cache<br/>• 层名 → slot_mapping"]
    KV --> UPD
    UPD -- "dummy（数据依赖）" --> ATT
    CTX -. "运行时按层名取" .-> UPD
    CTX -. "运行时按层名取" .-> ATT
```

**说明**：

- 编译器看图时只看数据依赖。KV cache 不在图里，如果没有 `dummy` 这条边，`unified_attention_with_output` 和 `unified_kv_cache_update` 之间就没有先后关系，编译器可以把 attention 排到写入前面；
- 排反了会怎样：第四章第 3 节例子里的请求 A，本步位置 20 的 K、V 还没写进 slot 52，attention 按 `seq_lens` = 21 去读，第 21 个读到的是 slot 52 里的旧数据，这一步的输出悄悄出错，不报任何错。

### 3. 低比特权重格式

第三章算过，decode 的投影时间由读权重决定。权重从 bf16 换成 4 bit，要读的字节变成四分之一：15.0 GB 变成约 3.75 GB（不计 scale），读权重的下限从 4.48 ms 降到约 1.12 ms。代价是 kernel 要在乘之前把权重解量化，精度上的影响见[《高效推理与压缩（03）：训练后量化：误差模型、GPTQ、AWQ 与旋转》](/post-training-quantization-gptq-awq-and-rotation.html)。

**量化与解量化**：4 bit 只能表示 16 个整数。把一组权重（常见的组大小是沿输入维相邻的 128 个）除以一个共同的缩放系数 scale，取整成 −8 到 7 之间的整数存下来；用的时候乘回 scale。用 8 个数手算一遍（组大小取 8 只为好算；取整用就近取整，GPTQ 等方法挑整数的办法不同，存储格式一样）：

![8 个 bf16 权重量化成 4 bit、打包进一个 int32 与解量化（组大小 8 的玩具例子）](/img/in-post/inference-side-operators-int4-pack.svg)

**说明**：

- 存储值是 q + 8，范围 0 到 15，vLLM 把这种格式叫 `uint4b8`（4 位无符号、偏置 8）。GPTQ 格式的对称 4 bit checkpoint 用的就是它；
- 8 个 4 位数打包进一个 int32，第 i 个占第 4i 到 4i+3 位，和 vLLM `pack_quantized_values_into_int32` 的打包方式一致。16 字节的 bf16 变成 4 字节；
- 每组还要存一个 bf16 的 scale。组大小 128 时每个权重摊 16 ÷ 128 = 0.125 bit，合计 4.125 bit：15.0 GB × 4.125 ÷ 16 = 3.87 GB，读权重的下限约 1.15 ms；
- 解量化发生在 kernel 里：从显存读 int32，在寄存器里拆成 8 个数、减 8、乘 scale，直接参加乘加，解量化后的 bf16 权重从不写回显存。

vLLM v0.28.0 在 `vllm/model_executor/kernels/linear/` 下按格式分出六个家族：

| 目录 | 格式 | CUDA 上的实现 |
|---|---|---|
| `mixed_precision/` | 权重低比特，激活 bf16 / fp16（[W4A16](# "tip: 权重 4 bit、激活 16 bit 的写法；W8A8 是权重和激活都 8 bit。") 等），或激活 FP8 的 W4A8 | `cutlass.py`（W4A8）<br/>`machete.py`<br/>`allspark.py`<br/>`marlin.py`<br/>`conch.py`<br/>`exllama.py`<br/>`triton_w4a16.py`<br/>`humming.py` |
| `scaled_mm/` | FP8 / INT8 权重与激活，带 scale | `cutlass.py`<br/>`deep_gemm.py`<br/>`flashinfer.py`<br/>`marlin.py`<br/>`triton.py`<br/>`pytorch.py` 等 |
| `mxfp4/` | [MXFP4](# "tip: OCP Microscaling 格式的 4 位浮点：每 32 个元素共用一个 8 位的 2 的幂 scale。MXFP6、MXFP8 同理。") | `flashinfer.py`<br/>`marlin.py`<br/>`emulation.py` 等 |
| `mxfp6/` | MXFP6 | `emulation.py` |
| `mxfp8/` | MXFP8 | `flashinfer.py`<br/>`marlin.py`<br/>`emulation.py` 等 |
| `nvfp4/` | [NVFP4](# "tip: NVIDIA 的 4 位浮点格式：每 16 个元素共用一个 FP8 scale，再加一个张量级的 fp32 scale。") | `cutlass.py`<br/>`flashinfer.py`<br/>`fbgemm.py`<br/>`marlin.py`<br/>`emulation.py` 等 |

Table: vLLM v0.28.0 的低比特线性层家族

同一个家族里有多个实现，按性能排成候选表，加载模型时逐个检查：

```python title="vllm/model_executor/kernels/linear/__init__.py：mixed precision 家族在 CUDA 上的候选（v0.28.0）"
# in priority/performance order (when available)
_POSSIBLE_KERNELS: dict[PlatformEnum, list[type[MPLinearKernel]]] = {
    PlatformEnum.CUDA: [
        CutlassW4A8LinearKernel,
        MacheteLinearKernel,
        AllSparkLinearKernel,
        MarlinLinearKernel,
        ConchLinearKernel,
        ExllamaLinearKernel,
        TritonW4A16LinearKernel,
        HummingLinearKernel,
    ],
    ...
}
```

**说明**：

- `choose_mp_linear_kernel` 按顺序检查每个候选：被 `VLLM_DISABLED_KERNELS` 禁掉的跳过，`get_min_capability()` 高于当前 GPU 的跳过，`can_implement(config)` 返回假的跳过，第一个通过的胜出；
- 选中之后，`process_weights_after_loading` 把权重重排成这个 kernel 自己的布局，比如 Machete 调用 `machete_prepack_B`，Marlin 调用 `gptq_marlin_repack`。**显存里的权重格式属于选中的 kernel**，不是 checkpoint 的格式，换 kernel 就要在加载时重新重排；
- 这是推理侧独有的：训练要对权重求梯度、更新权重，权重必须保持在可以直接运算的格式里；推理的权重只读，可以为某一个 kernel 重排到最适合它读取的样子。

以 H100 上一个对称 4 bit、组大小 128、bf16 激活、没有 act-order 的 GPTQ 模型为例：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：H100 上 GPTQ 4 bit（uint4b8，组大小 128，bf16 激活）的线性层怎样选出 Machete（vLLM v0.28.0）
flowchart TB
    CFG["<b>MPLinearLayerConfig</b><br/>• weight_type = uint4b8，group_size = 128<br/>• act_type = bfloat16，没有 zero point 和 g_idx"]
    C1{"CutlassW4A8 能实现？"}
    C2{"Machete 能实现？"}
    MA["<b>选中 MacheteLinearKernel</b><br/>• 加载后 machete_prepack_B 重排权重"]
    NX["<b>检查下一个</b><br/>• AllSpark、Marlin、…"]
    CU["<b>选中 CutlassW4A8LinearKernel</b><br/>• FP8 激活的 W4A8 模型走这里"]
    CFG --> C1
    C1 -- "否：要 FP8 激活" --> C2
    C1 -- "是" --> CU
    C2 -- "是" --> MA
    C2 -- "否" --> NX
```

**说明**：

- `CutlassW4A8LinearKernel` 要求激活是 `float8_e4m3fn`，bf16 激活的层被它拒绝；
- Machete 只在 compute capability 9.0 上可用，支持无 zero point 的 `uint4b8`、bf16 激活下的组大小 −1、64、128，并要求输入维是 64 的倍数、输出维是 128 的倍数；
- Llama 3 8B 的四个投影都满足，于是选中 Machete。

### 4. 采样

采样是生成的最后一步，训练里没有对应的算子。它把每个请求的一行 logits 变成一个 token id：

- **softmax**：logits 减去最大值后取指数、除以总和，变成概率；temperature T 先把 logits 除以 T，T < 1 让分布更尖，T = 0 就是贪心，直接取最大的那个；
- **top-k**：只留 logits 最大的 k 个，其余设成 −∞（softmax 后概率为 0）；
- **top-p**：按概率从大到小累加，只留累计概率刚到 p 的最少那几个；
- **抽样**：从过滤后的分布里随机抽一个。Gumbel-max 是一种不用排序、不用累加的抽法：给每个 logit 加一个独立的 Gumbel 噪声 $$-\log(-\log u)$$（u 在 0 到 1 之间均匀分布），取 argmax，抽中第 i 个的概率正好等于它的 softmax 概率。

5 个 token 的词表走一遍（temperature 1，top-k = 3，top-p = 0.8）：

![5 个 token 的词表上 top-k、top-p 与 Gumbel-max 抽样（temperature 1）](/img/in-post/inference-side-operators-sampling-toy.svg)

最后一列是 PyTorch 2.2.2 CPU 上 `torch.manual_seed(0)` 后抽 20 万次的频率，0.7336 和 0.2664 与 top-p 后的概率 0.7311、0.2689 相差不到 0.003。

Model Runner V2 的 `Sampler.sample` 在两个实现之间选：

```python title="vllm/v1/worker/gpu/sample/sampler.py：Sampler.sample（v0.28.0，节选）"
top_k, top_p = self.sampling_states.get_top_k_top_p(
    expanded_idx_mapping, idx_mapping_np
)
# !ref fi-cond +9
use_flashinfer = self.use_flashinfer and not (
    # Don't use FI sampler if no requests use top_k/top_p, if there are
    # any greedy requests or per-request seeds, or if post-processed
    # logprobs need to be returned for any requests.
    (top_k is None and top_p is None)
    or (return_logprobs and self.logprobs_mode in PROCESSED_LOGPROBS_MODES)
    or self.sampling_states.any_greedy(idx_mapping_np)
    or self.sampling_states.any_explicit_seed(idx_mapping_np)
)

# Sample the next token.
if use_flashinfer:
    sampled = flashinfer_sample(processed_logits, top_k, top_p).to(torch.int64)
else:
    processed_logits = apply_top_k_top_p(processed_logits, top_k, top_p)
    # !ref gumbel
    sampled = gumbel_sample(
        processed_logits,
        expanded_idx_mapping,
        self.sampling_states.temperature.gpu,
        self.sampling_states.seeds.gpu,
        pos,
        apply_temperature=False,
        use_fp64=self.use_fp64_gumbel,
    )
```

**说明**：

- `self.use_flashinfer` 在构造时定下：CUDA 平台、`VLLM_USE_FLASHINFER_SAMPLER` 未设为 0、GPU 被 FlashInfer 支持、不需要返回采样掩码。每一步还要[再判断一次](#fi-cond)：这一批里有请求用了 top-k 或 top-p，没有贪心请求，没有显式指定 seed 的请求；
- 走 FlashInfer 时，只给 top-k 或只给 top-p 就调用各自的采样接口，同时给了两者才调用 `flashinfer.sampling.top_k_top_p_sampling_from_logits`。不走 FlashInfer 路径时，先由 `apply_top_k_top_p` 把过滤掉的 logits 设成 −∞，再调用 vLLM 自己在 `gumbel.py` 里写的 [Triton kernel](#gumbel)，用 Gumbel 噪声加 argmax 抽样。这个 kernel 把 128256 个 logits 切成每块 1024 个、共 126 块，每块先求局部 argmax，再在 126 个局部最大值里取最大；噪声的随机数由请求的 seed 和 token 位置决定，同一个 seed 重跑得到同一个 token；temperature 为 0 时不加噪声，就是贪心；
- 契约和前向算子不同。`flashinfer_sample` 的文档写着：它和 PyTorch 原生的 `random_sample`「在统计上等价」，用拒绝采样避免对整张 logits 排序，**但不保证逐个 token 输出相同**。前向算子的「对」用容忍度定义，采样算子的「对」用分布定义；需要可复现的请求（显式 seed）就不走 FlashInfer。

采样参数的语义（temperature、top-k、top-p、惩罚项）在[《大模型推理系统揭秘（10）：输出在变：采样参数与结构化输出》](/output-changes-sampling-and-structured-output.html)里讲过，这里只看它对算子的要求。

### 5. 可被 CUDA Graph 捕获

decode 一步有三百多次 kernel 启动（一层约 10 个，32 层），GPU 上每个 kernel 只算 64 行，CPU 逐个启动的开销就成了一个不能忽略的部分。启动一个 kernel，CPU 要走完 Python 层、PyTorch 的分发、CUDA 驱动的参数打包，才把它放进 GPU 的队列；GPU 算得比 CPU 发得快时，GPU 就在两个 kernel 之间空等。CUDA Graph 把一步里的 kernel 启动、参数和显存地址录下来，之后一次提交整张图重放。代价是**图里的一切都固定了**：kernel、启动参数、每个张量的地址、每个张量的形状。

vLLM 默认在启动时按 51 个 token 数捕获：1、2、4，8 到 248 每隔 8 一个，256 到 512 每隔 16 一个（最大值是 `min(max_num_seqs × 2, 512)` 再和 `max_num_batched_tokens` 取小）。一步的 token 数向上补齐到最近的捕获大小。图里录的是地址，所以输入必须放在启动时就分配好的缓冲区里，每步只改写内容。以一个 50 个请求的 decode 步为例：

![decode 50 个请求补齐到 56 时 CUDA Graph 读的预分配缓冲区（vLLM v0.28.0，Model Runner V2）](/img/in-post/inference-side-operators-cudagraph-buffers.svg)

**说明**：

- `InputBuffers` 在 Model Runner V2 启动时按 `max_num_tokens`（即 `max_num_batched_tokens` = 8192）分配 `input_ids`、`positions` 等张量；`BlockTables.slot_mappings` 也按 8192 分配；
- 补齐 slot_mapping 的那段 Triton 代码（第四章第 3 节）从真实 token 数一直写到缓冲区末尾，所以第 50 行起全是 -1；
- 51 个大小各录一张图，50 落在 48 与 56 之间，用 56 的那张；多算的 6 行不影响结果。

`FULL_AND_PIECEWISE` 模式下按 batch 的样子选图：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：FULL_AND_PIECEWISE 模式下一步推理怎样选 CUDA Graph（vLLM v0.28.0，Model Runner V2）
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
- 含 prefill 的 batch 里，每个请求的 Q 长度、`max_query_len`、FlashAttention 的调度元数据每步都不同。分段模式把 attention 和 KV 写入留在图外：FlashAttention 后端的 `forward` 里有一段注释提醒，分段捕获时这个方法在 eager 模式下执行，要尽量少做 PyTorch 操作；`unified_kv_cache_update` 被一并留在图外，配置里的注释说这么做「对性能似乎没有影响」；
- FA3 后端声明的支持级别是 `AttentionCGSupport.ALWAYS`（混合 batch 也能录整图），FA2 只到 `UNIFORM_BATCH`。默认模式仍对混合 batch 用分段捕获，配置的文档说 `FULL` 模式「被很多后端不支持」，`FULL_AND_PIECEWISE` 对大多数模型性能最好。

一个算子要能进图，要满足下面四条，每条都在前几章的源码里出现过：

1. **地址固定**：输入输出用预分配的缓冲区，即本章第 1 节的契约。`slot_mapping`、FlashAttention 的 `scheduler_metadata` 都是按最大大小预分配、每步原地改写的缓冲区；
2. **补齐的行不产生副作用**：`slot_mapping` 的补齐行是 -1，`reshape_and_cache_flash` 见到 -1 直接返回，不会把补齐行的垃圾写进别人的 KV；
3. **不做主机同步，不在图里做 CPU 到 GPU 的拷贝**：FlashAttention 元数据里一个滑动窗口 attention 用的张量（`rswa_window_tensor`），注释写明要在 `build()` 里预分配，「这样捕获期间 `forward()` 里不需要 CPU 到 CUDA 的拷贝」；
4. **集合通信用预注册的缓冲区**：custom all-reduce 在捕获时走 `registered=True` 的分支，直接用输入张量的地址，捕获结束后由 `register_graph_buffers` 把这些地址跨进程注册；不在图里时，它先把输入拷进预先注册的 IPC 缓冲区。

### 6. 五类契约汇总

| 契约 | 为了什么 | 源码证据 | 违反时的后果 |
|---|---|---|---|
| 输出预分配，作为可变参数传入 | 调用者决定输出放在哪；地址在 CUDA Graph 重放时不变 | `silu_and_mul(Tensor! result, Tensor input) -> ()`<br/>`unified_attention_with_output` 的 `mutates_args`<br/>`eager_break_during_capture` 的文档 | 返回新张量的算子在图里地址漂移，下游图段读到旧地址 |
| 跨步的持久状态 | 不为历史 token 重算 K、V | `reshape_and_cache_flash` 的 `Tensor! key_cache`<br/>`unified_kv_cache_update` 的空张量依赖 | 布局理解不一致或不跳过 -1，写坏别的请求的 KV，输出悄悄出错 |
| 低比特权重格式 | 带宽受限的 decode 少读字节 | `kernels/linear/` 下六个家族<br/>`choose_mp_linear_kernel` 的候选表<br/>`process_weights_after_loading` 重排权重 | 选错实现时加载阶段报错；换实现要重新重排权重 |
| 采样 | 生成的最后一步，在训练里没有对应 | `flashinfer_sample` 的「统计上等价」<br/>`Sampler.sample` 的回退条件 | 指定了 seed 的请求若走不保证逐位相同的实现，结果不可复现 |
| 可被 CUDA Graph 捕获 | 省掉 decode 每步几百次 kernel 启动的 CPU 开销 | 51 个捕获大小<br/>`slot_mapping` 补 -1<br/>`AttentionCGSupport`<br/>custom all-reduce 的 `registered=True` | 捕获失败，或重放时用了捕获那一刻的地址和参数 |

Table: 推理特有的五类契约

**这五类契约都不在算子的数学语义里**：同一个 SiLU 乘法、同一个 attention 公式，训练框架里的实现不需要满足其中任何一条。它们来自推理的三个特点：权重只读、状态跨步保留、每步很小而步数很多。训练侧多出来的是另一组契约（反向、保存激活、优化器状态），见[《训练侧算子》](/training-side-operators.html)；两组放在一起对照，见[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)。

## 七、本文小结

1. **一步推理的算子来自五处**：cuBLAS（投影与 `lm_head`）、Inductor 现场生成的 Triton kernel（开编译时的归一化、激活、RoPE）、vLLM 自己的 CUDA / Triton kernel（KV 写入、`slot_mapping`、不开编译时的归一化与激活、custom all-reduce、一部分采样）、vLLM 维护的 FlashAttention 分支（H100 上的 attention）、FlashInfer（采样，以及张量并行开编译时的 all-reduce 融合）。这是默认配置下的五处；不开编译、prefill 的消息超过 custom all-reduce 的 8 MiB 上限、又用不了对称内存（多播不可用）时，all-reduce 落到 NCCL，算上就是六处。
2. **prefill 与 decode 用同一批 kernel，差在形状**：投影的 M 从 8192 变成 64，attention 的 Q 长度从 2048 变成 1，两卡 all-reduce 的消息从 64 MiB 变成 512 KiB。唯一不同的选择是 CUDA Graph：64 请求的 decode 录整张图，8192 token 的 prefill 超过最大捕获大小 512，不用图。
3. **GEMM 的算术强度 = 1 / (1/M + 1/K + 1/N)**，M 远小于 K、N 时接近 M。decode batch 64 时 `down_proj` 是 62.7 FLOP/B，远低于 H100 的拐点 295，读一遍 15.0 GB 权重至少要 4.48 ms；8192 token 的 prefill 是 2294 FLOP/B，算力受限。越过拐点需要 M 在 319 到 345 之间。
4. **attention 在 H100 上是同一次 `flash_attn_varlen_func`**：Q 首尾相接，`cu_seqlens_q` 分段，`block_table` 指向分页 KV。decode attention 的算术强度 = 4 FLOP/B，与 batch 无关，上下文长时 decode 的时间由读 KV 决定。
5. **KV 写入用 `slot_mapping`，读取用 `block_table`**：slot = 块号 × 16 + 块内偏移，补齐行写 -1，`reshape_and_cache_flash` 见 -1 就跳过。
6. **两卡张量并行的 all-reduce 有四种实现**：开编译时 FlashInfer 的 all-reduce + RMSNorm 融合 kernel（H100 两卡上限 8192 token）；不开编译时按大小依次是 custom all-reduce（小于 8 MiB）、PyTorch 对称内存（不超过 64 MiB，要求多播可用）、NCCL。
7. **推理特有的五类契约**：输出预分配（调用者管内存、地址固定）、跨步的持久状态（原地写 KV cache）、低比特权重格式（少读字节：组大小 128 的 4 bit 权重每个摊 4.125 bit，15.0 GB 变成 3.87 GB；权重格式属于 kernel）、采样（按分布定义「对」）、可被 CUDA Graph 捕获（地址固定、补齐行无副作用、不做主机同步、通信缓冲区预注册）。

## 八、自测

1. decode batch 从 64 涨到 128（单卡），`gate_up_proj`（K = 4096，N = 28672）的算术强度是多少？它还是带宽受限吗？读权重的时间怎么变？

   <details markdown="1"><summary>答案</summary>
   $$1 / (\frac{1}{128} + \frac{1}{4096} + \frac{1}{28672}) = 123.6$$ FLOP/B，仍低于拐点 295，带宽受限。权重还是读一遍，读权重的下限不变（全部投影仍是 15.0 GB、4.48 ms），计算量翻倍但仍低于读权重的时间，所以单步时间几乎不变、吞吐接近翻倍。
   </details>

2. prefill 步有 4 个请求共 8192 个 token。`lm_head` 的 GEMM 的 M 是多少？如果不挑行，要多算多少 FLOP？

   <details markdown="1"><summary>答案</summary>
   M = 4：Model Runner V2 先按 `logits_indices` 取每个请求最后一个位置的隐藏状态再算 logits。不挑行要多算 8188 行：$$2 \times 8188 \times 4096 \times 128256 = 8.60 \times 10^{12}$$ FLOP，按 989 TFLOPS 约 8.7 ms。
   </details>

3. 一个请求的 `block_table` 行是 [11, 6, 20]，block_size 为 16，本步要写位置 37 的 token。`slot_mapping` 里它的值是多少？`reshape_and_cache_flash` 会写到哪个块的第几格？

   <details markdown="1"><summary>答案</summary>
   37 // 16 = 2，取第 2 列的块号 20；37 % 16 = 5。slot = 20 × 16 + 5 = 325。kernel 里 `block_idx = 325 / 16 = 20`，`block_offset = 325 % 16 = 5`，写到块 20 的第 5 格。
   </details>

4. 两卡张量并行、`--enforce-eager`，一个 batch 正好 1024 个 token。all-reduce 的消息多大？走哪个实现？

   <details markdown="1"><summary>答案</summary>
   1024 × 4096 × 2 B = 8 MiB。`should_custom_ar` 要求 `inp_size < self.max_size`，8 MiB 不小于 8 MiB，不走 custom all-reduce；对称内存通信器可用时（H100 两卡上限 64 MiB）走对称内存，否则走 pynccl。
   </details>

5. 某个 decode 步有 50 个请求、没有 prefill。它用哪种 CUDA Graph？`slot_mapping` 有几行是 -1？

   <details markdown="1"><summary>答案</summary>
   捕获大小里大于等于 50 的最小值是 56，用大小为 56 的 FULL 图（纯 decode，每个请求 1 个 token）。第 50 到 55 行是补齐行，共 6 行写 -1，`reshape_and_cache_flash` 对它们直接返回。
   </details>

6. 有人给一个新 attention 后端写的 `forward` 不往传进来的 `output` 里写，而是返回一个新分配的张量。不开编译和开编译 + 分段 CUDA Graph 时各会出什么问题？

   <details markdown="1"><summary>答案</summary>
   `unified_attention_with_output` 注册时声明 `output` 是可变参数、返回 `None`，`Attention.forward` 返回的是自己预先 `torch.empty` 出来的 `output`。不开编译时，新张量被丢掉，`output` 里是未初始化的内存，后面的 `o_proj` 读到垃圾。开编译 + 分段捕获时，下游图段录下的是 `output` 的地址，返回新张量同样被丢掉；`eager_break_during_capture` 的文档明确要求被装饰的算子写进调用者提供的输出。
   </details>

7. 把 Llama 3 8B 换成对称 4 bit、组大小 128（每组一个 bf16 scale）的 GPTQ 权重。一层的 `qkv_proj` 在显存里占多少字节？bf16 时是多少？在 H100 上会选哪个 kernel？

   <details markdown="1"><summary>答案</summary>
   参数 4096 × 6144 = 25,165,824 个，每个 4 + 16 ÷ 128 = 4.125 bit：25,165,824 × 4.125 ÷ 8 = 12,976,128 字节，约 13.0 MB；bf16 时 × 2 字节 = 50.3 MB，约为 4 bit 的 3.9 倍。`choose_mp_linear_kernel` 先查 `CutlassW4A8LinearKernel`，它要求激活是 FP8，拒绝；再查 Machete：compute capability 9.0、`uint4b8`、组大小 128、输入维 4096 是 64 的倍数、输出维 6144 是 128 的倍数，全部满足，选中 Machete，加载后用 `machete_prepack_B` 重排权重。
   </details>

8. 一个请求的 logits 是 [3, 1, 0, −1]（4 个 token），temperature 1，top-k = 2，top-p = 0.85。哪些 token 可能被抽中，概率各是多少？

   <details markdown="1"><summary>答案</summary>
   top-k = 2 留下 token 0、1，softmax 得 $$e^3 / (e^3 + e^1) = 0.8808$$ 和 0.1192。top-p 从大到小累加，0.8808 已经 ≥ 0.85，只留 token 0。于是 token 0 的概率是 1，这一步等于贪心（PyTorch 2.2.2 CPU 上 `torch.softmax(torch.tensor([3., 1.]), -1)` 得 [0.8808, 0.1192]）。
   </details>

[^q0]: 投影 GEMM 的算术强度 = $$1 / (\frac{1}{M} + \frac{1}{K} + \frac{1}{N})$$，M 远小于 K、N 时接近 M。batch 为 64 时，`down_proj`（K = 14336，N = 4096）是 62.7 FLOP/B，五个投影都在 62 到 63 之间，远低于 H100 的拐点 295，带宽受限；8192 token 的 prefill 是 2294，算力受限。两者能用同一个调用，是因为 vLLM 在 CUDA 上对未量化线性层一律调用 `F.linear`，按形状挑 kernel 是 cuBLAS 内部的事。CUDA Graph 却要把 kernel、参数、地址和形状全部固定：纯 decode 的 batch 每个请求 1 个 token，按请求数补齐后能录整张图；含 prefill 的 batch 每个请求的 Q 长度每步不同，默认用分段捕获，KV 写入和 attention 留在图外；token 数超过最大捕获大小 512（例子里的 8192 token prefill）时不用图。详见[第三章](#三gemm-的算术强度由-m-决定)和[第六章第 5 节](#5-可被-cuda-graph-捕获)。

[^q1]: 输出预分配并作为可变参数传入（`silu_and_mul(Tensor! result, Tensor input) -> ()`），是为了让调用者决定输出放在哪，并让地址在 CUDA Graph 重放时不变；跨步的持久状态（`reshape_and_cache_flash` 原地写 `Tensor! key_cache`）是为了不重算已处理 token 的 K、V；低比特权重格式是为了在带宽受限的 decode 上少读字节，4 bit 权重把读权重的下限从 4.48 ms 降到约 1.12 ms，代价是权重被重排成选中 kernel 自己的格式；采样是生成的最后一步，训练里没有，它的「对」按分布定义，FlashInfer 的实现只保证统计上等价；可被 CUDA Graph 捕获是为了省掉 decode 每步三百多次 kernel 启动的 CPU 开销，要求地址固定、补齐行无副作用、不做主机同步、通信缓冲区预注册。详见[第六章](#六推理特有的五类契约)。

[^q2]: 投影和 `lm_head` 调用 `F.linear`，走 cuBLAS；KV 写入调用 vLLM 自己的 `reshape_and_cache_flash`；attention 调用 vLLM 维护的 FlashAttention 分支里的 `flash_attn_varlen_func`（H100 上是 FA3）；采样在条件满足时用 FlashInfer 的 top-k / top-p kernel，否则用 vLLM 的 Triton kernel。这几项开不开编译都一样。不同的是归一化、激活、RoPE：不开编译时分别是 vLLM 的 `_C.rms_norm`、`_C.fused_add_rms_norm`、`_C.silu_and_mul`、`_C.rotary_embedding`；开编译时 `CustomOp` 默认关闭、IR 算子默认用参考实现，它们被 Inductor 和前后的加残差融合成 Triton kernel。详见[第二章](#二一步推理的逐算子来源)。

[^q3]: 是同一次。H100（compute capability 9.0）上候选表的第一项是 `FLASH_ATTN`，用的是 vLLM 从 `vllm-project/flash-attention` 分支构建的 FA3；prefill 与 decode 都调用 `flash_attn_varlen_func`，区别只在元数据：`cu_seqlens_q` 给出每个请求的 Q 长度（例子里 2048 或 1），`seqused_k` 给出 KV 长度，`block_table` 给出 KV 所在的块。新 token 的 K、V 由 `reshape_and_cache_flash` 写入：每步开始时一个 Triton kernel 按 slot = `block_table[req, pos // 16]` × 16 + `pos % 16` 算出 `slot_mapping`，补齐行写 -1；CUDA kernel 再把 slot 拆成块号和块内偏移，按 KV cache 的步长写入，见 -1 就跳过。详见[第四章](#四attention-与分页-kv-cache)。

[^q4]: 消息是 `[T, 4096]` 的 bf16：decode 64 个 token 是 512 KiB，8K prefill 是 64 MiB，每层两次加嵌入层一次，一步 65 次。默认开编译时，H100 两卡上 FlashInfer 的 all-reduce + 加残差 + RMSNorm 融合上限是 64 MiB，即 8192 个 token，两步的 all-reduce 都被融进 FlashInfer 的 `allreduce_fusion` kernel。不开编译时，`CudaCommunicator.all_reduce` 依次尝试：decode 的 512 KiB 小于 custom all-reduce 的 8 MiB 上限，走 vLLM 的 custom all-reduce；prefill 的 64 MiB 走 PyTorch 对称内存（两卡上限 64 MiB，要求多播可用），不可用时走 NCCL。详见[第五章](#五张量并行的-all-reduce-按消息大小选实现)。
