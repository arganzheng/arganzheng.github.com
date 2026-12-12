---
layout: post
series: operator-engineering
title: "算子工程（03）：推理侧算子"
subtitle: "Inference-Side Operators: Per-Operator Sources of a Prefill and a Decode Step, Shapes, and Inference-Only Contracts"
tags: [Operator, Kernel, vLLM, FlashAttention, FlashInfer, CUDA, AI-Infra]
catalog: true
---

[《一个算子的构成》](/anatomy-of-an-operator.html)拆的是一个 RMSNorm。这一篇把范围放大到一步推理：vLLM v0.28.0 用 [bf16](# "tip: bfloat16，16 位浮点：8 位指数、7 位尾数，指数范围与 fp32 相同。") 服务一个 Llama 3 8B，一步 prefill 和一步 decode 各调用了哪些算子、这些算子来自哪些库，推理又给它们加了哪些前向 kernel 本身没有的要求。

全文用同一个例子：

- 模型：Llama 3 8B，32 层，bf16 权重；
- 硬件：一块 H100 SXM，bf16 稠密算力 989 TFLOPS，[HBM](# "tip: High Bandwidth Memory，高带宽显存。H100 SXM 的 HBM3 带宽为 3.35 TB/s。") 带宽 3.35 TB/s；
- 引擎：vLLM v0.28.0 的默认配置：开编译（Inductor 后端，编译模式 `VLLM_COMPILE`），[CUDA Graph](# "tip: CUDA 的一种执行方式：把一串 kernel 启动连同参数和显存地址录成一张图，之后一次提交整张图重放，省掉逐个启动的 CPU 开销。") 模式 `FULL_AND_PIECEWISE`，在线服务时一步最多 8192 个 token；
- 一步 prefill：4 个新请求，每个 prompt 2048 个 token，合计 8192 个 token；
- 一步 decode：64 个请求，每个请求本步只算 1 个新 token，各自已有 2048 个 token 的上下文。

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
| 八 | 自测 | 6 道题 |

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

一层里的矩阵乘全是线性层。vLLM 把 q、k、v 三个投影合成一个 `qkv_proj`，把 MLP 的 gate 与 up 合成一个 `gate_up_proj`，每个都是一次 [GEMM](# "tip: General Matrix Multiply，通用矩阵乘。线性层 y = xWᵀ 就是一次 GEMM。")。按 `F.linear(x, W)` 的写法，输入 `x` 是 `[M, K]`，权重 `W` 是 `[N, K]`，输出是 `[M, N]`；M 是本步的 token 数：

| 投影 | K（输入维） | N（输出维） | 权重参数量 |
|---|---:|---:|---:|
| `qkv_proj` | 4096 | 6144（4096 + 1024 + 1024） | 25.2 M |
| `o_proj` | 4096 | 4096 | 16.8 M |
| `gate_up_proj` | 4096 | 28672（14336 × 2） | 117.4 M |
| `down_proj` | 14336 | 4096 | 58.7 M |
| `lm_head`（只在最后一层之后） | 4096 | 128256 | 525.3 M |

Table: Llama 3 8B 一层的四个投影与 lm_head 的形状

32 层的投影权重加 `lm_head` 共 7.50 B 个参数，bf16 下 15.0 GB。第三章算 decode 的代价时要用这个数。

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
- 一层里的 kernel 有四种来源：cuBLAS（四个投影）、vLLM 自己的 CUDA kernel（KV 写入）、vLLM 维护的 FlashAttention 分支（attention）、Inductor 现场生成的 Triton kernel（归一化、RoPE、激活）；
- 按图里的方框数，一层至少 10 个 kernel（未用 profiler 实测），32 层就是 320 个，再加 embedding、最后一次归一化、`lm_head` 和采样。

### 3. 开编译与不开编译时各算子的 kernel

[《一个算子的构成》](/anatomy-of-an-operator.html)讲过：开编译时 `CustomOp` 默认关闭，IR 算子的优先级表只有 `native`；不开编译时 `CustomOp` 全部启用，手写 kernel 排第一。同一个模型因此有两套 kernel：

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
| 采样 | FlashInfer 的 top-k / top-p kernel，或 vLLM 的 Triton kernel | 同左，在编译图之外 | FlashInfer 或 vLLM |

Table: Llama 一层与一步首尾的算子在两种运行方式下调用的 kernel（vLLM v0.28.0，CUDA）

**说明**：

- **投影、KV 写入、attention 在两条路径上用同一个 kernel**，变的只是归一化、激活、RoPE 这些逐元素或按行的算子：不开编译时各自一个手写 CUDA kernel，开编译时被 Inductor 和前后的加残差融成少数几个 Triton kernel；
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

- KV 写入和 attention 在编译图里是两个不透明的自定义算子 `vllm::unified_kv_cache_update` 与 `vllm::unified_attention_with_output`。它们在 `splitting_ops` 里，图在这两处切开，第六章第 5 节讲原因。

### 4. logits 与采样只算每个请求的最后一个位置

prefill 步的 8192 个 token 都要过 32 层，但只有每个 prompt 的最后一个位置需要预测下一个 token。dense 模型在 v0.28.0 默认走 Model Runner V2，它在算 logits 之前先挑行：

```python title="vllm/v1/worker/gpu/model_runner.py：GPUModelRunner.sample 的开头（v0.28.0，节选）"
sample_hidden_states = hidden_states[input_batch.logits_indices]
logits = self.model.compute_logits(sample_hidden_states)
```

`logits_indices` 由一个 Triton kernel 填写：没有投机解码时，每个请求只取 `query_end - 1` 这一行。prefill 步于是只有 4 行进 `lm_head`，decode 步是 64 行。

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
| 采样 | FlashInfer 或 vLLM 的 Triton kernel | 同左 |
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

**说明**：

1. 最内层每次做一个乘、一个加，共 2 FLOP；循环跑 M × N × K = 24 次，合计 $$2MKN = 48$$ FLOP；
2. 每个矩阵至少读或写一遍：`x` 8 个元素、`W` 12 个、`y` 6 个，共 26 个，bf16 每个 2 字节，合计 52 字节；
3. 算术强度 = FLOP ÷ 字节 = 48 ÷ 52 = 0.92 FLOP/B。

### 2. 算术强度的一般形式

把上面的计数写成一般形式：

$$\text{FLOP} = 2MKN,\qquad \text{字节} = 2\,(MK + KN + MN)$$

$$\text{算术强度} = \frac{MKN}{MK + KN + MN} = \frac{1}{\dfrac{1}{M} + \dfrac{1}{K} + \dfrac{1}{N}}$$

**说明**：

1. 算术强度小于 M、K、N 中最小的那个。三个倒数里哪个最大，哪个维度就说了算；
2. 投影的 K、N 是几千到十几万，decode 的 M 是几十。M 远小于 K、N 时，$$\frac{1}{K}$$ 和 $$\frac{1}{N}$$ 可以忽略，算术强度接近 M。`down_proj` 在 M = 64 时是 $$1 / (\frac{1}{64} + \frac{1}{14336} + \frac{1}{4096}) = 62.7$$；
3. 字节数按「每个矩阵只读写一遍」算，是下限。真实 kernel 分块时会重复读一部分输入，算术强度只会更低。

算术强度与屋顶模型的完整推导在[《现代 LLM 结构（02）：前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)里讲过，这里只用它的结论：H100 的拐点是 989 TFLOPS ÷ 3.35 TB/s = 295 FLOP/B，算术强度低于 295 时，算子的速度由显存带宽决定。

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

- M ≤ 64 时，五个投影的算术强度都几乎等于 M，与 K、N 无关；
- 越过拐点要 M ≥ 319 到 345。**decode 的 M 是本步的请求数，64 个请求时算术强度约 63，只有拐点的五分之一；prefill 的 M 是本步的 token 数，8192 时在拐点的 5 倍以上**；
- 一个 batch 里 prefill 与 decode 混在一起时，M 是两者的 token 数之和。

### 4. 同一个 `F.linear`，两种瓶颈

把一步里全部投影加起来（32 层的四个投影，加上 `lm_head`）：

| | decode 步（M = 64） | prefill 步（M = 8192，`lm_head` 只算 4 行） |
|---|---:|---:|
| 读权重 | 15.0 GB，按 3.35 TB/s 至少 4.48 ms | 15.0 GB，至少 4.48 ms |
| 计算 | 0.96 TFLOP，按 989 TFLOPS 至少 0.97 ms | 114 TFLOP，至少 116 ms |
| 瓶颈 | 读权重 | 计算 |

Table: 一步里全部投影的访存与计算下限（Llama 3 8B，bf16，H100）

**说明**：

- **decode 的投影时间由读一遍权重决定**，算力只用了约五分之一。batch 从 64 涨到 128，权重还是读一遍，计算翻倍，单步时间几乎不变：这是推理服务要攒大 batch 的原因，也是第六章低比特权重格式的出发点；
- prefill 的投影是标准的算力受限问题，和训练的前向形状相近；
- 两者调用的都是 `F.linear`：vLLM 在 CUDA 上的 `dispatch_unquantized_gemm()` 直接返回 `torch.nn.functional.linear(x, weight, bias)`，**换形状不换调用**。按形状挑 tile 和 kernel 的是 cuBLAS 自己的启发式，对 vLLM 不可见。vLLM 自己写的瘦矩阵 GEMM（`kernels/linear/cute_dsl/`）只用在 MoE 的 router 等少数地方，dense 模型的投影不经过它。

## 四、attention 与分页 KV cache

> **prefill 和 decode 的 attention 在 H100 上是同一次调用吗？新 token 的 K、V 怎样写进分页的 KV cache？[^q3]**

### 1. Hopper 上的 attention 后端是 `FLASH_ATTN`

vLLM 的 attention 层构造时选一个后端。CUDA 平台按 GPU 型号给出一张候选表：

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

`get_valid_backends` 按这个顺序逐个调用后端的 `validate_configuration`（检查 head 维度、KV 的数据类型、compute capability 等），没有报出不合格原因的后端里排位最靠前的被选中。用户用 `--attention-backend` 指定了后端时，只检查那一个，不合格就报错。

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

decode 的 attention 有一个和投影不同的性质：每个请求读的是自己的 KV，batch 再大也摊不薄。一层里每个 KV head 的一个 token 占 K、V 各 128 个 bf16，共 512 字节；它被 4 个 query head 共用，每个 query head 对它做一次点积和一次加权求和，各 256 FLOP，合计 2048 FLOP。**decode attention 的算术强度 = 2048 ÷ 512 = 4 FLOP/B，与 batch 大小无关**，比 M = 64 的投影还低一个数量级。

### 3. KV 写入：`slot_mapping` 与 `reshape_and_cache_flash`

KV cache 按块分页：vLLM 默认每块 16 个 token（`CacheConfig.DEFAULT_BLOCK_SIZE = 16`），调度器给每个请求分配若干块，块号记在这个请求在 `block_table` 里的那一行。一个 token 在缓存里的位置叫 slot，slot 号 = 块号 × 16 + 块内偏移。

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

**说明**：

- decode 步读 KV 的 16.0 GiB（17.2 GB）比读权重的 15.0 GB 还多，按 3.35 TB/s 至少 5.1 ms。**上下文越长，decode 的时间越由读 KV 决定**；
- 这个代价是用显存换计算：不存 KV，每步就要把每个请求的全部历史 token 重算一遍 K、V 投影。

## 五、张量并行的 all-reduce 按消息大小选实现

> **假设把单卡换成两卡张量并行（TP=2），一步 decode 与一步 8K prefill 的 all-reduce 各走哪个实现？[^q4]**

Llama 3 8B 一块 H100 就放得下。这一章假设把它换成两卡 [TP](# "tip: Tensor Parallelism，张量并行：把一层的权重按列或按行切到多张卡上，每张卡算一部分，再用集合通信合并。")，看多出来的通信算子。

### 1. 一步里的 all-reduce 消息多大

`o_proj` 和 `down_proj` 是 `RowParallelLinear`：每张卡算出的是部分和，要 all-reduce 成完整的 `[T, 4096]`。每层两次，一步 64 次：

| | prefill 步（T = 8192） | decode 步（T = 64） |
|---|---:|---:|
| 一次 all-reduce 的消息 | 8192 × 4096 × 2 B = 64 MiB | 64 × 4096 × 2 B = 512 KiB |
| 一步的次数 | 64 | 64 |

Table: 两卡张量并行时一次 all-reduce 的消息大小（bf16）

### 2. 不开编译：`CudaCommunicator` 逐个尝试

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
- 例子里两卡、不开编译：decode 的 512 KiB 走 custom all-reduce；prefill 的 64 MiB 不小于 8 MiB，多播可用时走对称内存，否则走 [NCCL](# "tip: NVIDIA Collective Communications Library，NVIDIA 的集合通信库。")。

### 3. 开编译：all-reduce 与 RMSNorm 融成一个 FlashInfer kernel

开编译时还有一层。默认优化级别 O2 打开 `fuse_allreduce_rms`，条件是 TP > 1、CUDA、装了 FlashInfer、compute capability 为 9.0 或 10.x。这个 pass 在编译图里找「all-reduce 之后紧跟加残差和 RMSNorm」的模式，替换成 FlashInfer 的 `allreduce_fusion`（模式码 `kARResidualRMSNorm`）：通信、加残差、归一化在一个 kernel 里做完。Llama 的每一次 all-reduce 后面都正好是下一个 RMSNorm，全部符合这个模式。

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
- 契约的内容有三条：只写 `slot_mapping` 指定的位置，-1 跳过；按后端 `get_kv_cache_shape` 与步长顺序定义的布局写，读写两端理解一致；KV 用 FP8 存储时，按 `k_scale`、`v_scale` 量化；
- 为了什么：decode 步只为 64 个新 token 算 K、V 投影，而不是为 64 × 2049 个；代价是每个 token 128 KiB 常驻显存（第四章第 4 节）。

### 3. 低比特权重格式

第三章算过，decode 的投影时间由读权重决定。权重从 bf16 换成 4 bit，要读的字节变成四分之一：15.0 GB 变成约 3.75 GB（不计 scale），读权重的下限从 4.48 ms 降到约 1.12 ms。代价是 kernel 要在乘之前把权重解量化，精度上的影响见[《高效推理与压缩（03）：训练后量化：误差模型、GPTQ、AWQ 与旋转》](/post-training-quantization-gptq-awq-and-rotation.html)。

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

- `choose_mp_linear_kernel` 按顺序检查每个候选：被 `VLLM_DISABLED_KERNELS` 禁掉的跳过，`get_min_capability()` 高于当前 GPU 的跳过，`can_implement(config)` 返回假的跳过，第一个通过的胜出。比如 `CutlassW4A8LinearKernel` 要求激活是 `float8_e4m3fn`，bf16 激活的层会被它拒绝，接着检查只在 compute capability 9.0 上可用的 Machete；
- 选中之后，`process_weights_after_loading` 把权重重排成这个 kernel 自己的布局，比如 Marlin 调用 `gptq_marlin_repack`。**显存里的权重格式属于选中的 kernel**，不是 checkpoint 的格式，换 kernel 就要在加载时重新重排；
- 这是推理侧独有的：训练要对权重求梯度、更新权重，权重必须保持在可以直接运算的格式里；推理的权重只读，可以为某一个 kernel 重排到最适合它读取的样子。

### 4. 采样

采样是生成的最后一步，训练里没有对应的算子。Model Runner V2 的 `Sampler.sample` 在两个实现之间选：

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
- 走 FlashInfer 时，同时给了 top-k 和 top-p 就调用 `flashinfer.sampling.top_k_top_p_sampling_from_logits`；否则调用 vLLM 自己在 `gumbel.py` 里写的 [Triton kernel](#gumbel)，用 Gumbel 噪声加 argmax 抽样；
- 契约和前向算子不同。`flashinfer_sample` 的文档写着：它和 PyTorch 原生的 `random_sample`「在统计上等价」，用拒绝采样避免对整张 logits 排序，**但不保证逐个 token 输出相同**。前向算子的「对」用容忍度定义，采样算子的「对」用分布定义；需要可复现的请求（显式 seed）就不走 FlashInfer。

采样参数的语义（temperature、top-k、top-p、惩罚项）在[《大模型推理系统揭秘（10）：输出在变：采样参数与结构化输出》](/output-changes-sampling-and-structured-output.html)里讲过，这里只看它对算子的要求。

### 5. 可被 CUDA Graph 捕获

decode 一步有三百多次 kernel 启动（一层约 10 个，32 层），GPU 上每个 kernel 只算 64 行，CPU 逐个启动的开销就成了一个不能忽略的部分。CUDA Graph 把一步里的 kernel 启动、参数和显存地址录下来，之后一次提交整张图重放。代价是**图里的一切都固定了**：kernel、启动参数、每个张量的地址、每个张量的形状。

vLLM 默认在启动时按 51 个 token 数捕获：1、2、4，8 到 248 每隔 8 一个，256 到 512 每隔 16 一个（最大值是 `min(max_num_seqs × 2, 512)` 再和 `max_num_batched_tokens` 取小）。一步的 token 数向上补齐到最近的捕获大小；`FULL_AND_PIECEWISE` 模式下按 batch 的样子选图：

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
7. **推理特有的五类契约**：输出预分配（调用者管内存、地址固定）、跨步的持久状态（原地写 KV cache）、低比特权重格式（少读字节，权重格式属于 kernel）、采样（按分布定义「对」）、可被 CUDA Graph 捕获（地址固定、补齐行无副作用、不做主机同步、通信缓冲区预注册）。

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

[^q0]: 投影 GEMM 的算术强度 = $$1 / (\frac{1}{M} + \frac{1}{K} + \frac{1}{N})$$，M 远小于 K、N 时接近 M。batch 为 64 时，`down_proj`（K = 14336，N = 4096）是 62.7 FLOP/B，五个投影都在 62 到 63 之间，远低于 H100 的拐点 295，带宽受限；8192 token 的 prefill 是 2294，算力受限。两者能用同一个调用，是因为 vLLM 在 CUDA 上对未量化线性层一律调用 `F.linear`，按形状挑 kernel 是 cuBLAS 内部的事。CUDA Graph 却要把 kernel、参数、地址和形状全部固定：纯 decode 的 batch 每个请求 1 个 token，按请求数补齐后能录整张图；含 prefill 的 batch 每个请求的 Q 长度每步不同，默认用分段捕获，KV 写入和 attention 留在图外；token 数超过最大捕获大小 512（例子里的 8192 token prefill）时不用图。详见[第三章](#三gemm-的算术强度由-m-决定)和[第六章第 5 节](#5-可被-cuda-graph-捕获)。

[^q1]: 输出预分配并作为可变参数传入（`silu_and_mul(Tensor! result, Tensor input) -> ()`），是为了让调用者决定输出放在哪，并让地址在 CUDA Graph 重放时不变；跨步的持久状态（`reshape_and_cache_flash` 原地写 `Tensor! key_cache`）是为了不重算已处理 token 的 K、V；低比特权重格式是为了在带宽受限的 decode 上少读字节，4 bit 权重把读权重的下限从 4.48 ms 降到约 1.12 ms，代价是权重被重排成选中 kernel 自己的格式；采样是生成的最后一步，训练里没有，它的「对」按分布定义，FlashInfer 的实现只保证统计上等价；可被 CUDA Graph 捕获是为了省掉 decode 每步三百多次 kernel 启动的 CPU 开销，要求地址固定、补齐行无副作用、不做主机同步、通信缓冲区预注册。详见[第六章](#六推理特有的五类契约)。

[^q2]: 投影和 `lm_head` 调用 `F.linear`，走 cuBLAS；KV 写入调用 vLLM 自己的 `reshape_and_cache_flash`；attention 调用 vLLM 维护的 FlashAttention 分支里的 `flash_attn_varlen_func`（H100 上是 FA3）；采样在条件满足时用 FlashInfer 的 top-k / top-p kernel，否则用 vLLM 的 Triton kernel。这几项开不开编译都一样。不同的是归一化、激活、RoPE：不开编译时分别是 vLLM 的 `_C.rms_norm`、`_C.fused_add_rms_norm`、`_C.silu_and_mul`、`_C.rotary_embedding`；开编译时 `CustomOp` 默认关闭、IR 算子默认用参考实现，它们被 Inductor 和前后的加残差融合成 Triton kernel。详见[第二章](#二一步推理的逐算子来源)。

[^q3]: 是同一次。H100（compute capability 9.0）上候选表的第一项是 `FLASH_ATTN`，用的是 vLLM 从 `vllm-project/flash-attention` 分支构建的 FA3；prefill 与 decode 都调用 `flash_attn_varlen_func`，区别只在元数据：`cu_seqlens_q` 给出每个请求的 Q 长度（例子里 2048 或 1），`seqused_k` 给出 KV 长度，`block_table` 给出 KV 所在的块。新 token 的 K、V 由 `reshape_and_cache_flash` 写入：每步开始时一个 Triton kernel 按 slot = `block_table[req, pos // 16]` × 16 + `pos % 16` 算出 `slot_mapping`，补齐行写 -1；CUDA kernel 再把 slot 拆成块号和块内偏移，按 KV cache 的步长写入，见 -1 就跳过。详见[第四章](#四attention-与分页-kv-cache)。

[^q4]: 消息是 `[T, 4096]` 的 bf16：decode 64 个 token 是 512 KiB，8K prefill 是 64 MiB，每层两次、一步 64 次。默认开编译时，H100 两卡上 FlashInfer 的 all-reduce + 加残差 + RMSNorm 融合上限是 64 MiB，即 8192 个 token，两步的 all-reduce 都被融进 FlashInfer 的 `allreduce_fusion` kernel。不开编译时，`CudaCommunicator.all_reduce` 依次尝试：decode 的 512 KiB 小于 custom all-reduce 的 8 MiB 上限，走 vLLM 的 custom all-reduce；prefill 的 64 MiB 走 PyTorch 对称内存（两卡上限 64 MiB，要求多播可用），不可用时走 NCCL。详见[第五章](#五张量并行的-all-reduce-按消息大小选实现)。
