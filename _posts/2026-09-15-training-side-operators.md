---
layout: post
series: operator-engineering
title: "算子工程（02）：训练侧算子"
subtitle: "Training-Side Operators: Backward Rules, Saved Activations, Recomputation, Fused Optimizers and FP8 State"
tags: [Operator, Kernel, PyTorch, Megatron-LM, torchtitan, Training, AI-Infra]
catalog: true
---

> **更新 @2026-12-19**：本文钉的版本不变（PyTorch v2.14.0、torchtitan v0.3.0、Megatron-LM core_v0.18.0、TE v2.18）。反向、保存的张量、重计算、融合优化器与 FP8 状态各自怎样实现，已写在[《算子开发》](/operator-development-from-kernel-to-engine.html)系列里，本文相应各章给出链接；两处数字不一致时以那边为准。

[《推理侧算子》](/inference-side-operators.html)列出了推理算子比一个前向 kernel 多出的几类契约。这一篇换到训练：同样从一层 decoder 出发，看训练算子还要多管哪些东西，以及 PyTorch 原生（torchtitan v0.3.0）与 Megatron-LM core_v0.18.0 加 [TE](# "tip: Transformer Engine，NVIDIA 的 Transformer 训练算子库：融合的归一化与线性层、attention、FP8 训练配方。")（Transformer Engine）v2.18 两种做法，把这些东西放在了哪一层。每一类要求怎样实现（怎样写反向、怎样写一个融合优化器），在《算子开发》的[《带反向的算子》](/operators-with-backward.html)与[《训练特有的算子——融合优化器与有状态的 FP8》](/training-only-operators-fused-optimizers-and-stateful-fp8.html)里；本文看一步训练的全貌：有哪些算子、各从哪来、作为一个整体多了哪几类要求、每一类占多大的量。

例子贯穿全篇：Llama 3 8B 的一层、一个 micro-batch。torchtitan 的 `llama3_8b` 配置和 Megatron-LM 自带的 `examples/llama/train_llama3_8b_h100_fp8.sh` 都是 micro-batch 1、序列长 8192，所以一层一次处理 8192 个 token。模型的隐藏维度 4096，[FFN](# "tip: feed-forward network，前馈网络：每层 attention 之后的那段 MLP。")中间维度 14336，共 32 层。torchtitan 里这一层的 FFN 是一行：

```python title="torchtitan/models/common/feed_forward.py：FeedForward.forward（v0.3.0）"
def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.w2(F.silu(self.w1(x)) * self.w3(x))
```

`F.silu(self.w1(x)) * self.w3(x)` 就是 [SwiGLU](# "tip: Swish-Gated Linear Unit：silu(x·W1) 逐元素乘 x·W3，Llama 一族 FFN 的激活。")。推理时这一行只要算出结果。训练时它还要做到四件事：反向时能算出 `x`、`w1`、`w2`、`w3` 的梯度；为此把前向的一部分中间结果留到反向；显存不够时能把这一段重算一遍、得到同样的结果；梯度交给优化器后，更新参数和优化器自己的状态。打开 [FP8](# "tip: 8-bit floating point，8 位浮点。E4M3（4 位指数、3 位尾数，最大 448）与 E5M2（最大 57344）两种格式。") 训练还多一件：每个线性层带着一份跨迭代的缩放状态。本文的核心问题是：

> **Llama 3 8B、seq 8192、bf16 训练时，SwiGLU 一层为反向保存多少字节？换成 FP8 保存省多少，代价是什么？[^q0] PyTorch 原生与 Megatron-LM + TE 两种做法，各把算子放在哪一层？[^q1]**

> **训练算子比前向 kernel 多出来的，都是状态：反向要用的前向张量、重算要用的随机数状态活到本步反向，优化器的矩和 FP8 的 scale 跨迭代、随 checkpoint 跨任务。设计一个训练算子，大半是在决定这些状态以什么格式、存在哪里、由谁负责。**

## 一、总览

本文按**训练算子多管的状态，从活得短到活得长**来组织。第二章先把一步训练的算子来源列全，作为后面各章的地图；第三到第五章讲一步之内的状态：每个前向配的反向、反向需要前向留下的张量、留不下时重算所需的随机数状态；第六、七章讲跨迭代的状态：优化器的矩，以及 FP8 训练里的 scale 与 amax 历史。第三到第七章每章只回答三件事：这一类要求是什么，在 Llama 3 8B 上占多大的量，两种做法把它放在哪一层；实现细节由各章末尾的链接指向《算子开发》系列。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从算子来源到一步之内、跨迭代的状态
flowchart TB
    C2["<b>一步训练的算子来源（第二章）</b><br/>• 前向、反向、优化器三段与梯度累加<br/>• torchtitan：ATen、FlexAttention、fused AdamW<br/>• Megatron-LM：TE、自己的融合算子、三级回退的优化器"]
    subgraph GS["一步之内的状态（第三到五章）"]
        direction TB
        C3["<b>反向的契约（第三章）</b><br/>• 每个前向配一个反向和一份保存声明<br/>• ATen 算子：derivatives.yaml 里的求导规则<br/>• 自定义算子：torch.autograd.Function 手写反向"]
        C4["<b>为反向保存的张量（第四章）</b><br/>• SwiGLU 一层 448 MiB，32 层峰值 14 GiB<br/>• 三种省法的账：FP8 保存、卸载到 CPU、重算<br/>• 两个算例：显存差 5 GiB、差 12 GiB"]
        C5["<b>重计算与随机数状态（第五章）</b><br/>• 按算子切与按模块切，三档的账<br/>• 被重算的一段要能重放：RNG 状态、FP8 scale 的暂存"]
        C3 -- "反向要用前向的张量" --> C4
        C4 -- "存不下就重算" --> C5
    end
    subgraph GI["跨迭代的状态（第六、七章）"]
        direction TB
        C6["<b>融合优化器（第六章）</b><br/>• fused 每参数读写 28 字节，foreach 80 字节<br/>• 参数与两个矩用 float32 存<br/>• TE → Apex → PyTorch 三级回退"]
        C7["<b>FP8 的跨迭代状态（第七章）</b><br/>• scale 与 amax 历史，每层约 80 KiB<br/>• 要进 checkpoint、重算时要换回"]
        C6 -- "跨迭代的状态还有一种" --> C7
    end
    C2 -- "每个前向都带一个反向" --> C3
    C5 -- "反向产出梯度" --> C6
    classDef map fill:#f5f5f5,stroke:#616161
    classDef step fill:#e3f2fd,stroke:#1565c0
    classDef iter fill:#fff3e0,stroke:#b45309
    class C2 map
    class C3,C4,C5 step
    class C6,C7 iter
```

**说明**：

- **一步训练的算子来源**：先讲一步训练的前向、反向、优化器三段，以及梯度累加、混合精度、FSDP 和每卡的显存账；再把 Llama 3 8B 一层在 torchtitan 与 Megatron-LM 里的模块边界画出来，逐行列出每个计算由哪个库提供，回答本文第二个核心问题（[第二章](#二一步训练的算子来源)）。
- **一步之内 ① 反向**：每个前向都配一个反向和一份「前向要留下什么」的声明：ATen 算子靠 `derivatives.yaml`，自定义算子用 `torch.autograd.Function` 手写，两种写法的分工（[第三章](#三反向每个前向都配一个反向)）。
- **一步之内 ② 为反向保存的张量**：保存的张量有多大、在一步里怎样涨落，换成 FP8 格式、卸载到 CPU、重算三种省法各省多少、多花多少，再用显存差 5 GiB 和差 12 GiB 两个算例走一遍选择（[第四章](#四为反向保存的张量大小格式与位置)）。
- **一步之内 ③ 重计算**：存不下就重算，按存 / 重算的账选粒度，重算时靠 RNG tracker 和暂存的 FP8 scale 让第二遍和第一遍一致（[第五章](#五重计算被重算的一段要能重放)）。
- **跨迭代 ① 融合优化器**：三种 AdamW 实现的访存与 kernel 数、参数为什么用 float32 存，Megatron 怎样在 TE、Apex、PyTorch 三个库之间回退（[第六章](#六融合优化器与三级回退)）。
- **跨迭代 ② FP8 的状态**：TE 的 scale 与 amax 历史有多大、给训练算子加了哪三条推理侧没有的约束（[第七章](#七fp8-训练有状态的算子契约)）。

这几样状态在 Llama 3 8B 一层里各是什么、活多久：

| 多出来的东西 | Llama 3 8B 一层里的例子 | 活多久 | 本文 |
|---|---|---|---|
| 反向算子与求导规则 | `_fused_rms_norm_backward`<br/>Megatron 的 `swiglu_back` | 写在代码里，跨版本 | 第三章 |
| 为反向保存的张量 | RMSNorm 的输入与 `rstd`<br/>SwiGLU 的输入 | 本步前向到本步反向 | 第四章 |
| 随机数状态 | CUDA 的 RNG 状态<br/>RNG tracker 里的三个命名状态 | 本步前向到本步重算 | 第五章 |
| 优化器状态 | AdamW 的 `exp_avg`、`exp_avg_sq` | 整个训练，随 checkpoint 跨任务 | 第六章 |
| FP8 缩放状态 | 每个 TE 线性层的 `scale`、`amax_history` | 跨迭代，随 checkpoint 跨任务 | 第七章 |

Table: 训练算子比一个前向 kernel 多出的状态

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一步训练的算子来源 | 一步训练：前向、反向、优化器<br/>一层 decoder 的模块边界<br/>逐行对照两种做法<br/>两种分层 |
| 三 | 反向 | 反向要用前向的输入<br/>两种写法：ATen 的求导规则与 `torch.autograd.Function`<br/>两种写法的分工 |
| 四 | 为反向保存的张量 | 三种 SwiGLU 写法各存多少<br/>32 层叠起来的峰值<br/>三种省法的账<br/>两个算例：显存差 5 GiB 与差 12 GiB |
| 五 | 重计算 | 两种重计算的粒度<br/>三档的账<br/>能重放：随机数状态与 FP8 scale 的暂存 |
| 六 | 融合优化器 | 三种实现的访存与 kernel 数<br/>float32 主权重与梯度累加的精度<br/>Megatron 的三级回退<br/>DTensor 对算子的要求 |
| 七 | FP8 的跨迭代状态 | delayed scaling 的状态有多大<br/>推理侧没有的三条约束 |
| 八 | 本文小结 |  |
| 九 | 自测 | 8 道题 |

Table: 本文的章节安排

## 二、一步训练的算子来源

### 1. 一步训练：前向、反向、优化器

推理只跑前向。训练的一步（一次参数更新）分三段：

1. **前向**：把一个 micro-batch 的 token 送过 32 层，算出损失（一个标量）。每调用一个要求梯度的算子，PyTorch 的自动求导系统 autograd 就在一张图里记一个节点，并把这个算子的反向要用的张量存进节点，叫**保存的激活**（saved activations）；
2. **反向**：`loss.backward()` 从损失出发沿这张图倒着走，每个节点按链式法则把输出的梯度换成输入的梯度，最后落到每个参数的 `.grad` 上。节点用完就释放它保存的张量；
3. **优化器**：`optimizer.step()` 用梯度更新参数。AdamW 还给每个参数维护两个「矩」（梯度的滑动平均与梯度平方的滑动平均），它们跨步保留。

一步里往往不止一个 micro-batch。显存只放得下一个 micro-batch 的激活，而训练要的批大小更大，就把前两段重复多次，梯度在 `.grad` 里**累加**，最后只做一次优化器更新，叫**梯度累加**。torchtitan 的 `train_step` 就是这个结构：

```python title="torchtitan/trainer.py：Trainer.train_step（v0.3.0，节选）"
def train_step(self, data_iterator):
    self.optimizers.zero_grad(...)
    ...
    # !ref ga
    for microbatches in microbatch_groups:      # gradient_accumulation_steps 组
        ...
        loss = self.forward_backward_step(...)  # 前向 + 反向，梯度累加进 .grad
        ...
    with sl.log_trace_span("optim"):
        grad_norm = dist_utils.clip_grad_norm_(...)
        # !ref step
        self.optimizers.step()
        self.lr_schedulers.step()
```

节选省略了取数据、统计有效 token 数和记日志的代码；两条行尾注释是这里加的。

**说明**：

- [循环的次数](#ga)是 `gradient_accumulation_steps = global_batch_size // (local_batch_size × 数据并行度)`。`llama3_8b` 配置 `local_batch_size=1`，`global_batch_size` 默认 −1（取 `local_batch_size × 数据并行度`），所以只循环一次；Megatron-LM 的示例脚本 8 卡、`--micro-batch-size 1 --global-batch-size 128`，每卡每步累加 128 / (1 × 8) = 16 个 micro-batch；
- [优化器](#step)每步只调用一次，与累加多少个 micro-batch 无关。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一步训练的三段与各段产生、释放的状态（Megatron 示例：每卡 16 个 micro-batch）
flowchart TB
    F["<b>前向（每个 micro-batch 一次）</b><br/>• 32 层依次算出 8192 个 token 的损失<br/>• autograd 每层记节点、存激活"]
    B["<b>反向（每个 micro-batch 一次）</b><br/>• 从第 32 层倒回第 1 层<br/>• 每层用完就释放它的激活<br/>• 参数梯度累加进梯度缓冲区"]
    O["<b>优化器（每步一次）</b><br/>• 读梯度，更新参数与两个矩<br/>• 清零梯度，进入下一步"]
    F -- "得到损失" --> B
    B -- "还有下一个 micro-batch" --> F
    B -- "16 个都算完" --> O
    O -- "下一步" --> F
```

**说明**：

- 激活只活在一个 micro-batch 的前向到反向之间：第 1 个 micro-batch 的反向做完，它的激活就全部释放了，所以累加 16 个 micro-batch 不会让激活多 16 倍。梯度缓冲区和优化器状态则一直在；
- 本文的状态按这张图分两类：激活、重算用的随机数状态活在「前向 → 反向」这一圈里（第三到五章）；矩、FP8 的 scale 跨过「优化器 → 下一步」那条边（第六、七章）。

训练里还有两个推理侧不常见的设定，后面几章都会用到：

- **混合精度**：矩阵乘和激活用 bf16 算，参数、梯度、优化器的矩用 float32 存。torchtitan 的 `training.dtype` 默认 `"float32"`（参数以 float32 存），`mixed_precision_param` 默认 `"bfloat16"`（FSDP 在算之前把参数转成 bf16），`mixed_precision_reduce` 默认 `"float32"`（梯度在跨卡归约时用 float32）。为什么参数不能直接用 bf16 存，第六章用一个数值例子说明；
- **分片的数据并行**（[FSDP](# "tip: Fully Sharded Data Parallel：每张卡只存参数、梯度、优化器状态的 1/N，算某一层之前用 all-gather 临时拼出完整参数，反向后用 reduce-scatter 把梯度归约并切回各卡。")）：8 张卡各算自己的 micro-batch，参数、梯度、两个矩都切成 8 份，每卡一份。torchtitan 用 PyTorch 的 FSDP2，Megatron-LM 的示例脚本用它的分布式优化器（`--use-distributed-optimizer`）。

按这两个设定，torchtitan 8 卡训练 Llama 3 8B 时每张卡上大头的几样（激活一项按第五章的表估算，没有实测）：

| 内容 | 每个参数 | 每卡 | 活多久 |
|---|---:|---:|---|
| 参数分片（float32） | 4 字节 | 约 4.0 GB | 整个训练 |
| 梯度分片（float32） | 4 字节 | 约 4.0 GB | 反向写入，优化器读完清零 |
| 两个矩（float32） | 8 字节 | 约 8.0 GB | 整个训练，随 checkpoint 跨任务 |
| 保存的激活（`SelectiveAC`，每层约 512 MiB） |  | 约 16 GiB | 一个 micro-batch 的前向到反向 |

Table: torchtitan 8 卡训练 Llama 3 8B 时每卡的主要显存（每卡约 10.04 亿个参数，seq 8192）

**说明**：

- 前三行加起来每个参数 16 字节，每卡约 16.1 GB，与序列长度、micro-batch 大小无关；激活一行随 token 数线性变化，序列从 8192 加到 16384 就翻倍。**显存不够时，能动的主要是激活**，这就是第四、五章讲的存、换格式、卸载、重算；
- 激活不开重计算时要大得多：只 SwiGLU 一段每层就存 672 MiB（第四章），32 层 21 GiB。

### 2. 一层 decoder 的模块边界

同一层 Llama，两种做法切成的模块不一样。Megatron-LM 用 TE 时，层的规格由 `get_gpt_layer_with_transformer_engine_submodules` 给出：

```python title="megatron/core/models/gpt/gpt_layer_specs.py：dense 层用 TE 时的子模块（core_v0.18.0，节选）"
return TransformerLayerSubmodules(
    self_attention=ModuleSpec(
        module=SelfAttention,
        params={"attn_mask_type": AttnMaskType.causal},
        submodules=SelfAttentionSubmodules(
            # !ref ln-qkv
            linear_qkv=backend.column_parallel_layer_norm_linear(),
            core_attention=backend.core_attention(),
            linear_proj=backend.row_parallel_linear(),
            ...
        ),
    ),
    self_attn_bda=get_bias_dropout_add,
    # !ref pre-mlp
    pre_mlp_layernorm=backend.layer_norm(has_residual=True) if num_experts else IdentityOp,
    mlp=mlp,
    mlp_bda=get_bias_dropout_add,
)
```

节选省略了 MLA 分支、q/k 归一化的两个字段和 `sharded_state_dict_keys_map`。

**说明**：

- [`linear_qkv`](#ln-qkv) 是 `TELayerNormColumnParallelLinear`：attention 之前的 RMSNorm 和 QKV 投影在同一个 TE 模块里，层规格里已经没有单独的 `input_layernorm`；
- dense 模型的 [`pre_mlp_layernorm`](#pre-mlp) 是 `IdentityOp`，什么也不做：FFN 之前的 RMSNorm 同样并进了 `linear_fc1`（`get_mlp_module_spec_for_backend` 在 TE 后端下给 `linear_fc1` 选的也是 `TELayerNormColumnParallelLinear`）。

torchtitan 的一层是普通的 `nn.Module` 组合，每个模块对应一个 PyTorch 原生算子。两边放在一起：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Llama 3 8B 一层在两种做法里的模块边界（8192 个 token，省略 batch 维）
flowchart LR
    subgraph TT["torchtitan v0.3.0"]
        direction TB
        T1["<b>attention_norm</b><br/>• nn.RMSNorm → _fused_rms_norm"]
        T2["<b>wqkv</b><br/>• nn.Linear → cuBLAS"]
        T3["<b>FlexAttention</b><br/>• torch.compile 生成 Triton kernel"]
        T4["<b>wo</b><br/>• nn.Linear → cuBLAS"]
        T5["<b>ffn_norm</b><br/>• nn.RMSNorm → _fused_rms_norm"]
        T6["<b>w1、w3</b><br/>• 两个 nn.Linear → cuBLAS"]
        T7["<b>F.silu(·) * ·</b><br/>• 两个 ATen 逐元素 kernel"]
        T8["<b>w2</b><br/>• nn.Linear → cuBLAS"]
        T1 -- "[8192, 4096]" --> T2
        T2 -- "Q、K、V" --> T3
        T3 -- "[8192, 4096]" --> T4
        T4 -- "加残差" --> T5
        T5 -- "[8192, 4096]" --> T6
        T6 -- "两个 [8192, 14336]" --> T7
        T7 -- "[8192, 14336]" --> T8
    end
    subgraph MG["Megatron-LM core_v0.18.0 + TE v2.18"]
        direction TB
        M1["<b>linear_qkv</b><br/>• TELayerNormColumnParallelLinear<br/>• RMSNorm 与 QKV 投影在一个模块里"]
        M3["<b>core_attention</b><br/>• TEDotProductAttention<br/>• FlashAttention、cuDNN、非融合三选一"]
        M4["<b>linear_proj</b><br/>• TERowParallelLinear"]
        M6["<b>linear_fc1</b><br/>• TELayerNormColumnParallelLinear<br/>• RMSNorm 与 gate、up 投影在一个模块里"]
        M7["<b>SwiGLUFunction</b><br/>• Megatron 的 autograd.Function<br/>• 前向、反向各由 torch.compile 融合"]
        M8["<b>linear_fc2</b><br/>• TERowParallelLinear"]
        M1 -- "Q、K、V" --> M3
        M3 -- "[8192, 4096]" --> M4
        M4 -- "加残差" --> M6
        M6 -- "一个 [8192, 28672]" --> M7
        M7 -- "[8192, 14336]" --> M8
    end
    TT ~~~ MG
```

**说明**：

- torchtitan 一层在图里是 8 步，Megatron-LM 是 6 步：**两处 RMSNorm 都并进了后面的线性层**，归一化的输出不必先写回显存再读出来给 GEMM；
- FFN 的 gate、up 两个投影，torchtitan 是 `w1`、`w3` 两个 `nn.Linear`，输出两个 [8192, 14336] 张量；Megatron-LM 是一个 `linear_fc1`，输出一个 [8192, 28672] 张量，前一半是 gate、后一半是 up。第四章算保存的字节数时，这个差别会直接体现出来；
- SwiGLU 的逐元素部分，torchtitan 是两个 ATen 算子（`silu` 和 `mul`），各有各的求导规则；Megatron-LM 是一个自定义的 `torch.autograd.Function`，前向和反向都是自己写的。第三章讲这两种写法。

### 3. 逐行对照两种做法

下面这张表逐行核对过两边的源码。最后一列用[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)一篇的四层说法：厂商基础库（cuBLAS、cuDNN、NCCL）、独立领域库（TE、FlashAttention）、框架与编译器（ATen、Inductor、PyTorch 的优化器）、引擎专属（框架自己维护的融合算子）。

| 计算 | torchtitan v0.3.0（`llama3_8b`） | Megatron-LM core_v0.18.0 + TE v2.18 | Megatron 侧所在的层 |
|---|---|---|---|
| 归一化 | `nn.RMSNorm` → `F.rms_norm` → CUDA 上的 `_fused_rms_norm`，前向多返回一个 `rstd` 给反向用 | 与后面的线性层融在 `TELayerNormColumnParallelLinear` 里 | 独立领域库 |
| 投影 | `nn.Linear` → cuBLAS | TE 的线性层，GEMM 走 cuBLASLt | 独立领域库 → 厂商基础库 |
| attention | 默认 FlexAttention，由 `torch.compile` 生成 Triton kernel；可选 `flex_flash`（Hopper 及以后）或 `varlen`；语言模型不再支持 SDPA | `TEDotProductAttention`，在 FlashAttention、基于 cuDNN 的 FusedAttention、非融合实现之间选；`--attention-backend` 默认 `auto` | 独立领域库 |
| MLP 激活 | `F.silu(w1(x)) * w3(x)`：ATen 逐元素 kernel（默认不开编译） | 入口 `bias_swiglu_impl`；Llama 没有 bias，走 `SwiGLUFunction`，前向与手写反向各由 `torch.compile` 融合 | 引擎专属 |
| 损失 | `F.cross_entropy`（ATen），按块计算 | `--cross-entropy-loss-fusion` 打开时用自己的 `fused_vocab_parallel_cross_entropy` | 引擎专属 |
| 优化器 | `torch.optim.AdamW`，`implementation` 默认 `"fused"` | 依次尝试 TE 的 `FusedAdam`、Apex 的 `FusedAdam`、`torch.optim.AdamW` | 独立领域库，回退时到框架 |
| 通信 | FSDP2 / DTensor 经 `torch.distributed` 调 NCCL | 分布式优化器经 `torch.distributed` 调 NCCL | 厂商基础库 |

Table: 一步训练的算子来源：torchtitan 与 Megatron-LM + TE

### 4. 两种分层

两边的差别不在「谁更快」，而在**把算子交给哪一层维护**：

- torchtitan 几乎全部用框架与编译器这一层：归一化、投影、激活、损失是 ATen 算子，attention 是 PyTorch 的 FlexAttention 加 Inductor，优化器是 PyTorch 自带的 fused AdamW。它自己的仓库里没有一个 CUDA kernel，升级 PyTorch 就升级了所有算子；
- Megatron-LM 把归一化加投影、attention、优化器交给 TE 这个独立领域库，SwiGLU 与交叉熵用自己写的融合算子（`megatron/core/fusions/` 下的文件），优化器在 TE、Apex、PyTorch 三个库之间回退。它换来的是 TE 先于 PyTorch 支持的东西（归一化与 GEMM 的融合、FP8 训练配方），代价是多一个要对齐版本的库。

**两边都不缺反向、保存、重算、优化器这几样东西，区别是写在哪一层**：torchtitan 靠 PyTorch 的求导规则、`torch.utils.checkpoint` 和 PyTorch 的优化器；Megatron-LM 在关键处自己接手（自定义 `autograd.Function`、自己的 checkpoint 与 RNG tracker、优化器的回退链）。下面几章逐样看。

## 三、反向：每个前向都配一个反向

> **一个算子的反向由谁写、写在哪里，前向要为它留下什么？[^q2]**

### 1. 反向要用前向的输入

**反向**就是链式法则。SwiGLU 的逐元素部分是 $$s = \mathrm{silu}(y_1) \cdot y_2$$，其中 $$\mathrm{silu}(y_1) = y_1 \sigma(y_1)$$，$$\sigma$$ 是 sigmoid。损失对 $$s$$ 的梯度记作 $$g$$（从后面的层传回来），对两个输入的梯度是：

$$
\frac{\partial L}{\partial y_2} = g \cdot \mathrm{silu}(y_1), \qquad
\frac{\partial L}{\partial y_1} = g \cdot y_2 \cdot \sigma(y_1)\bigl(1 + y_1 (1 - \sigma(y_1))\bigr)
$$

两条公式里都有**前向的输入** $$y_1$$、$$y_2$$：反向要算，就得有人把它们留到反向。所以训练侧的每个算子在前向 kernel 之外多交两样东西：一个反向实现，和一份「前向要留下哪些张量」的声明。

### 2. 两种写法：ATen 的求导规则与 `torch.autograd.Function`

第二章的两种做法，正好对应这两样东西的两种写法：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：ATen 算子与 autograd.Function 的反向节点从哪里来、保存什么
flowchart LR
    subgraph AT["ATen 算子：_fused_rms_norm"]
        direction TB
        A1["<b>derivatives.yaml 的一条规则</b><br/>• 公式引用 input、weight、result1"]
        A2["<b>构建 PyTorch 时代码生成</b><br/>• 节点类 FusedRmsNormBackward0<br/>• 字段 input_、weight_、result1_"]
        A3["<b>前向调用时</b><br/>• Autograd 键上的内核创建节点<br/>• 三个张量存成 SavedVariable"]
        A4["<b>反向时</b><br/>• 调用 _fused_rms_norm_backward"]
        A1 -- "tools/autograd 读取" --> A2
        A2 -- "编进 libtorch" --> A3
        A3 -- "loss.backward()" --> A4
    end
    subgraph AF["自定义算子：SwiGLUFunction"]
        direction TB
        B1["<b>一个 Python 类</b><br/>• forward、backward 两个静态方法"]
        B2["<b>SwiGLUFunction.apply 时</b><br/>• 创建节点 SwiGLUFunctionBackward<br/>• 节点本身就是 ctx"]
        B3["<b>forward 里</b><br/>• save_for_backward 存 y 或它的 FP8 副本<br/>• ctx 上记 ori_input_dtype、fp8_input_store"]
        B4["<b>反向时</b><br/>• 调用 backward(ctx, grad_output)<br/>• swiglu_back 重算 sigmoid、silu"]
        B1 -- "导入模块" --> B2
        B2 -- "执行 forward" --> B3
        B3 -- "loss.backward()" --> B4
    end
    AT ~~~ AF
```

**说明**：

- **torchtitan 走左边**。PyTorch v2.14.0 的 `tools/autograd/derivatives.yaml` 有 688 条求导规则，`_fused_rms_norm` 的那一条引用了 `input`、`weight` 和前向的第二个输出 `result1`（即 `rstd`），生成的节点就保存这三个张量。例子里 `input` 是 [1, 8192, 4096] 的 bf16，64 MiB；`rstd` 是 [1, 8192, 1] 的 float32，32 KiB；`weight` 是参数本身，不额外占显存。为了这 32 KiB，前向多返回一个输出，反向不用再对 8192 行各做一次 4096 个元素的规约：**前向的输出列表是为反向设计的**，这是推理算子没有的约束；
- **Megatron-LM 的 SwiGLU 走右边**。`megatron/core/fusions/fused_bias_swiglu.py` 里的 `SwiGLUFunction` 是一个 `torch.autograd.Function`：`forward` 只存输入 `y` 这一个张量，`backward` 调用手写的 `swiglu_back`（就是上面两条公式），`sigmoid` 和 `silu` 在反向里重算。前向 `swiglu` 与反向 `swiglu_back` 各自由 `torch.compile` 融成一个 kernel；
- torchtitan 打开 `torch.compile` 时是第三种情况：[AOTAutograd](# "tip: torch.compile 里负责训练的一层：在 Dynamo 抓到的前向图上追踪出对应的反向图，合成一张联合图后再切成前向、反向两张图交给 Inductor。") 把前向和反向追踪成一张联合图，由分区器决定哪些中间结果保存、哪些在反向里重算。

### 3. 两种写法的分工

| 对比项 | ATen 算子的求导规则 | `torch.autograd.Function` |
|---|---|---|
| 反向写在哪里 | `derivatives.yaml` 的一条公式，指向一个反向算子 | Python 类的 `backward` 方法 |
| 保存什么由谁决定 | 代码生成器：公式引用了哪些变量就存哪些 | 作者：`save_for_backward` 存什么就是什么 |
| 能不能换保存格式 | 不能，存的是原张量 | 能，Megatron 可以先转 FP8 再存 |
| 维护者 | PyTorch，随 PyTorch 发版 | 框架自己，随框架发版 |
| 谁来验证反向对不对 | PyTorch 的 OpInfo 测试与 `gradcheck` | 框架自己的单元测试 |

Table: ATen 求导规则与 autograd.Function 的分工

Megatron-LM 走右边一列，换来两样东西：保存什么、以什么格式保存可以自己定；反向可以和前向一样融成一个 kernel。**代价是反向公式的正确性从 PyTorch 转到了框架自己身上**：`swiglu_back` 写错一个符号，前向照样对，损失也照样下降，只有梯度错，要靠 float64 小形状上的 `torch.autograd.gradcheck` 才查得出来。

写反向的几种方式各怎么写、什么时候选哪种，见[《带反向的算子》的「写反向的五种方式」](/operators-with-backward.html#四写反向的五种方式)（其中[「`derivatives.yaml`：PyTorch 自带算子的做法」](/operators-with-backward.html#2-derivativesyamlpytorch-自带算子的做法)和[「`torch.autograd.Function`：自己写一个节点」](/operators-with-backward.html#3-torchautogradfunction自己写一个节点)就是上面两列）；autograd 图怎样建、怎样走见[「autograd 图：前向时建、反向时走」](/operators-with-backward.html#三autograd-图前向时建反向时走)；验收见[「`gradcheck` 与 `gradgradcheck`」](/operators-with-backward.html#1-gradcheck-与-gradgradcheck)。

## 四、为反向保存的张量：大小、格式与位置

### 1. 三种 SwiGLU 写法各存多少

用例子的形状算一遍。8192 个 token，FFN 中间维度 14336，bf16 每个元素 2 字节：一个 [8192, 14336] 的张量是 8192 × 14336 × 2 字节 = 224 MiB。只算 SwiGLU 逐元素这一段（`w2` / `linear_fc2` 为自己的反向保存的输入在三种写法里都一样，不计入）：

| 写法 | 保存的张量 | 一层 | 32 层 |
|---|---|---:|---:|
| torchtitan 的 `F.silu(w1(x)) * w3(x)`，不开重计算、不开编译 | `silu` 存它的输入 `w1(x)`<br/>`mul` 存两个乘数 `silu(w1(x))` 与 `w3(x)` | 672 MiB | 21 GiB |
| Megatron 的 `SwiGLUFunction`，bf16 保存 | 输入 `y`，[8192, 28672] bf16 | 448 MiB | 14 GiB |
| Megatron 的 `SwiGLUFunction`，`fp8_input_store` | 输入 `y` 的 FP8 副本，[8192, 28672] float8_e4m3fn | 224 MiB | 7 GiB |

Table: 三种 SwiGLU 写法为反向保存的字节数（Llama 3 8B，8192 个 token）

**说明**：

1. 逐元素写法存三个 [8192, 14336] 张量。`silu(w1(x))` 是前向算出来的新张量，`mul` 的求导规则要用它，所以它也被存下；
2. `SwiGLUFunction` 只存一个 [8192, 28672] 张量，大小等于两个 [8192, 14336]，`silu` 的结果在反向里重算，省下的正是第 1 项多出的那 224 MiB；
3. 打开 `--activation-func-fp8-input-store` 后存的是 `y.to(torch.float8_e4m3fn)`，每个元素 1 字节，再减半：一层省 224 MiB，32 层省 7 GiB。转换不带 scale，绝对值超过 448 的饱和到 448，很小的值变成 0，反向用的是量化过的 `y`，梯度带上这份量化误差（前向的输出不受影响）；
4. torchtitan 的 `llama3_8b` 默认打开逐算子的选择性重计算，`silu`、`mul` 的输出都不保存，这一段的保存量又会变，见第五章。

### 2. 32 层叠起来的峰值

「一层 448 MiB」要乘上 32 层才是显存里真正叠起来的量。前向从第 1 层走到第 32 层，每层的节点都还没用过，保存的张量一层层堆上去；反向从第 32 层倒回来，每层用完就释放：

![一步训练中 SwiGLUFunction 为反向保存的字节数](/img/in-post/training-side-operators-saved-memory.svg)

**说明**：

- **峰值在前向刚结束、反向刚开始的那一刻**：bf16 保存时 32 × 448 MiB = 14 GiB，`fp8_input_store` 时 7 GiB。所以省保存量，省的是这个峰；
- 打开 `fp8_input_store` 后，反向每层先把 FP8 副本转回 bf16，那一层多出一个 448 MiB 的临时张量（图里虚线上的小尖），峰值是 7 GiB + 448 MiB，不是整 7 GiB；
- 这张图只画了 SwiGLU 一段。整层还有 attention、两个 RMSNorm、四个线性层各自保存的张量，形状都是同样的三角形，叠在一起就是第二章表里「保存的激活」那一行。

节点保存张量时不复制数据，只记下对那个张量的引用和它当时的版本号，所以保存本身几乎不花时间，只占着那块显存不放；也因为不复制，保存之后任何原地修改都会在反向取用时被版本号检查拦下。训练侧的融合算子因此通常是函数式的，输出写到新分配的张量里，和推理侧「输出预分配、原地写」的契约正相反。

### 3. 三种省法的账

**同一份保存的张量，有三种省法：换格式（FP8）、换位置（卸载到 CPU）、不存（重算）**。在 Llama 3 8B 一层上的账（时间按 H100 的峰值 989 TFLOPS、3.35 TB/s、PCIe Gen5 单向 64 GB/s 算，是下限）：

| 省法 | 一层省多少 | 一层多花多少时间 | 32 层合计 | 别的代价 |
|---|---:|---:|---:|---|
| `fp8_input_store` | 224 MiB | 两次转换，各约 0.21 ms | 省 7 GiB，多约 13 ms | 反向梯度带量化误差<br/>反向时临时多出 448 MiB |
| 卸载 SwiGLU 的输入到 CPU | 448 MiB | 前向、反向各搬一次，各约 7.3 ms | 省 14 GiB，前向多搬约 235 ms | 要和计算重叠<br/>与重计算互斥 |
| 重算整个 MLP（`recompute_modules=["mlp"]`） | 至少 672 MiB（SwiGLU 输入 448 + `linear_fc2` 输入 224） | `linear_fc1`、`linear_fc2` 两个 GEMM 再跑一遍，约 2.9 ms | 省至少 21 GiB，多约 93 ms | 被重算的一段必须能重放（第五章） |

Table: 三种省法在 Llama 3 8B 一层上的账（8192 个 token，H100 峰值估算）

**说明**：

- 作为对照，一层前向的投影 GEMM 约 3.57 TFLOP，前向加反向约 3 倍，32 层约 343 TFLOP，理想情况下约 347 ms；
- `fp8_input_store` 的梯度误差有实测：[64, 512] 的随机输入上，用 FP8 副本算出的 `swiglu_back` 梯度相对误差是 2.9%，只做 bf16 舍入是 0.17%（[《带反向的算子》的「省法二：存低精度」](/operators-with-backward.html#4-省法二存低精度)）；
- 前两种由算子在 `forward` 里配合（转类型、经 `save_for_backward` 保存好让卸载机制看得到），第三种要求算子能被重放；Megatron-LM 的 `TransformerConfig` 不允许卸载和重计算同时打开，校验时抛 `ValueError("CPU offloading does not work when activation recomputation is enabled")`。

### 4. 两个算例：显存差 5 GiB 与差 12 GiB

拿上一节的表做两次选择。两个算例都是 Megatron-LM、8 卡训练 Llama 3 8B，时间占比按上一节估的一步约 347 ms（序列长 8192）算。

**算例 1：差 5 GiB**。显存分析显示峰值比 80 GB 多了约 5 GiB。

1. `fp8_input_store` 省 7 GiB，扣掉反向时临时多出的 448 MiB 还有约 6.6 GiB，够；时间多约 13 ms，约占一步计算的 4%；
2. 卸载能省 14 GiB，但前向要搬 235 ms，而 32 层前向的 GEMM 只有约 116 ms（347 ms 的三分之一），盖不住；
3. 重算 MLP 省得最多（21 GiB 以上），但多 93 ms，约 27%。

结论：先开 `fp8_input_store`，再用一次几千步的收敛对比确认损失曲线和 bf16 保存重合；曲线分开了，改成重算。

**算例 2：差 12 GiB**。同样的配置，序列长换成 16384，激活翻倍，一步的计算也翻倍到约 693 ms。

1. 每层的 SwiGLU 输入变成 896 MiB，`fp8_input_store` 每层省 448 MiB，32 层省 14 GiB，扣掉临时多出的 896 MiB 还有约 13.1 GiB，够；时间也翻倍，约 27 ms，比例仍是 4%；
2. 算例 1 里的精度风险不变；重算 MLP 在序列加倍后省 42 GiB 以上、多约 186 ms（GEMM 量也翻倍），仍占一步的 27%；
3. 卸载要搬的量和计算量同比增长：前向搬约 470 ms，前向的 GEMM 约 231 ms，仍然盖不住。

结论：FP8 保存和重算两条路都够，选哪条取决于精度实验。

**判断顺序是：先算每种省法能省多少（够不够），再算它多花的时间占一步的比例，最后看有没有精度或互斥的约束**；不要凭「重计算慢」「FP8 不准」的印象直接选。

原地修改的版本检查怎样报错、怎样定位，见[《带反向的算子》的「保存的是前向那块内存，原地修改会被拦下」](/operators-with-backward.html#1-保存的是前向那块内存原地修改会被拦下)；FP8 保存逐个数的误差和超出范围时的版本差别见[「省法二：存低精度」](/operators-with-backward.html#4-省法二存低精度)，卸载的实现见[「省法三：卸载到 CPU」](/operators-with-backward.html#5-省法三卸载到-cpu)，几种省法放在一起的比较见[「几种省法的账」](/operators-with-backward.html#6-几种省法的账)。

## 五、重计算：被重算的一段要能重放

> **重计算让一段前向在反向时再跑一遍，凭什么第二遍和第一遍得到同样的结果？[^q3]**

**重计算**（activation checkpointing）是拿时间换显存：前向时某一段只留下它的输入，中间结果不存；反向走到这一段时，用留下的输入把这一段的前向再跑一遍，重新得到中间结果，再接着做反向。代价是多一次前向的计算；省下的是这一段所有中间结果从前向活到反向的那段显存。

### 1. 两种重计算的粒度

两种做法都支持重计算，切的粒度不同。torchtitan 的 `llama3_8b` 默认是 `SelectiveAC`，按**算子**决定存还是重算（`torchtitan/distributed/activation_checkpoint.py` 里的策略函数，交给 `torch.utils.checkpoint` 的 `create_selective_checkpoint_contexts`）：

- 一张保存表 `save_ops`：矩阵乘、各种 attention（包括 FlexAttention）、`aten.max`、`topk`，以及 reduce-scatter、all-to-all 这类通信。它们的输出贵，默认保存；
- 矩阵乘按出现顺序计数，每逢偶数个改成重算。Llama 3 8B 一层依次是 `wqkv`、`wo`、`w1`、`w3`、`w2` 五个矩阵乘，保存第 1、3、5 个（`wqkv`、`w1`、`w2`）的输出，重算 `wo` 和 `w3`；
- 不在表里的算子一律重算：RMSNorm、RoPE、`silu`、`mul` 的输出都不保存。

![torchtitan SelectiveAC 对 Llama 3 8B 一层中每个算子的决定](/img/in-post/training-side-operators-selective-ac.svg)

**说明**：

- 策略函数只在前向时被调用（PyTorch v2.14.0 的 `torch.utils.checkpoint` 在重算时按下标取回前向时记下的决定）；矩阵乘的计数器在每次进入一层的 checkpoint 时新建，所以 32 层每层都是第 1、3、5 个保存，不会因为一层 5 个（奇数）而在层与层之间错开；
- 存哪个、重算哪个，看的是「重算一次花多少」：矩阵乘和 attention 重算贵；RMSNorm、RoPE、`silu`、`mul` 是逐元素或按行规约，重算只是把输入再读一遍，便宜。每隔一个矩阵乘重算一个，是在两者之间取中；
- 按这张表推下去（未用显存分析实测），第四章表里逐元素写法的 672 MiB，在默认配置下变成了「只存 `w1(x)` 这一份 224 MiB，反向时重算 `w3` 的矩阵乘、`silu` 和 `mul`」；一层约 512 MiB（层输入加四个保存的输出，未计 attention 的 logsumexp 等小张量），32 层约 16 GiB，就是第二章显存表里激活那一行。

Megatron-LM 按**模块**切：`recompute_granularity` 为 `full` 时整层重算；为 `selective` 时只重算 `recompute_modules` 列出的子模块，默认 `["core_attn"]`，还可以选 `"mlp"`、`"layernorm"`、`"moe_act"` 等。

| 对比项 | torchtitan `SelectiveAC` | Megatron-LM `recompute_granularity="selective"` |
|---|---|---|
| 决定单位 | 单个 ATen 算子 | 子模块（`core_attn`、`mlp`……） |
| 默认重算什么 | 不在保存表里的算子，以及每第二个矩阵乘 | `core_attn` |
| 实现 | `torch.utils.checkpoint` 加 `create_selective_checkpoint_contexts` | Megatron 自己的 `CheckpointFunction`；FP8 时用 TE 的 `checkpoint` |
| 随机数状态 | `preserve_rng_state=True`：存取 CPU 与 CUDA 的 RNG 状态 | 另存 RNG tracker 里的所有命名状态 |

Table: 两种做法的重计算粒度

### 2. 三档的账

粒度怎么选，还是算账。以 torchtitan、Llama 3 8B、seq 8192 为例，三档的保存量和多出的计算（只算投影 GEMM，一层前向 3.57 TFLOP）：

| 档位 | 一层保存 | 32 层 | 反向前多算的投影 GEMM（一层） |
|---|---:|---:|---:|
| 不重算 | 远多于 512 MiB（只 SwiGLU 一段就 672 MiB） | 21 GiB 以上 | 0 |
| `SelectiveAC`（默认） | 约 512 MiB | 约 16 GiB | `wo` 0.27 + `w3` 0.96 = 1.24 TFLOP |
| `FullAC`：整层重算 | 只存层输入 64 MiB | 2 GiB | 整层前向 3.57 TFLOP |

Table: torchtitan 三档重计算在 Llama 3 8B 一层上的账（8192 个 token，估算）

### 3. 能重放：随机数状态与 FP8 scale 的暂存

重计算对算子的要求是**能重放**：第二遍要和第一遍给出同样的结果。确定性的算子（GEMM、RMSNorm、`silu`）自然满足，两类算子要靠框架暂存、恢复状态：

1. **随机算子**（dropout、带随机的路由）：重算开始时 RNG 状态要回到第一遍开始时的值。torchtitan 用 `torch.utils.checkpoint` 的 `preserve_rng_state=True`，存取 CPU 和当前设备的默认 RNG 状态。Megatron-LM 的随机数不只来自默认状态：`CudaRNGStatesTracker` 管着 `data-parallel-rng`、`model-parallel-rng`、`expert-parallel-rng` 三个命名的 CUDA RNG 状态（张量并行组内各卡的 dropout 要不同，数据并行组之间要相同），它自己的 `CheckpointFunction` 在第一遍前向时把 CPU、CUDA 和 tracker 的全部状态存下，重算前写回，重算后再换回反向开始时的状态。一个 CUDA RNG 状态只有 16 字节，代价可以忽略；约束在接口上：**随机算子必须从 tracker 取随机数**，自己另建 `torch.Generator` 的算子不会被恢复；
2. **FP8 线性层**：TE 的 delayed scaling（第七章）在每步前向结束时更新 scale，重算发生在反向里，那时 scale 已经是更新后的值。TE 在第一遍前向时把 `amax_history` 和 `scale` 各复制一份，重算时换回，结束后再恢复。所以 Megatron-LM 在打开 FP8 时不用自己的 `CheckpointFunction`，而用 TE 的 `checkpoint`：只有 TE 知道哪段前向处在「第二遍」。

不恢复的后果是静默出错：程序不报错，损失照样能算出来，只是梯度对应的是另一个掩码、另一个 scale 下的网络。Llama 3 的预训练不用 dropout，Megatron 的示例脚本显式写了 `--attention-dropout 0.0 --hidden-dropout 0.0`，随机数这套机制对它是空转；但 `TransformerConfig` 里两者的默认值是 0.1，忘了改就会走到这里。

`torch.utils.checkpoint` 的实现、重计算对算子的三条要求、不恢复 RNG 状态时梯度差多少的实验，见[《带反向的算子》的「重计算：被重算的一段要能重放」](/operators-with-backward.html#七重计算被重算的一段要能重放)；RNG tracker 与 FP8 scale 暂存的源码见其中的[「Megatron-LM 与 TE 补上的两样状态」](/operators-with-backward.html#4-megatron-lm-与-te-补上的两样状态)。

{% include anim.html name="training-side-operators-recompute-state-steps" title="重计算前后 RNG 状态与 FP8 scale 暂存、换回、恢复的逐步演示（只画一个 RNG 状态和一个 scale）" %}

## 六、融合优化器与三级回退

> **Megatron-LM 的优化器为什么在三个库之间回退？退到最后一级会失去什么？[^q4]**

### 1. 三种实现的访存与 kernel 数

AdamW 每一步对每个参数做 8 个逐元素运算（权重衰减、更新两个矩、算分母、更新参数），读写的是参数、梯度和两个矩 `exp_avg`、`exp_avg_sq`。两个矩各和参数一样大，跨步累积，随 checkpoint 跨任务。PyTorch 的 `torch.optim.AdamW` 有三种实现，差别在这 8 步怎样落到 kernel 上：

| 实现 | 怎样执行 | kernel 启动 | 每个参数的显存读写 |
|---|---|---|---|
| `for-loop` | 对每个参数张量依次做 8 个运算 | 8 × 参数张量数 | 20 次，80 字节 |
| `foreach` | 8 个 `torch._foreach_*` 运算，每个一次处理一组张量 | 8 个运算，每个按块分批 | 20 次，80 字节 |
| `fused` | 一次 `torch._fused_adamw_`，8 步在一个 kernel 里做完 | 1 个运算，按块分批 | 7 次，28 字节 |

Table: torch.optim.AdamW 三种实现的 kernel 数与访存（参数、梯度、两个矩都是 float32）

**说明**：

- 算一下例子：Llama 3 8B 共 8,030,261,248 个参数、291 个参数张量（32 层 × 每层 9 个，加词嵌入、最后的归一化和输出层）。假设 8 卡 FSDP，每卡约 10.04 亿个参数：for-loop 每步读写约 80 GB，按 3.35 TB/s 约 24 ms，启动 8 × 291 = 2328 次 kernel；fused 读写约 28 GB，约 8.4 ms。**融合优化器省的是访存和 kernel 启动**；
- torchtitan 的 `OptimizersContainer.Config.implementation` 默认 `"fused"`，构造优化器时显式传 `fused=True`。这一步不能省：PyTorch 的 `adam.py` 在 `fused` 和 `foreach` 都没指定时默认用 `foreach`。

### 2. float32 主权重与梯度累加的精度

**参数用 float32 存**。Adam 的更新量由学习率定尺度：第一步偏差修正后 $$\hat m / \sqrt{\hat v} = g / |g|$$，更新量就是学习率。拿 torchtitan 的学习率 $$3 \times 10^{-4}$$ 算：bf16 只有 8 位有效位，1.0 附近相邻两个可表示数差 1/128 ≈ 0.0078，一次 0.0003 的更新不到它的一半：

![bf16 在 1.0 附近的可表示数与一次 -0.0003 的更新](/img/in-post/training-side-operators-bf16-update.svg)

在 PyTorch 2.2.2（CPU）上实算：bf16 的 1.0 减 0.0003，结果是 1.0；连续减 100 次仍是 1.0；float32 减 100 次是 0.9700。**参数直接用 bf16 存，大部分更新会被舍入掉，训练看起来在跑、参数却不动**。所以混合精度训练的标准做法是：算用 bf16，参数、两个矩用 float32 存。torchtitan 是参数本身就以 float32 存、FSDP 在 all-gather 时转 bf16；Megatron-LM 的模型参数是 bf16，分布式优化器给自己负责的分片另建一份 float32 的 main param（`distrib_optimizer.py` 里 `shard_model_param.clone().float()`），更新完再拷回 bf16。

梯度累加有同样的问题。Megatron-LM 每个参数有一块 `main_grad` 缓冲区，16 个 micro-batch 的梯度依次加进去；缓冲区的类型 bf16 训练时默认是 float32，示例脚本却加了 `--grad-reduce-in-bf16`，累加和跨卡归约都用 bf16。拿 16 份随机梯度（每份 100 万个元素，标准差 $$10^{-3}$$）在 CPU 上试：

| 累加方式 | 相对误差 |
|---|---:|
| float32 缓冲区 | $$7.7 \times 10^{-8}$$ |
| 每份梯度舍入成 bf16，再用 float64 求和 | 0.17% |
| bf16 缓冲区逐份累加 | 0.53% |

Table: 16 个 micro-batch 的梯度在不同缓冲区里累加的误差（PyTorch 2.2.2 CPU 实算）

示例脚本接受这份误差，换来的是梯度缓冲区和跨卡通信的量都减半。这是一个训练配方上的取舍，不是默认行为。

### 3. Megatron-LM 的三级回退

Megatron-LM 选哪个 Adam，发生在 `megatron/core/optimizer/__init__.py` 被导入时：依次 `import` TE 的 `FusedAdam`、Apex 的 `FusedAdam`，都抛 `ImportError` 才用 PyTorch 的优化器。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Megatron-LM 选择 Adam 实现的回退链与各级的差别
flowchart TB
    Q1{"能 import TE 的 FusedAdam 吗"}
    Q2{"能 import Apex 的 FusedAdam 吗"}
    TE["<b>TE FusedAdam</b><br/>• adam_w_mode = decoupled_weight_decay<br/>• 唯一支持 precision-aware 选项（如 bf16 的矩）的一级"]
    AP["<b>Apex FusedAdam</b><br/>• adam_w_mode = decoupled_weight_decay<br/>• 不支持 precision-aware"]
    PT["<b>torch.optim.AdamW 或 Adam</b><br/>• 按 decoupled_weight_decay 选类<br/>• 没有传 fused，PyTorch 默认走 foreach<br/>• 只发一次 warnings.warn"]
    Q1 -- "能" --> TE
    Q1 -- "ImportError" --> Q2
    Q2 -- "能" --> AP
    Q2 -- "ImportError" --> PT
```

**说明**：

- **回退的条件只是「装没装」**：`try/except ImportError` 在模块导入时执行一次，不看 GPU 型号、不看参数类型，也不检查装上的版本支持哪些参数；
- 退到最后一级，失去的不只是「融合」：Megatron 构造 `torch.optim.AdamW` 时没有传 `fused`，PyTorch 默认用 `foreach`，访存量是 fused 的 80 / 28 倍；`--use-precision-aware-optimizer`（把两个矩存成 bf16 等）只有 TE 的 `FusedAdam` 支持，`OptimizerConfig` 在校验时导入 TE，导入失败直接抛 `RuntimeError`；
- 回退只留一条 `warnings.warn`（`Transformer Engine and Apex are not installed. Falling back to Torch optimizers.`），日志里不会每步写明用的是哪个实现。这种「按导入是否成功回退」和 vLLM 的「按能力声明逐个检查」是两种不同的选择层，对比见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

### 4. DTensor 对算子的要求

优化器算子还有一条来自分布式的要求。torchtitan 用 FSDP2 时，参数是 [DTensor](# "tip: PyTorch 的分布式张量：一个逻辑张量加上它在设备网格上的放置方式（Shard、Replicate）。")，对 DTensor 调用任何算子都要先查这个算子的分片策略，没有注册策略的算子直接报错。`_fused_adamw_` 列在逐元素算子表里，各卡在本地分片上更新，不需要通信；`_fused_rms_norm` 有专门的策略，只能沿归一化维度之外的维度切。**一个新的训练算子要进 torchtitan 这样的原生栈，除了前向、反向，还要有 DTensor 的分片策略**。

AdamW 的公式与手算、三种实现的源码、`_fused_adamw_` 的 schema 与按块分批，见[《训练特有的算子——融合优化器与有状态的 FP8》的「AdamW 的一步算什么」](/training-only-operators-fused-optimizers-and-stateful-fp8.html#二adamw-的一步算什么)与[「PyTorch 里的三种实现」](/training-only-operators-fused-optimizers-and-stateful-fp8.html#四pytorch-里的三种实现)；回退链的源码与「这次训练到底用了哪个 Adam」的排查见[「Megatron-LM：按导入是否成功在三个库之间回退」](/training-only-operators-fused-optimizers-and-stateful-fp8.html#2-megatron-lm按导入是否成功在三个库之间回退)；分片策略见[「分布式张量对优化器算子的要求」](/training-only-operators-fused-optimizers-and-stateful-fp8.html#4-分布式张量对优化器算子的要求)。

## 七、FP8 训练：有状态的算子契约

> **TE 的 FP8 scale 为什么要进 checkpoint，不存会怎样？[^q5]**

### 1. delayed scaling 的状态有多大

FP8 能表示的范围很窄（e4m3 最大 448），张量要先乘一个 scale 放缩到这个范围里再量化。Megatron-LM 的 `fp8_recipe` 默认 `"delayed"`，即 delayed scaling：**这一步量化用的 scale，由之前若干步记下的 [amax](# "tip: absolute maximum，一个张量所有元素绝对值的最大值。") 决定**（前向是 `scale = 448 / amax`），不等这一步的张量算出来。于是每个 TE 线性层带着一份每步更新、跨迭代保留的状态。以只有一个 GEMM 的 `linear_fc1` 为例，用 Megatron 示例脚本的 `--fp8-amax-history-len 1024 --fp8-amax-compute-algo max`：

| 字段 | 形状与类型 | 大小 | 含义 |
|---|---|---:|---|
| `scaling_fwd.scale` | [3] float32 | 12 B | 输入、权重、输出各一个 scale |
| `scaling_fwd.amax_history` | [1024, 3] float32 | 12 KiB | 最近 1024 步，三个量化点各自的 amax |
| `scaling_bwd.scale` | [2] float32 | 8 B | 输出梯度、输入梯度各一个 |
| `scaling_bwd.amax_history` | [1024, 2] float32 | 8 KiB | 最近 1024 步的 amax |

Table: linear_fc1 的 delayed scaling 状态（amax_history_len = 1024）

一层有 `linear_qkv`、`linear_proj`、`linear_fc1`、`linear_fc2` 四个这样的模块，约 80 KiB；32 层约 2.5 MiB。

### 2. 推理侧没有的三条约束

比起参数和优化器状态，这点显存可以忽略，要紧的是它**跨迭代**，给训练算子加了三条推理算子没有的约束：

1. **checkpoint 必须带上它**。这份状态不是参数也不是 buffer，`state_dict()` 收不到；TE 实现 `get_extra_state()`，把四个张量连同配方 pickle 成一个一维 `uint8` 张量，以 `<模块名>._extra_state` 为键进 `state_dict`。不带的话，恢复后 `scale` 回到全 1、`amax_history` 全零（`DelayedScalingRecipeState` 的初值），第一步用 scale 1 量化，历史从一行重新积累，恢复后的训练与不中断的训练数值上不再一致；
2. **关掉 `reduce_amax` 时每张卡都要存**。`reduce_amax` 默认为真，同一组里的卡先对 amax 取最大，各卡的 scale 保持一致；关掉后各卡维护各自的 amax 和 scale，要在 checkpoint 前后数值一致，所有 rank 都得保存自己的那份；
3. **重算必须用第一遍的 scale**。第五章的暂存与恢复，就是为了这份状态。

推理算子也可以用 FP8，但 scale 在离线量化时就定下、随权重一起加载，运行时不变；KV cache 虽然跨步，但只活到请求结束，不进 checkpoint。**会随训练演化、又要跨任务保留的算子状态，只在训练侧出现**。和推理算子的逐项对照，见[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)。

scale 的两种定法与手算见[《训练特有的算子——融合优化器与有状态的 FP8》的「FP8 训练的 scale 算什么」](/training-only-operators-fused-optimizers-and-stateful-fp8.html#七fp8-训练的-scale-算什么)；`fp8_meta` 的数据结构、一步里什么时候读写、状态怎样进 checkpoint 与加载时的检查，见[「Transformer Engine 的 delayed scaling 实现」](/training-only-operators-fused-optimizers-and-stateful-fp8.html#九transformer-engine-的-delayed-scaling-实现)；重计算、多卡、CUDA Graph 三方面的约束见[「跨步状态带来的约束」](/training-only-operators-fused-optimizers-and-stateful-fp8.html#十跨步状态带来的约束)。

{% include anim.html name="training-side-operators-delayed-scaling-steps" title="delayed scaling 逐步更新 amax 历史与 scale 的演示（历史缩小为 4 行）" %}

## 八、本文小结

1. **一步训练是前向、反向、优化器三段**：前向时 autograd 建图、存激活，反向沿图倒走、用完就释放，优化器每步一次；梯度累加把前两段重复多次（Megatron 示例每卡 16 个 micro-batch）。torchtitan 8 卡时每卡模型状态 16 字节 / 参数、约 16.1 GB，不随序列长度变；能动的是激活。
2. **两种做法是两种分层**：torchtitan 几乎全部用框架与编译器这一层（ATen 的 `_fused_rms_norm`、cuBLAS、FlexAttention 加 Inductor、PyTorch 的 fused AdamW）；Megatron-LM 把归一化加投影、attention、优化器交给 TE，SwiGLU 与交叉熵用自己的融合算子，优化器在 TE、Apex、PyTorch 之间回退。Megatron 的一层里，两处 RMSNorm 都并进了后面的线性层。
3. **训练侧的算子多出五类要求，都是状态**，按活多久排：
   - 反向：每个前向配一个反向实现和一份保存声明。`derivatives.yaml` 有 688 条规则，`_fused_rms_norm` 为反向多返回一个 32 KiB 的 `rstd`；
   - 为反向保存的张量：活在本步前向到本步反向。SwiGLU 一层 672 / 448 / 224 MiB（逐元素写法、`SwiGLUFunction`、`fp8_input_store`），32 层峰值 21 / 14 / 7 GiB，峰值在前向刚结束时；
   - 重计算：被重算的一段要能重放，RNG 状态与 FP8 的 scale 在两遍之间暂存、恢复。torchtitan 三档一层保存 672 MiB 以上、约 512 MiB、64 MiB；
   - 优化器状态：两个矩加 float32 的参数与梯度，每个参数 16 字节，活过整个训练、进 checkpoint。fused AdamW 每步每个参数读写 28 字节，foreach 是 80 字节；
   - FP8 缩放状态：每个 TE 线性层的 `scale` 与 `amax_history`，每层约 80 KiB，跨迭代、进 checkpoint。
4. **这些要求写在哪一层，两种做法不同**：torchtitan 靠 PyTorch 的求导规则、`torch.utils.checkpoint` 的逐算子策略和 PyTorch 的 fused AdamW；Megatron-LM 在关键处自己接手：手写的 `SwiGLUFunction`（可以把保存的输入换成 FP8）、自己的 `CheckpointFunction` 与 RNG tracker、按 `ImportError` 回退的优化器、TE 的 FP8 状态。自己接手换来保存格式和融合的自由，代价是反向的正确性、状态的恢复都由框架自己负责。
5. **同一份保存的张量有三种省法**：换格式（FP8）、换位置（CPU 卸载）、不存（重计算）。选哪种先算够不够、再算多花的时间占一步多少、最后看精度与互斥约束。差 5 GiB 时 `fp8_input_store`（省 7 GiB、多约 4% 的时间）就够，前提是收敛对比通过，它的梯度误差实测 2.9%；序列加倍、差 12 GiB 时 FP8 保存（省 14 GiB）和重算 MLP（省 42 GiB 以上、多约 27%）都够；卸载在两个算例里都盖不住。

每一类要求怎样实现，按上面各章末尾的链接读[《带反向的算子》](/operators-with-backward.html)与[《训练特有的算子——融合优化器与有状态的 FP8》](/training-only-operators-fused-optimizers-and-stateful-fp8.html)。

## 九、自测

1. Megatron-LM 用 TE 时，Llama 3 8B 一层的层规格里有几个单独的 RMSNorm 模块？归一化在哪里算？torchtitan 的一层呢？

   <details markdown="1"><summary>答案</summary>
   没有单独的：attention 之前的 RMSNorm 并进了 `linear_qkv`（`TELayerNormColumnParallelLinear`），dense 模型的 `pre_mlp_layernorm` 是 `IdentityOp`，FFN 之前的 RMSNorm 并进了 `linear_fc1`。torchtitan 的一层有 `attention_norm`、`ffn_norm` 两个 `nn.RMSNorm`，各调用 ATen 的 `_fused_rms_norm`。
   </details>

2. torchtitan 8 卡 FSDP 训练 Llama 3 8B，每卡的参数分片、梯度分片、两个矩合计每个参数多少字节、约多少 GB？把序列长度从 8192 加到 16384，这三项和保存的激活各怎么变？

   <details markdown="1"><summary>答案</summary>
   参数 4 字节、梯度 4 字节、两个矩 8 字节，合计 16 字节；每卡约 10.04 亿个参数，约 16.1 GB。这三项与序列长度无关，不变；保存的激活随 token 数线性变化，翻倍（`SelectiveAC` 下从约 16 GiB 到约 32 GiB）。
   </details>

3. Megatron-LM、TP 为 1、一个 8192 token 的 micro-batch，Llama 3 8B 一层的 `SwiGLUFunction` 为反向保存了什么？大小多少？打开 `fp8_input_store` 后呢？

   <details markdown="1"><summary>答案</summary>
   保存 `linear_fc1` 的输出 `y`，形状 [8192, 28672]（前一半 gate、后一半 up），bf16 时 8192 × 28672 × 2 字节 = 448 MiB。打开 `fp8_input_store` 后存的是 `y.to(torch.float8_e4m3fn)`，同样形状、每元素 1 字节，224 MiB；反向时先转回 bf16，临时多出 448 MiB。
   </details>

4. torchtitan 不开重计算、不开编译时，`F.silu(self.w1(x)) * self.w3(x)` 的逐元素部分保存了哪几个张量？默认的 `SelectiveAC` 下呢？

   <details markdown="1"><summary>答案</summary>
   不开重计算：`silu` 存它的输入 `w1(x)`，`mul` 存 `silu(w1(x))` 与 `w3(x)`，三个 [8192, 14336] bf16，共 672 MiB。默认 `SelectiveAC`：`silu`、`mul` 不在保存表里，输出都重算；矩阵乘每逢偶数个重算，一层的 `wqkv`、`wo`、`w1`、`w3`、`w2` 里保存 `wqkv`、`w1`、`w2` 的输出，所以 SwiGLU 这一段只存 `w1(x)` 这 224 MiB，反向时重算 `w3`、`silu`、`mul`。
   </details>

5. CUDA 上 `nn.RMSNorm` 对 [1, 8192, 4096] 的 bf16 输入，autograd 保存了哪些张量？`rstd` 的形状、类型和大小是多少？

   <details markdown="1"><summary>答案</summary>
   调用落到 `_fused_rms_norm`，生成的节点 `FusedRmsNormBackward0` 按求导规则保存 `input`（64 MiB）、`weight`（参数本身）和 `result1` 即 `rstd`。`rstd` 用累加类型 float32，形状 [1, 8192, 1]，8192 × 4 字节 = 32 KiB。
   </details>

6. 一个 Megatron-LM 训练环境里既没装 TE、也没装 Apex，配置里 `decoupled_weight_decay` 为真。优化器用的是哪个类、哪种实现，每个参数每步读写多少字节？再打开 `--use-precision-aware-optimizer` 会怎样？

   <details markdown="1"><summary>答案</summary>
   两次 `ImportError` 后回退到 PyTorch，类是 `torch.optim.AdamW`。Megatron 没有传 `fused`，PyTorch 在 `fused`、`foreach` 都未指定时默认用 foreach 实现，每个参数读写 80 字节（fused 是 28 字节）。打开 `--use-precision-aware-optimizer` 时，`OptimizerConfig` 校验要导入 TE 的 `FusedAdam`，导入失败抛 `RuntimeError`。
   </details>

7. Megatron-LM 同时设置 `cpu_offloading=True` 和 `recompute_granularity="selective"`，会发生什么？这两样都是「省保存的张量」，对算子的要求有什么不同？

   <details markdown="1"><summary>答案</summary>
   `TransformerConfig` 校验时抛 `ValueError("CPU offloading does not work when activation recomputation is enabled")`。卸载换的是位置：算子只需在保存时配合，把反向要用的张量经 `save_for_backward` 保存；重计算是不存，要求被重算的一段能重放：随机算子从 RNG tracker 取随机数，FP8 模块能换回第一遍的 scale。
   </details>

8. 一个 TE 线性层（一个 GEMM）在 delayed scaling、`amax_history_len = 1024` 下带着哪几个状态张量、各是什么形状？如果加载 checkpoint 时丢了 `_extra_state`，第一步用的 scale 是多少？推理侧的 FP8 线性层为什么没有这个问题？

   <details markdown="1"><summary>答案</summary>
   `scaling_fwd.scale` [3]、`scaling_fwd.amax_history` [1024, 3]、`scaling_bwd.scale` [2]、`scaling_bwd.amax_history` [1024, 2]，都是 float32。丢了 `_extra_state` 时状态按 `DelayedScalingRecipeState` 的初值：`scale` 全 1、`amax_history` 全零，第一步用 scale 1 量化。推理的 scale 在离线量化时定下、随权重一起加载，运行时不变，没有每步更新、要跨任务保留的状态。
   </details>

[^q0]: 只算 SwiGLU 的逐元素部分：Megatron-LM 的 `SwiGLUFunction` 保存 `linear_fc1` 的输出，形状 [8192, 28672]，bf16 时 8192 × 28672 × 2 字节 = 448 MiB 一层，32 层 14 GiB。打开 `fp8_input_store`（`--activation-func-fp8-input-store`）后以 float8_e4m3fn 保存，224 MiB 一层，32 层省 7 GiB。代价：转换不带 scale，绝对值超过 448 的饱和、很小的值变成 0，反向用的输入带量化误差，梯度随之带误差（前向输出不受影响）；前向、反向各多一次转换，各读写 672 MiB，按 3.35 TB/s 约 0.21 ms；反向转回 bf16 时临时多出 448 MiB。作为对照，torchtitan 的逐元素写法不开重计算时存三个 [8192, 14336]，共 672 MiB。详见[第四章](#四为反向保存的张量大小格式与位置)。

[^q1]: torchtitan v0.3.0 几乎全部用框架与编译器这一层：归一化是 ATen 的 `_fused_rms_norm`，投影是 `nn.Linear` 到 cuBLAS，attention 默认是 FlexAttention 经 `torch.compile` 生成的 Triton kernel，激活与损失是 ATen 算子，优化器是 PyTorch 的 fused AdamW，通信经 `torch.distributed` 调 NCCL。Megatron-LM core_v0.18.0 把归一化与投影（`TELayerNormColumnParallelLinear`，两处 RMSNorm 都并进了后面的线性层）、attention（`TEDotProductAttention`）放在 TE 这个独立领域库里；SwiGLU（`SwiGLUFunction`）与交叉熵（`fused_vocab_parallel_cross_entropy`）是自己的融合算子；优化器依次尝试 TE、Apex、PyTorch。详见[第二章](#二一步训练的算子来源)。

[^q2]: ATen 算子的反向由 PyTorch 写：`derivatives.yaml` 里一条公式（v2.14.0 共 688 条）指向反向算子，构建时代码生成出反向节点类，公式引用了哪些前向的输入和输出，节点就保存哪些。`_fused_rms_norm` 的公式引用了 `input`、`weight` 和第二个输出 `result1`（`rstd`），所以前向要多返回 `rstd`。自定义算子写成 `torch.autograd.Function`，反向由框架作者手写，保存什么由作者调用 `save_for_backward` 决定，可以换格式（Megatron 可先转 FP8），代价是反向的正确性由框架自己保证。torchtitan 开编译时，保存什么由 AOTAutograd 的分区器决定。详见[第三章](#三反向每个前向都配一个反向)。

[^q3]: 靠两样东西：确定性的算子对同样的输入给出同样的输出；会变的状态在两遍之间被暂存、恢复。随机数方面，Megatron-LM 的 `CheckpointFunction` 在第一遍前向时存下 CPU、CUDA 的 RNG 状态和 `CudaRNGStatesTracker` 里的全部命名状态，反向重算前恢复，重算后再换回反向开始时的状态；随机算子必须从 tracker 取随机数，自建生成器的算子不会被恢复。torchtitan 用 `torch.utils.checkpoint` 的 `preserve_rng_state=True`。FP8 方面，delayed scaling 的 scale 在两遍之间会被更新，TE 在第一遍时复制 `scale` 与 `amax_history`，重算时换回，结束后再恢复，所以 Megatron 在 FP8 时改用 TE 的 `checkpoint`。详见[第五章](#五重计算被重算的一段要能重放)。

[^q4]: 因为三个库是否安装取决于环境：`megatron/core/optimizer/__init__.py` 在导入时依次 `import` TE 的 `FusedAdam`、Apex 的 `FusedAdam`，都失败（`ImportError`）才用 `torch.optim.AdamW` / `Adam`，并发一次 `warnings.warn`。回退只看装没装，不看能力和版本。退到最后一级时：Megatron 没有传 `fused`，PyTorch 默认用 foreach 实现，每个参数读写 80 字节，fused 是 28 字节；`--use-precision-aware-optimizer`（bf16 的矩、master weight 由优化器管理等）只有 TE 的 `FusedAdam` 支持，配置校验时会抛 `RuntimeError`；构造参数也从 `adam_w_mode` 换成按 `decoupled_weight_decay` 选类。详见[第六章](#六融合优化器与三级回退)。

[^q5]: delayed scaling 用之前若干步记录的 amax 决定这一步的 scale，状态（每个 TE 线性层前向 `scale` [3]、`amax_history` [1024, 3]，反向 [2]、[1024, 2]）每步更新、跨迭代保留。它不是参数也不是 buffer，`state_dict()` 收不到，TE 通过 `get_extra_state` 把它们连同配方 pickle 成 `uint8` 张量，作为 `_extra_state` 进 checkpoint。不存的话，恢复后 `scale` 回到全 1、`amax_history` 全零，第一步用 scale 1 量化，历史重新积累，恢复后的训练与不中断的训练数值不一致；关掉 `reduce_amax` 时各卡的状态不同，每个 rank 都要保存。详见[第七章](#七fp8-训练有状态的算子契约)。
