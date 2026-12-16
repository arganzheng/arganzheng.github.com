---
layout: post
series: operator-engineering
title: "算子工程（05）：训练侧算子"
subtitle: "Training-Side Operators: Backward Rules, Saved Activations, Recomputation, Fused Optimizers and FP8 State"
tags: [Operator, Kernel, PyTorch, Megatron-LM, torchtitan, Training, AI-Infra]
catalog: true
---

[《推理侧算子》](/inference-side-operators.html)列出了推理算子比一个前向 kernel 多出的几类契约。这一篇换到训练：同样从一层 decoder 出发，看训练算子还要多管哪些东西，以及 PyTorch 原生（torchtitan v0.3.0）与 Megatron-LM core_v0.18.0 加 [TE](# "tip: Transformer Engine，NVIDIA 的 Transformer 训练算子库：融合的归一化与线性层、attention、FP8 训练配方。")（Transformer Engine）v2.18 两种做法，把这些东西放在了哪一层。

例子贯穿全篇：Llama 3 8B 的一层、一个 micro-batch。torchtitan 的 `llama3_8b` 配置和 Megatron-LM 自带的 `examples/llama/train_llama3_8b_h100_fp8.sh` 都是 micro-batch 1、序列长 8192，所以一层一次处理 8192 个 token。模型的隐藏维度 4096，[FFN](# "tip: feed-forward network，前馈网络：每层 attention 之后的那段 MLP。")中间维度 14336，共 32 层。torchtitan 里这一层的 FFN 是一行：

```python title="torchtitan/models/common/feed_forward.py：FeedForward.forward（v0.3.0）"
def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.w2(F.silu(self.w1(x)) * self.w3(x))
```

`F.silu(self.w1(x)) * self.w3(x)` 就是 [SwiGLU](# "tip: Swish-Gated Linear Unit：silu(x·W1) 逐元素乘 x·W3，Llama 一族 FFN 的激活。")。推理时这一行只要算出结果。训练时它还要做到四件事：反向时能算出 `x`、`w1`、`w2`、`w3` 的梯度；为此把前向的一部分中间结果留到反向；显存不够时能把这一段重算一遍、得到同样的结果；梯度交给优化器后，更新参数和优化器自己的状态。打开 [FP8](# "tip: 8-bit floating point，8 位浮点。E4M3（4 位指数、3 位尾数，最大 448）与 E5M2（最大 57344）两种格式。") 训练还多一件：每个线性层带着一份跨迭代的缩放状态。本文的核心问题是：

> **Llama 3 8B、seq 8192、bf16 训练时，SwiGLU 一层为反向保存多少字节？换成 FP8 保存省多少，代价是什么？[^q0] PyTorch 原生与 Megatron-LM + TE 两种做法，各把算子放在哪一层？[^q1]**

> **训练算子比前向 kernel 多出来的，都是状态：反向要用的前向张量、重算要用的随机数状态活到本步反向，优化器的矩和 FP8 的 scale 跨迭代、随 checkpoint 跨任务。设计一个训练算子，大半是在决定这些状态以什么格式、存在哪里、由谁负责。**

## 一、总览

本文按**训练算子多管的状态，从活得短到活得长**来组织。第二章先把一步训练的算子来源列全，作为后面各章的地图；第三到第五章讲一步之内的状态：每个前向配的反向、反向需要前向留下的张量、留不下时重算所需的随机数状态；第六、七章讲跨迭代的状态：优化器的矩，以及 FP8 训练里的 scale 与 amax 历史。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从算子来源到一步之内、跨迭代的状态
flowchart TB
    C2["<b>一步训练的算子来源（第二章）</b><br/>• 前向、反向、优化器三段与梯度累加<br/>• torchtitan：ATen、FlexAttention、fused AdamW<br/>• Megatron-LM：TE、自己的融合算子、三级回退的优化器"]
    subgraph GS["一步之内的状态（第三到五章）"]
        direction TB
        C3["<b>反向的契约（第三章）</b><br/>• autograd 图：节点与保存的张量<br/>• ATen 算子：derivatives.yaml 里的求导规则<br/>• 自定义算子：torch.autograd.Function 手写反向"]
        C4["<b>为反向保存的张量（第四章）</b><br/>• SwiGLU 一层 448 MiB，32 层峰值 14 GiB<br/>• FP8 保存、卸载到 CPU、三种省法的取舍"]
        C5["<b>重计算与随机数状态（第五章）</b><br/>• 被重算的一段要能重放<br/>• RNG tracker、FP8 scale 的暂存"]
        C3 -- "反向要用前向的张量" --> C4
        C4 -- "存不下就重算" --> C5
    end
    subgraph GI["跨迭代的状态（第六、七章）"]
        direction TB
        C6["<b>融合优化器（第六章）</b><br/>• 一次调用更新一组参数，float32 主权重<br/>• TE → Apex → PyTorch 三级回退"]
        C7["<b>FP8 的跨迭代状态（第七章）</b><br/>• scale 与 amax 历史<br/>• 经 get_extra_state 进 checkpoint"]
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
- **一步之内 ① 反向**：autograd 在前向时建图、存张量；每个前向都配一个反向：ATen 算子靠 `derivatives.yaml`，自定义算子用 `torch.autograd.Function` 手写，用 `gradcheck` 验证（[第三章](#三反向每个前向都配一个反向)）。
- **一步之内 ② 为反向保存的张量**：保存的张量有多大、在一步里怎样涨落，原地修改为什么会报错，能不能换成 FP8 格式、卸载到 CPU，三种省法怎么选（[第四章](#四为反向保存的张量大小格式与位置)）。
- **一步之内 ③ 重计算**：存不下就重算，按存 / 重算的账选粒度，重算时靠 RNG tracker 和暂存的 FP8 scale 让第二遍和第一遍一致（[第五章](#五重计算被重算的一段要能重放)）。
- **跨迭代 ① 融合优化器**：AdamW 一步怎么算、参数为什么用 float32 存，优化器怎样一次更新一组参数，Megatron 怎样在 TE、Apex、PyTorch 三个库之间回退（[第六章](#六融合优化器与三级回退)）。
- **跨迭代 ② FP8 的状态**：TE 的 scale 与 amax 历史怎样跨迭代保留、怎样经 `get_extra_state` 进 checkpoint（[第七章](#七fp8-训练有状态的算子契约)）。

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
| 三 | 反向 | autograd 图<br/>ATen 的求导规则与生成的反向节点<br/>`torch.autograd.Function` 手写反向与 `gradcheck`<br/>两种写法的分工 |
| 四 | 为反向保存的张量 | 三种 SwiGLU 写法各存多少<br/>原地修改与版本号<br/>`fp8_input_store`<br/>卸载到 CPU<br/>三种省法怎么选<br/>练习：打印保存的张量 |
| 五 | 重计算 | 两种重计算粒度与三档的账<br/>随机数状态的保存与恢复<br/>FP8 scale 的暂存 |
| 六 | 融合优化器 | AdamW 的一步、float32 主权重、梯度累加的精度<br/>一次 `step` 的访存与 kernel 数<br/>torchtitan 的默认<br/>Megatron 的三级回退与排查<br/>DTensor 对算子的要求 |
| 七 | FP8 的跨迭代状态 | delayed scaling 的状态与尖峰<br/>`get_extra_state` 进 checkpoint 与加载的坑<br/>推理侧没有的约束 |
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

### 1. autograd 图：前向时建好，反向时沿着走

**反向**就是链式法则。SwiGLU 的逐元素部分是 $$s = \mathrm{silu}(y_1) \cdot y_2$$，其中 $$\mathrm{silu}(y_1) = y_1 \sigma(y_1)$$，$$\sigma$$ 是 sigmoid。损失对 $$s$$ 的梯度记作 $$g$$（从后面的层传回来），对两个输入的梯度是：

$$
\frac{\partial L}{\partial y_2} = g \cdot \mathrm{silu}(y_1), \qquad
\frac{\partial L}{\partial y_1} = g \cdot y_2 \cdot \sigma(y_1)\bigl(1 + y_1 (1 - \sigma(y_1))\bigr)
$$

两条公式里都有**前向的输入** $$y_1$$、$$y_2$$：反向要算，就得有人把它们留到反向。PyTorch 不让每个算子自己操心这件事，而是由 autograd 在前向时记一张图。拿两个元素走一遍：$$y_1 = [1, -2]$$，$$y_2 = [2, 0.5]$$，float64，在一台 Intel Mac、PyTorch 2.2.2（CPU）上运行：

```python title="autograd_graph.py：看 s = silu(y1) * y2 建出的图"
import torch
import torch.nn.functional as F

y1 = torch.tensor([1.0, -2.0], dtype=torch.float64, requires_grad=True)
y2 = torch.tensor([2.0, 0.5], dtype=torch.float64, requires_grad=True)
h = F.silu(y1)
s = h * y2

node = s.grad_fn
print(type(node).__name__, [type(f).__name__ for f, _ in node.next_functions])
print("Mul 保存的", node._saved_self.tolist(), node._saved_other.tolist())
print("Silu 保存的", h.grad_fn._saved_self.tolist())

s.sum().backward()
print("y1.grad", [round(v, 4) for v in y1.grad.tolist()])
print("y2.grad", [round(v, 4) for v in y2.grad.tolist()])
```

```text
MulBackward0 ['SiluBackward0', 'AccumulateGrad']
Mul 保存的 [0.7310585786300049, -0.2384058440442351] [2.0, 0.5]
Silu 保存的 [1.0, -2.0]
y1.grad [1.8553, -0.0454]
y2.grad [0.7311, -0.2384]
```

![s = silu(y1) * y2 前向时建出的 autograd 图](/img/in-post/training-side-operators-autograd-graph.svg)

**说明**：

- 每个由可求导算子算出的张量都带一个 `grad_fn`，指向图里的一个**节点**（`MulBackward0`、`SiluBackward0`）；节点的 `next_functions` 指向产生它输入的节点，叶子张量（参数、`requires_grad=True` 的输入）对应 `AccumulateGrad`，反向走到这里就把梯度累加进 `.grad`。图是前向时一边算一边建的，不是事先定义的；
- 节点保存什么，由那个算子的求导规则决定。`derivatives.yaml` 里 `mul.Tensor` 对 `self` 的梯度要用 `other`、对 `other` 的梯度要用 `self`，所以 `MulBackward0` 两个都存；`silu` 的梯度要用它的输入，所以 `SiluBackward0` 存 `y1`。这里的 `h` 既是前向算出的中间结果，又被保存，第四章算字节数时这一点要紧；
- 手算核对：$$\sigma(1) = 0.7311$$，`y1.grad[0]` $$= 1 \times 2 \times 0.7311 \times (1 + 1 \times 0.2689) = 1.8553$$；`y2.grad[0]` $$= \mathrm{silu}(1) = 0.7311$$。和 autograd 的结果一致。

反向一结束，节点就释放保存的张量：在上面的脚本末尾再读一次 `node._saved_self`，会得到 `RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed)`。**保存的激活从前向活到反向，一次反向后就没了**；要对同一张图再求一次梯度，得在第一次 `backward` 时传 `retain_graph=True`，代价是这些张量继续占着显存。

### 2. ATen 算子：求导规则写在 derivatives.yaml

[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)最后一章看过 `_fused_rms_norm` 的 schema 和它在 `derivatives.yaml` 里的条目，这里把那条求导规则看全。PyTorch v2.14.0 的 `tools/autograd/derivatives.yaml` 有 688 条这样的规则：

```yaml title="tools/autograd/derivatives.yaml：_fused_rms_norm 的求导规则（v2.14.0）"
- name: _fused_rms_norm(Tensor input, int[] normalized_shape,
    Tensor? weight, float? eps) -> (Tensor, Tensor)
  input, weight: "GradMode::is_enabled() || grads[1].defined()
    ? infinitely_differentiable_native_rms_norm_backward(grads[0], grads[1],
        input, normalized_shape, result1, weight, grad_input_mask)
    : (grads[0].defined()
        ? _fused_rms_norm_backward(grads[0], input, normalized_shape,
            result1, weight, grad_input_mask)
        : std::tuple<Tensor, Tensor>())"
```

源文件里签名与公式各占一行，这里按三元表达式的结构折了行，内容没有删减。

**说明**：

- `input, weight:` 表示这条公式同时给出对 `input` 和 `weight` 的梯度；`result1` 是前向的第二个输出 `rstd`；
- 构建 PyTorch 时，`tools/autograd` 下的代码生成器读这条规则，生成一个反向节点类 `FusedRmsNormBackward0`。**公式里引用了哪些前向的输入和输出，生成的节点就保存哪些**：这里是 `input`、`weight`、`result1` 三个张量，加上 `normalized_shape` 这个整数列表；
- 平常的训练走第二个分支，调用 CUDA kernel `_fused_rms_norm_backward`；要对梯度再求导（打开了 `create_graph`）时走第一个分支，一个由可求导原语组成的版本。同一条规则里放了两个反向实现。

前向调用 `_fused_rms_norm` 时，Dispatcher 先经过 Autograd 这个 DispatchKey：生成的内核创建一个 `FusedRmsNormBackward0` 节点，把上面三个张量存进节点，再把调用交给 CUDA 键上的 `_fused_rms_norm_cuda`。在例子里：

- `input` 是 [1, 8192, 4096] 的 bf16，64 MiB；
- `rstd` 由 `_fused_rms_norm_cuda` 用累加类型（bf16 输入时是 float32）分配，形状 [1, 8192, 1]，32 KiB；
- `weight` 是参数本身，保存它不额外占显存。

为了 32 KiB 的 `rstd`，前向多返回一个输出、契约里多写一个 `result1`：反向不用再对 8192 行各做一次 4096 个元素的规约。**前向的输出列表是为反向设计的**，这是推理算子没有的约束。

### 3. 自定义算子：torch.autograd.Function 手写反向

Megatron-LM 的 SwiGLU 不经过 ATen 的求导规则。`bias_swiglu_impl` 是入口，Llama 没有 bias，走的是 `SwiGLUFunction`：

```python title="megatron/core/fusions/fused_bias_swiglu.py：SwiGLUFunction 与它的两个融合函数（core_v0.18.0，节选）"
@jit_fuser
def swiglu(y):
    y_1, y_2 = torch.chunk(y, 2, -1)
    return F.silu(y_1) * y_2


@jit_fuser
def swiglu_back(g, y):
    y_1, y_2 = torch.chunk(y, 2, -1)
    # !ref back-math +6
    return torch.cat(
        (
            g * torch.sigmoid(y_1) * (1 + y_1 * (1 - torch.sigmoid(y_1))) * y_2,
            g * F.silu(y_1),
        ),
        -1,
    )


class SwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, fp8_input_store, cpu_offload_input):
        # !ref fp8-cast
        input_for_backward = input.to(torch.float8_e4m3fn) if fp8_input_store else input
        if cpu_offload_input:
            input_for_backward.activation_offloading = True
        # !ref save +3
        ctx.save_for_backward(input_for_backward)
        ctx.ori_input_dtype = input.dtype
        ctx.fp8_input_store = fp8_input_store
        return swiglu(input)

    @staticmethod
    def backward(ctx, grad_output):
        input = ctx.saved_tensors[0]
        # !ref cast-back
        input = input.to(ctx.ori_input_dtype) if ctx.fp8_input_store else input
        tmp = swiglu_back(grad_output, input)
        # !ref nones
        return tmp, None, None
```

节选去掉了文档字符串和 `nvtx_decorator` 装饰器；`swiglu_back` 的 `return` 在源码里是三行，这里按元组的两个元素折行。`jit_fuser` 在 `megatron/core/jit.py` 里定义：PyTorch 2.2 及以上是 `torch.compile`，否则退成 `torch.jit.script`。

**说明**：

- [反向公式](#back-math)就是第 1 节手推的那两条：前一段是对 gate（$$y_1$$）的梯度，后一段是对 up（$$y_2$$）的梯度，拼回 [8192, 28672]。`sigmoid` 和 `silu` 在反向里重新算一遍，前向的这两个中间结果不保存，这正是它比第 1 节 autograd 图省的地方：那张图里 `MulBackward0` 存了 `h = silu(y1)`；
- [保存什么由作者决定](#save)：只存输入 `y` 这一个张量，再在 `ctx` 上记两个普通属性（原来的数据类型、是否以 FP8 保存）。打开 `fp8_input_store` 时，[存进去的是 FP8 副本](#fp8-cast)，反向[先转回原类型](#cast-back)再算，第四章细讲；
- `backward` 对 `forward` 的每个输入返回一个梯度，两个开关不需要梯度，[返回 `None`](#nones)；
- `swiglu` 和 `swiglu_back` 各自被 `torch.compile` 编译：前向读 `y`、写输出，一个 kernel；反向读 `g` 和 `y`、写两段梯度，也是一个 kernel。

前向执行 `SwiGLUFunction.apply(...)` 时，autograd 创建一个节点 `SwiGLUFunctionBackward`，`ctx` 就是这个节点：`save_for_backward` 存进去的张量、挂在 `ctx` 上的属性，都由节点持有，直到反向用完。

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

**反向写错了怎么查**：手写反向最常见的错误是符号或因子写错，前向完全正常，损失也照样下降（只是下降得慢、或在某些层发散），很难从训练曲线看出来。PyTorch 的 `torch.autograd.gradcheck` 专门查这个：在 float64、小形状上，对每个输入元素加减一个小量 $$\epsilon$$（默认 $$10^{-6}$$），用 $$(f(x+\epsilon) - f(x-\epsilon)) / 2\epsilon$$ 估出数值雅可比矩阵，再和 `backward` 算出的解析雅可比矩阵逐元素比。下面把 `swiglu_back` 里的 `(1 - s)` 故意写成 `(1 + s)`：

```python title="gradcheck_swiglu.py：反向写错一个符号"
import torch
import torch.nn.functional as F


class SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y):
        ctx.save_for_backward(y)
        y1, y2 = torch.chunk(y, 2, -1)
        return F.silu(y1) * y2

    @staticmethod
    def backward(ctx, g):
        (y,) = ctx.saved_tensors
        y1, y2 = torch.chunk(y, 2, -1)
        s = torch.sigmoid(y1)
        dy1 = g * s * (1 + y1 * (1 + s)) * y2   # 错：应为 (1 - s)
        dy2 = g * F.silu(y1)
        return torch.cat((dy1, dy2), -1)


torch.manual_seed(0)
y = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
out = SwiGLU.apply(y)
print("前向与 ATen 一致：", torch.allclose(out, F.silu(y[:, :4]) * y[:, 4:]))
torch.autograd.gradcheck(SwiGLU.apply, (y,))
```

在同一台 Intel Mac、PyTorch 2.2.2（CPU）上的输出（两个雅可比矩阵各 24 行，这里只留第一行）：

```text
前向与 ATen 一致： True
Traceback (most recent call last):
  ...
torch.autograd.gradcheck.GradcheckError: Jacobian mismatch for output 0 with respect to input 0,
numerical:tensor([[ 0.0879,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
analytical:tensor([[ 0.1212,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,
```

**说明**：

- 前向检查通过，`gradcheck` 指出第 0 个输出对第 0 个输入的雅可比矩阵不一致：数值导数 0.0879，手写的反向给出 0.1212。把 `(1 + s)` 改回 `(1 - s)`，`gradcheck` 返回 `True`；
- 必须用 float64：$$\epsilon = 10^{-6}$$ 的差分在 bf16 里全被舍入掉了。形状要小：`gradcheck` 打印的雅可比矩阵是「输入元素数 × 输出元素数」，[3, 8] 的输入、[3, 4] 的输出是 24 × 12，每个输入元素要多跑两次前向；
- 这一步测的是公式，不是 kernel。融合成 Triton / CUDA kernel 之后，再拿 kernel 的 bf16 结果和这份 float64 参考实现按容忍度比。[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)的测试用的是同一种办法，只是那里的基准是 `native` 实现在同一数据类型下的输出，不是 float64。

### 4. 两种写法的分工

| 对比项 | ATen 算子的求导规则 | `torch.autograd.Function` |
|---|---|---|
| 反向写在哪里 | `derivatives.yaml` 的一条公式，指向一个反向算子 | Python 类的 `backward` 方法 |
| 保存什么由谁决定 | 代码生成器：公式引用了哪些变量就存哪些 | 作者：`save_for_backward` 存什么就是什么 |
| 能不能换保存格式 | 不能，存的是原张量 | 能，Megatron 可以先转 FP8 再存 |
| 维护者 | PyTorch，随 PyTorch 发版 | 框架自己，随框架发版 |
| 谁来验证反向对不对 | PyTorch 的 OpInfo 测试与 `gradcheck` | 框架自己的单元测试 |

Table: ATen 求导规则与 autograd.Function 的分工

torchtitan 的 `F.silu(w1(x)) * w3(x)` 走左边一列：`silu` 和 `mul` 各有一条规则，各存各的输入，反向时 autograd 引擎把两条规则串起来。Megatron-LM 走右边一列，换来两样东西：保存什么、以什么格式保存可以自己定；反向可以和前向一样融成一个 kernel。**代价是反向公式的正确性从 PyTorch 转到了框架自己身上**：`swiglu_back` 写错一个符号，前向照样对，只有梯度错。

要不要为一个前向手写 `autograd.Function`，可以按下面的顺序问：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：要不要为一段前向手写 torch.autograd.Function
flowchart TB
    Q1{"ATen 能组合出来吗"}
    Q2{"组合写法太费吗"}
    Q3{"编译器能解决吗"}
    K["<b>用 ATen 组合</b><br/>• 反向由 derivatives.yaml 自动拼出<br/>• 不用自己测梯度"]
    C["<b>交给编译器</b><br/>• AOTAutograd 的分区器决定存什么、重算什么"]
    F["<b>手写 autograd.Function</b><br/>• 自己决定保存什么、以什么格式<br/>• 必须配 gradcheck 与数值比对测试"]
    Q1 -- "不能：外部 kernel" --> F
    Q1 -- "能" --> Q2
    Q2 -- "保存量、kernel 数都可接受" --> K
    Q2 -- "保存太多或反向 kernel 太多" --> Q3
    Q3 -- "开编译后分区器能解决" --> C
    Q3 -- "不开编译，或要换保存格式" --> F
```

**例子 1：Megatron 的 SwiGLU**。能写成 `silu` 和 `mul` 的组合（第一问「能」）；组合写法每层多存一个 224 MiB 的 `silu` 输出，反向是好几个逐元素 kernel（第二问：保存太多）；Megatron 默认不编译整个模型，而且它还想把保存的输入换成 FP8，这是分区器做不到的（第三问：不开编译，且要换保存格式）。结论：手写，也就是现在的 `SwiGLUFunction`。

**例子 2：在 torchtitan 里给 Llama 换一个激活**，比如把 `silu` 换成 [squared ReLU](# "tip: relu(x) 的平方，一些模型的 FFN 用它代替 SwiGLU 的门控。")。`torch.square(F.relu(x))` 是 ATen 组合（第一问「能」）。按 `derivatives.yaml`，`relu` 的反向用它的输出（`threshold_backward(grad, result, 0)`），`square` 落到 `pow`，反向用它的输入，两者是同一个张量，只存一份；没有门控，一层只这一份 [8192, 中间维度]，比 SwiGLU 组合写法的三份少（第二问：可接受）。结论：直接用 ATen 组合，不写反向。真要省这一份激活，打开 torchtitan 的编译，让分区器决定重算 `relu`，而不是自己维护一段手写反向。

torchtitan 打开 `torch.compile` 时情况又不同：[AOTAutograd](# "tip: torch.compile 里负责训练的一层：在 Dynamo 抓到的前向图上追踪出对应的反向图，合成一张联合图后再切成前向、反向两张图交给 Inductor。") 把前向和反向追踪成一张联合图，再由分区器决定哪些中间结果保存、哪些在反向里重算（机制见[《PyTorch 深度实践（08）：编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）。这时「存什么」由编译器决定，既不是求导规则，也不是作者。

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
3. 换成 FP8，每个元素 1 字节，再减半：一层省 224 MiB，32 层省 7 GiB。

torchtitan 的 `llama3_8b` 默认打开逐算子的选择性重计算，`silu`、`mul` 的输出都不保存，这一段的保存量又会变；第五章讲。

「一层 448 MiB」要乘上 32 层才是显存里真正叠起来的量。前向从第 1 层走到第 32 层，每层的节点都还没用过，保存的张量一层层堆上去；反向从第 32 层倒回来，每层用完就释放：

![一步训练中 SwiGLUFunction 为反向保存的字节数](/img/in-post/training-side-operators-saved-memory.svg)

**说明**：

- **峰值在前向刚结束、反向刚开始的那一刻**：bf16 保存时 32 × 448 MiB = 14 GiB，`fp8_input_store` 时 7 GiB。所以省保存量，省的是这个峰；
- 打开 `fp8_input_store` 后，反向每层先把 FP8 副本转回 bf16，那一层多出一个 448 MiB 的临时张量（图里虚线上的小尖），峰值是 7 GiB + 448 MiB，不是整 7 GiB；
- 这张图只画了 SwiGLU 一段。整层还有 attention、两个 RMSNorm、四个线性层各自保存的张量，形状都是同样的三角形，叠在一起就是第二章表里「保存的激活」那一行。

### 2. 保存的是同一块内存：原地修改会被拦下

节点保存张量时不复制数据，只记下对那个张量的引用（C++ 里是 `SavedVariable`），同时记下张量当时的**版本号**。每个张量带一个计数器 `_version`，每做一次原地修改（`add_`、`mul_`、`copy_`……）加 1。反向取用时，`SavedVariable` 比较当前版本号和保存时的版本号，不一致就报错，因为那块内存里已经不是前向用过的值了：

```python title="inplace_after_save.py：保存之后原地修改"
import torch
import torch.nn.functional as F

x = torch.tensor([1.0, -2.0], requires_grad=True)
y1 = x * 1
s = F.silu(y1) * 2
print("silu 保存时 y1._version =", y1._version)
y1.add_(1)
print("原地加 1 后 y1._version =", y1._version)
s.sum().backward()
```

同一台机器、PyTorch 2.2.2（CPU）上的输出（省略了中间几行调用栈）：

```text
silu 保存时 y1._version = 0
原地加 1 后 y1._version = 1
Traceback (most recent call last):
  ...
RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [2]], which is output 0 of AddBackward0, is at version 1; expected version 0 instead. Hint: enable anomaly detection to find the operation that failed to compute its gradient, with torch.autograd.set_detect_anomaly(True).
```

**说明**：

- 报错信息由 `torch/csrc/autograd/saved_variable.cpp` 拼出：`[torch.FloatTensor [2]]` 是被改的张量的类型和形状，`is at version 1; expected version 0` 是两个版本号（v2.14.0 的源码里，`which is output 0 of` 后面换成了前向算子的名字 `forward_op_name()`，提示改成 `set_detect_anomaly(True, check_nan=False)`）。形状往往就够定位：在 Llama 3 8B 里，`[8192, 14336]` 的 bf16 张量只可能是 FFN 中间那几个；
- 定位到具体是哪一行改的：按提示打开 `torch.autograd.set_detect_anomaly(True)` 再跑一次，反向报错时会额外打印出那个节点**前向**时的调用栈。它会让每个算子多记一份栈，只在排查时开；
- 修法是不在原张量上改：`y1 = y1 + 1` 生成新张量，或者先 `clone()`。写融合算子时同理：一个原地 kernel（如[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)里的 `fused_add_rms_norm` 原地重载）如果改写了别的节点保存的张量，训练时就会撞上这条检查，所以训练侧的融合算子通常是函数式的，输出写到新分配的张量里。

**这条检查是保存机制的另一面**：因为不复制，保存本身几乎不花时间，只占着那块显存不放；也因为不复制，任何原地写都可能破坏它。

### 3. fp8_input_store：先转 FP8 再存

开关在 `TransformerConfig.activation_func_fp8_input_store`（命令行 `--activation-func-fp8-input-store`），只对 SwiGLU 有效：

```python title="megatron/core/transformer/transformer_config.py：fp8_input_store 的检查（core_v0.18.0，节选）"
if self.activation_func_fp8_input_store:
    if self.activation_func != F.silu or not self.gated_linear_unit:
        raise ValueError("Storing activation input in FP8 is supported only for SwiGLU.")
```

![Megatron SwiGLUFunction 打开 fp8_input_store 时 ctx 保存的张量与反向的取用](/img/in-post/training-side-operators-swiglu-ctx.svg)

**说明**：

- 左上是 `linear_fc1` 的输出 `y`，也是 `SwiGLUFunction` 的输入：前一半是 gate（进 `silu`），后一半是 up（做乘数）；
- 右上是 `ctx`（节点 `SwiGLUFunctionBackward`）：`saved_tensors[0]` 是 `y.to(torch.float8_e4m3fn)` 的结果，形状不变，每个元素 1 字节；另外两个字段是普通的 Python 属性，不占显存；
- 左下是前向的输出，它交给 `linear_fc2`，由 `linear_fc2` 自己保存，和 `SwiGLUFunction` 无关；
- 右下是反向：先把 FP8 副本转回 bf16，得到一个**临时的 448 MiB 张量**，再交给 `swiglu_back`，算完就释放。

省下的 224 MiB 不是白来的，代价有三样：

1. **精度**：转换是 `input.to(torch.float8_e4m3fn)`，没有 scale，直接按数值转。e4m3fn 只有 3 位尾数，绝对值超过 448 的饱和到 448，小于 $$2^{-9}$$ 的一半变成 0。前向的输出仍由 bf16 的 `y` 算出，不受影响；受影响的是反向：`swiglu_back` 用的是量化过的 `y`，`fc1` 的梯度、再往前传的梯度都带上这份量化误差；
2. **时间**：前向多一次转换，读 448 MiB、写 224 MiB；反向再一次，读 224 MiB、写 448 MiB。按 H100 的 3.35 TB/s 估算，每次约 0.21 ms。作为对照，这一层前向的投影 GEMM 约 3.57 TFLOP，按 989 TFLOPS 算约 3.6 ms；
3. **峰值**：反向转回 bf16 的那一刻，这一层又临时多出 448 MiB。省的是「从前向留到反向」这段时间里 32 层叠在一起的量，不是任何时刻的峰值都省。

精度一项拿 7 个数看清楚。前 6 个在 PyTorch 2.2.2（CPU）上实际转换；第 7 个 470 按 v2.14.0 的转换函数推出（下面说明为什么不用 2.2.2 的结果）：

![fp8_input_store 存进 ctx 的 FP8 副本与反向取回的值](/img/in-post/training-side-operators-fp8-store-toy.svg)

**说明**：

- e4m3fn 在 1 到 2 之间只有 8 个可表示数（相邻差 0.125），2 到 4 之间相邻差 0.25，所以普通大小的数相对误差在 3% 上下，比 bf16 自己的舍入（相邻差 1/128）大一个数量级；
- 两头更糟：0.00090 小于 FP8 最小的正数 $$2^{-9} \approx 0.00195$$ 的一半，变成 0，**误差 100%**；470 超过最大值 448，饱和成 448；
- 放大到一个矩阵看：在 [64, 512] 的随机 bf16 输入（标准差 2）上，用 FP8 副本算出的 `swiglu_back` 梯度和用 bf16 输入算的相比，相对误差（Frobenius 范数之比）是 2.9%；作为对照，只把 float32 结果舍入成 bf16 带来的误差是 0.17%（同一台机器实算）。**FP8 保存把反向的误差放大了一个数量级以上**，是否可接受要看收敛实验，不是看单步数值。

**一个版本上的坑**：超出范围的值转成 `float8_e4m3fn` 时，CUDA 端一直用 `__nv_cvt_*_to_fp8(..., __NV_SATFINITE, __NV_E4M3)` 饱和到 ±448（`aten/src/ATen/native/cuda/Copy.cu`）；CPU 端的转换函数 `fp8e4m3fn_from_fp32_value` 直到 v2.13.0 才改成饱和（PR #178817），之前得到的是 NaN。在本机 PyTorch 2.2.2 上，470、500、−600 转出来都是 `nan`。所以在 CPU 上用旧版本 PyTorch 复现 FP8 保存的数值，会看到 GPU 上没有的 NaN；反过来，GPU 上饱和的值不会报任何错，只是悄悄变成 448。

TE 自己做 FP8 训练时，线性层为反向保存的输入也是 FP8，但走的是另一套：TE 的量化张量带着 scale，量化前按 scale 把数值放缩到 FP8 的范围里（scale 从哪来是第七章的内容）。`fp8_input_store` 不依赖 FP8 训练，bf16 训练也能单独打开。

### 4. 卸载到 CPU：标记与拦截

`SwiGLUFunction` 的第三个参数 `cpu_offload_input` 来自 `config.cpu_offloading and config.cpu_offloading_activations and HAVE_TE`。打开时，它给要保存的张量挂一个属性 `activation_offloading = True`，告诉卸载机制「这个可以搬到 CPU」。

这个标记只在 TE 的旧版卸载实现里被读取（环境变量 `NVTE_CPU_OFFLOAD_V1=1` 时）。TE v2.18 默认的卸载实现不看标记：它在每一层外面装一对 `saved_tensors_hooks`，拦截这一层里所有 `save_for_backward` 的张量，凡是在 GPU 上、不少于 256K 个元素、不是参数、没有标 `_TE_do_not_offload` 的，都异步搬到 CPU，反向前再搬回来。SwiGLU 的输入有 2.3 亿个元素，两种实现下都会被卸载。

代价是 [PCIe](# "tip: Peripheral Component Interconnect Express，CPU 与 GPU 之间的总线。H100 SXM 接 PCIe Gen5 x16，理论带宽单向约 64 GB/s。") 带宽：448 MiB 单向搬一次，按 PCIe Gen5 x16 理论单向 64 GB/s 算约 7.3 ms，比这一层前向的 GEMM 还长，所以卸载必须和计算重叠，Megatron 为此提供了 `cpu_offloading_double_buffering`。另外，`TransformerConfig` 不允许卸载和重计算同时打开：

```python title="megatron/core/transformer/transformer_config.py：卸载与重计算互斥（core_v0.18.0，节选）"
if self.cpu_offloading and self.recompute_granularity is not None:
    raise ValueError(
        "CPU offloading does not work when activation recomputation is enabled"
    )
```

**同一份保存的张量，有三种省法：换格式（FP8）、换位置（CPU）、不存（重算）**。前两种由算子在 `forward` 里配合（转类型、挂标记），第三种要求算子能被重放，下一章讲。

### 5. 三种省法怎么选

先把三种省法在 Llama 3 8B 一层上的账算出来。时间都按 H100 的峰值（989 TFLOPS、3.35 TB/s、PCIe Gen5 单向 64 GB/s）算，是下限：

| 省法 | 一层省多少 | 一层多花多少时间 | 32 层合计 | 别的代价 |
|---|---:|---:|---:|---|
| `fp8_input_store` | 224 MiB | 两次转换，各约 0.21 ms | 省 7 GiB，多约 13 ms | 反向梯度误差约放大一个数量级 |
| 卸载 SwiGLU 的输入到 CPU | 448 MiB | 前向、反向各搬一次，各约 7.3 ms | 省 14 GiB，前向多搬约 235 ms | 要和计算重叠；与重计算互斥 |
| 重算整个 MLP（`recompute_modules=["mlp"]`） | 至少 672 MiB（SwiGLU 输入 448 + `linear_fc2` 输入 224） | `linear_fc1`、`linear_fc2` 两个 GEMM 再跑一遍，约 2.9 ms | 省至少 21 GiB，多约 93 ms | 被重算的一段必须能重放（第五章） |

Table: 三种省法在 Llama 3 8B 一层上的账（8192 个 token，H100 峰值估算）

重算一栏的算式：`linear_fc1` 是 2 × 8192 × 4096 × 28672 ≈ 1.92 TFLOP，`linear_fc2` 是 2 × 8192 × 14336 × 4096 ≈ 0.96 TFLOP，合计 2.89 TFLOP，按 989 TFLOPS 约 2.9 ms。作为对照，一层前向的投影 GEMM 约 3.57 TFLOP，前向加反向约 3 倍，32 层约 343 TFLOP，理想情况下约 347 ms。

**例子 1：差 5 GiB**。Megatron-LM，8 卡，显存分析显示峰值比 80 GB 多了约 5 GiB。

1. `fp8_input_store` 省 7 GiB，够；时间多约 13 ms，约占一步计算的 4%；
2. 卸载能省 14 GiB，但前向要搬 235 ms，而 32 层前向的 GEMM 只有约 116 ms（347 ms 的三分之一），盖不住；
3. 重算 MLP 省得最多，但多 93 ms，约 27%。

结论：先开 `fp8_input_store`，再用一次几千步的收敛对比确认损失曲线和 bf16 保存重合；曲线分开了，改成重算。

**例子 2：差 12 GiB**。同样的配置，换成序列长 16384，激活翻倍。

1. 序列翻倍，每层的 SwiGLU 输入变成 896 MiB，`fp8_input_store` 每层省 448 MiB，32 层省 14 GiB，够；时间也翻倍，约 27 ms，比例仍是 4%；
2. 但第 1 条的精度风险不变，而重算 MLP 在序列加倍后省 42 GiB 以上、多约 186 ms（GEMM 量也翻倍），只占一步的 27%，比例不变；
3. 卸载在序列加倍后要搬的量和计算量同比增长，仍然盖不住。

结论：两条路都可行，选哪条取决于精度实验。**判断顺序是：先算每种省法能省多少（够不够），再算它多花的时间占一步的比例，最后看有没有精度或互斥的约束**；不要凭「重计算慢」「FP8 不准」的印象直接选。

### 6. 练习：在 CPU 上打印保存的张量

下面的脚本用 `torch.autograd.graph.saved_tensors_hooks` 记下每个被保存的张量，对比 `nn.RMSNorm`、逐元素写法的 SwiGLU、照 Megatron 写的 `SwiGLUFunction`（bf16 与 FP8 两种保存）。在 PyTorch 2.4 及以上的 CPU 上就能跑（`nn.RMSNorm` 从 2.4 起才有），形状缩小到 8 个 token：

```python title="saved_tensors.py：打印各写法为反向保存的张量"
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.graph import saved_tensors_hooks


def report(title, fn):
    records = []

    def pack(t):
        records.append((tuple(t.shape), t.dtype, t.numel() * t.element_size()))
        return t

    def unpack(t):
        return t

    with saved_tensors_hooks(pack, unpack):
        out = fn()
    print(f"== {title}")
    for shape, dtype, nbytes in records:
        print(f"  {str(shape):<14} {str(dtype):<22} {nbytes:>8} B")
    print(f"  合计 {sum(r[2] for r in records)} B")
    return out


class SwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, fp8_input_store):
        y_for_backward = y.to(torch.float8_e4m3fn) if fp8_input_store else y
        ctx.save_for_backward(y_for_backward)
        ctx.ori_input_dtype = y.dtype
        ctx.fp8_input_store = fp8_input_store
        y1, y2 = torch.chunk(y, 2, -1)
        return F.silu(y1) * y2

    @staticmethod
    def backward(ctx, g):
        (y,) = ctx.saved_tensors
        y = y.to(ctx.ori_input_dtype) if ctx.fp8_input_store else y
        y1, y2 = torch.chunk(y, 2, -1)
        s = torch.sigmoid(y1)
        dy1 = g * s * (1 + y1 * (1 - s)) * y2
        dy2 = g * F.silu(y1)
        return torch.cat((dy1, dy2), -1), None


torch.manual_seed(0)
tokens, hidden, ffn = 8, 16, 32
x = torch.randn(tokens, hidden, dtype=torch.bfloat16, requires_grad=True)
h1 = torch.randn(tokens, ffn, dtype=torch.bfloat16, requires_grad=True)
h3 = torch.randn(tokens, ffn, dtype=torch.bfloat16, requires_grad=True)
y = torch.cat((h1, h3), -1).detach().requires_grad_()

norm = nn.RMSNorm(hidden, eps=1e-5, dtype=torch.bfloat16)
report("nn.RMSNorm", lambda: norm(x))
report("逐元素写法 F.silu(h1) * h3", lambda: F.silu(h1) * h3)
report("SwiGLUFunction，bf16 保存", lambda: SwiGLUFunction.apply(y, False))
out = report("SwiGLUFunction，FP8 保存", lambda: SwiGLUFunction.apply(y, True))
out.sum().backward()
print("反向跑通，y.grad 的形状", tuple(y.grad.shape))
```

**说明**：

- 三种 SwiGLU 写法的合计字节数之比，就是上一节表里 672 : 448 : 224 的缩小版；
- `nn.RMSNorm` 在 CPU 上看到的不是第三章那三个张量。CPU 没有为 `_fused_rms_norm` 注册专门的 kernel，调用落到 `CompositeImplicitAutograd` 键上的组合实现 `rms_norm_composite`：转 float32、平方、求均值、`rsqrt`、两次乘法，每个原语按自己的求导规则保存张量。把脚本搬到 CUDA 上（张量加 `device="cuda"`），保存的就是 `FusedRmsNormBackward0` 的 `input`、`weight`、`rstd`。同一个算子、同一行模型代码，**保存什么取决于这次调用落到了哪个实现上**。

## 五、重计算：被重算的一段要能重放

> **重计算让一段前向在反向时再跑一遍，凭什么第二遍和第一遍得到同样的结果？[^q3]**

### 1. 两种重计算的粒度

**重计算**（activation checkpointing）是拿时间换显存：前向时某一段只留下它的输入，中间结果不存；反向走到这一段时，用留下的输入把这一段的前向再跑一遍，重新得到中间结果，再接着做反向。拿第三章的玩具图说，把 `s = silu(y1) * y2` 整段包起来重算，前向只存 `y1`、`y2`，`MulBackward0` 要的 `h` 在反向时由 `silu(y1)` 再算一次。代价是多一次前向的计算；省下的是这一段所有中间结果从前向活到反向的那段显存。

两种做法都支持重计算，切的粒度不同。torchtitan 的 `llama3_8b` 默认是 `SelectiveAC`，按**算子**决定存还是重算：

```python title="torchtitan/distributed/activation_checkpoint.py：SelectiveAC 的逐算子策略（v0.3.0，节选）"
def wrapped_policy(ctx, func, *args, **kwargs) -> CheckpointPolicy:
    mode = "recompute" if ctx.is_recompute else "forward"
    mm_count_key = f"{mode}_mm_count"

    if func in mm_ops:
        ...
        meta[mm_count_key] += 1

    # Save all compute/comm ops, except every second mm/linear.
    if func in save_ops:
        # !ref every-second +1
        if func in mm_ops and meta[mm_count_key] % 2 == 0:
            return CheckpointPolicy.PREFER_RECOMPUTE
        return CheckpointPolicy.MUST_SAVE
    # !ref default-recompute
    return CheckpointPolicy.PREFER_RECOMPUTE
```

节选省略了 GPU 到 CPU 拷贝必须保存、按权重形状强制重算两个分支（后者默认只针对 MoE 的 router）。

**说明**：

- `save_ops` 是一张算子表：矩阵乘、各种 attention（包括 FlexAttention）、`aten.max`、`topk`，以及 reduce-scatter、all-to-all 这类通信。它们的输出贵，默认保存；
- 矩阵乘按出现顺序计数，[每逢偶数个就改成重算](#every-second)。Llama 3 8B 一层依次是 `wqkv`、`wo`、`w1`、`w3`、`w2` 五个矩阵乘，保存第 1、3、5 个（`wqkv`、`w1`、`w2`）的输出，重算 `wo` 和 `w3`；
- 不在表里的算子[一律重算](#default-recompute)：RMSNorm、RoPE、`silu`、`mul` 的输出都不保存。按这张表推下去（未用显存分析实测），第四章表里逐元素写法的 672 MiB，在默认配置下变成了「只存 `w1(x)` 这一份 224 MiB，反向时重算 `w3` 的矩阵乘、`silu` 和 `mul`」。

![torchtitan SelectiveAC 对 Llama 3 8B 一层中每个算子的决定](/img/in-post/training-side-operators-selective-ac.svg)

**说明**：

- 矩阵乘的计数器每层重新开始：`_get_custom_policy()` 在每次进入一层的 checkpoint 时新建 `meta`，所以 32 层每层都是第 1、3、5 个保存，不会因为一层 5 个（奇数）而在层与层之间错开；
- 存哪个、重算哪个，看的是「重算一次花多少」：矩阵乘和 attention 是 $$O(n \cdot d^2)$$、$$O(n^2 d)$$ 的计算，重算贵；RMSNorm、RoPE、`silu`、`mul` 是逐元素或按行规约，重算只是把输入再读一遍，便宜。每隔一个矩阵乘重算一个，是在两者之间取中；
- 一层约 512 MiB 是按这张表估的（层输入加四个保存的输出，未计 attention 的 logsumexp 等小张量），32 层约 16 GiB，就是第二章显存表里激活那一行。
Megatron-LM 按**模块**切：`recompute_granularity` 为 `full` 时整层重算；为 `selective` 时只重算 `recompute_modules` 列出的子模块，默认 `["core_attn"]`，还可以选 `"mlp"`、`"layernorm"`、`"moe_act"` 等。

| 对比项 | torchtitan `SelectiveAC` | Megatron-LM `recompute_granularity="selective"` |
|---|---|---|
| 决定单位 | 单个 ATen 算子 | 子模块（`core_attn`、`mlp`……） |
| 默认重算什么 | 不在保存表里的算子，以及每第二个矩阵乘 | `core_attn` |
| 实现 | `torch.utils.checkpoint` 加 `create_selective_checkpoint_contexts` | Megatron 自己的 `CheckpointFunction`；FP8 时用 TE 的 `checkpoint` |
| 随机数状态 | `preserve_rng_state=True`：存取 CPU 与 CUDA 的 RNG 状态 | 另存 RNG tracker 里的所有命名状态 |

Table: 两种做法的重计算粒度

粒度怎么选，还是算账。以 torchtitan、Llama 3 8B、seq 8192 为例，三档的保存量和多出的计算（只算投影 GEMM，一层前向 3.57 TFLOP）：

| 档位 | 一层保存 | 32 层 | 反向前多算的投影 GEMM（一层） |
|---|---:|---:|---:|
| 不重算 | 远多于 512 MiB（只 SwiGLU 一段就 672 MiB） | 21 GiB 以上 | 0 |
| `SelectiveAC`（默认） | 约 512 MiB | 约 16 GiB | `wo` 0.27 + `w3` 0.96 = 1.24 TFLOP |
| `FullAC`：整层重算 | 只存层输入 64 MiB | 2 GiB | 整层前向 3.57 TFLOP |

Table: torchtitan 三档重计算在 Llama 3 8B 一层上的账（8192 个 token，估算）

**例子**：每卡 80 GB，模型状态占 16.1 GB（第二章）。`SelectiveAC` 下激活约 16 GiB，加上 FSDP 临时拼出的整层 bf16 权重、通信缓冲和碎片，还有充足余量，用默认值；把序列加到 32768，激活按 token 数线性变成约 64 GiB，加上模型状态就超过 80 GB，这时改用 `FullAC`：激活降到 8 GiB，代价是每层前向的投影 GEMM 全部多算一遍，一步的 GEMM 量从约 3 倍前向变成约 4 倍前向，多约 33%。

### 2. 随机数状态的保存与恢复

重算要和第一遍一致，前提是这一段里的每个算子对同样的输入给出同样的输出。确定性的算子（GEMM、RMSNorm、`silu`）自然满足；**随机算子**（dropout、带随机的路由）要求第二遍消耗的随机数和第一遍一样，也就是重算开始时 RNG 状态要回到第一遍开始时的值。

Megatron-LM 的随机数有多个来源：张量并行组内各卡的 dropout 应该不同，数据并行组之间对应的卡应该相同。它用 `CudaRNGStatesTracker` 管理几个**命名的** CUDA RNG 状态，由 `model_parallel_cuda_manual_seed` 播种：

| 名字 | 种子 | 用在哪里 |
|---|---|---|
| `data-parallel-rng` | `seed`，同时也是默认 CUDA 状态的种子 | 张量并行区域之外的随机算子 |
| `model-parallel-rng` | `seed + 2718 + tp_rank` | 张量并行区域里的随机算子，如 attention dropout；`fork()` 的默认名字 |
| `expert-parallel-rng` | `seed + 1024 + 100 × ep_rank + etp_rank` | MoE 专家层 |

Table: Megatron-LM 的 RNG tracker 里的三个命名状态

张量并行为 2 时，两张卡上的 tracker 长这样（`seed` 取 Megatron 的默认值 1234）：

![张量并行为 2 时两张卡上的 RNG tracker 与 ctx.rng_states](/img/in-post/training-side-operators-rng-tracker.svg)

**说明**：

- 一个 CUDA RNG 状态只有 16 字节：8 字节种子加 8 字节 offset（`CUDAGeneratorImpl::get_state`）。CUDA 上的随机数用 [Philox](# "tip: 一种基于计数器的随机数生成器：给定种子和计数器（offset）就能直接算出对应位置的随机数，不需要按顺序生成。") 生成，每消耗一批随机数，offset 往前推；**把 16 字节存下、再写回去，后面生成的随机数就和当时一模一样**。CPU 生成器是梅森旋转，状态 5056 字节；
- `model-parallel-rng` 的种子是 `seed + 2718 + tp_rank`，两张卡差 1：张量并行把同一层的 attention 头切到两张卡上，各卡 dropout 掉的位置应该互相独立；`data-parallel-rng` 两张卡相同，用在张量并行区域之外、各卡持有完整副本的张量上，两张卡必须丢掉同样的位置，否则副本就不一致了；
- 下方的 `ctx.rng_states` 就是 `CheckpointFunction.forward` 里 `_get_all_rng_states()` 的返回值，三样都存，重算前用 `_set_all_rng_states` 写回。

`tracker.fork(name)` 是一个上下文管理器：进入时把当前 CUDA 状态换成 `name` 对应的状态，退出时把消耗过的状态写回 `states_[name]`，再换回原来的状态。重计算的 `CheckpointFunction` 在这之上存取全部状态：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：CheckpointFunction 怎样让重算消耗同样的随机数（某一层带 dropout）
flowchart TB
    F1["<b>前向：CheckpointFunction.forward</b><br/>• _get_all_rng_states() 存下 CPU、CUDA、tracker 三类状态<br/>• 此刻 model-parallel-rng 为 S0，存进 ctx.rng_states<br/>• no_grad 下跑这一层，dropout 消耗随机数，状态变成 S1<br/>• 只 save_for_backward 这一层的输入"]
    F2["<b>后面的层继续前向、反向</b><br/>• model-parallel-rng 一路前进到 S5"]
    B1["<b>反向到这一层：CheckpointFunction.backward</b><br/>• _fork_rng() 先记下当前全部状态（S5）<br/>• _set_all_rng_states(*ctx.rng_states)：回到 S0<br/>• enable_grad 下再跑一遍这一层，dropout 掩码与第一遍相同"]
    B2["<b>退出 _fork_rng</b><br/>• 恢复成 S5，后面的层不受影响<br/>• 对重算出的输出调用 torch.autograd.backward"]
    F1 -- "这一层的输出交给下一层" --> F2
    F2 -- "梯度传回这一层" --> B1
    B1 -- "重算结束" --> B2
```

**说明**：

- 只恢复默认的 CUDA 状态不够：dropout 在 `fork()` 里用的是 tracker 里的命名状态，所以 `CheckpointFunction` 的文档字符串写明，它相对 `torch.utils.checkpoint` 的改动之一就是把 tracker 的状态也一起存取；
- 状态是**值**的拷贝，存一次只是几个小张量，代价可以忽略；真正的约束在接口上：**一个随机算子必须从 tracker 取随机数**，自己另建 `torch.Generator` 的算子，重算时不会被恢复，两遍的掩码就会不同，梯度静默出错；
- Llama 3 的预训练不用 dropout，Megatron 的示例脚本显式写了 `--attention-dropout 0.0 --hidden-dropout 0.0`，这套机制对它是空转。但 `TransformerConfig` 里两者的默认值是 0.1，忘了改就会走到这里。

不恢复随机数状态会怎样，可以在 CPU 上用 `torch.utils.checkpoint` 直接看到。下面一段「矩阵乘 + dropout」被重算，第一遍前向之后，后面的层又消耗了随机数（用 `manual_seed(123)` 模拟）：

```python title="recompute_rng.py：重算时恢复与不恢复 RNG 状态"
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

torch.manual_seed(0)
w = torch.randn(8, 8, requires_grad=True)
x = torch.randn(4, 8)


def block(x):
    return F.dropout(x @ w, p=0.5, training=True)


def grad_of_w(recompute, preserve_rng_state=True):
    w.grad = None
    torch.manual_seed(42)
    if recompute:
        out = checkpoint(block, x, use_reentrant=False,
                         preserve_rng_state=preserve_rng_state)
    else:
        out = block(x)
    torch.manual_seed(123)          # 后面的层又用了随机数
    out.sum().backward()
    return w.grad.clone()


ref = grad_of_w(recompute=False)
print("恢复 RNG 状态：", (grad_of_w(True, True) - ref).abs().max().item())
print("不恢复 RNG 状态：", (grad_of_w(True, False) - ref).abs().max().item())
```

在 Intel Mac、PyTorch 2.2.2（CPU）上的输出：

```text
恢复 RNG 状态： 0.0
不恢复 RNG 状态： 6.444975852966309
```

**说明**：

- 恢复状态时，重算出的 dropout 掩码与第一遍相同，`w` 的梯度和不重算时逐位相等；
- 不恢复时，重算用的是「后面的层用过之后」的状态，掩码换了一批，梯度最大差 6.44，而正确的 `w.grad` 绝对值最大也才 7.82（同一脚本另打印得到）。**程序不报错，损失照样能算出来**，只是梯度对应的是另一个掩码下的网络。这类错误只能靠这样的对照测试发现：同一个种子，开、关重计算各跑一次，比较梯度。

TE 有自己的 `CudaRNGStatesTracker`，Megatron 包了一层叫 `TECudaRNGStatesTracker`，用 `--te-rng-tracker` 打开。它的状态能被 CUDA Graph 安全地捕获，`arguments.py` 在开 CUDA Graph 时会自动打开它。torchtitan 这边用的是 `torch.utils.checkpoint` 的 `preserve_rng_state=True`，存取的是 CPU 和当前设备的默认 RNG 状态，没有命名状态的概念。

### 3. FP8 scale 的暂存

FP8 训练还多一样要重放的东西。TE 的 delayed scaling（第七章）在每一步前向结束、退出 FP8 上下文时更新 scale；重算发生在反向里，那时 scale 已经是更新后的值。用新 scale 重新量化，第二遍的 FP8 输入就和第一遍不同。

TE 在 `TransformerEngineBaseModule.prepare_forward` 里处理这件事：

1. 第一遍前向，且处于重计算区域内：`copy_forward_fp8_meta_tensors_for_recompute` 把当时的 `amax_history` 和 `scale` 各复制一份，放进一个队列；
2. 第二遍前向（重算）：`get_old_fp8_meta_tensors_for_recompute` 先把更新后的值另存，再从队列取出第一遍的副本，写回模块；
3. 重算结束（`end_forward`）：`restore_fp8_meta_tensors` 把更新后的值写回去。

所以 Megatron-LM 在打开 FP8 时不用自己的 `CheckpointFunction`，而用 TE 的 `checkpoint`（经 `te_checkpoint` 调用）：只有 TE 知道哪段前向处在「第二遍」，要换回旧 scale。**能被重放，不只是随机数的事；任何在两遍前向之间会变的状态都要暂存**。

{% include anim.html name="training-side-operators-recompute-state-steps" title="重计算前后 RNG 状态与 FP8 scale 暂存、换回、恢复的逐步演示（只画一个 RNG 状态和一个 scale）" %}

## 六、融合优化器与三级回退

> **Megatron-LM 的优化器为什么在三个库之间回退？退到最后一级会失去什么？[^q4]**

### 1. 一次 step 的访存与 kernel 数

AdamW 每一步对每个参数做的事，在 PyTorch 的逐参数实现 `_single_tensor_adam` 里是 8 个逐元素运算：

1. 权重衰减：`param.mul_(1 - lr * weight_decay)`；
2. 一阶矩：`exp_avg.lerp_(grad, 1 - beta1)`；
3. 二阶矩：`exp_avg_sq.mul_(beta2)`；
4. 二阶矩：`.addcmul_(grad, grad, value=1 - beta2)`；
5. 分母：`exp_avg_sq.sqrt()`；
6. 分母：除以偏差修正项；
7. 分母：`.add_(eps)`；
8. 更新：`param.addcdiv_(exp_avg, denom, value=-step_size)`。

写成公式，第 $$t$$ 步（$$g$$ 是梯度，$$\eta$$ 是学习率，$$\lambda$$ 是权重衰减）：

$$
m \leftarrow \beta_1 m + (1-\beta_1) g, \quad
v \leftarrow \beta_2 v + (1-\beta_2) g^2, \quad
p \leftarrow p(1 - \eta\lambda) - \eta \frac{m / (1-\beta_1^t)}{\sqrt{v / (1-\beta_2^t)} + \epsilon}
$$

$$m$$、$$v$$ 就是 `exp_avg`、`exp_avg_sq`。拿两个参数手算第一步：$$p = [1.0, -0.5]$$，$$g = [0.2, -0.01]$$，用 torchtitan 的学习率 $$\eta = 3 \times 10^{-4}$$、Megatron 示例脚本的 $$\beta_1 = 0.9$$、$$\beta_2 = 0.95$$、$$\lambda = 0.1$$：

| 量 | 第 0 个参数 | 第 1 个参数 |
|---|---:|---:|
| $$m = 0.1 g$$ | 0.02 | −0.001 |
| $$v = 0.05 g^2$$ | 0.002 | 0.000005 |
| 偏差修正后 $$m/(1-0.9)$$、$$\sqrt{v/(1-0.95)}$$ | 0.2、0.2 | −0.01、0.01 |
| 权重衰减后 $$p(1 - 3 \times 10^{-5})$$ | 0.99997 | −0.499985 |
| 更新量 $$-\eta \cdot \hat m / \sqrt{\hat v}$$ | −0.0003 | +0.0003 |
| 新的 $$p$$ | 0.99967 | −0.499685 |

Table: AdamW 第一步的手算（与 PyTorch 2.2.2 for-loop、foreach 两种实现的结果一致）

**说明**：

- 第一步时偏差修正正好把 $$\hat m / \sqrt{\hat v}$$ 变成 $$g / |g|$$，两个参数的梯度差 20 倍，**更新量都是 $$\eta$$ = 0.0003**。Adam 的更新量由学习率定尺度，不随梯度大小变化，这一点马上会用到；
- `exp_avg`、`exp_avg_sq` 各和参数一样大，所以优化器状态是参数的两倍；它们跨步累积，丢了就要从 0 重新估计，这就是它们必须进 checkpoint 的原因。

每个运算是一次 kernel 启动，读写一遍整块张量。PyTorch 的 `torch.optim.AdamW` 有三种实现，差别就在这 8 步怎样落到 kernel 上：

| 实现 | 怎样执行 | kernel 启动 | 每个参数的显存读写 |
|---|---|---|---|
| `for-loop` | 对每个参数张量依次做 8 个运算 | 8 × 参数张量数 | 20 次，80 字节 |
| `foreach` | 8 个 `torch._foreach_*` 运算，每个一次处理一组张量 | 8 个运算，每个按块分批 | 20 次，80 字节 |
| `fused` | 一次 `torch._fused_adamw_`，8 步在一个 kernel 里做完 | 1 个运算，按块分批 | 7 次，28 字节 |

Table: torch.optim.AdamW 三种实现的 kernel 数与访存（参数、梯度、两个矩都是 float32）

**说明**：

- 读写次数按「每个运算读、写一遍它碰到的整块张量」数：`addcmul_` 读 `exp_avg_sq` 与 `grad`、写 `exp_avg_sq` 算 3 次，`addcdiv_` 读 `param`、`exp_avg`、分母，写 `param` 算 4 次，8 个运算合计 20 次。fused 只读一遍参数、梯度、两个矩，写回参数和两个矩，共 7 次；
- 「按块分批」是 CUDA 端 `multi_tensor_apply` 的做法：每个张量切成 65536 个元素一块，一次 kernel 启动最多装 320 块（用 CUDA 13 构建时 2240 块），装满就启动一次。所以 fused 不是字面上的「一个 kernel」，而是一次调用、按块数分批启动；
- 算一下例子：Llama 3 8B 共 8,030,261,248 个参数、227 个参数张量（每层 7 个，乘 32 层，再加嵌入、最后的归一化和输出层）。假设 8 卡 FSDP，每卡约 10.04 亿个参数：for-loop 每步读写约 80 GB，按 3.35 TB/s 约 24 ms，启动 8 × 227 = 1816 次 kernel；fused 读写约 28 GB，约 8.4 ms。

这 28 字节、80 字节读写的对象长什么样，看一个参数在一张卡上的样子。torchtitan 8 卡 FSDP2 时的 `w1`：

![torchtitan FSDP2 八卡时 w1 在 GPU 0 上的参数、梯度与优化器状态](/img/in-post/training-side-operators-optim-state.svg)

**说明**：

- 常驻的四份都是 [1792, 4096] 的 float32 分片，优化器只碰这四份：`_fused_adamw_` 读参数、梯度、两个矩（16 字节），写回参数、两个矩（12 字节），就是上表的 28 字节；
- 虚线框里的 bf16 完整权重和梯度只在算这一层时存在，由 FSDP 的 all-gather 和 reduce-scatter 管，不归优化器；
- 按块分批落到这个例子上：`w1` 的分片 1792 × 4096 = 7,340,032 个元素，正好 112 块。`_fused_adamw_` 一次处理参数、梯度、两个矩 4 个列表（深度 4），按 `MultiTensorApply.cuh` 的表，用 CUDA 12 构建时一次启动最多装 36 个张量、320 块。把 Llama 3 8B 在 GPU 0 上的 227 个分片按这两条上限装车（模拟 `multi_tensor_apply_for_fused_optimizer` 的循环），共 15,381 块、**49 次启动**；用 CUDA 13 构建时上限是 252 个张量、2240 块，7 次。for-loop 是 1816 次。

**为什么参数要用 float32 存**：上面手算的更新量是 0.0003。bf16 只有 8 位有效位，1.0 附近相邻两个可表示数差 1/128 ≈ 0.0078，0.0003 不到它的一半：

![bf16 在 1.0 附近的可表示数与一次 -0.0003 的更新](/img/in-post/training-side-operators-bf16-update.svg)

在 PyTorch 2.2.2（CPU）上实算：bf16 的 1.0 减 0.0003，结果是 1.0；连续减 100 次仍是 1.0；float32 减 100 次是 0.9700。Adam 的更新量约等于学习率，而学习率通常在 $$10^{-4}$$ 量级，参数却在 $$10^{-2}$$ 到 1 的量级，**参数直接用 bf16 存，大部分更新会被舍入掉，训练看起来在跑、参数却不动**。所以混合精度训练的标准做法是：算用 bf16，参数、两个矩用 float32 存，每步更新 float32 的那份，再转成 bf16 给下一次前向。torchtitan 是参数本身就以 float32 存、FSDP 在 all-gather 时转 bf16；Megatron-LM 的模型参数是 bf16，分布式优化器给自己负责的分片另建一份 float32 的 main param（`distrib_optimizer.py` 里 `shard_model_param.clone().float()`），更新完再拷回 bf16。

梯度也有同样的问题，出在梯度累加上。Megatron-LM 每个参数有一块 `main_grad` 缓冲区，反向后的 hook 里执行 `param.main_grad.add_(param.grad.data)`，16 个 micro-batch 的梯度依次加进去；缓冲区的类型由 `grad_reduce_in_fp32` 决定，bf16 训练默认打开（`accumulate_allreduce_grads_in_fp32`），示例脚本却加了 `--grad-reduce-in-bf16`，累加和跨卡归约都用 bf16。拿 16 份随机梯度（每份 100 万个元素，标准差 $$10^{-3}$$）在 CPU 上试：

| 累加方式 | 相对误差 |
|---|---:|
| float32 缓冲区 | $$7.7 \times 10^{-8}$$ |
| 每份梯度舍入成 bf16，再用 float64 求和 | 0.17% |
| bf16 缓冲区逐份累加 | 0.53% |

Table: 16 个 micro-batch 的梯度在不同缓冲区里累加的误差（PyTorch 2.2.2 CPU 实算）

**说明**：bf16 累加的误差是单次舍入的 3 倍，因为每加一次就舍入一次，和越大、每次被舍掉的越多。示例脚本接受这份误差，换来的是梯度缓冲区和跨卡通信的量都减半（每个参数 2 字节而不是 4 字节）。这是一个训练配方上的取舍，不是默认行为：看到 `--grad-reduce-in-bf16` 要知道它改了累加精度。

`_fused_adam` 在调用 kernel 之前先做一件事：把参数、梯度、两个矩、步数按（设备，数据类型）分组，每组调用一次 `torch._fused_adamw_`。同一组里的张量必须在同一个设备上，这也是 `native_functions.yaml` 里这个算子的注释写明的约束。

### 2. torchtitan：默认就是 fused

torchtitan 的 `OptimizersContainer.Config.implementation` 默认 `"fused"`，构造优化器时转成 PyTorch 的参数：

```python title="torchtitan/components/optimizer/optimizer.py：_build_impl_kwargs（v0.3.0，节选）"
fused = config.implementation in ("fused", "fused_opt_states_bf16")
return {
    "fused": fused,
    "foreach": config.implementation == "foreach",
}
```

显式写 `fused=True` 这一步不能省：PyTorch 的 `adam.py` 在 `fused` 和 `foreach` 都没指定时默认用 `foreach`，注释写的理由是「给 fused 实现留出磨合时间，再让它成为默认值，即使它通常更快」。

### 3. Megatron-LM：TE → Apex → PyTorch

Megatron-LM 的选择发生在 `import` 时：

```python title="megatron/core/optimizer/__init__.py：优化器的三级回退（core_v0.18.0，节选）"
try:
    from transformer_engine.pytorch.optimizers import FusedAdam as Adam
    from transformer_engine.pytorch.optimizers import FusedSGD as SGD

    USING_PYTORCH_OPTIMIZER = False
except ImportError:
    try:
        from apex.optimizers import FusedAdam as Adam
        from apex.optimizers import FusedSGD as SGD

        USING_PYTORCH_OPTIMIZER = False
    except ImportError:
        warnings.warn(
            f'Transformer Engine and Apex are not installed. '
            f'Falling back to Torch optimizers.'
        )

        # Apex's FusedAdam is a drop-in replacement for torch's AdamW.
        from torch.optim import SGD
        from torch.optim import AdamW as Adam

        USING_PYTORCH_OPTIMIZER = True
```

节选省略了注释后面指向 Apex 源码的链接和一行 pylint 指令；`warnings.warn` 的字符串在源码里是一行，这里拆成两段。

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
- 前两级把 AdamW 当成 `adam_w_mode` 参数传进去，最后一级改用不同的类（`torch.optim.AdamW` 或 `torch.optim.Adam`），构造参数也不同，`_get_megatron_optimizer_based_on_param_groups` 里靠 `USING_PYTORCH_OPTIMIZER` 分两路；
- 退到最后一级，失去的不只是「融合」：Megatron 构造 `torch.optim.AdamW` 时没有传 `fused`，PyTorch 默认用 `foreach`，访存量是 fused 的 80 / 28 倍；`--use-precision-aware-optimizer`（把两个矩存成 bf16 等）只有 TE 的 `FusedAdam` 支持，`OptimizerConfig` 在校验时导入 TE，导入失败直接抛 `RuntimeError`；
- 回退只留一条 `warnings.warn`，日志里不会每步写明用的是哪个实现。「线上这次训练用的是哪个优化器 kernel」要靠环境里装了什么来推断。这种「按导入是否成功回退」和 vLLM 的「按能力声明逐个检查」是两种不同的选择层，对比见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

**排查：这次训练到底用了哪个 Adam**。症状通常是换了一个镜像之后，每步时间变长了几十毫秒，或者打开 `--use-precision-aware-optimizer` 时启动就报错。按下面的顺序查：

1. 搜启动日志里的 `Transformer Engine and Apex are not installed. Falling back to Torch optimizers.`：有这一行，就是退到了最后一级；
2. 在训练进程里直接看：`megatron.core.optimizer.USING_PYTORCH_OPTIMIZER` 为 `True` 表示 PyTorch 那一级；`get_megatron_optimizer` 返回的是 `ChainedOptimizer`，它的 `chained_optimizers` 里每一个都有 `.optimizer` 属性，`type(...)` 打出来是 `transformer_engine.pytorch.optimizers.FusedAdam`、`apex.optimizers.FusedAdam` 还是 `torch.optim.AdamW`，一眼可见；
3. 在 profiler 的 kernel 列表里数优化器那一段的启动次数：融合实现是一个运算按块分批的少数几次启动（PyTorch 的 `_fused_adamw_` 在本文的例子里是 49 次）；foreach 是 8 个运算各自一串，次数约是它的 8 倍。

修法是在镜像里装上 TE（或 Apex），而不是在代码里绕过：回退链本身没有错，错的是环境和预期不一致。

### 4. DTensor 对算子的要求

torchtitan 用 FSDP2 时，参数是 [DTensor](# "tip: PyTorch 的分布式张量：一个逻辑张量加上它在设备网格上的放置方式（Shard、Replicate）。")：优化器拿到的是各卡上的分片。对 DTensor 调用任何算子，PyTorch 都要先查这个算子的**分片策略**：输入怎样分布时可以直接在本地分片上算、输出又是怎样分布。没有注册策略的算子直接报错（`_sharding_prop.py`：「Operator ... does not have a sharding strategy registered.」）。

本文涉及的两个算子都注册了：

- `_fused_adamw_` 列在 `_pointwise_ops.py` 的逐元素算子表里：参数、梯度、两个矩分片方式相同时，各卡在本地分片上更新，不需要通信；
- `_fused_rms_norm` 在 `_math_ops.py` 里有专门的策略：只能沿归一化维度之外的维度（token 维）切，`weight` 必须是完整副本（`Replicate`）。torchtitan 的张量并行对 RMSNorm 用序列并行，沿的正是 token 维。

为什么 RMSNorm 不能沿隐藏维切，拿[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)里那一行 `x = [1, 2, 3, 4]` 看：完整一行的平方均值是 (1 + 4 + 9 + 16) / 4 = 7.5；如果沿隐藏维切成两片，GPU 0 拿到 [1, 2]、GPU 1 拿到 [3, 4]，各自在本地算出 2.5 和 12.5，缩放系数一个偏大、一个偏小，结果全错。**规约所沿的那一维不能切**，除非先做一次跨卡归约。沿 token 维切就没有这个问题：每一行完整地在一张卡上。

一个自定义的训练算子（比如把 Megatron 的 SwiGLU 注册成 `torch.library` 算子给 torchtitan 用）没有现成策略，第一次用 DTensor 调用就会报上面那条错。PyTorch v2.14.0 给了一个实验性的接口 `torch.distributed.tensor.experimental.register_sharding`，它的文档字符串里正好有一个同类的例子：

```python title="torch/distributed/tensor/experimental/_register_sharding.py：register_sharding 文档中的例子（v2.14.0）"
@register_sharding(aten._softmax.default)
def custom_softmax_sharding(x, dim, half_to_float):
    softmax_dim = dim if dim >= 0 else dim + x.ndim
    acceptable_shardings = []

    all_replicate = ([Replicate()], [Replicate(), None, None])
    acceptable_shardings.append(all_replicate)

    for sharding_dim in range(x.ndim):
        if sharding_dim != softmax_dim:
            all_sharded = (
                [Shard(sharding_dim)],
                [Shard(sharding_dim), None, None],
            )
            acceptable_shardings.append(all_sharded)

    return acceptable_shardings
```

**说明**：

- 函数返回一组「（输出的放置方式，输入的放置方式）」，`None` 对应非张量参数。这里列了两种：全部复制；沿 softmax 之外的任意一维切，输出也沿同一维切。softmax 沿 `dim` 规约，所以 `dim` 不在可切之列，道理和 RMSNorm 一样；
- 换成 SwiGLU：输入 [token, 2 × 中间维度]，前一半 gate、后一半 up，最后一维要先 `chunk` 成两半再逐元素相乘。沿 token 维切可以；按 [gate | up] 连续排列时沿最后一维切，一张卡上拿到的可能全是 gate，没有对应的 up，所以最后一维同样不在可切之列。写出来就是上面这个函数把 `softmax_dim` 换成最后一维。

**一个新的训练算子要进 torchtitan 这样的原生栈，除了前向、反向，还要有 DTensor 的分片策略**。分布式这一层的细节见[《PyTorch 深度实践（10）：分布式 PyTorch》](/pytorch-distributed-training.html)。

## 七、FP8 训练：有状态的算子契约

> **TE 的 FP8 scale 为什么要进 checkpoint，不存会怎样？[^q5]**

### 1. delayed scaling：用历史的 amax 定这一步的 scale

FP8 能表示的范围很窄（e4m3 最大 448），张量要先乘一个 scale 放缩到这个范围里再量化。scale 怎么定，TE 有几种配方；Megatron-LM 的 `fp8_recipe` 默认 `"delayed"`，即 delayed scaling：**这一步量化用的 scale，由之前若干步记下的 [amax](# "tip: absolute maximum，一个张量所有元素绝对值的最大值。") 决定**，不等这一步的张量算出来。

每个 TE 模块在 `fp8_meta` 里存两份 `DelayedScalingRecipeState`：`scaling_fwd` 管前向的输入、权重、输出三个量化点，`scaling_bwd` 管反向的输出梯度、输入梯度两个。以只有一个 GEMM 的 `linear_fc1` 为例，用 Megatron 示例脚本的 `--fp8-amax-history-len 1024 --fp8-amax-compute-algo max`：

| 字段 | 形状与类型 | 大小 | 含义 |
|---|---|---:|---|
| `scaling_fwd.scale` | [3] float32 | 12 B | 输入、权重、输出各一个 scale |
| `scaling_fwd.amax_history` | [1024, 3] float32 | 12 KiB | 最近 1024 步，三个量化点各自的 amax |
| `scaling_bwd.scale` | [2] float32 | 8 B | 输出梯度、输入梯度各一个 |
| `scaling_bwd.amax_history` | [1024, 2] float32 | 8 KiB | 最近 1024 步的 amax |

Table: linear_fc1 的 delayed scaling 状态（amax_history_len = 1024）

一层有 `linear_qkv`、`linear_proj`、`linear_fc1`、`linear_fc2` 四个这样的模块，约 80 KiB；32 层约 2.5 MiB。比起参数和优化器状态，这点显存可以忽略，要紧的是它**跨迭代**：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：delayed scaling 在一步里怎样更新 scale 与 amax 历史
flowchart TB
    S1["<b>第 t 步前向</b><br/>• 用当前 scale 把输入、权重量化成 FP8<br/>• 本步的 amax 写进 amax_history 第 0 行"]
    S2["<b>退出 FP8 上下文时</b><br/>• amax 在 amax_reduction_group 内取最大<br/>• 取历史 1024 行里的最大值作为 amax"]
    S3["<b>更新 scale</b><br/>• scale = 448 / amax（前向，e4m3）<br/>• amax 为 0 或非有限值时保留旧 scale"]
    S4["<b>滚动历史</b><br/>• 整体上移一行（roll），本步的值移到最后一行<br/>• 第 0 行清零，留给下一步写"]
    S1 -- "前向结束" --> S2
    S2 -- "一个融合 kernel" --> S3
    S3 -- "同一次调用里" --> S4
    S4 -- "第 t+1 步用新 scale" --> S1
```

**说明**：

- 公式是 `scale = (FP8_MAX / amax) / 2^margin`，`margin` 默认 0；反向的量化点在 `hybrid` 格式下用 e5m2，`FP8_MAX` 是 57344；
- `reduce_amax` 默认为真：同一组里的卡先对 amax 取最大，各卡的 scale 保持一致；
- Megatron-LM 自己的 `TransformerConfig` 默认 `fp8_amax_history_len = 1`、`fp8_amax_compute_algo = "most_recent"`，示例脚本改成了 TE 配方的默认值 1024 与 `max`。历史越长，scale 越保守，越不容易因为某一步的尖峰溢出。

{% include anim.html name="training-side-operators-delayed-scaling-steps" title="delayed scaling 逐步更新 amax 历史与 scale 的演示（历史缩小为 4 行）" %}

**delayed scaling 坏在哪：这一步突然变大的值**。scale 由过去的 amax 定，这一步的张量如果比过去都大，就会超出 FP8 的范围。拿 4 个数算：历史 amax 是 2.0，前向的 scale = 448 / 2.0 = 224；这一步的输入是 [0.5, 1.9, 5.0, −3.0]：

| 元素 | 0.5 | 1.9 | 5.0 | −3.0 |
|---|---:|---:|---:|---:|
| 乘 scale 224 | 112 | 425.6 | 1120 | −672 |
| 转 e4m3（超出 ±448 饱和） | 112 | 416 | 448 | −448 |
| 除回 scale | 0.5 | 1.857 | 2.0 | −2.0 |
| 若 scale 按本步 amax 5.0 取（89.6），除回后 | 0.491 | 1.964 | 5.0 | −2.857 |

Table: 历史 amax 为 2.0 时，一个含 5.0 的输入经 delayed scaling 量化的结果（PyTorch 2.2.2 CPU 实算，超出范围按 v2.14.0 的饱和语义取 ±448）

**说明**：

- 用历史 scale 时，5.0 被截成 2.0、−3.0 被截成 −2.0，**误差 60% 和 33%**；这一步结束后 amax 历史里记下 5.0，下一步的 scale 才会调小。所以 delayed scaling 怕的是训练中突然出现的尖峰（某个 batch、某个 token 的激活特别大），`amax_compute_algo = "max"` 加长历史只能让 scale 更保守，挡不住第一次出现的尖峰；
- 按本步 amax 取 scale 时没有饱和，误差回到 FP8 正常的几个百分点。这就是另一种配方 **current scaling** 的做法：Megatron-LM 的 `fp8_recipe="tensorwise"`，对应 TE 的 `Float8CurrentScaling`。代价是量化前要先把整个张量读一遍求 amax（[8192, 4096] 的 bf16 是 64 MiB，按 3.35 TB/s 约 0.02 ms），而且不需要跨迭代的状态；
- 排查尖峰：TE 的 amax 历史就在 `fp8_meta["scaling_fwd"].amax_history` 里，把某一层最近几步的 amax 打出来，如果某一行比前面大一个数量级，而损失在同一步跳了，基本就是它。

### 2. get_extra_state：状态怎样进 checkpoint

`nn.Module` 的 `state_dict()` 只收参数和 buffer。`fp8_meta` 里的张量两者都不是，要进 checkpoint，得走 PyTorch 留的另一个口子：模块实现 `get_extra_state()`，它的返回值以 `<模块名>._extra_state` 为键放进 `state_dict`；加载时调用 `set_extra_state()`。TE 的实现：

```python title="transformer_engine/pytorch/module/base.py：TransformerEngineBaseModule.get_extra_state（v2.18，节选）"
def get_extra_state(self) -> torch.Tensor:
    fp8_checkpoint = self.fp8_meta["fp8_checkpoint"] or self.fp8 or self.fp8_calibration
    if not fp8_checkpoint:
        return torch.empty(0, dtype=torch.uint8)
    ...
    state = {}
    state["recipe"] = recipe
    if _has_delayed_scaling_state(self.fp8_meta):
        # !ref four +3
        state["scale_fwd"] = to_cpu(self.fp8_meta["scaling_fwd"].scale)
        state["amax_history_fwd"] = to_cpu(self.fp8_meta["scaling_fwd"].amax_history)
        state["scale_bwd"] = to_cpu(self.fp8_meta["scaling_bwd"].scale)
        state["amax_history_bwd"] = to_cpu(self.fp8_meta["scaling_bwd"].amax_history)

    extra = {}
    for k, v in self.fp8_meta.items():
        if k != "buffer_index_and_autocast_key" and isinstance(
            v, (bool, int, float, str, tuple, list)
        ):
            extra[k] = v
    state["extra_fp8_variables"] = extra

    # !ref pickle +3
    torch.cuda.synchronize()
    state_serialized = bytearray(pickle.dumps(state))
    state_serialized = torch.frombuffer(state_serialized, dtype=torch.uint8)
    return state_serialized
```

节选省略了开头一段说明为什么这样实现的长注释、`to_cpu` 的定义，以及无状态配方直接返回空张量的分支。

![TE 线性层的 fp8_meta 经 get_extra_state 进入 state_dict](/img/in-post/training-side-operators-fp8-extra-state.svg)

**说明**：

- 左上是 `linear_fc1.fp8_meta`：一个普通的 Python 字典，`recipe` 是 `DelayedScaling` 对象，`scaling_fwd`、`scaling_bwd` 指向右上两份状态；
- [四个张量](#four)先异步复制到 CPU，再连同配方和字典里的标量一起 [pickle 成字节、包成一个一维 `uint8` 张量](#pickle)（左下）。源码注释给了理由：PyTorch 不保证非张量的 extra state 能被所有工具处理；extra state 不像普通 state dict 那样在加载时重映射设备，放在 GPU 上可能加载到错的卡；小张量很多，逐个拷回 CPU 开销大；
- 右下是 `state_dict()` 的结果：`_extra_state` 和权重、归一化权重并列。Megatron-LM 保存分布式 checkpoint 时，把每个 `_extra_state` 包成一个 `ShardedObject`。

`set_extra_state` 反过来：拆包、先按配方重建 `fp8_meta` 的张量，再把四个张量拷回 GPU。

**加载时的两个坑**，都在 TE v2.18 的 `set_extra_state` 和 `transformer_engine/pytorch/_extra_state.py` 里：

1. **空的 `_extra_state` 被静默跳过**。保存时如果没开 FP8（`fp8_checkpoint`、`self.fp8`、`self.fp8_calibration` 都为假），`get_extra_state` 返回 `torch.empty(0, dtype=torch.uint8)`；加载时 `state.numel() == 0` 直接 `return`，不报错，`scale` 留在全 1、`amax_history` 留在全零。症状是从一个 bf16 训练的 checkpoint 接着做 FP8 训练，开头几步损失跳一下。查法：加载前遍历 state dict，看所有以 `._extra_state` 结尾的键，`numel()` 为 0 的就是没有 FP8 状态；
2. **有状态的 `_extra_state` 默认拒绝加载**。delayed scaling 的状态是 pickle，反序列化可能执行任意代码。v2.18 先不执行地扫一遍 pickle 的操作码（`_classify_extra_state_pickle`），发现里面有 `DelayedScaling` 或 `scale_fwd` 这类键，就抛出 `RuntimeError: Refusing to load pickled Transformer Engine extra state for <模块类名>. ... To load it anyway, set NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1.`。确认 checkpoint 来源可信后设这个环境变量即可；current scaling、MXFP8 等无状态配方的 checkpoint 没有这个问题。

> [!NOTE] Java 经验参照：writeObject 与 readObject
>
> Java 的默认序列化只处理对象的非 transient 字段；类里有默认机制管不到的状态，就自己实现 `writeObject` / `readObject`，在序列化时写进去、反序列化时读回来。`get_extra_state` / `set_extra_state` 是同一个位置的钩子：`state_dict()` 只收参数和 buffer，TE 用这对钩子把 scale 和 amax 历史塞进同一个 checkpoint。
>
> 对不上的地方是格式。Java 的钩子往同一个对象流里写，读写两边天然对称；PyTorch 的 checkpoint 生态（分布式 checkpoint、重分片、safetensors）只认张量，所以 TE 把一个 Python 字典 pickle 成字节、伪装成 `uint8` 张量。加载端要先判断这串字节能不能安全地反序列化，TE 的 `set_extra_state` 里专门有一道 `should_load_extra_state_pickle` 检查。

### 3. 推理侧没有的约束

这份状态给训练算子加了三条推理算子没有的约束：

1. **checkpoint 必须带上它**：不带的话，恢复后 `scale` 回到全 1、`amax_history` 全零（`DelayedScalingRecipeState` 的初值），第一步用 scale 1 量化，历史从一行重新积累。恢复后的训练与不中断的训练数值上不再一致；
2. **关掉 `reduce_amax` 时每张卡都要存**：TE 的配方文档写明，这时各卡维护各自的 amax 和 scale，要在 checkpoint 前后数值一致，所有 rank 都得保存自己的那份；
3. **重算必须用第一遍的 scale**：第五章第 3 节的暂存与恢复，就是为了这份状态。

推理算子也可以用 FP8，但 scale 在离线量化时就定下、随权重一起加载，运行时不变；KV cache 虽然跨步，但只活到请求结束，不进 checkpoint。**会随训练演化、又要跨任务保留的算子状态，只在训练侧出现**。和推理算子的逐项对照，见[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)。

## 八、本文小结

1. **一步训练是前向、反向、优化器三段**：前向时 autograd 建图、存激活，反向沿图倒走、用完就释放，优化器每步一次；梯度累加把前两段重复多次（Megatron 示例每卡 16 个 micro-batch）。torchtitan 8 卡时每卡模型状态 16 字节 / 参数、约 16.1 GB，不随序列长度变；能动的是激活。
2. **两种做法是两种分层**：torchtitan 几乎全部用框架与编译器这一层（ATen 的 `_fused_rms_norm`、cuBLAS、FlexAttention 加 Inductor、PyTorch 的 fused AdamW）；Megatron-LM 把归一化加投影、attention、优化器交给 TE，SwiGLU 与交叉熵用自己的融合算子，优化器在 TE、Apex、PyTorch 之间回退。Megatron 的一层里，两处 RMSNorm 都并进了后面的线性层。
3. **反向有两种写法**：ATen 算子的求导规则在 `derivatives.yaml`（688 条），代码生成器按公式引用的变量决定保存什么，`_fused_rms_norm` 为此多返回一个 32 KiB 的 `rstd`；`torch.autograd.Function` 由作者决定保存什么、以什么格式保存，代价是反向的正确性由框架自己负责，要用 float64 小形状的 `gradcheck` 验证（把 `(1 - s)` 写成 `(1 + s)`，前向照样对，`gradcheck` 报雅可比矩阵 0.0879 对 0.1212）。
4. **SwiGLU 一层的保存量**：逐元素写法 672 MiB，Megatron 的 `SwiGLUFunction` 448 MiB，打开 `fp8_input_store` 224 MiB（32 层分别是 21、14、7 GiB）。FP8 保存没有 scale，绝对值超过 448 的饱和，反向用的输入带量化误差；前向、反向各多一次约 0.21 ms 的转换，反向时临时多出 448 MiB。32 层叠起来，峰值在前向刚结束时：bf16 保存 14 GiB，FP8 保存 7 GiB。保存不复制数据，所以保存之后原地修改会被版本号检查拦下。
5. **同一份保存的张量有三种省法**：换格式（FP8）、换位置（CPU 卸载）、不存（重计算）。TE v2.18 默认的卸载用 `saved_tensors_hooks` 拦截所有足够大的张量；Megatron 不允许卸载与重计算同时打开。选哪种先算够不够、再算多花的时间占一步多少、最后看精度与互斥约束。
6. **能被重放是重计算对算子的要求**：随机算子要从 RNG tracker 取随机数，`CheckpointFunction` 存取 CPU、CUDA 与 tracker 的全部状态；FP8 训练还要暂存第一遍的 scale，Megatron 因此在 FP8 时改用 TE 的 `checkpoint`。
7. **融合优化器省的是访存和 kernel 启动**：fused AdamW 每个参数读写 28 字节，for-loop 与 foreach 是 80 字节。torchtitan 默认 fused；Megatron 按 `ImportError` 回退，退到 PyTorch 时是 foreach，且失去 precision-aware 选项。参数用 float32 存，因为约等于学习率的更新量（0.0003）在 bf16 的 1.0 附近会被舍入掉；Megatron 示例的 `--grad-reduce-in-bf16` 让 16 个 micro-batch 的梯度在 bf16 里累加，误差约 0.5%。DTensor 要求每个算子有分片策略，规约所沿的一维不能切。
8. **FP8 的 scale 与 amax 历史是跨迭代的算子状态**：每个 TE 线性层前向 [1024, 3]、反向 [1024, 2]，经 `get_extra_state` pickle 成 `uint8` 张量进 checkpoint。不存，恢复后的数值与不中断的训练不一致；TE v2.18 默认拒绝加载这份 pickle，要设 `NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1`。delayed scaling 挡不住第一次出现的尖峰（历史 amax 2.0 时 5.0 被截成 2.0），current scaling（`fp8_recipe="tensorwise"`）没有这个问题，也没有跨迭代状态。

## 九、自测

1. Megatron-LM、TP 为 1、一个 8192 token 的 micro-batch，Llama 3 8B 一层的 `SwiGLUFunction` 在 `ctx` 里保存了什么？大小多少？打开 `fp8_input_store` 后呢？

   <details markdown="1"><summary>答案</summary>
   保存 `linear_fc1` 的输出 `y`，形状 [8192, 28672]（前一半 gate、后一半 up），bf16 时 8192 × 28672 × 2 字节 = 448 MiB；另有 `ori_input_dtype`、`fp8_input_store` 两个 Python 属性，不占显存。打开 `fp8_input_store` 后存的是 `y.to(torch.float8_e4m3fn)`，同样形状、每元素 1 字节，224 MiB；反向时先转回 bf16，临时多出 448 MiB。
   </details>

2. torchtitan 不开重计算、不开编译时，`F.silu(self.w1(x)) * self.w3(x)` 的逐元素部分保存了哪几个张量？默认的 `SelectiveAC` 下呢？

   <details markdown="1"><summary>答案</summary>
   不开重计算：`silu` 存它的输入 `w1(x)`，`mul` 存 `silu(w1(x))` 与 `w3(x)`，三个 [8192, 14336] bf16，共 672 MiB。默认 `SelectiveAC`：`silu`、`mul` 不在保存表里，输出都重算；矩阵乘每逢偶数个重算，一层的 `wqkv`、`wo`、`w1`、`w3`、`w2` 里保存 `wqkv`、`w1`、`w2` 的输出，所以 SwiGLU 这一段只存 `w1(x)` 这 224 MiB，反向时重算 `w3`、`silu`、`mul`。
   </details>

3. CUDA 上 `nn.RMSNorm` 对 [1, 8192, 4096] 的 bf16 输入，autograd 保存了哪些张量？`rstd` 的形状、类型和大小是多少？

   <details markdown="1"><summary>答案</summary>
   调用落到 `_fused_rms_norm`，生成的节点 `FusedRmsNormBackward0` 按求导规则保存 `input`（64 MiB）、`weight`（参数本身）和 `result1` 即 `rstd`。`rstd` 用累加类型 float32，形状 [1, 8192, 1]，8192 × 4 字节 = 32 KiB。
   </details>

4. 一个 Megatron-LM 训练环境里既没装 TE、也没装 Apex，配置里 `decoupled_weight_decay` 为真。优化器用的是哪个类、哪种实现？再打开 `--use-precision-aware-optimizer` 会怎样？

   <details markdown="1"><summary>答案</summary>
   两次 `ImportError` 后回退到 PyTorch，类是 `torch.optim.AdamW`。Megatron 没有传 `fused`，PyTorch 在 `fused`、`foreach` 都未指定时默认用 foreach 实现。打开 `--use-precision-aware-optimizer` 时，`OptimizerConfig` 校验要导入 TE 的 `FusedAdam`，导入失败抛 `RuntimeError`。
   </details>

5. Megatron-LM 同时设置 `cpu_offloading=True` 和 `recompute_granularity="selective"`，会发生什么？为什么这两样都是「省保存的张量」，却分别对算子提出不同的要求？

   <details markdown="1"><summary>答案</summary>
   `TransformerConfig` 校验时抛 `ValueError("CPU offloading does not work when activation recomputation is enabled")`。卸载换的是位置：算子只需在保存时配合（TE 旧版卸载路径读 `activation_offloading` 标记，v2.18 默认路径用 `saved_tensors_hooks` 自动拦截）；重计算是不存，要求被重算的一段能重放：随机算子从 RNG tracker 取随机数，FP8 模块能换回第一遍的 scale。
   </details>

6. 一个 TE 线性层（一个 GEMM）在 delayed scaling、`amax_history_len = 1024` 下，`get_extra_state` 返回的张量里装了哪几个张量、各是什么形状？如果加载 checkpoint 时丢了 `_extra_state`，第一步用的 scale 是多少？

   <details markdown="1"><summary>答案</summary>
   `scale_fwd` [3]、`amax_history_fwd` [1024, 3]、`scale_bwd` [2]、`amax_history_bwd` [1024, 2]，都是 float32，连同 `recipe` 和 `fp8_meta` 里的标量一起 pickle 成一维 `uint8` 张量。丢了 `_extra_state` 时状态按 `DelayedScalingRecipeState` 的初值：`scale` 全 1、`amax_history` 全零，第一步用 scale 1 量化。
   </details>

7. 一个参数当前是 0.5，梯度 −0.04，AdamW 第一步，学习率 $$3 \times 10^{-4}$$，权重衰减 0.1，$$\beta_1 = 0.9$$、$$\beta_2 = 0.95$$。用 float32 存，更新后是多少？如果参数直接用 bf16 存呢？

   <details markdown="1"><summary>答案</summary>
   第一步偏差修正后 $$\hat m / \sqrt{\hat v} = g / |g| = -1$$，更新量是 $$-\eta \times (-1) = +0.0003$$，与梯度大小无关。权重衰减后 $$0.5 \times (1 - 3 \times 10^{-5}) = 0.499985$$，再加 0.0003，float32 下是 0.500285。bf16 在 [0.5, 1) 之间相邻两个可表示数差 $$0.5 \times 2^{-7} \approx 0.0039$$，0.500285 离 0.5 只有 0.000285，不到半格，舍入回 0.5：这一步的更新丢了。所以参数（和两个矩）要用 float32 存。
   </details>

8. 一个 TE 线性层用 delayed scaling，前向输入这个量化点的历史 amax 是 4.0。这一步的输入里出现了一个 10.0，量化再还原后是多少？换成 Megatron 的 `fp8_recipe="tensorwise"` 呢？两种配方的 checkpoint 在 TE v2.18 上加载时有什么不同？

   <details markdown="1"><summary>答案</summary>
   delayed scaling 的 scale = 448 / 4.0 = 112，10.0 × 112 = 1120，超出 e4m3 的 448，饱和成 448，还原后 448 / 112 = 4.0，误差 60%；这一步结束后 amax 历史记下 10.0，下一步 scale 才调小。`tensorwise` 对应 TE 的 `Float8CurrentScaling`，scale 按本步的 amax 10.0 取，是 44.8，10.0 × 44.8 = 448，正好在范围内，还原后是 10.0。加载时：delayed scaling 的 `_extra_state` 是含 `scale_fwd` 等键的 pickle，TE v2.18 默认抛 `RuntimeError: Refusing to load pickled Transformer Engine extra state ...`，要设 `NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1`；current scaling 是无状态配方，没有这个问题。
   </details>

[^q0]: 只算 SwiGLU 的逐元素部分：Megatron-LM 的 `SwiGLUFunction` 保存 `linear_fc1` 的输出，形状 [8192, 28672]，bf16 时 8192 × 28672 × 2 字节 = 448 MiB 一层，32 层 14 GiB。打开 `fp8_input_store`（`--activation-func-fp8-input-store`）后以 float8_e4m3fn 保存，224 MiB 一层，32 层省 7 GiB。代价：转换不带 scale，绝对值超过 448 的饱和、很小的值变成 0，反向用的输入带量化误差，梯度随之带误差（前向输出不受影响）；前向、反向各多一次转换，各读写 672 MiB，按 3.35 TB/s 约 0.21 ms；反向转回 bf16 时临时多出 448 MiB。作为对照，torchtitan 的逐元素写法不开重计算时存三个 [8192, 14336]，共 672 MiB。详见[第四章](#四为反向保存的张量大小格式与位置)。

[^q1]: torchtitan v0.3.0 几乎全部用框架与编译器这一层：归一化是 ATen 的 `_fused_rms_norm`，投影是 `nn.Linear` 到 cuBLAS，attention 默认是 FlexAttention 经 `torch.compile` 生成的 Triton kernel，激活与损失是 ATen 算子，优化器是 PyTorch 的 fused AdamW，通信经 `torch.distributed` 调 NCCL。Megatron-LM core_v0.18.0 把归一化与投影（`TELayerNormColumnParallelLinear`，两处 RMSNorm 都并进了后面的线性层）、attention（`TEDotProductAttention`）放在 TE 这个独立领域库里；SwiGLU（`SwiGLUFunction`）与交叉熵（`fused_vocab_parallel_cross_entropy`）是自己的融合算子；优化器依次尝试 TE、Apex、PyTorch。详见[第二章](#二一步训练的算子来源)。

[^q2]: ATen 算子的反向由 PyTorch 写：`derivatives.yaml` 里一条公式（v2.14.0 共 688 条）指向反向算子，构建时代码生成出反向节点类，公式引用了哪些前向的输入和输出，节点就保存哪些。`_fused_rms_norm` 的公式引用了 `input`、`weight` 和第二个输出 `result1`（`rstd`），所以前向要多返回 `rstd`。自定义算子写成 `torch.autograd.Function`，反向由框架作者手写，保存什么由作者调用 `save_for_backward` 决定，可以换格式（Megatron 可先转 FP8），代价是反向的正确性由框架自己保证。torchtitan 开编译时，保存什么由 AOTAutograd 的分区器决定。详见[第三章](#三反向每个前向都配一个反向)。

[^q3]: 靠两样东西：确定性的算子对同样的输入给出同样的输出；会变的状态在两遍之间被暂存、恢复。随机数方面，Megatron-LM 的 `CheckpointFunction` 在第一遍前向时存下 CPU、CUDA 的 RNG 状态和 `CudaRNGStatesTracker` 里的全部命名状态，反向重算前恢复，重算后再换回反向开始时的状态；随机算子必须从 tracker 取随机数，自建生成器的算子不会被恢复。torchtitan 用 `torch.utils.checkpoint` 的 `preserve_rng_state=True`。FP8 方面，delayed scaling 的 scale 在两遍之间会被更新，TE 在第一遍时复制 `scale` 与 `amax_history`，重算时换回，结束后再恢复，所以 Megatron 在 FP8 时改用 TE 的 `checkpoint`。详见[第五章](#五重计算被重算的一段要能重放)。

[^q4]: 因为三个库是否安装取决于环境：`megatron/core/optimizer/__init__.py` 在导入时依次 `import` TE 的 `FusedAdam`、Apex 的 `FusedAdam`，都失败（`ImportError`）才用 `torch.optim.AdamW` / `Adam`，并发一次 `warnings.warn`。回退只看装没装，不看能力和版本。退到最后一级时：Megatron 没有传 `fused`，PyTorch 默认用 foreach 实现，每个参数读写 80 字节，fused 是 28 字节；`--use-precision-aware-optimizer`（bf16 的矩、master weight 由优化器管理等）只有 TE 的 `FusedAdam` 支持，配置校验时会抛 `RuntimeError`；构造参数也从 `adam_w_mode` 换成按 `decoupled_weight_decay` 选类。详见[第六章](#六融合优化器与三级回退)。

[^q5]: delayed scaling 用之前若干步记录的 amax 决定这一步的 scale，状态（每个 TE 线性层前向 `scale` [3]、`amax_history` [1024, 3]，反向 [2]、[1024, 2]）每步更新、跨迭代保留。它不是参数也不是 buffer，`state_dict()` 收不到，TE 通过 `get_extra_state` 把它们连同配方 pickle 成 `uint8` 张量，作为 `_extra_state` 进 checkpoint。不存的话，恢复后 `scale` 回到全 1、`amax_history` 全零，第一步用 scale 1 量化，历史重新积累，恢复后的训练与不中断的训练数值不一致；关掉 `reduce_amax` 时各卡的状态不同，每个 rank 都要保存。详见[第七章](#七fp8-训练有状态的算子契约)。
