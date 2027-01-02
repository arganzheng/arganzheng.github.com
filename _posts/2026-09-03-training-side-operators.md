---
layout: post
series: operator-engineering
title: "算子工程（02）：训练侧算子"
subtitle: "Training-Side Operators: Backward Rules, Saved Activations, Recomputation, Fused Optimizers and FP8 State"
tags: [Operator, Kernel, PyTorch, Megatron-LM, torchtitan, Training, AI-Infra]
catalog: true
date: 2026-09-03
---

> **更新 @2026-12-29**：本文引用的 torchtitan 是 v0.5.0，最后一章对照的是 Megatron-LM core_v0.21.0 与 Transformer Engine v2.22.0。torchtitan v0.5.0 发版时用 PyTorch 2.16.0 验证；文中的 PyTorch 源码和本系列其他篇一样取 v2.14.0，用到的几条求导规则两版相同。

[《推理侧算子》](/inference-side-operators.html)从一步推理出发，列出推理算子比一个前向 kernel 多出的几类契约。这一篇换到训练：同样从 Llama 的一层出发，看一步训练用到哪些算子、各从哪来，训练又让算子多管了哪些东西。

训练框架有很多，本文的主线用 **PyTorch 原生**的写法，例子是 torchtitan v0.5.0：它的算子几乎都是 PyTorch 自带的，一步训练里每样东西是什么、放在哪里，看得最清楚。**大规模预训练里更常见的是 Megatron-LM 加 [Transformer Engine](# "tip: NVIDIA 的 Transformer 训练算子库，简称 TE：融合的归一化与线性层、attention、FP8 训练。")（TE）**，它把同样这些东西换了实现、挪了位置。先看懂原生的这一套，再看它换掉了哪几行，放在[第七章](#七换成-megatron-lm--te哪几行变了)。

例子贯穿全篇：torchtitan 的 `llama3_8b(seq_len=8192)` 配置，一个 micro-batch 是 1 条长 8192 的序列，所以一层一次处理 8192 个 token；隐藏维度 4096，[FFN](# "tip: feed-forward network，前馈网络：每层 attention 之后的那段 MLP。") 中间维度 14336，共 32 层，用 bf16 计算。FFN 只有几行：

```python title="torchtitan/models/common/feed_forward.py：DenseFeedForward.forward（v0.5.0）"
def forward(self, x: torch.Tensor) -> torch.Tensor:
    # w13 and w2 declare their own remat regions.
    # !ref w13
    gate_up_T2F = self.w13(x)
    remat.recompute_needs_tensor(gate_up_T2F)
    # !ref act
    return self.w2(self.activation_fn(gate_up_T2F))
```

[`w13`](#w13) 是 gate、up 两个投影合成的一个线性层，输出 [8192, 2, 14336]。[`activation_fn`](#act) 把它拆成 gate、up 两半，算 `F.silu(gate) * up`，这就是 [SwiGLU](# "tip: Swish-Gated Linear Unit：silu(gate) 逐元素乘 up，Llama 一族 FFN 的激活。")。中间那行 `remat` 是给重计算的声明，第五章会用到。推理时这几行算出结果就完了。训练时它们还要做到四件事：

- 反向时能算出 `x`、`w13`、`w2` 的梯度；
- 为此，把前向的一部分中间结果留到反向；
- 显存不够时，能把这一段重算一遍、得到同样的结果；
- 梯度交给优化器，更新参数和优化器自己的状态。

本文的核心问题是：

> **Llama 3 8B、seq 8192、bf16 训练时，SwiGLU 一层为反向保存多少字节，有哪些办法省，各花什么代价？[^q0] 换成 Megatron-LM + TE，哪些算子换了实现，换来什么、付出什么？[^q1]**

## 一、总览

训练算子比一个前向 kernel 多出来的，主要是**状态**：反向要用的前向张量、重算要用的随机数状态，活到本步反向；优化器的矩跨过一步又一步，还要写进 checkpoint。设计一个训练算子，大半是在决定这些状态用什么格式、存在哪里、由谁负责。

本文按**状态活多久，从短到长**来组织。第二章先走一遍一步训练，列全算子来源；第三到第五章讲活在一步之内的状态；第六章讲跨迭代的状态；这几章都用 PyTorch 原生的写法。第七章换成 Megatron-LM + TE，逐样看哪里变了。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先用 PyTorch 原生走完一步训练，再看换成 Megatron-LM + TE 变了什么
flowchart TB
    subgraph PT["PyTorch 原生（torchtitan）"]
        direction TB
        C2["<b>一步训练的算子来源（第二章）</b><br/>• 前向、反向、优化器三段<br/>• 一层里每个计算由谁提供<br/>• 每张卡的显存账"]
        subgraph GS["活在一步之内"]
            direction TB
            C3["<b>反向（第三章）</b><br/>• 每个前向配一个反向<br/>• 求导规则决定保存什么"]
            C4["<b>为反向保存的张量（第四章）</b><br/>• SwiGLU 一层：逐算子 672 MiB，编译后 448 MiB<br/>• 三种省法"]
            C5["<b>重计算（第五章）</b><br/>• 按区域定存还是重算，四档的账<br/>• 被重算的一段要能重放"]
            C3 -- "反向要用前向的张量" --> C4
            C4 -- "存不下就重算" --> C5
        end
        C6["<b>融合优化器：活过整个训练（第六章）</b><br/>• fused 每参数读写 28 字节，foreach 80 字节<br/>• 参数与两个矩用 float32 存"]
        C2 -- "每个前向都带一个反向" --> C3
        C5 -- "反向产出梯度" --> C6
    end
    C7["<b>换成 Megatron-LM + TE（第七章）</b><br/>• 归一化并进线性层<br/>• SwiGLU 自己写反向和 kernel<br/>• 重计算按模块切<br/>• 参数用 bf16，旁边另存一份 float32<br/>• FP8 多一份跨迭代的状态"]
    PT -- "同样的东西，换实现、换位置" --> C7
    classDef map fill:#f5f5f5,stroke:#616161
    classDef step fill:#e3f2fd,stroke:#1565c0
    classDef iter fill:#fff3e0,stroke:#b45309
    classDef mg fill:#e8f5e9,stroke:#2e7d32
    class C2 map
    class C3,C4,C5 step
    class C6 iter
    class C7 mg
```

**说明**：

- **一步训练的算子来源**：前向、反向、优化器三段各做什么，一层里每个计算由哪个库提供，一张卡的显存花在哪（[第二章](#二一步训练的算子来源)）。
- **一步之内 ① 反向**：每个前向都配一个反向，和一份「前向要留下什么」的声明（[第三章](#三反向每个前向都配一个反向)）。
- **一步之内 ② 保存的张量**：保存多少、在一步里怎样涨落，有哪三种省法（[第四章](#四为反向保存的张量大小格式与位置)）。
- **一步之内 ③ 重计算**：存不下就重算；四档各省多少、多花多少；第二遍怎样保证和第一遍一样（[第五章](#五重计算被重算的一段要能重放)）。
- **跨迭代：优化器状态**：三种 AdamW 实现的读写量，参数为什么用 float32 存（[第六章](#六融合优化器)）。
- **换成 Megatron-LM + TE**：上面每一样在那边变成什么，外加 FP8 训练特有的一份状态（[第七章](#七换成-megatron-lm--te哪几行变了)）。

这几样状态各是什么、活多久：

| 多出来的东西 | Llama 3 8B 一层里的例子 | 活多久 | 本文 |
|---|---|---|---|
| 反向算子与求导规则 | `_fused_rms_norm_backward` | 写在代码里，跨版本 | 第三章 |
| 为反向保存的张量 | `silu` 的输入<br/>RMSNorm 的输入与 `rstd` | 本步前向到本步反向 | 第四章 |
| 随机数状态 | CPU 与 CUDA 的 RNG 状态 | 本步前向到本步重算 | 第五章 |
| 优化器状态 | AdamW 的 `exp_avg`、`exp_avg_sq` | 整个训练，随 checkpoint 跨任务 | 第六章 |
| FP8 缩放状态（用 TE 的 FP8 训练时） | 每个线性层的 `scale`、`amax_history` | 跨迭代，随 checkpoint 跨任务 | 第七章 |

Table: 训练算子比一个前向 kernel 多出的状态

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一步训练的算子来源 | 用两个数走完一步<br/>前向、反向、优化器<br/>一层里每个计算由谁提供<br/>每张卡的显存 |
| 三 | 反向 | 反向要用前向的输入<br/>求导规则写在 `derivatives.yaml`<br/>什么时候自己写反向 |
| 四 | 为反向保存的张量 | 一层存多少，编译省掉哪一份<br/>32 层叠起来的峰值<br/>三种省法 |
| 五 | 重计算 | 按区域决定存还是重算<br/>四档的账<br/>算例：micro-batch 加到 4<br/>能重放 |
| 六 | 融合优化器 | 三种实现的读写量<br/>float32 主权重<br/>DTensor 对算子的要求 |
| 七 | 换成 Megatron-LM + TE | 一层的模块变了<br/>逐行对照<br/>SwiGLU、重计算各怎么变<br/>优化器与 float32 副本<br/>FP8 的跨迭代状态<br/>两种分层各换来什么 |
| 八 | 本文小结 |  |
| 九 | 自测 | 9 道题 |

Table: 本文的章节安排

## 二、一步训练的算子来源

### 1. 用两个数走完一步

把 SwiGLU 缩到两个数，乘数 `w` 当成参数，一步训练的全部内容都在这张图里：

![两个数走完一步训练：前向、反向、优化器各读写什么](/img/in-post/training-side-operators-one-step.svg)

**说明**：

- **前向**算出 `s`，和推理一样；不一样的是 `y`、`h`、`w` 不能丢，反向还要用；
- **反向**从损失往回算。`w` 的梯度恰好就是前向的 `h`（绿色的两格），所以前向算出 `h` 之后得有人替反向留着；
- **优化器**用梯度更新 `w`。它自己还留下两个数组（橙色），叫一阶矩和二阶矩，下一步要接着用；
- 不计权重衰减时，第一步的更新量正好是一个学习率 0.0003，和梯度多大无关：0.7311 和 −0.2384 差三倍，两个参数都只动了 0.0003。第六章会用到这一点。torchtitan 的 AdamW 默认 `weight_decay=0.1`，参数会再往 0 缩 0.0003 × 0.1 × w：w = 2 时是 0.00006。

### 2. 一步训练：前向、反向、优化器

#### 2.1 三段各做什么

推理只跑前向。训练的一步（一次参数更新）分三段：

1. **前向**：把一个 micro-batch 的 token 送过 32 层，算出损失（一个标量）。每调用一个要求梯度的算子，PyTorch 的自动求导系统 autograd 就在一张图里记一个节点，并把这个算子的反向要用的张量存进节点，叫**保存的激活**（saved activations）；
2. **反向**：`loss.backward()` 从损失出发沿这张图倒着走，每个节点按链式法则把输出的梯度换成输入的梯度，最后落到每个参数的 `.grad` 上。节点用完就释放它保存的张量；
3. **优化器**：`optimizer.step()` 用梯度更新参数。AdamW 还给每个参数维护两个「矩」（梯度的滑动平均与梯度平方的滑动平均），它们跨步保留。

#### 2.2 梯度累加：前两段重复多次

一步里往往不止一个 micro-batch。显存只放得下一个 micro-batch 的激活，而训练要的批大小更大，就把前两段重复多次，梯度在 `.grad` 里**累加**，最后只做一次优化器更新，叫**梯度累加**。torchtitan 的 `train_step` 就是这个结构：

```python title="torchtitan/trainer.py：Trainer.train_step（v0.5.0，节选）"
def train_step(self, data_iterator: Iterator[TrainingMicrobatch]):
    engine = self.engine
    ...
    microbatch_groups: list[list[TrainingMicrobatch]] = []
    ...
    # !ref ga
    for _ in range(self.gradient_accumulation_steps):
        microbatch_group = []
        ...
        microbatch_groups.append(microbatch_group)
    ...
    # !ref fb +4
    forward_backward_result = engine.forward_backward(
        microbatch_groups=microbatch_groups,
        global_loss_token_counts=global_loss_token_counts,
        global_routing_token_counts=global_routing_token_counts,
    )
    ...
    # !ref step
    grad_norm = engine.optim_step()
```

节选省略了取数据、统计有效 token 数和记日志的代码。

**说明**：

- [前向与反向](#fb)都在 `forward_backward` 里：先清零梯度，再对每个 micro-batch 跑一遍前向和 `loss.backward()`，梯度累加进 `.grad`；
- [循环的次数](#ga)由 token 数算出：`gradient_accumulation_steps` = `num_tokens_per_train_step` ÷（每卡 micro-batch 的 token 数 × 数据并行度）。`llama3_8b` 不设 `num_tokens_per_train_step`，默认就等于分母，所以只循环一次。8 卡时把它设成 16 × 8 × 8192 = 1,048,576，每卡每步就累加 16 个 micro-batch；
- [优化器](#step)每步只调用一次，与累加多少个 micro-batch 无关。`optim_step` 里先裁剪梯度，再更新参数和学习率。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一步训练的三段与各段产生、释放的状态（每卡累加 16 个 micro-batch）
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
- 本文的状态按这张图分两类：激活、重算用的随机数状态活在「前向 → 反向」这一圈里（第三到五章）；优化器的矩跨过「优化器 → 下一步」那条边（第六章），用 TE 做 FP8 训练时还多一份 scale（第七章）。

#### 2.3 两个设定：混合精度与分片

后面几章都会用到两个推理侧不常见的设定：

- **混合精度**：矩阵乘和激活用 bf16 算，参数、梯度、优化器的矩用 float32 存。torchtitan 的 `PrecisionConfig` 有三个字段：`dtype` 默认 `"float32"`（参数以 float32 存），`param_dtype` 默认 `"bfloat16"`（FSDP 在算之前把参数转成 bf16），`reduce_dtype` 默认 `"float32"`（梯度在跨卡归约时用 float32）。为什么参数不能直接用 bf16 存，第六章用一个数值例子说明；
- **分片的数据并行**（[FSDP](# "tip: Fully Sharded Data Parallel：每张卡只存参数、梯度、优化器状态的 1/N，算某一层之前用 all-gather 临时拼出完整参数，反向后用 reduce-scatter 把梯度归约并切回各卡。")）：8 张卡各算自己的 micro-batch，参数、梯度、两个矩都切成 8 份，每卡一份。torchtitan 用的是 PyTorch 的 FSDP2。

#### 2.4 每张卡的显存花在哪

按这两个设定，torchtitan 8 卡训练 Llama 3 8B 时每张卡上大头的几样（激活一项按第五章的表估算，没有实测）。先看一个参数矩阵 `w13` 在 GPU 0 上占几份：

![w13 在 8 卡 FSDP 下每张卡常驻的四份与临时的完整权重](/img/in-post/training-side-operators-optim-state.svg)

把所有参数加起来：

| 内容 | 每个参数 | 每卡 | 活多久 |
|---|---:|---:|---|
| 参数分片（float32） | 4 字节 | 约 4.0 GB | 整个训练 |
| 梯度分片（float32） | 4 字节 | 约 4.0 GB | 反向写入，优化器读完清零 |
| 两个矩（float32） | 8 字节 | 约 8.0 GB | 整个训练，随 checkpoint 跨任务 |
| 保存的激活（默认的重计算配置，每层约 736 MiB） |  | 约 23 GiB | 一个 micro-batch 的前向到反向 |

Table: torchtitan 8 卡训练 Llama 3 8B 时每卡的主要显存（每卡约 10.04 亿个参数，seq 8192）

**说明**：

- 前三行加起来每个参数 16 字节，每卡约 16.1 GB，与序列长度、micro-batch 大小无关；激活一行随 token 数线性变化，序列从 8192 加到 16384 就翻倍。**显存不够时，能动的主要是激活**，第四、五章讲的就是怎样动它；
- 激活不开重计算时更大：一层约 1088 MiB，32 层 34 GiB（第五章）。

### 3. 一层里每个计算由谁提供

torchtitan 的一层是普通的 `nn.Module` 组合，每个模块最后落到一个 PyTorch 提供的算子上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：torchtitan 里 Llama 3 8B 一层的模块与各自的 kernel（8192 个 token）
flowchart LR
    subgraph A["attention 半层"]
        direction TB
        T1["<b>attention_norm</b><br/>• nn.RMSNorm → _fused_rms_norm"]
        T2["<b>wqkv</b><br/>• nn.Linear → cuBLAS"]
        T3["<b>varlen attention</b><br/>• PyTorch 的 varlen_attn<br/>• 先试 cuDNN，再试 FlashAttention"]
        T4["<b>wo</b><br/>• nn.Linear → cuBLAS"]
        T1 -- "[8192, 4096]" --> T2
        T2 -- "Q、K、V" --> T3
        T3 -- "[8192, 4096]" --> T4
    end
    subgraph F["FFN 半层"]
        direction TB
        T5["<b>ffn_norm</b><br/>• nn.RMSNorm → _fused_rms_norm"]
        T6["<b>w13</b><br/>• nn.Linear → cuBLAS<br/>• gate、up 合成一个矩阵"]
        T7["<b>SwiGLU</b><br/>• torch.compile 融合前向与反向"]
        T8["<b>w2</b><br/>• nn.Linear → cuBLAS"]
        T5 -- "[8192, 4096]" --> T6
        T6 -- "[8192, 2, 14336]" --> T7
        T7 -- "[8192, 14336]" --> T8
    end
    A -- "加残差" --> F
```

一步首尾再加上损失、优化器和通信：

| 计算 | torchtitan v0.5.0（`llama3_8b`） | 由谁提供 |
|---|---|---|
| 归一化 | `nn.RMSNorm` → CUDA 上的 `_fused_rms_norm`，前向多返回一个 `rstd` 给反向用 | PyTorch（[ATen](# "tip: PyTorch 自带的算子库：torch.* 里的函数最后大多落到 ATen 的某个算子上。")） |
| 投影 | `nn.Linear` 的子类 → cuBLAS | 厂商基础库 |
| attention | 默认 `varlen`：调 PyTorch 的 `varlen_attn`，先试 cuDNN（计算能力 9.x、10.x 的卡，cuDNN 9.18 起），不满足条件就用 FlashAttention；可选 FlexAttention（`flex`、`flex_flash`） | PyTorch（代码来自 cuDNN 与 FlashAttention） |
| MLP 激活 | `F.silu(gate) * up`，默认由 `torch.compile` 融合，前向、反向各一个 kernel | PyTorch（编译器生成） |
| 损失 | `F.cross_entropy`，按块计算，默认也开编译 | PyTorch（编译器生成） |
| 优化器 | `torch.optim.AdamW`，`fused` 默认为真 | PyTorch |
| 通信 | FSDP2 / DTensor 经 `torch.distributed` 调 NCCL | 厂商基础库 |

Table: torchtitan 一步训练的算子来源（v0.5.0）

**说明**：

- **这条默认路径上没有一个 kernel 是 torchtitan 自己写的**：算子要么是 PyTorch 自带的，要么是 PyTorch 的编译器现场生成的，要么来自 cuBLAS、cuDNN、NCCL。升级 PyTorch，就升级了几乎所有算子；
- 仓库里也有几个手写的 Triton kernel，例如把 SwiGLU 换掉的 `torchtitan_recipes/overrides/fused_swiglu.py`，要在配置里显式打开；
- 表里每一行前向算子，都还有一个配对的反向在反向那一段运行。它们从哪来，是下一章的内容。

## 三、反向：每个前向都配一个反向

> **一个算子的反向由谁写、写在哪里，前向要为它留下什么？[^q2]**

### 1. 反向要用前向的输入

**反向**就是链式法则。SwiGLU 的逐元素部分是 $$s = \mathrm{silu}(y_1) \cdot y_2$$，其中 $$\mathrm{silu}(y_1) = y_1 \sigma(y_1)$$，$$\sigma$$ 是 sigmoid。损失对 $$s$$ 的梯度记作 $$g$$（从后面的层传回来），对两个输入的梯度是：

$$
\frac{\partial L}{\partial y_2} = g \cdot \mathrm{silu}(y_1), \qquad
\frac{\partial L}{\partial y_1} = g \cdot y_2 \cdot \sigma(y_1)\bigl(1 + y_1 (1 - \sigma(y_1))\bigr)
$$

两条公式里都有**前向的输入** $$y_1$$、$$y_2$$：反向要算，就得有人把它们留到反向。代入第二章的两个数（$$g$$ 都是 1）：$$y_1 = 1$$、$$y_2 = 2$$ 时，$$\sigma(1) = 0.7311$$，第二条公式是 2 × 0.7311 × (1 + 1 × 0.2689) = 1.8553，就是图里那一格。所以训练侧的每个算子在前向 kernel 之外多交两样东西：一个反向实现，和一份「前向要留下哪些张量」的声明。

### 2. PyTorch 自带的算子：一条求导规则决定保存什么

PyTorch 自带的算子，反向由一张表给出：`tools/autograd/derivatives.yaml`，v2.14.0 里有 688 条规则。前向时，PyTorch 按规则建出一张图，每个节点存着反向要用的张量。`h = silu(y1)`、`s = h * y2` 建出来的图：

![s = silu(y1) * y2 前向时建出的 autograd 图](/img/in-post/training-side-operators-autograd-graph.svg)

**说明**：

- 节点存什么，由规则的公式引用了什么决定。`mul` 的规则要用两个乘数，所以 `MulBackward0` 存 `h` 和 `y2`；`silu` 的规则要用输入，所以 `SiluBackward0` 存 `y1`；
- 反向从右上的节点出发，沿 `next_functions` 往下走，梯度最后写进叶子张量的 `.grad`；
- 节点存的是引用，不复制。保存几乎不花时间，代价是那块显存不能释放，也不能原地改写：改了，反向取用时会被版本号检查拦下。

**前向的输出列表也是为反向设计的**。`_fused_rms_norm` 就是例子：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：_fused_rms_norm 的反向节点从哪里来、保存什么
flowchart LR
    A1["<b>derivatives.yaml 的一条规则</b><br/>• 公式引用 input、weight、result1"]
    A2["<b>构建 PyTorch 时代码生成</b><br/>• 节点类 FusedRmsNormBackward0"]
    A3["<b>前向调用时</b><br/>• 建节点，存下三个张量"]
    A4["<b>反向时</b><br/>• 调用 _fused_rms_norm_backward"]
    A1 -- "读取规则" --> A2
    A2 -- "编进 libtorch" --> A3
    A3 -- "loss.backward()" --> A4
```

| 存下的张量 | 形状与类型 | 大小 |
|---|---|---:|
| `input` | [8192, 4096] bf16 | 64 MiB |
| `result1`，即 `rstd`（每行的均方根的倒数） | [8192, 1] float32 | 32 KiB |
| `weight` | 参数本身 | 不额外占显存 |

Table: `_fused_rms_norm` 为反向保存的张量（8192 个 token）

`rstd` 在前向里本来就要算。把它作为第二个输出交出来，多占 32 KiB，反向就不用对 8192 行各再求一次 4096 个数的平方和。推理用的 RMSNorm 只有一个输出，没有这回事。

> [!NOTE] 常见的坑：权重和输入类型不一致，RMSNorm 退回慢路径
> 把归一化层的权重单独留在 float32、激活却是 bf16，训练照样能跑，数值也对，但前向变慢、显存变多，日志里只出现一次警告。原因在 PyTorch 的 `rms_norm` 入口，它先比较类型：
>
> ```cpp title="aten/src/ATen/native/layer_norm.cpp：rms_norm_symint（PyTorch v2.14.0，节选）"
> if (weight_opt.has_value() && weight_opt.value().defined() &&
>     weight_opt.value().dtype() != input.dtype()) {
>   TORCH_WARN_ONCE(
>     "Mismatch dtype between input and weight: input dtype = ", input.dtype(),
>     ", weight dtype = ", weight_opt.value().dtype(),
>     ", Cannot dispatch to fused implementation."
>   );
>   return std::get<0>(rms_norm_composite(...));
> }
> ```
>
> 源码里 `if` 的条件和警告的最后一个参数各在一行，这里各折成两行；`rms_norm_composite` 的参数折成了 `(...)`。
>
> - 原因：`rms_norm_composite` 用 8 次 ATen 调用拼出 RMSNorm，不开编译时每次都是一个 kernel；其中几步还各存一份 float32 的中间结果，[8192, 4096] 的一份就是 128 MiB；
> - 定位：在 profiler 里看这一段是不是一串 `pow`、`mean`、`rsqrt`，而不是一个 `vectorized_layer_norm_kernel`；
> - 修法：把权重和激活放成同一类型（FSDP2 的 `MixedPrecisionPolicy(param_dtype=…)` 会把参数统一转成 bf16 再算），或者开 `torch.compile` 融合这串原语。

### 3. 什么时候自己写反向

用 PyTorch 自带的算子拼，反向自动就有，torchtitan 大多是这样。需要自己接手的是这三种情况：

- **想把几个小算子合成一个 kernel**。`silu` 和 `mul` 各启动一次 kernel，反向又各一次；写成一个 `torch.autograd.Function`，前向、反向可以各合成一个；
- **想自己决定存什么、以什么格式存**。`derivatives.yaml` 引用了什么就存什么，没得选；
- **想改梯度的写法**。torchtitan 的线性层默认走自己写的 `_LinearFunction`：反向仍是那两次 GEMM，但从第二个 micro-batch 起，权重梯度用 `addmm` 直接加进 `weight.grad`，不必先写出一份和权重一样大的临时梯度再相加。

**代价是公式的正确性要自己保证**：反向写错一个符号，前向照样对，损失也可能照样下降，只有梯度错，要用 float64 的小形状跑 `torch.autograd.gradcheck` 才查得出来。Megatron-LM 的 SwiGLU 就是自己写的，[第七章第 3 节](#3-swiglu自己写反向和-kernel换来保存格式)看它换来了什么。

打开 `torch.compile` 是另一条路：[AOTAutograd](# "tip: torch.compile 里负责训练的一层：在抓到的前向图上推出对应的反向图，合成一张联合图后再切成前向、反向两张图。") 把前向和反向放进同一张图，由编译器决定哪些中间结果保存、哪些在反向里重算，不用手写反向也能融合。torchtitan 的 `llama3_8b` 默认只编译三小段：SwiGLU、RoPE 和损失。下一章看它替 SwiGLU 省掉了什么。

怎样写反向、几种写法怎样选、`gradcheck` 怎样用，在[《带反向的算子》](/operators-with-backward.html)里。

## 四、为反向保存的张量：大小、格式与位置

### 1. 一层存多少

8192 个 token，FFN 中间维度 14336，bf16 每个元素 2 字节：一个 [8192, 14336] 的张量是 8192 × 14336 × 2 = 224 MiB。`F.silu(gate) * up` 这一段如果逐个算子执行，要存三个这样的张量：

| 节点 | 存下的张量 | 大小 |
|---|---|---:|
| `silu` | 它的输入 `gate` | 224 MiB |
| `mul` | 第一个乘数 `silu(gate)` | 224 MiB |
| `mul` | 第二个乘数 `up` | 224 MiB |
| 合计 |  | 672 MiB |

Table: SwiGLU 一段逐算子执行时，在一层里为反向保存的字节数（不开重计算）

`w2` 为自己的反向保存的输入不算在内。第二个张量可以由第一个再算一次 `silu` 得到，存它是浪费；但两条求导规则各存各的，谁也不知道对方存了什么。

编译器看得见整段，就能去掉这份浪费。torchtitan 给这一段套了 `torch.compile`：AOTAutograd 把前向和反向放进一张图，切开时发现 `silu(gate)` 在反向里重算一次就有，于是只留 `gate` 和 `up`。这两个正好是 `w13` 输出的两半，一共 448 MiB：

![SwiGLU 的前向与反向：逐算子执行留三份，编译后的联合图只留两份](/img/in-post/training-side-operators-joint-graph.svg)

| 执行方式 | 前向留给反向的 | 反向里重算的 | 一层 |
|---|---|---|---:|
| 逐算子 | `gate`、`silu(gate)`、`up` | 无 | 672 MiB |
| 编译这一段（torchtitan 默认） | `gate`、`up` | `silu(gate)`、`sigmoid(gate)` | 448 MiB |

Table: 同一段 SwiGLU，逐算子与编译后各为反向留下什么

把这一段交给 PyTorch 2.2.2 的 AOTAutograd 和 min-cut 分区器在 CPU 上切一次，切出的前向图返回的正是 `mul` 的结果、`gate`、`up` 三样。

### 2. 32 层叠起来的峰值

前向从第 1 层走到第 32 层，每层的节点都还没用过，保存的张量一层层堆上去；反向从第 32 层倒回来，每层用完就释放：

![torchtitan 一步训练中 SwiGLU 一段为反向保存的字节数](/img/in-post/training-side-operators-titan-memory.svg)

**说明**：

- **峰值在前向刚结束、反向刚开始的那一刻**。逐算子执行时是 32 × 672 MiB = 21 GiB；
- 虚线是 torchtitan 的默认做法，编译 SwiGLU 这一段：每层只留 `gate` 和 `up`，峰值降到 14 GiB；
- 图里只画了 SwiGLU 一段。整层还有 attention、两个 RMSNorm、各个线性层保存的张量，形状都是同样的三角形，叠在一起就是第二章显存表里「保存的激活」那一行。

### 3. 三种省法

同一份保存的张量，省法只有三类：

| 省法 | 做什么 | 换来的 | 代价 |
|---|---|---|---|
| 不存，用时重算 | 反向走到这里时把前向再跑一遍 | 整份都省下 | 多花计算；这一段必须能重放 |
| 换位置 | 前向时搬到 CPU 内存，反向前搬回 | 整份都省下 | 走 PCIe，慢；要和计算重叠 |
| 换格式 | 存低精度的副本，如 FP8 | 省一半 | 反向用的是有误差的副本 |

Table: 省保存量的三类办法

**搬到 CPU 划不划算**：拿一层 SwiGLU 的 448 MiB（`gate` 与 `up`）算，PCIe Gen5 单向 64 GB/s，搬一次约 7.3 ms，32 层 235 ms；而 32 层前向的投影 GEMM 按 H100 峰值算只要约 116 ms。**搬的时间是算的两倍，藏不进计算里**。

**链路快的机器上，结论会反过来**：GB300 的 CPU 与 GPU 之间是 NVLink-C2C，torchtitan 的 `llama3_8b_activation_offload` 配置把每层的输入和 attention 留下的张量搬到 CPU，注释里记的实测是 4 块 GB300、开整步 CUDA graph 和 NUMA 绑定时，峰值显存少 8.4 GiB，吞吐不变。

换格式要能插手「存什么」，PyTorch 自带的算子做不到，要自己写反向。所以在 PyTorch 原生的栈里、走 PCIe 的机器上，主要靠第一种，下一章展开；第三种见第七章。

## 五、重计算：被重算的一段要能重放

> **重计算让一段前向在反向时再跑一遍，凭什么第二遍和第一遍得到同样的结果？[^q3]**

**重计算**（activation checkpointing）是拿时间换显存：前向时某一段只留下它的输入，中间结果不存；反向走到这一段时，用留下的输入把前向再跑一遍，重新得到中间结果，再接着做反向。

![三层模型不重算与重计算的执行顺序](/img/in-post/operators-with-backward-recompute.svg)

### 1. 按区域决定存还是重算

整层都重算，省得最多，也多算得最多。更细的做法是对一层里的每段计算单独决定：**重算起来贵的存，便宜的重算**。

torchtitan 用 [torch_remat](# "tip: PyTorch 团队单独发布的重计算库（meta-pytorch/remat）。torchtitan v0.5.0 钉的是 0.2.3。") 做这件事。模型代码把贵的计算各包成一个有名字的**区域**（region）：一层里有四个线性层的 GEMM 和一个 attention。配置只写哪些区域存、哪些重算：

- 不在任何区域里的算子一律重算：RMSNorm、RoPE、SwiGLU、残差相加，只是把输入再读一遍，便宜；
- `llama3_8b` 用的 `DefaultActivationRematConfig` 写的是 `save_regions=["*"]`，声明过的区域全部保存。它另外列了一条只对 [MoE](# "tip: Mixture of Experts，混合专家：FFN 换成多个专家，每个 token 只经过其中几个。") 的专家层生效的重算规则，Llama 用不到。

保存一个区域，留下的是两样东西：它的反向要用的输入，和后面被重算的代码要读的输出。套到 Llama 3 8B 的一层上：

![torchtitan 默认重计算配置对 Llama 3 8B 一层中每段计算的决定](/img/in-post/training-side-operators-remat-regions.svg)

**说明**：

- `w13` 的输出要留，因为 SwiGLU 在反向前要重算，得有 `gate`、`up` 可读。FFN 代码里那行 `remat.recompute_needs_tensor(gate_up_T2F)` 声明的就是这件事；
- `w2` 的输入是 SwiGLU 的输出，重算 SwiGLU 时会重新得到，不留；`w2` 的输出后面没有被重算的代码去读，也不留；
- 一层约 736 MiB（层输入加四个输出，未计 attention 的小张量，也没有用显存分析实测），32 层约 23 GiB，就是第二章显存表里激活那一行。

### 2. 四档的账

#### 2.1 各省多少、多算多少

保存量最大的一项是 `w13` 的 448 MiB，所以在默认配置和整层重算之间还有一档：只把 `w13` 也改成重算，写法是 `ActivationRematConfig(save_regions=["*"], recompute_regions=["feed_forward.w13.*"])`。四档的保存量和多出的计算（只算投影 GEMM，一层前向 3.57 TFLOP）：

| 档位 | 一层保存 | 32 层 | 反向前多算的投影 GEMM（一层） |
|---|---:|---:|---:|
| 不重算 | 约 1088 MiB | 约 34 GiB | 0 |
| 默认：声明的区域都存 | 约 736 MiB | 约 23 GiB | 0，只重算 RMSNorm、RoPE、SwiGLU |
| 再重算 `w13` | 约 288 MiB | 约 9 GiB | `w13` 1.92 TFLOP |
| `FullActivationRematConfig`：整层重算 | 只存层输入 64 MiB | 2 GiB | 整层前向 3.57 TFLOP |

Table: torchtitan 四档重计算在 Llama 3 8B 一层上的账（8192 个 token，估算）

一层前向加反向的投影 GEMM 约是前向的 3 倍，10.7 TFLOP。多算的部分占它的比例：默认是 0，再重算 `w13` 约 18%，整层重算约 33%。**默认这一档省掉约三分之一的激活，一次 GEMM 都不多算**，所以可以一直开着。

#### 2.2 算例：micro-batch 从 1 条序列加到 4 条

80 GB 的 H100 放不放得下？模型状态每卡 16.1 GB 不变，激活随 token 数变成 4 倍：

| 档位 | 1 条序列 | 4 条序列 | 加上 16.1 GB 模型状态 | 80 GB 放得下吗 |
|---|---:|---:|---:|---|
| 默认 | 23 GiB | 92 GiB = 98.8 GB | 114.9 GB | 放不下 |
| 再重算 `w13` | 9 GiB | 36 GiB = 38.7 GB | 54.8 GB | 放得下，多算约 18% |
| 整层重算 | 2 GiB | 8 GiB = 8.6 GB | 24.7 GB | 放得下，多算约 33% |

Table: 三档重计算在 4 条序列时的每卡显存（8 卡 FSDP，估算，不计临时张量）

不想多算，就不加到 4 条：2 条序列配默认档，49.4 + 16.1 = 65.5 GB，放得下，再用两次梯度累加凑够同样的批大小。**先算够不够，再算多花的时间占一步多少**，不要凭「重计算慢」的印象直接排除。

### 3. 能重放：恢复随机数状态

重计算对算子的要求是**能重放**：第二遍要和第一遍给出同样的结果。GEMM、RMSNorm、`silu` 这些确定性的算子自然满足；用到随机数的算子（dropout、带随机的路由）不行，要靠框架把随机数状态恢复到第一遍开始时的值：

![重算 dropout 时恢复与不恢复随机数状态](/img/in-post/operators-with-backward-dropout.svg)

**说明**：

- 第一遍丢掉的是第 0、3 个数。重算时随机数状态没恢复，丢的变成了另外几个，梯度就对应另一个网络；
- **形状都对，程序不报错，损失也照样能算**，只是梯度错了；
- PyTorch 自带的 `torch.utils.checkpoint` 默认 `preserve_rng_state=True`：第一遍前存下 CPU 和当前显卡的默认随机数状态，重算前写回。算子自己另建的 `torch.Generator` 不在其中，不会被恢复；
- torchtitan 的重计算不替你存随机数：`preserve_rng_state` 必须为 `False`，写成 `True` 直接抛 `ValueError`。区域里要用随机数，得自己登记一个 `RecomputeStateHook`，写明重算前怎样恢复；
- Llama 3 的预训练不用 dropout，两种做法对它都没有差别。

`torch.utils.checkpoint` 的实现、重计算对算子的三条要求，见[《带反向的算子》的「重计算：不存，用时再算」](/operators-with-backward.html#八重计算不存用时再算)。

## 六、融合优化器

> **AdamW 的三种实现算的是同一个公式，为什么 fused 快？参数为什么不能直接用 bf16 存？[^q4]**

### 1. 三种实现的访存与 kernel 数

AdamW 每一步对每个参数做 8 个逐元素运算（权重衰减、更新两个矩、算分母、更新参数），读写的是参数、梯度和两个矩 `exp_avg`、`exp_avg_sq`。两个矩各和参数一样大，跨步累积，随 checkpoint 跨任务。PyTorch 的 `torch.optim.AdamW` 有三种实现，差别在这 8 步怎样落到 kernel 上。分成 8 个小运算，每个数要进出显存 20 次；合成一个 kernel，中间结果留在寄存器里，只要 7 次：

![八个小运算与一个融合 kernel 各读写每个数几遍](/img/in-post/fused-optimizer-operators-passes.svg)

20 次是这样数出来的（p 是参数，g 是梯度，m、v 是两个矩，d 是临时的分母）：

| 步 | 运算 | 读 | 写 | 次数 |
|---:|---|---|---|---:|
| 1 | p 乘 (1 − 学习率 × 权重衰减) | p | p | 2 |
| 2 | m 向 g 靠近一点 | m、g | m | 3 |
| 3 | v 乘 β₂ | v | v | 2 |
| 4 | v 加 (1 − β₂) × g² | v、g | v | 3 |
| 5 | d = v 的平方根 | v | d | 2 |
| 6 | d 除以偏差修正 | d | d | 2 |
| 7 | d 加 ε | d | d | 2 |
| 8 | p 减去 步长 × m ÷ d | p、m、d | p | 4 |
| 合计 |  |  |  | 20 |

Table: AdamW 拆成 8 个小运算时，每个数进出显存的次数

融合后，一个 kernel 读一次 p、g、m、v，写一次 p、m、v，一共 7 次；d 只活在寄存器里。

| 实现 | 怎样执行 | kernel 启动 | 每个参数的显存读写 |
|---|---|---|---|
| `for-loop` | 对每个参数张量依次做 8 个运算 | 8 × 参数张量数 | 20 次，80 字节 |
| `foreach` | 8 个 `torch._foreach_*` 运算，每个一次处理一组张量 | 8 个运算，每个按块分批 | 20 次，80 字节 |
| `fused` | 一次 `torch._fused_adamw_`，8 步在一个 kernel 里做完 | 1 个运算，按块分批 | 7 次，28 字节 |

Table: torch.optim.AdamW 三种实现的 kernel 数与访存（参数、梯度、两个矩都是 float32）

**说明**：

- 算一下例子：Llama 3 8B 共 8,030,261,248 个参数、torchtitan 里是 195 个参数张量（32 层 × 每层 6 个，加词嵌入、最后的归一化和输出层；q、k、v 合成了一个 `wqkv`，gate、up 合成了一个 `w13`）。假设 8 卡 FSDP，每卡约 10.04 亿个参数：for-loop 每步读写约 80 GB，按 3.35 TB/s 约 24 ms，启动 8 × 195 = 1560 次 kernel；fused 读写约 28 GB，约 8.4 ms。**融合优化器省的是访存和 kernel 启动**；
- torchtitan 的 `AdamW.Config.fused` 默认是 `True`，构造优化器时显式传下去。这一步不能省：PyTorch 的 `adam.py` 在 `fused` 和 `foreach` 都没指定时默认用 `foreach`。

### 2. 参数用 float32 存

第二章的例子里，梯度是 0.7311 也好、−0.2384 也好，第一步的更新量都是学习率 0.0003。Adam 的更新量由学习率定尺度，而 bf16 只有 8 位有效位，1.0 往下相邻的可表示数差 1/256 ≈ 0.0039，一次 0.0003 的更新不到它的一半：

![bf16 在 1.0 附近的可表示数与一次 -0.0003 的更新](/img/in-post/training-side-operators-bf16-update.svg)

在 PyTorch 2.2.2（CPU）上实算：bf16 的 1.0 减 0.0003，结果是 1.0；连续减 100 次仍是 1.0；float32 减 100 次是 0.9700。**参数直接用 bf16 存，大部分更新会被舍入掉，训练看起来在跑、参数却不动**。所以混合精度训练的标准做法是：算用 bf16，参数、两个矩用 float32 存。torchtitan 的参数本身就以 float32 存，FSDP 在算某一层之前 all-gather 时才转成 bf16。

### 3. DTensor 对算子的要求

torchtitan 用 FSDP2 时，参数是 [DTensor](# "tip: PyTorch 的分布式张量：一个逻辑张量加上它在设备网格上的放置方式（Shard、Replicate）。")，对 DTensor 调用任何算子都要先查这个算子的分片策略，没有注册策略的算子直接报错。`_fused_adamw_` 列在逐元素算子表里，各卡在本地分片上更新，不需要通信；`_fused_rms_norm` 有专门的策略，只能沿归一化维度之外的维度切。**一个新的训练算子要进 torchtitan 这样的原生栈，除了前向、反向，还要有 DTensor 的分片策略**。

AdamW 的手算、三种实现的源码、怎样自己写一个融合 kernel，见[《融合优化器》](/fused-optimizer-operators.html)。

> [!NOTE] 换成 Muon，这一章哪些还成立
> 一些新的大模型配方改用 Muon 更新二维的权重矩阵，其余参数仍用 AdamW；torchtitan v0.5.0 的 Kimi K3 配方、Megatron-LM core_v0.21.0 都支持。它和 AdamW 的差别正好落在算子上：
>
> - **不再是逐元素运算**。更新前要把动量矩阵近似正交化，用的是几轮矩阵乘（PyTorch 的 `torch.optim.Muon` 用 Newton–Schulz 迭代），所以「合成一个逐元素 kernel」的办法不适用；
> - **不能只看本地分片**。正交化要用整个矩阵，权重切在几张卡上时要先重新分布，这一步多出通信；
> - **状态少一份**：每个参数只存一个动量，AdamW 存两个矩。
>
> 迭代怎样手算、怎样按形状成批、矩阵切在几张卡上时怎样算，见[《融合优化器》的「Muon：更新要做矩阵乘的优化器」](/fused-optimizer-operators.html#十一muon更新要做矩阵乘的优化器)。

## 七、换成 Megatron-LM + TE，哪几行变了

> **同样是 Llama 3 8B 的一层，换到 Megatron-LM + TE，哪些算子换了实现？多出来的 FP8 scale 为什么要进 checkpoint？[^q5]**

前面五章讲的反向、保存、重算、优化器，在 Megatron-LM 里一样都不少，变的是由谁实现、放在哪一层。例子换成它自带的 `examples/llama/train_llama3_8b_h100_fp8.sh`：8 卡，micro-batch 1，序列长 8192，`--global-batch-size 128`，每卡每步累加 16 个 micro-batch，打开 FP8 训练。

### 1. 一层的模块变了

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Llama 3 8B 一层在两种做法里的模块边界（8192 个 token）
flowchart LR
    subgraph TT["torchtitan v0.5.0"]
        direction TB
        T1["<b>attention_norm</b><br/>• nn.RMSNorm → _fused_rms_norm"]
        T2["<b>wqkv</b><br/>• nn.Linear → cuBLAS"]
        T3["<b>varlen attention</b><br/>• PyTorch 的 varlen_attn<br/>• 先试 cuDNN，再试 FlashAttention"]
        T4["<b>wo</b><br/>• nn.Linear → cuBLAS"]
        T5["<b>ffn_norm</b><br/>• nn.RMSNorm → _fused_rms_norm"]
        T6["<b>w13</b><br/>• nn.Linear → cuBLAS<br/>• gate、up 合成一个矩阵"]
        T7["<b>SwiGLU</b><br/>• torch.compile 融合前向与反向"]
        T8["<b>w2</b><br/>• nn.Linear → cuBLAS"]
        T1 -- "[8192, 4096]" --> T2
        T2 -- "Q、K、V" --> T3
        T3 -- "[8192, 4096]" --> T4
        T4 -- "加残差" --> T5
        T5 -- "[8192, 4096]" --> T6
        T6 -- "[8192, 2, 14336]" --> T7
        T7 -- "[8192, 14336]" --> T8
    end
    subgraph MG["Megatron-LM core_v0.21.0 + TE v2.22.0"]
        direction TB
        M1["<b>linear_qkv</b><br/>• TELayerNormColumnParallelLinear<br/>• RMSNorm 与 QKV 投影在一个模块里"]
        M3["<b>core_attention</b><br/>• TEDotProductAttention<br/>• FlashAttention、cuDNN、非融合三选一"]
        M4["<b>linear_proj</b><br/>• TERowParallelLinear"]
        M6["<b>linear_fc1</b><br/>• TELayerNormColumnParallelLinear<br/>• RMSNorm 与 gate、up 投影在一个模块里"]
        M7["<b>TritonSwiGLUFunction</b><br/>• Megatron 的 autograd.Function<br/>• 前向、反向各一个手写 Triton kernel"]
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

- **两处 RMSNorm 都并进了后面的线性层**，一层从 8 步变成 6 步。归一化的输出不必先写回显存，再读出来给 GEMM；
- **gate、up 两边都合成一个矩阵**，只是排法不同：`linear_fc1` 输出 [8192, 28672]，前一半是 gate、后一半是 up；torchtitan 的 `w13` 多一维，输出 [8192, 2, 14336]；
- **SwiGLU 从编译器生成变成手写**：Megatron 自己写 `autograd.Function`，前向、反向各一个 Triton kernel。

这些换法写在层规格里：

```python title="megatron/core/models/gpt/gpt_layer_specs.py：dense 层用 TE 时的子模块（core_v0.21.0，节选）"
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

### 2. 逐行对照两种做法

最后一列用[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)一篇的四层说法：厂商基础库（cuBLAS、cuDNN、NCCL）、独立领域库（TE、FlashAttention）、框架与编译器（ATen、Inductor、PyTorch 的优化器）、引擎专属（框架自己维护的融合算子）。

| 计算 | torchtitan v0.5.0（`llama3_8b`） | Megatron-LM core_v0.21.0 + TE v2.22.0 | Megatron 侧所在的层 |
|---|---|---|---|
| 归一化 | `nn.RMSNorm` → `F.rms_norm` → CUDA 上的 `_fused_rms_norm`，前向多返回一个 `rstd` 给反向用 | 与后面的线性层融在 `TELayerNormColumnParallelLinear` 里 | 独立领域库 |
| 投影 | `nn.Linear` 的子类 → cuBLAS | TE 的线性层，GEMM 走 cuBLASLt | 独立领域库 → 厂商基础库 |
| attention | 默认 `varlen`：PyTorch 的 `varlen_attn`，先试 cuDNN，再试 FlashAttention；可选 `flex`、`flex_flash`；语言模型不支持 `sdpa` | `TEDotProductAttention`，在 FlashAttention、基于 cuDNN 的 FusedAttention、非融合实现之间选；`--attention-backend` 默认 `auto` | 独立领域库 |
| MLP 激活 | `F.silu(gate) * up`，默认由 `torch.compile` 融合 | 入口 `bias_swiglu_impl`；Llama 没有 bias，装了 Triton 就走 `TritonSwiGLUFunction`，前向与反向都是手写的 Triton kernel | 引擎专属 |
| 损失 | `F.cross_entropy`，按块计算，默认开编译 | `--cross-entropy-loss-fusion` 打开时用自己的 `fused_vocab_parallel_cross_entropy` | 引擎专属 |
| 优化器 | `torch.optim.AdamW`，`fused` 默认为真 | 依次尝试 TE 的 `FusedAdam`、Apex 的 `FusedAdam`、`torch.optim.AdamW` | 独立领域库，回退时到框架 |
| 通信 | FSDP2 / DTensor 经 `torch.distributed` 调 NCCL | 分布式优化器经 `torch.distributed` 调 NCCL | 厂商基础库 |

Table: 一步训练的算子来源：torchtitan 与 Megatron-LM + TE

逐行看，变得最多的是归一化、attention 和激活，投影和通信最后还是落到同样的厂商库。下面三节看 SwiGLU、重计算、优化器各换来了什么。

### 3. SwiGLU：自己写反向和 kernel，换来保存格式

Megatron-LM 的 SwiGLU 是自己写的 `torch.autograd.Function`（`TritonSwiGLUFunction`），保存什么由它自己说了算：

- **只存输入一个张量**，也就是 `linear_fc1` 的输出。`sigmoid` 和 `silu` 在反向里重算，和 torchtitan 编译后留下的一样多；
- **还能存成 FP8**。打开 `--activation-func-fp8-input-store`，存的是输入的 FP8 副本，再减半。编译器不会替你做这一步，要自己写反向才有。转换不带 scale，绝对值超过 448 的变成 448，很小的变成 0，所以反向算出的梯度带一点误差；前向的输出不受影响；
- 前向、反向各是一个手写的 Triton kernel。没装 Triton 时退回 `SwiGLUFunction`：保存的东西相同，但 FP8 副本要先整个转回 bf16，反向时临时多出 448 MiB。

源码、FP8 副本怎样取用、什么时候退回，见[《带反向的算子》](/operators-with-backward.html#2-megatron-lm-的-swigluautogradfunction)。

#### 3.1 四种写法各存多少

| 写法 | 保存的张量 | 一层 | 32 层 |
|---|---|---:|---:|
| PyTorch 原语，逐算子执行 | 三个 [8192, 14336] bf16 | 672 MiB | 21 GiB |
| PyTorch 原语，编译这一段（torchtitan 默认） | 两个 [8192, 14336] bf16，合起来是 `w13` 的输出 | 448 MiB | 14 GiB |
| Megatron，bf16 保存 | 一个 [8192, 28672] bf16 | 448 MiB | 14 GiB |
| Megatron，FP8 保存 | 一个 [8192, 28672] FP8 | 224 MiB | 7 GiB |

Table: 四种 SwiGLU 写法为反向保存的字节数（Llama 3 8B，8192 个 token，不开重计算）

![一步训练中 Megatron 的 SwiGLU 为反向保存的字节数](/img/in-post/training-side-operators-saved-memory.svg)

和第四章的图是同样的三角形，FP8 保存把它再压矮一半。

#### 3.2 三种省法的账

第四章列的三种省法在这里都能用，差别要算账。时间按 H100 的峰值 989 TFLOPS、3.35 TB/s、PCIe Gen5 单向 64 GB/s 算，是下限：

| 省法 | 一层省多少 | 一层多花多少时间 | 32 层合计 | 别的代价 |
|---|---:|---:|---:|---|
| `fp8_input_store` | 224 MiB | 前向一次转换，约 0.21 ms | 省 7 GiB，多约 7 ms | 反向梯度带量化误差 |
| 卸载 SwiGLU 的输入到 CPU | 448 MiB | 前向、反向各搬一次，各约 7.3 ms | 省 14 GiB，前向多搬约 235 ms | 要和计算重叠<br/>与重计算互斥 |
| 重算整个 MLP（`recompute_modules=["mlp"]`） | 至少 672 MiB（SwiGLU 输入 448 + `linear_fc2` 输入 224） | `linear_fc1`、`linear_fc2` 两个 GEMM 再跑一遍，约 2.9 ms | 省至少 21 GiB，多约 93 ms | 被重算的一段必须能重放（第五章） |

Table: 三种省法在 Llama 3 8B 一层上的账（8192 个 token，H100 峰值估算）

**说明**：

- 作为对照，一层前向的投影 GEMM 约 3.57 TFLOP，前向加反向约 3 倍，32 层约 343 TFLOP，理想情况下约 347 ms；
- `fp8_input_store` 的梯度误差有实测：[64, 512] 的随机输入上，用 FP8 副本算出的梯度相对误差是 2.9%，只做 bf16 舍入是 0.17%（[《带反向的算子》的「存低精度」](/operators-with-backward.html#3-存低精度)）；
- 前两种由算子在 `forward` 里配合（转类型、经 `save_for_backward` 保存好让卸载机制看得到），第三种要求算子能被重放；Megatron-LM 的 `TransformerConfig` 不允许卸载和重计算同时打开，校验时抛 `ValueError("CPU offloading does not work when activation recomputation is enabled")`。

#### 3.3 算例：峰值多了约 5 GiB，用哪种

显存分析显示峰值比 80 GB 多了约 5 GiB。一步的投影 GEMM 约 347 ms。

1. `fp8_input_store` 省 7 GiB，够；时间多约 7 ms，约占一步计算的 2%；
2. 卸载能省 14 GiB，但前向要搬 235 ms，而 32 层前向的 GEMM 只有约 116 ms（347 ms 的三分之一），盖不住；
3. 重算 MLP 省得最多（21 GiB 以上），但多 93 ms，约 27%。

结论：先开 `fp8_input_store`，再用一次几千步的收敛对比确认损失曲线和 bf16 保存重合；曲线分开了，改成重算。

> [!NOTE] 序列长换成 16384、差 12 GiB 时怎么选
> 激活翻倍，一步的计算也翻倍到约 693 ms。
>
> 1. 每层的 SwiGLU 输入变成 896 MiB，`fp8_input_store` 每层省 448 MiB，32 层省 14 GiB，够；时间也翻倍，约 13 ms，比例仍是 2%；
> 2. 上一个算例里的精度风险不变；重算 MLP 在序列加倍后省 42 GiB 以上、多约 186 ms（GEMM 量也翻倍），仍占一步的 27%；
> 3. 卸载要搬的量和计算量同比增长：前向搬约 470 ms，前向的 GEMM 约 231 ms，仍然盖不住。
>
> 结论：FP8 保存和重算两条路都够，选哪条取决于精度实验。

### 4. 重计算：按模块切，随机数多存三份

Megatron-LM 按**模块**切：`recompute_granularity` 为 `full` 时整层重算；为 `selective` 时只重算 `recompute_modules` 列出的子模块，默认 `["core_attn"]`，还可以选 `"mlp"`、`"layernorm"`、`"moe_act"` 等。

| 对比项 | torchtitan（`DefaultActivationRematConfig`） | Megatron-LM `recompute_granularity="selective"` |
|---|---|---|
| 决定单位 | 模型代码声明的区域（一个 GEMM、一次 attention），其余一律重算 | 子模块（`core_attn`、`mlp`……），其余一律保存 |
| 默认重算什么 | RMSNorm、RoPE、SwiGLU 这些不在区域里的算子 | `core_attn` |
| 实现 | `torch_remat` | Megatron 自己的 `CheckpointFunction`；FP8 时用 TE 的 `checkpoint` |
| 随机数状态 | 不自动存，要自己登记 `RecomputeStateHook` | CPU、CUDA 默认状态，加 RNG tracker 里的所有命名状态 |

Table: 两种做法的重计算粒度

随机数要多存，是因为张量并行：一层被切到两张卡上时，两张卡的 dropout 要丢不同的位置；而切分之外的随机算子，两张卡又必须一样。一个默认状态不够用，Megatron-LM 用 `CudaRNGStatesTracker` 管三个有名字的状态：

![两张卡的 RNG tracker 与 CheckpointFunction 存下的随机数状态](/img/in-post/training-side-operators-rng-tracker.svg)

**说明**：

- 重算之前，CPU、CUDA 默认状态和 tracker 里的三个状态全部写回第一遍的值，重算后再换回来。一个 CUDA 状态只有 16 字节，代价可以忽略；
- 约束在接口上：**随机算子必须从 tracker 取随机数**，自己另建 `torch.Generator` 的不会被恢复；
- Llama 的示例脚本显式写了 `--attention-dropout 0.0 --hidden-dropout 0.0`。`TransformerConfig` 里两者默认是 0.1，忘了改就会用到这套机制。

### 5. 优化器：换了库，也换了参数的放法

#### 5.1 用谁的 Adam：看装了哪个库

Megatron-LM 在导入时依次尝试 TE 的 `FusedAdam`、Apex 的 `FusedAdam`，都没装才用 PyTorch 的 `torch.optim.AdamW`。退到最后一级要留意两点：

- **不再融合**。Megatron-LM 构造时没有传 `fused`，PyTorch 默认用 `foreach`，读写量从每参数 28 字节变成 80 字节，日志里只有一次警告；
- **低精度的矩用不了**。`--use-precision-aware-optimizer`（把两个矩存成 bf16 等）要靠 TE，没装会在校验时报错；同时打开 `optimizer_cpu_offload` 时例外，那时用的是 Megatron-LM 自己的优化器。

回退的源码和流程图见[《融合优化器》](/fused-optimizer-operators.html#2-megatron-lm按导入是否成功在三个库之间回退)；这种「按导入是否成功」和 vLLM「按能力声明逐个检查」的对比，见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

#### 5.2 bf16 参数旁边另存一份 float32

torchtitan 的参数本身就是 float32，算的时候才转成 bf16。Megatron-LM 反过来：模型参数是 bf16，分布式优化器给自己负责的那一片另存一份 float32 副本，叫 `main_param`。每步在副本上更新，再拷回 bf16：

![bf16 参数旁边的 float32 副本：小更新在副本里攒够了，bf16 才动一格](/img/in-post/training-side-operators-main-param.svg)

**说明**：

- 参数是 1.0，每步加 0.0003。副本每一步都在变；拷回 bf16 时舍入，前 13 步仍是 1.0；
- 第 14 步副本到了 1.0042，越过 1.0 和下一格 1.0078125 的中点 1.00390625，bf16 才跳到 1.0078125；
- 没有副本，每一步都从 1.0 加起，永远舍回 1.0。

两边目的一样，都是不让 0.0003 的更新被舍入掉，只是 float32 那份放在模型里还是放在优化器里。

#### 5.3 梯度累加用什么类型

梯度累加也会碰到舍入。Megatron-LM 每个参数有一块 `main_grad` 缓冲区，16 个 micro-batch 的梯度依次加进去；缓冲区的类型 bf16 训练时默认是 float32，示例脚本却加了 `--grad-reduce-in-bf16`，累加和跨卡归约都用 bf16。拿 16 份随机梯度（每份 100 万个元素，标准差 $$10^{-3}$$）在 CPU 上试：

| 累加方式 | 相对误差 |
|---|---:|
| float32 缓冲区 | $$7.7 \times 10^{-8}$$ |
| 每份梯度舍入成 bf16，再用 float64 求和 | 0.17% |
| bf16 缓冲区逐份累加 | 0.53% |

Table: 16 个 micro-batch 的梯度在不同缓冲区里累加的误差（PyTorch 2.2.2 CPU 实算）

示例脚本接受这份误差，换来的是梯度缓冲区和跨卡通信的量都减半。这是一个训练配方上的取舍，不是默认行为。

### 6. FP8 训练：多一份跨迭代的状态

FP8 能表示的范围很窄（[E4M3](# "tip: FP8 的一种格式：4 位指数、3 位尾数，最大 448。") 最大 448，很小的数会变成 0），张量要先乘一个 scale 放大到合适的范围再转换。训练时权重和激活每步都在变，scale 也得跟着变。Megatron-LM 的 `fp8_recipe` 默认 `"delayed"`：**这一步用的 scale，由前面若干步记下的 [amax](# "tip: absolute maximum，一个张量所有元素绝对值的最大值。") 决定**，不等这一步的张量算出来。例如历史里最大的 amax 是 4，这一步的 scale 就是 448 ÷ 4 = 112。

为什么要乘 scale、历史怎样一步步更新，见[《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html#三用历史定-scaledelayed-scaling)。

于是每个 TE 线性层都带着一份每步更新、一直留着的状态。以只有一个 GEMM 的 `linear_fc1` 为例，按示例脚本的 `--fp8-amax-history-len 1024`：

| 字段 | 形状与类型 | 大小 | 含义 |
|---|---|---:|---|
| `scaling_fwd.scale` | [3] float32 | 12 B | 输入、权重、输出各一个 scale |
| `scaling_fwd.amax_history` | [1024, 3] float32 | 12 KiB | 最近 1024 步，三个量化点各自的 amax |
| `scaling_bwd.scale` | [2] float32 | 8 B | 输出梯度、输入梯度各一个 |
| `scaling_bwd.amax_history` | [1024, 2] float32 | 8 KiB | 最近 1024 步的 amax |

Table: linear_fc1 的 delayed scaling 状态（amax_history_len = 1024）

一层有 `linear_qkv`、`linear_proj`、`linear_fc1`、`linear_fc2` 四个这样的模块，约 80 KiB；32 层约 2.5 MiB。

#### 6.1 跨迭代带来的三条约束

比起参数和优化器状态，这点显存可以忽略，要紧的是它**跨迭代**，带来三条约束：

1. **checkpoint 必须带上它**。它不是参数也不是 buffer，`state_dict()` 收不到，要靠 TE 另外打包。不带的话，恢复后 `scale` 回到全 1、`amax_history` 全零，和不中断的训练数值上不再一致；
2. **关掉 `reduce_amax` 时每张卡都要存**。默认打开，同一组的卡先对 amax 取最大，scale 都一样；关掉后各卡不同，每张卡都得存自己的那份；
3. **重算必须用第一遍的 scale**。重算发生在反向里，那时 scale 可能已经更新过。TE 在第一遍时各复制一份，重算时换回，用完再恢复。所以 Megatron-LM 打开 FP8 时改用 TE 的 `checkpoint`。

第一条约束在数据结构上是这样的：TE 的 `get_extra_state()` 把四个张量连同配方从 `fp8_meta` 里取出，打包成一个一维 `uint8` 张量，以 `<模块名>._extra_state` 为键混在 `state_dict` 里。

![linear_fc1 的 fp8_meta 与 state_dict 里的 _extra_state](/img/in-post/training-side-operators-fp8-extra-state.svg)

第三条约束，连同上一节的随机数，一步一步看：

{% include anim.html name="training-side-operators-recompute-state-steps" title="重计算前后 RNG 状态与 FP8 scale 暂存、换回、恢复的逐步演示（只画一个 RNG 状态和一个 scale）" %}

#### 6.2 torchtitan 的 FP8：没有跨迭代的状态

torchtitan 也能做 FP8 训练：配置里加一个 `MXFP8LinearTransform`，它把线性层换成 `MXFP8Linear`，量化部分来自 [torchao](# "tip: PyTorch 官方的量化与低精度训练库，单独发版。")，要 Blackwell 及以后的 GPU。它用的是另一种定法，MXFP8：每 32 个数共用一个 scale，量化时当场从这 32 个数里算出来，用完就丢，**没有跨迭代的状态**，也就没有上面三条约束；代价是每 32 个数多存 1 字节的 scale。Llama 3 8B 的默认配置不开它。

推理也可以用 FP8，但 scale 在离线量化时就定下、随权重一起加载，运行时不变。**会随训练演化、又要跨任务保留的算子状态，只在训练侧出现**。scale 的几种定法、TE 里的源码与约束，见[《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html)。

### 7. 两种分层各换来什么

| 对比项 | torchtitan | Megatron-LM + TE |
|---|---|---|
| 算子主要由谁维护 | PyTorch | TE，加 Megatron 自己的融合算子 |
| 换来什么 | 装上 PyTorch 就能用，算子随它升级；反向自动有 | 归一化并进线性层；线性层和 attention 都有 FP8，scale 的定法可选；保存格式可以自己定 |
| 付出什么 | 融合靠编译器，保存格式由编译器和自动求导定；FP8 另靠 torchao，只管线性层，要 Blackwell 及以后 | 多一个要对齐版本的库；反向的正确性、状态的恢复由框架自己负责 |
| 缺了会怎样 | 没有备选，也就没有回退 | 没装 TE 和 Apex 时，优化器只发一次警告就退到 PyTorch 的 `foreach`，读写量是 fused 的约 2.9 倍 |

Table: 两种训练分层的取舍

两边的差别不在「谁更快」，而在**把算子交给哪一层维护**。这件事对整个算子库意味着什么，放在[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)里讲。

## 八、本文小结

1. **一步训练是前向、反向、优化器三段**：前向时 autograd 建图、存激活，反向沿图倒走、用完就释放，优化器每步一次。torchtitan 8 卡时每卡的模型状态是每个参数 16 字节、约 16.1 GB，不随序列长度变；能动的是激活。
2. **PyTorch 原生的一步几乎全用 PyTorch 自带的算子**：`_fused_rms_norm`、`varlen_attn`、编译器融合的 SwiGLU、fused AdamW，矩阵乘和通信落到 cuBLAS 与 NCCL。默认路径上没有一个 kernel 是 torchtitan 自己写的。
3. **训练算子多出来的都是状态**，按活多久排：
   - 反向：每个前向配一个反向和一份保存声明。`_fused_rms_norm` 为反向多返回一个 32 KiB 的 `rstd`；
   - 为反向保存的张量：SwiGLU 一段逐算子执行时一层 672 MiB，编译后 448 MiB；32 层的峰值在前向刚结束时，分别是 21 GiB 和 14 GiB；
   - 重计算：四档一层保存约 1088、736、288、64 MiB，多算的 GEMM 是 0、0、约 18%、约 33%。被重算的一段要能重放，随机数状态要恢复；
   - 优化器状态：两个矩活过整个训练、进 checkpoint，参数也要用 float32 存。fused AdamW 每步每个参数读写 28 字节，foreach 是 80 字节。
4. **换成 Megatron-LM + TE，这几样一个不少，换的是实现和位置**：两处 RMSNorm 并进线性层；SwiGLU 自己写反向和 Triton kernel，一层存 448 MiB，用 FP8 存是 224 MiB；重计算按模块切，随机数多存三个命名状态；优化器用 TE 的 `FusedAdam`，没装时退到 Apex 或 PyTorch；bf16 参数旁边另存一份 float32 副本。
5. **TE 的 FP8 训练多一份跨迭代的状态**：每个线性层的 `scale` 与 `amax_history`，每层约 80 KiB。不大，但要进 checkpoint，重算时要换回第一遍的值。
6. **自己接手换来融合和保存格式的自由，代价是正确性和状态恢复都由框架自己负责**。

## 九、自测

1. Megatron-LM 用 TE 时，Llama 3 8B 一层的层规格里有几个单独的 RMSNorm 模块？归一化在哪里算？torchtitan 的一层呢？

   <details markdown="1"><summary>答案</summary>
   没有单独的：attention 之前的 RMSNorm 并进了 `linear_qkv`（`TELayerNormColumnParallelLinear`），dense 模型的 `pre_mlp_layernorm` 是 `IdentityOp`，FFN 之前的 RMSNorm 并进了 `linear_fc1`。torchtitan 的一层有 `attention_norm`、`ffn_norm` 两个 `nn.RMSNorm`，各调用 ATen 的 `_fused_rms_norm`。
   </details>

2. torchtitan 8 卡 FSDP 训练 Llama 3 8B，每卡的参数分片、梯度分片、两个矩合计每个参数多少字节、约多少 GB？把序列长度从 8192 加到 16384，这三项和保存的激活各怎么变？

   <details markdown="1"><summary>答案</summary>
   参数 4 字节、梯度 4 字节、两个矩 8 字节，合计 16 字节；每卡约 10.04 亿个参数，约 16.1 GB。这三项与序列长度无关，不变；保存的激活随 token 数线性变化，翻倍（默认的重计算配置下从约 23 GiB 到约 46 GiB）。
   </details>

3. Megatron-LM、TP 为 1、一个 8192 token 的 micro-batch，Llama 3 8B 一层的 SwiGLU 为反向保存了什么？大小多少？打开 `fp8_input_store` 后呢？

   <details markdown="1"><summary>答案</summary>
   保存 `linear_fc1` 的输出 `y`，形状 [8192, 28672]（前一半 gate、后一半 up），bf16 时 8192 × 28672 × 2 字节 = 448 MiB。打开 `fp8_input_store` 后存的是 `y.to(torch.float8_e4m3fn)`，同样形状、每元素 1 字节，224 MiB；反向的 Triton kernel 直接读 FP8 副本，不在显存里转回 bf16。没装 Triton 时退回 `SwiGLUFunction`，才会临时多出 448 MiB 的 bf16 张量。
   </details>

4. `F.silu(gate) * up` 逐算子执行时，autograd 保存了哪几个张量？torchtitan 默认编译这一段后呢？再加上默认的重计算配置，反向前要重算什么？

   <details markdown="1"><summary>答案</summary>
   逐算子：`silu` 存它的输入 `gate`，`mul` 存 `silu(gate)` 与 `up`，三个 [8192, 14336] bf16，共 672 MiB。编译后：AOTAutograd 看得见整段，`silu(gate)` 在反向里重算，只留 `gate`、`up`，也就是 `w13` 的输出，448 MiB。默认的重计算配置保存 `w13` 这个区域，它的输出留着给重算读；SwiGLU 不在任何区域里，反向前重算一遍，`w13` 的 GEMM 不重算。
   </details>

5. CUDA 上 `nn.RMSNorm` 对 [8192, 4096] 的 bf16 输入，autograd 保存了哪些张量？`rstd` 的形状、类型和大小是多少？

   <details markdown="1"><summary>答案</summary>
   调用落到 `_fused_rms_norm`，生成的节点 `FusedRmsNormBackward0` 按求导规则保存 `input`（64 MiB）、`weight`（参数本身）和 `result1` 即 `rstd`。`rstd` 用累加类型 float32，形状 [8192, 1]，8192 × 4 字节 = 32 KiB。
   </details>

6. 一个 Megatron-LM 训练环境里既没装 TE、也没装 Apex，配置里 `decoupled_weight_decay` 为真。优化器用的是哪个类、哪种实现，每个参数每步读写多少字节？再打开 `--use-precision-aware-optimizer` 会怎样？

   <details markdown="1"><summary>答案</summary>
   两次 `ImportError` 后回退到 PyTorch，类是 `torch.optim.AdamW`。Megatron 没有传 `fused`，PyTorch 在 `fused`、`foreach` 都未指定时默认用 foreach 实现，每个参数读写 80 字节（fused 是 28 字节）。打开 `--use-precision-aware-optimizer`（没有同时打开 `optimizer_cpu_offload`）时，`OptimizerConfig` 校验要导入 TE 的 `FusedAdam`，导入失败抛 `RuntimeError`。
   </details>

7. Megatron-LM 同时设置 `cpu_offloading=True` 和 `recompute_granularity="selective"`，会发生什么？这两样都是「省保存的张量」，对算子的要求有什么不同？

   <details markdown="1"><summary>答案</summary>
   `TransformerConfig` 校验时抛 `ValueError("CPU offloading does not work when activation recomputation is enabled")`。卸载换的是位置：算子只需在保存时配合，把反向要用的张量经 `save_for_backward` 保存；重计算是不存，要求被重算的一段能重放：随机算子从 RNG tracker 取随机数，FP8 模块能换回第一遍的 scale。
   </details>

8. 一个 TE 线性层（一个 GEMM）在 delayed scaling、`amax_history_len = 1024` 下带着哪几个状态张量、各是什么形状？如果加载 checkpoint 时丢了 `_extra_state`，第一步用的 scale 是多少？推理侧的 FP8 线性层为什么没有这个问题？

   <details markdown="1"><summary>答案</summary>
   `scaling_fwd.scale` [3]、`scaling_fwd.amax_history` [1024, 3]、`scaling_bwd.scale` [2]、`scaling_bwd.amax_history` [1024, 2]，都是 float32。丢了 `_extra_state` 时状态按 `DelayedScalingRecipeState` 的初值：`scale` 全 1、`amax_history` 全零，第一步用 scale 1 量化。推理的 scale 在离线量化时定下、随权重一起加载，运行时不变，没有每步更新、要跨任务保留的状态。
   </details>

9. 参数是 bf16 的 1.0，每步该加 0.0003。没有 float32 副本时，100 步后参数是多少？有副本时，第 13 步和第 14 步拷回的 bf16 各是多少？

   <details markdown="1"><summary>答案</summary>
   没有副本：每步都从 1.0 加起，1.0003 离下一格 1.0078125 太远，舍回 1.0，100 步后仍是 1.0。有副本：第 13 步副本约 1.0039，没过中点 1.00390625，拷回 1.0；第 14 步副本约 1.0042，过了中点，拷回 1.0078125。
   </details>

[^q0]: 逐算子执行时存三个 [8192, 14336] 的 bf16 张量：`gate`、`silu(gate)`、`up`，各 224 MiB，一层 672 MiB，32 层在前向刚结束时叠到 21 GiB。编译这一段（torchtitan 默认），`silu(gate)` 改在反向里重算，一层 448 MiB，32 层 14 GiB。再往下省有三类办法。不存、用时重算：连 `w13` 的输出也不存，代价是多算约 18% 的投影 GEMM，并要求这一段能重放。搬到 CPU：走 PCIe，搬的时间约是前向计算的两倍，藏不进去。换格式：要自己写反向，Megatron-LM 用 FP8 存输入，224 MiB，代价是梯度带误差。详见[第四章](#四为反向保存的张量大小格式与位置)、[第五章](#五重计算被重算的一段要能重放)、[第七章](#七换成-megatron-lm--te哪几行变了)。

[^q1]: 换掉的有：两处 RMSNorm 并进后面的线性层（TE 的 `TELayerNormColumnParallelLinear`），attention 换成 TE 的 `TEDotProductAttention`，SwiGLU 与交叉熵换成 Megatron 自己的融合算子，优化器依次尝试 TE、Apex、PyTorch 的实现，重计算从按区域切变成按模块切。没换的是矩阵乘和通信的底层，仍是 cuBLAS 一族与 NCCL。换来归一化与 GEMM 的融合、FP8 训练、自己定保存格式；代价是多一个要对齐版本的库，反向的正确性和状态的恢复要框架自己负责。详见[第七章](#七换成-megatron-lm--te哪几行变了)。

[^q2]: PyTorch 自带的算子，反向由 `derivatives.yaml` 里的一条公式给出（v2.14.0 共 688 条），构建时生成反向节点类；公式引用了哪些前向的输入和输出，节点就保存哪些。`_fused_rms_norm` 的公式引用了 `input`、`weight` 和第二个输出 `rstd`，所以前向要多返回 `rstd`。自定义算子写成 `torch.autograd.Function`，反向由作者手写，保存什么、以什么格式保存由作者决定，代价是正确性自己保证。开编译时由 AOTAutograd 决定。详见[第三章](#三反向每个前向都配一个反向)。

[^q3]: 靠两样东西：确定性的算子对同样的输入给出同样的输出；会变的状态在两遍之间被存下、写回。`torch.utils.checkpoint` 默认存取 CPU 和当前显卡的默认随机数状态，自己另建生成器的算子不会被恢复；torchtitan 的重计算不自动存，要自己登记恢复的办法。Megatron-LM 还要存 tracker 里三个有名字的状态；用 TE 的 FP8 训练时，scale 与 amax 历史也要换回第一遍的值。不恢复不会报错，只是梯度对应另一个网络。详见[第五章](#五重计算被重算的一段要能重放)、[第七章](#七换成-megatron-lm--te哪几行变了)。

[^q4]: 时间几乎全花在读写显存上。拆成 8 个小运算，每个参数要进出显存 20 次、80 字节；合成一个 kernel，中间结果留在寄存器里，只要 7 次、28 字节，kernel 启动也从 8 × 195 次（for-loop）降到一个运算。参数不能用 bf16 存，是因为 Adam 每步的更新量大约就是学习率 0.0003，而 bf16 从 1.0 往下相邻的数差 0.0039，更新会被舍入掉，参数一直不动。详见[第六章](#六融合优化器)。

[^q5]: 换了实现的有归一化（并进线性层）、attention、SwiGLU、损失、优化器；矩阵乘和通信的底层没变。FP8 的 scale 由前面若干步的 amax 历史决定，每步更新、一直保留，每个 TE 线性层前向 `scale` [3]、`amax_history` [1024, 3]，反向 [2]、[1024, 2]。它既不是参数也不是 buffer，`state_dict()` 收不到，TE 通过 `get_extra_state` 打包成 `_extra_state` 放进 checkpoint。不存的话，恢复后 scale 回到 1、历史清零，恢复后的训练和不中断的训练数值不一致。详见[第七章第 6 节](#6-fp8-训练多一份跨迭代的状态)。
