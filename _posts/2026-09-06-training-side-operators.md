---
layout: post
series: operator-engineering
title: "算子工程（04）：训练侧算子"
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
    C2["<b>一步训练的算子来源（第二章）</b><br/>• torchtitan：ATen、FlexAttention、fused AdamW<br/>• Megatron-LM：TE、自己的融合算子、三级回退的优化器"]
    subgraph GS["一步之内的状态（第三到五章）"]
        direction TB
        C3["<b>反向的契约（第三章）</b><br/>• ATen 算子：derivatives.yaml 里的求导规则<br/>• 自定义算子：torch.autograd.Function 手写反向"]
        C4["<b>为反向保存的张量（第四章）</b><br/>• SwiGLU 一层 448 MiB<br/>• FP8 保存、卸载到 CPU"]
        C5["<b>重计算与随机数状态（第五章）</b><br/>• 被重算的一段要能重放<br/>• RNG tracker、FP8 scale 的暂存"]
        C3 -- "反向要用前向的张量" --> C4
        C4 -- "存不下就重算" --> C5
    end
    subgraph GI["跨迭代的状态（第六、七章）"]
        direction TB
        C6["<b>融合优化器（第六章）</b><br/>• 一次调用更新一组参数<br/>• TE → Apex → PyTorch 三级回退"]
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

- **一步训练的算子来源**：把 Llama 3 8B 一层在 torchtitan 与 Megatron-LM 里的模块边界画出来，逐行列出每个计算由哪个库提供，回答本文第二个核心问题（[第二章](#二一步训练的算子来源)）。
- **一步之内 ① 反向**：每个前向都配一个反向：ATen 算子靠 `derivatives.yaml`，自定义算子用 `torch.autograd.Function` 手写（[第三章](#三反向每个前向都配一个反向)）。
- **一步之内 ② 为反向保存的张量**：保存的张量有多大，能不能换成 FP8 格式、卸载到 CPU（[第四章](#四为反向保存的张量大小格式与位置)）。
- **一步之内 ③ 重计算**：存不下就重算，重算时靠 RNG tracker 和暂存的 FP8 scale 让第二遍和第一遍一致（[第五章](#五重计算被重算的一段要能重放)）。
- **跨迭代 ① 融合优化器**：优化器怎样一次更新一组参数，Megatron 怎样在 TE、Apex、PyTorch 三个库之间回退（[第六章](#六融合优化器与三级回退)）。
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
| 二 | 一步训练的算子来源 | 一层 decoder 的模块边界<br/>逐行对照两种做法<br/>两种分层 |
| 三 | 反向 | ATen 的求导规则与生成的反向节点<br/>`torch.autograd.Function` 手写反向<br/>两种写法的分工 |
| 四 | 为反向保存的张量 | 三种 SwiGLU 写法各存多少<br/>`fp8_input_store`<br/>卸载到 CPU<br/>练习：打印保存的张量 |
| 五 | 重计算 | 两种重计算粒度<br/>随机数状态的保存与恢复<br/>FP8 scale 的暂存 |
| 六 | 融合优化器 | 一次 `step` 的访存与 kernel 数<br/>torchtitan 的默认<br/>Megatron 的三级回退<br/>DTensor 对算子的要求 |
| 七 | FP8 的跨迭代状态 | delayed scaling 的状态<br/>`get_extra_state` 进 checkpoint<br/>推理侧没有的约束 |
| 八 | 本文小结 |  |
| 九 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、一步训练的算子来源

### 1. 一层 decoder 的模块边界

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

### 2. 逐行对照两种做法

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

### 3. 两种分层

两边的差别不在「谁更快」，而在**把算子交给哪一层维护**：

- torchtitan 几乎全部用框架与编译器这一层：归一化、投影、激活、损失是 ATen 算子，attention 是 PyTorch 的 FlexAttention 加 Inductor，优化器是 PyTorch 自带的 fused AdamW。它自己的仓库里没有一个 CUDA kernel，升级 PyTorch 就升级了所有算子；
- Megatron-LM 把归一化加投影、attention、优化器交给 TE 这个独立领域库，SwiGLU 与交叉熵用自己写的融合算子（`megatron/core/fusions/` 下的文件），优化器在 TE、Apex、PyTorch 三个库之间回退。它换来的是 TE 先于 PyTorch 支持的东西（归一化与 GEMM 的融合、FP8 训练配方），代价是多一个要对齐版本的库。

**两边都不缺反向、保存、重算、优化器这几样东西，区别是写在哪一层**：torchtitan 靠 PyTorch 的求导规则、`torch.utils.checkpoint` 和 PyTorch 的优化器；Megatron-LM 在关键处自己接手（自定义 `autograd.Function`、自己的 checkpoint 与 RNG tracker、优化器的回退链）。下面几章逐样看。

## 三、反向：每个前向都配一个反向

> **一个算子的反向由谁写、写在哪里，前向要为它留下什么？[^q2]**

### 1. ATen 算子：求导规则写在 derivatives.yaml

[《一个算子的构成》](/anatomy-of-an-operator.html)最后一章看过 `_fused_rms_norm` 的 schema 和它在 `derivatives.yaml` 里的条目，这里把那条求导规则看全。PyTorch v2.14.0 的 `tools/autograd/derivatives.yaml` 有 688 条这样的规则：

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

### 2. 自定义算子：torch.autograd.Function 手写反向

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

- [反向公式](#back-math)是手推的：对 $$s = \mathrm{silu}(y_1) \cdot y_2$$，$$\partial s / \partial y_1 = y_2 \cdot \sigma(y_1)\,(1 + y_1 (1 - \sigma(y_1)))$$，$$\partial s / \partial y_2 = \mathrm{silu}(y_1)$$，两段梯度拼回 [8192, 28672]。`sigmoid` 和 `silu` 在反向里重新算一遍，前向的这两个中间结果不保存；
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

### 3. 两种写法的分工

| 对比项 | ATen 算子的求导规则 | `torch.autograd.Function` |
|---|---|---|
| 反向写在哪里 | `derivatives.yaml` 的一条公式，指向一个反向算子 | Python 类的 `backward` 方法 |
| 保存什么由谁决定 | 代码生成器：公式引用了哪些变量就存哪些 | 作者：`save_for_backward` 存什么就是什么 |
| 能不能换保存格式 | 不能，存的是原张量 | 能，Megatron 可以先转 FP8 再存 |
| 维护者 | PyTorch，随 PyTorch 发版 | 框架自己，随框架发版 |
| 谁来验证反向对不对 | PyTorch 的 OpInfo 测试与 `gradcheck` | 框架自己的单元测试 |

Table: ATen 求导规则与 autograd.Function 的分工

torchtitan 的 `F.silu(w1(x)) * w3(x)` 走左边一列：`silu` 和 `mul` 各有一条规则，各存各的输入，反向时 autograd 引擎把两条规则串起来。Megatron-LM 走右边一列，换来两样东西：保存什么、以什么格式保存可以自己定；反向可以和前向一样融成一个 kernel。**代价是反向公式的正确性从 PyTorch 转到了框架自己身上**：`swiglu_back` 写错一个符号，前向照样对，只有梯度错。

torchtitan 打开 `torch.compile` 时情况又不同：AOTAutograd 把前向和反向追踪成一张联合图，再由分区器决定哪些中间结果保存、哪些在反向里重算（机制见[《PyTorch 深度实践（08）：编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）。这时「存什么」由编译器决定，既不是求导规则，也不是作者。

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

### 2. fp8_input_store：先转 FP8 再存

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

TE 自己做 FP8 训练时，线性层为反向保存的输入也是 FP8，但走的是另一套：TE 的量化张量带着 scale，量化前按 scale 把数值放缩到 FP8 的范围里（scale 从哪来是第七章的内容）。`fp8_input_store` 不依赖 FP8 训练，bf16 训练也能单独打开。

### 3. 卸载到 CPU：标记与拦截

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

### 4. 练习：在 CPU 上打印保存的张量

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

Megatron-LM 按**模块**切：`recompute_granularity` 为 `full` 时整层重算；为 `selective` 时只重算 `recompute_modules` 列出的子模块，默认 `["core_attn"]`，还可以选 `"mlp"`、`"layernorm"`、`"moe_act"` 等。

| 对比项 | torchtitan `SelectiveAC` | Megatron-LM `recompute_granularity="selective"` |
|---|---|---|
| 决定单位 | 单个 ATen 算子 | 子模块（`core_attn`、`mlp`……） |
| 默认重算什么 | 不在保存表里的算子，以及每第二个矩阵乘 | `core_attn` |
| 实现 | `torch.utils.checkpoint` 加 `create_selective_checkpoint_contexts` | Megatron 自己的 `CheckpointFunction`；FP8 时用 TE 的 `checkpoint` |
| 随机数状态 | `preserve_rng_state=True`：存取 CPU 与 CUDA 的 RNG 状态 | 另存 RNG tracker 里的所有命名状态 |

Table: 两种做法的重计算粒度

### 2. 随机数状态的保存与恢复

重算要和第一遍一致，前提是这一段里的每个算子对同样的输入给出同样的输出。确定性的算子（GEMM、RMSNorm、`silu`）自然满足；**随机算子**（dropout、带随机的路由）要求第二遍消耗的随机数和第一遍一样，也就是重算开始时 RNG 状态要回到第一遍开始时的值。

Megatron-LM 的随机数有多个来源：张量并行组内各卡的 dropout 应该不同，数据并行组之间对应的卡应该相同。它用 `CudaRNGStatesTracker` 管理几个**命名的** CUDA RNG 状态，由 `model_parallel_cuda_manual_seed` 播种：

| 名字 | 种子 | 用在哪里 |
|---|---|---|
| `data-parallel-rng` | `seed`，同时也是默认 CUDA 状态的种子 | 张量并行区域之外的随机算子 |
| `model-parallel-rng` | `seed + 2718 + tp_rank` | 张量并行区域里的随机算子，如 attention dropout；`fork()` 的默认名字 |
| `expert-parallel-rng` | `seed + 1024 + 100 × ep_rank + etp_rank` | MoE 专家层 |

Table: Megatron-LM 的 RNG tracker 里的三个命名状态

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

### 4. DTensor 对算子的要求

torchtitan 用 FSDP2 时，参数是 [DTensor](# "tip: PyTorch 的分布式张量：一个逻辑张量加上它在设备网格上的放置方式（Shard、Replicate）。")：优化器拿到的是各卡上的分片。对 DTensor 调用任何算子，PyTorch 都要先查这个算子的**分片策略**：输入怎样分布时可以直接在本地分片上算、输出又是怎样分布。没有注册策略的算子直接报错（`_sharding_prop.py`：「Operator ... does not have a sharding strategy registered.」）。

本文涉及的两个算子都注册了：

- `_fused_adamw_` 列在 `_pointwise_ops.py` 的逐元素算子表里：参数、梯度、两个矩分片方式相同时，各卡在本地分片上更新，不需要通信；
- `_fused_rms_norm` 在 `_math_ops.py` 里有专门的策略：只能沿归一化维度之外的维度（token 维）切，`weight` 必须是完整副本（`Replicate`）。torchtitan 的张量并行对 RMSNorm 用序列并行，沿的正是 token 维。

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

1. **两种做法是两种分层**：torchtitan 几乎全部用框架与编译器这一层（ATen 的 `_fused_rms_norm`、cuBLAS、FlexAttention 加 Inductor、PyTorch 的 fused AdamW）；Megatron-LM 把归一化加投影、attention、优化器交给 TE，SwiGLU 与交叉熵用自己的融合算子，优化器在 TE、Apex、PyTorch 之间回退。Megatron 的一层里，两处 RMSNorm 都并进了后面的线性层。
2. **反向有两种写法**：ATen 算子的求导规则在 `derivatives.yaml`（688 条），代码生成器按公式引用的变量决定保存什么，`_fused_rms_norm` 为此多返回一个 32 KiB 的 `rstd`；`torch.autograd.Function` 由作者决定保存什么、以什么格式保存，代价是反向的正确性由框架自己负责。
3. **SwiGLU 一层的保存量**：逐元素写法 672 MiB，Megatron 的 `SwiGLUFunction` 448 MiB，打开 `fp8_input_store` 224 MiB（32 层分别是 21、14、7 GiB）。FP8 保存没有 scale，绝对值超过 448 的饱和，反向用的输入带量化误差；前向、反向各多一次约 0.21 ms 的转换，反向时临时多出 448 MiB。
4. **同一份保存的张量有三种省法**：换格式（FP8）、换位置（CPU 卸载）、不存（重计算）。TE v2.18 默认的卸载用 `saved_tensors_hooks` 拦截所有足够大的张量；Megatron 不允许卸载与重计算同时打开。
5. **能被重放是重计算对算子的要求**：随机算子要从 RNG tracker 取随机数，`CheckpointFunction` 存取 CPU、CUDA 与 tracker 的全部状态；FP8 训练还要暂存第一遍的 scale，Megatron 因此在 FP8 时改用 TE 的 `checkpoint`。
6. **融合优化器省的是访存和 kernel 启动**：fused AdamW 每个参数读写 28 字节，for-loop 与 foreach 是 80 字节。torchtitan 默认 fused；Megatron 按 `ImportError` 回退，退到 PyTorch 时是 foreach，且失去 precision-aware 选项。DTensor 要求每个算子有分片策略。
7. **FP8 的 scale 与 amax 历史是跨迭代的算子状态**：每个 TE 线性层前向 [1024, 3]、反向 [1024, 2]，经 `get_extra_state` pickle 成 `uint8` 张量进 checkpoint。不存，恢复后的数值与不中断的训练不一致。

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

[^q0]: 只算 SwiGLU 的逐元素部分：Megatron-LM 的 `SwiGLUFunction` 保存 `linear_fc1` 的输出，形状 [8192, 28672]，bf16 时 8192 × 28672 × 2 字节 = 448 MiB 一层，32 层 14 GiB。打开 `fp8_input_store`（`--activation-func-fp8-input-store`）后以 float8_e4m3fn 保存，224 MiB 一层，32 层省 7 GiB。代价：转换不带 scale，绝对值超过 448 的饱和、很小的值变成 0，反向用的输入带量化误差，梯度随之带误差（前向输出不受影响）；前向、反向各多一次转换，各读写 672 MiB，按 3.35 TB/s 约 0.21 ms；反向转回 bf16 时临时多出 448 MiB。作为对照，torchtitan 的逐元素写法不开重计算时存三个 [8192, 14336]，共 672 MiB。详见[第四章](#四为反向保存的张量大小格式与位置)。

[^q1]: torchtitan v0.3.0 几乎全部用框架与编译器这一层：归一化是 ATen 的 `_fused_rms_norm`，投影是 `nn.Linear` 到 cuBLAS，attention 默认是 FlexAttention 经 `torch.compile` 生成的 Triton kernel，激活与损失是 ATen 算子，优化器是 PyTorch 的 fused AdamW，通信经 `torch.distributed` 调 NCCL。Megatron-LM core_v0.18.0 把归一化与投影（`TELayerNormColumnParallelLinear`，两处 RMSNorm 都并进了后面的线性层）、attention（`TEDotProductAttention`）放在 TE 这个独立领域库里；SwiGLU（`SwiGLUFunction`）与交叉熵（`fused_vocab_parallel_cross_entropy`）是自己的融合算子；优化器依次尝试 TE、Apex、PyTorch。详见[第二章](#二一步训练的算子来源)。

[^q2]: ATen 算子的反向由 PyTorch 写：`derivatives.yaml` 里一条公式（v2.14.0 共 688 条）指向反向算子，构建时代码生成出反向节点类，公式引用了哪些前向的输入和输出，节点就保存哪些。`_fused_rms_norm` 的公式引用了 `input`、`weight` 和第二个输出 `result1`（`rstd`），所以前向要多返回 `rstd`。自定义算子写成 `torch.autograd.Function`，反向由框架作者手写，保存什么由作者调用 `save_for_backward` 决定，可以换格式（Megatron 可先转 FP8），代价是反向的正确性由框架自己保证。torchtitan 开编译时，保存什么由 AOTAutograd 的分区器决定。详见[第三章](#三反向每个前向都配一个反向)。

[^q3]: 靠两样东西：确定性的算子对同样的输入给出同样的输出；会变的状态在两遍之间被暂存、恢复。随机数方面，Megatron-LM 的 `CheckpointFunction` 在第一遍前向时存下 CPU、CUDA 的 RNG 状态和 `CudaRNGStatesTracker` 里的全部命名状态，反向重算前恢复，重算后再换回反向开始时的状态；随机算子必须从 tracker 取随机数，自建生成器的算子不会被恢复。torchtitan 用 `torch.utils.checkpoint` 的 `preserve_rng_state=True`。FP8 方面，delayed scaling 的 scale 在两遍之间会被更新，TE 在第一遍时复制 `scale` 与 `amax_history`，重算时换回，结束后再恢复，所以 Megatron 在 FP8 时改用 TE 的 `checkpoint`。详见[第五章](#五重计算被重算的一段要能重放)。

[^q4]: 因为三个库是否安装取决于环境：`megatron/core/optimizer/__init__.py` 在导入时依次 `import` TE 的 `FusedAdam`、Apex 的 `FusedAdam`，都失败（`ImportError`）才用 `torch.optim.AdamW` / `Adam`，并发一次 `warnings.warn`。回退只看装没装，不看能力和版本。退到最后一级时：Megatron 没有传 `fused`，PyTorch 默认用 foreach 实现，每个参数读写 80 字节，fused 是 28 字节；`--use-precision-aware-optimizer`（bf16 的矩、master weight 由优化器管理等）只有 TE 的 `FusedAdam` 支持，配置校验时会抛 `RuntimeError`；构造参数也从 `adam_w_mode` 换成按 `decoupled_weight_decay` 选类。详见[第六章](#六融合优化器与三级回退)。

[^q5]: delayed scaling 用之前若干步记录的 amax 决定这一步的 scale，状态（每个 TE 线性层前向 `scale` [3]、`amax_history` [1024, 3]，反向 [2]、[1024, 2]）每步更新、跨迭代保留。它不是参数也不是 buffer，`state_dict()` 收不到，TE 通过 `get_extra_state` 把它们连同配方 pickle 成 `uint8` 张量，作为 `_extra_state` 进 checkpoint。不存的话，恢复后 `scale` 回到全 1、`amax_history` 全零，第一步用 scale 1 量化，历史重新积累，恢复后的训练与不中断的训练数值不一致；关掉 `reduce_amax` 时各卡的状态不同，每个 rank 都要保存。详见[第七章](#七fp8-训练有状态的算子契约)。
