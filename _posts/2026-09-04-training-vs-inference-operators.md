---
layout: post
series: operator-engineering
title: "算子工程（03）：训练算子与推理算子的对比"
subtitle: "Training vs Inference Operators: Two Roots of the Split, What Is Shared, and One Contract with Separate Kernels"
tags: [Operator, Kernel, PyTorch, vLLM, Megatron-LM, torchtitan, Roofline, AI-Infra]
catalog: true
date: 2026-09-04
---

> **更新 @2026-12-29**：本文的 vLLM 源码引用基于 v0.35.0，训练侧基于 torchtitan v0.5.0、Megatron-LM core_v0.21.0 与 Transformer Engine v2.22.0。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《推理侧算子》](/inference-side-operators.html)和[《训练侧算子》](/training-side-operators.html)各自列出了一步推理、一步训练用到的算子和它们多出来的要求。这一篇把两边放在一起，回答这个系列开头提出的问题：训练和推理的算子是不是分开的。

例子沿用前两篇：Llama 3 8B 的一层，一块 H100 SXM（[bf16](# "tip: bfloat16，16 位浮点：8 位指数、7 位尾数，指数范围与 fp32 相同。") 稠密算力 989 TFLOPS，[HBM](# "tip: High Bandwidth Memory，高带宽显存。H100 SXM 的 HBM3 带宽为 3.35 TB/s。") 带宽 3.35 TB/s）。

- 训练：以 PyTorch 原生的 torchtitan v0.5.0 为主，换成 Megatron-LM core_v0.21.0 加 [TE](# "tip: Transformer Engine，NVIDIA 的 Transformer 训练算子库：融合的归一化与线性层、attention、FP8 训练配方。") v2.22.0 之后不同的地方单独指出。micro-batch 1、序列长 8192，一层一次处理 8192 个 token；
- 推理：vLLM v0.35.0，一步 [decode](# "tip: 生成阶段：每个请求每步只算 1 个新 token。") 64 个请求、每个请求 1 个新 token；一步 [prefill](# "tip: 预填充阶段：把整个 prompt 一次算完，并写入 KV cache。") 合计 8192 个 token。

线性层把输入看成一个矩阵，一行一个 token。下文用 **M** 表示一次调用的行数：上面三种情形的 M 依次是 8192、64、8192。

本文的核心问题是：

> **训练和推理的算子是不是分开的？在哪几处共享、在哪几处分叉，为什么？[^q0]**

## 一、总览

本文先找原因，再逐项对照，最后看怎样组织。两边的差别大多能追到两个问题：这个算子**要不要反向**，它的 **M 多大、每步变不变**。第二章只看前一个，第三、四章只看后一个；第五章把所有差别列成一张表，每一项标出由哪个问题推出。第六到八章讲两边能共用什么、一套代码还是两套。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：两个根源各牵出哪些分叉，哪些东西不受影响、可以共用
flowchart TB
    subgraph GR["两边为什么不同：两个根源（第二到四章）"]
        direction TB
        C2["<b>根源一：要不要反向（第二章）</b><br/>• 同一行 SwiGLU，训练把输入留给反向，推理用完就扔<br/>• 训练返回新张量，推理写进预先分配的输出<br/>• 每个 GEMM 多出 dgrad、wgrad 两次"]
        C3["<b>根源二：M 多大（第三章）</b><br/>• 同一个 GEMM，训练 2493 FLOP/B，decode 62.9 FLOP/B<br/>• 训练缺算力，decode 缺带宽，优化方向相反"]
        C4["<b>根源二：M 变不变（第四章）</b><br/>• 训练不变：一次更新录成一张 CUDA Graph<br/>• 推理每步都变：录 51 张，向上补齐"]
        C2 -- "prefill 和训练的 M 一样大，签名却和 decode 相同：形状是另一个根源" --> C3
        C3 -- "同一个 M，再看它每步变不变" --> C4
    end
    C5["<b>逐项对照（第五章）</b><br/>• 每一项标出由哪个根源推出<br/>• 推不出的单列：KV cache、采样、库来源"]
    subgraph GS["两边怎样组织（第六到八章）"]
        direction TB
        C6["<b>共享的部分（第六章）</b><br/>• 同一套 ATen 定义，推理只用前向那一半<br/>• 编译器、cuBLAS、FlashAttention 算法、NCCL"]
        C7["<b>逐算子关系（第七章）</b><br/>• 同一个库、同一族算法、各写各的、一边独有"]
        C8["<b>契约统一、实现分离（第八章）</b><br/>• 参考实现只写一份，kernel 按负载分组<br/>• 代价：同一份权重，两边算出的数差一格"]
        C6 -- "落到每个算子" --> C7
        C7 -- "归纳成组织方式" --> C8
    end
    C4 -- "两个根源合在一起" --> C5
    C5 -- "剩下的就是两个根源碰不到的" --> C6
    classDef r1 fill:#fff3e0,stroke:#b45309
    classDef r2 fill:#e3f2fd,stroke:#1565c0
    classDef sum fill:#f5f5f5,stroke:#616161
    classDef org fill:#e8f5e9,stroke:#2e7d32
    class C2 r1
    class C3,C4 r2
    class C5 sum
    class C6,C7,C8 org
```

**说明**：

- **根源一：要不要反向**：用同一行 SwiGLU、同一个 RMSNorm 看训练多留什么、多算什么，为什么签名不同（[第二章](#二根源一要不要反向)）。
- **根源二：M 多大**：同一个 GEMM，训练缺算力，decode 缺带宽（[第三章](#三根源二m-多大)）。
- **根源二：M 变不变**：两边都录 CUDA Graph，一边录一张，一边录 51 张（[第四章](#四根源二m-变不变两边怎样录-cuda-graph)）。
- **逐项对照**：契约、状态、精度、融合、验收各由哪个根源推出，哪几项推不出（[第五章](#五逐项对照每一处分叉由哪个根源推出)）。
- **共享的部分**：算子定义、编译器、大形状的前向 kernel、通信库（[第六章](#六共享的部分)）。
- **逐算子关系**：两张来源表逐行对齐（[第七章](#七同一个算子在两边的实现)）。
- **契约统一、实现分离**：参考实现只写一份，kernel 按负载分组，以及这样做的代价（[第八章](#八契约统一实现分离)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 根源一：要不要反向 | 同一行 SwiGLU 在两边<br/>RMSNorm 的两种签名<br/>反向多出的两次 GEMM<br/>prefill：M 一样大，签名却不同 |
| 三 | 根源二：M 多大 | M 在三种场景里各是什么<br/>同一个 GEMM 的瓶颈<br/>attention 与 RMSNorm<br/>优化方向 |
| 四 | 根源二：M 变不变 | 训练录一张<br/>推理录 51 张<br/>两边对算子的要求 |
| 五 | 逐项对照 | 对照总表<br/>状态的寿命<br/>精度与格式<br/>融合的边界<br/>验收与确定性 |
| 六 | 共享的部分 | 算子定义<br/>PyTorch 原语与编译器<br/>大形状的前向 kernel<br/>通信库 |
| 七 | 同一个算子在两边的实现 | 两张来源表逐行对齐 |
| 八 | 契约统一、实现分离 | 三种组织方式<br/>两个例子<br/>训推不一致从哪里来 |
| 九 | 本文小结 |  |
| 十 | 自测 | 9 道题 |

Table: 本文的章节安排

## 二、根源一：要不要反向

> **同一个 SwiGLU、同一个 RMSNorm，训练比推理多留什么、多算什么，签名为什么不同？[^q1]**

### 1. 同一行 SwiGLU 在两边

[SwiGLU](# "tip: Swish-Gated Linear Unit：silu(gate) 逐元素乘 up，Llama 一族 FFN 的激活。") 把输入一分为二，前一半 gate 过 `silu`，再乘后一半 up：`silu(gate) × up`。两边的参考写法都是这两个 PyTorch 原语，数学上没有差别。取《训练侧算子》用过的一行数，gate = [1, −2]，up = [2, 0.5]：

![同一行 SwiGLU：前向的数相同，训练多留一份输入、多算一遍梯度](/img/in-post/training-vs-inference-operators-swiglu-two-sides.svg)

**说明**：

- **前三行相同**：两边都得到 1.4621、−0.1192；
- **输出由谁分配不同**：训练的函数自己新建一个张量返回；推理由调用者先分配好 `result`，kernel 只往里写；
- **训练多两件事**：把 4 个输入数留到反向；反向时用它们算出 4 个梯度。例如 gate 的第一个梯度是 1 × 0.7311 × (1 + 1 × 0.2689) × 2 = 1.8553，式子里既有 gate 也有 up，所以输入必须留着。

换成真实形状，训练取 Megatron-LM 的 `TritonSwiGLUFunction`，推理取 vLLM 不开编译时的 `silu_and_mul`：

![同一个 SwiGLU 在训练与推理两侧的输入、输出与保存](/img/in-post/training-vs-inference-operators-swiglu.svg)

**说明**：

- 训练一层留 448 MiB，存成 FP8 时是 224 MiB，直到这一层的反向才释放；推理留 0；
- 输入本身也差 128 倍（448 MiB 对 3.5 MiB），这是 M 不同造成的，和反向无关，第三章再讲。

《训练侧算子》讲了 [32 层叠起来的峰值和省法](/training-side-operators.html#四为反向保存的张量大小格式与位置)，两段源码的逐行解释见[《带反向的算子》](/operators-with-backward.html#2-megatron-lm-的-swigluautogradfunction)。

> [!NOTE] 在 PyTorch 里看「留」与「不留」
> 输入要求梯度时，PyTorch 给每个输出挂一个反向节点 `grad_fn`，要留的张量就存在节点里。`inference_mode` 下不建节点。vLLM 的 `Worker.execute_model` 带着 `@torch.inference_mode()`，一步里所有算子都不建。
>
> ```python
> import torch
> import torch.nn.functional as F
>
> def swiglu(row):
>     y = torch.tensor([row], requires_grad=True)
>     gate, up = torch.chunk(y, 2, -1)
>     return F.silu(gate) * up
>
> print(swiglu([1., -2., 2., 0.5]).grad_fn)
> with torch.inference_mode():
>     print(swiglu([1., -2., 2., 0.5]).grad_fn)
> ```
>
> PyTorch 2.2.2（CPU）上第一行打印 `<MulBackward0 object at 0x…>`，第二行打印 `None`。

### 2. RMSNorm 的两种签名

[RMSNorm](# "tip: Root Mean Square Layer Normalization，均方根归一化：x / sqrt(mean(x²) + eps) × weight。Llama 一族每层用两次。") 的差别直接写在签名里。训练取 torchtitan 的 `nn.RMSNorm`，在 CUDA 上落到 [ATen](# "tip: PyTorch 自带的算子库：torch.* 里的函数最后大多落到 ATen 的某个算子上。") 的 `_fused_rms_norm`；推理取 vLLM 不开编译时的 `fused_add_rms_norm`，它把加残差也做了：

```yaml title="aten/src/ATen/native/native_functions.yaml：_fused_rms_norm 的 schema（PyTorch v2.14.0）"
- func: _fused_rms_norm(Tensor input, int[] normalized_shape,
    Tensor? weight, float? eps) -> (Tensor, Tensor)
```

```cpp title="csrc/torch_bindings.cpp：fused_add_rms_norm 的 schema（vLLM v0.35.0）"
ops.def(
    "fused_add_rms_norm(Tensor! input, Tensor! residual, Tensor? weight, "
    "float epsilon) -> ()");
```

`Tensor!` 表示这个参数会被原地改写，`-> ()` 表示没有返回值。第一条 schema 在源文件里是一行，这里折了行。

![同一个 RMSNorm 在训练与推理两侧的输入、输出与保存](/img/in-post/training-vs-inference-operators-rmsnorm.svg)

**说明**：

- **训练多返回一个 `rstd`**（每行均方根的倒数），只为反向存在。玩具行 `x = [1, 2, 3, 4]` 的 `rstd` 是 1 / sqrt(7.5 + 1e−5) = 0.36515，训练把它作为第二个输出交出来；推理也算出 0.36515，放在 kernel 的共享内存变量 `s_variance` 里，kernel 结束就没了；
- **推理原地改写两个缓冲区**：先把 `input + residual` 写回 `residual`，再把归一化结果写回 `input`。训练不能这样写，反向还要读原来的 `input`。

一张量要不要留，由求导规则引用了谁决定，见[《训练侧算子》](/training-side-operators.html#2-pytorch-自带的算子一条求导规则决定保存什么)。

真实形状下一次调用启动的 kernel 和内存，以及 Llama 3 8B 一步 65 次调用（32 层各 2 次，加最后一次）的合计：

| 项 | 训练：`_fused_rms_norm`（M = 8192） | 推理：`fused_add_rms_norm`（M = 64） |
|---|---|---|
| 前向 kernel | 1 个，8192 个线程块，一块一行 | 1 个，64 个线程块，一块一行；残差相加也在里面 |
| 残差相加 | 另一个 `add` kernel | 已融合 |
| 反向 kernel | 2 个：一个算 `dx`，一个沿 8192 行求和算 `dweight` | 没有 |
| 新分配的张量 | 输出 64 MiB、`rstd` 32 KiB<br/>反向再分配 `dx` 64 MiB、`dweight` 8 KiB | 无 |
| 为反向保存 | `input` 64 MiB + `rstd` 32 KiB | 0 |
| 一步的 kernel | 前向 65 个 + 残差相加 64 个<br/>反向 130 个 | 65 个 |
| 一步为反向保存 | 65 × (64 MiB + 32 KiB) ≈ 4.06 GiB | 0 |

Table: RMSNorm 在两侧的 kernel 与内存（PyTorch v2.14.0 的 `layer_norm_kernel.cu`，vLLM v0.35.0 的 `layernorm_kernels.cu`）

`dweight` 要把 8192 行的贡献加起来，这种跨 token 的求和推理里没有。线性层的权重梯度也是这样，下一节展开。

### 3. 反向多出的两次 GEMM

训练的每个线性层在反向里还要算两次 [GEMM](# "tip: General Matrix Multiply，通用矩阵乘。")。PyTorch 的求导规则写得很直接：

```yaml title="tools/autograd/derivatives.yaml：mm 的求导规则（PyTorch v2.14.0）"
- name: mm(Tensor self, Tensor mat2) -> Tensor
  self: mm_mat1_backward(grad, mat2, self.sym_sizes(), self.sym_strides(), self.layout(), 1)
  mat2: mm_mat2_backward(grad, self, mat2.sym_sizes(), mat2.sym_strides(), mat2.layout(), 1)
```

`mm_mat1_backward` 算对输入的梯度（**dgrad**），`mm_mat2_backward` 算对权重的梯度（**wgrad**），各是一次矩阵乘。用一个能手算的小例子核对：前向是 `y = x Wᵀ`，`x` 是 2 × 3，`W` 是 2 × 3（N = 2，K = 3），上游传回的梯度 `dy` 是 2 × 2：

```python title="线性层的两次反向 GEMM：autograd 与手写公式对比"
import torch

x = torch.tensor([[1., 2., 0.], [0., 1., 1.]], requires_grad=True)
W = torch.tensor([[1., 0., 1.], [2., 1., 0.]], requires_grad=True)
y = x @ W.t()
dy = torch.tensor([[1., 2.], [0., 1.]])
y.backward(dy)
print(y.tolist())
print(x.grad.tolist(), (dy @ W).tolist())
print(W.grad.tolist(), (dy.t() @ x.detach()).tolist())
```

PyTorch 2.2.2（CPU）上的输出：

```text
[[1.0, 4.0], [1.0, 1.0]]
[[5.0, 2.0, 1.0], [2.0, 1.0, 0.0]] [[5.0, 2.0, 1.0], [2.0, 1.0, 0.0]]
[[1.0, 2.0, 0.0], [2.0, 5.0, 1.0]] [[1.0, 2.0, 0.0], [2.0, 5.0, 1.0]]
```

autograd 算出的 `x.grad` 就是 `dy W`，`W.grad` 就是 `dyᵀ x`。拿 `W.grad` 第 2 行第 2 列的 5 手算一遍：`dyᵀ` 的第 2 行是 `[2, 1]`（两个 token 对第 2 个输出的梯度），`x` 的第 2 列是 `[2, 1]`，2 × 2 + 1 × 1 = 5。**这个和是沿 token 方向加的**：每个 token 贡献一项，有几个 token 就加几项。

代进 gate、up 合成的那个投影（Megatron-LM 的 `linear_fc1`，vLLM 的 `gate_up_proj`）：

![linear_fc1 在一步训练里的三次 GEMM：同样三个维度，被求和的维度不同（不按比例）](/img/in-post/training-vs-inference-operators-three-gemms.svg)

| GEMM | 算式 | 输出形状 | 沿哪个维度求和 | FLOP |
|---|---|---|---|---:|
| 前向（fprop） | `y = x Wᵀ` | [8192, 28672] | 4096（隐藏维度） | 1.92 × 10¹² |
| 对输入（dgrad） | `dx = dy W` | [8192, 4096] | 28672（中间维度） | 1.92 × 10¹² |
| 对权重（wgrad） | `dW = dyᵀ x` | [28672, 4096] | 8192（token 数） | 1.92 × 10¹² |

Table: linear_fc1 在一步训练里的三次 GEMM（8192 个 token）

**说明**：

- 三次用的是同样三个维度，换的只是沿哪一个求和，所以计算量相同，训练一层的投影是前向的 3 倍；
- **wgrad 要把 8192 个 token 的贡献加起来**，推理里没有这种 GEMM。

### 4. prefill：M 一样大，签名却和 decode 相同

前面三节都拿训练的 8192 行和 decode 的 64 行比，看不出差别来自反向还是来自行数。把 prefill 加进来就能分开：它的 M 也是 8192，但没有反向。

| 对比项 | 训练 | prefill | decode |
|---|---|---|---|
| 要不要反向 | 要 | 不要 | 不要 |
| M | 8192 | 8192 | 64 |
| RMSNorm 的签名（不开编译） | 返回两个新张量 | 原地改写，返回 `()` | 原地改写，返回 `()` |
| 为反向保存（一次 RMSNorm） | 64 MiB + 32 KiB | 0 | 0 |
| gate、up 投影的 GEMM 次数 | 3 | 1 | 1 |
| 这个 GEMM 每搬 1 字节做几次运算 | 2493 | 2493 | 62.9 |

Table: 训练、prefill、decode 三种情形的对照

**说明**：

- 签名、保存、GEMM 次数三行，prefill 和 decode 一样，和训练不同：它们由**要不要反向**决定，和行数无关；
- 最后一行正相反，prefill 和训练一样，和 decode 不同：它由 **M 多大**决定，和反向无关。

所以有两个根源，不能合成一个。最后一行怎样算、意味着什么，是下一章的内容。

## 三、根源二：M 多大

> **同一个 `gate_up` GEMM，训练 M = 8192 与 decode M = 64 时算术强度各是多少，各自缺什么？[^q2]**

### 1. M 在三种场景里各是什么

线性层 `y = x Wᵀ` 里，`x` 是 `[M, K]`，`W` 是 `[N, K]`。K、N 由模型决定，换训练还是推理都不变；**M 是唯一随负载变化的维度**：

| 场景 | M 是什么 | 例子里的 M | 每步变不变 |
|---|---|---:|---|
| 训练 | micro-batch 大小 × 序列长 | 8192 | 不变，由配置固定 |
| prefill | 这一步全部 prompt 的 token 数 | 8192 | 随调度结果变 |
| decode | 这一步的请求数 | 64 | 随调度结果变 |

Table: 三种场景下 GEMM 的行数 M

![GEMM 的行数 M 在训练、prefill 与 decode 里的组成（不按比例）](/img/in-post/training-vs-inference-operators-m-rows.svg)

**说明**：

- 训练：一条 8192 个 token 的序列，由配置定死，每一步都一样；
- prefill：调度器这一步选中的几个 prompt 首尾相接，下一步可能是别的组合；
- decode：每个请求只贡献 1 行，M 就是这一步在跑的请求数。最右一列 65 行补到 72，第四章讲为什么。

### 2. 同一个 GEMM，瓶颈在两头

**算术强度**是每从显存搬 1 字节做几次运算。每个矩阵读写一遍时，它等于 1 / (1/M + 1/K + 1/N)。H100 的分界（**拐点**）是 989 ÷ 3.35 = 295 FLOP/B：高于它，时间花在算上（算力受限）；低于它，时间花在搬数据上（带宽受限）。推导和手算见[《推理侧算子》](/inference-side-operators.html#三gemm-的算术强度由-m-决定)。

代入 `gate_up`（K = 4096，N = 28672）：

| 量 | 训练（M = 8192） | decode（M = 64） |
|---|---:|---:|
| FLOP = 2MKN | 1.92 × 10¹² | 1.50 × 10¹⁰ |
| 读 `x` | 64 MiB | 0.5 MiB |
| 读 `W` | 224 MiB | 224 MiB |
| 写 `y` | 448 MiB | 3.5 MiB |
| 合计字节 | 736 MiB | 228 MiB |
| 算术强度 | 2493 | 62.9 |
| 按算力的下限 | 1.95 ms | 15.2 µs |
| 按带宽的下限 | 0.23 ms | 71.4 µs |
| 瓶颈 | 算力 | 带宽 |

Table: 同一个 gate_up GEMM 在训练与 decode 下的计算量、访存量与瓶颈（bf16，H100）

![同一个 gate_up GEMM 在训练与 decode 时搬多少字节](/img/in-post/training-vs-inference-operators-gemm-bytes.svg)

**说明**：

- **训练**：1 / (1/8192 + 1/4096 + 1/28672) = 2493，是拐点的 8.5 倍。算一遍要 1.95 ms，搬一遍只要 0.23 ms；
- **decode**：1 / (1/64 + 1/4096 + 1/28672) = 62.9，只有拐点的五分之一。224 MiB 的权重占了字节数的 98%，搬一遍要 71.4 µs，计算只要 15.2 µs；
- 「算术强度约等于 M」只在 M 远小于 K、N 时成立。训练时三个倒数里最大的是 1/K，再加大 M 也涨不了多少；
- 公式对三个维度对称，所以训练的 dgrad、wgrad 也都是 2493，三次 GEMM 全部算力受限。

放到一层的四个投影上：训练的前向加反向是 1.07 × 10¹³ FLOP，按峰值至少 10.8 ms；decode 是 2.79 × 10¹⁰ FLOP（28 µs），却要读 416 MiB 权重（130 µs）。

### 3. attention 与 RMSNorm

attention 也分在拐点两侧：

- **训练**：一层的 causal attention 前向是 $$2 \times 8192^2 \times 128 \times 32 = 5.50 \times 10^{11}$$ FLOP（两次矩阵乘各 $$2T^2d$$，causal 去掉一半，32 个 query head）。至少读写 Q、O 各 64 MiB，K、V 各 16 MiB，共 160 MiB，算术强度约 3277。kernel 分块时会重读 K、V，实际只会更低；
- **decode**：每个请求读自己的 [KV](# "tip: attention 的 key 与 value。推理时把历史 token 的 K、V 缓存起来（KV cache），每步只为新 token 计算。")，算术强度 = 4 FLOP/B，与 batch 大小无关（算法见[《推理侧算子》](/inference-side-operators.html#2-prefill-与-decode-共用一次-flash_attn_varlen_func)）。

| 算子 | 训练（8192 个 token） | decode（64 个请求） |
|---|---:|---:|
| `gate_up` GEMM | 2493 | 62.9 |
| `down_proj` GEMM | 2294 | 62.7 |
| attention 前向 | 约 3277 | 4 |
| RMSNorm | 约 1 | 约 0.6 |

Table: 两类负载下主要算子的算术强度（FLOP/B，H100 拐点 295）

RMSNorm 一行按每个元素约 4 次运算算（平方、累加、乘 `rstd`、乘 weight）：训练前向读 64 MiB、写 64 MiB，算术强度约 1；decode 的 `fused_add_rms_norm` 多一次加残差，读 `input`、`residual` 各 512 KiB、写回两块，共 2 MiB，约 0.6。**它和 M 无关**：每个元素读一次写一次，多几行只是多几份同样的活。

![H100 屋顶模型上训练与 decode 的主要算子](/img/in-post/training-vs-inference-operators-roofline.svg)

**说明**：

- 训练的两个大算子都贴着算力屋顶；decode 的同一个 GEMM 和 attention 落在左侧斜线上，性能等于算术强度 × 3.35 TB/s；
- **RMSNorm 两边都在最左下角**，M 多大对它没有影响。它的分叉全部来自要不要反向（第二章第 2 节）；
- M 对 RMSNorm 还有一个间接的影响，是活的大小：按带宽算，训练一次前向至少 40 µs，decode 一次只有 0.63 µs，CPU 逐个启动 kernel 的开销反而占大头。第四章的 CUDA Graph 就是为此。

### 4. 瓶颈相反，优化方向相反

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：M 决定瓶颈，瓶颈决定两边各自优化什么
flowchart TB
    S["<b>同一个 GEMM：K = 4096，N = 28672</b>"]
    T["<b>训练与 prefill：M = 8192</b><br/>• 算术强度 2493，算力受限<br/>• 训练每层还多两次同样大的反向 GEMM"]
    D["<b>decode：M = 64</b><br/>• 算术强度 62.9，带宽受限<br/>• attention 只有 4 FLOP/B"]
    TO["<b>训练优化什么</b><br/>• 提高算力：FP8 Tensor Core（TE 的 FP8 配方）<br/>• 省显存：融合、FP8 保存、重计算<br/>• 形状固定，一张 CUDA Graph 录前向 + 反向"]
    DO["<b>decode 优化什么</b><br/>• 少读字节：低比特权重、FP8 KV cache<br/>• 攒大 batch：权重读一遍，多算几行<br/>• 省启动开销：按 51 个大小捕获 CUDA Graph<br/>• attention 沿 KV 切分（split-KV）补并行度"]
    S -- "M 很大" --> T
    S -- "M 很小" --> D
    T --> TO
    D --> DO
```

**说明**：

- **训练只能提高算力**：H100 的 FP8 [Tensor Core](# "tip: GPU 上专做小块矩阵乘加的硬件单元，GEMM 与 attention 的算力主要来自它。") 稠密峰值是 bf16 的两倍，这是 TE 做 FP8 训练的出发点。另一个瓶颈是显存，来自第二章那些要留到反向的张量；
- **decode 要少读字节，或者一次读完多算几行**：4 bit 权重把一步读权重的下限从 4.48 ms 降到约 1.15 ms；batch 从 64 涨到 128，算术强度从 62.9 涨到 123.6，单步时间几乎不变。两种办法怎样互相影响，见[《推理侧算子》](/inference-side-operators.html#3-低比特权重格式)；
- **split-KV** 是 decode 独有的：每个请求只有一行 Q，沿 Q 切不出足够的线程块，attention kernel 就沿 KV 切成几段并行，再合并。训练时 Q 长 8192，不需要。

## 四、根源二：M 变不变，两边怎样录 CUDA Graph

> **两边都用 CUDA Graph，为什么一边录一张、一边录 51 张？[^q3]**

[CUDA Graph](# "tip: CUDA 的一种执行方式：把一串 kernel 启动连同参数和显存地址录成一张图，之后一次提交整张图重放，省掉逐个启动的 CPU 开销。") 把一串 kernel 启动连同参数、地址、形状录下来，之后一次提交、整张重放，省掉逐个启动的 CPU 开销。代价是录下的形状不能变。M 变不变，决定了要录几张：

![两边录下的 CUDA Graph：一张整步的大图，对 51 张只有前向的小图](/img/in-post/training-vs-inference-operators-graphs.svg)

### 1. 训练：形状不变，录一张

torchtitan v0.5.0 默认就录（`TrainingConfig.disable_accelerator_graphs` 默认 `False`）。图里是一次参数更新的全部前向和反向；累加几个 micro-batch，图里就有几遍。形状一变就报错：

```python title="torchtitan/distributed/accelerator_graph.py：AcceleratorGraphWrapper 的输入检查（v0.5.0，节选）"
for i, expected_metadata in self._tensor_metadata.items():
    arg = args[i]
    ...
    actual_metadata = (arg.shape, arg.dtype, arg.device)
    # !ref shape-check
    if actual_metadata != expected_metadata:
        raise ValueError(
            "Accelerator graph tensor inputs must keep the same shape, dtype, "
            f"and device, but input {i} changed from "
            f"{expected_metadata} to {actual_metadata}"
        )
```

节选省略了「输入从张量变成别的类型」的检查和非张量输入的检查。

**说明**：

- 报错里的两组形状，一组是[录图时记下的](#shape-check)，一组是这一步的输入。训练中途把序列长从 8192 换成 4096 就会碰到；
- 数据管线因此要把每个 micro-batch 补齐或截断到同一长度。确实要变长，设 `disable_accelerator_graphs = True`；
- 训练里也有一样东西每步不同：一条 8192 的序列由几篇文档拼成，记录文档起止位置的数组长短不一。torchtitan 给它设上限 `max_num_documents`，补到固定长度；开着 CUDA Graph 又没设，配置校验直接报错；
- Megatron-LM 的 `cuda_graph_impl` 默认 `"none"`，可选 `local`、`transformer_engine`、`full_iteration`，示例脚本没有打开。

### 2. 推理：形状每步都变，录一组

vLLM 启动时按 51 个 token 数各录一张，每一步向上补齐到最近的一张。拿 RMSNorm 和 KV 写入看补齐的 7 行会怎样：

| 算子 | 65 个请求、补到 72 行时 | 补齐行会不会影响真实行 |
|---|---|---|
| RMSNorm | 72 行都算，后 7 行算的是缓冲区里的旧数据 | 不会，一行一行独立，结果也没人读 |
| KV 写入 | 补齐行的 `slot_mapping` 是 −1，kernel 见到就返回 | 不跳过就会：把垃圾写进别的请求的块 |

Table: 补齐的 7 行在两个算子里怎样处理

51 个大小怎样来、整图和分段怎样选，见[《推理侧算子》](/inference-side-operators.html#5-可被-cuda-graph-捕获)。

### 3. 两边对算子的要求

| 要求 | 训练：一张整图 | 推理：一组图，补齐、分段 |
|---|---|---|
| 图里不做 CPU 与 GPU 的同步 | 要 | 要 |
| 输入地址固定 | 要，每步把输入拷进录图时的缓冲区 | 要，同样的做法 |
| 图里要录反向 | 要 | 没有反向 |
| 补齐行不能有副作用 | 不需要，没有补齐行 | 要 |
| 输出由调用者预先分配 | 不需要，整张图没有图内图外之分 | 要：分段时 attention 在图外，必须写进图内算子认得的地址 |

Table: CUDA Graph 对两边算子的要求

**两边都受 CUDA Graph 约束；推理独有的是最后两条**，它们来自「为变化的 M 准备多张图」。第二章里 vLLM 的 `silu_and_mul` 把输出写进调用者分配的 `result`，除了没有反向，这也是一个原因。

## 五、逐项对照：每一处分叉由哪个根源推出

> **训练和推理的算子在哪几处分叉，哪几处推不出来？[^q4]**

### 1. 对照总表

| 对比项 | 训练（torchtitan / Megatron-LM + TE） | 推理（vLLM v0.35.0） | 由哪个根源推出 |
|---|---|---|---|
| 契约的形式 | 返回新张量，输出列表为反向设计 | 输出预先分配，可原地改写输入 | 反向<br/>M 变（分段图要固定地址） |
| 为反向保存 | SwiGLU 一层 448 MiB<br/>RMSNorm 一步 4.06 GiB | 0 | 反向 |
| 每个线性层的 GEMM | 3 次 | 1 次 | 反向 |
| 融合的边界 | 归一化 + 线性层，连反向一起写 | 通信 + 归一化 + 量化，只有前向 | 反向 |
| 数值验收 | 前向容忍度、梯度检查、收敛曲线 | 前向容忍度 | 反向 |
| 权重的格式 | float32 主参数，算时转 bf16 | bf16 或低比特，按选中的 kernel 重排 | 反向（要更新，还是只读）<br/>M 小（要少读字节） |
| 瓶颈 | 算力，三次 GEMM 都是 | prefill 算力，decode 带宽 | M 多大 |
| CUDA Graph | 一张整图 | 51 张，补齐、分段 | M 变不变 |
| 结果难复现在哪 | 反向里多个线程往同一处累加 | 同一行在不同 batch 里按不同分组求和 | 反向<br/>M 变 |
| 跨步的状态 | 优化器的矩、FP8 的 scale，进 checkpoint | KV cache，到请求结束 | 训练侧：反向<br/>**推理侧推不出** |
| K、V 放在哪 | 本步现算的连续张量，反向用完释放 | 分页缓存，按块表读写 | **推不出** |
| 最后一步 | 损失 | 采样，按分布验收 | **推不出** |
| 库来源 | ATen、Inductor、TE、上游 FlashAttention | vLLM 自己的 kernel、自己的 FlashAttention 分支、FlashInfer | **推不出** |

Table: 训练算子与推理算子的逐项对照

**说明**：推不出的几项另有来历。

- **KV cache、分页、采样**来自推理要逐个 token 生成：历史的 K、V 每步都要再读，所以留着；请求会长到多长事先不知道，所以分页；每步要从分布里抽一个 token。训练一次看完整条序列，没有这三件事。写入和读取的步骤见[《推理侧算子》](/inference-side-operators.html#四attention-与分页-kv-cache)；
- **库来源**是各家把算子放在哪一层的选择，见[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)。

下面四节各看一项的细节。

### 2. 状态活多久

| 状态 | 负载 | 谁产出 | 活多久 |
|---|---|---|---|
| 为反向保存的张量（SwiGLU 的输入、RMSNorm 的 `rstd`、attention 的 LSE） | 训练 | 前向 | 本步前向到本步反向 |
| 重计算用的 RNG 状态、第一遍的 FP8 scale | 训练 | 前向 | 本步前向到本步重算 |
| 优化器状态（`exp_avg`、`exp_avg_sq`） | 训练 | 优化器 | 整个训练，随 checkpoint 跨任务 |
| FP8 的 `scale` 与 `amax_history`（[amax](# "tip: absolute maximum，张量所有元素绝对值的最大值。") 的历史） | 训练 | TE 的 delayed scaling | 跨迭代，随 checkpoint 跨任务 |
| KV cache | 推理 | `reshape_and_cache_flash` | 跨步，到请求结束 |
| 采样的 seed 状态 | 推理 | 每个请求 | 到请求结束 |

Table: 两类负载里算子状态的寿命

训练的状态以「步」和「迭代」为单位：本步反向用完就丢，或者跨迭代、进 checkpoint。推理的状态以「请求」为单位：跨步保留，但从不进 checkpoint。以 RMSNorm 为例：

![RMSNorm 相关的状态在训练一步与推理一个请求里各活多久（示意）](/img/in-post/training-vs-inference-operators-state-lifetime.svg)

**说明**：

- 训练：层 0 的 RMSNorm 最早存、最晚用，它的 64 MiB 要扛过整个前向和几乎整个反向；65 次调用在前向结束时同时活着，约 4.06 GiB。[重计算](/training-side-operators.html#五重计算被重算的一段要能重放)能省显存，就是因为不存 `input`，反向时再算一遍；
- 推理：`input`、`residual` 是每步复用的缓冲区，一步结束就没有意义了；跨步活着的只有 KV cache，它属于 attention。

**看一个算子占多少显存，训练里看它为反向留了什么、留多久；推理里看它有没有跨步的状态**。

### 3. 精度与格式

| 对象 | torchtitan | Megatron-LM（示例脚本 `train_llama3_8b_h100_fp8.sh`） | vLLM（bf16 服务） |
|---|---|---|---|
| 计算 | bf16（`param_dtype = "bfloat16"`） | bf16，线性层与 attention 走 FP8（`--fp8-format hybrid`） | bf16 |
| 权重 | FSDP2 分片保存，前向前转 bf16 | bf16 参数，分布式优化器另存 float32 的 `main_param` | bf16 只读；量化模型为选中的 kernel 重排 |
| 梯度规约 | float32（`reduce_dtype`） | bf16（`--grad-reduce-in-bf16`） | 没有 |
| 优化器状态 | float32 | float32 | 没有 |
| FP8 scale | 默认不开；开了用 MXFP8，每 32 个数一个 scale，每次量化现算 | delayed scaling，amax 历史 1024 步 | 权重 scale 离线定好；激活 scale 静态或每步动态计算 |

Table: 两类负载的数据类型与格式

**说明**：

- 训练要用 float32 存主参数，因为每步的更新很小，bf16 装不下：1.0 加 0.0003 会舍回 1.0（[《训练侧算子》](/training-side-operators.html#2-参数用-float32-存)）。以 RMSNorm 的 weight 为例，4096 个参数在训练里有主参数、梯度、两个矩四份 float32，共 64 KiB；推理只有一份 bf16，8 KiB；
- 推理的权重只读，没有这个问题，可以为一个 kernel 重排成任意格式，甚至降到 4 bit。

两边都用 FP8，用在 SwiGLU 上却是两回事：

| 对比项 | 训练：`fp8_input_store` | 推理：`silu_and_mul_quant` |
|---|---|---|
| 转成 FP8 的是什么 | SwiGLU 的**输入**，为反向保存的那份副本 | SwiGLU 的**输出**，下一个 GEMM 的输入 |
| 有没有 scale | 没有，`x.to(torch.float8_e4m3fn)` 直接转 | 有，静态的张量级 scale（`kFp8StaticTensorSym`） |
| 为了什么 | 一层少存 224 MiB | 下一个 FP8 GEMM 直接读 FP8 输入，少一次量化 kernel |
| 谁触发 | `TransformerConfig.activation_func_fp8_input_store` | 模型代码里的 `maybe_fused_act_quant`：下一个线性层要静态 FP8 输入时，直接调用这个融合算子；没这样写的模型，开编译时由 `ActivationQuantFusionPass` 在图上融 |

Table: SwiGLU 在两边使用 FP8 的方式

### 4. 融合的边界画在哪

融合是把几个相邻的算子写成一个 kernel 或一个模块。同一个 RMSNorm，两边各自和谁融在一起：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：RMSNorm 在训练与推理里的融合边界
flowchart LR
    subgraph TRN["训练：TE 的 LayerNormLinear"]
        direction TB
        T1["<b>前向：一个模块</b><br/>• rmsnorm_fwd：归一化，输出可直接是 FP8<br/>• GEMM：ln_out × W"]
        T2["<b>为反向保存</b><br/>• inputmat、ln_out（wgrad 要用）、rsigma"]
        T3["<b>反向</b><br/>• dgrad、wgrad 两次 GEMM<br/>• rmsnorm_bwd 用 rsigma 算 dx、dweight"]
        T1 -- "存下" --> T2
        T2 -- "反向读回" --> T3
    end
    subgraph INF["推理：vLLM 的编译 pass"]
        direction TB
        I1["<b>上一层的 all-reduce</b><br/>• 张量并行的部分和求和"]
        I2["<b>一个融合 kernel</b><br/>• 求和 + 加残差 + RMSNorm<br/>• 输出可直接量化成 FP8"]
        I3["<b>下一个 GEMM</b><br/>• 直接读 FP8 输入"]
        I1 -- "FlashInfer 融合" --> I2
        I2 -- "不落 bf16 中间结果" --> I3
    end
    TRN ~~~ INF
```

**说明**：

- **训练**画在「归一化 + 线性层」上：两者的反向要共用 `ln_out` 和 `rsigma`，一起写才能决定存什么；
- **推理**画在「通信 + 归一化 + 量化」上：这几步都是把 `[64, 4096]` 读写一遍，各自只要零点几微秒，融在一起省的是 kernel 次数和中间读写。怎样在图上找到它们并替换，见[《算子的实现路线》](/operator-implementation-routes.html#2-图上按模式替换认出一段子图换成手写的融合-kernel)；
- 两边都会把归一化的输出直接写成 FP8 交给下一个 GEMM。TE 的 `rmsnorm_fwd` 接受一个 `output_quantizer`，scale 来自历史；vLLM 的 `rms_norm_static_fp8_quant` 用离线定好的 scale。**想法相同，scale 的来历不同**。

### 5. 验收与确定性

**验收**：推理算子只要前向在容忍度之内。训练算子还要验梯度：反向写错一个符号，前向逐位相同，任何只比前向的测试都会通过，要用 [gradcheck](# "tip: 用有限差分数值地求梯度，与 autograd 算出的梯度比对。") 才查得出来（[《带反向的算子》](/operators-with-backward.html#4-用-gradcheck-查公式)），最后还要看收敛曲线。

**确定性**：两边都有开关，解决的问题不同。

| 对比项 | 训练 | 推理 |
|---|---|---|
| 要什么 | 同样的输入跑两次，结果相同 | 同一个请求不管和谁同批，结果相同 |
| 为什么做不到 | 反向里多个线程往同一处累加，先后不定 | kernel 按 M 选分组方式，加法的先后跟着变 |
| 开关 | Megatron-LM 的 `--deterministic-mode` | vLLM 的 `VLLM_BATCH_INVARIANT` |
| 在 attention 上做什么 | `NVTE_ALLOW_NONDETERMINISTIC_ALGO` 设成 0，TE 只选确定性的实现 | split-KV 的段数固定为 1 |
| 在别处做什么 | 关掉交叉熵融合，`NCCL_ALGO` 设成 `Ring`<br/>打开 `torch.use_deterministic_algorithms(True)` | Hopper 上通过 cuBLAS 的 workspace 配置关掉 split-K |

Table: 两边的确定性各指什么

共同的原因是浮点加法换个顺序结果可以不同。vLLM 的 `fused_add_rms_norm` 就是例子：本步少于 256 个 token 时每个线程块 1024 个线程，否则 256 个。同一行的平方和，这一步和下一步可能按不同的分组相加：

![fused_add_rms_norm 按 token 数选线程数：同一行的平方和被分成不同的部分和](/img/in-post/training-vs-inference-operators-block-split.svg)

训练用的 `_fused_rms_norm` 线程数固定，没有这个问题。

> [!NOTE] 换分组会差多少
> 4 个 bf16 数 256、1、1、1，从左往右加得 256，两两相加得 258，先加小的得 260（PyTorch 2.2.2 CPU 实算）：
>
> ![bf16 里 256 + 1 + 1 + 1 按三种顺序相加，每一步舍入到哪一格](/img/in-post/training-vs-inference-operators-sum-order.svg)
>
> 256 附近的 bf16 数每隔 2 才有一个，1 只有半格，加上去会按「舍入到偶数」丢掉或进位。真实 kernel 在 float32 里累加，差别小得多：在 CPU 上按 `fused_add_rms_norm` 的两种分组模拟 2000 行随机 bf16 数据，677 行的平方和不同，271 行的 `rstd` 不同，还没有大到改变 bf16 输出。模拟用的是线程内顺序累加、线程间两两相加，不是 `BlockReduce` 的逐位复现。

这些差别怎样传到输出的 token、批不变模式做了什么，见[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html#三同一实现不同-batch-组成)。

## 六、共享的部分

> **训练和推理共享哪几样东西？[^q5]**

### 1. 同一套算子定义

PyTorch v2.14.0 的 `native_functions.yaml` 有 2585 条算子定义，其中名字带 `backward` 的有 209 条；`derivatives.yaml` 有 688 条求导规则。推理用到的是前向那部分，训练在同一份 schema 上再加反向算子和求导规则。**推理侧没有另一套「推理版」的 ATen 算子**：vLLM 调用的 `F.linear`，开编译时 `forward_native` 里的 `F.silu`、`mul`，和训练调用的是同一个注册。

拿 RMSNorm 看同一套定义被两边各用掉哪一部分：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：同一套 ATen 定义，训练用前向、反向和求导规则，推理只用前向
flowchart TB
    Y["<b>native_functions.yaml（2585 条定义）</b><br/>• 前向：_fused_rms_norm、pow、mean、rsqrt 等<br/>• 反向：209 条，如 _fused_rms_norm_backward"]
    D["<b>derivatives.yaml（688 条求导规则）</b><br/>• _fused_rms_norm 的反向调用 _fused_rms_norm_backward<br/>• 引用 input、result1、weight → 这三个要保存"]
    T["<b>训练：torchtitan 的 nn.RMSNorm</b><br/>• 前向调用 _fused_rms_norm<br/>• 按求导规则建 FusedRmsNormBackward0<br/>• 反向调用 _fused_rms_norm_backward"]
    I["<b>推理：vLLM 的 RMSNorm（开编译）</b><br/>• 调用参考实现 forward_native<br/>• 由 pow、mean、rsqrt、mul 几个原语组成<br/>• inference_mode：不查求导规则"]
    Y -- "前向与反向定义" --> T
    D -- "求导规则" --> T
    Y -- "只用前向原语" --> I
```

两边的前向取自同一份定义；训练多用的是反向定义和求导规则。

有的 schema 从一开始就同时为两类负载写，例如 PyTorch 自己的 FlashAttention 前向：

```yaml title="aten/src/ATen/native/native_functions.yaml 与 tools/autograd/derivatives.yaml：_flash_attention_forward（PyTorch v2.14.0，节选）"
# native_functions.yaml
- func: _flash_attention_forward(Tensor query, Tensor key, Tensor value,
    Tensor? cum_seq_q, Tensor? cum_seq_k, SymInt max_q, SymInt max_k,
    float dropout_p, bool is_causal, bool return_debug_mask, *,
    float? scale=None, SymInt? window_size_left=None,
    SymInt? window_size_right=None, Tensor? seqused_k=None,
    Tensor? alibi_slopes=None, Tensor? block_table=None,
    int? num_splits=None)
    -> (Tensor output, Tensor softmax_logsumexp, Tensor rng_state,
        Tensor unused, Tensor debug_attn_mask)

# derivatives.yaml
- name: _flash_attention_forward(...)
  output_differentiability: [True, False, False, False, False]
  query, key, value: _flash_attention_backward_symint(grad, query, key, value,
    output, softmax_logsumexp, cum_seq_q, cum_seq_k, max_q, max_k, dropout_p,
    is_causal, rng_state, unused, scale, window_size_left, window_size_right)
```

源文件里每条 schema 是一行，这里按参数折行；`derivatives.yaml` 一条里的完整签名用 `(...)` 代替。

**说明**：

- 前向的参数里既有训练要的 `dropout_p`，也有推理要的 `seqused_k`、`block_table`（分页 KV）、`num_splits`（split-KV）；输出里的 `softmax_logsumexp`（每行 softmax 分母的对数，简称 LSE）和 `rng_state` 是给反向的；
- 求导规则里，反向要用 `output` 和 `softmax_logsumexp`，所以训练调用时这两个张量会被保存；反向的签名里没有 `block_table`，分页 KV 只在前向有意义；
- `torch.nn.attention.varlen.varlen_attn` 包了这个算子和对应的 cuDNN 算子：torchtitan 默认的 `varlen` attention 用它训练，它也接受 `block_table` 做推理。

推理引擎自己定义的算子，参考实现同样用 PyTorch 原语写：vLLM 的 RMSNorm 是转 float32、`pow`、`mean`、`rsqrt`、乘 weight，SwiGLU 的 `forward_native` 和 Megatron-LM 的 `swiglu` 是同样两个原语。**两边的「算什么」最终都落在同一套 PyTorch 原语上**，所以能互相比对。

### 2. PyTorch 原语与编译器

| 共享的东西 | 训练侧怎样用 | 推理侧怎样用 |
|---|---|---|
| `F.linear` → cuBLAS | torchtitan 的线性层（前向是 `F.linear`，反向自己写） | vLLM 在 CUDA 上对未量化线性层一律调用 `F.linear` |
| Inductor 生成 Triton kernel | torchtitan 默认编译 SwiGLU、RoPE、损失三段；Megatron 的 `jit_fuser` 编译交叉熵，没装 Triton 时也编译 SwiGLU | vLLM 默认开编译，归一化、激活、[RoPE](# "tip: Rotary Position Embedding，旋转位置编码。") 由 Inductor 融合 |
| [FlexAttention](# "tip: PyTorch 的 attention 原语：用户写 score_mod、mask_mod 两个小函数，torch.compile 生成对应的 Triton kernel。") | torchtitan 的可选 attention（`flex`、`flex_flash`） | vLLM 的 attention 候选表里的第四项（`FLEX_ATTENTION`） |
| `torch.autograd` 与 `inference_mode` | 建图、保存、反向 | 整步在 `inference_mode` 下运行，不建图 |

Table: 两边共用的 PyTorch 原语与编译器

同一段原语交给 `torch.compile`，两边走的是同一套编译器，只在中间一步分开。`torch.compile` 由三个组件串起来：[Dynamo](# "tip: torch.compile 的前端：执行 Python 字节码时把张量运算录成一张 FX 计算图，遇到录不了的代码就断图回到 Python。") 把 Python 代码录成一张计算图；[AOTAutograd](# "tip: torch.compile 里把前向与反向追踪成一张联合图、再切成两张图的组件，切分时决定保存哪些中间结果。") 在训练时把前向和反向一起追踪成一张联合图，再切成前向图和反向图；Inductor 把每张图里能融合的算子融成 Triton kernel。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：同一段 RMSNorm 原语在训练与推理里经过的编译路径
flowchart TB
    P["<b>同一段原语</b><br/>• x.float()、pow(2)、mean(-1)、rsqrt、mul weight"]
    G["<b>Dynamo</b><br/>• 录成一张 FX 计算图"]
    J["<b>训练：AOTAutograd 联合图</b><br/>• 前向 + 反向一起追踪<br/>• 分区器决定保存 rstd 还是在反向里重算"]
    F["<b>推理：只有前向图</b><br/>• inference_mode 下不追踪反向<br/>• 没有保存这件事"]
    K1["<b>Inductor：两张图各生成 kernel</b><br/>• 前向 kernel 多写出要保存的张量<br/>• 反向 kernel 读回它们"]
    K2["<b>Inductor：一张图生成 kernel</b><br/>• 还能和前后的量化、通信算子融合（vLLM 的 pass）"]
    P --> G
    G -- "要反向（训练）" --> J
    G -- "inference_mode" --> F
    J --> K1
    F --> K2
```

**说明**：

- 分叉点只有一个：要不要追踪反向。训练侧 `torch.compile` 默认的分区器是 `min_cut_rematerialization_partition`，它可以选择不保存某个便宜的中间结果、在反向里重算，用一点计算换显存；推理侧没有这个问题；
- 所以「编译器是共享的」要精确地读：**前端与代码生成共享，前向 / 反向的切分和保存决策只在训练侧发生**。

### 3. 大形状的前向 kernel

prefill 与训练前向的 M 都是 8192，GEMM 与 attention 的形状相同，用的 kernel 也来自同一处或同一个家族：

- **GEMM**：两边都由 [cuBLAS](# "tip: NVIDIA 的稠密线性代数库；cuBLASLt 是它面向矩阵乘的轻量接口，支持更多数据类型与融合的后处理。") / cuBLASLt 按形状挑 kernel。torchtitan 与 vLLM 调的是同一个 `F.linear`；TE 直接调 cuBLASLt；
- **attention**：两边都是 [FlashAttention](# "tip: 一种分块计算 attention 的 kernel：把 Q、K、V 按块读进片上存储，在块内做 online softmax，不把 T × T 的分数矩阵写回显存。") 这一族算法，交付方式不同。TE 的 `TEDotProductAttention` 导入上游的 `flash_attn`（FA2）、`flash_attn_interface`（FA3）包，前向、反向都用，它和 torchtitan 都还能选 cuDNN；vLLM 从自己维护的 `vllm-project/flash-attention` 分支构建 `vllm.vllm_flash_attn`，它的 `flash_attn_interface.py` 只调用 `varlen_fwd`、`fwd` 这类前向入口，没有反向；PyTorch 自己也带一份，就是第 1 节的 `_flash_attention_forward`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：FlashAttention 一族在训练与推理两侧的交付方式
flowchart TB
    UP["<b>上游 Dao-AILab/flash-attention</b><br/>• FA2：flash_attn 包<br/>• FA3（Hopper）：flash_attn_interface 包<br/>• 前向 + 反向"]
    TE["<b>训练：TE 的 TEDotProductAttention</b><br/>• 直接导入上游包<br/>• 前向、反向都用"]
    VF["<b>推理：vllm-project/flash-attention 分支</b><br/>• 构建成 vllm.vllm_flash_attn<br/>• 只暴露 varlen_fwd、fwd 等前向入口<br/>• 按 vLLM 的 KV 布局与发版节奏改动"]
    PT["<b>PyTorch 自带的一份</b><br/>• _flash_attention_forward / _backward<br/>• 两边都能调用"]
    UP -- "原样安装" --> TE
    UP -- "分出一个分支" --> VF
    UP -- "源码并入 ATen" --> PT
```

**同一族 kernel，训练要前向和反向，推理只要前向**；推理的分支省掉反向，换来按自己的 KV 布局与发版节奏改动的自由（为什么维护分支，见[《算子在库之间的流动》](/operators-flowing-between-libraries.html)）。

### 4. 通信库

两边的集合通信最终都是 [NCCL](# "tip: NVIDIA Collective Communications Library，NVIDIA 的集合通信库。")，进入方式不同：

| | 训练 | 推理（vLLM） |
|---|---|---|
| 大消息 | [FSDP2](# "tip: PyTorch 的 Fully Sharded Data Parallel 第二版：参数、梯度、优化器状态按数据并行的卡分片。") / 分布式优化器经 `torch.distributed` 的 NCCL 进程组 | pynccl：vLLM 用 ctypes 直接加载 `libnccl.so.2` 调用 |
| 小消息 | 同上 | 先问 FlashInfer 的 all-reduce、vLLM 自己的 custom all-reduce 和 PyTorch 对称内存，都不接才轮到 NCCL |
| 开编译 | 不变 | 张量并行时 FlashInfer 的 all-reduce + RMSNorm 融合 kernel |

Table: 两边进入 NCCL 的方式

`find_nccl_library` 在 CUDA 上返回的就是 `libnccl.so.2`，和 PyTorch 已经加载的是同一个库。推理多出来的几种实现，是因为消息小得多：

| 场景 | 一次通信的内容 | 大小 |
|---|---|---:|
| 训练，torchtitan FSDP2，一层的梯度 reduce-scatter（float32 规约） | 一层投影的 2.18 × 10⁸ 个参数 × 4 B | 832 MiB |
| 训练，Megatron-LM（`--grad-reduce-in-bf16`） | 同样一层的梯度 × 2 B（实际按桶分批发出） | 416 MiB |
| 推理 prefill，两卡张量并行，一次 all-reduce | 8192 × 4096 × 2 B | 64 MiB |
| 推理 decode，两卡张量并行，一次 all-reduce | 64 × 4096 × 2 B | 512 KiB |

Table: 两类负载下单次集合通信的消息大小（Llama 3 8B，bf16 激活）

训练一层的梯度通信是 decode 一次 all-reduce 的 1664 倍。大消息比的是带宽，NCCL 的环、树算法正合适；512 KiB 的消息比的是延迟，vLLM 才另写实现。各种实现按卡数和消息大小怎样分，见[《推理侧算子》](/inference-side-operators.html#五张量并行的-all-reduce-按消息大小选实现)。

## 七、同一个算子在两边的实现

把[《训练侧算子》的「逐行对照两种做法」](/training-side-operators.html#2-逐行对照两种做法)与[《推理侧算子》的「prefill 与 decode 的来源表」](/inference-side-operators.html#5-prefill-与-decode-的来源表)两张来源表逐行对齐，每一行标出关系：同一个 kernel、同一个库里按形状挑的不同 kernel、同一族算法的不同构建，还是不同的库。

| 计算 | torchtitan v0.5.0 | Megatron-LM core_v0.21.0 + TE v2.22.0 | vLLM v0.35.0（H100，默认开编译） | 关系 |
|---|---|---|---|---|
| RMSNorm | ATen 的 `_fused_rms_norm`，多返回 `rstd` | TE 的 `rmsnorm_fwd`，并进 `LayerNormLinear`，返回 `rsigma` | Inductor 生成的 Triton kernel；不开编译时 `_C.fused_add_rms_norm` | 不同的库，契约相同 |
| 投影 | `nn.Linear` 的子类 → cuBLAS | TE 的 GEMM → cuBLASLt | `F.linear` → cuBLAS | 同一个库，按 M 挑不同 kernel |
| attention | PyTorch 的 `varlen_attn`：cuDNN 优先，其次 FlashAttention | `TEDotProductAttention`：上游 flash-attn、cuDNN FusedAttention 或非融合 | vLLM 分支的 FA3 `flash_attn_varlen_func`，带 `block_table` | 同一族算法，cuDNN 或 FlashAttention 的不同构建 |
| SwiGLU | Inductor 生成的 Triton kernel，前向、反向各一个 | `TritonSwiGLUFunction`，前向、反向各一个手写 Triton kernel | Inductor 生成的 Triton kernel；不开编译时 `_C.silu_and_mul` | 不同 kernel，契约相同 |
| KV 写入 | 没有 | 没有 | `reshape_and_cache_flash` | 推理独有 |
| 损失 / 采样 | `F.cross_entropy` | `fused_vocab_parallel_cross_entropy` | FlashInfer 的 top-k / top-p，或 Triton 的 `gumbel_sample` | 各自独有 |
| 优化器 | PyTorch 的 fused AdamW | TE → Apex → PyTorch 回退 | 没有 | 训练独有 |
| 通信 | NCCL（`torch.distributed`） | NCCL（`torch.distributed`） | FlashInfer、custom all-reduce、对称内存、pynccl → NCCL；开编译时 FlashInfer 融合 | 同一个 NCCL；推理多出小消息实现 |

Table: 一步训练与一步推理的算子来源逐行对齐

**说明**：

1. **真正共用同一个 kernel 来源的只有投影（cuBLAS）和通信（NCCL）**，两者都是厂商基础库，接口是标准的矩阵乘和集合通信，和负载无关；
2. **attention 共用的是算法和代码血缘**：TE 用上游包，vLLM 用自己的分支，PyTorch 自带一份；cuDNN 是训练两边都能选的另一份实现，FlexAttention 是训练和推理都能用的同一个 PyTorch 原语；
3. **归一化与激活两边各写各的**：契约（数学语义）相同，kernel 来自三个不同的地方。这些逐元素、按行的算子最容易被融合，融合对象又在两边完全不同（训练融反向与保存，推理融量化与通信），所以共用一个 kernel 的收益最小；
4. **各自独有的一组**：推理的 KV 写入、采样，训练的优化器、损失。它们对应各自负载才有的步骤。

表里每一行的算子怎样实现、怎样接进引擎，在《算子开发》系列里各有一篇：投影的低比特版本见[《低比特线性层》](/low-bit-linear-layer-operators.html)，attention 与 KV 写入见[《attention 后端与 KV cache（上）》](/attention-backends-layout-write-and-read.html)，采样与张量并行的通信见[《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html)，RMSNorm 与 SwiGLU 的反向见[《带反向的算子》](/operators-with-backward.html)，优化器见[《融合优化器》](/fused-optimizer-operators.html)。

## 八、契约统一、实现分离

> **组织上，训练和推理的算子应该合成一套，还是分成两套？[^q6]**

### 1. 三种组织方式

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：训练与推理共用契约层，kernel 按负载分组
flowchart TB
    K["<b>契约层：共用一套</b><br/>• schema 与数学语义（native_functions.yaml、torch_bindings.cpp）<br/>• 用 PyTorch 原语写的参考实现<br/>• 按数据类型的容忍度与测试基础设施"]
    SH["<b>共用的 kernel</b><br/>• cuBLAS 的 GEMM、NCCL<br/>• FlashAttention 一族、FlexAttention"]
    TR["<b>训练组</b><br/>• 带反向的融合算子（TritonSwiGLUFunction、LayerNormLinear）<br/>• 保存格式、重算、FP8 scale 状态<br/>• 融合优化器"]
    IN["<b>推理组</b><br/>• 预分配输出、原地改写的算子<br/>• 分页 KV 的写入与读取<br/>• 低比特权重 kernel、采样"]
    K -- "大形状、与负载无关" --> SH
    K -- "M 固定且大，要反向" --> TR
    K -- "M 小且多变，只要前向" --> IN
```

**说明**：

- **契约统一**：一个算子「算什么」只写一次，用 PyTorch 原语写成参考实现。训练侧的新实现用它验前向、再验梯度；推理侧的新实现用它按容忍度比对。参考实现同时也是新模型第一天能跑起来的那条路径；
- **实现分离**：kernel 按负载分组。两组的契约风格不同（函数式还是预分配）、状态不同（为反向保存还是跨步缓存）、形状不同（M = 8192 固定还是 M = 64 多变），硬要一个 kernel 同时满足，要么训练背上 `Tensor!` 和补齐行，要么推理背上 `rstd` 和保存；
- **共用的 kernel 留在下层**：只有接口标准、与负载无关的大算子（GEMM、集合通信、attention 算法）适合两边共用，它们本来就在厂商库或独立领域库里。

合成一套和分成两套的代价：

| 方案 | 解决什么 | 不解决什么 |
|---|---|---|
| 方案一：契约与 kernel 都只有一套 | 只维护一份代码 | 推理的预分配、补齐、低比特和训练的反向、保存互相拖累；decode 的瓶颈与训练相反，同一套调优两边都不最优 |
| 方案二：契约与 kernel 各两套 | 两边各自最优 | 同一个 RMSNorm 两份语义，训推不一致没有基准可比，问题只能在 RL 或线上暴露 |
| 方案三：契约一套，kernel 按负载分组 | 语义只有一份，两边都和它比；kernel 各自为形状优化 | 两组 kernel 的数值差仍然存在，要靠容忍度与一致性模式管理 |

Table: 训练与推理算子的三种组织方式

### 2. 两个例子：能不能共用，逐条问

按方案三，拿到一个算子依次问三条：算什么（契约）、要不要反向、M 多大且变不变。

#### 2.1 把 vLLM 的 `fused_add_rms_norm` 拿来训练

- 契约：算的是同一个「加残差 + RMSNorm」，参考语义一致，这一条过；
- 要不要反向：它把 `input` 原地改写成归一化结果，反向要的原始 `input` 已经没了；也不输出 `rstd`，反向只能从改写后的 `residual` 重算。要用，就得在外面包一层 `autograd.Function`，先拷一份 `input`（64 MiB）再调用，原地改写省下的那次分配又花回去了；
- M：训练 M = 8192 ≥ 256，kernel 用 256 个线程的配置，没问题，但这个配置是按 decode 的访存延迟调的，不是按训练的吞吐。

结论：不拿来用。训练侧继续用返回新张量、带 `rstd` 的 `_fused_rms_norm`，两边共享的是参考实现和容忍度。

#### 2.2 新模型把激活换成 GeGLU（silu 换成 gelu）

- 契约：先用 PyTorch 原语写一份参考实现（`F.gelu(x[..., :d]) * x[..., d:]`），两边共用；
- 训练：形状固定、要反向，用 `torch.compile` 让 AOTAutograd 生成前向和反向，或像 `TritonSwiGLUFunction` 那样手写一个 `autograd.Function` 并过 `gradcheck`；
- 推理：只要前向，默认开编译时 `forward_native` 直接交给 Inductor 就能跑；要手写 CUDA kernel，就按 `silu_and_mul` 的样子写成 `(Tensor! result, Tensor input) -> ()`，让它能进 CUDA Graph，再用参考实现按容忍度比对。

结论：参考实现写一次，kernel 两边各写各的（或都交给编译器），测试都对准同一份参考。

### 3. 代价：训推不一致

方案三留下的问题就是训推不一致。同一个 RMSNorm，数学上相同，舍入的位置不同：

- PyTorch 的 `_fused_rms_norm` CUDA kernel 在 float32 里算完 `weight × (rstd × x)` 才转回 bf16，舍入一次；
- vLLM 的参考实现（开编译时走的那份）先把归一化结果转回 weight 的类型，再在 bf16 里乘 weight，舍入两次。

拿[《无状态小算子——RMSNorm、激活与 RoPE》的「两个都对的实现差一格」](/stateless-operators-rmsnorm-activation-and-rope.html#3-两个都对的实现差一格)那行玩具数代进去（`x = [1, 2, 3, 4]`，`weight = [1, 0.5, 1.703125, 1]`，bf16）：第三个元素 `x × rstd = 3 × 0.36515 = 1.09545`，接下来两边不同：

- **PyTorch 的 kernel** 在 float32 里接着乘 weight，1.09545 × 1.703125 = 1.86568，最后舍入一次，得 1.8671875；
- **vLLM 的参考实现**先把 1.09545 舍成 bf16（1.09375），再乘 weight 得 1.86279，又舍一次，得 1.859375。

两者差 bf16 的一格（0.0078125）。vLLM 测试里 bf16 的默认容忍度在这个值附近允许上下各 3 格，两个都算对。

两者都在各自的容忍度之内，但逐位不同。一层差一点，32 层、几千个 token 累积下来，同一份权重在训练框架和推理引擎里算出的 logprob 就会不同。RL 后训练用推理引擎生成、用训练框架计算梯度，这个差直接进了重要性权重（[《RL 后训练基础设施（08）：异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）。这个差什么时候算 bug、怎样用批不变模式和统一的容忍度管住它，是[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)的内容。

**实现分离是两边各自取得性能的前提，代价是数值不再逐位一致；契约统一让这个差有一个共同的基准可以比较**。

## 九、本文小结

1. **训练和推理共用契约，不共用大多数 kernel**：schema、数学语义、用 PyTorch 原语写的参考实现是一套（2585 条算子定义，训练在其上多用 209 条名字带 `backward` 的定义和 688 条求导规则）；kernel 按负载分组，真正共用的只有 cuBLAS 的 GEMM、NCCL 这类与负载无关的下层算子。
2. **根源一是要不要反向**：训练把 SwiGLU 的输入留到反向（一层 448 MiB），RMSNorm 多返回一个 32 KiB 的 `rstd`，每个线性层多算 dgrad、wgrad 两次 GEMM；推理什么都不留，输出写进预先分配的缓冲区，还能原地改写输入。
3. **根源二是 M 多大、变不变**：`gate_up` GEMM 在 M = 8192 时是 2493 FLOP/B，缺算力；M = 64 时是 62.9，缺带宽，拐点 295 在两者之间。训练靠 FP8 提算力、靠重计算省显存，decode 靠低比特少读字节、靠攒 batch。
4. **prefill 说明这是两个根源**：它的 M 和训练一样，瓶颈也一样，签名和保存却和 decode 相同。
5. **CUDA Graph 两边都用**：torchtitan 把一次更新的前向加反向录成一张，形状变了就报错；vLLM 为 51 个 token 数各录一张，向上补齐。补齐行不能有副作用、输出要预先分配，这两条是推理独有的。
6. **推不出的几项**：KV cache 与分页、采样来自逐个 token 生成；库来源是各家的分层选择。
7. **RMSNorm 一步的账**：训练 65 次调用，前向 65 个 kernel 加 64 个残差相加、反向 130 个，为反向保存约 4.06 GiB；推理 65 个 kernel，保存 0。
8. **实现分离的代价是训推不一致**：同一个 RMSNorm，PyTorch 的 kernel 舍入一次，vLLM 的参考实现舍入两次，玩具行的第三个元素一个是 1.8671875，一个是 1.859375，差 bf16 的一格，都在容忍度内。

## 十、自测

1. `o_proj`（K = N = 4096）在训练 M = 8192 和 decode M = 32 时的算术强度各是多少？各在 H100 拐点的哪一侧？

   <details markdown="1"><summary>答案</summary>
   训练：$$1 / (\frac{1}{8192} + \frac{1}{4096} + \frac{1}{4096}) = 1638.4$$ FLOP/B，在拐点 295 之上，算力受限。decode：$$1 / (\frac{1}{32} + \frac{1}{4096} + \frac{1}{4096}) = 31.5$$ FLOP/B，在拐点之下，带宽受限。
   </details>

2. Megatron-LM 的 `linear_fc1`（K = 4096，N = 28672）在一步训练里一共做几次 GEMM、多少 FLOP？三次的算术强度为什么相同？

   <details markdown="1"><summary>答案</summary>
   三次：前向 `y = x Wᵀ`、dgrad `dx = dy W`、wgrad `dW = dyᵀ x`，各 $$2 \times 8192 \times 4096 \times 28672 = 1.92 \times 10^{12}$$ FLOP，共 $$5.77 \times 10^{12}$$。三次用的是同样三个维度（8192、4096、28672），只是被求和的维度不同，算术强度公式对三个维度对称，所以都是 2493。
   </details>

3. torchtitan v0.5.0 用默认配置训练，第 10 步把序列长从 8192 改成 4096，会发生什么？vLLM 遇到 token 数变化时怎么处理？

   <details markdown="1"><summary>答案</summary>
   `disable_accelerator_graphs` 默认 `False`，前两步预热，前向 + 反向在第 3 步被录成一张图，输入的形状也记了下来。形状变了，`AcceleratorGraphWrapper._validate_inputs` 抛 `ValueError`（「Accelerator graph tensor inputs must keep the same shape, dtype, and device」）。vLLM 启动时按 51 个 token 数各录一张图，每一步把 token 数向上补齐到最近的捕获大小，超过 512 就不用图。
   </details>

4. vLLM 不开编译时，`fused_add_rms_norm` 调用结束后 `input` 和 `residual` 两个缓冲区里各是什么？为什么它不需要像 `_fused_rms_norm` 那样输出 `rstd`？

   <details markdown="1"><summary>答案</summary>
   `residual` 里是 `input + residual`，`input` 里是新的 residual 乘 `rstd` 再乘 weight，即归一化后的结果；函数返回 `()`。`rstd` 只在 kernel 的共享内存里（`s_variance`），不写回：推理在 `inference_mode` 下运行，没有反向要用它。`_fused_rms_norm` 多返回 `rstd`，是因为它的求导规则引用了 `result1`，反向节点要保存它。
   </details>

5. 下面三行在两张来源表里分别是什么关系（同一个 kernel 来源、同一族算法的不同构建、不同的库）：H100 上的投影 GEMM、H100 上的 attention（Megatron + TE 对 vLLM）、四卡时 8192 个 token 的 prefill 的 all-reduce（不开编译）？

   <details markdown="1"><summary>答案</summary>
   投影：同一个库，两边都由 cuBLAS / cuBLASLt 按形状挑 kernel。attention：同一族算法的不同构建，TE 导入上游的 flash-attn 包（前向和反向），vLLM 用自己从 `vllm-project/flash-attention` 分支构建的 FA3（只有前向）。大消息 all-reduce：同一个 NCCL 库（`libnccl.so.2`），训练经 `torch.distributed`，vLLM 四卡时 64 MiB 的消息超过前面几种实现的上限，经 pynccl。
   </details>

6. Megatron-LM 的 `deterministic_mode` 和 vLLM 的 `VLLM_BATCH_INVARIANT` 各解决什么问题？各自在 attention 上做了什么？

   <details markdown="1"><summary>答案</summary>
   `deterministic_mode` 解决同样输入跑两次结果不同：它要求关掉交叉熵融合，默认把 `NCCL_ALGO` 设成 `Ring`，打开 `torch.use_deterministic_algorithms(True)`；attention 上把 `NVTE_ALLOW_NONDETERMINISTIC_ALGO` 设成 0，让 TE 只选确定性的实现，FlashAttention 可以照用；不确定性主要来自反向。`VLLM_BATCH_INVARIANT` 解决同一个请求在不同 batch 里结果不同：FlashAttention 后端把 split-KV 的段数 `max_num_splits` 固定为 1，Hopper 上还通过 cuBLAS 的 workspace 配置关掉 split-K。
   </details>

7. decode 一步来了 65 个请求，vLLM v0.35.0 用 CUDA Graph 时，RMSNorm 实际处理多少行？如果这个 RMSNorm 是 `fused_add_rms_norm`，每个线程块多少线程？多出来的行会不会出错？

   <details markdown="1"><summary>答案</summary>
   65 不是捕获大小，向上补齐到 72，所以处理 72 行；`fused_add_rms_norm` 的 grid 是 72 个线程块，token 数小于 256，线程块是 min(4096, 1024) = 1024 个线程（一行 4096 个 bf16 按 8 个一组读，只有 512 组，后 512 个线程没有活）。补齐的 7 行算的是缓冲区里的旧数据，RMSNorm 一行一行独立，不影响真实行，结果也没人读；会写持久状态的 KV 写入靠 `slot_mapping = −1` 跳过这 7 行。
   </details>

8. torchtitan 用 Llama 3 8B、micro-batch 1、序列长 8192 训练，一步里 RMSNorm 一共启动多少个 kernel、为反向保存多少字节（只算 RMSNorm 自己，不算残差相加）？

   <details markdown="1"><summary>答案</summary>
   一步 65 次调用（32 层各 2 次加最后一次）。前向每次 1 个 kernel，共 65 个；反向每次 2 个（`dx` 一个、沿 8192 行求和的 `dweight` 一个），共 130 个。每次保存 `input` 8192 × 4096 × 2 B = 64 MiB 和 `rstd` 8192 × 4 B = 32 KiB，65 次约 4.06 GiB。
   </details>

9. prefill 的 M 和训练一样是 8192。它的 RMSNorm 签名、为反向保存的字节数、`gate_up` 的瓶颈，各和训练相同还是和 decode 相同？

   <details markdown="1"><summary>答案</summary>
   签名和 decode 相同（不开编译时都是 `fused_add_rms_norm`，原地改写、返回 `()`），保存也和 decode 相同，都是 0：这两样由要不要反向决定。瓶颈和训练相同，算术强度都是 2493，算力受限：这一样由 M 多大决定。
   </details>

[^q0]: 契约是一套，kernel 大多是两套。共享的有：同一套 schema 与数学语义（PyTorch v2.14.0 的 `native_functions.yaml` 2585 条定义，训练多用 209 条名字带 `backward` 的定义和 `derivatives.yaml` 的 688 条求导规则），用 PyTorch 原语写的参考实现，编译器的前端与代码生成，cuBLAS 的 GEMM，FlashAttention 一族，NCCL。分叉大多来自两个根源：要不要反向，决定契约形式、保存什么、融合边界和验收；M 多大、变不变，决定瓶颈在算力还是带宽、CUDA Graph 录一张还是一组。推不出的有 KV cache、采样和库来源。详见[第五章](#五逐项对照每一处分叉由哪个根源推出)、[第六章](#六共享的部分)和[第八章](#八契约统一实现分离)。

[^q1]: 前向的数相同。训练多留：SwiGLU 的输入（8192 个 token 时一层 448 MiB，存 FP8 时 224 MiB），RMSNorm 的 `input` 64 MiB 和 `rstd` 32 KiB。训练多算：每个前向配一个反向，每个线性层多两次 GEMM（dgrad 沿中间维度求和，wgrad 沿 8192 个 token 求和）。签名因此不同：训练返回新张量，并为反向多返回 `rstd`，不能改写反向还要读的输入；推理没有反向，`fused_add_rms_norm` 原地改写 `input` 与 `residual`、返回 `()`，`silu_and_mul` 写进调用者分配的 `result`。详见[第二章](#二根源一要不要反向)。

[^q2]: 算术强度 = 1 / (1/M + 1/K + 1/N)。`gate_up`（K = 4096，N = 28672）在 M = 8192 时是 2493，高于 H100 的拐点 295，缺算力（计算 1.95 ms、读写 0.23 ms）；M = 64 时是 62.9，缺带宽（读写 71.4 µs、计算 15.2 µs）。训练的 dgrad、wgrad 用同样三个维度，也都是 2493。详见[第三章](#三根源二m-多大)。

[^q3]: CUDA Graph 录下的形状不能变。训练的 M 由配置固定在 8192，torchtitan 前两步照常执行，第 3 步把一次更新的前向加反向录成一张，之后每步重放，形状变了就抛 `ValueError`。推理的 M 每步不同，vLLM 启动时按 51 个 token 数各录一张，每步向上补齐：65 个请求用 72 行那张，补齐的 7 行不能有副作用；超过 512 行不用图。详见[第四章](#四根源二m-变不变两边怎样录-cuda-graph)。

[^q4]: 分叉有十三项。由「要不要反向」推出的：契约形式、为反向保存、GEMM 次数、融合边界、数值验收、权重格式（要更新还是只读）、训练侧跨迭代的状态。由「M 多大、变不变」推出的：瓶颈、CUDA Graph，以及契约形式里的预分配、低比特权重。难复现的原因两样都沾：训练在反向的累加，推理在随 M 变化的求和分组。推不出的：KV cache 跨步保留与分页、采样，它们来自逐个 token 生成；库来源，是各家的分层选择。详见[第五章](#五逐项对照每一处分叉由哪个根源推出)。

[^q5]: 四样：算子定义（同一个 ATen 注册，`_flash_attention_forward` 的 schema 里同时有训练用的 `dropout_p` 和推理用的 `block_table`、`num_splits`）；PyTorch 原语与编译器（`F.linear`、Inductor、FlexAttention，只有前向 / 反向的切分在训练侧才有）；大形状的前向 kernel（cuBLAS 的 GEMM；FlashAttention 一族，训练用上游包的前向和反向，vLLM 用自己分支的前向）；通信库 NCCL（训练经 `torch.distributed`，vLLM 经 pynccl 加载同一个 `libnccl.so.2`）。详见[第六章](#六共享的部分)。

[^q6]: 契约合成一套，kernel 按负载分组。契约、参考实现、容忍度与测试共用，两边的新实现都和同一个参考比；kernel 分成训练组（带反向的融合、保存格式、优化器）和推理组（预分配输出、分页 KV、低比特、采样），只有 GEMM、集合通信、attention 算法这类与负载无关的下层算子共用。契约也分两套，训推不一致就没有基准可比；kernel 只留一套，两边的瓶颈相反，都不最优。代价是两组 kernel 的数值差（如 RMSNorm 舍入一次还是两次），要靠容忍度与一致性模式管理。详见[第八章](#八契约统一实现分离)。
