---
layout: post
series: operator-engineering
title: "算子工程（05）：训练算子与推理算子的对比"
subtitle: "Training vs Inference Operators: One Contract, Separate Implementations, and Shape as the Root of the Split"
tags: [Operator, Kernel, PyTorch, vLLM, Megatron-LM, torchtitan, Roofline, AI-Infra]
catalog: true
---

[《推理侧算子》](/inference-side-operators.html)和[《训练侧算子》](/training-side-operators.html)各自列出了一步推理、一步训练用到的算子和它们多出来的契约。这一篇把两边放在一起对照，回答这个系列开头就提出的问题：训练和推理的算子是不是分开的。

例子沿用前两篇：Llama 3 8B 的一层，一块 H100 SXM（[bf16](# "tip: bfloat16，16 位浮点：8 位指数、7 位尾数，指数范围与 fp32 相同。") 稠密算力 989 TFLOPS，[HBM](# "tip: High Bandwidth Memory，高带宽显存。H100 SXM 的 HBM3 带宽为 3.35 TB/s。") 带宽 3.35 TB/s）。

- 训练：torchtitan v0.3.0 与 Megatron-LM core_v0.18.0 加 [TE](# "tip: Transformer Engine，NVIDIA 的 Transformer 训练算子库：融合的归一化与线性层、attention、FP8 训练配方。") v2.18，micro-batch 1、序列长 8192，一层一次处理 8192 个 token；
- 推理：vLLM v0.28.0，一步 [decode](# "tip: 生成阶段：每个请求每步只算 1 个新 token。") 64 个请求、每个请求 1 个新 token；一步 [prefill](# "tip: 预填充阶段：把整个 prompt 一次算完，并写入 KV cache。") 合计 8192 个 token。

主线是 [FFN](# "tip: feed-forward network，前馈网络：每层 attention 之后的那段 MLP。") 里的 [SwiGLU](# "tip: Swish-Gated Linear Unit：silu(gate) 逐元素乘 up，Llama 一族 FFN 的激活。")。Megatron-LM 和 vLLM 都把 gate、up 两个投影合成一个 GEMM，输出的前一半是 gate、后一半是 up，再算 `silu(前一半) × 后一半`。数学上是同一个函数，但两边的算子签名、输出由谁分配、为反向留下什么全都不同。本文的核心问题是：

> **训练和推理的算子是不是分开的？在哪几处共享、在哪几处分叉，为什么？[^q0]**

> **契约统一、实现分离。两边共享数学语义、schema、PyTorch 原语和大形状的前向 kernel；分叉的根源是形状：训练一层的 GEMM 行数固定在 8192，decode 只有几十行，一个在算力屋顶上，一个在带宽屋顶下。反向与状态、精度格式、访存、[CUDA Graph](# "tip: CUDA 的一种执行方式：把一串 kernel 启动连同参数和显存地址录成一张图，之后一次提交整张图重放，省掉逐个启动的 CPU 开销。")、确定性要求的分叉，都从「要不要反向」和「M 多大、变不变」这两件事里来。**

## 一、总览

本文按**从现象到根源、再到逐项归纳**来组织：第二章先看同一个 SwiGLU 和 [RMSNorm](# "tip: Root Mean Square Layer Normalization，均方根归一化：x / sqrt(mean(x²) + eps) × weight。Llama 一族每层用两次。") 在两边的写法，看到差别；第三章找差别的根源，用同一个 GEMM 在两种 M 下手算算术强度；第四、五章分别列出形状不改变的东西（共享）和形状牵出的东西（分叉），每一项给源码证据；第六章把两篇的来源表逐行对齐；第七章收成组织上的结论。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从同一个算子的两种写法到「契约统一、实现分离」
flowchart TB
    C2["<b>同一个 SwiGLU 的两种写法（第二章）</b><br/>• 数学语义相同<br/>• 输出由谁分配、为反向保存什么不同<br/>• RMSNorm 也一样"]
    C3["<b>分叉的根源：GEMM 的形状（第三章）</b><br/>• 训练 M = 8192，decode M = 64<br/>• 训练的三次 GEMM 都在拐点之上"]
    subgraph GI["逐项归纳（第四到六章）"]
        direction TB
        C4["<b>共享的部分（第四章）</b><br/>• schema 与数学语义<br/>• PyTorch 原语与编译器<br/>• 大形状前向 kernel、NCCL"]
        C5["<b>分叉的部分（第五章）</b><br/>• 反向与状态、精度格式、访存<br/>• CUDA Graph、确定性、融合与验收"]
        C6["<b>逐算子对照（第六章）</b><br/>• 两张来源表逐行对齐<br/>• 同一个 kernel、同一个库、不同的库"]
        C4 -- "落到每个算子" --> C6
        C5 -- "落到每个算子" --> C6
    end
    C7["<b>契约统一、实现分离（第七章）</b><br/>• 共享的边界画在契约层<br/>• 训推不一致从实现分离里来"]
    C2 -- "两边写法不同，根源在哪" --> C3
    C3 -- "形状不改变的东西" --> C4
    C3 -- "形状牵出的东西" --> C5
    C6 -- "归纳成组织原则" --> C7
    classDef obs fill:#f5f5f5,stroke:#616161
    classDef root fill:#e3f2fd,stroke:#1565c0
    classDef item fill:#fff8e1,stroke:#f9a825
    classDef concl fill:#e8f5e9,stroke:#2e7d32
    class C2 obs
    class C3 root
    class C4,C5,C6 item
    class C7 concl
```

**说明**：

- **现象：同一个 SwiGLU 的两种写法**：同一个 SwiGLU、同一个 RMSNorm，在 Megatron-LM、torchtitan 与 vLLM 里的签名、输出、保存（[第二章](#二同一个-swiglu-的两种写法)）。
- **根源：GEMM 的形状**：同一个 GEMM 在训练与 decode 里的算术强度相差 40 倍（[第三章](#三分叉的根源gemm-的形状)）。
- **逐项 ① 共享的部分**：形状不改变的东西：schema 与数学语义、PyTorch 原语与编译器、大形状前向 kernel、通信库（[第四章](#四共享的部分)）。
- **逐项 ② 分叉的部分**：形状牵出的东西：反向与状态、精度格式、访存、CUDA Graph、确定性、融合与验收（[第五章](#五分叉的部分逐项对照)）。
- **逐项 ③ 逐算子对照**：把两篇的来源表逐行对齐，分成同一个 kernel、同一个库、不同的库（[第六章](#六同一个算子在两边的实现)）。
- **结论：契约统一、实现分离**：契约、参考实现和测试共用一套，kernel 按负载分开，训推不一致的问题因此出现（[第七章](#七契约统一实现分离)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 同一个 SwiGLU 的两种写法 | 数学语义相同<br/>输入、输出与保存<br/>RMSNorm 的两种写法 |
| 三 | 分叉的根源：GEMM 的形状 | M 在两边各是什么<br/>同一个 GEMM 的算术强度<br/>训练多出的两次反向 GEMM<br/>attention 的算术强度<br/>瓶颈决定优化方向 |
| 四 | 共享的部分 | schema 与数学语义<br/>PyTorch 原语与编译器<br/>大形状的前向 kernel<br/>通信库 |
| 五 | 分叉的部分 | 对照总表<br/>反向与状态<br/>精度与格式<br/>访存<br/>CUDA Graph<br/>确定性<br/>融合与验收 |
| 六 | 同一个算子在两边的实现 | 两张来源表逐行对齐 |
| 七 | 契约统一、实现分离 | 共享的边界<br/>训推不一致从哪里来 |
| 八 | 本文小结 |  |
| 九 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、同一个 SwiGLU 的两种写法

> **同一个 SwiGLU，在 Megatron-LM 和 vLLM 里，算子签名、输出由谁分配、为反向保存什么，各是什么样？[^q1]**

### 1. 数学语义相同

两边的参考写法都只有两三行 PyTorch：

```python title="megatron/core/fusions/fused_bias_swiglu.py：swiglu（core_v0.18.0）"
@jit_fuser
def swiglu(y):
    y_1, y_2 = torch.chunk(y, 2, -1)
    return F.silu(y_1) * y_2
```

```python title="vllm/model_executor/layers/activation.py：SiluAndMul.forward_native（v0.28.0）"
@staticmethod
def forward_native(x: torch.Tensor) -> torch.Tensor:
    """PyTorch-native implementation equivalent to forward()."""
    d = x.shape[-1] // 2
    return F.silu(x[..., :d]) * x[..., d:]
```

**说明**：

- 输入都是一个 `[T, 2 × 14336]` 的张量，前一半进 `silu`，后一半做乘数，输出 `[T, 14336]`。gate、up 两个投影在 Megatron-LM 里合成 `linear_fc1`，在 vLLM 里合成 `gate_up_proj`，两边的输出都是前一半 gate、后一半 up；
- 两边都用 PyTorch 原语写出「这个算子算什么」：Megatron 的 `jit_fuser` 在 PyTorch 2.2 及以上就是 `torch.compile`，vLLM 默认开编译时 `CustomOp` 关闭、直接走 `forward_native` 交给 [Inductor](# "tip: torch.compile 的默认后端，把计算图里的逐元素、规约等算子融合并生成 Triton kernel。")。**同一段原语组合，既是语义定义，又是一条可执行的实现**。

差别不在这几行，而在这几行外面包着什么。Megatron-LM 用 `SwiGLUFunction` 把 `swiglu` 包成一个 `torch.autograd.Function`（源码与反向公式见[《训练侧算子》](/training-side-operators.html)）；vLLM 不开编译时调用自己的 CUDA kernel，schema 是：

```cpp title="csrc/libtorch_stable/torch_bindings.cpp：silu_and_mul 的 schema（v0.28.0）"
ops.def("silu_and_mul(Tensor! result, Tensor input) -> ()");
```

### 2. 输入、输出与保存

把一层的形状代进去，训练取 Megatron-LM 的 `SwiGLUFunction`（8192 个 token），推理取 vLLM 不开编译（`--enforce-eager`）时的 `silu_and_mul`（decode 一步 64 个 token）：

![同一个 SwiGLU 在训练与推理两侧的输入、输出与保存](/img/in-post/training-vs-inference-operators-swiglu.svg)

**说明**：

- **输出由谁分配**：训练侧的 `swiglu` 在函数里新建输出张量并返回；推理侧由 `SiluAndMul.forward_cuda` 先 `torch.empty` 出 `result`，再交给 kernel 写，schema 里的 `Tensor!` 和 `-> ()` 就是这个意思；
- **为反向保存什么**：训练侧把输入 `y` 存进反向节点 `ctx`，一层 448 MiB，打开 `fp8_input_store` 时存 FP8 副本 224 MiB，一直留到这一层的反向；推理侧什么都不存。vLLM 的 `Worker.execute_model` 带着 `@torch.inference_mode()` 装饰器，在这个模式下 PyTorch 不建 autograd 节点，输入 `x` 用完就可以释放；
- **数据量差两个数量级**：训练一层的输入 448 MiB，decode 一步只有 3.5 MiB。这个差来自 M：8192 对 64，第三章细讲。

两边都对 SwiGLU 用了 FP8，但用在不同的地方、为了不同的事：

| 对比项 | 训练：`fp8_input_store` | 推理：`silu_and_mul_quant` |
|---|---|---|
| 转成 FP8 的是什么 | SwiGLU 的**输入**，为反向保存的那份副本 | SwiGLU 的**输出**，下一个 GEMM 的输入 |
| 有没有 scale | 没有，`input.to(torch.float8_e4m3fn)` 直接转 | 有，静态的张量级 scale（`kFp8StaticTensorSym`） |
| 为了什么 | 一层少存 224 MiB | 下一个 FP8 GEMM 直接读 FP8 输入，少一次量化 kernel |
| 谁触发 | `TransformerConfig.activation_func_fp8_input_store` | 开编译时的 `ActivationQuantFusionPass`，把 `silu_and_mul` 与后面的量化融成一个算子 |

Table: SwiGLU 在两边使用 FP8 的方式

**同一个数学函数，训练侧围绕「为反向留什么」设计，推理侧围绕「输出写到哪、下一个算子怎么读」设计**。

### 3. RMSNorm 的两种写法

RMSNorm 也是一样。训练取 torchtitan 的 `nn.RMSNorm`（CUDA 上落到 ATen 的 `_fused_rms_norm`），推理取 vLLM 不开编译时第二次起带残差的 `fused_add_rms_norm`：

```yaml title="aten/src/ATen/native/native_functions.yaml：_fused_rms_norm 的 schema（PyTorch v2.14.0）"
- func: _fused_rms_norm(Tensor input, int[] normalized_shape,
    Tensor? weight, float? eps) -> (Tensor, Tensor)
```

源文件里这条 schema 是一行，这里在参数之间折了行。

```cpp title="csrc/libtorch_stable/torch_bindings.cpp：fused_add_rms_norm 的 schema（vLLM v0.28.0）"
ops.def(
    "fused_add_rms_norm(Tensor! input, Tensor! residual, Tensor? weight, "
    "float epsilon) -> ()");
```

![同一个 RMSNorm 在训练与推理两侧的输入、输出与保存](/img/in-post/training-vs-inference-operators-rmsnorm.svg)

**说明**：

- 左栏：`_fused_rms_norm` 返回两个新张量，第二个是 float32 的 `rstd`（每行均方根的倒数）。这个输出只为反向而存在：生成的反向节点 `FusedRmsNormBackward0` 把 `input`、`weight`、`rstd` 存下，反向时不必对 8192 行重新求和；
- 右栏：`fused_add_rms_norm` 没有返回值，两个参数都标 `Tensor!`。kernel 先把 `input + residual` 写回 `residual`，再把归一化结果写回 `input`。`rstd` 只是 kernel 里一个共享内存变量 `s_variance`，不写回显存；
- 推理侧多做的是「加残差」：两步融成一个 kernel，两个缓冲区原地复用，不产生新张量。训练侧不能这样原地改写 `input`，因为反向还要读它。

两个算子的契约（算什么）相同，签名却是两种风格：ATen 是**函数式**的，返回新张量，输出列表为反向设计；vLLM 的 C++ 算子是**过程式**的，输出预分配、可以原地改写输入，签名为 CUDA Graph 和显存复用设计。这两种风格背后的理由，第五章逐项给出。

## 三、分叉的根源：GEMM 的形状

> **同一个 `gate_up` GEMM，训练 M = 8192 与 decode M = 64 时算术强度各是多少？训练多出的两次反向 GEMM 又是多少？[^q2]**

### 1. M 在训练与推理里各是什么

线性层 `y = x Wᵀ` 是一次 [GEMM](# "tip: General Matrix Multiply，通用矩阵乘。")：`x` 是 `[M, K]`，`W` 是 `[N, K]`。K、N 由模型决定，M 是这一次调用的行数，也就是 token 数：

| 场景 | M 是什么 | 例子里的 M | 每步变不变 |
|---|---|---:|---|
| 训练 | micro-batch 大小 × 序列长 | 8192 | 不变，由配置固定 |
| prefill | 这一步全部 prompt 的 token 数 | 8192 | 随调度结果变 |
| decode | 这一步的请求数 | 64 | 随调度结果变 |

Table: 三种场景下 GEMM 的行数 M

### 2. 同一个 GEMM 的算术强度

算术强度 = FLOP ÷ 显存读写字节数。按每个矩阵读写一遍算（bf16 每个元素 2 字节），[《推理侧算子》](/inference-side-operators.html)用一个 2 × 4 × 3 的小矩阵乘推过：

$$\text{算术强度} = \frac{2MKN}{2\,(MK + KN + MN)} = \frac{1}{\dfrac{1}{M} + \dfrac{1}{K} + \dfrac{1}{N}}$$

H100 的拐点是 989 TFLOPS ÷ 3.35 TB/s = 295 FLOP/B：算术强度高于 295，速度由算力决定；低于 295，由显存带宽决定。

取 Megatron-LM 的 `linear_fc1`（等于 vLLM 的 `gate_up_proj`），K = 4096，N = 28672：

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

**说明**：

1. 训练时三个矩阵都大，算术强度 = 1 / (1/8192 + 1/4096 + 1/28672) = 2493，是拐点的 8.5 倍，算一遍要 1.95 ms，读写只要 0.23 ms；
2. decode 时 `x` 和 `y` 只有几 MiB，224 MiB 的权重占了字节数的 98%。算术强度 = 1 / (1/64 + 1/4096 + 1/28672) = 62.9，接近 M 本身，只有拐点的五分之一；读写一遍要 71.4 µs，计算只要 15.2 µs；
3. 训练时算术强度并不接近 M：M = 8192 已经大于 K = 4096，三个倒数里最大的是 1/K。「算术强度约等于 M」只在 M 远小于 K、N 时成立；
4. torchtitan 的 gate、up 是两个 `nn.Linear`（N = 14336），M = 8192 时算术强度是 2294，同样在拐点之上。[《推理侧算子》](/inference-side-operators.html)里 prefill 的 2294 与 decode 的 63 是 `down_proj`（K = 14336，N = 4096）的值，公式对 K、N 对称，所以和 N = 14336 的投影相同。

**同一个 GEMM，训练是拐点的 8.5 倍，decode 只有拐点的五分之一，两者相差 40 倍**。训练与 prefill 的 M 同样是 8192，算术强度也相同。

### 3. 训练多出的两次反向 GEMM

训练的每个线性层在反向里还要算两次 GEMM。PyTorch 的求导规则写得很直接：

```yaml title="tools/autograd/derivatives.yaml：mm 的求导规则（PyTorch v2.14.0）"
- name: mm(Tensor self, Tensor mat2) -> Tensor
  self: mm_mat1_backward(grad, mat2, self.sym_sizes(), self.sym_strides(), self.layout(), 1)
  mat2: mm_mat2_backward(grad, self, mat2.sym_sizes(), mat2.sym_strides(), mat2.layout(), 1)
```

`mm_mat1_backward` 算对输入的梯度（dgrad），`mm_mat2_backward` 算对权重的梯度（wgrad），各是一次矩阵乘。代进 `linear_fc1` 的形状：

| GEMM | 算式 | 输出形状 | 三个维度 | FLOP | 算术强度 |
|---|---|---|---|---:|---:|
| 前向（fprop） | `y = x Wᵀ` | [8192, 28672] | 8192、4096、28672 | 1.92 × 10¹² | 2493 |
| 对输入（dgrad） | `dx = dy W` | [8192, 4096] | 8192、28672、4096 | 1.92 × 10¹² | 2493 |
| 对权重（wgrad） | `dW = dyᵀ x` | [28672, 4096] | 28672、8192、4096 | 1.92 × 10¹² | 2493 |

Table: linear_fc1 在一步训练里的三次 GEMM（8192 个 token，bf16，按每个矩阵读写一遍计）

**说明**：

1. 三次 GEMM 用的是同样三个维度，只是哪个维度被求和（K）换了：dgrad 沿 28672 求和，wgrad 沿 8192 个 token 求和。算术强度的公式对三个维度对称，所以三次都是 2493；
2. wgrad 的「M」是 28672、「K」是 8192：**训练的 token 数在反向里成了求和维度**，这次 GEMM 只有在训练里才有；
3. 一层四个投影的前向是 2 × 8192 × 2.18 × 10⁸ = 3.57 × 10¹² FLOP，加上反向共 1.07 × 10¹³ FLOP，按 989 TFLOPS 至少 10.8 ms。decode 一层的投影是 2.79 × 10¹⁰ FLOP（28 µs），却要读 416 MiB 权重（130 µs）。

### 4. attention 的算术强度

attention 也一样。训练时一层的 causal attention 前向是 $$2 \times 8192^2 \times 128 \times 32 = 5.50 \times 10^{11}$$ FLOP（两次矩阵乘各 $$2T^2d$$，causal 去掉一半，32 个 query head），至少读写 Q、O 各 64 MiB、K、V 各 16 MiB，共 160 MiB，按这个最少读写量算，算术强度约 3277（kernel 分块时重读 K、V，实际只会更低）。decode 时每个请求读自己的 [KV](# "tip: attention 的 key 与 value。推理时把历史 token 的 K、V 缓存起来（KV cache），每步只为新 token 计算。")，[《推理侧算子》](/inference-side-operators.html)算过：算术强度 = 4 FLOP/B，与 batch 大小无关。

| 算子 | 训练（8192 个 token） | decode（64 个请求） |
|---|---:|---:|
| `gate_up` GEMM | 2493 | 62.9 |
| `down_proj` GEMM | 2294 | 62.7 |
| attention 前向 | 约 3277 | 4 |

Table: 两类负载下主要算子的算术强度（FLOP/B，H100 拐点 295）

### 5. 瓶颈决定优化方向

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

- 训练的 GEMM 在算力屋顶上，提速只能提高算力：H100 的 FP8 [Tensor Core](# "tip: GPU 上专做小块矩阵乘加的硬件单元，GEMM 与 attention 的算力主要来自它。") 稠密峰值是 bf16 的两倍，这是 TE 做 FP8 训练的出发点；训练算子的另一个瓶颈是显存，第二章的「保存什么」就是为此；
- decode 的 GEMM 在带宽屋顶下，提速要少读字节：4 bit 权重把一步读权重的下限从 4.48 ms 降到约 1.12 ms（[《推理侧算子》](/inference-side-operators.html)）。权重读一遍、batch 从 64 涨到 128，算术强度从 62.9 涨到 123.6，单步时间几乎不变；
- 每个请求只有一行 Q 时，attention kernel 沿 Q 方向切不出足够的线程块，于是沿 KV 方向切成几段并行，再合并各段结果，叫 split-KV。vLLM 的 FlashAttention 后端把切几段（`num_splits`）交给 [FA3](# "tip: FlashAttention 第 3 版，针对 Hopper 写的版本。") 的启发式，整图捕获时上限 32 段。训练时 Q 长 8192，不需要这么做。

## 四、共享的部分

> **训练和推理共享哪几样东西？[^q3]**

### 1. 契约：同一套 schema 与数学语义

PyTorch v2.14.0 的 `native_functions.yaml` 有 2585 条算子定义，其中名字带 `backward` 的有 209 条；`derivatives.yaml` 有 688 条求导规则。推理用到的是前向那部分，训练在同一份 schema 上再加反向算子和求导规则。**推理侧没有另一套「推理版」的 ATen 算子**：vLLM 调用的 `F.linear`，开编译时 `forward_native` 里的 `F.silu`、`mul`，和训练调用的是同一个注册。

同一条 schema 同时为两类负载写，最直接的例子是 PyTorch 自己的 FlashAttention 前向：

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
- `torch.nn.attention.varlen.varlen_attn` 包的就是这个算子：torchtitan 的 `varlen` attention 后端调用它训练，它也接受 `block_table` 做推理。

推理引擎自己定义的算子，参考语义同样用 PyTorch 原语写：vLLM IR 的 `rms_norm` 参考实现是转 float32、`pow`、`mean`、`rsqrt`、乘 weight 这几个原语（[《一个算子的构成》](/anatomy-of-an-operator.html)），vLLM 的 `SiluAndMul.forward_native` 和 Megatron 的 `swiglu` 是同样两个原语。**两边的「算什么」最终都落在同一套 PyTorch 原语上**。

### 2. PyTorch 原语与编译器

| 共享的东西 | 训练侧怎样用 | 推理侧怎样用 |
|---|---|---|
| `F.linear` → cuBLAS | torchtitan 的 `nn.Linear` | vLLM 在 CUDA 上对未量化线性层一律调用 `F.linear` |
| Inductor 生成 Triton kernel | torchtitan 开编译时；Megatron 的 `jit_fuser` 编译 SwiGLU 的前向与反向 | vLLM 默认开编译，归一化、激活、[RoPE](# "tip: Rotary Position Embedding，旋转位置编码。") 由 Inductor 融合 |
| [FlexAttention](# "tip: PyTorch 的 attention 原语：用户写 score_mod、mask_mod 两个小函数，torch.compile 生成对应的 Triton kernel。") | torchtitan 的默认 attention | vLLM 的 attention 候选表里的第四项（`FLEX_ATTENTION`） |
| `torch.autograd` 与 `inference_mode` | 建图、保存、反向 | 整步在 `inference_mode` 下运行，不建图 |

Table: 两边共用的 PyTorch 原语与编译器

### 3. 大形状的前向 kernel

prefill 与训练前向的 M 都是 8192，GEMM 与 attention 的形状相同，用的 kernel 也来自同一处或同一个家族：

- **GEMM**：两边都由 [cuBLAS](# "tip: NVIDIA 的稠密线性代数库；cuBLASLt 是它面向矩阵乘的轻量接口，支持更多数据类型与融合的后处理。") / cuBLASLt 按形状挑 kernel。torchtitan 与 vLLM 调的是同一个 `F.linear`；TE 直接调 cuBLASLt；
- **attention**：两边都是 [FlashAttention](# "tip: 一种分块计算 attention 的 kernel：把 Q、K、V 按块读进片上存储，在块内做 online softmax，不把 T × T 的分数矩阵写回显存。") 这一族算法，交付方式不同。TE 的 `TEDotProductAttention` 导入上游的 `flash_attn`（FA2）、`flash_attn_interface`（FA3）包，前向、反向都用；vLLM 从自己维护的 `vllm-project/flash-attention` 分支构建 `vllm.vllm_flash_attn`，它的 `flash_attn_interface.py` 只调用 `varlen_fwd`、`fwd` 这类前向入口，没有反向；PyTorch 自己也带一份，就是上一节的 `_flash_attention_forward`。

**同一族 kernel，训练要前向和反向，推理只要前向**；推理的分支省掉反向，换来按自己的 KV 布局与发版节奏改动的自由（为什么维护分支，见[《算子在库之间的流动》](/operators-flowing-between-libraries.html)）。

### 4. 通信库

两边的集合通信最终都是 [NCCL](# "tip: NVIDIA Collective Communications Library，NVIDIA 的集合通信库。")，进入方式不同：

| | 训练 | 推理（vLLM） |
|---|---|---|
| 大消息 | [FSDP2](# "tip: PyTorch 的 Fully Sharded Data Parallel 第二版：参数、梯度、优化器状态按数据并行的卡分片。") / 分布式优化器经 `torch.distributed` 的 NCCL 进程组 | pynccl：vLLM 用 ctypes 直接加载 `libnccl.so.2` 调用 |
| 小消息 | 同上 | vLLM 自己的 custom all-reduce（小于 8 MiB），或 PyTorch 对称内存 |
| 开编译 | 不变 | 张量并行时 FlashInfer 的 all-reduce + RMSNorm 融合 kernel |

Table: 两边进入 NCCL 的方式

`find_nccl_library` 在 CUDA 上返回的就是 `libnccl.so.2`，与 PyTorch 已经加载的 NCCL 是同一个库。推理多出来的几种实现都是为 decode 的小消息准备的（[《推理侧算子》](/inference-side-operators.html)），训练的消息按层、按桶聚合，本来就大。

## 五、分叉的部分：逐项对照

> **训练和推理的算子在哪几处分叉，每一处的根源是什么？[^q4]**

### 1. 对照总表

| 对比项 | 训练（torchtitan / Megatron-LM + TE） | 推理（vLLM v0.28.0） | 根源 |
|---|---|---|---|
| 契约的形式 | ATen 算子返回新张量，输出列表为反向设计（`_fused_rms_norm` 多返回 `rstd`） | 自定义算子预分配输出（`Tensor! result`、`-> ()`），可原地改写输入 | 有没有反向；CUDA Graph 要地址固定 |
| 反向与状态 | 每个前向配一个反向<br/>一步之内保存激活<br/>跨迭代的优化器状态与 FP8 scale | 没有反向<br/>KV cache 跨步保留，请求结束释放 | 训练要更新参数；推理要生成下一个 token |
| 保存什么 | SwiGLU 一层 448 MiB<br/>RMSNorm 的 `input`、`rstd`<br/>attention 的 `output`、LSE | 什么都不存；LSE 只在级联 attention、上下文并行合并分段时临时用 | 有没有反向 |
| 精度与格式 | bf16 计算<br/>float32 的主参数、优化器状态<br/>FP8 带跨迭代的 delayed scaling 状态 | bf16 或低比特权重，按选中的 kernel 重排<br/>FP8 scale 离线定好或每步现算，不跨步 | 训练要累加小的梯度更新；推理权重只读 |
| 访存 | 张量连续，形状固定；可选 varlen 把文档首尾相接 | 请求首尾相接，KV 分页（`block_table`、`slot_mapping`） | 推理请求长度各异，KV 逐步增长 |
| 形状与屋顶模型 | M = 8192 固定，三次 GEMM 都算力受限 | prefill 算力受限，decode M = 请求数、带宽受限 | M 的来源不同 |
| CUDA Graph | torchtitan 默认把一个 micro-batch 的前向 + 反向录成一张图，形状不许变；Megatron 默认不用 | 按 51 个 token 数各录一张，补齐、整图或分段 | M 变不变 |
| 确定性 | 同样输入跑两次结果相同（`deterministic_mode`），难点在反向 | 同一个请求在不同 batch 里结果相同（批不变），难点在 split-K、split-KV | 训练要复现与调试；服务要请求之间互不影响 |
| 融合 | 融合要连反向一起写，并决定保存什么 | 与前后的算子、量化、通信融合，不管反向 | 有没有反向 |
| 验收 | 前向容忍度、梯度检查、收敛曲线 | 前向容忍度；采样按分布 | 有没有反向；采样是随机的 |
| 库来源 | ATen、Inductor、FlexAttention<br/>TE、上游 flash-attn、Apex<br/>NCCL | cuBLAS、Inductor<br/>vLLM 自己的 CUDA / Triton kernel<br/>vLLM 的 FlashAttention 分支、FlashInfer<br/>NCCL | 各自的分层策略 |

Table: 训练算子与推理算子的逐项对照

**说明**：

- 根源一列只有两类：**要不要反向**（契约形式、保存什么、融合、验收），以及 **M 多大、变不变**（屋顶模型、访存、CUDA Graph、精度格式的取舍）。确定性两样都沾：训练的不确定性主要来自反向，推理的来自随 M 变化的规约方式；
- 下面几节只补前两篇没有讲过的证据，前两篇讲过的给出链接。

### 2. 反向与状态：活在不同的时间尺度上

两边都有状态，但活多久不同：

| 状态 | 负载 | 谁产出 | 活多久 |
|---|---|---|---|
| 为反向保存的张量（SwiGLU 的输入、RMSNorm 的 `rstd`、attention 的 LSE） | 训练 | 前向 | 本步前向到本步反向 |
| 重计算用的 RNG 状态、第一遍的 FP8 scale | 训练 | 前向 | 本步前向到本步重算 |
| 优化器状态（`exp_avg`、`exp_avg_sq`） | 训练 | 优化器 | 整个训练，随 checkpoint 跨任务 |
| FP8 的 `scale` 与 `amax_history`（[amax](# "tip: absolute maximum，张量所有元素绝对值的最大值。") 的历史） | 训练 | TE 的 delayed scaling | 跨迭代，随 checkpoint 跨任务 |
| KV cache | 推理 | `reshape_and_cache_flash` | 跨步，到请求结束 |
| 采样的 seed 状态 | 推理 | 每个请求 | 到请求结束 |

Table: 两类负载里算子状态的寿命

**说明**：

- 训练的状态以「步」和「迭代」为单位，要么本步反向用完就丢，要么跨迭代、进 checkpoint；推理的状态以「请求」为单位，跨步保留，但从不进 checkpoint；
- 前者要求算子声明保存什么、能被重放（[《训练侧算子》](/training-side-operators.html)），后者要求算子原地写一块由引擎管理的显存（[《推理侧算子》](/inference-side-operators.html)）。

### 3. 精度与格式

| 对象 | torchtitan | Megatron-LM（示例脚本 `train_llama3_8b_h100_fp8.sh`） | vLLM（bf16 服务） |
|---|---|---|---|
| 计算 | bf16（`mixed_precision_param = "bfloat16"`） | bf16，线性层与 attention 走 FP8（`--fp8-format hybrid`） | bf16 |
| 权重 | FSDP2 分片保存，前向前转 bf16 | bf16 参数，分布式优化器另存 float32 的 `main_param` | bf16 只读；量化模型为选中的 kernel 重排 |
| 梯度规约 | float32（`mixed_precision_reduce`） | bf16（`--grad-reduce-in-bf16`） | 没有 |
| 优化器状态 | float32 | float32 | 没有 |
| FP8 scale | 不用 FP8 | delayed scaling，amax 历史 1024 步 | 权重 scale 离线定好；激活 scale 静态或每步动态计算 |

Table: 两类负载的数据类型与格式

训练要在 float32 里保存主参数和优化器状态，因为每步的更新量相对参数很小，bf16 的 7 位尾数会把它舍掉；推理的权重只读，可以为一个 kernel 重排成任意格式，甚至降到 4 bit。**训练的格式为「能被一点点更新」服务，推理的格式为「读得少」服务**。

### 4. 访存：连续张量与分页 KV

两边都会把变长序列首尾相接：torchtitan 的 `varlen` 后端和 vLLM 的 `flash_attn_varlen_func` 都用 `cu_seqlens` 标出每段的起点。分叉在 KV：训练的 K、V 是本步前向现算的连续张量，用完即弃；推理的 K、V 存在分页缓存里，写入按 `slot_mapping` 找 slot，读取按 `block_table` 找块（[《推理侧算子》](/inference-side-operators.html)的「attention 与分页 KV cache」一章）。分页让请求能按块分配显存、互不挤占，代价是 attention kernel 要接受一张块表，写入 kernel 和读取 kernel 要对布局有同样的理解。

### 5. CUDA Graph：两边都用，固定的东西不同

推理侧捕获 CUDA Graph 是为了省掉 decode 每步三百多次 kernel 启动的 CPU 开销。训练侧也在用：torchtitan v0.3.0 的 `TrainingConfig.disable_cuda_graphs` 默认是 `False`，在 NVIDIA GPU 上把一个 micro-batch 的前向加反向录成一张图：

```python title="torchtitan/config/configs.py：disable_cuda_graphs（v0.3.0）"
disable_cuda_graphs: bool = False
"""
Disable CUDA graph capture and replay for the forward+backward step. CUDA
graphs require fixed-shape inputs and no CPU<->GPU synchronization during
the captured region. Expert parallelism is supported only with HybridEP
when ``non_blocking_capacity_factor`` is set, or with MinimalAsyncEP. Other
EP backends synchronize with the host during dispatch. Pipeline parallelism
is not supported yet. CUDA graphs are independent of
``torch.compile(mode="reduce-overhead")``, which performs its own CUDA graph
capture.
"""
```

```python title="torchtitan/distributed/cudagraph.py：CUDAGraphWrapper 的输入检查（v0.3.0，节选）"
for i, expected_metadata in self._tensor_metadata.items():
    arg = args[i]
    ...
    actual_metadata = (arg.shape, arg.dtype, arg.device)
    # !ref shape-check
    if actual_metadata != expected_metadata:
        raise ValueError(
            "CUDA graph tensor inputs must keep the same shape, dtype, "
            f"and device, but input {i} changed from "
            f"{expected_metadata} to {actual_metadata}"
        )
```

节选省略了「输入从张量变成别的类型」的检查和非张量输入的检查。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：torchtitan 与 vLLM 怎样使用 CUDA Graph
flowchart LR
    subgraph TT["torchtitan v0.3.0：一张图"]
        direction TB
        T1["<b>第 1 步：预热</b><br/>• 在旁路 stream 上照常跑前向 + 反向"]
        T2["<b>第 2 步：捕获</b><br/>• 记下输入的形状、类型、设备<br/>• 前向 + 反向录成一张图"]
        T3["<b>之后每一步</b><br/>• 输入拷进捕获时的缓冲区<br/>• 整张图重放<br/>• 形状变了就抛 ValueError"]
        T1 -- "下一步" --> T2
        T2 -- "下一步" --> T3
    end
    subgraph VL["vLLM v0.28.0：51 张图"]
        direction TB
        V1["<b>启动时</b><br/>• 按 1、2、4、8 … 512 共 51 个 token 数各录一张"]
        V2["<b>每一步</b><br/>• token 数向上补齐到最近的捕获大小<br/>• 补齐行的 slot_mapping 写 -1"]
        V3["<b>按 batch 的样子选图</b><br/>• 纯 decode：整图（FULL）<br/>• 含 prefill：分段（PIECEWISE）<br/>• 超过 512：不用图"]
        V1 -- "服务开始" --> V2
        V2 -- "选图" --> V3
    end
    TT ~~~ VL
```

**说明**：

- 两边对算子的要求一样：图里不能做主机同步，输入输出的地址要固定。torchtitan 的文档写明「需要固定形状的输入，捕获区域里不能有 CPU 与 GPU 之间的同步」，不满足的专家并行后端会在配置校验时被拒绝；
- 分叉在形状：训练的 M 由配置固定在 8192，一张图就够，[形状变了直接报错](#shape-check)；推理的 M 每步不同，只能为一组大小各录一张、把实际大小补齐上去，补齐的行还不能产生副作用。torchtitan 自己的 `varlen` 调试配置（`llama3_debugmodel_varlen_attn`）就把 CUDA Graph 关掉了；
- 推理多出的「输出预分配」契约主要是为分段捕获服务的：图外的 attention 必须写进图内算子事先分配的缓冲区（[《推理侧算子》](/inference-side-operators.html)的「推理特有的五类契约」一章）。训练是整张图，没有图内图外之分；
- Megatron-LM 的 `cuda_graph_impl` 默认 `"none"`，可选 `local`、`transformer_engine`、`full_iteration`，示例脚本没有打开。

**CUDA Graph 不是推理独有的约束；推理独有的是「为变化的 M 准备多张图」带来的补齐与分段**。

### 6. 确定性：两种不同的「可复现」

两边都有确定性模式，要解决的问题不同：

```python title="megatron/training/arguments.py：deterministic_mode 的检查（core_v0.18.0）"
if args.deterministic_mode:
    assert not args.use_flash_attn, \
        "Flash attention can not be used in deterministic mode."
    assert not args.cross_entropy_loss_fusion, \
        "Cross Entropy Fusion is currently not deterministic."

    all_reduce_choices = ["Tree", "Ring", "CollnetDirect", "CollnetChain", "^NVLS"]
    assert os.getenv("NCCL_ALGO", -1) != -1 \
        and os.getenv("NCCL_ALGO") in all_reduce_choices, \
        f"NCCL_ALGO must be one of {all_reduce_choices}."

    torch.use_deterministic_algorithms(True)
```

源码里三条 `assert` 各是一行，这里在条件和消息之间折了行。

```python title="vllm/v1/attention/backends/flash_attn.py：FlashAttentionMetadataBuilder.build 里的 split-KV 上限（v0.28.0，节选）"
max_num_splits = 0  # 0 means use FA3's heuristics, not CG compatible
if (
    self.use_full_cuda_graph
    and self.max_cudagraph_size is not None
    and num_actual_tokens <= self.max_cudagraph_size
):
    ...
    max_num_splits = self.max_num_splits

# !ref bi-splits +1
if envs.VLLM_BATCH_INVARIANT:
    max_num_splits = 1
```

节选省略了一段 NOTE 注释：切分越多，中间缓冲区越大，所以只在整图捕获时设上限（默认 `flash_attn_max_num_splits_for_cuda_graph = 32`），其余情况交给 FA3 的启发式。

**说明**：

- 训练要的是**同样的输入跑两次结果相同**，用来复现和调试。不确定性主要在反向：Megatron 的 `VocabParallelEmbedding` 注释写着 `F.embedding` 的反向不确定，确定性模式下改成直接索引；FlashAttention 的 `deterministic` 参数，vLLM 接口里的文档写的是「是否用反向的确定性实现」。打开后 TE 的 attention 还要求 `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`；
- 推理要的是**同一个请求不管和谁一起算，结果都相同**（批不变）。前向本身是确定的，变的是按 M 选择的规约方式：cuBLAS 在 Hopper 上可能按形状选 [split-K](# "tip: 把 GEMM 的求和维度 K 切成几段、分给不同线程块并行计算，再把部分和相加。段数不同，加法顺序就不同。")，FA3 按 batch 选 split-KV 的段数。vLLM 的批不变模式[把段数固定为 1](#bi-splits)，在 Hopper 上用 cuBLAS 的 workspace 配置关掉 split-K；
- 两种模式都要付性能，默认都关着。批不变模式的细节与它在 RL 训练里的用途，见[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)。

### 7. 融合与验收

融合的分叉来自反向。训练侧融合一段前向，要同时回答「反向怎么写、存什么」：TE 的 `LayerNormLinear` 把 RMSNorm 和 GEMM 放进一个模块，前向保存 `inputmat`、归一化输出 `ln_out`（wgrad 要用）和 `rsigma`；Megatron 的 `SwiGLUFunction` 前向与反向各编译成一个 kernel；torchtitan 开编译时由 [AOTAutograd](# "tip: torch.compile 里把前向与反向追踪成一张联合图、再切成两张图的组件，切分时决定保存哪些中间结果。") 的分区器决定存什么、重算什么。推理侧融合只看前向，能和下游的量化、上游的通信融在一起：vLLM 的 `vllm/compilation/passes/fusion/` 下有 RMSNorm + FP8 量化、SwiGLU + FP8 量化、all-reduce + RMSNorm 等 pass（[《算子的实现路线》](/operator-implementation-routes.html)）。

两边都会把归一化的输出直接写成 FP8 交给下一个 GEMM：TE 的 `rmsnorm_fwd` 接受一个 `output_quantizer`，scale 来自 delayed scaling 的历史；vLLM 的 `rms_norm_static_fp8_quant` 用离线定好的静态 scale。**想法相同，scale 从哪来不同**。

验收也随之不同。推理算子只要前向在容忍度之内（vLLM IR 的 `test_impls` 与参考实现自动比对，[《一个算子的构成》](/anatomy-of-an-operator.html)），采样算子按分布验收；训练算子还要验梯度（PyTorch 的 [OpInfo](# "tip: PyTorch 测试框架里对每个算子的描述：样例输入、支持的数据类型、对应的参考实现，测试据此自动生成。") 测试与 [gradcheck](# "tip: 用有限差分数值地求梯度，与 autograd 算出的梯度比对。")），最终要看收敛曲线。`swiglu_back` 写错一个符号，前向测试全过，只有梯度错。

## 六、同一个算子在两边的实现

把[《训练侧算子》](/training-side-operators.html)与[《推理侧算子》](/inference-side-operators.html)的两张来源表逐行对齐，每一行标出关系：同一个 kernel、同一个库里按形状挑的不同 kernel、同一族算法的不同构建，还是不同的库。

| 计算 | torchtitan v0.3.0 | Megatron-LM + TE v2.18 | vLLM v0.28.0（H100，默认开编译） | 关系 |
|---|---|---|---|---|
| RMSNorm | ATen 的 `_fused_rms_norm`，多返回 `rstd` | TE 的 `rmsnorm_fwd`，并进 `LayerNormLinear`，返回 `rsigma` | Inductor 生成的 Triton kernel；不开编译时 `_C.fused_add_rms_norm` | 不同的库，契约相同 |
| 投影 | `nn.Linear` → cuBLAS | TE 的 GEMM → cuBLASLt | `F.linear` → cuBLAS | 同一个库，按 M 挑不同 kernel |
| attention | FlexAttention，`torch.compile` 生成 Triton kernel | `TEDotProductAttention`：上游 flash-attn、cuDNN FusedAttention 或非融合 | vLLM 分支的 FA3 `flash_attn_varlen_func`，带 `block_table` | 同一族算法的不同构建；FlexAttention 两边都有 |
| SwiGLU | ATen 的 `silu`、`mul` | `SwiGLUFunction`，前向、反向各由 `torch.compile` 融合 | Inductor 生成的 Triton kernel；不开编译时 `_C.silu_and_mul` | 不同 kernel，契约相同 |
| KV 写入 | 没有 | 没有 | `reshape_and_cache_flash` | 推理独有 |
| 损失 / 采样 | `F.cross_entropy` | `fused_vocab_parallel_cross_entropy` | FlashInfer 的 top-k / top-p，或 Triton 的 `gumbel_sample` | 各自独有 |
| 优化器 | PyTorch 的 fused AdamW | TE → Apex → PyTorch 回退 | 没有 | 训练独有 |
| 通信 | NCCL（`torch.distributed`） | NCCL（`torch.distributed`） | custom all-reduce、对称内存、pynccl → NCCL；开编译时 FlashInfer 融合 | 同一个 NCCL；推理多出小消息实现 |

Table: 一步训练与一步推理的算子来源逐行对齐

**说明**：

1. **真正共用同一个 kernel 来源的只有投影（cuBLAS）和通信（NCCL）**，两者都是厂商基础库，接口是标准的矩阵乘和集合通信，和负载无关；
2. **attention 共用的是算法和代码血缘**：TE 用上游包，vLLM 用自己的分支，PyTorch 自带一份；FlexAttention 是两边都能用的同一个 PyTorch 原语；
3. **归一化与激活两边各写各的**：契约（数学语义）相同，kernel 来自三个不同的地方。这些逐元素、按行的算子最容易被融合，融合对象又在两边完全不同（训练融反向与保存，推理融量化与通信），所以共用一个 kernel 的收益最小；
4. **各自独有的一组**：推理的 KV 写入、采样，训练的优化器、损失。它们对应各自负载才有的步骤。

## 七、契约统一、实现分离

> **组织上，训练和推理的算子应该合成一套，还是分成两套？[^q5]**

### 1. 共享的边界画在契约层

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：训练与推理共用契约层，kernel 按负载分组
flowchart TB
    K["<b>契约层：共用一套</b><br/>• schema 与数学语义（native_functions.yaml、vLLM IR）<br/>• 用 PyTorch 原语写的参考实现<br/>• 按数据类型的容忍度与测试基础设施"]
    SH["<b>共用的 kernel</b><br/>• cuBLAS 的 GEMM、NCCL<br/>• FlashAttention 一族、FlexAttention"]
    TR["<b>训练组</b><br/>• 带反向的融合算子（SwiGLUFunction、LayerNormLinear）<br/>• 保存格式、重算、FP8 scale 状态<br/>• 融合优化器"]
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

### 2. 训推不一致从实现分离里来

方案三留下的问题就是训推不一致。同一个 RMSNorm，数学上相同，舍入的位置不同：

- PyTorch 的 `_fused_rms_norm` CUDA kernel 在 float32 里算完 `weight × (rstd × x)` 才转回 bf16，舍入一次；
- vLLM IR 的参考实现先把归一化结果转回 weight 的类型，再在 bf16 里乘 weight，舍入两次。

两者都在各自的容忍度之内，但逐位不同。一层差一点，32 层、几千个 token 累积下来，同一份权重在训练框架和推理引擎里算出的 logprob 就会不同。RL 后训练用推理引擎生成、用训练框架计算梯度，这个差直接进了重要性权重（[《RL 后训练基础设施（07）：异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）。这个差什么时候算 bug、怎样用批不变模式和统一的容忍度管住它，是[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)的内容。

**实现分离是两边各自取得性能的前提，代价是数值不再逐位一致；契约统一让这个差有一个共同的基准可以比较**。

## 八、本文小结

1. **契约统一、实现分离**：训练与推理共用 schema 与数学语义（PyTorch 的 2585 条算子定义，训练在其上多 209 条名字带 `backward` 的定义和 688 条求导规则），参考实现都用 PyTorch 原语写；kernel 按负载分组，只有 cuBLAS 的 GEMM、NCCL 这类与负载无关的下层算子真正共用。
2. **同一个算子，签名风格不同**：Megatron 的 `SwiGLUFunction` 返回新张量、把 448 MiB 的输入存到反向；vLLM 的 `silu_and_mul(Tensor! result, Tensor input) -> ()` 由调用者分配输出、什么都不存。`_fused_rms_norm` 多返回一个 32 KiB 的 `rstd` 给反向；`fused_add_rms_norm` 原地改写 `input` 和 `residual`，不返回任何东西。
3. **分叉的根源是形状**：算术强度 = 1 / (1/M + 1/K + 1/N)。`gate_up` GEMM 在训练 M = 8192 时是 2493，在 decode M = 64 时是 62.9，拐点 295 在两者之间，相差 40 倍；训练的 dgrad、wgrad 用同样三个维度，算术强度也是 2493。attention 训练约 3277，decode 只有 4。
4. **瓶颈相反，优化方向相反**：训练在算力屋顶上，靠 FP8 Tensor Core 提算力，靠融合、FP8 保存、重计算省显存；decode 在带宽屋顶下，靠低比特权重少读字节，靠攒 batch、CUDA Graph、split-KV 补足利用率。
5. **分叉的根源只有两类**：要不要反向（契约形式、保存什么、融合、验收），M 多大、变不变（屋顶模型、访存、CUDA Graph、精度格式）。训练状态以步和迭代为单位、进 checkpoint；推理状态以请求为单位、跨步但不进 checkpoint。
6. **CUDA Graph 两边都用**：torchtitan v0.3.0 默认把前向 + 反向录成一张图，形状变了就报错；vLLM 为 51 个 token 数各录一张，补齐、分段。推理独有的是为变化的 M 准备多张图。
7. **确定性是两种问题**：训练要同样输入跑两次相同，难点在反向的不确定实现；推理要同一请求在不同 batch 里相同，难点在随 M 变化的 split-K、split-KV。
8. **训推不一致来自实现分离**：同一个 RMSNorm，PyTorch 的 kernel 舍入一次，vLLM 的参考实现舍入两次，都在容忍度内但逐位不同。

## 九、自测

1. `o_proj`（K = N = 4096）在训练 M = 8192 和 decode M = 32 时的算术强度各是多少？各在 H100 拐点的哪一侧？

   <details markdown="1"><summary>答案</summary>
   训练：$$1 / (\frac{1}{8192} + \frac{1}{4096} + \frac{1}{4096}) = 1638.4$$ FLOP/B，在拐点 295 之上，算力受限。decode：$$1 / (\frac{1}{32} + \frac{1}{4096} + \frac{1}{4096}) = 31.5$$ FLOP/B，在拐点之下，带宽受限。
   </details>

2. Megatron-LM 的 `linear_fc1`（K = 4096，N = 28672）在一步训练里一共做几次 GEMM、多少 FLOP？三次的算术强度为什么相同？

   <details markdown="1"><summary>答案</summary>
   三次：前向 `y = x Wᵀ`、dgrad `dx = dy W`、wgrad `dW = dyᵀ x`，各 $$2 \times 8192 \times 4096 \times 28672 = 1.92 \times 10^{12}$$ FLOP，共 $$5.77 \times 10^{12}$$。三次用的是同样三个维度（8192、4096、28672），只是被求和的维度不同，算术强度公式对三个维度对称，所以都是 2493。
   </details>

3. torchtitan v0.3.0 用默认配置训练，第 10 步把序列长从 8192 改成 4096，会发生什么？vLLM 遇到 token 数变化时怎么处理？

   <details markdown="1"><summary>答案</summary>
   `disable_cuda_graphs` 默认 `False`，前向 + 反向在第 2 步被录成一张图，捕获时记下了输入的形状。形状变了，`CUDAGraphWrapper._validate_inputs` 抛 `ValueError`（「CUDA graph tensor inputs must keep the same shape, dtype, and device」）。vLLM 启动时按 51 个 token 数各录一张图，每一步把 token 数向上补齐到最近的捕获大小，超过 512 就不用图。
   </details>

4. vLLM 不开编译时，`fused_add_rms_norm` 调用结束后 `input` 和 `residual` 两个缓冲区里各是什么？为什么它不需要像 `_fused_rms_norm` 那样输出 `rstd`？

   <details markdown="1"><summary>答案</summary>
   `residual` 里是 `input + residual`，`input` 里是新的 residual 乘 `rstd` 再乘 weight，即归一化后的结果；函数返回 `()`。`rstd` 只在 kernel 的共享内存里（`s_variance`），不写回：推理在 `inference_mode` 下运行，没有反向要用它。`_fused_rms_norm` 多返回 `rstd`，是因为它的求导规则引用了 `result1`，反向节点要保存它。
   </details>

5. 下面三行在两张来源表里分别是什么关系（同一个 kernel 来源、同一族算法的不同构建、不同的库）：H100 上的投影 GEMM、H100 上的 attention（Megatron + TE 对 vLLM）、两卡时的大消息 all-reduce（不开编译）？

   <details markdown="1"><summary>答案</summary>
   投影：同一个库，两边都由 cuBLAS / cuBLASLt 按形状挑 kernel。attention：同一族算法的不同构建，TE 导入上游的 flash-attn 包（前向和反向），vLLM 用自己从 `vllm-project/flash-attention` 分支构建的 FA3（只有前向）。大消息 all-reduce：同一个 NCCL 库（`libnccl.so.2`），训练经 `torch.distributed`，vLLM 在对称内存不可用时经 pynccl。
   </details>

6. Megatron-LM 的 `deterministic_mode` 和 vLLM 的 `VLLM_BATCH_INVARIANT` 各解决什么问题？各自在 attention 上做了什么？

   <details markdown="1"><summary>答案</summary>
   `deterministic_mode` 解决同样输入跑两次结果不同：它禁止 flash attention 和交叉熵融合、要求设置 `NCCL_ALGO`、打开 `torch.use_deterministic_algorithms(True)`，TE 的 attention 还要求 `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`；不确定性主要来自反向。`VLLM_BATCH_INVARIANT` 解决同一个请求在不同 batch 里结果不同：FlashAttention 后端把 split-KV 的段数 `max_num_splits` 固定为 1，Hopper 上还通过 cuBLAS 的 workspace 配置关掉 split-K。
   </details>

[^q0]: 契约统一、实现分离。共享的是契约与下层：同一套 schema 与数学语义（PyTorch v2.14.0 的 `native_functions.yaml` 2585 条定义，训练多出 209 条名字带 `backward` 的定义和 `derivatives.yaml` 的 688 条求导规则），用 PyTorch 原语写的参考实现，`F.linear` → cuBLAS 的 GEMM，FlashAttention 一族与 FlexAttention，NCCL。分叉的是 kernel，根源有两个：要不要反向，决定了契约形式（返回新张量还是预分配输出）、保存什么、融合和验收；M 多大、变不变，决定了屋顶模型上的位置（`gate_up` GEMM 训练 2493、decode 62.9，拐点 295）、访存方式、CUDA Graph 的用法和精度格式的取舍。组织上契约、参考实现与测试共用一套，kernel 按负载分组。详见[第四章](#四共享的部分)、[第五章](#五分叉的部分逐项对照)和[第七章](#七契约统一实现分离)。

[^q1]: 数学语义相同：两边都是 `silu(前一半) × 后一半`，输入 `[T, 28672]` 前一半是 gate，参考写法都是两三行 PyTorch 原语。Megatron-LM 的 `SwiGLUFunction` 是一个 `torch.autograd.Function`：输出由 `swiglu` 新建并返回，输入 `y`（8192 个 token 时 448 MiB，`fp8_input_store` 时存 FP8 副本 224 MiB）存进 `ctx` 留到反向。vLLM 不开编译时调用 `silu_and_mul(Tensor! result, Tensor input) -> ()`：输出由 `SiluAndMul.forward_cuda` 用 `torch.empty` 预先分配、kernel 写入，整步在 `inference_mode` 下运行，什么都不保存。RMSNorm 同理：`_fused_rms_norm` 返回输出和 32 KiB 的 `rstd` 供反向使用，`fused_add_rms_norm` 原地改写 `input` 与 `residual`、返回 `()`。详见[第二章](#二同一个-swiglu-的两种写法)。

[^q2]: 算术强度 = 1 / (1/M + 1/K + 1/N)。`gate_up`（K = 4096，N = 28672）在训练 M = 8192 时是 2493，在 decode M = 64 时是 62.9；H100 的拐点是 295，前者算力受限（计算 1.95 ms、读写 0.23 ms），后者带宽受限（读权重 71.4 µs、计算 15.2 µs）。训练的 dgrad（`dx = dy W`）与 wgrad（`dW = dyᵀ x`）用的是同样三个维度，只是求和维度不同，算术强度同为 2493，FLOP 各 1.92 × 10¹²，所以训练一层的投影是前向的 3 倍计算量且全部算力受限。详见[第三章](#三分叉的根源gemm-的形状)。

[^q3]: 四样：schema 与数学语义（同一个 ATen 注册，`_flash_attention_forward` 的 schema 里同时有训练用的 `dropout_p` 和推理用的 `block_table`、`num_splits`，参考实现都用 PyTorch 原语写）；PyTorch 原语与编译器（`F.linear`、Inductor、FlexAttention）；大形状的前向 kernel（cuBLAS 的 GEMM，FlashAttention 一族，训练用上游包的前向和反向，vLLM 用自己分支的前向）；通信库 NCCL（训练经 `torch.distributed`，vLLM 经 pynccl 加载同一个 `libnccl.so.2`）。详见[第四章](#四共享的部分)。

[^q4]: 十一项：契约形式、反向与状态、保存什么、精度与格式、访存、形状与屋顶模型、CUDA Graph、确定性、融合、验收、库来源。根源只有两类：要不要反向（契约形式、保存什么、融合、验收），M 多大、变不变（屋顶模型、访存、CUDA Graph、精度格式）。例如 CUDA Graph 两边都用，torchtitan 默认把前向 + 反向录成一张图、形状不许变，vLLM 为 51 个 token 数各录一张并补齐；确定性上训练要跑两次相同（难点在反向），推理要批不变（难点在 split-K、split-KV）。详见[第五章](#五分叉的部分逐项对照)。

[^q5]: 契约合成一套，kernel 按负载分组。契约、参考实现、容忍度与测试基础设施共用，两边的新实现都和同一个参考比对；kernel 分成训练组（带反向的融合、保存格式、优化器）和推理组（预分配输出、分页 KV、低比特、采样），只有 GEMM、集合通信、attention 算法这类与负载无关的下层算子共用。契约也分两套会让训推不一致没有基准可比；kernel 只留一套会让两边互相拖累、瓶颈相反时都不最优。代价是实现分离带来的数值差（如 RMSNorm 舍入一次还是两次），要靠容忍度与一致性模式管理。详见[第七章](#七契约统一实现分离)。
