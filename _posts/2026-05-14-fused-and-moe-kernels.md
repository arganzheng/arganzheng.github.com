---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（13）：融合与 MoE——GEMM 之外的 kernel"
subtitle: "Fused and MoE Kernels: Everything Between the GEMMs"
tags: [CUDA, MoE, GPU, vLLM, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-14
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.14.0 发布于本文日期之后。

GEMM 和 attention 之外，一层 Transformer 里还有归一化、激活函数、RoPE、写 KV 这些小 kernel。它们几乎不做计算，时间都花在读写显存上。

这一篇先算它们各要多久，再看怎样合并。最后把 FFN 换成 MoE，看矩阵乘为什么也跟着变难。

> **一层里 GEMM 和 attention 之外还有七八个小 kernel，合并它们能省多少时间？[^q0]**

> **FFN 换成 MoE 之后，为什么更难跑满？[^q1]**

## 一、总览

### 1. 本篇的主线

第二章给一层里的每个 kernel 算下界，看小 kernel 一共占多少。它们的时间就是字节数除以带宽，所以第三章讲怎样少搬：把相邻的几个合成一个。第四章看合并之后剩下的几个各自怎样写。

第五章把 FFN 换成 MoE，看多出来的几个 kernel，以及矩阵乘慢在哪。

第六章动手，把三个 kernel 和前几篇的 GEMM、attention 接成一层。第七章用 nsys 和 ncu 验收。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先算账，再合并小 kernel，然后换成 MoE，最后拼成一层并验收
flowchart TB
    C2["<b>一层里每个 kernel 该花多久（第二章）</b><br/>• prefill：GEMM 和 attention 占大头<br/>• decode：时间就是读权重<br/>• 小 kernel 只看搬了多少字节"]
    subgraph G1["dense 层：GEMM 之间的小 kernel（第三、四章）"]
        direction TB
        C3["<b>融合省的是往返显存（第三章）</b><br/>• 残差相加、RMSNorm、量化：13 B 降到 7 B<br/>• 逐对算账：哪一对省得多<br/>• vLLM 里谁来合并"]
        C4["<b>每个小 kernel 怎样写（第四章）</b><br/>• SiLU-and-mul<br/>• RoPE：两种配对方式<br/>• 把 KV 写进分页 cache"]
        C3 -->|"合并之后，剩下的各自怎样写"| C4
    end
    C5["<b>FFN 换成 MoE（第五章）</b><br/>• 每个 token 选几个专家<br/>• 按专家排好队，补齐到整块<br/>• 每组行数少，权重摊不薄"]
    subgraph G2["拼成一层，再验收（第六、七章）"]
        direction TB
        C6["<b>实践：三个 kernel 与一层前向（第六章）</b><br/>• 残差相加 + RMSNorm、SiLU、RoPE<br/>• 十步接成一层<br/>• 逐个替换，逐个对答案"]
        C7["<b>验收：时间花在哪（第七章）</b><br/>• nsys：prefill 和 decode 两条时间线<br/>• ncu：到头了的报告长什么样"]
        C6 -->|"结果对了，再看快不快"| C7
    end
    C2 -->|"小 kernel 的时间就是字节数"| C3
    C4 -->|"dense FFN 讲完，换成稀疏的"| C5
    C5 -->|"回到 dense 这一层，动手拼"| C6
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    classDef c fill:#e8f5e9,stroke:#2e7d32
    class C2 a
    class C3,C4,C5 b
    class C6,C7 c
```

**说明**：

- **先算账**：小 kernel 在 BF16 的 prefill 里只占 5% 左右，GEMM 越快它们占得越多（[第二章](#二一层里每个-kernel-该花多久)）。
- **融合**：中间结果没有别人要用，就不必写回显存（[第三章](#三融合省的是往返显存)）。
- **每个小 kernel**：计算都很简单，难点在数据怎样摆（[第四章](#四每个小-kernel-怎样写)）。
- **MoE**：每个专家只分到几行输入，却要读一整份权重（[第五章](#五ffn-换成-moe)）。
- **实践**：三个能编译的 kernel，一份 PyTorch 参考实现（[第六章](#六实践三个-kernel-与一层前向)）。
- **验收**：先看 kernel 之间有没有空隙，再看单个 kernel 离下界多远（[第七章](#七验收时间花在哪)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 每个 kernel 该花多久 | prefill 的下界<br/>decode 的下界 |
| 三 | 融合 | 一行数走一遍<br/>逐对算账<br/>省多少时间<br/>vLLM 里谁来合并 |
| 四 | 每个小 kernel 怎样写 | SiLU-and-mul<br/>RoPE<br/>写 KV |
| 五 | MoE | 流水线<br/>选专家<br/>排队与补齐<br/>为什么难跑满 |
| 六 | 实践 | 三个 kernel<br/>一层前向<br/>参考实现 |
| 七 | 验收 | nsys<br/>ncu |
| 八 | 本文小结 | 执行全貌、要点与速查表 |
| 九 | 自测 | 6 道题 |

Table: 本文的章节安排

### 2. 数字与版本

例子用 Llama-3-8B：$$d = 4096$$，$$d_{ff} = 14336$$，32 个 query head，8 个 KV head，每个 head 128 维。

硬件按 A100：显存 2.0 TB/s，BF16 峰值 312 TFLOPS，拐点 156 FLOP/byte。H100 是 3.35 TB/s、BF16 989 TFLOPS、FP8 1979 TFLOPS。

版本是 vLLM v0.35.0、PyTorch v2.14.0、CUDA Toolkit 13.2。时间都是推算，没有实测。

## 二、一层里每个 kernel 该花多久

### 1. prefill：GEMM 和 attention 占大头

一次处理 8192 个 token，全用 BF16。按[《剖析》](/kernel-profiling-from-lower-bound-to-ncu.html#二先算下界再开-profiler)的办法，给每个 kernel 算一个下界：

| kernel | 显存读写 | 计算量 | 谁是瓶颈 | A100 下界 |
|---|---:|---:|---|---:|
| 残差相加 + RMSNorm，两次 | 537 MB | 很少 | 带宽 | 268 µs |
| QKV 的 GEMM | 218 MB | 412 GFLOP | 算力 | 1322 µs |
| RoPE，转 q 和 k | 168 MB | 很少 | 带宽 | 84 µs |
| 写 KV cache | 67 MB | 没有 | 带宽 | 34 µs |
| attention（因果） | 168 MB | 550 GFLOP | 算力 | 1762 µs |
| O 的 GEMM | 168 MB | 275 GFLOP | 算力 | 881 µs |
| gate、up 的 GEMM | 772 MB | 1924 GFLOP | 算力 | 6167 µs |
| SiLU-and-mul | 705 MB | 很少 | 带宽 | 352 µs |
| down 的 GEMM | 419 MB | 962 GFLOP | 算力 | 3084 µs |

Table: Llama-3-8B 一层，prefill 8192 个 token 的各 kernel 下界（A100，BF16）

- **卡在算力的**共 13.2 毫秒。
- **卡在带宽的**，也就是各种小 kernel，共 0.74 毫秒，占 5%。

这张表有两个用处。一是给实测当尺子：残差相加 + RMSNorm 一次的下界是 134 µs，量出来 180 µs 是下界的 1.3 倍，可以接受；400 µs 就一定有问题。二是告诉我们先看谁：小 kernel 全部消失，也只能快 5%。

### 2. decode：时间就是读权重

一次只处理 1 个 token，表就变了样：

| kernel | 要读写什么 | A100 下界 |
|---|---|---:|
| 四个 GEMM | 权重 436 MB | 218 µs |
| attention | 4096 个 token 的 KV，17 MB | 8.4 µs |
| 五次小 kernel | 每次不到 100 KB | 各不到 0.1 µs |

Table: Llama-3-8B 一层，decode 1 个 token 的下界（A100，BF16）

小 kernel 搬的字节可以忽略。但是它们不会真的只花 0.1 µs：发射一次 kernel 本身就要几微秒。**decode 时合并小 kernel，省的是发射次数，不是字节。**

所以下一章算字节，针对的是 prefill 和大 batch。decode 的问题留到第七章，从时间线上看。

## 三、融合省的是往返显存

### 1. 一行数走一遍

最值得合并的一串，在每个子层的开头：残差相加，做 RMSNorm，如果 GEMM 是 FP8 的，再把结果[量化成 FP8](/quantized-gemm-w4a16-fp8-and-nvfp4.html#六fp8激活也量化)。

拿 4 个数走一遍，右边标出每一步经过显存的字节：

![残差相加、RMSNorm、FP8 量化一行 4 个数的中间值与显存读写](/img/in-post/fused-and-moe-kernels-fused-row.svg)

- **归一化的结果**（红色）只有量化要用。合并后它不出芯片，省掉写 2 B、读 2 B。
- **新残差**（橙色）下一个子层还要用，必须写。但是不用再读回来，省 2 B。

三次发射变成一次，13 B 变成 7 B：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 250}}}%%
%% 图：残差相加、RMSNorm、动态量化：分开写 3 次发射 13 B，融合后 1 次发射 7 B
flowchart TB
    subgraph sep["分开：3 次发射，每个元素 13 B"]
        direction TB
        s_in["显存：x、残差（读 4 B）"]
        s_add["残差相加"]
        s_r["显存：新残差（写 2 B，再读 2 B）"]
        s_norm["RMSNorm"]
        s_xn["显存：归一化结果（写 2 B，再读 2 B）"]
        s_q["<b>动态量化</b><br/>求最大值，除以 scale，转换"]
        s_out["显存：FP8 激活（写 1 B）和 scale"]
        s_in --> s_add --> s_r --> s_norm --> s_xn --> s_q --> s_out
    end
    subgraph fus["融合：1 次发射，每个元素 7 B"]
        direction TB
        f_in["显存：x、残差（读 4 B）"]
        f_k["<b>合成一个 kernel</b><br/>• 相加，求均方根<br/>• 归一化，求最大值<br/>• 除以 scale，转换"]
        f_r["显存：新残差（写 2 B）"]
        f_out["显存：FP8 激活（写 1 B）和 scale"]
        f_in --> f_k
        f_k --> f_r
        f_k --> f_out
    end
    classDef hbm fill:#f4f4f4,stroke:#999
    classDef gone fill:#fde2e2,stroke:#c0392b,stroke-dasharray:4 2
    classDef kern fill:#dff5e1,stroke:#1e8449
    class s_in,s_out,f_in,f_r,f_out hbm
    class s_r,s_xn gone
    class s_add,s_norm,s_q,f_k kern
```

一行要扫三遍：求均方根一遍，求最大值一遍，写结果一遍。后两遍要用的数刚读过或刚写过，还在 L2 里，不算显存流量。

vLLM 里对应的是 `rms_norm_dynamic_per_token_quant_kernel`，三遍就是三个函数：

```cpp title="csrc/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu：三遍（vLLM v0.35.0，节选）"
  // Compute rms
  // !ref fq-rms
  vllm::vectorized::compute_rms<scalar_t, has_residual>(
      &rms, input, hidden_size, input_stride, var_epsilon, residual);

  // Compute scale
  // !ref fq-scale
  vllm::vectorized::compute_dynamic_per_token_scales<scalar_t, scalar_out_t,
                                                     has_residual>(
      &token_scale, scales, input, weight, rms, scale_ub, hidden_size,
      input_stride, residual);
...
    // FP8 - Do not invert token_scale for exact match with FBGemm
    // !ref fq-quant
    vllm::vectorized::norm_and_quant<scalar_t, scalar_out_t, false,
                                     has_residual>(out, input, weight, rms,
                                                   &token_scale, hidden_size,
                                                   input_stride, residual);
```

- `has_residual` 决定要不要把残差相加也放进来。打开时，[第一遍](#fq-rms)边加边求平方和。
- [求 scale](#fq-scale) 之前，归一化的结果先转一次 BF16，再乘 $$\gamma$$。分开写时它本来就会被存成 BF16，这里照做，两种写法的 scale 才一样。
- [最后一遍](#fq-quant)才写残差和 FP8 结果。

### 2. 逐对算账

一层里能合并的地方不止这一处。每个元素的字节数（BF16）：

| 合并什么 | 分开 | 融合 | 省掉的中间结果 |
|---|---:|---:|---|
| 残差相加 + RMSNorm | 10 B | 8 B | 残差不用再读 |
| 残差相加 + RMSNorm + FP8 量化 | 13 B | 7 B | 归一化结果不进显存 |
| RMSNorm + FP8 量化（没有残差时） | 7 B | 3 B | 同上 |
| SiLU、相乘 | 10 B | 6 B | SiLU 的结果 |
| SiLU、相乘 + FP8 量化 | 13 B | 5 B | SiLU 的结果、乘积 |
| QK-norm + RoPE | 8 B | 4 B | 归一化后的 q、k |
| GEMM + bias + 激活函数 | 10 B | 2 B | 进 GEMM 的 epilogue，只剩最后一次写 |

Table: 几种合并前后每个元素的显存读写

规律是：**中间结果没有别人要用，合并才省得多。** 残差后面还要用，所以第一行只省 20%。

最后一行是把 elementwise 步骤直接放进 [GEMM 的 epilogue](/tensor-core-gemm-hopper-and-cutlass.html#八cutlass把每个决定变成参数)。QK-norm 是 Qwen3 等模型在 RoPE 之前对每个 head 的 q、k 做的一次 RMSNorm。

### 3. 一层能省多少时间

用第二章的 prefill 例子，合并前后各算一遍。左边一列全用 BF16，右边一列把 GEMM 换成 H100 上的 FP8，attention 仍是 BF16：

| | A100，BF16 | H100，FP8 GEMM |
|---|---:|---:|
| GEMM 和 attention | 13.22 ms | 2.36 ms |
| 小 kernel，全部分开 | 1.04 ms | 0.82 ms |
| 小 kernel，合并之后 | 0.74 ms | 0.42 ms |
| 合并让一层快了 | **2%** | **13%** |

Table: 合并小 kernel 对一层 prefill 的影响（8192 个 token，按下界算）

合并的收益取决于 GEMM 有多快。A100 上小 kernel 本来只占 7%，合并后占 5%。H100 上 GEMM 快了好几倍，带宽只多了 1.7 倍，还多出几次量化，小 kernel 不合并要占四分之一。

> [!NOTE] FP8 那一列怎么算的
> 四个 GEMM 共 3.57 TFLOP，除以 1979 TFLOPS 是 1.81 ms；attention 0.55 TFLOP，除以 989 TFLOPS 是 0.56 ms。
>
> 小 kernel 分开写时：两次残差相加 + RMSNorm + 量化各 13 B，SiLU、相乘、量化 13 B，再加上 O 的输入单独量化一次 3 B、RoPE 4 B、写 KV。共 2.73 GB，除以 3.35 TB/s。合并后 13 B 分别变成 7 B 和 5 B，共 1.39 GB。

### 4. vLLM 里谁来合并

分三种情况：

- **模型代码直接写好的**。残差相加 + RMSNorm 太常见，vLLM 的模型里就是一个调用：`hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)`。
- **Inductor 自动合并的**。默认打开 `torch.compile` 时，vLLM 不用自己的 RMSNorm、SiLU-and-mul 等手写 kernel，把它们拆成基本运算交给 Inductor，由它[生成融合好的 Triton kernel](/triton-block-level-programming.html#1-torchcompile-生成的)。
- **vLLM 自己在编译图上改写的**。选用了手写 kernel 时，Inductor 看到的是一个打不开的算子，融不进去。vLLM 就在图上找固定的组合，换成融合版。

第三种的写法是给出「找什么」和「换成什么」：

```python title="vllm/compilation/passes/fusion/add_rms_fusion.py：把加法和 RMSNorm 换成一个算子（v0.35.0，节选）"
        def _pattern(
            branch: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # !ref fp-find +3
            residual_out = (
                residual + branch if self.residual_first else branch + residual
            )
            rms = vllm.ir.ops.rms_norm(residual_out, weight, self.epsilon)
            return rms, residual_out
...
        def _replacement(
            branch: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # !ref fp-repl +2
            return vllm.ir.ops.fused_add_rms_norm(
                branch, residual, weight, self.epsilon
            )
```

在图里[找到](#fp-find)「相加，再归一化」，就[换成](#fp-repl)融合好的一个算子。这一条是给直接用 Transformers 模型代码的情况准备的，那里没有人事先写好。

其他几条规则和它们的开关：

| 合并什么 | 规则所在文件 | NVIDIA GPU 上什么时候打开 |
|---|---|---|
| RMSNorm + 量化 | `rms_quant_fusion.py` | 用了手写的 RMSNorm 或 FP8 量化 kernel |
| SiLU-and-mul + 量化 | `act_quant_fusion.py` | 用了手写的 SiLU 或量化 kernel，或模型是 NVFP4 |
| QK-norm + RoPE | `qk_norm_rope_fusion.py` | 默认关，可以手动开 |
| RoPE + 写 KV | `rope_kvcache_fusion.py` | 不能开，目前只支持 AMD |

Table: vLLM v0.35.0 的几条融合规则与默认开关

## 四、每个小 kernel 怎样写

残差相加 + RMSNorm 在[《按行归约（上）》](/row-wise-reduction-shared-memory.html#4-和残差加融合)里讲过，第六章会给出完整代码。这里看另外三个。

### 1. SiLU-and-mul：一次读两段，写一段

Llama 的 FFN 用 [SwiGLU](# "tip: Swish-Gated Linear Unit。两路线性变换，一路过 SiLU 之后和另一路逐元素相乘")。gate 和 up 两个矩阵拼在一起，一次 GEMM 算完，所以每行输出是 $$2d_{ff}$$ 个数，前一半是 gate，后一半是 up。接着逐元素算：

$$
h = \text{silu}(\text{gate}) \times \text{up}, \qquad \text{silu}(z) = \frac{z}{1 + e^{-z}}
$$

| gate | up | silu(gate) | 写出的 h |
|---:|---:|---:|---:|
| 2 | 3 | 1.762 | 5.285 |
| −1 | 4 | −0.269 | −1.076 |

Table: SiLU-and-mul 的两个数

每个输出读 2 个数、写 1 个，6 B。这是一个纯 elementwise kernel，要点就是[《访存合并》](/memory-coalescing-and-elementwise-kernels.html#三向量化访存)里的那一条：每个线程一次搬 16 字节。vLLM 的主体：

```cpp title="csrc/activation_kernels.cu：act_and_mul_kernel 的向量化部分（vLLM v0.35.0，节选）"
  const int64_t token_idx = blockIdx.x;
  // !ref am-ptr +1
  const scalar_t* x_ptr = input + token_idx * 2 * d;
  const scalar_t* y_ptr = x_ptr + d;
  scalar_t* out_ptr = out + token_idx * d;

  if constexpr (use_vec) {
    using cuda_t = typename CUDATypeConverter<scalar_t>::Type;
    using pvec_t = PackedVec<cuda_t, use_256b>;

    const pvec_t* x_vec = reinterpret_cast<const pvec_t*>(x_ptr);
    const pvec_t* y_vec = reinterpret_cast<const pvec_t*>(y_ptr);
    pvec_t* out_vec = reinterpret_cast<pvec_t*>(out_ptr);
    const int num_vecs = d / 2 / pvec_t::NUM_ELTS;

    for (int i = threadIdx.x; i < num_vecs; i += blockDim.x) {
      pvec_t x, y;
...
        // !ref am-ld +1
        ld128(x, &x_vec[i]);
        ld128(y, &y_vec[i]);
...
      for (int j = 0; j < pvec_t::NUM_ELTS; j++) {
        // !ref am-comp +2
        x.elts[j] =
            packed_compute<packed_t, PACKED_ACT_FN, act_first, HAS_CLAMP>(
                x.elts[j], y.elts[j], limit, alpha, beta);
      }
```

- 一个 block 处理一个 token。[两个指针](#am-ptr)指向同一行的 gate 段和 up 段。
- [`ld128`](#am-ld) 一次读 16 字节，8 个 BF16。Blackwell 上换成 `ld256`，一次 32 字节。
- [计算](#am-comp)两个两个做，激活函数是模板参数。同一份代码实例化出 `silu_and_mul`、`gelu_and_mul` 等。
- `act_first` 区分先激活哪一半，有的模型顺序相反。`HAS_CLAMP` 先把输入截到 `limit` 以内，gpt-oss 这类模型需要。

### 2. RoPE：两个数一组，原地旋转

[RoPE](# "tip: Rotary Position Embedding，旋转位置编码")把一个 head 的 128 维看成 64 个平面，第 $$j$$ 个平面按 token 的位置 $$p$$ 转一个角度：

$$
x' = x\cos(p\theta_j) - y\sin(p\theta_j), \qquad y' = y\cos(p\theta_j) + x\sin(p\theta_j)
$$

例如 $$(x, y) = (3, 4)$$ 转 90 度，cos 是 0，sin 是 1，得到 $$(-4, 3)$$。

cos 和 sin 只和位置有关，预先算好存成一张表，每个位置一行，前一半是 cos，后一半是 sin。kernel 按 `positions[token]` 查一行，把 q 和 k 的每个 head 原地转一遍。每个元素读一次、写一次，4 B。

**哪两个数一组**，有两种约定：

![NEOX 与 GPT-J 两种 RoPE 配对布局（d = 8）](/img/in-post/fused-and-moe-kernels-rope-layouts.svg)

- **NEOX**：前半段和后半段配对，也就是 HuggingFace 代码里的 `rotate_half`。Llama、Qwen 用它。
- **GPT-J**：相邻两个配对。GPT-J、ChatGLM 用它。

数学完全一样，只差下标。用错了不会报错，只是模型输出乱掉。vLLM 用一个模板参数区分：

```cpp title="csrc/pos_encoding_kernels.cu：apply_token_rotary_embedding（vLLM v0.35.0，节选）"
  if (IS_NEOX) {
    // !ref rp-neox +1
    x_index = rot_offset;
    y_index = embed_dim + rot_offset;
    cos_f = static_cast<float>(VLLM_LDG(cos_ptr + x_index));
    sin_f = static_cast<float>(VLLM_LDG(sin_ptr + x_index));
  } else {
    // !ref rp-gptj +1
    x_index = 2 * rot_offset;
    y_index = 2 * rot_offset + 1;
    cos_f = static_cast<float>(VLLM_LDG(cos_ptr + x_index / 2));
    sin_f = static_cast<float>(VLLM_LDG(sin_ptr + x_index / 2));
  }
...
  // !ref rp-read +1
  const float x_f = static_cast<float>(arr[x_index]);
  const float y_f = static_cast<float>(arr[y_index]);
  // !ref rp-write +1
  arr[x_index] = static_cast<scalar_t>(x_f * cos_f - y_f * sin_f);
  arr[y_index] = static_cast<scalar_t>(y_f * cos_f + x_f * sin_f);
```

- [NEOX](#rp-neox) 时，一个 warp 读两段，各 32 个连续的数。[GPT-J](#rp-gptj) 时读一段，64 个连续的数。两种都能合并。
- **先把 $$x$$、$$y$$ [都读出来](#rp-read)，[再写](#rp-write)**。原地更新时，如果写完 $$x'$$ 再去读 $$x$$，$$y'$$ 就算错了。
- 每对数只归一个线程管，所以原地写没有竞争。

> [!NOTE] 更进一步的合并
> **QK-norm + RoPE**：两步都是按 head 处理。`fused_qknorm_rope_kernel.cu` 用一个 warp 处理一个 head，每个线程拿 4 个数，归一化完直接旋转再写回，8 B 变 4 B。
>
> **RoPE + 写 KV**：转完的 k 直接写进 cache，不经过中间张量。DeepSeek-V4、MiniMax-M3 等模型在 vLLM 里有专门的 kernel，文件名里带 `rope_kv_insert`。

### 3. 写 KV：查 slot，拷过去

[《Attention Kernel》](/attention-kernels-flashattention-and-pagedattention.html#七decode-怎样读分页的-kv)讲过 decode 怎样从分页 cache 里读 KV，这里是写的一端。每个新 token 的 k、v 该放在哪，由调度器给出一个全局编号 `slot`：

- 除以每块的 token 数，商是第几块，余数是块内第几行。

![slot_mapping 决定每个新 token 的 K 写到哪一块的哪一行](/img/in-post/fused-and-moe-kernels-kv-write.svg)

Llama-3-8B 一层里，一个 token 的 k、v 一共 4 KiB，读一遍、写一遍。没有计算。

```cpp title="csrc/cache_kernels.cu：reshape_and_cache_flash_kernel（vLLM v0.35.0，节选）"
  const int64_t token_idx = blockIdx.x;
  const int64_t slot_idx = slot_mapping[token_idx];
  // NOTE: slot_idx can be -1 if the token is padded
  // !ref kv-pad
  if (slot_idx < 0) {
    return;
  }
  // !ref kv-slot +1
  const int64_t block_idx = slot_idx / block_size;
  const int64_t block_offset = slot_idx % block_size;
...
  // !ref kv-dst +1
  cache_t* __restrict__ key_dst =
      key_cache + block_idx * block_stride + block_offset * page_stride;
...
  // !ref kv-nhd
  const bool is_contiguous_heads = (head_stride == head_size);
...
    // !ref kv-copy +3
    vectorize_with_alignment<VEC_SIZE>(key_src, key_dst, n_elems, threadIdx.x,
                                       blockDim.x, k_op);
    vectorize_with_alignment<VEC_SIZE>(value_src, value_dst, n_elems,
                                       threadIdx.x, blockDim.x, v_op);
```

- 一个 block 管一个 token。[slot 是 -1](#kv-pad) 说明是补位的，直接返回。
- [商和余数](#kv-slot)算出块和行，再得到[目的地址](#kv-dst)。
- [两种布局](#kv-nhd)。一个 token 的所有 head 连着放，叫 NHD，整段 16 字节一次地[拷过去](#kv-copy)。先按 head 分开、每个 head 里再按 token 排，叫 HND，就按 head 逐段拷。
- `k_op`、`v_op` 平时只是拷贝。KV cache 用 FP8 时，它们顺手除以 scale 再转成 FP8。每个 token 的 KV 从 128 KiB 变成 64 KiB（32 层合计），decode 读 KV 的时间减半。

> [!NOTE] 另一种布局：为旧的 PagedAttention 设计
> 同一个文件里还有 `reshape_and_cache_kernel`，配的是另一种布局。v0.35.0 里只有 AMD 的路径还在用它。
>
> 它的 K 切成每 8 个 BF16 一段（16 字节，一次向量读的大小），同一段里相邻的是 16 个 token。读的一方沿 token 方向走，一个 warp 一次读到连续的一段。V 反过来，同一维的 16 个 token 相邻。
>
> ![旧布局里一个 cache 块、一个 KV head 的 K 与 V 怎样存放](/img/in-post/fused-and-moe-kernels-kv-cache-block.svg)
>
> 代价在写的一方：V 的 128 个数要隔着 32 字节一个个写。每个 token 只有几 KiB，可以接受。

## 五、FFN 换成 MoE

### 1. 每个 token 只走几个专家

MoE（Mixture of Experts，混合专家）把一个大 FFN 换成 $$E$$ 个小 FFN，每个叫一个**专家**（expert）。每个 token 只选其中 $$k$$ 个，把它们的输出加权相加：

$$
y_t = \sum_{e \in \text{top}_k(t)} w_{t,e} \cdot \text{FFN}_e(x_t)
$$

Mixtral 8x7B 是 8 选 2，DeepSeek-V3 是 256 选 8。

逐个 token 算，每次只有一行输入，矩阵乘退化成[只剩带宽限制](/gemm-from-naive-to-tiled.html#3-gemv只剩带宽限制)的 GEMV。所以要反过来：把选了同一个专家的 token 收到一起，做一次矩阵乘。整条流水线：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM 的 MoE 流水线：选专家，排队，两次分组矩阵乘，再按 token 加起来
flowchart TB
    logits["每个 token 对每个专家的打分 [T, E]"]
    topk["<b>topk_softmax</b><br/>每个 token 选 k 个专家"]
    ids["<b>两个小数组</b><br/>• topk_weights [T, k]<br/>• topk_ids [T, k]"]
    align["<b>moe_align_block_size</b><br/>按专家排队，每段补齐到整块"]
    meta["<b>排好的编号</b><br/>• sorted_token_ids：第几行读谁<br/>• expert_ids：第几块归哪个专家"]
    g1["<b>分组矩阵乘 1（gate、up）</b><br/>每块按 expert_ids 选自己的权重"]
    act["<b>SiLU-and-mul</b>"]
    g2["<b>分组矩阵乘 2（down）</b><br/>顺手乘上 topk_weights"]
    sum["<b>moe_sum</b><br/>每个 token 把 k 份加起来"]
    out["输出 [T, d]"]
    x["输入 x [T, d]"]
    logits --> topk --> ids --> align --> meta --> g1
    g1 -->|"[T·k, 2·d_ff]"| act -->|"[T·k, d_ff]"| g2 -->|"[T·k, d]"| sum --> out
    x -. "按编号读行" .-> g1
    ids -. "topk_weights" .-> g2
    classDef small fill:#dde9f7,stroke:#2e6da4
    classDef gemm fill:#fdf1d6,stroke:#b9770e
    classDef data fill:#f4f4f4,stroke:#999
    class topk,align,act,sum small
    class g1,g2 gemm
    class logits,ids,meta,out,x data
```

时间主要花在两次分组矩阵乘上（黄色）。前面两个小 kernel 搬的数据很少，写法却和前面都不一样。

### 2. topk_softmax：一个 warp 处理好几行

每个 token 只有 $$E$$ 个打分，8 到 256 个数。一行交给一个 block 太浪费，所以反过来，**几个线程合管一行，一个 warp 同时管很多行**。

$$E = 8$$ 时，每个线程一次读 4 个 FP32，2 个线程就是一行，一个 warp 管 16 行。$$E = 256$$ 时，32 个线程合管一行。

选出最大的 $$k$$ 个，不排序，重复 $$k$$ 次「找最大，划掉」。拿 8 个打分选 2 个：

| | 线程 0 手里 | 线程 1 手里 | 各自最大 | 一起比，胜出 |
|---|---|---|---|---|
| 第 1 轮 | 0.10、0.35、0.05、0.02 | 0.08、0.20、0.15、0.05 | 0.35、0.20 | 专家 1 |
| 第 2 轮 | 0.10、**划掉**、0.05、0.02 | 0.08、0.20、0.15、0.05 | 0.10、0.20 | 专家 5 |

Table: 两个线程合管一行，选 2 个专家（softmax 之后的打分）

「一起比」用 [warp shuffle](/row-wise-reduction-shared-memory.html#四warp-shufflewarp-内交换数据)，全程在寄存器里，不碰共享内存。一行正好占满一个 warp 时，v0.35.0 改用 `__reduce_max_sync`，一条指令就能比完 32 个线程。

它还有两个选项：

- **bias**：DeepSeek-V3 选专家时用「打分 + 修正值」，加权时仍用原来的打分。
- **renormalize**：把选中的 $$k$$ 个权重重新缩放到和为 1。

用 `torch.softmax` 接 `torch.topk` 也能得到同样的结果，要多几次发射和中间张量。

### 3. moe_align_block_size：排队，补齐

矩阵乘按 tile 算，一个 tile 有 `BLOCK_SIZE_M` 行，只能乘一份权重。所以同一个专家的 token 要排在一起，而且每一段都要补齐到整数个 tile。

5 个 token，每个选 2 个专家，一共 3 个专家，每个 tile 4 行：

![moe_align_block_size 的输入与两个输出数组](/img/in-post/fused-and-moe-kernels-moe-align.svg)

- 编号 $$i = t \times k + j$$，表示第 $$t$$ 个 token 选的第 $$j$$ 个专家。$$i$$ 除以 $$k$$ 就能找回 token。
- 专家 0 有 5 行，补到 8 行，占 tile 0 和 1。专家 1 有 3 行，专家 2 有 2 行，都补到 4 行。
- 补位填 10，也就是编号的总数。它比所有真编号都大，矩阵乘据此知道这一行不用算。

排队用的是**计数排序**：先数每个专家有几个，算出每段的起点，再把编号放进去。

{% include anim.html name="fused-and-moe-kernels-moe-align-steps" title="moe_align_block_size 计数、补齐、求起点、放编号的逐步演示（5 个 token、每个选 2 个专家、共 3 个专家、每个 tile 4 行）" %}

前三步在一个 block 里做完：

```cpp title="csrc/moe/moe_align_sum_kernels.cu：计数、补齐、求每段起点（vLLM v0.35.0，节选）"
  for (size_t i = tid; i < numel; i += stride) {
    if (int expert_id = get_local_expert_id(i, topk_ids, expert_map,
                                            num_experts, has_expert_map);
        expert_id != -1) {
...
      // !ref ma-count +1
      atomicAdd(&shared_counts[warp_idx * experts_per_warp + expert_offset],
                mask);
    }
  }

  __syncthreads();
...
    // !ref ma-pad
    expert_count = CEILDIV(expert_count, block_size) * block_size;
  }

  int cumsum_val;
  // !ref ma-scan
  BlockScan(temp_storage).ExclusiveSum(expert_count, cumsum_val);
...
    for (int i = cumsum[cumsum_offset + threadIdx.x];
         i < cumsum[cumsum_offset + threadIdx.x + 1]; i += block_size) {
      // !ref ma-eid
      expert_ids[expert_ids_offset + i / block_size] = threadIdx.x;
    }
```

- [计数](#ma-count)：所有线程往共享内存里的计数器上原子加 1。
- [补齐](#ma-pad)：每个线程管一个专家，把计数向上取整到 `block_size` 的倍数。
- [求起点](#ma-scan)：`ExclusiveSum` 给出排在自己前面的总数，就是这一段的起点。例子里是 0、8、12。
- [标记](#ma-eid)每个 tile 归哪个专家。

最后一步是另一个 kernel，再扫一遍所有编号，对自己专家的起点原子加 1，加之前的值就是该放的位置：

```cpp title="csrc/moe/moe_align_sum_kernels.cu：把编号放进自己那一段（vLLM v0.35.0，节选）"
        int32_t rank_post_pad = atomicAdd(
            &cumsum_buffer[(model_offset * (num_experts + 1)) + expert_id], 1);
        sorted_token_ids[max_num_tokens_padded * model_offset + rank_post_pad] =
            i;
```

同一个专家里谁先谁后，取决于原子加的先后，每次运行可能不同。结果按编号写回原位，所以顺序不影响正确性。

### 4. 分组矩阵乘：每块自己找权重

排好队以后，`fused_moe_kernel` 和普通的 GEMM 只差两处：A 的行按编号去取，B 按专家选。这个 kernel 在[《Triton》](/triton-block-level-programming.html#2-vllm-的-fused_moe_kernel)里逐行读过。

取 A 的行，有两种做法：

| | 边算边找 | 先搬好 |
|---|---|---|
| 做法 | 用 `sorted_token_ids` 直接去 $$x$$ 里取行 | 先把 $$x$$ 的行按专家抄成一份连续的 $$[T k, d]$$ |
| 多出的流量 | 没有 | 读写各 $$Tk \cdot d$$ 个数 |
| 适合 | Triton 这样能自己写取数的 kernel | CUTLASS 这类要求每组输入连续的库 |
| vLLM 里 | `fused_moe_kernel` | `expandInputRows` 抄出去，`finalizeMoeRouting` 抄回来，顺带加权求和 |

Table: 分组矩阵乘取输入的两种做法

### 5. 为什么难跑满

dense FFN 里，一份权重给所有 $$T$$ 个 token 用。MoE 有 $$E$$ 份权重，每份平均只有 $$Tk/E$$ 行：

![dense FFN 与 MoE：一份权重被多少行分摊](/img/in-post/fused-and-moe-kernels-moe-amortization.svg)

**一、权重摊不薄。** 按[《量化 GEMM》](/quantized-gemm-w4a16-fp8-and-nvfp4.html#1-每读一字节算几次随-m-变)的公式，BF16 每读一字节约算 $$M$$ 次，这里的 $$M$$ 要换成每个专家的行数。DeepSeek-V3 里 $$k/E = 1/32$$：

| 一批几个 token | dense：每份权重几行 | MoE：每个专家几行 |
|---:|---:|---:|
| 128 | 128 | 4 |
| 4096 | 4096 | 128 |

Table: 同样的 token 数，一份权重被几行分摊（DeepSeek-V3：256 选 8）

A100 的拐点是 156。dense 只要 156 个 token 就能卡到算力上，MoE 要约 **5000 个**。大多数时候，MoE 的矩阵乘卡在读权重上。

**二、补齐白算。** 每个专家平均多补半个 tile。`BLOCK_SIZE_M` 按 [vLLM 的默认值](/triton-block-level-programming.html#3-vllm-怎样选旋钮)取：

| 一批几个 token | 真正的行数 | 每个 tile 几行 | 补齐后的行数 | 是原来的 |
|---:|---:|---:|---:|---:|
| 128 | 1024 | 64 | 约 16000 | 16 倍 |
| 4096 | 32768 | 128 | 约 49000 | 1.5 倍 |

Table: 补齐多出来的行（256 个专家，按平均分配估算）

16 倍看着吓人，实际影响不大：128 个 token 时，读权重要 11.3 ms，补齐后的计算 4.5 ms，仍是带宽说了算。4096 个 token 反而有影响：计算从 9.2 ms 涨到 13.9 ms，超过了读权重。（按 DeepSeek-V3 一层 256 个专家、BF16、全放在一张 A100 上估算。）

**三、分得不均。** 热门专家占好几个 tile，冷门专家只有一两行。没有 token 选的专家不占 tile。tile 总数不是 SM 数的倍数时，[最后一波填不满](/gemm-from-naive-to-tiled.html#2-最后一波填不满)。

三条合起来，分组矩阵乘的 [MFU](# "tip: Model FLOPs Utilization，实际算的有效 FLOP 占峰值的比例")会低于同规模的 dense GEMM。它也说明了为什么 MoE 模型更该量化：卡在带宽上时，权重小一半，时间就少一半。

## 六、实践：三个 kernel 与一层前向

三个 kernel 都用 NVCC 13.2 编译通过，没有在 GPU 上运行过。

### 1. 残差相加 + RMSNorm

一行一个 block，扫两遍：第一遍相加、写回残差、累加平方和；第二遍把残差读回来，乘上系数写出。

```cpp title="fused_norm.cu：残差相加 + RMSNorm，8 B 每元素"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// out[row] = RMSNorm(x[row] + residual[row]) * w；residual 就地更新为 x + residual
// 要求 d 为偶数，x/residual/out 16 字节对齐
template <int BLOCK>
__global__ void fused_add_rms_norm_kernel(__nv_bfloat16* __restrict__ out,
                                         const __nv_bfloat16* __restrict__ x,
                                         __nv_bfloat16* __restrict__ residual,
                                         const __nv_bfloat16* __restrict__ w,
                                         int d, float eps) {
  static_assert(BLOCK % 32 == 0, "BLOCK must be a multiple of 32");
  constexpr int NUM_WARPS = BLOCK / 32;
  __shared__ float s_partial[NUM_WARPS];
  __shared__ float s_rstd;

  const size_t row_off = static_cast<size_t>(blockIdx.x) * d;
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x + row_off);
  __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(residual + row_off);
  __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(out + row_off);
  const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(w);
  const int d2 = d / 2;

  // !ref nm-p1
  // pass 1: z = x + residual -> residual; sum of squares (of the BF16-rounded z)
  float ss = 0.f;
  for (int i = threadIdx.x; i < d2; i += BLOCK) {
    float2 xv = __bfloat1622float2(x2[i]);
    float2 rv = __bfloat1622float2(r2[i]);
    __nv_bfloat162 zb = __float22bfloat162_rn(make_float2(xv.x + rv.x, xv.y + rv.y));
    r2[i] = zb;
    float2 z = __bfloat1622float2(zb);
    ss += z.x * z.x + z.y * z.y;
  }
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  // !ref nm-red
  if (lane == 0) s_partial[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < NUM_WARPS) ? s_partial[lane] : 0.f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) s_rstd = rsqrtf(v / static_cast<float>(d) + eps);
  }
  __syncthreads();
  const float rstd = s_rstd;

  // !ref nm-p2
  // pass 2: out = z * rstd * w（z 从 residual 重读，命中 L1/L2）
  for (int i = threadIdx.x; i < d2; i += BLOCK) {
    float2 z = __bfloat1622float2(r2[i]);
    float2 wv = __bfloat1622float2(w2[i]);
    o2[i] = __float22bfloat162_rn(make_float2(z.x * rstd * wv.x, z.y * rstd * wv.y));
  }
}

// launch：rows 个 block，每 block 256 线程
// fused_add_rms_norm_kernel<256><<<rows, 256, 0, stream>>>(out, x, residual, w, d, 1e-5f);
```

- [第一遍](#nm-p1)的平方和用**舍入成 BF16 之后**的值算。分开写时，RMSNorm 读到的就是它，这样两种写法结果一致。
- [归约](#nm-red)是两级 shuffle，先在 warp 内，再跨 warp。
- [第二遍](#nm-p2)重读残差。这一行刚写过，还在 L2 里，不增加显存流量，也不用把 4096 个数留在寄存器里。

这一版每次搬 4 字节。换成 `uint4`，一次 16 字节，写法和[《按行归约（上）》的 RMSNorm](/row-wise-reduction-shared-memory.html#3-rmsnorm-kernel)相同。vLLM 就是 16 字节一次，归约用 `cub::BlockReduce`。

要连量化一起做，把第二遍换成两遍就行，多求一次最大值：

```cpp title="fused_norm_quant.cu：把第二遍换成求 scale 和写 FP8（节选）"
  float mx = 0.f;
  for (int i = threadIdx.x; i < d; i += BLOCK)
    mx = fmaxf(mx, fabsf(__bfloat162float(residual[row + i]) * rstd * __bfloat162float(w[i])));
  mx = block_all<BLOCK>(mx, part, &res, [](float a, float b) { return fmaxf(a, b); });
  // !ref nq-floor
  const float s = fmaxf(mx / 448.f, 1e-10f);
  if (threadIdx.x == 0) scale[blockIdx.x] = s;
  for (int i = threadIdx.x; i < d; i += BLOCK) {
    const float y = __bfloat162float(residual[row + i]) * rstd * __bfloat162float(w[i]);
    out[row + i] = __nv_cvt_float_to_fp8(y / s, __NV_SATFINITE, __NV_E4M3);
  }
```

`block_all` 是上面那段两级归约，把加法换成了参数。[scale 留一个下限](#nq-floor)，防止整行全 0 时除以 0。

### 2. SiLU-and-mul

```cpp title="silu_and_mul.cu：两个两个算"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// out[token, :d] = silu(in[token, :d]) * in[token, d:2d]；要求 d 为偶数
__global__ void silu_and_mul_kernel(__nv_bfloat16* __restrict__ out,       // [tokens, d]
                                    const __nv_bfloat16* __restrict__ in,  // [tokens, 2*d]
                                    int d) {
  const size_t in_off = static_cast<size_t>(blockIdx.x) * 2 * d;
  const __nv_bfloat162* gate2 = reinterpret_cast<const __nv_bfloat162*>(in + in_off);
  const __nv_bfloat162* up2 = reinterpret_cast<const __nv_bfloat162*>(in + in_off + d);
  __nv_bfloat162* out2 =
      reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(blockIdx.x) * d);
  const int d2 = d / 2;
  for (int i = threadIdx.x; i < d2; i += blockDim.x) {
    float2 g = __bfloat1622float2(gate2[i]);
    float2 u = __bfloat1622float2(up2[i]);
    float2 r;
    r.x = g.x / (1.f + __expf(-g.x)) * u.x;
    r.y = g.y / (1.f + __expf(-g.y)) * u.y;
    out2[i] = __float22bfloat162_rn(r);
  }
}

// launch：tokens 个 block；block 取 min(d/2, 1024) 向上取到 32 的倍数，d=14336 时用 1024
// silu_and_mul_kernel<<<tokens, 1024, 0, stream>>>(out, in, d);
```

`__expf` 是快速近似版的指数，相对误差约 $$2^{-21}$$，比 BF16 的 $$2^{-8}$$ 小得多，在这里可以放心用。

### 3. RoPE

一个 token 一个 block。先转 q 的所有平面，再转 k 的。

```cpp title="rope_neox.cu：原地转 q 和 k"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// q: [tokens, num_heads, head_size]; k: [tokens, num_kv_heads, head_size]（就地）
// cos_sin_cache: [max_position, rot_dim] fp32，前 rot_dim/2 为 cos，后 rot_dim/2 为 sin
// NEOX 布局：第 j 个平面是 (x[j], x[j + rot_dim/2])；rot_dim <= head_size
__global__ void rope_neox_kernel(const int64_t* __restrict__ positions,   // [tokens]
                                 __nv_bfloat16* __restrict__ q,
                                 __nv_bfloat16* __restrict__ k,
                                 const float* __restrict__ cos_sin_cache,
                                 int q_stride, int k_stride,   // 相邻 token 的距离（元素数）
                                 int num_heads, int num_kv_heads,
                                 int head_size, int rot_dim) {
  const int token = blockIdx.x;
  const int64_t pos = positions[token];
  const int half = rot_dim / 2;
  const float* cos_ptr = cos_sin_cache + pos * rot_dim;
  const float* sin_ptr = cos_ptr + half;

  // !ref rk-stride +1
  __nv_bfloat16* q_tok = q + static_cast<size_t>(token) * q_stride;
  __nv_bfloat16* k_tok = k + static_cast<size_t>(token) * k_stride;
  const int nq = num_heads * half;
  const int nk = num_kv_heads * half;

  for (int i = threadIdx.x; i < nq + nk; i += blockDim.x) {
    __nv_bfloat16* base;
    int j;
    // !ref rk-split
    if (i < nq) {
      base = q_tok + (i / half) * head_size;
      j = i % half;
    } else {
      const int t = i - nq;
      base = k_tok + (t / half) * head_size;
      j = t % half;
    }
    const float c = cos_ptr[j];
    const float s = sin_ptr[j];
    // !ref rk-read +1
    const float x = __bfloat162float(base[j]);
    const float y = __bfloat162float(base[j + half]);
    base[j] = __float2bfloat16(x * c - y * s);
    base[j + half] = __float2bfloat16(y * c + x * s);
  }
}

// launch：tokens 个 block，256 线程（Llama-3-8B：nq + nk = (32 + 8) * 64 = 2560 个平面）
// q、k 各自连续：stride 是 32 * 128 和 8 * 128
// rope_neox_kernel<<<tokens, 256, 0, stream>>>(positions, q, k, cos_sin_cache, 4096, 1024, 32, 8, 128, 128);
// q、k 是 qkv [tokens, 6144] 的切片：q = qkv，k = qkv + 4096，stride 都是 6144
// rope_neox_kernel<<<tokens, 256, 0, stream>>>(positions, qkv, qkv + 4096, cos_sin_cache, 6144, 6144, 32, 8, 128, 128);
```

[`q_stride`、`k_stride`](#rk-stride) 是相邻两个 token 隔多远，这是最容易写错的地方。QKV 是一次 GEMM 算出来的，一行 6144 个数里，前 4096 个是 q，接着 1024 个 k、1024 个 v。q 只是它的一个切片，相邻两个 token 的 q 隔着 6144，不是 4096：

| 要读 token 1 的 q | 从第几个数开始 | 那里实际是什么 |
|---|---:|---|
| 按 6144 算 | 6144 | token 1 的 q |
| 按 4096 算 | 4096 | token 0 的 **k** |

Table: q 是 qkv 的切片时，跨度取错会读到什么

没有报错，结果全错。要么像这里一样把跨度传进来（vLLM 也这样），要么先 `.contiguous()` 抄成连续的，多一次读写。

cos、sin 的表在 Python 里准备好：

```python title="准备 cos_sin_cache：前一半 cos，后一半 sin"
inv_freq = 1.0 / base ** (torch.arange(0, rot_dim, 2, device="cuda") / rot_dim)
freqs = torch.outer(torch.arange(max_pos, device="cuda").float(), inv_freq)
cos_sin_cache = torch.cat([freqs.cos(), freqs.sin()], dim=-1)   # [max_pos, rot_dim]
```

### 4. 十步接成一层

再加上前几篇的 [GEMM](/tensor-core-gemm-from-mma-to-bf16-gemm.html#六实践bf16-gemm)、[INT4 GEMV](/quantized-gemm-w4a16-fp8-and-nvfp4.html#八实践int4-gemv-与验证) 和 [attention](/attention-kernels-flashattention-and-pagedattention.html#八实现)，就能接成一层。$$T$$ 是 token 数：

| 步 | kernel | 输入 | 输出 |
|---:|---|---|---|
| 1 | 残差相加 + RMSNorm | x、残差 [T, 4096] | xn [T, 4096]，残差原地更新 |
| 2 | QKV GEMM | xn，权重 [6144, 4096] | qkv [T, 6144] |
| 3 | RoPE | positions，qkv 里的 q、k | 原地 |
| 4 | 写 KV cache | k、v，slot_mapping | 分页的 K、V cache |
| 5 | attention | q，K、V cache | o [T, 32, 128] |
| 6 | O 的 GEMM | o [T, 4096]，权重 [4096, 4096] | attn_out [T, 4096] |
| 7 | 残差相加 + RMSNorm | attn_out、残差 | xn2，残差原地更新 |
| 8 | gate、up GEMM | xn2，权重 [28672, 4096] | gu [T, 28672] |
| 9 | SiLU-and-mul | gu | h [T, 14336] |
| 10 | down GEMM | h，权重 [4096, 14336] | ffn_out [T, 4096] |

Table: Llama-3-8B 一层的 10 次发射

第 0 层没有上一层的输出，第 1 步用普通的 RMSNorm。第 10 步的结果和残差一起交给下一层的第 1 步。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个 decoder layer 的十次发射：四个 GEMM、两处 KV 读写、四个小 kernel
flowchart TB
    in["x [T,4096] 和残差 [T,4096]"]
    n1["<b>① 残差相加 + RMSNorm</b><br/>• 残差 += x<br/>• xn = 归一化(残差) · γ"]
    qkv["<b>② QKV GEMM</b><br/>• T 大：BF16 mma<br/>• T 小：INT4"]
    rope["<b>③ RoPE</b>，原地转 q、k"]
    cache["<b>④ 写 KV cache</b>"]
    attn["<b>⑤ attention</b><br/>• prefill：FlashAttention<br/>• decode：读分页的 KV"]
    og["<b>⑥ O 的 GEMM</b>"]
    n2["<b>⑦ 残差相加 + RMSNorm</b><br/>• 残差 += attn_out<br/>• xn2 = 归一化(残差) · γ"]
    gu["<b>⑧ gate、up GEMM</b>"]
    silu["<b>⑨ SiLU-and-mul</b>"]
    down["<b>⑩ down GEMM</b>"]
    out["ffn_out [T,4096]，交给下一层的 ①"]
    in --> n1 --> qkv --> rope
    rope -->|"k、v"| cache --> attn
    rope -.->|"q"| attn
    attn --> og --> n2 --> gu --> silu --> down --> out
    classDef p9 fill:#dff5e1,stroke:#1e8449
    classDef p6 fill:#fdf1d6,stroke:#b9770e
    classDef p8 fill:#dde9f7,stroke:#2e6da4
    classDef d fill:#f4f4f4,stroke:#999
    class n1,rope,silu,n2 p9
    class qkv,og,gu,down p6
    class cache,attn p8
    class in,out d
```

绿色四个是本篇的，黄色是 GEMM，蓝色是和 KV cache 打交道的两个。如果 GEMM 换成 FP8，① ⑦ ⑨ 就各自把后面 GEMM 要的量化也做掉。

### 5. 参考实现：一次只换一个

参考用 PyTorch 写，不求快，只求对。KV cache 省略，attention 直接用官方的：

```python title="layer_ref.py：一层的参考实现"
import torch
import torch.nn.functional as F

def rms_norm_ref(x, w, eps=1e-5):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)

def rope_ref(x, pos, cos_sin):              # x: [T, H, D], NEOX
    D = x.shape[-1]
    cs = cos_sin[pos]                        # [T, D]
    cos, sin = cs[:, :D // 2].unsqueeze(1), cs[:, D // 2:].unsqueeze(1)
    x1, x2 = x[..., :D // 2].float(), x[..., D // 2:].float()
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(x.dtype)

def decoder_layer_ref(h, residual, p, pos, cos_sin, n_h=32, n_kv=8, d_head=128):
    T = h.shape[0]
    residual = residual + h
    xn = rms_norm_ref(residual, p["norm1"])
    qkv = xn @ p["wqkv"].T
    q, k, v = qkv.split([n_h * d_head, n_kv * d_head, n_kv * d_head], -1)
    q = rope_ref(q.view(T, n_h, d_head), pos, cos_sin)
    k = rope_ref(k.view(T, n_kv, d_head), pos, cos_sin)
    v = v.view(T, n_kv, d_head)
    k = k.repeat_interleave(n_h // n_kv, dim=1)   # GQA 展开
    v = v.repeat_interleave(n_h // n_kv, dim=1)
    o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                                       v.transpose(0, 1)[None], is_causal=True)
    o = o[0].transpose(0, 1).reshape(T, n_h * d_head)
    attn_out = o @ p["wo"].T
    residual = residual + attn_out
    xn2 = rms_norm_ref(residual, p["norm2"])
    gu = xn2 @ p["wgu"].T
    d_ff = gu.shape[-1] // 2
    hh = F.silu(gu[:, :d_ff]) * gu[:, d_ff:]
    return hh @ p["wd"].T, residual
```

替换的顺序：

1. 先换残差相加 + RMSNorm、SiLU、RoPE，GEMM 和 attention 仍用 PyTorch。
2. 对上了再换 GEMM，最后换 attention。
3. 换成 INT4 GEMM 时，参考的权重也要换成还原后的 `W_hat`。

一次只换一个，错了就知道是谁。十个一起换，只能看到最后的输出不对。

## 七、验收：时间花在哪

### 1. nsys：prefill 和 decode 两条时间线

先给每个阶段打标记，预热之后再开始采：

```python title="run_layer.py：给各阶段打 NVTX 标记"
layer = build_decoder_layer()          # 上一章拼好的一层
x = torch.randn(8192, 4096, dtype=torch.bfloat16, device="cuda")

for _ in range(5):                     # 预热：编译、cuBLAS 初始化、显存池
    layer(x)
torch.cuda.synchronize()

nvtx = torch.cuda.nvtx.range
torch.cuda.profiler.start()            # 从这里开始采
with nvtx("decoder_layer"):
    with nvtx("attn_norm"):  h = layer.attn_norm(x)
    with nvtx("qkv_proj"):   qkv = layer.qkv_proj(h)
    with nvtx("rope"):       q, k, v = layer.apply_rope(qkv)
    with nvtx("attention"):  o = layer.attention(q, k, v)
    with nvtx("o_proj_add_norm"): h2, resid = layer.o_proj_add_norm(o, x)
    with nvtx("mlp"):        y = layer.mlp(h2)
torch.cuda.synchronize()
torch.cuda.profiler.stop()
```

```bash title="采集并打印两张汇总表"
nsys profile -t cuda,nvtx,osrt \
     --capture-range=cudaProfilerApi --capture-range-end=stop \
     -o layer --force-overwrite true python run_layer.py

nsys stats --report cuda_gpu_kern_sum layer.nsys-rep   # 按 kernel
nsys stats --report nvtx_kern_sum layer.nsys-rep       # 按上面的标记
```

汇总表和第二章的下界放在一起看：

- **前几行占多少。** GEMM 和 attention 加起来占 85% 以上，就先优化它们，小 kernel 合并得再好，也只能从剩下的 15% 里省。
- **每个 kernel 是下界的几倍。** 倍数最大的，下一步拿去开 ncu。

再打开时间线，看 kernel 之间。同一层，两种输入，样子完全不同：

![prefill、decode、decode 加 CUDA graph 三种情况的 CPU 与 GPU 时间线（示意，非实测）](/img/in-post/fused-and-moe-kernels-nsys-timeline.svg)

- **prefill**：每个 kernel 几百微秒，CPU 早早把活排好，GPU 一个接一个。时间在 kernel 里面，去看 ncu。
- **decode**：每个 kernel 只有几微秒，Python 准备一次发射要几十微秒，GPU 大半时间空着。这时把 kernel 改得再快也没用。
- **decode 加 CUDA graph**：把一整串发射录下来，一次重放，空隙就小了。发射的次数越少越好，这是合并小 kernel 在 decode 里的好处。

其他几种空隙的来源，见[《剖析》](/kernel-profiling-from-lower-bound-to-ncu.html#3-空隙从哪来)的表。

### 2. ncu：到头了的报告长什么样

拿残差相加 + RMSNorm 的向量化版看：8192 行，每行一个 block，256 线程，每次搬 16 字节。做对了，ncu 的报告大致是这样：

| ncu 的哪一节 | 指标 | 应该在 | 怎么理解 |
|---|---|---|---|
| Speed of Light | Duration | 150–180 µs | 下界是 134 µs |
| ^^ | Memory Throughput | 75%–90% | 带宽快用满了 |
| ^^ | Compute (SM) Throughput | 10%–25% | 算力闲着，本来就不需要 |
| Memory Workload | 显存读 + 写 | 约 268 MB | 和自己算的字节数一致，没有多搬 |
| ^^ | Sectors/Req | 16 | 一条读指令搬 512 字节，已是最大 |
| ^^ | L2 Hit Rate | 30%–55% | 第二遍命中，第一遍不命中 |
| ^^ | 共享内存 bank conflict | 接近 0 | 只有归约那几十个字节走共享内存 |
| Warp State | long scoreboard | 55%–75% | 在等显存，而显存确实忙着 |
| ^^ | barrier | 5%–15% | 归约前后的两次同步 |
| Occupancy | Theoretical | 100% | 256 线程 × 8 个 block |
| ^^ | Achieved | 70%–90% | 8192 行分给 864 个位置，约 9.5 轮，尾部很小 |

Table: 残差相加 + RMSNorm 做对了时，ncu 各项的大致范围（按字节数和硬件参数推算，不是实测）

这份报告的意思是**没有什么可改的**了。剩下的一两成花在显存读写切换、行尾的归约同步，和 kernel 的启动收尾上。

再看一个有问题的版本：每次只搬 2 字节，一个 block 128 线程，又多占了共享内存，一个 SM 只放得下 3 个 block。

| | 做对了 | 有问题 |
|---|---:|---:|
| 每条读指令搬多少 | 512 B | 64 B |
| 占用率上限 | 100% | 19% |
| 同时在飞的读 | 7 MB | 0.17 MB |
| Memory Throughput | 约 80% | **约 14%** |
| Compute Throughput | 约 15% | 很低 |
| long scoreboard | 约 65% | 约 70% |

Table: 同一个 kernel 两种写法的 ncu 数字（推算）

**最后一行几乎一样。** 两个版本的 warp 大部分时间都在等显存，区别在于显存忙不忙。A100 要跑满带宽，路上得有 [1.2 MB](/memory-coalescing-and-elementwise-kernels.html#1-要多少字节在飞littles-law) 的读。右边只有 0.17 MB，显存大半时间闲着。所以先看带宽用了多少，再看在等什么。

## 八、本文小结

### 1. 执行全貌回顾

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：一层里数据怎样流动：哪些结果留在芯片上，哪些写回显存
flowchart TB
    subgraph SA["attention 子层"]
        direction TB
        A1["<b>残差相加 + RMSNorm（+ 量化）</b><br/>残差写回，归一化结果给 GEMM"]
        A2["<b>QKV GEMM</b>"]
        A3["<b>RoPE，写 KV</b><br/>原地转 q、k，再按 slot 拷进 cache"]
        A4["<b>attention，O 的 GEMM</b>"]
        A1 --> A2 --> A3 --> A4
    end
    subgraph SF["FFN 子层"]
        direction TB
        F1["<b>残差相加 + RMSNorm（+ 量化）</b>"]
        F2["<b>dense</b><br/>• GEMM<br/>• SiLU-and-mul<br/>• GEMM"]
        F3["<b>MoE</b><br/>• 选专家，按专家排队、补齐<br/>• 分组 GEMM，SiLU，分组 GEMM<br/>• 按 token 加起来"]
        F1 -->|"普通 FFN"| F2
        F1 -->|"换成 MoE"| F3
    end
    A4 -->|"attn_out"| F1
    F2 -->|"ffn_out"| N["下一层"]
    F3 -->|"ffn_out"| N
```

| 对象 | 谁写 | 存在哪里 | 活多久 |
|---|---|---|---|
| 残差 | 每个子层开头 | 显存，原地更新 | 从第一层到最后一层 |
| 归一化的结果 | RMSNorm | 显存；和量化合并后只在寄存器 | 到这个子层的 GEMM 结束 |
| q | QKV GEMM，RoPE 原地改 | 显存 | 到 attention 结束 |
| k、v | 写 KV 的 kernel | 分页 KV cache | 到这个请求结束 |
| gate、up | GEMM | 显存 | 到 SiLU-and-mul 结束 |
| `cos_sin_cache` | 启动时算好 | 显存 | 整个服务期间 |
| `sorted_token_ids`、`expert_ids` | `moe_align_block_size` | 显存 | 这一层的两次分组 GEMM |

Table: 一层前向里各对象的产生者、存放位置与寿命

### 2. 要点回顾

- **小 kernel 的时间就是字节数除以带宽**。单个写好之后，再快只能靠少搬。
- **中间结果没有别人要用，合并才省得多**。残差相加、RMSNorm、量化合起来，13 B 变 7 B。
- **GEMM 越快，合并越值**。A100 的 BF16 prefill 只快 2%，H100 的 FP8 快 13%。
- **decode 合并省的是发射次数**，字节本来就可以忽略。
- **RoPE 和写 KV 错在下标上**：配对方式、相邻 token 隔多远、块内第几行。
- **MoE 卡在读权重上**。每个专家只有 $$Tk/E$$ 行，还要补齐、还分得不均。
- **两个 kernel 都在等显存，不代表一样好**。先看带宽用了多少。

### 3. 速查表

| kernel | 每个元素读写 | 主要看什么 |
|---|---|---|
| 残差相加 + RMSNorm | 8 B | 平方和用舍入后的值；第二遍重读命中 L2 |
| 再加 FP8 量化 | 7 B | 三遍；scale 用 BF16 舍入后的值算 |
| SiLU-and-mul | 6 B（每个输出） | 一次搬 16 字节；哪一半先激活 |
| RoPE | 4 B | NEOX 还是 GPT-J；跨度；先读完再写 |
| 写 KV | 每 token 每层读写各 4 KiB | slot 为 −1 要跳过；布局和读的一方一致 |
| `moe_align_block_size` | 很少 | 补齐多少行；补位的编号是总数 |
| 分组 GEMM | 主要是权重 | 每个专家几行；补齐后几行 |

Table: 本篇各 kernel 的字节数与检查点（BF16，Llama-3-8B）

| 出现什么 | 先查什么 |
|---|---|
| 输出乱码，但没报错 | RoPE 的配对方式；q、k 的跨度 |
| 只有长 prompt 或多条请求时出错 | slot 换算；读写两边的布局 |
| 融合后和分开的结果差一点点 | 平方和、scale 是不是用了没舍入的值 |
| 打开手写 kernel 后反而慢 | 融合规则有没有命中，不然 Inductor 也融不进去 |
| MoE 小 batch 时算力利用率很低 | 正常，卡在读权重上；加大 batch 或量化 |

Table: 小 kernel 与 MoE 的常见问题

到这里，一层里的每个 kernel 都写过了，也能和 PyTorch 对上。但「对上了」要比到什么程度，「快了 4%」是真快还是抖动，还没有讲。下一篇[《测试与 benchmark——证明一个 kernel 又对又快》](/testing-and-benchmarking-a-kernel.html)讲怎样证明。

## 九、自测

1. 残差相加和 RMSNorm 合并，为什么只从 10 B 降到 8 B，而不是更多？

   <details markdown="1"><summary>答案</summary>

   新残差下一个子层还要用，必须写回显存，省不掉。省下的只有 RMSNorm 再把它读回来的 2 B。归一化的结果是 GEMM 的输入，也要写。

   如果后面还接量化，归一化的结果就不用以 BF16 写出再读回，又省 4 B，13 B 变 7 B。

   </details>

2. 同样的合并，为什么在 H100 的 FP8 上快 13%，在 A100 的 BF16 上只快 2%？

   <details markdown="1"><summary>答案</summary>

   A100 上 GEMM 和 attention 要 13.2 ms，小 kernel 只有 1 ms。

   H100 用 FP8 后，这部分降到 2.4 ms，带宽却只多了 1.7 倍，还多出几次量化。小 kernel 分开写要 0.82 ms，占四分之一，合并省下一半就很可观。

   </details>

3. RoPE 原地更新时，下面两行有什么问题？`x[j] = x[j]*c - x[j+h]*s; x[j+h] = x[j+h]*c + x[j]*s;`

   <details markdown="1"><summary>答案</summary>

   第二行读到的 `x[j]` 已经是转过的新值。要先把两个数都读进变量，再写。

   用 (3, 4) 转 90 度试：第一行得 −4，第二行变成 $$4 \times 0 + (-4) \times 1 = -4$$，正确值是 3。

   </details>

4. 10 个 token，每个选 2 个专家，共 4 个专家，每个 tile 8 行。计数是 11、6、3、0。补齐后一共多少行、几个 tile？

   <details markdown="1"><summary>答案</summary>

   补齐后是 16、8、8、0，一共 32 行，4 个 tile。真正的行数是 20，多算了 60%。没有 token 的专家不占 tile。

   </details>

5. DeepSeek-V3 是 256 选 8。A100 上 BF16，一批要多少个 token，每个专家的矩阵乘才大致卡到算力上？

   <details markdown="1"><summary>答案</summary>

   每个专家的行数是 $$T \times 8 \div 256 = T/32$$，要达到拐点 156，$$T \approx 5000$$。这是按平均分配算的；冷门专家要更多。dense FFN 只要 156 个。

   </details>

6. 两个 kernel 的 long scoreboard 都是 70%。怎样判断哪个还能改？

   <details markdown="1"><summary>答案</summary>

   看带宽用了多少。已经 80% 以上，等显存是正常的，单个 kernel 到头了，只能靠合并少搬字节。

   只有百分之十几，说明在飞的读太少，显存也闲着。加大每次搬的字节、提高占用率，还能快好几倍。

   </details>

[^q0]: 看 GEMM 有多快。Llama-3-8B 一层 prefill 8192 个 token，按下界算：A100 用 BF16 时，GEMM 和 attention 要 13.2 ms，小 kernel 合并后从 1.04 ms 降到 0.74 ms，整层只快 **2%**；H100 用 FP8 时，前者只要 2.4 ms，小 kernel 从 0.82 ms 降到 0.42 ms，整层快 **13%**。省下的都是中间结果写回显存再读回来的字节，残差相加、RMSNorm、量化合起来从每元素 13 B 降到 7 B。decode 时字节可以忽略，省的是发射次数。详见[第三章](#三融合省的是往返显存)。
[^q1]: 每个 token 只走 $$k$$ 个专家，每份权重平均只有 $$Tk/E$$ 行输入来分摊，矩阵乘卡在读权重上。DeepSeek-V3 要约 5000 个 token 一批才能卡到算力，dense 只要 156 个。另外每个专家的行数要补齐到整数个 tile，补的行也照样算；专家有热有冷，tile 分不匀，SM 会空等。详见[第五章](#5-为什么难跑满)。
