---
layout: post
series: operator-development
title: "算子开发（01）：算子的实现路线"
subtitle: "Operator Implementation Routes: Composing Primitives, Hand-Written Kernels, External Libraries, and How They Fuse"
tags: [Operator, Kernel, vLLM, PyTorch, Inductor, FlashInfer, AI-Infra]
catalog: true
updated: 2027-01-02
date: 2026-08-18
---

> **说明**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《算子开发：从一个 kernel 到接进训练与推理引擎》](/operator-development-from-kernel-to-engine.html)的总纲讲的是**怎么接**：一个算子怎样被引擎选中、调到。这一篇讲**怎么实现**：手里有一段计算，怎样得到一个能在 GPU 上跑、又跑得快的 [kernel](# "tip: 在 GPU 上由成千上万个线程并行执行的一个函数。CPU 每调用一次叫一次启动（launch）。")。

要回答两个问题：

1. **kernel 从哪来？** 有三条路线：用 PyTorch 原语拼、自己手写、调外部库；
2. **怎样和前后的算子融合？** 融合指把相邻的几步放进同一个 kernel，中间结果不用写回显存再读出来。有三种办法：交给编译器、在编译图上按模式替换、在模型代码里直接调融合算子。

后面各篇讲低比特线性层、attention 后端、MoE 层「现有几种实现各是怎么做的」时，用的就是这些名字。

例子保持最小：Llama 解码层里带残差的那次归一化，并假设模型是 FP8 静态量化的（激活用一个 per-tensor 的 scale；FP8 和 scale 是什么，第二章第 4 节讲）：

```python title="vllm/model_executor/models/llama.py：LlamaDecoderLayer.forward 里带残差的归一化（v0.35.0，节选）"
hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
hidden_states = self.mlp(hidden_states)
```

第一行做两件事：`residual = hidden_states + residual`，再对和做 RMSNorm（均方根归一化：每一行除以这一行的均方根，再逐维乘一个可学习的 `weight`；公式和手算在[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#二rmsnorm-算什么)）。第二行的 `mlp` 第一步是 `gate_up_proj` 这个 FP8 线性层，它要先把输入量化成 FP8 才能做矩阵乘。所以从 bf16 的 `hidden_states` 到 FP8 的矩阵乘输入，中间是三步逐元素或按行的计算：**加残差、RMSNorm、量化**。全文都用这三步做例子，手算时把一行缩到四个数。本文的核心问题是：

> **同一段计算有哪几种做法，各在什么时候选？[^q0] 相邻的几步由谁合进一个 kernel，三种办法各要交什么？[^q1] 手写的 kernel 单独跑更快，为什么 vLLM 开了编译反而默认不用它？[^q2]**

同一块 H100 上，vLLM v0.35.0 对这三步的默认做法有两种，取决于开不开编译：

- **开编译**（默认，优化档位 `-O2`）：引擎启动时用 `torch.compile` 把模型编译一遍，之后每一步跑编译出来的 kernel。这三步用的是原语写的代码，由编译器 [Inductor](# "tip: torch.compile 的默认后端编译器：拿到 PyTorch 原语组成的计算图，把能合并的操作合成少数几个 kernel，在 GPU 上生成 Triton 代码。") 融合成一个 [Triton](# "tip: OpenAI 开源的 GPU kernel 语言，用 Python 写，以一块数据（tile）为单位编程，首次调用时编译成 GPU 机器码。") kernel；
- **不开编译**（部署者加 `--enforce-eager` 或 `-O0`）：模型按 PyTorch 的 eager 方式逐个算子执行。这三步用的是手写的 CUDA kernel。

为什么开了编译反而不用手写的 kernel？原因是下面这句话，完整的账在[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#六什么时候选哪种实现)里算：

> **手写 kernel 比编译器生成的快，只在它单独跑的时候成立。一个不透明的手写 kernel 会挡住编译器的跨算子融合，所以「快不快」要放到整张图上算。**

**不透明**是说：编译器只知道一个手写 kernel 的输入输出形状，看不到它里面算什么，所以没法把它和前后的计算合进一个 kernel，只能原样调用它。编译器是从算子的 Fake 实现知道形状的，见[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#5-fake-实现编译时只推形状)。

## 一、总览

前两章各回答一个问题：第二章看一个 kernel 从哪来，第三章看它怎样和前后的算子合在一起。两个问题的答案可以自由组合，所以第四章把它们放进一张表，再给出一段计算怎么选的判断。算子和 kernel 这两个词，在[第二章第 1 节](#1-什么是算子什么是-kernel)先说清楚。

有三件事不在这一篇。kernel 写好之后怎样接进 PyTorch 和 vLLM，在[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html)；用哪种语言写，在 GPU Kernel 工程系列的[《Kernel DSL 的版图》](/kernel-dsl-landscape-one-gemm-nine-ways.html)；接进去以后运行时还要付哪些代价，在[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一个 kernel 从哪来，怎样和前后的算子融合，一段计算怎么选
flowchart TB
    C2["<b>三条实现路线：一个 kernel 从哪来（第二章）</b><br/>• 先分清算子和 kernel，再讲为什么只数读写的字节<br/>• 原语组合：参考实现本身就能跑<br/>• 直接手写：在一个 kernel 里做完三步<br/>• 调外部库：只写一层封装"]
    C3["<b>和前后的算子融合：少读写几遍显存（第三章）</b><br/>• 编译器自动融合：Inductor 把原语合成一个 kernel<br/>• 图上按模式替换：认出子图，换成手写的融合 kernel<br/>• 在模型代码里直接调融合算子"]
    C4["<b>一段计算怎么选（第四章）</b><br/>• 三条路线 × 三种融合办法的组合表<br/>• 融合交给编译器，还是写进模型代码<br/>• 判断图：从一段计算走到一种做法<br/>• 边界：把整个模型导出给图编译器"]
    C2 -- "单个 kernel 有了，和前后的算子还能不能合" --> C3
    C3 -- "两件事都见过，每一段计算怎么定" --> C4
    classDef route fill:#fff3e0,stroke:#b45309
    classDef pick fill:#e3f2fd,stroke:#1565c0
    class C2,C3 route
    class C4 pick
```

**说明**：

- **[三条实现路线（第二章）](#二三条实现路线)**：原语组合用后端已有的 kernel，直接手写是自己写，调外部库是用别人写好的。同一个例子把三条各走一遍，看每条要交什么、输出差在哪；
- **[和前后的算子融合（第三章）](#三和前后的算子融合)**：前一种由编译器生成融合 kernel，后两种用已经写好的融合 kernel，区别在由谁把它换进来；
- **[一段计算怎么选（第四章）](#四一段计算怎么选)**：先比 kernel 数、读写量和代价，再按「耗时由什么决定、开不开编译、库里有没有」走到一种做法。

| 章节 | 标题 | 内容 |
|---|---|---|
| 二 | 三条实现路线 | 什么是算子，什么是 kernel；两个问题；GPU 怎样执行一个 kernel，为什么数字节；例子的场景与手算；原语组合；直接手写；调外部库 |
| 三 | 和前后的算子融合 | 编译器自动融合；图上按模式替换与 `FUSED_OPS` 表；在模型代码里直接调与 `maybe_fused_act_quant`；三种办法对比 |
| 四 | 一段计算怎么选 | 路线与融合办法的组合；融合交给编译器还是写进模型代码；判断图；整模型导出的边界 |

表：本文的章节安排

## 二、三条实现路线

本章用「加残差、RMSNorm、量化成 FP8」三步把三条路线各走一遍。三步的语义由只用 PyTorch 原语写的参考实现给出，别的做法都要和它对得上。

### 1. 什么是算子，什么是 kernel

**算子**（operator）说的是**算什么**：有名字、有输入输出、有计算规则。例如 RMSNorm 这个算子，规则是每个数除以这一行的均方根，再乘权重。输入 `[1, 2, 3, 4]`，均方根约 2.739，权重全取 1 时输出约 `[0.365, 0.730, 1.095, 1.461]`。用什么硬件、分几步算，都不改变这个结果的定义。

**kernel** 说的是**在某种硬件上怎么算**：一段真正执行计算的程序。本系列不特别说明时指 GPU kernel，也就是由 CPU 启动、由成千上万个 GPU 线程同时执行的一个函数。CPU 上做计算的函数也叫 kernel，例如 oneDNN 里的矩阵乘。

两者不是一一对应的，两个方向都可以是一对多：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：算子和 kernel 不是一一对应：一个算子可以有多种实现，一个 kernel 也可以做完几个算子
flowchart TB
    subgraph ONE["一个算子，多种实现"]
        direction TB
        OP["<b>算子 RMSNorm</b><br/>• 输入一行数和权重<br/>• 每个数除以均方根，再乘权重"]
        K8["<b>用 PyTorch 原语拼</b><br/>• 平方、求均值、乘系数……<br/>• 逐个执行，启动 8 个 kernel"]
        K1["<b>手写一个 CUDA kernel</b><br/>• rms_norm<br/>• 启动 1 个 kernel"]
        OP --> K8
        OP --> K1
    end
    subgraph MANY["几个算子，一个 kernel"]
        direction TB
        A["<b>算子：加残差</b>"]
        N["<b>算子：RMSNorm</b>"]
        Q["<b>算子：量化成 FP8</b>"]
        F["<b>一个融合 kernel</b><br/>• fused_add_rms_norm_static_fp8_quant<br/>• 三步一次做完，启动 1 个 kernel"]
        A --> F
        N --> F
        Q --> F
    end
    ONE ~~~ MANY
    classDef op fill:#e3f2fd,stroke:#1565c0
    classDef k fill:#fff3e0,stroke:#b45309
    class OP,A,N,Q op
    class K8,K1,F k
```

**说明**（蓝色是算子，橙色是 kernel）：

- **一个算子可以有多种实现**：结果要对得上，快慢可以差很多。「三条实现路线」讲的就是这些实现从哪来；
- **一个 kernel 可以做完几个算子**：这就是融合，[第三章](#三和前后的算子融合)讲；
- **原语也是算子**：指 PyTorch 自带的基础算子，如 `add`、`pow`、`mean`，各有现成的 kernel。大一点的算子可以用它们拼出来；
- **有的算子不启动 kernel**：例如 `view` 只改形状信息，不碰数据。

> [!NOTE] PyTorch 的 Dispatcher 说的 kernel 是另一个意思
>
> Dispatcher 是 PyTorch 里按设备等条件挑选实现的部件。它说「选中一个 kernel」，指的是选中表里注册的一个 C++ 函数，这个函数可能再去启动一个或几个 GPU kernel，也可能一个都不启动。本文的 kernel 都指真正做计算的那段程序。

### 2. 两个问题：kernel 从哪来，怎样和前后的算子融合

给一段计算找实现，要先后回答两个问题。第一个是 **kernel 从哪来**，答案就是三条实现路线：

| 实现路线 | kernel 从哪来 | 自己要写什么 |
|---|---|---|
| 原语组合 | PyTorch 后端已有的原语 kernel | 一段 PyTorch 代码 |
| 直接手写 | 自己写 | kernel、Python 入口、对拍测试 |
| 调外部库 | 库的维护者写 | 一层封装、版本钉、能力声明 |

Table: 三条实现路线

第二个是**怎样和前后的算子融合**，也就是把相邻几步合进一个 kernel，少读写几遍显存：

| 融合办法 | 适用于哪条路线的实现 | 融合后的 kernel 从哪来 |
|---|---|---|
| 不融合 | 三条都可以 | 各跑各的 |
| 编译器自动融合 | 原语组合 | 编译器生成 |
| 图上按模式替换 | 手写的或库里的融合 kernel | 已经写好，由一个 pass 换进编译图 |
| 模型代码里直接调 | 手写的或库里的融合 kernel | 已经写好，由模型代码调用 |

Table: 和前后算子融合的办法

**说明**：

- **编译器自动融合不算第四条实现路线**：写算子的人交出的还是那份原语代码，开不开编译是部署时的开关。kernel 确实由编译器新生成，但那是融合的结果；
- **图上按模式替换也不算**：它自己不产出 kernel，只是把已有的融合 kernel 接进编译图；
- **直接手写和调外部库，看 kernel 由谁写、谁维护**，不看 Python 里怎么调。`_C.rms_norm` 在 Python 里也是一次函数调用，但 kernel 在 vLLM 自己的 `csrc/` 里，算直接手写；`from flashinfer import …` 调的 kernel 由 FlashInfer 维护，算调外部库。库里的 kernel 多半也是人手写的，只是写的人不是你；
- 本章的三条路线先不管融合，只看一段计算自己怎么实现；融合在[第三章](#三和前后的算子融合)。

### 3. GPU 怎样执行一个 kernel，为什么只数读写的字节

后面比较各种做法时，只数两样：启动了几个 kernel，读写了多少字节显存。这一节说明原因。

#### 3.1 线程怎样分组，数据放在哪

一次 kernel 启动开出一个 **grid**。grid 由若干**线程块**（block）组成，每个 block 里有几十到上千个线程：

- 同一个 block 的线程跑在同一个 SM（流式多处理器）上，能通过共享内存交换数据，并用 `__syncthreads()` 互相等；
- 不同 block 之间没有便宜的办法互相等，只能各算各的。

所以按行归一化的 kernel 都是「一行交给一个 block」：一行之内要汇总，行与行互不相干。

数据可以放在下面几层，越往下越大、越慢：

| 存储 | 谁能看见 | H100 的容量 | 带宽 |
|---|---|---|---|
| 寄存器 | 一个线程私有 | 每个 SM 256 KiB | 片上，最快 |
| 共享内存（`__shared__`） | 同一个 block 的线程 | 每个 SM 最多 228 KB | 片上，比 HBM 高一个数量级 |
| L2 缓存 | 整卡 | 50 MB | 片上，硬件自动缓存 |
| HBM（显存） | 整卡，CPU 拷进拷出也在这里 | 80 GB | 约 3.35 TB/s（读写合计） |

Table: H100 的存储层次（量级）

一个 kernel 结束，寄存器和共享内存里的东西就没了，要交给下一个 kernel 的结果只能写回 HBM。**融合省的就是这一写一读**：几步合在一个 kernel 里，中间结果留在寄存器和共享内存里。

grid、block、thread 的细节见 GPU Kernel 工程系列的[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html#三线程层级gridblockthread)，共享内存与 block 内同步见[《按行归约（上）——共享内存与 reduction》](/row-wise-reduction-shared-memory.html#三共享内存跨-warp-交换数据)。

#### 3.2 算得慢，还是搬得慢

一段计算的耗时，看它更受算力限制还是更受显存带宽限制。衡量的是**算术强度**：每读写 1 字节做几次浮点运算（FLOP/B）。

GPU 自己也有一个比值：峰值算力 ÷ 显存带宽。H100 SXM 不用 Tensor Core 的 fp32 约 67 TFLOPS，HBM 约 3.35 TB/s，两者相除约 20 FLOP/B。算术强度低于这个数，算力就闲着等数据，耗时约等于「搬的字节 ÷ 带宽」，这叫**带宽受限**（memory-bound）；高于这个数，耗时由运算量决定。

本文的三步每个元素只做 8 次左右浮点运算，却要搬几个到几十个字节，算术强度在 1 FLOP/B 上下，远低于 20。所以这段计算的快慢几乎只取决于搬多少字节。decode 的输入小，kernel 启动本身的开销也要算，这一项用 kernel 个数来看。矩阵乘、attention 是另一类，它们由运算量决定，第四章选做法时会先分清这一点。

模型的完整讲法见[《GPU 为什么这样设计——硬件结构与 Roofline》](/gpu-architecture-and-roofline.html#六roofline-与硬件代际)，融合为什么只省字节见[《融合与 MoE——GEMM 之外的 kernel》](/fused-and-moe-kernels.html#三融合省的是往返显存)。

### 4. 例子：加残差、RMSNorm、量化三步

后面三节都用同一个例子。这一节先讲清场景，再把三步在四个数上算一遍。

**场景**：Llama 3 8B（`hidden_size` 4096，32 层，`rms_norm_eps` 1e-5）的 FP8 静态量化版本，跑在一块 H100 上。decode（推理引擎每一步给每个请求生成 1 个 token 的阶段）一步有 64 个请求，每个请求 1 个 token 进模型，所以 `hidden_states` 和 `residual` 都是 `[64, 4096]` 的 bf16，各占 64 × 4096 × 2 B = 512 KiB；prefill（一次处理整段提示词的阶段）一个 8192 token 的 batch 时是 `[8192, 4096]`，各占 64 MiB。下文用 T 表示这一步的 token 数。

**FP8 和静态 scale**：FP8 是 8 位浮点数。H100 的 Tensor Core（GPU 上专做矩阵乘的单元）能直接算 FP8 × FP8 的矩阵乘，读的字节是 bf16 的一半，所以 FP8 模型的线性层要求输入也是 FP8。vLLM 用的 `float8_e4m3fn` 格式有 1 位符号、4 位指数、3 位尾数，最大只能表示 448，而且数越大越稀：64 到 128 之间每隔 8 才有一个可表示数，256 到 448 之间每隔 32 一个。所以 bf16 的激活不能直接转，要先除以一个 scale，把数值压到 ±448 以内再转；矩阵乘之后再乘回 scale。「静态 per-tensor」指整个激活张量共用一个 scale，而且这个 scale 是离线用样本数据标定好、存在权重文件里的常数，运行时不用再算（第 4 节有三种量化粒度的对比图）。

**手算一行**：一行只有 4 个数：`x` = [0, 1, 2, 3]，`residual` = [1, 1, 1, 1]，`weight` = [1, 0.5, 1.7, 1]（bf16 存不下 1.7，存成 1.703125），scale 取 0.004。加完残差正好是[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#2-四个数手算一遍)里手算的那一行 [1, 2, 3, 4]，`weight` 也相同，归一化的中间结果可以直接对照。下图每一步的数值都在 PyTorch 2.2.2（CPU）上按参考实现算过：

![加残差、RMSNorm、静态 FP8 量化在一行 4 个数上的逐步结果](/img/in-post/operator-implementation-routes-toy-three-steps.svg)

**说明**：

- 加残差得到的和 [1, 2, 3, 4] 有两个去处：交给 RMSNorm，同时作为新的 `residual` 传给下一层。所以这一段有两个输出；
- RMSNorm 里唯一要看整行的是求平方的均值 7.5，其余都是逐个元素算。这种把一行的许多数合成一个数的操作叫**规约**（reduction），求和、求最大值、求均值都是。RMSNorm 的公式见[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#1-公式与一行的循环)；
- 第三个数 1.85938 乘 250 是 464.8，超过 448，被截成 448：标定 scale 时见过的最大值是 448 × 0.004 = 1.792，这一行比它大。转成 FP8 后，矩阵乘看到的这一行相当于 [0.352, 0.352, 1.792, 1.408]（每个数乘回 0.004）；
- 三步里只有第二步要看整行，第一步和第三步都只看自己那个元素。所以**三步可以合进一个「一行交给一组线程」的 kernel**，至于由谁、在什么时候把它们合起来，是第三章的内容。

### 5. 原语组合：参考实现本身就能跑

原语组合是只用 PyTorch 原语写，不写任何 kernel。

#### 5.1 三步的参考实现

前两步在 `vllm/ir/ops/layernorm.py`：

```python title="vllm/ir/ops/layernorm.py：fused_add_rms_norm 的参考实现（v0.35.0，节选）"
@register_op(allow_inplace=True)
def fused_add_rms_norm(x, x_residual, weight, epsilon, variance_size=None):
    orig_dtype = x.dtype
    x = x.to(torch.float32)
    # !ref add +1
    x = x + x_residual.to(torch.float32)
    x_residual = x.to(orig_dtype)
    # !ref norm +4
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + epsilon)
    if weight is not None:
        x = x.to(weight.dtype) * weight
    return x.to(orig_dtype), x_residual
```

节选去掉了类型注解和 `variance_size` 的分支。量化那一步也有一个原语版本，在 `QuantFP8.forward_native` 里：

```python title="vllm/model_executor/layers/quantization/input_quant_fp8.py：QuantFP8.forward_native 的静态量化分支（v0.35.0，节选）"
# !ref q-scale +3
out = (
    x.to(torch.float32)
    * group_broadcast(scale.to(torch.float32), x.shape[-2:]).reciprocal()
)
# !ref q-cast
out = out.clamp(_FP8_MIN, _FP8_MAX).to(_FP8_DTYPE)
```

**说明**：

- [加残差](#add)、[归一化](#norm)、[乘 scale 的倒数](#q-scale)、[截断并转成 FP8](#q-cast)，每一行都是一两个 PyTorch 原语；
- `_FP8_MIN`、`_FP8_MAX` 是 ±448，`_FP8_DTYPE` 在 NVIDIA GPU 上是 `torch.float8_e4m3fn`；
- 这份参考实现就是 vLLM 里名叫 `native` 的那个实现，也是其他实现的对拍基准（[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#六测试与验收)）。

#### 5.2 量化的 scale 有三种粒度

上面代码里的 `group_broadcast` 把 scale 扩展成能和 `x` 逐元素相乘的形状：静态 per-tensor 的 scale 只有一个数，不用扩展；按组量化时每组一个 scale，要先沿组内方向复制。三种粒度的 scale 形状如下：

![三种 FP8 量化粒度的 scale 形状](/img/in-post/operator-implementation-routes-quant-granularity.svg)

**说明**：

- 颜色相同的元素共用一个 scale。粒度越细，每个 scale 管的数越少，截断和舍入的误差越小，代价是 scale 要在运行时算（「动态」）、要多存；
- 本文的例子是最左边那种：一个离线标定的数，量化就是「乘它的倒数、截断、转 FP8」三个逐元素操作；
- 动态 per-token 和 per-group 要先求每行或每组的绝对值最大值，再除以 448 得到 scale，这一步本身是一次规约。[块量化模型](/stateless-operators-rmsnorm-activation-and-rope.html#3-例外单点快得多时打开-customop-再用融合-pass-补回来)用的是最右边那种。

#### 5.3 不融合时要读写多少

eager 模式是不开编译时 PyTorch 的执行方式：Python 每调用一个原语，就立刻启动一个 kernel，算出一个完整的结果张量写进显存，下一个原语再从显存读回来。这样把中间结果整块写出去，叫**物化**（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html#1-从-eager-到图)）。

> [!TIP] 术语：物化与融合
>
> **物化**的英文是 materialization，形容词 materialized，例如 materialized tensor。它指把一个本来只是中间结果的值完整算出来、分配一块显存写进去，变成一个实实在在的张量。
>
> 和它相对的是**融合**（fusion）：几步合进一个 kernel，中间结果只在寄存器或共享内存里停留，不物化到显存。eager 模式下每个原语都物化一次输出，所以显存读写量大。
>
> 惰性求值（lazy evaluation）是另一回事：先记下要做的运算，等真正需要结果时再执行。推迟执行给了编译器融合的机会，但推迟本身不保证中间结果不物化。

把两段参考实现接起来、在 T = 64（64 个 token）的输入上执行一遍，用 PyTorch 的 `TorchDispatchMode`（能截获每一次 ATen 原语调用的钩子；ATen 是 PyTorch 的 C++ 算子库）记下实际调用的原语，在 PyTorch 2.2.2（CPU）上得到 16 次调用。按每个张量读或写一次计 HBM 流量，`[T, 1]` 和 `[1]` 的小张量忽略：

| # | ATen 原语 | 输出 | 每元素读 + 写（B） |
|---:|---|---|---:|
| 1 | `_to_copy`（x 转 fp32） | `[64, 4096]` fp32 | 2 + 4 |
| 2 | `_to_copy`（residual 转 fp32） | `[64, 4096]` fp32 | 2 + 4 |
| 3 | `add`（加残差） | `[64, 4096]` fp32 | 8 + 4 |
| 4 | `_to_copy`（和转 bf16，新 residual） | `[64, 4096]` bf16 | 4 + 2 |
| 5 | `pow` | `[64, 4096]` fp32 | 4 + 4 |
| 6 | `mean` | `[64, 1]` fp32 | 4 + 0 |
| 7 | `add`（加 epsilon） | `[64, 1]` fp32 | 0 |
| 8 | `rsqrt` | `[64, 1]` fp32 | 0 |
| 9 | `mul`（乘系数） | `[64, 4096]` fp32 | 4 + 4 |
| 10 | `_to_copy`（转 bf16） | `[64, 4096]` bf16 | 4 + 2 |
| 11 | `mul`（乘 weight） | `[64, 4096]` bf16 | 2 + 2 |
| 12 | `_to_copy`（转 fp32） | `[64, 4096]` fp32 | 2 + 4 |
| 13 | `reciprocal`（scale 取倒数） | `[1]` fp32 | 0 |
| 14 | `mul` | `[64, 4096]` fp32 | 4 + 4 |
| 15 | `clamp` | `[64, 4096]` fp32 | 4 + 4 |
| 16 | `_to_copy`（转 FP8） | `[64, 4096]` fp8 | 4 + 1 |
| | 合计 | | 87 |

Table: CPU eager 追踪：加残差、RMSNorm、静态 FP8 量化的 16 次 ATen 调用

**说明**：

- 参考实现末尾的 `x.to(orig_dtype)` 没有出现在表里：`x` 已经是 bf16，转成同一类型直接返回自己，不启动 kernel；
- 逐步物化中间结果时，每元素账面读写 87 字节，T = 64 时是 262,144 × 87 B = 21.75 MiB。若只计主体输入输出的一次读写，则只有读 `x`、`residual` 和写新 `residual`、FP8 输出：每元素 2 + 2 + 2 + 1 = 7 B，即 1.75 MiB。两者相差的是中间张量的读写账，不是实测显存流量；
- 这两个数之间的差距就是融合能省的上限。7 字节是只计主体输入输出的口径，不限定生成代码实际读几遍。

#### 5.4 哪些硬件能跑

这条路线省的是自己写 kernel，前提是这块硬件上已经有人把这些原语的 kernel 实现好。同一个 `torch.add`，在不同硬件上由不同的人提供 kernel：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：参考实现里的原语在各种硬件上由谁提供 kernel（PyTorch v2.14.0）
flowchart LR
    P["<b>参考实现里的原语</b><br/>• to、add、pow、mean<br/>• rsqrt、mul、clamp"]
    D{"张量在哪种设备上"}
    NV["<b>NVIDIA GPU、AMD GPU</b><br/>• PyTorch 自带 kernel，挂在 CUDA 键上<br/>• ROCm 版 PyTorch 把同一份 CUDA 源码转成 HIP 编译"]
    OT["<b>Intel GPU、Apple GPU、CPU</b><br/>• PyTorch 自带 kernel，挂在 XPU、MPS、CPU 键上<br/>• MPS 缺的算子可以退回 CPU 算<br/>• 开关：PYTORCH_ENABLE_MPS_FALLBACK=1"]
    NPU["<b>昇腾 NPU</b><br/>• 插件 torch_npu 把 kernel 挂在 PrivateUse1 键上"]
    TPU["<b>谷歌 TPU</b><br/>• torch_xla：原语不逐个调 kernel<br/>• 先攒成 XLA 图，再整体编译"]
    NEW["<b>一块新硬件</b><br/>• 要先把这些 ATen 算子实现一遍<br/>• 缺哪个，调到哪个就报错"]
    P --> D
    D --> NV
    D --> OT
    D --> NPU
    D --> TPU
    D --> NEW
```

**说明**：

- 图里的「键」是 PyTorch Dispatcher 的 DispatchKey：每个算子在 Dispatcher 里有一行，每种设备一格，格里放这种设备上的实现，调用时按张量所在的设备取那一格（[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#3-dispatcher按设备找到函数)）。PrivateUse1 是 PyTorch 留给外部硬件插件的那一格（[《扩展 PyTorch（下）——用 PrivateUse1 接入新硬件》](/extending-pytorch-new-hardware-with-privateuse1.html)）。[ROCm](# "tip: AMD GPU 的软件栈，地位相当于 NVIDIA 的 CUDA。") 里的 [HIP](# "tip: ROCm 里仿 CUDA 的编程接口，CUDA 源码大多能用 hipify 工具机械地转成 HIP。")、TPU 用的 [XLA](# "tip: Accelerated Linear Algebra，谷歌的张量编译器，把整张计算图编译成 TPU 程序。") 都只在这张图里出现；
- PyTorch 主仓库自带 CUDA（含 ROCm）、XPU、MPS、CPU 这几家的 kernel，常用原语基本齐全，但不是每个原语在每种数据类型上都有：本例最后一步转成 FP8，就要求设备和 kernel 支持 FP8；
- 昇腾、TPU 这类硬件由厂商的插件接入，原语有没有、快不快取决于插件；
- 所以「参考实现哪块硬件都能跑」准确的说法是：凡是 PyTorch 后端已经支持这些原语的硬件都能跑，不用为它再写 kernel。

**后面几类算子里的例子**：每类算子都留着一份原语写的实现当基准和兜底，例如激活的 `SiluAndMul.forward_native`、RoPE 的 `RotaryEmbedding.forward_static`（[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#3-激活与-rope-的参考实现)）。训练侧 `torch.optim.AdamW` 的 for-loop 和 foreach 两种实现也是原语组合（[《融合优化器》](/fused-optimizer-operators.html)）。

### 6. 直接手写：在 kernel 里把三步做完

第二条路线是自己写 kernel。三步可以各写一个，也可以一次写进同一个 kernel。

#### 6.1 一行怎样分给线程

vLLM 的 `csrc/layernorm_quant_kernels.cu` 里就有一个把三步做完的 CUDA kernel：

```cpp title="csrc/layernorm_quant_kernels.cu：fused_add_rms_norm_static_fp8_quant_kernel 的通用版本（v0.35.0，节选）"
// 一个 block 处理一行（一个 token）
const int64_t token_idx = blockIdx.x;
for (int idx = threadIdx.x; idx < hidden_size; idx += blockDim.x) {
  scalar_t z = input[token_idx * input_stride + idx];
  // !ref k-add +3
  z += residual[token_idx * hidden_size + idx];
  float x = (float)z;
  variance += x * x;
  residual[token_idx * hidden_size + idx] = z;
}
// !ref k-reduce
variance = BlockReduce(reduceStore).Reduce(variance, CubAddOp{}, blockDim.x);
if (threadIdx.x == 0) {
  s_variance = rsqrtf(variance / hidden_size + epsilon);
}
__syncthreads();

float const scale_inv = 1.0f / *scale;
for (int idx = threadIdx.x; idx < hidden_size; idx += blockDim.x) {
  float x = (float)residual[token_idx * hidden_size + idx];
  float w = (float)weight[idx];
  // !ref k-round
  scalar_t out_norm = static_cast<scalar_t>(x * s_variance * w);
  // !ref k-quant +1
  out[token_idx * hidden_size + idx] = scaled_fp8_conversion<true, fp8_type>(
      static_cast<float>(out_norm), scale_inv);
}
```

节选省略了函数签名、`__shared__` 变量的声明和两处注释，第一行的注释是本文加的。同一个文件里还有一个按 16 字节向量读写的特化版本，用于 fp16 / bf16 输入。

把它放到玩具那一行上，假设一个 block 只有 2 个线程：

![fused_add_rms_norm_static_fp8_quant_kernel 在一行上的两遍循环](/img/in-post/operator-implementation-routes-fused-kernel-threads.svg)

**说明**：

- 一个 block 处理一行：grid 取 token 数，当前 block 的编号 `blockIdx.x` 就是行号，源码把它存进 `token_idx`；
- 两种颜色是 block 里的两个线程。`threadIdx.x` 是线程在 block 里的编号，`blockDim.x` 是一个 block 的线程数（这里是 2）；`idx += blockDim.x` 的循环让线程轮流认领一行里的元素，t0 拿下标 0、2，t1 拿 1、3；
- 第一个循环[加残差、累加平方和、把和写回 `residual`](#k-add)：t0 的部分和是 1 + 9 = 10，t1 是 4 + 16 = 20。用 CUB（NVIDIA 的 CUDA 基础算法库）的 [`BlockReduce`](#k-reduce) 在 block 内把它们加成 30，再由线程 0 算出这一行的 `rsqrt`（0.36515）；
- 0.36515 要交给另一个线程用：线程 0 把它写进共享内存（`__shared__`）里的 `s_variance`，`__syncthreads()` 让所有线程等它写完再读；
- 第二个循环重新读一遍刚写回的 `residual`（这一行 8 KiB，多半还在缓存里），[先把归一化结果舍入到输入的数据类型](#k-round)，再[乘 scale 的倒数并转 FP8](#k-quant)。`scaled_fp8_conversion` 做的就是「乘 `scale_inv`、截到 ±448、用硬件指令转 FP8」；
- 这个 kernel 只认「加残差 + RMSNorm + 静态 per-tensor FP8 量化」这一种组合。换成动态 per-token 量化，要另一个 kernel（`rms_norm_dynamic_per_token_quant`）。

#### 6.2 输出和参考实现差一格

图里第三个数的归一化结果是 1.86719，参考实现算出来是 1.85938，差了 bf16 的一个最小单位（0.0078125）：kernel 在 fp32 里连乘 `x × s_variance × w` 后舍入一次，参考实现先舍入成 bf16 再乘 `weight`，又舍入一次。两者乘 250 都超过 448，FP8 结果都是 448；其余三个数两边相同。

源码注释说先舍入到 `scalar_t` 再量化，是为了在 FP8 的边界上和「先归一化、再单独量化」的组合路径结果一致：组合路径里量化 kernel 读到的就是 bf16 的归一化结果。**手写 kernel 不仅要快，还要和参考实现对得上。**

#### 6.3 要交什么，用什么写

走这条路线，要交的不止 kernel：

1. kernel 本身，每种组合一个，每块硬件一份；
2. 让 Python 调到它的入口（[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#二python-怎样调到一个-kernel)）；
3. 和参考实现对拍的测试。上面差一格的例子说明，手写 kernel 的舍入顺序可以和参考实现不同，差多少算对要事先定好；
4. 把它接进模型的办法：模型层直接调，或者由融合 pass 换进图（第三章）。

vLLM v0.35.0 里手写 kernel 用到的语言有这些：

- **NVIDIA GPU，线程一级**：CUDA C++（上面这个 kernel）、CUTLASS / CuTe（C++ 模板，拼 Tensor Core 的矩阵乘）、CuTe DSL（同一层次的 Python 写法）；
- **AMD GPU，线程一级**：CUDA C++ 经 HIP 编译，或 FlyDSL；
- **按数据块写，线程分工交给编译器**：Triton、TileLang、Helion；
- **CPU**：向量指令加 OpenMP（[《无状态小算子》](/stateless-operators-rmsnorm-activation-and-rope.html#8-cpu-上的手写向量指令openmp-与现成的库)有一个例子）。

越靠前，要自己决定的越多，新硬件的特性也越早能用；越靠后写得越快，性能越依赖编译器。各种语言的写法、编译方式、换来什么和锁定什么，见[《Kernel DSL 的版图》](/kernel-dsl-landscape-one-gemm-nine-ways.html)。

**后面几类算子里的例子**：低比特线性层的 Marlin（`csrc/quantization/marlin/`，CUDA C++，[《低比特线性层》](/low-bit-linear-layer-operators.html)）；MoE 的 Triton 专家实现（`fused_moe/experts/triton_moe.py`，[《MoE 层（上）——算什么、怎样分段、现有实现》](/moe-layer-operators-computation-and-implementations.html)）；自定义 all-reduce（`csrc/custom_all_reduce.cu`，[《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html)）。训练侧「前向、反向各一个手写融合 kernel」是写反向的五种方式之一（[《带反向的算子》](/operators-with-backward.html)）。

### 7. 调外部库：用别人写好的 kernel，自己只写一层封装

第三条路线是不写 kernel，调厂商或社区库里现成的。

库里的 kernel 也是别人写出来的，大多就是上一节那样手写的，或者用代码模板生成的。那为什么单算一条路线？因为三条路线分的不是 kernel 用什么技术写，而是**由谁写、谁维护，你要交什么**：

- **原语组合**：你不产生新的 kernel，用的是 PyTorch 已有的。这些 kernel 同样是别人手写的，或者来自 cuBLAS 这样的库；
- **直接手写**：kernel 归你，换一代硬件要你自己改；
- **调外部库**：kernel 归库的维护者，你只写封装、钉版本、声明能力。

#### 7.1 vLLM 调了哪些库

vLLM v0.35.0 里的矩阵乘、attention、MoE 的专家计算，大部分是这样来的：

| 库 | 来源 | 提供的算子 | 在 vLLM v0.35.0 里的位置 | 版本钉在哪 |
|---|---|---|---|---|
| [cuBLAS](# "tip: CUDA Basic Linear Algebra Subprograms，NVIDIA 随 CUDA 提供的线性代数库，稠密矩阵乘（GEMM）是其中最常用的一个。") | NVIDIA，随 CUDA 发布 | 稠密矩阵乘 | vLLM 没有封装：没量化的线性层在 CUDA 上默认调 `F.linear`（`layers/utils.py` 的 `cuda_unquantized_gemm`），PyTorch 把它交给 cuBLAS；MoE 路由 `GateLinear` 的七级里，第 6 级显式用 cuBLAS，第 7 级是 `F.linear` | 跟着 PyTorch 的 CUDA 版本 |
| FlashInfer | 社区库 `flashinfer-python` | attention<br/>MoE 专家计算，包括从 [TensorRT-LLM](# "tip: NVIDIA 的 LLM 推理库。它的 MoE kernel 被收进 FlashInfer，vLLM 经 flashinfer.fused_moe.trtllm_* 这组函数调用。") 收来的 kernel<br/>融合的归一化量化 | `v1/attention/backends/flashinfer.py`<br/>`fused_moe/experts/` 下 6 个 `flashinfer_*` 文件、6 个 `trtllm_*` 文件<br/>本节例子里的融合 pass | `requirements/cuda.txt`：`flashinfer-python==0.7.6.post1` |
| FlashAttention | `vllm-project/flash-attention`（vLLM 维护的 fork） | attention | `v1/attention/backends/flash_attn.py` | `cmake/external_projects/vllm_flash_attn.cmake` 钉 commit，随 wheel 一起编 |
| DeepGEMM | `vllm-project/DeepGEMM`（DeepSeek 开源库的 fork） | FP8 的矩阵乘与 MoE | `fused_moe/experts/deep_gemm_moe.py`、`kernels/linear/scaled_mm/deep_gemm.py` | `cmake/external_projects/deepgemm.cmake` 钉 commit，装进 `vllm/third_party/deep_gemm` |
| [AITER](# "tip: AI Tensor Engine for ROCm，AMD 为自家 GPU 维护的算子库，里面有归一化、RoPE、attention、MoE 等 kernel。") | AMD，ROCm 上的算子库 | 归一化、RoPE、attention、MoE、量化 | `vllm/_aiter_ops.py`、`vllm/kernels/aiter_ops.py`<br/>`fused_moe/experts/rocm_aiter_moe.py`<br/>`v1/attention/backends/rocm_aiter_fa.py` | 不在 `requirements/rocm.txt` 里，由 `docker/Dockerfile.rocm` 装进镜像 |
| oneDNN | Intel 开源的 CPU 算子库 | CPU 上的矩阵乘，如 int8 线性层 | `csrc/cpu/dnnl_kernels.cpp`、`kernels/linear/scaled_mm/cpu.py` | `cmake/cpu_extension.cmake` 钉 `v3.13`，静态链接进 CPU 扩展 |
| zentorch | AMD Zen CPU 的 PyTorch 插件（ZenDNN） | CPU 上的线性层、MoE、attention | `vllm/platforms/zen_cpu.py`<br/>`kernels/linear/scaled_mm/zentorch.py`<br/>`fused_moe/experts/zentorch_moe.py` | 不在 `requirements/` 里，运行时看 `torch.ops.zentorch` 下有没有对应算子 |

Table: vLLM v0.35.0 调用的外部 kernel 库（节选）

表里的路径都在 `vllm/` 或 `vllm/model_executor/` 之下，写的是省略前缀后的部分。`requirements/cuda.txt` 里还钉着 `quack-kernels`、`tokenspeed-mla`、`humming-kernels` 等几个更专门的 kernel 包。

回到本文的三步。v0.35.0 里它们有两处是调库做的：

1. **ROCm 上的加残差和 RMSNorm**：AITER 有现成的 kernel，vLLM 把它登记成 `rms_norm` 的一个候选实现，名叫 `aiter`。部署者设了 `VLLM_ROCM_USE_AITER=1`、又录 CUDA Graph 时，ROCm 平台把它排到候选名单最前（[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#五由什么开关选到哪种实现)）；
2. **Blackwell 上的三步合一**：模型用 NVFP4 量化时，FlashInfer 库里有一个函数 `add_rmsnorm_fp4quant`，一次调用做完加残差、RMSNorm 和 NVFP4 量化。vLLM 把它包成一个 PyTorch 算子，再由第三章第 2 节的 `RMSNormQuantFusionPass` 换进图。

#### 7.2 一层封装里有什么

封装做的事总是三步：把张量整理成库要的样子，调库函数，结果写回引擎给的缓冲区。上面第 2 处是这样一层封装：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一层封装的三步与它自己要交的三样东西（FlashInfer 的 add_rmsnorm_fp4quant）
flowchart TB
    subgraph MINE["vLLM 仓库里：自己写、自己维护"]
        direction TB
        M1["<b>能力声明</b><br/>• 平台是 CUDA、有 FP4 类型<br/>• has_flashinfer() 为真"]
        W1["<b>封装 ①：整理张量</b><br/>• 输出缓冲区 view 成库认的 FP4、FP8 类型<br/>• scale 改成一维"]
        W2["<b>封装 ②：调库函数</b><br/>• 一句调用，参数名由库定"]
        W3["<b>封装 ③：结果已在引擎的缓冲区里</b><br/>• result、result_block_scale<br/>• 新的 residual 原地写回"]
        M3["<b>版本钉</b><br/>• requirements/cuda.txt<br/>• flashinfer-python==0.7.6.post1"]
        P1["<b>融合 pass 注册模式</b><br/>• 再加一条：GPU 是 Blackwell<br/>• 图里匹配上，才换成这个算子"]
        M1 -- "都满足才注册成算子" --> P1
        P1 -- "运行时调到封装" --> W1
        W1 --> W2
    end
    subgraph LIB["FlashInfer 包里：别人写、别人维护"]
        L1["<b>add_rmsnorm_fp4quant</b><br/>• 加残差、RMSNorm、NVFP4 量化<br/>• 参数名和 scale 的布局由库定"]
    end
    W2 --> L1
    L1 -- "写进传来的缓冲区" --> W3
    M3 -. "决定装进来的是哪一版" .-> L1
```

源码在融合 pass 的文件里：

```python title="vllm/compilation/passes/fusion/rms_quant_fusion.py：把 FlashInfer 的 add_rmsnorm_fp4quant 包成 PyTorch 算子（v0.35.0，节选）"
def _flashinfer_fused_add_rms_norm_nvfp4_quant(
    result, result_block_scale, residual, input, weight, input_global_scale, ...
) -> None:
    # !ref lib-call +9
    _FLASHINFER_ADD_RMSNORM_FP4QUANT(
        input,
        residual,
        weight,
        y_fp4=result.view(torch.float4_e2m1fn_x2),
        block_scale=result_block_scale.view(torch.float8_e4m3fn),
        global_scale=input_global_scale.reshape(1),
        ...
        block_scale_unswizzled=block_scale_unswizzled,
    )

# !ref lib-cap +4
if (
    current_platform.is_cuda()
    and hasattr(torch, "float4_e2m1fn_x2")
    and has_flashinfer()
):
    ...
    # !ref lib-wrap +5
    direct_register_custom_op(
        op_name="flashinfer_fused_add_rms_norm_nvfp4_quant",
        op_func=_flashinfer_fused_add_rms_norm_nvfp4_quant,
        mutates_args=["result", "result_block_scale", "residual"],
        fake_impl=_flashinfer_fused_add_rms_norm_nvfp4_quant_fake,
    )
```

节选去掉了类型注解和文档字符串，用 `...` 省略了 `epsilon` 和几个描述 scale 布局的参数，以及 `import` 失败时跳过注册的几行。

**说明**：这条路线不交 kernel，交三样东西。

1. **一层薄封装**。[库函数的调用](#lib-call)只有一句，其余都在把 vLLM 的张量整理成库要的样子：输出缓冲区 `view` 成库认的 FP4、FP8 类型，scale 改成一维。然后[注册成 PyTorch 算子](#lib-wrap)，声明它会改写哪三个参数（`mutates_args`），配一个 Fake 实现。有了这两样，编译器才能把它当一个节点放进图里，这和手写 kernel 注册时要交的东西一样（[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#5-fake-实现编译时只推形状)）；
2. **版本钉**。`add_rmsnorm_fp4quant` 的参数名和布局约定由 FlashInfer 定，换一个版本可能就变，所以 `requirements/cuda.txt` 把它钉死在 `flashinfer-python==0.7.6.post1`；
3. **能力声明**。库在不在、这块硬件能不能用，要由封装的一方说清楚。[这里的条件](#lib-cap)是三条：平台是 CUDA，PyTorch 有 FP4 数据类型，`has_flashinfer()` 为真（包装了，并且有预编译的 kernel，或者有 `nvcc` 和 `ninja` 可以现编）。注册模式时还要再加一条：GPU 是 Blackwell（`has_device_capability(100)`）。前三条缺一条，这个算子就不存在；GPU 不是 Blackwell 时算子在，但不会被换进图。两种情况三步都回到别的路线。

AITER 那一处同样是这三样：封装是 `vllm/kernels/aiter_ops.py` 里的 `_rocm_aiter_rmsnorm2d_fwd_with_add_impl`，注册在 `vllm_aiter` 这个算子库下；能力声明写成一个函数，只接受 fp16、bf16、不带 `variance_size`、并且能不拷贝就摊平成二维的输入，别的输入退回名单里的下一个实现。

#### 7.3 换来什么，锁定什么

- **换来什么**：kernel 不用自己写，也不用自己随硬件换代去调。上表里的库各自贴着一类硬件：cuBLAS 和 FlashInfer 跟着 NVIDIA 的新架构，AITER 跟着 AMD 的，oneDNN、zentorch 跟着 CPU 的指令集；
- **锁定什么**：布局和接口由库定。上面的封装里有一个张量 `block_scale_unswizzled`，库在这种调用下并不写它，但库的参数检查要求它存在且尺寸完整，替换函数里只好每次分配一个（源码注释写明了这一点）。AITER 的归一化只收稠密的二维输入，封装要先判断摊平是不是免费的。库升级慢于 PyTorch 或 CUDA 时，整个引擎的升级要等它；
- **功能边界由库定**：vLLM v0.35.0 从 FlashInfer 接进来的归一化量化只有「加残差 + RMSNorm + NVFP4」这一种组合；本文例子的静态 FP8 版用的是原语或手写 kernel；
- **对编译器同样不透明**：库里的 kernel 和手写的 `_C.xxx` 一样，是图里的一个外部调用，Inductor 不会把它和前后的原语融合。库里有融合版时，融合由库的那个 kernel 完成。

## 三、和前后的算子融合

第二章的三条路线回答了 kernel 从哪来。归一化、激活、量化这类小算子的耗时主要是读写显存，单个 kernel 写得再快，中间结果每落一次显存就多一写一读。这一章看怎样把相邻几步合进一个 kernel：先看编译器自动融合，再看图上按模式替换，最后看在模型代码里直接调。

### 1. 编译器自动融合：Inductor 把原语融成一个 kernel

第一种办法是把同样的原语交给 `torch.compile`，开编译时 vLLM 在引擎启动阶段做这件事。

#### 1.1 三步在编译时经过哪几站

模型里「加残差 + RMSNorm」调的是 `ir.ops.fused_add_rms_norm`。这里的 `ir` 是 vLLM IR，源码在 `vllm/ir/`：vLLM 在模型层和各家 kernel 之间加的一层。`fused_add_rms_norm` 是注册在这一层里的一个算子，名下有几份实现：`native` 是上一章的参考实现，`vllm_c` 是手写 kernel。用哪一份由一张**优先级表**定：从前往后，取第一个能用的。注册在 vLLM IR 里的算子，下文叫 **IR 算子**。

> [!NOTE] vLLM IR 已弃用，这里为什么还要讲
>
> - **就是总纲里说的那个已弃用的 vLLM IR**。本文引用的 v0.35.0 里，RMSNorm 仍然经过它，读这一版的编译流程绕不开；
> - **新算子不要再往里加**。上游的方向是去掉这一层，平台的选择写回 `CustomOp`。机制见[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#4-多一层的写法vllm-ir已弃用)；
> - **不要和编译器泛称的 IR 混淆**。IR 是 intermediate representation（中间表示）的缩写，下面的 FX 图也是一种 IR，它属于 PyTorch，没有弃用。

> [!NOTE] 背景：torch.compile 的三段
>
> | 阶段 | 输入 → 输出 | 在本例里 |
> |---|---|---|
> | Dynamo（前端） | 模型的 Python 代码，第一次调用时追踪 → 一张 [FX](# "tip: torch.fx，PyTorch 的图表示：一串 Node，每个 Node 是一次函数或算子调用，记录参数和输出。") 图 | `ir.ops.fused_add_rms_norm` 记成一个整节点；量化是 `forward_native` 里的几个原语 |
> | AOTAutograd（中端） | FX 图 → ATen 原语一级的图，并做函数化：原地修改（如 `x.add_(y)` 直接改写 `x` 那块显存）改成返回新张量的写法，图里没有副作用，编译器才能放心重排、合并 | `fused_add_rms_norm` 节点不拆，留到 vLLM 的 pass；量化的原语变成 `aten.*` 节点 |
> | Inductor（后端） | ATen 一级的图 → 调度器把相邻的逐元素和规约节点合并成组，每组生成一个 Triton kernel（CPU 上生成 C++ kernel） | 三步合成一个 Triton kernel |
>
> Table: torch.compile 三段的输入与输出
>
> 详见[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html#三前端torchdynamo-捕获)的前端、[中端](/pytorch-compilation-and-graph-optimization.html#4-词汇下降与函数化)与[后端的融合决策](/pytorch-compilation-and-graph-optimization.html#3-融合决策)。

vLLM 在 AOTAutograd 之后、Inductor 生成代码之前，插进了自己的一串 pass（挂在 Inductor 的 post-grad 钩子上）。本文用到其中两个，先后固定：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：开编译时三步经过的各站，以及 vLLM 插进去的两个 pass（vLLM v0.35.0）
flowchart TB
    DY["<b>Dynamo</b><br/>• 追踪模型代码，得到 FX 图<br/>• fused_add_rms_norm 是一个 IR 算子节点"]
    AOT["<b>AOTAutograd</b><br/>• 量化的原语降到 ATen 一级<br/>• IR 算子节点保留"]
    subgraph VP["vLLM 的 pass"]
        direction TB
        FU["<b>① 融合 pass（第 2 节）</b><br/>• 按模式找「IR 算子 + 量化」<br/>• 匹配上就整段换成手写融合 kernel"]
        LO["<b>② VllmIRLoweringPass</b><br/>• 剩下的 IR 算子节点换成优先级表选中的实现<br/>• 选中 native：换成参考实现的一串原语<br/>• 选中 vllm_c：换成一次 _C.fused_add_rms_norm 调用"]
        FU --> LO
    end
    IND["<b>Inductor 生成代码</b><br/>• 原语：相邻的合并成一个 Triton kernel<br/>• _C 调用：外部调用，原样调用"]
    DY --> AOT
    AOT --> FU
    LO --> IND
```

**说明**：

- **① 融合 pass** 先跑，模式里写的是 IR 算子，所以不管优先级表选谁都认得出这一段。默认配置下它不打开（[默认值表](/operator-integration-pytorch-and-vllm.html#2-开编译与不开编译时的默认值)的最后一行）；
- **② lowering** 指把一个高层节点换成更低一层的实现。`VllmIRLoweringPass` 把融合 pass 没换掉的 IR 算子节点，换成优先级表选中的那个实现的函数体；
- **Inductor 只给原语生成代码**。`_C.fused_add_rms_norm` 这类节点它不知道里面做什么，只当作**外部调用**（extern kernel）原样调用，前后的原语也不会并进去：这就是「不透明」在编译图里的样子。各个 pass 的完整顺序见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#2-先融合再替换)。

`fused_add_rms_norm` 的参考实现也是原语写的，它没有在 AOTAutograd 那一站被拆开，是 vLLM 有意留着的：模型里调的是一个登记过的 PyTorch 算子，编译器只记下「调了它一次」。这样融合 pass 面对的是一个完整的节点，一种组合写一个模式就够；没被换走的，再由 lowering 展开成原语交给 Inductor。登记时用了哪个键、为什么能推迟，见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#2-先融合再替换)。

#### 1.2 十六个节点为什么能合成一个 kernel

默认配置下 lowering 选中的是 `native`，三步全是原语。它们在图里是什么样子，可以用 `make_fx`（不经过 Dynamo、直接把一个函数追踪成 ATen 一级 FX 图的工具）看到。下面是 PyTorch 2.2.2（CPU）上追踪「加残差 + RMSNorm + 静态量化」得到的图，形状用的是 `[4, 4096]`：

```text title="make_fx 追踪「加残差 + RMSNorm + 静态量化」得到的 ATen 图（PyTorch 2.2.2 CPU）"
def forward(self, x_1, residual_1, weight_1, scale_1):
    _to_copy = torch.ops.aten._to_copy.default(x_1, dtype = torch.float32)
    _to_copy_1 = torch.ops.aten._to_copy.default(residual_1, dtype = torch.float32)
    add = torch.ops.aten.add.Tensor(_to_copy, _to_copy_1)
    _to_copy_2 = torch.ops.aten._to_copy.default(add, dtype = torch.bfloat16)
    pow_1 = torch.ops.aten.pow.Tensor_Scalar(add, 2)
    mean = torch.ops.aten.mean.dim(pow_1, [-1], True)
    add_1 = torch.ops.aten.add.Tensor(mean, 1e-05)
    rsqrt = torch.ops.aten.rsqrt.default(add_1)
    mul = torch.ops.aten.mul.Tensor(add, rsqrt)
    _to_copy_3 = torch.ops.aten._to_copy.default(mul, dtype = torch.bfloat16)
    mul_1 = torch.ops.aten.mul.Tensor(_to_copy_3, weight_1)
    _to_copy_4 = torch.ops.aten._to_copy.default(mul_1, dtype = torch.float32)
    reciprocal = torch.ops.aten.reciprocal.default(scale_1)
    mul_2 = torch.ops.aten.mul.Tensor(_to_copy_4, reciprocal)
    clamp = torch.ops.aten.clamp.default(mul_2, -448.0, 448.0)
    _to_copy_5 = torch.ops.aten._to_copy.default(clamp, dtype = torch.float8_e4m3fn)
    return (_to_copy_5, _to_copy_2)
```

输出里每行末尾原本还有 `;  x_1 = None` 这类标记（FX 生成代码时标出「这个变量之后不再用」），这里去掉了。16 个节点和[第二章第 5 节](#5-原语组合参考实现本身就能跑) eager 下的 16 次调用一一对应。图里最关键的依赖是：同一行后半段要等这一行的均方，别的行不必等。

![加残差、RMSNorm、静态 FP8 量化的 16 个 FX 节点与单 kernel 融合示意](/img/in-post/operator-implementation-routes-fx-fused.svg)

**说明**：

- 假设加完残差后的两行分别是 `[1, 2, 3, 4]` 和 `[2, 2, 2, 2]`。第一行把四个数的平方加起来再除以 4，得到 7.5；第二行同样得到 4。每行各拿自己的均方加 `epsilon`、取平方根的倒数，再用这个系数缩放本行的四个元素，最后乘权重、量化。改第二行不会改变第一行的系数或输出；
- 一种调度是一组线程处理一行，先各算一部分平方和，再在组内合并，把得到的系数交给同组线程继续算。新 `residual` 只依赖加法结果，可以在规约前写出。是否这样分线程、是否用共享内存、最终分成几个 kernel，仍由后端调度决定；
- 图按单 kernel、不单独物化中间张量的情形记账。T = 64 时，只计主体输入输出的读写为 1.75 MiB；它不是对寄存器分配、实际读取次数或 HBM 流量的测量。

「一行交给一组线程，从头做到尾」为什么可行，用上面那两行、每组两个线程走一遍，线程的分工和第二章手写 kernel 的那张图相同：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：每行交给一组线程时，组内要等、组间不用等（两行玩具数，每组两个线程）
flowchart TB
    subgraph G0["线程组 0：第一行 [1, 2, 3, 4]"]
        direction TB
        A1["<b>① 各算一半的平方和</b><br/>• 线程 0 拿下标 0、2：1² + 3² = 10<br/>• 线程 1 拿下标 1、3：2² + 4² = 20"]
        A2["<b>② 组内合并</b><br/>• 10 + 20 = 30，均方 30 / 4 = 7.5<br/>• 系数 r = 1 / √(7.5 + ε) ≈ 0.36515"]
        A3["<b>③ 用 r 做完本行剩下的步骤</b><br/>• 缩放、乘 weight、量化成 FP8，写回"]
        A1 -- "等组里两个线程都算完" --> A2
        A2 --> A3
    end
    subgraph G1["线程组 1：第二行 [2, 2, 2, 2]"]
        direction TB
        B1["<b>① 各算一半的平方和</b><br/>• 线程 0：8<br/>• 线程 1：8"]
        B2["<b>② 组内合并</b><br/>• 16 / 4 = 4，系数 r ≈ 0.5"]
        B3["<b>③ 用 r 做完本行剩下的步骤</b>"]
        B1 -- "等组里两个线程都算完" --> B2
        B2 --> B3
    end
    G0 ~~~ G1
```

**说明**：

- 唯一要「等」的地方是 ②：一行的系数要等这一行所有的平方都加完。这个等待只发生在一组线程内部，GPU 上一组线程（一个线程块）可以在共享内存里交换部分和、原地同步，不用经过 HBM；
- 两组之间没有箭头：第一行的系数只看第一行，第二行改成什么都不影响它。所以 4 行、64 行可以同时交给 4 组、64 组线程，各自从加残差一路做到写回 FP8，中间结果都留在寄存器和共享内存里，这就是「融成一个 kernel」；
- 反过来，假设某一步要对整个张量求均值（比如按全张量统计一个量化 scale），每一组都得等所有组的部分和汇总完才能往下走。GPU 上不同线程块之间没有便宜的同步办法，常见做法是在这里切成两个 kernel：第一个算完写回 HBM，第二个再读出来接着算。本例用的是预先定好的静态 scale，没有这种全局依赖。

vLLM 的配置文档把这一点写成了默认值的依据：`CompilationConfig.custom_ops` 的说明里写着「Inductor generates (fused) Triton kernels for disabled custom ops」，决定 `fuse_norm_quant` 默认开不开的函数 `enable_norm_fusion`（[源码](/stateless-operators-rmsnorm-activation-and-rope.html#2-开编译参考实现能被融合)）的文档写着「otherwise Inductor handles fusion」。

#### 1.3 代价在启动时间

这种办法不用写 kernel，能不能带上前后的逐元素操作，由编译器按依赖和调度决定。代价在启动时间：vLLM 把编译结果缓存到磁盘（缓存键见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)），但第一次启动要等编译。`OptimizationLevel` 的文档把它写成一个档位选择：O0 不编译、不录 CUDA Graph，「just starting up immediately」；O1 用 Dynamo 和 Inductor 编译；默认的 O2 在 O1 之上再录完整的 CUDA Graph。CUDA Graph 对每种算子的约束见[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#1-不开编译手写-kernel-单点快)。

**后面几类算子里的例子**：归一化、激活、RoPE 这些小算子，开编译时默认都这样融合（[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#六什么时候选哪种实现)）。低比特线性层、attention、MoE 这些绑了持久布局的大算子不走它，主要靠手写和外部库。

### 2. 图上按模式替换：认出一段子图，换成手写的融合 kernel

第 1 节是编译器**生成** kernel，这一节是 vLLM 选用一个**已有**的 kernel。「加残差 + RMSNorm + FP8 量化」这种常见组合，vLLM 手里已经有一个写好的 CUDA kernel，就是第二章第 6 节那一个。图上按模式替换也要开编译，做法和编辑器里的「查找并替换」一样：

- **查找的是一小段图**：「一个 `fused_add_rms_norm` 节点，它的归一化输出接着进一个静态 FP8 量化节点」，这一小段叫**模式**；
- **替换成的是一个节点**：调用 `_C.fused_add_rms_norm_static_fp8_quant`；
- **做这件事的是一个 pass**：对整张图做一遍改写的函数，这里是 `RMSNormQuantFusionPass`，也就是上一节图里的 ①。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：RMSNormQuantFusionPass 把两个调用换成一个手写融合算子
flowchart TB
    subgraph BEFORE["替换前：模型图里的两个调用"]
        direction TB
        A1["<b>vllm.ir.ops.fused_add_rms_norm</b><br/>• 输入 hidden_states、residual、weight<br/>• epsilon 1e-5"]
        A2["<b>静态 FP8 量化</b><br/>• _C.static_scaled_fp8_quant 或等价的原语<br/>• 另一个输入是 scale"]
        A3["新 residual：给下一层"]
        A4["FP8 输出：给 gate_up_proj"]
        A1 -- "归一化结果" --> A2
        A1 -- "新 residual" --> A3
        A2 --> A4
    end
    subgraph AFTER["替换后：一个手写融合算子"]
        direction TB
        B1["<b>_C.fused_add_rms_norm_static_fp8_quant</b><br/>• 输入不变：hidden_states、residual、weight、scale<br/>• 一个 kernel 做完加残差、RMSNorm、量化"]
        B3["新 residual：给下一层"]
        B4["FP8 输出：给 gate_up_proj"]
        B1 --> B3
        B1 --> B4
    end
    K["<b>FUSED_OPS 表</b><br/>• 构造模式时按键查出替换用的算子<br/>• 键：(kFp8StaticTensorSym, True)"]
    BEFORE -- "匹配：结构、epsilon 相同，并通过 extra_check" --> AFTER
    K -. "FUSED_OP" .-> AFTER
```

**说明**：

- 上方是替换前：`fused_add_rms_norm` 产出归一化结果和新 `residual` 两个输出，静态 FP8 量化只接归一化结果；
- 下方是替换后：图里改用已经写好的 `torch.ops._C.fused_add_rms_norm_static_fp8_quant`。四个输入不变，两个输出的去处也不变：FP8 输出仍给 `gate_up_proj`，新 `residual` 仍传给下一层。

用 64 个请求的 decode（`[64, 4096]` bf16）看替换前后差在哪：

| | 替换前（两步各调 `_C` 的手写 kernel） | 替换后 |
|---|---|---|
| 图里的节点 | `fused_add_rms_norm` → 静态 FP8 量化，两个 | `fused_add_rms_norm_static_fp8_quant`，一个 |
| kernel 个数 | 两个 | 一个 |
| 归一化结果 `[64, 4096]` bf16（512 KiB） | 第一个 kernel 写回 HBM，第二个再读出来 | 留在寄存器里，不落 HBM |

Table: RMSNormQuantFusionPass 替换前后（64 个请求的 decode）

#### 2.1 换成哪个 kernel：`FUSED_OPS` 表

每种组合都需要一个匹配模式，以及能处理这种组合的融合 kernel。`FUSED_OPS` 按量化方式和是否带残差查出后者：

![FUSED_OPS 的键与值，以及节点列表在替换前后的样子](/img/in-post/operator-implementation-routes-lookup-fused-ops.svg)

表在源码里是一个字典，键是一个两个字段的具名元组：

```python title="vllm/compilation/passes/fusion/rms_quant_fusion.py：FusedRMSQuantKey 与 FUSED_OPS（v0.35.0，节选）"
class FusedRMSQuantKey(NamedTuple):
    quant: QuantKey
    fused_add: bool

FUSED_OPS: dict[FusedRMSQuantKey, OpOverload] = {
    FusedRMSQuantKey(
        kFp8StaticTensorSym, False
    ): torch.ops._C.rms_norm_static_fp8_quant.default,
    # !ref fo-static +2
    FusedRMSQuantKey(
        kFp8StaticTensorSym, True
    ): torch.ops._C.fused_add_rms_norm_static_fp8_quant.default,
    FusedRMSQuantKey(
        kFp8DynamicTokenSym, False
    ): torch.ops._C.rms_norm_dynamic_per_token_quant.default,
    FusedRMSQuantKey(
        kFp8DynamicTokenSym, True
    ): torch.ops._C.rms_norm_dynamic_per_token_quant.default,
}
# !ref fo-block +6
if hasattr(torch.ops._C, "rms_norm_per_block_quant"):
    _rms_norm_per_block_quant = torch.ops._C.rms_norm_per_block_quant.default
    FUSED_OPS[FusedRMSQuantKey(kFp8Dynamic128Sym, False)] = _rms_norm_per_block_quant
    FUSED_OPS[FusedRMSQuantKey(kFp8Dynamic128Sym, True)] = _rms_norm_per_block_quant
    FUSED_OPS[FusedRMSQuantKey(kFp8Dynamic64Sym, False)] = _rms_norm_per_block_quant
    FUSED_OPS[FusedRMSQuantKey(kFp8Dynamic64Sym, True)] = _rms_norm_per_block_quant
```

节选去掉了 `FusedRMSQuantKey` 的文档字符串、`__str__` 和 `# noqa` 注释。键的两个字段：`quant` 是量化方式（数据类型、scale 的粒度、静态还是动态、是否对称：对称指正负两边共用一个 scale、零点固定为 0），`fused_add` 是归一化之前有没有加残差。

**说明**：

- 本文的例子是[第二项](#fo-static)：键（`kFp8StaticTensorSym`，`True`），即静态 per-tensor 的对称 FP8 量化、带残差，值就是那个手写融合算子；
- [按组量化](#fo-block)的四项只在 `_C` 扩展里编了 `rms_norm_per_block_quant` 时才加进表（它只有 CUDA 版本），分组大小 128 和 64、有无残差共用一个算子；
- 一共 8 项，值都是 vLLM 自己写的 CUDA kernel。换进图的 kernel 也可以来自外部库：同一个 pass 在 [Blackwell](# "tip: NVIDIA 继 Hopper（H100）之后的一代 GPU 架构，B200 属于这一代，架构号 sm100。") 上、装了 FlashInfer 时，还会注册「`fused_add_rms_norm` + [NVFP4](# "tip: NVIDIA 的 4 位浮点量化格式：每 16 个元素一组，共用一个 FP8 的 scale，Blackwell 的 Tensor Core 能直接算。") 量化」的模式，换成 FlashInfer 库里的 `add_rmsnorm_fp4quant`，它不在这张表里（第二章第 7 节）；
- 归一化换成 LayerNorm，或者量化方式不在这些模式里，这种办法就不生效。每多一种组合，就要多一个融合 kernel、多注册一个模式。

#### 2.2 什么时候匹配得上

只看到这两个算子名并不够，还要同时满足：

- **连线对**：量化确实接在归一化的输出上；
- **常量相同**：`epsilon` 要等于模式里写死的值，只注册了 1e-5 和 1e-6；
- **数据类型对**：输入和权重的类型要通过 `extra_check`；
- **pass 打开了**：`fuse_norm_quant` 为真。默认配置下它为假，[什么时候为真](/stateless-operators-rmsnorm-activation-and-rope.html#2-开编译参考实现能被融合)在《无状态小算子——RMSNorm、激活与 RoPE》里讲。

任何一条不满足，就保留原来的图，交给 lowering 和 Inductor。

归一化和量化在图里的样子不一样。归一化总是一个完整的 `fused_add_rms_norm` 节点，不管优先级表选谁，模式只写一份。量化没有这样的整节点，默认配置下在图里就是散开的几个原语，所以 vLLM 的 `MatcherQuantFP8` 按 `quant_fp8` 的开关准备两种样子：打开时找 `_C.static_scaled_fp8_quant` 这一个节点，关着时找 `QuantFP8.forward_native` 追踪出来的那几个原语。

匹配时看到的 FX 节点（`getitem`、`auto_functionalized`）和模式的源码在[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#3-怎样认出一段计算)。

**后面几类算子里的例子**：`vllm/compilation/passes/fusion/` 下还有把 all-reduce 和它后面的 RMSNorm 换成一次融合调用的 `AllReduceFusionPass`（[《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html)），以及 `AttnQuantFusionPass`（attention 的输出接量化）、`RopeKVCacheFusionPass`（RoPE 接写 KV cache）。

### 3. 在模型代码里直接调融合算子

前两种办法都要开编译。第三种不依赖编译器：模型代码自己把两步写成一次调用。

#### 3.1 模型代码怎样写

vLLM v0.35.0 的 `LlamaMLP.forward` 就是这样处理「激活 + 给下一个线性层做输入量化」的。它和「RMSNorm + 量化」是同一类融合，只是前一步从归一化换成了激活：

```python title="vllm/model_executor/models/llama.py：LlamaMLP.forward（v0.35.0）"
def forward(self, x):
    x, _ = self.gate_up_proj(x)
    # !ref mf-call
    x = maybe_fused_act_quant(self.act_fn, x, self.down_proj)
    x, _ = self.down_proj(x)
    return x
```

[这一行](#mf-call)把激活 `self.act_fn`（`SiluAndMul`）和它下游的线性层 `self.down_proj` 一起交给 `maybe_fused_act_quant`。它拿两样东西拼成一个键，到表里查有没有融合 kernel：

![_FUSED_ACT_QUANT 的键与值，以及三种 down_proj 各走哪一支](/img/in-post/operator-implementation-routes-lookup-fused-act.svg)

#### 3.2 `maybe_fused_act_quant` 的源码

```python title="vllm/model_executor/layers/fusion/fused_act_quant.py：maybe_fused_act_quant（v0.35.0，节选）"
def maybe_fused_act_quant(act_fn, x, linear):
    # !ref mf-key
    key = get_input_quant_key(linear)
    if key is not None:
        registry_key = (type(act_fn), key)
        # !ref mf-lookup +1
        producer = _FUSED_ACT_QUANT.get(registry_key)
        support = _FUSED_ACT_QUANT_SUPPORT.get(registry_key)
        if producer is not None and (support is None or support(act_fn, x, linear)):
            # !ref mf-fused
            return producer(x, linear)
    # !ref mf-plain
    return act_fn(x)
```

节选去掉了类型注解和文档字符串。

**说明**：

1. [问下游的线性层](#mf-key)：你的 kernel 能直接接收哪种已经量化好的输入。线性层选定 kernel 后，把这个量化键登记在层上（同目录 `quant_activation.py` 的 `expose_input_quant_key`）；kernel 要自己量化输入时不登记，这里拿到 `None`；
2. [查两张表](#mf-lookup)：键是（激活的类型，量化键）。`_FUSED_ACT_QUANT` 给出融合 kernel 的调用函数，例如（`SiluAndMul`，静态 per-tensor FP8）对应 `_C.silu_and_mul_quant`；`_FUSED_ACT_QUANT_SUPPORT` 给出可选的输入检查，例如要求输入是连续的 bf16；
3. [查到就调融合 kernel](#mf-fused)，返回一个 `QuantizedActivation`：量化后的数据、scale、原来的数据类型和形状、量化键。`down_proj` 的 kernel 认得这个类型，直接拿去做矩阵乘，不再量化一遍；
4. [查不到就照常调激活](#mf-plain)，线性层自己量化。所以模型代码可以无条件这样写，没量化的 Llama 3 8B 走的就是这一支。

#### 3.3 哪些线性层能接收量化好的输入

不是每个线性层的 kernel 都登记量化键。基类的 `input_quant_key` 返回 `None`，意思是「我自己量化输入」；v0.35.0 里返回一个键的有这些：

| 登记的键 | 线性层 kernel |
|---|---|
| 静态 per-tensor FP8 | `scaled_mm/` 下 CUTLASS 的 `CutlassFP8ScaledMMLinearKernel`、PyTorch 的 per-tensor 版、FlashInfer |
| 动态 per-token FP8 | 同一个 `CutlassFP8ScaledMMLinearKernel`、`scaled_mm/aiter.py` 里的三个 per-token kernel |
| 128 个一组的动态 FP8 | `CutlassFp8BlockScaledMMKernel`（不需要补齐 token 数时） |
| NVFP4 | `nvfp4/` 下的 PyTorch、CUTLASS，以及 FlashInfer 的四个 |
| MXFP8 | `mxfp8/` 下的 PyTorch（只在 CUDA 上）、FlashInfer 的两个、AITER 的两个、`rocm_native.py` 的一个 |

表：登记了输入量化键的线性层 kernel（vLLM v0.35.0，目录都在 `vllm/model_executor/kernels/linear/` 下）

登记了键，也还要 `_FUSED_ACT_QUANT` 里有对应的一项才会融合：动态 per-token FP8 和 MXFP8 在表里没有，仍走「只算激活」那一支，由线性层自己量化。

`vllm/model_executor/layers/fusion/` 这个目录是 v0.35.0 里这类手写融合的落点，一共 5 个文件：

| 文件 | 内容 |
|---|---|
| `fused_act_quant.py` | `maybe_fused_act_quant` 和那两张表 |
| `quant_activation.py` | `QuantizedActivation`，以及线性层登记、查询、校验量化键的三个函数 |
| `act_nvfp4_quant.py` | 激活 + NVFP4 量化的 Triton kernel |
| `relu2_fp8_quant.py` | ReLU² + 静态 FP8 量化 |
| `mm_input_norm.py` | 多模态输入的归一化，合成一次按通道的仿射变换 |

Table: vllm/model_executor/layers/fusion/ 下的文件（v0.35.0）

`fused_act_quant.py` 的文件说明把它叫作 `ActivationQuantFusionPass` 的手写对应物：这里融合了，激活和量化在图里就已经是一个调用，编译器的 pass 不会再去融同一处。

### 4. 三种融合办法的对比

| 融合办法 | 融合后的 kernel 是谁写的 | 要交什么 | 不开编译时 | 融合范围 |
|---|---|---|---|---|
| 编译器自动融合 | 编译器生成 | 不用交，参考实现用原语写就行 | 不生效 | 由编译器按依赖和调度决定 |
| 图上按模式替换 | 人写的或库里的 | 一个融合 kernel，加一个匹配模式 | 不生效 | 只有模式里写明的几步 |
| 模型代码里直接调 | 人写的或库里的 | 一个融合 kernel，加调用点或表里的一行 | 生效 | 只有融合算子包含的几步 |

Table: 三种融合办法的对比

**说明**：对只用模型的人，前两种是看不见的，模型代码一个字都不用改。对写算子的人，只有第一种不用干活，后两种都要先有一个融合 kernel，也就是回到第二章的「直接手写」或「调外部库」。

## 四、一段计算怎么选

第二章的三条路线和第三章的融合办法是两个独立的选择。这一章把它们放进同一张图、同一张表里组合，再给出一段计算怎么选的判断。

### 1. 路线与融合办法的组合

![三条实现路线与融合办法的组合：加残差、RMSNorm、量化三步的 kernel 数与读写量](/img/in-post/operator-implementation-routes-routes-grid.svg)

**说明**：

- 列是实现路线，行是融合办法。格子里的字节数是 T = 64 时的估算：原语组合不融合时按逐步物化记账，其余按主体张量单次读写记账；
- 「编译器自动融合」只有原语组合一格能用：手写的和库里的 kernel 对编译器不透明，它看不进去，也就没法把前后的计算并进来；
- 「图上按模式替换」和「模型代码里直接调」换进来的都是写好的融合 kernel，所以只有后两列能用。它们只融事先写好的那几步，换一种量化方式、后面多一个逐元素操作，就要另一个 kernel；
- vLLM v0.35.0 没有在模型代码里直接调「加残差 + RMSNorm + 量化」，那一行举的是「激活 + 量化」的例子。

| 组合 | 例子里的写法 | T = 64 时的 kernel 数与估算读写量 | 主要代价 |
|---|---|---|---|
| 原语组合，不融合 | `fused_add_rms_norm` 与 `QuantFP8.forward_native` 的函数体 | CPU 追踪 16 次 ATen 调用，21.75 MiB | 逐个调用、物化中间结果 |
| 原语组合 + 编译器自动融合 | 同样的原语，交给 `torch.compile` | 融成 1 个时，1.75 MiB | 编译时间；单点性能取决于编译器 |
| 直接手写，不融合 | `_C.fused_add_rms_norm` 加 `_C.static_scaled_fp8_quant` | 2 个，2.75 MiB | 人力；每块硬件一份；挡住编译器 |
| 直接手写 + 图上按模式替换 | `RMSNormQuantFusionPass` 把子图换成 `_C.fused_add_rms_norm_static_fp8_quant` | 1 个，1.75 MiB | 每种组合一个 kernel 加一个模式 |
| 调外部库，不融合 | ROCm 上 AITER 的加残差与 RMSNorm，量化另算 | 看库里有什么 | 版本钉、布局约定跟着库 |
| 调外部库 + 图上按模式替换 | Blackwell 上 FlashInfer 的 `add_rmsnorm_fp4quant`（NVFP4） | 1 个 | 同上，再加一个模式；库没有的组合做不了 |

Table: 加残差、RMSNorm、量化三步的几种组合（主体张量单次读写模型）

**说明**：

- 字节数按主体张量每次读写只计一遍，权重和 scale 的按行摊销项略去。这是数据搬运模型，不是实测 HBM 流量。两个手写 kernel 时，归一化结果要写回 HBM 再被量化 kernel 读出，每元素 11 字节，[逐个张量的图](/stateless-operators-rmsnorm-activation-and-rope.html#2-开编译参考实现能被融合)在《无状态小算子——RMSNorm、激活与 RoPE》；
- 玩具那一行走表里前四种组合，FP8 结果都是 [88, 88, 448, 352]：原语的两种按参考实现的顺序舍入，手写的两种用手写 kernel 的顺序，中间值差的那一位被截断吃掉了。

### 2. 融合交给编译器，还是写进模型代码

第三章的三种办法，按「谁保证融合发生」可以归成两类：编译器自动融合和图上按模式替换都发生在编译器里，模型代码里看不出哪里融合了；第三种写在模型代码里。vLLM 正在从前一类往后一类移。

vLLM 在 [RFC #42770](https://github.com/vllm-project/vllm/issues/42770)（2026-05-15 提出）里调整了模型的开发方式，和本文有关的是两条：

1. **不再要求整图 `torch.compile`**，融合直接写在模型代码里（RFC 的说法是「fusion should be expressed directly in model code」）。RFC 同时说明，局部相邻算子的融合有收益时仍会用 `torch.compile`；
2. **模型代码按硬件厂商分开**，每家按自己手里的 kernel 设计融合，目录形如 `models/<模型>/<厂商>/model.py`。

v0.35.0 里能看到的落地：`vllm/models/` 下有 20 个模型目录和一个 `common`，其中 19 个有 `nvidia/` 子目录，15 个有 `amd/`；`deepseek_v4` 有 `nvidia`、`amd`、`cpu`、`xpu`、`common` 五个。老的模型定义仍在 `vllm/model_executor/models/`，其中 128 个文件带 `@support_torch_compile`，Llama 是其中之一；默认档位也仍是 O2。所以 v0.35.0 是两种做法并存的状态。

两种做法各有代价：

| 对比项 | 融合交给编译器 | 融合写进模型代码 |
|---|---|---|
| 模型代码 | 只写原语和单个层，一份代码各种硬件共用 | 调用点写明融合算子；按 RFC 的方向，每家硬件一份模型代码 |
| 融合是否发生由谁保证 | Inductor 的调度，或模式能否匹配上；模型代码稍有变化，模式可能不再匹配 | 调用点自己：查表查到就融合，和图的形状无关 |
| 新增一种组合要交什么 | Inductor：什么都不用交<br/>融合 pass：一个 kernel 加一个模式 | 一个 kernel，加表里的一行或模型代码里的一处调用 |
| 不开编译时 | 没有融合 | 照样融合 |
| 启动时间 | 要等整图编译 | 不依赖整图编译 |
| 主要代价 | 要维护一批 pass；受编译器能力限制；启动慢 | 每个模型、每种硬件各写一份；融合点分散在模型代码里 |

Table: 融合交给编译器与写进模型代码的对比

**说明**：

- RFC 给出的理由主要有三条：靠编译器 pass 和抽象层做融合、选 kernel，让代码变得不透明、难优化；一份模型定义在每种硬件上都跑好并不现实，不同硬件适合的融合方式不同；整图编译拖慢启动，也带来编译器固有的限制；
- 代价是「每种组合一个 kernel」变成「每个模型、每种硬件一份模型代码加若干 kernel」。RFC 自己列的目录结构就是按模型、按厂商分的；
- 这是 vLLM 当前的方向性取舍，不改变第二章数字节的账：一段带宽受限的计算，要省的仍然是中间结果的那次写回和读出。变的是由谁来保证这次融合发生：以前是编译器，现在越来越多由模型代码直接写明。对写算子的人，结论是**融合 kernel 仍然要写，接进去的位置从「注册一个模式」变成「在模型代码里调用」**。

### 3. 判断图：一段计算怎么选

**三条路线不互斥**：开编译时，同一张图里 RMSNorm 可以用原语写、由 Inductor 融合，没量化的矩阵乘由 cuBLAS 做，attention 调 FlashAttention 或 FlashInfer，三者共存。要定的是每一段计算怎么选：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一段计算怎样选实现路线与融合办法
flowchart TB
    S["<b>一段要实现的计算</b><br/>• 先用原语写出参考实现<br/>• 它是语义、对拍基准和兜底"]
    Q0{"这一段在每步都跑的热路径上吗"}
    E["<b>原语组合</b><br/>• 参考实现直接跑<br/>• 新硬件先跑通时也用它"]
    Q1{"它的耗时由什么决定"}
    Q2{"运行时开编译吗"}
    Q3{"Inductor 从原语生成的够快吗"}
    G["<b>原语组合 + 编译器自动融合</b><br/>• 归一化、激活、量化的各种组合<br/>• 不用再写别的"]
    Q5{"现成的库覆盖这种算子、数据格式和硬件吗"}
    L["<b>调外部库</b><br/>• 矩阵乘、attention、MoE 专家计算<br/>• 交封装、版本钉、能力声明"]
    H["<b>直接手写</b><br/>• 语言怎么选见第二章第 6 节"]
    Q4{"它前后有能并进来的小算子，而且省下的读写值得吗"}
    P["<b>补一个融合 kernel</b><br/>• 开编译：图上按模式替换<br/>• 不开编译：在模型代码里直接调"]
    K["保持一个不透明调用"]
    S --> Q0
    Q0 -- "否" --> E
    Q0 -- "是" --> Q1
    Q1 -- "搬多少字节：归一化、激活、量化" --> Q2
    Q1 -- "做多少运算：矩阵乘、attention" --> Q5
    Q2 -- "是" --> Q3
    Q2 -- "否" --> Q5
    Q3 -- "是" --> G
    Q3 -- "否" --> Q5
    Q5 -- "是" --> L
    Q5 -- "否" --> H
    L --> Q4
    H --> Q4
    Q4 -- "是" --> P
    Q4 -- "否" --> K
```

**说明**：每个分支在 vLLM v0.35.0 里的依据。

- **不在热路径上的留给原语**：参考实现本来就要写，每步跑不到的计算不值得再写一份；
- **先分清耗时由什么决定**：归一化、激活、量化每个元素只做几次运算，耗时由搬多少字节决定，能不能和前后融合比单个 kernel 快不快重要。矩阵乘、attention、MoE 专家计算的耗时由运算量决定，要的是贴着硬件专用指令写的 kernel；
- **小算子开编译时先交给编译器**：即使库里有它的 kernel 也一样。AITER 和 Oink 都有 RMSNorm，但 vLLM 开编译时把 `custom_ops` 设成 `none`、优先级表设成 `["native"]`，让 Inductor 去融（[「开编译：参考实现能被融合」](/stateless-operators-rmsnorm-activation-and-rope.html#2-开编译参考实现能被融合)）；
- **编译器不够快时换回手写或库**：H100 上分组量化的手写 CUDA kernel 比原语实现快，vLLM 对块量化模型自动换回手写（[「例外」](/stateless-operators-rmsnorm-activation-and-rope.html#3-例外单点快得多时打开-customop-再用融合-pass-补回来)）；
- **小算子不开编译时用单个的手写或库 kernel**：默认名单是 `["vllm_c", "native"]`，有手写 kernel 就用，没有就退回原语（[「不开编译：手写 kernel 单点快」](/stateless-operators-rmsnorm-activation-and-rope.html#1-不开编译手写-kernel-单点快)）；
- **大算子先问库**：第二章第 7 节的表里，矩阵乘、attention、MoE 专家计算都有库。这些 kernel 贴着每一代硬件的专用指令，库的维护者随硬件更新，自己追不划算。库没有覆盖的格式或硬件才手写；
- **不透明的调用旁边有能并进来的小算子时补一个融合 kernel**：`FUSED_OPS` 里的 4 个手写融合算子和 FlashInfer 的 `add_rmsnorm_fp4quant` 都是这样进来的。开编译时由融合 pass 把它换进图，不开编译时模型代码直接调它（[上一节](#2-融合交给编译器还是写进模型代码)）。

### 4. 边界：把整个模型导出给图编译器是另一类做法

前面的路线和融合办法都是**算子级**的：模型始终是 PyTorch 进程里的一个 `nn.Module`，一段一段地选实现，哪一段没有专用 kernel 就退回原语。另一类做法是**整图级**的：把整个模型导出成一张静态图（常见的是 [ONNX](# "tip: Open Neural Network Exchange，一种与框架无关的模型文件格式：一张由标准算子组成的静态计算图加权重。")），交给另一个运行时（TensorRT、ONNX Runtime、TVM 等）去融合、选 kernel、排内存，推理时不再经过 PyTorch。两者的区别：

| 对比项 | 算子级（本文） | 整图级（导出给图编译器） |
|---|---|---|
| 模型在哪里执行 | PyTorch 进程里，逐个算子或逐段编译后的 kernel | 另一个运行时里，执行它自己编译出的整张图 |
| 谁选实现、谁做融合 | 引擎和 `torch.compile`，按算子逐段定 | 图编译器，对整张图一次定完 |
| 缺一个算子时 | 这一段退回原语，别的段不受影响 | 要给那个运行时补一个算子或插件，否则这张图导不出或跑不了 |
| 一个新算子交什么 | 本文和[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html)讲的那些 | 导出规则，加上目标运行时里的实现 |

Table: 算子级实现路线与整图级导出的区别

vLLM 不走整图级：v0.35.0 的 `vllm/` 下没有对 TensorRT、ONNX Runtime 的调用，`torch.compile` 改写的也只是 PyTorch 自己的图，分页的 KV cache、每步变化的 batch、采样都留在 Python 一侧。本系列后面各篇讲的也都是算子级的实现。

## 五、本文小结

1. **两个问题分开答**：kernel 从哪来，有三条路线（原语组合、直接手写、调外部库）；怎样和前后的算子融合，有三种办法（编译器自动融合、图上按模式替换、在模型代码里直接调融合算子）。
2. **数字节，不数运算**：归一化、激活、量化每个元素只做几次运算，耗时由搬多少字节决定。「加残差 + RMSNorm + 静态 FP8 量化」逐步物化每元素 87 字节，两个手写 kernel 是 11 字节，合进一个 kernel 是 7 字节。
3. **原语组合总是要有的**：它是语义、对拍基准和兜底，凡是后端支持这些原语的硬件都能跑。
4. **直接手写交的是 kernel、Python 入口、对拍测试和接入办法**，每块硬件、每种组合各一份；它对编译器不透明。
5. **调外部库交的是封装、版本钉和能力声明**：vLLM v0.35.0 的矩阵乘、attention、MoE 专家计算大多来自 cuBLAS、FlashInfer、FlashAttention、DeepGEMM、AITER、oneDNN、zentorch。换来的是不用自己随硬件换代写 kernel，锁定的是库的布局约定、版本和功能边界。
6. **能合成一个 kernel，靠的是依赖只在一行之内**：一行的线程在共享内存里交换部分和就能往下走，行与行之间不用等。
7. **后两种融合办法都是查表**：`FUSED_OPS` 的键是（量化方式，有没有加残差），由 pass 在图上查；`_FUSED_ACT_QUANT` 的键是（激活类型，下游线性层登记的量化键），由模型代码在运行时查。键不在表里，就不融合。
8. **小算子开编译时默认交给编译器**：能不能和前后融合比单个 kernel 快不快重要，所以 vLLM 开编译时默认用原语写的参考实现，不开编译时才默认用手写 kernel。
9. **三条路线不互斥**，同一张图里各段可以走不同的路线。它们都是算子级的做法；把整个模型导出给 TensorRT、ONNX Runtime 这类图编译器是另一类，vLLM 不走。

**落地顺序**：

1. 先用 PyTorch 原语写出参考实现，它是语义、对拍基准，也是任何平台上的兜底。不在热路径上的计算到这一步为止；
2. 分清这一段的耗时由什么决定：归一化、激活、量化由搬多少字节决定，矩阵乘、attention 由运算量决定；
3. 搬字节的小算子，开编译时先看 Inductor 从原语生成的结果够不够，够就不再写；
4. 不够、不开编译，或者是算运算量的大算子：查现成的库有没有覆盖这种算子、数据格式和硬件，有就写封装、钉版本、写能力声明，没有再选一种语言手写；
5. 手写或库里的 kernel 前后有能并进来的小算子、省下的读写又值得时，补一个融合 kernel，用融合 pass 换进图，或在模型代码里直接调。

## 六、自测

1. kernel 的三个来源是什么？和前后的算子融合有哪三种办法？其中哪一种不开编译也能用？

   <details markdown="1"><summary>答案</summary>
   三个来源：后端已有的原语、自己手写、外部库。三种融合办法：编译器自动融合原语；pass 在图上按模式把一段子图换成写好的融合 kernel（手写的如 `_C.fused_add_rms_norm_static_fp8_quant`，库里的如 FlashInfer 的 `add_rmsnorm_fp4quant`）；在模型代码里直接调融合算子。前两种都要开编译，只有第三种不开编译也能用。
   </details>

2. 把「加残差、RMSNorm、量化」合进一个 kernel，省下的是运算还是读写？为什么这对它特别有用，对矩阵乘就没那么要紧？

   <details markdown="1"><summary>答案</summary>
   省的是读写，运算一次都没少：中间结果留在寄存器和共享内存里，不用写回 HBM 再读出来。这段计算的算术强度在 1 FLOP/B 上下，远低于 H100 约 20 FLOP/B 的比值，耗时由搬多少字节决定，所以少搬就快。矩阵乘每搬 1 字节要做很多次运算，耗时由运算量决定，少一写一读影响不大。
   </details>

3. 本文场景（T = 64）下，CPU eager 追踪到多少次 ATen 调用？逐步物化、融成一个 kernel、拆成两个手写 kernel，三种口径各估算读写多少数据？

   <details markdown="1"><summary>答案</summary>
   元素数 64 × 4096 = 262,144。逐步物化：CPU 追踪到 16 次 ATen 调用，每元素 87 字节，共 21.75 MiB。若融成一个 kernel：主体输入输出每元素 7 字节，共 1.75 MiB。拆成两个手写 kernel：每元素 11 字节，共 2.75 MiB。这些是读写量估算。
   </details>

4. 一行 `x` = [0, 1, 2, 3]、`residual` = [1, 1, 1, 1]、`weight` = [1, 0.5, 1.7, 1]，静态 scale 为 0.004。按参考实现做「加残差 + RMSNorm + FP8 量化」，FP8 输出是什么？哪个数被截断了？

   <details markdown="1"><summary>答案</summary>
   和是 [1, 2, 3, 4]，平方的均值 7.5，系数 0.36515，乘 weight 后为 [0.36523, 0.36523, 1.85938, 1.46094]。乘 250 得 [91.3, 91.3, 464.8, 365.2]；第三个超过 448，截成 448。转 FP8（64 到 128 间隔 8，256 到 448 间隔 32）得 [88, 88, 448, 352]。
   </details>

5. `fused_add_rms_norm_static_fp8_quant_kernel` 处理一行 [1, 2, 3, 4]（已加完残差），一个 block 有 2 个线程。两个线程各拿哪几个下标，部分和各是多少？为什么要有 `__syncthreads()`？

   <details markdown="1"><summary>答案</summary>
   循环写的是 `idx = threadIdx.x; idx += blockDim.x`，所以线程 0 拿下标 0、2，部分和 1 + 9 = 10；线程 1 拿下标 1、3，部分和 4 + 16 = 20。`BlockReduce` 把它们加成 30，线程 0 算出缩放系数 0.36515 写进共享内存。另一个线程也要用这个系数，`__syncthreads()` 保证它在线程 0 写完之后才读。
   </details>

6. 调外部库这条路线，自己要交哪三样东西？vLLM v0.35.0 把 FlashInfer 的 `add_rmsnorm_fp4quant` 接进来时，要满足哪几个条件它才会被换进图？

   <details markdown="1"><summary>答案</summary>
   三样：一层薄封装（把张量整理成库要的类型和形状，注册成 PyTorch 算子并带 Fake 实现）、版本钉（`requirements/cuda.txt` 的 `flashinfer-python==0.7.6.post1`）、能力声明。条件有四个：平台是 CUDA；PyTorch 有 `float4_e2m1fn_x2` 这个数据类型；`has_flashinfer()` 为真；GPU 是 Blackwell（`has_device_capability(100)`）。前三个决定这个算子注册不注册，第四个决定 `RMSNormQuantFusionPass` 注册不注册对应的模式。此外 `fuse_norm_quant` 要为真，图里要真有「`fused_add_rms_norm` 后接 NVFP4 量化」这一段。
   </details>

7. `fused_add_rms_norm` 的参考实现是用原语写的，为什么 AOTAutograd 之后它在图里还是一个节点？如果融合 pass 排在 `VllmIRLoweringPass` 之后，会怎样？

   <details markdown="1"><summary>答案</summary>
   模型里调的是注册过的 PyTorch 算子 `torch.ops.vllm_ir.fused_add_rms_norm`，它挂在 `CompositeExplicitAutograd` 键上，AOTAutograd 只拆 `CompositeImplicitAutograd` 键上的算子。如果先 lowering，节点已经变成一串原语或一次 `_C` 调用，融合 pass 按 `fused_add_rms_norm` 写的模式就匹配不上了。
   </details>

8. `down_proj` 的 kernel 登记的量化键是动态 per-token FP8（`kFp8DynamicTokenSym`），激活是 `SiluAndMul`。`maybe_fused_act_quant` 会融合吗？返回的是什么，量化由谁做？

   <details markdown="1"><summary>答案</summary>
   不会。键是（`SiluAndMul`，`kFp8DynamicTokenSym`），`_FUSED_ACT_QUANT` 里没有这一项，走最后一句 `return act_fn(x)`，返回 bf16 的激活结果，量化由 `down_proj` 自己做。要让它融合，得写一个「SwiGLU 激活 + 动态 per-token FP8 量化」的 kernel，再往表里加一行。
   </details>

[^q0]: kernel 从哪来有三条路线：原语组合、直接手写、调外部库。先用原语写参考实现，它总是要有的。矩阵乘、attention、MoE 专家计算这类贴着硬件代际的算子，库里有就调库，没有才手写。归一化、激活、量化这类带宽受限的小算子，开编译时就用原语，交给编译器和前后的算子融合；编译器生成的不够快，或者不开编译而这一段在热路径上，才用库或手写的 kernel。详见[第二章](#二三条实现路线)和[第四章](#四一段计算怎么选)。

[^q1]: 编译器自动融合由 Inductor 生成融合 kernel，只要参考实现是原语写的，什么都不用交，但要开编译。图上按模式替换由一个 pass 认出子图、换成写好的融合 kernel，要交一个 kernel 加一个模式，也要开编译。在模型代码里直接调，由调用点自己查表，查到就调融合 kernel，要交一个 kernel 加表里的一行，不开编译也生效。详见[第三章](#三和前后的算子融合)。

[^q2]: 手写 kernel 比编译器生成的快，只在它单独跑的时候成立。编译器看不进手写 kernel 里面，不能把它和前后的计算合进一个 kernel，中间结果就要多写一次、多读一次显存；归一化这类计算的耗时恰好由读写量决定，省下的这一写一读比单个 kernel 快一点更值钱。不开编译时没有人做融合，才默认用手写的。详见[编译器自动融合](#1-编译器自动融合inductor-把原语融成一个-kernel)和[判断图](#3-判断图一段计算怎么选)。
