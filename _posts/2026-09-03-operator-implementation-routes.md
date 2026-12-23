---
layout: post
series: operator-development
title: "算子开发（01）：算子的实现路线"
subtitle: "Operator Implementation Routes: Composing Primitives, Hand-Written Kernels, External Libraries, and How They Fuse"
tags: [Operator, Kernel, vLLM, PyTorch, Inductor, Triton, CUTLASS, AI-Infra]
catalog: true
updated: 2026-12-23
---

> **更新 @2026-12-23**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。

[《算子开发：从一个 kernel 到接进训练与推理引擎》](/operator-development-from-kernel-to-engine.html)的总纲讲的是**怎么接**：一个算子怎样被引擎选中、调到。这一篇讲**怎么实现**：手里有一段计算，怎样得到一个能在 GPU 上跑、又跑得快的 [kernel](# "tip: 在 GPU 上由成千上万个线程并行执行的一个函数。CPU 每调用一次叫一次启动（launch），第二章第 2 节的背景提示有 GPU 怎样执行它。")。

要回答两个问题：

1. **kernel 从哪来？** 有三条路线：用 PyTorch 原语拼、自己手写、调外部库；
2. **怎样和前后的算子融合？** 融合指把相邻的几步放进同一个 kernel，中间结果不用写回显存再读出来。有三种办法：交给编译器、在编译图上按模式替换、在模型代码里直接调融合算子。

后面各篇讲低比特线性层、attention 后端、MoE 层「现有几种实现各是怎么做的」时，用的就是这些名字。

例子保持最小：Llama 解码层里带残差的那次归一化，并假设模型是 FP8 静态量化的（激活用一个 per-tensor 的 scale；FP8 和 scale 是什么，第二章第 2 节讲）：

```python title="vllm/model_executor/models/llama.py：LlamaDecoderLayer.forward 里带残差的归一化（v0.35.0，节选）"
hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
hidden_states = self.mlp(hidden_states)
```

第一行做两件事：`residual = hidden_states + residual`，再对和做 RMSNorm（均方根归一化：每一行除以这一行的均方根，再逐维乘一个可学习的 `weight`；公式和手算在[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#二rmsnorm-算什么)）。第二行的 `mlp` 第一步是 `gate_up_proj` 这个 FP8 线性层，它要先把输入量化成 FP8 才能做矩阵乘。所以从 bf16 的 `hidden_states` 到 FP8 的矩阵乘输入，中间是三步逐元素或按行的计算：**加残差、RMSNorm、量化**。全文都用这三步做例子，手算时把一行缩到四个数。本文的核心问题是：

> **同一段计算有哪几种做法，各在什么时候选？[^q0] 手写的 kernel 用什么写、怎么写，一个算子团队应该押注哪几种技术栈？[^q1] 写好之后怎样让 Python 调到，什么情况下才需要把它注册成 PyTorch 算子？[^q2]**

同一块 H100 上，vLLM v0.35.0 对这三步的默认做法有两种，取决于开不开编译：

- **开编译**（默认，优化档位 `-O2`）：引擎启动时用 `torch.compile` 把模型编译一遍，之后每一步跑编译出来的 kernel。这三步用的是原语写的代码，由编译器 [Inductor](# "tip: torch.compile 的默认后端编译器：拿到 PyTorch 原语组成的计算图，把能合并的操作合成少数几个 kernel，在 GPU 上生成 Triton 代码。") 融合成一个 [Triton](# "tip: OpenAI 开源的 GPU kernel 语言，用 Python 写，以一块数据（tile）为单位编程，首次调用时编译成 GPU 机器码。") kernel；
- **不开编译**（部署者加 `--enforce-eager` 或 `-O0`）：模型按 PyTorch 的 eager 方式逐个算子执行。这三步用的是手写的 CUDA kernel。

为什么开了编译反而不用手写的 kernel？原因是下面这句话，完整的账在[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#五什么时候选哪种实现)里算：

> **手写 kernel 比编译器生成的快，只在它单独跑的时候成立。一个不透明的手写 kernel 会挡住编译器的跨算子融合，所以「快不快」要放到整张图上算。**

**不透明**是说：编译器只知道一个手写 kernel 的输入输出形状，看不到它里面算什么，所以没法把它和前后的计算合进一个 kernel，只能原样调用它。编译器是从算子的 Fake 实现知道形状的，见[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#5-fake-实现编译时只推形状)。

## 一、总览

本文按**一段计算从哪里拿到 kernel、怎样接进模型**来组织：第二章用「加残差、RMSNorm、量化」三步把三条实现路线各走一遍；第三章讲有了 kernel 之后怎样和前后的算子融合；第四章展开「直接手写」，用同一个 RMSNorm 看几种技术栈各怎么写；第五章讲写出来的 kernel 怎样让 Python 调到；第六章给出一段计算走哪条的判断，并划清它们和「把整个模型导出给图编译器」的边界。选定之后，运行时还有几件事要知道：融合 pass 的内部机制、不透明算子在编译器一侧的代价、与 [CUDA Graph](# "tip: CUDA 的一种执行方式：先把一串 kernel 启动连同它们读写的显存地址录下来，之后整串一次重放，省掉 CPU 逐个启动的开销。vLLM 开编译时默认用它。") 的配合，它们在[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：三条实现路线、与前后算子的融合、手写的技术栈、Python 入口与选择
flowchart TB
    C2["<b>三条实现路线（第二章）</b><br/>• 原语组合<br/>• 直接手写<br/>• 调外部库"]
    C3["<b>和前后的算子融合（第三章）</b><br/>• 编译器自动融合<br/>• 图上按模式替换<br/>• 在模型代码里直接调融合算子"]
    C4["<b>手写的技术栈（第四章）</b><br/>• 写一个 kernel 要做的六个决定<br/>• 同一个 RMSNorm 的几种写法<br/>• 各自锁定什么，押注几种"]
    C5["<b>手写的 kernel 怎样让 Python 调到（第五章）</b><br/>• 注册成 PyTorch 算子<br/>• 直接调 Python 函数<br/>• import 外部库的包"]
    C6["<b>一段计算怎么选（第六章）</b><br/>• 路线与融合办法的组合<br/>• 判断图<br/>• 边界：整模型导出给图编译器"]
    C2 -- "单个 kernel 有了，怎样少读写几遍显存" --> C3
    C3 -- "融合 kernel 要自己写时，用什么写、怎么写" --> C4
    C4 -- "写出来的 kernel 怎样被模型代码调用" --> C5
    C5 -- "都见过之后，每一段计算怎么定" --> C6
    classDef route fill:#fff3e0,stroke:#b45309
    classDef hand fill:#e8f5e9,stroke:#2e7d32
    classDef pick fill:#e3f2fd,stroke:#1565c0
    class C2,C3 route
    class C4,C5 hand
    class C6 pick
```

**说明**：

- **三条实现路线**：kernel 从哪来。原语组合用后端已有的，直接手写是自己写，调外部库是用别人写好的（[第二章](#二三条实现路线)）。
- **和前后的算子融合**：把相邻几步合进一个 kernel 的三种办法，以及 vLLM 的 IR 算子为什么要推迟展开（[第三章](#三和前后的算子融合)）。
- **手写的技术栈**：GPU 上七种技术栈和 CPU 上的写法，用同一个计算对照着读代码，再比较换来什么、锁定什么（[第四章](#四手写的技术栈)）。
- **手写的 kernel 怎样让 Python 调到**：三种入口，以及什么情况下才需要把 kernel 注册成 PyTorch 算子（[第五章](#五手写的-kernel-怎样让-python-调到)）。
- **一段计算怎么选**：路线和融合办法怎样组合，kernel 数、读写量和代价，一张判断图，以及算子级做法和整图导出的边界（[第六章](#六一段计算怎么选)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 三条实现路线 | 两个问题：kernel 从哪来，怎样和前后的算子融合<br/>例子：场景、FP8 与一行的手算<br/>原语组合：CPU eager 下 16 次 ATen 调用<br/>直接手写：一行两遍循环，手写要交什么<br/>调外部库：薄封装、版本钉、能力声明<br/>vLLM 里由什么开关选到哪种实现 |
| 三 | 和前后的算子融合 | 编译器自动融合：按行规约与融合<br/>延迟展开：IR 算子为什么保留整节点<br/>图上按模式替换：`FUSED_OPS` 表<br/>在模型代码里直接调融合算子 |
| 四 | 手写的技术栈 | vLLM v0.35.0 里 GPU 上用到的七种<br/>写一个 kernel 要做的六个决定<br/>CUDA C++、Triton、Helion、TileLang、CuTe DSL 各写一遍 RMSNorm<br/>CUTLASS 拼矩阵乘，CPU 上的手写<br/>从源码到机器码，各自换来什么、锁定什么，押注几种 |
| 五 | 手写的 kernel 怎样让 Python 调到 | 三种入口<br/>什么情况下才需要注册成 PyTorch 算子<br/>三种入口在编译图里的样子 |
| 六 | 一段计算怎么选 | 路线与融合办法的组合<br/>判断图<br/>边界：整模型导出给图编译器 |
| 七 | 本文小结 |  |
| 八 | 自测 | 9 道题 |

Table: 本文的章节安排

## 二、三条实现路线

本章用「加残差、RMSNorm、量化成 FP8」三步把三条路线各走一遍。三步的语义由两段只用 PyTorch 原语写的参考实现给出（第 3 节贴出），别的做法都要和它们对得上。

### 1. 两个问题：kernel 从哪来，怎样和前后的算子融合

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
- **直接手写和调外部库，看 kernel 由谁写、谁维护**，不看 Python 里怎么调。`_C.rms_norm` 在 Python 里也是一次函数调用，但 kernel 在 vLLM 自己的 `csrc/` 里，算直接手写；`from flashinfer import …` 调的 kernel 由 FlashInfer 维护，算调外部库；
- 本章的三条路线先不管融合，只看一段计算自己怎么实现；融合在[第三章](#三和前后的算子融合)。

### 2. 例子：加残差、RMSNorm、量化三步

后面三节都用同一个例子。这一节先讲清场景，再把三步在四个数上算一遍。

**场景**：Llama 3 8B（`hidden_size` 4096，32 层，`rms_norm_eps` 1e-5）的 FP8 静态量化版本，跑在一块 H100 上。decode（推理引擎每一步给每个请求生成 1 个 token 的阶段）一步有 64 个请求，每个请求 1 个 token 进模型，所以 `hidden_states` 和 `residual` 都是 `[64, 4096]` 的 bf16，各占 64 × 4096 × 2 B = 512 KiB；prefill（一次处理整段提示词的阶段）一个 8192 token 的 batch 时是 `[8192, 4096]`，各占 64 MiB。下文用 T 表示这一步的 token 数。

**FP8 和静态 scale**：FP8 是 8 位浮点数。H100 的 Tensor Core（GPU 上专做矩阵乘的单元）能直接算 FP8 × FP8 的矩阵乘，读的字节是 bf16 的一半，所以 FP8 模型的线性层要求输入也是 FP8。vLLM 用的 `float8_e4m3fn` 格式有 1 位符号、4 位指数、3 位尾数，最大只能表示 448，而且数越大越稀：64 到 128 之间每隔 8 才有一个可表示数，256 到 448 之间每隔 32 一个。所以 bf16 的激活不能直接转，要先除以一个 scale，把数值压到 ±448 以内再转；矩阵乘之后再乘回 scale。「静态 per-tensor」指整个激活张量共用一个 scale，而且这个 scale 是离线用样本数据标定好、存在权重文件里的常数，运行时不用再算（第 3 节有三种量化粒度的对比图）。

**手算一行**：一行只有 4 个数：`x` = [0, 1, 2, 3]，`residual` = [1, 1, 1, 1]，`weight` = [1, 0.5, 1.7, 1]（bf16 存不下 1.7，存成 1.703125），scale 取 0.004。加完残差正好是[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#2-四个数手算一遍)里手算的那一行 [1, 2, 3, 4]，`weight` 也相同，归一化的中间结果可以直接对照。下图每一步的数值都在 PyTorch 2.2.2（CPU）上按参考实现算过：

![加残差、RMSNorm、静态 FP8 量化在一行 4 个数上的逐步结果](/img/in-post/operator-implementation-routes-toy-three-steps.svg)

**说明**：

- 加残差得到的和 [1, 2, 3, 4] 有两个去处：交给 RMSNorm，同时作为新的 `residual` 传给下一层。所以这一段有两个输出；
- RMSNorm 里唯一要看整行的是求平方的均值 7.5，其余都是逐个元素算。这种把一行的许多数合成一个数的操作叫**规约**（reduction），求和、求最大值、求均值都是。RMSNorm 的公式见[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#1-公式与一行的循环)；
- 第三个数 1.85938 乘 250 是 464.8，超过 448，被截成 448：标定 scale 时见过的最大值是 448 × 0.004 = 1.792，这一行比它大。转成 FP8 后，矩阵乘看到的这一行相当于 [0.352, 0.352, 1.792, 1.408]（每个数乘回 0.004）；
- 三步里只有第二步要看整行，第一步和第三步都只看自己那个元素。所以**三步可以合进一个「一行交给一组线程」的 kernel**，至于由谁、在什么时候把它们合起来，是第三章的内容。

> [!NOTE] 背景：GPU 怎样执行一个 kernel，数据放在哪
>
> 一次 kernel 启动开出一个 **grid**，grid 由若干**线程块**（block）组成，每个 block 里有几十到上千个线程。同一个 block 的线程跑在同一个 SM（流式多处理器）上，能通过共享内存交换数据，并用 `__syncthreads()` 互相等；不同 block 之间没有便宜的办法互相等，只能各算各的。本文的 kernel 都是「一行交给一个 block」。数据可以放在下面几层，越往下越大、越慢：
>
> | 存储 | 谁能看见 | H100 的容量 | 带宽 |
> |---|---|---|---|
> | 寄存器 | 一个线程私有 | 每个 SM 256 KiB | 片上，最快 |
> | 共享内存（`__shared__`） | 同一个 block 的线程 | 每个 SM 最多 228 KB | 片上，比 HBM 高一个数量级 |
> | L2 缓存 | 整卡 | 50 MB | 片上，硬件自动缓存 |
> | HBM（显存） | 整卡，CPU 拷进拷出也在这里 | 80 GB | 约 3.35 TB/s（读写合计） |
>
> Table: H100 的存储层次（量级）
>
> 一个 kernel 结束，寄存器和共享内存里的东西就没了，要交给下一个 kernel 的结果只能写回 HBM。这就是融合省字节的原因：几步合在一个 kernel 里，中间结果留在寄存器和共享内存里。详见 GPU Kernel 工程系列的[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html#三线程层级gridblockthread)（grid、block、thread）、[《GPU 为什么这样设计——硬件结构与 Roofline》](/gpu-architecture-and-roofline.html#1-各级存储的位置容量带宽与延迟)（各级存储）和[《共享内存与 reduction——softmax、LayerNorm 与 online softmax》](/shared-memory-reduction-and-softmax.html#三shared-memoryblock-内的公共草稿纸)（共享内存与 block 内同步）。

### 3. 原语组合：参考实现本身就能跑

原语组合是只用 PyTorch 原语写，不写任何 kernel。三步的参考实现就是这么写的，前两步在 `vllm/ir/ops/layernorm.py`：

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
- eager 模式是不开编译时 PyTorch 的执行方式：Python 每调用一个原语，就立刻启动一个 kernel，算出一个完整的结果张量写进显存，下一个原语再从显存读回来。这样把中间结果整块写出去，叫**物化**。eager 不会把这串调用交给编译器做跨算子融合（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html#1-从-eager-到图)）。下面按每一步单独物化中间张量估算读写量；实际 GPU kernel 启动次数和 [HBM](# "tip: High Bandwidth Memory，GPU 的显存，在计算芯片之外。H100 上 80 GB、约 3.35 TB/s，比片上的寄存器和共享内存慢得多。") 流量要另测；
- 这条路线省的是自己写 kernel，不是目标后端对原语的支持。设备和 PyTorch 后端必须支持这组操作及所用的数据类型，例如这里最后还要能转成 FP8。对支持的后端，同一份参考实现既是 vLLM 里名叫 `native` 的那个实现，也是其他实现的对拍基准（[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#八测试与验收)）。

> [!TIP] 术语：物化与融合
>
> **物化**的英文是 materialization，形容词 materialized，例如 materialized tensor。它指把一个本来只是中间结果的值完整算出来、分配一块显存写进去，变成一个实实在在的张量。
>
> 和它相对的是**融合**（fusion）：几步合进一个 kernel，中间结果只在寄存器或共享内存里停留，不物化到显存。eager 模式下每个原语都物化一次输出，所以显存读写量大。
>
> 惰性求值（lazy evaluation）是另一回事：先记下要做的运算，等真正需要结果时再执行。推迟执行给了编译器融合的机会，但推迟本身不保证中间结果不物化。

「哪块硬件都能跑」有个前提：这块硬件上得有人先把这些原语（PyTorch 叫 ATen 算子）的 kernel 实现好。同一个 `torch.add`，在不同硬件上由不同的人提供 kernel：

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

- 图里的「键」是 PyTorch Dispatcher 的 DispatchKey：每个算子在 Dispatcher 里有一行，每种设备一格，格里放这种设备上的实现，调用时按张量所在的设备取那一格（[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#3-dispatcher-与-dispatchkey按设备挂实现)）。PrivateUse1 是 PyTorch 留给外部硬件插件的那一格（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html#十新硬件怎样接进算子系统privateuse1)）。[ROCm](# "tip: AMD GPU 的软件栈，地位相当于 NVIDIA 的 CUDA。") 里的 [HIP](# "tip: ROCm 里仿 CUDA 的编程接口，CUDA 源码大多能用 hipify 工具机械地转成 HIP。")、TPU 用的 [XLA](# "tip: Accelerated Linear Algebra，谷歌的张量编译器，把整张计算图编译成 TPU 程序。") 都只在这张图里出现；
- PyTorch 主仓库自带 CUDA（含 ROCm）、XPU、MPS、CPU 这几家的 kernel，常用原语基本齐全，但不是每个原语在每种数据类型上都有：本例最后一步转成 FP8，就要求设备和 kernel 支持 FP8；
- 昇腾、TPU 这类硬件由厂商的插件接入，原语有没有、快不快取决于插件；
- 所以「参考实现哪块硬件都能跑」准确的说法是：凡是 PyTorch 后端已经支持这些原语的硬件都能跑，不用为它再写 kernel。硬件厂商怎样接入，在《算子工程》系列的《多硬件生态的形态与兼容》。

`_FP8_MIN`、`_FP8_MAX` 是 ±448，`_FP8_DTYPE` 在 NVIDIA GPU 上是 `torch.float8_e4m3fn`。`group_broadcast` 把 scale 扩展成能和 `x` 逐元素相乘的形状：静态 per-tensor 的 scale 只有一个数，不用扩展；按组量化时每组一个 scale，要先沿组内方向复制。三种粒度的 scale 形状如下：

![三种 FP8 量化粒度的 scale 形状](/img/in-post/operator-implementation-routes-quant-granularity.svg)

**说明**：

- 颜色相同的元素共用一个 scale。粒度越细，每个 scale 管的数越少，截断和舍入的误差越小，代价是 scale 要在运行时算（「动态」）、要多存；
- 本文的例子是最左边那种：一个离线标定的数，量化就是「乘它的倒数、截断、转 FP8」三个逐元素操作；
- 动态 per-token 和 per-group 要先求每行或每组的绝对值最大值，再除以 448 得到 scale，这一步本身是一次规约。[块量化模型](/stateless-operators-rmsnorm-activation-and-rope.html#3-例外单点快得多时打开-customop-再用融合-pass-补回来)用的是最右边那种。

下面比较各种做法时，只数 kernel 个数和读写字节，不数浮点运算次数：

> [!NOTE] 背景：为什么只数读写字节
>
> 一段计算的耗时，看它更受算力限制还是更受显存带宽限制。衡量的是**算术强度**：每读写 1 字节做几次浮点运算（FLOP/B）。GPU 自己也有一个比值：峰值算力 ÷ 显存带宽，H100 SXM 不用 Tensor Core 的 fp32 约 67 TFLOPS、HBM 约 3.35 TB/s（读写合计），约 20 FLOP/B。算术强度低于这个数，算力就闲着等数据，耗时约等于「搬的字节 ÷ 带宽」，这叫**带宽受限**（memory-bound）。
>
> 加残差、RMSNorm、量化每个元素只做 8 次左右浮点运算，要搬几个到几十个字节，算术强度在 1 FLOP/B 上下，远低于 20。所以这段计算的快慢几乎只取决于搬多少字节；kernel 启动次数在 decode 这种小输入时另算。按这个模型估算的具体时间见[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#2-开编译参考实现能被融合)。Roofline 模型详见[《GPU 为什么这样设计——硬件结构与 Roofline》](/gpu-architecture-and-roofline.html#六roofline-模型)，融合为什么只省字节详见[《量化与融合 kernel——推理系统的其余部分》](/quantization-and-fused-kernels.html#1-融合为什么赢只有字节)。

把两段参考实现接起来、在 T = 64 的输入上执行一遍，用 PyTorch 的 `TorchDispatchMode`（能截获每一次 ATen 原语调用的钩子；ATen 是 PyTorch 的 C++ 算子库）记下实际调用的原语，在 PyTorch 2.2.2（CPU）上得到 16 次调用。按每个张量读或写一次计 HBM 流量，`[T, 1]` 和 `[1]` 的小张量忽略：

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

**后面几类算子里的例子**：每类算子都留着一份原语写的实现当基准和兜底，例如激活的 `SiluAndMul.forward_native`、RoPE 的 `RotaryEmbedding.forward_static`（[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#九同一类的其他算子激活与-rope)）。训练侧 `torch.optim.AdamW` 的 for-loop 和 foreach 两种实现也是原语组合（[《融合优化器》](/fused-optimizer-operators.html)）。

### 4. 直接手写：在 kernel 里把三步做完

第二条路线是自己写 kernel。三步可以各写一个，也可以一次写进同一个 kernel。vLLM 的 `csrc/layernorm_quant_kernels.cu` 里就有一个把三步做完的 CUDA kernel：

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

- 图里是一个 block 处理一行。一个 kernel 启动时开出一个 grid，grid 由若干 block（线程块）组成，每个 block 里有若干线程。这个 kernel 的 grid 取 token 数，当前 block 的编号 `blockIdx.x` 就是行号，源码把它存进 `token_idx`；
- 两种颜色是 block 里的两个线程。`threadIdx.x` 是线程在 block 里的编号，`blockDim.x` 是一个 block 的线程数（这里是 2）；`idx += blockDim.x` 的循环让线程轮流认领一行里的元素，t0 拿下标 0、2，t1 拿 1、3；
- 第一个循环[加残差、累加平方和、把和写回 `residual`](#k-add)：t0 的部分和是 1 + 9 = 10，t1 是 4 + 16 = 20。用 CUB（NVIDIA 的 CUDA 基础算法库）的 [`BlockReduce`](#k-reduce) 在 block 内把它们加成 30，再由线程 0 算出这一行的 `rsqrt`（0.36515）；
- 0.36515 要交给另一个线程用：同一个 block 的线程能通过共享内存（`__shared__`，每个 block 私有的一小块片上存储）交换数据，线程 0 把它写进共享内存的 `s_variance`，`__syncthreads()` 让所有线程等它写完再读；
- 第二个循环重新读一遍刚写回的 `residual`（这一行 8 KiB，多半还在缓存里），[先把归一化结果舍入到输入的数据类型](#k-round)，再[乘 scale 的倒数并转 FP8](#k-quant)。`scaled_fp8_conversion` 做的就是「乘 `scale_inv`、截到 ±448、用硬件指令转 FP8」；
- 这个 kernel 只认「加残差 + RMSNorm + 静态 per-tensor FP8 量化」这一种组合。换成动态 per-token 量化，要另一个 kernel（`rms_norm_dynamic_per_token_quant`）。

图里第三个数的归一化结果是 1.86719，参考实现算出来是 1.85938，差了 bf16 的一个最小单位（0.0078125）：kernel 在 fp32 里连乘 `x × s_variance × w` 后舍入一次，参考实现先舍入成 bf16 再乘 `weight`，又舍入一次。两者乘 250 都超过 448，FP8 结果都是 448；其余三个数两边相同。源码注释说先舍入到 `scalar_t` 再量化，是为了在 FP8 的边界上和「先归一化、再单独量化」的组合路径结果一致：组合路径里量化 kernel 读到的就是 bf16 的归一化结果。**手写 kernel 不仅要快，还要和参考实现对得上**，这是《算子工程》系列的《数值契约与训推一致》的话题。

用什么语言写、别的语言写出来是什么样，在[第四章](#四手写的技术栈)。走这条路线，要交的不止 kernel：

1. kernel 本身，每种组合一个，每块硬件一份；
2. 让 Python 调到它的入口（第五章）；
3. 和参考实现对拍的测试。上面差一格的例子说明，手写 kernel 的舍入顺序可以和参考实现不同，差多少算对要事先定好；
4. 把它接进模型的办法：模型层直接调，或者由融合 pass 换进图（第三章）。

这四样在一个算子上从头走到尾，见[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)。

**后面几类算子里的例子**：低比特线性层的 Marlin（`csrc/quantization/marlin/`，CUDA C++，[《低比特线性层》](/low-bit-linear-layer-operators.html)）；MoE 的 Triton 专家实现（`fused_moe/experts/triton_moe.py`，[《MoE 层（上）：算什么、怎样分段、现有实现》](/moe-layer-operators-computation-and-implementations.html)）；自定义 all-reduce（`csrc/custom_all_reduce.cu`，[《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html)）。训练侧「前向、反向各一个手写融合 kernel」是写反向的五种方式之一（[《带反向的算子》](/operators-with-backward.html)）。

### 5. 调外部库：用别人写好的 kernel，自己只写一层封装

第三条路线是不写 kernel，调厂商或社区库里现成的。vLLM v0.35.0 里的矩阵乘、attention、MoE 的专家计算，大部分是这样来的：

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

1. **ROCm 上的加残差和 RMSNorm**：AITER 有现成的 kernel，vLLM 把它登记成 `rms_norm` 的一个候选实现，名叫 `aiter`。部署者设了 `VLLM_ROCM_USE_AITER=1`、又录 CUDA Graph 时，ROCm 平台把它排到候选名单最前（名单怎样起作用见下一节）；
2. **Blackwell 上的三步合一**：模型用 NVFP4 量化时，FlashInfer 库里有一个函数 `add_rmsnorm_fp4quant`，一次调用做完加残差、RMSNorm 和 NVFP4 量化。vLLM 把它包成一个 PyTorch 算子，再由第三章第 3 节的 `RMSNormQuantFusionPass` 换进图。

第 2 处的封装就在融合 pass 的文件里：

```python title="vllm/compilation/passes/fusion/rms_quant_fusion.py：把 FlashInfer 的 add_rmsnorm_fp4quant 包成 PyTorch 算子（v0.35.0，节选）"
def _flashinfer_fused_add_rms_norm_nvfp4_quant(
    result, result_block_scale, residual, input, weight, input_global_scale,
    block_scale_unswizzled, is_sf_swizzled_layout, epsilon,
) -> None:
    # !ref lib-call +13
    _FLASHINFER_ADD_RMSNORM_FP4QUANT(
        input,
        residual,
        weight,
        y_fp4=result.view(torch.float4_e2m1fn_x2),
        block_scale=result_block_scale.view(torch.float8_e4m3fn),
        global_scale=input_global_scale.reshape(1),
        eps=epsilon,
        block_size=16,
        scale_format="e4m3",
        is_sf_swizzled_layout=is_sf_swizzled_layout,
        output_both_sf_layouts=False,
        block_scale_unswizzled=block_scale_unswizzled,
    )

_FLASHINFER_NVFP4_RMS_QUANT_OP: OpOverload | None = None
# !ref lib-cap +4
if (
    current_platform.is_cuda()
    and hasattr(torch, "float4_e2m1fn_x2")
    and has_flashinfer()
):
    try:
        from flashinfer import add_rmsnorm_fp4quant
    except ImportError:
        pass
    else:
        _FLASHINFER_ADD_RMSNORM_FP4QUANT = add_rmsnorm_fp4quant
        # !ref lib-wrap +5
        direct_register_custom_op(
            op_name="flashinfer_fused_add_rms_norm_nvfp4_quant",
            op_func=_flashinfer_fused_add_rms_norm_nvfp4_quant,
            mutates_args=["result", "result_block_scale", "residual"],
            fake_impl=_flashinfer_fused_add_rms_norm_nvfp4_quant_fake,
        )
        _FLASHINFER_NVFP4_RMS_QUANT_OP = (
            torch.ops.vllm.flashinfer_fused_add_rms_norm_nvfp4_quant.default
        )
```

节选去掉了类型注解和文档字符串，把函数的九个参数并成了两行，省略了只返回 `None` 的 Fake 实现 `_flashinfer_fused_add_rms_norm_nvfp4_quant_fake`。

**说明**：这条路线不交 kernel，交三样东西。

1. **一层薄封装**。[库函数的调用](#lib-call)只有一句，其余都在把 vLLM 的张量整理成库要的样子：输出缓冲区 `view` 成库认的 FP4、FP8 类型，scale 改成一维。然后[注册成 PyTorch 算子](#lib-wrap)，声明它会改写哪三个参数（`mutates_args`），配一个 Fake 实现。有了这两样，编译器才能把它当一个节点放进图里，这和手写 kernel 注册时要交的东西一样（[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#5-fake-实现编译时只推形状)）；
2. **版本钉**。`add_rmsnorm_fp4quant` 的参数名和布局约定由 FlashInfer 定，换一个版本可能就变，所以 `requirements/cuda.txt` 把它钉死在 `flashinfer-python==0.7.6.post1`；
3. **能力声明**。库在不在、这块硬件能不能用，要由封装的一方说清楚。[这里的条件](#lib-cap)是三条：平台是 CUDA，PyTorch 有 FP4 数据类型，`has_flashinfer()` 为真（包装了，并且有预编译的 kernel，或者有 `nvcc` 和 `ninja` 可以现编）。注册模式时还要再加一条：GPU 是 Blackwell（`has_device_capability(100)`）。任何一条不满足，这个算子就不存在，三步回到别的路线。

AITER 那一处同样是这三样：封装是 `vllm/kernels/aiter_ops.py` 里的 `_rocm_aiter_rmsnorm2d_fwd_with_add_impl`，注册在 `vllm_aiter` 这个算子库下；能力声明写成一个函数，只接受 fp16、bf16、不带 `variance_size`、并且能不拷贝就摊平成二维的输入，别的输入退回名单里的下一个实现。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：调外部库时自己交出的三样东西与库里的东西（FlashInfer 的 add_rmsnorm_fp4quant）
flowchart TB
    subgraph MINE["vLLM 仓库里：自己写、自己维护"]
        direction TB
        M1["<b>能力声明</b><br/>• 平台是 CUDA、有 FP4 类型<br/>• has_flashinfer() 为真<br/>• GPU 是 Blackwell"]
        M2["<b>薄封装</b><br/>• 张量整理成库要的类型和形状<br/>• 注册成 PyTorch 算子，带 Fake 实现"]
        M3["<b>版本钉</b><br/>• requirements/cuda.txt<br/>• flashinfer-python==0.7.6.post1"]
        M1 -- "都满足才注册" --> M2
    end
    subgraph LIB["FlashInfer 包里：别人写、别人维护"]
        direction TB
        L1["<b>add_rmsnorm_fp4quant</b><br/>• 加残差、RMSNorm、NVFP4 量化<br/>• 参数名和 scale 的布局由库定"]
    end
    M2 -- "一次函数调用" --> L1
    M3 -. "决定装进来的是哪一版" .-> L1
```

**说明**：

- **换来什么**：kernel 不用自己写，也不用自己随硬件换代去调。上表里的库各自贴着一类硬件：cuBLAS 和 FlashInfer 跟着 NVIDIA 的新架构，AITER 跟着 AMD 的，oneDNN、zentorch 跟着 CPU 的指令集；
- **锁定什么**：布局和接口由库定。上面的封装里有一个张量 `block_scale_unswizzled`，库在这种调用下并不写它，但库的参数检查要求它存在且尺寸完整，替换函数里只好每次分配一个（源码注释写明了这一点）。AITER 的归一化只收稠密的二维输入，封装要先判断摊平是不是免费的。库升级慢于 PyTorch 或 CUDA 时，整个引擎的升级要等它；
- **功能边界由库定**：vLLM v0.35.0 从 FlashInfer 接进来的归一化量化只有「加残差 + RMSNorm + NVFP4」这一种组合；本文例子的静态 FP8 版用的是原语或手写 kernel；
- **对编译器同样不透明**：库里的 kernel 和手写的 `_C.xxx` 一样，是图里的一个外部调用，Inductor 不会把它和前后的原语融合。库里有融合版时，融合由库的那个 kernel 完成；
- 三种引入方式（按 commit 从源码构建、pip 钉版本、运行时接入）各自怎样构建、怎样升级，见《算子工程》系列的《依赖、构建与交付》。

### 6. vLLM 里由什么开关选到哪种实现

同一步计算，原语、手写、外部库的实现在 vLLM 里可以同时存在。这一节看 v0.35.0 用什么开关选到其中一种，默认选的是谁。

三步由两套机制选：加残差和 RMSNorm 归一套，量化归另一套。

| 步骤 | 模型里调用的 | 选实现的机制 | 候选实现 | 部署者怎样改 |
|---|---|---|---|---|
| 加残差 + RMSNorm | `RMSNorm` 层；它是一个 `CustomOp`，但除批不变模式外，`forward_cuda` 和 `forward_native` 最后都调 `ir.ops.fused_add_rms_norm` | vLLM IR 的优先级表：一个有序的实现名单，从前往后取第一个能用的 | `native`：参考实现，一串原语<br/>`vllm_c`：手写的 `_C.fused_add_rms_norm`<br/>`aiter`、`oink`：外部库（上一节） | `--ir-op-priority` 按算子名给名单；这个参数已弃用，v0.35.0 里仍生效，会打一条警告 |
| 量化成 FP8 | `QuantFP8` 层，`CustomOp` 名为 `quant_fp8` | `CustomOp` 构造时按 `custom_ops` 选一个方法，之后每次调用不再选 | `forward_native`：原语<br/>`forward_cuda`：手写的 `_C.static_scaled_fp8_quant` | `--compilation-config` 里的 `custom_ops`：`all` 或 `none` 打底，再写 `+quant_fp8`、`-quant_fp8` 单独打开或关掉 |

Table: 加残差、RMSNorm、量化三步各由哪套机制选实现（H100，vLLM v0.35.0）

**说明**：

- `_C.xxx` 都是手写 kernel：`_C` 是 vLLM 构建时编译好的 C++/CUDA 扩展模块，里面的 kernel 都注册成了 PyTorch 算子，Python 里写作 `torch.ops._C.xxx`（[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#六pytorch-算子的注册与交付)）；
- `CustomOp` 是 vLLM 放在模型层和 PyTorch 算子之间的一层：一个层的类按平台分 `forward_cuda`、`forward_native` 等方法，构造时选一个存起来（[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#1-为什么要有-customop)）；
- vLLM IR（`vllm/ir/`）是 `CustomOp` 下面的又一层：一个算子有一份原语写的参考实现，各家实现登记在它名下，由优先级表选。上游已经把它标为弃用，文档写明不要再往里加新算子；v0.35.0 里加残差和 RMSNorm 这两步仍然经过它。本文只用到「优先级表里排第一的是谁」这一个事实，它的想法见[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#4-forward_native-里的-iropsrms_normvllm-ir-的思想)的「`forward_native` 里的 `ir.ops.rms_norm`：vLLM IR 的思想」一节。

两套机制的默认值都跟着「开没开编译」变：

| 项目 | 开编译（默认，`-O2`） | 不开编译（`--enforce-eager` 或 `-O0`） |
|---|---|---|
| `torch.compile` | 编译模式 `VLLM_COMPILE`，后端 Inductor | 编译模式 `NONE`，不编译 |
| [CUDA Graph](# "tip: 把一串 GPU kernel 的启动录成一张图，之后整张图一次提交重放，省掉逐个启动 kernel 的 CPU 开销。录下的是固定形状、固定显存地址的 kernel 序列。") | `FULL_AND_PIECEWISE`：decode 整串录下来重放 | 关 |
| `custom_ops` | `none`：`QuantFP8` 走 `forward_native` | `all`：`QuantFP8` 走 `forward_cuda` |
| 优先级表（`rms_norm`、`fused_add_rms_norm`） | `["native"]` | `["vllm_c", "native"]` |
| `fuse_norm_quant`：RMSNorm + 量化的融合 pass | 由 `enable_norm_fusion` 算出，默认配置下为假（[条件](/stateless-operators-rmsnorm-activation-and-rope.html#2-开编译参考实现能被融合)） | 不编译，pass 不跑 |

Table: 开编译与不开编译时各开关的默认值（H100，vLLM v0.35.0）

**说明**：

- 两列的差别出自同一个考虑：开编译时有 Inductor 做融合，就把原语留给它，所以 `CustomOp` 全关、优先级表只剩 `native`；不开编译时没有人融合，就用手写 kernel。[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#五什么时候选哪种实现)把这笔账算清；
- 默认值出处：`VllmConfig.optimization_level` 默认 `O2`；`--enforce-eager` 把编译模式和 `cudagraph_mode` 都设成 `NONE`；`custom_ops` 的默认值在 `VllmConfig.__post_init__` 里按编译模式和后端定；优先级表的默认值在 `CudaPlatformBase.get_default_ir_op_priority`（[源码](/stateless-operators-rmsnorm-activation-and-rope.html#1-不开编译手写-kernel-单点快)）。一次调用怎样依次穿过 `CustomOp`、IR 和 PyTorch Dispatcher，见[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#5-一次调用怎样穿过三层customopir-算子pytorch-dispatcher)。

## 三、和前后的算子融合

第二章的三条路线回答了 kernel 从哪来。归一化、激活、量化这类小算子的耗时主要是读写显存，单个 kernel 写得再快，中间结果每落一次显存就多一写一读。这一章看怎样把相邻几步合进一个 kernel：先看编译器自动融合，再看 vLLM 为了让两种融合办法都能用而做的延迟展开，然后是图上按模式替换和模型代码里直接调。

### 1. 编译器自动融合：Inductor 把原语融成一个 kernel

第一种办法是把同样的原语交给 `torch.compile`，开编译时 vLLM 在引擎启动阶段做这件事。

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
> 详见[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html#三前端torchdynamo-捕获)的前端、[中端](/pytorch-compilation-and-graph-optimization.html#4-词汇下降与函数化)与[后端的融合决策](/pytorch-compilation-and-graph-optimization.html#3-融合决策)；`fused_add_rms_norm` 为什么在 AOTAutograd 之后还是一个整节点，见下一节。

vLLM 在 AOTAutograd 之后、Inductor 生成代码之前，插进了自己的一串 pass（挂在 Inductor 的 post-grad 钩子上）。本文用到其中两个，先后固定：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：开编译时三步经过的各站，以及 vLLM 插进去的两个 pass（vLLM v0.35.0）
flowchart TB
    DY["<b>Dynamo</b><br/>• 追踪模型代码，得到 FX 图<br/>• fused_add_rms_norm 是一个 IR 算子节点"]
    AOT["<b>AOTAutograd</b><br/>• 量化的原语降到 ATen 一级<br/>• IR 算子节点保留"]
    subgraph VP["vLLM 的 pass"]
        direction TB
        FU["<b>① 融合 pass（第 3 节）</b><br/>• 按模式找「IR 算子 + 量化」<br/>• 匹配上就整段换成手写融合 kernel"]
        LO["<b>② VllmIRLoweringPass</b><br/>• 剩下的 IR 算子节点换成优先级表选中的实现<br/>• 选中 native：换成参考实现的一串原语<br/>• 选中 vllm_c：换成一次 _C.fused_add_rms_norm 调用"]
        FU --> LO
    end
    IND["<b>Inductor 生成代码</b><br/>• 原语：相邻的合并成一个 Triton kernel<br/>• _C 调用：外部调用，原样调用"]
    DY --> AOT
    AOT --> FU
    LO --> IND
```

**说明**：

- **① 融合 pass** 先跑，模式里写的是 IR 算子，所以不管优先级表选谁都认得出这一段。默认配置下它不打开（[第二章第 6 节](#6-vllm-里由什么开关选到哪种实现)默认值表的最后一行）；
- **② lowering** 指把一个高层节点换成更低一层的实现。`VllmIRLoweringPass` 把融合 pass 没换掉的 IR 算子节点，换成优先级表选中的那个实现的函数体。为什么拖到这时才展开，见下一节；
- **Inductor 只给原语生成代码**。`_C.fused_add_rms_norm` 这类节点它不知道里面做什么，只当作**外部调用**（extern kernel）原样调用，前后的原语也不会并进去：这就是「不透明」在编译图里的样子。各个 pass 的完整顺序见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#1-pass-的执行顺序先融合再-lowering)。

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

输出里每行末尾原本还有 `;  x_1 = None` 这类标记（FX 生成代码时标出「这个变量之后不再用」），这里去掉了。16 个节点和[第二章第 3 节](#3-原语组合参考实现本身就能跑) eager 下的 16 次调用一一对应。图里最关键的依赖是：同一行后半段要等这一行的均方，别的行不必等。

![加残差、RMSNorm、静态 FP8 量化的 16 个 FX 节点与单 kernel 融合示意](/img/in-post/operator-implementation-routes-fx-fused.svg)

**说明**：

- 假设加完残差后的两行分别是 `[1, 2, 3, 4]` 和 `[2, 2, 2, 2]`。第一行把四个数的平方加起来再除以 4，得到 7.5；第二行同样得到 4。每行各拿自己的均方加 `epsilon`、取平方根的倒数，再用这个系数缩放本行的四个元素，最后乘权重、量化。改第二行不会改变第一行的系数或输出；
- 一种调度是一组线程处理一行，先各算一部分平方和，再在组内合并，把得到的系数交给同组线程继续算。新 `residual` 只依赖加法结果，可以在规约前写出。是否这样分线程、是否用共享内存、最终分成几个 kernel，仍由后端调度决定；
- 图按单 kernel、不单独物化中间张量的情形记账。T = 64 时，只计主体输入输出的读写为 1.75 MiB；它不是对寄存器分配、实际读取次数或 HBM 流量的测量。

「一行交给一组线程，从头做到尾」为什么可行，用上面那两行、每组两个线程走一遍：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：每行交给一组线程时，组内要等、组间不用等（两行玩具数，每组两个线程）
flowchart TB
    subgraph G0["线程组 0：第一行 [1, 2, 3, 4]"]
        direction TB
        A1["<b>① 各算一半的平方和</b><br/>• 线程 0：1² + 2² = 5<br/>• 线程 1：3² + 4² = 25"]
        A2["<b>② 组内合并</b><br/>• 5 + 25 = 30，均方 30 / 4 = 7.5<br/>• 系数 r = 1 / √(7.5 + ε) ≈ 0.36515"]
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

这种办法不用写 kernel，能不能带上前后的逐元素操作，由编译器按依赖和调度决定。代价在启动时间：vLLM 把编译结果缓存到磁盘（缓存键见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)），但第一次启动要等编译。`OptimizationLevel` 的文档把它写成一个档位选择：O0 不编译、不录 CUDA Graph，「just starting up immediately」；O1 用 Dynamo 和 Inductor 编译；默认的 O2 在 O1 之上再录完整的 CUDA Graph。CUDA Graph 对每种算子的约束见[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#1-不开编译手写-kernel-单点快)。

**后面几类算子里的例子**：归一化、激活、RoPE 这些小算子，开编译时默认都这样融合（[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#五什么时候选哪种实现)）。低比特线性层、attention、MoE 这些绑了持久布局的大算子不走它，主要靠手写和外部库。

### 2. 延迟展开：IR 算子为什么在 AOTAutograd 之后还是一个节点

上一节的图里，量化的原语在 AOTAutograd 这一站降成了 `aten.*`，`fused_add_rms_norm` 却原样留着，直到 `VllmIRLoweringPass` 才展开。它的参考实现明明也是原语写的，为什么没有一起被拆掉？

**拆不拆看注册方式，不看函数体里写了什么。** `QuantFP8.forward_native` 是普通的 Python 代码，Dynamo 追踪时直接走进去，记下的就是里面的原语。`fused_add_rms_norm` 用 `@register_op` 登记过，模型里调的是 `torch.ops.vllm_ir.fused_add_rms_norm` 这个 PyTorch 算子，追踪记下的是一次算子调用。AOTAutograd 只拆注册在 `CompositeImplicitAutograd` 键上的算子，vLLM 特意把 IR 算子挂在另一个键上：

```python title="vllm/ir/op.py：IrOp.__init__ 里登记 PyTorch 算子（v0.35.0，节选）"
# !ref ir-key +3
lib.define(self.name + self._schema_str)
# CompositeExplicitAutograd is not decomposed
# by ATen IR normalization in AOTAutograd
lib.impl(self.name, self._inner_call, dispatch_key="CompositeExplicitAutograd")
lib._register_fake(self.name, self._fake_call)
```

所以「把参考实现展开成原语」这一步没有取消，只是从 AOTAutograd 推迟到了 vLLM 自己的 pass 里，中间留出一段时间给融合 pass 认节点。跟着这个节点走一遍：

![fused_add_rms_norm 节点从 AOTAutograd 之后到 Inductor 的变化：整节点保留、融合 pass 认领、没认领的展开](/img/in-post/operator-implementation-routes-deferred-lowering.svg)

**说明**：

- **AOTAutograd 之后**：量化已经是一串 `aten.*`，`fused_add_rms_norm` 仍是一个节点，挂在 [`CompositeExplicitAutograd`](#ir-key) 键上；
- **融合 pass 先挑**：图里有「`fused_add_rms_norm` 后接静态 FP8 量化」就整段换成融合 kernel（下一节）。被换走的节点不再经过 lowering；
- **`VllmIRLoweringPass` 处理剩下的**：每个还在图里的 IR 算子节点都要换掉。选中 `native`，这时才展开成 `aten.*` 原语，接着由 Inductor 和旁边的量化原语一起融合；选中 `vllm_c`，换成 `_C.fused_add_rms_norm` 调用，Inductor 原样调用它；
- **先后不能反**：先展开再融合，融合 pass 面对的就是十来个散开的 `add`、`pow`、`mean`，而且参考实现、`_C` 版各是一个样子，每种都要另写一个模式。留着整节点，一种组合只写一个模式，优先级表选谁都能匹配。

两处容易混淆：

- **IR 算子的原地版本不是靠 AOTAutograd 包装的**。模型里实际调的是允许改写输入的 `fused_add_rms_norm.maybe_inplace`，`VllmIRInplaceFunctionalizationPass` 在 AOTAutograd **之前**就把它换成签名相同、不改写输入的默认版本，所以它进 AOTAutograd 时已经没有副作用；
- **最后的 `FixFunctionalizationPass` 与延迟展开无关**。它处理的是 `_C.xxx` 这类会原地改写参数的算子：函数化把它们包进 `auto_functionalized`，照字面执行要多拷贝，这个 pass 把认识的几种还原成原地调用，省掉拷贝。

各个 pass 的完整顺序和三种注册键的对比见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#1-pass-的执行顺序先融合再-lowering)。

### 3. 图上按模式替换：认出一段子图，换成手写的融合 kernel

第 1 节的办法是让编译器自己写融合 kernel。可对「加残差 + RMSNorm + FP8 量化」这种常见组合，vLLM 手里已经有一个写好的 CUDA kernel，一次做完三步，也编在 `_C` 里。图上按模式替换也要开编译，但在 Inductor 生成代码之前（第 1 节那张图的 ①），先在图里**查找**这一段，**替换**成这个现成的 kernel，和编辑器里的「查找并替换」一样：

- 查找的不是一串字，而是一小段图：「一个 `fused_add_rms_norm` 节点，它的归一化输出接着进一个静态 FP8 量化节点」，这一小段叫**模式**；
- 替换成的是一个节点：调用 `_C.fused_add_rms_norm_static_fp8_quant`；
- 做这件事的是 vLLM 注册给编译器的一个 **pass**（对整张图做一遍改写的函数），这里是 `RMSNormQuantFusionPass`。它只在 `fuse_norm_quant` 为真时跑，默认配置下为假，[什么时候为真](/stateless-operators-rmsnorm-activation-and-rope.html#2-开编译参考实现能被融合)在《无状态小算子——RMSNorm、激活与 RoPE》里讲。

**前提是匹配时 `fused_add_rms_norm` 还是一个完整节点，和它里面是不是用原语写的无关。** 它的参考实现就是原语写的，照样能匹配：上一节讲的延迟展开把它一直保留到了这里。量化那一步没有这样的整节点，默认配置下在图里就是散开的几个原语，所以 vLLM 的 `MatcherQuantFP8` 按 `quant_fp8` 的开关准备两种样子：打开时找 `_C.static_scaled_fp8_quant` 这一个节点，关着时找 `QuantFP8.forward_native` 追踪出来的那几个原语。归一化这一半有整节点，就不用按实现各写一份。

用 64 个请求的 decode（`[64, 4096]` bf16）看替换前后差在哪：

| | 替换前（两步各调 `_C` 的手写 kernel） | 替换后 |
|---|---|---|
| 图里的节点 | `fused_add_rms_norm` → 静态 FP8 量化，两个 | `fused_add_rms_norm_static_fp8_quant`，一个 |
| kernel 个数 | 两个 | 一个 |
| 归一化结果 `[64, 4096]` bf16（512 KiB） | 第一个 kernel 写回 HBM，第二个再读出来 | 留在寄存器里，不落 HBM |

Table: RMSNormQuantFusionPass 替换前后（64 个请求的 decode）

下图是替换前后的两张图：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：RMSNormQuantFusionPass 把两个调用换成一个手写融合算子（总体示意）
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
- 下方是替换后：图里改用已经写好的 `torch.ops._C.fused_add_rms_norm_static_fp8_quant`。四个输入不变，两个输出的去处也不变：FP8 输出仍给 `gate_up_proj`，新 `residual` 仍传给下一层；
- 中间的实线箭头是 `RMSNormQuantFusionPass` 做的事：它把要找的调用和连线写成一张小 FX 图，到模型图里找结构相同的子图。只看到这两个算子名并不够：量化要确实接在归一化输出上，`epsilon` 要等于模式里写死的常量（只注册了 1e-5 和 1e-6），输入和权重的数据类型还要通过 `extra_check`。不匹配就保留原来的图，交给 lowering 和 Inductor（第 1 节那张图的 ② 和最后一站）；
- 右侧的虚线箭头：换进来的是哪个算子，是构造模式时用键从 `FUSED_OPS` 表里查出来的，下面的代码就是这张表。

第 1 节是编译器**生成** kernel，这里是 vLLM 选用一个**已有**的 kernel。匹配时看到的 FX 节点（`getitem`、`auto_functionalized`）和模式的源码在[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#2-一个-pass-的内部模式替换与额外检查)。

每种组合都需要一个匹配模式，以及能处理这种组合的融合 kernel。`FUSED_OPS` 按量化方式和是否带残差查已有实现；它不负责匹配模型图：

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
- 一共 8 项，值都是 vLLM 自己写的 CUDA kernel。换进图的 kernel 也可以来自外部库：同一个 pass 在 [Blackwell](# "tip: NVIDIA 继 Hopper（H100）之后的一代 GPU 架构，B200 属于这一代，架构号 sm100。") 上、装了 FlashInfer 时，还会注册「`fused_add_rms_norm` + [NVFP4](# "tip: NVIDIA 的 4 位浮点量化格式：每 16 个元素一组，共用一个 FP8 的 scale，Blackwell 的 Tensor Core 能直接算。") 量化」的模式，换成 FlashInfer 库里的 `add_rmsnorm_fp4quant`，它不在这张表里（第二章第 5 节）；
- 归一化换成 LayerNorm，或者量化方式不在这些模式里，这种办法就不生效。每多一种组合，就要多一个融合 kernel、多注册一个模式。

**后面几类算子里的例子**：`vllm/compilation/passes/fusion/` 下还有把 all-reduce 和它后面的 RMSNorm 换成一次融合调用的 `AllReduceFusionPass`（[《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html)），以及 `AttnQuantFusionPass`（attention 的输出接量化）、`RopeKVCacheFusionPass`（RoPE 接写 KV cache）。

### 4. 在模型代码里直接调融合算子

前两种办法都要开编译。第三种不依赖编译器：模型代码自己把两步写成一次调用。vLLM v0.35.0 的 `LlamaMLP.forward` 就是这样处理「激活 + 给下一个线性层做输入量化」的：

```python title="vllm/model_executor/models/llama.py：LlamaMLP.forward（v0.35.0）"
def forward(self, x):
    x, _ = self.gate_up_proj(x)
    x = maybe_fused_act_quant(self.act_fn, x, self.down_proj)
    x, _ = self.down_proj(x)
    return x
```

`maybe_fused_act_quant` 先问 `down_proj` 能直接接收哪种量化好的输入，再按（激活类型，量化方式）查一张表：查到就调融合 kernel，例如 `SiluAndMul` 加静态 FP8 对应 `_C.silu_and_mul_quant`；查不到就只算激活，量化仍由线性层自己做。查表的源码和取舍见[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#4-融合交给编译器还是写进模型代码)。

三种融合办法放在一起：

| 融合办法 | 融合后的 kernel 是谁写的 | 要交什么 | 不开编译时 | 融合范围 |
|---|---|---|---|---|
| 编译器自动融合 | 编译器生成 | 不用交，参考实现用原语写就行 | 不生效 | 由编译器按依赖和调度决定 |
| 图上按模式替换 | 人写的或库里的 | 一个融合 kernel，加一个匹配模式 | 不生效 | 只有模式里写明的几步 |
| 模型代码里直接调 | 人写的或库里的 | 一个融合 kernel，加调用点或表里的一行 | 生效 | 只有融合算子包含的几步 |

Table: 三种融合办法的对比

**说明**：对只用模型的人，前两种是看不见的，模型代码一个字都不用改。对写算子的人，只有第一种不用干活，后两种都要先有一个融合 kernel，也就是回到第二章的「直接手写」或「调外部库」。

## 四、手写的技术栈

第二章的「直接手写」没有说用什么写。这一章先列出 vLLM v0.35.0 源码和依赖里能找到的技术栈，再用同一个 RMSNorm 把其中几种的写法对照着读一遍，最后才比较各自换来什么、锁定什么。

### 1. vLLM v0.35.0 里 GPU 上用到的七种

| 技术栈 | 在 vLLM v0.35.0 里的证据 | 例子 | 能跑在哪些硬件上 |
|---|---|---|---|
| CUDA C++ | `csrc/` 下 145 个 `.cu` 文件 | `layernorm_quant_kernels.cu` 的融合归一化量化 | NVIDIA；vLLM 的 ROCm 版把同一批 `.cu` 转成 HIP 编译（`cmake/hipify.py`），跑在 AMD 上 |
| [CUTLASS](# "tip: CUDA Templates for Linear Algebra Subroutines，NVIDIA 的 C++ 模板库，用来拼装高性能 GEMM 与卷积；CuTe 是它从 3.x 起的张量与布局抽象。") / CuTe（C++ 模板） | `CMakeLists.txt` 钉 `CUTLASS_REVISION` v4.7.1 | `csrc/quantization/w8a8/cutlass/` 下按 [sm75、sm80、sm89、sm90、sm100、sm120](# "tip: SM 架构号，即 GPU 的计算能力：sm80 是 A100，sm89 是 L40 一类，sm90 是 H100，sm100 是 B200，sm120 是 RTX 50 一类。nvcc 按架构号生成机器码。") 分文件的 scaled_mm | 只有 NVIDIA |
| CuTe [DSL](# "tip: Domain-Specific Language，领域专用语言。CuTe DSL 是 CUTLASS 4 提供的 Python 写法，用 Python 描述 CuTe 的布局与拷贝，运行时 JIT 编译。")（Python） | `requirements/cuda.txt` 钉 `nvidia-cutlass-dsl[cu13]==4.8.0`；`vllm/` 下 153 个文件用 `@cute.jit` / `@cute.kernel` | `model_executor/kernels/linear/cute_dsl/` 的 skinny [GEMM](# "tip: General Matrix Multiply，通用矩阵乘，线性层的主体计算。skinny GEMM 指一边很窄的矩阵乘，例如 decode 时只有几个 token。")；`vllm/models/` 下各模型 `nvidia/` 目录里的专用 kernel | 只有 NVIDIA |
| FlyDSL | `vllm/` 下 198 个文件提到它，其中 39 个文件有 `@flyc.kernel` / `@flyc.jit`；不在 `requirements/rocm.txt` 里，随 AITER 安装 | `v1/attention/ops/flydsl_kernels/gqa_verify.py`：MI355X 上 `ROCM_AITER_FA` 后端的 decode kernel；`vllm/models/` 下各模型 `amd/` 目录里的专用 kernel | 只有 AMD GPU |
| Triton | `vllm/` 下 404 个文件、1240 处 `@triton.jit` | [`fused_moe`](# "tip: MoE（Mixture of Experts，混合专家）模型的 FFN 由许多专家组成，每个 token 只进其中几个。fused_moe 把各专家的矩阵乘合在一个 kernel 里做。") 的 Triton kernel 与 369 个调优 JSON；`vllm/kernels/triton/` 下的激活与归一化融合 kernel | NVIDIA、AMD（Triton 主仓库自带）；Intel GPU、昇腾 NPU 由厂商维护的独立后端（intel-xpu-backend-for-triton、triton-ascend） |
| TileLang | `requirements/cuda.txt` 钉 `tilelang==0.1.12`；`vllm/` 下 8 个 `@tilelang.jit` kernel，都在 `model_executor/kernels/mhc/tilelang_kernels.py` | DeepSeek V4 的 [mHC](# "tip: DeepSeek V4 的流形约束超连接，取代普通的残差连接：几条并行的残差流，每个子层前后按 token 算权重混合。vLLM 用 TileLang 写了它前后两段的融合 kernel，见《Kernel DSL 的版图》的「在 vLLM 里：DeepSeek V4 的 mHC」一节。")：装了 TileLang 时，CUDA 上用它 | NVIDIA、AMD 为主；昇腾由独立项目 tilelang-ascend 适配 |
| Helion | `setup.py` 的可选依赖 `helion==1.4.0`；`vllm/kernels/helion/ops/` 下 7 个算子 | `rms_norm_dynamic_per_token_quant` 等，带 H100、B200 的预调配置；v0.35.0 里只在测试中调用 | 生成的是 Triton，跟着 Triton 走 |

Table: vLLM v0.35.0 里能找到的 GPU kernel 技术栈

谷歌 TPU 不在这七种里：TPU 上的手写 kernel 一般用 JAX 的 Pallas 写，PyTorch 经 torch_xla 接入 TPU，vLLM 另有独立的 TPU 支持。表里「能跑在哪些硬件上」一列指这门语言或这个库本身的后端，不代表 vLLM 里每个这样写的 kernel 都在这些硬件上测过、开着。

**说明**：

- **FlyDSL** 是随 AMD 的 AITER 安装的 Python kernel 语言（包名 `flydsl`）。它写的是线程级的 kernel：`gqa_verify.py` 里用 `fx.block_idx.x`、`fx.thread_idx.x` 取线程编号，同目录的 `buffer_utils.py` 用布局（`fx.make_view`）和拷贝原子（`fx.make_copy_atom`）描述数据怎样搬，写法上对应 NVIDIA 一侧的 CuTe DSL。kernel 用 `@flyc.kernel` 标注，首次调用时由 `flyc.compile` 编译；
- AMD 一侧更底层的写法在 vLLM 里只间接出现：AITER 自带 Triton、Gluon（Triton 项目里更底层的一种写法）与汇编实现，vLLM 的 `VLLM_ROCM_AITER_MLA_ASM_PADDING` 开关（取值 `auto`、`gluon`、`asm`）就在 AITER 的 Gluon 与汇编两种 MLA decode 之间选；
- Helion 比 Triton 高一层：用它写的 kernel 先生成 Triton 源码，再由 Triton 编译成机器码（第 5 节）；
- 同一个算子可以同时有几种技术栈的实现。mHC 在 `vllm/model_executor/kernels/mhc/` 下有 AITER、CPU、FlashInfer、TileLang、PyTorch、Triton 六个后端文件；MoE 路由的 `GateLinear` 按条件在 CuTe DSL、专用 CUDA kernel、cuBLAS、`F.linear` 之间分七级挑选。

本文的例子在这张表上有三个落点：`_C.fused_add_rms_norm` 与融合量化 kernel 是 CUDA C++；开编译时 Inductor 生成的是 Triton；Helion 下的 `rms_norm_dynamic_per_token_quant` 是同一类计算（加残差、RMSNorm、动态 per-token 量化）的 Helion 版本，带一个用原语写的 `baseline` 函数供自动调优时对拍。几种写法从第 3 节起逐个看。

### 2. 写一个 kernel 要做的六个决定

七种技术栈看上去差别很大，写同一个计算时要做的决定却是同一批。以「一行加残差再做 RMSNorm」为例：

1. **一行交给谁**：开多少个线程块，每块管哪一行；
2. **行内元素怎么分**：4096 个元素分给块里的哪些线程；
3. **一次读写多宽**：逐个元素读，还是一条指令读 16 字节；
4. **部分和怎么合并**：每个线程只有自己那几个元素的平方和，要合成一行的总和；
5. **系数怎么交回给每个线程**：总和算出 `rsqrt` 之后，所有线程都要用；
6. **怎么编译、怎么启动**。

语言越靠上层，这六个决定里由编译器做的就越多。接下来五节按这个顺序看五份 vLLM v0.35.0 的真实源码，都是 RMSNorm 或「加残差 + RMSNorm」。先看第 2 个决定在四种写法里的样子，把一行缩到 32 个元素、4 个线程：

![一行 32 个元素分给线程的四种写法：CUDA C++ 轮流认领、CuTe DSL 用布局描述、Triton 整行一个张量、Helion 按块循环](/img/in-post/operator-implementation-routes-row-to-threads.svg)

**说明**：

- **CUDA C++**：循环 `idx = threadIdx.x; idx += blockDim.x` 直接写出每个线程拿哪几个下标；
- **CuTe DSL**：写一个布局，说明「线程号、线程内第几个」对应哪个下标，读写时按它自动切。图里每个线程拿 2 段、每段连续 4 个；
- **Triton**：整行是一个张量，代码里没有线程。元素分给谁由编译器定；
- **Helion**：一行切成若干块，写一个按块的循环。每块再怎么分给线程，由它生成的 Triton 代码交给 Triton 编译器定。

### 3. CUDA C++：写一个线程做什么

kernel 函数体在[第二章第 4 节](#4-直接手写在-kernel-里把三步做完)已经读过：两遍循环，中间用 `BlockReduce` 合并平方和，线程 0 算出系数写进共享内存。写 CUDA C++ 还差另一半：CPU 一侧怎样启动它。下面是不带量化的 `fused_add_rms_norm` 的启动函数：

```cpp title="csrc/layernorm_kernels.cu：fused_add_rms_norm 的启动部分（v0.35.0，节选，宏 LAUNCH_FUSED_ADD_RMS_NORM 已展开一支）"
void fused_add_rms_norm(torch::stable::Tensor& input,     // [..., hidden_size]
                        torch::stable::Tensor& residual,  // [..., hidden_size]
                        std::optional<torch::stable::Tensor> weight,
                        double epsilon) {
  int hidden_size = input.size(-1);
  int num_tokens = input.numel() / hidden_size;
  // !ref cu-grid
  dim3 grid(num_tokens);
  // ...
  // !ref cu-block +2
  const int max_block_size =
      batch_invariant_launch ? 1024 : ((num_tokens < 256) ? 1024 : 256);
  dim3 block(std::min(hidden_size, max_block_size));
  // ...
  // !ref cu-type +1
  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "fused_add_rms_norm_kernel", [&] {
        // !ref cu-launch +5
        vllm::fused_add_rms_norm_kernel<scalar_t, width, true>
            <<<grid, block, 0, stream>>>(
                input.mutable_data_ptr<scalar_t>(), input_stride,
                residual.mutable_data_ptr<scalar_t>(),
                weight->const_data_ptr<scalar_t>(), epsilon, num_tokens,
                hidden_size, residual_stride);
      });
}
```

**说明**：

1. [一行一个 block](#cu-grid)：`grid` 取 token 数，kernel 里的 `blockIdx.x` 就是行号；
2. [一个 block 多少线程由人定](#cu-block)：不到 256 行时用 1024 个线程，行多了改用 256 个。源码注释给的理由是，行多时小一些的 block 能让更多 block 同时驻留，更好地掩盖显存延迟；
3. [按数据类型选模板实例](#cu-type)：`scalar_t` 是模板参数，bf16、fp16、fp32 各编译出一份，这个宏在运行时按张量类型挑一份；
4. [`<<<grid, block, 0, stream>>>`](#cu-launch) 是 CUDA C++ 的启动语法，第三个参数是动态共享内存的字节数。这里是 0，因为 kernel 里的 `__shared__` 变量大小在编译时已经确定。

`width` 决定一次读写多宽：地址和步长都对齐时取 8，走一次读 8 个 bf16（16 字节）的特化版本；不满足就取 0，走逐个元素的通用版本。**两个版本是两份手写的 kernel**，这就是「完全控制」的代价。

写完之后由 `nvcc` 在构建 wheel 时编译进 `_C`，再注册成 PyTorch 算子（[第五章](#五手写的-kernel-怎样让-python-调到)）。线程、block 和启动语法从头讲起，见[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html)；共享内存与块内求和见[《共享内存与 reduction》](/shared-memory-reduction-and-softmax.html)。

### 4. Triton：写一个 block 做什么

vLLM 的 `vllm/kernels/triton/fused_pre_fc_norms.py` 里有一个很短的 Triton kernel，把两个输入各做一次 RMSNorm 再拼起来，Qwen3.5 的 MTP（多 token 预测）层在用。它的归一化是 Gemma 风格，乘的是 `1 + weight`，其余和本文的公式相同。下面只留其中一个输入：

```python title="vllm/kernels/triton/fused_pre_fc_norms.py：RMSNorm 的 Triton 写法（v0.35.0，节选，只留 embeds 一路）"
@triton.jit
def _gemma_rms_norm(x, w, eps, HIDDEN_SIZE: tl.constexpr):
    x = x.to(tl.float32)
    # !ref tr-sum
    mean_sq = tl.sum(x * x, axis=0) / HIDDEN_SIZE
    # !ref tr-rsqrt
    rrms = tl.rsqrt(mean_sq + eps)
    w = w.to(tl.float32) + 1.0
    return (x * rrms) * w

@triton.jit
def _fused_pre_fc_norms_kernel(
    embeds_ptr, embeds_stride, emb_w_ptr, eps, out_ptr, out_stride,
    H: tl.constexpr, BLOCK: tl.constexpr,
):
    # !ref tr-pid
    tok = tl.program_id(0)
    # !ref tr-off +1
    off = tl.arange(0, BLOCK)
    mask = off < H

    # !ref tr-load +1
    e = tl.load(embeds_ptr + tok * embeds_stride + off, mask=mask, other=0.0)
    ew = tl.load(emb_w_ptr + off, mask=mask)
    e_normed = _gemma_rms_norm(e, ew, eps, H)
    tl.store(out_ptr + tok * out_stride + off, e_normed, mask=mask)

# !ref tr-launch +3
_fused_pre_fc_norms_kernel[(n,)](
    inputs_embeds, inputs_embeds.stride(0), emb_weight, eps, out, out.stride(0),
    h, triton.next_power_of_2(h),
)
```

**说明**：

1. [`tl.program_id(0)`](#tr-pid) 相当于 `blockIdx.x`。一个 program 就是一个 block，这里一行一个；
2. [`off` 是一个长度为 `BLOCK` 的整数张量](#tr-off)，一次表示整行的下标。`BLOCK` 必须是 2 的幂，所以取不小于 `H` 的最小的 2 的幂，多出来的位置用 `mask` 屏蔽。`hidden_size` 是 4096 时正好不用补，是 5120 时要补到 8192；
3. [`tl.load`](#tr-load) 一次读出整行。被屏蔽的位置填 `other=0.0`，这样求平方和时它们贡献 0；
4. [`tl.sum`](#tr-sum) 一句话顶 CUDA 版的三件事：各线程累加、`BlockReduce`、需要的同步。共享内存由编译器分配；
5. [系数直接参与后面的乘法](#tr-rsqrt)：`rrms` 是标量，`x` 是张量，相乘时编译器负责让每个线程都拿到它，不用写 `s_variance` 和 `__syncthreads()`；
6. [`kernel[(n,)](…)`](#tr-launch) 就是启动，方括号里是 grid。带 `tl.constexpr` 的参数是编译期常量，每换一个取值编译一份，第一次遇到时现场编译。

要改成本文的「加残差 + RMSNorm」，只需在读出 `e` 之后再 `tl.load` 一次残差、转成 fp32 相加，把和 `tl.store` 回残差，再拿这个和去做归一化。

**没写出来的部分由编译器定**：每个 program 用多少线程可以传 `num_warps`（一个 warp 是 32 个线程），不传时默认是 4，即 128 个线程；哪个线程拿哪些元素、一次读多宽、共享内存用多少，代码里都看不到。整行数据从读入到写出一直留在寄存器里，和 CUDA 版第二遍循环重新读一次 `residual` 不同。逐个原语的讲解见[《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html#2-四个原语program_idarangeloadstoremask)。

### 5. Helion：写 PyTorch 操作，再说按什么切块

Helion 是 PyTorch 生态里的 kernel DSL，它不直接生成机器码，而是**生成 Triton 源码**，再走 Triton 的编译流程。说它是「DSL 之上的 DSL」没有错：它比 Triton 又高了一层。PyTorch v2.14 的 Inductor 也这样看待它，把它当成一种外部 Triton 模板（`select_algorithm.py` 的 `ExternalTritonTemplateKernel`）。

vLLM 里和本文例子最接近的是 `rms_norm_dynamic_per_token_quant`：加残差、RMSNorm、动态 per-token 量化（每行现算一个 scale）。

```python title="vllm/kernels/helion/ops/rms_norm_dynamic_per_token_quant.py：第一遍与最后一遍循环（v0.35.0，节选）"
# !ref h-tile-m
for tile_m in hl.tile(num_tokens, block_size=1):
    rms = hl.zeros([tile_m], dtype=torch.float32)
    # !ref h-tile-n +4
    for tile_n in hl.tile(hidden_size):
        x_blk = input[tile_m, tile_n].to(torch.float32)
        if residual is not None:
            x_blk = x_blk + residual[tile_m, tile_n]
        rms = rms + x_blk.pow(2).sum(dim=-1)

    rms = torch.rsqrt(rms * (1.0 / hidden_size) + epsilon)
    # ……中间一遍循环：求这一行绝对值的最大值，得到 s_blk

    # !ref h-last
    for tile_n in hl.tile(hidden_size):
        x_blk = input[tile_m, tile_n].to(torch.float32)
        if residual is not None:
            x_blk = x_blk + residual[tile_m, tile_n]
            residual[tile_m, tile_n] = x_blk.to(residual.dtype)
        x_blk = (x_blk * rms[:, None]).to(input.dtype) * weight[None, tile_n]
        # ……除以 s_blk、截断、转类型，写进 result[tile_m, tile_n]
```

**说明**：

1. [外层 `hl.tile(num_tokens, block_size=1)`](#h-tile-m)：最外层的循环变成 grid，每次迭代是一个 block，也就是一行一个；
2. [内层 `hl.tile(hidden_size)`](#h-tile-n)：一行切成若干块，在同一个 block 里依次处理。**没写块多大**，这是留给自动调优的参数；
3. 读写就是下标 `input[tile_m, tile_n]`，计算就是 PyTorch 操作，不出现指针、`arange` 和 `mask`；
4. [最后一遍](#h-last)重新读输入：一行不一定整行放在寄存器里，要用两次的数据按块再读一遍；
5. 启动时像普通函数一样调用，不写 grid，grid 从最外层循环推出来。

块多大、用几个 warp，来自自动调优。源码里给它配了一个只用原语写的 `baseline` 函数，调优时每个候选配置的结果都要和它对得上。vLLM 把调好的结果存成 JSON 随仓库发布，运行时按 `hidden_size` 和行数挑一份，不在线搜索。例如 H100、`hidden_size` 2048、1 行的那份配置，三个内层循环的块都取 2048，即整行一次处理，`num_warps` 取 8。

Helion 和 Triton 的分工：

| 决定 | Triton | Helion |
|---|---|---|
| 一行交给谁 | 人写：`kernel[(n,)]` 加 `tl.program_id(0)` | 人写：最外层 `hl.tile` |
| 一次处理多大一块 | 人写：`BLOCK` 参数 | 自动调优，人也可以指定 |
| 指针、下标、越界屏蔽 | 人写：`ptr + off`、`mask` | 编译器从 `input[tile_m, tile_n]` 推出 |
| 用几个 warp | 人传 `num_warps`，或用默认值 | 自动调优 |
| 元素怎么分给线程、共享内存 | Triton 编译器 | 同左，经过生成的 Triton 代码 |

Table: 同一个 kernel 里 Triton 与 Helion 的分工

### 6. TileLang：按块写，但存储层级要写明

TileLang 也按块写，和 Triton 的区别是**数据放在哪一层由人写明**。vLLM 只在 DeepSeek V4 的 mHC 里用它，其中一个 kernel 末尾正好带一段 RMSNorm。它前面的「第一遍」把一行结果写进共享内存 `output_shared`，同时累加平方和 `sumsq_per_pos`；下面是合并平方和与「第二遍」：

```python title="vllm/model_executor/kernels/mhc/tilelang_kernels.py：mhc_pre_big_fuse_with_norm_tilelang 里的 RMSNorm（v0.35.0，节选）"
# !ref tl-kernel
with T.Kernel(num_tokens, threads=96) as i:
    # ……第一遍：写 output_shared，累加 sumsq_per_pos
    # !ref tl-reduce +1
    sumsq = T.alloc_fragment(1, T.float32)
    T.reduce_sum(sumsq_per_pos, sumsq, dim=0)
    rsqrt_norm = T.alloc_fragment(1, T.float32)
    rsqrt_norm[0] = T.rsqrt(sumsq[0] / hidden_size + norm_eps)

    # !ref tl-pipe
    for i0_h in T.Pipelined(hidden_size // hidden_block, num_stages=2):
        # !ref tl-copy +3
        w_shared = T.alloc_shared(hidden_block, T.bfloat16)
        w_local = T.alloc_fragment(hidden_block, T.float32)
        T.copy(norm_weight[i0_h * hidden_block], w_shared)
        T.copy(w_shared, w_local)

        ol = T.alloc_fragment(hidden_block, T.float32)
        # !ref tl-par
        for i1_h in T.Parallel(hidden_block):
            ol[i1_h] = (
                output_shared[i0_h * hidden_block + i1_h]
                * rsqrt_norm[0]
                * w_local[i1_h]
            )
        T.copy(ol, layer_input[i, i0_h * hidden_block])
```

**说明**：

1. [`T.Kernel(num_tokens, threads=96) as i`](#tl-kernel)：grid 和每个 block 的线程数写在一起，`i` 是行号；
2. [`T.reduce_sum`](#tl-reduce) 相当于 `tl.sum`，跨线程合并由编译器生成；
3. [两种分配对应两层存储](#tl-copy)：`alloc_shared` 在共享内存，`alloc_fragment` 在各线程的寄存器。数据从显存到共享内存、再到寄存器，每一步 `T.copy` 都写出来；
4. [`T.Pipelined(…, num_stages=2)`](#tl-pipe)：搬下一块的同时算这一块，同时在途两块；
5. [`T.Parallel`](#tl-par) 的循环体分给 block 里的线程，哪个线程拿哪几个由编译器推。

存储层级和流水线写明了，融合进更多步骤时更容易控制共享内存用量；代价是比 Triton 多写几行搬运。用它写矩阵乘见[《Kernel DSL 的版图》](/kernel-dsl-landscape-one-gemm-six-ways.html#六tilelang块级写法存储层级与流水由程序员标)。

### 7. CuTe DSL 与 FlyDSL：用 Python 写线程级的 kernel

CuTe DSL 用 Python 写，但控制粒度和 CUDA C++ 是同一层：有线程号、有共享内存、有同步。区别在于**下标公式换成了布局**。vLLM 的 Step5 模型用它写了「加残差 + RMSNorm」：

```python title="vllm/models/step5/nvidia/ops/rms_norm.py：RMSNormKernel.kernel（v0.35.0，节选）"
@cute.kernel
def kernel(self, x, weight, residual, y, eps, weight_bias):
    # !ref ct-id +1
    tid = cute.arch.thread_idx()[0]
    row = cute.arch.block_idx()[0]
    tile = (1, self.hidden_size)
    vectors = self.hidden_size // (self.threads * self.vec)
    # !ref ct-layout +3
    tv = cute.make_layout(
        ((self.threads, 1), (self.vec, vectors)),
        stride=((self.vec, 1), (1, self.threads * self.vec)),
    )
    # ……
    # !ref ct-slice +3
    thread_copy = cute.make_tiled_copy(x_atom, tv, tile).get_slice(tid)
    tx = thread_copy.partition_S(cute.local_tile(x, tile, (row, 0)))
    xf = cute.make_fragment_like(tx)
    cute.copy(x_atom, tx, xf)
    # ……读 weight；values = x + residual，并写回 residual

    # !ref ct-reduce +3
    partial = (values * values).reduce(
        cute.ReductionOp.ADD, init_val=0.0, reduction_profile=0
    )
    total = cute.arch.warp_reduction(partial, operator.add)
    if cutlass.const_expr(self.threads > 32):
        # !ref ct-smem +9
        smem = utils.SmemAllocator()
        sums = smem.allocate_tensor(
            Float32, cute.make_layout(self.threads // 32), byte_alignment=4
        )
        if tid % 32 == 0:
            sums[tid // 32] = total
        cute.arch.sync_threads()
        total = Float32(0.0)
        for warp in cutlass.range_constexpr(self.threads // 32):
            total = total + sums[warp]

    inverse_rms = cute.math.rsqrt(total / self.hidden_size + eps, fastmath=True)
    normalized = (values * inverse_rms) * (wf.load().to(Float32) + weight_bias)
    # ……写回 y
```

节选去掉了类型注解。`hidden_size` 为 4096 时，`threads` 是 128，`vec` 是 4，`vectors` 是 8，每个线程拿 8 段、每段连续 4 个，共 32 个元素。

**说明**：

1. [线程号和行号](#ct-id)和 CUDA 的 `threadIdx.x`、`blockIdx.x` 一一对应；
2. [布局 `tv`](#ct-layout) 读作：线程 t 的第 j 段第 v 个元素，下标是 `4t + v + 512j`。上一张图里 CuTe DSL 那一行就是它的缩小版；
3. [按布局切出本线程的份](#ct-slice)：`get_slice(tid)` 之后，`cute.copy` 只搬这个线程的 32 个元素，不用再写下标公式；
4. [三级求和](#ct-reduce)：先在线程内加 32 个数，再用 `warp_reduction` 合并一个 warp 的 32 个线程；
5. [跨 warp 用共享内存](#ct-smem)：4 个 warp 各写一个部分和，同步之后，每个线程自己把 4 个数加起来、自己算 `rsqrt`。CUDA 版由线程 0 算好再发给大家，这里每个线程算一遍，省了一次写共享内存和一次同步。

启动分两步：`@cute.jit` 标注的 `__call__` 里写 `.launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)`；外层用 `cute.compile(…)` 先编译，按数据类型、`hidden_size`、有没有残差缓存结果，之后每次调用只传指针和行数。

**FlyDSL** 是 AMD GPU 上对应的写法，随 AITER 安装（包名 `flydsl`）。两者几乎可以逐项对上：

| 要写的东西 | CuTe DSL | FlyDSL（`gqa_verify.py`） |
|---|---|---|
| 标注 kernel 与启动函数 | `@cute.kernel`、`@cute.jit` | `@flyc.kernel`、`@flyc.jit` |
| 取编号 | `cute.arch.block_idx()`、`thread_idx()` | `fx.block_idx.x`、`fx.thread_idx.x` |
| 启动 | `.launch(grid=…, block=…, stream=…)` | `.launch(grid=…, block=…, stream=…)` |
| 一组同步执行的线程 | 32 个（warp） | 64 个（wave），源码里是 `h = tid // 64` |

Table: CuTe DSL 与 FlyDSL 的写法对照

### 8. CUTLASS：矩阵乘用模板拼，不写循环

前面五节的例子都是 RMSNorm，CUTLASS 不行：它是专门拼矩阵乘和卷积的 C++ 模板库。RMSNorm 用它没有好处，FP8 线性层的矩阵乘才是它的场景。用 CUTLASS 3.x 写 kernel，写的主要是**类型**：

```cpp title="csrc/quantization/w8a8/cutlass/c3x/scaled_mm.cuh：cutlass_3x_gemm 的拼装（v0.35.0，节选）"
// !ref cl-epi +5
using CollectiveEpilogue =
    typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape,
        ClusterShape, cutlass::epilogue::collective::EpilogueTileAuto,
        ElementAcc, float, ElementC, StrideC, AlignmentCD, ElementD, StrideD,
        AlignmentCD, EpilogueSchedule, EVTCompute>::CollectiveOp;

// !ref cl-main +7
using CollectiveMainloop =
    typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
        ElementAB, cutlass::layout::RowMajor, AlignmentAB,
        ElementAB, cutlass::layout::ColumnMajor, AlignmentAB,
        ElementAcc, TileShape, ClusterShape,
        Stages,
        KernelSchedule>::CollectiveOp;

// !ref cl-kernel +2
using KernelType = enable_sm90_or_later<cutlass::gemm::kernel::GemmUniversal<
    cute::Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue,
    cutlass::gemm::PersistentScheduler>>;
```

**说明**：

1. [主循环](#cl-main)：给出架构（`Sm90` 是 H100）、A 和 B 的类型与存放顺序、每个 block 算多大一块输出（`TileShape`）、流水线级数，`CollectiveBuilder` 选出一份用上 TMA 和 `wgmma` 的主循环；
2. [收尾（epilogue）](#cl-epi)：矩阵乘的结果写出去之前还要做什么。vLLM 在这里接上乘 scale、加 bias，所以「矩阵乘 + 反量化」天然是一个 kernel；
3. [拼成一个 kernel 类型](#cl-kernel)：主循环、收尾加调度器。之后 `cutlass_gemm_caller` 填好形状和指针，调 `gemm_op.run(…)` 启动。

换一代 GPU，`Sm90` 要换成 `Sm100`、`Sm120`，可选的调度和 tile 也跟着变，所以同一目录下按架构分了多组文件。主循环内部怎样工作、Tensor Core 要什么样的数据排布，见[《Tensor Core、CUTLASS 与 CuTe》](/tensor-cores-cutlass-and-cute.html#六cutlass-与-cute)；同一个矩阵乘用六种技术栈各写一遍，见[《Kernel DSL 的版图》](/kernel-dsl-landscape-one-gemm-six-ways.html)。

把几种 RMSNorm 的写法对到第 2 节的六个决定上：

| 决定 | CUDA C++ | CuTe DSL | TileLang | Triton | Helion |
|---|---|---|---|---|---|
| 一行交给谁 | `dim3 grid(num_tokens)` | `.launch(grid=(rows, 1, 1))` | `T.Kernel(num_tokens, …)` | `kernel[(n,)]` | 最外层 `hl.tile` |
| 行内元素怎么分 | 人写循环步长 | 人写布局 | 编译器 | 编译器 | 编译器 |
| 一次读写多宽 | 人写特化版本 | 人写拷贝宽度 | 编译器 | 编译器 | 编译器 |
| 部分和怎么合并 | `BlockReduce` | `warp_reduction` 加共享内存 | `T.reduce_sum` | `tl.sum` | `.sum(dim=-1)` |
| 系数怎么交回 | 共享内存加同步 | 每个线程各算一遍 | 编译器 | 编译器 | 编译器 |
| 怎么编译 | 构建 wheel 时 `nvcc` | 运行时 JIT | 运行时 JIT | 运行时 JIT | 生成 Triton 后 JIT |

Table: 同一个 RMSNorm 在五种技术栈里，六个决定各由谁做

### 9. CPU 上的手写：向量指令、OpenMP 与现成的库

第 1 节的七种里，CPU 上能用的只有 Triton：`requirements/cpu.txt` 在 x86_64 上装的是 triton-cpu 3.8.0，`vllm/platforms/cpu.py` 在 x86 上发现没有 Triton 会直接报错。其余 CPU kernel 在 `csrc/cpu/` 下，共 94 个文件，编成 CPU 版的 `_C` 扩展。它们用的是另一套办法：

| 办法 | 在 vLLM v0.35.0 里的证据 | 例子 |
|---|---|---|
| 向量指令包成向量类型 | `cpu_types.hpp` 按编译目标只包含一个头文件：x86、ARM、RISC-V、POWER（VSX）、s390x（VXE）各一个，都不是时退回标量版 | x86 的 `FP32Vec8` 里是一个 `__m256`，8 个 fp32 |
| [OpenMP](# "tip: C / C++ 的多线程并行标准：在循环前写一行 #pragma omp parallel for，编译器就把各次迭代分给多个线程。") 按行并行 | 28 个文件里有 `#pragma omp`；`cmake/cpu_extension.cmake` 加 `-fopenmp` | 下面的 `rms_norm_impl` |
| 按指令集各写一份 | attention 有 13 个 `cpu_attn*` 文件，`micro_gemm/` 下有 8 个头文件，按 AMX、NEON、RVV、VSX、VXE 等分 | `cpu_attn_amx.hpp`：用 x86 的矩阵扩展 [AMX](# "tip: Advanced Matrix Extensions，Intel 自 Sapphire Rapids 起的矩阵扩展指令：一组二维的 tile 寄存器加上 tile 之间的点积指令，用来加速 bf16、int8 的矩阵乘。") |
| 同一份源码按指令集编两遍 | x86 上扩展库名是 `_C_AVX2` 和 `_C_AVX512`，导入时二选一（`CpuPlatform.import_kernels`） | |
| 调库 | oneDNN（`dnnl_kernels.cpp`）、zentorch | 第二章第 5 节 |
| 从别的引擎移植 | `sgl-kernels/` 下 31 个文件，文件头注明改自 SGLang 的 CPU kernel | `moe.cpp`、`gemm.cpp`、`flash_mla.cpp` |

Table: vLLM v0.35.0 里 CPU kernel 的几种写法（csrc/cpu/）

CPU 版的 RMSNorm 可以和 CUDA 版（[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#1-vllm_c-的-cuda-kernel一行交给一个线程块)）逐句对照：

```cpp title="csrc/cpu/layernorm.cpp：rms_norm_impl 的第一遍循环（v0.35.0，节选）"
// !ref c-omp +1
#pragma omp parallel for
for (int i = 0; i < num_tokens; ++i) {
  vec_op::FP32Vec8 variance(0.0);
  auto input_p = input + i * hidden_size;
  auto output_p = out + i * hidden_size;
  // !ref c-sum +4
  for (int j = 0; j < hidden_size; j += VEC_ELEM_NUM) {
    scalar_vec_t x(input_p + j);
    vec_op::FP32Vec8 fp32_x(x);
    variance = variance + fp32_x * fp32_x;
  }

  // !ref c-rsqrt +1
  float s_variance =
      1.0f / sqrtf(variance.reduce_sum() / (float)hidden_size + epsilon);
  vec_op::FP32Vec8 fp32_s_variance(s_variance);
```

节选省略了第二遍循环：它把每 8 个元素乘上 `fp32_s_variance` 和 `weight`，转回原类型写出去。

**说明**：

| 对比项 | CUDA 版 | CPU 版 |
|---|---|---|
| 一行交给谁 | 一个 block，`blockIdx.x` 是行号 | [OpenMP 的一次循环迭代](#c-omp)，由一个线程从头做到尾 |
| 一行之内怎样并行 | 几百个线程各拿 8 个元素 | 一个线程用向量指令，[每次处理 8 个元素](#c-sum) |
| 平方和怎样合并 | `BlockReduce` 在 block 内合并各线程的部分和，要 `__syncthreads()` | 向量的 8 个分量各自累加，[最后 `reduce_sum()` 加成一个数](#c-rsqrt)；一行只在一个线程里，不用同步 |
| 换硬件要改什么 | 每个架构重编；新指令要新写 | 换一个 `cpu_types_*.hpp`，kernel 本身不动 |

Table: rms_norm 的 CUDA 版与 CPU 版

v0.35.0 的 CPU 平台上，优先级表默认只有 `native`，RMSNorm 实际走的是原语（PyTorch 自带的 CPU kernel 本身已经向量化）；`rms_norm_impl` 登记在 `torch.ops._C.rms_norm` 的 CPU 键上（`csrc/cpu/torch_bindings.cpp`）。这里拿它做例子，是因为它和 CUDA 版算的是同一件事。真正离不开手写的是矩阵乘、attention 和 MoE：`fused_moe/experts/` 下的 `cpu_moe.py`、`cpu_int4_moe.py` 把 `csrc/cpu/cpu_fused_moe.cpp` 等 kernel 接成 MoE 的专家后端，`zentorch_moe.py` 接的是 zentorch 库。

### 10. 从源码到机器码：什么时候编译

七种技术栈写出来的东西最后都要变成 GPU 的机器码，区别在于这一步发生在什么时候、经过哪些中间层：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：七种手写技术栈从源码到 GPU 机器码的路径
flowchart TB
    subgraph BUILD["构建 wheel 时编译"]
        direction TB
        B1["<b>CUDA C++、CUTLASS / CuTe</b><br/>• nvcc 按 arch 列表编译<br/>• 机器码打进 _C 扩展"]
    end
    subgraph JIT["运行时第一次调用时编译（JIT）"]
        direction TB
        J1["<b>Helion</b><br/>• 生成 Triton 代码"]
        J2["<b>Triton</b><br/>• Triton 编译器生成 PTX 再到机器码"]
        J3["<b>CuTe DSL</b><br/>• 经 MLIR 生成机器码"]
        J5["<b>FlyDSL</b><br/>• 经 MLIR 生成 AMD GPU 的机器码"]
        J4["<b>TileLang</b><br/>• 经 TVM 生成 CUDA 源码再编译"]
        J1 --> J2
    end
    G["<b>GPU 机器码</b><br/>• 由 GPU 驱动加载到 GPU 上执行"]
    B1 --> G
    J2 --> G
    J3 --> G
    J5 --> G
    J4 --> G
```

**说明**：

- 构建期编译的两种，wheel 里就带着每个 arch 的机器码：安装后马上能用，但每多支持一个 arch，构建时间和包体积就涨一截；
- JIT 路线要在首次遇到尚未编译的特化时生成目标代码：同一个 kernel 碰到新的数据类型或编译期常量（例如另一个 `hidden_size`、另一种分块大小）就要再编一份。CUDA Graph 捕获期间不能触发编译，所以要在捕获之前按要用到的形状各调用一次，叫预热（[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#3-手写-kernel-要满足的条件)）；
- PTX 是 NVIDIA GPU 的中间汇编，MLIR 和 TVM 是两套编译器基础设施；这里只需要知道它们都在运行时才把 kernel 编成机器码。

表里列的是 vLLM v0.35.0 的具体实现，不是硬件支持矩阵。CUDA/PTX 不能直接给昇腾 NPU 或 Google TPU 跑；某种 DSL 即使另有目标后端，也不能证明表里的 kernel 已移植并在那块卡上通过测试。vLLM 的[安装文档](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/getting_started/quickstart.md)分别把昇腾和 TPU 指向 `vllm-ascend` 与 `vllm-tpu`，这是引擎的接入路径，不是上面这些 kernel 的兼容承诺。

### 11. 各自换来什么、锁定什么

![七种手写技术栈：人决定多少、锁定什么、何时编译](/img/in-post/operator-implementation-routes-stack-spectrum.svg)

**说明**：

- 从左到右，写 kernel 的人要亲自决定的东西越来越少。CUDA C++ 要定每个线程读哪几个元素、共享内存怎么用（第 3 节）；CUTLASS / CuTe 用模板拼出 Tensor Core 的矩阵乘和 [TMA](# "tip: Tensor Memory Accelerator，H100 起的硬件单元，一条指令在显存和共享内存之间搬一整块数据。") 拷贝；CuTe DSL 和 FlyDSL 用 Python 写同一层次的布局与拷贝，前者给 NVIDIA，后者给 AMD；
- TileLang 和 Triton 都以一块数据为单位写。TileLang 要显式写[流水线](# "tip: 软件流水：把一块数据从 HBM 搬进共享内存的同时计算上一块，num_stages 是同时在途的块数。")和共享内存（mHC 的 kernel 写的是 `T.Pipelined(…, num_stages=2)` 和 `T.alloc_shared`），Triton 的共享内存由编译器安排；Helion 只写 PyTorch 操作和切块方式，块多大交给自动调优（第 5 节）；
- 越往左，换来的是控制力和新硬件特性最早可用，锁定的是一家厂商的架构和少数专家：CUTLASS 的 sm90 kernel 要 `9.0a` 这类[架构专属目标](# "tip: 带 a 后缀的目标（sm_90a、sm_100a）能用这一代独有的指令，如 Hopper 的 wgmma、setmaxnreg，生成的代码只能在这一代上跑。见《CUDA 编程模型与第一个 kernel》第七章的「架构专属目标 sm_90a」。")，换一代 GPU 要新写一份；越往右写得越快，锁定的换成编译器的版本和每种 GPU 型号一份的分块配置；
- 最下一行是编译时机，和第 10 节的图一致。JIT 编译的五种把编译从构建期挪到了运行期：wheel 小了、不用为每个 arch 预编译，但启动时间、预热、和 CUDA Graph 的配合都要另外管。构建期的这笔账是《算子工程》系列的《依赖、构建与交付》的内容。

| 技术栈 | 换来 | 锁定 | 在 vLLM 里的可见代价 |
|---|---|---|---|
| CUDA C++ | 完全控制线程、共享内存、向量化读写 | 只在 NVIDIA（经 HIP 兼容层也编给 ROCm）；每个 kernel 是一份要维护的 C++ | 随 wheel 预编译，编译时间与包体积随 arch 列表增长 |
| CUTLASS / CuTe C++ | Tensor Core、TMA、[warp 特化](# "tip: warp 是 32 个线程一组同步执行的单位。warp 特化指一个 block 里让一部分 warp 专门搬数据、另一部分专门计算。")等新硬件特性最早可用 | 绑定架构：sm90 的 kernel 要 `9.0a` 这类架构专属目标，换代要新写一份；模板代码只有少数人能改 | 每个架构一组 `.cu`，`CMakeLists.txt` 按 arch 交集决定编哪些 |
| CuTe DSL | CuTe 的表达力加 Python 的迭代速度 | 仍绑定 NVIDIA 架构；JIT 编译依赖 `nvidia-cutlass-dsl` 版本 | 首次调用要编译，捕获 CUDA Graph 前要预热 |
| FlyDSL | 用 Python 写 AMD GPU 上线程级的 kernel，能直接用 [MFMA](# "tip: AMD GPU 上的矩阵乘加指令，作用相当于 NVIDIA 的 Tensor Core 指令。gqa_verify.py 的 QK、PV 两次矩阵乘都跑在 bf16 的 MFMA 上。") 这类指令 | 只有 AMD GPU；版本跟着 AITER 走 | 首次调用要编译；kernel 按模型、按架构（如 gfx950）各写一份；`docker/Dockerfile.rocm` 换 AITER 版本时要把它要求的 `flydsl` 一起装上 |
| Triton | 块级编程，一个人能写一批融合 kernel；Inductor 本身也生成它 | 极限性能依赖编译器；版本随 PyTorch 走；分块参数要按 GPU 型号调 | `fused_moe/configs/` 下 369 个调优 JSON |
| TileLang | 用块级写法描述分块与流水线，写出接近手写的融合 kernel | 版本更新快（CUDA 与 ROCm 的依赖分别钉 0.1.12、0.1.10） | 首次编译慢，mHC 要专门的预热脚本 |
| Helion | 写法接近 PyTorch，自动调优分块参数 | 生成 Triton，继承 Triton 的约束；调优结果按 GPU 型号存 | `configs/<算子>/nvidia_h100.json`、`nvidia_b200.json` 逐个型号维护 |

Table: 七种手写技术栈换来与锁定的东西

表里最后一列是这些锁定在 vLLM 仓库里看得见的样子：每个架构一组 `.cu`、369 个 Triton 调优 JSON、按 GPU 型号存的 Helion 配置、按模型和厂商分目录的 CuTe DSL 与 FlyDSL kernel。

### 12. 押注几种

vLLM v0.35.0 一个仓库在 GPU 上就用到了七种，这是一个社区项目吸收各方贡献的结果，不等于一个算子团队也该同时维护七种。按场景押注：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个新算子用哪种技术栈写
flowchart TB
    Q0{"现成的库里有这个算子吗"}
    Q0 -- "有" --> L["<b>调外部库，不手写</b><br/>• 第二章第 5 节"]
    Q0 -- "没有" --> Q{"算子跑在哪种硬件上"}
    Q -- "NVIDIA GPU" --> P{"在极限性能的核心路径上吗"}
    Q -- "AMD GPU" --> A["<b>③ CUDA C++ 经 HIP，或 Triton</b><br/>• 核心路径用 FlyDSL 或等 AITER 提供"]
    Q -- "CPU" --> CP["<b>④ 向量类型加 OpenMP</b><br/>• 小算子先用原语<br/>• 矩阵乘先看 oneDNN、zentorch"]
    Q -- "其他硬件" --> V["<b>⑤ 厂商的 kernel 语言或算子库</b><br/>• 经硬件插件接入"]
    P -- "是：GEMM、attention、MoE" --> C["<b>① CUTLASS / CuTe 或 CuTe DSL</b><br/>• 换来：新硬件特性第一时间可用<br/>• 锁定：单一厂商、少数专家"]
    P -- "否：归一化、量化等融合算子" --> I{"编译器能从原语生成吗"}
    I -- "能" --> N["<b>② 写参考实现，交给编译器</b><br/>• Inductor 生成 Triton"]
    I -- "做不了" --> T["<b>② Triton 一类块级语言手写</b><br/>• 换来：开发效率、一定的可移植性<br/>• 代价：极限性能、依赖编译器版本"]
```

**说明**：

1. **极限性能的核心路径**（GEMM、attention 主路径、MoE 的 grouped GEMM）：先看库里有没有；要自己写时用 CUTLASS / CuTe 或其 Python DSL。换来新硬件特性的第一时间支持，锁定在单一厂商的硬件和少数专家；
2. **数量多、迭代快的融合算子**（归一化、激活、量化、RoPE 的各种组合）：优先交给编译器（Inductor 生成 Triton），编译器做不了的再用 Triton 一类块级语言手写，换来开发效率和一定的可移植性，代价是极限性能和对编译器版本的依赖；
3. **AMD GPU**：vLLM 的 CUDA C++ kernel 经 HIP 也编给 ROCm，Triton 主仓库自带 AMD 后端，这两种写一份两边能用；核心路径在 v0.35.0 里来自 AITER 库和 FlyDSL；
4. **CPU**：逐元素和规约的小算子先用原语；要手写时用 `csrc/cpu/` 那套向量类型加 OpenMP，一份源码覆盖 x86、ARM、RISC-V 等；矩阵乘先看 oneDNN、zentorch；
5. **其他硬件**：用各自厂商的 kernel 语言或算子库，经硬件插件接入（《算子工程》系列的《多硬件生态的形态与兼容》）。

**每多一种技术栈，就多一套构建或 JIT 预热、一套测试与调优配置、一批能看懂它的人。**TileLang、Helion 这类新语言，先在一两个算子上用（mHC、`vllm/kernels/helion/` 都是这种规模），证明收益后再扩大。

## 五、手写的 kernel 怎样让 Python 调到

模型代码是 Python 写的，kernel 写好之后还要有一个 Python 里能调用的入口。入口怎么做，看 kernel 是用什么写的。

### 1. 三种入口

| 入口 | Python 里的样子 | 适用的 kernel | vLLM v0.35.0 里的例子 |
|---|---|---|---|
| ① 注册成 PyTorch 算子 | `torch.ops.<命名空间>.<名字>(…)` | C++ / CUDA / CUTLASS 写的，编在扩展库里 | `csrc/torch_bindings.cpp` 在 `STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops)` 块里登记 `rms_norm`<br/>`vllm/kernels/vllm_c.py` 里调用 `torch.ops._C.rms_norm(output, x, weight, epsilon)` |
| ② 直接调 Python 函数 | `kernel[grid](…)`，或包着它的一个普通函数 | Triton 这类 Python DSL 写的：kernel 本身就是一个 Python 对象 | `vllm/model_executor/layers/activation.py` 里 `@triton.jit` 的 `_swiglustep_and_mul_kernel`<br/>`SwigluStepAndMul.forward_cuda` 调 `swiglustep_and_mul_triton(out, x, self.limit)`，后者调 `_swiglustep_and_mul_kernel[grid](…)` |
| ③ import 外部库的 Python 包 | `from flashinfer import …`，再调它的函数或对象 | 库里现成的 kernel，库自己做好了 Python 绑定 | `vllm/v1/attention/backends/flashinfer.py` 开头 `from flashinfer import (BatchDecodeWithPagedKVCacheWrapper, …)`<br/>`FlashInferImpl.forward` 里调 `decode_wrapper.run(…)` |

Table: 手写的 kernel 让 Python 调到的三种入口（vLLM v0.35.0）

**说明**：

- **①** 里的宏是 PyTorch 提供的。常见的名字是 `TORCH_LIBRARY`；vLLM v0.35.0 的 CUDA 扩展用的是它在 [stable ABI](# "tip: PyTorch 提供的一组跨版本保留的 C 接口。扩展只用这组接口时，PyTorch 升级后不用重编。见《无状态小算子——RMSNorm、激活与 RoPE》的「交付」一节。") 下的对应物 `STABLE_TORCH_LIBRARY_FRAGMENT`（登记 schema）和 `STABLE_TORCH_LIBRARY_IMPL`（把 C++ 函数挂到某种设备上）。命名空间 `_C` 就是宏的第一个参数，所以 Python 里写作 `torch.ops._C.rms_norm`；
- **②** 不经过任何注册：`@triton.jit` 修饰过的函数是一个 Python 对象，`kernel[grid](参数…)` 这一句就是启动它，`grid` 说明开多少个线程块。Triton 在第一次调用时把它编译成 GPU 机器码；
- **③** 的入口由库提供。FlashInfer 的 attention 是一组 wrapper 对象，分两步调：`plan` 在每步构建元数据时调（`FlashInferMetadataBuilder.build`），`run` 在各层的前向里调；
- 第四章的七种技术栈里，CUDA C++ 和 CUTLASS / CuTe 走 ①，Triton 走 ②。同一个引擎里三种入口并存。

### 2. 什么情况下才需要注册成 PyTorch 算子

三种入口里 ① 要写的东西最多：schema、挂到设备上的那一行、给编译器用的 Fake 实现、`.so` 的构建和加载。只有下面两种情况需要它：

1. **kernel 是 C++ / CUDA 写的**。编译好的 C++ 函数 Python 调不到，要有人把 Python 的张量参数转成 C++ 的、按张量所在的设备找到对应的函数。注册成 PyTorch 算子后，这两件事由 PyTorch 的 Dispatcher 做；
2. **要让它带着 schema 出现在 `torch.compile` 的图里**。编译器追踪模型时要知道一次调用改写了哪些参数、输出是什么形状和类型；pass 要在图里按名字认出它，才能匹配、替换。这两样都要求它是一个登记过的算子：改写谁写在 schema 里，形状由 Fake 实现给出。

Triton 写的 kernel 和库里的函数在不开编译时直接调就行，不必注册。① 的完整演示（schema、Dispatcher、挂到 CUDA 键、Fake 实现、`opcheck`、交付）在[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)，用的是 `torch.ops._C.rms_norm`。

### 3. 三种入口在编译图里的样子

情况 2 对 ②、③ 同样成立：Python 函数想作为一个节点进编译图，也要登记成 PyTorch 算子，只是登记这一步在 Python 里做，不用写 C++。v0.35.0 里能看到三种做法：

| 做法 | 例子 | 编译器看到什么 |
|---|---|---|
| 把调库的 Python 函数登记成自定义算子 | `vllm/compilation/passes/fusion/rms_quant_fusion.py`：`direct_register_custom_op(op_name="flashinfer_fused_add_rms_norm_nvfp4_quant", …, mutates_args=[…], fake_impl=…)`，函数体里调 FlashInfer 的 `add_rmsnorm_fp4quant`（第二章第 5 节） | 一个不透明的节点 `torch.ops.vllm.flashinfer_fused_add_rms_norm_nvfp4_quant`：知道它改写哪三个参数、输出什么形状，看不到里面 |
| 把整段调用包进一个大的自定义算子 | `vllm/model_executor/layers/attention/attention.py`：整个 attention 的前向登记成 `unified_attention_with_output`，`mutates_args=["output", "output_block_scale"]`。CUDA 平台的 `opaque_attention_op()` 返回真，模型层调的是 `torch.ops.vllm.unified_attention_with_output(…)` | 一个不透明的节点。后端是 FlashAttention、FlashInfer 还是 Triton，都在这个算子的函数体里，编译器看不到；开编译时 vLLM 默认还在这个算子处把图切开（`splitting_ops`） |
| 用 `torch.library.triton_op` 登记 Triton kernel | `vllm/kernels/triton/activation.py`：`@triton_op("vllm::gelu_and_mul_sparse_triton", mutates_args=())`，函数体里用 `wrap_triton(_gelu_and_mul_sparse_kernel)[grid](…)` 启动 kernel | 一个算子节点，而且实现对编译器可见：PyTorch v2.14.0 的文档写明，`custom_op` 登记的算子 `torch.compile` 不会追踪进去，`triton_op` 让实现对它可见 |

Table: Python 函数进编译图的三种做法（vLLM v0.35.0）

**说明**：

- `direct_register_custom_op` 是 vLLM 自己的登记函数（`vllm/utils/torch_utils.py`）：从 Python 函数的类型注解推出 schema，把函数挂到当前平台的 DispatchKey 上，再登记 Fake 实现。`vllm/` 下有 91 个文件、212 处直接调用它；
- 第一种和 ① 交的东西一样（schema、挂到设备上、Fake 实现），区别只在 kernel 不是自己写的。所以调外部库这条路线要交的「薄封装」，在开编译的引擎里通常就包含这一步；
- `SwigluStepAndMul` 那个直接调用的 Triton kernel 没有登记成算子。开编译时 `custom_ops` 默认是 `none`，这个层走 `forward_native` 的原语，交给 Inductor 生成 kernel，手写的 Triton kernel 不进图。

## 六、一段计算怎么选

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

### 2. 判断图：一段计算怎么选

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
    H["<b>直接手写</b><br/>• 用什么写见第四章"]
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
- **大算子先问库**：第二章第 5 节的表里，矩阵乘、attention、MoE 专家计算都有库。这些 kernel 贴着每一代硬件的专用指令，库的维护者随硬件更新，自己追不划算。库没有覆盖的格式或硬件才手写；
- **不透明的调用旁边有能并进来的小算子时补一个融合 kernel**：`FUSED_OPS` 里的 4 个手写融合算子和 FlashInfer 的 `add_rmsnorm_fp4quant` 都是这样进来的。开编译时由融合 pass 把它换进图，不开编译时模型代码直接调它（[「融合交给编译器，还是写进模型代码」](/stateless-operators-rmsnorm-activation-and-rope.html#4-融合交给编译器还是写进模型代码)）。

### 3. 边界：把整个模型导出给图编译器是另一类做法

前面的路线和融合办法都是**算子级**的：模型始终是 PyTorch 进程里的一个 `nn.Module`，一段一段地选实现，哪一段没有专用 kernel 就退回原语。另一类做法是**整图级**的：把整个模型导出成一张静态图（常见的是 [ONNX](# "tip: Open Neural Network Exchange，一种与框架无关的模型文件格式：一张由标准算子组成的静态计算图加权重。")），交给另一个运行时（TensorRT、ONNX Runtime、TVM 等）去融合、选 kernel、排内存，推理时不再经过 PyTorch。两者的区别：

| 对比项 | 算子级（本文） | 整图级（导出给图编译器） |
|---|---|---|
| 模型在哪里执行 | PyTorch 进程里，逐个算子或逐段编译后的 kernel | 另一个运行时里，执行它自己编译出的整张图 |
| 谁选实现、谁做融合 | 引擎和 `torch.compile`，按算子逐段定 | 图编译器，对整张图一次定完 |
| 缺一个算子时 | 这一段退回原语，别的段不受影响 | 要给那个运行时补一个算子或插件，否则这张图导不出或跑不了 |
| 一个新算子交什么 | 本文和[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)讲的那些 | 导出规则，加上目标运行时里的实现 |

Table: 算子级实现路线与整图级导出的区别

vLLM 不走整图级：v0.35.0 的 `vllm/` 下没有对 TensorRT、ONNX Runtime 的调用，`torch.compile` 改写的也只是 PyTorch 自己的图，分页的 KV cache、每步变化的 batch、采样都留在 Python 一侧。本系列后面各篇讲的也都是算子级的实现。

## 七、本文小结

1. **两个问题分开答**：kernel 从哪来，有三条路线（原语组合、直接手写、调外部库）；怎样和前后的算子融合，有三种办法（编译器自动融合、图上按模式替换、在模型代码里直接调融合算子）。「加残差 + RMSNorm + 静态 FP8 量化」在 CPU eager 追踪中有 16 次 ATen 调用，逐步物化的读写账为每元素 87 字节；若合进一个 kernel，只计主体输入输出就是 7 字节。
2. **IR 算子延迟展开**：vLLM 把 `fused_add_rms_norm` 注册在 `CompositeExplicitAutograd` 键上，AOTAutograd 不拆它。融合 pass 先按整节点匹配，剩下的才由 `VllmIRLoweringPass` 展开，所以参考实现用原语写，也不妨碍按模式替换。
3. **三条路线不互斥**，同一张图里各段可以走不同的路线。它们都是算子级的做法；把整个模型导出给 TensorRT、ONNX Runtime 这类图编译器是另一类，vLLM 不走。
4. **直接手写交的是 kernel、Python 入口、对拍测试，每块硬件、每种组合各一份**；它对编译器不透明。
5. **调外部库交的是封装、版本钉和能力声明**：vLLM v0.35.0 的矩阵乘、attention、MoE 专家计算大多来自 cuBLAS、FlashInfer、FlashAttention、DeepGEMM、AITER、oneDNN、zentorch。换来的是不用自己随硬件换代写 kernel，锁定的是库的布局约定、版本和功能边界；库里的 kernel 对编译器同样不透明。
6. **写 kernel 要做的是同一批决定**：一行交给谁、行内元素怎么分、一次读写多宽、部分和怎么合并、系数怎么交回、怎么编译启动。CUDA C++ 和 CuTe DSL 由人写线程级的分工，Triton、TileLang 按块写，Helion 只写 PyTorch 操作和切块，由它生成 Triton。
7. **技术栈按场景押注、控制数量**：NVIDIA 的核心路径用 CUTLASS / CuTe 系，大量融合算子交给编译器或 Triton 系，AMD 上是 HIP、Triton 加 FlyDSL，CPU 上是向量类型加 OpenMP，其他硬件用厂商语言；JIT 类技术栈要在捕获 CUDA Graph 前预热。
8. **Python 入口有三种**：注册成 PyTorch 算子（`torch.ops._C.rms_norm`）、直接调 Python 函数（Triton kernel）、import 外部库的包（`flashinfer`）。只有 kernel 是 C++ / CUDA 写的，或者要让它带着 schema 出现在 `torch.compile` 的图里时，才需要注册成 PyTorch 算子。
9. **小算子开编译时默认交给编译器**：归一化、激活、量化的耗时由搬多少字节决定，能不能和前后融合比单个 kernel 快不快重要，所以 vLLM 开编译时默认用原语写的参考实现，不开编译时才默认用手写 kernel。这笔账在[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#五什么时候选哪种实现)里算。
10. **选了手写之后的运行时约束**在[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)：融合 pass 怎样把手写 kernel 换进图、不透明算子的四项代价、CUDA Graph 的切口怎样限制融合。

**落地顺序**：

1. 先用 PyTorch 原语写出参考实现，它是语义、对拍基准，也是任何平台上的兜底。不在热路径上的计算到这一步为止；
2. 分清这一段的耗时由什么决定：归一化、激活、量化由搬多少字节决定，矩阵乘、attention 由运算量决定；
3. 搬字节的小算子，开编译时先看 Inductor 从原语生成的结果够不够，够就不再写；
4. 不够、不开编译，或者是算运算量的大算子：查现成的库有没有覆盖这种算子、数据格式和硬件，有就写封装、钉版本、写能力声明，没有再按第四章选一种技术栈手写；
5. 手写或库里的 kernel 前后有能并进来的小算子、省下的读写又值得时，补一个融合 kernel，用融合 pass 换进图，或在模型代码里直接调。

## 八、自测

1. kernel 的三个来源是什么？和前后的算子融合有哪三种办法？其中哪一种不开编译也能用？

   <details markdown="1"><summary>答案</summary>
   三个来源：后端已有的原语、自己手写、外部库。三种融合办法：编译器自动融合原语；pass 在图上按模式把一段子图换成写好的融合 kernel（手写的如 `_C.fused_add_rms_norm_static_fp8_quant`，库里的如 FlashInfer 的 `add_rmsnorm_fp4quant`）；在模型代码里直接调融合算子。前两种都要开编译，只有第三种不开编译也能用。
   </details>

2. 本文场景（T = 64）下，CPU eager 追踪到多少次 ATen 调用？逐步物化、融成一个 kernel、拆成两个手写 kernel，三种口径各估算读写多少数据？

   <details markdown="1"><summary>答案</summary>
   元素数 64 × 4096 = 262,144。逐步物化：CPU 追踪到 16 次 ATen 调用，每元素 87 字节，共 21.75 MiB。若融成一个 kernel：主体输入输出每元素 7 字节，共 1.75 MiB。拆成两个手写 kernel：每元素 11 字节，共 2.75 MiB。这些是读写量估算。
   </details>

3. 一行 `x` = [0, 1, 2, 3]、`residual` = [1, 1, 1, 1]、`weight` = [1, 0.5, 1.7, 1]，静态 scale 为 0.004。按参考实现做「加残差 + RMSNorm + FP8 量化」，FP8 输出是什么？哪个数被截断了？

   <details markdown="1"><summary>答案</summary>
   和是 [1, 2, 3, 4]，平方的均值 7.5，系数 0.36515，乘 weight 后为 [0.36523, 0.36523, 1.85938, 1.46094]。乘 250 得 [91.3, 91.3, 464.8, 365.2]；第三个超过 448，截成 448。转 FP8（64 到 128 间隔 8，256 到 448 间隔 32）得 [88, 88, 448, 352]。
   </details>

4. 调外部库这条路线，自己要交哪三样东西？vLLM v0.35.0 把 FlashInfer 的 `add_rmsnorm_fp4quant` 接进来时，要满足哪几个条件它才会被换进图？

   <details markdown="1"><summary>答案</summary>
   三样：一层薄封装（把张量整理成库要的类型和形状，注册成 PyTorch 算子并带 Fake 实现）、版本钉（`requirements/cuda.txt` 的 `flashinfer-python==0.7.6.post1`）、能力声明。条件有四个：平台是 CUDA；PyTorch 有 `float4_e2m1fn_x2` 这个数据类型；`has_flashinfer()` 为真；GPU 是 Blackwell（`has_device_capability(100)`）。前三个决定这个算子注册不注册，第四个决定 `RMSNormQuantFusionPass` 注册不注册对应的模式。此外 `fuse_norm_quant` 要为真，图里要真有「`fused_add_rms_norm` 后接 NVFP4 量化」这一段。
   </details>

5. vLLM v0.35.0 的 `vllm/kernels/helion/` 下有一个 `rms_norm_dynamic_per_token_quant`，它会在默认部署里被调用吗？它为每个 GPU 型号准备了什么？

   <details markdown="1"><summary>答案</summary>
   不会。Helion 是 `setup.py` 里的可选依赖 `helion==1.4.0`，v0.35.0 里这些 kernel 只在 `tests/kernels/helion/` 里调用，没有接进模型路径。它为 H100、B200 各准备了一份预调好的配置（`configs/rms_norm_dynamic_per_token_quant/nvidia_h100.json`、`nvidia_b200.json`），运行时按 `hidden_size` 和 token 数挑最近的一份，不在线调优。
   </details>

6. `SwigluStepAndMul.forward_cuda` 用的 Triton kernel `_swiglustep_and_mul_kernel` 注册成 PyTorch 算子了吗？Python 里怎样调到它？什么情况下一个 kernel 才需要注册成 PyTorch 算子？

   <details markdown="1"><summary>答案</summary>
   没有注册。`@triton.jit` 修饰过的 kernel 本身是一个 Python 对象，`swiglustep_and_mul_triton` 里用 `_swiglustep_and_mul_kernel[grid](…)` 直接启动它。需要注册的情况有两种：kernel 是 C++ / CUDA 写的，Python 调不到；或者要让它带着 schema 作为一个节点出现在 `torch.compile` 的图里。
   </details>

7. CUDA 平台上开编译时，编译器在图里看到的 attention 是什么？它看得出后端是 FlashAttention 还是 FlashInfer 吗？

   <details markdown="1"><summary>答案</summary>
   看到的是一个不透明的自定义算子节点 `torch.ops.vllm.unified_attention_with_output`：`vllm/model_executor/layers/attention/attention.py` 用 `direct_register_custom_op` 把整个 attention 的前向登记成它，声明它改写 `output` 和 `output_block_scale`。看不出后端：调哪个库都在这个算子的函数体里。
   </details>

8. `fused_add_rms_norm` 的参考实现是用原语写的，为什么 AOTAutograd 之后它在图里还是一个节点？如果融合 pass 排在 `VllmIRLoweringPass` 之后，会怎样？

   <details markdown="1"><summary>答案</summary>
   模型里调的是注册过的 PyTorch 算子 `torch.ops.vllm_ir.fused_add_rms_norm`，它挂在 `CompositeExplicitAutograd` 键上，AOTAutograd 只拆 `CompositeImplicitAutograd` 键上的算子。如果先 lowering，节点已经变成一串原语或一次 `_C` 调用，融合 pass 按 `fused_add_rms_norm` 写的模式就匹配不上了。
   </details>

9. `hidden_size` 是 5120。用第四章第 4 节的 Triton 写法，`BLOCK` 取多少，多出来的位置怎么处理？用第 7 节的 CuTe DSL 写法，一个 block 有多少线程，每个线程拿多少个元素？

   <details markdown="1"><summary>答案</summary>
   `BLOCK` 要是 2 的幂，取 8192；下标 5120 到 8191 被 `mask` 屏蔽，读出来填 0，对平方和没有贡献，也不会写出去。CuTe DSL 版里 `threads` 是 128，`vec` 是 4，`vectors` = 5120 ÷ (128 × 4) = 10，每个线程拿 10 段、每段 4 个，共 40 个元素。
   </details>

[^q0]: kernel 从哪来有三条路线：原语组合、直接手写、调外部库。先用原语写参考实现，它总是要有的。矩阵乘、attention、MoE 专家计算这类贴着硬件代际的算子，库里有就调库，没有才手写。归一化、激活、量化这类带宽受限的小算子，开编译时就用原语，交给编译器和前后的算子融合，因为融合比单点快重要；编译器生成的不够快，或者不开编译而这一段在热路径上，才用库或手写的 kernel。手写或库里的 kernel 打断了前后的融合时，再补一个融合 kernel，用融合 pass 按模式换进图，或在模型代码里直接调。详见[第二章](#二三条实现路线)、[第三章](#三和前后的算子融合)和[第六章](#六一段计算怎么选)。

[^q1]: 不管用什么写，要做的是同一批决定：一行交给谁、行内元素怎么分给线程、一次读写多宽、部分和怎么合并、系数怎么交回、怎么编译启动。CUDA C++ 和 CuTe DSL 由人写到线程一级，Triton 和 TileLang 按块写、线程分工交给编译器，Helion 只写 PyTorch 操作和切块方式。押注哪几种，按场景分层押注，并控制数量。极限性能的核心路径（GEMM、attention 主路径）先看库里有没有，要自己写时用 CUTLASS / CuTe 或其 Python DSL，换来新硬件特性的第一时间支持，锁定在单一厂商、单一架构和少数专家；数量多、迭代快的融合算子先交给编译器（Inductor 生成 Triton），做不了的再用 Triton 一类块级语言手写，换来开发效率与一定的可移植性，代价是极限性能、对编译器版本的依赖和按 GPU 型号的调优配置；AMD GPU 上是经 HIP 编译的 CUDA C++、Triton，核心路径用 FlyDSL 或 AITER 库；CPU 上是向量类型加 OpenMP；其他硬件用各自厂商的 kernel 语言。TileLang、Helion 这类新语言先在少数算子上试。每多一种技术栈，就多一套构建或 JIT 预热、测试、调优配置和人才成本。vLLM v0.35.0 自己在 GPU 上用到了 CUDA C++、CUTLASS、CuTe DSL、FlyDSL、Triton、TileLang、Helion 七种。详见[第四章](#四手写的技术栈)。

[^q2]: 三种入口。C++ / CUDA 写的 kernel 注册成 PyTorch 算子，Python 里是 `torch.ops.<命名空间>.<名字>`，例如 `torch.ops._C.rms_norm`；Triton 这类 Python DSL 写的 kernel 本身是 Python 对象，`kernel[grid](…)` 直接调，例如 `SwigluStepAndMul.forward_cuda` 用的 `_swiglustep_and_mul_kernel`；外部库有自己的 Python 包，import 后调它的函数，例如 `flashinfer` 的 attention wrapper。需要注册成 PyTorch 算子的情况只有两种：kernel 是 C++ / CUDA 写的；或者要让它带着 schema 作为一个节点出现在 `torch.compile` 的图里，后一种情况下 Python 函数也要登记，vLLM 用 `direct_register_custom_op` 或 `torch.library.triton_op`。详见[第五章](#五手写的-kernel-怎样让-python-调到)。
