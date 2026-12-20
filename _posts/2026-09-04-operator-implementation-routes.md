---
layout: post
series: operator-development
title: "算子开发（02）：算子的实现路线"
subtitle: "Operator Implementation Routes: Composition, Compiler Generation, Pattern Replacement, Hand-Written Kernels and External Libraries"
tags: [Operator, Kernel, vLLM, PyTorch, Inductor, Triton, CUTLASS, AI-Infra]
catalog: true
updated: 2026-12-19
---

> **更新 @2026-12-19**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。

[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)把 RMSNorm 手写了一遍：定契约，写 CUDA kernel，注册成 PyTorch 算子 `torch.ops._C.rms_norm`，用 `CustomOp` 接进 vLLM，测试，打包。手写只是同一份契约的一种做法。同一块 H100 上，vLLM v0.35.0 开编译时默认跑的并不是这个手写 kernel，而是参考实现经 [Inductor](# "tip: torch.compile 的默认后端编译器：拿到 PyTorch 原语组成的计算图，把能合并的操作合成少数几个 kernel，在 GPU 上生成 Triton 代码。") 生成的 [Triton](# "tip: OpenAI 开源的 GPU kernel 语言，用 Python 写，以一块数据（tile）为单位编程，首次调用时编译成 GPU 机器码。") [kernel](# "tip: 在 GPU 上由成千上万个线程并行执行的一个函数。CPU 每调用一次叫一次启动（launch），第二章开头的背景提示有 GPU 怎样执行它。")；不开编译时才默认跑手写的 CUDA kernel。「开编译」是 vLLM 的默认（优化档位 `-O2`）：引擎启动时用 `torch.compile` 把模型编译一遍，之后每一步跑编译出来的 kernel；「不开编译」要部署者加 `--enforce-eager` 或 `-O0`，模型按 PyTorch 的 eager 方式逐个算子执行。两种方式下各个开关的默认值，第二章开头有一张总表。

这一篇把同一份契约的五种做法各走一遍：用 PyTorch 原语拼、让编译器生成、在图上按模式替换、直接手写、调外部库。[《算子开发》](/operator-development-from-kernel-to-engine.html)后面各篇讲低比特线性层、attention 后端、MoE 层「现有几种实现」时，用的就是这五个名字。

例子换成 Llama 解码层里带残差的那次归一化，并假设模型是 FP8 静态量化的（激活用一个 per-tensor 的 scale；FP8 和 scale 是什么，第二章开头讲）：

```python title="vllm/model_executor/models/llama.py：LlamaDecoderLayer.forward 里带残差的归一化（v0.35.0，节选）"
hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
hidden_states = self.mlp(hidden_states)
```

第一行做两件事：`residual = hidden_states + residual`，再对和做 RMSNorm。第二行的 `mlp` 第一步是 `gate_up_proj` 这个 FP8 线性层，它要先把输入量化成 FP8 才能做矩阵乘。所以从 bf16 的 `hidden_states` 到 FP8 的矩阵乘输入，中间是三步逐元素或按行的计算：**加残差、RMSNorm、量化**。全文都用这三步做例子。本文的核心问题是：

> **同一份契约有哪几种做法，各在什么时候选？[^q0] 同一个 RMSNorm，vLLM 开编译时默认用参考实现，不开时默认用手写 kernel，为什么？[^q1] 非手写不可时，一个算子团队应该押注哪几种 kernel 技术栈？[^q2]**

> **手写 kernel 比编译器生成的快，只在它单独跑的时候成立。一个不透明的手写 kernel 会挡住编译器的跨算子融合，所以「快不快」要放到整张图上算。**

这句话里的两个词：

- **融合**：把相邻的几步计算放进同一个 kernel，中间结果留在 GPU 芯片上的寄存器里，不写回显存再读出来。少写少读的这部分字节，就是融合省下的时间；
- **不透明**：编译器只知道一个手写 kernel 的输入输出形状，看不到它里面算什么，所以没法把它和前后的计算合进一个 kernel，只能原样调用它。编译器是从算子的 Fake 实现知道形状的，见[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#5-fake-实现编译时只推形状)。

## 一、总览

本文按**开发时的一个决定**来组织：同一份契约，用哪种办法实现。第二章把「加残差、RMSNorm、量化」这三步按五条路线各实现一遍，并划清它们和「把整个模型导出给图编译器」的边界；第三章把这些做法放进 vLLM 的两种运行方式里算账，得出默认值为什么这样定，以及融合该交给编译器还是写进模型代码；第四章回到手写这条路线，看 GPU 和 CPU 上可选的技术栈。选定路线之后，运行时还有三件事要知道：[融合 pass](# "tip: pass 是编译时对整张计算图做一遍改写的函数；融合 pass 在图里找出一段固定组合，换成一个手写的融合 kernel。第二章第 3 节讲。") 怎样工作、不透明算子在编译器一侧的代价、与 [CUDA Graph](# "tip: CUDA 的一种执行方式：先把一串 kernel 启动连同它们读写的显存地址录下来，之后整串一次重放，省掉 CPU 逐个启动的开销。vLLM 开编译时默认用它，第三章第 1 节有背景提示。") 的配合，它们在[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：五条实现路线、默认值的取舍与手写的技术栈
flowchart TB
    C2["<b>五条实现路线（第二章）</b><br/>• 原语组合<br/>• 编译器生成<br/>• 图上按模式替换<br/>• 直接手写<br/>• 调外部库"]
    C3["<b>开编译时默认走参考实现（第三章）</b><br/>• 不开编译：手写 kernel 单点快<br/>• 开编译：参考实现能被融合<br/>• 例外：块量化模型<br/>• 融合交给编译器，还是写进模型代码"]
    C4["<b>手写的技术栈（第四章）</b><br/>• GPU 上七种：CUDA C++ 到 Helion<br/>• CPU 上：intrinsics、OpenMP、oneDNN<br/>• 押注几种"]
    C2 -- "五种做法放进两种运行方式里算账" --> C3
    C3 -- "非手写不可时用什么写" --> C4
    classDef route fill:#fff3e0,stroke:#b45309
    classDef why fill:#e3f2fd,stroke:#1565c0
    classDef cons fill:#e8f5e9,stroke:#2e7d32
    class C2 route
    class C3 why
    class C4 cons
```

**说明**：

- **五条实现路线**：同一段计算的五种做法：原语组合、编译器生成、图上按模式替换、直接手写、调外部库，以及一段计算该走哪条的判断（[第二章](#二五条实现路线)）。
- **开编译时默认走参考实现**：把这些做法放到 vLLM 的两种运行方式里比 kernel 数和显存读写量，得出默认值；再看 vLLM 正在把融合从编译器 pass 挪进模型代码的取舍（[第三章](#三开编译时默认走参考实现的原因)）。
- **手写的技术栈**：非手写不可时用什么写，GPU 上七种技术栈和 CPU 上的写法各自换来什么、锁定什么（[第四章](#四手写的技术栈)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 五条实现路线 | 三步各由什么机制选实现、场景、FP8 与一行的手算<br/>原语组合：CPU eager 下 16 次 ATen 调用<br/>编译器生成：按行规约与融合<br/>图上按模式替换：`FUSED_OPS` 表<br/>直接手写：一行两遍循环<br/>`rms_norm` kernel 怎样把一行分给线程<br/>调外部库：薄封装、版本钉、能力声明<br/>五条路线的对比与选择<br/>边界：整模型导出给图编译器 |
| 三 | 开编译时默认走参考实现的原因 | 不开编译：手写 kernel 单点快<br/>开编译：参考实现能被融合，带宽受限<br/>例外：块量化模型打开 CustomOp 再用融合 pass 补回来<br/>融合交给编译器，还是写进模型代码<br/>练习 |
| 四 | 手写的技术栈 | vLLM v0.35.0 里 GPU 上用到的七种，从源码到机器码<br/>CPU 上的手写<br/>各自换来什么、锁定什么<br/>押注几种 |
| 五 | 本文小结 |  |
| 六 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、五条实现路线

[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)走完的是手写这一条：一个 CUDA kernel，注册成 PyTorch 算子，再由 `CustomOp` 按平台接进模型层。同一份契约还有四种做法。本章用「加残差、RMSNorm、量化成 FP8」三步把五种各走一遍，三步的语义由两段只用 PyTorch 原语写的参考实现给出（第 1 节贴出），别的做法都要和它们对得上。

各节都要用到一个事实：这三步在 vLLM v0.35.0 里各由什么机制选实现。

| 步骤 | 模型里调用的 | 选实现的机制 | 候选实现 | 部署者怎样改 |
|---|---|---|---|---|
| 加残差 + RMSNorm | `RMSNorm` 层；它是一个 `CustomOp`，但除批不变模式外，`forward_cuda` 和 `forward_native` 最后都调 `ir.ops.fused_add_rms_norm` | vLLM IR 的优先级表：一个有序的实现名单，从前往后取第一个能用的 | `native`：参考实现，一串原语<br/>`vllm_c`：手写的 `_C.fused_add_rms_norm`<br/>`aiter`、`oink`：外部库（第 6 节） | `--ir-op-priority` 按算子名给名单；这个参数已弃用，v0.35.0 里仍生效，会打一条警告 |
| 量化成 FP8 | `QuantFP8` 层，`CustomOp` 名为 `quant_fp8` | `CustomOp` 构造时按 `custom_ops` 选一个方法，之后每次调用不再选 | `forward_native`：原语<br/>`forward_cuda`：手写的 `_C.static_scaled_fp8_quant` | `--compilation-config` 里的 `custom_ops`：`all` 或 `none` 打底，再写 `+quant_fp8`、`-quant_fp8` 单独打开或关掉 |

Table: 加残差、RMSNorm、量化三步各由哪套机制选实现（H100，vLLM v0.35.0）

**说明**：

- `_C.xxx` 都是手写 kernel：`_C` 是 vLLM 构建时编译好的 C++/CUDA 扩展模块，里面的 kernel 都注册成了 PyTorch 算子，Python 里写作 `torch.ops._C.xxx`（[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#三先做成一个-pytorch-算子torchops_crms_norm)）；
- `CustomOp` 是 vLLM 放在模型层和 PyTorch 算子之间的一层：一个层的类按平台分 `forward_cuda`、`forward_native` 等方法，构造时选一个存起来（[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#四接进-vllmcustomop)）；
- vLLM IR（`vllm/ir/`）是 `CustomOp` 下面的又一层：一个算子有一份原语写的参考实现，各家实现登记在它名下，由优先级表选。上游已经把它标为弃用，文档写明不要再往里加新算子；v0.35.0 里加残差和 RMSNorm 这两步仍然经过它。本文只用到「优先级表里排第一的是谁」这一个事实，它的想法见[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#4-forward_native-里的-iropsrms_normvllm-ir-的思想)的「`forward_native` 里的 `ir.ops.rms_norm`：vLLM IR 的思想」一节。

两套开关的默认值都跟着「开没开编译」变：

| 项目 | 开编译（默认，`-O2`） | 不开编译（`--enforce-eager` 或 `-O0`） |
|---|---|---|
| `torch.compile` | 编译模式 `VLLM_COMPILE`，后端 Inductor | 编译模式 `NONE`，不编译 |
| CUDA Graph | `FULL_AND_PIECEWISE`：decode 整串录下来重放 | 关 |
| `custom_ops` | `none`：`QuantFP8` 走 `forward_native` | `all`：`QuantFP8` 走 `forward_cuda` |
| 优先级表（`rms_norm`、`fused_add_rms_norm`） | `["native"]` | `["vllm_c", "native"]` |
| `fuse_norm_quant`：RMSNorm + 量化的融合 pass | 由 `enable_norm_fusion` 算出，默认配置下为假（第三章第 2 节） | 不编译，pass 不跑 |

Table: 开编译与不开编译时各开关的默认值（H100，vLLM v0.35.0）

**说明**：

- 两列的差别出自同一个考虑：开编译时有 Inductor 做融合，就把原语留给它，所以 `CustomOp` 全关、优先级表只剩 `native`；不开编译时没有人融合，就用手写 kernel。第三章把这笔账算清；
- 默认值出处：`VllmConfig.optimization_level` 默认 `O2`；`--enforce-eager` 把编译模式和 `cudagraph_mode` 都设成 `NONE`；`custom_ops` 的默认值在 `VllmConfig.__post_init__` 里按编译模式和后端定；优先级表的默认值在 `CudaPlatformBase.get_default_ir_op_priority`（第三章第 1 节有源码）。一次调用怎样依次穿过 `CustomOp`、IR 和 PyTorch Dispatcher，见[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#5-一次调用怎样穿过三层customopir-算子pytorch-dispatcher)。

同一段语义有五种落到 kernel 上的办法。先把场景和三步各算什么讲清楚。

**场景**：Llama 3 8B（`hidden_size` 4096，32 层，`rms_norm_eps` 1e-5）的 FP8 静态量化版本，跑在一块 H100 上。decode（推理引擎每一步给每个请求生成 1 个 token 的阶段）一步有 64 个请求，每个请求 1 个 token 进模型，所以 `hidden_states` 和 `residual` 都是 `[64, 4096]` 的 bf16，各占 64 × 4096 × 2 B = 512 KiB；prefill（一次处理整段提示词的阶段）一个 8192 token 的 batch 时是 `[8192, 4096]`，各占 64 MiB。下文用 T 表示这一步的 token 数。

**FP8 和静态 scale**：FP8 是 8 位浮点数。H100 的 Tensor Core（GPU 上专做矩阵乘的单元）能直接算 FP8 × FP8 的矩阵乘，读的字节是 bf16 的一半，所以 FP8 模型的线性层要求输入也是 FP8。vLLM 用的 `float8_e4m3fn` 格式有 1 位符号、4 位指数、3 位尾数，最大只能表示 448，而且数越大越稀：64 到 128 之间每隔 8 才有一个可表示数，256 到 448 之间每隔 32 一个。所以 bf16 的激活不能直接转，要先除以一个 scale，把数值压到 ±448 以内再转；矩阵乘之后再乘回 scale。「静态 per-tensor」指整个激活张量共用一个 scale，而且这个 scale 是离线用样本数据标定好、存在权重文件里的常数，运行时不用再算（第 1 节有三种量化粒度的对比图）。

**手算一行**：一行只有 4 个数：`x` = [0, 1, 2, 3]，`residual` = [1, 1, 1, 1]，`weight` = [1, 0.5, 1.7, 1]（bf16 存不下 1.7，存成 1.703125），scale 取 0.004。加完残差正好是[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#2-四个数手算一遍)手算过的那一行 [1, 2, 3, 4]，`weight` 也相同，归一化的中间结果可以直接对照。下图每一步的数值都在 PyTorch 2.2.2（CPU）上按参考实现算过：

![加残差、RMSNorm、静态 FP8 量化在一行 4 个数上的逐步结果](/img/in-post/operator-implementation-routes-toy-three-steps.svg)

**说明**：

- 加残差得到的和 [1, 2, 3, 4] 有两个去处：交给 RMSNorm，同时作为新的 `residual` 传给下一层。所以这一段有两个输出；
- RMSNorm 里唯一要看整行的是求平方的均值 7.5，其余都是逐个元素算。这种把一行的许多数合成一个数的操作叫**规约**（reduction），求和、求最大值、求均值都是。RMSNorm 的公式见[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#1-公式与一行的循环)；
- 第三个数 1.85938 乘 250 是 464.8，超过 448，被截成 448：标定 scale 时见过的最大值是 448 × 0.004 = 1.792，这一行比它大。转成 FP8 后，矩阵乘看到的这一行相当于 [0.352, 0.352, 1.792, 1.408]（每个数乘回 0.004）；
- 三步里只有第二步要看整行，第一步和第三步都只看自己那个元素。所以**三步可以合进一个「一行交给一组线程」的 kernel**，五条路线的差别在于由谁、在什么时候把它们合起来。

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

### 1. 原语组合：参考实现本身就能跑

第一条路线是只用 PyTorch 原语写，不写任何 kernel。三步的参考实现就是这么写的，前两步在 `vllm/ir/ops/layernorm.py`：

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
- 这条路线省的是自己写 kernel，不是目标后端对原语的支持。设备和 PyTorch 后端必须支持这组操作及所用的数据类型，例如这里最后还要能转成 FP8。对支持的后端，同一份参考实现既是优先级表里的 `native`，也是其他实现的对拍基准（[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#五测试和参考实现比对)）。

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

- 图里的「键」是 PyTorch Dispatcher 的 DispatchKey：每个算子在 Dispatcher 里有一行，每种设备一格，格里放这种设备上的实现，调用时按张量所在的设备取那一格（[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#3-dispatcher-与-dispatchkey按设备挂实现)）。PrivateUse1 是 PyTorch 留给外部硬件插件的那一格（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html#十新硬件怎样接进算子系统privateuse1)）。[ROCm](# "tip: AMD GPU 的软件栈，地位相当于 NVIDIA 的 CUDA。") 里的 [HIP](# "tip: ROCm 里仿 CUDA 的编程接口，CUDA 源码大多能用 hipify 工具机械地转成 HIP。")、TPU 用的 [XLA](# "tip: Accelerated Linear Algebra，谷歌的张量编译器，把整张计算图编译成 TPU 程序。") 都只在这张图里出现；
- PyTorch 主仓库自带 CUDA（含 ROCm）、XPU、MPS、CPU 这几家的 kernel，常用原语基本齐全，但不是每个原语在每种数据类型上都有：本例最后一步转成 FP8，就要求设备和 kernel 支持 FP8；
- 昇腾、TPU 这类硬件由厂商的插件接入，原语有没有、快不快取决于插件；
- 所以「参考实现哪块硬件都能跑」准确的说法是：凡是 PyTorch 后端已经支持这些原语的硬件都能跑，不用为它再写 kernel。硬件厂商怎样接入，在《算子工程》系列的《多硬件生态的形态与兼容》。

`_FP8_MIN`、`_FP8_MAX` 是 ±448，`_FP8_DTYPE` 在 NVIDIA GPU 上是 `torch.float8_e4m3fn`。`group_broadcast` 把 scale 扩展成能和 `x` 逐元素相乘的形状：静态 per-tensor 的 scale 只有一个数，不用扩展；按组量化时每组一个 scale，要先沿组内方向复制。三种粒度的 scale 形状如下：

![三种 FP8 量化粒度的 scale 形状](/img/in-post/operator-implementation-routes-quant-granularity.svg)

**说明**：

- 颜色相同的元素共用一个 scale。粒度越细，每个 scale 管的数越少，截断和舍入的误差越小，代价是 scale 要在运行时算（「动态」）、要多存；
- 本文的例子是最左边那种：一个离线标定的数，量化就是「乘它的倒数、截断、转 FP8」三个逐元素操作；
- 动态 per-token 和 per-group 要先求每行或每组的绝对值最大值，再除以 448 得到 scale，这一步本身是一次规约。第三章第 3 节的块量化模型用的是最右边那种。

下面比较各种做法时，只数 kernel 个数和读写字节，不数浮点运算次数：

> [!NOTE] 背景：为什么只数读写字节
>
> 一段计算的耗时，看它更受算力限制还是更受显存带宽限制。衡量的是**算术强度**：每读写 1 字节做几次浮点运算（FLOP/B）。GPU 自己也有一个比值：峰值算力 ÷ 显存带宽，H100 SXM 不用 Tensor Core 的 fp32 约 67 TFLOPS、HBM 约 3.35 TB/s（读写合计），约 20 FLOP/B。算术强度低于这个数，算力就闲着等数据，耗时约等于「搬的字节 ÷ 带宽」，这叫**带宽受限**（memory-bound）。
>
> 加残差、RMSNorm、量化每个元素只做 8 次左右浮点运算，要搬几个到几十个字节，算术强度在 1 FLOP/B 上下，远低于 20。所以这段计算的快慢几乎只取决于搬多少字节；kernel 启动次数在 decode 这种小输入时另算（第三章第 1 节）。第三章第 2 节有按这个模型估算的具体时间。Roofline 模型详见[《GPU 为什么这样设计——硬件结构与 Roofline》](/gpu-architecture-and-roofline.html#六roofline-模型)，融合为什么只省字节详见[《量化与融合 kernel——推理系统的其余部分》](/quantization-and-fused-kernels.html#1-融合为什么赢只有字节)。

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
- 下面三条路线都可以把这段计算放进一个 kernel。7 字节是只计主体输入输出的口径，不限定生成代码实际读几遍。

### 2. 编译器生成：Inductor 把原语融成一个 kernel

第二条路线是把同样的原语交给 `torch.compile`，开编译时 vLLM 在引擎启动阶段做这件事。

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
> 详见[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html#三前端torchdynamo-捕获)的前端、[中端](/pytorch-compilation-and-graph-optimization.html#4-词汇下降与函数化)与[后端的融合决策](/pytorch-compilation-and-graph-optimization.html#3-融合决策)；`fused_add_rms_norm` 为什么在 AOTAutograd 之后还是一个整节点，见[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#5-一次调用怎样穿过三层customopir-算子pytorch-dispatcher)。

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

- **① 融合 pass** 先跑，模式里写的是 IR 算子，所以不管优先级表选谁都认得出这一段。默认配置下它不打开（第二章开头那张表的最后一行）；
- **② lowering** 指把一个高层节点换成更低一层的实现。`VllmIRLoweringPass` 把融合 pass 没换掉的 IR 算子节点，换成优先级表选中的那个实现的函数体；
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

输出里每行末尾原本还有 `;  x_1 = None` 这类标记（FX 生成代码时标出「这个变量之后不再用」），这里去掉了。16 个节点和上一节 eager 下的 16 次调用一一对应。图里最关键的依赖是：同一行后半段要等这一行的均方，别的行不必等。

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

vLLM 的配置文档把这一点写成了默认值的依据：`CompilationConfig.custom_ops` 的说明里写着「Inductor generates (fused) Triton kernels for disabled custom ops」，决定 `fuse_norm_quant` 默认开不开的函数 `enable_norm_fusion`（第三章第 2 节）的文档写着「otherwise Inductor handles fusion」。

这条路线不用写 kernel，能不能带上前后的逐元素操作，由编译器按依赖和调度决定。代价在启动时间：vLLM 把编译结果缓存到磁盘（缓存键见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)），但第一次启动要等编译。`OptimizationLevel` 的文档把它写成一个档位选择：O0 不编译、不录 CUDA Graph，「just starting up immediately」；O1 用 Dynamo 和 Inductor 编译；默认的 O2 在 O1 之上再录完整的 CUDA Graph。CUDA Graph 是什么，见第三章第 1 节的背景提示。

### 3. 图上按模式替换：认出一段子图，换成手写的融合 kernel

第二条路线让编译器自己写融合 kernel。可对「加残差 + RMSNorm + FP8 量化」这种常见组合，vLLM 手里已经有一个写好的 CUDA kernel，一次做完三步，也编在 `_C` 里。第三条路线也开编译，但在 Inductor 生成代码之前（第 2 节那张图的 ①），先在图里**查找**这一段，**替换**成这个现成的 kernel，和编辑器里的「查找并替换」一样：

- 查找的不是一串字，而是一小段图：「一个 `fused_add_rms_norm` 节点，它的归一化输出接着进一个静态 FP8 量化节点」，这一小段叫**模式**；
- 替换成的是一个节点：调用 `_C.fused_add_rms_norm_static_fp8_quant`；
- 做这件事的是 vLLM 注册给编译器的一个 **pass**（对整张图做一遍改写的函数），这里是 `RMSNormQuantFusionPass`。它只在 `fuse_norm_quant` 为真时跑，默认配置下为假，什么时候为真见第三章第 2 节。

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
- 中间的实线箭头是 `RMSNormQuantFusionPass` 做的事：它把要找的调用和连线写成一张小 FX 图，到模型图里找结构相同的子图。只看到这两个算子名并不够：量化要确实接在归一化输出上，`epsilon` 要等于模式里写死的常量（只注册了 1e-5 和 1e-6），输入和权重的数据类型还要通过 `extra_check`。不匹配就保留原来的图，交给 lowering 和 Inductor（第 2 节那张图的 ② 和最后一站）；
- 右侧的虚线箭头：换进来的是哪个算子，是构造模式时用键从 `FUSED_OPS` 表里查出来的，下面的代码就是这张表。

上一节是编译器**生成** kernel，这里是 vLLM 选用一个**已有**的 kernel。匹配时看到的 FX 节点（`getitem`、`auto_functionalized`）和模式的源码在[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#2-一个-pass-的内部模式替换与额外检查)。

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
- 一共 8 项，值都是 vLLM 自己写的 CUDA kernel。换进图的 kernel 也可以来自外部库：同一个 pass 在 [Blackwell](# "tip: NVIDIA 继 Hopper（H100）之后的一代 GPU 架构，B200 属于这一代，架构号 sm100。") 上、装了 FlashInfer 时，还会注册「`fused_add_rms_norm` + [NVFP4](# "tip: NVIDIA 的 4 位浮点量化格式：每 16 个元素一组，共用一个 FP8 的 scale，Blackwell 的 Tensor Core 能直接算。") 量化」的模式，换成 FlashInfer 库里的 `add_rmsnorm_fp4quant`，它不在这张表里（第 6 节）；
- 归一化换成 LayerNorm，或者量化方式不在这些模式里，这条路线就不生效。每多一种组合，就要多一个融合 kernel、多注册一个模式。

### 4. 直接手写：在 kernel 里把三步做完

第四条路线是直接写 kernel，也就是[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)走的那条。被第三条路线换进图里的，就是 `csrc/layernorm_quant_kernels.cu` 里的这个 CUDA kernel：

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

### 5. `vllm_c` 的 `rms_norm` kernel 怎样把一行分给线程

第 4 节的融合 kernel 把三步做在一起。只做归一化的 `rms_norm` kernel（`csrc/layernorm_kernels.cu`，优先级表里的 `vllm_c` 最后调用的就是它）步骤更少，适合看清一行数据怎样分给线程。输入取 4 个请求的一步 decode：`x` 是 `[4, 4096]` 的 bf16，共 32 KiB。

![vllm_c 的 rms_norm kernel 怎样把 [4, 4096] 分给线程](/img/in-post/anatomy-of-an-operator-kernel-threads.svg)

**说明**：

- 上半部分是 grid：`rms_norm` 的 C++ 函数让 grid 取 token 数，一行交给一个 block，4 行就是 4 个 block。四个 block 互不通信，各算各的一行：RMSNorm 的规约只在一行之内，行与行之间没有依赖；
- 下半部分展开 block 0。一个线程一次读 16 字节，也就是 8 个 bf16，所以一行 4096 个数要 4096 / 8 = 512 个线程（token 数少于 256 时一个 block 最多 1024 个线程，大于等于 256 时最多 256 个；批不变模式下固定最多 1024 个）；
- ①② 一行之内要把 4096 个平方加起来，分两步：先每个线程把自己的 8 个数加成一个部分和，再由 `cub::BlockReduce`（NVIDIA CUB 库提供的 block 内规约）把 512 个部分和加成一个。这一步要线程之间交换数据，所以必须在同一个 block 里；
- ③④ 缩放系数只算一次，由线程 0 写进共享内存，其他线程等它写完（`__syncthreads()`）再读，然后各自把自己那 8 个数乘完写回。整个 kernel 读两遍 `x`（求平方和一遍，乘系数一遍）、读一遍 `weight`、写一遍输出；
- 图里两个黄色方框是整个 block 只有一份的值，存放的位置不同。`s_variance` 是 kernel 里声明的共享内存变量（`__shared__ float s_variance`），线程 0 写、其余线程读；它存的是缩放系数（平方均值加 epsilon 后开方的倒数），名字沿用源码。Σx² 是 `BlockReduce` 的返回值，是每个线程的局部变量，源码只在线程 0 里用它，它不是 kernel 声明的共享内存变量；`BlockReduce` 做规约的中间过程用了另一块共享内存当临时存储（源码里的 `reduceStore`），图里没有画。

### 6. 调外部库：用别人写好的 kernel，自己只写一层封装

第五条路线是不写 kernel，调厂商或社区库里现成的。vLLM v0.35.0 里的矩阵乘、attention、MoE 的专家计算，大部分是这样来的：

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

1. **ROCm 上的加残差和 RMSNorm**：AITER 有现成的 kernel，vLLM 把它登记成优先级表里的 `aiter`。部署者设了 `VLLM_ROCM_USE_AITER=1`、又录 CUDA Graph 时，ROCm 平台把 `aiter` 排到名单最前；
2. **Blackwell 上的三步合一**：模型用 NVFP4 量化时，FlashInfer 库里有一个函数 `add_rmsnorm_fp4quant`，一次调用做完加残差、RMSNorm 和 NVFP4 量化。vLLM 把它包成一个 PyTorch 算子，再由第 3 节的 `RMSNormQuantFusionPass` 换进图。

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

1. **一层薄封装**。[库函数的调用](#lib-call)只有一句，其余都在把 vLLM 的张量整理成库要的样子：输出缓冲区 `view` 成库认的 FP4、FP8 类型，scale 改成一维。然后[注册成 PyTorch 算子](#lib-wrap)，声明它会改写哪三个参数（`mutates_args`），配一个 Fake 实现。有了这两样，编译器才能把它当一个节点放进图里，这和手写 kernel 注册时要交的东西一样（[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html#5-fake-实现编译时只推形状)）；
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
- **功能边界由库定**：vLLM v0.35.0 从 FlashInfer 接进来的归一化量化只有「加残差 + RMSNorm + NVFP4」这一种组合；本文例子的静态 FP8 版走的是前四条路线；
- **对编译器同样不透明**：库里的 kernel 和手写的 `_C.xxx` 一样，是图里的一个外部调用，Inductor 不会把它和前后的原语融合。库里有融合版时，融合由库的那个 kernel 完成；
- 三种引入方式（按 commit 从源码构建、pip 钉版本、运行时接入）各自怎样构建、怎样升级，见《算子工程》系列的《依赖、构建与交付》。

### 7. 五条路线的对比与选择

![五条实现路线按 kernel 由谁写、能否融合摆放](/img/in-post/operator-implementation-routes-routes-grid.svg)

**说明**：

- 列是 kernel 由谁写，行是能不能和前后的算子合进一个 kernel。卡片里的字节数是 T = 64 时的估算：原语组合按逐步物化记账，编译器生成、图上按模式替换、直接手写按主体张量单次读写记账；
- 三条箭头是路线之间的关系：同样的原语交给 `torch.compile`，原语组合就成了编译器生成；手写的或库里的融合 kernel 由融合 pass 换进图，就成了图上按模式替换；
- 「部分」一行只有图上按模式替换：它只融模式里写明的那几步，换一种量化方式、后面多一个逐元素操作，模式就匹配不上；
- 直接手写一格按 `_C.fused_add_rms_norm` 加 `_C.static_scaled_fp8_quant` 两个 kernel 记账。直接调用现成的融合 kernel 也只有 1 个 kernel，但它和前后其他算子之间，编译器同样看不进去；
- 调外部库一格没有写字节数：它取决于库里有没有覆盖这几步的 kernel。库只有归一化时和直接手写相同，库有融合版时和图上按模式替换相同。

| 路线 | 例子里的写法 | kernel 由谁写 | 能和前后的算子融合吗 | T = 64 时的 kernel 数与 估算读写量 | 主要代价 |
|---|---|---|---|---|---|
| 原语组合 | `fused_add_rms_norm` 与 `QuantFP8.forward_native` 的函数体 | 不另写，调用后端已有的原语 | 不能（eager 下逐个执行） | CPU 追踪 16 次 ATen 调用，21.75 MiB | 逐个调用、物化中间结果 |
| 编译器生成 | 同样的原语，交给 `torch.compile` | Inductor 生成 Triton | 能，范围由编译器决定 | 融成 1 个时，1.75 MiB | 编译时间；单点性能取决于编译器 |
| 图上按模式替换 | `RMSNormQuantFusionPass` 把子图换成 `_C.fused_add_rms_norm_static_fp8_quant` | 人写或库里的融合 kernel，pass 负责换进图 | 只融模式里写明的那几步 | 1 个，1.75 MiB | 每种组合一个 kernel 加一个模式 |
| 直接手写 | `_C.fused_add_rms_norm` 加 `_C.static_scaled_fp8_quant`，或一个融合 kernel | 自己写 CUDA / CUTLASS / Triton 等 | 不能，对编译器不透明 | 两个 kernel 时 2 个，2.75 MiB | 人力；每块硬件一份；挡住编译器 |
| 调外部库 | ROCm 上 AITER 的加残差与 RMSNorm；Blackwell 上 FlashInfer 的 `add_rmsnorm_fp4quant`（NVFP4） | 库的维护者，自己只写封装 | 不能，对编译器不透明；库里有融合版时用库的 | 看库里有什么 | 版本钉、布局约定跟着库；库没有的组合做不了 |

Table: 加残差、RMSNorm、量化三步的五条实现路线（主体张量单次读写模型）

**说明**：

- 字节数按主体张量每次读写只计一遍，权重和 scale 的按行摊销项略去。这是数据搬运模型，不是实测 HBM 流量。两个手写 kernel 时，归一化结果要写回 HBM 再被量化 kernel 读出，每元素 11 字节，第三章第 2 节有逐个张量的图；
- 玩具那一行走前四条路线，FP8 结果都是 [88, 88, 448, 352]：前两条按参考实现的顺序舍入，后两条用手写 kernel 的顺序，中间值差的那一位被截断吃掉了。

**五条路线不互斥**：开编译时，同一张图里 RMSNorm 可以由 Inductor 生成，没量化的矩阵乘由 cuBLAS 做，attention 调 FlashAttention 或 FlashInfer，三者共存。要定的是每一段计算走哪条：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一段计算走哪条实现路线
flowchart TB
    S["<b>一段要实现的计算</b><br/>• 先用原语写出参考实现<br/>• 它是语义、对拍基准和兜底"]
    Q0{"这一段在每步都跑的热路径上吗"}
    E["<b>原语组合</b><br/>• 参考实现直接跑<br/>• 新硬件先跑通时也用它"]
    Q1{"它的耗时由什么决定"}
    Q2{"运行时开编译吗"}
    Q3{"Inductor 从原语生成的够快吗"}
    G["<b>编译器生成</b><br/>• 归一化、激活、量化的各种组合<br/>• 不用再写别的"]
    Q5{"现成的库覆盖这种算子、数据格式和硬件吗"}
    L["<b>调外部库</b><br/>• 矩阵乘、attention、MoE 专家计算<br/>• 交封装、版本钉、能力声明"]
    H["<b>直接手写</b><br/>• 用什么写见第四章"]
    Q4{"它前后有能并进来的小算子，而且省下的读写值得吗"}
    P["<b>补一个融合 kernel</b><br/>• 开编译：图上按模式替换<br/>• 不开编译：在模型代码里直接调（第三章第 4 节）"]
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
- **小算子开编译时先交给编译器**：即使库里有它的 kernel 也一样。AITER 和 Oink 都有 RMSNorm，但 vLLM 开编译时把 `custom_ops` 设成 `none`、优先级表设成 `["native"]`，让 Inductor 去融（第三章第 2 节）；
- **编译器不够快时换回手写或库**：H100 上分组量化的手写 CUDA kernel 比原语实现快，vLLM 对块量化模型自动换回手写（第三章第 3 节）；
- **小算子不开编译时用单个的手写或库 kernel**：默认名单是 `["vllm_c", "native"]`，有手写 kernel 就用，没有就退回原语（第三章第 1 节）；
- **大算子先问库**：上一节的表里，矩阵乘、attention、MoE 专家计算都有库。这些 kernel 贴着每一代硬件的专用指令，库的维护者随硬件更新，自己追不划算。库没有覆盖的格式或硬件才手写；
- **不透明的调用旁边有能并进来的小算子时补一个融合 kernel**：`FUSED_OPS` 里的 4 个手写融合算子和 FlashInfer 的 `add_rmsnorm_fp4quant` 都是这样进来的。开编译时由融合 pass 把它换进图，不开编译时模型代码直接调它。

### 8. 边界：把整个模型导出给图编译器不在这五条里

五条路线都是**算子级**的：模型始终是 PyTorch 进程里的一个 `nn.Module`，一段一段地选实现，哪一段没有专用 kernel 就退回原语。另一类做法是**整图级**的：把整个模型导出成一张静态图（常见的是 [ONNX](# "tip: Open Neural Network Exchange，一种与框架无关的模型文件格式：一张由标准算子组成的静态计算图加权重。")），交给另一个运行时（TensorRT、ONNX Runtime、TVM 等）去融合、选 kernel、排内存，推理时不再经过 PyTorch。两者的区别：

| 对比项 | 算子级（本文的五条） | 整图级（导出给图编译器） |
|---|---|---|
| 模型在哪里执行 | PyTorch 进程里，逐个算子或逐段编译后的 kernel | 另一个运行时里，执行它自己编译出的整张图 |
| 谁选实现、谁做融合 | 引擎和 `torch.compile`，按算子逐段定 | 图编译器，对整张图一次定完 |
| 缺一个算子时 | 这一段退回原语，别的段不受影响 | 要给那个运行时补一个算子或插件，否则这张图导不出或跑不了 |
| 一个新算子交什么 | 本文和[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)讲的那些 | 导出规则，加上目标运行时里的实现 |

Table: 算子级实现路线与整图级导出的区别

vLLM 不走整图级：v0.35.0 的 `vllm/` 下没有对 TensorRT、ONNX Runtime 的调用，`torch.compile` 改写的也只是 PyTorch 自己的图，分页的 KV cache、每步变化的 batch、采样都留在 Python 一侧。本系列后面各篇讲的也都是算子级的实现。

## 三、开编译时默认走参考实现的原因

上一章给出了五条路线，这一章把它们放进 vLLM 的两种运行方式里，回答「开编译时为什么默认用参考实现」；最后一节看融合这件事正在从编译器挪进模型代码。

### 1. 不开编译：手写 kernel 单点快

> [!NOTE] 背景：kernel 启动开销与 CUDA Graph
>
> CPU 每启动一个 kernel，要算参数、调 CUDA 的启动接口，提交一次通常要 2 到 5 µs。启动是异步的：CPU 提交完就去提交下一个，GPU 按队列执行。kernel 在 GPU 上跑得比提交还快时（decode 里常见，第 2 节估算三步融合后只要 0.55 µs），GPU 算完一个就得等 CPU 提交下一个，kernel 越多，空等越多。
>
> **CUDA Graph** 的办法是录一次、放多次：启动时用一组固定的输入缓冲区把整串 kernel 跑一遍并录下来，记下每个 kernel、它的启动参数和读写的显存地址；之后每一步把新数据拷进这组缓冲区，一次调用重放整串，CPU 一侧只剩一次调用。vLLM 开编译时默认打开（`FULL_AND_PIECEWISE`），`--enforce-eager` 和 `-O0` 时关掉。
>
> 详见[《GPU 执行：如何让每个 Token 算得更快？》](/gpu-execution-kernels-and-graphs.html#1-痛点kernel-launch-overhead)的 kernel 启动开销与 [CUDA Graph](/gpu-execution-kernels-and-graphs.html#2-cuda-graph静态执行图捕获与重放) 两节；vLLM 怎样按 batch 选捕获方式，见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#1-full_and_piecewise默认的捕获方式)。

本节的情形没有 CUDA Graph，下面的启动次数每一次都由 CPU 提交。

不开编译时，没有编译器去融合原语，`native` 只能按原语组合的方式逐个执行。以不带残差的 `rms_norm` 为例，对 `[T, 4096]` 的 bf16 输入，逐个 kernel 估算主体张量的读写量：每次读写只计一遍，略去 `[T, 1]` 的规约结果和 `[4096]` 的权重：

![不开编译时 rms_norm 的 native 与 vllm_c：kernel 启动次数与每元素读写字节](/img/in-post/operator-implementation-routes-rms-norm-eager-bytes.svg)

**说明**：

- 上面 8 行是 `native` 的函数体在 eager 下的 8 次 kernel 启动，顺序和参考实现的代码一致。它们正是第二章第 1 节那张 16 行表里 RMSNorm 的部分（第 5 到 11 行，加上开头把 `x` 转 fp32 的一次）；
- 每个 `[T,4096]` 的中间结果都要整块写出去，后面的 kernel 再读回来。例如第 1 行写出的 fp32 `x`（橙色 4 字节），第 2 行和第 6 行各读一遍（蓝色 4 字节）。`add(epsilon)`、`rsqrt` 只处理 `[T,1]`，记 0；
- 代入 T = 64：`native` 是 8 次启动、262,144 × 36 B = 9 MiB，`vllm_c` 是 1 次启动、1 MiB。手写 kernel 少 7 次启动，在这个模型下字节数是九分之一；
- 虚线是计数口径的差别：`vllm_c` 源码对 `x` 有两遍读取（求平方和一遍、乘系数一遍），把第二遍也计入就是 6 字节/元素，T = 64 时为 1.5 MiB。同一行只有 8 KiB，第二遍读可能命中缓存，所以 4 和 6 字节是两种计数，不是实测 HBM 流量，也不是严格的上下界。下文各表仍用单次读写模型。

CUDA 平台的默认优先级表于是按「开没开编译」分两种：

```python title="vllm/platforms/cuda.py：CudaPlatformBase.get_default_ir_op_priority（v0.35.0，节选）"
# Native used by default when compiling,
# use vllm_c kernels where available when no codegen
cc = vllm_config.compilation_config
# !ref prio-inductor +1
using_inductor = cc.backend == "inductor" and cc.mode != CompilationMode.NONE
default = ["native"] if using_inductor else ["vllm_c", "native"]
```

节选省略了 `VLLM_USE_OINK_OPS` 打开时在 `rms_norm` 前面加 `oink` 的分支、RoPE 和 GELU 两类算子各自的名单，以及最后把这些名单装进 `IrOpPriorityConfig` 的几行。`rms_norm` 和 `fused_add_rms_norm` 用的是同一份名单。

**说明**：

- [判断条件](#prio-inductor)只看两件事：编译后端是不是 Inductor、编译模式是不是 `NONE`。`--enforce-eager` 和 `-O0` 都会让编译模式变成 `NONE`；
- 不开编译时 `vllm_c` 排第一，`native` 的作用只剩兜底：`vllm_c` 登记时声明不接受的参数（例如带 `variance_size`）回退到它；
- 开编译时表里只有 `native`，`vllm_c` 根本不在候选里。下一节说为什么。

### 2. 开编译：参考实现能被融合

开编译时，问题变成「这一段计算在整张图里会变成几个 kernel」。把本文的三步放进四种配置，对比 kernel 数和中间结果：

![加残差、RMSNorm 与静态 FP8 量化在四种配置下的 kernel 与 buffer（主体张量单次读写模型）](/img/in-post/operator-implementation-routes-norm-quant-buffers.svg)

**说明**：

- 字节数的口径和上一节相同：主体张量每次读写只计一遍，略去权重和 scale 的摊销项。手写的融合 kernel 第二个循环会再读一遍刚写回的那一行 `residual`，一行 8 KiB，这里不计；
- ① 不开编译：两个手写 kernel 各自单点最快，但 `_C.fused_add_rms_norm` 必须把归一化结果写回 `x`（它是原地算子：结果直接写进输入张量那块显存，不另外分配输出），`_C.static_scaled_fp8_quant` 再把它读出来。每元素 11 字节；
- ② 开编译的默认配置：`custom_ops` 为 `none`，`QuantFP8` 走 `forward_native`，`RMSNorm` 走 IR 算子，`rms_norm` 和 `fused_add_rms_norm` 的优先级表都是 `["native"]`。lowering 之后三步全是原语，Inductor 生成一个 kernel，每元素 7 字节；
- ③ 假设开编译但优先级表把 `vllm_c` 排第一，又没有对应的融合 kernel：lowering 换进图的是 `_C.fused_add_rms_norm` 这个外部调用，Inductor 只能把后面的量化单独生成一个 kernel。手写 kernel 单点更快，整段反而回到 11 字节、两次启动；
- ④ 开编译、融合 pass 匹配成功：也是一个 kernel、7 字节，kernel 由人写。

第二章第 1 节的背景提示说过，这段计算带宽受限，代入本例的数核对一下：三步每个元素只做 8 次左右的浮点运算（加残差 1 次、平方 1 次、累加 1 次、乘系数 1 次、乘 weight 1 次、乘 scale 倒数 1 次、截断的上下限比较 2 次），按单次读写模型要搬 7 字节，约 1.1 FLOP/B，远小于 H100 的约 20 FLOP/B（67 TFLOPS 的 fp32 算力 ÷ 3.35 TB/s 的 HBM 读写合计带宽，NVIDIA H100 数据手册）。用 3.35 TB/s 估算两种跑法只搬数据要花多久：

| 场景 | 元素数（T × 4096） | ①③：11 B/元素 | ②④：7 B/元素 |
|---|---:|---:|---:|
| decode，64 个请求 | 262,144 | 2.75 MiB，0.86 µs | 1.75 MiB，0.55 µs |
| prefill，8192 个 token | 33,554,432 | 352 MiB，110 µs | 224 MiB，70 µs |

Table: 加残差、RMSNorm、静态 FP8 量化的单次读写模型与峰值带宽估算

**说明**：

- 时间只按「模型字节数 ÷ 峰值带宽 3.35 TB/s」算，不含 kernel 启动等开销，也不是实测耗时；
- 带残差的归一化每层两次（attention 前、MLP 前），但第一层 attention 前那次没有残差可加，再加上最后的 `model.norm`，32 层的模型每步做 31 + 32 + 1 = 64 次，其中 63 次后面接量化（最后的 `model.norm` 后面是通常不量化的 `lm_head`）。按同一带宽模型，prefill 每次约差 40 µs，63 次合计约差 2.5 ms；这不是端到端实测节省。
- decode 时字节数很小，两次启动和一次启动的差别比字节数的差别更显眼。不开编译时没有 CUDA Graph，每次启动都由 CPU 提交；默认配置下 decode 整串重放，CPU 一侧的提交开销大多省掉，但每个 kernel 在 GPU 上的开始和收尾仍在，少一个 kernel 仍少一份。

②和④的结果一样，那为什么默认选②？因为④要求每一种「归一化 + 后继操作」的组合都有人写好融合 kernel 和模式（`RMSNormQuantFusionPass` 注册 72 个模式，覆盖的只是 RMSNorm 后接 FP8 量化；Blackwell 上装了 FlashInfer 时再加 4 个 NVFP4 的），而②对后面接什么都适用：换一种量化方式、换成 Gemma 那样权重加一的 RMSNorm、后面多一个逐元素操作，Inductor 都照样融。**开编译时默认 `["native"]`，是让编译器拿到能融合的原语；不开编译时默认 `["vllm_c", "native"]`，是因为没有编译器，单点快就是全部。**

④ 什么时候发生，由 `PassConfig.fuse_norm_quant` 决定，它管 `RMSNormQuantFusionPass` 跑不跑。部署者没写时，O1 以上的档位用 `enable_norm_fusion` 算出它的值：

```python title="vllm/config/vllm.py：enable_norm_fusion（v0.35.0）"
def enable_norm_fusion(cfg: "VllmConfig") -> bool:
    """Enable if either RMS norm or quant FP8 custom op is active;
    otherwise Inductor handles fusion."""
    return (
        cfg.compilation_config.is_custom_op_enabled("rms_norm")
        or cfg.compilation_config.is_custom_op_enabled("quant_fp8")
        or cfg.kernel_config.ir_op_priority.rms_norm[0] != "native"
    )
```

**说明**：

- 三个条件任一成立就打开：`custom_ops` 打开了 `rms_norm` 或 `quant_fp8` 这个 `CustomOp`，或 `rms_norm` 的优先级表首项不是 `native`。三者都意味着图里会出现不透明的手写调用，Inductor 融不了，只能靠融合 pass；
- 默认配置下 `custom_ops` 是 `none`、表是 `["native"]`，三条都不成立，`fuse_norm_quant` 为假，融合交给 Inductor；
- 部署者可以在 `--compilation-config` 里写 `"pass_config": {"fuse_norm_quant": true}` 直接打开，不经过这个函数。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：加残差、RMSNorm、量化三步在 vLLM 里最终变成什么 kernel
flowchart TB
    S["<b>加残差 + RMSNorm + 量化</b><br/>• post_attention_layernorm 加 gate_up_proj 的输入量化"] --> C{"开编译了吗"}
    C -- "否：--enforce-eager 或 -O0" --> E["<b>①两个手写 kernel</b><br/>• _C.fused_add_rms_norm<br/>• _C.static_scaled_fp8_quant"]
    C -- "是" --> N{"CustomOp 全关、首项 native 吗"}
    N -- "是：默认" --> G["<b>②Inductor 生成一个 Triton kernel</b><br/>• fuse_norm_quant 不打开"]
    N -- "否：fuse_norm_quant 打开" --> F{"模式匹配上了吗"}
    F -- "是" --> H["<b>④一个手写融合 kernel</b><br/>• _C.fused_add_rms_norm_static_fp8_quant"]
    F -- "否：epsilon、量化方式或 dtype 不在模式里" --> B["<b>③外部调用加 Inductor kernel</b><br/>• 或两个手写 kernel，看哪一侧不透明"]
```

**说明**：

- 默认配置走中间那条，结果是②；
- 进入右边的分支有两种常见原因：部署者在 `custom_ops` 里写了 `+rms_norm`、`+quant_fp8`，或用 `--ir-op-priority` 把 `vllm_c` 排到前面；vLLM 自己打开了 `quant_fp8`，下一节讲。

### 3. 例外：单点快得多时，打开 CustomOp 再用融合 pass 补回来

默认值也有例外，出在「块量化」的 FP8 模型上。块量化指权重按 128 × 128 的块各存一个 scale；与之配套，激活在运行时按每个 token 每 128 个元素一组做动态量化，即第二章第 1 节那张图最右边的粒度。`hidden_size` 4096 的激活 `[T, 4096]`，每行 32 组，要在运行时求出 `[T, 32]` 个 scale：每组先求 128 个数的绝对值最大值，再除以 448。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：块量化 FP8 模型里融合怎样被打断又接回
flowchart TB
    subgraph G1["假如不打开 quant_fp8"]
        direction TB
        A1["<b>全部交给 Inductor 生成</b><br/>• 加残差、RMSNorm、求每组最大值、量化都是原语"]
    end
    subgraph G2["打开 quant_fp8，没有融合 pass"]
        direction TB
        B1["<b>Inductor 生成的 kernel</b><br/>• 加残差、RMSNorm，结果写回 HBM"]
        B2["<b>_C.per_token_group_fp8_quant</b><br/>• 手写分组量化，读回归一化结果"]
        B1 --> B2
    end
    subgraph G3["打开 quant_fp8，RMSNormQuantFusionPass 匹配成功"]
        direction TB
        C1["<b>_C.rms_norm_per_block_quant</b><br/>• 手写的 1 个 kernel：加残差、RMSNorm、分组量化"]
    end
    G1 -- "量化改用手写：融合断开" --> G2
    G2 -- "融合 pass 接回" --> G3
```

**说明**：

- 第一种只是对照：把量化也交给 Inductor 生成。vLLM 在 H100 上不这样做，源码注释说 H100 上手写的 CUDA kernel 比原语实现快（注释指向 vLLM 的 issue 25094），于是对权重按块量化的模型自动打开 `quant_fp8` 这个 CustomOp；
- 第二种是只打开 CustomOp 的结果：量化在图里成了不透明的 `_C.per_token_group_fp8_quant`，Inductor 不能把它和 RMSNorm 融在一起。手写量化快了，但归一化结果多了一次写回 HBM 和读出，又回到第二章第 7 节两个 kernel 的情形；
- 第三种是 vLLM 实际得到的：`enable_norm_fusion` 因为 `quant_fp8` 打开而返回真，`RMSNormQuantFusionPass` 随之打开，用 group 量化的模式把「`fused_add_rms_norm` + 分组量化」换成手写的 `_C.rms_norm_per_block_quant`。手写的单点速度和融合都要到了，代价是这个 kernel 和那 64 个分组量化的模式要有人写、有人维护。

自动打开 `quant_fp8` 的是 `VllmConfig.__post_init__` 里的这一段：

```python title="vllm/config/vllm.py：块量化权重时打开 quant_fp8 这个 CustomOp（v0.35.0，节选）"
# Enable quant_fp8 CUDA ops (TODO disable in follow up)
# On H100 the CUDA kernel is faster than
# native implementation
# https://github.com/vllm-project/vllm/issues/25094
if has_blocked_weights():
    self.compilation_config.enable_custom_op_by_default("quant_fp8")
```

`enable_custom_op_by_default`（`vllm/config/compilation.py`）留了一个口子：`custom_ops` 里已经有 `+quant_fp8` 或 `-quant_fp8` 时它什么都不做。所以用户写了 `-quant_fp8`，就不会再追加 `+quant_fp8`，量化回到第一种。

这是第三条路线存在的典型场景：**某一步的手写 kernel 单点快到值得关掉编译器生成，融合 pass 负责把因此断开的融合接回去。**

### 4. 融合交给编译器，还是写进模型代码

前三节的融合都发生在编译器里：Inductor 自己融原语，或者融合 pass 在图上把一段子图换成融合 kernel。模型代码里看不出哪里融合了。v0.35.0 里还有第三种做法：**在模型代码里直接调融合 kernel**。`LlamaMLP.forward` 里的激活就是这样写的：

```python title="vllm/model_executor/models/llama.py：LlamaMLP.forward（v0.35.0）"
def forward(self, x):
    x, _ = self.gate_up_proj(x)
    # !ref mf-call
    x = maybe_fused_act_quant(self.act_fn, x, self.down_proj)
    x, _ = self.down_proj(x)
    return x
```

[这一行](#mf-call)把激活 `self.act_fn`（`SiluAndMul`）和它下游的线性层 `self.down_proj` 一起交给 `maybe_fused_act_quant`。「激活 + 给下一个线性层做输入量化」和本文的「RMSNorm + 量化」是同一类融合，只是前一步从归一化换成了激活：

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

哪些线性层 kernel 会登记量化键，在 v0.35.0 里是少数：`scaled_mm` 的 PyTorch 和 FlashInfer 两个 kernel 登记静态 per-tensor FP8，AITER 的两个 kernel 登记动态 per-token FP8，NVFP4 的 PyTorch kernel 登记 NVFP4（各自的 `input_quant_key` 方法）；其余 kernel 仍然自己量化输入。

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

这不是一处孤立的写法。vLLM 在 [RFC #42770](https://github.com/vllm-project/vllm/issues/42770)（2026-05-15 提出）里调整了模型的开发方式，和本文有关的是两条：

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

- RFC 给出的理由有三条：靠编译器 pass 和抽象层做融合、选 kernel，让代码变得不透明、难优化；一份模型定义在每种硬件上都跑好并不现实，不同硬件适合的融合方式不同；整图编译拖慢启动，也带来编译器固有的限制；
- 代价是第二章讲的「每种组合一个 kernel」变成「每个模型、每种硬件一份模型代码加若干 kernel」。RFC 自己列的目录结构就是按模型、按厂商分的；
- 这是 vLLM 当前的方向性取舍，不改变本章前三节的账：一段带宽受限的计算，要省的仍然是中间结果的那次写回和读出。变的是由谁来保证这次融合发生：以前是编译器，现在越来越多由模型代码直接写明。对写算子的人，结论是**融合 kernel 仍然要写，接进去的位置从「注册一个模式」变成「在模型代码里调用」**。

### 5. 练习：在 CPU 上看融合在哪里断开

下面的脚本在 CPU 上用 Inductor 把同一段「加残差 + RMSNorm + 量化」编译两次，看 kernel 的边界落在哪里。CPU 上用 int8 量化代替 FP8，因为这里只看边界，不看数值：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：练习里两种写法交给 Inductor 后，kernel 的边界在哪里
flowchart TB
    subgraph NAT["layer_native：三步全是原语"]
        direction TB
        subgraph NK["Inductor 看得见、可以融合的范围"]
            direction TB
            N1["<b>加残差</b><br/>• float()、add，to(bf16) 得新 residual"]
            N2["<b>RMSNorm</b><br/>• pow、mean、rsqrt、mul、乘 weight"]
            N3["<b>int8 量化</b><br/>• 乘 1/scale、round、clamp、to(int8)"]
            N1 --> N2 --> N3
        end
    end
    subgraph OPQ["layer_opaque：前两步包成 demo::add_rms_norm"]
        direction TB
        O1["<b>外部调用 torch.ops.demo.add_rms_norm.default</b><br/>• 编译时只从 Fake 实现知道输出形状<br/>• y 和新 residual 作为完整张量写出"]
        subgraph OPK["Inductor 看得见、可以融合的范围"]
            direction TB
            O3["<b>int8 量化</b><br/>• 乘 1/scale、round、clamp、to(int8)"]
        end
        O1 -- "融合在这里断开：读回 y" --> OPK
    end
    NAT ~~~ OPQ
    classDef gen fill:#e8f5e9,stroke:#2e7d32
    classDef ext fill:#ffebee,stroke:#c62828
    class N1,N2,N3,O3 gen
    class O1 ext
```

**说明**：

- 上方 `layer_native` 全用原语：三步都在 Inductor 看得见的图里，合成几个 kernel 由它的调度器决定，中间结果可以不写出去；
- 下方 `layer_opaque` 把加残差和 RMSNorm 包成自定义算子 `demo::add_rms_norm`，只注册 Fake 实现（只给出输出的形状和类型，不算数值），模拟 `vllm_c` 那样的不透明调用。Inductor 不知道它里面做什么，生成的代码里只能原样调用它，`y` 和新 `residual` 都作为完整张量写出来；
- 红框和绿框之间就是融合断开的地方：量化读回 `y`，由 Inductor 单独生成 kernel。这是第 2 节 ③ 的情形，只是不透明的一侧从 CUDA kernel 换成了自定义算子。

脚本需要 PyTorch 2.4 及以上（`torch.library.custom_op`）和一个 C++ 编译器。

```python title="inductor_fusion_demo.py：原语版本与不透明算子版本各生成几个 kernel"
import re

import torch
from torch._inductor.utils import run_and_get_code

H = 4096
EPS = 1e-5


def add_rms_norm_ref(x, residual, weight):
    # 与 vllm/ir/ops/layernorm.py 的 fused_add_rms_norm 同一算法
    orig = x.dtype
    s = x.float() + residual.float()
    new_residual = s.to(orig)
    var = s.pow(2).mean(dim=-1, keepdim=True)
    y = (s * torch.rsqrt(var + EPS)).to(orig) * weight
    return y, new_residual


def quant_int8(y, scale):
    q = (y.float() * (1.0 / scale)).round()
    return q.clamp(-128, 127).to(torch.int8)


def layer_native(x, residual, weight, scale):
    y, residual = add_rms_norm_ref(x, residual, weight)
    return quant_int8(y, scale), residual


@torch.library.custom_op("demo::add_rms_norm", mutates_args=())
def add_rms_norm_opaque(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return add_rms_norm_ref(x, residual, weight)


@add_rms_norm_opaque.register_fake
def _(x, residual, weight):
    return torch.empty_like(x), torch.empty_like(residual)


def layer_opaque(x, residual, weight, scale):
    y, residual = torch.ops.demo.add_rms_norm(x, residual, weight)
    return quant_int8(y, scale), residual


def kernels(fn):
    torch._dynamo.reset()
    x = torch.randn(64, H, dtype=torch.bfloat16)
    residual = torch.randn(64, H, dtype=torch.bfloat16)
    weight = torch.randn(H, dtype=torch.bfloat16)
    scale = torch.tensor(0.05)
    compiled = torch.compile(fn, backend="inductor")
    _, codes = run_and_get_code(compiled, x, residual, weight, scale)
    code = "\n".join(codes)
    names = re.findall(r"^(cpp_fused_\w+|triton_\w+) = async_compile", code, re.M)
    extern = re.findall(r"torch\.ops\.demo\.add_rms_norm\.default", code)
    return names, len(extern)


for fn in (layer_native, layer_opaque):
    names, extern = kernels(fn)
    print(fn.__name__, "generated kernels:", names, "extern calls:", extern)
```

运行 `python inductor_fusion_demo.py`，对比两行输出里生成的 kernel 个数，以及第二行的外部调用次数。想看生成的代码本身，运行时加上环境变量 `TORCH_LOGS=output_code`。

## 四、手写的技术栈

前面几章决定了「什么时候手写」，这一章看「用什么写」。只列 vLLM v0.35.0 源码和依赖里能找到的：第 1 节是 GPU 上的七种，第 2 节是 CPU 上的写法，第 3、4 节比较和取舍。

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
- Helion 是 PyTorch 生态里的块级 DSL，PyTorch v2.14 的 Inductor 把它当作一种外部 Triton 模板后端（`select_algorithm.py` 的 `ExternalTritonTemplateKernel`），即它最终生成的也是 Triton；
- 同一个算子可以同时有几种技术栈的实现。mHC 在 `vllm/model_executor/kernels/mhc/` 下有 AITER、CPU、FlashInfer、TileLang、PyTorch、Triton 六个后端文件；MoE 路由的 `GateLinear` 按条件在 CuTe DSL、专用 CUDA kernel、cuBLAS、`F.linear` 之间分七级挑选。

本文的例子在这张表上有三个落点：`_C.fused_add_rms_norm` 与融合量化 kernel 是 CUDA C++；开编译时 Inductor 生成的是 Triton；Helion 下的 `rms_norm_dynamic_per_token_quant` 是同一类计算（加残差、RMSNorm、动态 per-token 量化）的 Helion 版本，带一个用原语写的 `baseline` 函数供自动调优时对拍。它的写法和第二章第 4 节的 CUDA kernel 可以直接对照：

```python title="vllm/kernels/helion/ops/rms_norm_dynamic_per_token_quant.py：求每行的 rsqrt（v0.35.0，节选）"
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
```

节选只取外层循环的开头：后面还有两遍 `tile_n` 循环，一遍求每行绝对值的最大值算动态 scale，一遍写回 `residual` 和量化结果。

**说明**：

- **块级编程**：Helion、Triton、TileLang 不写单个线程做什么，而是写「一块数据（tile）怎么算」。每个 tile 交给 GPU 上的一个线程块执行，块内哪个线程算哪几个元素由编译器定（[《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html#1-一个-program-对应一个-cuda-block)）。下文说的「块」都指 tile，线程块写作 block；
- [`hl.tile(num_tokens, block_size=1)`](#h-tile-m) 等于 CUDA 版的「一行交给一个 block」，只是不用写 `blockIdx.x`：Helion 把外层循环的每一次迭代映射成一个 block；
- [内层的 `hl.tile(hidden_size)`](#h-tile-n) 把一行切成若干块，块多大不写死，由自动调优在 H100、B200 上分别试出来存进配置文件；块内的计算直接写 PyTorch 操作（`.to`、`pow`、`sum`），对应 CUDA 版里每个线程的循环、`BlockReduce` 和共享内存，由 Helion 生成的 Triton 代码去做；
- 同样一段计算，CUDA 版要人决定线程数、向量宽度、规约方式，Helion 版只决定「按什么切块」。这就是第 3 节那张表「换来」一列的差别。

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

### 2. CPU 上的手写：向量指令、OpenMP 与现成的库

上一节的七种里，CPU 上能用的只有 Triton：`requirements/cpu.txt` 在 x86_64 上装的是 triton-cpu 3.8.0，`vllm/platforms/cpu.py` 在 x86 上发现没有 Triton 会直接报错。其余 CPU kernel 在 `csrc/cpu/` 下，共 94 个文件，编成 CPU 版的 `_C` 扩展。它们用的是另一套办法：

| 办法 | 在 vLLM v0.35.0 里的证据 | 例子 |
|---|---|---|
| 向量指令包成向量类型 | `cpu_types.hpp` 按编译目标只包含一个头文件：x86、ARM、RISC-V、POWER（VSX）、s390x（VXE）各一个，都不是时退回标量版 | x86 的 `FP32Vec8` 里是一个 `__m256`，8 个 fp32 |
| [OpenMP](# "tip: C / C++ 的多线程并行标准：在循环前写一行 #pragma omp parallel for，编译器就把各次迭代分给多个线程。") 按行并行 | 28 个文件里有 `#pragma omp`；`cmake/cpu_extension.cmake` 加 `-fopenmp` | 下面的 `rms_norm_impl` |
| 按指令集各写一份 | attention 有 13 个 `cpu_attn*` 文件，`micro_gemm/` 下有 8 个头文件，按 AMX、NEON、RVV、VSX、VXE 等分 | `cpu_attn_amx.hpp`：用 x86 的矩阵扩展 [AMX](# "tip: Advanced Matrix Extensions，Intel 自 Sapphire Rapids 起的矩阵扩展指令：一组二维的 tile 寄存器加上 tile 之间的点积指令，用来加速 bf16、int8 的矩阵乘。") |
| 同一份源码按指令集编两遍 | x86 上扩展库名是 `_C_AVX2` 和 `_C_AVX512`，导入时二选一（`CpuPlatform.import_kernels`） | |
| 调库 | oneDNN（`dnnl_kernels.cpp`）、zentorch | 第二章第 6 节 |
| 从别的引擎移植 | `sgl-kernels/` 下 31 个文件，文件头注明改自 SGLang 的 CPU kernel | `moe.cpp`、`gemm.cpp`、`flash_mla.cpp` |

Table: vLLM v0.35.0 里 CPU kernel 的几种写法（csrc/cpu/）

CPU 版的 RMSNorm 可以和第二章第 5 节的 CUDA 版逐句对照：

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

| 对比项 | CUDA 版（第二章第 5 节） | CPU 版 |
|---|---|---|
| 一行交给谁 | 一个 block，`blockIdx.x` 是行号 | [OpenMP 的一次循环迭代](#c-omp)，由一个线程从头做到尾 |
| 一行之内怎样并行 | 几百个线程各拿 8 个元素 | 一个线程用向量指令，[每次处理 8 个元素](#c-sum) |
| 平方和怎样合并 | `BlockReduce` 在 block 内合并各线程的部分和，要 `__syncthreads()` | 向量的 8 个分量各自累加，[最后 `reduce_sum()` 加成一个数](#c-rsqrt)；一行只在一个线程里，不用同步 |
| 换硬件要改什么 | 每个架构重编；新指令要新写 | 换一个 `cpu_types_*.hpp`，kernel 本身不动 |

Table: rms_norm 的 CUDA 版与 CPU 版

v0.35.0 的 CPU 平台上，优先级表默认只有 `native`，RMSNorm 实际走的是原语（PyTorch 自带的 CPU kernel 本身已经向量化）；`rms_norm_impl` 登记在 `torch.ops._C.rms_norm` 的 CPU 键上（`csrc/cpu/torch_bindings.cpp`）。这里拿它做例子，是因为它和 CUDA 版算的是同一件事。真正离不开手写的是矩阵乘、attention 和 MoE：`fused_moe/experts/` 下的 `cpu_moe.py`、`cpu_int4_moe.py` 把 `csrc/cpu/cpu_fused_moe.cpp` 等 kernel 接成 MoE 的专家后端，`zentorch_moe.py` 接的是 zentorch 库。

### 3. 各自换来什么、锁定什么

![七种手写技术栈：人决定多少、锁定什么、何时编译](/img/in-post/operator-implementation-routes-stack-spectrum.svg)

**说明**：

- 从左到右，写 kernel 的人要亲自决定的东西越来越少。CUDA C++ 要定每个线程读哪几个元素、共享内存怎么用（第二章第 4、5 节）；CUTLASS / CuTe 用模板拼出 Tensor Core 的矩阵乘和 [TMA](# "tip: Tensor Memory Accelerator，H100 起的硬件单元，一条指令在显存和共享内存之间搬一整块数据。") 拷贝；CuTe DSL 和 FlyDSL 用 Python 写同一层次的布局与拷贝，前者给 NVIDIA，后者给 AMD；
- TileLang 和 Triton 都以一块数据为单位写。TileLang 要显式写[流水线](# "tip: 软件流水：把一块数据从 HBM 搬进共享内存的同时计算上一块，num_stages 是同时在途的块数。")和共享内存（mHC 的 kernel 写的是 `T.Pipelined(…, num_stages=2)` 和 `T.alloc_shared`），Triton 的共享内存由编译器安排；Helion 只写 PyTorch 操作和切块方式，块多大交给自动调优（第 1 节的代码）；
- 越往左，换来的是控制力和新硬件特性最早可用，锁定的是一家厂商的架构和少数专家：CUTLASS 的 sm90 kernel 要 `9.0a` 这类[架构专属目标](# "tip: 带 a 后缀的目标（sm_90a、sm_100a）能用这一代独有的指令，如 Hopper 的 wgmma、setmaxnreg，生成的代码只能在这一代上跑。见《CUDA 编程模型与第一个 kernel》第七章的「架构专属目标 sm_90a」。")，换一代 GPU 要新写一份；越往右写得越快，锁定的换成编译器的版本和每种 GPU 型号一份的分块配置；
- 最下一行是编译时机，和第 1 节的图一致。JIT 编译的五种把编译从构建期挪到了运行期：wheel 小了、不用为每个 arch 预编译，但启动时间、预热、和 CUDA Graph 的配合都要另外管。构建期的这笔账是《算子工程》系列的《依赖、构建与交付》的内容。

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

### 4. 押注几种

vLLM v0.35.0 一个仓库在 GPU 上就用到了七种，这是一个社区项目吸收各方贡献的结果，不等于一个算子团队也该同时维护七种。按场景押注：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个新算子用哪种技术栈写
flowchart TB
    Q0{"现成的库里有这个算子吗"}
    Q0 -- "有" --> L["<b>调外部库，不手写</b><br/>• 第二章第 6 节"]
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

## 五、本文小结

1. **同一个契约有五条实现路线**：原语组合、编译器生成、图上按模式替换、直接手写、调外部库。「加残差 + RMSNorm + 静态 FP8 量化」在 CPU eager 追踪中有 16 次 ATen 调用，逐步物化的读写账为每元素 87 字节；若合进一个 kernel，只计主体输入输出就是 7 字节。五条路线不互斥，同一张图里各段可以走不同的路线。它们都是算子级的做法；把整个模型导出给 TensorRT、ONNX Runtime 这类图编译器是另一类，vLLM 不走。
2. **调外部库交的是封装、版本钉和能力声明**：vLLM v0.35.0 的矩阵乘、attention、MoE 专家计算大多来自 cuBLAS、FlashInfer、FlashAttention、DeepGEMM、AITER、oneDNN、zentorch。换来的是不用自己随硬件换代写 kernel，锁定的是库的布局约定、版本和功能边界；库里的 kernel 对编译器同样不透明。
3. **不开编译时手写 kernel 单点快**：`rms_norm` 的 `native` 在 eager 下是 8 个 kernel、每元素 36 字节，`vllm_c` 是 1 个 kernel、4 字节（按主体张量单次读写计；把读两遍 `x` 都算上是 6 字节），所以默认名单是 `["vllm_c", "native"]`。
4. **开编译时参考实现能被融合**：「加残差 + RMSNorm + 静态 FP8 量化」默认由 Inductor 融合；按主体张量单次读写模型，一个 kernel、每元素 7 字节；若选 `vllm_c` 又没有融合 kernel，是两个 kernel、11 字节。默认名单是 `["native"]`。
5. **单点快得多时，关掉编译器生成、用融合 pass 补回融合**：块量化 FP8 模型在 H100 上自动打开 `quant_fp8`，`RMSNormQuantFusionPass` 随之打开，把 RMSNorm 与分组量化换成手写的 `rms_norm_per_block_quant`。
6. **融合正在从编译器挪进模型代码**：v0.35.0 的 `LlamaMLP.forward` 用 `maybe_fused_act_quant` 直接调「激活 + 量化」的融合 kernel，`vllm/models/` 下按模型、按厂商分目录。融合 kernel 仍然要写，接进去的位置从「注册一个模式」变成「在模型代码里调用」；代价是每个模型、每种硬件各写一份。
7. **技术栈按场景押注、控制数量**：NVIDIA 的核心路径用 CUTLASS / CuTe 系，大量融合算子交给编译器或 Triton 系，AMD 上是 HIP、Triton 加 FlyDSL，CPU 上是向量类型加 OpenMP，其他硬件用厂商语言；JIT 类技术栈要在捕获 CUDA Graph 前预热。
8. **选了手写之后的运行时约束**在[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)：融合 pass 怎样把手写 kernel 换进图、不透明算子的四项代价、CUDA Graph 的切口怎样限制融合。

**落地顺序**：

1. 先用 PyTorch 原语写出参考实现，它是语义、对拍基准，也是任何平台上的兜底。不在热路径上的计算到这一步为止；
2. 分清这一段的耗时由什么决定：归一化、激活、量化由搬多少字节决定，矩阵乘、attention 由运算量决定；
3. 搬字节的小算子，开编译时先看 Inductor 从原语生成的结果够不够，够就不再写；
4. 不够、不开编译，或者是算运算量的大算子：查现成的库有没有覆盖这种算子、数据格式和硬件，有就写封装、钉版本、写能力声明，没有再按第四章选一种技术栈手写；
5. 手写或库里的 kernel 前后有能并进来的小算子、省下的读写又值得时，补一个融合 kernel，用融合 pass 换进图，或在模型代码里直接调。

## 六、自测

1. 不开编译时，`rms_norm` 的参考实现（优先级表里的 `native`）对一个 `[T, 4096]` 的 bf16 输入要启动几个 kernel、每元素读写多少字节？`vllm_c` 呢？

   <details markdown="1"><summary>答案</summary>
   `native`：8 个 kernel（`to(float32)`、`pow`、`mean`、`add`、`rsqrt`、`mul`、`to(bfloat16)`、`mul(weight)`），按每个张量读写一次计，每元素 36 字节。`vllm_c`：1 个 kernel，读 2 写 2，每元素 4 字节。
   </details>

2. H100 上 prefill 一个 8192 token 的 batch，`hidden_size` 为 4096，一次「加残差 + RMSNorm + 静态 FP8 量化」在不开编译和开编译默认配置下按主体张量单次读写模型各搬多少数据？按 3.35 TB/s 算的带宽估算时间各是多少？

   <details markdown="1"><summary>答案</summary>
   元素数 8192 × 4096 = 33,554,432。不开编译是两个 kernel，每元素 11 字节，共 352 MiB，下限约 110 µs；开编译默认由 Inductor 生成一个 kernel，每元素 7 字节，共 224 MiB，下限约 70 µs。
   </details>

3. 本文场景（T = 64）下，CPU eager 追踪到多少次 ATen 调用？逐步物化、融成一个 kernel、拆成两个手写 kernel，三种口径各估算读写多少数据？

   <details markdown="1"><summary>答案</summary>
   元素数 64 × 4096 = 262,144。逐步物化：CPU 追踪到 16 次 ATen 调用，每元素 87 字节，共 21.75 MiB。若融成一个 kernel：主体输入输出每元素 7 字节，共 1.75 MiB。拆成两个手写 kernel：每元素 11 字节，共 2.75 MiB。这些是读写量估算。
   </details>

4. 一行 `x` = [0, 1, 2, 3]、`residual` = [1, 1, 1, 1]、`weight` = [1, 0.5, 1.7, 1]，静态 scale 为 0.004。按参考实现做「加残差 + RMSNorm + FP8 量化」，FP8 输出是什么？哪个数被截断了？

   <details markdown="1"><summary>答案</summary>
   和是 [1, 2, 3, 4]，平方的均值 7.5，系数 0.36515，乘 weight 后为 [0.36523, 0.36523, 1.85938, 1.46094]。乘 250 得 [91.3, 91.3, 464.8, 365.2]；第三个超过 448，截成 448。转 FP8（64 到 128 间隔 8，256 到 448 间隔 32）得 [88, 88, 448, 352]。
   </details>

5. vLLM v0.35.0 的 `vllm/kernels/helion/` 下有一个 `rms_norm_dynamic_per_token_quant`，它会在默认部署里被调用吗？它为每个 GPU 型号准备了什么？

   <details markdown="1"><summary>答案</summary>
   不会。Helion 是 `setup.py` 里的可选依赖 `helion==1.4.0`，v0.35.0 里这些 kernel 只在 `tests/kernels/helion/` 里调用，没有接进模型路径。它为 H100、B200 各准备了一份预调好的配置（`configs/rms_norm_dynamic_per_token_quant/nvidia_h100.json`、`nvidia_b200.json`），运行时按 `hidden_size` 和 token 数挑最近的一份，不在线调优。
   </details>

6. 调外部库这条路线，自己要交哪三样东西？vLLM v0.35.0 把 FlashInfer 的 `add_rmsnorm_fp4quant` 接进来时，要满足哪几个条件它才会被换进图？

   <details markdown="1"><summary>答案</summary>
   三样：一层薄封装（把张量整理成库要的类型和形状，注册成 PyTorch 算子并带 Fake 实现）、版本钉（`requirements/cuda.txt` 的 `flashinfer-python==0.7.6.post1`）、能力声明。条件有四个：平台是 CUDA；PyTorch 有 `float4_e2m1fn_x2` 这个数据类型；`has_flashinfer()` 为真；GPU 是 Blackwell（`has_device_capability(100)`）。前三个决定这个算子注册不注册，第四个决定 `RMSNormQuantFusionPass` 注册不注册对应的模式。此外 `fuse_norm_quant` 要为真，图里要真有「`fused_add_rms_norm` 后接 NVFP4 量化」这一段。
   </details>

7. vLLM v0.35.0 的 `LlamaMLP.forward` 调 `maybe_fused_act_quant(self.act_fn, x, self.down_proj)`。模型是没量化的 Llama 3 8B 时，它返回什么？为什么模型代码可以无条件这样调用？

   <details markdown="1"><summary>答案</summary>
   返回 `self.act_fn(x)` 的结果，一个普通张量。没量化的线性层不登记量化键，`get_input_quant_key(self.down_proj)` 得到 `None`，函数直接走最后一行。可以无条件调用，是因为查不到量化键、查不到对应的融合 kernel、或者输入检查不通过时，它都退回普通的激活，线性层照常自己处理输入。
   </details>

[^q0]: 五种：原语组合、编译器生成、图上按模式替换、直接手写、调外部库。先用原语写参考实现，它总是要有的。矩阵乘、attention、MoE 专家计算这类贴着硬件代际的算子，库里有就调库。归一化、激活、量化这类带宽受限的小算子，开编译时交给编译器生成，因为融合比单点快重要；编译器生成的不够快，或者不开编译而这一段在热路径上，才手写。手写或库里的 kernel 打断了前后的融合时，再补一个融合 kernel，用融合 pass 按模式换进图，或在模型代码里直接调。详见[第二章](#二五条实现路线)的「五条路线的对比与选择」一节。

[^q1]: 因为开编译时有融合可做，不开时没有。不开编译时，`native` 只能按原语逐个执行（`rms_norm` 是 8 个 kernel、每元素 36 字节），手写的 `vllm_c` 是 1 个 kernel；单次读写模型是 4 字节，计入第二次读 `x` 是 6 字节，单点快就是全部，所以默认名单是 `["vllm_c", "native"]`。开编译时，`VllmIRLoweringPass` 把 `native` 的原语替换进图，Inductor 能把加残差、RMSNorm 和后面的量化融成一个 kernel（每元素 7 字节）；若选 `vllm_c`，换进图的是不透明的外部调用，Inductor 对非 Triton 的外部节点一律不融，整段变成两个 kernel、11 字节，所以默认名单是 `["native"]`。手写融合 kernel 加融合 pass 也能做到一个 kernel，但每种组合都要人写，Inductor 对任何后继操作都适用，所以融合 pass 只在 CustomOp 打开或优先级表首项不是 `native` 时打开。详见[第三章](#三开编译时默认走参考实现的原因)。

[^q2]: 按场景分层押注，并控制数量。极限性能的核心路径（GEMM、attention 主路径）先看库里有没有，要自己写时用 CUTLASS / CuTe 或其 Python DSL，换来新硬件特性的第一时间支持，锁定在单一厂商、单一架构和少数专家；数量多、迭代快的融合算子先交给编译器（Inductor 生成 Triton），做不了的再用 Triton 一类块级语言手写，换来开发效率与一定的可移植性，代价是极限性能、对编译器版本的依赖和按 GPU 型号的调优配置；AMD GPU 上是经 HIP 编译的 CUDA C++、Triton，核心路径用 FlyDSL 或 AITER 库；CPU 上是向量类型加 OpenMP；其他硬件用各自厂商的 kernel 语言。TileLang、Helion 这类新语言先在少数算子上试。每多一种技术栈，就多一套构建或 JIT 预热、测试、调优配置和人才成本。vLLM v0.35.0 自己在 GPU 上用到了 CUDA C++、CUTLASS、CuTe DSL、FlyDSL、Triton、TileLang、Helion 七种。详见[第四章](#四手写的技术栈)。
