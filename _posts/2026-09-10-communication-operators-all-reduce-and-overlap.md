---
layout: post
series: operator-development
title: "算子开发（09）：通信算子——all-reduce 及其与计算的重叠"
subtitle: "Communication Operators: All-Reduce, Reduce-Scatter and Overlapping Them with GEMM"
tags: [Operator, Kernel, vLLM, All-Reduce, Sequence Parallelism, AI-Infra]
catalog: true
updated: 2026-12-19
redirect_from:
  - /per-step-selected-operators-all-reduce-and-sampling.html
  - /communication-operators-all-reduce.html
comments_path: /per-step-selected-operators-all-reduce-and-sampling.html
---

> **更新 @2026-12-19**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。

低比特线性层在加载权重时就定下了用哪个 kernel，attention 在构造层时就定下了用哪个后端，之后整个进程不再换。张量并行下的 all-reduce 做不到这一点。它的入口函数里，有一串每次调用都要重新走一遍的 `if`：

```python title="vllm/distributed/device_communicators/cuda_communicator.py：CudaCommunicator.all_reduce（v0.35.0，节选）"
ca_comm = self.ca_comm
if (
    ca_comm is not None
    and not ca_comm.disabled
    and ca_comm.should_custom_ar(input_)
):
    out = ca_comm.custom_all_reduce(input_)
    assert out is not None
    return out
```

这一段问的是「这个张量你接不接」。判断依据是**这一次调用的输入**：消息有多少字节、是什么 dtype。消息大小随这一步送进模型的 token 数变，启动时不知道，所以选择只能写在调用路径上。

all-reduce 还可以拆开：拆成 reduce-scatter 和 all-gather 两半以后，两半各自紧挨着一次矩阵乘，可以和矩阵乘分块交错执行，把通信时间藏到计算后面。本文的核心问题是：

> **all-reduce 为什么不能像线性层、attention 那样在启动时就定下实现？[^q0] 每次调用才能定的选择写在哪里，代价是什么？[^q1]**

> **用哪个实现取决于本次消息的大小和 dtype，而消息大小随每步的 token 数在变。所以所有候选都在启动时建好、常驻，每次调用时按固定顺序逐个问「这个输入你接不接」，第一个答应的执行。代价是每次调用多几次判断、每个候选的缓冲区一直占着显存，以及结果可能随 batch 的组成而变。**

读完本文，应该能自己写一种张量并行的 all-reduce 并接进 vLLM，说得出 vLLM v0.35.0 里现有的十来种 all-reduce 实现各是怎么做的、什么时候选哪种；也能写出 reduce-scatter、all-gather 以及它们和 GEMM 重叠的最小版本，知道 vLLM、PyTorch、Megatron-LM 各在哪里、用什么办法做这种重叠。

采样也是每步才能定实现的算子，它的选择依据是这一批请求的采样参数，见[《采样算子——每步按请求选实现》](/sampling-operators.html)。

## 一、总览

本文的组织轴是**一次通信从「挑实现」到「藏起来」**：先把 all-reduce 按「算什么 → 自己实现一个最小的 → 现有实现各怎么做 → 什么时候选哪种 → 接进引擎」走一遍（第二至七章），第八章算这种「每次调用才选」的代价，以及它在 CUDA Graph 和编译下变成什么样。挑到最快的实现以后，通信仍然排在计算之间；第九、十章把 all-reduce 拆成 reduce-scatter 和 all-gather，讲拆开以后怎样和前后的 GEMM 重叠。第十一章讲测试。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：all-reduce 从挑实现到和 GEMM 重叠
flowchart TB
    subgraph GA["all-reduce：每次调用挑一个实现（第二至八章）"]
        direction TB
        C2["<b>all-reduce 算什么（第二章）</b><br/>• 每张卡只有一部分权重，算出部分和<br/>• 2 张卡、4 个数手算<br/>• 一次消息多大"]
        C3["<b>最小实现与分发器（第三章）</b><br/>• 两个张量模拟两个 rank<br/>• 两个带 should_use 的实现，分发器逐个问"]
        C4["<b>现有实现各怎么做（第四章）</b><br/>• 读对方显存、交换机多播、NCCL 三类数据通路<br/>• vLLM custom、对称内存、FlashInfer、ROCm、XPU、CPU"]
        C5["<b>什么时候选哪种（第五章）</b><br/>• 启动时建哪些候选<br/>• 每次调用的判断链与各上限"]
        C6["<b>开编译时的融合（第六章）</b><br/>• all-reduce + RMSNorm 换成一个 kernel<br/>• 按 token 数范围在编译期定"]
        C7["<b>接进 vLLM（第七章）</b><br/>• 一个候选类要写的四个方法<br/>• 树外平台提供自己的 communicator"]
        C8["<b>每次调用才选的代价（第八章）</b><br/>• 判断开销、候选常驻、结果随拼批变<br/>• CUDA Graph 下变成每种形状定一次"]
        C2 -- "写成代码" --> C3
        C3 -- "真实候选有十来个" --> C4
        C4 -- "每次调用挑一个" --> C5
        C5 -- "形状固定时能提前定" --> C6
        C6 -- "自己加一个" --> C7
        C7 -- "这种结构要付什么" --> C8
    end
    subgraph GB["拆开与重叠（第九、十章）"]
        direction TB
        C9["<b>拆成 reduce-scatter 与 all-gather（第九章）</b><br/>• 序列并行：行并行层之后不再 all-reduce<br/>• 2 张卡、4 个数手算<br/>• 分块 GEMM + 逐块发送的最小实现"]
        C10["<b>重叠的现有实现与选择（第十章）</b><br/>• PyTorch 对称内存的分块流水<br/>• vLLM 的 GEMM-RS 单 kernel 融合<br/>• Megatron-LM 与 Transformer Engine 的 userbuffers"]
        C9 -- "真实实现怎样排这些块" --> C10
    end
    subgraph GC["验收（第十一章）"]
        direction TB
        C11["<b>测试与验收（第十一章）</b><br/>• 多进程测试与容忍度<br/>• 判断函数单独测<br/>• 确认选中了谁"]
    end
    C8 -- "挑到最快的，通信仍在关键路径上" --> C9
    C10 -- "怎么验" --> C11
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    classDef c fill:#e8f5e9,stroke:#2e7d32
    class C2,C3,C4,C5,C6,C7,C8 a
    class C9,C10 b
    class C11 c
```

**说明**：

- **all-reduce ① 算什么**：张量并行下行并行线性层的输出是部分和，要跨卡相加（[第二章](#二all-reduce-算什么)）。
- **all-reduce ② 最小实现**：朴素实现，再加一个「逐个问」的分发器（[第三章](#三自己实现一个最小的-all-reduce-与分发器)）。
- **all-reduce ③ 现有实现**：按数据怎么在卡间走分三类，逐个读 vLLM v0.35.0 的实现（[第四章](#四现有的-all-reduce-实现各是怎么做的)）。
- **all-reduce ④ 怎么选**：`CudaCommunicator` 的启动逻辑和每次调用的判断链（[第五章](#五什么时候选哪种all-reduce)）。
- **all-reduce ⑤ 编译期的另一条路**：融合 pass 的条件和它定下的 token 数范围（[第六章](#六开编译时-all-reduce-与-rmsnorm-融成一个-kernel)）。
- **all-reduce ⑥ 接进 vLLM**：树内加一个候选、树外换整个 communicator（[第七章](#七把一种新的-all-reduce-接进-vllm)）。
- **all-reduce ⑦ 代价**：每次调用的判断、常驻缓冲区、批不变，以及 CUDA Graph 和编译怎样把选择提前（[第八章](#八每次调用才选的代价与-cuda-graph)）。
- **拆开 ① 算什么**：all-reduce = reduce-scatter + all-gather，序列并行的布局，拆开以后为什么能和 GEMM 重叠（[第九章](#九把-all-reduce-拆成-reduce-scatter-与-all-gather)）。
- **拆开 ② 现有实现与选择**：分块流水、单 kernel 融合、userbuffers 三种做法，什么时候选哪种，在 vLLM 里怎样打开（[第十章](#十通信与-gemm-重叠的现有实现选择与接入)）。
- **验收**：v0.35.0 的测试文件（[第十一章](#十一测试与验收)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | all-reduce 算什么 | 行并行与部分和<br/>手算例子<br/>消息大小 |
| 三 | 最小实现 | 朴素 all-reduce<br/>两个带 `should_use` 的实现<br/>分发器 |
| 四 | 现有实现 | 三类数据通路<br/>vLLM custom all-reduce<br/>PyTorch 对称内存<br/>NCCL<br/>FlashInfer 两种<br/>ROCm 两种<br/>XPU、CPU<br/>对比表 |
| 五 | 什么时候选哪种 | 启动时建哪些<br/>判断链<br/>各 `should_*` 的条件<br/>H100 上的判断表<br/>环境变量 |
| 六 | 开编译时的融合 | 打开条件<br/>模式与替换<br/>token 数范围 |
| 七 | 接进 vLLM | 候选类的方法<br/>接入点<br/>树外 communicator |
| 八 | 每次调用才选的代价 | 两级结构<br/>四项代价<br/>CUDA Graph 与编译 |
| 九 | 拆成 reduce-scatter 与 all-gather | 序列并行<br/>手算例子<br/>为什么能重叠<br/>分块 GEMM + 逐块发送 |
| 十 | 重叠的现有实现、选择与接入 | 三种做法<br/>PyTorch 对称内存<br/>vLLM 的序列并行与 GEMM-RS<br/>Megatron-LM 与 Transformer Engine<br/>判断表<br/>在 vLLM 里打开与接入 |
| 十一 | 测试与验收 | all-reduce 的测试<br/>reduce-scatter、all-gather 与 GEMM-RS 的测试<br/>确认选中了谁 |
| 十二 | 本文小结 |  |
| 十三 | 自测 | 7 道题 |

表：本文的章节安排

版本：vLLM v0.35.0（依赖 PyTorch 2.14.0、FlashInfer 0.7.6.post1）；第十章另外对着 PyTorch v2.14.0、Megatron-LM core_v0.18.0、Transformer Engine v2.18 的源码。练习代码只用 PyTorch 的基本张量运算，CPU 即可。贯穿全文的例子是 Llama 3 8B：32 层，隐藏维 4096，激活是 bf16（每个数 2 字节）。

## 二、all-reduce 算什么

### 1. 张量并行下，行并行线性层的输出是部分和

[张量并行](# "tip: Tensor Parallelism，简称 TP：把每一层的权重矩阵切成几份，分给几张卡，每张卡算一部分。")（TP）把一层的权重切到多张卡上。参加切分的每个进程叫一个 **rank**，从 0 编号；rank 的个数叫 **world size**，也就是 TP 的卡数。vLLM 的 Llama 一层里两种切法交替出现：

- `qkv_proj`、`gate_up_proj` 按**输出维**切（列并行）：每张卡算出输出的一段，各算各的，不需要通信；
- `o_proj`、`down_proj` 按**输入维**切（行并行，`RowParallelLinear`）：每张卡手里只有输入的一段和权重里对应的那几列，算出来的是一个形状完整、数值只是**一部分**的结果。所有卡的结果逐元素相加，才是不切分时的输出。

把每张卡手里一个同形状的张量逐元素相加、并让每张卡都拿到这个和，这个操作叫 **all-reduce**。切法为什么这样配对、每层为什么正好两次通信，见[《Multi-GPU：一张卡不够时如何扩展？》的「TP (Tensor Parallelism)」一章](/multi-gpu-scaling-strategies.html#三tp-tensor-parallelism)。

vLLM 里这次相加就写在行并行线性层的 `forward` 末尾：

```python title="vllm/model_executor/layers/linear.py：RowParallelLinear.forward（v0.35.0，节选）"
output_parallel = apply_flattened(apply, input_parallel)

if self.reduce_results and self.tp_size > 1:
    output = tensor_model_parallel_all_reduce(output_parallel)
else:
    output = output_parallel
```

### 2. 手算：2 张卡、4 个数

一个 4 维输入、2 维输出的线性层，不带 bias：

$$
x = [1, 2, 3, 4], \qquad W = \begin{bmatrix} 1 & 0 & 2 & 1 \\ 0 & 1 & 1 & -1 \end{bmatrix}
$$

不切分时 $$y = W x$$：

- $$y_0$$ = 1×1 + 0×2 + 2×3 + 1×4 = 11；
- $$y_1$$ = 0×1 + 1×2 + 1×3 + (−1)×4 = 1。

切给 2 张卡，按输入维对半分：

| | 手里的输入 | 手里的权重列 | 算出的部分和 |
|---|---|---|---|
| rank 0 | [1, 2] | 第 0、1 列：[[1, 0], [0, 1]] | [1×1 + 0×2, 0×1 + 1×2] = [1, 2] |
| rank 1 | [3, 4] | 第 2、3 列：[[2, 1], [1, −1]] | [2×3 + 1×4, 1×3 + (−1)×4] = [10, −1] |

表：两张卡各自的输入、权重与部分和

all-reduce 之后，两张卡手里都是 [1 + 10, 2 + (−1)] = [11, 1]，和不切分时相同。

**说明**：

- 两张卡的部分和形状都是完整的 `[2]`，不是各拿一半。所以消息大小和卡数无关，只和输出形状有关；
- 相加的顺序不影响数学结果，但浮点加法不满足结合律：4 张卡时 ((a + b) + c) + d 和 (a + b) + (c + d) 可能差一个末位。这一点在[第五章](#五什么时候选哪种all-reduce)会变成一个开关。

### 3. 一次 all-reduce 的消息多大

`o_proj` 和 `down_proj` 的输出形状都是 `[T, hidden]`，`T` 是这一步送进模型的 token 总数（一批里所有请求的 token 加起来）。一次 all-reduce 每张卡要交出的字节数：

$$
S = T \times \text{hidden} \times \text{每个数的字节数}
$$

Llama 3 8B 的 hidden 是 4096，bf16 每个数 2 字节：

| 场景 | T | 一次 all-reduce 的消息 |
|---|---:|---:|
| 1 个请求 decode | 1 | 1 × 4096 × 2 = 8192 B = 8 KiB |
| 64 个请求一起 decode | 64 | 64 × 4096 × 2 = 524288 B = 512 KiB |
| 一步 prefill 8192 个 token | 8192 | 8192 × 4096 × 2 = 67108864 B = 64 MiB |

表：Llama 3 8B 在 bf16 下一次 all-reduce 的消息大小

一层两次（`o_proj`、`down_proj` 各一次），32 层是 64 次；嵌入层 `VocabParallelEmbedding` 在 TP 下每张卡只存词表的一段，查不到的行填 0，查完也要一次。合计每步 65 次。同一个模型、同一个进程里，消息大小跨了四个数量级：8 KiB 的消息，时间全花在「发起一次通信」的固定开销上；64 MiB 的消息，时间全花在搬数据上。固定开销小的实现和带宽利用高的实现不是同一个，这就是 all-reduce 要按消息大小选实现的原因。两本账的模型见[《集合通信原语与代价模型》的「α-β 模型」一章](/collective-communication-primitives-and-cost-model.html#二α-β-模型)。

## 三、自己实现一个最小的 all-reduce 与分发器

### 1. 用两个张量模拟两个 rank

CPU 上没有多张卡。用一个列表模拟：`ranks[i]` 是第 i 张卡手里的张量。行并行线性层就是把输入和权重沿输入维各切成几段，各算各的：

```python title="行并行线性层的部分和与朴素 all-reduce（PyTorch，CPU）"
import torch
import torch.nn.functional as F

def row_parallel_partials(x, W, tp_size):
    xs = x.chunk(tp_size, dim=-1)          # 每个 rank 手里的输入段
    Ws = W.chunk(tp_size, dim=-1)          # 每个 rank 手里的权重列
    return [F.linear(xs[r], Ws[r]) for r in range(tp_size)]

def naive_all_reduce(ranks):
    total = torch.zeros_like(ranks[0])
    for t in ranks:                        # 固定按 rank 0、1、... 的顺序加
        total = total + t
    return [total.clone() for _ in ranks]  # 每个 rank 各得一份

x = torch.tensor([1.0, 2.0, 3.0, 4.0])
W = torch.tensor([[1.0, 0.0, 2.0, 1.0], [0.0, 1.0, 1.0, -1.0]])
parts = row_parallel_partials(x, W, tp_size=2)
print(F.linear(x, W).tolist(), parts[0].tolist(), parts[1].tolist())
print(naive_all_reduce(parts)[0].tolist())
```

```text title="allreduce_dispatch.py 的输出（PyTorch 2.2.2，CPU；节选「第三章第 1 节：手算例子」一段）"
[11.0, 1.0] [1.0, 2.0] [10.0, -1.0]
[11.0, 1.0]
```

和上一章的手算一致：第一行依次是不切分的结果 [11, 1]、rank 0 的部分和 [1, 2]、rank 1 的部分和 [10, −1]，第二行是 all-reduce 之后的 [11, 1]。

真实的 all-reduce 和这个朴素实现算的是同一个东西，差别全在**数据怎么从一张卡到另一张卡**，下一章讲。

### 2. 两个带 `should_use` 的实现

假设手里有两种实现：一种对小消息快，一种对大消息快。每种实现自己最清楚自己能接什么，所以让它自己回答：

```python title="两个假实现，各带一个 should_use（PyTorch，CPU）"
class OneShotAllReduce:
    """小消息用：每个 rank 一趟读完所有 rank 的数据并相加。"""
    name = "one_shot"

    def __init__(self, world_size, max_size):
        # !ref lab-probe
        self.disabled = world_size not in (2, 4, 8)
        self.max_size = max_size

    def should_use(self, ranks):
        x = ranks[0]
        if self.disabled:
            return False
        if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False
        nbytes = x.numel() * x.element_size()
        # !ref lab-size
        return nbytes % 16 == 0 and nbytes < self.max_size

    def all_reduce(self, ranks):
        return naive_all_reduce(ranks)


class TwoShotAllReduce:
    """大消息用：先每个 rank 只对自己负责的一段求和，再把各段拼起来发给所有人。"""
    name = "two_shot"

    def __init__(self, world_size, max_size):
        self.disabled = False
        self.world_size = world_size
        self.max_size = max_size

    def should_use(self, ranks):
        x = ranks[0]
        return not self.disabled and x.numel() * x.element_size() <= self.max_size

    def all_reduce(self, ranks):
        n = self.world_size
        flat = [t.reshape(-1) for t in ranks]
        owned = [sum(f.chunk(n)[r] for f in flat) for r in range(n)]   # 第一趟
        full = torch.cat(owned).reshape(ranks[0].shape)                # 第二趟
        return [full.clone() for _ in ranks]
```

**说明**：

- 一个实现有两类条件。一类在**构造时**就能判断，结果存进 `disabled`（[卡数支不支持](#lab-probe)）；真实实现里这一类还包括硬件型号、卡之间能不能直接互访、库装没装；
- 另一类要**看到输入**才能判断（[dtype、字节数](#lab-size)），写在 `should_use` 里，每次调用都问；
- `should_use` 只读形状、dtype 这些元信息，不读张量里的数，所以不需要等 GPU 算完；
- `TwoShotAllReduce` 的两趟对应真实实现里的 reduce-scatter 和 all-gather：第一趟结束时 rank r 手里只有第 r 段的和，第二趟各 rank 把自己那一段发给所有人。它每趟每张卡只搬 1/n 的数据，大消息上划算，小消息上多一趟的固定开销不划算。

### 3. 分发器：每次调用逐个问

```python title="按输入选实现的最小分发器（PyTorch，CPU）"
class Communicator:
    def __init__(self, world_size):
        # 所有候选都在启动时建好
        self.one_shot = OneShotAllReduce(world_size, max_size=512 * 1024)
        self.two_shot = TwoShotAllReduce(world_size, max_size=32 * 1024 * 1024)
        self.last = None                   # 记下上一次用了谁，只为了打印

    def all_reduce(self, ranks):
        # !ref lab-first
        if self.one_shot.should_use(ranks):
            self.last = self.one_shot.name
            return self.one_shot.all_reduce(ranks)
        if self.two_shot.should_use(ranks):
            self.last = self.two_shot.name
            return self.two_shot.all_reduce(ranks)
        self.last = "fallback"
        # !ref lab-fallback
        return naive_all_reduce(ranks)

comm = Communicator(world_size=2)
for T in (1, 32, 64, 2048, 8192):
    ranks = [torch.randn(T, 4096).to(torch.bfloat16) for _ in range(2)]
    out = comm.all_reduce(ranks)
    nbytes = ranks[0].numel() * ranks[0].element_size()
    print(T, nbytes, comm.last, torch.equal(out[0], naive_all_reduce(ranks)[0]))
```

```text title="allreduce_dispatch.py 的输出（PyTorch 2.2.2，CPU；节选「第三章第 3 节：分发器」一段）"
1 8192 one_shot True
32 262144 one_shot True
64 524288 two_shot True
2048 16777216 two_shot True
8192 67108864 fallback True
```

每行四项依次是 T、消息字节数、选中的实现、结果与朴素实现是否逐位相等（五次都相等）。对照代码里的上限：

- T = 1 和 32（8 KiB、256 KiB）：小于 512 KiB，走 `one_shot`；
- T = 64：正好 512 KiB，[比较用的是小于号](#lab-size)，`one_shot` 不接，落到 `two_shot`；
- T = 2048（16 MiB）：走 `two_shot`；
- T = 8192（64 MiB）：两个都不接，走[兜底](#lab-fallback)。

**说明**：

- 候选的**先后顺序就是优先级**：[排在前面的先被问](#lab-first)，它答应了后面的就没机会。所以适用范围窄、在自己范围内最快的排前面，什么都接的排最后；
- 最后一个候选不能有 `should_use`：任何输入都得有人接；
- 同一个 `comm` 对象，五次调用走了三个实现。启动时没法把选择「存起来」，因为下一次调用的 T 可能不同；
- 两个候选和兜底都在 `__init__` 里建好了，哪怕这个进程从头到尾只遇到小消息，大消息那个实现的缓冲区也一直占着。

vLLM 的 `CudaCommunicator` 就是这个结构，候选从 2 个变成 8 个。

## 四、现有的 all-reduce 实现各是怎么做的

### 1. 三类数据通路

一张卡的 kernel 要把别的卡上的数加进来，数据有三种走法：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：all-reduce 里数据在卡间的三类走法（以 2 张卡为例）
flowchart TB
    subgraph P1["方案一：直接读对方的显存"]
        direction LR
        A0["<b>GPU 0 的 kernel</b><br/>• 读自己的缓冲区<br/>• 经 NVLink 读 GPU 1 的缓冲区<br/>• 相加，写自己的输出"]
        A1["<b>GPU 1 的缓冲区</b><br/>• 启动时分配<br/>• 地址用 CUDA IPC 句柄交给 GPU 0 的进程"]
        A0 -- "读" --> A1
    end
    subgraph P2["方案二：交换机里做加法"]
        direction LR
        B0["<b>GPU 0 的 kernel</b><br/>• 读一个多播地址<br/>• 读到的已经是各卡之和"]
        B1["<b>NVSwitch</b><br/>• 收到对多播地址的读<br/>• 向每张卡取同一偏移的数并相加"]
        B2["<b>各卡的对称缓冲区</b><br/>• 每张卡一块，同样大小<br/>• 同一偏移放同一位置的数据"]
        B0 -- "读多播地址" --> B1
        B1 -- "取数" --> B2
    end
    subgraph P3["方案三：通用通信库"]
        direction LR
        D0["<b>GPU 0 上的 NCCL kernel</b><br/>• 按库选定的算法（环、树）<br/>• 分块发给下一个 rank"]
        D1["<b>GPU 1 上的 NCCL kernel</b><br/>• 收到一块，加上自己的，再转发"]
        D0 -- "channel 缓冲区" --> D1
    end
    P1 ~~~ P2
    P2 ~~~ P3
```

**说明**：

- **方案一**要求卡之间能直接互访显存（P2P）。同一台机器上经 [NVLink](# "tip: NVIDIA 的 GPU 间专用高速链路。卡和卡可以直连，也可以都连到一个交换芯片 NVSwitch 上。") 互连的卡满足；只经 PCIe 的卡，两张时还行，再多就不划算。它没有协议，一次调用只发起一个 kernel，固定开销最小，适合小消息。vLLM 的 custom all-reduce、AITER 的 custom all-reduce、QuickReduce、FlashInfer 的 PCIe IPC 后端属于这一类；FlashInfer 的 `trtllm` 后端不需要多播、只支持单机，也归在这里（FlashInfer 0.7.6.post1 的 `trtllm_ar.py` 给它建工作区时传的是 `enable_multicast=False`）；
- **方案二**要求机器有 [NVSwitch](# "tip: NVLink 的交换芯片。8 卡服务器里每张卡都连到它，任意两张卡之间都是全带宽。") 并支持[多播](# "tip: multicast：一个虚拟地址背后挂着多张卡的同一块内存。对它写一次，每张卡都收到；对它读一次，交换机把各卡的值规约后返回。NVIDIA 把这个功能叫 NVLink SHARP。")。加法在交换机里做，每张卡只读一次，大消息上带宽利用高。PyTorch 的对称内存 all-reduce 和 FlashInfer 的 `mnnvl` 后端属于这一类；
- **方案三**对拓扑没有要求，任何能跑 NCCL 的环境都行，包括跨机器。它有建立通道、分块、同步的协议开销，小消息上固定开销大。NCCL 内部怎样选算法，见[《NCCL 架构》的「算法与协议」一章](/nccl-architecture-topology-channels-algorithms-and-protocols.html#七算法与协议)；
- 三类通路要的硬件条件一层比一层少，所以判断链的总体顺序是「条件最苛刻的先问，什么都能接的垫底」。

链路本身的带宽和拓扑怎么看，见[《硬件互联》的「NVLink 与 NVSwitch」一章](/hardware-interconnect-pcie-nvlink-and-topology.html#三nvlink-与-nvswitch)。

### 2. vLLM 的 custom all-reduce

文件：`custom_all_reduce.py`（Python 一侧）和 `csrc/custom_all_reduce.cuh`（kernel）。走方案一。

**启动时**做三件事。

**1、探测能不能用。** 按顺序检查四项，任何一项不过，`self.disabled` 保持 `True`，打一条警告，之后每次调用它都答「不接」：

- 编出来的扩展库里有没有这组算子；
- 卡数在不在 `[2, 4, 6, 8, 16]` 里；
- 多于 2 张卡时是不是全互连；
- 卡之间 P2P 是否可用。

**2、分配共享缓冲区并交换句柄。**

```python title="vllm/distributed/device_communicators/custom_all_reduce.py：CustomAllreduce.create_shared_buffer（v0.35.0）"
pointer, handle = ops.allocate_shared_buffer_and_handle(size_in_bytes)

world_size = dist.get_world_size(group=group)
rank = dist.get_rank(group=group)
handles = [None] * world_size
dist.all_gather_object(handles, handle, group=group)

pointers: list[int] = []
for i, h in enumerate(handles):
    if i == rank:
        pointers.append(pointer)  # type: ignore
    else:
        pointers.append(ops.open_mem_handle(h))
return pointers
```

每个 rank 在自己卡上分配一块显存，拿到一个 [IPC 句柄](# "tip: CUDA 的进程间共享机制：一个进程把一块显存导出成句柄，另一个进程用句柄把同一块显存映射进自己的地址空间。")，然后所有 rank 交换句柄（用 CPU 上的进程组），再各自把别人的句柄打开。结束时每个 rank 手里有一张 `pointers` 表，第 i 项是「rank i 那块显存在我这个进程里的地址」。

**3、把这张表交给 C++ 一侧**（`ops.init_custom_ar`、`ops.register_buffer`）。

每个 rank 启动后常驻三块显存：

| 缓冲区 | 大小 | 放什么 |
|---|---|---|
| `meta_ptrs` | `ops.meta_size()` + `max_size` | 各 rank 之间互相等待用的同步信号，后面跟一段放中间结果的临时区 |
| `buffer_ptrs` | `max(max_size, 2 MiB, 16 MiB)` = 16 MiB | 数据缓冲区：不在 CUDA Graph 里时，输入先拷进这里，别的 rank 从这里读 |
| `rank_data` | 8 MiB | 记录「每次调用用到的各 rank 地址」的表 |

表：custom all-reduce 每个 rank 常驻的三块显存（v0.35.0 默认值）

**每次调用**：输入拷进自己的 `buffer_ptrs`（一次显存内拷贝），发起一个 kernel。kernel 等所有 rank 都到齐，然后读每个 rank 的缓冲区相加。kernel 有两个版本，在 C++ 里按卡数和字节数选：

```cpp title="csrc/custom_all_reduce.cuh：allreduce 里选 kernel 的宏（v0.35.0，节选，去掉了宏的续行符）"
if (world_size_ == 2) {
  KL(ngpus, cross_device_reduce_1stage);
} else if (fully_connected_) {
  if ((world_size_ <= 4 && bytes < 512 * 1024) ||
      (world_size_ <= 8 && bytes < 256 * 1024)) {
    KL(ngpus, cross_device_reduce_1stage);
  } else {
    KL(ngpus, cross_device_reduce_2stage);
  }
}
```

- 一阶段（`cross_device_reduce_1stage`）：每张卡把所有卡的整段数据读来相加，直接写自己的输出；
- 两阶段（`cross_device_reduce_2stage`）：和第三章的 `TwoShotAllReduce` 同构，每张卡先只算自己负责的那一段，结果放进临时区，再互相读对方的结果。

这里又是一层「看输入才能定」的选择，只是写在 C++ 里；调试时可以用环境变量 `VLLM_CUSTOM_ALLREDUCE_ALGO`（`1stage` / `oneshot` 或 `2stage` / `twoshot`）强制其中一个。同步信号怎样实现、两个 kernel 的内层怎样写，见[《推理侧的通信》的「看一看：custom all-reduce 的实现」一章](/inference-communication-custom-all-reduce-and-kv-transfer.html#三看一看custom-all-reduce-的实现)。

**接不接**：

```python title="vllm/distributed/device_communicators/custom_all_reduce.py：CustomAllreduce.should_custom_ar（v0.35.0）"
def should_custom_ar(self, inp: torch.Tensor):
    if self.disabled or self.mnnvl_only or self.world_size > 8:
        return False
    if inp.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return False
    inp_size = inp.numel() * inp.element_size()
    # custom allreduce requires input byte size to be multiples of 16
    if inp_size % 16 != 0:
        return False
    if not is_weak_contiguous(inp):
        return False
    # for 4 or more non NVLink-capable GPUs, custom allreduce provides
    # little performance improvement over NCCL.
    if self.world_size == 2 or self.fully_connected:
        # !ref ca-size
        return self.batch_invariant or inp_size < self.max_size
    return False
```

`max_size` 默认 `8192 * 1024`，即 8 MiB，[比较用小于号](#ca-size)。当 PyTorch 对称内存那个候选也可用时，构造函数把它和下面这张表取小：

| compute capability | 2 卡 | 4 卡 | 6 卡 | 8 卡 |
|---|---:|---:|---:|---:|
| 9.0 | 64 MiB | 32 MiB | 512 KiB | 256 KiB |
| 10.0 | 2 MiB | 2 MiB | 1 MiB | 1 MiB |
| 10.3 | 4 MiB | 4 MiB | 8 MiB | 4 MiB |
| 10.7 | 4 MiB | 4 MiB | 8 MiB | 4 MiB |

表：`CUSTOM_ALL_REDUCE_MAX_SIZES`：对称内存可用时 custom all-reduce 的上限（`all_reduce_utils.py`，v0.35.0）

**说明**：

- [compute capability](# "tip: NVIDIA 给每代 GPU 架构的编号。9.0 是 Hopper（H100、H200），10.x 是 Blackwell 一代；源码注释里 10.7 标的是 sm_107 (Rubin)。") 9.0 上，和 8 MiB 取小之后：2 卡、4 卡仍是 8 MiB，6 卡 512 KiB，8 卡 256 KiB。意思是卡多的时候，稍大一点的消息就让给对称内存；
- 「字节数是 16 的倍数」是 kernel 的要求：它把数据按 16 字节一组打包读写（`packed_t`）；
- 16 张卡时这个类仍会构造（给同文件里的 all-gather、reduce-scatter 用），但 all-reduce 不接。

### 3. PyTorch 的对称内存 all-reduce

文件：`symm_mem.py`。走方案二，kernel 在 PyTorch 里（`torch.ops.symm_mem.*`），vLLM 只写了一层封装。

**启动时**：每个 rank 用 `torch.distributed._symmetric_memory.empty` 分配一块 bf16 缓冲区，大小就是它的上限（下表），再 `rendezvous` 和别的 rank 对上。对上之后如果 `handle.multicast_ptr == 0`（没有多播），就标成不可用。

**每次调用**：

```python title="vllm/distributed/device_communicators/symm_mem.py：SymmMemCommunicator.all_reduce（v0.35.0，节选）"
self.buffer[: inp.numel()].copy_(inp.view(-1))
...
if use_multimem:
    torch.ops.symm_mem.multimem_all_reduce_(
        self.buffer[: inp.numel()], "sum", self.group.group_name
    )
else:
    torch.ops.symm_mem.two_shot_all_reduce_(
        self.buffer[: inp.numel()], "sum", self.group.group_name
    )
out.copy_(self.buffer[: inp.numel()].view(out.shape))
```

输入拷进对称缓冲区，原地规约，再拷出来。`multimem_all_reduce_` 用多播地址让交换机做加法；`two_shot_all_reduce_` 是两阶段的读对方显存。用哪个看卡数：`_WORLD_SIZES_MULTIMEM` 里 9.0 是 4、6、8 卡用多播，10.x 是 6、8 卡。

**接不接**（`should_use_symm_mem`）：dtype 必须是 bf16；字节数是 4 的倍数；字节数**不超过**上限（小于等于）。上限：

| compute capability | 2 卡 | 4 卡 | 6 卡 | 8 卡 |
|---|---:|---:|---:|---:|
| 9.0 | 64 MiB | 32 MiB | 64 MiB | 64 MiB |
| 10.0 | 8 MiB | 32 MiB | 128 MiB | 128 MiB |
| 10.3 | 4 MiB | 32 MiB | 32 MiB | 64 MiB |
| 10.7 | 4 MiB | 32 MiB | 32 MiB | 64 MiB |

表：`SYMM_MEM_ALL_REDUCE_MAX_SIZES`：PyTorch 对称内存 all-reduce 的上限，同时是它常驻缓冲区的大小（`all_reduce_utils.py`，v0.35.0）

和 custom all-reduce 相比，它多两次拷贝（进、出对称缓冲区），所以排在后面，接 custom 不接的那一段大消息。

### 4. NCCL：`pynccl` 与它的对称内存模式

文件：`pynccl.py`、`pynccl_wrapper.py`。走方案三。`PyNcclCommunicator` 用 `ctypes` 直接加载 `libnccl.so`，自己建 NCCL communicator，不经过 `torch.distributed`：

```python title="vllm/distributed/device_communicators/pynccl.py：PyNcclCommunicator.all_reduce（v0.35.0，节选）"
if out_tensor is None:
    out_tensor = torch.empty_like(in_tensor)

if stream is None:
    stream = current_stream()
self.nccl.ncclAllReduce(
    buffer_type(in_tensor.data_ptr()),
    buffer_type(out_tensor.data_ptr()),
    in_tensor.numel(),
    ncclDataTypeEnum.from_torch(in_tensor.dtype),
    ncclRedOpTypeEnum.from_torch(op),
    self._comm_for(stream),
    cudaStream_t(stream.cuda_stream),
)
return out_tensor
```

它没有 `should_*`：什么 dtype、什么大小都接，是判断链的最后一档。每次调用把当前的 CUDA stream 传给 NCCL，NCCL 的 kernel 就排在这条 stream 上。

NCCL 还有一个对称内存模式。设 `VLLM_USE_NCCL_SYMM_MEM=1`（默认关）后，vLLM 注册一个算子 `torch.ops.vllm.all_reduce_symmetric_with_copy`：在 NCCL 的对称内存池里分配输入、输出两个张量，把输入拷进去，再调同一个 `pynccl_comm.all_reduce`，输入输出都在注册过的对称内存里时，NCCL 可以选用它针对对称内存的 kernel。这条路要求 NCCL 版本不低于 2.27.3，并有自己的判断函数：

```python title="vllm/distributed/device_communicators/all_reduce_utils.py：should_nccl_symm_mem_allreduce（v0.35.0，节选）"
if world_size < NCCL_SYMM_MEM_ALL_REDUCE_CONFIG["min_world_size"]:
    return False

tensor_size = input_tensor.nbytes
custom_ar_range = NCCL_SYMM_MEM_ALL_REDUCE_CONFIG["custom_ar_preferred_ranges"].get(
    world_size
)

if custom_ar_range is not None:
    lower_bound, upper_bound = custom_ar_range
    # !ref nccl-hole
    return tensor_size <= lower_bound or tensor_size >= upper_bound
return world_size > NCCL_SYMM_MEM_ALL_REDUCE_CONFIG["always_use_above_world_size"]
```

配置表里 `min_world_size` 是 4，`custom_ar_preferred_ranges` 是 4 卡 (16 KiB, 512 KiB)、8 卡 (16 KiB, 128 KiB)。[这个判断在中间挖了一个洞](#nccl-hole)：小于等于 16 KiB 的和大于等于上界的归 NCCL 对称内存，中间那一段留给 custom all-reduce。依据是源码注释里记的 H100 和 GB200 基准：8 卡时 2K 到 16K 这一段 NCCL 对称内存快 1.35 到 1.48 倍，32K 到 64K custom all-reduce 赢，128K 到 1G NCCL 对称内存快 1.12 到 6.14 倍（出处：`all_reduce_utils.py` 第 96 至 108 行的注释）。

「按消息大小选」不一定是一个上限，可以是几段。

### 5. FlashInfer 的两种 all-reduce

**FlashInfer 的融合 all-reduce 工作区**（`flashinfer_all_reduce.py`）。FlashInfer 的通信模块本来是给「all-reduce 和后面的 RMSNorm 融成一个 kernel」准备的（第六章），vLLM 让它也能单独做 all-reduce：调用 `flashinfer_comm.allreduce_fusion`，模式传 `kAllReduce`。它有两个后端，由 `VLLM_FLASHINFER_ALLREDUCE_BACKEND` 选（默认 `auto`）：

- `mnnvl`（Multi-Node NVLink）：走方案二，要多播。`auto` 下单机优先用它，建不出工作区（没有 NVSwitch 多播）就退到 `trtllm`；跨机器时只有 Blackwell（compute capability 10.x）能用它；
- `trtllm`：走方案一，只支持单机。

**接不接**（`should_use_fi_ar`）：在 CUDA 上、连续、正好 2 维、dtype 是 fp16 / bf16 / fp32、每行字节数是 16 的倍数、总字节数不超过 `max_workspace_size`、token 数不超过由它折算出的 `max_num_tokens`，最后还要问工作区自己一句 `is_buffer_size_sufficient`。`max_workspace_size` 的默认值来自融合用的那张表：

| compute capability | 2 卡 | 4 卡 | 8 卡 | 16 卡 |
|---|---:|---:|---:|---:|
| 9.0 | 64 MiB | 2 MiB | 0.5 MiB | 不支持 |
| 10.0 | 64 MiB | 32 MiB | 1 MiB | 64 MiB |
| 10.3 | 64 MiB | 64 MiB | 4 MiB | 64 MiB |
| 10.7 | 64 MiB | 64 MiB | 2 MiB | 不支持 |

表：`FI_ALLREDUCE_FUSION_MAX_SIZE_MB`：FlashInfer all-reduce 的默认上限（`vllm/config/compilation.py`，v0.35.0）

`mnnvl` 后端在 10.0 和 10.3 的几种（卡数，节点数）组合上另有一张单独调过的表 `FI_MNNVL_ALLREDUCE_MAX_SIZE_MB`，查得到就用它。工作区是惰性创建的：第一次有输入通过前面所有检查时才建，建失败就把自己标成不可用，之后不再尝试。

**FlashInfer 的 PCIe IPC all-reduce**（`flashinfer_pcie_ipc_all_reduce.py`）。针对的是**只有 PCIe、没有 NVLink** 的单机上的小消息 all-reduce，走方案一。它默认不启用，要设 `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`。它的特别之处在初始化时机：

- 构造时只检查卡数（2、4、8）和是不是单机，不分配任何东西；
- 真正的初始化推迟到 `kernel_warmup`，在捕获 CUDA Graph 之前。那时才知道模型的隐藏维和 CUDA Graph 要捕获哪些 batch 大小，它按这些大小逐个调优（结果缓存到文件）并准备好；
- `should_use` 因此只接「2 维、第二维等于隐藏维、dtype 和模型一致、工作区认得这个形状」的输入。

它是一个把「每步才定」尽量往前挪的例子：形状的全集在启动末尾已知，就在那时把每个形状该怎么跑都定好。

### 6. ROCm 上的两种

**AITER 的 custom all-reduce**（`aiter_custom_all_reduce.py`）。[AITER](# "tip: AMD 的 AI 算子库（AI Tensor Engine for ROCm），给 AMD 显卡提供调优过的 kernel。") 自带一个同名的 `CustomAllreduce` 类，同样基于 IPC 缓冲区，方法名也和 vLLM 的一样。vLLM 的这个文件只是一层封装：`should_custom_ar` 先自己挡一道 dtype（fp32、fp16、bf16），再转给 AITER。它建成之后，vLLM 自己的 `CustomAllreduce` 就不再构造。默认的 IPC 缓冲区是 `8192 * 1024 * 8 * 2` 字节，即 128 MiB，能接的输入上限是一半，64 MiB。

**QuickReduce**（`quick_all_reduce.py`）。只在 MI300 系列上可用，走方案一，但多一步：**把数据量化后再传**。可选的档位是 `FP`（不量化）、`INT8`、`INT6`、`INT4`、`INT3`，由 `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION` 指定，默认 `NONE`，即不启用。量化之后要搬的字节少了，但压缩、解压有固定开销，而且结果有损，所以它的判断是「够大才接」：

```python title="vllm/distributed/device_communicators/quick_all_reduce.py：QuickAllReduce.should_quick_allreduce（v0.35.0，节选）"
min_size = self.qr_min_size
if min_size is None:
    min_size = self._QR_MIN_SIZE[(dtype, self.world_size)][
        self.qr_quant_level.value
    ]
return inp_size <= self.qr_max_size and inp_size >= min_size
```

`_QR_MIN_SIZE` 按（dtype，卡数）和量化档位给出下限，例如 fp16、2 卡、`INT4` 是 1 MB，bf16、4 卡、`INT8` 是 64 MB。这是一个**有下限**的候选，和前面几个只有上限的正好相反。

### 7. XPU、CPU 与基类

这三个不是 `CudaCommunicator` 里的候选，而是别的平台上顶替整个 `CudaCommunicator` 的类：

- `DeviceCommunicatorBase.all_reduce`（`base_device_communicator.py`）：直接调 `torch.distributed.all_reduce`，原地改写输入并返回。没有别的选择；
- `XpuCommunicator.all_reduce`（Intel GPU）：平时调 `torch.distributed.all_reduce`，由 PyTorch 的 XCCL 后端执行。只有打开 `VLLM_BATCH_INVARIANT` 时才自己做：不超过 4 MiB 的消息先 all-gather 再按 rank 顺序相加，更大的分段做；
- `CpuCommunicator.all_reduce`：在 x86、ARM、POWER、s390x 上，如果编出来的 CPU 扩展里有共享内存管理器（`torch.ops._C.init_shm_manager`），TP 和 PP 组的通信走 vLLM 自己的共享内存实现 `_CPUSHMDistributed`，否则走 `torch.distributed`。这个选择在构造时就定了。

### 8. 对比表

| 实现 | 数据通路 | 接的消息 | 硬件与拓扑条件 | 默认 |
|---|---|---|---|---|
| vLLM custom all-reduce | 读对方显存 | 小于上限（默认 8 MiB）<br/>fp32、fp16、bf16<br/>字节数是 16 的倍数 | 单机<br/>2 卡，或多卡全互连<br/>不超过 8 卡 | 开 |
| PyTorch 对称内存 | 交换机多播，或两阶段读对方显存 | 不超过上限（4 到 128 MiB）<br/>只接 bf16 | CUDA<br/>要有多播<br/>2、4、6、8 卡 | 开 |
| NCCL 对称内存 | NCCL 针对对称内存的 kernel | 4、8 卡时小段和大段，中间留给 custom<br/>超过 8 卡时全接 | 至少 4 卡<br/>NCCL 版本不低于 2.27.3 | 关 |
| pynccl | NCCL 的环、树 | 全接 | 能跑 NCCL 即可 | 开，垫底 |
| FlashInfer（`mnnvl` / `trtllm`） | 多播，或读对方显存 | 不超过上限（0.5 到 64 MiB）<br/>2 维<br/>每行字节数是 16 的倍数 | CUDA<br/>2、4、8、16 卡<br/>跨机器要 Blackwell | 开 |
| FlashInfer PCIe IPC | 读对方显存（经 PCIe） | 形状在启动时调优过的集合里<br/>bf16、fp16 | 单机<br/>2、4、8 卡 | 关 |
| AITER custom all-reduce | 读对方显存 | 不超过 64 MiB<br/>fp32、fp16、bf16 | ROCm，开了 AITER | 随 AITER |
| QuickReduce | 量化后读对方显存 | 在下限和上限之间<br/>fp16、bf16 | MI300 系列<br/>2、4、8 卡<br/>单机 | 关 |
| `torch.distributed.all_reduce` | 取决于后端 | 全接 | 无 | 兜底的兜底 |

表：vLLM v0.35.0 里 `CudaCommunicator` 可用的 all-reduce 实现

## 五、什么时候选哪种（all-reduce）

选择分两次做：启动时决定**建哪些候选**，每次调用时决定**用哪个候选**。

### 1. 启动时：建哪些候选

`GroupCoordinator`（每个并行组一个，TP 组的名字是 `tp:0`）在构造时向平台要 communicator 类，CUDA 和 ROCm 上是 `CudaCommunicator`。它的 `__init__` 做的事：

1. **只给 TP 组开**：组名冒号前面那段不是 `tp` 的（比如专家并行的组），custom、对称内存、FlashInfer 这些候选一律不建，all-reduce 只剩 pynccl（开了 `VLLM_USE_NCCL_SYMM_MEM` 时还有 NCCL 对称内存）；
2. 读开关，决定每个候选要不要建；
3. 逐个构造。每个候选的构造函数里做自己的能力探测，结果写进自己的 `disabled`；
4. 打一条日志，列出这个组实际可用的候选。

| 开关 | 默认 | 控制什么 |
|---|---|---|
| `ParallelConfig.disable_custom_all_reduce` | 不禁用 | vLLM custom all-reduce、AITER custom all-reduce、QuickReduce 三个一起 |
| `VLLM_ALLREDUCE_USE_SYMM_MEM` | 1 | PyTorch 对称内存 |
| `VLLM_ALLREDUCE_USE_FLASHINFER` | 1 | FlashInfer all-reduce |
| `VLLM_FLASHINFER_ALLREDUCE_BACKEND` | `auto` | FlashInfer 用 `mnnvl` 还是 `trtllm` |
| `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` | 0 | FlashInfer PCIe IPC |
| `VLLM_USE_NCCL_SYMM_MEM` | 0 | NCCL 对称内存 |
| `VLLM_DISABLE_PYNCCL` | 不禁用 | pynccl；禁用后落到 `torch.distributed` |
| `VLLM_ROCM_USE_AITER`、`VLLM_ROCM_USE_AITER_CUSTOM_AR` | 关、开 | 两个都开时用 AITER 的 custom all-reduce 顶替 vLLM 的 |
| `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION` | `NONE` | QuickReduce 的量化档位；`NONE` 即不启用 |
| `VLLM_SKIP_P2P_CHECK` | 1 | custom all-reduce 探测 P2P 时是直接信驱动的报告，还是起两个子进程实际读写一次 |
| `VLLM_BATCH_INVARIANT` | 0 | 打开后关掉所有加法顺序不固定的候选 |

表：影响 all-reduce 候选的开关（vLLM v0.35.0）

`VLLM_BATCH_INVARIANT` 对应第二章说的浮点加法顺序。源码里的注释写得很直接：`FlashInfer all-reduce does not provide a fixed reduction order`、`Neither AITER nor QuickReduce all-reduce has a fixed reduction order`。同一个请求，和不同的请求拼成一批时 T 不同，消息大小不同，走的实现不同，加法顺序就可能不同，输出的最后一位就可能不同。打开这个开关后，FlashInfer 两种、AITER、QuickReduce 都不建，PyTorch 对称内存建了也标成不可用，NCCL 对称内存的判断函数恒答「不接」；vLLM 的 custom all-reduce 还在，但 `should_custom_ar` 里[大小的判断被短路](#ca-size)，多大的消息都接（内部切成不超过 `max_size` 的块逐块做），不再按大小换实现。

### 2. 每次调用：判断链

```python title="vllm/distributed/device_communicators/cuda_communicator.py：CudaCommunicator.all_reduce（v0.35.0，节选）"
def all_reduce(self, input_):
    fi_ar_comm = self.fi_ar_comm
    # !ref chain-fi-ask +4
    use_fi_ar = (
        fi_ar_comm is not None
        and not fi_ar_comm.disabled
        and fi_ar_comm.should_use_fi_ar(input_)
    )

    if (
        self.pynccl_comm is not None
        and not use_fi_ar
        and should_nccl_symm_mem_allreduce(self.pynccl_comm.world_size, input_)
    ):
        out = torch.ops.vllm.all_reduce_symmetric_with_copy(input_)
        if out is not None:
            return out
    qr_comm = self.qr_comm
    if (
        qr_comm is not None
        and not qr_comm.disabled
        and qr_comm.should_quick_allreduce(input_)
    ):
        out = qr_comm.quick_all_reduce(input_)
        assert out is not None
        return out
    fi_pcie_ipc_ar_comm = self.fi_pcie_ipc_ar_comm
    if fi_pcie_ipc_ar_comm is not None and fi_pcie_ipc_ar_comm.should_use(input_):
        return fi_pcie_ipc_ar_comm.all_reduce(input_)
    # !ref chain-fi-run
    if use_fi_ar:
        assert fi_ar_comm is not None
        out = fi_ar_comm.all_reduce(input_)
        assert out is not None
        return out
    aiter_ar_comm = self.aiter_ar_comm
    if (
        self.use_aiter_allreduce
        and aiter_ar_comm is not None
        and not aiter_ar_comm.disabled
        and aiter_ar_comm.should_custom_ar(input_)
    ):
        out = aiter_ar_comm.custom_all_reduce(input_)
        assert out is not None
        return out
    ca_comm = self.ca_comm
    if (
        ca_comm is not None
        and not ca_comm.disabled
        and ca_comm.should_custom_ar(input_)
    ):
        out = ca_comm.custom_all_reduce(input_)
        assert out is not None
        return out
    ...
    symm_mem_comm = self.symm_mem_comm
    if symm_mem_comm is not None and symm_mem_comm.should_use_symm_mem(input_):
        out = symm_mem_comm.all_reduce(input_)
        assert out is not None
        return out
    pynccl_comm = self.pynccl_comm
    # !ref chain-torch +3
    if pynccl_comm is None or pynccl_comm.disabled:
        out = input_.clone()
        torch.distributed.all_reduce(out, group=self.device_group)
        return out
    assert pynccl_comm is not None
    out = pynccl_comm.all_reduce(input_)
    ...
    return out
```

节选省略的两处：custom all-reduce 之后有一个只在「ROCm 且开了 `VLLM_BATCH_INVARIANT`」时进入的分支，用固定顺序的实现做浮点 all-reduce；最后 `pynccl_comm.all_reduce` 返回 `None` 时再落到 `torch.distributed`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：CudaCommunicator.all_reduce 每次调用的判断链（vLLM v0.35.0）
flowchart TB
    IN["<b>一次 all-reduce</b><br/>• 输入张量：形状、dtype、字节数"]
    Q0["<b>先问 FlashInfer，记下答案</b><br/>• use_fi_ar = should_use_fi_ar(input)"]
    D1{"FlashInfer 不接，且 NCCL 对称内存接？"}
    D2{"QuickReduce 接？"}
    D3{"FlashInfer PCIe IPC 接？"}
    D4{"use_fi_ar 为真？"}
    D5{"AITER custom 接？"}
    D6{"vLLM custom 接？"}
    D7{"PyTorch 对称内存接？"}
    D8{"pynccl 可用？"}
    R1["NCCL 对称内存"]
    R2["QuickReduce"]
    R3["FlashInfer PCIe IPC"]
    R4["FlashInfer all-reduce"]
    R5["AITER custom all-reduce"]
    R6["vLLM custom all-reduce"]
    R7["PyTorch 对称内存"]
    R8["pynccl"]
    R9["torch.distributed.all_reduce"]
    IN --> Q0 --> D1
    D1 -- "是" --> R1
    D1 -- "否" --> D2
    D2 -- "是" --> R2
    D2 -- "否" --> D3
    D3 -- "是" --> R3
    D3 -- "否" --> D4
    D4 -- "是" --> R4
    D4 -- "否" --> D5
    D5 -- "是" --> R5
    D5 -- "否" --> D6
    D6 -- "是" --> R6
    D6 -- "否" --> D7
    D7 -- "是" --> R7
    D7 -- "否" --> D8
    D8 -- "是" --> R8
    D8 -- "否" --> R9
```

**说明**：

- FlashInfer [最先被问](#chain-fi-ask)，但[执行排在后面](#chain-fi-run)。提前问是为了让它的答案能挡住 NCCL 对称内存：FlashInfer 接的消息不交给 NCCL 对称内存。执行前还隔着 QuickReduce（只在 ROCm 上存在）和 PCIe IPC（默认不建）；
- 判断链里没有 `else`：每个候选要么 `return`，要么掉到下一个。一个候选在启动时探测失败（`disabled`）和它这一次不接（`should_*` 返回 `False`），对调用者来说效果相同；
- [pynccl 也不可用](#chain-torch)时落到 `torch.distributed.all_reduce`。源码注释说这通常只发生在测试里；
- 这条链的顺序和 `_log_all_reduce_backend_selection` 打的那条日志里的顺序不完全一样（日志把 `FLASHINFER_PCIE_IPC`、`FLASHINFER` 列在最前）。排查时以代码为准。

### 3. 各 `should_*` 的条件汇总

| 候选 | 判断函数 | 看输入的哪些属性 | 大小条件 |
|---|---|---|---|
| FlashInfer | `should_use_fi_ar` | 设备、连续性、维数、dtype、每行字节数、token 数 | 字节数 ≤ `max_workspace_size`，且工作区认为放得下 |
| NCCL 对称内存 | `should_nccl_symm_mem_allreduce` | 字节数 | 4、8 卡：≤ 下界或 ≥ 上界；超过 8 卡：恒真 |
| QuickReduce | `should_quick_allreduce` | dtype、字节数、连续性 | 下限 ≤ 字节数 ≤ 上限，且是 16 的倍数 |
| FlashInfer PCIe IPC | `should_use` | 设备、连续性、维数、第二维、dtype | 由工作区的 `supports` 回答 |
| AITER custom | `should_custom_ar` | dtype，其余交给 AITER | 交给 AITER |
| vLLM custom | `should_custom_ar` | dtype、字节数、连续性 | 字节数 < `max_size`，且是 16 的倍数 |
| PyTorch 对称内存 | `should_use_symm_mem` | dtype、字节数 | 字节数 ≤ `max_size`，且是 4 的倍数 |

表：`CudaCommunicator.all_reduce` 里各候选的判断函数（vLLM v0.35.0）

所有判断都只读元信息。没有一个要读张量里的数，也没有一个会发起 kernel（FlashInfer 第一次通过检查时会建工作区，那是一次性的）。

### 4. H100 上的判断表

把上面的数字代进一个具体场景：单机 H100（compute capability 9.0），卡都接在 NVSwitch 上，多播可用，所有开关取默认值，bf16，隐藏维 4096，不开编译（`--enforce-eager`，或消息超出了第六章融合的范围）。默认下建出来的候选是 FlashInfer、vLLM custom、PyTorch 对称内存、pynccl 四个。

| TP | FlashInfer | vLLM custom | PyTorch 对称内存 | pynccl |
|---:|---|---|---|---|
| 2 | S ≤ 64 MiB（T ≤ 8192） | FlashInfer 不接时，S < 8 MiB | FlashInfer 不接时，S ≤ 64 MiB<br/>两阶段 kernel | 其余 |
| 4 | S ≤ 2 MiB（T ≤ 256） | 2 MiB < S < 8 MiB | 8 MiB ≤ S ≤ 32 MiB<br/>多播 kernel | S > 32 MiB |
| 6 | 不支持 6 卡 | S < 512 KiB | 512 KiB ≤ S ≤ 64 MiB<br/>多播 kernel | S > 64 MiB |
| 8 | S ≤ 0.5 MiB（T ≤ 64） | FlashInfer 不接时，S < 256 KiB | 0.5 MiB < S ≤ 64 MiB<br/>多播 kernel | S > 64 MiB |

表：单机 H100、默认开关、bf16、隐藏维 4096 时各消息大小 S 落到哪个 all-reduce 实现（由 v0.35.0 源码里的上限推出）

**说明**：

- FlashInfer 一列是按 `max_workspace_size` 和 `max_num_tokens` 算的上界。它最后还要问工作区 `is_buffer_size_sufficient`，源码注释说 `mnnvl` 后端的缓冲区在三个槽之间轮换、每次调用只有约三分之一可用，所以实际接的范围可能比表里窄；被拒的那一段顺着链往后落；
- 用第二章的两个例子，TP = 4：64 个请求 decode（T = 64，512 KiB）走 FlashInfer；一步 prefill 8192 个 token（64 MiB）四个里前三个都不接，走 pynccl；
- 同一台机器把 FlashInfer 关掉（`VLLM_ALLREDUCE_USE_FLASHINFER=0`）：512 KiB 走 vLLM custom（一阶段还是两阶段由 C++ 再定：4 卡、不小于 512 KiB，走两阶段）；
- 没有 NVSwitch 的机器（比如只有两张卡用 NVLink 桥直连）：PyTorch 对称内存启动时发现没有多播，标成不可用；FlashInfer 的 `mnnvl` 建不出工作区，退到 `trtllm`。链上只剩 FlashInfer（`trtllm`）、vLLM custom、pynccl。

## 六、开编译时 all-reduce 与 RMSNorm 融成一个 kernel

> **all-reduce 的实现每步才能定，那编译器怎么能提前把它换掉？[^q2]**

### 1. 模式：all-reduce 后面总是跟着 RMSNorm

Llama 一层里，`o_proj` 的 all-reduce 之后是「加残差、RMSNorm」，`down_proj` 的 all-reduce 之后是下一层开头的「加残差、RMSNorm」。all-reduce 的 kernel 最后一步是把和写进输出，RMSNorm 的 kernel 第一步是把这个输出读回来。把两者合成一个 kernel，就省掉一次写、一次读和一次 kernel 发起。融合 kernel 为什么省、vLLM 的融合 pass 怎样在图上做替换，见[《GPU 执行：如何让每个 Token 算得更快？》的「编译期融合：开编译时由 pass 在图上换成融合 kernel」一节](/gpu-execution-kernels-and-graphs.html#4-编译期融合开编译时由-pass-在图上换成融合-kernel)。

### 2. 打开的条件

融合由 `PassConfig.fuse_allreduce_rms` 控制。默认优化级别 O2 和 O3 下它的值由一个函数算出来，O0、O1 下恒为关：

```python title="vllm/config/vllm.py：enable_allreduce_rms_fusion（v0.35.0，节选）"
# The fused all-reduce + RMSNorm path is not batch-invariant
if envs.VLLM_BATCH_INVARIANT:
    return False

if current_platform.is_rocm():
    from vllm._aiter_ops import rocm_aiter_ops

    return (
        rocm_aiter_ops.is_enabled() and cfg.parallel_config.tensor_parallel_size > 1
    )

return (
    cfg.parallel_config.tensor_parallel_size > 1
    and current_platform.is_cuda()
    and has_flashinfer()
    and (
        current_platform.is_device_capability_family(100)
        or current_platform.is_device_capability(90)
    )
)
```

CUDA 上：TP > 1、装了 FlashInfer、compute capability 是 9.0 或 10.x。ROCm 上：开了 AITER 且 TP > 1。满足时 `PostGradPassManager` 加入对应的 pass：CUDA 上是 `AllReduceFusionPass`，ROCm 上是 `RocmAiterAllReduceFusionPass`，两个都在 `vllm/compilation/passes/fusion/allreduce_rms_fusion.py` 里。

### 3. 换成什么

`AllReduceFusionPass` 登记了 8 个模式类：不带残差和带残差两种，各有普通 RMSNorm、Gemma 式 RMSNorm、后面再接静态 FP8 量化、后面再接 NVFP4 量化四个变体（NVFP4 的两个只在 10.x 上登记）。每个模式是一对函数，「替换前长什么样」和「换成什么」。带残差的普通版本：

```python title="vllm/compilation/passes/fusion/allreduce_rms_fusion.py：AllReduceFusedAddRMSNormPattern（v0.35.0，节选）"
def pattern(
    residual: torch.Tensor, input: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    allreduce_output = tensor_model_parallel_all_reduce(input)
    rms, residual = vllm.ir.ops.fused_add_rms_norm(
        allreduce_output, residual, weight, self.epsilon
    )
    return rms, residual

def replacement(
    residual: torch.Tensor, input: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    assert flashinfer_comm is not None, "FlashInfer must be enabled"
    allreduce = auto_functionalized(
        flashinfer_trtllm_fused_allreduce_norm,
        allreduce_in=input,
        residual=residual,
        norm_out=None,
        quant_out=None,
        scale_out=None,
        rms_gamma=weight,
        rms_eps=self.epsilon,
        pattern_code=flashinfer_comm.AllReduceFusionPattern.kARResidualRMSNorm,
        **self.allreduce_params.get_trtllm_fused_allreduce_kwargs(),
    )
    # allreduce_in, residual
    return allreduce[1], allreduce[2]
```

**说明**：

- 模式里的 `vllm.ir.ops.fused_add_rms_norm` 属于 vLLM IR。这一层上游已标为弃用，这里只需要知道它在图上代表「加残差再做 RMSNorm」这个节点；
- 替换后的算子 `flashinfer_trtllm_fused_allreduce_norm` 是 vLLM 注册的一个自定义算子，内部调 `flashinfer_comm.allreduce_fusion`，用的工作区和第四章 FlashInfer all-reduce 是**同一个**（`get_fi_ar_workspace`）；
- 替换之后，这一处的 all-reduce 不再经过 `CudaCommunicator.all_reduce`，第五章那条判断链对它不起作用。

### 4. 编译期怎样定下一个「每步才定」的东西

消息大小由 T 决定。开编译时 vLLM 不是只编译一份图，而是把 T 的取值范围切成几段（compile range），每段各编译一份。融合 pass 回答自己对哪些段生效：

```python title="vllm/compilation/passes/fusion/allreduce_rms_fusion.py：AllReduceFusionPass.is_applicable_for_range（v0.35.0）"
def is_applicable_for_range(self, compile_range: Range) -> bool:
    if self.disabled:
        logger.warning_once("AllReduce fusion pass is disabled.")
        return False
    return bool(compile_range.end <= self.max_token_num)
```

`max_token_num` 在 pass 构造时算好：`flashinfer_max_size(tp_size)` 除以（隐藏维 × 每个数的字节数），再和 `max_num_batched_tokens` 取小。`VllmConfig` 还会把这个数加进分段的端点里，保证有一段正好到它为止。H100、TP = 4、Llama 3 8B：2 MiB ÷ (4096 × 2) = 256。于是：

- T ≤ 256 的那些段：图里的「all-reduce + RMSNorm」被换成融合 kernel；
- T > 256 的段：pass 不生效，图里保留未替换的 `torch.ops.vllm.all_reduce` 节点，运行时照旧走第五章的判断链。

**每步才定的选择，在形状固定之后可以提前到编译期**：一份编译产物只服务一段 T，这段里消息大小的范围已知，选择就能在编译这一份时定下。代价是从「一条链」变成「几份图」。

这条路里仍然留着一处每次调用的判断。`trtllm` 后端下，自定义算子每次执行时按当前张量的字节数和 `_FI_ALLREDUCE_ONE_SHOT_MAX_SIZES_MB` 决定 `use_oneshot`（9.0 上 2 卡 32 MiB、4 卡 2 MiB、8 卡 0.5 MiB）；`mnnvl` 后端下传 `None`，让 FlashInfer 自己定。

## 七、把一种新的 all-reduce 接进 vLLM

### 1. 树内：给 `CudaCommunicator` 加一个候选

一个候选是一个普通的类，不需要继承什么。照现有几个的样子，要写四样：

**1、`__init__(self, group, device)`：能力探测。** 第一行 `self.disabled = True`，之后每通过一项检查往下走，全部通过才置 `False`。要检查的通常有：

- 库或扩展算子在不在；
- 平台对不对；
- 卡数在不在支持的集合里；
- 是不是单机（`in_the_same_node_as`）；
- 卡之间的连接够不够（`current_platform.is_fully_connected`，或 `get_symmetric_memory_topology`）。

每个 rank 都会各自构造一次，探测结果必须在所有 rank 上一致。只有本 rank 能知道的条件，要像 `custom_all_reduce.py` 的 `_all_ranks_true` 那样用一次 CPU 上的 all-reduce 取最小值，让所有 rank 得到同一个结论。探测通过后分配缓冲区、和别的 rank 交换地址。

**2、`should_use(self, inp) -> bool`：这个输入接不接。** 每次调用都会被问，要求：

- 第一句判断 `self.disabled`；
- 只读元信息（`dtype`、`shape`、`nbytes`、连续性），不读数据，不发起 kernel；
- 所有 rank 对同一次调用必须给出相同答案。同一次 all-reduce 里各 rank 的输入形状、dtype 相同，所以只依赖这些就是安全的；依赖本 rank 独有的状态就会出现一个 rank 走这个实现、另一个走那个，直接挂死。

**3、`all_reduce(self, inp) -> Tensor`：执行。** 返回一个**新**张量，不改输入。`GroupCoordinator.all_reduce` 的文档字符串解释了原因：CUDA、ROCm、XPU 上 all-reduce 被包成自定义算子 `torch.ops.vllm.all_reduce`（为了让编译器的图里能有它），而 PyTorch 的自定义算子不支持既修改参数又返回新张量，所以统一成非原地。

**4、（可选）`capture(self)`：CUDA Graph 捕获期间的上下文管理器。** 如果实现在图里和图外的行为不同（比如 custom all-reduce 在图里直接登记输入的地址、省掉那次拷贝），或者对 CUDA stream 有要求（比如 PCIe IPC 要在捕获前后把工作区绑到捕获用的 stream 上），就写这个方法。

接入点有四处：

| 位置 | 做什么 |
|---|---|
| `vllm/envs.py` | 加一个开关。实现还不成熟时默认关（PCIe IPC 的做法） |
| `CudaCommunicator.__init__` | 在 `tp` 组分支里读开关；加法顺序不固定的要再与上 `not envs.VLLM_BATCH_INVARIANT`；`world_size > 1` 时构造，存成一个属性 |
| `CudaCommunicator._log_all_reduce_backend_selection` | 把名字加进两个列表，启动日志才会显示它 |
| `CudaCommunicator.all_reduce` | 在链上找位置插一段 `if`。范围窄、范围内最快的往前放 |

表：给 `CudaCommunicator` 加一个 all-reduce 候选要改的四处（vLLM v0.35.0）

写了 `capture` 的，还要在 `GroupCoordinator.graph_capture`（`parallel_state.py`）里把它加进那组上下文。需要模型隐藏维、CUDA Graph 捕获大小这些启动末尾才有的信息的，像 PCIe IPC 那样在 `vllm/model_executor/warmup/kernel_warmup.py` 里加一步延后初始化，初始化完成前 `should_use` 一直答「不接」。

位置怎么定：新候选的范围如果和已有的重叠，重叠那一段给谁，要有基准数据。`NCCL_SYMM_MEM_ALL_REDUCE_CONFIG` 上方那段注释是一个可以照抄的格式：哪种卡、几张卡、哪一段谁赢多少。

### 2. 树外：换掉整个 communicator

不在 vLLM 仓库里的硬件平台（[树外平台](# "tip: out-of-tree，简称 OOT：以插件形式提供、代码不在 vLLM 主仓库里的硬件平台。")）不改 `CudaCommunicator`，而是提供自己的 communicator 类。入口是平台类的一个方法，返回类的完整路径字符串：

```python title="vllm/platforms/interface.py：Platform.get_device_communicator_cls（v0.35.0）"
@classmethod
def get_device_communicator_cls(cls) -> str:
    """Get device specific communicator class for distributed communication."""
    return "vllm.distributed.device_communicators.base_device_communicator.DeviceCommunicatorBase"  # noqa
```

`GroupCoordinator` 构造时按这个字符串找到类并实例化：

```python title="vllm/distributed/parallel_state.py：GroupCoordinator.__init__（v0.35.0，节选）"
if use_device_communicator and self.world_size > 1:
    device_comm_cls = resolve_obj_by_qualname(
        current_platform.get_device_communicator_cls()
    )
    self.device_communicator = device_comm_cls(
        cpu_group=self.cpu_group,
        device=self.device,
        device_group=self.device_group,
        unique_name=self.unique_name,
        use_all2all=use_all2all,
    )
```

树外平台要做的：

1. 写一个 `DeviceCommunicatorBase` 的子类，构造函数接受上面这五个关键字参数；
2. 覆盖 `all_reduce(self, input_)`。里面要不要再分几个候选、要不要按大小选，由自己决定；基类的默认实现是直接调 `torch.distributed.all_reduce`，不覆盖也能跑；
3. 在自己的 `Platform` 子类里覆盖 `get_device_communicator_cls`，返回这个类的路径；
4. 想让 all-reduce 以自定义算子的形式出现在编译图里（融合 pass 才匹配得到），再覆盖 `use_custom_op_collectives` 返回 `True`；基类默认 `False`，这时 `GroupCoordinator.all_reduce` 直接调 communicator。

一个限制：`GroupCoordinator.graph_capture` 里断言 communicator 是 `CudaCommunicator` 或 `XpuCommunicator`，并读它的 `ca_comm` 属性。树外平台如果要走 vLLM 的 CUDA Graph 捕获路径，这里过不去；源码注释写的是「only cuda/rocm uses this function」。

## 八、每次调用才选的代价与 CUDA Graph

### 1. 两级结构

all-reduce 的选择是**两级**：启动时把「这台机器上永远不可能用」的候选排除掉，存成每个候选的 `disabled`；每次调用在剩下的里面按输入选。能在启动时排除的尽量在启动时排除，留到每次调用的只有真正依赖输入的那一小部分。

### 2. 代价

**1、每次调用多几次判断。** all-reduce 每次调用要过若干个 `should_*`，每个是几次 Python 属性访问和比较；Llama 3 8B 每步 65 次 all-reduce。这些判断都不碰 GPU，但它们在 Python 里，排在每一步的 CPU 时间里。

**2、所有候选都要常驻。** 启动时不知道之后会遇到多大的消息，所以每个可能用到的候选都要把缓冲区建好。H100、TP = 4、默认开关下每个 rank：

- custom all-reduce：数据缓冲区 16 MiB、`rank_data` 8 MiB，再加同步区和 8 MiB 的临时区；多播可用时，同一个类还给 all-gather 和 reduce-scatter 预留一块 16 MiB × 6 = 96 MiB 的对称内存；
- PyTorch 对称内存：32 MiB；
- FlashInfer：一个按 `max_token_num` 定大小的工作区；
- NCCL：communicator 和它的通道缓冲区。

显存不算多，但启动时间里有它们各自的探测、交换句柄、（FlashInfer PCIe IPC 的）调优。

**3、结果可能随 batch 的组成而变。** 同一个请求和不同的请求拼批，T 不同，all-reduce 走的实现不同，浮点加法顺序不同，隐藏状态的末位可能不同。需要「同一个请求不管和谁拼批，输出都一样」时，用 `VLLM_BATCH_INVARIANT=1` 把顺序不固定的候选全部关掉。

**4、测试矩阵变大。** 每个候选都要测，候选之间的边界（正好等于上限的消息、混合批）也要测。

### 3. 和 CUDA Graph、编译的配合

**all-reduce 在图内，判断在捕获时固定。** all-reduce 在 `forward` 里面。捕获一张图时，Python 代码完整执行一遍，`CudaCommunicator.all_reduce` 的判断链走一遍，被选中的那个实现发起的 kernel 被录进图里。之后重放这张图时，Python 不再执行，判断链也就不再走，每次重放用的都是捕获时选中的实现。CUDA Graph 的原理见[《GPU 执行：如何让每个 Token 算得更快？》的「CUDA Graph：静态执行图捕获与重放」一节](/gpu-execution-kernels-and-graphs.html#2-cuda-graph静态执行图捕获与重放)。

这样做不出错，是因为 vLLM 对每个要捕获的 batch 大小各捕获一张图，运行时把 T 补齐到最近的一个大小再重放。一张图对应一个固定的 T，也就对应一个固定的消息大小，捕获时的选择对这张图的每次重放都成立。几处源码印证了这一点：

- `AiterCustomAllreduce.use_1stage_fused_ar_rms` 的文档字符串结尾：`Capture-static: depends only on shape, dtype, TP size and topology`；
- FlashInfer PCIe IPC 的初始化注释：`Setup is deferred until kernel_warmup, where the model hidden size and exact CUDA Graph buckets are known`；
- `CustomAllreduce.custom_all_reduce` 里按 `_IS_CAPTURING` 分叉：捕获时不拷贝输入，而是把输入的地址登记给别的 rank（捕获结束时 `register_graph_buffers` 统一交换）。

由此得到对 `should_*` 的一条约束：**答案只能依赖捕获时就确定的东西**（形状、dtype、卡数、拓扑）。依赖张量内容或者某个会随时间变的状态，捕获时的答案在重放时就不成立了。通信和 CUDA Graph 的细节见[《推理侧的通信》的「CUDA Graph 与通信」一章](/inference-communication-custom-all-reduce-and-kv-transfer.html#五cuda-graph-与通信)。

**开编译时，一部分选择提前到编译期。** 第六章的融合 pass 按 token 数范围决定换不换，一个范围一份图。

三种情况放在一起：

| 运行方式 | all-reduce 的选择什么时候做 | 做几次 |
|---|---|---|
| 不捕获、不编译（eager） | 每次调用 | 每步 65 次（Llama 3 8B） |
| CUDA Graph | 捕获每张图时 | 每个捕获大小、每个 all-reduce 位置各一次 |
| 编译 + 融合 | 编译每个 token 数范围时决定换不换；没换的同上 | 每个范围一次 |

表：三种运行方式下 all-reduce 的选择发生在什么时候

「每步才定」在图和编译下变成了「每种形状定一次」。本质没变：依据仍然是输入的形状，只是形状的取值被离散成了有限个。

## 九、把 all-reduce 拆成 reduce-scatter 与 all-gather

> **all-reduce 已经能按消息大小挑最快的实现，为什么还要把它拆成两半？[^q3]**

### 1. 序列并行：行并行层之后不再 all-reduce

第二章的 Llama 一层里，`o_proj` 的 all-reduce 之后是「加残差、RMSNorm」，然后进 `gate_up_proj`。all-reduce 结束时每张卡手里都是完整的 `[T, hidden]`，于是每张卡都对全部 T 个 token 做一遍同样的加残差和 RMSNorm：n 张卡把同一件事做了 n 遍，这一段的激活也存了 n 份。

**序列并行**（sequence parallelism，简称 SP）把这一段沿 token 维切开，用到两个集合通信：

- **reduce-scatter**：各卡的张量逐元素相加，再沿第 0 维（token 维）切成 n 段，rank r 只拿第 r 段的和；
- **all-gather**：每个 rank 拿出自己那一段，所有 rank 都得到按 rank 顺序拼起来的完整张量。

一层里的通信于是变成下面这样：

| 位置 | 只有张量并行 | 张量并行 + 序列并行 |
|---|---|---|
| `o_proj`、`down_proj` 之后 | all-reduce，每卡得到 `[T, hidden]` | reduce-scatter，每卡得到 `[T/n, hidden]` |
| 加残差、RMSNorm | 每卡对 T 个 token 做 | 每卡只对自己的 T/n 个 token 做 |
| `qkv_proj`、`gate_up_proj` 之前 | 不通信，输入本来就完整 | all-gather，拼回 `[T, hidden]` |
| 每层的集合通信 | 2 次 all-reduce | 2 次 reduce-scatter + 2 次 all-gather |

表：只有张量并行和加上序列并行时一层里的通信

vLLM 源码里有两段注释把这件事说得很直接。MiniMax-M3 的 `_use_sequence_parallel`：`attention all-gathers its input and reduce-scatters its output, replacing the two all-reduces per layer`；Kimi-K3 的 `KimiMLP`：`The reduce-scatter sums across TP and restores the sequence sharding in one collective`。

搬的字节数没有变多：all-reduce 本来就可以分解成 reduce-scatter 加 all-gather，ring all-reduce 就是这样做的，两半各自每个 rank 收发 $$\frac{n-1}{n}S$$ 字节，见[《集合通信原语与代价模型》的「组合与对偶」一节](/collective-communication-primitives-and-cost-model.html#2-组合与对偶)。序列并行最早是训练里为了省激活显存提出的，训练侧的推导见[《并行策略全景》的「张量并行与序列并行」一章](/parallelism-strategies-which-state-to-shard.html#三张量并行与序列并行)。

### 2. 手算：两张卡、四个 token

为了能手算，隐藏维取 1：每张卡手里是 4 个 token 各一个数的部分和。

| | token 0 | token 1 | token 2 | token 3 |
|---|---:|---:|---:|---:|
| rank 0 的部分和 | 1 | 2 | 3 | 4 |
| rank 1 的部分和 | 10 | 20 | 30 | 40 |
| all-reduce 之后（两张卡相同） | 11 | 22 | 33 | 44 |
| reduce-scatter 之后，rank 0 | 1 + 10 = 11 | 2 + 20 = 22 | | |
| reduce-scatter 之后，rank 1 | | | 3 + 30 = 33 | 4 + 40 = 44 |
| 再 all-gather（两张卡相同） | 11 | 22 | 33 | 44 |

表：两张卡上 all-reduce 与 reduce-scatter + all-gather 的结果

reduce-scatter 之后每张卡只有 2 个 token 的完整结果，加残差、RMSNorm 在这一步做；all-gather 之后和 all-reduce 的结果一样。

还是用张量列表模拟多张卡：

```python title="reduce-scatter、all-gather 与 all-reduce（PyTorch，CPU）"
def all_reduce(ranks):
    total = torch.zeros_like(ranks[0])
    for t in ranks:
        total = total + t
    return [total.clone() for _ in ranks]

def reduce_scatter(ranks):
    """沿第 0 维切成 n 段，rank r 只拿到第 r 段的和。"""
    n = len(ranks)
    return [sum(t.chunk(n, dim=0)[r] for t in ranks) for r in range(n)]

def all_gather(shards):
    """每个 rank 拿到所有 rank 的段按 rank 顺序拼起来的结果。"""
    full = torch.cat(shards, dim=0)
    return [full.clone() for _ in shards]

ranks = [torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([10.0, 20.0, 30.0, 40.0])]
rs = reduce_scatter(ranks)
ag = all_gather(rs)
print([t.tolist() for t in rs])
print([t.tolist() for t in ag])
print(all(torch.equal(a, b) for a, b in zip(ag, all_reduce(ranks))))

ranks = [torch.randn(8, 6) for _ in range(4)]
ag = all_gather(reduce_scatter(ranks))
ar = all_reduce(ranks)
print(max(float((a - b).abs().max()) for a, b in zip(ag, ar)))
```

```text title="rs_ag_overlap.py 的输出（PyTorch 2.2.2，CPU；节选「第九章第 2 节」两段）"
[[11.0, 22.0], [33.0, 44.0]]
[[11.0, 22.0, 33.0, 44.0], [11.0, 22.0, 33.0, 44.0]]
True
0.0
```

前三行是上面的手算；第四行是 4 张卡、每张 `[8, 6]` 的随机张量，拆开做和直接 all-reduce 的最大差是 0。这里两种做法都按 rank 0、1、2、3 的顺序相加，所以逐位相同；真实实现里两种做法的加法顺序不一定相同，结果可能差末位（第二章第 2 节）。

### 3. 拆开以后为什么能和 GEMM 重叠

拆开之后，每一块数据的去向只有一张卡：

- reduce-scatter 紧跟在行并行 GEMM 之后。rank d 要的那一段，只依赖 GEMM 输出里属于 d 的那几行 token。所以 GEMM 可以按目的地分块算：先算发给 rank 1 的那几行，算完就开始传，同时算发给 rank 2 的；自己那一块最后算，不用传；
- all-gather 紧挨在列并行 GEMM 之前。GEMM 输出里第 s 段 token 的结果，只依赖第 s 段输入。所以可以先乘自己手里那一段，同时收别人的段，收到一段乘一段。

![行并行 GEMM 与 reduce-scatter 的三种排法：不重叠、分块流水、单 kernel 融合（TP = 4，rank 0，示意）](/img/in-post/communication-operators-all-reduce-and-overlap-timeline.svg)

**说明**：

1. **不重叠**：通信要等整块 GEMM 写完才开始，这一层的时间是两者之和；
2. **分块流水**：GEMM 切成 4 块，按「发给 rank 1、2、3，最后本卡」的顺序算。第 1 块算完就在另一条 stream 上传，和第 2 块的计算同时进行；最后把收到的 3 个部分和与本卡那块相加。暴露在外的只剩第一块计算和最后的求和。PyTorch 的 `fused_matmul_reduce_scatter`、Transformer Engine 的 `pipeline` 是这种（第十章）；
3. **单 kernel 融合**：不切成几次 GEMM，而是在一个 kernel 里，GEMM 每写完一个 128 × 128 的输出块（tile），同一个 kernel 里专门负责通信的几个 [warp](# "tip: GPU 上 32 个线程一组、同步执行的单位。一个线程块（CTA）由若干个 warp 组成，不同的 warp 可以分工做不同的事。") 就去规约它。vLLM 的 `GemmRsAr` 是这种（第十章）；
4. 竖虚线是各自的结束时刻。三种排法搬的字节数相同，省下的是「通信等计算」的那段时间；块切得越小，每块 GEMM 越难占满 GPU，所以分块只对足够大的 GEMM 划算。

不拆也能分块：把 GEMM 按 token 切块、每块各做一次 all-reduce，vLLM 的 `GemmRsAr` 就有一个 all-reduce 模式（第十章）。区别在结果：all-reduce 要求每张卡最后都有完整的一份，reduce-scatter 每块只送一个地方。训练框架的通信重叠都要求先开序列并行，Megatron-LM 把这一条写成了参数检查（第十章）。

### 4. 最小实现：分块 GEMM + 逐块发送

先看 GEMM 后接 reduce-scatter。每张卡手里是输入的一段 `xs[r]`（`[T, K/n]`）和权重对应的列 `Ws[r]`（`[N, K/n]`），第二章的行并行切法：

```python title="行并行 GEMM 后接 reduce-scatter，按目的地分块（PyTorch，CPU）"
def matmul_reduce_scatter_pipelined(xs, Ws, log):
    n = len(xs)
    out = [None] * n
    inbox = [[] for _ in range(n)]                 # inbox[dst]：dst 收到的部分和
    for step in range(1, n + 1):
        for r in range(n):
            # !ref rs-dst
            dst = (r + step) % n                   # step = n 时 dst = r，自己那块最后算
            # !ref rs-rows
            rows = xs[r].chunk(n, dim=0)[dst]      # 只算 dst 负责的那几行 token
            part = F.linear(rows, Ws[r])
            where = "留在本卡" if dst == r else f"发给 rank {dst}"
            log.append(f"step {step}: rank {r} 算第 {dst} 块，{where}")
            inbox[dst].append(part)
    for r in range(n):
        # !ref rs-sum
        out[r] = sum(inbox[r])
    return out

n, T, K, N = 2, 4, 4, 2
x = torch.randn(T, K)
W = torch.randn(N, K)
xs, Ws = x.chunk(n, dim=-1), W.chunk(n, dim=-1)
log = []
out = matmul_reduce_scatter_pipelined(xs, Ws, log)
print("\n".join(log))
ref = F.linear(x, W).chunk(n, dim=0)
print([round(float((o - r).abs().max()), 7) for o, r in zip(out, ref)])
```

```text title="rs_ag_overlap.py 的输出（PyTorch 2.2.2，CPU；节选「第九章第 4 节：分块 GEMM + reduce-scatter」一段）"
step 1: rank 0 算第 1 块，发给 rank 1
step 1: rank 1 算第 0 块，发给 rank 0
step 2: rank 0 算第 0 块，留在本卡
step 2: rank 1 算第 1 块，留在本卡
[0.0, 5e-07]
```

**说明**：

- [第 `step` 步算发给 rank `r + step` 的块](#rs-dst)：每一步里各张卡的目的地互不相同，不会有两张卡同时往一张卡里写；`step = n` 时目的地是自己；
- [只算目的地负责的那几行](#rs-rows)：一次 `[T, K/n] × [K/n, N]` 的 GEMM 变成 n 次 `[T/n, K/n] × [K/n, N]`。在真实 GPU 上，第 `step` 块算完就交给另一条 stream 去传，同时算第 `step + 1` 块；
- [收齐 n 个部分和再相加](#rs-sum)：每张卡最后得到自己负责的那 T/n 个 token 的完整结果，和「先整块 GEMM、再 reduce-scatter」的结果一样。最后一行是和不切分的 `F.linear(x, W)` 对应那一段的最大差，`5e-07` 来自浮点加法顺序：这里先在每张卡上沿 K 的一半累加，再把两半相加。

all-gather 后接列并行 GEMM 是反方向。每张卡手里是自己那段 token 的完整激活 `shards[r]`（`[T/n, K]`）和权重的一段输出行 `W_cols[r]`（`[N/n, K]`）：

```python title="all-gather 后接列并行 GEMM，先乘自己的段（PyTorch，CPU）"
def all_gather_matmul_pipelined(shards, W_cols, log):
    n = len(shards)
    out = []
    for r in range(n):
        pieces = [None] * n
        for step in range(n):
            # !ref ag-src
            src = (r + step) % n                   # step 0 是自己的段，不用等通信
            pieces[src] = F.linear(shards[src], W_cols[r])
            log.append(f"rank {r} step {step}: 乘 rank {src} 的段")
        out.append(torch.cat(pieces, dim=0))
    return out

W2 = torch.randn(N * n, K)
shards = x.chunk(n, dim=0)
log = []
out = all_gather_matmul_pipelined(shards, W2.chunk(n, dim=0), log)
print("\n".join(log))
ref = F.linear(x, W2).chunk(n, dim=-1)
print([round(float((o - r).abs().max()), 7) for o, r in zip(out, ref)])
```

```text title="rs_ag_overlap.py 的输出（PyTorch 2.2.2，CPU；节选「第九章第 4 节：all-gather + 分块 GEMM」一段）"
rank 0 step 0: 乘 rank 0 的段
rank 0 step 1: 乘 rank 1 的段
rank 1 step 0: 乘 rank 1 的段
rank 1 step 1: 乘 rank 0 的段
[1e-07, 1e-07]
```

[第 0 步乘的是自己的段](#ag-src)，这一块不用等任何通信；之后每一步乘的那一段，在前一步计算的同时已经从别的卡传过来。每张卡最后得到所有 token、自己那几列输出，和「先 all-gather、再整块 GEMM」一样；最大差 `1e-07` 同样来自分块后的加法顺序。

这两个函数只验证了「这样排，结果不变」。真正的时间收益要在 GPU 上用两条 stream（或一个 kernel 里的两组 warp）才有，CPU 上的这段代码没有测时间。

## 十、通信与 GEMM 重叠的现有实现、选择与接入

### 1. 三种做法

| 做法 | 计算和通信怎样交错 | 解决了什么 | 没解决什么 | 谁这样做 |
|---|---|---|---|---|
| 方案一：分解成几次小 GEMM，两条 stream 交替 | 一次 GEMM 拆成 n 次，每次的结果写进对称内存或通信缓冲区，另一条 stream 上逐块传 | 不用改 GEMM kernel，现成的 cuBLAS 就能用 | 每块 GEMM 变小，可能占不满 GPU；块之间要同步；通信 kernel 也占 [SM](# "tip: Streaming Multiprocessor，GPU 上执行线程块的计算单元。通信 kernel 占用的 SM 就不能再给 GEMM 用。") | PyTorch `fused_matmul_reduce_scatter`、`fused_all_gather_matmul` 的默认路径<br/>Transformer Engine 的 `pipeline`、`ring_exchange` |
| 方案二：一个 kernel 里按 tile 交错 | GEMM 每写完一个 tile 就置一个标志，同一个 kernel 里的通信 warp 看到标志就规约这个 tile | 没有块之间的同步和额外的 kernel 发起；GEMM 不用切小 | 要手写整个 GEMM kernel，绑死一代硬件（这里是 Blackwell）和交换机多播 | vLLM `GemmRsAr` |
| 方案三：GEMM kernel 按信号读输入 | 通信在另一条 stream 上把别的卡的段拷进来，每到一段置一个信号；GEMM kernel 按信号逐段读 | GEMM 仍是一个 kernel，不切小 | 只用于 all-gather 在前的一侧；PyTorch 里只在一个窄的 M 范围内启用 | PyTorch `_async_input_mm` |

表：通信与 GEMM 重叠的三种做法

三种做法要求的硬件条件一种比一种多，适用范围一种比一种窄，这和第四章 all-reduce 的三类数据通路是同一个规律。

### 2. PyTorch v2.14.0 的对称内存算子

PyTorch 在 `torch/distributed/_symmetric_memory/__init__.py` 里注册了一组 `torch.ops.symm_mem.*` 算子，其中两个就是第九章那两个最小实现的真实版本：

```python title="torch/distributed/_symmetric_memory/__init__.py：两个融合算子的签名（PyTorch v2.14.0，节选）"
lib.define(
    "fused_all_gather_matmul("
    "Tensor A, Tensor[] Bs, int gather_dim, str group_name, *, bool return_A = True) -> (Tensor?, Tensor[])",
    tags=[torch._C.Tag.needs_fixed_stride_order],
)
lib.define(
    "fused_matmul_reduce_scatter(Tensor A, Tensor B, str reduce_op, int scatter_dim, str group_name) -> Tensor",
    tags=[torch._C.Tag.needs_fixed_stride_order],
)
```

**`fused_matmul_reduce_scatter`** 算的是 `reduce_scatter(A @ B)`，CUDA 实现最后落到 `_pipelined_produce_and_all2all`：

```python title="torch/distributed/_symmetric_memory/__init__.py：_pipelined_produce_and_all2all（PyTorch v2.14.0，节选，去掉了长注释）"
for step in range(1, group_size):
    remote_rank = (rank - step) % group_size
    if step % 2 == 0:
        stream = torch.accelerator.current_stream()
        p2p_buf = local_p2p_buf_1
        remote_p2p_buf = get_p2p_buf(remote_rank, 1)
    else:
        stream = backend_stream
        p2p_buf = local_p2p_buf_0
        remote_p2p_buf = get_p2p_buf(remote_rank, 0)
    with stream:
        if step == 2 and torch.cuda.is_available():
            torch.cuda._sleep(100)
        # !ref pt-produce
        chunk_producer((rank + step) % group_size, p2p_buf)
        symm_mem.barrier(channel=step % 2)
        # !ref pt-pull
        out_chunks[remote_rank].copy_(remote_p2p_buf)
        # The local P2P buffer can only be overwritten by the next
        # chunk_producer after all peers have finished reading from it.
        symm_mem.barrier(channel=step % 2)
...
# !ref pt-own
chunk_producer(rank, out_chunks[rank])
```

**说明**：

- [第 `step` 步算发给 rank `rank + step` 的块](#pt-produce)，[自己的块最后算](#pt-own)，和第九章的 `matmul_reduce_scatter_pipelined` 顺序相同；`chunk_producer` 就是对 A 的一段做一次 `mm`；
- 每张卡在对称内存里有两块 p2p 缓冲区，奇数步写第 0 块、偶数步写第 1 块，两条 stream 交替用。一块正被别的卡读的时候，另一条 stream 已经可以往另一块里算下一块；
- 数据是**拉**过来的：barrier 之后，[每张卡从 rank − step 的缓冲区里把发给自己的那块拷走](#pt-pull)。全部拷完，再由 `reduce_partials` 把 n 个部分和相加；
- `torch.cuda._sleep(100)` 是为了让两条 stream 上的 GEMM 在每张卡上按同样的顺序被调度。源码注释解释：CUDA 没有 API 控制两条独立 stream 上 kernel 的调度顺序，各卡顺序不一致时，barrier 会让所有卡都等最慢的那一个。

**`fused_all_gather_matmul`** 算的是 `all_gather(A_shard) @ B`。它的 CUDA 实现又是一次按输入选实现：

```python title="torch/distributed/_symmetric_memory/__init__.py：_fused_all_gather_matmul（PyTorch v2.14.0，节选）"
if _should_use_fused_all_gather_matmul_native(A_shard, Bs, gather_dim, group_name):
    group = c10d._resolve_process_group(group_name)
    leading_dims = list(A_shard.shape[:-1])
    leading_dims[0] *= group.size()
    A, out = _fused_all_gather_matmul_native(
        A_shard.flatten(0, -2), Bs[0], group_name
    )
    return A.view(*leading_dims, -1), [out.view(*leading_dims, -1)]

if _should_use_multimem_all_gather_matmul(
    A_shard, gather_dim, group_name, return_A
):
    return None, _multimem_all_gather_matmul(A_shard, Bs, group_name)

with torch.profiler.record_function("fused_all_gather_matmul"):
    return _fused_all_gather_matmul_impl(
        ...
    )
```

| 路径 | 条件（全局 M = 每卡行数 × 卡数） | 做法 |
|---|---|---|
| native | 设了环境变量 `TORCH_SYMM_MEM_ENABLE_NATIVE_ASYNC_TP`<br/>`gather_dim = 0`、输入连续<br/>2048 < 全局 M ≤ 4096<br/>只有一个 B | 方案三：另一条 stream 逐段拷入并置信号，`torch.ops.symm_mem._async_input_mm` 按信号读 |
| multimem | 有交换机多播<br/>`return_A = False`、`gather_dim = 0`<br/>全局 M ≤ 2048 | 先 `multimem_all_gather_out` 一次拼齐，再普通 `matmul`，不重叠 |
| 分解（默认） | 其余 | 方案一：`_pipelined_all_gather_and_consume`，先乘自己的段，再在两条 stream 上交替「拷一段、乘一段」 |

表：`fused_all_gather_matmul` 的三条路径（PyTorch v2.14.0）

两处门槛的出处都是源码注释：native 那条写的是 `_async_input_mm outperforms the decomposition-based approach when the global M is small`，multimem 那条写的是 `The heuristic is empirical`。M 很小时干脆不重叠：一次多播 all-gather 很快，分块反而让每块 GEMM 更小。

**谁来调这两个算子**：可以手写调用（vLLM 就是，下一节），也可以让编译器改写。[Inductor](# "tip: torch.compile 默认的编译后端，把 FX 图改写、融合后生成 Triton 或 C++ 代码。") 的 `micro_pipeline_tp_pass`（`torch/_inductor/fx_passes/micro_pipeline_tp.py`）在 `torch._inductor.config._micro_pipeline_tp` 为真时，于 [post-grad 图](# "tip: Inductor 在自动求导把前向、反向图拆开之后拿到的 FX 图，大部分图改写 pass 在这一层做。")上找「all-gather → mm」和「mm → reduce-scatter」两种模式，改写成上面两个算子；同时开了 `reorder_for_compute_comm_overlap` 时，已经能靠调整顺序藏起来的集合通信不改写。[torchtitan](# "tip: PyTorch 官方的大模型预训练参考实现，用原生的 FSDP、TP、PP 和 torch.compile 组装。") 的 async TP 就是打开这个开关，见[《千卡配置实战》的「TP 通信与 GEMM 的重叠」一节](/thousand-gpu-configuration-and-mfu-tuning.html#2-tp-通信与-gemm-的重叠)。

### 3. vLLM v0.35.0：序列并行由模型自己写

vLLM v0.35.0 的编译 pass（`vllm/compilation/passes/`）里和通信有关的只有第六章的 all-reduce + RMSNorm 融合，没有把 all-reduce 改写成 reduce-scatter、all-gather 的 pass。序列并行由模型代码显式调用 `vllm/models/common/ops/sequence_parallel.py` 里的几个函数；调用它的有 Kimi-K3、MiniMax-M3、DeepSeek-V3.2 / V4 / V4.1、Step5、Qwen4-exp 等模型的实现（`vllm/models/*/`）。

序列并行在哪些部署下打开，也由模型自己定。Kimi-K3 的条件：

```python title="vllm/models/kimi_k3/nvidia/model.py：KimiDecoderLayer.__init__（v0.35.0，节选）"
use_mega_moe = vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
self.use_sequence_parallel = (
    parallel_config.pipeline_parallel_size == 1
    and parallel_config.enable_expert_parallel
    and parallel_config.tensor_parallel_size > 1
    and (use_mega_moe or parallel_config.data_parallel_size > 1)
)
```

即不切流水线、开了专家并行、TP 大于 1，并且用 [MegaMoE](# "tip: vLLM 的一种 MoE 后端，配置是 kernel_config.moe_backend = deep_gemm_mega_moe。") 后端或有数据并行。MiniMax-M3 用 MegaMoE 时也开序列并行，它的 `_use_sequence_parallel` 文档字符串说明了原因：`MegaMoE routes each rank's token shard, so the decoder keeps that shard between layers`，MoE 本来就按每张卡的 token 分片处理，层与层之间保持分片，就省掉了每层两次 all-reduce。

`sequence_parallel.py` 里的函数：

| 函数 | 做什么 | 内部怎么选 |
|---|---|---|
| `is_sequence_parallel_active(is_enabled, num_tokens, min_tokens)` | 这一批要不要按 token 切 | token 数不少于 `max(TP 卡数, min_tokens)` 才切；源码注释：`Below one token per rank the shards are mostly padding, so the batch stays replicated` |
| `sp_all_gather(x)` | all-gather | 先问 communicator 的 `custom_all_gather`，不接就 `tensor_model_parallel_all_gather` |
| `sp_reduce_scatter(x)` | reduce-scatter | 先把 token 数补齐到 TP 卡数的倍数，再先问 `custom_reduce_scatter`，不接就 `tensor_model_parallel_reduce_scatter` |
| `sp_shard(x)` | 不通信，只取自己那一段 | 同样先补齐 |
| `sp_all_gather_matmul(x, weight)` | all-gather 和下一个 GEMM 重叠 | 直接调 PyTorch 的 `torch.ops.symm_mem.fused_all_gather_matmul`，能不能用由 `can_sp_all_gather_matmul` 判断 |

表：`vllm/models/common/ops/sequence_parallel.py` 里的函数（v0.35.0）

```python title="vllm/models/common/ops/sequence_parallel.py：can_sp_all_gather_matmul（v0.35.0）"
# Below this many tokens per rank the pipelined copy-engine all-gather costs
# more than it hides behind the GEMM (B300 TP4, K=8192).
_FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK = 1024

...

def can_sp_all_gather_matmul(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether `sp_all_gather_matmul` applies to this shard and weight."""
    return (
        x.shape[0] >= _FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.ndim == 2
        # !ref sp-capture
        and not torch.cuda.is_current_stream_capturing()
        and _has_fused_all_gather_matmul()
    )
```

每卡至少 1024 个 token、bf16、权重是普通二维矩阵，并且[不在捕获 CUDA Graph](#sp-capture)。最后一条意味着 decode 那些被捕获成图的小 batch 一律不走它。MUSE Spark 在 `qkv_proj` 没量化、没有 bias 时用它把 all-gather 融进 QKV 的 GEMM（`can_fuse_sp_gather`）。

**reduce-scatter、all-gather 本身也是每次调用选实现。** vLLM 的 `CustomAllreduce` 除了 all-reduce，还有 all-gather 和 reduce-scatter：

```python title="vllm/distributed/device_communicators/custom_all_reduce.py：_select_reduce_scatter_backend（v0.35.0，节选）"
if self.disabled or not current_platform.is_cuda():
    return None
# The size gates below would switch backends per batch.
if self.batch_invariant:
    return None
...
if inp.shape[0] % self.world_size != 0:
    return None
output_size = inp_size // self.world_size
if inp_size <= 0 or output_size % 16 != 0 or not is_weak_contiguous(inp):
    return None

if self.mnnvl_multicast_ptr:
    if inp_size <= self.max_mnnvl_reduce_scatter_size:
        return "mnnvl_lamport"
    if (
        ...
        and inp_size <= self.max_mnnvl_multimem_reduce_scatter_size
    ):
        return "mnnvl_multimem"
    return None

if self.fully_connected and inp_size <= self.max_reduce_scatter_size:
    return "legacy"
return None
```

结构和第五章一样：先挡掉启动时就定了的（`disabled`）、批不变模式下不按大小换实现，再按字节数分几段，最后答「不接」（`None`）交给下一级。下一级是 `CudaCommunicator.reduce_scatter`：开了 NCCL 对称内存（`should_nccl_symm_mem_ag_rs()`）就走它，否则走 pynccl。all-gather 一侧同理（`should_custom_all_gather`，再到 `CudaCommunicator.all_gather`）。

### 4. vLLM v0.35.0：GEMM 与 reduce-scatter 融成一个 kernel

文件：`vllm/model_executor/kernels/linear/cute_dsl/gemm_rs_ar.py`，用 [CuTe DSL](# "tip: NVIDIA CUTLASS 提供的 Python 接口，用来写直接控制 Tensor Core 指令和数据搬运的 GPU kernel。") 写的 SM100（Blackwell）kernel，文件头注明基于 CUTLASS 的 Blackwell 分布式 GEMM-RS 示例。它走的是方案二：一个线程块（CTA）里同时有算 GEMM 的 warp 和做通信的 warp。下图里的 TMA（Tensor Memory Accelerator）是 GPU 上的异步拷贝单元，tcgen05 是 Blackwell 的 Tensor Core 矩阵乘指令；TMA 和按 warp 分工（warp specialization）的 GEMM 怎样写，见[《Tensor Core、CUTLASS 与 CuTe》的「Hopper：TMA、wgmma 与 warp specialization」一章](/tensor-cores-cutlass-and-cute.html#五hoppertmawgmma-与-warp-specialization)，这里只看通信怎样插进去。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：GemmRsAr 一个 CTA 里各组 warp 的分工（RS 模式，vLLM v0.35.0）
flowchart TB
    TMA["<b>TMA warp（warp 9）</b><br/>• 把 A、B 的一块从显存搬进共享内存"]
    MMA["<b>MMA warp（warp 8）</b><br/>• 发 tcgen05 矩阵乘，累加结果放在 tensor memory"]
    EPI["<b>epilogue warp（warp 0–3）</b><br/>• 把一个 128 × 128 的输出 tile 写进本卡的 partial<br/>• 给拥有这些 token 的 rank 置 flag"]
    COM["<b>通信 warp（warp 4–7）</b><br/>• 轮询本卡负责的那几行对应的 flag<br/>• multimem.ld_reduce：交换机把各卡 partial 同一位置的数相加<br/>• 写进本卡的输出"]
    TMA -- "共享内存里的一块" --> MMA
    MMA -- "一个 tile 算完" --> EPI
    EPI -- "flag 置位" --> COM
```

每张卡常驻的缓冲区：

| 缓冲区 | 形状 | 放什么 |
|---|---|---|
| `partial` | `[max_M, N]`，bf16，对称内存，带多播地址 | 本卡 GEMM 的部分和。`max_M` 是 `max_num_batched_tokens` 向上取到 TP 卡数的倍数，`N` 是隐藏维 |
| `flags` | `grid_m × (N / 128) + SM 数` 个 int32，对称内存 | 每个 GEMM tile 一个「算完了」标志，别的卡可以直接写 |
| 输出 | `[M / n, N]`，bf16，每次调用新分配 | 本卡负责的那段 token 的完整结果（RS 模式） |

表：`GemmRsAr` 每张卡的缓冲区（v0.35.0）

**说明**：

- 规约不是读回来再加，而是交换机做的：通信 warp 对 `partial` 的多播地址发 `multimem.ld_reduce`，读到的就是所有卡同一偏移上的数之和，和第四章的方案二同一个机制；
- 一个 reduce-scatter 的块比一个 GEMM tile 小，最多跨两个 GEMM tile，所以通信 warp 最多等两个 flag（源码注释：`each RS tile can overlap at most 2 GEMM tiles`）；
- all-reduce 模式（`all_reduce=True`）把规约结果用 `multimem.st` 广播回每张卡的 `partial`，返回 `partial[:M].clone()`；
- 一个 worker 进程只建一份，绑定 RS 或 AR 其中一种模式，因为 `partial` 是一块很大的对称内存，两种模式各建一份太占显存（`GemmRsAr` 的文档字符串）。

**它在三个时间点上各被问一次**：

1. **启动时，整个进程一次**：`maybe_init_gemm_rs_ar` 检查不开 [ubatching](# "tip: vLLM 把一步的 batch 拆成几个 micro-batch 交替执行的模式，配置是 parallel_config.use_ubatching。")、模型 dtype 是 bf16、是 CUDA、是 SM100 一族、TP 在 2 到 16 之间且整除 128、`N` 是 128 的倍数，再分配对称内存并确认拿到了多播地址。任何一项不过，打一条 `GEMM-RS is disabled because …` 的警告并返回 `False`；
2. **构造模型时，每个投影层一次**：`can_run(linear)` 看这一层是不是 bf16 未量化，或者用的是 FlashInfer 的两种 MXFP8 kernel，权重形状、对齐对不对。这一步在加载权重之前，所以要能处理还在 meta 设备上的权重；
3. **每次调用**：`should_run(x)` 只看 token 数。

```python title="vllm/model_executor/kernels/linear/cute_dsl/gemm_rs_ar.py：GemmRsAr.should_run（v0.35.0）"
def should_run(self, x: torch.Tensor) -> bool:
    # Use the same threshold for RS and AR for now. Small-M shapes are
    # supported but faster on the existing LL path.
    return x.shape[0] >= 128
```

模型可以在这之上再加自己的门槛。MiniMax-M3 的行并行层：

```python title="vllm/models/minimax_m3/nvidia/model.py：_row_parallel_reduce_scatter（v0.35.0，节选）"
# Smallest batch whose o_proj/down_proj runs the fused GEMM-RS kernel. Below
# it, the GEMM followed by sp_reduce_scatter is as fast (TP4 GB300, see
# benchmarks/kernels/benchmark_gemm_rs_ar.py --model minimax_m3).
_GEMM_RS_MIN_TOKENS = 1024

...

def _row_parallel_reduce_scatter(
    x: torch.Tensor | QuantizedActivation,
    linear: RowParallelLinear,
    gemm_rs: "GemmRsAr | None",
) -> torch.Tensor:
    """`linear` followed by a reduce-scatter to this rank's token shard."""
    num_tokens = x.orig_shape[0] if isinstance(x, QuantizedActivation) else x.shape[0]
    if gemm_rs is not None and num_tokens >= _GEMM_RS_MIN_TOKENS:
        return gemm_rs.apply(x, linear)
    x, _ = linear(x)
    return sp_reduce_scatter(x)
```

又是一个「看这一次的 token 数才定」的选择：够大走融合 kernel，不够大走「普通 GEMM + `sp_reduce_scatter`」。门槛的依据是 `benchmarks/kernels/benchmark_gemm_rs_ar.py` 在 TP4 GB300 上的测量；这个基准脚本把「GEMM 单独跑」和「通信单独跑」两者的较大值当作完美重叠能达到的下限。

开关：`VLLM_ENABLE_GEMM_RS`（默认 0）打开 RS 模式，Kimi-K3、DeepSeek-V4.1、MiniMax-M3 在开了序列并行时用；Kimi-K3 不开序列并行时有一个 AR 模式，开关是 `VLLM_KIMI_K3_GEMM_AR`（默认 1）。

### 5. 训练侧对照：Megatron-LM 与 Transformer Engine

训练里同样的事由 Megatron-LM（core_v0.18.0）打开、Transformer Engine（v2.18）的 userbuffers 执行。

**Megatron-LM 一侧**是几个配置项和一个初始化函数：

- `ModelParallelConfig.tp_comm_overlap`（`megatron/core/model_parallel_config.py`）总开关，细项 `tp_comm_overlap_ag`、`tp_comm_overlap_rs`、`tp_comm_overlap_rs_dgrad`、`tp_comm_bulk_wgrad`、`tp_comm_bulk_dgrad`；
- `megatron/training/arguments.py` 里一句断言：`Tensor parallel communication/GEMM overlap can happen only when sequence parallelism is enabled`；
- `megatron/training/initialize.py` 的 `_initialize_tp_communicators` 调 `te_module.base.initialize_ub`，缓冲区形状是 `[seq_length × micro_batch_size / context_parallel_size, hidden_size]`，每层每个 GEMM 的配置可以用 `--tp-comm-overlap-cfg` 指向一个 YAML 覆盖；
- 构造 TE 的线性层时（`megatron/core/extensions/transformer_engine.py`）把 `ub_overlap_ag`、`ub_overlap_rs` 传进去；专家层一律关掉。

**Transformer Engine 一侧**，`initialize_ub`（`transformer_engine/pytorch/module/base.py`）给一层里的每个 GEMM 定一种重叠方法：

```python title="transformer_engine/pytorch/module/base.py：initialize_ub 的默认方法表（Transformer Engine v2.18，节选）"
methods = {
    "ring_exchange": [
        "qkv_fprop",
        "fc1_fprop",
        "proj_dgrad",
        "fc2_dgrad",
    ],
    "pipeline": ["proj_fprop", "fc2_fprop"],
    "bulk": ["qkv_dgrad", "qkv_wgrad", "fc1_dgrad", "fc1_wgrad"],
    "external": ["proj_wgrad", "fc2_wgrad"],
}
```

| 方法 | 默认用在 | 怎样重叠 | 默认参数 |
|---|---|---|---|
| `pipeline` | `proj_fprop`、`fc2_fprop`：前向里行并行 GEMM + reduce-scatter | GEMM 按行切成 `num_splits` 块，在计算 stream 上逐块算；第 i 块算完，通信 stream 上做第 i − 1 块的 reduce-scatter（`CommOverlapBase::split_overlap_rs`） | `num_splits` = 4<br/>`num_sm` = 16：通信 kernel 可用的 SM 数<br/>`set_sm_margin` 为真：GEMM 只用其余的 SM |
| `ring_exchange` | `qkv_fprop`、`fc1_fprop`：前向里 all-gather + 列并行 GEMM；以及反向里对应的两个 dgrad | 沿环逐步交换各卡的段，每收到一段算一段（`CommOverlapP2PBase::split_overlap_ag`） | `num_splits` = TP 卡数<br/>`num_sm` = 1<br/>`set_sm_margin` 为假 |
| `bulk` | 反向里 `qkv`、`fc1` 的 dgrad、wgrad | 一次整块的集合通信和一个与它无依赖的 GEMM 同时跑 | `num_sm` = 16 |
| `external` | `proj_wgrad`、`fc2_wgrad` | 和对应的 dgrad 那次重叠共用 | |

表：Transformer Engine v2.18 的四种 GEMM 与通信重叠方法

和推理侧比，训练的形状是固定的：每一步都是 `seq_length × micro_batch_size` 个 token，缓冲区在初始化时按这个形状建一次，所有 GEMM 都开着重叠。推理每一步的 token 数都在变，vLLM 按 `max_num_batched_tokens` 建缓冲区，再在每次调用时按 token 数决定用不用。训练侧怎样调这些参数，见[《千卡配置实战》的「TP 通信与 GEMM 的重叠」一节](/thousand-gpu-configuration-and-mfu-tuning.html#2-tp-通信与-gemm-的重叠)。

### 6. 什么时候选哪种

| 场景 | 选什么 | 依据 |
|---|---|---|
| 模型没写序列并行（vLLM 里的大多数模型，包括 Llama） | 第五章的 all-reduce 判断链 | vLLM v0.35.0 没有通用的序列并行改写 |
| 模型写了序列并行，但这一批 token 数少于 TP 卡数 | 不切，照常 all-reduce | `is_sequence_parallel_active`：每卡不到一个 token 时切出来的段大多是填充 |
| 序列并行开着，行并行层之后，这一批的总 token 数少于 128（MiniMax-M3 是少于 1024；行并行 GEMM 的输入在 reduce-scatter 之前，token 维还没切） | 普通 GEMM + `sp_reduce_scatter` | `should_run` 的注释：小 M 走不融合的路径更快；MiniMax-M3 的常量注释：TP4 GB300 上测得 |
| 同上，token 够多，SM100、TP 卡在一个 NVLink 域里、bf16 或 FlashInfer MXFP8，`VLLM_ENABLE_GEMM_RS=1` | `GemmRsAr`（RS 模式） | 方案二；启动、构造、调用三处检查都过 |
| 序列并行开着，列并行层之前，每卡至少 1024 个 token、bf16、未量化、不在捕获 CUDA Graph | `sp_all_gather_matmul`，即 PyTorch 的 `fused_all_gather_matmul`（内部再三选一） | `_FUSED_AG_MATMUL_MIN_TOKENS_PER_RANK` 的注释：[B300](# "tip: NVIDIA Blackwell Ultra 一代的 GPU。GB300 是它和 Grace CPU 组成的平台。")、TP4、K = 8192 上测得 |
| 同上，条件不满足 | `sp_all_gather` 后普通 GEMM | |
| 训练，Megatron-LM + Transformer Engine | `--sequence-parallel --tp-comm-overlap`，前向 reduce-scatter 用 `pipeline`，all-gather 用 `ring_exchange` | Transformer Engine 的默认方法表 |
| 训练，`torch.compile`（torchtitan） | 打开 `_micro_pipeline_tp`，由 Inductor 改写成 PyTorch 的两个融合算子 | |

表：reduce-scatter、all-gather 与 GEMM 重叠的实现选择

所有门槛都是「token 数够多才融合」，和第五章的 all-reduce 正好相反：那里是消息越小越要专门的实现，这里是 GEMM 越大越值得切开交错。

### 7. 在 vLLM 里打开与接入

**打开**：模型实现里有序列并行，部署满足它的条件（例如 Kimi-K3 要开专家并行），再按需设 `VLLM_ENABLE_GEMM_RS=1`。启动日志里能看到 `GEMM-RS is enabled.`，或者 `GEMM-RS is disabled because …` 加上原因；`kernel_warmup` 编译完各个变体后打 `Warmed up N GEMM-RS/AR variants.`。

**接一种新的「GEMM + reduce-scatter」融合 kernel**，照 `GemmRsAr` 的样子写：

| 位置 | 写什么 |
|---|---|
| kernel 文件里的进程级对象 | 构造函数里分配对称内存、`rendezvous`、确认有多播地址；失败就抛 `RuntimeError`。外面包一个 `maybe_init_xxx(vllm_config, …) -> bool`：检查平台、dtype、TP 卡数，失败打警告返回 `False`。所有 rank 都会调它，结论必须一致 |
| `can_run(linear) -> bool` | 构造模型时对每个投影层调一次，只看权重的形状、dtype、量化方式；权重可能还在 meta 设备上 |
| `should_run(x) -> bool` | 每次调用都问，只看形状。它在 CUDA Graph 捕获时也会被执行，答案要和第八章的约束一样只依赖形状 |
| `apply(x, linear) -> Tensor` | 返回本卡那段 token 的结果；token 数不是卡数倍数时，补出来的行要和 `sp_reduce_scatter` 一样是 0 |
| `vllm/model_executor/warmup/kernel_warmup.py` | 运行时编译的 kernel 在这里登记预热，照 `_warmup_gemm_rs_ar` |
| `vllm/envs.py` | 加一个开关，默认关 |
| 模型代码 | 构造时调 `maybe_init_xxx`、对每个行并行层调 `can_run`；前向里按 `should_run` 在融合 kernel 和「GEMM + `sp_reduce_scatter`」之间选 |

表：接一种新的 GEMM + reduce-scatter 融合 kernel 要写的东西（vLLM v0.35.0）

和第七章给 `CudaCommunicator` 加一个 all-reduce 候选相比，这里没有一条统一的判断链可以插进去：融合 kernel 替代的是「一个线性层 + 一次通信」，只有模型代码知道哪个线性层后面跟着 reduce-scatter，所以选择写在模型的前向里。

## 十一、测试与验收

### 1. all-reduce 的测试

all-reduce 的正确性测试必须真的起多个进程、占多张卡。`tests/distributed/` 下相关的文件：

| 文件 | 测什么 |
|---|---|
| `test_custom_all_reduce.py` | vLLM custom all-reduce：图内（`graph_allreduce`）和图外（`eager_allreduce`）各跑一遍，和直接求和比；另有一批不需要多卡的单元测试，测 `should_custom_ar` 按 dtype 过滤、开批不变后大小限制被忽略、跨节点时的行为 |
| `test_symm_mem_allreduce.py` | PyTorch 对称内存：直接调通信器，和经 `tensor_model_parallel_all_reduce` 调各一遍 |
| `test_nccl_symm_mem.py` | NCCL 对称内存的 all-reduce、all-gather、reduce-scatter |
| `test_flashinfer_all_reduce.py` | `should_use_fi_ar` 对「每行字节数是不是 16 的倍数」的判断，以及不合格的输入不会触发建工作区 |
| `test_flashinfer_pcie_ipc_all_reduce.py` | PCIe IPC：按捕获大小初始化、`should_use` 只接准备过的形状、捕获前后重新绑定 stream、判断链上排在 FlashInfer all-reduce 之前 |
| `test_quick_all_reduce.py`、`test_rocm_quick_reduce.py` | QuickReduce：下限与上限的判断、环境变量解析、量化档位的取值 |
| `test_rocm_aiter_custom_ar.py` | AITER custom all-reduce |
| `test_pynccl.py` | pynccl 的各个集合通信 |
| `test_cpu_all_reduce.py` | CPU 上的 all-reduce，进程数取 2、3、4、6、8、9、12 |
| `test_comm_ops.py` | 经 `GroupCoordinator` 的各个通信算子 |
| `test_distributed_oot.py` | 树外平台加 TP = 2 起一个服务 |

表：`tests/distributed/` 下和 all-reduce 相关的测试文件（vLLM v0.35.0）

**和谁比、容忍度**：参照物是「把同一个张量乘以卡数」或「直接相加」的结果。

- 不量化的实现在构造好的输入上可以要求逐位相等：`test_custom_all_reduce.py` 的 `test_custom_allreduce` 里有 `assert_close(summed, exact, rtol=0, atol=0)`，`test_cpu_all_reduce.py` 同样用 `rtol=0, atol=0`；
- 对称内存的测试用 `atol=2.5, rtol=0.1`（bf16 的大数相加）；
- QuickReduce 是有损的，容忍度按量化档位给：`INT3` 是 `atol=5.5`，其余 `atol=2.5`，`rtol` 都是 0.1。

**图内图外都要测**：同一个实现在 CUDA Graph 里和外面走的代码不同（登记地址还是拷贝），两条都要覆盖。

**判断函数单独测**：`should_*` 是纯函数，不需要多卡。`test_flashinfer_all_reduce.py` 就是用 `monkeypatch` 造一个不需要真工作区的通信器，只测判断。新写一个候选时，边界（正好等于上限、差一个字节不是 16 的倍数）都放在这一类测试里。

**融合 pass 的测试**在 `tests/compile/passes/distributed/test_fusion_all_reduce.py`：构造几个只有「all-reduce + RMSNorm（+ 量化）」的小模型，编译后检查图里的节点被换成了融合算子。

### 2. reduce-scatter、all-gather 与 GEMM-RS 的测试

| 文件 | 测什么 |
|---|---|
| `tests/distributed/test_custom_all_gather_reduce_scatter.py` | `CustomAllreduce` 的 all-gather、reduce-scatter：MNNVL Lamport 后端的状态清理，multimem reduce-scatter 在 2、4、8 卡上 |
| `tests/kernels/test_gemm_rs_ar.py` | `GemmRsAr` 的 RS 和 AR 两种模式，bf16 与 FlashInfer 两种 MXFP8 权重，2 张 SM100 卡；M 取 129、257、1023、1024、8191 |
| `tests/models/kimi_k3/test_sequence_parallel.py` | 序列并行的辅助函数：补齐行的掩码、`sp_all_gather` / `sp_reduce_scatter` 优先走 custom kernel、没有时回退；按卡切开的 MLP 和不切的 MLP 结果一致 |

表：vLLM v0.35.0 里和 reduce-scatter、all-gather、GEMM-RS 相关的测试文件

`test_gemm_rs_ar.py` 的参照物照着「不融合」的做法算：`torch.mm` 算出部分和，再 `dist.reduce_scatter_single`（AR 模式是 `dist.all_reduce`）。容忍度是 `rtol=5e-2, atol=4.0`，比第 1 节不量化 all-reduce 的逐位相等宽得多：两边是不同的 GEMM 和不同的规约实现，只能比到 bf16 舍入误差的量级。另外还检查 token 数不是卡数倍数时补出来的行是 0，序列并行的调用方会读到这些行。

PyTorch 的两个融合算子在 PyTorch 仓库的 `test/distributed/test_symmetric_memory.py` 里测（`test_fused_all_gather_matmul`、`test_fused_matmul_reduce_scatter` 等，参照物是不融合的 fallback 实现，再比较输出的 stride），Inductor 的改写在 `test/distributed/tensor/parallel/test_micro_pipeline_tp.py` 里测。Transformer Engine 的 userbuffers 重叠在 `tests/pytorch/distributed/test_comm_gemm_overlap.py` 里测，至少要 2 张卡。

新写一个这类 kernel，参照物也照这个思路取：不融合的「GEMM + 集合通信」。另外要单独测 `should_run` 的门槛（正好等于门槛的 token 数）和补齐的行。

### 3. 确认选中了谁

- all-reduce：启动日志里有一行 `Using [...] all-reduce backends (in dispatch order) for group 'tp:0' out of potential backends: [...]`，列出这个组**可用**的候选。它不告诉你某一次调用走了谁；要知道，就拿第五章的判断表和当时的 T 对；
- 融合 pass：打开调试日志后每个 pass 会报告替换了多少处模式；
- GEMM-RS：启动日志里 `GEMM-RS is enabled.` 或 `GEMM-RS is disabled because …`；某一层不能用时有一条 `Some projections are incompatible with GEMM-RS/AR; using the unfused path instead.`。某一次调用走没走融合 kernel，拿第十章的门槛和当时的 token 数对；
- custom all-gather、reduce-scatter 的 MNNVL 后端第一次被用到时打一条日志，例如 `Using the MNNVL Lamport all-gather kernel.`、`Using the low-SM MNNVL multimem reduce-scatter kernel.`。

按症状排查的顺序见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

## 十二、本文小结

- **为什么每次调用才能定**：all-reduce 的最优实现取决于消息大小，消息大小取决于这一步的 token 数，启动时不知道。
- **结构**：两级。启动时每个候选探测一次，结果存成 `disabled` 一类的布尔值；每次调用按固定顺序问 `should_*`，第一个答应的执行，最后一个候选无条件接。判断只读元信息，不碰 GPU。
- **三类数据通路**：直接读对方显存（固定开销最小，要 P2P）、交换机多播（大消息带宽高，要 NVSwitch）、NCCL（什么都接）。vLLM v0.35.0 的 `CudaCommunicator` 里有 8 个候选加一个 `torch.distributed` 兜底；各自的范围是一张按 compute capability 和卡数查的上限表，有的是一个上限，有的是两段，QuickReduce 是下限。
- **开编译时**：all-reduce 和后面的 RMSNorm 被换成一个融合 kernel，只对 token 数不超过 `max_token_num` 的编译范围生效；范围之外仍走判断链。
- **代价**：每次调用的判断开销、所有候选的缓冲区常驻、同一个请求的结果可能随拼批对象而变（`VLLM_BATCH_INVARIANT` 管住）、测试矩阵变大。all-reduce 在 CUDA Graph 内，判断在捕获每张图时做一次并固定，所以 `should_*` 只能依赖捕获时就确定的东西。
- **拆开**：all-reduce = reduce-scatter + all-gather。序列并行在行并行层之后做 reduce-scatter、在列并行层之前做 all-gather，中间逐 token 的运算只做 1/n。拆开后每块数据只有一个去向，GEMM 可以按同样的边界分块，算完一块传一块。
- **重叠的三种做法**：分解成几次小 GEMM 用两条 stream 交替（PyTorch 对称内存算子、Transformer Engine 的 `pipeline` / `ring_exchange`）；一个 kernel 里 GEMM warp 写 tile、通信 warp 用交换机规约（vLLM `GemmRsAr`）；GEMM kernel 按信号读输入（PyTorch `_async_input_mm`）。vLLM v0.35.0 没有通用的序列并行改写，由模型代码调 `sequence_parallel.py`；门槛都是「token 数够多才融合」。

**落地顺序**（加一种 all-reduce 候选时）：

1. 先写 kernel 和一个只在两个进程间跑通的最小测试，和直接相加逐位比；
2. 写 `__init__` 的探测，默认 `disabled = True`，逐项放开；
3. 写 `should_use`，上限先取保守值，配一组不需要多卡的边界测试；
4. 加环境变量（默认关），接进 `CudaCommunicator.__init__` 和日志；
5. 在判断链上先放在 pynccl 之前的最后一位，跑通一个模型；
6. 做基准，定上限和它在链上的位置，把数据写进注释；
7. 再处理 CUDA Graph（`capture`）、批不变（顺序固定吗）、和融合 pass 的关系。

**落地顺序**（加一种 GEMM + reduce-scatter 融合 kernel 时）：

1. 先在 CPU 上按第九章的分块顺序写出参照，确认分块不改变结果；
2. 写 kernel，和「`torch.mm` + `dist.reduce_scatter_single`」比，覆盖 token 数不是 128、不是卡数倍数的形状；
3. 写进程级对象和 `maybe_init_xxx`，失败时返回 `False` 并说明原因；
4. 写 `can_run`、`should_run`，门槛先取保守值；
5. 加开关（默认关）和预热，在一个写了序列并行的模型里接上；
6. 做基准，和「GEMM 单独跑、通信单独跑」两者的较大值比，定门槛，把机器和卡数写进注释。

**配套代码**：[`operator-development/per-step-selection/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/per-step-selection) 下的 `allreduce_dispatch.py`（第二、三章）和 `rs_ag_overlap.py`（第九章），只依赖 PyTorch，在笔记本 CPU 上即可运行：多张卡用张量列表模拟，验证的是数值、分发逻辑和分块顺序，不测时间。本文涉及的真实实现对硬件的要求：

- CPU 的共享内存 all-reduce：不需要 GPU；
- custom all-reduce：至少 2 张能 P2P 的 NVIDIA 卡；
- PyTorch 对称内存的 all-reduce、FlashInfer 的 `mnnvl` 后端、PyTorch 的 multimem 路径：带 NVSwitch 的多卡机器；
- `GemmRsAr`：Blackwell（SM100 一族）、TP 卡在同一个 NVLink 域里；
- Transformer Engine 的 userbuffers 重叠：至少 2 张 NVIDIA 卡；
- QuickReduce、AITER 的 custom all-reduce：AMD 显卡（QuickReduce 限 MI300 系列）。

## 十三、自测

1. 3 张卡做行并行，$$x$$ = [1, 2, 3, 4, 5, 6]，$$W$$ 只有一行 [1, 1, 2, 2, 3, 3]。三个 rank 的部分和各是多少？all-reduce 之后每个 rank 手里是多少？

   <details markdown="1"><summary>答案</summary>
   rank 0：1×1 + 1×2 = 3；rank 1：2×3 + 2×4 = 14；rank 2：3×5 + 3×6 = 33。all-reduce 之后每个 rank 都是 3 + 14 + 33 = 50，等于不切分时的 1 + 2 + 6 + 8 + 15 + 18 = 50。
   </details>

2. 一个隐藏维 8192、激活为 bf16 的模型，TP = 4，一步 decode 有 100 个请求。一次 all-reduce 的消息是多少字节？在单机 H100、默认开关、不开编译时，它过不过得了 FlashInfer all-reduce 的大小检查？

   <details markdown="1"><summary>答案</summary>
   100 × 8192 × 2 = 1638400 字节，约 1.56 MiB。H100 是 compute capability 9.0，4 卡的 `max_workspace_size` 是 2 MiB，1.56 MiB 不超过它；`max_num_tokens` = 2 MiB ÷ (8192 × 2) = 128，100 不超过它；每行 16384 字节，是 16 的倍数。大小检查能过，最后是否接还要看工作区的 `is_buffer_size_sufficient`。
   </details>

3. 第三章的分发器里，如果把两个候选的顺序对调（先问 `two_shot`），T = 1 的消息会走哪个实现？这说明什么？

   <details markdown="1"><summary>答案</summary>
   走 `two_shot`：它的 `should_use` 只要求不超过 32 MiB，8 KiB 当然满足，`one_shot` 再也没有机会被问到。说明顺序就是优先级：适用范围窄的候选必须排在范围宽的前面。
   </details>

4. `CudaCommunicator.all_reduce` 里 FlashInfer 的 `should_use_fi_ar` 是第一个被调用的，为什么它的 `all_reduce` 却排在 QuickReduce 和 PCIe IPC 之后才执行？

   <details markdown="1"><summary>答案</summary>
   提前问是为了拿它的答案去挡 NCCL 对称内存：`use_fi_ar` 为真时不走 NCCL 对称内存。执行的位置仍在链的中间，前面还有 QuickReduce（只在 ROCm 上）和 PCIe IPC（默认不建）两个更专门的候选可以先接。
   </details>

5. 为什么 `should_*` 这类判断函数不能依赖张量里的数值（比如「全是 0 就跳过」）？给出两个理由。

   <details markdown="1"><summary>答案</summary>
   第一，读数值要等 GPU 算完并把数据拿回 CPU，每次 all-reduce 都同步一次，开销远大于判断本身。第二，all-reduce 在 CUDA Graph 里时，判断只在捕获那一次执行，重放时不再执行；捕获时的数值和重放时的数值不同，依赖数值的答案在重放时不成立。另外，各 rank 手里的数值不同，依赖数值会让各 rank 选出不同的实现，通信直接挂死。
   </details>

6. 3 张卡，每张卡手里是 6 个 token 各一个数的部分和：rank 0 是 [1, 1, 1, 1, 1, 1]，rank 1 是 [0, 1, 2, 3, 4, 5]，rank 2 是 [6, 5, 4, 3, 2, 1]。reduce-scatter 之后每张卡手里是什么？再 all-gather 呢？

   <details markdown="1"><summary>答案</summary>
   逐 token 相加是 [7, 7, 7, 7, 7, 7]。reduce-scatter 沿 token 维切成 3 段：rank 0 是 [7, 7]（token 0、1），rank 1 是 [7, 7]（token 2、3），rank 2 是 [7, 7]（token 4、5）。all-gather 之后每张卡都是 [7, 7, 7, 7, 7, 7]，和 all-reduce 一样。
   </details>

7. MiniMax-M3 开了序列并行和 `VLLM_ENABLE_GEMM_RS=1`，TP = 4，运行在满足 `GemmRsAr` 硬件条件的机器上。一步里送进模型 2048 个 token、另一步 512 个 token，两步里 `o_proj` 之后各走哪条路？

   <details markdown="1"><summary>答案</summary>
   `_row_parallel_reduce_scatter` 看的是这一层输入的 token 数，门槛是 `_GEMM_RS_MIN_TOKENS` = 1024。2048 ≥ 1024，走 `gemm_rs.apply`，GEMM 和 reduce-scatter 在一个 kernel 里；512 < 1024，走普通的 `linear` 再 `sp_reduce_scatter`。依据是源码注释里 TP4 GB300 的测量：低于 1024 时两条路一样快。
   </details>

[^q0]: 线性层和 attention 的实现绑的是持久的东西（重排过的权重、按后端形状分配的 KV cache），这些东西启动时就有，而且定了之后换不了。all-reduce 绑的是本次输入的属性：最优实现取决于消息字节数，Llama 3 8B 上从 1 个 token 的 8 KiB 到 8192 个 token 的 64 MiB，跨四个数量级；小消息要固定开销小的实现，大消息要带宽利用高的实现。消息大小每步都在变，启动时无从得知。详见[第二章](#二all-reduce-算什么)、[第五章](#五什么时候选哪种all-reduce)。
[^q1]: 写在调用路径上：`CudaCommunicator.all_reduce` 里按固定顺序排的一串 `if`，每个候选用自己的 `should_*` 方法回答接不接，最后落到 pynccl，再到 `torch.distributed`。代价有四项：每次调用多几次 Python 里的判断；所有候选的缓冲区都要在启动时建好并常驻；同一个请求的结果可能随拼批对象而变；测试矩阵变大。开了 CUDA Graph 时判断只在捕获每张图时做一次。详见[第五章](#五什么时候选哪种all-reduce)、[第八章](#八每次调用才选的代价与-cuda-graph)。
[^q2]: 编译不是只产出一份图，而是按 token 数范围各产出一份。一个范围内消息大小的上界已知，融合 pass 用 `is_applicable_for_range` 回答「这个范围的上界不超过 `max_token_num` 才生效」（H100、TP = 4、Llama 3 8B 上是 256 个 token）。生效的范围里 all-reduce 和 RMSNorm 换成一个 FlashInfer 融合 kernel，不生效的范围保留未替换的 all-reduce 节点，运行时照旧走判断链。详见[第六章](#六开编译时-all-reduce-与-rmsnorm-融成一个-kernel)。
[^q3]: 挑到最快的实现，通信仍然排在 GEMM 之后、下一次计算之前。拆成 reduce-scatter 和 all-gather（序列并行）有两个好处：一是中间逐 token 的加残差、RMSNorm 每张卡只做 T/n 个 token；二是每块数据只有一个去向，reduce-scatter 的第 d 块只依赖 GEMM 输出里属于 rank d 的那几行，all-gather 之后 GEMM 的第 s 段只依赖第 s 段输入，于是 GEMM 可以按同样的边界分块，算完一块传一块，把通信藏到计算后面。搬的字节数不变：all-reduce 本来就是 reduce-scatter 加 all-gather。详见[第九章](#九把-all-reduce-拆成-reduce-scatter-与-all-gather)、[第十章](#十通信与-gemm-重叠的现有实现选择与接入)。
