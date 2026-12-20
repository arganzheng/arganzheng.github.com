---
layout: post
series: operator-development
title: "算子开发（06）：每步动态选择的算子——all-reduce 与采样"
subtitle: "Operators Selected at Every Step: All-Reduce and Sampling"
tags: [Operator, Kernel, vLLM, All-Reduce, Sampling, AI-Infra]
catalog: true
updated: 2026-12-19
---

> **更新 @2026-12-19**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。

低比特线性层在加载权重时就定下了用哪个 kernel，attention 在构造层时就定下了用哪个后端，之后整个进程不再换。vLLM 里还有两类算子做不到这一点。它们各自的入口函数里，都有一串每次调用都要重新走一遍的 `if`：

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

```python title="vllm/v1/worker/gpu/sample/sampler.py：Sampler.sample（v0.35.0，节选）"
fused_sampler_eligible = not (
    (top_k is None and top_p is None)
    or (return_logprobs and self.logprobs_mode in PROCESSED_LOGPROBS_MODES)
    or self.sampling_states.any_greedy(idx_mapping_np)
    or self.sampling_states.any_explicit_seed(idx_mapping_np)
)
```

第一段问的是「这个张量你接不接」，第二段问的是「这一批请求里有没有谁不能走融合采样」。两处的判断依据都是**这一次调用的输入**：all-reduce 看消息有多少字节，采样看这一批请求各自带了什么采样参数。这些东西在启动时不知道，所以选择只能写在调用路径上。本文的核心问题是：

> **all-reduce 和采样为什么不能像线性层、attention 那样在启动时就定下实现？[^q0] 每步才能定的选择写在哪里，代价是什么？[^q1]**

> **用哪个实现取决于本步输入的属性（消息大小、这一批的采样参数），而这些属性每步都在变。所以所有候选都在启动时建好、常驻，每次调用时按固定顺序逐个问「这个输入你接不接」，第一个答应的执行。代价是每步多几次判断、每个候选的缓冲区一直占着显存，以及结果可能随 batch 的组成而变。**

读完本文，应该能自己写一种张量并行的 all-reduce 或一种采样 kernel 并接进 vLLM，说得出 vLLM v0.35.0 里现有的十来种 all-reduce 实现和几种采样实现各是怎么做的、什么时候选哪种。

## 一、总览

本文把两类算子各按「算什么 → 自己实现一个最小的 → 现有实现各怎么做 → 什么时候选哪种 → 接进引擎」走一遍，先 all-reduce（第二至七章），后采样（第八至十一章）。两类算子计算上毫无关系，放在一篇里是因为它们的选择方式相同；第十二章把这个共同结构单独拿出来，和本系列前面几类算子对比，第十三章讲测试。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：两类每步才能定实现的算子，各从计算走到接进 vLLM
flowchart TB
    subgraph GA["all-reduce（第二至七章）"]
        direction TB
        C2["<b>all-reduce 算什么（第二章）</b><br/>• 每张卡只有一部分权重，算出部分和<br/>• 2 张卡、4 个数手算<br/>• 一次消息多大"]
        C3["<b>最小实现与分发器（第三章）</b><br/>• 两个张量模拟两个 rank<br/>• 两个带 should_use 的实现，分发器逐个问"]
        C4["<b>现有实现各怎么做（第四章）</b><br/>• 读对方显存、交换机多播、NCCL 三类数据通路<br/>• vLLM custom、对称内存、FlashInfer、ROCm、XPU、CPU"]
        C5["<b>什么时候选哪种（第五章）</b><br/>• 启动时建哪些候选<br/>• 每次调用的判断链与各上限"]
        C6["<b>开编译时的融合（第六章）</b><br/>• all-reduce + RMSNorm 换成一个 kernel<br/>• 按 token 数范围在编译期定"]
        C7["<b>接进 vLLM（第七章）</b><br/>• 一个候选类要写的四个方法<br/>• 树外平台提供自己的 communicator"]
        C2 -- "写成代码" --> C3
        C3 -- "真实候选有十来个" --> C4
        C4 -- "每次调用挑一个" --> C5
        C5 -- "形状固定时能提前定" --> C6
        C6 -- "自己加一个" --> C7
    end
    subgraph GB["采样（第八至十一章）"]
        direction TB
        C8["<b>采样算什么（第八章）</b><br/>• temperature、top-k、top-p、抽样<br/>• 6 个词手算<br/>• Gumbel-max"]
        C9["<b>最小实现（第九章）</b><br/>• 过滤 + 抽样、Gumbel-max<br/>• 每请求 seed 的两种做法"]
        C10["<b>vLLM 的实现与每步的选择（第十章）</b><br/>• 融合采样的四个排除条件<br/>• Triton 过滤、Gumbel kernel、CPU 路径"]
        C11["<b>接进 vLLM（第十一章）</b><br/>• 加一种融合采样要改的四处<br/>• 统计等价"]
        C8 -- "写成代码" --> C9
        C9 -- "真实实现怎样分两条路" --> C10
        C10 -- "自己加一个" --> C11
    end
    subgraph GC["合起来（第十二、十三章）"]
        direction TB
        C12["<b>共同结构与代价（第十二章）</b><br/>• 判断在调用路径上，候选常驻<br/>• 和 CUDA Graph、编译的配合<br/>• 与构造时定、加载时定对比"]
        C13["<b>测试与验收（第十三章）</b><br/>• all-reduce 的多进程测试<br/>• 采样的分布检验"]
        C12 -- "怎么验" --> C13
    end
    C7 -- "换一类算子，同样的结构" --> C8
    C11 -- "两类的共同点" --> C12
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    classDef c fill:#e8f5e9,stroke:#2e7d32
    class C2,C3,C4,C5,C6,C7 a
    class C8,C9,C10,C11 b
    class C12,C13 c
```

**说明**：

- **all-reduce ① 算什么**：张量并行下行并行线性层的输出是部分和，要跨卡相加（[第二章](#二all-reduce-算什么)）。
- **all-reduce ② 最小实现**：朴素实现，再加一个「逐个问」的分发器（[第三章](#三自己实现一个最小的-all-reduce-与分发器)）。
- **all-reduce ③ 现有实现**：按数据怎么在卡间走分三类，逐个读 vLLM v0.35.0 的实现（[第四章](#四现有的-all-reduce-实现各是怎么做的)）。
- **all-reduce ④ 怎么选**：`CudaCommunicator` 的启动逻辑和每次调用的判断链（[第五章](#五什么时候选哪种all-reduce)）。
- **all-reduce ⑤ 编译期的另一条路**：融合 pass 的条件和它定下的 token 数范围（[第六章](#六开编译时-all-reduce-与-rmsnorm-融成一个-kernel)）。
- **all-reduce ⑥ 接进 vLLM**：树内加一个候选、树外换整个 communicator（[第七章](#七把一种新的-all-reduce-接进-vllm)）。
- **采样 ① 算什么**：四步流水和 Gumbel-max（[第八章](#八采样算什么)）。
- **采样 ② 最小实现**：两种抽法和两种 seed 做法（[第九章](#九自己实现采样)）。
- **采样 ③ vLLM 的实现**：两条路各自的 kernel 和每步的判断（[第十章](#十vllm-的采样实现与每步的选择)）。
- **采样 ④ 接进 vLLM**：加一种融合采样 kernel（[第十一章](#十一把一种新的融合采样-kernel-接进-vllm)）。
- **合起来 ① 共同结构**：选择的三个时间点对比（[第十二章](#十二每步才定的共同结构与代价)）。
- **合起来 ② 测试**：v0.35.0 的测试文件（[第十三章](#十三测试与验收)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | all-reduce 算什么 | 行并行与部分和<br/>手算例子<br/>消息大小 |
| 三 | 最小实现 | 朴素 all-reduce<br/>两个带 `should_use` 的实现<br/>分发器 |
| 四 | 现有实现 | 三类数据通路<br/>vLLM custom all-reduce<br/>PyTorch 对称内存<br/>NCCL<br/>FlashInfer 两种<br/>ROCm 两种<br/>XPU、CPU<br/>对比表 |
| 五 | 什么时候选哪种 | 启动时建哪些<br/>判断链<br/>各 `should_*` 的条件<br/>H100 上的判断表<br/>环境变量 |
| 六 | 开编译时的融合 | 打开条件<br/>模式与替换<br/>token 数范围 |
| 七 | 接进 vLLM | 候选类的方法<br/>接入点<br/>树外 communicator |
| 八 | 采样算什么 | 四步与手算<br/>Gumbel-max |
| 九 | 最小实现 | 过滤<br/>两种抽法<br/>每请求 seed<br/>不存状态的噪声 |
| 十 | vLLM 的采样 | 一步的流水<br/>四个排除条件<br/>融合采样<br/>过滤 kernel<br/>Gumbel kernel<br/>CPU<br/>判断表 |
| 十一 | 接进 vLLM | 要改的四处<br/>契约 |
| 十二 | 共同结构与代价 | 结构<br/>四项代价<br/>CUDA Graph<br/>对比表 |
| 十三 | 测试与验收 | all-reduce 的测试<br/>采样的测试<br/>确认选中了谁 |
| 十四 | 本文小结 |  |
| 十五 | 自测 | 7 道题 |

表：本文的章节安排

版本：vLLM v0.35.0（依赖 PyTorch 2.14.0、FlashInfer 0.7.6.post1）；练习代码只用 PyTorch 的基本张量运算，CPU 即可。贯穿全文的例子是 Llama 3 8B：32 层，隐藏维 4096，激活是 bf16（每个数 2 字节）。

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

## 八、采样算什么

### 1. 从 logits 到一个 token：四步

模型最后一层给每个请求输出一行 **logits**：词表里每个 token 一个实数，越大表示模型越倾向这个 token。采样把这一行数变成一个 token 编号：

1. **temperature**（温度 τ）：每个 logit 除以 τ。τ 小于 1 拉大差距，分布更尖；τ 大于 1 更平；τ = 0 约定为直接取最大的那个（贪心）；
2. **top-k**：只保留最大的 k 个，其余置为 −∞；
3. **top-p**：把剩下的按概率从大到小排，保留累计概率刚好达到 p 的最小前缀，其余置为 −∞；
4. **抽样**：对剩下的做 softmax 得到概率，按概率抽一个。

每个参数的含义和取值建议，见[《输出在变：采样参数与结构化输出》的「采样语义」一章](/output-changes-sampling-and-structured-output.html#二采样语义让同一个-batch-里的每一行按自己的规矩走)。

### 2. 手算：6 个词的词表

logits = [2.0, 1.0, 0.5, 0.0, −1.0, −2.0]，τ = 0.5，top-k = 3，top-p = 0.9。

| 步骤 | token 0 | token 1 | token 2 | token 3 | token 4 | token 5 |
|---|---:|---:|---:|---:|---:|---:|
| 原始 logits | 2.0 | 1.0 | 0.5 | 0.0 | −1.0 | −2.0 |
| ① 除以 0.5 | 4 | 2 | 1 | 0 | −2 | −4 |
| 取 exp | 54.5982 | 7.3891 | 2.7183 | 1.0000 | 0.1353 | 0.0183 |
| （不过滤时的概率，和为 65.8591） | 0.8290 | 0.1122 | 0.0413 | 0.0152 | 0.0021 | 0.0003 |
| ② top-k = 3 后的概率（和为 64.7055） | 0.8438 | 0.1142 | 0.0420 | 0 | 0 | 0 |
| 从大到小累计 | 0.8438 | 0.9580 | 1.0000 | | | |
| ③ top-p = 0.9：保留到累计首次达到 0.9 | 留 | 留 | 去 | | | |
| ④ 最终概率（和为 61.9873） | 0.8808 | 0.1192 | 0 | 0 | 0 | 0 |

表：6 个词的词表上采样四步的中间结果

**说明**：

- 第 ③ 步：token 0 的累计是 0.8438，没到 0.9；加上 token 1 是 0.9580，到了，所以保留前两个；
- 第 ④ 步：54.5982 ÷ (54.5982 + 7.3891) = 0.8808；
- 抽样：取一个 0 到 1 之间均匀分布的随机数 u，u < 0.8808 输出 token 0，否则输出 token 1；
- 过滤的实现方式是把不要的 logit 置成 −∞，这样后面的 softmax 自然给它们 0。过滤后的 logits 是 [4, 2, −∞, −∞, −∞, −∞]。

第 ②③ 步写成循环（一行 logits）：

```python title="top-k 与 top-p 过滤（纯 Python 循环，一行）"
order = sorted(range(V), key=lambda i: z[i], reverse=True)   # 从大到小的下标
keep = order[:k]                                             # top-k
m = max(z[i] for i in keep)
e = {i: math.exp(z[i] - m) for i in keep}
s = sum(e.values())
acc, kept = 0.0, []
for i in keep:                                               # top-p
    kept.append(i)
    acc += e[i] / s
    if acc >= p:
        break
z = [z[i] if i in kept else -math.inf for i in range(V)]
```

### 3. Gumbel-max：不做 softmax 也能按概率抽

第 ④ 步的直接做法要三趟：softmax（一趟求和、一趟除）、求前缀和、找 u 落在哪一段。有一个等价的做法只要一趟：

$$
\text{token} = \arg\max_i \left( z_i + g_i \right), \qquad g_i = -\ln(-\ln u_i)
$$

其中 $$z_i$$ 是过滤后的 logit，$$u_i$$ 是给**每个 token 各取一个**的 0 到 1 之间均匀分布的随机数，$$g_i$$ 叫 Gumbel 噪声。这个 argmax 落在 token i 上的概率正好是 softmax 给它的概率。

写成循环：

```python title="Gumbel-max 采样（纯 Python 循环，一行）"
best, best_i = -math.inf, -1
for i in range(V):
    if z[i] == -math.inf:
        continue
    g = -math.log(-math.log(u[i]))     # u[i] 是 (0, 1) 上的均匀随机数
    if z[i] + g > best:
        best, best_i = z[i] + g, i
```

**手算**：过滤后只剩 token 0（z = 4）和 token 1（z = 2）。

| | u₀、u₁ | g₀ = −ln(−ln u₀) | g₁ = −ln(−ln u₁) | z₀ + g₀ | z₁ + g₁ | 结果 |
|---|---|---:|---:|---:|---:|---|
| 第一次 | 0.30、0.95 | −0.1856 | 2.9702 | 3.8144 | 4.9702 | token 1 |
| 第二次 | 0.30、0.60 | −0.1856 | 0.6717 | 3.8144 | 2.6717 | token 0 |

表：Gumbel-max 的两次手算

token 1 的 logit 比 token 0 低 2，要靠噪声高出 2 以上才能赢，这种情况出现的概率就是 0.1192。

**为什么等价**，可以这么理解：

- $$z_i + g_i$$ 最大，等价于 $$-\ln u_i / e^{z_i}$$ 最小（两边取负、取指数）；
- $$-\ln u_i$$ 服从速率为 1 的指数分布，除以 $$e^{z_i}$$ 后服从速率为 $$e^{z_i}$$ 的指数分布；
- 几个互相独立的指数分布变量里，第 i 个最小的概率是它的速率占总速率的比例，即 $$e^{z_i} / \sum_j e^{z_j}$$，正是 softmax。

可以想成每个 token 各有一个闹钟，响得快慢和 $$e^{z_i}$$ 成正比，谁先响选谁。

**实现里用它的原因**：

1. 不需要归一化。softmax 要先对整行求和，12 万个词的词表就是一次全行规约再一次全行除法；Gumbel-max 每个位置只看自己；
2. 好并行。把词表切成块，每块各自求块内最大值和它的位置，再在几十个块的结果里取最大。vLLM 的 Gumbel kernel 就是这样两步（第十章）；
3. 贪心是它的特例。τ = 0 时不加噪声，同一个 kernel 直接做 argmax，一批里贪心和随机的请求可以混着跑；
4. 噪声可以由「种子、位置、token 编号」算出来，不需要保存随机数发生器的状态（第九章第 4 节）。

## 九、自己实现采样

### 1. top-k / top-p 过滤

一批 logits 是 `[B, V]`，每行有自己的 k 和 p。照 vLLM 里纯 PyTorch 那个版本的做法：升序排序，在排好序的副本上做两次掩码，再按原位置放回去。

```python title="top-k / top-p 过滤（PyTorch，CPU）"
def apply_top_k_top_p(logits, k, p):
    """logits: [B, V]；k: [B] 整数；p: [B] 浮点。"""
    logits_sort, logits_idx = logits.sort(dim=-1, descending=False)   # 升序
    V = logits.shape[-1]
    # !ref lab-topk +1
    kth = logits_sort.gather(1, (V - k).unsqueeze(1))
    logits_sort = logits_sort.masked_fill(logits_sort < kth, float("-inf"))
    probs_sum = logits_sort.softmax(dim=-1).cumsum(dim=-1)
    # !ref lab-topp
    mask = probs_sum <= (1 - p).unsqueeze(1)
    mask[:, -1] = False                                               # 至少留一个
    logits_sort = logits_sort.masked_fill(mask, float("-inf"))
    return torch.empty_like(logits).scatter_(-1, logits_idx, logits_sort)

z = torch.tensor([[2.0, 1.0, 0.5, 0.0, -1.0, -2.0]]) / 0.5
f = apply_top_k_top_p(z, torch.tensor([3]), torch.tensor([0.9]))
print(f[0].tolist())
print([round(v, 4) for v in f.softmax(-1)[0].tolist()])
```

```text title="sampling.py 的输出（PyTorch 2.2.2，CPU；节选「第九章第 1 节：过滤」一段）"
[4.0, 2.0, -inf, -inf, -inf, -inf]
[0.8808, 0.1192, 0.0, 0.0, 0.0, 0.0]
```

和第八章的手算一致：过滤后的 logits 是 [4, 2, −∞, −∞, −∞, −∞]，概率是 [0.8808, 0.1192, 0, 0, 0, 0]。

**说明**：

- [top-k](#lab-topk)：升序里下标 `V - k` 的那个数是第 k 大的，比它小的全部去掉。不想做 top-k 的行传 `k = V`，门槛就是最小的那个数，什么都不去掉；
- [top-p](#lab-topp)：升序累加，累加和不超过 `1 - p` 的那一段是「尾巴」，去掉。例子里升序的后三个概率是 0.0420、0.1142、0.8438，累加是 0.0420、0.1562、1；`1 - p` = 0.1，只有第一个不超过，所以只去掉 token 2，和从大到小数的结果一致。不想做 top-p 的行传 `p = 1`；
- 这个写法每行都要排序整个词表。它是对的，但慢，所以真实实现想方设法绕开排序。

### 2. 两种抽法

```python title="softmax 后抽样与 Gumbel-max（PyTorch，CPU）"
def sample_multinomial(logits, generator=None):
    probs = logits.softmax(dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).view(-1)

def sample_gumbel(logits, generator=None):
    u = torch.rand(logits.shape, generator=generator, dtype=torch.float64)
    g = -torch.log(-torch.log(u.clamp_min(1e-300)))
    return (logits.double() + g).argmax(dim=-1)

N = 200_000
big = f.expand(N, -1)
a = sample_multinomial(big, torch.Generator().manual_seed(0))
b = sample_gumbel(big, torch.Generator().manual_seed(0))
print((torch.bincount(a, minlength=6) / N).tolist())
print((torch.bincount(b, minlength=6) / N).tolist())
```

```text title="sampling.py 的输出（PyTorch 2.2.2，CPU；节选「第九章第 2 节：两种抽法」一段）"
[0.8824999928474426, 0.11749999970197678, 0.0, 0.0, 0.0, 0.0]
[0.8812549710273743, 0.11874499917030334, 0.0, 0.0, 0.0, 0.0]
```

两种抽法各抽 20 万次，其余四个 token 的频率都是 0。token 0 的频率，softmax 后抽样是 0.8825，Gumbel-max 是 0.8813，理论值是 0.8808。抽 20 万次时频率的标准差约为 0.0007，两者分别偏了 0.0017（约 2.3 个标准差）和 0.0005（不到 1 个标准差），是抽样误差的量级。

**说明**：

- 两种抽法用了同一个种子，但**逐次的结果不同**：它们消耗随机数的方式不一样（一个每行用 1 个随机数，一个每行用 V 个）。相同的只是分布。这就是「统计等价」：频率对得上，单次对不上；
- −∞ 的位置加上任何有限的噪声还是 −∞，永远不会被 argmax 选中，所以过滤和 Gumbel-max 可以直接接起来。

### 3. 每个请求一个 seed

用户给请求带上 `seed`，期望的是：同样的 prompt、同样的 seed，重跑得到同样的输出，**不管这一次和哪些别的请求拼在一批**。一个全局随机数发生器做不到：别的请求先抽，轮到它时发生器的状态就变了。

直接的做法是每个带 seed 的请求一个 `torch.Generator`：

```python title="每请求一个 generator 的 Gumbel-max（PyTorch，CPU）"
def sample_gumbel_per_request(logits, generators):
    """generators: {行号: torch.Generator}；没有的行用全局随机源。"""
    u = torch.rand(logits.shape, dtype=torch.float64)
    # !ref lab-gen-loop +1
    for i, gen in generators.items():
        u[i] = torch.rand(logits.shape[-1], generator=gen, dtype=torch.float64)
    g = -torch.log(-torch.log(u.clamp_min(1e-300)))
    return (logits.double() + g).argmax(dim=-1)

def run(batch_rows, my_index):
    gens = {my_index: torch.Generator().manual_seed(42)}
    logits = torch.stack(batch_rows)
    return [int(sample_gumbel_per_request(logits, gens)[my_index]) for _ in range(8)]

row, other = z[0], torch.randn(6)
print(run([row], 0))
print(run([other, row], 1))
print(run([row, other, other], 0))
```

```text title="sampling.py 的输出（PyTorch 2.2.2，CPU；节选「第九章第 3 节：每请求 seed」一段）"
[0, 0, 0, 0, 2, 0, 0, 2]
[0, 0, 0, 0, 2, 0, 0, 2]
[0, 0, 0, 0, 2, 0, 0, 2]
```

三次 `run` 里「我」的 8 个结果完全相同，不管它单独一批、排在第 1 行还是和另外两行拼在一起：它的噪声只来自自己的 generator。这里用的 `row` 是没过滤的那一行，所以结果里会出现 token 2。

代价在[那个循环](#lab-gen-loop)：带 seed 的请求要一行一行地生成噪声，批处理被拆开了；每个 generator 还是一个要跨步保存的对象。

### 4. 不存状态的噪声

换一个思路：不保存发生器，而是让第 i 个 token 的噪声直接由（seed，这个 token 在序列里的位置 pos，token 编号 i）**算**出来。把这三个数喂给一个散列函数，输出当作均匀随机数：

```python title="由 (seed, pos, token) 直接算出噪声的 Gumbel-max（纯 Python）"
def _splitmix64(z):
    mask = (1 << 64) - 1
    z = (z + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return z ^ (z >> 31)

def counter_uniform(seed, pos, token_id):
    h = _splitmix64(seed & ((1 << 64) - 1))
    h = _splitmix64(h ^ pos)
    h = _splitmix64(h ^ token_id)
    return ((h >> 11) + 0.5) / (1 << 53)          # (0, 1) 开区间

def sample_gumbel_counter(logits_row, seed, pos, temperature=1.0):
    best, best_i = -math.inf, -1
    for i, zi in enumerate(logits_row.tolist()):
        if zi == -math.inf:
            continue
        # !ref lab-greedy
        if temperature != 0.0:
            u = counter_uniform(seed, pos, i)
            zi = zi / temperature - math.log(-math.log(u))
        if zi > best:
            best, best_i = zi, i
    return best_i

print([sample_gumbel_counter(z[0], seed=42, pos=p) for p in range(10)])
print([sample_gumbel_counter(z[0], seed=42, pos=p) for p in range(10)])
print([sample_gumbel_counter(z[0], seed=43, pos=p) for p in range(10)])
print(sample_gumbel_counter(z[0], seed=42, pos=0, temperature=0.0))
cnt = [0] * 6
for s in range(20000):                              # f 是上面过滤后的那一行
    cnt[sample_gumbel_counter(f[0], seed=s, pos=0)] += 1
print([c / 20000 for c in cnt])
```

```text title="sampling.py 的输出（PyTorch 2.2.2，CPU；节选「第九章第 4 节：不存状态的噪声」一段）"
[0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
[0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
[0, 0, 0, 4, 0, 0, 0, 0, 0, 0]
0
[0.884, 0.116, 0.0, 0.0, 0.0, 0.0]
```

前两行完全相同（同一个 seed 重跑），第三行换了 seed，与它们不同；第四行是温度为 0 时的结果，是 logit 最大的 token 0；最后一行是 20000 个不同的 seed 在过滤后的那一行上各抽一次的频率，0.884 和 0.116，理论值是 0.8808 和 0.1192（抽 20000 次时频率的标准差约为 0.0023）。前三行用的是没过滤的 `z[0]`，所以第三行里出现了概率只有 0.0021 的 token 4。

**说明**：

- 结果只由（seed，pos，logits）决定，和 batch 里有谁、这一行排在第几行、kernel 把词表切成多大的块都无关；
- 没有要保存的状态：每个请求只要记一个 64 位的 seed；
- 所有请求走同一个 kernel，不需要把带 seed 的行单独拿出来；
- [温度为 0 时跳过噪声](#lab-greedy)，就是贪心。

vLLM v0.35.0 的 Gumbel kernel 用的就是这个思路，散列函数换成了 MurmurHash3。没给 seed 的请求，入队时随机分配一个。

## 十、vLLM 的采样实现与每步的选择

### 1. 一步里采样的流水

采样由 model runner 在模型 `forward` 之后调用（`vllm/v1/worker/gpu/model_runner.py` 的 `self.sampler(logits, input_batch)`）。`Sampler.sample` 分三段：

```python title="vllm/v1/worker/gpu/sample/sampler.py：Sampler.sample（v0.35.0，节选）"
# !ref smp-params +10
processed_logits = self.apply_sampling_params(
    logits,
    expanded_idx_mapping,
    idx_mapping,
    idx_mapping_np,
    pos,
    input_ids,
    expanded_local_pos,
    seq_lens_upper_bound_np,
    skip_top_k_top_p=True,
)
# !ref smp-topk +2
top_k, top_p, has_topp_only_rows = self.sampling_states.get_top_k_top_p(
    expanded_idx_mapping, idx_mapping_np, logits.shape[-1]
)
# !ref smp-elig +5
fused_sampler_eligible = not (
    (top_k is None and top_p is None)
    or (return_logprobs and self.logprobs_mode in PROCESSED_LOGPROBS_MODES)
    or self.sampling_states.any_greedy(idx_mapping_np)
    or self.sampling_states.any_explicit_seed(idx_mapping_np)
)
# !ref smp-use +2
use_fused_sampler = (
    self.use_flashinfer or self.use_xpu_sampler
) and fused_sampler_eligible
```

1. [前处理](#smp-params)：logit bias、各种惩罚、temperature、min-p，全部原地改 logits。**top-k / top-p 先跳过**（`skip_top_k_top_p=True`），因为后面两条路处理它们的方式不同；
2. [取出这一批的 k 和 p](#smp-topk)：这一批没有任何请求开 top-k，`top_k` 就是 `None`；top-p 同理；
3. [算这一批能不能走融合采样](#smp-elig)，[再与上启动时的探测结果](#smp-use)。源码在这一段上方的注释是 `Don't use a fused sampler if no requests use top_k/top_p, if there are any greedy requests or per-request seeds, or if post-processed logprobs need to be returned for any requests`。

然后分两条路：

```python title="vllm/v1/worker/gpu/sample/sampler.py：Sampler._sample_random（v0.35.0，节选）"
if use_fused_sampler:
    if self.use_flashinfer:
        sampled = flashinfer_sample(processed_logits, top_k, top_p).to(
            torch.int64
        )
    else:  # Use XPU sampler
        sampled, _ = xpu_sample(processed_logits, top_k, top_p)
else:
    processed_logits = apply_top_k_top_p(
        processed_logits, top_k, top_p, has_topp_only_rows=has_topp_only_rows
    )
    sampled = gumbel_sample(
        processed_logits,
        expanded_idx_mapping,
        self.sampling_states.temperature.gpu,
        self.sampling_states.seeds.gpu,
        pos,
        apply_temperature=False,
        is_drafting=False,
        use_fp64=self.use_fp64_gumbel,
    )
return sampled, processed_logits
```

- **融合采样**：一个 kernel 同时完成「top-k / top-p 过滤」和「抽样」，中间不产出过滤后的 logits；
- **分步采样**：先一个 kernel 把过滤结果写回 logits，再一个 Gumbel kernel 抽样。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM v0.35.0 一步采样的两条路与分叉点
flowchart TB
    LG["<b>logits</b><br/>• 每个请求一行，V 个数"]
    PRE["<b>前处理（原地）</b><br/>• logit bias、惩罚、屏蔽词<br/>• temperature<br/>• min-p"]
    DEC{"这一批能走融合采样？"}
    FUS["<b>融合采样</b><br/>• flashinfer_sample 或 xpu_sample<br/>• 过滤和抽样在一个 kernel 里<br/>• 随机数来自库自己或设备默认的发生器"]
    FIL["<b>过滤</b><br/>• apply_top_k_top_p<br/>• 不要的 logit 置为负无穷"]
    GUM["<b>Gumbel-max 抽样</b><br/>• gumbel_sample<br/>• 噪声由 seed、位置、token 编号算出<br/>• temperature 为 0 的行直接 argmax"]
    OUT["<b>sampled</b><br/>• 每个请求一个 token 编号"]
    LG --> PRE --> DEC
    DEC -- "是" --> FUS --> OUT
    DEC -- "否" --> FIL --> GUM --> OUT
```

### 2. 四个排除条件

[`fused_sampler_eligible`](#smp-elig) 里四个条件任一成立，这一批就不走融合采样：

| 条件 | 这一批的什么属性 | 为什么融合采样做不了 |
|---|---|---|
| `top_k is None and top_p is None` | 没有任何请求开 top-k 或 top-p | 没有东西可融合；`flashinfer_sample` 开头就断言 k 和 p 不能都是 `None`。Gumbel kernel 直接抽就行 |
| 要返回处理后的 logprobs | 有请求要 logprobs，且 `logprobs_mode` 是 `processed_logits` 或 `processed_logprobs` | 要的是**过滤之后**的 logits，融合 kernel 不产出这个中间结果 |
| `any_greedy` | 有请求的 temperature 是 0 | 融合 kernel 对每一行都随机抽，没有「这一行取最大」的分支 |
| `any_explicit_seed` | 有请求显式带了 `seed` | 融合 kernel 的随机数不受每请求的 seed 控制 |

表：一批请求不走融合采样的四个条件（`Sampler.sample`，vLLM v0.35.0）

**带 seed 的请求为什么不能进融合 kernel**：两条路的噪声来源不同。

- Gumbel kernel 的噪声是 `murmur3(seed, pos, token 编号)`，seed 来自 `SamplingStates.seeds` 里这个请求的那一格。请求带了 `seed` 就用它的，没带就入队时随机取一个；
- `flashinfer_sample` 调 FlashInfer 的三个采样函数时没有传任何种子，它的 `generators` 参数在函数体里没有被用到；
- `xpu_sample` 的文档字符串写明：`The noise comes from the device's default generator, so per-request generators aren't supported`。

所以 `SamplingStates` 专门留了一个标记，注释是 `Tracks whether seed was set explicitly by the user, so callers can fall back from RNG paths that don't honor per-request seeds`：

```python title="vllm/v1/worker/gpu/sample/states.py：SamplingStates.add_request（v0.35.0，节选）"
seed = sampling_params.seed
self.seeds_set[req_idx] = seed is not None
if seed is None:
    seed = np.random.randint(_NP_INT64_MIN, _NP_INT64_MAX)
self.seeds.np[req_idx] = seed
```

**这四个判断读的是什么**：`any_greedy` 和 `any_explicit_seed` 各是一行 NumPy：

```python title="vllm/v1/worker/gpu/sample/states.py：any_greedy 与 any_explicit_seed（v0.35.0）"
def any_greedy(self, idx_mapping_np: np.ndarray) -> bool:
    return bool(np.any(self.temperature.np[idx_mapping_np] == 0.0))

def any_explicit_seed(self, idx_mapping_np: np.ndarray) -> bool:
    return bool(np.any(self.seeds_set[idx_mapping_np]))
```

每个请求的采样参数存两份：一份在 GPU 上给 kernel 读（`.gpu`），一份在 CPU 上的 NumPy 数组里（`.np`）。每步的判断只读 CPU 那一份，不需要等 GPU，也不发起 kernel。这和 all-reduce 的 `should_*` 只读元信息是同一个要求。

**一批的选择是全批一起定的**：只要有一个请求带 seed，整批（包括其他几十个普通请求）都走分步采样。

### 3. 启动时的探测

`use_flashinfer` 和 `use_xpu_sampler` 在 `Sampler.__init__` 里定，之后不变：

```python title="vllm/v1/worker/gpu/sample/sampler.py：Sampler.__init__（v0.35.0，节选）"
self.use_flashinfer = (
    not return_sampling_mask and flashinfer_sampler_supported()
)
# The XPU kernel draws fp32 exponential noise, so it can't honor fp64.
self.use_xpu_sampler = (
    not return_sampling_mask and not use_fp64_gumbel and xpu_sampler_supported()
)
```

`flashinfer_sampler_supported()`（`vllm/v1/sample/ops/topk_topp_sampler.py`）按顺序检查：

1. 平台是 CUDA；
2. `VLLM_USE_FLASHINFER_SAMPLER` 没有被设成 0（默认开）；
3. FlashInfer 可用；
4. compute capability 在 FlashInfer 支持的范围内；
5. GPU 的 SM 数多于 16（源码注释：FlashInfer 0.7 起在不多于 16 个 SM 的设备上拒绝多 CTA 的 top-k 掩码）；
6. FlashInfer 的 JIT 能给当前 GPU 和 CUDA 工具链生成代码。

第 3 到 6 项不过时：用户**显式**设了 `VLLM_USE_FLASHINFER_SAMPLER=1` 就抛 `RuntimeError`；没设就打一条警告并返回 `False`。「默认值可以静默回退，用户点名要的不能」这条规矩，在[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)里展开。

### 4. 融合采样：`flashinfer_sample` 与 `xpu_sample`

```python title="vllm/v1/sample/ops/topk_topp_sampler.py：flashinfer_sample（v0.35.0，节选）"
assert not (k is None and p is None)
if k is None:
    # Top-p only.
    probs = logits.softmax(dim=-1, dtype=torch.float32)
    next_token_ids = flashinfer.sampling.top_p_sampling_from_probs(
        probs, p, deterministic=True
    )
elif p is None:
    # Top-k only.
    probs = logits.softmax(dim=-1, dtype=torch.float32)
    next_token_ids = flashinfer.sampling.top_k_sampling_from_probs(
        probs, k, deterministic=True
    )
else:
    # Both top-k and top-p.
    next_token_ids = flashinfer.sampling.top_k_top_p_sampling_from_logits(
        logits, k, p, deterministic=True
    )

return next_token_ids.view(-1)
```

这里又按这一批的属性分了三岔：只有 top-p、只有 top-k、两者都有。函数的文档字符串说明了它快在哪：`this function is faster because it avoids sorting the logits tensor via rejection sampling`，即用拒绝采样绕开排序，统计上和「先过滤再按权重抽」等价。

`xpu_sample` 调的是 Intel GPU 上的一个融合 kernel `torch.ops.vllm.xpu_topk_topp_sampler`。它从设备默认发生器里取出当前状态（种子和偏移）传给 kernel，kernel 用完后 Python 一侧把偏移往前推 `logits.numel()`（向上取到 4 的倍数），让之后的随机数不重复。

### 5. 分步采样的过滤：`apply_top_k_top_p` 的几种实现

`apply_top_k_top_p` 自己也是一个小分发，不过大部分在导入时就定了：

| 条件 | 实现 | 做法 |
|---|---|---|
| 装了 Triton | `apply_top_k_top_p_triton`（`topk_topp_triton.py`） | 不排序整行，用基于 pivot（门槛值）的截断与选择找出要保留的那些。文件头注明算法来自论文 Qrita: High-performance Top-k and Top-p Algorithm for GPUs using Pivot-based Truncation and Selection（arXiv 2602.01518） |
| CPU，架构是 ARM、POWER 或 s390x | `apply_top_k_top_p_cpu` | C++ kernel（`cpu_topk_sampling`、`cpu_topp_sampling`、`cpu_topk_topp_sampling`），三分搜索找门槛 |
| 其余 | `apply_top_k_top_p_pytorch` | 第九章那个排序的写法。在 CPU 上且只有 top-k 时改用 `apply_top_k_only`：`topk` 取出最大的若干个，不排整行 |

表：`apply_top_k_top_p` 的三种实现（vLLM v0.35.0）

Triton 版内部还有一处每步的选择：

```python title="vllm/v1/sample/ops/topk_topp_triton.py：apply_top_k_top_p_triton（v0.35.0，节选）"
use_split = (
    topp_enabled and batch_size <= _SPLIT_MAX_BATCH and logits.device.type == "cuda"
)
if use_split and not topk_enabled:
    _apply_topp_split(logits, None, p_ptr, mask_value, num_sm)
    return logits
```

`_SPLIT_MAX_BATCH` 是 64。主 kernel 每行一个程序，只做 top-p 时要对整个词表扫好几遍；batch 小的时候 GPU 上大部分 SM 闲着，于是换一套把**一行切成几段并行扫**的 kernel。batch 大于 64 时每行一个程序已经能占满 GPU，就不切。这是「看这一批的大小才能定」的又一个例子。Triton kernel 的写法见[《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)。

### 6. 分步采样的抽样：`gumbel_sample`

`gumbel_sample`（`vllm/v1/worker/gpu/sample/gumbel.py`）是两个 Triton kernel：

1. `_gumbel_sample_kernel`：网格是（token 行数 × 块数），块大小 1024。每个程序读一行 logits 的一块，加噪声，求块内最大值和它的位置，写进两个 `[行数, 块数]` 的小表；
2. `_gumbel_combine_kernel`：每行一个程序，在这一行各块的最大值里取最大，输出对应的 token 编号。

Llama 3 的词表是 128256，切成 126 块。噪声的计算：

```python title="vllm/v1/worker/gpu/sample/gumbel.py：gumbel_noised_argmax（v0.35.0，节选）"
if temp != 0.0:
    if IS_DRAFTING:
        pos = pos + _DRAFT_NOISE_SALT
    if USE_FP64:
        u = murmur3_uniform64(seed, pos, keys)
        gumbel_noise = -tl.log(-tl.log(u))
    else:
        # !ref gum-u
        u = murmur3_uniform32(seed, pos, keys)
        # Draw the large-noise tail (which decides the argmax winner) from
        # u -> 0, where fp32 has fine resolution. Avoid backend-specific
        # log1p while preserving precision in the winning tail.
        gumbel_noise = -tl.log(-_log1p_neg_stable(u))
    logits = tl.where(mask, logits + gumbel_noise, float("-inf"))

return tl.max(logits, axis=0, return_indices=True)
```

**说明**：

- [`u` 由三个数散列得到](#gum-u)：这个请求的 `seed`、这个 token 在序列里的位置 `pos`、词表里的编号 `keys`。和第九章第 4 节的做法一一对应；
- `temp == 0.0` 的行整个 `if` 不进，最后的 `tl.max` 就是 argmax。所以一批里有贪心请求时，分步采样这条路不需要再分叉；
- fp32 下不是直接算 `-log(-log(u))`，而是换了一个在 u 接近 0 处精度更好的等价式。argmax 的赢家往往是噪声特别大的那个，正落在这一段；
- 投机解码的草稿模型采样时给 `pos` 加一个偏移（`_DRAFT_NOISE_SALT`，2 的 30 次方），让草稿和主模型用的噪声不重合。

块内求最大再合并是一个两级规约，写法见[《共享内存与 reduction》](/shared-memory-reduction-and-softmax.html)。

### 7. CPU 上的采样

CPU 平台用另一套 runner 和采样器（`vllm/v1/worker/cpu/sampler.py`）。它的 `_sample_random` 开头是 `assert not use_fused_sampler`：CPU 上**没有**把过滤和抽样融在一起的采样，源码里留着一条 TODO。固定走分步：`apply_top_k_top_p`（上表的第二或第三行），然后 `torch.ops._C.gumbel_sample_cpu`，一个和 GPU 版参数相同的 C++ kernel。

`csrc/cpu/sampling_kernels.cpp` 里还有两个算子，由 `tests/kernels/test_cpu_fused_sampling.py` 测试：

- `greedy_argmax(logits)`：每行取最大；
- `fused_gumbel_argmax(logits, seeds)`：每行一个 seed，噪声是 `SplitMix64(seed, i)`。这里的「融合」指的是**生成噪声和求 argmax 在一趟循环里完成**，不分配 `[B, V]` 的噪声张量（测试里有一项专门检查没有中间分配），和 GPU 上「过滤 + 抽样」的融合不是一回事。v0.35.0 的 `vllm/` 目录下没有 Python 代码调用它。

### 8. 判断表

| 这一批请求的属性 | CUDA，FlashInfer 采样可用 | CUDA，FlashInfer 采样不可用 | CPU |
|---|---|---|---|
| 都开了 top-k 或 top-p，都没带 seed，temperature 都不为 0，不要处理后的 logprobs | 融合：`flashinfer_sample` | 分步：Triton 过滤 + Gumbel | 分步：CPU 过滤 + `gumbel_sample_cpu` |
| 同上，但混进一个 temperature = 0 的请求 | 分步 | 分步 | 分步 |
| 同上，但混进一个带 `seed` 的请求 | 分步 | 分步 | 分步 |
| 有请求要 logprobs，且 `logprobs_mode` 是处理后的 | 分步 | 分步 | 分步 |
| 没有任何请求开 top-k 或 top-p | Gumbel（过滤是空操作） | Gumbel | `gumbel_sample_cpu` |
| 全是贪心 | Gumbel kernel 里每行都走 argmax | 同左 | 同左 |

表：一批请求的属性对应的采样路径（vLLM v0.35.0）

XPU 平台把第一列的 `flashinfer_sample` 换成 `xpu_sample`，其余相同；启动参数要求 fp64 的 Gumbel 噪声时 XPU 的融合采样也不启用。

## 十一、把一种新的融合采样 kernel 接进 vLLM

### 1. 要改的四处

照 FlashInfer 和 XPU 两个现成的例子：

| 位置 | 写什么 |
|---|---|
| `vllm/v1/sample/ops/topk_topp_sampler.py` | 两个函数。`xxx_sampler_supported() -> bool`：启动时调一次，检查平台、开关、硬件，决定能不能用。`xxx_sample(logits, k, p)`：`logits` 是 `[N, V]`，`k`、`p` 是 `[N]` 或 `None`，返回 `[N]` 的 token 编号 |
| `Sampler.__init__` | `self.use_xxx = not return_sampling_mask and xxx_sampler_supported()`。kernel 不能满足的启动参数（比如 fp64 噪声）也在这里排除 |
| `Sampler.sample` | 把 `self.use_xxx` 加进 `use_fused_sampler` 的那个「或」里。kernel 比现有的多一条限制，就往 `fused_sampler_eligible` 里加一条；少一条（比如它能按每请求的 seed 出噪声），就让那一条对它不生效 |
| `Sampler._sample_random` | 在 `if use_fused_sampler:` 下加一个分支 |

表：加一种融合采样 kernel 要改的四处（vLLM v0.35.0）

kernel 是运行时编译的（Triton、JIT）时，还要登记预热（`register_top_k_top_p_warmups` 是现成的例子），不然第一个请求要等编译。

### 2. kernel 要满足的契约

1. **统计等价，不要求逐位相等**。对每一行，输出 token i 的概率要等于「先按 k、p 过滤，再 softmax」给 i 的概率。不同实现用不同的随机数、不同的算法（排序、找门槛、拒绝采样），逐次结果没有可比性；
2. **支撑集必须严格**。被 top-k / top-p 去掉的 token、输入里已经是 −∞ 的 token（语法约束、屏蔽词留下的），一次都不能抽到。这一条是硬的，不是统计意义上的；
3. **`k`、`p` 任一可以是 `None`**，表示这一批没人用；某一行不用 top-k 时它的 k 等于词表大小，不用 top-p 时 p 等于 1；
4. **坏输入不能崩**。logits 被污染时也要返回合法范围内的编号。`tests/v1/sample/test_topk_topp_sampler.py` 的 `TestFlashInferTopkToppRobustness` 专门测这个（测试里的说法是 `flashinfer_sample must return valid ids even on poisoned logits`）；
5. **不要回读 GPU**。`apply_top_k_only` 的文档字符串提醒过：GPU 到 CPU 的同步会损害异步调度的性能；
6. **说清随机数从哪来**。做不到按请求的 seed 出噪声，就留在 `any_explicit_seed` 的排除范围里；做得到，要保证结果不依赖这一行在 batch 里的位置。

### 3. 测试怎么写

等价性不能用 `allclose`。v0.35.0 的做法是抽很多次，对频率做卡方拟合优度检验：

```python title="tests/v1/sample/test_topk_topp_sampler.py：TestFlashInferDistributionMatch（v0.35.0，节选）"
class TestFlashInferDistributionMatch:
    """Chi-square goodness-of-fit: FlashInfer and PyTorch-native samplers
    both reproduce the expected token distribution after top-k / top-p.
    ...
    Each impl is compared to the theoretical distribution (softmax of
    filtered logits); if both pass they are statistically equivalent
    to each other by transitivity.
    """

    VOCAB = 32
    N_SAMPLES = 50_000
    ALPHA = 1e-6
```

**说明**：

- 参照物是**理论分布**（过滤后 logits 的 softmax），不是另一个实现的输出。每个实现各自和理论分布比，都通过就互相等价；
- 词表取小（32），每个 token 才有足够多的样本；
- 显著性水平取得很小（一百万分之一）。检验本身有随机性，水平取 0.05 的话每跑 20 次就会误报一次，CI 上不可用；
- 参数组合覆盖只有 top-k、只有 top-p、两者都有（测试里是 7 组）。

## 十二、「每步才定」的共同结构与代价

### 1. 共同结构

| | all-reduce | 采样 |
|---|---|---|
| 判断依据 | 这次调用的张量：字节数、dtype、形状 | 这一批请求：有没有 top-k / top-p、贪心、seed、要不要处理后的 logprobs |
| 判断写在哪 | `CudaCommunicator.all_reduce` 里的一串 `if` | `Sampler.sample` 里的 `fused_sampler_eligible` |
| 谁回答「接不接」 | 每个候选自己的 `should_*` 方法 | 调用方统一判断（候选少，条件相同） |
| 启动时定的部分 | 每个候选的 `disabled`（硬件、拓扑、库） | `use_flashinfer`、`use_xpu_sampler` |
| 兜底 | pynccl，再到 `torch.distributed` | 过滤 + Gumbel |
| 判断读什么 | 张量的元信息 | CPU 上的 NumPy 数组 |

表：all-reduce 与采样在选择结构上的对应

两处都是**两级**：启动时把「这台机器上永远不可能用」的候选排除掉，存成一个布尔值；每步在剩下的里面按输入选。能在启动时排除的尽量在启动时排除，留到每步的只有真正依赖输入的那一小部分。

### 2. 代价

**1、每步多几次判断。** all-reduce 每次调用要过若干个 `should_*`，每个是几次 Python 属性访问和比较；Llama 3 8B 每步 65 次 all-reduce。采样每步一次，读几个 NumPy 数组。这些判断都不碰 GPU，但它们在 Python 里，排在每一步的 CPU 时间里。

**2、所有候选都要常驻。** 启动时不知道之后会遇到多大的消息，所以每个可能用到的候选都要把缓冲区建好。H100、TP = 4、默认开关下每个 rank：

- custom all-reduce：数据缓冲区 16 MiB、`rank_data` 8 MiB，再加同步区和 8 MiB 的临时区；多播可用时，同一个类还给 all-gather 和 reduce-scatter 预留一块 16 MiB × 6 = 96 MiB 的对称内存；
- PyTorch 对称内存：32 MiB；
- FlashInfer：一个按 `max_token_num` 定大小的工作区；
- NCCL：communicator 和它的通道缓冲区。

显存不算多，但启动时间里有它们各自的探测、交换句柄、（FlashInfer PCIe IPC 的）调优。

**3、结果可能随 batch 的组成而变。** 同一个请求：

- 和不同的请求拼批，T 不同，all-reduce 走的实现不同，浮点加法顺序不同，隐藏状态的末位可能不同；
- 和一个带 seed 的请求拼在一批，就从融合采样换到分步采样，用的随机数不同，抽到的 token 可能不同（分布相同）。

需要「同一个请求不管和谁拼批，输出都一样」时，all-reduce 一侧用 `VLLM_BATCH_INVARIANT=1` 把顺序不固定的候选全部关掉；采样一侧给请求带上 `seed`，它所在的批就都走由（seed，位置）决定噪声的 Gumbel kernel。

**4、测试矩阵变大。** 每个候选都要测，候选之间的边界（正好等于上限的消息、混合批）也要测。

### 3. 和 CUDA Graph、编译的配合

**采样在图外。** CUDA Graph 捕获的是模型的 `forward`；采样在 `forward` 返回之后由 model runner 调用，每步都真的执行那段 Python，判断每步都做。CUDA Graph 的原理见[《GPU 执行：如何让每个 Token 算得更快？》的「CUDA Graph：静态执行图捕获与重放」一节](/gpu-execution-kernels-and-graphs.html#2-cuda-graph静态执行图捕获与重放)。

**all-reduce 在图内，判断在捕获时固定。** all-reduce 在 `forward` 里面。捕获一张图时，Python 代码完整执行一遍，`CudaCommunicator.all_reduce` 的判断链走一遍，被选中的那个实现发起的 kernel 被录进图里。之后重放这张图时，Python 不再执行，判断链也就不再走，每次重放用的都是捕获时选中的实现。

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

### 4. 和前面几类算子的对比

| 算子 | 选择的依据 | 什么时候定 | 结果存在哪 | 运行中能换吗 | 没被选中的实现占资源吗 |
|---|---|---|---|---|---|
| RMSNorm、激活 | 平台 | 构造层时 | 层对象上的一个方法引用 | 不换 | 不占 |
| 低比特线性层 | 权重格式、硬件 | 构造层时选，加载权重后按它重排 | 层对象上的 kernel，和重排过的权重 | 不能：权重已经排成它要的样子 | 不占 |
| attention 后端 | 平台、模型配置 | 构造 attention 层时 | 层对象上的后端实例，和按它分配的 KV cache | 不能：KV cache 已经按它的形状分配 | 不占 |
| all-reduce | 本次消息的大小、dtype | 每次调用（或每张图、每个编译范围） | 不存 | 每次都可能换 | 占：每个候选的缓冲区常驻 |
| 采样 | 本批请求的采样参数 | 每步 | 不存 | 每步都可能换 | 几乎不占（kernel 代码和预热） |

表：选择发生的三个时间点及其后果

MoE 层每步按 token 数查一次分块参数，属于同一类「每步才定」，见[《MoE 层》](/moe-layer-operators.html)。

## 十三、测试与验收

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

### 2. 采样的测试

| 文件 | 测什么 |
|---|---|
| `tests/v1/sample/test_topk_topp_sampler.py` | 过滤的各实现互相一致（`test_topk_impl_equivalence`）；Triton 过滤对各种 k、p、batch、词表大小、非连续输入；FlashInfer 采样的健壮性和分布检验；CPU 过滤 kernel；`flashinfer_sampler_supported` 的回退 |
| `tests/v1/worker/test_gpu_gumbel_sample.py` | Gumbel kernel：散列函数的已知答案、分布（50 万次采样、20 万词表、长尾分布）、temperature 为 0 返回 argmax、概率为 0 的 token 从不被抽到、词表大小不是块大小整数倍、草稿用独立的噪声流 |
| `tests/v1/worker/test_gpu_sampler_flags.py` | 每请求的标记：哪些请求需要前处理、`has_topp_only_rows` |
| `tests/kernels/test_cpu_fused_sampling.py` | CPU 的 `greedy_argmax`、`fused_gumbel_argmax`：和 `argmax` 逐位比、卡方检验、相同 seed 结果相同、不同 seed 结果不同、不分配中间张量 |

表：采样相关的测试文件（vLLM v0.35.0）

采样测试分四类，写新 kernel 时都要有：

1. **确定的部分逐位比**：过滤（哪些位置变成 −∞）是确定的，各实现之间可以直接比；贪心和 `argmax` 比；
2. **随机的部分做分布检验**：卡方或 z 分数，和理论分布比；
3. **可复现性**：同一个（seed，位置）两次结果相同，不同 seed 不同；
4. **支撑集**：概率为 0 的 token 一次都不出现。

### 3. 确认选中了谁

- all-reduce：启动日志里有一行 `Using [...] all-reduce backends (in dispatch order) for group 'tp:0' out of potential backends: [...]`，列出这个组**可用**的候选。它不告诉你某一次调用走了谁；要知道，就拿第五章的判断表和当时的 T 对；
- 采样：FlashInfer 可用时启动日志有 `Using FlashInfer for top-p & top-k sampling.`；不可用时是一条 `FlashInfer top-p/top-k sampling unavailable: ...; falling back.` 的警告。某一步走没走融合，看这一批里有没有四个排除条件里的任何一个；
- 融合 pass：打开调试日志后每个 pass 会报告替换了多少处模式。

按症状排查的顺序见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

## 十四、本文小结

- **为什么每步才能定**：all-reduce 的最优实现取决于消息大小，消息大小取决于这一步的 token 数；融合采样能不能用取决于这一批里有没有贪心、带 seed、要处理后 logprobs 的请求。这些启动时都不知道。
- **结构**：两级。启动时每个候选探测一次，结果存成 `disabled` 一类的布尔值；每次调用按固定顺序问 `should_*`，第一个答应的执行，最后一个候选无条件接。判断只读元信息或 CPU 上的数组，不碰 GPU。
- **all-reduce 的三类数据通路**：直接读对方显存（固定开销最小，要 P2P）、交换机多播（大消息带宽高，要 NVSwitch）、NCCL（什么都接）。vLLM v0.35.0 的 `CudaCommunicator` 里有 8 个候选加一个 `torch.distributed` 兜底；各自的范围是一张按 compute capability 和卡数查的上限表，有的是一个上限，有的是两段，QuickReduce 是下限。
- **开编译时**：all-reduce 和后面的 RMSNorm 被换成一个融合 kernel，只对 token 数不超过 `max_token_num` 的编译范围生效；范围之外仍走判断链。
- **采样的两条路**：融合（FlashInfer 或 XPU 的一个 kernel 做完过滤和抽样）和分步（Triton 过滤 + Gumbel kernel）。Gumbel kernel 的噪声由（seed，位置，token 编号）散列得到，所以能按请求复现、能和贪心混批；融合 kernel 的随机数不受每请求的 seed 控制，所以带 seed 的批不走它。
- **代价**：每步的判断开销、所有候选的缓冲区常驻、同一个请求的结果可能随拼批对象而变（`VLLM_BATCH_INVARIANT` 和每请求 seed 分别管住两侧）、测试矩阵变大。
- **和图、编译的关系**：采样在 CUDA Graph 之外，每步都判断；all-reduce 在图内，判断在捕获每张图时做一次并固定，所以 `should_*` 只能依赖捕获时就确定的东西。

**落地顺序**（加一种 all-reduce 候选时）：

1. 先写 kernel 和一个只在两个进程间跑通的最小测试，和直接相加逐位比；
2. 写 `__init__` 的探测，默认 `disabled = True`，逐项放开；
3. 写 `should_use`，上限先取保守值，配一组不需要多卡的边界测试；
4. 加环境变量（默认关），接进 `CudaCommunicator.__init__` 和日志；
5. 在判断链上先放在 pynccl 之前的最后一位，跑通一个模型；
6. 做基准，定上限和它在链上的位置，把数据写进注释；
7. 再处理 CUDA Graph（`capture`）、批不变（顺序固定吗）、和融合 pass 的关系。

**落地顺序**（加一种融合采样 kernel 时）：

1. 写 kernel，先过支撑集测试和健壮性测试；
2. 过分布检验（只有 top-k、只有 top-p、两者都有）；
3. 写 `xxx_sampler_supported`，接进 `Sampler.__init__`；
4. 接进 `sample` 和 `_sample_random`，核对四个排除条件哪些对它仍然成立；
5. 登记预热。

**配套代码**：`ai-learning-labs` 仓库的 `operator-development/per-step-selection/` 下有两个脚本，`allreduce_dispatch.py`（第二、三章）和 `sampling.py`（第八、九章），只依赖 PyTorch，在笔记本 CPU 上即可运行：all-reduce 部分用张量列表模拟多个 rank，验证的是数值和分发逻辑。本文涉及的真实实现对硬件的要求：

- CPU 的共享内存 all-reduce 和 CPU 采样 kernel：不需要 GPU；
- custom all-reduce：至少 2 张能 P2P 的 NVIDIA 卡；
- PyTorch 对称内存和 FlashInfer 的 `mnnvl` 后端：带 NVSwitch 的多卡机器；
- QuickReduce、AITER 的 custom all-reduce：AMD 显卡（QuickReduce 限 MI300 系列）；
- FlashInfer 采样：一张 SM 数多于 16 的 NVIDIA 卡。

## 十五、自测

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

5. 第八章的手算例子，把 top-p 改成 0.8，其余不变，最后保留几个 token，概率各是多少？

   <details markdown="1"><summary>答案</summary>
   只保留 token 0，概率 1。top-k = 3 之后 token 0 的概率是 0.8438，已经达到 0.8，最小前缀只有它一个。按升序实现核对：`1 - p` = 0.2，升序累加是 0.0420、0.1562、1，前两个都不超过 0.2，去掉 token 2 和 token 1。
   </details>

6. 一批 32 个请求，全部是 temperature = 0.7、top-p = 0.9、不带 seed、不要 logprobs，运行在 FlashInfer 采样可用的 H100 上。这时再进来一个 temperature = 0 的请求，和它们拼成一批。先到的那 32 个请求的采样路径变不变？它们输出的分布变不变？

   <details markdown="1"><summary>答案</summary>
   路径变：`any_greedy` 为真，整批不走融合采样，改走「Triton 过滤 + Gumbel kernel」。分布不变：两条路统计等价。逐次的 token 可能不同，因为随机数来源换了。
   </details>

7. 为什么 `should_*` 这类判断函数不能依赖张量里的数值（比如「全是 0 就跳过」）？给出两个理由。

   <details markdown="1"><summary>答案</summary>
   第一，读数值要等 GPU 算完并把数据拿回 CPU，每次 all-reduce 都同步一次，开销远大于判断本身。第二，all-reduce 在 CUDA Graph 里时，判断只在捕获那一次执行，重放时不再执行；捕获时的数值和重放时的数值不同，依赖数值的答案在重放时不成立。另外，各 rank 手里的数值不同，依赖数值会让各 rank 选出不同的实现，通信直接挂死。
   </details>

[^q0]: 线性层和 attention 的实现绑的是持久的东西（重排过的权重、按后端形状分配的 KV cache），这些东西启动时就有，而且定了之后换不了。all-reduce 和采样绑的是本步输入的属性：一次 all-reduce 的最优实现取决于消息字节数，Llama 3 8B 上从 1 个 token 的 8 KiB 到 8192 个 token 的 64 MiB；融合采样能不能用取决于这一批里有没有贪心请求、带 seed 的请求、要处理后 logprobs 的请求。这些每步都在变，启动时无从得知。详见[第二章](#二all-reduce-算什么)、[第十章](#十vllm-的采样实现与每步的选择)。
[^q1]: 写在调用路径上：all-reduce 是 `CudaCommunicator.all_reduce` 里按固定顺序排的一串 `if`，每个候选用自己的 `should_*` 方法回答接不接；采样是 `Sampler.sample` 里的 `fused_sampler_eligible`，四个条件任一成立就不走融合采样。代价有四项：每步多几次 Python 里的判断；所有候选的缓冲区都要在启动时建好并常驻；同一个请求的结果可能随拼批对象而变；测试矩阵变大。详见[第五章](#五什么时候选哪种all-reduce)、[第十二章](#十二每步才定的共同结构与代价)。
[^q2]: 编译不是只产出一份图，而是按 token 数范围各产出一份。一个范围内消息大小的上界已知，融合 pass 用 `is_applicable_for_range` 回答「这个范围的上界不超过 `max_token_num` 才生效」（H100、TP = 4、Llama 3 8B 上是 256 个 token）。生效的范围里 all-reduce 和 RMSNorm 换成一个 FlashInfer 融合 kernel，不生效的范围保留未替换的 all-reduce 节点，运行时照旧走判断链。详见[第六章](#六开编译时-all-reduce-与-rmsnorm-融成一个-kernel)。
