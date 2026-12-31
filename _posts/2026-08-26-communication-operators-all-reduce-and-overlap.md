---
layout: post
series: operator-development
title: "算子开发（12）：通信算子——all-reduce 及其与计算的重叠"
subtitle: "Communication Operators: All-Reduce, Reduce-Scatter and Overlapping Them with GEMM"
tags: [Operator, Kernel, vLLM, All-Reduce, Sequence Parallelism, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-08-26
---

> **更新 @2026-12-19**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

一张卡放不下的模型，要把权重切给几张卡。切开之后，每张卡只算得出一部分结果，得把各张卡的结果加起来，才能接着往下算。这个「相加，并且每张卡都拿到总和」的操作就是 **all-reduce**。

它和前几篇的算子有一处不同。低比特线性层加载权重时就定下了用哪个 kernel，attention 构造时就定下了后端，之后不再换。all-reduce 却可能这一步用一种实现，下一步换另一种。本文的核心问题是：

> **all-reduce 为什么不能在启动时就定下用哪种实现？[^q0] 那这个选择写在哪里，要付什么代价？[^q1]**

前半篇回答这两个问题。选到最快的实现，计算还是得停下来等通信，后半篇讲怎样把 all-reduce 拆成两半，和前后的矩阵乘同时做。

读完本文，应该能自己写一个 all-reduce 并接进 vLLM，说得出 vLLM v0.35.0 在什么情况下用哪种实现，也能写出「边算边传」的最小版本，知道 vLLM、PyTorch 各是怎样做的。

## 一、总览

本文按**通信时间怎样一步步变短**组织：先自己写一个能用的，再看现有的几种各快在哪里、每次怎样挑出最快的一种，最后把剩下的通信时间藏到计算后面。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先挑最快的 all-reduce，再让它和矩阵乘同时做
flowchart TB
    subgraph GA["挑一个最快的（第二至七章）"]
        direction TB
        C2["<b>all-reduce 算什么（第二章）</b><br/>• 两张卡各算出部分和，逐个数相加<br/>• 消息 = token 数 × 隐藏维 × 2 字节，每步都变"]
        C3["<b>自己写一个（第三章）</b><br/>• 共享内存：各写各的，再互相读<br/>• 两次等待，少一次就悄悄读错<br/>• 一阶段与两阶段，再换成 Triton kernel"]
        C4["<b>现有的三类实现（第四章）</b><br/>• 直接读对方显存：条件最宽的快速实现<br/>• 交换机帮忙：多播求和、多播复制<br/>• NCCL 沿环传：什么都接，兜底"]
        C5["<b>每次调用怎样选（第五章）</b><br/>• 启动时都建好，每次逐个问<br/>• 同一个消息，2、4、8 卡归不同的实现<br/>• 代价：占显存，末位随拼批变"]
        C6["<b>把选择提前（第六章）</b><br/>• 编译时按 token 数分段<br/>• 小的一段：和 RMSNorm 换成一个融合 kernel<br/>• 录 CUDA Graph 时问一次，录进去"]
        C7["<b>接进 vLLM（第七章）</b><br/>• 写一个候选，插进判断链<br/>• 不改 vLLM 仓库的办法"]
        C2 -- "写成代码" --> C3
        C3 -- "真实的实现快在哪" --> C4
        C4 -- "各有各的范围" --> C5
        C5 -- "能不能早点定" --> C6
        C6 -- "自己加一种" --> C7
    end
    subgraph GB["和计算同时做（第八至十章）"]
        direction TB
        C8["<b>拆成两半（第八章）</b><br/>• reduce-scatter：各拿一段总和<br/>• all-gather：互相补齐<br/>• 中间的归一化每张卡只做一段"]
        C9["<b>自己写边算边传（第九章）</b><br/>• 按收件人切块<br/>• 先算要发走的"]
        C10["<b>现有的三种做法（第十章）</b><br/>• 分块流水：两块缓冲区轮流用<br/>• 单 kernel 融合：partial 与 flags<br/>• 按信号读输入：一段一个信号<br/>• vLLM 按 token 数选"]
        C8 -- "每块只有一个去处" --> C9
        C9 -- "真实的写法" --> C10
    end
    subgraph GC["验收（第十一章）"]
        direction TB
        C11["<b>测试（第十一章）</b><br/>• 和谁比、差多少算对<br/>• 确认用的是哪个"]
    end
    C7 -- "再快，计算也得停下来等" --> C8
    C10 -- "怎么验" --> C11
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    classDef c fill:#e8f5e9,stroke:#2e7d32
    class C2,C3,C4,C5,C6,C7 a
    class C8,C9,C10 b
    class C11 c
```

**说明**：

- **挑一个最快的 ① 算什么**：7 个 token、两张卡，手算一遍（[第二章](#二all-reduce-算什么)）。
- **挑一个最快的 ② 自己写**：两个进程真的互相读数据，再把相加的部分换成 Triton（[第三章](#三自己写一个-all-reduce)）。
- **挑一个最快的 ③ 现有实现**：数据在卡之间有三种走法，各要什么条件（[第四章](#四现有实现数据在卡之间的三种走法)）。
- **挑一个最快的 ④ 每次怎样选**：7、1000、2048、8192 个 token 各走哪条路（[第五章](#五每次调用怎样选)）。
- **挑一个最快的 ⑤ 提前选**：7、300、1000 个 token 分别在编译时、录图时、每一步选定；融合 pass 怎样改图（[第六章](#六编译与-cuda-graph-把选择提前)）。
- **挑一个最快的 ⑥ 接进 vLLM**：一个候选要写什么、插在哪里（[第七章](#七把一种新的-all-reduce-接进-vllm)）。
- **和计算同时做 ① 拆成两半**：为什么要拆（[第八章](#八把-all-reduce-拆成-reduce-scatter-与-all-gather)）。
- **和计算同时做 ② 自己写**：算完一块发一块（[第九章](#九自己写算完一块就发一块)）。
- **和计算同时做 ③ 现有做法**：PyTorch 和 vLLM 的三种写法与选择（[第十章](#十现有的三种重叠做法与选择)）。
- **验收**：测试怎样写，怎样确认用的是哪个（[第十一章](#十一测试与验收)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | all-reduce 算什么 | 部分和<br/>一次传多少数据 |
| 三 | 自己写一个 | 共享内存<br/>两次等待<br/>两阶段<br/>Triton kernel<br/>和真实 GPU 实现的差别 |
| 四 | 现有的三类实现 | 直接读对方显存：标志与缓冲区<br/>交换机的多播求和与多播复制<br/>NCCL<br/>默认会用到的四个 |
| 五 | 每次调用怎样选 | 启动时建候选<br/>逐个问<br/>卡数不同，分界不同<br/>代价 |
| 六 | 把选择提前 | 7、300、1000 个 token 走一遍<br/>录 CUDA Graph<br/>融合 pass：图怎样改、只改小消息、什么时候不换、怎样确认 |
| 七 | 接进 vLLM | 一个候选的骨架<br/>插进判断链<br/>不改 vLLM 仓库 |
| 八 | 拆成两半 | 7 个 token 走一遍<br/>序列并行 |
| 九 | 自己写边算边传 | 矩阵乘在前<br/>矩阵乘在后<br/>省下的时间 |
| 十 | 现有的三种重叠做法 | 分块流水<br/>单 kernel 融合：partial、flags<br/>按信号读输入<br/>vLLM 里怎样选、怎样打开 |
| 十一 | 测试与验收 | 和谁比<br/>确认用的是哪个 |
| 十二 | 本文小结 |  |
| 十三 | 自测 | 10 道题 |
| 十四 | 附录 | 上限表、开关、其他硬件的实现、训练侧、测试文件 |

表：本文的章节安排

版本：vLLM v0.35.0（依赖 PyTorch 2.14.0、FlashInfer 0.7.6.post1），第十章和附录另外对着 PyTorch v2.14.0、Megatron-LM core_v0.21.0、Transformer Engine v2.22.0 的源码。

本文只讲张量并行里的 all-reduce，以及它拆开之后的 reduce-scatter、all-gather。推理里还有两种常见的通信，在别的文章里：

- **MoE 的 all-to-all**（把 token 送到专家所在的卡，再送回来）：通信库怎样做，见[《MoE 的通信》](/moe-communication-all-to-all-deepep-and-gpu-initiated.html)；怎样和专家计算重叠，见[《MoE 层算子（下）》的「共享专家和跨卡合并怎样重叠」一章](/moe-layer-operators-selection-and-integration.html#六共享专家和跨卡合并怎样重叠)；
- **词表 logits 的 all-gather**（每张卡只算出一段词表的分数，采样前要拼齐）：见[《输出形态的扩展》的「TP：每个 rank 都采样，或按请求分给各 rank」一节](/output-shapes-sampling-and-structured-output.html#1-tp每个-rank-都采样或按请求分给各-rank)。

## 二、all-reduce 算什么

### 1. 两张卡各算出一部分，加起来

要数格子的地方，用前几篇一直在用的那一批：R0 的 3 个 token（t0–t2），加 R1–R4 各 1 个（t3–t6），一共 7 个。每个 token 简化成两个数，权重是 2 × 2：

$$
W = \begin{bmatrix} 1 & 10 \\ 2 & 30 \end{bmatrix}
$$

[张量并行](# "tip: Tensor Parallelism，简称 TP：把每一层的权重矩阵切成几份，分给几张卡，每张卡算一部分。")（TP）把权重按列切开，两张卡各拿一列，输入也跟着切：

![两张卡各算出 7 个 token 的部分和，相加得到完整结果](/img/in-post/communication-operators-all-reduce-and-overlap-partial-sums.svg)

**说明**：

- 每张卡算出来的叫**部分和**：形状是完整的（7 行 2 列），数值只是一部分；
- all-reduce 做的就是中间那个加号：把两张卡的部分和逐个数相加，并且**两张卡都拿到**总和；
- 参加的每个进程叫一个 **rank**，从 0 编号，一般一个进程管一张卡；rank 的个数叫 **world size**。

一层里有两处这样的切法：attention 最后的 `o_proj` 和 MLP 最后的 `down_proj`。按输入这一侧切，叫行并行，对应 vLLM 的 `RowParallelLinear`。all-reduce 就写在它的 `forward` 末尾：

```python title="vllm/model_executor/layers/linear.py：RowParallelLinear.forward（v0.35.0，节选）"
output_parallel = apply_flattened(apply, input_parallel)

if self.reduce_results and self.tp_size > 1:
    output = tensor_model_parallel_all_reduce(output_parallel)
else:
    output = output_parallel
```

另外两个线性层 `qkv_proj` 和 `gate_up_proj` 按输出这一侧切，每张卡算出输出的一段，不需要相加。两种切法为什么这样配对，见[《Multi-GPU：一张卡不够时如何扩展？》的「TP (Tensor Parallelism)：每一层都切开」一章](/multi-gpu-scaling-strategies.html#三tp-tensor-parallelism每一层都切开)。

### 2. 一次 all-reduce 传多少数据

每张卡交出的部分和是 token 数 T × 隐藏维。真实尺寸用 Llama 3 8B：隐藏维 4096，每个数 2 字节，一个 token 正好 8 KiB。

![Llama 3 8B 一次 all-reduce 的消息大小：从 1 个 token 的 8 KiB 到 8192 个 token 的 64 MiB](/img/in-post/communication-operators-all-reduce-and-overlap-message-size.svg)

**说明**：

- **T 每步都变**：几个请求在 decode 时只有几个 token，来了一段长 prompt 要 prefill 时可能有几千个；
- **卡数不影响消息大小**：每张卡的部分和都是完整形状；
- **两头要的东西不同**：56 KiB 搬得很快，时间主要花在发起和互相等待上；64 MiB 的时间花在搬数据上。所以小消息要「发起快」，大消息要「搬得快」。

Llama 3 8B 有 32 层，每层 2 次，加上词嵌入 1 次，一步要做 65 次 all-reduce。发起一次的开销哪怕只差几微秒，乘上 65 也很可观。时间怎样按这两部分估算，见[《集合通信原语与代价模型》的「α-β 模型」一章](/collective-communication-primitives-and-cost-model.html#二α-β-模型)。

## 三、自己写一个 all-reduce

### 1. 一块共享内存：各写各的，再互相读

通信算子里的加法很简单，主要的工作是**拿到别人的数**。同一台机器上最直接的办法，是准备一块大家都能读写的内存，每人一格：

![共享内存版 all-reduce：每个进程写自己那一格，再读两格相加](/img/in-post/communication-operators-all-reduce-and-overlap-shared-memory.svg)

下面用两个进程当两张卡，在 CPU 上真的跑起来：

```python title="共享内存版 all-reduce：准备共享内存（PyTorch，CPU）"
class SharedMemory:
    """启动时分配一次，所有进程都能读写。"""
    def __init__(self, world_size, max_numel, dtype=torch.float32):
        self.buf = torch.zeros(world_size, max_numel, dtype=dtype).share_memory_()   # 每个 rank 的输入
        self.tmp = torch.zeros(world_size, max_numel, dtype=dtype).share_memory_()   # 两阶段的中间结果
        self.flag = torch.zeros(3, world_size, dtype=torch.int64).share_memory_()    # 每处等待一行
```

```python title="共享内存版 all-reduce：一阶段（PyTorch，CPU）"
class ShmAllReduce:
    def __init__(self, rank, world_size, mem):
        self.rank, self.world_size, self.mem, self.seq = rank, world_size, mem, 0

    def wait_all(self, k):
        # !ref shm-flag
        self.mem.flag[k, self.rank] = self.seq
        # !ref shm-spin
        while (self.mem.flag[k] < self.seq).any():
            time.sleep(0)

    def one_shot(self, x):
        n, buf = x.numel(), self.mem.buf
        self.seq += 1
        # !ref shm-write
        buf[self.rank, :n] = x.reshape(-1)
        # !ref shm-wait0
        self.wait_all(0)
        # !ref shm-read +2
        out = buf[0, :n].clone()
        for r in range(1, self.world_size):
            out += buf[r, :n]
        # !ref shm-wait1
        self.wait_all(1)
        return out.reshape(x.shape)
```

两个进程各自调一次 `one_shot(自己的部分和)`：

```text title="shm_all_reduce.py 的输出（PyTorch 2.2.2，CPU，两个进程；节选）"
rank 0 部分和 [[1, 2], [2, 4], [0, 0], [1, 2], [3, 6], [2, 4], [1, 2]]
rank 1 部分和 [[20, 60], [0, 0], [10, 30], [10, 30], [10, 30], [20, 60], [30, 90]]
rank 0 一阶段 [[21, 62], [2, 4], [10, 30], [11, 32], [13, 36], [22, 64], [31, 92]] 与两阶段相同 True 与不切分相同 True
rank 1 一阶段 [[21, 62], [2, 4], [10, 30], [11, 32], [13, 36], [22, 64], [31, 92]] 与两阶段相同 True 与不切分相同 True
```

**说明**：

1. [放进自己那一格](#shm-write)；
2. [等所有人都放好](#shm-wait0)；
3. [把每一格都读一遍，相加](#shm-read)。每个进程做的事一样，所以结果也一样；
4. [等所有人都读完](#shm-wait1)，这次调用才算结束。

### 2. 为什么要等两次

等待靠的是一排标志。[每个进程到了就写下这是第几次调用](#shm-flag)，然后[一直看着，直到所有人的标志都到了这个数](#shm-spin)。

第一次等待防的是读得太早：对方还没放好，读到的是旧数。第二次等待防的是写得太早：对方还没读完，格子里就换成了下一次的数。下面去掉第二次等待跑一遍：让卡 1 读得慢一点，卡 0 不等它，直接放下一次的数据。

![一次 all-reduce 里的两次等待，以及去掉第二次等待的后果](/img/in-post/communication-operators-all-reduce-and-overlap-two-waits.svg)

```text title="shm_all_reduce.py 的输出（同上；去掉第二次等待）"
rank 0 第一次的结果 [[21, 62], [2, 4], [10, 30], [11, 32], [13, 36], [22, 64], [31, 92]]
rank 1 第一次的结果 [[120, 160], [100, 100], [110, 130], [110, 130], [110, 130], [120, 160], [130, 190]]
```

程序不报错，也不卡住，但卡 1 的结果是错的。vLLM 的 custom all-reduce 里，这两次等待叫 `barrier_at_start` 和 `barrier_at_end`。

### 3. 两阶段：每张卡只加一段

一阶段里，两张卡把同样的加法各做了一遍。也可以分工：每张卡只加自己负责的一段，加好之后再去对方那里取另一段。

![两阶段 all-reduce 在 14 个数上的过程](/img/in-post/communication-operators-all-reduce-and-overlap-two-shot.svg)

```python title="共享内存版 all-reduce：两阶段（PyTorch，CPU；ShmAllReduce 的另一个方法）"
def two_shot(self, x):
    n, buf, tmp = x.numel(), self.mem.buf, self.mem.tmp
    cut = [n * r // self.world_size for r in range(self.world_size + 1)]
    self.seq += 1
    buf[self.rank, :n] = x.reshape(-1)
    self.wait_all(0)
    # !ref two-part +4
    lo, hi = cut[self.rank], cut[self.rank + 1]
    part = buf[0, lo:hi].clone()
    for r in range(1, self.world_size):
        part += buf[r, lo:hi]
    tmp[self.rank, lo:hi] = part
    # !ref two-wait
    self.wait_all(1)
    # !ref two-take
    out = torch.cat([tmp[r, cut[r]:cut[r + 1]] for r in range(self.world_size)])
    self.wait_all(2)
    return out.reshape(x.shape)
```

- 第一阶段：[只加自己负责的那一段](#two-part)，写进 `tmp`；
- [多等一次](#two-wait)，确认每一段都加好了；
- 第二阶段：[去各家的 `tmp` 里各取一段](#two-take)，拼起来。

两张卡时，两种做法读的数据一样多。卡多了才有差别：

![四张卡时一阶段与两阶段各从别的卡读多少](/img/in-post/communication-operators-all-reduce-and-overlap-bytes-read.svg)

n 张卡、消息大小 S 时，一阶段每张卡要从别的卡读 $$(n-1)S$$，两阶段只读 $$2\frac{n-1}{n}S$$。所以小消息用一阶段，少等一次；大消息用两阶段，少读一半以上。

### 4. 把相加写成 Triton kernel

到了 GPU 上，「读每张卡的数，相加，写回来」是一个 kernel。它收到的就是几个指针：

```python title="读两张卡的数据并相加的 Triton kernel"
@triton.jit
def reduce_kernel(buf0_ptr, buf1_ptr, out_ptr, lo, hi, BLOCK: tl.constexpr):
    # !ref tri-offs +1
    offs = lo + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < hi
    # !ref tri-load +1
    a = tl.load(buf0_ptr + offs, mask=mask, other=0.0)
    b = tl.load(buf1_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, a + b, mask=mask)


def reduce_range(bufs, out, lo, hi, block=4):
    reduce_kernel[(triton.cdiv(hi - lo, block),)](bufs[0], bufs[1], out, lo, hi, BLOCK=block)
```

**说明**：

- [每个 program 负责一小段](#tri-offs)，从 `lo` 加到 `hi` 为止，超出的用 `mask` 挡掉；
- [两次 `tl.load`](#tri-load) 里，一次读本卡显存，一次读另一张卡的显存。kernel 里看不出区别，读另一张卡时硬件自己走卡间的链路；
- `lo = 0`、`hi = 14` 就是一阶段；卡 0 用 `(0, 7)`、卡 1 用 `(7, 14)`，就是两阶段的第一阶段。

```text title="triton_all_reduce.py 的输出（Triton 3.9.0，TRITON_INTERPRET=1，在 CPU 上解释执行）"
rank 0 一阶段 [[21, 62], [2, 4], [10, 30], [11, 32], [13, 36], [22, 64], [31, 92]] True
rank 1 一阶段 [[21, 62], [2, 4], [10, 30], [11, 32], [13, 36], [22, 64], [31, 92]] True
两阶段 True
```

每行最后的 `True` 表示和不切分的结果逐位相等。这里是解释器在 CPU 上模拟，两张「卡」的缓冲区都在内存里，只说明算得对，没有在多张 GPU 上跑过。

### 5. 和真实 GPU 实现的差别

| 这一章的写法 | 真实的 GPU 实现 |
|---|---|
| `share_memory_()` 得到大家都能读的内存 | 每个进程在自己卡上分配一块显存，导出成 [IPC 句柄](# "tip: CUDA 的进程间共享机制：一个进程把一块显存导出成句柄，另一个进程用句柄把同一块显存映射进自己的地址空间。")，发给别的进程打开 |
| CPU 上的循环一直看标志 | 等待写在 kernel 里，由 GPU 去看标志。CPU 发起 kernel 之后就去干别的，不停下来等 |
| 每次都先把输入复制进 `buf` | 录进 CUDA Graph 之后，可以直接注册输入本身的地址，省掉这次复制 |

表：共享内存版和真实 GPU 实现的对应关系

标志放在哪里见下一章第 1 节，kernel 里怎样等，见[《推理侧的通信（上）》的「custom all-reduce」一章](/inference-communication-small-all-reduce-bypassing-nccl.html#三custom-all-reduce直接读对端显存)。

## 四、现有实现：数据在卡之间的三种走法

vLLM 里能用的 all-reduce 有近十种，按「数据怎样从一张卡到另一张卡」分，只有三类。

### 1. 直接读对方的显存

![通路一：两张卡的 kernel 直接读对方的共享缓冲区](/img/in-post/communication-operators-all-reduce-and-overlap-path-peer-read.svg)

这就是第三章的写法搬到 GPU 上。vLLM 自己的实现叫 **custom all-reduce**，Python 部分在 `custom_all_reduce.py`，kernel 在 `csrc/custom_all_reduce.cuh`。

#### 1.1 启动时交换地址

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

每个进程最后都有一张 `pointers` 表，第 i 项是「卡 i 的那块显存，在我这里的地址」，正是第三章的 kernel 要的那几个指针。

#### 1.2 每张卡上的标志、输入和地址表

这样的共享显存，每张卡要建两块，一块放标志和中间结果，一块放输入。另外有一张自己用的地址表：

![custom all-reduce 每张卡上的标志、中间结果、输入与地址表](/img/in-post/communication-operators-all-reduce-and-overlap-signal-buffers.svg)

**说明**：

- `start`、`end` 对应第三章的 `flag[0]`、`flag[1]`。kernel 由最多 36 个 [block](# "tip: GPU 上一组一起调度的线程，也叫线程块。") 并行执行，每个 block 各有一行，各等各的；
- **写别人的，看自己的**：卡 1 到了，就把次数写进卡 0 的 `start[0][1]`；卡 0 一直看自己显存里的这一格，直到它等于自己数的次数；
- 中间结果那 8 MiB 就是第三章的 `tmp`；地址表对应 `pointers`，录 CUDA Graph 时每次调用占一项；
- 开头和结尾的等待各让 `_flag` 加 1，所以第一次调用结束时，`end` 两格和 `_flag` 都是 2。

> [!NOTE] vLLM 的两阶段也只等两次
> 第三章的两阶段等三次，vLLM 的 kernel 省掉了最后一次。第二阶段读的是中间结果，而下一次调用要写中间结果之前，得先过开头的等待，那时所有人都已经读完了。

#### 1.3 用一阶段还是两阶段

由 C++ 按卡数和消息大小定：

```cpp title="csrc/custom_all_reduce.cuh：allreduce 里选 kernel 的宏（v0.35.0，节选，去掉了宏的续行符和强制指定的两个分支）"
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

两张卡永远用一阶段，因为两种读的数据一样多。4 张卡以 512 KiB 为界，6、8 张卡以 256 KiB 为界。

节选前面还有两个分支 `force_1stage`、`force_2stage`，它们优先于上面的判断：设环境变量 `VLLM_CUSTOM_ALLREDUCE_ALGO` 为 `1stage`（或 `oneshot`）、`2stage`（或 `twoshot`）时，不看卡数和大小，一律用指定的那种。调试和做基准时用，默认不设。

#### 1.4 要什么条件

卡之间要能直接互访。两张卡时怎么连都行；多于两张时，要求任意两张之间都有 [NVLink](# "tip: NVIDIA 的 GPU 间专用高速链路。卡和卡可以直连，也可以都连到一个交换芯片 NVSwitch 上。")。

### 2. 借交换机的多播：求和与复制

8 卡服务器里，每张卡都连到 [NVSwitch](# "tip: NVLink 的交换芯片。8 卡服务器里每张卡都连到它，任意两张卡之间都是全带宽。")。它支持**多播**：给几张卡上同一位置的显存一个共同的地址。读这个地址，交换机把各张卡的数加好返回；写这个地址，交换机把数据复制到每张卡。两种用法各有一个实现。

#### 2.1 多播求和：PyTorch 对称内存

![通路二：NVSwitch 把四张卡同一位置的数相加后返回](/img/in-post/communication-operators-all-reduce-and-overlap-path-multicast.svg)

图里四张卡各读一次多播地址，交换机去四张卡各取一个数，加好再返回。每张卡只收一份数据，所以大消息上很快。

这要求四张卡的缓冲区一样大、位置一一对应，这种显存叫**对称内存**。PyTorch 自带一组这样的算子，vLLM 包了一层：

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

输入先复制进对称缓冲区，加完再复制出来，多了两次复制。消息小的时候这两次复制不划算，所以它排在 custom all-reduce 后面，接更大的消息。

2 张 H100 时它不用交换机求和，走的是 `else` 那一支：两阶段，直接读对方显存。

#### 2.2 多播复制：FlashInfer

[FlashInfer](# "tip: 一个外部的 GPU kernel 库，提供 attention、低比特矩阵乘、通信等 kernel。") 默认的后端 `mnnvl` 用的是多播的另一面，加法仍在各张卡自己的 kernel 里做：

1. 每张卡在自己显存里有一块接收区，按卡分格；
2. 每张卡把自己的部分和写到多播地址，只写一次，交换机送到所有卡的同一格；
3. 每张卡在自己的接收区里等齐，相加。

消息大一些时，改成每张卡只加一段，再把和多播出去，和第三章的两阶段是同一个思路。它不需要单独的标志，接收区里的数据变了就是到了，少了来回握手，所以小消息上最快。接收区怎样分格、怎样判断数据到了，见[《推理侧的通信（上）》的「让 NVSwitch 帮忙」一章](/inference-communication-small-all-reduce-bypassing-nccl.html#四让-nvswitch-帮忙多播和交换机求和)。

机器没有 NVSwitch 时，它退到另一个后端 `trtllm`，卡之间直接访问对方的显存，属于上一类。FlashInfer 的这个 kernel 本来是为「all-reduce 和 RMSNorm 合成一个」准备的（第六章），vLLM 也让它单独做 all-reduce。

### 3. 交给 NCCL

![通路三：一段数据沿环累加一圈，再转发一圈](/img/in-post/communication-operators-all-reduce-and-overlap-path-ring.svg)

[NCCL](# "tip: NVIDIA 的集合通信库，训练里的多卡通信大多由它做。") 是通用的通信库，什么卡、怎么连、跨不跨机器都能跑。除了环，它还会按情况选树等别的算法，见[《NCCL 架构（上）》的「候选：哪些算法和协议能用」一章](/nccl-architecture-initialization-topology-channels-and-tuning-table.html#八候选哪些算法和协议能用)。vLLM 用 Python 的 `ctypes` 直接调 `libnccl.so`：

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

它没有「接不接」的判断，什么都接，永远排在最后。源码里这个类叫 `PyNcclCommunicator`，日志里显示为 `PYNCCL`。

### 4. 默认会用到的四个

| 实现 | 走法 | 快在哪里 | 接多大的消息（4 张 H100） | 要什么条件 |
|---|---|---|---|---|
| FlashInfer | 交换机多播复制，没有时直接访问对方显存 | 小消息 | 不超过 2 MiB | H100 上 2、4、8 张卡 |
| vLLM custom | 读对方显存 | 小到中等消息 | 小于 8 MiB | 单机，2、4、6、8 张卡 |
| PyTorch 对称内存 | 交换机多播求和 | 大消息 | 不超过 32 MiB，只接 bf16 | 有 NVSwitch 多播 |
| NCCL | 沿环或树传 | 很大的消息、跨机器 | 全接 | 无 |

表：CUDA 上默认会建的四个 all-reduce 实现（vLLM v0.35.0）

**第四列只对 4 张卡成立**。上限按 GPU 型号和卡数查表，换成 2 张 H100，FlashInfer 的上限是 64 MiB，后面三个几乎轮不到。各种卡数的分界见[第五章第 3 节](#3-卡数不同分界也不同)。

另外几种要么默认关着，要么只在别的硬件上用，放在附录：[NCCL 的对称内存模式](#2-nccl-的对称内存模式)、[FlashInfer 的 PCIe 版本](#3-flashinfer-的-pcie-ipc-版本)、[AMD 上的两种](#4-amd-上的两种)、[Intel GPU 与 CPU](#5-intel-gpucpu-与基类)。

## 五、每次调用怎样选

### 1. 启动时：能用的都先建好

启动时还不知道以后会来多大的批，能做的只有排除：检查硬件，把这台机器上肯定用不了的标成 `disabled`，剩下的全部建好。

每个候选的检查写在自己的构造函数里。例如 custom all-reduce 依次看：扩展算子编出来没有、卡数支不支持、多于两张卡时是不是两两相连、卡之间能不能直接互访。有一项不过就不能用，其他候选不受影响。

这些候选只给张量并行的那一组卡建。专家并行等其他分组，默认只有 NCCL。

### 2. 每次调用：逐个问，第一个答应的就用

跟着四种批大小走一遍，机器是 4 张 H100。先看不开编译的情形，开编译之后的变化放在[第六章](#六编译与-cuda-graph-把选择提前)：

![7、1000、2048、8192 个 token 各由哪个实现接下](/img/in-post/communication-operators-all-reduce-and-overlap-four-batches.svg)

源码就是一串 `if`，每个候选一段：

```python title="vllm/distributed/device_communicators/cuda_communicator.py：CudaCommunicator.all_reduce（v0.35.0，节选默认会建的四个候选）"
use_fi_ar = (
    fi_ar_comm is not None
    and not fi_ar_comm.disabled
    and fi_ar_comm.should_use_fi_ar(input_)
)
...
if use_fi_ar:
    assert fi_ar_comm is not None
    out = fi_ar_comm.all_reduce(input_)
    assert out is not None
    return out
...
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
...
out = pynccl_comm.all_reduce(input_)
```

「接不接」的函数长这样，以 custom all-reduce 为例：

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

它只看卡数、数据类型、大小、内存是否连续，不看张量里的数，所以不用等 GPU 算完。[最后比的就是消息大小](#ca-size)。

第三章的共享内存版也能加上这个结构：小消息用一阶段，大消息用两阶段，再大就交给 PyTorch 自带的 gloo：

```python title="按消息大小选实现的最小分发器（PyTorch，CPU）"
class Communicator:
    ONE_SHOT_MAX = 512 * 1024
    TWO_SHOT_MAX = 32 * 1024 * 1024

    def __init__(self, rank, world_size, mem):
        self.shm = ShmAllReduce(rank, world_size, mem)
        self.last = None

    def all_reduce(self, x):
        nbytes = x.numel() * x.element_size()
        if x.dtype == self.shm.mem.buf.dtype:
            if nbytes < self.ONE_SHOT_MAX:
                self.last = "one_shot"
                return self.shm.one_shot(x)
            if nbytes <= self.TWO_SHOT_MAX:
                self.last = "two_shot"
                return self.shm.two_shot(x)
        self.last = "gloo"
        out = x.float()
        dist.all_reduce(out)
        return out.to(x.dtype)
```

```text title="shm_all_reduce.py 的输出（同上；依次是 token 数、字节数、选中的实现、结果是否正确）"
7 57344 one_shot True
1000 8192000 two_shot True
2048 16777216 two_shot True
8192 67108864 gloo True
```

同一个对象，四次调用用了三种实现。**先后顺序就是优先级**：范围窄、在自己范围里最快的排前面；什么都接的排最后，而且不能省，因为任何输入都得有人接。

### 3. 卡数不同，分界也不同

![H100 上 2、4、8 卡时各消息大小由哪个 all-reduce 实现接下](/img/in-post/communication-operators-all-reduce-and-overlap-ranges-h100.svg)

**说明**：

- **2 张卡**：FlashInfer 的上限是 64 MiB，正好是 8192 个 token，图里四种批大小全归它；
- **4 张卡**：FlashInfer 只到 2 MiB，四种批大小各归一个实现；
- **8 张卡**：FlashInfer 只到 512 KiB，往上直接是 PyTorch 对称内存；
- 上限写在几张表里，按 GPU 型号和卡数查，数字来自 vLLM 开发者的测量。完整的表见[附录](#1-三张上限表)；
- 2 张卡和 8 张卡时，custom all-reduce 默认轮不到：它能接的消息，FlashInfer 都先接走了。FlashInfer 用不了时才轮到它；
- 没有 NVSwitch 的机器上，PyTorch 对称内存启动时就标成不可用，FlashInfer 换成读对方显存的后端。

把第 2 节的四种批大小换到三种卡数上：

| token 数 | 消息大小 | 2 张 H100 | 4 张 H100 | 8 张 H100 |
|---:|---:|---|---|---|
| 7 | 56 KiB | FlashInfer | FlashInfer | FlashInfer |
| 1000 | 7.8 MiB | FlashInfer | vLLM custom | PyTorch 对称内存 |
| 2048 | 16 MiB | FlashInfer | PyTorch 对称内存 | PyTorch 对称内存 |
| 8192 | 64 MiB | FlashInfer | NCCL | PyTorch 对称内存 |

表：同样的消息在 2、4、8 张 H100 上归谁（Llama 3 8B，不开编译，有 NVSwitch）

图和表都按源码里的上限推出，没有在 H100 上逐段跑过。

### 4. 每次才选要付的代价

#### 4.1 没用上的也占着显存

![4 张 H100 时每张卡为 all-reduce 候选常驻的缓冲区](/img/in-post/communication-operators-all-reduce-and-overlap-resident-buffers.svg)

custom all-reduce 那 128 MiB 里，有 96 MiB 是留给 all-gather 和 reduce-scatter 的（第八章）。

#### 4.2 结果的末位可能随拼批变

同一个请求，这一步和 6 个 token 拼在一起，下一步和 2000 个拼在一起，用的 all-reduce 不同，相加的顺序和精度也可能不同。浮点数每加一次就舍入一次，换个加法顺序，末位就可能不一样。

bf16 只有 8 位有效数字，256 往上每隔 2 才有一个能表示的数：256、258、260……四张卡同一位置的数分别是 256、0、1、1 时，正确的总和是 258：

| 怎样加 | 第一步 | 第二步 | 第三步 | 结果 |
|---|---|---|---|---:|
| 逐个加 | 256 + 0 = 256 | 256 + 1 = 257，表示不了，舍入成 256 | 256 + 1，又舍入成 256 | 256 |
| 两两加 | 256 + 0 = 256 | 1 + 1 = 2 | 256 + 2 = 258 | 258 |

表：同样四个 bf16 数，两种加法顺序的结果（PyTorch 2.2.2，CPU 验算过）

这两种结果在实现里都会出现：

- **NCCL 沿环传**：每到一张卡就加一次，存成 bf16 再传给下一张，是「逐个加」；
- **vLLM custom**：先把各张卡的数转成 fp32 再加，最后只舍入一次，这个例子里得 258。

需要结果和拼批无关时，设 `VLLM_BATCH_INVARIANT=1`。顺序不固定的候选会全部停用，custom all-reduce 不再看大小，多大的消息都接：超过缓冲区的切成几块依次做。

#### 4.3 每次多几个判断，要测的组合变多

- 判断都是 Python 里的比较，不碰 GPU，但一步有 65 次；
- 每个候选都要测，正好等于上限的消息也要测。

## 六、编译与 CUDA Graph 把选择提前

> **消息大小每步都变，编译器怎么能提前替它选好？[^q2]**

### 1. 三段 token 数，在三个时间定

上一章说的是不开编译。vLLM 默认会编译模型，还会把常用的 batch 大小录成 CUDA Graph。这两件事都在启动时做，做的时候已经知道一部分 token 数，选择就能提前。

#### 1.1 三个时间各知道什么

| 时间 | 做几次 | 知道 token 数的什么 | 能定下什么 |
|---|---|---|---|
| 编译模型 | 每段 token 数一次 | 一个范围，例如 1–256 | 整个范围都适合融合 kernel 时，把 all-reduce 换掉 |
| 录 CUDA Graph | 每种录制大小一次 | 确切的数，例如 304 | 问一遍判断链，把选中的 kernel 录进图里 |
| 每一步 | 每次调用一次 | 确切的数 | 前两次都没定下的，走第五章的判断链 |

表：选择 all-reduce 的三个时间（vLLM v0.35.0 默认部署）

落到 4 张 H100、Llama 3 8B 上，就是三段：

![三段 token 数的 all-reduce 选择各在什么时候做](/img/in-post/communication-operators-all-reduce-and-overlap-when-chosen.svg)

#### 1.2 7、300、1000 个 token 各走一遍

从三段里各取一个数，沿执行的顺序看：先按 token 数找到编译结果，再看有没有录好的图，最后执行。

![7、300、1000 个 token 各用哪份编译结果、有没有录好的图、实际执行哪个 kernel](/img/in-post/communication-operators-all-reduce-and-overlap-three-token-counts.svg)

- **7 个**：落在 1–256 那一份，all-reduce 在编译时就和 RMSNorm 换成了一个 kernel。录好的图里最接近的是 8 个 token，补 1 行再重放；
- **300 个**：落在 257–8192 那一份，all-reduce 还在。它补到 304 个，重放 304 那张图。图里是 custom all-reduce，录图时选的；
- **1000 个**：也在 257–8192 那一份，但默认只录到 512 个 token，没有图可放。这一步真的执行 Python，走到 all-reduce 时问一遍判断链。

所以默认部署里，第五章那条判断链只在录图时和超过 512 个 token 的步里执行。

#### 1.3 换成 2 张或 8 张卡

分段的位置来自 FlashInfer 的上限。上限随卡数变，分段也跟着变：

| | 2 张 H100 | 4 张 H100 | 8 张 H100 |
|---|---|---|---|
| FlashInfer 的上限 | 64 MiB | 2 MiB | 0.5 MiB |
| 换算成 token 数（÷ 8 KiB） | 8192 | 256 | 64 |
| 编译成几份 | 一份：1–8192 | 两份：1–256、257–8192 | 两份：1–64、65–8192 |
| 7 个 token | 融合 kernel | 融合 kernel | 融合 kernel |
| 300 个 token | 融合 kernel | custom，录图时定 | PyTorch 对称内存，录图时定 |
| 1000 个 token | 融合 kernel | custom，每一步问 | PyTorch 对称内存，每一步问 |

表：同样三个 token 数在 2、4、8 张 H100 上（Llama 3 8B，`max_num_batched_tokens` = 8192，按源码的上限推出）

2 张卡时一步最多 8192 个 token，正好等于上限，所有批都用融合 kernel，判断链一次也不走。

### 2. 录 CUDA Graph：问一次，录进去

[CUDA Graph](/gpu-execution-kernels-and-graphs.html#2-办法先录一遍之后一次重放) 把一次前向里发起的所有 kernel 录下来，以后直接重放，不再执行 Python。判断链是 Python 代码，所以只在录的时候跑一遍，选中谁，图里就是谁的 kernel。

这样不会出错，因为一张图只对应一种 token 数。以 4 张 H100 上的 304 个 token 为例：消息是 2.4 MiB，超过 FlashInfer 的 2 MiB，不到 custom all-reduce 的 8 MiB，录的时候选中 custom，以后每次重放都是它。

由此得到写「接不接」函数的一条规矩：**答案只能依赖录图时就定下的东西**，比如形状、数据类型、卡数。依赖张量里的数，重放时就不对了。录图时对端地址怎样填，见[《推理侧的通信（上）》的「录进 CUDA Graph」一章](/inference-communication-small-all-reduce-bypassing-nccl.html#六录进-cuda-graph对端地址怎样填进去)。

### 3. 编译：和后面的 RMSNorm 合成一个 kernel

#### 3.1 合成一个 kernel 省下什么

每次 all-reduce 之后，紧跟着的总是「加残差、RMSNorm」。两个 kernel 合成一个，中间结果就不用写进显存再读回来：

![all-reduce 与 RMSNorm 分开做和合成一个 kernel](/img/in-post/communication-operators-all-reduce-and-overlap-fused-norm.svg)

一份 T × 隐藏维的数据记作 1 份，卡之间传的不算，每张卡读写自己显存的量是：

| | all-reduce | 加残差、RMSNorm | 合计 | 7 个 token | 64 个 token |
|---|---|---|---:|---:|---:|
| 分开做 | 读输入、写总和 | 读总和、读残差，写归一化结果、写新残差 | 6 份 | 336 KiB | 3 MiB |
| 合成一个 | 读输入 | 读残差，写归一化结果、写新残差 | 4 份 | 224 KiB | 2 MiB |

表：分开做与合成一个时，每张卡读写显存的量（Llama 3 8B，7 个 token 时一份是 7 × 8 KiB = 56 KiB，64 个时是 512 KiB）

一步有 64 处带残差的 all-reduce。7 个 token 时一处少 112 KiB，一步少 7 MiB；64 个请求同时 decode 时一处少 1 MiB，一步少 64 MiB。另外每处少发起一个 kernel。消息小的时候，发起 kernel 占的时间比搬数据多，这一项更要紧。

合成后的 kernel 由 FlashInfer 提供。模型代码不用改：vLLM 编译时在[计算图](# "tip: torch.compile 把模型的一段 Python 代码记录成的一张图，节点是算子，边是张量，也叫 FX 图。")上找「all-reduce 后面接 RMSNorm」，找到就换掉。做这件事的程序叫**融合 pass**：输入一张图，输出改过的图。vLLM 里还有哪些这样的 pass，见[《GPU 执行：如何让每个 Token 算得更快？》的「编译期融合：开编译时由 pass 在图上换成融合 kernel」一节](/gpu-execution-kernels-and-graphs.html#4-编译期融合开编译时由-pass-在图上换成融合-kernel)。

#### 3.2 只换小消息：按 token 数分段编译

融合 kernel 只适合小消息，换不换取决于 token 数。可是编译在启动时做，那时没有确切的 token 数。vLLM 的办法是**把 token 数分成几段，每段编译一份，每一份单独回答换不换**：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：融合 pass 从启动到换图的过程（vLLM v0.35.0，4 张 H100、Llama 3 8B）
flowchart TB
    A["<b>读配置，算分段点</b><br/>• 上限 2 MiB ÷（隐藏维 4096 × 2 字节）= 256<br/>• 小于 max_num_batched_tokens（8192），加进分段点"]
    B["<b>创建融合 pass</b><br/>• 查这个卡数有没有上限，建 FlashInfer 的工作区<br/>• 记下 max_token_num = 256，注册要找的图模式"]
    C1["<b>编译 1–256 那一份</b><br/>• 问 pass：范围的上界 256 ≤ 256 吗"]
    C2["<b>编译 257–8192 那一份</b><br/>• 问 pass：范围的上界 8192 ≤ 256 吗"]
    D1["<b>在图上匹配并替换</b><br/>• all-reduce + RMSNorm → 融合 kernel"]
    D2["<b>跳过这个 pass</b><br/>• all-reduce 留在图上，执行时走判断链"]
    E["<b>交给 Inductor 生成代码</b><br/>• 没被换掉的 RMSNorm 在这里编成 kernel"]
    A --> B
    B --> C1
    B --> C2
    C1 -- "是" --> D1
    C2 -- "否" --> D2
    D1 --> E
    D2 --> E
```

「问 pass」就是这个函数：

```python title="vllm/compilation/passes/fusion/allreduce_rms_fusion.py：AllReduceFusionPass.is_applicable_for_range（v0.35.0）"
def is_applicable_for_range(self, compile_range: Range) -> bool:
    if self.disabled:
        logger.warning_once("AllReduce fusion pass is disabled.")
        return False
    return bool(compile_range.end <= self.max_token_num)
```

比的是范围的**上界**：只要范围里有一个 token 数超过上限，整份都不换。所以分段点必须正好落在 256。如果只编译一份 1–8192，4 张卡上 7 个 token 也用不到融合 kernel。

> [!NOTE] 分段点和 pass 的上限是分开算的
> 分段点用目标模型的隐藏维算；pass 的 `max_token_num` 用工作区的宽度算，开了投机解码而草稿模型更宽时，工作区按草稿模型的隐藏维开。这时 pass 的上限小于分段点，1–256 那一份也不会换。这是从源码推出的，没有跑过。

#### 3.3 pass 找什么、换成什么

pass 里的一种替换由两个函数组成：`pattern` 描述要找的一段图，`replacement` 描述换成什么。它们的参数和返回值一一对应，换完之后，图的其余部分不用动：

```python title="vllm/compilation/passes/fusion/allreduce_rms_fusion.py：AllReduceFusedAddRMSNormPattern（v0.35.0，节选）"
def pattern(
    residual: torch.Tensor, input: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # !ref fuse-ar
    allreduce_output = tensor_model_parallel_all_reduce(input)
    # !ref fuse-norm
    rms, residual = vllm.ir.ops.fused_add_rms_norm(
        allreduce_output, residual, weight, self.epsilon
    )
    return rms, residual

def replacement(
    residual: torch.Tensor, input: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    assert flashinfer_comm is not None, "FlashInfer must be enabled"
    # !ref fuse-af
    allreduce = auto_functionalized(
        flashinfer_trtllm_fused_allreduce_norm,
        allreduce_in=input,
        residual=residual,
        # !ref fuse-none
        norm_out=None,
        quant_out=None,
        scale_out=None,
        rms_gamma=weight,
        rms_eps=self.epsilon,
        pattern_code=flashinfer_comm.AllReduceFusionPattern.kARResidualRMSNorm,
        **self.allreduce_params.get_trtllm_fused_allreduce_kwargs(),
    )
    # allreduce_in, residual
    # !ref fuse-ret
    return allreduce[1], allreduce[2]
```

- **要找的两个节点**：[TP 组的 all-reduce](#fuse-ar)，和 vLLM 自己定义的一个算子[「加残差 + RMSNorm」](#fuse-norm)。模型代码调用 RMSNorm 时，图上留下的就是后一个节点；pass 在它被展开成乘法、开方之前运行，所以只要认一个名字；
- **`auto_functionalized`**：融合 kernel 直接改写传进去的 `input` 和 `residual`，而编译中的图要求算子不改输入。[包这一层](#fuse-af)，图上就把它写成「返回改过之后的新值」，第 1 个返回值对应 `allreduce_in`，第 2 个对应 `residual`；
- **[`norm_out=None`](#fuse-none)**：不另外给归一化结果分配显存，写回 `input` 那一块。所以 [`allreduce[1]`](#fuse-ret) 虽然叫 `allreduce_in`，里面装的已经是归一化之后的结果。

一共注册了 8 种这样的模式，其余的见[附录](#8-融合-pass-的其他模式)。

#### 3.4 图上换掉的是哪几个节点

代入第二章的 t0：卡 0 的部分和是 [1, 2]，卡 1 的是 [20, 60]。残差取 [9, −22]：

![替换前后的 FX 图节点，以及 t0 这一行的数值](/img/in-post/communication-operators-all-reduce-and-overlap-fx-replace.svg)

替换前，总和 [21, 62] 是图上的一个张量，要占一块显存。替换后它只在 kernel 内部出现，图上不再有这条边。两边最后的输出一样：归一化结果 [0.849, 1.131]，新残差 [30, 40]。

Llama 3 8B 有 32 层，每层两处带残差的 all-reduce，共 64 处。词嵌入之后还有一次 all-reduce，后面接第一层的 RMSNorm，那里还没有残差，用的是不带残差的模式。合计 65 处。

#### 3.5 什么情况下不换

pass 要不要运行，默认由部署环境决定：

```python title="vllm/config/vllm.py：enable_allreduce_rms_fusion（v0.35.0，节选）"
# The fused all-reduce + RMSNorm path is not batch-invariant
if envs.VLLM_BATCH_INVARIANT:
    return False
...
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

代码里的 `90` 是 H100 / H200 一代，`100` 是 Blackwell 一代。把所有会导致不换的情况按发生的先后排在一起：

| 哪一步 | 什么情况下不换 | 能看到什么 |
|---|---|---|
| 启动配置 | 优化级别低于 O2，或者加了 `--enforce-eager`<br/>`VLLM_BATCH_INVARIANT=1`<br/>GPU 不是 H100 / H200 或 Blackwell，或者没装 FlashInfer | `Enabled custom fusions:` 那行没有 `allreduce_rms`，或者没有这一行 |
| 创建 pass | TP 等于 1，而又手动打开了它<br/>这个卡数在上限表里查不到，例如 H100 上 6 张卡<br/>FlashInfer 的工作区建不起来 | 各有一条 `AllReduce fusion pass is disabled …` 或 `Flashinfer …` 警告 |
| 编译一段 | 范围的上界超过 `max_token_num` | DEBUG 日志里 `Skipping … with compile range …` |
| 匹配图 | RMSNorm 的 eps 不是 1e-5 或 1e-6<br/>输入和权重的数据类型不同<br/>all-reduce 和 RMSNorm 之间隔着别的算子 | `Replaced 0 patterns` |

表：融合 pass 不替换的情况（vLLM v0.35.0，CUDA）

eps 出现在这里，是因为它作为常数写在图上，匹配时要相等。pass 只注册了 1e-5 和 1e-6 两个值，Llama 3 用的是 1e-5。

#### 3.6 怎样确认换了几处

设 `VLLM_LOGGING_LEVEL=DEBUG` 启动，在日志里依次看：

1. `Enabled custom fusions: …` 里有 `allreduce_rms`：配置打开了；
2. `Flashinfer max size: 2 MB,Maximal number of tokens used by Flashinfer Allreduce Fusion: 256`：上限换算成了多少 token；
3. `Replaced N patterns`：每编译一段图打印一行，N 是这段图里换掉的处数；
4. `Skipping … with compile range …`：哪一份没有换。

**第 3 条的 N 不是 65**。vLLM 默认在 attention 处把模型切成一段一段地编译，一段里通常是两处，第一段是一处。结构相同的段只编译一次，后面的直接复用，不会再打印。

编译结果还会存盘。第二次启动命中缓存时，pass 根本不运行，日志里没有第 3、4 条。确认时先设 `VLLM_DISABLE_COMPILE_CACHE=1`。

怀疑融合 kernel 有问题时，可以只关掉这一个 pass，其他编译优化都留着：

```bash
vllm serve <模型> --tensor-parallel-size 4 \
  --compilation-config '{"pass_config": {"fuse_allreduce_rms": false}}'
```

关掉之后，1–256 个 token 的 all-reduce 也回到第五章的判断链，由 FlashInfer 单独做；RMSNorm 由 Inductor 编成另一个 kernel。

### 4. 小结

- 知道 token 数的范围，编译时就能定；知道确切的 token 数，录图时就能定；都不知道，才每一步问；
- 融合 pass 改的是图，模型代码不变。它看范围的上界，所以分段点由融合的上限决定；
- 上限按 GPU 和卡数查表：H100 上 2 张卡全程融合，4 张卡到 256 个 token，8 张卡只到 64 个（Llama 3 8B）。

## 七、把一种新的 all-reduce 接进 vLLM

### 1. 写一个候选

一个候选就是一个普通的类，不用继承什么，三个方法。用第三章的 Triton kernel 搭一个骨架：

```python title="一个 all-reduce 候选的骨架（没有在 vLLM 里跑过）"
class TritonAllReduce:
    def __init__(self, group, device, max_size=512 * 1024):
        # !ref cand-off
        self.disabled = True
        if dist.get_world_size(group) != 2:
            return
        if not all(in_the_same_node_as(group, source_rank=0)):
            return
        ...                                    # 再确认两张卡能直接互访
        self.max_size = max_size
        # !ref cand-buf
        self.buffers = exchange_buffers(group, device, max_size)
        self.disabled = False

    def should_use(self, inp):
        return (
            not self.disabled
            and inp.is_contiguous()
            and inp.dtype == torch.bfloat16
            and inp.nbytes <= self.max_size
        )

    def all_reduce(self, inp):
        # !ref cand-new
        out = torch.empty_like(inp)
        ...                                    # 复制进自己的缓冲区、等待、调 reduce_kernel、再等待
        return out
```

**`__init__`：看这台机器能不能用。**

- [先假定不能用](#cand-off)，全部检查通过才打开。中途 `return` 就等于不可用；
- 所有进程的结论必须一致。只有本进程知道的条件，要先互相核对一遍，像 `custom_all_reduce.py` 的 `_all_ranks_true` 那样；
- [分配缓冲区、交换地址](#cand-buf)也在这里做，写法见第四章第 1 节的 `create_shared_buffer`。

**`should_use`：这一次接不接。**

- 只看形状、类型、大小，不读数据，不发起 kernel；
- 所有进程对同一次调用必须答得一样。一个走这个实现、另一个走那个，两边会互相等到永远。

**`all_reduce`：执行。** [返回一个新张量，不改输入](#cand-new)。vLLM 把 all-reduce 包成了一个自定义算子，好让编译器看得见它；PyTorch 的自定义算子不支持一边改参数一边返回新张量，所以统一成不改输入。

录进 CUDA Graph 时行为不同的，再加一个 `capture()`。例如 custom all-reduce 在图外先把输入复制进缓冲区，在图里直接用输入自己的地址，不再复制。

### 2. 插进判断链

| 位置 | 做什么 |
|---|---|
| `vllm/envs.py` | 加一个开关，还不成熟时默认关 |
| `CudaCommunicator.__init__` | 读开关，构造它。相加顺序不固定的，`VLLM_BATCH_INVARIANT` 打开时不要建 |
| `CudaCommunicator._log_all_reduce_backend_selection` | 把名字加进列表，启动日志才会显示 |
| `CudaCommunicator.all_reduce` | 在链上找个位置，插一段 `if` |

表：给 `CudaCommunicator` 加一个 all-reduce 候选要改的四处（vLLM v0.35.0）

写了 `capture()` 的，还要加进 `parallel_state.py` 的 `GroupCoordinator.graph_capture`。

**插在哪里**：新候选的范围和已有的重叠时，重叠那一段给谁要靠测量。`all_reduce_utils.py` 里有一段注释可以照着写：哪种卡、几张卡、哪一段谁快多少。

### 3. 不改 vLLM 仓库：换掉整个 communicator

自己的硬件平台以插件形式接入时，不改 `CudaCommunicator`，而是提供自己的一个类。平台类用一个方法返回它的路径：

```python title="vllm/platforms/interface.py：Platform.get_device_communicator_cls（v0.35.0）"
@classmethod
def get_device_communicator_cls(cls) -> str:
    """Get device specific communicator class for distributed communication."""
    return "vllm.distributed.device_communicators.base_device_communicator.DeviceCommunicatorBase"  # noqa
```

要做的事：

1. 写一个 `DeviceCommunicatorBase` 的子类，构造参数和基类一样；
2. 覆盖 `all_reduce(self, input_)`。里面分几个候选、按什么选，自己定；不覆盖也能跑，基类直接调 `torch.distributed.all_reduce`；
3. 在自己的 `Platform` 子类里覆盖 `get_device_communicator_cls`；
4. 想让编译时的融合能找到它，再让 `use_custom_op_collectives` 返回 `True`。

一个限制：`GroupCoordinator.graph_capture` 只认 `CudaCommunicator` 和 `XpuCommunicator`，插件平台走不了 vLLM 录 CUDA Graph 的那条路径。

## 八、把 all-reduce 拆成 reduce-scatter 与 all-gather

> **已经能挑到最快的 all-reduce，为什么还要把它拆成两半？[^q3]**

### 1. 7 个 token 走一遍

all-reduce 可以分两步做，中间停一下：

- **reduce-scatter**：相加，但每张卡只拿一段 token 的总和；
- **all-gather**：每张卡拿出自己那段，大家都拼出完整的。

![7 个 token 补到 8 行，先 reduce-scatter 再 all-gather](/img/in-post/communication-operators-all-reduce-and-overlap-rs-ag.svg)

```python title="reduce-scatter 与 all-gather（PyTorch，CPU，用列表模拟多张卡）"
def pad_tokens(x, n):
    """token 数补到卡数的整数倍，补的行填 0。"""
    return F.pad(x, (0, 0, 0, -x.shape[0] % n))


def reduce_scatter(ranks):
    n = len(ranks)
    padded = [pad_tokens(t, n) for t in ranks]
    return [sum(t.chunk(n)[r] for t in padded) for r in range(n)]  # rank r 只拿第 r 段的和


def all_gather(shards, num_tokens):
    full = torch.cat(shards)[:num_tokens]                          # 拼起来，去掉补的行
    return [full.clone() for _ in shards]
```

```text title="rs_ag_overlap.py 的输出（PyTorch 2.2.2，CPU；节选）"
rank 0 [[21, 62], [2, 4], [10, 30], [11, 32]]
rank 1 [[13, 36], [22, 64], [31, 92], [0, 0]]
True
```

最后的 `True`：再 all-gather 之后，两张卡都和直接 all-reduce 的结果逐位相等。

### 2. 停在中间的好处一：重复的活只做一份

一层里 all-reduce 之后是「加残差、RMSNorm」，每个 token 各算各的。每张卡都有全部 token 时，几张卡就把同一件事做了几遍。停在 reduce-scatter 之后做，每张卡只做自己那一段：

![只有张量并行和加上序列并行时，一层里每张卡的 token 数](/img/in-post/communication-operators-all-reduce-and-overlap-layer-shapes.svg)

这种按 token 分工的做法叫**序列并行**（Sequence Parallelism，SP）。

加残差要求两边的形状一样：reduce-scatter 的结果只有 4 行，残差也必须是同样的 4 行。所以残差从模型入口起就是切开的，整个前向过程中不拼回来，拼的只是归一化之后要送进矩阵乘的那一份。以 vLLM 的 MiniMax-M3 为例，7 个 token、2 张卡，attention 这半层里每张卡手上的行数是：

| 步骤 | 做什么 | hidden_states | residual |
|---|---|---:|---:|
| 模型入口 | `sp_shard`：补到 8 行，各取自己的 4 行 | 4 | 4 |
| RMSNorm | 每行各算各的 | 4 | 4 |
| `sp_all_gather` | 拼成 8 行，去掉补的 1 行 | 7 | 4 |
| `qkv_proj`、attention | attention 要看到所有 token | 7 | 4 |
| `o_proj` + reduce-scatter | 部分和补到 8 行，相加，各拿 4 行 | 4 | 4 |
| 加残差、RMSNorm | 4 行加 4 行 | 4 | 4 |

表：序列并行时 hidden_states 与残差的行数（vLLM v0.35.0 的 MiniMax-M3，第一层）

每层两次 all-reduce，变成两次 reduce-scatter 加两次 all-gather。传的数据没有变多：前面两阶段的 all-reduce，里面本来就是这两步。字节数怎样算，见[《集合通信原语与代价模型》的「组合与对偶」一节](/collective-communication-primitives-and-cost-model.html#2-组合与对偶)；训练里怎样用它，见[《并行策略全景》的「张量并行与序列并行」一章](/parallelism-strategies-which-state-to-shard.html#三张量并行与序列并行)。

### 3. 好处二：能和矩阵乘同时做

拆开之后，每一行数据只有一个去处。这让通信可以提前开始：

- reduce-scatter 前面是矩阵乘。卡 1 要的只是 t4–t6 这几行，这几行算完就能发，不用等整个矩阵乘结束；
- all-gather 后面是矩阵乘。自己那几行本来就在手里，可以先乘起来，别人的到一段乘一段。

下一章把它写出来。

## 九、自己写：算完一块就发一块

### 1. 矩阵乘在前：先算要发走的

![行并行 GEMM 按收件人分块：先算对方要的 4 行，再算自己的 4 行](/img/in-post/communication-operators-all-reduce-and-overlap-chunked-gemm.svg)

```python title="矩阵乘 + reduce-scatter，按收件人分块（PyTorch，CPU，用列表模拟多张卡）"
def matmul_reduce_scatter(xs, Ws, log):
    n = len(xs)
    xs = [pad_tokens(x, n) for x in xs]
    inbox = [[] for _ in range(n)]
    for step in range(1, n + 1):
        for r in range(n):
            # !ref rs-dst
            dst = (r + step) % n
            # !ref rs-rows
            part = F.linear(xs[r].chunk(n)[dst], Ws[r])
            inbox[dst].append(part)
            log.append(f"第 {step} 步 rank {r} 算第 {dst} 段，" + ("留下" if dst == r else f"发给 rank {dst}"))
    # !ref rs-sum
    return [sum(parts) for parts in inbox]
```

```text title="rs_ag_overlap.py 的输出（同上；矩阵乘 + reduce-scatter）"
第 1 步 rank 0 算第 1 段，发给 rank 1
第 1 步 rank 1 算第 0 段，发给 rank 0
第 2 步 rank 0 算第 0 段，留下
第 2 步 rank 1 算第 1 段，留下
[True, True]
```

- [第 `step` 步算给卡 `r + step` 的](#rs-dst)：同一步里各张卡的收件人都不同，不会挤到一处；最后一步轮到自己；
- [只算收件人要的那几行](#rs-rows)：一次大矩阵乘变成 n 次小的；
- [收齐再相加](#rs-sum)。最后一行 `[True, True]`：两张卡都和「先整个算完，再 reduce-scatter」逐位相等。

### 2. 矩阵乘在后：先乘自己的

反过来，all-gather 之后接列并行的矩阵乘。假设下一层的权重是 $$W_2 = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}$$，每张卡一行：

```python title="all-gather + 矩阵乘，先乘自己的段（PyTorch，CPU，用列表模拟多张卡）"
def all_gather_matmul(shards, W_rows, log):
    n = len(shards)
    out = []
    for r in range(n):
        pieces = [None] * n
        for step in range(n):
            # !ref ag-src
            src = (r + step) % n
            pieces[src] = F.linear(shards[src], W_rows[r])
            log.append(f"rank {r} 第 {step} 步乘 rank {src} 的段")
        out.append(torch.cat(pieces))
    return out
```

```text title="rs_ag_overlap.py 的输出（同上；all-gather + 矩阵乘，倒数第二行是两张卡各自的 7 个输出）"
rank 0 第 0 步乘 rank 0 的段
rank 0 第 1 步乘 rank 1 的段
rank 1 第 0 步乘 rank 1 的段
rank 1 第 1 步乘 rank 0 的段
[[21, 2, 10, 11, 13, 22, 31], [83, 6, 40, 43, 49, 86, 123]]
True
```

[第 0 步乘的是自己的段](#ag-src)，不用等任何人。这期间别人的段正在路上，第 1 步就能接着乘。

### 3. 省下的是计算等通信的时间

![行并行 GEMM 与 reduce-scatter 的三种排法](/img/in-post/communication-operators-all-reduce-and-overlap-timeline.svg)

**说明**：

- 三种排法传的数据一样多，差别是计算要不要停下来等通信；
- **方案一**就是上面写的顺序。GPU 上要用两条 [stream](# "tip: GPU 上的任务队列。同一条 stream 里的 kernel 依次执行，不同 stream 里的可以同时执行。")：一条算下一块，另一条传上一块；
- **方案二**切得更细，连 kernel 都不分开：同一个 kernel 里，一部分线程算，另一部分线程传；
- 块不是越小越好。块太小，矩阵乘占不满 GPU，反而慢。所以这几种做法都只在 token 够多时才用。

上面的代码是一步步轮流执行的，只验证了「这样排，结果不变」，没有测时间。

## 十、现有的三种重叠做法与选择

### 1. 方案一：分块流水（PyTorch）

PyTorch 的 `torch.ops.symm_mem.fused_matmul_reduce_scatter` 就是上一章第 1 节的真实版本。它多解决了一个问题：上一块还在被别的卡读，下一块写到哪里？

![PyTorch fused_matmul_reduce_scatter 的两条 stream 和两块缓冲区](/img/in-post/communication-operators-all-reduce-and-overlap-two-buffers.svg)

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

- [算给卡 `rank + step` 的那块](#pt-produce)，写进这一步用的缓冲区。顺序和上一章的代码一样，[自己的最后算](#pt-own)；
- [到对方的缓冲区里把给我的那块取走](#pt-pull)，前后各等一次，防的还是第三章那两种错；
- 全部取完，再把 n 份部分和相加。

好处是不用改矩阵乘的 kernel，现成的就能用。反方向的 `fused_all_gather_matmul` 默认也这样做。

> [!NOTE] 第 2 步开头的空转
> 第 1 步和第 2 步在两条 stream 上，谁先被 GPU 调度没有保证。如果有的卡先算第 1 步、有的卡先算第 2 步，它们就会在等待时互相错开，白白等上一整块。代码里的 `torch.cuda._sleep(100)` 给第 2 步那条 stream 加一个很短的空转，几乎能保证每张卡都先算第 1 步。


### 2. 方案二：一个 kernel 里边算边加（vLLM 的 GemmRsAr）

分块流水要把矩阵乘切成几个 kernel。`GemmRsAr` 只发起一个 kernel，矩阵乘和 reduce-scatter 都在里面。矩阵乘的输出本来就是按 128 × 128 的小块（tile）一块一块算出来的，**一块算完，这一块就可以开始相加**：

![GemmRsAr：每算完一块就置标志，通信 warp 随后规约这一块](/img/in-post/communication-operators-all-reduce-and-overlap-gemm-rs.svg)

#### 2.1 四组 warp 分工

[warp](# "tip: GPU 上 32 个线程一组、同步执行的单位。一个线程块由若干个 warp 组成，不同的 warp 可以分工做不同的事。") 是 GPU 上 32 个线程一组的单位，同一个线程块里的几个 warp 可以做不同的事。`GemmRsAr` 的一个线程块有 10 个 warp，分成四组：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：GemmRsAr 一个 CTA 里各组 warp 的分工（RS 模式，vLLM v0.35.0）
flowchart TB
    TMA["<b>TMA warp（warp 9）</b><br/>• 把 A、B 的一块从显存搬进共享内存"]
    MMA["<b>MMA warp（warp 8）</b><br/>• 发 tcgen05 矩阵乘，累加结果放在 tensor memory"]
    EPI["<b>epilogue warp（warp 0–3）</b><br/>• 把一个 128 × 128 的输出 tile 写进本卡的 partial<br/>• 到负责这些 token 的卡上，把 flags 里的计数加 1"]
    COM["<b>通信 warp（warp 4–7）</b><br/>• 轮询本卡 flags 里的计数，等它数到卡数<br/>• multimem.ld_reduce：交换机把各卡 partial 同一位置的数相加<br/>• 写进本卡的输出"]
    TMA -- "共享内存里的一块" --> MMA
    MMA -- "一个 tile 算完" --> EPI
    EPI -- "计数加 1" --> COM
```

图里的 TMA 是 GPU 上的异步拷贝单元，tcgen05 是 Blackwell 的矩阵乘指令，CTA 就是线程块。前三组是普通的矩阵乘，写法见[《Tensor Core GEMM（下）——Hopper 与 CUTLASS》的「分工：有的线程只搬，有的只算」一章](/tensor-core-gemm-hopper-and-cutlass.html#五分工有的线程只搬有的只算)；多出来的是通信这一组。

#### 2.2 每张卡的三块缓冲区

计算和通信的 warp 靠两块共享的显存交接：`partial` 放数据，`flags` 放「算完了几份」。

![GemmRsAr 在两张卡上的 partial、flags 和输出，每格是一个 tile](/img/in-post/communication-operators-all-reduce-and-overlap-gemm-rs-buffers.svg)

| 缓冲区 | 形状 | 放什么 | 谁写、谁读 |
|---|---|---|---|
| `partial` | `[max_M, N]`，bf16，对称内存，带多播地址 | 本卡矩阵乘的部分和 | 本卡写；交换机来取 |
| `flags` | `grid_m × (N / 128) + SM 数` 个 int32，对称内存 | 每个 tile 一个计数，末尾每个线程块另有一个 | 各张卡都来加 1；本卡读 |
| 输出 | `[M / n, N]`，bf16，每次调用新分配 | 本卡负责的那段 token 的总和 | 本卡写 |

表：`GemmRsAr` 每张卡的缓冲区（v0.35.0）

`max_M` 是 `max_num_batched_tokens` 向上取到 TP 卡数的倍数，`N` 是隐藏维，`grid_m` 是 token 方向上的 tile 数。8192 个 token、隐藏维 4096 时，`partial` 是 8192 × 4096 × 2 字节 = 64 MiB，启动时就分配好。

**说明**：

- **部分和写在自己这里，计数加在收件人那里**。卡 0 算完第 9 块（行 256–383），数据留在自己的 `partial`，然后到卡 1 的 `flags` 上加 1，因为这几行归卡 1；
- **收件人只看自己的 `flags`**。计数到 2，说明两张卡的这一块都写好了。这和第四章 `start` 标志的「写别人的，看自己的」是同一个办法；
- **相加由交换机做**。通信 warp 用 `partial` 的多播地址读这一块，交换机从两张卡各取一份，加好再返回，和第四章的多播求和是同一条指令。

#### 2.3 一个计数从 0 数到 4 再清零

计数用完要清零，下一次调用才能再用。通信 warp 处理的块比矩阵乘的小：2 张卡时，一个 128 行的 tile 分成两个 64 行的小块去加。两个都加完，才能清零。跟着卡 0 的一个计数走一遍：

| 顺序 | 发生了什么 | 计数 |
|---:|---|---:|
| 0 | 调用开始 | 0 |
| 1 | 卡 0 写完这个 tile，加 1 | 1 |
| 2 | 卡 1 写完同一个位置的 tile，加 1 | 2 |
| 3 | 卡 0 的通信 warp 看到计数不小于 2，两个 64 行的小块开始相加 | 2 |
| 4 | 一个小块加完，加 1 | 3 |
| 5 | 另一个小块加完，加 1，发现自己是最后一个 | 4 |
| 6 | 最后一个负责清零 | 0 |

表：`flags` 里一个计数在一次调用中的变化（2 张卡、512 个 token）

第 1、2 步哪张卡先到都可以。第 3 步的条件是「不小于」，因为另一个小块可能已经加完，计数已经是 3。

还差第三章的第二次等待：卡 0 加完了自己的 256 行，卡 1 可能还在读卡 0 的 `partial`。这时卡 0 如果进入下一次调用，就会把它覆盖掉。`flags` 末尾那几个计数就管这件事：每个线程块干完活，用多播给所有卡的对应计数加 1，等自己这边数到 2 再退出，退出前清零。

#### 2.4 好处与代价

- **好处**：没有块与块之间的等待，矩阵乘也不用切小；
- **代价**：整个矩阵乘 kernel 要自己写，只能跑在 Blackwell 上，而且要有交换机多播。

源码在 `vllm/model_executor/kernels/linear/cute_dsl/gemm_rs_ar.py`。能不能用的三次检查，以及它的 all-reduce 模式，见[附录](#11-gemmrsar-的三次检查与-all-reduce-模式)。

### 3. 方案三：矩阵乘自己看输入到了没有

前两种的矩阵乘在通信前面。all-gather 在前、矩阵乘在后时，还有一种办法：矩阵乘只发起一次，kernel 在读某一段输入之前，先看这一段到了没有。

![方案三：GEMM kernel 按信号逐段读 all-gather 的结果](/img/in-post/communication-operators-all-reduce-and-overlap-async-input.svg)

对应 PyTorch 的 `torch.ops.symm_mem._async_input_mm`。每段输入配一个信号，放在 `A_signals` 里，0 是没到，1 是到了：

```python title="torch/distributed/_symmetric_memory/__init__.py：_fused_all_gather_matmul_native（PyTorch v2.14.0，节选，省略了录 CUDA Graph 时的分支）"
A = A_shard.new_empty(A_shard.shape[0] * world_size, A_shard.shape[1])
A_signals = torch.zeros(world_size, dtype=torch.uint32, device=A_shard.device)
A_shards = A.chunk(world_size)

# !ref ai-own
A_shards[rank].copy_(A_shard)
...
    _SymmetricMemory.stream_write_value32(A_signals, rank, 1)
...
# !ref ai-mm
out = torch.ops.symm_mem._async_input_mm(A, B, A_signals, rank)
for step in range(1, world_size):
    src_rank = (rank + step) % world_size
    src_buf = symm_mem.get_buffer(src_rank, A_shard.shape, A_shard.dtype)
    with backend_stream:
        # !ref ai-copy
        A_shards[src_rank].copy_(src_buf)
        ...
            # cuStreamWriteValue32 issues a system level fence before the write
            _SymmetricMemory.stream_write_value32(A_signals, src_rank, 1)
```

4 张卡时，卡 0 上的先后是：

| 顺序 | 通信 stream | `A_signals` | 矩阵乘 kernel |
|---:|---|---|---|
| 1 | | [1, 0, 0, 0] | [自己的段放好](#ai-own)，[发起](#ai-mm)，从第 0 段乘起 |
| 2 | [拷完卡 1 的段，写信号](#ai-copy) | [1, 1, 0, 0] | 乘完第 0 段，接着乘第 1 段 |
| 3 | 正在拷卡 2 的段 | [1, 1, 0, 0] | 第 1 段乘完，轮到第 2 段，信号是 0，停下来等 |
| 4 | 拷完卡 2 的段，写信号 | [1, 1, 1, 0] | 继续，乘第 2 段 |
| 5 | 拷完卡 3 的段，写信号 | [1, 1, 1, 1] | 乘第 3 段，结束 |

表：方案三里信号与矩阵乘的先后（卡 0；一种可能的快慢）

各张卡都从自己的段乘起，第 k 步去拷第 `rank + k` 张卡的段，所以不会同时去读同一张卡。

它只能用在 all-gather 在前的那一侧。PyTorch 里要设环境变量 `TORCH_SYMM_MEM_ENABLE_NATIVE_ASYNC_TP` 才启用，而且只在总 token 数 2049 到 4096 之间用；其他条件见[附录](#9-pytorch-的-fused_all_gather_matmul-有三条路)。

### 4. vLLM 里谁会用到

#### 4.1 前提：模型代码写了序列并行

重叠要先把 all-reduce 拆开。vLLM v0.35.0 不会自动拆，要模型代码自己写，写了的有 Kimi-K3、MiniMax-M3、DeepSeek-V4、Qwen4-exp 等。Llama 没有，走的还是第五、六章那几条路。

> [!NOTE] 旧资料里的序列并行 pass
> vLLM v0.28.0 里还有一个 `SequenceParallelismPass`，由 `pass_config` 的 `enable_sp`、`fuse_gemm_comms` 打开，能在图上自动把 all-reduce 拆开，再和矩阵乘合起来。v0.35.0 已经没有这个 pass 和这两个配置，网上照旧版本写的打开方法不再适用。

#### 4.2 每次调用看 token 数

写了的模型，每一步还要按 token 数选。以 MiniMax-M3 的行并行层为例：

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

和 all-reduce 一样，每次调用看这一步的 token 数：不少于 1024 用融合 kernel，不到就先算完再 reduce-scatter。依据写在注释里：低于这个数，两种一样快。

#### 4.3 各种场景用哪一种

| 场景 | 用什么 |
|---|---|
| 模型没写序列并行 | all-reduce，走第五章的判断链 |
| 写了，但这一步的 token 比卡数还少 | 这一步不拆，照常 all-reduce |
| 矩阵乘 + reduce-scatter，token 少 | 先算完，再 `sp_reduce_scatter` |
| 矩阵乘 + reduce-scatter，至少 128 个 token（MiniMax-M3 要 1024），Blackwell，开了 `VLLM_ENABLE_GEMM_RS` | `GemmRsAr`（方案二） |
| all-gather + 矩阵乘，token 少 | 先 `sp_all_gather`，再算 |
| all-gather + 矩阵乘，每张卡至少 1024 个 token，权重没量化，不在录 CUDA Graph | PyTorch 的 `fused_all_gather_matmul`（方案一或三） |

表：vLLM v0.35.0 里 reduce-scatter、all-gather 与矩阵乘怎样排

门槛来自 Blackwell 上的测量，换一种卡就不一定合适。`sp_` 开头的几个函数和各自的条件见[附录](#10-vllm-的序列并行函数)。

训练里同样的事由 Megatron-LM 打开、Transformer Engine 执行，每个 GEMM 用哪种方法见[附录](#12-训练侧megatron-lm-与-transformer-engine)。

### 5. 打开，以及接一种新的融合 kernel

#### 5.1 打开 GemmRsAr

模型写了序列并行，部署满足它的条件（例如 Kimi-K3 要开专家并行），再设 `VLLM_ENABLE_GEMM_RS=1`。启动日志里会有 `GEMM-RS is enabled.`，或者 `GEMM-RS is disabled because …` 加上原因。

#### 5.2 接一种新的要写什么

照 `GemmRsAr` 的样子写四样东西：

| 什么时候 | 写什么 | 看什么 |
|---|---|---|
| 启动时，一次 | `maybe_init_xxx(...)`：分配对称内存，不能用就返回 `False` 并说明原因 | 平台、数据类型、卡数。所有进程结论一致 |
| 构造模型时，每层一次 | `can_run(linear)` | 权重的形状、量化方式。这时权重可能还没加载 |
| 每次调用 | `should_run(x)` | 只看形状 |
| 每次调用 | `apply(x, linear)` | 补出来的行要填 0，后面的代码会读到 |

表：一种「矩阵乘 + reduce-scatter」融合 kernel 要写的四样东西

另外要在 `kernel_warmup.py` 里加上预热，在 `envs.py` 里加一个默认关的开关。和第七章不同的是，这里没有一条公共的判断链可以插：它替代的是「一个线性层加一次通信」，只有模型代码知道哪两个挨在一起，所以选择写在模型的 `forward` 里。

### 6. 小结

| 做法 | 用在哪一侧 | 靠什么知道数据好了 | 好处 | 限制 |
|---|---|---|---|---|
| 方案一：分块流水 | 两侧都行 | 每块前后各一次全体等待 | 矩阵乘的 kernel 不用改 | 每块变小，可能占不满 GPU<br/>块之间要等待 |
| 方案二：单 kernel 融合 | 矩阵乘 + reduce-scatter | 每个 tile 一个计数 | 矩阵乘不切小，没有块之间的等待 | 整个 kernel 要自己写<br/>只支持 Blackwell，要多播 |
| 方案三：按信号读输入 | all-gather + 矩阵乘 | 每段输入一个信号 | 矩阵乘不切小 | 只能用在 all-gather 之后<br/>PyTorch 里只在一段很窄的 token 数范围启用 |

表：三种重叠做法的比较

## 十一、测试与验收

### 1. 和谁比，差多少算对

| 测什么 | 和谁比 | 差多少算对 |
|---|---|---|
| all-reduce，不压缩数据的 | 各张卡的输入直接相加 | 挑能精确表示的输入，要求逐位相等 |
| PyTorch 对称内存 | 同上 | `atol=2.5, rtol=0.1` |
| `GemmRsAr` | `torch.mm` 之后再 `dist.reduce_scatter_single` | `rtol=5e-2, atol=4.0`，两边是不同的矩阵乘，只能比到 bf16 的舍入误差 |

表：vLLM v0.35.0 的测试里几种实现的参照物与容忍度

写测试时要覆盖：

- **图里图外各跑一遍**。同一个实现，录进 CUDA Graph 和不录，走的代码不同；
- **「接不接」单独测**。它不需要多张卡。正好等于上限、差一个字节不是 16 的倍数，这类边界都在这里测；
- **除不尽的 token 数**。`GemmRsAr` 的测试取 129、257、1023、1024、8191，并检查补出来的行是 0；
- **连着调用两次**。第三章漏掉第二次等待的错，只调用一次测不出来。

测试文件清单见[附录](#13-测试文件清单)。

### 2. 确认线上用的是哪个

- **all-reduce**：启动日志里有一行 `Using [...] all-reduce backends (in dispatch order) for group 'tp:0' out of potential backends: [...]`，列出**能用**的候选。它不说某一次用了谁，要拿当时的 token 数对第五章的图；
- **和 RMSNorm 的融合**：打开 DEBUG 日志看 `Replaced N patterns`，注意先关掉编译缓存，见[第六章第 3 节](#36-怎样确认换了几处)；
- **`GemmRsAr`**：看 `GEMM-RS is enabled.`。某一层用不了时有一条 `Some projections are incompatible with GEMM-RS/AR; using the unfused path instead.`。

按症状排查的顺序见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

## 十二、本文小结

- **all-reduce 算什么**：张量并行时每张卡只算出部分和，要逐个数相加，每张卡都拿到总和。一次的消息是 T × 隐藏维 × 每个数的字节数，和卡数无关。
- **自己写**：每张卡把数据放进自己那一格，等齐，互相读、相加，再等所有人读完。少了最后一次等待，会读到下一次的数据。
- **一阶段与两阶段**：一阶段少等一次，适合小消息；两阶段每张卡只加一段，从别的卡读的数据是 $$2\frac{n-1}{n}S$$，适合大消息。
- **三种走法**：直接读对方显存；借交换机的多播，读是求和（PyTorch 对称内存），写是复制（FlashInfer）；NCCL 沿环传，什么都接，兜底。
- **每次调用才选**：启动时把能用的都建好，每次逐个问，第一个答应的就用。4 张 H100、Llama 3 8B 不开编译时，7、1000、2048、8192 个 token 分别走 FlashInfer、custom、对称内存、NCCL；换成 2 张卡，四种全归 FlashInfer。
- **代价**：没用上的候选也占显存；结果的末位可能随拼批变。
- **能提前就提前**：同样是 4 张 H100，默认部署里 1–256 个 token 在编译时换成和 RMSNorm 融合的 kernel，257–512 个在录 CUDA Graph 时选定，再多的才每次都问。2 张卡时全部融合，8 张卡只融合到 64 个。
- **融合 pass**：按 token 数分段编译，一段的上界不超过上限才换。它在图上把「all-reduce + 加残差 + RMSNorm」两个节点换成一个，总和不再写进显存。
- **拆成两半**：all-reduce = reduce-scatter + all-gather。中间的归一化每张卡只做一段；每行只有一个去处，矩阵乘可以按收件人切块，算完一块发一块。
- **三种重叠做法**：分块流水（两块缓冲区轮流用）、单 kernel 融合（每个 tile 一个计数）、按信号读输入（每段一个信号）。都要 token 够多才划算；vLLM v0.35.0 要模型自己写了序列并行才用得上。

**落地顺序**（加一种 all-reduce 时）：

1. 两个进程、一个 kernel，连着调用几次，和直接相加逐位比；
2. 写 `__init__` 的检查，默认不可用，逐项放开；
3. 写 `should_use`，上限先取小一点，边界单独测；
4. 加开关（默认关），插在 NCCL 前面，跑通一个模型；
5. 做基准，定上限和它在链上的位置，把机器、卡数和数据写进注释；
6. 再处理 CUDA Graph、`VLLM_BATCH_INVARIANT` 和融合。

**配套代码**：[`operator-development/per-step-selection/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/per-step-selection) 下三个脚本。

- `shm_all_reduce.py`（第二、三、五章）：两个进程加共享内存，笔记本 CPU 上真的跑；
- `triton_all_reduce.py`（第三章）：没有 GPU 时用 Triton 的解释器跑；
- `rs_ag_overlap.py`（第八、九章）：用列表模拟多张卡，CPU 即可。

它们验证的是数值和先后顺序，都没有在多张 GPU 上跑过，也不说明快慢。真实的实现至少要两张能直接互访的 GPU；用到多播的要有 NVSwitch；`GemmRsAr` 要 Blackwell。

## 十三、自测

1. 把第二章例子里 t4 的输入改成 [3, 2]，两张卡的部分和各是多少？all-reduce 之后呢？

   <details markdown="1"><summary>答案</summary>
   卡 0 是 3 × [1, 2] = [3, 6]，卡 1 是 2 × [10, 30] = [20, 60]，相加是 [23, 66]。两张卡都得到 [23, 66]。
   </details>

2. 共享内存版的 all-reduce，去掉第一次等待和去掉第二次等待，各可能读到什么？

   <details markdown="1"><summary>答案</summary>
   去掉第一次：对方还没放好，读到上一次调用留下的旧数。去掉第二次：对方没等我读完就放了下一次的数据，读到的是下一次的数。两种都不报错。
   </details>

3. 4 张卡，消息 16 MiB。一阶段和两阶段，每张卡各要从别的卡读多少？

   <details markdown="1"><summary>答案</summary>
   一阶段读另外 3 张卡的整份，3 × 16 = 48 MiB。两阶段每一阶段读 3 段，每段 4 MiB，两阶段一共 24 MiB。
   </details>

4. 隐藏维 8192、bf16 的模型，4 张 H100，一步有 100 个 token。不开编译时谁来做 all-reduce？默认（开编译）时呢？

   <details markdown="1"><summary>答案</summary>
   消息是 100 × 8192 × 2 = 1638400 字节，约 1.56 MiB，不超过 FlashInfer 的 2 MiB，不开编译时由 FlashInfer 接。默认开编译时，融合的上限是 2 MiB ÷ (8192 × 2) = 128 个 token，100 不超过它，所以这次 all-reduce 已经和后面的 RMSNorm 合成一个 kernel，不走判断链。
   </details>

5. 4 张 H100、Llama 3 8B、默认配置，这一步有 300 个 token。all-reduce 用哪种实现，什么时候定的？换成 2 张 H100 呢？

   <details markdown="1"><summary>答案</summary>
   300 超过融合的上限 256，不超过默认录图的上限 512，所以重放的是录好的图，补到 304 个 token。304 × 8 KiB 约 2.4 MiB，FlashInfer 不接，vLLM custom 接（小于 8 MiB）。这是录图时定的，这一步不再问。

   2 张卡时 FlashInfer 的上限是 64 MiB，相当于 8192 个 token，所有批都落在同一份编译结果里，300 个 token 用的是和 RMSNorm 融合的 kernel，编译时就定了。
   </details>

6. 为什么「接不接」的函数不能看张量里的数，比如「全是 0 就跳过」？给出两个理由。

   <details markdown="1"><summary>答案</summary>
   第一，要看数就得等 GPU 算完、再拿回 CPU，每次都要停下来等。第二，录进 CUDA Graph 之后这个函数不再执行，录图时的数和重放时的数不一样。还有一个：各张卡的数不同，会答得不一样，两边走了不同的实现，互相等到永远。
   </details>

7. 10 个 token、4 张卡做 reduce-scatter，每张卡拿到几行？最后一张卡拿到什么？

   <details markdown="1"><summary>答案</summary>
   10 补到 12，每张卡 3 行。最后一张卡拿到第 9 到 11 行，也就是 t9 的总和，加两行补的 0。
   </details>

8. MiniMax-M3 开了序列并行和 `VLLM_ENABLE_GEMM_RS=1`，4 张 Blackwell。一步 2048 个 token，另一步 512 个，`o_proj` 之后各走哪条路？

   <details markdown="1"><summary>答案</summary>
   门槛是 1024 个 token。2048 个走 `GemmRsAr`，矩阵乘和 reduce-scatter 在一个 kernel 里；512 个先做普通的矩阵乘，再 `sp_reduce_scatter`。
   </details>

9. 4 张卡用 `GemmRsAr`，1024 个 token。卡 1 写完了行 512–639 的一个 tile，接下来做什么？

   <details markdown="1"><summary>答案</summary>
   每张卡负责 256 行，行 512–767 归卡 2。部分和留在卡 1 自己的 `partial` 里，卡 1 到卡 2 的 `flags` 上给这个 tile 的计数加 1。卡 2 看到计数到 4，才用多播地址去读，由交换机把四张卡的这一块加起来。
   </details>

10. 日志里 `Replaced N patterns` 一条也没有，是不是说明融合没有生效？

    <details markdown="1"><summary>答案</summary>
    不一定。编译结果会存盘，命中缓存时 pass 不运行，也就不打印。设 `VLLM_DISABLE_COMPILE_CACHE=1` 再启动一次；还是没有，就看 `Enabled custom fusions:` 里有没有 `allreduce_rms`，再对着第六章的表逐项查。
    </details>

## 十四、附录

查资料时用，顺着读可以跳过。数字和条件都来自 vLLM v0.35.0 的源码，另有注明的除外。

### 1. 三张上限表

[compute capability](# "tip: NVIDIA 给每代 GPU 架构的编号。9.0 是 Hopper（H100、H200），10.x 是 Blackwell 一代；源码注释里 10.7 标的是 sm_107 (Rubin)。") 是 GPU 架构的编号，H100 是 9.0。

| compute capability | 2 卡 | 4 卡 | 6 卡 | 8 卡 |
|---|---:|---:|---:|---:|
| 9.0 | 64 MiB | 32 MiB | 512 KiB | 256 KiB |
| 10.0 | 2 MiB | 2 MiB | 1 MiB | 1 MiB |
| 10.3 | 4 MiB | 4 MiB | 8 MiB | 4 MiB |
| 10.7 | 4 MiB | 4 MiB | 8 MiB | 4 MiB |

表：`CUSTOM_ALL_REDUCE_MAX_SIZES`：对称内存可用时 custom all-reduce 的上限（`all_reduce_utils.py`，v0.35.0）

custom all-reduce 另有一个默认上限 8 MiB。PyTorch 对称内存也能用时，两个取小，所以 H100 上 2、4 卡是 8 MiB，6 卡 512 KiB，8 卡 256 KiB。比较用小于号，正好 8 MiB 不接。

| compute capability | 2 卡 | 4 卡 | 6 卡 | 8 卡 |
|---|---:|---:|---:|---:|
| 9.0 | 64 MiB | 32 MiB | 64 MiB | 64 MiB |
| 10.0 | 8 MiB | 32 MiB | 128 MiB | 128 MiB |
| 10.3 | 4 MiB | 32 MiB | 32 MiB | 64 MiB |
| 10.7 | 4 MiB | 32 MiB | 32 MiB | 64 MiB |

表：`SYMM_MEM_ALL_REDUCE_MAX_SIZES`：PyTorch 对称内存 all-reduce 的上限，同时是它常驻缓冲区的大小（`all_reduce_utils.py`，v0.35.0）

PyTorch 对称内存只接 bf16，不超过上限就接。同样是它，H100 上 4、6、8 卡用交换机做加法，2 卡用两阶段读对方显存；Blackwell 上 6、8 卡才用交换机。

| compute capability | 2 卡 | 4 卡 | 8 卡 | 16 卡 |
|---|---:|---:|---:|---:|
| 9.0 | 64 MiB | 2 MiB | 0.5 MiB | 不支持 |
| 10.0 | 64 MiB | 32 MiB | 1 MiB | 64 MiB |
| 10.3 | 64 MiB | 64 MiB | 4 MiB | 64 MiB |
| 10.7 | 64 MiB | 64 MiB | 2 MiB | 不支持 |

表：`FI_ALLREDUCE_FUSION_MAX_SIZE_MB`：FlashInfer all-reduce 的默认上限（`vllm/config/compilation.py`，v0.35.0）

FlashInfer 还要求输入正好 2 维、每行的字节数是 16 的倍数，数据类型是 fp16、bf16 或 fp32。`mnnvl` 后端在 Blackwell 的几种卡数上另有一张 `FI_MNNVL_ALLREDUCE_MAX_SIZE_MB`，查得到就用那张。

6 张 H100 时 FlashInfer 不支持，小于 512 KiB 走 custom，到 64 MiB 走 PyTorch 对称内存，再大走 NCCL。

### 2. NCCL 的对称内存模式

设 `VLLM_USE_NCCL_SYMM_MEM=1` 打开，要求 NCCL 不低于 2.27.3。vLLM 在 NCCL 的对称内存里分配输入和输出，把数据复制进去，NCCL 就能用专门的 kernel。它的「接不接」是两段：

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

至少 4 张卡才用。[中间挖了一个洞](#nccl-hole)：4 卡是 16 KiB 到 512 KiB，8 卡是 16 KiB 到 128 KiB，这一段留给 custom all-reduce。源码注释里记的 8 卡基准（H100 和 GB200）是：2K–16K 它快 1.35–1.48 倍，32K–64K custom 更快，128K–1G 它快 1.12–6.14 倍。

### 3. FlashInfer 的 PCIe IPC 版本

给**没有 NVLink、只有 PCIe** 的机器做小消息用，也是直接读对方显存。设 `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1` 打开，单机 2、4、8 卡。

它把选择往前挪得最彻底：构造时什么都不分配，等到启动末尾、录 CUDA Graph 之前，已经知道隐藏维和要录哪几种 batch 大小了，才逐个大小调优并准备好。运行时只接准备过的形状。

### 4. AMD 上的两种

**AITER 的 custom all-reduce**（`aiter_custom_all_reduce.py`）。[AITER](# "tip: AMD 的 AI 算子库（AI Tensor Engine for ROCm），给 AMD 显卡提供调优过的 kernel。") 自带一个同名的 `CustomAllreduce`，也是直接读对方显存，vLLM 只包了一层。建成之后，vLLM 自己的那个就不再建。能接的输入不超过 64 MiB。

**QuickReduce**（`quick_all_reduce.py`）。只在 MI300 系列上用，**先把数据压缩再传**。档位有 `FP`（不压缩）、`INT8`、`INT6`、`INT4`、`INT3`，由 `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION` 指定，默认不启用。传的数据少了，但压缩和解压要花时间，结果也有损失，所以它要消息**够大**才接：

```python title="vllm/distributed/device_communicators/quick_all_reduce.py：QuickAllReduce.should_quick_allreduce（v0.35.0，节选）"
min_size = self.qr_min_size
if min_size is None:
    min_size = self._QR_MIN_SIZE[(dtype, self.world_size)][
        self.qr_quant_level.value
    ]
return inp_size <= self.qr_max_size and inp_size >= min_size
```

下限按数据类型、卡数和档位查表，例如 fp16、2 卡、`INT4` 是 1 MB，bf16、4 卡、`INT8` 是 64 MB。

### 5. Intel GPU、CPU 与基类

这三个不是 `CudaCommunicator` 里的候选，是别的平台上顶替整个 `CudaCommunicator` 的类：

- `DeviceCommunicatorBase`：直接调 `torch.distributed.all_reduce`，没有别的选择；
- `XpuCommunicator`（Intel GPU）：平时也调 `torch.distributed.all_reduce`。打开 `VLLM_BATCH_INVARIANT` 时自己做：不超过 4 MiB 的先 all-gather 再按卡的顺序相加，更大的分段做；
- `CpuCommunicator`：编出来的 CPU 扩展支持共享内存时，用 vLLM 自己的共享内存实现，否则用 `torch.distributed`。构造时就定了。

### 6. 影响 all-reduce 的开关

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

### 7. 完整的判断链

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

- FlashInfer 最先被问，执行却排在中间。提前问是为了挡住 NCCL 对称内存：FlashInfer 接的消息不交给它；
- QuickReduce、AITER 只在 AMD 上有，PCIe IPC 和 NCCL 对称内存默认关着；
- 图里省了一支：ROCm 上设了 `VLLM_BATCH_INVARIANT`、输入又是浮点数时，问完 vLLM custom 就走 `all_reduce_batch_invariant`，不再往下问；
- 启动日志里列出的顺序和这条链不完全一样，排查时以代码为准。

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

### 8. 融合 pass 的其他模式

`AllReduceFusionPass` 一共注册 8 种图模式，每种各有 eps 为 1e-5 和 1e-6 的两份：

| RMSNorm 的种类 | 不带残差 | 带残差 | 额外条件 |
|---|---|---|---|
| 普通 RMSNorm | `AllReduceRMSNormPattern` | `AllReduceFusedAddRMSNormPattern` | 无 |
| Gemma 式（权重先加 1） | `AllReduceGemmaRMSNormPattern` | `AllReduceFusedAddGemmaRMSNormPattern` | 无 |
| 普通，后面再接 FP8 量化 | `AllReduceFusedRMSNormStaticQuantFP8Pattern` | `AllReduceFusedAddRMSNormStaticQuantFP8Pattern` | 量化用的工作区建成了 |
| 普通，后面再接 NVFP4 量化 | `AllReduceFusedRMSNormStaticQuantNVFP4Pattern` | `AllReduceFusedAddRMSNormStaticQuantNVFP4Pattern` | 同上，且是 Blackwell |

表：`AllReduceFusionPass` 注册的图模式（vLLM v0.35.0）

不带残差的模式用在词嵌入之后。融合 kernel 总要一个残差，这里就传一个全 0 的张量，归一化结果写进另外分配的 `norm_out`。

**一阶段还是两阶段**：融合 kernel 内部也分这两种。默认的 `mnnvl` 后端由 FlashInfer 自己定，vLLM 不传；退到 `trtllm` 后端时，vLLM 按消息大小传，H100 上的分界是 2 卡 32 MiB、4 卡 2 MiB、8 卡 0.5 MiB。

**AMD 上**由另一个 pass `RocmAiterAllReduceFusionPass` 做，换成 AITER 的融合 kernel。打开的条件是 AITER 可用、TP 大于 1，`VLLM_BATCH_INVARIANT` 同样会关掉它。

### 9. PyTorch 的 fused_all_gather_matmul 有三条路

| 路径 | 条件（全局 M = 每卡行数 × 卡数） | 做法 |
|---|---|---|
| native | 设了环境变量 `TORCH_SYMM_MEM_ENABLE_NATIVE_ASYNC_TP`<br/>`gather_dim = 0`、输入连续<br/>每卡行数能被卡数整除<br/>2048 < 全局 M ≤ 4096<br/>只有一个 B | 方案三：另一条 stream 逐段拷入并置信号，`torch.ops.symm_mem._async_input_mm` 按信号读 |
| multimem | 有交换机多播<br/>`return_A = False`、`gather_dim = 0`<br/>全局 M ≤ 2048 | 先 `multimem_all_gather_out` 一次拼齐，再普通 `matmul`，不重叠 |
| 分解（默认） | 其余 | 方案一：`_pipelined_all_gather_and_consume`，先乘自己的段，再在两条 stream 上交替「拷一段、乘一段」 |

表：`fused_all_gather_matmul` 的三条路径（PyTorch v2.14.0）

native 就是第十章的方案三，分解是方案一，multimem 不重叠：token 很少时，一次多播就拿齐了，切块反而更慢。

也可以让编译器来改写。[Inductor](# "tip: torch.compile 默认的编译后端，把 FX 图改写、融合后生成 Triton 或 C++ 代码。") 的 `micro_pipeline_tp_pass` 在 `torch._inductor.config._micro_pipeline_tp` 为真时，把图上的「all-gather → mm」和「mm → reduce-scatter」换成 PyTorch 的两个融合算子。[torchtitan](# "tip: PyTorch 官方的大模型预训练参考实现，用原生的 FSDP、TP、PP 和 torch.compile 组装。") 的 async TP 不靠编译器改写：它把 TP 的线性层换成 `AsyncColumnParallelLinear`、`AsyncRowParallelLinear`（v0.5.0 的 `torchtitan/models/common/linear/async_linear.py`），前向和反向里直接调这两个融合算子。训练时怎样打开，见[《千卡配置与调优（下）》的「TP：分块流水」一节](/thousand-gpu-tuning-finding-lost-mfu.html#2-tp分块流水)。

### 10. vLLM 的序列并行函数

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

[录 CUDA Graph 时不用它](#sp-capture)，所以 decode 那些录成图的小 batch 一律不走。

什么部署打开序列并行，由模型自己定。Kimi-K3 的条件是不切流水线、开了专家并行、TP 大于 1，并且用 [MegaMoE](# "tip: vLLM 的一种 MoE 后端，配置是 kernel_config.moe_backend = deep_gemm_mega_moe。") 后端或有数据并行：MoE 本来就按每张卡的 token 分片处理，层与层之间保持分片，就省掉了来回拼。

reduce-scatter 和 all-gather 自己也是每次按大小选实现，写在 `CustomAllreduce` 里，都不接时交给 NCCL：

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

### 11. GemmRsAr 的三次检查与 all-reduce 模式

能不能用，分三次检查：

1. **启动时一次**（`maybe_init_gemm_rs_ar`）：不开 [ubatching](# "tip: vLLM 把一步的 batch 拆成几个 micro-batch 交替执行的模式，配置是 parallel_config.use_ubatching。")、bf16、Blackwell、TP 在 2 到 16 之间且整除 128、隐藏维是 128 的倍数、拿得到多播地址；
2. **构造模型时每层一次**（`can_run`）：这一层是不量化的 bf16，或者 FlashInfer 的两种 MXFP8；
3. **每次调用**（`should_run`）：至少 128 个 token。

它还有一个 all-reduce 模式：加好的结果再用多播写回每张卡。Kimi-K3 不开序列并行时用它，开关是 `VLLM_KIMI_K3_GEMM_AR`（默认 1）。一个进程只建一种模式，因为 `partial` 很大。

### 12. 训练侧：Megatron-LM 与 Transformer Engine

Megatron-LM（core_v0.21.0）用 `--sequence-parallel --tp-comm-overlap` 打开，它要求先开序列并行。Transformer Engine（v2.22.0）给一层里的每个 GEMM 定一种方法：

| 方法 | 默认用在 | 怎样重叠 | 默认参数 |
|---|---|---|---|
| `pipeline` | `proj_fprop`、`fc2_fprop`：前向里行并行 GEMM + reduce-scatter | GEMM 按行切成 `num_splits` 块，在计算 stream 上逐块算；第 i 块算完，通信 stream 上做第 i − 1 块的 reduce-scatter（`CommOverlapBase::split_overlap_rs`） | `num_splits` = 4<br/>`num_sm` = 16：通信 kernel 可用的 SM 数<br/>`set_sm_margin` 为真：GEMM 只用其余的 SM |
| `ring_exchange` | `qkv_fprop`、`fc1_fprop`：前向里 all-gather + 列并行 GEMM；以及反向里对应的两个 dgrad | 沿环逐步交换各卡的段，每收到一段算一段（`CommOverlapP2PBase::split_overlap_ag`） | `num_splits` = TP 卡数<br/>`num_sm` = 1<br/>`set_sm_margin` 为假 |
| `bulk` | 反向里 `qkv`、`fc1` 的 dgrad、wgrad | 一次整块的集合通信和一个与它无依赖的 GEMM 同时跑 | `num_sm` = 16 |
| `external` | `proj_wgrad`、`fc2_wgrad` | 和对应的 dgrad 那次重叠共用 | |

表：Transformer Engine v2.22.0 的四种 GEMM 与通信重叠方法

训练每一步的 token 数固定，缓冲区按这个形状建一次，所有 GEMM 都开着重叠；推理每步的 token 数都在变，才需要每次再看。参数怎样调，见[《千卡配置与调优（下）》的「TP：分块流水」一节](/thousand-gpu-tuning-finding-lost-mfu.html#2-tp分块流水)。

### 13. 测试文件清单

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

| 文件 | 测什么 |
|---|---|
| `tests/distributed/test_custom_all_gather_reduce_scatter.py` | `CustomAllreduce` 的 all-gather、reduce-scatter：MNNVL Lamport 后端的状态清理，multimem reduce-scatter 在 2、4、8 卡上 |
| `tests/kernels/test_gemm_rs_ar.py` | `GemmRsAr` 的 RS 和 AR 两种模式，bf16 与 FlashInfer 两种 MXFP8 权重，2 张 SM100 卡；M 取 129、257、1023、1024、8191 |
| `tests/models/kimi_k3/test_sequence_parallel.py` | 序列并行的辅助函数：补齐行的掩码、`sp_all_gather` / `sp_reduce_scatter` 优先走 custom kernel、没有时回退；按卡切开的 MLP 和不切的 MLP 结果一致 |

表：vLLM v0.35.0 里和 reduce-scatter、all-gather、GEMM-RS 相关的测试文件

融合 pass 的测试在 `tests/compile/passes/distributed/test_fusion_all_reduce.py`。PyTorch 的两个融合算子在 PyTorch 仓库的 `test/distributed/test_symmetric_memory.py` 里测，Transformer Engine 的在 `tests/pytorch/distributed/test_comm_gemm_overlap.py` 里测，至少要 2 张卡。

[^q0]: 因为最快的实现取决于这一次传多少数据。Llama 3 8B 上，1 个 token 是 8 KiB，8192 个是 64 MiB。小消息的时间花在发起和等待上，大消息的时间花在搬数据上，没有一种实现两头都快。token 数每一步都变，启动时不知道。线性层和 attention 不同，它们绑定的是重排过的权重和 KV cache，定了就换不了。详见[第二章](#二all-reduce-算什么)、[第五章](#五每次调用怎样选)。
[^q1]: 写在每次调用的路径上：`CudaCommunicator.all_reduce` 里一串 `if`，按固定顺序问每个候选「这个输入你接不接」，第一个答应的执行，NCCL 兜底。代价是：没用上的候选也占着显存（4 张 H100 时每张卡约 170 MiB，不含 NCCL 自己的）；同一个请求的结果末位可能随拼批变；每次多几个判断；要测的组合变多。详见[第五章](#五每次调用怎样选)。
[^q2]: 按 token 数分段编译，每段一份。4 张 H100、Llama 3 8B 时，1–256 个 token 的那一份里，all-reduce 和 RMSNorm 换成一个融合 kernel；另一份原样留着 all-reduce。分段点由 FlashInfer 的上限换算出来，2 张卡是 8192，等于只有一段，全部融合；8 张卡是 64。录 CUDA Graph 时也一样，一张图只对应一种 token 数，录的时候选定，重放时不再问。详见[第六章](#六编译与-cuda-graph-把选择提前)。
[^q3]: 挑到最快的实现，计算仍然要停下来等通信。拆成 reduce-scatter 和 all-gather 之后，一是中间的加残差、RMSNorm 每张卡只做自己那段 token；二是每一行只有一个去处，矩阵乘可以按收件人切块，算完一块发一块，通信和计算同时进行。传的数据没有变多。详见[第八章](#八把-all-reduce-拆成-reduce-scatter-与-all-gather)、[第九章](#九自己写算完一块就发一块)。
