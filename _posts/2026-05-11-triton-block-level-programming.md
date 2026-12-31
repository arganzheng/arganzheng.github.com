---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（10）：Triton——块级编程与编译器的边界"
subtitle: "Triton: Block-Level Programming and Where the Compiler Stops"
tags: [CUDA, Triton, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-11
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.14.0、Triton v3.8.0 发布于本文日期之后。

[《Tensor Core GEMM（上）》](/tensor-core-gemm-from-mma-to-bf16-gemm.html)手写的 BF16 GEMM 有 180 多行。真正在说「算什么」的只有几行，其余都在安排：哪个线程搬哪 16 字节，共享内存里怎样错开 bank，每个线程的寄存器放矩阵的哪几个数，第几段什么时候发出去。

Triton 是一种写在 Python 里的 kernel 语言。同一个 GEMM 用它写是 60 行，上面这些安排一行都没有，全由编译器去做。

这一篇先学会用它，再打开编译器，看它替我们做了什么，做得和手写的一不一样。核心问题是：

> **代码只剩三分之一，少掉的那些工作是谁做的，做得和手写一样好吗？[^q0]**

> **编译器替我们决定了大部分事，留给我们调的还有什么？[^q1]**

> **什么时候仍然值得手写？[^q2]**

## 一、总览

### 1. 本篇的主线

第二章讲编程模型：Triton 里没有线程，只写一块数据怎么算。第三章用它重写前几篇的三个 kernel。能跑之后要跑得快，第四章讲留给我们调的三样东西。第五章打开编译器，和手写版逐项对。第六章看它做不到什么。第七章看 PyTorch 和 vLLM 怎样用它。第八章自己动手查。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先会写、会调，再看编译器做了什么、做不到什么，最后看生产里怎样用
flowchart TB
    subgraph G1["写出来，跑得快（第二到四章）"]
        direction TB
        C2["<b>编程模型：只写一块数据怎么算（第二章）</b><br/>• program 就是 block，没有线程<br/>• 四个原语，边界靠 mask<br/>• layout：哪个线程拿哪几个数，编译器定"]
        C3["<b>三个 kernel（第三章）</b><br/>• 加法：访存自动合并<br/>• softmax：两行代替两段归约<br/>• matmul：60 行"]
        C4["<b>留给我们的三个旋钮（第四章）</b><br/>• tile 与 num_warps：寄存器放不放得下<br/>• num_stages：提前几段去搬<br/>• GROUP_SIZE：block 按什么顺序算<br/>• autotune 逐个试一遍"]
        C2 -->|"用它重写前几篇的 kernel"| C3
        C3 -->|"能跑了，怎样跑得快"| C4
    end
    subgraph G2["打开编译器（第五、六章）"]
        direction TB
        C5["<b>编译器做了什么（第五章）</b><br/>• 从 Python 到机器码的六层<br/>• 跟着一个数走完五种摆放<br/>• 读 PTX，和手写版对一遍"]
        C6["<b>编译器的边界（第六章）</b><br/>• 自动做、有开关、要用 Gluon、做不了<br/>• 差距从哪里来，看哪个数<br/>• 什么时候手写"]
        C5 -->|"它做得和手写一样好吗"| C6
    end
    subgraph G3["真实项目与动手（第七、八章）"]
        direction TB
        C7["<b>生产中的 kernel（第七章）</b><br/>• torch.compile 生成的<br/>• vLLM 的 fused_moe_kernel"]
        C8["<b>实践（第八章）</b><br/>• 对答案、计时<br/>• 把中间产物打印出来"]
        C7 -->|"自己动手查"| C8
    end
    C4 -->|"旋钮之外的事，谁做的"| C5
    C6 -->|"真实项目怎样取舍"| C7
    classDef use fill:#e8f5e9,stroke:#2e7d32
    classDef comp fill:#fff3e0,stroke:#b45309
    classDef run fill:#e3f2fd,stroke:#1565c0
    class C2,C3,C4 use
    class C5,C6 comp
    class C7,C8 run
```

**说明**：

- **编程模型**：写的是「这个 block 读哪一块、怎么算、写到哪里」，操作的对象是一整块数，不是一个数（[第二章](#二编程模型只写一块数据怎么算)）。
- **三个 kernel**：加法、按行 softmax、matmul，都是前几篇手写过的（[第三章](#三三个-kernel)）。
- **三个旋钮**：分块多大、提前几段搬、block 按什么顺序算。每个旋钮都能先算账再调（[第四章](#四留给我们的三个旋钮)）。
- **编译器做了什么**：拿真实的编译产物，看合并访存、错开 bank、边搬边算、`mma` 各在哪一步出现（[第五章](#五编译器做了什么)）。
- **编译器的边界**：哪些能自动、哪些有开关、哪些只能换工具（[第六章](#六编译器的边界)）。
- **生产中的 kernel**：`torch.compile` 生成的代码和 vLLM 的 MoE 矩阵乘（[第七章](#七生产中的-kernel)）。
- **实践**：和 PyTorch 对答案、计时、打印中间产物（[第八章](#八实践)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 编程模型 | 一个 program 就是一个 block<br/>四个原语<br/>layout<br/>编译时就定下来的参数 |
| 三 | 三个 kernel | BF16 加法<br/>长度不是 16 的倍数时会变慢<br/>按行 softmax<br/>matmul |
| 四 | 留给我们的三个旋钮 | tile 与 `num_warps`<br/>`num_stages`<br/>`GROUP_SIZE`<br/>autotune |
| 五 | 编译器做了什么 | 六层<br/>一个数的五种摆放<br/>读 PTX |
| 六 | 编译器的边界 | 能力表<br/>差距从哪里来<br/>什么时候手写 |
| 七 | 生产中的 kernel | Inductor<br/>`fused_moe_kernel`<br/>vLLM 怎样选旋钮 |
| 八 | 实践 | 对答案、计时、打印中间产物 |
| 九 | 本文小结 | 执行全貌、要点与速查表 |
| 十 | 自测 | 6 道题 |

Table: 本文的章节安排

### 2. 数字与版本

硬件按 A100：显存 2.0 TB/s，BF16 峰值 312 TFLOPS，108 个 SM。版本是 Triton v3.8.0、PyTorch v2.14.0、vLLM v0.35.0。

本文没有 GPU 实测数据，时间都是推算或估计，会写明。寄存器数、共享内存、指令条数来自真实的编译产物：在 [Compiler Explorer](https://godbolt.org/) 上用 Triton 3.7.0 编译（写作时它没有 3.8.0），涉及的编译器逻辑再对照 v3.8.0 源码核过。编译目标没有特别说明时是 A100（`sm_80`）。

## 二、编程模型：只写一块数据怎么算

### 1. 一个 program 就是一个 block

CUDA 有三层：grid、block、thread，我们写的是**一个线程**做什么。Triton 只留下前两层，名字换成 grid 和 **program**，写的是**一个 program** 做什么。

同一个加法，两种写法放在一起：

```cpp title="CUDA：一个线程算一个数"
__global__ void add_kernel(const float* x, const float* y, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = x[idx] + y[idx];
}
```

```python title="Triton：一个 program 算 BLOCK_SIZE 个数"
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # BLOCK_SIZE 个下标
    mask = offs < n                                      # BLOCK_SIZE 个真假值
    x = tl.load(x_ptr + offs, mask=mask)                 # BLOCK_SIZE 个数
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)
```

![SIMT 与块级张量：block 0 与 program 0](/img/in-post/triton-block-level-programming-simt-vs-block.svg)

CUDA 的 `idx` 是一个数，Triton 的 `offs` 是一排数。CUDA 用 `if` 挡住越界，Triton 用一排真假值 `mask`。

底下仍然是线程在跑。一个 program 有 `num_warps × 32` 个线程，默认 4 个 warp，128 个线程。只是这一排数怎样分给它们，源码里看不到，也不能指定。

> [!NOTE] SIMT 与 SPMD
> CUDA 的模型叫 SIMT（single instruction, multiple threads）：每个线程一份标量代码。Triton 的模型叫 SPMD（single program, multiple data）：每个 program 跑同一份代码，处理不同的一块数据，代码里的变量是一整块。

### 2. 四个原语：program_id、arange、load/store、mask

上面的例子已经用全了：

- **`tl.program_id(axis)`**：我是第几个 program，相当于 `blockIdx`。grid 可以是一到三维。
- **`tl.arange(start, end)`**：一排连续的整数。**长度必须是 2 的幂**，而且编译时就要知道。
- **`tl.load` / `tl.store`**：按一排地址读或写。地址是 `指针 + 一排下标`。
- **`mask`**：每个位置一个真假值。为假的位置不访问内存，读到的结果用 `other` 填。

用一个小例子看它们怎样配合。`n = 2500`，`BLOCK_SIZE = 1024`，要 3 个 program：

| program | `offs` | `mask = offs < 2500` | 实际读写 |
|---|---|---|---|
| 0 | [0, 1024) | 全真 | 1024 个 |
| 1 | [1024, 2048) | 全真 | 1024 个 |
| 2 | [2048, 3072) | 前 452 个真，后 572 个假 | 452 个 |

Table: n = 2500 时三个 program 的下标与 mask

为什么要 2 的幂？编译器要把一块数整齐地分给 warp 和线程，两边都是 2 的幂才能一层层平分。长度不是 2 的幂的数据，就取更大的 2 的幂，再用 mask 遮掉多出来的部分。

块与块之间的运算和 NumPy 一样写，分四类：

| 运算 | 例子 | 说明 |
|---|---|---|
| 逐元素 | `x + y`、`tl.where`、`.to(tl.float32)` | 支持广播，`x[:, None] + y[None, :]` 得到二维 |
| 归约 | `tl.sum(x, axis=0)`、`tl.max` | 沿一个维度 |
| 数学函数 | `tl.exp`、`tl.log`、`tl.sqrt` | 逐元素 |
| 矩阵乘 | `tl.dot(a, b, acc)` | `acc + a @ b`，用 Tensor Core 做 |

Table: 块级运算的四类

没有 `__shared__`，也没有 `__syncthreads()`。跨线程要交换数据时（归约、矩阵乘都要），编译器自己分配共享内存、自己插同步。

### 3. layout：哪个线程拿哪几个数

`tl.arange(0, 1024)` 交给 128 个线程，每个线程 8 个数。是连续的 8 个，还是每隔 128 个拿一个？

![tl.arange(0, 1024) 到 128 个线程的两种分法](/img/in-post/triton-block-level-programming-arange-split.svg)

这种「哪个线程拿哪几个数」的安排叫 **layout**。编译器给每一块数都定一个 layout，按用途来选：

- **要读写显存**：每个线程拿连续几个，一次搬 16 字节，相邻线程拿相邻的一段。这就是[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html#2-float4__nv_bfloat162-与-int4)里手写的向量化。
- **要做归约**：线程先加自己手里的，再在 warp 内用 shuffle 汇总，最后经共享内存跨 warp 汇总。这就是[《按行归约（上）》](/row-wise-reduction-shared-memory.html#6-v6两级-shuffle现在通用的写法)里的两级写法。
- **要做矩阵乘**：按 `mma` 要求的 fragment 来放（[《Tensor Core GEMM（上）》](/tensor-core-gemm-from-mma-to-bf16-gemm.html#三fragment每个线程拿哪几个数)）。

同一块数前后两步要的 layout 不同，编译器就在中间插一次转换。跨线程的转换要经过共享内存，有代价。[第五章](#2-跟着一个数走完五种摆放)会跟着一个数，把这些 layout 走一遍。

Triton 能把线程藏起来，靠的就是这一点：大多数 kernel 里，每一步合理的 layout 只有一两种，编译器看运算类型和地址规律就能选对。选不好的地方，是第六章的内容。

### 4. `tl.constexpr`：编译时就定下来的参数

标了 `tl.constexpr` 的参数，相当于 CUDA 的模板参数：

```cpp title="CUDA 里对应的写法"
template <int BLOCK_SIZE>
__global__ void add_kernel(...);      // 每个取值一份机器码
```

- **能当形状用**：`tl.arange`、`tl.zeros` 的大小必须是它，因为 layout 要在编译时定。
- **每组取值编译一次**：`BLOCK_SIZE` 取 1024 和 2048，是两份机器码。
- **`if` 在编译时就判断**：条件是 `constexpr` 时，不成立的分支整段删掉，运行时没有代价。一份源码可以靠十几个开关，生成几十种变体，[第七章](#2-vllm-的-fused_moe_kernel)的 kernel 就是这样。

编译发生在第一次调用时（JIT），结果存在磁盘的 `~/.triton/cache/`，下次直接用。

> [!WARNING] 普通整数也会触发重新编译
> Triton 会检查传进来的整数：等于 1，或者能被 16 整除，就多编译一份专门的版本。编译器知道 `n` 是 16 的倍数，才敢放心地成组读写。所以同一个 kernel，`n = 1024` 和 `n = 1000` 是两份机器码。第一次遇到新的组合，会多等一次编译。不想要，就把参数名写进 `@triton.jit(do_not_specialize=[...])`。

最后一句「才敢成组读写」影响比看上去大，下一章第一个 kernel 就会碰到。

## 三、三个 kernel

### 1. BF16 加法：编译器替我们合并访存

先算下界。`y = a + b`，BF16，每个元素读 4 字节、写 2 字节。$$2^{28}$$ 个元素一共 1.61 GB，按 2.0 TB/s 是 **0.81 毫秒**。计算几乎不花时间，瓶颈全在搬数据。

```python title="BF16 加法：kernel 与调用"
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


def triton_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and x.is_contiguous() and y.is_contiguous() and x.shape == y.shape
    out = torch.empty_like(x)
    n = out.numel()
    # !ref grid
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    # !ref launch
    add_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
```

**说明**：

- [grid](#grid) 写成函数，`meta` 里是这次调用的全部编译期参数。这样换 `BLOCK_SIZE` 时，program 的个数自动跟着变。
- [调用](#launch)时方括号里是 grid，圆括号里直接传 tensor，Triton 自己取出指针。

编译出来，每个线程两条 `ld.global.v4.b32`、一条 `st.global.v4.b32`，每条 16 字节。一个 warp 一次读连续的 512 字节，和手写版的向量化一模一样。BF16 没有专门的加法指令，编译器先转成 FP32 加完再转回来，也和手写版相同。

瓶颈在显存带宽，访存合并了就到顶。所以这类 kernel，Triton 和手写不该有可测量的差别。

> [!NOTE] 26 万个 program 要紧吗
> 手写版用 grid-stride loop，让少量 block 循环处理所有数据。上面的 Triton 版有 $$2^{28} / 1024 = 262144$$ 个 program，由硬件一个接一个地发。加法这样简单的 kernel 不受影响。要复用 program，可以在 kernel 里写循环，每个 program 每隔 `num_programs` 取一块。

### 2. 长度不是 16 的倍数，读会变慢

上面的结果有个前提：`n` 能被 16 整除。换成 `n = 2500` 再编译，`ld.global.v4.b32` 没有了，变成 16 条 `ld.global.b16`，每条只读 2 字节。机器码从 42 行涨到 98 行。

原因在 mask。一个线程拿 8 个连续的数，要用一条指令读，这 8 个的 mask 必须全真或者全假：

![mask 的边界落在 8 个数中间时，这一组就不能一次读](/img/in-post/triton-block-level-programming-mask-width.svg)

`n` 是 16 的倍数时，边界一定落在两组之间，编译器知道，就敢成组读。否则它只能假设任何一组都可能一半真一半假，于是**所有线程**都改成逐个读，哪怕真正不齐的只有最后一组。

这一条影响所有带 mask 的读写。下一节的 softmax，`N = 4001` 时读写也会拆成逐个。第 4 节的 matmul 更严重，$$K$$ 不是 16 的倍数时，A 的边搬边算会整个消失（[第五章](#3-读-ptx和手写版对一遍)有数字）。

所以写 Triton 要留意形状。**能让尺寸是 16 的倍数，就让它是**，多出来的补 0 再传进来。大模型的隐藏维度一般都满足，出问题的多半是临时拼出来的长度。

### 3. 按行 softmax：两行代替两段归约

8192 行，每行 4096 个 BF16。读写各 64 MiB，下界是 **67 微秒**，前提是每个数只从显存读一次。

[《按行归约（下）》](/row-wise-reduction-softmax-and-layernorm.html#二softmax-要扫几遍)讲过，softmax 要先求最大值，再求指数和，最后归一化，一共三遍。一行放得进寄存器，三遍就都在寄存器里做，显存只读一次。Triton 里就是把整行当成一块读进来：

```python title="按行 softmax：一个 program 算一行"
@triton.jit
def softmax_kernel(x_ptr, out_ptr, stride_xm, stride_om, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    # !ref neginf
    x = tl.load(x_ptr + row * stride_xm + cols, mask=mask, other=float("-inf"))
    x = x.to(tl.float32)
    # !ref max
    row_max = tl.max(x, axis=0)
    e = tl.exp(x - row_max)
    # !ref sum
    row_sum = tl.sum(e, axis=0)
    y = e / row_sum
    tl.store(out_ptr + row * stride_om + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2 and x.is_cuda
    M, N = x.shape
    out = torch.empty_like(x)
    BLOCK_N = triton.next_power_of_2(N)
    # !ref warps
    num_warps = 16 if BLOCK_N >= 4096 else 8 if BLOCK_N >= 2048 else 4
    softmax_kernel[(M,)](x, out, x.stride(0), out.stride(0), N,
                         BLOCK_N=BLOCK_N, num_warps=num_warps)
    return out
```

**说明**：

- [求最大值](#max)和[求和](#sum)各一行。手写版的这两步，是线程内累加、warp shuffle、共享内存三段代码。编译结果里也正是这三段：14 到 18 条 `shfl`，共享内存只用 `num_warps × 4` 字节，每个 warp 放一个数。
- [被遮掉的位置填负无穷](#neginf)，既不影响最大值，取指数后又是 0，也不影响和。填默认的 0 就错了：一行全是负数时，最大值会变成 0。
- [`num_warps`](#warps) 随行长增加。4096 个 FP32 分给 128 个线程，每人 32 个寄存器；分给 512 个线程，每人只要 8 个。编译结果分别是 44 个和 21 个寄存器。这组取值来自 Triton 官方的 [softmax 教程](https://github.com/triton-lang/triton/blob/v3.8.0/python/tutorials/02-fused-softmax.py)。

> [!NOTE] 官方教程里更长的写法
> 教程用的是持久 kernel（persistent kernel）：先查 SM 数和寄存器数，算出一张卡同时放得下几个 program，只启动这么多个，每个 program 用 `for` 循环处理很多行。好处是上一行还在算，下一行就能开始读。行数很少、每行很长时，这种写法更有优势。

### 4. matmul：60 行

现在写 $$4096 \times 4096 \times 4096$$ 的 BF16 矩阵乘。下界上一篇算过，计算要 **0.44 毫秒**，是算力限制。

程序的骨架和手写版一样：一个 program 算 $$C$$ 的一块，沿 $$K$$ 方向一段段地读 A、B，累加，最后写回。

```python title="matmul：Triton 版的 BF16 GEMM"
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    # 1. 我算 C 的哪一块：pid -> (pid_m, pid_n)
    # !ref group +8
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # 2. A、B 第一段的地址
    # !ref wrap +1
    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    # !ref ptrs +1
    a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

    # 3. 沿 K 一段段地算
    # !ref acc
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        # !ref load +1
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
        # !ref dot
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # 4. 转成 BF16，写回
    c = acc.to(tl.bfloat16)
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    # !ref cmask
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)
```

**说明**：

- [我算哪一块](#group)：这 9 行把一维的 program 编号换成二维的块坐标。为什么不直接整除取余，[第四章](#3-group_sizeblock-按什么顺序算)讲。
- [地址是二维的](#ptrs)：一列行下标和一行列下标广播相加，得到 128×32 个地址。
- [累加器](#acc)是 FP32，128×128。
- [`tl.dot`](#dot) 一行，就是手写版里 `ldmatrix` 加 `mma` 的那段循环。
- [K 方向的 mask](#load) 只在最后一段不满时起作用，多出来的位置填 0，对乘积没有贡献。
- [M、N 方向用取模](#wrap)，不用 mask。越界的行绕回矩阵开头，读到没用但合法的数。它们算出来的结果，写回时被 [`c_mask`](#cmask) 丢掉。这样循环里少算一组比较。

> [!NOTE] `tl.dot` 对输入的要求
> 两个操作数类型相同，可以是 FP16、BF16、FP8、INT8、FP32。FP32 默认用 Tensor Core 的 TF32，精度比 FP32 低；要精确结果，传 `input_precision="ieee"`，改用 CUDA Core 算。

调用的一侧还缺分块的大小。这几个数直接决定快慢，下一章专门讲怎样选：

```python title="matmul：调用"
def triton_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert a.ndim == 2 and b.ndim == 2 and a.shape[1] == b.shape[0]
    assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    M, K = a.shape
    K, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.bfloat16)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    matmul_kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, GROUP_SIZE_M=8,
        num_warps=4, num_stages=4,
    )
    return c
```

## 四、留给我们的三个旋钮

编译器选 layout、选指令、插同步。它不替我们选的，是分多大、提前多少、按什么顺序。这三样都在调用时传进去，不用改 kernel。

### 1. tile 与 num_warps：寄存器放不放得下

`num_warps` 是一个 program 用几个 warp，默认 4，就是 CUDA 的 `blockDim / 32`。累加器要分给这些线程：

$$
\text{每线程累加器} = \frac{\text{BLOCK\_M} \times \text{BLOCK\_N}}{32 \times \text{num\_warps}}
$$

128×128 配 4 个 warp，每个线程 128 个，再加上 A、B 的 fragment 和地址。编译结果是 228 个寄存器，离每线程 255 个的上限不远。tile 加到 128×256 还用 4 个 warp，累加器就要 256 个，放不下，只能溢出到显存里的 local memory，每次用都要搬。编译出来确实如此，机器码里多了 317 条来回搬的指令。换成 8 个 warp 又回到 128 个。

**规律**：tile 加倍，warp 也加倍。编译完看两个数：`kernel.n_regs` 是每线程寄存器数，`kernel.n_spills` 是溢出了多少个，后者应该是 0。

寄存器还决定一个 SM 能同时放几个 program，算法和[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html#3-一个-sm-能放多少-warp)里一样：一个 SM 有 65536 个寄存器，128 个线程各 228 个，按 8 取整是 232，用掉 29696 个，放得下 2 个。

经验取值：

| kernel | `num_warps` |
|---|---|
| elementwise | 4 |
| 4096 以上的长行归约 | 8 或 16 |
| 128×128 的 matmul tile | 4 |
| 128×256 的 matmul tile | 8 |

Table: `num_warps` 的常用取值

### 2. num_stages：提前几段去搬

[《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html#七v5边搬边算)手写过边搬边算：算第 t 段的时候，后面几段已经在路上。Triton 里不用写，传 `num_stages`，编译器会把循环改成这样。默认是 3。

要小心的是它的数法，**和手写版差一**：

![num_stages = 2、3、4 时，共享内存里每一块在做什么](/img/in-post/triton-block-level-programming-stages.svg)

- `num_stages = 3`，共享内存里只有 **2** 块，算的时候只有 **1** 段在路上。
- `num_stages = 2` 只有 1 块，算完才能搬下一段，等于没有边搬边算。
- 手写版的 `STAGES = 3` 是 3 块、2 段在路上，对应的是 `num_stages = 4`。

块数来自编译结果：128×128×32 的 tile，一段 A 加 B 是 16 KiB，`num_stages` 取 2、3、4 时，共享内存分别是 16、32、48 KiB。

差在发下一段的时机。手写版一进循环就发，这时当前这块马上要用，新的一段得有自己的地方。Triton 先算完，再把新的一段发进**刚空出来的这一块**，省下一块。代价是发得晚，少一段在路上。

够不够用，拿显存的延迟来比。一个 program 单独算一段要 512 个周期，显存空载时一个来回约 850 个周期（[《Tensor Core GEMM（上）》](/tensor-core-gemm-from-mma-to-bf16-gemm.html#4-看编译结果)）：

| `num_stages` | 提前几段 | 1 个 program 时提前多久 | 2 个 program 共用 Tensor Core 时 |
|---:|---:|---:|---:|
| 2 | 0 | 0 | 0 |
| 3 | 1 | 512 周期 | 1024 周期 |
| 4 | 2 | 1024 周期 | 2048 周期 |

Table: 提前量与 850 个周期的显存延迟（128×128×32 的 tile，推算）

所以 `num_stages = 3` 在 program 错不开时会等，4 比较稳。再往上，共享内存超过 48 KiB，一个 SM 能放的 program 可能变少。

> [!NOTE] 哪些循环会被改
> 调用时传的 `num_stages` 只管给 `tl.dot` 供数的读。没有循环的 kernel，比如加法和单遍 softmax，传多少都一样。别的循环想边读边算，写成 `for i in tl.range(..., num_stages=3)`，把开关放在那个循环上。

### 3. GROUP_SIZE：block 按什么顺序算

4096³ 分成 32×32 个 tile。最直接的编号是一行行排，`pid_m = pid // 32`，`pid_n = pid % 32`。这样有什么问题，先看一个 8×8 的小例子，同时在跑 16 个：

![行主序与分组，同时在跑的 16 个 program 要哪些数据](/img/in-post/triton-block-level-programming-l2-swizzle.svg)

一行行排，16 个 program 占满 2 行，要 A 的 2 条、B 的全部 8 条，一共 10 条。每 4 行一组、组里一列列排，同样 16 个 program 是 4×4 的方块，A、B 各 4 条，一共 8 条。

同一条数据被几个 program 共用，只有第一个去显存读，其余从 L2 拿。**同时在跑的 program 围成的形状越方，要的条数越少，去显存的次数就越少。** 一波 $$W$$ 个 program，每组 $$G$$ 行，要的条数大约是

$$
G + \frac{W}{G}
$$

$$G = \sqrt{W}$$ 时最小。4096³ 时每个 SM 放 2 个，$$W = 216$$，$$\sqrt{216} \approx 15$$。代入真实的编号公式，一波一波地数：

| 编号方式 | 第一波要 A + B | 五波合计从显存读 |
|---|---:|---:|
| 一行行排 | 7 + 32 = 39 MiB | 195 MiB |
| `GROUP_SIZE_M = 8` | 8 + 27 = 35 MiB | 192 MiB |
| `GROUP_SIZE_M = 16` | 16 + 14 = 30 MiB | 162 MiB |
| `GROUP_SIZE_M = 32` | 32 + 7 = 39 MiB | 195 MiB |

Table: 不同编号方式从显存读多少（A100，128×128 的 tile，假设一波 216 个步调一致、每波各读一次）

教程和很多代码里都写 8。在这个配置上它几乎没有帮助，16 才少读 17%。要是一个 SM 只放得下 1 个 program，$$W = 108$$，8 就很合适。**这个数跟着 tile 大小和同时在跑的个数变，不能照抄。**

公式本身：`group_id` 是第几组，`first_pid_m` 是这组从第几行开始，组里的序号先对组高取余得到行，再整除得到列。`group_size_m` 取较小值，是因为最后一组可能不满。

显存流量只是上限。每个 program 从 L2 读的字节一个没少，而且步调也不会完全一致。到底有没有用，看 L2 命中率（[《剖析一个 kernel》](/kernel-profiling-from-lower-bound-to-ncu.html#3-搬了多少一次搬多少memory-workload-analysis)）。

### 4. autotune：逐个试一遍

三个旋钮互相牵制，靠推算只能缩小范围，最后还是要试。`@triton.autotune` 做的就是把候选配置逐个编译、计时，留下最快的：

```python title="@triton.autotune：五个候选配置"
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64, "GROUP_SIZE_M": 8},
                      num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 16},
                      num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 16},
                      num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 16},
                      num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 16},
                      num_warps=4, num_stages=5),
    ],
    # !ref key
    key=["M", "N", "K"],
)
@triton.jit
def matmul_kernel(...):
    ...
```

加上它之后，`triton_matmul` 里就不用再传这几个数。每个候选是一本不同的账：

| BM×BN×BK / warp / stage | 共享内存 | 每线程寄存器 | 每 SM 放几个 | 每段每 warp 的 `mma` | tile 的强度 |
|---|---:|---:|---:|---:|---:|
| 128×256×64 / 8 / 3 | 96 KiB | 253 | 1 | 128 | 85 |
| 128×128×32 / 4 / 4 | 48 KiB | 228 | 2 | 64 | 64 |
| 64×128×32 / 4 / 4 | 36 KiB | 144 | 3 | 32 | 43 |
| 128×64×32 / 4 / 4 | 36 KiB | 152 | 3 | 32 | 43 |
| 64×64×32 / 4 / 5 | 32 KiB | 78 | 5 | 16 | 32 |

Table: 五个候选配置的资源账（前几列来自编译结果；每 SM 放几个按 65536 个寄存器、164 KiB 共享内存推算；强度是 tile 自己的算术强度，单位 FLOP/byte）

第一行 tile 最大，每读一个字节算得最多，但一个 SM 只放得下 1 个，全靠这 8 个 warp 自己不断档。最后一行 program 多，互相能补位，代价是同样的数据从 L2 多读一倍以上。矩阵大而规整时倾向前两行，$$M$$ 只有几十时 `BLOCK_M = 128` 大半在空转，要选第三、五行。

> [!NOTE] tile 自己的算术强度
> 不靠 L2 复用时，$$\text{BM} \cdot \text{BN} / (\text{BM} + \text{BN})$$，单位 FLOP/byte（BF16）。128×128 是 64。推导见[《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html#1-分块之后每个数用多少次)。

[`key`](#key) 说的是哪些参数变了要重新试。整个过程：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：带 autotune 的一次调用：新的 key 第一次出现时逐个编译计时，之后直接用选好的
flowchart TB
    invoke["<b>调用 kernel</b>"]
    key{"这组 M、N、K<br/>以前试过吗？"}
    prune["<b>先剪枝（可选）</b><br/>prune_configs_by 去掉明显不合适的"]
    loop["<b>逐个试</b><br/>• 编译，或从磁盘缓存取<br/>• 跑若干次，取中位数"]
    pick["<b>留下最快的</b><br/>记在进程内的字典里"]
    launch["<b>用选好的配置启动</b>"]
    invoke --> key
    key -- "没有" --> prune --> loop --> pick --> launch
    key -- "有" --> launch
    classDef slow fill:#fde2e2,stroke:#c0392b
    classDef fast fill:#dff5e1,stroke:#1e8449
    class prune,loop,pick slow
    class launch fast
```

红色的几步只在新形状第一次出现时走，但每次都要逐个编译、计时，配置越多等得越久。线上服务里「第一个请求特别慢」，这是常见的原因。常用的几个办法：

- **落盘**：默认只记在内存里，进程重启又要重试。设 `TRITON_CACHE_AUTOTUNING=1`，或者给装饰器传 `cache_results=True`，就存到磁盘。
- **剪枝**：`prune_configs_by` 收一个字典。`early_config_prune` 是一个函数，按参数去掉不合适的，比如 $$M$$ 小于 `BLOCK_M` 的；`perf_model` 估算每个配置多快，只试估得最好的 `top_k` 个。
- **离线搜好**：vLLM 把 MoE kernel 的最优配置按 GPU 型号和形状存成 JSON，运行时查表，不在线试（[第七章](#3-vllm-怎样选旋钮)）。
- **看它选了谁**：`TRITON_PRINT_AUTOTUNING=1`。

有些参数能直接算出来，不用试，就用 `@triton.heuristics`：

```python title="@triton.heuristics：从实参直接算出 BLOCK_N"
@triton.heuristics({"BLOCK_N": lambda args: triton.next_power_of_2(args["N"])})
@triton.jit
def softmax_kernel(x_ptr, out_ptr, stride_xm, stride_om, N, BLOCK_N: tl.constexpr): ...
```

两个装饰器可以叠着用，能算的先算，剩下的再试。

## 五、编译器做了什么

60 行代码里没提的事，都在编译时补上了。这一章拿第四章的 matmul（128×128×32、4 个 warp）的编译产物来看。

### 1. 从 Python 到机器码的六层

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Triton 的六层：每一层多知道一件事，主要的优化在 TTGIR
flowchart TB
    py["<b>Python 源码</b><br/>@triton.jit 的函数"]
    ttir["<b>TTIR</b><br/>• 一块块的数怎么算<br/>• 还不知道有线程"]
    ttgir["<b>TTGIR</b><br/>• 每块数多了一个 layout<br/>• 边搬边算、错开 bank、同步都在这一层"]
    llir["<b>LLVM IR</b><br/>一个线程的标量代码"]
    ptx["<b>PTX</b><br/>mma.sync、cp.async、ldmatrix"]
    cubin["<b>cubin</b><br/>机器码，存进 ~/.triton/cache"]
    py -- "代入 constexpr<br/>删掉不成立的分支" --> ttir
    ttir -- "按 num_warps 给每块数选 layout" --> ttgir
    ttgir -- "把 layout 展开成线程各自的下标" --> llir
    llir --> ptx
    ptx -- "ptxas：分配寄存器、排指令<br/>和 CUDA 用的是同一个" --> cubin
    classDef ir fill:#dde9f7,stroke:#2e6da4
    classDef hot fill:#fdf1d6,stroke:#b9770e
    class py,ttir,llir,ptx,cubin ir
    class ttgir hot
```

TTIR 和 TTGIR 是 Triton 自己的两种中间表示。前几篇手写的东西，几乎都落在 TTGIR 这一层。影响写代码的是四步：

| 编译器做的 | pass 的名字 | 改了什么 | 相当于手写版的 |
|---|---|---|---|
| 合并访存 | `tritongpu-coalesce` | 读写显存的那块数，改成每线程拿连续几个 | `uint4` 向量化 |
| 换成 Tensor Core | `tritongpu-accelerate-matmul` | `tl.dot` 的操作数和结果，改成 `mma` 要的摆放 | fragment、`ldmatrix` |
| 边搬边算 | `tritongpu-pipeline` | 循环里的读提前几段，加上轮流用的共享内存和 `cp.async` | 三段轮转 |
| 去掉多余的转换 | `tritongpu-remove-layout-conversions` | 两步要的 layout 能凑成一样，就不经过共享内存 | 手工安排下标 |

Table: TTGIR 上影响性能的四步

这四步都靠认出固定的写法。连续地读、标准的 GEMM 循环，认得出，结果就好。认不出时它不报错，只是退回保守的写法。前面 `n = 2500` 的例子就是这样。

> [!NOTE] 其他几步
> - TTIR 上有通用的优化：合并重复的计算、把循环里不变的挪到外面、删掉没用的。
> - TTGIR 上还有：给共享内存选 swizzle 参数，把转置折进 `ldmatrix.trans`，调整指令先后，最后插入同步。
> - 到 LLVM IR 时，`tl.sum` 展开成线程内循环、`shfl`、共享内存三段；mask 变成谓词。

### 2. 跟着一个数走完五种摆放

TTGIR 里每块数都写着自己的 layout。文件开头先把它们列出来：

```text title="matmul 的 TTGIR 开头：五个 layout"
#blocked  = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma      = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared   = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#shared1  = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
```

先看 `#blocked1`，它管的是搬 A 的一段，128 行 32 列：

![sizePerThread=[1,8], threadsPerWarp=[8,4] 在 [128,32] tile 上的铺法](/img/in-post/triton-block-level-programming-blocked-2d.svg)

- **`sizePerThread = [1, 8]`**：每个线程一次拿一行里连续 8 个，正好 16 字节。
- **`threadsPerWarp = [8, 4]`**：一个 warp 排成 8 行、每行 4 个线程，盖住 8 行 32 列。
- **`warpsPerCTA = [4, 1]`**：4 个 warp 上下排，盖住 32 行。一共 128 行，要走 4 轮，所以每个线程每段搬 4 次。
- **`order = [1, 0]`**：先沿列编号，再沿行。

看 `sizePerThread` 能知道编译器**打算**一次读多宽。真的用上没有，还要去 PTX 里看读指令：第三章 `n = 2500` 的例子，这里同样写着 8，读却拆成了一个个。

现在取 A 的第 5 行第 9 列，看它从显存到写回，先后在谁手里：

![A 的第 5 行第 9 列依次经过的五种摆放](/img/in-post/triton-block-level-programming-one-number.svg)

1. **搬**：第 5 行归 warp 0，第 8–15 列是这一行的第 2 个线程，lane $$5 \times 4 + 1 = 21$$。它用一条 `cp.async` 搬走这 8 个。
2. **存**：共享内存按 swizzle 摆。第 5 行的块号要异或 $$\lfloor 5/2 \rfloor = 2$$，第 1 块存到第 3 块的位置。`vec = 8, perPhase = 2, maxPhase = 4` 说的就是这个公式，和[手写版](/tensor-core-gemm-from-mma-to-bf16-gemm.html#4-swizzle8-行要落在不同的-bank-上)的一样。
3. **算**：`mma` 规定第 5 行在 lane 20–23 手里，第 8、9 列归 lane 20。warp 0 和 warp 1 都要用 A 的这几行，各装一份。
4. **累加**：它参与算出 $$C$$ 的整个第 5 行。其中第 9 列由 warp 1 的 lane 20 从头累加到尾。4 个 warp 是 2×2 交错排的，每个管 64×64 个输出，但不是连着的一整块。
5. **写回**：写显存又要连续 8 个一组，得换人。先转成 BF16，经共享内存交给 warp 2 的 lane 17，一次写 16 字节。

一个数换了三次手，每次换手对应一段手写版里要自己算下标的代码。

最后这次换手在 TTGIR 里叫 `convert_layout`，整个 matmul 只有这一处。编译器先转类型再换手，经过共享内存的就只有 32 KiB，而不是 FP32 的 64 KiB。

把一轮循环的数据流画出来：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：一轮循环里 A、B 的一段怎样走到累加器，再写回 C；右边是手写版对应的代码
flowchart TB
    gA["<b>显存：A、B 的一段</b><br/>BF16，各 8 KiB"]
    shr["<b>共享内存：#shared</b><br/>num_stages − 1 段轮流用，按 swizzle 摆"]
    dop["<b>寄存器：#dot_op</b><br/>A、B 的 fragment"]
    mma["<b>寄存器：#mma</b><br/>FP32 累加器，每线程 128 个"]
    blk2["<b>寄存器：#blocked</b><br/>每线程连续 8 个 BF16"]
    gC["<b>显存：C 的一块</b>"]
    gA -- "cp.async，每线程每段 8 条<br/>谁搬哪 16 字节由 #blocked 定" --> shr
    shr -- "ldmatrix，每 warp 每段 16 条" --> dop
    dop -- "mma，每 warp 每段 64 条" --> mma
    mma -- "循环结束后：转 BF16<br/>经共享内存换手" --> blk2
    blk2 -- "st.global.v4，带 mask" --> gC
    n1["load_tile 与三段轮转"]
    n2["两张报地址的表"]
    n3["4 × 4 个 mma_16816"]
    n4["手写版没有这一步<br/>每次直接写 4 字节"]
    shr -.- n1
    dop -.- n2
    mma -.- n3
    blk2 -.- n4
    classDef gmem fill:#f4f4f4,stroke:#666
    classDef smem fill:#fdf1d6,stroke:#b9770e
    classDef reg fill:#dde9f7,stroke:#2e6da4
    classDef note fill:#ffffff,stroke:#999,stroke-dasharray: 4 3
    class gA,gC gmem
    class shr smem
    class dop,mma,blk2 reg
    class n1,n2,n3,n4 note
```

### 3. 读 PTX，和手写版对一遍

PTX 是文本，搜几个关键词就能知道前面的旋钮生效没有：

| 搜什么 | 看到了说明 | 没看到或不对说明 |
|---|---|---|
| `mma.sync` | 用上了 Tensor Core | 类型或形状不满足 `tl.dot` 的要求 |
| `cp.async.cg` | 边搬边算生效 | `num_stages = 1`，或者读太窄 |
| `cp.async.wait_group N` | A、B 各算一组，所以 N = 2 × 在路上的段数 | N 是 0：`num_stages` 只有 2 |
| `ldmatrix` | 按 fragment 装，带 `.trans` 是顺便转置 | 退回普通读 |
| `ld.global.v4.b32` | 一次读 16 字节 | 出现 `ld.global.b16`：没合并 |
| `.maxntid` | 线程数，等于 `num_warps × 32` | |

Table: PTX 里值得搜的几个词

`mma` 的条数也能验算：$$(\text{BM}/16)(\text{BN}/8)(\text{BK}/16) / \text{num\_warps}$$，128×128×32 配 4 个 warp 是 64。

和手写版逐项对：

| | 手写版 | Triton，`num_stages = 4` |
|---|---:|---:|
| 线程数 | 256 | 128 |
| 每个 warp 管的输出 | 64×32 | 64×64 |
| 每线程寄存器 | 123 | 228 |
| 共享内存 | 48 KiB | 48 KiB |
| 每段每 warp 的 `ldmatrix` | 12 | 16 |
| 每段每 warp 的 `mma` | 32 | 64 |
| 每条 `ldmatrix` 供几条 `mma` | 2.7 | 4 |
| 算的时候几段在路上 | 2 | 2 |
| 写回 | 每次 4 字节 | 每次 16 字节 |

Table: 手写版与 Triton 版的编译结果（同样是 128×128×32 的 tile，`sm_80`）

《Tensor Core GEMM（上）》最后列了四处改进：warp tile 加大到 64×64、流水再深一点、写回凑成整条、调整 block 顺序。前三处 Triton 已经做了，第四处就是 `GROUP_SIZE_M`。**按编译结果看，它比我们的手写版更接近 cuBLAS 的做法。**

形状的影响也能在这里看到。同一个 kernel，只改输入尺寸（`num_stages = 3`）：

| 形状 | 每线程每段的 `cp.async` | 每线程每段逐个读显存 | 结果 |
|---|---:|---:|---|
| 都是 4096 | 8 | 0 | A、B 都边搬边算 |
| $$K = 4104$$ | 4 | 32 条，每条 2 字节 | A 退回同步读 |
| $$N = 4100$$ | 4 | 32 条，每条 2 字节 | B 退回同步读 |
| $$M = 4100$$ | 8 | 0 | 不受影响 |

Table: 尺寸不是 16 的倍数时，边搬边算会怎样

K 方向的 mask 在 A 的一行里变化，编译器不敢成组读，每次只能读 2 字节。而编译器只把每次至少 4 字节的读改成 `cp.async`，A 就整个掉出了流水。答案仍然对，只是慢，而且没有任何提示。

B 的每一行沿 N 方向连续，$$N$$ 不是 16 的倍数时，取模的位置会切断它。$$M$$ 只影响读哪些行，行内仍然连续。

> [!NOTE] 换成 H100 编译
> 同一份源码，`tl.dot` 自动换成 `wgmma`，64 条 `mma` 变成 4 条。但用指针写的 `tl.load` 仍然编译成 `cp.async`，不会自动换成 TMA。要用 TMA，得把读改成 `tl.make_tensor_descriptor(...)` 加 `desc.load(...)`。

## 六、编译器的边界

### 1. 能不能做：一张表

编译器自动做、要我们打开开关、要换工具，是三件不同的事：

| 想做的事 | Triton v3.8.0 | 怎么用 |
|---|---|---|
| 合并访存、错开 bank、`ldmatrix` | 自动 | 形状尽量是 16 的倍数 |
| 边搬边算 | 自动 | `num_stages` |
| H100 上用 `wgmma` | 自动 | `tl.dot` |
| 写回用 `stmatrix` | 认得出才用 | 本文编译的几个 kernel 都没用上 |
| H100 上用 TMA | 开关 | `tl.make_tensor_descriptor` |
| 有的 warp 只搬，有的只算 | 开关 | `tl.range(..., warp_specialize=True)` |
| 几个 block 组成 cluster | 开关 | `num_ctas`，H100 起 |
| 插一段自己的 PTX | 只限逐元素 | `tl.inline_asm_elementwise` |
| 跨 program 通信 | 只有原子操作 | `tl.atomic_add` 等 |
| 自己指定 layout、共享内存、mbarrier | 换 Gluon | `triton.experimental.gluon` |
| TMA 广播给整个 cluster | 换 Gluon | `tma.async_load(..., multicast=True)` |
| 不是 2 的幂的分块 | 做不了 | 补齐再遮掉 |

Table: 几类常见优化在 Triton 里怎么做

**warp 分工**值得多看一眼。[《Tensor Core GEMM（下）》](/tensor-core-gemm-hopper-and-cutlass.html#五分工有的线程只搬有的只算)里讲过，H100 上让一组 warp 只管搬，另外两组只管算。把 matmul 的读改成 TMA，再打开 `warp_specialize`，按 `sm_90` 编译，结果正是这样：4 个 warp 变成 12 个，一组发 TMA，两组各算 $$C$$ 的一半，中间用 mbarrier 通知。我们只改了一个参数。

它的限制也在这里：文档只说支持简单的 matmul 循环，而且读必须是 TMA。用指针的 `tl.load` 打开它，编译直接报错。分成几组、谁等谁，也由编译器定。

> [!NOTE] Gluon 是什么
> 跟着 Triton 一起发布的另一套写法，用同一个编译器后端。它把编译器藏起来的东西交还给我们：layout 自己写，共享内存自己分配，搬和等自己发。还在 `experimental` 目录下，接口会变。它处在 Triton 和手写 CUDA 之间，仍然不用自己算每个线程的下标。

**补到 2 的幂要付多少**，算一下就知道。96 补到 128，多算 33%。4608 补到 8192，多算 78%。`head_dim = 96` 的模型用 Triton 写 attention，这 33% 就躲不掉。

### 2. 差距从哪里来，看哪个数

「Triton 比手写慢百分之几」没有统一的答案，要看 kernel 和形状。能确定的是差距只会出现在几个地方，每一处都有数可查：

| 可能慢在哪里 | 什么时候明显 | 看什么 |
|---|---|---|
| 读没合并，或掉出了流水 | 形状不是 16 的倍数 | PTX 里的 `ld.global.b16` 和 `cp.async` 条数 |
| 换手要经过共享内存 | $$K$$ 很短，或循环里也要换 | TTGIR 里的 `convert_layout` 条数，在不在循环里 |
| 流水不够深 | 显存延迟高、program 少 | `cp.async.wait_group` 后的数字 |
| 寄存器溢出 | tile 太大 | `n_spills` |
| tile 用不满 | $$M$$ 很小 | $$M$$ 除以 `BLOCK_M` |
| 候选里没有合适的 | 少见的形状 | `TRITON_PRINT_AUTOTUNING=1`，看是不是总选到边上那个 |

Table: Triton kernel 的差距从哪里来，看哪个数确认

以换手为例。4096³ 的 matmul 沿 $$K$$ 有 128 段，每段往共享内存写 16 KiB，一共 2 MiB。写回时的换手只有 32 KiB，占 1.6%，可以不管。$$K = 128$$ 时只有 4 段，64 KiB，换手就占了一半。attention 更特别，算完 $$QK^T$$ 要接着拿结果当下一个乘法的输入，换不换手发生在循环里面，每段一次。[下一篇](/attention-kernels-flashattention-and-pagedattention.html)会看到。

再看小 $$M$$。decode 时一批只有十几个 token，$$M = 16$$，用 `BLOCK_M = 64` 的 tile，四分之三的计算是白做的。换成 `BLOCK_M = 16`，累加器只剩 2048 个数，每个 warp 每段只有 8 条 `mma`，流水又容易断。这种形状本来就是显存限制，靠的是把读安排紧。

最后一处不好查：指令怎样排。Triton 和 CUDA 用的是同一个 `ptxas`，但手写的代码可以把 `ldmatrix` 和 `mma` 交错开，给它一个更好的起点。Triton 从 layout 展开的代码，先装完整段再算，还会多出一些算地址和算 mask 的指令。

### 3. 什么时候值得手写

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：该用 Triton 还是手写：先看瓶颈，再看值不值，最后看缺什么
flowchart TB
    q1{"<b>瓶颈在显存带宽吗？</b><br/>elementwise、norm、softmax"}
    q2{"<b>它占的时间多吗？</b><br/>形状固定、长期大规模跑"}
    q3{"<b>查过上一节的表吗？</b><br/>差距能不能靠旋钮补上"}
    q4{"<b>缺的是 layout 和同步的控制吗？</b>"}
    T["<b>用 Triton</b><br/>• torch.compile 的融合 kernel<br/>• 大多数研究用的 kernel"]
    G["<b>用 Gluon</b><br/>layout、mbarrier 自己定"]
    H["<b>手写 CUDA / CUTLASS</b><br/>• FlashAttention<br/>• DeepGEMM"]
    q1 -- "是：访存合并就到顶" --> T
    q1 -- "否：GEMM、attention" --> q2
    q2 -- "不多" --> T
    q2 -- "很多" --> q3
    q3 -- "能补上" --> T
    q3 -- "补不上" --> q4
    q4 -- "是" --> G
    q4 -- "还要更细，或要维护一整套形状" --> H
    classDef h fill:#fde2e2,stroke:#c0392b
    classDef g fill:#fff3e0,stroke:#b45309
    classDef t fill:#dff5e1,stroke:#1e8449
    class H h
    class G g
    class T t
```

- **先看瓶颈**。瓶颈在显存带宽，访存合并了就到顶，手写也快不了多少。
- **再算值不值**。一个 kernel 占总时间的 30%，把它写快 10%，整体快 3%。只在一张卡上跑实验，不值几周的工夫；几千张卡跑几个月，就值。
- **最后看缺什么**。缺 layout 和同步的控制，先试 Gluon。要两组 warp 交错着算 softmax 和矩阵乘，要 FP8 在累加器上按块缩放，要一整套覆盖各种形状的 kernel，才轮到 CUTLASS。

还有两种情况更该用 Triton。**融合**：矩阵乘后面接的激活、缩放可以直接写在同一个 kernel 里，省掉一次写回再读，调库做不到。**多平台**：同一份源码能编译到 AMD 的 GPU。

## 七、生产中的 kernel

### 1. torch.compile 生成的

PyTorch 的 Inductor 是用 Triton 最多的地方。`torch.compile` 把模型里能融合的 elementwise、归约拼成一个个 kernel，生成的就是 Triton 源码。想看它写了什么：

```bash title="打印 Inductor 生成的代码"
TORCH_LOGS="output_code" python model.py     # 打印出来
TORCH_COMPILE_DEBUG=1 python model.py        # 存到 ./torch_compile_debug/ 下
```

`y = (x + b) * 2.0`，BF16，两步融合成一个 kernel，生成的代码大致是这样（装饰器里的元数据略去）：

```python title="Inductor 为 (x + b) * 2.0 生成的 kernel（示意）"
@triton_heuristics.pointwise(size_hints={'x': 1048576}, ...)
@triton.jit
def triton_poi_fused_add_mul_0(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1048576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.float32)
    tmp1 = tl.load(in_ptr1 + (x0), xmask).to(tl.float32)
    tmp2 = tmp0 + tmp1
    tmp3 = 2.0
    tmp4 = tmp2 * tmp3
    tl.store(out_ptr0 + (x0), tmp4, xmask)
```

和第三章的 `add_kernel` 是同一个结构，只是名字规整了：`XBLOCK` 是分块大小，`xmask` 是 mask，每个 `tmp` 是融进来的一步。元素个数直接写成常数，编译器就知道它是不是 16 的倍数。

`@triton_heuristics.pointwise` 是 Inductor 自己的装饰器。平时按元素个数挑一个配置就走，只有 `torch.compile(mode="max-autotune")` 才会真的逐个试。函数名里的 `_poi_` 是逐元素，`_red_` 是归约。

**矩阵乘默认不用 Triton。** 生成的代码里 `torch.mm` 是 `extern_kernels.mm(...)`，还是去调 cuBLAS。打开 `max-autotune` 后，Inductor 才拿自己的 Triton 模板和 cuBLAS 一起计时，留下快的（`torch/_inductor/config.py` 里 `max_autotune_gemm_backends` 默认是 `ATEN,TRITON,CPP`，`ATEN` 就是 cuBLAS 那条路）。后面跟着激活或缩放时，Triton 版能把它们融进来，这时更可能赢。

PyTorch 的做法也是这一篇的结论：不预设谁快，把两个都放进去，量了再选。

### 2. vLLM 的 fused_moe_kernel

MoE 层里每个 token 只走 `top_k` 个专家，每个专家有自己的权重矩阵。逐个专家算，要启动很多次很小的 GEMM。vLLM 用一个 kernel 全算完，办法是先把 token 按专家排好队：

- **`sorted_token_ids`**：把所有（token，专家）对按专家排序，每个专家的那一段补齐到 `BLOCK_SIZE_M` 的整数倍。
- **`expert_ids`**：第 $$i$$ 个 tile 属于哪个专家。

![sorted_token_ids 与 expert_ids 的构造示例](/img/in-post/triton-block-level-programming-moe-align.svg)

跟着第 2 个 tile（`pid_m = 2`）看。图里 `BLOCK_SIZE_M = 4`，`top_k = 2`，P 是补齐的位置：

| 量 | 怎么算 | 值 | 用来做什么 |
|---|---|---|---|
| 专家 | `expert_ids[2]` | 2 | 选 $$W_2$$ 当 B |
| 这 4 行 | `sorted_token_ids[8..12)` | 1、6、P、P | 4 个（token，专家）对的编号 |
| A 读哪几行 | 编号 `// top_k` | 0、3、P、P | 读 token 0 和 3 的输入 |
| C 写哪几行 | 编号本身 | 1、6、P、P | 写到各自的位置，P 不写 |

Table: 第 2 个 tile 用哪个专家、读哪几行、写哪几行

有了这两个数组，剩下的就是普通的 matmul。源码前半段和第三章几乎逐行相同：

```python title="vllm/model_executor/layers/fused_moe/fused_moe.py：找到自己的专家和 token"
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
...
    offs = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    if not naive_block_assignment:
        offs_token_id = pid_m * BLOCK_SIZE_M + offs
        # !ref moe-tok
        offs_token = tl.load(sorted_token_ids_ptr + offs_token_id)
...
    offs_token = offs_token.to(tl.int64)

    # !ref moe-mask
    token_mask = offs_token < num_valid_tokens

    # !ref moe-expert
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
...
        return
...
        if not USE_TMA_A:
            # !ref moe-gather +2
            a_ptrs = a_ptr + (
                offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
            )
        b_ptrs = (
            b_ptr
            + off_experts * stride_be
            + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
        )
```

和普通 matmul 只差三处：

- **A 的行是查表来的**：先[读出编号](#moe-tok)，再除以 `top_k` [得到行号](#moe-gather)。行与行不再连续，但一行里面仍然连续。
- **B 由专家决定**：[查到专家编号](#moe-expert)，指针加上一段偏移。编号是 -1，说明这个专家在别的卡上，直接写 0 返回。
- **补齐的行要遮掉**：[`token_mask`](#moe-mask) 按行为真或假。

循环和写回（量化分支略去）：

```python title="vllm/model_executor/layers/fused_moe/fused_moe.py：循环与写回"
            a = tl.load(
                a_ptrs,
                mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
                other=0.0,
            )
            if not USE_TMA_B:
                b = tl.load(
                    b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0
                )
...
            accumulator += tl.dot(a, b)
...
    if MUL_ROUTED_WEIGHT:
        # !ref moe-weight +5
        moe_weight = tl.load(
            topk_weights_ptr + offs_token,
            mask=token_mask,
            other=0,
        )
        accumulator *= moe_weight[:, None]
...
    accumulator = accumulator.to(compute_type)
...
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_rows = offs_token_id if C_IS_SORTED else offs_token
    c_ptrs = c_ptr + stride_cm * c_rows[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (c_rows[:, None] < EM if C_IS_SORTED else token_mask[:, None]) & (
        offs_cn[None, :] < N
    )
```

[路由权重](#moe-weight)直接乘在 FP32 的累加器上，再转成 BF16，省掉一个单独的 kernel。这就是融合。

行号是查表来的，还多了一个 mask，编译器还能边搬边算吗？把第三章的 matmul 改成查表读 A，再加上同样的 mask，编译出来 `cp.async` 一条没少。因为 `token_mask` 整行同真同假，一行里连续的 8 个仍然可以一起读。

普通 GEMM 库的接口里，A 是一整个矩阵，做不了这种查表。手写的话，每种量化格式都要一份。Triton 用 `use_fp8_w8a8`、`HAS_BIAS`、`MUL_ROUTED_WEIGHT` 这样的 `constexpr` 开关，把 BF16、FP8、INT8 几种格式收在一个三百多行的函数里，用不到的分支编译时就删了。

> [!NOTE] 源码里还有几个开关
> - `SWAP_AB`：只在 H100 上、`BLOCK_SIZE_M` 小于 64 时打开。一条 `wgmma` 至少算 64 行，$$M$$ 很小时浪费大，就把 A、B 转置后交换，让长的那边当 $$M$$。
> - `USE_TMA_A`、`USE_TMA_B`：用 TMA 读 A 或 B，只在 FP8 按块量化时打开。
> - `USE_TD`：Blackwell 上用一条硬件指令完成 A 的查表读。

### 3. vLLM 怎样选旋钮

vLLM 不在线试。`fused_moe/configs/` 下有一批 JSON，文件名是专家数、输出宽度、GPU 型号、量化格式，内容是每个 batch 大小对应的旋钮。找不到对应的文件，就按规则给一组默认值（`get_default_config`，BF16 的部分整理如下）：

| 输入的 token 数 $$M$$ | `BLOCK_SIZE_M` | `BLOCK_SIZE_N` | `BLOCK_SIZE_K` | `num_warps` | `num_stages` |
|---|---:|---:|---:|---:|---:|
| ≤ 32 | 16 | 64 | 128 | 4 | 4 |
| 33–64 | 32 | 64 | 128 | 4 | 3 |
| 65–96 | 32 | 128 | 64 | 4 | 3 |
| 97–128 | 64 | 128 | 64 | 4 | 3 |
| 129–512 | 64 | 128 | 64 | 8 | 3 |
| > 512 | 128 | 128 | 64 | 8 | 3 |

Table: vLLM v0.35.0 里 BF16 MoE kernel 的默认旋钮（CUDA）

能看到第四章的几条规律：

- **小 batch 是显存限制**：tile 矮，$$K$$ 方向一段搬长一点，`num_stages` 加深一级，把等显存的时间盖住。
- **大 batch 是算力限制**：tile 大，warp 多。
- **`GROUP_SIZE_M`** 看平均每个专家分到多少 token。超过 128 个取 16，否则取 1。每个专家只有一两个 tile 时，相邻的行用的不是同一个权重，排成方块也没有东西可共用。

这个 kernel 也不总是第一选择。BF16 的 MoE 在 CUDA 上，vLLM 先试 FlashInfer 提供的两个后端，条件不满足才用 Triton（`fused_moe/oracle/unquantized.py` 里的优先级列表）。Triton 版的好处是什么形状、什么卡都能跑。

## 八、实践

### 1. 对答案

```python title="三个 kernel 与 PyTorch 对照"
torch.manual_seed(0)
dev = "cuda"

# 加法：一个是 16 的倍数，一个不是，两条编译路径都测到
for n in (2 ** 20, 2 ** 20 + 4):
    x = torch.randn(n, device=dev, dtype=torch.bfloat16)
    y = torch.randn(n, device=dev, dtype=torch.bfloat16)
    assert torch.equal(triton_add(x, y), x + y)

# softmax：4000 不是 2 的幂，走 mask；整体减 100，检查 mask 填的是不是负无穷
xs = torch.randn(8192, 4000, device=dev, dtype=torch.bfloat16) - 100
ref = torch.softmax(xs.float(), dim=-1).to(torch.bfloat16)
torch.testing.assert_close(triton_softmax(xs), ref)

# matmul：三个维度都不是 tile 的整数倍
M, K, N = 4096 + 8, 4096 + 24, 4096 + 16
a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
b = torch.randn(K, N, device=dev, dtype=torch.bfloat16)
torch.testing.assert_close(triton_matmul(a, b), a @ b, rtol=1.6e-2, atol=1e-2)
print("ok")
```

加法要求逐位相等，两边都是转成 FP32 加完再舍入。matmul 的累加先后和 cuBLAS 不同，最后一位可能差一格，容差的来历在[《Tensor Core GEMM（上）》](/tensor-core-gemm-from-mma-to-bf16-gemm.html#5-测试)算过。

尺寸故意取得不整齐，才测得到 mask 和取模。但**计时不要用这组尺寸**，第五章的表说明，$$K$$、$$N$$ 不是 16 的倍数时测的是另一个 kernel。

### 2. 计时

```python title="Triton 与 PyTorch 计时对照"
from triton.testing import do_bench

def report(name, lower_ms, fns):
    cells = [f"{k} {do_bench(f, return_mode='median'):.3f} ms" for k, f in fns.items()]
    print(f"{name:22s} 下界 {lower_ms:.3f} ms | " + " | ".join(cells))

n = 2 ** 28
x = torch.randn(n, device=dev, dtype=torch.bfloat16)
y = torch.randn(n, device=dev, dtype=torch.bfloat16)
report("add 2^28", 6 * n / 2.0e12 * 1e3,
       {"triton": lambda: triton_add(x, y), "torch": lambda: x + y})

xs = torch.randn(8192, 4096, device=dev, dtype=torch.bfloat16)
report("softmax 8192x4096", 4 * xs.numel() / 2.0e12 * 1e3,
       {"triton": lambda: triton_softmax(xs), "torch": lambda: torch.softmax(xs, dim=-1)})

a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
b = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
report("matmul 4096^3", 2 * 4096 ** 3 / 312e12 * 1e3,
       {"triton": lambda: triton_matmul(a, b), "cublas": lambda: a @ b})
```

`do_bench` 和第二篇写的 [`bench`](/cuda-programming-model-and-first-kernel.html#3-bench后面每一篇都用的计时函数) 做的事一样：先热身，每次计时前写一大块内存把 L2 冲掉，用 event 计时。不同的是它默认返回平均值，要中位数得传 `return_mode="median"`。前几篇手写的 kernel 用 `load_inline` 编译后，也可以放进来一起比。

应看到的量级：

| kernel | 下界 | 手写版 | Triton | PyTorch |
|---|---:|---:|---:|---:|
| add，$$2^{28}$$ | 0.81 ms | 0.88–0.95 ms | 0.88–0.95 ms | 0.88–0.95 ms |
| softmax，8192×4096 | 0.067 ms | 0.075–0.085 ms | 0.075–0.085 ms | 0.075–0.085 ms |
| matmul，4096³ | 0.44 ms | 0.55–0.73 ms | 0.49–0.65 ms | 0.46–0.52 ms |

Table: 三个 kernel 在 A100 上的量级（下界是算的，其余三列是估计，不是实测）

前两行应该看不出差别。第三行 Triton 的估计介于手写版和 cuBLAS 之间，依据是上一章的编译结果对比，不是测出来的。自己跑出来不一样，以跑的为准，再用第六章的表去找原因。

> [!NOTE] Java 经验参照：JMH 的预热与 kernel 计时的预热
> HotSpot 先解释执行字节码，方法跑热以后才由 JIT 编成机器码，所以 JMH 默认先跑几轮 warmup 再计时。Triton kernel 的第一次调用同样包含编译，带 `@triton.autotune` 的还要把每个配置编译、计时一遍。`do_bench` 开头先调用一次 `fn()`，把编译和 autotune 都挡在计时之外。
>
> 对不上的地方：JMH 预热是等 JIT 按运行情况逐级优化到稳定。Triton 的编译产物只由 `constexpr` 的取值和参数特化决定，第一次调用之后不再变化。

### 3. 把中间产物打印出来

不改代码，设几个环境变量，每一层的产物都会存成文件。命中编译缓存时不会重新编译，也就没有产物可存，所以要加上 `TRITON_ALWAYS_COMPILE=1`：

```bash title="把每一层存下来，再搜关键词"
TRITON_ALWAYS_COMPILE=1 TRITON_KERNEL_DUMP=1 TRITON_DUMP_DIR=./triton_dump python bench.py
cd triton_dump/*matmul*/ 2>/dev/null || ls triton_dump
grep "^#" *.ttgir                              # 所有 layout
grep -c "convert_layout" *.ttgir               # 换手几次
grep -c "mma.sync" *.ptx                       # 用没用 Tensor Core
grep "cp.async.wait_group" *.ptx               # 几段在路上
grep -c "ld.global.b16" *.ptx                  # 应该是 0
```

也可以在 Python 里拿。启动 kernel 的返回值就是编译结果：

```python title="从返回值里取寄存器数和 PTX"
c = torch.empty(4096, 4096, device=dev, dtype=torch.bfloat16)
kernel = matmul_kernel[(32 * 32,)](
    a, b, c, 4096, 4096, 4096, 4096, 1, 4096, 1, 4096, 1,
    BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, GROUP_SIZE_M=16, num_warps=4, num_stages=4)

print("寄存器", kernel.n_regs, "溢出", kernel.n_spills)
print(list(kernel.asm))                        # 有哪几层
print(kernel.asm["ptx"].count("mma.sync"))
```

正常的结果应该是：寄存器 228 左右，溢出 0；`convert_layout` 1 次；`mma.sync` 64 条；`wait_group` 后面是 4；`ld.global.b16` 是 0。哪个不对，就回[第五章的表](#3-读-ptx和手写版对一遍)查。

没有显卡也能做这一步。Compiler Explorer 上选 Triton，贴上 kernel 和一次调用，就能看到每一层。本文的数字就是这样来的。

## 九、本文小结

### 1. 执行全貌回顾

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：Triton 的 matmul 从源码到运行：我们写什么、调什么，编译器补上什么，运行时数据怎么走
flowchart TB
    subgraph W["我们写的、调的"]
        direction TB
        SRC["<b>一块数怎么算（第二、三章）</b><br/>load、dot、store、mask"]
        KNOB["<b>三个旋钮（第四章）</b><br/>• tile 与 num_warps<br/>• num_stages<br/>• GROUP_SIZE_M"]
    end
    subgraph C["编译器补上的（第五章）"]
        direction TB
        TTGIR["<b>TTGIR</b><br/>• 给每块数选 layout<br/>• 循环改成边搬边算<br/>• 错开 bank，插同步"]
        CUBIN["<b>cubin</b><br/>每组取值一份，存进磁盘缓存"]
        TTGIR --> CUBIN
    end
    subgraph R["运行时的一个 program"]
        direction TB
        L2["<b>显存与 L2</b><br/>program 排成方块，共用同一条 A、B"]
        SM["<b>共享内存</b><br/>num_stages − 1 段轮流用"]
        REG["<b>寄存器</b><br/>fragment 与 FP32 累加器"]
        OUT["<b>写回 C</b><br/>经共享内存换手，一次写 16 字节"]
        L2 -->|"cp.async"| SM
        SM -->|"ldmatrix、mma"| REG
        REG -->|"循环结束"| OUT
    end
    W -->|"第一次调用时编译"| C
    C -->|"启动"| R
```

| 对象 | 谁产生、何时 | 存在哪里 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| 一块数，比如 `offs`、`mask` | 源码里写出来，编译器分给各线程 | 寄存器 | 一个 program | 每个元素只在拿着它的线程里 |
| A、B 的一段 | 编译器插的 `cp.async` 搬进来 | 共享内存，`num_stages − 1` 段轮流用 | 用完就被后面的段覆盖 | 整个 program，同步之后 |
| fragment | 编译器插的 `ldmatrix` | 寄存器 | 一段 | 本线程，`mma` 合起来用 |
| 累加器 `acc` | 源码里的 `tl.zeros` | 寄存器，每线程 128 个 | 整个 $$K$$ 循环 | 本线程 |
| 换手用的缓冲 | 编译器给 `convert_layout` 分配 | 共享内存 | 写回时用一次 | 整个 program |
| cubin 和各层产物 | 第一次遇到新的取值组合时编译 | 磁盘 `~/.triton/cache/` | 到缓存被删 | 这台机器上的所有进程 |
| autotune 的选择 | 新形状第一次出现时逐个计时 | 进程内存，可以设成落盘 | 到进程结束 | 本进程 |

Table: Triton matmul 里各对象的产生者、存放位置、寿命与可见范围

### 2. 要点回顾

- **写的是一块数，不是一个数**。线程、共享内存、同步都不出现在源码里。
- **形状尽量是 16 的倍数**。否则读会拆成逐个，边搬边算也会消失，答案不变，没有提示。
- **`num_stages` 和手写版差一**：共享内存放 `num_stages − 1` 段，算的时候 `num_stages − 2` 段在路上。
- **`GROUP_SIZE_M` 不能照抄**：最好的值接近同时在跑的个数的平方根。
- **编译器做得不差**：同样的 tile，Triton 的 warp tile、写回都比本系列的手写版更好。
- **差距都有数可查**：`ld.global.b16`、`convert_layout`、`wait_group`、`n_spills`。
- **先量再决定手写**：瓶颈在显存带宽的，手写也快不了；算力受限又占大头的，才值得。

### 3. 速查表

| CUDA | Triton |
|---|---|
| `blockIdx.x / y / z` | `tl.program_id(0 / 1 / 2)` |
| `threadIdx.x` | 没有，编译器定 layout |
| `blockDim.x` | `num_warps × 32` |
| `template <int BLOCK>` | `BLOCK: tl.constexpr` |
| `if (idx < n)` | `mask=offs < n` |
| `float4`、`uint4` 向量化 | 自动，前提是形状和地址看得出连续 |
| `__shared__`、`__syncthreads()` | 自动 |
| warp shuffle 加跨 warp 归约 | `tl.sum(x, axis)`、`tl.max(x, axis)` |
| `ldmatrix` 加 `mma.sync`，或 `wgmma` | `tl.dot(a, b, acc)` |
| `cp.async` 三段轮转 | `num_stages = 4` |
| `kernel<<<grid, block>>>(...)` | `kernel[grid](..., num_warps=, num_stages=)` |
| nvcc 提前编译 | 第一次调用时编译，结果存磁盘 |

Table: CUDA 与 Triton 的对应

| 环境变量 | 作用 |
|---|---|
| `TRITON_KERNEL_DUMP=1`、`TRITON_DUMP_DIR` | 存下每一层的产物，配 `TRITON_ALWAYS_COMPILE=1` 用 |
| `TRITON_PRINT_AUTOTUNING=1` | 打印 autotune 选了哪个 |
| `TRITON_CACHE_AUTOTUNING=1` | autotune 的结果落盘 |
| `TRITON_CACHE_DIR` | 换编译缓存的位置 |

Table: 常用的 Triton 环境变量

前面四篇的 GEMM，瓶颈一路从计算单元移到共享内存、显存。[《Attention Kernel——FlashAttention 与 PagedAttention》](/attention-kernels-flashattention-and-pagedattention.html)把两个 GEMM 和一个 softmax 拼在一起，中间结果大到显存都嫌慢。它也是手写和 Triton 两种写法都在生产里用的地方。

## 十、自测

1. `n = 2500` 和 `n = 2496`，同一个 `add_kernel`，为什么后者快得多？

   <details markdown="1"><summary>答案</summary>

   2496 能被 16 整除，编译器知道 mask 的边界一定落在两组 8 个数之间，每个线程用一条 16 字节的读。2500 不能，编译器只能假设每一组都可能一半真一半假，所有线程都拆成 8 条 2 字节的读。两者是两份不同的机器码。

   </details>

2. 手写版 `STAGES = 3`，共享内存 48 KiB。改写成 Triton，传 `num_stages = 3`，共享内存是多少？效果一样吗？

   <details markdown="1"><summary>答案</summary>

   32 KiB，只有 2 块，算的时候 1 段在路上。手写版是 3 块、2 段在路上。要一样的提前量，得传 `num_stages = 4`。

   </details>

3. tile 从 128×128 改成 256×128，`num_warps` 还是 4，会怎样？

   <details markdown="1"><summary>答案</summary>

   累加器每线程 256 个，超过 255 个寄存器的上限，溢出到显存里的 local memory，`n_spills` 不为 0，每段都要来回搬。`num_warps` 改成 8，就回到每线程 128 个。

   </details>

4. 一次同时在跑 100 个 program，`GROUP_SIZE_M` 取多少，要读的条数最少？和取 1 相比呢？矩阵分成 32×32 个 tile。

   <details markdown="1"><summary>答案</summary>

   接近 $$\sqrt{100} = 10$$，2 的幂里取 8：$$8 + 100/8 \approx 21$$ 条。取 1 就是一行行排，$$100/32 \approx 4$$ 行，加上全部 32 列，约 36 条。

   </details>

5. `fused_moe_kernel` 里 A 的行号是查表得到的，行与行不连续。为什么仍然能边搬边算？

   <details markdown="1"><summary>答案</summary>

   每个线程一次读的是一行里连续的 8 个数，行内仍然连续。`token_mask` 整行同真同假，也不会切断这 8 个数。编译器看到每次能读 16 字节，就照样用 `cp.async`。

   </details>

6. TTGIR 里 `sizePerThread = [8]`，能说明读已经合并成 16 字节了吗？

   <details markdown="1"><summary>答案</summary>

   不能。它只说明每个线程分到连续的 8 个。真正一次读多宽，还受 mask 和地址对齐的限制，要去 PTX 里看是 `ld.global.v4.b32` 还是 `ld.global.b16`。

   </details>

[^q0]: 编译器做的，主要在 TTGIR 这一层：给每块数定下哪个线程拿哪几个，合并访存，把循环改成边搬边算，错开 bank，插入同步。拿 128×128×32 的 tile 对比编译结果，Triton 每个 warp 管 64×64，每条 `ldmatrix` 供 4 条 `mma`，写回每次 16 字节，都好过本系列的手写版。和专家手写的差距，出在循环里的换手、小 $$M$$ 的 tile、指令的先后（[第五章](#3-读-ptx和手写版对一遍)、[第六章](#2-差距从哪里来看哪个数)）。
[^q1]: 三样：tile 多大、用几个 warp，决定寄存器放不放得下；`num_stages`，决定提前几段去搬；`GROUP_SIZE_M`，决定相邻的 program 能共用多少数据。都能先算出大概的范围，再交给 autotune 逐个试（[第四章](#四留给我们的三个旋钮)）。另外，形状要尽量是 16 的倍数，这一条不是旋钮，影响却可能更大（[第三章](#2-长度不是-16-的倍数读会变慢)）。
[^q2]: 瓶颈是算力、占总时间的大头、形状固定又要长期大规模跑，而且查过差距在哪、旋钮补不上的时候。缺 layout 和同步的控制，可以先换 Gluon；要更细的调度，或者要一整套覆盖各种形状的 kernel，才手写 CUTLASS。瓶颈在显存带宽的 kernel，手写也快不了多少（[第六章](#3-什么时候值得手写)）。
