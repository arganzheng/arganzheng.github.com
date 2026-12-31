---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（08）：Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM"
subtitle: "Tensor Core GEMM, Part 1: From One mma to a BF16 GEMM"
tags: [CUDA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-05-10
---

[《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html)把 FP32 的 GEMM 写到了接近峰值，4096³ 估计要 9 毫秒左右。但那是 CUDA Core 的峰值。同一块 A100 上还有另一种计算单元，Tensor Core，算 BF16 的矩阵乘是 312 TFLOPS，快 16 倍，同样大小的 GEMM 最快只要 0.44 毫秒。大模型的训练和推理用的都是它。

上一篇的分块、三段轮转都能留下来，只要把最里面的外积换成 Tensor Core 的 `mma` 指令。换的时候会碰到两件事。第一，一条 `mma` 由 32 个线程一起执行，矩阵的每个元素必须放在指定线程的指定寄存器里。第二，算快了 16 倍，搬数据就可能跟不上：上一篇算过，每个 block 各读各的，光搬就要 1.07 毫秒。

这一篇解决这两件事，写出一个能用的 BF16 GEMM。核心问题是：

> **同样是 128×128 的分块，改用 Tensor Core 要换掉 kernel 的哪一部分？[^q0]**

> **矩阵的元素为什么要按固定的位置摆在 32 个线程的寄存器里，`ldmatrix` 帮了什么忙？[^q1]**

> **光搬数据就要 1.07 毫秒，为什么 0.44 毫秒仍然有可能接近？[^q2]**

## 一、总览

### 1. Tensor Core GEMM 分两篇讲

Tensor Core 的算力摆在那里，难的是让它一直有活干。两篇回答同一个问题：**怎样让数据以 Tensor Core 要的样子、赶在它要的时候送到。** 上篇在 Ampere（A100）上自己动手写一遍，每一步都由线程完成。下篇看 Hopper（H100）把哪些步骤交给了硬件，再看 CUTLASS 怎样把这些写法做成可以拼装的库。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：两篇的共同主线与分工：本篇手写一个 Ampere kernel，下一篇看硬件和库接手了哪些步骤
flowchart TB
    subgraph P1["本篇《Tensor Core GEMM（上）》：自己写一遍"]
        direction TB
        A1["<b>数据要什么样子</b><br/>• 一条 mma 要 32 个线程各拿哪几个数<br/>• ldmatrix 按这个样子装"]
        A2["<b>数据怎么赶得上</b><br/>• 靠 L2 挡住重复的读<br/>• 靠 swizzle 用满共享内存带宽"]
        A3["<b>Ampere 上的 BF16 GEMM</b><br/>完整 kernel，编译结果与差距"]
        A1 --> A2 --> A3
    end
    subgraph P2["下一篇《Tensor Core GEMM（下）》：硬件和库接手"]
        direction TB
        B1["<b>Hopper：搬和算都交给硬件</b><br/>• TMA 一条指令搬一整段<br/>• wgmma 直接读共享内存"]
        B2["<b>CUTLASS 与 CuTe</b><br/>尺寸、摆放、流水都变成参数"]
        B3["<b>PyTorch 与 vLLM 怎样用</b><br/>走 cuBLAS，还是自己拼 kernel"]
        B1 --> B2 --> B3
    end
    P1 -->|"手写的每一步，谁来代劳"| P2
    classDef cur fill:#e3f2fd,stroke:#1565c0
    classDef nxt fill:#f5f5f5,stroke:#9e9e9e
    class A1,A2,A3 cur
    class B1,B2,B3 nxt
```

| 篇 | 回答的问题 | 得到什么 |
|---|---|---|
| 本篇 | 一条 `mma` 要什么样的数据，怎样赶得上它 | A100 上完整的 BF16 GEMM |
| [《Tensor Core GEMM（下）——Hopper 与 CUTLASS》](/tensor-core-gemm-hopper-and-cutlass.html) | 手写的这些步骤，Hopper 的硬件和 CUTLASS 各接手了哪些 | 能读懂、能改 CUTLASS 的 GEMM，知道框架走哪条路 |

Table: 两篇的分工

### 2. 本篇的主线

第二章讲 Tensor Core 的一条指令做什么、多快。第三章讲这条指令要求 32 个线程各拿哪几个数。第四章讲怎样把数从共享内存装成这个样子，还不撞 bank。第五章算账：0.44 毫秒这个目标，显存、L2、共享内存三级带宽各自够不够。第六章把它们拼成完整的 kernel。第七章看离 cuBLAS 还差什么。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先看指令要什么数据，再看怎样装、带宽够不够，最后写出 kernel
flowchart TB
    subgraph G1["指令要什么样的数据（第二到四章）"]
        direction TB
        C2["<b>Tensor Core 做什么（第二章）</b><br/>• 一条 mma：2048 次乘加<br/>• 每 8 个周期吃一条"]
        C3["<b>fragment：每个线程拿哪几个数（第三章）</b><br/>• A、B、C 三张分布图<br/>• 同一行在相邻 4 个线程手里"]
        C4["<b>ldmatrix：从共享内存装（第四章）</b><br/>• 一条指令装满一个 A<br/>• 比普通读省寄存器<br/>• swizzle 错开 bank"]
        C2 -->|"32 个线程各拿哪几个"| C3
        C3 -->|"怎样装成这个样子"| C4
    end
    C5["<b>先算下界（第五章）</b><br/>• 算要 0.44 ms，各读各的要 1.07 ms<br/>• L2 把重复的读挡住<br/>• 共享内存快用满了"]
    C6["<b>实践：BF16 GEMM（第六章）</b><br/>• 三层 tile<br/>• 完整代码，跟着一个线程走一遍<br/>• 编译结果与测试"]
    C7["<b>离 cuBLAS 还差什么（第七章）</b><br/>更大的 warp tile、更深的流水、写回"]
    C4 -->|"样子对了，速度跟得上吗"| C5
    C5 -->|"带宽够，动手写"| C6
    C6 -->|"还能再快多少"| C7
    classDef inst fill:#e3f2fd,stroke:#1565c0
    classDef lb fill:#fdecea,stroke:#c62828
    classDef kern fill:#fff3e0,stroke:#b45309
    class C2,C3,C4 inst
    class C5 lb
    class C6,C7 kern
```

**说明**：

- **Tensor Core 做什么**：一条 `mma` 由整个 warp 合作，算一个 16×8 的小矩阵乘加；A100 上每 8 个周期要喂它一条（[第二章](#二tensor-core-做什么)）。
- **fragment**：操作数放在 32 个线程的寄存器里，谁拿哪几个由硬件规定（[第三章](#三fragment每个线程拿哪几个数)）。
- **ldmatrix**：按这个规定从共享内存装数据的指令。共享内存里的摆放要错开 bank，否则装载慢 4 倍（[第四章](#四ldmatrix从共享内存装成-fragment)）。
- **先算下界**：每个 block 各读各的跟不上，靠 L2 让相邻的 block 共用同一份数据（[第五章](#五先算下界4096-bf16-最快-044-毫秒)）。
- **实践**：128×128 的 tile、8 个 warp、三段轮转，加上 `ldmatrix` 和 `mma`（[第六章](#六实践bf16-gemm)）。
- **离 cuBLAS 还差什么**：四处改进，各自解决前面算出来的哪个瓶颈（[第七章](#七离-cublas-还差什么)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | Tensor Core 做什么 | 一条指令算一个小矩阵乘<br/>数据分在 32 个线程手里<br/>读懂一条 PTX 指令<br/>每 8 个周期一条<br/>支持的类型与形状<br/>四代编程接口 |
| 三 | fragment：每个线程拿哪几个数 | A、B、C 三张分布图<br/>为什么这样分 |
| 四 | ldmatrix：从共享内存装成 fragment | 装 A、装 B、转置<br/>和普通读比<br/>swizzle |
| 五 | 先算下界：4096³ BF16 最快 0.44 毫秒 | 各读各的<br/>L2 复用<br/>共享内存 |
| 六 | 实践：BF16 GEMM | 三层 tile、代码<br/>跟着 lane 13 走一遍<br/>编译结果、测试 |
| 七 | 离 cuBLAS 还差什么 | warp tile、流水深度、写回、block 顺序 |
| 八 | 本文小结 | 执行全貌、要点与速查表 |
| 九 | 自测 | 6 道题 |

Table: 本文的章节安排

### 3. 记号

算的是 $$C = A \cdot W^T$$：$$A$$ 是 $$M \times K$$，$$W$$ 是 $$N \times K$$，$$C$$ 是 $$M \times N$$，都按行存放，BF16，$$M = N = K = 4096$$。这正是 `nn.Linear` 的形状：$$A$$ 是输入，$$W$$ 是形状为 `[out_features, in_features]` 的权重。讲指令时把 $$W^T$$ 叫 $$B$$，形状 $$K \times N$$。

**lane** 指线程在 warp 里的编号，0 到 31。**趟**指共享内存的一次访问，每个 SM 每周期一趟，最多 128 字节。

硬件按 A100：BF16 峰值 312 TFLOPS，显存 2.0 TB/s，108 个 SM。本文没有 GPU 实测数据：时间是推算或估计，会写明；寄存器数和指令条数来自 NVCC 13.2.0（`-O3 -arch=sm_80`）的编译结果；引用别人的实测会给出处。

## 二、Tensor Core 做什么

### 1. 一条指令算一个小矩阵乘

FFMA 是每个线程各算一次 $$d = a \cdot b + c$$，一个 warp 一条指令做 32 次乘加。Tensor Core 的指令叫 `mma`，整个 warp 合起来算一个小矩阵乘加：

$$
D_{M \times N} = A_{M \times K} \cdot B_{K \times N} + C_{M \times N}
$$

形状写成 `mMnNkK`。A100 上 BF16 最常用的是 `m16n8k16`：$$A$$ 是 16×16，$$B$$ 是 16×8，$$C$$、$$D$$ 是 16×8。$$C$$ 和 $$D$$ 通常是同一组寄存器，于是 $$D$$ 就是累加器。

![mma.sync m16n8k16 的形状，与四个矩阵在 warp 32 个线程寄存器里的分摊](/img/in-post/tensor-core-gemm-from-mma-to-bf16-gemm-mma-shape.svg)

一条 `mma` 做 $$16 \times 8 \times 16 = 2048$$ 次乘加，是一条 FFMA 的 64 倍。指令少了 64 倍，发射和读写寄存器的开销也跟着少，省下来的都用来算。

任意大小的矩阵乘都切成很多个 16×8 的小块，每块沿 $$K$$ 发一串 `mma`。Tensor Core 只会做矩阵乘加，softmax、归一化、激活函数还得用 CUDA Core。

### 2. 数据分在 32 个线程手里

$$A$$ 有 256 个数，一个线程的寄存器里只有 8 个。32 个线程合起来，才是完整的操作数。

先看一个缩小的版本：4 个线程算 4×2 的结果。规格是虚构的，为了能手算。

![4 个线程合起来算一个小矩阵乘：每个数在哪个线程手里](/img/in-post/tensor-core-gemm-from-mma-to-bf16-gemm-toy.svg)

线程 0 要写出 $$D_{00}$$，其中一个因数在线程 2 的寄存器里，靠自己算不出来。**这条指令是把整个 warp 的寄存器合起来，当成一个矩阵交给 Tensor Core。** 由此有两条要求：

- 32 个线程必须同时执行同一条 `mma`；
- 每个数必须在指定线程的指定寄存器里。放错一个位置，算出来的就是另外两个矩阵的积，而且不会报错。

### 3. 读懂一条 PTX 指令

CUDA C++ 里没有矩阵乘加的运算符，要用内联汇编写 **PTX** 指令，上一篇的 `cp.async` 也是这样写的。PTX 是 NVIDIA 公开的一套虚拟指令，由 `ptxas` 或驱动再翻译成某一代 GPU 的机器码。`m16n8k16` 写全是：

```text title="一条 mma.sync 指令"
mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32  D, A, B, C
```

| 片段 | 意思 |
|---|---|
| `mma.sync.aligned` | 矩阵乘加；32 个线程一起执行同一条 |
| `m16n8k16` | 形状 |
| `row.col` | 寄存器里相邻的两个数，$$A$$ 是同一行的，$$B$$ 是同一列的 |
| `f32.bf16.bf16.f32` | 依次是 $$D$$、$$A$$、$$B$$、$$C$$ 的类型：输入 BF16，累加用 FP32 |

Table: mma.sync 指令名里每一段的意思

> [!NOTE] Java 经验参照：PTX 与字节码
> PTX 的位置像 JVM 字节码：有公开规范，不绑定某一代硬件，运行前还要再编译一次。不同的是，字节码几乎没人手写，而写高性能 kernel 时，`mma`、`ldmatrix`、`cp.async` 都只有 PTX 这一个入口。读它不需要会写汇编，按点号拆开看就行。

### 4. 每 8 个周期吃一条 mma

A100 每个 SM 有 4 个 Tensor Core，每个 warp 调度器配一个，每个每周期做 256 次 BF16 乘加：

$$
108 \times 4 \times 256 \times 2 \times 1.41 \times 10^9 \approx 312 \text{ TFLOPS}
$$

一条 `mma` 是 2048 次乘加，所以**占用 Tensor Core 8 个周期**。调度器每周期能发一条指令，两条 `mma` 之间有 7 个空位，装数据、算地址、同步、循环控制都要放进去：

![一个 warp 调度器的 mma 发射预算](/img/in-post/tensor-core-gemm-from-mma-to-bf16-gemm-mma-issue-budget.svg)

这 7 个空位够不够，第六章看编译结果：平均每条 `mma` 只配 2.2 条别的指令，很宽裕。真正紧张的不是发射，是数据来不来得及。

一条 `mma` 从发出到出结果不止 8 个周期。[Dissecting Tensor Cores](https://arxiv.org/abs/2206.02874) 在 A100 上测得约 25 个周期，所以要有几条互不依赖的 `mma` 接着发。他们测到，每个 SM 有 8 个 warp、每个 warp 连着发 2 条，就能到每周期 1004 次乘加，几乎是标称的 1024。

### 5. 支持的类型与形状

| 输入类型（A、B） | 累加类型（C、D） | 形状 |
|---|---|---|
| FP16 | FP16 或 FP32 | `m16n8k8`、`m16n8k16`（另有 Volta 的 `m8n8k4`，在 A100 上慢） |
| BF16 | FP32 | `m16n8k8`、`m16n8k16` |
| TF32 | FP32 | `m16n8k4`、`m16n8k8` |
| FP64 | FP64 | `m8n8k4` |
| INT8 | INT32 | `m8n8k16`、`m16n8k16`、`m16n8k32` |
| INT4 | INT32 | `m8n8k32`、`m16n8k32`、`m16n8k64` |

Table: A100 上 mma 支持的类型与形状（来源：[PTX ISA「Warp-level Matrix Shape」](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-shape)）

**说明**：

- 看每种类型最大的那个形状：BF16 是 k16，INT8 是 k32，INT4 是 k64。**一条指令吃进的字节数不变，数越窄，一次做的乘加越多。** 所以 INT8 是 624 TOPS，BF16 的两倍。
- TF32 给 FP32 矩阵用：输入在 Tensor Core 里截断成 10 位尾数，算力是 BF16 的一半。
- FP8 从 `sm_89`（Ada）开始有，形状 `m16n8k32`。

### 6. 四代编程接口

| 接口 | 从哪代起 | 谁执行一条指令 | 数据怎么给 | 适合 |
|---|---|---|---|---|
| `nvcuda::wmma`（CUDA C++） | Volta | 一个 warp | `load_matrix_sync` 装进不透明的 `fragment` 对象 | 入门、性能要求不高 |
| `mma.sync`（PTX） | Volta；`m16n8k16` 从 Turing 起，BF16 从 Ampere 起 | 一个 warp | 普通寄存器，每个线程放哪几个数有公开规定 | Ampere 上的高性能 kernel，本篇用它 |
| `wgmma.mma_async`（PTX） | 只有 Hopper | 4 个 warp | 直接读共享内存，异步 | [下一篇](/tensor-core-gemm-hopper-and-cutlass.html) |
| `tcgen05`（PTX） | Blackwell（`sm_100`） | 单个线程发起 | 累加器放在专用的片上存储里 | [下一篇](/tensor-core-gemm-hopper-and-cutlass.html)点到为止 |

Table: Tensor Core 的四代编程接口

`wmma` 最好写，一个 warp 算一个 16×16 的小块只要几行：

```cpp title="用 wmma 算一个 16×16×16"
#include <mma.h>
using namespace nvcuda;

__device__ void wmma_tile(const __nv_bfloat16* A, const __nv_bfloat16* B, float* C,
                          int lda, int ldb, int ldc) {
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
  wmma::fill_fragment(c, 0.0f);
  wmma::load_matrix_sync(a, A, lda);        // 32 个线程一起装
  wmma::load_matrix_sync(b, B, ldb);
  wmma::mma_sync(c, a, b, c);
  wmma::store_matrix_sync(C, c, ldc, wmma::mem_row_major);
}
```

它的限制来自「不透明」。`fragment` 里第 $$i$$ 个数对应矩阵的哪个位置，文档没有规定。给每个数乘同一个系数、过一遍激活函数，和位置无关，可以做；要按行求 softmax，就不知道哪几个数是同一行的。装载时整块矩阵还必须按固定行距连续存放，没法用 swizzle 错开 bank。

`mma.sync` 正好相反，谁拿哪几个数写得清清楚楚，代价是要自己摆好。

## 三、fragment：每个线程拿哪几个数

### 1. A、B、C 的分布

一个线程手里的那一份叫 **fragment**。`m16n8k16` 里，每个线程有：$$A$$ 的 4 个寄存器 `a0..a3`（每个装 2 个 BF16），$$B$$ 的 2 个 `b0`、`b1`，$$C$$ 的 4 个 float `c0..c3`。

位置由两个数决定。32 个 lane 每 4 个分成一组，叫一个 **quad**：

$$
g = \lfloor \text{lane} / 4 \rfloor \in [0, 8), \qquad t = \text{lane} \bmod 4
$$

$$g$$ 是第几组，$$t$$ 是组里的第几个。比如 lane 13 是 $$g = 3$$、$$t = 1$$。

**A 是 16×16。** 图里一格是同一行相邻的两个 BF16，`T13.a0` 表示 lane 13 的 `a0`：

![A fragment（16×16）各元素所在的 lane 与寄存器](/img/in-post/tensor-core-gemm-from-mma-to-bf16-gemm-a-fragment.svg)

| 寄存器 | 行 | 列 | lane 13 |
|---|---|---|---|
| a0 | $$g$$ | $$2t,\ 2t+1$$ | 行 3，列 2、3 |
| a1 | $$g + 8$$ | $$2t,\ 2t+1$$ | 行 11，列 2、3 |
| a2 | $$g$$ | $$2t+8,\ 2t+9$$ | 行 3，列 10、11 |
| a3 | $$g + 8$$ | $$2t+8,\ 2t+9$$ | 行 11，列 10、11 |

Table: A fragment 的分布

**B 是 16×8**，行是 $$k$$，列是 $$n$$。一格是**同一列**相邻的两个，这就是指令名里 `col` 的意思：

![B fragment（16×8）各元素所在的 lane 与寄存器](/img/in-post/tensor-core-gemm-from-mma-to-bf16-gemm-b-fragment.svg)

| 寄存器 | 行（k） | 列（n） | lane 13 |
|---|---|---|---|
| b0 | $$2t,\ 2t+1$$ | $$g$$ | k 2、3，n 3 |
| b1 | $$2t+8,\ 2t+9$$ | $$g$$ | k 10、11，n 3 |

Table: B fragment 的分布

**C 和 D 是 16×8 的 FP32**，每个寄存器一个数：

![C/D fragment（16×8）各元素所在的 lane 与寄存器](/img/in-post/tensor-core-gemm-from-mma-to-bf16-gemm-cd-fragment.svg)

| 寄存器 | 行 | 列 | lane 13 |
|---|---|---|---|
| c0 | $$g$$ | $$2t$$ | 行 3，列 2 |
| c1 | $$g$$ | $$2t+1$$ | 行 3，列 3 |
| c2 | $$g + 8$$ | $$2t$$ | 行 11，列 2 |
| c3 | $$g + 8$$ | $$2t+1$$ | 行 11，列 3 |

Table: C、D fragment 的分布

每个矩阵的每个元素都恰好在一个线程手里，没有重复，也没有遗漏。

### 2. 为什么这样分

这个分布既不是按行排，也不是按列排，初看很怪。它是硬件规定的，但有两个性质很好用。

**一行在同一个 quad 手里。** $$C$$ 的一行 8 个数，在相邻的 4 个线程里，每人 2 个。要对一行求最大值或求和，quad 里做两次 `__shfl_xor_sync` 就够了。再往右接几个 16×8 的小块，同一行还是这 4 个线程。attention 要对 $$QK^T$$ 的每一行做 softmax，靠的就是这一点。

**这一次的输出，可以直接当下一次的 A。** 对比 A 和 C 的分布：lane 13 的 `c0`、`c1` 是行 3 的列 2 和列 3，正好是 `a0` 的两个数。左右相邻的两个 16×8 输出拼起来是 16×16，每两个 FP32 转成 BF16 塞进一个寄存器，就是一个合法的 A fragment：

![两个 n8 输出 tile 拼成下一条 mma 的 A fragment](/img/in-post/tensor-core-gemm-from-mma-to-bf16-gemm-c-to-a-fragment.svg)

全程在寄存器里，不用写回共享内存。FlashAttention 算完 $$P = \text{softmax}(QK^T)$$ 马上要算 $$P \cdot V$$，$$P$$ 就是这样接上去的。

## 四、ldmatrix：从共享内存装成 fragment

### 1. 一条指令装满一个 A

现在要把共享内存里一个 16×16 的小块，按上面的分布装进 32 个线程的 `a0..a3`。`ldmatrix` 就是干这个的：

```text title="ldmatrix.x4 指令"
ldmatrix.sync.aligned.m8n8.x4.shared.b16 {r0, r1, r2, r3}, [addr];
```

它一次装 4 个 8×8 的小矩阵（`.x4`，另有 `.x1`、`.x2`），第 $$i$$ 个进 `r_i`。**每个线程只报一行的地址**：一个 8×8 有 8 行，每行 16 字节，4 个小矩阵 32 行，正好 32 个线程一人一行。

| lane | 报的是哪一行的开头 | 装进 |
|---|---|---|
| 0–7 | 行 0–7，列 0 | `r0`，也就是 `a0` |
| 8–15 | 行 8–15，列 0 | `r1`，`a1` |
| 16–23 | 行 0–7，列 8 | `r2`，`a2` |
| 24–31 | 行 8–15，列 8 | `r3`，`a3` |

Table: 装一个 16×16 的 A，每个 lane 报哪一行的地址

![ldmatrix.x4 装一个 16×16 A 子块](/img/in-post/tensor-core-gemm-from-mma-to-bf16-gemm-ldmatrix-x4.svg)

写成公式，A 的地址是第 `lane % 16` 行、第 `lane / 16 * 8` 列。

报的地址和拿到的数不是一回事。lane 13 报的是第 13 行，拿到的却是第 3 行和第 11 行的数，和上一章表里的一样。硬件按行读出来，再按 fragment 的分布发给各个线程：

{% include anim.html name="tensor-core-gemm-from-mma-to-bf16-gemm-ldmatrix-steps" title="ldmatrix.x4 把 16×16 A 子块逐个 8×8 矩阵装进 r0..r3 的逐步演示" %}

### 2. 装 B：存成 N×K 就不用转置

`b0` 要的是同一个 $$n$$、相邻两个 $$k$$。`nn.Linear` 的权重 $$W$$ 按 $$N \times K$$ 存，一行是一个 $$n$$，沿着行走就是 $$k$$ 递增。所以把 $$W$$ 当成一个普通矩阵用 `ldmatrix` 装，每个线程拿到的就是 `b0` 要的两个数。

一个 16×8 的 $$B$$ 是 2 个 8×8，一条 `.x4` 能装两个：

| lane | 报的是哪一行的开头 | 装进 |
|---|---|---|
| 0–7 | n 0–7，k 0 | 第 1 个小块的 `b0` |
| 8–15 | n 0–7，k 8 | 第 1 个小块的 `b1` |
| 16–23 | n 8–15，k 0 | 第 2 个小块的 `b0` |
| 24–31 | n 8–15，k 8 | 第 2 个小块的 `b1` |

Table: 一条 ldmatrix.x4 装两个 16×8 的 B

如果 $$B$$ 按 $$K \times N$$ 存，沿着行走是 $$n$$ 递增，和 `b0` 要的差一个转置。`ldmatrix` 有 `.trans` 变体，装的时候把每个 8×8 转置，还是一条指令：

```text title="ldmatrix 的转置变体"
ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {r0, r1, r2, r3}, [addr];
```

[《Attention Kernel》](/attention-kernels-flashattention-and-pagedattention.html)里两种都会用到：$$Q K^T$$ 的 $$K$$ 存成 `[seq, d]`，正好不用转置；$$P \cdot V$$ 的 $$V$$ 也存成 `[seq, d]`，就要 `.trans`。

### 3. 和普通读比，好在哪

不用 `ldmatrix` 也能装。每个线程知道自己要哪几个数，用普通的 4 字节读，一个一个读进来就行。A 一个小块要 4 条，每条地址不同。

把第六章的 kernel 两种写法都编译一遍，其他地方不变：

| 每个线程 | `ldmatrix` | 普通读 |
|---|---:|---:|
| 装一个 A 小块 | 1 条，1 个地址 | 4 条，4 个地址 |
| 每段循环的指令数（其中 `mma` 32 条） | 103 | 173 |
| **寄存器** | **123** | **158** |
| 每个 SM 放得下几个 block（256 线程） | 2 | 1 |

Table: 同一个 kernel 用 ldmatrix 与普通读装载的对比（NVCC 13.2.0，sm_80 编译结果）

指令多了七成，但平均每条 `mma` 配 4.4 条别的指令，还在 7 个空位以内。**代价大的是寄存器**：地址多了三倍，编译器要用寄存器存着它们，每个线程超过 128 个，一个 SM 就只能放一个 block。

需要转置时差距更大。普通读要把两个 $$k$$ 分两次、每次 2 字节读出来，再拼进一个寄存器；`ldmatrix` 加个 `.trans` 就行。

带宽上两者没有差别。32 个线程各读 4 字节，合起来也是 8 行、每行 16 字节，和 `ldmatrix` 的一个 8×8 一样。所以下一节的问题，两种写法都有。

### 4. swizzle：8 行要落在不同的 bank 上

一个 8×8 是 8 行，每行 16 字节，一共 128 字节，刚好一趟。前提是这 8 行落在不同的 bank 上。

共享内存有 32 个 bank，每个 4 字节，16 字节占相邻的 4 个，所以可以看成 8 个 bank 组。本篇一段是 128 行 × 32 个 BF16，一行 64 字节，分成 4 **块**，每块 16 字节。第 $$r$$ 行第 $$p$$ 块在第 $$(4r + p) \bmod 8$$ 组。

`ldmatrix` 读的是连续 8 行的同一块，$$p$$ 不变，$$r$$ 从 0 到 7，算出来只有两个组，每组 4 行撞在一起。本来 1 趟，现在要 4 趟。

解决办法是 [swizzle](/row-wise-reduction-shared-memory.html#6-错开-bankpadding-与-swizzle)：存的时候换个位置，把块号和行号做异或。

$$
p = c \oplus (\lfloor r / 2 \rfloor \bmod 4)
$$

$$c$$ 是原来的块号，$$p$$ 是实际存放的块号：

![不 swizzle 与 swizzle 下 8 行 chunk 的 bank 组](/img/in-post/tensor-core-gemm-from-mma-to-bf16-gemm-swizzle-bank.svg)

$$r$$ 的奇偶决定落在前 4 组还是后 4 组，$$\lfloor r/2 \rfloor$$ 决定组内第几个，8 行正好占满 8 组。搬进来时按 $$p$$ 存，读的时候按 $$p$$ 算地址，两边用同一个函数就行。块内的 8 个数不动，仍然连续，`cp.async` 和 `ldmatrix` 都是 16 字节一次，不受影响。

> [!NOTE] 用 padding 行不行
> 每行多放一块，变成 80 字节，8 行落在第 0、5、2、7、4、1、6、3 组，也不冲突。代价是共享内存多用 25%：本篇的 48 KiB 会变成 60 KiB，超过静态声明的上限。swizzle 不多占，所以 CUTLASS 等库都用它。

## 五、先算下界：4096³ BF16 最快 0.44 毫秒

### 1. 每个 block 各读各的，跟不上

4096³ 要算 $$2 \times 4096^3 = 137.4$$ GFLOP，按 312 TFLOPS 是 **0.44 毫秒**。三个矩阵每个 32 MiB，读一遍、写一遍一共 96 MiB，只要 0.05 毫秒。看上去算力是瓶颈，和 FP32 时一样。

但「读一遍」做不到。128×128 的 tile，每个 block 读 A 的 128 行、W 的 128 行，各 1 MiB。1024 个 block 就是 2 GiB：

| | 从显存读 | 只搬数据要 | 和 0.44 ms 比 |
|---|---:|---:|---|
| 每个数只读一次 | 64 MiB | 0.03 ms | 远远够 |
| 每个 block 各读各的 | 2 GiB | 1.07 ms | 慢 2.4 倍 |

Table: 4096³ BF16 的两种读法（A100，2.0 TB/s）

FP32 时同样的 tile 要 2.1 毫秒，比 7 毫秒的计算时间短，所以没成问题。现在数据少了一半，算却快了 16 倍。

如果真是各读各的，最多只能到 128 TFLOPS，不到峰值的一半。把 tile 加大到 256×256 可以减半，但共享内存和寄存器都放不下。

### 2. L2 把重复的读挡住

A100 有 108 个 SM，每个放 2 个 block，同时在跑的是 216 个。它们要的数据有很多是相同的：

![同时在跑的 216 个 block 共用 7 条 A 和 32 条 W](/img/in-post/tensor-core-gemm-from-mma-to-bf16-gemm-block-grid.svg)

图里的 B 就是本篇的 W。同一行的 32 个 block 算的是 $$C$$ 的同一批行，读同一条 A；同一列的读同一条 W。它们差不多同时开始，步调接近，第一个 block 把某一段从显存读进 L2，后面的 block 来要的时候还在。

按这个模型算整个 GEMM：

| | 从显存读写 | 怎么算 |
|---|---:|---|
| A | 32 MiB | 每条只在一波里用到，读一次 |
| W | 152 MiB | 每一波都要 32 条全读，一共 4.74 波 |
| C | 32 MiB | 写一次 |
| **合计** | **216 MiB** | 0.11 毫秒 |

Table: L2 挡住重复的读之后，从显存读写多少（按 216 个 block 步调一致估算）

从 1.07 毫秒降到 0.11 毫秒，重新回到算力限制。**跨 block 的复用，是 L2 替我们做的。** 代码里没有一行提到它，但 block 的启动顺序、步调是否接近，都会影响这笔账。所以实测时要看 L2 命中率，[《剖析一个 kernel》](/kernel-profiling-from-lower-bound-to-ncu.html)里有做法。

L2 自己的带宽也要查一下。2 GiB 一个字节也没少，只是改从 L2 读。A100 的 L2 每周期能给 5120 字节（[A100 白皮书](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf)），约 7.2 TB/s，读 2 GiB 要 0.30 毫秒。够用，占 0.44 毫秒的三分之二。

### 3. 共享内存快用满了

最后一级是共享内存。一个 warp 负责 64×32 的一块输出，每走 16 个 $$k$$：

- 装 A 的 4 个小块，4 条 `ldmatrix`；装 W 的 4 个小块，2 条。每条 512 字节，4 趟，一共 24 趟；
- 发 16 条 `mma`，占 Tensor Core 128 个周期。

共享内存是 4 个调度器共用的。128 个周期里，4 个 Tensor Core 各算完一个 warp 的 16 条，需要 $$4 \times 24 = 96$$ 趟，用掉 75%。

如果没有 swizzle，每条变成 16 趟，一共要 384 个周期，是 128 的 3 倍。Tensor Core 最多忙三分之一的时间。FP32 时撞 bank 只是多等一会儿，在这里直接决定上限。

还有写。`cp.async` 搬进来的数据也要写进共享内存，每段 16 KiB 是 128 趟。按一段来算总账：

![算一段的 512 个周期里，共享内存读写各占多少](/img/in-post/tensor-core-gemm-from-mma-to-bf16-gemm-smem-budget.svg)

如果读和写共用同一份带宽，64×32 的 warp tile 正好把它用满，一点余量都没有。一个 warp 改成负责 64×64，每装一次多用一倍，读就少三分之一。代价是累加器从 64 个变成 128 个，寄存器要重新安排，[第七章](#1-warp-tile-加大到-6464)再看。

三级带宽放在一起：

| 从哪里 | 要多少 | 能给多少 | 用掉 |
|---|---:|---:|---:|
| 显存 | 216 MiB | 0.44 ms 内约 0.88 GB | 26% |
| L2 | 2 GiB | 0.44 ms 内约 3.2 GB | 68% |
| 共享内存，只算读 | 每 512 周期 384 趟 | 512 趟 | 75% |
| 共享内存，读加写 | 512 趟 | 512 趟 | 100% |

Table: 要在 0.44 毫秒内算完，三级带宽各用掉多少（推算）

## 六、实践：BF16 GEMM

### 1. 三层 tile

一个 block 管 $$C$$ 的 128×128，8 个 warp 排成 2 行 4 列，每个 warp 管 64×32，再切成 4×4 个 16×8 的小块，每块由一条 `mma` 累加：

![三层 tile 嵌套：block、warp、mma](/img/in-post/tensor-core-gemm-from-mma-to-bf16-gemm-tile-nesting.svg)

和上一篇的 FP32 版对照：

| | FP32（v5） | 本篇 BF16 |
|---|---|---|
| block 管多大 | 128×128，256 线程 | 一样 |
| 沿 $$K$$ 每段 | 8 | 32 |
| 搬进共享内存 | `cp.async`，三段轮转 | 一样，摆放加 swizzle |
| 共享内存 | 24 KB | 48 KiB，正好是静态声明的上限 |
| 谁拥有累加器 | 每个线程 8×8 个输出 | 每个 warp 64×32 个，按 fragment 分给线程，每人 64 个 |
| 装进寄存器 | 普通读，放哪个寄存器随意 | `ldmatrix`，位置由硬件规定 |
| 算 | 每线程 64 条 FFMA | 每 warp 16 条 `mma` |

Table: 换成 Tensor Core 之后，kernel 的哪些部分变了

外面两层没变，换的是最里面：从共享内存怎么装、怎么算、结果怎么放。

### 2. 代码

先是两条指令的包装：

{% raw %}
```cpp title="ldmatrix 与 mma 的包装函数"
__device__ __forceinline__ unsigned smem_addr(const void* p) {
  return (unsigned)__cvta_generic_to_shared(p);
}

// 从共享内存装 4 个 8×8 的 16 位小矩阵，每个线程拿到 4 个寄存器
__device__ __forceinline__ void ldmatrix_x4(uint32_t* r0, uint32_t* r1, uint32_t* r2,
                                            uint32_t* r3, const void* addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(*r0), "=r"(*r1), "=r"(*r2), "=r"(*r3) : "r"(smem_addr(addr)));
}

// d += a * b，a 是 16×16 的 BF16，b 是 16×8 的 BF16，d 是 16×8 的 FP32
__device__ __forceinline__ void mma_16816(float* d, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
```
{% endraw %}

**说明**：

- 地址要转成共享内存内部的 32 位地址，用 `__cvta_generic_to_shared`。
- `mma_16816` 的 `"+f"` 表示既读又写：$$C$$ 和 $$D$$ 用同一组寄存器，就是累加。

然后是尺寸、swizzle 和搬一段：

```cpp title="尺寸、swizzle 与搬一段"
constexpr int BM = 128, BN = 128, BK = 32;     // 一个 block 管 128×128 的 C，每段 32 个 k
constexpr int STAGES = 3;
constexpr int THREADS = 256;                   // 8 个 warp
constexpr int WARPS_M = 2, WARPS_N = 4;        // 排成 2 行 4 列
constexpr int WM = BM / WARPS_M;               // 一个 warp 管 64 行
constexpr int WN = BN / WARPS_N;               // 32 列
constexpr int MT = WM / 16, NT = WN / 8;       // 4×4 块，每块由一条 mma 算
constexpr int TILE = BM * BK;                  // A 或 B 的一段：128 行 × 32 个 BF16 = 8 KiB

// 一段是 128 行 × 32 个 BF16，一行 4 块，每块 8 个（16 字节）
// 逻辑位置 (row, col) 放在第几个元素：块号和 (row / 2) % 4 做异或
__device__ __forceinline__ int swz(int row, int col) {
  int chunk = (col >> 3) ^ ((row >> 1) & 3);
  return row * BK + chunk * 8 + (col & 7);
}

// 256 个线程一起搬一段：512 块，每线程 2 块
__device__ __forceinline__ void load_tile(__nv_bfloat16* dst, const __nv_bfloat16* src,
                                          int ld, int tid) {
#pragma unroll
  for (int i = 0; i < TILE / 8 / THREADS; ++i) {
    const int c = tid + i * THREADS, row = c / 4, col = c % 4 * 8;
    cp_async(dst + swz(row, col), src + (size_t)row * ld + col);
  }
}
```

`cp_async`、`cp_commit`、`cp_wait` 三个函数和[上一篇的](/gemm-from-naive-to-tiled.html#2-cpasync直接从显存搬到共享内存)相同。一段有 128 行、每行 4 块，一共 512 块，A 和 W 摆法一样，所以用同一个 `load_tile`。

最后是 kernel：

```cpp title="bf16_gemm.cu：完整 kernel"
// C[M][N] = A[M][K] * W[N][K]^T，都按行存放；M、N 是 128 的倍数，K 是 32 的倍数
__global__ void __launch_bounds__(THREADS)
bf16_gemm_kernel(int M, int N, int K, const __nv_bfloat16* __restrict__ A,
                 const __nv_bfloat16* __restrict__ W, __nv_bfloat16* __restrict__ C) {
  // !ref smem
  __shared__ __align__(128) __nv_bfloat16 smem[STAGES][2][TILE];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  // !ref warppos +1
  const int row0 = blockIdx.y * BM + warp % WARPS_M * WM;
  const int col0 = blockIdx.x * BN + warp / WARPS_M * WN;
  const __nv_bfloat16* A0 = A + (size_t)blockIdx.y * BM * K;
  const __nv_bfloat16* W0 = W + (size_t)blockIdx.x * BN * K;
  // !ref acc
  float acc[MT][NT][4] = {};
  const int T = K / BK;

  auto load = [&](int t) {
    if (t < T) {
      load_tile(smem[t % STAGES][0], A0 + t * BK, K, tid);
      load_tile(smem[t % STAGES][1], W0 + t * BK, K, tid);
    }
    cp_commit();                       // 没有可搬的也提交一个空组
  };
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) load(s);

  // ldmatrix.x4 里本线程给哪一行的地址（相对一个 16×16 的小块）
  // !ref lanes +1
  const int a_row = lane % 16, a_col = lane / 16 * 8;
  const int b_row = lane % 8 + lane / 16 * 8, b_col = lane / 8 % 2 * 8;

  // !ref loop
  for (int t = 0; t < T; ++t) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    load(t + STAGES - 1);
    const __nv_bfloat16* As = smem[t % STAGES][0];
    const __nv_bfloat16* Ws = smem[t % STAGES][1];
    const int ra = warp % WARPS_M * WM, rb = warp / WARPS_M * WN;
#pragma unroll
    for (int k = 0; k < BK; k += 16) {
      uint32_t a[MT][4], b[NT][2];
#pragma unroll
      // !ref lda +2
      for (int i = 0; i < MT; ++i)
        ldmatrix_x4(&a[i][0], &a[i][1], &a[i][2], &a[i][3],
                    As + swz(ra + i * 16 + a_row, k + a_col));
#pragma unroll
      // !ref ldb +2
      for (int j = 0; j < NT; j += 2)
        ldmatrix_x4(&b[j][0], &b[j][1], &b[j + 1][0], &b[j + 1][1],
                    Ws + swz(rb + j * 8 + b_row, k + b_col));
#pragma unroll
      for (int i = 0; i < MT; ++i)
#pragma unroll
        // !ref mma
        for (int j = 0; j < NT; ++j) mma_16816(acc[i][j], a[i], b[j]);
    }
  }

  // !ref store +8
  const int g = lane / 4, q = lane % 4;
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      __nv_bfloat16* c = C + (size_t)(row0 + i * 16 + g) * N + col0 + j * 8 + q * 2;
      *(__nv_bfloat162*)c = __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
      *(__nv_bfloat162*)(c + (size_t)8 * N) = __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
    }
}
// launch：bf16_gemm_kernel<<<dim3(N / BN, M / BM), THREADS, 0, stream>>>(M, N, K, A, W, C);
```

**说明**：

- [共享内存](#smem)放三段，每段一份 A、一份 W，按 128 字节对齐。
- [累加器](#acc)每线程 64 个：4×4 个小块，每块 4 个。
- [行列位置](#warppos)：warp 的编号决定它管 block 里的哪一块 64×32。
- [报地址的行和列](#lanes)就是第四章的两张表：A 是 `lane % 16` 行；W 的 lane 8–15 报的是 k = 8，所以列和行的算法不同。
- [每一轮](#loop)的等待、同步、发下一段，和上一篇的五步一样。
- [装 A](#lda) 4 条、[装 W](#ldb) 2 条，每条装两个小块；[算](#mma) 16 条，4×4 个小块各一条。
- [写回](#store)按 C 的分布：每个线程在每个小块里写两处，每处 2 个 BF16。

为了突出 Tensor Core 的部分，这一版要求 $$M$$、$$N$$ 是 128 的倍数，$$K$$ 是 32 的倍数。其他形状照[上一篇的办法](/gemm-from-naive-to-tiled.html#八v6形状不是整数倍)补 0、跳过越界的写。

### 3. 拿 lane 13 走一遍

取左上角的 block，warp 3，lane 13，第 0 段的前 16 个 $$k$$。warp 3 在第 1 行第 1 列，管 $$C$$ 的第 64–127 行、第 32–63 列。

![warp 3 的 lane 13 报出的地址，和它拿到的数](/img/in-post/tensor-core-gemm-from-mma-to-bf16-gemm-lane-walk.svg)

**报地址**：装 A 的第一个小块，报第 $$64 + 13 = 77$$ 行、k = 0。装 W，报第 $$32 + 5 = 37$$ 行、k = 8。

**拿到**：$$g = 3$$、$$t = 1$$，A 是第 $$64 + 3 = 67$$ 行和第 75 行，k 是 2、3、10、11。W 是第 $$32 + 3 = 35$$ 行，k 一样。

**负责的输出**：第一条 `mma` 之后，lane 13 手里是 $$C$$ 第 67、75 行，第 34、35 列。

它手里只有第 35 列的 W，却要负责第 34 列的输出。这正是第二章的玩具例子：缺的数在别的线程那里，由 Tensor Core 凑齐。

### 4. 看编译结果

NVCC 13.2.0 编出来，每个线程 123 个寄存器，没有溢出。分配时进到 128，256 个线程用掉 32768 个，一个 SM 正好放 2 个 block。共享内存 $$2 \times 48 = 96$$ KiB，也放得下。

循环一轮 103 条指令：32 条 `mma`，12 条 `ldmatrix`，4 条 `cp.async`，其余是算地址和控制。按顺序看，编译器还做了一件源码里没写的事：

| 顺序 | 指令 | 做什么 |
|---:|---|---|
| 1 | 等待、同步、4 条 `cp.async` | 发下一段 |
| 2 | 6 条 `ldmatrix` | 装前 16 个 k |
| 3 | 15 条 `mma` | 算前 16 个 k |
| 4 | 6 条 `ldmatrix`，中间夹着最后 1 条 `mma` | 前一半还在算，就开始装后 16 个 k |
| 5 | 16 条 `mma` | 算后 16 个 k |

Table: 一轮循环在 SASS 里的指令顺序

第 2 步和第 3 步之间 `mma` 要等数据到齐。一个 SM 上有 16 个 warp，每个调度器 4 个，一个在等，另外三个可以算。

再核对流水够不够深。一个 block 单独算一段是 $$8 \times 32 \times 8 / 4 = 512$$ 个周期，两段在路上，提前了 1024 个周期发出，比显存空载时约 850 个周期的延迟长。两个 block 抢同一组 Tensor Core 时，一段要 1024 个周期，余量更大。

### 5. 测试

host 侧的函数检查类型和形状，再启动 kernel：

<details markdown="1"><summary>展开 host 侧的函数与 load_inline（约 45 行）</summary>

```cpp title="bf16_bind.cu：检查输入并启动 kernel"
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

at::Tensor bf16_gemm(at::Tensor A, at::Tensor W) {
  TORCH_CHECK(A.is_cuda() && W.device() == A.device(), "inputs must be on the same GPU");
  // 少了这一条，FP16 的输入会被悄悄当成 BF16
  TORCH_CHECK(A.scalar_type() == at::kBFloat16 && W.scalar_type() == at::kBFloat16, "BF16 only");
  TORCH_CHECK(A.dim() == 2 && W.dim() == 2 && A.size(1) == W.size(1), "shape mismatch");
  TORCH_CHECK(A.is_contiguous() && W.is_contiguous(), "need contiguous row-major inputs");
  TORCH_CHECK((uintptr_t)A.data_ptr() % 16 == 0 && (uintptr_t)W.data_ptr() % 16 == 0,
              "need 16-byte alignment");
  const int M = A.size(0), N = W.size(0), K = A.size(1);
  TORCH_CHECK(M > 0 && N > 0 && M % BM == 0 && N % BN == 0 && K % BK == 0, "bad shape");
  const c10::cuda::CUDAGuard guard(A.device());
  auto C = at::empty({M, N}, A.options());
  bf16_gemm_kernel<<<dim3(N / BN, M / BM), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      M, N, K, static_cast<const __nv_bfloat16*>(A.data_ptr()),
      static_cast<const __nv_bfloat16*>(W.data_ptr()), static_cast<__nv_bfloat16*>(C.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return C;
}
```

```python title="build.py：load_inline 编译"
import torch
from torch.utils.cpp_extension import load_inline

ext = load_inline(
    name="bf16_gemm_ext",
    cpp_sources="at::Tensor bf16_gemm(at::Tensor A, at::Tensor W);",
    cuda_sources=open("bf16_gemm.cu").read() + open("bf16_bind.cu").read(),
    functions=["bf16_gemm"],
    extra_cuda_cflags=["-O3", "-arch=sm_80", "-Xptxas", "-v"],
    verbose=True,
)
```

</details>

```python title="和 torch.matmul 对照，再算 TFLOPS"
M = N = K = 4096
A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
W = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)

torch.testing.assert_close(ext.bf16_gemm(A, W), A @ W.T, rtol=1.6e-2, atol=1e-2)

for name, fn in [("ours", lambda: ext.bf16_gemm(A, W)), ("cublas", lambda: A @ W.T)]:
    ms = bench(fn)
    print(f"{name:7s} {ms:6.3f} ms {2 * M * N * K / (ms * 1e-3) / 1e12:6.1f} TFLOPS")
```

`bench` 还是[《访存合并与 elementwise kernel》里的那个](/memory-coalescing-and-elementwise-kernels.html#5-host-侧-launch-与-load_inline-测试)。随机输入测不出摆错位置以外的问题，但摆错一个寄存器，整个结果都会不对，这个断言一定会失败。

容差看输出有多大。4096 个标准正态的乘积相加，典型大小是 64，而 BF16 只有 8 位有效数字，64 到 128 之间相邻两个数差 0.5。两边累加的先后不同，舍入后可能差一格，相对误差不到 1%，`rtol=1.6e-2` 就是给它留的。`atol` 管的是真值接近 0 的少数元素。

结果不对时，换一个更好查的输入：$$A$$ 取单位阵，$$C$$ 就应该逐个等于 $$W^T$$，不用容差。哪一格的数串到了别处，一眼就能看出是哪个 lane 摆错了。

```python title="用单位阵检查摆放"
eye = torch.eye(4096, device="cuda", dtype=torch.bfloat16)
assert torch.equal(ext.bf16_gemm(eye, W), W.T)
```

## 七、离 cuBLAS 还差什么

这个 kernel 估计能到峰值的 60–80%，也就是 190–250 TFLOPS。cuBLAS 在这个形状上一般是 85–95%（都是经验值，不是本文实测）。前面算过的账已经指出差在哪里。

### 1. warp tile 加大到 64×64

共享内存是最紧的一级，读加写要用满。一个 warp 改管 64×64，每走 16 个 $$k$$ 装 8 条 `ldmatrix`，做 32 条 `mma`，每次乘加从共享内存读的字节少三分之一。

累加器多一倍，寄存器会不会放不下？编译一遍就知道：每个线程 226 个。但 128×128 的 block 只要 4 个 warp，128 个线程：

| warp tile | 线程数 | 每线程寄存器 | 每 SM 几个 block | 每 SM 几个 warp | 共享内存读 |
|---|---:|---:|---:|---:|---:|
| 64×32（本篇） | 256 | 123 | 2 | 16 | 75% |
| 64×64 | 128 | 226 | 2 | 8 | 50% |

Table: 两种 warp tile 的对比（寄存器来自编译结果，最后一列是推算）

还是 2 个 block。warp 少了一半，但第二章引的实测说明 8 个 warp 就能喂满 Tensor Core，前提是每个 warp 总有几条互不依赖的 `mma`，这里有 32 条。代码只要改 `THREADS` 和 `WARPS_N` 两个数。

### 2. 流水再深一点

850 个周期是显存空载时的延迟。216 个 block 一起读，排队之后会更长，两段提前量就可能不够。放 4 到 5 段，共享内存要 64 到 80 KiB，超过 48 KiB，得[动态申请](/row-wise-reduction-shared-memory.html#2-声明静态动态与超过-48-kb)。

共享内存到寄存器这一段也能错开：算第 $$k$$ 步的 `mma` 时，先把下一步的 `ldmatrix` 发出去，`mma` 就不用等装载。前面的编译结果里，编译器在一段之内已经替我们错开了一次，跨段的要自己写。代价是寄存器里同时放两份 A、B 的 fragment。

### 3. 写回凑成整条

现在每个线程每次写 4 字节，一个 quad 连起来是 16 字节，一个 warp 的一条写指令覆盖 8 行、每行 16 字节。显存按 32 字节的 sector 写，只有一半是有用的。先经共享内存重排，凑满整条再写，还能顺便把 bias、激活一起做了。$$C$$ 只写一遍，影响不大。

### 4. 让相邻的 block 更容易共用

第五章的账假设 216 个 block 步调一致。硬件按编号发 block，一行 32 个，形状是扁的：7 条 A、32 条 W。换成更方的一片，比如 15×15，同时用到的就只有 30 条，W 也不用每一波重读。CUTLASS 的 `ThreadblockSwizzle` 就是改 block 编号到 tile 的对应关系，[《Triton》](/triton-block-level-programming.html)那一篇会推一遍。

四处里前两处值得先做，都只改参数。每一处到底占多少，要用 [ncu](/kernel-profiling-from-lower-bound-to-ncu.html) 看过再说：共享内存看 bank 冲突和占用，流水看 warp 停在哪种等待上，block 顺序看 L2 命中率。

> [!NOTE] 为什么生产里很少自己写
> 普通的 BF16 矩阵乘直接调 cuBLAS。自己写的理由是它不提供的组合：每个 token 走不同权重、权重是 4 位、算完 $$QK^T$$ 要在寄存器里接着做 softmax。那时要改的也只是外围，fragment、`ldmatrix`、swizzle 这一套都一样。

## 八、本文小结

### 1. 执行全貌回顾

一个 block 算 128×128 的一块 $$C$$，数据从显存到累加器走这条路：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：BF16 GEMM 的一个 block：数据经过的每一级，和每一级靠什么跟上
flowchart TB
    HBM["<b>显存：A、W</b><br/>每个 block 要读 2 MiB，全部加起来 2 GiB"]
    L2["<b>L2</b><br/>• 同一行共用一条 A，同一列共用一条 W<br/>• 显存只读约 184 MiB（第五章）"]
    SM["<b>共享内存：三段轮转，48 KiB</b><br/>• 一段在算，两段在路上<br/>• 按 swizzle 摆放，8 行落在 8 组 bank（第四章）"]
    REG["<b>寄存器：fragment</b><br/>• A 的 8 个数、W 的 4 个数<br/>• 32 个线程合起来才是一个操作数（第三章）"]
    ACC["<b>寄存器：累加器</b><br/>每线程 64 个 FP32，沿整个 K 累加"]
    C["<b>显存：C</b><br/>转成 BF16 写一次"]
    HBM -->|"第一个来读的 block"| L2
    L2 -->|"cp.async，每段 16 KiB"| SM
    SM -->|"每 16 个 k：6 条 ldmatrix"| REG
    REG -->|"每 16 个 k：16 条 mma"| ACC
    ACC -->|"最后"| C
```

| 对象 | 谁写、何时产生 | 存在哪里 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| A、W 的一段 | 每轮由 256 个线程用 `cp.async` 搬进来 | 共享内存，三段轮流用 | 隔 3 轮被覆盖 | 整个 block，等齐之后 |
| A、W 的 fragment | 每 16 个 $$k$$ 由 `ldmatrix` 装 | 寄存器 | 一批 `mma` 用完就覆盖 | 本线程；`mma` 执行时 Tensor Core 读全部 32 个线程的 |
| 累加器 | kernel 开头清零，每条 `mma` 累加 | 寄存器，每线程 64 个 | 整个 $$K$$ 循环 | 本线程；一个 16×8 的小块分在 32 个线程里 |
| 被共用的 A、W 条带 | 第一个来读的 block 带进来 | L2 | 到被别的数据挤掉 | 所有 block |

Table: BF16 GEMM 里各对象的产生者、存放位置、寿命与可见范围

### 2. 要点回顾

- **一条 `mma`**：整个 warp 合作，`m16n8k16` 是 2048 次乘加，占 Tensor Core 8 个周期。
- **fragment 是硬件规定的**：$$g = \text{lane} / 4$$ 决定行，$$t = \text{lane} \% 4$$ 决定列。摆错不会报错，只会算出另一个矩阵的积。
- **两个好用的性质**：一行在同一个 quad 手里；输出能直接当下一条的 A。
- **`ldmatrix`**：每个线程报一行的地址，拿到的是另外几行的数。和普通读比，主要省的是地址寄存器。
- **swizzle**：不加的话每次装载要 4 倍的趟数，Tensor Core 最多忙三分之一的时间。
- **算快了，瓶颈就往外移**：同样 128×128 的 tile，各读各的要 1.07 毫秒，靠 L2 复用才回到 0.44 毫秒以内。
- **共享内存最紧**：64×32 的 warp tile 只算读就用掉 75%，64×64 是 50%。

### 3. 速查表

| 量 | 公式 | 本篇的取值 |
|---|---|---:|
| 一条 `mma` 的乘加 | $$m \cdot n \cdot k$$ | 2048 |
| 占 Tensor Core | 乘加数 ÷ 256 | 8 个周期 |
| 计算时间 | $$2MNK / 312$$ TFLOPS | 0.44 ms |
| 各读各的 | $$MNK(1/BM + 1/BN) \times 2$$ B | 2 GiB，1.07 ms |
| 共享内存 | 段数 × $$(BM + BN) \cdot BK \times 2$$ B | 48 KiB |
| 每 16 个 $$k$$ 的装载 | $$WM/16 + WN/16$$ 条 `ldmatrix.x4` | 6 条 |
| 每 16 个 $$k$$ 的计算 | $$(WM/16)(WN/8)$$ 条 `mma` | 16 条 |

Table: BF16 GEMM 的公式与本篇的取值（A100；WM、WN 是一个 warp 管的行数和列数）

| 指令 | 作用 | 注意 |
|---|---|---|
| `mma.sync…m16n8k16` | 16×16 乘 16×8，累加进 16×8 | 32 个线程一起执行，操作数按 fragment 摆 |
| `ldmatrix…x4` | 装 4 个 8×8 的 16 位矩阵 | 每线程报一行，地址 16 字节对齐 |
| `ldmatrix…x4.trans` | 同上，每个 8×8 转置 | B 按 $$K \times N$$ 存时用 |

Table: Tensor Core 指令速查（Ampere）

到这里，Ampere 上的 kernel 是完整的，能编译、能对答案。但搬数据、报地址、错开 bank、等齐，每一步都是 256 个线程在做，它们同时还要发 `mma`。[《Tensor Core GEMM（下）——Hopper 与 CUTLASS》](/tensor-core-gemm-hopper-and-cutlass.html)接着看：算力再翻一倍，这些活线程就干不过来了，Hopper 把它们交给了硬件；CUTLASS 又把本篇写死的每个数字变成了参数。

## 九、自测

1. lane 22 在 `m16n8k16` 的 A 里拿哪些元素，在 C 里负责哪些？

   <details markdown="1"><summary>答案</summary>

   $$g = 5$$，$$t = 2$$。A 是第 5 行和第 13 行的列 4、5、12、13；C 是第 5 行和第 13 行的列 4、5。

   </details>

2. 装 A 的 `ldmatrix.x4` 里，lane 22 报的是哪一行的地址？

   <details markdown="1"><summary>答案</summary>

   第 $$22 \% 16 = 6$$ 行、第 $$22 / 16 \times 8 = 8$$ 列。它报的是第 6 行，拿到的是第 5 行和第 13 行。

   </details>

3. 权重按 $$K \times N$$ 存放，忘了用 `.trans`，会报错吗？

   <details markdown="1"><summary>答案</summary>

   不会。每个 8×8 小矩阵都少转置一次，`mma` 照常执行，算出来的是另一个矩阵的积。只有和参考结果对照才能发现。

   </details>

4. 每段改成 64 个 $$k$$，一行 128 字节，分成 8 块。不加 swizzle 时，`ldmatrix` 读一个 8×8 要几趟？第四章的异或公式还够用吗？

   <details markdown="1"><summary>答案</summary>

   行跨度正好是 128 字节，8 行的同一块全在同一个 bank 组，要 8 趟。原来的公式只异或 $$\lfloor r/2 \rfloor \bmod 4$$，8 行里只有 4 种块号，还剩 2 路冲突。要改成块号异或 $$r \bmod 8$$。

   </details>

5. 128×128 的 tile，BF16，每个 block 各读各的，对显存的算术强度是多少？为什么它低于 A100 的拐点 156，仍然可能接近峰值？

   <details markdown="1"><summary>答案</summary>

   $$BM \cdot BN / (BM + BN) = 64$$ FLOP/byte。低于 156 说的是每个 block 都从显存读的情形。实际上同时在跑的 block 共用 A 和 W 的条带，重复的读由 L2 挡住，显存流量从 2 GiB 降到约 216 MiB，有效的强度约 600。

   </details>

6. 把 `ldmatrix` 换成普通读，本篇的 kernel 会先在哪里出问题？

   <details markdown="1"><summary>答案</summary>

   寄存器。编译结果是 158 个，超过 128，一个 SM 只放得下 1 个 block。发射的空位还够，平均每条 `mma` 配 4.4 条别的指令；bank 冲突和 `ldmatrix` 一样，加了 swizzle 就没有。

   </details>

[^q0]: 换掉最里面一层：从共享内存装进寄存器，改用 `ldmatrix`；乘加改用 `mma`；累加器从「每个线程 8×8 个输出」变成「每个 warp 64×32 个，按硬件规定分给 32 个线程」；写回按同样的规定算行列。外面两层，一个 block 管 128×128、沿 $$K$$ 分段三段轮转，都不变，只是共享内存里的摆放加了 swizzle（[第六章](#1-三层-tile)）。
[^q1]: 因为 `mma` 把一个 warp 全部 32 个线程的寄存器合起来当操作数，每个线程只有一小份，自己凑不齐一次乘加要的数。硬件按固定的位置取数，摆错就算出别的结果，也不报错（[第二章](#2-数据分在-32-个线程手里)、[第三章](#三fragment每个线程拿哪几个数)）。`ldmatrix` 让每个线程只报一行的地址，由硬件按这个分布发数，一条装满一个 A；换成普通读，同一个 kernel 的寄存器从 123 涨到 158，一个 SM 只放得下一个 block（[第四章](#3-和普通读比好在哪)）。
[^q2]: 1.07 毫秒算的是 1024 个 block 各自从显存读 2 MiB。实际上同时在跑的 216 个 block 只涉及 7 条 A、32 条 W，步调接近时，第一个 block 把数据带进 L2，其他的从 L2 读。按这个模型，显存流量从 2 GiB 降到约 216 MiB，0.11 毫秒就够。L2 的带宽用掉三分之二，最紧的变成共享内存（[第五章](#五先算下界4096-bf16-最快-044-毫秒)）。
