---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（07）：GEMM——从 naive 到分块"
subtitle: "GEMM from Naive to Tiled: Reaching the Compute Ceiling on CUDA Cores"
tags: [CUDA, Triton, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-09
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 PyTorch v2.14.0、CUTLASS v4.7.1 发布于本文日期之后。

前面写过的 kernel，每个元素读进来只算一两次，时间几乎都花在搬数据上，带宽用到八九成就到头了。矩阵乘不一样。

两个 4096×4096 的 FP32 矩阵相乘，要做 1374 亿次浮点运算，而三个矩阵加起来只有 192 MiB。算得多、搬得少，时间本该由算力决定：A100 上约 7 毫秒。可是照着公式直接写一个 kernel，要几百毫秒，算力只用到百分之几。

慢的原因是同一个数被反复读。$$A$$ 的每个元素要和 $$B$$ 的一整行相乘，直接写就要从显存读 4096 次。这一篇做的事只有一件：**让每个数读进来之后，在离计算单元近的地方多用几次。** 先在共享内存里用，再在寄存器里用。核心问题是：

> **一个 4096³ 的 FP32 GEMM，直接写要读多少字节，按 128×128 分块之后要读多少？[^q0]**

> **分块之后，为什么还要让每个线程一次算 8×8 个输出？[^q1]**

> **共享内存和寄存器都用上了，和 cuBLAS 还差在哪里？[^q2]**

## 一、总览

### 1. 本篇的主线

本篇写六个版本，每一版解决上一版剩下的问题。第二章先算出目标：7 毫秒，和 cuBLAS 大概在什么位置。第三到第八章是六个版本，从每个线程算一个输出开始，到能处理任意行数为止。第九章讲 tile 该取多大，第十章把各版放在一起，看离上限还有多远。第十一章讲一种特殊形状：$$M$$ 很小，GPU 填不满。第十二章接进 PyTorch 测试。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先算下界，再逐版解决上一版的瓶颈，然后看 tile 大小、差距和小 M 的情形
flowchart TB
    C2["<b>先算下界（第二章）</b><br/>• 4096³ FP32 最快 7.0 ms<br/>• cuBLAS 在什么位置"]
    subgraph VER["六个版本（第三到八章）"]
        direction TB
        C3["<b>v1：每线程一个输出（第三章）</b><br/>• 要读 512 GiB<br/>• 缓存只能救回一部分"]
        C4["<b>v2：搬进共享内存（第四章）</b><br/>• 一个 block 算一块 C<br/>• 读取量降到 16 GiB"]
        C5["<b>v3：每线程 8×8 个输出（第五章）</b><br/>• 读 16 个数，做 64 次乘加<br/>• tile 可以做到 128×128"]
        C6["<b>v4：换存放方式（第六章）</b><br/>• A 转置，读出来马上用完<br/>• 全局读合成 16 字节"]
        C7["<b>v5：边搬边算（第七章）</b><br/>• cp.async 不经过寄存器<br/>• 三段轮转"]
        C8["<b>v6：处理边界（第八章）</b><br/>行数、列数、K 不是整数倍"]
        C3 -->|"同一个数反复从显存读"| C4
        C4 -->|"共享内存带宽不够，tile 也做不大"| C5
        C5 -->|"寄存器不够用"| C6
        C6 -->|"搬数据时计算单元空着"| C7
        C7 -->|"真实形状不整除"| C8
    end
    subgraph SHP["尺寸、差距与形状（第九到十一章）"]
        direction TB
        C9["<b>tile 取多大（第九章）</b><br/>• 四个约束<br/>• 最后一波填不满"]
        C10["<b>各版本对照（第十章）</b><br/>• 在 Roofline 上的位置<br/>• 离 cuBLAS 还差什么"]
        C11["<b>M 很小时（第十一章）</b><br/>• split-K、stream-K<br/>• GEMV 只受带宽限制"]
        C9 -->|"参数定了，能到多少"| C10
        C10 -->|"换一种形状就不成立"| C11
    end
    C12["<b>实践：接到 PyTorch（第十二章）</b><br/>• 编译、对照 torch.matmul<br/>• 算 TFLOPS"]
    C2 -->|"有了目标，从最直接的写法开始"| C3
    C8 -->|"参数为什么这样取"| C9
    C11 -->|"跑起来验证"| C12
    classDef base fill:#e3f2fd,stroke:#1565c0
    classDef ver fill:#fff3e0,stroke:#b45309
    classDef shape fill:#e8f5e9,stroke:#2e7d32
    class C2,C12 base
    class C3,C4,C5,C6,C7,C8 ver
    class C9,C10,C11 shape
```

**说明**：

- **先算下界**：算力决定 7.0 毫秒，读写三个矩阵只要 0.1 毫秒（[第二章](#二先算下界4096-最快-7-毫秒)）。
- **v1**：每次乘加配两次读，一共 512 GiB。缓存挡住了大部分显存流量，但请求一次也没少（[第三章](#三v1每个线程算一个输出)）。
- **v2**：把 $$A$$、$$B$$ 的一小块搬进共享内存，一个 block 的线程反复用（[第四章](#四v2把一块矩阵搬进共享内存)）。
- **v3**：每个线程算 8×8 个输出，从共享内存读一次的数用 8 次。256 个线程就能负责 128×128 的一块（[第五章](#五v3每个线程算-88-个输出)）。
- **v4**：$$A$$ 转置存放，读进寄存器的数马上用完，不用占着等（[第六章](#六v4换存放方式省寄存器)）。
- **v5**：搬下一段和算这一段同时进行（[第七章](#七v5边搬边算)）。
- **v6**：多出来的部分读成 0，算完不写回（[第八章](#八v6形状不是整数倍)）。
- **tile 取多大**：读取量、寄存器、共享内存互相牵制，128×128 是平衡点（[第九章](#九tile-取多大)）。
- **各版本对照**：六版放在一起，再看和 cuBLAS 之间剩下的差距（[第十章](#十各版本对照)）。
- **M 很小时**：block 不够填满 GPU，要沿 $$K$$ 切；$$M = 1$$ 时只受带宽限制（[第十一章](#十一m-很小时)）。
- **实践**：六个 kernel 编进 PyTorch，和 `torch.matmul` 对照（[第十二章](#十二实践接到-pytorch)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 先算下界：4096³ 最快 7 毫秒 | 要算多少、至少搬多少<br/>cuBLAS 与 `torch.matmul` 的路径 |
| 三 | v1：每个线程算一个输出 | 代码<br/>512 GiB 怎么来<br/>缓存为什么救不了它 |
| 四 | v2：把一块矩阵搬进共享内存 | 分块后的读取量<br/>代码<br/>两个天花板 |
| 五 | v3：每个线程算 8×8 个输出 | 外积<br/>代码与线程 37 的例子<br/>128 个寄存器怎么定的 |
| 六 | v4：换存放方式，省寄存器 | 编译器合并了哪些读<br/>A 转置、16 字节全局读 |
| 七 | v5：边搬边算 | `cp.async`<br/>三段轮转<br/>代码与组数验算 |
| 八 | v6：形状不是整数倍 | 补 0 与跳过写<br/>16 字节的限制 |
| 九 | tile 取多大 | 四个约束<br/>最后一波填不满 |
| 十 | 各版本对照 | Roofline<br/>离 cuBLAS 还差什么<br/>换成 Tensor Core 会怎样 |
| 十一 | M 很小时 | split-K<br/>stream-K<br/>GEMV |
| 十二 | 实践：接到 PyTorch | 编译、正确性、TFLOPS |
| 十三 | 本文小结 | 执行全貌<br/>要点与速查表 |
| 十四 | 自测 | 6 道题 |

Table: 本文的章节安排

### 2. 记号

$$C = A \cdot B$$，$$A$$ 是 $$M \times K$$，$$B$$ 是 $$K \times N$$，$$C$$ 是 $$M \times N$$。三个矩阵都按行存放、FP32，$$M = N = K = 4096$$。**tile** 指一个 block 负责的那一小块 $$C$$，大小是 $$BM \times BN$$；沿 $$K$$ 方向每次处理 $$BK$$ 个，叫一段。

硬件按 A100：FP32 峰值 19.5 TFLOPS，显存 2.0 TB/s，108 个 SM，共享内存每个 SM 每周期 128 字节。

全篇只用 CUDA Core 做 FP32 乘法，不用 Tensor Core。分块、寄存器复用、边搬边算，在 FP32 上最容易看清楚，换成 Tensor Core 时结构不变，那是[下一篇](/tensor-core-gemm-from-mma-to-bf16-gemm.html)的内容。

本文没有 GPU 实测数据。时间和占峰值的百分比是推算或估计，会写明；寄存器数和指令条数来自 NVCC 13.2.0（`-O3 -arch=sm_80`）的实际编译结果。

## 二、先算下界：4096³ 最快 7 毫秒

### 1. 要算多少，至少要搬多少

$$C$$ 的每个元素是 $$K$$ 个乘积的和，算 $$K$$ 次乘加，每次 2 FLOP：

$$
2 \cdot M \cdot N \cdot K = 2 \times 4096^3 \approx 1.374 \times 10^{11} = 137.4\ \text{GFLOP}
$$

数据至少要搬一遍：读 $$A$$、读 $$B$$、写 $$C$$，每个 $$4096^2 \times 4$$ 字节 = 64 MiB，一共 192 MiB ≈ 201 MB。两边各要多久：

| | 工作量 | 速度 | 时间 |
|---|---:|---:|---:|
| 计算 | 137.4 GFLOP | 19.5 TFLOPS | **7.0 ms** |
| 搬数据 | 201 MB | 2.0 TB/s | 0.1 ms |

Table: 4096³ FP32 GEMM 在 A100 上的两个下界

算的时间是搬的 70 倍，所以理想情况下它受算力限制（compute-bound）。用[算术强度](/gpu-architecture-and-roofline.html#1-算术强度)说是同一件事：137.4 GFLOP ÷ 201 MB ≈ 683 FLOP/byte，远高于 A100 FP32 的拐点 10。

7.0 毫秒的前提是每个数只从显存读一次。做不到这一点，下面几章的版本就会慢下来。

### 2. 比较对象：cuBLAS

`torch.matmul` 算两个 FP32 矩阵，最后调用的是 cuBLAS 的 `cublasSgemm`。它是闭源的，这个形状上一般能到峰值的 85–95%，约 7.4–8.3 毫秒（经验值，不是本文实测）。后面各版都和它比。

从 `torch.matmul` 到 `cublasSgemm` 经过这几步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：两个二维 FP32 张量的 torch.matmul 到 cublasSgemm 的调用路径（PyTorch v2.14.0）
flowchart TB
    MM["<b>torch.matmul(A, B)</b><br/>两个二维张量，转给 at::mm"]
    IMPL["<b>addmm_out_cuda_impl</b><br/>• mm 以 beta = 0、alpha = 1 调用它<br/>• native/cuda/Blas.cpp"]
    LT{"能走 cuBLASLt 吗？<br/>要求 beta = 1，且有能融合的 bias"}
    LTL["<b>launchGemmAndBiasCublasLt</b><br/>bias 和激活在写回 C 时一起算"]
    GC["<b>launchGemmCublas</b><br/>调用 at::cuda::blas::gemm"]
    SG["<b>cublasSgemm</b><br/>按列存放的接口，交换 A、B 传入"]
    MM --> IMPL --> LT
    LT -->|"能：比如带一维 bias 的 addmm"| LTL
    LTL -->|"失败：禁用这条路，重来一次"| IMPL
    LT -->|"不能：matmul 走这里"| GC --> SG
```

决定走哪条路的代码：

```cpp title="Blas.cpp：先试 cuBLASLt，不行再走 cuBLAS（v2.14.0，节选）"
// aten/src/ATen/native/cuda/Blas.cpp，addmm_out_cuda_impl
  disable_addmm_cuda_lt = disable_addmm_cuda_lt || !isInputCompliesAddmmCudaLt(result, self, mat1, mat2, beta, alpha, activation);
  // ...
  // The Lt path
  if (!disable_addmm_cuda_lt) {
    // ...
          lt_success = launchGemmAndBiasCublasLt<scalar_t>(args, use_bias_ptr_lt ? std::make_optional(self) : std::nullopt, alpha, activation);
    // ...
    if (!lt_success) {
    // lt path failed; recurse but disable lt path
      return addmm_out_cuda_impl(result, self, mat1, mat2, beta, alpha, activation, true);
    }
    // end Lt path
  } else {
    // No Lt, we use a GEMM instead
    // ...
          launchGemmCublas<scalar_t>(args, alpha, beta);
```

**说明**：

- **按行存放怎么交给按列存放的接口**：cuBLAS 沿用 Fortran 的习惯，按列存放；PyTorch 按行。$$C = AB$$ 等价于 $$C^T = B^T A^T$$，而一个按行存的矩阵，当成按列来读正好是它的转置。所以交换两个操作数传进去就行，不用真的转置数据。
- **TF32 开关**：默认按真正的 FP32 算。打开 `torch.backends.cuda.matmul.allow_tf32`，或者 `torch.set_float32_matmul_precision("high")` 之后，cuBLAS 会把输入截成 TF32，交给 Tensor Core 算。快 8 倍（156 TFLOPS），但尾数只剩 10 位。拿它当对照答案时，要确认开关是关的。

## 三、v1：每个线程算一个输出

### 1. 代码

最直接的写法：$$M \times N$$ 个输出，每个线程负责一个，沿 $$K$$ 累加。

```cpp title="v1：每个线程算一个输出"
__global__ void sgemm_v1(int M, int N, int K,
                         const float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M || col >= N) return;
  float acc = 0.f;
  for (int k = 0; k < K; ++k)
    acc += A[(size_t)row * K + k] * B[(size_t)k * N + col];
  C[(size_t)row * N + col] = acc;
}
// block (32, 8)，grid ((N + 31) / 32, (M + 7) / 8)
```

`threadIdx.x` 对应列，这样一个 warp 的 32 个线程在同一个 $$k$$ 上读到的是：

![v1 中一个 warp 在某个 k 上读到的 A、B 元素](/img/in-post/gemm-from-naive-to-tiled-v1-warp-reads.svg)

**说明**：

- 读 $$A$$：32 个线程的行号相同，读同一个地址，只取一个 32 字节的 sector，发给所有线程。
- 读 $$B$$：32 个连续的 float，正好 128 字节，合并成一次请求。
- 反过来把 `threadIdx.x` 对应到行，32 个线程读 $$A$$ 的 32 行，地址隔 16 KB，每个线程各占一个 sector，带宽只用到 1/8（[访问模式与效率表](/memory-coalescing-and-elementwise-kernels.html#2-访问模式与效率表)）。

### 2. 一共读了多少

每次乘加要读 $$A$$、$$B$$ 各一个数，$$4096^3$$ 次乘加：

$$
2 \times 4096^3 \times 4\ \text{B} = 512\ \text{GiB}
$$

最少只要 192 MiB，它多读了 2700 多倍。这些数如果都从显存来，要 $$550\ \text{GB} \div 2.0\ \text{TB/s} \approx 275$$ 毫秒，是 7.0 毫秒的 40 倍。算术强度是 2 FLOP ÷ 8 字节 = 0.25，在拐点 10 左边很远。

### 3. 缓存为什么救不了它

实际没有 275 毫秒那么糟，缓存会挡住很多重复的读：

- 一个 warp 内，$$A$$ 只取一次、$$B$$ 合并成一次；
- 一个 32×8 的 block 里，8 个 warp 在同一个 $$k$$ 上读的是 $$B$$ 的同一段，后到的能命中 L1；
- 相邻的 block 读同样的 $$A$$ 的行、$$B$$ 的列，能命中 40 MB 的 L2。

但缓存只减少到显存的流量，请求一条没少。一个 warp 每走一个 $$k$$ 发两条读，取 1 + 4 = 5 个 sector，160 字节，做 32 次乘加。全部加起来：

$$
\frac{4096^3}{32} \times 160\ \text{B} \approx 344\ \text{GB}
$$

$$B$$ 有 64 MiB，SM 里的 L1 装不下，同一个 SM 上的几个 block 走到的 $$k$$ 也不一样，所以大部分请求会落到 L2。L2 的带宽是每秒几 TB，344 GB 也要几十毫秒，仍是 7.0 毫秒的好几倍。

再加上等待。每个线程只有一条累加链，算下一步之前要等两个数读回来，延迟只能靠多放 warp 去盖。所以 v1 估计只到峰值的 1–3%，几百毫秒。

**缓存能省显存流量，省不掉读的次数。** 要让计算单元忙起来，一个数读进来之后就要用很多次。

## 四、v2：把一块矩阵搬进共享内存

### 1. 分块之后，每个数用多少次

把 $$C$$ 切成 $$BM \times BN$$ 的 tile，一个 block 负责一个。算这个 tile 需要 $$A$$ 的 $$BM$$ 行、$$B$$ 的 $$BN$$ 列。整条放不下，就沿 $$K$$ 切成一段一段，每段 $$BK$$ 个：

![分块：A 条带、B 条带与 C tile](/img/in-post/gemm-from-naive-to-tiled-tiling.svg)

深色的 t 是第 t 段。每一段做四件事：

1. 把 $$A$$ 的 $$BM \times BK$$ 小块、$$B$$ 的 $$BK \times BN$$ 小块搬进共享内存，记作 `As`、`Bs`；
2. `__syncthreads()`，等大家都搬完；
3. 每个输出做 $$BK$$ 次乘加，数都从 `As`、`Bs` 取；
4. 再 `__syncthreads()`，等大家都算完，下一段才能覆盖。

缩小到 2×2 的 tile，用真实数字走一遍：

{% include anim.html name="gemm-from-naive-to-tiled-smem-tiles" title="一个 block 沿 K 分段载入 As、Bs 并累加的逐步演示（缩小为 BM = BN = BK = 2、K = 4）" %}

**$$A$$ 的一个数搬进来一次，被 $$BN$$ 个输出用到；$$B$$ 的一个数被 $$BM$$ 个输出用到。** 所以从显存读的个数是：

$$
\frac{M}{BM} \cdot \frac{N}{BN} \cdot (BM + BN) \cdot K = MNK \left( \frac{1}{BN} + \frac{1}{BM} \right)
$$

v1 是 $$2MNK$$。取 $$BM = BN$$，读取量就减少 $$BM$$ 倍。代入几个尺寸：

| BM = BN | 从显存读 | 比 v1 少 | 算术强度（FLOP/byte） | 只搬数据要 |
|---:|---:|---:|---:|---:|
| 16 | 32 GiB | 16 倍 | 4 | 17.2 ms |
| 32 | 16 GiB | 32 倍 | 8 | 8.6 ms |
| 64 | 8 GiB | 64 倍 | 16 | 4.3 ms |
| 128 | 4 GiB | 128 倍 | 32 | 2.1 ms |

Table: tile 大小与 4096³ FP32 GEMM 的读取量

拿最后一列和 7.0 毫秒比：32×32 搬数据就要 8.6 毫秒，比算还久；64×64 是 4.3 毫秒，够了，但访存效率差一点就会超；**128×128 只要 2.1 毫秒，有 3 倍余量**。所以 FP32 的 tile 一般取 128。

表里没有 $$BK$$，因为它在公式里消掉了。它只决定一次搬多少、多久同步一次。

> [!NOTE] Java 经验参照：循环分块
> 在 CPU 上用 `double[][]` 写三重循环矩阵乘，把 i、j、k 三个循环各切成小块，让一块 A 和一块 B 在 cache 里反复用完再换下一块，做的就是这里的分块，上面的读取量公式原样适用。
>
> 对不上的地方是谁管这块快的存储。CPU cache 由硬件自动装入和淘汰，块切大了只是命中率下降。共享内存要自己写搬运代码，自己用 `__syncthreads()` 保证写完再读；容量超了，编译或启动就会失败，而且只有同一个 block 的线程能看见。

### 2. 代码

v2 还是每个线程一个输出，只是数从共享内存取。tile 取 32×32，正好 1024 个线程：

```cpp title="v2：tile 搬进共享内存，仍是每线程一个输出"
// 要求 M、N、K 都是 32 的倍数
template <int T>                       // T = 32：tile 是 T×T，block 是 T×T 个线程
__global__ void sgemm_v2(int M, int N, int K,
                         const float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C) {
  __shared__ float As[T][T];           // As[m][k]
  __shared__ float Bs[T][T];           // Bs[k][n]
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int row = blockIdx.y * T + ty;
  const int col = blockIdx.x * T + tx;

  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += T) {
    // !ref v2-load +1
    As[ty][tx] = A[(size_t)row * K + k0 + tx];
    Bs[ty][tx] = B[(size_t)(k0 + ty) * N + col];
    // !ref v2-sync1
    __syncthreads();
    // !ref v2-fma +2
#pragma unroll
    for (int kk = 0; kk < T; ++kk)
      acc += As[ty][kk] * Bs[kk][tx];
    // !ref v2-sync2
    __syncthreads();
  }
  C[(size_t)row * N + col] = acc;
}
// block (32, 32)，grid (N / 32, M / 32)
```

**说明**：

- [每个线程搬 A、B 各一个数](#v2-load)，1024 个线程正好搬满两块。一个 warp 读的是连续 32 个，都能合并。
- [第一次同步](#v2-sync1)之后，所有线程都能看到完整的 `As` 和 `Bs`。
- [计算](#v2-fma)只读共享内存。`As[ty][kk]` 对整个 warp 是同一个地址；`Bs[kk][tx]` 是连续 32 个，落在 32 个不同的 bank，都不冲突。
- [第二次同步](#v2-sync2)不能省：有的线程还没读完，别的线程就把下一段写进来，读到的就是错的。

### 3. 两个天花板

**第一个：tile 做不大。** 一个线程一个输出，$$BM \times BN$$ 就是线程数，而一个 block 最多 1024 个线程，所以 tile 最大 32×32。上一节算过，它搬数据就要 8.6 毫秒。

**第二个：共享内存的带宽不够。** 一个 SM 有 64 个 FP32 单元，一条 warp 级的乘加指令（FFMA）用 32 个，所以每周期最多做 2 条。共享内存每周期给 128 字节，也就是一个 warp 一趟、每线程 4 字节。按代码的字面算，一条 FFMA 要读 $$A$$ 一趟、$$B$$ 一趟：

![FFMA 需要的共享内存趟数与每周期能给的趟数](/img/in-post/gemm-from-naive-to-tiled-smem-wavefront.svg)

每周期 2 条 FFMA 需要 4 趟，共享内存只给 1 趟，最多到峰值的 **25%**。

编译器会帮一点忙。`As[ty][kk]` 沿 `kk` 是连续的，循环展开之后，NVCC 把 4 次 4 字节的读合成 1 次 16 字节的读，32 个 `kk` 只剩 8 条读 $$A$$ 的指令，读 $$B$$ 的还是 32 条。32 条 FFMA 配 40 趟，上限提高到 **40%**。还是不够。

再算上每段两次同步，v2 估计到峰值的 15–30%。从显存读的量从 512 GiB 降到了 16 GiB，瓶颈挪到了共享内存。

两个天花板是同一个原因：**每个数从共享内存读出来，只用一次就扔了。** 解决办法也和刚才一样，再往里一层，让它在寄存器里多用几次。

## 五、v3：每个线程算 8×8 个输出

### 1. 读 16 个数，做 64 次乘加

让一个线程负责 $$C$$ 的一个 $$TM \times TN$$ 小块。每个 $$k$$，它读 $$A$$ 的 $$TM$$ 个数和 $$B$$ 的 $$TN$$ 个数，两两相乘，加到 $$TM \times TN$$ 个累加器上。这叫**外积**：

![一个线程的外积累加：每个 k 读一列 a、一行 b，加到 acc 上](/img/in-post/gemm-from-naive-to-tiled-outer-product.svg)

看 `acc` 左上角那个数：$$k = 0$$ 时是 $$1 \times 2 = 2$$，$$k = 1$$ 时加上 $$2 \times 1$$，变成 4。读进来的每个 a 用了 3 次，每个 b 用了 2 次。

取 $$TM = TN = 8$$，每个 $$k$$ 读 16 个数、做 64 次乘加。v2 做 64 次要读 128 个。**从共享内存读的数少了 8 倍。**

线程也省下来了。128×128 的 tile，每个线程 8×8，只要 $$16 \times 16 = 256$$ 个线程，第一个天花板也没了。

### 2. 代码

```cpp title="v3：128×128 的 tile，每线程 8×8 个输出"
constexpr int BM = 128, BN = 128, BK = 8;     // 一个 block 的 tile
constexpr int TM = 8, TN = 8;                 // 一个线程算 8×8 个输出
constexpr int NT = (BM / TM) * (BN / TN);     // 256 个线程

// 要求 M、N 是 128 的倍数，K 是 8 的倍数
__global__ void __launch_bounds__(NT, 2)
sgemm_v3(int M, int N, int K,
         const float* __restrict__ A,
         const float* __restrict__ B,
         float* __restrict__ C) {
  __shared__ float As[BM][BK];                // As[m][k]
  __shared__ float Bs[BK][BN];                // Bs[k][n]

  // !ref v3-tmtn +2
  const int tid = threadIdx.x;
  const int tm = tid / (BN / TN);             // 0..15，负责 tile 的第 tm*8 行起的 8 行
  const int tn = tid % (BN / TN);             // 0..15，负责第 tn*8 列起的 8 列
  const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;

  float acc[TM][TN] = {};
  for (int k0 = 0; k0 < K; k0 += BK) {
    // !ref v3-load +7
#pragma unroll
    for (int i = 0; i < BM * BK / NT; ++i) {  // A 的 1024 个数，每线程搬 4 个
      const int idx = tid + i * NT, r = idx / BK, c = idx % BK;
      As[r][c] = A[(size_t)(row0 + r) * K + k0 + c];
    }
#pragma unroll
    for (int i = 0; i < BK * BN / NT; ++i) {  // B 的 1024 个数，同样每线程 4 个
      const int idx = tid + i * NT, r = idx / BN, c = idx % BN;
      Bs[r][c] = B[(size_t)(k0 + r) * N + col0 + c];
    }
    __syncthreads();

    // !ref v3-kk +1
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      // !ref v3-read +5
      float a[TM], b[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) a[i] = As[tm * TM + i][kk];
#pragma unroll
      for (int j = 0; j < TN; ++j) b[j] = Bs[kk][tn * TN + j];
      // !ref v3-outer +4
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] += a[i] * b[j];
    }
    __syncthreads();
  }
  // !ref v3-write +4
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j)
      C[(size_t)(row0 + tm * TM + i) * N + col0 + tn * TN + j] = acc[i][j];
}
// block 256，grid (N / 128, M / 128)
```

**说明**：

- [线程编号拆成 `tm` 和 `tn`](#v3-tmtn)：256 个线程排成 16×16，`tm` 管行，`tn` 管列。
- [搬数据](#v3-load)和线程负责哪块 $$C$$ 没有关系，只求把 1024 个数平均分给 256 个线程，每人 4 个。
- [读](#v3-read)自己那 8 行 $$A$$、8 列 $$B$$，[做外积](#v3-outer)。
- [最后写回](#v3-write)自己的 64 个输出。整个过程 $$C$$ 只写这一次。
- `__launch_bounds__(NT, 2)` 告诉编译器：256 个线程一个 block，每个 SM 至少要放得下 2 个。它决定寄存器最多用多少，[后面](#4-寄存器128-个是怎么定的)讲。

256 个线程在 tile 上的位置：

![256 个线程在 128×128 C tile 上的铺法](/img/in-post/gemm-from-naive-to-tiled-thread-layout.svg)

一个 warp 是连续的 32 个编号，也就是 2 个 `tm`、16 个 `tn`，管 16 行 × 128 列。后面判断会不会撞 bank，都看这张图。

### 3. 拿线程 37 走一遍

编号 37：`tm = 37 / 16 = 2`，`tn = 37 % 16 = 5`。它负责 $$C$$ 的第 16–23 行、第 40–47 列。

**搬**：$$A$$ 的 4 个数，`idx` 是 37、293、549、805，除以 8 得到位置 (4, 5)、(36, 5)、(68, 5)、(100, 5)。$$B$$ 的 4 个数除以 128，位置是 (0, 37)、(2, 37)、(4, 37)、(6, 37)。

**算**：每个 $$k$$，读 `As` 的第 16–23 行、`Bs` 的第 40–47 列。

![线程 37 搬的数与算的数：搬进来的 8 个，和它要读的不是同一批](/img/in-post/gemm-from-naive-to-tiled-thread-walk.svg)

橙色的一个都不在蓝色里。线程 37 要用的数，全是别的线程搬进来的，所以搬完必须 `__syncthreads()`。

### 4. 寄存器：128 个是怎么定的

一个线程要留 64 个累加器，再加读进来的 $$a$$、$$b$$、地址和循环变量。不加限制时，NVCC 用了 130 个寄存器。

一个 SM 有 65536 个寄存器，除以线程数就知道能放几个 block：

$$
\left\lfloor \frac{65536}{256 \times 128} \right\rfloor = 2
$$

每线程 128 个，正好放 2 个 block；用到 130 个（分配时进到 136），就只能放 1 个。`__launch_bounds__(256, 2)` 要的是 2 个，所以编译器把寄存器压到 128，放不下的几个溢出到显存：编译日志里是 28 字节的 spill。这几个数在每段开头读回一次，一段有 512 条 FFMA，影响不大，但说明寄存器已经用到头了。

2 个 block 是 16 个 warp，占用率只有 25%。对前几篇的 kernel 这太低了，那里靠很多 warp 轮流干活来盖住读显存的等待。v3 不一样，每个 warp 手里有 64 条互不依赖的 FFMA，算完一条接着下一条，不用换 warp。**占用率只是盖住等待的一种办法，不是目标。** 拿它去换寄存器里的复用，划得来。

### 5. 共享内存还紧不紧

一个 warp 每走一个 $$k$$，64 条 FFMA，按每周期 2 条要 32 个周期。这 32 个周期里共享内存能给 32 趟。需要几趟，看 NVCC 编出来的代码：

| 读什么 | 每个 k 的指令 | 每条几趟 | 每个 k 的趟数 |
|---|---:|---:|---:|
| `As`，每条 16 字节 | 2 | 2 | 4 |
| `Bs`，每条 16 字节 | 2 | 4 | 8 |

Table: v3 里一个 warp 每个 k 占用共享内存的趟数（指令数来自编译结果，趟数按 bank 推算）

一共 12 趟，32 个周期绰绰有余。共享内存不再是瓶颈。

**说明**：

- 源码写的是一次读一个 float，编译器合成了 16 字节一次。
- 读 `As` 要 2 趟：一个 warp 里有两个 `tm`，它们读的地址隔 8 行 × 8 个 = 64 个 float，除以 32 余数相同，落在同一组 bank 上。
- 读 `Bs` 要 4 趟：相邻的 `tn` 隔 8 个 float，`tn` 和 `tn + 4` 隔 32 个，撞在一起，16 个地址分成 4 组。理想是 2 趟，[第十章](#2-离-cublas-还差什么)讲怎么错开。

从显存读的量也按 128×128 算，降到 4 GiB。两个天花板都没了，v3 估计能到峰值的 40–60%。

## 六、v4：换存放方式，省寄存器

### 1. 逐行读 A，会把用不上的数也占在寄存器里

v3 的编译器做了一件聪明事，也带来一个麻烦。`As[m][k]` 按行存放，同一行里 $$k$$ 是连续的，所以它一条指令读 4 个 $$k$$。但外积一次只算一个 $$k$$：

![算 k = 0 的外积时，A 原样存放与转置存放各要读进哪些数](/img/in-post/gemm-from-naive-to-tiled-as-layout.svg)

算 $$k = 0$$ 要 8 行各一个数。原样存放时，8 条读指令把 $$k = 1, 2, 3$$ 的 24 个数也带了进来，用到之前一直占着寄存器。

**转置存放**：`As[k][m]`，同一个 $$k$$ 的 8 个数挨在一起，2 条 16 字节的读正好取完，算完就扔。`Bs[k][n]` 本来就是这样，不用动。

代价在写入。从显存一次读来的是同一行的 4 个 $$k$$，要拆开，写到 `As` 的 4 行里去。每个数只写一次，之后要被读 16 次（16 个 `tn` 各读一次），所以把麻烦放在写的一边。

### 2. 从显存一次读 16 字节

v3 每个线程搬 $$A$$ 的 4 个数，隔 32 行一个，编译器合不起来，是 4 条独立的读；$$B$$ 也是 4 条。换一种分法：每个线程搬**连续**的 4 个，一条指令就够。

256 个线程 × 4 个 = 1024 个，还是正好一块。要求是首地址按 16 字节对齐：`cudaMalloc` 给的地址和 PyTorch 分配的张量都满足，再要求 $$K$$、$$N$$ 是 4 的倍数，每一行的起点就也对齐了。

### 3. 改了哪几处

结构和 v3 一样，只有四处不同。先看表，再看代码：

| 位置 | v3 | v4 |
|---|---|---|
| `As` 的声明 | `As[BM][BK]` | `As[BK][BM]`，16 字节对齐 |
| 从显存搬 | 每线程 8 条 4 字节的读 | 每线程 2 条 16 字节的读，A 拆成 4 次写 |
| 从共享内存读 | 逐个读，由编译器合并 | 直接写成 16 字节 |
| 写回 C | 64 次 4 字节 | 16 次 16 字节 |

Table: v4 相对 v3 的改动

```cpp title="v4：A 转置存放，读写都用 16 字节"
// 相对 v3：A 转置存放；全局和共享内存的读都改成 float4；C 也按 float4 写
// 另外要求 A、B、C 的首地址按 16 字节对齐
__global__ void __launch_bounds__(NT, 2)
sgemm_v4(int M, int N, int K,
         const float* __restrict__ A,
         const float* __restrict__ B,
         float* __restrict__ C) {
  // !ref v4-decl
  __shared__ __align__(16) float As[BK][BM];  // 转置：As[k][m]
  __shared__ __align__(16) float Bs[BK][BN];

  const int tid = threadIdx.x;
  const int tm = tid / (BN / TN), tn = tid % (BN / TN);
  const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;

  float acc[TM][TN] = {};
  for (int k0 = 0; k0 < K; k0 += BK) {
    // !ref v4-loada +4
    {                                         // A：256 个 float4，每线程 1 个
      const int r = tid / (BK / 4), c = tid % (BK / 4) * 4;
      const float4 v = *(const float4*)&A[(size_t)(row0 + r) * K + k0 + c];
      As[c][r] = v.x; As[c + 1][r] = v.y; As[c + 2][r] = v.z; As[c + 3][r] = v.w;
    }
    // !ref v4-loadb +3
    {                                         // B：也是 256 个 float4
      const int r = tid / (BN / 4), c = tid % (BN / 4) * 4;
      *(float4*)&Bs[r][c] = *(const float4*)&B[(size_t)(k0 + r) * N + col0 + c];
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      // !ref v4-read +7
      float a[TM], b[TN];
#pragma unroll
      for (int i = 0; i < 8; i += 4) {        // TM = TN = 8，A、B 各两条 16 字节的读
        const float4 u = *(const float4*)&As[kk][tm * TM + i];
        const float4 w = *(const float4*)&Bs[kk][tn * TN + i];
        a[i] = u.x; a[i + 1] = u.y; a[i + 2] = u.z; a[i + 3] = u.w;
        b[i] = w.x; b[i + 1] = w.y; b[i + 2] = w.z; b[i + 3] = w.w;
      }
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] += a[i] * b[j];
    }
    __syncthreads();
  }
  // !ref v4-write +6
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    float* c = C + (size_t)(row0 + tm * TM + i) * N + col0 + tn * TN;
#pragma unroll
    for (int j = 0; j < TN; j += 4)
      *(float4*)(c + j) = make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);
  }
}
```

**说明**：

- 线程 37 这时搬的是：$$A$$ 的第 18 行、$$k$$ 从 4 到 7（[`r = 37 / 2`，`c = 37 % 2 * 4`](#v4-loada)），写进 `As[4..7][18]`；$$B$$ 的第 1 行、第 20–23 列（[同一个算法](#v4-loadb)）。
- [读 `As`](#v4-read) 时，一个 warp 只有两个 `tm`，地址隔 8 个 float，不再撞 bank。
- 拆开写 `As` 时有 2 路冲突（两组线程的地址隔 4 × 128 个 float），但每段只写 4 条，影响很小。要消掉就把声明改成 `As[BK][BM + 4]`，错开 16 个 bank，行宽仍是 4 的倍数。

### 4. 效果

| | v3 | v4 |
|---|---:|---:|
| 每段从显存读的指令 | 8 | 2 |
| 每个 $$k$$ 占用共享内存的趟数 | 12 | 10 |
| 寄存器 / 溢出 | 128 / 28 字节 | 127 / 0 |

Table: v3 与 v4 的编译结果对比（NVCC 13.2.0，`-O3 -arch=sm_80`）

不加限制时，v3 要 130 个寄存器，v4 只要 119 个，所以压到 128 也不用溢出。加上从显存搬的指令少了 4 倍，估计能到峰值的 55–70%。

> [!NOTE] 不能转置时的另一种办法
> 只想消掉 bank 冲突、不在乎读几个，可以加 padding：声明成 `As[BM][BK + 1]`，两个 `tm` 隔 8 × 9 = 72 个 float，错开 8 个 bank。但行宽是 9，首地址不再对齐，不能一次读 16 字节。

## 七、v5：边搬边算

### 1. 搬数据的时候，计算单元空着

v4 每一段都是先搬、等齐、再算、再等齐。搬一段要等显存一个来回，约 850 个周期；算一段是 8 个 warp × 512 条 FFMA，按每周期 2 条要 2048 个周期。如果 SM 上只有这一个 block：

![v4 串行与 v5 流水的时间线，按推算的周期数等比例画](/img/in-post/gemm-from-naive-to-tiled-pipeline-timeline.svg)

FMA 单元最多忙 71% 的时间。SM 上有 2 个 block 时，一个在搬、另一个可以算，能互相补一些，但它们会不会错开，由不得我们。

更好的办法是一个 block 自己就做到边搬边算：**算这一段的时候，下一段已经在路上。**

### 2. cp.async：直接从显存搬到共享内存

要做到这一点，搬数据不能挡住计算。Ampere（sm_80）加了一条指令 `cp.async`：从显存直接拷到共享内存，不经过寄存器，发出去立刻返回，线程接着干别的。CUDA C++ 里没有对应的函数，要用内联汇编写：

```cpp title="cp.async 的三个包装函数"
// 从全局内存异步拷 bytes 字节到共享内存，不足 16 字节的部分补 0（bytes 取 0 到 16）
__device__ __forceinline__ void cp_async(void* dst, const void* src, int bytes = 16) {
  const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
```

**说明**：

- **发出**：每次拷 16 字节，两边的地址都要按 16 字节对齐。`.cg` 的意思是只在 L2 缓存、跳过 L1，适合这种搬进来就不再重读的数据；它只支持 16 字节一次（`.ca` 还支持 4 和 8 字节）。第三个数是实际拷多少，不足的补 0，[第八章](#八v6形状不是整数倍)会用到。格式见 [PTX 文档的 cp.async 一节](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。
- **打包**：`commit_group` 把这个线程前面发出的拷贝归成一组。
- **等待**：`wait_group N` 一直等到没完成的组不超过 N 个。`N = 0` 就是全部等完。
- 这里等的只是**本线程**发出的拷贝。要读别的线程搬来的数，还得再加一次 `__syncthreads()`。

> [!NOTE] Ampere 之前怎么边搬边算
> 数据必须先进寄存器再写共享内存，所以分成三步：算第 t 段之前，先把第 t+1 段读进一组临时寄存器（读指令发出去就返回，不用等）；算完第 t 段，再把寄存器里的数写进**另一套**共享内存；同步一次，两套交换。这叫双缓冲。
>
> 好处和 `cp.async` 一样，搬的时间藏在计算后面，每段只同步一次。代价是多占一组寄存器，本篇的配置里是 8 个，而寄存器正是最紧的。

### 3. 三段轮转

算第 t 段的时候搬后面的段，就不能写在同一块地方。共享内存里放 $$S$$ 块，轮流用。取 $$S = 3$$：一块在算，两块在路上。每一轮做五件事：

1. 等第 t 段到齐：`wait_group(S - 2)`，也就是允许 1 组还没完成；
2. `__syncthreads()`：所有线程的第 t 段都到了，而且第 t−1 段都算完了；
3. 第 t−1 段那块空出来了，把第 t+2 段搬进去；
4. 提交一组；
5. 算第 t 段。

{% include anim.html name="gemm-from-naive-to-tiled-cp-async-ring" title="三段轮转逐轮发出、等待、计算的演示（K 方向一共 5 段）" %}

同一个过程写成表：

| 轮次 | 第 0 块 | 第 1 块 | 第 2 块 | 这一轮新发出 |
|---|---|---|---|---|
| 开始前 | 段 0，在途 | 段 1，在途 | 空 | 段 0、段 1 |
| t = 0 | **段 0，在算** | 段 1，在途 | 段 2，在途 | 段 2 |
| t = 1 | 段 3，在途 | **段 1，在算** | 段 2，在途 | 段 3 |
| t = 2 | 段 3，在途 | 段 4，在途 | **段 2，在算** | 段 4 |
| t = 3 | **段 3，在算** | 段 4，在途 | 空 | 没有了，提交一个空组 |
| t = 4 | 空 | **段 4，在算** | 空 | 同上 |

Table: 三段轮转的逐轮状态（K 方向 5 段）

规律是：第 t 段在第 `t % 3` 块。每段只同步一次，v4 要两次。

共享内存用量是 $$S \cdot (BM + BN) \cdot BK \cdot 4$$ 字节。本篇的配置是 $$3 \times 256 \times 8 \times 4 = 24$$ KB。把 $$BK$$ 加大到 32，就要 96 KB，超过默认的 48 KB，要先[单独申请](/row-wise-reduction-shared-memory.html#2-声明静态动态与超过-48-kb)。

### 4. 代码

和 v4 不同的是搬数据和循环开头。外积、写回都没变：

```cpp title="v5：cp.async 三段轮转"
constexpr int STAGES = 3;                     // 共享内存里放几段

// 要求同 v4；launch 时给 STAGES * (BM + BN) * BK * 4 = 24 KB 动态共享内存
__global__ void __launch_bounds__(NT, 2)
sgemm_v5(int M, int N, int K,
         const float* __restrict__ A,
         const float* __restrict__ B,
         float* __restrict__ C) {
  // !ref v5-decl +2
  extern __shared__ __align__(16) float smem[];
  float* const As = smem;                     // STAGES 段，每段 As[m][k]
  float* const Bs = smem + STAGES * BM * BK;  // STAGES 段，每段 Bs[k][n]

  const int tid = threadIdx.x;
  const int tm = tid / (BN / TN), tn = tid % (BN / TN);
  const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
  const int tiles = K / BK;                   // 沿 K 一共几段

  // !ref v5-load +11
  auto load = [&](int t) {                    // 发出第 t 段的拷贝，立刻返回
    const int s = t % STAGES, k0 = t * BK;
    {
      const int r = tid / (BK / 4), c = tid % (BK / 4) * 4;
      cp_async(&As[(s * BM + r) * BK + c], &A[(size_t)(row0 + r) * K + k0 + c]);
    }
    {
      const int r = tid / (BN / 4), c = tid % (BN / 4) * 4;
      cp_async(&Bs[(s * BK + r) * BN + c], &B[(size_t)(k0 + r) * N + col0 + c]);
    }
  };

  // !ref v5-prologue +3
  for (int t = 0; t < STAGES - 1; ++t) {
    if (t < tiles) load(t);
    cp_commit();
  }

  float acc[TM][TN] = {};
  for (int t = 0; t < tiles; ++t) {
    // !ref v5-wait
    cp_wait<STAGES - 2>();
    // !ref v5-sync
    __syncthreads();
    // !ref v5-next +1
    if (t + STAGES - 1 < tiles) load(t + STAGES - 1);
    cp_commit();                              // 没有拷贝也提交一个空组

    const float* as = As + t % STAGES * BM * BK;
    const float* bs = Bs + t % STAGES * BK * BN;
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float a[TM], b[TN];
      // !ref v5-reada +2
#pragma unroll
      for (int i = 0; i < TM; ++i)            // A 原样存放，又回到逐行读
        a[i] = as[(tm * TM + i) * BK + kk];
#pragma unroll
      for (int j = 0; j < TN; j += 4) {
        const float4 w = *(const float4*)&bs[kk * BN + tn * TN + j];
        b[j] = w.x; b[j + 1] = w.y; b[j + 2] = w.z; b[j + 3] = w.w;
      }
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] += a[i] * b[j];
    }
  }
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = row0 + tm * TM + i;
    float* c = C + (size_t)row * N + col0 + tn * TN;
#pragma unroll
    for (int j = 0; j < TN; j += 4)
      *(float4*)(c + j) = make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);
  }
}
// 24 KB 不到 48 KB，不用申请，launch 时写在第三个参数里：
// sgemm_v5<<<dim3(N / 128, M / 128), 256, 3 * 256 * 8 * 4, stream>>>(M, N, K, A, B, C);
```

**说明**：

- [三块 `As` 和三块 `Bs`](#v5-decl) 放在同一片动态共享内存里，自己算偏移。
- [`load(t)`](#v5-load) 发出第 t 段的两条拷贝，每条 16 字节。
- [开始前](#v5-prologue)先发两段，各成一组。
- [等](#v5-wait)、[同步](#v5-sync)、[发下一段](#v5-next)，就是上一节的五步。

组数对不对，验算一下。进入第 t 轮时，一共提交过 2 + t 组，对应第 0 到第 t+1 段。`wait_group 1` 允许最后一组（第 t+1 段）还没完成，所以第 t 段一定到了。最后几轮没有拷贝可发，也要提交一个空组。否则组数少了，`wait_group 1` 放过的就是正要用的那一段。

编译结果是 126 个寄存器，没有溢出。`cp.async` 不经过寄存器，三段轮转没有多占。

### 5. A 为什么又回到原样存放

`cp.async` 把 16 字节原样拷过去，中途不能拆开，所以 v4 的转置用不了。有三种选择：

- **原样存放（v5 用的）**：读 `As` 又有 2 路冲突，和 v3 一样每个 $$k$$ 一共 12 趟，32 个周期里还有富余。寄存器也没有溢出，因为搬数据不再占寄存器。
- **A 走寄存器、B 走 `cp.async`**：A 照 v4 那样转置，但要多占寄存器。
- **让调用方传进来的 A 就是转置的**：最省事，前提是数据本来就这样存。

第三种并不少见。`nn.Linear` 算的是 $$X W^T$$，权重 $$W$$ 按行存成 $$[N, K]$$，所以它要转置的是 $$B$$ 而不是 $$A$$。cuBLAS 和 CUTLASS 给两个矩阵各自转不转置的四种组合分别准备了 kernel，因为最合适的存放方式不一样。

> [!NOTE] padding 在这里不管用
> `cp.async` 的目标地址要 16 字节对齐，行宽只能是 4 的倍数。行宽取 12，两个 `tm` 隔 8 × 12 = 96 个 float，除以 32 还是余 0，照样撞在一起。取 4 的任何倍数都一样。

v5 估计能到峰值的 70–80%。它没有少读一个字节，省的是等待。

## 八、v6：形状不是整数倍

前面都要求 $$M$$、$$N$$ 是 128 的倍数，$$K$$ 是 8 的倍数。真实的 $$M$$ 是 batch 乘序列长度，几乎从来不是。处理办法是假装矩阵补到了整数倍，补的部分全是 0。拿 $$M = 300$$、$$N = 200$$、$$K = 20$$ 看：

![M = 300、N = 200、K = 20 补齐到 384 × 256 × 24](/img/in-post/gemm-from-naive-to-tiled-boundary.svg)

（图里 $$K$$ 方向放大了 10 倍，不然 20 到 24 那一条看不出来。）

**说明**：

- 开 $$\lceil 300/128 \rceil \times \lceil 200/128 \rceil = 3 \times 2$$ 个 block，$$K$$ 方向走 $$\lceil 20/8 \rceil = 3$$ 段。
- **搬的时候**，越界的部分不读显存，直接在共享内存里填 0。0 乘任何数都是 0，不影响累加。
- **写的时候**，越界的输出跳过。右下角那个 block（第 2 行第 1 列）负责第 256–383 行、第 128–255 列，其中只有 44 行 × 72 列有效。

相对 v5 只改三处：

```cpp title="v6：相对 v5 的改动"
  const int tiles = (K + BK - 1) / BK;        // 段数向上取整

  // load(t) 里：越界的 16 字节不读显存，填 0
  {
    const int r = tid / (BK / 4), c = tid % (BK / 4) * 4;
    const bool in = row0 + r < M && k0 + c < K;
    cp_async(&As[(s * BM + r) * BK + c], &A[(size_t)(row0 + r) * K + k0 + c], in ? 16 : 0);
  }
  {
    const int r = tid / (BN / 4), c = tid % (BN / 4) * 4;
    const bool in = k0 + r < K && col0 + c < N;
    cp_async(&Bs[(s * BK + r) * BN + c], &B[(size_t)(k0 + r) * N + col0 + c], in ? 16 : 0);
  }

  // 写回时：越界的输出不写
      if (row < M && col0 + tn * TN + j < N)
        *(float4*)(c + j) = make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);

// grid 也向上取整：dim3((N + 127) / 128, (M + 127) / 128)
```

$$M$$ 现在可以是任意数。**$$K$$ 和 $$N$$ 仍然要是 4 的倍数**，否则矩阵的每一行不是都从 16 字节对齐的地址开始，`cp.async` 不能用。遇到这种形状有两个选择：

- **退回标量读**：慢，但什么形状都能算；
- **host 侧先补齐**：把矩阵拷一份，补到 tile 的整数倍，kernel 里一个判断都不用。多一次拷贝和一些显存。量化 GEMM 常这么做，因为权重只要离线补一次。

边界判断的代价不大。只有最边上一圈 block 会算到补的 0，4096 这样的大矩阵几乎看不出来，小矩阵会明显一些。CUTLASS 的做法是整除和不整除各编一个 kernel，整除的那个完全没有判断。非整除的形状怎么测，见[《测试与 benchmark——证明一个 kernel 又对又快》](/testing-and-benchmarking-a-kernel.html#5-边界清单)。

## 九、tile 取多大

### 1. 四个约束

128×128、每段 8 个、每线程 8×8，这几个数不是随便取的。它们受四件事牵制：

- **读显存**：tile 越大，读得越少（[第四章](#1-分块之后每个数用多少次)）。FP32 至少要 64，128 有余量。
- **寄存器**：每线程算得越多，从共享内存读得越少，但累加器也越多。
- **共享内存**：$$S \cdot (BM + BN) \cdot BK \cdot 4$$ 字节，一个 SM 最多 164 KB。
- **每个 SM 放几个 block**：由上面两项决定。

把 v5 换成几组参数重新编译，寄存器用编译器给的实际数：

| tile（BM×BN×BK） | 每线程 | 线程数 | 寄存器 | 共享内存 | 每 SM 几个 block | 只搬数据要 |
|---|---|---:|---:|---:|---:|---:|
| 64×64×16 | 4×4 | 256 | 64 | 24 KB | 4 | 4.3 ms |
| 128×64×8 | 8×4 | 256 | 90 | 18 KB | 2 | 3.2 ms |
| **128×128×8** | **8×8** | **256** | **126** | **24 KB** | **2** | **2.1 ms** |
| 128×128×16 | 8×8 | 256 | 143 | 48 KB | 1 | 2.1 ms |
| 128×128×16 | 4×8 | 512 | 87 | 48 KB | 1 | 2.1 ms |
| 128×256×8 | 8×16 | 256 | 255 | 36 KB | 1 | 1.6 ms |

Table: v5 换几组参数的编译结果（NVCC 13.2.0；除加粗的一行外，都没有用 `__launch_bounds__` 限制寄存器）

**说明**：

- **128×64 省不下 block**：寄存器少了 1/4，还是只够放 2 个，显存却多读一半。
- **每线程从 8×8 减到 4×8**：寄存器从 143 降到 87。但线程翻倍，一个 SM 还是 16 个 warp，占用率没有变。代价是每个输出要从共享内存读的数从 $$1/8 + 1/8 = 0.25$$ 变成 $$1/4 + 1/8 = 0.375$$，多了一半。
- **更宽的 128×256**：寄存器到了上限 255，一个 SM 只有 8 个 warp，同步时一起停下，没有别的 warp 补上。这么大的 tile 在 Tensor Core 上常见，那里一个 warp 一条指令干的活更多，也更怕读显存。

> [!NOTE] ncu 报告占用率 25%，要不要改
> 先别动。按[《怎样剖析一个 kernel》的判断顺序](/kernel-profiling-from-lower-bound-to-ncu.html#2-回答核心问题occupancy-25long-scoreboard-60)，大 tile 的 GEMM 占用率本来就只有 25%，是有意的，直接看等待有没有藏在计算后面。真的要加 warp，前面那张表里减小每线程分块只是把寄存器换成了线程，没有多出 warp 来。

### 2. 最后一波填不满

4096² 的 $$C$$ 切成 $$32 \times 32 = 1024$$ 个 block。108 个 SM 各放 2 个，一次能跑 216 个：

![1024 个 block 在 216 个槽位上分 5 波](/img/in-post/gemm-from-naive-to-tiled-waves.svg)

一共 $$1024 / 216 = 4.74$$ 波，却要花 5 波的时间，效率 $$4.74 / 5 = 94.8\%$$。最后一波空着 56 个位置。这叫**波次量化**（wave quantization）。

它随形状跳动，同一个 kernel，换个大小就不一样：

| M = N | block 数 | 波数 | 效率 |
|---:|---:|---:|---:|
| 3456 | 729 | 3.375 → 4 | 84.4% |
| 4096 | 1024 | 4.74 → 5 | 94.8% |
| 4608 | 1296 | 6 | 100% |

Table: 128×128 的 tile 在三种形状上的波次效率（A100，每 SM 2 个 block）

所以 cuBLAS 对相近的几个形状，效率也会忽高忽低。它内部有一套规则，按形状在几种 tile 里挑。

> [!NOTE] 这个算法偏悲观
> 它假设每个 block 的时间固定，不管旁边有没有别的 block。计算受限时，最后一波里单独占着一个 SM 的 block 会跑得更快，实际损失比表里小。

## 十、各版本对照

### 1. 六版各解决了什么

| 版本 | 改了什么 | 从显存读 | 每段同步 | 剩下的瓶颈 | 估计占峰值 |
|---|---|---:|---:|---|---:|
| v1 | 每线程一个输出 | 512 GiB | — | 读的请求太多，等 L2 和显存 | 1–3% |
| v2 | 32×32 的块搬进共享内存 | 16 GiB | 2 | 共享内存带宽，上限 40% | 15–30% |
| v3 | 每线程 8×8 个输出，tile 128×128 | 4 GiB | 2 | 搬和算轮流等，寄存器溢出 | 40–60% |
| v4 | A 转置，16 字节读写 | 4 GiB | 2 | 搬和算轮流等 | 55–70% |
| v5 | `cp.async`，边搬边算 | 4 GiB | 1 | 几处小损失，见下一节 | 70–80% |
| v6 | 边界补 0、跳过越界的写 | 同上 | 1 | 大矩阵上和 v5 差不多 | 同 v5 |
| cuBLAS | | 未公开 | — | | 85–95% |
| 下界 | 每个数只读一次 | 128 MiB | — | 算力 | 100%，7.0 ms |

Table: 六个版本的改动、瓶颈与估计的性能（A100，4096³ FP32；百分比是经验估计，非实测）

放到 Roofline 上看：

![各版 SGEMM 在 A100 FP32 Roofline 上的位置](/img/in-post/gemm-from-naive-to-tiled-roofline.svg)

v1 到 v3 一直向右走，v3 跨过了拐点。之后横坐标不再变，v4、v5 只是往上靠近屋顶。**分块决定能不能摆脱带宽限制，边搬边算决定能离峰值多近。**

### 2. 离 cuBLAS 还差什么

v5 和 cuBLAS 之间估计还有 10 到 20 个百分点。不在共享内存，前面算过那里还有富余。能指出来的有四处：

**1、读 `Bs` 多用了一倍的趟数。** 一个 warp 里 16 个 `tn`，每条 16 字节，一共 256 字节，理想是 2 趟，现在要 4 趟。每个线程的 8 列改成不相邻的两段 4 列，就能错开：

![Bs 读取的 bank 分布：8 列连续与拆成两段 4 列](/img/in-post/gemm-from-naive-to-tiled-bs-banks.svg)

写回 $$C$$ 的列号也要跟着拆。另一种办法是对共享内存的地址做 [swizzle](/row-wise-reduction-shared-memory.html#6-错开-bankpadding-与-swizzle)，线程负责的列不变，下一篇会用。每个 $$k$$ 的趟数从 12 降到 8。共享内存本来不是瓶颈，省下的是每条读多等的几个周期。

**2、写回 $$C$$ 不够连续。** 每个线程写 8 行、每行 32 字节。cuBLAS 这类库会先把累加器经共享内存重排，凑成整条 128 字节再写，顺便把 $$\alpha$$、$$\beta$$、bias、激活一起算掉。$$C$$ 只有 64 MiB，写一遍 33 µs，占 7 毫秒的 0.5%，影响很小。

**3、最后一波填不满**，约 5%。

**4、每段一次的同步**，要等最慢的那个 warp。读 $$a$$、$$b$$ 和做外积之间也有等待，可以在算这个 $$k$$ 的时候先把下一个 $$k$$ 的数读出来。

各占多少，纸上算不出来，要用 [ncu](/kernel-profiling-from-lower-bound-to-ncu.html#4-warp-在等什么warp-state-statistics) 看 warp 在等什么。每一项都不大，又互相牵制，所以多数场景直接用 cuBLAS 或 CUTLASS，不手写。

> [!NOTE] FFMA 占指令的比例不是原因
> 常见的说法是「读指令多，挤占了 FFMA 的发射机会」。算一下就知道不是。FP32 单元每个分区只有 16 个，一条 32 线程的 FFMA 要占两个周期；调度器每个周期都能发一条，所以每两个周期空出一次，正好发别的指令。v5 每个 $$k$$ 只有 4 条共享内存读配 64 条 FFMA，远远用不满这些空位。

### 3. 换成 Tensor Core 会怎样

同一块 A100，BF16 的 Tensor Core 是 312 TFLOPS，是 FP32 CUDA Core 的 16 倍，4096³ 只要 0.44 毫秒。一条 `mma` 指令让一个 warp 做 2048 次乘加，一条 FFMA 是 32 次。

本篇的结构都能留下来：一个 block 管一块 $$C$$、沿 $$K$$ 分段、搬进共享内存、三段轮转。换掉的是最里面的外积。但目标也跟着变了：BF16 每个数 2 字节，128×128 的 tile 要读 2 GiB，只搬数据就要 1.07 毫秒，比 0.44 毫秒长。**算得更快之后，同样的 tile 又变成了受带宽限制。** [下一篇](/tensor-core-gemm-from-mma-to-bf16-gemm.html)解决它。

## 十一、M 很小时

### 1. block 不够：split-K

前面 1024 个 block 能填满 108 个 SM，是因为 $$M$$ 够大。LLM 解码时 $$M$$ 等于 batch 大小，只有几十到一百多。取 $$M = 128$$，$$N = K = 4096$$：$$C$$ 只有 $$1 \times 32$$ 个 tile，32 个 block。108 个 SM 有 76 个空着，不论 kernel 写得多好，最多到峰值的 30%。

**split-K**：把 $$K$$ 也切开。一个 tile 交给 $$S$$ 个 block，各算一段 $$K$$ 的部分和，最后加起来。block 数乘以 $$S$$，每个 block 的活变成 $$1/S$$：

![M = 128 时普通 GEMM、split-K 与 stream-K 的 SM 占用](/img/in-post/gemm-from-naive-to-tiled-split-k.svg)

$$S$$ 不是越大越好。假设一个 block 就能让 SM 忙满，最忙的 SM 决定时间：

| S | block 数 | 最忙的 SM 有几个 | 它要走几段 | 效率 |
|---:|---:|---:|---:|---:|
| 1 | 32 | 1 | 512 | 30% |
| 3 | 96 | 1 | 171 | 89% |
| 4 | 128 | 2 | 256 | 59% |

Table: split-K 的份数与 SM 利用率（A100，32 个 tile、每个 512 段；效率 = 16384 段 ÷ 108 个 SM ÷ 最忙的 SM 的段数）

$$S = 4$$ 有 128 个 block，比 SM 多 20 个，这 20 个 SM 要干两份，反而比 $$S = 3$$ 慢。

几份部分和怎么加起来，有两种做法：

- **`atomicAdd` 直接加到 $$C$$ 上**：简单，先把 $$C$$ 清零就行。但谁先加不确定，[结果的最后几位每次可能不同](/row-wise-reduction-shared-memory.html#十归约顺序变了和就变)。
- **先写到一块 $$S \times M \times N$$ 的临时显存，再用一个小 kernel 求和**：顺序固定，结果可复现，多一次 launch 和一次读写。CUTLASS 的 `GemmSplitKParallel` 是这一种。

> [!NOTE] Java 经验参照：并发累加与浮点顺序
> 两种做法在 Java 里都有对应。多个线程往同一个 `DoubleAdder` 里 `add`，就是 `atomicAdd`：它的 Javadoc 写明累加顺序不保证，两次运行可能差最后几位。各线程把部分和写进数组，最后由一个线程按下标相加，就是第二种。
>
> 对不上的一点：`DoubleAdder` 从 0 开始，`atomicAdd` 加到的是 $$C$$ 本身，所以要先把 $$C$$ 清零。

### 2. stream-K：按工作量分，不按 tile 分

split-K 的麻烦是 $$S$$ 很难正好凑满 SM。**stream-K**（[Osama 等，2023](https://arxiv.org/abs/2301.03598)）换了个分法：先算出总工作量，再平均分给固定数量的 block，不管 tile 的边界在哪。

上面的例子一共 32 × 512 = 16384 段，分给 108 个 block，每个约 152 段。block 0 到 2 都在算 tile 0；block 3 先把 tile 0 剩下的 56 段算完，接着算 tile 1 的前 96 段。一个 tile 由几个 block 分着算的，部分和写到临时显存，再用标志位通知、拼起来。

这样每个 SM 的活一样多，也没有填不满的最后一波。CUTLASS v4.7.1 里两代写法都有：`gemm_universal_streamk.h`，以及 Hopper 的 `sm90_tile_scheduler_stream_k.hpp`。

### 3. GEMV：只剩带宽限制

$$M$$ 再小下去，先撞上的不是 SM 数，而是带宽。$$M$$ 从 128 减到 8，$$B$$ 一个数也没少读，计算却少了 16 倍：

- 算：$$2 \times 8 \times 4096^2 = 268$$ MFLOP，13.8 µs；
- 搬：$$B$$ 就有 64 MiB，要 34 µs。

$$M = 1$$ 时，GEMM 就成了矩阵乘向量（GEMV）。每个权重读进来只用一次：

$$
\frac{2NK\ \text{FLOP}}{NK \times 4\ \text{B}} = 0.5\ \text{FLOP/byte（FP32）}，\quad \text{BF16 是 } 1
$$

比拐点低一到两个数量级。分块、寄存器复用、Tensor Core 都帮不上忙，因为没有东西可以复用。能做的只有把 $$B$$ 按满带宽读一遍：BF16 是 32 MiB，A100 上 17 µs。

LLM 解码就是这样，每个 Linear 层都要把权重完整读一遍，时间由权重的字节数决定，和计算量几乎无关。要更快有两条路：

- **凑大 batch**：$$M$$ 从 1 加到 $$b$$，权重还是读一遍，算术强度跟着涨 $$b$$ 倍。BF16 要到约 156 才重新变成受算力限制。
- **减少权重的字节**：换成 INT4，字节数是 BF16 的 1/4，下界也降到 1/4。[《量化 GEMM——W4A16、FP8 与 NVFP4》](/quantized-gemm-w4a16-fp8-and-nvfp4.html#四为什么-decode-快prefill-不快)做的就是这件事。

## 十二、实践：接到 PyTorch

### 1. 编译

把前面的 kernel 依次放进 `gemm.cu`，后面接上 host 侧的函数。六个版本只有形状要求和 grid 不同，用一个宏写：

<details markdown="1"><summary>展开 host 侧的函数与 load_inline（约 60 行）</summary>

```cpp title="gemm_bind.cu：检查输入、算 grid、启动 kernel"
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

// 名字、kernel、M 与 N 的倍数、K 的倍数、grid、block、动态共享内存字节数
#define DEFINE_SGEMM(NAME, KERNEL, MN_MULT_M, MN_MULT_N, K_MULT, GRID, BLOCK, SMEM)              \
  at::Tensor NAME(at::Tensor A, at::Tensor B) {                                                 \
    TORCH_CHECK(A.is_cuda() && B.device() == A.device(), "inputs must be on the same GPU");     \
    TORCH_CHECK(A.scalar_type() == at::kFloat && B.scalar_type() == at::kFloat, "FP32 only");   \
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && A.size(1) == B.size(0), "shape mismatch");      \
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous(), "need contiguous row-major inputs");    \
    TORCH_CHECK((uintptr_t)A.data_ptr() % 16 == 0 && (uintptr_t)B.data_ptr() % 16 == 0,         \
                "need 16-byte alignment");                                                      \
    const int M = A.size(0), K = A.size(1), N = B.size(1);                                      \
    TORCH_CHECK(M % MN_MULT_M == 0 && N % MN_MULT_N == 0 && K % K_MULT == 0, "bad shape");      \
    const c10::cuda::CUDAGuard guard(A.device());                                               \
    auto C = at::empty({M, N}, A.options());                                                    \
    KERNEL<<<GRID, BLOCK, SMEM, at::cuda::getCurrentCUDAStream()>>>(                            \
        M, N, K, A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>());                \
    C10_CUDA_KERNEL_LAUNCH_CHECK();                                                             \
    return C;                                                                                   \
  }

constexpr int SMEM = STAGES * (BM + BN) * BK * sizeof(float);     // 24 KB
DEFINE_SGEMM(v1, sgemm_v1, 1, 1, 1, dim3((N + 31) / 32, (M + 7) / 8), dim3(32, 8), 0)
DEFINE_SGEMM(v2, sgemm_v2<32>, 32, 32, 32, dim3(N / 32, M / 32), dim3(32, 32), 0)
DEFINE_SGEMM(v3, sgemm_v3, 128, 128, 8, dim3(N / 128, M / 128), 256, 0)
DEFINE_SGEMM(v4, sgemm_v4, 128, 128, 8, dim3(N / 128, M / 128), 256, 0)
DEFINE_SGEMM(v5, sgemm_v5, 128, 128, 8, dim3(N / 128, M / 128), 256, SMEM)
DEFINE_SGEMM(v6, sgemm_v6, 1, 4, 4, dim3((N + 127) / 128, (M + 127) / 128), 256, SMEM)
```

```python title="build.py：load_inline 编译六个 kernel"
import torch
from torch.utils.cpp_extension import load_inline

names = ["v1", "v2", "v3", "v4", "v5", "v6"]
ext = load_inline(
    name="sgemm_ext",
    cpp_sources="\n".join(f"at::Tensor {n}(at::Tensor A, at::Tensor B);" for n in names),
    cuda_sources=open("gemm.cu").read() + open("gemm_bind.cu").read(),
    functions=names,
    extra_cuda_cflags=["-O3", "-Xptxas", "-v"],     # -v 打印每个 kernel 的寄存器与溢出
    verbose=True,
)
```

</details>

编译日志里先看两项：寄存器应该不超过 128，`spill stores` 除了 v3 都应该是 0。

### 2. 正确性：和 torch.matmul 对照

```python title="和 torch.matmul 对照，再测 v6 的不整除形状"
torch.backends.cuda.matmul.allow_tf32 = False      # 对照答案要用真正的 FP32
torch.manual_seed(0)

def check(name, M, N, K):
    A = torch.randn(M, K, device="cuda")
    B = torch.randn(K, N, device="cuda")
    torch.testing.assert_close(getattr(ext, name)(A, B), A @ B, rtol=1e-4, atol=1e-3)

for name in names:
    check(name, 1024, 1024, 1024)
for M, N, K in [(1, 4, 4), (300, 200, 20), (129, 132, 1000), (127, 4096, 8)]:
    check("v6", M, N, K)
```

容差怎么定：两边都用 FP32，但累加的先后不同，$$K = 1024$$ 到几千个数相加，典型的相对误差是 $$10^{-6}$$ 到 $$10^{-7}$$（CPU 上用随机矩阵算过，$$K = 4096$$ 时中位数约 $$9 \times 10^{-7}$$）。真值接近 0 的少数元素相对误差会很大，所以还要 `atol`。如果忘了关 TF32，对照答案自己就只有 10 位尾数，这个断言会失败。

### 3. 算 TFLOPS

计时用[《访存合并与 elementwise kernel》里的 `bench`](/memory-coalescing-and-elementwise-kernels.html#5-host-侧-launch-与-load_inline-测试)，它每次先清掉 L2，取 100 次的中位数，返回毫秒：

```python title="各版本的 TFLOPS 与占峰值的百分比"
M = N = K = 4096
A = torch.randn(M, K, device="cuda")
B = torch.randn(K, N, device="cuda")
FLOP, PEAK = 2.0 * M * N * K, 19.5                 # A100 FP32 标称 TFLOPS

for name, fn in [("cublas", lambda: A @ B)] + [
        (n, lambda n=n: getattr(ext, n)(A, B)) for n in names]:
    ms = bench(fn)
    tflops = FLOP / (ms * 1e-3) / 1e12
    print(f"{name:8s} {ms:8.2f} ms {tflops:6.2f} TFLOPS {100 * tflops / PEAK:5.1f}%")
```

估计会落在这些区间：

| 版本 | 时间 | 占峰值 |
|---|---:|---:|
| v1 | 230–700 ms | 1–3% |
| v2 | 23–47 ms | 15–30% |
| v3 | 12–18 ms | 40–60% |
| v4 | 10–13 ms | 55–70% |
| v5、v6 | 8.8–10 ms | 70–80% |
| cuBLAS | 7.4–8.3 ms | 85–95% |

Table: 4096³ FP32 的时间（A100，经验估计，非实测）

差得远时先看溢出，再看 ncu 的 `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`（共享内存读的冲突次数）和 warp 停在哪种等待上。

清不清 L2，在这个形状上差别不大，因为输入有 128 MiB，L2 只有 40 MB。换成 1024³，输入一共 8 MiB，不清的话第二次起全在 L2 里，测出来会偏快。

## 十三、本文小结

### 1. 执行全貌回顾

v5 的一个 block 算 128×128 的一块 $$C$$，数据走这条路，每往里一层，同一个数就多用几次：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：v5 的一个 block 算 128×128 的 C：三层存储上的三次复用
flowchart TB
    HBM["<b>显存：A、B</b><br/>• 每个 block 读 A 的 128 行、B 的 128 列<br/>• 全部加起来 4 GiB，v1 是 512 GiB（第四章）"]
    SM["<b>共享内存：As、Bs，各三块</b><br/>• 24 KB，一块在算，两块在路上（第七章）<br/>• A 的一个数给 128 个输出用"]
    REG["<b>寄存器：a[8]、b[8]</b><br/>• 每个 k 读 16 个数，做 64 次乘加（第五章）<br/>• 每个数用 8 次"]
    ACC["<b>寄存器：acc[8][8]</b><br/>沿整个 K 累加，4096 个 k 才写回一次"]
    C["<b>显存：C</b><br/>写一次，越界的不写（第八章）"]
    HBM -->|"cp.async，每段一次"| SM
    SM -->|"每个 k 4 条 16 字节的读"| REG
    REG -->|"每个 k 64 条 FFMA"| ACC
    ACC -->|"最后"| C
```

| 对象 | 谁写、何时产生 | 存在哪里 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| $$A$$、$$B$$、$$C$$ | host 分配；$$C$$ 由各 block 最后写出 | 显存，读时经过 L2 | 跨 kernel | 所有 block |
| `As`、`Bs` | 每段由 256 个线程一起搬进来 | 共享内存；v2 到 v4 是 8 KB 一套，v5 是三套 24 KB | v4 每段覆盖一次；v5 每套隔 3 段覆盖一次 | 同一个 block，等齐之后 |
| `cp.async` 的一组拷贝 | 线程每轮提交一次 | 在途，不占寄存器 | 到 `wait_group` 放行 | 只有发出它的线程知道完成没有 |
| `a[8]`、`b[8]` | 每个 $$k$$ 从共享内存读 | 寄存器 | 一个 $$k$$；v3、v5 的 $$A$$ 会多占几个 $$k$$ | 本线程 |
| `acc[8][8]` | kernel 开头清零 | 寄存器，64 个 | 整个 $$K$$ 循环 | 本线程 |
| split-K 的部分和 | 每个 block 算完自己那段时写 | 显存，$$S \times M \times N$$ | 到求和的 kernel 读完 | 求和的 kernel |

Table: GEMM kernel 里各对象的产生者、存放位置、寿命与可见范围

### 2. 要点回顾

- **下界**：4096³ FP32 要 137.4 GFLOP，A100 上 7.0 毫秒；搬数据只要 0.1 毫秒，前提是每个数只读一次。
- **缓存不能代替分块**：它省显存流量，不省读的次数。
- **共享内存分块**：读取量是 $$MNK(1/BM + 1/BN)$$ 个数，128×128 时 4 GiB。
- **每线程 8×8**：从共享内存少读 8 倍，线程数从 16384 降到 256，tile 才做得到 128×128。
- **寄存器是最紧的**：每线程 128 个，每 SM 放 2 个 block，占用率 25% 是有意的。
- **看编译结果再下结论**：编译器会合并连续的读，也会悄悄溢出，按源码数指令会数错。
- **边搬边算**：`cp.async` 加三段轮转，搬的时间藏在计算后面，每段只同步一次。没有拷贝也要提交空组。
- **边界**：越界读成 0，越界不写。16 字节的拷贝要求 $$K$$、$$N$$ 是 4 的倍数。
- **波次量化**：最后一波填不满，效率随形状在 84% 到 100% 之间跳。
- **$$M$$ 很小时**：先是 block 不够，用 split-K 或 stream-K；再小就只受带宽限制，只能减少权重的字节。

### 3. 速查表

| 量 | 公式 | 本篇的取值 |
|---|---|---:|
| 计算量 | $$2MNK$$ | 137.4 GFLOP |
| 从显存读 | $$MNK(1/BM + 1/BN) \times 4$$ B | 4 GiB |
| 对显存的算术强度 | $$BM \cdot BN / (2(BM + BN))$$ | 32 FLOP/byte |
| 每次乘加从共享内存读几个数 | $$1/TM + 1/TN$$ | 0.25 |
| 线程数 | $$(BM/TM)(BN/TN)$$ | 256 |
| 每 SM 的 block 数 | $$\lfloor 65536 / (\text{线程数} \times \text{寄存器}) \rfloor$$ | 2 |
| 共享内存 | $$S(BM + BN) \cdot BK \cdot 4$$ B | 24 KB |
| 波数 | $$\lceil M/BM \rceil \lceil N/BN \rceil / (108 \times 2)$$ | 4.74 |

Table: GEMM 分块的公式与本篇的取值（A100，FP32）

| `cp.async` | 作用 |
|---|---|
| `cp.async.cg.shared.global [dst], [src], 16, n` | 拷 n 字节，其余补 0；两边 16 字节对齐 |
| `cp.async.commit_group` | 把前面发出的归成一组 |
| `cp.async.wait_group N` | 等到没完成的组不超过 N 个，只管本线程 |
| `S` 段轮转 | 开始前发 S − 1 段；每轮等 `S - 2`、同步、发下一段、提交、算 |

Table: cp.async 速查

这个 kernel 在 FP32 上已经接近峰值，但 A100 还有 16 倍的算力没用上。[《Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM》](/tensor-core-gemm-from-mma-to-bf16-gemm.html)把最里面的外积换成 `mma` 指令：它对数据在 32 个线程的寄存器里怎么摆有严格要求，而算得快 16 倍之后，搬数据又跟不上了。

## 十四、自测

1. $$M = N = K = 4096$$ 的 FP32 GEMM，tile 用 64×64，要从显存读多少？只搬数据要几毫秒，够不够？

   <details markdown="1"><summary>答案</summary>

   $$4096^3 \times (1/64 + 1/64) \times 4$$ 字节 = 8 GiB，2.0 TB/s 下 4.3 毫秒，比 7.0 毫秒的计算时间短，够用，但余量只有 1.6 倍。

   </details>

2. v2 为什么不能把 tile 做到 128×128？

   <details markdown="1"><summary>答案</summary>

   它每个线程只算一个输出，128×128 要 16384 个线程，一个 block 最多 1024 个。让每个线程算 8×8 个输出，就只要 256 个。

   </details>

3. 每个线程算 4×4 个输出，每个 $$k$$ 要从共享内存读几个数、做几次乘加？和 8×8 比，每次乘加多读多少？

   <details markdown="1"><summary>答案</summary>

   读 8 个，做 16 次，每次乘加 0.5 个。8×8 是读 16 个、做 64 次，每次 0.25 个。多读一倍。

   </details>

4. 三段轮转，最后两轮没有新的段可以搬。如果这时不调用 `cp_commit()`，会出什么错？

   <details markdown="1"><summary>答案</summary>

   `wait_group 1` 放过的是最近提交的一组。少提交空组，最近的一组就变成了马上要算的那一段，它可能还没到，读到的是上一次留在那块共享内存里的数。

   </details>

5. $$M = 128$$、$$N = K = 4096$$，A100 上用 split-K 切成 4 份，为什么可能比切成 3 份慢？

   <details markdown="1"><summary>答案</summary>

   32 个 tile 切 4 份是 128 个 block，108 个 SM 里有 20 个要跑两个，它们走 256 段；切 3 份是 96 个 block，每个 SM 最多一个，走 171 段。

   </details>

6. 解码时 $$M = 1$$，BF16 权重是 4096×4096。时间由什么决定？换成 Tensor Core 有没有用？

   <details markdown="1"><summary>答案</summary>

   由读权重决定：32 MiB ÷ 2.0 TB/s ≈ 17 µs。算术强度只有 1 FLOP/byte，算力用不上，换 Tensor Core 没有用。要更快只能减少权重的字节，或者凑大 batch 让一次读取分摊给更多 token。

   </details>

[^q0]: 直接写，每次乘加都要从显存读两个数，$$2 \times 4096^3 \times 4$$ 字节 = 512 GiB（[第三章](#三v1每个线程算一个输出)）。按 128×128 分块，$$A$$ 的每个数搬进共享内存后被 128 个输出用到，$$B$$ 也是，读取量是 $$MNK(1/128 + 1/128) \times 4$$ 字节 = 4 GiB，少 128 倍。只搬数据从约 275 毫秒降到 2.1 毫秒，比 7.0 毫秒的计算时间短（[第四章](#1-分块之后每个数用多少次)）。
[^q1]: 因为只用共享内存分块，每个数读出来只用一次，又撞上两个天花板。一是共享内存带宽：每条乘加指令要读 1.25 趟，最多到峰值的 40%；二是线程数：每线程一个输出，一个 block 最多 1024 个线程，tile 只能到 32×32。每线程算 8×8 个，读 16 个数做 64 次乘加，从共享内存少读 8 倍，256 个线程就能负责 128×128（[第四章](#3-两个天花板)、[第五章](#五v3每个线程算-88-个输出)）。
[^q2]: v5 估计到峰值的 70–80%，cuBLAS 是 85–95%。差距不在共享内存带宽，它还有一倍多的富余；能指出的是读 `Bs` 时的 bank 冲突、写回不够连续、最后一波填不满（约 5%）、每段一次的同步等待。每项都不大，要用 ncu 才能分清各占多少（[第十章](#2-离-cublas-还差什么)）。
