---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（05）：按行归约（上）——共享内存与 reduction"
subtitle: "Row-wise Reduction, Part 1: Shared Memory"
tags: [CUDA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-08
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.14.0 发布于本文日期之后。

[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)里的线程各管各的元素，谁也不需要别人的结果。这一篇的 kernel 不一样：RMSNorm 要先把整行的平方加成一个数，才能缩放行里的每个元素。

**把很多个数合成一个数，叫归约（reduction）。** 求和、求最大值、求均值和方差都是。各种 norm、softmax、loss 都要先对一行做归约，再用得到的数处理每个元素。FlashAttention 的内层循环里也有一次。

在 GPU 上，一行的数据分散在几百个线程的寄存器里，线程之间又看不见对方的寄存器。所以归约的主要问题不是怎么加，而是怎么把各个线程算出的部分和凑到一起。核心问题是：

> **一行 4096 个数由 256 个线程分着加，256 个部分和怎样合成一个数，代价最小？[^q0]**

> **同一行数据单独算一次，和别的 299 行一起再算一次，归约的结果为什么可能差最后一位？[^q1]**

## 一、总览

### 1. 归约分两篇讲

RMSNorm、softmax、LayerNorm 走的是同一条路：每个线程先处理自己那一段，再把几百份部分结果合成一份，最后用它算出整行的输出。不同的是「一份部分结果」是几个数，以及两份怎样合成一份。所以分两篇：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：两篇的共同主线与分工：本篇搭好归约的骨架，下一篇换掉合并的内容
flowchart TB
    subgraph P1["本篇《按行归约（上）》：骨架怎么搭"]
        direction TB
        A1["<b>线程之间怎样交换数据</b><br/>• 跨 warp：共享内存<br/>• warp 内：shuffle"]
        A2["<b>几百份部分和怎样合成一个数</b><br/>• 线程内累加，两级 shuffle<br/>• 一行交给 block 还是 warp"]
        A3["<b>RMSNorm：每份一个数，合并用加法</b><br/>完整 kernel、源码、归约顺序"]
        A1 --> A2 --> A3
    end
    subgraph P2["下一篇《按行归约（下）》：合并的内容怎么换"]
        direction TB
        B1["<b>softmax：每份两个数</b><br/>• 最大值与指数和<br/>• 一行放不下时少读一遍"]
        B2["<b>LayerNorm：每份三个数</b><br/>• 个数、均值、离差平方和<br/>• 方差怎样算才准"]
        B1 --> B2
    end
    P1 -->|"骨架不变，合并的内容换掉"| P2
    classDef cur fill:#e3f2fd,stroke:#1565c0
    classDef nxt fill:#f5f5f5,stroke:#9e9e9e
    class A1,A2,A3 cur
    class B1,B2 nxt
```

| 篇 | 回答的问题 | 写出的 kernel |
|---|---|---|
| 本篇 | 部分和分散在几百个线程里，怎样用最小的代价合成一个数 | RMSNorm、残差加 + RMSNorm |
| [《按行归约（下）——softmax 与 LayerNorm》](/row-wise-reduction-softmax-and-layernorm.html) | 要合并的不止一个数、先后还有依赖时怎么办 | 短行 softmax、长行 online softmax |

Table: 两篇的分工

### 2. 本篇的主线

本篇用一个 kernel 贯穿：对 8192 行、每行 4096 个 BF16 做 RMSNorm。第二章先算它最快能多快。第三、四章讲线程交换数据的两种手段：跨 warp 用共享内存，warp 内用 shuffle。第五章用它们把归约从最直接的写法一步步改到现在通用的写法。第六、七章讲两个设计选择：一个 block 不够时怎么办，一行该交给 block 还是 warp。第八章写出完整的 RMSNorm，第九章读 vLLM 和 PyTorch 的实现，第十章回答为什么换一个 batch 结果会差最后一位。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先算下界，再讲两种交换手段和归约的写法，然后写 RMSNorm、读源码，最后看归约顺序
flowchart TB
    C2["<b>先算下界（第二章）</b><br/>• 8192 行 RMSNorm：读写 128 MiB，至少 67 µs<br/>• 写得不好会慢在哪四处"]
    subgraph G1["线程之间怎样交换数据（第三、四章）"]
        direction TB
        C3["<b>共享内存：跨 warp（第三章）</b><br/>• 写、等齐、读<br/>• 声明方式与容量<br/>• __syncthreads() 的两条规则<br/>• bank conflict、padding 与 swizzle"]
        C4["<b>warp shuffle：warp 内（第四章）</b><br/>• 直接读别的 lane 的寄存器<br/>• 为什么都带 _sync 和 mask<br/>• 投票与硬件归约"]
        C3 -->|"同一个 warp 的线程有更便宜的办法"| C4
    end
    subgraph G2["归约怎么写（第五到七章）"]
        direction TB
        C5["<b>reduction 的六个版本（第五章）</b><br/>• 从 10 次栅栏到 1 次<br/>• 两级 shuffle：现在通用的写法"]
        C6["<b>原子操作与跨 block 汇总（第六章）</b><br/>• 原子加的两个代价<br/>• 只用原子操作计数"]
        C7["<b>一行交给 block 还是 warp（第七章）</b><br/>• 看一行放不放得进寄存器"]
        C5 -->|"一个 block 不够时"| C6
        C6 -->|"有很多行时，怎么分"| C7
    end
    C8["<b>实践：RMSNorm（第八章）</b><br/>• 为什么用 FP32 累加<br/>• 完整 kernel 与残差融合<br/>• 测试与估计的时间"]
    C9["<b>读源码（第九章）</b><br/>• vLLM rms_norm_kernel<br/>• PyTorch 的 BlockReduceSum、rms_norm<br/>• PyTorch Reduce.cuh"]
    C10["<b>归约顺序变了，和就变（第十章）</b><br/>• 浮点加法不满足结合律<br/>• 线程数随行数变，结果就随 batch 变"]
    C2 -->|"瓶颈在线程协作，用什么手段"| C3
    C4 -->|"两种手段怎样组合"| C5
    C7 -->|"写一个真实算子"| C8
    C8 -->|"生产代码怎么写"| C9
    C9 -->|"vLLM 的线程数为什么会影响结果"| C10
    classDef lb fill:#fdecea,stroke:#c62828
    classDef g1 fill:#e3f2fd,stroke:#1565c0
    classDef g2 fill:#e8f5e9,stroke:#2e7d32
    classDef code fill:#fff3e0,stroke:#b45309
    class C2 lb
    class C3,C4 g1
    class C5,C6,C7 g2
    class C8,C9,C10 code
```

**说明**：

- **先算下界**：RMSNorm 读一遍、写一遍，67 µs 是 A100 上不可能突破的时间；写得不好会慢，原因有四类（[第二章](#二先算下界一行-rmsnorm)）。
- **共享内存**：同一个 block 的线程都能读写的一小块片上内存。先写、用 `__syncthreads()` 等齐、再读；访问模式不对会撞到同一个 bank（[第三章](#三共享内存跨-warp-交换数据)）。
- **warp shuffle**：同一个 warp 的 32 个线程可以直接读对方的寄存器，不经过共享内存（[第四章](#四warp-shufflewarp-内交换数据)）。
- **六个版本**：每一版只改一处，最后得到「warp 内 shuffle、经共享内存汇总、再 shuffle 一次」（[第五章](#五reduction-的六个版本)）。
- **原子操作**：能跨 block 累加，但会排队，浮点结果还不可复现；跨 block 归约只用它计数（[第六章](#六原子操作与跨-block-汇总)）。
- **block 还是 warp**：一行能放进一个 warp 的寄存器，就一行一个 warp；放不下就一行一个 block（[第七章](#七一行交给一个-block还是一个-warp)）。
- **实践**：写出 RMSNorm 和它与残差加的融合版本，给出测试和估计的时间（[第八章](#八实践rmsnorm)）。
- **读源码**：vLLM 的 `rms_norm_kernel`、PyTorch 的 `rms_norm` 和通用归约 `Reduce.cuh`（[第九章](#九读源码)）。
- **归约顺序**：线程数随行数变，加法的先后就跟着变，浮点和的最后几位也就变了（[第十章](#十归约顺序变了和就变)）。

本文没有 GPU 实测数据。时间都是按硬件参数推算或估计的，会写明；寄存器数来自 NVCC 13.2.0（`-O3 -arch=sm_80`）的实际编译结果。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 先算下界：一行 RMSNorm | 67 µs 怎么来<br/>写得不好慢在哪 |
| 三 | 共享内存：跨 warp 交换数据 | 写、等齐、读<br/>静态、动态与超过 48 KB<br/>和 L1 共用 192 KB<br/>`__syncthreads()` 的规则与代价<br/>bank conflict、padding 与 swizzle |
| 四 | warp shuffle：warp 内交换数据 | `__shfl_*_sync` 家族<br/>独立线程调度与 `__syncwarp()`<br/>不满的 warp 怎么填 mask<br/>投票、整数硬件归约、cooperative groups |
| 五 | reduction 的六个版本 | v1 到 v6，每版去掉一个代价 |
| 六 | 原子操作与跨 block 汇总 | 原子加的代价<br/>用原子计数选出最后一个 block |
| 七 | 一行交给一个 block，还是一个 warp | 按行长选择<br/>行数很少时 |
| 八 | 实践：RMSNorm | FP32 累加<br/>归约模板与完整 kernel<br/>残差融合<br/>测试与估计 |
| 九 | 读源码 | vLLM `rms_norm_kernel`<br/>PyTorch `BlockReduceSum` 与 `rms_norm`<br/>PyTorch `Reduce.cuh` |
| 十 | 归约顺序变了，和就变 | 不满足结合律<br/>哪些选择随 batch 变<br/>怎样写才不变，代价多大 |
| 十一 | 本文小结 | 执行全貌、要点与速查表 |
| 十二 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、先算下界：一行 RMSNorm

### 1. 8192 行最快要多久

RMSNorm 把一行除以它的均方根，再逐元素乘一个可学习的权重 $$\gamma$$：

$$
y_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon}} \cdot \gamma_i
$$

拿 3 个数试一遍。$$x = [1, 2, 2]$$，$$\gamma$$ 全是 1，忽略 $$\epsilon$$：平方和是 9，均方是 3，均方根约 1.732，所以 $$y \approx [0.577, 1.155, 1.155]$$。**不看完整行，第一个输出都写不出来。**

取 $$d = 4096$$、8192 行（比如 batch 4、序列长 2048），算最少要搬多少字节：

1. 每行读 $$x$$ 是 $$4096 \times 2 = 8$$ KiB，写 $$y$$ 也是 8 KiB，一共 16 KiB。
2. $$\gamma$$ 也有 8 KiB，但所有行共用一份，读过一次就在 L2 里，不计。
3. 8192 行是 $$8192 \times 16$$ KiB = 128 MiB ≈ 134.2 MB。
4. 除以 A100 的 2.0 TB/s，得到 **67 µs**。

算力够不够？每个元素做一次平方、一次累加、两次乘法，共 4 次运算，搬 4 字节，算术强度约 1 FLOP/byte。A100 的 FP32 单元每搬 1 字节的时间能做约 10 次，所以 RMSNorm 是 memory-bound，67 µs 只能接近、不能突破。

### 2. 写得不好会慢在哪

最直接的写法往往比 67 µs 慢几倍。常见的有四种，都不是因为数据多，而是线程没有配合好：

| 写法 | 慢在哪里 | 估算 | 解法 |
|---|---|---|---|
| 一个线程把整行加完 | 4096 次加法一次等一次，每次约 4 个周期，别的线程闲着 | 只算加法，一行约 11.6 µs；一次能算 864 行，8192 行分 10 批，约 116 µs | 每个线程加一段，再合并（[第五章](#五reduction-的六个版本)） |
| 每个线程用原子加累到同一个地址 | 同一地址上的原子操作要排队 | 每行 4096 次都排在一条队里 | 树形归约（[第五章](#五reduction-的六个版本)、[第六章](#六原子操作与跨-block-汇总)） |
| 先用一个 kernel 求平方和，再用一个 kernel 缩放 | $$x$$ 是 64 MiB，比 40 MB 的 L2 大，第二个 kernel 要从 HBM 再读一遍 | 流量 128 → 192 MiB，下界 67 → 101 µs，另加一次 launch 的几微秒 | 合成一个 kernel（[第八章](#八实践rmsnorm)） |
| 每合并一级就让整个 block 等齐一次，或者访问共享内存时撞 bank | 快的 warp 反复等慢的 warp，访问被拆成很多趟 | 256 个线程要合并 8 级，就是 8 次等待 | warp 内用 shuffle（[第四章](#四warp-shufflewarp-内交换数据)），错开 bank（[第三章](#5-bank-conflict32-个-bank每个-4-字节)） |

Table: RMSNorm 写得不好的四种情况（A100，8192 × 4096 BF16，推算）

**说明**：

- 第一行的 864 是 108 个 SM × 每个 SM 8 个 256 线程的 block。没有算读数据的等待，实际更慢。
- 第二行没有给时间：同一地址上的原子操作每秒能做多少次，要实测才知道。

后面三章解决第一、二、四种，第八章解决第三种。

## 三、共享内存：跨 warp 交换数据

### 1. 写、等齐、读

一个线程看不到别的线程的寄存器。要把数交给别人，得先写到两边都能访问的地方。**共享内存**（shared memory）就是这样一块地方：它在 SM 上，同一个 block 的所有线程都能读写，延迟约 20–30 个周期，HBM 要约 850 个周期。

一个只有 4 个线程的 block 求 1 到 16 的和：

```cpp title="4 个线程经共享内存求和（kernel 片段）"
__shared__ float part[4];           // 整个 block 共用一份
float sum = 0.0f;                   // 每个线程各有一份，在寄存器里
for (int i = 0; i < 4; ++i) sum += in[threadIdx.x * 4 + i];

part[threadIdx.x] = sum;            // 写：每个线程写自己的格子
__syncthreads();                    // 等齐：4 个线程都写完才往下走
if (threadIdx.x == 0)               // 读：线程 0 读所有人的格子
  out[blockIdx.x] = part[0] + part[1] + part[2] + part[3];
```

![一个 block 的 4 个线程经共享内存求 1 到 16 的和：部分和写进 part，同步，线程 0 汇总](/img/in-post/row-wise-reduction-shared-memory-exchange.svg)

**说明**：

- `__syncthreads()` 是 block 级的**栅栏**：block 里的线程都到了，才一起往下走，而且之前写的数据此时对大家都可见。少了它，线程 0 可能在线程 3 写入之前就去读 `part[3]`，读到的是没有意义的旧值。
- 每个线程只写自己的格子，所以不会互相覆盖。
- 共享内存只在一个 block 里共享。另一个 block 有自己的 `part`，两边互相看不见。

> [!NOTE] block 之间真的没有办法通信吗
> 普通的 launch 里，block 之间只能通过 HBM 加原子操作通信（[第六章](#六原子操作与跨-block-汇总)）。有两个例外，本系列都不用：
>
> - 用 `cudaLaunchCooperativeKernel` 启动，并且整个 grid 能同时驻留时，可以用 Cooperative Groups 的 `grid.sync()` 让所有 block 对齐；
> - Hopper（sm_90）的 thread block cluster：几个 block 保证同时调度到相邻的 SM 上，可以互相读写对方的共享内存。

### 2. 声明：静态、动态与超过 48 KB

**静态**：大小写在代码里，编译时就定了。

```cpp title="静态 shared memory：编译期大小"
__global__ void k_static(const float* in, float* out) {
  __shared__ float tile[256];          // 1 KiB，编译期确定
  tile[threadIdx.x] = in[threadIdx.x];
  __syncthreads();
  out[threadIdx.x] = tile[255 - threadIdx.x];
}
```

**动态**：大小在 launch 时通过 `<<<grid, block, bytes>>>` 的第三个参数给出，kernel 里写成不定长数组。

```cpp title="动态共享内存：extern __shared__"
__global__ void k_dynamic(const float* in, float* out, int n) {
  extern __shared__ float buf[];       // 大小由 launch 的第三个参数决定
  for (int i = threadIdx.x; i < n; i += blockDim.x) buf[i] = in[i];
  __syncthreads();
  for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = buf[n - 1 - i];
}

// launch：n 个 float 的动态共享内存
k_dynamic<<<1, 256, n * sizeof(float)>>>(in, out, n);
```

一个 kernel 里写几个 `extern __shared__` 数组也能编译，但它们的起始地址相同，会互相覆盖。需要几块不同用途的空间时，只声明一个 `char` 数组，自己切分并对齐。

一个 block 的静态加动态，默认最多 48 KB。要更多，得在 launch 之前对这个 kernel 单独申请：

```cpp title="超过 48 KB 需要 cudaFuncSetAttribute opt-in"
constexpr int kSmem = 96 * 1024;     // 96 KB，超过 48 KB 默认上限
cudaFuncSetAttribute(k_dynamic,
                     cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
k_dynamic<<<grid, block, kSmem>>>(in, out, n);
```

单个 block 的上限在 A100 上是 163 KB，H100 上是 227 KB。归约只用几百字节，用不到这一步。[GEMM](/gemm-from-naive-to-tiled.html) 和 [FlashAttention](/attention-kernels-flashattention-and-pagedattention.html) 要把一大块矩阵搬进来反复用，才需要申请。

### 3. 容量：和 L1 共用 192 KB

A100 每个 SM 有 192 KB 片上存储，共享内存和 L1 缓存合用。其中分给共享内存的可以是 0、8、16、32、64、100、132、164 KB 中的一档，剩下的归 L1。驱动按 kernel 申请的大小自动选档，也可以用 `cudaFuncAttributePreferredSharedMemoryCarveout` 给提示。共享内存用得多，L1 就小。

**每个 block 用得越多，同时驻留的 block 越少。** block 落到 SM 上时，硬件从这块内存里划出它要的一份，block 结束才收回：

![A100 一个 SM 的 192 KB 分给 L1 和各个 block 的共享内存：每 block 32 KB 放 5 个，48 KB 放 3 个](/img/in-post/row-wise-reduction-shared-memory-capacity.svg)

**说明**：

- 图里按最大的 164 KB 一档画。每 block 32 KB 能放 5 个，48 KB 只能放 3 个。
- 归约只要 32 个 float，128 字节。这时限制驻留数的是[另外三个上限](/gpu-architecture-and-roofline.html#5-一个-sm-能驻留多少-warp)：2048 个线程、32 个 block 和寄存器。
- 内容的寿命等于 block。它不会清零，也不会留给下一个 block：没写就读，读到的是别人留下的数。

### 4. `__syncthreads()` 的两条规则与代价

**规则一：block 里每个还在运行的线程，都必须执行到同一个 `__syncthreads()`。** 写在条件分支里、又只有一部分线程进得去，就是未定义行为，通常表现为卡死：

```cpp title="错误：__syncthreads() 放在只有部分线程进入的分支里"
// 错误：后 128 个线程不会来，前 128 个一直等
if (threadIdx.x < 128) {
  tile[threadIdx.x] = in[threadIdx.x];
  __syncthreads();
}
// 正确：把栅栏提到分支外
if (threadIdx.x < 128) tile[threadIdx.x] = in[threadIdx.x];
__syncthreads();
```

循环里的栅栏也一样，要求所有线程循环的次数相同。

**规则二：参加归约的线程不能提前 `return`。** 已经退出的线程，栅栏不再等它。但它该写的那一格也没写，别人读到的是旧值。所以归约 kernel 里，编号越界的线程不退出，而是带着 0 参加：加上 0，和不变。

**代价：大家都等最慢的那个 warp。**

![一次 __syncthreads() 的等待代价（4 个 warp 时间线）](/img/in-post/row-wise-reduction-shared-memory-sync-wait.svg)

图里 warp 2 因为 cache miss 晚到，另外 3 个 warp 只能空等。浪费的时间是每个 warp 到达后等了多久，加起来。1024 个线程的 block 有 32 个 warp，一个 warp 晚到 500 个周期，另外 31 个就各等 500 个周期。所以第五章的优化有一大半是在减少栅栏的次数。

### 5. bank conflict：32 个 bank，每个 4 字节

共享内存在物理上切成 **32 个 bank**，每个 bank 每周期服务一个 4 字节的访问，合起来每周期 128 字节。连续的字轮流放进 32 个 bank：

$$
\text{bank}(addr) = \left\lfloor \frac{addr}{4} \right\rfloor \bmod 32
$$

一个 warp 的 32 个线程同时访问时，有三种情况：

- **落在 32 个不同的 bank**：一趟完成；
- **几个线程落在同一个 bank 的不同地址**：要拆成几趟，这叫 bank conflict。$$k$$ 个线程撞在一起，就要 $$k$$ 趟；
- **几个线程读同一个地址**：读一次、发给所有线程，不算冲突。

最常见的例子是按列访问二维数组。`tile[32][32]` 里，线程 $$t$$ 访问 `tile[t][k]`，字地址是 $$32t + k$$，bank 是 $$(32t + k) \bmod 32 = k$$，和 $$t$$ 无关。32 个线程全撞在一个 bank 上：

![tile[32][32] 各元素所在的 bank](/img/in-post/row-wise-reduction-shared-memory-bank-32.svg)

**说明**：

- 按行访问 `tile[k][t]`：32 个线程沿一行，落在 32 个不同的 bank，1 趟。
- 按列访问 `tile[t][k]`：全部落在 bank k，32 趟，带宽只剩 1/32。
- 相邻线程隔 $$s$$ 个字时，撞在一起的线程数是 $$s$$ 和 32 的最大公约数：隔 2 个字是 2 趟，隔 4 个字是 4 趟，隔奇数个字不冲突。
- 这里都是每线程 4 字节。每线程 8 或 16 字节的访问，一趟本来就搬不完，按 128 字节一趟分开看。

**怎样用 ncu 看出来**：看 `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`（读）和同名的 `_st.sum`（写），理想值是 0。GEMM 加载 tile 时如果没有错开 bank，这个数会和加载次数一个量级。同一节还给出共享内存实际用了几趟、理想要几趟，两者之比就是慢了几倍。

### 6. 错开 bank：padding 与 swizzle

归约按连续地址访问，很少碰到 bank conflict。但矩阵转置和 GEMM 一定要按列读，有两种标准做法。

**padding：每行多放一个字。**

```cpp title="padding：tile[32][33]"
__shared__ float tile[32][33];   // 每行多一个字
// 线程 t 访问 tile[t][k]：字地址 = t * 33 + k
// bank = (t * 33 + k) % 32 = (t + k) % 32   ← 32 个线程落在 32 个不同 bank
```

![tile[32][33] 各元素所在的 bank](/img/in-post/row-wise-reduction-shared-memory-bank-33.svg)

每往下一行，第 0 列就向右错开一个 bank，按列读的 32 个线程落在 32 个不同的 bank。代价是每行浪费 1 个字（1/33），行宽也不再是 2 的幂。

**swizzle：大小不变，把列号和行号做异或，换一个位置存。**

```cpp title="swizzle：列索引与行索引 XOR"
__shared__ float tile[32][32];
__device__ __forceinline__ int swz(int r, int c) { return c ^ (r & 31); }
// 写：tile[r][swz(r, c)] = v;   读：v = tile[r][swz(r, c)];
// 线程 t 读第 k 列：物理列 = k ^ t，32 个 t 给出 32 个不同的物理列 → 32 个不同 bank
```

用 8 × 8 的数组、8 个 bank 演示。每格写的是存放在这里的**逻辑列号**：

![8×8 tile 的 swizzle 布局](/img/in-post/row-wise-reduction-shared-memory-swizzle.svg)

**说明**：

- 按列读逻辑列 0：找每一行的「0」，它在第 r 行落在物理列 r，8 个线程 8 个不同的 bank，没有冲突。
- 按行读：每一行还是 0 到 7 各出现一次，只是换了次序，同样没有冲突，也不浪费空间。
- 能这样做，是因为固定行号时，异或把 0–31 一一对应到 0–31；固定列号时，不同的行号给出不同的结果。
- swizzle 是 CUTLASS 里的标准做法。Tensor Core 用的加载指令 `ldmatrix` 要求 16 字节对齐，每行多一个字就对不齐了，不好用 padding，见[《Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM》](/tensor-core-gemm-from-mma-to-bf16-gemm.html#4-swizzle8-行要落在不同的-bank-上)。

## 四、warp shuffle：warp 内交换数据

### 1. 直接读别的 lane 的寄存器

同一个 warp 的 32 个线程一起执行，硬件给了它们一条更便宜的路：**shuffle 指令让一个 lane 直接取另一个 lane 寄存器里的值**，不经过共享内存，也不需要 `__syncthreads()`。

下面 4 个指令的区别，是每个 lane 去读谁。第一个参数 `mask` 指明哪些 lane 参加，先当成全 1：

| 指令 | lane i 读谁的 `v` | 用来做什么 |
|---|---|---|
| `__shfl_sync(mask, v, src)` | lane `src` | 广播：一个 lane 算出的数发给全 warp |
| `__shfl_down_sync(mask, v, off)` | lane i + off，越界时读回自己 | 归约到 lane 0 |
| `__shfl_up_sync(mask, v, off)` | lane i − off，越界时读回自己 | 前缀和 |
| `__shfl_xor_sync(mask, v, off)` | lane i ^ off，两两互换 | 归约，结果人人都有 |

Table: warp shuffle 的四条指令

用后两种都能求和，结果落在哪里不同：

![8 个 lane 上 __shfl_down_sync 与 __shfl_xor_sync 归约的数值](/img/in-post/row-wise-reduction-shared-memory-shfl-down-xor.svg)

**说明**：

- `down`：每个 lane 加上右边 off 远的那个。右边没有人时读回自己，值被翻倍，所以除了 lane 0，别的 lane 最后的值都没有意义。
- `xor`：lane 0 和 4 互换、1 和 5 互换……每一步两边都得到两份之和。3 步之后，8 个 lane 都持有 28。
- 32 个 lane 要 5 步，off 依次是 16、8、4、2、1。
- 归约之后每个 lane 都要用这个和，就选 `xor`，省一次广播。

能 shuffle 的类型是 32 位和 64 位的整数、浮点数；`__half`、`__nv_bfloat16` 由头文件里的重载支持。要归约两个数组成的一对，就 shuffle 两次。

### 2. 为什么都带 `_sync`：线程不再步调一致

shuffle 要读别人的寄存器，前提是那个人已经把值算好了。很多早期代码不检查这件事，理由是同一个 warp 的线程总是一起走。从 Volta（sm_70）起，这个理由不成立了。

看一段两边走不同分支的代码，例子来自 NVIDIA V100 白皮书（2017）「Independent Thread Scheduling」一节：

```cpp title="两组 lane 走不同的分支"
if (threadIdx.x < 4) { A; B; }   // lane 0–3
else                 { X; Y; }   // lane 4–31
Z;
```

区别在于「执行到哪里了」这个状态存几份。这个状态叫程序计数器（PC），是下一条要执行的指令的地址。图里是 lane 0–3 正要执行 B 的那一刻：

![Volta 前后 warp 的执行状态（示意）：之前整个 warp 一个 PC、一个 mask、一个分支栈；之后每个线程有自己的 PC 和调用栈](/img/in-post/row-wise-reduction-shared-memory-its-state.svg)

**说明**：

- **Volta 之前**：整个 warp 只有一个 PC。else 一路和汇合点 Z 压在分支栈里，if 一路走完才弹出来执行。分支栈的具体格式 NVIDIA 没有公开，图里是示意。
- **Volta 起**：每个线程有自己的 PC 和调用栈，这叫**独立线程调度**。一个 warp 每拍仍然只发一条指令，但发给哪些线程，由调度器按 PC 临时凑成一组。

执行的先后因此不同：

![同一段发散代码在 Volta 前后的执行顺序：之前两路串行、if 之后必定汇合；之后两路可交错，要靠 __syncwarp() 显式汇合](/img/in-post/row-wise-reduction-shared-memory-its-timeline.svg)

**说明**：

- **Volta 之前**：先 A、B，再 X、Y，然后 Z 一定由 32 个 lane 一起执行。
- **Volta 起，不加同步**：两路可以交错，Z 可能被两组线程分两次执行。
- **Volta 起，Z 之前加 `__syncwarp()`**：32 个 lane 都到了才往下走，Z 又由全 warp 一起执行。

> [!NOTE] 为什么要改成这样
> 为了让一个 warp 里的线程能互相等待。例如 lane 0 在 if 一路里循环等一个标志，这个标志要由 else 一路的 lane 5 来写。Volta 之前，if 一路走不完，else 一路就轮不到，程序卡死；Volta 起，lane 5 可以插进来把标志写上。

因此，CUDA 9 起 warp 级的指令都换成了带 `_sync` 后缀、要写明 `mask` 的版本：执行到这里时，`mask` 里的 lane 先会合，再交换数据。不带后缀的旧版本（`__shfl`、`__ballot`、`__any`）已经废弃，新架构上不能用。

`__syncwarp(mask)` 只会合、不交换数据，同时保证这些 lane 之前写进共享内存和 HBM 的数据互相可见。它只管一个 warp，比 `__syncthreads()` 便宜得多。规则是：**凡是假定「同一个 warp 的线程都已经执行到某处」，就要用一条带 `_sync` 的指令或 `__syncwarp()` 写出来。**

### 3. 不满的 warp：mask 怎么填

`mask` 里写了谁，谁就必须执行到这条指令。全 warp 都会到时填 `0xffffffff`。麻烦的是边界：最后一个 warp 里可能只有 lane 0–27 满足 `i < n`。

```cpp title="边界处 shuffle 的三种写法"
// 错误：i >= n 的 lane 不会执行到这里，mask 却说它们参加
if (i < n) { v = __shfl_down_sync(0xffffffffu, v, 1); }

// 半对：先投票算出谁会进来，再当作 mask
unsigned mask = __ballot_sync(0xffffffffu, i < n);
if (i < n) { v = __shfl_down_sync(mask, v, 1); }

// 正确：全 warp 都执行，越界的 lane 带 0 参加
float v_all = (i < n) ? v : 0.0f;
float got = __shfl_down_sync(0xffffffffu, v_all, 1);
if (i < n) v = got;
```

![最后一个 warp 只有 lane 0–27 满足 i < n 时，__shfl_down_sync(mask, v, 1) 的三种写法](/img/in-post/row-wise-reduction-shared-memory-partial-warp-shfl.svg)

**说明**：

- **错误写法**：`mask` 说 32 个 lane 都参加，lane 28–31 却走不到，未定义行为。
- **半对写法**：`mask` 对了，数据不对。lane 27 要读 lane 28，而 lane 28 没参加，按 CUDA 编程指南读回的值未定义。
- **正确写法**：越界的 lane 也执行，带上不影响结果的值。求和时是 0，求最大值时是负无穷。这和上一章「越界的线程带 0 参加」是同一个办法。

> [!NOTE] 不要拿 activemask 当 mask
> `__activemask()` 返回「此刻恰好在执行的 lane」，看起来正合适，但它不是会合点。两个本该一起到的 lane 可能一先一后，它只报告先到的那些。要在一个明确的会合点算 mask，用 `__ballot_sync`。

### 4. 投票、整数硬件归约与 cooperative groups

归约之外，warp 级还有几条常用指令：

| 指令 | 作用 | 常见用途 |
|---|---|---|
| `__ballot_sync(mask, p)` | 返回 32 位整数，第 i 位是 lane i 的 `p` | 配合 `__popc` 数出多少个 lane 满足条件，配合 `__ffs` 找第一个；压缩稀疏数据、top-k 分桶 |
| `__any_sync` / `__all_sync` | 有没有任一 / 是不是全部满足 | 判断整个 warp 要不要走慢路径，避免分支发散 |
| `__reduce_add_sync`、`min`、`max`、`and`、`or`、`xor` | 一条指令完成 warp 内归约，sm_80 起，**只支持 32 位整数** | 计数、直方图、合并掩码；浮点仍要 5 步 shuffle |

Table: 投票与整数硬件归约

**cooperative groups** 是官方提供的另一种写法，把「一组线程」当成对象，不用手写 lane 编号：

```cpp title="cooperative groups 版 warp 归约"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

__device__ float warp_sum_cg(float v) {
  cg::thread_block block = cg::this_thread_block();
  cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
  return cg::reduce(warp, v, cg::plus<float>());   // 所有 lane 得到结果
}
```

**说明**：

- `tiled_partition<32>` 把 block 切成 32 个线程一组，就是 warp。写成 `<16>` 或 `<8>`，可以在半个或四分之一个 warp 上归约，适合一行只有十几个元素的情况。
- 归约 `int` 时会用上面的硬件指令，归约 `float` 时展开成 shuffle。
- `block.sync()` 等价于 `__syncthreads()`。
- 它更好读，但 PyTorch 和 vLLM 的 kernel 大多直接用 `__shfl_*_sync`，所以本系列也用后者。

## 五、reduction 的六个版本

任务：一个 block 有 1024 个线程，每个线程手里有一个 float，已经放进共享内存数组 `sdata[tid]` 并等齐，要把它们加成一个数。grid 里有多个 block 时，每个 block 得到自己那一段的部分和，怎样再合起来是[第六章](#六原子操作与跨-block-汇总)的事。

下面的思路来自 Harris（2007，《Optimizing Parallel Reduction in CUDA》），用现在的 shuffle 指令重写。每一版只改一处。

### 1. v1：两两相加，隔位取人

```cpp title="v1：交错寻址 + 取模分支"
// v1: interleaved addressing, divergent branch
for (int s = 1; s < blockDim.x; s *= 2) {
  if (tid % (2 * s) == 0) sdata[tid] += sdata[tid + s];
  __syncthreads();
}
// 结果在 sdata[0]
```

第一轮编号为偶数的线程加上右边相邻的一个，第二轮编号是 4 的倍数的线程加上隔 2 个的一个，10 轮之后 `sdata[0]` 是总和。它有两个毛病：

- **分支发散**：第一轮每个 warp 里一半线程在干活，第二轮 1/4，再往后更少，但 warp 照样要走一遍。
- **取模**：整数取模在 GPU 上不是一条指令，每轮都要算。

> [!NOTE] v1 有没有 bank conflict
> 很多资料说有，其实没有。活跃线程隔 $$2s$$ 个，读的是 `sdata[tid]` 和 `sdata[tid + s]`，逐轮列出来，同一个 warp 里活跃 lane 落到的 bank 互不相同。
>
> 有冲突的是 Harris 的下一版：为了消除发散和取模，把下标改成 `i = 2 * s * tid`，让前一半线程干活。这样相邻线程的地址隔 $$2s$$ 个字，$$s = 1$$ 时就要 2 趟，之后每轮翻倍。v2 换了一种编号方法，两个问题都没有。

### 2. v2：让前面的线程连续干活

```cpp title="v2：顺序寻址"
// v2: sequential addressing — no divergence within active warps, no bank conflict
for (int s = blockDim.x / 2; s > 0; s >>= 1) {
  if (tid < s) sdata[tid] += sdata[tid + s];
  __syncthreads();
}
```

第一轮前 512 个线程各加上后 512 个，第二轮前 256 个加上后 256 个，活跃的永远是最前面连续的一段：

![v1 与 v2 在 8 个元素上的归约树](/img/in-post/row-wise-reduction-shared-memory-reduction-trees.svg)

**说明**：

- 每一轮结束后，留下的数在左边是隔开的，在右边是连续的。
- $$s \ge 32$$ 时，一个 warp 要么全在干活，要么全闲着，没有发散；闲着的 warp 直接跳过。
- 连续的线程访问连续的地址，没有 bank conflict，也不用取模。
- 没有改善的是栅栏：1024 到 1 要 10 级，每级一次 `__syncthreads()`。

### 3. v3：读数据时先加一次

```cpp title="v3：加载时先加一次"
// v3: first add during global load — each block handles 2 * blockDim.x elements
unsigned i = blockIdx.x * (blockDim.x * 2) + tid;
float v = 0.f;
if (i < n)              v += in[i];
if (i + blockDim.x < n) v += in[i + blockDim.x];
sdata[tid] = v;
__syncthreads();
// 然后接 v2 的循环
```

v2 的第一轮是 512 个线程各做一次加法，还要过一次共享内存和栅栏。如果每个线程读数据时就多读一个、在寄存器里加好，这一级就不要钱。一个 block 因此能处理 2048 个元素，同样的数据只要一半的 block。

单个 block 的栅栏次数没有变，还是 10 次，但摊到的数据多了一倍。这个想法推到底就是 v5。

### 4. v4：最后几级改用 shuffle

v2 循环到 $$s \le 16$$ 时，只剩第一个 warp 里的一部分线程在干活，却还要整个 block 等 5 次。这 5 级都在一个 warp 里，正好用 shuffle：

```cpp title="v4：shared 树到 32，再 warp shuffle"
// v4: shared-memory tree down to 32, then warp shuffle
for (int s = blockDim.x / 2; s > 32; s >>= 1) {
  if (tid < s) sdata[tid] += sdata[tid + s];
  __syncthreads();
}
if (tid < 32) {
  float v = sdata[tid] + sdata[tid + 32];          // s = 32 这一级
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, off);   // s = 16..1
  if (tid == 0) sdata[0] = v;
}
```

栅栏从 10 次减到 4 次（$$s = 512, 256, 128, 64$$）。$$s = 32$$ 那一级只需要第一个 warp 再读一次共享内存，读完就全在寄存器里了。这里用 `down`，因为只有线程 0 要结果。

### 5. v5：每个线程先加很多个

v3 让每个线程多加 1 个元素，为什么不多加一些？把 grid 固定下来，每个线程用 [grid-stride 循环](/memory-coalescing-and-elementwise-kernels.html#5-grid-stride-loopgrid-不必等于元素数)把分给自己的元素全加完，再走 v4 的树：

```cpp title="v5：grid-stride 加载后再走 v4 树"
// v5: grid-stride load, many elements per thread, then v4 tree
float v = 0.f;
for (unsigned i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x)
  v += in[i];
sdata[tid] = v;
__syncthreads();
// 然后接 v4
```

树还是那棵树，但每个 block 只走一次，每个线程手里已经是几十、几百个数的和。大部分加法发生在寄存器里，没有任何通信。这部分就是 elementwise 的访存方式，配上上一篇的向量化读取，就能接近带宽上限。

总加法次数仍然是 $$n - 1$$，和串行一样多，没有因为并行而多做。算法书上叫 Brent 定理：$$p$$ 个处理器，时间是 $$O(n/p + \log p)$$。

### 6. v6：两级 shuffle，现在通用的写法

v4 是先用共享内存从 1024 合到 32，再在一个 warp 里 shuffle。反过来更省：**先让每个 warp 用 shuffle 把自己的 32 个数合成 1 个，32 个 warp 得到 32 个数，写进共享内存，再由第一个 warp 用 shuffle 合成 1 个。**

```cpp title="v6：warp_reduce_sum 两级 shuffle"
// v6: two-level warp shuffle — 1 (or 2) __syncthreads() for the whole block
__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;                                   // 32 个 lane 都持有总和
}

__device__ float block_reduce_sum_v6(float v, float* shared /* >= 32 floats */) {
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;
  v = warp_reduce_sum(v);                     // 级 1：warp 内 5 步 shuffle
  if (lane == 0) shared[wid] = v;             // 每个 warp 写一个部分和
  __syncthreads();                            // 唯一必需的 block 级同步
  v = (threadIdx.x < nwarps) ? shared[lane] : 0.f;
  if (wid == 0) v = warp_reduce_sum(v);       // 级 2：warp 0 再 5 步 shuffle
  return v;                                   // 只有 warp 0 的结果有效
}
```

```mermaid
%% 图：两级 shuffle 归约：每个 warp 先 5 步 shuffle 归约到 1，32 个部分和经 shared 再由 warp 0 归约
flowchart TB
    classDef w fill:#dbeafe,stroke:#1d4ed8
    classDef sh fill:#fef9c3,stroke:#a16207
    classDef r fill:#dcfce7,stroke:#15803d
    subgraph L1["级 1：每个 warp 用 5 步 shuffle 归约自己的 32 个值（无 shared、无 sync）"]
        direction LR
        W0["<b>warp 0</b><br/>32 → 1"]:::w ~~~ W1["<b>warp 1</b><br/>32 → 1"]:::w ~~~ Wd["…"]:::w ~~~ W31["<b>warp 31</b><br/>32 → 1"]:::w
    end
    L1 -->|"lane 0 各写一个部分和"| SH["<b>shared[32]：32 个部分和</b><br/>__syncthreads() ×1"]:::sh
    SH -->|"warp 0 读 32 个值"| L2["<b>级 2：warp 0 再 5 步 shuffle</b><br/>32 → 1"]:::w
    L2 --> R["<b>block 总和</b><br/>（warp 0 的所有 lane 都持有）"]:::r
```

**说明**：

- 整个 block 只需要 1 次 `__syncthreads()`、128 字节共享内存和 10 步 shuffle。
- 这里用 `xor`，每个 lane 都拿到结果。返回时第一个 warp 的 32 个线程都有总和，其他 warp 没有；整个 block 都要用的话，再写回共享内存、等齐一次。
- 连续调用两次时要多加一次栅栏。第二次的 `shared[wid] = v` 可能抢在有人读完上一次的 `shared[lane]` 之前写进去，所以写之前先等齐。PyTorch 的实现就是这样（[第九章](#2-pytorchblockreducesum-与-rms_norm)）。

### 7. 六版对比

| 版本 | 改了什么 | 一个 block 的栅栏 | 经过共享内存 | 去掉的代价 |
|---|---|---:|---|---|
| v1 | 隔位取人 | 10 | 10 级 | — |
| v2 | 活跃线程连续 | 10 | 10 级 | 发散、取模 |
| v3 | 读数据时先加一次 | 10 | 10 级 | 一半的 block |
| v4 | 最后 5 级用 shuffle | 4 | 4 级，再读一次 | 6 次栅栏 |
| v5 | 每线程先加很多个 | 4 | 同 v4，按元素数摊薄 | 每个 block 的固定开销 |
| v6 | 先 shuffle，再汇总，再 shuffle | 1 | 32 个 float | 几乎全部栅栏和共享内存流量 |

Table: reduction 六个版本对比（1024 个线程的 block，不计最初装载后的那次栅栏）

实际用的是 **v5 的读法加 v6 的合并**。回到核心问题：

- **共享内存**解决跨 warp 的汇总：不同的 warp 只能在这里交换数据，v6 把交换的量压到 32 个数；
- **warp shuffle** 解决 warp 内的合并：一次栅栏都不需要。

PyTorch、vLLM，以及 [CUB](# "tip: NVIDIA 的 CUDA C++ 并行原语库，提供 warp / block / device 级的 reduce、scan、sort 等原语") 的 block 归约都是这个结构。

## 六、原子操作与跨 block 汇总

### 1. 原子加的两个代价

`atomicAdd(addr, v)` 保证「读出、加上、写回」不会被别的线程打断，任何线程、任何 block 都可以往同一个地址加。写起来最简单，但有两个代价。

**代价一：排队。** 同一个地址上的原子操作只能一个接一个做。256 个线程加同一个数，就是 256 次串行。对 HBM 地址的原子操作在 L2 完成，对共享内存的在 SM 内完成，后者近一些，但同一地址一样要排队。

**代价二：浮点结果不可复现。** 浮点加法每次都要舍入，$$(a + b) + c$$ 不一定等于 $$a + (b + c)$$。谁先加由硬件调度决定，每次运行都可能不同，和的最后几位也就不同。整数没有这个问题。

> [!NOTE] Java 经验参照：DoubleStream.sum() 的结果为什么会变
> `DoubleStream.sum()` 的 Javadoc 写明：浮点和取决于加法的顺序，这个方法有意不规定顺序，所以同一组输入的输出可能不同。原子加不可复现是同一个原因。
>
> 对不上的地方：Java 不规定顺序，是为了让实现可以用补偿求和等办法减小误差；`atomicAdd` 只是按到达的先后做普通加法，误差不会变小。

### 2. 一个输出要几个 block 分担时

一行特别长时，一个 block 加不过来，要几个 block 各加一段。这时必须跨 block 汇总，有三种做法：

| 做法 | 怎么合 | 结果可复现吗 |
|---|---|---|
| 每个 block 把部分和 `atomicAdd` 到输出 | 一个输出只有几十个 block 时，排队不算严重 | 整数可以，浮点不可以 |
| 每个 block 把部分和写进 HBM 上的数组，再 launch 一个小 kernel 归约 | 多一次 launch，几微秒 | 可以 |
| 同上写数组，但用原子操作**数一数到了几个**，由最后到达的 block 接着归约 | 不用第二次 launch | 可以 |

Table: 跨 block 汇总的三种做法

第三种是 PyTorch 通用归约的做法：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Reduce.cuh 跨 block 的一级：各 block 写 staging buffer，原子计数选出最后到达的 block 做最终归约
flowchart TB
    classDef b fill:#dbeafe,stroke:#1d4ed8
    classDef g fill:#fef9c3,stroke:#a16207
    classDef r fill:#dcfce7,stroke:#15803d
    classDef gray fill:#f3f4f6,stroke:#6b7280
    subgraph blocks["同一个输出由 gridDim.y 个 block 分担，各自先做 thread + block 归约"]
        direction LR
        B0["<b>block y=0</b><br/>部分和 p0"]:::b ~~~ B1["<b>block y=1</b><br/>部分和 p1"]:::b ~~~ Bd["…"]:::b ~~~ Bn["<b>block y=n-1</b><br/>部分和 p(n-1)"]:::b
    end
    blocks -->|"写 staging#91;y#93;，然后 __threadfence()"| ST["<b>global staging buffer</b><br/>p0, p1, …, p(n-1)"]:::g
    ST --> AT["<b>原子计数</b><br/>• prev = atomicAdd(semaphores#91;x#93;, 1)<br/>• 原子只用来计数，不累加浮点"]:::g
    AT -->|"prev < n-1"| EX["<b>不是最后一个到达的 block</b><br/>直接退出"]:::gray
    AT -->|"prev == n-1"| LAST["<b>最后到达的 block</b><br/>• 读回全部 n 个部分和<br/>• 再做一次树形归约（顺序固定，结果确定）"]:::r
    LAST --> OUT["写最终输出"]:::r
```

**说明**：

- 原子操作加的是整数计数，只用来判断「我是不是最后一个」。
- 部分和放在各自固定的格子里。谁最后到不一定，但读回来的顺序是固定的，所以结果可复现。
- `__threadfence()` 保证先看到部分和、再看到计数加 1，否则最后那个 block 可能读到还没写好的格子。

规则可以归纳成三条：

1. block 内用 shuffle 和共享内存做树形归约，不用原子操作；
2. 跨 block 时，用原子操作计数，不用它累加浮点数；
3. 成千上万个线程往同一个地址加，任何时候都要避免。

## 七、一行交给一个 block，还是一个 warp

RMSNorm、softmax、LayerNorm 都是**按行归约**：输入有 $$R$$ 行，每行 $$d$$ 个元素，每行独立算出一个数，再用到这一行上。一行可以交给一个 block，也可以交给一个 warp：

![block-per-row 与 warp-per-row 的线程分配](/img/in-post/row-wise-reduction-shared-memory-row-mapping.svg)

| | 一行一个 block | 一行一个 warp |
|---|---|---|
| grid 大小 | $$R$$ | $$\lceil R / \text{每 block 的 warp 数} \rceil$$ |
| 每个线程分到 | $$d / T$$ 个元素，T 是 block 的线程数 | $$d / 32$$ 个元素 |
| 归约 | 两级 shuffle | 一级 shuffle，5 步 |
| 共享内存 | 32 个 float | 不用 |
| 栅栏 | 1 到 3 次 | 0 次 |
| 越界怎么处理 | 越界的元素当作 0 | 越界的行，整个 warp 直接 `return` |

Table: 一行一个 block 与一行一个 warp

一行一个 warp 时可以直接 `return`，因为「这一行存不存在」对整个 warp 是一样的，不会有人在 shuffle 里等不到。

**怎么选，看一行放不放得进一个 warp 的寄存器。** 一行一个 warp 又快又简单，但 32 个线程要装下整行，行越长，每个线程用的寄存器越多，能同时驻留的 warp 就越少：

| $$d$$ | 每个 lane 留几个 float | 每线程寄存器 | 每 SM 驻留几个 warp | 选择 |
|---:|---:|---:|---:|---|
| 1024 | 32 | 48 | 40 | 一行一个 warp |
| 2048 | 64 | 80 | 24 | 一行一个 warp，PyTorch 的 softmax 以这里为界 |
| 4096 | 128 | 168 | 12 | 一行一个 block |
| 128256 | 4008 | 放不下，上限 255 | — | 一行一个 block，而且要重读 |

Table: 行长与选择（BF16 输入、转成 float 留在寄存器；寄存器数是《按行归约（下）》里 warp 版 softmax 的编译结果，128 线程的 block）

**说明**：

- 驻留数由寄存器决定：每个 SM 有 65536 个寄存器，$$d = 4096$$ 时一个 128 线程的 block 要 $$168 \times 128 = 21504$$ 个，只放得下 3 个 block、12 个 warp，占用率 19%。
- 同样的 4096 个元素交给 256 个线程，每个线程只有 16 个，BF16 不转换时只占 8 个寄存器。
- 分界不是硬性的。vLLM 和 PyTorch 的 norm 不管多长都是一行一个 block，见[第九章](#九读源码)。

**行数很少时，还要多看一眼 grid。** 推理的 prefill 一次有几千到几万行，足够填满 108 个 SM。decode 每个请求只有一行，一共几十行，一行一个 block 就只有几十个 block，大部分 SM 闲着。这时瓶颈不是带宽，而是一行要多久算完。把 block 放大，让更多线程分担一行，能缩短这个时间。vLLM 就在行数少于 256 时把 block 放大，这个选择带来的副作用在[第十章](#十归约顺序变了和就变)。

## 八、实践：RMSNorm

下面的代码用 NVCC 13.2.0（`-O3 -arch=sm_80`）编译过，没有在 GPU 上运行。

### 1. 为什么输入是 BF16，却要用 FP32 累加

BF16 只有 8 位有效数字。把 4096 个 1 加起来：

![4096 个 1 在 BF16 与 FP32 累加器里逐个相加](/img/in-post/row-wise-reduction-shared-memory-bf16-stall.svg)

真实的数据也一样。用 Python 模拟 4096 个标准正态随机数的平方和，精确值约 4077，BF16 逐个累加停在 2016，只有一半。分给 256 个线程再两两合并，误差能降到 0.4% 以内，但误差大小要看怎么拆，不能依赖它。

所以：**输入读进来先转 FP32，平方、累加、缩放都用 FP32，最后写出时舍入一次。** 转换是一条指令，代价可以忽略。还有两个细节：

- $$\epsilon$$ 加在均方上、再开方，不是开方之后再加。Llama 系列用 $$10^{-5}$$ 或 $$10^{-6}$$。
- 开方取倒数用 `rsqrtf`，误差约 2 个 FP32 的 [ulp](# "tip: unit in the last place，末位单位：某个浮点数与相邻可表示数之间的间距")，对 BF16 输出足够。

### 2. 归约模板

把 v6 写成可以反复调用的函数，返回值对 block 里所有线程都有效：

```cpp title="reduce_utils.cuh：warp_reduce_sum 与 block_reduce_sum"
// reduce_utils.cuh
template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;                              // 32 个 lane 都持有结果
}

// 要求：blockDim.x 是 32 的倍数且 <= 1024，shared 至少 32 个 T
template <typename T>
__device__ __forceinline__ T block_reduce_sum(T v, T* shared) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  v = warp_reduce_sum(v);
  // !ref sync-prev
  __syncthreads();
  if (lane == 0) shared[wid] = v;
  // !ref sync-parts
  __syncthreads();
  v = (threadIdx.x < nwarps) ? shared[lane] : T(0);
  if (wid == 0) v = warp_reduce_sum(v);
  if (threadIdx.x == 0) shared[0] = v;
  // !ref sync-bcast
  __syncthreads();
  return shared[0];
}
```

**说明**：

- [第一次栅栏](#sync-prev)防止连续调用时，覆盖上一次还没读完的数；
- [第二次](#sync-parts)让各个 warp 的部分和可见；
- [第三次](#sync-bcast)广播最终结果。只有线程 0 需要结果时，可以去掉它和前面的写回。

### 3. RMSNorm kernel

取 $$d = 4096$$，一行一个 block，256 个线程，每个线程读 2 次、每次 16 字节（8 个 BF16）。整行因此留在寄存器里，缩放时不用再读。缩小到 4 个 warp、每个 warp 4 个 lane，逐步看一遍：

{% include anim.html name="row-wise-reduction-shared-memory-row-path" title="RMSNorm 一行的数据路径逐步演示（缩小为 4 warp × 4 lane、d = 32）" %}

```cpp title="rmsnorm.cu：一行一个 block，每线程一次读 8 个 BF16"
// rmsnorm.cu
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "reduce_utils.cuh"

// 要求 d == BLOCK * 8 * ITERS，in / out / gamma 按 16 字节对齐
template <int BLOCK, int ITERS>
__global__ void __launch_bounds__(BLOCK)
rmsnorm_bf16_kernel(__nv_bfloat16* __restrict__ out,
                    const __nv_bfloat16* __restrict__ in,
                    const __nv_bfloat16* __restrict__ gamma, int d, float eps) {
  static_assert(BLOCK % 32 == 0 && BLOCK <= 1024, "bad BLOCK");
  __shared__ float red[32];
  const size_t row = blockIdx.x;
  const uint4* in_v = reinterpret_cast<const uint4*>(in + row * d);
  const uint4* g_v  = reinterpret_cast<const uint4*>(gamma);
  uint4* out_v      = reinterpret_cast<uint4*>(out + row * d);

  // !ref load +3
  uint4 buf[ITERS];
#pragma unroll
  for (int it = 0; it < ITERS; ++it)
    buf[it] = in_v[threadIdx.x + it * BLOCK];

  float ss = 0.f;
#pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&buf[it]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      // !ref fp32 +1
      const float2 f = __bfloat1622float2(p2[j]);
      ss += f.x * f.x + f.y * f.y;
    }
  }
  // !ref reduce +1
  ss = block_reduce_sum(ss, red);
  const float rstd = rsqrtf(ss / (float)d + eps);

  // !ref write
#pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    const int idx = threadIdx.x + it * BLOCK;
    const uint4 gk = g_v[idx];
    uint4 ok;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&buf[it]);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&gk);
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ok);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 x = __bfloat1622float2(x2[j]);
      const float2 w = __bfloat1622float2(w2[j]);
      o2[j] = __floats2bfloat162_rn(x.x * rstd * w.x, x.y * rstd * w.y);
    }
    out_v[idx] = ok;
  }
}

// 只实例化了 2048 / 4096 / 8192；其他 d 返回 false，由调用方报错
bool rmsnorm_bf16(__nv_bfloat16* out, const __nv_bfloat16* in,
                  const __nv_bfloat16* gamma, int rows, int d, float eps,
                  cudaStream_t stream) {
  if (rows == 0) return true;                      // grid 为 0 是非法配置
  constexpr int BLOCK = 256;
  const dim3 grid(rows), block(BLOCK);
  switch (d) {
    case 2048: rmsnorm_bf16_kernel<BLOCK, 1><<<grid, block, 0, stream>>>(out, in, gamma, d, eps); return true;
    case 4096: rmsnorm_bf16_kernel<BLOCK, 2><<<grid, block, 0, stream>>>(out, in, gamma, d, eps); return true;
    case 8192: rmsnorm_bf16_kernel<BLOCK, 4><<<grid, block, 0, stream>>>(out, in, gamma, d, eps); return true;
    default: return false;
  }
}
```

**说明**：

- [先把读都发出去](#load)，再开始算。一个 warp 一条读指令搬 512 字节，地址连续；整行 8 KB 同时在飞。
- [转成 FP32 再平方累加](#fp32)，这里全是寄存器运算。
- [两级 shuffle 归约](#reduce)之后，256 个线程都拿到同一个 `rstd`。
- [第二遍](#write)用寄存器里的 `buf`，不重读输入。
- 编译结果是每线程 32 个寄存器、128 字节共享内存。$$32 \times 256 = 8192$$ 个寄存器一个 block，65536 个正好放 8 个 block、2048 个线程，占用率 100%。

第二遍也可以不留在寄存器、直接重读输入。8 KB 的行刚读过，还在 L2 里，不增加 HBM 流量，只多等一次 L2。vLLM 就是这样写的，好处是 $$d$$ 可以任意，不需要为每个 $$d$$ 编译一份。

### 4. 和残差加融合

Transformer 每一层里，norm 前面总有一次残差加：

```python title="残差加与 RMSNorm 相邻"
h = h + attn_out          # 残差加，h 后面还要用
x = rmsnorm(h) * gamma    # 下一个子层的输入
```

分开是两个 kernel。合成一个，`h` 加完就在寄存器里，不用再从 HBM 读回来：

![加残差与 RMSNorm 分开和融合时每个元素的 HBM 流量](/img/in-post/row-wise-reduction-shared-memory-residual-fusion.svg)

流量少 20%，还少一次 launch。改动只在第一遍，其余和上面的 kernel 一样：

```cpp title="add_rmsnorm：第一遍边加边写回，同时累加平方和（节选）"
// h_v：残差流，就地更新；x_v：输入 attn_out，最后被写成归一化的结果
for (int it = 0; it < ITERS; ++it) {
  const int idx = threadIdx.x + it * BLOCK;
  const uint4 a = h_v[idx], b = x_v[idx];
  const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
  __nv_bfloat162* s2 = reinterpret_cast<__nv_bfloat162*>(&buf[it]);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 p = __bfloat1622float2(a2[j]), q = __bfloat1622float2(b2[j]);
    s2[j] = __floats2bfloat162_rn(p.x + q.x, p.y + q.y);
    const float2 s = __bfloat1622float2(s2[j]);     // 用舍入后的值，和分开算一致
    ss += s.x * s.x + s.y * s.y;
  }
  h_v[idx] = buf[it];
}
```

vLLM 的 `fused_add_rms_norm` 就是这个 kernel，第九章会读到。

### 5. 测试

用 `load_inline` 接进 PyTorch。前面两个文件直接读进来，只需要再写绑定：

<details markdown="1"><summary>展开 test_rmsnorm.py：绑定、正确性测试与计时（约 70 行）</summary>

```python title="test_rmsnorm.py：绑定、正确性测试与计时"
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

src = open("reduce_utils.cuh").read() + open("rmsnorm.cu").read().replace(
    '#include "reduce_utils.cuh"', "")

bind = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

static bool aligned16(const at::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

at::Tensor rmsnorm(at::Tensor x, at::Tensor gamma, double eps) {
  TORCH_CHECK(x.is_cuda() && gamma.device() == x.device(), "inputs must be on the same GPU");
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous() && gamma.is_contiguous(), "need contiguous [rows, d]");
  TORCH_CHECK(gamma.numel() == x.size(1), "gamma must have d elements");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && gamma.scalar_type() == at::kBFloat16, "need bf16");
  TORCH_CHECK(aligned16(x) && aligned16(gamma), "need 16-byte alignment");
  const c10::cuda::CUDAGuard guard(x.device());
  auto y = at::empty_like(x);
  const bool ok = rmsnorm_bf16(
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(gamma.data_ptr<at::BFloat16>()),
      x.size(0), x.size(1), (float)eps, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(ok, "d must be 2048, 4096 or 8192");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
"""

ext = load_inline(
    name="rmsnorm_ext",
    cpp_sources="at::Tensor rmsnorm(at::Tensor x, at::Tensor gamma, double eps);",
    cuda_sources=src + bind,
    functions=["rmsnorm"],
    extra_cuda_cflags=["-O3"],
)

def reference(x, gamma, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
            * gamma.float()).to(torch.bfloat16)

torch.manual_seed(0)
for d in (2048, 4096, 8192):
    gamma = torch.randn(d, device="cuda", dtype=torch.bfloat16)
    for rows in (1, 7, 255, 256, 1000):
        x = torch.randn(rows, d, device="cuda", dtype=torch.bfloat16) * 3
        torch.testing.assert_close(ext.rmsnorm(x, gamma, 1e-5), reference(x, gamma, 1e-5))

# 计时：bench 与 report 见《访存合并与 elementwise kernel》
rows, d = 8192, 4096
x = torch.randn(rows, d, device="cuda", dtype=torch.bfloat16)
gamma = torch.randn(d, device="cuda", dtype=torch.bfloat16)
nbytes = 2 * x.numel() * 2                      # 读 x、写 y
report("ours", bench(lambda: ext.rmsnorm(x, gamma, 1e-5)), nbytes)
report("F.rms_norm", bench(lambda: F.rms_norm(x, (d,), gamma, 1e-5)), nbytes)
```

</details>

`assert_close` 对 BF16 的默认容差是相对 1.6e-2，大约 2 到 4 个 BF16 ulp。归约的先后不同会让 `rstd` 差最后一位，舍入后可能差 1 个 ulp，在容差之内。

### 6. 应看到的量级

| 写法 | 每元素 HBM 字节 | 下界 | 估计 |
|---|---:|---:|---|
| 求平方和、缩放分成两个 kernel | 6 | 101 µs | 110–130 µs |
| 本章的 kernel | 4 | 67 µs | 75–85 µs，带宽的 80–90% |
| `F.rms_norm`，`gamma` 也是 BF16 | 4 | 67 µs | 和上一行同一区间 |
| 残差加 + RMSNorm，分开 | 10 | 168 µs | 185–210 µs |
| 残差加 + RMSNorm，融合 | 8 | 134 µs | 150–170 µs |

Table: 8192 × 4096 BF16 的 RMSNorm（A100，估计，非实测）

自己跑的时候，如果明显偏慢，按这个次序查：

- **到了 150 µs 以上**：用 `cuobjdump -sass` 看有没有 `LDG.E.128`，确认向量化生效；再看 `F.rms_norm` 的 `gamma` 是不是 FP32，dtype 不一致时它会退回多个算子拼起来的实现（[第九章](#2-pytorchblockreducesum-与-rms_norm)）。
- **到了几百 µs**：多半是第二章表里的某一种，先看是不是有线程在串行地加。

## 九、读源码

### 1. vLLM `rms_norm_kernel`：一行一个 block

`csrc/layernorm_kernels.cu`（v0.35.0）。去掉多维下标的计算后，核心是这些：

```cpp title="csrc/layernorm_kernels.cu：rms_norm_kernel（vLLM v0.35.0，节选）"
  // !ref vl-shared
  __shared__ float s_variance;
  float variance = 0.0f;
  // ... 按 NUM_DIMS 算出 input_row 与 weight_row ...

  auto vec_op = [&variance](const vec_n_t<scalar_t, VEC_SIZE>& vec) {
#pragma unroll
    for (int i = 0; i < VEC_SIZE; ++i) {
      // !ref vl-acc +1
      float x = static_cast<float>(vec.val[i]);
      variance += x * x;
    }
  };
  auto scalar_op = [&variance](const scalar_t& val) {
    float x = static_cast<float>(val);
    variance += x * x;
  };
  vllm::vectorize_read_with_alignment<VEC_SIZE>(
      input_row, hidden_size, threadIdx.x, blockDim.x, vec_op, scalar_op);

  // !ref vl-cub +2
  using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduceStore;
  variance = BlockReduce(reduceStore).Reduce(variance, CubAddOp{}, blockDim.x);

  // !ref vl-bcast +3
  if (threadIdx.x == 0) {
    s_variance = rsqrtf(variance / hidden_size + epsilon);
  }
  __syncthreads();
  // 第二遍：重新读 input_row 与 weight_row，乘 s_variance，写 out（略）
```

**说明**：

- 一个 block 负责一行，block 的线程数由 host 侧按行数和 $$d$$ 选，规则在[第十章](#2-vllm-的线程数随行数变)。
- [转成 `float` 再平方累加](#vl-acc)。每个线程一次读 16 字节，BF16 是 8 个元素；没对齐的头尾走 `scalar_op`。
- [block 归约用 CUB](#vl-cub)。模板参数 1024 是最多支持的线程数，实际线程数运行时传进去。`TempStorage` 是它要用的共享内存，由调用方声明。
- [`Reduce` 的结果只在线程 0 有效](#vl-bcast)，所以线程 0 算出 `rsqrtf`、写进[共享内存里的一个 float](#vl-shared)，等齐后全 block 读它。
- 第二遍重读输入，不留在寄存器里，所以 $$d$$ 可以任意。

和残差融合的 `fused_add_rms_norm_kernel`，对应第八章第 4 节：

```cpp title="csrc/layernorm_kernels.cu：fused_add_rms_norm_kernel 向量化版的第一遍（vLLM v0.35.0，节选）"
  for (int idx = threadIdx.x; idx < vec_hidden_size; idx += blockDim.x) {
    int64_t id = blockIdx.x * residual_stride / width + idx;
    int64_t strided_id = blockIdx.x * vec_input_stride + idx;
    _f16Vec<scalar_t, width> temp = input_v[strided_id];
    temp += residual_v[id];
    variance += temp.sum_squares();
    residual_v[id] = temp;
  }
```

**说明**：

- 接口是就地的：`residual` 被改写成相加的结果，`input` 被改写成归一化的结果。
- `_f16Vec` 是一个 16 字节对齐的结构，装 8 个 BF16 或 FP16，`sum_squares()` 里转成 FP32 再平方。
- 第二遍重读 `residual`。它刚被同一个 block 写过，在 L2 里，不增加 HBM 流量。
- 三个指针都按 16 字节对齐、$$d$$ 和两个 stride 都是 8 的倍数时才走 `width = 8`，否则退回逐个元素处理的版本。

### 2. PyTorch：`BlockReduceSum` 与 `rms_norm`

`block_reduce.cuh` 里的 block 归约就是 v6：

```cpp title="aten/src/ATen/native/cuda/block_reduce.cuh：BlockReduceSum（PyTorch v2.14.0）"
template <typename T, typename B = Block1D>
__inline__ __device__ T BlockReduceSum(T val, T* shared) {
  const int tid = B::Tid();
  const int lid = tid % C10_WARP_SIZE;
  const int wid = tid / C10_WARP_SIZE;
  val = WarpReduceSum(val);
  // !ref pt-prev
  __syncthreads(); // prevent races when BlockReduces are called in a row.
  if (lid == 0) {
    shared[wid] = val;
  }
  __syncthreads();
  val = (tid < B::Warps()) ? shared[lid] : T(0);
  if (wid == 0) {
    val = WarpReduceSum(val);
  }
  return val;
}
```

**说明**：

- [第一次栅栏的注释](#pt-prev)说的正是 v6 末尾那个问题：连续调用两次时防止互相覆盖。
- 和第八章的模板有一处不同：`WarpReduceSum` 用的是 `down` 版 shuffle，注释写明结果只在线程 0 有效，要广播得由调用方再写一次共享内存。
- `SoftMax.cu` 里还留着一个旧的 `blockReduce`，不用 shuffle：每个线程写一格共享内存，第一个 warp 的每个线程串行读 32 格，再由线程 0 串行加完。它要 4 次栅栏；新写法连广播一共 3 次。

`F.rms_norm` 在 CUDA 上走 `layer_norm_kernel.cu`，和 LayerNorm 共用一个 kernel，用模板参数 `rms_norm` 关掉求均值的部分。和 vLLM 的版本对照：

| | vLLM `rms_norm` | PyTorch `F.rms_norm` |
|---|---|---|
| 一行交给谁 | 一个 block | 一个 block |
| block 线程数 | 随行数变，256 到 1024 封顶 | 固定 128 |
| 每线程一次读 | 16 字节 | 4 个元素，BF16 是 8 字节 |
| warp 之间怎样合 | CUB | 在共享内存里两两合并，4 个 warp 合 2 级 |
| 第二遍 | 重读输入 | 重读输入 |

Table: 两个 RMSNorm 实现对照（vLLM v0.35.0，PyTorch v2.14.0）

**说明**：

- PyTorch 的向量固定取 4 个元素，源码注释说，随 dtype 变会让 float 和低精度得到不同的结果。这是为了结果一致放弃一点带宽。
- 走这个快速版本的条件是：指针都对齐到 4 个元素，$$d$$ 是 4 的倍数且不超过 $$2^{24}$$。不满足就拆成两个 kernel，一个求均方、一个缩放。
- **`weight` 和输入的 dtype 要一致。** 输入是 BF16、`weight` 是 FP32 时，`F.rms_norm` 打印一次警告，退回用 `pow`、`mean`、`rsqrt` 拼出来的实现，多出好几个 kernel。这是换成混合精度后 norm 突然变慢的常见原因。

### 3. PyTorch `Reduce.cuh`：通用归约的三级结构

`torch.sum`、`torch.mean`、`torch.var` 都走 `Reduce.cuh` 的 `ReduceOp`。它要处理任意维度和 stride，所以代码长，但结构还是前面几章讲的，只是多了跨 block 一级：

| 级 | 做什么 | 对应 |
|---|---|---|
| `thread_reduce` | 每个线程累加自己的元素。归约的是最内层的连续维、长度不小于 128 时，一次读 4 个元素，各进一个独立的累加器，加法之间不用互相等 | v5 |
| `block_x_reduce`、`block_y_reduce` | block 内归约。x 方向先用共享内存合到 32 个，再用 shuffle；y 方向只用共享内存 | v4 |
| `global_reduce` | 几个 block 分担一个输出时，写进 HBM，原子计数，最后到达的 block 收尾 | [第六章第 2 节](#2-一个输出要几个-block-分担时) |

Table: ReduceOp 的三级（PyTorch v2.14.0）

归约最内层的维时沿 x 合并，相邻线程读连续地址；归约别的维时沿 y 合并，x 方向的线程各管一个输出，读到的地址仍然连续。

跨 block 一级里，判断「我是不是最后一个」的代码：

```cpp title="aten/src/ATen/native/cuda/Reduce.cuh：mark_block_finished（PyTorch v2.14.0）"
  C10_DEVICE bool mark_block_finished() const {
    __shared__ bool is_last_block_done_shared;

    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
      int prev_blocks_finished = atomicAdd(&semaphores[blockIdx.x], 1);
      is_last_block_done_shared = (prev_blocks_finished == gridDim.y - 1);
    }

    __syncthreads();

    return is_last_block_done_shared;
  }
```

`atomicAdd` 返回加之前的值，所以看到 `gridDim.y - 1` 的就是最后一个。HBM 上那两个数组在几个时刻的内容：

![Reduce.cuh 跨 block 一级的 staging buffer 与 semaphores：最后到达的 block 写入前、写入后与读回](/img/in-post/row-wise-reduction-shared-memory-reduce-staging.svg)

**说明**：

- `cta_buf` 放部分和，图里是沿 x 归约的情形，每个 block 写一格；只沿 y 归约时每个 block 写 `blockDim.x` 格。
- `semaphores` 每个输出一个 `int`，只记到了几个 block，launch 之前清零。
- 谁最后到不固定，图里是 `(0, 2)`。但线程 i 总是读第 i 格，加法的先后不受影响。
- 部分和比线程多时，线程 i 每隔 `blockDim.x * blockDim.y` 格再读一个，先在寄存器里合并。

一个输出切成几份，由 host 侧的 `setReduceConfig` 决定：

```cpp title="aten/src/ATen/native/cuda/Reduce.cuh：setReduceConfig 决定 ctas_per_output（PyTorch v2.14.0，节选）"
  const int blocks_per_sm = max_threads_per_mp / config.num_threads;
  const int target_grid_size = num_mp * blocks_per_sm;
  int grid = config.grid().x;
  // !ref split
  if (config.input_mult[1] != 0 && config.values_per_thread() >= max_values_per_thread && grid <= target_grid_size) {
    // !ref ctas +2
    int ctas_per_output1 = div_up(target_grid_size, grid);
    int ctas_per_output2 = div_up(config.values_per_thread(), min_values_per_thread);
    int ctas_per_output3 = div_up(config.values_per_thread(), max_values_per_thread);
    config.ctas_per_output = std::clamp<int>(ctas_per_output1, ctas_per_output3, ctas_per_output2);
    // ...
  }
```

**说明**：

- [切不切](#split)：每个线程要处理至少 256 个元素，并且 block 数还填不满整卡，才切。
- [切几份](#ctas)：先看填满整卡要几份，再限制在一个范围里，让每个线程分到的元素在 16 到 256 个之间。
- `grid` 是输出的个数，也就是行数。**行越少，每行切得越碎。** 下一章会用到这一点。

## 十、归约顺序变了，和就变

### 1. 同样 8 个数，三种和

第六章说原子加不可复现：同一个输入跑两次，结果可能不同。这里是另一种情况：kernel 里没有原子操作，同一个 batch 跑多少次都一样，但**同一行换一个 batch，和就变了**。

取一行的 8 个平方值：第一个是 $$2^{24}$$，其余 7 个是 1，精确和是 16777223。FP32 有 24 位有效数字，在 $$2^{24}$$ 往上只能存偶数，$$2^{24} + 1$$ 会舍入回 $$2^{24}$$。

把 8 个数轮流分给 $$T$$ 个线程，每个线程先串行加，再两两合并：

| 线程数 $$T$$ | 每个线程的部分和 | 合并结果 |
|---:|---|---:|
| 4 | $$2^{24}$$、2、2、2 | $$2^{24} + 6 = 16777222$$ |
| 2 | $$2^{24}$$、4 | $$2^{24} + 4 = 16777220$$ |
| 1 | $$2^{24}$$ | $$2^{24} = 16777216$$ |

Table: 同一行 8 个平方值在不同线程数下的 FP32 和

**说明**：

- 4 个线程：线程 0 加 $$2^{24} + 1$$ 时丢了一个 1；另外三个线程各得 2，合并时没有损失。
- 2 个线程：线程 0 有 4 个数，丢了三个 1。
- 1 个线程：七个 1 全丢了。

精确和舍入到 FP32 是 16777224，三个结果都不等于它。线程数一变，每个线程分到的数就变，加法的先后也变，和就跟着变。

真实数据的差别没有这么大，只在 FP32 的最后一两位。经过开方、乘 $$\gamma$$、舍入成 BF16，多数时候看不出来，偶尔会让某个输出差 1 个 BF16 ulp。这一位在后面几十层里传下去，如果最后两个候选 token 的分数很接近，就可能选出不同的 token。

### 2. vLLM 的线程数随行数变

线程数为什么会变？看 vLLM 怎样启动上一章那个 kernel：

```cpp title="csrc/layernorm_kernels.cu：rms_norm 的启动参数（vLLM v0.35.0，节选）"
  // For large num_tokens, use smaller blocks to increase SM concurrency.
  const bool batch_invariant_launch = vllm::vllm_is_batch_invariant();
  // !ref maxblk +1
  const int max_block_size =
      batch_invariant_launch ? 1024 : ((num_tokens < 256) ? 1024 : 256);
  dim3 grid(num_tokens);
  // ...
          const int calculated_vec_size =
              std::gcd(16 / sizeof(scalar_t), hidden_size);
          // !ref blk +1
          const int block_size =
              std::min(hidden_size / calculated_vec_size, max_block_size);
```

**说明**：

- [线程数的上限看行数](#maxblk)：少于 256 行是 1024，否则是 256。理由在第七章末尾：行少时让更多线程分担一行，行多时用小 block 让更多行同时算。
- [实际线程数](#blk)不超过一行的向量数。$$d = 4096$$ 的 BF16 一行是 512 个 16 字节的向量，所以 1–255 行时是 512 个线程、每线程 8 个元素；256 行起是 256 个线程、每线程 16 个元素。

所以同一行放在 1 行的 batch 里和放在 300 行的 batch 里，加法的先后不同：

![vLLM v0.35.0 的 rms_norm 按 num_tokens 选线程数时同一行平方和的累加顺序（示意，FP32）](/img/in-post/row-wise-reduction-shared-memory-batch-invariance.svg)

**说明**：

- 图里用 4 个和 2 个线程代表 512 个和 256 个；一格代表一个线程一次读的那段向量。
- CUB 实际是先在 warp 内归约、再跨 warp，图里画成两两合并，是简化。

这不是 RMSNorm 特有的。只要 host 侧按形状选拆法，就可能换掉加法的先后：

- **行少时一行切给几个 block**：上一章 `Reduce.cuh` 的 `ctas_per_output` 就看行数。[GEMM 的 split-K](/gemm-from-naive-to-tiled.html#十一m-很小时) 和 [decode attention 的 split-KV](/attention-kernels-flashattention-and-pagedattention.html#4-手写版-v2每-512-个-token-一段) 是同一个做法。
- **按地址选快路径**：`fused_add_rms_norm` 对齐时一次把 8 个平方加成一个数再累加，没对齐时逐个累加，先后不同。它看的是地址和 $$d$$，一般不随 batch 变。

### 3. 怎样写才不随 batch 变

同一行不论和谁一起算，结果都逐位相同，这叫**批不变**（batch invariance）。它比「跑两次结果一样」更严：上面 vLLM 的 kernel 每次运行都一样，但不是批不变的。要做到批不变，需要满足四条：

1. 一行从头到尾由一个 block 或一个 warp 算完，不跨 block 切；
2. 线程数、每个线程分到哪些元素、一次读几个，只由 $$d$$ 决定，不看行数；
3. 合并的次序写死；
4. 不用浮点原子加。

第八章的 `rmsnorm_bf16` 四条都满足：线程数是编译时的常量 256，行数只决定开多少个 block。PyTorch 的 `F.rms_norm` 固定 128 个线程，在同一条路径上也满足。vLLM 设置环境变量 `VLLM_BATCH_INVARIANT=1` 时，上面代码里的上限固定成 1024，也不再看行数。

检查批不变，比的是逐位相同，不能用容差。取分界 256 的两侧，同样的前 255 行，单独算一次，混进 300 行再算一次：

```python title="批不变的逐位测试"
x = torch.randn(300, 4096, device="cuda", dtype=torch.bfloat16)
gamma = torch.randn(4096, device="cuda", dtype=torch.bfloat16)

out_small = ext.rmsnorm(x[:255], gamma, 1e-6)   # 255 行
out_large = ext.rmsnorm(x, gamma, 1e-6)         # 300 行
torch.testing.assert_close(out_small, out_large[:255], atol=0, rtol=0)
```

### 4. 代价

批不变是用一种拆法跑所有的形状，失去的是按形状挑出来的快路径：

| 固定了什么 | 失去什么 | 什么时候明显 |
|---|---|---|
| 线程数不随行数变 | 固定成大 block：512 个线程的 block 每个 SM 只能驻留 4 个，256 个线程的能驻留 8 个<br/>固定成小 block：行少时每行分担的线程少 | 大：行很多的 prefill<br/>小：只有几十行的 decode |
| 一行不跨 block 切 | 行少、行长时 SM 填不满 | 长行归约；行数少的 GEMM，不能 split-K |
| KV 方向不切，或每份大小固定 | 请求少、上下文长时，SM 填不满 | decode 的 attention |
| 不用按地址选的向量化版本 | 每线程一次只读 2 字节，在飞的读不够 | norm 这类 memory-bound 的 kernel |

Table: 批不变的代价落在哪里

> [!NOTE] 对整个推理服务影响有多大
> Thinking Machines 在 2025-09-10 的博客[《Defeating Nondeterminism in LLM Inference》](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)里做过实验。
>
> **不做批不变会怎样**：用 vLLM 跑 Qwen3-235B-A22B-Instruct-2507，temperature 设为 0，同一个问题「Tell me about Richard Feynman」生成 1000 次，得到 80 种不同的回答。前 102 个 token 完全相同，从第 103 个开始分叉。
>
> **做了要多花多少时间**：单卡跑 Qwen-3-8B，1000 个请求，每个输出 90 到 110 个 token（博客没写 GPU 型号）。默认 26 秒，批不变版本 55 秒，改进 attention kernel 之后 42 秒。博客把变慢主要归于当时 FlexAttention 的集成没有充分优化；它的批不变矩阵乘只用一种 kernel 配置，比 cuBLAS 慢约 20%。
>
> **attention 要固定的是每份的大小，不是份数**：KV 长 1000 时，不能切成 4 份 250，要切成 3 份 256 加一份 232。
>
> 所以只在真正需要逐位可复现的地方打开它：强化学习里训练和推理要对得上、评测要能复现、排查问题。

## 十一、本文小结

### 1. 执行全貌回顾

一个按行归约的 kernel，数据走的是同一条路：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：按行归约的 kernel 的数据路径：HBM → 寄存器 → warp shuffle → 共享内存 → 广播 → 写回
flowchart TB
    HBM["<b>HBM 上的一行 x</b><br/>• d = 4096 的 BF16 行是 8 KiB<br/>• 读一次、写一次就是全部流量（第二章）"]
    HBM -->|"每线程一次读 16 字节"| REG["<b>每个线程寄存器里的部分和</b><br/>转成 FP32，串行加自己分到的元素（第五章 v5、第八章）"]
    REG --> WS["<b>warp 内归约：32 → 1</b><br/>5 步 __shfl_xor_sync，不要栅栏（第四章）"]
    WS --> D{"一行只交给一个 warp？<br/>看放不放得进寄存器（第七章）"}
    D -->|"是"| BC
    D -->|"否：一行一个 block"| SH["<b>共享内存里的 32 个部分和</b><br/>每个 warp 写一个，等齐后第一个 warp 读回再 shuffle（第三章、第五章 v6）"]
    SH --> BC["<b>整行的一个数，广播给每个线程</b><br/>RMSNorm 里是 rstd"]
    BC --> OUT["<b>第二遍：写出 HBM 上的 y</b><br/>x 乘 rstd 与 γ（第八章）"]
    REG -.->|"线程数由 host 选"| ORD["<b>加法的先后（第十章）</b><br/>• 线程数变，和的最后几位就可能变<br/>• 只由 d 决定，结果才和 batch 无关"]
    SH -.->|"一行要几个 block 分担时"| GL["<b>HBM 上的部分和 + 原子计数</b><br/>最后到达的 block 收尾（第六章）"]
```

路上的几样东西存在不同的地方，寿命也不同。写错一处，读到的就是别人留下的数，或者卡死：

| 对象 | 谁写、何时产生 | 存在哪里 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| 输入行 $$x$$、输出行 $$y$$ | host 分配；$$y$$ 由第二遍写出 | HBM（第二遍重读时多半命中 L2） | host 管理，跨 kernel | 所有 block |
| 权重 $$\gamma$$ | 加载模型时写好 | HBM，所有行共用，读过一次后留在 L2 | 跨 kernel | 所有 block |
| 每个线程的部分和、留在寄存器里的 `buf` | 第一遍由线程自己算 | 寄存器 | 线程的寿命 | 本线程；同 warp 的 lane 可以用 shuffle 读 |
| 32 个 warp 的部分和 `red[32]` | 每个 warp 的 lane 0 在 warp 内归约之后写 | 共享内存，128 字节 | block 的寿命；不清零，不留给下一个 block | 同一个 block 的线程，等齐之后 |
| 广播的整行标量（本篇的 `red[0]`、vLLM 的 `s_variance`） | 线程 0 在 block 归约之后写 | 共享内存里的一个 float | block 的寿命 | 同上 |
| 跨 block 的部分和与计数（`Reduce.cuh`） | host 在 launch 前分配并把计数清零；各 block 写 | HBM | 一次归约调用 | 所有 block，写的一方 `__threadfence()` 之后 |

Table: 一次按行归约里各中间结果的产生者、存放位置、寿命与可见范围

### 2. 要点回顾

- **先算下界**：8192 行 × 4096 的 BF16 RMSNorm 至少读写 128 MiB，A100 上 67 µs。比它慢几倍，原因都在线程怎么配合。
- **共享内存**：同一个 block 的线程先写、等齐、再读。默认一个 block 最多 48 KB，要更多先申请；内容不清零。
- **`__syncthreads()`**：block 里还在运行的线程都要执行到它；快的 warp 等慢的 warp。越界的线程带 0 参加，不要提前退出。
- **bank conflict**：32 个 bank，每个 4 字节。按列访问 `tile[32][32]` 要 32 趟，用 padding 或 swizzle 错开。
- **warp shuffle**：32 个 lane 直接读对方的寄存器，5 步合成一个数。`xor` 版人人有结果，`down` 版只有 lane 0 有。Volta 起线程不再步调一致，一律用带 `_sync` 的版本，`mask` 里写了谁谁就要到。
- **归约的写法**：每个线程先加很多个，warp 内 shuffle，经 32 个 float 汇总，再 shuffle 一次。一个 block 只要 1 次栅栏，广播和连续调用时再各加一次。
- **原子操作**：同一地址要排队，浮点结果不可复现。跨 block 时只用它计数。
- **block 还是 warp**：看一行放不放得进一个 warp 的寄存器；norm 一般一行一个 block，softmax 在 2048 以内一行一个 warp。
- **RMSNorm**：用 FP32 累加；和残差加融合，每元素从 10 字节减到 8 字节。
- **归约顺序**：线程数随行数变，同一行的和就可能随 batch 变。要批不变，拆法只能由 $$d$$ 决定。

### 3. 速查表

| 手段 | 范围 | 要不要栅栏 | 代价 |
|---|---|---|---|
| warp shuffle | 32 个 lane | 不要 | 一步一条指令 |
| 共享内存 | 一个 block | 写完要 `__syncthreads()` | 等最慢的 warp；撞 bank 要拆成几趟 |
| 原子操作 | 任何线程，跨 block 也行 | 不要 | 同一地址排队；浮点不可复现 |
| HBM 数组 + 原子计数 | 跨 block | 写完要 `__threadfence()` | 多一次 HBM 往返 |

Table: 线程之间交换数据的四种手段

| 共享内存（A100） | 值 |
|---|---|
| 每个 SM | 和 L1 共 192 KB，其中最多 164 KB |
| 单个 block | 默认 48 KB，申请后最多 163 KB |
| 带宽 | 每 SM 每周期 128 字节 |
| bank | `(addr / 4) mod 32`；相邻线程隔 s 个字，要 gcd(s, 32) 趟 |
| 错开 bank | 行宽加 1，或 `col ^ (row & 31)` |

Table: 共享内存速查

| 8192 × 4096 BF16（A100） | 下界 | 估计 |
|---|---:|---|
| RMSNorm | 67 µs | 75–85 µs |
| 残差加 + RMSNorm，融合 | 134 µs | 150–170 µs |

Table: 本篇 kernel 的时间（推算与估计，非实测）

到这里骨架搭好了，但只试过最简单的情形：RMSNorm 合并的是一个数，用加法就行。[《按行归约（下）——softmax 与 LayerNorm》](/row-wise-reduction-softmax-and-layernorm.html)要合并的是两个、三个数一组：softmax 要最大值和指数和，LayerNorm 要均值和方差。归约的骨架不变，换的是「两份部分结果怎样合成一份」。

## 十二、自测

1. `tile` 是 `float[32][32]`，一个 warp 的 32 个线程读 `tile[threadIdx.x][k]`，要几趟？怎么改成一趟？

   <details markdown="1"><summary>答案</summary>

   32 趟。相邻线程的地址差 128 字节，bank 都是 k。把行宽改成 33，或者存放时把列号和行号做异或，32 个线程就落在 32 个不同的 bank 上。

   </details>

2. `__syncthreads()` 写在 `if (threadIdx.x < 16)` 里面会怎样？越界的线程直接 `return` 又会怎样？

   <details markdown="1"><summary>答案</summary>

   第一种是未定义行为，通常卡死：另外的线程还在运行，却永远不会执行到这个栅栏。第二种不会卡死，退出的线程栅栏不再等；但它没有写自己的那份部分和，别人会读到旧值。应该让它带着 0 参加。

   </details>

3. 8 个 lane 的初值是 0 到 7，用 `__shfl_down_sync` 按 off = 4、2、1 归约，lane 4 最后是多少？为什么不能用？

   <details markdown="1"><summary>答案</summary>

   第一步 lane 8 不存在，读回自己：4 + 4 = 8；第二步加 lane 6 的 12，得 20；第三步加 lane 5 的 24，得 44。它把一些数加了好几遍。`down` 版只有 lane 0 的结果 28 是对的；要让每个 lane 都有结果，用 `xor` 版。

   </details>

4. 把一行 128256 个 float 求和，切给 64 个 block。用 `atomicAdd` 把 64 个部分和加到输出上，有什么问题？

   <details markdown="1"><summary>答案</summary>

   64 次排队不算严重，问题是浮点加法不满足结合律，先后由到达次序决定，每次运行的最后几位可能不同。要可复现，就把部分和写进各自的格子，用原子操作数到了几个，由最后到达的 block 按固定次序读回来再加。

   </details>

5. $$d = 4096$$、1000 行，BF16 的 RMSNorm。一行一个 warp 和一行一个 block（256 线程），每个线程各要留几个元素？为什么选后者？

   <details markdown="1"><summary>答案</summary>

   一行一个 warp：4096 ÷ 32 = 128 个，转成 float 就是 128 个寄存器，加上其他的约 168 个，每个 SM 只驻留 12 个 warp。一行一个 block：4096 ÷ 256 = 16 个，留 BF16 只占 8 个寄存器，整个 kernel 32 个，每个 SM 能放满 64 个 warp。代价只是 128 字节共享内存和几次栅栏。

   </details>

6. vLLM v0.35.0 默认的 `rms_norm` 处理 $$d = 4096$$ 的 BF16 行。同一行在 1 行的 batch 里和在 300 行的 batch 里，block 各有几个线程，每个线程累加几个元素？为什么结果可能不同？

   <details markdown="1"><summary>答案</summary>

   一行是 512 个 16 字节的向量。1 行时上限是 1024，block 是 512 个线程，每线程 8 个元素；300 行时上限是 256，block 是 256 个线程，每线程 16 个元素。每个线程的部分和不同，合并的个数也不同，FP32 加法的先后变了，和的最后几位就可能不同。让线程数只由 $$d$$ 决定，就和 batch 无关了。

   </details>

[^q0]: 用两级 shuffle。每个 warp 先在自己的 32 个线程之间用 `__shfl_xor_sync` 合并，5 步得到 1 个数，不用栅栏；8 个 warp 的 8 个数写进共享内存，`__syncthreads()` 等齐一次，第一个 warp 读回来再 shuffle 一次。跨 warp 只能通过共享内存交换数据，这样把交换的量压到每个 warp 一个 float（[第三章](#三共享内存跨-warp-交换数据)、[第五章](#6-v6两级-shuffle现在通用的写法)）。如果每合并一级都让整个 block 等齐，256 个线程要等 8 次；如果每个线程都用原子加，就要排队，浮点结果还不可复现（[第六章](#六原子操作与跨-block-汇总)）。
[^q1]: 因为 host 侧按行数选线程数。vLLM v0.35.0 的 `rms_norm` 在少于 256 行时用 512 个线程（$$d = 4096$$ BF16），256 行起用 256 个。每个线程分到的元素变了，加法的先后就变了，而浮点加法每次都要舍入，不满足结合律，所以和的最后几位可能不同。要让结果和 batch 无关，线程数和每个线程分到哪些元素只能由 $$d$$ 决定，合并次序写死，不用浮点原子加（[第十章](#十归约顺序变了和就变)）。
