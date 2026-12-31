---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（04）：访存合并与 elementwise kernel"
subtitle: "Memory Coalescing and Elementwise Kernels: Hitting the Bandwidth Ceiling"
tags: [CUDA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-07
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 PyTorch v2.14.0 发布于本文日期之后。

[《剖析——从理论下界到 ncu》](/kernel-profiling-from-lower-bound-to-ncu.html)查出了 BF16 版 vector add 慢的原因：warp 已经放满，地址也连续，但每条读只搬 64 字节，在飞的读不够，带宽估计只用到标称的 60–80%。这一篇把它改到贴近带宽上限，再看 PyTorch 自己的 elementwise kernel 是怎么写的。

**elementwise** 算子指输出的每个元素只由输入里对应位置的元素算出来：激活函数、残差加、dtype 转换、RoPE、掩码、dropout、量化和反量化都是。AI 负载里除矩阵乘、attention 和归约以外的算子，大多属于这一类。它们读写几个字节只算一两次，都是 memory-bound，时间下界就是字节数除以带宽。GEMM 和 attention 往 shared memory 里搬数据时，用的也是这一篇的访存方法。

本篇的例子写成 `y = x + b`，$$n = 2^{28}$$ 个 BF16。读 `x`、读 `b`、写 `y` 各 512 MiB，下界是 0.81 ms，算法见[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html#1-下界3-gib-至少-161-ms)。**不管怎么写，都少不了这 0.81 ms。** `x`、`b` 必须各读一遍，`y` 必须写一遍，这是计算本身决定的，和循环怎么写、线程怎么分无关；写得差会多搬，写得再好也不能少搬。算力不会成为瓶颈：每搬 6 字节只做 1 次加法，约 0.17 FLOP/B，而 A100 的 FP32 单元每搬 1 字节的时间里能做约 10 次运算。所以优化的目标只有一个，就是贴近这个下界。核心问题是：

> **一个 elementwise kernel 跑出了 90% 带宽，还有什么可优化的？[^q0]**

答案是单个 kernel 里已经没有了，只能让它和相邻的 kernel 合并，或者少做。后面先讲怎样到 90%，再讲为什么停在 90%。

## 一、总览

本篇按「怎么到 90%、为什么停在 90%」组织。第二到四章是连续 tensor 跑满带宽的三个环节：一个 warp 的访存怎样合并，每线程一次搬多少字节，怎样让足够多的读同时在飞。第五、六章把它推广到任意 stride，并读 PyTorch 的实现。第七章说明 90% 之后只剩融合这一条路。第八章动手把 BF16 add 写到 90%。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先把连续 tensor 推到带宽上限，再推广到任意 stride 与 PyTorch 的实现，最后是融合与动手
flowchart TB
    subgraph G1["连续 tensor 跑满带宽的三个环节（第二到四章）"]
        direction TB
        C2["<b>一个 warp 的内存请求（第二章）</b><br/>• 32 字节 sector 与 128 字节 cache line<br/>• 访问模式与效率表<br/>• AoS 与 SoA、写入与只读路径"]
        C3["<b>向量化访存（第三章）</b><br/>• 每线程 2 字节为什么不够<br/>• float4、__nv_bfloat162 与 int4<br/>• 对齐要求与尾部处理"]
        C4["<b>让足够多的读同时在飞（第四章）</b><br/>• Little's law：在飞字节 = 带宽 × 延迟<br/>• 能放多少 warp、每个 warp 发几条读<br/>• grid-stride loop<br/>• PyTorch 在 Rubin 上的做法"]
        C2 -->|"合并之后，每条指令搬多少字节"| C3
        C3 -->|"每线程搬够了，同时要有多少 warp 在飞"| C4
    end
    subgraph G2["任意 stride 与 PyTorch 的实现（第五、六章）"]
        direction TB
        C5["<b>非连续 Tensor（第五章）</b><br/>• 线性 index 变成多维 offset<br/>• 转置后要不要先 contiguous()<br/>• TensorIterator 在 host 侧做了什么"]
        C6["<b>读 ATen 的 elementwise 实现（第六章）</b><br/>• gpu_kernel 的路径选择<br/>• 向量化与非向量化两条路径<br/>• AT_DISPATCH"]
        C5 -->|"连续与非连续两种情况，ATen 怎么分派"| C6
    end
    C7["<b>融合：90% 之后（第七章）</b><br/>• 三个 kernel 与一个 kernel<br/>• Inductor 融合的收益来源"]
    C8["<b>实践：把 BF16 add 推到 90%（第八章）</b><br/>• 标量、向量化、向量化 + grid-stride 三个版本<br/>• 通用 2D stride 版本与 load_inline 测试<br/>• 改完 ncu 报告应该怎么变<br/>• 最后 8–10% 为什么拿不到"]
    C4 -->|"连续的做到了，非连续的怎么办"| C5
    C6 -->|"单个 kernel 到顶了，还剩少搬字节"| C7
    C7 -->|"动手写出前面的各个版本"| C8
    classDef g1 fill:#e3f2fd,stroke:#1565c0
    classDef g2 fill:#e8f5e9,stroke:#2e7d32
    classDef fu fill:#fff3e0,stroke:#b45309
    classDef lab fill:#f3e5f5,stroke:#7b1fa2
    class C2,C3,C4 g1
    class C5,C6 g2
    class C7 fu
    class C8 lab
```

**说明**：

- **一个 warp 的内存请求**：32 个地址按 32 字节 sector 归并，访问模式决定搬进来的字节里有多少有用（[第二章](#二一个-warp-的内存请求发生了什么)）。
- **向量化访存**：每线程一次加载 16 字节，一条指令搬的字节是 BF16 标量的 8 倍；代价是对齐要求和尾部处理（[第三章](#三向量化访存)）。
- **让足够多的读同时在飞**：带宽 × 延迟给出必须同时在路上的字节数，靠 warp 数、每条读的宽度、每个 warp 连发几条来凑够（[第四章](#四让足够多的读同时在飞)）。
- **非连续 Tensor**：有 stride 或 broadcast 时，线性 index 要换算成多维 offset。`TensorIterator` 是 PyTorch 在 CPU 上整理形状和 stride 的类，先做广播、合并维度、按 stride 重排（[第五章](#五非连续-tensorstride-与-broadcast)）。
- **读 ATen 的 elementwise 实现**：`gpu_kernel` 按是否连续、能否向量化落到三个 kernel 之一（[第六章](#六读-aten-的-elementwise-实现)）。
- **融合**：单个 elementwise kernel 到 90% 之后再无可挖，能做的是把几个 kernel 合成一个、少搬中间结果（[第七章](#七融合90-之后)）。
- **实践**：写出三个版本，再写一个支持 stride 与 broadcast 的通用版本，说明改完之后 ncu 报告应该怎么变（[第八章](#八实践把-bf16-add-推到-90)）。

本文没有 GPU 实测数据。带宽和时间都是按硬件参数推算或估计的，会写明；寄存器数、指令数来自 NVCC 13.2.0 的实际编译结果。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一个 warp 的内存请求发生了什么 | 32 字节 sector 与 128 字节 cache line<br/>访问模式与效率表<br/>AoS 与 SoA<br/>写入与只读路径 |
| 三 | 向量化访存 | 为什么每线程 2 字节不够<br/>`float4` / `__nv_bfloat162` / `int4`<br/>对齐要求与尾部处理 |
| 四 | 让足够多的读同时在飞 | 要多少字节在飞、至少几个 warp<br/>一个 SM 能放多少 warp<br/>每个 warp 多发几条读<br/>grid-stride loop<br/>PyTorch 在 Rubin 上的做法 |
| 五 | 非连续 Tensor | 线性 index 变成多维 offset<br/>最内维 stride 决定合并<br/>要不要先 `contiguous()`<br/>`TensorIterator` 在 host 侧做了什么 |
| 六 | 读 ATen 的 elementwise 实现 | 入口与路径选择<br/>`launch_vectorized_kernel` 与 `can_vectorize_up_to`<br/>向量化与非向量化路径<br/>`AT_DISPATCH` |
| 七 | 融合：90% 之后 | 三个 kernel 与一个 kernel<br/>Inductor 融合的收益来源 |
| 八 | 实践：把 BF16 add 推到 90% | 标量、向量化、grid-stride 三个版本<br/>通用 2D stride 版本<br/>`load_inline` 测试<br/>应看到的量级与 ncu 报告的变化 |
| 九 | 本文小结 | 执行全貌、要点与速查表 |
| 十 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、一个 warp 的内存请求发生了什么

### 1. 32 字节 sector 与 128 字节 cache line

GPU 不是按线程访问内存的，而是按 warp。一个 warp 的 32 个线程同时执行一条加载指令时，硬件收集 32 个地址，按它们落在哪些**内存事务**里进行**合并**（coalescing），然后向 L1/L2 发出请求。

合并的粒度有两级：

- **sector**：32 字节，是 L2 与 HBM 之间、以及 L1 与 L2 之间传输的最小单位；
- **cache line**：128 字节，由 4 个连续的 sector 组成，是 L1 的行大小。

![一条 128 B 的 cache line 由 4 个 32 B 的 sector 组成：连续读碰到 4 个 sector，只读一个 float 也要搬 1 个 sector](/img/in-post/memory-coalescing-line-and-sector.svg)

**说明**：

- **line 管登记，sector 管搬运**：L1 按 128 字节的 line 记录「这一段地址在不在」，真正向 L2 要数据时，只要缺的那几个 sector；
- **最少也要搬一个 sector**：情形二只用到 4 字节，仍然搬了 32 字节，另外 28 字节白占带宽；
- 合并就是把落在同一个 sector 里的地址并成一次请求。情形一里 32 个地址并成 4 次请求，每次的 32 字节都有用。

整条访存路径各级的搬运单位、延迟与带宽如下（A100 SXM 80GB，延迟与 L2 带宽是量级，不同型号有差异）：

| 层级 | 容量 | 与上一级之间的传输粒度 | 延迟量级 | 带宽量级 |
|---|---|---|---|---|
| 寄存器 | 256 KB / SM（65536 × 32 bit） | 直接作为操作数 | 0 | — |
| L1（与共享内存合用） | 192 KB / SM | 128 B cache line = 4 个 sector | ~30 周期 | 128 B / 周期 / SM |
| L2 | 40 MB（整卡） | 32 B sector（L1 ↔ L2） | ~200 周期 | 数 TB/s（整卡） |
| HBM2e | 80 GB | 32 B sector（L2 ↔ HBM） | ~600 ns ≈ 850 周期 | 2.0 TB/s |

Table: A100 访存路径各级的粒度、延迟与带宽

一次 warp 级加载最终被拆成若干个 sector 请求。**决定效率的不是线程数，而是这 32 个地址一共触碰了多少个 sector**。有效字节数（warp 真正需要的）除以实际搬运的字节数（sector 数 × 32 B），就是访存效率。

举最简单的例子：32 个线程每人读一个 `float`（4 字节），地址连续且起点按 128 字节对齐。总共需要 128 字节，恰好落在 4 个 sector 里，效率 100%。这是所有 elementwise kernel 应该追求的形态：

![连续对齐访问：线程 0…31 读地址 0…124，正好落在 sector 0–3，4 sector、128 B、效率 100%](/img/in-post/memory-coalescing-aligned-4-sectors.svg)

### 2. 访问模式与效率表

把访问模式改一改，sector 数会迅速膨胀。以下每种情况都是 32 个线程各读 4 字节（有效字节固定为 128 B）：

- **跨步 2**（线程 i 读地址 $$8i$$）：地址范围 0–251，跨 8 个 sector，搬运 256 B，只用一半，效率 50%。
- **跨步 8**（线程 i 读地址 $$32i$$）：每个线程独占一个 sector，32 个 sector、1024 B，效率 $$1/8 = 12.5\%$$。有的资料写 1/32，那是按「每个线程搬一整条 128 B 的 cache line」算的旧口径，现在的 GPU 按 sector 搬。
- **跨步 ≥ 32 字节**：不管跨多大，每线程至少一个 sector，效率不会比 1/8 更好；再大只会让 L2/TLB 行为更差。
- **未对齐起始**（起点偏移 4 B）：128 B 数据从 sector 0 的第 4 字节开始，尾巴落入第 5 个 sector，搬运 160 B，效率 80%。这是单个 warp 的账：连续数组里，第 5 个 sector 剩下的 28 字节正是下一个 warp 要的，HBM 流量基本不变，多出来的是请求数。
- **随机地址**：最坏 32 个 sector，效率 12.5%，且没有任何局部性可利用。

其中四种画出来，每个小格 4 B：

![四种访问模式触碰的 sector：连续对齐 4 个 100%，起点偏移 4 B 5 个 80%，跨步 2 8 个 50%，跨步 8 每线程独占一个 sector，32 个 12.5%](/img/in-post/memory-coalescing-access-patterns.svg)

| 访问模式（32 线程 × 4 B，有效 128 B） | sector 数 | 搬运字节 | 效率 |
|---|---|---|---|
| 连续、128 B 对齐 | 4 | 128 B | 100% |
| 连续、起点偏移 4 B（未对齐） | 5 | 160 B | 80% |
| 跨步 2（每线程间隔 8 B） | 8 | 256 B | 50% |
| 跨步 4（间隔 16 B） | 16 | 512 B | 25% |
| 跨步 8 及以上（间隔 ≥ 32 B） | 32 | 1024 B | 12.5% |
| 随机 | ≤32 | ≤1024 B | ≥12.5% |

Table: 访问模式与访存效率

> [!NOTE] Java 经验参照：按行遍历与按列遍历
> 遍历 `double[][] a` 时，外层 `i`、内层 `j` 读 `a[i][j]` 比交换两层循环快：Java 的二维数组是数组的数组，每一行是一个独立的 `double[]`，行内元素连续，按行读能把 CPU 取进来的整条 cache line 用完，按列读每次跳到另一个数组，一条 line 只用上一个元素。对得上的是这半句：硬件按整段搬（GPU 上是 32 B sector），没用上的字节照样占带宽。对不上的是谁在连续读：CPU 上是一个线程按时间先后顺序读，GPU 上是一个 warp 的 32 个线程在同一条指令里读，所以 GPU 要的是**相邻线程读相邻地址**。照 CPU 的习惯让线程 i 顺序处理自己的一段连续区间，同一条指令里 32 个地址就相隔一整段，落进上表"跨步 8 及以上"那一行。

BF16 是 2 字节，32 个线程连续读只有 64 B，占 2 个 sector。效率仍是 100%，但每条加载指令只带回 64 B。下一章讲这为什么会让带宽用不满。

> [!NOTE] 表里的效率不等于 HBM 流量
> 表里算的是一个 warp 向 L1、L2 要数据时的**请求效率**。搬来没用上的字节会留在 L2 里，如果别的 warp 很快要用到它们，就不必再读一次 HBM，实际显存流量会比表里好。能不能用上，取决于这些字节在被挤出 40 MB 的 L2 之前有没有人来读。[第五章](#2-最内维-stride-决定合并)的转置就是用得上的例子。

### 3. AoS 与 SoA

跨步访问最常见的来源不是显式的 `stride`，而是数据结构。考虑存 $$n$$ 个三维点：

```cpp title="AoS：struct Point 数组"
struct Point { float x, y, z; };   // Array of Structures (AoS)
Point* pts;                         // 线程 i 读 pts[i].x
```

线程 i 读 `pts[i].x` 时地址间隔 12 B，32 个线程跨 384 B、12 个 sector，有效 128 B，效率 33%。如果一个 kernel 只需要 x 分量，另两个分量是纯浪费。改成 **SoA**（Structure of Arrays）：

```cpp title="SoA：三个独立数组"
struct Points { float* x; float* y; float* z; };   // 三个独立数组
```

两种布局下，"warp 读 32 个点的 x 分量"触碰的内存：

![AoS 与 SoA 下 warp 读 x 分量触碰的内存：AoS 里 x 每 12 B 一个，共 384 B、12 sector，有效 33%；SoA 里 x0…x31 连续，128 B、4 sector，100%](/img/in-post/memory-coalescing-aos-vs-soa.svg)

`x[i]` 连续，效率 100%。深度学习框架里的 tensor 天然是 SoA：一个 tensor 一块连续内存，dtype 单一。自己在 kernel 里定义结构体数组时，就要留意是不是写成了 AoS。

一个反例是刻意的 AoS：把 RoPE 的 cos/sin 交错存放成 `(cos, sin)` 对，这样一个线程一次 `float2` 加载就同时拿到两者，反而比两个数组各读一次少一条指令。所以规则是：一个线程一次要用的字节在内存里连续，相邻线程要用的字节也连续。

### 4. 写入与只读路径

以上讨论的是加载；存储的合并规则相同——warp 的 32 个写地址按 sector 合并，部分写入的 sector 需要 L2 做字节掩码合并，效率同样按触碰的 sector 数计算。区别在于写不需要等待返回，warp 发出存储指令后可以立即继续，因此写延迟对 kernel 的影响远小于读延迟；但写流量在 HBM 侧同样占带宽，2 读 1 写的 `add` 中写占了三分之一。

对只读数据，从 Volta 起 L1 与[纹理缓存](# "tip: 早期 GPU 给贴图读取单独设的只读缓存；Volta 起和 L1 是同一块存储")已经合并为同一块存储，用 `const T* __restrict__` 修饰的指针，编译器会生成 `ld.global.nc`（non-coherent，等价于 `__ldg`）加载，允许数据在 L1 中缓存且不必与其他 SM 的写入保持一致性。对 elementwise kernel 来说数据只读一次、L1 命中率为零，这条路径的收益不在缓存。编译器得到「没有别名」的保证后，可以把 `x` 和 `b` 的两条读都提到计算前面发出去，让它们同时在路上，不必担心中间的写会改掉要读的数据。[第四章](#4-每个-warp-多发几条读)会用到这一点。

## 三、向量化访存

### 1. 为什么每线程 2 字节不够

连续访问的效率已经是 100%，带宽为什么还用不满？原因在[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html#6-差距去了哪里屋顶与在飞的读)里算过，这里只重复结论。

读一次 HBM 要等约 850 个周期。要让带宽一直满着，这段时间里每个 SM 必须始终有约 7.4 KB 的读已经发出、还没返回。BF16 标量版一条读是 32 × 2 = 64 字节，64 个 warp 全部放满、每个 warp 的两条读都在路上，也只有 8 KB。只要有几个 warp 在算地址、写结果或者等同伴收尾，在飞的字节就不够了。

warp 数已经到顶，能加的只有每条读搬的字节。CUDA 支持 8、16 字节的向量化加载（PTX 里是 `ld.global.v2.b32`、`ld.global.v4.b32`），一个线程一次拿 16 字节，一个 warp 一条指令就是 512 字节、4 条完整的 cache line：

![每线程 4 B 与 16 B 一条 warp 加载的字节数：128 B 是 4 sector、1 条 cache line，512 B 是 16 sector、4 条 cache line](/img/in-post/memory-coalescing-4b-vs-16b-per-thread.svg)

BF16 从每线程 2 字节换成 16 字节，一条指令搬的字节是原来的 8 倍，同样的数据只要 1/8 的读指令。

> [!NOTE] 会不会是读指令发得不够快
> 不会，至少在这个 kernel 里不会。每个 SM 每周期只要从 HBM 搬 13 字节，标量版一条读 64 字节，约每 5 个周期发一条就够；4 个调度器每周期能发 4 条，L1 每周期能处理 128 字节，都还很空闲。瓶颈是读发出去之后要等很久，同时在等的太少。

### 2. `float4`、`__nv_bfloat162` 与 `int4`

CUDA 内建向量类型中，`float4`、`int4`、`uint4`、`double2` 都是 16 字节且按 16 字节对齐；`float2`、`__nv_bfloat162`、`half2` 是 4 或 8 字节。对 BF16 数据，一个 16 字节的加载对应 8 个元素，常用的做法是**用 `int4` 搬运，用 `__nv_bfloat162` 计算**：

```cpp title="int4 搬运，__nv_bfloat162 计算（只看前 2 个元素）"
#include <cuda_bf16.h>

int4 xa = reinterpret_cast<const int4*>(x)[i];   // 一条 16 字节的读，8 个 BF16
int4 ba = reinterpret_cast<const int4*>(b)[i];

// 把寄存器里的 16 字节看成 4 个 __nv_bfloat162，每个装 2 个 BF16
float2 xf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&xa)[0]);
float2 bf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&ba)[0]);
__nv_bfloat162 y01 = __floats2bfloat162_rn(xf.x + bf.x, xf.y + bf.y);
```

**说明**：

- `__bfloat1622float2` 把一对 BF16 转成 `float2`，`__floats2bfloat162_rn` 反过来，舍入到 BF16 再装回一对。
- 对 `xa` 取地址再 `reinterpret_cast`，看起来像在读内存，其实 `xa` 是局部变量，编译器把它放在寄存器里，这一步不产生访存。
- 8 个元素要做 4 次，完整的 `add_bf16x8` 在[第八章](#2-版本二向量化每线程-8-个元素)。

**为什么转成 float 再算，不用 `__hadd2` 直接加 BF16？** 只做一次加法时，两种写法结果通常逐位相同：都只舍入一次。差别出在连做几步的时候。融合了 relu、乘、加的 kernel，中间量留在 float 里就只在最后舍入一次；每步都用 BF16 则每步舍入一次，误差会累积。转换和 FP32 运算在 memory-bound 的 kernel 里几乎不占时间，所以本系列的 kernel 都是「BF16 存储、float 计算」，ATen 也是这样（[第六章](#5-at_dispatch运行期-dtype-到编译期类型)的 `opmath_type`）。

### 3. 对齐要求、`reinterpret_cast` 与尾部处理

向量化加载有一个硬性要求：**地址必须按向量宽度对齐**。用 `int4` 读一个不是 16 字节倍数的地址，会触发 misaligned address 错误并让 kernel 崩溃。这带来三个工程细节。

**1、起始地址检查。**

`cudaMalloc` 返回的指针至少 256 字节对齐，PyTorch 的 caching allocator 也保证 512 字节对齐，所以完整 tensor 的 `data_ptr()` 天然满足条件；但 `x[:, 1:]` 这样的切片、`storage_offset` 非零的 view 就不一定。host 侧要检查：

```cpp title="16 字节对齐检查"
bool aligned16 = (reinterpret_cast<uintptr_t>(ptr) % 16) == 0;
```

不满足时退回标量路径。ATen 的 `can_vectorize_up_to` 做的就是这件事，[第六章](#2-launch_vectorized_kernel-与-can_vectorize_up_to)会读它。

**2、下标 i 数的是向量，不是元素。**

`reinterpret_cast<const int4*>(x)[i]` 把 `x` 看成 `int4` 数组取第 i 个，也就是从 `x` 往后第 $$16i$$ 字节处读 16 字节。$$16i$$ 本来就是 16 的倍数，所以只要 `x` 自己对齐，每次读就都对齐；`x` 自己不对齐，每次读都不对齐，和 i 取什么值无关。

**3、尾部。**

$$n$$ 不是 8 的倍数时，最后 $$n \bmod 8$$ 个元素不能用 `int4` 读（会越界读取，甚至越界写入）。常见做法是：主循环只处理前 $$\lfloor n / 8 \rfloor \times 8$$ 个元素，剩余的由某个 block 的前几个线程用标量方式补齐。[第八章](#2-版本二向量化每线程-8-个元素)的代码会给出完整写法。

三个细节合在一起，就是第八章向量化 kernel 的元素 ↔ 线程映射（BF16，每格 2 B）：

![向量化 kernel 的元素 ↔ 线程映射与尾部：n = 21 时 e0–e7 是 int4 #0、e8–e15 是 int4 #1，各由一个线程一条 16 B 加载；e16–e20 是尾部，block 0 的线程 0…4 各标量处理 1 个](/img/in-post/memory-coalescing-vectorized-tail.svg)

起始地址决定整条路径能否向量化：

| 指针 | 地址 | 原因 | `% 16` | 路径 |
|---|---|---|---|---|
| `x.data_ptr()` | `…0000` | allocator 保证 512 B 对齐 | `== 0` | `int4` |
| `x[:, 1:].data_ptr()` | `…0002` | `storage_offset` = 1 个 BF16 | `!= 0` | 退回标量 |

Table: 起始地址与向量化路径

16 字节装多少个元素随类型变：FP32 是 4 个，BF16 是 8 个，INT8 是 16 个。

## 四、让足够多的读同时在飞

memory-bound 的 kernel 瓶颈在带宽，容易以为 warp 多少无所谓。其实带宽要用满，前提就是有足够多的读同时在路上。向量化让每条读搬得更多，这一章把其他几个因素也放进来算。

### 1. 要多少字节在飞：Little's law

**Little's law**：系统稳定运行时，正在里面的数量 = 单位时间进来的数量 × 每个待多久。放到显存上：

$$
\text{在飞字节数} = \text{带宽} \times \text{延迟} = 2.0\ \text{TB/s} \times 600\ \text{ns} \approx 1.2\ \text{MB}
$$

先用一个缩小的例子看它为什么成立。内存每个时隙最多接 2 个请求，每个请求 4 个时隙后返回：

{% include anim.html name="memory-coalescing-and-elementwise-kernels-littles-law-steps" title="请求随时间发出、返回，在飞数量填满延迟的逐步演示（缩小为每时隙接收 2 个请求、延迟 4 个时隙）" %}

放回 A100，1.2 MB 分到 108 个 SM，每个 SM 约 11.2 KB。这是读写合起来的流量。写发出后不用等，vector add 的流量里三分之二是读，所以要在飞的读是约 7.4 KB：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：用 Little's law 算 vector add 需要多少读在飞，以及凑够它的三个乘数
flowchart TB
    classDef k fill:#dbeafe,stroke:#1d4ed8
    classDef m fill:#dcfce7,stroke:#15803d
    BW["带宽 2.0 TB/s"]:::k --> L["<b>整卡约 1.2 MB 在飞</b><br/>带宽 × 延迟"]
    LAT["HBM 延迟约 600 ns"]:::k --> L
    L -->|"÷ 108 个 SM"| F["<b>每个 SM 约 11.2 KB</b><br/>读写合计"]
    F -->|"× 2/3，只算读"| R["<b>每个 SM 约 7.4 KB 的读在飞</b>"]
    A["<b>放多少个 warp</b><br/>最多 64 个（第 3 节）"]:::m --> R
    B["<b>每条读搬多少字节</b><br/>64 到 512 B（第三章）"]:::m --> R
    C["<b>每个 warp 同时发几条读</b><br/>x、b 各一条，还可以更多（第 4 节）"]:::m --> R
```

三个乘数相乘要大于 7.4 KB。

### 2. 至少要几个 warp

每个 warp 有 `x`、`b` 两条读在飞，用 7.4 KB 除以这两条读的字节数，就是最少要几个 warp 时刻都在等读：

![vector add：每线程一次读多少字节，决定至少要几个 warp 同时在读](/img/in-post/memory-coalescing-and-elementwise-kernels-inflight-warps.svg)

**说明**：

- **BF16 标量**要 59 个，而一个 SM 最多只有 64 个。只剩 5 个 warp 的余地去算地址、写结果，实际做不到。
- **FP32 标量**要 30 个，占一半。所以上一篇里 FP32 版不向量化也能接近屋顶。
- **int4** 只要 8 个，余量最大。

如果 kernel 只读一个数组，每个 warp 只有一条读在飞，需要的 warp 数还要翻倍以上：16 字节的读要约 22 个，4 字节的读要约 88 个，超过 64，放满也不够。

### 3. 一个 SM 能放多少 warp

占用率（occupancy）由寄存器、线程数、block 数和 shared memory 四个上限决定，公式在[上一篇](/kernel-profiling-from-lower-bound-to-ncu.html#5-有多少-warp-在occupancy)。elementwise kernel 不用 shared memory，剩三个：

$$
\text{blocks/SM} = \min\left(\left\lfloor \frac{65536}{R \cdot T} \right\rfloor,\ \left\lfloor \frac{2048}{T} \right\rfloor,\ 32\right)
$$

向量化之后每个线程要多放几个数，寄存器会变多。NVCC 13.2.0 报告标量版每线程 10 个，`int4` 版 28 个，加上循环是 32 个。按硬件的分配粒度，28 个也按 32 个算。每线程 32 个寄存器时，不同 block 大小的结果是：

按每线程 32 个寄存器代入，不同 block 大小的结果：

| block 线程数 $$T$$ | 寄存器限制 | 线程数限制 | block 数上限 | blocks_per_SM | 驻留线程 | 占用率 |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 64 | 64 | 32 | 32 | 1024 | 50% |
| 64 | 32 | 32 | 32 | 32 | 2048 | 100% |
| 128 | 16 | 16 | 32 | 16 | 2048 | 100% |
| 256 | 8 | 8 | 32 | 8 | 2048 | 100% |
| 512 | 4 | 4 | 32 | 4 | 2048 | 100% |
| 1024 | 2 | 2 | 32 | 2 | 2048 | 100% |

Table: A100 上每线程 32 个寄存器时 block 大小与占用率

**说明**：

- **寄存器不是问题**。每线程 32 个时正好放满 2048 个线程，向量化没有让占用率下降。
- **block 太小会撞上 32 个 block 的上限**。32 线程的 block 只能放 1024 个线程，占用率一半。
- **block 太大不灵活**。1024 线程的 block 每个 SM 只能放 2 个，一个结束后空出一半位置，要等下一个补上；最后一个没装满的 block 浪费也更多。
- 128 到 512 都常见。ATen 用 128，本篇用 256，每个 SM 放 8–16 个 block。

> [!NOTE] 用 launch_bounds 声明线程数上限
> `__launch_bounds__(256)` 写在 kernel 前面，保证 launch 时 block 不超过 256 个线程，超过会直接报错。编译器据此决定每线程最多能用多少寄存器，既不用得太多放不下，也不会过分节省。这个 kernel 只用 32 个，写不写差别不大；寄存器用得多的 kernel 才明显。

### 4. 每个 warp 多发几条读

第三个乘数是每个 warp 同时有几条读在飞。`x` 和 `b` 互不依赖，编译器会把两条读连着发出，再等数据，这已经是 2 条。让互不依赖的指令连着发、不必一条等一条，叫**指令级并行**（ILP）。

想要更多，可以一轮循环处理两个向量，让 4 条读连着发。直觉的写法是加 `#pragma unroll 2`，让编译器展开。实际编译出来却不是想要的顺序：

![#pragma unroll 2 与手写先读后算，编译出的访存顺序不同](/img/in-post/memory-coalescing-and-elementwise-kernels-unroll-order.svg)

循环次数在编译时不知道，第二个向量有没有越界要到运行时才能判断，编译器不敢提前读它，只能「读读写、判断、再读读写」。要让 4 条读排在一起，得自己写成先读后算，并且用循环条件保证两个向量都在范围内：

```cpp title="一轮处理两个向量：4 条读先发出，再计算和写回"
const int64_t t = blockDim.x;
for (int64_t i = (int64_t)blockIdx.x * 2 * t + threadIdx.x; i + t < n_vec; i += 2 * stride) {
  const int4 xa = x4[i],     ba = b4[i];        // 先发 4 条读
  const int4 xb = x4[i + t], bb = b4[i + t];
  y4[i]     = add_bf16x8(xa, ba);               // 再算、再写
  y4[i + t] = add_bf16x8(xb, bb);
}
```

剩下不成对的向量要另外处理，这里省略。代价是每条在飞的读都要有寄存器接数据，读越多，寄存器越多。`int4` 版本来就只需要 8 个 warp，不需要这样做；occupancy 提不上去的 kernel 才用得着，[上一篇的第三步](/kernel-profiling-from-lower-bound-to-ncu.html#23-第三步让每个-warp-多发几条独立的读)讲的就是那种情况。

### 5. grid-stride loop：grid 不必等于元素数

前面的 kernel 用 `grid = ceil(n / blockDim)`，每个线程恰好处理一个元素。硬件会依次把 block 派到 SM 上，几十万个 block 也能跑完。另一种写法是固定 grid，让每个线程循环多次：

```cpp title="grid-stride 循环"
for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
     i += (int64_t)gridDim.x * blockDim.x) {
  // 处理第 i 个元素（或第 i 个向量）
}
```

![一线程一元素与 grid-stride 的元素分配：n = 12，一线程一元素用 3 个 block 共 12 个线程；grid-stride 只用 1 个 block 的 T0…T3，跑三轮，步长 4](/img/in-post/memory-coalescing-grid-stride.svg)

每个线程从自己的编号开始，每次跳过整个 grid 的线程总数，处理 $$\lceil n / (\text{grid} \times \text{block}) \rceil$$ 个元素。同一轮里相邻线程仍然访问相邻地址，合并不受影响。这叫 **grid-stride loop**。

grid 常取「SM 数 × 每个 SM 能放几个 block」再乘一个小倍数：

$$
\text{grid} = k \cdot N_{SM} \cdot \text{blocks/SM}, \quad k \in [1, 4]
$$

`blocks/SM` 用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 查。好处有三个：

1. **任意大小的 n 用同一个 kernel**。grid 不随 n 变，不会超过 grid 每一维 $$2^{31} - 1$$ 的上限。
2. **固定开销被摊薄**。读 `blockIdx`、算起始地址这些事每个线程只做一次，后面每轮只加一个步长。
3. **grid 大小可以自己定**。有的 kernel 要求所有 block 同时在 GPU 上，例如 block 之间要互相等待，grid 就不能超过一波。

代价是循环控制和 64 位地址计算多几条指令，最后一轮有一部分线程没活干。它对 elementwise kernel 的影响估计只有几个百分点，决定性的是向量化。ATen 没有用它，每个 block 固定处理 1024 个元素，grid = ceil(N / 1024)。

### 6. PyTorch 在 Rubin 上：线程少了一半，每线程多搬

PyTorch v2.14.0 里正好有一个按在飞字节调参数的例子。Rubin（sm_107）每个 SM 只能驻留 1024 个线程，比之前几代少一半。线程少了，每线程搬的字节不变，在飞的字节就少一半。源码的处理是把每线程的输入加到 128 字节：

```cpp title="aten/src/ATen/native/cuda/CUDALoops.cuh：Rubin 上每线程处理多少元素"
// Rubin (SM 10.7) supports 1024 resident threads per SM. Target 128 bytes of
// input per thread to keep roughly 128 KiB in flight per SM.
template <size_t input_size>
constexpr auto elems_per_thread_128b(size_t output_size) {
```

拿 BF16 的 `x + b` 代入，两个输入合计每元素 4 字节：

| | A100 | Rubin，这项优化生效时 |
|---|---:|---:|
| 每 SM 最多驻留的线程 | 2048 | 1024 |
| 每线程处理的元素 | 8 | 128 ÷ 4 = 32 |
| 每线程读的字节 | 8 × 4 = 32 B | 32 × 4 = 128 B |
| 每 SM 最多在飞的读 | 64 KB | 128 KB |

Table: ATen 的 BF16 加法在两种 GPU 上每线程的工作量与在飞字节

这项优化只在输入输出合计不小于 16 MiB 时启用。源码注释写明，阈值是测出来的：每线程搬得多，同时干活的线程就少，数据小的时候反而吃亏。

到这里，把连续 tensor 写到带宽极限的三件事齐了：**地址连续（合并）、每线程一次搬 16 字节（向量化）、足够多的读同时在飞**。第八章把它们落成代码。先解决另一个问题：tensor 不连续怎么办。

## 五、非连续 Tensor：stride 与 broadcast

### 1. 把线性 index 变成多维 offset

上面的 kernel 都假设 `x`、`b`、`y` 是同形状、连续的一维数组。实际调用 `x + b` 时，`x` 可能是转置后的 [view](# "tip: 和原 tensor 共用同一块内存，只是形状和 stride 不同，不复制数据")，`b` 可能是形状 `[1, d]` 的 bias，要广播到 `[m, d]`。kernel 需要知道每个输入的 **stride**：某一维的下标加 1，在内存里要跳过几个元素。

一个 tensor 的元素 $$(i_0, i_1, \ldots, i_{k-1})$$ 在存储中的位置是：

$$
\text{offset} = \sum_{d} i_d \cdot \text{stride}_d
$$

kernel 里每个线程拿到的是一个线性 index $$i \in [0, n)$$，需要先按输出形状拆成多维坐标（从最内维开始连续做除法与取模），再用每个输入各自的 stride 算出各自的 offset：

```cpp title="二维情形：线性 index 到各输入的 offset"
// 二维情形：输出形状 [size0, size1]，行主序
int64_t i0 = i / size1;
int64_t i1 = i - i0 * size1;
int64_t off_x = i0 * xs0 + i1 * xs1;
int64_t off_b = i0 * bs0 + i1 * bs1;
```

用 3 × 4 的输出走一遍，第 6 号线程（i = 6）要读 `x` 和 `b` 的哪个位置：

![线性 i = 6 在 x 与 b 中的 offset 示例：连续 x 落在 x12（offset 6），广播 b 落在 b2（offset 2），转置 view 落在 offset 7，相邻线程地址差 3](/img/in-post/memory-coalescing-offset-example.svg)

**broadcast 就是 stride 为 0**：`b` 的形状 `[1, d]` 扩展到 `[m, d]`，第 0 维的 stride 设为 0，所有行读同一段内存。不需要物化任何数据。

> [!NOTE] 除法换成乘法
> 拆坐标要做除法，64 位整数除法在 GPU 上要几十条指令。NVCC 13.2.0 会先判断两个数的高 32 位是不是 0，是就改用较快的 32 位除法。ATen 更进一步：在 CPU 上把除数预先算成一个乘数和一个移位量（`IntDivider`），kernel 里用乘法和移位代替除法，而且只用 32 位 index。

### 2. 最内维 stride 决定合并

相邻线程的 i 相差 1，变化的是最内维的坐标。所以只要最内维 stride 是 1，相邻线程就读相邻地址，和连续的 tensor 一样。

`x` 是 4096 × 4096 的矩阵、转置后再加 bias 时，最内维 stride 变成 4096 个元素，即 8 KiB。每个线程独占一个 sector，搬 32 字节只用 2 字节，请求效率是 $$2 / 32 = 6.25\%$$。

这不等于时间慢 16 倍。看一眼搬来的另外 30 字节是谁的：

![x 转置后逐行输出：相邻的 16 行输出读的是同一批 sector](/img/in-post/memory-coalescing-and-elementwise-kernels-transpose-sector.svg)

**说明**：

- **HBM 流量基本不增加**。第 0 行输出搬来的 4096 个 sector，正好装着第 1 到 15 行输出要的数。这一批只有 128 KB，留在 40 MB 的 L2 里，后面 15 行直接从 L2 读。
- **慢在 L2 到 L1 这一段**。每个元素都要从 L2 搬 32 字节，是连续访问的 16 倍。A100 的 L2 带宽是数 TB/s，按 5 TB/s 粗算，4096² 个元素要搬约 0.54 GB，约 0.1 ms；读一遍 `x`、写一遍 `y` 的下界是 0.034 ms。估计慢 3 倍上下，准确的倍数要实测。

### 3. 要不要先 `contiguous()`

常见的建议是「不连续就先 `contiguous()` 整理成连续的」。整理本身也要付钱：它要把同样的跨步读做一遍，还要写出一份副本。

![先 contiguous 与直接算的访存步骤对比：只用一次时一定更慢，用三次时才划算](/img/in-post/memory-coalescing-and-elementwise-kernels-contiguous.svg)

设跨步读一遍的时间是 S，顺序读或写一遍是 s，后面的 kernel 要用它 k 次：

- 直接算：$$k(S + s)$$
- 先整理：$$S + s + 2ks$$

先整理更快，要求 $$S / s > (k + 1) / (k - 1)$$：

| 后面用几次 | 跨步读至少要比顺序读慢几倍，先整理才划算 |
|---:|---|
| 1 | 不可能划算 |
| 2 | 3 倍 |
| 3 | 2 倍 |
| 5 | 1.5 倍 |

Table: 用的次数与先 contiguous() 划算的条件

只用一次就直接算。会反复用到，才先整理。另一个办法是在 kernel 里分块转置：把一小块搬进 shared memory，在里面转好再写出，读和写就都是连续的，这种用法见[《按行归约（上）——共享内存与 reduction》](/row-wise-reduction-shared-memory.html)。

### 4. TensorIterator 在 host 侧做了什么

PyTorch 的 elementwise 算子并不直接把 sizes/strides 传给 kernel，而是先经过 `TensorIterator`。它在 host 侧做这几件事：

1. 形状广播；
2. dtype 推断与类型提升；
3. 把可以合并的维度合并（例如 `[m, d]` 两维连续就当作一维 `[m·d]`）；
4. 按 stride 重排维度，让最内维是访问最密的。所有输入都按同一种方式转置时，重排之后又变回连续访问，不需要复制；
5. 判断所有操作数是否连续，并检查 32 位索引是否够用。

整理好之后，kernel 只需要处理两种情况：连续的一维数组，或者带 stride 的一般情况。下一章的 `iter.is_contiguous()` 就是在问属于哪一种。
## 六、读 ATen 的 elementwise 实现

这一章看 PyTorch 怎样把前面几件事做进框架。源码版本 v2.14.0，都在 `aten/src/ATen/native/cuda/` 下，主要是三个头文件：`Loops.cuh`（入口 `gpu_kernel`）、`CUDALoops.cuh`（kernel 与 launch）、`MemoryAccess.cuh`（向量化加载与 policy）。

### 1. 入口与路径选择

算子实现（如 `ActivationSiluKernel.cu`）用 `gpu_kernel(iter, lambda)` 描述对每个元素做什么，其余交给框架。`gpu_kernel` 经过 32 位索引检查后到 `gpu_kernel_impl_nocast`（`CUDALoops.cuh`）：

```cpp title="CUDALoops.cuh：gpu_kernel_impl_nocast 的路径选择"
// aten/src/ATen/native/cuda/CUDALoops.cuh（节选）
template <typename func_t>
void gpu_kernel_impl_nocast(TensorIteratorBase& iter, const func_t& f) {
  using traits = function_traits<func_t>;
  using arg0_t = typename traits::result_type;
  constexpr int ntensors = traits::arity + 1;
  // ...
  std::array<char*, ntensors> data;
  for (int i = 0; i < ntensors; i++) {
    data[i] = (char*)iter.data_ptr(i);
  }
  int64_t numel = iter.numel();
  bool contiguous = iter.is_contiguous();

  if (contiguous) {
    return launch_vectorized_kernel(numel, f, data);
  }
  auto offset_calc = ::make_offset_calculator<traits::arity + 1>(iter);
#ifndef USE_ROCM
  constexpr int unroll_factor = sizeof(arg0_t) >= 4 ? 2 : 4;
  launch_legacy_kernel<128, unroll_factor>(numel, [=] GPU_LAMBDA(int idx) {
    auto offsets = offset_calc.get(idx);
    arg0_t* out = (arg0_t*)(data[0] + offsets[0]);
    *out = invoke(f, &data[1], &offsets[1], 1);
  });
#endif
}
```

路径选择只有一个分支：**全部操作数连续 → 向量化路径；否则 → 带 `OffsetCalculator` 的通用路径**。`data` 是一个 `char*` 数组，`data[0]` 是输出、其后是输入；lambda `f` 的参数类型（通过 `function_traits` 提取）决定了每个操作数的元素类型。

从 `gpu_kernel` 到最终运行的三个 kernel，一共经过两次判断，第 2–4 节逐个读：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：gpu_kernel 的路径选择：是否连续、能否向量化两次判断，落到 vectorized / unrolled / 带 offset 计算的三个 kernel
flowchart TB
    classDef host fill:#f1f5f9,stroke:#475569
    classDef dec fill:#fef3c7,stroke:#b45309
    classDef k fill:#dbeafe,stroke:#1d4ed8
    OP["<b>算子实现：gpu_kernel(iter, lambda)</b><br/>AT_DISPATCH 已把运行期 dtype 变成 scalar_t"]:::host
    IMPL["<b>gpu_kernel_impl_nocast</b><br/>data(0) = 输出，data(1..) = 输入"]:::host
    Q1{"iter.is_contiguous()<br/>所有操作数都连续？"}:::dec
    LV["<b>launch_vectorized_kernel</b><br/>• vec_size = min(16 / sizeof, can_vectorize_up_to)<br/>• 不是 sm_9x、sm_10x 就再压到 ≤ 4"]:::host
    Q2{"vec_size ≥ 2？<br/>输出与每个输入指针都对齐"}:::dec
    KV["<b>vectorized_elementwise_kernel(vec_size)</b><br/>• 128 线程 × 8 元素 = 1024 元素 / block<br/>• 只有最后一个 block 走带边界检查的 unroll"]:::k
    KU["<b>unrolled_elementwise_kernel</b><br/>• 标量加载，每线程 4 元素<br/>• TrivialOffsetCalculator + 每元素边界检查"]:::k
    OC["<b>make_offset_calculator(iter)</b><br/>逐维 divmod × stride，IntDivider 魔数除法"]:::host
    KL["<b>elementwise_kernel(128, 2 或 4)（legacy）</b><br/>标量加载 + OffsetCalculator::get(idx)"]:::k
    OP --> IMPL --> Q1
    Q1 -- "是" --> LV --> Q2
    Q2 -- "是（2 / 4 / 8）" --> KV
    Q2 -- "否（= 1，对齐不够）" --> KU
    Q1 -- "否（stride / broadcast）" --> OC --> KL
```

### 2. `launch_vectorized_kernel` 与 `can_vectorize_up_to`

连续路径先决定向量宽度（只留 CUDA 分支，省去[第四章第 6 节](#6-pytorch-在-rubin-上线程少了一半每线程多搬)那项优化）：

```cpp title="CUDALoops.cuh：launch_vectorized_kernel"
// aten/src/ATen/native/cuda/CUDALoops.cuh（节选）
template <typename func_t, typename array_t>
static inline void launch_vectorized_kernel(int64_t N, const func_t& f, array_t data) {
  using traits = function_traits<func_t>;
  constexpr auto io_size = calc_io_size<func_t>();
  auto stream = at::cuda::getCurrentCUDAStream();
  using cpp_type = typename function_traits<func_t>::result_type;
  const uint16_t max_vec_size = memory::can_vectorize_up_to<func_t>(data);
  uint16_t vec_size = 16 / static_cast<uint16_t>(sizeof(cpp_type));
  cudaDeviceProp* p = at::cuda::getDeviceProperties(stream.device().index());
  // ...
  vec_size = std::min<uint16_t>(vec_size, max_vec_size);
  // due to excessive binary size the `vectorized_elementwise_kernel` of
  // the size 8 is compiled for sm_90 and sm_10x only.
  if (p->major != 9 && p->major != 10) {
    vec_size = std::min<uint16_t>(vec_size, 4);
  }
  // ...
  int tws = elems_per_thread<io_size>();
  // ...
  int bws = tws * num_threads();
  int64_t grid = (N + bws - 1) / bws;
  switch (vec_size) {
    case 8: /* vectorized_elementwise_kernel<8, ...>，block = num_threads() */ break;
    case 4: /* vectorized_elementwise_kernel<4, ...> */ break;
    case 2: /* vectorized_elementwise_kernel<2, ...> */ break;
    case 1: /* 退回 unrolled_elementwise_kernel，见第 4 节 */ break;
  }
}
```

**说明**：

- `vec_size = 16 / sizeof(cpp_type)`：目标是一次读 16 字节。BF16 得 8，FP32 得 4。
- `p->major != 9 && p->major != 10` 时压到 4：8 个元素的版本只给 sm_90 和 sm_10x 编译，为了控制 `libtorch_cuda.so` 的体积。所以 **A100 上 BF16 的 `add` 一条读是 4 × 2 = 8 字节**，H100 上是 16 字节。
- `elems_per_thread<io_size>()`：`io_size` 是所有输入输出的元素大小之和，BF16 加法是 6。它等于 1 时每线程 16 个元素，否则 8 个。`num_threads()` 是 128，所以一个 block 处理 $$128 \times 8 = 1024$$ 个元素。

A100 上只有 8 字节一条读，会不会不够？每线程 8 个元素要分两次读，两个输入一共 4 条，都在计算之前发出。一个 warp 有 4 × 256 = 1024 字节在飞，和 `int4` 版的两条 512 字节一样。

- `can_vectorize_up_to<func_t>(data)`：检查输出和每个输入的指针对齐到几个元素，取最小的那个：

```cpp title="MemoryAccess.cuh：can_vectorize_up_to 的对齐检查"
// aten/src/ATen/native/cuda/MemoryAccess.cuh（节选，CUDA 分支）
template<typename scalar_t>
inline C10_HOST_DEVICE int can_vectorize_up_to(const char *pointer) {
  uint64_t address = reinterpret_cast<uint64_t>(pointer);
  constexpr int vec2_alignment = std::alignment_of_v<aligned_vector<scalar_t, 2>>;
  constexpr int vec4_alignment = std::alignment_of_v<aligned_vector<scalar_t, 4>>;
  constexpr int vec8_alignment = std::alignment_of_v<aligned_vector<scalar_t, 8>>;
  if (address % vec8_alignment == 0) {
   return 8;
  } else if (address % vec4_alignment == 0) {
    return 4;
  } else if (address % vec2_alignment == 0) {
    return 2;
  }
  return 1;
}
```

`aligned_vector<scalar_t, N>` 是一个 `alignas(sizeof(scalar_t) * N)` 的结构体（里面是 `scalar_t val[N]`），对齐要求就是向量的字节宽度。这就是[第三章](#3-对齐要求reinterpret_cast-与尾部处理)说的在 CPU 上检查对齐。

### 3. `vectorized_elementwise_kernel` 的结构

```cpp title="CUDALoops.cuh：vectorized_elementwise_kernel_impl"
// aten/src/ATen/native/cuda/CUDALoops.cuh（节选）
template <int vec_size, int tws, typename func_t, typename array_t>
__forceinline__ __device__ void vectorized_elementwise_kernel_impl(
    int N,
    func_t f,
    array_t data) {
  // ...
  constexpr int bws = tws * num_threads();
  int remaining = N - bws * blockIdx.x;

  // The compiler generally preserves source order, so keep the hot path first
  // to improve instruction cache use.
  if (remaining >= bws) {
    // 装满的 block：向量化加载，不做任何边界检查
    elementwise_kernel_helper(
        f, memory::policies::vectorized<vec_size, array_t, tws>(data));
  } else {
    // 最后一个没装满的 block：逐元素读，带边界检查
    // ...
    elementwise_kernel_helper(f, policy);
  }
}
```

`vectorized_elementwise_kernel` 只是按 `vec_size` 选好 `tws`（每线程处理几个元素），再调用它。

**尾部按 block 处理，不按元素处理**：只有最后一个没装满的 block 走带边界检查的慢路径，其余 block 完全没有 `if (i < n)`。`elementwise_kernel_helper`（`Loops.cuh`）是两条路径共用的骨架：`policy.load(args, idx)` 先把每线程 8 个元素全部读进寄存器，再循环调用 `f`，最后 `policy.store`。先读完再算，正是[第四章第 4 节](#4-每个-warp-多发几条读)手写的那种顺序；这里循环次数是编译期常量，编译器可以完全展开。

`vectorized` policy 的 `load_single_arg` 是向量化加载的核心（`MemoryAccess.cuh`）：

```cpp title="MemoryAccess.cuh：vectorized policy 的 load_single_arg"
// aten/src/ATen/native/cuda/MemoryAccess.cuh（节选）
template<typename accessor_t, typename scalar_t>
__device__ inline void load_single_arg(accessor_t to, scalar_t *from) {
  int thread_idx = threadIdx.x;
  #pragma unroll
  for (int i = 0; i < loop_size; i++) {          // loop_size = elems_per_thread / vec_size
    int index = thread_idx + i * num_threads();
    auto v = load_vector<vec_size>(from, index);  // 一次 aligned_vector 加载
    #pragma unroll
    for (int j = 0; j < vec_size; j++) {
      to(vec_size * i + j) = v.val[j];
    }
  }
}
```

第 i 次迭代时，线程 t 读第 $$t + 128 i$$ 个向量。相邻线程读相邻向量，每次迭代一个 warp 覆盖一段连续的内存。A100 上 BF16 的情形：

![一个 block 处理 1024 个 BF16 的向量索引与元素：迭代 i=0 线程 t 读向量 t（e0-3 … e508-511），迭代 i=1 读向量 t + 128（e512-515 … e1020-1023），每次迭代连续 1024 B](/img/in-post/memory-coalescing-aten-block-vectors.svg)

**说明**：

- 线程 t 的 8 个元素 `to(4·i + j)`：e[4t..4t+3]，e[512+4t..512+4t+3]。
- 一个 warp 一次迭代：32 线程 × 4 元素 × 2 B = 256 B = 2 条完整 cache line。
- 最后一个 block：`remaining = N - 1024·blockIdx.x < 1024`，整个 block 改走 unroll。

### 4. 非向量化路径：`unrolled_elementwise_kernel` 与 `elementwise_kernel`

`vec_size == 1`，也就是有指针没有对齐时，走：

```cpp title="CUDALoops.cuh：unrolled_elementwise_kernel"
// aten/src/ATen/native/cuda/CUDALoops.cuh（节选）
template <typename func_t, typename array_t, int elems_per_thread,
          typename inp_calc_t, typename out_calc_t,
          typename loader_t, typename storer_t>
C10_LAUNCH_BOUNDS_1(num_threads())
__global__ void unrolled_elementwise_kernel(int N, func_t f, array_t data,
    inp_calc_t ic, out_calc_t oc, loader_t l, storer_t s) {
  int remaining = N - elems_per_thread * num_threads() * blockIdx.x;
  auto policy = memory::policies::unroll<array_t, inp_calc_t, out_calc_t,
      loader_t, storer_t, elems_per_thread>(data, remaining, ic, oc, l, s);
  elementwise_kernel_helper(f, policy);
}
```

这里 `elems_per_thread` 传入 `elementwise_thread_work_size()` = 4（源码注释说 8 在 CUDA 上反而退化），block 处理 512 个元素。`unroll` policy 对每个元素做标量加载、用 `remaining` 做边界检查，并通过 `inp_calc_t` 计算 offset——连续时是 `TrivialOffsetCalculator`（offset = index），非连续时是 `OffsetCalculator<N>`。

非连续的 tensor（第 1 节的 `launch_legacy_kernel<128, unroll_factor>`）用的是更朴素的 `elementwise_kernel`：

```cpp title="CUDALoops.cuh：非连续路径的 elementwise_kernel"
// aten/src/ATen/native/cuda/CUDALoops.cuh（节选）
template <int nt, int vt, typename func_t>
C10_LAUNCH_BOUNDS_2(nt, 4)
__global__ void elementwise_kernel(int N, func_t f) {
  int tid = threadIdx.x;
  int nv = nt * vt;
  int idx = nv * blockIdx.x + tid;
#pragma unroll
  for (int i = 0; i < vt; i++) {
    if (idx < N) {
      f(idx);
      idx += nt;
    }
  }
}
```

`nt = 128` 线程、每线程 `vt` 个元素（4 字节以上类型取 2，更小的取 4）。`idx += nt` 保持相邻线程访问相邻 index。传入的 lambda 用 `OffsetCalculator::get(idx)` 把线性 index 拆成各操作数的字节 offset——它内部就是第五章的「拆坐标、乘 stride」，用 `IntDivider` 代替真除法，最多支持 25 维（`MAX_DIMS`）。

| kernel | block | 每线程元素 | 加载方式 | 边界检查 | 适用 |
|---|---|---|---|---|---|
| `vectorized_elementwise_kernel` | 128 | 8 (io=1:16) | aligned_vector | 只在最后 block | 连续且对齐 |
| `unrolled_elementwise_kernel` | 128 | 4 | 标量 | 每元素 | 连续但未对齐 |
| `elementwise_kernel (legacy)` | 128 | 2 或 4 | 标量+OffsetCalc | 每元素 | 非连续/广播 |

Table: PyTorch 三个 elementwise kernel 的对比

### 5. `AT_DISPATCH`：运行期 dtype 到编译期类型

`gpu_kernel` 的 lambda 里，`scalar_t` 必须在编译期确定，而 `iter.dtype()` 是运行期才知道的枚举值。把后者变成前者的是 `AT_DISPATCH_*` 这组宏（`aten/src/ATen/Dispatch.h`）。以 SiLU 的反向为例（`ActivationSiluKernel.cu`）：

```cpp title="ActivationSiluKernel.cu：AT_DISPATCH 包住 gpu_kernel"
AT_DISPATCH_FLOATING_TYPES_AND2(
    at::ScalarType::Half, at::ScalarType::BFloat16,
    iter.dtype(), "silu_backward_cuda", [&]() {
      gpu_kernel(iter, [] GPU_LAMBDA(scalar_t dy, scalar_t x) -> scalar_t {
        using opmath_t = at::opmath_type<scalar_t>;
        const opmath_t dy_acc = static_cast<opmath_t>(dy);
        const opmath_t x_acc = static_cast<opmath_t>(x);
        const opmath_t s_acc =
            opmath_t(1) / (opmath_t(1) + c10::cuda::compat::exp(-x_acc));
        return dy_acc * s_acc * (opmath_t(1) + x_acc * (opmath_t(1) - s_acc));
      });
    });
```

宏展开的骨架（`Dispatch.h` 与 `torch/headeronly/core/Dispatch.h`，有简化）：

```cpp title="AT_DISPATCH_FLOATING_TYPES_AND2 的宏展开骨架"
#define AT_DISPATCH_FLOATING_TYPES_AND2(SCALARTYPE1, SCALARTYPE2, TYPE, NAME, ...) \
  AT_DISPATCH_SWITCH(TYPE, NAME,                                                   \
      AT_DISPATCH_CASE_FLOATING_TYPES_AND2(SCALARTYPE1, SCALARTYPE2, __VA_ARGS__))

#define AT_DISPATCH_CASE_FLOATING_TYPES_AND2(SCALARTYPE1, SCALARTYPE2, ...) \
  AT_DISPATCH_CASE_FLOATING_TYPES(__VA_ARGS__)   /* Double 与 Float */      \
  AT_DISPATCH_CASE(SCALARTYPE1, __VA_ARGS__)                                \
  AT_DISPATCH_CASE(SCALARTYPE2, __VA_ARGS__)

// 每个 case 展开为（THO_PRIVATE_CASE_TYPE_USING_HINT_TMPL）：
//   case enum_type: {
//     using scalar_t = ScalarTypeToCPPTypeT<enum_type>;
//     return __VA_ARGS__();
//   }
// AT_DISPATCH_SWITCH 展开为：
//   [&] { switch (::detail::scalar_type(TYPE)) { <cases> default: TORCH_CHECK_NOT_IMPLEMENTED(...) } }()
```

所以这段代码最终是一个 `switch (dtype)`，每个 `case` 里 `using scalar_t = double / float / c10::Half / c10::BFloat16;`，然后调用传入的 lambda。lambda 体在每个 `case` 里被实例化一次，`gpu_kernel` 里的 `GPU_LAMBDA` 随之实例化出 4 份不同 `scalar_t` 的 `vectorized_elementwise_kernel`。**运行期的一个枚举值，选中编译期已经生成好的一份模板实例**。代价是二进制体积：每多支持一种 dtype、每多一种 vec_size，就多一份 kernel。`launch_vectorized_kernel` 只给 sm_90 和 sm_10x 编译 8 个元素的版本，就是为了少生成几份。

`opmath_type<scalar_t>` 对 Half/BFloat16 给出 `float`，对 float/double 给出自身。低精度存储、float 计算，在 PyTorch 里就靠它实现。

## 七、融合：90% 之后

### 1. 三个 kernel 与一个 kernel

回到核心问题。`add` 已经跑到 90% 带宽，但模型里很少只做一个 `add`。以 [MLP](# "tip: multi-layer perceptron，线性层和非线性激活叠起来的网络") 里常见的一段为例：

$$
\text{out} = \text{silu}(x + b) \odot y
$$

分成三个 elementwise 算子执行：

| kernel | 计算 | 读 | 写 |
|---|---|---|---|
| kernel 1: | t1 = x + b | 读 x, b | 写 t1 |
| kernel 2: | t2 = silu(t1) | 读 t1 | 写 t2 |
| kernel 3: | out = t2 \* y | 读 t2, y | 写 out |

Table: x + b、silu、× y 拆成三个 elementwise 算子的读写

每个元素共 5 次读、3 次写，BF16 下 $$8 \times 2 = 16$$ 字节。三个 kernel 各自都可以做到 90% 带宽，但**总字节数是每元素 16 字节**。

融合成一个 kernel：读 x、b、y，算完写 out。3 次读、1 次写，$$4 \times 2 = 8$$ 字节。总时间减半，两个中间量 `t1`、`t2` 只在寄存器里出现一下，不用写进显存。

```mermaid
%% 图：三个 kernel 与一个融合 kernel：中间量 t1、t2 从 HBM 挪到寄存器，每元素字节数从 16 B 降到 8 B
flowchart TB
    classDef hbm fill:#fee2e2,stroke:#b91c1c
    classDef k fill:#dbeafe,stroke:#1d4ed8
    classDef reg fill:#dcfce7,stroke:#15803d
    subgraph A["三个独立 kernel：每个元素 5 读 3 写 = 16 B"]
        direction LR
        x1["x, b"]:::hbm --> k1["add"]:::k --> t1["t1（HBM）"]:::hbm --> k2["silu"]:::k --> t2["t2（HBM）"]:::hbm --> k3["mul"]:::k --> o1["out"]:::hbm
        y1["y"]:::hbm --> k3
    end
    subgraph B["融合 kernel：每个元素 3 读 1 写 = 8 B"]
        direction LR
        x2["x, b, y"]:::hbm --> kf["<b>add → silu → mul</b><br/>t1、t2 只在寄存器里"]:::reg --> o2["out"]:::hbm
    end
    A ~~~ B
```

|  | 读 | 写 | 字节/元素(BF16) | 相对时间 |
|---|---|---|---|---|
| 三个独立 kernel | 5 | 3 | 16 | 1.0 |
| 融合 kernel | 3 | 1 | 8 | 0.5 |

Table: 三个独立 kernel 与融合 kernel 的读写次数、字节数与相对时间

还有两点会让实际的倍数偏离 2：

- **中间 tensor 小于 L2 时，差距会缩小**。A100 的 L2 是 40 MB，`t1` 写出后马上被读，可能还在 L2 里，不用走 HBM。LLM 的激活值常有几十到几百 MB，多数时候指望不上。
- **tensor 很小时，差距会变大**。每个 kernel 都有几微秒的 launch 开销，三个变一个就省两份。

### 2. 这就是 Inductor 融合的收益来源

`torch.compile` 的 Inductor 后端对逐元素算子做的最主要优化，就是把这样一串融合成一个 Triton kernel。单个 `add` 不管用 Triton 还是 ATen 写，都能到 90% 带宽，没有谁更快；大 tensor 上的收益主要来自**字节数减少**。

用 Roofline 的话说：memory-bound 的 kernel 已经贴在带宽那条斜线上，要再往上，只能把点往右移，也就是提高算术强度。把 `silu` 粗略记成 1 FLOP（它含 exp，由特殊函数单元算，和加法、乘法不共用同一个算力屋顶，这里只为记账），三个 kernel 合起来是 3 FLOP / 16 B，融合后是 3 FLOP / 8 B，强度翻倍，时间减半。

由此得到 elementwise 优化的边界：

- 单个 elementwise kernel 的上限是带宽，可优化的空间就是从 60% 到 90% 这一段，最多约 1.5 倍；
- 到了 90%，**剩下的办法是让它消失**：融合进邻居（Inductor、手写 fused kernel），或融合进 GEMM 的 epilogue（CUTLASS 的 epilogue fusion，见[《Tensor Core GEMM（下）——Hopper 与 CUTLASS》](/tensor-core-gemm-hopper-and-cutlass.html)）、attention 的输出阶段（见[《Attention Kernel——FlashAttention 与 PagedAttention》](/attention-kernels-flashattention-and-pagedattention.html)）；
- 少做还包括：不物化 mask 而在 kernel 里按坐标判断、不物化 broadcast、用 in-place 减少一次分配、把 dtype 转换合并进相邻算子。

> [!NOTE] in-place 省的不是带宽
> `x.add_(b)` 与 `y = x + b` 的字节数是一样的（都是 2 读 1 写），in-place 省的是显存分配与 caching allocator 的开销，不是带宽。少搬字节要靠不把中间结果写出去再读回来。

一种常见的浪费是先 `x.to(torch.float32)` 再做一次 FP32 的 elementwise。比起在 kernel 里读 BF16、用 float 算、写 BF16，它每元素多写 4 字节、多读 4 字节。

融合也有代价。融合后的 kernel 寄存器更多，Inductor 要为每一种算子组合生成并编译一个新 kernel；手写的话，每种组合都是一份要维护、要测试的代码。先用 [nsys 的时间线](/kernel-profiling-from-lower-bound-to-ncu.html#三nsys时间花在-kernel-之间还是里面)看哪些 elementwise kernel 相邻、合起来占的时间多，再决定融合哪一段。

后面几篇的 reduction、GEMM、attention 值得单独写 kernel，是因为线程之间要协作，数据要反复用，写法的好坏能差出几倍。

## 八、实践：把 BF16 add 推到 90%

规模统一取 $$n = 2^{28}$$，下界 0.81 ms。用实测时间去除这个数，就是达到标称带宽的百分之几。规模选这么大，40 MB 的 L2 帮不上多少忙，几微秒的 launch 开销也不到 1%。

### 1. 版本一：标量，每线程一个元素

这是 [《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html)里的 `vector_add_bf16`，把 `__hadd` 换成了转 float 再加：

```cpp title="add_bf16_naive：每线程一个元素"
#include <cuda_bf16.h>
#include <cstdint>

__global__ void add_bf16_naive(const __nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ b,
                               __nv_bfloat16* __restrict__ y,
                               int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float xv = __bfloat162float(x[i]);
    float bv = __bfloat162float(b[i]);
    y[i] = __float2bfloat16(xv + bv);
  }
}
// launch: block = 256, grid = (n + 255) / 256
```

相邻线程读相邻地址，一个 warp 一条读碰 2 个 sector，全部有效，合并没有问题。问题是 3 条访存指令只搬 6 字节，其余二十来条指令都在算编号、算地址、转类型。

### 2. 版本二：向量化，每线程 8 个元素

```cpp title="add_bf16_vec8：每线程 8 个 BF16"
__device__ __forceinline__ int4 add_bf16x8(int4 xa, int4 ba) {
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xa);
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&ba);
  int4 ya;
  __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(&ya);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float2 xf = __bfloat1622float2(x2[k]);
    float2 bf = __bfloat1622float2(b2[k]);
    y2[k] = __floats2bfloat162_rn(xf.x + bf.x, xf.y + bf.y);
  }
  return ya;
}

// 要求 x、b、y 均 16 字节对齐（host 侧检查）
__global__ void add_bf16_vec8(const __nv_bfloat16* __restrict__ x,
                              const __nv_bfloat16* __restrict__ b,
                              __nv_bfloat16* __restrict__ y,
                              int64_t n) {
  const int64_t n_vec = n / 8;            // 完整的 16 字节块数
  const int4* x4 = reinterpret_cast<const int4*>(x);
  const int4* b4 = reinterpret_cast<const int4*>(b);
  int4* y4 = reinterpret_cast<int4*>(y);

  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_vec) {
    y4[i] = add_bf16x8(x4[i], b4[i]);
  }
  // 尾部 n % 8 个元素：由 block 0 的前 (n % 8) 个线程标量处理
  const int tail = (int)(n & 7);
  if (blockIdx.x == 0 && (int)threadIdx.x < tail) {
    int64_t j = n_vec * 8 + threadIdx.x;
    y[j] = __float2bfloat16(__bfloat162float(x[j]) + __bfloat162float(b[j]));
  }
}
// launch: block = 256, grid = max(1, (n_vec + 255) / 256)
```

**说明**：

- **尾部**：`n_vec * 8 + tail == n`，所以下标 `j` 一定小于 `n`。`tail` 最大是 7，block 0 有 256 个线程，够用。
- **n 小于 8 时**：`n_vec` 是 0，没有线程进主体，只有尾部起作用。grid 用 `max(1, …)` 保证至少有 block 0。

用 NVCC 13.2.0 编译，可以确认它真的一次读 16 字节：

```text title="add_bf16_vec8 主体的 SASS（节选，-O3 -arch=sm_80）"
LDG.E.128.CONSTANT R4, [R4.64]          // 读 x 的 8 个 BF16
LDG.E.128.CONSTANT R8, [R8.64]          // 读 b 的 8 个 BF16
PRMT R25, RZ, 0x5410, R4.reuse          // 取出一个 BF16，补零成 FP32，共 16 条
...
FADD R4, R25, R4                        // 共 8 条
...
F2FP.BF16.PACK_AB R6, R6, R9            // 两个 FP32 舍入成一对 BF16，共 4 条
...
STG.E.128 [R8.64], R4                   // 写 y 的 8 个 BF16
```

`LDG.E.128` 是一条 128 位的全局读。BF16 就是 FP32 的高 16 位，所以转成 float 只要补零，`PRMT` 一条就够。

### 3. 版本三：向量化 + grid-stride

```cpp title="add_bf16_vec8_gs：向量化 + grid-stride"
__global__ void __launch_bounds__(256)
add_bf16_vec8_gs(const __nv_bfloat16* __restrict__ x,
                 const __nv_bfloat16* __restrict__ b,
                 __nv_bfloat16* __restrict__ y,
                 int64_t n) {
  const int64_t n_vec = n / 8;
  const int4* x4 = reinterpret_cast<const int4*>(x);
  const int4* b4 = reinterpret_cast<const int4*>(b);
  int4* y4 = reinterpret_cast<int4*>(y);

  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       i < n_vec; i += stride) {
    y4[i] = add_bf16x8(x4[i], b4[i]);
  }
  const int tail = (int)(n & 7);
  if (blockIdx.x == 0 && (int)threadIdx.x < tail) {
    int64_t j = n_vec * 8 + threadIdx.x;
    y[j] = __float2bfloat16(__bfloat162float(x[j]) + __bfloat162float(b[j]));
  }
}
// launch: block = 256, grid = num_SMs * blocks_per_SM * 2（下面的 host 代码计算）
```

和版本二的差别只有循环。三个版本编译出来是：

| 版本 | 每线程寄存器 | 指令数 | 平均每个元素 |
|---|---:|---|---:|
| 标量 | 10 | 25 条处理 1 个元素 | 25 条 |
| 向量化 | 28 | 61 条处理 8 个元素 | 7.6 条 |
| 向量化 + grid-stride | 32 | 循环体 44 条处理 8 个元素 | 5.5 条 |

Table: 三个版本的寄存器与指令数（NVCC 13.2.0，-O3 -arch=sm_80）

每个元素的指令少了七到八成，但时间不会按这个比例减少，因为瓶颈在等显存。指令少的好处是 warp 能更快回到读下一批数据，在飞的读更不容易断。

### 4. 通用版本：2D stride 与 broadcast

输出 `y` 为连续的 `[size0, size1]`，输入 `x`、`b` 可以是任意 stride（含 0，即 broadcast）：

```cpp title="add_bf16_strided2d：任意 stride 与 broadcast"
__global__ void __launch_bounds__(256)
add_bf16_strided2d(const __nv_bfloat16* __restrict__ x,
                   const __nv_bfloat16* __restrict__ b,
                   __nv_bfloat16* __restrict__ y,
                   int64_t size0, int64_t size1,
                   int64_t xs0, int64_t xs1,     // x 的 stride（元素单位）
                   int64_t bs0, int64_t bs1) {   // b 的 stride，broadcast 维为 0
  const int64_t n = size0 * size1;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       i < n; i += stride) {
    const int64_t i0 = i / size1;
    const int64_t i1 = i - i0 * size1;
    const float xv = __bfloat162float(x[i0 * xs0 + i1 * xs1]);
    const float bv = __bfloat162float(b[i0 * bs0 + i1 * bs1]);
    y[i] = __float2bfloat16(xv + bv);
  }
}
```

**说明**：

- **没有向量化**。stride 任意时，不能保证 8 个相邻元素在内存里挨着。
- **快慢看 `xs1` 和 `bs1`**。等于 1 时访存合并，接近版本一；`x` 是转置的 view 时，每个线程独占一个 sector，慢多少、要不要先 `contiguous()`，见[第五章](#3-要不要先-contiguous)。
- **除法不是瓶颈**。`i / size1` 每次要几十条指令，不过 warp 大部分时间在等显存，它多半藏在等待里；想省掉就用 ATen 的 `IntDivider` 那种做法。
- **ATen 会多做一步**。`TensorIterator` 发现两维其实连续时，会合并成一维、走向量化路径，这里没有做。

### 5. host 侧 launch 与 `load_inline` 测试

用 `torch.utils.cpp_extension.load_inline` 把四个 kernel 编译成 Python 能调用的函数，和 `torch.add` 对照。写法和[《CUDA 编程模型与第一个 kernel》的「在 PyTorch 里测同一个 kernel」一节](/cuda-programming-model-and-first-kernel.html#4-在-pytorch-里测同一个-kernel)相同，多了两处：向量化版本要先检查 16 字节对齐；grid-stride 版本要查每个 SM 能放几个 block 来定 grid。

<details markdown="1"><summary>展开四个 kernel 的 host 代码与编译（约 110 行）</summary>

```python title="四个 kernel 的 load_inline 编译与 host wrapper"
import torch
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/types.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <algorithm>

// ---- 此处粘贴第 1–4 节的四个 kernel 与 add_bf16x8 ----

static inline bool aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) % 16) == 0;
}
// 四个 wrapper 共用的入口检查：都在 CUDA 上、同一张卡，并把当前 device 切过去——
// 少了这一步，CPU tensor 的指针会被当成 device 指针解引用，多卡时会在错误的卡上 launch
#define CHECK_SAME_CUDA(x, b)                                                        \
  TORCH_CHECK((x).is_cuda() && (b).is_cuda(), "inputs must be CUDA tensors");       \
  TORCH_CHECK((x).device() == (b).device(), "inputs must be on the same device");   \
  const c10::cuda::CUDAGuard guard((x).device())
static inline const __nv_bfloat16* bf(const at::Tensor& t) {
  return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}
static inline __nv_bfloat16* bf_mut(at::Tensor& t) {
  return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}

at::Tensor add_naive(at::Tensor x, at::Tensor b) {
  CHECK_SAME_CUDA(x, b);
  TORCH_CHECK(x.is_contiguous() && b.is_contiguous() && x.sizes() == b.sizes());
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16);
  auto y = at::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return y;
  const int block = 256;
  const int64_t grid = (n + block - 1) / block;
  add_bf16_naive<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
      bf(x), bf(b), bf_mut(y), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

at::Tensor add_vec8(at::Tensor x, at::Tensor b) {
  CHECK_SAME_CUDA(x, b);
  TORCH_CHECK(x.is_contiguous() && b.is_contiguous() && x.sizes() == b.sizes());
  auto y = at::empty_like(x);
  TORCH_CHECK(aligned16(x.data_ptr()) && aligned16(b.data_ptr()) && aligned16(y.data_ptr()),
              "add_vec8 requires 16-byte aligned pointers");
  const int64_t n = x.numel();
  if (n == 0) return y;
  const int block = 256;
  const int64_t grid = std::max<int64_t>(1, (n / 8 + block - 1) / block);
  add_bf16_vec8<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
      bf(x), bf(b), bf_mut(y), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

at::Tensor add_vec8_gs(at::Tensor x, at::Tensor b) {
  CHECK_SAME_CUDA(x, b);
  TORCH_CHECK(x.is_contiguous() && b.is_contiguous() && x.sizes() == b.sizes());
  auto y = at::empty_like(x);
  TORCH_CHECK(aligned16(x.data_ptr()) && aligned16(b.data_ptr()) && aligned16(y.data_ptr()));
  const int64_t n = x.numel();
  if (n == 0) return y;
  const int block = 256;
  int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  int blocks_per_sm = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, add_bf16_vec8_gs, block, 0);
  int64_t grid = (int64_t)num_sms * std::max(blocks_per_sm, 1) * 2;
  grid = std::max<int64_t>(1, std::min<int64_t>(grid, (n / 8 + block - 1) / block));
  add_bf16_vec8_gs<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
      bf(x), bf(b), bf_mut(y), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// x: [size0, size1] 任意 stride；b: 可 broadcast 到同形状（用 expand 得到 stride 0）
at::Tensor add_strided2d(at::Tensor x, at::Tensor b) {
  CHECK_SAME_CUDA(x, b);
  TORCH_CHECK(x.dim() == 2 && b.dim() == 2 && x.sizes() == b.sizes());
  auto y = at::empty(x.sizes(), x.options());   // 连续输出
  const int64_t n = x.numel();
  if (n == 0) return y;
  const int block = 256;
  int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  int64_t grid = std::max<int64_t>(1, std::min<int64_t>((int64_t)num_sms * 16,
                                                        (n + block - 1) / block));
  add_bf16_strided2d<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
      bf(x), bf(b), bf_mut(y), x.size(0), x.size(1),
      x.stride(0), x.stride(1), b.stride(0), b.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
"""

cpp_src = """
at::Tensor add_naive(at::Tensor x, at::Tensor b);
at::Tensor add_vec8(at::Tensor x, at::Tensor b);
at::Tensor add_vec8_gs(at::Tensor x, at::Tensor b);
at::Tensor add_strided2d(at::Tensor x, at::Tensor b);
"""

ext = load_inline(
    name="ew_add_bf16",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["add_naive", "add_vec8", "add_vec8_gs", "add_strided2d"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)
```

</details>

`data_ptr<at::BFloat16>()` 同时做了 dtype 检查；`at::BFloat16` 与 `__nv_bfloat16` 都是 2 字节、位模式一致，`reinterpret_cast` 是安全的。`load_inline` 默认按当前 GPU 的架构编译（可用环境变量 `TORCH_CUDA_ARCH_LIST=8.0` 固定）。

测试脚本检查三件事：结果对不对，尾部和很小的 n 对不对，stride 与 broadcast 对不对，然后计时。`bench` 和[之前那个](/cuda-programming-model-and-first-kernel.html#3-bench后面每一篇都用的计时函数)相同：每次计时前用 128 MB 的缓冲区清 L2，取中位数。

```python title="bench：cudaEvent 计时与 L2 flush（Python 版）"
_flush_buf = None

def bench(fn, warmup=10, iters=100, flush_l2=True):
    global _flush_buf
    if flush_l2 and _flush_buf is None:
        _flush_buf = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        if flush_l2:
            _flush_buf.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]

HBM_TBPS = 2.0   # A100 标称值；H100 改为 3.35

def report(name, ms, nbytes):
    tbps = nbytes / (ms * 1e-3) / 1e12
    print(f"{name:14s} {ms:8.3f} ms  {tbps:5.2f} TB/s  {100 * tbps / HBM_TBPS:5.1f}% of peak")

n = 1 << 28
x = torch.randn(n, device="cuda").to(torch.bfloat16)
b = torch.randn(n, device="cuda").to(torch.bfloat16)
ref = x + b
nbytes = 3 * n * 2

for name, fn in [("torch.add", lambda: x + b),
                 ("naive", lambda: ext.add_naive(x, b)),
                 ("vec8", lambda: ext.add_vec8(x, b)),
                 ("vec8+gs", lambda: ext.add_vec8_gs(x, b))]:
    torch.testing.assert_close(fn(), ref)          # BF16 默认 rtol=1.6e-2, atol=1e-5
    report(name, bench(fn), nbytes)

# 尾部与小规模的正确性
for m in [1, 7, 8, 9, 1000, 4097]:
    xs, bs = x[:m].clone(), b[:m].clone()
    torch.testing.assert_close(ext.add_vec8_gs(xs, bs), xs + bs)

# stride 与 broadcast
x2 = torch.randn(4096, 4096, device="cuda").to(torch.bfloat16)
bias = torch.randn(1, 4096, device="cuda").to(torch.bfloat16).expand(4096, 4096)  # stride (0, 1)
torch.testing.assert_close(ext.add_strided2d(x2, bias), x2 + bias)
xt = x2.t()                                                                        # stride (1, 4096)
torch.testing.assert_close(ext.add_strided2d(xt, bias), xt + bias)
# bias 只有 8 KB，可以忽略：流量是读 x、写 y 两份
report("strided (x)", bench(lambda: ext.add_strided2d(x2, bias)), 2 * x2.numel() * 2)
report("strided (x.t)", bench(lambda: ext.add_strided2d(xt, bias)), 2 * x2.numel() * 2)
```

两边都是转 float、加、舍入回 BF16，结果应当逐位相同，`assert_close` 的默认容差只是保险。

### 6. 应看到的量级

没有实测数据，下面是按前几章的分析给出的估计。不同型号、频率、功耗上限都会让数字变化：

| 版本 | 估计占标称带宽 | 依据 |
|---|---|---|
| 标量（每线程 2 B） | 60–80% | 在飞的读最多是需要量的 1.1 倍，扣掉算和写的时间就不够 |
| 向量化（每线程 16 B） | 87–92% | 有 8.8 倍余量，到可达屋顶 |
| 向量化 + grid-stride | 87–92% | 与上一行相当，或高 1–3 个百分点 |
| `torch.add` | 87–92% | A100 上每条读 8 B，但先发 4 条读，在飞的字节和 `int4` 版一样 |
| strided，`xs1 = 1` | 接近标量版 | 每线程仍然只读 2 B |
| strided，`x.t()` | 约为上一行的几分之一 | 每个元素从 L2 搬 32 B；准确倍数待实测 |

Table: A100 上各版本的有效带宽（估计，非实测）。前四行 n = 2²⁸，后两行是 4096 × 4096

后两行的矩阵只有 32 MiB，小于 L2。`bench` 每次计时前清了 L2，第一遍读仍然走 HBM。

自己跑的时候，两种结果要起疑：

- **标量版就到了 85% 以上**：多半是 L2 没清干净，或者 tensor 太小。
- **向量化版低于 80%**：先用 `cuobjdump -sass` 看有没有 `LDG.E.128`，再看是不是有指针没对齐、退回了标量路径。

### 7. ncu 报告应该怎么变

[上一篇](/kernel-profiling-from-lower-bound-to-ncu.html#3-用回-bf16-vector-add)给出了诊断：每条读搬得太少。改完之后，两份报告并排应该是这样：

| 指标 | 标量版 | 向量化版 | 怎么来的 |
|---|---:|---:|---|
| SOL Memory | 60–80% | 87–92% | 估计 |
| SOL Compute | 低 | 低 | 每 6 字节只算 1 次 |
| DRAM 读 / 写 | 1 GiB / 512 MiB | 1 GiB / 512 MiB | 推算，字节数没变 |
| Sectors/Req | 2 | 16 | 推算 |
| theoretical occupancy | 100% | 100% | 推算 |
| waves | 1214 | 152 | 推算，block 数只有 1/8 |
| 主要的 stall | long scoreboard | long scoreboard | 推断 |
| 结论 | 在飞的读不够 | 到可达屋顶了 | |

Table: BF16 vector add 向量化前后的 ncu 报告（A100，推算与估计，非实测）

**改好之后，主要的 stall 还是 long scoreboard。** 两份报告的 stall 几乎分不出来，差别在 SOL 和 Sectors/Req。带宽用满时 warp 当然都在等显存，所以要先看 SOL，不能只看 stall 就下结论。

### 8. 最后 8–10% 为什么拿不到

- **标称带宽是接口峰值，不是可达带宽**。HBM 要定期刷新，同一个 [bank](# "tip: DRAM 内部可以独立打开一行的分区；连续访问同一个 bank 的不同行，要先关上一行再开下一行") 换行要等，读和写切换方向也要等。本系列按标称的 87–92% 估计可达带宽。`add` 是 2 读 1 写，一定有方向切换；纯读的 kernel 能高一点。
- **启动与收尾**。kernel 开始时 warp 逐渐被调度、请求逐渐填满管道；结束时最后一批 block 收尾，SM 逐渐空闲。这两段带宽利用不足，对 0.8 ms 的 kernel 估计占 1–2%。
- **L2 的写回与分片**。写回的时机、L2 两个分区之间的流量，都不是 kernel 能控制的。
- **功耗与频率**。带宽压满时 HBM 与 SM 的功耗都高，GPU 可能降频，标称值对应的是理想条件。

这些合起来就是停在 90% 左右的原因。到了这里，再调 block 大小、展开次数、grid 倍数，差别都在测量误差以内。该做的是[第七章](#七融合90-之后)的事：融合，或者少做。

## 九、本文小结

### 1. 执行全貌回顾

一个 elementwise kernel 的时间几乎全花在一条路径上：warp 发出加载指令，32 个地址归并成 sector，经 L1、L2 到 HBM 取回，算完再写回。把前面各章放回这条路径：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：elementwise kernel 的访存路径：warp 的 32 个地址 → sector → L1 / L2 → HBM，以及决定带宽利用率的环节
flowchart TB
    HOST["<b>host 侧：TensorIterator 与 launch</b><br/>广播、合并维度、判断连续与对齐，选出 kernel（第五、六章）"]
    WARP["<b>一个 warp 的一条加载指令</b><br/>• 32 个线程、32 个地址<br/>• 每线程 2 B（BF16 标量）或 16 B（int4）（第三章）"]
    COAL["<b>合并：按 32 B sector 归并地址</b><br/>• 效率 = 有效字节 ÷ (sector 数 × 32 B)<br/>• 连续对齐 100%，跨步 ≥ 32 B 只剩 12.5%（第二章）"]
    L1["<b>L1：每 SM 192 KB</b><br/>128 B cache line = 4 个 sector"]
    L2["<b>L2：整卡 40 MB</b><br/>与 L1、HBM 之间都按 32 B sector 搬"]
    HBM["<b>HBM2e：2.0 TB/s，延迟 ~600 ns</b><br/>• BF16 add 每元素 6 B，$$n = 2^{28}$$ 时下界 0.81 ms<br/>• 估计能到约 90%（第八章）"]
    REG["<b>寄存器</b><br/>BF16 转 float 计算，舍回 BF16 写出（第三章）"]
    INF["<b>在飞请求（第四章）</b><br/>• Little's law：整卡约 1.2 MB，vector add 每 SM 约 7.4 KB 的读<br/>• warp 数 × 每条读的字节 × 每 warp 几条读"]
    FUSE["<b>融合（第七章）</b><br/>到 90% 之后：减少 HBM 总字节数"]
    HOST --> WARP --> COAL --> L1 --> L2 --> HBM
    HBM -- "数据返回" --> REG
    REG -- "store 同样按 sector 合并" --> COAL
    INF -.-> HBM
    FUSE -.-> HBM
```

图里几样东西存放的地方和寿命不同：

| 对象 | 谁产生、何时 | 存在哪里 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| 输入输出 tensor `x`、`b`、`y` | caching allocator，在算子调用时分配 | HBM | 到 tensor 释放 | 所有 SM、所有 kernel |
| sector / cache line 的副本 | warp 加载未命中时由硬件搬入 | L2（整卡共享）<br/>L1（本 SM） | 直到被替换；elementwise 数据读一次就不再用 | L2：整卡<br/>L1：本 SM 的线程 |
| `int4` 向量与 float 中间值 | 每个线程的加载与计算指令 | 寄存器 | 本次循环迭代 | 只有本线程 |
| 中间结果 `t1`、`t2`（`silu(x + b) * y`） | 不融合：前一个 kernel 写出<br/>融合：同一个 kernel 内算出 | 不融合：HBM 上的完整 tensor<br/>融合：寄存器 | 不融合：到下一个 kernel 读完<br/>融合：一个元素算完即丢 | 不融合：后续 kernel<br/>融合：本线程 |
| `OffsetCalculator`（sizes、strides、`IntDivider` 魔数） | host 侧 `make_offset_calculator(iter)`，每次 launch 前 | 被 lambda 按值捕获，作为 kernel 参数随 launch 传入 | 一次 launch | 这次 launch 的所有线程 |
| `vectorized_elementwise_kernel` 的模板实例 | 编译 PyTorch 时，每种 `scalar_t` × `vec_size` 生成一份 | PyTorch 的 CUDA 库二进制 | 整个进程；launch 时按 dtype 与 `vec_size` 选中一份 | — |

Table: elementwise kernel 里几个对象的产生时机、存放位置、寿命与可见范围

### 2. 要点回顾

- **合并**：一个 warp 的 32 个地址碰到多少个 32 B 的 sector，决定搬来的字节有多少有用。连续对齐 100%，跨步 2 是 50%，跨步 32 B 以上只剩 12.5%；AoS 是隐藏的跨步。
- **向量化**：每线程用 `int4` 一次读 16 字节，一条指令 512 字节，是 BF16 标量的 8 倍。指针要 16 字节对齐，尾部用标量补。
- **在飞的读**：带宽 × 延迟是必须同时在路上的字节数。vector add 每个 SM 要约 7.4 KB，BF16 标量要 59 个 warp 时刻在读，`int4` 只要 8 个。
- **多发几条读**：循环次数编译时未知，`#pragma unroll` 不会把读排到一起，要自己写成先读后算。
- **grid-stride**：grid 与 n 解耦，摊薄固定开销；影响只有几个百分点，ATen 没有用它。
- **stride 与 broadcast**：线性 index 拆成坐标再乘 stride；broadcast 就是 stride 为 0。最内维 stride 不是 1 时合并失效，但只用一次就不要先 `contiguous()`。
- **ATen**：连续时走 `vectorized_elementwise_kernel`，128 线程、每线程 8 个元素，只有最后一个 block 做边界检查；没对齐走 `unrolled_elementwise_kernel`；不连续走 `elementwise_kernel` 加 `OffsetCalculator`。`AT_DISPATCH_*` 按 dtype 选编译好的模板实例。
- **融合**：三个 kernel 每元素 16 字节，融合后 8 字节。单个 kernel 到 90% 之后，主要的办法是让它和邻居合并。

### 3. 速查表

| 访存模式（32 线程 × 4 B） | sector | 效率 |
|---|---|---|
| 连续、128 B 对齐 | 4 | 100% |
| 连续、起点偏移 4 B | 5 | 80% |
| 跨步 2 | 8 | 50% |
| 跨步 4 | 16 | 25% |
| 跨步 ≥ 8（≥ 32 B） | 32 | 12.5% |
| AoS 12 B 结构体只读一个字段 | 12 | 33% |

Table: 本篇数字汇总：访存模式的 sector 与效率

| 写法 | 每线程一次读 | 一个 warp 一条读 | 喂满带宽至少几个 warp | 放满时的余量 |
|---|---:|---:|---:|---:|
| BF16 标量 | 2 B | 64 B | 59 | 1.1 倍 |
| FP32 标量 | 4 B | 128 B | 30 | 2.2 倍 |
| BF16 vec4 | 8 B | 256 B | 15 | 4.4 倍 |
| BF16 `int4` | 16 B | 512 B | 8 | 8.8 倍 |

Table: vector add 各种写法的在飞字节（A100，每 SM 需要约 7.4 KB）

| kernel | grid | 每线程元素 | 估计占标称带宽 |
|---|---|---:|---|
| 标量 | n / 256 | 1 | 60–80% |
| 向量化 | n / 8 / 256 | 8 | 87–92% |
| 向量化 + grid-stride | SM 数 × blocks/SM × 2 | 8 × 循环次数 | 87–92% |

Table: 三版 BF16 add（n = 2²⁸，下界 0.81 ms，估计值）

| ATen（v2.14.0）的参数 | 值 |
|---|---|
| block 线程数 | 128 |
| 每线程元素 | 向量化 8 个（`io_size = 1` 时 16 个），未向量化 4 个，不连续 2 或 4 个 |
| 一次读几个元素 | min(16 / sizeof, 对齐允许的)；不是 sm_9x、sm_10x 时最多 4 个 |
| 最多维数 | 25（`MAX_DIMS`） |

Table: ATen elementwise kernel 的参数

[《按行归约（上）——共享内存与 reduction》](/row-wise-reduction-shared-memory.html)进入线程之间要协作的 kernel：对一行求和，要把 256 个线程各自的部分和加到一起，这需要 shared memory、warp shuffle 和 `__syncthreads()`。

## 十、自测

1. warp 内 32 个线程各读一个 `float`，地址连续且 128 字节对齐——需要几个 32 B sector？改成 stride 为 2 个 float 呢？起始地址偏移 4 字节呢？

   <details markdown="1"><summary>答案</summary>

   4 个 sector，100% 效率；stride 2 要 8 个 sector，只用了一半数据，50%；未对齐时 128 B 跨 5 个 sector，这一个 warp 的请求多 25%；数组连续的话，多出来的部分下一个 warp 会用到，HBM 流量基本不变。

   </details>

2. AoS `struct {float x, y, z;} p[n]` 只读所有的 `x`，合并效率是多少？怎么修？

   <details markdown="1"><summary>答案</summary>

   stride 12 字节，32 个 `x` 分布在 384 B、12 个 sector 里，有效 128 B，效率 33%；改成 SoA（三个独立数组）或一次把整个 struct 读进寄存器再选用。

   </details>

3. `float4` 加载要求什么对齐？一个 `n = 1000003` 的数组怎么处理尾部？

   <details markdown="1"><summary>答案</summary>

   16 字节对齐（指针地址是 16 的倍数，`cudaMalloc` 保证首地址，但 `x + 1` 这样的偏移不保证）；主循环按 4 个一组处理 1000000 个，最后 3 个用标量补，或让最后一个 block 走带边界检查的标量路径（ATen 的做法）。

   </details>

4. BF16 的 `y = x + b`，每线程一次读 8 字节。A100 上至少要几个 warp 同时有读在飞，才能喂满带宽？占用率 25% 够不够？

   <details markdown="1"><summary>答案</summary>

   需要约 7.4 KB 的读在飞。一条读是 32 × 8 = 256 字节，每个 warp 有 `x`、`b` 两条，共 512 字节；7.4 KB ÷ 512 ≈ 15 个。占用率 25% 是 16 个 warp，刚过线，几乎没有余量，和标量版放满 64 个 warp 的处境一样，还是可能喂不满。

   </details>

5. `y = relu(x) * 2 + b` 三个算子分开与融合后，每个元素各读写多少字节（BF16）？带宽利用率相同时快多少？

   <details markdown="1"><summary>答案</summary>

   分开：每个算子至少读 2 B、写 2 B，三个共 12 B，`+ b` 还要多读 2 B，共 14 B。融合：读 x、读 b、写结果，共 6 B。带宽利用率相同时，时间是原来的 6 ÷ 14 ≈ 43%，快约 2.3 倍。实际还要看 launch 开销和中间结果有没有留在 L2 里。

   </details>

6. `x` 是转置的 view，后面只有一个 kernel 用它一次。先 `x.contiguous()` 再算，会更快吗？

   <details markdown="1"><summary>答案</summary>

   不会。`contiguous()` 自己就要把跨步读做一遍，还多一次写副本和一次顺序读。后面要用好几次，而且跨步读明显比顺序读慢，才值得先整理。

   </details>

[^q0]: 先看那 10% 能不能拿。DRAM 的可达带宽本来就只有标称的 87–92%，90% 已经贴着上限，kernel 内部几乎没有余地（[第八章](#8-最后-810-为什么拿不到)）。能做的有两件。**一是确认没有隐藏的浪费**：地址是不是连续（AoS、最内维 stride 不是 1 都会多搬），是不是每线程一次读 16 字节，在飞的读够不够（[第二](#二一个-warp-的内存请求发生了什么)到[五章](#五非连续-tensorstride-与-broadcast)）；ATen 已经把这些做了（[第六章](#六读-aten-的-elementwise-实现)）。**二是让 kernel 消失**：三个 elementwise 分开是每元素 16 字节，融合成一个是 8 字节，也可以合进前后的 GEMM 或归约（[第七章](#七融合90-之后)）。
