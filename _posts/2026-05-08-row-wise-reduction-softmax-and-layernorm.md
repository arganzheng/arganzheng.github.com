---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（06）：按行归约（下）——softmax 与 LayerNorm"
subtitle: "Row-wise Reduction, Part 2: Softmax and LayerNorm"
date: 2026-05-08 12:00:00
tags: [CUDA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 PyTorch v2.14.0 发布于本文日期之后。

归约分两篇讲，这是第二篇。[《按行归约（上）——共享内存与 reduction》](/row-wise-reduction-shared-memory.html)搭好了骨架：每个线程先累加自己那一段，warp 内用 shuffle 合并，再经共享内存汇总成整行的一个数；一行放得进一个 warp 的寄存器就交给一个 warp，放不下就交给一个 block。那里只写了 RMSNorm，合并两份部分和就是做一次加法。

这一篇还走这条路，把加法换掉。softmax 和 LayerNorm 也要先对整行做归约，但麻烦一些：

- softmax 要先知道整行的最大值，才能开始求指数和，两个数有先后；
- LayerNorm 要均值和方差，按公式直接算，精度会丢得很厉害。

两者的解法是同一个思路：**归约的对象从一个数换成一组数，再写清楚两组怎样合成一组。** 归约的骨架（线程内累加、warp 内 shuffle、经共享内存汇总）一点不用改。核心问题是：

> **一行 128256 个 logits，寄存器和共享内存都放不下。softmax 要读几遍？能不能少读一遍？[^q0]**

> **均值 1000、方差 1 的 4096 个 FP32 数，用 E[x²] − E[x]² 算方差会得到多少？[^q1]**

## 一、总览

第二到五章讲 softmax。先看为什么要减最大值、因此要扫几遍；再推导只扫一遍就得到最大值与指数和的写法，叫 online softmax；然后按行长写两个 kernel，短行放进寄存器，长行用 online。第六章看 PyTorch 怎样按行长选实现。第七章讲 LayerNorm 的方差怎样算才准。第八章测试。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：softmax 要扫几遍，怎样合成一遍，短行与长行各怎么写，再到 LayerNorm 的方差
flowchart TB
    subgraph G1["softmax：最大值和指数和有先后（第二到六章）"]
        direction TB
        C2["<b>softmax 要扫几遍（第二章）</b><br/>• 减最大值，防止溢出<br/>• 三遍：求 m、求 l、写 y<br/>• 行放不下时，三遍就是读三次"]
        C3["<b>online softmax（第三章）</b><br/>• 一边读一边修正 (m, l)<br/>• 两份 (m, l) 怎样合并<br/>• 空状态与 −∞"]
        C4["<b>短行（第四章）</b><br/>• 一行一个 warp<br/>• 整行在寄存器里，三遍不多读"]
        C5["<b>长行（第五章）</b><br/>• 一行一个 block，用 online<br/>• 省多少看有多少行同时在算"]
        C6["<b>读 PyTorch SoftMax.cu（第六章）</b><br/>• 按行长分四条路径"]
        C2 -->|"能不能一遍求出两个数"| C3
        C2 -->|"行放得进寄存器"| C4
        C3 -->|"行放不下时用上它"| C5
        C4 --> C6
        C5 --> C6
    end
    C7["<b>LayerNorm：方差怎样算才准（第七章）</b><br/>• 两个大数相减，精度丢光<br/>• Welford 递推与合并<br/>• PyTorch 的实现"]
    C8["<b>测试与量级（第八章）</b><br/>• 容差为什么可能放过错误结果<br/>• 要覆盖哪些边界"]
    C6 -->|"同一个思路，换一组数"| C7
    C7 --> C8
    classDef g1 fill:#e3f2fd,stroke:#1565c0
    classDef g2 fill:#e8f5e9,stroke:#2e7d32
    classDef lab fill:#fff3e0,stroke:#b45309
    class C2,C3,C4,C5,C6 g1
    class C7 g2
    class C8 lab
```

**说明**：

- **要扫几遍**：先减去最大值再取指数，才不会溢出。最大值要看完整行才知道，于是有了先后（[第二章](#二softmax-要扫几遍)）。
- **online softmax**：最大值变了，已经加好的指数和乘一个系数就能修正，不用重算（[第三章](#三online-softmax一遍求出最大值与指数和)）。
- **短行**：行能放进一个 warp 的寄存器时，三遍都在寄存器里，HBM 只读一次，不需要 online（[第四章](#四短行一行一个-warp)）。
- **长行**：词表 logits 这样的长行哪里都放不下，online 把读 3 次减成 2 次（[第五章](#五长行一行一个-block用-online)）。
- **PyTorch 的做法**：BF16 行在 2048、9216、约 2.4 万个元素处换实现（[第六章](#六读-pytorch-softmaxcu)）。
- **LayerNorm**：用 Welford 递推，状态是（个数、均值、离差平方和）三个数（[第七章](#七layernorm方差怎样算才准)）。
- **测试**：softmax 的输出很小，默认容差可能放过整行都偏大的错误（[第八章](#八测试与量级)）。

本文没有 GPU 实测数据。时间是按硬件参数推算或估计的，会写明；寄存器数来自 NVCC 13.2.0（`-O3 -arch=sm_80`）的编译结果，精度的数字来自 CPU 上的 FP32 模拟。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | softmax 要扫几遍 | 为什么减最大值<br/>三遍的先后<br/>一行放不放得下 |
| 三 | online softmax：一遍求出最大值与指数和 | 单步更新<br/>合并两份状态<br/>空状态与 −∞<br/>FlashAttention 怎样用它 |
| 四 | 短行：一行一个 warp | 三遍都在寄存器里<br/>寄存器与驻留 |
| 五 | 长行：一行一个 block，用 online | 完整 kernel<br/>什么时候真的省 |
| 六 | 读 PyTorch SoftMax.cu | 四条路径与界限 |
| 七 | LayerNorm：方差怎样算才准 | 相消<br/>Welford 递推与合并<br/>PyTorch 的 `layer_norm` |
| 八 | 测试与量级 | 容差与边界样例<br/>估计的时间 |
| 九 | 本文小结 | 执行全貌<br/>两篇合起来：写一个按行归约的 kernel<br/>要点与速查表 |
| 十 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、softmax 要扫几遍

### 1. 为什么要减最大值

softmax 把一行数变成加起来等于 1 的一组正数：每个数取指数，再除以指数的总和。直接这样写会溢出，因为指数涨得很快：

| 格式 | 最大能存 | $$e^x$$ 从多大开始溢出 |
|---|---:|---:|
| FP16 | 65504 | $$x > 11.09$$ |
| BF16、FP32 | 约 $$3.4 \times 10^{38}$$ | $$x > 88.7$$ |

Table: 各格式下指数函数的溢出点

注意力分数和 LM head 的 logits 超过 11 很常见，训练不稳定时超过 88 也会出现。一旦溢出成无穷大，后面除出来就是 NaN。

解法是先减去整行的最大值 $$m$$：

$$
y_i = \frac{e^{x_i - m}}{\sum_{j} e^{x_j - m}}, \qquad m = \max_j x_j
$$

- **结果不变**：分子、分母同时除以了 $$e^m$$。
- **不会溢出**：所有指数都不大于 0，每一项在 0 到 1 之间。
- **不会除以 0**：最大值自己那一项是 $$e^0 = 1$$，分母至少是 1。

代价是多了一个先后：**不知道 $$m$$，一个指数都不能算。**

### 2. 三遍各做什么

| 遍 | 计算 | 要等谁 | 访存 |
|---|---|---|---|
| 1 | $$m = \max_j x_j$$ | — | 读 $$x$$ |
| 2 | $$l = \sum_j e^{x_j - m}$$ | $$m$$ | 读 $$x$$ |
| 3 | $$y_i = e^{x_i - m} / l$$ | $$m$$ 和 $$l$$ | 读 $$x$$，写 $$y$$ |

Table: 三遍 softmax 每一遍的计算、先后与访存

能不能合掉一遍？一个常见的想法是：第二遍算出 $$e^{x_i - m}$$ 时就写到 $$y$$，最后再乘 $$1/l$$。但「最后再乘」要把 $$y$$ 读回来再写一次。算下来是读 $$x$$ 两次、写 $$y$$、再读 $$y$$、再写 $$y$$，共读 3 写 2，反而更多。

所以要减少遍数，不能靠重排这三步，得让 $$m$$ 和 $$l$$ 在同一遍里出来。

### 3. 一行放不放得下，决定要不要在意遍数

三遍不一定是从 HBM 读三次。一行读进来以后如果能留在寄存器或共享内存里，后两遍就不碰 HBM：

| 一行多长（BF16） | 大小 | 放得进哪里 | 三遍从 HBM 读几次 |
|---:|---:|---|---:|
| 1024 | 2 KiB | 一个 warp 的寄存器 | 1 |
| 4096 | 8 KiB | 一个 block 的寄存器 | 1 |
| 16384 | 32 KiB | 共享内存，默认上限 48 KB | 1 |
| 128256（Llama 3 的词表） | 250.5 KiB | 都放不下，共享内存最多 163 KB | 3 |

Table: 行长、能放在哪里与读取次数

放得下时，三遍只是三个寄存器循环，多花一点指令，对 memory-bound 的 softmax 影响很小。放不下时，每一遍都是实打实的流量。**online softmax 就是为放不下的情形准备的。** 还有一种情形更极端：attention 的分数矩阵 $$QK^T$$ 大到根本不应该写出来，见[第三章第 4 节](#4-flashattention-怎样用它)。

## 三、online softmax：一遍求出最大值与指数和

### 1. 一个一个吃进去

Milakov 与 Gimelshein（2018，《Online normalizer calculation for softmax》）注意到：$$l$$ 虽然依赖 $$m$$，但 $$m$$ 中途变了，已经加好的 $$l$$ **乘一个系数就能修正**。

维护两个数：$$m$$ 是目前见过的最大值，$$l$$ 是目前为止的 $$\sum e^{x_j - m}$$。来了新元素 $$x$$：

$$
m_{\text{new}} = \max(m, x), \qquad l_{\text{new}} = l \cdot e^{m - m_{\text{new}}} + e^{x - m_{\text{new}}}
$$

第一项把旧的和换算到新的最大值：原来每一项是 $$e^{x_j - m}$$，乘上 $$e^{m - m_{\text{new}}}$$ 就成了 $$e^{x_j - m_{\text{new}}}$$。第二项是新元素自己的贡献。最大值没变时系数是 1，就是普通的累加。

用 $$x = [1, 3, 2, 5]$$ 走一遍，从 $$(-\infty, 0)$$ 开始：

| 吃进 | $$m$$ | $$l$$ 怎样更新 | $$l$$ | 说明 |
|---:|---:|---|---:|---|
| 1 | 1 | $$0 + e^{0}$$ | 1.0000 | 第一个元素 |
| 3 | 3 | $$1 \cdot e^{1-3} + e^{0}$$ | 1.1353 | 最大值从 1 变 3，旧的和乘 $$e^{-2}$$ |
| 2 | 3 | $$1.1353 \cdot e^{0} + e^{2-3}$$ | 1.5032 | 最大值没变 |
| 5 | 5 | $$1.5032 \cdot e^{3-5} + e^{0}$$ | 1.2034 | 再换算一次 |

Table: online softmax 逐个吃进 (m, l) 的过程（x = [1, 3, 2, 5]）

核对：先求最大值 5，再直接求和，$$e^{-4} + e^{-2} + e^{-3} + e^{0} = 1.2034$$，一样。最后的输出是 $$[0.0152, 0.1125, 0.0414, 0.8310]$$。

写出 $$y$$ 还要再过一遍 $$x$$，所以长行从读 3 次减到读 2 次。

### 2. 两份 (m, l) 怎样合成一份

一个线程一个一个吃太慢，要能分给几百个线程。线程 a 处理了一部分元素，得到 $$(m_a, l_a)$$；线程 b 处理另一部分，得到 $$(m_b, l_b)$$。合并的办法和单步更新是同一个道理，两边都换算到共同的最大值，再相加：

$$
m = \max(m_a, m_b), \qquad l = l_a \cdot e^{m_a - m} + l_b \cdot e^{m_b - m}
$$

先合谁后合谁，数学上结果都一样，所以能放进上一篇的归约骨架，只把加法换成这个公式。缩小到 4 个 lane、8 个元素，逐步看：

{% include anim.html name="row-wise-reduction-softmax-and-layernorm-online-merge" title="online softmax 在 warp 内并行合并 (m, l) 的逐步演示（缩小为 4 个 lane、d = 8）" %}

> [!NOTE] Java 经验参照：Stream.reduce 的 identity、accumulator 与 combiner
> 三参数的 `Stream.reduce(identity, accumulator, combiner)` 和这里一一对应：identity 是空状态 $$(-\infty, 0)$$，accumulator 是「吃进一个元素」，combiner 是两份状态的合并。
>
> Javadoc 要求 combiner 满足结合律，identity 是它的单位元，并且先把元素变成一份状态再合并，与直接吃进去结果相同。这里都成立：$$(-\infty, 0)$$ 吃进 $$x$$ 得到 $$(x, 1)$$，再和 $$(m, l)$$ 合并，就是单步更新公式。所以并行流可以随便切分，GPU 上也可以随便分给线程。
>
> 对不上的地方：这些条件是对精确的数学说的。GPU 上用 FP32 计算，切分方式不同，最后几位会不同，原因见[《按行归约（上）——共享内存与 reduction》的「归约顺序变了，和就变」一章](/row-wise-reduction-shared-memory.html#十归约顺序变了和就变)。

### 3. 空状态与 −∞

$$m = -\infty$$ 表示还没有吃进任何有效的元素。它会在两种情况下出现：有的线程一个元素都没分到，或者元素本身就是 $$-\infty$$。后一种很常见，注意力的掩码、采样时禁掉某些词，都是把分数设成 $$-\infty$$。

麻烦在于 $$(-\infty) - (-\infty)$$ 是 NaN，而 NaN 一旦进入 $$l$$ 就再也出不去。要处理两处：

| 哪里 | 没处理会怎样 | 处理办法 |
|---|---|---|
| 吃进一个 $$-\infty$$，此时最大值也是 $$-\infty$$ | $$e^{x - m}$$ 得 NaN | $$x$$ 是 $$-\infty$$ 时，它的贡献直接记 0 |
| 合并两份空状态 | $$e^{m_a - m}$$ 得 NaN | 合并后的 $$m$$ 是 $$-\infty$$ 时，不乘系数 |

Table: online softmax 里两处要单独处理的 −∞

整行都是 $$-\infty$$ 时没有合理的输出，PyTorch 返回一行 NaN，下面的 kernel 也一样。

### 4. FlashAttention 怎样用它

attention 里 softmax 的结果还要乘 $$V$$。FlashAttention（Dao 等，2022）把同一个修正再用一次：不只 $$l$$ 可以乘系数修正，累加到一半的输出 $$O = \sum_j e^{x_j - m} v_j$$ 也可以乘同一个系数。于是 $$K$$、$$V$$ 分块读进来，每来一块就更新 $$(m, l, O)$$，分数矩阵和概率矩阵从头到尾不用写出来，输出也不用再读一遍，读 $$K$$、$$V$$ 只要一次。完整推导在[《Attention Kernel》的「FlashAttention」一章](/attention-kernels-flashattention-and-pagedattention.html#三flashattention中间结果只活一个-tile)。

## 四、短行：一行一个 warp

一行不超过 2048 个元素时，一个 warp 的寄存器装得下。每个 lane 分到最多 64 个元素，三遍都在寄存器里做，归约只要 warp 内的 5 步 shuffle，没有共享内存，也没有栅栏：

```cpp title="softmax.cu：短行，一行一个 warp，三遍都在寄存器里"
// 一行一个 warp；ITEMS * 32 >= d。blockDim.x / 32 就是一个 block 处理的行数
template <int ITEMS>
__global__ void softmax_warp_kernel(__nv_bfloat16* __restrict__ out,
                                    const __nv_bfloat16* __restrict__ in,
                                    int rows, int d) {
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  // !ref sm-return
  if (row >= rows) return;

  const __nv_bfloat16* x = in + (size_t)row * d;
  __nv_bfloat16* y = out + (size_t)row * d;

  float v[ITEMS];
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int idx = lane + i * 32;
    // !ref sm-pad
    v[i] = idx < d ? __bfloat162float(x[idx]) : -INFINITY;
  }

  // 第一遍：最大值
  float m = -INFINITY;
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) m = fmaxf(m, v[i]);
  m = warp_reduce_max(m);

  // 第二遍：指数和
  float l = 0.f;
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    // !ref sm-keep +1
    v[i] = __expf(v[i] - m);
    l += v[i];
  }
  l = warp_reduce_sum(l);
  const float inv_l = 1.f / l;

  // 第三遍：写出
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int idx = lane + i * 32;
    if (idx < d) y[idx] = __float2bfloat16(v[i] * inv_l);
  }
}
```

`warp_reduce_sum` 就是上一篇那个函数，`warp_reduce_max` 把加法换成 `fmaxf`。

**说明**：

- [越界的行直接退出](#sm-return)：一行归一个 warp，要退就是整个 warp 一起退，不会有人在 shuffle 里等不到。
- [越界的元素填 $$-\infty$$](#sm-pad)：它不影响最大值，指数是 0，也不影响和。所以 $$d$$ 不必是 32 的倍数，小于 32 也行。
- [指数算一次就留着](#sm-keep)：第三遍直接乘 `inv_l`，不用再算。
- 每个 lane 一次读 2 字节，一个 warp 一次读 64 字节，是半条 cache line。剩下的半条由下一轮循环读，在 L1 里命中，HBM 流量没有变多。改用 `__nv_bfloat162` 一次读两个，可以把两次访问并成一次。
- 没有用 online 递推。行在寄存器里，先求最大值不多读一个字节；online 反而要多算指数。
- `__expf` 是硬件的近似指令，由[特殊函数单元](# "tip: Special Function Unit，SFU：SM 里专门算 sin、cos、倒数、平方根、指数近似值的单元")计算，误差约 2 个 FP32 ulp，对 BF16 输出足够。`expf` 更准，但要十几条指令。

**行长的上限由寄存器决定：**

| `ITEMS` | 能处理的 $$d$$ | 每线程寄存器 | 每 SM 驻留几个 block（128 线程） | warp | 占用率 |
|---:|---:|---:|---:|---:|---:|
| 32 | ≤ 1024 | 48 | 10 | 40 | 63% |
| 64 | ≤ 2048 | 80 | 6 | 24 | 38% |
| 128 | ≤ 4096 | 168 | 3 | 12 | 19% |

Table: warp 版 softmax 的寄存器与驻留数（NVCC 13.2.0 编译结果；驻留数按每 SM 65536 个寄存器推算）

$$d = 4096$$ 时每个 SM 只剩 12 个 warp。它们算指数的时候，没有别的 warp 在读数据，带宽就空着。PyTorch 把这条路的上限定在 2048，源码没写理由，多半也是因为寄存器。

## 五、长行：一行一个 block，用 online

### 1. 完整 kernel

一行 128256 个 logits，用 512 个线程的 block，每个线程一次读 8 个 BF16，大约读 31 次。先写出合并两份状态的函数，后面三处都用它：

```cpp title="softmax.cu：长行，online softmax"
struct ML { float m, l; };                    // 最大值，相对它的指数和

__device__ __forceinline__ ML merge(ML a, ML b) {
  const float m = fmaxf(a.m, b.m);
  // !ref ol-empty
  if (m == -INFINITY) return {m, a.l + b.l};  // 两边都空：0 + 0；有 NaN 时让它传下去
  return {m, a.l * __expf(a.m - m) + b.l * __expf(b.m - m)};
}

__device__ __forceinline__ ML warp_merge(ML s) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const ML o = {__shfl_xor_sync(0xffffffffu, s.m, off),
                  __shfl_xor_sync(0xffffffffu, s.l, off)};
    s = merge(s, o);
  }
  return s;
}

// 一行一个 block，512 个线程。要求 d 是 8 的倍数，in / out 按 16 字节对齐
__global__ void __launch_bounds__(512)
softmax_online_kernel(__nv_bfloat16* __restrict__ out,
                      const __nv_bfloat16* __restrict__ in, int d) {
  // !ref ol-soa
  __shared__ float sm[32], sl[32];
  const uint4* x = reinterpret_cast<const uint4*>(in + (size_t)blockIdx.x * d);
  uint4* y = reinterpret_cast<uint4*>(out + (size_t)blockIdx.x * d);
  const int nvec = d / 8;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nwarps = blockDim.x >> 5;

  // 第一遍读：每个线程累积自己的 (m, l)
  ML s = {-INFINITY, 0.f};
  for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
    const uint4 raw = x[i];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    // !ref ol-local +5
    float v[8], m = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      v[2 * j] = f.x; v[2 * j + 1] = f.y; m = fmaxf(m, fmaxf(f.x, f.y)); }
    float l = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      // !ref ol-inf
      l += (v[j] == -INFINITY) ? 0.f : __expf(v[j] - m);
    s = merge(s, {m, l});
  }

  // !ref ol-reduce +11
  s = warp_merge(s);
  if (lane == 0) { sm[wid] = s.m; sl[wid] = s.l; }
  __syncthreads();
  if (wid == 0) {
    ML t = {-INFINITY, 0.f};
    if (lane < nwarps) t = {sm[lane], sl[lane]};
    t = warp_merge(t);
    if (lane == 0) { sm[0] = t.m; sl[0] = t.l; }
  }
  __syncthreads();
  const float m = sm[0], inv_l = 1.f / sl[0];

  // 第二遍读：写出 y
  for (int i = threadIdx.x; i < nvec; i += blockDim.x) {
    const uint4 raw = x[i];
    uint4 o;
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    __nv_bfloat162* q = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      q[j] = __floats2bfloat162_rn(__expf(f.x - m) * inv_l, __expf(f.y - m) * inv_l);
    }
    y[i] = o;
  }
}

// host 侧按行长选实现；做不了的返回 false，由调用方报错
bool softmax_bf16(__nv_bfloat16* out, const __nv_bfloat16* in, int rows, int d,
                  cudaStream_t stream) {
  if (rows == 0 || d == 0) return true;
  if (d <= 2048) {
    const int grid = (rows + 3) / 4;               // 128 个线程 = 4 个 warp = 4 行
    if (d <= 1024) softmax_warp_kernel<32><<<grid, 128, 0, stream>>>(out, in, rows, d);
    else           softmax_warp_kernel<64><<<grid, 128, 0, stream>>>(out, in, rows, d);
    return true;
  }
  if (d % 8 != 0) return false;
  softmax_online_kernel<<<rows, 512, 0, stream>>>(out, in, d);
  return true;
}
```

**说明**：

- [先在 8 个元素里求最大值](#ol-local)，算出这一小段的 $$(m, l)$$，再和已有的状态合并。这样每 8 个元素算 8 + 2 次指数；逐个吃进要算 16 次。
- [$$-\infty$$ 的贡献记 0](#ol-inf)，[两份空状态合并不乘系数](#ol-empty)，对应第三章的两处。
- [归约的三步](#ol-reduce)和上一篇的 `block_reduce_sum` 一样：warp 内合并，写共享内存，第一个 warp 再合并一次，广播。只是合并的函数换了。
- [$$m$$ 和 $$l$$ 各用一个数组](#ol-soa)，不把结构体数组放进共享内存。第一个 warp 的 32 个线程先读 32 个连续的 `sm`，再读 32 个连续的 `sl`，都不撞 bank；换成结构体数组，相邻线程隔 2 个字，每次要 2 趟。
- 编译结果是 23 个寄存器、256 字节共享内存，每个 SM 能放满 2048 个线程，也就是 4 行。

### 2. 什么时候真的省一次读

![长行 softmax 的三遍写法与 online 写法各搬几遍数据](/img/in-post/row-wise-reduction-softmax-and-layernorm-passes.svg)

以训练时的 logits 为例，4096 行、每行 128256 个 BF16，整个矩阵搬一遍是 1.05 GB，A100 上 0.53 ms：

| 写法 | HBM 流量 | 下界 |
|---|---:|---:|
| 三遍：读 3 写 1 | 4.20 GB | 2.10 ms |
| online：读 2 写 1 | 3.15 GB | 1.58 ms |

Table: 4096 行 × 128256 的 softmax（A100，推算）

**这个差别有前提：第二遍读的时候，数据已经不在 L2 里。** 一张 A100 上同时在算的有 $$108 \times 4 = 432$$ 行，共 111 MB，比 40 MB 的 L2 大得多，每行刚读完就被别的行挤出去了。

推理时常常只算每个请求最后一个位置，几十行 logits 一共十几 MB，L2 装得下。这时不管读几遍，HBM 上都只读一次，online 省的只是 L2 的流量和一轮循环。行数超过约 160 行，才开始有明显差别。

## 六、读 PyTorch SoftMax.cu

`torch.softmax` 沿最后一维计算时，`host_softmax` 按行长选实现：

```cpp title="aten/src/ATen/native/cuda/SoftMax.cu：host_softmax 按 dim_size 分派（PyTorch v2.14.0，节选）"
          // !ref pt-warp
          if (dim_size <= 2048 && dim_size*sizeof(scalar_t) <= 8192) {
              // ... 行数很多时分批 ...
              dispatch_softmax_forward<scalar_t, scalar_t, accscalar_t, is_log_softmax, false>(
                output_ptr, input_ptr, dim_size, dim_size, std::min<int64_t>(remaining, chunk_size), nullptr/* not masked */);
          } else {
            constexpr int ILP = sizeof(float4) / sizeof(scalar_t);
              // ...
              dim3 block = SoftMaxForward_getBlockSize(dim_size);
              size_t smem_reduction_sz = block.x / at::cuda::warp_size() * sizeof(accscalar_t);
              // !ref pt-smem +6
              auto max_elements_per_smem = (at::cuda::getCurrentDeviceProperties()->sharedMemPerBlock -
                smem_reduction_sz) / sizeof(scalar_t);

              bool can_use_smem = static_cast<size_t>(dim_size) < max_elements_per_smem;
              can_use_smem &= !(reinterpret_cast<uintptr_t>(input_ptr) % ALIGN_BYTES);
              can_use_smem &= (!(reinterpret_cast<uintptr_t>(output_ptr) % ALIGN_BYTES));
              can_use_smem &= !(dim_size % ILP);

              // !ref pt-reg +1
              int32_t potential_reg_cnt = potential_register_count(dim_size, block.x);
              if(potential_reg_cnt < 10){
                // ... cunn_SoftMaxForwardReg<..., 1 到 9> ...
              } else if (can_use_smem) {
                // ... cunn_SoftMaxForwardSmem ...
              } else {
                // ... cunn_SoftMaxForward ...
              }
          }
```

代入 BF16，四条路径的界限是具体的数：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 280}}}%%
%% 图：SoftMax.cu 按行长选实现：一个 warp 的寄存器、一个 block 的寄存器、共享内存、重读 HBM
flowchart TB
    classDef q fill:#fef9c3,stroke:#a16207
    classDef k fill:#dbeafe,stroke:#1d4ed8
    classDef k2 fill:#dcfce7,stroke:#15803d
    classDef k3 fill:#fee2e2,stroke:#b91c1c
    Q1{"d ≤ 2048，且一行不超过 8 KiB？"}:::q
    Q1 -->|"是"| WS["<b>dispatch_softmax_forward</b><br/>• 一行一个 warp，留在寄存器<br/>• 不用共享内存和栅栏"]:::k2
    Q1 -->|"否，block 是 1024 个线程"| Q2{"每线程不到 10 个元素？<br/>d ≤ 9216"}:::q
    Q2 -->|"是"| REG["<b>cunn_SoftMaxForwardReg</b><br/>一行一个 block，留在寄存器"]:::k
    Q2 -->|"否"| Q3{"整行放得进 48 KB 共享内存？<br/>BF16：d < 24512，对齐，是 8 的倍数"}:::q
    Q3 -->|"是"| SM["<b>cunn_SoftMaxForwardSmem</b><br/>第一遍读进共享内存，后两遍从那里读"]:::k
    Q3 -->|"否"| GL["<b>cunn_SoftMaxForward</b><br/>三遍都重读输入"]:::k3
```

**说明**：

- [第一条路](#pt-warp)和第四章的 kernel 是同一种写法，也是三遍、不用 online。block 固定 128 个线程、4 个 warp；行不超过 128 个元素时，一个 warp 处理 2 行。FP64 的行到 1024 个元素为止。
- [第二条路](#pt-reg)也不碰共享内存里的整行，只用它归约：9216 个元素以内，1024 个线程每人留不到 10 个。
- [第三条路](#pt-smem)用的上限是默认的 48 KB，没有去申请更大的：$$(49152 - 128) / 2 = 24512$$ 个 BF16。
- 第四条路读 3 次，**词表 logits 走的就是它**。三遍里前两遍各用一次上一篇讲过的 block 归约。PyTorch 没有 online 版本，第五章的 kernel 补的就是这一格。
- 源码里还有 `cunn_SoftMaxForwardGmem` 和 `cunn_SoftMaxForwardFast`，只在 ROCm 上启用。

warp 内归约是两层循环，一次归约几行：

```cpp title="aten/src/ATen/native/cuda/PersistentSoftmax.cuh：warp_reduce（PyTorch v2.14.0）"
template <typename acc_t, int WARP_BATCH, int WARP_SIZE, template<typename> class ReduceOp>
__device__ __forceinline__ void warp_reduce(acc_t* sum) {
    ReduceOp<acc_t> r;
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        #pragma unroll
        for (int i = 0;  i < WARP_BATCH;  ++i) {
            acc_t b = WARP_SHFL_XOR(sum[i], offset, WARP_SIZE);
            sum[i] = r(sum[i], b);
        }
    }
}
```

归约用的函数从模板参数 `ReduceOp` 传进来，求最大值传 `Max`，求和传 `Add`。这正是本篇开头说的：骨架不变，只换合并的函数。

## 七、LayerNorm：方差怎样算才准

### 1. 按公式直接算，精度会丢光

LayerNorm 先减均值、再除以标准差，最后乘 $$\gamma$$、加 $$\beta$$：

$$
y = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \cdot \gamma + \beta, \qquad \mu = \frac{1}{d}\sum x_j, \quad \sigma^2 = \frac{1}{d}\sum (x_j - \mu)^2
$$

它比 RMSNorm 多要一个均值。Llama 系的模型用 RMSNorm 取代 LayerNorm，少算这一个数是工程上的理由之一。

教科书里有一个公式，一遍就能算出方差：同时累加 $$\sum x$$ 和 $$\sum x^2$$，最后 $$\sigma^2 = E[x^2] - E[x]^2$$。数学上没错，用 FP32 算却可能错得离谱。拿 3 个数看：

![两个约一百万的数相减，方差只剩最后几位](/img/in-post/row-wise-reduction-softmax-and-layernorm-cancellation.svg)

两个几乎相等的大数相减，前面相同的位全抵消了，只剩最后几位，而那几位本来就是舍入过的。这叫**相消**。元素一多，累加过程还会再丢几位：

| 均值（标准差都是 1） | 真实方差 | $$E[x^2] - E[x]^2$$ | Welford 递推 |
|---:|---:|---:|---:|
| 0 | 1.0059 | 1.0058 | 1.0059 |
| 10 | 0.9792 | 0.9793 | 0.9792 |
| 100 | 0.9862 | 0.9814 | 0.9862 |
| 1000 | 0.9880 | **3.5** | 0.9880 |
| 3000 | 0.9778 | **−22** | 0.9778 |

Table: 4096 个 FP32 随机数的方差，两种算法的结果（CPU 上用 numpy 逐个累加模拟）

均值是标准差的 1000 倍时，结果已经完全不对；3000 倍时方差是负数，开方得到 NaN。RMSNorm 没有这个问题：它要的就是 $$\sum x^2$$，不减任何东西。

### 2. Welford：每一步都减当前的均值

Welford（1962）的办法是不累加原始的平方，而是累加**离当前均值的距离**。维护三个数：个数 $$n$$、均值 $$\mu$$、离差平方和 $$M_2$$。来了一个 $$x$$：

$$
n \leftarrow n + 1, \quad \delta = x - \mu, \quad \mu \leftarrow \mu + \frac{\delta}{n}, \quad M_2 \leftarrow M_2 + \delta \cdot (x - \mu)
$$

最后一步里的 $$\mu$$ 是更新之后的。用同样的 3 个数走一遍：

| 吃进 $$x$$ | $$n$$ | $$\delta$$（减旧均值） | 新的 $$\mu$$ | $$M_2$$ |
|---:|---:|---:|---:|---:|
| 1000 | 1 | 1000 | 1000 | $$0 + 1000 \times 0 = 0$$ |
| 1002 | 2 | 2 | 1001 | $$0 + 2 \times 1 = 2$$ |
| 1006 | 3 | 5 | 1002.667 | $$2 + 5 \times 3.333 = 18.667$$ |

Table: Welford 递推在三个数上的过程

方差是 $$18.667 / 3 = 6.222$$，和按定义算的一致。从第二个数开始，参加乘法的都是个位数，没有两个大数相减。

### 3. 两份状态怎样合并

和 online softmax 一样，要分给很多线程，就得能把两份状态合成一份（Chan 等，1979）：

$$
n = n_a + n_b, \quad \delta = \mu_b - \mu_a, \quad \mu = \mu_a + \delta \cdot \frac{n_b}{n}, \quad M_2 = M_{2,a} + M_{2,b} + \delta^2 \cdot \frac{n_a n_b}{n}
$$

$$M_2$$ 的第三项补上的是：两组各自以自己的均值为中心，合起来以后中心变了，距离也变了。

![两个线程的 Welford 状态合并成一个](/img/in-post/row-wise-reduction-softmax-and-layernorm-welford-merge.svg)

于是归约的骨架还是不变，一组数从两个变成三个。三个做法放在一起：

| 做法 | 要几次归约 | 每组几个数 | 精度 | 什么时候用 |
|---|---:|---:|---|---|
| $$E[x^2] - E[x]^2$$ | 1 | 2 | 均值大时完全不可用 | 不用 |
| 先归约出均值，再归约 $$(x - \mu)^2$$ | 2 | 1 | 好 | 行留在寄存器里，第二遍不碰 HBM |
| Welford | 1 | 3 | 好 | 行放不下，或只想扫一遍 |

Table: 求方差的三种做法

Welford 每个元素要多做一次除法。LayerNorm 是 memory-bound 的，这点计算不影响时间。

### 4. PyTorch 的 `layer_norm`

`F.layer_norm` 在 CUDA 上走 `layer_norm_kernel.cu`，一行一个 block，128 个线程（4 个 warp），用的就是 Welford。每吃进一个元素：

```cpp title="aten/src/ATen/native/cuda/layer_norm_kernel.cu：cuWelfordOnlineSum（PyTorch v2.14.0，略去 ROCm 分支）"
template<typename U, bool rms_norm> __device__
WelfordDataLN cuWelfordOnlineSum(
  const U val,
  const WelfordDataLN& curr_sum)
{
  if constexpr (!rms_norm){
    U delta = val - curr_sum.mean;
    U new_count = curr_sum.count + 1.f;
    // TODO: should this use __fdividef?
    // !ref ln-rcp
    auto fn_rcp_mul = [](auto a, auto b) {return a * (1.0f / b);};
    //proper division is slow, this is less accurate but noticeably faster:
    U new_mean = curr_sum.mean + fn_rcp_mul(delta, new_count);
    return {new_mean, curr_sum.sigma2 + delta * (val - new_mean), new_count};
  } else{
    // !ref ln-rms
    return {0.f, curr_sum.sigma2 + val * val, 0};
  }
}
```

warp 之间在共享内存里两两合并：

```cpp title="aten/src/ATen/native/cuda/layer_norm_kernel.cu：compute_stats 的跨 warp 归约（PyTorch v2.14.0，节选）"
      for (int offset = blockDim.y/2;  offset > 0;  offset /= 2) {
        // upper half of warps write to shared
        // !ref ln-write +5
        if (threadIdx.x == 0 && threadIdx.y >= offset && threadIdx.y < 2*offset) {
          const int wrt_y = threadIdx.y - offset;
          meansigmabuf[2*wrt_y] = wd.mean;
          meansigmabuf[2*wrt_y+1] = wd.sigma2;
          countbuf[wrt_y] = wd.count;
        }
        __syncthreads();
        // lower half merges
        // !ref ln-merge +5
        if (threadIdx.x == 0 && threadIdx.y < offset) {
          WelfordDataLN wdB{meansigmabuf[2*threadIdx.y],
                          meansigmabuf[2*threadIdx.y+1],
                          countbuf[threadIdx.y]};
          wd = cuWelfordCombine<rms_norm>(wd, wdB);
        }
        __syncthreads();
      }
```

**说明**：

- [除法写成乘倒数](#ln-rcp)：注释说精确的除法慢，这样略不准但明显更快。
- [`rms_norm` 为真时](#ln-rms)只累加平方，同一份代码编译出 RMSNorm。
- 跨 warp 用的是上一篇的 v2 那种树：[后一半 warp 写](#ln-write)、等齐、[前一半合并](#ln-merge)、再等齐。4 个 warp 只有 2 级，所以没有再用第二次 shuffle。
- 均值和方差放一个数组、个数单独放一个数组。源码注释说，如果把三个 float 当一个结构体写进共享内存，一个线程要连续写 3 个数，会有 bank conflict。
- 走这个版本的条件和上一篇讲 `F.rms_norm` 时一样：指针对齐，$$d$$ 是 4 的倍数。不满足时退回两个 kernel：第一个用 `WelfordOps`（`torch.var`、`torch.std` 也用它）求均值和方差，写到 HBM；第二个读回来做缩放。

## 八、测试与量级

### 1. 容差会放过整行偏大的错误

softmax 的输出很小。$$d = 4096$$、各个数差不多大时，每个输出约 $$2.4 \times 10^{-4}$$。`assert_close` 对 BF16 允许的误差是 $$10^{-5} + 0.016 \times$$ 期望值，这里约 $$1.4 \times 10^{-5}$$，其中固定的 $$10^{-5}$$ 占了大头。于是：

- 每个概率都算大 5%，误差是 $$1.2 \times 10^{-5}$$，**测试照样通过**，而整行加起来已经是 1.05；
- 只要有几个数明显比别的大，概率就不再这么小，同样的错误会被查出来。所以只用 `randn × 3` 这样的随机输入，看不出测试本身有漏洞。

所以除了逐元素比较，还要检查每行的和约等于 1，并且专门测几类边界：

| 输入 | 查什么 |
|---|---|
| 一行全是同一个数 | 上面说的漏洞：看行和 |
| $$d$$ = 1、7、33、1000 | 空的 lane、不是 32 的倍数 |
| $$d$$ = 2048、4096、128256 | 两种实现各自的范围 |
| 前一半是 $$-\infty$$ | 掩码：不能出 NaN |
| 整行都是 $$-\infty$$ | 应该整行 NaN，和 PyTorch 一致 |

Table: softmax 要覆盖的输入

### 2. 测试脚本

<details markdown="1"><summary>展开 test_softmax.py：绑定、正确性测试与计时（约 75 行）</summary>

```python title="test_softmax.py：绑定、正确性测试与计时"
import torch
from torch.utils.cpp_extension import load_inline

# softmax.cu 开头要有 #include <cuda_bf16.h> 与 <math.h>，以及 warp_reduce_sum / warp_reduce_max
src = open("softmax.cu").read()

bind = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

at::Tensor softmax(at::Tensor x) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous(), "need contiguous [rows, d] on GPU");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "need bf16");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "need 16-byte alignment");
  const c10::cuda::CUDAGuard guard(x.device());
  auto y = at::empty_like(x);
  const bool ok = softmax_bf16(
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      x.size(0), x.size(1), at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(ok, "d > 2048 must be a multiple of 8");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
"""

ext = load_inline(
    name="softmax_ext",
    cpp_sources="at::Tensor softmax(at::Tensor x);",
    cuda_sources=src + bind,
    functions=["softmax"],
    extra_cuda_cflags=["-O3"],
)

def check(x):
    y = ext.softmax(x)
    ref = torch.softmax(x.float(), dim=-1).to(torch.bfloat16)
    torch.testing.assert_close(y, ref, equal_nan=True)
    s = y.float().sum(-1)
    s = s[~s.isnan()]                              # 整行 -inf 的行是 NaN，已经和 ref 比过
    torch.testing.assert_close(s, torch.ones_like(s), rtol=0, atol=1e-2)

inf = float("inf")
for d in (1, 7, 33, 1000, 2048, 4096, 128256):
    x = (torch.randn(64, d, device="cuda") * 3).to(torch.bfloat16)
    check(x)
    check(torch.zeros_like(x))                     # 一行全是同一个数
    if d > 1:
        m = x.clone(); m[:, : d // 2] = -inf       # 掩码
        check(m)
    a = x.clone(); a[3] = -inf                     # 第 3 行整行 -inf
    check(a)

# 计时：bench 与 report 见《访存合并与 elementwise kernel》
for rows, d in ((8192, 1024), (8192, 2048), (4096, 128256)):
    x = torch.randn(rows, d, device="cuda", dtype=torch.bfloat16)
    nbytes = 2 * x.numel() * 2                     # 至少读一次、写一次
    report(f"ours {d}", bench(lambda: ext.softmax(x)), nbytes)
    report(f"torch {d}", bench(lambda: torch.softmax(x, -1)), nbytes)
```

</details>

行和的容差取 $$10^{-2}$$：输出舍入成 BF16，每个数最多有 0.4% 的相对误差，一行全是同一个数时误差方向相同，会全部累积到和里。

第五章那个 kernel 的递推用 numpy 按 512 个线程、逐 lane 模拟过：长度 8 到 12832 的随机行，和 FP64 参考值的相对误差在 $$1.1 \times 10^{-6}$$ 以内；前一半是 $$-\infty$$ 的行没有 NaN，整行 $$-\infty$$ 或含 NaN 的行输出整行 NaN。

### 3. 应看到的量级

| 形状（BF16） | 走哪个实现 | 下界 | 估计 |
|---|---|---:|---|
| 8192 × 1024 | 一行一个 warp | 17 µs | 19–24 µs |
| 8192 × 2048 | 一行一个 warp | 34 µs | 38–50 µs |
| 4096 × 128256 | 本篇的 online | 1.58 ms | 1.8–2.0 ms |
| 4096 × 128256 | `torch.softmax`，读三遍 | 2.10 ms | 2.4–2.7 ms |

Table: softmax 的时间（A100，估计，非实测）

最短的那个要连 launch 的几微秒一起看，比例上会显得更差。如果长行两种写法的时间差不多，先看行数是不是太少，整个矩阵都在 L2 里。

## 九、本文小结

这里把《按行归约（上）》和本篇合起来收尾。

### 1. 执行全貌回顾

RMSNorm、softmax、LayerNorm 走的是同一条路。换的只有「一组数」是什么，以及两组怎样合成一组：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：同一副归约骨架上的三种状态：RMSNorm 一个数，softmax 两个数，LayerNorm 三个数
flowchart TB
    X["<b>HBM 上的一行 x</b>"] --> T["<b>每个线程吃进自己的元素</b><br/>• RMSNorm：平方和<br/>• softmax：(m, l)<br/>• LayerNorm：(n, μ, M2)"]
    T --> W["<b>warp 内合并</b><br/>5 步 shuffle，一组有几个数就 shuffle 几次"]
    W --> S["<b>经共享内存合并各个 warp</b><br/>一行一个 warp 时没有这一步（第四章）"]
    S --> B["<b>整行的一组数，广播给每个线程</b>"]
    B --> Q{"行还在寄存器或共享内存里？"}
    Q -->|"在（第四章）"| O["<b>写出 y</b>"]
    Q -->|"不在：再读一遍 x（第五章）"| O
```

| 对象 | 谁写、何时产生 | 存在哪里 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| 短行的 `v[ITEMS]` | 第一次读时由线程自己写，第二遍改成指数 | 寄存器，占用最多的就是它 | 线程的寿命 | 只有本线程 |
| 线程自己的 $$(m, l)$$ 或 $$(n, \mu, M_2)$$ | 第一遍逐个吃进时更新 | 寄存器，2 或 3 个 | 归约结束 | 本线程；同 warp 的 lane 可以 shuffle |
| 各 warp 的状态 `sm[32]`、`sl[32]` | 每个 warp 的 lane 0 在 warp 内合并后写 | 共享内存，256 字节 | block 的寿命 | 同一个 block，等齐之后 |
| 整行的 $$m$$、`inv_l` | 第一个 warp 合并后写回 `sm[0]`、`sl[0]` | 共享内存，再读进寄存器 | 到第二遍写完 | 同一个 block |
| 整行的副本（`cunn_SoftMaxForwardSmem`） | 第一遍边读边写 | 共享内存，最多 48 KB | block 的寿命 | 同一个 block |

Table: softmax 与 LayerNorm 里各中间结果的产生者、存放位置、寿命与可见范围

### 2. 两篇合起来：写一个按行归约的 kernel，依次决定什么

归约要回答的问题只有一个：几百个线程各有一份部分结果，怎样用最小的代价合成整行的结果。先算下界，知道目标；再定一份结果有几个数、怎样合并；然后看一行放在哪里，决定交给谁、读几遍；最后检查顺序和误差。

| 次序 | 要决定的事 | 怎么定 | 在哪里讲 |
|---:|---|---|---|
| 1 | 最快能多快 | 读写的字节数除以带宽。8192 × 4096 的 BF16 读一遍写一遍，A100 上 67 µs | [上一篇第二章](/row-wise-reduction-shared-memory.html#二先算下界一行-rmsnorm) |
| 2 | 每份部分结果是几个数、怎样合并 | RMSNorm 一个，softmax 两个，LayerNorm 三个；用 FP32 | [第三章](#三online-softmax一遍求出最大值与指数和)、[第七章](#七layernorm方差怎样算才准) |
| 3 | 一行交给 warp 还是 block | 看一行放不放得进一个 warp 的寄存器 | [上一篇第七章](/row-wise-reduction-shared-memory.html#七一行交给一个-block还是一个-warp)、[第四章](#四短行一行一个-warp) |
| 4 | 部分结果怎样汇总 | warp 内 shuffle；跨 warp 经共享内存，再 shuffle 一次 | [上一篇第五章](/row-wise-reduction-shared-memory.html#五reduction-的六个版本) |
| 5 | 整行放不下时读几遍 | 能一遍求出的统计量就合成一遍，再读一遍写出 | [第五章](#五长行一行一个-block用-online) |
| 6 | 结果要不要与 batch 无关 | 要的话，线程数和拆法只能由 $$d$$ 决定 | [上一篇第十章](/row-wise-reduction-shared-memory.html#十归约顺序变了和就变) |
| 7 | 怎样测 | 逐元素比较之外，softmax 还要查行和与 $$-\infty$$ | [第八章](#八测试与量级) |

Table: 按行归约的 kernel 要依次做的七个决定

### 3. 要点回顾

**骨架（上一篇）：**

- **共享内存**：同一个 block 的线程先写、用 `__syncthreads()` 等齐、再读。还在运行的线程都要到，越界的线程带 0 参加。按列访问会撞 bank，用 padding 或 swizzle 错开。
- **warp shuffle**：32 个 lane 直接读对方的寄存器，5 步合成一个数，不要栅栏。
- **原子操作**：同一地址要排队，浮点结果不可复现；一行要几个 block 分担时，只用它计数。
- **归约顺序**：线程数随行数变，浮点和的最后几位就可能随 batch 变。

**合并的内容（本篇）：**

- **减最大值**：FP16 在 $$x > 11.09$$、BF16 和 FP32 在 $$x > 88.7$$ 时，$$e^x$$ 溢出。减去最大值结果不变，代价是有了先后，要扫三遍。
- **遍数什么时候要紧**：行放得进寄存器或共享内存，HBM 只读一次，三遍无所谓；放不下，几遍就是读几次。
- **online softmax**：维护 $$(m, l)$$，最大值变了就给 $$l$$ 乘 $$e^{m - m_{\text{new}}}$$。两份状态换算到共同的最大值再相加，所以能并行。
- **−∞ 与空状态**：$$(-\infty) - (-\infty)$$ 是 NaN，吃进元素和合并两处都要处理。
- **短行**：2048 以内一行一个 warp，三遍都在寄存器里，不用 online。上限由寄存器决定，4096 时每个 SM 只剩 12 个 warp。
- **长行**：一行一个 block 用 online，读 3 次变 2 次。只有同时在算的行超出 L2 时才真的省 HBM 流量。
- **PyTorch**：BF16 在 2048、9216、24512 个元素处换实现，最长的一档读三遍，没有 online 版本。
- **LayerNorm**：$$E[x^2] - E[x]^2$$ 在均值大时完全不可用，用 Welford 的 $$(n, \mu, M_2)$$。
- **测试**：softmax 要查行和，要覆盖均匀的行、很短的行和 $$-\infty$$。

### 4. 速查表

| | 一组数 | 从什么开始 | 吃进一个 $$x$$ | 合并 a、b |
|---|---|---|---|---|
| RMSNorm | $$s$$ | 0 | $$s + x^2$$ | $$s_a + s_b$$ |
| softmax | $$(m, l)$$ | $$(-\infty, 0)$$ | $$m' = \max(m, x)$$<br/>$$l' = l e^{m - m'} + e^{x - m'}$$ | $$m = \max(m_a, m_b)$$<br/>$$l = l_a e^{m_a - m} + l_b e^{m_b - m}$$ |
| LayerNorm | $$(n, \mu, M_2)$$ | $$(0, 0, 0)$$ | $$\delta = x - \mu$$，$$\mu' = \mu + \delta / n'$$<br/>$$M_2' = M_2 + \delta (x - \mu')$$ | $$\delta = \mu_b - \mu_a$$，$$\mu = \mu_a + \delta n_b / n$$<br/>$$M_2 = M_{2,a} + M_{2,b} + \delta^2 n_a n_b / n$$ |

Table: 三种按行归约的状态与合并公式

| BF16 行长 $$d$$ | `torch.softmax` 的实现 | 从输入读几次 |
|---|---|---:|
| ≤ 2048 | 一行一个 warp，寄存器 | 1 |
| 2049 – 9216 | 一行一个 block，寄存器 | 1 |
| 9217 – 24511，对齐且是 8 的倍数 | 一行一个 block，共享内存 | 1 |
| 更长，或不满足对齐 | 一行一个 block，重读 | 3 |

Table: PyTorch v2.14.0 的 softmax 按行长分派

两篇讲完，按行归约就齐了。不过这里的线程协作还只是「把一行合成几个数」。[《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html)的协作更密：每个输出元素要用一整行和一整列，共享内存里放的不再是几个部分和，而是一块被上百个线程反复读的矩阵，bank conflict 和错开 bank 的办法都会用上。

## 十、自测

1. 为什么 softmax 要先减最大值？FP16 与 BF16 各在 $$x$$ 超过多少时 $$e^x$$ 溢出？

   <details markdown="1"><summary>答案</summary>

   指数涨得太快。FP16 最大 65504，$$x > 11.09$$ 溢出；BF16 和 FP32 最大约 $$3.4 \times 10^{38}$$，$$x > 88.7$$ 溢出。减去最大值后所有指数都不大于 0，最大的一项正好是 1，分母不会是 0；分子分母同除以 $$e^m$$，结果不变。

   </details>

2. 状态是 $$(m, l) = (3, 1.5)$$，又来一个 $$x = 5$$，新状态是多少？如果来的是 $$x = 1$$ 呢？（$$e^{-2} \approx 0.1353$$）

   <details markdown="1"><summary>答案</summary>

   $$x = 5$$：最大值变成 5，$$l = 1.5 \times e^{3-5} + e^0 = 1.5 \times 0.1353 + 1 \approx 1.203$$，状态是 (5, 1.203)。$$x = 1$$：最大值不变，$$l = 1.5 + e^{1-3} \approx 1.635$$，状态是 (3, 1.635)。

   </details>

3. $$d = 1024$$ 的 softmax，用 online 写法会比先求最大值再求和更快吗？

   <details markdown="1"><summary>答案</summary>

   不会。整行在一个 warp 的寄存器里，两种写法从 HBM 都只读一次。online 每合并一次要多算两个指数，指令反而更多。online 只在行放不进寄存器和共享内存时有用。

   </details>

4. 只有 32 行 logits，每行 128256 个 BF16。把 `torch.softmax` 换成 online 版，HBM 流量会减少吗？

   <details markdown="1"><summary>答案</summary>

   几乎不会。32 行一共约 8.2 MB，A100 的 L2 有 40 MB，第一遍读过之后都在 L2 里，后面几遍不碰 HBM。省的是 L2 的流量和一轮循环。同时在算的行超过约 160 行，才放不进 L2。

   </details>

5. 两个线程的 Welford 状态是 $$(1, 4, 0)$$ 和 $$(1, 8, 0)$$，合并后是多少？方差是多少？

   <details markdown="1"><summary>答案</summary>

   $$n = 2$$，$$\delta = 4$$，$$\mu = 4 + 4 \times 1/2 = 6$$，$$M_2 = 0 + 0 + 16 \times (1 \times 1)/2 = 8$$。方差 $$8 / 2 = 4$$，核对：4 和 8 离均值 6 各差 2，平方的平均是 4。

   </details>

6. 一个 softmax kernel 把每个输出都算大了 5%，`assert_close` 却通过了。输入可能是什么样的？怎样改测试才能查出来？

   <details markdown="1"><summary>答案</summary>

   一行里的数差不多大、行又长，每个输出约 $$1/d$$，小到固定容差 $$10^{-5}$$ 占主导。输出小于约 $$2.9 \times 10^{-4}$$ 时，5% 的误差都在容差之内。加一条检查：每行的和约等于 1。

   </details>

[^q0]: 先减最大值再求指数和，按公式写要读三遍：求 $$m$$、求 $$l$$、写 $$y$$。行放得进寄存器或共享内存时，三遍里只有第一遍碰 HBM；128256 个 BF16 是 250.5 KiB，都放不下，就真的要读三次，PyTorch v2.14.0 就是这样（[第六章](#六读-pytorch-softmaxcu)）。online softmax 维护 $$(m, l)$$，最大值变了就给 $$l$$ 乘一个系数，一遍同时得到两个数，减到两次（[第三章](#三online-softmax一遍求出最大值与指数和)、[第五章](#五长行一行一个-block用-online)）。剩下的一次用来写 $$y$$，省不掉，除非输出也能边算边修正，那就是 FlashAttention 的做法。
[^q1]: 模拟的结果是 3.5，真实值约 0.99。$$E[x^2]$$ 和 $$E[x]^2$$ 都约一百万，FP32 在这附近相邻两个数差 0.0625，累加 4096 次又丢掉几位，相减之后剩下的基本是舍入误差；均值到 3000 时结果是 −22，开方就成了 NaN。Welford 每一步都减去当前的均值，只对小的数做乘法，结果是 0.9880（[第七章](#七layernorm方差怎样算才准)）。
