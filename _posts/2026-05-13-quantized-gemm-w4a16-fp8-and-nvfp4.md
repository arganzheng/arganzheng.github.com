---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（12）：量化 GEMM——W4A16、FP8 与 NVFP4"
subtitle: "Quantized GEMM: W4A16, FP8 and NVFP4"
tags: [CUDA, Quantization, GPU, vLLM, AI, AI-Infra]
catalog: true
updated: 2027-01-02
date: 2026-05-13
---

> **更新 @2026-12-31**：本文引用的是 vLLM v0.35.0、PyTorch v2.14.0、CUTLASS v4.7.1。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

把权重从 BF16 换成 INT4，要读的字节少了四分之三。[《Attention Kernel》](/attention-kernels-flashattention-and-pagedattention.html#六prefill-与-decode同一个公式两种瓶颈)说过，decode 的瓶颈就是读显存，所以它应该快不少。实际也是这样，但换到 prefill，同一个 kernel 就不快了。

这一篇解释为什么，再看另外两种格式怎样让 prefill 也快起来。

> **一个 INT4 weight-only 的 GEMM，decode 时比 BF16 快 3 倍，prefill 时反而慢。为什么？[^q0]**

> **FP8 把激活也量化了。scale 应该在 kernel 的哪个位置乘？[^q1]**

> **同样是 4 位，NVFP4 和 INT4 在 kernel 里差在哪？[^q2]**

## 一、总览

### 1. 本篇的主线

第二章先认识几种低精度格式。然后分两步走。

第一步只量化权重，叫 **W4A16**：权重（weight）4 位，激活（activation）还是 16 位。Tensor Core 不认识 INT4，所以权重要先在寄存器里变回 BF16。第三章讲怎样变，第四章算它在什么时候划算，第五章看 Marlin 怎样跑到理论值附近。

第二步把激活也量化。FP8 和 FP4 都有对应的 Tensor Core 指令，计算量也跟着省。麻烦转到了 scale 上：第六章讲 FP8，第七章讲 NVFP4。

最后动手写一个 INT4 kernel，再说清楚量化 kernel 该和谁比对。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先只量化权重省字节，再把激活也量化省计算，最后写成代码
flowchart TB
    C2["<b>低精度格式（第二章）</b><br/>• 几位、范围多大、精度多细<br/>• 输入可以低精度，累加要用 FP32<br/>• CUDA 里的类型与转换指令"]
    subgraph G1["W4A16：只量化权重，省字节（第三到五章）"]
        direction TB
        C3["<b>在寄存器里解包（第三章）</b><br/>• 8 个 INT4 装进一个 uint32<br/>• 不做类型转换就变成浮点<br/>• 主循环比 BF16 多了哪几步"]
        C4["<b>为什么 decode 快、prefill 不快（第四章）</b><br/>• 每读一字节算几次，随 M 变<br/>• decode：15.0 GB 降到 4.65 GB<br/>• prefill：计算量没变，还多了指令"]
        C5["<b>Marlin：M 变大也快（第五章）</b><br/>• 权重预先重排<br/>• 斜着切给各个 block<br/>• Hopper 上的后继：Machete"]
        C3 -->|"字节少了，指令多了"| C4
        C4 -->|"怎样跑到理论值附近"| C5
    end
    subgraph G2["激活也量化：计算量也省（第六、七章）"]
        direction TB
        C6["<b>FP8：W8A8（第六章）</b><br/>• scale 不随 k 变：最后乘一次<br/>• 128×128 一块：每 128 个 k 乘一次<br/>• 激活的 scale 每次前向现算"]
        C7["<b>FP4：NVFP4（第七章）</b><br/>• 每 16 个数一个 scale<br/>• scale 交给 Tensor Core 去乘<br/>• 只有 Blackwell 有"]
        C6 -->|"格更粗，scale 要更密"| C7
    end
    C8["<b>实践：INT4 GEMV 与验证（第八章）</b><br/>• 一个能编译的教学版 kernel<br/>• 参考值要用反量化后的权重算<br/>• 离 Marlin 还差什么"]
    C2 -->|"先只量化权重"| C3
    C5 -->|"prefill 也想快"| C6
    C7 -->|"把第三章写成 kernel"| C8
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    classDef c fill:#e8f5e9,stroke:#2e7d32
    class C2 a
    class C3,C4,C5,C6,C7 b
    class C8 c
```

**说明**：

- **低精度格式**：位数少了，范围和精细程度就要取舍，差的部分靠 scale 补（[第二章](#二低精度格式)）。
- **在寄存器里解包**：把 4 位整数直接塞进浮点数的尾数，一条指令处理两个数（[第三章](#三在寄存器里解包-int4)）。
- **为什么 decode 快、prefill 不快**：用 Roofline 算，瓶颈换了一边（[第四章](#四为什么-decode-快prefill-不快)）。
- **Marlin**：重排权重、切分任务、流水，让 M 到几十时仍然接近理论值（[第五章](#五marlin让-m-变大也快)）。
- **FP8**：scale 的粒度决定它在哪里乘（[第六章](#六fp8激活也量化)）。
- **NVFP4**：scale 密到每 16 个数一个，交给硬件乘（[第七章](#七nvfp4scale-交给硬件乘)）。
- **实践**：不用 Tensor Core 的 INT4 GEMV，和它的验证方法（[第八章](#八实践int4-gemv-与验证)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 低精度格式 | 位布局与范围<br/>scale<br/>累加精度<br/>CUDA 类型与指令 |
| 三 | 在寄存器里解包 INT4 | magic number<br/>BF16 版<br/>主循环对照 |
| 四 | 为什么 decode 快、prefill 不快 | 强度随 M 变<br/>decode 的字节账<br/>prefill 的指令账<br/>交叉点 |
| 五 | Marlin | 权重重排<br/>stripe 切分与归约<br/>流水与小 M<br/>Machete |
| 六 | FP8 | scale 的粒度与位置<br/>128×128 分块<br/>动态量化<br/>Ampere 上怎么办 |
| 七 | NVFP4 | 格式<br/>量化 kernel<br/>硬件乘 scale |
| 八 | 实践 | INT4 GEMV<br/>和谁比对<br/>离 Marlin 差什么 |
| 九 | 本文小结 | 执行全貌、要点与速查表 |
| 十 | 自测 | 6 道题 |

Table: 本文的章节安排

### 2. 数字与版本

硬件按 A100：显存 2.0 TB/s，BF16 峰值 312 TFLOPS，拐点 156 FLOP/byte，108 个 SM。H100 是 3.35 TB/s、BF16 989 TFLOPS、FP8 1979 TFLOPS。

版本是 vLLM v0.35.0、CUTLASS v4.7.1、PyTorch v2.14.0、CUDA Toolkit 13.2。

本文没有 GPU 实测数据，时间都是推算，论文里的数字会注明。指令条数来自真实的编译产物，用 [Compiler Explorer](https://godbolt.org/) 上的 NVCC 13.2 编译。

## 二、低精度格式

### 1. 几位，范围多大，精度多细

一个格式，写 kernel 的人只关心三件事：一共几位，几位给指数，几位给尾数。指数决定能表示多大和多小的数，尾数决定两个相邻的数隔多远。

| 格式 | 位 | 符号 / 指数 / 尾数 | 最大值 | 最小规范值 | 相邻两数的相对间隔 |
|---|---:|---|---:|---:|---:|
| FP32 | 32 | 1 / 8 / 23 | 3.4e38 | 1.2e-38 | 1.2e-7 |
| FP16 | 16 | 1 / 5 / 10 | 65504 | 6.1e-5 | 9.8e-4 |
| BF16 | 16 | 1 / 8 / 7 | 3.4e38 | 1.2e-38 | 7.8e-3 |
| FP8 E4M3 | 8 | 1 / 4 / 3 | 448 | 1.6e-2 | 0.125 |
| FP8 E5M2 | 8 | 1 / 5 / 2 | 57344 | 6.1e-5 | 0.25 |
| FP4 E2M1 | 4 | 1 / 2 / 1 | 6 | 1 | 0.5 |
| INT8 | 8 | 有符号整数 | 127 | 无 | 间隔固定是 1 |
| INT4 | 4 | 有符号整数 | 7 | 无 | 间隔固定是 1 |

Table: 常见数值格式的位分配、范围与精细程度

![FP32 / BF16 / FP16 / E4M3 / E5M2 的位布局，S = 符号，E = 指数，M = 尾数](/img/in-post/quantized-gemm-bit-layouts.svg)

**说明**：

- **BF16** 就是 FP32 的高 16 位。范围和 FP32 一样，不会像 FP16 那样超过 65504 就溢出，代价是尾数只剩 7 位。大模型的激活里常有几百上千的大数，所以默认用它。
- **E4M3** 名字的意思是 4 位指数、3 位尾数。它没有无穷大：最高的那段指数也拿来表示普通的数，最大值因此从 240 提到 448。权重和前向的激活用它。PyTorch 里叫 `torch.float8_e4m3fn`。
- **E5M2** 范围大但更粗，主要用在训练的梯度上，本篇不再出现。
- **E2M1** 只有 8 个非负的值：0、0.5、1、1.5、2、3、4、6。第七章用它。

### 2. scale 补上范围

INT4 只能表示 −8 到 7，权重却是 0.03、−0.12 这样的小数。办法是另存一个浮点数 $$s$$，叫 **scale**：

$$
x \approx s \cdot (q - z)
$$

$$q$$ 是存下来的整数。$$z$$ 是**零点**，表示哪个整数代表 0。本篇的 INT4 存成 0 到 15，零点固定是 8。这种零点固定的做法叫**对称量化**；零点按数据算的叫非对称量化，每组要多存一个零点。

一个 scale 管多少个数，叫**粒度**。管得越多，存得越省，但其中一个数特别大时，$$s$$ 就被它撑大，其余的小数全挤在 0 附近。INT4 只有 16 格，经不起这样挤，所以通常每 128 个权重一个 scale，写作 g128。每个权重多花 $$16 \div 128 = 0.125$$ 位，合计约 **4.13 位**，是 BF16 的 26%。

### 3. INT8 和 FP8 不一样的地方

两者都是 8 位，都要 scale，但对付大数的能力差很多。取一行激活，最大值是 300，整行共用一个 scale：

| 原来的值 | 300 | 3.35 | 1.0 | 0.3 | 0.1 | 0.01 | 0.001 |
|---|---:|---:|---:|---:|---:|---:|---:|
| INT8 还原后 | 300 | 2.36 | **0** | **0** | **0** | **0** | **0** |
| FP8 E4M3 还原后 | 300 | 3.35 | 1.00 | 0.293 | 0.105 | 0.0105 | 0.0013 |

Table: 同一行数，被一个 300 撑大 scale 之后的结果（按定义算出）

- **INT8 的格子等宽**。$$s = 300 \div 127 = 2.36$$，小于 1.18 的数全部变成 0。
- **FP8 的格子越靠近 0 越密**。$$s = 300 \div 448 = 0.67$$，0.1 仍然有 5% 的精度。到 0.001 附近才明显变粗，误差三成。

所以 FP8 可以容忍更粗的 scale，INT8 不行。

### 4. 输入可以低精度，累加要用 FP32

上面说的都是**输入**。一个输出要累加几千个乘积，累加器用什么精度是另一回事：

- **BF16、FP16 输入**：累加器用 FP32，这是默认，也是 cuBLAS 的做法。
- **INT8 输入**：累加器是 INT32。$$127 \times 127 \times 4096 \approx 6.6 \times 10^7$$，离 $$2^{31}$$ 很远，一点误差都没有。
- **FP8 输入**：累加器在寄存器里也是 FP32，但 Hopper 的 Tensor Core 内部没有保留那么多位，[DeepSeek-V3 的技术报告](https://arxiv.org/abs/2412.19437)说大约 14 位。

最后一条会出问题。一个浮点数只有 14 位有效数字时，和越大，能加进去的最小的数也越大。把 1.0547 这个乘积逐个累加 4096 次：

| 怎样累加 | 结果 | 误差 |
|---|---:|---:|
| 精确值 | 4320 | |
| 一直用 14 位累加 | 4155.5 | −3.8% |
| 每 128 次把结果加进 FP32，再清零重来 | 4321 | 0.02% |

Table: 14 位有效数字累加 4096 个 1.0547（逐个相加的模拟，硬件内部的加法顺序不同，误差会更小）

第三行的做法叫 **promote**。第六章讲按块量化时会看到，它可以顺手做掉。

### 5. CUDA 里的类型与转换指令

- `cuda_bf16.h`：`__nv_bfloat16`，和两个拼一起的 `__nv_bfloat162`。
- `cuda_fp16.h`：`__half` 与 `__half2`。
- `cuda_fp8.h`：`__nv_fp8_e4m3` 等，底层就是一个字节。
- **INT4 没有类型**，只能自己从 `uint32_t` 里按位取。

```cpp title="BF16 与 FP8 的转换函数"
float f = __bfloat162float(b);                 // BF16 -> FP32：补 16 个 0
__nv_bfloat162 b2 = __float22bfloat162_rn(f2); // 两个 FP32 -> 两个 BF16，一条指令
// FP8 一次转两个
// !ref cv-sat
__nv_fp8x2_storage_t p = __nv_cvt_float2_to_fp8x2(f2, __NV_SATFINITE, __NV_E4M3);
__half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(p, __NV_E4M3);
```

[`__NV_SATFINITE`](#cv-sat) 的意思是超过 448 就取 448，不要变成 NaN。量化 kernel 都用它。

FP8 的转换在 H100（`sm_89` 起）上是一条指令。A100 没有，同一个函数会展开成一串整数位运算。

## 三、在寄存器里解包 INT4

### 1. 为什么在寄存器里解

Tensor Core 只收 BF16、FP16 这些格式，不收 INT4。所以权重总要在某个地方变回 16 位。

在哪里变很要紧。权重从显存来，经过共享内存，最后到寄存器。**越晚解开，前面的路上搬的字节越少。** 所以解包放在最后一站，紧挨着 `mma`：

| BF16 GEMM 的主循环 | W4A16 的主循环 |
|---|---|
| 从显存搬一块 A 到共享内存 | 相同 |
| 从显存搬一块 B，每个数 2 字节 | 搬一块 B，每个数**半字节** |
| `ldmatrix` 把 A、B 装进寄存器 | A 用 `ldmatrix`；B 当作普通的 `uint32` 读进来 |
| | **解包**：4 位整数变成 BF16 |
| | **乘 scale**：每 128 个 k 换一个 |
| `mma` | `mma`，和左边是同一条指令 |

Table: W4A16 比 BF16 GEMM 多出来的两步（BF16 版见[《Tensor Core GEMM（上）》](/tensor-core-gemm-from-mma-to-bf16-gemm.html#六实践bf16-gemm)）

多出来的两步每次循环都要做，指令越少越好。老实写，取一个数要移位、取低 4 位、整数转浮点、减零点，四条指令。Marlin 平均一个数只要一条多。

### 2. 把整数塞进尾数

办法是**不做类型转换，直接拼出一个浮点数**。

FP16 的 1024 编码是 `0x6400`，尾数 10 位全是 0。1024 是 $$2^{10}$$，尾数最低一位正好代表 1。于是把一个 0 到 15 的整数 $$q$$ 填进最低 4 位，得到的浮点数恰好是 $$1024 + q$$。

再减掉 1024 就是 $$q$$。零点 8 也可以一起减：减 1032，得到 $$q - 8$$。

拼的动作只是「取出 4 位，再填进去」，也就是 `(q & 掩码) | 0x6400`，GPU 有一条指令 `lop3` 能一次做完。一个寄存器放两个 FP16，所以一条指令处理两个数：

![一个 uint32 里 8 个 INT4 的位排布，以及怎样取出其中 4 个](/img/in-post/quantized-gemm-int4-unpack.svg)

这是 vLLM 里的实现，解开一个 `uint32` 里的 4 个数：

```cpp title="csrc/quantization/marlin/dequant.h：把 4 个 INT4 变成 4 个 FP16（v0.35.0）"
template <>
__device__ inline void dequant<half2, vllm::kU4B8.id(), false>(int q,
                                                               half2* frag_b) {
  const int LO = 0x000f000f;
  const int HI = 0x00f000f0;
  const int EX = 0x64006400;
  // Guarantee that the `(a & b) | c` operations are LOP3s.
  // clang-format off
  // !ref dq-lo
  int lo = lop3<(0xf0 & 0xcc) | 0xaa>(q, LO, EX);
  // !ref dq-hi
  int hi = lop3<(0xf0 & 0xcc) | 0xaa>(q, HI, EX);
  // clang-format on
  // We want signed int4 outputs, hence we fuse the `-8` symmetric zero point
  // directly into `SUB` and `ADD`.
  const int SUB = 0x64086408;
  const int MUL = 0x2c002c00;
  const int ADD = 0xd480d480;
  // !ref dq-sub +1
  frag_b[0] = __hsub2(*reinterpret_cast<half2*>(&lo),
                      *reinterpret_cast<const half2*>(&SUB));
  // !ref dq-fma +2
  frag_b[1] = __hfma2(*reinterpret_cast<half2*>(&hi),
                      *reinterpret_cast<const half2*>(&MUL),
                      *reinterpret_cast<const half2*>(&ADD));
}
```

用 $$q = 5$$ 走一遍，结果都应该是 $$5 - 8 = -3$$：

- [`lo`](#dq-lo) 取每个 16 位里最低的 4 位。拼出 `0x6405`，也就是 1029。[减 1032](#dq-sub)，得 −3。
- [`hi`](#dq-hi) 取第 4 到 7 位。它填在尾数里高了 4 位，所以拼出来的是 $$1024 + 16q = 1104$$。[乘 1/16 再减 72](#dq-fma)，得 −3。省掉了一次移位。

另外 4 个数，调用的人把 $$q$$ 右移 8 位再调一次。下面是 8 个数的全过程：

{% include anim.html name="quantized-gemm-int4-dequant-steps" title="一个 uint32 的 8 个 INT4 经 lop3、hsub2、hfma2 解成 4 个 half2 的逐步演示" %}

解出来的顺序是 (e0, e4)、(e1, e5)、(e2, e6)、(e3, e7)，同一个寄存器里的两个数在原来的字里隔着 16 位。`mma` 要的是矩阵里特定位置的两个数，所以权重存的时候就得按这个顺序交错放好。这是第五章「重排」的原因之一。

### 3. BF16 版：尾数不够长

BF16 的尾数只有 7 位，同样的办法要改两处：

- 尾数最低位代表 1 的数是 $$2^7 = 128$$，编码 `0x4300`。减数是 $$128 + 8 = 136$$，编码 `0x4308`。
- **「高 4 位」那条捷径走不通**。$$16q$$ 最大是 240，超过了 128 到 256 这一段能装下的 127。所以老老实实先移位：

```cpp title="csrc/quantization/marlin/dequant.h：BF16 版（v0.35.0，两个函数合并展示）"
  static constexpr uint32_t MASK = 0x000f000f;
  static constexpr uint32_t EX = 0x43004300;
...
  int lo = lop3<(0xf0 & 0xcc) | 0xaa>(q, MASK, EX);
  // !ref dqb-shift
  q >>= 4;
  int hi = lop3<(0xf0 & 0xcc) | 0xaa>(q, MASK, EX);
...
  static constexpr uint32_t SUB = 0x43084308;

  frag_b[0] = __hsub2(frag_b[0], *reinterpret_cast<const nv_bfloat162*>(&SUB));
  frag_b[1] = __hsub2(frag_b[1], *reinterpret_cast<const nv_bfloat162*>(&SUB));
```

把两个版本编译出来，数一个 `uint32`（8 个权重）要几条指令：

| | 拼数（`lop3`） | 移位 | 减零点 | 乘 scale | 合计 | 平均每个权重 |
|---|---:|---:|---:|---:|---:|---:|
| FP16 版 | 4 | 1 | 4 | 4 | **13** | 1.6 |
| BF16 版 | 4 | 3 | 4 | 4 | **15** | 1.9 |

Table: 解开 8 个 INT4 并乘 scale 的指令数（sm_80，NVCC 13.2 的编译产物）

[多出来的移位](#dqb-shift)就是两者的差别。这 15 条指令换来的是：从显存到共享内存、再到寄存器，一路上每 8 个权重只搬 4 字节，而不是 16 字节。

## 四、为什么 decode 快，prefill 不快

### 1. 每读一字节算几次，随 M 变

[《GPU 为什么这样设计》](/gpu-architecture-and-roofline.html#六roofline-与硬件代际)的 Roofline 说，一个 kernel 的时间不会少于「计算量除以峰值」和「字节数除以带宽」中较大的那个。

一次 $$[M, K] \times [K, N]$$ 的 GEMM，$$M$$ 是这一次有几个 token：

- **计算量** $$2MKN$$，和 $$M$$ 成正比。
- **要读的字节**，主要是权重 $$KN \times b$$，$$b$$ 是每个权重几字节。它和 $$M$$ **没有关系**，几个 token 都只读一遍。

两者相除，每读一字节大约算 $$2M \div b$$ 次：

- BF16，$$b = 2$$：约 $$M$$ 次。
- INT4，$$b \approx 0.5$$：约 $$4M$$ 次。

A100 的拐点是 156。小于它卡在带宽，大于它卡在算力。

### 2. decode：15.0 GB 降到 4.65 GB

decode 每条序列每步只有一个 token，$$M$$ 就是 batch，1 到几十。两种格式都远低于拐点，时间只看要读多少字节。

拿 Llama-3-8B 算每生成一步要读的权重：

| | 参数 | BF16 | INT4 g128，输出层不量化 |
|---|---:|---:|---:|
| 32 层的线性层 | 6.98 B | 13.96 GB | 3.60 GB |
| 输出层 `lm_head` | 0.525 B | 1.05 GB | 1.05 GB |
| 合计 | | **15.0 GB** | **4.65 GB** |
| A100 读一遍 | | 7.5 毫秒 | 2.3 毫秒 |
| H100 读一遍 | | 4.5 毫秒 | 1.4 毫秒 |

Table: Llama-3-8B 每个 decode 步读的权重（embedding 只查几行，不算；四舍五入到两位小数）

$$15.0 \div 4.65 = 3.2$$。**这就是「快 3 倍」。**

权重本身缩小了 3.9 倍，但输出层通常保持 BF16，把倍数拉低了。实际还会再低一点，因为 KV cache 要读的字节没有变。[Marlin 的论文](https://arxiv.org/abs/2408.11743)在 vLLM 里跑整个模型，最多快 2.8 倍。

### 3. prefill：计算量没变，还多了指令

prefill 时 $$M$$ 是 prompt 的长度，几百到几千。两种格式都远高于拐点，时间只看计算量。

**INT4 一次计算都没有省。** 解包之后做的是同样的 BF16 `mma`，条数一样。一次 4096³ 的 GEMM，光算就要 0.44 毫秒；少读的那 24 MiB 权重只值 12 微秒。

省不下来，还要多付解包的指令。它和 `mma` 都由同一个 warp 调度器发出，每个周期只能发一条：

- 一个 warp 一次解开 256 个权重，是两个 `mma` 的 B，BF16 版要 15 条指令。
- 一条 `mma` 占 Tensor Core 8 个周期。Marlin 的一个 block 最多 64 行，这批权重给 4 组行用，共 8 条 `mma`，64 个周期。
- $$15 \div 64 = 23\%$$。**每 4 个周期，就有将近 1 个用来发解包的指令。**

理论上还有四分之三的周期能用来发 `mma`、`ldmatrix` 和搬数据的指令，不一定会拖慢。实际慢多少取决于调度排得有多满，要实测。能确定的是：prefill 时 INT4 **没有任何理由更快**，却有几处会更慢。除了解包，还有一处是 Marlin 的块只有 64 行高，权重要按 64 行一段反复读；cuBLAS 的块更大。

### 4. 交叉点在哪

把两种格式的下界画在一起：

![W4A16 与 BF16 GEMM 的时间下界随 M 的变化（不含解包开销）](/img/in-post/quantized-gemm-w4a16-roofline.svg)

| $$M$$ | BF16 | W4A16 | 倍数 | 谁卡住 |
|---:|---:|---:|---:|---|
| 1 | 16.8 | 4.3 | 3.9 | 都是带宽 |
| 32 | 17.0 | 4.6 | 3.7 | 都是带宽 |
| 64 | 17.3 | 6.9 | 2.5 | BF16 带宽，INT4 算力 |
| 100 | 17.6 | 10.8 | 1.6 | 同上 |
| 128 | 17.8 | 13.8 | 1.3 | 同上 |
| 156 | 18.1 | 16.8 | 1.1 | 同上 |
| 4096 | 440 | 440 | 1.0 | 都是算力 |

Table: K = N = 4096 时的时间下界，单位微秒（A100，含激活的字节，不含解包）

INT4 在 $$M \approx 44$$ 就碰到算力上限，BF16 要到 $$M \approx 170$$。中间这一段，INT4 的时间跟着 $$M$$ 涨，BF16 的不动，倍数就一路掉到 1。

H100 的拐点是 295，两个转折点都往右移，约 90 和 345。拐点越靠右的卡，INT4 划算的范围越宽。

> [!NOTE] 这个模型和论文的实测对得上
> Marlin 的论文在 A10 上测：batch 到 16、32 时约 3.9 倍，128 时掉到约 1.5 倍。
>
> [A10](https://www.nvidia.com/en-in/data-center/products/a10-gpu/) 是 600 GB/s、BF16 125 TFLOPS，拐点 208。代进同样的公式，$$M = 32$$ 是 3.7 倍，$$M = 128$$ 是 1.7 倍。

所以 INT4 weight-only 是**拿指令换字节**，只在卡带宽的时候划算。有的实现干脆按 $$M$$ 换做法：vLLM 在 AMD RDNA 显卡上的 `rdna_hybrid_w4a16`，$$M$$ 很小用一个专门的 kernel，大一些用另一个；到了 256 行，还可以选择改用提前反量化好的一份 16 位权重。

## 五、Marlin：让 M 变大也快

$$M = 1$$ 时接近理论值不难，第八章的教学版只要几十行。难的是 $$M$$ 到 16、32：计算量涨了十几倍，必须用 Tensor Core，还不能让带宽闲下来。

**Marlin**（Mixed Auto-Regressive Linear kernel）是为这一段写的。它在 vLLM 里管着 NVIDIA 卡上大多数的 W4A16，从 Turing 到 Blackwell 都能用。下面看它的三个主要手段。

### 1. 权重预先重排

普通的 BF16 GEMM 用 `ldmatrix` 装 B：硬件把共享内存里规整的一小块矩阵，打散成 `mma` 要的样子。它只认识 16 位的数，INT4 用不了。

Marlin 的办法是**加载模型时就把权重按 `mma` 要的样子排好**。运行时每个线程普通地读一个 `uint32`，里面正好是它自己要的 8 个权重：

![Marlin 的一个 tile：两个线程各拿哪 8 个权重](/img/in-post/quantized-gemm-marlin-tile.svg)

对照[《Tensor Core GEMM（上）》](/tensor-core-gemm-from-mma-to-bf16-gemm.html#三fragment每个线程拿哪几个数)里 B 的分布来看：

- 一个 tile 是 16 个 $$k$$、64 个 $$n$$，4 个 warp 各管 16 列。
- 一条 `m16n8k16` 的 B 是 16×8，每个线程拿同一列的 4 个数，行号是 $$r$$、$$r+1$$、$$r+8$$、$$r+9$$。
- 一个线程要给两条 `mma` 准备 B，一条是第 $$c$$ 列，一条是第 $$c + 8$$ 列，合起来 8 个数。

重排由一个小 kernel 完成，加载时跑一次：

```cpp title="csrc/quantization/marlin/gptq_marlin_repack.cu：一个线程取 8 个数拼成一个 int32（v0.35.0，节选）"
auto warp_id = threadIdx.x / 32;
auto th_id = threadIdx.x % 32;
...
int tc_col = th_id / 4;
int tc_row = (th_id % 4) * 2;

constexpr int tc_offsets[4] = {0, 1, 8, 9};

// !ref rp-col
int cur_n = warp_id * 16 + tc_col;
...
for (int i = 0; i < 4; i++) {
  // !ref rp-row
  int cur_elem = tc_row + tc_offsets[i];
  int cur_int = cur_elem / pack_factor;
  int cur_pos = cur_elem % pack_factor;

  vals[i] = (b1_vals[cur_int] >> (cur_pos * num_bits)) & mask;
  vals[4 + i] = (b2_vals[cur_int] >> (cur_pos * num_bits)) & mask;
}
...
if constexpr (num_bits == 4) {
  // !ref rp-idx
  int pack_idx[8] = {0, 2, 4, 6, 1, 3, 5, 7};

  uint32_t res = 0;
  for (int i = 0; i < 8; i++) {
    res |= vals[pack_idx[i]] << (i * 4);
  }

  // !ref rp-out
  out_ptr[out_offset + th_id * 4 + warp_id] = res;
```

- [列号](#rp-col)：warp 号定在哪 16 列，`tc_col` 定其中哪一列。`b1_vals` 读这一列，`b2_vals` 读再往后 8 列。
- [行号](#rp-row)就是上面说的 $$r$$、$$r+1$$、$$r+8$$、$$r+9$$。
- [`pack_idx`](#rp-idx) 是第三章说的交错：第 $$r$$ 行和第 $$r+1$$ 行要解进同一个寄存器，所以放在相隔 16 位的两格。
- [写出的位置](#rp-out)让 4 个 warp 的同号线程挨在一起。一个线程一次读 16 字节，就是 4 个 tile 里自己的那份。

用图里 warp 2 的 5 号线程对一遍：

- 列：$$5 \div 4$$ 取整是 1，所以是第 $$2 \times 16 + 1 = 33$$ 列，和再往后 8 列的第 41 列。
- 行：$$(5 \bmod 4) \times 2 = 2$$，所以是第 2、3、10、11 行。
- 写到第 $$5 \times 4 + 2 = 22$$ 个 `uint32`。

重排不改变字节数，只改顺序。scale 也要跟着换一次顺序：每 64 列的 scale 按一张固定的表重排，线程读 scale 的顺序才和读权重的顺序一致。GPTQ、AWQ 这些名字说的是**怎样把权重量化得更准**，存出来的格式各有各的顺序，但数学上都是「每组一个 scale 的 INT4」，重排之后走同一个 kernel。

### 2. 斜着切给各个 block

权重是 $$K \times N$$ 的一大张，怎样分给 100 多个 SM？

$$N = 4096$$，Marlin 一个 block 一次管 128 列，分成 32 个竖条，叫 slice。小 $$M$$ 时，如果一个 block 管一整条，只有 32 个 block，108 个 SM 空着 76 个。

另一头，切成 128×128 的小块，每块一个 block，有 1024 个，SM 是满了。但一条竖条被切成 32 段，同一个输出要 32 个 block 的部分和加起来，全都要经过显存。

Marlin 取中间：**block 数正好等于 SM 数，把所有小块按列排成一长串，平均分**。1024 块分给 108 个 block，每个 10 块。源码注释里有个小例子，3×3 块分给 5 个 block：

![3×3 tile、5 个 block 的 stripe 分配](/img/in-post/quantized-gemm-marlin-stripe.svg)

- 一个 block 拿到的一段叫 **stripe**。它可以横跨两个 slice，比如 block 1 先算 slice 0 的最后一块，再算 slice 1 的第一块。
- 每个 slice 只被少数几个 block 分摊，归约的次数就少。图里是每条 2 个。

**谁来加部分和？** 一条 slice 上的 block 排队，用一个放在显存里的计数器 `locks` 当接力棒：

1. 排第一的 block 算完，把结果写进输出，计数器加 1；
2. 下一个 block 一直在看计数器，轮到自己就读出结果，加上自己的，再写回去；
3. 最后一个写完，把计数器清零，留给下一次。

输出很小，$$M \times N$$ 个数，一直待在 L2 里，这样排队的代价不大。加的时候有两种精度：直接在 BF16 的输出上加，或者先放进一个 FP32 的临时缓冲，最后再转。

### 3. 流水，以及很小的 M

**边搬边算。** 主循环的结构和[《Tensor Core GEMM（上）》](/tensor-core-gemm-from-mma-to-bf16-gemm.html#七离-cublas-还差什么)讲的流水一样，共享内存里放 4 份缓冲，搬下几块的同时算这一块。不同的是，W4A16 的缓冲里权重小得多：

| 共享内存里 | $$M \le 16$$ | $$M \ge 64$$ |
|---|---:|---:|
| 一个 block 管的 $$BM \times BK \times BN$$ | 16 × 128 × 128 | 64 × 64 × 256 |
| A 的 4 份缓冲 | 16 KiB | 32 KiB |
| B 的 4 份缓冲，INT4 | 32 KiB | 32 KiB |
| scale | 1 KiB | 2 KiB |

Table: Marlin 一个 block 的共享内存（g128、4 级流水，按 v0.35.0 的 `marlin.cu` 计算）

$$M$$ 小时 K 方向取长一点，$$M$$ 大时 N 方向取宽一点，两种配置是写死在源码里的。$$M$$ 超过 64 时，每 64 行算一段，一次启动里并行跑最多 16 段；$$N$$ 不超过 4096 时是 128 段。

**解包与 `mma` 交错着发。** 每解开一对 B，就马上给所有行用：

```cpp title="csrc/quantization/marlin/marlin_template.h：matmul 的内层（v0.35.0，节选）"
  // We have the m dimension as the inner loop in order to encourage overlapping
  // dequantization and matmul operations.
  #pragma unroll
    for (int j = 0; j < 4; j++) {
...
        b_quant_0 = frag_b_quant[k2][0][j];
        // !ref mm-shift
        b_quant_1 = b_quant_0 >> 8;
...
      // !ref mm-dq +1
      dequant_data(b_quant_0, reinterpret_cast<scalar_32bit_t*>(&frag_b0));
      dequant_data(b_quant_1, reinterpret_cast<scalar_32bit_t*>(&frag_b1));
...
        // !ref mm-scale +1
        scale<a_type_id>(frag_b0, frag_s[k2][j], 0);
        scale<a_type_id>(frag_b1, frag_s[k2][j], 1);
...
  #pragma unroll
      for (int i = 0; i < thread_m_blocks; i++) {
        if constexpr (m_block_size_8) {
          // !ref mm-trans +1
          mma_trans<a_type_id, use_fp16_accum>(frag_a[k2][i], frag_b0, frag_b1,
                                               frag_c[i][j][0]);
        } else {
          // !ref mm-mma +3
          mma<a_type_id, use_fp16_accum>(frag_a[k2][i], frag_b0,
                                         frag_c[i][j][0]);
          mma<a_type_id, use_fp16_accum>(frag_a[k2][i], frag_b1,
                                         frag_c[i][j][1]);
        }
      }
    }
```

- [右移 8 位](#mm-shift)、[两次解包](#mm-dq)、[乘 scale](#mm-scale)，就是第三章的 15 条指令。
- `thread_m_blocks` 是 1 到 4，每一轮是 16 行，用同一份 B 发[两条 `mma`](#mm-mma)。行越多，解包摊得越薄。
- **$$M \le 8$$ 时换一种用法**：`mma` 一次算 16 行，只有 8 行就浪费一半。[`mma_trans`](#mm-trans) 把矩阵乘整个转置，权重当 A 占 16 那一边，激活当 B 占 8 那一边，正好填满。

> [!NOTE] 支持哪些情况
> `marlin.cu` 要求 Turing 或更新的卡，Turing 上激活只能是 FP16。权重除了 INT4，也可以是 INT8、FP8、FP4，都是先解成 16 位再算。形状不合适时会补零。
>
> vLLM 按顺序试 kernel，前面的用不了才轮到后面。Marlin 不支持的组合会退到来自 ExLlama 的 GPTQ kernel 或一个 Triton 版。AWQ 自带的 kernel 还在源码里，解包用的也是同一个办法。

### 4. Machete：Hopper 上的后继

**Machete** 做同一件事，但用 Hopper 的 `wgmma` 和 TMA，并且搭在 CUTLASS 上。它的说明文件用一行概括自己：

```python title="Machete 做的事（csrc/quantization/machete/Readme.md）"
scale_type = w_s.dtype
compute_type = a.dtype
out = (w_q.to(scale_type) * w_s - w_z.to(scale_type)) @ a
```

- **权重和激活换了位置**。`wgmma` 的两个输入，只有左边那个可以来自寄存器，右边的必须在共享内存里。权重要在寄存器里解包，只能放左边，所以 Machete 算的是整个乘法的转置。
- 权重同样要预先重排，为的是一次能读更宽。
- 先乘 scale 再减零点，这样能用一条乘加。所以零点要提前乘好 scale。
- 新的类型组合改生成脚本就行，不用动模板里的汇编。

它只用在 H100 这一代，正好是 compute capability 9.0。在这一代卡上 vLLM 先试 Machete，再试 Marlin。

## 六、FP8：激活也量化

### 1. 计算量也减半

W4A16 对 prefill 没用，是因为计算没有变少。要让计算变少，两个输入都得是低精度，让 Tensor Core 直接算。

FP8 就是这样。权重和激活都是 E4M3，叫 **W8A8**。H100 的 `wgmma` 收两个 FP8 输入，累加到 FP32，标称 1979 TFLOPS，是 BF16 的两倍：

| | 权重字节 | 计算时间 | decode | prefill |
|---|---|---|---|---|
| W4A16 | 约 1/4 | 不变 | 快约 3 倍 | 不快 |
| W8A8 FP8 | 1/2 | 1/2 | 快约 2 倍 | 快约 2 倍 |

Table: 两种量化各省什么（相对 BF16，理论值，只看线性层的权重与计算）

代价是激活也要量化。权重的 scale 可以离线算好，激活每次都不一样，scale 得当场算。

### 2. scale 不随 k 变：最后乘一次

量化之后，矩阵乘写出来是：

$$
D_{ij} = \sum_k \big(s_a A_{ik}\big)\big(s_b B_{kj}\big)
$$

只要两个 scale 都不随 $$k$$ 变，就能提到求和号外面。主循环里只有纯粹的 FP8 `mma`，算完了再乘一次，这一步在 CUTLASS 里叫 **epilogue**。

![per-tensor / per-token / per-channel / per-block scale 的位置](/img/in-post/quantized-gemm-scale-granularity.svg)

前三种都符合：

- **per-tensor**：整个矩阵一个。
- **per-token**：激活的每一行一个。一行就是一个 token，求出这一行的最大值就能算，适合现算。
- **per-channel**：权重的每一列一个，离线算好。

vLLM 用 CUTLASS 的 EVT（Epilogue Visitor Tree，把最后几步运算写成一棵嵌套的类型）表达「累加器先乘 $$s_b$$，再乘 $$s_a$$，转成 BF16」：

```cpp title="csrc/cutlass_extensions/epilogue/scaled_mm_epilogues_c3x.hpp：ScaledEpilogue（v0.35.0，节选）"
  // !ref ep-a +1
  using ScaleA = typename SUPER::template ColOrScalarLoad<float>;
  using ScaleB = typename SUPER::template RowOrScalarLoad<float>;

  using Compute0 = cutlass::epilogue::fusion::Sm90Compute<
      cutlass::multiplies, float, float,
      cutlass::FloatRoundStyle::round_to_nearest>;

  // !ref ep-0 +1
  using EVTCompute0 =
      cutlass::epilogue::fusion::Sm90EVT<Compute0, ScaleB, Accum>;
...
  // !ref ep-1 +1
  using EVTCompute =
      cutlass::epilogue::fusion::Sm90EVT<Compute1, ScaleA, EVTCompute0>;
```

- [两个 scale](#ep-a) 可以是一个数，也可以是一列或一行，和 NumPy 的广播一样。
- [里面一层](#ep-0)是 `ScaleB × 累加器`，[外面一层](#ep-1)再乘 `ScaleA`。
- 多读的字节是 $$4(M + N)$$，和输出的 $$2MN$$ 比可以忽略。

### 3. 128×128 一块：每 128 个 k 乘一次

DeepSeek-V3 的 FP8 权重分得更细：权重每 128×128 一块有一个 scale，激活每行每 128 个数一个。

现在 scale 随 $$k$$ 变了，提不出去。只能一块一块算：先在块内累加，乘上这一块的 scale，再加进总和。

![按块的 scale 必须在每块算完时乘](/img/in-post/quantized-gemm-block-scale.svg)

所以主循环里每 128 个 $$k$$ 多一步。两种做法对照：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：两种 scale 的 K 循环：不随 k 变时最后乘一次，按块时每 128 个 k 乘一次
flowchart TB
    subgraph ep["scale 不随 k 变"]
        direction TB
        e1["装入 A、B 的一段 k"]
        e2["<b>Tensor Core</b><br/>acc += A · B"]
        e3{"k 走完了？"}
        e4["<b>收尾</b><br/>• 乘两个 scale<br/>• 转 BF16 写出"]
        e1 --> e2 --> e3
        e3 -- "没有" --> e1
        e3 -- "走完" --> e4
    end
    subgraph bl["128×128 一块"]
        direction TB
        b1["装入第 b 块的 A、B，128 个 k"]
        b2["<b>Tensor Core</b><br/>acc = A · B，从 0 开始"]
        b3["<b>普通乘加，FP32</b><br/>sum += acc × 这一块的两个 scale"]
        b4{"k 走完了？"}
        b5["<b>收尾</b><br/>sum 转 BF16 写出"]
        b1 --> b2 --> b3 --> b4
        b4 -- "没有" --> b1
        b4 -- "走完" --> b5
    end
    classDef tc fill:#fdf1d6,stroke:#b9770e
    classDef cc fill:#dde9f7,stroke:#2e6da4
    classDef epi fill:#dff5e1,stroke:#1e8449
    class e2,b2 tc
    class b3 cc
    class e4,b5 epi
```

右边那一步在 CUTLASS 里就是一个循环：

```cpp title="include/cutlass/gemm/collective/fp8_accumulation.hpp：乘 scale 并加进主累加器（CUTLASS v4.7.1）"
  void scale_core(TensorAccumOrig &accum_, const cute::Tensor<EngineScaleA, LayoutScaleA> &scaleA, const cute::Tensor<EngineScaleB, LayoutScaleB> &scaleB) {
...
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size(accum_); ++i) {
      accum_(i) += accum_temp_(i) * scaleA(i) * scaleB(i);
    }
  }
```

它有一个代价和一个好处：

- **代价**是要两组累加器，寄存器用掉两倍；而且要等 Tensor Core 算完才能乘。
- **好处**是顺手做了 promote。Tensor Core 的累加器每 128 个 $$k$$ 清零一次，也就是 4 条 `wgmma`，真正的总和一直在 FP32 里。第二章那 3.8% 的误差就没有了。

vLLM 里走这条路的有 DeepSeek 自己的 DeepGEMM（按形状现场编译）和用 CUTLASS 搭的 `scaled_mm_blockwise_sm90_fp8`。

### 4. 激活的 scale 每次前向现算

per-token 的 scale 是 $$\max \lvert x \rvert \div 448$$，每行求一次，量化时除以它（[《浮点格式》](/floating-point-formats-and-mixed-precision.html#2-per-tensor-scaling-与-delayed-scaling)里用的是它的倒数，量化时乘）。这就是[《按行归约（上）》](/row-wise-reduction-shared-memory.html#五reduction-的六个版本)的归约，外加一遍转换。拿一行 4 个数算，最大值 4.48，$$s = 0.01$$：

| 原来的值 | 除以 $$s$$ | 最近的 E4M3 | 还原 | 误差 |
|---:|---:|---:|---:|---:|
| 0.37 | 37 | 36 | 0.36 | 2.7% |
| −1.2 | −120 | −120 | −1.20 | 0 |
| 4.48 | 448 | 448 | 4.48 | 0 |
| 2.3 | 230 | 224 | 2.24 | 2.6% |

Table: 一行激活的 per-token FP8 量化（32 到 64 之间每隔 4 一个数，128 到 256 之间每隔 16 一个）

vLLM 的 kernel，一个 block 管一行：

```cpp title="csrc/quantization/w8a8/fp8/common.cu：动态 per-token 量化（v0.35.0，节选）"
  // 1) per-token absmax
  float absmax_val = 0.f;
  // !ref dy-max +3
  vectorize_read_with_alignment<16>(
      token_in, hidden_size, tid, blockDim.x, [&] __device__(scalar_t v) {
        absmax_val = fmaxf(absmax_val, fabsf(static_cast<float>(v)));
      });

  using BlockReduce = cub::BlockReduce<float, 256>;
  __shared__ typename BlockReduce::TempStorage tmp;
  // !ref dy-red +1
  const float block_max =
      BlockReduce(tmp).Reduce(absmax_val, CubMaxOp{}, blockDim.x);

  __shared__ float token_scale;
  if (tid == 0) {
    // !ref dy-ub
    token_scale = scale_ub ? fminf(block_max, *scale_ub) : block_max;
    // !ref dy-scale +1
    token_scale = fmaxf(token_scale / quant_type_max_v<fp8_type>,
                        min_scaling_factor<fp8_type>::val());
    scale[token_idx] = token_scale;
  }
  __syncthreads();

  // 2) quantize
  const ScaledFp8QuantOp<scalar_t, fp8_type, false> op{token_scale};
  // !ref dy-q +1
  vectorize_with_alignment<kFp8QuantVecSize>(token_in, token_out, hidden_size,
                                             tid, blockDim.x, op, op);
```

- **读第一遍**：[每个线程求自己那几个数的最大值](#dy-max)，[再在 block 里合起来](#dy-red)。
- **算 scale**：[除以 448](#dy-scale)，并且不许小于一个很小的数，免得全 0 的行除以 0。[`scale_ub`](#dy-ub) 是可选的上限，防止个别大数把 scale 撑得太大。
- **读第二遍**：[除以 scale，转成 FP8 写出](#dy-q)。这一遍的数据多半还在缓存里。

激活在进线性层之前，刚从 RMSNorm 出来。RMSNorm 也是一行一行地读，两件事合成一个 kernel 能省一次往返，[《融合与 MoE》](/fused-and-moe-kernels.html#三融合省的是往返显存)再算这笔账。

### 5. A100 上没有 FP8 指令怎么办

A100 的 Tensor Core 不认识 FP8。FP8 的模型还能跑，但 FP8 只能当**存储格式**：读进寄存器，转成 BF16，再算 BF16 的 `mma`。它就成了 W8A16，和 INT4 一样，只在 decode 时省字节。

vLLM 里还是 Marlin 做这件事，解包用的是同一类办法。E4M3 转 BF16，把指数和尾数一起挪到 BF16 的对应位置，再乘一个 2 的幂，补上两种格式指数起点的差：

```cpp title="csrc/quantization/marlin/dequant.h：E4M3 变成 BF16（v0.35.0，两个函数合并展示）"
  constexpr int FP8_EXPONENT = 4, BF16_EXPONENT = 8;
  constexpr int RIGHT_SHIFT = BF16_EXPONENT - FP8_EXPONENT;

  constexpr int MASK = 0x7F007F00;

  // Extract and shift FP8 values to BF16 format
  int Out1 = (q & 0x80008000) | ((q & MASK) >> RIGHT_SHIFT);
...
  // Construct and apply exponent bias
  constexpr int BIAS_OFFSET =
      (1 << (BF16_EXPONENT - 1)) - (1 << (FP8_EXPONENT - 1));
```

例：FP8 的 1.0 编码是 `0 0111 000`，指数字段是 7。挪过去之后 BF16 按 $$2^{7 - 127} = 2^{-120}$$ 读。补的偏移是 $$128 - 8 = 120$$，乘 $$2^{120}$$，正好变回 1.0。

介于两者之间的是 Ada（`sm_89`，比如 L40S）：Tensor Core 有 FP8，但没有 `wgmma`，走 CUTLASS 2.x 的那套实现。

## 七、NVFP4：scale 交给硬件乘

### 1. 格式：每 16 个数一个 scale

再减一半，就是 4 位浮点 E2M1。它只有 8 个非负的值，最大是 6，格子非常粗，scale 就得非常密。

**NVFP4** 是 NVIDIA 给 Blackwell 定的格式，用两层 scale：

- 每 **16 个**数一个 scale，存成 1 字节的 E4M3；
- 整个张量再一个 FP32 的 scale，把各组的 scale 调到 E4M3 能表示的范围里。

![一组 16 个权重走一遍 NVFP4](/img/in-post/quantized-gemm-nvfp4-cells.svg)

以图里这组数为例。最大的是 0.60，要对应 E2M1 的 6，所以这组的 scale 应该是 0.1。假设整个张量的最大值是 2.4，全局先乘 $$448 \div (2.4 \div 6) = 1120$$，存下来的就是 $$0.1 \times 1120 = 112$$，E4M3 正好能表示。

每个权重合 4.5 位，比 INT4 g128 的 4.13 位多一点，换来的是 scale 密了 8 倍，而且**激活也能用 4 位**。

> [!NOTE] MXFP4 是什么
> 同样用 E2M1，但每 32 个数一个 scale，scale 只能是 2 的幂（E8M0，8 位全是指数）。它是 OCP 的开放标准，NVFP4 的 scale 更密、也更准。

### 2. 量化激活：每 16 个数求一次最大值

激活每次前向现算。每组只有 16 个数，不用整行归约，一两个线程就够：

```cpp title="csrc/quantization/fp4/nvfp4_utils.cuh：cvt_warp_fp16_to_fp4（v0.35.0，节选）"
  // Get absolute maximum values among the local 8 values.
  auto localMax = __habs2(vec.elts[0]);
...
  // Get the absolute maximum among all 16 values (two threads).

  if constexpr (CVT_FP4_NUM_THREADS_PER_SF == 2) {
    // !ref nv-shfl
    localMax = __hmax2(__shfl_xor_sync(0xffffffffu, localMax, 1), localMax);
  }
...
    // NVFP4 path: scale = max / 6.0, stored as E4M3.
    // !ref nv-sf
    SFValue = SFScaleVal * (vecMax * reciprocal_approximate_ftz(6.0f));
    // Here SFValue is always positive, so E4M3 is the same as UE4M3.
    // !ref nv-round
    __nv_fp8_e4m3 tmp = __nv_fp8_e4m3(SFValue);
    reinterpret_cast<__nv_fp8_e4m3&>(fp8SFVal) = tmp;
    // Convert back to fp32.
    // !ref nv-back
    SFValue = float(tmp);
```

- 每个线程读 8 个数时，[和旁边的线程换一次](#nv-shfl)就得到 16 个数的最大值。
- [scale 是最大值除以 6](#nv-sf)，乘上全局的那个数。全局的数是事先校准好的，不现算。
- [scale 自己也要舍入成 E4M3](#nv-round)，所以要[转回来](#nv-back)，**用舍入之后的 scale 去除**。用舍入前的，存下来的 4 位数和 scale 就对不上了。

### 3. 16 个数乘一次 scale，谁来乘

按第六章的办法，scale 随 $$k$$ 变就要在主循环里乘。FP8 是每 128 个 $$k$$ 一次，现在每 16 个 $$k$$ 一次，用普通乘加就太慢了：

- 一条 `m16n8k16` 大小的矩阵乘只覆盖 16 个 $$k$$，算完就得停下来乘一遍，Tensor Core 大半时间闲着。

所以 Blackwell 让 Tensor Core 自己乘。指令多了两个输入，指向 A 和 B 的 scale：

```cpp title="include/cute/arch/mma_sm100_umma.hpp：NVFP4 的矩阵乘指令（CUTLASS v4.7.1，节选）"
          "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p; \n\t"
...
          : "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(uint32_t(idescE>>32)), "r"(scaleC),
            // !ref um-sf
            "r"(tsfa_addr), "r"(tsfb_addr));
```

- `block_scale.block16`：每 16 个数一个 scale。
- [最后两个参数](#um-sf)是 A、B 的 scale 在 **TMEM** 里的地址。TMEM 是 Blackwell 给 Tensor Core 专用的一块片上存储，[《Tensor Core GEMM（下）》](/tensor-core-gemm-hopper-and-cutlass.html)提到过，累加器也放在那里。

于是主循环又变回最简单的样子：搬数据，发指令。**软件只负责把 scale 按硬件规定的顺序排好、送进 TMEM。** vLLM 在加载时把权重的 scale 重排一次（`swizzle_blockscale`），激活的 scale 由量化 kernel 直接按这个顺序写出。

两个全局 scale 不随 $$k$$ 变，合成一个数，最后乘一次。

三种格式的 scale，正好在三个地方乘：

| | scale 多密 | 在哪里乘 | 谁乘 |
|---|---|---|---|
| INT4 weight-only | 每 128 个 $$k$$ 一个，只有权重 | `mma` **之前**，乘在权重上 | 普通指令，和解包一起 |
| FP8，每行每列一个 | 不随 $$k$$ 变 | 全部算完**之后** | 普通指令，只乘一次 |
| FP8，128×128 一块 | 每 128 个 $$k$$ 一个 | 每 128 个 $$k$$ **算完时** | 普通指令，顺手 promote |
| NVFP4 | 每 16 个 $$k$$ 一个 | `mma` **里面** | Tensor Core |

Table: scale 在 kernel 的哪里乘

### 4. 哪里能用

- **W4A4 要 Blackwell**。指令只有 `sm_100` 起才有。NVIDIA 说 W4A4 的峰值[最高是 BF16 的 4 倍](https://research.nvidia.com/labs/eai/blogs/pushing-intelligence-to-4-bit/)。计算和字节都在减，prefill 和 decode 都受益。
- **更老的卡**上，NVFP4 的权重仍然能用，Marlin 把它解成 16 位，每 16 个数乘一次 scale。这时它是 W4A16，和 INT4 一样只省字节。
- vLLM 的 CUTLASS 实现按 $$M$$ 分三档选 tile：不超过 16、不超过 256、更大。小 $$M$$ 用小 tile，道理和 Marlin 的两种配置一样。

## 八、实践：INT4 GEMV 与验证

### 1. 量化与打包

写一个最简单的 W4A16。不用 Tensor Core，不重排，不做流水，只留核心：读打包的权重，在寄存器里解开，乘加。目标是 $$M = 1$$，这时矩阵乘退化成矩阵乘向量，叫 **GEMV**。

先在 Python 里准备权重。8 个连续的 $$k$$ 装进一个 `int32`，第 $$j$$ 个占第 $$4j$$ 到 $$4j+3$$ 位：

```python title="quantize_w4_g128：每 128 个数一组，量化并打包"
import torch

def quantize_w4_g128(W: torch.Tensor, G: int = 128):
    """W: [N, K] -> 打包的 int32 [N, K//8]，scale BF16 [N, K//G]，还原的权重 FP32 [N, K]"""
    N, K = W.shape
    assert K % G == 0 and G % 8 == 0
    Wg = W.float().view(N, K // G, G)
    s = (Wg.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8)      # [N, K/G, 1]
    # !ref q-s
    s = s.to(torch.bfloat16)                                              # kernel 里用的就是 BF16
    q = torch.clamp(torch.round(Wg / s.float()) + 8, 0, 15).to(torch.int64)   # 0..15，零点 8
    # !ref q-hat
    W_hat = ((q.float() - 8.0) * s.float()).view(N, K)                    # 还原的权重，当参考用
    q = q.view(N, K // 8, 8)
    packed = torch.zeros(N, K // 8, dtype=torch.int64, device=W.device)
    for j in range(8):
        packed |= q[:, :, j] << (4 * j)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    return packed.contiguous(), s.view(N, K // G).contiguous(), W_hat
```

[scale 先转成 BF16](#q-s)，再拿它去量化和[还原](#q-hat)。参考值要和 kernel 用同一份 scale，不然比出来的误差里混着 scale 的舍入。

### 2. kernel

一个 warp 管输出的一列。32 个线程交错着读这一列的权重，每人一个 `uint32`，一次合并读 128 字节：

```cpp title="w4a16_gemv.cu：寄存器内解包 INT4"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// y[M, N] = x[M, K] @ W_hat[N, K]^T，W_hat = s * (q - 8)
// w_packed: [N, K/8] uint32，每字 8 个连续 k 的 INT4（第 j 个在 bit 4j..4j+3）
// scales:   [N, K/G] bf16；x: [M, K] bf16（16 字节对齐）；y: [M, N] bf16
// 每个 warp 处理一列 n；M <= MAX_M
template <int MAX_M, int G>
__global__ void w4a16_gemv_kernel(__nv_bfloat16* __restrict__ y,
                                  const __nv_bfloat16* __restrict__ x,
                                  const uint32_t* __restrict__ w_packed,
                                  const __nv_bfloat16* __restrict__ scales,
                                  int M, int N, int K) {
  static_assert(G % 8 == 0, "group size must be a multiple of 8");
  const int warps_per_block = blockDim.x >> 5;
  const int n = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  // !ref gv-ret
  if (n >= N) return;

  const int kw = K / 8;                     // 每列的 32 位字数
  constexpr int WORDS_PER_GROUP = G / 8;
  const uint32_t* wcol = w_packed + static_cast<size_t>(n) * kw;
  const __nv_bfloat16* scol = scales + static_cast<size_t>(n) * (K / G);

  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.f;

  // 32 个 lane 交错读同一列的连续字：一个 warp 一次读 128 字节
  for (int w = lane; w < kw; w += 32) {
    // !ref gv-load
    const uint32_t packed = wcol[w];
    // !ref gv-scale
    const float s = __bfloat162float(scol[w / WORDS_PER_GROUP]);
    float wq[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      // !ref gv-unpack
      wq[j] = static_cast<float>(static_cast<int>((packed >> (4 * j)) & 0xFu)) - 8.f;

    const int k0 = w * 8;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        // 一次读 8 个 BF16 激活（16 字节）；x 被所有列反复读，留在 L2 里
        // !ref gv-x
        const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + k0);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float partial = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 xf = __bfloat1622float2(xp[j]);
          partial = fmaf(wq[2 * j], xf.x, partial);
          partial = fmaf(wq[2 * j + 1], xf.y, partial);
        }
        // !ref gv-acc
        acc[m] = fmaf(s, partial, acc[m]);   // 同一字的 8 个 k 属于同一组，scale 只乘一次
      }
    }
  }

#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    float v = acc[m];
    // !ref gv-red
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    acc[m] = v;
  }
  if (lane == 0) {
    for (int m = 0; m < M && m < MAX_M; ++m)
      y[static_cast<size_t>(m) * N + n] = __float2bfloat16(acc[m]);
  }
}

// 128 线程 = 4 个 warp = 一个 block 管 4 列
// w4a16_gemv_kernel<8, 128><<<(N + 3) / 4, 128, 0, stream>>>(
//     y, x, reinterpret_cast<const uint32_t*>(packed.data_ptr<int32_t>()), scales, M, N, K);
```

- **[解包](#gv-unpack)**：移位、取 4 位、转浮点、减 8，得到 −8 到 7。这是老实的写法，一个数四条指令。
- **[scale 的下标](#gv-scale)**：第 $$w$$ 个字管 $$8w$$ 到 $$8w + 7$$，所在的组是 $$8w \div G$$。$$G$$ 是 8 的倍数，一个字不会跨两组，所以 [scale 可以提到 8 个数外面](#gv-acc)。
- **[读激活](#gv-x)** 一次 16 字节，要求地址是 16 的倍数。偏移是 $$2(mK + 8w)$$，$$K$$ 是 8 的倍数时满足。
- **[归约](#gv-red)** 用全 1 的掩码是安全的，因为[提前返回](#gv-ret)的条件整个 warp 都一样。

### 3. 和谁比对

量化模型的输出和原模型不一样，这是**量化算法**的误差，不是 kernel 写错了。要验证 kernel，得先把这部分去掉：

```python title="和还原后的权重比，不和原来的权重比"
packed, s, W_hat = quantize_w4_g128(W)
y = w4a16_gemv(x, packed, s)
torch.testing.assert_close(y.float(), x.float() @ W_hat.T, rtol=1.6e-2, atol=1e-3)
```

在 CPU 上照 kernel 的步骤模拟一遍（$$N = 64$$、$$K = 512$$，正态分布的随机数，输出的标准差约 24），两种参考差得很远：

| 和谁比 | 最大误差 | 说明什么 |
|---|---:|---|
| `x @ W_hat.T` | 0.10 | kernel 的舍入，主要是最后转 BF16 那一次 |
| `x @ W.T` | 5.5 | 量化本身的误差 |

Table: 同一个输出，和两种参考比的最大误差（PyTorch，CPU）

第二种大了 50 倍。拿它当参考，容差要放得很松，kernel 真写错了也看不出来。

其他格式也一样：

- **FP8 GEMM** 的参考是还原后的 $$A$$ 乘还原后的 $$B$$，都用 FP32 算。
- **动态量化**单独测。scale 应该几乎一样；量化出来的数允许差一格，因为正好落在两格中间时，舍入方向可能不同。
- **测试数据里要放几个大数**，比如把千分之一的元素乘 100。只用均匀的随机数，per-tensor 和 per-token 的差别显不出来，scale 用错了行也未必看得见。

容差具体取多大、为什么，留到[《测试与 benchmark》](/testing-and-benchmarking-a-kernel.html#四和参考实现比容差取多大)一起讲。

### 4. 离 Marlin 差什么

拿 $$N = K = 4096$$ 估一下（A100，推算，没有实测）：

- **下界** 4.3 微秒，也就是读 8.25 MiB 权重和 scale。
- **在飞的读不够多**。共 4096 个 warp，108 个 SM，每个 SM 约 38 个。每个 warp 同时只有一次 128 字节的权重在路上，全卡是 $$4096 \times 128 = 524$$ KB。[跑满带宽要 1.2 MB](/memory-coalescing-and-elementwise-kernels.html#四让足够多的读同时在飞)，只有四成多，所以大约要 10 微秒。改法是一个线程一次读 4 个字，在飞的字节就多 4 倍。
- **$$M$$ 一大就卡在算力**。这里用的是普通乘加，FP32 峰值 19.5 TFLOPS。$$M = 8$$ 时光计算就要 14 微秒，是读权重的三倍多。$$M$$ 超过 2，就该用 Tensor Core。
- **解包多花一倍指令**。编译出来一个 `uint32` 要 32 条，不含乘 scale；Marlin 是 11 条。

这几条正好对应 Marlin 的几个手段：流水、Tensor Core 加重排、magic number。

## 九、本文小结

### 1. 执行全貌回顾

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：四种量化 GEMM 从加载到写出，scale 在哪一步乘
flowchart TB
    subgraph LOAD["加载模型时，做一次"]
        L1["<b>权重</b><br/>• INT4：按 mma 要的顺序重排<br/>• NVFP4：scale 按硬件要的顺序重排"]
    end
    subgraph PRE["每次前向，GEMM 之前"]
        P1["<b>激活</b><br/>• W4A16：不动<br/>• FP8：每行求最大值，现算 scale<br/>• NVFP4：每 16 个数求最大值"]
    end
    subgraph MAIN["GEMM 的主循环，沿 K"]
        direction TB
        M1["<b>搬一段 A、B 到共享内存</b><br/>INT4 只有 BF16 的四分之一"]
        M2["<b>INT4：寄存器里解包，乘 scale</b>"]
        M3["<b>Tensor Core</b><br/>NVFP4 在这里面乘 scale"]
        M4["<b>FP8 按块：每 128 个 k 乘 scale</b><br/>加进 FP32 总和"]
        M1 --> M2 --> M3 --> M4
        M4 -->|"下一段 k"| M1
    end
    subgraph END["收尾"]
        E1["<b>转 BF16 写出</b><br/>• FP8 每行每列的 scale 在这里乘<br/>• Marlin：几个 block 的部分和相加"]
    end
    LOAD --> MAIN
    PRE --> MAIN
    MAIN --> END
```

| 对象 | 谁产生、何时 | 存在哪里 | 活多久 |
|---|---|---|---|
| 重排后的权重和 scale | 加载时的重排 kernel | 显存 | 整个服务期间 |
| 打包的 INT4，一小块 | 主循环每一步搬进来 | 共享内存，然后寄存器 | 几条 `mma` |
| 解包后的 BF16 权重 | `lop3` 等指令 | 寄存器，从不写回 | 几条 `mma` |
| 激活的 FP8 / FP4 和它的 scale | 动态量化 kernel | 显存，NVFP4 的 scale 还要进 TMEM | 到这次 GEMM 结束 |
| Tensor Core 的累加器 | 主循环 | 寄存器；Blackwell 在 TMEM | 整个 K 循环；FP8 按块时 128 个 $$k$$ |
| FP32 总和 | 每 128 个 $$k$$ 加一次 | 寄存器，只有 FP8 按块有 | 整个 K 循环 |
| `locks` 与临时缓冲 | Marlin 各 block 排队归约 | 显存 | 一次 GEMM |

Table: 量化 GEMM 里各对象的产生者、存放位置与寿命

### 2. 要点回顾

- **越晚解包越好**。INT4 一路以半字节的样子搬到寄存器，才变回 16 位。
- **magic number**：把整数填进浮点数的尾数，不做类型转换，8 个权重连乘 scale 13 到 15 条指令。
- **W4A16 只省字节**，所以只在卡带宽时快。decode 从 15.0 GB 降到 4.65 GB，3.2 倍；prefill 不省计算，还多了指令。
- **Marlin 的三个手段**：权重重排，block 数等于 SM 数的斜切，解包与 `mma` 交错。
- **scale 随不随 $$k$$ 变，决定它在哪里乘**。不变就最后乘；按 128 分块就每 128 个 $$k$$ 乘，顺手 promote；密到 16 个一组，只能交给硬件。
- **验证量化 kernel，参考要用还原后的权重**。

### 3. 速查表

| | BF16 | W4A16 INT4 | FP8 W8A8 | NVFP4 W4A4 |
|---|---|---|---|---|
| 每个权重几位 | 16 | 4.13 | 8 | 4.5 |
| Tensor Core 做的计算 | BF16 | BF16 | FP8，峰值 2 倍 | FP4，峰值最高 4 倍 |
| decode | 基准 | 快约 3 倍 | 快约 2 倍 | 快约 3.6 倍 |
| prefill | 基准 | 不快 | 快约 2 倍 | 快，最高 4 倍 |
| 激活要量化吗 | | 不要 | 要 | 要 |
| 需要的卡 | 都行 | 都行 | H100、Ada 起 | Blackwell |
| vLLM 里主要的实现 | | Marlin、Machete | CUTLASS、DeepGEMM、FlashInfer | FlashInfer、CUTLASS |

Table: 四种格式对照（倍数是理论值；INT4 按 Llama-3-8B、输出层不量化算，FP8、NVFP4 只按线性层权重算）

| 出现什么 | 先查什么 |
|---|---|
| INT4 输出全错 | 权重有没有重排；拼数用的是 FP16 还是 BF16 的常数 |
| 输出差一个固定倍数 | scale 乘漏或乘重；NVFP4 的全局 scale |
| 只有长 $$K$$ 时误差变大 | FP8 的累加有没有 promote |
| 有大数的输入误差才大 | scale 的粒度；scale 是不是取错了行 |
| 小 batch 快，大 batch 没优势 | 正常，过了交叉点；换 FP8 或 NVFP4 |

Table: 量化 GEMM 常见问题与检查顺序

GEMM 和 attention 都讲过了。一层里还剩下归一化、激活函数、RoPE、写 KV 这些小 kernel，它们不缺算力，只在来回搬数据。下一篇[《融合与 MoE——GEMM 之外的 kernel》](/fused-and-moe-kernels.html)看怎样把它们合起来。

## 十、自测

1. FP16 的 magic number 是 `0x6400`，BF16 是 `0x4300`。为什么不同？为什么 BF16 版不能用 `0x00f000f0` 直接取高 4 位？

   <details markdown="1"><summary>答案</summary>

   要让尾数最低一位代表 1。FP16 有 10 位尾数，对应 $$2^{10} = 1024$$，编码 `0x6400`；BF16 有 7 位，对应 $$2^7 = 128$$，编码 `0x4300`。

   直接取高 4 位得到 $$16q$$，最大 240，要占 8 位尾数，BF16 只有 7 位。所以先右移 4 位再取。

   </details>

2. H100 上，$$K = N = 4096$$，$$M = 100$$，W4A16 相对 BF16 大约快几倍？

   <details markdown="1"><summary>答案</summary>

   计算量 $$2 \times 100 \times 4096^2 = 3.36$$ GFLOP，除以 989 TFLOPS 是 3.4 微秒。

   BF16 读 $$33.6 + 1.6 = 35.2$$ MB，除以 3.35 TB/s 是 10.5 微秒，卡在带宽。INT4 读 $$8.65 + 1.6 = 10.3$$ MB，3.1 微秒，比计算的 3.4 微秒还短，卡在算力。

   $$10.5 \div 3.4 = 3.1$$ 倍。同样的 $$M$$，A100 上只有 1.6 倍，因为 H100 的拐点更靠右。

   </details>

3. Marlin 为什么让 block 数正好等于 SM 数，而不是一条 slice 一个 block？

   <details markdown="1"><summary>答案</summary>

   $$N = 4096$$、每条 128 列时只有 32 条，108 个 SM 会空着 76 个。

   把所有小块排成一长串平均分给 108 个 block，SM 全有活干，每条 slice 又只被几个 block 分摊，归约很少。代价是同一条 slice 上的 block 要排队加部分和。

   </details>

4. 权重改成每 128×128 一个 scale，为什么不能沿用 per-channel 的 epilogue？多出来的那一步有什么好处？

   <details markdown="1"><summary>答案</summary>

   同一个输出的不同 $$k$$ 段要乘不同的数，部分和一旦加在一起就分不开了，必须每段算完先乘。

   好处是 Tensor Core 的累加器每 128 个 $$k$$ 清零，总和放在 FP32 里，避开了 Hopper 内部只有约 14 位的累加精度。

   </details>

5. NVFP4 的量化 kernel 里，如果用舍入**之前**的 scale 去除激活，会怎样？

   <details markdown="1"><summary>答案</summary>

   存下来的 scale 是舍入后的 E4M3，GEMM 乘的也是它。除的时候用了另一个数，这一组 16 个数就整体偏了一个比例。E4M3 相邻两数最多隔 12.5%，舍入最多差约 6%，误差会明显变大，但不会崩，所以不容易发现。

   </details>

6. 一个 INT4 kernel 和 `x @ W.T` 比，最大误差 5.5，和 `x @ W_hat.T` 比是 0.10。kernel 有没有问题？

   <details markdown="1"><summary>答案</summary>

   没有明显问题。`W_hat` 是还原后的权重，和它比剩下的才是 kernel 的误差。输出的标准差约 24，BF16 在 32 到 64 之间每隔 0.25 一个数，0.10 正好是舍入该有的大小。5.5 是量化本身造成的，换别的 kernel 也一样。

   </details>

[^q0]: decode 时 $$M$$ 是 batch，每读一字节只算几十次，低于 A100 的拐点 156，时间就是读权重的时间。Llama-3-8B 每步读的权重从 15.0 GB 降到 4.65 GB（输出层不量化），所以快 **3.2 倍**。prefill 时 $$M$$ 是几百到几千，卡在算力，而 INT4 解包后算的还是同样多的 BF16 `mma`，一点没省，还多了解包的指令和按 64 行反复读权重，所以不会更快；warp 调度器排得满时，就比 BF16 慢。转折点在 $$M \approx 44$$（INT4 开始卡算力）和 $$M \approx 170$$（BF16 也卡算力）。详见[第四章](#四为什么-decode-快prefill-不快)。
[^q1]: 看 scale 随不随 $$k$$ 变。每行、每列一个的 scale 不随 $$k$$ 变，可以提到求和外面，在 epilogue 里乘一次。DeepSeek-V3 那样 128×128 一块的，每段 $$k$$ 的 scale 不同，必须在主循环里每 128 个 $$k$$ 乘一次再加进 FP32 总和，顺手把 Tensor Core 精度有限的累加器清零。详见[第六章](#六fp8激活也量化)。
[^q2]: INT4 是整数，Tensor Core 不认识，要先在寄存器里解成 BF16、乘上每 128 个数一个的 scale，再做 BF16 的 `mma`，只省字节。NVFP4 是 4 位浮点，Blackwell 的 Tensor Core 直接算，每 16 个数一个的 scale 也由指令自己乘，软件只要把 scale 排好送进 TMEM，字节和计算都省。详见[第七章](#七nvfp4scale-交给硬件乘)。
