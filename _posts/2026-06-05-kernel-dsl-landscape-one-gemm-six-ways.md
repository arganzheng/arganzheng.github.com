---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（11）：Kernel DSL 的版图——同一个 GEMM 的六种写法"
subtitle: "The Kernel DSL Landscape: One GEMM Written Six Ways"
tags: [CUDA, Triton, CUTLASS, GPU, AI, AI-Infra]
catalog: true
date: 2026-06-05
---

[《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)最后给了一棵决策树，叶子只有两片：Triton，或者手写 CUDA / CUTLASS / CuTe。2025 年到 2026 年上半年，这两片叶子之间长出了一层新的写法：

- **CuTe DSL**：CUTLASS 4.0（2025-06）起随 [PyPI](# "tip: Python Package Index，Python 的公共包仓库，pip install 默认从这里下载。") 包 `nvidia-cutlass-dsl` 发布，把 CuTe 的 Layout 代数搬进 Python；
- **TileLang**：2025-01 开源，块级写法，建在 [TVM](# "tip: Apache TVM，一个开源的深度学习编译器框架。TileLang 复用它的中间表示与 pass 基础设施。") 之上；
- **ThunderKittens**：斯坦福 Hazy Research 的 C++ 头文件库，以 16 × 16 起步的 tile 为基本类型，2026-01 发布 2.0。

[vLLM](# "tip: 开源的 LLM 推理引擎。本系列读它的 v0.20.0 源码。") v0.20.0 一个仓库里就同时有五种写法：`csrc/` 下 88 个 `.cu` 文件是 CUDA C++；`CMakeLists.txt` 钉 CUTLASS v4.4.2，FP8 / INT8 的 scaled GEMM 是 CUTLASS C++；FlashAttention 4 是 CuTe DSL 写的，构建时拷进 `vllm/vllm_flash_attn/cute/`；235 个 `@triton.jit` 函数是 Triton；DeepSeek V4 的 [mHC](# "tip: Manifold-Constrained Hyper-Connections，流形约束的超连接：把一条残差流扩成几条并行的流，每个子层前后按 token 算权重做混合，替代普通残差。第六章讲。") 层用 `tilelang==0.1.9` 写了两个 kernel（`vllm/model_executor/layers/mhc.py`）。

这一篇用同一个 BF16 GEMM 把六种写法放在一起看。核心问题是：

> **同一个 GEMM，换一种写法，程序员要亲手做的决定少了哪些、交给了谁？[^q0] 这六种写法各由谁生成 PTX、换来什么、锁定什么，一个新 kernel 该用哪一种？[^q1]**

**本文没有 GPU 实测**：代码片段节选自[第二章「范围与版本」一节](#1-范围与版本)所列各项目的官方示例或源码，不比较各写法的运行速度，只比较它们把哪些决定交给了谁。

## 一、总览

本文按**程序员写到哪一层**来组织：第二章先把一个 GEMM 要做的七个决定列出来，第三到第七章从最底层的写法往上走，每种写法看它把哪几个决定留给程序员、交给了谁；第八章把六种写法并排，第九章回答怎么选。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从一个 GEMM 的七个决定，到六种写法各自接手哪些，再到怎么选
flowchart TB
    C2["<b>同一个 GEMM 的七个决定（第二章）</b><br/>• tile、线程映射、搬运、swizzle、fragment、mma、流水<br/>• CUDA C++ 全部手写：约 150 行<br/>• 范围：A100 上的 BF16 GEMM，六种写法各钉一个版本"]
    W["<b>五种写法各接手哪些决定（第三到七章）</b><br/>• CUTLASS / CuTe C++（第三章）<br/>◦ 决定写成模板参数，CollectiveBuilder 补齐<br/>◦ nvcc 提前编译，按架构出一份<br/>• CuTe DSL（第四章）<br/>◦ 同一套 Layout、Atom、TiledMma，写在 Python 里<br/>◦ MLIR 编到 PTX，运行时 JIT<br/>• Triton（第五章）<br/>◦ 只写 block 级张量运算<br/>◦ 编译器选 layout、流水、指令<br/>• TileLang（第六章）<br/>◦ 块级写法，但显式分配 shared / fragment<br/>◦ 编译器推断布局，生成 CUDA C++<br/>• ThunderKittens（第七章）<br/>◦ C++ 头文件库，tile 是类型<br/>◦ 库排 fragment 与 swizzle，程序员排 warp 分工与流水"]
    subgraph CMP["并排与选择（第八、九章）"]
        direction TB
        C8["<b>六种写法并排（第八章）</b><br/>• 七个决定各由谁做<br/>• 谁生成 PTX、换来什么、锁定什么"]
        C9["<b>怎么选（第九章）</b><br/>• 硬件覆盖、极限性能、迭代速度<br/>• 每多一种写法的工程成本"]
        C8 -->|"七个决定各归谁清楚了，按约束选"| C9
    end
    C2 -->|"从全部手写开始"| W
    C2 -->|"从块往下全交给编译器"| W
    W -->|"五种写法放到同一张表里"| C8
    W --> C8
    W --> C8
    classDef base fill:#e3f2fd,stroke:#1565c0
    classDef way fill:#fff3e0,stroke:#b45309
    classDef cmp fill:#e8f5e9,stroke:#2e7d32
    class C2 base
    class W way
    class C8,C9 cmp
```

**说明**：

- [第二章](#二同一个-gemm-要做的七个决定)：先给出六种写法的版本与示例出处；再以[《Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM》](/tensor-core-gemm-from-mma-to-bf16-gemm.html)的 BF16 GEMM 为基准，把它拆成七个决定；CUDA C++ 七个都手写；
- [第三章](#三cutlass--cute-c把决定写成类型)：CUTLASS C++ 把每个决定变成一个类型参数，3.x 的 `CollectiveBuilder` 还能按架构自动选其中几个；
- [第四章](#四cute-dsl同一套-cute写在-python-里)：CuTe DSL 和 CuTe C++ 是同构的，程序员仍然声明每一级的线程—值布局，换掉的是语言和编译方式；
- [第五章](#五triton块级编译器接手)：Triton 只让程序员写到 block tile，下面全部交给编译器；
- [第六章](#六tilelang块级写法存储层级与流水由程序员标)：TileLang 也写到 block tile，但 shared 与寄存器 fragment 由程序员显式分配，流水深度、布局与 swizzle 可以手动指定；
- [第七章](#七thunderkittensc-里的-tile-类型)：ThunderKittens 让程序员写到 warp 持有的寄存器 tile，fragment 布局与 swizzle 由 tile 类型决定，warp 分工与同步仍是手写；
- [第八章](#八六种写法并排谁决定什么谁生成-ptx)：六种写法并排，七个决定各由谁做，谁生成 PTX，换来什么、锁定什么；
- [第九章](#九怎么选)：按硬件覆盖、极限性能、迭代速度选写法，并算上每多一种写法的工程成本。

「程序员写到哪一层」可以落在同一个 GEMM 的 tile 层级上看：

![同一个 BF16 GEMM 的 tile 层级，以及各种写法的程序员写到哪一层（A100，示意）](/img/in-post/kernel-dsl-landscape-one-gemm-six-ways-tile-levels.svg)

**说明**：

- 四层由大到小：一个 CTA 的 block tile 128 × 128，8 个 warp 各分 64 × 32，一个 warp 的份由 4 × 4 条 `mma.sync.m16n8k16` 覆盖，一条 `mma` 的 16 × 8 个 FP32 结果分散在 32 个 lane 的寄存器里，每个 lane 4 个；
- 第三层每格写的是持有它的 lane：lane 0 持有 (0, 0)、(0, 1)、(8, 0)、(8, 1) 四格，就是第四层 `c[0]` 到 `c[3]`。这是[「A、B、C 的分布」一节](/tensor-core-gemm-from-mma-to-bf16-gemm.html#1-abc-的分布)讲过的 C fragment 布局；
- **写到哪一层，下面的层就由别人决定**：Triton、TileLang 的程序员只写到第一层，编译器决定第二到第四层；ThunderKittens 写到第二层；CuTe 用 `MMA_Atom` 的线程—值布局描述第三层，再由 `partition` 算出第四层的索引；CUDA C++ 每一层都手写。

图里的这些对象在六种写法里由谁产生、活在哪里，差别最大的是「布局」与「编译产物」两样：

| 对象 | CUDA C++ / CUTLASS / ThunderKittens | CuTe DSL | Triton / TileLang |
|---|---|---|---|
| block tile 形状 | 源码里的常量或模板参数，编译期确定 | Python 里的元组，[JIT](# "tip: Just-In-Time，即时编译：第一次调用时才在本机编译成机器码，而不是在构建时编好。") 时折叠成常量 | `tl.constexpr` / Python 参数，JIT 时确定 |
| 线程—元素布局 | CUDA：手写索引公式<br/>CUTLASS：`TiledMma` / `TiledCopy` 类型<br/>ThunderKittens：tile 类型内置 | `make_tiled_mma`、`make_tiled_copy_tv` 返回的对象 | 编译器的 layout 推断结果（Triton 的 `#blocked` / `#mma`，TileLang 的 fragment layout） |
| shared memory 布局与 swizzle | CUDA：`swz()` 手写<br/>CUTLASS / ThunderKittens：类型决定 | `make_composed_layout(make_swizzle(…), …)` | 编译器选；TileLang 可用 `T.annotate_layout` 指定 |
| 编译产物 | 构建时 `nvcc` 生成，嵌在 `.so` 里的 fatbin | 首次调用时 JIT 生成，`cute.compile` 返回可调用对象 | 首次调用时 JIT 生成，缓存在磁盘 |

Table: 同一个 GEMM 里的几样对象在各种写法中由谁产生、何时确定

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 同一个 GEMM 要做的七个决定 | 范围与六种写法的版本、七个决定、CUDA C++ 的写法 |
| 三 | CUTLASS / CuTe C++ | 决定写成类型、`CollectiveBuilder`、提前编译 |
| 四 | CuTe DSL | Atom 与 TiledMma、主循环、两阶段编译、vLLM 里的 FlashAttention 4 |
| 五 | Triton | 块级张量代码、编译器接手的部分、编译路径 |
| 六 | TileLang | `T.Kernel`、`alloc_shared` / `alloc_fragment`、`T.Pipelined`、布局推断、vLLM 的 mHC |
| 七 | ThunderKittens | 共享 tile 与寄存器 tile、`warp::mma_AB`、Hopper 上的生产者—消费者模板 |
| 八 | 六种写法并排 | 七个决定由谁做、谁生成 PTX、换来与锁定 |
| 九 | 怎么选 | 决策树、每多一种写法的成本 |
| 十 | 本文小结 |  |
| 十一 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、同一个 GEMM 要做的七个决定

### 1. 范围与版本

六种写法都只看 NVIDIA 上的 BF16 / FP16 GEMM，硬件基线仍是 A100（sm_80），Hopper / Blackwell 的特性随文标注。版本如下，均为 2026-05-20 之前发布的：

| 写法 | 版本 | 本文引用的示例 |
|---|---|---|
| CUDA C++ | CUDA 12.x | [《Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM》](/tensor-core-gemm-from-mma-to-bf16-gemm.html)的 BF16 `mma.sync` GEMM |
| CUTLASS / CuTe C++ | CUTLASS v4.5.1（2026-05-18）；vLLM v0.20.0 钉 v4.4.2 | `examples/48_hopper_warp_specialized_gemm` |
| CuTe DSL | `nvidia-cutlass-dsl` 4.5.1（PyPI，2026-05-15），源码与示例在 CUTLASS v4.5.1 | `examples/python/CuTeDSL/cute/ampere/kernel/dense_gemm/tensorop_gemm.py` |
| Triton | 3.x | [《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)的 `matmul_kernel` |
| TileLang | v0.1.9（PyPI，2026-04-22）；vLLM v0.20.0 钉同一版本 | `examples/gemm/example_gemm.py` |
| ThunderKittens | 仓库没有 tag，取 2026-05-11 的 commit `41f4c2a` | `kernels/gemm/educational_h100/level_04.cu` |

Table: 本文六种写法的版本与示例出处

### 2. 七个决定与 CUDA C++ 的写法

[《Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM》的「实践：BF16 GEMM」一章](/tensor-core-gemm-from-mma-to-bf16-gemm.html#六实践bf16-gemm)手写了一个 BF16 GEMM：block tile 128 × 128 × 32，8 个 warp 按 2 × 4 排布，3 级 `cp.async` 流水，`ldmatrix` 装 fragment，`mma.sync.m16n8k16` 累加。把这个 kernel 拆开，写它的人做了七个决定：

| 决定 | 在手写 kernel 里的样子 | 讲它的地方 |
|---|---|---|
| ① block tile 形状 | `BM = BN = 128`、`BK = 32`，grid = (N/128, M/128) | [《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html) |
| ② 线程 ↔ 元素映射 | `warp_m`、`warp_n`、`a_row`、`a_col` 等索引公式 | [《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html) |
| ③ global → shared 搬运 | `cp.async` 每线程 16 字节，相邻线程读相邻地址 | [《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html) |
| ④ shared 布局与 swizzle | `swz(row, col)`：`chunk ^= (row >> 1) & 3` | [《按行归约（上）——共享内存与 reduction》](/row-wise-reduction-shared-memory.html#6-错开-bankpadding-与-swizzle) |
| ⑤ shared → 寄存器 fragment | 每个 k16 步 6 条 `ldmatrix.x4` | [《Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM》](/tensor-core-gemm-from-mma-to-bf16-gemm.html#四ldmatrix从共享内存装成-fragment) |
| ⑥ mma 指令与 warp 排布 | `mma.sync.m16n8k16`，每 warp 4 × 4 条 | [《Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM》](/tensor-core-gemm-from-mma-to-bf16-gemm.html#1-一条指令算一个小矩阵乘) |
| ⑦ 流水深度与同步 | 3 stage，`cp.async.wait_group 1` + `__syncthreads()` | [《Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM》](/tensor-core-gemm-from-mma-to-bf16-gemm.html#六实践bf16-gemm) |

Table: 一个 BF16 Tensor Core GEMM 要做的七个决定

**CUDA C++ 七个决定全部手写。**主循环里一个 k16 步是这样：

```cpp title="手写 BF16 GEMM 的一个 k16 步（《Tensor Core、CUTLASS 与 CuTe》第四章，节选）"
for (int ks = 0; ks < BK; ks += 16) {
  uint32_t af[MT][4];
  uint32_t bf[NT][2];
  for (int i = 0; i < MT; ++i) {
    // !ref idx
    int row = warp_m * WM + i * 16 + a_row;
    // !ref ldm +1
    ldmatrix_x4(af[i][0], af[i][1], af[i][2], af[i][3],
                sA + swz(row, ks + a_col));
  }
  for (int j = 0; j < NT; j += 2) {
    int row = warp_n * WN + j * 8 + b_row;
    ldmatrix_x4(bf[j][0], bf[j][1], bf[j + 1][0], bf[j + 1][1],
                sB + swz(row, ks + b_col));
  }
  for (int i = 0; i < MT; ++i)
    for (int j = 0; j < NT; ++j)
      // !ref mma
      mma_bf16_16816(acc[i][j], af[i], bf[j]);
}
```

**说明**：

- [每个线程自己算地址](#idx)：`warp_m * WM + i * 16 + a_row` 是决定 ②，`a_row = lane & 15` 这样的公式来自 `ldmatrix` 对 32 个 lane 的地址约定；
- [`ldmatrix_x4` 的地址经过 `swz()`](#ldm)：决定 ④ 与 ⑤ 写在同一行，swizzle 公式改了，`ldmatrix` 读到的就是错的数；
- [`mma_bf16_16816`](#mma) 是内联 PTX 的包装，决定 ⑥；
- 外层还有决定 ⑦ 的 `cp_async_wait` / `__syncthreads()` / 预取下一个 tile，以及决定 ③ 的 `load_tile`。整个 kernel 不算空行和注释约 150 行。

**换来**：每一个决定都可以按硬件调到最好，Hopper 的 TMA、`wgmma`、warp 特化都能直接用上。**锁定**：七个决定互相咬合，改 tile 形状要同时改索引公式、swizzle、`ldmatrix` 的次数与流水的 shared 用量；换一代硬件（`mma.sync` → `wgmma` → Blackwell 的 `tcgen05`）几乎要重写。下面五种写法，都是在拿掉这七个决定中的一部分。

## 三、CUTLASS / CuTe C++：把决定写成类型

[《Tensor Core GEMM（下）——Hopper 与 CUTLASS》的「CUTLASS：把每个决定变成参数」一章](/tensor-core-gemm-hopper-and-cutlass.html#八cutlass把每个决定变成参数)讲过 CUTLASS 3.x 的分层：`device` → `kernel` → `collective` → `TiledMma` / `TiledCopy` → CuTe 的 `Layout`。七个决定在这里都变成了类型参数，`CollectiveBuilder` 还能按目标架构替程序员选其中几个：

```cpp title="examples/48_hopper_warp_specialized_gemm：用 CollectiveBuilder 组装一个 Hopper GEMM（CUTLASS v4.5.1，节选）"
using ArchTag        = cutlass::arch::Sm90;
using OperatorClass  = cutlass::arch::OpClassTensorOp;
// !ref tile
using TileShape      = Shape<_128,_128,_32>;
using ClusterShape   = Shape<_4,_2,_1>;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass,
    ElementA, LayoutA, AlignmentA,
    ElementB, LayoutB, AlignmentB,
    ElementAccumulator,
    TileShape, ClusterShape,
    // !ref stage +1
    cutlass::gemm::collective::StageCountAutoCarveout<
      static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    // !ref sched
    cutlass::gemm::collective::KernelScheduleAuto
  >::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int,int,int>, CollectiveMainloop, CollectiveEpilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
```

**说明**：

- [`TileShape`](#tile) 是决定 ①，程序员给；`ClusterShape` 是 Hopper 的线程块集群（thread block cluster），同一集群的几个 CTA 可以共用一次 TMA 多播；
- [`StageCountAutoCarveout`](#stage) 让 Builder 用「shared 总量减去 epilogue 占用」算出最多能放几级流水，决定 ⑦ 交给了模板；
- [`KernelScheduleAuto`](#sched) 按架构选 kernel 调度方式（Hopper 上是 TMA + warp 特化），决定 ③、⑤、⑥ 也随之由 Builder 选定：TMA 搬运、`wgmma` 直接从 shared 读操作数、swizzle 与之匹配；
- 程序员仍然可以不用 Builder，自己写 `TiledMma` 与 `TiledCopy`，每个决定逐一指定。vLLM v0.20.0 的 scaled GEMM（`csrc/libtorch_stable/quantization/w8a8/cutlass/`）就是按 sm75、sm80、sm89、sm90、sm100、sm120 分文件各写一组配置。

**编译路径**：模板在构建时由 `nvcc` 实例化，生成 PTX 再由 `ptxas` 汇编成 SASS，打进 `.so` 的 fatbin。Hopper 的 `wgmma`、TMA 要求 `sm_90a` 这类带 `a` 后缀的架构专属目标，换到 Blackwell 不能运行，要按 `sm_100a` 再编一份。

**换来**：新硬件特性最早在这里可用，性能是 cuBLAS 一级；七个决定都可以显式控制。**锁定**：C++ 模板元编程，编译慢、报错长，能改它的人少；每个架构一组实例，构建时间和 wheel 体积随架构列表增长。

## 四、CuTe DSL：同一套 CuTe，写在 Python 里

CuTe DSL 的文档（CUTLASS v4.5.1 `media/docs/pythonDSL/faqs.rst`）把它和 C++ 的关系写得很直接：编程模型与 CuTe C++ **同构**，Layout、Tensor、Atom、`TiledMma`、`TiledCopy` 都是同一套概念；支持 Ampere（SM80）起的所有 NVIDIA 架构。换掉的是两样东西：语言从 C++ 模板换成 Python，编译从构建时换成运行时 JIT。

### 1. 七个决定变成 Python 对象

CUTLASS v4.5.1 的 `tensorop_gemm.py` 是一个 Ampere 的 FP16 / BF16 GEMM：block tile `(128, 128, 32)`、3 级流水、`mma` 形状 `(16, 8, 16)`，warp 排布 `atom_layout_mnk` 由命令行给，示例用 `(2, 2, 1)`，即 4 个 warp、128 个线程。host 侧先把各级的搬运与计算构造成对象：

```python title="tensorop_gemm.py：TensorOpGemm.__call__ 里构造 Copy Atom 与 TiledMma（CUTLASS v4.5.1，节选）"
# !ref g2s +6
atom_async_copy = cute.make_copy_atom(
    cute.nvgpu.cpasync.CopyG2SOp(
        cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL
    ),
    mA.element_type,
    num_bits_per_copy=ab_copy_bits,
)
tiled_copy_A = self._make_gmem_tiled_copy_AB(
    atom_async_copy, mA.element_type, self.a_major_mode, ab_copy_bits
)
# !ref mma +2
op = cute.nvgpu.warp.MmaF16BF16Op(
    self.ab_dtype, self.acc_dtype, self.mma_inst_shape
)
# !ref tiled +1
tC = cute.make_layout(self.atom_layout_mnk)
tiled_mma = cute.make_tiled_mma(op, tC, permutation_mnk=permutation_mnk)
```

```python title="tensorop_gemm.py：_make_smem_layout_AB 里的 swizzle（CUTLASS v4.5.1，节选）"
swizzle_bits = int(math.log2(major_mode_size * dtype.width // copy_bits))
swizzle_bits = min(swizzle_bits, 3)
# !ref swz +4
layout_atom = cute.make_composed_layout(
    cute.make_swizzle(swizzle_bits, 3, 3),
    0,
    layout_atom_outer,
)
layout = cute.tile_to_shape(layout_atom, smem_tiler, (0, 1, 2))
```

**说明**：

- [`CopyG2SOp` 是 `cp.async` 的 Copy Atom](#g2s)，`num_bits_per_copy=128` 就是每线程 16 字节，决定 ③；`_make_gmem_tiled_copy_AB` 再用线程布局和值布局把它平铺成整个 block 的拷贝；
- [`MmaF16BF16Op` 是 `mma.sync.m16n8k16` 的 MMA Atom](#mma)，决定 ⑥；
- [`make_tiled_mma` 按 `atom_layout_mnk` 把 Atom 平铺到几个 warp 上](#tiled)，决定 ② 的 warp 一级；
- [swizzle 是一个和 Layout 组合的函数](#swz)：`make_swizzle(3, 3, 3)` 与 C++ 的 `Swizzle<3,3,3>` 相同，决定 ④。它不写成 `swz()` 那样的地址公式，而是和 Layout 组合在一起，后面所有按这个 Layout 的读写都自动经过它。

决定 ⑤ 在 kernel 里用 `LdMatrix8x8x16bOp` 构造 Copy Atom，再用 `make_tiled_copy_A(atom, tiled_mma)` 让它的输出布局正好对上 `tiled_mma` 要的 A fragment，这是 CuTe 替程序员做的匹配：手写 kernel 里 `a_row = lane & 15` 这样的公式，在这里由 Atom 的线程—值布局推出来。

### 2. 主循环：流水仍是手写的

决定 ⑦ 没有交出去。kernel 的主循环和手写版本一一对应：

```python title="tensorop_gemm.py：kernel 的主循环（CUTLASS v4.5.1，节选，省略了下一个 tile 的 global → shared 预取）"
for k_tile in range(k_tile_count):
    for k_block in cutlass.range(num_k_block, unroll_full=True):
        if k_block == num_k_block - 1:
            tCsA_p = tCsA_copy_view[None, None, None, smem_pipe_read]
            tCsB_p = tCsB_copy_view[None, None, None, smem_pipe_read]
            # !ref wait +1
            cute.arch.cp_async_wait_group(num_smem_stages - 2)
            cute.arch.sync_threads()
        k_block_next = (k_block + 1) % num_k_block
        # !ref s2r +4
        cute.copy(tiled_copy_s2r_A, tCsA_p[None, None, k_block_next],
                  tCrA_copy_view[None, None, k_block_next])
        cute.copy(tiled_copy_s2r_B, tCsB_p[None, None, k_block_next],
                  tCrB_copy_view[None, None, k_block_next])
        # ...
        # !ref gemm +2
        cute.gemm(tiled_mma, tCrC, tCrA[None, None, k_block],
                  tCrB[None, None, k_block], tCrC)
```

**说明**：

- [`cp_async_wait_group(num_smem_stages - 2)` 与 `sync_threads()`](#wait) 就是手写版的 `cp_async_wait<STAGES - 2>()` 与 `__syncthreads()`：流水的深度、何时等待、何时预取都是程序员写的；
- [`cute.copy` 用 `ldmatrix` 把下一个 k-block 装进寄存器](#s2r)：寄存器这一级也做了双缓冲，装 `k_block + 1` 的同时算 `k_block`；
- [`cute.gemm`](#gemm) 一次调用展开成这个线程该发的全部 `mma`；它不需要知道 fragment 的具体布局，`tCrA`、`tCrB`、`tCrC` 是 `tiled_mma.get_slice(tidx).partition_*` 切出来的本线程的份。

这个文件的 `TensorOpGemm` 类不算空行和注释有 527 行，比手写 CUDA 长：它多处理了 K 不能整除时的谓词、block 的光栅化顺序（提高 L2 命中）和经 shared 中转的 epilogue。**CuTe DSL 省掉的不是代码量，而是索引公式和 C++ 模板**。

### 3. 编译：Python 跑两遍

`@cute.jit` / `@cute.kernel` 装饰的函数不是普通 Python。文档 `cute_dsl_general/dsl_code_generation.rst` 把编译分成三个阶段：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：CuTe DSL 从 Python 函数到 GPU 机器码的三个阶段
flowchart TB
    SRC["<b>@cute.kernel 装饰的 Python 函数</b><br/>• for / if 是 kernel 的控制流<br/>• cute.copy、cute.gemm 是张量操作"]
    PRE["<b>pre-staging：改写 AST</b><br/>• for、while、if 改写成回调<br/>• 控制流结构完整保留，不会被展开"]
    META["<b>meta-stage：用代理参数执行一遍</b><br/>• 回调发出结构化的循环与分支<br/>• 张量操作被追踪成 IR<br/>• Constexpr 在这里折叠成常量"]
    OBJ["<b>object-stage：编译后端</b><br/>• 逐级下降到硬件相关的 MLIR<br/>• 生成 PTX，再汇编成 SASS"]
    RUN["<b>运行时</b><br/>• 加载编好的 kernel 并启动<br/>• cute.printf 在 GPU 上打印"]
    SRC --> PRE --> META --> OBJ --> RUN
```

**说明**：

- 控制流靠改写 [AST](# "tip: Abstract Syntax Tree，抽象语法树：Python 把源码解析成的树形结构。") 捕获，算术靠执行时追踪：只用追踪会把循环展开、把没走到的分支丢掉，只用 AST 改写又要理解全部 Python 语义；
- **同一份 Python 跑两次**：一次在 host 上生成 kernel，此时 `print()` 打印的是代理对象；一次是编好的 kernel 在 GPU 上跑，此时要用 `cute.printf()`；
- 编译后端是 [MLIR](# "tip: Multi-Level Intermediate Representation，LLVM 项目里的编译器基础设施，允许定义多层方言（dialect）并逐层下降。CuTe DSL 定义了 cute、cute_nvgpu 等方言。") 方言 `cute`、`cute_nvgpu` 逐级下降，FAQ 写明它编到 PTX、再用 `ptxas` 出 SASS，不需要 `nvcc` 或 [NVRTC](# "tip: NVIDIA Runtime Compilation，运行时把 CUDA C++ 源码编译成 PTX 的库。")。编译器随 wheel 发布，许可是 NVIDIA 的 [EULA](# "tip: End User License Agreement，最终用户许可协议。这里指 CuTe DSL 编译器组件的专有许可，与 BSD 许可的示例代码不同。")；GitHub 上的 Python 前端与示例是 BSD-3 许可，FAQ 说仓库代码主要用于提 issue 与 PR，推荐直接用 wheel。

### 4. 在 vLLM 里：FlashAttention 4

vLLM v0.20.0 的 `requirements/cuda.txt` 写着 `nvidia-cutlass-dsl>=4.4.2` 与 `quack-kernels>=0.3.3`，注释是「QuACK and Cutlass DSL for FA4 (cute-DSL implementation)」。FA4 的 Python 源码在构建时从 flash-attention 仓库拷进 `vllm/vllm_flash_attn/cute/`，`flash_attn_interface.py` 的 `_is_fa4_supported()` 只在 compute capability 9.x、10.x、11.x 上返回真；head size 超过 256 时，Hopper 上的 FlashAttention 后端会从 FA3 换成 FA4。

**换来**：CuTe C++ 的全部表达力，加上 Python 的迭代速度：不用等几分钟的模板编译，也不用读几百行的模板报错。**锁定**：只在 NVIDIA；编译器闭源、随 wheel 版本走，FAQ 写明 beta 期间 DSL 本身可能有不兼容的改动；首次调用要 JIT，捕获 CUDA Graph 之前要预热；七个决定里的流水与 warp 分工仍要自己写，门槛和 CuTe C++ 一样高。

## 五、Triton：块级，编译器接手

[《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)用 Triton 写过同一个 GEMM。程序员只写一个 program（对应一个 CTA）处理哪块数据：

```python title="Triton matmul 的 K 循环（《Triton——块级编程与编译器的边界》第三章，节选）"
acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
for k in range(0, tl.cdiv(K, BLOCK_K)):
    k_remaining = K - k * BLOCK_K
    a = tl.load(a_ptrs, mask=offs_k[None, :] < k_remaining, other=0.0)
    b = tl.load(b_ptrs, mask=offs_k[:, None] < k_remaining, other=0.0)
    acc = tl.dot(a, b, acc)
    a_ptrs += BLOCK_K * stride_ak
    b_ptrs += BLOCK_K * stride_bk
```

七个决定里，程序员给的只有三个数：决定 ① 的 `BLOCK_M / N / K`、决定 ⑥ 里的 warp 数 `num_warps`、决定 ⑦ 的 `num_stages`，而且可以交给 `@triton.autotune` 去搜。其余四个由编译器在 TTGIR 这一层决定：`#blocked` layout 定线程映射与向量化，`#shared` 定 swizzle，`#dot_op` 让编译器插 `ldmatrix`，`#mma` 定 `mma` 指令。

**编译路径**：Python AST → TTIR → TTGIR → LLVM IR → PTX → `ptxas` 出 cubin，首次调用时 JIT，结果按源码 hash 与特化参数缓存在 `~/.triton/cache/`。AMD 的后端在同一个仓库里，同一份源码换一个 target 就编到 AMD GPU。

**换来**：30 到 60 行写一个 GEMM，Inductor 也生成它，一个人能写一批融合 kernel；NVIDIA 与 AMD 两家硬件。**锁定**：程序员摸不到 warp 分工、寄存器布局与任意 PTX，Hopper 上的 warp 特化和 ping-pong 调度要靠编译器 pass；极限性能和行为随 Triton 版本变化；分块参数要按 GPU 型号调（vLLM 的 `fused_moe` 带一批按型号调好的 JSON 配置）。

## 六、TileLang：块级写法，存储层级与流水由程序员标

TileLang 和 Triton 一样以 block 为单位写，但多暴露了几样东西：block 里有多少个线程、一块数据放在 shared 还是寄存器、流水有几级，都写在源码里。TileLang v0.1.9 的 `example_gemm.py` 是同一个 GEMM：

```python title="examples/gemm/example_gemm.py（TileLang v0.1.9，节选）"
@tilelang.jit(out_idx=[-1])
def matmul(M, N, K, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32):
    @T.prim_func
    def gemm(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        # !ref kernel
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            # !ref alloc +2
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            T.clear(C_local)
            # !ref pipe
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                # !ref copy +1
                T.copy(A[by * block_M, k * block_K], A_shared)
                T.copy(B[k * block_K, bx * block_N], B_shared)
                # !ref gemm
                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * block_M, bx * block_N])

    return gemm
```

**说明**：

- [`T.Kernel` 给出 grid 和每个 block 的线程数](#kernel)：grid 是 `(N / block_N, M / block_M)`，`threads=128` 是 4 个 warp。Triton 的 `num_warps` 是一个旋钮，这里线程数是 kernel 的一部分；
- [`alloc_shared` 与 `alloc_fragment`](#alloc) 显式指定存储层级：A、B 的 tile 放 shared，累加器 `C_local` 放寄存器 fragment。`C_local` 在源码里是整块 `(block_M, block_N)`，每个线程实际持有其中哪些元素由编译器的布局推断决定；
- [`T.Pipelined(…, num_stages=3)`](#pipe) 标出这个循环要做 3 级流水，编译器负责把 `T.copy` 变成异步拷贝、插入等待；
- [`T.copy` 是块级拷贝](#copy)：给出起点坐标，形状取目标 buffer 的形状，越界部分由编译器加谓词；
- [`T.gemm`](#gemm) 是块级矩阵乘：操作数在 shared、累加器在 fragment，A100 上展开成 `ldmatrix` + `mma`。

这 18 行（不算空行）对应七个决定：程序员给 ①（`block_M` 等）、⑥ 里的线程数、⑦ 的流水级数，并且显式决定了每块数据放哪一级存储；②、③、④、⑤ 和 `mma` 的选择交给编译器。

### 1. 编译器替程序员推出布局

TileLang 的编译流水线（`tilelang/engine/phase.py` 的 `LowerAndLegalize`）里，和七个决定相关的几个 pass 依次是：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：TileLang v0.1.9 把块级 GEMM 下降成 CUDA C++ 的几个关键 pass
flowchart TB
    TIR["<b>块级 TIR</b><br/>• T.copy、T.gemm、T.Parallel 是 tile 算子<br/>• buffer 带 shared.dyn / local.fragment 作用域"]
    PP["<b>PipelinePlanning、InjectSoftwarePipeline</b><br/>• 按 num_stages 给循环体分 stage<br/>• 多开几份 shared buffer 轮转"]
    LI["<b>LayoutInference</b><br/>• 从 T.gemm 推出 fragment 与 shared 的布局<br/>• 再传播到读写同一 buffer 的 T.copy、T.Parallel"]
    LT["<b>LowerTileOp</b><br/>• T.gemm 下降成 ldmatrix + mma 宏<br/>• T.copy 下降成向量化的 cp.async 或普通读写"]
    CG["<b>codegen_cuda</b><br/>• 生成 CUDA C++，模板头文件引用 CuTe<br/>• nvcc 或 NVRTC 编到 PTX、cubin"]
    TIR --> PP --> LI --> LT --> CG
```

**说明**：

- **LayoutInference 是 TileLang 的核心**：`T.gemm` 在 A100 上由 `tilelang/tileop/gemm/gemm_mma.py` 的 `GemmMMA` 处理，它的 `infer_layout` 给 A、B 的 shared buffer 和 C 的 fragment 各返回一个布局（`make_mma_load_layout`、`make_mma_store_layout`），然后这个布局沿着数据流传给其他读写同一 buffer 的语句。程序员写 `C_local[i, j]`，编译器知道第 `(i, j)` 个元素在哪个线程的第几个寄存器里；
- 推出来的布局不满意，可以用 `T.annotate_layout({A_shared: make_swizzled_layout(A_shared)})` 手动指定 shared 的 swizzle，用 `T.use_swizzle(panel_size=10)` 调整 block 的光栅化顺序以提高 L2 命中，二者都出现在 v0.1.9 的 `example_gemm_intrinsics.py` 里；
- 同一个仓库还允许往下写：`example_gemm_intrinsics.py` 用 `mma_emitter.ldmatrix_a`、`mma_emitter.mma` 逐条发指令，`T.get_thread_binding()` 拿到线程号。**TileLang 的程序员可以从 block 级一直写到线程级**，Triton 不行；
- 生成的是 CUDA C++ 源码而不是直接生成 PTX，`kernel.get_kernel_source()` 可以打印出来；它 `#include` 的模板头文件（`src/tl_templates/cuda/`）里用到 CuTe 的 `mma_atom` 等组件。同一个前端还有 HIP（AMD）、Metal 与 CuTe DSL 后端，昇腾的 AscendC 后端在单独的 `tilelang-ascend` 仓库。

### 2. 在 vLLM 里：DeepSeek V4 的 mHC

mHC（Manifold-Constrained Hyper-Connections，流形约束的超连接）是 DeepSeek V4 用来替代残差连接的结构。普通残差只有一条残差流，每个子层做 `x ← x + F(x)`；超连接把它扩成 `hc_mult` 条并行的流：`deepseek_v4.py` 把 embedding 复制 `hc_mult` 份，隐状态的形状是 `(tokens, hc_mult, hidden)`。每个子层（attention、FFN）前后各有一步按 token 计算的混合：

- **前一步 `mhc_pre`**：从这个 token 的各条流算出三组权重。`pre` 有 `hc_mult` 个，把几条流加权合成子层的一个输入；`post` 有 `hc_mult` 个，决定子层输出分给各条流多少；`comb` 是 `hc_mult × hc_mult` 的流间混合矩阵，用 Sinkhorn 迭代（轮流把行和、列和归一）压成行和、列和都约为 1 的双随机矩阵，名字里的「流形约束」指的就是这一步；
- **后一步 `mhc_post`**：新的第 `o` 条流 = `post[o]` × 子层输出 + $$\sum_i$$ `comb[i, o]` × 旧的第 `i` 条流。

只有一条流、三组权重都取 1 时，它就是普通残差。两步都是逐 token 的小计算，步骤多、每步数据少，适合各融成一个 kernel。vLLM v0.20.0 的 `vllm/model_executor/layers/mhc.py` 用 TileLang 写了这两个融合 kernel，`deepseek_v4.py` 在 CUDA 平台上导入它：

```python title="vllm/model_executor/layers/mhc.py：mhc_pre_big_fuse_tilelang（vLLM v0.20.0，节选）"
@tilelang.jit(
    pass_configs={
        # !ref cfg +2
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,
    },
)
def mhc_pre_big_fuse_tilelang(gemm_out_mul, gemm_out_sqrsum, hc_scale, ...):
    num_tokens = T.dynamic("num_tokens")
    # ...
    # !ref k
    with T.Kernel(num_tokens, threads=96) as i:
        rms = T.alloc_fragment(1, T.float32)
        mixes = T.alloc_fragment(hc_mult3, T.float32)
        # ...
        mixes_shared = T.alloc_shared(hc_mult3, T.float32)
        T.copy(mixes, mixes_shared)
        # !ref tid
        if T.get_thread_binding() < 32:
            # sinkhorn 归一化：T.reduce_max、T.reduce_sum 与 T.Parallel 循环
            ...
```

**说明**：

- [`pass_configs` 关掉了自动 warp 特化与 TMA 下降](#cfg)：这是一个逐 token 的小 kernel，不需要 Hopper 的那套流水；
- [一个 block 处理一个 token、96 个线程](#k)，grid 的大小 `num_tokens` 是运行时的动态值；
- [`T.get_thread_binding() < 32`](#tid) 让第一个 warp 单独做 sinkhorn 归一化：块级写法里直接下到线程号，这是 TileLang 和 Triton 的一个区别。

**换来**：块级写法的简洁，加上存储层级、流水与布局的显式控制；多后端。**锁定**：版本变化快（vLLM v0.20.0 钉死 `tilelang==0.1.9`）；首次编译要调用 `nvcc` 或 NVRTC，比 Triton 慢；生态和调试工具比 Triton 小。

## 七、ThunderKittens：C++ 里的 tile 类型

ThunderKittens 走的是另一个方向：不做编译器，也不做模板元编程，而是一个 CUDA C++ 头文件库，把「一块数据」做成类型。它的 README 说现代 GPU 适合处理较小的 tile，所以 tile 至少是 16 × 16。仓库的 `kernels/gemm/educational_h100/` 从 level 01 到 level 08 一步步把 GEMM 推到 H100 的写法，level 04 是用 tile 类型和 Tensor Core 的第一版：

```cpp title="kernels/gemm/educational_h100/level_04.cu：kernel 主体（ThunderKittens 41f4c2a，节选）"
static constexpr int BLOCK_SIZE = 32;
struct matmul_globals {
    using sub_tile = st_bf<BLOCK_SIZE,BLOCK_SIZE>;
    // !ref gl
    using tile_gl =  gl<bf16,  1, 1, -1, -1, sub_tile>;
    tile_gl A;
    tile_gl B;
    tile_gl C;
    int N;
};

__global__ void kernel(const __grid_constant__ matmul_globals g) {
    extern __shared__ alignment_dummy __shm[];
    shared_allocator al((int*)&__shm[0]);
    // !ref st +1
    st_bf<BLOCK_SIZE,BLOCK_SIZE> &As = al.allocate<st_bf<BLOCK_SIZE,BLOCK_SIZE>>();
    st_bf<BLOCK_SIZE,BLOCK_SIZE> &Bs = al.allocate<st_bf<BLOCK_SIZE,BLOCK_SIZE>>();
    // !ref rt +3
    rt_bf<BLOCK_SIZE,BLOCK_SIZE> A_reg;
    rt_bf<BLOCK_SIZE,BLOCK_SIZE> B_reg;
    rt_bf<BLOCK_SIZE,BLOCK_SIZE,ducks::rt_layout::col> B_reg_col;
    rt_fl<BLOCK_SIZE,BLOCK_SIZE> C_accum;

    int col = blockIdx.x;
    int row = blockIdx.y;

    kittens::warp::zero(C_accum);
    int num_tiles = (g.N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    for (int tile = 0; tile < num_tiles; ++tile) {
        // !ref g2s +1
        kittens::warp::load(As, g.A, {0, 0, row, tile});
        kittens::warp::load(Bs, g.B, {0, 0, tile, col});
        __syncthreads();
        // !ref s2r +2
        kittens::warp::load(A_reg, As);
        kittens::warp::load(B_reg, Bs);
        kittens::warp::swap_layout(B_reg_col, B_reg);
        __syncthreads();
        // !ref mma
        kittens::warp::mma_AB(C_accum, A_reg, B_reg_col, C_accum);
        __syncthreads();
    }
    kittens::warp::store(g.C, C_accum, {0, 0, row, col});
}
```

**说明**：

- [`gl<bf16, 1, 1, -1, -1, sub_tile>`](#gl) 是 global memory 里一个四维张量的描述，`-1` 表示运行时才知道的维度，最后一个参数说明按什么 tile 来切它；
- [`st_bf<32, 32>` 是 shared tile](#st)，类型本身决定了 shared 里的布局与 swizzle，决定 ④ 由库做；
- [`rt_bf` / `rt_fl` 是寄存器 tile](#rt)，归一个 warp 所有，每个线程持有哪些元素也由类型决定（`ducks::rt_layout::col` 是列主序的变体），决定 ② 的线程一级与决定 ⑤ 由库做；
- [`warp::load(As, g.A, {…})`](#g2s) 按 tile 坐标从 global 搬进 shared，[`warp::load(A_reg, As)`](#s2r) 从 shared 搬进寄存器，[`warp::mma_AB`](#mma) 让整个 warp 对两个寄存器 tile 做矩阵乘加，展开成一串 `mma` 指令；
- `__syncthreads()`、grid 怎么分、几个 warp 怎么分工，仍是程序员手写的 CUDA。这个 level 只有一个 warp、没有流水，不算空行和注释 61 行。

level 05 换成 Hopper 的 `wgmma`（`warpgroup::mma_AB`），level 06 加上 TMA 与双缓冲，level 08 用多个消费者 warpgroup。README 里的完整 H100 GEMM 用 `prototype::lcf` 的 load-compute-finish 模板：一个生产者 warpgroup 用 `tma::load_async` 搬数据、`warpgroup::decrease_registers<40>()` 把寄存器让出来，消费者 warpgroup `increase_registers<232>()` 后做 `warpgroup::mma_AB`。**warp 特化的结构由模板给出，每个角色做什么由程序员填**。

**编译路径**：就是 CUDA C++，`nvcc` 提前编译；需要库里没有的东西，直接在同一个文件里写 CUDA。**换来**：Hopper / Blackwell 的 TMA、`wgmma`、`tcgen05` 用很少的代码就能用上，tile 级原语读起来接近伪代码；没有新语言要学。**锁定**：只在 NVIDIA（AMD 版是单独的 HipKittens 项目）；README 写明 2.0（2026-01）起不再积极支持 Ampere；不是一个 Python 包，每个 kernel 单独编译；vLLM v0.20.0 里没有用到它。

## 八、六种写法并排：谁决定什么、谁生成 PTX

### 1. 七个决定由谁做

把第二章的七个决定逐个放进六种写法：

| 决定 | CUDA C++ | CUTLASS C++ | CuTe DSL | Triton | TileLang | ThunderKittens |
|---|---|---|---|---|---|---|
| ① block tile 形状 | 手写常量 | 参数：`TileShape` | 参数：`cta_tiler` | 参数：`BLOCK_M` 等，可 autotune | 参数：`block_M` 等 | 参数：tile 类型的尺寸 |
| ② 线程 ↔ 元素映射 | 手写索引公式 | Builder 选 `TiledMma` | 声明：线程布局、`partition` | 编译器：`#blocked` / `#mma` | 编译器：LayoutInference | 库：tile 类型内置 |
| ③ global → shared 搬运 | 手写 `cp.async` | Builder 选 | 声明：`CopyG2SOp` Atom | 编译器 | 编译器：`T.copy` 下降 | 库：`warp::load`、`tma::load_async` |
| ④ shared 布局与 swizzle | 手写 `swz()` | Builder 选 | 声明：`make_swizzle` | 编译器：`#shared` | 编译器，可 `T.annotate_layout` | 库：shared tile 类型 |
| ⑤ shared → 寄存器 fragment | 手写 `ldmatrix` | Builder 选 | 声明：`LdMatrix` Atom | 编译器：`#dot_op` | 编译器：`GemmMMA` | 库：`warp::load(rt, st)` |
| ⑥ mma 指令与 warp 排布 | 手写 `mma.sync`，手排 warp | Builder 选 | 声明：MMA Atom + `atom_layout` | 编译器；`num_warps` 是参数 | 编译器；`threads` 是参数 | 库：`mma_AB`；warp 分工手写 |
| ⑦ 流水深度与同步 | 手写 | Builder：`StageCountAuto` | 手写 `cp_async_wait_group` | 参数：`num_stages` | 参数：`T.Pipelined` | 手写，或用 LCF 模板 |

Table: 一个 GEMM 的七个决定在六种写法里由谁做

**说明**：

- 「手写」是程序员写出具体的代码；「声明」是程序员说用哪个 Atom、哪种布局，具体到每个线程的索引由库推出；「参数」是程序员给一个数；「编译器」「库」「Builder」是程序员不碰；
- **CuTe DSL 和 CuTe C++ 的程序员做同样多的决定**，差别在语言与编译方式，不在抽象层次；
- **Triton 与 TileLang 都写到 block tile**，差别在 TileLang 把存储层级和线程数显式写进源码，必要时还能下到线程级；
- ThunderKittens 把 ②、④、⑤ 封进 tile 类型，⑦ 与 warp 分工留给程序员，正好和 Triton 相反：Triton 把流水做成参数、把线程映射交给编译器。

### 2. 谁生成 PTX

六种写法最后都要变成 PTX，再由 `ptxas` 汇编成 SASS，区别在中间经过什么、什么时候编：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：六种写法各自从源码到 PTX 的编译路径
flowchart TB
    subgraph AOT["构建时编译（nvcc）"]
        direction TB
        CU["<b>CUDA C++</b><br/>• .cu 源码"]
        CT["<b>CUTLASS / CuTe C++</b><br/>• 模板在 nvcc 里实例化"]
        TK["<b>ThunderKittens</b><br/>• 头文件库，就是 .cu"]
    end
    subgraph JIT["首次调用时 JIT"]
        direction TB
        DSL["<b>CuTe DSL</b><br/>• AST 改写 + 追踪<br/>• MLIR 的 cute、cute_nvgpu 方言"]
        TR["<b>Triton</b><br/>• TTIR → TTGIR<br/>• LLVM IR"]
        TL["<b>TileLang</b><br/>• TVM TIR + LayoutInference<br/>• 生成 CUDA C++ 源码"]
    end
    NVCC["<b>nvcc 前端</b><br/>• C++ 编到 PTX"]
    NVRTC["<b>nvcc 或 NVRTC</b><br/>• 运行时编 CUDA C++"]
    PTX["<b>PTX</b><br/>• 虚拟指令集"]
    SASS["<b>ptxas → SASS</b><br/>• 按 sm_80 / sm_90a / sm_100a 各出一份"]
    CU --> NVCC
    CT --> NVCC
    TK --> NVCC
    TL --> NVRTC
    NVCC --> PTX
    NVRTC --> PTX
    DSL -->|"MLIR 直接下降到 PTX"| PTX
    TR -->|"LLVM NVPTX 后端"| PTX
    PTX --> SASS
```

**说明**：

- 生成 PTX 的有三家：`nvcc` / NVRTC 的 C++ 前端（CUDA C++、CUTLASS、ThunderKittens、TileLang）、MLIR 的下降流水线（CuTe DSL）、LLVM 的 NVPTX 后端（Triton）。**TileLang 是 JIT 的，但它生成的是 CUDA C++，最后仍走 C++ 编译器**；
- 构建时编译的写法要为每个目标架构各出一份 SASS 放进 fatbin，wheel 随架构列表变大；JIT 的写法只在用到的那张卡上编，代价挪到了首次调用：vLLM 要在捕获 CUDA Graph 之前预热这些 kernel；
- `ptxas` 是所有路径的最后一站，它做寄存器分配与指令调度。[《Triton——块级编程与编译器的边界》的「那 10% 在哪里」一节](/triton-block-level-programming.html#2-那-10-在哪里)讲过，PTX 的写法会影响 `ptxas` 能调度出什么。

### 3. 换来什么、锁定什么

| 写法 | 程序员写到 | 换来 | 硬件覆盖 | 调优方式 | 生态与成本 |
|---|---|---|---|---|---|
| CUDA C++ | 单个线程 | 一切都能控制，任意 PTX | NVIDIA；经 HIP 可移植到 AMD | 手改代码、Nsight Compute | 每个 kernel 一份要维护的 C++ |
| CUTLASS / CuTe C++ | 线程—值布局（类型） | cuBLAS 一级的性能；新硬件特性最早可用 | NVIDIA，按架构出实例 | 模板参数实例化，`cutlass_profiler` | 编译慢，模板报错难读，能改的人少 |
| CuTe DSL | 线程—值布局（Python 对象） | CuTe 的表达力 + Python 的迭代速度 | NVIDIA，SM80 起 | 自己写搜索：遍历 tile、cluster 等参数 | 编译器闭源随 wheel；beta，API 可能变；首次调用 JIT |
| Triton | block tile | 30–60 行一个 kernel；Inductor 也生成它 | NVIDIA、AMD | `@triton.autotune`，按型号存配置 | 社区最大；极限性能依赖编译器版本 |
| TileLang | block tile，可下到线程 | 块级简洁 + 存储层级、流水、布局可控 | NVIDIA、AMD、Metal；昇腾在单独仓库 | `AutoTuner`，配合 carver 给出候选 | 版本变化快；JIT 走 nvcc / NVRTC，编译较慢 |
| ThunderKittens | warp 的寄存器 tile | tile 原语读起来像伪代码；Hopper / Blackwell 特性开箱即用 | NVIDIA，主要是 H100、B200；AMD 是 HipKittens | 手调模板参数 | 学术项目，不是 Python 包；vLLM 里没有 |

Table: 六种写法的抽象层次、硬件覆盖、调优方式与生态

**规律是：写得越往下，能控制的越多，被锁定的也越多**。CUDA C++ 与 CUTLASS 把一个 kernel 锁在 NVIDIA 的一代架构上；Triton 与 TileLang 用编译器换来多家硬件，代价是那几个决定不再归程序员；CuTe DSL 与 ThunderKittens 处在中间，前者保留全部控制、只换掉语言，后者把几个最难写对的决定（fragment、swizzle）收进类型。

## 九、怎么选

把[《Triton——块级编程与编译器的边界》的「什么时候值得手写」一节](/triton-block-level-programming.html#3-什么时候值得手写)那棵树的「手写」一支展开，就是这六种写法的选择：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：一个新 kernel 选哪种写法的决策树
flowchart TB
    Q0{"要跑 NVIDIA 之外的硬件？"}
    QS{"要自己控制存储层级？"}
    Q1{"memory-bound 的融合算子？"}
    Q2{"要 Triton 没暴露的结构？"}
    Q3{"愿意维护 C++ 模板？"}
    Q4{"要 Python 的迭代速度？"}
    TRI["<b>Triton</b><br/>• 或先交给 torch.compile<br/>• NVIDIA、AMD 都能跑"]
    TLG["<b>TileLang</b><br/>• 块级写法<br/>• 存储层级与流水自己标"]
    CUT["<b>CUTLASS / CuTe C++</b><br/>• 或纯 CUDA C++<br/>• 构建时编译，按架构出实例"]
    DSL["<b>CuTe DSL</b><br/>• 和 CuTe C++ 同样的控制力"]
    TKS["<b>ThunderKittens</b><br/>• tile 原语，Hopper / Blackwell"]
    Q0 -->|"是"| QS
    Q0 -->|"否"| Q1
    QS -->|"否"| TRI
    QS -->|"是"| TLG
    Q1 -->|"是"| TRI
    Q1 -->|"否：GEMM、attention 类"| Q2
    Q2 -->|"否"| TLG
    Q2 -->|"是"| Q3
    Q3 -->|"是"| CUT
    Q3 -->|"否"| Q4
    Q4 -->|"是"| DSL
    Q4 -->|"否：只要 tile 原语"| TKS
```

**说明**：

- **Triton 没暴露的结构**指 warp 特化、TMA 多播、cluster 和线程级的特殊处理；
- **跨硬件**先排除了 CUDA C++、CUTLASS、CuTe DSL 与 ThunderKittens：Triton 在 NVIDIA 和 AMD 上同源，TileLang 还多了 Metal 和单独仓库里的昇腾后端；
- **memory-bound 的融合算子**按[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)的结论，访存做对就到顶了，没有 10% 可榨，用最便宜的写法；
- **GEMM、attention 这类 compute-bound 的 kernel**，Triton 写不出来的结构（warp 特化、TMA 多播、cluster）是往下走的理由：TileLang 允许下到线程级、手动指定布局，往往是第一步；再往下是 CuTe（C++ 或 Python）和 ThunderKittens；
- CuTe C++ 与 CuTe DSL 的取舍不在性能，在团队：C++ 进构建系统、编译慢但产物稳定；DSL 迭代快，但依赖一个 beta 期的闭源编译器。

不论选哪种，**每多一种写法，就多一套构建或 JIT 预热、一套测试与调优配置、一批能看懂它的人**。vLLM v0.20.0 同时用五种，是一个社区项目吸收各方贡献的结果：FA4 随 flash-attention 项目而来，TileLang 只用在 mHC 的两个 kernel 上。一个算子团队自己押注时，常见的组合是「Triton 写融合算子 + 一种 CuTe 写热点 GEMM / attention」，新语言先在一两个 kernel 上证明收益。

## 十、本文小结

- **七个决定**：一个 BF16 Tensor Core GEMM 要定 block tile、线程映射、global → shared 搬运、shared 布局与 swizzle、shared → fragment、`mma` 与 warp 排布、流水与同步。CUDA C++ 全部手写，约 150 行。
- **CUTLASS / CuTe C++**：每个决定是一个类型参数，`CollectiveBuilder` 按架构补齐搬运、fragment、`mma` 与流水级数；`nvcc` 构建时编译，Hopper 要 `sm_90a` 这类架构专属目标。
- **CuTe DSL**：与 CuTe C++ 同构，程序员仍声明 Copy / MMA Atom、线程—值布局与 swizzle，流水手写；Python 跑两遍（AST 改写 + 追踪），MLIR 编到 PTX，不需要 `nvcc`；编译器闭源、beta；vLLM v0.20.0 的 FlashAttention 4 用它，只在 sm90 / sm100 / sm110 上启用。
- **Triton**：程序员只写 block 级张量代码，给 `BLOCK_*`、`num_warps`、`num_stages` 三类数，其余由 TTGIR 的 layout 决定；JIT，NVIDIA 与 AMD 同源。
- **TileLang**：也写到 block tile，但 `threads`、`alloc_shared` / `alloc_fragment`、`T.Pipelined` 写进源码；LayoutInference 从 `T.gemm` 推出布局，可以用 `T.annotate_layout` 改写，也可以下到线程级；生成 CUDA C++，再由 `nvcc` / NVRTC 编译；vLLM v0.20.0 的 mHC 用它。
- **ThunderKittens**：CUDA C++ 头文件库，shared tile 与寄存器 tile 是类型，fragment 与 swizzle 由库排；warp 分工与同步手写，或用 LCF 生产者—消费者模板；2.0 起主攻 H100 / B200。
- **怎么选**：跨硬件或 memory-bound → Triton / TileLang；compute-bound 且要 Triton 没有的结构 → 往下走到 CuTe 或 ThunderKittens；CuTe C++ 与 DSL 的取舍看团队；每多一种写法都有构建、测试、人力的成本。

| 写法 | 程序员写到 | 谁生成 PTX | 何时编译 | 硬件 |
|---|---|---|---|---|
| CUDA C++ | 线程 | nvcc | 构建时 | NVIDIA |
| CUTLASS / CuTe C++ | 线程—值布局 | nvcc | 构建时 | NVIDIA |
| CuTe DSL | 线程—值布局 | MLIR 下降 | 首次调用 | NVIDIA，SM80 起 |
| Triton | block tile | LLVM NVPTX | 首次调用 | NVIDIA、AMD |
| TileLang | block tile（可下到线程） | nvcc / NVRTC（经生成的 CUDA C++） | 首次调用 | NVIDIA、AMD、Metal |
| ThunderKittens | warp 的寄存器 tile | nvcc | 构建时 | NVIDIA |

Table: 本篇汇总：六种写法的抽象层次与编译路径

## 十一、自测

1. 第二章的七个决定里，Triton 的程序员直接给出的是哪几个？其余几个由什么决定？

   <details markdown="1"><summary>答案</summary>

   给出的是 ① block tile 形状（`BLOCK_M / N / K`）、⑥ 里的 warp 数（`num_warps`）和 ⑦ 的流水级数（`num_stages`），都可以交给 `@triton.autotune` 搜。② 线程映射、③ 搬运、④ swizzle、⑤ fragment 与 `mma` 指令的选择由编译器在 TTGIR 这一层用 `#blocked`、`#shared`、`#dot_op`、`#mma` 几种 layout 决定。

   </details>

2. CuTe DSL 和 CuTe C++ 相比，程序员少做了哪些决定？两者真正的差别在哪里？

   <details markdown="1"><summary>答案</summary>

   一个也没有少：两者编程模型同构，程序员同样要声明 Copy / MMA Atom、线程—值布局、swizzle，流水与同步同样手写。差别在语言和编译方式：DSL 用 Python 写，首次调用时经 AST 改写与追踪生成 MLIR，再编到 PTX，不需要 `nvcc` 和 C++ 模板；代价是编译器闭源、处在 beta、首次调用要 JIT。

   </details>

3. TileLang 的 `T.alloc_fragment((128, 128), T.float32)` 写的是一整块 128 × 128 的累加器，128 个线程里每个线程实际持有多少个元素？由谁决定每个线程持有哪些？

   <details markdown="1"><summary>答案</summary>

   128 × 128 / 128 = 128 个 FP32。每个线程持有哪些元素由 LayoutInference 决定：`T.gemm` 在 A100 上由 `GemmMMA` 处理，它的 `infer_layout` 按 `mma` 的 C fragment 布局给 `C_local` 一个布局，程序员写 `C_local[i, j]` 时编译器据此找到对应线程的寄存器。

   </details>

4. ThunderKittens 和 Triton 在「交给库 / 编译器的决定」上正好相反，指的是什么？

   <details markdown="1"><summary>答案</summary>

   ThunderKittens 把线程映射、swizzle、fragment 布局（②、④、⑤）封进 tile 类型，流水与 warp 分工（⑦、⑥ 的分工部分）留给程序员手写或套 LCF 模板；Triton 把流水做成 `num_stages` 一个参数、warp 数做成 `num_warps`，而线程映射、swizzle、fragment 全由编译器决定，程序员摸不到。

   </details>

5. 六种写法里，哪几种的 PTX 是由 C++ 编译器生成的？TileLang 是 JIT 的，为什么也算在里面？

   <details markdown="1"><summary>答案</summary>

   CUDA C++、CUTLASS / CuTe C++、ThunderKittens 与 TileLang。前三种在构建时由 `nvcc` 编译；TileLang 首次调用时先把 TIR 生成为 CUDA C++ 源码，再调用 `nvcc` 或 NVRTC 编到 PTX。另外两种：CuTe DSL 经 MLIR 直接下降到 PTX，Triton 经 LLVM 的 NVPTX 后端生成 PTX。

   </details>

6. 一个团队要写一个只在 H100 上跑、要用 TMA 多播与 warp 特化的 attention 变体，又不想维护 C++ 模板。按第九章的决策树该选什么？代价是什么？

   <details markdown="1"><summary>答案</summary>

   不跨硬件、不是 memory-bound、需要 Triton 没暴露的 TMA 多播与 warp 特化、不维护 C++ 模板、要 Python 迭代速度 → CuTe DSL（只要 tile 原语、可以接受 C++ 也可以选 ThunderKittens）。代价：只能在 NVIDIA 上跑；依赖闭源、beta 期的编译器版本；首次调用要 JIT，进 CUDA Graph 前要预热；流水与 warp 分工仍要自己写，门槛和 CuTe C++ 相同。

   </details>

[^q0]: 以 A100 上的 BF16 GEMM 为准，要做七个决定：block tile 形状、线程 ↔ 元素映射、global → shared 搬运、shared 布局与 swizzle、shared → 寄存器 fragment、`mma` 指令与 warp 排布、流水深度与同步。CUDA C++ 全部手写；CUTLASS C++ 把它们写成类型，`CollectiveBuilder` 按架构补齐搬运、fragment、`mma` 与流水级数；CuTe DSL 一个也不少，只换成 Python 对象；Triton 只留 tile 形状、`num_warps`、`num_stages` 三类数，其余交给编译器的 layout；TileLang 同样写到 block tile，但线程数、shared / fragment 的分配、流水级数写进源码，布局由 LayoutInference 推出、可以手动改；ThunderKittens 把线程映射、swizzle、fragment 封进 tile 类型，流水与 warp 分工手写（[第二章](#二同一个-gemm-要做的七个决定)、[第八章](#八六种写法并排谁决定什么谁生成-ptx)）。
[^q1]: PTX 由三家生成：C++ 编译器（`nvcc` / NVRTC，管 CUDA C++、CUTLASS、ThunderKittens，以及 TileLang 生成的 CUDA C++）、MLIR 下降流水线（CuTe DSL）、LLVM 的 NVPTX 后端（Triton），最后都由 `ptxas` 出 SASS。写得越往下控制越多、锁定越多：CUDA / CUTLASS 换来全部控制与新硬件特性，锁在 NVIDIA 的一代架构和 C++ 专家上；CuTe DSL 换来 Python 的迭代速度，锁在闭源 beta 编译器与 NVIDIA 上；Triton、TileLang 换来多家硬件与简洁，交出线程映射等决定，极限性能依赖编译器。选法：跨硬件或 memory-bound 用 Triton / TileLang；compute-bound 且需要 Triton 没暴露的结构，往下到 CuTe（C++ 或 DSL，看团队）或 ThunderKittens；每多一种写法就多一套构建 / 预热、测试与人力（[第八章](#八六种写法并排谁决定什么谁生成-ptx)、[第九章](#九怎么选)）。
