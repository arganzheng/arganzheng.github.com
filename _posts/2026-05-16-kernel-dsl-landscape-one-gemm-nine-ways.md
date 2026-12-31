---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（15）：Kernel DSL 的版图——同一个 GEMM 的九种写法"
subtitle: "The Kernel DSL Landscape: One GEMM Written Nine Ways"
tags: [CUDA, Triton, CUTLASS, GPU, AI, AI-Infra]
catalog: true
date: 2026-05-16
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、Triton v3.8.0、CUTLASS v4.7.1、TileLang v0.1.12 等版本发布于本文日期之后。

[《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)最后给了一棵决策树，叶子只有两片：Triton，或者手写 CUDA / CUTLASS / CuTe。这两片叶子之间已经长出一层新的写法，有的让程序员少写几个决定，有的让程序员多写几个：

- **CuTe DSL**：CUTLASS 4.0 起随 [PyPI](# "tip: Python Package Index，Python 的公共包仓库，pip install 默认从这里下载。") 包 `nvidia-cutlass-dsl` 发布，把 CuTe 的 Layout 代数搬进 Python，写到线程—值布局这一层；
- **FlyDSL**：AMD 这边对应的写法，随 AITER 安装，同样用 Python 写线程级的 kernel；
- **TileLang**：块级写法，但存储层级、线程数、流水写在源码里，建在 [TVM](# "tip: Apache TVM，一个开源的深度学习编译器框架。TileLang 复用它的中间表示与 pass 基础设施。") 之上；
- **ThunderKittens**：C++ 头文件库，以 16 × 16 起步的 tile 为基本类型，写到一个 warp 持有的寄存器 tile；
- **Gluon**：和 Triton 同一个编译器、同一个仓库，但 layout、共享内存、异步拷贝都由程序员自己写；
- **Helion**：写 PyTorch 操作，再说按什么切块，由 autotuner 决定 tile 大小，生成 Triton；
- **cuTile**：NVIDIA 自己的块级 Python 写法，随 CUDA Toolkit 发布，经 Tile IR 下降。

[vLLM](# "tip: 开源的 LLM 推理引擎。本系列读它的 v0.35.0 源码。") v0.35.0 一个仓库里就同时有七种：`csrc/` 下的 `.cu` 文件是 CUDA C++；`CMakeLists.txt` 钉 CUTLASS v4.7.1，FP8 / INT8 的 scaled GEMM 是 CUTLASS C++；`requirements/cuda.txt` 钉 `nvidia-cutlass-dsl[cu13]==4.8.0`，`vllm/model_executor/kernels/linear/cute_dsl/` 下是 vLLM 自己用 CuTe DSL 写的线性层 kernel；`@triton.jit` 函数上千处；`tilelang==0.1.12` 写了 DeepSeek V4 的 [mHC](# "tip: Manifold-Constrained Hyper-Connections，流形约束的超连接：把一条残差流扩成几条并行的流，每个子层前后按 token 算权重做混合，替代普通残差。第七章讲。") 层；`setup.py` 的可选依赖里有 `helion==1.4.0`，`vllm/kernels/helion/ops/` 下有 7 个算子；AMD 那边的 `flydsl_kernels/` 是 FlyDSL。

这一篇用同一个 BF16 GEMM 把九种写法放在一起看。核心问题是：

> **同一个 GEMM，换一种写法，程序员要亲手做的决定少了哪些、交给了谁？[^q0] 这九种写法各由谁生成 PTX、什么时候编译、换来什么、锁定什么，一个新 kernel 该用哪一种？[^q1]**

**本文没有 GPU 实测**：代码片段节选自[第二章「范围与版本」一节](#1-范围与版本)所列各项目的官方示例或源码，不比较各写法的运行速度，只比较它们把哪些决定交给了谁。

## 一、总览

本文按**程序员写到哪一层**来组织：第二章先把一个 GEMM 要做的七个决定列出来，CUDA C++ 七个全部手写，当基准；第三到五章是写到线程与布局这一层的几种，决定一个也不少，换掉的是语言和编译方式；第六到八章是写到块这一层的几种，剩下的决定交给编译器，差别在交出去多少、能不能要回来；第九章把九种写法并排，第十章看它们什么时候编译，第十一章回答怎么选。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从一个 GEMM 的七个决定，到九种写法各自接手哪些，再到什么时候编译、怎么选
flowchart TB
    C2["<b>同一个 GEMM 的七个决定（第二章）</b><br/>• tile、线程映射、搬运、swizzle、fragment、mma、流水<br/>• CUDA C++ 全部手写，约 150 行，当基准<br/>• 范围：A100 上的 BF16 GEMM，各写法钉一个版本"]
    subgraph G1["写到线程与布局：决定一个也不少（第三到五章）"]
        direction TB
        C3["<b>CUTLASS / CuTe C++（第三章）</b><br/>• 每个决定是一个类型参数<br/>• CollectiveBuilder 按架构补齐其中几个<br/>• nvcc 构建时编译，按架构各出一份"]
        C4["<b>CuTe DSL 与 FlyDSL（第四章）</b><br/>• 同一套 Layout、Atom，写在 Python 里<br/>• FlyDSL 是 AMD 上同一类写法<br/>• vLLM 自己用它写了线性层 kernel"]
        C5["<b>ThunderKittens（第五章）</b><br/>• tile 是 C++ 类型，布局与 swizzle 由库排<br/>• warp 分工与流水仍然手写"]
        C3 --> C4 --> C5
    end
    subgraph G2["写到块：编译器接手剩下的（第六到八章）"]
        direction TB
        C6["<b>Triton 与 Gluon（第六章）</b><br/>• Triton 只写块级张量运算，三个数可以搜<br/>• Gluon 在同一个编译器里往下写一层：layout 自己写"]
        C7["<b>TileLang（第七章）</b><br/>• 块级写法，存储层级、线程数、流水写进源码<br/>• 布局由编译器推出，可以手动改，也可以下到线程"]
        C8["<b>Helion 与 cuTile（第八章）</b><br/>• Helion：写 PyTorch 操作，tile 大小由 autotuner 搜<br/>• cuTile：NVIDIA 自己的块级 Python，经 Tile IR 下降"]
        C6 --> C7 --> C8
    end
    subgraph G3["并排、编译与选择（第九到十一章）"]
        direction TB
        C9["<b>九种写法并排（第九章）</b><br/>• 七个决定各由谁做<br/>• 换来什么、锁定什么"]
        C10["<b>什么时候编译（第十章）</b><br/>• 谁生成 PTX：C++ 前端、MLIR、LLVM、Tile IR<br/>• JIT 与 AOT 各自的代价"]
        C11["<b>怎么选（第十一章）</b><br/>• 硬件覆盖、要不要编译器没暴露的结构、团队<br/>• 每多一种写法的工程成本"]
        C9 --> C10 --> C11
    end
    C2 -->|"从全部手写开始"| G1
    G1 -->|"再往上一层：只写到块"| G2
    G2 -->|"九种放进同一张表"| G3
    classDef base fill:#e3f2fd,stroke:#1565c0
    classDef way fill:#fff3e0,stroke:#b45309
    classDef cmp fill:#e8f5e9,stroke:#2e7d32
    class C2 base
    class C3,C4,C5,C6,C7,C8 way
    class C9,C10,C11 cmp
```

**说明**：

- [第二章](#二同一个-gemm-要做的七个决定)：先给出九种写法的版本与示例出处；再以[《Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM》](/tensor-core-gemm-from-mma-to-bf16-gemm.html)的 BF16 GEMM 为基准，把它拆成七个决定；CUDA C++ 七个都手写；
- [第三章](#三cutlass--cute-c把决定写成类型)：CUTLASS C++ 把每个决定变成一个类型参数，3.x 的 `CollectiveBuilder` 还能按架构自动选其中几个；
- [第四章](#四cute-dsl-与-flydsl用-python-写到线程)：CuTe DSL 和 CuTe C++ 是同构的，程序员仍然声明每一级的线程—值布局，换掉的是语言和编译方式；FlyDSL 在 AMD 上几乎逐项对应；
- [第五章](#五thunderkittensc-里的-tile-类型)：ThunderKittens 让程序员写到 warp 持有的寄存器 tile，fragment 布局与 swizzle 由 tile 类型决定，warp 分工与同步仍是手写；
- [第六章](#六triton-与-gluon块级与同一个编译器的下一层)：Triton 只让程序员写到 block tile，下面全部交给编译器；Gluon 用同一个编译器，但把 layout、共享内存、异步拷贝都交还给程序员；
- [第七章](#七tilelang块级写法存储层级与流水由程序员标)：TileLang 也写到 block tile，但 shared 与寄存器 fragment 由程序员显式分配，流水深度、布局与 swizzle 可以手动指定；
- [第八章](#八helion-与-cutile比块还高一层)：Helion 写的是 PyTorch 操作加一句「按什么切块」，tile 大小、`num_warps` 由 autotuner 搜；cuTile 写的是数组和 tile，由 NVIDIA 自己的 Tile IR 下降；
- [第九章](#九九种写法并排七个决定各由谁做)：九种写法并排，七个决定各由谁做，换来什么、锁定什么；
- [第十章](#十什么时候编译jit-与-aot)：谁生成 PTX，JIT 与 AOT 各自的代价；
- [第十一章](#十一怎么选)：按硬件覆盖、要不要编译器没暴露的结构、团队情况选写法，并算上每多一种写法的工程成本。

「程序员写到哪一层」可以落在同一个 GEMM 的 tile 层级上看：

![同一个 BF16 GEMM 的 tile 层级，以及各种写法的程序员写到哪一层（A100，示意）](/img/in-post/kernel-dsl-landscape-one-gemm-nine-ways-tile-levels.svg)

**说明**：

- 四层由大到小：一个 CTA 的 block tile 128 × 128，8 个 warp 各分 64 × 32，一个 warp 的份由 4 × 4 条 `mma.sync.m16n8k16` 覆盖，一条 `mma` 的 16 × 8 个 FP32 结果分散在 32 个 lane 的寄存器里，每个 lane 4 个；
- 第三层每格写的是持有它的 lane：lane 0 持有 (0, 0)、(0, 1)、(8, 0)、(8, 1) 四格，就是第四层 `c[0]` 到 `c[3]`。这是[「A、B、C 的分布」一节](/tensor-core-gemm-from-mma-to-bf16-gemm.html#1-abc-的分布)讲过的 C fragment 布局；
- **写到哪一层，下面的层就由别人决定**：Triton、Helion、cuTile 的程序员只写到第一层，编译器决定第二到第四层；TileLang 和 Gluon 也写第一层，但能把下面几层要回来；ThunderKittens 写到第二层；CuTe 用 `MMA_Atom` 的线程—值布局描述第三层，再由 `partition` 算出第四层的索引；CUDA C++ 每一层都手写。

图里的这些对象在各种写法里由谁产生、活在哪里，差别最大的是「布局」与「编译产物」两样：

| 对象 | CUDA C++ / CUTLASS / ThunderKittens | CuTe DSL / FlyDSL | Gluon | Triton / TileLang / Helion / cuTile |
|---|---|---|---|---|
| block tile 形状 | 源码里的常量或模板参数，编译期确定 | Python 里的元组，[JIT](# "tip: Just-In-Time，即时编译：第一次调用时才在本机编译成机器码，而不是在构建时编好。") 时折叠成常量 | `gl.constexpr` | `tl.constexpr` / Python 参数，JIT 时确定；Helion 由 autotuner 给 |
| 线程—元素布局 | CUDA：手写索引公式<br/>CUTLASS：`TiledMma` / `TiledCopy` 类型<br/>ThunderKittens：tile 类型内置 | `make_tiled_mma`、`make_tiled_copy_tv` 返回的对象 | 源码里写出来的 `BlockedLayout`、`DotOperandLayout` | 编译器的 layout 推断结果（Triton 的 `#blocked` / `#mma`，TileLang 的 fragment layout） |
| shared memory 布局与 swizzle | CUDA：`swz()` 手写<br/>CUTLASS / ThunderKittens：类型决定 | `make_swizzle(…)` 与 Layout 组合 | `gl.SwizzledSharedLayout`，自己分配 | 编译器选；TileLang 可用 `T.annotate_layout` 指定 |
| 编译产物 | 构建时 `nvcc` 生成，嵌在 `.so` 里的 fatbin | 首次调用时 JIT 生成，也可以 AOT 导出 | 首次调用时 JIT，缓存在磁盘 | 首次调用时 JIT 生成，缓存在磁盘 |

Table: 同一个 GEMM 里的几样对象在各种写法中由谁产生、何时确定

### 1. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 同一个 GEMM 要做的七个决定 | 范围与九种写法的版本、七个决定、CUDA C++ 的写法 |
| 三 | CUTLASS / CuTe C++ | 决定写成类型、`CollectiveBuilder`、提前编译 |
| 四 | CuTe DSL 与 FlyDSL | Atom 与 TiledMma、主循环、vLLM 自己写的 kernel、AMD 上的对应写法 |
| 五 | ThunderKittens | 共享 tile 与寄存器 tile、`warp::mma_AB`、Hopper 上的生产者—消费者模板 |
| 六 | Triton 与 Gluon | 块级张量代码、编译器接手的部分；Gluon 把 layout 要回来 |
| 七 | TileLang | `T.Kernel`、`alloc_shared` / `alloc_fragment`、`T.Pipelined`、布局推断、vLLM 的 mHC |
| 八 | Helion 与 cuTile | `hl.tile` 与 autotuner、`ct.load` / `ct.mma` 与 Tile IR |
| 九 | 九种写法并排 | 七个决定由谁做、换来与锁定 |
| 十 | 什么时候编译 | 谁生成 PTX、JIT 与 AOT 的代价 |
| 十一 | 怎么选 | 决策树、每多一种写法的成本 |
| 十二 | 本文小结 |  |
| 十三 | 自测 | 8 道题 |

Table: 本文的章节安排

## 二、同一个 GEMM 要做的七个决定

### 1. 范围与版本

九种写法都只看 BF16 / FP16 GEMM，硬件基线是 A100（sm_80），Hopper / Blackwell 的特性随文标注。各写法的版本与示例出处：

| 写法 | 版本 | 本文引用的示例 | 示例针对的架构 |
|---|---|---|---|
| CUDA C++ | CUDA Toolkit 13.2.1 | [《Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM》](/tensor-core-gemm-from-mma-to-bf16-gemm.html)的 BF16 `mma.sync` GEMM | SM80 |
| CUTLASS / CuTe C++ | CUTLASS v4.7.1（vLLM v0.35.0 的 `CMakeLists.txt` 钉的版本） | `examples/48_hopper_warp_specialized_gemm` | SM90 |
| CuTe DSL | `nvidia-cutlass-dsl` 4.8.0（vLLM `requirements/cuda.txt`），源码与示例随 CUTLASS v4.7.1 | `examples/python/CuTeDSL/cute/ampere/kernel/dense_gemm/tensorop_gemm.py` | SM80 |
| FlyDSL | 随 AMD 的 AITER 安装，本文读 vLLM v0.35.0 里的调用方 | `vllm/v1/attention/ops/flydsl_kernels/gqa_verify.py` | AMD gfx950 |
| ThunderKittens | 2.0（README 写 2026-01-11 发布），仓库没有 tag，取 2026-05-11 的 commit `41f4c2a` | `kernels/gemm/educational_h100/level_04.cu` | SM90 |
| Triton、Gluon | Triton v3.8.0 | [《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)的 `matmul_kernel`；`python/tutorials/gluon/` | SM80 起 |
| TileLang | 0.1.12（vLLM v0.35.0 钉的版本） | `examples/gemm/example_gemm.py` | SM80 |
| Helion | 1.4.0（vLLM `setup.py` 的可选依赖） | `examples/matmul.py` | 与后端一致 |
| cuTile | `cuda-tile`，随 CUDA Toolkit 13.2 起的 Tile 支持；文档与样例取官方仓库 `main` | `samples/MatMul.py` | SM80 起（13.2 的 `tileiras` 还不支持 Hopper） |

Table: 本文九种写法的版本与示例出处

**六种写法的示例是 Ampere 的，CUTLASS 与 ThunderKittens 的是 Hopper 的**：CUTLASS 3.x 的 `CollectiveBuilder` 只在 SM90 以上才补齐 TMA 与 `wgmma`，Ampere 上要走 2.x 的 `DefaultGemm` 或自己写 `TiledMma`；ThunderKittens 2.0 起主攻 H100 / B200。读第九章的表时，CUTLASS 和 ThunderKittens 两列要记着这一点。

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

```cpp title="手写 BF16 GEMM 的一个 k16 步（《Tensor Core GEMM（上）》第六章，节选）"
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

**换来**：每一个决定都可以按硬件调到最好，Hopper 的 TMA、`wgmma`、warp 特化都能直接用上。**锁定**：七个决定互相咬合，改 tile 形状要同时改索引公式、swizzle、`ldmatrix` 的次数与流水的 shared 用量；换一代硬件（`mma.sync` → `wgmma` → Blackwell 的 `tcgen05`）几乎要重写。下面八种写法，都是在拿掉这七个决定中的一部分，或者换一种写法把它们说出来。

## 三、CUTLASS / CuTe C++：把决定写成类型

[《Tensor Core GEMM（下）——Hopper 与 CUTLASS》的「CUTLASS：把每个决定变成参数」一章](/tensor-core-gemm-hopper-and-cutlass.html#八cutlass把每个决定变成参数)讲过 CUTLASS 3.x 的分层：`device` → `kernel` → `collective` → `TiledMma` / `TiledCopy` → CuTe 的 `Layout`。七个决定在这里都变成了类型参数，`CollectiveBuilder` 还能按目标架构替程序员选其中几个：

```cpp title="examples/48_hopper_warp_specialized_gemm：用 CollectiveBuilder 组装一个 Hopper GEMM（CUTLASS v4.7.1，节选）"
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

- [`TileShape`](#tile) 是决定 ①，程序员给；`ClusterShape` 是 Hopper 的线程块集群（thread block cluster），同一集群的几个 CTA 可以共用一次 [TMA 多播](# "tip: TMA（Tensor Memory Accelerator）是 Hopper 起的异步拷贝引擎；多播指一次拷贝把同一块数据送给集群里的多个 CTA。")；
- [`StageCountAutoCarveout`](#stage) 让 Builder 用「shared 总量减去 epilogue 占用」算出最多能放几级流水，决定 ⑦ 交给了模板；
- [`KernelScheduleAuto`](#sched) 按架构选 kernel 调度方式（Hopper 上是 TMA + [warp 特化](# "tip: warp specialization，把一个 block 里的 warp 分成生产者和消费者两组角色：一组只负责搬数据，另一组只负责算。")），决定 ③、⑤、⑥ 也随之由 Builder 选定：TMA 搬运、`wgmma` 直接从 shared 读操作数、swizzle 与之匹配；
- 程序员仍然可以不用 Builder，自己写 `TiledMma` 与 `TiledCopy`，每个决定逐一指定。vLLM v0.35.0 的 scaled GEMM（`csrc/quantization/w8a8/cutlass/`）就是按 sm75、sm80、sm89、sm90、sm100、sm120 分文件各写一组配置。

**Ampere 上没有这一套**：`CollectiveBuilder` 的 Hopper 行为（TMA、`wgmma`、warp 特化）在 sm_80 上不适用，A100 上要走 CUTLASS 2.x 的 `DefaultGemm`，或者自己写 `TiledMma` 把七个决定逐一指定。所以第九章的表里，CUTLASS 那一列说的是 SM90 的 Builder。

**编译路径**：模板在构建时由 `nvcc` 实例化，生成 PTX 再由 `ptxas` 汇编成 SASS，打进 `.so` 的 fatbin。`wgmma`、`setmaxnreg` 这类架构专属指令要求 `sm_90a` 这种带 `a` 后缀的目标（TMA 本身在 `sm_90` 上就有），换到 Blackwell 不能运行，要按 `sm_100a` 再编一份。

**换来**：新硬件特性最早在这里可用，性能是 cuBLAS 一级；七个决定都可以显式控制。**锁定**：C++ 模板元编程，编译慢、报错长，能改它的人少；每个架构一组实例，构建时间和 wheel 体积随架构列表增长。

## 四、CuTe DSL 与 FlyDSL：用 Python 写到线程

CuTe DSL 的文档（CUTLASS v4.7.1 `media/docs/pythonDSL/faqs.rst`）把它和 C++ 的关系写得很直接：编程模型与 CuTe C++ **同构**，Layout、Tensor、Atom、`TiledMma`、`TiledCopy` 都是同一套概念；支持 Ampere（SM80）起的所有 NVIDIA 架构。换掉的是两样东西：语言从 C++ 模板换成 Python，编译从构建时换成首次调用时（也可以 AOT 导出，见[第十章](#十什么时候编译jit-与-aot)）。

### 1. 七个决定变成 Python 对象

CUTLASS v4.7.1 的 `tensorop_gemm.py` 是一个 Ampere 的 FP16 / BF16 GEMM：block tile `(128, 128, 32)`、3 级流水、`mma` 形状 `(16, 8, 16)`，warp 排布 `atom_layout_mnk` 由命令行给，示例用 `(2, 2, 1)`，即 4 个 warp、128 个线程。host 侧先把各级的搬运与计算构造成对象：

```python title="tensorop_gemm.py：构造 Copy Atom 与 TiledMma（CUTLASS v4.7.1，节选）"
# !ref g2s +4
atom_async_copy = cute.make_copy_atom(
    cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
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
# !ref tiled +4
tC = cute.make_layout(atom_layout_mnk)
tiled_mma = cute.make_tiled_mma(
    op,
    tC,
    permutation_mnk=permutation_mnk,
)
```

```python title="tensorop_gemm.py：shared 布局上的 swizzle（CUTLASS v4.7.1，节选）"
swizzle_bits = int(math.log2(major_mode_size * dtype.width // copy_bits))
swizzle_bits = min(swizzle_bits, 3)
base_bits = int(math.log2(copy_bits // 8))
shift_bits = int(math.log2(copy_bits // dtype.width))
# !ref swz
swizzle = cute.make_swizzle(swizzle_bits, base_bits, shift_bits)
layout = cute.tile_to_shape(layout_atom_outer, smem_tiler, (0, 1, 2))
```

**说明**：

- [`CopyG2SOp` 是 `cp.async` 的 Copy Atom](#g2s)，`num_bits_per_copy=128` 就是每线程 16 字节，决定 ③；`_make_gmem_tiled_copy_AB` 再用线程布局和值布局把它平铺成整个 block 的拷贝；
- [`MmaF16BF16Op` 是 `mma.sync.m16n8k16` 的 MMA Atom](#mma)，决定 ⑥；
- [`make_tiled_mma` 按 `atom_layout_mnk` 把 Atom 平铺到几个 warp 上](#tiled)，决定 ② 的 warp 一级；
- [swizzle 是一个和 Layout 组合的函数](#swz)：三个参数和 C++ 的 `Swizzle<B,M,S>` 对应，决定 ④。它不写成 `swz()` 那样的地址公式，而是和 Layout 组合在一起，后面所有按这个 Layout 的读写都自动经过它。

决定 ⑤ 在 kernel 里用 `LdMatrix8x8x16bOp` 构造 Copy Atom，再用 `make_tiled_copy_A(atom, tiled_mma)` 让它的输出布局正好对上 `tiled_mma` 要的 A fragment，这是 CuTe 替程序员做的匹配：手写 kernel 里 `a_row = lane & 15` 这样的公式，在这里由 Atom 的线程—值布局推出来。

### 2. 主循环：流水仍是手写的

决定 ⑦ 没有交出去。kernel 的主循环和手写版本一一对应：

```python title="tensorop_gemm.py：kernel 主循环里的等待与装载（CUTLASS v4.7.1，节选）"
# !ref wait +1
cute.arch.cp_async_wait_group(num_smem_stages - 2)
cute.arch.sync_threads()
# !ref s2r +9
cute.copy(
    tiled_copy_s2r_A,
    tCsA_p[None, None, 0],
    tCrA_copy_view[None, None, 0],
)
cute.copy(
    tiled_copy_s2r_B,
    tCsB_p[None, None, 0],
    tCrB_copy_view[None, None, 0],
)
```

**说明**：

- [`cp_async_wait_group(num_smem_stages - 2)` 与 `sync_threads()`](#wait) 就是手写版的 `cp_async_wait<STAGES - 2>()` 与 `__syncthreads()`：流水的深度、何时等待、何时预取都是程序员写的；
- [`cute.copy` 用 `ldmatrix` 把下一个 k-block 装进寄存器](#s2r)：寄存器这一级也做了双缓冲，装 `k_block + 1` 的同时算 `k_block`；
- 主循环里的 `cute.gemm(tiled_mma, …)` 一次调用展开成这个线程该发的全部 `mma`；它不需要知道 fragment 的具体布局，操作数是 `tiled_mma.get_slice(tidx).partition_*` 切出来的本线程的份。

这个文件有 1392 行，比手写 CUDA 长：它多处理了 K 不能整除时的谓词、block 的光栅化顺序（提高 L2 命中）和经 shared 中转的 epilogue。**CuTe DSL 省掉的不是代码量，而是索引公式和 C++ 模板**。

### 3. 在 vLLM 里：不只是 FlashAttention 4

vLLM v0.35.0 的 `requirements/cuda.txt` 钉 `nvidia-cutlass-dsl[cu13]==4.8.0`，用处有两类：

- **随上游项目进来的**：FlashAttention 4 的 Python 源码在构建时拷进 `vllm/vllm_flash_attn/cute/`，由 flash-attention 项目维护；
- **vLLM 自己写的**：`vllm/model_executor/kernels/linear/cute_dsl/` 下是 skinny GEMM（M 很小的线性层）、低延迟 BF16 GEMM 与 `gemm_rs_ar` 等 kernel，类里用 `@cute.jit` 标注 host 侧的 `__call__`、`@cute.kernel` 标注 kernel；还有一个 `vllm/cute_utils/` 公共工具包，里面是 `tcgen05`、`mbarrier`、PTX 访存的包装。

**所以 CuTe DSL 在 vLLM 里已经不是一个外来件，而是写新 kernel 的常用写法之一**。

### 4. FlyDSL：AMD 上的同一类写法

AMD 这边对应的是 FlyDSL（包名 `flydsl`），随 AITER 安装。vLLM v0.35.0 用它写了 ROCm 上的几个 attention kernel，`vllm/v1/attention/ops/flydsl_kernels/gqa_verify.py` 是投机解码的验证 kernel。两者的写法几乎可以逐项对上：

| 要写的东西 | CuTe DSL | FlyDSL |
|---|---|---|
| 标注 kernel 与 host 侧入口 | `@cute.kernel`、`@cute.jit` | `@flyc.kernel`、`@flyc.jit` |
| 取编号 | `cute.arch.block_idx()`、`thread_idx()` | `fx.block_idx.x`、`fx.thread_idx.x` |
| 张量与向量类型 | `cute.Tensor`、Layout | `fx.Tensor`、`fx.Vector`、`fx.Array` |
| 一组同步执行的线程 | 32 个（warp） | 64 个（wave） |
| 矩阵乘指令 | `mma.sync` / `wgmma` 的 Atom | MFMA（源码里是 16×16×32 的 BF16 MFMA） |

Table: CuTe DSL 与 FlyDSL 的写法对照

`gqa_verify.py` 是 attention 不是 GEMM，但它写到的层次是一样的：源码里直接写 lane 怎么取数、LDS（AMD 的共享内存）怎么排、哪一步用 `ds_read_b64_tr_b8` 读转置。**两边的程序员都在写线程级的 kernel，只是硬件名字和指令名字换了一套**。

**换来**：CuTe C++ 的全部表达力，加上 Python 的迭代速度：不用等几分钟的模板编译，也不用读几百行的模板报错。**锁定**：CuTe DSL 只在 NVIDIA、FlyDSL 只在 AMD；编译器闭源、随 wheel 版本走；七个决定里的流水与 warp 分工仍要自己写，门槛和 CuTe C++ 一样高。

## 五、ThunderKittens：C++ 里的 tile 类型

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
- `__syncthreads()`、grid 怎么分、几个 warp 怎么分工，仍是程序员手写的 CUDA。

> [!NOTE] level 04 不是同配置的对照
> 这个 level 只有一个 warp、`BLOCK_SIZE = 32`、没有流水，不算空行和注释 61 行，而第二章的基准是 128 × 128 × 32、8 个 warp、3 级流水。**不要把 61 行和 150 行当成代码量对比**。对等的是 level 06 到 08：level 05 换成 Hopper 的 `wgmma`（`warpgroup::mma_AB`），level 06 加上 TMA 与双缓冲，level 08 用多个消费者 warpgroup。

README 里的完整 H100 GEMM 用 `prototype::lcf` 的 load-compute-finish 模板：一个生产者 warpgroup 用 `tma::load_async` 搬数据、`warpgroup::decrease_registers<40>()` 把寄存器让出来，消费者 warpgroup `increase_registers<232>()` 后做 `warpgroup::mma_AB`。**warp 特化的结构由模板给出，每个角色做什么由程序员填**。

**编译路径**：就是 CUDA C++，`nvcc` 提前编译；需要库里没有的东西，直接在同一个文件里写 CUDA。**换来**：Hopper / Blackwell 的 TMA、`wgmma`、`tcgen05` 用很少的代码就能用上，tile 级原语读起来接近伪代码；没有新语言要学。**锁定**：只在 NVIDIA（AMD 版是单独的 HipKittens 项目）；README 写明 2.0 起不再积极支持 Ampere；不是一个 Python 包，每个 kernel 单独编译；vLLM v0.35.0 里没有用到它。
## 六、Triton 与 Gluon：块级，与同一个编译器的下一层

### 1. Triton：七个决定里只给三个数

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

**换来**：30 到 60 行写一个 GEMM，Inductor 也生成它，一个人能写一批融合 kernel；NVIDIA 与 AMD 两家硬件。**锁定**：程序员摸不到 warp 分工、寄存器布局与任意 PTX；极限性能和行为随 Triton 版本变化；分块参数要按 GPU 型号调（vLLM 的 `fused_moe` 带一批按型号调好的 JSON 配置）。

### 2. Gluon：同一个编译器，把 layout 要回来

Triton 交出去的那四个决定，如果就是差距所在，程序员没有办法要回来。Gluon 是 Triton 仓库里给出的答案：同一个前端、同一套 JIT、同一个编译器，但 layout、共享内存分配、异步拷贝都写在源码里。Triton v3.8.0 的教程第一篇这样介绍它（`python/tutorials/gluon/01-intro.py`）：Triton 把 tile layout、内存分配、数据搬运、异步性都交给编译器；Gluon 把这些细节暴露给程序员，代价是要更懂硬件，收益是能自己控制这些细节。

两样东西在 Gluon 里必须写出来。第一样是**tile 的 layout**：

```python title="python/tutorials/gluon/02-layouts.py：一个 BlockedLayout 说明元素怎样分给线程（Triton v3.8.0，节选）"
gl.BlockedLayout(
    size_per_thread=[2, 4],
    threads_per_warp=[16, 2],
    warps_per_cta=[2, 2],
    order=[1, 0],
)
```

三个数组逐元素相乘就是这个 layout 覆盖的块形状：`[2, 4] × [16, 2] × [2, 2] = [64, 16]`。`size_per_thread=[2, 4]` 说每个线程持有一块连续的 2 × 4 子块，`order=[1, 0]` 说先按行铺。**这正是第二章决定 ② 的内容，只是从手写索引公式变成了写一个 layout 对象**。

第二样是**共享内存与异步拷贝**：

```python title="python/tutorials/gluon/03-async-copy.py：多缓冲的共享内存与 cp.async 流水（Triton v3.8.0，节选）"
# !ref gsmem +2
a_smem = gl.allocate_shared_memory(dtype, [num_buffers, XBLOCK, YBLOCK], layout=smem_layout)
b_smem = gl.allocate_shared_memory(dtype, [num_buffers, XBLOCK, YBLOCK], layout=smem_layout)

# !ref gprefetch +2
for _ in gl.static_range(num_buffers - 1):
    copy_idx = issue_loads(copy_idx, a_smem, b_smem, a_ptrs, ystride_a, b_ptrs, xmask,
                           ynumel, y_idx, ystride_b, YBLOCK, num_buffers)

for _ in range(gl.cdiv(ynumel, YBLOCK) - (num_buffers - 1)):
    copy_idx = issue_loads(copy_idx, a_smem, b_smem, a_ptrs, ystride_a, b_ptrs, xmask,
                           ynumel, y_idx, ystride_b, YBLOCK, num_buffers)
    # !ref gwait
    cp.wait_group(num_buffers - 1)
    read_idx = perform_add(read_idx, a_smem, b_smem, c_ptrs, ynumel, ystride_c, y_idx,
                           xmask, YBLOCK, num_buffers, layout)
```

**说明**：

- [共享内存自己分配](#gsmem)：形状的第一维就是缓冲块数，`SwizzledSharedLayout` 写明 swizzle 参数，决定 ④ 回到程序员手里；
- [流水的头几轮自己剥出来](#gprefetch)：先发 `num_buffers - 1` 组拷贝把流水填上，和手写 CUDA 里预取前几个 tile 是同一件事；
- [等待也自己写](#gwait)：`cp.wait_group(num_buffers - 1)` 对应 `cp.async.wait_group`，决定 ⑦ 回到程序员手里。

矩阵乘这一级同样写明白。Ampere 上的 `mma_v2` 要求累加器带 `NVMMADistributedLayout`、两个操作数带 `DotOperandLayout` 且 parent 指向同一个累加器 layout，对不上会在 Python 侧直接报断言失败：

```python title="triton/experimental/gluon/language/nvidia/ampere/__init__.py：mma_v2 的前置检查（Triton v3.8.0，节选）"
mma_layout = acc.type.layout
assert isinstance(mma_layout, NVMMADistributedLayout), "acc must have an NVMMADistributedLayout"
assert mma_layout.version == [2, 0], "MMA layout must have version 2.0"
assert isinstance(a.type.layout, DotOperandLayout), "a must have a DotOperandLayout"
assert a.type.layout.parent == mma_layout, \
    "a's parent layout must be the same as acc's layout"
```

**Triton 里 `tl.dot` 替程序员推出来的那套 layout，在 Gluon 里要自己写对。**写对了的收益是 Hopper 的 `wgmma`、Blackwell 的 `tcgen05`、warp 特化、cluster 这些 Triton 没暴露的结构都能直接用（教程里 05 到 14 篇就是这些），代价是一个 GEMM 从 30 行变成几百行。

**换来**：不换语言、不换编译器、不换调用方式，就能把编译器决定的四个决定一个个要回来；可以只在最热的那个 kernel 上用。**锁定**：和 Triton 一样随版本变化，而且 Gluon 还标着 experimental；写出来的 layout 是按架构定的，换一代硬件要重写，这一点和 CUDA C++ 一样。

## 七、TileLang：块级写法，存储层级与流水由程序员标

TileLang 和 Triton 一样以 block 为单位写，但多暴露了几样东西：block 里有多少个线程、一块数据放在 shared 还是寄存器、流水有几级，都写在源码里。`example_gemm.py` 是同一个 GEMM：

```python title="examples/gemm/example_gemm.py（TileLang 0.1.12，节选）"
@tilelang.jit
def matmul(A, B, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32):
    M, N, K = T.const("M, N, K")

    A: T.Tensor((M, K), dtype)
    B: T.Tensor((K, N), dtype)
    C = T.empty((M, N), dtype)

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

    return C
```

**说明**：

- [`T.Kernel` 给出 grid 和每个 block 的线程数](#kernel)：grid 是 `(N / block_N, M / block_M)`，`threads=128` 是 4 个 warp。Triton 的 `num_warps` 是一个旋钮，这里线程数是 kernel 的一部分；
- [`alloc_shared` 与 `alloc_fragment`](#alloc) 显式指定存储层级：A、B 的 tile 放 shared，累加器 `C_local` 放寄存器 fragment。`C_local` 在源码里是整块 `(block_M, block_N)`，每个线程实际持有其中哪些元素由编译器的布局推断决定；
- [`T.Pipelined(…, num_stages=3)`](#pipe) 标出这个循环要做 3 级流水，编译器负责把 `T.copy` 变成异步拷贝、插入等待；
- [`T.copy` 是块级拷贝](#copy)：给出起点坐标，形状取目标 buffer 的形状，越界部分由编译器加谓词；
- [`T.gemm`](#gemm) 是块级矩阵乘：操作数在 shared、累加器在 fragment，A100 上展开成 `ldmatrix` + `mma`。

这 18 行（不算空行）对应七个决定：程序员给 ①（`block_M` 等）、⑥ 里的线程数、⑦ 的流水级数，并且显式决定了每块数据放哪一级存储；②、③、④、⑤ 和 `mma` 的选择交给编译器。

### 1. 编译器替程序员推出布局

CUDA 这边的编译流水线写在 `tilelang/cuda/pipeline.py` 的 `CUDAPassPipelineBodyPrologue` 里，和七个决定相关的几个 pass 依次是：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：TileLang 把块级 GEMM 下降成 CUDA C++ 的几个关键 pass
flowchart TB
    TIR["<b>块级 TIR</b><br/>• T.copy、T.gemm、T.Parallel 是 tile 算子<br/>• buffer 带 shared.dyn / local.fragment 作用域"]
    PP["<b>PipelinePlanning、InjectSoftwarePipeline</b><br/>• 按 num_stages 给循环体分 stage<br/>• 多开几份 shared buffer 轮转"]
    LI["<b>LayoutInference</b><br/>• 从 T.gemm 推出 fragment 与 shared 的布局<br/>• 再传播到读写同一 buffer 的 T.copy、T.Parallel"]
    LT["<b>LowerTileOp</b><br/>• T.gemm 下降成 ldmatrix + mma 宏<br/>• T.copy 下降成向量化的 cp.async 或普通读写"]
    CG["<b>codegen_cuda</b><br/>• 生成 CUDA C++，模板头文件引用 CuTe<br/>• nvcc 或 NVRTC 编到 PTX、cubin"]
    TIR --> PP --> LI --> LT --> CG
```

**说明**：

- **LayoutInference 是 TileLang 的核心**：`T.gemm` 的实现按 target 注册（`tilelang/tileop/gemm/registry.py`），它的 `infer_layout` 给 A、B 的 shared buffer 和 C 的 fragment 各返回一个布局，这个布局再沿着数据流传给读写同一 buffer 的其他语句。程序员写 `C_local[i, j]`，编译器知道第 `(i, j)` 个元素在哪个线程的第几个寄存器里；
- 注意顺序：**流水先排，布局后推**。源码里的注释写明，PipelinePlanning 与 InjectSoftwarePipeline 放在 LayoutInference 之前，是为了让推布局时看到的就是排好流水之后的结构；
- 推出来的布局不满意可以自己写：同一个目录的 `example_gemm_intrinsics.py` 用 `T.annotate_layout({A_shared: make_swizzle_layout(A_shared), …})` 指定 shared 的 swizzle，用 `T.use_swizzle(panel_size=10)` 调整 block 的光栅化顺序以提高 L2 命中；
- 还可以一路写到指令：同一个示例用 `TensorCoreIntrinEmitter` 的 `ldmatrix_a`、`ldmatrix_b`、`mma`、`stmatrix` 逐条发指令，A、B、C 都从 `T.alloc_local` 的寄存器数组里取。**TileLang 的程序员可以从 block 级一直写到线程级**，Triton 不行，这一点和 Gluon 相同；
- 生成的是 CUDA C++ 源码而不是直接生成 PTX，`kernel.get_kernel_source()` 可以打印出来；它 `#include` 的模板头文件（`src/tl_templates/cuda/`）里用到 CuTe 的 `mma_atom` 等组件。同一个前端还有 HIP（AMD）、Metal 与 CuTe DSL 后端；昇腾的后端从 v0.1.15 起进了主仓，但只覆盖 Ascend 950，Atlas A2 / A3 仍在单独的仓库里（[《从 CUDA 到昇腾——用 Ascend C 重写一个算子》的「昇腾上的其他写法」一章](/ascend-cann-from-cuda-to-ascend-c.html#十昇腾上的其他写法triton-ascendtilelang-与-catlass)）。

### 2. 在 vLLM 里：DeepSeek V4 的 mHC

vLLM v0.35.0 用 TileLang 写了 DeepSeek V4 的 mHC 层，8 个 kernel 都在 `vllm/model_executor/kernels/mhc/tilelang_kernels.py`。

> [!NOTE] mHC 是什么
> mHC（Manifold-Constrained Hyper-Connections，流形约束的超连接）用来替代残差连接。普通残差只有一条残差流，每个子层做 `x ← x + F(x)`；超连接把它扩成 `hc_mult` 条并行的流，隐状态的形状是 `(tokens, hc_mult, hidden)`。每个子层前后各有一步按 token 计算的混合：前一步从各条流算出三组权重（把几条流合成子层的一个输入、决定输出分给各条流多少、流间的混合矩阵），后一步按这些权重更新各条流。混合矩阵用 Sinkhorn 迭代（轮流把行和、列和归一）压成行和、列和都约为 1 的双随机矩阵，名字里的「流形约束」指的就是这一步。只有一条流、三组权重都取 1 时，它就是普通残差。

这两步都是逐 token 的小计算，步骤多、每步数据少，适合各融成一个 kernel：

```python title="vllm/model_executor/kernels/mhc/tilelang_kernels.py：mhc_pre_big_fuse_tilelang（vLLM v0.35.0，节选）"
@tilelang_jit
def mhc_pre_big_fuse_tilelang(gemm_out_mul, gemm_out_sqrsum, hc_scale, ...):
    num_tokens = T.dynamic("num_tokens")
    # ...
    # !ref k
    with T.Kernel(num_tokens, threads=96) as i:
        # !ref frag +1
        rms = T.alloc_fragment(1, T.float32)
        mixes = T.alloc_fragment(hc_mult3, T.float32)
        T.clear(mixes)
        rms[0] = 0
        for i_split in T.serial(n_splits):
            rms[0] += gemm_out_sqrsum[i_split, i]
        rms[0] = T.rsqrt(rms[0] / rms_numel + rms_eps)
        for j in T.Parallel(hc_mult3):
            mixes[j] = 0
            for i_split in T.serial(n_splits):
                mixes[j] += gemm_out_mul[i_split, i, j]
            mixes[j] *= rms[0]
        mixes_shared = T.alloc_shared(hc_mult3, T.float32)
        T.copy(mixes, mixes_shared)
        # !ref tid
        if T.get_thread_binding() < 32:
            # Sinkhorn 归一化：T.Parallel 循环与 T.reduce_* 原语
            ...
```

**说明**：

- [一个 block 处理一个 token、96 个线程](#k)，grid 的大小 `num_tokens` 是运行时的动态值（`T.dynamic`）；
- [中间结果放寄存器 fragment，跨 warp 才落共享内存](#frag)：先在 fragment 里把 16 份部分和加起来、算出 `rsqrt`，再 `T.copy` 到共享内存给下一段用；
- [`T.get_thread_binding() < 32`](#tid) 让第一个 warp 单独做 Sinkhorn 归一化：块级写法里直接下到线程号，这是 TileLang 和 Triton 的一个区别。

**换来**：块级写法的简洁，加上存储层级、流水与布局的显式控制；多后端。**锁定**：版本变化快（vLLM v0.35.0 钉死 `tilelang==0.1.12`）；生成的是 CUDA C++，首次编译要走 `nvcc` 或 NVRTC；生态和调试工具比 Triton 小。

## 八、Helion 与 cuTile：比块还高一层

前面七种写法，程序员至少要说清「一个块处理哪块数据」。这一章的两种连这件事都可以少说一点：Helion 让 autotuner 决定怎么切，cuTile 让程序员写数组和 tile，剩下的交给 NVIDIA 自己的编译器。

### 1. Helion：写 PyTorch 操作，再说按什么切块

Helion 是 PyTorch 基金会的项目，vLLM v0.35.0 把 `helion==1.4.0` 放在可选依赖里，`vllm/kernels/helion/ops/` 下有 7 个算子（`rms_norm_dynamic_per_token_quant`、`fused_qk_norm_rope`、`per_token_group_fp8_quant` 等），每个带 H100、B200 的预调配置 JSON。同一个 GEMM 在 Helion 里是这样：

```python title="examples/matmul.py：Helion 的矩阵乘（Helion v1.4.0，节选）"
# !ref hk
@helion.kernel(static_shapes=True)
def matmul(x: Tensor, y: Tensor, epilogue=lambda acc, tile: acc) -> Tensor:
    m, k = x.size()
    k2, n = y.size()
    out = torch.empty(
        [m, n], dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
    )
    # !ref htile
    for tile_m, tile_n in hl.tile([m, n]):
        # !ref hacc
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            # !ref hdot
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = epilogue(acc, (tile_m, tile_n))
    return out
```

**说明**：

- [`@helion.kernel`](#hk) 标注的函数仍是普通 Python 函数，可以直接调用。`static_shapes=True` 是说按具体形状特化（示例的注释写明这对 matmul 有性能好处）；
- [`hl.tile([m, n])`](#htile) 是「按什么切」而不是「切成多大」：**tile 的大小不写在源码里**，由 autotuner 搜；外层这个循环映射到 grid，内层 `hl.tile(k)` 是 kernel 里的 K 循环；
- [累加器是一个 `float32` 的块](#hacc)，形状由两个 tile 变量给出，和 Triton 的 `tl.zeros` 同一层意思；
- [乘加写成 `torch.addmm`](#hdot)：kernel 里写的是 PyTorch 算子，由 Helion 映射到 Triton 的 `tl.dot`。

剩下六个决定全部不在源码里。Helion 的 README 把 autotuner 搜的东西列成一张清单：tile 的维数（1D 还是 2D）、tile 大小、循环顺序、索引方式（指针、block pointer 还是 TensorDescriptor）、`num_warps`、`num_stages`、warp 特化、展开因子。**Triton 里三个要程序员给的数，在 Helion 里也是搜出来的**；要写死就用 `config=` 参数传一个 `helion.Config`。

编译路径是「生成 Triton 源码，再由 Triton 编译」：README 写明一个 Helion kernel 总是编成恰好一个 GPU kernel。它还有两个实验后端：Triton-TileIR（给 Blackwell）和 CuTe DSL（`HELION_BACKEND=cute`，要 CUDA 13 以上）。

**换来**：kernel 的主体就是 PyTorch 代码，会写模型就能写；调优不用人工试，autotuner 连 tile 大小都搜。**锁定**：搜索要时间，结果要按型号存下来（vLLM 就是这么做的）；性能上限是 Triton 的上限；写不出 Triton 写不出的结构。

### 2. cuTile：NVIDIA 自己的块级 Python

cuTile 是 CUDA Toolkit 自带的 Tile 编程模型的 Python 写法（包名 `cuda-tile`，`import cuda.tile as ct`）。它和 Triton 的相似之处是都只写块级；不同之处是数据不以指针加偏移表达，而是**数组加 tile 坐标**：

```python title="samples/MatMul.py：cuTile 的矩阵乘 kernel（NVIDIA cutile-python，main 分支，节选）"
# !ref ck
@ct.kernel(num_ctas=ct.ByTarget(sm_100=2))
def matmul_kernel(A, B, C, tm: ConstInt, tn: ConstInt, tk: ConstInt):
    GROUP_SIZE_M = 8
    M = A.shape[0]
    N = B.shape[1]
    # !ref cswz
    bidx, bidy = swizzle_2d(M, N, tm, tn, GROUP_SIZE_M)

    num_tiles_k = ct.num_tiles(A, axis=1, shape=(tm, tk))
    # !ref cacc
    accumulator = ct.full((tm, tn), 0, dtype=ct.float32)
    zero_pad = ct.PaddingMode.ZERO
    dtype = ct.tfloat32 if A.dtype == ct.float32 else A.dtype

    for k in range(num_tiles_k):
        # !ref cload +1
        a = ct.load(A, index=(bidx, k), shape=(tm, tk), padding_mode=zero_pad).astype(dtype)
        b = ct.load(B, index=(k, bidy), shape=(tk, tn), padding_mode=zero_pad).astype(dtype)
        # !ref cmma
        accumulator = ct.mma(a, b, accumulator)

    accumulator = ct.astype(accumulator, C.dtype)
    # !ref cstore
    ct.store(C, index=(bidx, bidy), tile=accumulator)
```

**说明**：

- [`@ct.kernel`](#ck) 的参数是编译提示而不是语义：`num_ctas=ByTarget(sm_100=2)` 的意思是在 Blackwell 上一个 cluster 用 2 个 CTA，别的架构不变；
- [block 的光栅化顺序自己算](#cswz)：`swizzle_2d` 把一维的 `ct.bid(0)` 按 `GROUP_SIZE_M = 8` 分组映射成二维坐标，和 Triton 教程里提高 L2 命中的那段是同一件事；
- [累加器是一个 tile](#cacc)：`ct.full((tm, tn), 0, dtype=ct.float32)`，FP16 输入也用 FP32 累加；FP32 输入时先转成 `tfloat32`，这样才会走 Tensor Core；
- [`ct.load` 用 tile 坐标取数](#cload)：`index=(bidx, k)` 是第几块而不是第几个元素，`shape=(tm, tk)` 是这一块多大，`padding_mode=ZERO` 让边界上不足一块的部分补零——**决定 ① 与边界处理在这一行写完，没有指针算术，也没有 mask**；
- [`ct.mma(a, b, acc)`](#cmma) 是 tile 级的乘加，文档写明它算 `(x @ y) + acc` 并保持 `acc` 的类型；
- [`ct.store` 同样按 tile 坐标写回](#cstore)。

tile 的大小由 host 侧按数据类型给：`A.dtype.itemsize == 2` 时 `(tm, tn, tk) = (128, 256, 64)`，否则 `(32, 32, 32)`；grid 是一维的 `ceil(m / tm) * ceil(n / tn)`，用 `ct.launch(stream, grid, kernel, args)` 启动。七个决定里，程序员给的是 ①（tile 形状）和一个光栅化顺序，②、③、④、⑤、⑥、⑦ 全部交给编译器——文档写明 tile 程序只表达块级并行，不暴露块内的线程。

**版本与硬件**：cuTile 随 CUDA Toolkit 的 Tile 支持发布，CUDA 13.2 起支持 compute capability 8.x（Ampere、Ada）与 10.x 以上（Blackwell）；13.2 的 `tileiras` 还不支持 Hopper，官方说后续版本补上。编译路径见[第十章](#十什么时候编译jit-与-aot)。

**换来**：NVIDIA 官方维护、随 CUDA 发布；写法比 Triton 还少一层（没有指针、没有 mask），边界补零是 `ct.load` 的一个参数。**锁定**：只在 NVIDIA；要较新的驱动（r580 以上）；交出去的决定最多，能调的只有 tile 形状和几个编译提示；现在还不支持 Hopper 这一代。
## 九、九种写法并排：七个决定各由谁做

### 1. 写到线程与布局的四种

| 决定 | CUDA C++ | CUTLASS C++（SM90 Builder） | CuTe DSL / FlyDSL | ThunderKittens |
|---|---|---|---|---|
| ① block tile 形状 | 手写常量 | 参数：`TileShape` | 参数：`cta_tiler` | 参数：tile 类型的尺寸 |
| ② 线程 ↔ 元素映射 | 手写索引公式 | Builder 选 `TiledMma` | 声明：线程布局、`partition` | 库：tile 类型内置 |
| ③ global → shared 搬运 | 手写 `cp.async` | Builder 选 TMA | 声明：`CopyG2SOp` Atom | 库：`warp::load`、`tma::load_async` |
| ④ shared 布局与 swizzle | 手写 `swz()` | Builder 选 | 声明：`make_swizzle` | 库：shared tile 类型 |
| ⑤ shared → 寄存器 fragment | 手写 `ldmatrix` | Builder 选（`wgmma` 直接读 shared） | 声明：`LdMatrix` Atom | 库：`warp::load(rt, st)` |
| ⑥ mma 指令与 warp 排布 | 手写 `mma.sync`，手排 warp | Builder 选 | 声明：MMA Atom + `atom_layout` | 库：`mma_AB`；warp 分工手写 |
| ⑦ 流水深度与同步 | 手写 | Builder：`StageCountAuto` | 手写 `cp_async_wait_group` | 手写，或用 LCF 模板 |

Table: 写到线程与布局的四种写法，七个决定各由谁做

### 2. 写到块的五种

| 决定 | Triton | Gluon | TileLang | Helion | cuTile |
|---|---|---|---|---|---|
| ① block tile 形状 | 参数，可 autotune | `gl.constexpr` | 参数：`block_M` 等 | autotuner 搜 | 参数：`ct.load` 的 `shape` |
| ② 线程 ↔ 元素映射 | 编译器：`#blocked` / `#mma` | 手写 `BlockedLayout`、`DotOperandLayout` | 编译器：LayoutInference | autotuner + 编译器 | 编译器 |
| ③ global → shared 搬运 | 编译器 | 手写 `allocate_shared_memory` + `cp.async` | 编译器：`T.copy` 下降 | 编译器；索引方式 autotune | 编译器（`ct.load` 带 padding_mode） |
| ④ shared 布局与 swizzle | 编译器：`#shared` | 手写 `SwizzledSharedLayout` | 编译器，可 `T.annotate_layout` | 编译器 | 编译器 |
| ⑤ shared → 寄存器 fragment | 编译器：`#dot_op` | 手写（layout 要对上 `mma_v2`） | 编译器，可用 intrinsics 写到指令 | 编译器 | 编译器 |
| ⑥ mma 指令与 warp 排布 | 编译器；`num_warps` 是参数 | 手写 `mma_v2` / `wgmma` / `tcgen05` | 编译器；`threads` 是参数 | autotuner 搜 `num_warps`、warp 特化 | 编译器 |
| ⑦ 流水深度与同步 | 参数：`num_stages` | 手写：缓冲块数、`wait_group` | 参数：`T.Pipelined` | autotuner 搜 | 编译器 |

Table: 写到块的五种写法，七个决定各由谁做

**说明**：

- 「手写」是程序员写出具体的代码；「声明」是程序员说用哪个 Atom、哪种布局，具体到每个线程的索引由库推出；「参数」是程序员给一个数；「编译器」「库」「Builder」「autotuner」是程序员不碰；
- **CuTe DSL 和 CuTe C++ 的程序员做同样多的决定**，差别在语言与编译方式，不在抽象层次；FlyDSL 之于 AMD 也是这个位置；
- **同样写到块，交出去的多少差了三档**：cuTile 和 Helion 交得最多（Helion 连 tile 大小都交给 autotuner），Triton 留三个数，TileLang 留线程数、存储层级与流水级数，Gluon 把 layout 和异步拷贝全要回来——**Gluon 名义上是块级写法，实际落在第一张表那一边**；
- ThunderKittens 把 ②、④、⑤ 封进 tile 类型，⑦ 与 warp 分工留给程序员，正好和 Triton 相反：Triton 把流水做成参数、把线程映射交给编译器。

### 3. 换来什么、锁定什么

| 写法 | 程序员写到 | 换来 | 硬件覆盖 | 调优方式 |
|---|---|---|---|---|
| CUDA C++ | 单个线程 | 一切都能控制，任意 PTX | NVIDIA；经 HIP 可移植到 AMD | 手改代码、Nsight Compute |
| CUTLASS / CuTe C++ | 线程—值布局（类型） | cuBLAS 一级的性能；新硬件特性最早可用 | NVIDIA，按架构出实例 | 模板参数实例化，`cutlass_profiler` |
| CuTe DSL | 线程—值布局（Python 对象） | CuTe 的表达力 + Python 的迭代速度 | NVIDIA，SM80 起 | 自己写搜索：遍历 tile、cluster 等参数 |
| FlyDSL | 线程 / wave（Python 对象） | 同上，在 AMD 这边 | AMD | 同上 |
| ThunderKittens | warp 的寄存器 tile | tile 原语读起来像伪代码；Hopper / Blackwell 特性开箱即用 | NVIDIA，主要是 H100、B200；AMD 是 HipKittens | 手调模板参数 |
| Triton | block tile | 30–60 行一个 kernel；Inductor 也生成它 | NVIDIA、AMD | `@triton.autotune`，按型号存配置 |
| Gluon | block tile，但 layout 全写出来 | 不换工具链就能把编译器的决定要回来 | NVIDIA（AMD 也在同一仓库里） | 手改 layout 与流水 |
| TileLang | block tile，可下到线程 | 块级简洁 + 存储层级、流水、布局可控 | NVIDIA、AMD、Metal；昇腾在单独仓库 | `AutoTuner`，也可手动标布局 |
| Helion | PyTorch 操作 + 怎么切块 | 会写模型就能写 kernel；连 tile 大小都不用定 | 跟后端走（Triton，实验性的 TileIR 与 CuTe） | autotuner 搜，结果按型号存 |
| cuTile | 数组与 tile 坐标 | 官方维护、随 CUDA 发布；没有指针和 mask | NVIDIA：Ampere、Ada、Blackwell（13.2 还没有 Hopper） | tile 形状 + 几个编译提示，可搜 |

Table: 九种写法的抽象层次、硬件覆盖与调优方式

**规律是：写得越往下，能控制的越多，被锁定的也越多**。CUDA C++ 与 CUTLASS 把一个 kernel 锁在 NVIDIA 的一代架构上；Triton、Helion、cuTile 用编译器换来简洁，代价是那几个决定不再归程序员；CuTe DSL、ThunderKittens、Gluon、TileLang 处在中间，各自换掉的是语言、是写法、还是只换掉「谁来定 layout」这一件事。

## 十、什么时候编译：JIT 与 AOT

### 1. CuTe DSL：同一份 Python 跑两遍

`@cute.jit` / `@cute.kernel` 装饰的函数不是普通 Python。CUTLASS v4.7.1 的文档 `cute_dsl_general/dsl_code_generation.rst` 把编译分成三个阶段：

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

Triton、Gluon、TileLang、Helion 也都是「Python 跑两遍」：先在 host 上把源码变成 IR 或另一种源码，再把编出来的 kernel 发到 GPU 上跑。

### 2. 谁生成 PTX

九种写法最后都要变成 PTX，再由 `ptxas` 汇编成 SASS，区别在中间经过什么：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：九种写法各自从源码到 PTX 的路径，以及谁在什么时候编译
flowchart TB
    subgraph AOT["构建时由 nvcc 编译"]
        direction TB
        CU["<b>CUDA C++</b><br/>• .cu 源码"]
        CT["<b>CUTLASS / CuTe C++</b><br/>• 模板在 nvcc 里实例化"]
        TK["<b>ThunderKittens</b><br/>• 头文件库，就是 .cu"]
    end
    subgraph JIT["首次调用时编译"]
        direction TB
        DSL["<b>CuTe DSL</b><br/>• AST 改写 + 追踪<br/>• MLIR 的 cute、cute_nvgpu 方言"]
        TR["<b>Triton、Gluon</b><br/>• TTIR → TTGIR<br/>• LLVM IR"]
        HL["<b>Helion</b><br/>• 生成 Triton 源码<br/>• 先 autotune，再走 Triton 这条路"]
        TL["<b>TileLang</b><br/>• TVM TIR + LayoutInference<br/>• 生成 CUDA C++ 源码"]
        CTL["<b>cuTile</b><br/>• Tile IR<br/>• tileiras 编译"]
    end
    NVCC["<b>nvcc 前端</b><br/>• C++ 编到 PTX"]
    NVRTC["<b>nvcc 或 NVRTC</b><br/>• 运行时编 CUDA C++"]
    PTX["<b>PTX</b><br/>• 虚拟指令集"]
    SASS["<b>ptxas → SASS</b><br/>• 按 sm_80 / sm_90a / sm_100a 各出一份"]
    CU --> NVCC
    CT --> NVCC
    TK --> NVCC
    TL --> NVRTC
    HL --> TR
    NVCC --> PTX
    NVRTC --> PTX
    DSL -->|"MLIR 下降到 PTX"| PTX
    TR -->|"LLVM NVPTX 后端"| PTX
    CTL -->|"tileiras，依赖 ptxas 与 libnvvm"| PTX
    PTX --> SASS
```

**说明**：

- 生成 PTX 的有四家：`nvcc` / NVRTC 的 C++ 前端（CUDA C++、CUTLASS、ThunderKittens，以及 TileLang 生成的 CUDA C++）、MLIR 的下降流水线（CuTe DSL）、LLVM 的 NVPTX 后端（Triton、Gluon，以及编成 Triton 的 Helion）、NVIDIA 的 Tile IR 编译器 `tileiras`（cuTile）；
- **TileLang 是 JIT 的，但它生成的是 CUDA C++，最后仍走 C++ 编译器**；**Helion 是 JIT 的，但它生成的是 Triton 源码，最后走 Triton 那条路**。「什么时候编译」和「谁生成 PTX」是两个问题；
- `ptxas` 是所有路径的最后一站，它做寄存器分配与指令调度。[《Triton——块级编程与编译器的边界》的「差距从哪里来」一节](/triton-block-level-programming.html#2-差距从哪里来看哪个数)讲过，PTX 的写法会影响 `ptxas` 能调度出什么。

### 3. JIT 的代价与 AOT 的出口

构建时编译的写法要为每个目标架构各出一份 SASS 放进 fatbin，wheel 随架构列表变大；JIT 的写法只在用到的那张卡上编，代价挪到了运行时：

- **首次调用要等**：一个推理服务要在捕获 CUDA Graph 之前把这些 kernel 先跑一遍，否则第一个请求会卡在编译上。vLLM 为此有专门的预热代码（`vllm/model_executor/warmup/` 下就有 TileLang 的预热辅助）；
- **缓存按什么失效**：Triton 按源码 hash 与特化参数缓存在 `~/.triton/cache/`，换一个 Triton 版本、换一张卡都要重编；
- **autotune 还要再加一笔**：Helion 这类把 tile 大小也交给搜索的写法，第一次跑要搜几十上百个配置，所以 vLLM 把搜好的配置按 GPU 型号存成 JSON 随包发布。

JIT 不是只能 JIT。**CuTe DSL 从 4.x 起支持 AOT 导出**：文档的「Ahead-of-Time (AOT) Compilation」一章写明它能「编一次、交叉编译到多个 GPU 架构」，用 `export_to_c` 导出一个 `.h` 和一个 `.o`，里面带 host 入口函数与 fatbin，链进 C/C++ 工程直接调；另有一套 Apache TVM FFI 的 ABI，给 PyTorch、JAX 这类框架用。cuTile 也能用 `cuda.tile.compilation.export_kernel()` 导出 cubin 或 Tile IR 字节码。**所以「Python 写法 = 必须 JIT」不成立**，默认是 JIT，要去掉首次调用的延迟就导出来。

## 十一、怎么选

把[《Triton——块级编程与编译器的边界》的「什么时候值得手写」一节](/triton-block-level-programming.html#3-什么时候值得手写)那棵树的「手写」一支展开，就是这九种写法的选择：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：一个新 kernel 选哪种写法的决策树
flowchart TB
    Q0{"要跑 NVIDIA 之外的硬件？"}
    Q1{"memory-bound 的融合算子？"}
    Q2{"要编译器没暴露的结构？"}
    Q3{"只差 layout 与流水这几项？"}
    Q4{"愿意维护 C++ 模板？"}
    Q5{"要 Python 的迭代速度？"}
    TRI["<b>Triton</b><br/>• 或先交给 torch.compile<br/>• NVIDIA、AMD 都能跑<br/>• 懒得调参可以用 Helion"]
    TLG["<b>TileLang</b><br/>• 块级写法<br/>• 存储层级与流水自己标<br/>• AMD、Metal 也有后端"]
    GLU["<b>Gluon</b><br/>• 同一个编译器往下一层<br/>• layout 与异步拷贝自己写"]
    CUT["<b>CUTLASS / CuTe C++</b><br/>• 或纯 CUDA C++<br/>• 构建时编译，按架构出实例"]
    DSL["<b>CuTe DSL</b><br/>• 和 CuTe C++ 同样的控制力<br/>• AMD 上的对应物是 FlyDSL"]
    TKS["<b>ThunderKittens</b><br/>• tile 原语，Hopper / Blackwell"]
    Q0 -->|"是"| Q1
    Q0 -->|"否"| Q1
    Q1 -->|"是"| TRI
    Q1 -->|"否：GEMM、attention 类"| Q2
    Q2 -->|"否"| TRI
    Q2 -->|"是"| Q3
    Q3 -->|"是"| GLU
    Q3 -->|"否：存储层级与流水都要管"| Q4
    Q4 -->|"是"| CUT
    Q4 -->|"否"| Q5
    Q5 -->|"是"| DSL
    Q5 -->|"否：只要 tile 原语"| TKS
    Q3 -.->|"跨硬件，又不想写 C++"| TLG
```

**说明**：

- **第一问是硬件**：Triton 在 NVIDIA 和 AMD 上同源，TileLang 还多了 Metal 和单独仓库里的昇腾后端；CUDA C++、CUTLASS、CuTe DSL、ThunderKittens、cuTile 都只在 NVIDIA 一侧，FlyDSL 只在 AMD 一侧；
- **memory-bound 的融合算子**按[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)的结论，访存做对就到顶了，没有 10% 可榨，用最便宜的写法。这一支里 Helion 和 cuTile 是比 Triton 还省事的选项：前者连分块参数都不用定，后者不用写指针和 mask；
- **「编译器没暴露的结构」**指 warp 特化、TMA 多播、cluster 和线程级的特殊处理。要的只是 layout、共享内存与流水这几项，Gluon 是代价最小的一步：不换语言、不换构建方式，只把这几个决定要回来；连存储层级和指令都要管，才往下走到 CuTe（C++ 或 Python）或 ThunderKittens；
- **CuTe C++ 与 CuTe DSL 的取舍不在性能，在团队**：C++ 进构建系统、编译慢但产物稳定；DSL 迭代快，要么接受首次调用的 JIT，要么用 AOT 导出。

不论选哪种，**每多一种写法，就多一套构建或 JIT 预热、一套测试与调优配置、一批能看懂它的人**。vLLM v0.35.0 同时用七种，是一个社区项目吸收各方贡献、又自己写新 kernel 的结果：FA4 随 flash-attention 项目而来，Helion 还只是可选依赖，而 CuTe DSL 已经有了 vLLM 自己的一批线性层 kernel 和公共工具包。一个算子团队自己押注时，常见的组合是「Triton 写融合算子 + 一种 CuTe 写热点 GEMM / attention」，新语言先在一两个 kernel 上证明收益。

## 十二、本文小结

- **七个决定**：一个 BF16 Tensor Core GEMM 要定 block tile、线程映射、global → shared 搬运、shared 布局与 swizzle、shared → fragment、`mma` 与 warp 排布、流水与同步。CUDA C++ 全部手写，约 150 行。
- **CUTLASS / CuTe C++**：每个决定是一个类型参数，SM90 上 `CollectiveBuilder` 按架构补齐搬运、fragment、`mma` 与流水级数；Ampere 上没有这一套。`nvcc` 构建时编译，`wgmma` 这类指令要 `sm_90a` 这种架构专属目标。
- **CuTe DSL 与 FlyDSL**：与 CuTe C++ 同构，程序员仍声明 Copy / MMA Atom、线程—值布局与 swizzle，流水手写；默认首次调用时 JIT，也可以 AOT 导出。vLLM v0.35.0 里不只有 FlashAttention 4，还有 vLLM 自己写的线性层 kernel；FlyDSL 是 AMD 上同一类写法。
- **ThunderKittens**：CUDA C++ 头文件库，shared tile 与寄存器 tile 是类型，fragment 与 swizzle 由库排；warp 分工与同步手写，或用 LCF 生产者—消费者模板；2.0 起主攻 H100 / B200。
- **Triton 与 Gluon**：Triton 的程序员只写 block 级张量代码，给 `BLOCK_*`、`num_warps`、`num_stages` 三类数，其余由 TTGIR 的 layout 决定；Gluon 用同一个编译器，把 layout、共享内存、异步拷贝、`mma` 指令都交还给程序员。
- **TileLang**：也写到 block tile，但 `threads`、`alloc_shared` / `alloc_fragment`、`T.Pipelined` 写进源码；流水先排、布局后推，可以用 `T.annotate_layout` 改写，也可以用 intrinsics 一路写到指令；生成 CUDA C++，再由 `nvcc` / NVRTC 编译；vLLM v0.35.0 的 mHC 用它。
- **Helion 与 cuTile**：Helion 写 PyTorch 操作加一句「按什么切块」，tile 大小、`num_warps`、流水级数都由 autotuner 搜，生成 Triton；cuTile 写数组与 tile 坐标，`ct.load` 的 `padding_mode` 顺手处理边界，经 Tile IR 下降，13.2 起覆盖 Ampere 到 Blackwell，暂不支持 Hopper。
- **什么时候编译**：构建时编译要为每个架构出一份 SASS；JIT 把代价挪到首次调用，服务要预热、要缓存、autotune 还要按型号存结果。CuTe DSL 与 cuTile 都能 AOT 导出，JIT 不是必须的。
- **怎么选**：跨硬件或 memory-bound → Triton / TileLang（嫌调参烦可以用 Helion）；要编译器没暴露的结构，先看是不是只差 layout 和流水，是就用 Gluon，不是就往下到 CuTe 或 ThunderKittens；每多一种写法都有构建、测试、人力的成本。

| 写法 | 程序员写到 | 谁生成 PTX | 何时编译 | 硬件 |
|---|---|---|---|---|
| CUDA C++ | 线程 | nvcc | 构建时 | NVIDIA |
| CUTLASS / CuTe C++ | 线程—值布局 | nvcc | 构建时 | NVIDIA |
| CuTe DSL | 线程—值布局 | MLIR 下降 | 首次调用，可 AOT 导出 | NVIDIA，SM80 起 |
| FlyDSL | 线程 / wave | AMD 工具链 | 首次调用 | AMD |
| ThunderKittens | warp 的寄存器 tile | nvcc | 构建时 | NVIDIA |
| Triton | block tile | LLVM NVPTX | 首次调用 | NVIDIA、AMD |
| Gluon | block tile + 自己写 layout | LLVM NVPTX | 首次调用 | NVIDIA、AMD |
| TileLang | block tile（可下到线程） | nvcc / NVRTC（经生成的 CUDA C++） | 首次调用 | NVIDIA、AMD、Metal |
| Helion | PyTorch 操作 + 切块方式 | 经 Triton | 首次调用 + autotune | 跟后端走 |
| cuTile | 数组与 tile 坐标 | tileiras（Tile IR） | 首次调用，可导出 cubin | NVIDIA，Ampere 起 |

Table: 本篇汇总：九种写法的抽象层次与编译路径

## 十三、自测

1. 第二章的七个决定里，Triton 的程序员直接给出的是哪几个？其余几个由什么决定？

   <details markdown="1"><summary>答案</summary>

   给出的是 ① block tile 形状（`BLOCK_M / N / K`）、⑥ 里的 warp 数（`num_warps`）和 ⑦ 的流水级数（`num_stages`），都可以交给 `@triton.autotune` 搜。② 线程映射、③ 搬运、④ swizzle、⑤ fragment 与 `mma` 指令的选择由编译器在 TTGIR 这一层用 `#blocked`、`#shared`、`#dot_op`、`#mma` 几种 layout 决定。

   </details>

2. CuTe DSL 和 CuTe C++ 相比，程序员少做了哪些决定？两者真正的差别在哪里？

   <details markdown="1"><summary>答案</summary>

   一个也没有少：两者编程模型同构，程序员同样要声明 Copy / MMA Atom、线程—值布局、swizzle，流水与同步同样手写。差别在语言和编译方式：DSL 用 Python 写，默认首次调用时经 AST 改写与追踪生成 MLIR，再编到 PTX，不需要 `nvcc` 和 C++ 模板；要去掉首次调用的 JIT，可以用 `export_to_c` 做 AOT 导出。

   </details>

3. Gluon 和 Triton 用同一个编译器，为什么还要有 Gluon？一个 Ampere 上的 `mma_v2` 调用，程序员要额外写出什么？

   <details markdown="1"><summary>答案</summary>

   Triton 把 layout、共享内存分配、异步拷贝都交给编译器，编译器选得不够好时程序员没有办法干预。Gluon 把这些暴露出来：tile 的 `BlockedLayout`、共享内存的 `SwizzledSharedLayout` 与缓冲块数、`cp.async` 的发射与 `wait_group` 都写在源码里。`mma_v2` 还要求累加器带 `NVMMADistributedLayout`（版本 2.0）、两个操作数带 `DotOperandLayout` 且 parent 指向同一个累加器 layout，对不上会直接断言失败。

   </details>

4. TileLang 的 `T.alloc_fragment((128, 128), T.float32)` 写的是一整块 128 × 128 的累加器，128 个线程里每个线程实际持有多少个元素？由谁决定每个线程持有哪些？

   <details markdown="1"><summary>答案</summary>

   128 × 128 / 128 = 128 个 FP32。每个线程持有哪些元素由 LayoutInference 决定：`T.gemm` 的实现按 target 注册，它的 `infer_layout` 按 `mma` 的 C fragment 布局给 `C_local` 一个布局，程序员写 `C_local[i, j]` 时编译器据此找到对应线程的寄存器。不满意可以用 `T.annotate_layout` 自己指定。

   </details>

5. Helion 的 matmul 里没有写 tile 大小，也没有写 `num_warps`。这些值从哪里来？代价是什么？

   <details markdown="1"><summary>答案</summary>

   来自 autotuner：源码里只写 `hl.tile([m, n])` 和 `hl.tile(k)`，说的是「按这两维切」，tile 的维数、大小、循环顺序、索引方式、`num_warps`、`num_stages`、warp 特化都由 autotuner 搜；也可以用 `config=` 传一个 `helion.Config` 写死。代价是第一次跑要搜，结果得按 GPU 型号存下来——vLLM 就把 7 个 Helion 算子的配置存成 H100、B200 两套 JSON 随包发布。

   </details>

6. ThunderKittens 和 Triton 在「交给库 / 编译器的决定」上正好相反，指的是什么？

   <details markdown="1"><summary>答案</summary>

   ThunderKittens 把线程映射、swizzle、fragment 布局（②、④、⑤）封进 tile 类型，流水与 warp 分工（⑦、⑥ 的分工部分）留给程序员手写或套 LCF 模板；Triton 把流水做成 `num_stages` 一个参数、warp 数做成 `num_warps`，而线程映射、swizzle、fragment 全由编译器决定，程序员摸不到。

   </details>

7. 九种写法里，哪几种的 PTX 是由 C++ 编译器生成的？TileLang 和 Helion 都是 JIT 的，为什么分属不同的路径？

   <details markdown="1"><summary>答案</summary>

   CUDA C++、CUTLASS / CuTe C++、ThunderKittens 与 TileLang。前三种在构建时由 `nvcc` 编译；TileLang 首次调用时先把 TIR 生成为 CUDA C++ 源码，再调用 `nvcc` 或 NVRTC 编到 PTX。Helion 同样是 JIT，但它生成的是 Triton 源码，走 LLVM 的 NVPTX 后端。另外两条路：CuTe DSL 经 MLIR 下降到 PTX，cuTile 经 Tile IR 由 `tileiras` 编译。

   </details>

8. 一个团队要写一个只在 H100 上跑、要用 TMA 多播与 warp 特化的 attention 变体，又不想维护 C++ 模板。按第十一章的决策树该选什么？代价是什么？

   <details markdown="1"><summary>答案</summary>

   不是 memory-bound、需要 Triton 没暴露的 TMA 多播与 warp 特化、不止差 layout 和流水、不维护 C++ 模板、要 Python 迭代速度 → CuTe DSL（只要 tile 原语、可以接受 C++ 也可以选 ThunderKittens）。代价：只能在 NVIDIA 上跑；依赖随 wheel 发布的闭源编译器；默认首次调用要 JIT，进 CUDA Graph 前要预热（或者 AOT 导出）；流水与 warp 分工仍要自己写，门槛和 CuTe C++ 相同。注意 cuTile 这时不在候选里：13.2 的 `tileiras` 还不支持 Hopper。

   </details>

[^q0]: 以 A100 上的 BF16 GEMM 为准，要做七个决定：block tile 形状、线程 ↔ 元素映射、global → shared 搬运、shared 布局与 swizzle、shared → 寄存器 fragment、`mma` 指令与 warp 排布、流水深度与同步。CUDA C++ 全部手写；CUTLASS C++ 把它们写成类型，SM90 的 `CollectiveBuilder` 按架构补齐搬运、fragment、`mma` 与流水级数；CuTe DSL（以及 AMD 上的 FlyDSL）一个也不少，只换成 Python 对象；ThunderKittens 把线程映射、swizzle、fragment 封进 tile 类型，流水与 warp 分工手写；Triton 只留 tile 形状、`num_warps`、`num_stages` 三类数，其余交给编译器的 layout；Gluon 用同一个编译器，但 layout、共享内存、异步拷贝、`mma` 指令都写回源码里；TileLang 写到 block tile，线程数、shared / fragment 的分配、流水级数写进源码，布局由 LayoutInference 推出、可以手动改；Helion 连 tile 大小都交给 autotuner；cuTile 只给 tile 形状和几个编译提示（[第二章](#二同一个-gemm-要做的七个决定)、[第九章](#九九种写法并排七个决定各由谁做)）。
[^q1]: PTX 由四家生成：C++ 编译器（`nvcc` / NVRTC，管 CUDA C++、CUTLASS、ThunderKittens，以及 TileLang 生成的 CUDA C++）、MLIR 下降流水线（CuTe DSL）、LLVM 的 NVPTX 后端（Triton、Gluon，以及编成 Triton 的 Helion）、NVIDIA 的 Tile IR 编译器 `tileiras`（cuTile），最后都由 `ptxas` 出 SASS。构建时编译要按架构各出一份 SASS；JIT 把代价挪到首次调用，服务要预热、缓存按版本与硬件失效、autotune 的结果要按型号存，CuTe DSL 与 cuTile 都能 AOT 导出来避开这一段。选法：跨硬件或 memory-bound 用 Triton / TileLang（嫌调参烦用 Helion）；要编译器没暴露的结构，只差 layout 和流水就用 Gluon，连存储层级和指令都要管就到 CuTe（C++ 或 DSL，看团队）或 ThunderKittens；每多一种写法就多一套构建 / 预热、测试与人力（[第九章](#九九种写法并排七个决定各由谁做)、[第十章](#十什么时候编译jit-与-aot)、[第十一章](#十一怎么选)）。
