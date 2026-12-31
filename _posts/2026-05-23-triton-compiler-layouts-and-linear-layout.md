---
layout: post
series: ml-compilers
title: "ML 编译器内部（07）：Triton 编译器（三）——layout 系统与 Linear Layout"
subtitle: "The Triton Compiler III: the Layout System and Linear Layouts"
tags: [Compiler, MLIR, Triton, GPU, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-23
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 Triton v3.8.0（2026-08-28）发布于本文日期之后。

到[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)为止，matmul kernel 的 IR 里没有「线程」这个概念：`tensor<128x32xbf16>` 就是 4096 个元素，`tt.load` 就是「把这 4096 个元素读进来」。GPU 上执行它的是 4 个 warp、128 个线程，每个线程要负责 32 个元素。**哪个线程负责哪 32 个**，TTIR 没有写，编译器必须决定。Triton 用来表达和推理这个决定的机制叫 **layout**。

nvcc 把线程映射交给程序员（`threadIdx.x` 是你写的），IREE、XLA 把它藏在某个 lowering pass 里。Triton 把它写进**类型**：`tensor<128x32xbf16, #blocked<…>>` 里的 `#blocked<…>` 精确规定了 4096 个元素怎样分给 4 个 warp、每 warp 32 个 lane、每线程若干寄存器，后面的 pass 都能看到它、改它、对它推理。

贯穿本文的核心问题是：

> **一个 `[64, 64]` 的 BF16 张量、`num_warps=4`，写出它默认 `#blocked` layout 的 Linear Layout 矩阵（哪些输入位映射到哪些输出位）。[^q0] 它到 `#nvidia_mma` 累加器 layout 的转换，为什么不能只用 warp 内 shuffle 完成，而必须经过 shared memory？从矩阵的哪一部分能看出来？[^q1]**

## 一、总览

本文按**一次 layout 决定的先后**组织：先看一个 layout 怎样规定谁持有哪个元素；再看两个 pass 怎样给 matmul 的每个张量选 layout。每个 pass 只管自己的 op，选完之后到处是 `convert_layout`；最后用一种统一的数学，算出每个转换要付多少代价。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：本篇主线：先看一个 layout 怎样规定谁持有哪个元素，再看两个 pass 怎样给 matmul 选 layout，最后用一种数学算出每次转换要多少代价
flowchart TB
    subgraph GS["谁持有哪个元素：layout 是硬件位置到下标的函数（第二、三章）"]
        direction TB
        C2["<b>layout 是什么（第二章）</b><br/>• 输入是线程和寄存器号，输出是张量下标<br/>• 同一行 32 个元素，可以分给 32 个线程，也可以分给 4 个<br/>• 写在类型里，只有 convert_layout 能改"]
        C3["<b>四种分布式 layout（第三章）</b><br/>• #blocked 由编译器选，只需定 sizePerThread 与 order<br/>• #nvidia_mma 由硬件规定，没得选<br/>• #slice、#dot_op 由另一个 layout 推出来"]
        C2 -->|"看它有哪几种写法"| C3
    end
    subgraph GD["谁来定：每个 pass 只管自己的 op，转换越插越多（第四至六章）"]
        direction TB
        C4["<b>初始 layout（第四章）</b><br/>• 每线程 1 个元素、行优先，不看访存<br/>• expand_dims 与 dot 的操作数各插一次转换<br/>• matmul 一共 16 个 convert_layout"]
        C5["<b>Coalesce（第五章）</b><br/>• 按 AxisInfo 让每线程拿满 128 bit<br/>• A 的一行从 32 个线程收到 4 个线程<br/>• 前后各插转换，16 变 23"]
        C6["<b>shared memory 的 layout（第六章）</b><br/>• 跨 warp 换数据要经过这里<br/>• 行优先放，8 行里每 4 行撞在同一组 bank<br/>• XOR 之后 8 行正好占满 32 个 bank"]
        C4 -->|"一次只读 2 字节"| C5
        C5 -->|"load 与 dot 要的不同，<br/>中间要倒一次手"| C6
    end
    C7["<b>Linear Layout：算出转换的代价（第七章）</b><br/>• 所有 layout 都是 GF(2) 上的线性映射，写成一张基向量表<br/>• 目标的逆复合源，得到每个元素搬到哪<br/>• 剩 lane 位走 shuffle，剩 warp 位走 shared memory<br/>• 64 × 64 的默认 layout 到 #mma，四分之三的元素要换 warp"]
    C3 -->|"看 pass 怎样选"| C4
    C6 -->|"每个转换到底多贵"| C7
    classDef gs fill:#e3f2fd,stroke:#1565c0,color:#222;
    classDef gd fill:#e8f5e9,stroke:#2e7d32,color:#222;
    classDef other fill:#fff3e0,stroke:#ef6c00,color:#222;
    class C2,C3 gs;
    class C4,C5,C6 gd;
    class C7 other;
```

**说明**：

- **layout 是什么**：先拿 A 的一行看两种分法差在哪，再给出定义，以及它为什么写进类型（[第二章](#二layout-是什么)）。
- **四种分布式 layout**：张量在寄存器里时的四种写法，以及每一种由谁规定（[第三章](#三四种分布式-layout)）。
- **初始 layout**：`ConvertTritonToTritonGPU` 给每个张量一个默认 layout，16 个转换各从哪来（[第四章](#四初始-layoutconverttritontotritongpu)）。
- **Coalesce**：只为 load 和 store 重选 layout，转换从 16 个变成 23 个（[第五章](#五coalesce为访存重选-layout)）。
- **shared memory 的 layout**：下标怎样对应到偏移，为什么要做 XOR swizzle（[第六章](#六shared-memory-的-layout)）。
- **Linear Layout**：把所有 layout 写成基向量表，算出每个转换走哪条路；核心问题的两问都在这一章回答（[第七章](#七linear-layout算出转换的代价)）。

全文跟着同一个元素走：matmul 的 A tile 是 `[128, 32]` 的 bf16，看它的第 11 行，重点看 `A[11, 13]`。它依次经过四个 layout：

| 走到哪一步 | 第 11 行在谁手上 | `A[11, 13]` 在哪 | 在哪一章 |
|---|---|---|---|
| 默认 `#blocked` | warp 3 的 32 个线程 T96–T127，每线程 1 个 | T109 的寄存器 2，记作 T109:2 | 二、四 |
| Coalesce 之后 | warp 1 的 T44–T47，每线程 8 个连续元素 | T45:5 | 二、三、五 |
| `#swizzled_shared` | 不属于任何线程，在 shared memory 的第 352–383 个元素 | 第 357 个元素 | 六 |
| `#dot_op`（累加器是 `[2, 2]` 的 `#mma`） | T12–T15 与 T44–T47 各一份 | T14:7 和 T46:7 | 三 |

Table: A 的第 11 行在四个 layout 里的位置

`Tt:r` 是线程 t 的第 r 个寄存器槽位，一个槽位放一个元素；线程号 = warp × 32 + lane。寄存器号、元素偏移都从 0 数起。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | layout 是什么 | 同一行的两种分法<br/>layout 是一个函数<br/>它决定哪四件事<br/>为什么写在类型里 |
| 三 | 四种分布式 layout | `#blocked` 的三层 tile 与智能构造<br/>回绕与复制<br/>`#slice`<br/>`#nvidia_mma` 的 fragment<br/>`#dot_op`<br/>每一种由谁规定 |
| 四 | 初始 layout | `getDefaultBlockedEncoding`<br/>`expand_dims` 的结果由输入推出<br/>`dot` 的操作数<br/>16 个转换的来历 |
| 五 | Coalesce | 目标与步骤<br/>代入 A、B、C<br/>load 取大、store 收紧<br/>16 变 23 |
| 六 | shared memory 的 layout | bank conflict<br/>XOR swizzle 的三个参数<br/>偏移 → 下标的方向<br/>`memdesc` 与其他几种 shared layout |
| 七 | Linear Layout | GF(2) 与基向量<br/>`[64, 64]` 的两张基向量表<br/>`#blocked` 怎样变成 LL<br/>复合、求逆、商<br/>转换的四种结局<br/>用 Python 核对 |
| 八 | 本文小结 |  |
| 九 | 自测 | 5 道题 |

Table: 本文的章节安排

源码：`include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td`、`lib/Dialect/TritonGPU/IR/Dialect.cpp`、`include/triton/Tools/LinearLayout.h`（头部四百行文档，Linear Layout 最好的说明）、`lib/Tools/LinearLayout.cpp`、`lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp`、`lib/Conversion/TritonToTritonGPU/`、`lib/Dialect/TritonGPU/Transforms/Coalesce.cpp` 与 `CoalesceUtils.cpp`、`lib/Analysis/Utility.cpp`（转换代价判定）、`bin/triton-tensor-layout.cpp`。文中的 IR 和 layout 表，是在 Linux CPU 机器上用 Triton v3.8.0 编译 `[128, 128, 32]` 的 matmul 得到的，目标 `cuda:80`，4 个 warp，不需要 GPU。

## 二、layout 是什么

### 1. 从「元素」到「线程持有的元素」

#### 1.1 同一行 32 个元素，两种分法

A tile 是 `[128, 32]`，一行 32 个 bf16，在显存里连续排着，共 64 字节。把这一行读进寄存器，至少有两种分法：

![A 的第 11 行，两种分法](/img/in-post/triton-compiler-layouts-and-linear-layout-row-two-ways.svg)

- **分法一**：32 个线程各拿 1 个元素，每个线程发一条 2 字节的 load；
- **分法二**：4 个线程各拿 8 个连续元素，每个线程发一条 16 字节的 load。`ld.global` 一条最宽就是 16 字节（128 bit），剩下 28 个线程可以去读别的行。

读的是同样的 64 字节，差别只在**谁拿哪几个**。这两种分法不是假设：分法一是编译器给的默认 layout（[第四章](#四初始-layoutconverttritontotritongpu)），分法二是 Coalesce 改过之后的（[第五章](#五coalesce为访存重选-layout)）。

#### 1.2 layout 是一个函数

把「谁拿哪几个」写成一个函数，就是 layout：

- **输入**是硬件位置：寄存器号、lane、warp、block（block 是集群里的第几个 CTA，本文都只有 1 个）；
- **输出**是张量下标：这个位置上放的是哪个元素。

代入一次：分法二里，位置（寄存器 5，lane 13，warp 1），也就是 T45:5，输出 `(11, 13)`。

也可以反过来问「`A[11, 13]` 在哪个线程手上」。Triton 选前一个方向，是因为一个元素可能有好几个线程持有（广播），反过来就不是函数了。总览的表里，`#dot_op` 那一行就有两个答案。

#### 1.3 它决定哪四件事

- 一条 `tt.load` 生成什么访存指令：相邻 lane 持有相邻元素 → 一条合并的向量访存；否则 → 分散的标量访存；
- 一个 `tt.reduce` 要不要跨线程通信：规约维度全在一个线程的寄存器里 → 纯寄存器运算；跨 lane → shuffle；跨 warp → shared memory；
- `tt.dot` 能不能直接喂 Tensor Core：`mma.sync` 要求操作数按固定的 fragment 布局在各 lane 的寄存器里，不满足就要先重排；
- 两个不同 layout 的张量做逐元素运算 → 必须先把一个转成另一个（`ttg.convert_layout`），代价从零到一次 shared memory 往返。

### 2. 为什么放在类型里

Triton 把 layout 作为 `RankedTensorType` 的 encoding（[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)），而不是 pass 内部的一张表。三个后果：

1. **每个 op 的每个操作数和结果都带 layout**，任何 pass 打开 IR 就能看到，不需要重算；`--mlir-print-ir-after-all` 出来的每一步 IR 都自带完整的线程映射。
2. **verifier 检查一致性**：`arith.addi %a, %b` 要求两个操作数类型相同，所以 layout 也必须相同；`tt.load` 的 `SameLoadStoreOperandsAndResultEncoding`；`tt.dot` 的结果与累加器同 layout。layout 不一致的 IR 是**非法**的，会在 pass 之后的 verifier 处报错，而不是生成错误的代码。
3. **改 layout 只有一种方式**：`ttg.convert_layout %x : tensor<…, #A> -> tensor<…, #B>`。其他 op 的输入和输出 layout 要么相同，要么按 op 自己的规则推出。[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)的 `RemoveLayoutConversions`，整个 pass 就围绕这一个 op。

第 3 条说的「按 op 自己的规则推出」，有这几类：`load` / `store` 的一头是内存；`reduce`、`expand_dims`、`trans`、`reshape`、`join`、`split`、`gather` 按各自的规则变换 layout；`dot` 的输入和输出 layout 也不同，因为硬件对两者的要求不同。它们改的是形状或含义，不会凭空给同一个张量换一种分法。

> [!NOTE] Java 经验参照：对象字段布局也是编译器定的，区别在它不是类型的一部分
> 「元素怎么排」这件事 JVM 里也有，只是轮不到开发者管：对象的字段顺序由虚拟机按对齐和压缩指针重排，想看真实布局要用 JOL（Java Object Layout）打印出来，就像后面用 `triton-tensor-layout` 打印一个 layout；`@Contended` 顶多给某个字段留一整条缓存行。
> 关键的不同在于**它是不是类型的一部分**。Java 的字段布局只存在于 JVM 内部，不出现在任何签名里，于是没有任何一段 Java 代码能对它做变换；Triton 把 layout 写进 `RankedTensorType`，于是 verifier 能检查它、pass 能传播和改写它、Gluon 甚至让用户直接写它。上面三条后果，根源都是这一点。

> [!NOTE] TTGIR 文件头里的四个模块属性
> `ConvertTritonToTritonGPU` 在模块上写四个属性，后面每个 pass 都从这里读：
>
> ```mlir
> module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32,
>                    ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
> ```
>
> `num-warps` 是用户传的；`threads-per-warp` 在 NVIDIA 上是 32，在 AMD 上是 64 或 32，由架构决定；`num-ctas` 是 Hopper 起的集群大小；最后是目标架构。layout 里 `threadsPerWarp` 的乘积必须等于 `threads-per-warp`，`warpsPerCTA` 的乘积必须等于 `num-warps`。

## 三、四种分布式 layout

Triton 的 layout 分两族：

- **分布式**（distributed）：张量在寄存器里，每个线程持一部分。本章讲四种。
- **shared**：张量在 shared memory 里，描述的是偏移和下标的关系（[第六章](#六shared-memory-的-layout)）。

### 1. `#blocked`

Coalesce 之后，A 的 layout 是：

```text title="A 的 #blocked layout"
#ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
```

#### 1.1 三层 tile 一层套一层

四个参数里，前三个是三层 tile 的大小，最后一个是排列次序：

- **`sizePerThread`**：一个线程持有的小块，元素连续。这里是 1 行 × 8 列；
- **`threadsPerWarp`**：一个 warp 的 32 个线程排成几行几列。这里是 8 行 × 4 列；
- **`warpsPerCTA`**：4 个 warp 排成几行几列。这里是 4 行 × 1 列；
- **`order`**：哪一维变化最快。`[1, 0]` 是第 1 维（列）最快，也就是行优先。

三层乘起来，一趟覆盖 `[1 × 8 × 4, 8 × 4 × 1] = [32, 32]` 个元素。

![三层 tile，代入 A 的 layout](/img/in-post/triton-compiler-layouts-and-linear-layout-three-level-tile.svg)

#### 1.2 算一遍：T45 的寄存器 5 里是谁

1. 45 = 1 × 32 + 13，所以 warp 是 1，lane 是 13。
2. 13 = 3 × 4 + 1。一个 warp 里每行 4 个线程，所以 lane 13 在 warp 块的第 3 行、第 1 列。
3. 每个 warp 块高 8 行，行号 = 1 × 8 + 3 = 11。
4. 每个线程宽 8 列，列号 = 1 × 8 + 5 = 13。

得到 `A[11, 13]`。

#### 1.3 每线程连续几个元素，访存就有多宽

T45 的寄存器 0 到 7 正好是第 11 行的列 8 到 15，8 个 bf16 在显存里挨着，所以一条 128 bit 的 `ld.global` 就能取完。这是 `sizePerThread` 的意义：**每线程沿最快的维连续持有的元素数，决定了它能发多宽的向量访存**。同一行的另外三个线程 T44、T46、T47 各取 16 字节，四条合起来是连续的 64 字节。

> [!NOTE] 用 triton-tensor-layout 打印一个 layout
> Triton 源码构建后，`build/bin/` 下有一个 `triton-tensor-layout`，给它 layout 和张量类型，就打出每个元素在哪（不需要 GPU，macOS 上也能构建）。拿一个小的例子，每线程 2 个元素：
>
> ```bash
> triton-tensor-layout -l "#ttg.blocked<{sizePerThread=[1,2], threadsPerWarp=[4,8], warpsPerCTA=[2,1], order=[1,0]}>" -t "tensor<8x16xf32>"
> ```
>
> ```text
> [[ T0:0,  T0:1,  T1:0,  T1:1,  T2:0,  T2:1,  T3:0,  T3:1,  T4:0,  T4:1,  T5:0,  T5:1,  T6:0,  T6:1,  T7:0,  T7:1]
> [  T8:0,  T8:1,  T9:0,  T9:1, T10:0, T10:1, T11:0, T11:1, T12:0, T12:1, T13:0, T13:1, T14:0, T14:1, T15:0, T15:1]
> [ T16:0, T16:1, T17:0, T17:1, T18:0, T18:1, T19:0, T19:1, T20:0, T20:1, T21:0, T21:1, T22:0, T22:1, T23:0, T23:1]
> [ T24:0, T24:1, T25:0, T25:1, T26:0, T26:1, T27:0, T27:1, T28:0, T28:1, T29:0, T29:1, T30:0, T30:1, T31:0, T31:1]
> [ T32:0, T32:1, T33:0, T33:1, T34:0, T34:1, T35:0, T35:1, T36:0, T36:1, T37:0, T37:1, T38:0, T38:1, T39:0, T39:1]
> [ T40:0, T40:1, T41:0, T41:1, T42:0, T42:1, T43:0, T43:1, T44:0, T44:1, T45:0, T45:1, T46:0, T46:1, T47:0, T47:1]
> [ T48:0, T48:1, T49:0, T49:1, T50:0, T50:1, T51:0, T51:1, T52:0, T52:1, T53:0, T53:1, T54:0, T54:1, T55:0, T55:1]
> [ T56:0, T56:1, T57:0, T57:1, T58:0, T58:1, T59:0, T59:1, T60:0, T60:1, T61:0, T61:1, T62:0, T62:1, T63:0, T63:1]]
> ```
>
> 每个线程 2 个连续元素（`T0:0, T0:1`）；一个 warp 排成 4 行 × 8 个线程 = 4 行 × 16 列；第二个 warp（T32 起）接着排下 4 行。
>
> 加上 `--use-hw-view`，从硬件一侧打印同一个 layout：每个 warp 的每个寄存器一行，依次是 32 个 lane 持有的下标（下面省略了中间的 lane，箭头后的说明是加的）：
>
> ```text
> Warp0:
> (0, 0), (0, 2), (0, 4), ..., (0,14), (1, 0), (1, 2), ..., (3,14)     ← 寄存器 0：lane 0..31
> (0, 1), (0, 3), (0, 5), ..., (0,15), (1, 1), (1, 3), ..., (3,15)     ← 寄存器 1
> ```
>
> 看寄存器 0 那一行：相邻 lane 的下标差 2，并不相邻；相邻的是同一个 lane 的寄存器 0 和 1。所以每个线程发一条 64 bit 的访存（两个 f32），8 个 lane 合起来是连续的 64 字节。

### 2. 智能构造：只需给 `sizePerThread` 与 `order`

四个参数里通常只有两个是「选择」，另两个是推出来的。`BlockedEncodingAttr::get(ctx, shape, sizePerThread, order, numWarps, threadsPerWarp, cga)` 这个 builder（`TritonGPUAttrDefs.td` 里的 `AttrBuilder`）从 shape 推 `threadsPerWarp` 与 `warpsPerCTA`：

```cpp title="AttrBuilder 从 shape 推 threadsPerWarp 与 warpsPerCTA"
unsigned remainingLanes = numThreadsPerWarp;        // 32
unsigned remainingThreads = numWarps * numThreadsPerWarp;   // 128
unsigned remainingWarps = numWarps;                 // 4
// 从最快变化的维开始
for (unsigned d = 0; d < rank - 1; ++d) {
  unsigned i = order[d];
  unsigned threadsPerCTA = clamp(remainingThreads, 1, max(1, shapePerCTA[i] / sizePerThread[i]));   // 这一维最多需要几个线程
  threadsPerWarp[i] = clamp(threadsPerCTA, 1, remainingLanes);            // 先用 lane
  warpsPerCTA[i] = clamp(threadsPerCTA / threadsPerWarp[i], 1, remainingWarps);   // lane 不够再用 warp
  remainingWarps /= warpsPerCTA[i]; remainingLanes /= threadsPerWarp[i]; remainingThreads /= threadsPerCTA;
  ...
}
// 最慢的维吃掉剩下的全部 lane 和 warp
threadsPerWarp[order[rank - 1]] = numThreadsPerWarp / prevLanes;
warpsPerCTA[order[rank - 1]] = numWarps / prevWarps;
```

拿两个 tile 逐步代入，`sizePerThread` 都是 `[1, 8]`，`order` 都是 `[1, 0]`，一共 32 个 lane、4 个 warp：

| tile | 维 | 这一维要几个线程 | 给几个 lane | 给几个 warp | 剩下的 lane、warp |
|---|---|---:|---:|---:|---|
| A `[128, 32]` | 1（最快） | 32 ÷ 8 = 4 | 4 | 1 | 8、4 |
| ^^ | 0（最慢） | 剩下的全给它 | 8 | 4 | 1、1 |
| B `[32, 128]` | 1（最快） | 128 ÷ 8 = 16 | 16 | 1 | 2、4 |
| ^^ | 0（最慢） | 剩下的全给它 | 2 | 4 | 1、1 |

Table: 智能构造对 A 与 B 的每一步

- A 得到 `threadsPerWarp = [8, 4]`、`warpsPerCTA = [4, 1]`。一行正好 4 个线程 × 8 个元素 = 32 列，没有浪费。
- B 得到 `threadsPerWarp = [2, 16]`、`warpsPerCTA = [4, 1]`。一行 128 列，要 16 个线程。

这个算法的目标是：**让最快的维被尽量少的线程刚好铺满，剩下的线程堆到慢的维上去**。

### 3. 回绕与复制

layout 一趟覆盖的 tile 和张量的 shape 未必相等。

**1、tile 小于 shape：多铺几趟。** 这是常态。A 的一趟是 `[32, 32]`，张量是 `[128, 32]`，要铺 4 趟，每趟每线程多 8 个寄存器，所以每线程持有 32 个元素。第 11 行在第 0 趟；第 43 行（11 + 32）还是 T44–T47 持有，用的是下一组寄存器 8–15。铺的次序按 `order`。

**2、tile 大于 shape：多出来的线程回绕。** 把 A 的 `threadsPerWarp` 改成 `[4, 8]`，第 1 维就覆盖 8 × 8 = 64 列，而张量只有 32 列。第 32–63 列的线程**回绕**（wrap）到第 0–31 列，拿到前面线程那一份的**副本**：

| 第 11 行的列 | 0–7 | 8–15 | 16–23 | 24–31 |
|---|---|---|---|---|
| 前 4 个线程 | T88 | T89 | T90 | T91 |
| 回绕的 4 个线程 | T92 | T93 | T94 | T95 |

Table: `threadsPerWarp` 写成 `[4, 8]` 时，第 11 行每个元素有两个线程持有

副本不是错误，但是浪费：这些线程做的访存和运算都是重复的。[《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)画过这张图。智能构造按 shape 算需要几个线程、不多给，就是为了避免它。

### 4. `#slice`

```text title="一个 #slice layout"
#ttg.slice<{dim = 1, parent = #blocked}>
```

`tt.reduce`（沿 dim 规约）的结果比输入少一维。它的 layout 是什么？Triton 不另选一个，而是**从父 layout 去掉那一维**：`#slice<{dim = 1, parent = P}>` 作用在 `[128]` 上，等价于把 P 作用在 `[128, ?]` 上，再把第 1 维压掉。原来一行里的所有线程，现在持有**同一个**元素（复制）。`TritonGPUAttrDefs.td` 里的例子：

![#slice 从父 layout 去掉一维](/img/in-post/triton-compiler-layouts-slice.svg)

压掉第 0 维后，一列上的 4 个线程 `{0, 4, 8, 12}` 共同持有结果的第 0 个元素。

这样设计是因为**规约的 lowering 需要知道输入的哪些线程要合并到一起**：`#slice` 把这个信息直接写在结果的类型里。反过来，`tt.expand_dims` 多出一维，它的输入 layout 就是结果的 `#slice`（[第四章第 2 节](#2-expand_dims结果的-layout-由输入推出)）。

### 5. `#nvidia_mma`

#### 5.1 fragment：Tensor Core 把结果放在哪

`mma.sync` 是一个 warp 的 32 个 lane 合起来执行的一条指令。它的输入和输出都不在某一个线程手上，而是分散在 32 个 lane 的寄存器里；每个 lane 手上的那几个数，叫它的 **fragment**。哪个 lane 拿哪几个数，由硬件规定。

以 `mma.m16n8k16` 为例，它的结果 C 是 16 行 × 8 列个 f32，共 128 个，每个 lane 拿 4 个：

![m16n8 累加器在 32 个 lane 上的分布](/img/in-post/triton-compiler-layouts-mma-m16n8-acc.svg)

lane t 持有 `(t / 4, (t % 4) × 2 + {0, 1})` 和 `(t / 4 + 8, …)`，除法取整。这就是 PTX ISA 手册里 `mma.m16n8k16` 的 C fragment 图，编译器没有选择余地。

`#nvidia_mma` 把这个硬件规定写成一个 layout 属性，于是它能和别的 layout 做同样的运算（转换、比较）：

```text title="一个 #nvidia_mma layout"
#ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
```

- `versionMajor`：1 是 Volta，2 是 Ampere 的 `mma.sync`，3 是 Hopper 的 `wgmma`。Blackwell 的 `tcgen05` 不用这个属性，它的累加器放在专门的 Tensor Memory 里；
- `instrShape = [16, 8]`：一条 `mma.m16n8k16` 的 C 矩阵形状；
- `warpsPerCTA = [2, 2]`：4 个 warp 在 M × N 上怎样排。

#### 5.2 更大的张量怎么铺

一条指令只算 16 × 8。更大的累加器按 `warpsPerCTA` 排好 4 个 warp，再重复若干次：

- `[64, 64]`、`warpsPerCTA = [2, 2]`：一趟覆盖 32 × 16，铺 2 × 4 = 8 趟，每线程 8 × 4 = 32 个 f32；
- `[128, 128]`：铺 4 × 8 = 32 趟，每线程 32 × 4 = 128 个 f32。每个 warp 一共负责 64 × 64 = 4096 个元素。

每线程 128 个寄存器只为放累加器，这就是[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)说的「累加器是最大的寄存器消耗者」的具体数字。

### 6. `#dot_op`

```text title="一个 #dot_op layout"
#ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
```

这是 `tt.dot` 的**输入**所要求的 layout，`opIdx = 0` 是 A，`opIdx = 1` 是 B。它不是独立选的，而是由累加器的 layout（`parent`）推出来。

#### 6.1 先定哪些 warp 要这一行

`C[i, j]` 等于 A 的第 i 行乘 B 的第 j 列。所以一个 warp 负责 C 的哪几行，就必须持有 A 的那几行，而且是**整行**。

代入 `warpsPerCTA = [2, 2]`：warp 0 和 warp 1 沿列并排，都负责 C 的第 0–15 行，只是列不同。所以 A 的第 11 行，两个 warp 各要一份（B 同理，按列分）：

![第 11 行在 #dot_op 里有两份](/img/in-post/triton-compiler-layouts-and-linear-layout-dot-op-two-copies.svg)

#### 6.2 再定 warp 里的哪个 lane

每个 lane 拿哪几个，要和 `mma.sync` 的 A fragment 图一致。`kWidth` 是每个线程沿 K 维连续持有的元素数，等于一个 32 位寄存器能装几个：bf16 是 2，FP8 是 4。它也决定了用 `ldmatrix` 从 shared memory 取操作数时的粒度。

算一遍 T14:7：lane 14 = 3 × 4 + 2，所以是第 3 行、第 2 组列（列 4–5）；寄存器 7 = 4 + 2 + 1，三位依次让列加 8、行加 8、列加 1。合起来是行 3 + 8 = 11，列 4 + 8 + 1 = 13。寄存器的每一位各管一件事，这一点在[第七章](#七linear-layout算出转换的代价)会变成一套通用的算法。

`ConvertTritonToTritonGPU` 就给 `tt.dot` 的操作数插 `convert_layout` 到 `#dot_op`，做法见[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)。这时 `parent` 还是临时的 `#blocked`，要到[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)的 `AccelerateMatmul` 才换成 `#mma`。

### 7. 小结：四种 layout 各由谁规定

| layout | 由谁规定 | 编译器能选什么 | matmul 里谁用它 |
|---|---|---|---|
| `#blocked` | 编译器 | `sizePerThread` 与 `order`，其余由 shape 推出 | load、store、指针运算 |
| `#nvidia_mma` | 硬件的 fragment 图 | `instrShape`、`warpsPerCTA` | 累加器 C |
| `#slice` | 父 layout 去掉一维 | 不能选 | `expand_dims` 的输入、`reduce` 的结果 |
| `#dot_op` | 累加器的 layout 加硬件的 fragment 图 | 不能选 | `dot` 的操作数 A、B |

Table: 四种分布式 layout 各由谁规定

## 四、初始 layout：`ConvertTritonToTritonGPU`

### 1. 默认 layout：每线程 1 个元素，行优先

[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)讲了这个 pass 的 Dialect Conversion 骨架。TypeConverter 对每个没有 layout 的张量调用：

```cpp title="getDefaultBlockedEncoding"
BlockedEncodingAttr getDefaultBlockedEncoding(ctx, shape, numWarps, threadsPerWarp, numCTAs) {
  order = reverse(0..rank-1);           // 最后一维最快：行优先
  sizePerThread = 全 1;                 // 每线程 1 个元素
  return BlockedEncodingAttr::get(ctx, shape, sizePerThread, order, numWarps, threadsPerWarp, numCTAs);   // 智能构造
}
```

代入 matmul 的各种 shape，别名是编译输出里的真名：

| shape | 默认 layout | 一趟覆盖 |
|---|---|---|
| `[128, 32]`（A 的指针、数据） | `#blocked1 = <{[1, 1], [1, 32], [4, 1], [1, 0]}>` | 4 行 × 32 列，铺 32 趟 |
| `[32, 128]`（B） | `#blocked = <{[1, 1], [1, 32], [1, 4], [1, 0]}>` | 1 行 × 128 列，铺 32 趟 |
| `[128, 128]`（累加器、C、mask） | 同上 `#blocked` | 1 行 × 128 列，铺 128 趟，每线程 128 个寄存器 |
| `[128]`（`make_range`） | `#blocked2 = <{[1], [32], [4], [0]}>` | 128 个元素一趟 |

Table: matmul 各 shape 的默认 layout

这是**没有考虑任何访存信息**的 layout。A 的第 11 行落在 T96–T127 上，就是第二章的分法一：32 个线程各发一条 2 字节的 load，加起来才 64 字节。对 f32，32 个 lane 合起来是连续的 128 字节，但每个 lane 仍然只发 32 bit 的指令，没有向量化。Coalesce 要改的就是这个。

### 2. `expand_dims`：结果的 layout 由输入推出

`a_ptr + offs_m[:, None] * stride_am` 里的 `offs_m[:, None]`，是把 `[128]` 变成 `[128, 1]`。编译后是三个 op（类型换行写，编号是加的；① 留给输入 `%m_3`）：

```mlir title="expand_dims 前后各有一个 convert_layout"
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>

%a_ptrs = ttg.convert_layout %m_3                       // ②
    : tensor<128xi32, #blocked2> -> tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked3}>>
%a_ptrs_7 = tt.expand_dims %a_ptrs {axis = 1 : i32}     // ③
    : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked3}>> -> tensor<128x1xi32, #blocked3>
%a_ptrs_8 = ttg.convert_layout %a_ptrs_7                // ④
    : tensor<128x1xi32, #blocked3> -> tensor<128x1xi32, #blocked4>
```

#### 2.1 `TritonExpandDimsPattern` 怎样推

1. 取输入的 `#blocked2`，每个参数在新的那一维插一个 1：`[1]`、`[32]`、`[4]` 变成 `[1, 1]`、`[32, 1]`、`[4, 1]`；`order` 固定取 `[0, 1]`。这就是 `#blocked3`，**结果的 layout**。
2. 要求输入是 `#slice<{dim = 1, parent = #blocked3}>`，于是插 ②。`expand_dims` 只给每个元素加一个恒为 0 的下标，线程手上的东西不变；输入和结果写成「父」与「slice」，类型才对得上。
3. 按类型转换规则，后面的 op 期待 `[128, 1]` 的默认 layout `#blocked4`，和 `#blocked3` 只差 `order`，于是又插 ④。

#### 2.2 这两次转换都不搬数据

![expand_dims 前后，第 9 到 13 号元素的位置](/img/in-post/triton-compiler-layouts-and-linear-layout-expand-dims.svg)

第 11 号元素四步都在 T11:0。② 换的是写法（一维的 `#blocked` 换成二维的 slice）；④ 改了 `order`，可是第 1 维的长度只有 1，谁先谁后没有区别。所以**`convert_layout` 的个数不等于代价**：有的一个字节也不搬。

### 3. `dot`：操作数和累加器都要转

`TritonDotPattern` 要求累加器用一个专为 FMA 路径准备的 layout，每线程 4 × 4 一块：

```text title="dot 临时用的累加器 layout"
#ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
```

于是 A、B 各转一次，到以它为 `parent` 的 `#dot_op`；累加器进出 `dot` 又各转一次。后果是循环每走一轮，累加器都要来回搬：`C[11, 13]` 从 T13:11（warp 0）到 T67:13（warp 2），算完再搬回 T13:11，两次都跨 warp。[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)里的 `AccelerateMatmul` 会把这个临时 layout 换成 `#mma`，这两次搬运也会移出循环。

### 4. 16 个转换各从哪来

整个 kernel 转完，一共 16 个 `convert_layout`：

| 来源 | 个数 | 转什么 | 搬不搬数据 |
|---|---:|---|---|
| 4 个 `expand_dims` 的输入 | 4 | 默认一维 layout → `#slice` | 不搬 |
| 4 个 `expand_dims` 的结果 | 4 | `order` 从 `[0, 1]` 换成 `[1, 0]` | 不搬 |
| `broadcast` 之后 | 4 | A、B、C 的指针与 mask，从 `[N, 1]` 的 layout 换成整块的默认 layout | 搬 |
| `dot` | 4 | A、B、累加器进、累加器出 | 搬 |

Table: `ConvertTritonToTritonGPU` 之后的 16 个 `convert_layout`

它们是各个 pattern 的局部决定叠出来的：每个 pattern 只保证自己的 op 类型合法，对不上的地方就插一个转换。[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)里的 `RemoveLayoutConversions` 会消掉大部分；到那时 `make_range` 直接生成 `#slice` 类型，前面那次转换也就没有了。

## 五、Coalesce：为访存重选 layout

### 1. 算法

#### 1.1 目标：每个线程拿满一条 128 bit 的访存

默认 layout 只管把元素分完，不管怎么读。Coalesce 看到的是 AxisInfo：A 的指针沿第 1 维有 32 个连续地址，起点按 16 字节对齐。它的目标是**让每个线程持有一条 128 bit 访存能覆盖的连续元素，但不超过 AxisInfo 能证明的对齐与连续**。对 bf16，128 bit 是 8 个元素。

#### 1.2 步骤

`Coalesce.cpp` 只有 125 行，核心在 `CoalesceUtils.cpp` 的 `buildCoalescedEncoding`。对每个 load、store、atomic：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：buildCoalescedEncoding 的算法：查 AxisInfo 定 order，取同切片访存里最大的每线程元素数，再用总数和 store 自己的值收紧，最后构造新 layout
flowchart TB
    ptr["<b>查 AxisInfo</b><br/>• 取指针操作数 ptr 的 contiguity 与 divisibility"]
    order["<b>定 order</b><br/>• 按 contiguity 从大到小排各维（getOrderFromContiguity）"]
    slice["<b>找同切片的访存 op</b><br/>• 和本 op 在同一 def-use 切片里<br/>• shape 相同、order 相同"]
    per["<b>算 perThread</b><br/>• 每个 op 调 getNumElementsPerThread<br/>• 它是 min(divisibility / 元素字节数, contiguity, 128 / 元素位数)<br/>• 取这些 op 里的最大值"]
    cap["<b>用总数收紧</b><br/>• perThread = min(perThread, 元素总数 / 线程数)"]
    store["<b>store 与 atomic 再收紧</b><br/>• 和自己的值取 min，不跟同切片的别的 op 取大"]
    build["<b>智能构造新 layout</b><br/>• sizePerThread 全 1，只有 order#91;0#93; 那一维是 perThread<br/>• BlockedEncodingAttr::get 推出其余两个参数"]
    rewrite["<b>convertDistributedOpEncoding</b><br/>• 操作数 convert_layout 到新 layout<br/>• 建新 op，结果再 convert_layout 回原 layout"]
    ptr --> order --> slice --> per --> cap --> store --> build --> rewrite
```

图里「128 / 元素位数」这一项来自 `getMaxElementsPerThread`。

#### 1.3 代入 A、B、C

三个张量都是 bf16，元素 2 字节，`order` 都是 `[1, 0]`（第 1 维连续）：

| 张量 | contiguity | divisibility | 对齐与连续允许几个 | 128 bit 上限 | 元素总数 ÷ 线程数 | `perThread` | 智能构造的结果 |
|---|---|---|---:|---:|---:|---:|---|
| A，load | `[1, 32]` | `[2, 16]` | min(16 ÷ 2, 32) = 8 | 8 | 4096 ÷ 128 = 32 | 8 | `#blocked6 = <{[1, 8], [8, 4], [4, 1]}>` |
| B，load | `[1, 128]` | `[2, 16]` | min(16 ÷ 2, 128) = 8 | 8 | 4096 ÷ 128 = 32 | 8 | `#blocked7 = <{[1, 8], [2, 16], [4, 1]}>` |
| C，store | `[1, 128]` | `[2, 16]` | min(16 ÷ 2, 128) = 8 | 8 | 16384 ÷ 128 = 128 | 8 | 参数与 B 相同，也是 `#blocked7` |

Table: Coalesce 给 A、B、C 算出的 layout

AxisInfo 的来历见[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)。C 和 B 的 shape 不同，算出的参数却一样；MLIR 对属性做唯一化，它们就是**同一个**对象，所以 IR 里 store 的 layout 也写 `#blocked7`。

A 的第 11 行因此从 T96–T127 换到 T44–T47，也就是第二章的分法二。

#### 1.4 同一切片的访存取最大值，store 再收紧

`perThread` 不只看自己。同一个 def-use 切片里，shape 和 `order` 都相同的访存会放在一起，取其中**最大**的：`tl.load(x_ptrs)` 和 `tl.load(y_ptrs)` 若来自同一组 `offs`，layout 相同，后面的 `x + y` 就不需要转换。

store 和 atomic 多一步：再和**自己**的值取 min。原因在空洞：

- **load 取大了**：某个 load 自己只能证明 1 个，却跟着别人用 4 个，它就发 4 条标量指令，一个 warp 里各线程的地址不再紧挨着。读重复的 cache line 有 L1 兜着，影响不大；
- **store 取大了**：一个 warp 同一时刻写出去的地址之间有空洞，写得更慢。所以 store 只用自己能证明的那么多。

### 2. 转换后的 IR

#### 2.1 循环体里的 8 个转换

跑完 `tritongpu-coalesce`，循环体是这样（类型换行写，编号和注释是加的，省去了 `loc`）：

```mlir title="Coalesce 之后的循环体"
%acc_44 = ttg.convert_layout %a_ptrs_41      // ① A 的指针
    : tensor<128x32x!tt.ptr<bf16>, #blocked1> -> tensor<128x32x!tt.ptr<bf16>, #blocked6>
%acc_45 = tt.load %acc_44 : tensor<128x32x!tt.ptr<bf16>, #blocked6>
%acc_46 = ttg.convert_layout %acc_45         // ② A 的结果
    : tensor<128x32xbf16, #blocked6> -> tensor<128x32xbf16, #blocked1>
%acc_47 = ttg.convert_layout %b_ptrs_42      // ③ B 的指针
    : tensor<32x128x!tt.ptr<bf16>, #blocked> -> tensor<32x128x!tt.ptr<bf16>, #blocked7>
%acc_48 = tt.load %acc_47 : tensor<32x128x!tt.ptr<bf16>, #blocked7>
%acc_49 = ttg.convert_layout %acc_48         // ④ B 的结果
    : tensor<32x128xbf16, #blocked7> -> tensor<32x128xbf16, #blocked>
%acc_50 = ttg.convert_layout %acc_46         // ⑤ A 到 #dot_op
    : tensor<128x32xbf16, #blocked1> -> tensor<128x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked8}>>
%acc_51 = ttg.convert_layout %acc_49         // ⑥ B 到 #dot_op
    : tensor<32x128xbf16, #blocked> -> tensor<32x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked8}>>
%acc_52 = ttg.convert_layout %acc_43         // ⑦ 累加器进
    : tensor<128x128xf32, #blocked> -> tensor<128x128xf32, #blocked8>
%acc_53 = tt.dot %acc_50, %acc_51, %acc_52 ...
%12 = ttg.convert_layout %acc_53             // ⑧ 累加器出
    : tensor<128x128xf32, #blocked8> -> tensor<128x128xf32, #blocked>
```

`#blocked8` 就是上一章那个每线程 4 × 4 的临时 layout。

- ①② 和 ③④ 是 Coalesce 插的：指针先转到新 layout，load 完再把结果转回原来的 layout。它**只改 load 和 store 自己**，前后各包一层，不惊动别人；
- ⑤⑥⑦⑧ 是上一章 `dot` 留下的。

看 ② 和 ⑤：刚读进来的 A 从 `#blocked6` 转回默认 layout，紧接着又转到 `#dot_op`，中间那个默认 layout 毫无用处。`A[11, 13]` 从 T45 搬到 T109，再从 T109 搬走。这是局部决定的必然结果：每个 pass 只保证自己的 op 拿到想要的 layout，用 `convert_layout` 与外界隔离。

#### 2.2 16 变 23

| 哪个访存 | 新增 | 转什么 |
|---|---:|---|
| A 的 load | 2 | 指针、结果 |
| B 的 load | 2 | 指针、结果 |
| C 的 store | 3 | 指针、数据、mask |

Table: Coalesce 新增的 7 个 `convert_layout`

23 个里有 8 个不搬数据，就是上一章 `expand_dims` 前后的那 8 个；另外 15 个真的要搬动元素。`RemoveLayoutConversions` 的工作就是消掉它们。两次清理之后，循环体只剩两个：A、B 从 load 的 layout 到 `#dot_op`，累加器直接生在 `#mma` 上。这两个在 Ampere 上会变成「写进 shared memory，再用 `ldmatrix` 读出来」，所以要先看张量在 shared memory 里怎样放。

## 六、shared memory 的 layout

### 1. `#swizzled_shared`：错开 bank

#### 1.1 bank conflict 是什么

A 从 load 的 layout 到 `#dot_op`，要跨 warp。第 11 行的数据在 warp 1 手上，warp 0 也要一份。跨 warp 换数据只能经过 shared memory：先写进去，再用 `ldmatrix` 按 fragment 的次序读出来。

shared memory 分成 32 个 bank，每个 bank 一次给出 4 字节，地址每 4 字节换一个 bank，每 128 字节转一圈。一个 warp 同时发出的 32 个请求，如果落在 32 个不同的 bank，一次就完成；有两个落在同一个 bank 的不同地址，就要排队，这叫 **bank conflict**。

`ldmatrix` 一次读 8 行，每行 16 字节，正好是 32 个 4 字节的请求。A 的一行是 64 字节，占 16 个 bank，所以行优先直接放时，相隔两行的数据在同一组 bank 上：

- 第 8、10、12、14 行的列 0–7 都从 bank 0 开始；
- 第 9、11、13、15 行的列 0–7 都从 bank 16 开始。

8 行只用到 8 个 bank，每个 bank 上排了 4 个请求。

#### 1.2 用 XOR 错开

办法是 **XOR swizzle**：每行的元素以 `vec` 个为一组，组号和一个随行变化的数做 XOR，再决定放在哪。第 r 行用的数是 `(r / perPhase) % maxPhase`，除法取整。`TritonGPUAttrDefs.td` 里的例子（`vec = 1, perPhase = 1, maxPhase = 4`）：

![XOR swizzle 的例子](/img/in-post/triton-compiler-layouts-xor-swizzle.svg)

第 0 行异或 0，不动；第 1 行异或 1，相邻两个对调；第 2 行异或 2，两两对调。每一行还是那 4 个数，只是次序不同，所以不多占空间。

#### 1.3 A 的三个参数怎样算出来

编译输出里，A 的 shared layout 是：

```text title="A 的 #swizzled_shared layout"
#ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
```

三个数是编译器按 `ldmatrix` 的读法算的。A 的元素 16 bit，一行 32 个，一圈 bank 是 128 字节 = 1024 bit：

- **`vec` = 4 × `kWidth` = 4 × 2 = 8**：8 个 bf16 是 16 字节，正好是 `ldmatrix` 一次读的一行；
- **`perPhase` = 1024 ÷ (16 × 32) = 2**：一行 64 字节，两行才转完一圈 bank，本来就不冲突，所以每两行共用一个 XOR 值；
- **`maxPhase` = min(8, 1024 ÷ (8 × 16)) ÷ 2 = 4**：`ldmatrix` 一次读 8 行，每两行共用一个值，要 4 个不同的值。

![A 的 XOR swizzle 与 bank 占用](/img/in-post/triton-compiler-layouts-and-linear-layout-swizzle-banks.svg)

代入 `A[11, 13]`：

1. 第 11 行的 XOR 值是 (11 ÷ 2) % 4 = 5 % 4 = 1；
2. 列 13 在第 13 ÷ 8 = 1 组，组内第 5 个；1 ⊕ 1 = 0，所以放到这一行的第 0 组；
3. 偏移 = 11 × 32 + 0 × 8 + 5 = 357 个元素，即第 714 字节。不做 swizzle 是第 365 个。

换掉之后，8 行的起始 bank 是 0、16、4、20、8、24、12、28，每行占 4 个，32 个 bank 各用一次，没有冲突。B 的一行是 256 字节，算出来的参数不同：`vec = 8, perPhase = 1, maxPhase = 8`。

#### 1.4 它描述的方向：偏移 → 下标

上面从下标算到偏移，是为了好懂。Triton 把 shared layout 写成 Linear Layout 时，方向和寄存器 layout 一致：输入是 `offset`（以**元素**计，不是字节），输出是张量下标。要算地址时再求逆，乘上元素的字节数。

### 2. `memdesc` 与其他几种 shared layout

#### 2.1 `memdesc`：shared memory 里的张量是什么类型

放进 shared memory 的张量，类型不再是 `tensor`，而是 `memdesc`（memory descriptor）：

```mlir title="A 的一个缓冲区"
!ttg.memdesc<128x32xbf16, #shared, #smem>
```

四样东西依次是 shape、元素类型、layout、内存空间。围着它的 op 有：

- `ttg.local_alloc`：分配；
- `ttg.local_store` / `ttg.local_load`：从寄存器写进去、读出来；
- `ttg.memdesc_index`：取多个缓冲里的一个；
- `ttg.async_copy_global_to_local`：不经过寄存器，直接从 global 拷进来（`cp.async`）。

[《软件流水》](/triton-compiler-software-pipelining.html)把 load 变成这些 op；[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)里的 `AllocateSharedMemory` 给每个 `memdesc` 分偏移。

#### 2.2 另外几种

| layout | 是什么 | 谁用它 |
|---|---|---|
| `#ttg.nvmma_shared` | Hopper 的 `wgmma` 与 TMA 要求的固定布局，由硬件定义，swizzle 宽度 128、64、32 字节，例如 `<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>` | Hopper 路径上 `tt.dot` 的操作数，直接从 shared memory 喂给 `wgmma`（[《异步硬件路径》](/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html)） |
| `#ttg.padded_shared` | 用 padding 避开冲突，也可以再叠加一个线性变换；Linear Layout 不能表示 padding，所以线性部分由 `paddedLinearLayout` 单独给出 | AMD 路径常用 |
| `#ttg.shared_linear` | 直接写出偏移 → 下标的基向量表 | 上面几种都写不出来的布局，例如 shared memory 里的张量做完 reshape 之后 |
| `#ttng.tensor_memory_encoding` | 不在 shared memory，在 Blackwell 的 Tensor Memory 里：`blockM`、`blockN`、`colStride` | `tcgen05` 的累加器（[《异步硬件路径》](/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html)） |

Table: 寄存器之外的其他几种 layout

## 七、Linear Layout：算出转换的代价

第五章结束时有 23 个 `convert_layout`。有的一个字节也不搬，有的要让四分之三的元素换 warp。编译器怎样分辨？

### 1. 为什么要统一成一种数学

前面的每种 layout 各有一套参数，算「线程 t 的寄存器 r 是哪个元素」的办法也各不相同。如果每一对 layout 之间都单独写一段转换代码，再加一种 layout（Hopper 的 `wgmma`、AMD 的 MFMA），就要改几十处。

**Linear Layout**（LL）把它们统一成同一种对象：**GF(2) 上的线性映射**。转换、组合、比较都变成矩阵运算，只写一遍。

> [!NOTE] Linear Layout 从哪来
> Triton 2.x 就是「每一对 layout 都写特例」的做法。3.x 引入 Linear Layout，由 Adam Goucher 提出。`LinearLayout.h` 的注释写道："In the future, we intend to remove the Triton layouts entirely"，`#blocked` 这些属性将来只是 LL 的可读写法。

### 2. GF(2) 与线性

#### 2.1 一位一位地看

把 A 的 layout 拆到二进制位。lane 号有 5 位，每次只让一位是 1，看下标怎样变：

| lane | 二进制 | 寄存器 0 里的元素 | 这一位的作用 |
|---:|---|---|---|
| 0 | 00000 | (0, 0) | |
| 1 | 00001 | (0, 8) | 列 +8 |
| 2 | 00010 | (0, 16) | 列 +16 |
| 4 | 00100 | (1, 0) | 行 +1 |
| 8 | 01000 | (2, 0) | 行 +2 |
| 16 | 10000 | (4, 0) | 行 +4 |

Table: warp 0 里，lane 号的每一位各管什么

lane 13 = 8 + 4 + 1，三位各自的作用加起来：(2, 0) + (1, 0) + (0, 8) = (3, 8)。再算上 warp 1 的 (8, 0) 和寄存器 5 = 4 + 1 的 (0, 4) + (0, 1)，得到 (11, 13)，和第三章逐层算的一样。

**硬件位置的每一位，独立地贡献下标的某一位**。所以整个 layout 只需要记下每一位的贡献，这几个下标向量叫**基向量**（bases）。

#### 2.2 用 XOR 代替加法

GF(2) 是只有 `{0, 1}` 两个元素的域，加法是 XOR（⊕），乘法是 AND。一个从 M 位到 N 位的**线性**函数 L 满足 `L(x ⊕ y) = L(x) ⊕ L(y)`，于是它由 M 个「单位输入」上的值完全决定：`L(1), L(2), L(4), …, L(2^(M-1))`，这就是上面的基向量。任何输入 x 都是若干个 2 的幂的 XOR（它的二进制展开），`L(x)` 就是对应基向量的 XOR。

把 M 个基向量按列排成 N × M 的 0/1 矩阵 B，`L(x) = B · x`，是 GF(2) 上的矩阵乘。

为什么用 XOR，不用普通的加法？对 `#blocked`，不同的位贡献的是下标里不同的位，没有进位，相加和 XOR 结果一样；而第六章的 swizzle 本来就是 XOR，用加法写不出来。用 XOR，两者就是同一种东西。

#### 2.3 由四个基向量推出全表

`LinearLayout.h` 里有一个带 swizzle 的例子：4 个 warp × 4 个线程，`4 × 4` 的张量，只需指定四个基向量（`t` 是线程号，`w` 是 warp 号）：

```text title="LinearLayout.h 里的四个基向量"
L(t=1, w=0) = (1, 1)    L(t=2, w=0) = (2, 2)    L(t=0, w=1) = (0, 1)    L(t=0, w=2) = (0, 2)
```

例如 `L(3, 3) = L(1,0) ⊕ L(2,0) ⊕ L(0,1) ⊕ L(0,2) = (1,1) ⊕ (2,2) ⊕ (0,1) ⊕ (0,2) = (3, 0)`。全表是 `(t, w) → (t, w ⊕ t)`，一个 **swizzle**。在传统的 layout 系统里，swizzle 是在 layout 之上再加的一步；在 LL 里它就是一个普通的线性映射，和行优先、转置、广播没有本质区别。

{% include anim.html name="triton-compiler-layouts-and-linear-layout-gf2-steps" title="由四个基向量逐位异或求 L(3, 3) 并填满全表的逐步演示（LinearLayout.h 注释里的 4 warp × 4 线程例子）" %}

### 3. `[64, 64]` 的两张基向量表

#### 3.1 默认 `#blocked`（核心问题第一问）

`getDefaultBlockedEncoding`（[第四章第 1 节](#1-默认-layout每线程-1-个元素行优先)）给 `sizePerThread = [1, 1]`、`order = [1, 0]`，智能构造得到 `threadsPerWarp = [1, 32]`、`warpsPerCTA = [2, 2]`：

- 一个 warp 铺 1 行 × 32 列；2 个 warp 沿列铺满 64 列，2 个 warp 沿行铺 2 行，一趟 `[2, 64]`；
- 铺满 `[64, 64]` 要 32 趟，所以每线程 32 个寄存器，寄存器号有 5 位。

基向量写成 `(行, 列)`：

| 输入维 | 位 | 基向量 `(dim0, dim1)` | 含义 |
|---|---|---|---|
| `lane` | 1 | (0, 1) | lane 号的 5 位就是列号的低 5 位 |
| | 2 | (0, 2) | |
| | 4 | (0, 4) | |
| | 8 | (0, 8) | |
| | 16 | (0, 16) | |
| `warp` | 1 | (0, 32) | warp 号第 0 位：列 +32（`warpsPerCTA[1] = 2`） |
| | 2 | (1, 0) | warp 号第 1 位：行 +1（`warpsPerCTA[0] = 2`） |
| `register` | 1 | (2, 0) | 寄存器号的 5 位是行号的第 1 到 5 位 |
| | 2 | (4, 0) | |
| | 4 | (8, 0) | |
| | 8 | (16, 0) | |
| | 16 | (32, 0) | |

Table: [64, 64] 张量默认 #blocked 的基向量表

用 `triton-tensor-layout` 的输出核对：行 0 是 `T0:0 … T63:0`（lane 的 5 位和 warp 位 1 铺满 64 列），行 1 从 `T64:0` 开始（warp 位 2），行 2 从 `T0:1` 开始（寄存器位 1）。

#### 3.2 累加器的 `#nvidia_mma`

同一个张量，layout 换成 `#nvidia_mma<{versionMajor = 2, warpsPerCTA = [2, 2], instrShape = [16, 8]}>`：

| 输入维 | 位 | 基向量 `(dim0, dim1)` | 含义 |
|---|---|---|---|
| `register` | 1 | (0, 1) | 相邻两列在同一 lane 的两个寄存器里（C fragment 的 c0, c1） |
| | 2 | (8, 0) | 行 +8（c2, c3） |
| | 4 | (0, 16) | 第二个 n-tile |
| | 8 | (0, 32) | 本 warp 的第三个 n-tile |
| | 16 | (32, 0) | 第二个 m-tile 组 |
| `lane` | 1 | (0, 2) | lane 的低 2 位选 4 组列 |
| | 2 | (0, 4) | |
| | 4 | (1, 0) | lane 的高 3 位选 8 行 |
| | 8 | (2, 0) | |
| | 16 | (4, 0) | |
| `warp` | 1 | (0, 8) | warp 第 0 位：列 +8 |
| | 2 | (16, 0) | warp 第 1 位：行 +16 |

Table: 同一张量 #nvidia_mma 的基向量表

核对：行 0 是 `T0:0, T0:1, T1:0, T1:1, …, T3:1, T32:0, …`（lane 低 2 位与寄存器位 1 铺 8 列，然后 warp 位 1 铺下一个 8 列）；行 1 从 `T4:0` 开始（lane 位 4）；行 8 从 `T0:2` 开始（寄存器位 2）；行 16 从 `T64:0` 开始（warp 位 2）；行 32 从 `T0:16` 开始（寄存器位 16）。

两张表都是 12 个输入位（5 + 2 + 5）到 12 个输出位（6 + 6）的映射，都是**双射**（每个元素恰好在一个位置）。区别只在**哪些输入位管哪些输出位**，而这就是转换代价的全部信息。

### 4. `#blocked` 怎样变成 LL

#### 4.1 三个因子相乘，再补齐

```cpp title="BlockedEncodingAttr::toLinearLayout"
LinearLayout BlockedEncodingAttr::toLinearLayout(ArrayRef<int64_t> shape) const {
  auto order = getOrder();
  LinearLayout ctaLayout =
      identityStandardND(S("register"), getSizePerThread(), order) *
      identityStandardND(S("lane"), getThreadsPerWarp(), order) *
      identityStandardND(S("warp"), getWarpsPerCTA(), order);
  return combineCtaCgaWithShape(ctaLayout, getCGALayout(), shape);
}
```

`identityStandardND(dim, sizes, order)` 构造一个「这个输入维按 `order` 铺满 `sizes` 这个小块」的恒等映射；`*` 是 LL 的**乘积**：把两个 LL 拼起来，后一个的输出接在前一个之后，也就是 tile 里再嵌 tile。逐个代入 A：

| 因子 | 小块 | 新增的基向量 | 到此覆盖 |
|---|---|---|---|
| `register` | `[1, 8]` | (0, 1)、(0, 2)、(0, 4) | 1 × 8 |
| `lane` | `[8, 4]` | (0, 8)、(0, 16)、(1, 0)、(2, 0)、(4, 0) | 8 × 32 |
| `warp` | `[4, 1]` | (8, 0)、(16, 0) | 32 × 32 |
| 补 `register` | 张量还有 4 倍的行 | (32, 0)、(64, 0) | 128 × 32 |

Table: A 的 layout 怎样由三个因子乘出来

最后一行由 `combineCtaCgaWithShape` 完成，它做两件事，正是第三章第 3 节的两种情况：

- `ensureLayoutNotSmallerThan`：tile 比 shape 小，就给 `register` 补基向量，一趟一趟铺满；
- `ensureLayoutNotLargerThan`：tile 比 shape 大，就把超出的基向量置零。那几位不再改变下标，也就是复制；用映射的话说，这个 layout 不再是单射，多个硬件位置对应同一个下标。

`#nvidia_mma`、`#dot_op`、AMD 的 `#amd_mfma`、shared layout 各有自己的 `toLinearLayout`，产出同一种对象。统一入口是 `TritonGPUDialect::toLinearLayout(shape, layout)`。

#### 4.2 数据结构

```cpp title="LinearLayout 的数据结构"
// bases[inDim][i] = L(0, ..., inDim = 2^i, ..., 0)
llvm::MapVector<StringAttr /*inDim*/, std::vector<std::vector<int32_t>>> bases;
llvm::MapVector<StringAttr /*outDim*/, int32_t /*size*/> outDims;
```

输入维有名字：分布式 layout 是 `register`、`lane`、`warp`、`block`，shared layout 是 `offset`、`block`；输出维是 `dim0`、`dim1`、…。`bases["lane"][3]` 就是「lane 号 = 8、其他全 0」时的输出下标。

#### 4.3 `#ttg.linear`：把基向量表直接写成属性

lit 测试 `test/TritonGPU/combine.mlir` 里的一个：

```text title="一个 #ttg.linear 属性"
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]],
                       lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 32]],
                       warp = [[16, 0], [32, 0]], block = []}>
```

读法和上面的表相同：寄存器的 5 位管列 1 到 16，lane 的低 4 位管行 1 到 8、第 5 位管列 32，warp 两位管行 16、32。用参数写不出来的 layout（例如某个 pass 算出的「最省转换」的中间布局）都可以用它表达，`ttg.convert_layout` 的两端可以是任意 `#ttg.linear`。

### 5. LL 上的运算

判定转换代价要用三个运算：

- **复合** `A.compose(B)`：先查 A 再查 B。例如把「硬件位置 → 下标」接上「下标 → 偏移」，就得到每个寄存器该写到哪个偏移；
- **求逆再复合** `dst.invertAndCompose(src)`：源位置 → 下标 → 目标位置，直接告诉你每个元素搬到哪；
- **商** `quotient(dim)`：如果某一维原样进、原样出，又不和别的维纠缠，就把它去掉。

其余的放在表里备查，本文不用：

| 运算 | 含义 | 用在哪 |
|---|---|---|
| `A * B`（乘积） | 拼接：B 的输出接在 A 之后，输入维合并 | 从 tile 参数构造 layout（上一节） |
| `A.invert()` / `pseudoinvert()` | 求逆（只对双射；非单射时取一个代表） | 从下标反查硬件位置 |
| `sublayout(inDims, outDims)` | 取子映射 | 只看 lane 位怎么映射 |
| `getFreeVariableMasks()` | 哪些输入位不影响输出（复制） | 判断广播、去重 |
| `reshapeIns` / `reshapeOuts` / `transposeOuts` | 维度的拆合与重排 | 处理 `tt.reshape` / `tt.trans` |
| `divideLeft` / `divideRight` | 乘积的逆运算 | 从复合 layout 分解出 tile |

Table: Linear Layout 上的其他运算

全部是 GF(2) 上的矩阵运算。`LinearLayout.cpp` 约 1400 行，包括用高斯消元求逆。

> [!NOTE] 与 CuTe 对照
> `LinearLayout.h` 的注释专门比较了 NVIDIA CUTLASS 3 的 CuTe（[《Tensor Core（下）》](/tensor-core-gemm-hopper-and-cutlass.html)）。两者都是「可编程、可组合的 layout 代数」，都取代了各自前身的手写特例。差别在：
>
> - LL 的维有名字，CuTe 用编号；
> - CuTe 支持嵌套与非 2 的幂的 shape，LL 不支持。所以 LL 不能表示 padding，Triton 的 `#padded_shared` 是 LL 之外的补充；
> - CuTe 的 swizzle 是 layout 之后独立的一步，LL 里 swizzle 就是 layout；
> - **LL 可以被程序搜索**：「读入某个寄存器 layout 时，找一个没有 bank conflict 的 shared layout」是一个可以在 LL 上求解的问题（`GenericSwizzling.cpp` 的 `optimalSwizzling`），CuTe 靠人选；
> - LL 在编译器里运行，不在 GPU 的关键路径上，不需要 CuTe 那样的 C++ 模板技巧。

### 6. 转换代价的判定

#### 6.1 源位置 → 下标 → 目标位置

对每个元素查两次表：用源 layout 从硬件位置查到下标，再用目标 layout 的逆从下标查到目标位置。

![一个元素的两次查表](/img/in-post/triton-compiler-layouts-and-linear-layout-src-index-dst.svg)

两次查表合成一个映射，就是 `dst.invertAndCompose(src)`。看它改了哪几维，就知道要付什么代价。源码在 `lib/Analysis/Utility.cpp`，下面删去了取维名的几行：

```cpp title="minimalCvtLayout：判定转换代价"
LinearLayout minimalCvtLayout(Type srcTy, Type dstTy) {
  LinearLayout srcLayout = toLinearLayout(srcTy);
  LinearLayout dstLayout = toLinearLayout(dstTy);
  ...
  auto comp = dstLayout.invertAndCompose(srcLayout);      // ① 源位置 → 目标位置
  for (auto dim : dims)                                    // ② 从最慢的维（block、warp、lane）起
    if (auto quotient = comp.quotient(dim)) comp = *quotient;   //    能剥掉就剥掉
    else break;
  return comp;
}
bool cvtReordersRegisters(src, dst) { outDims 为空或只剩 register }   // ③ 不离开线程
bool cvtNeedsWarpShuffle(src, dst)  { outDims 恰为 {register, lane} 且分解后的混合转置 < 2 }   // ④ warp 内 shuffle
bool cvtNeedsSharedMemory(src, dst) { 两者都不是 }                    // ⑤ 走 shared memory
```

② 从最慢的维开始剥：如果 `warp` 维是恒等，源的 warp w 的数据全部还在目标的 warp w，转换就不跨 warp，把 `warp` 剥掉，再试 `lane`。剥不动就停。

#### 6.2 四种结局

| 剥完剩什么 | 怎样做 | 真实的例子 | 元素怎样动 |
|---|---|---|---|
| 什么也不剩 | 什么也不做 | `[128, 64]` 上，`warpsPerCTA = [4, 1]` 的 `#mma` → 以它为 parent 的 A 操作数 `#dot_op` | 8192 个全部不动 |
| 只剩 `register` | 线程内换寄存器号，不发通信指令 | `[256, 4]` 上，`<{[2, 2], [32, 1], [4, 1]}>` 的 `order` 从 `[1, 0]` 换成 `[0, 1]` | 1024 个都不换线程，每 4 个里中间两个对调 |
| `register` 与 `lane` | warp 内 shuffle（`shfl.sync`） | `[128, 32]` 上，A 的 `<{[1, 8], [8, 4], [4, 1]}>` → `<{[1, 4], [8, 4], [4, 1]}>` | 3072 个换 lane，没有换 warp 的 |
| 还有 `warp` | shared memory | `[64, 64]` 上，默认 `#blocked` → `[2, 2]` 的 `#mma` | 3072 个换 warp |

Table: layout 转换的四种结局

- 前两行在 `cvtReordersRegisters` 里是同一种情况：线程之间不搬数据。
- 第三行里，只改 `sizePerThread` 看起来只是「把 8 个寄存器看成两组 4 个」，其实不是。每线程从 8 列变成 4 列之后，一行的列 4–7 归了下一个 lane，要用 shuffle 换过去。
- 第三行还有一个附加条件：lane 与寄存器之间的混合转置要少于 2 次。次数多了，shuffle 不再划算，也改走 shared memory。
- 在 `triton-opt` v3.8.0 里单独下降 `convert_layout`：第一行的例子（`[128, 64]` 的 f16）生成 0 条 `st.shared`、0 个 barrier；同一个 `#mma` 转到 store 用的 `<{[1, 8], [4, 8], [4, 1]}>`，是 8 条 `st.shared`、3 个 barrier。

#### 6.3 在纸上算一遍

为了能在纸上算完，把例子缩小（不是 Triton 的真实 layout）：一个 `[2, 4]` 的张量，2 个 warp、每个 warp 2 个 lane、每线程 2 个寄存器，一共 $$2 \times 2 \times 2 = 8$$ 个位置放 8 个元素。硬件位置是 3 位 `(register, lane, warp)`，张量下标也是 3 位：列号的低位、列号的高位、行号。

源 layout A 让 lane 管列的低位、register 管列的高位、warp 管行；目标 layout B 让 register 管列的低位、warp 管列的高位、lane 管行。两个 layout 各自把谁放在哪（`Tt:r` 是线程 t 的第 r 个寄存器，线程号 = warp × 2 + lane）：

| layout | 行 | 列 0 | 列 1 | 列 2 | 列 3 |
|---|---|---|---|---|---|
| A（源） | 0 | T0:0 | T1:0 | T0:1 | T1:1 |
| | 1 | T2:0 | T3:0 | T2:1 | T3:1 |
| B（目标） | 0 | T0:0 | T0:1 | T2:0 | T2:1 |
| | 1 | T1:0 | T1:1 | T3:0 | T3:1 |

Table: 玩具例子里两个 layout 的元素持有表

把每个 layout 写成 0/1 矩阵：三列是输入位 `(register, lane, warp)`，三行是输出位（列低位、列高位、行），某一列就是那个输入位的基向量：

$$
A = \begin{pmatrix} 0 & 1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{pmatrix}
\qquad
B = \begin{pmatrix} 1 & 0 & 0 \\ 0 & 0 & 1 \\ 0 & 1 & 0 \end{pmatrix}
$$

读 $$A$$ 的第二列 $$(1, 0, 0)$$：lane 位为 1 时列号的低位加 1，对上表里 T0 → T1 右移一列。`dst.invertAndCompose(src)` 算的是 $$B^{-1} A$$：先用 $$A$$ 从源位置查到下标，再用 $$B^{-1}$$ 从下标查到目标位置。$$B$$ 只是交换了后两行，逆就是它自己，所以

$$
B^{-1} A = \begin{pmatrix} 1 & 0 & 0 \\ 0 & 0 & 1 \\ 0 & 1 & 0 \end{pmatrix}
\begin{pmatrix} 0 & 1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{pmatrix}
= \begin{pmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0 \end{pmatrix}
$$

三行依次是目标的 register、lane、warp 位。读第三行 $$(1, 0, 0)$$：**目标的 warp 位 = 源的 register 位**。源里 warp 0 的线程 T0 手上的第 1 个寄存器（`T0:1`，元素 `[0, 2]`），在目标里归 warp 1 的 T2（`T2:0`），数据必须离开原来的 warp。对照 ② 的判定：`quotient(warp)` 要求这一行是 $$(0, 0, 1)$$（warp 位原样保留），且别的行不含 warp。这里第三行不是，第二行（目标 lane = 源 warp）还用到了 warp，剥不掉，于是走 ⑤ shared memory。

换一个目标 layout C：register 管列的低位、lane 管列的高位、warp 管行（只把 A 里 register 与 lane 的角色对调）。$$C$$ 是单位矩阵，$$C^{-1} A = A$$，第三行是 $$(0, 0, 1)$$，第三列也只有这一个 1：warp 剥得掉，剩下 register 与 lane 互换，数据只在同一个 warp 的两个线程之间移动，对应 ④ 的 warp 内 shuffle。真实的 layout 只是位数更多（12 位），判定的方式与这两个 3 × 3 矩阵相同。

{% include anim.html name="triton-compiler-layouts-and-linear-layout-cvt-steps" title="A → B 跨 warp、A → C 只在 warp 内的逐步演示（缩小为 [2, 4] 张量、2 warp × 2 lane × 2 寄存器）" %}

#### 6.4 `[64, 64]` 的默认 layout 到 `#mma`（核心问题第二问）

先看一个元素：`[1, 0]` 在默认 layout 里是 T64:0，在 warp 2；在 `#mma` 里是 T4:0，在 warp 0。它必须离开原来的 warp。

再看是哪几位造成的。把第 3 节的两张表按下标的位对齐：

![两张基向量表按下标的位对齐](/img/in-post/triton-compiler-layouts-and-linear-layout-bit-map.svg)

四条红线都有一端是 `warp`：

- 源的 warp 位 1（列 +32）到了目标的寄存器位 8，源的 warp 位 2（行 +1）到了目标的 lane 位 4；
- 目标的 warp 位 1（列 +8）来自源的 lane 位 8，目标的 warp 位 2（行 +16）来自源的寄存器位 8。

代入 ②：`block` 只有 1 个，先剥掉；`warp` 位的去向不是自己，`quotient(warp)` 失败，停下。剩下的输出维含 `warp`，③④ 都为假，`cvtNeedsSharedMemory` 为真。`shfl.sync` 只能在一个 warp 的 32 个 lane 之间换数据，帮不上忙。

`[128, 128]` 的累加器写回 C 之前，要经历同一类转换，这就是《GPU Kernel 工程》提到的 epilogue 固有开销。它为什么消不掉，见[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)。

#### 6.5 用 30 行 Python 核对

两张基向量表就够验证上面的结论，不需要 GPU，也不需要装 Triton：

```python title="数出 [64, 64] 有多少元素要换 warp"
def index(bases, reg, lane, warp):
    row = col = 0
    for value, vectors in ((reg, bases["reg"]), (lane, bases["lane"]), (warp, bases["warp"])):
        for bit, (r, c) in enumerate(vectors):
            if value >> bit & 1:          # 这一位是 1，就异或上它的基向量
                row ^= r
                col ^= c
    return row, col

def owners(bases):                         # 下标 → (warp, lane, reg)
    return {index(bases, r, l, w): (w, l, r)
            for w in range(4) for l in range(32) for r in range(32)}

blocked = {"reg":  [(2, 0), (4, 0), (8, 0), (16, 0), (32, 0)],
           "lane": [(0, 1), (0, 2), (0, 4), (0, 8), (0, 16)],
           "warp": [(0, 32), (1, 0)]}
mma = {"reg":  [(0, 1), (8, 0), (0, 16), (0, 32), (32, 0)],
       "lane": [(0, 2), (0, 4), (1, 0), (2, 0), (4, 0)],
       "warp": [(0, 8), (16, 0)]}

src, dst = owners(blocked), owners(mma)
cross = sum(src[e][0] != dst[e][0] for e in src)
lane = sum(src[e][0] == dst[e][0] and src[e][1] != dst[e][1] for e in src)
print("elements", len(src), "cross warp", cross, "cross lane", lane, "same thread", len(src) - cross - lane)
for e in ((1, 0), (11, 13)):
    print(e, "src (warp, lane, reg)", src[e], "dst", dst[e])
```

```text title="输出"
elements 4096 cross warp 3072 cross lane 992 same thread 32
(1, 0) src (warp, lane, reg) (2, 0, 0) dst (0, 4, 0)
(11, 13) src (warp, lane, reg) (2, 13, 5) dst (1, 14, 3)
```

- 4096 个元素里，**3072 个（四分之三）要换 warp**，992 个只换 lane，32 个不动；
- 四分之三也能直接推出来：一个元素不换 warp，要求两个 warp 位都碰巧相等，各有一半可能，1/2 × 1/2 = 1/4。

这段代码只验证元素的去向；最后生成什么指令，要看 `triton-opt` 的输出。

## 八、本文小结

1. layout 是「硬件位置（寄存器、lane、warp、block）→ 张量下标」的函数，放在 `RankedTensorType` 的 encoding 里：每个 op 都看得见，verifier 保证一致，同一个张量换一种分法只能用 `ttg.convert_layout`。
2. `#blocked` 的三层 tile 由 `sizePerThread`、`threadsPerWarp`、`warpsPerCTA`、`order` 描述；智能构造只要 shape、`sizePerThread` 和 `order`，让最快的维被最少的线程刚好铺满。tile 小于 shape 时用寄存器多铺几趟，大于时回绕复制。
3. 另外三种不由编译器自由选：`#nvidia_mma` 是 Tensor Core 输出的硬件 fragment 布局；`#dot_op` 由累加器的 layout 推出，`kWidth` 是沿 K 维每线程连续的元素数；`#slice` 是父 layout 去掉一维。
4. `ConvertTritonToTritonGPU` 给每个张量「每线程 1 个元素、行优先」的默认 layout。`expand_dims` 的结果 layout 由输入插一维推出，输入写成结果的 `#slice`；`dot` 的操作数转到 `#dot_op`。matmul 因此有 16 个 `convert_layout`，其中 8 个不搬数据。
5. Coalesce 按 contiguity 定 `order`，按对齐定每线程连续几个（最多 128 bit），同切片同 `order` 的访存取最大值，store 再收回到自己的值；它只在 load / store 前后插转换，16 变 23。A 的一行从 32 个线程收到 4 个线程，每线程 16 字节。
6. shared layout 描述偏移（以元素计）→ 下标，与寄存器 layout 同向，算地址时再求逆。`#swizzled_shared` 的 `vec / perPhase / maxPhase` 是按 `ldmatrix` 的读法算出的 XOR 参数；`#nvmma_shared` 是 Hopper 硬件定义的布局；`memdesc` 是 shared memory 里张量的类型。
7. Linear Layout 把所有 layout 统一为 GF(2) 上的线性映射，由每个输入位的基向量完全确定；swizzle、转置、广播、复制都是普通的线性映射。
8. 转换的代价由 `dst.invertAndCompose(src)` 决定，从 `block`、`warp`、`lane` 起逐个 `quotient`：什么都不剩就不用做，只剩 `register` 是线程内换号，剩 `{register, lane}` 走 shuffle，`warp` 剥不掉走 shared memory。`[64, 64]` 的默认 `#blocked` 到 `#mma`，四分之三的元素要换 warp。

到这里 IR 里有 23 个 `convert_layout`，`tt.dot` 的累加器还在一个为 FMA 准备的 `#blocked` 上。[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)讲收拾它们的几个 pass：`RemoveLayoutConversions` 怎样沿 def-use 链传播 layout、何时用重算代替转换；`AccelerateMatmul` 怎样选 MMA 版本、把累加器换成 `#mma`；`OptimizeDotOperands` 怎样把转置折进 `ldmatrix.trans`；`OptimizeThreadLocality` 怎样让规约多在寄存器里完成；以及为什么 epilogue 那一个转换消不掉。

## 九、自测

1. `#ttg.blocked<{sizePerThread = [2, 2], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [1, 0]}>` 作用在 `tensor<32x32xf32>` 上。一趟覆盖多大的 tile？每线程几个寄存器？元素 `(5, 6)` 在哪个线程的哪个寄存器？

   <details markdown="1"><summary>答案</summary>
   一趟 `[2×4×2, 2×8×2] = [16, 32]`；`32×32 / (16×32) = 2` 趟，每趟每线程 4 个元素，共 8 个寄存器。元素 `(5, 6)`：第 0 趟内（行 < 16）；行 5 = warp 行块 0（每 warp 行块 8 行）、warp 内线程行 2（每线程 2 行）、线程内行 1；列 6 = warp 列块 0（每块 16 列）、线程列 3（每线程 2 列）、线程内列 0。warp = 0（行块 0，列块 0）；lane = 线程行 2 × 8 + 线程列 3 = 19；寄存器 = 线程内 (1, 0) 按 order [1,0] 行优先 = 1 × 2 + 0 = 2。答：T19 的寄存器 2。
   </details>

2. `[64, 64]` 的 `#mma` 累加器（[第七章第 3 节](#3-64-64-的两张基向量表)的第二张表）要 `tt.reduce` 沿 dim 1（每行求和）。结果 layout 是 `#slice<{dim = 1, parent = #mma}>`。规约需要哪几级通信？用基向量表回答。

   <details markdown="1"><summary>答案</summary>
   看列号（dim1）由哪些输入位决定：寄存器位 1、4、8（(0,1)、(0,16)、(0,32)）、lane 位 1、2（(0,2)、(0,4)）、warp 位 1（(0,8)）。所以同一行的 64 个元素分布在：每线程 8 个寄存器（2³）× 4 个 lane（2²）× 2 个 warp。规约三级：先线程内把 8 个寄存器加起来，再 warp 内 4 个 lane 用 2 次 `shfl.sync.bfly`（跨 lane 位 1、2），再跨 2 个 warp 经 shared memory。若换成默认 `#blocked`（列号全在 lane 位 1..16 与 warp 位 1），是线程内 0 次、shuffle 5 次、跨 warp 1 次。[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)的 `OptimizeThreadLocality` 就是为了把规约维尽量挪进寄存器位。
   </details>

3. 一个 kernel 里有 `x = tl.load(p)` 和 `tl.store(q, x)`，两边都是 `[64, 64]` 的 f32，`num_warps = 4`，沿最快的维都有 64 个连续地址。AxisInfo 能证明 `p` 按 16 字节对齐，`q` 只能证明按 4 字节对齐。Coalesce 给 load 和 store 的 `sizePerThread[order[0]]` 各是多少？为什么不同？

   <details markdown="1"><summary>答案</summary>
   先各算各的：`p` 是 min(16 ÷ 4, 64) = 4，128 bit 的上限对 f32 也是 4，得 4；`q` 是 min(4 ÷ 4, 64) = 1。两个访存在同一个切片里，shape 和 `order` 相同，都取最大值 4；元素总数 ÷ 线程数 = 4096 ÷ 128 = 32，不起限制。load 到此为止，是 4。store 还要和自己的值取 min，收回到 1，免得一个 warp 写出去的地址之间有空洞。两边 layout 不同，`x` 从 load 到 store 就要一次 `convert_layout`。
   </details>

4. `ttg.convert_layout` 从 `#blocked<{[1, 8], [8, 4], [4, 1], [1, 0]}>`（A 的 load layout）到 `#blocked<{[8, 1], [4, 8], [1, 4], [0, 1]}>`（同一张量的列优先 layout，`[128, 32]`）。用[转换代价的判定](#6-转换代价的判定)说它走哪条路。转过去之后，A 的第 11 行分在几个 warp 手上？

   <details markdown="1"><summary>答案</summary>
   源：lane 低 2 位管列（+8、+16），lane 高 3 位管行（+1、+2、+4），warp 2 位管行（+8、+16），寄存器低 3 位管列内的 8 个元素，其余寄存器位管行的高位。目标：寄存器低 3 位管行内 8 个元素，lane 低 2 位管行（+8、+16），lane 高 3 位管列（+1、+2、+4），warp 2 位管列（+8、+16）。复合之后，源的 warp 位（行 +8、+16）落到目标的 lane 低 2 位，warp 不是恒等，`quotient(warp)` 失败，走 shared memory。目标里 warp 管列 +8、+16，所以第 11 行的 32 列分在 4 个 warp 手上，每个 warp 8 列；原来全在 warp 1。这是一次转置式的重分布。
   </details>

5. 为什么 `#slice<{dim, parent}>` 要作为一种 layout 存在，而不是让 `tt.reduce` 的结果直接取一个新的 `#blocked`？

   <details markdown="1"><summary>答案</summary>
   两个原因。(1) **信息**：规约的 lowering 必须知道输入的哪些线程 / 寄存器持有同一行的元素才能决定「线程内加 → shuffle → shared memory」的分工；`#slice` 把父 layout 完整保留，lowering 直接从父 layout 的基向量读出这些信息；一个独立的 `#blocked` 丢掉了与输入的对应关系。(2) **零成本**：`#slice` 的语义「父 layout 压掉一维」恰好是规约完成后数据自然所在的位置（同一行的线程都持有该行的结果，是复制），不需要任何数据移动；同理 `expand_dims` 的输入取结果的 `#slice` 也是零移动。若结果取别的 layout，规约后还要一次 `convert_layout`。[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html) `RemoveLayoutConversions` 大量依赖「`slice` 与 `expand_dims` 互为逆」这个性质来推 layout。
   </details>

[^q0]: 默认 layout 由 `getDefaultBlockedEncoding` 给出 `sizePerThread = [1, 1]`、`order = [1, 0]`，智能构造在 `[64, 64]`、4 warp 上推出 `threadsPerWarp = [1, 32]`、`warpsPerCTA = [2, 2]`；tile `[2, 64]` 铺满 `[64, 64]` 需要 32 趟，所以寄存器维 5 位。基向量（输出 `(行, 列)`）：`lane` 的 5 位分别是 (0,1) (0,2) (0,4) (0,8) (0,16)，lane 号就是列号的低 5 位；`warp` 位 1 是 (0,32)、位 2 是 (1,0)；`register` 的 5 位是 (2,0) (4,0) (8,0) (16,0) (32,0)，寄存器号是行号的第 1 到 5 位。共 12 个输入位到 12 个输出位的双射。详见[第七章第 3 节](#3-64-64-的两张基向量表)。

[^q1]: 因为两个 layout 里 warp 位管的是下标的不同位。`#blocked` 的 warp 位管列 +32 和行 +1；`#mma<{warpsPerCTA = [2, 2], instrShape = [16, 8]}>` 的 warp 位管列 +8 和行 +16。`minimalCvtLayout` 算 `dst.invertAndCompose(src)`，得到源的 (寄存器, lane, warp) 到目标的 (寄存器, lane, warp)，再从最慢的维起做 `quotient`：源的 warp 位 1、2 分别映到目标的寄存器位 8 和 lane 位 4，目标的 warp 位来自源的 lane 位 8 和寄存器位 8，warp 维不是恒等，`quotient(warp)` 失败；剩下的映射输出维含 `warp`，`cvtReordersRegisters` 与 `cvtNeedsWarpShuffle` 都为假，`cvtNeedsSharedMemory` 为真。例如元素 `[1, 0]` 从 warp 2 的 T64:0 到 warp 0 的 T4:0，4096 个元素里有 3072 个要换 warp，而 `shfl.sync` 只能在 warp 内搬。从矩阵看，就是 warp 对应的行和列不是单位阵。详见[第七章第 6 节](#6-转换代价的判定)。
