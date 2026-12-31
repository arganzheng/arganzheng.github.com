---
layout: post
series: ml-compilers
title: "ML 编译器内部（16）：系列总结与通关自测"
subtitle: "ML Compiler Internals: Series Recap and Final Self-Test"
tags: [Compiler, MLIR, LLVM, Triton, TVM, GPU, AI-Infra]
catalog: true
date: 2026-06-20 20:00:00
updated: 2026-12-31
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 Triton v3.8.0（2026-08-28）发布于本文日期之后。

全系列回答总纲提出的一个问题：**一段块级的张量程序，怎样一步步变成一条条 GPU 指令，中间每一个决定是哪个 pass、凭什么分析做的。** [《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html)[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)讲通用机制；从[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)到[《AMD 后端》](/triton-compiler-amd-backend-one-matmul-on-gfx942.html)，跟着同一个 matmul 走完 Triton v3.8.0 的流水线；[《编译器开发者的工作台》](/ml-compiler-developer-workbench.html)讲出错时怎样查；[《TVM》](/tvm-schedule-language-and-auto-tuning.html)对照另一种分工。

本文不讲新内容，做三件事：把各篇压成一张表和一段回顾，拎出贯穿全系列的几条线，再给一套通关自测。各篇末尾的自测检验一篇读懂了没有，这里检验各篇能不能连起来用。

> **读完全系列，你应该能回答哪些问题？[^q0] 哪些数字与结论必须能脱口而出？[^q1] 怎么判断自己是「读过」还是「掌握」了？[^q2]**

## 一、总览：系列回答的问题与主线

系列的主张是：**一个编译器 = IR + pass + lowering**。Triton 把 layout 放进类型，把决定放进 pass，把正确性放进 verifier 与分析。产物里看得见的每样东西，例如一条 `ld.global.v4`、一个 `bar.sync`、一个 `convert_layout`、两个 shared memory 缓冲，都能追到某一个 pass 和它依据的某一个分析。

| 篇 | 回答的问题 | 一句话结论 | 必记 |
|---|---|---|---|
| [01 编译器的骨架](/compiler-skeleton-ir-ssa-and-passes.html) | 编译器由什么组成，「优化」是什么？ | 前端产出 IR，中端改写 IR，后端出机器码<br/>每次下降都丢一类信息，优化要做在信息还在的那一层<br/>标量 IR 上已经没有「这是矩阵乘」，所以 ML 编译器另起张量层的 IR | `sum({3, 1, 4})` 的 `s` 是一个 φ，依次取 0、6、8、16<br/>先内联再 LICM，乘法 6 次降到 4 次 |
| [02 LLVM](/llvm-the-shared-backend-and-nvptx.html) | LLVM 做什么、不做什么？ | NVPTX 后端不分配寄存器，产出的 PTX 是虚拟 ISA<br/>`ptxas` 是第二个编译器，寄存器数和 spill 由它决定 | `-O2` 是 119 项 pass，对 `sum` 跑 124 次，33 次改动 IR<br/>地址空间 1 / 3 / 5 = global / shared / local<br/>每线程 128 个寄存器：一个 SM 驻留 4 个 4-warp 的 block；255 个：2 个 |
| [03 MLIR（上）](/mlir-ir-structure-dialects-and-ods.html) | 一份 IR 由什么组成？ | 基础设施归 MLIR，内容归方言<br/>Operation 是唯一的单位；值只来自 op 的结果或 Block 的参数<br/>pass 通过接口认识 op | LICM 用 3 个接口回答 4 个问题<br/>layout 是张量类型的 encoding，类型不可变 |
| [04 MLIR（下）](/mlir-passes-pattern-rewriting-and-dialect-conversion.html) | 怎样改一份 IR？ | 手写遍历、Pattern Rewrite、Dialect Conversion 三种写法<br/>整个函数的类型一起换，用 Dialect Conversion | canonicalize 默认不做 CSE<br/>`unrealized_conversion_cast` 说明转换只做了一半<br/>Triton 对不上类型时插 `ttg.convert_layout` |
| [05 从 Python AST 到 TTIR](/triton-compiler-frontend-python-ast-to-ttir.html) | Python 函数怎样变成 TTIR？ | `@triton.jit` 存源码、不执行<br/>调用时按实参特化，再把语法树逐个节点翻译成 op | 整数看两件事：是不是 1、是不是 16 的倍数<br/>`a_ptrs` 一行变成 9 个 op<br/>`make_ttir` 八个 pass，198 个 op 到 60 个 |
| [06 AxisInfo](/triton-compiler-ttir-analysis-axisinfo.html) | 一条 load 凭什么可以取 128 bit？ | 要证明地址连续、起点对齐、谓词相同<br/>对应 contiguity、divisibility、constancy 三个下界<br/>证明不了就逐个读，慢但不会错 | `pid * 1024 + arange(1024)` → `[1024] [1024] [1]`<br/>换成 `pid * n` → divisibility 1，标量 load<br/>`a_ptrs`：`[1, 32] [2, 16] [1, 1]`，每线程连续 8 个 bf16 |
| [07 layout 系统与 Linear Layout](/triton-compiler-layouts-and-linear-layout.html) | layout 是什么？转换的代价怎样算？ | layout 是「线程和寄存器 → 张量下标」的函数，写在类型里<br/>所有 layout 都是 GF(2) 上的线性映射，由基向量表确定<br/>转换要不要过 shared memory，看 warp 位能不能剥掉 | 默认每线程 1 个元素；16 个转换，Coalesce 之后 23 个<br/>A 的 load layout：`[1, 8], [8, 4], [4, 1]`<br/>`A[11, 13]`：T109 → T45:5 → T14:7 与 T46:7 |
| [08 layout 优化与 Tensor Core 路径](/triton-compiler-layout-optimization-and-tensor-cores.html) | 二十多个 `convert_layout` 怎样变成 1 个？ | 局部改写、前后隔离、全局清理<br/>前向传播收拾数据，后向重物化收拾地址计算<br/>epilogue 那个两端都由硬件决定，消不掉 | 23 → 3 → 7 → 3 → 1<br/>`[128, 128]`、4 个 warp → `warpsPerCTA = [2, 2]`<br/>P·V 在 `[4, 1]` 下零指令，在 `[2, 2]` 下 8 轮、15 个 barrier |
| [09 软件流水](/triton-compiler-software-pipelining.html) | `num_stages` 变成了什么？ | 定提前量 → 分 stage → 拆出等待 → 展开循环<br/>缓冲数等于 load 与 `dot` 的 stage 差 | `num_stages = 3`：prologue 2 次 load、2 个缓冲、`async_wait {num = 2}`、15 个 iter_args |
| [10 异步硬件路径](/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html) | Hopper 和 Blackwell 把哪些事交给了硬件？ | TMA 搬数据，`wgmma` / `tcgen05` 自己去 shared memory 取操作数<br/>线程只剩发指令和等待，于是可以分工 | `wgmma` 多 1 个缓冲，共 3 个<br/>iter_args 从 15 个降到 4 个<br/>分工：2 个 warp 发 load，1 个发 MMA，4 个收尾 |
| [11 从 TritonGPU 到 LLVM](/triton-compiler-lowering-tritongpu-to-llvm.html) | 块级的 op 怎样变成每个线程的指令？ | 下标 = 值为 1 的各位的基向量异或<br/>规约维落在哪些输入位，就由哪一级来做<br/>barrier 由读写区间相交推出 | matmul：64 条 `mma.sync`、24 条 `ldmatrix`、24 条 `cp.async`、9 个 barrier（6 + 3）<br/>三块缓冲共 48 KB，占 32 KB |
| [12 编译流程、缓存与运行时](/triton-compiler-compile-pipeline-cache-and-runtime.html) | 编译产物存在哪，怎样启动？ | 先查进程内的字典，再查磁盘目录，都没有才编译<br/>所有 kernel 共用一个 C launcher | key 五个成分；`.json` 34 个字段<br/>2 个 `BLOCK_SIZE` × 3 类 stride × 2 种架构 = 12 个目录 |
| [13 AMD 后端](/triton-compiler-amd-backend-one-matmul-on-gfx942.html) | 换一家硬件，哪些照用、哪些重写？ | 只向 layout 提问的 pass 共用<br/>选矩阵乘指令、流水、访存改写各写一套<br/>LLVM 直接出机器码，没有第二个编译器 | gfx942：wave 64、MFMA `32x32x8` 共 48 条<br/>两级流水只要 1 个缓冲<br/>144 个 VGPR，Occupancy 3 |
| [14 编译器开发者的工作台](/ml-compiler-developer-workbench.html) | 结果错了，怎样找到是哪个 pass？ | 先用解释器分清是 kernel 错还是编译器错<br/>用好版本接着编来二分<br/>缩成 lit 测试，确认它在坏版本上失败 | matmul 70 个 pass，最多 7 轮<br/>`MLIR_ENABLE_DUMP` 打的是每个 pass 之前的 IR<br/>lit 279 个文件，9.5 秒，不需要 GPU |
| [15 TVM](/tvm-schedule-language-and-auto-tuning.html) | 把决定权交给写调度的人，会怎样？ | 算法写一份，调度另写一份<br/>原语带前置检查，不合法就拒绝，所以可以让机器搜索<br/>风险跟着决定权走 | CPU 128³：1089 → 52 μs<br/>搜索空间：Triton 10–50 个 config，MetaSchedule 10⁵–10⁶ 条 trace |

Table: 正文各篇的问题、结论与必记

### 1. 本文的章节安排

| 章 | 内容 |
|---|---|
| 二 | 逐篇回顾：核心问题、结论、常见误解 |
| 三 | 贯穿全系列的线：一个 kernel 的完整路径、一个元素的完整路径、五条设计上的线、产物的四档寿命、概念表 |
| 四 | 常见误区表 |
| 五 | 通关自测：A 判断与计算 10 题、B 跨篇综合 5 题、C 面试题 7 题、D 掌握判据 |
| 六 | 系列在地图上的位置、下一步与延伸阅读 |

Table: 本文的章节安排

## 二、逐篇回顾

### 1. 第一篇：编译器的骨架

**核心问题**：`a * b + c` 这一行代码在 LLVM 里是两条标量指令；同样这一行在 Triton 里是两个块级 op，操作 `tensor<128x64xf32>`。两者的「优化」分别指什么？为什么后者的优化空间不能在前者上做出来？

**结论**：在 LLVM 里是两条标量指令，优化是合成一条 `fma`、向量化、外提不变量，对象是一个线程的指令流。在 Triton 里是两个块级 op，优化是选 layout、换上 Tensor Core、提前 load，对象是整块张量。后者在前者上做不出来，因为下降到标量 IR 时「这是一个 `[128, 64]` 的张量」已经丢了，线程映射也已经写死在地址算术里。

- **SSA**：每个值在文本上只有一个定义，「值从哪来」成了一个指针。
- **数据流分析**：格、传递函数、汇合，迭代到不动点。结论一定安全，但可能偏保守。
- **pass 的次序有后果**：先内联再外提，乘法从 6 次降到 4 次；反过来仍是 6 次。

**常见误解**：SSA 是一种优化（它是一种表示）；φ 是运行时执行的指令；「下降」只是翻译（每一步都在丢信息、做决定）。

### 2. 第二篇：LLVM

**核心问题**：Triton 生成的 LLVM IR 里没有任何一处提到寄存器数量，最终 kernel 却可能因为寄存器不够而 spill 到 local memory。这个决定是谁做的、在哪一步、能不能从 Triton 侧影响它？

**结论**：由 `ptxas` 决定，在 `make_cubin` 那一步。LLVM 的 NVPTX 后端输出的 PTX 用无限多的虚拟寄存器，不做分配。Triton 只能间接影响：`num_warps` 翻倍，每线程持有的元素减半；`num_stages` 减一，在飞的 load 少一组；tile 变小，累加器变小。`maxnreg` 限制每线程的寄存器数，用来保住驻留的 block 数，超出的部分会 spill。

- **访存宽度**：LLVM 对普通 `load` 看 `align`。Triton 的 `tt.load` 自己算好宽度，写死在内联 PTX 里，不走这条路。
- **AMDGPU** 后端由 LLVM 一直做到机器码，寄存器数直接打印。

**常见误解**：PTX 是机器码；`.reg .b32 %r<9>` 是寄存器用量（它数的是名字）；`maxnreg` 能减少 spill（它会增加 spill）。

### 3. 第三篇：MLIR（上）

**核心问题**：`scf.for` 是一个 Op，它的循环体是一个 Region，循环携带的值（iter_args）是 Block 的参数。在这种表示下，「循环不变量外提」这个优化需要哪些信息、从哪些接口拿？为什么 MLIR 不像 LLVM 那样用 φ 函数？

**结论**：LICM 要知道四件事，由三个接口回答：循环在哪、操作数是否都定义在循环外（`LoopLikeOpInterface`），有没有内存效应（`MemoryEffectsOpInterface`），提前执行是否安全（`ConditionallySpeculatable`）。

MLIR 不用 φ，是因为 φ 是一条要处处特殊对待的指令。Block 参数把来源写在每条跳转的实参上，与函数参数、循环携带的值是同一个机制。

- **ODS**：一段声明生成 op 的 C++ 类；verifier、folder、canonicalizer 要手写。
- **类型不可变**：给一个值换 layout，就要产生一个新值，再把使用者改过去。

**常见误解**：方言是一门语言（它是一个前缀加一组定义）；`func.func` 是特殊的容器（它是带 Region 的 op）；`TritonLICM` 和通用 LICM 一样保守（循环里只有读时，它会外提地址不变的 `tt.load`）。

### 4. 第四篇：MLIR（下）

**核心问题**：`ConvertTritonToTritonGPU` 要把没有 layout 的 `tensor<128x32xbf16>` 全部变成带 layout 的 `tensor<128x32xbf16, #blocked1>`，过程中几乎每个 Op 的操作数和结果类型都要换。这为什么用 Dialect Conversion，而不用 greedy pattern rewrite？TypeConverter 在其中做什么？

**结论**：换类型手工也能做，前后插转换就行，`Coalesce` 就是这样改单个 load 的。整个函数都要换时，有四件事要自己写：在哪里插转换、旧值对应哪个新值、`scf.for` 的 Block 参数怎样跟着换、怎样确认没有漏掉的 op。greedy rewrite 都不管，Dialect Conversion 都管。

TypeConverter 做两件事：规定没有 layout 的张量变成默认的 `#blocked`；规定类型对不上时插 `ttg.convert_layout`。

- **greedy driver** 对每个 op 先判死，再 `fold`，再试 pattern，反复扫到没有改动。`max-iterations` 只限外层轮数。

**常见误解**：canonicalize 会顺手合并重复计算（默认不做 CSE，`(x*8 + 7) - x*8` 要先 CSE）；看到 `unrealized_conversion_cast` 就是 bug（中间状态里正常，最后还剩才是问题）；Triton 的 pass 都是 pattern（`Coalesce`、`RemoveLayoutConversions` 是手写遍历）。

### 5. 第五篇：从 Python AST 到 TTIR

**核心问题**：Triton 的前端在编译期就知道每个 `constexpr` 的值和每个整数参数是否是 16 的倍数，这些信息是怎么从「调用时的实参」传到「编译出的 IR」里的？为什么 `x_ptr + offsets` 在 TTIR 里是 `tt.addptr` 而不是 `arith.addi`？

**结论**：分两条路。`constexpr` 的值直接进常量表，在函数体里就是一个 Python 值；整数实参只记类别，是 16 的倍数就在形参上挂 `tt.divisibility = 16`，等于 1 就当成 `constexpr`。编译器看不到其他实参的值。

`x_ptr + offsets` 按操作数的类型在编译期分派：左边是指针，就生成 `tt.addptr`。它保留了元素类型和「这是地址」这两样信息，AxisInfo 对它有专门的规则。

- **`for`**：先空跑一遍循环体，找出循环携带的变量，再真正翻译。
- **隐式广播**的规则与 NumPy 相同；只有显式的 `broadcast_to` 要求秩相同。

**常见误解**：Triton 执行了 Python 函数（它遍历语法树）；`constexpr` 只是「常量」（它还决定编译几个版本）；两个 `addptr` 总会合并（直接嵌套、偏移是 i64 或常量时才合并，matmul 的 `a_ptrs` 就没有）。

### 6. 第六篇：AxisInfo

**核心问题**：`offs = pid * BLOCK + tl.arange(0, BLOCK)`，`BLOCK = 1024`，`pid` 是 `tt.get_program_id`。编译器如何推出 `offs` 沿这一维 contiguity 为 1024、divisibility 为 1024？如果用户写的是 `offs = pid * n + tl.arange(0, BLOCK)`，`n` 是运行时整数，结论变成什么？多了一个 `tl.multiple_of(n, 16)` 又变成什么？

**结论**：`BLOCK` 是常量 1024 时，`pid * 1024` 的 divisibility 是 1024，`splat` 之后 1024 个都相等；`arange` 连续 1024 个。对齐的起点加连续的一段，仍然连续、仍然对齐，得到 `[1024] [1024] [1]`。

换成 `pid * n`，`n` 没有标记，divisibility 掉到 1。数据其实还是连续的，但编译器证明不了每个线程那一段从对齐的地址开始，load 退化成标量。`tl.multiple_of(n, 16)` 写在形参上什么也没挂上，要写在 `pid * n` 上才恢复。

- **宽度**取几个上限里最小的：128 bit 装几个、对齐、contiguity、layout 给每线程的连续个数；有 mask 时再与它的 constancy 取最小。

**常见误解**：连续就能一次读 128 bit（还要对齐）；提示写错了会报错（不检查，直接生成错位的访存）；`tl.assume` 能代替 `tl.multiple_of`（AxisInfo 不读它）。

### 7. 第七篇：layout 系统与 Linear Layout

**核心问题**：一个 `[64, 64]` 的 BF16 张量、`num_warps=4`，写出它默认 `#blocked` layout 的 Linear Layout 矩阵（哪些输入位映射到哪些输出位）。 它到 `#nvidia_mma` 累加器 layout 的转换，为什么不能只用 warp 内 shuffle 完成，而必须经过 shared memory？从矩阵的哪一部分能看出来？

**结论**：`[64, 64]` 的默认 `#blocked`：lane 的 5 位管列 1 到 16，warp 的低位管列 32、高位管行 1，寄存器的 5 位管行 2 到 32。

到 `#mma` 要过 shared memory，因为两边的 warp 位管的是不同的行列：`#mma` 的 warp 位管列 8 和行 16。4096 个元素里有 3072 个要换 warp，而 `shfl` 只能在 warp 内搬。从矩阵上看，就是 warp 那几行几列不是单位阵。

- **四种 layout**：`#blocked` 由编译器选；`#mma` 由硬件规定；`#dot_op` 跟着累加器走；`#slice` 是父 layout 去掉一维。
- **Coalesce** 按 AxisInfo 给每个 load / store 换一个访存友好的 layout，前后各插转换，16 个变 23 个。

**常见误解**：layout 是运行时的数据结构（它只存在于编译期）；swizzle 要在 layout 之外另外处理（它也是线性映射）；`sizePerThread` 由用户选（Coalesce 按 AxisInfo 定）。

### 8. 第八篇：layout 优化与 Tensor Core 路径

**核心问题**：Coalesce 之后，一个 matmul kernel 的 TTGIR 里有二十多个 `convert_layout`；`RemoveLayoutConversions` 跑完还剩几个，最终只有一个在 epilogue。为什么那一个消不掉——它的两端各被什么"锚"住了？如果 kernel 的输出也是 `tl.dot` 的输入（例如 attention 的 P·V），它就能消掉，为什么？

**结论**：第一次清理之后剩 3 个，流水化之后剩 epilogue 那 1 个。它一端是 `tt.dot`，fragment 由硬件指令规定；另一端是 `tt.store`，layout 是为合并访存选的。中间只有一个 `truncf`，前向传播到 `store` 就停，后向重物化到循环结果就停。四分之三的元素要换 warp，只能过 shared memory。

attention 的 P 不用搬，是因为下一个 `dot` 要的 A fragment 与 C 的 fragment 是同一种分法。`warpsPerCTA = [4, 1]` 时两张基向量表完全相同，转换是恒等，一条指令都没有。换成 `[2, 2]`，每个 warp 缺一半的列，就要过 shared memory。所以链式 `dot` 把 warp 全放在 M 上。

**常见误解**：`convert_layout` 都很贵（恒等和只动寄存器的零指令）；`RemoveLayoutConversions` 是一组 pattern（它是一千六百多行的手写算法）；`AccelerateMatmul` 会去改上游 load 的 layout（它只改 `dot` 自己）。

### 9. 第九篇：软件流水

**核心问题**：`num_stages=3` 的 matmul 循环流水化之后，循环开始前先发几次 load？循环体里的 `async_wait` 等的是哪一批？shared memory 里有几个缓冲，为什么不是 3 个？

**结论**：先发 2 次 load，迭代 0 和迭代 1 的。循环体里 `async_wait {num = 2}` 等的是最老的一批：每次迭代提交 A、B 两组，放过最新的两组，等于要求再往前那次迭代的数据到齐。

缓冲是 2 个：load 在 stage 0，`dot` 在 stage 2，缓冲数等于两者之差。`num_stages` 数的是一次迭代切成几段，比它大 1。

- 默认没有单独的 epilogue，越界的拷贝用 mask 关掉。
- 间接寻址时，两层 load 平分提前量。

**常见误解**：`num_stages` 就是缓冲数；`wait_group N` 是等 N 组（它是允许 N 组还没完成）；带非零 `other` 的 load 不能流水（照样能，读回之后补一个 `select`）。

### 10. 第十篇：异步硬件路径

**核心问题**：Hopper 上换成 TMA + `wgmma` 之后，缓冲为什么从 2 个变成 3 个？多出来的 mbarrier 是谁在等谁？Blackwell 上打开 warp specialization，哪些 op 分给了哪些 warp，它们怎样握手？

**结论**：`wgmma` 直接读 shared memory，发出就返回。它没做完时缓冲不能覆盖，所以比 `mma.sync` 多占一轮，缓冲数是 stage 差 + 1 = 3。mbarrier 每个缓冲一个，等的一方是要做 MMA 的 warp group，被等的是 TMA 引擎；到达数和字节数都到齐，phase 才完成。

warp specialization 分三个区：2 个 warp 只发 load，1 个 warp 只发 MMA，原来的 4 个 warp 收尾。每个缓冲配「满」「空」两个 mbarrier，两边靠它们握手。

- **Blackwell** 的累加器放进 Tensor Memory，循环期间不占寄存器。
- **Gluon** 用同样的 op，layout、缓冲数、同步都由人写。

**常见误解**：换到 Hopper 上重编一次就会用 TMA（要把指针参数换成 tensor descriptor）；mbarrier 等的是另一个线程（在 TMA 这里等的是硬件引擎）；warp specialization 取代了流水（它把流水的几件事分给不同的 warp）。

### 11. 第十一篇：从 TritonGPU 到 LLVM

**核心问题**：TTGIR 里没有一处写 `bar.sync`，生成的 PTX 里却有将近十个。每一个是哪个分析、根据什么信息插进去的？一个 `tt.reduce` 沿 axis=1 规约 `[128, 64]` 的张量，下降后哪一部分是寄存器内加法、哪一部分是 `shfl.sync`、哪一部分要经过 shared memory——这由什么决定？

**结论**：matmul 有 9 个 barrier。6 个由 `Membar` 插：它拿着每块缓冲的地址区间和每个 op 声明的读写，记住上一个 barrier 以来的访问，新访问与之相交就在前面插；`async_wait` 之后也插，因为它只等到本线程自己的拷贝。另外 3 个由 epilogue 的 `convert_layout` 自己发。

`reduce` 分三级，由规约维落在哪些输入位决定：寄存器位在线程内相加；每个 lane 位一次 `shfl`；warp 位先借 shared memory 换到 lane 上，再 `shfl`。`[128, 64]` 沿 axis = 1，默认 layout 每行 5 次 `shfl`、再跨一次 warp；`#mma` 每行先在线程内加 7 次，只要 2 次 `shfl`。

**常见误解**：barrier 都是 lowering 顺手插的（大部分来自一个独立的分析）；shared memory 用量是各缓冲之和（不同时活跃的共用地址）；`cp.async.wait.group` 之后不用 barrier（别的线程的拷贝可能还没到）。

### 12. 第十二篇：编译流程、缓存与运行时

**核心问题**：同一个 `@triton.jit` 函数，用不同的 `BLOCK_SIZE` 调、用 stride 为 1 与不为 1 的张量调、在 A100 与 H100 上调，各产生几个 cache 目录？改了 Triton 的一个 pass 之后，旧的 cache 为什么仍然会被命中，怎样让它失效？

**结论**：`BLOCK_SIZE` 按值、stride 按类别（1、16 的倍数、其他）、架构按型号，三者独立，目录数相乘：两个 `BLOCK_SIZE` 时最多 2 × 3 × 2 = 12 个。

改了 pass 仍命中旧缓存，是因为 key 看的是 `libtriton.so`，不看 C++ 源码。没有重新构建，或构建产物装到了另一个环境，key 就不变，改动也没有生效。先看 Python 加载的是哪一份 `.so`。

- dump 与 override 都排在查缓存之后，要配 `TRITON_ALWAYS_COMPILE=1`。
- launcher 是所有 kernel 共用的一个 C 函数，每个特化只多一张「第 i 个参数怎样取」的表。

**常见误解**：`n` 变了就要重编（类别不变就直接启动）；所有环境变量都影响 key（只有名单上的）；`.json` 里有寄存器数（加载后才问驱动）。

### 13. 第十三篇：AMD 后端

**核心问题**：B 读进寄存器之后，为什么要先转置一次再写进片上内存，而 A 不用？循环一边算这一轮、一边取下一轮，为什么只要一份缓冲就不会写坏正在用的数据？

**结论**：MFMA 要每个 lane 给出 4 个沿 k 连续的 bf16。A 在显存里本来就沿 k 连续；B 沿 n 连续，所以每个 lane 先把手上同一列的两行配成一对，再写进 LDS。NVIDIA 的 `ldmatrix` 能在读的时候转置，不需要这一步。

一份缓冲就够，是因为取来的数据先停在寄存器里，等本轮的读完、过一次 barrier，再写进同一份缓冲。由硬件直接写 LDS 的异步拷贝控制不了写入的时刻，才要多一份。

- **block pingpong** 把访存和矩阵乘各归一簇，用优先级让两个 wave 错开。

**常见误解**：换后端要重写整条流水线（只向 layout 提问的 pass 都能共用）；`#amd_rotating_shared` 是缓冲区轮换（它是按列号异或，减少 bank conflict）；AMD 也有 `ptxas` 那一级（没有）。

### 14. 第十四篇：编译器开发者的工作台

**核心问题**：一个用户报告「某个形状的 kernel 结果错误」。从这个 Python 复现脚本出发，怎样定位到是哪个 pass 引入的错误，并把它固定成一个几十行的 lit 测试？

**结论**：固定复现 → 解释器跑一遍，分清是 kernel 错还是编译器错 → 关掉 LLVM 和 `ptxas` 的优化，看错误还在不在 → 抓一份最终结果出错的全程 dump → 取中间一份，用**好版本**跑完剩下的 pass：对，错误在切口之后；错，在切口之前 → 读那个 pass 的前后 diff → 缩成几十行 → 写成 lit 测试，确认它在坏版本上先失败。

全篇跟着的 #10646，错在 `RemoveLayoutConversions` 的一张查找表：`convert_layout` 删掉了，以它为键的一行还在，第 200 行的偏移从 136 变成 256。

- **性能回归**先把「慢」换成 IR 里数得出的差异，`git bisect run` 才可靠。

**常见误解**：改编译器必须有 GPU（lit、C++ 单元测试、编到 PTX 都不用）；用出错的那个版本从中间接着编也能二分（两边都是错，分不出来）；跑一次通过就算对（#10646 约 12 次才错 1 次）。

### 15. 第十五篇：TVM

**核心问题**：同一个 `[M, N, K]` 的矩阵乘，Triton 用户决定 `BLOCK_M / BLOCK_N / BLOCK_K` 和 `num_warps`，其余交给编译器；TVM 用户（或 MetaSchedule）决定完整的循环嵌套、每一层的存储位置和线程绑定。两者的搜索空间分别有多大？各自把「可能做错」的风险放在了哪里？

**结论**：Triton 用户侧是 `autotune` 列出的 10–50 个 config，每个 config 之下的 layout、流水、指令由编译器推出，没有第二层搜索。MetaSchedule 的空间是带决策点的 trace，一个矩阵乘就有 10⁵–10⁶ 条，靠代价模型筛、真机测。

风险跟着决定权走。Triton 放在编译器的启发式里，选错了用户只能换 config 或改用 Gluon。TVM 放在写调度的一方；原语带前置检查，写得不好多半只是慢。检查可以关掉，`tensorize` 也相信 intrinsic 的作者，所以「不会算错」是有前提的。

- **DLight** 用规则写调度，不搜索，相当于把 Triton 的自动决定写成看得见的原语。

**常见误解**：TVM 是全自动的（自动化在调度之上，编译器本身照着做）；TVM 建在 MLIR 上（它自成一套 IR，和 MLIR 只在 LLVM 处相遇）；TVM 直接生成 PTX（CUDA 路径生成 CUDA C，交给 `nvcc`）。

## 三、贯穿全系列的几条线

### 1. 一个 kernel 的完整路径

matmul kernel（`[128, 128, 32]`、bf16、`num_warps = 4`、`num_stages = 3`、`sm_80`）逐站能看到什么：

| 站 | 篇 | 输入 → 输出 | 关键数字 |
|---|---|---|---|
| 前端 | 05 | Python 语法树 → TTIR | 9 个形参（`constexpr` 不成为形参）<br/>198 个 op 整理到 60 个 |
| AxisInfo | 06 | 每个值的三个数 | `a_ptrs`：`[1, 32] [2, 16] [1, 1]`，每线程连续 8 个 |
| 初始 layout | 07 | TTIR → TTGIR | 16 个 `convert_layout` |
| Coalesce | 07 | load / store 换 layout | A `[1, 8], [8, 4], [4, 1]`<br/>B、C `[1, 8], [2, 16], [4, 1]`<br/>23 个转换 |
| 第一次清理 | 08 | 前向传播加后向重物化 | 3 个 |
| AccelerateMatmul | 08 | `dot` 换到 `#mma`，`warpsPerCTA = [2, 2]` | 7 个 |
| 第二次清理 | 08 | `#mma` 传遍循环 | 3 个：A、B 各一个，epilogue 一个 |
| 流水化 | 09 | 循环展开 | 2 个缓冲、prologue 2 次 load、`async_wait {num = 2}`、15 个 iter_args<br/>1 个 `convert_layout` |
| 分配 shared memory | 11 | 每块缓冲一个偏移 | `ttg.shared = 32768`，epilogue 的 scratch 重用 A 的地址 |
| 下降 | 11 | TTGIR → LLVM IR | 64 条 `mma.sync`、24 条 `ldmatrix`、24 条 `cp.async`、9 个 barrier、16 条 `st.global.v4` |
| LLVM → PTX → cubin | 02、12 | NVPTX 后端，再起一次 `ptxas` | 寄存器数在这里才定<br/>产物按 key 落盘 |
| 换成 Hopper | 10 | 同一个循环，`sm_90` | 3 个缓冲，`ttg.shared = 49152`<br/>用 TMA 之后 iter_args 4 个 |
| 换成 AMD | 13 | 同一份源码，`gfx942` | wave 64、48 条 MFMA、1 个缓冲、16 KB LDS<br/>144 个 VGPR，Occupancy 3 |

Table: 一个 matmul kernel 的完整路径

### 2. 一个元素的完整路径

从[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)起，正文一直跟着 A 的一个元素 `A[11, 13]`。`Tt:r` 是线程 t 的第 r 个元素：

| 在哪一步 | 它在哪 | 由什么决定 | 篇 |
|---|---|---|---|
| 默认 `#blocked` | 归 T109 | 每线程 1 个元素，行优先 | 07 |
| Coalesce 之后 | 归 T45:5 | 地址连续、对齐，每线程连续 8 个 | 07 |
| 从 global memory 出发 | 第 11290 字节 | A 每行 512 个元素 | 11 |
| 进 shared memory | 第 714 字节 | T45 发一条 `cp.async` 搬 16 字节；第 11 行的 swizzle 是异或 1 | 07、11 |
| 等一个 barrier | — | 搬它的是 T45，用它的是别的线程 | 11 |
| 喂给 Tensor Core | T14:7 和 T46:7 | `#dot_op` 按 fragment 分；两个 warp 各要一份 | 07、11 |

Table: `A[11, 13]` 走过的路

结果 C 的一个元素 `C[10, 17]` 走另一段：算完在 T8:7，写回之前换到 T34:9，从 warp 0 到了 warp 1。这就是 epilogue 那个 `convert_layout` 要过 shared memory 的原因（[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)）。

### 3. 五条线

- **信息在哪一层还在，决定就在哪一层做**。[《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html)提出这条原则；[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)把 layout 写进类型，让它在整个 TTGIR 阶段都看得见；[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)说明 Triton 为什么把 `scf` 保留到最后。
- **局部改写，前后隔离，全局清理**。`ConvertTritonToTritonGPU`、`Coalesce`、`AccelerateMatmul` 都只改自己的 op，用 `convert_layout` 和外面隔开，再由 `RemoveLayoutConversions` 统一收拾。每个 pass 因此都能写得简单。
- **接口让分析不必认识具体的 op**。LICM 不认识 `scf.for`（[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)），`Membar` 不认识 `cp.async`（[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)），只向 layout 提问的 pass 在 AMD 上照用（[《AMD 后端》](/triton-compiler-amd-backend-one-matmul-on-gfx942.html)）。
- **编译器只能证明，不能猜**。证明不了对齐，就逐个读（[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)）；证明不了两段地址不相交，就插 barrier（[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)）。结果总是对的，慢在哪里要靠读 IR 找。
- **谁来决定**。编译器全定（XLA、Inductor）、用户定 tile（Triton）、作者全定（TVM 调度、CUTLASS、Gluon），是同一条轴上的不同位置，风险跟着决定权走（[《TVM》](/tvm-schedule-language-and-auto-tuning.html)）。

### 4. 一次编译产出的东西，只有四档寿命

各篇出现过的东西，按「活多久」归类只有四档，外加一类从来不留痕的：

| 寿命 | 具体是什么 | 谁产出 | 什么时候没的 | 篇 |
|---|---|---|---|---|
| 只活在一个 pass 里 | AxisInfo 的三个数 | `AxisInfoAnalysis` | IR 一改就失效，留下的只有它影响过的 layout 与访存宽度 | 06 |
| ^^ | shared memory 的活跃区间与干涉图 | `AllocateSharedMemory` | 写出偏移之后即弃 | 11 |
| ^^ | 上一个 barrier 以来的读写记录 | `Membar` | 插完 barrier 即弃 | 11 |
| ^^ | 重物化的代价估算、冲突消解的中间状态 | `RemoveLayoutConversions` | 做完决定即弃 | 08 |
| 活一次编译 | TTIR / TTGIR 的 op 与类型 | 前端与各 pass | 下降到 LLVM 方言时整体消失 | 05、11 |
| ^^ | layout（张量类型上的 encoding） | `ConvertTritonToTritonGPU` 与各 layout pass | 同上：展开成地址算术 | 07、08 |
| ^^ | 提示属性 `tt.divisibility` 一族 | 前端按实参标；`tl.multiple_of` 一族挂 | 挂在那一个 op 上，op 被替换就不跟着走 | 05、06 |
| ^^ | shared memory 偏移、mbarrier、warp 的分区 | `AllocateSharedMemory`、流水化、warp specialization | 变成 PTX 里的地址和指令，来历不再可见 | 10、11 |
| 按 hash 落盘，跨进程 | `.source` / `.ttir` / `.ttgir` / `.llir` / `.ptx` / `.cubin` | 后端的每一级 | key 的五个成分有一个变才重算 | 12 |
| ^^ | 34 个字段的 `.json` 元数据 | 各级往同一个字典累积 | 同上 | 12 |
| 永久 | pass 的 `.cpp` 与 `.td` 声明、lit 测试 | 开发者 | —— | 14 |
| 从来不留痕 | 「为什么选了这个 layout」「为什么这个循环没流水化」 | 各 pass 的代价模型与条件判断 | 当场作废：IR 只记结果，不记理由 | 14 |

Table: 全系列产物的四档寿命

**说明**：

1. **排障时手上有什么，由寿命决定**。能存下来再看的只有第三档；`MLIR_ENABLE_DUMP` 把第二档临时拍成第三档，每个 pass 之前的 IR 落一份，二分定位就建立在这一点上。第一档没有办法存，只能用 `triton-opt -test-print-alignment` 这类打印开关现场重算。
2. **「改了没生效」有两个相反的版本**。第三档活得太长：改了 `.cpp` 却没重建，命中旧 cubin。第一档看不见：改了一处提示，分析的结论没变，而你只看到 PTX 还是老样子。后一种要打印的是 AxisInfo，不是 PTX。
3. **用户能直接告诉编译器的事实，只有提示属性**。它不是断言，也不是运行时检查，说错了没人发现，生成的访存会读写错位的地址。
4. **lit 测试是唯一把一个决定写成可执行事实的地方**。所以给 Triton 提 PR 要带 lit 测试；读一个陌生的 pass，也先读它的测试。

### 5. 概念表

| 概念 | 一句话 | 篇 |
|---|---|---|
| SSA / φ / Block 参数 | 每个值只有一个定义；汇合处的选择；MLIR 用跳转实参代替 φ | 01、03 |
| 数据流分析 / 格 / 汇合 | 有限高度的格上迭代到不动点；汇合取两边都成立的 | 01、04、06 |
| pass / pattern / conversion | 变换的容器；局部形状改写；类型一起换的改写 | 04 |
| Trait / Interface | 静态性质；可查询的方法集。pass 靠它们认识 op | 03 |
| contiguity / divisibility / constancy | 连续几个；每段开头对齐到多少；连续几个相同 | 06 |
| layout / encoding | 线程和寄存器 → 张量下标，写在类型里 | 07 |
| Linear Layout | GF(2) 上的线性映射，由基向量表确定 | 07 |
| 锚点 / 重物化 | layout 不能改的 op；在目标 layout 下重算一遍，换掉一次搬运 | 08 |
| stage / 缓冲数 | 一次迭代切成的段；load 与使用者的 stage 差 | 09 |
| mbarrier / phase | 硬件计数的同步对象；复用时区分轮次的一位 | 10 |
| scratch | op 需要的临时 shared memory，可与不同时活跃的缓冲共用地址 | 11 |
| RAW / WAR / WAW | 先写后读、先读后写、先写后写；相交就要 barrier | 11 |
| 缓存 key | 编译器自己、源码与特化、`ptxas` 与架构、选项、名单上的环境变量 | 12 |
| wave / LDS / MFMA | AMD 的 warp、shared memory、矩阵乘指令 | 13 |
| S 轴 / R 轴 / 原语 | TVM 里互相独立的轴、要规约的轴、保持语义的变换 | 15 |
| trace | 一串调度原语加决策点，MetaSchedule 在它上面搜索 | 15 |

Table: 贯穿全系列的概念表

## 四、常见误区

| 误区 | 事实 | 篇 |
|---|---|---|
| Triton 编译器决定寄存器数 | `ptxas` 决定；Triton 只能经 `num_warps`、`num_stages`、tile、`maxnreg` 间接影响 | 02 |
| 缓存里的 `.llir` 是 lowering 刚出来的 IR | 是 O3 之后的；优化前要看 MLIR 的 LLVM 方言那一步 | 02、14 |
| canonicalize 会做所有代数简化 | 只做规范化，默认不做 CSE | 04 |
| `Combine` 合并所有地址运算 | 直接嵌套、偏移是 i64 或常量时才合并 | 05 |
| 地址连续就能一次读 128 bit | 还要对齐，谓词也要相同 | 06 |
| `sizePerThread` 是用户选的 | Coalesce 按 AxisInfo 定，用户只能用提示影响 | 07 |
| 所有 `convert_layout` 都走 shared memory | 恒等和只动寄存器的零指令，只跨 lane 的用 `shfl` | 07、08、11 |
| epilogue 的转换是优化没做好 | 两端都由硬件决定，消不掉；可以用 Gluon 直接以 `#mma` 写回，或在 Hopper 上用 TMA 写回 | 08、10 |
| `num_stages = 3` → 3 个缓冲 | 2 个；Hopper 的 `wgmma` 再加 1 | 09、10 |
| TTGIR 里写了 barrier | 一个都没有；由 `Membar` 推出，或由 `convert_layout`、`reduce` 的 lowering 发 | 11 |
| shared memory 用量等于各缓冲之和 | 不同时活跃的共用地址；matmul 是 32 KB，不是 48 KB | 11 |
| 改了 `.cpp` 就生效 | 要重新构建，而且装进 Python 加载的那份 Triton | 12、14 |
| 换后端要重写整条流水线 | 只向 layout 提问的 pass 都能共用 | 13 |
| 用同一个编译器从中间接着编，就能二分 | 要用好版本，否则切口两边都是错 | 14 |
| TVM 的调度怎么写都不会算错 | 原语会拒绝不合法的变换；但检查可以关，`tensorize` 的 intrinsic 要自己保证对 | 15 |
| 改编译器必须有 GPU | lit、C++ 单元测试、`triton-opt`、编到 PTX 与 AMD 机器码都不需要 | 14 |

Table: 常见误区与事实

## 五、通关自测

### A. 判断与计算（10 题）

1. 判断：`mem2reg` 之后 IR 里不再有内存操作。

   <details markdown="1"><summary>答案</summary>
   错。它只提升可提升的 `alloca`（地址未逃逸、只被 load / store）；数组参数 `a[i]` 的 `load` 仍是内存操作。`sum` 的例子里 `%0 = load i32, ptr %arrayidx` 留下了。
   </details>

2. 计算：`tensor<256x64xbf16>`、`num_warps = 8`。默认 `#blocked` 的 `threadsPerWarp` / `warpsPerCTA` 是什么？每线程几个寄存器（元素）？

   <details markdown="1"><summary>答案</summary>
   `sizePerThread = [1, 1]`、`order = [1, 0]`；第 1 维 64 个元素需要 64 个线程：`threadsPerWarp[1] = 32`、`warpsPerCTA[1] = 2`；剩 1 lane、4 warp 给第 0 维：`threadsPerWarp = [1, 32]`、`warpsPerCTA = [4, 2]`。tile `[4, 64]`，铺 `[256, 64]` 需 64 趟 → 每线程 64 个元素。
   </details>

3. 判断：`tt.load` 的 `other` 值通过在 PTX 里加一条 `selp` 实现。

   <details markdown="1"><summary>答案</summary>
   错。先 `mov` 默认值进目标寄存器，再发**带谓词**的 `@p ld.global.vN`——谓词为假时 load 不执行，寄存器保留默认值。
   </details>

4. 计算：`offs = pid * BLOCK + tl.arange(0, BLOCK)`，`BLOCK = 512`，`x_ptr` 是对齐的 f16 指针。`tl.load(x_ptr + offs)` 每线程几条 load、什么宽度？`num_warps = 4`。若 `BLOCK = 512` 但 `pid` 换成 `tl.program_id(0) * 3`？

   <details markdown="1"><summary>答案</summary>
   `offs` contiguity 512、divisibility gcd(512, 2³⁰) = 512；指针 divisibility gcd(16, 512 × 2) = 16 字节 → alignment min(16 / 2 = 8, 512) = 8 个 f16 = 128 bit；每线程 512 / 128 = 4 个元素 < 8，`vec = min(8, 4) = 4` → 一条 `ld.global.v2.b32`（64 bit）。换成 `pid * 3`：3 里没有 2 的因子，divisibility 是 1，加上 `arange` 之后仍是 1 → 指针 divisibility 2 字节 → alignment 1 → 4 条 `ld.global.b16`。
   </details>

5. 判断：`RemoveLayoutConversions` 的锚点包括所有 `tt.load`。

   <details markdown="1"><summary>答案</summary>
   错。只有 `isExpensiveLoadOrStore`——元素数 ≥ 线程数——的 load / store 是锚点；小张量的 load 用什么 layout 影响不大，可以跟着别人走，也可以被重物化。
   </details>

6. 计算：`num_stages = 4`、无间接寻址、Ampere。缓冲几个？prologue 几次 load？`async_wait` 的 `num`（A、B 两个 load）？

   <details markdown="1"><summary>答案</summary>
   latency = (4 − 1) / 1 = 3 → load 在 stage 0、dot 在 stage 3 → 3 个缓冲；prologue 3 次（迭代 0、1、2）；允许在飞 (3 − 1) 个迭代 × 2 组 = `num = 4`。
   </details>

7. 判断：`#mma` 累加器沿 axis = 0（按列）规约不需要任何 shuffle。

   <details markdown="1"><summary>答案</summary>
   错。以 `[64, 64]`、`warpsPerCTA = [2, 2]` 为例，行号有 6 位：行 1、2、4 由 lane 的高 3 位管，行 8、32 由寄存器位管，行 16 由一个 warp 位管。所以每列先在线程内把 4 个数加成 1 个（3 次加法），再做 3 次 `shfl`，最后过一次 shared memory、再 1 次 `shfl`。
   </details>

8. 计算：一个 kernel 有 `local_alloc` A（16 KB，循环内活跃）、B（16 KB，循环内）、一个 `convert_layout` scratch C（24 KB，循环后）、一个 `local_alloc` D（1 KB，循环后且与 C 重叠活跃）。`ttg.shared` 是多少？

   <details markdown="1"><summary>答案</summary>
   活跃区间 A–B、C–D 各相交，A / B 与 C / D 不相交。`calculateStarts` 从大到小给初始偏移：C 在 0，A 在 0，B 在 16 KB，D 在 24 KB。没有一对是活跃区间和地址都相交的，不用再挪 → 总量 max(24, 16 + 16, 24 + 1) = 32 KB。不是 57 KB。
   </details>

9. 判断：改了 `Coalesce.cpp` 并 `ninja` 重新构建后，旧的 `~/.triton/cache` 目录全部失效。

   <details markdown="1"><summary>答案</summary>
   对（前提是重建产物就是 Python import 到的那份 `libtriton.so`）：`triton_key()` 含该 `.so` 的 SHA-256，字节变了 key 就变，所有 kernel 落到新目录；旧目录仍在磁盘上但不再命中。
   </details>

10. 判断：TVM 的 `sch.vectorize` 在任何循环上都能调用成功。

    <details markdown="1"><summary>答案</summary>
    错。它要求该循环下的 block 是"局部完整 block"或"局部规约 block"且循环是空间轴等条件；[《TVM》](/tvm-schedule-language-and-auto-tuning.html)里，`decompose_reduction` 之后对 `Y_update` 内层调用被 `ScheduleError` 拒绝。
    </details>

### B. 跨篇综合（5 题）

1. matmul 的 K 循环里，用户把 A 的 `tl.load(a_ptrs, mask=mask)` 改成 `tl.load(a_ptrs, mask=mask, other=1.0)`，担心这条 load 从此不能流水。沿着 05 → 06 → 09 → 11 说明什么变了、什么没变。如果流水真的没了，更可能是改了什么？

   <details markdown="1"><summary>答案</summary>
   前端：`tt.load` 多一个 `other` 操作数，指针和 mask 不变。AxisInfo：三个数只看指针和 mask，结论不变，每线程仍连续 8 个 bf16。流水：load 照样拆成拷贝、提交、等待、读回，缓冲数、prologue 都不变；异步拷贝只会填 0，所以读回寄存器之后补一个 `select`，把 mask 为假的位置换成 1.0。下降：`cp.async` 的条数不变，每次迭代多几条寄存器里的选择。普通的、没有流水的 `tt.load` 则是先用 `mov` 放好 `other`，再发带谓词的 `ld`。

   真正会让 load 退出流水的是**对齐丢了**：例如 stride 从 16 的倍数变成没有标记的运行时值，每线程只剩 1 个连续的 bf16，不到 4 字节，`cp.async` 用不了。判断的办法是比较两版 TTGIR 里 `async_copy_global_to_local` 的个数，再看[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)里那几种丢信息的写法出现了没有。
   </details>

2. 一个 attention kernel 在 Ampere 上第二个 `tl.dot` 之前出现了一次经 shared memory 的 `convert_layout`（P 从 `#mma` 到 `#dot_op`）。用 07 与 08 说明它出现的条件，并给出两种消除办法。

   <details markdown="1"><summary>答案</summary>
   条件：第一个 `dot` 的 `#mma` 的 `warpsPerCTA` 在 N 上不为 1（如 `[2, 2]`），P 的 N（第二个 `dot` 的 K）被分到多个 warp，而 `#dot_op<{opIdx = 0}>` 要求每个 warp 持有自己 M 块的全部 K → `quotient(warp)` 失败。`warpsPerTileV2` 本应检测链式 dot 并（M ≥ N 时）给 `[numWarps, 1]`，若两个 `dot` 不在同一 Region（例如中间有 `scf.if`）或 shape rank 不同就检测不到。办法：(1) 让第一个 `dot` 的形状 / 位置满足链式检测，或用 `num_warps` 与 `BLOCK_N` 使 `getMmaV2WarpsPerCTA` 自然给出 `[4, 1]`（M 的 reps ≥ N 的）；(2) Gluon 显式指定两个 `dot` 的 `NVMMADistributedLayout(warps_per_cta=[4, 1])`。
   </details>

3. 同一个 kernel 编到 `sm_80` 与 `sm_90`，`metadata["shared"]` 从 32768 变 49152，而 `num_stages` 都是 3。用 10 与 11 解释这 16 KB 从哪来，并说 Hopper 上 epilogue 的 `convert_layout` scratch 为什么没有让它更大。

   <details markdown="1"><summary>答案</summary>
   Hopper 的 `wgmma` 异步、`warp_group_dot_wait {pendings = 1}` 允许一条 MMA 在飞，它读的缓冲不能被覆盖，`loadRequiresAdditionalBuffer` 让缓冲数从 2 变 3：3 × (8 + 8) KB = 48 KB。epilogue 的 `#mma → #blocked` 要的 scratch 最多是整块 C 的 32 KB，循环结束后才活跃，那时流水线的缓冲已经不用了，可以重用同一段地址，所以总量是 48 KB，不是相加。（用 TMA store 时它变成 `local_alloc` 到 `#nvmma_shared` 再 TMA 写回，同理复用。）
   </details>

4. 你要给 Triton 加一个新的 GPU 后端（假设一个新厂商，warp 大小 32，有自己的 MMA 指令与 fragment 布局）。按 07、08、11、12、13，列出必须新写与可以复用的部分。

   <details markdown="1"><summary>答案</summary>
   复用：前端与 TTIR（05）、`make_ttir` 全部 pass、AxisInfo、`ConvertTritonToTritonGPU`、Coalesce、`RemoveLayoutConversions`、`OptimizeThreadLocality`、`ReduceDataDuplication`、Linear Layout 与 `TritonGPUToLLVM` 的通用 pattern（`reduce`、`convert_layout`、`MemoryOp`、`AllocateSharedMemory`、`Membar`）、`compile()` / 缓存 / launcher 骨架。新写：`third_party/<vendor>/backend/compiler.py`（阶段表、选项、`make_ttgir` 顺序）与 `driver.py` / `driver.c`（加载、launcher）；一个 MMA layout 的属性定义与 `toLinearLayout`；`AccelerateMatmul` 的厂商版（选指令形状、`warpsPerCTA` 规则）；流水器（有没有异步拷贝、数据先停在哪，决定缓冲数）；`TargetInfo` 实现（shuffle、barrier、`programId`、shared memory 访问）；`LoadStoreOpToLLVM` 与 `DotOpToLLVM`（指令级 lowering）；LLVM 的目标后端（若不在上游 LLVM 里，这是最大的一块）；`GetEnv.h` 名单里的新环境变量。[《AMD 后端》](/triton-compiler-amd-backend-one-matmul-on-gfx942.html)是这份清单的现成范例。
   </details>

5. 用 15 的设计空间轴与 10 的 Gluon 讨论：Triton 团队为什么不选择"把 layout 暴露成 `tl` 的可选参数"（例如 `tl.load(..., layout=...)`）而是另起一个 Gluon 子语言？

   <details markdown="1"><summary>答案</summary>
   可选参数意味着**同一个 IR 里混合**用户指定与编译器推断的 layout：`RemoveLayoutConversions` 的锚点规则、冲突消解、重物化代价模型都要区分"用户钉死的"与"可改的"，每个自动 pass 都要学会绕开用户的决定，且用户只钉一处时其余处的自动决定可能与之冲突（插出更多 `convert_layout`）——系统处在轴的中间、两端的保证都没有。Gluon 把边界画清：TTGIR 以上全由用户决定、自动 pass 一个不跑，复用的是类型系统、verifier 与 lowering；代价是两套 API、用户代码不可移植。这与 TVM 用 DLight（规则）和手写调度并存而不是让 MetaSchedule 接受"部分固定的 trace"是同一种取舍——只是 MetaSchedule 的 trace 天然支持固定部分决策点，TVM 在这一点上更灵活。
   </details>

### C. 面试题（7 题）

1. 讲一遍 Triton 编译器从 Python 到 cubin 的流水线，每一站说一个它做的决定与依据的分析。

   <details markdown="1"><summary>答案</summary>
   要点：前端（特化 key、AST → TTIR、`make_ttir` 的 pattern）；AxisInfo（三元组、gcd）；`ConvertTritonToTritonGPU`（默认 `#blocked`、Dialect Conversion）；Coalesce（AxisInfo → `order` / `sizePerThread`）；`RemoveLayoutConversions`（锚点、传播、重物化）；`AccelerateMatmul`（MMA 版本、`warpsPerCTA`、`kWidth`）；流水（latency → stage → 缓冲 → 展开）；`AllocateSharedMemory` / `Membar`；`TritonGPUToLLVM`（LL 展开、内联 PTX）；LLVM `-O3` → NVPTX → `ptxas`；缓存与 launcher。追问：哪一站不需要 GPU（全部，除了跑 cubin）。
   </details>

2. 为什么 Triton 把 layout 放在类型里？这个决定的好处与代价。

   <details markdown="1"><summary>答案</summary>
   好处：每个 op 都看得见、verifier 检查一致性、改 layout 只有 `convert_layout` 一种方式、pass 之间不需要旁路的表、lit 测试可以直接断言。代价：类型不可变 → 改 layout 要重建 op 与 RAUW；大量 `convert_layout` 需要专门的全局 pass 清理；类型系统被硬件细节污染（`#nvidia_mma` 这种属性）——Linear Layout 是对后一点的补救（统一表示）。追问：TVM 怎么表示同一信息（`scope` 为 `wmma.matrix_a` 的缓冲，布局对 IR 不透明）。
   </details>

3. 解释 Linear Layout 为什么能统一所有 layout，以及 `convert_layout` 走哪条路是怎么判定的。

   <details markdown="1"><summary>答案</summary>
   硬件位置的每一位独立地贡献下标的某些位、2 的幂对齐的偏移相加是 XOR → 线性；基向量表完全确定映射；swizzle、转置、广播、复制都是线性映射的实例；`#blocked → LL` 是三个 `identityStandardND` 的乘积加 shape 修正。判定：`dst.invertAndCompose(src)` 得源位置 → 目标位置的映射，从 block / warp / lane 起 `quotient` 恒等的维；剩 `register` → 寄存器重排，剩 `{register, lane}` → shuffle，否则 shared memory。追问：为什么 LL 不能表示 padding（非 2 的幂）。
   </details>

4. `num_stages` 在 Ampere 与 Hopper 上分别变成什么？为什么 Hopper 多一个缓冲？

   <details markdown="1"><summary>答案</summary>
   Ampere：load 提前 2 个迭代，stage 差是 2，所以 2 个缓冲；一条 load 拆成拷贝、提交、等待、读回（[《软件流水》](/triton-compiler-software-pipelining.html)）。Hopper：`wgmma` 直接读 shared memory、发出就返回，`pendings = 1` 放过刚发出的那条，它读的缓冲要多占一轮，所以 3 个；用 TMA 加 mbarrier，iter_args 从 15 个降到 4 个（[《异步硬件路径》](/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html)）。追问：`async_wait {num}` 的语义。
   </details>

5. Membar 分析是什么、为什么必要、它保守在哪。

   <details markdown="1"><summary>答案</summary>
   沿程序顺序维护自上一个 barrier 以来的 shared memory 读写区间，新访问 RAW / WAR / WAW 相交就在前面插 barrier，`MemWaitOpTrait` 后（访存之前没有别的同步点时）插；虚拟块上做不动点处理循环与分支。必要：TTGIR 不写 barrier，`cp.async.wait_group` 只保证本线程；复用地址的正确性靠它。保守：不做 warp 级所有权分析（不同 warp 各读写自己那片也插）、区间粒度是整个缓冲（有子切片信息时例外）。追问：`canSkipBarSync` 与 warp specialization 用 mbarrier 的原因。
   </details>

6. Triton 的编译缓存 key 由什么组成？团队分发缓存时会遇到什么问题？

   <details markdown="1"><summary>答案</summary>
   五个成分：编译器自己、kernel 源码与特化、`ptxas` 版本与架构、编译选项、名单上的环境变量（[《编译流程、缓存与运行时》](/triton-compiler-compile-pipeline-cache-and-runtime.html)）。分发时任何一项不同就命不中：架构、`ptxas` 版本、`libtriton.so` 的字节、名单上的环境变量；组文件里还记着产物的绝对路径，目录搬家也不行。追问：改 pass 不生效的第一件事查什么。
   </details>

7. 比较 Triton、TVM、CUTLASS 三种"写高性能 GEMM"的方式：谁决定什么、搜索空间、风险、可移植性。

   <details markdown="1"><summary>答案</summary>
   [《TVM》](/tvm-schedule-language-and-auto-tuning.html)的设计空间对照：Triton 用户定 tile、编译器定其余、autotune 几十个、风险在启发式、NVIDIA / AMD；TVM 调度作者（或 DLight / MetaSchedule）定一切、原语带前置检查、空间 10⁵–10⁶、风险在作者 / 规则 / 搜索、多后端源码生成；CUTLASS 用户定一切、模板、profiler 枚举、风险在用户与编译时间、仅 NVIDIA。追问：Gluon 在哪个位置、为什么出现。
   </details>

### D. 掌握判据

| 层次 | 判据 |
|---|---|
| 读过 | 能说出 IR、SSA、pass、lowering 各是什么，MLIR 的 Operation / Region / Dialect，Triton 流水线有哪几站，AxisInfo 的三个数，四种 layout，`Membar` 做什么，缓存 key 的五个成分，TVM 的算法与调度分离 |
| 掌握 | 对一个给定的 kernel：手算 AxisInfo 与默认 layout，预测 Coalesce 给每线程几个；写出 `#blocked` 与 `#mma` 的基向量表，判定一次转换走哪条路；算出 `num_stages` 对应的缓冲数与 `async_wait`；说出 PTX 里每个 `bar.sync` 的来源；算出缓存目录数；用 `triton-opt` 复现任一篇的 IR；把一个错误二分到 pass，写成 lit 测试；用 TVM 原语写出同一个矩阵乘的调度 |
| 能教人 | 能解释：layout 为什么放在类型里；为什么用 Dialect Conversion 而不是 greedy；NVPTX 为什么不分配寄存器；epilogue 的转换为什么消不掉，attention 的 P 为什么不用搬；Hopper 为什么多一个缓冲，AMD 为什么只要一个；TVM 为什么能搜 10⁵–10⁶ 条而 Triton 只列几十个；Gluon 为什么另起一门而不是加参数 |

Table: 掌握程度的判据

通关标准：A 组 8 题以上正确（计算题精确），B 组 4 题以上能写出完整推理链并指出依据的 pass 与分析，C 组每题能说出至少三个要点并回答一个追问。

## 六、下一步

本系列是[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)上唯一的**选修**系列，属于「GPU 计算软件栈」这一块，在 kernel 之下：[《GPU Kernel 工程》](/gpu-kernel-engineering.html)的《Triton——块级编程与编译器的边界》画的六层图是它的入口，[《PyTorch 深度实践》](/deep-dive-into-pytorch.html)的《编译执行与图优化》（Dynamo → AOTAutograd → Inductor）是它的另一个入口——Inductor 生成的 Triton kernel 从这里进入编译器。

读完它之后，面对一个 Triton kernel 的性能或正确性问题，追问可以一直到底：

| 追问 | 答案来自 |
|---|---|
| 这条 load 为什么不是 128 bit？ | 06（哪个数掉到了 1）→ 07（Coalesce）→ 11（宽度的四个上限） |
| 这个 `convert_layout` 从哪来、能不能消？ | 07（初始 layout 与 Coalesce）→ 08（锚点与重物化） |
| 为什么 shared memory 用了这么多？ | 09、10（缓冲数）→ 11（哪些能共用地址） |
| 这个 `bar.sync` 是谁插的？ | 11（`Membar`，或某个 op 的 lowering） |
| 为什么 Hopper 上没有 `ldmatrix`？ | 08（操作数放进 shared memory）→ 10（`wgmma` 自己读） |
| 结果错了，是哪个 pass 改错的？ | 14（解释器 → 二分 → diff） |
| 为什么改了编译器没生效？ | 12（`triton_key`）→ 14（构建） |
| 换一家硬件要重写什么？ | 13（只问 layout 的共用，其余重写） |
| 为什么 TVM 能自动搜而 Triton 要手列 config？ | 15（合法性检查放在原语里） |

Table: 读完系列后可以追问到底的问题

下一步：

- 想给 Triton 提 PR：[《编译器开发者的工作台》](/ml-compiler-developer-workbench.html)的工作台 + [《AI-Infra 开源贡献指南》](/contributing-to-ai-infra-open-source.html)的流程；从 `test/` 里一个 lit 用例开始读、从一个 `emitRemark` 的改进开始写。
- 想给新硬件接后端：B 组第 4 题的清单，[《AMD 后端》](/triton-compiler-amd-backend-one-matmul-on-gfx942.html)是范例；先让 lit 全绿再谈性能。
- 想在 MLIR 生态里横向迁移：IREE、torch-mlir、StableHLO 用的是同一套基础设施（[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)与[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)），差别只在方言与 pass。
- 想做 GPU 上的极致性能而不想等编译器：Gluon（[《异步硬件路径》](/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html)）或 CUTLASS，两者在设计空间轴上是邻居。
- 本系列在整张地图上的位置（选修，属于「GPU 计算软件栈」，排在[《GPU Kernel 工程》](/gpu-kernel-engineering.html)与[《PyTorch 深度实践》](/deep-dive-into-pytorch.html)之后）见[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)；三张地图如何拼在一起见[《AI 全栈学习地图》](/ai-fullstack-learning-roadmap.html)。

### 延伸阅读

本系列用到的论文、文档与教材：

- LLVM：*LLVM Language Reference*；Chris Lattner & Vikram Adve, *LLVM: A Compilation Framework for Lifelong Program Analysis & Transformation*（CGO 2004）；NVPTX 后端文档 *User Guide for NVPTX Back-end*。
- MLIR：Lattner et al., *MLIR: Scaling Compiler Infrastructure for Domain Specific Computation*（CGO 2021）；MLIR 官方文档的 *Language Reference*、*Dialect Conversion*、*Pattern Rewriting*、*Testing Guide*；*Toy* 教程。
- Triton：Tillet, Kung & Cox, *Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations*（MAPL 2019）；Triton 仓库 `docs/`、`include/triton/Tools/LinearLayout.h` 的头部文档、`python/tutorials/gluon/`；Adam Goucher 关于 Linear Layout 的原始讨论；NVIDIA *PTX ISA* 手册的 `mma` / `wgmma` / `cp.async.bulk` / `mbarrier` / `tcgen05` 章。
- TVM：Chen et al., *TVM: An Automated End-to-End Optimizing Compiler for Deep Learning*（OSDI 2018）；Feng et al., *TensorIR: An Abstraction for Automatic Tensorized Program Optimization*（ASPLOS 2023）；Shao et al., *Tensor Program Optimization with Probabilistic Programs*（MetaSchedule，NeurIPS 2022）；Ragan-Kelley et al., *Halide*（PLDI 2013）；TVM 仓库 `docs/deep_dive/tensor_ir/`。
- 对照：XLA 的 *Operation Semantics* 与 *GPU backend* 文档；IREE 的 *Transform Dialect* 文档；PyTorch Inductor 的 `torch/_inductor/` 源码；CUTLASS 3 的 *CuTe* 文档。
- 教材：Cooper & Torczon, *Engineering a Compiler*（SSA、数据流、寄存器分配的标准参考）；Muchnick, *Advanced Compiler Design and Implementation*。

回到总纲：[《ML 编译器内部：从 SSA、MLIR 到 Triton 编译器》](/ml-compiler-internals.html)。


[^q0]: 面对一段 Triton kernel 和它的 TTGIR / PTX，能逐项说出来历。**前端**：每个形参为什么有或没有 `tt.divisibility`，每个 `constexpr` 去了哪。**访存**：每条 load 的三个数，由此得到的宽度和谓词。**layout**：每个张量的 layout 是默认的、Coalesce 给的还是 `dot` 决定的；任一 `convert_layout` 走哪条路、为什么留下。**流水**：几个缓冲、prologue 几次 load、`async_wait` 等谁；换到 Hopper 上哪些变了；warp 怎样分工。**下降**：每个 `bar.sync` 由谁插，`ttg.shared` 怎么算出来，`reduce` 的三级各做多少。**产物**：这次调用落在哪个缓存目录，改了什么会重编；同一个 kernel 编到 AMD 上长什么样。**出错时**：怎样二分到 pass，固定成 lit 测试。**对照**：同一个矩阵乘用 TVM 的调度怎么写，两条路的风险各在哪。这一切建在通用机制上：SSA 与数据流、LLVM 的后端分工、MLIR 的 Operation、接口与 Conversion。详见[第一章](#一总览系列回答的问题与主线)与[第二章](#二逐篇回顾)。

[^q1]: **数字**：`convert_layout` 16 → 23 → 3 → 7 → 3 → 1；`pid * 1024 + arange(1024)` 是 `[1024] [1024] [1]`；A 的 load layout `[1, 8], [8, 4], [4, 1]`；`[128, 128]`、4 个 warp 得 `warpsPerCTA = [2, 2]`；`num_stages = 3` 是 2 个缓冲、prologue 2 次 load、`async_wait {num = 2}`、15 个 iter_args，Hopper 是 3 个缓冲、`ttg.shared` 从 32768 到 49152，用 TMA 之后 iter_args 4 个；warp 分工 2 / 1 / 4；matmul 64 条 `mma.sync`、24 条 `ldmatrix`、24 条 `cp.async`、9 个 barrier；缓存 key 五个成分、元数据 34 个字段；gfx942 上 48 条 MFMA、1 个缓冲；matmul 70 个 pass，二分最多 7 轮；TVM 的 CPU 例子 1089 → 52 μs，搜索空间 10⁵–10⁶ 对 10–50。**结论**：每个优化做在信息还在的最高一层；layout 在类型里，类型不可变；NVPTX 不分配寄存器；访存宽度靠证明，证明不了就逐个读；转换的代价看 warp 位能不能剥掉；epilogue 的转换消不掉，attention 的 P 在 `[4, 1]` 下不用搬；缓冲数等于 stage 差；barrier 由读写区间相交推出；不同时活跃的缓冲共用地址；改了 `.cpp` 要重建才进 key；二分要用好版本；TVM 的原语带检查，所以能搜大空间。详见[第一章](#一总览系列回答的问题与主线)与[第三章](#三贯穿全系列的几条线)。

[^q2]: 看第五章 D 节。**读过**：能说出各站的名词。**掌握**：对一个给定的 kernel，能手算 AxisInfo 与默认 layout、判定转换走哪条路、算缓冲数与 `async_wait`、说出每个 barrier 的来源、算缓存目录数、用 `triton-opt` 复现 IR、把错误二分到 pass。**能教人**：能解释这些设计为什么是这样。通关标准：A 组 8 题以上正确，计算题要精确；B 组 4 题以上能写出完整推理链并指出依据的 pass 与分析；C 组每题说出至少三个要点并回答一个追问。详见[第五章](#五通关自测)。
