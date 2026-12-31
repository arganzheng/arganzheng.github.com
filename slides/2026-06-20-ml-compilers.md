---
layout: slides
title: "ML 编译器内部：从 SSA、MLIR 到 Triton 编译器"
subtitle: "系列精华 · 每篇正文一页，每个可观察的编译结果都能追到一个 pass"
permalink: /slides/ml-compilers.html
series: ml-compilers
date: 2026-06-20 23:30:00 +0800
author: arganzheng
description: "《ML 编译器内部》系列的分享用幻灯片：IR / SSA / pass 的骨架、LLVM 与 NVPTX、MLIR 的结构与改写、Triton 编译器（前端、AxisInfo、layout 与 Linear Layout、layout 优化与 Tensor Core、软件流水、异步硬件路径、下降到 LLVM、缓存与运行时、AMD 后端）、编译器开发者的工作台、TVM 的另一条路。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> **一个编译器 = IR + pass + lowering**。Triton 把 **layout 放进类型**，把**决定放进 pass**，把**正确性放进 verifier 与分析**。产物里的一条 `ld.global.v4`、一个 `bar.sync`、一个 `convert_layout`、两个 shared memory 缓冲，都能追到某一个 pass 和它依据的分析。

| 段 | 篇 |
|---|---|
| 通用机制 | 01 骨架 · 02 LLVM · 03 一份 IR 由什么组成 · 04 怎样改一份 IR |
| Triton 编译器 | 05 前端 · 06 AxisInfo · 07 layout · 08 layout 优化 · 09 软件流水 · 10 异步硬件 · 11 下降 · 12 缓存与运行时 · 13 AMD |
| 查错与另一条路 | 14 工作台 · 15 TVM |

<aside class="notes" markdown="1">
总纲：/ml-compiler-internals.html。
</aside>

---

## 从 Python 到机器码：Triton 的流水线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 160}}}%%
%% 图：Triton 的流水线
flowchart TB
    subgraph FE["前端（05、06）"]
        direction LR
        PY["Python 语法树"] --> TTIR["TTIR<br/>块级张量"] --> AX["AxisInfo<br/>连续、对齐"]
    end
    subgraph MID["TritonGPU（07–10）"]
        direction LR
        TTGIR["TTGIR<br/>类型带 layout"] --> OPT["清理转换<br/>换 Tensor Core"] --> PIPE["流水化<br/>异步硬件"]
    end
    subgraph BE["后端（11–13）"]
        direction LR
        LL["LLVM IR"] --> PTX["PTX<br/>或 AMDGCN"] --> BIN["cubin<br/>或 hsaco"]
    end
    FE --> MID --> BE
```

---

## 01 · 编译器的骨架：IR、SSA 与 pass

**每次下降都丢信息，优化要做在信息还在的那一层**

![a * b + c 在标量层和张量层的 IR](/img/in-post/compiler-skeleton-ir-ssa-and-passes-two-irs.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /compiler-skeleton-ir-ssa-and-passes.html。
同一行 `a * b + c`：LLVM 里是两条标量指令，能做的是合成 fma、向量化；Triton 里是两个块级 op，能做的是选 layout、融合、换 Tensor Core。标量 IR 上「这是一个 [128, 64] 的张量」已经丢了，这就是 ML 编译器另起一层 IR 的原因。
</aside>

<!-- v -->

### s 从一个内存槽变成每轮一个值

![s 从一个内存槽变成每轮一个值](/img/in-post/compiler-skeleton-ir-ssa-and-passes-slot-vs-ssa.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /compiler-skeleton-ir-ssa-and-passes.html。
sum({3, 1, 4})。-O0 时 s 是一个写了 4 次的内存槽；mem2reg 之后是 φ %s.0，依次取 0、6、8、16。每个值在文本上只有一个定义，「值从哪来」成了一个指针。
</aside>

<!-- v -->

### mem2reg 怎样给 sum 放 φ、重命名

| | `s` | `i` |
|---|---|---|
| 在哪几块里写过 | `entry`、`for.body` | `entry`、`for.inc` |
| φ 放在哪 | `for.cond` | `for.cond` |
| 从 `entry` 来的值 | `0` | `0` |
| 从 `for.inc` 来的值 | `%add` | `%inc` |
| `for.end` 用哪个 | `%s.0` | 不用 |

<aside class="notes" markdown="1">
原文 /compiler-skeleton-ir-ssa-and-passes.html。
a.addr、n.addr 只 store 一次，load 直接换成 %a、%n，不放 φ。s 的定义块 entry、for.body，i 的定义块 entry、for.inc；DF(for.body) = DF(for.inc) = {for.cond}，两个变量在 for.cond 入口活跃，各放一个 φ。重命名从 entry 沿 CFG 深度优先：entry 把当前值设成 0；进 for.cond 填 [ 0, %entry ]；for.body 把 s 改成 %add，for.inc 把 i 改成 %inc；回边补 [ %add, %for.inc ]、[ %inc, %for.inc ]；for.end 出栈时撤销回 %s.0，ret %s.0。
</aside>

<!-- v -->

### 常量传播：逐轮迭代到不动点

![sum 的常量传播逐轮结果](/img/in-post/compiler-skeleton-ir-ssa-and-passes-constprop-rounds.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /compiler-skeleton-ir-ssa-and-passes.html。
数据流分析 = 格 + 传递函数 + 汇合 + 迭代到不动点。第一轮以为 s 是常量 0，回边带来 6，汇合之后变成「不是常量」，再扫一轮不变就停。结论一定安全，但可能偏保守。活跃变量是反方向的同一套框架，见原文。
</aside>

<!-- v -->

### 先内联再外提，乘法从 6 次降到 4 次

![内联与 LICM 的先后决定乘法次数](/img/in-post/compiler-skeleton-ir-ssa-and-passes-inline-licm-order.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文 /compiler-skeleton-ir-ssa-and-passes.html。
pass 的次序有后果：先 LICM 再内联，外提时看不见函数体里的乘法，仍是 6 次。make_ttir、make_ttgir、make_llir 就是 Triton 的三个 pass 列表。
</aside>

---

## 02 · LLVM：所有 ML 编译器共同的后端

**NVPTX 不分配寄存器，`ptxas` 是第二个编译器**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：两级后端
flowchart TB
    cu["CUDA C++ / Triton"] --> nvvm["LLVM IR"] --> nvopt["LLVM 中端 + NVPTX 后端"] --> ptx["PTX<br/>虚拟 ISA，寄存器只有名字"] --> ptxas["ptxas<br/>寄存器分配、spill"] --> sass["SASS"]
    classDef ir fill:#dde9f7,stroke:#2e6da4
    class nvvm,ptx ir
```

<aside class="notes" markdown="1">
原文 /llvm-the-shared-backend-and-nvptx.html。
-O2 在 LLVM 23.1.1 上是 119 项的 pass 树，对 sum 跑了 124 次 pass，33 次真正改动 IR。寄存器数和 spill 在 make_cubin 那一步由 ptxas 定；Triton 只能靠 num_warps、num_stages、tile、maxnreg 间接影响。AMDGPU 后端由 LLVM 一直做到机器码，直接打印 NumVgprs、Occupancy。
</aside>

<!-- v -->

### 8 个值装进 6 个寄存器

![8 个值装进 6 个寄存器](/img/in-post/llvm-the-shared-backend-and-nvptx-spill-8-into-6.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文 /llvm-the-shared-backend-and-nvptx.html。
装不下就把值写到内存、用时再读回，这就是 spill。指令调度决定同时活着几个值，寄存器分配决定谁被换出去。
</aside>

<!-- v -->

### 每线程用多少寄存器，决定一个 SM 驻留几个 block

![一个 SM 的寄存器能放几个 block](/img/in-post/llvm-the-shared-backend-and-nvptx-sm-register-file.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /llvm-the-shared-backend-and-nvptx.html。
A100，4 个 warp 的 block：每线程 128 个寄存器时驻留 4 个，255 个时只剩 2 个。maxnreg 就是用来保这个数的，代价是可能增加 spill。
</aside>

<!-- v -->

### 普通 load 一次读多宽，看 align

![同一个 4 元素 load，align 16 与 align 4](/img/in-post/llvm-the-shared-backend-and-nvptx-align-16-vs-4.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /llvm-the-shared-backend-and-nvptx.html。
这是 LLVM 对普通 load 的规则。Triton 的 tt.load 不走这条路，自己算好宽度，写死在内联 PTX 里。地址空间 1 / 3 / 5 是 global / shared / local。
</aside>

---

## 03 · MLIR（上）：一份 IR 由什么组成

**基础设施归 MLIR，内容归方言**

![同一个 acc，φ 与 Block 参数的写法](/img/in-post/mlir-ir-structure-dialects-and-ods-phi-vs-block-args.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /mlir-ir-structure-dialects-and-ods.html。
Operation 是唯一的单位；值只有两种来源：op 的结果，或 Block 的参数。φ 把来源写在汇合处的一条特殊指令里，Block 参数把它写在每条跳转的实参上，和函数参数、循环携带的值是同一个机制。
</aside>

<!-- v -->

### 一段声明生成什么

![五行声明各自生成什么](/img/in-post/mlir-ir-structure-dialects-and-ods-ods-declaration-to-code.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /mlir-ir-structure-dialects-and-ods.html。
ODS 从一段声明生成 op 的 C++ 类：访问器、builder、约束检查、解析与打印。verifier、folder、canonicalizer 只生成声明，实现要手写。
</aside>

<!-- v -->

### LICM 靠三个接口，不认识任何具体的 op

| LICM 要问 | 谁来回答 |
|---|---|
| 循环在哪、操作数是不是都定义在循环外 | `LoopLikeOpInterface` |
| 有没有内存效应 | `MemoryEffectsOpInterface` |
| 提前执行是否安全 | `ConditionallySpeculatable` |

`TritonLICM` 放宽了内存那一问：循环里只有读、没有写时，地址不变的 `tt.load` 也外提。

<aside class="notes" markdown="1">
原文 /mlir-ir-structure-dialects-and-ods.html。
layout 是张量类型的 encoding；类型不可变，换 layout 就要产生一个新值。接口让分析与 op 解耦，这是贯穿全系列的一条线：Membar 不认识 cp.async，AMD 后端复用只问 layout 的 pass，都是同一个道理。
</aside>

---

## 04 · MLIR（下）：怎样改一份 IR

**只改一处用手写或 pattern，类型一起换用 Dialect Conversion**

| 写法 | 适合 | Triton 里的例子 |
|---|---|---|
| 手写遍历 | 要看整条使用链 | `Coalesce`、`RemoveLayoutConversions` |
| Pattern Rewrite | 只看一个 op 的邻居 | `Combine`、canonicalize（默认不做 CSE） |
| Dialect Conversion | 整个函数的类型一起换 | `ConvertTritonToTritonGPU`、下降到 LLVM |

<aside class="notes" markdown="1">
原文 /mlir-passes-pattern-rewriting-and-dialect-conversion.html。
换类型手工也能做，前后插转换就行。整个函数都要换时，插桥、新旧值对应、scf.for 的 Block 参数、有没有漏掉，这四件事 greedy driver 都不管，Dialect Conversion 都管。TypeConverter 规定类型怎样变，也规定类型对不上时插 ttg.convert_layout。unrealized_conversion_cast 说明转换只做了一半。
</aside>

<!-- v -->

### 只换一处类型，不合法会往相邻的 op 传

![只换一处类型，不合法就往相邻的 op 传](/img/in-post/mlir-passes-pattern-rewriting-and-dialect-conversion-one-type-at-a-time.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /mlir-passes-pattern-rewriting-and-dialect-conversion.html。
这就是加 layout 不能一个 op 一个 op 直接换的原因：换了 load 的结果，指针对不上；指针也换，dot 的两个操作数又不一致。
</aside>

<!-- v -->

### canonicalize 逐个处理 5 行：判死、fold、pattern

| 原来的 op | 结果 | 为什么 |
|---|---|---|
| `3 + 4` | 折成 `7` | 两个操作数都是常量 |
| 常量 `3`、`4` | 删掉 | 没有使用者，也没有副作用 |
| `x * 8` 写了两遍 | 都留着 | 去重是 CSE 的事 |
| `(b + 7) - b2` | 折不掉 | `b` 与 `b2` 是两个值 |
| 先 CSE 再 canonicalize | 只剩 `7` | 两个值已经合成一个 |

<aside class="notes" markdown="1">
原文 /mlir-passes-pattern-rewriting-and-dialect-conversion.html。
top-down：前序入表再反转，按程序顺序出表；每个 op 先判死、再 fold（常量不试）、再 pattern。3 + 4 折成 7，新常量入表，%c3、%c4 变死 op 被删；%d = subi(%c, %b2) 的 fold 要 %b2 与 %b 是同一个值，两个 muli 还是两个值，不命中；第 2 轮无改动，收敛。先 CSE 再 canonicalize 才能把 %d 折成 7。
</aside>

<!-- v -->

### 给 K 循环加 layout：`scf.for` 有四处要一起换

![scf.for 的类型要在四处一起换](/img/in-post/mlir-passes-pattern-rewriting-and-dialect-conversion-scf-for-four-places.svg){: style="max-height: 450px"}

<aside class="notes" markdown="1">
原文 /mlir-passes-pattern-rewriting-and-dialect-conversion.html。
可以在原文里逐步播放。合法的 op 跳过，不合法的重建；scf.for 由 SCFForPattern 连同 Block 参数一起换；tt.dot 的三个操作数各插一个 convert_layout。默认模式下新 op 立即插入，旧 op 最后才删。
</aside>

---

## 05 · Triton 前端：Python AST → TTIR

**`@triton.jit` 存源码，不执行；调用时才特化、翻译**

![15 个实参落进哪个字典](/img/in-post/triton-compiler-frontend-python-ast-to-ttir-three-dicts.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-frontend-python-ast-to-ttir.html。
调用时按实参特化：张量看 dtype 和地址是否 16 字节对齐，整数看是不是 1、是不是 16 的倍数，constexpr 看值。constexpr 不成为形参，15 个实参剩 9 个形参。编译器看不到其他实参的值，只知道「是 i32、是 16 的倍数」。
</aside>

<!-- v -->

### 一行 Python 变成九个 op

![a_ptrs 一行的九个 op 各算出什么](/img/in-post/triton-compiler-frontend-python-ast-to-ttir-a-ptrs-nine-ops.svg){: style="max-height: 490px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-frontend-python-ast-to-ttir.html。
a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)。指针加整数是 tt.addptr，不是 arith.addi：它保留了元素类型和「这是地址」，AxisInfo 对它有专门的规则。make_ttir 有八个 pass，把整份 IR 从 198 个 op 整理到 60 个。
</aside>

<!-- v -->

### `for` 到 `scf.for`：空跑一遍找携带变量，再真的翻译

| 步骤 | 做什么 | matmul 里 |
|---|---|---|
| 空跑一遍 | 循环体翻译进临时 block | 记下每个变量指向谁 |
| 比较 | 循环前后指向不同值的，就是携带变量 | `a_ptrs`、`b_ptrs`、`acc` |
| 建循环 | 删掉临时 block，携带变量进 `iter_args` | 3 个 |
| 真的翻译 | 循环体再走一遍，生成正式的 op | load、dot、addptr |
| 收尾 | `scf.yield` 交出新值 | `acc` 指向第 3 个结果 |

<aside class="notes" markdown="1">
原文 /triton-compiler-frontend-python-ast-to-ttir.html。
14 步：k 先指向 ub.poison 占位；拷 liveins；临时 block 里空跑循环体，a、b、acc、a_ptrs、b_ptrs 指向临时值；block.erase() 后按 liveins 顺序比较，携带变量依次是 a_ptrs、b_ptrs、acc；lscope 复原；scf.for iter_args(%a_ptrs_34 = %a_ptrs_12, %b_ptrs_35 = %b_ptrs_20, %acc_36 = %acc)；第二次遍历生成 tt.load、tt.dot、tt.addptr；scf.yield %a_ptrs_38, %b_ptrs_41, %acc_37；循环后 acc 指向 %acc_21#2。Triton v3.8.0 code_generator.py visit_For / _find_carries。
</aside>

---

## 06 · AxisInfo：一条 load 凭什么可以取 128 bit

**要证明连续、对齐、谓词相同；证明不了就逐个读**

![三个属性各看什么](/img/in-post/triton-compiler-ttir-analysis-axisinfo-three-attributes.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-ttir-analysis-axisinfo.html。
三个条件变成三个数：contiguity 连续几个，divisibility 每段开头对齐到多少，constancy 连续几个相同。都是能保证的下界。连续来自 make_range，对齐来自形参的标记、常量和 tl.multiple_of 一族的提示。证明不了会慢，但不会错。
</aside>

<!-- v -->

### 沿 `offs` 逐个 op 推

![沿 offs 逐个 op 推](/img/in-post/triton-compiler-ttir-analysis-axisinfo-chain.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-ttir-analysis-axisinfo.html。
pid * 1024：divisibility 1024；splat 之后 1024 个都相等；arange 连续 1024 个；对齐的起点加连续的一段，仍然连续、仍然对齐：[1024] [1024] [1]。
</aside>

<!-- v -->

### 三个变体：分叉在 divisibility

![三个变体沿 use-def 逐 op 推演 AxisInfo](/img/in-post/triton-compiler-ttir-analysis-axisinfo-three-variants-steps.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-ttir-analysis-axisinfo.html。
pid [1][1][1]；乘数 1024 / %n / %n；pid * X 的 divisibility 1024 / 1 / 1（第三栏 muli 上的提示覆盖成 16）；splat constancy 1024；arange [1024][2^30][1]；addi contiguity 都是 1024，divisibility 1024 / 1 / 16；addptr（f32，指针 16 字节）16 / 4 / 16；alignment 4 / 1 / 4。tl.multiple_of(n, 16) 写在 kernel 参数上挂不上（set_attr 跳过 tt.func 的参数），要写在 pid * n 上。Triton v3.8.0 lib/Analysis/AxisInfo.cpp。
</aside>

---

## 07 · layout 系统与 Linear Layout

**layout 写在类型里：每个线程拿哪几个元素**

![A 的第 11 行，两种分法](/img/in-post/triton-compiler-layouts-and-linear-layout-row-two-ways.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-layouts-and-linear-layout.html。
跟着 A[11, 13]。默认 layout 每线程 1 个元素，它归 T109；Coalesce 按 AxisInfo 换成每线程连续 8 个，它归 T45 的第 5 个元素，一条 128 bit 的 load 就能取完。A 的 load layout 是 [1, 8], [8, 4], [4, 1]（sizePerThread、threadsPerWarp、warpsPerCTA）。
</aside>

<!-- v -->

### 下标 = 值为 1 的各位的基向量异或

![线程号和元素号怎样算出下标](/img/in-post/triton-compiler-lowering-tritongpu-to-llvm-basis-xor.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-layouts-and-linear-layout.html。
Linear Layout：把线程号和元素号写成二进制，每一位对应一个基向量，值为 1 的逐个异或。T45 的第 5 个元素算出来正好是 A[11, 13]。所有 layout，包括 swizzle，都是这样一张表。
</aside>

<!-- v -->

### 两张基向量表：warp 位管的行列不同

![两张基向量表按下标的位对齐](/img/in-post/triton-compiler-layouts-and-linear-layout-bit-map.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-layouts-and-linear-layout.html。
[64, 64] 的默认 #blocked 与 #mma。#blocked 的 warp 位管列 32 和行 1，#mma 的 warp 位管列 8 和行 16。4096 个元素里 3072 个要换 warp，shfl 只能在 warp 内搬，所以要过 shared memory。
</aside>

<!-- v -->

### 转换代价：跨不跨 warp

![[2, 4] 张量的两种转换：跨 warp 走 shared memory，只跨 lane 走 shuffle](/img/in-post/triton-compiler-layouts-and-linear-layout-cvt-steps.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-layouts-and-linear-layout.html。
2 warp × 2 lane × 2 寄存器。A → B：[0,2]（T0:1 → T2:0）、[0,3]、[1,0]、[1,1] 跨 warp；B⁻¹A 第三行 (1, 0, 0)，目标 warp 位 = 源 register 位，quotient(warp) 失败，走 shared memory。A → C：C 是单位矩阵，C⁻¹A = A，quotient(warp) 成功，剩 register 与 lane 互换，lane 剥不掉，走 warp 内 shuffle。
</aside>

<!-- v -->

### swizzle：把同一时刻的访问摊到不同的 bank

![A 的 XOR swizzle 与 bank 占用](/img/in-post/triton-compiler-layouts-and-linear-layout-swizzle-banks.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-layouts-and-linear-layout.html。
swizzle 的三个参数按 ldmatrix 的读法算出来。它也是线性映射，不需要另外处理。
</aside>

---

## 08 · layout 优化与 Tensor Core 路径

**局部改写、全局清理：23 → 3 → 7 → 3 → 1**

![五个时刻的 convert_layout，按位置排列](/img/in-post/triton-compiler-layout-optimization-and-tensor-cores-five-moments.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-layout-optimization-and-tensor-cores.html。
第一次清理：前向传播收拾数据，23 变 19；后向重物化收拾地址计算，19 变 3。AccelerateMatmul 换上 #mma，加 4 个；第二次清理收回来；流水化把 A、B 的两个并进 local_load。
</aside>

<!-- v -->

### 后向重物化：重算一遍，换掉一次搬运

![后向重物化：@remat 的切片、代价比较与重写](/img/in-post/triton-compiler-layout-optimization-and-tensor-cores-remat-steps.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-layout-optimization-and-tensor-cores.html。
可以在原文里逐步播放。combine.mlir 的 @remat，1024 个 i32：搬的代价 32 × 4096 = 131072，重算只要 4096，所以重算，两个转换都消失。
</aside>

<!-- v -->

### epilogue 那一个消不掉

![C 的第 10 行从 #mma 到 store 的 layout](/img/in-post/triton-compiler-layout-optimization-and-tensor-cores-c-row10-mma-to-store.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-layout-optimization-and-tensor-cores.html。
一端是 dot 的 fragment，由硬件指令规定；一端是 store 要的合并写。C[10, 17] 从 warp 0 的 T8:7 换到 warp 1 的 T34:9，四分之三的元素要换 warp，只能过 shared memory。绕开的办法是用 Gluon 直接以 #mma 写回，或在 Hopper 上用 TMA 写回。
</aside>

<!-- v -->

### attention 的 P 不用搬，条件是 warp 全在 M 上

![P 作为第二个 dot 的 A 操作数：两种 warp 排布](/img/in-post/triton-compiler-layout-optimization-and-tensor-cores-pv-two-arrangements.svg){: style="max-height: 450px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-layout-optimization-and-tensor-cores.html。
warpsPerCTA = [4, 1]：C 与 A 的基向量表完全相同，转换是恒等，零指令。换成 [2, 2]：每个 warp 缺一半的列，要分 8 轮过 shared memory，15 个 barrier。所以链式 dot 把 warp 全放在 M 上。
</aside>

---

## 09 · 软件流水：`num_stages` 变成了什么

**缓冲数等于 load 与 `dot` 的 stage 差：3 段，2 个缓冲**

![提前 0、1、2、3 个迭代发 load 的时间表](/img/in-post/triton-compiler-software-pipelining-time-grid.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-software-pipelining.html。
不流水时每次迭代都在等 load。提前发可以盖住等待，条件是「提前的迭代数 × dot 时间 ≥ load 时间」，代价是 shared memory 里的缓冲。
</aside>

<!-- v -->

### 两个缓冲怎样轮换

![两个缓冲与未完成的 commit group 在 prologue 和头两轮循环里的变化](/img/in-post/triton-compiler-software-pipelining-buffers-timeline.svg){: style="max-height: 490px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-software-pipelining.html。
num_stages = 3：prologue 发 2 次 load；循环体里 async_wait {num = 2} 等最老的一批；缓冲 0 先装迭代 0，读空之后再装迭代 2。15 个 iter_args。
</aside>

<!-- v -->

### 四个 pass 怎样改写 K 循环

| pass | 决定什么 | matmul 里 |
|---|---|---|
| AssignLatencies | load 提前几个迭代 | $$(3 - 1) / 1 = 2$$ |
| ScheduleLoops | 每个 op 在第几段 | load 0、指针递增 1、`dot` 2 |
| LowerLoops | load 拆成异步拷贝，分配缓冲 | A、B 各 2 份 |
| PipelineExpander | 按表展开循环 | prologue 发 2 次，尾部用 mask 关掉 |

<aside class="notes" markdown="1">
原文 /triton-compiler-software-pipelining.html。
可以在原文里逐步播放。AssignLatencies 定提前量 (3 − 1) / 1 = 2；ScheduleLoops 把 load 放在 stage 0、指针递增放在 stage 1、dot 放在 stage 2；LowerLoops 把 load 拆成拷贝、提交、等待、读回；PipelineExpander 展开成 prologue 加循环体，默认没有单独的 epilogue，越界的拷贝用 mask 关掉。
</aside>

---

## 10 · 异步硬件路径：TMA、mbarrier 与 warp specialization

**搬数据、做矩阵乘交给硬件，线程只剩发指令和等待**

![同一块 A，用 cp.async 搬和用 TMA 搬](/img/in-post/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization-cp-async-vs-tma.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html。
同一块 A，cp.async 是 512 条指令，TMA 是 1 条。用 TMA 要改源码：参数从指针换成 tensor descriptor，load 的参数从地址换成坐标。
</aside>

<!-- v -->

### `wgmma` 为什么多一个缓冲

![wgmma 用 2 个缓冲会冲突，用 3 个缓冲正好错开](/img/in-post/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization-three-buffers.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html。
wgmma 直接读 shared memory，发出就返回。它没做完时缓冲不能覆盖，所以缓冲数是 stage 差 + 1 = 3，ttg.shared 从 32768 变成 49152。
</aside>

<!-- v -->

### 一个 mbarrier 的两轮

![缓冲 0 的 mbarrier 走过两轮](/img/in-post/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization-mbarrier-two-rounds.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html。
等的一方是要做 MMA 的 warp，被等的是 TMA 引擎。执行 barrier_expect 的线程到达一次，引擎报字节数，两样都到齐，phase 才完成；phase 的奇偶区分轮次。iter_args 从 15 个降到 4 个。
</aside>

<!-- v -->

### warp specialization：各 warp 只做一件事

![warp specialization 的三个区、三个缓冲与两组 mbarrier](/img/in-post/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization-warp-specialize.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html。
Blackwell：2 个 warp 只发 load，1 个 warp 只发 MMA，原来的 4 个 warp 收尾。每个缓冲配「满」「空」两个 mbarrier。累加器放进 Tensor Memory。Gluon 用同样的 op，layout、缓冲数、同步都由人写。
</aside>

---

## 11 · 从 TritonGPU 到 LLVM

**搬它的线程不是用它的线程，所以要 barrier**

![A[11, 13] 从 global memory 走到 Tensor Core 的操作数](/img/in-post/triton-compiler-lowering-tritongpu-to-llvm-four-stations.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-lowering-tritongpu-to-llvm.html。
A[11, 13]：global memory 第 11290 字节，归 T45 搬，落在 shared memory 第 714 字节，T14 和 T46 用它。matmul 一共 64 条 mma.sync、24 条 ldmatrix、24 条 cp.async、9 个 barrier。
</aside>

<!-- v -->

### `reduce` 的三级，输入 1 到 1024

![tt.reduce 的三级，输入 1 到 1024](/img/in-post/triton-compiler-lowering-tritongpu-to-llvm-reduce-levels.svg){: style="max-height: 490px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-lowering-tritongpu-to-llvm.html。
规约维落在哪些输入位，就由哪一级来做：寄存器位在线程内相加，7 次；每个 lane 位一次 shfl，5 次；warp 位先借 shared memory 换到 lane 上，1 个 barrier，再 2 次 shfl。每个线程都得到 524800，不用广播。
</aside>

<!-- v -->

### 三块缓冲共 48 KB，只占 32 KB

![matmul 的三块缓冲：地址与活跃区间](/img/in-post/lowering-shared-memory-offsets.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-lowering-tritongpu-to-llvm.html。
epilogue 的 scratch 活跃时，A、B 的流水线缓冲已经不用了，直接重用 A 的地址。这是寄存器分配的 shared memory 版。
</aside>

<!-- v -->

### Membar 怎样插出 matmul 的 9 个 barrier

| 在哪 | 几个 | 防什么 |
|---|---|---|
| prologue | 2 | 迭代 1 写 A 前；等完拷贝之后 |
| 循环体 | 3 | 两次等待之后；覆盖上一轮读过的缓冲之前 |
| epilogue 开头 | 1 | 最后一次等待之后 |
| `convert_layout` 的下降 | 3 | 分两轮过 shared memory，自己发 |

<aside class="notes" markdown="1">
原文 /triton-compiler-lowering-tritongpu-to-llvm.html。
A 在 [0, 16384)、B 在 [16384, 32768)、scratch 在 [0, 16384)。prologue：迭代 1 的 A 拷贝写 %a[1]，memdesc_index 没有子切片偏移，按整块与迭代 0 的写相交（WAW）→ 前插 #1，B 不插；async_wait 后插 #2。循环体：wait 后插 #3；迭代 i+2 的 A 拷贝与本轮 local_load 的读相交（WAR）→ 前插 #4，B 不插；第二个 wait 后插 #5；回边第二遍不再插。epilogue：async_wait {num = 0} 后插 #6；convert_layout 前记录已空不插，lowering 两轮自己发 #7–#9。共 Membar 6 + lowering 3 = 9。
</aside>

---

## 12 · 编译流程、缓存与运行时

**先查内存，再查磁盘，都没有才编译**

![四次调用各走到哪一步](/img/in-post/triton-compiler-compile-pipeline-cache-and-runtime-four-calls.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-compile-pipeline-cache-and-runtime.html。
第 1 次：编译五级、写目录、加载、启动。第 2 次只改 n = 65536，类别没变，直接启动。第 3 次改 BLOCK_SIZE，key 变了，重编。第 4 次换新进程，内存没有，磁盘命中。
</aside>

<!-- v -->

### 改一样东西，key 的哪一格变

![改一样东西，key 的哪一格变](/img/in-post/triton-compiler-compile-pipeline-cache-and-runtime-key-parts.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-compile-pipeline-cache-and-runtime.html。
五个成分：编译器自己、kernel 源码与特化、ptxas 版本与架构、编译选项、名单上的环境变量。2 个 BLOCK_SIZE × 3 类 stride × 2 种架构 = 12 个目录。改了 pass 仍命中旧缓存，是因为 key 看的是 libtriton.so，不看 C++ 源码。
</aside>

<!-- v -->

### add_kernel 四次调用：两级缓存各在哪一次命中

![add_kernel 四次调用走过的两级缓存](/img/in-post/triton-compiler-compile-pipeline-cache-and-runtime-cache-steps.svg){: style="max-height: 490px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-compile-pipeline-cache-and-runtime.html。
可以在原文里逐步播放。组文件 __grp__add_kernel.json 最后写，它在就说明整组完整。.json 有 34 个字段，寄存器数不在里面，加载后才问驱动。dump 与 override 要配 TRITON_ALWAYS_COMPILE=1。
</aside>

---

## 13 · AMD 后端：同一个 matmul 编到 gfx942

**只向 layout 提问的 pass 共用，和硬件打交道的重写**

| | `sm_80` | `gfx942` |
|---|---|---|
| 一组线程 | warp，32 个 lane | wave，64 个 lane |
| 矩阵乘指令 | `mma.sync` 16 × 8 × 16 | MFMA 32 × 32 × 8，共 48 条 |
| 缓冲数 | 2（`num_stages = 3`） | 1（默认两级流水） |
| 谁分配寄存器 | `ptxas` | LLVM，编译完就能看到 144 个 VGPR、Occupancy 3 |

<aside class="notes" markdown="1">
原文 /triton-compiler-amd-backend-one-matmul-on-gfx942.html。
这一篇是「给新硬件接 Triton」的地图。共用：AxisInfo、Coalesce、RemoveLayoutConversions、Linear Layout、大部分下降的 pattern。重写：选矩阵乘指令、流水器、访存改写。
</aside>

<!-- v -->

### B 要先在寄存器里转置

![lane 0 的 16 个 B 元素，转置前后](/img/in-post/triton-compiler-amd-backend-one-matmul-on-gfx942-in-thread-transpose.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-amd-backend-one-matmul-on-gfx942.html。
MFMA 要每个 lane 给出 4 个沿 k 连续的 bf16。B 在显存里沿 n 连续，所以先在寄存器里把同一列的两行配成一对，再写进 LDS。NVIDIA 的 ldmatrix 能在读的时候转置，不需要这一步。
</aside>

<!-- v -->

### 两级流水，一个缓冲

![两级流水，一个缓冲](/img/in-post/triton-compiler-amd-backend-one-matmul-on-gfx942-one-buffer.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-amd-backend-one-matmul-on-gfx942.html。
取来的数据先停在寄存器里，等本轮的读完、过一次 barrier，再写进同一份缓冲。由硬件直接写 LDS 就控制不了写入的时刻，要多一份。
</aside>

---

## 14 · 编译器开发者的工作台

**用好版本接着编，才分得出错在前还是在后**

![用坏版本接着编，两种切法都是错；用好版本接着编，结果跟着切口变](/img/in-post/ml-compiler-developer-workbench-who-finishes.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /ml-compiler-developer-workbench.html。
结果错了：先用解释器分清是 kernel 错还是编译器错，再抓一份出错的全程 dump，取中间一份用好版本跑完剩下的 pass。matmul 70 个 pass，最多 7 轮。MLIR_ENABLE_DUMP 打的是每个 pass 之前的 IR，要看一个 pass 的输出得读下一份。
</aside>

<!-- v -->

### 真实的 bug #10646：第 200 行读到了 256

![第 200 行：好版本 128 + 8 = 136，坏版本 128 + 128 = 256](/img/in-post/ml-compiler-developer-workbench-row-200-offset.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /ml-compiler-developer-workbench.html。
kernel 编译通过、运行不报错，地址却算错了，而且 12 次大约错 1 次。时对时错的 bug，跑一次通过不算对。
</aside>

<!-- v -->

### 原因：表里过期的一行

![坏版本删掉 op 之后，表里还留着以它为键的一行](/img/in-post/ml-compiler-developer-workbench-stale-remat-entry.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /ml-compiler-developer-workbench.html。
RemoveLayoutConversions 删掉了 convert_layout，rematMapping 里以它为键的一行还在，新的 op 恰好分到同一个地址，就误中了这一行。修复是 4 行 C++，测试是 33 行 lit，要先看到它在坏版本上失败。
</aside>

---

## 15 · TVM：调度语言与自动调优，另一条路

**决定权给谁，做错的风险就在谁那里**

![从编译器全定到作者全定：各系统的位置与最容易出的问题](/img/in-post/tvm-schedule-language-and-auto-tuning-decision-axis.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /tvm-schedule-language-and-auto-tuning.html。
Triton 把风险放在编译器的启发式里，TVM 放在写调度的一方。原语带前置检查，写得不好多半只是慢，所以可以让机器搜索：MetaSchedule 有 10⁵–10⁶ 条 trace，Triton 的 autotune 是 10–50 个 config。检查可以关掉，tensorize 也相信 intrinsic 的作者，「不会算错」是有前提的。
</aside>

<!-- v -->

### CPU matmul 逐步换循环：1089 → 52 μs

| 用了什么原语 | 耗时 | 变了什么 |
|---|---|---|
| 无 | 1089 μs | `k` 在最内层，`B` 按列跳着读 |
| `split`、`reorder` | 161 μs | 最内层改成连续的 8 列 |
| `reverse_compute_at` | 156 μs | ReLU 挪进矩阵乘的循环 |
| `vectorize`、`split`、`parallel` | 58 μs | 最内 8 个用 SIMD，外层多线程 |
| `decompose_reduction` | 52 μs | 清零从累加循环里拆出来 |

<aside class="notes" markdown="1">
原文 /tvm-schedule-language-and-auto-tuning.html。
128³ f32 matmul + ReLU：原始 i、j、k 1089 μs；split j 成 16 × 8 再 reorder 成 i、j_0、k、j_1，161 μs；reverse_compute_at 把 C 挪进 j_0（新循环 ax0），156 μs；vectorize j_1、split i 成 32 × 4、parallel i_0，58 μs；decompose_reduction 拆出 Y_init，52 μs。之后再对 Y_update 的 j_1 调 vectorize：Y_update 有规约变量、又没有 init，compact dataflow 检查不过，ScheduleError。
</aside>

<!-- v -->

### GPU 上，线程用的数大多由别的线程搬来

![线程 (9, 6) 用到的数大多由别的线程搬来](/img/in-post/tvm-schedule-language-and-auto-tuning-who-carries.svg){: style="max-height: 450px"}

<aside class="notes" markdown="1">
原文 /tvm-schedule-language-and-auto-tuning.html。
搬进 shared memory 之后，全局读取降到 1/64；barrier 由 ThreadSync 插入。和 Triton 那边 T45 搬、T14 用是同一件事。
</aside>

---

## 贯穿线：一个可观察的结果 ← 一个 pass ← 一个分析

| 你在 PTX / SASS 里看到 | 来自哪个 pass | 依据什么 |
|---|---|---|
| 一条 `ld.global.v4` | Coalesce 定每线程几个，下降时定宽度 | AxisInfo（06） |
| 一次 shared memory 往返 | RemoveLayoutConversions 消不掉的转换 | warp 位剥不掉（07、08） |
| 一个 `bar.sync` | Membar，或 `convert_layout` 的下降 | 读写区间相交（11） |
| 两个 shared memory 缓冲 | LowerLoops | stage 差（09） |
| 64 条 `mma.sync` | AccelerateMatmul 选版本 | `#mma` 与 tile 的形状（08、11） |
| 寄存器数 | **不是 Triton**，是 `ptxas` | （02） |

---

## 贯穿线：产物只有四档寿命

| 寿命 | 典型的东西 | 后果 |
|---|---|---|
| 一个 pass 内 | AxisInfo、Membar 的读写记录、重物化的代价 | 看不到，只能用打印开关重算 |
| 一次编译内 | TTIR / TTGIR、layout、提示属性 | 下降到 LLVM 时整体消失 |
| 按 hash 落盘 | `.ttir` … `.cubin`、34 个字段的元数据 | key 不变就一直命中 |
| 永久 | pass 的 `.cpp` / `.td`、lit 测试 | 唯一会被下一个人读到的东西 |

**IR 只记结果，不记理由**

<aside class="notes" markdown="1">
这张表是排障方法的根据。MLIR_ENABLE_DUMP 把第二档临时拍成第三档：每个 pass 之前的 IR 落一份，二分建立在这一点上。第一档没法存下来再看。
「改了没生效」有两个相反的版本：改了 .cpp 没重建，命中旧 cubin；改了提示但分析结论没变，而你看不到分析本身。
用户能直接告诉编译器的事实只有 tl.multiple_of 一族的提示，写错了不报错，生成错位的访存。
详见系列总结。
</aside>

---

## 常见误区（一）

- 「Triton 编译器决定寄存器数」：`ptxas` 决定
- 「`.llir` 是 lowering 刚出来的」：是 O3 之后的
- 「canonicalize 做所有代数简化」：只规范化，默认不做 CSE
- 「`Combine` 合并所有地址运算」：直接嵌套、偏移是 i64 或常量时才合并
- 「地址连续就能读 128 bit」：还要对齐，谓词也要相同
- 「`sizePerThread` 是用户选的」：Coalesce 按 AxisInfo 定
- 「`convert_layout` 都走 shared memory」：三条路，有的零指令
{: .fragments}

---

## 常见误区（二）

- 「epilogue 的转换是优化没做好」：两端都由硬件决定
- 「`num_stages = 3` 就是 3 个缓冲」：2 个，`wgmma` 再加 1
- 「TTGIR 里有 barrier」：一个没有，由 Membar 和下降插
- 「shared memory 是各缓冲之和」：不同时活跃的共用地址
- 「改 `.cpp` 就生效」：要重新构建，还要装对那份
- 「用同一个版本接着编也能二分」：要用好版本
- 「改编译器必须有 GPU」：lit、单元测试、编到 PTX 都不需要
{: .fragments}

---

## 回顾：每篇带走一个数

| 篇 | 一个数或一个结论 |
|---|---|
| 01 · 02 | 先内联再外提，6 次乘法变 4 次；NVPTX 不分配寄存器 |
| 03 · 04 | LICM 只用 3 个接口；类型一起换用 Dialect Conversion |
| 05 · 06 | 198 个 op 到 60 个；`pid * 1024 + arange(1024)` 是 `[1024] [1024] [1]` |
| 07 · 08 | `A[11, 13]`：T109 → T45:5 → T14:7；转换 23 → 1 |
| 09 · 10 | 2 个缓冲，`wgmma` 3 个；iter_args 15 → 4 |
| 11 · 12 · 13 | 9 个 barrier；12 个缓存目录；AMD 只要 1 个缓冲 |
| 14 · 15 | 70 个 pass 最多 7 轮；1089 → 52 μs |

---

## 下一步

- **往上**：《GPU Kernel 工程》的《Triton——块级编程与编译器的边界》讲怎样用；《PyTorch 深度实践》的《编译执行与图优化》讲 Inductor 怎样生成 Triton
- **往下**：《GPU Kernel 工程》的《Tensor Core、CUTLASS 与 CuTe》，`mma`、`ldmatrix`、swizzle 的手写版
- **实践**：《AI-Infra 开源贡献指南》，工作台那一套在真实 PR 里怎么用
- 原文总纲：`/ml-compiler-internals.html`；通关自测在系列总结
