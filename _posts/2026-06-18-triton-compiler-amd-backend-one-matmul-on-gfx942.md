---
layout: post
series: ml-compilers
title: "ML 编译器内部（13）：Triton 编译器（九）——AMD 后端：同一个 matmul 怎样编到 gfx942"
subtitle: "The Triton Compiler IX: The AMD Backend, Compiling the Same Matmul for gfx942"
date: 2026-06-18 12:00:00
tags: [Compiler, Triton, GPU, CUDA, ROCm, AI-Infra]
catalog: true
updated: 2026-12-31
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 Triton v3.8.0（2026-08-28）发布于本文日期之后。

同一段 matmul 的 Python 代码，把编译目标从 `cuda:80` 换成 `hip:gfx942`（AMD MI300X），不用改一个字。但编出来的东西差很多：一个 warp 从 32 个线程变成 64 个，没有 PTX，也没有 `ptxas`；矩阵 B 从显存读上来之后，多了一步在寄存器里换次序；循环提前取数，却只用了一份缓冲。

这些差别是从哪一步开始的，哪些代码两家共用，哪些要另写一套？本文把[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)里的那个 matmul 编到 gfx942，跟着 B 的 16 个元素走一遍，从显存到寄存器，到片上内存，再到矩阵乘指令。

贯穿本文的核心问题是：

> **B 读进寄存器之后，为什么要先转置一次再写进片上内存，而 A 不用？[^q0] 循环一边算这一轮、一边取下一轮，为什么只要一份缓冲就不会写坏正在用的数据？[^q1]**

## 一、总览

本文先看编出来的结果和 NVIDIA 有哪些不同，再沿着编译的次序解释：哪些 pass 是共用的，AMD 自己写的 pass 里两处影响最大的各做了什么，最后几步怎样不靠第二个编译器得到机器码。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先看同一个 matmul 编到 gfx942 有哪些不同，再看哪些 pass 共用、数据怎样换法送到矩阵乘指令，最后几步怎样由 LLVM 一家完成
flowchart TB
    C2["<b>同一个 matmul 编到 gfx942（第二章）</b><br/>• wave 是 64 个 lane，不是 32<br/>• 矩阵乘指令是 MFMA，一条算 32 × 32 × 8<br/>• 每轮 16 条，全文件 48 条"]
    C3["<b>哪些 pass 共用（第三章）</b><br/>• TTIR 的 pass 几乎一样<br/>• layout 推理共用，它不认识具体硬件<br/>• 矩阵乘的编码、流水、访存各写一套"]
    subgraph GD["AMD 自己写的两处：怎样把数据又对又快地送到 MFMA（第四、五章）"]
        direction TB
        C4["<b>B 操作数的路（第四章）</b><br/>• 显存按行连续，MFMA 要按列连续<br/>• 在寄存器里两个两个配对，再写 LDS<br/>• 各列错开起始位置，减少 bank 冲突"]
        C5["<b>AMD 的流水器（第五章）</b><br/>• 默认两级，只要一份 16 KB 的缓冲<br/>• 循环体里先读走，再写入下一轮<br/>• 两个 wave 错开，一个算一个访存"]
        C4 -->|"数据怎样提前取"| C5
    end
    C6["<b>从 LLVM IR 到 hsaco（第六章）</b><br/>• LLVM 直接生成机器指令，没有 ptxas<br/>• 寄存器数、溢出编译完就看得到<br/>• 不装 ROCm、没有 GPU 也能编"]
    C2 -->|"差别从哪个 pass 开始"| C3
    C3 -->|"矩阵乘的操作数差别最大"| C4
    C5 -->|"IR 定了，谁来生成机器码"| C6
    classDef gd fill:#e8f5e9,stroke:#2e7d32,color:#222;
    classDef other fill:#fff3e0,stroke:#ef6c00,color:#222;
    class C4,C5 gd;
    class C2,C3,C6 other;
```

**说明**：

- **同一个 matmul 编到 gfx942**：先认几个 AMD 的名词，再逐行对照两边的产物（[第二章](#二同一个-matmul-编到-gfx942)）。
- **哪些 pass 共用**：两个后端的 pass 表并排看（[第三章](#三哪些-pass-共用哪些自己写)）。
- **B 操作数的路**：核心问题第一问（[第四章](#四b-操作数的路)）。
- **AMD 的流水器**：核心问题第二问，以及两个 wave 怎样错开（[第五章](#五amd-的流水器)）。
- **从 LLVM IR 到 hsaco**：最后三级，以及没有第二个编译器的好处与代价（[第六章](#六从-llvm-ir-到-hsaco)）。

全文跟着 B 的 16 个元素走。B tile 是 `[32, 128]`，行号是 k，列号是 n；lane 0 从显存读的是第 0、1 行的前 8 列。重点看第 0 列的两个，`B[0, 0]` 和 `B[1, 0]`：

| 走到哪一步 | `B[0, 0]` 和 `B[1, 0]` 在哪 |
|---|---|
| `tt.load` 之后 | lane 0 的 v10 低 16 位、v14 低 16 位，隔着 4 个寄存器 |
| 线程内转置之后 | 合成一个 32 位值，低 16 位和高 16 位 |
| 写进 LDS | 第 0、1 个元素，相邻 |
| MFMA 的操作数 | lane 0 的一对寄存器里，和 `B[2, 0]`、`B[3, 0]` 一起 |

Table: B 的第 0 列前两个元素走过的四个位置

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 同一个 matmul 编到 gfx942 | wave、SGPR、VGPR、LDS<br/>一段最短的 AMD 汇编<br/>MFMA<br/>产物里的 layout<br/>和 `sm_80` 对照<br/>48 条 MFMA 从哪来 |
| 三 | 哪些 pass 共用 | 阶段表<br/>`make_ttir`<br/>`make_ttgir` 的 pass<br/>共用的边界在哪 |
| 四 | B 操作数的路 | MFMA 要什么次序<br/>为什么 A 不用转置<br/>线程内转置<br/>`#amd_rotating_shared`<br/>读回来 |
| 五 | AMD 的流水器 | 两级流水与一个缓冲<br/>`num_stages` 与 LDS<br/>block pingpong |
| 六 | 从 LLVM IR 到 hsaco | kernel 的属性<br/>汇编里的统计<br/>汇编与链接<br/>写回 C 不经过 LDS |
| 七 | 本文小结 |  |
| 八 | 自测 | 4 道题 |

Table: 本文的章节安排

源码：`third_party/amd/backend/{compiler.py,driver.py}`、`third_party/amd/lib/TritonAMDGPUTransforms/`（AMD 自己的 pass，本文用到 `InThreadTranspose.cpp`、`LowerLoops.cpp`、`BlockPingpong.cpp`）、`include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td`、`lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp`。文中的 IR 和汇编，是在 Linux CPU 机器上用 Triton v3.8.0 编译 `[128, 128, 32]` 的 BF16 matmul 得到的，`num_warps = 4`、`num_stages = 2`，机器上没有 GPU，也没有装 ROCm。执行时的先后关系按源码和汇编讲，没有在 GPU 上测过性能。

## 二、同一个 matmul 编到 gfx942

### 1. 先认几个 AMD 的名词

两家的硬件结构很像，名字不同：

| NVIDIA | AMD | 是什么 |
|---|---|---|
| warp，32 个线程 | **wave**（wavefront），gfx942 上是 64 个 lane | 一起执行同一条指令的一组线程 |
| block（CTA） | workgroup | 一次启动的基本单位，共用一块片上内存 |
| shared memory | **LDS**（local data share） | workgroup 内共享的片上内存 |
| Tensor Core、`mma.sync` | **MFMA**（matrix fused multiply-add） | 矩阵乘加指令 |

Table: NVIDIA 与 AMD 的名词对照

Triton 的 IR 里仍写 `warp`，指的就是 wave。本文讲 AMD 时用 wave 和 LDS。

寄存器分两种，这是读 AMD 汇编的关键：

- **VGPR**（向量寄存器，`v0`、`v1`……）：每个 lane 各有一份，宽 32 位。每个 lane 算出来的不同的值放这里。
- **SGPR**（标量寄存器，`s0`、`s1`……）：整个 wave 只有一份。kernel 参数、循环变量这类所有 lane 都一样的值放这里。

拿一段最短的例子看。下面是向量加法 `c[i] = a[i] + b[i]` 编到 gfx942 的主体，每个 lane 算一个 float：

```text title="向量加法的 gfx942 汇编（注释为说明）"
	v_cmp_gt_i32_e32 vcc, s0, v0          ; n（s0，全 wave 一份）> i（v0，每 lane 不同）？
	s_and_saveexec_b64 s[0:1], vcc        ; 越界的 lane 从执行掩码里去掉
	s_cbranch_execz .LBB0_2               ; 一个都不剩就跳走
	...
	global_load_dword v6, v[2:3], off     ; 从显存读 a[i]，地址占两个 VGPR
	global_load_dword v7, v[4:5], off     ; 读 b[i]
	...
	s_waitcnt vmcnt(0)                    ; 等前面的显存读都回来
	v_add_f32_e32 v2, v6, v7
	global_store_dword v[0:1], v2, off
```

有两处和 NVIDIA 的习惯不同：

- **条件用执行掩码**：64 位的 `exec` 每位管一个 lane，为 0 的 lane 不执行。
- **等待要写成指令**：load 发出后立刻往下走，结果什么时候能用由 `s_waitcnt` 显式等。`vmcnt` 数的是没回来的显存读，`lgkmcnt` 数的是没回来的 LDS 读等。这条指令由编译器插入。

### 2. MFMA：一条指令，64 个 lane 合作算一块

本例用的指令是 `v_mfma_f32_32x32x8_bf16`：一个 wave 的 64 个 lane 一起，算一块 32 × 32 的结果，累加 8 个 k。

```text title="matmul.amdgcn 里的一条 MFMA"
	v_mfma_f32_32x32x8_bf16 v[50:65], v[128:129], v[96:97], v[50:65]
```

四组寄存器依次是结果、两个输入、累加的初值。每个 lane 出的份额可以算出来：

- **输入**：32 × 8 = 256 个 bf16，64 个 lane 分，每个 lane 4 个，占一对 VGPR（64 位）；
- **结果**：32 × 32 = 1024 个 f32，每个 lane 16 个，占 16 个 VGPR，即 `v[50:65]`。

每个 lane 的那 4 个输入必须是**沿 k 方向连续**的 4 个。[第四章](#四b-操作数的路)的转置就是为了满足这一条。

### 3. 产物里的 layout

```text title="matmul 编到 gfx942 的 layout 声明"
#blocked  = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [1, 0]}>    // 读 A
#blocked1 = #ttg.blocked<{sizePerThread = [2, 8], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>    // 读 B：每 lane 2 行 × 8 列
#linear   = #ttg.linear<{register = [[1, 0], [0, 1], [0, 2], [0, 4]], lane = [[0, 8], [0, 16], [0, 32], [0, 64], [2, 0], [4, 0]], warp = [[8, 0], [16, 0]], block = []}>    // B 在寄存器里转置之后
#shared   = #ttg.swizzled_shared<{vec = 4, perPhase = 2, maxPhase = 8, order = [1, 0]}>        // A 在 LDS 里
#shared1  = #ttg.amd_rotating_shared<{vec = 4, perPhase = 2, maxPhase = 8, order = [0, 1]}>    // B 在 LDS 里
#mma      = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 2], instrShape = [32, 32, 8], isTransposed = true}>    // 累加器与 C
```

layout 的写法和 NVIDIA 一样，[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)讲过怎样读。`#linear` 和 `#amd_rotating_shared` 都只出现在 B 的路上。

### 4. 和 `sm_80` 并排看

| | NVIDIA `sm_80` | AMD `gfx942` |
|---|---|---|
| 一个 warp / wave | 32 个线程 | 64 个 lane |
| 4 个 warp 共多少线程 | 128 | 256 |
| 读 A 的 layout | `[1, 8]`，每 warp 8 × 4 个线程 | `[1, 8]`，每 wave 16 × 4 个 lane |
| 累加器的 layout | `#nvidia_mma`，`instrShape = [16, 8]` | `#amd_mfma`，`instrShape = [32, 32, 8]` |
| 累加器每线程几个 f32 | 16384 ÷ 128 = 128 | 16384 ÷ 256 = 64 |
| 从显存到片上内存 | `cp.async` 直接写进 shared memory | `global_load_dwordx4` 进寄存器，再 `ds_write` |
| 从片上内存到操作数 | `ldmatrix` | `ds_read_b64`、`ds_read2st64_b64` |
| 片上内存大小 | 32768 字节，`num_stages = 3` | 16384 字节，`num_stages = 2` |
| 等 load 回来 | 5 条 `cp.async.wait_group`；普通 `ld` 由 `ptxas` 安排 | 24 条 `s_waitcnt` |
| 最后一级 | `ptxas` 生成 `cubin` | LLVM 生成 `hsaco` |

Table: 同一个 matmul 在两个目标上的产物

### 5. 48 条 MFMA 从哪来

汇编里一共 48 条 MFMA。先算一轮要几条：每个 wave 负责 64 × 64 的结果、32 个 k，一条算 32 × 32 × 8，所以是

(64 ÷ 32) × (64 ÷ 32) × (32 ÷ 8) = 16 条。

48 = 3 × 16，是因为循环体在代码里出现了三份：

| 在哪 | 条数 | 是什么 |
|---|---|---|
| 循环之前 | 16 | 第一次循环体，被 LLVM 单独剥出来，累加初值直接写 0 |
| 循环体 `.LBB0_13` | 16 | 其余各次 |
| 循环之后 | 16 | 流水的收尾：最后一轮的数据已经在 LDS 里，算完它 |

Table: 48 条 MFMA 的位置

会重复执行的只有中间那 16 条。

## 三、哪些 pass 共用，哪些自己写

### 1. 阶段表：前三级同名，后两级换掉

`compile()` 按后端给的阶段表逐级调用，[《编译流程、缓存与运行时》](/triton-compiler-compile-pipeline-cache-and-runtime.html)讲过这个循环。两张表是：

| 级 | NVIDIA | AMD | AMD 这一级做什么 |
|---|---|---|---|
| 1 | `ttir` | `ttir` | 与硬件关系不大的化简 |
| 2 | `ttgir` | `ttgir` | 选 layout、流水、访存改写 |
| 3 | `llir` | `llir` | 变成 LLVM IR，再做 O3 优化 |
| 4 | `ptx` | `amdgcn` | LLVM 后端直接生成机器指令的汇编 |
| 5 | `cubin` | `hsaco` | 汇编成目标文件，链接成 ELF |

Table: 两个后端的五级产物

第 4 级的性质不同：PTX 是虚拟指令集，寄存器数量不限；`amdgcn` 已经是真实指令、真实寄存器。

### 2. `make_ttir`：几乎一样

两边都是 inliner、canonicalizer、combine、reorder_broadcast、cse、symbol_dce、loop_unroll 这一套。差别只有几处小的：gfx942 会多跑一遍 `triton_licm`（把循环里不变的计算移到外面），`sm_80` 不跑。所以两边的 TTIR 基本相同。

### 3. `make_ttgir`：骨架相同，和硬件打交道的换掉

| 做什么 | 共用的 pass | AMD 自己写的 pass |
|---|---|---|
| 给张量定 layout | `convert_to_ttgpuir`<br/>`coalesce` | — |
| 选矩阵乘指令 | `f32_dot_tc` | `accelerate_matmul`：选 MFMA 的形状，给累加器定 `#amd_mfma`；用户可以用 `matrix_instr_nonkdim` 指定 16 或 32 |
| 消掉多余的转换 | `remove_layout_conversions`<br/>`optimize_thread_locality`<br/>`reduce_data_duplication` | `optimize_epilogue`：C 不转换，直接写回<br/>`optimize_dot_operands`<br/>`hoist_layout_conversions`<br/>`sink_layout_conversions` |
| 流水 | `fuse_nested_loops`<br/>`triton_licm` | `schedule_loops`<br/>`pipeline`<br/>`move_up_prologue_loads`<br/>`block_pingpong` |
| B 的次序 | — | `in_thread_transpose` |
| 访存指令 | — | `canonicalize_pointers`<br/>`convert_to_buffer_ops`<br/>`optimize_buffer_op_ptr`<br/>`coalesce_async_copy`（开了 async copy 才有） |
| 收尾 | `canonicalizer`、`cse`、`symbol_dce` | `fold_true_cmpi`<br/>`prepare_if_combining` |

Table: AMD 后端 make_ttgir 的 pass，按用途分组

同名的事两边各写一份的，主要是第二行和第四行：选哪条矩阵乘指令、怎样把取数提前，都要知道硬件的细节。

### 4. 共用的边界：能不能只问 layout

`coalesce`、`remove_layout_conversions` 这些 pass 能共用，是因为它们从不问「这是哪家的硬件」，只问 layout 几个问题：每个线程拿哪些元素，这个张量能不能换成那个 layout。`#amd_mfma` 实现了同一组接口，又能写成 Linear Layout，这些 pass 就能直接用。这组接口叫 `DistributedEncodingTrait`，[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)讲过。

所以接一种新硬件，最低限度是：一种描述矩阵乘操作数的 layout，一个选指令的 pass，一套到 LLVM 的下降，一张阶段表。流水和访存的 pass 是为了性能，可以后补。

> [!NOTE] convert_to_buffer_ops：换一种显存读指令
> AMD 有两种读显存的指令。`global_load` 用 64 位地址；`buffer_load` 用一个 128 位的描述符加 32 位偏移，描述符里带着缓冲区的大小，越界由硬件检查，`tt.load` 的 mask 就不必编成分支。
>
> 能不能换，要看偏移是否放得进 32 位。从 PyTorch 调用时，不超过 2 GB 的 tensor 会带上 `tt.pointer_range = 32` 这个属性，告诉编译器可以换。本文的例子直接调 `triton.compile`，没有带它，所以汇编里是 `global_load_dwordx4`。

> [!NOTE] Hopper、Blackwell 的那些 pass，AMD 有没有对应
> TMA、TMEM、warp specialization 的 NVIDIA 版本不会出现在上表里。功能相近的有：gfx950 起可以从显存直接写 LDS（本文称 async copy，对应 `cp.async`；开关是 `TRITON_HIP_USE_ASYNC_COPY`，gfx950 默认开）；gfx1250 有 TDM，和 TMA 一样按张量描述符搬数据。`warp_pipeline`、`allocate_warp_groups` 只在 Gluon 的路径 `gluon_to_ttgir` 里用。浮点检查工具 `fp_sanitizer` 两家都有，设了 `instrumentation_mode = "fpsan"` 才加进来。

## 四、B 操作数的路

### 1. MFMA 要按 k 连续，B 在显存里按 n 连续

每个 lane 要给 MFMA 4 个 bf16，k 连续、n 相同。对照 A 和 B 在显存里的次序：

| | shape | k 是哪一维 | 显存里连续的是哪一维 | 一次宽 load 拿到 |
|---|---|---|---|---|
| A | `[128, 32]`，即 `[m, k]` | 第 1 维 | 第 1 维，就是 k | 8 个连续的 k |
| B | `[32, 128]`，即 `[k, n]` | 第 0 维 | 第 1 维，是 n | 8 个连续的 n |

Table: A、B 在显存里的连续方向与 MFMA 需要的方向

A 天然合适：读上来就是连续的 k，原样写进 LDS，再读回来就能用。

B 的方向反了。LDS 里只能选一种次序，选哪种都有一头吃亏：

- LDS 里也按 n 连续：写的时候宽，读的时候 4 个 k 在 4 行里，要读 4 次、每次 2 字节；
- LDS 里按 k 连续：读的时候宽，但寄存器里相邻的两个元素 n 不同，写的时候要拆成 16 次、每次 2 字节。

NVIDIA 的 `ldmatrix` 读的时候能顺便转置，没有这个问题。AMD 的 LDS 指令不能，要软件来做。

### 2. 线程内转置：在寄存器里两个两个配对

办法是选第二种，再把写的那一头补上。lane 0 手上有 2 行 × 8 列，**同一列的上下两个都在自己手里**，不用和别的 lane 交换，在寄存器里换个次序即可：

![lane 0 的 16 个 B 元素，转置前后](/img/in-post/triton-compiler-amd-backend-one-matmul-on-gfx942-in-thread-transpose.svg)

转置之后，相邻两个 16 位是同一列的第 0、1 行，合成一个 32 位值，可以一起写。对应的 IR 是：

```mlir title="B 在 prologue 里的三步（省略属性与位置）"
%acc_39 = tt.load %b_ptrs_37, %acc_38 : tensor<32x128x!tt.ptr<bf16>, #blocked1>
%acc_46 = amdg.in_thread_transpose %acc_39 : tensor<32x128xbf16, #blocked1> -> tensor<32x128xbf16, #linear>
ttg.local_store %acc_46, %acc_45 : tensor<32x128xbf16, #linear> -> !ttg.memdesc<32x128xbf16, #shared1, #smem, mutable>
```

`#linear` 就是转置后的次序。它的 `register` 第一项是 `[1, 0]`：寄存器编号加 1，行号加 1。`#blocked1` 里寄存器编号加 1 是列号加 1。除此之外，每个 lane 持有的元素没有变。

编成汇编，一对元素要一条 `v_perm_b32`，从两个寄存器里各挑两个字节拼起来：

```text title="第 0、1 对：拼好，一条指令写进 LDS"
	s_mov_b32 s22, 0x5040100
	s_mov_b32 s23, 0x7060302
	v_perm_b32 v4, v14, v10, s22          ; 两个低 16 位：B[0,0]、B[1,0]
	v_perm_b32 v5, v14, v10, s23          ; 两个高 16 位：B[0,1]、B[1,1]
	v_add_u32_e32 v67, 0x2000, v80
	ds_write2_b32 v67, v4, v5 offset1:16  ; 两个 32 位值，相隔 16 × 4 = 64 字节
```

8 对共 8 条 `v_perm_b32`、4 条 `ds_write2_b32`。

#### 2.1 这个 pass 什么时候生效

`InThreadTranspose.cpp` 从每个「读 LDS 给 `tt.dot` 用」的 `local_load` 往回找，直到显存 load。条件是：

- load 的连续方向不是 k。A 的 load 沿 k 连续，在这里就退出了；
- 一个 lane 沿 k 至少能拿到 2 个元素，否则没东西可以配对。

第二条代入 B：k 方向 32 行，由 4 个 lane × 4 个 wave 分，每个 lane 32 ÷ (4 × 4) = 2 行。pass 想要的是 64 位 ÷ 16 位 = 4 行，这样一次能写 8 字节；只有 2 行可拿，就取 2。

所以 `#blocked1` 的 `sizePerThread` 是 `[2, 8]`。原来写作 `[1, 8]`，这 2 行也是同一个 lane 的，只是当作两块重复。load 指令没有变多，仍是每 lane 两条 `global_load_dwordx4`。

### 3. `#amd_rotating_shared`：各列从不同位置开始

B 在 LDS 里按 k 连续，`order = [0, 1]`：每列 32 个元素挨着放，一列接一列。直接这样放，相邻的 lane 读相邻的列，起始位置都差 64 字节的整数倍，容易落到同一个 bank 上。LDS 和 shared memory 一样分成许多 bank，同一拍里一个 bank 只能响应一个请求，撞上就要排队，[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)讲过这叫 bank conflict。

解决办法也是异或：每 4 个元素为一组，第几组要和一个由列号算出的数异或。

- `phase = (n ÷ 2) mod 8`：每两列换一个数，和 `#swizzled_shared` 相同；
- `blockNo = (n ÷ 16) mod 8`：每 16 列再换一次，这是 rotating 多出来的；
- 组号 = `(k ÷ 4) ⊕ phase ⊕ blockNo`；
- 偏移 = `n × 32 + 组号 × 4 + k mod 4`，以元素计。

代入前 4 列，每列画出前 8 个位置：

![B 的第 0 到 3 列在 LDS 里的位置](/img/in-post/triton-compiler-amd-backend-one-matmul-on-gfx942-lds-offsets.svg)

`B[0, 2]` 的 phase 是 1，组号 0 ⊕ 1 = 1，偏移 2 × 32 + 4 = 68。汇编里能对上：第 2 列的写地址是第 0 列的地址异或 `0x88`，即 136 字节，正好 68 个 bf16。

「rotating」指的是每 16 列起始的 phase 轮换一次：第一个 16 列从 0 开始，下一个从 1 开始。多换这一层，是因为 B 写和读的次序不同。看写的时候：lane 0 到 15 同时写第 0、8、16、……、120 列，各隔 8 列。

- 没有 `blockNo`：phase 只有 0 和 4 两种，16 个 lane 挤在两种位置上；
- 有 `blockNo`：组号从 0 到 7 各出现两次，错开了。

> [!NOTE] 「rotating」不是缓冲区轮流使用
> 名字容易让人想到流水线里几个缓冲轮着用。那是另一件事，由 `memdesc` 最前面的一维表示。rotating 只管一个缓冲**内部**各列怎样错开。

### 4. 读回来，直接喂给 MFMA

`local_load` 的结果类型是 `#ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>`，`kWidth = 4` 就是「每个 lane 沿 k 连续拿 4 个」。图的最下面一行是 lane 0 读回的第一份：`B[0..3, 0]`，偏移 0 到 3，一条 `ds_read_b64`。

其中两个是 lane 0 自己写的，另两个是 lane 16 写的。写的时候一个 lane 只有 2 行，读的时候要 4 行，跨 lane 的这一步由 LDS 完成。

把整条路连起来，和 A 对比：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：A 和 B 从显存到 MFMA 的路
flowchart LR
    subgraph PA["A：读上来就沿 k 连续"]
        direction TB
        A1["<b>tt.load</b><br/>• #blocked<br/>• 每 lane 8 个连续的 k"]
        A2["<b>LDS</b><br/>• #swizzled_shared<br/>• 按 k 连续"]
        A3["<b>MFMA 操作数</b><br/>• 每 lane 4 个连续的 k"]
        A1 -->|"local_store"| A2 -->|"local_load"| A3
    end
    subgraph PB["B：读上来沿 n 连续，要多一步"]
        direction TB
        B1["<b>tt.load</b><br/>• #blocked1<br/>• 每 lane 2 行 × 8 列"]
        B2["<b>in_thread_transpose</b><br/>• #linear<br/>• 同列的两行配成一对"]
        B3["<b>LDS</b><br/>• #amd_rotating_shared<br/>• 按 k 连续"]
        B4["<b>MFMA 操作数</b><br/>• 每 lane 4 个连续的 k"]
        B1 --> B2 -->|"local_store"| B3 -->|"local_load"| B4
    end
    classDef hot fill:#ffe0b2,stroke:#ef6c00,color:#222;
    class B2,B3 hot;
```

## 五、AMD 的流水器

### 1. 两级流水，一个缓冲

流水的目的和 NVIDIA 相同：从显存取数很慢，趁算这一轮时把下一轮取来。[《软件流水》](/triton-compiler-software-pipelining.html)讲过，这要把循环体分成几级，隔着级的数据要放进缓冲。

AMD 的流水器把一轮里的事分成两组：

- **第一级**：从显存 load，写进 LDS；
- **最后一级**：从 LDS 读出，做矩阵乘。

默认 `num_stages = 2`，两组正好是相邻的两级。变换之后，循环体里 A 和 B 各做这些事（按 IR 的次序简化）：

```mlir title="gfx942 上变换之后的循环体（只留主要的 op）"
scf.for ... {
  %a  = ttg.local_load %bufA          // 读走本轮的 A
  %a1 = tt.load ...                   // 取下一轮的 A，进寄存器
  %b  = ttg.local_load %bufB          // 读走本轮的 B
  %b1 = tt.load ...                   // 取下一轮的 B，进寄存器
  %c  = tt.dot %a, %b, %acc           // 算本轮
  ttg.local_store %a1, %bufA          // 下一轮的 A 写进同一个缓冲
  %t  = amdg.in_thread_transpose %b1
  ttg.local_store %t, %bufB           // 下一轮的 B 也是
}
```

缓冲的声明是 `memdesc<1x128x32xbf16>` 和 `memdesc<1x32x128xbf16>`，最前面的 1 表示只有一份。

![两级流水，一个缓冲](/img/in-post/triton-compiler-amd-backend-one-matmul-on-gfx942-one-buffer.svg)

一份够用，靠的是次序：**本轮的数据先被读进寄存器，下一轮的才写进来**。取显存的结果先落在寄存器里，不会碰到 LDS，什么时候写由程序决定。流水器保证 `local_load` 排在 `local_store` 前面。

4 个 wave 共用这份 LDS，步调却不一定相同，所以汇编里写之前有一次 `s_barrier`，等所有 wave 都读完；下一次读之前再有一次，等所有 wave 都写完。

NVIDIA 的 `cp.async` 做不到这一点：数据由硬件直接写进 shared memory，发出之后随时可能落地，目标位置在这期间不能有人用，只好给它另一份缓冲。

### 2. `num_stages` 与 LDS 的大小

缓冲数由两组相隔几级决定：`max(1, 最后一级 − 写 LDS 的那一级)`。级号从 0 数，写 LDS 在第 0 级。如果从显存直接写 LDS（async copy），理由同 `cp.async`，再加一份。A、B 每份各 8 KB：

| `num_stages` | async copy | 缓冲数 | LDS |
|---|---|---|---|
| 2，默认 | 关，gfx942 的默认 | max(1, 1 − 0) = 1 | 16 KB |
| 3 | 关 | 2 − 0 = 2 | 32 KB |
| 2 | 开，gfx950 的默认 | 1 + 1 = 2 | 32 KB |
| 3 | 开 | 2 + 1 = 3 | 48 KB |

Table: 级数与缓冲数，按源码推出

第一行和编译结果一致：`ttg.shared = 16384`。

默认取 2 的原因，源码没有写。能确定的是代价：不开 async copy 时，每多一级多 16 KB LDS；换来的是显存读多一轮的时间回来。

### 3. block pingpong：让两个 wave 错开

流水只解决「一个 wave 等显存」。还有一种浪费：同一个 SIMD（执行单元）上同时驻留着几个 wave，矩阵乘部件和访存部件各只能服务一个，几个 wave 若步调一致，就会一起抢同一种部件，另一种闲着。

`num_warps = 4` 时，一个 workgroup 的 4 个 wave 分在 4 个 SIMD 上，每个 SIMD 上的两个 wave 来自**两个不同的 workgroup**。理想的情况是一个在算时，另一个在访存：

![两个 wave 错开，轮流访存和计算](/img/in-post/triton-compiler-amd-backend-one-matmul-on-gfx942-pingpong.svg)

`block_pingpong` 这个 pass 做两件事来促成它：

1. **把指令归成两簇**：访存一簇，矩阵乘一簇，中间放 `rocdl.sched.barrier`，不让 LLVM 后面的调度把两簇重新搅在一起。
2. **设优先级**：进入 16 条 MFMA 之前 `s_setprio 1`，做完 `s_setprio 0`。优先级高的 wave 先发指令，矩阵乘能一口气做完，不被另一个 wave 插进来打断；另一个 wave 这时去访存。访存簇里最先发的几条 load 也短暂提高一次优先级。

上一节的循环体里，`local_load` 与 `tt.load` 交错着排，也是这个 pass 排的，为的是少等。

两个 wave 来自不同的 workgroup，没有共享数据，彼此不需要同步，所以不用额外的 barrier。`num_warps = 8` 时，一个 SIMD 上的两个 wave 属于同一个 workgroup，要用 `amdg.cond_barrier` 让一半的 wave 先走一步，再在循环里保持错开。

> [!NOTE] 什么时候会用上
> - gfx942 默认开。gfx950 要同时开 async copy。
> - 循环必须已经被流水器处理过，`num_stages` 要大于 1；源码注释把「正好 2 级」写成前提，`num_warps = 8` 的几种方案会检查它。
> - `num_warps = 4` 时，一轮的工作量 `M × N × K × 位宽` 要在 262144 到 16777216 之间。本例是 128 × 128 × 32 × 16 = 8388608，满足。太小时矩阵乘占不满，错开没有收益；太大时寄存器放不下整块的操作数。
>
> pingpong 不缩短取显存的时间，那部分仍靠流水。两者是配合关系。

## 六、从 LLVM IR 到 hsaco

### 1. `make_llir`：给 kernel 写上属性

`make_llir` 把 TTGIR 降到 LLVM IR，然后给 kernel 函数加一组属性，LLVM 的 AMDGPU 后端要靠它们做决定：

```python title="third_party/amd/backend/compiler.py：make_llir 给 kernel 加的属性"
        llvm.attach_datalayout(llvm_mod, amd.TARGET_TRIPLE, options.arch, target_features)
        ...
        kernel_fn.set_calling_conv(amd.CALLING_CONV_AMDGPU_KERNEL)
        ...
        kernel_fn.add_fn_attr("amdgpu-flat-work-group-size", f"1,{total_warps_num*options.warp_size}")
        ...
        if options.waves_per_eu != 0:
            kernel_fn.add_fn_attr("amdgpu-waves-per-eu", f"{options.waves_per_eu},{options.waves_per_eu}")
        ...
        denormal_mode = "preserve-sign" if options.allow_flush_denorm else "ieee"
        kernel_fn.add_fn_attr("denormal-fp-math-f32", denormal_mode)
        ...
            amd.set_all_fn_arg_inreg(kernel_fn)
        ...
        llvm.optimize_module(llvm_mod, llvm.OPTIMIZE_O3, options.arch, '', [], options.enable_fp_fusion,
                             disable_vector_combine=True)
```

- **`amdgpu-flat-work-group-size`**：本例是 `1,256`，4 个 wave × 64 个 lane。
- **`amdgpu-waves-per-eu`**：要求每个 SIMD 至少能驻留几个 wave。驻留越多，每个 wave 分到的 VGPR 越少，所以它等于给寄存器设上限，作用类似 NVIDIA 的 `maxnreg`。默认不设。
- **`inreg`**：kernel 参数由固件提前放进 SGPR，kernel 主体不用再从内存读。
- **O3 带着架构名**：优化时知道目标是 gfx942。NVIDIA 那条路没有传，[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)讲过这一点。

`exp`、`sin` 这类数学函数来自 AMD 的设备库 `ocml`、`ockl`，用到时在 O3 之前链接进来，作用相当于 NVIDIA 的 libdevice。

得到的函数签名：

```llvm title="matmul.llir 的函数签名（省略后面的参数与属性）"
define amdgpu_kernel void @matmul(ptr addrspace(1) inreg readonly captures(none) %0, ptr addrspace(1) inreg readonly captures(none) %1, ...
attributes #0 = { ... "amdgpu-flat-work-group-size"="1,256" ... "denormal-fp-math-f32"="ieee" ... }
```

### 2. `make_amdgcn`：编译完就知道用了多少寄存器

这一级调用 LLVM 的 AMDGPU 后端，指令选择、调度、插 `s_waitcnt`、寄存器分配全在里面做完，输出汇编文本。主要指令的条数：

| 指令 | 条数 | 做什么 |
|---|---|---|
| `v_mfma_f32_32x32x8_bf16` | 48 | 矩阵乘 |
| `global_load_dwordx4` | 12 | 显存读，每条 16 字节 |
| `ds_write2_b32`、`ds_write2st64_b64` | 12、6 | 写 LDS，前者写 B，后者写 A |
| `ds_read_b64`、`ds_read2st64_b64` | 22、13 | 读 LDS |
| `global_store_dwordx2` | 16 | 写回 C |
| `s_waitcnt` | 24 | 等 load 完成 |
| `s_barrier` | 5 | workgroup 内同步 |

Table: matmul.amdgcn 的指令统计

文件末尾的注释里有寄存器分配的结果：

```text title="matmul.amdgcn 末尾的统计（节选）"
; codeLenInByte = 5708
; NumVgprs: 144
; ScratchSize: 0
; Occupancy: 3
```

- **NumVgprs**：每个 lane 用 144 个 VGPR。大头能数出来：累加器 64 个，本轮的 A、B 操作数各 16 个，正在取的下一轮 A、B 共 16 个，合计 112 个；其余是地址和中间值。
- **ScratchSize**：0，没有寄存器溢出到显存。
- **Occupancy**：每个 SIMD 最多驻留几个 wave。每个 lane 可用的 VGPR 共 512 个，512 ÷ 144 向下取整是 3。pingpong 要两个，够用。

NVIDIA 那边，PTX 里看不到寄存器数，要等 `ptxas` 编完、cubin 加载进驱动才能查，[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)讲过。AMD 在没有 GPU 的机器上，读 `k.asm["amdgcn"]` 就有。Triton 的 AMD 运行时为了接口一致，加载之后仍会用 `hipFuncGetAttribute` 再查一次，填进 `n_regs` 和 `n_spills`。

### 3. `make_hsaco`：汇编、链接，都在进程内

最后一级分两步：

1. `amd.assemble_amdgcn`：用 LLVM 自带的汇编器把文本变成目标文件；
2. `amd.link_hsaco`：用编进 Triton 的 lld 链接成 `hsaco`，它是一个 ELF 共享对象，运行时由 `hipModuleLoadData` 加载。

两步都不启动外部程序，所以不装 ROCm 也能编到底。

**没有第二个编译器，好处和代价是同一件事的两面**：

- 好处：全程开源，寄存器分配和调度都看得到、改得了；不会遇到 LLVM 生成的 PTX 版本太新、`ptxas` 不认的问题。
- 代价：指令调度、`s_waitcnt` 插入、寄存器分配的质量全由 LLVM 的 AMDGPU 后端承担。NVIDIA 那边这些由 `ptxas` 负责。

### 4. 写回 C：不经过 LDS

`sm_80` 上，累加器的 layout 不适合直接写显存，要先转成 `#blocked`，这次转换要经过 shared memory，[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)讲过它为什么消不掉。

gfx942 的 IR 里，`tt.store` 的数据、指针、mask 全是 `#mma`，没有这次转换：

```mlir title="C 直接按累加器的 layout 写回"
tt.store %out_61, %0, %7 : tensor<128x128x!tt.ptr<bf16>, #mma>
```

两个原因凑在一起：

- **累加器本来就适合写**。`isTransposed = true` 表示把两个输入对调着乘，每个 lane 拿到的 4 个连续结果沿 n 方向，和 C 在显存里的连续方向一致。4 个 bf16 是 8 字节，正好一条 `global_store_dwordx2`。每个 lane 64 个元素，64 ÷ 4 = 16 条，和统计表一致。
- **`optimize_epilogue` 把转换绕过去**。它发现 store 前面有一次从 `#amd_mfma` 出发的转换，就让指针和 mask 也用 `#amd_mfma` 算，数据不动。

省下的是一次 LDS 往返，代价是每条 store 只有 8 字节。

## 七、本文小结

1. gfx942 的 wave 是 64 个 lane，矩阵乘用 MFMA。一条 `32x32x8` 的 MFMA，每个 lane 出 4 个沿 k 连续的 bf16，拿 16 个 f32 的结果。每轮每个 wave 16 条，剥出的首轮、循环体、收尾各一份，共 48 条。
2. 只向 layout 提问的 pass 两家共用；选矩阵乘指令、流水、访存改写各写一套。
3. B 在显存里沿 n 连续，MFMA 要沿 k 连续。每个 lane 手上有同一列的两行，先在寄存器里配对，再按 k 连续写进 LDS。A 本来就沿 k 连续，不用转置。
4. `#amd_rotating_shared` 用列号算出的数做异或，让各列错开，减少写和读两边的 bank conflict。它和缓冲区轮换无关。
5. 默认两级流水只要一个缓冲：取来的数据先停在寄存器里，等本轮的被读走再写进 LDS。
6. block pingpong 把访存和矩阵乘各归一簇，用优先级让同一个 SIMD 上的两个 wave 错开。
7. LLVM 直接生成机器指令，寄存器数、溢出、驻留的 wave 数在编译完就能看到；没有 `ptxas`，也就由 LLVM 独自负责代码质量。

## 八、自测

1. 把本例的 `num_warps` 从 4 改成 8，B 的 load layout 还是每个 lane 2 行吗？线程内转置还会发生吗？假设 `threadsPerWarp` 仍是 `[4, 16]`，`warpsPerCTA` 变成 `[8, 1]`。

   <details markdown="1"><summary>答案</summary>
   每个 lane 沿 k 能拿到 32 ÷ (4 × 8) = 1 行。少于 2 行，没有同列的元素可以配对，`matchInThreadTransposePattern` 直接返回失败，B 不做线程内转置，仍用原来的 layout。

   K 改成 64 就又有 64 ÷ 32 = 2 行，转置恢复。
   </details>

2. 按 `#amd_rotating_shared<{vec = 4, perPhase = 2, maxPhase = 8, order = [0, 1]}>`，算 `B[5, 18]` 在 LDS 里的元素偏移。只用 `#swizzled_shared` 的规则（没有 `blockNo`）时又是多少？

   <details markdown="1"><summary>答案</summary>
   - `phase = (18 ÷ 2) mod 8 = 9 mod 8 = 1`；
   - `blockNo = (18 ÷ 16) mod 8 = 1`；
   - `k ÷ 4 = 1`，组号 = 1 ⊕ 1 ⊕ 1 = 1；
   - 偏移 = 18 × 32 + 1 × 4 + 5 mod 4 = 576 + 4 + 1 = **581**。

   没有 `blockNo` 时，组号 = 1 ⊕ 1 = 0，偏移 = 576 + 0 + 1 = **577**。
   </details>

3. AMD 路径在 `make_amdgcn` 之后就知道 `NumVgprs` 与 `ScratchSize`，NVIDIA 要到加载后。这个差别对 autotune 有什么实际影响？

   <details markdown="1"><summary>答案</summary>
   autotune 要在很多组配置里挑，寄存器溢出的配置通常不值得跑。

   - **AMD**：编译完解析 `k.asm["amdgcn"]` 里的 `; ScratchSize`、`; NumVgprs`、`; Occupancy`，就能淘汰这些配置。不用加载，不用 GPU，可以在 CPU 机器上批量做。
   - **NVIDIA**：PTX 里没有寄存器数，要把 cubin 加载进驱动查 `n_regs`、`n_spills`，需要 GPU 在场；或者看 `ptxas -v` 的日志（设 `TRITON_DUMP_PTXAS_LOG`）。

   另外，AMD 的数字对应最终的机器码，因为后面只剩汇编和链接，不会再改指令。
   </details>

4. 同一个 matmul，`sm_80` 上 `num_stages = 3` 用 32 KB shared memory，gfx942 上 `num_stages = 2` 用 16 KB LDS。把 gfx942 也设成 3，LDS 是多少？block pingpong 还会生效吗？

   <details markdown="1"><summary>答案</summary>
   gfx942 不用 async copy，缓冲数是 `max(1, 2 − 0) = 2`，LDS = 2 × (8 + 8) = **32 KB**，和 `sm_80` 相同。

   pingpong 的一簇方案按 `num_stages = 2` 设计：它从 `local_load` 经过 `memdesc_index` 找到对应的 `local_store` 和 load，源码注释把「两级」写成前提。`num_warps = 4` 时代码并不检查级数，所以不能只凭默认值下结论：改成 3 之后要看 IR 里还有没有 `rocdl.s.setprio`、两簇排得对不对，并实测速度。
   </details>

[^q0]: MFMA 要每个 lane 给出 4 个沿 k 连续、n 相同的 bf16。A 是 `[m, k]`，显存里沿 k 连续，读上来就合适。B 是 `[k, n]`，显存里沿 n 连续，寄存器里相邻两个元素 n 不同；直接按 k 连续的次序写 LDS，每次只能写 2 字节。每个 lane 手上正好有同一列的两行，先在寄存器里配成 32 位一对，再写进去，读的时候一条 `ds_read_b64` 就拿到 4 个。NVIDIA 的 `ldmatrix` 能在读的时候转置，所以不需要这一步。详见[第四章](#四b-操作数的路)。

[^q1]: 下一轮的数据从显存取来，先停在寄存器里，不碰 LDS。循环体里的次序是：先把本轮的 A、B 从 LDS 读进寄存器，算完矩阵乘，经过一次 `s_barrier` 确认 4 个 wave 都读完了，再把下一轮的写进同一份缓冲。如果由硬件直接写进 LDS（gfx950 的 async copy，或 NVIDIA 的 `cp.async`），写入的时刻不受控制，就要多一份缓冲。详见[第五章](#五amd-的流水器)。
