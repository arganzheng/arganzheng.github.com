---
layout: post
series: ml-compilers
title: "ML 编译器内部（11）：Triton 编译器（七）——从 TritonGPU 到 LLVM：块级 op 怎样变成每线程指令"
subtitle: "The Triton Compiler VII: From TritonGPU to LLVM, How a Block-Level Op Becomes Per-Thread Instructions"
tags: [Compiler, MLIR, LLVM, Triton, GPU, CUDA, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-27
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 Triton v3.8.0（2026-08-28）发布于本文日期之后。

TTGIR 的每个 op 作用在一整块数据上：`tt.load` 取一个 `[128, 32]` 的张量，`tt.dot` 乘两个矩阵，`tt.reduce` 规约一整行。LLVM IR 里没有张量，只有一个线程要执行的标量和短向量指令。从前者到后者，是 Triton 编译器里代码最多的一步，`lib/Conversion/TritonGPUToLLVM/` 与 `third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/` 合计近两万行。前几篇算出来的 layout 在这一步用掉：layout 说线程 t 的第 r 个元素是 `A[i, j]`，这一步就要算出 i、j，算出地址，再选一条指令。

光把每个 op 换成指令还不够。线程之间经过 shared memory 交换数据，写和读之间必须有 barrier；TTGIR 里却一个 barrier 都没写。

总纲对这一篇提出的核心问题是：

> **TTGIR 里没有一处写 `bar.sync`，生成的 PTX 里却有将近十个。每一个是哪个分析、根据什么信息插进去的？[^q0] 一个 `tt.reduce` 沿 axis=1 规约 `[128, 64]` 的张量，下降后哪一部分是寄存器内加法、哪一部分是 `shfl.sync`、哪一部分要经过 shared memory——这由什么决定？[^q1]**

## 一、总览

本文按**一个元素走过的路**组织：先看 `A[11, 13]` 从 global memory 走到 Tensor Core 一共几站；再讲 layout 怎样变成地址算术；然后逐个 op 看它变成什么指令，次序是数据从不动、到跨 lane、到跨 warp；最后讲两个不属于任何 op 的分析，一个给 shared memory 分地址，一个插 barrier。这两个分析在 pass 次序里排在逐 op 转换之前，放到最后讲，是因为它们的输入就是各个 op 对 shared memory 的读写。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：本篇主线：先看一个元素从 global memory 走到 Tensor Core，再讲类型与下标，然后逐个 op 下降，最后是分地址和插 barrier
flowchart TB
    C2["<b>一个元素要走的路（第二章）</b><br/>• T45 搬来 A[11, 13]，T14 和 T46 用它<br/>• 四站：global、T45、shared、T14 与 T46<br/>• 每一站对应 LLVM IR 的一段"]
    subgraph GF["layout 消失，变成每个线程自己的地址算术（第三、四章）"]
        direction TB
        C3["<b>类型转换（第三章）</b><br/>• 张量变成本线程持有的那几个数<br/>• memdesc 变成基址加偏移<br/>• 函数多出两个 scratch 指针"]
        C4["<b>公共机制（第四章）</b><br/>• 下标 = 值为 1 的各位的基向量异或<br/>• 寄存器那几位在编译期就算完<br/>• 指令用内联 PTX 拼出来"]
        C3 -->|"第 5 个数是张量的哪个元素"| C4
    end
    subgraph GO["每个 op 变成什么指令：数据跨得越远越贵（第五至八章）"]
        direction TB
        C5["<b>load / store（第五章）</b><br/>• 每 vec 个元素一条带谓词的访存<br/>• 流水化之后换成 cp.async，不进寄存器"]
        C6["<b>local_load 与 dot（第六章）</b><br/>• ldmatrix 按同一套 swizzle 读回来<br/>• 循环体里每个线程发 64 条 mma.sync"]
        C7["<b>convert_layout（第七章）</b><br/>• 只动寄存器：零指令<br/>• 只跨 lane：shfl<br/>• 跨 warp：过 shared memory，分轮搬"]
        C8["<b>reduce（第八章）</b><br/>• 线程内相加，warp 内 shfl<br/>• 跨 warp：先过一次 shared memory，再 shfl"]
        C5 -->|"数据到了 shared memory，喂给 Tensor Core"| C6
        C6 -->|"累加器的 layout 不适合 store"| C7
        C7 -->|"跨 warp 规约也要走这条路"| C8
    end
    subgraph GA["不属于任何 op，却决定结果对不对（第九、十章）"]
        direction TB
        C9["<b>AllocateSharedMemory（第九章）</b><br/>• 不同时活跃的缓冲共用地址<br/>• 三块共 48 KB，只占 32 KB"]
        C10["<b>Membar（第十章）</b><br/>• 读写区间相交就插 barrier<br/>• cp.async 只等到自己那份，wait 之后也插<br/>• matmul 9 个：6 个它插，3 个 convert_layout 自己发"]
        C9 -->|"有了地址，才知道谁和谁重叠"| C10
    end
    C2 -->|"第一站：线程手里的数是什么类型"| C3
    C4 -->|"会算下标了，去拼每条指令的地址"| C5
    C8 -->|"这些 shared memory 由谁分配"| C9
    classDef run fill:#f3e5f5,stroke:#7b1fa2,color:#222;
    classDef gf fill:#e3f2fd,stroke:#1565c0,color:#222;
    classDef go fill:#e8f5e9,stroke:#2e7d32,color:#222;
    classDef ga fill:#fff3e0,stroke:#ef6c00,color:#222;
    class C2 run;
    class C3,C4 gf;
    class C5,C6,C7,C8 go;
    class C9,C10 ga;
```

**说明**：

- **一个元素要走的路**：搬它的线程和用它的线程不是同一个，barrier 的必要性就在这里（[第二章](#二一个元素要走的路)）。
- **类型转换**：张量、`memdesc`、token 各变成什么（[第三章](#三类型转换)）。
- **公共机制**：第 r 个元素的下标怎样算，内联 PTX 怎样拼（[第四章](#四公共机制)）。
- **`load` / `store`**：一条指令管几个元素，谓词怎样加，`cp.async` 的两个地址各是多少（[第五章](#五load--store)）。
- **`local_load` 与 `dot`**：`ldmatrix` 的地址从哪来，64 条 `mma.sync` 从哪来（[第六章](#六local_load-与-dot)）。
- **`convert_layout`**：三条路，跨 warp 的那条要分轮（[第七章](#七convert_layout)）。
- **`reduce`**：核心问题第二问，规约维落在 layout 的哪些位，就由哪一级来做（[第八章](#八reduce)）。
- **`AllocateSharedMemory`**：给每块缓冲一个偏移（[第九章](#九allocatesharedmemory)）。
- **`Membar`**：核心问题第一问，9 个 barrier 逐个对上来源（[第十章](#十membar)）。

全文跟着 A 的一个元素 `A[11, 13]`。例子还是[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)里的 matmul：分块 `[128, 128, 32]`，bf16，4 个 warp，看第一块、第一个迭代，A 每行存 512 个元素：

| 在哪 | 位置 | 怎么算 | 在哪一章 |
|---|---|---|---|
| global memory | 第 11290 字节 | (11 × 512 + 13) × 2 | 五 |
| 归谁搬 | T45 的第 5 个元素 | 六个基向量异或 | 三、四 |
| shared memory | 第 714 字节 | 第 11 行，第 0 组，组内第 5 个 | 五、六 |
| 归谁用 | T14 和 T46 的第 7 个槽位 | 两个 warp 各要一份 | 六、十 |

Table: `A[11, 13]` 走过的四站

T45 是第 45 号线程，线程号 = warp × 32 + lane，都从 0 数起。`load` / `store`、`reduce`、`convert_layout` 在 `A[11, 13]` 的路上看不全，各自另带一个小例子。

这一步对应编译流水线里的 `make_llir`。pass 的次序是先做准备，再做主体 `TritonGPUToLLVM`，最后收尾：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：make_llir 的 pass 顺序：scf → cf、AllocateSharedMemory 等准备，TritonGPUToLLVM 主体（Membar 分析 + Dialect Conversion），再几步收尾
flowchart TB
    a["<b>准备</b><br/>• combine_tensor_select_and_if<br/>• allocate_warp_groups"]
    b["<b>scf → cf</b><br/>• 结构化控制流拆成 Block 与跳转"]
    c["<b>AllocateSharedMemory</b><br/>• 每个 memdesc、每块 scratch 一个偏移<br/>• ttg.shared = 总大小"]
    d["<b>Hopper / Blackwell 专用</b><br/>• proxy_fence_insertion<br/>• tmem_barrier_insertion"]
    subgraph main["TritonGPUToLLVM（add_to_llvmir）"]
        direction TB
        m0["<b>Membar 分析</b><br/>• 按 shared memory 的读写区间插 barrier"]
        m1["<b>Dialect Conversion</b><br/>• TypeConverter<br/>• 几十个 ConvertOpToLLVMPattern"]
        m0 --> m1
    end
    e["<b>收尾</b><br/>• canonicalize_llvm_ir、cse<br/>• warp_specialize_to_llvm、nvgpu_to_llvm<br/>• nvvm → llvm、di_scope"]
    f["<b>llvm.to_module</b><br/>• 产物是 LLVM IR，交给 LLVM 的 O3 和 NVPTX 后端"]
    a --> b --> c --> d --> main --> e --> f

    classDef hot fill:#fdf1d6,stroke:#b9770e
    class c,m0,m1 hot
```

Dialect Conversion 的框架在[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)，LLVM IR 之后的三步在[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一个元素要走的路 | 四站<br/>LLVM IR 的分段目录<br/>指令怎样数 |
| 三 | 类型转换 | 张量 → `!llvm.struct<(T, T, …)>`<br/>`memdesc` → `(ptr<3>, offsets…)`<br/>函数签名多出来的两个参数 |
| 四 | 公共机制 | `emitIndices` / `applyLinearLayout`：基向量 → 异或<br/>`PTXBuilder`：拼内联汇编 |
| 五 | `load` / `store` | 向量宽度、谓词、`other`<br/>`cp.async` |
| 六 | `local_load` 与 `dot` | `ldmatrix`：给地址的线程与拿数据的线程<br/>`mma.sync` 的操作数<br/>`wgmma` 与 `tcgen05` |
| 七 | `convert_layout` | 三条路<br/>过 shared memory、分两轮 |
| 八 | `reduce` | 三级，输入 1 到 1024<br/>`[128, 64]` 在三种 layout 下的指令数 |
| 九 | `AllocateSharedMemory` | 活跃区间、初始偏移、干涉图；matmul 的 32 KB |
| 十 | `Membar` | 五行序列逐行扫<br/>循环上的不动点<br/>9 个 barrier 的来源 |
| 十一 | 本文小结 |  |
| 十二 | 自测 | 5 道题 |

Table: 本文的章节安排

源码（Triton v3.8.0）：

- `lib/Conversion/TritonGPUToLLVM/`：`TypeConverter.cpp`、`Utility.cpp`、`ReduceOpToLLVM.cpp`、`ConvertLayoutOpToLLVM.cpp`、`AllocateSharedMemory.cpp`，NVIDIA 与 AMD 共用；
- `third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/`：`TritonGPUToLLVM.cpp`、`LoadStoreOpToLLVM.cpp`、`MemoryOpToLLVM.cpp`、`DotOpToLLVM/`、`PTXAsmFormat.cpp`、`TargetInfo.cpp`；
- `lib/Analysis/Allocation.cpp`、`lib/Analysis/Membar.cpp`。

文中的 LLVM IR 与 PTX 在 Linux CPU 机器上用 Triton v3.8.0 编译得到，目标是 `cuda:80`，不需要 GPU。

## 二、一个元素要走的路

### 1. 四站

`A[11, 13]` 是一个 bf16，占 2 字节。它从 global memory 出发，到 Tensor Core 的操作数为止：

![A[11, 13] 从 global memory 走到 Tensor Core 的操作数](/img/in-post/triton-compiler-lowering-tritongpu-to-llvm-four-stations.svg)

**说明**：

- **第一站，global memory**：第 11290 字节。同一行相邻的 8 个 bf16 连成 16 字节。
- **第二站，归 T45 搬**：load 的 layout 规定这 8 个元素归 T45。流水化之后数据不经过它的寄存器，它只负责发出拷贝。
- **第三站，shared memory**：T45 用一条 `cp.async` 把 16 字节放到第 704 到 719 字节。
- **第四站，寄存器**：`ldmatrix` 把这 8 个数分给 4 个线程，每个线程 2 个。第 11 行 warp 0 和 warp 1 都要，所以各有一份：`A[11, 13]` 在 T14 和 T46 手上。

搬它的是 T45，用它的是 T14 和 T46。T14 发出 `ldmatrix` 时，怎么知道 T45 已经把数放好了？它不知道，只能等一个所有线程都要到齐的 `bar.sync`。

### 2. LLVM IR 的分段

matmul 的 `.llir` 有 1950 行。按上面四站给它分段：

| 行 | 做什么 | 主要指令 |
|---|---|---|
| 14–59 | 算下标和 global 地址 | `lshr`、`and`、`or`、`getelementptr` |
| 60–126 | prologue：两个迭代的拷贝 | 16 条 `cp.async`、1 个 barrier |
| 127–303 | prologue：等第一批，读第一份操作数 | `wait_group`、barrier、8 条 `ldmatrix` |
| 304–1170 | 循环体 | 64 条 `mma.sync`、16 条 `ldmatrix`、8 条 `cp.async`、3 个 barrier |
| 1171–1449 | 等最后的拷贝，累加器 f32 → bf16 | `wait_group(0)`、1 个 barrier |
| 1450–1800 | epilogue 的 `convert_layout` | 16 条 `st.shared`、16 条 `load`、3 个 barrier |
| 1801–1880 | 写回 C | 16 条 `st.global` |

Table: matmul 的 LLVM IR 分段

barrier 一共 1 + 1 + 3 + 1 + 3 = 9 个，[第十章](#十membar)逐个说明来源。

> [!NOTE] 数指令时不要把声明也数进去
> LLVM IR 的末尾给每个 intrinsic 留了一行 `declare`。直接 `grep -c barrier` 得到 10，直接数 `ldmatrix` 得到 26，都比实际多：前者有 1 行声明，后者普通版和 `.trans` 版各 1 行。只数 `call` 行：`grep -c 'call.*barrier.cta' matmul.llir` 得 9，`grep -c 'call.*ldmatrix' matmul.llir` 得 24。
>
> 还要记得这是**静态**条数：循环体里的 64 条 `mma.sync` 每个迭代都执行一遍。

## 三、类型转换

### 1. 张量变成 struct

`TritonGPUToLLVMTypeConverter` 给每种类型登记一条规则。张量的规则最短：

```cpp title="lib/Conversion/TritonGPUToLLVM/TypeConverter.cpp，convertTritonTensorType"
  auto ctx = type.getContext();
  Type eltType = convertType(type.getElementType());
  unsigned numElementsPerThread = getTotalElemsPerThread(type);
  SmallVector<Type, 4> types(numElementsPerThread, eltType);
  return LLVM::LLVMStructType::getLiteral(ctx, types);
```

`getTotalElemsPerThread` 由 layout 算出每个线程持有几个元素，张量就变成**这么多个元素的 struct**。A 的指针张量是 `tensor<128x32x!tt.ptr<bf16>, #blocked>`，128 × 32 ÷ 128 个线程 = 32，于是变成 32 个 `!llvm.ptr<1>`。在 T45 上，这 32 个位置是：

| struct 的下标 | 0–7 | 8–15 | 16–23 | 24–31 |
|---|---|---|---|---|
| T45 持有的元素 | `A[11, 8–15]` | `A[43, 8–15]` | `A[75, 8–15]` | `A[107, 8–15]` |

Table: T45 的 struct 里 32 个位置各是 A 的哪个元素

第 5 个就是 `A[11, 13]`。128 个线程执行同一份代码，struct 的类型也相同；第 5 个是谁，由线程号决定，这张表在 IR 里是看不到的。

其他类型：

| TTGIR | LLVM | 大小 |
|---|---|---|
| `tensor<128x128xf32, #mma>` | 128 个 `float` 的 struct | 每线程 128 × 128 ÷ 128 |
| `!tt.ptr<bf16>` | `!llvm.ptr<1>` | global 地址，64 bit |
| `!ttg.async.token` | `i32` | 占位，不含信息 |

Table: 几种 TTGIR 类型变成什么

> [!NOTE] 大 struct 的 φ
> 累加器是循环携带的值，变成 struct 之后，循环头上就有一个 128 元 struct 的 φ。LLVM 的优化不擅长看穿它，[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)里提到的 `BreakStructPhiNodesPass` 把它拆成 128 个标量的 φ。

### 2. `memdesc` 变成基址加偏移

shared memory 里的缓冲不分给线程，它变成一个指针加每维一个偏移：

```cpp title="lib/Conversion/TritonGPUToLLVM/TypeConverter.cpp，convertMemDescType（摘录）"
  // Add base pointer(s)
  for (size_t i = 0; i < numBases; ++i) {
    types.push_back(ptrType);
  }

  auto rank = type.getRank();
  // offsets
  for (auto i = 0; i < rank; i++) {
    types.push_back(IntegerType::get(ctx, 32));
  }
  return LLVM::LLVMStructType::getLiteral(ctx, types);
```

`!ttg.memdesc<128x32xbf16, #shared, #smem>` 变成 `!llvm.struct<(ptr<3>, i32, i32)>`。取子块只改偏移，不改基址，也不搬数据：

| op | struct 的值 |
|---|---|
| 缓冲 0 本身 | （`@global_smem` + 0，0，0） |
| `memdesc_subslice %a[0, 16]` | （`@global_smem` + 0，0，16） |

Table: `memdesc_subslice` 只改偏移

swizzle 的参数和 shape 都不在类型里了。它们在编译期用掉，变成访问这块缓冲的每条指令前面的地址算术。Blackwell 的 Tensor Memory 是例外，只有一个地址。

### 3. 函数签名

```llvm title="matmul 的 LLVM 函数签名（换行为排版所加）"
define ptx_kernel void @matmul(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2, i32 %3, i32 %4, i32 %5, i32 %6, i32 %7, i32 %8,
                               ptr addrspace(1) readnone captures(none) %9, ptr addrspace(1) readnone captures(none) %10)
```

前 9 个是用户的参数，最后多了两个指针：

- **global scratch**：kernel 自己要用的 global memory 暂存区。例如在 kernel 里调用 `tl.make_tensor_descriptor` 建 TMA 描述符，lowering 会申请一块 `ttg.global_scratch_alloc` 来放它。
- **profile scratch**：Proton 插桩写记录的地方。

本例两个都没用到，所以标着 `readnone`。它们由 `FuncOpToLLVM` 加上，运行时的 launcher 负责传。

另外两处也和 layout 有关：

- 函数属性 `"nvvm.reqntid"="128"`：num_warps × 32，告诉 `ptxas` 一个 block 恰好 128 个线程；
- `@global_smem` 是整个 kernel **唯一**的 shared memory 符号，大小写 0，实际大小由启动时传入。每块缓冲都是它上面的一个偏移，由[第九章](#九allocatesharedmemory)的分析给出。

## 四、公共机制

### 1. `emitIndices`：第 r 个元素是谁

#### 1.1 每个 pattern 都要先问这件事

要拼出 T45 第 5 个元素的地址，先要知道它是 `A[11, 13]`。`emitIndices` 回答这个问题：给它一个 layout，它返回本线程每个元素的每一维下标，每个下标是一个 LLVM 值。

#### 1.2 按基向量异或

[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html#七linear-layout算出转换的代价)给出了规则：输入是线程号和元素号的每一个二进制位，每一位对应一个基向量（行，列）；**下标 = 值为 1 的那些位的基向量逐个异或**。A 的 load layout 有 2 个 warp 位、5 个 lane 位、5 个寄存器位。代入 T45、第 5 个：

![线程号和元素号怎样算出下标](/img/in-post/triton-compiler-lowering-tritongpu-to-llvm-basis-xor.svg)

代码里就是这个乘法。`x` 是把 lane、warp 的各位拼成一个数，`matrixVectorProd` 按基向量异或：

```cpp title="lib/Conversion/TritonGPUToLLVM/Utility.cpp，applyLinearLayout（摘录）"
  for (auto &[outDimName, outIdx] : outIndices) {
    // Apply flattened sublayout for this output
    auto matrix = layout.sublayout(inDimNames, outDimName).flattenIns();
    auto out = triton::gpu::matrixVectorProd(b, matrix, x);
    outIdx = b.xor_(outIdx, out);
  }
```

#### 1.3 哪些在编译期就算完

元素号 r 是常量，线程号是运行时才有的值，`applyLinearLayout` 把两者分开：

- **寄存器位**：(0, 1) ⊕ (0, 4) = (0, 5)，编译时直接算出，写成常量；
- **lane 位、warp 位**：来自 `tid.x`，生成移位和与运算。

32 个元素的后一半算式完全相同，所以只算一次基址，再对 32 个 r 各异或一个常量。

> [!NOTE] 复制的元素只处理一份
> layout 里有些输入位的基向量是 (0, 0)，说明这一位不影响下标，同一个元素被存了几份。`getFreeVariableMasks` 找出这些位。`load` 遇到这样的寄存器，直接引用第一份的结果，不再发一条指令。

#### 1.4 对上 LLVM IR

```llvm title="matmul 的 LLVM IR，A 的行号与列号"
%14 = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
%15 = lshr i32 %14, 2
%16 = and i32 %15, 31
%43 = and i32 %14, 3
%44 = shl nuw nsw i32 %43, 3
```

图里 7 个基向量的异或，在这里只剩四条运算：

- **行号** `%16`：lane 的第 2、3、4 位和 warp 的两位，基向量正好是 1、2、4、8、16，也就是 `tid` 的第 2 到 6 位原样搬过来。所以是右移 2 位，留 5 位：`45 >> 2` = 11。
- **列号的起点** `%44`：lane 的第 0、1 位对应 8 和 16，即 `tid` 的低两位乘 8：(45 & 3) × 8 = 8。再加元素号的 5，得 13。

同一段里还有 `and i32 %14, 112`，取的是 `tid` 的第 4 到 6 位。它算的是 B 和 C 那种 `#blocked<{[1, 8], [2, 16], [4, 1]}>` 的行号，和 A 无关。

这几步不需要 GPU，用 Python 就能核对。把两个 layout 的基向量表写下来，枚举 128 个线程，看 `A[11, 13]` 归谁搬、归谁用：

```python title="枚举全部线程和槽位"
# 每个输入位的基向量 (行, 列)，低位在前
LOAD = {"reg":  [(0,1), (0,2), (0,4), (32,0), (64,0)],
        "lane": [(0,8), (0,16), (1,0), (2,0), (4,0)], "warp": [(8,0), (16,0)]}
DOT  = {"reg":  [(0,1), (8,0), (0,8), (0,16), (32,0), (64,0)],
        "lane": [(0,2), (0,4), (1,0), (2,0), (4,0)], "warp": [(0,0), (16,0)]}

def apply(layout, r, tid):
    row = col = 0
    for dim, value in (("reg", r), ("lane", tid & 31), ("warp", tid >> 5)):
        for i, (a, b) in enumerate(layout[dim]):
            if value >> i & 1:          # 这一位是 1，就异或上它的基向量
                row ^= a; col ^= b
    return row, col

def holders(layout, element):
    regs = 1 << len(layout["reg"])
    return [f"T{t}:{r}" for t in range(128) for r in range(regs) if apply(layout, r, t) == element]

def smem_byte(row, col):                # #swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4}>
    return (row * 32 + (col ^ 8 * (row // 2 % 4))) * 2

assert len({apply(LOAD, r, t) for r in range(32) for t in range(128)}) == 128 * 32
print("搬", holders(LOAD, (11, 13)), "用", holders(DOT, (11, 13)))
print("global", (11 * 512 + 13) * 2, "shared", smem_byte(11, 13))
```

```text title="输出"
搬 ['T45:5'] 用 ['T14:7', 'T46:7']
global 11290 shared 714
```

`DOT` 的第一个 warp 基向量是 (0, 0)，所以每个元素都有两个线程要用。`assert` 确认 load 的 layout 让 4096 个元素各归一处，不重不漏。

### 2. `PTXBuilder`：拼内联汇编

[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)里说过，Triton 的 GPU 指令大多是内联 PTX。`PTXAsmFormat.cpp` 提供一个小工具来拼它们。`load` 的 pattern 这样用：

```cpp title="LoadStoreOpToLLVM.cpp，LoadOpConversion（摘录）"
      auto *addrOpr =
          ptxBuilder.newAddrOperand(ptrElems[vecStart], "l", in_off);
      ...
      auto &ld = ptxBuilder.create("ld")
                     ->o("volatile", op.getIsVolatile())
                     .global()
      ...
                     .v(nWords)
                     .b(width);
      ...
        ld(dstsOpr, addrOpr).maybePredicate(pred, "b");
      ...
      Value ret = ptxBuilder.launch(rewriter, loc, retTy);
```

`create` 起一条指令，`.global()`、`.v(4)`、`.b(32)` 依次在指令名后面加 `.global.v4.b32`，`maybePredicate` 在前面加 `@$5`，`launch` 生成一个 `llvm.inline_asm`。操作数编号 `$0`、`$1` 由它统一分配，每个操作数带一个**约束字母**，告诉 LLVM 要给它哪种寄存器：

| 约束 | 含义 | 例子 |
|---|---|---|
| `r` / `l` | 32 位 / 64 位整数寄存器 | shared 地址用 `r`，global 地址用 `l` |
| `f` | f32 寄存器 | `mma.sync` 的累加器 |
| `b` | 谓词寄存器 | `@$5` |
| `=r`、`=f` | 前面加 `=` 表示输出 | `ld` 的目标 |
| `0`、`1`… | 与第 0、1 个操作数用同一个寄存器 | 累加器就地更新 |

Table: 内联汇编的约束字母

> [!NOTE] TargetInfo：两个后端共用一份 pattern
> `reduce`、`convert_layout` 的 pattern 放在 `lib/Conversion/TritonGPUToLLVM/`，NVIDIA 和 AMD 共用。遇到和硬件有关的动作，它们不直接写指令，而是调 `TargetInfoBase` 的接口：`shuffleXor`、`barrier`、`loadDShared`、`storeDShared`、`programId`、`warpReduce`。NVIDIA 的实现发 `shfl.sync`，AMD 的实现发自己的跨 lane 指令，见[《AMD 后端》](/triton-compiler-amd-backend-one-matmul-on-gfx942.html)。`load`、`dot` 的指令差别太大，两边各写一份。

## 五、`load` / `store`

### 1. `load`：一条指令管几个元素

流水化之后 matmul 里没有普通的 `load` 了，这一节换一个最短的 kernel：

```python title="add_kernel"
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offset = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask)
    y = tl.load(y_ptr + offset, mask)
    tl.store(out_ptr + offset, x + y, mask)
```

`BLOCK_SIZE = 1024`，f32，4 个 warp，`n_elements` 是 16 的倍数。layout 是 `#blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>`，每个线程 1024 ÷ 128 = 8 个元素，分成两段，每段 4 个连续。

#### 1.1 四个上限取最小

一条指令能取几个元素，由四个数里最小的决定：

| 上限 | 从哪来 | 这里的值 |
|---|---|---|
| 128 ÷ 元素位宽 | 一条 `ld.global` 最多 128 bit | 128 ÷ 32 = 4 |
| 每线程的连续长度 | layout 的 `sizePerThread` | 4 |
| 地址的对齐 | [《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)推出的 divisibility | 16 字节，4 个元素 |
| mask 的 constancy | AxisInfo：mask 连着几个元素不变 | 16 |

Table: 向量宽度的四个上限

最小的是 4，所以 `vec = 4`。每 4 个元素发一条 `ld.global.v4.b32`，用第一个元素的 mask 作谓词：

```cpp title="LoadStoreOpToLLVM.cpp，LoadOpConversion（摘录）"
    unsigned vec = getVectorSize(ptr);
    ...
      vec = std::min<size_t>(vec, getMaskAlignment(mask));
    ...
    for (size_t vecStart = 0; vecStart < numElems; vecStart += vec) {
      ...
      Value pred = mask ? maskElems[vecStart] : Value{};
```

8 个元素两条 `load`，编译出来的 PTX 是：

```text title="add_kernel 的 PTX（只留访存与谓词）"
	setp.lt.s32 	%p1, %r31, %r27;
	setp.lt.s32 	%p2, %r32, %r27;
	@%p1 ld.global.v4.b32 { %r1, %r2, %r3, %r4 }, [ %rd1 + 0 ];
	@%p2 ld.global.v4.b32 { %r5, %r6, %r7, %r8 }, [ %rd2 + 0 ];
	...
	@%p1 st.global.v4.b32 [ %rd5 + 0 ], { %r17, %r18, %r19, %r20 };
	@%p2 st.global.v4.b32 [ %rd6 + 0 ], { %r21, %r22, %r23, %r24 };
```

两个谓词各管一段。mask 本来每 16 个元素才变一次，这里每 4 个就换一个谓词，是因为一条指令只取 4 个。

#### 1.2 谓词为假时，寄存器里是什么

谓词为假，`ld` 不执行，目标寄存器保持原来的内容。所以每条带谓词的 `load` 前面先用 `mov` 放好默认值：

```llvm title="add_kernel 的一条 load"
%20 = tail call { i32, i32, i32, i32 } asm sideeffect "mov.u32 $0, 0x0;\0A\09mov.u32 $1, 0x0;\0A\09mov.u32 $2, 0x0;\0A\09mov.u32 $3, 0x0;\0A\09@$5 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $4 + 0 ];", "=r,=r,=r,=r,l,b"(ptr addrspace(1) %17, i1 %14)
```

写了 `other`，默认值就是 `other`；没写，v3.8.0 的实现放 0。但 `tl.load` 的文档把这种情况写作未定义，代码里需要 0 时应当显式写 `other=0`。

`store` 是对称的：`@p st.global.v4.b32 [addr], {…}`，谓词为假就不写，不需要默认值。缓存提示 `.ca`、`.cg`、`L1::evict_last` 也是拼在指令名后面的字段。原子操作走另一个 builder（`AtomicPTXBuilder`）。

#### 1.3 `n` 不是 16 的倍数

同一段 Python，只把 `n_elements` 从 16 的倍数换成 98433（`BLOCK_SIZE` 取 512，每线程 4 个元素），mask 的 constancy 从 16 变成 1。四个上限的最小值跟着变成 1：

```text title="n_elements = 98433 时 x 的 load"
	@%p1 ld.global.b32 { %r1 }, [ %rd1 + 0 ];
	@%p2 ld.global.b32 { %r2 }, [ %rd2 + 0 ];
	@%p3 ld.global.b32 { %r3 }, [ %rd3 + 0 ];
	@%p4 ld.global.b32 { %r4 }, [ %rd4 + 0 ];
```

原来一条 128 bit 的 `load`，现在是 4 条 32 bit 的，各带一个谓词。地址仍然连续，拆开它的只是 mask。

### 2. 流水化之后：`cp.async`

#### 2.1 T45 发出的那一条

matmul 里的 `tt.load` 在[《软件流水》](/triton-compiler-software-pipelining.html)之后变成 `async_copy_global_to_local`，每个线程每 8 个 bf16 发一条：

```llvm title="matmul 的第一条 cp.async 和它的目的地址"
%69 = shl nuw nsw i32 %14, 4
%70 = and i32 %69, 2032
%71 = and i32 %14, 24
%72 = shl nuw nsw i32 %71, 1
%73 = xor i32 %70, %72
%74 = getelementptr inbounds nuw i8, ptr addrspace(3) @global_smem, i32 %73
%75 = select i1 %68, i32 16, i32 0
tail call void asm sideeffect "cp.async.cg.shared.global [ $0 + 0 ], [ $1 + 0 ], 0x10, $2;", "r,l,r"(ptr addrspace(3) %74, ptr addrspace(1) %46, i32 %75)
```

三个操作数是目的地址、源地址、源字节数。在 T45 上：

- **源地址** `%46`：`A[11, 8]` 的地址，(11 × 512 + 8) × 2 = 11280。一条搬 16 字节，到 11295 为止，第 10、11 字节就是 `A[11, 13]`。
- **目的地址** `%73`：先算不做 swizzle 的位置，45 × 16 = 720；再异或 (45 & 24) × 2 = 16，得 **704**。这个异或就是 `#swizzled_shared` 的那一步。`A[11, 13]` 落在 704 + 10 = 714。
- **源字节数** `%75`：mask 为真是 16，为假是 0。目的端总是写满 16 字节，缺的部分硬件补 0，所以 `other = 0` 不需要额外指令。

![shared memory 里第 8 到 11 行的样子](/img/in-post/triton-compiler-lowering-tritongpu-to-llvm-swizzle-rows.svg)

swizzle 的三个参数怎样定，见[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html#六shared-memory-的-layout)。

#### 2.2 24 条从哪来

A 每线程 32 个元素，4 条；B 也是 32 个，4 条。一次 `load` 就是 8 条：

- prologue 提前发两个迭代的拷贝，2 × 8 = 16 条；
- 循环体每个迭代发一次，8 条。

T45 的另外 3 条搬 `A[43, 8–15]`、`A[75, 8–15]`、`A[107, 8–15]`，目的地址依次加 2048 字节，也就是 32 行。`async_commit_group` 和 `async_wait` 各变成一个 intrinsic：`cp.async.commit.group` 和 `cp.async.wait.group`。

## 六、`local_load` 与 `dot`

### 1. `ldmatrix`：从 shared memory 到操作数

#### 1.1 给地址的线程，不是拿数据的线程

T14 要 `A[11, 12]` 和 `A[11, 13]`，它们在第 712 到 715 字节。T14 自己并不去读这个地址。`ldmatrix.x4` 是整个 warp 一起执行的指令：每个 lane 给出**一行** 16 字节的地址，硬件把读到的 8 个数按 fragment 的次序重新分给各个 lane。

![ldmatrix 里给地址的线程和拿数据的线程不同](/img/in-post/triton-compiler-lowering-tritongpu-to-llvm-ldmatrix-row.svg)

**说明**：

- 32 个 lane 给 32 行地址，每 8 行是一个 8 × 8 的小矩阵，一共 4 个，从 0 编号。lane 24 到 31 负责第 3 个小矩阵，它的第 3 行是 `A[11, 8–15]`，所以 704 由 lane 27 给出：warp 0 是 T27，warp 1 是 T59。
- 每个小矩阵的第 i 行，分给 lane 4i 到 4i + 3，每个 lane 2 个数，装成一个 i32。第 3 行分给 lane 12 到 15，lane 14 拿到第 4、5 个，即列 12、13。
- 4 个小矩阵对应每个 lane 的 4 个结果。第 3 个小矩阵放进第 3 个 i32，就是槽位 6 和 7。

所以 `A[11, 13]` 在 T14 的第 7 个槽位，和 `#dot_op` 的基向量表给出的一致。

#### 1.2 地址怎样算出来

`#dot_op` 说寄存器和 lane 对应哪个下标，`#swizzled_shared` 说偏移对应哪个下标。把后者求逆，两个复合起来，就是从线程、寄存器直接到偏移的一张表：

```cpp title="third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/MemoryOpToLLVM.cpp，lowerLdStMatrix（摘录）"
  auto memLayout = toLinearLayout(memDescType);
  auto cvt = regLayout.invertAndCompose(memLayout);
```

再从这张表里除掉 `ldmatrix` 硬件自己做的那部分重排，剩下的按[第四章](#四公共机制)的办法展开成移位和异或。结果是：

```llvm title="prologue 里 A 的第一条 ldmatrix 和它的地址"
%109 = shl nuw nsw i32 %22, 6
%110 = shl nuw nsw i32 %14, 3
%111 = and i32 %110, 48
%112 = and i32 %14, 16
%113 = and i32 %14, 64
%114 = shl nuw nsw i32 %113, 4
%115 = or disjoint i32 %109, %111
%116 = xor i32 %115, %112
%117 = or disjoint i32 %116, %114
%118 = getelementptr inbounds nuw i8, ptr addrspace(3) @global_smem, i32 %117
%119 = tail call { i32, i32, i32, i32 } @llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4.b16.p3(ptr addrspace(3) %118)
```

`%14` 是 `tid`，`%22` 是 `tid & 15`。代入 T27：`%22` = 11，11 × 64 = 704；(27 × 8) & 48 = 16；27 & 16 = 16；(704 + 16) ⊕ 16 = **704**。写的时候异或过 16，读的时候按同一张表再异或一次，正好落在 T45 写的那 16 字节上。swizzle 不需要两边约定什么，只要用同一个 shared layout。

A 在 `ldmatrix` 上是 8 × 8 一块一块地读。这一次只读前 16 列（K 的前一半），每个 warp 是 64 × 16 = 1024 个元素，一条 `x4` 装 256 个，所以是 4 条。A 有三处 `local_load`：prologue 预取、循环体里剩下的一半、循环体里给下一个迭代的预取，3 × 4 = 12 条。B 同样 12 条，共 24 条。

#### 1.3 `.trans` 省掉一次转置

B 在 shared memory 里按 `[K, N]` 行优先存放，`mma` 却要它沿 K 连续。`ldmatrix` 有一个 `.trans` 版本，硬件分发时顺手把每个 8 × 8 小矩阵转置。`lowerLdStMatrix` 先按不转置试一次，配不上再按转置试：

```cpp title="MemoryOpToLLVM.cpp，lowerLdStMatrix（摘录）"
  for (bool transpose : {false, true}) {
    auto result = LLVM::NVIDIA::lowerLdStMatrix(
        loc, cvt, transpose, vals, smemBase, affineOffset, maskSpanAffineOffset,
        llvmElemTy, rewriter, targetInfo);
    if (succeeded(result)) {
      return result;
    }
  }
```

A 配上第一种，B 配上第二种，两边各 12 条。[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)里 `OptimizeDotOperands` 把用户写的转置并进 shared memory 的读写，最后也落在这个分支上。

### 2. `mma.sync`：把 struct 里的数挑出来

#### 2.1 一条指令的操作数

```llvm title="循环体里的一条 mma.sync"
%562 = tail call { float, float, float, float } asm sideeffect
  "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 { $0, $1, $2, $3 }, { $8, $9, $10, $11 }, { $12, $13 }, { $4, $5, $6, $7 };",
  "=f,=f,=f,=f,0,1,2,3,r,r,r,r,r,r"(float %284, float %285, float %286, float %287, i32 %468, i32 %471, i32 %474, i32 %477, i32 %516, i32 %519)
```

| 操作数 | 约束 | 装什么 |
|---|---|---|
| `$0`–`$3` | `=f` | 结果 D：本线程的 4 个 f32 |
| `$4`–`$7` | `0`–`3` | 累加器 C：和 D 用同一组寄存器，就地累加 |
| `$8`–`$11` | `r` | A：4 个 i32，每个装两个 bf16 |
| `$12`、`$13` | `r` | B：2 个 i32，每个装两个 bf16 |

Table: 一条 `m16n8k16` 的操作数

两个 bf16 装一个 i32，就是 `#dot_op` 里 `kWidth = 2` 的来历。`A[11, 12]` 和 `A[11, 13]` 是 T14 的槽位 6、7，装在 A 的 4 个 i32 的最后一个里，也就是 `ldmatrix` 返回的最后一个结果，中间不需要重排。

`DotOpToLLVM/MMAv2.cpp` 自己不算下标。它按 (m, n, k) 三重循环，从 struct 里依次取出下一组元素、打包、发指令。哪个元素在哪个槽位，`#dot_op` 和 `#mma` 两个 layout 已经排好了。

#### 2.2 64 条从哪来

一个 `[128, 128]` 的 C 按 2 × 2 分给 4 个 warp，每个 warp 是 64 × 64。一条 `m16n8k16` 算 16 × 8 的一块、吃掉 16 个 K：

- 64 ÷ 16 = 4，64 ÷ 8 = 8，32 ÷ 16 = 2；
- 4 × 8 × 2 = **64** 条，正好是循环体里数到的条数。

[《软件流水》](/triton-compiler-software-pipelining.html)里 `Prefetch` 把 K 切成两半，所以这 64 条来自两个 `tt.dot`，各 32 条。

### 3. `wgmma` 与 `tcgen05`

Hopper 和 Blackwell 的 Tensor Core 直接从 shared memory 取操作数，不再需要 `ldmatrix`。下降时要拼的不是一组寄存器，而是一个 64 bit 的**矩阵描述符**，里面编码了基址、跨度和 swizzle 模式：

| | `wgmma`（Hopper） | `tcgen05`（Blackwell） |
|---|---|---|
| TTGIR | `ttng.warp_group_dot` | `ttng.tc_gen5_mma` |
| lowering | `DotOpToLLVM/WGMMA.cpp` | `DotOpToLLVM/MMAv5.cpp` |
| A、B | A 可以在寄存器或 shared memory，B 在 shared memory | shared memory，都用描述符 |
| 累加器 | 寄存器，`m64n128` 时每线程 64 个 f32 | Tensor Memory，指令里是它的地址 |
| 谁发出 | 一个 warp group（4 个 warp）一起 | `elect.sync` 选出的一个线程 |
| 怎样等 | `wgmma.wait_group` | mbarrier |

Table: 两代异步 Tensor Core 指令的操作数

为什么这样设计、怎样同步，见[《异步硬件路径》](/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html)。

## 七、`convert_layout`

### 1. 三条路怎么选

[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html#6-转换代价的判定)讲过判定的办法：把源 layout 和目标 layout 复合成「目标位置 → 源位置」的映射，去掉不变的部分，看剩下的映射涉及哪些输入维。`ConvertLayoutOpConversion` 按这个结果分派：

| 剩下的映射涉及 | 走哪条路 | 生成什么 |
|---|---|---|
| 什么都不剩 | 直接用源值 | 零指令 |
| 只有寄存器 | `transferWithinThread` | 换一下 struct 里的次序，零指令 |
| 有 lane，没有 warp | `transferWithinWarp`；代价太高时退到下一行 | 几条 `shfl.sync` 加选择 |
| 有 warp | `transferSwizzlingLocalMem` | 写 shared memory、barrier、读回 |

Table: `convert_layout` 的下降路径

第二行为什么是零指令：新 struct 的第 r 个元素就是旧 struct 的第 σ(r) 个，σ 在编译期已知，生成的 `extractvalue` / `insertvalue` 会被 LLVM 全部折掉。

### 2. 只跨 lane

32 个 lane，64 个元素。源 layout 每次给一个线程 1 个元素，绕两圈；目标 layout 每次给 2 个：

| 元素 | 转换前 | 转换后 |
|---|---|---|
| 4 | T4:0 | T2:0 |
| 5 | T5:0 | T2:1 |
| 36 | T4:1 | T18:0 |
| 37 | T5:1 | T18:1 |

Table: warp 内的一次 layout 转换

T2 要的两个数在 T4 和 T5 手上，都在同一个 warp 里，用 `shfl.sync` 就能取到。`getWarpLayoutConvertDecomposition` 把整个置换拆成三步：线程内的重排、整个 lane 编号的置换、一位 lane 和一位寄存器的对换。需要对换的位少于两对时走 `shfl`；两对以上，`shfl` 加选择的条数涨得快，不如过一次 shared memory。

### 3. 过 shared memory

matmul 的 epilogue 就是第三条路。累加器在 `#mma` 里，`store` 要每线程连续 8 列。[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)跟过其中一个元素：`C[10, 17]` 从 T8 的槽位 7 换到 T34 的槽位 9，从 warp 0 到了 warp 1。

线程不能直接把数交给另一个 warp，所以分三步：

1. 每个线程把自己的元素写进 shared memory 的一块 scratch；
2. `bar.sync`，等 128 个线程都写完；
3. 每个线程按目标 layout 读回自己要的元素。

写和读都用 16 字节的指令，一条搬 8 个 bf16。这要求一条指令里的 8 个数，在写的一侧都归同一个线程，在读的一侧也都归同一个线程。`optimalSwizzlingLdSt` 选出的中间布局，是让 T8 把这 8 个数放在一起：

```text title="scratch 第 160–175 字节里的 8 个数"
C[2, 16]  C[2, 17]  C[10, 16]  C[10, 17]  C[34, 16]  C[34, 17]  C[42, 16]  C[42, 17]
```

它们在 T8 的槽位是 4 到 7 和 36 到 39，在 T34 的槽位是 0、1、8、9、32、33、40、41。中间布局既不是行优先也不是列优先，只要两边都能整条读写就行。它还要让同一个 warp 的 32 个请求均匀落在各个 bank 上：第一条 `st` 的 32 个地址，按 128 字节一圈分成 8 段，每段恰好 4 个，读的一侧也是这样。

### 4. 为什么分两轮

`[128, 128]` 个 bf16 一共 32 KB，scratch 却只有 16 KB。

- 源 layout 里「行 +64」由寄存器位管，目标 layout 里也由寄存器位管。也就是说，第 r 行和第 r + 64 行在写的一侧归同一个线程，在读的一侧也归同一个线程。
- 所以这一位可以拆开：先搬第 0 到 63 行，再用**同一块地址**搬第 64 到 127 行。
- 每轮 64 × 128 × 2 = 16 KB。

![epilogue 的 convert_layout 分两轮过 shared memory](/img/in-post/triton-compiler-lowering-tritongpu-to-llvm-epilogue-rounds.svg)

代码是一个循环，`emitBarrier` 出现在两处：

```cpp title="ConvertLayoutOpToLLVM.cpp，transferSwizzlingLocalMemImpl（摘录）"
    for (int i = 0; i < nReps; ++i) {
      if (i > 0)
        emitBarrier();
      ...
      // Store
      lowerLdStShared(loc, ctx, storeCvt, tileInVals, llvmElemTy, smemBase,
      ...
      emitBarrier();
      // Load
      auto tileOutVals = lowerLdStShared(
      ...
    }
```

- 每一轮写完、读之前一个：RAW；
- 从第二轮起，写之前再一个：上一轮的数可能还有人没读完，不能覆盖，这是 WAR。

n 轮就是 2n − 1 个，这里 n = 2，共 **3 个**。编译结果也是 3 个，每轮每线程 8 条 `st.shared::cta.v4.b32` 和 8 条 `load <4 x i32>`，一条 16 字节。

分轮省的是 shared memory，代价是多两个 barrier。能分几轮取决于两边 layout 有几个**共同的寄存器位**，其中一部分要先拿来凑够 16 字节一条的宽度，剩下的才用来分轮。

## 八、`reduce`

### 1. 三级

`tt.reduce` 要把一维上的数加成一个。这一维的元素分散在各处：同一个线程的几个寄存器、同一个 warp 的几个 lane、不同的 warp。`ReduceOpToLLVM.cpp` 从近到远分三级处理：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 255}}}%%
%% 图：tt.reduce 的三级：线程内折叠 register 位，warp 内用 shfl.sync.bfly 蝶形规约 lane 位，跨 warp 先经 shared memory 换位、再用 shfl 规约
flowchart LR
    r1["<b>① reduceWithinThreads</b><br/>• 规约维落在 register 位的部分<br/>• 本线程持有的同一行元素直接相加"]
    r2["<b>② reduceWithinWarps</b><br/>• 规约维落在 lane 位的部分<br/>• 每一位一次 shfl，再相加"]
    r3["<b>③ 跨 warp</b><br/>• 规约维落在 warp 位的部分<br/>• 写 shared，barrier，读回<br/>• 部分和换到 lane 上，再做一次 ②"]
    r1 --> r2 --> r3
```

哪一级做多少，由**规约维在输入 layout 里落在哪些输入位**决定。每有一个寄存器位，线程内的个数就减半；每有一个 lane 位，多一次 `shfl`；有 warp 位，才需要第 ③ 级。

### 2. 用 1 到 1024 走一遍

```python title="rowsum_kernel 的规约"
x = tl.load(x_ptr + row * stride + tl.arange(0, 1024))
s = tl.sum(x, axis=0)
```

1024 个 f32，layout 和上面的 `add_kernel` 相同：每线程两段，每段 4 个连续。1024 = 2 的 10 次方，正好 10 个输入位：寄存器 3 位、lane 5 位、warp 2 位。设输入是 1、2、…、1024，和是 524800：

![tt.reduce 的三级，输入 1 到 1024](/img/in-post/triton-compiler-lowering-tritongpu-to-llvm-reduce-levels.svg)

#### 2.1 线程内：8 个数变 1 个

T0 持有第 0 到 3 个和第 512 到 515 个元素，即 1、2、3、4、513、514、515、516。7 次加法得 2068，不需要任何通信。

#### 2.2 warp 内：5 次 `shfl`

`shfl.sync.bfly` 让 lane i 和 lane i ⊕ d 互换一个数，两边各自相加。d 依次取 16、8、4、2、1，就是 lane 编号的 5 个二进制位：

- 第一次，T0 和 T16 交换：2068 + 2580 = 4648，T16 也得到 4648；
- 每做一次，手里相同的 lane 多一倍；
- 5 次之后，32 个 lane 都是 82048。

次数是位数，不是个数：32 个 lane 只要 5 次。

#### 2.3 跨 warp：借 shared memory 换位

四个 warp 的部分和是 82048、114816、147584、180352。`shfl` 出不了 warp，所以先换一下位置：让 4 个 warp 的数到同一个 warp 的 4 个 lane 上。换位用的就是[第七章](#七convert_layout)过 shared memory 的那条路：

1. **写**：每个 warp 写一个 f32，一共 16 字节。32 个 lane 手里的数相同，写到同一个地址，不用挑一个代表；
2. **barrier**：一轮，1 个；
3. **读回**：lane 0 读 warp 0 的，lane 1 读 warp 1 的，lane 2、lane 3 同理，后面的 lane 重复；
4. **再规约**：原来的 2 个 warp 位现在是 2 个 lane 位，再做 2 次 `shfl`：229632、524800。

每个线程都各自算出 524800，不需要再广播。代码里是同一个 `reduceWithinWarps` 调用了两遍，中间夹一次换位：

```cpp title="ReduceOpToLLVM.cpp，matchAndRewrite（摘录）"
    // Then reduce across threads within a warp.
    std::tie(regLl, accs) =
        reduceWithinWarps(op, std::move(regLl), std::move(accs), rewriter);
    ...
    while (regLl.getOutDimSize(kAxis) != 1) {
      LinearLayout tmpLl = ReduceOpHelper::getInterLayout(regLl, axis);
      ...
      accs = convertLayoutValues(loc, rewriter, op, regLl, tmpLl, accs);
      ...
      std::tie(regLl, accs) =
          reduceWithinWarps(op, std::move(tmpLl), std::move(accs), rewriter);
```

`getInterLayout` 做的就是把管规约维的 warp 基向量和空出来的 lane 基向量对换。

### 3. `[128, 64]` 沿 axis = 1：三种 layout

核心问题第二问问的是这个形状。每行 64 个数，6 个输入位，换一种 layout 就换一种分法。三种都编译一遍：

| 输入的 layout | 管列的位 | 每行线程内加法 | 每行 warp 内 `shfl` | 每行跨 warp `shfl` | 整个函数的 barrier |
|---|---|---|---|---|---|
| 默认 `#blocked`，`warpsPerCTA = [2, 2]` | lane 5、warp 1 | 0 | 5 | 1 | 7 |
| `#mma`，`warpsPerCTA = [2, 2]` | 寄存器 3、lane 2、warp 1 | 7 | 2 | 1 | 1 |
| Coalesce 之后的 `#blocked` | 寄存器 2、lane 4 | 3 | 4 | 0 | 1 |

Table: 同一个 `reduce` 在三种 layout 下的下降结果

- **默认 `#blocked`**：每个线程持有 64 行、每行 1 个数，线程内没有可加的。64 行各做 5 次 `shfl`，静态条数是 320。跨 warp 换位时 64 个部分和分 4 轮搬，2 × 4 − 1 = 7 个 barrier。
- **`#mma`**：每个线程持有 8 行、每行 8 个数，先在线程内加掉 7 次，剩下 8 个部分和，一轮搬完，1 个 barrier。
- **Coalesce 之后**：规约维上没有 warp 位，第 ③ 级不做。那 1 个 barrier 是规约之后，把结果换到输出 layout 用的。

```llvm title="#mma 下一行的 warp 内规约"
%126 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %125, i32 2, i32 31)
%127 = bitcast i32 %126 to float
%128 = fadd float %75, %127
%129 = bitcast float %128 to i32
%130 = call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %129, i32 1, i32 31)
%131 = bitcast i32 %130 to float
%132 = fadd float %128, %131
```

两次 `shfl` 的距离是 2 和 1，就是 `#mma` 里管列的那两个 lane 位。

线程内的加法最便宜，所以[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)里的 `OptimizeThreadLocality` 改写循环里的规约，把更多的规约维挪进寄存器位：让第 ① 级多做，② 和 ③ 少做。

## 九、`AllocateSharedMemory`

### 1. 三块缓冲，48 KB，只占 32 KB

前面几章里，要用 shared memory 的有两类：

- **写在 IR 里的**：`ttg.local_alloc`，例如流水线的缓冲、mbarrier；
- **藏在 op 里的 scratch**：`convert_layout` 的中间缓冲、`reduce` 的部分和、`scan`、`histogram` 等。每种 op 报告自己要多少字节。

matmul 有三块，各 16 KB：

| 缓冲 | 大小 | 什么时候活跃 | 偏移 |
|---|---|---|---|
| A 的流水线缓冲 | 2 × 128 × 32 × 2 = 16384 | prologue 到循环结束 | 0 |
| B 的流水线缓冲 | 2 × 32 × 128 × 2 = 16384 | prologue 到循环结束 | 16384 |
| `convert_layout` 的 scratch | 64 × 128 × 2 = 16384 | epilogue | **0** |

Table: matmul 的三块 shared memory

加起来 48 KB。但 scratch 用的时候，A、B 已经用完了，可以重用 A 的地址，所以只要 32 KB：

![matmul 的三块缓冲：地址与活跃区间](/img/in-post/lowering-shared-memory-offsets.svg)

**说明**：

- 横向是 op 的程序次序，纵向是 shared memory 的字节地址；矩形的宽是活跃区间，高是占用的字节数。横向长度只表示先后，不表示时间。
- A 与 B 的活跃区间重叠，地址错开：偏移分别是 0 和 16384。
- scratch 的地址 `[0, 16384)` 与 A 重合，活跃区间与 A、B 都不重叠，所以偏移也是 0。
- 图的高度是 32768，这就是模块上的 `ttg.shared`，也是 `.json` 元数据里的 `shared`，运行时按它给 kernel 配 shared memory。

SM 的 shared memory 是同一个 SM 上所有 block 分着用的。一个 block 要得越多，同时能驻留的 block 就越少，所以这 16 KB 值得省。

### 2. 算法：寄存器分配的 shared memory 版

编译器分配寄存器时，不同时活跃的变量可以共用一个寄存器。这里是同一件事，只是每个「变量」大小不同。

#### 2.1 四步

`Allocation.cpp` 的 `run` 依次做三件事，第三件又分两步：

1. `getValuesAndSizes`：收集每块缓冲的字节数和对齐。
2. `resolveLiveness`：把 op 按程序次序编号，算每块缓冲从第几号活到第几号。
3. `computeOffsets` 里的 `calculateStarts`：从大到小排序，给每块一个初始偏移。不同时活跃的可以从同一个地址起，同时活跃的往后错开。
4. `computeOffsets` 里的 `allocate`：检查有没有**活跃区间和地址都相交**的两块缓冲，有就往后挪，挪完再查，直到没有。

代入 matmul：三块一样大；第 3 步给 A 和 B 排 0 和 16384，scratch 与它们都不同时活跃，排 0；第 4 步查不到干涉，一次通过。

#### 2.2 查到干涉时怎样挪

```cpp title="lib/Analysis/Allocation.cpp，computeOffsets（摘录）"
    calculateStarts(buffers);
    ...
    GraphT interference;
    buildInterferenceGraph(buffers, interference);
    do {
      allocate(buffers, interference);
      buildInterferenceGraph(buffers, interference);
    } while (!interference.empty());
```

干涉图里，两块相交的缓冲之间有一条边。`allocate` 用 first-fit 给图着色：0 号色的缓冲不动，其他颜色的挪到所有邻居的末尾之后。挪动以后可能碰上新的邻居，所以要重画一遍图再来。

这个办法只往后挪，不会回头填中间的空隙。源码的注释写着 "We are wasting memory here"：可能多占一些，但一定不重叠。matmul 用不到这个循环；想看它起作用，读 `test/Analysis/test-allocation.mlir`。

#### 2.3 谁读这些偏移

结果写回 IR：每个 `local_alloc` 和每个要 scratch 的 op 带上 `allocation.offset`。例如 epilogue 的 `convert_layout` 带着 `{allocation.offset = 0 : i32}`。它有两个读者：

- 各 op 的 lowering 通过 `getSharedMemoryBase` 取 `@global_smem` 加这个偏移，后面的地址都从这里算起；
- 下一章的 `Membar` 用它判断两次访问是不是同一段地址。

Blackwell 的 Tensor Memory 有一个平行的 `AllocateTensorMemory`，按列而不是按字节分配。

## 十、`Membar`

### 1. 少一个 barrier 会怎样

`A[11, 13]` 由 T45 写进第 714 字节，由 T14 参与的 `ldmatrix` 读出。128 个线程的快慢不一样。如果 T14 所在的 warp 0 先跑到 `ldmatrix`，而 T45 的拷贝还没落地，读到的就是这个地址上原来的内容。结果是错的，而且时对时错。

TTGIR 里没有写 barrier：`local_load` 只说「我读这段」，`async_copy` 只说「我写这段」。`Membar` 分析在 `TritonGPUToLLVM` 的开头运行，根据这些读写和上一章的偏移，决定在哪里插 `ttg.barrier local`。它下降成 `llvm.nvvm.barrier.cta.sync.aligned.all`，即 PTX 的 `bar.sync 0`：所有线程到齐，之前的写对所有人可见。

> [!NOTE] Java 经验参照：屏障由谁决定，声明还是分析
> 「程序员不写屏障，屏障由编译器插」这件事 Java 也有：`volatile` 读写两侧、`final` 字段构造结束处的 StoreStore、`synchronized` 出入口的那几道内存屏障，都是 JIT 按 JMM 的规则生成的，源码里看不见。这里是同一种分工：TTGIR 只说「我读 / 写这段 shared memory」，`bar.sync` 由 `Membar` 来放。
>
> 差别在**凭什么放**。JMM 看的是**声明**：写了 `volatile` 屏障就有，漏了是你的数据竞争。`Membar` 看的是**分析**：它自己从各 op 的读写区间推出哪两处有依赖，Triton 里没有「声明一次同步」的语法。所以责任方反过来了，少插一道 barrier 不是用户写错代码，而是编译器的 bug，症状还是偶发的错误结果，最难查的那一类。

### 2. 算法：边走边记

#### 2.1 五行代码逐行扫

两块缓冲 A、B，偏移 0 和 512，互不重叠。从上往下走，手里记着**上一个 barrier 以来**读过谁、写过谁：

| 行 | op | 记录里有冲突吗 | 动作 | 这一行之后的记录 |
|---|---|---|---|---|
| 1 | 写 A | 空 | 不插 | 写 A |
| 2 | 写 B | A、B 不重叠 | 不插 | 写 A、写 B |
| 3 | 读 A | 之前写过 A（RAW） | **前面插一个**，记录清空 | 读 A |
| 4 | 写 A | 之前读过 A（WAR） | **前面插一个**，记录清空 | 写 A |
| 5 | 读 B | 只有写 A，不重叠 | 不插 | 写 A、读 B |

Table: `Membar` 扫描五行序列

- **RAW**，先写后读：不等，就可能读到旧值；
- **WAR**，先读后写：不等，就可能盖掉别人还没读的值；
- **WAW**，先写后写：不等，就不知道最后留下谁的值；
- 先读后读不需要。

一共 2 个。第 5 行读 B 不用再插：B 是第 2 行写的，第 3 行前面那个 barrier 已经替它等过了。

#### 2.2 代码

```cpp title="lib/Analysis/Membar.cpp，MembarAnalysis::update（摘录）"
  if (containsLocalBarrier(op)) {
    // If the current op is a local barrier, we sync previous reads and writes
    blockInfo->sync();
  }
  ...
  if (op->hasTrait<mlir::OpTrait::MemWaitOpTrait>() &&
      !hasSyncPointBeforeMemoryEffect(op)) {
    builder->setInsertionPointAfter(op);
    insertBarrier(op, builder);
    blockInfo->sync();
    return;
  }
  ...
  } else if (blockInfo->isIntersected(curBlockInfo, filter, allocation)) {
    builder->setInsertionPoint(op);
    insertBarrier(op, builder);
    blockInfo->sync();
  }
  // Update the region info, even if barrier is inserted, we have to maintain
  // the current op's read/write buffers.
  blockInfo->join(curBlockInfo);
```

- **第一段**：已经有 barrier，记录清空。
- **第二段**：`async_wait` 这类等待。`cp.async.wait.group` 只保证**本线程**发出的拷贝完成：T45 等完，知道的只是自己那 8 条到了；T14 等完，对 T45 的拷贝一无所知。所以 wait 之后要插一个 barrier。带 `MemWaitOpTrait` 的只有 `ttg.async_wait` 和 `ttng.async_tma_store_wait`。如果后面还没碰到访存就又有一个 wait 或 barrier，就推迟到那里，避免连插两个。
- **第三段**：上表的规则。`curBlockInfo` 是这个 op 自己的读写，从它声明的 memory effect 得到。

两次访问算不算重叠，看得比「是不是同一块缓冲」细：

- 地址区间不相交，不重叠；
- 同一块缓冲，但各带 `memdesc_subslice` 的偏移，子块不相交，也不重叠；
- 不知道偏移的，按整块算。

地址相同但不同时活跃的两块缓冲，也会被判成重叠。重用地址之所以安全，靠的就是这一点。

`Membar` 不认识 `cp.async` 或 `ldmatrix`，只看每个 op 通过 `MemoryEffectOpInterface` 报告的读写。加一个新 op，只要报告正确，barrier 就自动有了。

代价是保守：两个 warp 各读写自己那一片时，它也会插。少数能确定安全的情况由 `canSkipBarSync` 豁免，例如 mbarrier 的初始化之间，以及 TMA 的加载与等它的 `wait_barrier` 之间。warp 分工之后，几组 warp 之间不再用 `bar.sync`，改用 mbarrier，见[《异步硬件路径》](/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html)。

#### 2.3 循环：一直扫到记录不变

循环体的末尾会跳回开头，所以上一轮末尾的读写，要和这一轮开头的读写比。`Membar` 运行时 `scf.for` 已经变成了 `cf` 的 Block 和跳转，它在 Block 上迭代：

1. 每个 Block 的入口记录，是所有前驱的出口记录的**并集**；
2. 扫一遍 Block，得到出口记录；
3. 出口记录变了，就把后继重新排队；
4. 直到没有 Block 的记录再变化。

两个分支汇合时取并集也是第 1 条：只要有一条路上写过 A，汇合之后读 A 就要插。

#### 2.4 用 15 行 Python 核对

```python title="按上面的规则扫一遍五行序列"
def membar(ops, addr):
    reads, writes, count = [], [], 0
    hit = lambda seen, b: any(addr[x] == addr[b] for x in seen)
    for kind, buf in ops:
        # RAW、WAW：之前写过；WAR：之前读过、现在要写
        if hit(writes, buf) or (kind == "写" and hit(reads, buf)):
            count += 1; reads, writes = [], []
            print("  barrier")
        (reads if kind == "读" else writes).append(buf)
        print(f"{kind} {buf}   记录：读 {reads} 写 {writes}")
    return count

ops = [("写", "A"), ("写", "B"), ("读", "A"), ("写", "A"), ("读", "B")]
print("不同偏移：", membar(ops, {"A": 0, "B": 512}))
```

```text title="输出"
写 A   记录：读 [] 写 ['A']
写 B   记录：读 [] 写 ['A', 'B']
  barrier
读 A   记录：读 ['A'] 写 []
  barrier
写 A   记录：读 [] 写 ['A']
读 B   记录：读 ['B'] 写 ['A']
不同偏移： 2
```

`triton-opt` 上跑真正的分析（`--allocate-shared-memory -test-print-membar`），也是 2 个，位置相同。

### 3. matmul 的 9 个 barrier

回到 matmul，9 个 barrier 逐个对上来源：

| 位置 | 个数 | 为什么 |
|---|---|---|
| prologue 里，迭代 1 的 A `async_copy` 之前 | 1 | WAW。两个迭代写的是同一个 `local_alloc` 的两块，`memdesc_index` 取出的切片不带偏移信息，按整块算重叠。插完记录清空，B 的 `async_copy` 不再插 |
| 每组相邻的 `async_wait` 之后 | prologue 1 + 循环体 2 + 收尾 1 | `MemWaitOpTrait`。接着的 `ldmatrix` 要读别的线程搬来的数：T14 读 T45 搬的 `A[11, 13]`。循环体里有 3 条 `async_wait`，后两条相邻，只在后一条之后插 |
| 循环体里，A 的 `async_copy` 之前 | 1 | WAR。本轮的 `ldmatrix` 刚读过这块缓冲，要等所有线程读完才能覆盖。插完记录清空，B 的 `async_copy` 不再插 |
| epilogue 的 `convert_layout` 里面 | 3 | lowering 自己发，不经 `Membar`：两轮，每轮写与读之间 1 个，两轮之间 1 个 |

Table: matmul 里 9 个 barrier 的来源

epilogue 的 scratch 和 A 同地址，写它之前却没有多插一个。收尾的 `async_wait` 之后已经有一个 barrier，记录是空的，流水线缓冲的读早就等过了。`local_dealloc` 本身不插 barrier。

{% include anim.html name="triton-compiler-lowering-tritongpu-to-llvm-membar-steps" title="Membar 扫描 matmul 的 TTGIR、插出 9 个 barrier 的逐步演示" %}

6 个由 `Membar` 插，3 个由 `convert_layout` 的 lowering 发，**一个都不在 TTGIR 里**。

## 十一、本文小结

1. **一个元素**：`A[11, 13]` 由 T45 搬到 shared memory 第 714 字节，T14 和 T46 取用。搬的和用的不是同一个线程，所以要 barrier。
2. **类型**：张量变成每线程持有的那几个数的 struct，`memdesc` 变成基址加每维偏移；layout 与 shape 在这里消失。整个 kernel 只有一个 shared memory 符号 `@global_smem`。
3. **下标**：值为 1 的各输入位的基向量异或。寄存器位编译期算完，lane、warp 位来自 `tid`，最后只剩几条移位和与运算。
4. **`load`**：向量宽度取 128 bit、每线程连续长度、对齐、mask constancy 四者的最小；`other` 用先 `mov` 再带谓词的 `ld` 实现。流水化之后换成 `cp.async`，不进寄存器。
5. **`local_load` 与 `dot`**：`ldmatrix` 由一个 lane 给一行的地址，硬件分给 4 个 lane；`mma.sync` 从 struct 里依次取数打包，每个迭代 64 条。
6. **`convert_layout`**：只动寄存器零指令，只跨 lane 用 `shfl`，跨 warp 过 shared memory。两边共有的寄存器位可以拿来分轮，n 轮 2n − 1 个 barrier。
7. **`reduce`**：寄存器位在线程内相加，每个 lane 位一次 `shfl`，warp 位先借 shared memory 换到 lane 上再 `shfl`。做多少全看规约维落在 layout 的哪些位。
8. **`AllocateSharedMemory`**：不同时活跃的缓冲共用地址，matmul 三块共 48 KB，占 32 KB。
9. **`Membar`**：记住上一个 barrier 以来的读写，新访问与之 RAW、WAR、WAW 相交就在前面插；`async_wait` 之后也插。matmul 的 9 个里它插了 6 个。

## 十二、自测

1. `tl.load(ptr + offs, mask=offs < n, other=-1.0)`，f32，地址连续且 32 字节对齐，mask 的 constancy 是 8，`num_warps = 4`，`BLOCK = 1024`，`sizePerThread = [4]`。每线程几条 `ld.global`？什么形状？`other` 怎么实现？

   <details markdown="1"><summary>答案</summary>
   四个上限是 128 ÷ 32 = 4、连续长度 4、对齐 8、constancy 8，最小是 4，所以 `vec = 4`。每线程 8 个元素，2 条 `@p ld.global.v4.b32`。`other = -1.0`：每条 `ld` 前面 4 条 `mov.u32`，把 −1.0 放进目标寄存器，谓词为假时寄存器保留这个值。`other` 是浮点时，`mov` 的源是一个寄存器（约束 `r`）；只有整数常量才直接写成立即数。
   </details>

2. 把 1024 个数求和的 layout 改成 `#blocked<{sizePerThread = [32], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>`、`num_warps = 1`。三级各做多少？shared memory 多少？

   <details markdown="1"><summary>答案</summary>
   每线程 32 个元素，寄存器 5 位；lane 5 位；warp 0 位。① 线程内 31 次加法；② 5 次 `shfl.bfly`（16、8、4、2、1）加 5 次加法；③ 规约维上没有 warp 位，不做。不需要 shared memory，`ttg.shared = 0`，0 个 barrier。代价是只有 1 个 warp，并行度低。`OptimizeThreadLocality` 的方向类似，但保留多个 warp：循环里每个线程先加自己的，跨线程的规约挪到循环之后只做一次。
   </details>

3. 把[第十章](#十membar)那五行序列里的 A、B 分配到**同一个**偏移，插几个 barrier？在哪？

   <details markdown="1"><summary>答案</summary>
   4 个。写 A 之后，写 B 与写 A 相交（WAW），前面插第 1 个；读 A 与写 B 相交（RAW），第 2 个；写 A 与读 A 相交（WAR），第 3 个；读 B 与写 A 相交（RAW），第 4 个。`Membar` 看的是地址，不是名字，所以两块缓冲重用同一段地址时仍然安全。把正文那段 Python 最后一行的 `512` 改成 `0` 就能看到；`triton-opt` 上跑也是 4 个。
   </details>

4. 为什么 `cp.async.wait.group` 之后还需要 `bar.sync`？TMA 的 `wait_barrier`（mbarrier）之后呢？

   <details markdown="1"><summary>答案</summary>
   `cp.async.wait.group N` 只保证**执行它的线程**自己发出的拷贝完成。128 个线程各搬一份，接下来的 `ldmatrix` 要读别的线程搬的部分，所以要用 `bar.sync` 让所有线程的等待都完成，且写入对所有人可见。`Membar` 靠 `MemWaitOpTrait` 认出它，之后一律插。

   mbarrier 不同：TMA 由硬件引擎搬整块数据，按到达的字节数翻转 mbarrier 的 phase；每个线程都执行 `wait_barrier`，看到翻转就说明**整块**都到了，硬件上不需要额外的 `bar.sync`。`ttng.wait_barrier` 没有 `MemWaitOpTrait`，`Membar` 不会因为它是「等待」就在后面插；TMA 加载与等它的 `wait_barrier` 之间，由 `canSkipBarSync` 豁免。其余情况仍按普通的读写相交判断。
   </details>

5. `convert_layout` 过 shared memory 时，中间布局为什么不直接用行优先？

   <details markdown="1"><summary>答案</summary>
   两个原因。一是**一条指令搬不满**：T8 手里 `C[2, 16]`、`C[2, 17]` 相邻，但下一对 `C[10, 16]` 在 8 行之外。行优先存放时，这 8 个数散在 4 行，每段只有 4 字节连续，一条 16 字节的 `st` 要拆成 4 条，写的条数变成 4 倍。二是 **bank conflict**：同一个 warp 里相隔几行的 lane，行优先时地址相差整行，会落在同一个 bank 上排队。`optimalSwizzlingLdSt` 在 Linear Layout 上求一个布局，让写和读都能整条搬，且 32 个 lane 均匀落在各个 bank。layout 是 GF(2) 上的矩阵，所以这种布局可以由程序算出来，不用人来选。
   </details>

[^q0]: matmul 有 9 个，来自两处。6 个由 **`Membar` 分析**插入，它依据两样信息：`AllocateSharedMemory` 给每块缓冲的地址区间，和每个 op 声明的对 shared memory 的读 / 写。它按程序次序记住上一个 barrier 以来的读写，新访问与之相交（RAW、WAR、WAW）就在前面插一个；`async_wait` 之后也插，因为 `cp.async.wait.group` 只等到本线程自己的拷贝。另外 3 个由 epilogue 的 `convert_layout` 在下降时自己发：分两轮过 shared memory，每轮写与读之间 1 个，两轮之间 1 个。跨 warp 的 `reduce` 等 op 也会自己发。详见[第七章](#七convert_layout)、[第九章](#九allocatesharedmemory)与[第十章](#十membar)。

[^q1]: 由**规约维在输入 layout 里落在哪些输入位**决定。落在寄存器位的部分，在线程内直接相加；落在 lane 位的，每一位一次 `shfl.sync.bfly` 加一次相加；落在 warp 位的，把各 warp 的部分和写进 shared memory、barrier、读回到不同的 lane 上，再用 `shfl` 规约。`[128, 64]` 沿 axis = 1：默认 `#blocked`（`warpsPerCTA = [2, 2]`）下每行 0 次线程内加法、5 次 `shfl`、再跨一次 warp；`#mma` 下每行 7 次线程内加法、2 次 `shfl`、再跨一次 warp。详见[第八章](#八reduce)。
