---
layout: post
series: ml-compilers
title: "ML 编译器内部（02）：LLVM——多数 ML 编译器共同的后端"
subtitle: "LLVM: the Backend Most ML Compilers Share, and Its NVPTX Path"
tags: [Compiler, LLVM, CUDA, GPU, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-19
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 LLVM 23.1.1（2026-09-08）、Triton v3.8.0（2026-08-28）发布于本文日期之后。

[《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html)讲了 IR、SSA、pass、lowering，它们最成熟的工业实现是 LLVM。多数 ML 编译器最后都会用到它：

- **Triton**：`make_llir` 产出 LLVM IR；
- **XLA:GPU**：产出 LLVM IR，含矩阵乘的融合块先交给 Triton；
- **TVM**：CPU 路径产出 LLVM IR，CUDA 路径产出 CUDA C，再交给 nvcc 或 NVRTC；
- **Inductor**：CPU 路径产出 C++，交给系统的 C++ 编译器（macOS 默认 clang++，Linux 默认 g++）。

读 Triton 的 `.llir` dump 时，哪些是 Triton 决定的，哪些是 LLVM 决定的，哪些要到 `ptxas` 才决定，要先认得 LLVM 这一层才分得清。

这一篇先讲 LLVM 的三层：IR、中端、后端；再讲 NVIDIA GPU 这条路径：NVPTX 后端、PTX 和 `ptxas`；最后看 Triton 在这条路上改了哪几处。核心问题是：

> **Triton 生成的 LLVM IR 里没有任何一处提到寄存器数量，最终 kernel 却可能因为寄存器不够而 spill 到 local memory。这个决定是谁做的[^q0]、在哪一步[^q1]、能不能从 Triton 侧影响它[^q2]？**

## 一、总览

本文跟着一段代码穿过 LLVM。例子是一个 GPU 上的向量加法 `vadd`，`c[i] = a[i] + b[i]`，也是 Triton 的 `add_kernel` 去掉向量化和边界处理之后的骨架。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：vadd 从 LLVM IR 走到机器码，寄存器数量直到 ptxas 才定；用 AMDGPU 对照，最后看 Triton 在这条路上改了哪几处
flowchart TB
    subgraph GL["LLVM 的三层：值有名字，寄存器数量还没出现（第二到四章）"]
        direction TB
        C2["<b>LLVM IR 的结构（第二章）</b><br/>• 先看整份 vadd.ll，再逐样认<br/>• 指针不带元素类型，只带地址空间<br/>• align 是承诺，写错了运行时报错<br/>• GPU 专有的东西走 intrinsic 或内联汇编"]
        C3["<b>中端（第三章）</b><br/>• -O2 是一棵嵌套的 pass 树<br/>• 分四段：规范化、内联与标量、向量化、收尾<br/>• 用 -print-changed 找到改动它的 pass"]
        C4["<b>后端的三件事（第四章）</b><br/>• 选指令：几条 IR 合成一条<br/>• 排顺序：顺序决定同时活着几个值<br/>• 分寄存器：8 个值装进 6 个，spill 2 个"]
        C2 -->|"IR 交给中端改写"| C3
        C3 -->|"改写完，交给后端翻成指令"| C4
    end
    subgraph GG["NVIDIA 路径：LLVM 只走到虚拟寄存器，剩下的归 ptxas（第五到七章）"]
        direction TB
        C5["<b>NVPTX 后端（第五章）</b><br/>• vadd 的每条 IR 变成哪条 PTX<br/>• 普通 load：align 16 发 1 条 v4，align 4 发 4 条 b32<br/>• Triton 的 tt.load 不走这条路，自己写死宽度"]
        C6["<b>PTX：虚拟 ISA（第六章）</b><br/>• 九个 %r 是九个名字，不是用量<br/>• .version、.target、--gpu-name 各管一件事<br/>• sm_80 能往后兼容，sm_90a 不能"]
        C7["<b>ptxas：第二个编译器（第七章）</b><br/>• 寄存器数和 spill 在这里定下<br/>• 每线程 128 个可驻留 4 个 block，255 个只剩 2 个<br/>• Triton 只能减少同时活着的值"]
        C5 -->|"输出的是 PTX 文本"| C6
        C6 -->|"名字还没变成物理寄存器"| C7
    end
    C8["<b>AMDGPU 对照（第八章）</b><br/>• 同一个 vadd，LLVM 一直做到机器码<br/>• 不用等第二个编译器，就能看到寄存器数"]
    C9["<b>Triton 怎样用 LLVM（第九章）</b><br/>• make_llir：标准 O3，改了四处<br/>• make_ptx：出 PTX，再用正则改文件头<br/>• make_cubin：起一次 ptxas 子进程"]
    C4 -->|"换成 GPU 目标，第三件事 LLVM 不做了"| C5
    C7 -->|"换一家 GPU，会不会也这样"| C8
    C8 -->|"工具都认识了，回到 Triton 的三步"| C9
    classDef gl fill:#e3f2fd,stroke:#1565c0,color:#222;
    classDef gg fill:#e8f5e9,stroke:#2e7d32,color:#222;
    classDef other fill:#fff3e0,stroke:#ef6c00,color:#222;
    class C2,C3,C4 gl;
    class C5,C6,C7 gg;
    class C8,C9 other;
```

**说明**：

- **LLVM IR 的结构**：一切可引用的东西都是 `Value`；`getelementptr` 算地址，元素大小由类型给出（[第二章](#二llvm-ir-的结构)）。
- **中端**：LLVM 23.1.1 的 `-O2` 展开是 119 项，对 `sum` 跑一遍打印 124 次 IR（[第三章](#三中端pass-manager-与--o2-流水线)）。
- **后端的三件事**：指令选择、调度、寄存器分配，在 arm64 的输出上都能看到痕迹（[第四章](#四后端三件事)）。
- **NVPTX 后端**：地址空间 1 / 3 / 5 是 global / shared / local；它只做前两件事，不分配寄存器（[第五章](#五nvptx-后端)）。
- **PTX**：不是任何一代 GPU 的机器码（[第六章](#六ptx虚拟-isa)）。
- **`ptxas`**：物理寄存器在这里分配，不够就 spill 到 local memory，这是核心问题的答案（[第七章](#七ptxas第二个编译器)）。
- **AMDGPU 对照**：LLVM 直接分配物理寄存器，没有第二个编译器（[第八章](#八amdgpu-对照)）。
- **Triton 怎样用 LLVM**：`make_llir`、`make_ptx`、`make_cubin` 三步各做什么（[第九章](#九triton-怎样用-llvm)）。

全文跟着一个线程走，数值固定如下：

| 用法 | 取值 | 用在哪 |
|---|---|---|
| 标量版：每线程 1 个元素 | 线程 5，block 2，每 block 128 线程，n = 1000<br/>下标 i = 2 × 128 + 5 = **261**，字节偏移 **1044** | 第二、五、八章 |
| 向量版：每线程 4 个元素 | 线程 5，block 0<br/>元素 **20–23**，字节 80–95 | 第五章 |
| 向量版的寄存器账 | 8 个值同时活着：a0–a3、b0–b3 | 第四、七章 |
| Triton 编出来的 `add_kernel` | 1024 个元素一块，4 warp，每线程 8 个元素，分两组 | 第五、九章 |

Table: `vadd` 在各章里的数值

`vadd` 没有循环，看不出中端的循环优化，所以第三、四章借用《编译器的骨架》的 `sum`。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | LLVM IR 的结构 | 一份完整的 `vadd.ll`<br/>四层容器、类型、常用指令<br/>attribute 与 metadata<br/>地址空间与 intrinsic |
| 三 | 中端 | `-O2` 的四段与嵌套结构<br/>哪些 pass 真的改了 `sum` |
| 四 | 后端 | 指令选择<br/>指令调度与寄存器压力<br/>寄存器分配与 spill |
| 五 | NVPTX 后端 | 一个线程走完 `vadd.ptx`<br/>访存宽度由谁决定<br/>shared memory 与 barrier<br/>intrinsic 与内联 PTX |
| 六 | PTX | 虚拟在哪<br/>`.version`、`.target`、`--gpu-name`<br/>前向兼容 |
| 七 | `ptxas` | 与 LLVM 的分工<br/>读 `-v` 的输出<br/>寄存器数与 occupancy<br/>Triton 侧的杠杆 |
| 八 | AMDGPU 对照 | 同一个 `vadd` 的 GCN 汇编 |
| 九 | Triton 怎样用 LLVM | `make_llir`、`make_ptx`、`make_cubin`<br/>Triton 钉的 LLVM 版本 |
| 十 | 本文小结 |  |
| 十一 | 自测 | 7 道题 |

Table: 本文的章节安排

IR、PTX 和 GCN 汇编来自 LLVM 23.1.1 的 `opt`、`llc`（Linux x86-64，不需要 GPU），安装方法见《编译器的骨架》。第九章的 `add_kernel` 用 Triton v3.8.0 编译得到。

## 二、LLVM IR 的结构

### 1. 先看一份完整的 kernel

```llvm title="vadd.ll：手写的 NVPTX kernel"
target triple = "nvptx64-nvidia-cuda"
target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-i64:64-i128:128-v16:16-v32:32-n16:32:64"

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()          ; ① threadIdx.x
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()        ;   blockIdx.x
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()         ;   blockDim.x

define ptx_kernel void @vadd(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c, i32 %n) {   ; ②
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bid = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %bdim = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %i0 = mul i32 %bid, %bdim
  %i = add i32 %i0, %tid
  %cmp = icmp slt i32 %i, %n
  br i1 %cmp, label %body, label %exit
body:
  %idx = sext i32 %i to i64
  %pa = getelementptr inbounds float, ptr addrspace(1) %a, i64 %idx
  %pb = getelementptr inbounds float, ptr addrspace(1) %b, i64 %idx
  %pc = getelementptr inbounds float, ptr addrspace(1) %c, i64 %idx
  %va = load float, ptr addrspace(1) %pa, align 4
  %vb = load float, ptr addrspace(1) %pb, align 4
  %s = fadd float %va, %vb
  store float %s, ptr addrspace(1) %pc, align 4
  br label %exit
exit:
  ret void
}
```

逻辑和 CUDA 的写法一一对应：读出线程坐标，算下标 `i`，越界就退出，否则取 `a[i]`、`b[i]`，相加，写 `c[i]`。

- ① GPU 的线程坐标是**特殊寄存器**（`%tid.x`、`%ctaid.x`、`%ntid.x`），IR 里用 intrinsic 读。代入线程 5、block 2：`%i0` = 2 × 128 = 256，`%i` = 261。
- ② `ptx_kernel` 是调用约定，标记这是 kernel 入口（PTX 的 `.entry`），不是设备函数（`.func`）。`ptr addrspace(1)` 是指向 global memory 的指针。

用下面的命令把它编成 PTX，结果在[第五章](#五nvptx-后端)读：

```bash title="用 llc 编成 PTX"
llc -O2 -march=nvptx64 -mcpu=sm_80 -mattr=+ptx80 vadd.ll -o vadd.ptx
```

### 2. 四层容器

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：LLVM IR 的四层容器：Module → Function → BasicBlock → Instruction，Instruction 与 Function 都是 Value
flowchart TB
    mod["<b>Module</b><br/>• target triple<br/>• datalayout<br/>• 全局变量<br/>• 函数<br/>• metadata"]
    fn["<b>Function</b><br/>• 签名<br/>• 调用约定<br/>• 属性<br/>• 参数<br/>• 基本块列表"]
    bb["<b>BasicBlock</b><br/>指令列表，以一条终结指令结束"]
    inst["<b>Instruction</b><br/>• 操作码<br/>• 操作数（Value）<br/>• 类型<br/>• flag<br/>• metadata"]
    mod --> fn --> bb --> inst
    val["<b>Value</b><br/>所有能被引用的东西的基类：<br/>• Instruction<br/>• Argument<br/>• Constant<br/>• GlobalVariable<br/>• BasicBlock"]
    inst -. "是一个" .-> val
    fn -. "是一个" .-> val
```

一个 `.ll` 文件就是一个 Module。`vadd.ll` 这个 Module 里有三个 `declare`、一个 `define`；`@vadd` 这个 Function 有三个 BasicBlock：`entry`、`body`、`exit`。Triton 一个 kernel 编译出一个 Module，里面一个 `define ptx_kernel void @matmul_kernel(...)`，加上若干 `declare` 的 intrinsic 和没有内联掉的函数。

Instruction、Argument、Constant、Function 都是 `Value` 的子类，**能出现在操作数位置的东西都是 Value**，所以 use-def 链可以统一表示。每个 Value 有一个类型；每条 Instruction 记住自己的操作数（`Use` 列表），每个 Value 记住自己的使用者（`users()`）。

### 3. 类型

| 类别 | 例子 | 说明 |
|---|---|---|
| 整数 | `i1`、`i8`、`i32`、`i64`、`i128` | 任意位宽，无符号 / 有符号由指令决定（`sdiv` / `udiv`、`icmp slt` / `ult`），不由类型决定 |
| 浮点 | `half`、`bfloat`、`float`、`double` | `bfloat` 有原生类型，FP8 没有：FP8 在 IR 里是 `i8`，Triton 的 FP8 运算是位运算与内联 PTX（[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)） |
| 指针 | `ptr`、`ptr addrspace(1)` | LLVM 15 之后指针**不带指向类型**（opaque pointer），只带地址空间；GPU 后端用地址空间区分 global / shared / local |
| 向量 | `<4 x float>`、`<2 x i32>` | 固定长度 SIMD 向量；NVPTX 把 16 字节对齐的 `<4 x float>` load 编成 `ld.global.v4` |
| 聚合 | `{ float, float, i32 }`、`[256 x float]` | Triton 把一个线程持有的元素表示成 `!llvm.struct<(f32, f32, …)>`：`[128, 32]` 的 bf16 张量在 4 个 warp 上每线程 32 个元素，就是一个 32 元的 struct（[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)） |
| 函数 / 标签 / metadata | `void (ptr, i32)`、`label`、`metadata` | |

Table: LLVM IR 的类型

`vadd.ll` 用到了其中的 `i32`、`i64`、`i1`、`float`、`ptr addrspace(1)` 和 `void`。

### 4. 最重要的几条指令

取 `body` 块里读 `a[i]` 的三行，代入 i = 261：

```llvm title="vadd.ll 里读 a[i] 的三行"
  %idx = sext i32 %i to i64                                          ; 261
  %pa = getelementptr inbounds float, ptr addrspace(1) %a, i64 %idx  ; a + 1044
  %va = load float, ptr addrspace(1) %pa, align 4                    ; a[261]
```

- **`getelementptr`（GEP）：带类型的地址计算**。它算的是 `%a + 261 * sizeof(float)`，但 IR 里不出现 `* 4`：元素类型 `float` 是指令的一部分，缩放由后端做。`inbounds` 承诺结果不越出对象边界，优化器据此可以做更多别名和范围推理。Triton 的 `tt.addptr` 下降到 LLVM 时就变成 GEP。
- **`load … align 4`：对齐承诺**。它告诉后端这个地址是 4 的倍数，后端据此决定一次最多能读多宽。写大了，编译器不会检查，运行时报错；[第五章](#五nvptx-后端)会看到 `align 16` 与 `align 4` 生成完全不同的 PTX。
- **`nsw` 一类的 flag：从源语言带来的假设**。`vadd` 是手写的，没有用；`sum` 里的 `mul nsw i32 %0, 2` 有。`nsw`（no signed wrap）承诺有符号运算不溢出，于是 `x * 2 / 2` 可以化成 `x`。`nuw`、`exact`、浮点的 `fast` 同类。

### 5. attribute 与 metadata

| 机制 | 挂在哪 | 例子 | 语义 |
|---|---|---|---|
| 函数 / 参数 attribute | 函数、参数、返回值 | `noundef`、`readonly`、`noalias`、`align 16`、`dereferenceable(64)`、`nounwind` | **语义承诺**，优化器可以依赖；违反是未定义行为 |
| 指令 flag | 指令 | `nsw`、`nuw`、`inbounds`、`fast` | 同上 |
| `volatile` | load / store | `load volatile` | 相反方向的约束：禁止删除、合并这次访存 |
| metadata | 指令、函数、模块 | `!tbaa`（类型别名）、`!llvm.loop`（循环展开 / 向量化提示）、`!range`、`!dbg`（调试位置） | **可丢弃的提示**：删掉它不影响正确性 |

Table: attribute 与 metadata 的机制

在 Triton 的 LLVM IR 里能见到两样：

- `!dbg` 带着 Python 源码的行号，`ptxas` 的 `-lineinfo` 会把它带到 SASS，供 Nsight Compute 使用；
- 函数属性 `"nvvm.reqntid"="128"` 告诉后端，每个 block **正好**有 128 个线程，等于 32 × `num_warps`。

而前端写在参数上的 `tt.divisibility = 16` 看不到：它在 TTIR / TTGIR 层就被 AxisInfo 用掉了，不会变成 LLVM 参数上的 `align 16`。

### 6. 地址空间与 intrinsic

通用 IR 给 GPU 专有的东西留了三个位置：

- **地址空间**：`ptr addrspace(N)`，语义由目标定义。`vadd` 的三个指针都在 1 号空间，NVPTX 里表示 global memory。`addrspacecast` 在不同空间之间转换。
- **intrinsic**：以 `llvm.` 开头的内建函数，`declare` 之后像普通函数一样 `call`，后端把它变成特定指令。通用的如 `llvm.fma.f32`、`llvm.assume`、`llvm.memcpy`；NVPTX 的如 `llvm.nvvm.read.ptx.sreg.tid.x`，读 `%tid.x`。
- **内联汇编**：一段字符串直接传给汇编器。LLVM 没有对应 intrinsic 的指令靠它，[第五章](#五nvptx-后端)和 intrinsic 对照着讲。

## 三、中端：pass manager 与 `-O2` 流水线

### 1. `-O2` 展开之后

#### 1.1 四个阶段

`-O2` 是一串 pass 的简称。按做的事分成四段：

| 阶段 | 做什么 | 其中的 pass |
|---|---|---|
| 规范化 | 把前端直译的 IR 整理成 SSA 和规范形式 | `sroa`、`mem2reg`、`early-cse`、`instcombine` |
| 内联与标量优化 | 沿调用图自底向上内联，每内联一个函数就把它优化一遍 | `inline`、`licm`、`loop-rotate`、`indvars`、`gvn`、`sccp` |
| 向量化 | 标量优化做完之后，把多次标量运算打包 | `loop-vectorize`、`slp-vectorizer`、`loop-unroll` |
| 收尾 | 清理碎屑，删掉没人用的全局符号 | `instsimplify`、`simplifycfg`、`globaldce`、`constmerge` |

Table: `-O2` 流水线的四个阶段

几乎每个大 pass 后面都跟着 `instcombine` 和 `simplifycfg`：先变换，再清理。

#### 1.2 嵌套的括号

`-passes=` 接受的字符串是一棵树，括号表示「对每一个这样的单元，跑里面的序列」：

```text title="嵌套结构的骨架"
module pass, module pass, ...
function<eager-inv>( ... )               对每个函数
cgscc(                                   对调用图的每个强连通分量，先被调函数，后调用者
    inline, ...
    function( ...
        loop-mssa( licm, ... )           对每个循环，带 MemorySSA
        loop( indvars, ... ) ... ) )     对每个循环
function( ... loop-vectorize, slp-vectorizer ... )
module pass, ...
```

先处理被调函数，内联进来的就是已经优化过的代码。`eager-inv` 表示这一串跑完就丢弃对应的 analysis，不留缓存。

#### 1.3 在 LLVM 23.1.1 上展开

```bash title="展开 -O2 的 pass pipeline"
opt -passes='default<O2>' -print-pipeline-passes /dev/null -disable-output
```

输出是一行，按上面的说法数一共 119 项。下面断了行，`<...>` 是省去的参数，单独的 `...` 是省去的若干项：

```text title="default<O2> 的展开（删节）"
memprof-remove-attributes,annotation2metadata,forceattrs,inferattrs,coro-early,
function<eager-inv>(ee-instrument<...>,lower-expect,simplifycfg<...>,sroa<...>,early-cse<...>),
openmp-opt,ipsccp,called-value-propagation,globalopt,
function<eager-inv>(mem2reg,instcombine<...>,simplifycfg<...>),
...
cgscc(devirt<4>(inline,function-attrs<...>,openmp-opt-cgscc,
  function<eager-inv;no-rerun>(sroa<...>,early-cse<...>,
    ...,
    reassociate,constraint-elimination,
    loop-mssa(loop-instsimplify,loop-simplifycfg,licm<...>,loop-rotate<...>,licm<...>,simple-loop-unswitch<...>),
    simplifycfg<...>,instcombine<...>,loop(loop-idiom,indvars,extra-simple-loop-unswitch-passes,loop-deletion,loop-unroll-full),
    sroa<...>,vector-combine,mldst-motion<...>,gvn<...>,sccp,bdce,instcombine<...>,
    ...,
    loop-mssa(licm<...>),coro-elide,simplifycfg<...>,instcombine<...>),
  ...)),
...
function<eager-inv>(...,
  loop-vectorize<...>,drop-unnecessary-assumes,infer-alignment,loop-load-elim,instcombine<...>,simplifycfg<...>,
  slp-vectorizer,vector-combine,instcombine<...>,
  loop-unroll<O2>,transform-warning,sroa<...>,infer-alignment,instcombine<...>,loop-mssa(licm<...>),alignment-from-assumptions,loop-sink,
  instsimplify,div-rem-pairs,mergeicmps,expand-memcmp,tailcallelim,simplifycfg<...>),
alloc-token,globaldce,constmerge,cg-profile,rel-lookup-table-converter,lower-comment-string,function(annotation-remarks),verify
```

### 2. 哪些 pass 真的改了 `sum`

119 项不会都起作用。先看一共跑了多少次：

```bash title="统计 -print-after-all 的 dump 次数"
opt -O2 -print-after-all sum.O0.ll -disable-output 2>&1 | grep -c 'IR Dump After'    # 124
```

124 次 dump，每个实际运行的 pass 实例一次；同一个 pass 名会出现多次。把 `-print-after-all` 换成 `-print-changed`，只打印改了 IR 的那些：对 `sum` 是 33 次，来自 18 种 pass。前十二次是：

```text title="改动了 sum 的前十二次"
IR Dump After SimplifyCFGPass on sum
IR Dump After SROAPass on sum
IR Dump After GlobalOptPass on [module]
IR Dump After InstCombinePass on sum
IR Dump After PostOrderFunctionAttrsPass on (sum)
IR Dump After ReassociatePass on sum
IR Dump After LCSSAPass on sum
IR Dump After LoopRotatePass on loop %for.body in function sum
IR Dump After SimplifyCFGPass on sum
IR Dump After InstCombinePass on sum
IR Dump After LoopSimplifyPass on sum
IR Dump After LCSSAPass on sum
```

- **第 2 次的 `SROAPass` 做掉了 `mem2reg` 的工作**。SROA（Scalar Replacement of Aggregates）比 `mem2reg` 更强，还能拆开 struct 和数组的 `alloca`。等后面的 `mem2reg` 跑到，已经没有 `alloca` 可提升，所以它不在这个列表里。
- **`LCSSAPass`、`LoopSimplifyPass` 反复出现**：每组循环 pass 之前，都要先把循环整理成规范形状。
- 再往后，第 24 次是 `LoopVectorizePass`，`sum` 的循环从这里开始一次处理 8 个元素。

Triton 在 LLVM 层的对应开关是环境变量 `LLVM_IR_ENABLE_DUMP=1`，它打开的就是 `print-after-all`（`python/src/llvm.cc` 的 `optimize_module`）。用法见[《编译器开发者的工作台》](/ml-compiler-developer-workbench.html)。

## 四、后端：三件事

后端把 IR 变成机器码，核心是三步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：后端的三件事：指令选择、指令调度、寄存器分配，前后夹着 IR 输入与机器码发射
flowchart TB
    ir["LLVM IR（SSA，无限虚拟寄存器，与目标无关的指令）"]
    isel["<b>指令选择</b><br/>• IR 指令 → 目标指令（仍是虚拟寄存器）<br/>• SelectionDAG（每个基本块建 DAG，模式匹配）或 GlobalISel"]
    sched["<b>指令调度（寄存器分配前、后各一次）</b><br/>按依赖与延迟排序，隐藏延迟、减少寄存器压力"]
    ra["<b>寄存器分配</b><br/>• 虚拟寄存器 → 物理寄存器<br/>• 装不下的 spill 到栈 / local memory<br/>• φ 在此之前消除"]
    emit["<b>机器码发射</b><br/>MC 层：汇编文本或目标文件"]
    ir --> isel --> sched --> ra --> emit

    classDef hot fill:#fdf1d6,stroke:#b9770e
    class ra hot
```

### 1. 指令选择：几条 IR 合成一条

用 `sum` 看。为了好读，关掉向量化和展开：

```bash title="交叉编译到 arm64"
clang -target arm64-apple-macos13 -O2 -S -fno-vectorize -fno-slp-vectorize -fno-unroll-loops sum.c
```

```text title="arm64 的核心循环"
LBB0_2:
	ldr	w10, [x0], #4          ; ①
	add	w8, w8, w10, lsl #1    ; ②
	subs	x9, x9, #1             ; ③
	b.ne	LBB0_2
```

![几条 IR 合成一条 arm64 指令](/img/in-post/llvm-the-shared-backend-and-nvptx-ir-to-arm64.svg)

- ① `ldr w10, [x0], #4`：地址计算、load 合成一条，读完顺带把 `x0` 加 4，这叫后递增寻址。
- ② `add w8, w8, w10, lsl #1`：`* 2` 先变成左移 1 位，再折进 `add` 的操作数。arm64 的加法指令自带移位器，一条做两件事。
- ③ `subs x9, x9, #1`：`i` 从 0 数到 n，变成从 n **倒数到 0**，这是循环强度削减的结果。减法顺便设好标志位，`b.ne` 直接跳，省一条比较。

所有值都在 `w8`、`w10`、`x0`、`x9` 里，没有栈操作：这个循环同时活着的值很少，寄存器分配很轻松。

### 2. 指令调度：顺序决定同时活着几个值

换一个活跃值多的例子。`vadd` 的向量版里，每个线程处理 4 个元素：读 a0–a3，读 b0–b3，加出 s0–s3，写回。同样的运算，两种顺序：

| 顺序 | 同时活着的值，最多 | 访存指令 |
|---|---|---|
| 先读完 8 个，再加，再写 | **8** 个 | 3 条：2 条 4 元素的读，1 条 4 元素的写 |
| 读一对，加，写；重复 4 遍 | **2** 个 | 12 条：8 条单元素的读，4 条单元素的写 |

Table: 同样 4 次加法，两种顺序的寄存器压力与访存条数

同时活着的值有多少，叫**寄存器压力**。第二种压力低，但访存条数是 4 倍，每次读完还要等数据回来才能加。调度器要在两者之间取舍：

- **往前提 load**，可以用别的指令填满等待时间，但值要更早占住寄存器；
- **往后推 load**，压力小了，等待就藏不住。

LLVM 的调度跑两次：寄存器分配之前一次，兼顾压力；分配之后一次，按最终的寄存器再排。NVPTX 只有前一次。

### 3. 寄存器分配：装不下就 spill

沿用第一种顺序。假设只有 6 个寄存器，要放 8 个值：

![8 个值装进 6 个寄存器](/img/in-post/llvm-the-shared-backend-and-nvptx-spill-8-into-6.svg)

- 读完 a0–a3，只剩 2 个空位，放不下 b0–b3。分配器选两个晚一点才用的值 a2、a3，写到内存里腾位置，这就是 **spill**；
- 加出 s0、s1 之后有了空位，再把 a2、a3 读回来；
- 代价是多出 2 次写、2 次读，各 8 字节。

图是示意，只数了数据：真实的 4 元素访存还要求 4 个连续的寄存器，地址也要占寄存器，都没有算进去。

写到哪里，CPU 和 GPU 不同。CPU 上是栈，多半命中 L1。GPU 上是 **local memory**，每个线程私有，但物理上在显存里，经过 L1 / L2 缓存；没有命中时要一直走到显存，几百个时钟。

那么在 GPU 上，这一步由谁来做？**NVPTX 后端不做寄存器分配**。它的目标是一种虚拟指令集，没有物理寄存器可分。WebAssembly、SPIR-V 这些目标也是虚拟指令集的后端同样不做，x86、arm64、AMDGPU 都做。接下来三章顺着 NVIDIA 这条路，看它推到了哪里。

## 五、NVPTX 后端

### 1. 写给后端的三样信息

回到 `vadd.ll` 的头部：

- **`target triple = "nvptx64-nvidia-cuda"`**：目标是 64 位的 NVPTX；
- **`ptx_kernel`**：这个函数是入口；
- **`target datalayout`**：各种类型多大、按多少对齐。`p3:32:32`、`p5:32:32` 说 shared、local 指针是 32 位；没有写到的空间（generic、global）按默认的 64 位。

datalayout 有两个版本。NVPTX 默认只有 `p6`（tensor memory）是 32 位；shared、const、local 也用 32 位指针的版本要打开短指针选项，Triton 用 `nvidia.set_short_ptr()` 打开它。`llc` 会用目标自己的 datalayout 盖掉文件里写的，所以没开这个选项时，后面 PTX 里 shared 的地址仍是 64 位寄存器 `%rd`。

### 2. 地址空间

| 编号 | 名字 | PTX 状态空间 | 对应 CUDA | Triton 里 |
|---|---|---|---|---|
| 0 | generic | 无前缀 `ld` / `st` | 普通指针 | 几乎不用；generic 访存要在运行时判别空间，慢 |
| 1 | global | `ld.global` / `st.global` | `__global__` 参数指向的内存 | `!tt.ptr<T>` 默认下降到这里 |
| 3 | shared | `ld.shared` / `st.shared`、`cp.async…shared` | `__shared__` | `#shared` layout 的缓冲区、`convert_layout` 的 scratch、reduce 的跨 warp 交换 |
| 4 | const | `ld.const` | `__constant__` | 不主动生成 |
| 5 | local | `ld.local` / `st.local` | 局部数组、spill | **spill 去的地方**；Triton IR 不主动生成 |
| 6 | tensor | `tcgen05` 的操作数 | 无 | Blackwell 的 tensor memory |
| 7 | shared::cluster | `ld.shared::cluster`、`mapa` | 线程块集群的分布式共享内存 | Hopper 多 CTA 路径 |
| 101 | param | `ld.param` | kernel 参数 | 每个 kernel 开头读参数 |

Table: NVPTX 的地址空间

### 3. 一个线程走完 `vadd.ptx`

第二章那条 `llc` 命令的输出：

```text title="vadd.ptx"
//
// Generated by LLVM NVPTX Back-End
//

.version 8.0
.target sm_80
.address_size 64

.visible .entry vadd(
	.param .u64 .ptr .global .align 1 vadd_param_0,
	.param .u64 .ptr .global .align 1 vadd_param_1,
	.param .u64 .ptr .global .align 1 vadd_param_2,
	.param .u32 vadd_param_3
)
{
	.reg .pred 	%p<2>;                    // ①
	.reg .b32 	%r<9>;
	.reg .b64 	%rd<8>;

// %bb.0:                               // %entry
	mov.u32 	%r1, %tid.x;               // ②
	mov.u32 	%r2, %ctaid.x;
	ld.param.b32 	%r3, [vadd_param_3];
	mov.u32 	%r4, %ntid.x;
	mad.lo.s32 	%r5, %r2, %r4, %r1;        // ③
	setp.ge.s32 	%p1, %r5, %r3;
	@%p1 bra 	$L__BB0_2;                 // ④
// %bb.1:                               // %body
	ld.param.b64 	%rd4, [vadd_param_0];
	ld.param.b64 	%rd5, [vadd_param_1];
	ld.param.b64 	%rd6, [vadd_param_2];
	mul.wide.s32 	%rd7, %r5, 4;              // ⑤
	add.s64 	%rd1, %rd4, %rd7;
	add.s64 	%rd2, %rd5, %rd7;
	add.s64 	%rd3, %rd6, %rd7;
	ld.global.b32 	%r6, [%rd1];             // ⑥
	ld.global.b32 	%r7, [%rd2];
	add.rn.f32 	%r8, %r6, %r7;
	st.global.b32 	[%rd3], %r8;
$L__BB0_2:                              // %exit
	ret;
}
```

让线程 5、block 2 走一遍，n = 1000：

![一个线程走完 vadd.ptx](/img/in-post/llvm-the-shared-backend-and-nvptx-one-thread-ptx.svg)

1. ① `.reg .b32 %r<9>` 声明了 `%r0` 到 `%r8` 九个 32 位**虚拟寄存器**。它数的是名字，不是用量：基本上每个 SSA 值一个，PTX 允许声明任意多。
2. ② 特殊寄存器的读取直接变成 `mov`。
3. ③ `mad.lo.s32`：`mul` 和 `add` 两条 IR 合成一条乘加，得到 261。
4. ④ 分支用**谓词**：`setp` 把比较结果写进谓词寄存器 `%p1`，`@%p1 bra` 只在它为真时跳。
5. ⑤ `mul.wide.s32 %rd7, %r5, 4`：GEP 里没有写出来的 `× 4` 在这里出现，并且和 `sext` 合成一条 32 位到 64 位的宽乘，得到 1044。三个数组共用这一个偏移。
6. ⑥ `ld.global.b32`：1 号地址空间的 load 变成带 `.global` 的指令。

### 4. 一次读多宽：由谁决定

#### 4.1 普通 `load`：后端看 `align`

把 `vadd` 改成每线程处理 `<4 x float>`，准备两份，只差 `align`：

```llvm title="两份代码只差 align"
%va = load <4 x float>, ptr addrspace(1) %pa, align 16     ; 甲
%va = load <4 x float>, ptr addrspace(1) %pa, align 4      ; 乙
```

{% raw %}
```text title="甲：align 16"
	ld.global.v4.b32 	{%r6, %r7, %r8, %r9}, [%rd1];
	ld.global.v4.b32 	{%r10, %r11, %r12, %r13}, [%rd2];
	...
	st.global.v4.b32 	[%rd3], {%r17, %r16, %r15, %r14};
```
{% endraw %}

```text title="乙：align 4"
	ld.global.b32 	%r6, [%rd1+12];
	ld.global.b32 	%r7, [%rd1+8];
	ld.global.b32 	%r8, [%rd1+4];
	ld.global.b32 	%r9, [%rd1];
	ld.global.b32 	%r10, [%rd2+12];
	...
	st.global.b32 	[%rd3], %r14;
```

![同一个 4 元素 load，align 16 与 align 4](/img/in-post/llvm-the-shared-backend-and-nvptx-align-16-vs-4.svg)

**同样是 `<4 x float>`，`align 16` 发 1 条 128 bit 的读，`align 4` 发 4 条 32 bit 的读**。全函数的 global 访存，甲是 3 条，乙是 12 条，正是上一章那张表的两行。`ld.global.v4.b32` 要求地址是 16 的倍数，后端只有拿到承诺才敢用它。

#### 4.2 承诺错了：运行时报错

图的第三行：`align 16` 没变，但传进来的基址偏了 4 字节。线程 5 要读 84–99，84 除以 16 余 4。编译器已经发了 `v4`，运行时 GPU 报 misaligned address 错误。

#### 4.3 Triton 的 `tt.load` 不走这条路

在 Triton 的 `.llir` 里，找不到 `load <4 x float> … align 16` 这样的 global 访存。`add_kernel` 编出来的是：

```llvm title="add_kernel 的 .llir：第一次读 x（字符串里的换行符已换成真换行）"
%20 = tail call { i32, i32, i32, i32 } asm sideeffect
  "mov.u32 $0, 0x0;
   mov.u32 $1, 0x0;
   mov.u32 $2, 0x0;
   mov.u32 $3, 0x0;
   @$5 ld.global.v4.b32 { $0, $1, $2, $3 }, [ $4 + 0 ];",
  "=r,=r,=r,=r,l,b"(ptr addrspace(1) %17, i1 %14)
```

一段内联 PTX，`v4` 已经写死在字符串里。宽度是 Triton 自己算的：

1. AxisInfo 从 `tt.divisibility` 和下标算出指针有多对齐、多连续；
2. `LoadOpConversion` 调 `getVectorSize`，取 128 / 32 = 4 和连续元素数中较小的一个，再按 mask 能不能整组共用收窄；
3. 用 `PTXBuilder` 拼出 `ld.global.v4.b32`。

为什么不用普通 `load`：Triton 的 load 带 mask，这里 `@$5` 就是谓词，mask 为假时不访存，结果是前面 `mov` 进去的 0。LLVM 的普通 `load` 没有谓词。

- 后果一：LLVM 不参与宽度的决定。`tl.multiple_of` 写错时，仍然是运行时的 misaligned address，但写死宽度的是 Triton。
- 后果二：普通 `load` 加 `align` 在 Triton 里也有，用在 shared memory 上、谓词恒为真的读取，对齐写成向量宽度那么大。这时走的就是 4.1 的路。

`getVectorSize` 怎样算见[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)。

### 5. shared memory 与 barrier

线程之间交换数据要经过 shared memory。例子是 64 个线程两两交换：每个线程读 4 个数，写到 shared memory 里自己的位置；等所有线程写完，再读隔壁线程（线程号异或 1）写的 4 个数。

```llvm title="exchange.ll 的核心"
@smem = internal addrspace(3) global [256 x float] undef, align 16
...
  %ps = getelementptr inbounds <4 x float>, ptr addrspace(3) @smem, i32 %tid
  store <4 x float> %v, ptr addrspace(3) %ps, align 16
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %peer = xor i32 %tid, 1
  %pr = getelementptr inbounds <4 x float>, ptr addrspace(3) @smem, i32 %peer
  %received = load <4 x float>, ptr addrspace(3) %pr, align 16
```

{% raw %}
```text title="exchange.ptx 的对应部分"
	// demoted variable
	.shared .align 16 .b8 smem[1024];
	...
	st.shared.v4.b32 	[%rd6], {%r2, %r3, %r4, %r5};
	bar.sync 	0;
	xor.b32 	%r6, %r1, 1;
	...
	ld.shared.v4.b32 	{%r7, %r8, %r9, %r10}, [%rd8];
```
{% endraw %}

- **线程 5 写字节 80–95，读字节 64–79**，那是线程 4 写的。没有 `bar.sync`，线程 5 读的时候线程 4 可能还没写。
- **3 号地址空间的全局变量变成 `.shared` 声明**：64 线程 × 16 字节 = 1024 字节。「demoted」是说它只被一个 kernel 用，后端把它从模块级挪到了 kernel 内部。
- **这里的 `v4` 由 `align 16` 决定**，和 4.1 是同一条规则。
- **Triton 只声明一个变量 `global_smem`**，大小由 `AllocateSharedMemory` 算出，所有缓冲区是它上面的偏移（[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)）。

### 6. LLVM 不认识的指令：内联 PTX

`mma.sync` 这样的矩阵指令，通用 IR 里没有对应的写法。有两条路：

| 路 | 是什么 | Triton 用它发哪些指令 |
|---|---|---|
| NVVM intrinsic | LLVM 认识的内建函数，知道它读写什么 | `bar.sync`、`ldmatrix`、`cp.async.commit.group` / `wait.group`、不带谓词的 `mapa`、特殊寄存器 |
| 内联 PTX | 一段字符串，LLVM 只替换操作数 | `ld.global` / `st.global`、`mma.sync`、`wgmma`、`cp.async` 的搬运本身 |

Table: Triton 发 GPU 专有指令的两条路

内联 PTX 怎样穿过后端，看两条：

```llvm title="两条内联汇编"
%lid = call i32 asm sideeffect "mov.u32 $0, %laneid;", "=r"()
%x = call i32 asm "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r"(i32 %lid, i32 16)
```

```text title="内联汇编在 PTX 里的样子"
	// begin inline asm
	mov.u32 %r2, %laneid;
	// end inline asm
	mov.b32 	%r3, 16;
	// begin inline asm
	shfl.sync.bfly.b32 %r1, %r2, %r3, 0x1f, 0xffffffff;
	// end inline asm
```

- 约束串 `"=r,r,r"` 说明一个输出、两个输入都放在 32 位寄存器里；`$0`、`$1` 换成虚拟寄存器名，其余文本原样输出。Triton 用一个小库 `PTXAsmFormat.cpp` 拼这些字符串和约束。
- **好处**：新指令、新 dtype 组合先出现在 PTX 里，不用等 LLVM 加 intrinsic。
- **代价**：LLVM 不知道这些指令的语义和延迟，不能合并或替换它们，标了 `sideeffect` 的还不能删除，彼此的先后也不能换。所以 Triton 在 TTGIR 层自己安排矩阵指令和 load 的顺序（[《软件流水》](/triton-compiler-software-pipelining.html)）。

## 六、PTX：虚拟 ISA

### 1. 虚拟在哪里

PTX（Parallel Thread Execution）不是任何一代 GPU 的机器码，是 NVIDIA 定义的**虚拟指令集**：

| 特征 | 在 `vadd.ptx` 里 | 后果 |
|---|---|---|
| 无限虚拟寄存器 | `.reg .b32 %r<9>` | 寄存器分配不在 PTX 层做 |
| 寄存器带类型 | `.b32`、`.b64`、`.pred` | 与 SSA 值大致一一对应，像 LLVM IR 的另一种文本 |
| 保留基本块、标签、谓词分支 | `$L__BB0_2`、`@%p1 bra` | 可读，调试 Triton 编译器时常看这一层 |
| 带版本号和目标 | `.version 8.0`、`.target sm_80` | 下一节讲 |

Table: PTX 作为虚拟 ISA 的特征

### 2. `.version`、`.target`、`--gpu-name` 各管什么

| 写在哪 | 例子 | 含义 | 由谁定 |
|---|---|---|---|
| PTX 文件头 | `.version 8.0` | 用哪一版 PTX 语法，决定哪些指令合法 | `llc` 的 `-mattr=+ptx80` |
| PTX 文件头 | `.target sm_80` | 这段代码**要求**哪种架构的特性 | `llc` 的 `-mcpu=sm_80` |
| `ptxas` 命令行 | `--gpu-name=sm_80` | **生成**哪一代架构的 SASS | 调用 `ptxas` 的人 |

Table: 版本与架构的三个开关

前两项共同限制后端能用的指令：`wgmma` 要 `+ptx80` 与 `sm_90a`，`tcgen05` 要 `+ptx86` 与 `sm_100a`。

### 3. 前向兼容，以及加了 `a` 就不行

cubin 只对一代架构有效。PTX 可以带进新的 GPU：把它嵌在 fatbin 里，驱动遇到没有预先编好的架构时现场编译。但带后缀 `a` 的目标用了那一代特有的指令，不保证往后能跑：

| PTX 的 `.target` | A100（sm_80） | H100（sm_90） | B200（sm_100） |
|---|---|---|---|
| `sm_80` | 能 | 能 | 能 |
| `sm_90a` | 不能 | 能 | 不能 |

Table: 一份 PTX 能在哪些卡上运行

Triton 对 sm_90 及以后一律写 `a`（`sm_arch_from_capability`）。换来的是 `wgmma`、TMA 这些指令；失去前向兼容对它影响不大，因为 Triton 在目标机器上现场编译。

> [!NOTE] Java 经验参照：PTX 与字节码，前向兼容用的是同一招
> 一份与具体机器无关、带版本号的中间形式，分发出去，由目标机上的那一层翻译成机器码。class 文件的 major version 和 PTX 的 `.version` 位置相同，JVM 和 `ptxas` 都按它判断「这条指令我认不认」。老 class 能在新 JVM 上跑，不带后缀的老 PTX 能在新架构上由驱动编译。
>
> 不成立的地方有两处：
>
> - **地位**：字节码是 Java 的主要分发形式，PTX 只是 fatbin 里的后备。SASS 通常已经提前编好打进去，遇到没编过的架构才用 PTX。
> - **反馈**：JVM 的 JIT 边跑边采 profile，还能去优化重编；驱动对 PTX 的编译是一次性的翻译，没有「跑热了会更快」。

## 七、`ptxas`：第二个编译器

### 1. `ptxas` 做什么

#### 1.1 分工

核心问题的第一问在这里回答：**物理寄存器由 `ptxas` 分配，不够时也由它决定 spill 哪些值**。`ptxas` 把 PTX 编成某一代架构的 SASS，是一个完整的后端：

| 工作 | LLVM NVPTX | `ptxas` |
|---|---|---|
| 指令选择 | 做（IR → PTX 指令） | 再做一次（PTX → SASS，一条 PTX 可能拆成多条 SASS） |
| 指令调度 | 粗略（PTX 层） | **最终的**：按 SASS 的延迟与发射端口排序，写好等待信息 |
| 寄存器分配 | **不做**（虚拟寄存器直出） | **做**：每线程最多 255 个，超出则 spill 到 local memory |
| 谓词与分支 | 保留 PTX 谓词 | 转成 SASS 的谓词与分支，处理分歧后的重新汇合 |
| 常量传播、死代码 | 做过了 | 再做一遍（默认 `-O3`） |

Table: LLVM NVPTX 与 `ptxas` 的分工

#### 1.2 读 `ptxas -v` 的输出

`-v` 在 stderr 打印每个 kernel 的资源用量，格式是：

```text title="ptxas -v 的资源用量输出格式（字母是占位）"
ptxas info    : Compiling entry function 'matmul_kernel' for 'sm_80'
ptxas info    : Function properties for matmul_kernel
    N bytes stack frame, M bytes spill stores, K bytes spill loads
ptxas info    : Used R registers, S bytes smem, C bytes cmem[0]
```

- `Used R registers`：每线程的寄存器数；
- `spill stores` / `spill loads`：非零就是有 spill。第四章那张图如果真的发生，两项都会是 8：写出 2 个 4 字节的值，读回 2 个；
- Triton 调用时传了 `-v`，但默认不打印这段日志，`TRITON_DUMP_PTXAS_LOG=1` 才打。

### 2. `n_regs` 与 `n_spills` 从哪来

`CompiledKernel.n_regs` / `n_spills` 不是从这段日志解析的，是 kernel **加载**时用驱动 API 查出来的（`driver.c` 的 `loadBinary`）：

```c title="loadBinary 里查 n_regs 与 n_spills（省去错误检查）"
cuFuncGetAttribute(&n_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fun);
cuFuncGetAttribute(&n_spills, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fun);
n_spills /= 4;    // 字节 → 32 位字
```

所以 `n_spills` 精确地说是**每线程的 local memory 用量**，以 4 字节计，spill 是它的主要来源。a2、a3 两个值占 8 字节，`n_spills` = 2。`autotune` 的 `prune_configs_by` 可以按这两个数淘汰配置。

### 3. 寄存器数决定能驻留几个 block

寄存器用多了，即使没有 spill 也有代价。一个 SM 同时驻留多少线程，叫 **occupancy**。一个 warp 等显存时，SM 换另一个 warp 来跑；驻留的 warp 越多，等待越容易被盖住。而驻留的线程要一起分 SM 的寄存器，A100 每个 SM 有 65536 个 32 位寄存器：

![一个 SM 的寄存器能放几个 block](/img/in-post/llvm-the-shared-backend-and-nvptx-sm-register-file.svg)

$$\text{驻留 block 数} \le \left\lfloor \frac{65536}{\text{每线程寄存器数} \times 32 \times \text{num\_warps}} \right\rfloor$$

每线程从 128 个涨到 255 个，驻留的 block 从 4 个降到 2 个。这只是寄存器这一项的上限，shared memory 和 SM 的 warp 槽位也会限制驻留数，见《GPU Kernel 工程》的《GPU 为什么这样设计》。

### 4. Triton 侧的杠杆

Triton 不能指定「用多少寄存器」。它能做的，是在 `ptxas` 之前减少**同时活着的值**：

| 杠杆 | 机制 | 放到第四章的图里 |
|---|---|---|
| `num_warps` | 每线程持有的元素数 = 张量元素数 / (32 × num_warps)<br/>最直接；代价是 warp 间同步与 shared memory 用量 | 翻倍后每线程只有 2 对元素，8 个值变 4 个，6 个寄存器够用 |
| `num_stages` | 软件流水多一个 stage，就多一组在飞的 load 目标（寄存器或 shared memory 缓冲） | 少一组提前读进来等着的值 |
| tile 大小、累加器精度 | `[128, 128]` 的 f32 累加器在 4 warp 上是每线程 128 个寄存器，f16 减半 | 要加的元素变少 |
| layout 选择 | `RemoveLayoutConversions` 决定哪些值以哪种 layout 活跃（[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)） | 避免同一个值存两份 |
| `maxnreg` 编译选项 | 生成 PTX 的 `.maxnreg N`，`ptxas` 必须遵守 | 相反方向：把 6 改得更小，保 occupancy，可能增加 spill |

Table: Triton 侧控制寄存器压力的杠杆

> [!NOTE] Java 经验参照：能拧的旋钮都在编译器之前
> JVM 这边也没有「给我分配 12 个寄存器」这种开关：C2 的寄存器分配不对外，能影响最终机器码的只有间接手段：把方法改小到内联阈值以内、避开 megamorphic 调用点、少建短命对象让逃逸分析能消掉它们；`-XX:MaxInlineSize` 这类参数改的也是编译器的决策条件，不是它的输出。上面这张表是同一种东西：`num_warps`、`num_stages`、tile 大小、layout 决定的是「同时活着的值有多少」，`ptxas` 拿到 PTX 时能做的只剩把它们塞进 255 个寄存器。
>
> 不成立的地方：JVM 可以在运行时发现编译得不好而去优化、重编一次；Triton 的 cubin 编出来就定死了，想换一个决定只能换一组参数重新编译（或者直接手改 IR 再喂回去，这是编译器开发者才会用的做法）。

## 八、AMDGPU 对照

### 1. 同一个 `vadd`

把线程坐标换成 AMD 的 intrinsic，调用约定换成 `amdgpu_kernel`，每组线程数固定为 128：

```llvm title="vadd_amd.ll 与 vadd.ll 不同的几行"
target triple = "amdgcn-amd-amdhsa"

define amdgpu_kernel void @vadd(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c, i32 %n) #0 {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %bid = call i32 @llvm.amdgcn.workgroup.id.x()
  %i0 = mul i32 %bid, 128
  ...
attributes #0 = { "amdgpu-flat-work-group-size"="128,128" }
```

```bash title="用 llc 编 AMDGPU"
llc -O2 -march=amdgcn -mcpu=gfx942 vadd_amd.ll -o -
```

```text title="vadd 的 GCN 汇编（节选，圈号是加的）"
vadd:                                   ; @vadd
; %bb.0:                                ; %entry
        s_load_dword s0, s[4:5], 0x18            ; ①
        v_and_b32_e32 v0, 0x3ff, v0
        v_lshl_or_b32 v0, s8, 7, v0
        s_waitcnt lgkmcnt(0)                     ; ②
        v_cmp_gt_i32_e32 vcc, s0, v0
        s_and_saveexec_b64 s[0:1], vcc           ; ③
        s_cbranch_execz .LBB0_2
; %bb.1:                                ; %body
        s_load_dwordx4 s[0:3], s[4:5], 0x0
        s_load_dwordx2 s[6:7], s[4:5], 0x10
        v_ashrrev_i32_e32 v1, 31, v0
        v_lshlrev_b64 v[0:1], 2, v[0:1]
        s_waitcnt lgkmcnt(0)
        v_lshl_add_u64 v[2:3], s[0:1], 0, v[0:1]
        v_lshl_add_u64 v[4:5], s[2:3], 0, v[0:1]
        global_load_dword v6, v[2:3], off
        global_load_dword v7, v[4:5], off
        v_lshl_add_u64 v[0:1], s[6:7], 0, v[0:1]
        s_waitcnt vmcnt(0)
        v_add_f32_e32 v2, v6, v7
        global_store_dword v[0:1], v2, off
.LBB0_2:                                ; %exit
        s_endpgm
...
; TotalNumSgprs: 15                                ; ④
; NumVgprs: 8
; ScratchSize: 0
; Occupancy: 8
```

线程 5、block 2 的下标在第三条算出：`v_lshl_or_b32 v0, s8, 7, v0` 是 `(2 << 7) | 5` = 261，和 NVIDIA 上的 `mad.lo.s32` 是同一步。

### 2. LLVM 自己做到机器码

| 汇编里的痕迹 | 说明什么 | NVIDIA 上由谁做 |
|---|---|---|
| ① `s0`、`v0` 是**物理**寄存器：标量 SGPR、向量 VGPR | 寄存器分配已经完成 | `ptxas` |
| ② `s_waitcnt`：等 load 的数据到齐 | 访存是异步的，等待由编译器插入 | `ptxas` 在 SASS 里写等待信息，硬件照做 |
| ③ `s_and_saveexec_b64`：改 exec mask，关掉越界的线程 | SIMT 的分歧由编译器显式处理 | `ptxas` 与硬件 |
| ④ `NumVgprs: 8`、`ScratchSize: 0`、`Occupancy: 8` | 寄存器数、spill、驻留数直接打印 | `ptxas -v` 才有寄存器数和 spill |

Table: 同一个 `vadd`，AMDGPU 后端多做的事

AMDGPU 后端也说明：不做寄存器分配不是 GPU 的特点，是因为 NVPTX 的目标是虚拟 ISA。

### 3. 对 Triton 的影响

Triton 的 AMD 后端（`third_party/amd`）没有 `ptxas` 这一级黑盒：`make_llir` → `make_amdgcn`（LLVM 直接出 ISA 汇编）→ `make_hsaco`（汇编，再用 `lld` 链接成可加载的对象）。寄存器压力在 LLVM 自己的 dump 里就能看到。它跑 `-O3` 时也传了目标架构，有 TargetMachine，和下一章 NVIDIA 路径不同。完整流水线见[《AMD 后端》](/triton-compiler-amd-backend-one-matmul-on-gfx942.html)。

## 九、Triton 怎样用 LLVM

### 1. 先看 `add_kernel` 编出来什么

`c = x + y`，一块 1024 个元素，4 个 warp，Triton v3.8.0 编给 sm_80：

```python title="add_kernel 的主体"
offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
mask = offset < n_elements
x = tl.load(x_ptr + offset, mask=mask)
y = tl.load(y_ptr + offset, mask=mask)
tl.store(out_ptr + offset, x + y, mask=mask)
```

```llvm title="add_kernel.llir：下标与边界（节选，省去调试信息）"
  %7 = tail call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %8 = shl i32 %7, 10
  %9 = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %10 = shl nuw nsw i32 %9, 2
  %11 = and i32 %10, 508
  %12 = or disjoint i32 %11, %8
  %13 = or disjoint i32 %12, 512
  %14 = icmp slt i32 %12, %3
  %15 = icmp slt i32 %13, %3
```

```text title="add_kernel.ptx：文件头与第一次读 x（节选，省去行号）"
.version 8.8
.target sm_80
...
.reqntid 128
...
	mov.u32 %r1, 0x0;
	mov.u32 %r2, 0x0;
	mov.u32 %r3, 0x0;
	mov.u32 %r4, 0x0;
	@%p1 ld.global.v4.b32 { %r1, %r2, %r3, %r4 }, [ %rd1 + 0 ];
```

和手写的 `vadd` 对照：

- **坐标**：同样读 `ctaid` 和 `tid`。每块 1024 个元素，`block × 1024` 写成左移 10 位。
- **每线程 8 个元素，分两组**：线程 5、block 0，`%12` = 5 × 4 = 20，第一组是元素 20–23；`%13` = 20 + 512 = 532，第二组是 532–535。
- **边界**：每组一个谓词，`%14`、`%15`。这里 `n_elements` 是 16 的倍数，4 个元素要么都在界内要么都不在，才能共用一个。
- **访存**：第五章那段内联 PTX，`$0` 到 `$3` 换成了 `%r1` 到 `%r4`，`$5` 换成谓词 `%p1`。
- **仍然没有寄存器数量**：`.llir` 和 `.ptx` 里都只有名字。

这三样东西由 `third_party/nvidia/backend/compiler.py` 的三个函数依次产出：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 520}}}%%
%% 图：TTGIR 经 make_llir、make_ptx、make_cubin 变成 cubin：每一步的输入输出，以及 Triton 在标准流程上改动的地方
flowchart TB
    ttgir["TTGIR（MLIR，TritonGPU 方言）"]
    subgraph llir["make_llir：输出 .llir"]
        direction TB
        a1["<b>MLIR pass（结果仍是 MLIR，LLVM 方言）</b><br/>scf→cf、AllocateSharedMemory、TritonGPUToLLVM、NVGPUToLLVM、nvvm→llvm 方言"]
        a2["llvm.to_module：MLIR LLVM 方言 → 真正的 llvm::Module（translateModuleToLLVMIR）"]
        a3["attach_datalayout(triple=nvptx64-nvidia-cuda, sm_80, +ptx88)；set_short_ptr"]
        a4["link_extern_libs：链接 libdevice（数学函数的 LLVM bitcode）"]
        a5["<b>optimize_module(O3)：标准流水线，改四处</b><br/>• 没有 TargetMachine<br/>• 拆 struct φ<br/>• sm_80 关 SLP<br/>• 关 slp-copyable-elements"]
        a1 --> a2 --> a3 --> a4 --> a5
    end
    subgraph ptx["make_ptx：输出 .ptx"]
        b1["translate_to_asm：parseIR → createTargetMachine(sm_80, +ptx88) → addPassesToEmitFile（后端）"]
        b2["正则改 .version / .target；去掉 debug 标志"]
        b1 --> b2
    end
    subgraph cubin["make_cubin：输出 cubin，寄存器在这里分配"]
        c1["写临时 .ptx；subprocess ptxas -lineinfo -v --gpu-name=sm_80 …；读回 .o"]
    end
    ttgir --> llir --> ptx --> cubin --> bin["cubin（bytes）→ 缓存 → cuModuleLoadData"]

    classDef mlir fill:#dde9f7,stroke:#2e6da4
    classDef llvm fill:#e6f2e6,stroke:#3a7d44
    classDef nv fill:#fdf1d6,stroke:#b9770e
    class ttgir,a1 mlir
    class a2,a3,a4,a5,b1,b2 llvm
    class c1 nv
```

### 2. `make_llir`：标准 O3，改了四处

```cpp title="python/src/llvm.cc 的 optimize_module（节选）"
auto it = options.find("slp-copyable-elements");              // ④
if (it != options.end())
  *static_cast<llvm::cl::opt<bool> *>(it->second) = false;
...
PipelineTuningOptions tuningOptions;
tuningOptions.LoopUnrolling = true;
tuningOptions.LoopInterleaving = true;
tuningOptions.LoopVectorization = true;
tuningOptions.SLPVectorization = !disable_slp_vectorizer;      // ①
std::unique_ptr<TargetMachine> targetMachine = nullptr;
if (!arch.empty() && pluginFile.empty())
  targetMachine = createTargetMachine(mod, arch, enable_fp_fusion, features);   // ② NVIDIA 路径 arch 为空
PassBuilder pb(targetMachine.get(), tuningOptions, std::nullopt, instrCbPtr);
...
pb.registerVectorizerStartEPCallback([&](FunctionPassManager &fpm, OptimizationLevel level) {
  fpm.addPass(BreakStructPhiNodesPass());                     // ③
  fpm.addPass(InstCombinePass());
});
mpm.addPass(pb.buildPerModuleDefaultPipeline(opt));           // 标准 O3
mpm.run(*mod, mam);
```

| 改动 | 做法 | 为什么 |
|---|---|---|
| ① SLP 向量化器有时关掉 | `make_llir` 传 `disable_slp_vectorizer`：sm_80 上总是关；sm_90 上，TTGIR 同时含 `bf16` 和 `tt.reduce` 时关 | sm_80：`ptxas` 拒绝它生成的某种 PTX<br/>sm_90：SLP 会重排有序的 fadd 归约（llvm/llvm-project#203741），Triton 钉的 LLVM 早于上游修复 |
| ② 没有 TargetMachine | NVIDIA 路径不传 `arch` | 中端不知道目标是 NVPTX，向量宽度、指令代价都用默认值，`memcpy` 一类库函数的识别也关掉。源码注释承认 SLP 因此可能生成过宽的向量 |
| ③ 拆 struct φ | 在向量化之前插入 `BreakStructPhiNodesPass` | Triton 把一个线程持有的张量写成大 struct，循环携带值就是 struct 类型的 φ，标准优化对它很弱，拆成标量 φ 才好优化 |
| ④ 关 `slp-copyable-elements` | 直接改 LLVM 的命令行选项 | 3.8 的临时做法，绕开它触发的一个 `ptxas` bug |

Table: Triton 在标准 `-O3` 上的四处改动

其余是 `buildPerModuleDefaultPipeline(O3)`，和 clang 编 C++ 用的是同一套默认流水线。①、④ 都是「后面那个编译器有 bug，前面这个让路」。

另外两点：

- **`.llir` dump 是优化之后的 LLVM IR**：`asm["llir"]` 里是 O3 跑完的结果。要看优化前的，用 `MLIR_ENABLE_DUMP=1` 看 MLIR LLVM 方言那一步（[《编译器开发者的工作台》](/ml-compiler-developer-workbench.html)）。
- **libdevice**：`tl.exp`、`tl.sin` 这些数学函数不是 PTX 指令，是 NVIDIA 以 LLVM bitcode 提供的库函数（`libdevice.10.bc`，随 Triton 打包）。`link_extern_libs` 把它链进来，之后 O3 会把这些函数内联。

### 3. `make_ptx`：出 PTX，再改三处文本

`translate_to_asm` 建一个 NVPTX 的 TargetMachine，跑后端，得到 PTX。然后用三个正则改文本：

| 改什么 | 为什么 |
|---|---|
| `.version` 改成 `ptxas` 对应的版本 | 传给 LLVM 的特性是 `min(90, 版本)`，因为这份 LLVM 最高只认到 9.0。Blackwell 用的 `ptxas` 13.3 对应 9.3，LLVM 按 `+ptx90` 生成，文件头再改回 9.3。sm_80 用 12.9，对应 8.8，不受上限影响 |
| `.target` 的数字改成实际架构 | capability 是 107 时，交给 LLVM 的是 `sm_100a`，要改回 `sm_107a` |
| 去掉 `.target` 行里的 `debug` | 留着它，`ptxas` 就不优化代码 |

Table: `make_ptx` 对 PTX 文本的三次替换

### 4. `make_cubin`：起一次 `ptxas`

```text title="make_cubin 拼的 ptxas 命令行（方括号是有条件的）"
ptxas -lineinfo [--fmad=false] -v [--opt-level 0] --regAllocOptLevel=2 [ptx_options…] --gpu-name=sm_80 <tmp>.ptx -o <tmp>.ptx.o
```

- `-lineinfo`：把 `.loc` 行号带进 cubin，Nsight Compute 用。`TRITON_DISABLE_LINE_INFO=1` 时改成 `-lineinfo -suppress-debug-info`。
- `--fmad=false`：`enable_fp_fusion=False` 时，禁止 `ptxas` 把分开的乘加合成 FMA。同一个选项也传给 `make_ptx`，控制 LLVM 后端是否合成。默认都允许，这是 Triton 与 PyTorch eager 结果有微小差异的来源之一。
- `--opt-level 0`：调试开关 `knobs.nvidia.disable_ptxas_opt` 打开时用，让 SASS 与 PTX 基本对应；同时 `-lineinfo` 换成 `-g`，带完整调试信息。性能极差，不要用来控制寄存器。
- `--opt-level 1`：打开 consan 或 fpsan 检查时用，绕开 `ptxas` 对大 kernel 的一个误编译。
- `--regAllocOptLevel=2`：源码注释说是绕开 `ptxas` 13.x 的一个 bug。
- `--gpu-name`：`sm_80`、`sm_90a`、`sm_100a` 等。

`ptxas` 是闭源的二进制，随 Triton 的 wheel 一起发布（`third_party/nvidia/backend/bin/ptxas`），不依赖系统装的 CUDA，所以 Triton 不需要 `nvcc`。它带了两个版本：Blackwell 用 13.3.33，其余用 12.9.86（`cmake/nvidia-toolchain-version.json`），源码注释说 13.x 在 Hopper 上有 bug。

### 5. Triton 用哪一份 LLVM

不是发布版，是 `triton-lang/llvm-project` 这个 fork 上的一个 commit，写在 `cmake/llvm-info.json` 的 `llvm_hash` 里。v3.8.0 是 `5f07f818`：

- 基点是 LLVM main 分支 2026-06-01 的一个提交，那时版本号还是 23.0.0git；
- 上面加了 4 个为 Triton 3.8 回移的补丁；
- 所以它比本文用的 23.1.1 **旧**。个别 pass 的行为会有差别，上面 ① 里那个上游已修、Triton 还要绕开的 bug 就是一例。

钉 main 上的 commit 而不用发布版，是因为 Triton 要用 MLIR 和 NVPTX 后端的新特性（新架构的指令、新的 PTX 版本）。`llvm-info.json` 里每个平台一个 sha256，构建时下载预编译包。

> [!NOTE] 单独测 Triton 的 LLVM pass
> `bin/triton-llvm-opt.cpp` 是 Triton 自带的一个 `opt`，注册了 `BreakStructPhiNodesPass` 等 Triton 自己的 LLVM pass，用来单独测试它们。

## 十、本文小结

1. **IR**：容器是 Module → Function → BasicBlock → Instruction，可引用的东西都是 `Value`。指针只带地址空间，GEP 算地址。attribute 和 flag 是语义承诺，metadata 是可丢弃的提示。
2. **中端**：`-O2` 在 LLVM 23.1.1 上是 119 项的 pass 树，分规范化、内联与标量优化、向量化、收尾四段。对 `sum` 跑了 124 次 pass，真正改动 IR 的 33 次。
3. **后端**：指令选择把几条 IR 合成一条；调度的顺序决定同时活着几个值；寄存器分配装不下就 spill。8 个值装进 6 个寄存器，要写出、读回各 2 个。
4. **NVPTX**：地址空间 1 / 3 / 5 是 global / shared / local。普通 `load` 的宽度由 `align` 决定；Triton 访问 global memory 的 `tt.load` 不走这条路，自己算好宽度，写死在内联 PTX 里。
5. **PTX**：虚拟 ISA，寄存器只有名字。`.target` 是代码要求的架构，`--gpu-name` 决定生成哪一代的 SASS；带 `a` 的目标不能前向兼容。
6. **`ptxas`**：第二个编译器，分配物理寄存器、决定 spill。每线程 128 个寄存器时，A100 一个 SM 能驻留 4 个 4-warp 的 block；255 个时只剩 2 个。
7. **Triton 的杠杆**都是间接的：`num_warps`、`num_stages`、tile 大小、layout 减少同时活着的值；`maxnreg` 保 occupancy，可能增加 spill。
8. **AMDGPU** 后端由 LLVM 一直做到机器码，寄存器数、spill、occupancy 直接打印。
9. **Triton 的三步**：`make_llir` 跑标准 O3，改四处；`make_ptx` 出 PTX，改三处文本；`make_cubin` 起一次 `ptxas`。它用的 LLVM 是自己 fork 上的一个 commit，比 23.1.1 旧。

LLVM 只有一层 IR，指令集合是固定的。MLIR 把这套基础设施推广：IR 的内容由方言定义，形状（Operation、Region、Block、Value、Type、Attribute）由框架定义，pass、模式改写、打印、解析、验证全部通用。Triton 的 TTIR 和 TTGIR 就是两个 MLIR 方言。[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)讲这些数据结构，最后读 `TritonOps.td` 里 `tt.load` 的定义。

## 十一、自测

1. 手写的 `vadd`，线程 7、block 1，每 block 128 个线程，`n = 1000`。它读 `a` 的哪个字节偏移？`%p1` 是真还是假？

   <details markdown="1"><summary>答案</summary>
   i = 1 × 128 + 7 = 135，字节偏移 135 × 4 = 540。135 ≥ 1000 不成立，`%p1` 为假，不跳，继续执行。
   </details>

2. 下面两行 LLVM IR 在 NVPTX 上分别生成什么访存指令？`%p` 是 `ptr addrspace(1)`，目标 sm_80。

   ```llvm title="自测：两行 load 的对齐"
   %v = load <2 x i32>, ptr addrspace(1) %p, align 8
   %w = load <2 x i32>, ptr addrspace(1) %p, align 4
   ```

   <details markdown="1"><summary>答案</summary>
   第一行：一条 {% raw %}`ld.global.v2.b32 {%r1, %r2}, [%rd]`{% endraw %}（64 bit 向量访存需要 8 字节对齐，满足）。第二行：两条 `ld.global.b32`，第二条地址 `[%rd+4]`。对齐只有 4 字节，后端拆成标量。向量类型本身不保证向量指令，`align` 才是决定因素。这是普通 `load` 的规则；Triton 的 `tt.load` 访问 global memory 时自己写死宽度。
   </details>

3. Triton 的 `make_llir` 在 NVIDIA 路径上调 `-O3` 时不传 TargetMachine。这会让哪类优化拿不到正确信息？SLP 向量化器在哪些情况下被关掉？

   <details markdown="1"><summary>答案</summary>
   所有依赖 `TargetTransformInfo` 成本模型的优化：向量化器不知道目标的向量宽度和指令代价，内联、循环展开的代价估计也用默认值。SLP 在 sm_80 上总是关掉，因为 `ptxas` 拒绝它生成的某种 PTX；在 sm_90 上，TTGIR 同时含 `bf16` 和 `tt.reduce` 时关掉，绕开重排有序 fadd 归约的 bug。其余情况保留：源码注释说关掉它会让性能退步，因为它顺带做了一些有益的调度。
   </details>

4. 一个 Triton kernel 编出来 `n_spills = 48`。列出三个不改算法、能减少 spill 的 Triton 侧改动，并说明各自通过什么机制起作用。

   <details markdown="1"><summary>答案</summary>
   (1) 增大 `num_warps`（如 4 → 8）：每线程持有的张量元素减半，活跃寄存器减半，最直接。(2) 减小 `num_stages`（如 4 → 3）：软件流水每多一个 stage 就多一组等待中的 load 目标（寄存器或 shared memory）与相应的地址寄存器。(3) 减小 tile（`BLOCK_M` / `BLOCK_N`）：累加器 `[BLOCK_M, BLOCK_N]` f32 是最大的寄存器消耗者，在 4 warp 上 `[128, 128]` 是每线程 128 个寄存器。另外：设 `maxnreg` 不减少 spill，反而可能增加（它限制寄存器数以保 occupancy）；改 layout 提示（如避免一次 `convert_layout` 让两份 layout 同时活跃）是[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)的手段。
   </details>

5. 每线程用 200 个寄存器，`num_warps = 4`，A100 的一个 SM 最多驻留几个 block？改成 `num_warps = 8`，假设每线程降到 100 个，又是几个？

   <details markdown="1"><summary>答案</summary>
   200 × 128 = 25600，65536 / 25600 = 2.56，取整是 2 个 block，256 个线程。改成 8 warp：100 × 256 = 25600，还是 2 个 block，但每个 block 有 256 个线程，驻留的线程变成 512 个，多了一倍。
   </details>

6. 为什么 Triton 的 `mma.sync` 用内联 PTX 而不是 LLVM 的 `llvm.nvvm.mma.*` intrinsic？这个选择让 LLVM 失去了什么能力，Triton 在哪一层把它补回来？

   <details markdown="1"><summary>答案</summary>
   新指令、新 dtype 组合往往先出现在 PTX 里，LLVM 的 intrinsic 定义滞后；内联 PTX 让 Triton 不依赖 LLVM 版本就能用新指令，也能精确控制指令文本。失去的是 LLVM 对这些指令的理解：不知道语义和延迟，不能合并、替换，标了 `sideeffect` 的也不能删除或交换先后。Triton 在 TTGIR 层补回调度：`ReorderInstructions`、流水线的 stage 分配，都是在更高一层安排指令顺序（[《软件流水》](/triton-compiler-software-pipelining.html)）。
   </details>

7. 同一份 `.target sm_80` 的 PTX，用 `--gpu-name=sm_80` 和 `--gpu-name=sm_90` 各编一次，寄存器用量可能不同吗？反过来，`.target sm_90a` 的 PTX 能编给 sm_80 吗？为什么 Triton 的编译缓存 key 里要包含 `ptxas` 的版本（`backend.hash()` 返回 `f'{ptxas_version}-{arch}'`）？

   <details markdown="1"><summary>答案</summary>
   可能不同：SASS 的指令、延迟和分配策略随架构变化。反过来不行：`sm_90a` 要求 Hopper 特有的指令，sm_80 没有。缓存 key 含 `ptxas` 版本，是因为**同一份 PTX 在不同版本的 `ptxas` 下生成不同的 cubin**，换了 `ptxas` 就该重新编译；`arch` 在 key 里，是因为 cubin 只对一代架构有效。
   </details>

[^q0]: `ptxas` 做的。LLVM 的 NVPTX 后端目标是虚拟 ISA，不做寄存器分配：它输出的 PTX 用无限多的虚拟寄存器（`.reg .b32 %r<N>`，数的是名字），把物理寄存器的分配和最终的指令调度留给 NVIDIA 的闭源工具 `ptxas`。寄存器不够时，`ptxas` 把值 spill 到 local memory（地址空间 5，物理上在显存，走 L1 / L2），`ptxas -v` 的 `spill stores` / `spill loads` 报告这一点。对照 AMDGPU 后端：LLVM 自己分配 VGPR，直接打印 `NumVgprs`、`ScratchSize` 与 `Occupancy`。详见[第四章](#四后端三件事)与[第七章](#七ptxas第二个编译器)。

[^q1]: 在 Triton 流水线的最后一步 `make_cubin`。`make_llir` 产出 LLVM IR（O3 优化过，仍是 SSA），`make_ptx` 产出 PTX（仍是虚拟寄存器），`make_cubin` 把 PTX 写进临时文件，以 `ptxas -lineinfo -v --regAllocOptLevel=2 --gpu-name=sm_XX` 起子进程，读回 cubin。所以 `.llir` 与 `.ptx` 两层 dump 里都看不到寄存器数量；`n_regs` / `n_spills` 是 kernel 加载时用 `cuFuncGetAttribute` 查出来的。详见[第七章](#七ptxas第二个编译器)与[第九章](#九triton-怎样用-llvm)。

[^q2]: 不能指定，能间接影响。`ptxas` 拿到的 PTX 已经基本固定了有多少值要用，它决定怎么把它们塞进 255 个寄存器。减少同时活着的值的手段都在它之前：`num_warps` 翻倍，每线程持有的元素减半；`num_stages` 减一，在飞的 load 目标少一组；tile 变小，累加器变小（`[BLOCK_M, BLOCK_N]` 的 f32 在 4 warp 上是每线程 `BLOCK_M × BLOCK_N / 128` 个寄存器）；layout 的选择决定有多少个值以多少种 layout 同时活跃。直接作用于 `ptxas` 的只有 `maxnreg`：它限制每线程的寄存器数，超出就 spill，是用来保 occupancy 的，不是减 spill 的。详见[第七章](#七ptxas第二个编译器)。
