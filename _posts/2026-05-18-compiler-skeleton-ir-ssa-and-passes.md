---
layout: post
series: ml-compilers
title: "ML 编译器内部（01）：编译器的骨架——IR、SSA 与 pass"
subtitle: "The Skeleton of a Compiler: IR, SSA and Passes"
tags: [Compiler, LLVM, MLIR, Triton, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-18
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 LLVM 23.1.1（2026-09-08）、Triton v3.8.0（2026-08-28）发布于本文日期之后。

一个 Triton kernel 从 `@triton.jit` 下面的 Python 函数变成 GPU 上跑的 cubin，中间经过六层表示、几十个 pass。要读懂这些 pass 各自在做什么，先要有一套词汇：IR、SSA、数据流分析、pass、lowering。它们来自 1970 年代以来的编译器研究，LLVM 把它们做成了工业标准，MLIR 又把它们推广到任意抽象层级。这一篇讲这套词汇，每个概念都在一段真实的 IR 上看一遍，不需要 GPU，也不需要先懂 MLIR。

同一行 `a * b + c`，在两层 IR 里长得很不一样。左边的标量指令一次处理一个数，右边的 op 一次处理一整块（只留运算，省去取数和存数）：

```text title="a * b + c 在两层 IR 里（示意）"
LLVM IR                              Triton 的 TTIR
%t = fmul float %x, %y               %t = arith.mulf %a, %b : tensor<128x64xf32>
%o = fadd float %t, %z               %o = arith.addf %t, %c : tensor<128x64xf32>
```

贯穿本文的核心问题是：

> **`a * b + c` 这一行代码在 LLVM 里是两条标量指令；同样这一行在 Triton 里是两个块级 op，操作 `tensor<128x64xf32>`。两者的「优化」分别指什么？[^q0] 为什么后者的优化空间不能在前者上做出来？[^q1]**

## 一、总览

本文按**一个编译器 = IR + pass + lowering** 组织。先看 IR 长什么样，为什么要写成 SSA；再看怎样在 IR 上推理、改写，以及许多改写怎样排先后；然后看 IR 一层层往下翻时每层丢掉什么。最后把例子换成张量，回答 ML 为什么要在 LLVM 之上再加几层 IR。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：sum 从源码走到机器码，先看 IR 长什么样，再看怎样推理和改写，然后看每下降一层丢掉什么；最后换成张量，回答 ML 为什么要多加几层 IR
flowchart TB
    C2["<b>编译器的三段（第二章）</b><br/>• 前端、中端、后端以 IR 为界，M × N 变成 M + N<br/>• 四条命令把 sum 从 C 走到汇编<br/>• JIT 多知道一件事：这次调用的实参<br/>• nvcc 有两级后端：LLVM 出 PTX，ptxas 出 SASS"]
    subgraph GIR["IR：把变量变成不会被改写的值，推理才容易（第三、四章）"]
        direction TB
        C3["<b>IR 的形态（第三章）</b><br/>• 树拆成一串指令，再按跳转切成基本块<br/>• -O0 的 IR 里 s 是一个内存槽，被写了 4 次<br/>• 抽象层级决定能做什么优化"]
        C4["<b>SSA（第四章）</b><br/>• 0、6、8、16 从同一个槽变成每轮一个值<br/>• 汇合处不知道取哪个，用 φ 按来路选<br/>• φ 只放在支配边界上<br/>• MLIR 用 Block 参数做同一件事"]
        C3 -->|"同一个槽反复改写，查不清谁定义了它"| C4
    end
    subgraph GPASS["pass：先证明，再改写，再排好先后（第五到七章）"]
        direction TB
        C5["<b>数据流分析（第五章）</b><br/>• 格、传递函数、汇合、方向，加不动点迭代<br/>• 活跃变量：循环后只有 s 还有用<br/>• 常量传播：i 第一轮像是 0，回边一到就被推翻<br/>• 结论一定安全，但可能偏保守"]
        C6["<b>经典优化（第六章）</b><br/>• 常量折叠、CSE、DCE、LICM、内联，各在 opt 上跑一遍<br/>• 外提 load 要先证明没有 store 写到它<br/>• canonicalization 求唯一，不求更快"]
        C7["<b>pass 与 pass manager（第七章）</b><br/>• 改了 CFG，旧的支配树就作废<br/>• 先内联再外提，乘法从 6 次降到 4 次<br/>• make_ttir 就是一个有序列表"]
        C5 -->|"有了证明，才敢改 IR"| C6
        C6 -->|"一个改写给下一个创造机会"| C7
    end
    subgraph GML["下降：信息丢了就找不回来，所以 ML 要多加几层（第八、九章）"]
        direction TB
        C8["<b>lowering 与渐进式下降（第八章）</b><br/>• sum 在四层里各长什么样<br/>• 元素 #91;3, 5#93; 从张量元素变成一个寄存器<br/>• 优化做在信息还在的最高一层"]
        C9["<b>ML 为什么需要自己的编译器（第九章）</b><br/>• a * b + c：两层 IR 并排看<br/>• 融合、layout、矩阵指令、内存规划要靠张量语义<br/>• GPU 多出线程映射这一维<br/>• 图编译器、kernel 编译器、通用后端叠着用"]
        C8 -->|"张量语义在哪一层丢掉"| C9
    end
    C2 -->|"三段靠 IR 接起来，先看它长什么样"| C3
    C4 -->|"每个值只有一个定义，可以沿 use-def 链推理"| C5
    C7 -->|"同一层改写够了，往下翻一层"| C8
    classDef gir fill:#e3f2fd,stroke:#1565c0,color:#222;
    classDef gpass fill:#e8f5e9,stroke:#2e7d32,color:#222;
    classDef gml fill:#fff3e0,stroke:#ef6c00,color:#222;
    classDef first fill:#f3e5f5,stroke:#7b1fa2,color:#222;
    class C2 first;
    class C3,C4 gir;
    class C5,C6,C7 gpass;
    class C8,C9 gml;
```

**说明**：

- **编译器的三段**：前端产出 IR，中端做与目标无关的优化，后端出机器码；共享中端和后端把 M × N 的工作量变成 M + N（[第二章](#二编译器的三段)）。
- **IR 的形态**：优化用的 IR 是线性的三地址码，按跳转切成基本块，基本块组成 CFG（[第三章](#三ir-的形态)）。
- **SSA**：每个值只有一个定义，use-def 链变成 O(1) 的查找；φ 放在支配边界上（[第四章](#四ssa)）。
- **数据流分析**：格 + 传递函数 + 汇合 + 不动点迭代，是在 IR 上做推理的通用方法（[第五章](#五数据流分析)）。
- **经典优化**：每个优化依赖某种分析的结果，每个用一小段 IR 在 `opt` 上跑一遍；LICM 要把 load 提出循环，还得靠别名分析证明循环里的 store 写不到它（[第六章](#六经典优化每个在-opt-上跑一遍)）。
- **pass 与 pass manager**：改了 IR，之前算好的分析结果可能就过期了；pass 的先后会改变结果；Triton 的 `make_ttir` / `make_ttgir` / `make_llir` 就是三条 pipeline（[第七章](#七pass-与-pass-manager)）。
- **lowering 与渐进式下降**：每次下降都丢信息，渐进式下降为每类优化准备一层 IR（[第八章](#八lowering-与渐进式下降)）。
- **ML 为什么需要自己的编译器**：标量 IR 丢掉了张量语义，GPU 又多出线程映射这一维（[第九章](#九ml-为什么需要自己的编译器)）。

贯穿全文的例子是一个六行的 C 函数：

```c title="贯穿全文的 sum 函数"
int sum(int *a, int n) {
  int s = 0;
  for (int i = 0; i < n; i++)
    s += a[i] * 2;
  return s;
}
```

它足够小，每一层 IR 都能整段贴出来；又有循环、内存访问和累加，和 GEMM 的 K 循环是同一种结构。全文固定一组输入：**`a = {3, 1, 4}`、`n = 3`**。三个加数是 3 × 2 = 6、1 × 2 = 2、4 × 2 = 8，`s` 依次是 0 → 6 → 8 → **16**。

| 章 | `sum({3, 1, 4}, 3)` 在这一章里 |
|---|---|
| 三 | `s` 是一个内存槽，依次被写成 0、6、8、16 |
| 四 | `s` 变成每轮一个值：`%s.0` 是 0、6、8、16 |
| 五 | 哪些变量在循环后还有用；`i` 和 `s` 是不是常量 |
| 七 | 乘数从 2 换成一次函数调用，看两个 pass 的先后 |
| 八 | 同一个 `s` 在 AST、`scf.for`、LLVM IR、arm64 里各是什么 |
| 九 | 同一组数换成张量：(3, 1, 4) × 2，再加 (1, 0, 5) |

Table: 一组输入从第三章跟到第九章

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 编译器的三段 | 前端 / 中端 / 后端，M + N 与 M × N<br/>把 `sum` 走一遍三段<br/>JIT 多知道什么<br/>nvcc 的两级后端 |
| 三 | IR 的形态 | AST、三地址码、基本块与 CFG<br/>一段 `-O0` 的 LLVM IR：内存槽、GEP 与 `nsw`<br/>IR 的三个设计维度 |
| 四 | SSA | 定义与 φ<br/>`mem2reg`<br/>支配与支配边界<br/>φ 消除<br/>Block 参数 |
| 五 | 数据流分析 | 四个要素与不动点<br/>活跃变量<br/>常量传播逐轮算<br/>保守从哪来 |
| 六 | 经典优化 | 常量折叠、CSE、DCE、LICM、内联，各在 `opt` 上跑一遍<br/>别名分析：LICM 能不能外提一个 load<br/>canonicalization |
| 七 | pass 与 pass manager | 粒度、analysis 与 transform、失效<br/>顺序会改变结果<br/>读 `make_ttir` |
| 八 | lowering | `sum` 的四种表示与每层丢掉的信息<br/>Triton 的四层与元素 `[3, 5]`<br/>对的那一层 |
| 九 | ML 为什么要自己的编译器 | 两层 IR 并排看<br/>融合、layout、矩阵指令、内存规划<br/>三类 ML 编译器与家谱 |
| 十 | 本文小结 |  |
| 十一 | 自测 | 6 道题 |

Table: 本文的章节安排

工具是 LLVM 23.1.1 的 `clang`、`opt`，从 [LLVM 的 GitHub release](https://github.com/llvm/llvm-project/releases/tag/llvmorg-23.1.1) 下载预编译包（`LLVM-23.1.1-Linux-X64.tar.xz`、`LLVM-23.1.1-macOS-ARM64.tar.xz` 等）解压即可，`opt --version` 打印 `LLVM version 23.1.1`。包管理器装的往往是另一个小版本，pass 的个数和打印的文本会有出入。文中的 IR 在 Linux x86-64 上得到，不需要 GPU；换一台机器，`target triple` 和属性会不同，函数体不变。

## 二、编译器的三段

### 1. 前端、中端、后端

一个编译器把源语言翻译成目标语言。从 1960 年代开始，这个翻译就被切成三段，切分点是一种**中间表示**（Intermediate Representation，IR）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：编译器的三段：前端产出 IR，中端做与目标无关的 IR → IR 优化，后端做指令选择、调度与寄存器分配
flowchart LR
    src["<b>源码</b><br/>C / Python / …"]
    fe["<b>前端</b><br/>• 词法分析<br/>• 语法分析<br/>• 语义分析"]
    ir1["IR"]
    me["<b>中端</b><br/>• 与目标无关的优化<br/>• IR → IR"]
    ir2["IR（优化后）"]
    be["<b>后端</b><br/>• 指令选择<br/>• 调度<br/>• 寄存器分配"]
    mc["<b>机器码</b><br/>x86 / ARM / PTX / …"]
    src --> fe --> ir1 --> me --> ir2 --> be --> mc

    classDef ir fill:#dde9f7,stroke:#2e6da4
    class ir1,ir2 ir
```

**说明**：

1. **前端**只关心源语言：把字符流变成 token，把 token 变成语法树，做类型检查和名字解析，然后生成 IR。前端产出的 IR 通常是「直译」，不做优化。
2. **中端**只关心 IR：读入 IR，做一系列**与目标机器无关**的变换，输出语义相同但更好的 IR。「更好」的标准可以是更快、更小、更省内存。这是编译器工作量最大的部分。
3. **后端**只关心目标机器：把 IR 的指令映射到机器指令（指令选择），决定指令顺序（调度），把无限多的虚拟寄存器分配到有限的物理寄存器（寄存器分配），最后发射二进制。

切成三段，工作量是 **M + N 而不是 M × N**：M 种源语言、N 种目标机器，如果每对语言 - 机器单独写编译器要写 M × N 个；有了共享的 IR 和中端，只要写 M 个前端和 N 个后端。LLVM 就是一个共享的中端加后端：clang（C / C++）、rustc、swiftc、Julia 都是它的前端，x86、ARM、RISC-V、NVPTX、AMDGPU 都是它的后端。Triton 是它的又一个前端——只是前端的输入不是文本文件，而是一个 Python 函数对象。

### 2. 把 `sum` 走一遍三段

四条命令对应三段，先认一认每一步的产物，细节在后面各章。

**1、前端：源码变成语法树。**

```bash title="打印语法树"
clang -Xclang -ast-dump -fsyntax-only sum.c
```

```text title="循环体那一行的语法树（省去地址、行列号和隐式转换）"
CompoundAssignOperator 'int' '+='
|-DeclRefExpr 'int' lvalue Var 's' 'int'
`-BinaryOperator 'int' '*'
  |-ArraySubscriptExpr 'int' lvalue
  | |-DeclRefExpr 'int *' lvalue ParmVar 'a' 'int *'
  | `-DeclRefExpr 'int' lvalue Var 'i' 'int'
  `-IntegerLiteral 'int' 2
```

**2、前端：语法树变成 IR。** 这是前端的产物，也是中端的输入。`-O0` 表示不优化，两个 `-X` / `-f` 开头的参数在[第三章第 3 节](#3-用-clang-看一段--o0-的-ir)解释。

```bash title="生成 -O0 的 LLVM IR"
clang -S -emit-llvm -O0 -Xclang -disable-O0-optnone -fno-discard-value-names -o sum.O0.ll sum.c
```

```llvm title="sum.O0.ll 里循环体的乘和加"
  %mul = mul nsw i32 %4, 2
  %5 = load i32, ptr %s, align 4
  %add = add nsw i32 %5, %mul
  store i32 %add, ptr %s, align 4
```

**3、中端：IR 变成更好的 IR。** 输入输出都是 LLVM IR。

```bash title="跑 -O2 的中端"
opt -S -O2 sum.O0.ll -o sum.opt-O2.ll
```

```llvm title="sum.opt-O2.ll 里新出现的向量循环（节选）"
vector.body:                                      ; preds = %vector.body, %vector.ph
  ...
  %wide.load = load <4 x i32>, ptr %0, align 4
  %wide.load9 = load <4 x i32>, ptr %1, align 4
  %2 = shl nsw <4 x i32> %wide.load, splat (i32 1)
  %3 = shl nsw <4 x i32> %wide.load9, splat (i32 1)
```

`s` 不再经过内存，`* 2` 变成左移 1 位，一轮处理 8 个元素。元素不到 8 个时走旁边保留的标量循环，`n = 3` 就走那一条。

**4、后端：IR 变成机器指令。** 为了好读，关掉向量化和循环展开：

```bash title="交叉编译到 arm64"
clang -target arm64-apple-macos13 -O2 -S -fno-vectorize -fno-slp-vectorize -fno-unroll-loops sum.c
```

```text title="循环的核心四条指令"
LBB0_2:
	ldr	w10, [x0], #4
	add	w8, w8, w10, lsl #1
	subs	x9, x9, #1
	b.ne	LBB0_2
```

地址、寄存器号、跳转都定下来了。这四条每一条从哪来，见[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)。配上一个传入 `{3, 1, 4}` 的 `main` 编译运行，输出 16。

### 3. JIT：第一次调用时才编译，多知道实参

上面四步在程序运行之前做完，叫 AOT（ahead-of-time）编译。`torch.compile` 和 Triton 是 **JIT**（just-in-time）：第一次调用时才编译。两者用的优化没有本质区别，区别在**何时**编译，也就决定了编译器知道多少。

`sum(a, n)` 用 AOT 编译时，`n` 可以是任何整数。用 JIT 编译时，这次调用的 `n = 1024` 就摆在面前：编译器知道它是 16 的倍数，可以专门为「16 的倍数」生成一份代码，这叫**特化**。Triton 就这样做：整数实参是 16 的倍数时，前端在 IR 的参数上写下 `tt.divisibility = 16`，后面才敢用一条指令读 128 bit（[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)）。shape、dtype 和 `constexpr` 的值也是同样的道理。这块信息 AOT 的 nvcc 拿不到。

> [!NOTE] Java 经验参照：javac 与 HotSpot 各是哪一段
> Java 的工具链恰好把三段拆到了两个进程里：
>
> | 组件 | 是哪一段 | 输入 → 输出 | 备注 |
> |---|---|---|---|
> | `javac` | 只有前端 | `.java` → `.class`（字节码） | 字节码就是 IR；`javac` 除了常量折叠几乎不优化 |
> | HotSpot 解释器 | 不是编译器 | 逐条执行字节码 | 收集 profile，决定哪些方法值得编译 |
> | HotSpot C1 | 中端 + 后端（快、优化少） | 字节码 → HIR → LIR → 机器码 | 分层编译的第 1–3 层 |
> | HotSpot C2 | 中端 + 后端（慢、优化多） | 字节码 → Sea of Nodes IR → 机器码 | 第 4 层；逃逸分析、内联、循环优化都在这里 |
> | Graal | 中端 + 后端，Java 写的 | 字节码 → Graal IR → 机器码 | 可替换 C2；也是 GraalVM native-image 的 AOT 编译器 |
>
> Table: javac 与 HotSpot 各是哪一段
>
> 对照到 ML 编译器，有两点：
>
> - **IR 可以写到磁盘、跨进程传递**：`.class` 文件就是写到磁盘上的 IR，Triton 编译缓存里的 `.ttir` / `.ttgir` / `.llir` 是同一回事（[《编译流程、缓存与运行时》](/triton-compiler-compile-pipeline-cache-and-runtime.html)）。
> - **同一套优化可以 JIT 也可以 AOT**：Graal 既能在运行时替换 C2，也能在构建时做 native-image，差别只是运行时有 profile 和实参类型。

### 4. nvcc：两级后端

```mermaid
%% 图：nvcc 编译设备代码的两级后端：C++ 前端 → NVVM IR → libnvvm 出 PTX 虚拟 ISA → ptxas 出真实机器码 SASS
flowchart LR
    cu[".cu 里的设备代码"]
    fe["<b>前端</b><br/>C++（EDG）"]
    nvvm["<b>NVVM IR</b><br/>（LLVM IR 的方言）"]
    nvopt["<b>中端 + 后端 1</b><br/>libnvvm（LLVM）"]
    ptx["<b>PTX</b><br/>虚拟 ISA"]
    ptxas["<b>后端 2</b><br/>ptxas"]
    sass["<b>SASS</b><br/>真实机器码"]
    cu --> fe --> nvvm --> nvopt --> ptx --> ptxas --> sass

    classDef ir fill:#dde9f7,stroke:#2e6da4
    class nvvm,ptx ir
```

CUDA 的编译器 nvcc 有**两级后端**：

- **第一级是 LLVM**：把 IR 编成 PTX。PTX 是一种虚拟指令集，寄存器有无限多个，也不针对某一代 GPU；
- **第二级是 `ptxas`**：把 PTX 编成某一代 GPU 的机器码 SASS，寄存器分配和最终的指令调度在这里做；
- 所以 **Triton 生成的 LLVM IR 和 PTX 里都没有寄存器数量，寄存器不够时要不要 spill（把值暂存到内存）由 `ptxas` 决定**（[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)）。

Triton 的后半段和 nvcc 结构相同：LLVM 出 PTX，`ptxas` 出 SASS。但 LLVM 那一级不是同一份代码：nvcc 用 NVIDIA 自己的 libnvvm，Triton 用开源 LLVM 的 NVPTX 后端，`ptxas` 也用自己打包的版本。前半段则完全换掉：前端不是 C++ 而是 Python 的 `ast`，进入 LLVM 之前多了两层张量级的 IR，TTIR 和 TTGIR。

## 三、IR 的形态

### 1. 从 AST 到线性 IR

前端第一步产出的是**抽象语法树**（Abstract Syntax Tree，AST）。`s += a[i] * 2` 这一行的 AST：

```mermaid
%% 图：s += a[i] * 2 的 AST：复合赋值节点下挂 DeclRef s 与乘法，乘法下挂数组下标与整数字面量
flowchart TB
    asg["CompoundAssign +="]
    s["DeclRef s"]
    mul["BinaryOp *"]
    idx["ArraySubscript"]
    a["DeclRef a"]
    i["DeclRef i"]
    two["IntegerLiteral 2"]
    asg --> s
    asg --> mul
    mul --> idx
    mul --> two
    idx --> a
    idx --> i
```

AST 忠实保留源码的结构：有 `+=` 这种复合赋值、有下标运算、有变量名。它适合做类型检查和报错（错误信息要指回源码的行列），不适合做优化——「`a[i]` 被读了几次」「`s` 在循环外还活着吗」这类问题在树上不好回答，因为树只表达语法嵌套，不表达执行顺序和数据流动。

优化用的 IR 是**线性**的：一串指令，每条做一件事，操作数是命名的临时值。最经典的形式叫**三地址码**（three-address code）：每条指令最多一个运算、两个源操作数、一个目标操作数。`s += a[i] * 2` 展开成三地址码是：

```text title="s += a[i] * 2 的三地址码，右边是第 0 轮的值"
t1 = a + i * 4      ; 地址            a + 0
t2 = load t1        ; 取值            3
t3 = t2 * 2         ;                 6
s  = s + t3         ;                 0 + 6 = 6
```

嵌套的表达式被拆平，每个中间结果有了名字。这就是 LLVM IR 的基本形态，也是 TTIR 的基本形态（只是操作数是张量）。

### 2. 基本块与控制流图

线性指令流里有跳转。把指令流按跳转切开，得到**基本块**（basic block）：一段「单入口、单出口、中间没有跳转也没有跳转目标」的直线代码——要么全部执行，要么全部不执行。基本块之间用跳转边连起来，就是**控制流图**（Control Flow Graph，CFG）。

`sum` 函数的 CFG：

```mermaid
%% 图：sum 函数的 CFG：entry、for.cond、for.body、for.inc、for.end 五个基本块，一条回边
flowchart TB
    entry["<b>entry</b><br/>s = 0; i = 0"]
    cond["<b>for.cond</b><br/>i < n ?"]
    body["<b>for.body</b><br/>s = s + a#91;i#93; * 2"]
    inc["<b>for.inc</b><br/>i = i + 1"]
    end_["<b>for.end</b><br/>return s"]
    entry --> cond
    cond -- "true" --> body
    cond -- "false" --> end_
    body --> inc
    inc --> cond
```

五个基本块，一条回边（`for.inc → for.cond`）。`n = 3` 时实际走过的路是：

```text
entry → (for.cond → for.body → for.inc) × 3 → for.cond → for.end
```

`for.cond` 一共进入 4 次：第一次从 `entry` 来，后三次从 `for.inc` 来。第四章讲 φ 时要用到这个「从哪来」。

循环在 CFG 里只是一条回边和它圈住的几个块。**CFG 上的 IR 已经没有「这是一个 for 循环」这条信息**，要靠找回边、找支配关系重新发现。MLIR 的 `scf.for` 就是为了不丢这条信息（[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)）。

### 3. 用 clang 看一段 `-O0` 的 IR

#### 3.1 命令与完整输出

```bash title="用 clang 生成 -O0 的 LLVM IR"
clang -S -emit-llvm -O0 -Xclang -disable-O0-optnone -fno-discard-value-names -o sum.O0.ll sum.c
```

`-fno-discard-value-names` 让 IR 保留源码里的变量名，便于对照；`-disable-O0-optnone` 去掉 `-O0` 默认给函数打的 `optnone` 属性，否则下一章的 `opt` 会跳过这个函数什么都不做。输出的函数体（圈号是加的）：

```llvm title="sum.O0.ll 的函数体"
define dso_local i32 @sum(ptr noundef %a, i32 noundef %n) #0 {
entry:
  %a.addr = alloca ptr, align 8                     ; ①
  %n.addr = alloca i32, align 4
  %s = alloca i32, align 4
  %i = alloca i32, align 4
  store ptr %a, ptr %a.addr, align 8
  store i32 %n, ptr %n.addr, align 4
  store i32 0, ptr %s, align 4
  store i32 0, ptr %i, align 4
  br label %for.cond                                ; ②

for.cond:                                         ; preds = %for.inc, %entry
  %0 = load i32, ptr %i, align 4                    ; ③
  %1 = load i32, ptr %n.addr, align 4
  %cmp = icmp slt i32 %0, %1
  br i1 %cmp, label %for.body, label %for.end

for.body:                                         ; preds = %for.cond
  %2 = load ptr, ptr %a.addr, align 8
  %3 = load i32, ptr %i, align 4
  %idxprom = sext i32 %3 to i64
  %arrayidx = getelementptr inbounds i32, ptr %2, i64 %idxprom   ; ④
  %4 = load i32, ptr %arrayidx, align 4
  %mul = mul nsw i32 %4, 2                          ; ⑤
  %5 = load i32, ptr %s, align 4
  %add = add nsw i32 %5, %mul
  store i32 %add, ptr %s, align 4                   ; ⑥
  br label %for.inc

for.inc:                                          ; preds = %for.body
  %6 = load i32, ptr %i, align 4
  %inc = add nsw i32 %6, 1
  store i32 %inc, ptr %i, align 4
  br label %for.cond, !llvm.loop !5

for.end:                                          ; preds = %for.cond
  %7 = load i32, ptr %s, align 4
  ret i32 %7
}
```

② 和 ③ 是 CFG 的文本形式：每个块以一条终结指令（`br`、`ret`、`switch` 等）结束，注释 `preds = %for.inc, %entry` 写出它的前驱。

#### 3.2 局部变量是内存槽

- ① 四个 `alloca` 给每个局部变量（包括两个参数）在栈上开一个槽。`s`、`i` 在 IR 里不是值，而是**内存地址**，每次读写都是一条 `load` 或 `store`。
- ⑥ 每轮循环，`s` 被 `load` 一次、`store` 一次。代入输入，槽 `s` 依次是 0、6、8、16，一共写了 4 次。
- 语义正确，但照这样生成机器码，`s` 每轮都要进出一次内存。下一章的 SSA 要消掉的就是这些槽。

#### 3.3 前端带过来的承诺：GEP 与 `nsw`

- ④ `getelementptr inbounds i32, ptr %2, i64 %idxprom` 是地址计算 `a + i * sizeof(int)`。LLVM 用一条专门的指令写它，优化器就知道这是指针算术，元素类型是 `i32`。第 2 轮 `i = 2`，地址是 `a + 8`。
- ⑤ `mul nsw i32 %4, 2` 的 `nsw`（no signed wrap）来自 C 的规定：有符号溢出是未定义行为。前端把它写成一个标记，优化器可以当成事实来用。

这类标记是**前端把源语言的知识传给中端的通道**。Triton 前端写在参数上的 `tt.divisibility = 16` 也是这种通道。

### 4. IR 的三个设计维度

同样是「线性指令 + 基本块」，不同 IR 在三个维度上做不同选择：

| 维度 | 一端 | 另一端 | 例子 |
|---|---|---|---|
| 抽象层级 | 接近源语言：张量、循环、函数调用 | 接近机器：寄存器、地址、跳转 | TTIR（张量）→ LLVM IR（标量 / 向量）→ PTX（虚拟寄存器）→ SASS |
| 控制流表示 | 结构化：循环、分支是带「体」的节点 | 非结构化：基本块 + 跳转 | MLIR 的 `scf.for` / `scf.if` vs LLVM 的 `br`；Triton 到 `make_llir` 才做 `scf → cf` 的转换（[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)） |
| 数据结构 | 线性序列（指令有顺序） | 图（指令是节点，只有依赖边，没有顺序） | LLVM IR、MLIR 是线性的；HotSpot C2 的 Sea of Nodes 是图（[第四章末尾](#6-mlir-的选择block-参数代替-φ)的提示块） |

Table: IR 的三个设计维度

- **抽象层级决定能做什么优化**：在张量层能做算子融合，因为「这两个 op 都是逐元素的」一眼可见；到了标量层，同一个信息埋在两个循环嵌套里，要用专门的循环分析才能找回来。
- **控制流表示决定循环优化的成本**：结构化 IR 上，循环体就是一个 Region；非结构化 IR 上，要先用支配关系找出循环。
- **数据结构决定调度自由度**：图 IR 上指令没有顺序，由调度决定；线性 IR 上顺序是语义的一部分，重排要证明合法。

LLVM IR 选的是低层、非结构化、线性，适合它的目标：做 C / C++ 这类语言的通用后端。MLIR（[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)）让前两个维度可以选：抽象层级由方言决定，控制流可以结构化也可以不结构化，各层共用一套基础设施。

## 四、SSA

### 1. 从「一个槽写四次」到「每个值只有一个定义」

#### 1.1 循环后的 `load s` 读到谁写的

`-O0` 的 IR 里有两条 `store` 写槽 `s`：`entry` 里写 0，`for.body` 里写 `%add`。`for.end` 的 `%7 = load i32, ptr %s` 读到的是哪一条写的？`n = 0` 时是前一条，`n = 3` 时是后一条在第 2 轮写的。只看这条 `load` 回答不了，要沿控制流往回找。每做一个优化都要这样找一遍，代价很高。

![s 从一个内存槽变成每轮一个值](/img/in-post/compiler-skeleton-ir-ssa-and-passes-slot-vs-ssa.svg)

图的上半是现在的样子：一个槽，新值盖掉旧值。下半是要变成的样子：每次赋值产生一个新的值，旧值还在，谁用了谁一目了然。

#### 1.2 定义：每个变量在文本上只被赋值一次

**静态单赋值形式**（Static Single Assignment，SSA）：程序中的每个变量**在文本上只被赋值一次**。`-O0` 的 IR 里，`%cmp`、`%mul`、`%add` 这些 `%` 开头的临时值已经满足，每个名字只出现在一条指令的左边。不满足的是 `s` 和 `i`，它们藏在内存里，被两条 `store` 写。

「单赋值」说的是**文本**，不是执行次数：`%add` 只有一条定义，但循环执行 3 次，每轮产生一个新值，依次是 6、8、16。

#### 1.3 汇合处用 φ 按来路选值

把 `s` 变成 SSA，做法是**重命名**：第一次赋值叫 `s0`，第二次叫 `s1`。

```text title="循环里重命名 s 的困境"
s0 = 0
loop:
  s? = ...        ; 这里的 s 是 s0（第一次进循环）还是 s1（从回边回来）？
  s1 = s? + t3
```

`for.cond` 有两个前驱：从 `entry` 来时 `s` 是 `s0`，从 `for.inc` 来时是 `s1`。SSA 用一条特殊指令表达它，叫 **φ 函数**（phi）：

```text
s2 = φ(s0 from entry, s1 from for.inc)
```

意思是「从 `entry` 来就取 `s0`，从 `for.inc` 来就取 `s1`」。代入输入：`for.cond` 进入 4 次，φ 依次取 0、6、8、16，就是图里 `%s.0` 那一行。φ 只是「根据来路选值」的记号，不是真的运算，生成机器码之前会被消掉（[第 5 节](#5-ssa-的退出φ-消除)）。

### 2. `mem2reg`：把 `alloca` 提升为 SSA 值

#### 2.1 命令与输出

LLVM 里把 `-O0` 那种「变量在内存里」的 IR 变成 SSA 的 pass 叫 `mem2reg`（memory to register）。单独跑它：

```bash title="单独跑 mem2reg"
opt -S -passes=mem2reg sum.O0.ll -o sum.mem2reg.ll
```

```llvm title="mem2reg 之后的 sum"
define dso_local i32 @sum(ptr noundef %a, i32 noundef %n) #0 {
entry:
  br label %for.cond

for.cond:                                         ; preds = %for.inc, %entry
  %s.0 = phi i32 [ 0, %entry ], [ %add, %for.inc ]
  %i.0 = phi i32 [ 0, %entry ], [ %inc, %for.inc ]
  %cmp = icmp slt i32 %i.0, %n
  br i1 %cmp, label %for.body, label %for.end

for.body:                                         ; preds = %for.cond
  %idxprom = sext i32 %i.0 to i64
  %arrayidx = getelementptr inbounds i32, ptr %a, i64 %idxprom
  %0 = load i32, ptr %arrayidx, align 4
  %mul = mul nsw i32 %0, 2
  %add = add nsw i32 %s.0, %mul
  br label %for.inc

for.inc:                                          ; preds = %for.body
  %inc = add nsw i32 %i.0, 1
  br label %for.cond, !llvm.loop !5

for.end:                                          ; preds = %for.cond
  ret i32 %s.0
}
```

- `alloca` 全部消失，`s` 和 `i` 变成循环头的两个 φ。
- `%s.0 = phi i32 [ 0, %entry ], [ %add, %for.inc ]`：从 `entry` 进来时是 0，从 `for.inc` 进来时是上一轮的 `%add`。
- `%i.0` 同理，4 次依次是 0、1、2、3；等于 3 时 `%cmp` 为假，跳到 `for.end`，返回这时的 `%s.0 = 16`。
- 整个函数只剩一条 `load`，读的是数组 `a`；没有 `store`。

#### 2.2 前端为什么不直接生成 SSA

放 φ 需要知道 CFG 的支配关系（[第 4 节](#4-怎么构造-ssa支配支配树支配边界)），而前端逐条翻译语法树时，CFG 还没建完。所以有两种做法：

| 做法 | 谁在用 | 怎样得到 φ |
|---|---|---|
| 先用内存，再提升 | clang；许多 MLIR 前端先生成 `memref.alloca` 加 `load` / `store` | 前端只管翻译，SSA 构造交给 `mem2reg` 这样的通用 pass |
| 直接产出 SSA | Triton 的前端 | 目标是结构化控制流，汇合点只有 `scf.for`、`scf.if` 的出口这几个固定位置，不用算支配边界 |

Table: 前端得到 SSA 的两种做法

Triton 遇到 `for` 时，先把循环体**空跑一遍**，看哪些名字的值变了；变了的就是循环携带值，作为 `scf.for` 的 iter_args 传进去（[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)）。对 `sum` 来说，变了的是 `s`。

### 3. SSA 让四种优化变成查找

SSA 之前，回答「这条指令用的 `s` 是哪条指令定义的」需要一次**可达定义分析**（reaching definitions）——沿 CFG 传播「哪些赋值可能到达这里」的集合。SSA 之后，答案是 O(1) 的：**每个值只有一个定义**，`%add` 的定义就是那一条 `add` 指令，用 `%add` 的地方直接指向它。这条从使用者到定义者的边叫 **use-def 链**，LLVM 把它存在 `Value` 对象里，`Value::users()` 和 `Use::get()` 是两个方向的遍历。

| 优化 | 非 SSA 上要做的 | SSA 上要做的 | 在 `sum` 里 |
|---|---|---|---|
| 常量传播 | 可达定义分析，判断到达这里的所有定义是不是同一个常量 | 看定义是不是常量；是就替换 | `mul %0, 2` 的 2 直接写在操作数里 |
| 公共子表达式消除 | 判断两处表达式的操作数在这两点上值相同 | 运算相同、操作数是同一个 SSA 值，就是相同的 | 若再写一次 `mul %0, 2`，直接复用 `%mul` |
| 死代码消除 | 活跃变量分析 | 看 `users()` 是否为空 | 每个值都有使用者，删不掉 |
| 复制传播 `b = a` | 判断 `a` 在 `b` 的每个使用点上没被改写 | `a` 不可能被改写，直接把 `b` 的使用换成 `a` | `%0 = load i` 的使用都换成了 `%i.0` |

Table: 经典优化在非 SSA 与 SSA 上的形态

这些简化都来自同一点：**值不可能被改写**。一个 SSA 值是一个数学意义上的值，不是一个可变的存储位置，推理时不用再问「中间有没有人改了它」。

### 4. 怎么构造 SSA：支配、支配树、支配边界

φ 该放在哪里？每个有多个前驱的块都给每个变量放一个，一定够用，但太多：`for.cond` 需要 `s` 和 `i` 的 φ，不需要 `n` 的，因为 `n` 从未被重新赋值。精确的答案要用**支配**。

#### 4.1 支配：必经之路

- 块 A **支配** 块 B（A dom B），当且仅当从入口到 B 的每一条路径都经过 A。每个块支配自己。
- A **严格支配** B：A dom B 且 A ≠ B。
- A 是 B 的**直接支配者**（immediate dominator，idom）：A 严格支配 B，且不严格支配任何其他严格支配 B 的块——也就是离 B 最近的那个支配者。
- 以 idom 为父节点，所有块构成一棵**支配树**。

`sum` 的 CFG 与它的支配树：

```mermaid
%% 图：sum 的 CFG 与它的支配树：for.cond 是 for.body 与 for.end 的父节点，支配树里没有回边
flowchart TB
    subgraph cfg["CFG"]
        direction TB
        e1["entry"] --> c1["for.cond"]
        c1 --> b1["for.body"] --> i1["for.inc"] --> c1
        c1 --> x1["for.end"]
    end
    subgraph dt["支配树"]
        direction TB
        e2["entry"] --> c2["for.cond"]
        c2 --> b2["for.body"] --> i2["for.inc"]
        c2 --> x2["for.end"]
    end
```

到 `for.body`、`for.end` 的任何路径都要经过 `for.cond`，所以它是两者的父节点；`for.inc` 的父节点是 `for.body`。支配树没有回边：回边不改变「必经」。

#### 4.2 支配边界：影响力到哪里为止

块 A 里定义的值，在 A 支配的块里都是唯一的来源。走出这片区域，遇到第一个还能从别处进来的块，就要 φ 了。这样的块叫 A 的**支配边界**（dominance frontier）：DF(A) 是所有满足「A 支配 B 的某个前驱，但不严格支配 B」的块 B。

对 `sum` 的五个块逐个算，只有 `for.cond` 有两个前驱（`entry` 和 `for.inc`）：

| 块 A | A 支配哪些块 | DF(A) | 原因 |
|---|---|---|---|
| `entry` | 全部 | ∅ | 严格支配其他所有块，没有边界 |
| `for.cond` | `for.cond`、`for.body`、`for.inc`、`for.end` | {`for.cond`} | 支配前驱 `for.inc`，但不严格支配自己 |
| `for.body` | `for.body`、`for.inc` | {`for.cond`} | 支配前驱 `for.inc`，不支配 `for.cond` |
| `for.inc` | `for.inc` | {`for.cond`} | 同上 |
| `for.end` | `for.end` | ∅ | 没有后继 |

Table: sum 五个块的支配边界

#### 4.3 放 φ，再重命名

规则（Cytron 等人 1991 年的算法）：**对变量 v，在 v 的每个定义所在块的支配边界放 φ；φ 本身也是 v 的一个新定义，所以对放了 φ 的块再查一次支配边界，直到没有新的块**。

- `s` 在 `entry` 和 `for.body` 有定义，DF(entry) ∪ DF(for.body) = {`for.cond`}，在 `for.cond` 放一个 φ；
- 这个 φ 是新定义，再查 DF(for.cond) = {`for.cond`}，已经有了，停；
- `i` 在 `entry` 和 `for.inc` 有定义，同样得到 `for.cond`；
- `n` 只在入口定义，DF(entry) 为空，不放 φ。

放好 φ 之后**重命名**：`mem2reg` 从 `entry` 出发沿 CFG 深度优先走，给每个变量记一个「当前值」。

1. 块里的 `load` 换成当前值；
2. `store` 删掉，并更新当前值；
3. 走进有 φ 的块时，先把当前值填成 φ 来自这条边的一项，再把当前值换成 φ 本身。

`for.cond` 被走进两次（从 `entry`、从 `for.inc`），φ 的两项就这样填满。

{% include anim.html name="compiler-skeleton-ir-ssa-and-passes-mem2reg-steps" title="mem2reg 处理 sum：定义块、活跃块、支配边界、放 φ、重命名的逐步演示" %}

> [!NOTE] LLVM 实际用的算法
> `mem2reg` 沿用这条规则，但不逐块算支配边界：它用 Sreedhar 与 Gao 的线性算法直接求迭代支配边界（`ForwardIDFCalculator`），并先算出变量入口活跃的块，只在这些块放 φ（pruned SSA）。对 `sum` 结果相同，`for.cond` 里正好是 `%s.0`、`%i.0` 两个 φ。

支配树后面还会反复用到。「A 支配 B」意味着在 A 里成立的事实，到 B 仍然成立：

- LLVM 的 `GVN`、`EarlyCSE` 沿支配树走，在 A 里算过的表达式，到 B 可以直接用；
- MLIR 的 `DominanceInfo` 回答「能不能把这个值挪到那里用」（[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)）；
- Triton 的 `RemoveLayoutConversions` 沿 def-use 链推动 `convert_layout` 时，靠支配关系保证新位置看得到所需的值（[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)）。

### 5. SSA 的退出：φ 消除

机器指令里没有 φ，寄存器分配之前要把它消掉：每个前驱在跳转之前，把自己那份值复制到共同的目标。`%s.0 = phi [ 0, %entry ], [ %add, %for.inc ]` 变成两条复制：

- 在 `entry` 末尾放一条 `s = 0`；
- 在 `for.inc` 末尾放一条 `s = %add`。

如果寄存器分配把 `%s.0` 和 `%add` 放进同一个物理寄存器，第二条就是自己复制给自己，直接删掉；第二章的 arm64 输出里，两者都是 `w8`，正是这种情况。分不到一起就留下一条 `mov`。φ 消除的细节（丢失复制问题、交换问题）是后端的课题，本系列不展开。**SSA 是中端的形态，不是机器的形态。**

### 6. MLIR 的选择：Block 参数代替 φ

MLIR 没有 φ 指令。它让基本块像函数一样声明参数，跳转到它的每个前驱在跳转指令里传实参。`sum` 写成 MLIR、转成 `cf` 方言之后，循环部分是这样（MLIR 23.1.1 的 `mlir-opt` 输出，省去中间的运算，注释是加的）：

```mlir title="sum 的 cf 形式：块参数"
  cf.br ^bb1(%c0, %c0_i32 : index, i32)          // 从入口来：i = 0，s = 0
^bb1(%0: index, %1: i32):  // 2 preds: ^bb0, ^bb2
  ...
  %5 = arith.addi %1, %4 : i32
  %6 = arith.addi %0, %c1 : index
  cf.br ^bb1(%6, %5 : index, i32)                // 从回边来：i + 1，s + a[i] * 2
```

- `%1` 就是 `%s.0`：φ 的每个 `[值, 前驱]`，对应一个前驱传的一个实参。第一次收到 0，之后收到 6、8、16。
- 值写在跳转指令上，不写在目标块开头，省去了 φ 的几条特殊规则（[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)）。
- 结构化的 `scf.for` 用同一套机制表达**循环携带值**（iter_args）：循环体的参数是本轮的 `i` 和 `s`，`scf.yield` 传出的是下一轮的 `s`。Triton 循环里的累加器 `acc = tl.dot(a, b, acc)`，在 TTIR 里就是一个 iter_arg。

> [!NOTE] Sea of Nodes：SSA 的图形态
> HotSpot C2 和 Graal 用的 IR 叫 **Sea of Nodes**（Cliff Click，1995）。值是节点，use-def 是边，**控制流也是节点和边**，没有基本块。多条控制流汇合处有一个 Region 节点；φ 是另一个节点 Phi，以 Region 作控制输入，按来路选值。
>
> - 指令之间只有依赖边、没有顺序。「把一条指令移出循环」不需要显式移动：只要它不依赖循环内的值，调度时自然会放到循环外。
> - 代价是必须多做一步调度，给节点分配基本块和顺序；IR 也难以打印和阅读。
>
> LLVM 和 MLIR 都选了线性 IR：可读、可打印、可 diff，lit 测试就建立在文本形式上（[《编译器开发者的工作台》](/ml-compiler-developer-workbench.html)）。MLIR 的 op 之间没有副作用上的先后要求时，pass 也可以移动它们，判断依据是 `MemoryEffects` 接口。

## 五、数据流分析

优化的前提是**知道一些事实**：这个值是不是常量，这个变量之后还会不会被读，这个指针的低四位是不是零。只看一条指令得不到，要沿着 CFG 把信息传播开。**数据流分析**（dataflow analysis）是做这件事的通用框架。

### 1. 通用框架

#### 1.1 四个要素

| 要素 | 是什么 | 活跃变量（第 2 节） | 常量传播（第 3 节） |
|---|---|---|---|
| **格**（lattice） | 事实的取值空间，带一个偏序，从「信息更少」到「更保守」 | 变量的集合，按包含关系 | ⊥（还没有信息）< 具体常量 < ⊤（不是常量） |
| **传递函数**（transfer function） | 一条指令或一个块，怎样把一侧的事实变成另一侧的事实 | `in = use ∪ (out − def)` | 操作数都是常量就算出来，否则 ⊤ |
| **汇合运算**（meet / join） | 几条路径汇合时怎样合并 | 并集：某条路径会读就算活跃（may 分析） | 相同就保留，不同就是 ⊤：所有路径都成立才算（must 分析） |
| **方向** | 沿控制流还是逆着走 | 后向 | 前向 |

Table: 数据流分析的四个要素，在两个例子里各是什么

#### 1.2 反复算到不变为止

循环让事实互相依赖：`for.cond` 的事实要等 `for.inc`，`for.inc` 又要等 `for.cond`。办法是**不动点迭代**：先给每个块一个初值，反复应用传递函数和汇合运算，直到没有任何变化。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：数据流分析的不动点迭代：取一个块，汇合前驱的 out 得到 in，应用传递函数得到 out，变了就把后继加入 worklist
flowchart TB
    init["初始化：每个块的 in/out = 初值（⊥ 或 ∅）"]
    pick["取一个块 B"]
    join["in#91;B#93; = ⋀ out#91;P#93;，P 遍历 B 的前驱（汇合）"]
    xfer["out#91;B#93; = $$f_B$$(in#91;B#93;)（传递函数）"]
    changed{"out#91;B#93; 变了？"}
    more{"还有块要处理？"}
    done["不动点：再算也不变，停"]
    init --> pick --> join --> xfer --> changed
    changed -- "是：把 B 的后继加入 worklist" --> more
    changed -- "否" --> more
    more -- "是" --> pick
    more -- "否" --> done
```

图里是前向分析；后向分析把「前驱」和「后继」对调。格的高度有限、传递函数单调（输入更保守，输出不会更精确）时，迭代一定终止，得到的是这组方程最精确的解。这个解**一定安全，但可能比逐条路径分析更保守**，[第 4 节](#4-精度代价与保守正确)有例子。

> [!NOTE] Java 经验参照：「变量可能尚未初始化」就是一次数据流分析
> 这四个要素对 Java 工程师不是新东西，只是以前没叫这个名字。`javac` 拒绝编译「variable s might not have been initialized」时，跑的正是一个前向 must 分析（JLS 第 16 章的 definite assignment）：格是「已确定赋值 / 未必赋值」，传递函数是每条语句对这个事实的影响，汇合取交集——所以 `if` 只有一个分支赋了值就不算。同一章的 definite unassignment 管 `final` 变量不被赋两次。
> 它也带着数据流分析共同的性质：**保守**。`if (true) s = 1;` 之后 `javac` 认为 `s` 已赋值（常量条件被特判），但把 `true` 换成一个值恒为真的 `boolean` 变量就不认——分析不会去证明那个变量恒真，宁可报错也不放过。Triton 的 `AxisInfo` 在同一个意义上保守：推不出对齐就当成 1，于是少一次向量化，但不会生成错的访存。差别在于代价的方向：`javac` 保守的后果是编译失败，编译器优化里保守的后果是慢。

### 2. 实例：活跃变量

循环结束后，还有哪些变量要占着寄存器？

**活跃**（live）：变量 v 在程序点 p 活跃，如果从 p 出发存在一条路径，在 v 被重新赋值之前读了 v。它是后向、may（并集）分析：

- `use[B]`：块 B 里在被赋值之前就读到的变量；`def[B]`：块 B 里被赋值的变量；
- `out[B] = ⋃ in[S]`，S 遍历后继；
- `in[B] = use[B] ∪ (out[B] − def[B])`。

对 `sum` 的 `-O0` 版本（把 `a`、`n`、`s`、`i` 看成变量）迭代到不动点：

| 块 | use | def | out | in |
|---|---|---|---|---|
| `entry` | a, n | s, i | a, n, s, i | a, n |
| `for.cond` | i, n | — | a, n, s, i（并了两个后继） | a, n, s, i |
| `for.body` | a, i, s | s | a, n, s, i | a, n, s, i |
| `for.inc` | i | i | a, n, s, i | a, n, s, i |
| `for.end` | s | — | ∅ | s |

Table: sum 函数活跃变量分析的不动点

{% include anim.html name="compiler-skeleton-ir-ssa-and-passes-liveness-steps" title="sum 的活跃变量分析：逆序逐块迭代到不动点的逐步演示" %}

`for.end` 的入口只有 `s` 活跃：`a`、`n`、`i` 在循环结束后没人再读，它们的寄存器可以让出来。这个分析有两个用处：

- **寄存器分配**：同时活跃的值不能共用寄存器；
- **死代码消除**：一个赋值之后变量不再活跃，这个赋值可以删。

Triton 的 `AllocateSharedMemory`（[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)）对 shared memory 缓冲区做的是同一件事：算每个缓冲区的活跃区间，区间不重叠的可以共用同一段偏移。

### 3. 实例：常量传播

这个值在所有执行中是不是同一个常量？是的话，编译时就能算掉。

#### 3.1 三层的格与汇合规则

```text title="常量传播的三层格"
        ⊤（不是常量 / 可能是多个值）
   /   |   |   \
 …  -1   0   1  …      （具体常量）
   \   |   |   /
        ⊥（尚未知道 / 不可达）
```

汇合写作 ⊔，规则是往上走到第一个能同时盖住两边的格点：

- 5 ⊔ 5 = 5：两条路径一致；
- 5 ⊔ 7 = ⊤：两条路径冲突；
- ⊥ ⊔ 5 = 5：⊥ 是「还没有信息」，不是「有冲突」。

#### 3.2 用 `sum` 逐轮算

人一眼看得出 `i` 和 `s` 不是常量，看编译器怎样得出这个结论：

![sum 的常量传播逐轮结果](/img/in-post/compiler-skeleton-ir-ssa-and-passes-constprop-rounds.svg)

1. **第 1 轮**：只走过 `entry` 这条边，回边还是 ⊥。`%i.0` = 0 ⊔ ⊥ = 0，`%s.0` 也是 0；`%inc` = 0 + 1 = 1。`a[i]` 来自内存，编译时不知道，所以 `%mul`、`%add` 是 ⊤。
2. **回边到达**：`%i.0` = 0 ⊔ 1 = ⊤，「`i` 是 0」这个猜测被推翻；`%s.0` = 0 ⊔ ⊤ = ⊤。
3. **第 2 轮**：`%inc` = ⊤ + 1 = ⊤。再算一遍没有变化，停。

初值取 ⊥ 而不是 ⊤，是先乐观地猜，再用证据推翻。如果一开始就当 ⊤，循环里真正不变的值也永远发现不了。

#### 3.3 只沿 use-def 边传播

在 SSA 上，这个分析可以做成**稀疏**的（sparse）：不沿 CFG 逐块传播，只沿 use-def 边。一个值的格元素变了，只重算它的直接使用者。上面第 2 轮只需要重算 `%i.0` 的使用者。

- LLVM 的 `SCCP`（Sparse Conditional Constant Propagation）就是这样，它还顺带把「条件恒为真」的分支另一边标成不可达；
- MLIR 把它做成了框架：`SparseForwardDataFlowAnalysis` 让你只定义格和传递函数，传播由框架做（[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)）；
- **Triton 的 `AxisInfo` 就是这个框架上的一个分析**：格元素换成「这个张量的地址有多连续、多对齐」，汇合时取更保守的值（[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)）。

### 4. 精度、代价与保守正确

#### 4.1 保守从哪来

分析结果是**保守正确**的：它说是常量，就一定是常量；它说 ⊤，只表示证明不了。看一个本来是常量、分析却说不出来的例子：

| 从哪条路径来 | `a` | `b` | `a + b` |
|---|---|---|---|
| 分支一 | 2 | 3 | 5 |
| 分支二 | 3 | 2 | 5 |
| 汇合之后 | 2 ⊔ 3 = ⊤ | 3 ⊔ 2 = ⊤ | ⊤ + ⊤ = ⊤ |

Table: 两条路径上 `a + b` 都是 5，汇合后分析只能说不知道

两条路径上 `a + b` 都是 5，但分析先把 `a`、`b` 各自汇合，丢掉了「谁和谁是一对」，再相加就只剩 ⊤。结论没有错，只是少优化一次。《AxisInfo》里「推不出对齐就当成最差」，也是同一种取舍。

#### 4.2 用更多信息换精度

| 维度 | 便宜的一端 | 贵的一端 |
|---|---|---|
| 流敏感 | 忽略语句顺序 | 考虑顺序（上面两个例子都是流敏感的） |
| 路径敏感 | 汇合时合并所有路径 | 区分不同路径的条件（如「在 `if (n > 0)` 里 n 是正的」） |
| 过程间 | 函数边界处假设最坏（参数是 ⊤） | 跨函数传播（或者先内联，Triton 默认这样做：`make_ttir` 第一步就是 inliner） |
| 上下文敏感 | 同一个函数的所有调用点共享结果 | 每个调用点单独分析 |

Table: 分析精度的几个维度

越往贵的一端走，编译越慢，编译器要在两者之间选一个点。JIT 编译器还有一个手段：[特化](#3-jit第一次调用时才编译多知道实参)。C2 拿 profile 里「这个虚调用 99% 是 `ArrayList`」做推测性内联；Triton 把「这个整数是 16 的倍数」直接写成 IR 上的事实，分析从一个更精确的起点出发。

## 六、经典优化，每个在 `opt` 上跑一遍

有了 SSA 和分析结果，优化就是**改写 IR**。LLVM 的 `opt` 工具接受 `-passes=` 指定任意 pass 序列，可以单独看一个优化做了什么。下面每节只演示一种改写。

### 1. 常量折叠与指令组合

```bash title="fold.ll 与 instcombine"
cat > fold.ll <<'EOF'
define i32 @f(i32 %x) {
  %a = add i32 3, 4
  %b = mul i32 %x, 8
  %c = add i32 %b, %a
  %d = sub i32 %c, 7
  ret i32 %d
}
EOF
opt -S -passes=instcombine fold.ll
```

```llvm title="instcombine 之后的 @f"
define i32 @f(i32 %x) {
  %b = shl i32 %x, 3
  ret i32 %b
}
```

五条指令剩两条，算术只剩一条 `shl`。三步是：

1. `3 + 4` 折成 7，`%c` 变成 `x * 8 + 7`；
2. `(x * 8 + 7) - 7` 抵消，剩 `x * 8`；
3. `x * 8` 变成 `x << 3`。乘 2 的幂改成移位，这叫**强度削减**。

`instcombine` 由几千条「看到这个形状就改成那个形状」的规则组成。MLIR 的 canonicalization pattern、Triton 的 `Combine` pass 是同一类东西（[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)与[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)）。

### 2. 公共子表达式消除与 GVN

```bash title="cse.ll 与 early-cse"
cat > cse.ll <<'EOF'
define i32 @g(i32 %x, i32 %y) {
  %a = mul i32 %x, %y
  %b = add i32 %a, 1
  %c = mul i32 %x, %y
  %d = add i32 %c, 1
  %e = add i32 %b, %d
  ret i32 %e
}
EOF
opt -S -passes=early-cse cse.ll
```

```llvm title="early-cse 之后的 @g"
define i32 @g(i32 %x, i32 %y) {
  %a = mul i32 %x, %y
  %b = add i32 %a, 1
  %e = add i32 %b, %b
  ret i32 %e
}
```

`%c` 与 `%a` 是同一个运算作用在同一对 SSA 值上，`%c` 的使用全部换成 `%a`；这样 `%d` 又和 `%b` 相同，`%e` 变成 `add %b, %b`。

- `early-cse` 沿支配树走一遍，用哈希表记住见过的表达式；
- `gvn`（全局值编号）更强，能处理跨分支的等价。

Triton 的三条流水线里 `add_cse` 默认一共出现四次，因为每次大变换之后都会留下重复；`LoopAwareCSE` 是它的循环感知版本。

### 3. 死代码消除

```bash title="dce.ll 与 dce"
cat > dce.ll <<'EOF'
define i32 @h(i32 %x) {
  %unused = mul i32 %x, %x
  %r = add i32 %x, 1
  ret i32 %r
}
EOF
opt -S -passes=dce dce.ll
```

```llvm title="dce 之后的 @h"
define i32 @h(i32 %x) {
  %r = add i32 %x, 1
  ret i32 %r
}
```

`%unused` 没有使用者，也没有副作用，删掉。有没有副作用由指令决定：`mul` 没有；`store` 有；`call` 默认当作有，除非被调函数标了不写内存、一定返回之类的属性。

- MLIR 把这件事做成了接口：Op 声明自己的 `MemoryEffects`，`Pure` trait 表示没有内存副作用、可以投机执行；通用的 DCE 只看接口，不看具体是哪个 Op（[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)）。
- 模块级也有 DCE：删掉没人引用的函数，LLVM 里叫 `globaldce`，MLIR 里叫 `symbol-dce`。

### 4. 循环不变量外提

```bash title="licm.ll 与 licm"
cat > licm.ll <<'EOF'
define void @k(ptr %p, i32 %n, i32 %x, i32 %y) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %inv = mul i32 %x, %y
  %addr = getelementptr i32, ptr %p, i32 %i
  store i32 %inv, ptr %addr
  %i.next = add i32 %i, 1
  %cond = icmp slt i32 %i.next, %n
  br i1 %cond, label %loop, label %exit
exit:
  ret void
}
EOF
opt -S -passes='loop-mssa(licm)' licm.ll
```

```llvm title="licm 之后的 @k"
define void @k(ptr %p, i32 %n, i32 %x, i32 %y) {
entry:
  %inv = mul i32 %x, %y
  br label %loop

loop:                                             ; preds = %loop, %entry
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %addr = getelementptr i32, ptr %p, i32 %i
  store i32 %inv, ptr %addr, align 4
  %i.next = add i32 %i, 1
  %cond = icmp slt i32 %i.next, %n
  br i1 %cond, label %loop, label %exit

exit:                                             ; preds = %loop
  ret void
}
```

`%inv = mul %x, %y` 从 `loop` 搬到了 `entry`：两个操作数都在循环外定义，它本身没有副作用，所以可以在循环前只算一次。LICM（Loop Invariant Code Motion）分两步：

1. **哪里是循环**：用支配树找回边，得到自然循环。MLIR 的 `scf.for` 保留了循环结构，这一步免了；
2. **哪些值不依赖循环**：操作数都在循环外定义，或者本身已被外提。

`%inv` 是纯算术。循环里的 load 能不能外提，还要看循环里的 store 会不会写到它读的地址，这是下一节的别名分析。

### 5. 别名分析：LICM 能不能外提一个 load

把上一节的循环换成 C，乘数从参数改成从内存读：

```c title="alias.c：load p[0] 与 store q[i]"
void k(int *p, int *q, int n) {
  for (int i = 0; i < n; i++) {
    int x = p[0] * 2;   // p[0] 的地址与 i 无关
    q[i] = x;
  }
}
void kr(int *restrict p, int *restrict q, int n) {   // 同一个循环，参数加 restrict
  for (int i = 0; i < n; i++) {
    int x = p[0] * 2;
    q[i] = x;
  }
}
```

`p[0]` 的地址在循环里不变，但它的**值**不一定不变：如果 `q` 和 `p` 指向同一块内存，`q[0] = x` 就改写了 `p[0]`。用 `k(a, a, 3)` 调用、`a` 初值 `{1, 0, 0}`：

![p 与 q 别名时外提 load p[0] 改变结果](/img/in-post/compiler-skeleton-ir-ssa-and-passes-licm-alias.svg)

用 x86-64 clang 23.1.0（在 Compiler Explorer 上编译运行，`-O0`、`-O1` 结果相同）把原循环和手工外提后的版本各跑一次，输出与图一致：

```text
k:       2 4 4
hoisted: 2 2 2
```

外提把 load 从每次迭代的 store 之后挪到了整个循环之前；只有循环里没有任何 store 会写到这个地址时，结果才不变。回答「这条 store 会不会写到那个地址」的就是**别名分析**（alias analysis）。它对两个内存访问给出三种答案：

- **NoAlias**：一定不重叠，可以随意交换先后；
- **MustAlias**：一定是同一地址；
- **MayAlias**：不知道。编译器必须按会重叠处理，load 留在循环里。

`k` 的两个指针参数从哪来都可能，答案只能是 MayAlias。`restrict` 是程序员的承诺：通过 `p` 访问的内存不会经由别的指针访问，clang 把它翻译成 LLVM 参数上的 `noalias` 属性。同一个 clang 23.1.0 上 `clang -g0 -O1 -fno-unroll-loops -fno-vectorize -S -emit-llvm alias.c` 的输出，只保留相关的块，其余用 `...` 代替：

```llvm title="k 与 kr 在 -O1 之后的循环"
define dso_local void @k(ptr nofree noundef readonly captures(none) %0, ptr nofree noundef writeonly captures(none) %1, i32 noundef %2) local_unnamed_addr #0 {
  ...
8:
  %9 = phi i64 [ 0, %5 ], [ %13, %8 ]
  %10 = load i32, ptr %0, align 4, !tbaa !9
  %11 = shl nsw i32 %10, 1
  %12 = getelementptr inbounds nuw [4 x i8], ptr %1, i64 %9
  store i32 %11, ptr %12, align 4, !tbaa !9
  ...
define dso_local void @kr(ptr noalias nofree noundef readonly captures(none) %0, ptr noalias nofree noundef writeonly captures(none) %1, i32 noundef %2) local_unnamed_addr #0 {
  ...
5:
  %6 = load i32, ptr %0, align 4, !tbaa !9
  %7 = shl nsw i32 %6, 1
  ...
10:
  %11 = phi i64 [ 0, %5 ], [ %13, %10 ]
  %12 = getelementptr inbounds nuw [4 x i8], ptr %1, i64 %11
  store i32 %7, ptr %12, align 4, !tbaa !9
```

**说明**：

- `@k` 的循环块 `%8` 里，load 和 `* 2`（`shl`）都还在；`@kr` 的参数带 `noalias`，两条指令都到了循环前的块 `%5`，循环块 `%10` 里只剩 store。
- `@k` 里连 `shl` 也没有外提：LICM 只外提操作数都在循环外（或已被外提）的指令，`shl` 的操作数是循环里的 load，load 不动它就不动。
- 上一节命令里的 `loop-mssa(licm)` 说的就是这件事：LICM 借助 MemorySSA 查一个 load 在循环里有没有可能被改写的 store，MemorySSA 的答案来自别名分析。
- LLVM 的别名信息有几个来源：
  - 参数和返回值上的 `noalias`；
  - 不同的 `alloca` 与全局变量互不重叠；
  - 同一基址上常量偏移不重叠的访问；
  - C / C++ 的类型规则（`!tbaa` 元数据）：`int` 的 store 不会改写 `float` 的 load。上面两条访问都是 `int`，帮不上忙。

Triton 的 `TritonLICM`（v3.8.0 `lib/Dialect/Triton/Transforms/LoopInvariantCodeMotion.cpp`）不做别名分析，规则更粗：

- 非 load 的 op 要无副作用、可以投机执行才外提；
- `tt.load` 只在 `scf.for` 里、而且**整个循环只有读、没有任何写**时才外提。循环里有一条 `tt.store`，就一个 load 都不动；
- 外提时把「循环至少执行一次」（`lowerBound < upperBound`）并进 load 的 mask，循环一次都不跑时，提出来的 load 也不会访存。

matmul 的 K 循环里只有 load，store 在循环之后，正好满足这个条件。

### 6. 内联

```bash title="inline.ll 与 inline"
cat > inline.ll <<'EOF'
define internal i32 @sq(i32 %x) {
  %r = mul i32 %x, %x
  ret i32 %r
}
define i32 @m(i32 %a) {
  %s = call i32 @sq(i32 %a)
  %t = add i32 %s, 1
  ret i32 %t
}
EOF
opt -S -passes='inline,instcombine' inline.ll
```

```llvm title="inline 之后的 @m"
define i32 @m(i32 %a) {
  %r.i = mul i32 %a, %a
  %t = add i32 %r.i, 1
  ret i32 %t
}
```

调用被替换成函数体的副本，`%r.i` 的 `.i` 后缀是内联器加的。`@sq` 是 `internal`，不再被引用，也被删掉了。

内联省下的调用开销不多，它的价值是**打开优化的边界**：内联之后 `%x` 就是 `%a`，其他分析都能穿过原来的函数调用。HotSpot C2 的性能很大一部分来自内联，所以方法大小超过 `FreqInlineSize` 会明显影响性能。

Triton 默认**把所有 `@triton.jit` 子函数内联进 kernel**，写了 `@triton.jit(noinline=True)` 的除外。`make_ttir` 的第一个 pass 就是 inliner，之后的分析和优化大多只面对一个函数体（[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)）。

不内联会错过什么，看一个 `sum` 的变体，乘数从常量 2 换成一次函数调用：

```c title="sum_with_callee：乘数来自一次函数调用"
static int scale(int n, int factor) { return n * factor; }

int sum_with_callee(int *a, int n, int factor) {
  int s = 0;
  for (int i = 0; i < n; i++)
    s += a[i] * scale(n, factor);
  return s;
}
```

`n * factor` 每轮都一样，本来可以提到循环外。但它藏在 `scale` 里，LICM 在循环里只看到一条 `call`。[第七章第 2 节](#2-pipeline-是一个列表)用它看两个 pass 的先后。

### 7. 经典优化一览

| 优化 | 做什么 | 依赖的分析 | LLVM pass | HotSpot C2 对应 | Triton 对应 |
|---|---|---|---|---|---|
| 常量折叠 | 编译期算出常量运算 | 无（看操作数） | `instcombine`、`sccp` | 同名 | MLIR `canonicalize` 的 `fold` |
| 公共子表达式消除 | 合并相同运算 | 支配树、值编号 | `early-cse`、`gvn` | GVN | `cse`、`LoopAwareCSE` |
| 死代码消除 | 删无用指令 / 函数 | use-def、副作用 | `dce`、`adce`、`globaldce` | 同名 | MLIR `canonicalize` 内置、`symbol-dce` |
| 循环不变量外提 | 把不变计算移出循环 | 循环识别、支配、别名 | `licm` | 同名 | `TritonLICM` |
| 内联 | 把被调函数体复制到调用点 | 调用图、代价模型 | `inline` | 内联（C2 的核心） | `inliner`（默认全内联，`noinline=True` 除外） |
| 强度削减 | 乘法 → 移位、乘 → 累加 | 归纳变量 | `instcombine`（移位）、`loop-reduce`（累加） | 同名 | 前端 `constexpr` 折叠、MLIR `arith` canonicalization |
| 复制传播 | 消掉 `b = a` | SSA | `instcombine`（隐含） | 同名 | 改写 pattern 用 `replaceOp` 把旧值的使用全部换成新值 |

Table: 经典优化、依赖的分析与三家实现

### 8. canonicalization：把等价写法统一成一种

`x * 8`、`8 * x`、`x << 3` 是同一个意思。如果都留着，后面每个 pass 都要认得三种写法。**规范化**（canonicalization）把它们统一成一种，后面的 pass 只需匹配一个形状。

- LLVM 的 `instcombine` 兼任规范化器；
- MLIR 把它独立成 `canonicalize` pass，每个 Op 可以声明自己的规范化 pattern；
- 流水线里隔几个 pass 就跑一次：在 sm_80 / sm_90 上，Triton 的 `make_ttgir` 跑四次 `add_canonicalizer`。

它和优化的目标不同：优化求更快，规范化求**唯一**。规范形式偶尔略慢，换来的是后面所有 pass 都更简单。

## 七、pass 与 pass manager

### 1. pass 的粒度与两种类型

#### 1.1 粒度：一次看多大的 IR

上面每个 `-passes=` 后面的名字都是一个 **pass**：一个作用在 IR 某个单元上的函数。LLVM 的 pass 按作用单元分级：

| 粒度 | 作用对象 | 例子 |
|---|---|---|
| Module pass | 整个模块（所有函数、全局变量） | `globaldce`、`ipsccp` |
| CGSCC pass | 调用图的一个强连通分量 | `inline`（先处理被调函数，再处理调用者） |
| Function pass | 一个函数 | `instcombine`、`early-cse`、`mem2reg` |
| Loop pass | 一个循环 | `licm`、`loop-rotate`、`indvars` |

Table: LLVM pass 的粒度

MLIR 把这个分级推广成「作用在任意一种 Op 上」：`OperationPass<ModuleOp>`、`OperationPass<func::FuncOp>`，因为在 MLIR 里模块、函数、循环都是 Op（[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)）。

#### 1.2 analysis 与 transform

- **analysis** 只计算信息，不改 IR，例如支配树、别名分析、AxisInfo；
- **transformation** 改 IR，例如 `licm`、`inline`。

transform 向 pass manager 要一个 analysis 的结果，算过就直接用缓存。改完 IR 之后，缓存还能不能用，要由这个 transform 声明。

#### 1.3 改了 CFG，旧的支配树就作废

假设一个 pass 在 `sum` 的 `for.cond` 和 `for.body` 之间插入一个空块 `ph`，准备往里放东西：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：在 for.cond 与 for.body 之间插入 ph 之后，缓存里的旧支配树和重新算的支配树
flowchart LR
    subgraph OLD["缓存里的旧树：没有 ph"]
        direction TB
        a0["entry"] --> a1["for.cond"]
        a1 --> a2["for.body"]
        a1 --> a4["for.end"]
        a2 --> a3["for.inc"]
    end
    subgraph NEW["重新算的树：for.body 的父节点是 ph"]
        direction TB
        b0["entry"] --> b1["for.cond"]
        b1 --> p["ph"]
        b1 --> b4["for.end"]
        p --> b2["for.body"]
        b2 --> b3["for.inc"]
    end
    OLD ~~~ NEW
    classDef n fill:#e3f2fd,stroke:#1565c0,color:#222;
    classDef hot fill:#fff3e0,stroke:#ef6c00,color:#222;
    class a0,a1,a2,a3,a4,b0,b1,b3,b4 n;
    class p,b2 hot;
```

下一个 pass 如果拿到旧树，问「`ph` 支配 `for.body` 吗」，得不到正确答案，就可能把指令移错地方。两套基础设施的默认做法：

- **LLVM**：transform 返回一个 `PreservedAnalyses`，列出自己**保留**了哪些 analysis，其余的丢弃，下次有人要再重算。谎报保留是一类典型的 bug；
- **MLIR**：默认所有 analysis 在 pass 之后全部失效，要保留就显式调用 `markAnalysesPreserved`。

### 2. pipeline 是一个列表

`-O2` 不是一个 pass，是一个**有序列表**。`opt -passes='default<O2>' -print-pipeline-passes` 能把它打印出来，LLVM 23.1.1 上是 119 项（[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)里有节选）。

#### 2.1 顺序会改变结果

用上一章的 `sum_with_callee`，输入 {3, 1, 4}、`n = 3`、`factor = 2`，看两个 pass 谁先谁后，各要执行几次乘法：

![内联与 LICM 的先后决定乘法次数](/img/in-post/compiler-skeleton-ir-ssa-and-passes-inline-licm-order.svg)

先内联、再 LICM 的真实输出：

```bash title="看每个 pass 改了什么"
opt -S -print-changed -passes='cgscc(inline),function(loop-mssa(licm))' sum-callee.mem2reg.ll
```

```llvm title="InlinerPass 之后：call 换成了乘法，还在循环里"
for.body:                                         ; preds = %for.cond
  ...
  %mul.i = mul nsw i32 %n, %factor
  %mul = mul nsw i32 %0, %mul.i
```

```llvm title="LICMPass 之后：乘法到了循环前"
; Preheader:
entry:
  %mul.i = mul nsw i32 %n, %factor
  br label %for.cond
```

- **先内联再 LICM**：循环前 1 次，循环里 3 次，共 4 次；
- **先 LICM 再内联**：LICM 跑的时候循环里是 `call`，它报告没有改动；之后内联把乘法放进循环，没有人再来外提，仍是 6 次。

这个问题叫 **phase ordering**（pass 排序）：没有对所有程序都最好的顺序，只有经验。常见的经验是内联在大多数优化之前，`instcombine` 在几乎每个大 pass 之后清理碎屑，向量化在循环优化之后。

#### 2.2 读 `make_ttir`

Triton 的编译器也是一个列表。`third_party/nvidia/backend/compiler.py` 的 `make_ttir` 只有这几行：

```python title="Triton 的 make_ttir：pass 列表"
def make_ttir(mod, metadata, opt, capability):
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    passes.common.add_inliner(pm)
    if capability // 10 < 9:
        passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
    passes.common.add_canonicalizer(pm)
    passes.ttir.add_combine(pm)
    passes.ttir.add_reorder_broadcast(pm)
    passes.common.add_cse(pm)
    passes.common.add_symbol_dce(pm)
    passes.ttir.add_loop_unroll(pm)
    pm.run(mod, 'make_ttir')
    return mod
```

| pass | 做什么 | 为什么排在这里 |
|---|---|---|
| `inliner` | 把子函数内联进 kernel | 先打开边界，后面都只看一个函数体 |
| `rewrite_tensor_descriptor_to_pointer` | 把张量描述符改写成普通指针 | 只在 Hopper 之前的架构上跑：那些架构没有 TMA。越早改，后面越不用管描述符 |
| `canonicalizer` | 统一等价写法 | 给下面的模式匹配铺路 |
| `combine` | Triton 特有的模式组合，如 `dot + add → dot(acc)` | 要等内联完，`dot` 和 `add` 才在同一个函数体里 |
| `reorder_broadcast` | 把广播移到逐元素运算之后 | 减少在大张量上做的重复运算 |
| `cse` | 合并相同运算 | 清理前面几步留下的重复 |
| `symbol_dce` | 删掉没有引用的函数 | 兜底：被内联的 private 函数，inliner 自己已经删了 |
| `loop_unroll` | 展开被标注的循环 | 放在最后，前面的 pass 只处理一份循环体 |

Table: `make_ttir` 的 pass 与排在这里的理由

`make_ttgir` 和 `make_llir` 是同样形状的更长的列表。**读一个 MLIR 编译器，先找到这个列表**：它规定了 IR 按什么次序变成什么样。从[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)到[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)，就按这个次序走。

### 3. 观察 pipeline：print-after-all

pass manager 能**在每个 pass 前后打印 IR**。三套工具各有开关：

| 工具 | 开关 |
|---|---|
| LLVM 的 `opt` | `-print-after-all`；只打印有改动的用 `-print-changed` |
| MLIR 的 `mlir-opt` | `--mlir-print-ir-after-all` |
| Triton | 环境变量 `MLIR_ENABLE_DUMP=1`；打印的是每个 pass **之前**的 IR |

Table: 打印每个 pass 前后的 IR

上一节就是用 `-print-changed` 看到 `%mul.i` 在哪个 pass 之后离开循环的。反过来查问题也一样：「哪个 pass 把这个 load 从 128 bit 变成了 32 bit」，就是找 IR 第一次变坏的位置。完整流程见[《编译器开发者的工作台》](/ml-compiler-developer-workbench.html)。

## 八、lowering 与渐进式下降

### 1. 每一层丢掉什么

**lowering**（下降）是把高层的构造用低层的构造表达出来：`for` 循环变成条件跳转，数组下标变成指针算术，张量运算变成循环嵌套，块级操作变成每线程的操作。每次下降都**丢掉信息**，因为低层表示里没有位置放它。

先看 `sum` 的循环在四层里各写成什么，橙色标的是同一个 `s`：

![sum 的循环在四层里的表示](/img/in-post/compiler-skeleton-ir-ssa-and-passes-sum-four-forms.svg)

到 LLVM IR，`for` 这个词没有了；到 arm64，`s` 也没有名字了，只剩寄存器 `w8`。逐层列出来：

| 层 | 表示 `sum` 的循环的方式 | 能直接做的优化 | 丢掉的信息 |
|---|---|---|---|
| AST | `ForStmt` 节点，有 init / cond / inc / body 四个孩子 | 语法层的：`+=` 展开、常量表达式求值 | — |
| 结构化 IR（MLIR `scf.for`） | 一个带 Region 的 Op，iter_args 显式列出 | 循环变换（交换、分块、展开、流水化）：循环结构是一等公民 | 语法糖 |
| CFG 上的 SSA（LLVM IR） | 五个基本块 + 一条回边 + 两个 φ | 标量优化全部；循环优化要先找回循环 | **循环结构**（要重新识别）、**归约变量的语义**（`s` 只是一个 φ） |
| 机器码（arm64） | 寄存器、跳转、条件码 | 指令调度、peephole | **类型**、**SSA**、**基本块边界**（只剩地址） |

Table: 每一层表示 sum 循环的方式与丢掉的信息

丢掉之后，依赖这条信息的优化就很难再做。所以有一条基本原则：**每个优化做在信息还在的最高一层**。

- 循环分块在结构化 IR 上做：循环还在；
- 寄存器分配在机器层做：只有那里知道有几个寄存器；
- 算子融合在张量层做：只有那里看得出「这两个 op 都是逐元素的、shape 相同」。

### 2. 一步到位与渐进式下降

#### 2.1 为什么要多层

前端可以直接生成机器码，但那意味着**所有优化都在同一层做**，而没有一层同时拥有所有需要的信息。优化编译器的做法是**渐进式下降**（progressive lowering）：多层 IR，每层做适合它的优化，然后下降一层。

#### 2.2 LLVM 只有一层中端 IR，各家各补一层

所有前端都要把自己的高层语义压平到 LLVM IR，才能用它的优化；压平的时候高层信息就丢了。想在高层做优化的语言，各自在上面加一层：

- Swift 加了 SIL；
- Rust 加了 MIR；
- Julia 加了自己的 SSA IR。

每个项目都要重做一遍 IR 的基础设施：打印、解析、验证、pass manager、模式改写。MLIR 要解决的就是这个重复（[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)）。

#### 2.3 Triton 的四层，与元素 `[3, 5]`

Triton 从 Python 函数出发，经过 TTIR、TTGIR、LLVM IR，到 PTX / SASS：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：Triton 的渐进式下降：Python → TTIR（无 layout）→ TTGIR（带 layout）→ LLVM IR（每线程标量）→ PTX / SASS，每层能做什么、丢掉什么
flowchart TB
    py["<b>Python 函数</b><br/>• 信息：源码结构、constexpr 实参值、整数实参的对齐"]
    ttir["<b>TTIR：块级张量 op，无 layout</b><br/>• 能做：代数简化、广播重排、AxisInfo 分析<br/>• 丢掉：Python 语法、函数边界（全内联）"]
    ttgir["<b>TTGIR：张量带 layout</b><br/>• 能做：layout 选择与传播、Tensor Core 匹配、软件流水<br/>• 丢掉：「谁算哪个元素都行」的自由，每个张量已经钉到具体的线程分布"]
    llir["<b>LLVM IR：每线程的标量 / 向量代码</b><br/>• 能做：标量优化<br/>• 丢掉：张量、layout、块级语义"]
    ptx["<b>PTX → SASS</b><br/>• 能做：寄存器分配、指令调度<br/>• 丢掉：到 SASS 时，类型和虚拟寄存器都没有了"]
    py --> ttir --> ttgir --> llir --> ptx

    classDef ir fill:#dde9f7,stroke:#2e6da4
    classDef hot fill:#fdf1d6,stroke:#b9770e
    class py,ttir,llir,ptx ir
    class ttgir hot
```

在 `tensor<128x64xf32>` 里取一个元素，第 3 行第 5 列，跟它走完这几层。设 4 个 warp（128 个线程），layout 是 `<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>`：

![元素 [3, 5] 在四层里各是什么](/img/in-post/compiler-skeleton-ir-ssa-and-passes-element-four-layers.svg)

- **TTIR**：它是张量的第 3 行第 5 列，还没有线程；
- **TTGIR**：layout 说它归线程 49（warp 1、lane 17），是这个线程持有的第 1 号元素（从 0 数）。线程 49 一共持有 64 个元素：第 3、11、19、…、123 行的第 4–7 列；
- **LLVM IR**：线程 49 的 64 个元素是一个 64 字段的 struct，它是第 1 个字段。代码里已经没有「第 3 行第 5 列」；
- **PTX**：一个 32 位虚拟寄存器。

这个 layout 按 Triton 选默认 layout 的规则推出，前提是指针按 16 字节对齐、行内连续；怎样读它、怎样推出来，见[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)。

TTIR 和 TTGIR 之间那条线，是 Triton 的一个关键设计：**layout 什么时候进入 IR**。太早，AxisInfo 这类与 layout 无关的分析要在每种 layout 上重做；太晚，layout 相关的优化没有地方做。Triton 放在 `ConvertTritonToTritonGPU` 这一步：之前的 IR 不知道有线程，之后的优化都围绕 layout。

### 3. 三个决定各属于哪一层

| 决定 | 需要的信息 | 对的那一层 | 在 Triton 里的位置 |
|---|---|---|---|
| `a * b + c` 两个 op 是否融合成一个 kernel | 两个 op 的 shape、是否逐元素、中间结果有没有别的使用者 | 张量层（图） | Inductor 这样的图编译器：进入 Triton 之前已经融合好，一个 Triton kernel 就是一个融合组 |
| 每个线程持有 `[128, 64]` 张量的哪 64 个元素 | 张量 shape、访存的连续性、后续 op 需要的布局 | 带 layout 的张量层 | TTGIR 的 Coalesce / RemoveLayoutConversions |
| 这个线程的 64 个元素用几个寄存器、要不要 spill | 全 kernel 的活跃值数量、目标架构的寄存器文件大小 | 机器层 | `ptxas` |

Table: 三个决定各属于哪一层

知道每个决定在哪一层，就知道遇到问题时去哪一层找：

- 第二个，Triton 的用户能影响：写 Gluon，或者加 `tl.multiple_of` 提示；
- 第三个，几乎不能影响，因为它发生在 Triton 之外。能做的是间接调整，例如增加 `num_warps`，让每个线程少持有一些元素。

## 九、ML 为什么需要自己的编译器

### 1. 标量 IR 上做不出来的事

#### 1.1 同一行代码，两层 IR 并排看

回到开头的问题。`out = a * b + c`，三个张量的 shape 都是 `[128, 64]`：

![a * b + c 在标量层和张量层的 IR](/img/in-post/compiler-skeleton-ir-ssa-and-passes-two-irs.svg)

图里两段是手写的示意，左边只写出循环体。左边一次看一个元素，例如 `k = 3 × 64 + 5 = 197` 就是元素 `[3, 5]`，但 IR 里只有 197 和一串地址算术。LLVM 在这上面能做的有：

- 把 `fmul` + `fadd` 合成 `fma`：在生成机器码时做，还要前端允许浮点收缩；
- 向量化最内层循环，把 4 个或 8 个标量打包成一条 SIMD 指令；
- 展开循环，外提不变量。

下面四件事要用到右边才有的信息。

#### 1.2 融合：省掉中间结果的一写一读

假设 `t = a * b` 和 `out = t + c` 是两个分开的循环（或两个 kernel），中间结果 `t` 要先写进内存再读出来。用 3 个元素手算，`a` 和 `b` 就是 `sum` 里的 {3, 1, 4} 和 2：

![融合省掉 t 的一写一读](/img/in-post/compiler-skeleton-ir-ssa-and-passes-fusion.svg)

融合之后 `t` 留在寄存器里，每个元素从 4 读 2 写变成 3 读 1 写。放大到 `[128, 64]` 的 f32，`t` 有 128 × 64 × 4 = 32 KiB，一写一读共省 64 KiB 的搬运。

- **在标量层**，要证明两个循环的迭代空间相同、`t` 没有别的使用者、合并后访存顺序仍合法。这是**多面体分析**（polyhedral analysis）的课题。LLVM 有 Polly 做这件事，但它不在默认的 `-O3` 里；对下标的形式有要求，默认不接受非仿射下标，指针可能重叠时还要在运行时加检查。
- **在张量层**，条件直接写在 IR 上：两个 op 都是逐元素的，shape 相同，`t` 只有一个使用者。Inductor 的融合决策就在这一层做（《PyTorch 深度实践》的《编译执行与图优化》）。

#### 1.3 layout：地址算术里没有「二维张量」

`a` 在内存里是行优先还是列优先？每个线程持有哪些元素？要不要先转置到 shared memory？标量 IR 只看到地址 `a + 788`，不知道它来自一个二维张量的第 3 行第 5 列，也就没法换一种排法。Triton 把 layout 做成类型的一部分，编译器才能对它推理。

#### 1.4 矩阵指令：从三层循环里认出一个矩阵乘

`mma.sync` 一条指令算一个 16×8×16 的矩阵乘。在标量层，要从三层循环里认出「这是矩阵乘，可以换成 `mma`」：循环的顺序、下标的写法、累加的位置稍有不同，模式就对不上。

- LLVM 的 `llvm.matrix.*` intrinsic 走的是另一条路：让前端把矩阵语义传下来，不从循环里找；
- Polly 能识别矩阵乘形状的循环，做分块和打包，但不会选 GPU 的矩阵指令；
- 在张量层，`tt.dot` 就是一个 op，`AccelerateMatmul` 直接为它选指令（[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)）。

#### 1.5 内存规划：哪些张量可以共用一块内存

张量层知道每个张量多大、从哪个 op 活到哪个 op，不同时活着的两个张量可以复用同一块缓冲区，这是一个区间调度问题。到了标量层，每个张量只剩一个 `alloca` 或一个指针参数，编译器看不出它们的大小和生命周期。

**小结**：标量 IR 丢掉了张量语义，而 ML 负载的大收益大多来自张量语义。

> [!NOTE] 自动微分与分布式切分
> 从前向图生成反向图、把一个张量运算切到多卡，属于程序变换，不是优化。它们一般也在张量层做，因为要按 op 的数学定义来变换。标量层也有自动微分的做法（Enzyme 直接在 LLVM IR 上求导），但要先从循环和内存访问里还原出同样的信息。

### 2. GPU 让问题多了一维

CPU 编译器一般只管一个线程的指令流。GPU 的一个 kernel 是成千上万个线程的行为，**哪个线程算哪个元素**也要有人决定。回看[第八章](#23-triton-的四层与元素-3-5)那张 128 × 64 的网格：

- **CUDA C++**：网格由程序员写死，`threadIdx.x` 的算式就是映射，nvcc 只优化单个线程的代码；
- **Triton**：程序员写块级代码，网格由编译器定。所以它需要一层能表达和推理线程映射的 IR，这就是 TTGIR 的 layout。

这一维是 ML 编译器和传统编译器的一个重要区别，从[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)到[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)都在讲它。把矩阵乘的决定逐项列出来，CUDA C++、Triton、TVM 三家分别交给程序员、编译器的固定策略和搜索，对照表见[《TVM》](/tvm-schedule-language-and-auto-tuning.html)。

### 3. 三类 ML 编译器

按输入和作用的层，ML 编译器分三类：

| 类别 | 输入 | 输出 | 主要工作 | 例子 |
|---|---|---|---|---|
| 图编译器 | 整个模型的算子图 | 融合后的子图 + 每个子图的 kernel 调用 | 算子融合、layout 变换、内存规划、常量折叠、分布式切分 | XLA（HLO）、TVM Relax、Inductor 的调度层、TensorRT |
| kernel 编译器 | 一个 kernel 的块级 / 循环级描述 | 一个 GPU kernel 的机器码 | 线程映射、访存合并、shared memory 分块、软件流水、匹配矩阵指令 | Triton、CUDA Tile IR、TVM TensorIR、Halide、Inductor 的 codegen、CUTLASS / CuTe（模板元编程形式） |
| 通用后端 | 标量 / 向量 IR | 机器码 | 指令选择、调度、寄存器分配 | LLVM（NVPTX / AMDGPU 后端）、`ptxas`、`nvcc` 的后半段 |

Table: 三类 ML 编译器

三类是叠着用的，同一个 kernel 编译器可以接在不同的图编译器后面：

- **PyTorch**：Inductor（图）生成 Triton（kernel），Triton 生成 LLVM IR（后端）；
- **XLA**：HLO 融合完之后，含矩阵乘或 softmax 的融合块在 GPU 上交给 Triton 生成代码，由 XLA 选好分块大小；其余融合块由 XLA 自己的 emitter 直接产出 LLVM IR（[XLA:GPU 架构文档](https://openxla.org/xla/gpu_architecture)）。

Triton 这一类还有一个同类方案。NVIDIA 的 **CUDA Tile IR** 也是块级的 MLIR 方言，随 CUDA 13.1 发布，方言在 2026 年 1 月开源。NVIDIA 为 Triton 做了一个实验性后端，把 TTIR 直接翻成 Tile IR，跳过 TTGIR 和 PTX，线程映射改由 NVIDIA 的编译器决定；首发只支持 Blackwell（[NVIDIA 的介绍](https://developer.nvidia.com/blog/advancing-gpu-programming-with-the-cuda-tile-ir-backend-for-openai-triton/)，2026-01-30，厂商自述）。本系列讲的是 Triton 默认的那条路。

本系列的主体是第二类，用第三类做地基（[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)），[《TVM》](/tvm-schedule-language-and-auto-tuning.html)同时对照第一、二类。

### 4. 家谱

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 230}}}%%
%% 图：编译器家谱：LLVM → MLIR 提供基础设施，Halide → TVM 提供调度思想；Triton 2022 年重写到 MLIR，之后被 Inductor 和 XLA 用来生成 kernel
flowchart TB
    llvm["<b>LLVM（2003）</b><br/>通用中端 + 多后端"]
    nvvm["<b>nvcc / NVVM（2007 起）</b><br/>2012 转 LLVM<br/>CUDA C++ → PTX"]
    halide["<b>Halide（2012）</b><br/>算法 / 调度分离"]
    xla["<b>XLA（2017）</b><br/>HLO 图编译器，TPU 的编译器"]
    tvm["<b>TVM（2017）</b><br/>Halide 的调度 + 自动调优 + 图层"]
    tritonp["<b>Triton 论文（2019）</b><br/>块级编程，LLVM 直出"]
    mlir["<b>MLIR（2019）</b><br/>多层 IR 基础设施"]
    triton["<b>Triton 2.0 起（2022）</b><br/>重写为 MLIR 方言：TTIR / TTGIR"]
    inductor["<b>TorchInductor（2023）</b><br/>图层 + 生成 Triton"]
    tir["TVM TensorIR / Relax（2022–）"]
    stablehlo["<b>StableHLO</b><br/>从 HLO 演化来的算子集，MLIR 方言"]
    iree["<b>IREE</b><br/>MLIR 上的图编译器，也管 kernel"]
    tileir["<b>CUDA Tile IR（2025）</b><br/>NVIDIA 的块级 MLIR 方言"]
    gluon["<b>Gluon（2025）</b><br/>显式 layout 的 Triton 子语言"]

    llvm --> nvvm
    llvm --> tritonp
    halide --> tvm
    llvm --> mlir
    mlir --> triton
    tritonp --> triton
    xla --> stablehlo
    mlir --> stablehlo
    mlir --> iree
    stablehlo -->|"输入"| iree
    mlir --> tileir
    triton -. "实验性后端" .-> tileir
    triton -->|"生成 kernel"| xla
    triton -->|"生成 kernel"| inductor
    tvm --> tir
    triton --> gluon
    nvvm -. "同一级 ptxas" .- triton

    classDef infra fill:#dde9f7,stroke:#2e6da4
    classDef kern fill:#fdf1d6,stroke:#b9770e
    classDef graphlayer fill:#e6f2e6,stroke:#3a7d44
    class llvm,mlir,stablehlo infra
    class nvvm,halide,tritonp,triton,tir,gluon,tileir kern
    class xla,tvm,inductor,iree graphlayer
```

颜色对应上一节的分类：绿色是图编译器，黄色是 kernel 编译器（nvcc 也放在这里，它的输入是单个 kernel），蓝色是大家共用的基础设施，通用后端 LLVM 在其中。TVM 横跨图层和 kernel 层。

- **LLVM → MLIR** 这一支提供基础设施；
- **Halide → TVM** 这一支提供「算法与调度分离」的思想；
- **Triton** 起初直接产出 LLVM IR，2022 年的 2.0 重写到 MLIR 上，之后的 Linear Layout、warp specialization、Gluon 都是方言和 pass 的形式。所以本系列先讲两篇 MLIR，再讲 Triton。

## 十、本文小结

1. **三段**：前端产出 IR，中端改写 IR，后端出机器码；共享中端和后端，M × N 变成 M + N。JIT 编译时还知道实参，可以特化。nvcc 和 Triton 都有两级后端：LLVM 出 PTX，`ptxas` 出 SASS。
2. **IR 的形态**：优化用的 IR 是线性的三地址码，切成基本块，组成 CFG。抽象层级、控制流是否结构化、线性还是图，决定了它能做什么优化；LLVM IR 选的是低层、非结构化、线性。
3. **SSA**：每个值在文本上只有一个定义。`sum({3, 1, 4})` 的 `s` 从一个写了 4 次的内存槽，变成 φ `%s.0` 依次取 0、6、8、16。φ 放在定义所在块的支配边界上；MLIR 用块参数和 iter_args 做同一件事。
4. **数据流分析**：格、传递函数、汇合、方向，加不动点迭代；SSA 上可以只沿 use-def 边传播。结论一定安全，但可能偏保守。Triton 的 AxisInfo 就是一个稀疏前向分析。
5. **经典优化**：每个优化都要先有依据。LICM 外提 load 要靠别名分析；`TritonLICM` 不做别名分析，只在循环里没有写操作时外提 `tt.load`。canonicalization 求唯一，不求更快。
6. **pass 与顺序**：改了 IR，过期的 analysis 要作废。`sum_with_callee` 先内联再 LICM，乘法从 6 次降到 4 次；反过来仍是 6 次。`make_ttir`、`make_ttgir`、`make_llir` 就是 Triton 的三个 pass 列表。
7. **lowering**：每次下降都丢信息，所以每个优化做在信息还在的最高一层。元素 `[3, 5]` 在 TTGIR 归线程 49，到 LLVM IR 只是 struct 的一个字段，到 PTX 只是一个寄存器。
8. **ML 的编译器**：融合、layout、矩阵指令、内存规划要靠张量语义，标量 IR 上已经没有；GPU 又多出线程映射这一维。图编译器、kernel 编译器、通用后端叠着用，Triton 是中间那一类，建在 MLIR 和 LLVM 上。

这些概念最成熟的实现是 LLVM，Triton 和 XLA:GPU 最后都落到它。[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)讲 LLVM 本身：IR 的完整结构、pass 流水线、后端的指令选择、调度与寄存器分配，以及 NVPTX 后端怎样生成 PTX、`ptxas` 又决定了什么。

## 十一、自测

1. 下面的 CFG：`A → B`，`A → C`，`B → D`，`C → D`，`D → E`。写出每个块的直接支配者，以及 DF(B)、DF(C)、DF(D)。

   <details markdown="1"><summary>答案</summary>
   idom(B) = A，idom(C) = A，idom(D) = A（到 D 的路径可以经 B 也可以经 C，所以 B、C 都不支配 D；A 是离 D 最近的必经块），idom(E) = D。DF(B) = {D}（B 支配它自己这个 D 的前驱，但不严格支配 D）；DF(C) = {D}；DF(D) = ∅（D 的后继 E 被 D 严格支配）。若变量 v 在 B 和 C 各赋值一次，它的 φ 放在 D，且只放一个。
   </details>

2. Triton 的一个 `scf.for` 循环里有一条与循环无关的 `tt.load`（地址不随迭代变化），循环末尾还有一条 `tt.store`，写的是另一个输出张量。`TritonLICM` 会把这个 load 提出循环吗？LLVM 的 `licm` 在同样的情况下靠什么决定？

   <details markdown="1"><summary>答案</summary>
   不会。`TritonLICM` 不做别名分析，只有整个循环没有写操作时才外提 `tt.load`；循环里有 `tt.store`，哪怕写的是别的张量，load 也留在循环里。LLVM 的 `licm` 借助 MemorySSA 与别名分析逐对判断：store 与 load 是 NoAlias（例如参数带 `noalias`、两个不同的 `alloca`）就可以外提，MayAlias 就不能（[第六章](#5-别名分析licm-能不能外提一个-load)）。
   </details>

3. 常量传播的格是 ⊥ < 常量 < ⊤。一个 φ 有三个入边，分别带来 ⊥、5、5。φ 的结果是什么？如果第三条边带来 7 呢？为什么 ⊥ 与 5 汇合得到 5 而不是 ⊤？

   <details markdown="1"><summary>答案</summary>
   第一种：5（⊥ 是「这条边尚无信息 / 不可达」，不影响结果；5 与 5 一致）。第二种：⊤（5 与 7 冲突）。⊥ 是格的最小元，表示「还没有任何证据」，任何值与它汇合都取那个值——这样迭代才能从一个乐观的起点单调上升到不动点；如果把 ⊥ 当成 ⊤ 处理，所有循环里的值第一轮就会被标成 ⊤，永远发现不了循环里的常量。
   </details>

4. `make_ttir` 里 `add_inliner` 排在 `add_combine` 之前。如果把它挪到 `add_combine` 之后，下面两种写法里的 `dot + add` 还能合并成 `dot(acc)` 吗？
   - 甲：`tl.dot` 和加法都写在同一个 `@triton.jit` 子函数里；
   - 乙：子函数只做 `tl.dot` 并返回结果，加法写在 kernel 里。

   <details markdown="1"><summary>答案</summary>
   甲能，乙不能。`Combine` 作用在整个模块上，子函数的函数体也会匹配，甲的 `dot` 和 `add` 在同一个函数体里，照样合并。乙在 `combine` 跑的时候，加法的操作数是 `tt.call` 的返回值，看不到 `dot`；等内联把两者放到一起，`make_ttir` 后面已经没有第二次 `combine`。这和 `sum_with_callee` 先 LICM 再内联是同一种损失。
   </details>

5. 对 `sum` 换一组输入：`a = {5, 2}`、`n = 2`。写出 `%s.0` 和 `%add` 每一轮的值，以及返回值。

   <details markdown="1"><summary>答案</summary>
   第 0 轮：`%s.0` = 0，`%add` = 0 + 5 × 2 = 10。第 1 轮：`%s.0` = 10，`%add` = 10 + 2 × 2 = 14。第三次进入 `for.cond` 时 `%s.0` = 14，`%i.0` = 2，条件为假，返回 14。`%s.0` 一共取了 3 个值，比循环轮数多一个。
   </details>

6. 把 `out = relu(a @ b + c)` 交给 LLVM（假设前端已把它写成标量循环）和交给 Triton（写成 `tl.dot` 后接 `tl.maximum`），各说一个前者做不到、后者能做到的优化，以及一个两者都做不到、要在更高一层（图编译器）才能做的优化。

   <details markdown="1"><summary>答案</summary>
   前者做不到、后者能做：把 `a @ b` 匹配到 `mma.sync` / `wgmma`（标量循环里识别矩阵乘几乎不可能，`tt.dot` 一个 op 直接选指令）；或者把 `+ c` 和 `relu` 融合进 GEMM 的 epilogue（在 TTGIR 上它们是同一个 kernel 里累加器 layout 上的逐元素 op）。两者都做不到：如果 `out` 接下来要喂给另一个 matmul，决定「这两个 matmul 要不要合成一个 kernel、`out` 要不要落回 HBM」——这需要看到两个 kernel 之外的图，是 Inductor / XLA 这类图编译器的融合决策；一个 Triton kernel 只知道自己。
   </details>

[^q0]: LLVM 上的优化指**标量层**的改写：`fmul + fadd → fma` 的指令组合、把最内层循环的若干次标量运算打包成 SIMD 的向量化、循环展开、不变量外提、复制传播，都以「一个线程的一条指令流」为对象，依赖 SSA 的 use-def 链和 CFG 上的数据流分析。Triton 上的优化指**张量层**的改写：为 `tensor<128x64xf32>` 选每线程持有哪些元素的 layout（Coalesce）、消除 layout 转换（RemoveLayoutConversions）、把 `tt.dot` 匹配到 Tensor Core 指令（AccelerateMatmul）、把 K 循环的 load 提前若干迭代（Pipeline）、把几个逐元素 op 放进同一个 kernel、中间结果不落回显存——以「一个块级张量运算」为对象，依赖的是 shape、layout 和 AxisInfo 这类张量级的信息。详见[第八章](#八lowering-与渐进式下降)与[第九章](#九ml-为什么需要自己的编译器)。

[^q1]: 因为 lowering 到标量 IR 时张量语义已经丢掉：LLVM IR 只看到循环、地址算术和标量运算，「这是一个 `[128, 64]` 的张量」、「这两个 op 都是逐元素的」、「这三层循环是一个矩阵乘」都不再是 IR 里的概念，要靠多面体分析或复杂的模式匹配从循环里重新发现，循环的写法稍有变化就可能认不出来。GPU 上还多一维：**线程映射**（哪个线程算哪个元素）在标量 IR 里是程序员写死的 `threadIdx` 算术，编译器无从改变；Triton 把它做成类型的一部分（layout）才能对它优化。每个优化要做在信息还在的最高一层——这就是 ML 编译器要在 LLVM 之上再加张量层 IR 的原因。详见[第八章](#八lowering-与渐进式下降)与[第九章](#九ml-为什么需要自己的编译器)。
