---
layout: post
title: ML 编译器内部：从 SSA、MLIR 到 Triton 编译器（总纲）
subtitle: Inside ML Compilers, from SSA and MLIR to the Triton Compiler
tags: [Compiler, MLIR, LLVM, Triton, TVM, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-17 22:00:00
---


## 内容简介

> **更新 @2026-12-11**：本系列引用的是 LLVM 23.1.1（2026-09-08 发布）、Triton v3.8.0（2026-08-28 发布）、TVM v0.26.0（2026-08-05 发布）、PyTorch 2.14.0（2026-09-02 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

《ML 编译器内部：从 SSA、MLIR 到 Triton 编译器》是 [AI-Infra 学习地图](/ai-infra-learning-roadmap.html)上唯一的**选修**系列。它面向两类人：已经用 Triton 写过 kernel、想知道编译器替自己做的那些决定是**怎么**做出来的工程师；以及准备进入 Triton、MLIR、TVM 这类项目做编译器开发的贡献者。

它回答的问题是：

> **一段块级的张量程序，怎样一步步变成一条条 GPU 指令？中间每一个决定——这个张量每个线程持有哪几个元素、这条 load 为什么是 128 bit、这个 barrier 为什么插在这里、这个循环的 load 为什么提前了两轮——是哪一个 pass 做的，凭什么分析结果做的？[^q0]**

地图上的两个系列已经把编译器当作黑盒讲过一遍：《PyTorch 深度实践》的《编译执行与图优化》讲 `torch.compile` 的流水线（Dynamo 捕获 → AOTAutograd 变换 → Inductor 生成 Triton），《GPU Kernel 工程》的《Triton——块级编程与编译器的边界》讲 Triton 的编程模型和它的六层编译流水线（Python → TTIR → TTGIR → LLVM IR → PTX → cubin），并教读者去读 TTGIR 里的 `#blocked` 和 PTX 里的 `mma.sync`。那两篇回答了"编译器做了什么"。这个系列回答"**编译器怎么做到的**"：

| 黑盒视角（已在主线覆盖） | 打开黑盒（本系列） |
|---|---|
| Triton 有六层 IR | 每一层 IR 的数据结构是什么，为什么要分这么多层 |
| 编译器为张量选了 `#blocked<{sizePerThread=[8], …}>` | 这个 layout 是 `Coalesce` pass 根据 `AxisInfo` 分析的 contiguity 选的；layout 本身是 $$\mathbb{F}_2$$ 上的一个线性映射 |
| `tl.dot` 用上了 Tensor Core | `AccelerateMatmul` 按架构选 MMA 版本、改写操作数 layout；`DotOpToLLVM` 把它变成 `mma.sync` / `wgmma` 内联汇编 |
| `num_stages=3` 让 K 循环流水化 | 流水化是几个 pass 的合作：定 load 提前几个迭代、给每个 op 分 stage、把 load 拆成异步拷贝加等待、再按调度展开循环 |
| `__syncthreads()` 的位置由编译器决定 | `Membar` 分析在 shared memory 的读写依赖之间插 barrier，`AllocateSharedMemory` 用活跃区间做分配 |
| "Triton 对不规整的代码效果差" | pass 的模式匹配失败时退回了保守路径——能在 IR 上指出是哪个 pass、哪一条模式没匹配上 |

Table: 黑盒视角与打开黑盒的对照

要做到这一点，需要先补上通用编译器的机制：IR、SSA、数据流分析、pattern rewrite、dialect conversion、LLVM 后端。它们不是 Triton 特有的，而是 Triton、TVM、XLA、Inductor 乃至 Java 的 C2 / Graal 共同的语言。系列开头四篇讲这套语言；接着的《Triton 编译器》各篇用它读 Triton 的源码，跟着同一个 matmul 从 Python 走到机器码；[《编译器开发者的工作台》](/ml-compiler-developer-workbench.html)讲编译器出错时怎样定位、怎样改；[《TVM》](/tvm-schedule-language-and-auto-tuning.html)最后对照另一条路。


## 缩写

{% include glossary-table.html series="ml-compilers" %}

## 为什么写这个系列？

### Triton 是 AI-Infra 的"第二种 kernel 语言"，而它的行为由编译器决定

`torch.compile` 生成的所有 GPU 代码是 Triton，vLLM、SGLang、FlashInfer 里大量融合算子是 Triton，Unsloth、Liger-Kernel 这类训练加速库几乎全部是 Triton。这些代码的性能不取决于程序员写了什么，而取决于编译器对它做了什么：同一个 kernel，编译器能不能证明 `tl.load` 的指针按 16 字节对齐，决定它是一条 `ld.global.v4.b32` 还是四条 `ld.global.b32`；一个 layout 转换能不能被消除，决定 epilogue 有没有一次 shared memory 往返。

只会"用"Triton 的工程师，遇到性能问题只能试——换 `BLOCK_SIZE`、加 `tl.multiple_of`、调 `num_stages`——因为不知道编译器在看什么。能读编译器的工程师，会 dump 出 TTGIR，看到 `sizePerThread = [1]`，知道是 `AxisInfo` 没推出 contiguity，再回头看是哪个指针运算把信息丢了。这个系列要把读者从前一种变成后一种。

### MLIR 已经是 ML 编译器的通用基础设施

Triton 编译器是一组 MLIR 方言和 pass；`torch-mlir`、IREE、XLA 的 StableHLO，以及许多 AI 加速器厂商的编译器，都建立在 MLIR 上。TVM 是例外，它自成一套 IR，和 MLIR 只在 LLVM 处相遇。MLIR 定义了一套所有这些项目共享的词汇——Operation、Region、Dialect、Pass、Pattern、Conversion——和一套共享的工具（`mlir-opt`、`--mlir-print-ir-after-all`、lit / FileCheck）。学会这套东西，读任何一个 MLIR 项目的源码都有了入口；不学，读 Triton 的 `lib/` 目录就像读没有类型定义的代码。

### 主线两篇留下的三个缺口

《GPU Kernel 工程》的《Triton——块级编程与编译器的边界》说清了六层 IR 各做什么，但有三处只能给出结论、给不出机制：

1. **layout 是什么**。那篇教读者读 `sizePerThread` / `threadsPerWarp` / `warpsPerCTA`，但没有说 `#blocked`、`#mma`、`#dot_op`、`#slice` 之间怎样转换、转换的代价怎么算、编译器怎么判断两个 layout 是否等价。答案是 Triton 3.x 引入的 **Linear Layout**：把每种 layout 统一表示为 GF(2) 上的线性映射，layout 之间的转换、组合、求逆都变成矩阵运算。它是理解 Triton 3.x 编译器的钥匙，主线里没有位置放它。
2. **pass 的算法**。那篇列了 Coalesce、Pipeline、RemoveLayoutConversions 的名字和效果，没有讲算法——`RemoveLayoutConversions` 的前向传播与后向重物化怎么决定把一个 `convert_layout` 往哪个方向推、什么时候接受重算换取消除转换。
3. **从 TTGIR 到 PTX 那一跳**。一个块级的 `tt.reduce` 怎么变成"线程内累加 → warp shuffle → shared memory 跨 warp"三级代码；一个 `convert_layout` 什么时候走 shuffle、什么时候走 shared memory；barrier 由谁插、shared memory 由谁分配。这一跳是 `TritonGPUToLLVM` 两个目录下近两万行 C++，也是 Triton PR 最密集的地方。

### 编译器知识对 Java 工程师是"已有一半"

后端工程师对编译器不陌生：`javac` 生成字节码，HotSpot 的 C1 / C2 做 JIT，Graal 用 Sea of Nodes IR，GraalVM 的 Truffle 做部分求值。SSA、逃逸分析、内联、循环不变量外提，都在 JVM 调优的日常词汇里。ML 编译器用的是同一套骨架，差别在 IR 的抽象层级（张量而不是标量）和优化目标（访存和 layout 而不是分支预测和逃逸）。本系列在每一个通用机制处给出 JVM 的对应物，让读者把已有的一半知识接上另一半。

### 现有材料的断层

现有的四类材料各缺一块：

- 编译器教材（龙书、Engineering a Compiler、SSA book）讲标量语言的编译，不涉及张量、layout、GPU 内存层次；
- MLIR 的官方文档是参考手册，Toy 教程止步于一个玩具语言；
- Triton 的文档只有用户手册，编译器部分的知识散落在 PR 描述、`docs/` 目录下几篇未完成的设计文档和社区会议的录像里；
- TVM 的文档偏 API。

没有一份材料把"通用编译器机制 → MLIR → 一个真实的生产级 GPU 编译器的每个 pass"连成一条线。这个系列补这条线。


## 适合哪些读者？

### 用 Triton 写 kernel、想知道编译器在看什么的工程师

读完《GPU Kernel 工程》的《Triton——块级编程与编译器的边界》、写过几个 Triton kernel，遇到过"为什么加了 `tl.multiple_of` 快了一倍"、"为什么这个 kernel 的 TTGIR 里有三个 `convert_layout`"这类问题的人。这个系列让他们能在 IR 上直接看到原因。

### 准备给 Triton / MLIR 项目提 PR 的开发者

Triton 的 issue 里大量是"某个形状下编译出的代码有 spill"、"某个 layout 组合不支持"、"Blackwell 上某个 pattern 没有走 `tcgen05`"。修这类问题需要知道 pass 流水线的顺序、每个 pass 的输入输出、怎么用 `triton-opt` 复现和用 lit 测试固定。《Triton 编译器》各篇和[《编译器开发者的工作台》](/ml-compiler-developer-workbench.html)就是为此准备的。

### 做硬件适配、需要给新后端接 Triton 或 MLIR 的工程师

Triton 的 `third_party/` 目录是它的后端插件机制：NVIDIA 和 AMD 各一套方言和 lowering。给一个新加速器接 Triton，要理解哪些 pass 是通用的（TTIR、TTGIR 的大部分）、哪些是后端的（`TritonGPUToLLVM` 里的 `TargetInfo`、矩阵乘指令的选择、异步拷贝）。[《AMD 后端》](/triton-compiler-amd-backend-one-matmul-on-gfx942.html)把同一个 matmul 编到另一家的硬件上，逐个 pass 看哪些照用、哪些重写。

### 想在 ML 编译器之间迁移知识的人

学过 TVM 想读 Triton，或者反过来；用过 XLA 想理解 Inductor。[《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html)的家谱和[《TVM》](/tvm-schedule-language-and-auto-tuning.html)的设计空间对照给出这些系统在同一张坐标上的位置。


## 系列的整体主线

组织轴是**一个编译器 = IR + pass + lowering**：先讲通用机制，再顺着 Triton 的编译流水线自上而下走，每到一站打开源码看它怎样实现；走完之后讲出错怎样查，最后对照 TVM 的另一种分工。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 620}}}%%
%% 图：系列主线：先讲通用机制，再跟着一个 matmul 逐层下降，然后讲出错怎样查，最后对照 TVM 的另一种分工
flowchart TB
  subgraph G1["通用机制：编译器怎样表示程序、怎样改写程序"]
    direction TB
    A1["<b>《编译器的骨架》</b><br/>• 前端、中端、后端；SSA 与数据流分析<br/>• 每次下降都丢信息，优化要做在信息还在的那一层"]
    A2["<b>《LLVM》</b><br/>• LLVM IR、NVPTX 后端，产出 PTX<br/>• 寄存器分配与 spill 在 ptxas 手里"]
    A3["<b>《MLIR（上）》《MLIR（下）》</b><br/>• 一份 IR 由什么组成：Operation、Region、Dialect<br/>• 怎样改它：手写遍历、Pattern Rewrite、Dialect Conversion"]
    A1 --> A2 --> A3
  end
  subgraph G2["Triton 编译器：同一个 matmul 从 Python 走到机器码"]
    direction TB
    B1["<b>TTIR：块级张量，还没有线程</b><br/>• 《从 Python AST 到 TTIR》：一行 Python 变成几个 op<br/>• 《AxisInfo》：证明地址连续、对齐，决定一次读多宽"]
    B2["<b>TTGIR：每个线程拿哪几个元素</b><br/>• 《layout 系统与 Linear Layout》：layout 写进类型，转换的代价可以算<br/>• 《layout 优化与 Tensor Core 路径》：23 个转换收到 1 个，换上 Tensor Core"]
    B3["<b>TTGIR：什么时候搬数据</b><br/>• 《软件流水》：提前发下一块的 load，和这一块的计算重叠<br/>• 《异步硬件路径》：TMA、wgmma、tcgen05，各 warp 分工"]
    B4["<b>LLVM IR → 机器码：换成每个线程的指令</b><br/>• 《从 TritonGPU 到 LLVM》：地址算术、分 shared memory、插 barrier<br/>• 《编译流程、缓存与运行时》：cubin 存在哪、怎样启动<br/>• 《AMD 后端》：换一家硬件，哪些照用、哪些重写"]
    B1 -->|"能连续拿几个知道了，谁来拿"| B2
    B2 -->|"谁拿什么定了，什么时候拿"| B3
    B3 -->|"决定都做完了，写成指令"| B4
  end
  subgraph G3["跳出流水线：怎样查错，还能怎样分工"]
    direction TB
    C1["<b>《编译器开发者的工作台》</b><br/>• 结果错了：二分到出错的 pass，固定成 lit 测试<br/>• 变慢了：把「慢」换成 IR 里数得出的差异"]
    C2["<b>《TVM》</b><br/>• tile、循环次序、缓冲位置全由调度的作者决定<br/>• 调度可以手写、查规则，也可以交给机器搜索"]
    C1 -->|"编译器替你决定，会定错；换一种分工呢"| C2
  end
  G1 -->|"用这套词汇读一个真实的编译器"| G2
  G2 -->|"70 个 pass，改错一个怎么找"| G3
  classDef a fill:#e3f2fd,stroke:#1565c0,color:#222;
  classDef b fill:#e8f5e9,stroke:#2e7d32,color:#222;
  classDef c fill:#fff3e0,stroke:#ef6c00,color:#222;
  class A1,A2,A3 a;
  class B1,B2,B3,B4 b;
  class C1,C2 c;
```

| 篇目 | 这一篇讲什么 |
|---|---|
| [《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html) | IR、SSA、数据流分析、pass、渐进式下降；ML 为什么要自己的编译器 |
| [《LLVM》](/llvm-the-shared-backend-and-nvptx.html) | LLVM IR、NVPTX 后端与 PTX；`ptxas` 是第二个编译器 |
| [《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html) | 一份 IR 由什么组成：Operation、Region、Dialect、ODS、接口 |
| [《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html) | 怎样改一份 IR：手写遍历、Pattern Rewrite、Dialect Conversion |
| [《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html) | 前端：特化、AST 遍历、`make_ttir` 的整理 |
| [《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html) | 一条 load 凭什么可以取 128 bit |
| [《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html) | 四种 layout、初始 layout 与 Coalesce；用 GF(2) 上的线性映射算转换的代价 |
| [《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html) | 多余的 `convert_layout` 怎样消掉，`tl.dot` 怎样换到 `mma.sync` |
| [《软件流水》](/triton-compiler-software-pipelining.html) | 循环怎样排成 stage，load 怎样提前，要几个缓冲 |
| [《异步硬件路径》](/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html) | TMA、mbarrier、`wgmma`、`tcgen05`、warp specialization 与 Gluon |
| [《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html) | 每类 op 变成什么指令；shared memory 怎样分配，barrier 由谁插 |
| [《编译流程、缓存与运行时》](/triton-compiler-compile-pipeline-cache-and-runtime.html) | 一次调用走过的路：缓存 key、元数据、加载与启动 |
| [《AMD 后端》](/triton-compiler-amd-backend-one-matmul-on-gfx942.html) | 同一个 matmul 编到 gfx942：哪些 pass 共用，哪些重写 |
| [《编译器开发者的工作台》](/ml-compiler-developer-workbench.html) | 看 IR、二分到出错的 pass、写 lit 测试、加一个 pass |
| [《TVM》](/tvm-schedule-language-and-auto-tuning.html) | 算法与调度分离；规则与搜索；各系统的设计空间对照 |

Table: 正文各篇讲什么

| 线索 | 怎样贯穿 |
|---|---|
| 机制线 | SSA 与数据流 → LLVM IR → MLIR 的 IR 结构 → 三种改写办法 → 每种机制在 Triton 里的实例 |
| Triton 线 | 一个 matmul kernel 从 Python 源码开始，逐篇多走一步，到《编译流程、缓存与运行时》变成 cubin 并启动。从《layout 系统与 Linear Layout》起还跟着其中一个元素 `A[11, 13]`：归哪个线程、在 shared memory 哪个字节、最后喂给谁 |
| 设计线 | 每个决定（分层、显式 layout、用户定 tile、编译器定线程映射）在《编译器的骨架》提出问题，在《Triton 编译器》各篇看到一种答案，在《TVM》与别的系统对照 |

Table: 贯穿系列的三条线索

文中的中间表示来自真实工具的输出，按源码推出的地方在表题或正文里注明。各段的工具不同：

- 通用机制那四篇的例子用 `clang`、`opt`、`llc`、`mlir-opt` 跑；
- 《Triton 编译器》各篇用 Triton v3.8.0 的 `triton.compile`、`triton-opt`、`triton-tensor-layout` 和仓库里的 lit 测试；
- 《TVM》的例子用 TVM v0.26.0。


## 一次编译会产出什么，各自活多久

除了「哪一层 IR」，这个系列还有一条轴：**每一样东西活多久**。编译器里的东西寿命差得极远——有的只在一个 pass 内部存在，有的写进 IR 跟着走到下降为止，有的按哈希落在磁盘上跨进程复用，有的只存在于仓库的测试文件里。诊断一个问题时能拿到什么证据，完全由这张表决定。

| 产物 | 谁产出它 | 存在哪里 | 活多久 | 哪一篇讲 |
|---|---|---|---|---|
| 特化 key（dtype、`constexpr` 实参、整数是否等于 1 / 是否 16 的倍数） | `JITFunction` 在每次调用时按实参算 | 进程内存（`JITFunction.device_caches`） | 进程退出即没；实参一变就是另一个 key、另一次编译 | 《从 Python AST 到 TTIR》 |
| Python AST | `ast` 模块解析 `@triton.jit` 存下的源码 | 进程内存 | 遍历一遍就丢，不进任何产物 | 《从 Python AST 到 TTIR》 |
| 各级 IR（TTIR、TTGIR、LLVM IR） | 每一级由上一级转换得到，再由本级的 pass 改写 | 进程内存；同时写进缓存组的 `.ttir` / `.ttgir` / `.llir` | 编译期在内存里被反复改写；落盘的那份跨进程可读、可手改后喂回 | 《从 Python AST 到 TTIR》《从 TritonGPU 到 LLVM》 |
| alignment 提示（`tt.divisibility` 一族） | 前端按实参标在函数参数上；`tl.multiple_of` 一族标在定义那个值的 op 上 | IR 里的可丢弃属性（discardable attribute） | 跟着 IR 走，但只黏在那一个 op 上——经过一次运算就是新 op，提示不跟着走 | 《AxisInfo》 |
| AxisInfo 分析结果（每个值每一维的三个属性） | `AxisInfoAnalysis`，建在 MLIR 数据流框架上 | 只在 analysis 的状态里，**不写进 IR** | IR 一改就失效；想看只能 `triton-opt --test-print-alignment` 打一遍 | 《AxisInfo》 |
| layout（张量类型上的 encoding） | `ConvertTritonToTritonGPU` 定初值，Coalesce / RemoveLayoutConversions / AccelerateMatmul 反复改写 | 写在张量类型里，是 IR 的一部分 | 一次编译内；下降到 LLVM 时被展开成索引算术，之后不再作为对象存在 | 《layout 系统与 Linear Layout》《layout 优化与 Tensor Core 路径》 |
| shared memory 偏移与 barrier 位置 | `AllocateSharedMemory` 与 `Membar` 两个分析 | 偏移写成属性，barrier 直接插成 op | 一次编译内；偏移变成地址里的常量，barrier 变成 PTX 里的一条 `bar.sync`，来历不再可见 | 《从 TritonGPU 到 LLVM》 |
| PTX | LLVM 的 NVPTX 后端 | 缓存组的 `.ptx` | 落盘；`TRITON_KERNEL_OVERRIDE` 可以用手改过的同名文件替换它 | 《编译流程、缓存与运行时》 |
| cubin 与 `.json` 元数据（34 个字段，含 shared 用量；寄存器数与溢出不在里面，加载后才问驱动） | `ptxas`；元数据由各级往一个字典里累积 | `~/.triton/cache/<base32>/`，组文件最后写，它在就说明整组完整 | key 不变就一直命中，跨进程复用 | 《编译流程、缓存与运行时》 |
| 每个 pass 做决定的依据（代价模型算出来的中间量） | 各 pass 内部 | 哪里都不存——IR 里只留结果，不留理由 | 当场作废 | 《编译器开发者的工作台》 |
| lit 测试（最小 `.mlir` 加几行 CHECK） | 开发者从一个失败用例缩出来 | 仓库的 `test/` 目录 | 永久，而且是这个决定唯一被写下来的地方 | 《编译器开发者的工作台》 |

Table: 一次编译的产物、存放位置与寿命

**说明**：

1. **只有三类东西跨得过进程边界**：落盘的各级 IR 与 cubin、`.json` 元数据、仓库里的测试。AST、分析结果、pass 的决策依据都在一次编译内作废——这决定了排障时手上能有什么。
2. **IR 只记结果，不记理由**。TTGIR 里能看到一个张量最终是什么 layout，看不到 pass 为什么选它；PTX 里能看到 `bar.sync`，看不到 `Membar` 看到的是哪一对读写。所以定位靠的是把每个 pass 前的 IR 都 dump 出来，再用一个好版本二分，而不是读编译器的日志。
3. **用户能往里注入的只有一处**：挂在 op 上的那几个提示属性（`tl.multiple_of` / `tl.max_contiguous` / `tl.max_constancy`）。它们不是断言也不是运行时检查，只是把分析结果替换成用户给的数。写错了编译器不会发现，错位的向量访存会在运行时发生。它们写在 kernel 的形参上无效，要写在算出来的值上。
4. **缓存的寿命长到会骗人**。缓存 key 的第一个成分包含 `libtriton.so` 整个二进制的哈希，所以正确重建之后所有 kernel 都会重编；而改了 `.cpp` 却没重建（或装进了另一个 venv），命中的是旧 cubin，改动根本没生效。排查顺序是先确认 Python 实际 import 的是哪一份 Triton。

> [!NOTE] Java 经验参照：CodeCache 与落盘的编译缓存
> HotSpot 的 JIT 产物放在进程内的 CodeCache：进程退出就没了，下一次启动从解释执行重新热起来——这就是 JVM 的「预热」。Triton 这边不存在预热，因为产物按 hash 落在磁盘上，第二次运行直接命中。两边的 key 也不是一回事：HotSpot 认的是方法加分层编译采到的 profile，profile 随进程重新采集；Triton 的 key 是源码、实参特化、架构、`ptxas` 版本和 `libtriton.so` 的字节，与「这个 kernel 跑过几次」无关。
> 不成立的地方有两处：新的 JDK 已经有把编译产物落盘的方向（AOT 缓存），这个差别在缩小；反过来，Triton 没有分层编译——没有「先解释执行、热了再编」这一档，第一次调用就必须编出完整的 cubin，所以首次调用的几百毫秒是躲不开的，只能靠缓存命中。

## 章节结构与分章导读

### 1. 编译器的骨架：IR、SSA 与 pass

[《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html)不涉及 GPU，也不涉及 MLIR。它用一个 6 行的 `sum` 函数建立后面各篇共用的词汇，并回答一个前置问题：**已经有 LLVM 和 nvcc 了，ML 为什么还要自己的编译器？**

这一篇会讲：

- 编译器的三段：前端（源码 → IR）、中端（IR → IR）、后端（IR → 机器码）；nvcc 与 Triton 都有两级后端；
- IR 的几种形态：AST、三地址码、控制流图与基本块；
- SSA：每个值只有一个定义、φ、支配边界；用 `clang -emit-llvm` 和 `opt -passes=mem2reg` 看 `s` 从一个写了 4 次的内存槽变成 φ 的 0、6、8、16；
- 数据流分析：格、传递函数、汇合、不动点迭代；结论一定安全，但可能偏保守；
- 经典优化：常量折叠、公共子表达式消除、死代码消除、循环不变量外提、内联，每个都在 LLVM 上跑一遍；
- pass 与 pass manager：分析与变换的区别、分析何时作废、为什么先内联再外提比反过来好；
- 渐进式下降：每一层丢掉什么信息，三个具体的决定各属于哪一层；
- ML 编译器为什么存在，以及图编译器、kernel 编译器、通用后端三类系统怎样叠着用（XLA、TVM / Halide、Inductor、Triton、MLIR）。

核心问题是：

> **`a * b + c` 这一行代码在 LLVM 里是两条标量指令；同样这一行在 Triton 里是两个块级 op，操作 `tensor<128x64xf32>`。两者的「优化」分别指什么？为什么后者的优化空间不能在前者上做出来？**

### 2. LLVM：多数 ML 编译器共同的后端

[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)讲 LLVM，因为 Triton 和 XLA:GPU 出 PTX 都经过它，TVM 与许多 CPU 路径也用它。不理解这一层，就分不清 Triton 的 LLVM IR dump 里哪些是 Triton 决定的、哪些是 LLVM 决定的。

这一篇会讲：

- LLVM IR 的结构：Module、Function、BasicBlock、Instruction；类型、`getelementptr`、attribute 与 metadata；
- `opt -passes=` 与 `-O2` 流水线：119 项 pass，在 `sum` 上真正改动 IR 的有哪些；
- 后端三件事：指令选择、指令调度、寄存器分配；8 个值装进 6 个寄存器会发生什么；
- **NVPTX 后端**：地址空间、`llvm.nvvm.*` intrinsic、`ptx_kernel` 调用约定与 `nvvm.reqntid` 属性、内联 PTX；普通 `load` 的宽度由 `align` 决定，Triton 的 `tt.load` 自己算好宽度写死在内联 PTX 里；
- PTX：虚拟 ISA，`.version` / `.target` / `--gpu-name` 各管什么，前向兼容；
- **`ptxas` 是第二个编译器**：寄存器分配与 spill，`n_regs` / `n_spills` 从哪来，寄存器数怎样决定一个 SM 能驻留几个 block；
- AMDGPU 对照：LLVM 自己做到机器码；
- Triton 的 `make_llir`、`make_ptx`、`make_cubin` 各用了 LLVM 的哪些部分。

核心问题是：

> **Triton 生成的 LLVM IR 里没有任何一处提到寄存器数量，最终 kernel 却可能因为寄存器不够而 spill 到 local memory。这个决定是谁做的、在哪一步、能不能从 Triton 侧影响它？**

### 3. MLIR（上）：一份 IR 由什么组成

[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)进入 MLIR。Triton 编译器的每一行 C++ 都在操作 MLIR 的数据结构，这一篇把它们讲清楚。

这一篇会讲：

- MLIR 解决的问题：把「IR 的基础设施」和「IR 的内容」分开；
- 核心数据结构：Operation 是唯一的单位；Value、Block、Region 之间的包含关系；用 `--mlir-print-op-generic` 把每个字段打印出来；
- Region 与控制流：循环携带的值怎样在操作数、Block 参数、`yield`、结果之间流转；
- Dialect：一个前缀加一组 op / type / attribute；Triton 借用哪些、自己定义哪些；
- ODS：一段声明生成 op 的访问器、builder、verifier、解析与打印；哪些要手写；
- Trait 与 Interface：LICM 靠三个接口回答四个问题，不需要认识具体的 op；Triton 为什么把 `scf` 保留到最后；
- Type 与 Attribute：layout 是张量类型的 encoding，类型不可变，所以换 layout 就要换一个新值；
- 对照读 Triton：`tt.load`、`tt.dot`、`tt.reduce` 的定义。

核心问题是：

> **`scf.for` 是一个 Op，它的循环体是一个 Region，循环携带的值（iter_args）是 Block 的参数。在这种表示下，「循环不变量外提」这个优化需要哪些信息、从哪些接口拿？为什么 MLIR 不像 LLVM 那样用 φ 函数？**

### 4. MLIR（下）：怎样改一份 IR

[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)讲怎样改 IR。pass 是容器，里面有三种写法：手写遍历、Pattern Rewrite、Dialect Conversion。Triton 的 pass 三种都有，`Coalesce` 和 `RemoveLayoutConversions` 就是手写遍历。

这一篇会讲：

- Pass 基础设施：按 op 嵌套的 PassManager、analysis 的缓存与失效、怎样看每个 pass 前后的 IR；
- 写一个最小的 MLIR pass，编译成 `mlir-opt` 的插件并运行；
- Pattern Rewrite：所有改动都经过 rewriter；greedy driver 对每个 op 先判死、再 `fold`、再试 pattern，反复扫到没有改动；
- Canonicalization：默认不做 CSE，所以有些化简要先跑 CSE；用 DRR 声明式地写 pattern，Triton 的 `Combine.td` 就是；
- **Dialect Conversion**：`ConversionTarget` 说哪些 op 要改，`TypeConverter` 说类型怎样变，pattern 说怎样重建；类型对不上时插什么、改动何时生效；
- 一条完整的下降：`linalg.matmul` → 循环 → `cf` → `llvm`，在笔记本上编译并运行；
- 数据流分析框架：`DataFlowSolver` 与 lattice，AxisInfo 怎样接进来；
- Triton 的一个 pass 从声明到 `compiler.py` 里的一行。

核心问题是：

> **`ConvertTritonToTritonGPU` 要把没有 layout 的 `tensor<128x32xbf16>` 全部变成带 layout 的 `tensor<128x32xbf16, #blocked1>`，过程中几乎每个 Op 的操作数和结果类型都要换。这为什么用 Dialect Conversion，而不用 greedy pattern rewrite？TypeConverter 在其中做什么？**

### 5. Triton 编译器（一）：从 Python AST 到 TTIR

[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)开始读 Triton 源码。前端是唯一用 Python 写的一段：它不执行 kernel 函数，而是把函数的语法树翻译成 MLIR。

这一篇会讲：

- 先看结果：matmul 里 `a_ptrs` 那一行 Python，变成了 9 个 op；
- 定义时：`@triton.jit` 保存源码而不是执行它；`tl.constexpr` 决定参数的身份；
- 调用时：从实参算出**特化**，包括 dtype、地址是否 16 字节对齐、整数是否是 16 的倍数、是否等于 1、`constexpr` 的值；为什么同一个函数会编译多次；
- 翻译：`CodeGenerator` 逐个访问 AST 节点；`tl.tensor` 是 IR 值的句柄，不是数据；`constexpr` 什么时候折叠、什么时候进 IR；
- 控制流：`for` 先空跑一遍找出循环携带的变量，再生成 `scf.for`；`if`、`while` 与函数调用；
- `tt` 方言的 op 一览；隐式广播的规则与 NumPy 相同，只有显式的 `broadcast_to` 要求秩相同；
- `make_ttir` 的八个 pass：怎样从 198 个 op 整理到 60 个；两个 `addptr` 什么时候能合并。

核心问题是：

> **Triton 的前端在编译期就知道每个 `constexpr` 的值和每个整数参数是否是 16 的倍数，这些信息是怎么从「调用时的实参」传到「编译出的 IR」里的？为什么 `x_ptr + offsets` 在 TTIR 里是 `tt.addptr` 而不是 `arith.addi`？**

### 6. Triton 编译器（二）：AxisInfo：一切向量化决定的地基

[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)专讲一个分析。它决定后面 Coalesce 选什么 layout、load / store 一次取多宽、一个谓词能管几个元素。

这一篇会讲：

- 一次读 128 bit 要满足的三个条件：地址连续、起点对齐、谓词相同；编译器看不到实际的值，只能证明；
- 三个属性：**contiguity**（连续几个）、**divisibility**（每段的开头对齐到多少）、**constancy**（连续几个相同）；
- 信息从哪来：常量与 `make_range`、形参上的 `tt.divisibility = 16`、`tl.multiple_of` 一族的提示；提示写在 kernel 形参上为什么无效；`tl.assume` 为什么不算；
- 每种 op 的传递规则，每条用一个小例子验证；
- 汇合与循环：两条来路取 gcd，循环迭代到不动点；
- 三个消费公式：每线程连续拿几个、一条访存多宽、一个谓词管几个；
- 信息怎么丢：没有标记的运行时值做乘数或模数、两个 `arange` 相加、循环增量不对齐；
- 用 `triton-opt -test-print-alignment` 把每个值的三个数打出来；与 LLVM 的 `KnownBits` / `ScalarEvolution` 对照。

核心问题是：

> **`offs = pid * BLOCK + tl.arange(0, BLOCK)`，`BLOCK = 1024`，`pid` 是 `tt.get_program_id`。编译器如何推出 `offs` 沿这一维 contiguity 为 1024、divisibility 为 1024？如果用户写的是 `offs = pid * n + tl.arange(0, BLOCK)`，`n` 是运行时整数，结论变成什么？多了一个 `tl.multiple_of(n, 16)` 又变成什么？**

### 7. Triton 编译器（三）：layout 系统与 Linear Layout

[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)是整个系列的核心。Triton 把「每个线程持有张量的哪些元素」写成类型的一部分，并在 IR 上对它做优化。

这一篇会讲：

- 为什么需要 layout：块级程序不指定线程映射，编译器必须补上；放在类型里，每个 pass 都能看到、改写它；
- 四种分布式 layout：`#blocked`、`#slice`、`#nvidia_mma`、`#dot_op`，每种都画出线程与元素的格子图；
- 回绕与复制：layout 盖住的元素数与张量元素数不相等时发生什么；
- 初始 layout：`ConvertTritonToTritonGPU` 怎样给每个张量一个默认的 `#blocked`，16 个转换各从哪来；
- **Coalesce**：按 AxisInfo 给 load / store 换一个访存友好的 layout，转换从 16 个变成 23 个；
- shared memory 的 layout：swizzle 的三个参数与 bank conflict；`memdesc`；
- **Linear Layout**：把 layout 看成二进制位上的线性映射，用一张基向量表写完；两个 layout 之间的转换要不要跨 warp，从表上就能算出来；用 `triton-tensor-layout` 核对。

核心问题是：

> **一个 `[64, 64]` 的 BF16 张量、`num_warps=4`，写出它默认 `#blocked` layout 的 Linear Layout 矩阵（哪些输入位映射到哪些输出位）。 它到 `#nvidia_mma` 累加器 layout 的转换，为什么不能只用 warp 内 shuffle 完成，而必须经过 shared memory？从矩阵的哪一部分能看出来？**

### 8. Triton 编译器（四）：layout 优化与 Tensor Core 路径

[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)讲怎样把这 23 个 `convert_layout` 收拾干净，并把 `tt.dot` 换到硬件矩阵指令上。每一个跨 warp 的转换都是一次 shared memory 往返。

这一篇会讲：

- 先数一遍：同一段循环体在五个时刻各剩几个转换，23、3、7、3、1 各由哪几个组成；
- **RemoveLayoutConversions** 的两个阶段：从锚点出发的前向传播；后向重物化，比较「搬一次」与「重算一遍」；冲突怎样消解；三种 hoist；
- **AccelerateMatmul**：每代硬件选哪个 MMA 版本；`warpsPerCTA` 怎样分 M 和 N；`kWidth`；Ampere 的操作数进寄存器，Hopper 的进 shared memory；
- 两个专项 pass：规约先在线程内做完，转置并进 shared memory 的读写；
- epilogue 那一个为什么消不掉：三种办法各卡在哪一步，搬了多少，占多大比例；
- attention 的 P·V 为什么不用搬：两张基向量表相同；
- 用 `FileCheck` 把「某个转换应该消掉」固定成测试；f32 输入的 `tf32x3` 等模拟精度。

核心问题是：

> **Coalesce 之后，一个 matmul kernel 的 TTGIR 里有二十多个 `convert_layout`；`RemoveLayoutConversions` 跑完还剩几个，最终只有一个在 epilogue。为什么那一个消不掉——它的两端各被什么"锚"住了？如果 kernel 的输出也是 `tl.dot` 的输入（例如 attention 的 P·V），它就能消掉，为什么？**

### 9. Triton 编译器（五）：软件流水

[《软件流水》](/triton-compiler-software-pipelining.html)讲循环变换。GEMM 的 K 循环要让下一块的 load 与这一块的 `dot` 重叠。这在 CUDA 里是手写的 `cp.async` 环形缓冲，在 Triton 里是几个 pass 的合作。

这一篇会讲：

- 不流水时时间花在哪；提前发 load 的条件与代价；`cp.async` 按组等待的语义；
- 排调度表：**AssignLatencies** 定提前几个迭代，**ScheduleLoops** 给每个 op 分 stage、排同一轮里的先后；
- 按表改写：**LowerLoops** 把一条 load 拆成拷贝、提交、等待、读回四个 op，缓冲数等于 stage 差（`num_stages = 3` 时是 2 个）；**PipelineExpander** 展开成 prologue 加循环体，默认没有单独的 epilogue，越界的拷贝用 mask 关掉；
- **Prefetch**：把 shared memory 到寄存器的读取也提前半块；
- 对着 IR 读一遍：prologue、循环体、收尾各做什么，15 个 iter_args 各是什么，用 Python 核对；
- 哪些循环流水不了；间接寻址时两层 load 怎样平分提前量。

核心问题是：

> **`num_stages=3` 的 matmul 循环流水化之后，循环开始前先发几次 load？循环体里的 `async_wait` 等的是哪一批？shared memory 里有几个缓冲，为什么不是 3 个？**

### 10. Triton 编译器（六）：异步硬件路径

[《异步硬件路径》](/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html)接着上一篇的循环，把目标换成 Hopper 和 Blackwell。搬数据、做矩阵乘、放累加器这几件事逐件交给硬件，线程只剩发指令和等待。

这一篇会讲：

- `wgmma`：直接读 shared memory、发出就返回的 MMA；`#nvmma_shared` 是硬件规定的摆法；为什么多一个缓冲；
- TMA 与 mbarrier：一条指令搬一整块；一个 mbarrier 的两轮；phase 怎样区分轮次；iter_args 从 15 个降到 4 个；
- `tcgen05` 与 Tensor Memory：一个线程发起 MMA，累加器不占寄存器；
- **Warp specialization**：2 个 warp 只发 load，1 个 warp 只发 MMA，原来的 4 个 warp 收尾；它们怎样用「满」「空」两个 mbarrier 握手；
- **Gluon**：layout、缓冲数、同步都由人写，跳过全部 layout 优化和流水 pass。

核心问题是：

> **Hopper 上换成 TMA + `wgmma` 之后，缓冲为什么从 2 个变成 3 个？多出来的 mbarrier 是谁在等谁？Blackwell 上打开 warp specialization，哪些 op 分给了哪些 warp，它们怎样握手？**

### 11. Triton 编译器（七）：从 TritonGPU 到 LLVM

[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)讲块级的 op 怎样变成每个线程的指令。这是 Triton 编译器里代码最多的一步。

这一篇会讲：

- 跟着 `A[11, 13]` 走四站：global memory、T45、shared memory 第 714 字节、T14 与 T46 的寄存器；
- 类型转换：张量变成每线程持有的那几个数的 struct，`memdesc` 变成基址加偏移；
- 公共机制：下标 = 值为 1 的各位的基向量异或；内联 PTX 怎样拼出来；NVIDIA 与 AMD 怎样通过 `TargetInfo` 共用 pattern；
- 每类 op：`load` / `store` 的宽度、谓词与 `other`；`cp.async`；`ldmatrix` 与 `mma.sync`；`wgmma` 与 `tcgen05` 的描述符；
- `convert_layout` 的三条路：只动寄存器、只跨 lane、跨 warp；
- `reduce` 的三级：线程内相加、warp 内 `shfl`、跨 warp 借 shared memory 换位；
- **AllocateSharedMemory**：不同时活跃的缓冲共用地址，48 KB 只占 32 KB；
- **Membar**：在读写相交处插 barrier，matmul 的 9 个逐个对上来源。

核心问题是：

> **TTGIR 里没有一处写 `bar.sync`，生成的 PTX 里却有将近十个。每一个是哪个分析、根据什么信息插进去的？一个 `tt.reduce` 沿 axis=1 规约 `[128, 64]` 的张量，下降后哪一部分是寄存器内加法、哪一部分是 `shfl.sync`、哪一部分要经过 shared memory——这由什么决定？**

### 12. Triton 编译器（八）：编译流程、缓存与运行时

[《编译流程、缓存与运行时》](/triton-compiler-compile-pipeline-cache-and-runtime.html)走完最后一段：LLVM IR 变成可以启动的 cubin，以及 Python 侧怎样把它跑起来。

这一篇会讲：

- 连续调用四次、每次只改一样，看哪次编译、哪次命中内存、哪次命中磁盘；
- `compile()` 的循环：阶段表由后端给，`metadata` 一路累积，组文件最后写；
- 缓存 key 的五个成分；目录名怎样算出来；
- 元数据的 34 个字段，启动时用哪些、加载时用哪些；
- 加载与启动：第一次启动才加载；所有 kernel 共用一个 C launcher；
- dump 与 override：换掉某一级产物再接着编，为什么要强制重编。

`ptxas` 的参数在[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)里讲，解释器模式和怎样测准耗时在[《编译器开发者的工作台》](/ml-compiler-developer-workbench.html)里讲。

核心问题是：

> **同一个 `@triton.jit` 函数，用不同的 `BLOCK_SIZE` 调、用 stride 为 1 与不为 1 的张量调、在 A100 与 H100 上调，各产生几个 cache 目录？改了 Triton 的一个 pass 之后，旧的 cache 为什么仍然会被命中，怎样让它失效？**

### 13. Triton 编译器（九）：AMD 后端

[《AMD 后端》](/triton-compiler-amd-backend-one-matmul-on-gfx942.html)把同一个 matmul 编到 gfx942，与 `sm_80` 并排看。这是「给新硬件接 Triton」的地图。

这一篇会讲：

- 先认几个名词：wave、LDS、MFMA；一条 `32x32x8` 的 MFMA 怎样由 64 个 lane 合作算一块；
- `make_ttgir` 里哪些 pass 共用、哪些重写：只向 layout 提问的共用；选矩阵乘指令、流水、访存改写各写一套；
- B 操作数的路：线程内转置、`#amd_rotating_shared`；
- AMD 的流水器：`schedule_loops` 加 `pipeline`，两级流水只要一个缓冲；`block_pingpong` 让两个 wave 错开；
- 从 LLVM IR 到 `hsaco`：没有 `ptxas`，寄存器数、溢出、驻留的 wave 数编译完就能看到。

其他厂商基于 Triton 的后端遵循同一套插件机制，不单独展开。

核心问题是：

> **B 读进寄存器之后，为什么要先转置一次再写进片上内存，而 A 不用？循环一边算这一轮、一边取下一轮，为什么只要一份缓冲就不会写坏正在用的数据？**

### 14. 编译器开发者的工作台

[《编译器开发者的工作台》](/ml-compiler-developer-workbench.html)讲编译器开发者的日常方法。全篇跟着一个真实的 bug（Triton 的 PR #10646）：kernel 编译通过、运行不报错，某个地址却算错了。

这一篇会讲：

- 改一行、重建、测试：只重建 `triton-opt`；三层测试各查什么；
- 看 IR：`MLIR_ENABLE_DUMP` 在每个 pass **之前**打一份，matmul 一共 70 个 pass；用 `triton-opt` 从中间接着跑；LLVM、PTX、SASS 层怎样看、怎样关；
- 锁定出错的 pass：先用解释器分清是 kernel 错还是编译器错，再用**好版本**接着编来二分；时对时错的 bug 怎样处理；
- 写成 lit 测试：`CHECK` 写什么，怎样把 IR 缩到最小，确认它在坏版本上先失败；
- 定位性能回归：固定 config、比分位数，把「慢」换成 IR 里数得出的差异，再 `git bisect run`；
- 改编译器：加一个 pass、加一条 pattern、改 layout 代码、改前端各动哪些文件；
- 读别人的改动：先读测试，再读 `.td`、C++、`compiler.py`。

> [!NOTE] Java 经验参照：看编译器做了什么的那套工具
> Java 侧看 JIT 有一套固定动作：`-XX:+PrintCompilation` 看哪个方法在哪一层被编译、`-XX:+PrintInlining` 看内联决定、`-XX:+PrintAssembly`（配 hsdis）看最终汇编，JITWatch 把它们串成一个界面。Triton 侧也有一套：`MLIR_ENABLE_DUMP=1` 打出每个 pass 之前的 IR，`TRITON_KERNEL_DUMP` 把各级产物落盘，`.ptx` 与 SASS 对应 PrintAssembly。
> 差的那一件事是：**JVM 的 dump 只能看，Triton 的产物可以手改再喂回去**（`TRITON_KERNEL_OVERRIDE`、`triton.compile("x.ttgir")`）。于是「把这个张量换成另一个 layout 会怎样」在 Triton 里是一个当场能做的实验，不必先改编译器再重建；这也是这一篇二分定位法的基础。

核心问题是：

> **一个用户报告「某个形状的 kernel 结果错误」。从这个 Python 复现脚本出发，怎样定位到是哪个 pass 引入的错误，并把它固定成一个几十行的 lit 测试？**

### 15. TVM：调度语言与自动调优，另一条路

[《TVM》](/tvm-schedule-language-and-auto-tuning.html)换一个系统。TVM 代表另一条路线：程序员（或搜索算法）显式地写调度，编译器负责照着实现。对照它，Triton 的设计取舍才看得清。

这一篇会讲：

- **算法与调度分离**：算什么写一份，怎么算另写一份；TVM 与 MLIR 的关系；
- **TensorIR**：block 里是算法，block 外的循环是调度；S 轴与 R 轴；编出来的函数怎样被调用；
- 调度原语：一个 CPU matmul 五步从 1089 μs 到 52 μs；一次被编译器拒绝的变换；
- GPU 调度：手写一份，同一份调度出 Metal 和 CUDA C；
- `tensorize` 与下降：按描述匹配，换成硬件指令；
- DLight 用规则写调度，MetaSchedule 在带决策点的 trace 上搜索；
- Relax 怎样把模型拆成融合后的函数；MLC-LLM 靠它跨多个后端；
- **设计空间对照表**：谁定 tile、谁定线程映射、搜索空间多大、做错的风险在哪；Triton、Gluon、TVM、Halide、XLA、IREE、Inductor、CUTLASS 放在同一张表里。

核心问题是：

> **同一个 `[M, N, K]` 的矩阵乘，Triton 用户决定 `BLOCK_M / BLOCK_N / BLOCK_K` 和 `num_warps`，其余交给编译器；TVM 用户（或 MetaSchedule）决定完整的循环嵌套、每一层的存储位置和线程绑定。两者的搜索空间分别有多大？各自把「可能做错」的风险放在了哪里？**

### 16. 系列总结与通关自测

[《系列总结与通关自测》](/ml-compilers-series-recap-and-self-test.html)不讲新内容：把正文压成一张「问题 → 结论 → 必记」的表并逐篇回顾，拎出贯穿全系列的几条线与常见误区，然后给一套三段式通关自测：判断与计算、跨篇综合、面试题，答案各自折叠，附「读过 / 掌握 / 能教人」的判据。各篇末尾的自测检验一篇读懂了没有，这一篇检验各篇能不能连起来用；读完正文再做。


## 贯穿全系列的源码阅读线

系列没有练手项目：编译器不是靠写一个玩具编译器学会的，而是靠读懂一个真实编译器的每个 pass、能在它的 IR 上动手。贯穿全系列的对象是**同一个 Triton matmul kernel**（bf16、`BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 32`、`num_warps = 4`、`num_stages = 3`）。《Triton 编译器》各篇依次拿到它的 TTIR、每个值的 AxisInfo、默认 layout 与 Coalesce 之后的 layout、换上 `#mma` 的循环、流水化之后的循环、LLVM IR 与 PTX、缓存目录，每一篇的 IR 都是上一篇的输出；最后把目标换成 gfx942 再编一遍。

| 篇 | 项目 | 目录 / 文件 |
|---|---|---|
| [《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html) | LLVM | `clang -emit-llvm`、`opt -passes=` 的输出 |
| [《LLVM》](/llvm-the-shared-backend-and-nvptx.html) | LLVM | `llvm/lib/Target/NVPTX/`、`llc -march=nvptx64` |
| [《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html) | MLIR<br/>Triton | `mlir/include/mlir/IR/{Operation,Region,Block}.h`、`mlir/include/mlir/Dialect/SCF/IR/SCFOps.td`<br/>`include/triton/Dialect/Triton/IR/TritonOps.td`、`TritonGPU/IR/TritonGPUAttrDefs.td` |
| [《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html) | MLIR<br/>Triton | `mlir/include/mlir/IR/PatternMatch.h`、`Transforms/DialectConversion.h`、`Analysis/DataFlowFramework.h`<br/>`lib/Dialect/Triton/Transforms/Combine.td` |
| 《从 Python AST 到 TTIR》 | Triton | `python/triton/runtime/jit.py`、`compiler/code_generator.py`、`compiler/compiler.py`、`language/semantic.py`、`third_party/nvidia/backend/compiler.py` 的 `make_ttir` |
| 《AxisInfo》 | Triton | `include/triton/Analysis/AxisInfo.h`、`lib/Analysis/AxisInfo.cpp`、`test/Analysis/test-alignment.mlir` |
| 《layout 系统与 Linear Layout》 | Triton | `lib/Tools/LinearLayout.cpp`、`lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp`、`lib/Conversion/TritonToTritonGPU/`、`lib/Dialect/TritonGPU/Transforms/Coalesce.cpp`、`bin/triton-tensor-layout.cpp` |
| 《layout 优化与 Tensor Core 路径》 | Triton | `Transforms/RemoveLayoutConversions.cpp`、`AccelerateMatmul.cpp`、`OptimizeDotOperands.cpp`、`OptimizeThreadLocality.cpp`；`test/TritonGPU/{combine,accelerate-matmul,dot-operands}.mlir` |
| 《软件流水》 | Triton | `lib/Dialect/TritonGPU/Transforms/Pipeliner/`、`Prefetch.cpp`；`test/TritonGPU/loop-pipeline*.mlir` |
| 《异步硬件路径》 | Triton | `lib/Dialect/TritonGPU/Transforms/WarpSpecialization/`、`lib/Dialect/TritonNvidiaGPU/Transforms/`、`python/triton/experimental/gluon/` |
| 《从 TritonGPU 到 LLVM》 | Triton | `lib/Conversion/TritonGPUToLLVM/`、`third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/`、`lib/Analysis/{Allocation,Membar}.cpp`；`test/Conversion/` |
| 《编译流程、缓存与运行时》 | Triton | `python/triton/compiler/compiler.py`、`runtime/{cache,jit,driver}.py`、`knobs.py`、`third_party/nvidia/backend/{compiler.py,driver.py,driver.c}` |
| 《AMD 后端》 | Triton | `third_party/amd/backend/compiler.py`、`third_party/amd/lib/` |
| [《编译器开发者的工作台》](/ml-compiler-developer-workbench.html) | Triton | `bin/`、`test/lit.cfg.py`、`unittest/`、`Makefile`、`python/test/unit/test_filecheck.py`、`CONTRIBUTING.md`、`.github/PULL_REQUEST_TEMPLATE.md`、`AGENTS.md` |
| [《TVM》](/tvm-schedule-language-and-auto-tuning.html) | TVM | `python/tvm/tirx/`、`python/tvm/s_tir/schedule/`、`src/s_tir/schedule/primitive/`、`src/tirx/transform/`、`python/tvm/s_tir/meta_schedule/`、`python/tvm/relax/`、`docs/deep_dive/tensor_ir/` |

Table: 各篇的源码阅读对象

MLIR 的源码用 LLVM 23.1.1；Homebrew 的 `llvm` 包同时装好了 `mlir-opt`、`opt`、`llc` 和全部 `.td` 文件，前四篇的所有例子在一台没有 GPU 的笔记本上就能跑。Triton 的编译器部分在 macOS 上可以从源码构建（只是不能 launch kernel）：`triton-opt` 与 `triton.compile` 产出的各层 IR、直到 PTX，都可以在本地生成；只有 cubin 与 launch 需要一块 NVIDIA 卡。


## 前置要求与说明

### 前置要求

- 读过《GPU Kernel 工程》系列，至少是《GPU 为什么这样设计》《CUDA 编程模型与第一个 kernel》《GEMM——从 naive 到分块》《Tensor Core、CUTLASS 与 CuTe》《Triton——块级编程与编译器的边界》这五篇：知道 warp、shared memory、bank conflict、`mma.sync`、`cp.async` 是什么，用 Triton 写过 kernel，读过 TTGIR 与 PTX 的 dump；
- 读过《PyTorch 深度实践》的《编译执行与图优化》：知道 `torch.compile` 的三段与 Inductor 生成 Triton 的位置；
- 能读 C++：模板、继承与虚函数、RAII、lambda；MLIR 与 Triton 的 C++ 大量使用 CRTP 与 TableGen 生成的类，[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)会解释这些生成代码的形状；
- 能读 Python：`ast` 模块、装饰器、类型注解；
- 线性代数：矩阵乘法、GF(2) 上的矩阵（[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)会从定义讲起，不要求预先知道）。

不要求：

- 学过编译原理课程或读过龙书；
- 用过 LLVM、MLIR 或 TVM；
- 有 NVIDIA GPU：文中的 IR 都能在没有 GPU 的机器上生成。

### 版本基线

- **Triton v3.8.0**（2026-08-28），源码阅读与所有 `triton-opt` / `triton.compile` 的输出以它为准；Gluon 与 Blackwell 相关内容标注它们在 3.4 → 3.8 之间的演进；
- **LLVM / MLIR 23.1.1**（Homebrew `llvm`）用于前四篇的独立例子。Triton 自己 pin 的是 `triton-lang/llvm-project` 上的一个特定 commit（`cmake/llvm-info.json`），比 23.1.1 旧；有差别处随文标注；
- **TVM v0.26.0**（2026-08-05）用于[《TVM》](/tvm-schedule-language-and-auto-tuning.html)；
- **PyTorch 2.14.0** 用于 `torch.compile` 生成的 Triton kernel 作对照；
- **CUDA / PTX**：Triton v3.8.0 自带 ptxas 12.9（Blackwell 用 13.3）；架构讨论以 A100（sm_80）为基线，Hopper（sm_90）与 Blackwell（sm_100）随文标注。


## 章节目录

1. [编译器的骨架——IR、SSA 与 pass](/compiler-skeleton-ir-ssa-and-passes.html)
2. [LLVM——多数 ML 编译器共同的后端](/llvm-the-shared-backend-and-nvptx.html)
3. [MLIR（上）——一份 IR 由什么组成](/mlir-ir-structure-dialects-and-ods.html)
4. [MLIR（下）——怎样改一份 IR](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)
5. [Triton 编译器（一）——从 Python AST 到 TTIR](/triton-compiler-frontend-python-ast-to-ttir.html)
6. [Triton 编译器（二）——AxisInfo：一切向量化决定的地基](/triton-compiler-ttir-analysis-axisinfo.html)
7. [Triton 编译器（三）——layout 系统与 Linear Layout](/triton-compiler-layouts-and-linear-layout.html)
8. [Triton 编译器（四）——layout 优化与 Tensor Core 路径](/triton-compiler-layout-optimization-and-tensor-cores.html)
9. [Triton 编译器（五）——软件流水：让下一块的 load 和这一块的 dot 重叠](/triton-compiler-software-pipelining.html)
10. [Triton 编译器（六）——异步硬件路径：TMA、mbarrier 与 warp specialization](/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html)
11. [Triton 编译器（七）——从 TritonGPU 到 LLVM：块级 op 怎样变成每线程指令](/triton-compiler-lowering-tritongpu-to-llvm.html)
12. [Triton 编译器（八）——编译流程、缓存与运行时：一次 kernel 调用走过的路](/triton-compiler-compile-pipeline-cache-and-runtime.html)
13. [Triton 编译器（九）——AMD 后端：同一个 matmul 怎样编到 gfx942](/triton-compiler-amd-backend-one-matmul-on-gfx942.html)
14. [编译器开发者的工作台](/ml-compiler-developer-workbench.html)
15. [TVM——调度语言与自动调优，另一条路](/tvm-schedule-language-and-auto-tuning.html)
16. [系列总结与通关自测](/ml-compilers-series-recap-and-self-test.html)


## 最终目标

读完这套系列之后，面对一个 Triton kernel 的任何一层 dump，读者应该能够回答：

| 问题 | 看什么 |
|---|---|
| 这个张量为什么是这个 layout？| Coalesce 的 AxisInfo 输入、RemoveLayoutConversions 的传播方向 |
| 这个 `convert_layout` 为什么没被消掉？| 两端的锚点、重物化的代价模型 |
| 这条 load 为什么不是 128 bit？| AxisInfo 的 contiguity / divisibility 在哪一步丢了 |
| 这个循环为什么没被流水化？| AssignLatencies 的条件、依赖距离 |
| 这个 `bar.sync` 是谁插的？| Membar 分析看到的 shared memory 依赖，或 `convert_layout` / `reduce` 的 lowering 自己发的 |
| 这个 kernel 为什么 spill？| ptxas 的寄存器分配、Triton 侧能影响的 layout 与 `num_warps` |
| `tl.dot` 为什么没走 `wgmma`？| AccelerateMatmul 的版本选择条件，编译器发的 remark |
| 换一个后端要改哪些文件？| 哪些 pass 只问 layout、`third_party/` 的插件边界、`TargetInfo` |
| 结果错了，是哪个 pass 改错的？| 每个 pass 前的 IR，用好版本二分 |
| 这个优化在 TVM / XLA 里是怎么做的？| 设计空间表上的位置 |

Table: 读完系列后应能回答的问题

最终目标是三种能力：

1. **阅读能力**：读懂 Triton、MLIR 与 TVM 的编译器源码，知道每个 pass 在流水线里的位置、输入输出和它依赖的分析；
2. **诊断能力**：从一个性能或正确性问题出发，在 IR 上定位到具体的 pass 和 pattern，而不是靠调参数试；
3. **改动能力**：给一个 pass 加一条 pattern、修一个 layout 组合的 lowering、为一个新硬件特性接入一条路径，并用 lit 测试固定它。

这是 AI-Infra 执行平面里最"编译器"的一层。它是选修，因为大多数 Infra 工作用不到；但一旦用到——kernel 性能到了编译器决定的那 10%、新硬件要接 Triton、`torch.compile` 生成的代码不对——它就是唯一的路。

[^q0]: 沿 Triton 的六层流水线：Python AST → **TTIR**（块级张量语义，还没有线程）→ **TTGIR**（加上 layout：`#blocked` / `#mma` / `#shared` 等属性决定每个张量「每个线程持有哪几个元素」，先由 `ConvertTritonToTritonGPU` 给默认值，再由后面的 pass 改写）→ 一系列 TTGIR 优化 pass：**Coalesce** 按访存连续性重排 layout 使每线程的连续元素能合并成一条 128-bit load（向量宽度来自对齐与连续性分析，`tl.multiple_of` / `max_contiguous` 的 hint 就是喂给它的）、**RemoveLayoutConversions** 消除多余的 shared memory 往返、**流水化** 把循环拆成 prologue、循环体和收尾，让下一块的 load 提前发出（依据是 `num_stages` 与每个 op 分到的 stage）→ **LLVM IR**（每线程视角的标量 / 向量代码，layout 被展开成索引算术；下降之前 **Membar** 按 shared memory 的读写区间插 `barrier`）→ **PTX**（`mma.sync` / `ldmatrix` / `cp.async`）→ cubin。系列每篇打开一层：IR 数据结构、layout 系统、各 pass 的分析与决策、以及如何读 dump 对照验证。
