---
layout: post
series: ml-compilers
title: "ML 编译器内部（14）：编译器开发者的工作台"
subtitle: "The ML Compiler Developer's Workbench"
tags: [Compiler, MLIR, Triton, LLVM, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-30
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 Triton v3.8.0（2026-08-28）发布于本文日期之后。

PyTorch 的 Inductor 用 Triton 编译图像模型。kernel 编译通过，运行也不报错，训练精度测试里却出现了 NaN。没有崩溃，IR 也合法，只是某个地址算错了。70 个 pass 里，哪一个改错了它？

这是一件真事：Triton 的 PR [#10646](https://github.com/triton-lang/triton/pull/10646)（2026-06-24 合入）修的就是它，修复只改了 C++ 里的 6 行，附一个 33 行的测试。[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)已经讲过出错的那个 pass。本文用这个案子把编译器开发者每天做的事走一遍：看 IR、锁定 pass、写测试、查变慢、改代码、读别人的 PR。除了最后在卡上复核，这些步骤都可以在没有 GPU 的机器上做。

贯穿本文的核心问题是：

> **一个用户报告「某个形状的 kernel 结果错误」。从这个 Python 复现脚本出发，怎样定位到是哪个 pass 引入的错误，并把它固定成一个几十行的 lit 测试？[^q0]**

## 一、总览

本文按**修一个编译器问题的先后**组织：先会改一行、重建、测试；再沿着一个算错的地址，从看 IR、锁定 pass 走到写成测试；然后把同一套步骤用在「变慢」上；最后自己改编译器，读别人的改动。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：跟着一个真实的错误，从看 IR、锁定 pass 到写成 lit 测试，再用同样的方法查变慢，最后自己改编译器、读别人的改动
flowchart TB
    C2["<b>改一行，重建，测试（第二章）</b><br/>• 只重建 triton-opt，不用全量编译<br/>• 三层测试各查什么，查不出什么<br/>• 前两层不需要 GPU"]
    subgraph GB["结果错了：从 NaN 到一个 33 行的测试（第三至五章）"]
        direction TB
        C3["<b>看 IR（第三章）</b><br/>• 每个 pass 之前都能打出一份 IR<br/>• 中间的 IR 可以单独接着跑<br/>• 怀疑哪一层，就关掉哪一层"]
        C4["<b>锁定出错的 pass（第四章）</b><br/>• 解释器分清：kernel 错，还是编译器错<br/>• 用好版本接着编，才分得出错在前还是在后<br/>• 70 个 pass，最多 7 轮锁定一个<br/>• 这个错 12 次才出现 1 次，跑一次通过不算数"]
        C5["<b>写成 lit 测试（第五章）</b><br/>• triton-reduce 先缩，再手工收尾<br/>• CHECK 只写这个 pass 该保证的事<br/>• 坏版本上要能失败，修好后每次都通过"]
        C3 -->|"拿到每一步的 IR"| C4
        C4 -->|"知道是哪个 pass，把它钉住"| C5
    end
    C6["<b>变慢了：先找结构差异，再找 commit（第六章）</b><br/>• 固定 config，确认真的变慢<br/>• 把变慢换成 IR 里数得出的差异<br/>• 判据不计时，git bisect 才可靠"]
    subgraph GC["改编译器：自己加一段，再读懂别人的一段（第七、八章）"]
        direction TB
        C7["<b>自己改（第七章）</b><br/>• 一个最小的 pass，走完七步<br/>• 小改动多数只要加一条 pattern<br/>• layout 的对错要靠单元测试查"]
        C8["<b>读别人的 PR（第八章）</b><br/>• 先读测试，再读实现<br/>• 用 #10646 倒着读一遍<br/>• 升级 LLVM 的 PR 多是接口适配"]
        C7 -->|"知道每个文件管什么，就能读 diff"| C8
    end
    C2 -->|"工具就位，先学会看"| C3
    C5 -->|"换一种判据：没有对错，只有快慢"| C6
    C6 -->|"问题找到了，动手改"| C7
    classDef gb fill:#e3f2fd,stroke:#1565c0,color:#222;
    classDef gp fill:#f3e5f5,stroke:#7b1fa2,color:#222;
    classDef gc fill:#e8f5e9,stroke:#2e7d32,color:#222;
    classDef other fill:#fff3e0,stroke:#ef6c00,color:#222;
    class C3,C4,C5 gb;
    class C6 gp;
    class C7,C8 gc;
    class C2 other;
```

**说明**：

- **改一行，重建，测试**：改完一个 pass 之后怎样最快看到效果，三层测试各能查出什么（[第二章](#二改一行重建测试)）。
- **看 IR**：怎样拿到每个 pass 前后的 IR，怎样从中间接着跑，怎样关掉某一层（[第三章](#三看-ir)）。
- **锁定出错的 pass**：核心问题的前一半，用 #10646 从复现走到出错的那几行 C++（[第四章](#四锁定出错的-pass)）。
- **写成 lit 测试**：核心问题的后一半，把几百行 IR 缩成一个能长期守住的测试（[第五章](#五写成-lit-测试)）。
- **定位一个性能回归**：没有「对错」可判时，用 IR 里的结构差异当判据（[第六章](#六定位一个性能回归)）。
- **改编译器、读别人的改动**：加一个 pass、加一条 pattern、改 layout 代码各要做什么；一个 PR 从哪里读起（[第七章](#七改编译器)、[第八章](#八读别人的改动)）。

第三到五章和第八章都跟着 #10646 里的同一个数走。出错的 kernel 按行号算读取位置，算式是 `(row / 192) * 128 + row % 192`。取第 200 行：

| 量 | 算式 | 正确的值 | 坏版本算出的值 |
|---|---|---:|---:|
| 第一项 | `(200 / 192) * 128` | 128 | 128 |
| 第二项 | `200 % 192` | 8 | 128（又加了一次第一项） |
| 偏移 | 两项相加 | 136 | 256 |

Table: 第 200 行该读哪里，坏版本读了哪里（单位：元素）

第六章换成本系列一直在用的 matmul：把 `stride_ak` 从编译期常量改成运行时参数，造出一个看得见的结构差异。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 改一行，重建，测试 | 只重建 `triton-opt`<br/>三层测试<br/>`lit` 怎样执行一个文件 |
| 三 | 看 IR | `MLIR_ENABLE_DUMP` 与 70 个 pass 的总表<br/>`triton-opt` 接着跑<br/>看一个 pass 内部<br/>LLVM、PTX、SASS 层：怎样看、怎样关 |
| 四 | 锁定出错的 pass | 解释器与逐层排除<br/>为什么要用好版本接着编<br/>时对时错的 bug 怎样二分<br/>`rematMapping` 里过期的一行<br/>崩溃与 verifier 报错 |
| 五 | 写成 lit 测试 | `CHECK` 钉什么<br/>`triton-reduce`<br/>手工最小化<br/>确认它先失败 |
| 六 | 定位一个性能回归 | 确认变慢<br/>找结构差异<br/>归因到 TTGIR 行<br/>`git bisect`<br/>固定成测试 |
| 七 | 改编译器 | 最小的 pass 与七步清单<br/>加一条 pattern<br/>改 layout 代码<br/>改前端 |
| 八 | 读别人的改动 | 倒着读 #10646<br/>四类文件<br/>谁来审<br/>跟上游 LLVM |
| 九 | 本文小结 |  |
| 十 | 自测 | 6 道题 |

Table: 本文的章节安排

源码：`bin/`（`triton-opt`、`triton-reduce`、`triton-tensor-layout`）、`test/`、`unittest/`、`lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp`、`python/src/passes.cc`、`python/src/ir.cc`、`python/triton/knobs.py`、`python/triton/runtime/interpreter.py`。文中的 IR、计数和构建时间，除另外注明的以外，来自一台 8 核、31 GB 内存、没有 GPU 的 Linux 机器，用的是 Triton v3.8.0。v3.8.0 已经包含 #10646 的修复，它就是「好版本」；「坏版本」是把修复的那几行 C++ 还原之后重建的 `triton-opt`，两者只差这几行。

## 二、改一行，重建，测试

### 1. 只重建 `triton-opt`

怎样第一次构建 Triton、没有 `ptxas` 时怎样让编译跑到 PTX，见[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)。构建完成之后有这些产物：

| 产物 | 用途 |
|---|---|
| `python/triton/_C/libtriton.so` | Python 绑定和全部 pass，`import triton` 用它 |
| `triton-opt` | 对一份 IR 跑任意几个 pass，本文用得最多 |
| `triton-reduce` | 自动把一份 IR 缩小，同时保证问题还在 |
| `triton-tensor-layout` | 打印一个 layout 的线程与元素对应表 |
| `triton-llvm-opt` | 对 LLVM IR 跑 Triton 自己的 LLVM pass |
| `triton-lsp` | 编辑器用的 MLIR 语言服务器 |
| `unittest/**` 下的可执行文件 | C++ 单元测试 |

Table: 构建 Triton 得到的产物（可执行文件在 `build/cmake.<platform>/bin/`）

改一个 pass 之后不用重建全部：

```bash title="改一个 pass 之后"
make triton-opt      # 即 ninja -C $(BUILD_DIR) triton-opt，只重建这一个工具
make all             # 重建 libtriton.so，要从 Python 里用时才需要
```

本文的「坏版本」就是这样得到的。改动、重建、看结果各一步：

1. **改**：在 `RemoveLayoutConversions.cpp` 里把 #10646 加的 4 行换回原来的 2 行；
2. **重建**：`make triton-opt`；
3. **看结果**：对同一份 IR 跑同一个 pass，`arith.remsi`（取余）在某几次输出里消失了。

重建的时间：

| 重建什么 | 时间 |
|---|---:|
| 全量构建 | 294 秒；另一次用 GCC 是 845 秒 |
| 只改这个 `.cpp`，重建 `triton-opt` | 两次分别是 8.5 秒和 54 秒 |

Table: 全量与增量构建的时间（8 核 Linux，构建目录 613 MiB）

### 2. 三层测试

#### 2.1 三层各查什么

| 层 | 位置 | 跑法 | 要 GPU | 查得出 | 查不出 |
|---|---|---|---|---|---|
| lit | `test/`，279 个文件 | `make test-lit`；单个文件 `lit -v build/cmake.*/test/TritonGPU/combine.mlir` | 否 | 一个 pass 输出的 IR 是不是期望的样子 | 生成的代码算得对不对 |
| C++ 单元测试 | `unittest/` | `make test-cpp`；单个直接跑 `build/cmake.*/unittest/Tools/LinearLayout`（72 个用例）、`unittest/Dialect/TritonGPU/LinearLayoutConversions`（112 个） | 否 | 一个 C++ 函数的返回值，主要是 layout 的映射 | pass 之间配合得对不对 |
| Python 端到端 | `python/test/unit/**` | `make test-unit`；单个 `pytest -s --tb=short python/test/unit/language/test_core.py::test_dot` | **是**，设 `TRITON_INTERPRET=1` 时一部分不需要 | 最终算出来的数 | 错在哪个 pass |

Table: Triton 的三层测试

三层从上到下越来越慢：在一台没有 GPU 的 Apple 芯片 Mac 上，全部 lit 用 9.5 秒，单元测试是毫秒级，Python 端到端是几分钟到几小时。`make test-nogpu` 跑前两层，外加两个不需要 GPU 的前端测试文件：`python/test/gluon/test_frontend.py` 和 `python/test/unit/language/test_frontend.py`。

#### 2.2 `lit` 怎样执行一个文件

`lit` 是 LLVM 的测试驱动程序。它对每个 `.mlir` 文件做三件事：

1. 读文件里的 `// RUN:` 行；
2. 把 `%s` 换成这个文件的路径，把 `triton-opt` 换成构建目录里的那一个；
3. 当作 shell 命令执行，退出码不是 0 就算失败。

比如 `// RUN: triton-opt %s -tritongpu-remove-layout-conversions | FileCheck %s`：`triton-opt` 跑这个 pass，`FileCheck` 拿输出和同一个文件里的 `// CHECK` 行比对，对不上就返回 1。`CHECK` 怎样写，[第五章](#五写成-lit-测试)讲。

> [!NOTE] lit 的版本要和 LLVM 的版本配套
> Triton 的 `python/requirements.txt` 没有限定 lit 的版本。用 Homebrew 装的 lit 23 跑 v3.8.0 的测试会在读 `lit.cfg.py` 时报错，`pip install 'lit<20'` 之后正常。

## 三、看 IR

### 1. 从 Python 里拿：`MLIR_ENABLE_DUMP`

#### 1.1 打出来的是每个 pass 之前的 IR

```bash title="MLIR_ENABLE_DUMP 抓 IR"
MLIR_ENABLE_DUMP=1 TRITON_ALWAYS_COMPILE=1 python my_kernel.py 2> dump.log
```

`TRITON_ALWAYS_COMPILE=1` 让它跳过缓存，否则命中缓存时一个 pass 也不跑。`dump.log` 里每一段以 `IR Dump Before <pass 名>` 开头，后面是整个模块。**Before** 很要紧：一段 IR 是这个 pass 的输入。要看它的输出，读下一段：

![第 16 份 dump 在第 14 个 pass 之前，第 17 份在它之后](/img/in-post/ml-compiler-developer-workbench-dump-positions.svg)

只有 pass 失败时才会另外打一段 `After`。每个阶段最后一个 pass 的输出，就是这一级的产物 `k.asm["ttir"]`、`k.asm["ttgir"]`、`k.asm["llir"]`。

#### 1.2 matmul 的 70 个 pass

下面是 `make_ttir`、`make_ttgir`、`make_llir` 三个阶段的完整 pass 表，kernel 是本系列的 BF16 matmul（`BLOCK_M = BLOCK_N = 128`、`BLOCK_K = 32`、`num_warps = 4`、`num_stages = 3`，目标 `sm_80`）。后面说「第几个 pass」，都按这张表：

| 阶段 | 讲解 | 序号 | pass（按执行顺序） |
|---|---|---|---|
| `make_ttir` | <span style="white-space:nowrap">[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)</span> | <span style="white-space:nowrap">1–9</span> | `InlinerPass` → `CanonicalizerPass` → `TritonRewriteTensorDescriptorToPointer` → `CanonicalizerPass` → `TritonCombineOps` → `TritonReorderBroadcast` → `CSEPass` → `SymbolDCEPass` → `TritonLoopUnroll` |
| `make_ttgir` | [《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)<br/>[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html) | <span style="white-space:nowrap">10–19</span> | `ConvertTritonToTritonGPU` → `TritonGPUCoalesce` → `TritonGPUF32DotTC` → `TritonGPUPlanCTAPass` → `TritonGPURemoveLayoutConversions` → `TritonGPUOptimizeThreadLocality` → `TritonGPUAccelerateMatmul` → `TritonGPURemoveLayoutConversions` → `TritonGPUOptimizeDotOperands` → `CanonicalizerPass` |
| ^^ | <span style="white-space:nowrap">[《软件流水》](/triton-compiler-software-pipelining.html)</span><br/>[《异步硬件路径》](/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html) | <span style="white-space:nowrap">20–49</span> | `TritonNvidiaGPUOptimizeDescriptorEncodingPass` → `TritonLoopAwareCSE` → `TritonGPUFuseNestedLoops` → `CanonicalizerPass` → `TritonLoopInvariantCodeMotion` → `CanonicalizerPass` → `TritonGPUCombineTensorSelectAndIf` → `NVGPUWarpSpecialization` → `TritonGPUAssignLatencies` → `TritonGPUScheduleLoops` → `TritonGPUPipeline` → `CanonicalizerPass` → `TritonLoopAwareCSE` → `TritonGPUPrefetch` → `TritonGPUOptimizeDotOperands` → `CanonicalizerPass` → `TritonGPUCoalesceAsyncCopy` → `TritonNvidiaGPUOptimizeTMemLayoutsPass` → `TritonNvidiaGPUFuseTMEMLoadReducePass` → `TritonGPURemoveLayoutConversions` → `TritonNvidiaGPUInterleaveTMemPass` → `TritonGPUReduceDataDuplication` → `TritonGPUReorderInstructions` → `TritonLoopAwareCSE` → `SymbolDCEPass` → `TritonGPUFenceInsertion` → `TritonNvidiaGPUMMALoweringPass` → `SCCPPass` → `CSEPass` → `CanonicalizerPass` |
| `make_llir` | <span style="white-space:nowrap">[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)</span> | <span style="white-space:nowrap">50–70</span> | `TritonGPUCombineTensorSelectAndIf` → `TritonGPUAllocateWarpGroups` → `SCFToControlFlowPass` → `GluonInline` → `AllocateSharedMemoryNv` → `TritonTensorMemoryAllocationPass` → `TritonNvidiaGPUCheckMatmulTwoCTAPass` → `TritonGPUProxyFenceInsertion` → `TritonNvidiaGPUTMemBarrierInsertionPass` → `ConvertTritonGPUToLLVM` → `InitializeWSClusterBarriers` → `CanonicalizeLLVMIR` → `CSEPass` → `ConvertWarpSpecializeToLLVM` → `ReconcileUnrealizedCastsPass` → `ConvertNVGPUToLLVM` → `CanonicalizerPass` → `CSEPass` → `SymbolDCEPass` → `ConvertNVVMToLLVMPass` → `LLVMDIScope` |

Table: matmul_kernel 的 70 个 pass（sm_80，Triton v3.8.0，由 72 份 dump 按顺序去重得到）

> [!NOTE] 70、72、74 三个数的来历
> - **72**：`dump.log` 里 `IR Dump Before` 的次数。Inliner 内嵌一个 canonicalize，按函数逐个 dump，比 pass 表多出 2 份，所以从第 4 个 pass 起，第 k 个 pass 的输入是第 k + 2 份 dump。这个差随 kernel 里的函数个数变。
> - **74**：`grep -c "IR Dump"` 的结果。多出的 2 行是 `SoftwarePipeliner internal IR Dump After: LowerLoops / ExpandLoops`，由 Pipeline pass 自己打印。
> - **70**：按顺序去掉重复之后的 pass 个数。`MLIR_ENABLE_DUMP=matmul_kernel` 只 dump 这一个 kernel，恰好也是 70 份，但成分不同：内联的 `tl.zeros` 那一份和 `CanonicalizeLLVMIR` 不在里面。

#### 1.3 三个常一起用的开关

| 开关 | 作用 |
|---|---|
| `MLIR_DUMP_PATH=<file>` | dump 写进一个文件，不和 stderr 混在一起；所有 pass 都写这一个文件 |
| `MLIR_ENABLE_TIMING=1` | 打印每个 pass 的耗时 |
| `MLIR_ENABLE_DIAGNOSTICS=warnings,remarks` | 显示警告和 remark；另外还可以加 `stacktraces`、`operations` |

Table: 和 MLIR_ENABLE_DUMP 配合的开关

第三个最值得记住：从 Python 编译时**默认只显示错误，remark 不显示**。pass 放弃某个优化时常用 remark 说明原因，例如 "MMA version 3 acceleration not applied…"。「编译器为什么没做 X」，先打开它看一遍。

### 2. 用 `triton-opt` 从中间接着跑

#### 2.1 对一份 IR 跑几个 pass

一份 IR 可以从 `dump.log` 里剪出来，也可以用 `TRITON_KERNEL_DUMP=1` 拿到 `~/.triton/dump/<hash>/` 下每个阶段的产物（同样要配 `TRITON_ALWAYS_COMPILE=1`，命中缓存时什么也不存）。`triton-opt` 能对它跑任意几个 pass：

```bash title="用 triton-opt 跑 pass 子集"
# 只跑一个 pass
triton-opt kernel.ttir --convert-triton-to-tritongpu="target=cuda:80 num-warps=4 threads-per-warp=32 num-ctas=1" -o a.ttgir
# 连跑两个，每个之后都打印
triton-opt a.ttgir --tritongpu-coalesce --tritongpu-remove-layout-conversions --mlir-print-ir-after-all 2> steps.log
# 只在失败时打印
triton-opt a.ttgir --tritongpu-accelerate-matmul --mlir-print-ir-after-failure
# 从 TTGIR 下降到 LLVM 方言
triton-opt x.ttgir --allocate-shared-memory --convert-triton-gpu-to-llvm=compute-capability=80
```

- 命令行名和 `compiler.py` 里的 `passes.ttgpuir.add_xxx` 一一对应，`triton-opt --help | rg tritongpu` 列出全部。对应关系怎样建立，见[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)。
- `--mlir-print-ir-after-change` 只打印改动了 IR 的 pass，能去掉很多噪音。它要和 `--mlir-print-ir-after-all` 一起写，单独写什么也不打印。
- `--mlir-print-op-generic` 看 op 的通用形式，`--mlir-print-debuginfo` 看 `loc`，`--mlir-disable-threading` 让崩溃时的调用栈可读。

最简单的用法是**数一种关键 op**。[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)里 `convert_layout` 的个数怎样随 pass 变化，就是逐个 pass 跑 `triton-opt`、每一步 `rg -c convert_layout` 数出来的。

#### 2.2 看一个 pass 内部做了什么决定

IR 只有结果，没有过程。过程在 pass 的调试日志里，C++ 源码里写作 `LDBG(...)`：

```bash title="打开一个 pass 的调试日志"
triton-opt a.ttgir --tritongpu-coalesce -debug-only=tritongpu-coalesce
TRITON_LLVM_DEBUG_ONLY=tritongpu-coalesce python my_kernel.py     # 从 Python 里跑
triton-opt a.ttgir --canonicalize -debug-only=greedy-rewriter      # 每条 pattern 命中没有、为什么
```

`Coalesce.cpp` 会打印它算出的 `order` 和每线程元素数，`RemoveLayoutConversions.cpp` 会打印代价模型比较的两个数。这些日志要求构建时保留断言（assertion）。Triton 默认的构建类型 `TritonRelBuildWithAsserts` 就保留，所以不用另做调试构建；`DEBUG=1 pip install -e .` 只在要用 lldb 单步时才需要。

### 3. 更低的层：怎样看，怎样关

出了问题先问：是 Triton 的 pass 错，还是它下面的 LLVM 或 `ptxas` 错？办法是关掉怀疑的那一层再跑一次：

| 层 | 怎样看 | 怎样关掉它 | 能看出什么 |
|---|---|---|---|
| 软件流水 | TTGIR 里的 `async_copy_global_to_local` | `num_stages=1` | 错误是否和提前发出的 load 有关 |
| LLVM 优化 | `LLVM_IR_ENABLE_DUMP=1`，每个 LLVM pass 之后一份 | `DISABLE_LLVM_OPT=1` 全关；`DISABLE_LLVM_OPT="disable-lsr"` 只关一项 | `-O3` 改了什么 |
| PTX | `NVPTX_ENABLE_DUMP=1`；`k.asm["ptx"]` | — | `.reg`、`ld.global`、`mma.sync`、`bar.sync` 各有多少 |
| `ptxas` | `TRITON_DUMP_PTXAS_LOG=1` | `DISABLE_PTXAS_OPT=1` | 寄存器数、spill、`ptxas` 的警告 |
| SASS | `TRITON_KERNEL_DUMP=1` 会生成 `.sass`；`nvdisasm` | — | 最终指令；`STL` / `LDL` 是 spill 的痕迹 |
| AMD | `AMDGCN_ENABLE_DUMP=1`；`k.asm["amdgcn"]` 末尾的 `; NumVgprs / ScratchSize / Occupancy` | — | 不用上卡就知道寄存器数和 spill |
| layout | `triton-tensor-layout -l "<attr>" -t "tensor<…>"`，可加 `--use-hw-view` | — | 任意 layout 的线程与元素对应表 |
| 性能 | Proton（构建时 `TRITON_BUILD_PROTON`）；Nsight Compute（`-lineinfo` 默认开），配 `USE_IR_LOC=ttgir` | — | 停顿落在哪一行 Python 或 TTGIR |

Table: 更低层的开关与工具

各层的产物怎样读，分别见[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)、[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html#三四种分布式-layout)、[《编译流程、缓存与运行时》](/triton-compiler-compile-pipeline-cache-and-runtime.html)和[《AMD 后端》](/triton-compiler-amd-backend-one-matmul-on-gfx942.html)。

## 四、锁定出错的 pass

从用户的报告到一个测试，一共八步。本章走到第 ⑥ 步，下一章走完后两步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 640}}}%%
%% 图：结果不符时的八步：固定复现 → 用解释器验证 kernel → 排除 LLVM / ptxas → 拿到一份出错的全程 dump → 二分 pass → 读 diff → 最小化 → 写成 lit 测试
flowchart TB
    s0["<b>① 固定复现</b><br/>• TRITON_ALWAYS_COMPILE=1、固定输入（seed）、缩到最小形状与 num_warps<br/>• 同一条命令跑多次，记下错几次<br/>• 判断是否与 num_stages / 架构 / dtype 相关（各改一个）"]
    s1["<b>② 用解释器验证 kernel 本身</b><br/>• TRITON_INTERPRET=1 python repro.py<br/>• 它也错 → 是 kernel 写错了<br/>• 它对，编译的结果错 → 错在前端或后面的 pass"]
    s2["<b>③ 排除后端</b><br/>• DISABLE_LLVM_OPT=1 结果对了？→ 查 LLVM 优化（罕见）<br/>◦ 用 LLVM_IR_ENABLE_DUMP 二分 LLVM 的 pass<br/>• DISABLE_PTXAS_OPT=1 结果对了？→ 查 ptxas（报给 NVIDIA）"]
    s3["<b>④ 拿到一份出错的全程 dump</b><br/>• MLIR_ENABLE_DUMP=1，每个 pass 之前一份 IR<br/>• 确认这一次的最终结果是错的，再保存"]
    s4a["<b>⑤ 有好版本：二分</b><br/>• 从 dump 里取中间一份 X，用好版本跑完剩下的 pass<br/>• 对 → 错误在 X 之后<br/>• 错 → 错误在 X 之前<br/>• 70 个 pass，最多 7 轮"]
    s4b["<b>⑤ 没有好版本：逐个关掉可选的 pass</b><br/>• 必需的 pass 留着（转换、分配 shared memory、下降）<br/>• 关掉某个之后变对了，它就是嫌疑<br/>• 剩几个时，读每个 pass 前后的 diff"]
    s5["<b>⑥ 锁定 pass P</b><br/>• P 之前的 IR 对、之后的错<br/>• 读两份 IR 的 diff，找出改错的那个 op"]
    s6["<b>⑦ 最小化</b><br/>• 删掉和这个 op 无关的一切，verifier 仍要通过<br/>• 直到 triton-opt --P 仍能复现，又删不动为止"]
    s7["<b>⑧ 固定成 lit 测试</b><br/>• RUN 行 + CHECK，写正确的期望<br/>• 先确认它在坏版本上会失败"]
    s0 --> s1 --> s2 --> s3
    s3 -->|"能找到一个没有这个错的版本"| s4a
    s3 -->|"每个版本都错"| s4b
    s4a --> s5
    s4b --> s5
    s5 --> s6 --> s7
```

**说明**：#10646 的 PR 没有写作者当时是怎样一步步找到的。下面是拿这个错误当例子，按上面的步骤重走一遍，不是当时的经过。

### 1. 先排除：是 kernel 错，还是编译器错

#### 1.1 解释器

`TRITON_INTERPRET=1` 时，Triton 不编译 kernel，由 `python/triton/runtime/interpreter.py` 用 numpy 直接执行这段 Python，不经过 `code_generator.py`，也不经过任何 pass。因此：

- 解释器也错 → kernel 自己写错了（少数情况是解释器或它与前端共用的 `semantic.py` 有错）；
- 解释器对、编译的结果错 → 错在前端或后面的 pass。

拿出错的那个算式写一个小 kernel，把 `src[i]` 设成 `i`，读回来的值就是偏移：

```python title="gather_row：读回来的值就是偏移"
import torch, triton, triton.language as tl

@triton.jit
def gather_row(src_ptr, dst_ptr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offset = (row // 192) * 128 + row % 192
    tl.store(dst_ptr + row, tl.load(src_ptr + offset))

src = torch.arange(512, dtype=torch.float32)      # src[i] = i，读回来的值就是偏移
dst = torch.zeros(384, dtype=torch.float32)
gather_row[(6,)](src, dst, BLOCK=64)
print([int(dst[r]) for r in (0, 8, 191, 192, 200, 320)])
```

`TRITON_INTERPRET=1` 在 CPU 上跑，输出 `[0, 8, 191, 128, 136, 256]`。第 200 行得 136，和手算一致：kernel 的写法没有错，要查编译器。

解释器还有一个好处：在 kernel 里可以直接 `print`、用 `pdb` 停下来看张量的值。

#### 1.2 LLVM 与 `ptxas`

再用[第三章的表](#3-更低的层怎样看怎样关)里「怎样关掉它」那一列。`DISABLE_LLVM_OPT=1` 或 `DISABLE_PTXAS_OPT=1` 之后结果变对了，嫌疑就在 LLVM 或 `ptxas`；仍然错，嫌疑留在 Triton 自己的 pass。

#10646 不用走到这里就能判断：TTGIR 里的地址已经少了一项，后面的层拿到的就是错的 IR。

### 2. 二分到一个 pass

#### 2.1 用坏版本接着编，分不出方向

`dump.log` 里有每个 pass 之前的 IR。取中间一份 X，让编译器从 X 接着编到底，看结果对不对，这样能把范围缩小一半吗？要看**接着编的是谁**。假设出错的是第 14 个 pass：

![用坏版本接着编，两种切法都是错；用好版本接着编，结果跟着切口变](/img/in-post/ml-compiler-developer-workbench-who-finishes.svg)

- **坏版本接着编**：切在第 8 个之后，剩下的里面有第 14 个，结果错；切在第 35 个之后，X 本身已经错了，结果还是错。两边都是「错」，什么也没学到。
- **好版本接着编**：切在第 8 个之后，第 14 个由好版本跑，结果对；切在第 35 个之后，X 已经错了，结果错。这时才能说：**对 → 错误在 X 之后；错 → 错误在 X 之前。**

好版本可以是上一个正式版，也可以是改动之前的 commit。它要能读懂坏版本打印的 IR，所以两个版本离得越近越好。本文的两个版本只差几行 C++，一定能互相读。

#### 2.2 七轮锁定一个 pass

每一轮取剩余范围的中点 k：坏版本跑完前 k 个 pass，IR 交给好版本跑完剩下的。仍假设出错的是表里的第 14 个 pass，也就是第一次 `RemoveLayoutConversions`：

| 轮 | 取 k | 好版本接着编 | 说明错在 | 剩下的范围 |
|---:|---:|---|---|---|
| 1 | 35 | 错 | 前 35 个里 | 1–35 |
| 2 | 17 | 错 | 前 17 个里 | 1–17 |
| 3 | 8 | 对 | 第 8 个之后 | 9–17 |
| 4 | 12 | 对 | 第 12 个之后 | 13–17 |
| 5 | 14 | 错 | 前 14 个里 | 13–14 |
| 6 | 13 | 对 | 第 13 个之后 | 14 |

Table: 用好版本接着编，6 轮锁定第 14 个 pass（示意，按 70 个 pass 的表推演）

70 个 pass 最多 $$\lceil \log_2 70 \rceil = 7$$ 轮。

「跑完剩下的 pass」分两段：

1. **补完这个阶段**。`TRITON_REPRODUCER_PATH=<p>` 会在每个阶段开始前写一份 `<p>.make_ttgir.repro.mlir`，里面有这个阶段完整的 pipeline 字符串，带着每个 pass 的选项。删掉前面已经跑过的，剩下的交给好版本的 `triton-opt`。
2. **编后面的阶段**。补完之后是一份完整的 TTGIR，好版本的 `triton.compile("X.ttgir")` 从这里往下编。它只接受阶段边界上的 IR，所以前一段不能省。

没有 GPU 时没法「跑出来看结果」，就在 IR 里找判据。这个案子的判据是：load 的地址里还有没有 `row % 192`，也就是输出里还有没有 `arith.remsi`。二分要的是一个可靠的判据，不一定要把 kernel 跑起来。

> [!NOTE] 手改一处 IR 再跑
> `TRITON_KERNEL_OVERRIDE=1` 时，`compile()` 会用 override 目录里的 `<kernel>.ttgir` 替换这个阶段的产物，launcher 和调用代码都不变，适合「手改一处看看会怎样」。改了文件要加 `TRITON_ALWAYS_COMPILE=1`，因为缓存的 key 不包含 override 文件的内容。

#### 2.3 时对时错的 bug：先抓住一份出错的 dump

上面的表假设同一份输入每次结果相同。#10646 不是这样。用坏版本反复跑同一条命令：

| 输入 | 默认 | `--mlir-disable-threading` | `--mlir-print-ir-before-all` | 合计 |
|---|---:|---:|---:|---:|
| 带 `row % 192` 的 IR，坏版本 | 1 / 20 | 3 / 20 | 1 / 20 | 5 / 60 |
| 仓库里的 lit 测试，坏版本 | 2 / 20 | 0 / 20 | 5 / 20 | 7 / 60 |
| 两份输入，好版本 | 0 / 40 | 0 / 40 | 0 / 40 | 0 / 120 |

Table: 同一条命令跑多次，出错的次数（分母是运行次数）

坏版本 12 次里大约错 1 次，关掉多线程也不会让它稳定。次数太少，三种设置之间的差别说明不了什么。为什么时对时错，没有查明；[第 3 节](#3-10646表里过期的一行)有一个可能的解释。

它带来两个后果：

- **跑一次通过，不能算「对」**。按 5 / 60 估算，跑 1 次没看到错的可能是 92%，跑 20 次还有 18%，跑 60 次才降到 0.5%（假设每次互相独立）。第 ① 步要记下的是「跑了几次、错了几次」。
- **二分时每一轮都重编，会被带偏**。坏版本这次碰巧没错，就会得出「错误在 X 之后」，方向反了。

办法是**先抓住一份出错的全程 dump，再在这一份里二分**。开着 `--mlir-print-ir-before-all` 也能抓到出错的那次（上表的 1 / 20 和 5 / 20）。反复跑，直到最终结果是错的，把那次的 dump 存下来。里面的每一份 X 都已经是定下来的文本，后面只有好版本在跑，而好版本 120 次都稳定，每一轮的结论就可靠了。

抓不到这样的 dump，就只能每一轮重复跑：看到一次错就可以判「错」；要判「对」，按上面的比例得跑五六十次。

#### 2.4 没有好版本怎么办

错误可能从第一天就在，每个版本都错。这时换一种切法：不换编译器，换 **pass 列表**。

1. **关掉可选的 pass**。`Coalesce`、`Prefetch`、`ReorderInstructions` 这类优化，去掉之后代码仍然应该算得对。逐个去掉再编到底：去掉谁之后结果变对，谁就是嫌疑。最省事的一个是 `num_stages=1`，它等于关掉软件流水。
2. **留住必需的 pass**。转换到 TritonGPU、分配 shared memory、`make_llir` 里的下降，去掉就编不下去。
3. **剩几个时读 diff**。候选缩到几个之后，逐个看它前后的 IR，人工判断意思变没变。

「去掉之后变对」只说明这个 pass 参与了出错，也可能是它的输出触发了后面的错误，所以最后一步读 diff 省不掉。

#### 2.5 读 P 前后的 diff

锁定 `RemoveLayoutConversions` 之后，拿它的输入分别用两个版本跑，比较输出。下面只留和 load 地址有关的 op，`%8`、`%9` 都是行号 `row`：

```mlir title="好版本：地址由两项相加（节选）"
%10 = arith.divsi %9, %cst_1 : tensor<64x1xi32, #blocked>          // row / 192
%11 = arith.remsi %8, %cst_1 : tensor<64x1xi32, #blocked>          // row % 192
%15 = arith.muli %10, %cst_4 : tensor<64x1xi32, #blocked>          // (row / 192) * 128
%16 = tt.broadcast %15 : tensor<64x1xi32, #blocked> -> tensor<64x8xi32, #blocked>
%18 = tt.broadcast %11 : tensor<64x1xi32, #blocked> -> tensor<64x8xi32, #blocked>
%19 = arith.addi %18, %16 : tensor<64x8xi32, #blocked>
```

```mlir title="坏版本：同一项加了两次（节选）"
%10 = arith.divsi %8, %cst_2 : tensor<64x1xi32, #blocked>          // row / 192
%11 = arith.divsi %9, %cst_2 : tensor<64x1xi32, #blocked>          // row / 192，本该是 row % 192
%15 = arith.muli %10, %cst_1 : tensor<64x1xi32, #blocked>          // (row / 192) * 128
%16 = arith.muli %11, %cst_1 : tensor<64x1xi32, #blocked>          // (row / 192) * 128
%17 = tt.broadcast %15 : tensor<64x1xi32, #blocked> -> tensor<64x8xi32, #blocked>
%18 = tt.broadcast %16 : tensor<64x1xi32, #blocked> -> tensor<64x8xi32, #blocked>
%20 = arith.addi %18, %17 : tensor<64x8xi32, #blocked>
```

`arith.remsi` 没了，`(row / 192) * 128` 被加了两次。类型全都对得上，verifier 看不出问题，pass 的退出码是 0。代入第 200 行：

![第 200 行：好版本 128 + 8 = 136，坏版本 128 + 128 = 256](/img/in-post/ml-compiler-developer-workbench-row-200-offset.svg)

再多代几行：

| 行号 | 好版本的偏移 | 坏版本的偏移 |
|---:|---:|---:|
| 0 | 0 | 0 |
| 8 | 8 | 0 |
| 191 | 191 | 0 |
| 192 | 128 | 256 |
| 200 | 136 | 256 |
| 320 | 256 | 256 |

Table: 几个行号的偏移，好版本与坏版本

0 到 383 行里只有第 0 行和第 320 行碰巧相同。所以第 ① 步的输入也有讲究：输入全是同一个数，或者只检查第 0 行，这个错就看不出来。

### 3. #10646：表里过期的一行

pass 找到了，还要找到是哪几行代码。出错的函数属于后向重物化：想消掉一个 `convert_layout`，就沿它的输入往回走，把沿途的 op 在目标 layout 上重算一遍（[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)）。同一个值可能被好几个 `convert_layout` 用到，不必重算好几遍，于是用两张表记住算过的：

```cpp title="lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp"
  DenseMap<Value, Attribute> mappedValues;
  // map of the values remat based on encoding.
  DenseMap<std::pair<Value, Attribute>, Value> rematMapping;
```

- `rematMapping`：键是（原来的值，目标 layout），值是重算好的那个值；
- `mappedValues`：原来的值算过哪个 layout，用来找到上一张表里的行。

`rewriteSlice` 处理完一个 `convert_layout` 就把它删掉。键里的 `Value` 只是一个指向 op 结果的指针，op 删了，表不会自己更新。如果这时表里有一行以它的结果为键，这一行就过期了：

![坏版本删掉 op 之后，表里还留着以它为键的一行；好版本先把键换成新值](/img/in-post/ml-compiler-developer-workbench-stale-remat-entry.svg)

（图按 PR 的说明和源码画出，不是运行时打印的表；C 是给被删的那个 `convert_layout` 起的代号。）

后面处理另一个 `convert_layout` 时来查 `row % 192` 的重算值，误中了这一行，拿回来的是 `(row / 192) * 128`。

修复是让这个 `convert_layout` 和其他要删的 op 走同一条路：先进 `replacements`，由 `updateRematMapping` 把表里的旧键换成新值，再替换使用者，最后删除。

```cpp title="lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp"
  // Add the rewritten convert to the replacements so it is removed from the
  // remat maps and has its uses replaced like the other ops we delete.
  replacements.emplace_back(convertOp.getResult(),
                            mapping.lookup(convertOp.getSrc()));

  updateRematMapping(replacements);
  for (auto &kv : replacements) {
    builder.replaceAllUsesWith(std::get<0>(kv), std::get<1>(kv));
  }

  convertOp->erase();
```

原来这里只有一句 `convertOp.replaceAllUsesWith(mapping.lookup(convertOp.getSrc()))`：使用者换了，表没有换。

> [!NOTE] 为什么时对时错：一个没有证实的解释
> 审这个 PR 的维护者在讨论里提醒：删掉的 op 还留在表里，之后新分配的东西可能正好落在同一个地址，查 `rematMapping` 就会误中。照这个说法，对错取决于内存分配器这次给了什么地址，和「12 次错 1 次」的现象吻合。但没有人专门验证过，本文也没有。

### 4. 不用二分的两种错误

编译器自己报错时，出错的 pass 是现成的，直接跳到第 ⑦ 步。

**崩溃**：设 `TRITON_REPRODUCER_PATH=<p>`，失败时留下一份 reproducer。它是一份普通的 `.mlir`，末尾带着要跑的 pipeline：

```bash title="用 reproducer 重放崩溃"
triton-opt crash.repro.mlir --run-reproducer --mlir-disable-threading
```

Triton 自己的 `AGENTS.md` 也把 `--run-reproducer` 写进了给编码代理的规则。

**verifier 报错**：形如 `error: 'tt.dot' op operand … layout mismatch`。verifier 在每个 pass 之后都检查一次（[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)），在哪个 pass 之后报错，就是哪个 pass 生成了非法的 IR。`--mlir-print-ir-after-failure` 打印当时的 IR。

最难的是本章这一种：结果错，但不崩，IR 也合法。

## 五、写成 lit 测试

### 1. `CHECK` 写什么

#### 1.1 #10646 的测试

修复附带的测试是 `test/TritonGPU/remove-layout-conversions-backward-remat-reuse.mlir`，一共 33 行。开头 6 行是全部断言：

```mlir title="test/TritonGPU/remove-layout-conversions-backward-remat-reuse.mlir"
// RUN: triton-opt %s -tritongpu-remove-layout-conversions | FileCheck %s

// CHECK-LABEL: @backward_remat_reuse
// CHECK-COUNT-2: tt.broadcast
// CHECK-COUNT-1: ttg.convert_layout
// CHECK-NOT: ttg.convert_layout
```

输入里有两个 `tt.broadcast`，各跟一个 `convert_layout`：一个用来算 mask，一个用来算地址。四行 `CHECK` 各钉一件事：

- `CHECK-LABEL`：从 `@backward_remat_reuse` 这个函数开始比；
- `CHECK-COUNT-2: tt.broadcast`：两个 broadcast 各重算一份，**都要在**。误中旧表项时，第二个会直接拿第一个的结果，只剩一个；
- `CHECK-COUNT-1` 加 `CHECK-NOT`：循环里的转换都要消掉，只留返回之前的那一个。没有这两行，「什么都不优化」也能通过。

坏版本出错时，`FileCheck` 这样报：

```text title="坏版本上的 FileCheck 输出（节选）"
error: CHECK-COUNT: expected string not found in input (2 out of 2)
// CHECK-COUNT-2: tt.broadcast
                  ^
<stdin>:9:19: note: scanning from here
 %3 = tt.broadcast %0 : tensor<64x1xi32, #blocked1> -> tensor<64x2xi32, #blocked1>
```

「2 out of 2」是说第 2 个没找到。

这份测试里已经没有 `row % 192` 了，两个 broadcast 的输入是同一个值，误用之后算出来的数其实还对。它钉住的不是某个地址等于 136，而是「没有误用旧表项」。错误的原因弄清之后，测试就可以直接对着原因写，比对着最初的现象写短得多。

#### 1.2 指令一览

| 写法 | 意思 |
|---|---|
| `CHECK: x` | 往后找到 x；多条之间按顺序，中间隔多少行都行 |
| `CHECK-LABEL: @f` | 定位到函数 `@f`，把文件切成互不影响的几段 |
| `CHECK-NEXT: x` | x 必须在紧接着的下一行 |
| `CHECK-SAME: x` | x 必须在同一行后面 |
| `CHECK-DAG: x` | 几条 `-DAG` 之间不分先后 |
| `CHECK-NOT: x` | 前后两个 `CHECK` 之间不出现 x |
| `CHECK-COUNT-n: x` | x 连续匹配 n 次 |
| `CHECK: %[[A:.+]] = …` | 把 SSA 名记成 `A`，后面用 `%[[A]]` 引用 |

Table: FileCheck 的常用指令

[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)里有一个从头读 `CHECK` 的例子。

> [!NOTE] 输出里的 layout 别名和输入里的不一样
> 源文件里写的 `#layout1`，在输出里会变成 `#blocked`、`#blocked1`……，由打印器按出现顺序分配。`CHECK` 里要么写 `#blocked`，要么先用 `// CHECK: [[$L:#.*]] = #ttg.blocked<{sizePerThread = [4]…` 把别名记下来再引用。

#### 1.3 分析 pass 用 `expected-remark`

AxisInfo 这类分析不改 IR，`FileCheck` 没有输出可比。它们用 `emitRemark` 报告结果，测试用 `-verify-diagnostics` 逐条核对：

{% raw %}
```mlir title="expected-remark 的写法"
// expected-remark @below {{contiguity = [1], divisibility = [1024], constancy = [1], constant_value = 1024}}
%c1024 = arith.constant 1024 : i32
```
{% endraw %}

多一条、少一条、内容不同都算失败。完整的例子见[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)。

> [!NOTE] Java 经验参照：这是快照测试，但断言的是你关心的那几行
> lit 加 FileCheck 的形状，Java 工程师在快照 / approval 测试里见过：跑一遍、把输出和一份期望文本比对。差别在**断言的粒度**。快照测试通常比对全文，于是有个人尽皆知的毛病：改一个无关的字段，几十个快照一起变红，久而久之大家条件反射地「重新录制」，测试就失去了意义。
> `CHECK` 系列从工具层解决了这件事：`CHECK` 只要求按顺序出现，中间多少行都行；SSA 名可以捕获，不必写死。写出来的测试只钉住这个 pass 真正负责的那几点，别的 pass 改了输出也不会连带红一片。写之前先问一句：这一条 `CHECK` 钉的是不是这个 pass 的职责？

### 2. 把 IR 缩到最小

Triton 的 PR 模板要求测试遵守 MLIR 的 [FileCheck best practices](https://mlir.llvm.org/getting_started/TestingGuide/#filecheck-best-practices)，特别是 "tests should be minimal"，并且明说 "Usually running Python code and using the instructions it generates is not minimal"。从 dump 里剪出来的 IR 有几十到几百行，要先缩。

#### 2.1 `triton-reduce` 自动缩

`triton-reduce` 是带上 Triton 方言的 `mlir-reduce`。它反复删掉一部分 IR，每删一次调用你给的脚本，问「问题还在吗」：在，就保留这次删减；不在，就退回去。

```bash title="interesting.sh：告诉 triton-reduce 问题还在不在"
#!/bin/bash
# 返回 1 = 还能复现，保留这次删减；返回 0 = 复现不了，退回
P=-tritongpu-remove-layout-conversions
"$GOOD" "$1" $P 2>/dev/null | grep -q 'arith.remsi' || exit 0      # 好版本里必须还有取余
for i in $(seq 60); do
    out=$("$BAD" "$1" $P 2>/dev/null) || exit 0                     # 崩溃是另一个问题，不算
    grep -q 'arith.remsi' <<< "$out" || exit 1                      # 坏版本丢了取余
done
exit 0
```

```bash title="运行 triton-reduce"
triton-reduce input.mlir -reduction-tree='traversal-mode=0 test=interesting.sh' -o small.mlir
```

写这个脚本有三处容易错：

- **返回值和习惯相反**：1 表示「还能复现」，和 `git bisect` 相反；
- **要排除假的复现**：`arith.remsi` 也可能是被 `triton-reduce` 自己删掉的，所以先确认好版本的输出里还有它；
- **时对时错的 bug 要在脚本里循环**：只跑 1 次，九成的有效删减会被当成「复现不了」退回去。

（脚本按 `mlir-reduce` 的约定写成，没有在这个案子上实际跑过。）

#### 2.2 手工收尾

自动缩完，通常还要手工再收一遍。五条做法，右列是它们在 #10646 的测试里对应哪一处；对照的是 PR 早先提交过的一版测试，那一版 77 行，就是[第四章](#25-读-p-前后的-diff)读 diff 用的输入：

| 做法 | #10646 的测试里 |
|---|---|
| 只留出错 pass 的**输入**那一级的 IR，不从 TTIR 开始 | 输入已经是带 `#blocked` 的 TTGIR，`RUN` 行只有一个 pass |
| 删掉和目标 op 无关的 op；`-symbol-dce`、`-canonicalize` 能自动删掉死代码 | `program_id`、`make_range`、取整和取余都不见了 |
| 把算出来的值换成函数参数。`RemoveLayoutConversions` 不改函数参数的 layout，正好拿来固定两端 | 行号换成参数 `%arg1` 的 `tt.splat` |
| 把 shape 缩到能复现的最小 2 的幂 | 64 × 8 缩到 64 × 2 |
| 多个独立用例放一个文件时，用 `-split-input-file` 和 `// -----` 分隔，每段重写自己的 `#layout` 定义 | 只有一个用例，不需要 |

Table: 手工最小化的五条做法，以及 #10646 的对应处

### 3. 确认它先失败

测试写好之后，**先在坏版本上跑，看到它失败**，再到好版本上看它通过。没失败过的测试，可能从来没测到那个错误。

对时对时错的 bug，这一步也要多跑。#10646 的测试在坏版本上 60 次里失败 7 次，单跑一次有 88% 的可能是绿的；在好版本上 60 次全部通过。这个测试进了 CI 之后是这样起作用的：

- 好版本上没有见过误报；
- 有人把错误带回来时，单次 CI 多半还是绿的，跑 20 次有 92% 的可能至少红一次（按 7 / 60 估算，假设互相独立）；
- 所以一个「偶尔红」的 lit 测试不能当成环境问题重跑了事。lit 测试不碰 GPU、不计时，时红时绿本身就说明 pass 里有不确定的东西。

一个好的 lit 测试同时是**规格**：想知道 `RemoveLayoutConversions` 承诺做什么、不做什么，读 `combine.mlir` 里的 123 个函数，比读它的 C++ 更快。

## 六、定位一个性能回归

另一类报告是变慢：同一个 `matmul_kernel`、同一组 `(M, N, K)`，Triton 从版本 A 升到版本 B 之后变慢了。路线和[第四章](#四锁定出错的-pass)对称，难处在判据：「结果对不对」有 `torch.matmul` 当参照，「快不快」只有两次计时，而计时有噪声、要 GPU，还受 autotune 选了哪个 config 影响。所以要先把变慢确认成一个可复现的数，再把它换成 IR 里一个看得见的结构差异。有了这个差异，后面的二分和第四章一样，多数步骤不需要 GPU。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 640}}}%%
%% 图：性能回归的定位步骤：确认变慢 → 基线对比 → 归因到 TTGIR 行 → 定位到 pass 与 commit → 固定成 lit 测试
flowchart TB
    p0["<b>① 确认变慢（需要 GPU）</b><br/>• A、B 两个环境，同一块卡、同一组 shape<br/>• TRITON_PRINT_AUTOTUNING=1 看两边选的 config；不同就先固定 config 再比<br/>• do_bench 取中位数与分位数；proton-viewer --diff-profile 比两份 profile"]
    p1["<b>② 基线对比（多数不需要 GPU）</b><br/>• 寄存器、spill、shared memory、num_warps<br/>• 两份 TTGIR 的 diff 与关键 op 计数<br/>• MLIR_ENABLE_DIAGNOSTICS=warnings,remarks 看 B 多出的 remark"]
    p2["<b>③ 归因到 TTGIR 行（需要 GPU）</b><br/>• USE_IR_LOC=ttgir 让行号指向 .ttgir 文件<br/>• Proton pcsampling 或 Nsight Compute 的 Source 页<br/>• 停顿集中在哪几行，和②的结构差异对得上"]
    p3["<b>④ 定位到 pass 与 commit（不需要 GPU）</b><br/>• MLIR_ENABLE_DUMP 逐 pass dump 两个版本，找第一个输出不同的 pass<br/>• 把结构差异写成判定脚本，git bisect run 找出 commit"]
    p4["<b>⑤ 固定成 lit 测试</b><br/>lit 断言不了时间，断言结构：CHECK 流水化后的 op"]
    p0 -->|"同一个 config 下仍然慢"| p1
    p1 -->|"找到可疑的结构差异"| p2
    p2 -->|"停顿落在差异所在的行"| p3
    p3 --> p4
```

**说明**：

- ①③ 要 GPU，②④⑤ 用假 `ptxas` 编译就能做；寄存器数与 spill 例外，要真的 `ptxas`。
- 第 ④ 步的判定条件来自第 ② 步：先找到「B 的 TTGIR 少了什么」，二分才有一个不用计时的判据。

### 1. 确认变慢

#### 1.1 排除 config 变了

`@triton.autotune` 在 A、B 上可能选了不同的 config。`TRITON_PRINT_AUTOTUNING=1` 让它每次调优之后打印耗时和选中的 config。两边不同时，把 config 固定成同一个再比；固定之后不慢了，变的是调优的结果，不是编译器生成的代码。

#### 1.2 排除计时波动

用 `triton.testing.do_bench` 的分位数，不用一次计时：

```python title="bench_matmul.py：固定 config 后比两个版本"
import torch
import triton
from matmul import matmul_kernel        # 不带 @triton.autotune 的版本

M = N = K = 4096
a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
c = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))

def run():
    return matmul_kernel[grid](a, b, c, M, N, K,
                               a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                               c.stride(0), c.stride(1),
                               BLOCK_M=128, BLOCK_N=128, BLOCK_K=32,
                               num_warps=4, num_stages=3)

k = run()                                   # 返回 CompiledKernel
p50, p20, p80 = triton.testing.do_bench(run, quantiles=[0.5, 0.2, 0.8])
print(triton.__version__, f"p50={p50:.3f} ms  p20={p20:.3f}  p80={p80:.3f}")
print("regs", k.n_regs, "spills", k.n_spills, "shared", k.metadata.shared)
```

在 A、B 两个环境里各跑一次。两边的 p20–p80 区间不重叠，才算确认变慢。

> [!NOTE] 不知道是哪个 kernel 变慢时
> 用 Proton 把整个前向各录一份再相减：`proton -n before model.py`、`proton -n after model.py`，然后 `proton-viewer -m time/ns --diff-profile before.hatchet after.hatchet`，每个节点显示 `after - before`。

### 2. 找一个结构差异

#### 2.1 从便宜的信号往下比

先不急着上 profiler，先比编译产物。下面的信号越往下越细，前面的能解释就不用往后看：

| 信号 | 怎么拿 | 要 GPU | 能说明什么 |
|---|---|---|---|
| 寄存器数、spill | `k.n_regs`、`k.n_spills`；或 `TRITON_DUMP_PTXAS_LOG=1` | `n_regs` 要加载到卡上；ptxas 日志只要真的 `ptxas` | 寄存器涨了压低 occupancy，spill 多了出现 local memory 读写 |
| shared memory、warp 数 | `k.metadata.shared`、`k.metadata.num_warps` | 否 | 缓冲数变了，shared 用量跟着变 |
| TTGIR 的结构 | `TRITON_KERNEL_DUMP=1`，两边各一份 `.ttgir`，`diff` 并数关键 op | 否 | 流水化、layout 转换、MMA 版本这些决定都写在 TTGIR 里 |
| remark | `MLIR_ENABLE_DIAGNOSTICS=warnings,remarks` | 否 | pass 放弃某个优化时会说原因 |

Table: 性能回归的基线对比信号

#### 2.2 一个能自己造出来的差异

下面用 matmul 走一遍。这里的差异是人为造的，用来练步骤，不是哪个版本真的退步了：**A 版**的 `stride_ak` 是编译期常量 1，**B 版**把它改成运行时传入的 `i32`，其余一样。两份 TTGIR 数出来是这样：

| 数什么 | A 版：`stride_ak = 1` | B 版：运行时传入 |
|---|---:|---:|
| `ttg.async_copy_global_to_local` | 6 | 3 |
| 其中搬 A 矩阵的 | 3 | 0 |
| 其中搬 B 矩阵的 | 3 | 3 |
| 循环里读 A 矩阵的 `tt.load` | 0 | 1 |
| PTX 里 2 字节的 `ld.global.b16` | 0 | 32 |

Table: 只改 stride_ak 一处，两份编译产物的差别（cuda:80，num_stages = 3）

B 版循环里读 A 矩阵的几行：

```mlir title="B 版：A 矩阵在循环里先读进寄存器，再写 shared memory（节选，省去 loc）"
%acc_68 = tt.load %a_ptrs_56 : tensor<128x32x!tt.ptr<bf16>, #blocked>
%acc_69 = ttg.local_alloc %acc_68 : (tensor<128x32xbf16, #blocked>) -> !ttg.memdesc<128x32xbf16, #shared1, #smem>
%acc_70 = ttg.async_wait %acc_61 {num = 1 : i32}
```

只改一个参数的来历，为什么会差这么多？看 A 矩阵的第 11 行：

![stride 是常量时一个线程一次读 16 字节，走 cp.async；运行时传入时一次只读 2 字节，走普通 load](/img/in-post/ml-compiler-developer-workbench-stride-and-async-copy.svg)

- **A 版**：编译器知道相邻两列的地址挨着，contiguity 是 32，Coalesce 让每个线程一次拿 8 个 bf16，共 8 × 2 = 16 字节，可以用 `cp.async` 提前搬进 shared memory。
- **B 版**：相邻两列隔多远要到运行时才知道，contiguity 只能是 1。每个线程一次只读 1 × 2 = 2 字节，而 `cp.async` 至少要 4 字节，这个 load 就不进流水，每次迭代现读现用。

这样「慢了」就换成了一句可以数的话：**搬 A 矩阵的 `cp.async` 从 3 个变成 0 个**。

打开 `MLIR_ENABLE_DIAGNOSTICS=warnings,remarks`，B 版还会打印：

```text title="B 版编译时的 remark（节选）"
remark: Warning: vectorization fails vec = 1 origin vec = 1 numElems = 32 mask is -1

        acc = tl.dot(tl.load(a_ptrs), tl.load(b_ptrs), acc)
                     ^
```

它指着 `tl.load(a_ptrs)`：这个 load 每线程有 32 个元素，却只能一个一个读（`vec = 1`）。A 版没有这条。

> [!NOTE] 另一条相近的 remark
> `LowerLoops` 里有一条更直白的："Pipelining load that cannot use vectorized copy. This will likely lead to pipelining in registers and severe performance degradation."。它只在 load **已经被排进更早的 stage**、又不能用 `cp.async` 时才出现。B 版的 A 矩阵没有排进去：`AssignLatencies` 判断它每次读的宽度太小，不给它安排提前量。看不到这条 remark，不等于流水没有出问题。

### 3. 归因到 TTGIR 的行

第 2 步找到的差异是嫌疑，还要确认时间确实花在那里。Nsight Compute 和 Proton 的 PC 采样都能把停顿归到源码行，默认的源码是 Python。设 `USE_IR_LOC=ttgir`，行号就指向 TTGIR：

![USE_IR_LOC=ttgir 时采样落到 TTGIR 行的路径](/img/in-post/ml-compiler-developer-workbench-ir-loc-attribution.svg)

**说明**：

- `compile()` 每产出一级 IR 就检查 `knobs.compilation.use_ir_loc`，等于 `ttgir` 时对刚产出的模块调用 `create_location_snapshot(缓存里的 .ttgir 路径)`（`python/triton/compiler/compiler.py`），之后的 LLVM IR、PTX、cubin 都继承这些位置。行号信息默认就开着（[第三章的表](#3-更低的层怎样看怎样关)）。
- Proton 的 `pcsampling` 模式用 [CUPTI](# "tip: CUDA Profiling Tools Interface，NVIDIA 驱动提供的性能采集接口，Nsight 系列与 PyTorch profiler 也建在它上面") 的 PC 采样，每个采样带停顿原因；`third_party/proton/csrc/lib/Profiler/Cupti/CuptiPCSampling.cpp` 用 cubin 的行号表把 PC 换成「文件:行@函数」，挂到树上。度量名是 `num_samples`、`stalled_long_scoreboard`、`stalled_barrier` 这些（`csrc/include/Data/Metric.h`）。
- 两个版本的行号不同，不能逐行相减；比的是停顿集中在哪类 op 上。

```bash title="把采样归到 TTGIR 行"
# Proton：PC 采样，按 TTGIR 行聚合
USE_IR_LOC=ttgir TRITON_ALWAYS_COMPILE=1 proton -n after -b cupti -m pcsampling bench_matmul.py
proton-viewer -m num_samples,stalled_long_scoreboard -i ".*matmul_kernel.*" --print-sorted after.hatchet
# Nsight Compute：Source 页按行显示停顿采样，源码就是 .ttgir
USE_IR_LOC=ttgir TRITON_ALWAYS_COMPILE=1 ncu --set full --import-source yes \
    -k regex:matmul_kernel -c 1 -o after python bench_matmul.py
```

在上一节的例子里，**预期**会看到 B 版的停顿集中在读 A 矩阵的那条 `tt.load`，原因以 `stalled_long_scoreboard` 为主：warp 在等全局内存，A 版里这段等待和前一次迭代的计算重叠了。这一步要 GPU，本文没有实测。停顿落在第 2 步发现的差异上，嫌疑就成立；落在别处（比如 `convert_layout` 的 shared memory 读写），就回到第 2 步换一个差异。

### 4. 定位到 pass 与 commit

#### 4.1 哪个 pass

两个版本各跑一次 `MLIR_ENABLE_DUMP=matmul_kernel MLIR_DUMP_PATH=dump_A.log`（B 同理），按 `IR Dump Before <pass>` 切成段，从头逐段比。第一段不同的 IR **之前**跑的那个 pass，就是改变决定的地方。两个版本的 pass 表可能不同，对齐时按 pass 名，不按序号。

这里可以直接并排比，不用「好版本接着编」，因为比的是结构，不是对错。

找到的是「在哪里开始不同」，不一定是「谁做的决定」。上面的例子按源码推下来有三站：

| 站 | pass | 发生了什么 |
|---|---|---|
| 信息变了 | AxisInfo（分析，不在 IR 里） | A 矩阵地址的 contiguity 从 32 变成 1 |
| IR 开始不同 | `TritonGPUCoalesce`，第 11 个 | 每线程沿一行拿的元素从 8 个变成 1 个 |
| 决定不流水 | `TritonGPUAssignLatencies`，第 28 个 | 每次读得太少，不安排提前量，于是没有 `cp.async` |

Table: 同一个差异经过的三站

只看最后的 `cp.async` 少了，会以为错在流水的 pass。分析的结果不进 IR，要用 `TRITON_LLVM_DEBUG_ONLY=axis-info` 看日志，或者用 `-test-print-alignment` 打出来（[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)）。

#### 4.2 哪个 commit

第 2 步的结构差异可以写成一个不计时、不需要 GPU 的判定，交给 `git bisect run`：

```bash title="pipelined.sh：git bisect run 的判定脚本"
#!/bin/bash
# 退出码：0 = 好，1 = 坏，125 = 这个 commit 构建失败，跳过
make all > /dev/null 2>&1 || exit 125         # 增量重建 libtriton
rm -rf /tmp/bisect-dump
TRITON_ALWAYS_COMPILE=1 TRITON_KERNEL_DUMP=1 TRITON_DUMP_DIR=/tmp/bisect-dump \
    python compile_matmul.py > /dev/null 2>&1 || exit 125
n=$(cat /tmp/bisect-dump/*/matmul_kernel.ttgir | grep -c 'ttg.async_copy_global_to_local')
[ "$n" -ge 6 ]
```

```bash title="用 git bisect 找出引入回归的 commit"
git bisect start <B 的 commit> <A 的 commit>     # 先坏后好
git bisect run ./pipelined.sh
```

`compile_matmul.py` 用 `ASTSource` 写法、`target=GPUTarget("cuda", 80, 32)` 编译同一个 kernel，配合假 `ptxas`，在没有 GPU 的机器上就能拿到 TTGIR（两样都见[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)）。

$$n$$ 个 commit 要 $$\lceil \log_2 n \rceil$$ 轮：200 个 commit 是 8 轮，每轮的成本是一次增量重建。判定只看 TTGIR 里的计数，不受计时噪声影响。

### 5. 固定成 lit 测试

lit 断言不了时间，能断言的是结构。把出问题的 load 缩成最小的输入 IR（[第五章第 2 节](#2-把-ir-缩到最小)），用 `CHECK` 写明循环前有两次 `ttg.async_copy_global_to_local`、循环体里有一次。

`test/TritonGPU/loop-pipeline.mlir` 的第一个用例 `@matmul_loop` 就是这样写的：`scf.for` 之前 A、B 各两次，循环体里各一次，加起来正好是 6 次。它守住的是「这个 load 被流水化了」，性能本身仍要用第 1 步的脚本在 GPU 上复核。

## 七、改编译器

### 1. 加一个 pass

#### 1.1 一个最小的 pass

先看一个只做一件事的 pass：数每个函数里有几个 `ttg.convert_layout`，用 remark 报告出来。C++ 部分：

```cpp title="CountConvertLayout.cpp：数 convert_layout 的最小 pass"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"

namespace mlir {
namespace triton {
namespace gpu {

#define GEN_PASS_DEF_TRITONGPUCOUNTCONVERTLAYOUT
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"

struct CountConvertLayoutPass
    : public impl::TritonGPUCountConvertLayoutBase<CountConvertLayoutPass> {
  void runOnOperation() override {
    getOperation().walk([](triton::FuncOp func) {
      int count = 0;
      func.walk([&](ConvertLayoutOp) { ++count; });
      func.emitRemark() << "convert_layout count = " << count;
    });
  }
};

} // namespace gpu
} // namespace triton
} // namespace mlir
```

基类 `TritonGPUCountConvertLayoutBase` 不用自己写，由 `Passes.td` 里的声明生成：

```text title="Passes.td 里的声明"
def TritonGPUCountConvertLayout : Pass<"tritongpu-count-convert-layout", "mlir::ModuleOp"> {
  let summary = "Report the number of convert_layout ops in each function";
  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}
```

它不改 IR，测试用 `expected-remark`：

{% raw %}
```mlir title="test/TritonGPU/count-convert-layout.mlir"
// RUN: triton-opt %s -tritongpu-count-convert-layout -verify-diagnostics -o /dev/null
#layout0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#layout1 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// expected-remark @below {{convert_layout count = 1}}
tt.func @one(%a: tensor<1024xi32, #layout0>) -> tensor<1024xi32, #layout1> {
  %0 = ttg.convert_layout %a : tensor<1024xi32, #layout0> -> tensor<1024xi32, #layout1>
  tt.return %0 : tensor<1024xi32, #layout1>
}
}
```
{% endraw %}

（这三段是照 v3.8.0 里最短的 pass 之一 `ReduceDataDuplication.cpp` 的写法改出来的，没有实际编译过。）

#### 1.2 七步清单

| 步 | 文件 | 内容 | 例子里对应 |
|---|---|---|---|
| 1 | `include/triton/Dialect/TritonGPU/Transforms/Passes.td` | 声明命令行名、作用在哪种 op 上、`summary`、`description`、`dependentDialects`、`options` | 第二段 |
| 2 | `lib/Dialect/TritonGPU/Transforms/MyPass.cpp` | `#define GEN_PASS_DEF_…`、`#include "…/Passes.h.inc"`、继承 `impl::…Base`、写 `runOnOperation` | 第一段 |
| 3 | 同目录的 `CMakeLists.txt` | 把 `.cpp` 加进 `add_triton_library(TritonGPUTransforms …)` | 加一行 `CountConvertLayout.cpp` |
| 4 | `python/src/passes.cc` | 没有选项用 `ADD_PASS_WRAPPER_0`，有选项用 `ADD_PASS_OPTION_WRAPPER_1`、`_2`…… | `ADD_PASS_WRAPPER_0("add_count_convert_layout", createTritonGPUCountConvertLayout)` |
| 5 | `third_party/nvidia/backend/compiler.py`（AMD 是 `third_party/amd/backend/compiler.py`） | 在 `make_ttgir` 合适的位置加进 pass 列表 | `passes.ttgpuir.add_count_convert_layout(pm)` |
| 6 | `test/TritonGPU/my-pass.mlir` | lit 测试 | 第三段 |
| 7 | — | `make triton-opt`，单跑这个 lit 文件；再 `make all`，跑相关的 pytest |  |

Table: 加一个 pass 的清单

- **第 4 步的两种宏不能混用**。声明了 `options` 的 pass，生成的 `createXxx` 收一个 Options 结构体，`ADD_PASS_OPTION_WRAPPER_1` 展开成 `builder({val0})`，正好构造它；`ADD_PASS_WRAPPER_1` 展开成 `builder(val0)`，对不上。
- **`triton-opt` 不用改**。`bin/RegisterTritonDialects.h` 调用 `registerTritonGPUPasses()`，`Passes.td` 里声明的 pass 都会注册进去。整条注册链见[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)。

> [!NOTE] 开发期不想每次重建 Triton：编成插件
> Triton 能在启动时加载外部的动态库：把 `TRITON_PLUGIN_PATHS` 设成 `.so` 的路径，`triton-opt` 由 `RegisterTritonDialects.h` 里的 `loadPlugins()` 加载它。`test/Plugins/` 有一个例子，它的 `RUN` 行还配了 `LD_PRELOAD`。

### 2. 加一条 pattern

改写类的小改动多数不需要新 pass，往已有 pass 的 pattern 集里加一条就行，比如 `Combine.cpp` 的 `populate…Patterns`，或 `ConvertLayoutOp::getCanonicalizationPatterns`。三条规矩：

1. **所有修改都经过 `rewriter`**，否则 driver 不知道 IR 变了（[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)）。
2. **先判断、后改写**：不匹配的情况先用 `notifyMatchFailure` 排除，这时还没动过 IR。
3. **一正一反两个用例**：该匹配的，`CHECK` 新 op 出现；不该匹配的，`CHECK` 原来的 op 还在。以「往返一趟的 `convert_layout` 可以消掉」为例：

```mlir title="一正一反（省去 layout 定义与 module）"
// CHECK-LABEL: @round_trip
// CHECK-NOT: ttg.convert_layout
tt.func @round_trip(%a: tensor<1024xi32, #layout0>) -> tensor<1024xi32, #layout0> {
  %0 = ttg.convert_layout %a : tensor<1024xi32, #layout0> -> tensor<1024xi32, #layout1>
  %1 = ttg.convert_layout %0 : tensor<1024xi32, #layout1> -> tensor<1024xi32, #layout0>
  tt.return %1 : tensor<1024xi32, #layout0>
}
// CHECK-LABEL: @one_way
// CHECK: ttg.convert_layout
tt.func @one_way(%a: tensor<1024xi32, #layout0>) -> tensor<1024xi32, #layout1> {
  %0 = ttg.convert_layout %a : tensor<1024xi32, #layout0> -> tensor<1024xi32, #layout1>
  tt.return %0 : tensor<1024xi32, #layout1>
}
```

pattern 没有命中时，用 `-debug-only=greedy-rewriter` 看 `notifyMatchFailure` 给的原因。

### 3. 改 layout 相关代码

#### 3.1 为什么 lit 不够

lit 比的是 IR 的文字。layout 转换的 lowering 改错一位，生成的 IR 照样合法、`CHECK` 照样能写，只是第 5 个元素去了第 4 个的位置。要查「哪个元素到了哪里」，得直接验证映射本身。

#### 3.2 三层验证

1. **C++ 单元测试**，毫秒级，不要 GPU，最先写：
   - `unittest/Tools/LinearLayoutTest.cpp`，72 个用例，测 `compose`、`invertAndCompose`、`quotient`、`reshape` 这些运算；
   - `unittest/Dialect/TritonGPU/LinearLayoutConversionsTest.cpp`，112 个用例，测每种 `#blocked`、`#mma`、`#dot_op`、shared layout 转成的基向量表。
2. **`triton-tensor-layout`**：打出小 shape 的线程表，人工核对。
3. **Python 端到端**，要 GPU：`python/test/gluon/test_lowerings.py` 的 `test_convert2d_layouts` 把一组二维 layout 两两配对，逐个转换后比较数据。`TRITON_INTERPRET=1` 在这里没有用，解释器里没有 layout。

第一层的用例可以用手算核对，比如这一个：

{% raw %}
```cpp title="unittest/Tools/LinearLayoutTest.cpp"
TEST_F(LinearLayoutTest, InvertAndCompose_Simple) {
  LinearLayout l1({{S("in1"), {{2}, {1}, {4}}}}, {S("out")});
  LinearLayout l2({{S("in2"), {{4}, {1}, {2}}}}, {S("out")});
```
{% endraw %}

基向量表的读法是：输入的第 1、2、4 位各对应一个输出，多位同时为 1 时把它们异或起来（[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html#2-gf2-与线性)）。取 `in1 = 3`：

1. 过 `l1`：3 = 1 + 2，输出 2 ⊕ 1 = 3；
2. 倒着过 `l2`：哪个 `in2` 输出 3？输出 1 来自 `in2 = 2`，输出 2 来自 `in2 = 4`，所以是 2 ⊕ 4 = 6；
3. 对照测试的期望 {% raw %}`{{4}, {2}, {1}}`{% endraw %}：`in1 = 3` 得 4 ⊕ 2 = 6，一致。

### 4. 改前端

改 `code_generator.py` 或 `semantic.py`，用 `python/test/unit/language/` 下的 pytest 验证。只关心 TTIR 长什么样时不需要 GPU：`python/triton/_filecheck.py` 提供了 `run_filecheck_test`，把 `CHECK` 写在 Python kernel 的注释里，编出 TTIR 再比对。`python/test/unit/test_filecheck.py` 是最短的例子：

{% raw %}
```python title="python/test/unit/test_filecheck.py"
    @triton.jit
    def test_kernel():
        # CHECK-LABEL: test_kernel
        scalar = 42
        # CHECK: %c42_i32 = arith.constant 42 : i32
        # CHECK-NEXT: call @{{.*}}anchor{{.*}}(%c42_i32) : (i32) -> ()
        anchor(scalar)

    run_filecheck_test(test_kernel)
```
{% endraw %}

## 八、读别人的改动

### 1. 一个 PR 从哪里读起

#### 1.1 倒着读 #10646

网页上的 diff 按路径排列，C++ 在前，测试在后。读的时候倒过来，拿 #10646 走一遍：

| 顺序 | 看什么 | #10646 里 | 能知道什么 |
|---:|---|---|---|
| 1 | lit 测试 | 新增一个 33 行的文件，`CHECK-COUNT-2: tt.broadcast` | 两个 broadcast 都要重算，以前会少一个 |
| 2 | `Passes.td` 与其他 `.td` | 没有改 | 没有新 op、新选项，接口不变 |
| 3 | C++ | `rewriteSlice` 加 4 行，删 2 行 | 删 op 之前先更新 `rematMapping` |
| 4 | `compiler.py` | 没有改 | pass 的顺序没变，影响只在这一个 pass 里 |

Table: 按测试、接口、实现、顺序的次序读 #10646

读完第 1 行，已经知道这个 PR 改了什么行为；第 2、4 行排除了大范围的影响；到第 3 行，只剩「怎么做到的」一个问题。PR 的说明再补上来历：错误是 2026 年 3 月的 #9511 引入的，那次为了让 IR 更干净，把改写完的 op 提前删掉了。

#### 1.2 四类文件各说明什么

1. **lit 测试的 diff**（`test/**/*.mlir`）：新增或改变的 `CHECK` 行就是行为变化的精确说明，改动前输出什么、改动后输出什么。
2. **`.td` 的 diff**：有没有新 op、新属性、新选项，也就是接口变化。
3. **C++ 的 diff**：实现。有了前两类，读它时要回答的是「怎么做到的」，不是「做了什么」。
4. **`compiler.py` 的 diff**：pass 的顺序变了没有。顺序改动的影响面最大，两次 `RemoveLayoutConversions` 夹着 `AccelerateMatmul` 就是对顺序敏感的例子（[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)）。

#### 1.3 谁来审，什么改动容易被接受

- **PR 模板**要求说明写「为什么」，并说明测试放在 `/test`、`/unittest`、`/python/test` 的哪一处，或者为什么不需要测试。
- **`CODEOWNERS`** 把目录分给不同的维护者，例如 `third_party/amd/`、`third_party/proton/`、Gluon 的几个目录、`lib/Tools/`、`LinearLayoutConversions.cpp`、`lib/Analysis/`。看一个 PR 由谁审，就知道它属于哪个子系统。
- **`CONTRIBUTING.md`** 对修错误最欢迎："We are committed to accepting functional bug fixes that meet our quality standards – and include minimized unit tests to avoid future regressions"。性能改动要权衡用处和复杂度；"Design changes that neither fix known functional nor performance issues are automatically considered controversial"。

#10646 正是第一种：修一个功能错误，附一个最小的测试。

### 2. 跟上游 LLVM

Triton 的 main 分支每隔几周把 `cmake/llvm-info.json` 里的 `llvm_hash` 推进到 LLVM main 的一个新 commit，这类 PR 通常叫 LLVM bump。发布分支固定在自己的 LLVM 版本上，只挑需要的修复。

bump 的 diff 几乎全是接口适配：

- MLIR 的 builder 写法从 `rewriter.create<Op>` 换成 `Op::create(rewriter, …)`，v3.8.0 里已经基本换完；
- 属性从 `!nvvm.annotations` 迁到函数属性；
- `ConversionPatternRewriter` 的行为变化。

读这类 PR，是了解 MLIR 接口怎样演变最直接的途径。自己改 Triton 时，以它固定的那个版本为准（`~/.triton/llvm/llvm-<hash>/include/mlir/`），不要看系统包管理器装的 LLVM 头文件，两者可能差几个月。

Triton 的 LLVM 还可能比用户手上的 `ptxas` 新，两者不同步时要打补丁。[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)提到的「只在 3.8 发布分支」关掉 `slp-copyable-elements`，就是这样一处临时处理。

## 九、本文小结

1. 改一个 pass 之后只重建 `triton-opt`，几秒到一分钟，不用全量构建。三层测试各管一段：lit 查 IR 的样子，C++ 单元测试查 layout 的映射，Python 端到端查算出来的数；前两层不需要 GPU。
2. `MLIR_ENABLE_DUMP` 在每个 pass **之前**打一份 IR，要看一个 pass 的输出得读下一份。sm_80 的 matmul 有 70 个 pass。remark 从 Python 编译时默认不显示，要开 `MLIR_ENABLE_DIAGNOSTICS`。
3. 定位错误先排除、再二分。解释器对、编译错，说明错在前端或 pass；关掉 LLVM 优化或 `ptxas` 优化，看错误还在不在。
4. 二分要用**好版本**接着编：对，错误在切口之后；错，在切口之前。用坏版本接着编，两边都是错。没有好版本，就逐个关掉可选的 pass，再读 diff。
5. 时对时错的 bug，跑一次通过不算「对」。先抓住一份最终结果出错的全程 dump，在这一份里二分。#10646 的坏版本 12 次大约错 1 次。
6. #10646 错在一张查找表：`convert_layout` 删掉了，`rematMapping` 里以它为键的一行还在，后面误中这一行，`row % 192` 变成了 `(row / 192) * 128`，第 200 行从 136 读到了 256。
7. lit 测试只断言这个 pass 该保证的事。`triton-reduce` 自动缩，再手工收尾；要先看到它在坏版本上失败，时对时错的 bug 要多跑几次才看得到。
8. 性能回归先固定 config、比分位数，再把「慢」换成 IR 里数得出的差异，比如 `async_copy_global_to_local` 从 6 个变成 3 个。有了不计时的判据，`git bisect run` 才可靠。
9. 加一个 pass 是七步，带选项的 pass 用 `ADD_PASS_OPTION_WRAPPER_n`；加 pattern 要一正一反两个用例；改 layout 代码先写 C++ 单元测试。
10. 读 PR 按「测试 → `.td` → C++ → `compiler.py`」的次序：先知道行为变了什么，再看怎么做到的。

到这里，Triton 这条路走完了：用户定 tile，编译器定 layout、流水和同步，定错了就按本文的办法去查。有没有另一种分工，把 tile、循环顺序、缓冲放哪里全都交给写调度的人，编译器只检查这些变换合不合法？[《TVM》](/tvm-schedule-language-and-auto-tuning.html)就是这样做的：同一个矩阵乘，算法只写一次，性能由一串调度原语决定，这串原语还可以交给机器去搜。

## 十、自测

1. `MLIR_ENABLE_DUMP=1` 对一个 Gluon kernel 会 dump 多少个 pass？为什么比 `tl` kernel 少得多？

   <details markdown="1"><summary>答案</summary>
   30 个左右，`tl` 的 matmul 是 70 个。没有 `make_ttir`，Gluon 直接生成 TTGIR；`ttgir` 阶段走 `gluon_to_ttgir`，只有 9 个 pass：inliner、`infer_coalesced_encodings`、`resolve_auto_encodings`、`tma_lowering`、canonicalizer、sccp、`loop_aware_cse`、又一次 canonicalizer、`combine_tensor_select_and_if`；`make_llir` 与 `tl` 相同，约 21 个。少掉的正是 Coalesce、RemoveLayoutConversions、AccelerateMatmul、Pipeline、WarpSpecialization 这些替用户做决定的 pass。dump 的份数还要加上内联器自带的 canonicalize。
   </details>

2. 你手改了 dump 出来的 `X.ttgir`（删掉一个 `convert_layout`、把两端 layout 改成一致），想验证性能。用哪条路径最快把它跑起来？会在哪一步被拒绝？

   <details markdown="1"><summary>答案</summary>
   `TRITON_KERNEL_OVERRIDE=1`，把文件放到 `~/.triton/override/<src.hash>/<kernel>.ttgir`（目录名和 `TRITON_KERNEL_DUMP` 时的同名），再跑原来的 Python 脚本。`compile()` 在 `ttgir` 阶段用你的文件替换产物，从 `make_llir` 起照常，launcher 与调用代码不变。可能被拒绝的地方有两处：解析时的 verifier，例如改了 load 的 layout 却没改它的指针操作数；`make_llir` 里的 `ConvertTritonGPUToLLVM`，例如 `dot` 的操作数不再是 `#dot_op`，会报 "failed to legalize"。`AllocateSharedMemory` 和插 barrier 的 pass 不会拒绝。缓存的 key 不包含 override 目录的内容，改了文件要加 `TRITON_ALWAYS_COMPILE=1`。
   </details>

3. 一条你新加的 canonicalization pattern 在 lit 测试里不触发，但你确信形状匹配。列出三个最可能的原因与各自的排查手段。

   <details markdown="1"><summary>答案</summary>
   (1) pattern 没注册进这个 pass 的 `RewritePatternSet`，或注册到了另一个 op 的 `getCanonicalizationPatterns`。在 `matchAndRewrite` 开头加一行 `LDBG` 或 `llvm::errs()`，看有没有被调用。(2) 匹配条件比想的严：`matchPattern(…, m_Constant())` 对张量常量 `dense<…>` 和标量常量的行为不同；`getDefiningOp<T>()` 遇到中间隔着的 `convert_layout` 或 `broadcast` 返回空。用 `-debug-only=greedy-rewriter` 看 `notifyMatchFailure` 的原因。(3) 另一条 benefit 更高的 pattern 先改写了同一个 op，或者 `fold` 先动了手，你的 pattern 看到的已经不是原来的形状。用 `--mlir-print-ir-after-all` 加上 `-debug-only=greedy-rewriter` 的日志看先后。
   </details>

4. 用好版本接着编来二分 70 个 pass。前三轮的结果是：k = 35 对，k = 53 错，k = 44 对。下一轮取第几个？最多还要几轮？如果第 1 轮的「对」其实是坏版本那次碰巧没错，会怎样？

   <details markdown="1"><summary>答案</summary>
   k = 35 对，错误在 36–70；k = 53 错，在 36–53；k = 44 对，在 45–53，还剩 9 个。下一轮取中点 49（45 和 53 的中间），最多还要 $$\lceil \log_2 9 \rceil = 4$$ 轮。如果第 1 轮的「对」是碰巧，真正出错的 pass 就在 1–35 里，已经被排除掉了，后面每一轮都在错误的一半里找，最后会指向一个无辜的 pass。所以时对时错的 bug 要在同一份出错的 dump 里二分，或者每一轮都跑够次数再判「对」。
   </details>

5. 你要给 Triton 加一个新的分布式 layout（比如某个新硬件的 MMA 输出布局）。按本系列的知识，列出必须改动的文件与必须补的测试。

   <details markdown="1"><summary>答案</summary>
   文件：`TritonGPUAttrDefs.td`（`AttrDef`、参数、`mnemonic`、`DistributedEncoding` 基类、`genVerifyDecl`）；`lib/Dialect/TritonGPU/IR/Dialect.cpp`（`verify`、解析与打印、`DistributedEncodingTrait` 的接口方法）；`LinearLayoutConversions.cpp` 的 `toLinearLayout`，这是最核心的一处，写好之后转换代价判定、`emitIndices`、`reduce` 三级、`convert_layout` 的几条路都能直接用；`AccelerateMatmul.cpp` 或对应的 pass，让某个 op 选到这个 layout；有专用指令时在 `TritonGPUToLLVM` 的 `DotOpToLLVM/` 里加 lowering pattern；要从 Python 或 Gluon 构造它，在 `python/src/ir.cc` 加绑定，在 Gluon 的 `_layouts.py` 加类。测试：最先写 `LinearLayoutConversionsTest.cpp` 的基向量表用例，不要 GPU；`test/TritonGPU/` 加选到这个 layout 的 lit，照 `accelerate-matmul.mlir` 的写法；`test/Conversion/` 加 lowering 的 lit；用 `triton-tensor-layout` 核对；最后把它加进 `python/test/gluon/test_lowerings.py` 里 `test_convert2d_layouts` 的 layout 表，在 GPU 上跑。
   </details>

6. 升级 Triton 之后一个 matmul kernel 变慢了，`TRITON_PRINT_AUTOTUNING=1` 显示两个版本选的 config 相同。怎样在没有 GPU 的机器上找出引入回归的 commit？前提是什么？

   <details markdown="1"><summary>答案</summary>
   前提是先把「变慢」换成一个不计时的结构差异。在 GPU 上确认变慢后，对比两个版本的 TTGIR，例如 `ttg.async_copy_global_to_local` 从 6 个变成 3 个，少的都是搬 A 矩阵的；最好再用 `USE_IR_LOC=ttgir` 的 PC 采样确认停顿就落在读 A 的那条 `tt.load` 上。然后写判定脚本：`make all` 增量重建，失败退出 125 跳过；用假 `ptxas` 编到 TTGIR，数 `async_copy_global_to_local`，不少于 6 个退出 0，否则退出 1。`git bisect start <坏> <好>` 之后 `git bisect run ./pipelined.sh`，$$n$$ 个 commit 约 $$\lceil \log_2 n \rceil$$ 轮。判定只看 IR，不受计时噪声影响；找到 commit 之后，性能仍要在 GPU 上复核。
   </details>

[^q0]: 八步，以 #10646 为例。① **固定复现**：`TRITON_ALWAYS_COMPILE=1`、固定输入、缩形状，同一条命令多跑几次并记下错几次；这个错 60 次里只出现 5 次。② **解释器**：`TRITON_INTERPRET=1` 不经过前端和任何 pass，第 200 行得 136，与手算一致，说明 kernel 没写错。③ **排除后端**：`DISABLE_LLVM_OPT=1`、`DISABLE_PTXAS_OPT=1` 之后结果变对，嫌疑就在 LLVM 或 `ptxas`；这里 TTGIR 已经错了，不是它们。④ **抓一份出错的全程 dump**：`MLIR_ENABLE_DUMP=1`，确认这一次最终结果是错的。⑤ **二分**：取中间一份 X，用**好版本**跑完剩下的 pass，对则错误在 X 之后，错则在 X 之前，70 个 pass 最多 7 轮；没有好版本就逐个关掉可选的 pass，再读 diff。⑥ **读 diff**：`RemoveLayoutConversions` 之后 `arith.remsi` 没了，`(row / 192) * 128` 加了两次，偏移从 136 变成 256；原因是删掉的 `convert_layout` 还留在 `rematMapping` 里。⑦ **最小化**：先用 `triton-reduce`，再手工把算出来的值换成函数参数、把 shape 缩到 64 × 2，最后是 33 行。⑧ **写成 lit**：`CHECK-COUNT-2: tt.broadcast` 要求两份都重算，先在坏版本上看到它失败（60 次里 7 次），修好后每次都通过。编译器崩溃时有捷径：`TRITON_REPRODUCER_PATH` 留下 reproducer，`triton-opt --run-reproducer` 重放。详见[第四章](#四锁定出错的-pass)与[第五章](#五写成-lit-测试)。
