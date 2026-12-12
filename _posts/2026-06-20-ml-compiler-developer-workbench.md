---
layout: post
series: ml-compilers
title: "ML 编译器内部（13）：编译器开发者的工作台"
subtitle: "The ML Compiler Developer's Workbench"
tags: [Compiler, MLIR, Triton, LLVM, AI-Infra]
catalog: true
updated: 2026-12-11
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 Triton v3.8.0（2026-08-28）发布于本文日期之后。

前十二篇讲机制。这一篇讲**手**：读懂了 Triton 编译器之后，怎样在自己的机器上改它、测它、定位它的错误和性能回归。本系列所有真实 IR 都是在一台没有 GPU 的 Mac 上跑出来的——`triton-opt`、lit 测试、C++ 单元测试、从 Python 一路编到 PTX、AMD 的 ISA——这些工具的组合就是编译器开发者日常的工作台，GPU 只在最后一步（跑 cubin）才需要。

总纲对这一篇提出的核心问题是：

> **一个用户报告"某个形状的 kernel 结果错误"。从这个 Python 复现脚本出发，怎样在半小时内定位到是哪个 pass 引入的错误，并把它固定成一个 20 行的 lit 测试？[^q0]**

## 一、总览

本篇按修一个编译器问题的顺序组织：第二章先把工作台搭起来；第三到六章是核心问题的那条路——看每一级 IR，把问题定位到 pass（结果错是第四章，变慢是第五章，两条路对称），再把它固定成 lit 测试；第七、八章从修问题转到改编译器：自己加 pass 与 pattern，以及读别人的改动。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：搭好工作台，沿看 IR、定位错误或性能回归、写 lit 测试修一个问题，再到改编译器与读别人的改动
flowchart TB
    C2["<b>搭工作台（第二章）</b><br/>• 在 macOS 上构建 Triton<br/>• 三层测试：lit、gtest、pytest"]
    subgraph GB["修一个问题（第三到六章）"]
        direction TB
        C3["<b>看 IR（第三章）</b><br/>• MLIR_ENABLE_DUMP：每个 pass 一份<br/>• triton-opt 跑任意 pass 子集<br/>• LLVM、PTX、SASS 层的开关"]
        C45["<b>把问题定位到 pass（第四、五章）</b><br/>• 定位一个错误（第四章）<br/>◦ 排除 LLVM / ptxas，解释器判定<br/>◦ 在 72 份 IR 上二分到 pass<br/>• 定位一个性能回归（第五章）<br/>◦ 固定 config 确认变慢，对比两份 TTGIR<br/>◦ Proton / Nsight Compute 归因到 TTGIR 行<br/>◦ 逐 pass 对比，git bisect 找 commit"]
        C6["<b>写一个 lit 测试（第六章）</b><br/>• FileCheck 与 expected-remark<br/>• 最小化原则"]
        C3 -->|"每级 IR 都拿得到，才能二分和对比"| C45
        C45 -->|"锁定 pass 后固定成测试"| C6
    end
    subgraph GC["改编译器（第七、八章）"]
        direction TB
        C7["<b>改编译器（第七章）</b><br/>• 加一个 pass 的七步<br/>• 加一条 pattern，改 layout 相关代码"]
        C8["<b>读别人的改动（第八章）</b><br/>• Triton PR 倒着读<br/>• 跟上游 LLVM"]
        C7 -->|"自己会改了，还要读懂别人的改动"| C8
    end
    C2 -->|"工具就位，先学会看 IR"| C3
    C6 -->|"从修问题到加功能"| C7
    classDef gb fill:#e3f2fd,stroke:#1565c0;
    classDef gc fill:#e8f5e9,stroke:#2e7d32;
    classDef other fill:#fff3e0,stroke:#ef6c00;
    class C3,C45,C6 gb;
    class C7,C8 gc;
    class C2 other;
```

**说明**：

- **搭工作台**：编译器部分在任何有 C++ 编译器的机器上都能构建，lit 测试不需要 GPU（[第二章](#二搭工作台)）。
- **看 IR**：从 Python 抓每个 pass 后的 IR，或用 `triton-opt` 单独跑一段 pipeline（[第三章](#三看-ir)）。
- **定位一个错误**：固定复现、排除 LLVM 与 `ptxas`、用解释器判定是编译器还是 kernel 的错，再二分；核心问题的答案在这里（[第四章](#四定位一个错误)）。
- **定位一个性能回归**：先固定 config 确认变慢，把它翻译成两份 TTGIR 的结构差异，用 `USE_IR_LOC=ttgir` 的采样确认时间花在那里，再逐 pass 对比、`git bisect` 找出 commit（[第五章](#五定位一个性能回归)）。
- **写一个 lit 测试**：从出错 pass 的输入层级起删无关 op、缩 shape，写好后确认它先失败（[第六章](#六写一个-lit-测试)）。
- **改编译器**：加 pass 的步骤就是[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)里那条注册链反过来走（[第七章](#七改编译器)）。
- **读别人的改动**：lit 的 diff 是行为变化的精确陈述，先读它（[第八章](#八读别人的改动)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 搭工作台 | 构建 Triton 编译器（含 macOS）<br/>三层测试各怎么跑<br/>`triton-opt` 在哪 |
| 三 | 看 IR | `MLIR_ENABLE_DUMP` 的 72 次 dump<br/>`triton-opt --mlir-print-ir-after-all`<br/>`TRITON_KERNEL_DUMP`<br/>LLVM / PTX 层的对应开关 |
| 四 | 定位一个错误 | 二分法：从 Python 到 pass<br/>`triton.compile("x.ttgir")`<br/>override<br/>`--run-reproducer`<br/>解释器 |
| 五 | 定位一个性能回归 | 确认变慢：固定 config、比中位数<br/>基线对比：寄存器、shared、TTGIR、remark<br/>`USE_IR_LOC=ttgir` + Proton / Nsight Compute 归因<br/>逐 pass 对比与 `git bisect run`<br/>固定成 lit 测试 |
| 六 | 写一个 lit 测试 | `RUN` 行、`FileCheck` 与 `expected-remark`<br/>最小化原则<br/>两个真实例子 |
| 七 | 改编译器 | 加一个 pass 的完整清单<br/>加一条 pattern<br/>改 layout 相关代码时用什么验证<br/>C++ 单元测试 |
| 八 | 读别人的改动 | Triton PR 的解剖<br/>CODEOWNERS 与设计原则<br/>跟上游 LLVM |
| 九 | 本文小结 |  |
| 十 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、搭工作台

### 1. 构建

Triton 的编译器部分（C++、MLIR、LLVM）可以在**任何**有 C++ 编译器的机器上构建，包括 macOS-arm64：官方为每个 LLVM pin 提供预编译包（`cmake/llvm-info.json` 里每个平台一个 sha256），`pip install -e .` 时自动下载到 `~/.triton/llvm/`。

```bash title="构建 Triton v3.8.0"
git clone https://github.com/triton-lang/triton && cd triton && git checkout v3.8.0
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r python/requirements.txt          # cmake<4、ninja、pybind11、lit
TRITON_BUILD_PROTON=OFF pip install -e . -v     # 约 10–20 分钟（M 系列），463 个编译单元
```

本系列写作时遇到的两个 macOS 特有问题及解法：

- **`ptxas` 下载失败**：`CMakeLists.txt` 的 `download_and_copy_dependencies` 会从 NVIDIA 下载 `cuda_nvcc`（含 `ptxas`）、`cuda_cuobjdump`、`cuda_nvdisasm` 与 `cuda_cudart`；网络不通时用 `TRITON_PTXAS_PATH` / `TRITON_CUOBJDUMP_PATH` / `TRITON_NVDISASM_PATH` / `TRITON_CUDACRT_PATH` / `TRITON_CUDART_PATH` 指向任意已有路径跳过下载（`build_helpers.py::download_and_copy` 见 override 就不下）。
- **没有真的 `ptxas`**：`compile()` 在 `make_cubin` 会调它。写一个假 `ptxas` 脚本——对 `--version` 回答 `Cuda compilation tools, release 12.9, V12.9.86`（`NvidiaTool.from_path` 用正则 `release (\d+\.\d+)` 解析），其余情况 `touch` 输出文件——就能把 `ttir → ttgir → llir → ptx` 四级全部跑通，`cubin` 是 0 字节。[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)起所有 dump 都这样来的。AMD 路径连这个都不需要：`hsaco` 由进程内的 LLVM 与 lld 产出。

产物：`python/triton/_C/libtriton.so`（Python 绑定 + 全部 pass）、`build/cmake.<platform>/bin/triton-opt`、`triton-tensor-layout`、`triton-llvm-opt`、`triton-lsp`（编辑器用的 MLIR 语言服务器）、`unittest/**` 下的 gtest 二进制。`make triton-opt`（`ninja -C $(BUILD_DIR) triton-opt`）只重建这一个工具，改一个 pass 之后 20 秒内能用。

### 2. 三层测试

| 层 | 位置 | 跑法 | 需要 GPU | 耗时（macOS arm64，无 GPU） |
|---|---|---|---|---|
| lit（IR 级） | `test/**/*.mlir`（277 个文件） | `lit build/cmake.*/test`；单个：`lit -v build/cmake.*/test/TritonGPU/combine.mlir` | 否 | 9.5 s 全部 |
| C++ 单元测试 | `unittest/` | `build/cmake.*/unittest/Tools/LinearLayout`（72 个）、`unittest/Dialect/TritonGPU/LinearLayoutConversions`（112 个） | 否 | 毫秒 |
| Python 端到端 | `python/test/unit/**` | `pytest -s --tb=short python/test/unit/language/test_core.py::test_dot` | **是**（`TRITON_INTERPRET=1` 时部分不需要） | 分钟到小时 |

Table: Triton 的三层测试

`Makefile` 把它们包成 `make test-lit`、`make test-cpp`、`make test-unit`，`make test-nogpu` = 前两者。lit 的版本要与 LLVM pin 匹配：Homebrew 的 `lit 23` 拒绝 Triton 的 `lit.cfg.py`（`execute_external` 在 LLVM 23 弃用），`pip install 'lit<20'` 即可。

`lit` 做的事：读每个 `.mlir` 开头的 `// RUN:` 行，把 `%s` 换成文件路径、`triton-opt` 换成构建目录里的二进制，起子进程执行，非零退出即失败。`FileCheck` 与 `-verify-diagnostics` 是两种断言方式（[第六章](#六写一个-lit-测试)）。

## 三、看 IR

### 1. 从 Python：`MLIR_ENABLE_DUMP`

```bash title="MLIR_ENABLE_DUMP 抓 IR"
MLIR_ENABLE_DUMP=1 TRITON_ALWAYS_COMPILE=1 python my_kernel.py 2> dump.log
```

拿[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)那个 BF16 `matmul_kernel` 实测：Triton v3.8.0，[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)的 `ASTSource` 写法，`sm_80`，`BLOCK_M=BLOCK_N=128`、`BLOCK_K=32`、`num_warps=4`、`num_stages=3`。`dump.log` 里有 **72 次** `IR Dump Before …`，每个 pass 之前一次。另外还有 2 段 `SoftwarePipeliner internal IR Dump After: LowerLoops / ExpandLoops`，是 Pipeline pass 自己打的中间结果，`grep -c "IR Dump"` 会数成 74。

72 次按顺序去掉重复，就是 `make_ttir` + `make_ttgir` + `make_llir` 的完整 pass 表，共 70 个。多出来的 2 次是 Inliner 内嵌的 canonicalize（`default-pipeline=canonicalize`）：它按 `tt.func` 逐个 dump，这个 kernel 上是 `@matmul_kernel` 两次、被内联的 `tl.zeros` helper 一次，表里只记一次。所以这个数随 kernel 变。`MLIR_ENABLE_DUMP=matmul_kernel` 只 dump 这个 kernel，实测 70 次，helper 那次和 `CanonicalizeLLVMIR` 都不在里面：

| 阶段 | 讲解 | 序号 | pass（按执行顺序） |
|---|---|---|---|
| `make_ttir` | <span style="white-space:nowrap">[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)</span> | <span style="white-space:nowrap">1–9</span> | `InlinerPass` → `CanonicalizerPass` → `TritonRewriteTensorDescriptorToPointer` → `CanonicalizerPass` → `TritonCombineOps` → `TritonReorderBroadcast` → `CSEPass` → `SymbolDCEPass` → `TritonLoopUnroll` |
| `make_ttgir` | [《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)<br/>[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html) | <span style="white-space:nowrap">10–19</span> | `ConvertTritonToTritonGPU` → `TritonGPUCoalesce` → `TritonGPUF32DotTC` → `TritonGPUPlanCTAPass` → `TritonGPURemoveLayoutConversions` → `TritonGPUOptimizeThreadLocality` → `TritonGPUAccelerateMatmul` → `TritonGPURemoveLayoutConversions` → `TritonGPUOptimizeDotOperands` → `CanonicalizerPass` |
| ^^ | <span style="white-space:nowrap">[《软件流水》](/triton-compiler-software-pipelining-hopper-blackwell-gluon.html)</span> | <span style="white-space:nowrap">20–49</span> | `TritonNvidiaGPUOptimizeDescriptorEncodingPass` → `TritonLoopAwareCSE` → `TritonGPUFuseNestedLoops` → `CanonicalizerPass` → `TritonLoopInvariantCodeMotion` → `CanonicalizerPass` → `TritonGPUCombineTensorSelectAndIf` → `NVGPUWarpSpecialization` → `TritonGPUAssignLatencies` → `TritonGPUScheduleLoops` → `TritonGPUPipeline` → `CanonicalizerPass` → `TritonLoopAwareCSE` → `TritonGPUPrefetch` → `TritonGPUOptimizeDotOperands` → `CanonicalizerPass` → `TritonGPUCoalesceAsyncCopy` → `TritonNvidiaGPUOptimizeTMemLayoutsPass` → `TritonNvidiaGPUFuseTMEMLoadReducePass` → `TritonGPURemoveLayoutConversions` → `TritonNvidiaGPUInterleaveTMemPass` → `TritonGPUReduceDataDuplication` → `TritonGPUReorderInstructions` → `TritonLoopAwareCSE` → `SymbolDCEPass` → `TritonGPUFenceInsertion` → `TritonNvidiaGPUMMALoweringPass` → `SCCPPass` → `CSEPass` → `CanonicalizerPass` |
| `make_llir` | <span style="white-space:nowrap">[《TritonGPU 到 LLVM 的下降》](/triton-compiler-lowering-tritongpu-to-llvm.html)</span> | <span style="white-space:nowrap">50–70</span> | `TritonGPUCombineTensorSelectAndIf` → `TritonGPUAllocateWarpGroups` → `SCFToControlFlowPass` → `GluonInline` → `AllocateSharedMemoryNv` → `TritonTensorMemoryAllocationPass` → `TritonNvidiaGPUCheckMatmulTwoCTAPass` → `TritonGPUProxyFenceInsertion` → `TritonNvidiaGPUTMemBarrierInsertionPass` → `ConvertTritonGPUToLLVM` → `InitializeWSClusterBarriers` → `CanonicalizeLLVMIR` → `CSEPass` → `ConvertWarpSpecializeToLLVM` → `ReconcileUnrealizedCastsPass` → `ConvertNVGPUToLLVM` → `CanonicalizerPass` → `CSEPass` → `SymbolDCEPass` → `ConvertNVVMToLLVMPass` → `LLVMDIScope` |

Table: dump.log 里的 70 个 pass（matmul_kernel，sm_80，Triton v3.8.0，72 次 dump 按顺序去重）

`MLIR_DUMP_PATH=<file>` 把这些 dump 写进一个文件而不是混在 stderr（`include/triton/Tools/Sys/Dump.h` 只开一个输出流，所有 pass 的 dump 都在这个文件里）；`MLIR_ENABLE_TIMING=1` 打每个 pass 的耗时；`MLIR_ENABLE_DIAGNOSTICS=warnings,remarks,stacktraces` 让 `emitRemark` 的信息（"MMA version 3 acceleration not applied…"、"Pipelining load that cannot use vectorized copy…"）显示出来——**默认 remark 是静音的**，很多"为什么编译器没做 X"的答案在这里。

### 2. 从 `triton-opt`

拿到某一级的 IR 文件（`TRITON_KERNEL_DUMP=1` 的 `~/.triton/dump/<hash>/*.ttgir`，或 `k.asm["ttgir"]`），用 `triton-opt` 跑任意 pass 子集：

```bash title="用 triton-opt 跑 pass 子集"
triton-opt kernel.ttir --convert-triton-to-tritongpu="target=cuda:80 num-warps=4 threads-per-warp=32 num-ctas=1" -o a.ttgir
triton-opt a.ttgir --tritongpu-coalesce --tritongpu-remove-layout-conversions --mlir-print-ir-after-all 2> steps.log
triton-opt a.ttgir --tritongpu-accelerate-matmul --mlir-print-ir-after-failure   # 只在失败时打印
triton-opt x.ttgir --allocate-shared-memory --convert-triton-gpu-to-llvm=compute-capability=80   # 《TritonGPU 到 LLVM 的下降》里的实验
```

命令行名与 `compiler.py` 里的 `passes.ttgpuir.add_xxx` 一一对应（[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html) §七）。`--mlir-print-op-generic` 看通用形式，`--mlir-print-debuginfo` 看 `loc`，`--mlir-disable-threading` 让崩溃栈可读。`triton-opt --help | rg tritongpu` 列出全部 pass 与选项。

调试构建（`TRITON_BUILD_WITH_CCACHE`、`DEBUG=1 pip install -e .`，或 CMake `-DCMAKE_BUILD_TYPE=Debug`）多出两样：`-debug-only=tritongpu-coalesce`（每个 pass 用 `LDBG(...)` 打的内部日志——`Coalesce.cpp` 打 order、perThread 的每一步，`RemoveLayoutConversions.cpp` 打代价模型的两个数），Python 侧对应 `TRITON_LLVM_DEBUG_ONLY=tritongpu-coalesce`；以及 MLIR 的 `-debug-only=greedy-rewriter`（每条 pattern 的 `notifyMatchFailure` 原因）。发行版 wheel 没有这些。

### 3. 更低的层

| 层 | 开关 / 工具 | 看什么 |
|---|---|---|
| LLVM IR 优化 | `LLVM_IR_ENABLE_DUMP=1`（每个 LLVM pass 之后）；`DISABLE_LLVM_OPT=1` 或 `=flag1,flag2` | `-O3` 改了什么；关掉某个 LLVM 优化排除嫌疑 |
| PTX | `NVPTX_ENABLE_DUMP=1`；`k.asm["ptx"]` | `.reg` 数、`ld.global.v4`、`mma.sync`、`bar.sync` 数 |
| ptxas | `TRITON_DUMP_PTXAS_LOG=1`；`disable_ptxas_opt` / `TRITON_DISABLE_PTXAS_OPT` | 寄存器、spill、`ptxas` 的警告 |
| SASS | `TRITON_KERNEL_DUMP=1` 自动生成 `.sass`（`cuobjdump -sass`）；`nvdisasm` | 最终指令、寄存器编号、`STL / LDL`（spill 的痕迹） |
| AMD | `AMDGCN_ENABLE_DUMP=1`；`k.asm["amdgcn"]` 末尾的 `; NumVgprs / ScratchSize / Occupancy` | 无需加载即知寄存器与 spill |
| layout | `triton-tensor-layout -l "<attr>" -t "tensor<…>"`（`--use-hw-view`） | 任意 layout 的线程 ↔ 元素表（[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)） |
| 性能 | Proton（`proton` 命令，`TRITON_BUILD_PROTON`）、Nsight Compute + `-lineinfo`（默认开）+ `USE_IR_LOC=ttgir` | SASS 行对回 Python / TTGIR 行 |

Table: 更低层的 dump 开关与工具

## 四、定位一个错误

### 1. 二分：从 Python 到 pass

回答核心问题。用户给了 `repro.py`：某个 `(M, N, K)` 下 `matmul_kernel` 的结果与 `torch.matmul` 不符。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 640}}}%%
%% 图：结果不符的二分步骤：固定复现 → 排除 LLVM / ptxas → dump 每级 IR → 用解释器验证 TTIR 语义 → 二分 pass
flowchart TB
    s0["<b>① 固定复现</b><br/>• TRITON_ALWAYS_COMPILE=1、固定输入（seed）、缩到最小形状与 num_warps<br/>• 判断是否与 num_stages / 架构 / dtype 相关（各改一个）"]
    s1["<b>② 排除后端</b><br/>• DISABLE_LLVM_OPT=1 结果对了？→ LLVM 优化的锅（罕见）<br/>◦ 用 LLVM_IR_ENABLE_DUMP 二分 pass<br/>• disable_ptxas_opt 结果对了？→ ptxas 的锅（报 NVIDIA）"]
    s2["<b>③ 拿到每级 IR</b><br/>TRITON_KERNEL_DUMP=1 → ~/.triton/dump/&lt;src.hash&gt;/{ttir,ttgir,llir,ptx}"]
    s3["<b>④ 用解释器验证 TTIR 语义</b><br/>• TRITON_INTERPRET=1 python repro.py<br/>• 解释器直接执行 Python 语义，不经过任何 pass；它也错 → 是用户 kernel 或前端的问题"]
    s4["<b>⑤ 二分 pass</b><br/>• MLIR_ENABLE_DUMP 拿到 72 份 IR<br/>• 取中间某一份 X.ttgir，triton.compile('X.ttgir') 从那里编到底、跑、比对<br/>• 对 → 错误在 X 之后；错 → 在 X 之前<br/>• log2(72) ≈ 6.2，7 轮"]
    s5["<b>⑥ 锁定 pass P</b><br/>P 之前的 IR 对、之后的错。读两份 IR 的 diff，找出 P 改错的那个 op"]
    s6["<b>⑦ 最小化</b><br/>• 删掉 IR 里与该 op 无关的一切（保持 verifier 通过），直到 triton-opt --P 仍复现<br/>• 通常剩 10–30 行"]
    s7["<b>⑧ 固定成 lit 测试</b><br/>RUN 行 + CHECK 期望正确的输出；先确认它在当前代码上失败"]
    s0 --> s1 --> s2 --> s3 --> s4 --> s5 --> s6 --> s7
```

**说明**：

- **`triton.compile("X.ttgir")`**（[《缓存、运行时与 AMD 对照》](/triton-compiler-ptx-cubin-cache-runtime-and-amd.html) §二）：`IRSource` 从该阶段**之后**继续。要能把中间 IR 编到底，IR 必须是某个阶段边界（`ttgir` 边界是 `make_ttgir` 结束）；pass 中间的 IR 不能直接用 `compile()`，但可以先用 `triton-opt` 把剩余的 `make_ttgir` pass 跑完（按 §三.1 的表接着跑），再交给 `compile()`。或者用 **override**：`TRITON_KERNEL_OVERRIDE=1` 加 override 目录里的 `X.ttgir`，`compile()` 在 `ttgir` 阶段用你的文件替换产物——适合"手改一处再跑"。
- **`TRITON_INTERPRET=1`**：`python/triton/runtime/interpreter.py` 用 numpy 逐 op 解释 TTIR 语义（每个 `tl.*` 函数有 numpy 实现），CPU 上跑、可以 `print` 与 `pdb`。它是"编译器错还是 kernel 错"的分界线。
- **崩溃的复现**：pass 崩溃时 MLIR 打印一个 reproducer（含 `{-# external_resources: { mlir_reproducer: { pipeline: "...", ... } } #-}` 元数据）；保存成 `.mlir`，`triton-opt repro.mlir --run-reproducer` 用同样的 pipeline 重跑——Triton 自己的 `AGENTS.md` 把这条写成了给编码代理的规则。
- **verifier 报错**：`error: 'tt.dot' op operand … layout mismatch` 这类错误在 pass 之后的 `-verify-each` 处报出（[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html) §五.2），报错位置就是出错的 pass；`--mlir-print-ir-after-failure` 给出当时的 IR。
- **结果错但不崩**是最难的，二分是唯一可靠的办法；两份 IR 的 diff 里通常只有几个 op 不同——用 `--mlir-print-ir-after-change` 只看改动的 pass 减少噪音。

### 2. 一个例子的量级

[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)的 `convert_layout` 计数（23 → 3 → 7 → 3）就是这个流程的一半：`after_coalesce.ttgir` 逐 pass 跑 `triton-opt`、每一步 `rg -c convert_layout`。若某一步结果错了，`diff` 前后两份 IR、删无关行、写 lit——整个流程在没有 GPU 的机器上可以做到第 ⑦ 步；只有 ④ ⑤ 的"跑、比对"需要 GPU（或用解释器替代 ④）。半小时是熟练之后的量级，第一次做一小时。

## 五、定位一个性能回归

用户报告的另一类问题是变慢：同一个 `matmul_kernel`、同一组 `(M, N, K)`，Triton 从版本 A 升到版本 B 之后变慢了。它和[第四章](#四定位一个错误)的路线对称，难处在判据：「结果对不对」有 `torch.matmul` 当参照，「快不快」只有两次计时，而计时有噪声、要 GPU、还受 autotune 的选择影响。所以要先把变慢确认成一个可复现的数，再把它翻译成 IR 里一个看得见的结构差异；有了这个差异，后面的二分和[第四章](#四定位一个错误)一样，多数步骤不需要 GPU。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 640}}}%%
%% 图：性能回归的定位步骤：确认变慢 → 基线对比 → 归因到 TTGIR 行 → 定位到 pass 与 commit → 固定成 lit 测试
flowchart TB
    p0["<b>① 确认变慢（需要 GPU）</b><br/>• A、B 两个环境，同一块卡、同一组 shape<br/>• TRITON_PRINT_AUTOTUNING=1 看两边选的 config；不同就先固定 config 再比<br/>• do_bench 取中位数与分位数；proton-viewer --diff-profile 比两份 profile"]
    p1["<b>② 基线对比（多数不需要 GPU）</b><br/>• 寄存器、spill、shared memory、num_warps<br/>• 两份 TTGIR 的 diff 与关键 op 计数<br/>• MLIR_ENABLE_DIAGNOSTICS=remarks 看 B 多出的 remark"]
    p2["<b>③ 归因到 TTGIR 行（需要 GPU）</b><br/>• USE_IR_LOC=ttgir 让行号指向 .ttgir 文件<br/>• Proton pcsampling 或 Nsight Compute 的 Source 页<br/>• 停顿集中在哪几行，和②的结构差异对得上"]
    p3["<b>④ 定位到 pass 与 commit（不需要 GPU）</b><br/>• MLIR_ENABLE_DUMP 逐 pass dump 两个版本，找第一个输出不同的 pass<br/>• 把结构差异写成判定脚本，git bisect run 找出 commit"]
    p4["<b>⑤ 固定成 lit 测试</b><br/>lit 断言不了时间，断言结构：CHECK 流水化后的 op"]
    p0 -->|"同一个 config 下仍然慢"| p1
    p1 -->|"找到可疑的结构差异"| p2
    p2 -->|"停顿落在差异所在的行"| p3
    p3 --> p4
```

**说明**：

- ①③ 要 GPU，②④⑤ 在没有 GPU 的机器上用假 `ptxas` 就能做（[「构建」一节](#1-构建)）；寄存器数与 spill 例外，要真的 `ptxas`。
- 第④步的判定条件来自第②步：先找到「B 的 TTGIR 少了什么」，二分才有一个不用计时的判据。

### 1. 确认变慢：固定 config，比中位数

先排除两件不是编译器的事。一是 autotune：`@triton.autotune` 在 A、B 上可能选了不同的 config，`TRITON_PRINT_AUTOTUNING=1` 让它在每次调优后打印耗时和选中的 config（`runtime/autotuner.py` 的 docstring）。两边不同时，把 config 固定成同一个再比；固定之后不慢了，是调优的结果变了，不是编译器。二是计时噪声：用 `triton.testing.do_bench` 的分位数，而不是一次计时。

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

在 A、B 两个 venv 里各跑一次。两边的 p20–p80 区间不重叠，才算确认变慢。要看整个前向里哪些 kernel 变了，用 Proton 各录一份再相减：`proton -n before model.py`、`proton -n after model.py`，然后 `proton-viewer -m time/ns --diff-profile before.hatchet after.hatchet`，每个节点显示 `after - before`（Proton 的 `docs/cli-and-viewer.md`）。

### 2. 基线对比：从便宜的信号往下比

确认之后不急着上 profiler，先比编译产物。下面的信号从上往下越来越细，前面的能解释就不用往后：

| 信号 | 怎么拿 | 要 GPU | 能说明什么 |
|---|---|---|---|
| 寄存器数、spill | `k.n_regs`、`k.n_spills`；或 `TRITON_DUMP_PTXAS_LOG=1` | `n_regs` 要加载到卡上；ptxas 日志只要真的 `ptxas` | 寄存器涨了压低 occupancy，spill 多了出现 local memory 读写 |
| shared memory、warp 数 | `k.metadata.shared`、`k.metadata.num_warps` | 否 | 缓冲数变了，shared 用量跟着变 |
| TTGIR 的结构 | `TRITON_KERNEL_DUMP=1`，两边各一份 `.ttgir`，`diff` 并数关键 op | 否 | 流水化、layout 转换、MMA 版本这些决定都写在 TTGIR 里 |
| remark | `MLIR_ENABLE_DIAGNOSTICS=warnings,remarks` | 否 | pass 放弃某个优化时会说原因 |

Table: 性能回归的基线对比信号

用一个假设的回归说明这一步。A 上这个 `matmul_kernel`（`sm_80`、`num_stages = 3`）的 TTGIR 就是[《软件流水》的「Ampere 上的产物」](/triton-compiler-software-pipelining-hopper-blackwell-gluon.html#三ampere-上的产物)那一份：两个 `ttg.local_alloc` 各是 `memdesc<2x…>` 的双缓冲，`ttg.async_copy_global_to_local` 共 6 个（prologue 4 个、循环体 2 个），循环里 `ttg.async_wait {num = 2}`。假设 B 上 AxisInfo 对 `a_ptrs` 推出的 contiguity 变小了，`LowerLoops` 判定这个 load 不能用 `cp.async`，走了[《软件流水》里 `LowerLoops` 的那个 else 分支](/triton-compiler-software-pipelining-hopper-blackwell-gluon.html#4-lowerloopsload-变成什么)：

```bash title="两个版本的 TTGIR 对比"
for v in A B; do
  echo "$v: $(rg -c 'ttg.async_copy_global_to_local' dump_$v/*/matmul_kernel.ttgir)"
done
MLIR_ENABLE_DIAGNOSTICS=warnings,remarks python bench_matmul.py 2>&1 | rg "Pipelining load"
```

B 上 `async_copy_global_to_local` 的计数从 6 变少，第二条命令打出 `LowerLoops` 的 remark "Pipelining load that cannot use vectorized copy. This will likely lead to pipelining in registers and severe performance degradation."：load 留在寄存器里提前几个迭代发出，寄存器压力上去，`k.n_regs` 也会跟着涨。到这里，「慢了」已经翻译成了「循环里少了 `cp.async`」。

### 3. 归因到 TTGIR：Proton 与 Nsight Compute

第 2 步找到的差异是嫌疑，还要确认时间确实花在那里。Nsight Compute 和 Proton 的 PC 采样都能把停顿归到源码行，默认的源码是 Python。设 `USE_IR_LOC=ttgir`，行号就指向 TTGIR：

![USE_IR_LOC=ttgir 时采样落到 TTGIR 行的路径](/img/in-post/ml-compiler-developer-workbench-ir-loc-attribution.svg)

**说明**：

- `compile()` 每产出一级 IR 就检查 `knobs.compilation.use_ir_loc`，等于 `ttgir` 时对刚产出的模块调用 `create_location_snapshot(缓存里的 .ttgir 路径)`（`python/triton/compiler/compiler.py`），之后的 LLVM IR、PTX、cubin 都继承这些位置。行号信息默认就开着（[「更低的层」一节](#3-更低的层)的表）。
- Proton 的 `pcsampling` 模式用 [CUPTI](# "tip: CUDA Profiling Tools Interface，NVIDIA 驱动提供的性能采集接口，Nsight 系列与 PyTorch profiler 也建在它上面") 的 PC 采样，每个采样带停顿原因；`third_party/proton/csrc/lib/Profiler/Cupti/CuptiPCSampling.cpp` 用 cubin 的行号表把 PC 换成「文件:行@函数」，挂到树上，度量名就是 `num_samples`、`stalled_long_scoreboard`、`stalled_barrier` 这些（`csrc/include/Data/Metric.h`）。
- 两个版本的行号不同，不能逐行相减；比的是停顿集中在哪类 op 上。

```bash title="把采样归到 TTGIR 行"
# Proton：PC 采样，按 TTGIR 行聚合
USE_IR_LOC=ttgir TRITON_ALWAYS_COMPILE=1 proton -n after -b cupti -m pcsampling bench_matmul.py
proton-viewer -m num_samples,stalled_long_scoreboard -i ".*matmul_kernel.*" --print-sorted after.hatchet
# Nsight Compute：Source 页按行显示停顿采样，源码就是 .ttgir
USE_IR_LOC=ttgir TRITON_ALWAYS_COMPILE=1 ncu --set full --import-source yes \
    -k regex:matmul_kernel -c 1 -o after python bench_matmul.py
```

在假设的回归里，B 的采样集中在两条 `tt.load` 所在的行，停顿原因以 `stalled_long_scoreboard` 为主：warp 在等全局内存，A 上这段等待被 `cp.async` 的多缓冲藏在了前面迭代的计算后面。停顿落在第 2 步发现的差异上，嫌疑成立；如果落在别处（比如 `convert_layout` 的 shared memory 读写），回到第 2 步换一个差异。

### 4. 定位到 pass 与 commit

**哪个 pass**：两个版本各跑一次 `MLIR_ENABLE_DUMP=matmul_kernel MLIR_DUMP_PATH=dump_A.log`（B 同理），每个文件里是每个 pass 之前的一份 IR；按 `IR Dump Before <pass>` 切成段，两边从头逐段比，第一段不同的 IR 之前跑的那个 pass 就是改变决定的地方。两个版本的 pass 表可能不同（新增、删除、改名），对齐时按 pass 名，不按序号。这一步找到的是「在哪里改的」，不一定是「为什么」：在假设的回归里，第一个出现差异的是 `TritonGPUPipeline`，但它是按 AxisInfo 给的 contiguity 做的决定，原因可能在 AxisInfo（分析结果不进 IR，要看 `TRITON_LLVM_DEBUG_ONLY=axis-info` 的日志或 `test-print-alignment` 的 remark，见[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)）。

**哪个 commit**：第 2 步的结构差异可以写成一个不计时、不需要 GPU 的判定，交给 `git bisect run`：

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

`compile_matmul.py` 用[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)的 `ASTSource` 写法、`target=GPUTarget("cuda", 80, 32)` 编译同一个 kernel，配合假 `ptxas` 在没有 GPU 的机器上就能跑到 TTGIR。$$n$$ 个 commit 要 $$\lceil \log_2 n \rceil$$ 轮，每轮的成本是一次增量重建；判定脚本只依赖 TTGIR，结果是确定的，不会被计时噪声带偏。

### 5. 固定成 lit 测试

lit 测试断言不了时间，能断言的是结构。把出问题的 load 缩成最小的输入 IR（[第六章](#六写一个-lit-测试)的最小化原则），对 `TritonGPUPipeline` 写 `CHECK`：循环前有两次 `ttg.async_copy_global_to_local`、循环体里有一次。`test/TritonGPU/loop-pipeline.mlir` 就是这样写的：它的第一个用例 `@matmul_loop` 用 `CHECK` 钉住 `scf.for` 之前 A、B 各两次 `ttg.async_copy_global_to_local`，以及循环体里各一次。这条测试守住的是「这个 load 被流水化了」，性能本身仍要靠第 1 步的 benchmark 在 GPU 上复核。

## 六、写一个 lit 测试

### 1. 两种断言

**`FileCheck`**：跑 pass、把输出喂给 `FileCheck`，按 `CHECK` 行匹配：

```mlir title="FileCheck 测试"
// RUN: triton-opt %s -tritongpu-remove-layout-conversions | FileCheck %s
#layout0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#layout1 = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: @range
tt.func @range() -> tensor<1024xi32, #layout1> {
  %0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #layout0>
  %1 = ttg.convert_layout %0 : tensor<1024xi32, #layout0> -> tensor<1024xi32, #layout1>
  // CHECK-NOT: ttg.convert_layout
  // CHECK: tt.return %0 : tensor<1024xi32, #blocked
  tt.return %1: tensor<1024xi32, #layout1>
}
}
```

`CHECK-LABEL` 锚定函数、`CHECK` 顺序匹配、`CHECK-NOT` 断言两个 `CHECK` 之间不出现、`CHECK-NEXT` 紧邻下一行、`CHECK-DAG` 无序、`CHECK: %[[A:.+]] = …` 捕获 SSA 名再 `%[[A]]` 引用（`combine.mlir` 里的 `@remat`）、`CHECK-SAME` 同一行继续。输出里的属性别名是 `#blocked`、`#blocked1`……（打印器分配的），源文件里的 `#layout1` 不会出现在输出里——所以 `CHECK` 写 `#blocked`，或用 `// CHECK: [[$L:#.*]] = #ttg.blocked<{sizePerThread = [4]…` 先捕获别名。

**`-verify-diagnostics` + `expected-remark`**：pass 通过 `emitRemark` 报告分析结果，测试声明期望的 remark，MLIR 逐条核对——多一条、少一条、内容不同都失败。AxisInfo 的 `test-alignment.mlir` 全用它：

{% raw %}
```mlir title="expected-remark 测试"
// RUN: triton-opt %s -split-input-file -test-print-alignment -verify-diagnostics -o /dev/null
module {
  tt.func @splat_plus_range(%pid: i32 {tt.divisibility = 16 : i32}) {
    // expected-remark @below {{contiguity = [1], divisibility = [1024], constancy = [1], constant_value = 1024}}
    %c1024 = arith.constant 1024 : i32
    // expected-remark @below {{contiguity = [1], divisibility = [16384], constancy = [1], constant_value = <none>}}
    %0 = arith.muli %pid, %c1024 : i32
    // expected-remark @below {{contiguity = [1024], divisibility = [1073741824], constancy = [1], constant_value = <none>}}
    %1 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    // expected-remark @below {{contiguity = [1], divisibility = [16384], constancy = [1024], constant_value = <none>}}
    %2 = tt.splat %0 : i32 -> tensor<1024xi32>
    // expected-remark @below {{contiguity = [1024], divisibility = [1024], constancy = [1], constant_value = <none>}}
    %3 = arith.addi %2, %1 : tensor<1024xi32>
    tt.return
  }
}
```
{% endraw %}

这 16 行就是[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)核心问题的可执行版本。写它时漏掉了 `%c1024` 那条 remark，`triton-opt` 报 `error: unexpected remark: %c1024_i32 = arith.constant 1024 : i32 => …`——**测试框架逼你把每个值的分析结果都写出来**，这正是它作为文档的价值。把 `divisibility = [1024]` 故意改成 `[512]`，报 `expected remark "…" was not produced` 加一条 `unexpected remark`——两个方向都会抓。

> [!NOTE] Java 经验参照：这是快照测试，但断言的是你关心的那几行
> lit 加 FileCheck 的形状，Java 工程师在快照 / approval 测试里见过：跑一遍、把输出和一份期望文本比对。差别在**断言的粒度**。快照测试通常比对全文，于是有个人尽皆知的毛病——改一个无关的字段，几十个快照一起变红，久而久之大家条件反射地「重新录制」，测试就失去了意义。
> `CHECK` 系列把这件事从工具层解决了：`CHECK-LABEL` 锚定作用域、`CHECK` 只要求按顺序出现（中间多少行都行）、`CHECK-NOT` 断言两点之间不出现某物、`CHECK-DAG` 允许乱序、`%[[A:.+]]` 捕获一个你并不关心具体值的 SSA 名。写出来的测试只钉住这个 pass 真正负责的那几点，别的 pass 改了输出也不会连带红一片。写 lit 测试时值得先问一句：这一条 `CHECK` 钉的是不是这个 pass 的职责？

### 2. 最小化原则

Triton 的 PR 模板要求 lit 测试遵守 MLIR 的 [FileCheck best practices](https://mlir.llvm.org/getting_started/TestingGuide/#filecheck-best-practices)，特别是 "tests should be minimal"，并明说 "Usually running Python code and using the instructions it generates is not minimal"。从 dump 出来的几百行 TTGIR 缩到 20 行的手法：

1. 只保留出错 pass 的**输入**层级的 IR（不是 TTIR 从头编）；
2. 删掉与目标 op 无数据依赖的所有 op（用 `-symbol-dce`、`-canonicalize` 自动删死代码，再手删）；
3. 把 load 出来的值换成函数参数（`tt.func @f(%a: tensor<…, #layout>)`——`RemoveLayoutConversions` 把函数参数当锚点正是为了方便写测试，[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html) §二.2）；
4. 把 shape 缩到能复现的最小 2 的幂；`num_warps` 缩到 1 或 2；
5. `-split-input-file` + `// -----` 分隔符让一个文件放多个独立用例，共享 `#layout` 定义要在每段里重写。

一个好的 lit 测试同时是**规格**：读 `combine.mlir` 的 60 个用例比读 `RemoveLayoutConversions.cpp` 更快知道它承诺做什么、不做什么。

## 七、改编译器

### 1. 加一个 pass 的清单

[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html) §七 的链，反过来就是操作步骤：

| 步 | 文件 | 内容 |
|---|---|---|
| 1 | `include/triton/Dialect/TritonGPU/Transforms/Passes.td` | `def TritonGPUMyPass : Pass<"tritongpu-my-pass", "mlir::ModuleOp"> { summary; description; dependentDialects; options }` |
| 2 | `lib/Dialect/TritonGPU/Transforms/MyPass.cpp` | `#define GEN_PASS_DEF_TRITONGPUMYPASS` + `#include "…/Passes.h.inc"`；`struct MyPass : impl::TritonGPUMyPassBase<MyPass> { void runOnOperation() override; }` |
| 3 | 同目录 `CMakeLists.txt` | 把 `.cpp` 加进 `add_triton_library(TritonGPUTransforms …)` |
| 4 | `python/src/passes.cc` | `ADD_PASS_WRAPPER_0("add_my_pass", createTritonGPUMyPass)`（带选项用 `_1` / `_2`） |
| 5 | `third_party/nvidia/backend/compiler.py`（与 `amd`） | 在 `make_ttgir` 合适的位置 `passes.ttgpuir.add_my_pass(pm)` |
| 6 | `test/TritonGPU/my-pass.mlir` | lit 测试：`// RUN: triton-opt %s -tritongpu-my-pass \| FileCheck %s` |
| 7 | — | `make triton-opt && lit -v build/…/test/TritonGPU/my-pass.mlir`；再 `make` 全量、跑相关 pytest |

Table: 加一个 pass 的清单

`triton-opt` 通过 `registerTritonGPUPasses()`（`bin/RegisterTritonDialects.h`）自动认识新 pass——`Passes.td` 生成的 `registerXxx` 被它调用，不用改 `triton-opt.cpp`。开发期不想每次全量 `make`：把 pass 编成插件（[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html) §三.5），`triton-opt --load-pass-plugin`（`test/Plugins/` 有例子）。

### 2. 加一条 pattern

改写类的小改动多数不需要新 pass，而是往已有 pass 的 pattern 集里加一条（`Combine.cpp` 的 `populate…Patterns`、`ConvertLayoutOp::getCanonicalizationPatterns`）。纪律：所有修改经 `rewriter`（[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html) §三.1）；先 `notifyMatchFailure` 排除不匹配的情况再改写；为每个分支写 lit 用例（匹配的、不匹配的各一个，`CHECK-NOT` 断言不匹配时没动）。`-debug-only=greedy-rewriter`（调试构建）看你的 pattern 为什么没命中。

### 3. 改 layout 相关代码

[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)的 Linear Layout 与[《TritonGPU 到 LLVM 的下降》](/triton-compiler-lowering-tritongpu-to-llvm.html)的 lowering 是最容易改错又最难用 lit 测出的地方——lit 只能断言 IR 文本，不能断言"这个 layout 转换生成的代码语义正确"。三层验证：

1. **C++ 单元测试**：`unittest/Tools/LinearLayoutTest.cpp`（65 个 `TEST_F`：`compose`、`invertAndCompose`、`quotient`、`reshape`……直接构造基向量表断言结果）与 `unittest/Dialect/TritonGPU/LinearLayoutConversionsTest.cpp`（112 个：每种 `#blocked` / `#mma` / `#dot_op` / shared 参数组合 → 期望的基向量表）。新 layout 或改转换函数，先在这里加用例——毫秒级、无 GPU。
2. **`triton-tensor-layout`** 肉眼核对小 shape 的线程表。
3. **Python 端到端**：`python/test/unit/language/test_core.py` 的 `test_convert2d` 等参数化用例（几百种 layout 对），需要 GPU；`TRITON_INTERPRET=1` 对 layout 无效（解释器没有 layout）。

### 4. 改前端

`code_generator.py` / `semantic.py` 的改动用 `python/test/unit/language/` 的 pytest；TTIR 级的行为可以用 `triton.compile` 在无 GPU 机器上拿 `k.asm["ttir"]` 断言（`test_filecheck.py` 提供了在 pytest 里跑 FileCheck 的 helper——用 Python 生成 IR 再用 `CHECK` 断言，适合前端）。

## 八、读别人的改动

### 1. Triton PR 的解剖

一个典型的编译器 PR（以 layout 或 pipeline 改动为例）由四部分组成，读的顺序建议倒过来：

1. **lit 测试的 diff**（`test/**/*.mlir`）：新增或改变的 `CHECK` 行**就是行为变化的精确陈述**——先读它，知道"改动前输出 A、改动后输出 B"。
2. **`Passes.td` / `*.td` 的 diff**：有没有新 op、新属性、新选项——接口变化。
3. **C++ 的 diff**：实现。有了 1 和 2，这部分是"怎么做到的"而不是"做了什么"。
4. **`compiler.py` 的 diff**：pass 顺序变了没有——顺序改动的影响面最大（[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)的两次 `RemoveLayoutConversions` 夹着 `AccelerateMatmul` 就是顺序敏感的例子）。

PR 描述按模板要求写"为什么"（链接到 cbea.ms 的 commit 规范），并声明测试层级（`/test`、`/unittest`、`/python/test` 三选一或说明为何不需要）。`CODEOWNERS` 把 `lib/Dialect/TritonGPU/Transforms/Pipeliner/`、`third_party/nvidia/`、`third_party/amd/`、`python/triton/experimental/gluon/` 等目录分给不同维护者——看一个 PR 由谁 review 就知道它属于哪个子系统。`CONTRIBUTING.md` 的设计原则一句话："functional bug fixes … with minimized unit tests" 总是接受；性能改动要看"usefulness 与 complexity 的权衡"；"design changes that neither fix known functional nor performance issues are automatically considered controversial"。

### 2. 跟上游 LLVM

Triton 每隔几周把 `cmake/llvm-info.json` 的 `llvm_hash` 推进到 LLVM main 的新 commit（"LLVM bump" PR）。这类 PR 的 diff 几乎全是 API 适配：MLIR 的 builder 签名（`rewriter.create<Op>` → `Op::create(rewriter, …)`，3.8 已完成这次迁移）、属性从 `!nvvm.annotations` 迁到函数属性、`ConversionPatternRewriter` 的行为变化。读它们是了解 MLIR API 演化最直接的途径；自己改 Triton 时以当前 pin 的 API 为准（`~/.triton/llvm/llvm-<hash>/include/mlir/`），不要看 Homebrew 版 LLVM 的头文件——两者可能差几个月。[《LLVM》](/llvm-the-shared-backend-and-nvptx.html) §三.3 提到的"3.8 release only" hack（关掉 `slp-copyable-elements`）就是 pin 与 `ptxas` 之间不同步的补丁，下一个 bump 会删掉。

## 九、本文小结

1. Triton 编译器可在 macOS 上构建；预编译 LLVM 自动下载；NVIDIA 工具下载可用 `TRITON_*_PATH` 跳过，假 `ptxas` 让 `compile()` 跑到 PTX；AMD 路径无需任何外部工具。`make triton-opt` 增量 20 秒。
2. 三层测试：lit（277 个文件、9.5 秒、无 GPU）、gtest（LinearLayout 72 + 转换 112、毫秒）、pytest（GPU，解释器可替代部分）。lit 版本需 < 20。
3. 看 IR：`MLIR_ENABLE_DUMP` 每 pass 一份（sm_80 的 matmul_kernel 72 份、70 个 pass，完整 pass 表在此）、`MLIR_ENABLE_DIAGNOSTICS` 打开被静音的 remark；`triton-opt` 任意 pass 子集 + `--mlir-print-ir-after-all/-failure/-change`；调试构建的 `-debug-only`；LLVM / PTX / ptxas / SASS / AMD 各有开关。
4. 定位错误：固定复现 → 排除 LLVM / ptxas → dump 每级 IR → 解释器判定编译器还是 kernel → 用 `triton.compile("X.ttgir")` 或 override 二分 72 份 IR（7 轮）→ 锁定 pass、diff → 最小化 → 写 lit 并确认先失败。崩溃用 `--run-reproducer`。
5. 定位性能回归：`TRITON_PRINT_AUTOTUNING=1` 排除 config 变化、`do_bench` 分位数确认变慢 → 比寄存器 / spill / shared、两份 TTGIR 的关键 op 计数与 remark → `USE_IR_LOC=ttgir` 下用 Proton `pcsampling` 或 Nsight Compute 把停顿归到 TTGIR 行 → `MLIR_ENABLE_DUMP` 逐 pass 对比找第一个不同的 pass、把结构差异写成判定脚本 `git bisect run` → lit 断言结构，性能仍在 GPU 上复核。
6. lit 的两种断言：`FileCheck`（`CHECK` / `-LABEL` / `-NOT` / `-NEXT` / `-DAG` / 捕获）与 `-verify-diagnostics` + `expected-remark`（AxisInfo 用；逼你写全每个值）。最小化：从出错 pass 的输入层级起、删无关 op、load 换函数参数、缩 shape、`-split-input-file`。
7. 加 pass 七步（`Passes.td` → `.cpp` → CMake → `passes.cc` → `compiler.py` → lit → 全量测试）；加 pattern 守 rewriter 纪律、正反用例；layout 改动先过 C++ 单元测试再肉眼核 `triton-tensor-layout`，端到端需 GPU。
8. 读 PR 倒序：lit diff（行为）→ `.td`（接口）→ C++（实现）→ `compiler.py`（顺序）；CODEOWNERS 定子系统；LLVM bump PR 是学 MLIR API 演化的材料，以 pin 的头文件为准。

系列总结与通关自测：把十三篇的每一站压成一张表——每一站的输入 IR、输出 IR、关键分析、可观察的开关；重答总纲提出的十四个问题；然后是一套跨篇的综合题：给一段 Triton kernel 与它的 TTGIR / PTX，指出每一个编译决定是哪个 pass 凭什么信息做的。

## 十、自测

1. `MLIR_ENABLE_DUMP=1` 对一个 Gluon kernel 会 dump 多少个 pass？为什么比 `tl` kernel 少得多？

   <details markdown="1"><summary>答案</summary>
   `make_ttir` 不存在（Gluon 直接生成 TTGIR）；`ttgir` 阶段走 `gluon_to_ttgir`，只有 inliner、canonicalizer、`infer_coalesced_encodings`、`resolve_auto_encodings`、`combine_tensor_select_and_if` 等几个不做 layout 优化的 pass（[《软件流水》](/triton-compiler-software-pipelining-hopper-blackwell-gluon.html) §七.3）；`make_llir` 与 `tl` 相同（约 20 个）。总数约 25–30，而 `tl` 的 matmul kernel 是 70 个 pass（72 次 dump）。少的正是 Coalesce、RemoveLayoutConversions、AccelerateMatmul、Pipeline、WarpSpecialization 等全部自动决策 pass。
   </details>

2. 你手改了 dump 出来的 `X.ttgir`（删掉一个 `convert_layout`、把两端 layout 改成一致），想验证性能。用哪条路径最快把它跑起来？会在哪一步被拒绝？

   <details markdown="1"><summary>答案</summary>
   `TRITON_KERNEL_OVERRIDE=1`，把文件放到 `~/.triton/override/<src.hash>/<kernel>.ttgir`（目录名用 `TRITON_KERNEL_DUMP` 时的同名目录），再跑原来的 Python 脚本——`compile()` 在 `ttgir` 阶段用你的文件替换产物，后续 `make_llir` 起照常，launcher 与调用代码不变。可能被拒绝的地方：`parse()` 时 verifier（layout 不一致、类型不匹配——比如你改了 load 的 layout 但没改它的 ptr 操作数）；`make_llir` 里的 `AllocateSharedMemory` / `Membar` 不会拒绝，但删掉必要的 `convert_layout` 会让 `TritonGPUToLLVM` 的某个 pattern 报 "failed to legalize"（例如 `dot` 操作数不是 `#dot_op`）。注意缓存 key 不含 override 目录的内容——改了文件要 `TRITON_ALWAYS_COMPILE=1`。
   </details>

3. 一条你新加的 canonicalization pattern 在 lit 测试里不触发，但你确信形状匹配。列出三个最可能的原因与各自的排查手段。

   <details markdown="1"><summary>答案</summary>
   (1) pattern 没注册进该 pass 的 `RewritePatternSet`（或注册到了另一个 op 的 `getCanonicalizationPatterns`）——在 `matchAndRewrite` 开头加 `LDBG` / `llvm::errs()` 看是否被调用。(2) 匹配条件比想象的严：`matchPattern(…, m_Constant())` 对 `arith.constant dense<…>` 的张量常量与标量常量行为不同、`getDefiningOp<T>()` 遇到中间的 `convert_layout` 返回空（[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html) §六.2 的 `addptr` 隔着 `broadcast` 就是此类）——调试构建 `-debug-only=greedy-rewriter` 看 `notifyMatchFailure` 的原因。(3) 另一条 benefit 更高的 pattern 先改写了同一个 op（或 `fold` 先动了手），你的 pattern 看到的已经不是原形状——`--mlir-print-ir-after-all` 与 `-debug-only=greedy-rewriter` 的顺序日志。
   </details>

4. 为什么 AxisInfo 的测试用 `-verify-diagnostics` + `expected-remark` 而不是 FileCheck？这种方式的代价是什么？

   <details markdown="1"><summary>答案</summary>
   AxisInfo 是分析而不是变换，pass 不改 IR，FileCheck 没有"输出"可匹配；`test-print-alignment` 用 `emitRemark` 把每个值的格元素挂到 op 的位置上，`-verify-diagnostics` 逐条核对期望——断言的粒度正好是"每个值的分析结果"，且多出的 remark 也报错，防止分析悄悄扩大范围。代价：每个有结果的 op 都必须写期望（哪怕是常量），测试冗长；期望字串是完整的四元组文本，分析的打印格式一变全部测试要改；无法用正则或部分匹配。
   </details>

5. 你要给 Triton 加一个新的分布式 layout（比如某个新硬件的 MMA 输出布局）。按本系列的知识，列出必须改动的文件与必须补的测试。

   <details markdown="1"><summary>答案</summary>
   文件：`TritonGPUAttrDefs.td`（`AttrDef`，参数、`mnemonic`、`DistributedEncoding` 基类、`genVerifyDecl`）；`lib/Dialect/TritonGPU/IR/Dialect.cpp`（`verify`、parse / print、`DistributedEncodingTrait` 的接口方法）；`LinearLayoutConversions.cpp`（`toLinearLayout`——最核心的一处，之后转换代价判定、`emitIndices`、`reduce` 三级、`convert_layout` 三条路全自动可用）；`AccelerateMatmul.cpp` 或对应 pass 让某个 op 选到这个 layout；若有专用指令则 `TritonGPUToLLVM` 里加 lowering pattern（`DotOpToLLVM/`）；`python/src/ir.cc` 若要从 Python / Gluon 构造它则加绑定，Gluon 的 `_layouts.py` 加类。测试：`LinearLayoutConversionsTest.cpp` 加基向量表用例（无 GPU、最先写）；`test/TritonGPU/` 加该 layout 出现的 lit（`accelerate-matmul.mlir` 风格）；`test/Conversion/` 加 lowering 的 lit；`triton-tensor-layout` 核对；最后 `test_core.py` 的 `convert2d` 参数化加入它，GPU 上跑。
   </details>

6. 升级 Triton 之后一个 matmul kernel 变慢了，`TRITON_PRINT_AUTOTUNING=1` 显示两个版本选的 config 相同。怎样在没有 GPU 的机器上找出引入回归的 commit？前提是什么？

   <details markdown="1"><summary>答案</summary>
   前提是先把「变慢」翻译成一个不计时的结构差异：在 GPU 上确认变慢后，对比两个版本的 TTGIR（例如 B 的 `ttg.async_copy_global_to_local` 从 6 个变少，并出现 "Pipelining load that cannot use vectorized copy" 的 remark），最好再用 `USE_IR_LOC=ttgir` 的 PC 采样确认停顿就落在这几行。然后写一个判定脚本：`make all` 增量重建（失败退出 125 跳过），用假 `ptxas` 编到 TTGIR，数 `async_copy_global_to_local`，够数退出 0、否则 1；`git bisect start <坏> <好>` + `git bisect run ./pipelined.sh`，$$n$$ 个 commit 约 $$\lceil \log_2 n \rceil$$ 轮。判定只看 IR，结果确定，不受计时噪声影响；找到 commit 后性能仍要在 GPU 上复核。
   </details>

[^q0]: 八步，前七步不需要 GPU 也能做大半。① 固定复现（`TRITON_ALWAYS_COMPILE=1`、固定输入、缩形状），改 `num_stages` / dtype / `num_warps` 各一次看是否相关。② 排除后端：`DISABLE_LLVM_OPT=1` 或 `disable_ptxas_opt` 让结果变对则不是 Triton 的 pass。③ `TRITON_KERNEL_DUMP=1` 拿每级 IR。④ `TRITON_INTERPRET=1` 跑解释器——它绕过全部 pass，也错就是 kernel / 前端问题。⑤ `MLIR_ENABLE_DUMP=1` 拿 72 份逐 pass 的 IR，取中点 X：用 `triton-opt` 把 `make_ttgir` 剩余 pass 跑完（或直接是阶段边界）后 `triton.compile("X.ttgir")` 编到底跑一次比对，对则错误在 X 之后、错则在之前，约 7 轮锁定 pass P。⑥ diff P 前后的 IR 找出改错的 op。⑦ 最小化：只保留 P 的输入层级 IR，删无数据依赖的 op、load 换成带 layout 的函数参数、缩 shape 与 `num_warps`，直到 `triton-opt --P` 仍复现且 verifier 通过，通常 10–30 行。⑧ 写 lit：`// RUN: triton-opt %s -P | FileCheck %s`，`CHECK` 写**正确**的期望，确认在当前代码上失败、修复后通过；分析类错误用 `-verify-diagnostics` + `expected-remark`。崩溃类错误另有捷径：保存 MLIR 打印的 reproducer，`triton-opt repro.mlir --run-reproducer`。详见[第四章](#四定位一个错误)与[第六章](#六写一个-lit-测试)。
