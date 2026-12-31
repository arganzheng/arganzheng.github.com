---
layout: post
series: ml-compilers
title: "ML 编译器内部（04）：MLIR（下）——怎样改一份 IR"
subtitle: "MLIR II: How an IR Gets Rewritten"
tags: [Compiler, MLIR, LLVM, Triton, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-20 12:00:00
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 LLVM 23.1.1（含 MLIR，2026-09-08）、Triton v3.8.0（2026-08-28）发布于本文日期之后。

[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)讲了一份 IR 由什么组成：一切都是 Operation，layout 写在张量类型的 encoding 槽位里，而类型不可变。这留下一个问题：要给 `tt.load` 加上 layout，就得换掉它结果的类型，还要照顾所有使用它的 op，这件事由谁来做？

本篇讲怎样改 IR。**pass** 是变换的容器，里面有三种写法：手写遍历；**pattern rewrite**，匹配一小块再改写，值的类型不变；**dialect conversion**，一批 op 的类型或方言一起换。读一个 Triton pass，先看它用的是哪一种。

贯穿本文的核心问题是：

> **`ConvertTritonToTritonGPU` 要把没有 layout 的 `tensor<128x32xbf16>` 全部变成带 layout 的 `tensor<128x32xbf16, #blocked1>`，过程中几乎每个 Op 的操作数和结果类型都要换。这为什么用 Dialect Conversion，而不用 greedy pattern rewrite？[^q0] TypeConverter 在其中做什么？[^q1]**

## 一、总览

本文按**同一处改写，写法一步步换**组织：把 `sum` 里的乘 2 换成左移 1 位，先手写遍历，再写成 pattern；到了值的类型也要变时，这两种都不够用，再换 dialect conversion。三种写法讲完，把它们放进一条完整的下降和 Triton 的流水线。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：pass 里改 IR 有三种写法，从手写遍历到 pattern 再到 dialect conversion，然后放进一条完整的下降和 Triton 的流水线
flowchart TB
    subgraph GM["改 IR 的三种写法：只改一处用前两种，类型要一起换用第三种（第二至四章）"]
        direction TB
        C2["<b>Pass 与手写遍历（第二章）</b><br/>• pass 是容器：对一个 Op 跑一段改 IR 的代码<br/>• 手写遍历：走一遍 sum，把乘 2 换成左移 1 位<br/>• PassManager 按 Op 嵌套，analysis 默认用完就失效"]
        C3["<b>Pattern Rewrite（第三章）</b><br/>• 同一处改写只写匹配和替换<br/>• 反复扫、折叠、删死代码由 greedy driver 做<br/>• canonicalize 就是一大组 pattern 加 fold"]
        C4["<b>Dialect Conversion（第四章）</b><br/>• 给 tt.load 加 layout，指针、tt.dot、scf.for 都要跟着换<br/>• 谁要改、换成什么类型、怎样重建，各写一份声明<br/>• 类型对不上处自动插转换，旧 op 最后才删"]
        C2 -->|"重新检查、清理死代码每次都要自己写"| C3
        C3 -->|"pattern 不换值的类型，layout 却写在类型里"| C4
    end
    subgraph GU["放进真实的流水线：改写、分析、注册各走一遍（第五至七章）"]
        direction TB
        C5["<b>一条完整的下降（第五章）</b><br/>• linalg.matmul 到循环，到 llvm 方言，到能运行<br/>• 只转一半时，能看见 unrealized_conversion_cast<br/>• 4×8 的 1 乘 8×4 的 2，每个元素得 16"]
        C6["<b>数据流分析框架（第六章）</b><br/>• 只算事实，不改 IR<br/>• 两个分支都是 12，汇合后还是 12，改成 13 就不再是常量<br/>• AxisInfo 只写传递规则，其余由框架做"]
        C7["<b>Triton 的一个 pass 从哪里来（第七章）</b><br/>• Passes.td 声明，生成基类和工厂函数<br/>• 一行宏绑到 Python，compiler.py 里调用<br/>• 命令行名和 Python 名不总是对得上"]
        C5 -->|"改写之前，往往要先算出哪些事实成立"| C6
        C6 -->|"分析和改写都写好了，怎样排进 Triton"| C7
    end
    C4 -->|"三种写法放进同一条下降"| C5
    classDef gm fill:#e3f2fd,stroke:#1565c0,color:#222;
    classDef gu fill:#fff3e0,stroke:#ef6c00,color:#222;
    class C2,C3,C4 gm;
    class C5,C6,C7 gu;
```

**说明**：

- **Pass 与手写遍历**：先把一个最短的 pass 跑起来，再看 PassManager 怎样组织一串 pass（[第二章](#二pass-与手写遍历)）。
- **Pattern Rewrite**：同一处改写交给 greedy driver，看它多做了哪些事，又做不了什么（[第三章](#三pattern-rewrite)）。
- **Dialect Conversion**：跟着 matmul 循环里的一条 `tt.load`，看加一个 layout 会牵动多少 op，框架怎样分工；核心问题的两问都在这一章回答（[第四章](#四dialect-conversion)）。
- **一条完整的下降**：从 `linalg.matmul` 一直到打印出结果，中途停一次，看只转了一半的 IR（[第五章](#五一条完整的下降)）。
- **数据流分析框架**：它不改 IR，但很多变换要先用它算出事实，[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)就建在它上面（[第六章](#六数据流分析框架)）。
- **Triton 的一个 pass 从哪里来**：从 `Passes.td` 的声明到 `compiler.py` 里的一行（[第七章](#七triton-的一个-pass-从哪里来)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | Pass 与手写遍历 | 一个 pass 的骨架<br/>手写 `walk`<br/>用插件跑起来<br/>嵌套的 PassManager<br/>analysis 的缓存与失效<br/>instrumentation |
| 三 | Pattern Rewrite | 匹配与替换<br/>greedy driver 的一轮与停止条件<br/>`fold` 与 pattern<br/>canonicalize<br/>DRR 与 PDLL |
| 四 | Dialect Conversion | 换一个类型牵动多少 op<br/>`ConversionTarget`<br/>`TypeConverter`<br/>`ConversionPattern` 与 adaptor<br/>driver 的次序、插桥与回滚<br/>K 循环从头走一遍 |
| 五 | 一条完整的下降 | `linalg.matmul` → `scf`<br/>只转一半：`unrealized_conversion_cast`<br/>→ `llvm` 方言 → LLVM IR → 运行 |
| 六 | 数据流分析框架 | `DataFlowSolver` 与 `Lattice`<br/>`--sccp` 实例<br/>AxisInfo 怎样接进来 |
| 七 | Triton 的一个 pass 从哪里来 | `Passes.td` → 生成的基类 → Python 绑定 → `compiler.py`<br/>命令行名与 Python 名对照 |
| 八 | 本文小结 | 本篇要点<br/>两篇合起来 |
| 九 | 自测 | 5 道题 |

Table: 本文的章节安排

MLIR 的例子在 Linux CPU 机器上用 LLVM 23.1.1 的 `mlir-opt`、`mlir-translate`、`mlir-runner` 跑；Triton 的 IR 用 v3.8.0 编译 `[128, 128, 32]` 的 matmul 得到，目标 `cuda:80`，4 个 warp。

## 二、Pass 与手写遍历

### 1. 一个 pass 是什么

```cpp title="一个 pass 的骨架"
struct MulToShiftPass : public PassWrapper<MulToShiftPass, OperationPass<>> {
  StringRef getArgument() const final { return "toy-mul-to-shift"; }      // 命令行名字
  StringRef getDescription() const final { return "..."; }
  void getDependentDialects(DialectRegistry &registry) const override {   // 会生成哪些方言的 op
    registry.insert<arith::ArithDialect>();
  }
  void runOnOperation() override {                                         // 主体
    Operation *op = getOperation();     // 作用对象
    ...
  }
};
```

- **`OperationPass<T>` 决定作用在哪种 op 上**：`OperationPass<ModuleOp>` 对整个模块跑一次，`OperationPass<func::FuncOp>` 对每个函数跑一次，`OperationPass<>` 不指定，可以挂在任何 op 上。Triton 的 pass 几乎都写成 `Pass<"…", "mlir::ModuleOp">`，自己再 `walk` 到 `tt.func`，因为很多分析（如 `ModuleAxisInfoAnalysis`）是模块级的。
- **`runOnOperation()` 是主体**。里面怎么改 IR，框架不管，下面三章讲的就是它的三种写法。
- **`getDependentDialects` 声明会用到哪些方言**。要建某个方言的 op，这个方言必须先加载进 `MLIRContext`；而 pass 可能在多个线程上同时跑，跑的过程中不能再加载，所以要提前说。漏写时，建 op 会报 ``Building op `X` but it isn't known in this MLIRContext: the dialect may not be loaded…``；如果 pass 在多线程执行中自己去加载，带断言的构建会拦下来，说不能在多线程的上下文里加载方言。

### 2. 手写遍历

例子是上篇的 `sum`，它把数组每个元素乘 2 再累加。乘 2 可以换成左移 1 位：

```mlir title="要改的一处"
%2 = arith.muli %1, %c2_i32 : i32      // 改写前：× 2
%2 = arith.shli %1, %c1_i32 : i32      // 改写后：<< 1
```

最直接的写法是把函数走一遍，见到一个改一个：

```cpp title="手写遍历版的 runOnOperation"
void runOnOperation() override {
  IRRewriter rewriter(&getContext());
  getOperation()->walk([&](arith::MulIOp op) {                       // ① 走一遍所有 muli
    APInt c;
    if (!isa<IntegerType>(op.getType()) ||
        !matchPattern(op.getRhs(), m_ConstantInt(&c)) || !c.isPowerOf2())
      return;                                                         // ② 右操作数不是 2 的幂，跳过
    rewriter.setInsertionPoint(op);
    Value k = arith::ConstantOp::create(rewriter, op.getLoc(), op.getType(),
        rewriter.getIntegerAttr(op.getType(), c.logBase2()));         // ③ 建移位的位数
    rewriter.replaceOpWithNewOp<arith::ShLIOp>(op, op.getLhs(), k);   // ④ 建 shli，换使用者，删 muli
  });
}
```

代入 `sum`：`c = 2`，是 2 的幂，`logBase2()` 得 1，建出常量 1 和 `shli`。

> [!NOTE] 遍历的过程中为什么可以删 op
> `walk` 默认是后序：先走完一个 op 里面的内容，再对它自己调用回调。`Operation.h` 的注释写明，后序遍历时回调可以删掉当前这个 op。所以 ④ 是安全的。进了第三章的 greedy driver，规矩就不一样了。

### 3. 用插件跑起来

`mlir-opt` 支持动态加载 pass，不用重新编译它自己。pass 之外再加一个导出函数：

```cpp title="pass 插件的导出函数"
extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo mlirGetPassPluginInfo() {
  return {MLIR_PLUGIN_API_VERSION, "MulToShiftWalk", LLVM_VERSION_STRING,
          []() { PassRegistration<MulToShiftWalkPass>(); }};
}
```

编译成动态库，加载，对 `sum` 跑一次：

```cmake title="编译插件的 CMake 配置（节选）"
find_package(MLIR REQUIRED CONFIG)
add_library(MulToShiftWalk MODULE MulToShiftWalk.cpp)
target_compile_features(MulToShiftWalk PRIVATE cxx_std_17)
target_include_directories(MulToShiftWalk SYSTEM PRIVATE ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
if(NOT LLVM_ENABLE_RTTI)
  target_compile_options(MulToShiftWalk PRIVATE -fno-rtti)     # 与 LLVM 的构建选项保持一致
endif()
```

```bash title="编译并加载插件"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMLIR_DIR=<LLVM 安装目录>/lib/cmake/mlir
cmake --build build
mlir-opt --load-pass-plugin=build/libMulToShiftWalk.so --pass-pipeline='builtin.module(toy-mul-to-shift-walk)' sum.mlir
```

```mlir title="手写遍历之后的 sum"
func.func @sum(%arg0: memref<?xi32>, %arg1: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c0_i32 = arith.constant 0 : i32
  %c2_i32 = arith.constant 2 : i32                    // 没人用了，还在
  %0 = scf.for %arg2 = %c0 to %arg1 step %c1 iter_args(%arg3 = %c0_i32) -> (i32) {
    %1 = memref.load %arg0[%arg2] : memref<?xi32>
    %c1_i32 = arith.constant 1 : i32                  // 建在循环体里
    %2 = arith.shli %1, %c1_i32 : i32
    %3 = arith.addi %arg3, %2 : i32
    scf.yield %3 : i32
  }
  return %0 : i32
}
```

乘法换掉了，还剩两件事没做：

- `%c2_i32` 没有使用者了，没人删；
- 如果新的 `shli` 又能和旁边的 op 合并，没人回头再看它一眼。

要做也可以，自己再写清理、再写循环。每个 pass 都这样写一遍，就太重复了，第三章的 driver 把它们包了下来。

Triton 里有不少 pass 仍然是手写遍历，例如 `Coalesce` 和 `RemoveLayoutConversions`：它们要改哪些 op、改的先后次序，都是自己算出来的。

> [!NOTE] Triton 的插件
> Triton 有自己的插件机制：环境变量 `TRITON_PLUGIN_PATHS` 指向动态库，`triton-opt` 和 Triton 运行时启动时加载。示例源码在 `examples/plugins/`；`test/Plugins/` 的测试用它加载插件，还用 `LD_PRELOAD` 先加载 `libtriton.so`。开发一个新 pass 时，可以不改 `compiler.py`、不重编整个 Triton。

### 4. 嵌套的 PassManager

真实的流水线是一串 pass。PassManager 按 op 的嵌套层次组织它们，文本语法直接反映这个结构：

```bash title="嵌套的文本 pipeline"
mlir-opt --pass-pipeline='builtin.module(func.func(sccp,canonicalize,cse))' sccp.mlir
```

读法是从外到内：在 `builtin.module` 上跑，对模块里的每个 `func.func`，依次跑 `sccp`、`canonicalize`、`cse`。

- **同一层的多个函数可以并行**。`func.func` 带 `IsolatedFromAbove`，函数体不引用外面的值，各函数互不干扰。
- **参数写在名字后的花括号里**：`canonicalize{max-iterations=10 top-down=true}`。

Triton 在 Python 里写的 `pm = ir.pass_manager(ctx); passes.ttgpuir.add_coalesce(pm); …` 是同一个东西的 API 形式，每个 `add_xxx` 就是一次 `pm.addPass(createXxx())`。

### 5. Analysis：缓存与失效

有的 pass 改 IR 之前要先知道一些事实，例如支配关系。它可以向框架要：`getAnalysis<DominanceInfo>()`。

- **缓存**：框架按 op 缓存结果，同一个 op 上几个 pass 先后请求同一个 analysis，只算一次。
- **默认全部失效**：一个 pass 跑完，它作用的 op 上所有缓存的 analysis 都作废，因为 IR 可能变了。
- **声明保留**：pass 知道自己没有破坏某个结果时，调用 `markAnalysesPreserved<DominanceInfo>()`；什么都没改时，调用 `markAllAnalysesPreserved()`。

Triton 的 `ModuleAxisInfoAnalysis` **不走**这个缓存。需要它的 pass 自己构造一个，`ModuleAxisInfoAnalysis axisInfoAnalysis(moduleOp);` 出现在 `Coalesce.cpp`、`AssignLatencies.cpp` 等多处：两次使用之间，IR 几乎总是变了。

> [!NOTE] 和 LLVM 的 PreservedAnalyses 比
> LLVM 要求每个 pass 返回自己保留了哪些分析，声明错了，后面的 pass 会悄悄用到过期的结果。MLIR 默认全丢，忘了声明只是多算一次。

### 6. Instrumentation

框架在每个 pass 前后留了钩子，`mlir-opt` 把它们做成命令行开关：

| 开关 | 作用 | Triton 对应 |
|---|---|---|
| `--mlir-print-ir-before-all` | 每个 pass 之前打印 IR | `MLIR_ENABLE_DUMP=1`，某个 pass 失败时再打它之后的 |
| `--mlir-print-ir-after-all` | 每个 pass 之后打印 IR | — |
| `--mlir-print-ir-after-change` | 和 `--mlir-print-ir-after-all` 合用：只在 IR 变了时打印；单独写什么也不打印 | — |
| `--mlir-print-ir-after-failure` | pass 失败时打印 | `MLIR_ENABLE_DUMP=1` 已包含 |
| `--mlir-print-ir-after=pass-name` | 只打某个 pass 之后 | — （`MLIR_ENABLE_DUMP=<kernel 名>` 限定的是 kernel） |
| `--mlir-timing` | 每个 pass 的耗时 | `MLIR_ENABLE_TIMING=1` |
| `--verify-each` / `--verify-each=false` | 每个 pass 之后跑 verifier（默认开） | `triton-opt` 同 |
| `--mlir-disable-threading` | 单线程，便于调试 | `MLIR_DISABLE_MULTITHREADING=1` |
| `--mlir-print-op-generic` / `--mlir-print-debuginfo` | 打印形式 | — |

Table: mlir-opt 的 instrumentation 开关与 Triton 对应

`MLIR_ENABLE_DUMP=1` 打的是每个 pass **之前**的 IR，所以要看某个 pass 做了什么，应该拿它那一份和**下一份**比较。

```text title="--mlir-print-ir-after-all 的输出（只留标题行）"
// -----// IR Dump After SCCPPass: sccp //----- //
// -----// IR Dump After CanonicalizerPass: canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true} //----- //
// -----// IR Dump After CSEPass: cse //----- //
```

```text title="--mlir-timing 的输出（节选）"
  ----Wall Time----  ----Name----
    0.0003 ( 55.3%)  Parser
    0.0001 ( 20.3%)  'func.func' Pipeline
    0.0001 ( 12.5%)    SCCPPass
    0.0000 (  4.5%)    CanonicalizerPass
    0.0000 (  1.6%)    CSEPass
    0.0000 (  0.2%)      (A) DominanceInfo
    ...
    0.0006 (100.0%)  Total
```

`(A) DominanceInfo` 是 CSE 请求的 analysis，时间单列一行。

## 三、Pattern Rewrite

### 1. 一条 pattern

第二章的手写版里，和「乘 2 换左移」直接相关的只有两件事：什么样的 op 要改，改成什么。把遍历去掉，只留这两件，就是一条 pattern：

```cpp title="MulPow2ToShift：一条 pattern"
struct MulPow2ToShift : public OpRewritePattern<arith::MulIOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::MulIOp op, PatternRewriter &rewriter) const override {
    if (!isa<IntegerType>(op.getType()))
      return rewriter.notifyMatchFailure(op, "expected a scalar integer type");
    APInt c;
    if (!matchPattern(op.getRhs(), m_ConstantInt(&c)))          // ① 右操作数必须是整数常量
      return rewriter.notifyMatchFailure(op, "rhs is not a constant");
    if (!c.isPowerOf2())
      return rewriter.notifyMatchFailure(op, "rhs is not a power of two");
    Value k = arith::ConstantOp::create(rewriter, op.getLoc(), op.getType(),
        rewriter.getIntegerAttr(op.getType(), c.logBase2()));   // ② 新常量
    rewriter.replaceOpWithNewOp<arith::ShLIOp>(op, op.getLhs(), k);   // ③ 替换
    return success();
  }
};
```

#### 1.1 匹配：只读，不符合就说明原因

① 是匹配阶段，只看不改。`matchPattern` 加 `m_ConstantInt` 是 MLIR 的匹配器小语言，`m_Zero()`、`m_Constant()`、`m_Op<AddIOp>()` 可以嵌套着用。

不符合时返回 `notifyMatchFailure`，附一句原因。带断言的构建里加 `-debug-only=greedy-rewriter`，就会打印这些原因，查「这条 pattern 为什么没命中」时先看它（[《编译器开发者的工作台》](/ml-compiler-developer-workbench.html)）。

换一个输入，两个乘法一个匹配、一个不匹配：

```mlir title="输入：x * 8 与 y * 6"
%a = arith.muli %x, %c8 : i32
%b = arith.muli %y, %c6 : i32
```

```mlir title="输出"
%c6_i32 = arith.constant 6 : i32
%c3_i32 = arith.constant 3 : i32
%0 = arith.shli %arg0, %c3_i32 : i32
%1 = arith.muli %arg1, %c6_i32 : i32
```

8 是 2 的 3 次幂，`x * 8` 变成 `x << 3`。6 不是 2 的幂，停在 `rhs is not a power of two`，`y * 6` 原样不动。`%c8` 没人用了，由 driver 删掉。

#### 1.2 替换：建新 op，换使用者，删旧 op

② ③ 是改写阶段。`replaceOpWithNewOp` 一次做三件事：建新的 `shli`，把用到旧结果的地方改指新结果，删掉旧的 `muli`。`sum` 里用到旧结果的是 `addi`，它不需要知道发生了什么，因为新结果和旧结果都是 `i32`。

**被替换的值，类型不变**，这是 pattern rewrite 的前提，第四章会遇到它不成立的情况。

#### 1.3 为什么改动都要经过 `rewriter`

`Op::create(rewriter, …)`、`rewriter.replaceOp`、`rewriter.eraseOp`、`rewriter.modifyOpInPlace(op, [&]{ … })`、`rewriter.replaceAllUsesWith`，改 IR 都要走这些入口，不能直接调 `op->erase()` 或 `op->setOperand()`。

driver 手里有一张待检查的工作表，靠 rewriter 的通知来更新：哪个 op 是新建的、哪个改了、哪个删了。绕过它，driver 不知道 IR 变了，轻则漏掉后续的优化，重则拿着已经删掉的 op 的指针继续跑。

> [!NOTE] Java 经验参照：绕过 rewriter 等于遍历集合时直接改集合
> Java 工程师在另一个场景下学过同样的规矩：遍历一个集合时直接 `list.remove(x)`，下一次 `next()` 就是 `ConcurrentModificationException`；要删只能走 `Iterator.remove()`，因为迭代器得同步自己的游标。这里的 driver 相当于那个迭代器，它维护着一张工作表，`rewriter.replaceOp` / `eraseOp` 在改 IR 的同时通知它「这些 op 变了、它们的使用者要重新入表」。直接 `op->erase()` 相当于绕开迭代器改集合。
> 不同的是**失败方式**：Java 那边有 modCount 检查，当场抛异常；MLIR 这边默认没有守卫，driver 不知道 IR 变了，轻则少做一轮优化（看起来像「这条 pattern 没生效」），重则拿着已经被删的 op 的指针继续跑，崩溃的那一行离真正的错误可能很远。

> [!NOTE] benefit 与老写法
> 构造函数的 `benefit` 参数默认是 1。几条 pattern 都能匹配同一个 op 时，benefit 高的先试。
> `OpRewritePattern<MulIOp>` 限定了 op 的类型；基类 `RewritePattern` 可以匹配任意 op。Triton 的 `CombineSelectMaskedLoadPattern` 用 `RewritePattern(arith::SelectOp::getOperationName(), benefit, ctx)` 指定名字，是老写法，效果一样。

### 2. Greedy driver

#### 2.1 一轮怎样走

pass 的主体只剩一次调用，遍历交给 driver：

```cpp title="pattern 版的 runOnOperation"
void runOnOperation() override {
  RewritePatternSet patterns(&getContext());
  patterns.add<MulPow2ToShift>(&getContext());
  if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
    signalPassFailure();
}
```

driver 的循环：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：applyPatternsGreedily 的循环：取出 op 先判死删除、再 fold、再按 benefit 试 pattern，改动的使用者入表，工作表空后化简 region，有改动就再扫一轮
flowchart TB
    init["<b>把 region 内所有 op 放入工作表</b><br/>• 值相同的常量先合并成一个，并提到外层<br/>• applyPatternsGreedily 默认 bottom-up：后序入表，从表尾弹出<br/>• --canonicalize 默认 top-down：前序入表后反转，按程序顺序弹出"]
    pop["取出一个 op"]
    dce{"没人用，且没有外部可见的效应？"}
    erase["删掉，把其操作数的定义 op 入表"]
    fold{"不是常量 op，且 op->fold() 成功？<br/>（常量折叠 / 恒等式）"}
    replace["替换结果，把使用者入表"]
    match["按 benefit 从高到低试每条 pattern 的 matchAndRewrite"]
    ok{"有一条成功？"}
    notify["rewriter 通知：新建 / 修改 / 替换的 op 及其使用者入表"]
    empty{"工作表空？"}
    simp["region-simplify：删不可达 Block、死代码和没用的 Block 参数"]
    iter{"本轮有改动，且未到 max-iterations？"}
    done["返回：没有改动是 success，到上限是 failure"]
    init --> pop --> dce
    dce -- "是" --> erase --> empty
    dce -- "否" --> fold
    fold -- "是" --> replace --> empty
    fold -- "否" --> match --> ok
    ok -- "是" --> notify --> empty
    ok -- "否" --> empty
    empty -- "否" --> pop
    empty -- "是" --> simp --> iter
    iter -- "是：再扫一轮" --> init
    iter -- "否" --> done
```

代入 `sum`：

1. 取出 `muli`，它有使用者，`fold` 不成（`%1` 不是常量），试 pattern，匹配到 `c = 2`。
2. 建出常量 1 和 `shli`，`addi` 改用新值，`muli` 删掉。新建的 op、`addi`、`muli` 原来的操作数都重新入表。
3. 取出 `%c2_i32`，没有使用者，删掉。
4. 表空了，这一轮有改动，再扫一轮。新一轮入表时，driver 把常量 1 提到函数开头。
5. 第二轮没有改动，返回。如果新的 `shli` 又能被别的 pattern 匹配，会在这个循环里接着改：一条 pattern 的输出可以是另一条的输入。

和手写版对比，三栏的数值完全一样，差别在两个常量：

![乘 2 换成左移 1 位：改写前、手写遍历后、greedy driver 后](/img/in-post/mlir-passes-pattern-rewriting-and-dialect-conversion-mul-to-shift.svg)

第 3 步的判断条件是「没人用，且没有外部可见的效应」。`Pure` 的 op 当然符合；只读内存的 op、只写自己刚分配的内存的 op，没人用时也会删。

#### 2.2 什么时候停

停止靠两个上限，管的范围不同：

- **`max-iterations`，默认 10**：外层最多扫几轮。到了上限还有改动，driver 返回 failure。
- **`max-num-rewrites`，默认不限**：一轮之内最多改写多少次。

为什么要分清：假设两条 pattern 互相抵消，A 把 x 变成 y，B 把 y 变回 x。A 改出的新 op 马上进同一张工作表，B 接着把它改回去，这一轮永远走不完，`max-iterations` 起不了作用。所以写 pattern 时要保证只朝一个方向改。

driver 返回 failure 之后怎么办，由调用它的 pass 决定。Triton 的 `TritonCombineOps` 会 `signalPassFailure()`；`canonicalize` 默认忽略，只有打开 `test-convergence` 才算失败。

#### 2.3 `fold` 与 pattern 的分工

`fold` 是 op 自带的化简函数（ODS 里写 `hasFolder = 1`），在 pattern 之前试。分界线是**要不要建新 op**：

| 改写 | 结果是什么 | 写成 |
|---|---|---|
| `addptr %p, 0` → `%p` | 一个已有的值 | `fold` |
| `addi %c3, %c4` → 7 | 一个常量 | `fold` |
| `addptr(addptr(p, a), b)` → `addptr(p, a + b)` | 要新建一个 `addi` 和一个 `addptr` | pattern |

Table: fold 与 pattern 各管什么

`fold` 只能返回已有的 `Value` 或者一个常量 `Attribute`，自己不建 op，所以在很多地方都能放心调用，例如 `builder.createOrFold` 建 op 之前就先试一次。常量 op 不试 `fold`：折出来还是它自己。

#### 2.4 做不了什么

pattern 只看一个 op 和它的邻居。「这个 layout 要不要沿整条使用链传下去」这类问题，要先看完整条链才能决定，不适合写成 pattern。Triton 的 `RemoveLayoutConversions` 因此是手写的（[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)）。

### 3. Canonicalization

#### 3.1 由哪几部分组成

`canonicalize` 是一个现成的 pass，把 greedy driver 用在一大组通用化简上：

- 所有已注册的 op 自己的 canonicalization pattern（ODS 里写 `hasCanonicalizer = 1`，手写 `getCanonicalizationPatterns`）；
- 所有 op 的 `fold`；
- driver 自带的删死代码和 region simplification：删不可达的 Block、没用的 Block 参数。

「只有一个前驱的 Block 并进前驱」这类 CFG 化简，来自 `cf.br` 自己的 canonicalization。Triton 的 `make_ttgir` 在 sm_80 / sm_90 上要跑四次 canonicalize。

#### 3.2 为什么 `(x*8 + 7) - x*8` 没有化成 7

换一个常量多的例子，`sum` 里没有可以折叠的常量：

```mlir title="canonicalize 的输入"
%a = arith.addi %c3, %c4 : i32          // 3 + 4
%b = arith.muli %x, %c8 : i32
%b2 = arith.muli %x, %c8 : i32
%c = arith.addi %b, %a : i32
%d = arith.subi %c, %b2 : i32            // (x*8 + 7) - x*8
```

`mlir-opt --canonicalize --cse` 之后：

```mlir title="canonicalize + cse 之后"
%c8_i32 = arith.constant 8 : i32
%c7_i32 = arith.constant 7 : i32
%0 = arith.muli %arg0, %c8_i32 : i32
%1 = arith.addi %0, %c7_i32 : i32
%2 = arith.subi %1, %0 : i32              // 没有化成 7
```

`3 + 4` 折成了 7，两个 `muli` 合并了，但最后的减法还在。`arith.subi` 的 `fold` 里有 `subi(addi(a, b), a) -> b` 这条恒等式，为什么没用上？

- 它要求 `subi` 的右操作数和 `addi` 的左操作数是**同一个 SSA 值**；
- canonicalize 处理 `%d` 时，两处分别是 `%b2` 和 `%b`。它们算的是同一个东西，却是两个值；
- canonicalize 只合并相同的常量，不合并别的重复计算（`cse-between-iterations` 默认关）。等 `--cse` 把它们合成一个，canonicalize 已经跑完了。

{% include anim.html name="mlir-passes-pattern-rewriting-and-dialect-conversion-greedy-steps" title="--canonicalize 逐个处理上面 5 行输入的逐步演示（外面补上函数和三个常量）" %}

CSE 之后再跑一次 canonicalize，这条 `fold` 就能命中。**所以 pass 的顺序要紧**，Triton 的 `make_ttgir` 里 canonicalize 和 cse 交替出现。

MLIR 各方言的 canonicalizer 只做规范化：常量移到右边、恒等式、显然的折叠。更深的代数简化留给 LLVM，Triton 的 LLVM IR 最后会过一遍 `-O3`（[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)）。读 TTGIR 时看到没被简化的算术，不要奇怪。

### 4. 声明式 pattern：DRR

用 C++ 写 pattern，大部分是固定的套话。纯粹「一棵 op 树换成另一棵」的改写，可以用 TableGen 声明，叫 **DRR**（Declarative Rewrite Rules）。Triton 有三条：`Combine.td` 一条，`Canonicalize.td` 两条（合并连续的 `broadcast`、把 `splat` 后的 `broadcast` 化成一个 `splat`）。`Combine.td` 那条：

```text title="Combine.td 里的 DRR pattern"
def CombineAddPtrPattern : Pat<
        (TT_AddPtrOp:$src (TT_AddPtrOp $ptr, $idx0), $idx1),                    // 源模式
        (TT_AddPtrOp:$dest $ptr, (Arith_AddIOp $idx0, $idx1, DefOverflow)),      // 目标模式
        [(Constraint<CPred<"isAddPtrOffsetCombinable($0, $1)">> $idx0, $idx1)],  // 附加约束（C++ 谓词）
        [(CopyDiscardableAttrs $src, $dest)]>;                                    // 附加动作
```

代入 `addptr(addptr(p, 3), 5)` 逐行看：

1. **源模式**：外层 `addptr` 的指针又是一个 `addptr`。匹配到 `$ptr = p`、`$idx0 = 3`、`$idx1 = 5`；
2. **目标模式**：建 `addi(3, 5)`，再建 `addptr(p, …)`，得到 `addptr(p, 8)`；
3. **附加约束**：两个偏移能不能合并，由 C++ 函数判断；
4. **附加动作**：把旧 op 上的部分可丢弃属性抄到新 op 上。

`mlir-tblgen -gen-rewriters` 把它生成一个 `RewritePattern` 子类。DRR 不擅长的是：带 Region 的 op、Block 参数，以及嵌套在里层的多结果或可变个数操作数的 op。

> [!NOTE] PDLL：另一种声明式写法
> PDLL 是 MLIR 专门为 pattern 设计的语言，用来补 DRR 在这些地方的不足。Triton 不用 PDLL。`MulPow2ToShift` 写成 PDLL 大致是：
>
> ```text title="同一条 pattern 的 PDLL 写法"
> #include "mlir/Dialect/Arith/IR/ArithOps.td"
>
> Constraint IsPow2(attr: Attr) [{ return cast<IntegerAttr>(attr).getValue().isPowerOf2(); }];
> Rewrite Log2(attr: Attr) -> Attr [{ return IntegerAttr::get(attr.getType(), cast<IntegerAttr>(attr).getValue().logBase2()); }];
>
> Pattern MulPow2ToShift {
>   let c: Attr;
>   IsPow2(c);
>   let root = op<arith.muli>(x: Value, op<arith.constant> {value = c});
>   replace root with op<arith.shli>(x, op<arith.constant> {value = Log2(c)});
> }
> ```
>
> `mlir-pdll` 把它编译成 PDL 方言，pattern 本身也成了一份 MLIR IR，运行时由字节码解释器匹配。

## 四、Dialect Conversion

### 1. 给 `tt.load` 加 layout，为什么会牵动一串 op

pattern rewrite 有一个前提：被替换的值，类型不变，使用者因此不用知道发生了什么。`ConvertTritonToTritonGPU` 的工作正好违反它。matmul 的 K 循环在 TTIR 里是这样（删去后半部分的指针推进）：

```mlir title="TTIR 里的 K 循环（节选）"
%acc_21:3 = scf.for %k = %c0_i32 to %K step %c32_i32 iter_args(%a_ptrs_34 = %a_ptrs_12, %b_ptrs_35 = %b_ptrs_20, %acc_36 = %acc) ... {
  %a = tt.load %a_ptrs_34 : tensor<128x32x!tt.ptr<bf16>>
  %b = tt.load %b_ptrs_35 : tensor<32x128x!tt.ptr<bf16>>
  %acc_37 = tt.dot %a, %b, %acc_36, inputPrecision = tf32 : tensor<128x32xbf16> * tensor<32x128xbf16> -> tensor<128x128xf32>
  ...
  scf.yield %a_ptrs_38, %b_ptrs_41, %acc_37 ...
}
```

目标是让 `%a` 的类型从 `tensor<128x32xbf16>` 变成 `tensor<128x32xbf16, #blocked1>`。

#### 1.1 只换一处，哪里先不合法

假设不插任何转换，直接改类型：

![只换一处类型，不合法就往相邻的 op 传：三步都停不下来](/img/in-post/mlir-passes-pattern-rewriting-and-dialect-conversion-one-type-at-a-time.svg)

| 只做到这一步 | layout 的情况 | 哪里不合法 |
|---|---|---|
| ① 只换 `%a` 的结果类型 | `%a_ptrs_34` 没有，`%a` 有 | `tt.load` 自己：结果类型要等于指针张量去掉指针后的类型，连 layout 一起比 |
| ② 连指针也换 | `%a_ptrs_34`、`%a` 都有 | `tt.dot`：a 有、b 没有，报 `mismatching encoding between A and B operands`<br/>`scf.for`：Block 参数换了，初值、`yield`、结果还没换 |
| ③ 再换 b | a、b 有，c 没有 | `tt.dot`：报 `miss encoding of C operand`；换 c，又牵动 `scf.for` 的第三个携带值 |

Table: 一处一处地换类型，每一步哪里不合法（按 Triton v3.8.0 的 verifier 源码推出）

每一步都把问题推给相邻的 op，直到整个函数都换完。

#### 1.2 手工插桥也能做

不合法是因为两边的类型不同，在中间插一个转换就能对上。后面的 `Coalesce` 就是这样换单个 load 的 layout 的，它的输出里有这样三行：

```mlir title="Coalesce 给一个 load 换 layout：前后各插一个 convert_layout"
%acc_44 = ttg.convert_layout %a_ptrs_41 : tensor<128x32x!tt.ptr<bf16>, #blocked1> -> tensor<128x32x!tt.ptr<bf16>, #blocked6>
%acc_45 = tt.load %acc_44 : tensor<128x32x!tt.ptr<bf16>, #blocked6>
%acc_46 = ttg.convert_layout %acc_45 : tensor<128x32xbf16, #blocked6> -> tensor<128x32xbf16, #blocked1>
```

1. 指针先从 `#blocked1` 转到 `#blocked6`；
2. load 在新 layout 下执行；
3. 读出的数据再转回 `#blocked1`，后面的使用者不受影响。

每一步类型都合法，写法是普通的手写遍历（`convertDistributedOpEncoding`）。所以「换类型就一定要用 Dialect Conversion」并不成立。

#### 1.3 整个函数都要换时，有四件事得自己写

Coalesce 一次只动一个 op，前后各一个桥就够了。`ConvertTritonToTritonGPU` 要换的是整个函数，手写时要自己处理四件事：

| 要做的事 | 在 K 循环里是什么 | 框架里由谁做 |
|---|---|---|
| 在哪里插桥 | `tt.dot` 算出的 layout 和 `yield` 需要的不同 | materialization（本章第 5.2 节） |
| 旧值对应哪个新值 | 处理 `tt.dot` 时，要拿到新的 `%a`，不是旧的 | 转换值映射，经 adaptor 交给 pattern（本章第 4 节） |
| `scf.for` 的 Block 参数怎样换 | 初值、Block 参数、`yield`、结果四处要一起换 | `convertRegionTypes`（本章第 5.2 节） |
| 有没有漏掉的 op | 函数里每个张量都要带 layout | `ConversionTarget`（本章第 2 节） |

Table: 整函数换类型要做的四件事，以及 Dialect Conversion 里由谁负责

Dialect Conversion 把它们做成了一个框架。使用者写三份声明，driver 负责执行：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Dialect Conversion 的四个组件：ConversionTarget 定合法性，TypeConverter 定类型怎么变，ConversionPattern 定 op 怎么变，driver 按次序执行
flowchart TB
    target["<b>ConversionTarget：哪些 op 要改（本章第 2 节）</b><br/>• Legal：这些 op / 方言不用动<br/>• Illegal：这些必须消失<br/>• Dynamic：由谓词判断，如「所有张量都带 layout」"]
    tc["<b>TypeConverter：换成什么类型（本章第 3 节）</b><br/>• addConversion：tensor&lt;…&gt; → tensor&lt;…, #blocked&gt;<br/>• materialization：两个类型之间插什么 op"]
    pats["<b>ConversionPattern 集合：怎样重建一个 op（本章第 4 节）</b><br/>• matchAndRewrite(op, adaptor, rewriter)<br/>• adaptor 里是已经转换过的操作数"]
    driver["<b>driver：按什么次序做，何时生效（本章第 5 节）</b><br/>• 前序收集，不合法的 op 先试 fold，再试 pattern<br/>• 新 op 立即插入，旧 op 的替换和删除推迟到最后<br/>• 一条 pattern 失败，只撤销它自己的改动<br/>• 必须合法的 op 转不了，整体失败"]
    target --> driver
    tc --> driver
    pats --> driver
```

下面四节按 driver 用到它们的次序讲，代码都来自 `lib/Conversion/TritonToTritonGPU/`。

### 2. `ConversionTarget`：哪些 op 要改

`ConversionTarget` 声明转换结束时哪些 op 允许存在。driver 只处理**不合法**的 op，合法的跳过。

```cpp title="ConversionTarget 的合法性声明"
addLegalDialect<triton::gpu::TritonGPUDialect>();                        // ttg 的 op 天然合法
addIllegalOp<scf::ExecuteRegionOp, scf::ParallelOp, scf::ReduceOp, scf::ReduceReturnOp>();   // 不支持的 scf op
addDynamicallyLegalDialect<arith::ArithDialect, math::MathDialect, triton::TritonDialect,
                           cf::ControlFlowDialect, scf::SCFDialect, ub::UBDialect>(
    [&](Operation *op) { return isDynamicallyLegal(op, typeConverter); });   // 所有张量都带 layout 才合法
addDynamicallyLegalOp<triton::DotOp>([](triton::DotOp dotOp) -> bool {       // dot 的 a、b 必须是 #dot_op layout
  ...isa<DotOperandEncodingAttr>(aEncoding) && isa<DotOperandEncodingAttr>(bEncoding)...
});
addDynamicallyLegalOp<triton::FuncOp>(...所有参数 / 结果的 tensor 类型都带 encoding...);
```

代入 K 循环：

| op | 合法吗 | 原因 |
|---|---|---|
| `%a = tt.load …` | 否 | 操作数和结果都是没有 layout 的张量 |
| `%b_ptrs_39 = arith.muli %stride_bk, %c32_i32 : i32` | 是，跳过 | 操作数和结果都是标量，没有张量要带 layout |
| `%acc_37 = tt.dot …` | 否 | 条件更严：a、b 不仅要有 layout，还得是 `#dot_op` |

Table: K 循环里三个 op 的合法性

target 和「转不了怎么办」合起来，有两个入口：

- **`applyPartialConversion`**：转不了的 op 可以留着，除非它被显式标成非法。适合分多步转换，Triton 用的是它。
- **`applyFullConversion`**：结束时所有 op 都必须合法，否则失败。

```cpp title="Driver：applyPartialConversion"
if (failed(applyPartialConversion(mod, target, std::move(patterns))))
  return signalPassFailure();
```

`builtin.module` 在 target 里没有提到，也没有对应的 pattern，用 partial 它就能原样留下。

### 3. `TypeConverter`：换成什么类型

`addConversion` 注册一条类型映射，后注册的先试。`convertType(旧类型)` 返回新类型。Triton 的实现：

```cpp title="TritonGPUTypeConverter"
TritonGPUTypeConverter::TritonGPUTypeConverter(MLIRContext *context, int numWarps, int threadsPerWarp, int numCTAs, bool enableSourceRemat) {
  addConversion([](Type type) { return type; });                        // ① 兜底：其他类型不变
  addConversion([this](RankedTensorType tensorType) -> RankedTensorType {
    if (tensorType.getEncoding())                                        // ② 已有 layout 的不动
      return tensorType;
    ArrayRef<int64_t> shape = tensorType.getShape();
    triton::gpu::BlockedEncodingAttr encoding =
        getDefaultBlockedEncoding(this->context, shape, this->numWarps, this->threadsPerWarp, this->numCTAs);   // ③ 默认 layout
    return tensorType.cloneWithEncoding(encoding);
  });
  if (enableSourceRemat) {
    addSourceMaterialization([](OpBuilder &builder, RankedTensorType tensorType, ValueRange inputs, Location loc) -> Value {
      return UnrealizedConversionCastOp::create(builder, loc, tensorType, inputs).getResult(0);
    });
  }
  addTargetMaterialization([](OpBuilder &builder, RankedTensorType tensorType, ValueRange inputs, Location loc) {
    auto cast = triton::gpu::ConvertLayoutOp::create(builder, loc, tensorType, inputs);   // ④ 桥接 = convert_layout
    return cast.getResult();
  });
}
```

代入 K 循环里的三种类型：

| 旧类型 | 走哪条 | 新类型 |
|---|---|---|
| `i32`、`!tt.ptr<bf16>` | ① | 不变 |
| `tensor<128x32xbf16>` | ③ | `tensor<128x32xbf16, #blocked1>` |
| `tensor<128x32xbf16, #blocked1>` | ② | 不变 |

Table: TritonGPUTypeConverter 对三种类型的处理

③ 是 TTGIR 里每个张量初始 layout 的来源，按 shape、`num_warps`、`threads_per_warp` 算，算法见[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)。④ 是「两边 layout 不同时插什么」，本章第 5.2 节会用到。

### 4. `ConversionPattern`：怎样重建一个 op

和第三章的 `RewritePattern` 相比，`matchAndRewrite` 多一个参数 `adaptor`。Triton 对大多数 op（`arith.*`、`math.*`、`tt.load`、`tt.store`、`tt.splat`……）用同一条通用 pattern：

```cpp title="GenericOpPattern：带 adaptor 的 ConversionPattern"
template <class Op> struct GenericOpPattern : public OpConversionPattern<Op> {
  LogicalResult matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> retTypes;
    if (failed(this->getTypeConverter()->convertTypes(op->getResultTypes(), retTypes)))
      return failure();
    rewriter.replaceOpWithNewOp<Op>(op, retTypes, adaptor.getOperands(), op->getAttrs());   // ①
    return success();
  }
};
```

代入 `%a = tt.load %a_ptrs_34`，① 用三样东西建新 load：

- **结果类型**：`convertTypes` 算出的 `tensor<128x32xbf16, #blocked1>`；
- **操作数**：`adaptor.getOperands()`，已经转换过的 `%a_ptrs_34'`，类型是 `tensor<128x32x!tt.ptr<bf16>, #blocked1>`；
- **属性**：照抄。

`op.getOperands()` 拿到的仍是旧值，没有 layout。所以在 `ConversionPattern` 里取操作数要用 `adaptor`，不用 `op`。

### 5. driver：按什么次序做，何时生效

#### 5.1 按什么次序做

1. 从根开始**前序**收集所有 op：先外层，后里层；先定义，后使用。
2. 逐个检查，合法的跳过。
3. 不合法的先试 `fold`，折不掉再按 benefit 从高到低试 pattern。
4. pattern 新建的 op 也要合法；不合法就接着转它。

前序的好处是，处理 `tt.dot` 时，它的操作数 `%a`、`%b` 已经转换过，adaptor 能直接给出新值。

#### 5.2 类型对不上时插桥

driver 记着每个旧值换成了哪个新值。pattern 要的类型和手上新值的类型不同时，它调用 TypeConverter 里注册的 **materialization** 回调，插一个转换：

| materialization | 何时调用 | Triton 里插什么 |
|---|---|---|
| target | pattern 需要的操作数是一种类型，手上的新值是另一种 | `ttg.convert_layout` |
| source | 旧类型的值已经被替换，还有没转换的使用者要旧类型；包括 Block 参数换了类型、块内还有人用旧类型 | `unrealized_conversion_cast`（`enableSourceRemat` 时） |

Table: 两种 materialization 与 Triton 里插的东西

target 用 `ttg.convert_layout`，不用没有语义的 cast，因为 layout 之间的转换是真的要做的事：数据要在线程之间重新分布。

`scf.for` 是用到它的典型地方。一个携带值的类型出现在四处：初值操作数、Block 参数、结果属于 `scf.for`，`yield` 的操作数属于 `scf.yield`。只跟着累加器 `acc` 看：

![scf.for 的一个携带值换类型，四处一起换](/img/in-post/mlir-passes-pattern-rewriting-and-dialect-conversion-scf-for-four-places.svg)

1. `SCFForPattern` 重建循环，把循环体搬过去，调用 `convertRegionTypes`：Block 参数 `%acc_36` 变成带 `#blocked` 的 `%acc_36'`；同时换掉初值和结果的类型。
2. `TritonDotPattern` 给 `tt.dot` 另算了一个 layout，所以新的 `%acc_37'` 带的是 `#blocked8`。
3. 轮到 `scf.yield`，它这个位置按 TypeConverter 要 `#blocked`，手上却是 `#blocked8`。driver 先放一个占位的 cast，重建 `yield`；转换结束时，再由 target materialization 把占位换成 `ttg.convert_layout`。

#### 5.3 改动何时生效

有两种模式：

| 改动 | 默认模式（可回滚） | no-rollback 模式 |
|---|---|---|
| 新建、插入 op，原地修改，新建 Block | 立即执行，失败时撤销 | 立即执行 |
| 替换 op、删除 op、替换值的使用 | 推迟到转换结束 | 立即执行 |

Table: Dialect Conversion 的两种模式下，改动何时生效

用 `%a` 说明默认模式：新的 load 已经在 IR 里，旧的 load 也还在原处。转换过程中，后面的 pattern 通过 adaptor 拿到新的，直接看 IR 会看到两个。全部成功之后，旧的才删掉。

两种模式由 `ConversionConfig` 的 `allowPatternRollback` 控制，默认是 `true`。文档建议能用 no-rollback 就用：不用记录怎样撤销，IR 的样子也更直观。

#### 5.4 失败时撤销什么

- **一条 pattern 返回失败**：默认模式下，只撤销它自己做的改动，接着试下一条。
- **某个 op 所有 pattern 都失败，而它必须合法**：整个转换失败。「必须合法」指 full 模式下的任何 op，或 partial 模式下显式标成非法的 op。默认模式下，IR 退回转换开始前的样子。

所以在 `ConversionPattern` 里直接 `op->erase()` 比在 greedy driver 里更危险：框架要用旧 op 来回滚，也要用它当映射表的键。

### 6. K 循环从头走一遍

把前面五节合起来，逐个 op 走一遍：

{% include anim.html name="mlir-passes-pattern-rewriting-and-dialect-conversion-tt2ttg-steps" title="ConvertTritonToTritonGPU 逐 op 合法化 matmul K 循环的逐步演示（只取 K 循环，num_warps = 4）" %}

动画里的 `tt.dot` 没有走 `GenericOpPattern`。`TritonDotPattern` 分三步：

1. **给结果算 layout**：每个线程平均分到 128 × 128 / (4 × 32) = 128 个元素，不少于 16，`sizePerThread` 取 `[4, 4]`，得到 `#blocked8`；
2. **转 a、b**：各插一个 `convert_layout`，转到以 `#blocked8` 为 parent 的 `#dot_op<{opIdx = 0/1, parent = …}>`；
3. **转 c**：累加器也转到 `#blocked8`，和结果一致。

这也是 `AccelerateMatmul` 的起点（[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)）。

其他单独写 pattern 的 op：

| op | 为什么不能用通用 pattern | 结果的 layout |
|---|---|---|
| `arith.constant` | `dense<0.0>` 这种属性自己也有张量类型，也要带上 layout | 默认 |
| `tt.expand_dims` | 结果和操作数的 layout 有固定关系 | 从操作数的 `#blocked` 出发，在 `axis` 处插一个 1；操作数再转成它的 `#slice` |
| `tt.broadcast` | 广播不改变数据怎样分给线程 | 沿用操作数的 |
| `tt.reduce`、`tt.scan` | 带一个 combine 的 Region，要一起搬过去 | 由类型推断得出，reduce 是 `#slice<{dim, parent}>` |
| `tt.trans`、`tt.join`、`tt.split`、`tt.cat` | shape 变了，layout 要跟着变 | 由操作数推出 |
| `tt.dot` | a、b 要 `#dot_op`，结果按每线程元素数定 | 见上面三步 |
| `scf.for`、`scf.if`、`scf.while` | 带 Region，Block 参数或 `yield` 的类型要同步换 | 默认 |
| `cf.br`、`cf.cond_br` | 目标 Block 的参数要换类型 | 默认 |

Table: ConvertTritonToTritonGPU 里不走 GenericOpPattern 的 op

> [!NOTE] 同一框架的第二个实例：TritonGPUToLLVM
> [《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)用的也是 Dialect Conversion，换的东西更多：
>
> - **类型**：`tensor<…, #layout>` 变成 `!llvm.struct<(f32, f32, …)>`，字段个数是每个线程持有的元素数，由 layout 算出；`!tt.ptr<T>` 变成 `!llvm.ptr<1>`；`!ttg.memdesc` 变成 `!llvm.ptr<3>` 加偏移。
> - **合法目标**：`llvm` 与 `nvvm` 方言。
> - **pattern**：几十个 `ConvertOpToLLVMPattern`。

### 7. 为什么用 Dialect Conversion

- **换类型本身，手工也能做**：前后各插一个转换，`Coalesce` 就这么做。
- **整个函数都要换时，多出四件事**：在哪插桥、旧值对应哪个新值、`scf.for` 的 Block 参数怎样换、有没有漏掉的 op。greedy driver 一件都不管。
- **Dialect Conversion 把四件事都接了过去**，pass 里只剩三份声明：合法性、类型映射、每种 op 怎样重建。

## 五、一条完整的下降

把前面的写法串起来：`linalg.matmul`（张量层）→ `scf` 循环 → `llvm` 方言 → LLVM IR → 在 CPU 上运行。它和 `tt.dot` 是同一种运算的两条路。

```mlir title="mm.mlir：linalg.matmul"
func.func @mm(%A: memref<4x8xf32>, %B: memref<8x4xf32>, %C: memref<4x4xf32>) {
  linalg.matmul ins(%A, %B : memref<4x8xf32>, memref<8x4xf32>) outs(%C : memref<4x4xf32>)
  return
}
```

### 1. `linalg` → `scf`：展开成循环

`--convert-linalg-to-loops` 只有一条 pattern，把 `linalg.matmul` 的 indexing map 展开成循环嵌套：

```mlir title="展开成 scf 循环"
scf.for %arg3 = %c0 to %c4 step %c1 {
  scf.for %arg4 = %c0 to %c4 step %c1 {
    scf.for %arg5 = %c0 to %c8 step %c1 {
      %0 = memref.load %arg0[%arg3, %arg5] : memref<4x8xf32>
      %1 = memref.load %arg1[%arg5, %arg4] : memref<8x4xf32>
      %2 = memref.load %arg2[%arg3, %arg4] : memref<4x4xf32>
      %3 = arith.mulf %0, %1 : f32
      %4 = arith.addf %2, %3 : f32
      memref.store %4, %arg2[%arg3, %arg4] : memref<4x4xf32>
    }
  }
}
```

[《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html)讲过，下降会丢信息，这一步最直观：`linalg.matmul` 一个 op 就说明了「这是矩阵乘」，展开后只剩三层循环和标量乘加，再往下没有 pass 知道它曾是矩阵乘。Triton 的 `tt.dot` 不走这条路，它一直保持为一个 op，到 `DotOpToLLVM` 才直接变成 `mma.sync`。

### 2. 只转 `arith`：看见桥

第四章的桥是 `ttg.convert_layout`。没有注册专门的回调时，框架插的是 `builtin.unrealized_conversion_cast`。故意只转一个方言，就能看见它：

```bash title="只转 arith → llvm"
mlir-opt --convert-linalg-to-loops --convert-arith-to-llvm mm.mlir
```

```mlir title="带 unrealized_conversion_cast 的中间状态"
func.func @mm(%arg0: memref<4x8xf32>, %arg1: memref<8x4xf32>, %arg2: memref<4x4xf32>) {
  %0 = llvm.mlir.constant(0 : index) : i64
  %1 = builtin.unrealized_conversion_cast %0 : i64 to index          // ①
  %2 = llvm.mlir.constant(4 : index) : i64
  %3 = builtin.unrealized_conversion_cast %2 : i64 to index
  ...
  scf.for %arg3 = %1 to %3 step %5 {                                  // ② scf.for 没转，还要 index
    ...
      %11 = llvm.fmul %8, %9 : f32                                    // ③ arith.mulf 转成了 llvm.fmul
      %12 = llvm.fadd %10, %11 : f32
      memref.store %12, %arg2[%arg3, %arg4] : memref<4x4xf32>
```

**哪一行是桥**：① 是。

- 左边：`arith.constant 0 : index` 变成了 `llvm.mlir.constant`，类型是 `i64`，因为 `index` 在这里转成 64 位整数。
- 右边：② `scf.for` 不在这次转换的范围里，仍然要 `index`。
- driver 在中间插一个 cast，把 `i64` 当成 `index` 用。它没有语义，只让类型对得上。这份 IR 里一共有 4 个。

**桥什么时候消掉**：等 `scf.for` 也转了，它要的变成 `i64`，会出现一对往返的 cast：`i64 → index → i64`。`--reconcile-unrealized-casts` 把这种能配对的消掉。

**消不掉会怎样**：这个 pass 不报错，剩下的 cast 原样留着，自己返回成功。所以跑完要搜一遍 `unrealized_conversion_cast`，还有就说明有一段没转干净；不搜，也会在 `mlir-translate --mlir-to-llvmir` 那一步失败。

Triton 的 `TritonGPUToLLVM` 也会遇到这个中间状态：[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)的 visitor 表里有一条 `UnrealizedConversionCastOpAxisInfoVisitor`，因为转换做到一半时还要查 AxisInfo，那时 IR 里就有这些 cast。

> [!NOTE] Java 经验参照：桥接两套类型的临时适配器
> 泛型擦除之后，`class StringBox implements Box<String>` 里的 `get()` 返回 `String`，而调用方按 `Box.get()` 的擦除签名期望 `Object`，`javac` 自动生成一个 bridge method 把两套签名接起来。`unrealized_conversion_cast` 是同一类产物：转换只做了一半，一半 op 已经用 `i64`，另一半还要 `index`，driver 就插一个没有语义的桥，让 IR 在中途仍然类型自洽。
> 差别在于**能不能留下来**。bridge method 是最终产物的一部分，永久留在 class 文件里（`javap -c` 能看到，栈轨迹里也会出现）；`unrealized_conversion_cast` 必须在翻译成 LLVM IR 之前全部消干净，而 `--reconcile-unrealized-casts` 消不掉时不会提醒你，要自己检查。

### 3. 全部转完：`memref` 变成 7 个参数

先用 `--convert-scf-to-cf` 把 Region 变成 Block 加跳转，再用 `--convert-to-llvm --reconcile-unrealized-casts` 把 `arith`、`cf`、`func`、`memref` 一起转成 `llvm`，并消掉桥：

```mlir title="转成 llvm 方言"
llvm.func @mm(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: i64, %arg3: i64, %arg4: i64, %arg5: i64, %arg6: i64,
              %arg7: !llvm.ptr, %arg8: !llvm.ptr, %arg9: i64, ..., %arg20: i64) {
  %0 = llvm.mlir.poison : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>     // ①
  %1 = llvm.insertvalue %arg14, %0[0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
  ...
  llvm.br ^bb1(%24 : i64)
^bb1(%28: i64):  // 2 preds: ^bb0, ^bb8
  %29 = llvm.icmp "slt" %28, %25 : i64
  llvm.cond_br %29, ^bb2, ^bb9
  ...
```

原来的 3 个参数变成了 21 个。memref 的 TypeConverter 把一个 `memref` 换成一个描述符结构体（①），到函数边界再拆成标量，二维的 memref 拆成 7 个：

![memref 参数 %A 拆成 7 个参数，Triton 的指针只有 1 个](/img/in-post/mlir-passes-pattern-rewriting-and-dialect-conversion-memref-seven-args.svg)

`!tt.ptr<bf16>` 没有描述符，一个指针就是一个 `!llvm.ptr<1>`。Triton 的指针语义比 memref 简单，lowering 也因此轻一些。

### 4. 翻译成 LLVM IR 并运行

`mlir-translate --mlir-to-llvmir` 把 `llvm` 方言翻译成真正的 LLVM IR，`@mm` 这份有 89 行，再交给 LLVM 后端（[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)）。

要运行它，加一个 `main`：用 `linalg.fill` 把 A 填 1、B 填 2、C 填 0，调 `mm`，再用 runner 工具库打印。加上 `main` 之后，LLVM IR 是 253 行。

```bash title="运行 mm"
mlir-opt mm_run.mlir --convert-linalg-to-loops --convert-scf-to-cf --convert-to-llvm --reconcile-unrealized-casts -o mm_llvm.mlir
mlir-runner mm_llvm.mlir -e main -entry-point-result=void \
    -shared-libs=<LLVM 安装目录>/lib/libmlir_runner_utils.so \
    -shared-libs=<LLVM 安装目录>/lib/libmlir_c_runner_utils.so
```

```text title="mm 的运行输出"
Unranked Memref base@ = 0x58a3ba71cb30 rank = 2 offset = 0 sizes = [4, 4] strides = [4, 1] data = 
[[16,   16,   16,   16], 
 [16,   16,   16,   16], 
 [16,   16,   16,   16], 
 [16,   16,   16,   16]]
```

A 是 4×8 的 1，B 是 8×4 的 2，每个元素是 1 × 2 加 8 次，得 16。`mlir-runner` 用 LLVM 的 JIT（ORC）把 `llvm` 方言编成机器码执行，从 `linalg.matmul` 到运行结果，没有一行手写的 C。

## 六、数据流分析框架

前面几章都在改 IR。改之前往往要先知道一些事实：这个值是不是常量，这个指针是不是对齐的。算这些事实的通用框架在 `mlir/Analysis/DataFlowFramework.h`，是[《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html)里那套格加不动点迭代的实现。

### 1. 框架由哪几部分组成

求解一个分析要用到三样东西：

| 概念 | 类 | 说明 |
|---|---|---|
| 求解器 | `DataFlowSolver` | 持有所有分析和所有格元素；`initializeAndRun(op)` 跑到不动点 |
| 格元素 | `Lattice<ValueT>` | 包一个用户类型 `ValueT`；`join(other)` 调 `ValueT::join`，返回有没有变化 |
| 稀疏前向分析 | `SparseForwardDataFlowAnalysis<Lattice<V>>` | 用户实现 `visitOperation(op, operands, results)`：从操作数的格元素算结果的；<br/>`setToEntryState`：入口和未知值的初值 |

Table: 求解一个数据流分析要用到的三个类

框架沿 use-def 边传播，控制流也由它处理：`scf.for` 的 `yield` 到 Block 参数走 `RegionBranchOpInterface`，`cf.br` 的实参到 Block 参数走 `BranchOpInterface`。

`propagateIfChanged(lattice, changeResult)` 只在格元素变了时，才把它的使用者加回工作表。**稀疏**说的就是这一点：状态挂在每个值上，只重算受影响的使用者，不用每次把整个函数再扫一遍。

其他几种：

| 类 | 用在哪里 |
|---|---|
| `SparseBackwardDataFlowAnalysis` | 从使用者往定义传，如活跃性 |
| `DenseForwardDataFlowAnalysis` | 每个程序点一个状态，不是每个值一个；用于「最后一次写是谁」这类内存问题 |
| `DeadCodeAnalysis`、`SparseConstantPropagation` | 自带，`--sccp` 用这两个 |
| `IntegerRangeAnalysis` | 自带，`--int-range-optimizations` 用它 |
| `LivenessAnalysis` | 自带，活跃性 |

Table: 其他变体与自带的分析

多个分析可以装进同一个求解器互相配合。SCCP 靠 `DeadCodeAnalysis` 知道哪些 Block 可达，不可达分支的值不参与汇合，所以比单纯的常量传播算得准。

### 2. `--sccp` 实例

看汇合要有两个分支，`sum` 里没有，换一个函数：

```mlir title="sccp 的输入：@g"
func.func @g(%c: i1) -> i32 {
  %c5 = arith.constant 5 : i32
  %c7 = arith.constant 7 : i32
  %r = scf.if %c -> (i32) {
    %a = arith.addi %c5, %c7 : i32      // 12
    scf.yield %a : i32
  } else {
    %b = arith.constant 12 : i32        // 12
    scf.yield %b : i32
  }
  %s = arith.muli %r, %c7 : i32
  return %s : i32
}
```

`mlir-opt --sccp --canonicalize`：

```mlir title="sccp + canonicalize 之后的 @g"
func.func @g(%arg0: i1) -> i32 {
  %c84_i32 = arith.constant 84 : i32
  return %c84_i32 : i32
}
```

`%r` 的值来自两个分支，它的格元素是两边的 `join`：

![@g 里两个分支的值怎样汇合：相同的常量保留，不同就不是常量](/img/in-post/mlir-passes-pattern-rewriting-and-dialect-conversion-g-join.svg)

- 两边都是 12，汇合还是 12，`%s` = 12 × 7 = 84；
- 把 else 分支改成 13，12 和 13 汇合后就不再是常量，`%s` 也不是。

SCCP 只负责把用到的值换成常量 84，剩下没人用的 `scf.if` 和旧常量由 `canonicalize` 删掉。

### 3. AxisInfo 怎样接进来

[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)会讲 Triton 怎样判断一个指针张量是否连续、是否对齐。它的 `AxisInfoAnalysis` 继承 `SparseForwardDataFlowAnalysis<Lattice<AxisInfo>>`，只写传递规则：

- **`visitOperation`**：按 op 的种类查一张 visitor 表；
- **`setToEntryState`**：未知值取最悲观的状态，函数参数按属性取；
- **`visitNonControlFlowArguments`**：`scf.for` 的归纳变量；
- **`AxisInfo::join`**：取最大公约数。同一个指针在两条路径上连续性相同，对齐分别是 16 和 8 时，汇合后只能保证 gcd(16, 8) = 8。

循环的不动点、分支的汇合、稀疏传播都由框架做。`ModuleAxisInfoAnalysis::initialize` 对每个函数建一个求解器，装入分析，`initializeAndRun(funcOp)`，再把每个值的结果抄进一张 map 供 pass 查。

## 七、Triton 的一个 pass 从哪里来

### 1. 从声明到 `compiler.py` 里的一行

以 `Coalesce` 为例，`compiler.py` 里那一行 `passes.ttgpuir.add_coalesce(pm)` 背后的链：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：一个 Triton pass 从哪里来：Passes.td 用 TableGen 声明 → mlir-tblgen 生成 CRTP 基类与 create / register 函数 → .cpp 实现 runOnOperation
flowchart TB
    td["<b>include/triton/Dialect/TritonGPU/Transforms/Passes.td</b><br/>def TritonGPUCoalesce : Pass&lt;&quot;tritongpu-coalesce&quot;, &quot;mlir::ModuleOp&quot;&gt; { dependentDialects = [ttg] }"]
    gen["<b>mlir-tblgen -gen-pass-decls →</b><br/>• impl::TritonGPUCoalesceBase&lt;Derived&gt;（CRTP 基类）<br/>• createTritonGPUCoalesce()<br/>• registerTritonGPUCoalesce()"]
    cpp["<b>lib/Dialect/TritonGPU/Transforms/Coalesce.cpp</b><br/>struct CoalescePass : impl::TritonGPUCoalesceBase&lt;CoalescePass&gt; { void runOnOperation() override {…} }"]
    py["<b>python/src/passes.cc</b><br/>ADD_PASS_WRAPPER_0(&quot;add_coalesce&quot;, createTritonGPUCoalesce)<br/>= m.def(&quot;add_coalesce&quot;, [](PassManager &amp;pm){ pm.addPass(createTritonGPUCoalesce()); })"]
    compiler["<b>third_party/nvidia/backend/compiler.py</b><br/>passes.ttgpuir.add_coalesce(pm)"]
    opt["<b>bin/RegisterTritonDialects.h</b><br/>registerTritonGPUPasses() → triton-opt --tritongpu-coalesce"]
    td --> gen --> cpp
    gen --> py --> compiler
    gen --> opt
```

**说明**：

- **声明**：`Passes.td` 里写命令行名、作用的 op、摘要、依赖方言和选项，如 `TritonGPUPipeline` 的 `num-stages`。
- **生成**：基类用 CRTP 实现 `getArgument`、`getDependentDialects` 和选项解析，第二章骨架里手写的那几个函数都由它代劳。
- **实现**：`Coalesce.cpp` 只写 `runOnOperation`。
- **绑到 Python**：一行宏；带选项的用 `ADD_PASS_OPTION_WRAPPER_1/2/…`，如 `add_pipeline(pm, num_stages, dump_enabled)`。
- **命令行**：`triton-opt` 注册同一批 pass，流水线里的一个 pass 可以单独拿出来跑，[《编译器开发者的工作台》](/ml-compiler-developer-workbench.html)的调试方法就建立在这上面。

### 2. 名字怎样对应，声明在哪里

拿 Python 里的名字去命令行找 pass，TTGIR 级的多数能直接对上，类型转换类的和 MLIR 自带的对不上：

| Python 里 | 命令行里 | 对得上吗 |
|---|---|---|
| `add_coalesce` | `--tritongpu-coalesce` | 能，加前缀 |
| `add_convert_to_ttgpuir` | `--convert-triton-to-tritongpu` | 不能 |
| `add_to_llvmir` | `--convert-triton-gpu-to-llvm` | 不能 |
| `add_scf_to_cf` | `--convert-scf-to-cf` | 不能，MLIR 自带 |
| `add_canonicalizer` | `--canonicalize` | 不能，MLIR 自带 |

Table: Python 里的 pass 名与命令行名

对不上时，先在 `python/src/passes.cc` 里找到 `add_xxx` 绑的是哪个 `createXxx`，再去对应的 `Passes.td` 查命令行名：

| 哪一级的 pass | 声明所在的 `Passes.td` |
|---|---|
| TTIR 级 | `include/triton/Dialect/Triton/Transforms/` |
| TTIR → TTGIR | `include/triton/Conversion/TritonToTritonGPU/` |
| TTGIR 级 | `include/triton/Dialect/TritonGPU/Transforms/` |
| TTGIR 级，NVIDIA 专用 | `include/triton/Dialect/TritonNvidiaGPU/Transforms/` |
| TTGIR → LLVM | `include/triton/Conversion/TritonGPUToLLVM/` |
| NVIDIA 后端的下降 | `third_party/nvidia/include/` 下的 `NVGPUToLLVM/`、`TritonNVIDIAGPUToLLVM/` |

Table: Triton 各级 pass 的声明位置

NVIDIA 专用的 pass 绑定在 `third_party/nvidia/triton_nvidia.cc`，Python 里是 `nvidia.passes.*`。

## 八、本文小结

### 1. 本篇要点

**核心问题的两问**：

- **为什么用 Dialect Conversion**：换类型手工也能做，前后插转换就行；整个函数都要换时，插桥、新旧值对应、`scf.for` 的 Block 参数、有没有漏掉，这四件事 greedy driver 都不管，Dialect Conversion 都管。
- **TypeConverter 做什么**：规定类型怎样变，给没有 layout 的张量加默认 `#blocked`；再规定类型对不上时插什么，Triton 插 `ttg.convert_layout`。

**要点**：

1. **Pass** 是容器，作用在某类 Op 上。PassManager 按 Op 嵌套，同层的函数可以并行。analysis 默认在 pass 之后全部失效，`markAnalysesPreserved` 才保留。`--mlir-print-ir-after-all`、`--mlir-timing` 是最常用的 instrumentation；`MLIR_ENABLE_DUMP=1` 打的是每个 pass 之前的 IR。
2. **手写遍历**最直接，清理和重新检查要自己写。`Coalesce`、`RemoveLayoutConversions` 是这一种。
3. **Pattern rewrite** 只写匹配和替换，**所有改动都经过 rewriter**。greedy driver 对每个 op 先判死，再 `fold`，再试 pattern，反复扫到没有改动。`max-iterations` 只限外层轮数，两条 pattern 不能互相抵消。
4. **canonicalize** 是各 op 的规范化 pattern 加 `fold`，默认不做 CSE：`(x*8 + 7) - x*8` 要先由 CSE 合并两个 `x*8`，`subi` 的 `fold` 才能命中。简单的树到树改写可以用 DRR 声明。
5. **Dialect conversion** 由三份声明加一个 driver 组成。合法性由 `ConversionTarget` 定；pattern 用 adaptor 拿已转换的操作数；默认模式下，新 op 立即插入，旧 op 最后才删。
6. **`unrealized_conversion_cast`** 说明转换只做了一半。`--reconcile-unrealized-casts` 只消掉能配对的，剩下的不报错，要自己检查。
7. **一条完整的下降**：`linalg.matmul` → 循环 → `cf` → `llvm` → LLVM IR → `mlir-runner` 执行。一个二维 memref 拆成 7 个参数，Triton 的指针只有 1 个。
8. **数据流框架**：`DataFlowSolver` + `Lattice<V>` + `visitOperation`。`--sccp` 是自带的实例，AxisInfo 是 Triton 的实例。
9. **一个 Triton pass 的链**：`Passes.td` → 生成基类与工厂函数 → `.cpp` 写 `runOnOperation` → `passes.cc` 一行宏绑到 Python → `compiler.py` 调用。命令行名和 Python 名不总是对得上。

### 2. 两篇合起来：一个 `tt.load` 怎样带上 layout

上篇讲 IR 由什么组成，本篇讲怎样改它。合起来，matmul 里的 `%a = tt.load` 是这样带上 layout 的：

1. **声明**：`tt.load` 在 `TritonOps.td` 里声明，ODS 生成它的类、访问器和 verifier（[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)的 ODS 一章）。
2. **起点**：前端产出的 `tt.load`，结果类型是 `tensor<128x32xbf16>`，encoding 槽位是空的（上篇的 Type 与 Attribute 一章）。
3. **为什么不能原地改**：类型不可变，layout 又是类型的一部分。加 layout 要换掉结果的类型，使用它的 op 都受影响（[第四章](#四dialect-conversion)第 1 节）。
4. **谁需要改**：`ConversionTarget` 规定张量都带 encoding 的 op 才合法。这个 `tt.load` 不合法，driver 就来处理它（第四章第 2 节）。
5. **换成什么**：`TypeConverter` 算出默认的 `#blocked1`，`GenericOpPattern` 用新类型重建 load（第四章第 3 节、第 4 节）。
6. **对不上怎么办**：`tt.dot` 要的 layout 和默认的不同，就插 `ttg.convert_layout`；循环携带的指针由 `SCFForPattern` 连同 Block 参数一起换（第四章第 5 节、第 6 节）。
7. **之后**：`Coalesce` 用手写遍历给 load 换更合适的 layout，多余的转换由 `RemoveLayoutConversions` 清理。它们都经同一条注册链进入 `compiler.py`（[第七章](#七triton-的一个-pass-从哪里来)）。

读一个陌生的 Triton pass，先问三件事：

- **它改不改值的类型？** 一批 op 一起改，多半是 dialect conversion。
- **只看一个 op 的邻居，还是要看整条使用链？** 前者适合 pattern，后者多半是手写遍历。
- **它靠哪个接口或哪份分析做判断？** 这告诉你该去读哪个文件。

通用机制到这里讲完。接下来进入 Triton 自己的流水线，先看前端怎样把一个 Python 函数变成 TTIR：[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)。

## 九、自测

1. 一条 pattern 在 `matchAndRewrite` 里写了 `op->erase()` 而不是 `rewriter.eraseOp(op)`。在 greedy driver 下会出什么问题？在 Dialect Conversion 下呢？手写 `walk` 里为什么可以？

   <details markdown="1"><summary>答案</summary>
   **Greedy driver**：工作表里可能还存着指向这个 op 的指针，稍后取出时访问已释放的内存，崩溃或行为未定义。即使没崩，driver 也不知道 IR 变了，不会把受影响的邻居重新入表，错过后续优化。

   **Dialect Conversion**：默认模式要能回滚，旧 op 的删除推迟到最后。直接 `erase` 的 op 无法恢复，映射表里也会留下悬空的键，任何一次回滚都会遇到已经损坏的 IR。

   **手写 `walk`**：没有工作表，也没有映射表。默认的后序遍历允许回调删掉当前这个 op，只要它的结果已经没人用。
   </details>

2. `fold` 与 canonicalization pattern 的边界：下面哪些可以写成 `fold`，哪些必须是 pattern？(a) `addi %x, 0 → %x`；(b) `addi %x, %x → shli %x, 1`；(c) `muli %c3, %c4 → %c12`；(d) `select %true, %a, %b → %a`；(e) `addptr(addptr(%p, %a), %b) → addptr(%p, addi(%a, %b))`。

   <details markdown="1"><summary>答案</summary>
   `fold` 只能返回已有的 Value 或一个常量 Attribute。

   - (a) 返回已有值 `%x`，可以 `fold`。
   - (b) 要新建 `shli`，必须是 pattern。
   - (c) 返回常量 12，可以 `fold`，调用者会把它变成 `arith.constant`。
   - (d) 返回已有值 `%a`，可以 `fold`。
   - (e) 要新建 `addi` 和 `addptr`，必须是 pattern，Triton 写在 `Combine.td` 里。
   </details>

3. `ConvertTritonToTritonGPU` 用 `applyPartialConversion` 而不是 `applyFullConversion`。如果换成 full，最可能在哪里报错？

   <details markdown="1"><summary>答案</summary>
   最先是 `builtin.module`：它就是转换的根，target 里没有提到它，full 模式要求所有 op 都明确合法，于是报 `failed to legalize operation`。

   其他没有列进 target 的方言的 op，如果出现在函数里，也会同样失败。`tt.func` 不会：它是动态合法的，参数和结果里没有缺 layout 的张量就通过。partial 模式让这些没提到的 op 原样留下。
   </details>

4. 把 `--convert-arith-to-llvm` 的输出（含 `unrealized_conversion_cast`）直接交给 `mlir-translate --mlir-to-llvmir` 会怎样？正确的收尾是什么？

   <details markdown="1"><summary>答案</summary>
   失败。对第五章的 `mm` 这样做，报的是 ``Dialect `scf' not found for custom op 'scf.for'``：翻译器只认识 `llvm`、`nvvm`、`rocdl` 等有 LLVM IR 对应的方言，`scf.for`、`memref.load` 都不在内。

   正确的收尾分三步：

   1. 把剩余方言也转掉：`--convert-scf-to-cf --convert-to-llvm`，要 `index` 的地方都变成 `i64`，每个 cast 都有了反向的一个与之配对；
   2. `--reconcile-unrealized-casts` 消掉它们；
   3. 自己搜一遍还有没有 `unrealized_conversion_cast`。配不上对的 cast 会原样留下，这个 pass 不报错，要到翻译时才失败。
   </details>

5. 用第六章的框架设计一个「每个整数值是 2 的多少次幂的倍数」的分析（记 k：值 ≡ 0 mod 2^k）。写出格元素、`join`、`muli` 与 `addi` 的传递函数。它与 AxisInfo 的 divisibility 是什么关系？

   <details markdown="1"><summary>答案</summary>
   - **格元素**：整数 k ∈ {0, 1, …, 63}，再加一个「未初始化」。k 越大越精确。常量 c 的初值是它含有多少个因子 2，如 24 = 8 × 3，k = 3；0 取上限。
   - **`join(k1, k2)`**：`min(k1, k2)`，更保守的那个；未初始化和任何值汇合，得那个值。
   - **`addi`**：`min(k1, k2)`。例如 8 的倍数加 4 的倍数，只能保证是 4 的倍数。
   - **`muli`**：`k1 + k2`，到上限为止。
   - **函数参数**：有属性按属性，没有就是 0。

   它相当于 AxisInfo 的 divisibility 在标量上的版本。AxisInfo 记的是 2^k 本身，不是 k，所以那边的 gcd 对应这里的 min。它没有 contiguity 和 constancy，看不出 `splat + arange` 是连续的，也就不能用来决定向量化。
   </details>

[^q0]: 换类型手工也能做：每换一个 op，在前后插转换，`Coalesce` 就是这样改单个 load 的。直接换而不插转换，则没有每步都合法的次序：`tt.load` 的结果带上 layout，先是它自己和指针对不上；指针也换，`tt.dot` 又变成 a 有 encoding、b 没有，`scf.for` 的初值、Block 参数、结果和 `scf.yield` 的操作数也要同时换。整个函数都要换时，有四件事得自己写：在哪里插转换、旧值对应哪个新值、`scf.for` 的 Block 参数怎样跟着换、怎样确认没有漏掉的 op。greedy pattern rewrite 以「被替换的值类型不变」为前提，这四件都不管；Dialect Conversion 分别用 materialization、转换值映射（经 adaptor 交给 pattern）、`convertRegionTypes` 和 `ConversionTarget` 来做。详见[第四章](#四dialect-conversion)。

[^q1]: 两件事。一是**类型怎样变**：`TritonGPUTypeConverter` 对没有 encoding 的 `RankedTensorType` 调 `getDefaultBlockedEncoding`，按 shape、`num_warps`、`threads_per_warp` 算出默认的 `#blocked`，其他类型和已有 layout 的张量原样返回；TTGIR 里张量最初的 layout 由此而来，`GenericOpPattern` 重建 op 时用它算结果类型。二是**类型对不上时插什么**：target materialization 插 `ttg.convert_layout`，因为 layout 之间的转换有真实语义；`enableSourceRemat` 时，还没转换的使用者要旧类型，用 source materialization 插 `unrealized_conversion_cast`。详见[第四章](#四dialect-conversion)。
