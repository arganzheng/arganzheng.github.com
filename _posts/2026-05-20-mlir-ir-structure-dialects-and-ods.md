---
layout: post
series: ml-compilers
title: "ML 编译器内部（03）：MLIR（上）——一份 IR 由什么组成"
subtitle: "MLIR I: What an IR Is Made of"
tags: [Compiler, MLIR, LLVM, Triton, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-20
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 LLVM 23.1.1（2026-09-08）发布于本文日期之后。

Triton 编译器的 C++ 部分，也就是 `lib/` 目录下的五万多行代码，操作的数据结构都来自 MLIR：`Operation`、`Value`、`Block`、`Region`、`Type`、`Attribute`、`OpBuilder`、`PatternRewriter`。TTIR 和 TTGIR 是两个**方言**（dialect）：一组用 TableGen 声明的 op、type 和 attribute。MLIR 把声明生成 C++ 类，然后用统一的基础设施去解析、打印、验证、变换。不认识这套数据结构，读 `Coalesce.cpp` 就像读一份没有类型定义的代码。

本篇讲 MLIR 的**静态结构**：IR 由什么组成、方言是什么、ODS 怎样用一段声明生成几百行 C++、Trait 与 Interface 怎样让 pass 不依赖具体的 op。[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)讲怎样改它：pass、pattern rewrite、dialect conversion。两篇的 IR 输出，是在 Linux CPU 机器上用 LLVM 23.1.1 的 `mlir-opt` 得到的；对照读的 Triton 源码是 v3.8.0 的 `TritonOps.td` 与 `TritonGPUAttrDefs.td`。

贯穿本文的核心问题是：

> **`scf.for` 是一个 Op，它的循环体是一个 Region，循环携带的值（iter_args）是 Block 的参数。在这种表示下，「循环不变量外提」这个优化需要哪些信息、从哪些接口拿？[^q0] 为什么 MLIR 不像 LLVM 那样用 φ 函数？[^q1]**

## 一、总览

### 1. 两篇的主线与分工

两篇合起来回答一个问题：**TTGIR 里一个 `tt.load` 的 layout 写在哪里，又是怎样加上去的？** 拆分的依据是要不要改 IR：上篇讲一份 IR 摆在那里时由什么组成、怎样声明，下篇讲怎样把它改成另一份。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：《MLIR》两篇的主线：上篇讲一份 IR 由什么组成，下篇讲怎样改它
flowchart TB
    subgraph UP["上篇：一份 IR 由什么组成？一切都是 Operation，layout 写在类型里"]
        direction TB
        A1["<b>一份 IR 的样子</b><br/>• Operation、Region、Block、Value<br/>• 循环携带的值是 Block 参数，不用 φ"]
        A2["<b>op 的声明</b><br/>• 方言给 op、类型、属性分组<br/>• ODS：一段声明生成类与检查<br/>• pass 通过接口向 op 提问"]
        A3["<b>类型与 layout</b><br/>• layout 放在张量类型的 encoding 槽位<br/>• 类型不可变，换 layout 就要换新值"]
        A1 -->|"这些 op 从哪来"| A2
        A2 -->|"op 产出的值是什么类型"| A3
    end
    subgraph DOWN["下篇：怎样改这份 IR？类型不变用 pattern，类型一起变用 conversion"]
        direction TB
        B1["<b>pass 与手写遍历</b><br/>• pass 是容器，里面怎么改由你写<br/>• 最直接的写法：走一遍，见一个改一个"]
        B2["<b>pattern + greedy driver</b><br/>• 只写「匹配什么、换成什么」<br/>• 反复扫、折叠、删死代码由 driver 做"]
        B3["<b>dialect conversion</b><br/>• 声明哪些 op 合法、类型怎样变<br/>• 类型对不上处自动插转换"]
        B4["<b>用起来</b><br/>• 从 linalg.matmul 降到能运行的代码<br/>• 数据流框架：AxisInfo 的底座<br/>• 从 Passes.td 到 compiler.py"]
        B1 -->|"遍历、清理每次都要自己写"| B2
        B2 -->|"换掉值的类型，使用者也要跟着换"| B3
        B3 -->|"三种写法放进真实流水线"| B4
    end
    UP -->|"给 tt.load 加 layout 要换掉一串值，谁来换？"| DOWN
    classDef up fill:#e3f2fd,stroke:#1565c0,color:#222;
    classDef down fill:#e8f5e9,stroke:#2e7d32,color:#222;
    class A1,A2,A3 up;
    class B1,B2,B3,B4 down;
```

| 篇 | 回答的问题 | 读完能做的事 |
|---|---|---|
| 上（本篇） | 一份 MLIR 由什么组成？<br/>一个 op 怎样声明？ | 逐字段读懂通用形式<br/>读懂 `TritonOps.td` 里 `tt.load` 的定义<br/>说出 layout 存在哪里 |
| [下](/mlir-passes-pattern-rewriting-and-dialect-conversion.html) | 怎样改这份 IR？<br/>何时用 pattern，何时用 conversion？ | 判断一个 Triton pass 是哪种写法<br/>写一条 pattern<br/>读懂 `ConvertTritonToTritonGPU` |

Table: 《MLIR》两篇的分工

### 2. 本篇主线

本篇按**先看一份现成的 IR，再看它怎样声明，最后看 layout 放在哪**组织。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先用 sum 看一份 IR 由什么组成，再看 op 怎样声明、pass 怎样认识它，最后看 layout 写在类型里、读懂 tt.load 的定义
flowchart TB
    C2["<b>MLIR 为什么存在（第二章）</b><br/>• LLVM 只有一层中端 IR，各家前端自己再造一层<br/>• 造的时候重复写打印、验证、pass 管理<br/>• MLIR 把这些做成公用的，只让方言写内容"]
    subgraph GD["用 sum 看一份 IR：模块、函数、循环、加法都是 Operation（第三、四章）"]
        direction TB
        C3["<b>核心数据结构（第三章）</b><br/>• Operation 装 Region，Region 装 Block，Block 装 Operation<br/>• 通用形式把每个字段照原样打印出来<br/>• 一个值只有两种来源：op 的结果，或 Block 的参数"]
        C4["<b>Region 与控制流（第四章）</b><br/>• 循环携带的值就是 Block 参数：0、6、8、16<br/>• 展开成跳转后，Block 参数顶替了 φ<br/>• 核心问题第二问的答案"]
        C3 -->|"循环里的 acc 每轮都变，SSA 怎样表示"| C4
    end
    subgraph GS["op 怎样声明，pass 怎样认识它：声明一次，通用 pass 就能用（第五至七章）"]
        direction TB
        C5["<b>Dialect（第五章）</b><br/>• 一个前缀管一组 op、类型、属性<br/>• Triton 借用 arith、scf，自己定义 tt、ttg<br/>• a[i] 在 Triton 里是 tt.addptr 加 tt.load"]
        C6["<b>ODS（第六章）</b><br/>• 十几行声明生成五百多行 C++<br/>• 类、访问器、格式、约束检查自动生成<br/>• fold、verify 只生成声明，要手写"]
        C7["<b>Trait 与 Interface（第七章）</b><br/>• pass 不认名字，只向 op 提问<br/>• LICM 问四个问题，由三个接口回答<br/>• 循环保持 scf.for，这些问题才好答"]
        C5 -->|"方言里的一个 op 怎样写出来"| C6
        C6 -->|"声明里的 Pure 等标记给谁看"| C7
    end
    subgraph GT["layout 写在类型里：能读懂 tt.load 的定义（第八、九章）"]
        direction TB
        C8["<b>Type 与 Attribute（第八章）</b><br/>• tensor 类型留了一个 encoding 槽位，Triton 放 layout<br/>• 类型不可变，换 layout 就要换一个新值"]
        C9["<b>对照读 Triton（第九章）</b><br/>• 从一行 tt.load 读回它的定义<br/>• tt.dot、tt.reduce 的 layout 怎样定<br/>• TritonGPU 方言管模块属性"]
        C8 -->|"定义里哪几行在管 layout"| C9
    end
    C2 -->|"公用的部分由什么组成"| C3
    C4 -->|"scf、cf、arith 这些前缀是什么"| C5
    C7 -->|"op 说清了，还差它的值是什么类型"| C8
    classDef why fill:#fff3e0,stroke:#ef6c00,color:#222;
    classDef gd fill:#e3f2fd,stroke:#1565c0,color:#222;
    classDef gs fill:#e8f5e9,stroke:#2e7d32,color:#222;
    classDef gt fill:#f3e5f5,stroke:#6a1b9a,color:#222;
    class C2 why;
    class C3,C4 gd;
    class C5,C6,C7 gs;
    class C8,C9 gt;
```

**说明**：

- **MLIR 为什么存在**：每个需要更高抽象的前端都自己造一层 IR，重复实现打印、验证、pass；MLIR 把基础设施与内容分开（[第二章](#二mlir-为什么存在)）。
- **核心数据结构**：先逐字段读 `sum` 打印出来的样子，再看它在内存里怎样一层套一层（[第三章](#三核心数据结构)）。
- **Region 与控制流**：跟着 `acc` 走三轮循环，看它依次在哪四个位置；再展开成跳转，和 LLVM 的 φ 对比（[第四章](#四region-与控制流)）。
- **Dialect**：`sum` 用到哪些方言，Triton 借用哪些、自己定义哪些（[第五章](#五dialect)）。
- **ODS**：一段 TableGen 声明里，哪一行生成哪段 C++，哪些要自己手写（[第六章](#六ods一段声明生成什么)）。
- **Trait 与 Interface**：LICM 怎样在不认识任何 op 名字的情况下，决定谁能搬出循环（[第七章](#七trait-与-interface)）。
- **Type 与 Attribute**：layout 说的是谁拿哪几个元素，它放在张量类型的 encoding 槽位里（[第八章](#八type-与-attributelayout-的载体)）。
- **对照读 Triton**：从打印出来的一行 `tt.load` 读回它的完整定义（[第九章](#九对照读-triton)）。

前半篇的例子是[《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html)的 `sum` 函数，这次写成 MLIR。它把数组每个元素乘 2 再累加，`a = [3, 1, 4]`、`n = 3` 时返回 16，后面一直用这组数：

```mlir title="sum 函数的 MLIR 版本"
func.func @sum(%a: memref<?xi32>, %n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0 : i32
  %two = arith.constant 2 : i32
  %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (i32) {
    %v = memref.load %a[%i] : memref<?xi32>
    %m = arith.muli %v, %two : i32
    %acc2 = arith.addi %acc, %m : i32
    scf.yield %acc2 : i32
  }
  return %s : i32
}
```

后半篇换成 Triton 的 matmul kernel 里读矩阵 A 的 `tt.load`，在[第五章](#五dialect)交接。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | MLIR 为什么存在 | LLVM 单层 IR 的代价<br/>「基础设施」与「内容」分离 |
| 三 | 核心数据结构 | 逐字段读通用形式<br/>Operation、Region、Block 的包含关系<br/>两种属性<br/>Value 的两种来源<br/>Location |
| 四 | Region 与控制流 | 循环携带的值经过哪四个位置<br/>`scf → cf`，Block 参数与 φ 对照<br/>哪里能用哪个值 |
| 五 | Dialect | 一个方言包含什么<br/>`sum` 用到的方言<br/>Triton 借用与自定义的方言 |
| 六 | ODS | 声明一个 op<br/>自动生成的部分<br/>verifier<br/>要手写的部分<br/>汇编格式 |
| 七 | Trait 与 Interface | 为什么需要接口<br/>LICM 的四个问题<br/>`TritonLICM` 放宽了哪一问<br/>为什么保留 `scf` |
| 八 | Type 与 Attribute | layout 说的是什么<br/>encoding 槽位<br/>唯一化与不可变<br/>用 ODS 定义属性 |
| 九 | 对照读 Triton | `tt.load` 的完整定义<br/>`tt.dot` 与 `tt.reduce` 的结果 layout<br/>`TritonGPU_Dialect` |
| 十 | 本文小结 |  |
| 十一 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、MLIR 为什么存在

`sum` 的循环在 LLVM IR 里是几个基本块和一条往回跳的 `br`，想知道「这里有个循环」，pass 要从跳转关系里重新找。在 MLIR 里它就是一个 `scf.for`，一眼能看出来。前端都想保留这种高层结构，而 LLVM 只有一层中端 IR，放不下，于是各家自己造一层：Swift 的 SIL、Rust 的 MIR、Julia 的 SSA IR、TensorFlow 的 GraphDef 与 XLA 的 HLO、TVM 的 Relay 与 TIR、Glow 的两层 IR。

每一层都重新实现了同样的东西：文本打印与解析、验证器、pass manager、模式重写、位置信息、多线程。Chris Lattner 等人 2019 年提出 MLIR（Multi-Level Intermediate Representation），出发点是：**这些项目的「IR 基础设施」相同，不同的只是「IR 的内容」**。MLIR 把两者分开：

| 基础设施（MLIR 提供，所有方言共用） | 内容（每个方言自己定义） |
|---|---|
| `Operation` / `Value` / `Block` / `Region` 的数据结构与内存管理 | 有哪些 op、每个 op 的操作数 / 结果 / 属性 / region |
| 文本格式的打印与解析（通用形式免费；自定义格式按声明生成） | 每个 op 的自定义汇编格式 |
| 验证框架（`verify()` 递归调用每个 op 的 verifier） | 每个 op 的合法性条件 |
| Pass manager、pattern rewrite driver、dialect conversion、数据流分析框架 | 具体的 pass 与 pattern |
| 位置信息、诊断、多线程 pass 执行 | — |
| Trait / Interface 机制 | 每个 op 声明自己有哪些 trait、实现哪些 interface |

Table: MLIR 的基础设施与内容

所以 Triton 的编译器只写「内容」：`TritonOps.td` 声明 TTIR 的全部 op，`TritonGPUAttrDefs.td` 声明全部 layout，剩下的 C++ 主要是 pass 和 pattern。打印、解析、验证、`--mlir-print-ir-after-all`、lit 测试用的文本往返，都直接用 MLIR 的。

## 三、核心数据结构

### 1. 通用形式：把每个字段打印出来

#### 1.1 一行怎么读

同一个 op 有两种文本。**自定义汇编格式**是每个 op 自己声明的可读写法；**通用形式**是数据结构的逐字段打印，加 `--mlir-print-op-generic` 得到。`sum` 里的乘法，两种写法是：

```mlir title="同一条乘法的两种写法"
%m = arith.muli %v, %two : i32
%6 = "arith.muli"(%5, %3) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
```

| 通用形式里的一段 | 是什么 | 自定义格式里在哪 |
|---|---|---|
| `%6` | 结果。名字只为打印，重新编号后 `%m` 变成 `%6` | `%m` |
| `"arith.muli"` | op 的名字：方言 `arith`，助记符 `muli` | `arith.muli` |
| `(%5, %3)` | 操作数，按位置排 | `%v, %two` |
| `<{overflowFlags = …}>` | 固有属性：op 语义的一部分，这里说明没有「不会溢出」的保证 | 默认值，省略 |
| `(i32, i32) -> i32` | 每个操作数和每个结果的类型 | 三个类型必须相同，只写一个 `i32` |

Table: 通用形式逐段对照

写全了，语法是固定的：`结果 = "方言.名字"(操作数)[后继 Block] <{固有属性}> ({region}) {可丢弃属性} : 函数类型`。这条乘法没有后继、Region 和可丢弃属性，所以都没出现。

整个 `sum` 的通用形式：

```bash title="打印通用形式"
mlir-opt --mlir-print-op-generic sum.mlir
```

```mlir title="sum 的通用形式"
"builtin.module"() ({
  "func.func"() <{function_type = (memref<?xi32>, index) -> i32, sym_name = "sum"}> ({
  ^bb0(%arg0: memref<?xi32>, %arg1: index):
    %0 = "arith.constant"() <{value = 0 : index}> : () -> index
    %1 = "arith.constant"() <{value = 1 : index}> : () -> index
    %2 = "arith.constant"() <{value = 0 : i32}> : () -> i32
    %3 = "arith.constant"() <{value = 2 : i32}> : () -> i32
    %4 = "scf.for"(%0, %arg1, %1, %2) ({
    ^bb0(%arg2: index, %arg3: i32):
      %5 = "memref.load"(%arg0, %arg2) : (memref<?xi32>, index) -> i32
      %6 = "arith.muli"(%5, %3) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      %7 = "arith.addi"(%arg3, %6) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "scf.yield"(%7) : (i32) -> ()
    }) : (index, index, index, i32) -> i32
    "func.return"(%4) : (i32) -> ()
  }) : () -> ()
}) : () -> ()
```

#### 1.2 模块和函数也是 op

- `"builtin.module"()` 是最外层的 op：零个操作数、零个结果、一个 Region。
- `"func.func"()` 同样零个操作数、零个结果。函数名和函数类型是它的**属性**（`sym_name`、`function_type`），函数体是它的 Region。函数是一个带属性和 Region 的普通 op，没有专门的容器类。
- `^bb0(%arg0: memref<?xi32>, %arg1: index):` 是函数体第一个 Block 的标签和**参数**。函数的参数存在这里，不是 `func.func` 的操作数：外面看不到它们，函数体靠它们拿到输入。

#### 1.3 循环也是 op

`"scf.for"(%0, %arg1, %1, %2)` 有：

- 四个操作数：下界 `%0`、上界 `%arg1`、步长 `%1`、携带值的初值 `%2`；
- 一个结果 `%4`：循环结束时携带的值；
- 一个 Region：里面的 Block 有两个参数，`%arg2` 是归纳变量，`%arg3` 是本轮的 `acc`。

`acc` 的值怎样在这几处之间流动，[第四章](#四region-与控制流)展开。

#### 1.4 每个 Block 的最后一个 op

`"scf.yield"(%7)` 是 Block 的**终结 op**（terminator），决定控制流接下来去哪：`scf.yield` 把值交回父 op，`cf.br` 跳到别的 Block，`func.return` 返回。

Block 的最后一个 op 必须是终结 op，除非父 op 声明了 `NoTerminator`。`builtin.module` 就声明了它，所以上面最外层的 Block 里只有一个 `func.func`，末尾没有终结 op。

> [!NOTE] 不认识的方言也能解析
> 通用形式不需要方言的任何代码就能解析和打印：加 `-allow-unregistered-dialect`，`mlir-opt` 就接受没注册过的 op。lit 测试里偶尔见到的 `"unknown.op"()` 就是这样来的。同一份 IR 也可以存成二进制的 `.mlirbc`，内容与文本等价。

### 2. 包含关系

上面缩进的层次，对应四种对象的包含关系：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：MLIR 的包含关系：Operation 拥有 Region，Region 拥有 Block，Block 拥有 Operation，Value 是 OpResult 或 BlockArgument
flowchart TB
    op["<b>Operation</b><br/>• 名字（dialect.mnemonic）<br/>• 操作数 Value*<br/>• 结果 OpResult<br/>• 属性：固有的与可丢弃的<br/>• Region 列表<br/>• 后继 Block 列表<br/>• Location"]
    region["<b>Region</b><br/>• Block 的有序列表"]
    block["<b>Block</b><br/>• Block 参数（BlockArgument）<br/>• Operation 的有序列表"]
    value["<b>Value</b><br/>• OpResult（某个 Op 的第 i 个结果）<br/>• 或 BlockArgument（某个 Block 的第 i 个参数）"]
    type_["<b>Type</b><br/>• 每个 Value 有且只有一个"]
    attr["<b>Attribute</b><br/>• 编译期常量数据：整数、字符串、数组、类型、layout……"]
    op -- "0..n 个" --> region
    region -- "0..n 个" --> block
    block -- "0..n 个" --> op
    op -. "产生" .-> value
    block -. "参数是" .-> value
    value --> type_
    op -- "属性" --> attr
    type_ -. "可带" .-> attr

    classDef core fill:#dde9f7,stroke:#2e6da4,color:#222
    class op core
```

把 `sum` 代进去，就是下面这样。橙色的常量 `%3` 定义在函数的 Block 里，被循环体的 `arith.muli` 使用：

![sum 的 IR 在内存里怎样一层套一层](/img/in-post/mlir-ir-structure-dialects-and-ods-sum-in-memory.svg)

**Operation 是唯一的单位**。LLVM 有 Module、Function、BasicBlock、Instruction 四种不同的类；MLIR 里模块、函数、循环、加法都是 Operation，差别只在于有几个 Region、Region 里有什么。所以基础设施只需处理一种东西：pass manager 可以跑在任意一种 op 上，遍历（`walk`）可以从任意一个 op 开始递归。

函数声明（只有签名、没有函数体）的 Region 是空的，所以图里 Region 到 Block 写的是「0..n 个」。

### 3. 两种属性

属性分两种，差别在于**谁认识它**：

- **固有属性**（inherent attribute），写在 `<{…}>` 里：op 语义的一部分，在 op 的声明里就有。它存在 op 自带的 `Properties` 结构体里，用访问器读。
- **可丢弃属性**（discardable attribute），写在 `{…}` 里：任何人都可以往任何 op 上挂，op 自己不认识，pass 可以随手删。它存在一个字典里，按名字查。

给 `sum` 的乘法挂上一个 Triton 的提示，两种就同时出现了（这一行是为说明而拼的）：

```mlir title="同一个 op 上的两种属性"
%6 = "arith.muli"(%5, %3) <{overflowFlags = #arith.overflow<none>}> {tt.divisibility = 2 : i32} : (i32, i32) -> i32
```

| | `overflowFlags` | `tt.divisibility` |
|---|---|---|
| 谁定义 | `arith.muli` 自己 | Triton，`arith` 方言不知道它 |
| 存在哪 | `Properties` 结构体的字段 | 属性字典 |
| 怎样读 | `op.getOverflowFlags()` | `op->getAttr("tt.divisibility")` |
| 丢了会怎样 | op 的含义变了 | 程序仍然正确，只是少了一条优化信息 |

Table: 固有属性与可丢弃属性

`tt.divisibility = 2` 的意思是「这个值是 2 的倍数」，由分析 pass 使用，见[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)。

### 4. Value 的两种来源

`Value` 只有两种：某个 op 的结果（`OpResult`），或某个 Block 的参数（`BlockArgument`）。结构图里的绿色和蓝色就是这两种。

- `%6` 是 `arith.muli` 的结果，`%6` 的 `getDefiningOp()` 返回这个 `muli`；
- `%arg3` 是循环体 Block 的参数，没有哪个 op 产生它，`getDefiningOp()` 返回空。

没有「变量」，也没有「内存位置」这种值：`%arg0` 是一个 memref 值，它指向的那片内存不是 Value。每个 Value 恰好被定义一次，这是 SSA 的要求。

谁用了这个值，记在 Value 自己身上：`value.getUses()`、`value.getUsers()`、`value.replaceAllUsesWith(other)`。Triton 前端里的 `iv_placeholder.replace_all_uses_with(iv)`（[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)）就是最后这个方法的 Python 绑定。

### 5. Location

每个 op 都带一个 `Location`，记录它来自源代码的哪里。默认不打印，加 `--mlir-print-debuginfo` 才显示成 `loc(...)`。常见的几种：

- `FileLineColLoc`：文件、行、列；
- `NameLoc`：一个名字加内层位置，Triton 用它记 Python 变量名；
- `CallSiteLoc`：内联时记调用链；
- `FusedLoc`：多个位置合并成一个；
- `UnknownLoc`：不知道来自哪里。

pass 改写 op 时要把旧位置传给新 op，写法是 `Op::create(rewriter, op.getLoc(), …)`；错误诊断 `op->emitError()` 会自动带上它。

## 四、Region 与控制流

### 1. 循环携带的值怎样流转

`acc` 每轮都变，而 SSA 里每个值只定义一次。`scf.for` 的办法是让它依次出现在四个位置上，每个位置都是一个单独的值：

![循环携带的值经过的四个位置，代入三轮](/img/in-post/mlir-ir-structure-dialects-and-ods-loop-carried-values.svg)

对着 `sum` 的代码看：

- **① 初值**：`iter_args(%acc = %zero)` 里的 `%zero`，是 `scf.for` 的操作数，值是 0；
- **② Block 参数**：`%acc`，每轮开始时由上一轮的结果填上，三轮分别是 0、6、8；
- **③ yield 的操作数**：`scf.yield %acc2`，每轮结束时交出去，三轮分别是 6、8、16；
- **④ `scf.for` 的结果**：`%s`，最后一轮交出的 16。

`n = 0` 时循环一次都不跑，初值直接成为结果，`sum` 返回 0。

### 2. 展开成跳转之后

#### 2.1 每条跳转都带实参

`--convert-scf-to-cf` 把 `scf.for` 展开成 Block 和跳转：

```mlir title="convert-scf-to-cf 之后的 sum"
func.func @sum(%arg0: memref<?xi32>, %arg1: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c0_i32 = arith.constant 0 : i32
  %c2_i32 = arith.constant 2 : i32
  cf.br ^bb1(%c0, %c0_i32 : index, i32)          // ① 第一次进入，带初值
^bb1(%0: index, %1: i32):  // 2 preds: ^bb0, ^bb2   // ② i 和 acc 是 Block 参数
  %2 = arith.cmpi slt, %0, %arg1 : index
  cf.cond_br %2, ^bb2, ^bb3
^bb2:  // pred: ^bb1
  %3 = memref.load %arg0[%0] : memref<?xi32>
  %4 = arith.muli %3, %c2_i32 : i32
  %5 = arith.addi %1, %4 : i32
  %6 = arith.addi %0, %c1 : index
  cf.br ^bb1(%6, %5 : index, i32)               // ③ 跳回去，带新值
^bb3:  // pred: ^bb1
  return %1 : i32
}
```

`^bb1` 有两个前驱：第一次从 `^bb0` 进来，`%1` 收到 0；以后从 `^bb2` 跳回来，`%1` 收到 `%5`，也就是 6、8、16。收到 16 的那一次，`%0` 是 3，比较失败，跳到 `^bb3` 返回 16。

#### 2.2 和 LLVM 的 φ 对照

[《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html)里，`mem2reg` 之后的 LLVM IR 用两条 φ 表示同样的两个值：

```text title="sum 在 LLVM IR 里的两条 φ"
%s.0 = phi i32 [ 0, %entry ], [ %add, %for.inc ]
%i.0 = phi i32 [ 0, %entry ], [ %inc, %for.inc ]
```

把 `acc` 那一条和 MLIR 的版本并排：

![同一个 acc，φ 与 Block 参数的写法](/img/in-post/mlir-ir-structure-dialects-and-ods-phi-vs-block-args.svg)

两边的信息完全一样，差别在**放在哪里**：φ 把「从哪个前驱来就取哪个值」集中写在汇合的 Block 开头；MLIR 把它拆开，写在每个前驱自己的跳转指令上。

#### 2.3 为什么选 Block 参数

三条理由，合起来就是核心问题第二问的答案：

1. **φ 是要特殊对待的指令**。它必须排在 Block 最前面；同一个 Block 的多条 φ 是同时赋值，不能按顺序解释；它的操作数还要引用前驱 Block。每个处理指令的 pass 都要为它写特例。Block 参数不是指令，遍历普通 op 时遇不到它，只有处理跳转的代码要关心实参。
2. **和函数参数、循环参数是同一个机制**。`func.func` 的参数是入口 Block 的参数，`scf.for` 的归纳变量和 `iter_args` 是循环体 Block 的参数，`cf.br` 传的实参也落在目标 Block 的参数上，C++ 里都是 `BlockArgument`。
3. **结构化的循环用不着在 CFG 里标出汇合点**。`scf.for` 里，值只在进入循环体和离开循环时汇合，四个位置已经写清。到 `scf → cf` 之后，才需要 Block 参数承担 φ 的角色，而那一步是机械的替换。

> [!NOTE] Triton 前端里的同一个机制
> [《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)里会看到第 2 条的实例。翻译 `for` 时，前端从循环体 Block 的参数里取出携带值；翻译含 `return` 的 `if` 时，前端给汇合的 Block 加参数，再从参数里取出合并后的变量。两处用的都是 Block 的 `arg(i)`。

### 3. 哪里能用哪个值

`sum` 的循环体里用到了外面定义的 `%two`。规则有两条：

- **里面的 Region 能用外面定义的值**。循环体用 `%two`、`%a` 都合法。同一个 Block 里，先定义后使用；跨 Block 时，定义处必须支配使用处。
- **带 `IsolatedFromAbove` 的 op 是一道墙**。`func.func` 带这个 trait，函数体不能用函数外的值，要用只能作为参数传进来。这样各个函数互不牵连，pass manager 才能并行处理它们。

MLIR 的 `DominanceInfo` 判断「值 A 在位置 B 能不能用」时，会沿着 Region 一层层往外走。

> [!NOTE] 两种 Region：SSACFG 与 graph
> 函数体和循环体是 **SSACFG region**：Block 用终结 op 连成控制流图，op 按顺序执行。另一种是 **graph region**，Block 里的 op 没有先后顺序，一个 op 可以用写在它后面的 op 定义的值。`builtin.module` 的 Region 就是 graph region，所以模块里函数谁先谁后都可以。

一个 Region 能有几个 Block，也由父 op 决定：`func.func` 可以有很多个，`cf.br` 在它们之间跳；`scf.for` 声明了 `SingleBlock`，循环体只能有一个。

## 五、Dialect

### 1. 一个方言包含什么

Dialect 是一个命名空间加三组东西：Op、Type、Attribute。前缀就是方言名：

- `arith.addi` 是 `arith` 方言的 op；
- `!tt.ptr<bf16>` 是 `tt` 方言的类型，类型前面是 `!`；
- `#ttg.blocked<…>` 是 `ttg` 方言的属性，属性前面是 `#`。

一个 `MLIRContext` 里注册了哪些方言，决定它能解析和验证哪些 op。Triton 编译前调用的 `ir.load_dialects(context)` 与 `backend.load_dialects(context)` 做的就是注册（[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)）。

方言还可以声明 `dependentDialects`：我会用到哪些别的方言，加载我时一起加载。`ttg` 声明了 `tt` 与 `gpu`。如果 pass 要建某个方言的 op，而这个方言没有加载，就会在建 op 时报错，所以 pass 也要声明 `getDependentDialects`。

### 2. `sum` 用到的方言

`sum` 只有十来行，已经用到五个方言，展开成跳转后再多一个：

| `sum` 里的 op | 方言 | 管什么 |
|---|---|---|
| 最外层的 `module` | `builtin` | 模块，以及 `i32`、`index`、`tensor`、`memref` 等内建类型 |
| `func.func`、`return` | `func` | 函数 |
| `arith.constant`、`arith.muli`、`arith.addi` | `arith` | 整数与浮点算术 |
| `scf.for`、`scf.yield` | `scf` | 结构化控制流 |
| `memref.load` | `memref` | 读写一段内存 |
| `cf.br`、`cf.cond_br` | `cf` | 展开之后的跳转 |

Table: sum 用到的方言

#### 从 `a[i]` 到 `tt.load`

`sum` 里的 `%v = memref.load %a[%i]` 一次取 1 个数。Triton 的 matmul kernel 里，读矩阵 A 的一块也是「算地址、取数」，不过分成两个 op，而且一次处理一整个张量：

```mlir title="matmul kernel 里读 A 的两行（值名简化）"
%a_ptrs = tt.addptr %base, %offs : tensor<128x32x!tt.ptr<bf16>>, tensor<128x32xi32>
%a = tt.load %a_ptrs : tensor<128x32x!tt.ptr<bf16>>
```

- `tt.addptr`：基址加偏移，算出 128 × 32 = 4096 个地址，结果是一个元素为指针的张量；
- `tt.load`：按这 4096 个地址取数，得到 `tensor<128x32xbf16>`。

`tt` 是 Triton 自己的方言，`tensor` 是内建类型，`arith` 仍然负责算偏移。后半篇就跟着这两行走：下一章声明一个简化版的 `addptr`，第八章讲 `%a` 的类型，第九章读 `tt.load` 的完整定义。

### 3. Triton 借用的与自己定义的

MLIR 自带几十个方言，Triton 用到的：

| 方言 | 内容 | 在 Triton 流水线里 |
|---|---|---|
| `builtin` | `module`、`unrealized_conversion_cast`<br/>内建类型：`i32`、`f32`、`tensor`、`memref`、`vector`、`index`、函数类型<br/>内建属性 | 无处不在；`tensor<128x32xbf16, #blocked>` 是内建的 `RankedTensorType` 带一个方言属性 |
| `func` | `func.func`、`func.call`、`func.return` | Triton 用自己的 `tt.func` / `tt.call` / `tt.return`（为了挂 Triton 特有的参数属性与调用约定），结构相同 |
| `arith` | 整数 / 浮点算术、比较、`select`、类型转换、常量 | TTIR / TTGIR 里的大部分数值运算；`arith` 的 op 允许作用在 tensor 上，Triton 直接用 |
| `math` | `exp`、`log`、`sqrt`、`sin`…… | `tl.exp` 等 |
| `scf` | 结构化控制流：`for`、`if`、`while`、`yield`、`index_switch` | 前端生成；一直保留到 `make_llir` 的 `scf-to-cf` |
| `cf` | 非结构化控制流：`br`、`cond_br`、`switch` | 有 `return` 的 `if`；`scf-to-cf` 之后全部是它 |
| `ub` | `poison` | 前端的归纳变量占位 |
| `gpu` | GPU 抽象：`thread_id`、`block_id`、`barrier`、`shuffle`、`launch` | 只用到少量 op，如取线程号的 `gpu.thread_id`；`ttg` 方言依赖它 |
| `nvvm` | NVIDIA 特有：`nvvm.read.ptx.sreg.tid.x`、`nvvm.barrier`、`nvvm.shfl.sync`、`nvvm.mma.sync`、`nvvm.cp.async.*`、`nvvm.wgmma.*` | `TritonGPUToLLVM` 的目标之一；`nvvm → llvm` 是 `make_llir` 的一步 |
| `llvm` | LLVM IR 的 MLIR 镜像：`llvm.func`、`llvm.getelementptr`、`llvm.load`、`llvm.inline_asm`、`!llvm.struct<…>`、`!llvm.ptr<3>` | `TritonGPUToLLVM` 的主要目标；`translateModuleToLLVMIR` 把它变成真正的 LLVM IR（[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)） |
| `linalg`、`tensor`、`memref`、`vector`、`affine` | 张量 / 缓冲区 / 向量层的通用方言 | Triton **不用**：它有自己的张量语义（块级 + layout），这是 Triton 与 IREE / torch-mlir 路线的分叉点；本文用 `memref` 只为演示 |

Table: Triton 用到的 MLIR 标准方言

Triton 自己的方言：

| 方言 | 前缀 | 内容 | 出现在 |
|---|---|---|---|
| Triton | `tt` | 块级张量 op，无 layout | TTIR、TTGIR（TTGIR 里 `tt.load` 仍是 `tt.load`，只是类型带了 layout） |
| TritonGPU | `ttg` | layout 属性（`#ttg.blocked`…）、`convert_layout`<br/>shared memory（`local_alloc` / `local_load`、`memdesc` 类型）<br/>异步拷贝、`warp_specialize` | TTGIR |
| TritonNvidiaGPU | `ttng` | Hopper / Blackwell 特有：TMA、`warp_group_dot`（wgmma）、`mbarrier`、TMEM、`tcgen05` | TTGIR（NVIDIA 后端） |
| NVGPU | `nvg` | `TritonGPUToLLVM` 的中间产物：几条需要特殊 lowering 的 PTX 指令的 op 形式 | `make_llir` 内部 |
| NVWS | `nvws` | NVIDIA 后端 warp specialization 过程中用的 op | TTGIR（NVIDIA 后端） |
| Gluon | `gluon` | 显式 layout 语言的 op（`set_auto_layout` 等） | Gluon 路径 |
| TritonInstrument | `tti` | ConSan / FpSan / GSan 的插桩 op | 开 sanitizer 时 |
| TritonAMDGPU | `amdg` | AMD 后端特有的 op | AMD 后端 |

Table: Triton 自己的方言

`tt`、`ttg`、`ttng`、`gluon`、`tti` 定义在 `include/triton/Dialect/`，`nvg`、`nvws` 定义在 `third_party/nvidia/`，`amdg` 定义在 `third_party/amd/`。

## 六、ODS：一段声明生成什么

### 1. 声明一个 op

ODS（Operation Definition Specification）是 MLIR 声明 op 的方式，用的语言是 LLVM 的 **TableGen**。TableGen 描述的是记录（record）：先定义带字段的类，再实例化成记录，由 `mlir-tblgen` 读取记录、生成 C++。LLVM 用它声明指令集和寄存器；MLIR 用它声明 op、type、attribute、interface、pass 和一部分 pattern。

下面声明一个最小的方言和一个 op。`toy.addptr` 是 `tt.addptr` 的简化版：去掉了 `Elementwise` 和 `SameOperandsAndResultEncoding` 两个 trait，类型也放宽或收窄成了 MLIR 自带的约束。

```text title="toy/ToyOps.td：最小方言与 op"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Toy_Dialect : Dialect {
  let name = "toy";
  let cppNamespace = "::toy";
}

class Toy_Op<string mnemonic, list<Trait> traits = []> : Op<Toy_Dialect, mnemonic, traits>;

def Toy_AddPtrOp : Toy_Op<"addptr", [Pure, SameOperandsAndResultShape,
                                      TypesMatchWith<"result type matches ptr", "result", "ptr", "$_self">]> {
  let summary = "pointer plus element offset";
  let arguments = (ins AnyType:$ptr, AnyInteger:$offset);          // ① 操作数与属性
  let results = (outs AnyType:$result);                              // ② 结果
  let assemblyFormat = "$ptr `,` $offset attr-dict `:` type($result) `,` type($offset)";   // ③ 文本格式
  let hasFolder = 1;                                                 // ④ 要手写 fold()
}
```

> [!NOTE] Java 经验参照：又一个「写声明、生成代码」的构建步骤
> 这套东西 Java 工程师做过：Lombok 的 `@Data`、MapStruct 的 `@Mapper`、Dagger 的 `@Component`，都是在构建期由注解处理器生成代码，编译进同一个产物；IDE 要装插件才跳得过去，构建没跑就满屏红。ODS 是同一件事换了一种写法：声明写在一门单独的语言（TableGen）里，由 `mlir-tblgen` 生成 `.h.inc` / `.cpp.inc`，文本包含进 C++。
> 不同有两处。一是**生成的代码是要读的**：Lombok 生成的 getter 没什么好看的，而一个 op 的约束检查、访问器、汇编格式解析器只存在于 `.inc` 里。读 Triton 源码时找不到某个方法的定义，先去构建目录里找 `.inc`。二是**声明会影响别的代码**：ODS 里一行 `Pure`，决定的是 CSE、DCE、LICM 会不会动这个 op；注解处理器很少有这种跨全局的影响力。

### 2. 自动生成的部分

用 `mlir-tblgen` 生成声明与定义，十几行 ODS 变成五百多行 C++：

```bash title="用 mlir-tblgen 生成声明与定义"
mlir-tblgen -gen-op-decls -I <LLVM 安装目录>/include toy/ToyOps.td > toy/ToyOps.h.inc    # 202 行
mlir-tblgen -gen-op-defs  -I <LLVM 安装目录>/include toy/ToyOps.td > toy/ToyOps.cpp.inc  # 311 行
```

哪一行声明生成哪一段代码：

![五行声明各自生成什么](/img/in-post/mlir-ir-structure-dialects-and-ods-ods-declaration-to-code.svg)

| ODS 字段 | 生成什么 |
|---|---|
| `Op<Toy_Dialect, "addptr", [...]>` | `class AddPtrOp : public ::mlir::Op<AddPtrOp, Trait1, Trait2, …>`<br/>`getOperationName()` 返回 `"toy.addptr"` |
| ① `arguments = (ins AnyType:$ptr, AnyInteger:$offset)` | 访问器 `getPtr()`、`getOffset()`（返回 `TypedValue<Type>` / `TypedValue<IntegerType>`）<br/>`odsIndex_ptr = 0`<br/>类型约束进入 `verifyInvariants` |
| ② `results = (outs AnyType:$result)` | `getResult()`；`OneResult` trait 自动加上 |
| 属性（本例没有；如 `I32Attr:$axis`） | `getAxis()` / `setAxis()`<br/>属性名列表 `getAttributeNames()`<br/>进入 `Properties` 结构体 |
| ③ `assemblyFormat` | `parse(OpAsmParser&, OperationState&)` 与 `print(OpAsmPrinter&)` 的完整实现 |
| trait 列表 | 作为 `::mlir::Op<…>` 的模板参数 |
| `TypesMatchWith<…>` 等约束 | `verifyInvariantsImpl()` 里的检查代码 |
| 若干 `create(...)` 与 `build(...)` 重载 | 建 op 用：`AddPtrOp::create(builder, loc, resultType, ptr, offset)`，内部调用 `build` |
| `Adaptor` / `GenericAdaptor<RangeT>` | 一个「只有操作数与属性、没有 Operation」的视图。换类型时，pattern 靠它拿到**已经转换好的**操作数，[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)会用到 |

Table: ODS 字段与生成物

生成的类头（节选）：

```cpp title="生成的 AddPtrOp 类头（节选）"
class AddPtrOp : public ::mlir::Op<AddPtrOp,
    ::mlir::OpTrait::ZeroRegions, ::mlir::OpTrait::OneResult,
    ::mlir::OpTrait::OneTypedResult<::mlir::Type>::Impl, ::mlir::OpTrait::ZeroSuccessors,
    ::mlir::OpTrait::NOperands<2>::Impl, ::mlir::OpTrait::OpInvariants,
    ::mlir::ConditionallySpeculatable::Trait, ::mlir::OpTrait::AlwaysSpeculatableImplTrait,
    ::mlir::MemoryEffectOpInterface::Trait,                    // ← Pure 展开成这三个
    ::mlir::OpTrait::SameOperandsAndResultShape> {
public:
  using Op::Op;
  using Adaptor = AddPtrOpAdaptor;
  using FoldAdaptor = GenericAdaptor<::llvm::ArrayRef<::mlir::Attribute>>;
  static constexpr int odsIndex_ptr = 0;
  static constexpr int odsIndex_offset = 1;
  static constexpr ::llvm::StringLiteral getOperationName() { return ::llvm::StringLiteral("toy.addptr"); }
  ::mlir::TypedValue<::mlir::Type> getPtr() { ... }
  ::mlir::TypedValue<::mlir::IntegerType> getOffset() { ... }
  static void build(::mlir::OpBuilder &odsBuilder, ::mlir::OperationState &odsState,
                    ::mlir::Type result, ::mlir::Value ptr, ::mlir::Value offset);
  static AddPtrOp create(::mlir::OpBuilder &builder, ::mlir::Location location,
                         ::mlir::Type result, ::mlir::Value ptr, ::mlir::Value offset);
  ::llvm::LogicalResult verifyInvariants();
  ::mlir::OpFoldResult fold(FoldAdaptor adaptor);
  static ::mlir::ParseResult parse(::mlir::OpAsmParser &parser, ::mlir::OperationState &result);
  void print(::mlir::OpAsmPrinter &_odsPrinter);
  ...
};
```

**说明**：

- **`AddPtrOp` 不持有数据**。它只包着一个 `Operation*`，`getPtr()` 就是 `getOperation()->getOperand(0)`。`dyn_cast<AddPtrOp>(op)` 看一眼 `op->getName()`，名字对就把同一个指针换个类型还回来，不复制任何东西。Triton 源码里到处是 `if (auto load = dyn_cast<tt::LoadOp>(op))`，做的是把一个泛型 `Operation*` 当成具体的 op 来用。
- **trait 是模板参数**。`Op<AddPtrOp, …>` 把子类自己当作模板参数传给基类，这种写法叫 CRTP；基类和 trait 因此能在编译期知道子类是谁，不需要虚函数。`Pure` 展开成三个 trait；`OneResult`、`NOperands<2>` 是从 `arguments` / `results` 推出来的。

> [!NOTE] 建 op 的旧写法
> 早一些的代码和教程写 `builder.create<AddPtrOp>(loc, …)`。LLVM 23 里它已经标为弃用，新写法是 `AddPtrOp::create(builder, loc, …)`，参数相同，只是 builder 挪到第一个。

### 3. 生成的 verifier

声明里的约束，在两个地方检查：

- **写在 `arguments` / `results` 里的类型约束，以及 `TypesMatchWith`**：展开成 `verifyInvariantsImpl()` 里的代码；
- **`SameOperandsAndResultShape` 这类 C++ 自带的 trait**：由 trait 类自己的 `verifyTrait` 检查，不出现在生成的代码里。

```cpp title="生成的 verifyInvariantsImpl"
::llvm::LogicalResult AddPtrOp::verifyInvariantsImpl() {
  {
    unsigned index = 0; (void)index;
    auto valueGroup0 = getODSOperands(0);
    for (auto v : valueGroup0) {
      if (::mlir::failed(__mlir_ods_local_type_constraint_ToyOps1(*this, v.getType(), "operand", index++)))
        return ::mlir::failure();
    }
    auto valueGroup1 = getODSOperands(1);
    for (auto v : valueGroup1) {
      if (::mlir::failed(__mlir_ods_local_type_constraint_ToyOps2(*this, v.getType(), "operand", index++)))
        return ::mlir::failure();
    }
  }
  ...
}
```

两个会被拦下的例子：

| 写错的 op | 哪条约束不满足 | 谁检查 |
|---|---|---|
| `toy.addptr`，偏移是 `f32` | `AnyInteger:$offset` | `verifyInvariantsImpl()` |
| `tt.addptr`，指针张量 128 × 32，偏移张量 64 × 32 | `SameOperandsAndResultShape` | trait 的 `verifyTrait` |

Table: 两处检查各拦什么

`module.verify()` 递归检查每个 op，既跑这些自动生成的约束，也跑手写的 `verify`。Triton 前端的 `ast_to_ttir` 最后一步就调用它。

> [!NOTE] 什么时候会真的碰到 verifier 报错
> `tl.load` 的 mask 与指针 shape 不同，在 Python 层就处理了：`semantic.py` 先把 mask 广播到指针的 shape，广播不了直接抛错，到不了 verifier。会碰到的是另外两种情况：手改过的 `.ttir` 文件，以及 pass 改写时漏换了某个操作数的类型。`triton-opt` 默认在每个 pass 之后都跑一次 verifier（`-verify-each`），pass 写错时，这是最早的报警。

### 4. 要手写的部分

`has*` 开头的开关只生成函数声明，函数体要在 `.cpp` 里自己写：

| 开关 | 生成的声明 | 手写什么 |
|---|---|---|
| ④ `hasFolder = 1` | `OpFoldResult fold(FoldAdaptor)` | 这个 op 能不能直接化简成一个已有的值或常量 |
| `hasVerifier = 1` | `LogicalResult verify()` | 声明表达不了的合法性条件 |
| `hasCanonicalizer = 1` | `getCanonicalizationPatterns(…)` | 注册几条化简用的 pattern |

Table: 只生成声明的开关

`tt.addptr` 的 `fold` 是个完整的例子：偏移是 0，结果就是原来的指针，这个 op 可以去掉。

```cpp title="AddPtrOp::fold（lib/Dialect/Triton/IR/Ops.cpp）"
OpFoldResult AddPtrOp::fold(FoldAdaptor adaptor) {
  // addptr(ptr, 0) -> ptr
  if (matchPattern(adaptor.getOffset(), m_Zero())) {
    return getPtr();
  }
  return {};
}
```

返回空表示折不动。谁来调用 `fold`、`verify` 之外的这两个函数，是[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)的内容。

### 5. 自定义汇编格式

`assemblyFormat` 是一个小型 DSL，同时生成 `parse` 和 `print`，保证往返一致。`toy.addptr` 的格式和它打印出来的一行，逐段对应：

```text title="格式与打印结果"
$ptr   `,`   $offset   attr-dict   `:`   type($result)   `,`   type($offset)
%base   ,    %off                   :    !llvm.ptr        ,    i64
```

- `$名字`：打印这个操作数或属性；
- 反引号里：原样输出的字面量；
- `type(…)`：打印类型。`ptr` 的类型没有写，因为 `TypesMatchWith` 说它与 `result` 相同，解析时能推出来；
- `attr-dict`：剩余的属性，这里没有，所以空着；
- `(…^)?`：可选的一段；
- `oilist(…)`：几段可选内容，次序任意。

格式太复杂时改用 `hasCustomAssemblyFormat = 1`，自己手写 `parse` / `print`。`scf.for` 那种 `%i = %lb to %ub step %s iter_args(...)` 的写法就是手写的。

## 七、Trait 与 Interface

### 1. 为什么需要它们

`sum` 的循环里如果有一条 `%k = arith.muli %x, %y`，`%x`、`%y` 都来自循环外，那么每一轮算出来都一样，应该搬到循环外只算一次。做这件事的 pass 叫**循环不变量外提**（LICM）。

最直接的写法是认名字：`if (isa<arith::MulIOp>(op)) … else if (isa<arith::AddIOp>(op)) …`。问题是 MLIR 有几十个方言，还不断有新的，列不完；Triton 的 `tt.addptr` 也不会出现在 MLIR 自带的 pass 里。

MLIR 的办法是反过来：pass 只提问题，由 op 自己回答。回答的方式有两种：

- **Trait**：编译期的静态性质，写在类型里，查法是 `op->hasTrait<OpTrait::IsTerminator>()`。它表示「这个 op 满足某个不变量」。
- **Interface**：一组运行时可以调用的方法。op 实现了它，pass 就能用 `dyn_cast<SomeInterface>(op)` 拿到接口视图，再调用方法。它表示「这个 op 能回答某类问题」。

| 名称 | 类型 | 含义 | 谁在用 |
|---|---|---|---|
| `Pure` | trait 组合 | 无内存副作用，且总是可以提前执行（= `NoMemoryEffect` + `AlwaysSpeculatable`） | CSE、DCE、LICM、canonicalize：可以自由删、合并、移动 |
| `NoMemoryEffect` | interface 的一种实现 | 不读不写内存 | 同上 |
| `MemoryEffectsOpInterface`（C++ 里叫 `MemoryEffectOpInterface`） | interface | `getEffects()` 返回读 / 写 / 分配 / 释放哪些**资源**<br/>资源可以是具体的 memref 值，也可以是方言定义的抽象资源，如 Triton 的 `GlobalMemory` | LICM 判断 load 能不能外提<br/>DCE 判断 store 不能删<br/>调度判断两个 op 能不能交换 |
| `RecursiveMemoryEffects` | trait | 本 op 的副作用等于其 Region 内所有 op 的副作用之和 | `scf.for`、`scf.if`：循环有没有副作用取决于循环体 |
| `ConditionallySpeculatable` | interface | 能不能在原本不会执行的路径上提前执行（除零、越界读不能） | LICM：外提之后，循环一次不跑也会执行它 |
| `Commutative` | trait | 操作数可交换 | canonicalize 把常量挪到右边，CSE 认为 `a+b` 与 `b+a` 相同 |
| `SameOperandsAndResultType` / `SameOperandsAndResultShape` / `Elementwise` | trait | 类型 / 形状约束；逐元素 | verifier；`Elementwise` 让 Triton 的 `ReorderBroadcast` 知道哪些 op 可以与 broadcast 交换 |
| `InferTypeOpInterface` | interface | `inferReturnTypes(...)` 从操作数算结果类型 | builder 可以省略结果类型；换了操作数类型后可以重算结果类型 |
| `IsTerminator` / `ReturnLike` | trait | Block 末尾的 op；把值交给父 op | 控制流分析 |
| `SingleBlock` / `SingleBlockImplicitTerminator<YieldOp>` | trait | Region 只有一个 Block；末尾隐含 yield | `scf.for`、`tt.reduce` |
| `IsolatedFromAbove` | trait | Region 内不能引用 Region 外的 Value | `func.func`、`builtin.module`：pass manager 可以并行处理各函数 |
| `LoopLikeOpInterface` | interface | `getLoopRegions()`、`getLoopInductionVars()`、`getRegionIterArgs()`、`getYieldedValues()`、`isDefinedOutsideOfLoop(value)`、`moveOutOfLoop(op)` | LICM |
| `RegionBranchOpInterface` | interface | 控制流怎样进出各 Region：初值和 yield 的值都流进 Block 参数，最后流到 op 的结果 | 数据流分析框架（[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)靠它处理循环） |
| `DotOpInterface`（Triton） | interface | `tt.dot` 与 `tt.dot_scaled` 共有的 `verifyDims` 等 | `AccelerateMatmul` 统一处理两种 dot |

Table: Triton 用到的 trait 与 interface

> [!NOTE] Java 经验参照：Trait 像标记接口，Interface 就是接口，但能事后加
> 这一栏对应得很整齐：`IsTerminator`、`Commutative` 这类 trait 相当于 `Serializable`、`RandomAccess` 这种标记接口，不带方法，只声明「我满足某个不变量」，由别人的代码据此改变行为；`MemoryEffectsOpInterface`、`LoopLikeOpInterface` 是货真价实的接口，pass 调 `dyn_cast` 拿到接口视图再调方法。pass 依赖接口而不是具体 op，就是面向接口编程那一条，收益更大：一个 LICM 能搬动任何方言的循环，包括它写出来时还不存在的方言。
> 不成立的地方是扩展方向。Java 里一个类实现了哪些接口，在类定义处就写死了，第三方想加只能包一层适配器；MLIR 允许**事后**给别人的 op 或类型挂上接口实现（external model，在方言注册时注入）。Triton 的 `ttg` 方言初始化时，就给内建的 `RankedTensorType` 挂了自己的接口实现 `TensorModel`，不必改 MLIR 的代码。

> [!NOTE] 方言级的接口
> 整个方言也可以实现接口，回答与具体 op 无关的问题：
> - `DialectInlinerInterface`：这个方言的函数和 op 能不能内联。Triton 的回答是都可以，标了 `noinline` 的函数除外；
> - `OpAsmDialectInterface`：打印时怎样给属性起别名。IR 文件头的 `#blocked = …` 就来自它，下一章会看到。

### 2. LICM 跑出来的结果

回答核心问题的第一问。拿 `sum` 改一个版本：乘数从常量 2 换成参数 `%x * %y`，每轮再读同一个地址 `q[idx]`，把两者之和累加起来：

```mlir title="LICM 的输入"
func.func @licm_read_only(%q: memref<?xi32>, %idx: index, %n: index, %x: i32, %y: i32) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0 : i32
  %result = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> (i32) {
    %inv = arith.muli %x, %y : i32
    %v = memref.load %q[%idx] : memref<?xi32>
    %s = arith.addi %inv, %v : i32
    %next = arith.addi %acc, %s : i32
    scf.yield %next : i32
  }
  return %result : i32
}
```

`%inv` 和 `%v` 每一轮都一样，看起来都该搬出去。`mlir-opt --loop-invariant-code-motion` 的结果：

```mlir title="LICM 的结果（循环部分）"
%0 = arith.muli %arg3, %arg4 : i32               // 搬出来了
%1 = scf.for %arg5 = %c0 to %arg2 step %c1 iter_args(%arg6 = %c0_i32) -> (i32) {
  %2 = memref.load %arg0[%arg1] : memref<?xi32>  // 没有搬
  %3 = arith.addi %0, %2 : i32
  %4 = arith.addi %arg6, %3 : i32
  scf.yield %4 : i32
}
```

乘法出去了，load 留在循环里。循环里一条写内存的 op 都没有，load 仍然不动。原因在下面第三问。

### 3. LICM 问的四个问题

LICM 的实现里没有出现 `scf::ForOp` 或 `arith::MulIOp`。它对着循环和循环体里的每个 op 问四个问题，由三个接口回答。

#### 3.1 循环在哪

`LoopLikeOpInterface` 回答。`scf.for` 实现了它，LICM 用 `getLoopRegions()` 拿到循环体，不用像 LLVM 那样从 CFG 上找回边和自然循环。

#### 3.2 操作数都定义在循环外吗

还是 `LoopLikeOpInterface`，方法是 `isDefinedOutsideOfLoop(value)`。

- `%inv` 的操作数 `%x`、`%y` 是函数参数，在循环外；
- `%next` 用到 `%acc`，它是循环体 Block 的参数，在循环内，不能搬。

一个 op 搬出去之后，用到它结果的 op 会重新检查一遍。`%s = %inv + %v` 里，`%inv` 已经在外面了，但 `%v` 还在里面，所以 `%s` 也留下。

#### 3.3 有没有内存效应

`MemoryEffectsOpInterface` 回答。

- `arith.muli` 没有内存效应，通过；
- `memref.load` 报告「读 `%q`」，不通过。

通用 LICM 只搬**没有内存效应**的 op，只看这个 op 自己，不看循环里别的 op。它不做别名分析，所以干脆一律不搬 load。这是保守的做法：不会错，但会漏掉能搬的（[《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html)讲过搬 load 需要什么条件）。

#### 3.4 提前执行安全吗

`ConditionallySpeculatable` 回答。`n = 0` 时循环一次都不跑，循环体里的 op 本来不会执行，搬到外面就一定会执行一次。

- `arith.muli` 多算一次没有危害，通过；
- `arith.divsi %x, %y` 不通过：`n = 0` 且 `%y = 0` 时，原来的程序什么都不做，搬出去就会除零。只有除数是已知常量，且不是 0 和 −1 时才可以。

#### 3.5 判定表

后三问合起来：

| 循环体里的 op | 操作数都在循环外 | 没有内存效应 | 可以提前执行 | 结果 |
|---|---|---|---|---|
| `%inv = arith.muli %x, %y` | 是 | 是 | 是 | 搬出去 |
| `%v = memref.load %q[%idx]` | 是 | **否**，读 | — | 留下 |
| `%s = arith.addi %inv, %v` | **否**，`%v` 在循环内 | — | — | 留下 |
| `arith.divsi %x, %y` | 是 | 是 | **否**，可能除零 | 留下 |
| `memref.store %x, %q[%idx]` | 是 | **否**，写 | — | 留下 |

Table: LICM 对五个 op 的判断

前三行就是上面跑出来的结果；后两行不在这段程序里，按 LICM 与 `arith` 的源码推出。

换成 `affine.for`，或者 Triton 以后新加的逐元素 op，只要实现了这三个接口，同一个 pass 就能处理它们。Triton 给 `tt.load` 声明「读 `GlobalMemory`」、给 `tt.store` 声明 `MemWrite<GlobalMemory>`，也是为了让 MLIR 自带的 CSE、DCE、LICM 能正确对待它们。例如没人用的 `tt.load` 会被 DCE 删掉，因为只读不写；`tt.store` 不会。

### 4. `TritonLICM` 放宽了哪一问

Triton 另有一个 `TritonLICM`（`lib/Dialect/Triton/Transforms/LoopInvariantCodeMotion.cpp`），接口相同，只在第三问上放宽：**整个循环只有读、没有写时，`tt.load` 也可以搬**。

```cpp title="TritonLICM 的判断条件"
// shouldMoveOutOfRegion
[&](Operation *op, Region *region) {
  if (!isa<LoadOp>(op))
    return isSpeculatable(op) && isMemoryEffectFree(op);
  if (!isLoopMemoryEffectFreeOrOnlyRead.contains(loopLike))
    isLoopMemoryEffectFreeOrOnlyRead[loopLike] =
        isMemoryEffectFreeOrOnlyRead(loopLike);
  return isMemoryEffectFreeOrOnlyRead(op) &&
         isLoopMemoryEffectFreeOrOnlyRead[loopLike];
},
```

- 上面那个循环只有读，如果里面是 `tt.load`，它就会被搬出去；
- 循环里只要有一条 `tt.store`，哪怕写的是别的张量，load 也留下。它同样不做别名分析。

第四问也要处理：循环一次不跑时，搬出来的 load 不能真的去读内存。`TritonLICM` 把「下界 < 上界」这个比较并进 load 的 mask。循环一次不跑时比较为假，mask 全是 0，不会读。这只对 `scf.for` 做，`scf.while` 里的 load 不搬。

### 5. Triton 为什么把 `scf` 保留到最后

到 `make_llir` 才有 `add_scf_to_cf`。在此之前，TTGIR 上所有和循环有关的变换，流水化（`Pipeline`）、`LoopAwareCSE`、`TritonLICM`、`FuseNestedLoops`、`OptimizeAccumulatorInit`，看到的都是 `scf.for`：归纳变量、`iter_args`、yield 的值都能直接取到，循环体就是一个 Region。

如果早早展开成 `cf`，「循环在哪」这第一问就没有现成答案，每个 pass 都得先从跳转关系里重新识别循环。这是[《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html)说的「丢掉的信息要重新发现」。

最后还是要展开，是因为 LLVM 方言只有 `llvm.br` / `llvm.cond_br`，没有结构化循环。

## 八、Type 与 Attribute：layout 的载体

### 1. layout 说的是谁拿哪几个元素

`tt.load` 读进来的 `%a` 是 128 × 32 个 bf16。在 GPU 上，执行它的是 4 个 warp、每个 warp 32 个线程，一共 128 个线程，每个线程分到 4096 / 128 = 32 个元素。**layout** 规定的是：哪个线程拿哪 32 个。

Triton 最常用的 layout 是 `#ttg.blocked`，用四个数组描述：

- `sizePerThread`：一个线程一次拿多大一块；
- `threadsPerWarp`：一个 warp 的 32 个线程排成几行几列；
- `warpsPerCTA`：4 个 warp 排成几行几列；
- `order`：线程和 warp 编号时，哪一维先变。

同一个 128 × 32，在编译过程中先后用过两种：

![A 的两种 layout：同一个线程拿到的元素不同](/img/in-post/mlir-ir-structure-dialects-and-ods-two-layouts-of-a.svg)

- **左边是默认的** `[1, 1], [1, 32], [4, 1]`：一个线程每次拿 1 个，32 个线程横着排成一行，4 个 warp 竖着排。线程 0 拿到第 0、4、8……行的第 0 列，共 32 行，每行 1 个。
- **右边是 `Coalesce` 之后的** `[1, 8], [8, 4], [4, 1]`：一个线程每次拿一行里连续的 8 个，线程排成 8 行 4 列。线程 0 拿到第 0、32、64、96 行的前 8 个，也是 32 个。

`A[11, 13]` 在左边由线程 109 持有，在右边由线程 45 持有。为什么要从左边换到右边，是[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)的内容；这里只看它写在 IR 的什么地方。

### 2. encoding 槽位

MLIR 内建的 `tensor` 类型有三个参数：shape、元素类型，和一个**可选的 `encoding` 属性**。MLIR 没有规定 encoding 是什么，留给方言填：稀疏张量方言填稀疏格式，Triton 填 layout。

```text title="tensor 类型的 encoding 槽位"
// TTIR：encoding 为空
tensor<128x32xbf16>

// TTGIR：encoding 里是 layout
tensor<128x32xbf16, #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>>
```

打印整份 TTGIR 时，layout 会提到文件头起一个别名，正文里只写 `tensor<128x32xbf16, #blocked1>`。别名只影响打印；每次打印重新编号，同一个 layout 在两份输出里的别名可能不同，要看文件头的定义。

所以在 Triton 里 **layout 是类型的一部分**，带来三个好处：

- 每个 op 的每个操作数和结果都带着它，任何 pass 打开 IR 就能看到；
- verifier 能检查一致性，例如 `SameOperandsAndResultEncoding` 这个 trait 要求操作数与结果的 layout 相同；
- 想给同一个张量换一种分法，必须写一个 `ttg.convert_layout`，不会悄悄发生。

### 3. 类型不可变：换 layout 就要换一个新值

`%a` 的 layout 要从 `#blocked1` 换成另一个，能不能直接把它的类型改掉？不能。

`Type` 与 `Attribute` 都是 `MLIRContext` 里**唯一化**（uniqued）的不可变对象：`i32` 在整个上下文里只有一个实例，`tensor<128x32xbf16>` 也只有一个，所有这种类型的值都指向它。改了它，就等于改了所有值的类型。唯一化的好处是，比较两个类型相不相同，只要比较指针。

`RankedTensorType::get(shape, elemTy, encoding)` 的行为也由此而来：已有相同的就返回那一个，没有才新建并登记。

所以换 layout 只能产生一个新值。Triton 的 layout 变换 pass 都按这个次序做：

1. 算出目标 layout；
2. 建一个新 op，结果是带新 layout 的新值。可以是 `ttg.convert_layout`，也可以是重建的原 op；
3. 用 `replaceAllUsesWith` 把旧值的使用者改指新值；
4. 旧 op 没人用了，删掉。

具体的 pass 见[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)与[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)。

### 4. 用 ODS 定义属性

属性和 op 用同一套声明机制。`TritonGPUAttrDefs.td` 里 `#ttg.blocked` 的声明（节选）：

```text title="BlockedEncodingAttr 的 ODS 声明（节选）"
def BlockedEncodingAttr : DistributedEncoding<"BlockedEncoding", "blocked_encoding"> {
  let mnemonic = "blocked";
  ...
  let parameters = (
    ins
    ArrayRefParameter<"unsigned">:$sizePerThread,
    ArrayRefParameter<"unsigned">:$threadsPerWarp,
    ArrayRefParameter<"unsigned">:$warpsPerCTA,
    ArrayRefParameter<"unsigned">:$order, // the fastest-changing axis first
    ...
    "CGAEncodingAttr":$CGALayout
  );
  let genVerifyDecl = 1;
  ...
}
```

- `mnemonic`：决定文本里写成 `#ttg.blocked<…>`；
- `parameters`：生成 `getSizePerThread()` 等访问器，以及带唯一化的 `get(ctx, …)`；
- `genVerifyDecl`：要求手写 `verify()`，检查四个数组长度相同、`order` 是一个置换等；
- `DistributedEncoding`：Triton 定义的属性基类，带 `LayoutEncodingTrait` 与 `DistributedEncodingTrait` 两个**属性接口**。

最后一条和第七章是同一个思路：处理 layout 的 pass 通过接口（例如 `toLinearLayout()`）工作，不必区分眼前是 `#blocked` 还是别的 layout。

## 九、对照读 Triton

### 1. `tt.load`：从一行读回定义

编译 matmul 时，读 A 的那一行打印出来是：

```mlir title="TTIR 里的一条 tt.load"
%a = tt.load %a_ptrs_34 : tensor<128x32x!tt.ptr<bf16>>
```

这一行有三处没有写出来：结果类型是什么？mask 在哪里？带上 layout 之后，谁保证指针和结果的 layout 一致？答案都在 `include/triton/Dialect/Triton/IR/TritonOps.td` 的定义里：

![一行 tt.load 与它的定义](/img/in-post/mlir-ir-structure-dialects-and-ods-tt-load-line-vs-definition.svg)

```text title="TT_LoadOp 的定义"
def TT_LoadOp : TT_Op<"load", [
  SameLoadStoreOperandsAndResultShape,                              // ①
  SameLoadStoreOperandsAndResultEncoding,
  AttrSizedOperandSegments,                                         // ②
  DeclareOpInterfaceMethods<PredicatedOpInterface>,                 // ③
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
  DeclareOpInterfaceMethods<InferTypeOpInterface>,
  TypesMatchWith<"result matches ptr type", "ptr", "result", "getPointeeType($_self)">,   // ④
  TypesMatchWith<"mask type matches ptr type", "ptr", "mask", "getI1SameShape(getPointeeType($_self))",
                 "($_op.getOperands().size() <= 1) || std::equal_to<>()">,
  TypesMatchWith<"other matches ptr type", "ptr", "other", "getPointeeType($_self)",
                 "($_op.getOperands().size() <= 2) || std::equal_to<>()">
]> {
    let summary = "Load from a pointer or tensor of pointers";

    let arguments = (
      ins
      TT_PtrLike:$ptr,                                              // ⑤
      Optional<TT_BoolLike>:$mask,
      Optional<TT_Type>:$other,
      DefaultValuedAttr<TT_CacheModifierAttr, "::mlir::triton::CacheModifier::NONE">:$cache,   // ⑥
      DefaultValuedAttr<TT_EvictionPolicyAttr, "::mlir::triton::EvictionPolicy::NORMAL">:$evict,
      DefaultValuedAttr<BoolAttr, "false">:$isVolatile
    );

    let results = (outs TT_Type:$result);
    ...
    let assemblyFormat = [{
      $ptr (`,` $mask^)? (`,` $other^)?
      oilist(
        `cacheModifier` `=` $cache |
        `evictionPolicy` `=` $evict
      )
      attr-dict `:` type($ptr)                                     // ⑦
    }];

    let hasCanonicalizer = 1;                                       // ⑧
}
```

#### 1.1 操作数、结果与属性：②⑤⑥

- **⑤ `TT_PtrLike` 是「指针，或指针张量」**。所以 `tl.load(x_ptr)` 与 `tl.load(x_ptr + offs)` 是同一个 op。
- **`mask` 和 `other` 是可选的操作数**。`mask` 说哪些位置真的去读，`other` 是不读的位置填什么值。上面那一行两个都没给。
- **② `AttrSizedOperandSegments` 记录每段有几个操作数**。操作数在内存里是一个平铺的数组，有了可选操作数，光看「一共 2 个」不够直接，就用一个属性写明 `ptr`、`mask`、`other` 各占几个。
- **⑥ 三个带默认值的固有属性**，对应 Python 里 `tl.load` 的 `cache_modifier`、`eviction_policy`、`volatile` 参数。

#### 1.2 类型与 layout 的约束：①④

- **④ `TypesMatchWith<描述, 参照, 被检查者, 变换>`**：对参照的类型做一次变换，必须等于被检查者的类型。第一条里，`getPointeeType` 把 `tensor<128x32x!tt.ptr<bf16>>` 变成 `tensor<128x32xbf16>`，也就是 `%a` 的类型。变换保留 encoding，所以指针带 `#blocked1` 时，结果也必须带 `#blocked1`。
- **后两条带条件**：操作数不够多时跳过，因为没有 mask 就不用检查 mask。
- **① 两个 Triton 自定义的 trait**：`ptr`、`mask`、`other`、`result` 的 shape 相同，encoding 也相同。

举一个违反的例子：指针是 128 × 32，mask 写成了 64 × 32。① 的 shape 检查不满足，④ 的第二条要求 mask 是 `tensor<128x32xi1>`，也不满足。

基类 `TT_Op` 还自动加了两个 trait，每个 `tt` 的 op 都有：`TensorSizeTrait` 检查张量的元素个数是 2 的幂且不超上限，`VerifyTensorLayoutsTrait` 检查 layout 本身合法。

#### 1.3 三个接口：③

第七章的 LICM 要问的问题，`tt.load` 在这里回答：

- `MemoryEffectsOpInterface`：手写实现，报告「读 `GlobalMemory`」；`isVolatile` 时再加一个写效应，这样 CSE 和 DCE 都不会动它；
- `InferTypeOpInterface`：结果类型由 `ptr` 的类型推出，建 op 时不用传结果类型；
- `PredicatedOpInterface`：Triton 自己的接口，意思是「这个 op 带一个控制是否执行的操作数」，对 load 来说就是 mask。流水化把循环的头尾拆开时，靠它给 load 加条件。

#### 1.4 文本格式与化简：⑦⑧

- **⑦ 冒号后面只写 `ptr` 的类型**，其余类型由 ④ 推出，所以打印时不重复。两个修饰符放在 `oilist` 里，次序任意，默认值就不打印。
- **⑧ `hasCanonicalizer`** 对应手写在 `lib/Dialect/Triton/IR/Ops.cpp` 里的 `CanonicalizeMaskedLoadPattern`，处理 mask 是常量的情况：

| mask | 有没有 `other` | 化简成 |
|---|---|---|
| 全是 1 | 有没有都行 | 去掉 mask 和 `other` 的 `tt.load` |
| 全是 0 | 有 | 直接用 `other`，load 消失 |
| 全是 0 | 没有 | 不动，结果是未定义的值 |

Table: tt.load 的三种化简情形

### 2. `tt.dot`：结果的 layout 跟累加器走

```text title="TT_DotOp 的定义（节选）"
def TT_DotOp : TT_Op<"dot", [Pure,
                             DeclareOpInterfaceMethods<InferTypeOpInterface>,
                             DeclareOpInterfaceMethods<DotOpInterface>,
                             TypesMatchWith<"result's type matches accumulator's type",
                                            "d", "c", "$_self">]> {
    ...
    let arguments = (
      ins
      TT_FpIntTensor:$a,
      TT_FpIntTensor:$b,
      TT_FpIntTensor:$c,
      DefaultValuedAttr<TT_InputPrecisionAttr, "::mlir::triton::InputPrecision::IEEE">:$inputPrecision,
      DefaultValuedAttr<I32Attr, "0">:$maxNumImpreciseAcc
    );

    let results = (outs TT_FpIntTensor:$d);
    ...
    let hasVerifier = 1;
}
```

它算的是 `d = a @ b + c`，`c` 是累加器。

- **`TypesMatchWith<…, "d", "c", "$_self">`**：结果类型等于累加器类型，**包括 layout**。所以 `AccelerateMatmul` 改了累加器的 layout，结果的 layout 跟着变（[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)）。
- **`Pure`**：矩阵乘没有副作用，两个操作数相同的 `dot` 会被 CSE 合并，没人用的会被删。
- **`inputPrecision`**（`tf32` / `tf32x3` / `ieee`…）：两个 f32 相乘时用什么精度，`F32DotTC` pass 据此决定要不要拆成几次乘法。
- **`hasVerifier`**：手写检查，例如 `a` 带了 layout 而 `b` 没带，会报 `mismatching encoding between A and B operands`。

### 3. `tt.reduce`：自带一个组合函数

```text title="TT_ReduceOp 的定义（节选）"
def TT_ReduceOp: TT_Op<"reduce",
                       [Pure,
                        SameOperandsShape,
                        SameOperandsEncoding,
                        SingleBlock,
                        DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
    let summary = "Reduction using generic combination algorithm";
    let arguments = (ins Variadic<TT_Tensor>:$srcs, I32Attr:$axis);
    let results = (outs Variadic<TT_Type>:$result);
    let regions = (region SizedRegion<1>:$combineOp);
    let hasVerifier = 1;
    let hasRegionVerifier = 1;
    ...
}
```

- **`regions`**：规约要知道两个数怎样合成一个，求和是加法，求最大值是比较。`tt.reduce` 把这个组合函数写成 IR，放在自己的 Region 里。`SizedRegion<1>` 与 `SingleBlock` 限定它只有一个 Block。
- **`Variadic`**：可以同时规约几个张量。例如 argmax 要同时带着最大值和它的下标。
- **`InferTypeOpInterface`**：推出结果类型，去掉 `axis` 那一维。

结果的 layout 也由它推出。拿一个 128 × 128 的张量沿第 1 维求和，得到 128 个数，第 i 个数放在哪个线程，就看输入的第 i 行原来在哪些线程手上。Triton 把这个关系写成一个属性：`#ttg.slice<{dim = 1, parent = 输入的 layout}>`，意思是「把 parent 沿第 1 维压掉」。不管输入是哪种 layout 都能这样写，不必为每种组合单独定义一个 layout（[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)）。

### 4. `TritonGPU_Dialect`：谁管模块属性

```text title="TritonGPU_Dialect 的定义（节选）"
def TritonGPU_Dialect : Dialect {
  let name = "ttg";

  let cppNamespace = "::mlir::triton::gpu";

  let hasOperationAttrVerify = 1;
  ...
  let dependentDialects = [
    "triton::TritonDialect",
    "mlir::gpu::GPUDialect",
  ];

  let extraClassDeclaration = [{
    void registerTypes();

    LinearLayout toLinearLayout(ArrayRef<int64_t> shape, Attribute layout);
    LinearEncodingAttr toLinearEncoding(ArrayRef<int64_t> shape, Attribute layout);

    static int getNumCTAs(ModuleOp mod);
    static int getThreadsPerWarp(ModuleOp mod);
    ...
  }];
  ...
}
```

TTGIR 开头，layout 别名之后，是模块这一行：

```mlir title="TTGIR 的模块属性"
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
```

这四个是挂在 `builtin.module` 上的可丢弃属性，`builtin` 方言不认识它们。

- **`hasOperationAttrVerify`**：带 `ttg.` 前缀的可丢弃属性挂到任何 op 上，都交给 `ttg` 方言检查。它只检查挂的位置：`ttg.num-warps` 可以挂在模块或 `tt.func` 上，另外三个只能挂在模块上。
- **`getNumCTAs(mod)`、`getThreadsPerWarp(mod)`**：各个 pass 从这里读这些属性。
- **`toLinearLayout`**：任何 layout 属性加一个 shape，换算成统一的线性映射，是[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)里 Linear Layout 的总入口。

## 十、本文小结

1. **MLIR 把 IR 的基础设施与内容分开**。数据结构、打印解析、验证、pass、pattern、conversion、分析框架由 MLIR 提供；op、type、attribute 由方言定义。Triton 只写内容和 pass。
2. **Operation 是唯一的单位**。模块、函数、循环、加法都是 op，持有操作数、结果、属性、Region、位置；Region 装 Block，Block 有参数和一串 op。`--mlir-print-op-generic` 按这个结构逐字段打印。
3. **Value 只有两种来源**：op 的结果，或 Block 的参数。`scf.for` 携带的值依次是初值操作数、Block 参数、yield 的操作数、op 的结果，`sum` 里就是 0、6、8、16。
4. **Block 参数代替 φ**（核心问题第二问）。来源写在每条跳转的实参上，不需要一种特殊指令；它与函数参数、循环参数是同一个机制。
5. **Dialect 是一个前缀加一组 op、type、attribute**。Triton 借用 `arith`、`math`、`scf`、`cf`、`ub`、`gpu`、`nvvm`、`llvm`，自定义 `tt`、`ttg`、`ttng`、`nvg`、`nvws`、`gluon`、`tti`、`amdg`，不用 `linalg`、`tensor`、`memref` 方言。
6. **ODS 用一段声明生成 op 的 C++ 类**：访问器、`create` / `build`、约束检查、解析与打印。`hasFolder`、`hasVerifier`、`hasCanonicalizer` 只生成声明，实现要手写。属性用同一套机制定义。
7. **pass 通过 trait 和 interface 认识 op**（核心问题第一问）。LICM 问四个问题：循环在哪、操作数是否都在循环外、有没有内存效应、能不能提前执行；由 `LoopLikeOpInterface`、`MemoryEffectsOpInterface`、`ConditionallySpeculatable` 三个接口回答。Triton 把 `scf` 保留到 `make_llir`，这些问题才有现成的答案。
8. **layout 是张量类型的 encoding**。类型唯一化、不可变，换 layout 就要产生一个新值，再把使用者改过去。
9. **`TT_LoadOp` 的定义用到了以上全部机制**：trait 保证 shape 与 layout 一致，接口报告内存效应和结果类型，`TypesMatchWith` 推出没打印的类型，canonicalizer 手写。

给 `%a` 加上 layout，要换掉它自己和所有使用者的类型。由谁来换、按什么次序换，是下一篇[《MLIR（下）——怎样改一份 IR》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)的内容。

## 十一、自测

1. 用通用形式写出 `%r = arith.select %c, %a, %b : i32`（`%c: i1`）。它有几个操作数、几个结果、几个 Region、几个固有属性？

   <details markdown="1"><summary>答案</summary>
   `%r = "arith.select"(%c, %a, %b) : (i1, i32, i32) -> i32`。三个操作数、一个结果、零个 Region、零个固有属性（对比 `arith.addi` 有 `overflowFlags`）。`arith.select` 声明了 `Pure`，以及 `AllTypesMatch<["true_value", "false_value", "result"]>`：后两个操作数与结果同类型，`%c` 不在其中，它是 `i1`。
   </details>

2. 一个新方言的 op `mydialect.sqrt_inplace %buf : memref<?xf32>` 就地开平方。它应该声明什么内存效应？如果错误地声明为 `Pure`，`--cse` 或 `--canonicalize` 会做什么？

   <details markdown="1"><summary>答案</summary>
   应声明 `MemoryEffectsOpInterface`，效应为读并写 `%buf` 指向的内存（操作数 `$buf` 上的 `MemRead` 加 `MemWrite`）。若声明成 `Pure`，它没有结果，也就没有使用者，canonicalize 和 CSE 都会把它当死代码删掉，开平方就没有发生。Triton 给 `tt.store` 声明 `MemWrite<GlobalMemory>`，防的就是这件事。
   </details>

3. 为什么 `scf.for` 的 Region 只能有一个 Block（`SingleBlock`），而 `func.func` 的 Region 可以有多个？如果允许 `scf.for` 循环体内有 `cf.br` 跳到体内另一个 Block，会破坏什么？

   <details markdown="1"><summary>答案</summary>
   `scf.for` 表达的是**结构化**循环：循环体从 Block 开头执行到 `scf.yield`，yield 的值流回 `iter_args`。`RegionBranchOpInterface`、`LoopLikeOpInterface` 的方法（`getYieldedValues` 等）都假设只有一个出口，出口就在 Block 末尾；流水化、`LoopAwareCSE` 也假设循环体是一串直线代码加嵌套的结构化 op。允许多个 Block，就要重新分析体内的 CFG，结构化的好处就没了。`func.func` 的 Region 本来就是「任意 CFG」的容器，`scf → cf` 之后函数体就有多个 Block。`scf.if` 的 Region 也是单出口的，而 `return` 会造成第二个出口，所以 Triton 前端遇到带 `return` 的 `if`，改用 `cf` 的分支。
   </details>

4. `tensor<128x32xbf16, #blocked1>` 与 `tensor<128x32xbf16, #blocked2>`（两种不同的 layout）是同一个 `Type` 对象吗？一个 pass 想把某个 `tt.load` 的结果从前者改成后者，最少要建几个新 op？如果连 load 自己也要按 `#blocked2` 执行呢？

   <details markdown="1"><summary>答案</summary>
   不是同一个：encoding 是类型的参数，参数不同就是两个不同的对象。只改结果，建 1 个新 op：在 load 后面插一个 `ttg.convert_layout`，再把原结果的使用者（convert 自己除外）改指新值。

   连 load 也要换，就得重建它。`ptr`、`mask`、`other` 都必须是 `#blocked2`，各插一个 `convert_layout`，最多 3 个；重建的 load 1 个；使用者如果仍然要 `#blocked1`，结果后面再插 1 个转回去。最多 5 个新 op。Coalesce（[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)）做的就是后一种，前后都插转换，多余的由后面的 `RemoveLayoutConversions` 消掉。
   </details>

5. Triton 用自己的 `tt.func` 而不用 MLIR 的 `func.func`，代价是要自己实现 `FunctionOpInterface`、`CallableOpInterface`、`SymbolOpInterface`。列出两个这么做的理由，并说明 MLIR 的 inliner 为什么仍然能内联 `tt.call`。

   <details markdown="1"><summary>答案</summary>
   理由：(1) 参数属性。`tt.divisibility` 等要挂在函数参数上，并参与跨函数的 `ModuleAxisInfoAnalysis`，Triton 需要控制它们的验证与打印。(2) 区分 kernel 与设备函数：可见性、`noinline` 属性、Triton 特有的调用约定与返回类型规则，以及 `ttg.num-warps` 这样可以挂在函数上的属性。

   MLIR 的 inliner 不认识 `tt.call` 的名字，它通过接口工作：`CallOpInterface` 说明这是一个调用、目标是哪个符号；`CallableOpInterface` 说明被调函数的 Region 在哪；`DialectInlinerInterface` 由 `tt` 方言实现，回答能不能内联（除非函数标了 `noinline`，否则都可以），并负责把返回值接回调用处。
   </details>

[^q0]: 要知道四件事，由三个接口回答。(1) **循环在哪**：`LoopLikeOpInterface` 的 `getLoopRegions()` 给出循环体，`scf.for` 实现了它，所以不需要从 CFG 找回边。(2) **操作数是否都定义在循环外**：同一个接口的 `isDefinedOutsideOfLoop(value)`；归纳变量和 `iter_args` 是循环体 Block 的参数，算循环内。(3) **有没有内存效应**：`MemoryEffectsOpInterface`。`arith.muli` 没有，可以搬；`memref.load` 报告读效应，MLIR 的通用 LICM 不做别名分析，地址不变也不搬。(4) **提前执行是否安全**：`ConditionallySpeculatable`。`arith.divsi` 可能除零，循环零次时搬出去会凭空执行一次，不搬。Triton 的 `TritonLICM` 放宽了 (3)：整个循环只有读、没有写时，地址不变的 `tt.load` 也搬；`scf.for` 可能一次都不跑，所以它把「下界 < 上界」并进 load 的 mask，零次迭代时 mask 全为假，不会读内存。详见[第七章](#七trait-与-interface)。

[^q1]: 两者信息相同，差别在写在哪里：φ 把「从哪个前驱来就取哪个值」写在汇合 Block 开头的一条特殊指令里，Block 参数把它写在每条**跳转指令的实参**上。这有三个好处。(1) φ 必须在块首、多条 φ 同时赋值、操作数引用前驱 Block，每个处理指令的 pass 都要为它写特例；Block 参数不是 op，只有处理跳转的代码要关心。(2) 函数参数、`scf.for` 的归纳变量与 `iter_args`、`cf.br` 目标 Block 的参数是**同一个机制** `BlockArgument`。(3) 结构化循环里不需要在 CFG 上标出汇合点：`scf.for` 的初值是操作数、每轮的值是 Block 参数、终值是 op 的结果；只有 `scf → cf` 之后才需要 Block 参数承担 φ 的角色，那一步是机械的替换。详见[第四章](#四region-与控制流)。
