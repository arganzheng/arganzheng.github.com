---
layout: post
series: ml-compilers
title: "ML 编译器内部（06）：Triton 编译器（二）——AxisInfo：一切向量化决定的地基"
subtitle: "The Triton Compiler II: AxisInfo, the Analysis Behind Every Vectorization Decision"
tags: [Compiler, MLIR, Triton, GPU, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-22
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 Triton v3.8.0（2026-08-28）发布于本文日期之后。

同一行 `tl.load(x_ptr + offs)`，每个线程读 4 个连续的 f32，编译器可能生成一条 `ld.global.v4.b32`，也可能生成四条 `ld.global.b32`。选哪一种，不看写法漂不漂亮，只看编译器能不能**证明**这 4 个元素可以一起读。做这个证明的分析叫 **AxisInfo**。

Triton 用户接触过它的两头：一头是 `tl.multiple_of(x, 16)` 这种提示，一头是 dump 出来的 IR 里 `sizePerThread = [4]` 还是 `[1]`。中间怎样从「`M` 是 16 的倍数」推到「`c_ptrs` 沿第 1 维每 8 个元素对齐到 16 字节」，是本文的内容。它也是[《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html)讲的数据流分析在 Triton 里最重要的实例。

贯穿本文的核心问题是：

> **`offs = pid * BLOCK + tl.arange(0, BLOCK)`，`BLOCK = 1024`，`pid` 是 `tt.get_program_id`。编译器如何推出 `offs` 沿这一维 contiguity 为 1024、divisibility 为 1024？[^q0] 如果用户写的是 `offs = pid * n + tl.arange(0, BLOCK)`，`n` 是运行时整数，结论变成什么？[^q1] 多了一个 `tl.multiple_of(n, 16)` 又变成什么？[^q2]**

## 一、总览

本文先看一条 load 为什么会变成四条，得出一次读 4 个要满足的三个条件；再看编译器怎样把三个条件写成三个数，沿 IR 一步步推出来；最后看这三个数怎样决定访存宽度、在哪些写法里会丢。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先看一条 load 为什么会变成四条，再讲编译器怎样证明它不必变，最后看证明用在哪、在哪里断
flowchart TB
    C2["<b>为什么需要它：一条 load 还是四条（第二章）</b><br/>• 一次读 4 个 f32，要连续、起点对齐、4 个谓词相同<br/>• 编译时不知道 pid 和 N，只能证明，不能去看<br/>• 证明不了就逐个读：慢，但不会错"]
    subgraph GA["怎样证明：一个数据流分析，从已知的几处一步步往下推（第三到六章）"]
        direction TB
        C3["<b>三个属性：把三个条件变成三个数（第三章）</b><br/>• contiguity：连续<br/>• divisibility：起点对齐<br/>• constancy：谓词相同<br/>• 都是能保证的下界，都是 2 的幂"]
        C4["<b>起点：信息从哪里来（第四章）</b><br/>• 只有三处：形参上的标记、用户提示、常量与 arange<br/>• 还没算到、算过但一无所知，是两回事<br/>• pid 一无所知"]
        C5["<b>传递：沿 offs、ptr、mask 逐个 op 推（第五章）</b><br/>• pid * 1024 的对齐来自 1024<br/>• 加法保住连续，比较产生谓词的段长<br/>• 二维、取模、reshape 各补一条规则"]
        C6["<b>汇合：循环与分支（第六章）</b><br/>• 两条路径合并，取更弱的那个<br/>• 指针每轮前进的量对齐，循环里就一直对齐"]
        C3 -->|"这三个数最初从哪来"| C4
        C4 -->|"有了起点，往下推"| C5
        C5 -->|"同一个值有两个来源怎么办"| C6
    end
    subgraph GU["怎样使用：几个上界取最小，断一处就退成逐个读（第七到九章）"]
        direction TB
        C7["<b>消费者：三个公式（第七章）</b><br/>• 对齐撑 4 个，连续撑 1024 个，取 4<br/>• 谓词每 16 个相同，宽度不受影响"]
        C8["<b>信息怎么丢（第八章）</b><br/>• 三个变体：每次读 4 个、1 个、4 个<br/>• 常见写法各丢哪一项，什么时候其实不丢"]
        C9["<b>核对：打出来看（第九章）</b><br/>• 四十来行 Python 重写主要规则，不用 GPU<br/>• triton-opt 打印 matmul 的每个值"]
        C7 -->|"哪一项会先掉到 1"| C8
        C8 -->|"怀疑丢了，自己查"| C9
    end
    C10["<b>对照：LLVM 里的同类分析（第十章）</b><br/>• divisibility 是 KnownBits 的一部分<br/>• 按张量的维记，是它独有的"]
    C2 -->|"怎样写成编译器能推的东西"| C3
    C6 -->|"指针和 mask 有了三个数"| C7
    C9 -->|"标量编译器怎样做同一件事"| C10
    classDef why fill:#f3e5f5,stroke:#7b1fa2,color:#222;
    classDef ga fill:#e3f2fd,stroke:#1565c0,color:#222;
    classDef gu fill:#e8f5e9,stroke:#2e7d32,color:#222;
    classDef other fill:#fff3e0,stroke:#ef6c00,color:#222;
    class C2 why;
    class C3,C4,C5,C6 ga;
    class C7,C8,C9 gu;
    class C10 other;
```

**说明**：

- **为什么需要它**：同一段代码编译两次，看宽度从 4 掉到 1；得出三个条件（[第二章](#二为什么需要它一条-load-还是四条)）。
- **三个属性**：连续、起点对齐、谓词相同，分别对应 contiguity、divisibility、constancy（[第三章](#三三个属性把三个条件变成三个数)）。
- **起点**：信息只有三个来源；「还没算到」和「一无所知」要分开（[第四章](#四起点信息从哪里来)）。
- **传递**：每种 op 一条规则，先沿 `offs`、指针、mask 走通，再补二维和其余的 op（[第五章](#五传递每种-op-的规则)）。
- **汇合**：循环和分支让一个值有两个来源，取更保守的那个（[第六章](#六汇合与循环)）。
- **消费者**：几个上界取最小，得到一条访存的宽度（[第七章](#七消费者三个公式)）。
- **信息怎么丢**：核心问题的三个变体，加上十种常见写法（[第八章](#八信息怎么丢)）。
- **核对**：四十来行 Python 重写主要规则；用 `triton-opt` 打印 matmul 的每个值（[第九章](#九核对把-axisinfo-打出来看)）。
- **对照**：LLVM 里做同一件事的几个分析（[第十章](#十对照llvm-里的同类分析)）。

全文跟着这几行走，核心问题就在里面：

```python
offs = pid * BLOCK + tl.arange(0, BLOCK)     # BLOCK = 1024
mask = offs < N
x = tl.load(x_ptr + offs, mask=mask)         # f32，x_ptr 对齐到 16 字节
```

固定看 `pid = 1` 的前 16 个元素，按每个线程 4 个，正好是线程 0 到 3。对照的写法把 `BLOCK` 换成运行时的 `n`，取 `n = 1001`：

| | 线程 0 | 线程 1 | 线程 2 | 线程 3 |
|---|---|---|---|---|
| `pid * 1024 + i` | 1024–1027 | 1028–1031 | 1032–1035 | 1036–1039 |
| 起点字节除以 16 的余数 | 0 | 0 | 0 | 0 |
| `pid * n + i`，`n = 1001` | 1001–1004 | 1005–1008 | 1009–1012 | 1013–1016 |
| 起点字节除以 16 的余数 | 4 | 4 | 4 | 4 |

Table: 贯穿全文的 16 个元素

讲二维规则时，换成[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)里 matmul 的 `a_ptrs`。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 为什么需要它 | 同一段代码编译两次<br/>一次读 4 个的三个条件<br/>编译器为什么不能直接看 |
| 三 | 三个属性 | contiguity、divisibility、constancy、constantValue<br/>为什么都是 2 的幂 |
| 四 | 起点 | 三种状态<br/>叶子 op<br/>形参上的 `D`<br/>`tl.multiple_of` 一族 |
| 五 | 传递 | 乘法、加法、指针加偏移、比较<br/>二维：`expand_dims` 与 `broadcast`<br/>除法与取模<br/>`reshape`、选择、移位、`load` 等 |
| 六 | 汇合与循环 | 循环里的指针有两个来源<br/>`join`<br/>不动点<br/>建在 MLIR 数据流框架上<br/>分支 |
| 七 | 消费者 | `getAlignment`、`getContiguity`、`getMaskAlignment`<br/>谁在读 |
| 八 | 信息怎么丢 | 三个变体<br/>其他常见写法，什么时候其实不丢 |
| 九 | 核对 | Python 重写<br/>`expected-remark` 测试<br/>matmul 的每个值 |
| 十 | 对照 | LLVM 的 `KnownBits`、`ScalarEvolution`、`Alignment` |
| 十一 | 本文小结 |  |
| 十二 | 自测 | 6 道题 |

Table: 本文的章节安排

源码：`include/triton/Analysis/AxisInfo.h`、`lib/Analysis/AxisInfo.cpp`、`test/Analysis/test-alignment.mlir`（第四到六章引用的例子，结果都来自这份 lit 测试，略去了每行末尾的 `constant_value`）；消费者在 `lib/Dialect/TritonGPU/Transforms/CoalesceUtils.cpp`、`Utility.cpp` 与 `third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp`。编译和分析的输出是在 Linux CPU 机器上用 Triton v3.8.0 得到的，目标 `cuda:80`，4 个 warp。

## 二、为什么需要它：一条 load 还是四条

### 1. 同一段代码编译两次

拿一个最小的 kernel，把 1024 个 f32 读出来再写到别处。`n` 是运行时的 `i32` 形参：

```python title="vector_kernel"
@triton.jit
def vector_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * n + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(y_ptr + offs, x)
```

编译两次，唯一的区别是 `n` 上有没有「16 的倍数」这个标记，也就是调用时 `n` 传 1024 还是 1001（不用 GPU 的编译办法见[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)）：

| `n` 的形参 | 每线程连续几个（`sizePerThread`） | PTX 里的 load |
|---|---|---|
| `i32 {tt.divisibility = 16}` | `[4]` | 2 条 `ld.global.v4.b32` |
| `i32` | `[1]` | 8 条 `ld.global.b32` |

Table: 只差一个标记的两次编译

1024 个元素分给 4 个 warp、128 个线程，每个线程都是 8 个。读的数据一样多，指令数差 4 倍。

### 2. 一次读 4 个要满足什么

`ld.global.v4.b32` 一条读 16 字节，4 个 f32。能不能用它，看三个条件：

1. **地址连续**：4 个元素在显存里挨着；
2. **起点对齐**：第一个元素的地址是 16 字节的倍数；
3. **谓词相同**：带 mask 的 load，4 个元素要么都读，要么都不读，因为一条指令只有一个谓词。

![一次读 4 个 f32 要满足的三个条件](/img/in-post/triton-compiler-ttir-analysis-axisinfo-three-conditions.svg)

第二行里，元素仍然是连续的，但线程 0 的 4 个从字节 4004 开始，到 4019 结束，中间跨过 4016。第三行里，线程 1 的 4 个元素要两个真、两个假，一个谓词表示不了。

### 3. 编译器为什么不能直接看

上面的图是代入 `pid = 1`、`n = 1001` 之后画的。编译时没有这些数：`pid` 在 GPU 上才有，`n` 和 `N` 只知道类型，最多再知道「是 16 的倍数」。

所以编译器要的是**对任何取值都成立的保证**。证明得了，就用宽的；证明不了，就退成逐个读。

保守的代价是慢，不是错。比如 `N = 1000`，1000 是 4 的倍数，每个线程的 4 个谓词其实都相同；但编译器只被告知「不是 16 的倍数」，照样逐个读。

## 三、三个属性：把三个条件变成三个数

AxisInfo 给**每个整数、布尔或指针类型的值**算一组信息。对一个 r 维张量，沿每一维记三个整数，外加一个可选的常量值。浮点值也有这组信息，但只有 constancy 有意义。

```text title="AxisInfo 类的字段"
class AxisInfo {
  SmallVector<int64_t> contiguity;     // 每一维一个
  SmallVector<int64_t> divisibility;   // 每一维一个
  SmallVector<int64_t> constancy;      // 每一维一个
  std::optional<int64_t> constantValue;  // 整个张量是同一个常量时，它的值
};
```

三个条件各对应一个数：

![三个属性各看什么](/img/in-post/triton-compiler-ttir-analysis-axisinfo-three-attributes.svg)

下文把一个值的三个数按 contiguity、divisibility、constancy 的次序写成 `[1024] [1024] [1]`；二维张量每个括号里有两个数，如 `[1, 32] [2, 16] [1, 1]`。

### 1. contiguity：连续几个

**contiguity[d]**：沿维度 d 把元素切成等长的段，每段内的值依次加 1（`v, v+1, v+2, …`），能保证的段长。

`offs` 是 `1024, 1025, …, 2047`，一整段都连续，contiguity 是 1024。指针也按**元素**计：相邻两个 f32 指针差 4 字节，算连续。

二维的例子（取自头文件的注释）：

```text title="contiguity 的例子"
[[10, 11, 12, 13, 18, 19, 20, 21],
 [20, 21, 22, 23, 28, 29, 30, 31]]      contiguity = [1, 4]
```

沿第 1 维每 4 个一段连续（`10 11 12 13`、`18 19 20 21`），沿第 0 维没有连续（`10` 下面是 `20`），所以是 `[1, 4]`。

```text title="沿第 0 维连续的例子"
[[12, 16, 20, 24],
 [13, 17, 21, 25],
 [14, 18, 22, 26],
 [15, 19, 23, 27],
 [18, 22, 26, 30],
 [19, 23, 27, 31]]                      contiguity = [2, 1]
```

沿第 0 维看第一列：`12 13 14 15` 连续 4 个，后面 `18 19` 只有 2 个。要切成等长的段，只能保证 2。沿第 1 维步长是 4，不连续。

contiguity 是**保守的下界**：分析说 4，实际可能是 8，但绝不会少于 4。另外两个属性也一样。

### 2. divisibility：每段的开头对齐到多少

一条宽的 load 只要求**起点**对齐。1024 到 1027 这 4 个元素，只要 1024 的地址是 16 字节的倍数就行，后面三个本来就不对齐，也不需要。所以这个属性只看每段的第一个元素。

**divisibility[d]**：沿维度 d，按 contiguity[d] 切段之后，**所有段首**的最大公共 2 幂因子。整数按数值算，指针按字节地址算。

```text title="divisibility 的例子"
[[10, 11, 12, 13, 18, 19, 20, 21],
 [20, 21, 22, 23, 28, 29, 30, 31]]      contiguity = [1, 4], divisibility = [1, 2]
```

第 1 维的段首是 `10, 18, 20, 28`，都能被 2 整除，不都能被 4 整除，所以是 2。第 0 维 contiguity 为 1，**每个元素都自成一段，都是段首**，其中有奇数，所以是 1。

后半句是一条要记住的推论：**contiguity 为 1 的维上，divisibility 对每个元素都成立**。后面加法和 `expand_dims` 的规则都要用它。

> [!NOTE] 对每个元素都成立的 divisibility 与维无关
> 「所有元素都是 8 的倍数」这件事，沿哪一维说都一样。所以 `getGlobalDivisibility()` 取所有 contiguity 为 1 的维的 divisibility 的最大值，构造函数再用它把每一维的 divisibility 抬到至少这么大。

### 3. constancy：连续几个相同

**constancy[d]**：沿维度 d 把元素切成等长的段，每段内的值全部相等，能保证的段长。

它首先用在 mask 上：`offs < N` 如果每 16 个相同，那么 4 个一组当然也相同，一条 load 用一个谓词就够。它也帮助推导 contiguity：`splat(pid * 1024) + arange` 之所以连续，正因为左边整段都是同一个数（[第五章第 2 节](#2-加法对齐的起点加连续的一段)）。

```text title="constancy 的例子"
[[8, 8, 8, 8, 12, 12, 12, 12],
 [16, 16, 16, 16, 20, 20, 20, 20]]      constancy = [1, 4]
```

`tl.arange` 的 constancy 是 1；把标量填成 `[128, 32]` 的张量，constancy 是 `[128, 32]`。

### 4. constantValue：是不是一个已知的常量

整个张量是同一个编译期常量时，记下它的值。有些规则离不开它：`x * 1` 保留 contiguity，`x * 2` 不保留，必须知道乘数恰好是 1；`x % 1` 恒为 0，也一样。两边都是常量时，比较也能直接定出真假。

### 5. 为什么都是 2 的幂

contiguity 和 constancy 是等长切段的段长，而 Triton 要求张量每一维的长度是 2 的幂，能整除它的段长也是 2 的幂。divisibility 不是段长，它是按定义取 2 的幂因子，因为用它的地方只关心 4、8、16 字节这样的对齐。

都是 2 的幂，「取更保守的那个」就可以统一用**最大公约数** gcd：两个 2 的幂的 gcd 就是较小的那个。

> [!NOTE] 1073741824 和 4611686018427387904 从哪来
> 0 能被任何 2 的幂整除，于是要给它一个上限。`make_range` 的起点是 32 位整数，从 0 开始时 divisibility 记作 $$2^{30}$$，也就是 1073741824；`arith.constant 0` 按 64 位算，是 $$2^{62}$$，也就是 4611686018427387904。后面的输出里会反复看到它们。

## 四、起点：信息从哪里来

### 1. 三种状态

分析过程中，一个值处在三种状态之一：

- **还没算到**（记作 ⊥）：源码里用 rank 0 的 `AxisInfo` 表示。与别的信息汇合时，直接取对方；
- **算过，但一无所知**：三个数全是 1，也叫悲观值。与别的信息汇合时，把对方拉低到 1；
- **有信息**：至少有一个数大于 1。

前两种不能混。拿循环里的一个指针来说，循环前对齐到 16 字节，每轮前进 1024 个 f32：

| 初始状态 | 循环前的值到达后 | 结论 |
|---|---|---|
| ⊥ | 16 | 循环里一直对齐到 16 |
| 误写成 1 | gcd(1, 16) = 1 | 永远是 1，循环里的 load 全部逐个读 |

Table: 循环里的指针，初始状态的影响

所以悲观值只给确实没有信息的值：没有标记的函数形参、没有对应规则的 op 的结果、归纳变量之外说不清来源的 block 参数，以及分析结束时仍是 ⊥ 的值。循环携带变量和 `if` 的结果，从 ⊥ 开始。

有信息的起点只有三处：叶子 op 自带的、形参上的标记、用户的提示。

### 2. 叶子 op 自带的信息

| op | contiguity | divisibility | constancy | constantValue | 说明 |
|---|---|---|---|---|---|
| `tt.make_range {start, end}` | `end - start` | `highestPowOf2Divisor(start)` | 1 | — | `arange(0, 128)`：`[128]`、`[2^30]`、`[1]`；`arange(1, 129)`：`[128]`、`[1]`、`[1]` |
| `arith.constant c`（标量） | 1 | `highestPowOf2Divisor(c)` | 1 | c | `constant 128`：div 128 |
| `arith.constant dense<c>`（张量） | 每维 1 | 每维 `highestPowOf2Divisor(c)` | 每维 = shape | c | `tl.zeros` / `tl.full`；`dense<1>`：div 1、const = shape |
| `tt.get_program_id` | 1 | 1 | 1 | — | 悲观值 |

Table: 叶子 op 的 AxisInfo 初值

`get_program_id` 没有专门的规则，得到悲观值：**编译器对 `pid` 一无所知**。所有从 `pid` 出发的地址，对齐只能来自乘上去的那个数。核心问题里 `pid * BLOCK` 与 `pid * n` 的差别就在这里。

> [!NOTE] 占位符的初值为什么是最乐观的
> 前端翻译循环时，先用 `ub.poison` 给归纳变量占位（[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)）。poison 的值永远不会被读到，说它满足什么都不算错，所以三个数都给上限 $$2^{62}$$，汇合时不会拖累别人。

### 3. 形参上的标记

函数形参的信息来自 `tt.func` 参数上的属性 `tt.divisibility` / `tt.contiguity` / `tt.constancy`。平时只有第一个：调用时实参是 16 的倍数，前端就挂上 `tt.divisibility = 16`（[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)）。

本文的例子里，`x_ptr` 是 `[1] [16] [1]`，`n = 1001` 是 `[1] [1] [1]`。

### 4. 用户的提示：`tl.multiple_of` 一族

`tl.multiple_of(x, v)`、`tl.max_contiguous(x, v)`、`tl.max_constancy(x, v)` 各只做一件事：在**定义 `x` 的那个 op** 上挂一个属性（`x.handle.set_attr("tt.divisibility", …)`），再返回 `x` 本身。分析算完这个 op 之后，用属性把结果覆盖掉：

```cpp title="visitOperation 用属性覆盖算出来的结果"
AxisInfo curr = visitors.apply(op, operands);
...
AxisInfo::initDimVectorFromHint(op->getDiscardableAttr("tt.contiguity"), &newContiguity);
AxisInfo::initDimVectorFromHint(op->getDiscardableAttr("tt.divisibility"), &newDivisibility);
AxisInfo::initDimVectorFromHint(op->getDiscardableAttr("tt.constancy"), &newConstancy);
```

由此有三个后果：

- **它不检查对错。** 说是 16 的倍数其实不是，编译器不会发现，生成的宽 load 会在运行时读错位置或报非法地址；
- **它只作用于一个值。** 再经过一次运算就是新的 op，提示不跟过去，之后靠规则继续推；
- **写在 kernel 形参上没有用。** 形参没有定义它的 op，`set_attr`（`python/src/ir.cc`）遇到 `tt.func` 的形参直接跳过，也不报错。所以 `n = tl.multiple_of(n, 16)` 什么也不改，要写成 `tl.multiple_of(pid * n, 16)`。

> [!NOTE] tl.assume 不能代替它
> `tl.assume(cond)` 生成 `llvm.intr.assume`，AxisInfo 不读，所以 `tl.assume(n % 16 == 0)` 不影响 layout 和访存宽度。读它的是 LLVM，以及少数几个 Triton pass，例如融合嵌套循环时用它证明循环次数大于 0。

## 五、传递：每种 op 的规则

每种 op 有一条规则，从操作数的三个数算出结果的三个数。前四节沿贯穿例子走：`pid * 1024` → `offs` → 指针 → mask；后面补二维和其余的 op。

### 1. 乘法：`pid * 1024` 的对齐来自 1024

| 属性 | 规则 |
|---|---|
| contiguity | 乘 1 才保留；否则 1 |
| divisibility | 两边相乘，超过上限就取上限；但**连续的一边按 1 计** |
| constancy | gcd(const(a), const(b)) |
| constantValue | 两边都是常量则相乘；任一边是 0 则为 0 |

Table: arith.muli 的传递规则

对照走一遍：

| | `pid * 1024` | `pid * n` |
|---|---|---|
| `pid` | [1] [1] [1] | [1] [1] [1] |
| 乘数 | [1] [1024] [1] | [1] [1] [1] |
| 乘积 | [1] [**1024**] [1] | [1] [**1**] [1] |

Table: 两种乘数的结果

不管 `pid` 是几，`pid * 1024` 总是 1024 的倍数。这是所有 Triton kernel 里 block 起始地址对齐的来源。

「连续的一边按 1 计」是怎么回事：`[4, 5, 6, 7]` 的 divisibility 是 4，指的是段首。乘 2 得 `[8, 10, 12, 14]`，不再连续，每个元素都成了段首，公因子只有 2。如果直接 4 × 2 = 8，就说多了。

### 2. 加法：对齐的起点加连续的一段

`offs` 是一个整段相同的 `splat(pid * 1024)`，加上一个连续的 `arange`。

先看 `splat`：标量填满一维，每个元素都是它，所以 constancy 是整个长度，divisibility 照搬，contiguity 是 1。`splat(pid * 1024)` 是 `[1] [1024] [1024]`。

**contiguity**：设 a 整段是常数 `a0`，b 是 `b0 + t`，和是 `(a0 + b0) + t`，仍然每步加 1。段长不能超过常数的段长，也不能超过连续的段长，所以取两者的 gcd。a、b 谁常数谁连续都可以：

$$\text{contig}(a+b) = \max\bigl(\gcd(\text{const}(a), \text{contig}(b)),\ \gcd(\text{contig}(a), \text{const}(b))\bigr)$$

代入：max(gcd(1024, 1024), gcd(1, 1)) = 1024。

**divisibility**：两个段首相加，公因子是两边的 gcd。但结果的段可能比原来的连续段短，那么结果的段首会落在原来某一段的**中间**，那里没有对齐保证，所以还要和结果的 contiguity 取一次 gcd：gcd(1024, $$2^{30}$$, 1024) = 1024。

核心问题的第一问到这里就算完了：`offs` 是 `[1024] [1024] [1]`。换成 `pid * n`，contiguity 不变，divisibility 是 gcd(1, $$2^{30}$$, 1024) = 1。

![沿 offs 逐个 op 推](/img/in-post/triton-compiler-ttir-analysis-axisinfo-chain.svg)

#### 2.1 两个连续量相加，就不连续了

`(a0 + t) + (b0 + t)` 每步加 2：

![两个连续量相加，和取模的断点](/img/in-post/triton-compiler-ttir-analysis-axisinfo-add-and-rem.svg)

图的上半部分就是这种情况。结果的 contiguity 是 1，每个元素都是段首；两边的 divisibility 都是偶数时记 2，否则记 1。下半部分的取模在第 6 节讲。

#### 2.2 lit 测试里的几个例子

```text title="arith.addi 的几个例子"
%0 = tt.make_range {end = 128, start = 0}                → [128], [2^30], [1]
%1 = arith.constant dense<1> : tensor<128xi32>           → [1], [1], [128], value 1
%2 = arith.addi %0, %1     ; 连续 + 常量                  → [128], [1], [1]
%5 = arith.addi %0, %0     ; 连续 + 连续 → 0,2,4,…         → [1], [2], [1]
%9 = arith.addi %0, %arg0  ; %arg0: contig 1, div 4, const 2 → [2], [2], [1]
```

`%9` 可以这样想：`[0, 1, 2, 3, …] + [4, 4, 8, 8, …]` 得 `4 5 | 10 11 | …`。常数段长 2，所以连续段长也是 2；段首 4、10 的公因子是 2，正是和结果的 contiguity 2 取 gcd 的作用。

> [!NOTE] 减法
> `a - b` 用同一套代码，只有一处不同：contiguity 只有 `gcd(contig(a), const(b))` 这一项。`a0 - (b0 + t)` 每步减 1，不算连续。

### 3. 指针加偏移：单位从元素换成字节

`tt.addptr` 与加法共用规则，多一步换算：偏移以**元素**计，指针的 divisibility 以**字节**计，所以先把偏移的 divisibility 和结果的 contiguity 都乘上元素大小。

代入 f32，一个元素 4 字节：

| | `pid * 1024` | `pid * n` |
|---|---|---|
| `x_ptr` 的 divisibility | 16 字节 | 16 字节 |
| 偏移的 divisibility | 1024 个元素 = 4096 字节 | 1 个元素 = 4 字节 |
| 结果 | gcd(16, 4096, 4096) = **16** | gcd(16, 4, 4096) = **4** |

Table: 指针加偏移后的对齐

第二列说的是：`n` 是任意整数时，只能保证每段的开头落在 4 字节边界上。`n = 1001` 时确实如此，起点字节是 4004。

标量的例子：

```text title="tt.addptr 的例子"
%cst4 = arith.constant 4 : i32
%8  = tt.addptr %arg3, %cst4 : !tt.ptr<i32>, i32        → div 16   (16 与 4×4=16 的 gcd)
%7  = tt.addptr %arg2, %cst4 : !tt.ptr<i16>, i32        → div 8    (16 与 4×2=8 的 gcd)
```

### 4. 比较：`offs < N` 每 16 个相同

比较的结果是布尔值，contiguity 和 divisibility 恒为 1，有意义的只有 constancy。

`offs` 是从 16 的倍数开始、每次加 1 的一串数。把它每 16 个切成一段，各段的开头都是 16 的倍数。如果 `N` 也是 16 的倍数，它就不可能落在一段的中间：

![比较的结果为什么每 16 个一段](/img/in-post/triton-compiler-ttir-analysis-axisinfo-mask-segments.svg)

规则分三种情况：

- 两边都是常量：整个张量是同一个结果；
- 一边整段连续、一边整段相同，并且谓词是 `<` / `>=`（连续的在左）或 `>` / `<=`（相同的在左）：constancy = gcd(连续侧的 contiguity, 连续侧的 divisibility, 另一侧的 divisibility)，再与下一条取较大的；
- 其余：gcd(const(a), const(b))。

代入：`N` 有标记时，gcd(1024, 1024, 16) = **16**；没有标记时，gcd(1024, 1024, 1) = **1**，每个元素单独判断。`N = 1040` 有标记，`N = 1030` 没有。

如果 `offs` 自己没对齐（`pid * n` 那种写法），`N` 有标记也没用：gcd(1024, 1, 16) = 1。

lit 测试 `@store_constant_align` 就是这个例子，块长 128，`%n` 是 16 的倍数：

```text title="arith.cmpi 的 constancy"
%4 = arith.addi %3, %2          ; pid*128 + arange       → [128], [128], [1]
%9 = tt.splat %n                                         → [1], [16], [128]
%mask = arith.cmpi slt, %4, %9                           → [1], [1], [16]
```

### 5. 二维：`expand_dims` 与 `broadcast`

matmul 的地址是二维的，由两个一维的量各自加一维、铺开、再相加。`splat` 前面讲过；另外两个：

| op | 规则 |
|---|---|
| `tt.expand_dims x, axis` | 在 axis 位置插入一维：contiguity 1、constancy 1；divisibility 是所有元素的公因子，即原来各维取 gcd，其中连续的维按 1 计 |
| `tt.broadcast x` | 被复制的维（原长 1）：contiguity 1，constancy = 新长度<br/>其他维不变<br/>divisibility 都不变 |

Table: expand_dims 与 broadcast 的传递规则

```text title="make_range → expand_dims → broadcast → addptr"
%10 = tt.make_range {end = 128, start = 0}         → [128], [2^30], [1]
%11 = tt.expand_dims %10 {axis = 0}                → [1, 128], [1, 2^30], [1, 1]
%12 = tt.broadcast %11 : -> tensor<128x128xi32>    → [1, 128], [1, 2^30], [128, 1]
%16 = tt.splat %arg0 : !tt.ptr<i32> {divisibility = 16} → [1, 1], [16, 16], [128, 128]
%21 = tt.addptr %16, %12                           → [1, 128], [4, 16], [128, 1]
```

`%11` 新加的第 0 维，divisibility 为什么是 1，不是 $$2^{30}$$？这一维 contiguity 是 1，每个元素都是段首，而 `0, 1, 2, …, 127` 没有大于 1 的公因子。

`%21` 沿第 1 维对齐到 16 字节，沿第 0 维只有 4，也是同一个道理。换成 matmul 的 `a_ptrs` 看真实的地址：

![a_ptrs 沿两维看到不同的对齐](/img/in-post/triton-compiler-ttir-analysis-axisinfo-a-ptrs-2x8.svg)

每一行的开头都是 16 的倍数，但沿第 0 维看，列 1 的元素也是段首，地址是行首加一个元素。bf16 一个元素 2 字节，gcd(16, 2) = 2。所以 `a_ptrs` 的 divisibility 是 `[2, 16]`。编译器沿第 1 维合并 load，用的是后面那个 16。

### 6. 除法与取模

| op | contiguity | divisibility | constancy |
|---|---|---|---|
| `a / b` | `b == 1 ? contig(a) : 1` | `a == 0` → 不变<br/>`b == 1` → 不变<br/>a 不连续且 b 是 2 的幂常量 → `div(a) / b`<br/>否则 1 | a 整段连续、b 整段相同：`max(默认, gcd(contig(a), div(a), div(b)))`<br/>例：`[0..127] / 64` 是 `0,…,0,1,…,1`，每 64 个相同 |
| `a % b` | a 整段连续、b 整段相同：`gcd(contig(a), div(a), div(b))`；否则 1 | b 的 constancy > 1：`gcd(div(a), div(b))`；否则 1 | `b == 1` → 全长（结果全 0）；否则默认 |

Table: 除法与取模的传递规则

取模的例子，图在[第 2 节](#21-两个连续量相加就不连续了)的下半部分：

```text title="arith.remsi 的例子"
%0 = tt.make_range {end = 128, start = 0}
%4 = arith.constant dense<64>
%5 = arith.remsi %0, %4        ; 0..127 % 64                       → [64], [64], [1]
%12 = tt.make_range {end = 160, start = 32}                        → [128], [32], [1]
%15 = arith.remsi %12, %4      ; 32..159 % 64                      → [32], [32], [1]
%13 = arith.remsi %0, %12      ; 连续 % 连续                        → [1], [1], [1]
```

`%5` 从 0 开始，每 64 个断一次，能保证 64。`%15` 从 32 开始，第一段到 63 就断了，只能保证 32，所以公式里要有 `div(a)`。

除数是运行时值时，看它有没有标记：`offs % n`，`n` 有 `D` 时最多保住 gcd(1024, 1024, 16) = 16，没有就掉到 1。

### 7. `reshape`：能保住一段，保不住顺序

`reshape` 按行优先把元素重新切分，规则比较长（`ReshapeOpAxisInfoVisitor`），用一个例子看它做什么。`arange(4, 20)` 是 16 个连续的数，段首 4：

![4 到 19 变形、转置、拉平](/img/in-post/triton-compiler-ttir-analysis-axisinfo-reshape.svg)

- 切成 `4 × 4`：每行仍是 4 个连续的数，段首 4、8、12、16，第 1 维是 contiguity 4、divisibility 4；
- 转置：两维的三个数跟着对调；
- 转置后再拉平：相邻两个差 4，连续和对齐都掉到 1。

不转置、直接拉平回 16 个，得到的是 `[4]`，不是原来的 `[16]`：中间那一步只记下了「每行 4 个」，行与行相接这件事已经丢了。

### 8. 其余的 op

| op | 规则 |
|---|---|
| `arith.andi` / `ori` / `xori` | constancy 取 gcd<br/>两边都是常量则算出常量值<br/>contiguity、divisibility 都是 1 |
| `arith.select cond, a, b` | `cond` 是常量：直接取选中的那一边<br/>`cond` 是标量：`a`、`b` 按[第六章第 2 节](#2-join取两边都成立的)汇合，`cond` 不参与<br/>`cond` 是张量：contiguity、constancy 再与 `cond` 的 constancy 取 gcd，divisibility 再与结果的 contiguity 取 gcd |
| `arith.shli a, c` | divisibility = `div(a) × 2^c`，`a` 连续时 `div(a)` 按 1 计，`c` 不是常量时按 0 位算<br/>contiguity 1（除非 c = 0） |
| `arith.shrui` / `shrsi a, c` | divisibility = `div(a) / 2^c`，不小于 1，`a` 连续时按 1 计；`c` 不是常量时为 1<br/>contiguity 1（除非 c = 0） |
| `arith.maxsi` / `minsi` 等 | 两边都是常量则算出常量值；否则与汇合相同 |
| `arith.extsi` / `extui` / `trunci`、`tt.bitcast`、`ttg.convert_layout` | **原样传递**。所以 `offs.to(tl.int64)` 不丢信息 |
| `tt.load ptr, mask` | contiguity、divisibility 都是 1；constancy = `gcd(const(ptr), const(mask))` |
| `tt.trans` | 按置换重排三个数 |

Table: 逻辑、选择、移位、极值、类型转换与 load 的传递规则

`load` 一行值得多说一句：读出来的**数据**有没有规律，编译器不可能知道；但从同一个地址读出来的当然相同，所以 constancy 能传下去。后面生成逐元素运算的代码时会用到它：结果每 k 个相同，同一个线程手里落在同一段的几个元素只算一次。不同线程之间不去重。

## 六、汇合与循环

### 1. 循环里的指针有两个来源

matmul 的 K 循环：

```text title="matmul K 循环的 iter_args"
scf.for %k = %c0 to %K step %c32 iter_args(%a_ptrs = %a_ptrs0, %b_ptrs = %b_ptrs0, %acc = %acc0) {
  ...
  %a_ptrs_next = tt.addptr %a_ptrs, %cst32_splat
  scf.yield %a_ptrs_next, %b_ptrs_next, %acc_new
}
```

循环体里的 `%a_ptrs`，第一轮等于循环前的 `%a_ptrs0`，以后每轮等于上一轮 `yield` 的 `%a_ptrs_next`。编译器只生成一份循环体，所以 `%a_ptrs` 的三个数必须对**两个来源都成立**。

难点是有环：要知道 `%a_ptrs`，先要知道 `%a_ptrs_next`；而后者又由前者算出来。

### 2. `join`：取两边都成立的

同一个值有两个来源，合并用 `AxisInfo::join`：

```text title="AxisInfo::join 做的事"
有一边是 ⊥      → 直接返回另一边
contiguity[d]   = gcd(lhs.contiguity[d], rhs.contiguity[d])
divisibility[d] = getDivisibilityFromContiguity(lhs, rhs, d)
constancy[d]    = gcd(lhs.constancy[d], rhs.constancy[d])
constantValue   = 两边相等则保留，否则丢弃
```

divisibility 不只是 gcd，还有一个修正。看两边连续段长不同的情形：

| | 值 | 段 | 段首的公因子 |
|---|---|---|---|
| 左边 | `0 1 4 5` | 每 2 个一段 | 段首 0、4，记 4 |
| 右边 | `16 17 18 19` | 4 个一段 | 段首 16，记 16 |
| 汇合后，右边按 2 个一段看 | `16 17`、`18 19` | 每 2 个一段 | 段首 16、**18**，只有 2 |

Table: 段变短之后，段中间的元素成了段首

18 原来在段中间，现在成了段首。所以两边 contiguity 不同时，divisibility 还要与两边的 contiguity 取 gcd：gcd(4, 16, 2, 4) = 2。

一条路径给出 1，汇合的结果就是 1：**任何一条控制流路径丢了信息，汇合点就丢**。

### 3. 循环走两轮

有环的问题，靠从 ⊥ 开始反复算来解决。用一维的例子走一遍，指针循环前对齐到 16 字节：

![循环走两轮：没算到与全 1 的区别](/img/in-post/triton-compiler-ttir-analysis-axisinfo-loop-rounds.svg)

1. 第 1 轮，只有循环前的值到达。block 参数是 ⊥，直接取 16；
2. 加上增量，得到 `yield` 的值；
3. 第 2 轮，把 `yield` 的值汇合回 block 参数。增量是 1024 个元素时，结果还是 16，没有变化，停止。增量是运行时的 `n` 时降到 4，再算一遍仍是 4，停止。

结论：**每轮前进的量对齐，循环里就一直对齐**。

这个过程一定会停：每个数只会沿 2 的幂往小变，最小是 1；而输入变小时，规则算出的结果也只会变小，不会来回跳。

换成二维的 matmul，看三个数一起变化：

![iter_arg 的 AxisInfo 在各轮 join 前后的值](/img/in-post/axisinfo-loop-join-lattices.svg)

**说明**：

- 方括号里依次是第 0 维（M）和第 1 维（K）的值；`[ ]` 是 ⊥。初值 `%a_ptrs0` 是 `[1, 32]`、`[2, 16]`、`[1, 1]`。
- 上栏：增量是 32 个 bf16，即 64 字节，第 1 维的 divisibility 仍是 16，第二轮没有变化，分析停止。
- 下栏：增量含运行时值 `n`，第一轮的 `%a_ptrs_next` 掉到 `[2, 2]`，绿色箭头把它带回 block 参数，第二轮 `%a_ptrs` 也是 `[2, 2]`。
- 两栏的 contiguity 都是 `[1, 32]`，差别只在 divisibility。bf16 占 2 字节，上栏每线程能连续拿 min(16 / 2, 32) = 8 个，下栏是 min(2 / 2, 32) = 1 个。

下栏的前提是增量里没有任何 16 的倍数。如果增量是 `n * stride`，两者只要有一个带标记，乘积就是 16 的倍数，对齐就保住了。

归纳变量 `%k` 另算：divisibility 是 gcd(div(下界), div(步长))。`for k in range(0, K, 32)` 的 `k` 总是 32 的倍数，用它做地址运算（`a_ptr + k`）时对齐不丢。

### 4. 建在 MLIR 数据流框架上

反复计算直到不变，不是 AxisInfo 自己写的。`AxisInfoAnalysis` 继承 `mlir::dataflow::SparseForwardDataFlowAnalysis<Lattice<AxisInfo>>`，框架负责沿 use-def 边把变化传给使用者、把 `yield` 的值接回 block 参数、没有变化时停下（[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)）。分析自己实现三个方法：

| 方法 | 做什么 |
|---|---|
| `setToEntryState(lattice)` | 给一个值悲观值，或形参上标记的值（[第四章](#四起点信息从哪里来)） |
| `visitOperation(op, operands, results)` | 按 op 的规则算结果<br/>用 op 上的提示属性覆盖<br/>汇合进结果，有变化就通知使用者 |
| `visitNonControlFlowArguments(...)` | `scf.for` 的归纳变量：gcd(div(lb), div(step))<br/>其他这类 block 参数：悲观值 |

Table: AxisInfoAnalysis 要实现的三个方法

`visitOperation` 开头先检查操作数：

```cpp title="visitOperation 跳过未初始化的操作数"
for (auto op : operands)
  if (op->getValue().getRank() == 0)
    return success();
```

有一个操作数还是 ⊥，就先跳过这个 op，等它有值之后框架会再来。

### 5. 分支

`scf.if` 的结果是两支 `yield` 的值汇合。lit 测试 `@if`：一支给常量 64，一支给常量 1，结果的 divisibility 是 1。分析不区分路径，不会记住「在 then 支里条件为真」。

> [!NOTE] 跨函数
> `make_ttir` 把函数调用全部内联，所以分析通常在一个函数内就完成。`noinline=True` 的函数例外：`ModuleAxisInfoAnalysis` 沿调用图按逆后序走，先分析调用者，把每个调用点实参的三个数（只处理标量）取 gcd，写成被调函数形参的属性，再分析被调函数。一个函数被多处调用时，拿到的是所有调用点的 gcd，这就是[《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html)说的「上下文不敏感」。

## 七、消费者：三个公式

到这里，每个指针和 mask 都有了三个数。先回看它们一路怎样得来，再看怎样用：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 620}}}%%
%% 图：AxisInfo 的来路与去路：三处入口 → 逐 op 传递 → gcd 汇合到不动点 → 几个上界取 min 决定向量宽度
flowchart TB
  SRC["<b>入口：信息只有三个来源</b><br/>没有信息的值，三个属性全是 1<br/>• 形参上的 tt.divisibility = 16（前端按实参值标上）<br/>• tl.multiple_of / max_contiguous / max_constancy：在定义那个值的 op 上挂属性<br/>• 常量与 make_range 自带的精确值"]
  PROP["<b>传播：每种 op 一条传递函数</b><br/>• splat / expand_dims / broadcast 搬维度<br/>• addi、addptr 取 gcd，muli 相乘<br/>• 对无标记的值取模、乘运行时 stride：contiguity 打回 1<br/>• 两个 arange 相加：也打回 1"]
  JOIN["<b>汇合：join 全程取 gcd，循环迭代到不动点</b><br/>• 分支与 iter_args 多路汇合时留更保守的那个<br/>• 循环体 yield 的值流回 block 参数再算一轮，直到不再变化"]
  MIN["<b>出口：向量宽度是几个上界取 min</b><br/>任何一个掉到 1，整条访存就退成标量<br/>• 128 bit 能装几个元素<br/>• divisibility ÷ 元素字节数<br/>• contiguity<br/>• layout 给每线程的连续元素数<br/>• mask 的 constancy：一个谓词管几个元素"]
  USE["<b>谁拿去用</b><br/>• Coalesce 选 sizePerThread<br/>• LoadStoreOpToLLVM 定向量宽度与谓词个数<br/>• mask 全真判断、TMA 描述符的对齐检查"]
  SRC --> PROP --> JOIN --> MIN --> USE
```

结果**不写进 IR**，存在 `ModuleAxisInfoAnalysis` 里，IR 改一次就得重算。消费者通过下面三个方法读。

### 1. `getAlignment(ptr)`：一个线程最多连续拿几个

```text title="getAlignment 的计算"
maxMultiple = 是指针 ? max(divisibility / 元素字节数, 1) : divisibility
maxContig   = contiguity
alignment   = min(maxMultiple, maxContig)          // 都取 layout 里变化最快的那一维
```

意思是：对齐能撑几个，连续能撑几个，取小的。代入两种写法：

| | `pid * 1024` | `pid * n` |
|---|---|---|
| 对齐撑几个 | 16 / 4 = 4 | 4 / 4 = 1 |
| 连续撑几个 | 1024 | 1024 |
| alignment | **4** | **1** |

Table: 两种写法的 alignment

`getAlignment` 要先有 layout，才知道哪一维变化最快。选 layout 的 Coalesce 还没有这个信息，它先按 contiguity 从大到小排出各维的次序，再用同一个公式自己算一遍，得到每线程的元素数 `sizePerThread`（[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)）。第二章看到的 `[4]` 和 `[1]` 就是这样来的。

> [!NOTE] sizePerThread 可以大于这条 load 自己的 alignment
> Coalesce 会把有依赖关系、shape 和次序都相同的几个访存放在一起，取其中最大的每线程元素数，免得它们之间再插转换；然后再限制不超过「总元素数 ÷ 线程数」。store 会写内存，还要压回自己的 alignment 以内；load 不用。

### 2. `getContiguity(ptr)` 与访存宽度

生成 load 和 store 的代码时，先定宽度（`LoadStoreOpToLLVM.cpp` 的 `getVectorSize`）：

```text title="访存宽度"
contiguity = min(alignment, layout 实际给每线程的连续元素数)
宽度       = min(128 / 元素位数, contiguity)
```

合起来是四个上界取最小：**宽度 = min(128 bit 装几个, 对齐撑几个, 连续撑几个, layout 给了几个)**。

- `pid * 1024`：min(4, 4, 1024, 4) = 4，一条 `ld.global.v4.b32`；
- `pid * n`：min(4, 1, 1024, 1) = 1，一条 `ld.global.b32` 只读一个。

任何一个掉到 1，就是逐个读。

### 3. `getMaskAlignment(mask)`：一个谓词管几个

它就是 mask 沿变化最快那一维的 constancy。有 mask 时，宽度再和它取一次最小：

- `N` 是 16 的倍数：min(4, 16) = 4；
- `N` 不是：min(4, 1) = 1，四个元素四个谓词、四条指令。

**这就是 `M`、`N` 是不是 16 的倍数会影响性能的原因。**

它发生得比 Coalesce 晚。Coalesce 只看指针，不看 mask，所以 `N` 没有标记时，TTGIR 里照样是 `sizePerThread = [4]`；到生成 load 指令时才因为 mask 退成逐个读。只看 TTGIR 看不出这个问题，要看 PTX，或者打开 remark（[第九章第 4 节](#4-不看-ir只看结果remark-与调试日志)）。

### 4. 谁在读

| 消费者 | 在哪篇 | 读什么 |
|---|---|---|
| `Coalesce`、`CoalesceAsyncCopy` | [《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html) | 每线程元素数 → load / store 的 `#blocked` layout 的 `sizePerThread` 与 `order` |
| `LoadStoreOpToLLVM`（load / store / atomic） | [《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html) | 宽度与 `getMaskAlignment` → 几条、多宽的 `ld.global` / `st.global`，几个谓词 |
| `ElementwiseOpToLLVM` | [《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html) | **结果**的 constancy → 同一线程手里相同的元素只算一次 |
| 流水化的 `AssignLatencies` / `LowerLoops` | [《软件流水》](/triton-compiler-software-pipelining.html) | 判断 load 能不能走 `cp.async`：每线程连续访存至少 4 字节，mask 也算进去 |
| Gluon 的 `InferCoalescedEncodings` | — | 为 `AutoLayout` 推 coalesced layout |
| AMD 后端多处 | [《AMD 后端》](/triton-compiler-amd-backend-one-matmul-on-gfx942.html) | buffer op 转换、LDS 旁路等 |

Table: AxisInfo 的消费者

## 八、信息怎么丢

### 1. 核心问题的三个变体

`BLOCK = 1024`，`pid = tt.get_program_id`，`n: i32` 没有标记，元素是 f32：

| 步骤 | `pid * 1024 + arange` | `pid * n + arange`（`n` 无提示） | `tl.multiple_of(pid * n, 16) + arange` |
|---|---|---|---|
| `pid` | [1] [1] [1] | 同 | 同 |
| 乘数 | `constant 1024`：[1] [1024] [1] | `%n`：[1] [1] [1] | `%n`：[1] [1] [1] |
| `pid * …` | contig 1；div 1 × 1024 = **1024** | div 1 × 1 = **1** | 算出 1 × 1 = 1，`muli` 上的 `tt.divisibility` 覆盖为 **16** |
| `splat` | [1] [1024] [1024] | [1] [1] [1024] | [1] [16] [1024] |
| `arange(0, 1024)` | [1024] [2^30] [1] | 同 | 同 |
| `addi` | contig = gcd(1024, 1024) = **1024**；div = gcd(1024, 2^30, 1024) = **1024** | contig **1024**；div = gcd(1, 2^30, 1024) = **1** | contig **1024**；div = gcd(16, 2^30, 1024) = **16** |
| `addptr(splat(ptr, div 16), offs)`，f32 | contig 1024；div gcd(16, 1024 × 4) = 16 → alignment min(16/4, 1024) = **4**（128 bit） | contig 1024；div gcd(16, 1 × 4) = 4 → alignment min(4/4, 1024) = **1**（标量） | div gcd(16, 16 × 4) = 16 → alignment **4** |
| `offs < N`，`N` 是 16 的倍数 | constancy gcd(1024, 1024, 16) = **16** | gcd(1024, 1, 16) = **1** | gcd(1024, 16, 16) = **16** |

Table: 三个变体的 AxisInfo 逐步推演

{% include anim.html name="triton-compiler-ttir-analysis-axisinfo-three-variants-steps" title="三个变体沿 use-def 逐 op 推演 AxisInfo 的逐步演示" %}

**结论**：

1. **contiguity 在三种情况下都是 1024。** `arange` 的连续性不会被一个不对齐的偏移破坏，丢的是 divisibility。
2. 没有提示时，`pid * n` 的 divisibility 是 1。x 的指针自己有 16 字节对齐，加上这个偏移之后只剩 4 字节，每线程只能连续拿 1 个，load 退成 `ld.global.b32`。`N` 有没有标记都救不回来，mask 的段长也是 1。
3. `tl.multiple_of(pid * n, 16)` 在 `muli` 的结果上把 1 改成 16，后面的规则不变，宽度完全恢复。写成 `tl.multiple_of(offs, 16)`（挂在 `addi` 上）同样有效；写成 `n = tl.multiple_of(n, 16)` 无效，因为 `n` 是 kernel 形参，结果与第二栏相同。

### 2. 其他常见写法

| 写法 | 丢什么 | 原因 | 什么时候其实不丢 |
|---|---|---|---|
| `offs % n`，`n` 是运行时值 | contiguity → 1 | 取模要用除数的 divisibility，没有标记时是 1 | `n` 是 16 的倍数：保住 16，一条 128 bit 的 load 够用 |
| `offs % 64` | contiguity 变成 gcd(contig, div(offs), 64) | 每到 64 断一次 | `offs` 的段首是 16 的倍数时至少剩 16 |
| `offs * stride`，`stride` 是运行时值 | contiguity → 1；divisibility → div(stride) | 只有乘 1 保留连续 | 实参恰好是 1：前端把它当常量 |
| `stride` 传 1，但放进了 `do_not_specialize` | 同上 | 特化被关掉，编译器不知道它是 1 | — |
| `n = tl.multiple_of(n, 16)`，`n` 是 kernel 形参 | 提示不生效 | 形参没有定义它的 op | 实参本来就是 16 的倍数，标记由前端挂上 |
| `offs_a + offs_b`，两者都是 `arange` | contiguity → 1，divisibility 至多 2 | 步长变成 2 | — |
| `tl.where(cond, offs, other)` | contiguity、constancy 与 `cond` 的 constancy 取 gcd；divisibility 再与结果的 contiguity 取 gcd | 两支交错出现 | `cond` 是标量：等于两支汇合，`cond` 不参与 |
| `offs // 2 * 2` | contiguity → 1，divisibility 剩 2 | `// 2` 之后已经不连续 | — |
| `ptr + offs`，`ptr` 没有对齐到 16 字节（如切片 `x[1:]`） | divisibility → 1 | 形参没有标记，对齐记作 1 字节 | — |
| 循环里 `ptrs += n * stride` | 循环里指针的 divisibility 降到元素大小 | 增量没有对齐，汇合时传回循环开头 | `n`、`stride` 只要一个是 16 的倍数 |

Table: 会丢信息的常见写法

## 九、核对：把 AxisInfo 打出来看

### 1. 用 Python 重写主要规则

没有 `triton-opt` 也能核对。下面把一维情形的主要规则写成 Python，再拿真实的数检查结论：

```python title="一维情形的 AxisInfo"
from math import gcd

def pow2(v):       return 1 << 30 if v == 0 else v & -v      # 最大的 2 幂因子，0 按 2^30 算
def const(v):      return (1, pow2(v), 1)                    # (contiguity, divisibility, constancy)
def arange(a, b):  return (b - a, pow2(a), 1)
def splat(x, L):   return (1, x[1], L)
def mul(a, b):                                               # 只处理两边都不是常量 1 的情形
    da, db = (1 if a[0] > 1 else a[1]), (1 if b[0] > 1 else b[1])
    return (1, da * db, gcd(a[2], b[2]))
def add(a, b, size=1):                                       # size：指针加偏移时，一个元素几字节
    c = max(gcd(a[2], b[0]), gcd(a[0], b[2]))
    d = gcd(a[1], b[1] * size)
    if a[0] > 1 and b[0] > 1:   d = 2 if d % 2 == 0 else 1
    elif a[0] > 1 or b[0] > 1:  d = gcd(d, c * size)
    return (c, d, gcd(a[2], b[2]))
def less(a, b):                                              # a 连续，b 整段是同一个数
    return (1, 1, max(gcd(a[2], b[2]), gcd(a[0], a[1], b[1])))
def width(p, mask, size=4):                                  # 一条 load 读几个元素
    return min(16 // size, max(p[1] // size, 1), p[0], mask[2])

def chain(L, mult, N, hint=None):
    m = mul((1, 1, 1), mult)                                 # pid 一无所知
    if hint: m = (m[0], hint, m[2])                          # tl.multiple_of 覆盖
    offs = add(splat(m, L), arange(0, L))
    ptrs = add(splat((1, 16, 1), L), offs, size=4)
    mask = less(offs, splat(N, L))
    return offs, ptrs, mask, width(ptrs, mask)

D, unknown = (1, 16, 1), (1, 1, 1)
print("pid * 1024            ", *chain(1024, const(1024), D))
print("pid * n               ", *chain(1024, unknown, D))
print("multiple_of(pid*n, 16)", *chain(1024, unknown, D, hint=16))
print("pid * 1024，N 没有 D  ", *chain(1024, const(1024), unknown))

# 拿真实的数核对：mask 真的每 16 个相同吗？
def every16(pid, N):
    m = [pid * 128 + i < N for i in range(128)]
    return all(len(set(m[i:i + 16])) == 1 for i in range(0, 128, 16))
yes = [every16(p, N) for p in range(8) for N in range(16, 2049, 16)]
no  = [every16(p, N) for p in range(8) for N in range(1, 1025) if N % 16]
print("N 是 16 的倍数：  ", len(yes), "组，不成立", yes.count(False))
print("N 不是 16 的倍数：", len(no), "组，不成立", no.count(False))
```

```text title="输出"
pid * 1024             (1024, 1024, 1) (1024, 16, 1) (1, 1, 16) 4
pid * n                (1024, 1, 1) (1024, 4, 1) (1, 1, 1) 1
multiple_of(pid*n, 16) (1024, 16, 1) (1024, 16, 1) (1, 1, 16) 4
pid * 1024，N 没有 D   (1024, 1024, 1) (1024, 16, 1) (1, 1, 1) 1
N 是 16 的倍数：   1024 组，不成立 0
N 不是 16 的倍数： 7680 组，不成立 960
```

前四行每行依次是 `offs`、指针、mask 的三个数，最后是一条 load 读几个元素。前三行是核心问题的三问，第四行只去掉 `N` 的标记，宽度也从 4 掉到 1。

后两行检查「mask 每 16 个相同」：

- `N` 是 16 的倍数时，1024 组取值全部成立；
- `N` 不是时，7680 组里只有 960 组不成立，其余碰巧成立（例如 `N` 根本不在这个 block 里）。编译时分不出是哪一种，只能一律不合并。

### 2. 用 `expected-remark` 固定下来

Triton 自己的测试，是让 `triton-opt -test-print-alignment` 对每个 op 以 remark 的形式报告结果的三个数，再和写在注释里的预期逐条核对。把核心问题写成一个这样的测试（`pid` 用形参代替，标成 16 的倍数）：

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

`%0` 是 16 × 1024 = 16384；到 `%3`，和结果的 contiguity 1024 取 gcd，又回到 1024。

`-verify-diagnostics` 两个方向都会报错：

- 漏写一条，例如 `%c1024` 上面的那条，报 `error: unexpected remark: …`；
- 写错一个数，例如把 1024 写成 512，报 `expected remark "…" was not produced`，再加一条 `unexpected remark`。

所以这种测试逼着作者把**每个**值的结果都写出来，读它就等于读规则的说明书。AxisInfo 的结果不进 IR，`FileCheck` 比对输出 IR 的办法用不上，只能用 remark。

### 3. matmul 的每个值

`triton-opt` 在 Triton 的构建目录里（`build/cmake.*/bin/triton-opt`，macOS 上也能构建）。把[《从 Python AST 到 TTIR》](/triton-compiler-frontend-python-ast-to-ttir.html)里得到的 TTIR 存成文件，直接跑：

```bash title="用 triton-opt 打印 AxisInfo"
triton-opt matmul_kernel.ttir -test-print-alignment -o /dev/null
```

一共 58 条 remark，每条都带源码位置，能看到它来自 Python 的哪一行。去掉位置和末尾的 `constant_value`，地址链是这样的（值的名字在这里是编号）：

#### 3.1 地址链

```text title="matmul kernel 地址链的 AxisInfo"
%0 = tt.get_program_id x : i32                               => contiguity = [1], divisibility = [1], constancy = [1]
%2 = arith.muli %0, %c128_i32 : i32                          => contiguity = [1], divisibility = [128], constancy = [1]
%3 = tt.make_range {end = 128, start = 0} : tensor<128xi32>  => contiguity = [128], divisibility = [1073741824], constancy = [1]
%4 = tt.splat %2 : i32 -> tensor<128xi32>                    => contiguity = [1], divisibility = [128], constancy = [128]
%5 = arith.addi %4, %3 : tensor<128xi32>                     => contiguity = [128], divisibility = [128], constancy = [1]      ; offs_m
%9 = tt.make_range {end = 32, start = 0} : tensor<32xi32>    => contiguity = [32], divisibility = [1073741824], constancy = [1] ; offs_k
%10 = tt.expand_dims %5 {axis = 1} : -> tensor<128x1xi32>    => contiguity = [128, 1], divisibility = [128, 1], constancy = [1, 1]
%11 = tt.splat %arg6 : i32 -> tensor<128x1xi32>              => contiguity = [1, 1], divisibility = [16, 16], constancy = [128, 1]   ; stride_am
%12 = arith.muli %10, %11 : tensor<128x1xi32>                => contiguity = [1, 1], divisibility = [16, 16], constancy = [1, 1]
%13 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<128x1x!tt.ptr<bf16>>
                                                             => contiguity = [1, 1], divisibility = [16, 16], constancy = [128, 1]   ; a_ptr
%14 = tt.addptr %13, %12                                     => contiguity = [1, 1], divisibility = [16, 16], constancy = [1, 1]
%15 = tt.expand_dims %9 {axis = 0} : -> tensor<1x32xi32>     => contiguity = [1, 32], divisibility = [1, 1073741824], constancy = [1, 1]
%16 = tt.broadcast %14 : -> tensor<128x32x!tt.ptr<bf16>>     => contiguity = [1, 1], divisibility = [16, 16], constancy = [1, 32]
%17 = tt.broadcast %15 : -> tensor<128x32xi32>               => contiguity = [1, 32], divisibility = [1, 1073741824], constancy = [128, 1]
%18 = tt.addptr %16, %17                                     => contiguity = [1, 32], divisibility = [2, 16], constancy = [1, 1]     ; a_ptrs
```

- `%2`：`pid * 128`，乘法规则，1 × 128 = 128；
- `%5`：`splat + arange`，和核心问题第一问同样的一步，只是块长换成 128；
- `%10`：`expand_dims` 插入第 1 维，新维的 divisibility 是 1，因为第 0 维连续，按 1 计；
- `%12`：`offs_m[:, None] * stride_am`，连续的一边按 1 计，1 × 16 = 16；乘数不是 1，contiguity 掉到 1；
- `%14`：两边都不连续，gcd(16, 16 × 2) = 16，每一行的行首都是 16 字节对齐的；
- `%16` / `%17`：两个 `broadcast`，被复制的维得到 constancy 32 和 128；
- `%18` 就是 **`a_ptrs`**。第 1 维：contiguity = gcd(32, 32) = 32，divisibility = gcd(16, $$2^{30}$$ × 2, 32 × 2) = 16。第 0 维：每个元素自成一段，列 1 的地址是行首加 2 字节，gcd(16, 1 × 2) = 2，就是[第五章第 5 节](#5-二维expand_dims-与-broadcast)那张图。

沿第 1 维代入公式：对齐撑 16 / 2 = 8 个，连续撑 32 个，alignment = **8**。每线程 8 个 bf16，一条 128 bit 的 load。[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)里 Coalesce 给 A 选的 `sizePerThread = [1, 8]`，8 就来自这里。

#### 3.2 循环体与写回

```text title="循环体与写回部分的 AxisInfo"
%47 = tt.addptr %arg10, %cst_0                              => contiguity = [1, 32], divisibility = [2, 16], constancy = [1, 1]     ; a_ptrs += 32
%48 = arith.muli %arg7, %c32_i32 : i32                       => contiguity = [1], divisibility = [512], constancy = [1]             ; stride_bk * 32
%50 = tt.addptr %arg11, %49                                  => contiguity = [1, 128], divisibility = [2, 16], constancy = [1, 1]    ; b_ptrs += ...
%28:3 = scf.for ... (result #0)                              => contiguity = [1, 32], divisibility = [2, 16], constancy = [1, 1]
%44 = tt.load %arg10                                         => contiguity = [1, 1], divisibility = [1, 1], constancy = [1, 1]      ; 加载的数据：无信息
%38 = arith.cmpi slt, %10, %37 : tensor<128x1xi32>           => contiguity = [1, 1], divisibility = [1, 1], constancy = [16, 1]     ; offs_m[:, None] < M
%40 = arith.cmpi slt, %24, %39 : tensor<1x128xi32>           => contiguity = [1, 1], divisibility = [1, 1], constancy = [1, 16]     ; offs_n[None, :] < N
%43 = arith.andi %41, %42 : tensor<128x128xi1>               => contiguity = [1, 1], divisibility = [1, 1], constancy = [16, 16]    ; mask
```

- `%47`：`a_ptrs += 32` 之后仍是 `[1, 32]`、`[2, 16]`，与初值相同，所以循环里的 load 保住了 128 bit；
- `%48`：两个都不连续的量相乘，divisibility 相乘，16 × 32 = 512；
- `%44`：load 的结果全是 1，数据没有规律；
- `%38` / `%40`：两个比较各得到 constancy 16，`andi` 之后 mask 是 `[16, 16]`。沿第 1 维 min(8, 16) = 8，**写回时每 8 个 bf16 一条指令、一个谓词**。`M`、`N` 都没有标记时，这里是 `[1, 1]`，store 退成 8 条各带谓词的指令。

### 4. 不看 IR，只看结果：remark 与调试日志

真实的 kernel 里，不必逐个值去看，先让编译器自己说哪条 load 没有合并。编译时设置 `MLIR_ENABLE_DIAGNOSTICS=warnings,remarks`。把 matmul 的 `stride_ak` 从常量 1 改成没有标记的运行时 `i32`，再编一次，得到：

```text
compile_stride.py:20:22: remark: Warning: vectorization fails vec = 1 origin vec = 1 numElems = 32 mask is -1
```

第 20 行第 22 列是 `acc = tl.dot(tl.load(a_ptrs), tl.load(b_ptrs), acc)` 里的 `tl.load(a_ptrs)`。四个字段依次读：

- `vec = 1`：最后的宽度是 1；
- `origin vec = 1`：算上 mask 之前就已经是 1，问题在指针，不在 mask。如果这里大于 1 而 `vec` 是 1，就是 mask 的问题；
- `numElems = 32`：每个线程有 32 个元素，要发 32 条 load；
- `mask is -1`：这条 load 没有 mask。

原因是[第八章](#八信息怎么丢)表里的 `offs * stride`：乘数不再是已知的 1，连续性丢了。

还有一个更细的办法：`TRITON_ENABLE_LLVM_DEBUG=1 TRITON_LLVM_DEBUG_ONLY=axis-info`，每次调用 `getAlignment` / `getContiguity` 都打印输入和结果。它需要保留断言的构建：自己从源码构建默认就有，发行版 wheel 里没有（[《编译器开发者的工作台》](/ml-compiler-developer-workbench.html)）。

## 十、对照：LLVM 里的同类分析

LLVM 的同类分析都针对标量；AxisInfo 的三个数，各能在里面找到对应：

| 分析 | 对象 | 格 | 与 AxisInfo 的关系 |
|---|---|---|---|
| `KnownBits` / `computeKnownBits` | 标量整数 | 每一位是 0 / 1 / 未知 | divisibility 是它的子集：低 k 位已知为 0 ⟺ 是 $$2^k$$ 的倍数；LLVM 用它做同样的对齐推理（`getelementptr` 的对齐、`load` 的 `align` 属性） |
| `ScalarEvolution` | 循环里的整数 | 递推表达式 `{start, +, step}` | contiguity 是它在「步长为 1」这个特例上的张量版；SCEV 能表达任意仿射递推，AxisInfo 只记段长 |
| `Alignment` / `getOrEnforceKnownAlignment` | 指针 | 2 的幂 | 与 divisibility 同义 |
| `ConstantRange` / `IntegerRangeAnalysis`（MLIR 也有） | 整数 | 区间 [lo, hi] | 正交：AxisInfo 不记范围，所以它不知道 `offs < n` 是否恒真，那需要区间分析 |

Table: LLVM 里的同类分析

AxisInfo 独有的是**按张量的维来记**。128 个连续的数，在张量这一层是一个 `make_range`，连续性是这个 op 自带的；降到标量之后，它变成循环或 128 条加法，要靠 `ScalarEvolution` 之类重新发现。这就是[《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html)说的「在信息还在的那一层做分析」。

> [!NOTE] Java 经验参照：C2 的类型格与范围检查消除
> C2 也在 SSA 图上做这种分析。整数的类型 `TypeInt` 带一个 [lo, hi] 区间，同样逐个节点传递、在汇合点合并、在循环里算到不再变化。它最常见的用途是**范围检查消除**：能证明 `0 <= i < a.length`，就删掉隐式的边界检查；证明不了，检查留下，程序慢一点但不会错。
>
> 两处不同：
>
> - **推什么**：C2 推区间，关心会不会越界；AxisInfo 推 2 的幂因子与段长，关心能不能合并成一条宽的访存。AxisInfo 不知道 `offs < n` 是否恒真；
> - **有没有运行时信息**：C2 有 profile，可以先假设「这个分支从没走过」，错了再去优化；Triton 只看 IR，证明不了就只能用最保守的写法。

## 十一、本文小结

1. 一条 128 bit 的访存要满足三个条件：地址连续、起点对齐、谓词相同。编译时看不到实际的值，只能证明；证明不了就逐个读，慢但不会错。
2. AxisInfo 给每个值沿每一维三个 2 的幂：contiguity（连续段长）、divisibility（段首的 2 幂因子，指针以字节计）、constancy（相等段长），加一个可选的常量值。三个数都是能保证的下界。
3. 信息只有三个来源：叶子 op 自带的（常量、`make_range`）、形参上的 `tt.divisibility = 16`、`tl.multiple_of` 一族的提示。提示只是覆盖结果，不检查对错，写在 kernel 形参上无效。`pid` 一无所知，对齐只来自乘上去的数。AxisInfo 不读 `tl.assume`。
4. 规则的核心几条：`splat` 给 constancy；对齐的常数段加连续段，仍然连续；两个连续量相加步长变 2；乘法只有乘 1 保留连续，连续侧的 divisibility 按 1 计；取模要用除数的 divisibility；比较只产生 constancy，为 gcd(contig, div, div)；`load` 的结果只有 constancy；类型转换原样传。
5. 汇合取 gcd，两边 contiguity 不同时 divisibility 再与它们取 gcd。循环携带变量从「还没算到」（⊥）开始，不是从全 1 开始；每轮前进的量对齐，循环里就一直对齐；归纳变量的 divisibility 是 gcd(下界, 步长)。
6. 访存宽度 = min(128 bit 装几个, divisibility / 元素字节数, contiguity, layout 给的连续数)，有 mask 再与 mask 的 constancy 取最小。mask 的影响在生成指令时才出现，TTGIR 的 `sizePerThread` 里看不到。
7. 会丢信息的写法：没有标记的运行时值做乘数或模数、两个 `arange` 相加、没有对齐的指针、循环增量不对齐。乘数、模数和循环增量里只要有一个 16 的倍数，128 bit 的对齐通常就能保住。

三个数给出了「每线程最多能连续拿几个元素」的上界。但 TTIR 里的张量还没有线程的概念，哪个线程拿哪几个，由[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)决定。

## 十二、自测

1. `offs = tl.arange(0, 64) * 2`，`ptrs = x_ptr + offs`（f32，`x_ptr` 对齐 16）。`offs` 与 `ptrs` 的 contiguity / divisibility 各是多少？每线程能连续拿几个元素？

   <details markdown="1"><summary>答案</summary>
   `arange(0,64)`：[64] [2^30] [1]。`× 2`（常量 2，div 2）：contiguity 1（乘数不是 1）；divisibility：lhs 连续按 1 计，1 × 2 = 2；→ [1] [2] [1]。`addptr(splat(x_ptr, div 16), offs)`：偏移 div 2 × 4 字节 = 8；contiguity max(gcd(64, 1), gcd(1, 1)) = 1；divisibility gcd(16, 8) = 8 字节；constancy gcd(64, 1) = 1；→ [1] [8] [1]。alignment = min(8 / 4, 1) = 1：每线程 1 个元素，逐个读。步长 2 的地址本来就不挨着，分析结果与事实一致。
   </details>

2. `mask = offs < n`，`offs` 是 `pid * 256 + arange(0, 256)`，`n` 的实参是 1000。mask 沿这一维的 constancy 是多少？换成 1024 呢？`n` 放进 `do_not_specialize` 后传 1024 呢？

   <details markdown="1"><summary>答案</summary>
   1000 不是 16 的倍数，binder 不给 `D`，`n` divisibility 1：constancy = max(gcd(1, 256), gcd(256, 256, 1)) = 1。1024：`D` → divisibility 16 → gcd(256, 256, 16) = 16。`do_not_specialize` 关掉 `D` 标记，即使传 1024 也是 divisibility 1 → constancy 1。（1024 不会像 1 那样变成 constexpr，只有等于 1 的整数才会。）
   </details>

3. 下面两种写法，`b_ptrs` 是 `[K, N]` 的 bf16 指针，`stride_bk` 是 16 的倍数，`K`、`N` 都不是。哪一种能让沿第 1 维（N 方向）的 load 合并？如果 `K` 是 16 的倍数呢？

   ```python title="自测：两种 b_ptrs 写法"
   # A
   b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :]
   # B
   b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :]) % (K * N)
   ```

   <details markdown="1"><summary>答案</summary>
   A 能，B 不能。A：第 1 维 contiguity 128、divisibility 16 字节，alignment = min(16 / 2, 128) = 8，一条 128 bit 的 load。B：`K * N` 的 divisibility 是 1 × 1 = 1，取模之后 contiguity = gcd(128, 16, 1) = 1，指针的 divisibility 只剩一个元素的 2 字节，alignment 是 1，逐个读。

   `K` 是 16 的倍数时，`K * N` 的 divisibility 是 16，取模之后 contiguity = gcd(128, 16, 16) = 16。它从 128 掉到 16，但一条 load 只要 8 个，alignment 仍是 8，宽度和 A 一样。所以取模不一定丢光信息，要看除数有没有对齐：

   | `K` 的 divisibility | `N` 的 divisibility | `K * N` | 取模后的 contiguity | alignment |
   |---:|---:|---:|---:|---:|
   | 16 | 16 | 256 | 16 | 8 |
   | 16 | 1 | 16 | 16 | 8 |
   | 1 | 16 | 16 | 16 | 8 |
   | 1 | 1 | 1 | 1 | 1 |

   取模在这里也没有必要，越界用 mask 处理更合适。
   </details>

4. `for` 循环 `for k in range(0, K, BLOCK_K)`，循环体里 `a_ptrs += BLOCK_K * stride_ak`。若 `stride_ak` 传的是 3（所以是普通 `i32`），`a_ptrs` 在循环内的 divisibility 是多少？与 `stride_ak = 1` 相比 load 的向量宽度差多少？

   <details markdown="1"><summary>答案</summary>
   `stride_ak = 3`：循环外 `offs_k * 3` 的 contiguity 已经是 1（乘数不是 1），divisibility 1 × 1 = 1（3 不是 16 的倍数，形参没有标记，记 1）；`a_ptrs` 初值沿 K 维 contiguity 1、divisibility gcd(16, 1 × 2) = 2。循环增量是 `32 * %stride_ak`，编译器知道它是 32 的倍数，即 64 字节；join 后仍是 2。alignment = min(2 / 2, 1) = 1，逐个读。`stride_ak = 1`：alignment 8 → 128 bit。指令数差 8 倍。步长 3 的地址本来就不挨着，这里没有因为保守而吃亏。
   </details>

5. `tl.multiple_of(x, 16)` 与 `tl.assume(x % 16 == 0)` 对 Triton 生成的 PTX 各有什么影响？哪一个可能让错误的提示产生错误的结果？

   <details markdown="1"><summary>答案</summary>
   `multiple_of` 把 `x` 定义 op 上的 `tt.divisibility` 设为 16，AxisInfo 直接采用，影响 Coalesce 的 layout 选择和 load / store 的访存宽度。提示错误时编译器会生成对未对齐地址的 128 bit 访存，运行时结果错误或非法地址错误。`assume` 生成 `llvm.intr.assume`，AxisInfo 不读它，对 layout 与访存宽度没有影响；读它的是 LLVM 的优化和少数几个 Triton pass（例如融合嵌套循环时证明循环次数大于 0）；提示错误在 LLVM 里同样是未定义行为，但通常影响更小。两者都不是运行时检查。
   </details>

6. 为什么 AxisInfo 的测试用 `-verify-diagnostics` 加 `expected-remark`，不用 FileCheck？代价是什么？

   <details markdown="1"><summary>答案</summary>
   AxisInfo 只分析、不改 IR，输出里没有可以匹配的东西。`-test-print-alignment` 用 remark 把每个值的结果挂到 op 的位置上，`-verify-diagnostics` 逐条核对，粒度正好是「每个值一条」；多出来的 remark 也报错，结果悄悄变了会被发现。

   代价：每个有结果的 op 都要写预期，常量也不例外，测试很长；预期写的是整行文字，打印格式一变，所有测试都要改。
   </details>

[^q0]: 沿使用者的推理链：`tt.get_program_id` 没有 visitor，落到悲观值 [1] [1] [1]；`arith.constant 1024` 的 divisibility 是 1024；`arith.muli %pid, %c1024` 按乘法规则 divisibility = 1 × 1024 = 1024（`pid` 不连续，不按 1 计），contiguity 1；`tt.splat` 把它变成 tensor，constancy = 1024、divisibility 1024、contiguity 1；`tt.make_range {0, 1024}` 是 contiguity 1024、divisibility $$2^{30}$$、constancy 1；`arith.addi` 的 contiguity = max(gcd(const(lhs)=1024, contig(rhs)=1024), gcd(contig(lhs)=1, const(rhs)=1)) = 1024，divisibility 按「一边连续、一边不连续」的情况算 = gcd(1024, $$2^{30}$$, 结果 contiguity 1024 × 1) = 1024。所以 `offs`：contiguity 1024、divisibility 1024。`test-alignment.mlir` 的 `@store_constant_align` 是同一条链在 128 上的实例，结果 [128] [128] [1]。详见[第五章第 1、2 节](#1-乘法pid--1024-的对齐来自-1024)与[第八章](#八信息怎么丢)。

[^q1]: contiguity 不变，仍是 1024，`arange` 的连续性与偏移是否对齐无关。divisibility 掉到 1：`%n` 是普通 `i32` 参数，没有 `D` 标记（用户没传 16 的倍数，或它是从别处算出来的），divisibility 1；`pid * n` = 1 × 1 = 1；`splat` 后 divisibility 1；`addi` 的 divisibility = gcd(1, $$2^{30}$$, 1024) = 1。随后 `addptr(splat(ptr, 16 字节), offs)` 的 divisibility 是 gcd(16, 1 × 元素字节数) = 元素字节数（f32 为 4），alignment = min(4 / 4, 1024) = 1：每线程一个元素，load / store 退化为标量指令，尽管数据在内存里其实是连续的，编译器证明不了每个线程那一段的起点对齐。详见[第八章](#八信息怎么丢)。

[^q2]: `n` 是 kernel 参数时，结论与上一问相同。`tl.multiple_of(n, 16)` 在 `semantic.multiple_of` 里只做一件事：`n.handle.set_attr("tt.divisibility", [16])`；`%n` 是 `tt.func` 的 entry block 参数，没有定义 op，`set_attr` 对它什么也不挂，AxisInfo 看到的 `%n` 仍是 [1] [1] [1]。要恢复，把提示写在 `pid * n` 上：属性挂在这条 `muli` 上，`visitOperation` 算出 divisibility 1 之后用 16 覆盖；之后的链按原规则走：`splat` 16，`addi` = gcd(16, $$2^{30}$$, 1024) = 16，`addptr` = gcd(16, 16 × 4) = 16，alignment = min(16 / 4, 1024) = 4，恢复到 128 bit 向量访存。它不是运行时检查：若 `pid * n` 实际不是 16 的倍数，生成的向量访存会读写错位的地址。`tl.assume(n % 16 == 0)` 不能替代它，因为 AxisInfo 不读它。详见[第四章](#四起点信息从哪里来)与[第八章](#八信息怎么丢)。

