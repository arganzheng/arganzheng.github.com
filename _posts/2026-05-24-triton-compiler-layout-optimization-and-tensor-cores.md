---
layout: post
series: ml-compilers
title: "ML 编译器内部（08）：Triton 编译器（四）——layout 优化与 Tensor Core 路径"
subtitle: "The Triton Compiler IV: Layout Optimization and the Tensor Core Path"
tags: [Compiler, MLIR, Triton, GPU, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-24
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 Triton v3.8.0（2026-08-28）发布于本文日期之后。

[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)结束时，matmul kernel 的 TTGIR 里有 **23 个** `ttg.convert_layout`。它们来自两个各自为政的 pass：`ConvertTritonToTritonGPU` 给每个张量一个默认 layout，`expand_dims` 与 `tt.dot` 前后对不上，就各插转换；`Coalesce` 给每个 load / store 换一个访存友好的 layout，又在前后各插转换。每个 pass 只保证自己的 op 拿到想要的 layout，用 `convert_layout` 与外界隔离。而一个跨 warp 的 `convert_layout`，就是一次 shared memory 往返，外加若干个 barrier。

这一篇讲怎样把它们收拾干净。`RemoveLayoutConversions` 把 23 个消到 3 个；`AccelerateMatmul` 把 `tt.dot` 换到 Tensor Core 上，又加回 4 个；`RemoveLayoutConversions` 再跑一次，回到 3 个；流水化之后剩 1 个，在循环结束、写回 C 之前。

总纲对这一篇提出的核心问题是：

> **Coalesce 之后，一个 matmul kernel 的 TTGIR 里有二十多个 `convert_layout`；`RemoveLayoutConversions` 跑完还剩几个，最终只有一个在 epilogue。为什么那一个消不掉——它的两端各被什么"锚"住了？[^q0] 如果 kernel 的输出也是 `tl.dot` 的输入（例如 attention 的 P·V），它就能消掉，为什么？[^q1]**

## 一、总览

本文按**转换个数的变化**组织：先看同一段循环体在五个时刻的样子；再看两轮「局部改写、全局清理」怎样把 23 个收到 3 个；最后回答核心问题的两问，同样从 `#mma` 出发，为什么写回 C 要搬数据，喂给下一个 `dot` 却不用。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：本篇主线：先数出多余的转换，再看两轮「局部改写、全局清理」怎样把 23 个收到 3 个，最后分别解释留下的那个为什么要搬、P·V 为什么不用搬
flowchart TB
    C2["<b>先看输出（第二章）</b><br/>• 同一段循环体，五个时刻的 IR<br/>• convert_layout 的个数：23、3、7、3、1<br/>• 中间那个默认 layout，没有 op 真的需要"]
    subgraph GP["把 23 个收到 3 个：局部改写，全局清理（第三至五章）"]
        direction TB
        C3["<b>第一次 RemoveLayoutConversions（第三章）</b><br/>• 只有与硬件打交道的 op 是锚点，其余跟着走<br/>• 前向传播收拾数据，23 变 19<br/>• 后向重物化收拾地址计算，19 变 3"]
        C4["<b>AccelerateMatmul，再清理一次（第四章）</b><br/>• 累加器换成 #mma，4 个 warp 按 2 × 2 分<br/>• 只改 dot 自己，前后加 4 个转换：3 变 7<br/>• 第二次清理让 #mma 传遍循环：7 变 3"]
        C5["<b>两个专项 pass（第五章）</b><br/>• OptimizeThreadLocality：跨线程的加法留到循环后<br/>• OptimizeDotOperands：转置并进 shared memory 的读写<br/>• matmul 两个都用不上"]
        C3 -->|"累加器还在给 FMA 用的 #blocked 上"| C4
        C4 -->|"matmul 之外，还有规约和转置"| C5
    end
    subgraph GQ["同样从 #mma 出发，搬不搬看两端的 layout（第六、七章）"]
        direction TB
        C6["<b>epilogue 的转换消不掉（第六章）</b><br/>• 一端是 dot 的 fragment，一端是合并写的 store<br/>• 四分之三的元素要换 warp<br/>• 先截断成 bf16 再搬，32 KB 分两轮"]
        C7["<b>P·V 不用搬（第七章）</b><br/>• warpsPerCTA = [4, 1]：C 与 A 的基向量表完全相同<br/>• 换成 [2, 2]：每个 warp 缺一半的列<br/>• 所以链式 dot 把 warp 全放在 M 上"]
        C6 -->|"如果下游不是 store，而是另一个 dot"| C7
    end
    C2 -->|"为什么不能成对抵消"| C3
    C5 -->|"流水化之后只剩 epilogue 那一个"| C6
    classDef see fill:#f3e5f5,stroke:#7b1fa2,color:#222;
    classDef gp fill:#e3f2fd,stroke:#1565c0,color:#222;
    classDef gq fill:#fff3e0,stroke:#ef6c00,color:#222;
    class C2 see;
    class C3,C4,C5 gp;
    class C6,C7 gq;
```

**说明**：

- **先看输出**：把每个 pass 前的 IR 都打出来数一遍，知道 23、3、7、3、1 各由哪几个转换组成（[第二章](#二先看输出五个时刻的循环体)）。
- **第一次 `RemoveLayoutConversions`**：沿 def-use 链重新决定每个值的 layout，再对剩下的转换比较「搬一次」与「重算一遍」哪个便宜（[第三章](#三第一次-removelayoutconversions23-变-3)）。
- **`AccelerateMatmul` 与第二次清理**：给 `tt.dot` 选 Tensor Core 的 layout，前后各插转换，再用同一个清理 pass 收回来（[第四章](#四acceleratematmul换上-tensor-core再清理一次)）。
- **两个专项 pass**：一个改循环里的规约，一个改 `dot` 操作数上的转置（[第五章](#五optimizethreadlocality-与-optimizedotoperands)）。
- **epilogue 的转换**：核心问题第一问。两端都由硬件决定，三种消除办法各卡在哪一步（[第六章](#六epilogue-的-mma--blocked-为什么消不掉)）。
- **P·V**：核心问题第二问。两端的基向量表逐项相同，编译出来一条指令都没有（[第七章](#七pvmma--dot_op-为什么不用搬)）。

全文盯两样东西。一样是上面的转换个数；另一样是累加器的一个元素 `C[10, 17]`，看它在每个阶段归谁：

| 时刻 | 累加器的 layout | `C[10, 17]` 在哪 | 在哪一章 |
|---|---|---|---|
| Coalesce 之后，循环里两次 `dot` 之间 | 默认 `#blocked`：`[1, 1], [1, 32], [1, 4]` | T17:10（warp 0） | 二 |
| 第一次清理之后 | FMA 用的 `#blocked`：`[4, 4], [1, 32], [4, 1]` | T68:9（warp 2） | 二、三 |
| `AccelerateMatmul` 与第二次清理之后 | `#mma`，`warpsPerCTA = [2, 2]` | T8:7（warp 0） | 四、六 |
| `store` 要的 | `#blocked`：`[1, 8], [2, 16], [4, 1]` | T34:9（warp 1） | 六 |

Table: `C[10, 17]` 在四个 layout 里的位置

三个方括号依次是 `sizePerThread`、`threadsPerWarp`、`warpsPerCTA`。`Tt:r` 是线程 t 的第 r 个寄存器槽位，一个槽位放一个元素；线程号 = warp × 32 + lane，都从 0 数起。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 先看输出 | 数 `convert_layout` 的命令<br/>pass 的实际次序<br/>23、3、7、3、1 各由哪几个组成 |
| 三 | 第一次 `RemoveLayoutConversions` | 为什么不能成对抵消<br/>锚点、前向传播、冲突消解、重写<br/>后向重物化与代价模型<br/>三种 hoist<br/>用 `FileCheck` 固定成测试 |
| 四 | `AccelerateMatmul`，再清理一次 | MMA 版本选择<br/>`warpsPerCTA` 与 A、B 的份数<br/>`kWidth` 与 A 的 fragment<br/>Ampere 与 Hopper 两条改写路径<br/>第二次清理 |
| 五 | 两个专项 pass | 规约先在线程内做完<br/>转置并进 shared memory 的读写 |
| 六 | epilogue 的转换消不掉 | 两端各是什么<br/>三种办法为什么都不行<br/>搬了多少、占多大比例<br/>能不能不转 |
| 七 | P·V 不用搬 | `[4, 1]` 时两张基向量表相同<br/>`[2, 2]` 时每个 warp 缺一半的列<br/>用 Python 再数一遍 |
| 八 | 本文小结 |  |
| 九 | 自测 | 5 道题 |

Table: 本文的章节安排

源码：`lib/Dialect/TritonGPU/Transforms/{RemoveLayoutConversions,AccelerateMatmul,OptimizeDotOperands,OptimizeThreadLocality,F32DotTC}.cpp`、`lib/Dialect/TritonGPU/IR/Dialect.cpp`（`getMmaV2WarpsPerCTA`）、`lib/Dialect/TritonGPU/Transforms/Utility.cpp`、`lib/Analysis/Utility.cpp`、`python/triton/backends` 下 NVIDIA 后端的 `compiler.py`（`make_ttgir`）；lit 测试 `test/TritonGPU/{combine,accelerate-matmul,dot-operands,optimize-locality}.mlir`。文中的 IR 与个数，是在 Linux CPU 机器上用 Triton v3.8.0 编译 `[128, 128, 32]` 的 matmul 得到的，目标 `cuda:80`，4 个 warp，`num_stages = 3`，不需要 GPU。

## 二、先看输出：五个时刻的循环体

### 1. 数一遍 `convert_layout`

`MLIR_ENABLE_DUMP=1` 让 Triton 在每个 pass 之前打印一次 IR，`MLIR_DUMP_PATH` 指定写到哪个文件。对着这份 dump 数 `convert_layout`，个数变了才打印一行，写出这份 IR 是哪个 pass 的输入：

```bash title="数每个 pass 之前有几个 convert_layout"
MLIR_ENABLE_DUMP=1 MLIR_DUMP_PATH=dump.txt TRITON_ALWAYS_COMPILE=1 python compile_matmul.py
awk '/IR Dump Before/ {name=$6}
     /^module/ {if (p!="" && n!=l) {print n, p; l=n}; n=0; p=name}
     /= ttg.convert_layout/ {n++}' dump.txt
```

```text title="输出"
16 TritonGPUCoalesce:
23 TritonGPUF32DotTC:
3 TritonGPUOptimizeThreadLocality:
7 TritonGPURemoveLayoutConversions:
3 TritonGPUOptimizeDotOperands:
1 TritonLoopAwareCSE:
0 InitializeWSClusterBarriers:
```

`compile_matmul.py` 是一段用 `triton.compiler.compile` 编译 matmul kernel 的脚本，指定 `GPUTarget("cuda", 80, 32)`，没有 GPU 也能跑。最后的 0 是整个模块转成 LLVM 方言之后，与本文无关。剩下的六个数对上 pass 的次序：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：make_ttgir 里 layout 相关 pass 的实际顺序，以 convert_layout 数量为刻度：16 → 23 → 3 → 7 → 3 → 1，最后第三次清理没有可消的
flowchart TB
    subgraph L1[" "]
        direction LR
        c0["<b>ConvertTritonToTritonGPU</b><br/>16 个 convert"] --> c1["<b>Coalesce</b><br/>23 个"] --> c2["<b>RemoveLayoutConversions ①</b><br/>3 个"] --> c3["<b>OptimizeThreadLocality</b><br/>3 个（本例无变化）"]
    end
    subgraph L2[" "]
        direction LR
        c4["<b>AccelerateMatmul</b><br/>7 个"] --> c5["<b>RemoveLayoutConversions ②</b><br/>3 个"] --> c6["<b>OptimizeDotOperands</b><br/>3 个（本例无变化）"]
    end
    subgraph L3[" "]
        direction LR
        c7["<b>Pipeline 与规范化</b><br/>1 个"] --> c8["<b>OptimizeDotOperands</b><br/>1 个（再跑一次）"] --> c9["<b>RemoveLayoutConversions ③</b><br/>1 个（无变化）"]
    end
    L1 --> L2 --> L3

    classDef hot fill:#fdf1d6,stroke:#b9770e
    classDef plain fill:#fafbfc,stroke:#cfd8dc
    class c2,c4,c5,c7 hot
    class L1,L2,L3 plain
```

`RemoveLayoutConversions` 一共跑三次：`AccelerateMatmul` 前后各一次，流水化之后再一次。第三次给流水化新产生的转换兜底，本例里它没有事做。

### 2. 每个数字由哪几个转换组成

把循环体内外可能有转换的地方列成行，五个时刻列成列：

![五个时刻的 convert_layout，按位置排列](/img/in-post/triton-compiler-layout-optimization-and-tensor-cores-five-moments.svg)

图里用了几个简称：「默认」是每线程 1 个元素的 `#blocked`；「load」「store」是 Coalesce 为访存选的 `#blocked`；「FMA」是 `dot` 临时用的累加器 layout，每线程 4 × 4 一块；`dot_op(X)` 是以 X 为 `parent` 的 `#dot_op`；「竖排」是 `expand_dims` 得到的 `[N, 1]` 张量的 layout。

- **第一列**：循环里 8 个，循环外 15 个。循环里的转换每轮都执行，K = 512 时要乘 16，最要紧的是它们。
- **第二列**：循环里只剩 A、B 进 `dot` 的两个，循环外只剩写回 C 的一个。
- **第三列**：红色 4 个是 `AccelerateMatmul` 加的，全在循环里。
- **第四列**：又回到 2 + 1，两端从 FMA 换成了 `#mma`。
- **第五列**：流水化把 `load` 拆成「写进 shared memory」和 `local_load` 两步，`local_load` 直接读成 `#dot_op`，循环里的两个转换并了进去（[《软件流水》](/triton-compiler-software-pipelining.html)）。

`C[10, 17]` 也跟着变。第一列里它每轮要在 T17 与 T68 之间来回一趟；到第四列，它整个循环都待在 T8，只在最后去一次 T34。

## 三、第一次 `RemoveLayoutConversions`：23 变 3

### 1. 为什么不能成对抵消

Coalesce 之后的循环体里，与 A 和累加器有关的转换连成三条链：

![Coalesce 之后循环体里的多余转换](/img/in-post/triton-compiler-layout-optimization-coalesce-redundant-converts.svg)

看中间一条：`load` 的结果是 `#blocked6`（A 的 load layout），`dot` 要 `#dot_op`，两者之间绕道 `#blocked1`（默认 layout）。这个中转站没有任何 op 真的需要，它只是 `ConvertTritonToTritonGPU` 留下的痕迹。

但它不是「一去一回」的一对逆转换：进来时是 `#blocked6`，出去时是 `#dot_op`，消掉相邻逆转换的局部 pattern 碰不到它。要做的是**沿 def-use 链重新决定每个值的 layout**：让 `load` 出来的值一直保持 `#blocked6`，到 `dot` 跟前才转一次。决定一个值，要看到它的来源和所有使用者，这是一个全局问题，所以 `RemoveLayoutConversions` 没有写成局部 pattern（[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)），而是一千六百多行手写的两阶段算法：

- **第一阶段，前向传播**：从 layout 不能改的 op 出发，把 layout 往下游推（第 2 到 5 节）；
- **第二阶段，后向重物化**：剩下的转换，往上游找能不能直接按目标 layout 重算一遍（第 6、7 节）。

### 2. 锚点

**锚点**（anchor）是 layout 不希望被改变的 op。`isLayoutAnchor` 的判定：

| op | 是否锚点 | 原因 |
|---|---|---|
| `tt.load` / `tt.store` | 是，**如果访存量大**（`isExpensiveLoadOrStore`：指针张量的元素数 ≥ 线程数） | Coalesce 刚为它选好了访存最优的 layout；小张量（每线程不到一个元素）的 load 反正走缓存，layout 无所谓，不当锚点 |
| `tt.dot`（`DotOpInterface`） | 是 | 它的操作数 / 结果 layout 由硬件指令决定 |
| `tt.atomic_rmw` / `atomic_cas` | 是 | 同 load / store |
| descriptor load / store（TMA） | 是 | shared memory 布局由 TMA 决定 |
| `ttng.tmem_load` | 是 | Blackwell TMEM 布局固定 |
| `tt.gather`（有高效布局时）、`tt.reshape`（允许重排时） | 是 | 结果的 layout 与输入无关，传播到这里要断开 |
| 函数参数 | 是 | 方便写测试 |
| **其他一切**（`arith.*`、`splat`、`broadcast`、`expand_dims`、`reduce`、`convert_layout` 本身……） | 否 | layout 可以随便改，跟着锚点走 |

Table: 哪些 op 是 layout 锚点

可以这么理解锚点：**layout 只在与硬件打交道的地方有意义**。访存指令需要合并，Tensor Core 指令需要 fragment 布局。中间的算术运算在任何 layout 下都是每线程对自己持有的元素做同样的事，layout 对它们是透明的。所以算法让「透明」的 op 服从「硬件」的 op。

matmul 里的锚点有四个，`initAnchorLayout` 登记的是它们的**结果**：

| 锚点 | 元素数 | 登记了什么 |
|---|---:|---|
| A 的 `tt.load` | 4096 ≥ 128 | 结果 `%acc_45` 是 `#blocked6` |
| B 的 `tt.load` | 4096 ≥ 128 | 结果 `%acc_48` 是 `#blocked7` |
| `tt.dot` | — | 结果 `%acc_53` 是 `#blocked8`（FMA） |
| `tt.store` | 16384 ≥ 128 | 没有结果，什么也没登记 |

Table: matmul 的四个锚点

最后一行后面还要用到：`store` 虽然是锚点，但它想要的 layout 传不出去。

### 3. 前向传播

#### 3.1 每种 op 怎样传

从锚点的结果出发，沿 def-use 边往下游走。每个值上记一个 layout **集合**（`LayoutInfo::encodings`），因为不同的锚点可能传来不同的 layout。遇到一个使用者，按它的种类算出结果该是什么 layout：

| 使用者 | 结果的 layout |
|---|---|
| 逐元素 op（`arith.*`、`truncf`……） | 与操作数相同 |
| `expand_dims` | `#slice` 变回它的 `parent` |
| `reduce` | 变成以输入 layout 为 `parent` 的 `#slice` |
| `trans` | 维度跟着置换 |
| `convert_layout` | **把目标改成源**，这个转换就成了恒等 |
| `scf.for` / `scf.yield` | 同时传给循环体的 iter_arg 和循环的结果 |
| `tt.dot`、`tt.store` 等 | 不传，到此为止 |

Table: 前向传播经过每种 op 时怎样推出结果的 layout

第五行是关键：一个 `convert_layout` 收到了它源的 layout，就不再需要转换。一个值收到新的 layout 才继续往下推，集合不再变化时停止。

#### 3.2 在循环体上走一遍

从 A 的 load 和 `dot` 出发，每个值收到什么（B 与 A 完全对称，把 `#blocked6` 换成 `#blocked7`）：

| 值 | 它是什么 | 原来的 layout | 收到的 layout | 从哪传来 |
|---|---|---|---|---|
| `%acc_45` | A 的 load 结果 | `#blocked6` | `#blocked6` | 锚点 |
| `%acc_46` | ② 转回默认 | `#blocked1` | `#blocked6` | `%acc_45` |
| `%acc_50` | ⑤ 转到 `#dot_op` | `#dot_op` | `#blocked6` | `%acc_46`；下游是 `dot`，停 |
| `%acc_53` | `dot` 的结果 | `#blocked8` | `#blocked8` | 锚点 |
| `%12` | ⑧ 累加器出 | `#blocked` | `#blocked8` | `%acc_53` |
| `%acc_43`、`%acc_33#2` | iter_arg 与循环结果 | `#blocked` | `#blocked8` | `%12`，经 `yield` |
| `%acc_52` | ⑦ 累加器进 | `#blocked8` | `#blocked8` | `%acc_43` |
| `%0` | 循环后的 `truncf` | `#blocked` | `#blocked8` | `%acc_33#2` |
| store 前的转换 | C 转到 store 的 layout | `#blocked7` | `#blocked8` | `%0`；下游是 `store`，停 |

Table: 前向传播在 matmul 循环体上的结果（按源码推出）

圆圈编号是[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html#2-转换后的-ir)里循环体八个转换的编号。A、B、累加器和 store 数据上的 7 个转换全都收到了源的 layout，成了恒等。① 和 ③（指针进 load）不在表里：它们在 load 的上游，前向传播只往下游走，管不到。

### 4. 消解冲突

一个值收到多个不同的 layout 时，只能留一个。规则在 `resolveConflicts` 里，源码注释自称 "Hacky resolve"：

```cpp title="resolveConflicts 的规则"
    Attribute encoding = *info.encodings.begin();
    bool isLoadOrStore =
        op && isa<LoadOp, StoreOp, AtomicRMWOp, AtomicCASOp>(op);
    for (Attribute e : info.encodings) {
      if ((isLoadOrStore && isa<BlockedEncodingAttr>(e)) ||
          (!isLoadOrStore && isa<MmaEncodingTrait>(e))) {
        encoding = e;
        break;
      }
    }
```

**访存 op 保住 `#blocked`，其他 op 偏向 `#mma`**，都不符合就用最先收到的那个。

上一张表里每个值只收到一个 layout，matmul 用不到这条规则。换一个会冲突的 kernel：循环结束后加一个 bias 再写回，`bias` 与累加器一样大，从 global memory load 来：

```python title="会触发冲突的写法"
bias = tl.load(bias_ptr + offset)      # 大张量，load 是锚点
y = acc + bias                         # 一边来自 dot，一边来自 load
tl.store(out_ptr + offset, y)
```

`dot` 换上 `#mma` 之后（[第四章](#四acceleratematmul换上-tensor-core再清理一次)），`y` 从两边各收到一个 layout：

| 值 | 收到的 layout | 选中的 | 转换补在哪 |
|---|---|---|---|
| `y = acc + bias` | `#mma`（来自 `dot`）、`#blocked`（来自 `bias` 的 load） | `#mma`，因为 `addf` 不是访存 op | `bias` 进加法之前，`#blocked` → `#mma` |
| `store` 的数据 | — | `store` 是锚点，不改 | `y` 写回之前，`#mma` → `#blocked` |

Table: `acc + bias` 的冲突与消解

编译 `[64, 64, 32]` 的这个 kernel，第二次清理之后剩 **4 个**转换：循环里 A、B 两个，外加表里这两个。假如选 `#blocked`，只要在加法之前把累加器转一次，`bias` 和 `store` 都不用动，一共 3 个。所以这条规则在这里多花了一次转换。它在另一种情形下划算：`y` 后面还要喂给下一个 `dot`。规则只看 op 的种类，不看代价，也不看下游，这就是注释说它 hacky 的原因。

### 5. 重写

按支配顺序遍历 IR，把选定的 layout 写回去。规则分两种：

- **不是锚点的值，就地改类型**：逐元素 op 的结果、`scf.for` 的 iter_arg 和结果，直接换上新 layout；
- **锚点不重写，在操作数前补转换**：`dot`、`store` 仍然要它们原来的操作数 layout，对不上就由 `getValueAs` 补一个 `convert_layout`。

之后 `cleanupConvertOps` 清掉源和目标相同的转换，并把 `convert(convert(x))` 折成一个。

代入 matmul：7 个转换成了恒等，删掉；`dot` 的 A、B 操作数前各补一个（`#blocked6 → #dot_op`、`#blocked7 → #dot_op`），`store` 的数据前补一个（`#blocked8 → #blocked7`）。23 − 7 + 3 = **19 个**。除了这 3 个，其余 16 个都在地址计算上：① ③ 两个指针转换，`expand_dims` 前后 8 个，`broadcast` 之后 4 个，`store` 的指针和 mask 2 个。它们全在锚点的上游，要靠第二阶段。

### 6. 后向重物化

指针进 load 前的转换 ①，源是一串地址计算：`make_range → expand_dims → muli → addptr → broadcast → addptr`。这串计算在任何 layout 下都能做，何不一开始就按 load 想要的 layout 去算？**重物化**（rematerialization）就是这件事：把 `convert_layout` 的源重新算一遍，直接算成目标 layout，转换就不需要了。

要回答两个问题：往上找到哪里为止，以及重算是不是更便宜。

#### 6.1 往上找，能停在哪

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：后向重物化：取 convert_layout 源的后向切片，代价模型判定值得就用目标 layout 把切片重算一遍并删掉 convert；切片走到不能重算的地方就整个放弃
flowchart TB
    cvt["convert_layout %x : #A → #B"]
    slice["<b>取 %x 的后向切片</b><br/>• 沿操作数往上走，每个值都要求它变成 #B 对应的 layout<br/>• 遇到循环的 iter_arg，连同初值和 yield 的值一起走"]
    q{"走到了什么？"}
    stop["<b>停在这里，这一支完成</b><br/>• 能直接按目标 layout 生成的 op：常量、make_range、splat<br/>• 已经有目标 layout 版本的值"]
    fail["<b>整个放弃，转换保留</b><br/>• 不能重算的 op：昂贵的 load / store、dot、atomic<br/>• scf.for / while 的结果<br/>• 函数参数"]
    cost{"isRematBeneficial？<br/>搬的代价 ≥ 重算的代价"}
    rewrite["<b>rewriteSlice</b><br/>• 把切片里每个 op 复制一份，结果类型改成 #B 对应的 layout<br/>• %x 的 #B 版本直接产出，convert 删除"]
    keep["保留 convert"]
    cvt --> slice --> q
    q -->|"每一支都停住了"| stop --> cost
    q -->|"有一支走不通"| fail
    cost -- "是" --> rewrite
    cost -- "否" --> keep
```

「放弃」那一支是全有或全无：只要切片里有一个值走不通，这个转换就留着。[第六章](#六epilogue-的-mma--blocked-为什么消不掉)的那一个转换就卡在这里。另外，目标是 `#dot_op` 的转换不走这条路，`backwardRematerialization` 一开始就返回，留给第 7 节的 `hoistConvertDotOperand`。

#### 6.2 两边各值多少

**搬的代价**（`getConvertCost`）：不出线程就能完成的是 0；其余一律按走 shared memory 估，32 × 字节数，每个元素至少按 4 字节、总数至少按 32 个元素计。32 是这样凑的：写 8、读 8，再乘 2 算上同步。

**重算的代价**（`isRematBeneficial`），把切片里每个 op 加起来：

| 切片里的 op | 结果只在切片内用 | 结果在切片外还有用 |
|---|---|---|
| `arith.constant` | 0 | 0 |
| 其他 `arith.*` / `math.*` | 字节数 ×（倍数 − 1） | 字节数 × 倍数 |
| `tt.load`（不昂贵的）、`local_load` | 0 | 8 × 字节数，乐观地假设命中 L1 |
| `reduce` | 0 | warp 内的数据量 + 8 × warp 间的数据量；不满足结合律的直接拒绝 |
| 其他（`make_range`、`splat`、`broadcast`、`addptr`……） | 0 | 0 |

Table: 后向重物化里重算一方的代价

- **倍数**是新 layout 下每线程元素数除以旧 layout 下的，至少是 1。每线程要算的元素没有变多，倍数就是 1。
- **两列之差就是一份原件**：结果只在切片内用，重算之后原来的 op 就没人用了，会被删掉，等于没多算；切片外还有人用，原件要留着，就真的算了两遍。
- 除法、`exp`、`sqrt`、`sin` 这类要多条指令或走特殊单元的，再乘 8。

地址计算全是廉价的整数 op，结果又只喂给一个 load，重算一方加起来很小；而搬 A 的指针张量，4096 个元素按每个 4 字节算，要 32 × 16 KB。所以 matmul 地址计算上的 16 个转换全部重物化掉了，19 变 3。

#### 6.3 用 `@remat` 算一遍

lit 测试 `combine.mlir` 里的 `@remat`，1024 个 i32：

```mlir title="combine.mlir 的 @remat（输入）"
  %0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #layout0>
  %1 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #layout0>
  %2 = arith.muli %0, %1 : tensor<1024xi32, #layout0>
  %3 = ttg.convert_layout %2 : tensor<1024xi32, #layout0> -> tensor<1024xi32, #layout1>
  %4 = tt.splat %arg0 : i32 -> tensor<1024xi32, #layout0>
  %5 = ttg.convert_layout %2 : tensor<1024xi32, #layout0> -> tensor<1024xi32, #layout1>
  %6 = arith.addi %3, %5 : tensor<1024xi32, #layout1>
```

`#layout0` 每线程连续 1 个元素，`#layout1` 每线程连续 4 个。看转换 `%3`：

| 哪一边 | 怎么算 | 代价 |
|---|---|---:|
| 搬 | 32 × 4096 字节 | 131072 |
| 重算 | 两个 `make_range` 不计；`muli` 的结果还被 `%5` 使用，每线程都是 8 个元素，倍数是 1：4096 × 1 | 4096 |

Table: 转换 `%3` 两边的代价

4096 ≤ 131072，重算。轮到 `%5` 时，`%2` 的 `#layout1` 版本已经有了，直接拿来用。两个转换都消失：

{% include anim.html name="triton-compiler-layout-optimization-and-tensor-cores-remat-steps" title="combine.mlir 的 @remat 后向重物化逐步演示（1024 个 i32，真实规模）" %}

> [!NOTE] Java 经验参照：重算还是搬运，寄存器分配器每天在做同一道选择题
> 「把一段计算在目标 layout 下重算一遍，换掉一次 shared memory 往返」，这道题 JIT 的寄存器分配器做了几十年：一个值活得太久、寄存器不够时，是 spill 到栈上再 reload，还是干脆在用的地方重新算一次（rematerialization）？`ldc`、`iconst` 这类廉价又无副作用的定义，C2 宁可重算也不 spill。判据和上面这张代价表是一回事：**重算的代价 vs 搬运的代价，再加一条「这个值还有没有别人在用」**。
>
> 不同在一个量级和一个范围。量级：那边搬的是 4 字节、省的是一次栈访问；这里搬的是几十 KB、省的是一次整块 shared memory 往返加若干道 barrier。范围：C2 只在单个值上重算，而这里重算的是一整条后向切片（`make_range → splat → addi → broadcast → addptr`），所以才需要「切片外还有没有使用者」这一列来判断会不会白算两遍。

### 7. 三种 hoist

整条切片重算不划算或走不通时，还可以把转换**挪个位置**，挪到更便宜的地方：

| hoist | 做什么 | 目的 |
|---|---|---|
| `hoistConvertOnTopOfExtOrBroadcast` | `convert(extf(x))` 变成 `extf(convert(x))`，`convert(broadcast(x))` 变成 `broadcast(convert(x))` | 在**小**的张量上转换：`f16 → f32` 之前转，少搬一半字节；broadcast 之前转，少搬几倍 |
| `hoistConvertIntoConditionals` | `scf.for` 里的 `scf.if`，如果恰好有一个分支的结果能重物化，就把 `if` 之后的转换挪进另一个分支 | 走到能重物化的那个分支时，一次转换都不做 |
| `hoistConvertDotOperand` | 把到 `#dot_op` 的转换往上推过逐元素 op，直到紧挨着 `load` | 转换紧跟 `load`，流水化才能把两者合成「写进 shared memory，再读成 `#dot_op`」；切片的尽头必须是 load 或常量 |

Table: 三种 hoist

第一种只处理变宽的 op：`ExtSI`、`ExtUI`、`ExtF`、`Broadcast`、`ExpandDims` 和变宽的 `FpToFp`。matmul 收尾的 `truncf` 是变窄，不归它管。第三种在 matmul 里也没有事做，A、B 的转换本来就紧跟着 load。

`backwardRematerialization` 与 hoist 之后，`runDeadIterArgElimination` 删掉不再使用的 iter_arg，再跑一遍规范化清理。第一次运行到此结束，循环体剩下：

```mlir title="第一次 RemoveLayoutConversions 之后的循环体（省去指针更新）"
// #blocked：FMA 的累加器 layout；#blocked1：A 的 load；#blocked2：B 的 load 与 C 的 store
%acc_40 = tt.load %a_ptrs_38 : tensor<128x32x!tt.ptr<bf16>, #blocked1>
%acc_41 = tt.load %b_ptrs_39 : tensor<32x128x!tt.ptr<bf16>, #blocked2>
%acc_42 = ttg.convert_layout %acc_40 : tensor<128x32xbf16, #blocked1> -> tensor<128x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
%acc_43 = ttg.convert_layout %acc_41 : tensor<32x128xbf16, #blocked2> -> tensor<32x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
%acc_44 = tt.dot %acc_42, %acc_43, %acc_37 ... -> tensor<128x128xf32, #blocked>
```

`#blocked` 后面的数字是打印器按出现次序编的，每份 IR 都会重排，所以每段 IR 上方都注明它在这一段里指谁。指针也变了：`%a_ptrs_38` 直接就是 `#blocked1`，因为循环外的 `make_range` 一开始就生成以 `#blocked1` 为 `parent` 的 `#slice`。

### 8. 用 `FileCheck` 把结果固定成测试

「某个转换应该被消掉」这种结论，Triton 用 lit 测试固定下来。`combine.mlir` 里最短的一个用例：

```mlir title="combine.mlir 的 @range"
// RUN: triton-opt %s -split-input-file -allow-unregistered-dialect -tritongpu-remove-layout-conversions -cse | FileCheck --dump-input-context=10 %s

// CHECK: [[$target_layout:#.*]] = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>

// CHECK-LABEL: range
tt.func @range() -> tensor<1024xi32, #layout1> {
  %0 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #layout0>
  %1 = ttg.convert_layout %0 : tensor<1024xi32, #layout0> -> tensor<1024xi32, #layout1>
  // CHECK-NOT: ttg.convert_layout
  // CHECK: tt.return %0 : tensor<1024xi32, [[$target_layout]]>
  tt.return %1: tensor<1024xi32, #layout1>
}
```

`RUN` 行说怎样跑：把这个文件喂给 `triton-opt`，只跑一个 pass（外加 `cse`），输出交给 `FileCheck`，按同一个文件里的 `CHECK` 行核对。这个用例断言两件事：输出里没有 `convert_layout`；返回的 `%0` 直接就是目标 layout。

| 写法 | 断言什么 |
|---|---|
| `CHECK-LABEL` | 找到这一行，后面的检查只在这个函数里进行 |
| `CHECK` | 按先后次序出现，中间隔多少行都行 |
| `CHECK-NOT` | 前后两个 `CHECK` 之间不出现 |
| `CHECK-NEXT` / `CHECK-SAME` | 紧接的下一行 / 同一行后面 |
| `CHECK-DAG` | 出现即可，不论次序 |
| `%[[A:.+]]`，之后写 `%[[A]]` | 捕获一个 SSA 名，后面再引用 |
| `[[$target_layout:#.*]]` | 捕获 layout 的别名；带 `$` 的跨函数有效 |

Table: 常用的 `CHECK` 写法

最后一行的用处：输入文件里写的 `#layout1` 不会出现在输出里，打印器会重新编成 `#blocked`、`#blocked1`……所以先按内容找到那个 layout，记住它这次叫什么，后面再引用。

> [!NOTE] Java 经验参照：这是快照测试，但断言的是你关心的那几行
> lit 加 FileCheck 的形状，Java 工程师在快照 / approval 测试里见过：跑一遍、把输出和一份期望文本比对。差别在**断言的粒度**。快照测试通常比对全文，改一个无关的字段，几十个快照一起变红，久而久之大家条件反射地「重新录制」，测试就失去了意义。
>
> `CHECK` 只钉住关心的几行，中间的输出随便变。写 lit 测试时值得先问一句：这一条 `CHECK` 钉的是不是这个 pass 的职责？

`RemoveLayoutConversions` 把函数参数也当锚点，正是为了方便写这种测试：给参数标上一个 layout，不用真的写一个 load，就有了传播的起点。怎样从一份几百行的 IR 缩出一个最小用例，见[《编译器开发者的工作台》](/ml-compiler-developer-workbench.html)。

## 四、`AccelerateMatmul`：换上 Tensor Core，再清理一次

第一次清理之后，循环里的 `dot` 仍然用着 FMA 的 `#blocked` 累加器，下降出来是普通的乘加指令。`AccelerateMatmul` 把它换到 Tensor Core 上：选一个 MMA 版本，定下 `#mma` 和 `#dot_op` 两个 layout，把 `dot` 自己改掉。它同样只管自己，前后各插转换，由紧跟着的第二次 `RemoveLayoutConversions` 收拾。

### 1. 选哪个 MMA 版本

#### 1.1 每一代硬件的偏好列表

`getMMAVersionSafe(computeCapability, dotOp)` 按架构给一个**偏好列表**，取第一个 dtype、shape 都合法的：

| compute capability | 偏好列表 | 含义 |
|---|---|---|
| < 75 | {1} | Volta `mma.884`，已弃用，见 1.2 |
| 75 – 89（Turing、Ampere、Ada） | {2} | `mma.sync.m16n8k16` |
| 90（Hopper） | {3, 2} | 先试 `wgmma`，不行退回 `mma.sync` |
| 100 – 119（Blackwell 数据中心） | {5, 2}（部分 INT8 组合只有 {2}） | 先试 `tcgen05.mma`，不行退回 v2 |
| 120 – 129（Blackwell 消费级） | {2} | 没有 `tcgen05` |

Table: 各 compute capability 的 MMA 版本偏好

本文的目标是 `cuda:80`，用 v2。

#### 1.2 什么情况用不上

| 版本 | 要满足的条件 |
|---|---|
| 全部 | 两个 f32 输入要求 `inputPrecision = tf32`；写成 `ieee` 就不用 Tensor Core |
| v2 | 只看 dtype：FP8、f16、bf16、f32（TF32）、f64、i8 |
| v3 | 不支持三维的 batch matmul；K ≥ 256 / 位宽（bf16 是 16）；warp 数是 4 的倍数；M 是 64 的倍数、N 是 8 的倍数；dtype 是 FP8、i8、f16、bf16 或 f32；FP8 累加到 f32 时，`max_num_imprecise_acc` 不能小于 32 |
| v5 | 只支持二维；K、M、N 的要求同 v3；warp 数是 4 或 8；不支持 f64；整数只支持 i8 × i8 → i32 |

Table: 各版本的 MMA 能用的条件

列表里没有一个合法，就整个留在 FMA 路径。`BlockedToMMA` 开头还有两道门槛：

- compute capability 小于 80（Volta、Turing）直接退回 FMA，并提示这条路径已弃用；
- f64 只在 80、90 和 100–119 上用 Tensor Core，其他型号的 f64 Tensor Core 不划算。

v3 或 v5 不合法时，编译器发一条 remark：`MMA version 3 acceleration not applied due to unsupported shapes or data types.`。这是「为什么 kernel 没走 `wgmma`」的第一手诊断。用 `triton-opt --tritongpu-accelerate-matmul` 跑能直接看到；从 Python 编译时，要设 `MLIR_ENABLE_DIAGNOSTICS=remarks`。

### 2. `warpsPerCTA`：4 个 warp 怎么分 M 和 N

#### 2.1 谁剩的指令多，就在谁上多分

每个 warp 负责 C 的一块。沿 M 切还是沿 N 切，由 `getMmaV2WarpsPerCTA` 决定：

```cpp title="getMmaV2WarpsPerCTA"
  SmallVector<int64_t> reps = {ceil(shape[0], int64_t{16}),
                               ceil(shape[1], int64_t{8})};
  SmallVector<unsigned> warps = {1, 1};
  // Balance repetitions to reduce register pressure, breaking ties toward M
  // because the lhs instruction tile uses more registers than the rhs.
  while (product(warps) < numWarps) {
    if (reps[0] >= reps[1]) {
      warps[0] *= 2;
      if (reps[0] != 1)
        reps[0] /= 2;
    } else {
      warps[1] *= 2;
      reps[1] /= 2;
    }
  }
```

`reps` 是一个 warp 沿 M、N 各要发几条 `m16n8` 指令。每次把 warp 数翻倍，翻在 `reps` 大的那一边。代入 `[128, 128]`、4 个 warp：

| 步骤 | `warps` | `reps`（M、N） | 下一步翻哪边 |
|---|---|---|---|
| 开始 | [1, 1] | [8, 16] | N 多，翻 N |
| 第 1 次 | [1, 2] | [8, 8] | 相等，翻 M |
| 第 2 次 | [2, 2] | [4, 8] | 够 4 个 warp，停 |

Table: `[128, 128]`、4 个 warp 时 `warpsPerCTA` 的计算过程

得到 `warpsPerCTA = [2, 2]`，每个 warp 算 C 的 `[64, 64]`，每个 k16 要 4 × 8 = 32 条 `m16n8k16`。这就是[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)里那个 `#mma` 的来历。

#### 2.2 切法决定 A、B 各要几份

算 C 的一块，需要 A 的对应行和 B 的对应列。所以排在同一行的 warp 要同一段 A，同一列的 warp 要同一段 B，各自在寄存器里存一份：

![warpsPerCTA 怎样切 C，以及 A、B 各有几份](/img/in-post/triton-compiler-layout-optimization-and-tensor-cores-warps-per-cta.svg)

**A 的份数 = `warpsPerCTA[1]`，B 的份数 = `warpsPerCTA[0]`**。中间和右边两种切法，每个 warp 都算 `[64, 32]`，工作量一样；差别是 A、B 哪个复制得多。

平手时为什么翻 M？注释里的理由是寄存器压力：一条 `m16n8k16` 要的 A 是 16 × 16，B 是 16 × 8，A 占的寄存器多一倍。在 M 上多分 warp，每个 warp 手上的 A 就少。

#### 2.3 例外：两个 `dot` 首尾相接

`warpsPerTileV2` 在调用上面的函数之前，先看同一个 Region 里有没有另一个 `dot` 与它有数据依赖（前后两个方向都找）。有的话：

- 另一个 `dot` 已经是 `#mma`：直接沿用它的 `warpsPerCTA`；
- 否则全部 warp 放在一个方向上：`shape[0] >= shape[1]` 时放 M，得到 `[numWarps, 1]`；否则放 N，得到 `[1, numWarps]`。

attention 的 P·V 就是这种情形，[第七章](#七pvmma--dot_op-为什么不用搬)会看到这条规则换来了什么。

> [!NOTE] Hopper 的规则
> `wgmma` 以一个 warp group（4 个 warp）为单位执行，一条指令盖住 M 方向的 64 行，每个 warp 分到 16 行，所以 `instrShape = [16, N, 256 / 位宽]`，bf16 时 K 是 16；N 按 C 的列数选，最大 256。`warpsPerTileV3` 从 `[4, 1]` 起步，剩下的 warp 再往两边分；下游还接着另一个 `dot` 时，也全部放在 M 上，得到 `[numWarps, 1]`。

### 3. `kWidth`：每个线程沿 K 连续拿几个

`#mma` 定下之后，A、B 的 layout 就由它推出：`#dot_op<{opIdx, parent = #mma, kWidth}>`。`kWidth` 是每个线程沿 K 连续持有几个元素，等于 32 / 位宽：bf16、f16 是 2，FP8 是 4，TF32 是 1。`mma` 指令的操作数是 32 位寄存器，一个寄存器正好装两个 bf16。

一条 `mma.m16n8k16` 的 A 是 16 × 16，32 个 lane 这样分：

![mma.m16n8k16 的 A 操作数怎样分给 32 个 lane](/img/in-post/triton-compiler-layout-optimization-and-tensor-cores-a-fragment.svg)

T0 持有第 0、8 行的列 0、1 和列 8、9，共 8 个 bf16、4 个寄存器。这张图与《layout 系统与 Linear Layout》里 [C 的 fragment 图](/triton-compiler-layouts-and-linear-layout.html#51-fragmenttensor-core-把结果放在哪)左半边一模一样：C 是 16 × 8，A 是 16 × 16，多出来的 8 列用同样的线程再铺一遍。第七章的结论就建立在这一点上。

> [!NOTE] 位宽要按 load 进来时的算
> `convertDotOperandForMMA` 用的位宽来自 `computeOrigBitWidth`：它沿操作数往上找到 `load`，取元素的**原始**位宽，穿过 `convert_layout` 和类型转换。假如 A 是从 FP8 load 出来、再 `to(bf16)` 得到的，就按 FP8 取 `kWidth = 4`，不是 2。这样 load 出来的 FP8 以每线程 4 个连续的形式进入 `#dot_op`，类型转换在 `#dot_op` 下做，省一次重排。

### 4. 两条改写路径：操作数放寄存器，还是放 shared memory

`mma.sync` 的操作数在**寄存器**里，`wgmma` 的操作数在 **shared memory** 里（B 必须，A 可选）。改写因此分成两条路：

```cpp title="Hopper 与 Ampere 的两条改写路径（有删节）"
if (mmaResult.versionMajor == 3) {                       // Hopper
  if (!aFromLoad)
    a = convertDotOperandForMMA(a, 0, bitwidth, ...);    // 算出来的 A：留在寄存器的 #dot_op
  else
    a = getSharedMemoryMMAOperand(a, rewriter, 0, ...);  // 从 load 来的 A：放进 shared memory
  b = getSharedMemoryMMAOperand(b, rewriter, 1, ...);    // B 总是 shared memory
  newDot = triton::nvidia_gpu::WarpGroupDotOp::create(...);
} else {                                                 // Ampere
  a = convertDotOperandForMMA(a, 0, minBitwidth, ...);   // 两个操作数都是寄存器里的 #dot_op
  b = convertDotOperandForMMA(b, 1, minBitwidth, ...);
  newDot = DotOp::create(...);
}
rewriter.replaceOpWithNewOp<ConvertLayoutOp>(dotOp, dotOp.getType(), newDot->getResult(0));  // 结果转回原来的 layout
```

- **Ampere**：`tt.dot` 还是 `tt.dot`，只是三个操作数和结果换了 layout。
- **Hopper**：操作数变成 `ttg.local_alloc` 出来的 `memdesc`，`tt.dot` 变成 `ttng.warp_group_dot`，它是异步的。
- **Blackwell**：另一个 pattern `BlockedToMMAv5` 处理，累加器进 Tensor Memory（`ttng.tmem_alloc`），`tt.dot` 变成 `ttng.tc_gen5_mma`。

后两者的异步语义见[《异步硬件路径》](/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html)。

> [!NOTE] f32 输入想要更高精度：F32DotTC
> `tl.dot` 的 `input_precision` 可以写成 `tf32x3`、`bf16x3`、`bf16x6`。Coalesce 之后有一个 pass 专门处理它们：把每个 f32 拆成几个低精度数之和，用几次 Tensor Core 乘加拼出接近 f32 的结果。`tf32x3` 用三次 TF32 乘加，只在 compute capability ≥ 80 上做；`bf16x3`、`bf16x6` 把 f32 拆成几个 bf16。`tf32` 不经过这个 pass，直接用 TF32 模式，尾数丢 13 位；`ieee` 不用 Tensor Core。本例的输入是 bf16，都用不到。

### 5. 改写之后：3 变 7

`AccelerateMatmul` 之后的循环体，新增的 4 个用「新」标出：

```mlir title="AccelerateMatmul 之后的 7 个 convert_layout"
// #blocked：FMA 的累加器 layout；#blocked1：A 的 load；#blocked2：B 的 load 与 C 的 store
%acc_42 = ttg.convert_layout %acc_40 : tensor<128x32xbf16, #blocked1> -> tensor<128x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
%acc_43 = ttg.convert_layout %acc_41 : tensor<32x128xbf16, #blocked2> -> tensor<32x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
%acc_44 = ttg.convert_layout %acc_37 : tensor<128x128xf32, #blocked> -> tensor<128x128xf32, #mma>          // 新：累加器进 #mma
%acc_45 = ttg.convert_layout %acc_42 : tensor<128x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
          -> tensor<128x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>                      // 新：A 换 parent
%acc_46 = ttg.convert_layout %acc_43 : tensor<32x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
          -> tensor<32x128xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>                      // 新：B 换 parent
%acc_47 = tt.dot %acc_45, %acc_46, %acc_44 ... -> tensor<128x128xf32, #mma>
%acc_48 = ttg.convert_layout %acc_47 : tensor<128x128xf32, #mma> -> tensor<128x128xf32, #blocked>          // 新：结果转回
// ……循环之后
%8 = ttg.convert_layout %0 : tensor<128x128xbf16, #blocked> -> tensor<128x128xbf16, #blocked2>             // store 前，原有
```

又是「局部改写、前后隔离」：新 `dot` 的三个操作数各插一个转换进来，结果插一个转换出去，外面的世界仍是 `#blocked`。只看这一段，累加器每轮要在 FMA 和 `#mma` 两个 layout 之间来回一趟，比改写之前还糟。

### 6. 第二次清理：7 变 3

同一个 `RemoveLayoutConversions` 再跑一遍，锚点还是那四个，但 `dot` 的结果现在是 `#mma`：

1. **`#mma` 从 `dot` 往下传**：经 `%acc_48`、`yield` 传到循环的 iter_arg 和结果，再穿过 `truncf`，一直到 `store` 跟前。累加器进出的两个转换成了恒等。
2. **A、B 的 load layout 往下传**：经过两级 `#dot_op` 转换，到 `dot` 为止。
3. **重写**：7 个都成了恒等或能互相抵消；`dot` 的 A、B 前各补一个，直接从 load 的 layout 到 `#dot_op<parent = #mma>`；`store` 前补一个 `#mma → #blocked2`。

{% include anim.html name="triton-compiler-layout-optimization-and-tensor-cores-second-run-steps" title="第二次 RemoveLayoutConversions 把 7 个 convert_layout 收回 3 个的逐步演示（只画相关的 op）" %}

累加器从此整个循环都待在 `#mma` 里：`C[10, 17]` 一直在 T8:7。连它的初值也直接生成为 `#mma` 的常量 0，因为「常量」可以按任何 layout 生成。

A、B 的两个转换消不掉，也不该消：load 要每线程 8 个连续元素，Tensor Core 要 fragment，两者本来就不同。流水化会把它们变成「写进 shared memory，再用 `ldmatrix` 读出来」，与等待 load 的时间重叠起来（[《软件流水》](/triton-compiler-software-pipelining.html)）。

## 五、`OptimizeThreadLocality` 与 `OptimizeDotOperands`

这两个 pass 在 matmul 上都没有改动，各自处理一类常见写法。按运行次序，前者在第一次清理之后，后者在第二次清理之后。

### 1. `OptimizeThreadLocality`：循环里只加自己手上的

#### 1.1 没有它会怎样

softmax、layernorm 里常见这样的行规约：每轮 load 一块，沿行求和，累加到结果上。

```python title="循环里的行规约"
for i in range(n):
    acc += tl.sum(tl.load(ptr + i * step), axis=1)      # 每块 [32, 128]
```

一行 128 个元素分在 32 个线程手上。`tl.sum` 每次都要把 32 个线程的部分和合并成一个，两两合并要 5 次 `shfl.sync`（warp 内 shuffle）。循环 n 轮，就是 5n 次。

加法满足结合律，跨线程的合并其实可以留到最后只做一次。

#### 1.2 怎么改

lit 测试 `optimize-locality.mlir` 里的一个用例，输入 `[32, 128]`，layout 是 `[1, 2], [1, 32], [4, 1]`。一趟盖 32 × 2 = 64 列，一行 128 列要铺两趟，所以每个线程持有一行里的 4 个：

![先在线程内加，再跨线程加](/img/in-post/triton-compiler-layout-optimization-and-tensor-cores-reduce-lane-local.svg)

pass 把循环拆成两段规约：

1. **循环里**：把输入 reshape 成 `[32, 32, 4]`，允许元素换次序（`allow_reorder`），最后一维就是「一个线程手上的 4 个」。只沿这一维规约：3 次加法，不通信。累加器相应变成 `[32, 32]`，每个线程一个。
2. **循环后**：沿原来的维再规约一次，把 32 个线程的结果合并，5 次 shuffle，最后与原来的初值合并。

n 轮循环的 shuffle 从 5n 次变成 5 次。

#### 1.3 什么时候生效

- 循环里的规约是单个 f32 之类的浮点 `add` / `mul` / `max` / `min`；
- 输入是二维以上的 `#blocked`，规约最内维，并且直接来自 `tt.load`；
- 每个线程在规约维上持有不止 1 个元素，否则循环里没有可加的；
- 规约的结果只喂给一个累加 op，累加 op 只喂给 `scf.for` 的 `yield`，累加器的初值是常量。

这个 pass 还有两小块工作：给 `tt.gather` 和「先允许重排的 reshape、再 reduce」这种组合选更省通信的 layout。

规约沿哪几位通信，由 layout 里管规约维的是寄存器位、lane 位还是 warp 位决定，见[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html#九自测)的自测题；生成的指令见[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)。

### 2. `OptimizeDotOperands`：把转置并进 shared memory 的读写

`tl.dot(a.T, b)` 这类写法，操作数在进 `dot` 之前先过一次转置。转置本身不改变数据，只改变下标的读法，不必单独做一次。四条 pattern：

| pattern | 匹配 | 改写 | 效果 |
|---|---|---|---|
| `SwizzleShmemConvert` | 到 `#dot_op` 的转换，源是 `trans(x)` | 按转置后的形状选 swizzle，把 `x` 写进 shared memory，转置 `memdesc`，再 `local_load` 成 `#dot_op` | 转置折进 shared memory 的读写，不单独做 |
| `FuseTransMMAV3Plus` | Hopper 及以后：`local_alloc(trans(x))` | 变成 `memdesc_trans(local_alloc(x))` | `wgmma` 的操作数描述符支持转置，零成本 |
| `ReshapeMemDesc` | Hopper 及以后：`local_alloc(reshape(x))`，shared memory 是 `wgmma` 用的布局 | 变成 `memdesc_reshape(local_alloc(x))` | 同上 |
| `RewriteMmaOperandViewsToMemDescForDotOp` | `warp_group_dot`、`tcgen05` 的操作数是 linear 形式的 shared 布局，上面有一串视图类 op | 把这一串改写到 `memdesc` 上 | 视图不搬数据 |

Table: OptimizeDotOperands 的四条 pattern

第一条是 Ampere 上的情形。转置之后的 `local_load` 用带 `.trans` 的 `ldmatrix`，硬件在把 8 × 8 小块分给各 lane 时顺手转置，见[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)。

## 六、epilogue 的 `#mma → #blocked` 为什么消不掉

流水化之后，整个 kernel 只剩一个 `convert_layout`：

```mlir title="最终 TTGIR 的 epilogue"
// #mma：[2, 2] 的累加器 layout；#blocked1：[1, 8], [2, 16], [4, 1]，B 的 load 与 C 的 store 共用
%0 = arith.truncf %acc_62#0 : tensor<128x128xf32, #mma> to tensor<128x128xbf16, #mma>
// ……
%8 = ttg.convert_layout %0 : tensor<128x128xbf16, #mma> -> tensor<128x128xbf16, #blocked1>
tt.store %out_69, %8, %7 : tensor<128x128x!tt.ptr<bf16>, #blocked1>
```

### 1. 两端各是什么

- **`#mma` 一端是 `tt.dot`**。C 的 fragment 怎样分给 32 个 lane，由 `mma.m16n8k16` 这条指令规定，没有哪个 pass 能改。
- **`#blocked1` 一端是 `tt.store`**。它有 16384 个元素，远多于 128 个线程，`isExpensiveLoadOrStore` 为真。layout 由 Coalesce 按 AxisInfo 选定：每线程 8 个连续 bf16，正好一条 128 bit 的 store。

两端要的东西不一样，看 C 的第 10 行就清楚：

![C 的第 10 行从 #mma 到 store 的 layout](/img/in-post/triton-compiler-layout-optimization-and-tensor-cores-c-row10-mma-to-store.svg)

`#mma` 里，这一行由两个 warp 轮流持有，每个线程只拿相邻的 2 列；`store` 要整行都归 warp 1，每个线程拿连续的 8 列。`C[10, 17]` 得从 warp 0 的 T8 送到 warp 1 的 T34。

### 2. 三种办法为什么都不行

两个锚点之间只有一个 `truncf`。`RemoveLayoutConversions` 的三种办法各卡在一步：

| 办法 | 走到哪一步 | 卡在哪 |
|---|---|---|
| 前向传播 | `#mma` 从 `dot` 经 `yield` 传到循环结果，穿过 `truncf`，到 `store` 跟前 | `store` 是锚点，不重写；它没有结果，`#blocked1` 也传不上来。于是在它的操作数前补回这个转换 |
| 后向重物化 | 从 `%0` 往上：`truncf` 可以重算，再往上是循环结果 `%acc_62#0` | `scf.for` 的结果不能穿过，整个切片放弃。就算穿过去，产出它的 `dot` 也不能重算 |
| 三种 hoist | 找 `ext` / `broadcast`、`scf.if`、到 `#dot_op` 的转换 | 一个都没有：`truncf` 是变窄的，目标也不是 `#dot_op` |

Table: 三种办法各卡在哪一步

所以它留下了：两端都是硬件决定的 layout，而 Tensor Core 的输出 fragment 与合并访存的线程排布，就是不一样的。

### 3. 搬了多少

用基向量表把 16384 个元素逐个算一遍：**12288 个（四分之三）要换 warp**，3968 个只换 lane，128 个不动。有元素要换 warp，按[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html#6-转换代价的判定)的判定，只能走 shared memory。

- **搬的是 bf16，不是 f32**。前向传播让 `truncf` 留在 `#mma` 一侧，转换补在它之后：先截断，再搬。`[128, 128]` 的 bf16 是 32 KB，f32 要 64 KB。
- **分两轮搬，每轮 16 KB**。一轮是「写、barrier、读」，两轮之间再加一个，共 3 个 barrier。
- **不多占 shared memory**。kernel 的 `ttg.shared = 32768`，是流水线 A、B 各两个缓冲的大小：2 × 128 × 32 × 2 + 2 × 32 × 128 × 2 字节。这 16 KB 用的是其中一段地址，因为循环结束后那些缓冲已经不用了。怎样复用见[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)。

### 4. 占多大比例

它只做一次，循环要做 K / 32 次。取 K = 512，每个 block 的工作量：

| 部分 | 次数 | 每次 | 合计 |
|---|---:|---|---|
| 从 global memory 读 A、B | 16 轮 | 8 KB + 8 KB | 256 KB |
| `mma.sync` | 16 轮 | 每个 warp 4 × 8 × 2 = 64 条 | 每个 warp 1024 条 |
| epilogue 转换 | 1 | 写 32 KB、读 32 KB shared memory，3 个 barrier | 一次 |
| 写回 C | 1 | 32 KB | 32 KB |

Table: K = 512 时循环与 epilogue 各做多少事

K 越大，它摊得越薄；K 只有 32 或 64 的小矩阵上，它的份量就很可观。《GPU Kernel 工程》把它列为 Triton 相对手写 kernel 的固有开销之一，在这里可以指名：就是这一个 `convert_layout`。

### 5. 能不能不转

用 Gluon（[《异步硬件路径》](/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization.html)）可以。它让用户自己指定 layout，直接以 `#mma` 做 store：

- 每个 lane 持有的 2 个相邻 bf16 正好 32 bit，发 `st.global.b32`；
- 一条指令 32 个 lane，写的是 8 行、每行 16 字节，不是合并访存，但省掉了一次 shared memory 往返。

哪个快取决于 epilogue 占多大比例。编译器的固定策略是选合并访存。

## 七、P·V：`#mma → #dot_op` 为什么不用搬

### 1. P 从哪来，下一个 `dot` 要什么

attention 的一个 block 里有两个首尾相接的 `dot`：

- 第一个算 $$Q K^{T}$$，结果经 softmax 得到注意力权重 P，形状 `[M, N]`：M 是 query 的个数，N 是 key 的个数；
- 第二个算 $$P V$$，P 是它的 **A 操作数**。P 的 N 这一维，在第二个 `dot` 里是被求和的 K 维。

softmax 逐元素的部分不改 layout，所以 P 停在第一个 `dot` 的 `#mma` 上。第二个 `dot` 要 A 是 `#dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>`。问题就成了：从 C 的 fragment 到 A 的 fragment，要不要搬数据？

取 P 为 `[128, 64]`，看第 10 行，重点看 `P[10, 8]`：

![P 作为第二个 dot 的 A 操作数：两种 warp 排布](/img/in-post/triton-compiler-layout-optimization-and-tensor-cores-pv-two-arrangements.svg)

### 2. `warpsPerCTA = [4, 1]`：两张基向量表完全相同

两个 layout 的基向量表（写成（行, 列）的增量）：

| 输入位 | C 的 `#mma` | A 的 `#dot_op` |
|---|---|---|
| 寄存器 1、2、4、8、16、32 | (0,1)、(8,0)、(0,8)、(0,16)、(0,32)、(64,0) | 同左 |
| lane 1、2、4、8、16 | (0,2)、(0,4)、(1,0)、(2,0)、(4,0) | 同左 |
| warp 1、2 | (16,0)、(32,0) | 同左 |

Table: `[128, 64]`、`warpsPerCTA = [4, 1]` 时 C 与 A 的基向量

- **lane 位相同**，是因为 C 和 A 的 fragment 本来就是同一种分法：高 3 位选 8 行，低 2 位选相邻的两列。
- **warp 位相同**，是因为 4 个 warp 全切在 M 上，每个 warp 手上本来就有自己那 32 行的全部 64 列。
- **寄存器位相同**，是因为两边都从左到右、每 8 列铺一遍。

两张表相同，目标的逆复合源就是恒等：8192 个元素，每一个都已经在它该在的寄存器里。转换**什么也不用做**，连寄存器都不用换。

让编译器确认。写一个只含这个转换的 TTGIR，下降到 LLVM 方言，数生成的指令：

```mlir title="mma2dot.mlir：只含 #mma → #dot_op 的转换"
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
#dst = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.target" = "cuda:80"} {
  tt.func public @mma2dot(%p: tensor<128x64xf16, #mma>, %ptrs: tensor<128x64x!tt.ptr<f16>, #dst>) {
    %0 = ttg.convert_layout %p : tensor<128x64xf16, #mma> -> tensor<128x64xf16, #dst>
    tt.store %ptrs, %0 : tensor<128x64x!tt.ptr<f16>, #dst>
    tt.return
  }
}
```

```bash title="下降到 LLVM 方言并数指令"
triton-opt mma2dot.mlir --allocate-shared-memory --convert-triton-gpu-to-llvm=compute-capability=80 \
  | grep -oE 'st\.shared[^ ]*|nvvm\.barrier|shfl\.sync\.[a-z]+' | sort | uniq -c
```

把目标换成 store 用的 `<{[1, 8], [4, 8], [4, 1]}>`，或者把 `warpsPerCTA` 换成 `[2, 2]`，再各跑一次：

| 转换（`[128, 64]` 的 f16） | 轮数 | `st.shared` | barrier | `shfl` |
|---|---:|---:|---:|---:|
| `#mma [4, 1]` → A 的 `#dot_op` | 0 | 0 | 0 | 0 |
| `#mma [4, 1]` → store 的 `#blocked` | 2 | 8 条 `v4.b32` | 3 | 0 |
| `#mma [2, 2]` → A 的 `#dot_op` | 8 | 8 | 15 | 0 |

Table: 三种转换各生成多少条 shared memory 指令

第一行就是 FlashAttention 在 Triton 里「P 不落 shared memory」的机制。Triton 没有为它写特例代码，这是 Linear Layout 算出来的。

### 3. `warpsPerCTA = [2, 2]`：每个 warp 缺一半的列

第三行走了 shared memory，还分了 8 轮。原因在 warp 位：

| 输入位 | C 的 `#mma` | A 的 `#dot_op` |
|---|---|---|
| warp 1 | (0,8)：隔 8 列换一个 warp | (0,0)：两个 warp 持有同样的内容 |
| warp 2 | (16,0) | (16,0) |

Table: `warpsPerCTA = [2, 2]` 时 warp 位的基向量

A 操作数要求**每个 warp 持有自己那些行的全部 K**：一个 warp 要独立算完它那块 C，就得有完整的行。而 `[2, 2]` 的 `#mma` 把列分给了两个 warp，各持有一半。`P[10, 8]` 算完只在 warp 1 的 T40:2，第二个 `dot` 要 warp 0 的 T8:6 和 warp 1 的 T40:6 都有它。

所以链式 `dot` 才有[第四章](#四acceleratematmul换上-tensor-core再清理一次)那条例外：不管寄存器压力是否平衡，把 warp 全放在 M 上。**第一个 `dot` 的 warp 排布，要服从第二个 `dot` 的需要**。attention kernel 比 matmul 多一个 `dot`，两个 `dot` 之间却没有 shared memory 往返，靠的就是这条规则。

### 4. 用 Python 再数一遍

基向量表就够验证，不需要 GPU，也不需要 `triton-opt`：

```python title="数出第二个 dot 要的元素有多少不在本 warp"
def index(bases, reg, lane, warp):
    row = col = 0
    for value, vectors in ((reg, bases["reg"]), (lane, bases["lane"]), (warp, bases["warp"])):
        for bit, (r, c) in enumerate(vectors):
            if value >> bit & 1:
                row ^= r
                col ^= c
    return row, col

def places(bases):                              # 下标 → 持有它的所有位置 {(warp, lane, reg)}
    table = {}
    for w in range(4):
        for l in range(32):
            for r in range(1 << len(bases["reg"])):
                table.setdefault(index(bases, r, l, w), set()).add((w, l, r))
    return table

lane = [(0, 2), (0, 4), (1, 0), (2, 0), (4, 0)]           # 两种排布、两个 layout 都一样
reg_a = [(0, 1), (8, 0), (0, 8), (0, 16), (0, 32)]        # A 操作数：每个 warp 有整行 64 列
cases = {
    "[4, 1]": (dict(reg=reg_a + [(64, 0)], lane=lane, warp=[(16, 0), (32, 0)]),
               dict(reg=reg_a + [(64, 0)], lane=lane, warp=[(16, 0), (32, 0)])),
    "[2, 2]": (dict(reg=[(0, 1), (8, 0), (0, 16), (0, 32), (32, 0), (64, 0)], lane=lane, warp=[(0, 8), (16, 0)]),
               dict(reg=reg_a + [(32, 0), (64, 0)], lane=lane, warp=[(0, 0), (16, 0)])),
}
for name, (c, a) in cases.items():
    src, dst = places(c), places(a)
    need = [(e, p) for e, ps in dst.items() for p in ps]
    cross = sum(p[0] not in {q[0] for q in src[e]} for e, p in need)
    same = sum(p in src[e] for e, p in need)
    print(name, "slots", len(need), "cross warp", cross, "unchanged", same)
    print("  P[10, 8]", sorted(src[10, 8]), "->", sorted(dst[10, 8]))
```

```text title="输出"
[4, 1] slots 8192 cross warp 0 unchanged 8192
  P[10, 8] [(0, 8, 6)] -> [(0, 8, 6)]
[2, 2] slots 16384 cross warp 8192 unchanged 256
  P[10, 8] [(1, 8, 2)] -> [(0, 8, 6), (1, 8, 6)]
```

`[4, 1]` 时 8192 个位置全部不动。`[2, 2]` 时 A 有两份，共 16384 个位置要填，恰好一半的元素本 warp 手上没有。

## 八、本文小结

1. `RemoveLayoutConversions` 的第一阶段是前向传播：锚点（昂贵的 load / store、`dot`、atomic、TMA、TMEM）的结果 layout 沿 def-use 链往下游推，`convert_layout` 收到源的 layout 就成了恒等；冲突时访存 op 保 `#blocked`，其他偏 `#mma`；不是锚点的就地改类型，锚点不重写，在操作数前补转换。
2. 第二阶段是后向重物化：把转换的源在目标 layout 下重算一遍。搬的代价是 32 × 字节数，重算的代价看切片里的 op 在切片外还有没有人用。走到循环结果、函数参数或不能重算的 op，整个放弃。之后是三种 hoist，把转换挪到更小的张量上、更少执行的分支里，或紧挨 load 的地方。
3. 本例的个数：23 → 3 → 7 → 3 → 1。第一次清理里，前向传播消掉循环里数据上的绕道，后向重物化消掉 16 个地址计算上的转换；`AccelerateMatmul` 加 4 个；第二次清理收回来；流水化把 A、B 的两个并进 `local_load`。流水化之后还有第三次清理，本例没有变化。
4. `AccelerateMatmul` 按架构的偏好列表选 MMA 版本（Ampere 2、Hopper 3 退 2、Blackwell 5 退 2、消费级 Blackwell 2），v3、v5 不合法时发 remark。Ampere 的操作数进寄存器 `#dot_op`；Hopper 的 B 和从 load 来的 A 进 shared memory，换成 `warp_group_dot`。
5. `warpsPerCTA` 让 M、N 两个方向剩下的指令数平衡，平手偏向 M；A 在 block 内有 `warpsPerCTA[1]` 份，B 有 `warpsPerCTA[0]` 份。`kWidth = 32 / 原始位宽`。
6. `OptimizeThreadLocality` 把循环里的行规约拆成两段：循环里只加线程自己手上的元素，跨线程的合并留到循环后做一次。`OptimizeDotOperands` 把操作数上的转置、reshape 折进 shared memory 的读写或 `memdesc` 视图。
7. epilogue 的 `#mma → #blocked` 消不掉：一端是 `dot` 的 fragment，一端是合并写的 store，四分之三的元素要换 warp。它搬的是截断后的 bf16，32 KB 分两轮，3 个 barrier，scratch 复用流水线缓冲的地址。
8. attention 的 P 从 `#mma` 到 `#dot_op`，在 `warpsPerCTA = [4, 1]` 下是恒等，零指令；在 `[2, 2]` 下每个 warp 缺一半的列，要过 shared memory。所以链式 `dot`（M ≥ N 时）把 warp 全放在 M 上。

到这里 layout 已经定下，但循环还是朴素的「load → dot → load → dot」，每轮都等 load 完成再算。[《软件流水》](/triton-compiler-software-pipelining.html)讲怎样让 load 与计算重叠。

## 九、自测

1. 一个 kernel 里 `x = tl.load(ptrs)`（大张量）后接 `y = x * 2.0`、`tl.store(out_ptrs, y)`，两个指针张量的 AxisInfo 相同。Coalesce 之后有几个 `convert_layout`？`RemoveLayoutConversions` 之后呢？

   <details markdown="1"><summary>答案</summary>
   Coalesce 给 load 和 store 各选 layout；两者 AxisInfo 相同、shape 相同，得到**同一个** `#blocked`。Coalesce 为 load 插 2 个（指针进、结果出），为 store 插 2 个（指针、数据），共 4 个，再加 `ConvertTritonToTritonGPU` 留下的若干。

   `RemoveLayoutConversions` 之后是 0 个。`y` 只从 load 收到 layout（store 没有结果，传不出 layout），它恰好就是 store 要的那个，所以 store 的数据前不用补转换。两串指针计算由后向重物化直接按这个 layout 生成。
   </details>

2. 把第七章的实验改成 B 操作数：`#mma<{[4, 1]}> → #dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>`，张量是 `[64, 128]`，作为 P·V 里的 V。预测走哪条路，并说明理由。

   <details markdown="1"><summary>答案</summary>
   走 shared memory，先失败的是 `warp` 位。`warpsPerCTA = [4, 1]` 把 4 个 warp 切在结果的 M 上，而 V 没有 M 这一维：4 个 warp 都要**整份** V，B 的两个 warp 位都是 (0, 0)。`#mma` 却把 V 的 64 行分给了 4 个 warp，每个只有 16 行。

   lane 位也对不上：C 的 lane 低 2 位管列、高 3 位管行，每个线程持有一行里相邻的 2 列；B 要每个线程沿 K（V 的行）连续持有 2 个。所以 V 通常从 load 来，直接以 `#dot_op<{opIdx = 1}>` 进 `dot`，只有 P 能免费。
   </details>

3. 正文里 `y = acc + bias` 选了 `#mma`。如果写回之前还有一步 `s = tl.sum(y, axis=0)`，这个选择还可能差在哪？

   <details markdown="1"><summary>答案</summary>
   规约的代价由 layout 决定：沿 axis = 0 把同一列的元素加起来，管行的位落在寄存器上就是线程内加法，落在 lane 上要 shuffle，落在 warp 上要跨 warp 交换。`#mma` 里行由寄存器、lane 的高 3 位和一个 warp 位共同管；`bias` 的 `#blocked`（每行 8 个 lane 或 16 个 lane 横排）里，行主要由寄存器和 warp 位管。两者的 shuffle 次数和跨 warp 交换量不同，哪个便宜要按具体形状算。

   `resolveConflicts` 不算这笔账。它只看 op 是不是访存、layout 是不是 `#mma`，既不看转换的字节数，也不看下游规约的通信量。
   </details>

4. `[64, 256]` 的 `tt.dot` 结果、`num_warps = 8`，v2。`getMmaV2WarpsPerCTA` 给出什么？如果改成 `[256, 64]`？两种情况下 A、B 各有几份？

   <details markdown="1"><summary>答案</summary>
   `[64, 256]`：`reps = [4, 32]`，三次都是 N 多：`[1, 2]`、`[4, 16]` → `[1, 4]`、`[4, 8]` → `[1, 8]`、`[4, 4]`，停。`warpsPerCTA = [1, 8]`。

   `[256, 64]`：`reps = [16, 8]`。M 多 → `[2, 1]`、`[8, 8]`；平手偏 M → `[4, 1]`、`[4, 8]`；N 多 → `[4, 2]`、`[4, 4]`，停。`warpsPerCTA = [4, 2]`。

   两种情况每个 warp 都算 `[64, 32]`，要 64 行 A、32 列 B，每个 warp 的寄存器占用相同。差的是份数：`[1, 8]` 时 A 有 8 份、B 有 1 份；`[4, 2]` 时 A 有 2 份、B 有 4 份。
   </details>

5. 为什么 `AccelerateMatmul` 不直接把 `tt.dot` 的操作数改成 `#dot_op<{parent = #mma}>` 并要求上游的 load 直接生成这个 layout，而是插 `convert_layout` 再指望 `RemoveLayoutConversions` 处理？

   <details markdown="1"><summary>答案</summary>
   职责分离。`AccelerateMatmul` 是一个局部 pattern，只看得见 `dot` 自己；load 与 `dot` 之间可能隔着类型转换、缩放、mask，甚至另一个 `dot`，改上游需要沿 def-use 链的全局分析，那正是 `RemoveLayoutConversions` 的工作。

   而且 load 的 `#blocked` 是 Coalesce 为合并访存选的，**不能**改成 `#dot_op`，fragment 的排布不是合并访存友好的。两者之间的转换在 Ampere 上本来就必须存在，流水化之后由写 shared memory 加 `ldmatrix` 承担。

   「局部改写、前后隔离、全局清理」是 Triton 所有 layout pass 的统一写法，每个 pass 因此都能保持简单。
   </details>

[^q0]: 第一次 `RemoveLayoutConversions` 之后剩 3 个：A、B 进 `dot` 各一个，store 前一个；流水化之后只剩 store 前那一个。它的一端是 `tt.dot`：结果 layout 是 `#mma`，即 `mma.m16n8k16` 的 C fragment 在各 lane 寄存器里的硬件规定布局，任何 pass 都不能改。另一端是 `tt.store`：张量有 16384 个元素，多于 128 个线程，也是锚点，layout 是 Coalesce 按 AxisInfo 选的 `#blocked`（`[1, 8], [2, 16], [4, 1]`），每线程 8 个连续 bf16，一条 128 bit store。两个锚点之间只有 `truncf`：前向传播把 `#mma` 带到 `store` 跟前，`store` 不重写，只能在操作数前补回转换；后向重物化从 `truncf` 往上走到 `scf.for` 的结果就放弃，产出它的 `dot` 也不能重算；三种 hoist 都不适用。两个 layout 差在 warp 位上，16384 个元素里 12288 个要换 warp，只能走 shared memory。详见[第三章](#三第一次-removelayoutconversions23-变-3)与[第六章](#六epilogue-的-mma--blocked-为什么消不掉)。

[^q1]: 因为这时下游要的不是合并访存的排布，而是下一条 `mma` 的 A fragment，它与 C fragment 是同一种分法。`warpsPerCTA = [4, 1]` 时，`#mma` 与 `#dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>` 的基向量表逐项相同：lane 高 3 位选 8 行、低 2 位选相邻两列，4 个 warp 都切在 M 上，寄存器位也一致。目标的逆复合源是恒等，每个元素已经在它该在的寄存器里，编译出来 0 条 `st.shared`、0 个 barrier。条件是 4 个 warp 全在 M 上：A 要求每个 warp 持有自己那些行的**全部 K**，若第一个 `dot` 用 `[2, 2]`，每个 warp 只有一半的列，同一个转换要分 8 轮过 shared memory，15 个 barrier。`warpsPerTileV2` 检测到链式 `dot` 且 M ≥ N 时把 warp 全放在 M 上，正是为了保住这一点。详见[第七章](#七pvmma--dot_op-为什么不用搬)。
