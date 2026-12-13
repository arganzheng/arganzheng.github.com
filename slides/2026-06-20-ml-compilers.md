---
layout: slides
title: "ML 编译器内部：从 SSA、MLIR 到 Triton 编译器"
subtitle: "系列精华 · 十三篇正文每篇一页，每个可观察的编译结果都能追到一个 pass"
permalink: /slides/ml-compilers.html
series: ml-compilers
date: 2026-06-20 23:30:00 +0800
author: arganzheng
description: "《ML 编译器内部》系列的分享用幻灯片：IR / SSA / pass 的骨架、LLVM 与 NVPTX、MLIR 的 Operation / Dialect / Pattern Rewrite / Dialect Conversion、Triton 编译器七篇（前端、AxisInfo、layout 与 Linear Layout、layout 优化与 Tensor Core、软件流水、下降到 LLVM、缓存与运行时）、TVM 的另一条路、编译器开发者的工作台。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> **一个编译器 = IR + pass + lowering**；Triton 把 **layout 放进类型**、把**决定放进 pass**、把**正确性放进 verifier 与分析**——每一个可观察的编译结果（一条 `ld.global.v4`、一个 `bar.sync`、一个 `convert_layout`、两个 shared memory 缓冲）都能追到某一个 pass 与它依赖的某一个分析。

| 段 | 篇 |
|---|---|
| 通用编译器 | 01 骨架 · 02 LLVM |
| MLIR | 03 IR 结构 · 04 怎样改 IR |
| Triton 编译器 | 05 前端 · 06 AxisInfo · 07 layout · 08 layout 优化 · 09 流水 · 10 下降 · 11 缓存与运行时 |
| 另一条路与工作台 | 12 TVM · 13 工作台 |

<aside class="notes" markdown="1">
总纲：/ml-compiler-internals.html。
</aside>

---

## 从 Python 到 SASS：Triton 的流水线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 160}}}%%
flowchart TB
    subgraph FE["前端（05）"]
        direction LR
        PY["Python AST"] --> TTIR["TTIR"]
    end
    subgraph MID["TritonGPU（06–09）"]
        direction LR
        TTGIR["TTGIR<br/>类型带 layout"] --> OPT["Coalesce · Matmul · Pipeline"]
    end
    subgraph BE["后端（10–11）"]
        direction LR
        LL["LLVM IR"] --> PTX["PTX"] --> SASS["SASS"]
    end
    FE --> MID --> BE
    AX["AxisInfo（06）"] -. "三量传播" .-> MID
```

---

## 01 · 编译器的骨架：IR、SSA 与 pass

**标量 IR 丢了「这是矩阵乘」——所以另起块级 IR**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
flowchart TB
    src["源码"] --> fe["前端"] --> ir1["IR"] --> me["中端优化"] --> ir2["IR（优化后）"] --> be["后端"] --> mc["机器码"]
    classDef ir fill:#dde9f7,stroke:#2e6da4
    class ir1,ir2 ir
```

<aside class="notes" markdown="1">
原文 /compiler-skeleton-ir-ssa-and-passes.html。
结论原文：**渐进式下降每层丢一类信息**——标量 IR 丢了「这是矩阵乘」，所以 ML 编译器另起块级 IR。
AxisInfo 传播 contiguity / divisibility / constancy。
</aside>

<!-- v -->

### mem2reg 怎样给 sum 放 φ、重命名

![mem2reg 处理 sum：定义块、活跃块、支配边界、放 φ、重命名](/img/in-post/compiler-skeleton-ir-ssa-and-passes-mem2reg-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /compiler-skeleton-ir-ssa-and-passes.html 四.4，原文里这张图可以逐步播放。a.addr、n.addr 只 store 一次，load 直接换成 %a、%n，不放 φ。s 的定义块 entry、for.body，i 的定义块 entry、for.inc；DF(for.body) = DF(for.inc) = {for.cond}，两个变量在 for.cond 入口活跃，各放一个 φ。重命名从 entry 沿 CFG 深度优先：entry 把当前值设成 0；进 for.cond 填 [ 0, %entry ]；for.body 把 s 改成 %add，for.inc 把 i 改成 %inc；回边补 [ %add, %for.inc ]、[ %inc, %for.inc ]；for.end 出栈时撤销回 %s.0，ret %s.0。
</aside>

<!-- v -->

### 活跃变量：逆序迭代到不动点

![sum 的活跃变量分析：逆序逐块迭代三轮到不动点](/img/in-post/compiler-skeleton-ir-ssa-and-passes-liveness-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /compiler-skeleton-ir-ssa-and-passes.html 五.2，原文里这张图可以逐步播放。每轮按 for.end → for.inc → for.body → for.cond → entry 算 out = 后继 in 之并、in = use ∪ (out − def)。第 1 轮 in 依次是 {s}、{i}、{a, s, i}、{a, n, s, i}、{a, n}；第 2 轮 for.inc、for.body 的 in 变成 {a, n, s, i}；第 3 轮没有变化。for.end 入口只有 s 活跃。
</aside>

<!-- v -->

## 要点

**SSA 让 def-use 成为数据结构**

| 要点 | 细节 |
|---|---|
| **SSA 让 def-use 成为数据结构**，φ 在汇合处 | `mem2reg` 后 `sum` 变成两个 φ |
| 数据流分析 = 格 + 传递函数 + 不动点 | pass 的「变换 → 清理」节奏；`-O2` 是 119 项 pass、126 次 dump |
| LICM 外提 load 要靠别名分析 | `restrict` → `noalias` 才外提；`TritonLICM` 不做别名分析，循环里没有写才外提 `tt.load` |

---

## 02 · LLVM：所有 ML 编译器共同的后端

**NVPTX 不做寄存器分配——`ptxas` 是第二个编译器**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
flowchart TB
    cu[".cu / Triton"] --> nvvm["NVVM IR<br/>（LLVM 方言）"] --> nvopt["libnvvm / LLVM<br/>中端 + 后端 1"] --> ptx["PTX<br/>虚拟 ISA"] --> ptxas["ptxas<br/>后端 2：寄存器分配"] --> sass["SASS"]
    classDef ir fill:#dde9f7,stroke:#2e6da4
    class nvvm,ptx ir
```

<aside class="notes" markdown="1">
原文 /llvm-the-shared-backend-and-nvptx.html。AMD 直接打印 NumVgprs / Occupancy。
结论原文：一切是 `Value`；后端三件事——但 **NVPTX 不做寄存器分配，`ptxas` 是第二个编译器**；`align` 决定向量宽度；内联汇编让 LLVM 对 `mma` 无知。
</aside>

<!-- v -->

## 要点

**ptxas 是第二个编译器——寄存器它分配**

| 要点 | 细节 |
|---|---|
| `align 16` → 一条 `ld.global.v4` | `align 4` → 四条 `b32` |
| 地址空间 1 / 3 / 5 = global / shared / local | `ptxas -v --regAllocOptLevel=2`；`n_regs` 来自 `cuFuncGetAttribute` |

---

## 03 · MLIR（上）：Operation、Region、Dialect

**基础设施 / 内容分离；Block 参数代替 φ**

| MLIR | 对应 LLVM |
|---|---|
| Operation（任意方言） | Instruction（固定集合） |
| Block 参数 | φ |
| Region（嵌套） | 没有——控制流平铺 |
| Dialect | 一个 IR 就是一个方言 |
| `RankedTensorType` 的 encoding 槽位 | Triton 把 layout 放进这里 |

<aside class="notes" markdown="1">
原文 /mlir-ir-structure-dialects-and-ods.html。
结论原文：基础设施 / 内容分离**；Operation 是唯一单位，Region / Block / Value；通用形式 = 数据结构打印；ODS 十几行生成五百行；Trait 静态、Interface 动态；**Block 参数代替 φ**；Type / Attribute 唯一化不可变 → **改 layout 只能建新 op**。
补充要点：LICM 只用 4 个接口就能对任意方言工作；`scf → cf` 后 Block 参数与 `mem2reg` 的 φ 逐行对应
</aside>

---

## 04 · MLIR（下）：怎样改 IR

**pass + pattern rewrite + dialect conversion 三种机制**

| 机制 | Triton 里的例子 |
|---|---|
| pass | `Passes.td → passes.cc → compiler.py` 链 |
| pattern rewrite | `make_ttir` 八个 pass 全是 pattern；canonicalize 默认不做 CSE |
| dialect conversion | `ConvertTritonToTritonGPU`：TypeConverter 加默认 `#blocked`，target materialization = `convert_layout` |

<aside class="notes" markdown="1">
原文 /mlir-passes-pattern-rewriting-and-dialect-conversion.html。linalg.matmul 在笔记本上跑出 16。
结论原文：三种机制——**pass**（`builtin.module(func.func(...))` 嵌套、analysis 默认失效）、**pattern rewrite**（改动全经 rewriter、greedy 到不动点、`fold` 不建 op）、**dialect conversion**（类型一起变、adaptor、materialization、延迟提交；单条 pattern 失败只撤销自己，必须合法的 op 转不了才整体回滚）。
补充要点：`unrealized_conversion_cast` 是未完成转换的痕迹
</aside>

<!-- v -->


### canonicalize 逐个处理 5 行：判死、fold、pattern

![--canonicalize 处理 (x*8 + 7) - x*8 的 5 行：工作表与每个 op 的判死、fold、pattern](/img/in-post/mlir-passes-pattern-rewriting-and-dialect-conversion-greedy-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /mlir-passes-pattern-rewriting-and-dialect-conversion.html 三.2–3，原文里这张图可以逐步播放。top-down：前序入表再反转，按程序顺序出表；每个 op 先判死、再 fold（常量不试）、再 pattern。3 + 4 折成 7，新常量入表，%c3、%c4 变死 op 被删；%d = subi(%c, %b2) 的 fold 要 %b2 与 %b 是同一个值，两个 muli 还是两个值，不命中；第 2 轮无改动，收敛。先 CSE 再 canonicalize 才能把 %d 折成 7。
</aside>

<!-- v -->

### ConvertTritonToTritonGPU 逐 op 合法化 K 循环

![ConvertTritonToTritonGPU 逐 op 合法化 matmul 的 K 循环：判定、新建的 op 与新旧值映射表](/img/in-post/mlir-passes-pattern-rewriting-and-dialect-conversion-tt2ttg-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /mlir-passes-pattern-rewriting-and-dialect-conversion.html 四.4，原文里这张图可以逐步播放。前序收集后逐个处理：合法跳过，不合法先 fold 再 pattern。tt.func 动态合法跳过；scf.for 由 SCFForPattern 换 block 参数类型；tt.dot：16384 / (4 × 32) = 128 ≥ 16 → sizePerThread [4, 4]（#blocked8），a、b、c 各插一个 convert_layout；yield 处 #blocked8 对不上 #blocked，先插 unrealized_conversion_cast，提交时换成 ttg.convert_layout。所有改动只记在映射表里，最后一次性提交。
</aside>

<!-- v -->

### 常见误区

- 「canonicalize 会做所有代数简化」——只做规范化、默认不做 CSE；`(x*8+7)-x*8` 要先 CSE 再 canonicalize

---

## 05 · Triton 前端：Python AST → TTIR

**`JITFunction` 存源码不执行；特化 key 四成分**

```python
@triton.jit
def add(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)     # splat + arange：contiguity 的唯一来源
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)          # tt.addptr：类型化地址，AxisInfo 的对象
```

<aside class="notes" markdown="1">
原文 /triton-compiler-frontend-python-ast-to-ttir.html。
结论原文：`JITFunction` 保存源码不执行；**特化 key**（dtype、constexpr、16 的倍数、等于 1）；`CodeGenerator` 是 `ast.NodeVisitor`，每个节点一次 builder 调用；`for` → `scf.for`（空跑找携带值）。
补充要点：`tt.divisibility = 16` 从**实参对齐**来——同一个 kernel，指针不对齐就是另一份编译；`constexpr` 折叠 vs 物化；`Combine` 模式认形状不认语义（隔着 `broadcast` 不合并）
</aside>

<!-- v -->

### 一个 `+` 怎么变成 `tt.addptr`：后序访问，IR 一行行长出来

![a_ptr + offs_m[:, None] * stride_am 后序访问 AST、逐行生成 IR](/img/in-post/triton-compiler-frontend-python-ast-to-ttir-addptr-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-frontend-python-ast-to-ttir.html 四.3，原文里这张图可以逐步播放。visit_BinOp 先左后右：Name a_ptr、Name stride_am 不生成 IR；Subscript 生成 tt.expand_dims（%a_ptrs，[128] → [128, 1]）；mul 的类型检查先把 stride_am splat 成 [128, 1]（%a_ptrs_5），再 arith.muli（%a_ptrs_6）；回到 +，类型检查把标量指针 a_ptr splat 成 [128, 1]（%a_ptrs_7，在 muli 之后），按指针类型分派生成 tt.addptr（%a_ptrs_8）。sanitize_overflow 生成的 i64 溢出检查在 debug 关闭时没人用，被 canonicalize 删掉。Triton v3.8.0 semantic.py。
</aside>

<!-- v -->

### `for` 到 `scf.for`：空跑一遍找携带变量，再真的翻译

![matmul K 循环从 for 到 scf.for：lscope 与生成的 IR](/img/in-post/triton-compiler-frontend-python-ast-to-ttir-for-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-frontend-python-ast-to-ttir.html 四.6，原文里这张图可以逐步播放。14 步：k 先指向 ub.poison 占位；拷 liveins；临时 block 里空跑循环体，a、b、acc、a_ptrs、b_ptrs 指向临时值；block.erase() 后按 liveins 顺序比较，携带变量依次是 a_ptrs、b_ptrs、acc；lscope 复原；scf.for iter_args(%a_ptrs_34 = %a_ptrs_12, %b_ptrs_35 = %b_ptrs_20, %acc_36 = %acc)；第二次遍历生成 tt.load、tt.dot、tt.addptr；scf.yield %a_ptrs_38, %b_ptrs_41, %acc_37；循环后 acc 指向 %acc_21#2。Triton v3.8.0 code_generator.py visit_For / _find_carries。
</aside>

---

## 06 · AxisInfo：编译器凭什么知道一条 load 可以 128 bit

**三量逐 op 传递——`splat + arange` 是 contiguity 唯一来源**

| 表达式 | contiguity, divisibility, constancy | 结果 |
|---|---|---|
| `pid * 1024 + arange(1024)` | [1024], [1024], [1] | 128 bit |
| `pid * n + arange(1024)` | [1024], **[1]**, [1] | divisibility 1 → 标量 load |
| `multiple_of(pid * n, 16)` 之后 | [1024], [16], [1] | 恢复（写在参数 `n` 上挂不上） |
| matmul 的 `a_ptrs` | [1, 32], [2, 16] | alignment 8 |

<aside class="notes" markdown="1">
原文 /triton-compiler-ttir-analysis-axisinfo.html。
结论原文：三个量 **contiguity / divisibility / constancy** 的格与 gcd join，逐 op 传递；`splat + arange` 是 contiguity 的唯一来源，参数属性是 divisibility 的来源；$$\text{vec} = \min(128/\text{位宽},\ \text{contiguity},\ \text{alignment})$$，mask 用 constancy。
</aside>

<!-- v -->


### 常见误区

- 「contiguity 大就 128 bit」——还需 divisibility 对齐与 mask constancy

<!-- v -->

### 三个变体逐 op 推演：分叉在 divisibility

![三个变体沿 use-def 逐 op 推演 AxisInfo](/img/in-post/triton-compiler-ttir-analysis-axisinfo-three-variants-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-ttir-analysis-axisinfo.html 第七章，原文里这张图可以逐步播放。pid [1][1][1]；乘数 1024 / %n / %n；pid * X 的 divisibility 1024 / 1 / 1（第三栏 muli 上的提示覆盖成 16）；splat constancy 1024；arange [1024][2^30][1]；addi contiguity 都是 1024，divisibility 1024 / 1 / 16；addptr（f32，指针 16 字节）16 / 4 / 16；alignment 4 / 1 / 4。tl.multiple_of(n, 16) 写在 kernel 参数上挂不上（set_attr 跳过 tt.func 的参数），要写在 pid * n 上。Triton v3.8.0 lib/Analysis/AxisInfo.cpp。
</aside>

---

## 07 · layout 系统与 Linear Layout

**layout 写在类型里；Linear Layout = GF(2) 线性映射**

| `[64, 64]` 默认 `#blocked` | 哪些位管什么 |
|---|---|
| lane（5 位） | 列的低 5 位 |
| warp 位 2 | 行 1 |
| 寄存器 | 行 2..32 |
| 到 `#mma` | 需 shared memory（warp 位 → lane 位的换位） |

<aside class="notes" markdown="1">
原文 /triton-compiler-layouts-and-linear-layout.html。
结论原文：layout = 硬件位置（寄存器、lane、warp）→ 张量下标的函数，写在类型里**；`#blocked` / `#slice` / `#mma` / `#dot_op`；**Linear Layout = GF(2) 上的线性映射**，基向量表；转换代价由 $$dst^{-1} \circ src$$ 逐维 `quotient` 判定；Coalesce 按 AxisInfo 定 `order` 与 `sizePerThread`。
补充要点：默认 layout 每线程 1 元素；A tile → `[1, 8], [8, 4], [4, 1]`（sizePerThread、threadsPerWarp、warpsPerCTA）
</aside>

<!-- v -->

### GF(2) 求值：基向量逐位异或

![4 warp × 4 线程、4 × 4 张量：由 L(1,0)、L(2,0)、L(0,1)、L(0,2) 四个基向量异或出 L(3, 3) = (3, 0) 与全表 (t, w ⊕ t)](/img/in-post/triton-compiler-layouts-and-linear-layout-gf2-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-layouts-and-linear-layout.html 四.2，原文里这张图可以逐步播放。LinearLayout.h 注释的例子：基向量 L(1,0) = (1,1)、L(2,0) = (2,2)、L(0,1) = (0,1)、L(0,2) = (0,2)。t = 3、w = 3 四个位都是 1：(1,1) ⊕ (2,2) = (3,3)，⊕ (0,1) = (3,2)，⊕ (0,2) = (3,0)。其余格子是 L(t,0) ⊕ L(0,w)，全表 (t, w ⊕ t)，一个 swizzle。
</aside>

<!-- v -->

### 转换代价：跨不跨 warp

![[2, 4] 张量从 A 转到 B：4 个元素跨 warp，quotient(warp) 失败，走 shared memory；转到 C：只在 warp 内的 lane 间交换，剩 {register, lane}，走 shuffle](/img/in-post/triton-compiler-layouts-and-linear-layout-cvt-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-layouts-and-linear-layout.html 四.6，原文里这张图可以逐步播放。2 warp × 2 lane × 2 寄存器。A → B：[0,2]（T0:1 → T2:0）、[0,3]、[1,0]、[1,1] 跨 warp；B⁻¹A 第三行 (1, 0, 0)，目标 warp 位 = 源 register 位，quotient(warp) 失败，走 shared memory。A → C：C 是单位矩阵，C⁻¹A = A，quotient(warp) 成功，剩 register 与 lane 互换，lane 剥不掉，走 warp 内 shuffle。
</aside>

<!-- v -->


### 常见误区

- 「`sizePerThread` 是用户选的」——Coalesce 由 AxisInfo 推出

---

## 08 · layout 优化与 Tensor Core 路径

**两阶段把 convert_layout 从 23 个压到 1 个**

| 量 | 数 |
|---|---|
| `[128, 128]` tile | `warpsPerCTA = [2, 2]` |
| `#mma → #dot_op` | `[4, 1]` 下零 shared memory；`[2, 2]` 下 8 条 `st.shared` + 15 barrier |
| epilogue 的 `convert_layout` | 被 `dot` 与 `store` 两个锚夹住——消不掉 |

<aside class="notes" markdown="1">
原文 /triton-compiler-layout-optimization-and-tensor-cores.html。
结论原文：`RemoveLayoutConversions` 两阶段——锚点前向传播 + 冲突消解 + 后向重物化（代价模型）+ 三种 hoist：**23 → 3 → 7 → 3 → 1** 个 `convert_layout`；`AccelerateMatmul` 选 MMA 版本、`warpsPerCTA` 偏向 M、`kWidth = 32 / 位宽`。
</aside>

<!-- v -->

### 后向重物化：combine.mlir 的 @remat

![后向重物化：@remat 的切片、代价比较与重写](/img/in-post/triton-compiler-layout-optimization-and-tensor-cores-remat-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-layout-optimization-and-tensor-cores.html 二.6，原文里这张图可以逐步播放。1024 个 i32、4 个 warp；#layout0 线程 0 持有 0、128、…、896，#layout1 持有 0–3、512–515。前向传播没有锚点；%3 的后向切片 = muli + 两个 make_range（make_range 处停）。转换代价 32 × 4096 = 131072，重算只计 muli 的 4096（%2 还被 %5 用着），值得重算；%5 复用 %2'；清理与 -cse 之后只剩 make_range、muli、addi，全在 #layout1 上。
</aside>

<!-- v -->

### 第二次 RemoveLayoutConversions：7 个回到 3 个

![第二次 RemoveLayoutConversions：锚点、前向传播、重写与清理](/img/in-post/triton-compiler-layout-optimization-and-tensor-cores-second-run-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-layout-optimization-and-tensor-cores.html 二.7 与五.1，原文里这张图可以逐步播放。锚点：两个 load、dot、store（store 没有结果，什么也不登记）。#mma 从 dot 只往下游传：%59 → yield → %arg10 与循环结果 → %55、truncf → store 前的转换；load 的 layout 传到 dot 操作数处停下；没有冲突。重写把 7 个转换都变成恒等，dot 与 store 不重写，getValueAs 在操作数前补回 3 个；清理后剩 3 个。store 前那个的后向切片走到 scf.for 结果就失败。
</aside>

<!-- v -->


### 常见误区

- 「所有 `convert_layout` 走 shared memory」——三条路，同 warp 内的用 shuffle / 寄存器重排
- 「epilogue 的转换是优化没做好」——两端被硬件决定锚住；Gluon 或 TMA store 是绕法

---

## 09 · 软件流水：`num_stages` 变成了什么

**软件流水：缓冲数 = stage 差；Gluon 跳过全部自动 pass**

| `num_stages = 3` | Ampere | Hopper |
|---|---|---|
| 缓冲数 | **2** | 3（`wgmma` 异步 +1） |
| prologue | 2 次 load | TMA + mbarrier |
| 等待 | `async_wait {num = 2}` | `pendings = 1` |
| iter_args | 15 | 4 |

<aside class="notes" markdown="1">
原文 /triton-compiler-software-pipelining-hopper-blackwell-gluon.html。
结论原文：`AssignLatencies`（提前 (S−1)/(层级+1) 个迭代）→ `ScheduleLoops`（最长 latency 路径分 stage）→ `LowerLoops`（**缓冲数 = stage 差**）→ `PipelineExpander`；Hopper `wgmma` 异步 +1 缓冲、TMA + mbarrier；Blackwell TMEM + `tcgen05`；`warp_specialize` 三区；**Gluon 跳过全部自动 pass**。
补充要点：warp specialization：默认区 4 warp epilogue、1 warp MMA、2 warp TMA
</aside>

<!-- v -->

### 四个 pass 怎样改写 K 循环

![四个 pass 逐步改写 matmul K 循环：latency、stage、cluster，拆成拷贝与等待，再按迭代 × stage 展开](/img/in-post/triton-compiler-software-pipelining-hopper-blackwell-gluon-stages-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-software-pipelining-hopper-blackwell-gluon.html 二.3–二.5，原文里这张图可以逐步播放。num_stages = 3、K 缩小为 4 次迭代：load 的 latency = (3 − 1) / 1 = 2，到 yield 的距离 2、stage 0；convert 与 dot 距离 0、stage 2；addptr 是 load 地址的距离 1 依赖，进 stage 1，排在 load 的 cluster 之前。LowerLoops：stageDiff = 2 个缓冲，load 拆成 stage 0 的 async_copy + commit 和 stage 2 的 async_wait + local_load。PipelineExpander（不剥离 epilogue）：序言是迭代 0、1 的 stage 0，稳态每轮做迭代 i 的 dot 与迭代 i+2 的拷贝，越界的迭代 4、5 拷贝由谓词 k < K − 64 关掉；updateWaits 把 num 定为 2。
</aside>

<!-- v -->


### 常见误区

- 「`num_stages = 3` → 3 个缓冲」——缓冲数 = stage 差 = 2

---

## 10 · TritonGPU 到 LLVM：tile 级 op 怎样变成每线程指令

**layout 编译成 XOR 地址算术；TTGIR 里一个 barrier 都没有**

| kernel | 生成的指令 |
|---|---|
| rowsum | 7 加 + 5 shuffle + 16 字节 |
| matmul | 64 条 `mma.sync`、26 条 `ldmatrix`、24 条 `cp.async`、9 个 barrier |
| shared memory | 流水线缓冲 32 KB、epilogue scratch 16 KB，生命期不重叠 → `ttg.shared = 32768` 不是 48 KB |

<aside class="notes" markdown="1">
原文 /triton-compiler-lowering-tritongpu-to-llvm.html。
结论原文：张量 → 每线程 struct；`applyLinearLayout` 把基向量 XOR 成地址算术；`load` 按 `vec` 发谓词 `ld.global.vN`；`reduce` 三级由规约维落在 register / lane / warp 位决定；`convert_layout` 三条路；`AllocateSharedMemory` **着色复用**；`Membar` 区间相交插 barrier——**TTGIR 里一个 barrier 都没有**。
补充要点：`mma.sync` 是内联汇编——LLVM 对它无知（见《LLVM》那一篇）
</aside>

<!-- v -->

### Membar 怎样插出 matmul 的 9 个 barrier

![Membar 沿程序顺序扫 matmul 的 TTGIR：prologue、循环体、epilogue 每条访存 op 的判断与之后的读写记录，Membar 插 #1–#6，convert_layout 的 lowering 自己发 #7–#9](/img/in-post/triton-compiler-lowering-tritongpu-to-llvm-membar-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-lowering-tritongpu-to-llvm.html 第九章第 3 节，原文里这张图可以逐步播放。A 在 [0, 16384)、B 在 [16384, 32768)、scratch 在 [0, 16384)。prologue：迭代 1 的 A 拷贝写 %a[1]，memdesc_index 没有子切片偏移，按整块与迭代 0 的写相交（WAW）→ 前插 #1，B 不插；async_wait 后插 #2。循环体：wait 后插 #3；迭代 i+2 的 A 拷贝与本轮 local_load 的读相交（WAR）→ 前插 #4，B 不插；第二个 wait 后插 #5；回边第二遍不再插。epilogue：async_wait {num = 0} 后插 #6；convert_layout 前记录已空不插，lowering 两轮自己发 #7–#9。共 Membar 6 + lowering 3 = 9。
</aside>

---

## 11 · 编译流水线的组织、缓存、运行时与 AMD

**缓存组原子、key 五成分；AMD 直出 ISA 无第二编译器**

| 量 | 数 |
|---|---|
| 元数据字段 | 34 个 |
| block | `32 × num_warps` |
| gfx942 | wave 64、MFMA 32×32×8、144 VGPR、0 spill、Occupancy 3 |

<aside class="notes" markdown="1">
原文 /triton-compiler-ptx-cubin-cache-runtime-and-amd.html。
结论原文：`compile()` 按阶段表逐级、`metadata` 累积、缓存组原子；**key 五成分**（含 `libtriton.so` 哈希）；惰性加载、所有 kernel 共用的 C launcher、`cuLaunchKernelEx`；AMD：layout pass 共用、`#amd_mfma`、自己的流水器、**LLVM 直出 ISA、无第二编译器**。
补充要点：dump / override：`MLIR_ENABLE_DUMP`、`TRITON_KERNEL_OVERRIDE`
</aside>

<!-- v -->

### add_kernel 四次调用：内存缓存与磁盘缓存各在哪一次命中

![add_kernel 四次调用走过的两级缓存：第一次两级都未命中、跑五级编译；同参数内存命中；BLOCK_SIZE=512 落到新目录；新进程内存未命中、磁盘命中](/img/in-post/triton-compiler-ptx-cubin-cache-runtime-and-amd-cache-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /triton-compiler-ptx-cubin-cache-runtime-and-amd.html 六.3，原文里这张图可以逐步播放。教程 add_kernel，n_elements = 98432（16 的倍数）。调用 1（BLOCK_SIZE=1024，grid (97,1,1)）：kernel_cache 未命中；compile() 用五成分算出目录 7G26…，没有 __grp__add_kernel.json，跑 ttir → ttgir → llir → ptx → cubin 五级，写 .source 到 .json，最后写组文件；第一次 run 时 _init_handles 才建 CudaLauncher、load_binary。调用 2 同参数：内存命中，直接启动。调用 3（BLOCK_SIZE=512，grid (193,1,1)）：内存 key 与磁盘 key 都变，新目录 B，再编一遍。调用 4 在新进程：内存未命中、磁盘组文件齐全，命中，跳过全部五级，仍惰性加载。BLOCK_SIZE 两个值 × n 的三类特化 × 两种架构 = 12 个目录。源码 runtime/jit.py `JITFunction.run`、compiler/compiler.py `compile`、runtime/cache.py（Triton v3.8.0）。
</aside>

<!-- v -->


### 常见误区

- 「改 `.cpp` 就生效」——要重新构建且装进 import 到的那份 Triton；否则 `triton_key` 不变、旧缓存命中

---

## 12 · TVM：调度语言与自动调优，另一条路

**算法 / 调度分离——写错只会慢、不会算错**

| 量 | 数 |
|---|---|
| CPU matmul | 1089 → 52 μs |
| Metal | 700 GFLOP/s |
| DLight | `storage_align(…, 16, 8)` 代替 swizzle |
| 搜索空间 | MetaSchedule 10⁴–10⁶ vs Triton autotune 几十个 |

<aside class="notes" markdown="1">
原文 /tvm-schedule-language-and-auto-tuning.html。
结论原文：算法 / 调度分离**——block 是算法、循环是调度；原语带形式化前置条件（写错只会慢、不会算错）；DLight 规则 = Triton 自动决定的显式版；MetaSchedule 搜带采样点的 trace；设计空间是一条轴。
补充要点：两条路的对照：Triton 把决定放进 pass（用户不可见），TVM 把决定放进调度（用户可见、可搜索）
</aside>

<!-- v -->

### CPU matmul 的五步调度原语

![CPU matmul 五步调度原语：循环嵌套与耗时逐步变化](/img/in-post/tvm-schedule-language-and-auto-tuning-primitives-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /tvm-schedule-language-and-auto-tuning.html 四.1–四.2，原文里这张图可以逐步播放。128³ f32 matmul + ReLU：原始 i、j、k 1089 μs；split j 成 16 × 8 再 reorder 成 i、j_0、k、j_1，161 μs；reverse_compute_at 把 C 挪进 j_0（新循环 ax0），156 μs；vectorize j_1、split i 成 32 × 4、parallel i_0，58 μs；decompose_reduction 拆出 Y_init，52 μs。之后再对 Y_update 的 j_1 调 vectorize：Y_update 有规约变量、又没有 init，compact dataflow 检查不过，ScheduleError。
</aside>

---

## 13 · 编译器开发者的工作台

**改编译器不必有 GPU——二分八步、加 pass 七步**

| 工具 | 用途 |
|---|---|
| `triton-opt --pass` | 单独跑一个 pass，lit 断言 |
| `MLIR_ENABLE_DUMP=1` | 每个 pass 前 dump，72 份 |
| `--run-reproducer` | 崩溃复现 |
| `TRITON_INTERPRET=1` | 编译器 bug 还是 kernel bug 的分界线 |
| lit 两种断言 | `CHECK` 精确 / `CHECK-DAG` 无序 |
| `USE_IR_LOC=ttgir` | 性能回归：采样按 TTGIR 行归因，再 `git bisect run` |

<aside class="notes" markdown="1">
原文 /ml-compiler-developer-workbench.html。
结论原文：macOS 可构建**，假 `ptxas` 编到 PTX；lit 277 文件 9.5 s、gtest 毫秒、pytest 需 GPU；`MLIR_ENABLE_DUMP` 72 份；二分八步；性能回归先固定 config、把变慢翻译成 TTGIR 的结构差异，`USE_IR_LOC=ttgir` 下用 Proton / Nsight Compute 归因，再逐 pass 对比、`git bisect run`；加 pass 七步；读 PR 倒序——**改编译器不必有 GPU**。
</aside>

<!-- v -->


### 常见误区

- 「`.llir` dump 是 lowering 刚出来的 IR」——是 `-O3` 之后的；优化前要看 MLIR LLVM 方言那一步

---

## 贯穿线：一个可观察的结果 ← 一个 pass ← 一个分析

| 你在 PTX / SASS 里看到 | 来自哪个 pass | 依赖哪个分析 |
|---|---|---|
| 一条 `ld.global.v4` | Coalesce 定 `sizePerThread`，lowering 按 `vec` 发 | AxisInfo（06） |
| 一个 `convert_layout` 留下 | RemoveLayoutConversions 消不掉的锚 | Linear Layout 代价（07、08） |
| 一个 `bar.sync` | Membar | shared memory 区间相交（10） |
| 两个 shared 缓冲 | LowerLoops：缓冲数 = stage 差 | AssignLatencies（09） |
| 64 条 `mma.sync` | AccelerateMatmul 选版本，lowering 内联汇编 | `#mma` layout（08、10） |
| 寄存器数 | **不是 Triton**——`ptxas` | （02） |

---

## 另一条贯穿线：产物只有四档寿命

| 寿命 | 典型的东西 | 后果 |
|---|---|---|
| 一个 pass 内 | AxisInfo、Membar 的读写区间、重物化的代价估算 | 看不到，只能用专门的打印开关现场重算 |
| 一次编译内 | TTIR / TTGIR、layout、提示属性、shared 偏移 | 下降到 LLVM 时整体消失 |
| 按 hash 落盘 | `.ttir` … `.cubin`、34 字段元数据 | key 不变就一直命中，跨进程跨机器 |
| 永久 | pass 的 `.cpp` / `.td`、lit 测试 | 唯一会被下一个人读到的东西 |

**IR 只记结果，不记理由**——所以定位靠逐 pass dump 加二分，而不是读日志

<aside class="notes" markdown="1">
这张表是排障方法的根据。`MLIR_ENABLE_DUMP` 做的事，就是把第二档临时拍成第三档（每个 pass 之后落一份 IR），二分法建立在这一点上；第一档根本没法「存下来再看」。
「改了没生效」有两个相反的版本：第三档太长（改了 `.cpp` 没重建，`libtriton.so` 哈希不变，命中旧 cubin）；第一档太短（改了提示但分析结论没变，而你看不到分析本身）。
用户能写进第二档的只有 `tl.multiple_of` 一族的提示属性，它不是断言——写错了不报错，直接生成错位的向量访存。
第四档是唯一留给下一个人的：一个 pass 的决定只在 lit 测试里被写成可执行的事实，这就是 Triton PR 必须带 lit 测试的原因。
详见系列总结 §三.3。
</aside>

---

## 常见误区（一）

- 「Triton 编译器决定寄存器数」——`ptxas` 决定
- 「`.llir` dump 是 lowering 刚出来的」——是 -O3 之后的
- 「canonicalize 做所有代数简化」——只规范化
- 「`Combine` 合并所有地址运算」——认形状，隔着 broadcast 不合
- 「contiguity 大就 128 bit」——还要 divisibility 与 constancy
- 「`sizePerThread` 是用户选的」——AxisInfo 推出
- 「所有 `convert_layout` 走 shared memory」——三条路
{: .fragments}

---

## 常见误区（二）

- 「epilogue 的转换是优化没做好」——被两个锚夹住
- 「`num_stages = 3` → 3 个缓冲」——2 个
- 「TTGIR 里有 barrier」——一个没有，Membar 与 lowering 插
- 「shared memory = 各缓冲之和」——着色复用
- 「改 `.cpp` 就生效」——重新构建 + 装对那份
- 「改编译器必须有 GPU」——lit / gtest / 编到 PTX 都不需要
{: .fragments}

---

## 十三个出口

| 篇 | 一个数 / 一个结论 |
|---|---|
| 01 · 02 | -O2 119 项 pass；NVPTX 不分配寄存器；align 16 → v4 |
| 03 · 04 | Block 参数 = φ；layout 在 encoding 槽位；conversion 的 materialization = `convert_layout` |
| 05 · 06 | 特化 key 四项；`divisibility` 16 从实参来；\(\text{vec}=\min(128/\text{位宽},\ \text{contiguity},\ \text{alignment})\) |
| 07 · 08 | Linear Layout = GF(2)；23 → 1 个 convert；`[4, 1]` 零 shared |
| 09 · 10 | 缓冲数 = stage 差；rowsum 7 加 + 5 shuffle；matmul 64 mma / 32 KB |
| 11 · 12 · 13 | key 含 libtriton 哈希；TVM 1089 → 52 μs；lit 9.5 s、不需 GPU |

---

## 下一步

- **往上**：《GPU Kernel 工程》的《Triton——块级编程与编译器的边界》——使用侧与边界；《PyTorch 深度实践》的《编译执行与图优化》——Inductor 生成的正是 Triton
- **往下**：《GPU Kernel 工程》的《Tensor Core、CUTLASS 与 CuTe》——`mma` / `ldmatrix` / swizzle 的手写版
- **实践**：《AI-Infra 开源贡献指南》——《编译器开发者的工作台》那一套在真实 Triton PR 里怎么用
- 原文总纲：`/ml-compiler-internals.html`；通关自测在系列总结
