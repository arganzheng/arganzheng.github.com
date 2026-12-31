---
layout: post
series: ml-compilers
title: "ML 编译器内部（15）：TVM——调度语言与自动调优，另一条路"
subtitle: "TVM: Schedule Languages and Auto-Tuning, the Other Road"
tags: [Compiler, TVM, GPU, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-31
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 TVM v0.26.0（2026-08-05）发布于本文日期之后。

同一行矩阵乘 `Y[i, j] += A[i, k] * B[k, j]`，朴素的三层循环在 CPU 上要 1089 μs，换一种循环写法只要 52 μs。算的东西一点没变，变的是循环怎么切、按什么顺序走、哪一层并行。这些决定该由谁来做？

Triton 的回答是编译器：用户给 tile 大小和 `num_warps`，layout、向量宽度、warp 怎样分工都由编译器推出来。TVM 的回答是**调度**：程序只说算什么，另有一份调度说怎么算，编译器照着它生成代码。调度可以由人写，也可以由规则（DLight）或搜索（MetaSchedule）写。本文用 TVM v0.26.0 把这条路走一遍。

贯穿本文的核心问题是：

> **同一个 `[M, N, K]` 的矩阵乘，Triton 用户决定 `BLOCK_M / BLOCK_N / BLOCK_K` 和 `num_warps`，其余交给编译器；TVM 用户（或 MetaSchedule）决定完整的循环嵌套、每一层的存储位置和线程绑定。两者的搜索空间分别有多大？[^q0] 各自把「可能做错」的风险放在了哪里？[^q1]**

## 一、总览

本文按**调度由谁来写**组织：先看清调度改的是什么，再由人手写一份 CPU 的、一份 GPU 的；然后换成规则和搜索来写；最后把各家编译器放在一起，比较它们把决定权交给了谁。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：同一行矩阵乘，先由人写调度，再由规则和搜索写，最后比较各编译器把决定交给谁
flowchart TB
    C2["<b>算法与调度分离（第二章）</b><br/>• 不分离：换一种快法就要重写一遍程序<br/>• 分离后：算什么写一份，怎么算另写一份<br/>• TVM 自成一套 IR，不建在 MLIR 上"]
    subgraph GH["人写调度：循环怎么切、数据放哪、谁来算，都由作者写明（第三到六章）"]
        direction TB
        C3["<b>TensorIR（第三章）</b><br/>• 块里是算法，块外的循环是调度<br/>• S 轴互相独立，R 轴要累加<br/>• 编出来的函数自己检查参数"]
        C4["<b>CPU 上的五步（第四章）</b><br/>• 128³ 从 1089 μs 到 52 μs<br/>• 只有循环在变，块的内容不变<br/>• 顺序不对，原语会拒绝执行"]
        C5["<b>GPU 调度（第五章）</b><br/>• 循环绑到 block 和线程<br/>• 搬进 shared memory，全局读取降到 1/64<br/>• 线程用的数多由别的线程搬来，所以要 barrier"]
        C6["<b>tensorize 与下降（第六章）</b><br/>• 16 × 16 × 16 的块换成 Tensor Core 指令<br/>• 四十多个 pass 照调度生成代码<br/>• 原语逐类对应 Triton 的自动决定"]
        C3 -->|"调度改写的就是这份 IR"| C4
        C4 -->|"同样的原语，加上线程和存储位置"| C5
        C5 -->|"内层换成专用指令，再往下降"| C6
    end
    subgraph GA["不用人写：规则给一份现成的，搜索去找更快的（第七到九章）"]
        direction TB
        C7["<b>DLight（第七章）</b><br/>• 按形状和 dtype 选规则，不搜索<br/>• 什么条件下走 Tensor Core<br/>• 一条规则就是一段调度代码"]
        C8["<b>MetaSchedule（第八章）</b><br/>• 从手写模板到带决策点的 trace<br/>• 一轮搜索：采样、变异、打分、实测<br/>• 32 次试验，148.7 → 132.1 μs"]
        C9["<b>Relax 与 MLC-LLM（第九章）</b><br/>• 模型拆成融合后的 PrimFunc<br/>• 每个 PrimFunc 再去找调度<br/>• 同一份模型编到多个后端"]
        C7 -->|"规则覆盖不到的，交给搜索"| C8
        C8 -->|"一个模型有许多个 PrimFunc"| C9
    end
    C10["<b>设计空间对照（第十章）</b><br/>• 从编译器全定，到作者全定<br/>• 搜索空间：几十个 config 对 10⁵–10⁶ 条 trace<br/>• 风险跟着决定权走"]
    C2 -->|"调度改写的对象是什么"| C3
    C6 -->|"手写要懂硬件，能不能自动写"| C7
    C9 -->|"回到开头：决定权该给谁"| C10
    classDef gh fill:#e3f2fd,stroke:#1565c0,color:#222;
    classDef ga fill:#e8f5e9,stroke:#2e7d32,color:#222;
    classDef other fill:#fff3e0,stroke:#ef6c00,color:#222;
    class C3,C4,C5,C6 gh;
    class C7,C8,C9 ga;
    class C2,C10 other;
```

**说明**：

- **算法与调度分离**：这条路从哪里来，TVM 分几层，和 MLIR 是什么关系（[第二章](#二算法与调度分离)）。
- **TensorIR**：调度改写的对象；它带的标注让变换可以被检查（[第三章](#三tensorir)）。
- **CPU 上的五步**：每一步看循环怎样变、快了多少，再看一次被拒绝的变换（[第四章](#四调度原语一个-cpu-matmul-的五步)）。
- **GPU 调度**：同样的原语，多了「绑到哪个线程」和「放在哪种内存」（[第五章](#五gpu-调度)）。
- **`tensorize` 与下降**：换上 Tensor Core 指令，再由固定的 pass 生成代码（[第六章](#六tensorize-与下降)）。
- **DLight 与 MetaSchedule**：前者查规则，后者做搜索，写出来的都是同一种调度（[第七章](#七dlight用规则写调度)、[第八章](#八metaschedule用搜索写调度)）。
- **Relax 与 MLC-LLM**：从一个算子到一整个模型（[第九章](#九relax-与-mlc-llm)）。
- **设计空间对照**：回答核心问题（[第十章](#十设计空间对照)）。

各章的实测用了不同的矩阵尺寸。为了跟得住，本文始终看结果矩阵的**第 37 行第 90 列**，四种尺寸都装得下它：

| 章 | 结果矩阵 | 第 37 行第 90 列落在哪里 |
|---|---|---|
| 四 CPU | 128 × 128 | `i` 的第 9 段第 1 个，`j` 的第 11 段第 2 个 |
| 五 GPU | 1024 × 1024 | block (0, 1) 的线程 (9, 6)，存在 `C_local[6]` |
| 七 DLight | 128 × 1024 | block 0 的 warp 9，它的第 (0, 1) 个 16 × 16 小块 |
| 八 MetaSchedule | 256 × 256 | 随 trace 而变：换一组切法，就落到另一组下标 |

Table: 同一个元素在四章里的位置

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 算法与调度分离 | 不分离会怎样<br/>Halide 的做法<br/>TVM 的分层<br/>TVM 与 MLIR 的关系 |
| 三 | TensorIR | 先跑起来<br/>SBlock 里装什么，S 和 R<br/>`tirx` 的其余部分<br/>编出来的函数怎样被调用 |
| 四 | 调度原语 | CPU matmul 的五步与耗时<br/>一次被拒绝的变换 |
| 五 | GPU 调度 | 为什么要搬进 shared memory<br/>谁搬、谁用<br/>生成的 Metal 与 CUDA C |
| 六 | `tensorize` 与下降 | 描述与实现<br/>`s_tir` pipeline<br/>原语一览 |
| 七 | DLight | 规则怎样被选中<br/>Tensor Core 规则的骨架<br/>warp 怎样分工 |
| 八 | MetaSchedule | AutoTVM、Ansor 到 MetaSchedule<br/>决策点与空间大小<br/>一轮搜索与 32 次试验 |
| 九 | Relax 与 MLC-LLM | 图层<br/>融合<br/>跨后端 |
| 十 | 设计空间对照 | 一条轴<br/>十种系统对照<br/>同一个 matmul，谁做决定 |
| 十一 | 本文小结 |  |
| 十二 | 自测 | 5 道题 |

Table: 本文的章节安排

源码都取自 TVM v0.26.0，主要在 `python/tvm/tirx/`（IR 与 lowering）、`python/tvm/s_tir/`（调度原语、DLight、MetaSchedule）、`src/s_tir/schedule/`（原语实现与合法性检查）和 `python/tvm/relax/`。CPU 与 Metal 的耗时在 Apple M 系列上测得，TVM 从源码构建，用 LLVM 22（v0.26 与 LLVM 23 不兼容），打开 `USE_METAL=ON`。第三章的小程序在 Linux CPU 上用 `pip` 装的 `apache-tvm` 0.26.0 运行。

## 二、算法与调度分离

### 1. 不分离会怎样

把同一个矩阵乘写成三种快慢不同的程序：

```c title="同一个 matmul 写三遍（示意）"
// 朴素
for (i) for (j) for (k)
    Y[i][j] += A[i][k] * B[k][j];

// CPU：j 每 8 个一段，k 提到段内循环之外，i 多线程
#pragma omp parallel for
for (i) for (j0) for (k)
    #pragma omp simd
    for (j1 = 0; j1 < 8; ++j1)
        Y[i][j0*8 + j1] += A[i][k] * B[k][j0*8 + j1];

// GPU：每个线程算 4 × 4 个元素，A、B 先搬进 shared memory
for (k0) {
    /* 搬 A_shared、B_shared，加 barrier */
    for (k1) for (i2 = 0; i2 < 4; ++i2) for (j2 = 0; j2 < 4; ++j2)
        Y_local[i2][j2] += A_shared[..][k1] * B_shared[k1][..];
}
```

三遍里，做乘加的那一行意思相同，周围的循环、下标和缓冲全都重写了。

- 换一种切法要改下标，改错一处结果就错。
- 想试十种切法，就要写十份程序，每份都要重新验证。
- 算法改了（例如多加一个偏置），十份都要跟着改。

### 2. Halide 的做法：写成两份

Halide（2012，图像处理的领域语言）把一个程序写成两份：**算法**说每个像素是什么函数，**调度**说循环顺序、分块、向量化、并行、中间结果存在哪。算法不动，换一份调度就是换一种实现。调度的每一条语句都要求保持语义，所以调度写得不好，结果应当只是慢，不是错。

TVM（2018）把它搬到深度学习。算法用张量表达式或直接用 TensorIR 写，调度用一组**原语**写：`split`、`reorder`、`bind`、`cache_read`、`tensorize` 等。

Triton 的 kernel 是**一份**代码。tile 大小和线程数是它的参数，layout、流水、指令选择由编译器的启发式决定，用户插不上手。手写的 TVM 调度正相反，这些决定全部摆在作者面前。

### 3. TVM 的分层

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：TVM 的分层：前端导入 → Relax 图层 IR → legalize 成 TensorIR PrimFunc → 调度改写 → lowering → 多后端代码生成，Relax VM 按图执行
flowchart TB
    fe["前端：PyTorch / ONNX 导入，或 relax.frontend.nn 直接写模型"]
    relax["Relax（图层 IR）：R.matmul、R.nn.relu……算子、shape、dataflow 块"]
    leg["legalize：每个算子变成一个 TensorIR PrimFunc（fused_matmul_add_relu……）"]
    stir["<b>TensorIR（s_tir，可调度）</b><br/>• 带 SBlock 的循环程序<br/>• 调度原语 / DLight 规则 / MetaSchedule 在这一层改写"]
    lower["tirx lowering pipeline：LowerInitBlock、FlattenBuffer、ThreadSync、VectorizeLoop、SplitHostDevice……"]
    cg["代码生成：LLVM（CPU）、CUDA C（→ nvcc / NVRTC）、Metal、OpenCL、Vulkan SPIR-V、ROCm……"]
    vm["Relax VM：按图执行各 PrimFunc，管理内存与设备"]
    fe --> relax --> leg --> stir --> lower --> cg --> vm

    classDef hot fill:#fdf1d6,stroke:#b9770e
    class stir hot
```

写调度、查规则、做搜索，都发生在中间高亮的 TensorIR 这一层。上面的 Relax 管整张图，下面的 lowering 照调度生成代码。

出口不止一种。默认的 `cuda` 目标输出 CUDA C 源码，再交给 `nvcc` 或 NVRTC；Metal、OpenCL、WebGPU 也输出目标语言的源码；CPU 经 LLVM 出机器码；另有 `nvptx` 目标，经 LLVM 直接出 PTX。支持的后端比 Triton 宽得多，可移植是它的设计目标之一。

> [!NOTE] 名字的来历：tirx 与 s_tir
> 旧资料里常见的 `tir` 模块，在 v0.26 拆成了两个。`tirx` 放核心 IR 定义和 lowering pass；`s_tir`（Schedulable TIR）放调度原语、MetaSchedule、DLight 和 tensor intrinsic。用 Python 写 IR 的语法叫 TVMScript，两者都从 `from tvm.script import tirx as T` 进去。

### 4. TVM 与 MLIR 的关系

TVM 也有「多层 IR、逐层下降」，看上去很像 MLIR。实际上它是**自成一套**的：IR 的类、pass 管理、改写工具都是自己写的，没有建在 MLIR 上。

![TVM 与建在 MLIR 上的 Triton：两套 IR，只在最底下用同一个 LLVM](/img/in-post/tvm-schedule-language-and-auto-tuning-tvm-vs-mlir.svg)

| 比什么 | TVM | MLIR（以 Triton 为例） |
|---|---|---|
| 有几层 IR | 固定的两层：Relax 和 TensorIR，各有自己的节点类 | 层数不限，每个方言一组 op，可以混在同一个函数里 |
| 控制流和数据怎样表示 | 语句树：`For`、`SBlock`，缓冲按下标读写 | SSA：op、region、块参数，值是不可变的 |
| 怎样加一种新东西 | 加调度原语、规则或 tensor intrinsic | 加方言、op、pattern |
| 变换由谁发起 | 调度的作者，逐条点名作用在哪个 block、哪个循环 | pass，对整个模块匹配 pattern |
| 从哪里接到 LLVM | 代码生成器直接产生 LLVM IR，或改出目标语言源码 | 先降到 LLVM 方言，再翻译成 LLVM IR |

Table: TVM 与 MLIR 的对照

两者最像的地方是「IR 归 IR，操作 IR 的工具归工具」这条分工，[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)里的方言就是同样的想法。IREE 的 Transform dialect 又把 TVM 式的调度脚本搬进了 MLIR，第十章会再遇到它。

> [!NOTE] TVM 源码里确实有一处 MLIR
> `src/arith/presburger_set.cc` 可以借用 MLIR 的 Presburger 库做整数集合运算。它只是一个数学库的可选依赖：编译开关 `USE_MLIR` 默认是 `OFF`，`pip` 装的 0.26.0 没有启用，也没有别的 pass 用到 MLIR。

## 三、TensorIR

### 1. 先跑起来

下面是矩阵乘加 ReLU，尺寸 128：

```python title="一个 PrimFunc：matmul"
@I.ir_module
class MyModule:
    @T.prim_func(s_tir=True)
    def main(A: T.Buffer((128, 128), "float32"), B: T.Buffer((128, 128), "float32"), C: T.Buffer((128, 128), "float32")):
        T.func_attr({"tirx.noalias": True})
        with T.sblock("root"):
            T.reads(); T.writes()
            Y = T.sblock_alloc_buffer((128, 128))                      # ① 中间缓冲
            for i, j, k in T.grid(128, 128, 128):                      # ② 循环
                with T.sblock("Y"):                                    # ③ block：调度的基本单位
                    vi, vj, vk = T.axis.remap("SSR", [i, j, k])        # ④ 迭代变量：S 空间、R 规约
                    with T.init():                                     # ⑤ 规约的初值
                        Y[vi, vj] = T.float32(0)
                    Y[vi, vj] = Y[vi, vj] + A[vi, vk] * B[vk, vj]
            for i, j in T.grid(128, 128):
                with T.sblock("C"):
                    vi, vj = T.axis.remap("SS", [i, j])
                    C[vi, vj] = T.max(Y[vi, vj], T.float32(0))
```

编译，再和 NumPy 的 `maximum(A @ B, 0)` 对一遍：

```python title="编译、调用、与 NumPy 对拍"
lib = tvm.tirx.build(MyModule, target="llvm", pipeline="s_tir")
out = tvm.runtime.empty(a.shape, "float32", cpu)              # C 由调用方准备
lib(tvm.runtime.tensor(a, cpu), tvm.runtime.tensor(b, cpu), out)
np.testing.assert_allclose(out.numpy(), np.maximum(a @ b, 0), rtol=1e-5, atol=1e-5)
```

```text title="对拍输出"
shape=(128, 128) dtype=float32
max_abs_error=1.33514404e-05
relu zeros=8251/16384
NumPy assert_allclose passed (rtol=1e-5, atol=1e-5)
```

16384 个元素里约一半被 ReLU 截成 0，两边都通过容差检查。此时还没有任何调度，程序已经能跑，只是慢。

### 2. SBlock 里装什么

TensorIR 是**标量循环程序**：循环写在外面，每个 `sblock` 的内容只算一个元素。调度原语作用在 block 和循环上，不作用在单条语句上。一个 block 带四样东西：

- **迭代变量**（④）：`vi, vj, vk`，以及各自的范围。block 里面只用它们，不直接用外面的循环变量 `i, j, k`。
- **读写集合**：读了 `A[vi, vk]`、`B[vk, vj]`，写了 `Y[vi, vj]`。源码里没有写，打印 IR 时会自动补出 `T.reads(...)` 和 `T.writes(...)`。
- **初值**（⑤）：`T.init` 说明第一次累加前要写 0。
- **正文**：一次乘加。

`T.axis.remap` 把循环变量绑到迭代变量上。隔着这一层，外面的循环可以随便切，block 里一个字都不用改。

①处的 `sblock_alloc_buffer` 声明了中间缓冲 `Y`，没有说它放在哪种内存里，后面由 `cache_read`、`set_scope` 这类原语来定。

### 3. S 和 R：哪些轴互相独立

`T.axis.remap("SSR", ...)` 里的字母给每个迭代变量标了类型。取一个 4 × 4 的小例子，只看 `Y[1, 2]`：

```text title="Y[1, 2] 的累加过程"
A[1, :] = (0, 1, 1, 0)      B[:, 2] = (0, 3, 1, 0)
k = 0: 0 + 0·0 = 0
k = 1: 0 + 1·3 = 3
k = 2: 3 + 1·1 = 4
k = 3: 4 + 0·0 = 4
```

- `k` 是 **R**（reduce，规约）：四次都往同一格里加，后一次要用前一次的结果。直接让四个线程同时做，会互相覆盖。
- `i`、`j` 是 **S**（spatial，空间）：`Y[1, 2]` 和 `Y[1, 3]` 是两格，互不相干，先算哪个、同时算，都一样。

这就是 TensorIR 能检查调度的原因。知道 `j` 是 S，才能放心把它向量化；知道 `k` 是 R，就能拒绝把它并行。要并行 `k`，得先用 `rfactor` 拆成「各算一部分再合起来」，或使用 GPU 的跨线程规约。

Triton 的 TTIR 走了另一条路：`tt.dot` 是一个 op，结果是整块 `[128, 128]` 的值，「各元素独立」已经含在张量的语义里，不需要标注。它更抽象，但看不到循环，也就没有循环可以调度。

### 4. `tirx` 的其余部分

| 名字 | 是什么 | 本文哪里用到 |
|---|---|---|
| `PrimFunc` | 一个函数：参数、正文、属性 | 全文 |
| `BufferVar` | 带形状、dtype、strides 和存储位置的缓冲 | 存储位置在第五、六章：`shared`、`local`、`wmma.matrix_a` |
| `For` | 一层循环，用 `kind` 说明怎样执行：串行、并行、向量化、展开、绑定线程 | 第四、五章 |
| `BufferLoad` / `BufferStore` | 按下标读写缓冲 | 全文 |
| `Call` | 调用 intrinsic，例如 `T.tvm_mma_sync`、`T.ptx.mma.legacy` | 第六、七章 |

Table: TensorIR 的主要构件

GPU 的线程没有专门的结构，它就是 `For` 的一种 kind：`for i_0 in T.thread_binding(16, thread="blockIdx.y")`。第五章把循环绑到线程，改的只是这个字段。

### 5. 编出来的函数怎样被调用

第 1 节里 `lib(a, b, out)` 这一行从 Python 跨进了机器码。中间要解决一个问题：编译好的函数只认识指针，Python 给的是张量对象，形状和 dtype 还可能不对。谁来检查，谁来拆？

![从 Python 调用到开始计算：TVM 的 CPU 函数与 Triton 的 kernel](/img/in-post/tvm-schedule-language-and-auto-tuning-call-path.svg)

TVM 这边分四步：

1. **打包**。每个参数变成 16 字节的一格，叫 `TVMFFIAny`：前面是类型标签，偏移 8 处是值。张量的标签是 70，值是对象的指针。三个参数就是连续三格。
2. **进入统一的入口**。所有编出来的函数入口都是同一种签名，参数是「一格一格的数组」加个数：

   ```llvm title="入口函数的签名（LLVM IR）"
   i32 @__tvm_ffi_main(ptr %self_handle, ptr %args, i32 %num_args, ptr %result)
   ```

3. **检查并解包**。入口先比较 `num_args` 是不是 3，再逐个看类型标签，取出 DLTensor，核对维数、dtype、每一维的大小和 strides，最后拿到数据指针。
4. **计算**。用拿到的指针跑循环。函数返回时，结果已经写进 `out`。

第 3 步的代码由 lowering 的 `MakePackedAPI` 这个 pass 为**每个函数单独生成**，因为只有编译器知道 `A` 应当是 128 × 128 的 f32。未经调度的这个例子，入口函数的 LLVM IR 有 511 行。传错时，报错能直接说出是哪个参数：

```text title="三种传错的参数"
形状不对：ValueError: Invalid A.shape[0] on argument #0 when calling: main(A: Tensor([128, 128], float32), …), expected 128
dtype 不对：TypeError: Mismatched A.dtype on argument #0 … expected float32
少传一个：TypeError: Expected 3 arguments when calling: …
```

Triton 的 launcher 做的是同一类事，分工却不同：

| 比什么 | TVM 的 packed function | Triton 的 launcher（CUDA） |
|---|---|---|
| 检查代码在哪 | 编译器为每个函数生成，和计算编在一起 | 所有 kernel 共用一段 C 代码，在 `driver.c` |
| 怎样知道参数类型 | 编译时写死在生成的代码里 | 由 kernel 签名换成一串编号，每个编号对应一个取值函数 |
| 检查什么 | 个数、类型、维数、形状、strides | 能不能取出值，指针是不是 GPU 能访问的 |
| 形状不对时 | 报错 | 不管。kernel 收到的只有指针，形状靠用户另传 `M`、`N`、`K` |
| dtype 换了时 | 报错 | 指针的 dtype 是特化签名的一部分，会另编一份 kernel |
| 最后一步 | 直接跑循环，算完才返回 | 填好 `params[]`，调 `cuLaunchKernelEx`，发出去就返回 |

Table: 两边怎样从 Python 进入编译好的代码

把 CPU 上的张量传给 Triton kernel，会看到 `Pointer argument cannot be accessed from Triton (cpu tensor?)`，就是表里第三行的检查。launcher 的其余细节在[《编译流程、缓存与运行时》](/triton-compiler-compile-pipeline-cache-and-runtime.html)。

TVM 编 GPU 目标时，`SplitHostDevice` 会先把函数拆成两半：host 那一半仍是上面的入口，检查完参数再启动 GPU 上的那一半。

## 四、调度原语：一个 CPU matmul 的五步

### 1. 五步

`tvm.s_tir.Schedule(mod)` 拿着一份 IR。每调用一个原语，它就改写这份 IR，并把这次调用记进 **trace**。下面从朴素的三层循环开始，一共调用五组原语：

| 步 | 原语 | 耗时 | GFLOP/s | 改了什么 |
|---|---|---:|---:|---|
| 0 | 无 | 1089 μs | 3.9 | `k` 在最内层，`B` 按列跳着读 |
| 1 | `split`、`reorder` | 161 μs | 26.1 | 最内层改成连续的 8 列 |
| 2 | `reverse_compute_at` | 156 μs | 26.9 | ReLU 挪进矩阵乘的循环 |
| 3 | `vectorize`、`split`、`parallel` | 58 μs | 72.3 | 最内 8 个用 SIMD，外层多线程 |
| 4 | `decompose_reduction` | 52 μs | 80.7 | 清零从累加循环里拆出来 |

Table: 五步调度与耗时（128³，f32，Apple M 系列 CPU，`target="llvm"`；GFLOP/s 按 2 × 128³ 次运算计，不含 ReLU）

**说明**：第 1、3 步各快了好几倍，原因很清楚。第 2、4 步只差 3% 和 10%，又都是单次数字，没有记录波动，不能据此说它们更快。这两步的作用要看结构怎样变，不看这点耗时差。

#### 1.1 split 与 reorder：把连续的一段放到最内层

`k` 在最内层时，算一格 `Y` 要沿着 `B` 的一列往下读。`B` 按行存放，每读一个数就要跳过 128 个数，也就是 512 字节，几乎每次都换一条 cache line。

```python title="第 1 步"
j0, j1 = sch.split(j, [None, 8])      # j 切成 16 段，每段 8 列
sch.reorder(j0, k, j1)                # k 提到 j1 外面
```

换了顺序，结果还对吗？用 4 × 4 的例子算一遍，每段取 2 列：

![4 × 4 的例子：k 在最内层与 k 提到外面，两格的结果相同](/img/in-post/tvm-schedule-language-and-auto-tuning-reorder-4x4.svg)

左边先算完 `Y[1, 2]` 再算 `Y[1, 3]`，右边每个 `k` 同时推进两格，最后都是 4 和 1。每一格收到的仍是那四个乘积，也仍按 `k = 0, 1, 2, 3` 的次序相加。

这个例子只能说明结果不变，不能说明快慢：4 × 4 个 f32 一共 64 字节，一条 cache line 就装下了。回到 128，最内层从「每次跳 512 字节」变成「连续读 32 字节」，耗时从 1089 μs 降到 161 μs。

第 1 步之后的 IR（`sch.mod.show()`）：

```python title="第 1 步 split + reorder 之后的 IR"
for i, j_0, k, j_1 in T.grid(128, 16, 128, 8):
    with T.sblock("Y"):
        vi = T.axis.spatial(128, i)
        vj = T.axis.spatial(128, j_0 * 8 + j_1)          # 绑定变成仿射表达式
        vk = T.axis.reduce(128, k)
        T.reads(A[vi, vk], B[vk, vj])
        T.writes(Y[vi, vj])
        with T.init():
            Y[vi, vj] = T.float32(0.0)
        Y[vi, vj] = Y[vi, vj] + A[vi, vk] * B[vk, vj]
```

第 37 行第 90 列现在是 `i = 37`、`j_0 = 11`、`j_1 = 2`，因为 `11 × 8 + 2 = 90`。

block 里的乘加和原来一样，变的只是外面的循环和 `vj` 的绑定表达式。**block 是算法，block 外的循环是调度**，两者的分界就在这里：

![split 与 reorder 前后的 PrimFunc 对象树](/img/in-post/tvm-schedule-primfunc-objects.svg)

**说明**：

- `SBlockRealize` 把循环变量绑到 block 变量：`iter_values` 的三项依次是 `iter_vars` 里 `vi`、`vj`、`vk` 的值。
- 橙色是变了的部分：`For j` 变成 `For j_0` 与 `For j_1`，`For k` 夹在两者之间，`iter_values[1]` 从 `j` 变成 `j_0 * 8 + j_1`。
- 底部的 `SBlock "Y"` 没有变：`iter_vars`、`reads`、`writes`、`init`、`body` 里只有 `vi`、`vj`、`vk`，不出现任何循环变量。
- 中间缓冲 `Y` 登记在根 block 的 `alloc_buffers` 里，`A`、`B`、`C` 是 `PrimFunc` 的 `params`。

#### 1.2 reverse_compute_at：算完一段，马上用

ReLU 原来是另一组循环，要等 128 × 128 个 `Y` 全部算完，再从头读一遍。

```python title="第 2 步"
sch.reverse_compute_at(C_block, j0)
```

这一步把 ReLU 的 block 挪到 `j0` 循环里：每算完 8 个 `Y`，立刻算对应的 8 个 `C`。`Y[37, 90]` 在 `j_0 = 11` 这一段里算完，`C[37, 90]` 紧接着就用它，这时它还在缓存里。

#### 1.3 vectorize 与 parallel：同时算

最内层的 8 列互不相干，外层的行也互不相干，可以同时算。

```python title="第 3 步"
sch.vectorize(j1)                     # 8 列用一条 SIMD 指令
i0, i1 = sch.split(i, [None, 4])      # 128 行切成 32 段，每段 4 行
sch.parallel(i0)                      # 32 段分给多个线程
```

两个原语改的都是 `For` 的 kind。第 37 行现在是 `i_0 = 9`、`i_1 = 1`，由负责第 9 段的线程算；第 90 列是向量里的第 2 个分量。耗时从 156 μs 降到 58 μs。

#### 1.4 decompose_reduction：把清零拆出来

`T.init` 的意思是「第一次累加之前写 0」。照直翻译，每次循环都要判断一下 `k` 是不是 0。

```python title="第 4 步"
sch.decompose_reduction(Y_block, k)
```

清零变成单独的 block `Y_init`，放在 `k` 循环之前；原来的 block 只剩累加，改名 `Y_update`：

```python title="第 4 步之后的 IR"
for i_0 in T.parallel(32):
    for i_1, j_0 in T.grid(4, 16):
        for j_1_init in T.vectorized(8):
            with T.sblock("Y_init"): ...  Y[vi, vj] = T.float32(0.0)
        for k in range(128):
            for j_1 in T.vectorized(8):
                with T.sblock("Y_update"): ... Y[vi, vj] = Y[vi, vj] + A[vi, vk] * B[vk, vj]
        for ax0 in range(8):
            with T.sblock("C"): ... C[vi, vj] = T.max(Y[vi, vj], T.float32(0.0))
```

`Y[37, 90]` 先在 `Y_init` 里得到 0，再经过 128 次 `Y_update`，最后被同一段里的 `C` 读走。

#### 1.5 trace：调度可以存下来重放

`sch.trace.show()` 打出刚才做过的每一步：

```python title="sch.trace：可重放的记录"
def apply_trace(sch: s_tir.Schedule) -> None:
  b0 = sch.get_sblock(name="Y", func_name="main")
  l1, l2, l3 = sch.get_loops(block=b0)
  l4, l5 = sch.split(loop=l2, factors=[None, 8], preserve_unit_iters=True, disable_predication=False)
  sch.reorder(l4, l3, l5)
  b6 = sch.get_sblock(name="C", func_name="main")
  sch.reverse_compute_at(block=b6, loop=l4, preserve_unit_loops=False, index=-1)
  sch.vectorize(loop=l5)
  l7, l8 = sch.split(loop=l1, factors=[None, 4], preserve_unit_iters=True, disable_predication=False)
  sch.parallel(loop=l7)
  b9 = sch.decompose_reduction(block=b0, loop=l3)
```

它本身就是一段 Python 程序，拿一份没调度过的 IR 重放，就得到同样的结果。第八章的搜索，搜的就是这种 trace。

> [!NOTE] 最后生成的 LLVM IR
> `lib.inspect_source("ll")` 能打出生成的 LLVM IR。这份调度的产物有 1168 行，里面有 `<4 x float>`、`<8 x float>` 两种向量，5 处 `llvm.fmuladd`，入口就是上一章的 `__tvm_ffi_main`。再往下的事见[《LLVM》](/llvm-the-shared-backend-and-nvptx.html)。

### 2. 一次被拒绝的变换

把顺序换一下：第 4 步做完之后，再对 `Y_update` 的最内层调 `vectorize`。

```text title="被拒绝的 vectorize：ScheduleError"
ScheduleError: An error occurred in the schedule primitive 'vectorize'.
Error message: The queried subtree root tirx.For#0 in SRef tree does not have compact dataflow,
because its child block tirx.SBlock#1 on SRef tree is neither a local complete block nor a local reduction block.
It violates condition #1 as a local complete block.
Definition of a local complete block:
1) All block vars are data parallel
2) Local Dominant: the block is the only writer of its output, dominating the reader of its output buffers under a given subtree
3) No overlap between the buffers the block reads and writes
It violates condition #1 as a local reduction block.
Definition of a reduction block:
1) The block has the `init` statement
...
```

要向量化一层循环，循环里的每个 block 都得是下面两种之一：

- **完整 block**：所有迭代变量都是 S，一格只写一次，不读自己写的缓冲。逐元素运算属于这一种。
- **规约 block**：可以有 R 变量，但必须带 `init`，编译器才能确定这是一次完整的累加。

| 条件 | `Y`（拆之前） | `Y_update`（拆之后） |
|---|---|---|
| 完整 block：所有变量都是 S | 否，`vk` 是 R | 否，`vk` 是 R |
| 完整 block：不读自己写的缓冲 | 否，累加要读 `Y` | 否 |
| 规约 block：带 `init` | **是** | **否**，已经拆给 `Y_init` |
| 能不能 `vectorize(j_1)` | 能，它是规约 block | 不能，两种都不是 |

Table: 同一个 block 拆之前能向量化，拆之后不能

所以第 3 步要排在第 4 步前面。拆的时候，`j_1` 已有的 `vectorized` 会留在两个新 block 上。**原语的顺序也是调度的一部分**：对同一个循环，先改 kind，再做会改变 block 性质的拆分。

被拒绝的 `Y_update` 其实可以安全地向量化，检查只是宁可多拒绝一些。它拒绝时给出的是定义和违反的条件，不会默默生成错误的代码。

> [!NOTE] 「不会写错」有前提
> 检查在 `src/s_tir/schedule/analysis/`，覆盖了两种 block、支配关系和仿射绑定等条件。它不是完整的证明：
> - 建 `Schedule` 时传 `enable_check=False`，会跳过一部分检查；`unsafe_` 开头的两个原语本来就不保证语义。
> - `vectorize`、`parallel`、`bind` 里「绑定必须是仿射的」这项检查，在 v0.26 的源码里被注释掉了，旁边写着 TODO。
> - 第六章的 `tensorize` 相信 intrinsic 的作者：描述和实现是否一致，它不验证。

五步和这次拒绝连起来看：

{% include anim.html name="tvm-schedule-language-and-auto-tuning-primitives-steps" title="CPU matmul 五步调度原语与一次被拒绝的 vectorize 的逐步演示（128³，真实规模）" %}

## 五、GPU 调度

### 1. 手写一份

换成 1024³ 的 f32 矩阵乘，目标是 GPU。这里只算矩阵乘，没有 ReLU。原语还是那些，多了两个问题：每层循环归哪些线程，数据放在哪种内存。

#### 1.1 为什么要搬进 shared memory

先不搬。一个 block 负责 `C` 里 64 × 64 个元素，要做 64 × 64 × 1024 次乘加，每次从全局内存读 `A`、`B` 各一个数：

```text title="一个 block 要从全局内存读多少个数"
直接读：        64 × 64 × 1024 × 2       = 8388608 个
先搬再算：      (64 × 16 + 16 × 64) × 64 = 131072 个      是前者的 1/64
每次搬 4 个：   131072 / 4               = 32768 次
```

第 37 行的 `A[37, k]`，这个 block 的 64 列都要用。直接读就要读 64 遍，搬进 shared memory 以后只读一遍，大家共用。shared memory 装不下 1024 列，所以沿 `K` 每 16 列搬一次，搬 64 次。

#### 1.2 循环绑到 block 和线程

`i` 和 `j` 都切成三段：1024 = 16 × 16 × 4。最外段绑 block，中间段绑线程，最内段是一个线程自己算的 4 行、4 列。

![C 的第 37 行第 90 列由哪个 block 的哪个线程算](/img/in-post/tvm-schedule-language-and-auto-tuning-block-to-thread.svg)

| 层 | 行 37 | 列 90 |
|---|---|---|
| 哪个 block | `i_0 = 37 // 64 = 0` → `blockIdx.y` | `j_0 = 90 // 64 = 1` → `blockIdx.x` |
| 哪个线程 | `i_1 = 37 // 4 = 9` → `threadIdx.y` | `j_1 = 26 // 4 = 6` → `threadIdx.x` |
| 线程内第几个 | `i_2 = 37 % 4 = 1` | `j_2 = 26 % 4 = 2` |

Table: 第 37 行第 90 列怎样分到线程（列在 block 内的位置是 90 − 64 = 26）

线程 (9, 6) 把这一格的累加值放在寄存器里，是 `C_local[1 × 4 + 2] = C_local[6]`，1024 个 `k` 都加完才写回一次 `C`。

#### 1.3 谁搬、谁用

`A` 的一块是 64 × 16 = 1024 个数，`B` 的一块也是。256 个线程平分，每个线程从 `A`、`B` 各搬 4 个。搬运按「第几个数」平分，计算按「第几行第几列」划分，两种分法对不上：

![线程 (9, 6) 用到的数大多由别的线程搬来](/img/in-post/tvm-schedule-language-and-auto-tuning-who-carries.svg)

线程 (9, 6) 每轮要用 128 个数，只有 8 个是自己搬的，其余来自线程 (9, 0) 到 (9, 15) 和线程 (0, 6) 到 (15, 6)。所以搬完之后，必须等所有线程都写好，才能开始算。

#### 1.4 十四行全文

```python title="十四行手写 GPU 调度"
sch = tvm.s_tir.Schedule(MM); blk = sch.get_sblock("C"); i, j, k = sch.get_loops(blk)
i0, i1, i2 = sch.split(i, factors=[None, 16, 4])          # block 64 行：16 个线程 × 每线程 4 行
j0, j1, j2 = sch.split(j, factors=[None, 16, 4])          # block 64 列
k0, k1 = sch.split(k, factors=[None, 16])                  # K 按 16 分块
sch.reorder(i0, j0, i1, j1, k0, k1, i2, j2)
sch.bind(i0, "blockIdx.y"); sch.bind(j0, "blockIdx.x")     # 网格
sch.bind(i1, "threadIdx.y"); sch.bind(j1, "threadIdx.x")   # 16 × 16 = 256 线程
A_sh = sch.cache_read(blk, 0, "shared"); sch.compute_at(A_sh, k0)     # A 的 [64, 16] 块进 shared memory，每个 k0 一次
B_sh = sch.cache_read(blk, 1, "shared"); sch.compute_at(B_sh, k0)
for rd in (A_sh, B_sh):                                    # 搬运循环：256 线程各搬 float4
    fused = sch.fuse(*sch.get_loops(rd)[-2:])
    _, ty, tx, vec = sch.split(fused, factors=[None, 16, 16, 4])
    sch.bind(ty, "threadIdx.y"); sch.bind(tx, "threadIdx.x"); sch.vectorize(vec)
C_loc = sch.cache_write(blk, 0, "local"); sch.reverse_compute_at(C_loc, j1)   # 累加器在寄存器，最后写回
sch.decompose_reduction(blk, k0)
```

- 第 1 行取出 block 和三层循环，其后十四行是调度。
- 第 2–4 行切循环，第 5 行排顺序，第 6–7 行绑 block 和线程，对应 1.2。
- 第 8–9 行建 `A_shared`、`B_shared`，并放到 `k0` 循环里，对应 1.1。
- 第 10–13 行安排搬运怎样分给线程，每次搬 4 个，对应 1.3。
- 第 14 行把累加器放进寄存器，最后一行把清零拆出来。

这份调度没有流水，也没有用 Tensor Core。前者可以加 `software_pipeline_stage` 注解，后者用下一章的 `tensorize`。

#### 1.5 调度之后的循环

```python title="调度后每层循环的 kind"
for i_0 in T.thread_binding(16, thread="blockIdx.y"):
    for j_0 in T.thread_binding(16, thread="blockIdx.x"):
        for i_1 in T.thread_binding(16, thread="threadIdx.y"):
            for j_1 in T.thread_binding(16, thread="threadIdx.x"):
                for i_2_init, j_2_init in T.grid(4, 4):
                    with T.sblock("C_init"): ... C_local[vi, vj] = T.float32(0.0)
                for k_0 in range(64):
                    for ax0_ax1_fused_0 in range(1):
                        for ax0_ax1_fused_1 in T.thread_binding(16, thread="threadIdx.y"):
                            for ax0_ax1_fused_2 in T.thread_binding(16, thread="threadIdx.x"):
                                for ax0_ax1_fused_3 in T.vectorized(4):
                                    with T.sblock("A_shared"): ... A_shared[v0, v1] = A[v0, v1]
                    ...
                    for k_1, i_2, j_2 in T.grid(16, 4, 4):
                        with T.sblock("C_update"): ... C_local[vi, vj] = C_local[vi, vj] + A_shared[vi, vk] * B_shared[vk, vj]
                for ax0, ax1 in T.grid(4, 4):
                    with T.sblock("C_local"): ... C[v0, v1] = C_local[v0, v1]
```

GPU 的两级线程在 IR 里就是四层带 `thread_binding` 的循环。`A_shared` 的搬运循环也绑到了同样的 `threadIdx`，意思是同一批线程先来搬、再来算。

### 2. 生成的源码与真跑

#### 2.1 Metal 源码与实测

`tvm.tirx.build(sch.mod, target="metal")` 生成 Metal Shading Language。绑定线程的循环不见了，变成了参数 `blockIdx` 和 `threadIdx`：

```c title="生成的 Metal Shading Language"
kernel void main_kernel(device float* A_ptr [[ buffer(0) ]], device float* B_ptr [[ buffer(1) ]], device float* C_ptr [[ buffer(2) ]],
  uint2 blockIdx [[threadgroup_position_in_grid]], uint2 threadIdx [[thread_position_in_threadgroup]]) {
  thread float C_local[16];
  threadgroup float A_shared[1024];
  threadgroup float B_shared[1024];
  for (int i_2_init = 0; i_2_init < 4; ++i_2_init) for (int j_2_init = 0; j_2_init < 4; ++j_2_init) C_local[((i_2_init * 4) + j_2_init)] = 0.000000e+00f;
  for (int k_0 = 0; k_0 < 64; ++k_0) {
    threadgroup_barrier(mem_flags::mem_threadgroup);                         // ① 编译器插的
    *(threadgroup float4*)(A_shared + ...) = *(device float4*)(A_ptr + ...);  // ② vectorize → float4
    *(threadgroup float4*)(B_shared + ...) = *(device float4*)(B_ptr + ...);
    threadgroup_barrier(mem_flags::mem_threadgroup);                         // ①
    for (int k_1 = 0; k_1 < 16; ++k_1) for (int i_2 = 0; i_2 < 4; ++i_2) for (int j_2 = 0; j_2 < 4; ++j_2)
      C_local[((i_2 * 4) + j_2)] = (C_local[((i_2 * 4) + j_2)] + (A_shared[...] * B_shared[...]));
  }
  for (int ax0 = 0; ax0 < 4; ++ax0) for (int ax1 = 0; ax1 < 4; ++ax1) C_ptr[...] = C_local[((ax0 * 4) + ax1)];
}
```

`C_local[1, 2]` 也变成了一维下标 `C_local[(1 * 4) + 2]`。在 Apple M 系列的 GPU 上：

```text title="Metal 上的实测"
metal: 3.067 ms, 700 GFLOP/s          （1024³，f32，Apple M 系列 GPU）
```

#### 2.2 barrier 是谁插的

调度里没有写 barrier，源码里却有两处 ①。它们由 lowering 的 `ThreadSync` 插入，依据是 shared memory 的读写关系：

- **第二处**：先写后读。1.3 里别的线程搬来的数，要写完才能读。
- **第一处**：先读后写。上一轮还有线程在用旧的 `A_shared`，要等它们用完才能覆盖。

Triton 的 `Membar` 做同一种分析，见[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)。

②处的 `float4` 来自调度里的 `factors=[…, 4]` 和 `vectorize`，宽度由作者写定。Triton 里这个宽度是 AxisInfo 分析后由 `getVectorSize` 算出来的。

#### 2.3 CUDA C

同一份调度，目标换成 `{"kind": "cuda", "arch": "sm_80"}`，得到 CUDA C：

```c title="生成的 CUDA C"
extern "C" __global__ void __launch_bounds__(256) main_kernel(float* __restrict__ A_ptr, float* __restrict__ B_ptr, float* __restrict__ C_ptr) {
  __shared__ alignas(64) float A_shared_ptr[1024];
  __shared__ alignas(64) float B_shared_ptr[1024];
  for (int k_0 = 0; k_0 < 64; ++k_0) {
    __syncthreads();
    *(float4*)(A_shared_ptr + ...) = *(float4*)(A_ptr + ...);
    ...
```

骨架和 Metal 版一样，`__syncthreads()` 对应 `threadgroup_barrier`，`__launch_bounds__(256)` 对应 Triton 在 LLVM IR 里写的 `nvvm.reqntid`。

它是源码，不是 PTX。接下来由 `nvcc`（或 NVRTC）编成 PTX，再由 `ptxas` 编成机器码，寄存器分配和指令调度都交给它们。

> [!NOTE] 没有 nvcc 也能看到 CUDA C
> 没有启用 CUDA 时，TVM 把源码存进 `CUDAFallbackModule`，留着以后编译。想在编译途中拿到它，可以注册 `tvm_callback_cuda_postproc` 这个回调。

## 六、tensorize 与下降

### 1. `tensorize`：换成专用指令

#### 1.1 为什么先切成 16 × 16 × 16

一次 WMMA 的 `mma_sync` 固定算一件事：16 × 16 的 `A` 乘 16 × 16 的 `B`，加到 16 × 16 的累加器上，由一个 warp 的 32 个线程一起完成。要用它，循环里就得先有一段恰好是这个形状的计算。

所以作者先用 `split` 和 `reorder` 把最内三层切成 16、16、16，再用 `blockize` 把这三层包成一个 block。`tensorize` 就作用在这个 block 上。

#### 1.2 描述与实现

每个 intrinsic 在 `python/tvm/s_tir/tensor_intrin/cuda.py` 里用 TVMScript 写两份：

- **描述**：普通的三层循环，说明它算的是什么。
- **实现**：同一件事用硬件指令怎样做，例如 `T.tvm_mma_sync`、`T.ptx.mma.legacy`、`T.ptx.ldmatrix_legacy`。

两份合起来注册成一个名字，例如 `mma_f16f16f32`、`mma_ldmatrix_f16_a`、`mma_fill_16x16_f32`。`sch.tensorize(loop, "mma_f16f16f32")` 拿循环下的 block 和**描述**比，迭代范围、读写、算式都对得上，就整段换成**实现**。

比的只是描述。实现写错了，`tensorize` 发现不了。

Triton 里这两步都是自动的：`AccelerateMatmul` 判断能不能用、选哪一代指令，`DotOpToLLVM` 生成 `mma.sync`。

#### 1.3 `wmma.matrix_a`：一种存储位置

Tensor Core 只从寄存器里按特定排列取数，这种寄存器块叫 fragment。TVM 把它当作一种**存储位置**，和 `shared`、`local` 并列：

```python title="给 A、B 和累加器建 fragment"
A_mat = sch.cache_read(block_outer, 0, "wmma.matrix_a")
B_mat = sch.cache_read(block_outer, 1, "wmma.matrix_b")
store = sch.cache_write(block_outer, 0, "wmma.accumulator")
```

Triton 用类型表达同一件事：操作数是 `#dot_op`，累加器是 `#mma`，每个元素在哪个线程的哪个寄存器里，都能从 layout 算出来。TVM 不回答这个问题，`wmma` 的 fragment 对它是不透明的，由 CUDA 的 `wmma` API 自己安排。[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)那套数学，在 TVM 里没有对应物。

### 2. `s_tir` pipeline：照调度生成代码

`tvm.tirx.build` 对调度好的 PrimFunc 跑 `python/tvm/s_tir/pipeline.py` 里的 `default_s_tir_pipeline`，共四十多个 pass。它的位置相当于 Triton 的 `make_llir`。下表按执行顺序挑出主要的：

| 做什么 | pass | 前后的变化 | Triton 的对应 |
|---|---|---|---|
| 规约落地 | `LowerCrossThreadReduction`、`LowerInitBlock` | 没拆出去的 `init` 变成 `if k == 0` | `ReduceOpToLLVM` |
| 去掉 block | `PlanAndUpdateBufferAllocationLocation`、`ConvertBlocksToOpaque` | 缓冲的分配挪到用它的地方；S / R 标注用完丢掉 | 无 |
| 收缩缓冲 | `CompactBufferAllocation` | `A_shared` 从 `[1024, 1024]` 变成 `[64, 16]` | 无：缓冲一开始就是 tile 大小 |
| 展开流水 | `InjectSoftwarePipeline` | 按 stage 注解拆出 prologue、body、epilogue | `PipelineExpander` |
| 变成一维 | `TransformMmaBufferLayout`、`FlattenBuffer` | `C_local[1, 2]` 变成 `C_local[6]` | 地址计算在下降到 LLVM 时做 |
| 向量化 | `VectorizeLoop` | `vectorized` 循环变成 `float4` 读写 | `LoadStoreOpToLLVM` |
| 复用普通存储 | `InjectDoubleBuffer`、`StorageRewrite` | 双缓冲；不同时使用的缓冲合用一块 | 无 |
| 展开循环 | `UnrollLoop` | 短循环写成重复的语句 | 无 |
| 插 barrier | `ThreadSync` | 出现 `__syncthreads()` | `Membar` |
| 合并 shared memory | `MergeSharedMemoryAllocations` | 多个动态 shared 缓冲合成一块，各占一段偏移 | `AllocateSharedMemory` |
| 拆 host 与 device | `SplitHostDevice` | 一个函数变成 host 和 kernel 两个 | 无：kernel 本来就是单独的 |
| 生成入口 | `MakePackedAPI` | 加上检查和解包参数的代码 | launcher |
| intrinsic 落地 | `LowerTVMBuiltin`、`LowerIntrin` | 变成目标平台的函数或指令 | `ConvertTritonGPUToLLVM` |

Table: s_tir pipeline 的主要 pass 与 Triton 的对应

很多 pass 在两边做的是同一件事，差别在**输入**。Triton 的 pass 拿到的是带 layout 的张量 op，还要决定怎样排布。TVM 的 pass 拿到的循环已经由调度定死，基本只剩照着转换。

它也不是完全没有自己的判断：普通循环是否自动展开要看几个阈值，流水、存储复用等也有 `PassContext` 开关。这些影响的是局部代码，不会改动切块、线程映射和存储位置。

### 3. 原语一览

`Schedule` 类有六十多个方法。把用过的归一归类，就能看到每一类在 Triton 里由谁决定：

| 类别 | 原语 | 本文用在哪里 | Triton 里对应的决定 |
|---|---|---|---|
| 循环 | `split / fuse / reorder / loop_partition / add_unit_loop` | 第四、五章 | tile 大小（`BLOCK_*`）、`sizePerThread` 的排布 |
| 绑定与 kind | `bind(loop, "blockIdx.x" / "threadIdx.y")`、`parallel / vectorize / unroll` | 第四、五章 | `num_warps`、layout 的 `threadsPerWarp / warpsPerCTA`、`getVectorSize` |
| 存储 | `cache_read / cache_write(block, idx, scope)`、`set_scope`、`storage_align`、`reindex`、`transform_layout` | 第五、七章 | shared memory 缓冲（`local_alloc`）、swizzle（`#swizzled_shared`）、`#dot_op` 寄存器 fragment |
| 计算位置 | `compute_at / reverse_compute_at / compute_inline / reverse_compute_inline` | 第四、五章 | 算子融合（Triton 里由用户在一个 kernel 里写完） |
| 规约 | `decompose_reduction / rfactor / fuse_reduction_epilogue` | 第四、五章 | `reduce` 的三级下降、`OptimizeThreadLocality` |
| 硬件指令 | `blockize / tensorize(loop, intrin)` | 第六、七章 | `AccelerateMatmul`（`#mma` 与 `mma.sync`） |
| 流水 | `annotate(loop, "software_pipeline_stage", [...])`、`"software_pipeline_order"`、`"double_buffer_scope"` | 第七章 | `num_stages`，再由 `AssignLatencies / ScheduleLoops / Pipeline` 实现 |
| 采样 | `sample_perfect_tile / sample_categorical / sample_compute_location` | 第八章 | autotune 的 config 空间 |

Table: Schedule 原语一览及 Triton 里的对应

除了 tile 大小、`num_warps`、`num_stages` 和融合由用户给出，右列其余各项都由 Triton 编译器**自己**决定；在 TVM 里，它们都由调度作者**写出来**。

## 七、DLight：用规则写调度

手写调度要懂硬件，还要对每个算子写一份。DLight 把专家写好的调度做成**规则**：一条规则就是一段 Python 代码，看到合适的算子就照着排，不搜索。它是 MLC-LLM 编译大模型的默认路径。

### 1. 规则怎样被选中

规则放在 `python/tvm/s_tir/dlight/gpu/`，主要有 `Matmul`、`GEMV`、`LowBatchGEMV`、`Reduction`、`GeneralReduction`、`Transpose`、`RMSNorm`、`Fallback`。

`dl.ApplyDefaultSchedule(rules...)(mod)` 对模块里的每个 PrimFunc 依次试这些规则，第一个匹配的给出调度。`Fallback` 一般放在最后，什么都接，但只做最普通的切块。

`Matmul` 这条规则里面还要再分一次：

| 目标 | 条件 | 用哪份调度 |
|---|---|---|
| CUDA，sm_70 及以上 | 静态的 M、N、K 都大于 64；f16 输入，f16 或 f32 输出 | `MatmulTensorization`：Tensor Core |
| CUDA，sm_70 及以上 | 尺寸条件同上；int8 输入，int32 输出 | `MatmulInt8Tensorization`：Tensor Core |
| CUDA、ROCm 等 | 其余情况，例如 f32，或某一维只有 64 | 普通矩阵乘：shared memory 加寄存器累加 |
| Metal | 先试 | `MetalMatmul`：simdgroup 矩阵指令，不行再用普通矩阵乘 |

Table: Matmul 规则怎样选调度（动态的维度不参与「大于 64」的判断）

本章的例子是 `[128, 1024] × [1024, 1024]` 的 f16 矩阵乘，目标 `sm_80`。三个轴是 128、1024、1024，都大于 64，走第一行。

### 2. Tensor Core 规则的骨架

```python title="MatmulTensorization().apply 的骨架（有删节）"
micro_size_x = micro_size_y = micro_size_k = 16; warp_size = 32
i_factors, j_factors, k_factors = [None, 1, 4, 2], [1, None, 4, 2], [None, 4]
# ① 规整
reindex_a = sch.reindex(main_block, ("read", 0)); ...                         # 规范化访问下标
sch.transform_layout(reindex_a, ("write", 0), a_index_map); ...              # 布局变换
sch.pad_einsum(main_block, [1, 16 * x_pad_factor, 16 * y_pad_factor, 16 * k_pad_factor])   # 补齐到 128、128、64 的倍数
# ② 切块
i, i_inner = sch.split(i, factors=[None, 16]); j, j_inner = ...; k, k_inner = ...
sch.reorder(i, j, k, i_inner, j_inner, k_inner)
block_outer = sch.blockize(i_inner)                                          # 16×16×16 的内层变成一个 block（tensorize 的单位）
i0, i1, i2, i3 = sch.split(i, factors=i_factors); j0, j1, j2, j3 = ...; k0, k1 = sch.split(k, k_factors)
# ③ 流水与绑定
sch.annotate(k0, "software_pipeline_order", [0, 3, 1, 4, 5, 2, 6]); sch.annotate(k0, "software_pipeline_stage", [0, 0, 0, 0, 0, 1, 1])   # 流水：哪些 stage、什么顺序
sch.annotate(k1, "software_pipeline_order", [0, 1, 2]); sch.annotate(k1, "software_pipeline_stage", [0, 0, 1])
sch.reorder(i0, j0, i1, j1, j2, i2, k0, k1, i3, j3)
sch.bind(sch.fuse(i0, j0), "blockIdx.x"); sch.bind(sch.fuse(i1, j1), "blockIdx.y"); sch.bind(sch.fuse(j2, i2), "threadIdx.y")   # warp 怎样排布
# ④ 建缓冲
for idx in (0, 1):                                                           # A、B 进 shared memory
    block_read = sch.cache_read(block, idx, "shared.dyn"); sch.compute_at(block_read, k0)
    _, f_1, f_2, f_3 = sch.split(fused, factors=[None, num_ty, warp_size, vector_size])
    sch.bind(f_2, "threadIdx.x"); sch.bind(f_1, "threadIdx.y"); sch.vectorize(f_3)                          # 每次搬 4 个数
    sch.storage_align(block_read, 0, axis=-2, factor=16, offset=8)                                          # 每行多垫 8 个数，避开 bank conflict
    sch.annotate(block_read, "tirx.manifest_shared_memory_local_stage", 1); sch.annotate(block_read, "double_buffer_scope", 0)   # 双缓冲
A_mat = sch.cache_read(block_outer, 0, "wmma.matrix_a"); B_mat = sch.cache_read(block_outer, 1, "wmma.matrix_b")   # 操作数的 fragment
sch.compute_at(A_mat, k1); sch.compute_at(B_mat, k1)
store = sch.cache_write(block_outer, 0, "wmma.accumulator"); ...            # 累加器的 fragment
sch.decompose_reduction(block_outer, k0)
# ⑤ 换指令
sch.tensorize(..., intrin_group["load_a"])
sch.tensorize(..., intrin_group["load_b"])
sch.tensorize(..., intrin_group["compute"])
sch.tensorize(..., intrin_group["store"])
sch.tensorize(..., intrin_group["init"])
```

按注释里的编号分五段读：

1. **规整**：不同写法的矩阵乘（转置过的、带 batch 的）都变成同一种下标，再补齐到固定大小的倍数。
2. **切块**：先切出最内的 16 × 16 × 16，用 `blockize` 包起来；外面再切成 block 和 warp。
3. **流水与绑定**：给 `k` 的两层循环标上 stage，再把循环绑到 block 和 warp。
4. **建缓冲**：`A`、`B` 先进 shared memory，再进 fragment；累加器也是 fragment。
5. **换指令**：把五种 block 分别换成 `wmma` 的读取、计算、写回和清零。

产出的 TensorIR（节选）：

```python title="DLight 产出的 TensorIR（节选）"
relu_reindex_shared_dyn = T.sblock_alloc_buffer((1, 128, 1024), "float16", scope="shared.dyn")
relu_reindex_shared_dyn_wmma_matrix_a = T.sblock_alloc_buffer((1, 128, 1024), "float16", scope="wmma.matrix_a")
matmul_intermediate_reindex_shared_dyn_wmma_accumulator = T.sblock_alloc_buffer((1, 128, 1024), "float16", scope="wmma.accumulator")
for ax1_0_1_ax2_0_1_fused in T.thread_binding(8, thread="blockIdx.y"):
    for ax2_0_2_ax1_0_2_fused in T.thread_binding(16, thread="threadIdx.y"):          # 16 个 warp
        ... T.tvm_fill_fragment(C.data, 16, 16, 16, ...)                                # init → wmma::fill_fragment
        for ax3_0_0 in T.serial(16, annotations={"software_pipeline_order": [0, 3, 1, 4, 5, 2, 6], "software_pipeline_stage": [0, 0, 0, 0, 0, 1, 1]}):
            for ax0_ax1_fused_2 in T.thread_binding(32, thread="threadIdx.x"):
                for ax0_ax1_fused_3 in T.vectorized(4):
                    with T.sblock("relu_reindex_shared.dyn"):
                        T.sblock_attr({"buffer_dim_align": [[0, 1, 16, 8]], "double_buffer_scope": 0, "tirx.manifest_shared_memory_local_stage": 1})
                        relu_reindex_shared_dyn[v0, v1, v2] = relu[v1, v2]
            for ax3_0_1 in T.serial(4, annotations={"software_pipeline_order": [0, 1, 2], "software_pipeline_stage": [0, 0, 1]}):
                ... T.tvm_load_matrix_sync(C.data, 16, 16, 16, ..., "row_major")     # cache_read → wmma::load_matrix_sync
                ... T.tvm_mma_sync(C.data, ..., A.data, ..., B.data, ..., C.data, ...)   # tensorize → wmma::mma_sync
```

`threadIdx.y` 是 16，`threadIdx.x` 是 32，一个 block 用 16 个 warp、512 个线程。

### 3. warp 怎样分工

一个 block 负责 128 × 128 个输出。`i2`、`j2` 各切 4 段，合起来绑到 `threadIdx.y`，每个 warp 拿到连续的一片 32 × 32：

![DLight 把 128 × 128 分给 16 个 warp，并与 Triton 的 4 个 warp 对照](/img/in-post/tvm-schedule-language-and-auto-tuning-dlight-warps.svg)

第 37 行第 90 列：`i2 = 1`、`j2 = 2`，所以 warp 号是 `2 × 4 + 1 = 9`。在 warp 9 的 32 × 32 里，它落在第 (0, 1) 个 16 × 16 小块，小块内的位置是 (5, 10)。

再往下，(5, 10) 归 warp 里的哪个线程，TVM 不知道，那是 `wmma` 的事。Triton 能一直算到寄存器。

两边的分法也不同。Triton 图中的 4 个 warp 按 2 × 2 轮流铺满，每个 warp 拿到的是许多分散的小块；DLight 让每个 warp 拿整片。

### 4. 对照 Triton 的自动决定

| 决定 | DLight 规则里的写法 | Triton 里由谁决定 |
|---|---|---|
| warp 怎样排布 | `bind(fuse(j2, i2), "threadIdx.y")` | layout 的 `warpsPerCTA` |
| 每次搬多宽 | `split(..., 4)` 加 `vectorize` | Coalesce 与 `getVectorSize` |
| 避开 bank conflict | `storage_align(…, factor=16, offset=8)`，每行多垫 8 个数 | `#swizzled_shared` 的 XOR |
| 流水 | `software_pipeline_stage`、`software_pipeline_order` | 用户给 `num_stages`，`ScheduleLoops` 排 |
| 操作数的寄存器 | `cache_read(…, "wmma.matrix_a")` | `#dot_op` |
| 累加器的寄存器 | `cache_write(…, "wmma.accumulator")` | `#mma` |
| 用哪条指令 | `tensorize` | `AccelerateMatmul` 与 `DotOpToLLVM` |

Table: DLight 规则与 Triton 自动决定的对照

右列各项分别在[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)、[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)和[《软件流水》](/triton-compiler-software-pipelining.html)里讲过。DLight 把它们写成规则里的一行行代码，用户可以复制一条规则，只改其中一行。TVM 的文档里有一节专门讲怎样写自定义规则。

## 八、MetaSchedule：用搜索写调度

规则给出的是一份「通常不错」的调度。形状特殊，或者想再快一点，就要试很多份，在真机上比快慢。MetaSchedule 做的就是这件事。

### 1. 为什么搜的是 trace

TVM 的自动调优换过三代，每一代改的都是「候选从哪里来」：

| 系统 | 候选从哪里来 | 要人写什么 | 不足 |
|---|---|---|---|
| AutoTVM（2018） | 手写的模板，留出几个旋钮，例如 tile 大小 | 每种算子、每种硬件一份模板 | 模板没想到的结构，永远搜不到 |
| Ansor（2020） | 自动推出循环结构的草图，再随机填上切块大小 | 不用写模板 | 变换步骤是搜索器自带的一套，`tensorize` 这类硬件专用的变换不容易加进来 |
| MetaSchedule（2022） | schedule rule 直接调用调度原语，把采样也记进 trace | 需要时加一条规则 | 每试一份都要编译加实测，仍然慢 |

Table: 从 AutoTVM 到 MetaSchedule

到了 MetaSchedule，手写、规则、搜索用的是同一组原语，留下的也是同一种 trace。手写时能做的变换，搜索时也能用。

### 2. 决策点：trace 里可以改的地方

对 256³ 的矩阵乘，空间生成器用内置的 schedule rule 得到三个设计空间。CPU 上的规则主要是 `MultiLevelTiling`、`AutoInline`、`ParallelizeVectorizeUnroll`、`RandomComputeLocation`；GPU 上还有 `MultiLevelTilingTensorCore`、`CrossThreadReduction`。下面是其中一个空间里的一条 trace：

```python title="MetaSchedule 的带采样点 trace"
def apply_trace(sch):
  b0 = sch.get_sblock(name="C", func_name="main")
  sch.annotate(block_or_loop=b0, ann_key="meta_schedule.tiling_structure", ann_val="SSRSRS")      # ① 分块结构：S 空间层 / R 规约层的嵌套模式
  l2, l3, l4 = sch.get_loops(block=b0)
  v5, v6, v7, v8 = sch.sample_perfect_tile(loop=l2, n=4, max_innermost_factor=32, decision=[4, 8, 2, 4])   # ② 采样：i 切成四层，乘积 256
  l9, l10, l11, l12 = sch.split(loop=l2, factors=[v5, v6, v7, v8], ...)
  v13, v14, v15, v16 = sch.sample_perfect_tile(loop=l3, n=4, max_innermost_factor=32, decision=[2, 16, 2, 4])
  ...
  v21, v22 = sch.sample_perfect_tile(loop=l4, n=2, max_innermost_factor=32, decision=[32, 8])
  sch.reorder(l9, l17, l10, l18, l23, l11, l19, l24, l12, l20)                                           # ③ 按 SSRSRS 排列
  b25 = sch.cache_write(block=b0, write_buffer_index=0, storage_scope="global")
  sch.reverse_compute_at(block=b25, loop=l18, ...)
  sch.annotate(block_or_loop=b1, ann_key="meta_schedule.parallel", ann_val=64)
  sch.annotate(block_or_loop=b1, ann_key="meta_schedule.vectorize", ann_val=32)
  v26 = sch.sample_categorical(candidates=[0, 8, 32, 256], probs=[0.25, 0.25, 0.25, 0.25], decision=0)   # ④ 采样：展开因子
  sch.annotate(block_or_loop=b1, ann_key="meta_schedule.unroll_explicit", ann_val=v26)
```

- **决策点**：名字以 `sample_` 开头的行。`decision=` 是这一次抽到的值，搜索只改这些值。
- **结构指令**：其余的行。同一个设计空间里它们不变，只是跟着决策点拿到不同的参数。
- `SSRSRS` 是分块的层次：S 层切空间轴，R 层切规约轴，从外到里排列。

把两条 trace 的决策并排放：

![两条 trace 的决策点取值不同，第 37 行落到的位置也不同](/img/in-post/tvm-schedule-language-and-auto-tuning-trace-decisions.svg)

同样是第 37 行，左边切成 `[4, 8, 2, 4]`，它在 (0, 4, 1, 1)；右边切成 `[128, 1, 2, 1]`，它在 (18, 0, 1, 0)。算的仍是同一个数，换的是它在第几轮、由谁算。

> [!NOTE] 换一台机器，trace 里的数字会不同
> 这里的 `max_innermost_factor=32`、`vectorize=32` 和展开候选 `[0, 8, 32, 256]` 来自 ARM 的默认规则，`parallel=64` 是 8 核乘以每核 8 份。x86 用另一组默认值：前两个是 64 和 64，展开候选是 `[0, 16, 64, 512]`，每核 16 份。

### 3. 空间有多大

先看小的：把 8 切成两层，乘积仍是 8，只有 1 × 8、2 × 4、4 × 2、8 × 1 这 4 种。8 是 2³，等于把 3 个 2 分给两个位置。

再看 `i`：256 = 2⁸，切成四层，最内层不超过 32。

1. 把 8 个 2 分给四个位置：C(11, 3) = 165 种。
2. 去掉最内层是 64、128、256 的：剩下的 2、1、0 个 2 分给外面三层，有 6 + 3 + 1 = 10 种。
3. 剩下 165 − 10 = **155** 种。

`j` 也是 155 种。`k` 只切两层，9 种里去掉 3 种，剩 6 种。上面这条 trace 还有一个 `sample_categorical`，4 种展开步数：

```text title="一个设计空间里有多少条 trace"
155 × 155 × 6     = 144150
144150 × 4        = 576600
```

再算上另外两个设计空间和 `compute_at` 位置的采样，总数是 **10⁵ 到 10⁶** 的量级。每条都编译、实测是不可能的，所以需要挑着试。

### 4. 一轮搜索怎样走

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：进化搜索的一轮：凑一批候选，改决策点，让代价模型挑，再到真机上测
flowchart TB
    P["<b>凑出一批候选</b><br/>• 数据库里已测过的好 trace，至多占 20%<br/>• 其余在设计空间里随机采样<br/>• 默认一共 512 条"]
    E["<b>进化 4 代</b><br/>• 变异：改切块大小、展开步数、并行份数等<br/>• 不合法的直接丢掉<br/>• 代价模型打分，分高的更容易留下"]
    K["<b>挑一小批去实测</b><br/>• 大多取预测最快的<br/>• 约 5% 留给随机的，防止模型看走眼"]
    M["<b>真机测量</b><br/>• 编译这一批<br/>• 每条跑出真实耗时"]
    D["<b>记下结果</b><br/>• trace 与耗时写进数据库<br/>• 用新数据重新训练代价模型"]
    P --> E --> K --> M --> D
    D -->|"试验次数没用完，再来一轮"| P
    classDef cheap fill:#e3f2fd,stroke:#1565c0,color:#222;
    classDef dear fill:#ffe0b2,stroke:#ef6c00,color:#222;
    class P,E,K,D cheap;
    class M dear;
```

**说明**：

- 贵的是橙色那一步：编译加实测，每条都要实打实地花时间。
- 代价模型默认用 XGBoost（`cost_model/xgb_model.py`）。它看循环结构的特征，预测哪条更快，这样一轮能筛几百条，只实测十几条。
- 第一轮还没有实测数据，模型给不出有用的分数，基本等于随机挑。

### 5. 32 次试验的结果

用 `ms.tune_tir` 在 Apple M 系列 CPU 上搜 256³ 的矩阵乘，每批 16 条，一共两批。编译用 `LocalBuilder` 开 10 个进程，测量用 `LocalRunner`：

```text title="ms.tune_tir 的 32 次试验"
 ID | Name |     FLOP | Weight | Speed (GFLOPS) | Latency (us) | Trials | Done
  0 | main | 33554432 |      1 |       225.6548 |     148.6981 |     16 |
  0 | main | 33554432 |      1 |       254.0569 |     132.0745 |     32 |    Y
XGB iter 0: tr-p-rmse 0.362819 → iter 21: 0.03891（代价模型在 16 个样本上拟合）
```

第一批里最好的是 148.7 μs；用这 16 条训练代价模型之后，第二批找到 132.1 μs，快了约 11%。

最快那条的决策是 `i` 切成 `[128, 1, 2, 1]`、`j` 切成 `[1, 8, 4, 8]`、`k` 切成 `[128, 2]`、展开 256。trace 末尾还有一段后处理，把前面的注解落成真正的原语：`parallel`、`vectorize`、`pragma_auto_unroll_max_step`，最后是 `decompose_reduction`。

和手写的放在一起看量级：

| 调度 | 尺寸 | 硬件 | GFLOP/s |
|---|---|---|---:|
| 不调度 | 128³ | CPU | 3.9 |
| 手写五步 | 128³ | CPU，多线程 | 80.7 |
| 搜索，16 次试验 | 256³ | CPU，多线程 | 225.7 |
| 搜索，32 次试验 | 256³ | CPU，多线程 | 254.1 |
| 手写十四行 | 1024³ | GPU（Metal） | 700 |

Table: 本文各份调度的 GFLOP/s（尺寸、硬件不同，只能看量级）

> [!NOTE] Java 经验参照：JMH 教过的那件事，自动调优全要再做一遍
> 搜索调优的底座是测量，而「测准」本身是门手艺——写过 JMH 的人都熟：不预热测的是解释执行、不 fork 测的是上一次编译留下的 profile 污染、没有黑洞的话整段计算会被 JIT 当死代码删掉，于是得到一个漂亮得不真实的数字。TVM 这边一样要处理 GPU 的预热、时钟频率没拉满、上一次测量留在 L2 里的数据。
> 差别在于**测量之后做什么**。JMH 只负责给你一个可信的数字，判断留给人；MetaSchedule 把数字喂回代价模型，用它决定下一批候选怎么采样。测量偏差不只会让你看错一个结论，还会把整个搜索引到错误的方向上。所以自动调优框架对「测得准」的要求比 benchmark 框架更高。

### 6. 数据库：搜一次，以后直接用

搜索的产物是 `work_dir` 下的 JSON 数据库，每条记录是一条 trace 和它测得的时间。编译模型时，`MetaScheduleApplyDatabase` 按 PrimFunc 的结构哈希查表，找到就重放那条 trace。

它像 Triton 的编译缓存（[《编译流程、缓存与运行时》](/triton-compiler-compile-pipeline-cache-and-runtime.html)），但存的是**调度**，不是二进制。重放之后仍要走一遍下降和代码生成。

## 九、Relax 与 MLC-LLM

### 1. 图层长什么样

前面调度的都是一个 PrimFunc。一个模型有许多算子，管它们的是图层 IR：Relax。下面用 `relax.frontend.nn` 写两层全连接，中间一个 ReLU，`export_tvm` 得到：

```python title="export_tvm 得到的 Relax 函数"
@R.function
def forward(x: R.Tensor((128, 1024), dtype="float16"), fc1_weight: R.Tensor((1024, 1024), dtype="float16"), fc1_bias: ..., fc2_weight: ..., fc2_bias: ...):
    R.func_attr({"num_input": 1})
    with R.dataflow():
        permute_dims: R.Tensor((1024, 1024), dtype="float16") = R.permute_dims(fc1_weight, axes=None)
        matmul: R.Tensor((128, 1024), dtype="float16") = R.matmul(x, permute_dims, out_dtype=None)
        add: R.Tensor((128, 1024), dtype="float16") = R.add(matmul, fc1_bias)
        relu: R.Tensor((128, 1024), dtype="float16") = R.nn.relu(add)
        ...
```

省掉的是第二层：`fc2_weight` 的 `permute_dims`，再一个 `matmul`、一个 `add`，最后返回。

- 每个值都带形状和 dtype。形状可以是符号，例如 `R.Tensor(("n", 1024))`，运行时才知道 `n`，大模型的变长序列就靠它。
- `R.dataflow()` 里的运算没有副作用，可以放心合并和重排。

### 2. 融合：7 个算子变成 3 种 PrimFunc

逐个算子执行，`matmul` 的结果要写回内存，`add` 再读出来，写回，`relu` 又读一遍。融合把它们并进一个 PrimFunc，一格乘完就接着加偏置、做 ReLU。

![Relax 图里的 7 个算子融合成 3 种 PrimFunc](/img/in-post/tvm-schedule-language-and-auto-tuning-fusion.svg)

`relax.get_pipeline("zero")` 依次做这几件事：

1. `LegalizeOps`：把每个 Relax 算子换成一个 TensorIR PrimFunc。
2. `AnnotateTIROpPattern`、`FoldConstant`：给每个 PrimFunc 标上类别，例如「逐元素」「带复杂输出的可融合」；常量先算好。
3. `FuseOps`、`FuseTIR`：按类别决定谁和谁合并，再把合并的几段合成一个 PrimFunc。
4. 如果当前有调度数据库，`MetaScheduleApplyDatabase` 查表套用。

`matmul` 后面的逐元素运算可以融进去，两次 `matmul` 之间不行。同一件事，Triton 里由用户写在一个 kernel 里，Inductor 里由它的 scheduler 自动做。

之后 DLight 或 MetaSchedule 给每个 PrimFunc 排调度，`relax.build` 生成各目标的 kernel，以及 Relax VM 用的可执行文件。运行时由 VM 按图依次调用它们。

### 3. MLC-LLM：同一份模型，多个后端

MLC-LLM 是这条路上的产品：大模型的每一层用 `relax.frontend.nn` 描述，编译时套 DLight 规则，同一份模型编到 CUDA、Metal、Vulkan、WebGPU 和 Android。

GPU 上它依次试 `Matmul`、`GEMV`、`Reduction`、`GeneralReduction`、`Fallback`，另外单独使用 `LowBatchGEMV`；CPU 上用 `dl.cpu.GEMV`。做 FP8 量化的矩阵乘时，它还能把这一个算子换成 Triton 写的 kernel（`DispatchTritonKernel`）。规则列表取自 MLC-LLM `main` 分支 2026-12-12 的代码，这份列表改动频繁，又没有随 TVM 版本打的标签，所以注明日期。

跨后端来自两点：输出的是各平台的源码，调度又写在与后端无关的原语上。Triton 只做 NVIDIA 和 AMD 两家，直接产生 PTX 和 AMDGCN，没有把这个当目标。

## 十、设计空间对照

### 1. 一条轴：决定权给谁

![从编译器全定到作者全定：各系统的位置与最容易出的问题](/img/in-post/tvm-schedule-language-and-auto-tuning-decision-axis.svg)

- **左端**：XLA、IREE、Inductor。用户只写图，切块、融合、指令都由编译器定。
- **中间**：Triton。用户定 tile、线程数和 stage 数，编译器定 layout 以下的事。
- **右端**：手写的 TVM 调度、Gluon、CUTLASS。每一步都由作者写明。

越靠左，启发式一旦选错就越难绕开；越靠右，快慢越依赖作者，换硬件时要改的也越多。没有哪个位置处处合适，所以很多系统都在**同一个系统里提供第二个位置**：Triton 加了 Gluon，IREE 加了 Transform dialect，TVM 加了 DLight 和 MetaSchedule。

### 2. 各系统对照

| 系统 | 用户决定 | 编译器 / 工具决定 | 搜索空间（矩阵乘） | 做错的风险在哪 |
|---|---|---|---|---|
| **Triton（`tl`）** | **tile 与线程数**<br/>`BLOCK_M/N/K`、`num_warps`、`num_stages`；融合写在 kernel 里 | **layout 以下的一切**<br/>向量宽度、`#mma` 形状与 `warpsPerCTA`、stage 分配、缓冲数、swizzle、barrier、指令选择 | **几十个 config**<br/>`autotune` 的列表，典型 10–50 个 | **编译器的启发式**<br/>选错时用户只能换 config 或改用 Gluon；正确性靠 verifier 和各 pass 自己保证 |
| **Gluon** | **上面全部，再加 layout 与同步**<br/>shared memory、barrier、TMA / wgmma / tcgen05 的显式调用、warp 划分 | **只剩 lowering**<br/>layout 展开、地址算术、PTX 拼装 | **没有自动搜索** | **用户**<br/>layout 写错多半报类型错误；忘了等待就是数据竞争；换硬件要重写 |
| **TVM 手写调度** | **完整的循环嵌套**<br/>存储位置、线程绑定、向量化、流水注解、`tensorize` 的 intrinsic | **照调度 lowering**<br/>缓冲收缩与复用、流水展开、barrier；再交给 `nvcc` 或 LLVM | **没有自动搜索** | **调度作者**<br/>多半是写得慢；原语会检查前置条件，但关掉检查、`tensorize` 写错实现时仍可能出错 |
| **TVM DLight** | **选哪些规则** | **规则代码**<br/>确定的原语序列，按目标、形状和 dtype 挑一份 | **不搜索** | **规则覆盖不到**<br/>落到 `Fallback` 会慢；表里的数对新硬件不一定最好 |
| **TVM MetaSchedule** | **搜索预算** | **schedule rule 加进化搜索**<br/>代价模型筛，真机测 | **10⁵–10⁶ 条 trace**<br/>256³ 的一个设计空间就有 576600 条；GPU 上还有 Tensor Core 的分块 | **搜索时间与代价模型**<br/>正确性同手写调度 |
| **Halide** | **算法与调度各写一份**<br/>也可以交给 autoscheduler | **照调度生成代码** | **手写时没有**<br/>autoscheduler 另有搜索 | **调度作者**<br/>主要面向图像处理的多级流水线 |
| **XLA / StableHLO** | **只写图** | **全部**<br/>融合、layout 赋值、切块，再由 autotuner 实测选后端 | **编译器内部的候选**<br/>在 cuDNN、cuBLASLt、Triton、自带 emitter 等后端之间选 | **编译器**<br/>用户只有 `XLA_FLAGS` 一类的开关 |
| **IREE** | **只写图**<br/>专家可以写 Transform dialect 脚本 | **全部**<br/>`linalg` 层的切块、分发、向量化 | **编译器内部的策略** | **编译器**，但留了专家通道 |
| **Inductor** | **只写 PyTorch** | **融合与模板**<br/>生成 Triton kernel，tile 由模板加 `max_autotune` 选 | **几十个候选**<br/>默认试 ATen、Triton、C++ 三类，CUTLASS 要自己打开 | **两层启发式叠加**<br/>Inductor 选错，或 Triton 选错 |
| **CUTLASS / CuTe** | **全部**<br/>tile、warp 排布、layout、流水、指令，写成 C++ 模板参数 | **展开模板**<br/>`nvcc` 与 `ptxas` | **人选**<br/>或用 profiler 枚举模板实例 | **用户**，另加模板的编译时间与阅读成本 |

Table: 各编译器的设计空间对照（XLA 的 autotuner 以 openxla `main` 分支 2026 年 12 月的代码为准，它在 2026-11-19 刚换过目录，没有对应的发布标签）

### 3. 同一个 matmul，谁做决定

把一个 GPU 矩阵乘拆成六个决定，逐个看落在谁手里：

| 决定 | CUDA C++ | Triton | TVM（MetaSchedule） |
|---|---|---|---|
| tile 大小 | 程序员 | 程序员，或 `autotune` 枚举 | 搜索 |
| 线程怎样对应到元素 | 程序员 | 编译器：Coalesce、AccelerateMatmul | 规则定绑到哪一层，搜索定每层多大 |
| shared memory 分块，避开 bank conflict | 程序员 | 编译器：缓冲布局与 XOR swizzle | 规则：`cache_read`，用 `storage_align` 补齐 |
| 流水的 stage | 程序员 | 程序员给 `num_stages`，编译器排 | 规则写死，搜索不改 |
| 用哪条矩阵指令 | 程序员：内联 PTX 或 CUTLASS | 编译器 | 规则里的 `tensorize` |
| 寄存器分配 | `nvcc` 与 `ptxas` | LLVM 与 `ptxas` | `nvcc` 与 `ptxas`；CPU 上是 LLVM |

Table: 同一个 matmul，谁做决定

三列最后都把寄存器交给了 `ptxas`，差别全在前五行。MetaSchedule 也不是什么都搜：结构由规则定，搜索主要在大小上做选择。

### 4. 空间大小与谁保证正确

回到核心问题。同一个矩阵乘，两边各要写什么：

| 比什么 | Triton | TVM |
|---|---|---|
| 写下来的 | 一份 kernel，加几十行 config | 一行乘加，加一份调度（手写、规则或搜索） |
| 改一次试一次的单位 | 换一组参数，编译器重新推一遍 | 换一条 trace，编译器照着生成 |
| 空间多大 | 10–50 个 config | 10⁵–10⁶ 条 trace，只实测其中一小部分 |
| 选得不好 | 换 config；编译器内部的决定改不了 | 改调度里的那一行，或加搜索预算 |
| 怎样防止算错 | verifier 与每个 pass 自己的保证 | 原语的前置检查，加上可信的 intrinsic |

Table: 核心问题的两种回答

**为什么 TVM 敢搜这么大的空间？** 候选由机器成批生成，没有人逐条看，必须有一道自动的检查。调度原语正好提供了它：不合法的变换当场被拒绝，丢掉就是，剩下的只需比快慢。检查有第四章说的那些前提，但足够让大规模搜索行得通。

**为什么 Triton 的空间小？** 一是它只开放了几个参数，其余由编译器推；二是每个 config 都要完整编译并在卡上实测。[《编译器开发者的工作台》](/ml-compiler-developer-workbench.html)里那个地址算错的 bug，要同一个值被两个 `convert_layout` 用到才会碰上：kernel 或参数换一种组合，就可能走到编译器里另一段很少走的路。

风险因此落在不同的地方。Triton 的风险在编译器的启发式里，用户省事，出了问题却难插手。TVM 的风险在写调度的一方：规则没覆盖到、搜索预算不够、作者不够熟，结果多半是慢，而慢在哪里是看得见、改得动的。

## 十一、本文小结

1. **算法与调度分离**：算什么写一份，怎么算另写一份。换一种快法只换调度，乘加那一行不动。TVM 自成一套 IR，和 MLIR 只在 LLVM 处相遇。
2. **TensorIR**：block 里是算法，block 外的循环是调度。迭代变量标明 S 或 R，编译器据此检查变换合不合法。
3. **调用**：入口的检查代码由 `MakePackedAPI` 为每个函数生成，形状不对会报错；Triton 的 launcher 是所有 kernel 共用的一段 C 代码，不看形状。
4. **CPU 五步**：128³ 从 1089 μs 到 52 μs，主要来自连续访问和 SIMD 加多线程。`decompose_reduction` 之后再 `vectorize` 会被拒绝，顺序也是调度的一部分。
5. **GPU 调度**：十四行。搬进 shared memory 后全局读取降到 1/64；线程用的数大多由别的线程搬来，barrier 由 `ThreadSync` 插入。同一份调度能出 Metal 和 CUDA C。
6. **`tensorize` 与下降**：按描述匹配，换成硬件指令的实现；四十多个 pass 照调度生成代码，很少自己做选择。
7. **DLight** 用规则写调度，不搜索；**MetaSchedule** 在带决策点的 trace 上搜索，代价模型负责筛，真机负责测。
8. **Relax** 把模型拆成融合后的 PrimFunc，每个再去找调度。MLC-LLM 靠这条路跨多个后端。
9. **设计空间**：编译器全定、用户定一部分、作者全定，是同一条轴上的不同位置，风险跟着决定权走。

到这里，两条路都走完了：Triton 从 Python 一路编到 PTX 和 AMDGCN，TVM 从调度编到各家的源码。[《ML 编译器内部总结》](/ml-compilers-series-recap-and-self-test.html)把全系列收成一张图，再用一组题检查哪些环节还不清楚。

## 十二、自测

1. 从第四章第 0 步的 IR 出发，下面三份调度，哪些会被拒绝？各违反了什么条件？

   ```python title="三份调度"
   # 甲
   sch.vectorize(k)
   # 乙
   j0, j1 = sch.split(j, [None, 8]); sch.reorder(j0, k, j1)
   sch.decompose_reduction(Y_block, k); sch.vectorize(j1)      # j1 在 Y_update 里
   # 丙
   j0, j1 = sch.split(j, [None, 8]); sch.reorder(j0, k, j1)
   sch.vectorize(j1); sch.decompose_reduction(Y_block, k)
   ```

   <details markdown="1"><summary>答案</summary>
   甲、乙被拒绝，丙可以。

   - **甲**：`k` 绑到 `vk`，`vk` 是 R。向量化要求循环对应的迭代变量是 S，多个 `k` 同时往同一格里加会互相覆盖。
   - **乙**：拆开以后，`Y_update` 没有 `init`，不是规约 block；它带 R 变量、又读自己写的缓冲，也不是完整 block。
   - **丙**：向量化时 `Y` 还是规约 block，`j1` 对应的是 S，合法。之后拆分，`vectorized` 会同时留在 `Y_init` 和 `Y_update` 上。

   对同一个循环，先改 kind，再做会改变 block 性质的拆分。
   </details>

2. 第五章的 GPU 调度里，`cache_read(blk, 0, "shared")` 之后 `A_shared` 声明为 `(1024, 1024)`，生成的 Metal 里却是 `A_shared[1024]`（64 × 16）。哪个 pass 做了这件事？Triton 里对应什么？

   <details markdown="1"><summary>答案</summary>
   是 `CompactBufferAllocation`。`compute_at(A_sh, k0)` 之后，每一轮 `k0` 只访问 `A` 的一个 64 × 16 窗口。以算 `C[37, 90]` 的 block (0, 1) 为例，`k0 = 3` 那一轮访问的是 `A` 的第 0–63 行、第 48–63 列。这个 pass 推出窗口的大小，把缓冲收缩成 `[64, 16]`，下标也改成窗口内的位置；`FlattenBuffer` 再把它压成一维的 1024 个数。

   Triton 里没有这一步：shared memory 缓冲的类型从一开始就是 tile 大小，例如 `memdesc<128x32>`。
   </details>

3. DLight 的 `Matmul` 规则用 `storage_align(block_read, 0, axis=-2, factor=16, offset=8)` 避开 bank conflict，Triton 用 `#swizzled_shared` 的 XOR。两种办法各有什么代价？

   <details markdown="1"><summary>答案</summary>
   **补齐**：这条规则的 `K` 方向一块是 64 个 f16，每行补到 72 个，shared memory 多用 12.5%。行越短越不划算，行长 16 时要多用 50%。好处是地址仍是普通的乘加，TVM 的下标分析能处理。

   **XOR swizzle**：不多占空间，但地址里有 XOR，不是仿射表达式，TensorIR 的仿射绑定和区域分析处理不了。Triton 的 Linear Layout 建立在按位的线性运算上，XOR 就是其中的加法，正好能表示。

   同一个问题，两边选了不同办法，根源是描述地址的数学不同。
   </details>

4. 把 128 切成三层，最内层不超过 16，有多少种切法？

   <details markdown="1"><summary>答案</summary>
   128 = 2⁷，把 7 个 2 分给三个位置：C(9, 2) = 36 种。去掉最内层是 32、64、128 的：剩下 2、1、0 个 2 分给外面两层，有 3 + 2 + 1 = 6 种。36 − 6 = **30** 种。
   </details>

5. Inductor 生成 Triton kernel，Triton 编译器再编它，两层自动决定叠在一起。一个 `torch.compile` 里的矩阵乘慢了，可以动哪些旋钮，各在哪一层？换成 TVM 呢？

   <details markdown="1"><summary>答案</summary>
   **Inductor 层**：
   - `torch._inductor.config.max_autotune`：打开后实测多种候选。
   - `max_autotune_gemm_backends`：默认是 `"ATEN,TRITON,CPP"`，想试 CUTLASS 要自己加上。
   - 模板的 config 表 `mm_configs` 可以打补丁；还有 `coordinate_descent_tuning`。
   - 融合策略能动的地方很少。

   **Triton 层**：
   - 用 `TORCH_LOGS=output_code` 拿到生成的 kernel，手改后作为自定义算子换进去。
   - `num_warps`、`num_stages` 这类参数可以改，编译器内部的启发式改不了；非改不可时用 Gluon 重写。

   **TVM**：
   - 图层：`FuseOps` 的融合。
   - 调度层：换 DLight 规则，或复制一条改掉其中一行；给 MetaSchedule 加预算，或加一条 schedule rule；直接手写调度，存进数据库套用。
   - lowering 层：只有少量开关，例如自动展开的阈值，一般不用动。

   TVM 的旋钮集中在调度这一层，而且都写在明处；另一条路的旋钮分散在两层，两层都有动不了的部分。
   </details>

[^q0]: **Triton** 用户侧的空间是 `autotune` 的 config 列表，是 `BLOCK_M × BLOCK_N × BLOCK_K × num_warps × num_stages` 里手选的一小部分，典型 10–50 个；每个 config 之下的 layout、流水、指令由编译器推出，没有第二层搜索。**TVM MetaSchedule** 的空间是带决策点的 trace：256 切四层、最内不超过 32，有 155 种；`i`、`j`、`k` 三个循环加上展开步数，一个设计空间就有 155 × 155 × 6 × 4 = 576600 条，总数是 10⁵ 到 10⁶ 的量级。手写调度、Gluon、CUTLASS 没有自动搜索，DLight 查规则也不搜。详见[第八章](#八metaschedule用搜索写调度)和[第十章](#十设计空间对照)。

[^q1]: **Triton** 把风险放在**编译器的启发式**里：layout、向量宽度、stage 分配、warp 排布都由它选，选错时用户只能换 config 或改用 Gluon；正确性靠 verifier 和各个 pass 自己保证。**TVM** 把风险放在**写调度的一方**，也就是人、DLight 规则或 MetaSchedule：编译器照调度生成代码，调度写得不好多半只是慢。原语带前置检查，不满足就拒绝，所以可以让机器成批生成候选；但检查可以关掉，`tensorize` 也相信 intrinsic 的作者，「不会错」是有前提的。详见[第四章](#四调度原语一个-cpu-matmul-的五步)和[第十章](#十设计空间对照)。
