---
layout: post
series: ml-compilers
title: "ML 编译器内部（05）：Triton 编译器（一）——从 Python AST 到 TTIR"
subtitle: "The Triton Compiler I: from Python AST to TTIR"
tags: [Compiler, MLIR, Triton, GPU, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-05-21
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 Triton v3.8.0（2026-08-28）发布于本文日期之后。

`@triton.jit` 下面的函数看起来是 Python，`kernel[grid](x, y, N, BLOCK=1024)` 看起来是调用它，但那个函数**从未被 Python 解释器执行过**。它被 `ast.parse` 成语法树，再由一个 `ast.NodeVisitor` 逐节点遍历，每个节点变成几次 MLIR builder 调用。`tl.load`、`tl.dot` 这些「函数」在编译期运行，返回值不是数据，是 IR 里的一个 `Value`。

Triton 语言的大部分限制都由此而来：循环里不能改张量的 shape，`if` 的条件不能是多元素张量，全局变量必须是 `constexpr`。做这件事的是 Triton 的**前端**，它也是整个编译器里唯一用 Python 写的一段；它的产物叫 **TTIR**（Triton IR）。

贯穿本文的核心问题是：

> **Triton 的前端在编译期就知道每个 `constexpr` 的值和每个整数参数是否是 16 的倍数，这些信息是怎么从「调用时的实参」传到「编译出的 IR」里的？[^q0] 为什么 `x_ptr + offsets` 在 TTIR 里是 `tt.addptr` 而不是 `arith.addi`？[^q1]**

## 一、总览

本文先看结果，再看过程：先把一个 kernel 编出来，看其中一行 Python 变成了哪几行 IR；然后沿一次 kernel 调用的时间线，从定义、调用、翻译到整理，看这几行是怎样得来的。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先看一行 Python 的终点，再沿一次 kernel 调用的时间线，看它怎样一步步走到那里
flowchart TB
    C2["<b>先看结果：一行 Python 变成九个 op（第二章）</b><br/>• 没有 GPU 也能编出 TTIR<br/>• a_ptrs 那一行：1 行变 9 个 op<br/>• 三个疑问：stride_ak、16、tt.addptr 怎么来的"]
    subgraph GR["运行时的 Python：把一次调用压成一份编译输入，实参的值大多被丢掉（第三、四章）"]
        direction TB
        C3["<b>定义时：@triton.jit 只存源码（第三章）</b><br/>• 函数不执行，也不能直接调用<br/>• constexpr 标注决定参数进不进函数签名<br/>• 子函数和全局常量变了，key 也变"]
        C4["<b>调用时：实参变成特化（第四章）</b><br/>• 等于 1 → constexpr，16 的倍数 → D<br/>• 一组不同的特化编译一次<br/>• ASTSource 里没有 M = 1024 这个值"]
        C3 -->|"kernel#91;grid#93;(...) 带来实参"| C4
    end
    subgraph GC["编译器：先逐节点直译，再把写法收拢成固定形状（第五到七章）"]
        direction TB
        C5["<b>翻译：每个 AST 节点生成几条 IR（第五章）</b><br/>• 求值得到的是 IR 值的句柄，不是数据<br/>• 左边是指针，+ 就生成 tt.addptr<br/>• constexpr 用 Python 算，赋给变量就进 IR<br/>• 循环体先空跑一遍，找出携带变量"]
        C6["<b>TTIR：读懂整个 kernel（第六章）</b><br/>• tt 只定义 MLIR 没有的 op<br/>• 按签名、地址、循环、写回四段读"]
        C7["<b>make_ttir：直译的 IR 怎样变规整（第七章）</b><br/>• source 与 ttir 并排：198 个 op 剩 60 个<br/>• 模式只认固定形状：两个 addptr 没有合并"]
        C5 -->|"直译的结果长什么样"| C6
        C6 -->|"整理之前是什么样"| C7
    end
    C2 -->|"从头走一遍，看它怎么来的"| C3
    C4 -->|"ASTSource 交给编译器"| C5
    classDef run fill:#f3e5f5,stroke:#7b1fa2,color:#222;
    classDef gr fill:#e3f2fd,stroke:#1565c0,color:#222;
    classDef gc fill:#e8f5e9,stroke:#2e7d32,color:#222;
    class C2 run;
    class C3,C4 gr;
    class C5,C6,C7 gc;
```

**说明**：

- **先看结果**：在没有 GPU 的机器上编一次，把一行 Python 和它的 9 个 op 对上，记下三个疑问（[第二章](#二先看结果一行-python-变成九个-op)）。
- **定义时**：`@triton.jit` 不执行函数，只保存源码文本、参数的 `constexpr` 标注和依赖哈希（[第三章](#三定义时tritonjit-做了什么)）。
- **调用时**：binder 给每个实参算出 `(type_str, spec_key)`，等于 1 的整数变成 `constexpr`，16 的倍数挂上 `tt.divisibility`。核心问题第一问的前半段在这里（[第四章](#四调用时特化缓存与-astsource)）。
- **翻译**：运算符按操作数的 Triton 类型在编译期分派，指针加整数得到 `tt.addptr`。核心问题第二问的答案在这里（[第五章](#五翻译codegenerator-怎样把-ast-变成-ir)）。
- **TTIR**：`tt` 方言只定义 MLIR 没有的 op，算术借 `arith` / `math`，控制流借 `scf`（[第六章](#六ttirtt-方言长什么样)）。
- **make_ttir**：内联、化简、合并，把各种用户写法收拢成后续 pass 认得的形状（[第七章](#七make_ttir直译的-ir-怎样变规整)）。

全文跟着 kernel 里的同一行走：

```python
a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
```

它算的是矩阵 A 当前 tile 里 `128 × 32` 个元素各自的地址。选它是因为两个核心问题都落在这一行上：

| 走到哪一步 | 这一行变成什么 | 在哪一章 |
|---|---|---|
| 终点 | 9 个 op，得到一个 `[128, 32]` 的指针张量 | 二 |
| 定义 kernel | 一段文本，存进 `_src` | 三 |
| 调用 kernel | `stride_ak = 1` 进 `constants`，`a_ptr`、`stride_am` 进 `attrs` | 四 |
| 翻译 | 逐个 AST 节点生成 op，直译成 33 个 | 五 |
| 进入循环 | 作为循环携带变量的初值，每轮加 32 | 五、六 |
| 整理 | 33 个 op 剩 9 个，其中两个 `addptr` 没有合并 | 七 |

Table: a_ptrs 这一行在各章里的样子

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 先看结果 | 装 Triton，配一个假 `ptxas`<br/>编译 matmul kernel<br/>`a_ptrs` 的 9 个 op<br/>三个疑问 |
| 三 | 定义时 | `JITFunction` 保存源码而不执行<br/>`constexpr` 标注<br/>源码哈希与依赖 |
| 四 | 调用时 | `run` 的流程<br/>从实参算特化<br/>`ASTSource` 的三个字典 |
| 五 | 翻译 | 一个节点求值得到什么，变量名怎样指向 SSA 值<br/>`+` 怎么变成 `tt.addptr`<br/>内建函数<br/>`constexpr`：折叠、进 IR、选分支<br/>`for` / `if` / `while` 到 `scf`<br/>函数调用与位置信息 |
| 六 | TTIR | 类型与 op 一览<br/>matmul 的 TTIR 分四段读 |
| 七 | `make_ttir` | 整理前后并排<br/>八个 pass<br/>两个 `addptr` 什么时候能合并<br/>`Combine` 的其他 pattern<br/>广播推迟到运算之后 |
| 八 | 本文小结 |  |
| 九 | 自测 | 6 道题 |

Table: 本文的章节安排

源码：`python/triton/runtime/jit.py`、`python/src/specialize.cc`、`python/triton/compiler/{compiler,code_generator}.py`、`python/triton/language/{core,semantic,standard}.py`、`include/triton/Dialect/Triton/IR/TritonOps.td`、`lib/Dialect/Triton/Transforms/`、`third_party/nvidia/backend/compiler.py`。文中的 IR 是在 Linux CPU 机器上用 Triton v3.8.0 编译得到的，目标 `cuda:80`，4 个 warp。

## 二、先看结果：一行 Python 变成九个 op

### 1. 准备：装 Triton，配一个假 `ptxas`

编译 kernel 不需要 GPU：Triton 的编译流程从头到尾都在 CPU 上跑。有两种装法，按平台和用途选：

| 装法 | 适合 | 得到什么 |
|---|---|---|
| `pip install triton==3.8.0` | Linux（x86-64 或 aarch64，含 Docker 和没有 GPU 的云主机），只想看 IR | Python 包 |
| 从源码构建 | macOS（官方 wheel 只有 Linux 的），或者要用 `triton-opt`、要改编译器 | Python 包，加上 `triton-opt`、`triton-tensor-layout` 等工具 |

Table: 两种装法

#### 1.1 从源码构建

编译器的 C++ 部分在任何有 C++ 编译器的机器上都能构建，包括 Apple 芯片的 Mac。它依赖的 LLVM 不用自己编：`cmake/llvm-info.json` 给 Linux、macOS、Windows 各固定了一个预编译包，构建时自动下载到 `~/.triton/llvm/`。

```bash title="构建 Triton v3.8.0"
git clone https://github.com/triton-lang/triton && cd triton && git checkout v3.8.0
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r python/requirements.txt          # cmake<4、ninja、pybind11、lit
TRITON_BUILD_PROTON=OFF pip install -e . -v     # 不构建性能分析工具 Proton
```

要等多久、占多少地方：

| 机器 | 动作 | 耗时 |
|---|---|---|
| M 系列 Mac | 首次全量构建，463 个编译单元 | 约 10–20 分钟 |
| Linux，8 核、31 GiB 内存 | 首次全量构建，构建目录 613 MiB | 约 5 分钟（294 秒） |
| 同一台 Linux | 改一个 `.cpp` 之后重建 `triton-opt` | 8.5 秒 |

Table: 构建耗时

构建的产物：

- `python/triton/_C/libtriton.so`：Python 绑定，加上全部 pass；
- `build/cmake.<platform>/bin/` 下的命令行工具：`triton-opt`（对一个 IR 文件跑任意几个 pass）、`triton-tensor-layout`（打印一个 layout）、`triton-llvm-opt`、`triton-lsp`（编辑器用的 MLIR 语言服务器）；
- `unittest/**` 下的 C++ 单元测试。

以后只改 C++，用 `make triton-opt` 重建这一个工具就行，它等于 `ninja -C <构建目录> triton-opt`。

> [!NOTE] 构建时卡在下载 ptxas
> 构建脚本会从 NVIDIA 下载四样东西：`cuda_nvcc`（含 `ptxas`）、`cuda_cuobjdump`、`cuda_nvdisasm`、`cuda_cudart`。网络不通时，把 `TRITON_PTXAS_PATH`、`TRITON_CUOBJDUMP_PATH`、`TRITON_NVDISASM_PATH`、`TRITON_CUDACRT_PATH`、`TRITON_CUDART_PATH` 指向任意已有的路径，对应的下载就会跳过（`build_helpers.py` 的 `download_and_copy`）。

#### 1.2 为什么要一个假 `ptxas`

NVIDIA 目标的编译分五级：`ttir → ttgir → llir → ptx → cubin`。前四级由 Triton 自己完成；最后一级把 PTX 汇编成机器码，调的是 NVIDIA 的外部程序 `ptxas`。

`triton.compile` 没有「停在 TTIR」的选项，它跑完五级才返回结果。`ptxas` 在 macOS 上没有，一旦最后一级失败，`compile` 抛异常，前面编好的 IR 也返回不了。所以写一个假的，骗过两处检查：

- 问版本（`--version`）时，回答一行带 `release 12.9` 的文字，Triton 用正则从里面取版本号；
- 其余情况，在 `-o` 指定的位置建一个空文件，因为 Triton 随后会去读它。

```bash title="假的 ptxas：存成 ./ptxas，再 chmod +x"
#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} == --version ]]; then
  printf '%s\n' 'Cuda compilation tools, release 12.9, V12.9.86'
  exit 0
fi
while (($#)); do
  if [[ $1 == -o && $# -ge 2 ]]; then : > "$2"; exit 0; fi
  shift
done
printf '%s\n' 'ptxas stub: missing -o OUTPUT' >&2
exit 2
```

这样前四级都是真实的产物，只有 `cubin` 是空的，不能拿去运行。编 AMD 目标不需要它：最后的 `hsaco` 由进程内的 LLVM 与 lld 产出。

### 2. 编译 matmul kernel

本文和后面几篇 Triton 编译器的文章都用同一个 kernel，两个 BF16 矩阵相乘：

```python title="matmul_kernel：贯穿全系列的例子"
import triton
import triton.language as tl

@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak   # ← 跟着这一行
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    c = acc.to(tl.bfloat16)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask=mask)
```

它把 C 切成 `128 × 128` 的 tile，每个 program 算一个；沿 K 方向每次取 32 列。它假设 `K` 是 `BLOCK_K` 的倍数（K 循环里没有 mask），只在写回时处理 M、N 的边界。有 GPU 时这样调用：

```python title="matmul_kernel 的调用方式"
a = torch.randn(1024, 512, device="cuda", dtype=torch.bfloat16)
b = torch.randn(512, 2048, device="cuda", dtype=torch.bfloat16)
c = torch.empty(1024, 2048, device="cuda", dtype=torch.bfloat16)
grid = (triton.cdiv(1024, 128), triton.cdiv(2048, 128))
matmul_kernel[grid](a, b, c, 1024, 2048, 512,
                    a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                    BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, num_warps=4, num_stages=3)
```

没有 GPU，就跳过调用，直接把编译器要的输入交给 `triton.compile`。这份输入叫 `ASTSource`，三个字典 `sig`、`consts`、`attrs` 平时由 Triton 从实参算出来（[第四章](#四调用时特化缓存与-astsource)），这里手写：

```python title="不用 GPU，编出 TTIR"
from triton.compiler import ASTSource, compile
from triton.backends.compiler import GPUTarget

sig = {"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*bf16", "M": "i32", "N": "i32", "K": "i32",
       "stride_am": "i32", "stride_ak": "constexpr", "stride_bk": "i32", "stride_bn": "constexpr",
       "stride_cm": "i32", "stride_cn": "constexpr",
       "BLOCK_M": "constexpr", "BLOCK_N": "constexpr", "BLOCK_K": "constexpr"}
consts = {"stride_ak": 1, "stride_bn": 1, "stride_cn": 1, "BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}
attrs = {(i,): [["tt.divisibility", 16]] for i in (0, 1, 2, 3, 4, 5, 6, 8, 10)}
src = ASTSource(matmul_kernel, sig, consts, attrs)
k = compile(src, target=GPUTarget("cuda", 80, 32), options={"num_warps": 4, "num_stages": 3})
print(k.asm["ttir"])
```

`GPUTarget("cuda", 80, 32)` 是目标架构：compute capability 8.0（A100），每 warp 32 个线程。把上面的 kernel 和这段脚本存进同一个文件 `compile_matmul.py`，运行：

```bash
TRITON_PTXAS_PATH=$PWD/ptxas TRITON_ALWAYS_COMPILE=1 python compile_matmul.py
```

`k.asm` 里每一级的产物都在，键是 `ttir`、`ttgir`、`llir`、`ptx`。

### 3. `a_ptrs` 那一行变成了什么

打印出来的 TTIR 里，属于这一行的是 9 个 op（省略了每行末尾的位置信息 `loc(…)`）：

```mlir title="a_ptrs = … 这一行的 TTIR"
%a_ptrs = tt.expand_dims %offs_m_2 {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
%a_ptrs_5 = tt.splat %stride_am : i32 -> tensor<128x1xi32>
%a_ptrs_6 = arith.muli %a_ptrs, %a_ptrs_5 : tensor<128x1xi32>
%a_ptrs_7 = tt.splat %a_ptr : !tt.ptr<bf16> -> tensor<128x1x!tt.ptr<bf16>>
%a_ptrs_8 = tt.addptr %a_ptrs_7, %a_ptrs_6 : tensor<128x1x!tt.ptr<bf16>>, tensor<128x1xi32>
%a_ptrs_9 = tt.expand_dims %offs_k {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
%a_ptrs_10 = tt.broadcast %a_ptrs_8 : tensor<128x1x!tt.ptr<bf16>> -> tensor<128x32x!tt.ptr<bf16>>
%a_ptrs_11 = tt.broadcast %a_ptrs_9 : tensor<1x32xi32> -> tensor<128x32xi32>
%a_ptrs_12 = tt.addptr %a_ptrs_10, %a_ptrs_11 : tensor<128x32x!tt.ptr<bf16>>, tensor<128x32xi32>
```

每行左边是结果的名字，冒号右边是输入和输出的类型。名字都以 `a_ptrs` 开头，因为它们来自给 `a_ptrs` 赋值的那一行；同名的值，打印器加 `_5`、`_6` 这样的后缀区分。

一共用到五种 op：

- **`tt.expand_dims`**：插入一个长度为 1 的维，就是 `offs_m[:, None]`，`[128]` 变 `[128, 1]`；
- **`tt.splat`**：把一个标量填满整个张量；
- **`arith.muli`**：逐元素的整数乘；
- **`tt.addptr`**：指针加偏移，偏移的单位是**元素**，不是字节；
- **`tt.broadcast`**：把长度为 1 的维复制到指定长度。

把真实的数代进去。A 是 `1024 × 512`、行优先，所以 `stride_am = 512`、`stride_ak = 1`；取第一个 program，`pid_m = 0`：

![a_ptrs 一行的九个 op 各算出什么](/img/in-post/triton-compiler-frontend-python-ast-to-ttir-a-ptrs-nine-ops.svg)

第 1 行第 3 列是 512 + 3 = 515，离 `a_ptr` 1030 字节。每一格都是「行号 × 512 + 列号」，正是 `a[i, j]` 的地址。

### 4. 三个疑问

拿 9 个 op 和 Python 源码对一遍，有三处对不上：

1. **`* stride_ak` 不见了。** 源码里有两个乘法，IR 里只有一个 `arith.muli`。因为调用时 `stride_ak` 等于 1，被当成了常量（[第四章第 2 节](#2-binder从实参算特化)），「乘 1」随后被化简掉（[第七章第 1 节](#1-前后差在哪)）。
2. **`tt.divisibility = 16` 没有人写过。** 打印出来的函数签名里，`a_ptr` 是 `%a_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}`。这个 16 是运行时看实参得到的（[第四章第 2 节](#2-binder从实参算特化)），翻译时挂到形参上（[第五章第 1 节](#1-入口ast_to_ttir)）。
3. **`+` 变成了 `tt.addptr`，不是整数加法 `arith.addi`。** 翻译 `+` 时看了左边的类型（[第五章第 3 节](#3-表达式一个--怎么变成-ttaddptr)）。

## 三、定义时：`@triton.jit` 做了什么

### 1. 保存源码，不执行

`triton.jit` 是一个装饰器，返回 `JITFunction` 对象（`runtime/jit.py`）。构造它时做四件事，前两件在基类 `JITCallable.__init__` 里，后两件在 `JITFunction.__init__` 里：

1. 用 `inspect.getsourcelines(fn)` 拿到函数的**源码文本**，去掉装饰器行和缩进，存在 `self._src`。`a_ptrs = …` 那一行此时就是这段文本里的一行字。源码是从文件里取的，所以 `@triton.jit` 函数必须定义在 `.py` 文件里；在普通的 `python` 交互式解释器里定义，会报 `@jit functions should be defined in a Python file`；
2. 记下文件名、`def` 所在的行号和列号，后面每条 IR 都会带上源码位置（[第五章第 8 节](#8-位置信息)）；
3. 为每个参数建一个 `KernelParam`：它的位置、名字、**是否标注了 `tl.constexpr`**、是否在 `do_not_specialize` / `do_not_specialize_on_alignment` 列表里；
4. 建一个按设备索引的缓存 `device_caches`，每个设备一份，因为编译产物与设备绑定。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：JITFunction 保存什么：源码文本、KernelParam、cache_key、按设备的缓存；kernel[grid] 走 __getitem__ 到 run，直接调用抛异常
flowchart LR
    src["<b>Python 源码文本</b><br/>（def 开始，无装饰器）"]
    params["<b>KernelParam × 15</b><br/>• 名字<br/>• 位置<br/>• is_constexpr<br/>• do_not_specialize"]
    hash["<b>cache_key</b><br/>源码 + 依赖的哈希"]
    caches["<b>device_caches#91;device#93;</b><br/>• kernel_cache<br/>• binder<br/>• backend"]
    jf["JITFunction"]
    jf --> src
    jf --> params
    jf --> hash
    jf --> caches
    call["matmul_kernel#91;grid#93;(…)"] -- "__getitem__ → run()" --> jf
    direct["matmul_kernel(…)"] -- "__call__ → RuntimeError" --> jf
```

原始的 Python 函数对象 `fn` 也保存着，但只用来取源码、全局变量和闭包变量。`JITFunction` **不能直接调用**：`__call__` 抛异常 `Cannot call @triton.jit'd outside of the scope of a kernel`。`matmul_kernel[grid]` 走的是 `__getitem__`，返回一个记住了 `grid` 的 lambda，lambda 再调 `self.run(...)`。

### 2. `constexpr`：类型标注决定参数的身份

`BLOCK_M: tl.constexpr` 这个标注在定义时就被读出来（`KernelParam.is_constexpr`）。它把参数分成两类：

| 参数类别 | 例子 | 在 IR 里是什么 | 改变它会怎样 |
|---|---|---|---|
| 运行时参数 | `a_ptr`、`M`、`stride_am` | `tt.func` 的一个形参，类型 `!tt.ptr<bf16>` / `i32` | 不重新编译，除非特化变了（[第四章第 2 节](#2-binder从实参算特化)） |
| `constexpr` 参数 | `BLOCK_M`、`BLOCK_K` | **不出现在函数签名里**，值直接写进 IR | 每个不同的值编译一个新 kernel |

Table: 运行时参数与 constexpr 参数

「直接写进 IR」是什么样：`tl.arange(0, BLOCK_M)` 生成 `tt.make_range {start = 0, end = 128}`，意思是生成 0 到 127 的一段整数。128 写在花括号里，是 op 的一个属性，不是运行时传进来的操作数。`constexpr` 相当于 C++ 的模板参数。

张量的 shape 必须是 `constexpr`，也是这个原因：MLIR 的 `tensor<128x32xbf16>` 类型要求维度是编译期常量。编译器决定「哪个线程拿哪些元素」（[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)）时，也要先知道 shape。

### 3. 源码哈希与依赖

编译产物要缓存，就得知道「kernel 变了没有」。`JITCallable.cache_key` 是一个哈希值，第一次用到时才算。它由 `DependenciesFinder`（一个 `ast.NodeVisitor`）遍历函数的 AST 收集：

- 函数自己的源码文本，以及它在文件里的**起始行号**。函数在文件里挪了位置也会重新编译，因为 IR 里带着行号；
- 引用到的其他 `@triton.jit` 函数：递归取它的 `cache_key`，再加上它的 `noinline` 标记；
- 引用到的 `constexpr` 全局变量：记下它的值。

所以**改了被调用的子函数、改了全局 `constexpr` 的值，主 kernel 的 key 都会变**，触发重新编译。

它还把用到的全局变量的值存在 `used_global_vals`，每次 `run` 时检查有没有被改过。改了就报 `Global variable X has changed since we compiled this kernel`，因为编译产物里写死的是旧值。

## 四、调用时：特化、缓存与 `ASTSource`

### 1. `run` 的流程

`JITFunction.run` 是每次 `kernel[grid](...)` 走的路：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：JITFunction.run 的流程：binder 算出每个参数的 (type_str, spec_key) → 缓存 key 命中则直接 launch，否则打包成 ASTSource 交给 triton.compile
flowchart TB
    args["实参：a, b, c, 1024, 2048, 512, strides…, BLOCK_M=128, …, num_warps=4, num_stages=3"]
    binder["<b>binder(*args, **kwargs)</b><br/>• 对每个参数：(type_str, spec_key)<br/>• constexpr 参数：(&quot;constexpr&quot;, 值)"]
    key["compute_cache_key(specialization, options)"]
    hit{"kernel_cache#91;key#93; 命中？"}
    pack["_pack_args → signature · constexprs · attrs"]
    src["ASTSource(fn, signature, constexprs, attrs)"]
    compile["<b>triton.compile(src, target, options)</b><br/>（磁盘缓存再查一次，见《编译流程、缓存与运行时》）"]
    launch["kernel.run(grid, stream, …实参)"]
    args --> binder --> key --> hit
    hit -- "否" --> pack --> src --> compile --> launch
    hit -- "是" --> launch

    classDef hot fill:#fdf1d6,stroke:#b9770e
    class binder,src hot
```

两个黄色节点是这一章的重点：binder 决定「这次调用属于哪个特化版本」，`ASTSource` 是交给编译器的全部输入。

### 2. binder：从实参算特化

**特化**（specialization）是说：同一个 kernel，按实参的某些特征编出不同的版本。binder 就是从实参里取出这些特征的函数。

#### 2.1 每个实参得到两个值

binder 对每个参数调用 `native_specialize_impl`（C++ 实现，`python/src/specialize.cc`），得到 `(type_str, spec_key)`：前一个是类型，后一个是除类型以外还要区分的特征。

| 实参 | `type_str` | `spec_key` | 规则来源 |
|---|---|---|---|
| `torch.Tensor`，dtype bf16 | `*bf16` | `"D"` 如果 `data_ptr() % 16 == 0`，否则 `""` | `handle_tensor`：`(data_ptr & 15) == 0` |
| Python `int`，值在 int32 范围 | `i32` | `"D"` 如果 `val % 16 == 0`，否则 `""` | `handle_long_type`：`(val & 15) == 0` |
| Python `int`，超出 int32 | `i64`（无符号超范围则 `u64`） | 同上 | 同上 |
| Python `int`，**值等于 1** | `constexpr` | `1`（作为常量代入） | `handle_long_type`：`specialize_value && val == 1` |
| Python `float` | `fp32` | 不特化（`None`） | 浮点不按值特化 |
| Python `bool` | `u1` | 不特化 | 同上 |
| `constexpr` 参数 | `constexpr` | 参数的值 | `KernelParam.is_constexpr` |
| `do_not_specialize` 列出的参数 | 按类型 | 不特化 | `KernelParam.do_not_specialize` |
| `do_not_specialize_on_alignment` 列出的 | 按类型 | 不看 16 的倍数，但仍看是否等于 1 | `align=False` |

Table: binder 从实参算特化的规则

#### 2.2 本例的 15 个实参

代入[第二章第 2 节](#2-编译-matmul-kernel)的那次调用：

| 参数 | 实参 | `(type_str, spec_key)` | 去向 |
|---|---|---|---|
| `a_ptr`、`b_ptr`、`c_ptr` | 地址是 16 的倍数的 bf16 张量 | `("*bf16", "D")` | 形参，挂 `tt.divisibility` |
| `M`、`N`、`K` | 1024、2048、512 | `("i32", "D")` | 形参，挂 `tt.divisibility` |
| `stride_am`、`stride_bk`、`stride_cm` | 512、2048、2048 | `("i32", "D")` | 形参，挂 `tt.divisibility` |
| `stride_ak`、`stride_bn`、`stride_cn` | **1** | `("constexpr", 1)` | 常量 |
| `BLOCK_M`、`BLOCK_N`、`BLOCK_K` | 128、128、32 | `("constexpr", 128)`、`("constexpr", 128)`、`("constexpr", 32)` | 常量 |

Table: 一次调用的 15 个实参各得到什么特化

#### 2.3 为什么「等于 1」要单独一档

看 A 的一行里前 4 个元素的偏移，也就是 `offs_k * stride_ak`：

| `stride_ak` | 偏移 | 在显存里 |
|---:|---|---|
| 1 | 0、1、2、3 | 连续，一条宽的 load 就能取完 |
| 2 | 0、2、4、6 | 隔一个取一个 |

Table: 步长为 1 和为 2 时，前 4 个元素的偏移

如果 `stride_ak` 只是一个 `i32` 形参，编译器看不到它的值，只能按「不一定连续」来生成代码。把 1 写进 IR 之后，`offs_k * 1` 化简成 `offs_k`，也就是 `0、1、2、…、31`，连续性一目了然。后面的[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)就是靠它判断能不能合并 load。

代价是多编一次：步长为 1 和不为 1 的张量，得到两个不同的 kernel。

#### 2.4 为什么是 16

`"D"` 不改变参数的类型，它变成形参上的属性 `tt.divisibility = 16`（`BaseBackend.parse_attr`）。同一个 16，对指针和整数含义不同：

- **指针**：地址是 16 **字节**的倍数。GPU 一条访存指令最宽是 16 字节（`ld.global.v4.b32`），地址对齐到 16 才能用它；
- **整数**：数值是 16 的倍数。`stride_am = 512` 有这个标记，编译器才知道每一行的行首仍然落在 16 的倍数上。

具体怎样用这两个事实推出 load 的宽度，在[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)里算。

#### 2.5 一共编译几次

`compute_cache_key` 把 15 个 `(type_str, spec_key)` 和编译选项（`num_warps`、`num_stages` 等）合成一个 key，查 `kernel_cache`。所以**每一组不同的（dtype、`D` 标记、等于 1 的整数、`constexpr` 值、编译选项）编译一次**：

- `M` 从 1024 改成 2048：两个都是 16 的倍数，都是 `("i32", "D")`，不重新编译；
- `M` 从 1024 改成 1000：不再是 16 的倍数，变成 `("i32", "")`，编译一次。

> [!NOTE] binder 是拼字符串生成的
> `create_binder` 为每个 `JITFunction` **生成**一个 Python 函数 `dynamic_func`：`create_function_from_signature` 用字符串拼出源码，再 `exec`。生成而不是手写一个通用的，是为了把参数绑定、默认值填充和特化计算压成一次函数调用。这几步每次启动 kernel 都要做，是启动开销的主要部分。

### 3. `ASTSource`：编译器的全部输入

`ASTSource` 里**没有实参的值**。`M = 1024` 这个数不在里面，只有「`M` 是 `i32`、是 16 的倍数」这两个事实在。编译器能看到的只有这些。

缓存未命中时，`_pack_args` 把特化结果拆成三个字典，加上函数本身，构造 `ASTSource`（`compiler/compiler.py`）：

| 字段 | 内容（本例） | 用途 |
|---|---|---|
| `fn` | `matmul_kernel` 这个 `JITFunction` | 取源码、解析 AST |
| `signature` | `{"a_ptr": "*bf16", …, "M": "i32", …, "stride_ak": "constexpr", …}` | 决定 `tt.func` 的形参类型；`constexpr` 的不成为形参 |
| `constants` | `{(7,): 1, (9,): 1, (11,): 1, (12,): 128, (13,): 128, (14,): 32}`，按参数位置索引 | 写进 IR 的编译期常量 |
| `attrs` | `{(0,): [["tt.divisibility", 16]], (1,): …, (3,): …}`，按参数位置索引 | 挂到对应形参上的属性 |

Table: ASTSource 的字段

15 个实参各落进哪个字典，最后剩下哪几个形参：

![15 个实参落进哪个字典](/img/in-post/triton-compiler-frontend-python-ast-to-ttir-three-dicts.svg)

跟着的那一行用到四个外部的量，在图里各走各的：`a_ptr`（第 0 个）和 `stride_am`（第 6 个）成为形参，带着 16；`stride_ak`（第 7 个）成为常量 1；`BLOCK_K`（第 14 个）决定 `offs_k` 有 32 个元素。

`ASTSource.hash()` 把这四样哈希在一起，是磁盘缓存 key 的一部分（[《编译流程、缓存与运行时》](/triton-compiler-compile-pipeline-cache-and-runtime.html)）。

### 4. 从 `ASTSource` 到 TTIR 的两步

`triton.compile(src, target, options)` 先查磁盘缓存，未命中才真正编译。到 TTIR 为止是两步：

1. `src.make_ir(...)` 调 `ast_to_ttir`，把 AST 翻译成 IR（[第五章](#五翻译codegenerator-怎样把-ast-变成-ir)）。这份直译的结果先存一份，文件后缀是 `.source`；
2. 依次运行后端给出的各级，第一级 `ttir` 就是 `make_ttir`，把直译的 IR 整理一遍（[第七章](#七make_ttir直译的-ir-怎样变规整)）。

所以 `k.asm["source"]` 和 `k.asm["ttir"]` 是同一个 kernel 整理前和整理后的两份 IR。

## 五、翻译：`CodeGenerator` 怎样把 AST 变成 IR

### 1. 入口：`ast_to_ttir`

```python title="ast_to_ttir 入口"
def ast_to_ttir(fn, src, context, options, codegen_fns, module_map, module=None):
    arg_types = [None] * len(fn.arg_names)
    for k, v in src.signature.items():
        idx = fn.arg_names.index(k)
        arg_types[idx] = str_to_ty(v, None)                     # ① "*bf16" → pointer_type(bfloat16)
    ...
    for path, value in src.constants.items():
        apply_constexpr_types(arg_types, list(path)[::-1], value)   # ② constexpr 参数的类型就是它的值
    prototype = ASTFunction([], arg_types, src.attrs)             # ③ 函数原型：返回值为空、参数类型、属性
    ...
    generator = CodeGenerator(context, prototype, gscope=fn.get_capture_scope(), function_name=fn.repr(proxy),
                              jit_fn=fn, is_kernel=True, ..., options=options, ...)
    generator.visit(fn.parse())                                   # ④ ast.parse(源码) → 遍历
    module = generator.module
    if not module.verify():                                       # ⑤ MLIR 的 verifier
        raise RuntimeError("error encountered during parsing")
    return module
```

1. ① 签名字符串变成 Triton 的类型对象（`tl.pointer_type(tl.bfloat16)`、`tl.int32`）；
2. ② `constexpr` 参数的类型是 `constexpr_type(value)`，把值本身包进类型里，这样在函数体里引用 `BLOCK_M` 得到的就是 Python 整数 128；
3. ③ `ASTFunction` 是函数原型。它有两个方法：`serialize` 生成 MLIR 的函数类型，`constexpr` 参数在这里被跳过；`deserialize` 把 `tt.divisibility` 挂到对应的形参上，并给 `constexpr` 参数填上值。疑问二里的 16 就是在这里进入 IR 的；
4. ④ 一次遍历生成整个函数；
5. ⑤ `verify()` 运行每个 op 的 verifier（[《MLIR（上）》](/mlir-ir-structure-dialects-and-ods.html)），前端生成的 IR 在这里被检查一遍。

### 2. `CodeGenerator` 是一个 `ast.NodeVisitor`

`CodeGenerator(ast.NodeVisitor)` 为每种 AST 节点定义一个 `visit_X` 方法：`visit_FunctionDef`、`visit_Assign`、`visit_BinOp`、`visit_For`、`visit_If`、`visit_Call`、`visit_Name`、`visit_Constant`……`visit(node)` 按节点类型分派。

#### 2.1 一个节点求值得到什么

每个 `visit_X` 的返回值是这个节点「求值」的结果。求出来的不是数据，是三种东西之一：

| 返回值类型 | 例子 | 含义 |
|---|---|---|
| `tl.tensor` | `pid_m`、`offs_m`、`acc` | 一个 IR 值的**句柄**：`.handle` 是 MLIR 的 `Value`，`.type` 是 Triton 的类型对象（`block_type([128], int32)`） |
| `tl.constexpr` | `BLOCK_M`、`BLOCK_K * stride_ak`（两个 constexpr 相乘） | 编译期已知的 Python 值，**还没有进入 IR** |
| 其他 Python 对象 | `tl.float32`（dtype）、`tl`（模块）、`range`（内建） | 只在编译期有意义 |

Table: CodeGenerator visit 方法的返回值类型

生成 IR 靠两个对象：

- `self.builder` 是 MLIR `OpBuilder` 的 Python 绑定（`ir.builder`）。`create_addptr`、`create_load`、`create_for_op` 这些方法各生成一个 op，插到当前插入点，返回结果 `Value`；
- `self.semantic` 是 `TritonSemantic`（`language/semantic.py`），负责类型检查、广播，以及决定「该调哪个 builder 方法」。

#### 2.2 变量名怎样指向 SSA 值

SSA 要求每个值只定义一次，而 Python 的变量可以反复赋值。连接两者的是 `lscope`：一个字典，**从局部变量名指向它当前的 SSA 值**。赋值只改这个字典，不改已经生成的 IR。设 `a` 是一个 `i32` 形参：

| Python | 生成的 op | 执行后 `lscope` |
|---|---|---|
| `x = a` | 没有 | `x` → `%a` |
| `y = x` | 没有 | `x` → `%a`，`y` → `%a` |
| `x = x + 1` | `%x = arith.addi %a, %c1` | `x` → `%x`，`y` → `%a` |

Table: 三次赋值时 lscope 的变化

第三行之后，`y` 仍然指向 `%a`。旧值还在 IR 里，没有被修改，只是 `x` 不再指向它。后面找循环携带变量（[第 6 节](#6-控制流for-到-scffor)），就是比较这个字典在循环体前后有什么不同。

#### 2.3 能引用哪些外部名字

局部变量里找不到的名字，再到两处找：

- `gscope`：函数的全局变量和闭包变量（`fn.get_capture_scope()`）。**只允许**引用模块（`tl`、`triton`）、`@triton.jit` 函数、`constexpr` 值、dtype、内建函数等。普通的全局变量会报 `Cannot access global variable X from within @jit'ed function`。编译产物会被缓存，一个可变的全局变量写死在 kernel 里之后，没有办法知道它变了；`constexpr` 全局是例外，因为它的值进了 `cache_key`；
- `builtin_namespace`：`len`、`range`、`int`、`min`、`max`、`print`（映射到 `tl.device_print`）等几个 Python 内建函数。

### 3. 表达式：一个 `+` 怎么变成 `tt.addptr`

#### 3.1 按左边的类型分派

`a_ptr + offs_m[:, None] * stride_am` 的翻译路径：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：一个 + 怎么变成 tt.addptr：visit_BinOp → _apply_binary_method → tensor.__add__ → semantic.add → 类型检查与 broadcast → 按标量类型分派
flowchart TB
    ast["ast.BinOp(left=Name a_ptr, op=Add, right=BinOp(…))"]
    vb["<b>visit_BinOp</b><br/>• lhs = visit(left) → tl.tensor(!tt.ptr&lt;bf16&gt;)<br/>• rhs = visit(right) → tl.tensor(tensor&lt;128x1xi32&gt;)"]
    method["<b>_apply_binary_method</b><br/>lhs 是 tl.tensor → lhs.__add__(rhs, _semantic=self.semantic)"]
    core["language/core.py tensor.__add__ → semantic.add(self, other)"]
    check["<b>binary_op_type_checking_impl</b><br/>• 检查指针只能与整数相加<br/>• broadcast_impl_value：标量 ptr → splat 成 tensor&lt;128x1x!tt.ptr&lt;bf16&gt;&gt;"]
    dispatch{"input 的标量类型是？"}
    addptr["builder.create_addptr(ptr, offset)<br/>→ tt.addptr"]
    addi["builder.create_add → arith.addi"]
    addf["builder.create_fadd → arith.addf"]
    ast --> vb --> method --> core --> check --> dispatch
    dispatch -- "指针" --> addptr
    dispatch -- "整数" --> addi
    dispatch -- "浮点" --> addf
```

最后的分派在 `semantic.add` 里：

```python title="semantic.add 的分派"
def add(self, input, other, sanitize_overflow):
    input, other = self.binary_op_type_checking_impl(input, other, True, True)
    input_scalar_ty = input.type.scalar
    other_scalar_ty = other.type.scalar
    if input_scalar_ty.is_ptr() and other_scalar_ty.is_ptr():
        raise TypeError("cannot add pointers together")
    if other_scalar_ty.is_ptr() and not input_scalar_ty.is_ptr():    # offset + ptr → 交换成 ptr + offset
        input, other = other, input
        ...
    if input_scalar_ty.is_ptr():
        ...
        return self.tensor(self.builder.create_addptr(input.handle, other_handle), input.type)   # ①
    elif input_scalar_ty.is_floating():
        return self.tensor(self.builder.create_fadd(input.handle, other.handle), input.type)     # ②
    elif input_scalar_ty.is_int():
        if sanitize_overflow:
            self.binary_op_sanitize_overflow_impl(input, other, self.add)
        return self.tensor(self.builder.create_add(input.handle, other.handle), input.type)      # ③
```

核心问题第二问的答案就在这里：**分派发生在编译期，依据是操作数的 Triton 类型**。

- ① 指针加整数生成 `tt.addptr`；
- ② ③ 数值加法用 MLIR 标准的 `arith` 方言，Triton 不重复发明。

为什么要有专门的 `tt.addptr`？翻译成 `arith.addi`，指针就退化成了整数，丢掉三样信息：

- 操作数是指针，指向 bf16，偏移的单位是元素而不是字节；
- 这是一次地址计算，[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)对它有专门的推导规则，`Combine` pass 有条件地合并相邻的两个（[第七章第 3 节](#3-两个-addptr-什么时候能合并)）；
- 结果仍是指针，可以直接交给 `tt.load`。

#### 3.2 类型和形状对不上时怎么办

`add` 的第一步是 `binary_op_type_checking_impl`。它先把两边整理成同样的元素类型和形状：

- **类型提升**：`i32 + i64` 得 `i64`，`bf16 + f32` 得 `f32`（规则在 `computation_type_impl`）；
- **标量与张量**：标量用 `tt.splat` 填成同样的 shape。`a_ptr` 是标量指针，右边是 `[128, 1]`，于是有了 `%a_ptrs_7`；
- **张量与张量**（`broadcast_impl_value`）：规则与 NumPy 相同。秩小的一侧先在前面补长度为 1 的维，再逐维比较，长度为 1 的一侧用 `tt.broadcast` 复制到另一侧的长度，其余必须相等。

代入两个例子：

| 左 | 右 | 补维 | 结果 |
|---|---|---|---|
| `[128, 1]` | `[1, 32]` | 不需要 | `[128, 32]`，两边各复制一次 |
| `[128]` | `[32, 128]` | `[128]` → `[1, 128]` | `[32, 128]`，左边复制一次 |

Table: 隐式广播的两个例子

第一行就是 `a_ptrs` 的第二个 `+`，所以在 `%a_ptrs_12` 之前有两个 `tt.broadcast`。显式的 `tl.broadcast_to` 走另一个函数，它不补维，要求秩相同。

逐个节点看一遍，前半行怎样生成前 5 个 op：

{% include anim.html name="triton-compiler-frontend-python-ast-to-ttir-addptr-steps" title="a_ptr + offs_m[:, None] * stride_am 后序访问 AST、逐行生成 IR 的逐步演示" %}

### 4. 内建函数：编译期执行的 Python

`tl.load`、`tl.dot`、`tl.arange`、`tl.program_id` 在 `language/core.py` 里用 `@builtin` 装饰。`visit_Call` 求出被调对象后，`call_Function` 发现它是 builtin，就**在编译期直接调用它**，额外传入 `_semantic=self.semantic`：

```python title="call_Function 里编译期调用 builtin"
if (hasattr(fn, '__self__') and _is_triton_value(fn.__self__)) or language.core.is_builtin(fn) or ...:
    ...
    if '_semantic' in sig.parameters:
        extra_kwargs["_semantic"] = self.semantic
    ret = fn(*args, **extra_kwargs, **kws)
```

所以 `tl.load(a_ptrs)` 真的执行了一次 `load` 这个 Python 函数，参数是一个句柄。它检查类型、调 `builder.create_load`，生成一个 `tt.load`，再把新的句柄返回。

> [!NOTE] static_assert 与 static_print 不生成 IR
> `tl.static_assert`、`tl.static_print` 是另一类：它们在 `statically_implemented_functions` 表里，由 `CodeGenerator` 直接实现，操作的是 `constexpr` 值，编译时就检查或打印完了。

### 5. `constexpr`：折叠、进 IR、选分支

#### 5.1 两个常量运算：Python 直接算

`constexpr` 之间的运算走 `constexpr.__add__` 等方法，**用 Python 算完**，结果还是 `constexpr`。`BLOCK_K * stride_ak` 在本例是 `32 * 1 = 32`，IR 里没有对应的 `arith.muli`。这是常量折叠，发生在生成 IR 之前，比 MLIR 的 `fold` 更早。

#### 5.2 遇到张量：生成 `arith.constant`

`constexpr` 与 `tl.tensor` 运算时，`to_tensor` 把它变成 IR 里的常量：标量是 `arith.constant 128 : i32`，要和张量运算就填成 `arith.constant dense<1> : tensor<1x32xi32>`。`pid_m * BLOCK_M` 就是 `arith.muli %pid_m, %c128_i32`。

`offs_k[None, :] * stride_ak` 也走这条路：右边的 1 变成 `dense<1>`，前端照样生成一条乘法。疑问一里不见了的乘法，前端其实生成过，是后面的 pass 化简掉的。

#### 5.3 赋给变量：也会进 IR

`constexpr` 赋给一个普通的局部变量，也会变成 `arith.constant`：`visit_Assign` 对没有标注的赋值一律调 `to_tensor`。同一个 `BLOCK_K // 2`，写法不同，结果不同：

![constexpr 赋给变量之后](/img/in-post/triton-compiler-frontend-python-ast-to-ttir-constexpr-assign.svg)

中间那种报的错是 `arange's arguments must be of type tl.constexpr`：`HALF` 已经是 IR 里的一个值，它等于几，前端不再知道。**给局部变量也写上 `tl.constexpr` 标注**，它就留在 Python 这一侧。

#### 5.4 用来选分支、展开循环

- `if` 的条件是 `constexpr` 时，**只翻译选中的那一支**，另一支根本不生成 IR。`if BLOCK_M >= 128:` 就是这样的编译期分支，相当于 C++ 的 `if constexpr`；
- `for i in tl.static_range(n)` 在 Python 这一层展开：`visit_For` 把循环体翻译 n 次，每次把 `i` 设为 `constexpr(i)`。生成的 IR 里没有循环，只有 n 份循环体。

> [!NOTE] Java 经验参照：static final 常量控制的分支
> 编译期折叠掉一个分支，Java 里有个老办法：`static final boolean DEBUG = false;` 之后 `if (DEBUG) { … }` 整段不进字节码，`javap -c` 看不到——JLS 把这种「常量变量」的条件语句特判掉，连 unreachable code 的报错都不给。`BLOCK_M: tl.constexpr` 加 `if BLOCK_M >= 128:` 是同一件事：条件在生成 IR 之前就定了，另一支的 IR 根本不生成。
>
> 两处不同。一是**谁决定值**：Java 的常量写死在代码里，改它要重新编译整个类；`constexpr` 的值来自调用时的实参，每出现一个新值就编一份新 kernel——这正是第四章那张特化表的来历。二是**折叠发生得更早**：Java 的折叠在 javac 里，面对的是源码；Triton 这一层折叠发生在 IR 还没生成时，用的是 Python 自己的 `__add__`，所以 `BLOCK_K * stride_ak` 在 IR 里连一条 `arith.muli` 都不会出现。

### 6. 控制流：`for` 到 `scf.for`

#### 6.1 为什么要找携带变量

`acc = tl.dot(a, b, acc)` 每一轮都要用上一轮的结果。如果只按 `lscope` 直译循环体，`acc` 指向循环**之前**的值，也就是全零的那个张量。每一轮都从零加起，最后只剩一轮的结果。

跨轮传递的变量叫**循环携带变量**（loop-carried）。MLIR 用 block 参数来传：`scf.for` 列出每个携带变量的初值（`iter_args`），循环体以参数的形式收到它们，末尾用 `scf.yield` 交出新值，作为下一轮的参数。

前端要解决的问题是：**哪些变量是携带变量？** Python 源码里没有写。

#### 6.2 空跑一遍，比较前后

`visit_For` 的办法是先把循环体翻译一遍，看 `lscope` 里谁变了，再把这一遍生成的 IR 扔掉：

1. 求出 `lb`、`ub`、`step`，都转成 IR 值（`K` 是形参 `%K: i32`，`BLOCK_K` 变成 `arith.constant 32`），做整数类型提升；
2. 为归纳变量 `k` 创建一个**占位符**（`create_poison`），先把 `lscope["k"]` 指向它；
3. **`_find_carries`：空跑一遍循环体**。开一个临时 block，把循环体翻译进去，随即把这个 block **删掉**；再拿进入循环前的 `lscope` 逐个比较，值变了的就是携带变量。本例依次是 `a_ptrs`、`b_ptrs`、`acc`；`a`、`b` 是循环里新定义的，`offs_m` 没变，都不算。最后 `lscope` 恢复原样；
4. 用携带变量循环前的值作为 `iter_args` 创建 `scf.for`，把 `lscope["acc"]` 等指向对应的 block 参数，**再遍历一遍循环体**，这次是真的；
5. 循环体末尾用携带变量的最新值生成 `scf.yield`；
6. 用真正的归纳变量替换占位符；
7. 循环结束后，`lscope["acc"]` 等指向 `scf.for` 的结果。顺序同携带变量，`acc` 排第三，就是 TTIR 里的 `%acc_21#2`。

{% include anim.html name="triton-compiler-frontend-python-ast-to-ttir-for-steps" title="matmul K 循环从 for 到 scf.for：lscope 与生成的 IR 的逐步演示" %}

通用的 SSA 构造要算支配边界（[《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html)）。这里不用：结构化的循环只有入口和出口两处汇合，空跑一遍就够了。

#### 6.3 代价与限制

- **携带变量的类型不能变。** block 参数的类型是固定的，所以循环里不能改变张量的 shape 或 dtype，`_verify_loop_carried_variable` 会检查。
- **循环体要翻译两遍。** 嵌套时每层都翻倍：两层循环，最内层的循环体翻译 2 × 2 = 4 遍；d 层是 2 的 d 次方遍。只影响编译时间，不影响生成的代码。

> [!NOTE] tl.range 的选项
> `tl.range(..., num_stages=, loop_unroll_factor=, warp_specialize=, flatten=)` 是带选项的 `range`。选项变成 `scf.for` 上的属性（`tt.num_stages`、`tt.loop_unroll_factor`、`tt.warp_specialize`、`tt.flatten`），留给后面的 pass 读：展开循环的在[第七章第 2 节](#2-八个-pass)，流水化的在[《软件流水》](/triton-compiler-software-pipelining.html)。

#### 6.4 `if` 与 `while`

`if` 也有同样的问题：两支走完之后，变量该指向哪个值。看一个只有一支的例子，`flag` 和 `x` 都是运行时值：

```python title="只有一支的 if"
if flag > 0:
    x = x + 1
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：只在一支里改过的变量，也是 scf.if 的结果：另一支交出旧值
flowchart TB
    IN["<b>进入 if 之前</b><br/>• lscope#91;x#93; 指向旧值 %x"]
    TH["<b>then 支</b><br/>• 生成 arith.addi，得到新值<br/>• scf.yield 新值"]
    EL["<b>else 支（源码里没有写）</b><br/>• 什么都不算<br/>• scf.yield 旧值 %x"]
    OUT["<b>scf.if 的结果</b><br/>• 两支交出的值，运行时取其一<br/>• lscope#91;x#93; 改为指向这个结果"]
    IN -->|"flag 大于 0"| TH
    IN -->|"否则"| EL
    TH --> OUT
    EL --> OUT
```

`scf.if` 的结果由两类变量组成（`visit_then_else_blocks`）：

- `if` **之前已经有**、在**任何一支**里改过的变量。没改的那一支交出旧值，两边类型必须相同；
- `if` 之前没有、**两支都定义了**的变量。

只在一支里新定义的变量，`if` 之后不能用。

实际走哪条路，看条件是什么、分支里有没有 `return`：

| 条件 | 分支里 | 生成什么 |
|---|---|---|
| `constexpr` | 都可以 | 只翻译选中的一支，没有分支 op |
| 运行时标量 | 没有 `return` | `scf.if`，两支各一个 Region |
| 运行时标量 | 有 `return` | `cf.cond_br` 加基本块（`visit_if_top_level`），因为 `scf.if` 的 Region 里不能返回；这样的 `if` 不能放在循环里 |
| 多元素张量 | — | 报错 `Boolean value of Tensor with more than one value is ambiguous`：一个 block 的所有线程必须走同一条控制流 |

Table: if 的四种情况

`while` 生成 `scf.while`，条件与循环体各一个 Region。

### 7. 函数调用：按参数类型实例化

调用另一个 `@triton.jit` 函数时（`call_JitFunction`），被调函数**按实参的类型**编成一个独立的 `tt.func private`，函数名是 `mangle_fn(全名, 参数类型列表)`。同一个子函数用不同的类型或不同的 `constexpr` 值调用，会生成多个实例，与 C++ 模板函数的实例化一样。调用点生成 `tt.call`。

本例里就有一次：`tl.zeros` 不是 builtin，它自己是一个 `@jit` 函数（`language/standard.py`），里面调 `core.full(shape, 0, dtype)`。所以 `acc = tl.zeros((128, 128), dtype=tl.float32)` 直译出来是：

```mlir title="直译的 IR 里，tl.zeros 是一次函数调用"
%acc = tt.call @triton.language.standard.zeros__Tc128_c128T_cfp32() : () -> tensor<128x128xf32>
```

函数名的后半截就是参数类型：`Tc128_c128T` 是两个 `constexpr` 128 组成的元组，`cfp32` 是 `constexpr` 的 fp32。shape 和 dtype 都写进了名字，所以调用时没有实参。

前端不决定要不要内联，`make_ttir` 的第一个 pass 会把这些函数全部内联（[第七章第 2 节](#2-八个-pass)）。`noinline=True` 的函数例外，会一直保留到 LLVM。

### 8. 位置信息

每条生成的 op 都带 `loc(...)`：遍历每个 AST 节点时，`CodeGenerator.visit` 用 `builder.set_loc(file, line, col)` 更新当前位置。

赋值语句再加一层名字：`visit_Assign` 在翻译右边之前，把赋值目标 `a_ptrs` 设成名字前缀，这一行生成的**每个** op 都带上它。第二章里 9 个 op 都叫 `%a_ptrs_…`，就是打印器用这个名字给值命名。函数参数、循环携带变量和 `if` 的结果，由 `_maybe_set_loc_to_name` 加名字。

位置信息有三个用途：

1. 编译错误能指回 Python 源码行；
2. `TRITON_KERNEL_DUMP` 出来的 IR 里能对照变量名；
3. `-lineinfo` 传到 PTX 之后，Nsight Compute 能把 SASS 指令映射回 Python 行。

## 六、TTIR：`tt` 方言长什么样

### 1. 类型

| MLIR 类型 | 含义 | 来源 |
|---|---|---|
| `i32`、`i64`、`i1`、`f32`、`bf16`、`f16`、`f8E4M3FN`… | 标量 | MLIR builtin |
| `!tt.ptr<bf16>` | 指向 bf16 的指针；地址空间可选（`!tt.ptr<f32, 3>` 是 shared） | `TritonTypes.td` 的 `TT_PtrType` |
| `tensor<128x32xbf16>` | 块级张量，shape 是编译期常量；**没有 layout**（TTIR 阶段） | MLIR builtin `RankedTensorType` |
| `tensor<128x32x!tt.ptr<bf16>>` | 指针张量 | 同上，元素是 `tt.ptr` |
| `!tt.tensordesc<tensor<128x32xbf16>>` | TMA 张量描述符（Hopper+） | `TT_TensorDescType` |

Table: TTIR 的类型

TTIR 把张量表示为 MLIR 内建的 `tensor` 类型，只是元素类型允许 `!tt.ptr`。这让 `arith`、`math` 这些标准方言的 op 可以直接作用在 Triton 的张量上：`arith.addi %a, %b : tensor<128xi32>` 是合法的 MLIR，不需要 Triton 自己定义整数加法。**Triton 只定义 MLIR 没有的东西**。

### 2. Op 一览

`tt` 方言在 v3.8.0 有约四十个 op（`TritonOps.td`）。matmul kernel 只用到其中 11 种：`get_program_id`、`make_range`、`splat`、`expand_dims`、`broadcast`、`addptr`、`load`、`store`、`dot`、`func`、`return`。

| 类别 | op | 对应的 Python 写法 |
|---|---|---|
| 程序坐标 | **`tt.get_program_id`**、`tt.get_num_programs` | `tl.program_id(0)`、`tl.num_programs(0)` |
| 构造张量 | **`tt.make_range`**、**`tt.splat`**、`arith.constant dense<…>` | `tl.arange(0, N)`、标量广播、`tl.zeros` / `tl.full` |
| 形状 | **`tt.expand_dims`**、**`tt.broadcast`**、`tt.reshape`、`tt.trans`、`tt.join` / `tt.split`、`tt.cat`、`tt.unsplat` | `x[:, None]`、隐式广播、`tl.reshape`、`tl.trans`、`tl.join` / `tl.split`、`.item()` |
| 指针 | **`tt.addptr`**、`tt.int_to_ptr` / `tt.ptr_to_int`、`tt.bitcast` | `ptr + off`、`.to(tl.pointer_type(…))`、`.to(…, bitcast=True)` |
| 访存 | **`tt.load`**、**`tt.store`**、`tt.atomic_rmw`、`tt.atomic_cas` | `tl.load`、`tl.store`、`tl.atomic_add` 等、`tl.atomic_cas` |
| 张量描述符 | `tt.make_tensor_descriptor`、`tt.descriptor_load` / `store` / `gather` / `scatter` / `reduce` | `tl.make_tensor_descriptor`、`desc.load(...)` |
| 计算 | **`tt.dot`**、`tt.dot_scaled`、`tt.reduce`（带 Region）、`tt.scan`（带 Region）、`tt.histogram`、`tt.gather` | `tl.dot`、`tl.dot_scaled`、`tl.sum` / `tl.max` / `tl.reduce`、`tl.cumsum` / `tl.associative_scan`、`tl.histogram`、`tl.gather` |
| 数值 | `tt.fp_to_fp`、`tt.clampf`、`tt.precise_sqrt` / `precise_divf`、`tt.mulhiui`、`tt.extern_elementwise`、`tt.elementwise_inline_asm` | `.to(tl.float8e4nv)`、`tl.clamp`、`tl.sqrt_rn`、`tl.umulhi`、`tl.extra.libdevice.*`、`tl.inline_asm_elementwise` |
| 函数 | **`tt.func`**、`tt.call`、**`tt.return`** | `def`、调用子函数、`return` |
| 调试 | `tt.print`、`tt.assert` | `tl.device_print`、`tl.device_assert` |

Table: tt 方言的 op 一览

借用的标准方言：`arith`（所有整数 / 浮点算术、比较、`select`、类型转换 `extf` / `truncf` / `sitofp` …）、`math`（`exp`、`log`、`sqrt` …）、`scf`（`for` / `if` / `while` / `yield`）、`cf`（有 `return` 的 `if` 用的分支）、`ub.poison`（归纳变量占位）。

> [!NOTE] 带 Region 的 reduce
> `tt.reduce` 的组合函数是一段 IR，放在它的 Region 里（`tl.sum` 的 Region 里是一个 `arith.addf` 加一个 `tt.reduce.return`），而不是一个枚举。所以 `tl.reduce(x, axis, combine_fn)` 可以接任意用户函数，`tl.argmax` 这种双输入双输出的规约也能用同一个 op 表达。

### 3. matmul kernel 的 TTIR

下面把第二章打印出来的 TTIR 分四段读。四段首尾相接，拼起来就是完整的 `matmul_kernel`（省略了每行末尾的 `loc(…)`，长行折了行）。

#### 3.1 签名与常量

```mlir title="TTIR 第 1 段：签名与常量"
module {
  tt.func public @matmul_kernel(%a_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %b_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
                                %c_ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %M: i32 {tt.divisibility = 16 : i32},
                                %N: i32 {tt.divisibility = 16 : i32}, %K: i32 {tt.divisibility = 16 : i32},
                                %stride_am: i32 {tt.divisibility = 16 : i32}, %stride_bk: i32 {tt.divisibility = 16 : i32},
                                %stride_cm: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %acc = arith.constant dense<0.000000e+00> : tensor<128x128xf32>
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<32> : tensor<128x32xi32>
    %c32_i32 = arith.constant 32 : i32
    %c128_i32 = arith.constant 128 : i32
    %pid_m = tt.get_program_id x : i32
    %pid_n = tt.get_program_id y : i32
```

- **签名**：15 个 Python 参数只剩 9 个。等于 1 的三个步长和三个 `BLOCK_*` 都是 `constexpr`，不进签名。剩下的每个都有 `tt.divisibility = 16`，因为这次调用的实参都是 16 的倍数。`noinline = false` 是 Triton 加在 `tt.func` 上的属性。
- **`%acc`**：`tl.zeros` 的调用已经被内联，变成一个常量张量。
- **`%cst = dense<32>`**：`BLOCK_K * stride_ak = 32 * 1` 先由 Python 算成 32，再进 IR。它在循环里用到。

#### 3.2 三个地址

```mlir title="TTIR 第 2 段：三个地址"
    %offs_m = arith.muli %pid_m, %c128_i32 : i32
    %offs_m_0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %offs_m_1 = tt.splat %offs_m : i32 -> tensor<128xi32>
    %offs_m_2 = arith.addi %offs_m_1, %offs_m_0 : tensor<128xi32>
    %offs_n = arith.muli %pid_n, %c128_i32 : i32
    %offs_n_3 = tt.splat %offs_n : i32 -> tensor<128xi32>
    %offs_n_4 = arith.addi %offs_n_3, %offs_m_0 : tensor<128xi32>
    %offs_k = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %a_ptrs = tt.expand_dims %offs_m_2 {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
    %a_ptrs_5 = tt.splat %stride_am : i32 -> tensor<128x1xi32>
    %a_ptrs_6 = arith.muli %a_ptrs, %a_ptrs_5 : tensor<128x1xi32>
    %a_ptrs_7 = tt.splat %a_ptr : !tt.ptr<bf16> -> tensor<128x1x!tt.ptr<bf16>>
    %a_ptrs_8 = tt.addptr %a_ptrs_7, %a_ptrs_6 : tensor<128x1x!tt.ptr<bf16>>, tensor<128x1xi32>
    %a_ptrs_9 = tt.expand_dims %offs_k {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %a_ptrs_10 = tt.broadcast %a_ptrs_8 : tensor<128x1x!tt.ptr<bf16>> -> tensor<128x32x!tt.ptr<bf16>>
    %a_ptrs_11 = tt.broadcast %a_ptrs_9 : tensor<1x32xi32> -> tensor<128x32xi32>
    %a_ptrs_12 = tt.addptr %a_ptrs_10, %a_ptrs_11 : tensor<128x32x!tt.ptr<bf16>>, tensor<128x32xi32>
    %b_ptrs = tt.expand_dims %offs_k {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %b_ptrs_13 = tt.splat %stride_bk : i32 -> tensor<32x1xi32>
    %b_ptrs_14 = arith.muli %b_ptrs, %b_ptrs_13 : tensor<32x1xi32>
    %b_ptrs_15 = tt.splat %b_ptr : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
    %b_ptrs_16 = tt.addptr %b_ptrs_15, %b_ptrs_14 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi32>
    %b_ptrs_17 = tt.expand_dims %offs_n_4 {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %b_ptrs_18 = tt.broadcast %b_ptrs_16 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x128x!tt.ptr<bf16>>
    %b_ptrs_19 = tt.broadcast %b_ptrs_17 : tensor<1x128xi32> -> tensor<32x128xi32>
    %b_ptrs_20 = tt.addptr %b_ptrs_18, %b_ptrs_19 : tensor<32x128x!tt.ptr<bf16>>, tensor<32x128xi32>
```

- **`offs_m`**：`pid_m * 128` 是标量乘，结果 `splat` 到 `[128]`，再与 `make_range` 相加。`pid_m = 1` 时就是 128 到 255。
- **`offs_n`** 直接用了 `%offs_m_0`：两个 `tl.arange` 都是 0 到 127，被合并成了一个。
- **`a_ptrs`** 就是第二章那 9 个 op。
- **`b_ptrs`** 与 `a_ptrs` 结构相同，两维的角色对调：第 0 维是 K 方向，乘 `stride_bk = 2048`；第 1 维是 N 方向，步长 1，乘法同样被化简掉。结果是 `[32, 128]`。

#### 3.3 循环

```mlir title="TTIR 第 3 段：循环"
    %acc_21:3 = scf.for %k = %c0_i32 to %K step %c32_i32
        iter_args(%a_ptrs_34 = %a_ptrs_12, %b_ptrs_35 = %b_ptrs_20, %acc_36 = %acc)
        -> (tensor<128x32x!tt.ptr<bf16>>, tensor<32x128x!tt.ptr<bf16>>, tensor<128x128xf32>)  : i32 {
      %a = tt.load %a_ptrs_34 : tensor<128x32x!tt.ptr<bf16>>
      %b = tt.load %b_ptrs_35 : tensor<32x128x!tt.ptr<bf16>>
      %acc_37 = tt.dot %a, %b, %acc_36, inputPrecision = tf32 : tensor<128x32xbf16> * tensor<32x128xbf16> -> tensor<128x128xf32>
      %a_ptrs_38 = tt.addptr %a_ptrs_34, %cst : tensor<128x32x!tt.ptr<bf16>>, tensor<128x32xi32>
      %b_ptrs_39 = arith.muli %stride_bk, %c32_i32 : i32
      %b_ptrs_40 = tt.splat %b_ptrs_39 : i32 -> tensor<32x128xi32>
      %b_ptrs_41 = tt.addptr %b_ptrs_35, %b_ptrs_40 : tensor<32x128x!tt.ptr<bf16>>, tensor<32x128xi32>
      scf.yield %a_ptrs_38, %b_ptrs_41, %acc_37 : tensor<128x32x!tt.ptr<bf16>>, tensor<32x128x!tt.ptr<bf16>>, tensor<128x128xf32>
    }
```

- **`iter_args`** 有三个，正是空跑找出的 `a_ptrs`、`b_ptrs`、`acc`。`%a_ptrs_34 = %a_ptrs_12` 的意思是：第一轮用第二章算出的那个指针张量，以后每轮用上一轮 `yield` 的。结果 `%acc_21:3` 是三个值，`%acc_21#2` 取第三个。
- **`tt.dot`** 的第三个操作数就是累加器。`inputPrecision = tf32` 是默认值，只影响 f32 输入，对 bf16 没有作用，但前端总会写上。
- **`a_ptrs += 32`**：`tt.addptr` 加常量张量 `%cst`。左上角 2 × 4 那块从 `0 1 2 3 / 512 513 514 515` 变成 `32 33 34 35 / 544 545 546 547`，正好是下 32 列。
- **`b_ptrs += BLOCK_K * stride_bk`**：`stride_bk` 是运行时值，所以留下 `arith.muli %stride_bk, %c32_i32`。它每轮算出来都一样，却留在循环里：`make_ttir` 不做循环不变量外提，要到下一级 `make_ttgir` 里的 `TritonLICM` 才把它提出去。

#### 3.4 mask 与写回

```mlir title="TTIR 第 4 段：mask 与写回"
    %c = arith.truncf %acc_21#2 : tensor<128x128xf32> to tensor<128x128xbf16>
    %c_ptrs = tt.splat %stride_cm : i32 -> tensor<128x1xi32>
    %c_ptrs_22 = arith.muli %a_ptrs, %c_ptrs : tensor<128x1xi32>
    %c_ptrs_23 = tt.splat %c_ptr : !tt.ptr<bf16> -> tensor<128x1x!tt.ptr<bf16>>
    %c_ptrs_24 = tt.addptr %c_ptrs_23, %c_ptrs_22 : tensor<128x1x!tt.ptr<bf16>>, tensor<128x1xi32>
    %c_ptrs_25 = tt.broadcast %c_ptrs_24 : tensor<128x1x!tt.ptr<bf16>> -> tensor<128x128x!tt.ptr<bf16>>
    %c_ptrs_26 = tt.broadcast %b_ptrs_17 : tensor<1x128xi32> -> tensor<128x128xi32>
    %c_ptrs_27 = tt.addptr %c_ptrs_25, %c_ptrs_26 : tensor<128x128x!tt.ptr<bf16>>, tensor<128x128xi32>
    %mask = tt.splat %M : i32 -> tensor<128x1xi32>
    %mask_28 = arith.cmpi slt, %a_ptrs, %mask : tensor<128x1xi32>
    %mask_29 = tt.splat %N : i32 -> tensor<1x128xi32>
    %mask_30 = arith.cmpi slt, %b_ptrs_17, %mask_29 : tensor<1x128xi32>
    %mask_31 = tt.broadcast %mask_28 : tensor<128x1xi1> -> tensor<128x128xi1>
    %mask_32 = tt.broadcast %mask_30 : tensor<1x128xi1> -> tensor<128x128xi1>
    %mask_33 = arith.andi %mask_31, %mask_32 : tensor<128x128xi1>
    tt.store %c_ptrs_27, %c, %mask_33 : tensor<128x128x!tt.ptr<bf16>>
    tt.return
  }
}
```

- **`c_ptrs`** 与 `a_ptrs` 同样的结构，但没有自己的 `expand_dims`：它直接用了 `%a_ptrs`（`offs_m[:, None]`）和 `%b_ptrs_17`（`offs_n[None, :]`）。
- **mask** 先在 `[128, 1]` 和 `[1, 128]` 上各比较一次，再各自 `broadcast` 到 `[128, 128]`，最后相与。这是 Python 求值顺序的自然结果：`<` 的右边是标量，填成左边的小 shape 就能比较；到 `&` 才需要广播。
- `tt.store` 的第三个操作数是 mask，超出 `M`、`N` 的元素不写。

[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)接着给这里的每个整数和指针张量算出规律，[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)再给每个 `tensor<…>` 加上线程映射。

## 七、`make_ttir`：直译的 IR 怎样变规整

### 1. 前后差在哪

前端每遇到一个表达式就生成几个 op，不管有没有用、是否重复。`k.asm["source"]` 是直译的结果，`k.asm["ttir"]` 是过完 `make_ttir` 的结果。整个 kernel 从 198 个 op 变成 60 个。只看 `a_ptrs` 那一行，33 个剩 9 个：

![同一行 Python，过 make_ttir 之前和之后](/img/in-post/triton-compiler-frontend-python-ast-to-ttir-source-vs-ttir.svg)

去掉的东西有四类：

- **乘 1**：`x * 1` 化简成 `x`，1 这个常量随之没有人用，也删掉。疑问一到这里答完；
- **没人用的溢出检查**：前端对每个整数加法和乘法，都另外用 `i64` 重算一遍，检查结果是否超出 `i32`（编译选项 `sanitize_overflow` 默认打开）。检查的结果只交给 `tl.device_assert`，而它只在 `debug=True` 时才生成 IR。平时这些 op 没有使用者，整串删掉；
- **函数调用**：`tl.zeros` 内联后只剩一个常量；
- **重复的计算**：`offs_m[:, None]` 在 `a_ptrs`、`c_ptrs`、`mask` 三行里各写了一次，直译出三个 `expand_dims`，合并后只剩 `%a_ptrs` 一个。两个 `tl.arange(0, 128)` 也是这样合并的。

另外，常量都被挪到了函数开头，这是 MLIR 化简时统一放置常量的位置。

### 2. 八个 pass

`make_ttir`（`third_party/nvidia/backend/compiler.py`）依次跑这些 pass：

| 序 | pass | 做什么 | 实现方式 |
|---|---|---|---|
| 1 | `inliner` | 把所有 `tt.call` 内联到调用点（`noinline` 除外），内联时顺带对函数跑 canonicalize | MLIR 通用 `InlinerPass`，Triton 实现 `DialectInlinerInterface` 声明可以内联 |
| 2 | `rewrite_tensor_descriptor_to_pointer` | 只在 compute capability < 9.0：把 `tt.descriptor_load` / `store` 改写成普通的指针张量加 `tt.load` / `store`（这些架构没有 TMA） | 模式改写 + Dialect Conversion |
| 3 | `canonicalizer` | 每个 op 的 `fold` 与 canonicalization pattern：`addptr %p, 0` 消掉、只有一个元素的 `make_range` 变常量、`arith` 的代数化简、`splat(constant)` 变 `constant dense`；顺带删掉结果没人用的 op | 模式改写 |
| 4 | `combine` | Triton 特有的组合（第 3、4 节） | 模式改写：一条 DRR，其余 C++ |
| 5 | `reorder_broadcast` | 把逐元素运算移到广播**之前**（第 5 节） | 模式改写 |
| 6 | `cse` | 合并重复的计算 | MLIR `CSE`，逐 op 查哈希表 |
| 7 | `symbol_dce` | 删掉已被内联、不再被引用的 `tt.func private` | MLIR `SymbolDCE` |
| 8 | `loop_unroll` | 展开带 `tt.loop_unroll_factor` 属性的 `scf.for` | `mlir::loopUnrollByFactor` |

Table: make_ttir 的 pass 列表

源码：内联的声明在 `lib/Dialect/Triton/IR/Dialect.cpp`；各个 op 的 `fold` 和 canonicalization pattern 在 `lib/Dialect/Triton/IR/Ops.cpp`（ODS 里标了 `hasFolder` / `hasCanonicalizer` 的）；第 2、4、5、8 个在 `lib/Dialect/Triton/Transforms/`，文件名分别是 `RewriteTensorDescriptorToPointer.cpp`、`Combine.{td,cpp}`、`ReorderBroadcast.cpp`、`LoopUnroll.cpp`。

第 2 到 5 个用的是[《MLIR（下）》](/mlir-passes-pattern-rewriting-and-dialect-conversion.html)讲的**模式改写**（pattern rewrite）：写好「见到什么形状、换成什么形状」，由驱动反复套用。内联、CSE、删死函数和循环展开不是。

### 3. 两个 `addptr` 什么时候能合并

图里右边那 9 个 op，仍有两个 `tt.addptr`。`Combine` 里正好有一条规则是合并 `addptr` 的，用 DRR 写成。DRR 是 MLIR 的声明式写法：给出源的形状、目标的形状和约束，C++ 代码由工具生成。

```text title="Combine.td 的 CombineAddPtrPattern"
def CombineAddPtrPattern : Pat<
        (TT_AddPtrOp:$src (TT_AddPtrOp $ptr, $idx0), $idx1),
        (TT_AddPtrOp:$dest $ptr, (Arith_AddIOp $idx0, $idx1, DefOverflow)),
        [(Constraint<CPred<"isAddPtrOffsetCombinable($0, $1)">> $idx0, $idx1)],
        [(CopyDiscardableAttrs $src, $dest)]>;
```

四行依次是：源是「一个 `addptr`，它的指针又来自一个 `addptr`」；目标是一个 `addptr`，偏移是两个偏移之和；约束由 `isAddPtrOffsetCombinable` 检查；最后把 `tt.divisibility` 等属性从旧 op 复制到新 op。

约束不只看位宽。两个偏移类型必须相同，并且满足下面之一：

- 偏移是 64 位的；
- 两个都是常量，相加不溢出。

![两个 addptr 能不能合并，看偏移的类型](/img/in-post/triton-compiler-frontend-python-ast-to-ttir-addptr-merge.svg)

最常见的恰好是第三种：`tl.arange` 和形参都是 `i32`。所以用户写 `p + a + b`，哪怕三者 shape 都一样，通常也不会合并。

`a_ptrs` 有两条不满足：偏移是 `i32` 运行时值；两个 `addptr` 之间还隔着一个 `tt.broadcast`，不是直接嵌套。**模式认的是 IR 的精确形状**，隔一个 op 就对不上。

不合并也没有损失：[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)会逐个 `addptr` 推过去，照样得出整行是连续的。

### 4. `Combine` 的其他 pattern

| pattern | 匹配 | 改写成 | 意义 |
|---|---|---|---|
| `CombineDotAddIPattern`<br/>`CombineDotAddFPattern`<br/>`CombineDotScaledAddFPattern` | `add(dot(a, b, zeros), c)`，且 `dot` 的结果只有这一个使用者 | `dot(a, b, c)` | 把加法折进累加器：`tl.dot(a, b) + c` 变得和 `tl.dot(a, b, c)` 一样，累加器直接初始化为 `c` |
| `CombineSelectMaskedLoadPattern` | `select(cond, load(ptr, splat(cond), other), other2)`，`cond` 是同一个**标量** | `load(ptr, splat(cond), other2)` | 省掉一次 `select` |
| `CombineBroadcastMulReducePattern` | `reduce(mul(broadcast(a), broadcast(b)), axis)` | `dot(a, b)` | 认出用广播、乘、求和写成的矩阵乘（有形状条件） |
| `CombineReshapeReducePatterns` | 变成一维的 `reshape`，后面只接 `reduce` 或 `histogram` | 给 `reshape` 加上 `allow_reorder` | 求和不在乎元素的先后，允许乱序就能少搬数据 |
| `RankedReduceDescriptorLoads` | `reshape(descriptor_load)`，只去掉前面长度为 1 的维 | 让 load 直接产出降维后的类型，去掉 `reshape` | 整理 TMA 路径 |

Table: Combine.cpp 的 pattern

第二条不包括逐元素的 mask：`tl.where(mask, tl.load(p, mask), x)` 里 `mask` 是张量，匹配不上，要自己写成 `tl.load(p, mask, other=x)`。

它们有一个共同点：**用户有多种写法，编译器收拢成一种形状**。`tl.dot(a, b) + c` 和 `tl.dot(a, b, c)` 对用户是两种写法，对后面选 Tensor Core 指令的 pass（[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)）只应该是一种。这就是[《编译器的骨架》](/compiler-skeleton-ir-ssa-and-passes.html)说的 canonicalization。

### 5. 广播推迟到运算之后

`ReorderBroadcast` 把 `f(broadcast(x))` 换成 `broadcast(f(x))`，减少的是**计算量**。例子是 `tl.exp(tl.broadcast_to(x[:, None], (128, 128)))`，`x` 有 128 个元素：

![广播推迟到 exp 之后](/img/in-post/triton-compiler-frontend-python-ast-to-ttir-reorder-broadcast.svg)

同一行的 128 个值都一样，算一次就够。它只处理逐元素的 op，并且所有操作数都来自 `broadcast`（源的 shape 相同）或 `splat`。

matmul 的 mask 用不着它：前端本来就先比较、再广播（[第六章第 3 节](#34-mask-与写回)），两次比较各 128 个元素。如果写成 `tl.broadcast_to(offs_m[:, None], (128, 128)) < M`，直译出来要比较 16384 个元素，这时才轮到这个 pass 把比较挪回广播之前。

## 八、本文小结

1. `@triton.jit` 不执行函数：`JITFunction` 保存源码文本、参数的 `constexpr` 标注和依赖哈希；`kernel[grid](...)` 走 `__getitem__` → `run`，直接调用报错。
2. 调用时 binder 对每个实参算 `(type_str, spec_key)`：张量按 dtype 和地址是否 16 字节对齐，整数按范围（`i32` / `i64`）和是否 16 的倍数，**等于 1 的整数变成 `constexpr`**，浮点与布尔不特化，`constexpr` 参数按值。这组结果加上编译选项，就是内存缓存的 key，决定了编译几个版本。
3. `ASTSource` = 函数 + 签名（`constexpr` 不成为形参）+ 常量表 + 属性表（`tt.divisibility = 16`）。它不含实参的值，编译器只知道「是 `i32`、是 16 的倍数」。
4. `CodeGenerator` 是 `ast.NodeVisitor`，每个节点的「值」是 `tl.tensor`（IR 值的句柄）、`constexpr`（编译期 Python 值）或普通 Python 对象。`lscope` 把变量名指向当前的 SSA 值，赋值只改这个字典。
5. 运算符按操作数的 Triton 类型在编译期分派：指针 + 整数 → `tt.addptr`，整数 → `arith.addi`，浮点 → `arith.addf`。分派之前先做类型提升和广播，隐式广播的规则与 NumPy 相同。内建函数在编译期执行，生成 IR。
6. `constexpr` 之间用 Python 算完；遇到张量，或者赋给没有标注的变量，就变成 `arith.constant`。用作 `if` 的条件时只翻译一支，`static_range` 在 Python 这一层展开。
7. `for` → `scf.for`：空跑一遍循环体找出携带变量，再真正翻译一遍；携带变量的类型不能变。`if` → `scf.if`：之前已有、在任一支改过的变量，以及两支都新定义的变量，成为它的结果；有 `return` 时改用 `cf`。`while` → `scf.while`。子函数按参数类型实例化为独立的 `tt.func`，随后内联。
8. TTIR 用 MLIR 内建的 `tensor` 类型（元素可以是 `!tt.ptr`），只定义 MLIR 没有的 op（指针、访存、`dot`、带 Region 的 `reduce` / `scan`、程序坐标），算术借 `arith` / `math`，控制流借 `scf`。
9. `make_ttir` 有八个 pass：内联 →（compute capability < 9.0 时）描述符改指针 → canonicalize → `Combine` → 广播重排 → CSE → 删死函数 → 循环展开。本例从 198 个 op 整理到 60 个。`addptr` 链只有在直接嵌套、偏移是 i64 或常量时才合并，`a_ptrs` 的两个 `addptr` 都保留着。

TTIR 里有两样东西留给后面用：形参上的 `tt.divisibility = 16`，和化简之后只剩 `0、1、…、31` 的列偏移。[《AxisInfo》](/triton-compiler-ttir-analysis-axisinfo.html)从它们出发，算出每个指针张量连续多长、对齐到多少，编译器再据此决定一条 load 取多宽。

## 九、自测

1. 同一个 `matmul_kernel`，依次用以下实参调用，每次 `M, N, K` 都是 16 的倍数，其余参数不变：(a) `stride_ak = 1`；(b) `stride_ak = 2`；(c) `stride_ak = 32`；(d) `stride_ak = 1` 但 `a` 的 `data_ptr` 不是 16 的倍数。一共编译几次？

   <details markdown="1"><summary>答案</summary>
   四次。(a) `stride_ak → ("constexpr", 1)`；(b) `("i32", "")`；(c) `("i32", "D")`；(d) `stride_ak` 与 (a) 相同但 `a_ptr → ("*bf16", "")` 而不是 `"D"`。四组 specialization 两两不同，各编译一次。把 `stride_ak` 放进 `do_not_specialize` 可以让 (a)(b)(c) 合并（都变成 `("i32", None)`，等于 1 也不再特化），只剩 (d) 因为 `a_ptr` 单独一份，共两次；代价是 K 方向的连续性对编译器不可见。
   </details>

2. 下面的 kernel 片段能不能编译？如果不能，报什么样的错、为什么？

   ```python title="自测：循环里改 acc 的 dtype"
   acc = tl.zeros((BLOCK,), dtype=tl.float32)
   for i in range(n):
       acc = acc.to(tl.float16)
   ```

   <details markdown="1"><summary>答案</summary>
   不能。`_find_carries` 空跑循环体后发现 `acc` 变了（是携带变量），`_verify_loop_carried_variable` 比较循环前的值（`tensor<BLOCKxf32>`）和循环后的值（`tensor<BLOCKxf16>`），类型不同，报错（Loop-carried variable acc has initial type … but is re-assigned to … in loop）。原因是 `scf.for` 的 iter_arg 是一个 block 参数，类型固定；每轮迭代的 `acc` 必须是同一类型的值。
   </details>

3. `x_ptr + 2 * offs` 和 `2 * offs + x_ptr` 生成的 TTIR 有区别吗？`offs` 是 `tensor<1024xi32>`，`x_ptr` 是 `!tt.ptr<f32>`。

   <details markdown="1"><summary>答案</summary>
   没有区别。前者：`x_ptr.__add__(2*offs)` → `semantic.add(ptr, int)` → `tt.addptr`。后者：`(2*offs).__add__(x_ptr)` → `semantic.add(int, ptr)`，`add` 里检测到 `other` 是指针而 `input` 不是，交换两者，仍生成 `tt.addptr(x_ptr_splat, 2*offs)`。两种写法都先把标量 `x_ptr` `tt.splat` 成 `tensor<1024x!tt.ptr<f32>>`，`2 * offs` 是 `arith.muli %offs, %c2`（`2` 物化为 `arith.constant dense<2> : tensor<1024xi32>`，或先标量常量再 splat，经 canonicalize 后相同）。
   </details>

4. 用户写了 `out = tl.dot(a, b) + bias`，`bias` 是 `[BLOCK_M, BLOCK_N]` 的 f32 张量。经过 `make_ttir` 之后 IR 里有几个 `tt.dot`、几个 `arith.addf`？如果 `bias` 是 `[1, BLOCK_N]` 需要广播呢？

   <details markdown="1"><summary>答案</summary>
   第一种：一个 `tt.dot`、零个 `arith.addf`——`CombineDotAddFPattern` 匹配 `addf(dot(a, b, zeros), bias)`（`tl.dot(a, b)` 的累加器默认是 `arith.constant dense<0.0>`），改写成 `dot(a, b, bias)`。第二种：前端为 `bias` 生成 `tt.broadcast` 到 `[BLOCK_M, BLOCK_N]`，然后 `addf`；`CombineDotAddFPattern` 匹配的是 `addf` 的另一个操作数是任意值，`broadcast(bias)` 也满足，所以同样折叠成 `dot(a, b, broadcast(bias))`，仍是一个 `dot`、零个 `addf`；`broadcast` 保留（`ReorderBroadcast` 不会动它，因为它现在是 `dot` 的操作数而不是逐元素 op 的操作数）。
   </details>

5. 为什么 Triton 要求全局变量必须是 `constexpr` 才能在 kernel 里引用，而模块（`tl`）和其他 `@triton.jit` 函数可以直接引用？三者在 `cache_key` 里各是怎么处理的？

   <details markdown="1"><summary>答案</summary>
   编译产物按 `cache_key` 缓存，任何影响生成代码的输入都必须进 key。`constexpr` 全局变量的值会被烧进 IR，所以 `DependenciesFinder` 把它的值记进 `used_global_vals` 并混入 hash，且每次 `run` 检查值未变；普通全局变量的值同样会影响代码，但它可变、又不在 key 里，允许引用会导致缓存返回按旧值编译的 kernel——所以直接禁止（`TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1` 可以关掉检查，但不承诺长期支持）。模块引用只是命名空间，不影响代码，不进 key。`@triton.jit` 函数的引用进 key：`DependenciesFinder` 递归取被调函数的 `cache_key`（源码哈希），改了子函数源码主 kernel 的 key 就变。
   </details>

6. `BLOCK_K` 是 `constexpr` 参数，值 32。kernel 里先写 `HALF = BLOCK_K // 2`，再写 `tl.arange(0, HALF)`，会怎样？怎样改？

   <details markdown="1"><summary>答案</summary>
   报错 `arange's arguments must be of type tl.constexpr`。`BLOCK_K // 2` 由 Python 算成 16，但赋值给没有标注的 `HALF` 时，`visit_Assign` 调 `to_tensor`，它变成了 `arith.constant 16 : i32`，成了 IR 里的一个值；`tl.arange` 要用它决定张量的 shape，而 shape 必须是编译期常量。两种改法：写成 `HALF: tl.constexpr = BLOCK_K // 2`，或者直接写 `tl.arange(0, BLOCK_K // 2)`。
   </details>

[^q0]: 分两条路。**`constexpr` 的值**：binder 对标注了 `tl.constexpr` 的参数直接产出 `("constexpr", 值)`，`_pack_args` 把它放进 `ASTSource.constants`（按参数位置索引），`ast_to_ttir` 用 `constexpr_type(value)` 把它作为参数的类型交给 `CodeGenerator`——在函数体里引用 `BLOCK_M` 得到的是 Python 整数 128，参与运算时在 Python 层折叠，与张量运算时物化为 `arith.constant`，作为 shape 时直接进入 `tensor<128x…>` 类型。**16 的倍数**：`native_specialize_impl`（`specialize.cc`）对整数实参检查 `(val & 15) == 0`、对张量检查 `(data_ptr & 15) == 0`，命中则 `spec_key = "D"`；`_pack_args` 经 `BaseBackend.parse_attr` 把 `"D"` 变成 `[["tt.divisibility", 16]]` 放进 `ASTSource.attrs`；`ASTFunction.deserialize` 把它挂成对应形参的属性 `%M: i32 {tt.divisibility = 16 : i32}`。另有一条：等于 1 的整数被 binder 直接提升为 `("constexpr", 1)`，走第一条路。两条路的结果都进入特化 key，所以不同的对齐 / 常量组合编译成不同的 kernel。详见[第四章](#四调用时特化缓存与-astsource)与[第五章](#五翻译codegenerator-怎样把-ast-变成-ir)。

[^q1]: 因为分派发生在编译期、依据是操作数的 Triton 类型，而 Triton 把「指针加整数」定义为一个专门的 op。`visit_BinOp` 把 `+` 变成 `lhs.__add__(rhs, _semantic)`，落到 `semantic.add`：它先做类型检查与广播（标量指针被 `tt.splat` 成指针张量），然后看 `input` 的标量类型——是指针就 `builder.create_addptr`，是浮点就 `create_fadd`，是整数才 `create_add`（`arith.addi`）。`tt.addptr` 保留了三样 `arith.addi` 会丢掉的信息：操作数是指针（元素类型 bf16，偏移的单位是元素而非字节）、这是地址算术（AxisInfo 对它有专门的传递规则，`Combine` 在偏移是 i64 或常量时能把 `addptr(addptr(p, a), b)` 合成 `addptr(p, a + b)`）、结果仍是可以 `tt.load` 的指针类型。翻译成 `arith.addi` 意味着指针退化成整数，这些分析都做不了。详见[第五章第 3 节](#3-表达式一个--怎么变成-ttaddptr)。

