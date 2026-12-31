---
layout: post
series: ml-compilers
title: "ML 编译器内部（10）：Triton 编译器（六）——异步硬件路径：TMA、mbarrier 与 warp specialization"
subtitle: "The Triton Compiler VI: Asynchronous Hardware Paths, with TMA, mbarrier and Warp Specialization"
date: 2026-06-16 12:00:00
tags: [Compiler, MLIR, Triton, GPU, CUDA, AI-Infra]
catalog: true
updated: 2026-12-31
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 Triton v3.8.0（2026-08-28）发布于本文日期之后。

[《软件流水》](/triton-compiler-software-pipelining.html)用 `cp.async` 把 matmul 的 K 循环改成了流水，留下三个结论，本文都要用到：

- 一次迭代按时间切成几段，每段叫一个 **stage**：`num_stages = 3` 时，load 在 stage 0，`dot` 在 stage 2；
- **缓冲数等于 stage 差**，2 − 0 = 2 个；
- 循环开始前（**prologue**）先发 2 次 load。

那一版里只有「拷贝」是异步的，其余的事还是线程自己做：128 个线程各发各的 `cp.async`，再用 `ldmatrix` 把操作数读进寄存器，累加器也占着寄存器。Hopper 和 Blackwell 把这些事逐件交给硬件：TMA 搬数据，`wgmma` 和 `tcgen05` 自己去 shared memory 取操作数，Tensor Memory 放累加器。线程剩下的工作只有发指令和等待。

贯穿本文的核心问题是：

> **Hopper 上换成 TMA + `wgmma` 之后，缓冲为什么从 2 个变成 3 个？多出来的 mbarrier 是谁在等谁？[^q0] Blackwell 上打开 warp specialization，哪些 op 分给了哪些 warp，它们怎样握手？[^q1]**

## 一、总览

本文按**交给硬件的先后**组织：先交出 MMA，再交出搬运，再交出累加器；发指令只要一个线程之后，把不同的指令分给不同的 warp；最后看怎样绕开编译器，自己写同一份安排。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：本篇主线：MMA、搬运、累加器依次离开线程，然后把发指令的活分给不同的 warp，最后由人自己写同一份安排
flowchart TB
    subgraph GA["逐件交给硬件：线程只剩发指令和等待（第二至四章）"]
        direction TB
        C2["<b>wgmma：读 shared memory 的异步 MMA（第二章）</b><br/>• 操作数不再进寄存器<br/>• 发出就返回，用 pendings 数还有几条没做完<br/>• MMA 没做完，缓冲不能覆盖：2 个变 3 个"]
        C3["<b>TMA 与 mbarrier（第三章）</b><br/>• 一个线程发一条指令，搬完一整块<br/>• 到达数和字节数都到齐，phase 才完成<br/>• iter_args 从 15 个降到 4 个"]
        C4["<b>tcgen05 与 Tensor Memory（第四章）</b><br/>• MMA 也由一个线程发起<br/>• 累加器离开寄存器，每线程省 128 个"]
        C2 -->|"搬运还要 128 个线程各搬 16 字节"| C3
        C3 -->|"累加器还占着寄存器"| C4
    end
    C5["<b>warp specialization（第五章）</b><br/>• load 2 个 warp，MMA 1 个，收尾 4 个<br/>• 每个缓冲一对 mbarrier：满和空<br/>• Hopper 与 Blackwell 是两套实现"]
    C6["<b>Gluon：同一个循环自己写（第六章）</b><br/>• 每一行对应前面的一个 op<br/>• 跳过全部 layout 与流水 pass"]
    C4 -->|"发指令只要一个线程，<br/>其余 warp 不必跟着等"| C5
    C5 -->|"编译器排得不合适时怎么办"| C6
    classDef ga fill:#e3f2fd,stroke:#1565c0,color:#222;
    classDef other fill:#fff3e0,stroke:#ef6c00,color:#222;
    class C2,C3,C4 ga;
    class C5,C6 other;
```

**说明**：

- **`wgmma`**：只换 MMA 指令，看缓冲为什么多一个（[第二章](#二wgmma读-shared-memory-的异步-mma)）。
- **TMA 与 mbarrier**：再换搬运，mbarrier 的 phase 怎样翻转；核心问题第一问在这里答完（[第三章](#三tma-与-mbarrier)）。
- **`tcgen05` 与 Tensor Memory**：Blackwell 把 MMA 的发起和累加器也接过去（[第四章](#四tcgen05-与-tensor-memory)）。
- **warp specialization**：一个循环切成两个，各由一组 warp 执行；核心问题第二问在这里回答（[第五章](#五warp-specialization)）。
- **Gluon**：layout、缓冲、同步全部由人写，编译器只负责翻译（[第六章](#六gluon同一个循环自己写)）。

例子还是同一个计算：`[128, 128]` 的 bf16 tile，`BLOCK_K = 32`，K = 128，4 次迭代，`num_stages = 3`，`num_warps = 4`。换的是目标：`cuda:90`（Hopper）和 `cuda:100`（Blackwell）。一直跟着 **A 的缓冲 0**：

| 版本 | 缓冲数 | 缓冲 0 依次装谁 | 什么时候能覆盖 |
|---|---|---|---|
| Ampere，`cp.async` | 2 | 迭代 0 → 迭代 2 | 数据读进寄存器之后 |
| Hopper，TMA + `wgmma` | 3 | 迭代 0 → 迭代 3 | MMA 0 做完之后 |
| Blackwell，warp specialization | 3 | 迭代 0 → 迭代 3 | MMA 0 做完，并通知「空了」之后 |

Table: 缓冲 0 在三个版本里装着谁

图里迭代 0、1、2、3 依次用橙、蓝、绿、紫。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | `wgmma` | 操作数留在 shared memory<br/>`#nvmma_shared`<br/>`pendings`<br/>2 个与 3 个缓冲 |
| 三 | TMA 与 mbarrier | 一条指令搬一块<br/>tensor descriptor<br/>一个 mbarrier 的两轮<br/>对着 IR 读<br/>写回也用 TMA |
| 四 | `tcgen05` 与 Tensor Memory | 一个线程发起 MMA<br/>累加器放在哪<br/>三代硬件对照 |
| 五 | warp specialization | 为什么分开<br/>三个区<br/>缓冲 0 走一圈<br/>寄存器怎样让出来<br/>Blackwell 与 Hopper 的实现 |
| 六 | Gluon | 为什么需要<br/>同一个 K 循环<br/>逐行对应<br/>跳过了什么 |
| 七 | 本文小结 |  |
| 八 | 自测 | 5 道题 |

Table: 本文的章节安排

源码：`lib/Dialect/TritonGPU/Transforms/Pipeliner/`（`LowerLoops.cpp`、`WGMMAPipeline.cpp`）、`lib/Dialect/TritonGPU/Transforms/WarpSpecialization/`、`third_party/nvidia/lib/Dialect/NVWS/`、`third_party/nvidia/hopper/lib/Transforms/`、`third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/`、`include/triton/Dialect/TritonNvidiaGPU/IR/TritonNvidiaGPUOps.td`、`python/triton/experimental/gluon/`、`python/tutorials/gluon/`。文中的 IR 是在 Linux CPU 机器上用 Triton v3.8.0 编译得到的，不需要 GPU。

## 二、`wgmma`：读 shared memory 的异步 MMA

### 1. 操作数留在 shared memory

Ampere 的 `mma.sync` 从寄存器取操作数，所以数据到了 shared memory 之后，还要用 `ldmatrix` 读进寄存器，摆成 `#dot_op` layout。Hopper 的 **`wgmma`** 直接从 shared memory 取。名字里的 wg 是 warp group：4 个 warp 一起执行同一条指令。

对应到 IR，`tt.dot` 变成 `ttng.warp_group_dot`：

```mlir title="Hopper 上的 dot"
%acc_28 = ttng.warp_group_dot %a_27, %b_26, %acc_14 {inputPrecision = 0 : i32, isAsync = true}
    : !ttg.memdesc<128x32xbf16, #shared, #smem, mutable> * !ttg.memdesc<32x128xbf16, #shared1, #smem, mutable>
    -> tensor<128x128xf32, #mma>
```

两个操作数的类型是 `memdesc`，不是 `tensor`。跟 Ampere 版相比，少了三样东西：`ttg.local_load`、`#dot_op` 寄存器、`ldmatrix`。这一步改写由[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)里的 `AccelerateMatmul` 完成，看目标是 `cuda:90` 就选 v3 的路径。

累加器仍在寄存器里，layout 还是 `#mma`，参数换成 `versionMajor = 3`、`warpsPerCTA = [4, 1]`、`instrShape = [16, 128, 16]`：4 个 warp 沿 M 排开，每个 warp 16 行，一条指令算 64 × 128 的一块，吃掉 K 方向的 16。

### 2. `#nvmma_shared`：硬件规定的摆法

操作数留在 shared memory，摆法就由硬件规定了。`wgmma` 只认几种 swizzle（为了错开 bank，把地址按行做一次 XOR），宽度是 128、64、32 字节，或者不做。编译器按「一行有多少字节」取能整除的最大一档：

- A 是 `[128, 32]` 的 bf16，一行 32 × 2 = 64 字节，用 64；
- B 是 `[32, 128]`，一行 128 × 2 = 256 字节，超过上限，用 128。

```mlir title="A 和 B 的 shared memory layout"
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
```

TMA 认的也是这几种摆法，所以 TMA 搬进来的数据可以直接喂给 `wgmma`，中间不用重排。指令用一个 64 位的**矩阵描述符**找数据，里面装着地址、stride 和 swizzle 模式，怎样算出来见[《从 TritonGPU 到 LLVM》](/triton-compiler-lowering-tritongpu-to-llvm.html)。

### 3. 发出之后立刻返回

`isAsync = true` 表示这条指令发出去就返回，线程可以接着做别的。在它做完之前，有两样东西不能碰：

- **结果**：累加器的寄存器里还不是最终值；
- **操作数**：两个缓冲还在被读，不能写新数据。

等它做完用 `ttng.warp_group_dot_wait`：

```mlir title="等待 wgmma"
%acc_29:3 = ttng.warp_group_dot_wait %acc_28, %a_27, %b_26 {pendings = 1 : i32}   // 循环体里，紧跟在 dot 后面
%acc_12 = ttng.warp_group_dot_wait %acc_11#0 {pendings = 0 : i32}                 // 循环之后
```

**`pendings` 是等待之后最多还允许几条没做完**，和 `cp.async.wait_group N` 的 N 是同一种数法。循环体里写 1：刚发出的这一条可以继续做，上一条必须做完。循环之后写 0，全部做完才能用累加器。

A、B 两个缓冲也传进 wait，再从它的结果里取出来。这是用 SSA 的数据依赖告诉后面的 pass：这两块内存在 wait 之前还有人在用。

> [!NOTE] 连续两条累加到同一个累加器，为什么不用等
> 第 i+1 条 `wgmma` 要在第 i 条的结果上继续累加，看上去必须先等第 i 条做完。`WGMMAPipeline.cpp` 的注释说明了例外：使用同一组累加器寄存器的 `wgmma`，由硬件保证先后。所以循环体里不必写 `pendings = 0`。

### 4. 为什么多一个缓冲

load 仍在 stage 0，`dot` 仍在 stage 2，按 stage 差算是 2 个缓冲。IR 里却是 3 个：

```mlir title="Hopper 上的缓冲"
%a = ttg.local_alloc : () -> !ttg.memdesc<3x128x32xbf16, #shared, #smem, mutable>
%b = ttg.local_alloc : () -> !ttg.memdesc<3x32x128xbf16, #shared1, #smem, mutable>
```

原因在于缓冲什么时候空出来。Ampere 上，`local_load` 一做完，数据进了寄存器，缓冲就空了。`wgmma` 发出去之后还在读，要到**下一轮**的 wait 才确定做完，多占了一轮：

![wgmma 用 2 个缓冲会冲突，用 3 个缓冲正好错开](/img/in-post/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization-three-buffers.svg)

- 只有 2 个缓冲时，k = 0 发完 MMA 0，紧接着迭代 2 的 load 要写缓冲 0，而 MMA 0 还在读它；
- 有 3 个缓冲时，迭代 2 写缓冲 2。等到 k = 32 的 wait 返回，MMA 0 做完了，缓冲 0 才装迭代 3。

源码里就是一个 +1：

```cpp title="lib/Dialect/TritonGPU/Transforms/Pipeliner/LowerLoops.cpp：lowerLoads"
        if (loadRequiresAdditionalBuffer(&op)) {
          // Allocate additional buffer required by the wgmma pipelining.
          stageDiff += 1;
        }
```

`loadRequiresAdditionalBuffer` 检查这个 load 的数据是不是直接喂给 `warp_group_dot`。A、B 合起来从 32 KB 变成 3 × 16 = 48 KB。

## 三、TMA 与 mbarrier

### 1. 从 512 条指令到 1 条

同一份源码只把目标换成 `cuda:90`，MMA 变了，搬运仍是 `cp.async`：每个线程算自己的地址，搬自己的 16 字节。Hopper 另有一个搬运引擎 **TMA**（Tensor Memory Accelerator），一条指令搬一整块：

![同一块 A，用 cp.async 搬和用 TMA 搬](/img/in-post/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization-cp-async-vs-tma.svg)

A 的一行 64 字节，不超过 swizzle 宽度，所以整块一条指令。B 的一行 256 字节，超过 128，TMA 要求一次搬的行宽不超过 swizzle 宽度，编译器会拆成 2 条，由两个 warp 各发一条。两种情况都不需要线程逐个算地址。

落到 PTX，它是 `cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes`，前面带一个谓词：`elect.sync` 在每个 warp 里选出一个线程，再按 warp 号筛一次，其余线程跳过这一条。名字里的 `mbarrier::complete_tx` 说的是搬完向谁报告，见本章第 3 节。

### 2. tensor descriptor：描述一整个张量

引擎要自己算地址，就得知道张量在显存里长什么样。这些信息放在 **tensor descriptor** 里：基址、形状、stride、每次搬多大一块、在 shared memory 里用哪种 swizzle。它在 host 侧由 `TensorDescriptor.from_tensor(a, [BLOCK_M, BLOCK_K])` 建好，底层是 CUDA 的 `CUtensorMap`，作为参数传给 kernel。

所以要用 TMA，源码得改：参数从指针换成描述符，`load` 的参数从地址换成坐标。

```python title="用 tensor descriptor 的 matmul"
@triton.jit
def matmul_tma_kernel(a_desc, b_desc, c_desc, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      BLOCK_K: tl.constexpr, WARP_SPECIALIZE: tl.constexpr):
    off_m = tl.program_id(0) * BLOCK_M
    off_n = tl.program_id(1) * BLOCK_N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in tl.range(0, K, BLOCK_K, warp_specialize=WARP_SPECIALIZE):
        a = a_desc.load([off_m, k])          # 这一块左上角的坐标
        b = b_desc.load([k, off_n])
        acc = tl.dot(a, b, acc)
    c_desc.store([off_m, off_n], acc.to(tl.bfloat16))
```

块的大小写在描述符里，不写在 `load` 上。TTIR 里它是一个类型：`!tt.tensordesc<128x32xbf16>`。

### 3. 一个 mbarrier 的两轮

一条指令搬一整块，那怎么知道搬完了？`cp.async` 的 commit group 是每个线程自己记账，现在只有一个线程发了指令，其余 127 个线程没有账可查。需要一个大家都能看到的记录，这就是 **mbarrier**。

mbarrier 是 shared memory 里的一个 64 位对象，由硬件维护，里面有三样东西：

- **phase**：正在进行第几轮，只记奇偶，0 和 1 交替；
- **还差几次到达**：这一轮还有几个「我到了」没收到，初始值由 `init_barrier` 指定；
- **还差多少字节**：TMA 还有多少数据没写完。

后两个数都减到 0，这一轮就完成了：phase 翻转，到达数恢复成初始值，可以接着用于下一轮。

等待的一方说的是「等 phase P 完成」。硬件判断的方式是：正在进行的 phase 已经不是 P，就说明 P 完成过了，立刻返回。

跟着缓冲 0 的那个 mbarrier 走两轮，迭代 0 一轮，迭代 3 一轮：

![缓冲 0 的 mbarrier 走过两轮](/img/in-post/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization-mbarrier-two-rounds.svg)

- **init**：`init_barrier %bar, 1`，到达数是 1；
- **expect**：`barrier_expect %bar, 16384`，由一个线程执行，做两件事：登记「这一轮有 16384 字节要来」（A、B 各 8192），同时自己到达一次。到达数归 0，但字节数还差 16384，phase 没有完成；
- **A 写完、B 写完**：TMA 引擎每写完一部分就减掉相应的字节数。A 和 B 谁先写完都可以，图里画的是 A 先；
- **字节数到 0**：phase 0 完成，等 phase 0 的线程这时才返回。

所以那一次「到达」来自执行 `barrier_expect` 的线程，TMA 引擎只报字节数。登记和到达写在同一条指令 `mbarrier.arrive.expect_tx` 里：如果先到达、后登记，中间那一刻两个数都是 0，phase 会提前完成。

第二轮里缓冲 0 装的是迭代 3，等的是 phase 1 完成。同一个 mbarrier 反复使用，靠 phase 区分「迭代 0 的数据到了」和「迭代 3 的数据到了」。

### 4. 对着 IR 读

把上面的 kernel 编到 `cuda:90`，不开 warp specialization，删掉类型和下标运算：

```mlir title="TMA 版本，prologue"
%acc = ttg.local_alloc : () -> !ttg.memdesc<3x1xi64, #shared2, #smem, mutable>               // ① 3 个 mbarrier，每个缓冲一个
ttng.init_barrier %acc_2, 1                                                                  //    另外两个相同
ttng.barrier_expect %acc_2, 16384, %acc_5                                                    // ② 迭代 0：等 16384 字节
ttng.async_tma_copy_global_to_local %a_desc[%off_m_0, %c0_i32] %a_6, %acc_2, %acc_5          // ③ A → 缓冲 0，写完向 %acc_2 报字节数
ttng.async_tma_copy_global_to_local %b_desc[%c0_i32, %off_n_1] %b_7, %acc_2, %acc_5          //    B → 缓冲 0，也报给 %acc_2
ttng.barrier_expect %acc_3, 16384, %acc_8                                                    //    迭代 1 → 缓冲 1、第 2 个 mbarrier
ttng.async_tma_copy_global_to_local %a_desc[%off_m_0, %c32_i32] %a_9, %acc_3, %acc_8
ttng.async_tma_copy_global_to_local %b_desc[%c32_i32, %off_n_1] %b_10, %acc_3, %acc_8
```

```mlir title="TMA 版本，循环体"
%acc_11:4 = scf.for %acc_13 = %c0_i32 to %K step %c32_i32
    iter_args(%acc_14 = %cst, %acc_15 = %c1_i32, %acc_16 = %c-1_i32, %acc_17 = %c0_i32) {    // ④ 4 个 iter_args
  %acc_23 = arith.xori %acc_17, %c1_i32 : i32
  %acc_24 = arith.select %acc_21, %acc_23, %acc_17 : i32                                     // ⑤ 下标回到 0 时，phase 翻转
  ttng.wait_barrier %acc_25, %acc_24                                                         // ⑥ 等迭代 i 的数据
  %acc_28 = ttng.warp_group_dot %a_27, %b_26, %acc_14 {inputPrecision = 0 : i32, isAsync = true}
  %acc_29:3 = ttng.warp_group_dot_wait %acc_28, %a_27, %b_26 {pendings = 1 : i32}            // ⑦ 等 MMA i − 1 做完
  ttng.barrier_expect %acc_33, 16384, %acc_19
  ttng.async_tma_copy_global_to_local %a_desc[%off_m_0, %acc_35] %a_34, %acc_33, %acc_19     // ⑧ 发迭代 i + 2
  ttng.async_tma_copy_global_to_local %b_desc[%acc_35, %off_n_1] %b_36, %acc_33, %acc_19
  scf.yield %acc_29#0, %acc_32, %acc_22, %acc_24
}
```

- ② ③ prologue 仍是 2 次 load。每条 TMA 都带着 mbarrier 作参数，引擎写完数据知道向谁报告。
- ⑥ 等的是谁：**等的一方是要做 MMA 的那 4 个 warp，被等的一方是 TMA 引擎**。等待是一个循环，反复执行 `mbarrier.try_wait`，直到返回真。
- ⑤ 下标依次是 0、1、2、0，phase 依次是 0、0、0、1，和上一节的两轮对得上。
- ⑦ ⑧ 的先后不能反：先确认 MMA i − 1 做完，再覆盖它读过的缓冲。迭代 3 写缓冲 0，靠的就是 k = 32 这一轮的 ⑦。
- 越界的迭代由最后一个参数关掉：`%acc_5`、`%acc_19` 是「这次迭代存在吗」，和 `cp.async` 版的 mask 作用相同。

④ iter_args 从 15 个降到 4 个：累加器、写下标、读下标、phase。少掉的 12 个，要么换了地方记，要么不再需要：

| `cp.async` 版里有的 | 个数 | 现在在哪 |
|---|---|---|
| 指针 | 2 | 描述符加坐标，坐标由循环变量直接算出 |
| commit group 与 wait 的 token | 4 + 2 | mbarrier |
| 缓冲视图、预先读好的半块操作数 | 2 + 2 | `wgmma` 直接读 shared memory，`Prefetch` 不再需要 |

Table: 少掉的 12 个 iter_args 去了哪里

少了 12 个，多了 phase 1 个，15 − 12 + 1 = 4。

### 5. 写回也用 TMA

循环结束之后，结果也整块写出去：

```mlir title="TMA 版本，写回"
%1 = ttg.local_alloc %0 : (tensor<128x128xbf16, #mma>) -> !ttg.memdesc<128x128xbf16, #shared1, #smem>   // 累加器 → shared memory
ttng.fence_async_shared {bCluster = false}
ttng.async_tma_copy_local_to_global %c_desc[%off_m_0, %off_n_1] %1
ttng.async_tma_store_wait {pendings = 0 : i32}
```

- Ampere 版里，累加器要先从 `#mma` 转成 `#blocked`，让每个线程拿到连续的元素，store 才能合并。这里直接按 `#nvmma_shared` 写进 shared memory，其余交给引擎，不用再为线程安排合并访存；
- `fence_async_shared` 保证线程写进 shared memory 的内容，对 TMA 引擎可见之后才发 store。线程和引擎走的是两条不同的访问通路，需要一条 fence 定先后；
- 最后的 wait 等引擎读完 shared memory，这块内存才能释放。

核心问题的第一问到这里答完：3 个缓冲，因为 `wgmma` 要多占一轮；3 个 mbarrier，做 MMA 的 warp 等 TMA 引擎写完 16384 字节。

## 四、`tcgen05` 与 Tensor Memory

同一份 TMA 源码编到 `cuda:100`，变化有两处：MMA 由谁发起，累加器放在哪。

### 1. 一个线程发起 MMA

`wgmma` 还需要 4 个 warp 一起执行，因为累加器分散在 128 个线程的寄存器里。Blackwell 的 **`tcgen05.mma`** 只要一个线程发起，操作数、结果都用地址给出：

```mlir title="Blackwell 上的 MMA"
ttng.tc_gen5_mma %a_40, %b_39, %acc, %true, %true, %acc_41[%true] {is_async}
```

参数依次是 A、B 两个缓冲，累加器，是否累加到原值上，这条指令是否执行，以及一个 mbarrier。**它做完时，由硬件向这个 mbarrier 到达一次。** 没有返回值，累加器在原地更新。

所以「MMA 做完了吗」也改由 mbarrier 回答，`warp_group_dot_wait {pendings = 1}` 不见了，换成：

```mlir title="等待上一条 MMA"
ttng.wait_barrier %acc_27, %acc_28 deps %a_29, %b_30
```

`deps` 列出在此之前不能覆盖的缓冲，和 `wgmma` 的 wait 把 A、B 传进去是同一个用意。

到这里，搬运和 MMA 用的是同一种模式：一个线程提交任务，引擎去做，做完在 mbarrier 上记一笔。

### 2. 累加器放进 Tensor Memory

累加器 `[128, 128]` 的 f32 分给 128 个线程，每个线程 128 个寄存器，占掉一个线程能用的寄存器的一半左右。Blackwell 每个 SM 新增一块 **Tensor Memory**（TMEM），专门放 MMA 的累加器：

![累加器在 Tensor Memory 里占 128 行 × 128 列](/img/in-post/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization-tmem.svg)

```mlir title="累加器在 Tensor Memory 里的分配和读取"
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
%acc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
ttng.tmem_store %cst, %acc, %true                                        // 写 0
...                                                                      // K 循环
%acc_20 = ttng.tmem_load %acc : ... -> tensor<128x128xf32, #linear>      // 循环之后读回寄存器
```

- 分配按列计，行数固定是 128，本例用 128 列；
- 循环期间累加器不占寄存器，只有最后写回时才读出来；
- 读回来的 layout 由 `tcgen05.ld` 指令规定，`#blocked` 和 `#mma` 都表达不了，直接用基向量写成 `#ttg.linear`（见[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)）。

第一条 MMA 的「是否累加到原值上」是 `false`，之后都是 `true`：第一次直接覆盖，不需要累加器里预先是 0。最终 IR 里那条写 0 的 `tmem_store` 还在，它写的内容没有被用到。

> [!NOTE] Blackwell 路径上的 pass
> `AccelerateMatmul` 的 `BlockedToMMAv5` 把 `tt.dot` 改成 `tmem_alloc`、`tc_gen5_mma`、`tmem_load`。之后 `make_ttgir` 里和本章有关的 pass 分三类：
> - 只在 `capability // 10 >= 10` 分支里：`add_optimize_accumulator_init`（把清零换成上面那个标志）、`add_hoist_tmem_alloc`（分配提到循环外，前后各一次）、`add_promote_lhs_to_tmem`、`add_warp_specialize`、`add_optimize_partition_warps`、`add_remove_tmem_tokens`；
> - `capability // 10 >= 9` 就有：`add_tma_lowering`；
> - 所有目标都跑，没有 TMEM 的 op 就什么也不做：`add_optimize_tmem_layouts`、`add_tmem_load_reduce`、`add_interleave_tmem`。

> [!NOTE] num_ctas 大于 1 时的 PlanCTA
> Hopper 起，几个 CTA 可以组成一个 cluster，互相访问 shared memory。`num_ctas > 1` 时，`PlanCTA` 给 `dot`、`reduce` 和 store 决定张量怎样切给几个 CTA，写进 layout 的 CTA 一层。本系列的例子都是 1 个 CTA，它不做改动。

### 3. 三代硬件放在一起

同一个 K 循环，三份编译产物：

| | Ampere，`cp.async` | Hopper，TMA | Blackwell，TMA |
|---|---|---|---|
| 搬运由谁发 | 128 个线程 | 每条 1 个线程 | 每条 1 个线程 |
| 数据到了没有 | commit group，`num = 2` | mbarrier | mbarrier |
| MMA 由谁发 | 每个 warp 发自己的 `mma.sync` | 4 个 warp 一起 | 1 个线程 |
| MMA 做完没有 | 同步，不用问 | `pendings = 1` | mbarrier |
| 操作数从哪读 | 寄存器 | shared memory | shared memory |
| 累加器在哪 | 寄存器 | 寄存器 | Tensor Memory |
| A、B 各几个缓冲 | 2 | 3 | 3 |
| prologue 发几次 load | 2 | 2 | 3 |
| iter_args | 15 | 4 | 9 |

Table: 同一个 K 循环在三代硬件上的安排

Blackwell 的 prologue 多一次 load：等待 MMA 做完被排到了下一个 stage，于是第一条 MMA 也挪进了 prologue，循环体少跑一轮。iter_args 又多了几个，是第二组 mbarrier 的下标和 phase，以及上一条 MMA 用的 mbarrier、phase 和两个缓冲；累加器不再是 iter_arg。

线程手里只剩下发指令和等待，而循环变量、下标、phase 这些记账还是由所有 warp 一起做。

## 五、warp specialization

### 1. 为什么要分开

流水让 load 和 MMA 在**时间**上重叠，但发它们的还是同一组 warp。这组 warp 的指令流里，等数据、发 MMA、等 MMA、发 load 依次出现，卡在任何一处，后面的都跟着等。例如迭代 i 的数据迟迟不到，后面那条 load 也发不出去，即使早就有缓冲空着。

TMA 和 `tcgen05` 都只要一个线程就能发，没有理由让所有 warp 走同一条指令流。**warp specialization** 把循环拆成两个，交给两组 warp：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：同一组 warp 轮流发 load 与 MMA，和分给两组 warp 各跑一个循环的对照
flowchart LR
    subgraph ONE["不分：4 个 warp，一条指令流"]
        direction TB
        A1["等迭代 i 的数据"] --> A2["发 MMA i"] --> A3["等 MMA i − 1 做完"] --> A4["发迭代 i + 2 的 load"]
        A4 -->|"下一轮"| A1
    end
    subgraph TWO["分开：两组 warp，两条指令流"]
        direction LR
        subgraph L["load 的循环，2 个 warp"]
            direction TB
            B1["等缓冲空"] --> B2["发 load"]
            B2 -->|"下一轮"| B1
        end
        subgraph M["MMA 的循环，1 个 warp"]
            direction TB
            D1["等缓冲满"] --> D2["发 MMA"]
            D2 -->|"下一轮"| D1
        end
        B2 -.->|"写完：满"| D1
        D2 -.->|"算完：空"| B1
    end
    ONE ~~~ TWO
```

分开之后，每条指令流只为一件事等待。load 只要有空缓冲就发，不必管 MMA 进行到哪；MMA 只要有满缓冲就发。原来由编译器用 stage 排出来的重叠，现在由硬件的 warp 调度器在运行时完成：谁的条件满足就跑谁。

CUTLASS 在 Hopper 上的手写 kernel 用的就是这种结构，Triton 里写 `tl.range(..., warp_specialize=True)`，由编译器来分。

> [!NOTE] Java 经验参照：这是编译器自动做出来的生产者 / 消费者
> 把一个 for 循环拆成「一组只取数、一组只算」，中间用固定容量的缓冲握手，就是用 `ArrayBlockingQueue(3)` 接起来的生产者 / 消费者：3 个缓冲对应队列容量 3，「满」「空」两组 mbarrier 对应 `notEmpty`、`notFull` 两个条件变量。容量定小了生产者空等，定大了占内存，这里 `num_stages` 调的是同一个旋钮。
> 不同有三处：
> - 线程不是你开的，是编译器从一个循环里切出来的；
> - 队列容量在编译期定死，运行时不会变；
> - 握手不走锁与 park / unpark，走硬件 mbarrier，每次迭代可以做两回。

### 2. 三个区各做什么

把同一份源码以 `cuda:100`、`WARP_SPECIALIZE=True` 编译，得到的结构是：

![warp specialization 的三个区、三个缓冲与两组 mbarrier](/img/in-post/triton-compiler-async-hardware-tma-mbarrier-and-warp-specialization-warp-specialize.svg)

IR 里是一个 `ttg.warp_specialize`，带三个区。给两组 mbarrier 起名 full 和 empty，IR 里分别是 `%b_16` 和 `%b_20`：

```mlir title="ttg.warp_specialize"
ttg.warp_specialize(%b_11, %a, %b, %acc_5, %b_7, %K, %acc_3, %a_desc, ...) attributes {requestedRegisters = array<i32: 24, 24>}
default {                                                                       // 默认区：原来的 4 个 warp
  ttg.warp_yield
}
partition0(%b_16: ..., %a_17: ..., %b_18: ..., %acc_19: ..., ...) num_warps(1) {
  scf.for ... {
    ttng.wait_barrier %b_39, %a_38                                              // ④ 等 full[s]
    ttng.tc_gen5_mma %a_40, %a_41, %acc_42, %arg28, %true_27, %b_43[%true_27] {is_async}   // ⑤ 发 MMA，⑥ 做完到达 empty[s]
  } {tt.warp_specialize}
  ttng.tc_gen5_commit %acc_32                                                   // ⑦ 全部 MMA 做完，到达收尾的 mbarrier
  ttg.warp_return
}
partition1(%b_16: ..., %a_17: ..., %b_18: ..., %acc_19: ..., ...) num_warps(2) {
  scf.for ... {
    ttng.wait_barrier %b_38, %a_37                                              // ① 等 empty[s]
    ttng.barrier_expect %b_41, 16384, %true_27                                  // ② 登记，发 TMA，③ 写完时 full[s] 完成
    ttng.async_tma_copy_global_to_local %a_desc_23[%off_m_24, %acc_32] %a_39, %b_41, %true_27
    ttng.async_tma_copy_global_to_local %b_desc_25[%acc_32, %off_n_26] %a_40, %b_41, %true_27
  } {tt.warp_specialize}
  ttg.warp_return
}
ttng.wait_barrier %acc_4, %c0_i32                                               // ⑧ 默认区继续：等 ⑦
%acc_15 = ttng.tmem_load %acc_6                                                 // ⑨ 读累加器，然后写回
```

- **partition1，2 个 warp，只发 load**：等缓冲空，登记字节数，发两条 TMA；
- **partition0，1 个 warp，只发 MMA**：等缓冲满，发 MMA。`tcgen05.mma` 只要一个线程，一个 warp 就够；
- **默认区，原来的 4 个 warp，做收尾**：循环期间什么都不做，循环之后等 MMA 全部完成，把累加器读回来写出去。

`%b_16`、`%a_17` 那一长串是显式传进分区的参数。两个分区不能直接引用外面的值，因为分区里的 warp 数和外面不同，同一个 layout 在里外的含义不一样。默认区的 warp 数没变，可以直接引用。

### 3. 缓冲 0 走一圈

两组循环都从下标 0 开始，每次加 1，到 3 归零并翻转 phase。初值不同：load 这边等的第一个 phase 是 1，MMA 这边是 0。跟着缓冲 0 走：

| 步骤 | 谁在做 | 等什么 | 结果 |
|---|---|---|---|
| 1 | load 分区，迭代 0 | empty[0] 的 phase 1 | 立刻返回：正在进行的是 phase 0，缓冲一开始就是空的 |
| 2 | TMA 引擎 | | 写入迭代 0 的 16384 字节，full[0] 的 phase 0 完成 |
| 3 | MMA 分区，迭代 0 | full[0] 的 phase 0 | 第 2 步之后返回，发 MMA 0 |
| 4 | MMA 引擎 | | MMA 0 做完，empty[0] 的 phase 0 完成 |
| 5 | load 分区，迭代 3 | empty[0] 的 phase 0 | 第 4 步之后返回，缓冲 0 可以覆盖 |
| 6 | TMA 引擎 | | 写入迭代 3，full[0] 的 phase 1 完成 |
| 7 | MMA 分区，迭代 3 | full[0] 的 phase 1 | 第 6 步之后返回，发 MMA 3 |

Table: 缓冲 0 从装入迭代 0 到装入迭代 3

等待的 phase 依次是 1、0、0、1。第 1 步能立刻返回，用的是第三章那条规则：等「phase 1 完成」，而正在进行的是 phase 0，条件已经满足。这样「一开始全空」不需要特殊处理。

缓冲还是 3 个，和不分开时一样。这里它直接表示 load 最多能领先 MMA 几步。

### 4. 寄存器怎样让出来

多了 3 个 warp，寄存器要重新分。一个 SM 的寄存器文件是固定的，默认每个 warp 分得一样多。而两个分区只有几个下标，默认区却要在收尾时放下整个累加器，每线程 128 个寄存器。

`requestedRegisters = [24, 24]` 表示两个分区每线程各留 24 个。进入分区时，用 `setmaxnreg` 指令把多余的寄存器还回去，再由默认区领走。这条指令以 4 个 warp 为单位，所以 1 + 2 = 3 个 warp 会补一个空的凑成 4 个，整个 kernel 按 4 + 4 = 8 个 warp 启动，256 个线程。

### 5. Blackwell：五个 pass

自动划分由 `add_warp_specialize` 完成，它内部又是一串 pass。中间用到一个概念 **aref**：把一块缓冲和它的「满」「空」状态绑成一个对象，生产者 put，消费者 get，先不管具体用几个 mbarrier。

| pass | 做什么 | 本例里的结果 |
|---|---|---|
| `PartitionScheduling` | 看数据流，给每个 op 标上属于哪个分区 | TMA load 一个，MMA 一个，其余归默认区 |
| `InsertAref` | 值跨分区的地方，换成 aref 的 put / get | A、B 各一个 aref |
| `LowerAref` | 把 aref 变成多份缓冲、mbarrier 和 phase | A、B 合用一组：3 份缓冲，full、empty 各 3 个 |
| `PartitionLoops` | 按分区把一个循环切成几个 | 两个 `scf.for` |
| `OptimizePartitionWarps` | 减少分区的 warp 数，估计寄存器 | 1 个和 2 个 warp，各 24 个寄存器 |

Table: Blackwell 自动划分的主要 pass

`OptimizePartitionWarps` 从 4 个 warp 开始，只要最大的张量还放得下就减半，下限看里面有什么 op：发 TMA load 的至少 2 个，读写 TMEM 的至少 4 个，其余 1 个。这就是本例 2 和 1 的来历。分区里如果有张量计算，warp 数变了之后 layout 也要重新推一遍。

> [!NOTE] 表里省略的几步
> `HoistTmemStore`、`InsertTmemAref` 处理累加器在默认区和 MMA 分区之间的交接，收尾的那个 mbarrier 就来自这里；`LowerWarpGroup` 生成最后的 `ttg.warp_specialize`；切出来的循环再过一遍 `ScheduleLoops`。

### 6. Hopper：另一套实现

Hopper 用的是另一个 pass，`third_party/nvidia/hopper/lib/Transforms/WarpSpecialization.cpp`。它排在软件流水**之前**，做法也不同：

- **条件更窄**：循环标了 `warp_specialize`、`num_stages > 1`、`num_warps` 正好是 4、函数里没有带 `else` 的 `if`，缺一条就不做；
- **MMA 也要切**：`wgmma` 至少要 4 个 warp，默认分成 3 个 warp group，1 组发 load，2 组各算一半 M；切不成再退到 2 组；
- **做完之后关掉软件流水**：把循环的 `num_stages` 设成 0，重叠已经由几组 warp 完成了。

本文的例子在 `cuda:90` 上打开它，会在这个 pass 里报错：

```text title="cuda:90 打开 warp specialization 的报错"
error: 'ttng.async_tma_copy_global_to_local' op descriptor block and tensor must have the same number of elements, but got descriptor block with 4096 elements tensor with 2048 elements
```

对着中间 IR 看，原因是 M 方向被切成了两半：A 的 load 从一次 `[128, 32]` 变成两次 `[64, 32]`，每次 2048 个元素；描述符的类型还是 `[128, 32]`，4096 个。两边对不上，verifier 拦下了。

这只说明这一个配置编译不过。Triton 的单元测试 `test_warp_specialize_tma_matmul` 在 Hopper 上也跑，条件是 A、B 都用 TMA。换一个 kernel 遇到问题时，先看是哪个 pass 报的错，再判断是配置不支持还是写错了。

## 六、Gluon：同一个循环自己写

### 1. 为什么需要

上一章里，编译器给 load 分了 2 个 warp、3 个缓冲。假如测下来发现 load 不是瓶颈，想改成 1 个 warp、2 个缓冲，在 `tl` 里没有地方写。warp 数由 `OptimizePartitionWarps` 定，缓冲数只能通过 `num_stages` 间接影响，layout 更是完全看不到。

规则的 matmul 上，这些自动决定通常够好。attention 里带 causal mask 的 softmax、把专家分组的 MoE、小 batch 的 decode，形状和依赖都不规则，自动决定选得不合适的机会就多了。

**Gluon**（`triton.experimental.gluon`，Triton 3.4 起）是为这种情况准备的：和 Triton 用同一套 Python 前端、编译器后端和运行时，但 **layout、shared memory、同步和硬件指令全部由人来写**。

### 2. 同一个 K 循环

下面是教程里的 Hopper matmul，省去了 tile 大小和累加器 layout 的计算。它也是「TMA 搬，`wgmma` 算」：

```python title="python/tutorials/gluon/05-wgmma.py：blocked_matmul_pipelined_kernel（节选）"
    # Allocate 2 buffers for each A and B.
    a_smem = gl.allocate_shared_memory(dtype, [2] + a_desc.block_type.shape, a_desc.layout)      # ① 缓冲
    b_smem = gl.allocate_shared_memory(dtype, [2] + b_desc.block_type.shape, b_desc.layout)
    index = 0

    mma_layout: gl.constexpr = pick_wgmma_layout(dtype, BLOCK_M, BLOCK_N, num_warps)
    acc = warpgroup_mma_init(gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=mma_layout))  # ② 累加器的 layout

    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())                    # ③ 只有一个 mbarrier
    mbarrier.init(bar, count=1)
    phase = 0

    for k in range(0, K, BLOCK_K):
        a = a_smem.index(index)
        b = b_smem.index(index)

        mbarrier.expect(bar, a_desc.block_type.nbytes + b_desc.block_type.nbytes)                # ④ 登记字节数，发 TMA
        tma.async_load(a_desc, [off_m, k], bar, a)
        tma.async_load(b_desc, [k, off_n], bar, b)
        mbarrier.wait(bar, phase=phase)                                                          # ⑤ 马上等它写完
        phase ^= 1

        acc = warpgroup_mma_wait(num_outstanding=0, deps=(acc, ))                                # ⑥ 等上一条 MMA
        acc = warpgroup_mma(a, b, acc, is_async=True)                                            # ⑦ 发这一条

        index ^= 1                                                                               # ⑧ 换缓冲

    # Wait for the last WGMMA to complete.
    acc = warpgroup_mma_wait(num_outstanding=0, deps=(acc, ))
```

每一行都能在第三章的 IR 里找到对应的 op，差别在于数由谁定：

| Gluon | TTGIR 里的 op | 编译器在第三章选的 | 这里手写的 |
|---|---|---|---|
| ① `allocate_shared_memory` | `ttg.local_alloc` | 3 个缓冲 | 2 个 |
| ② `layout=mma_layout` | `#ttg.nvidia_mma` | `AccelerateMatmul` 决定 | 自己算 |
| ③ `mbarrier.init` | `ttng.init_barrier` | 每个缓冲一个，共 3 个 | 共 1 个 |
| ④ `expect`、`async_load` | `ttng.barrier_expect`、`ttng.async_tma_copy_global_to_local` | 提前 2 个迭代 | 不提前 |
| ⑤ `wait`、`phase ^= 1` | `ttng.wait_barrier` | 每用完 3 个缓冲翻一次 | 每次迭代翻一次 |
| ⑥ `warpgroup_mma_wait` | `ttng.warp_group_dot_wait` | 发完之后等，`pendings = 1` | 发之前等，等到 0 条 |
| ⑦ `warpgroup_mma` | `ttng.warp_group_dot` | `isAsync = true` | `is_async=True` |

Table: Gluon 的写法、对应的 op，以及两边选的数

2 个缓冲在这里够用，因为 load 没有提前：⑤ 之后数据已经到齐，同一时刻只有「上一条 MMA 在读的」和「这一次正在装的」两块。它让 load 和上一条 MMA 重叠，没有让多次 load 彼此重叠。想再提前，就要自己加缓冲、加 mbarrier、写 prologue，也就是编译器在第三章替你做的那些。

> [!NOTE] Gluon 的类型就是 TTGIR 的类型
> - `gl.tensor` 带着 layout，`gl.BlockedLayout(size_per_thread, threads_per_warp, warps_per_cta, order)` 就是 `#ttg.blocked`，`gl.NVMMADistributedLayout` 就是 `#ttg.nvidia_mma`。layout 对不上直接报错，不会悄悄插一次转换；`gl.static_assert` 可以在编译期检查。
> - 有些选择在 `tl` 里没有，例如同一份教程的 `small_mma_kernel` 用 `LHS_IN_REG` 决定 A 从寄存器还是从 shared memory 喂给 `wgmma`。
> - warp specialization 写成 `gl.warp_specialize([(函数, 参数), …], worker_num_warps=[…], worker_num_regs=[…])`，直接生成 `ttg.warp_specialize`，见教程 `08-warp-specialization.py`。
> - 硬件指令按架构分模块：NVIDIA 有 `ampere`、`hopper`、`blackwell`、`rubin`，AMD 有 `cdna3`、`cdna4`、`cdna5`、`gfx1250`、`rdna3`、`rdna4`。

### 3. 它跳过了什么

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：Triton 与 Gluon 的 TTGIR 流水线对照：Gluon 前端直接生成带 layout 的 TTGIR，跳过全部 layout 优化与流水 pass
flowchart LR
    subgraph triton["Triton（tl）"]
        direction TB
        t1["<b>前端</b><br/>• Python AST → TTIR，没有 layout"]
        t2["<b>ConvertTritonToTritonGPU</b><br/>• 给每个张量一个默认 layout"]
        t3["<b>layout 优化</b><br/>• Coalesce、RemoveLayoutConversions<br/>• AccelerateMatmul、OptimizeDotOperands"]
        t4["<b>流水与分区</b><br/>• AssignLatencies、ScheduleLoops、Pipeline<br/>• Prefetch、WarpSpecialization"]
        t5["<b>TritonGPU → LLVM</b>"]
        t1 --> t2 --> t3 --> t4 --> t5
    end
    subgraph gluon["Gluon（gl）"]
        direction TB
        g1["<b>前端</b><br/>• Python AST → 直接生成带 layout 的 TTGIR<br/>• 同一个 CodeGenerator，语义函数不同"]
        g2["<b>少量清理</b><br/>• 推断 gl.AutoLayout 与 CoalescedLayout<br/>• TMALowering、CombineTensorSelectAndIf<br/>• canonicalize、SCCP、CSE"]
        g3["<b>TritonGPU → LLVM</b><br/>• 同一套"]
        g1 --> g2 --> g3
    end
    t5 -.->|"同一个后端"| g3
    classDef skip fill:#f5e6e6,stroke:#b03a2e
    class t2,t3,t4 skip
```

`third_party/nvidia/backend/compiler.py` 的 `add_stages` 里，Gluon 没有 `ttir` 阶段，`ttgir` 阶段走 `gluon_to_ttgir`，不走 `make_ttgir`：

```python title="third_party/nvidia/backend/compiler.py：add_stages"
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options, capability)
            stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options, capability)
        elif language == Language.GLUON:
            stages["ttgir"] = lambda src, metadata: self.gluon_to_ttgir(src, metadata, options, capability)
```

结果是两头复用，中间换人：

- **往上**：Python 前端、类型系统、缓存和运行时，与 Triton 相同；
- **往下**：TTGIR 到 LLVM、PTX 的下降也相同；
- **中间**：[《layout 系统与 Linear Layout》](/triton-compiler-layouts-and-linear-layout.html)、[《layout 优化与 Tensor Core 路径》](/triton-compiler-layout-optimization-and-tensor-cores.html)、[《软件流水》](/triton-compiler-software-pipelining.html)和本文前几章讲的自动 pass，一个都不跑。写的 layout 就是最终的 layout，写的 wait 就是最终的 wait。

代价也在这里：忘了一个 wait 就是数据竞争，编译器不会替你补。Triton 的分工是「人定 tile，编译器定 layout」，Gluon 把后一半也交回给人。

## 七、本文小结

1. `wgmma` 直接读 shared memory，发出就返回。它没做完时缓冲不能覆盖，所以缓冲数是 stage 差 + 1 = 3；`pendings = 1` 允许刚发出的一条继续做。
2. TMA 由一个线程发一条指令，按 tensor descriptor 搬一整块。每个缓冲配一个 mbarrier：执行 `barrier_expect` 的线程到达一次，引擎报字节数，两样都到齐，phase 才完成。同一个 mbarrier 靠 phase 区分轮次。
3. 这样改之后，循环的 iter_args 从 15 个降到 4 个：累加器、两个下标、phase。
4. Blackwell 的 `tcgen05.mma` 也由一个线程发起，做完向 mbarrier 到达一次；累加器放进 Tensor Memory，循环期间不占寄存器。
5. warp specialization 把一个循环切成两个：2 个 warp 只发 load，1 个 warp 只发 MMA，原来的 4 个 warp 做收尾。每个缓冲配「满」「空」两个 mbarrier。Blackwell 和 Hopper 是两套实现，条件不同。
6. Gluon 用同样的 op，layout、缓冲数、同步都由人写，跳过全部 layout 优化和流水 pass，前端和下降与 Triton 共用。

## 八、自测

1. 本文的例子里，把循环体中 `warp_group_dot_wait` 的 `pendings` 从 1 改成 0，会发生什么，缓冲还要 3 个吗？编译器什么时候会生成大于 1 的 `pendings`？

   <details markdown="1"><summary>答案</summary>
   `pendings = 0` 时，每条 MMA 发出之后立刻等它做完，后面的 TMA 要到那时才能发。MMA 和发 load 不再重叠，但缓冲在本轮就空出来，2 个缓冲就够了。

   `pendings` 等于循环体里异步 `dot` 的条数。本例只有 1 条，所以是 1。循环体里有两条 `dot`，或者 A 放在寄存器里、被编译器沿 K 拆成两条时，它可以是 2。
   </details>

2. 有人把 `init_barrier %bar, 1` 写成了 `init_barrier %bar, 2`，其余不变。等 phase 0 完成的线程会怎样？

   <details markdown="1"><summary>答案</summary>
   永远等下去。`barrier_expect` 只带来一次到达，TMA 引擎报的是字节数，不算到达。第一轮里字节数减到 0，到达数还差 1，phase 0 完成不了。
   </details>

3. warp specialization 的例子里，默认区的 4 个 warp 在循环期间什么都不做，这是浪费吗？能不能让它在这段时间里做点事？

   <details markdown="1"><summary>答案</summary>
   执行单元没有浪费：在等待的 warp 不会被调度，不占发射机会。成本是寄存器，而收尾时正好需要它们，放下 `[128, 128]` 的 f32 累加器要每线程 128 个寄存器。

   可以让它不空转：kernel 连续处理多个输出 tile 时，默认区在循环期间做**上一个** tile 的收尾，和这个 tile 的 MMA 重叠。代价是累加器也要两份。教程 `08-warp-specialization.py` 的 matmul 就是这样写的。
   </details>

4. 在 Gluon 里写 `x = a_smem.load(layout_A)`、`y = b_smem.load(layout_B)`、`z = x + y`，两个 layout 不同，会发生什么？应该怎么写？

   <details markdown="1"><summary>答案</summary>
   前端在处理 `x + y` 时就报错：`Layout mismatch in broadcast`。Triton 在这种地方会插入 `convert_layout`，Gluon 不插，因为一次转换可能要经过 shared memory，代价应该由写的人决定。

   要么一开始就用同一个 layout 读，要么显式写 `y = gl.convert_layout(y, layout_A)`。例外是 `gl.AutoLayout`：标成 auto 的张量，由 `ResolveAutoEncodings` 从使用者反推。
   </details>

5. 第六章的 Gluon 循环只有一个 mbarrier。如果把 load 提前一个迭代发出，仍然只用一个 mbarrier，会出什么问题？

   <details markdown="1"><summary>答案</summary>
   提前之后，同一时刻有两批数据在路上，而一个 mbarrier 同时只能记一轮。迭代 i 的字节还没到齐，迭代 i + 1 的 `expect` 又把 16384 加进同一轮，到达数也对不上，等待的线程分不清到的是哪一批。所以每个在路上的缓冲都要有自己的 mbarrier，编译器的版本是 3 个缓冲配 3 个。
   </details>

[^q0]: 缓冲变成 **3 个**，因为 `wgmma` 直接读 shared memory，而且发出就返回。循环体里 `warp_group_dot_wait {pendings = 1}` 放过刚发出的那条，它读的缓冲要到下一轮的 wait 才空出来，比 `mma.sync` 多占一轮，`LowerLoops` 因此在 stage 差上加 1。mbarrier 每个缓冲一个：**等的一方是要做 MMA 的 warp group，被等的一方是 TMA 引擎**。一个线程执行 `barrier_expect %bar, 16384`，登记 A、B 共 16384 字节并到达一次；引擎写数据时把字节数减掉；到达数和字节数都归零，phase 完成，`wait_barrier` 返回。缓冲重复使用时，同一个 mbarrier 用 phase 的奇偶区分是第几轮。见[第二章](#二wgmma读-shared-memory-的异步-mma)与[第三章](#三tma-与-mbarrier)。

[^q1]: 分成三个区。**partition1，2 个 warp**，只发 load：等 empty[s]，`barrier_expect`，发两条 TMA，写完时 full[s] 完成。**partition0，1 个 warp**，只发 MMA：等 full[s]，发 `tcgen05.mma`，做完时到达 empty[s]，循环之后 `tc_gen5_commit` 通知收尾。**默认区，原来的 4 个 warp**，循环期间不做事，之后等这个通知，用 `tmem_load` 读累加器并写回。3 个缓冲各有「满」「空」两个 mbarrier，靠 phase 区分轮次。两个分区每线程只留 24 个寄存器，其余让给默认区。见[第五章](#五warp-specialization)。
