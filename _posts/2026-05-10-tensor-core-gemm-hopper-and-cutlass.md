---
layout: post
series: gpu-kernel-engineering
date: 2026-05-10 12:00:00
title: "GPU Kernel 工程（09）：Tensor Core GEMM（下）——Hopper 与 CUTLASS"
subtitle: "Tensor Core GEMM, Part 2: Hopper and CUTLASS"
tags: [CUDA, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.14.0、CUTLASS v4.7.1 发布于本文日期之后。

[《Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM》](/tensor-core-gemm-from-mma-to-bf16-gemm.html)在 A100 上写出了一个完整的 BF16 GEMM。要让 Tensor Core 一直有活干，得做四件事：把数据搬进共享内存，错开 bank 摆好，用 `ldmatrix` 装成 fragment，再发 `mma`。每一件都由 256 个线程自己动手，共享内存的带宽已经快用满了。

上篇留下两个问题。H100 的 Tensor Core 每周期算的又多了一倍，共享内存却没有变快，这套写法还跟得上吗？那个 kernel 里的 128、64、32、3 都是写死的，换一种形状、换一种精度，难道要重写一遍？

这一篇走主线的后一半：**手写的每一步，谁来代劳。** 前半讲 Hopper 的硬件接手了搬运和装载，后半讲 CUTLASS 把其余的决定变成参数，最后看 PyTorch 和 vLLM 各走哪条路。核心问题是：

> **上篇的写法原样搬到 H100 上，会卡在哪里？[^q0]**

> **TMA、`wgmma` 和 warp 分工，各自接手了手写 kernel 的哪一步？[^q1]**

> **CUTLASS 的一串模板参数，对应手写 kernel 里的哪些数字？什么时候值得自己用它拼一个？[^q2]**

## 一、总览

### 1. 本篇的主线

第二章算账：上篇的写法放到 H100 上，发射的空位和共享内存带宽都不够。第三到第五章是 Hopper 的三项改动，搬数据、读数据、分工，各解决一个。第六章讲这些指令的代价：它们只属于一代硬件。第七章讲 CuTe 怎样用一个统一的写法表示「谁拿哪个数」，第八章用它读懂 CUTLASS 的 GEMM。第九章看框架怎么选。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先看 Ampere 的写法差在哪，再看 Hopper 的硬件和 CUTLASS 各接手哪些步骤，最后看框架怎么选
flowchart TB
    C2["<b>Ampere 的写法为什么跟不上（第二章）</b><br/>• 两条 mma 之间只剩 3 个空位<br/>• 共享内存要 192 B/周期，只有 128"]
    subgraph HW["硬件接手：Hopper（第三到六章）"]
        direction TB
        C3["<b>TMA：一条指令搬一整段（第三章）</b><br/>• tensor map 描述要搬什么<br/>• mbarrier 通知搬完了"]
        C4["<b>wgmma：直接读共享内存（第四章）</b><br/>• 4 个 warp 一条指令<br/>• 发出去不用等"]
        C5["<b>分工：有的只搬，有的只算（第五章）</b><br/>• 两组屏障来回通知<br/>• 寄存器让给算的一方"]
        C6["<b>只属于一代的指令（第六章）</b><br/>• sm_90a<br/>• Blackwell 又换了一套"]
        C3 -->|"数据已经摆好，不必再装进寄存器"| C4
        C4 -->|"搬和算都不占线程了，重新分工"| C5
        C5 -->|"代价是换一代就要重写"| C6
    end
    subgraph LIB["库接手：CUTLASS（第七、八章）"]
        direction TB
        C7["<b>CuTe：谁拿哪个数（第七章）</b><br/>• 坐标乘 stride 得到位置<br/>• 切块与交错"]
        C8["<b>CUTLASS：决定变成参数（第八章）</b><br/>• 分层，对照手写 kernel<br/>• 读 vLLM 的两个实例"]
        C7 -->|"所有层共用这套写法"| C8
    end
    C9["<b>PyTorch 与 vLLM 怎样用（第九章）</b><br/>• 普通 GEMM 走 cuBLAS、cuBLASLt<br/>• 它们没有的组合才自己拼"]
    C2 -->|"哪一步不够，就换掉哪一步"| C3
    C6 -->|"不想每代重写，就交给库"| C7
    C8 -->|"框架走哪条路"| C9
    classDef lb fill:#fdecea,stroke:#c62828
    classDef hw fill:#e3f2fd,stroke:#1565c0
    classDef lib fill:#e8f5e9,stroke:#2e7d32
    classDef use fill:#fff3e0,stroke:#b45309
    class C2 lb
    class C3,C4,C5,C6 hw
    class C7,C8 lib
    class C9 use
```

**说明**：

- **为什么跟不上**：Tensor Core 每周期算的翻倍，共享内存还是每周期 128 字节（[第二章](#二ampere-的写法为什么跟不上-h100)）。
- **TMA**：一个线程发一条指令，专门的硬件把一整段搬进共享内存，顺便算地址、补 0、做 swizzle（[第三章](#三tma一条指令搬一整段)）。
- **wgmma**：4 个 warp 合发一条矩阵乘，操作数直接从共享内存读，不经过线程的寄存器（[第四章](#四wgmma直接从共享内存读)）。
- **分工**：一组 warp 只管搬，另外的只管算，用两组屏障互相通知（[第五章](#五分工有的线程只搬有的只算)）。
- **只属于一代的指令**：`wgmma` 只有 Hopper 有，编译目标要写 `sm_90a`；Blackwell 又换了一套（[第六章](#六只属于一代的指令)）。
- **CuTe**：fragment、tile、warp 的划分，都写成一个 Layout，用同样的办法组合（[第七章](#七cute用一个-layout-表示谁拿哪个数)）。
- **CUTLASS**：tile 多大、几段、怎么分工都是模板参数，kernel 由它拼出来（[第八章](#八cutlass把每个决定变成参数)）。
- **框架**：看 dtype 和有没有要融合的运算，决定走 cuBLAS、cuBLASLt 还是自己拼（[第九章](#九pytorch-与-vllm-怎样用-tensor-core)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | Ampere 的写法为什么跟不上 H100 | 两笔账<br/>三条数据流对照 |
| 三 | TMA：一条指令搬一整段 | tensor map、mbarrier |
| 四 | wgmma：直接从共享内存读 | 形状与 descriptor<br/>异步<br/>带宽重算 |
| 五 | 分工：有的线程只搬，有的只算 | 两组屏障、时序、伪代码<br/>寄存器再分配<br/>两种调度 |
| 六 | 只属于一代的指令 | `sm_90a` 与 `f` 后缀<br/>Blackwell |
| 七 | CuTe：用一个 Layout 表示谁拿哪个数 | 坐标到偏移<br/>fragment 写成 Layout<br/>切块与交错 |
| 八 | CUTLASS：把每个决定变成参数 | 2.x 与 3.x、分层<br/>vLLM 的 Hopper 与 Ampere 实例 |
| 九 | PyTorch 与 vLLM 怎样用 Tensor Core | `torch.matmul` 走哪条路<br/>vLLM 为什么自己拼 |
| 十 | 本文小结 | 执行全貌、两篇合起来、要点与速查表 |
| 十一 | 自测 | 6 道题 |

Table: 本文的章节安排

### 2. 数字与版本

第二到第六章的指令只能在 H100（`sm_90`）上跑，这里讲语义和结构，不给完整 kernel。带宽和周期数是按公开规格推算的，会写明；没有本文实测。指令的语义以 PTX ISA 9.5 为准。

源码用 CUTLASS v4.7.1、vLLM v0.35.0、PyTorch v2.14.0，vLLM v0.35.0 编译时用的正是 CUTLASS v4.7.1。CuTe 小程序在 CPU 上编译运行过，正文里的输出是真实输出。

**warpgroup** 指 4 个连续的 warp，128 个线程，Hopper 的矩阵指令以它为单位。**段**和上篇一样，指沿 $$K$$ 一次处理的那一块。

## 二、Ampere 的写法为什么跟不上 H100

### 1. 两笔账

| 每个 SM | A100 | H100 |
|---|---:|---:|
| Tensor Core，每周期 BF16 乘加 | 1024 | 2048 |
| 共享内存，每周期 | 128 字节 | 128 字节 |

Table: A100 与 H100 每个 SM 的算力和共享内存带宽（H100 的共享内存带宽来自 [Luo 等人的微基准](https://arxiv.org/abs/2402.13499)，测得约 128 B/周期）

算的翻倍，供的不变。把上篇的 kernel 原样搬过来，两处会不够。

**发射的空位。** 一条 `m16n8k16` 在 H100 上只占 4 个周期，两条之间只剩 3 个空位。上篇的编译结果是每条 `mma` 配 2.2 条别的指令，勉强放得下，稍有波动就会断供。

**共享内存带宽。** 一个 warp 管 64×32，每走 16 个 $$k$$ 装 3 KiB，做 16 条 `mma`，在 H100 上是 64 个周期。4 个调度器一起，64 个周期要读 12 KiB：

| warp tile | 每 16 个 k 读 | A100 需要 | H100 需要 |
|---|---:|---:|---:|
| 64×32 | 3 KiB | 96 B/周期 | **192 B/周期** |
| 64×64 | 4 KiB | 64 B/周期 | **128 B/周期** |

Table: 喂满 Tensor Core 需要的共享内存读带宽（推算，上限 128 B/周期）

64×32 差得远，64×64 也要把带宽全部用来读，搬数据进来的写还没算。

### 2. 三条数据流放在一起

出路是减少从共享内存读的次数，并把杂活从线程手里拿走。从 FP32 到 Ampere 再到 Hopper，数据经过的地方越来越少：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：三种 GEMM 的数据流：CUDA Core、Ampere 的 mma、Hopper 的 TMA 加 wgmma
flowchart LR
    subgraph cc["CUDA Core"]
        direction TB
        g1["显存"] -- "cp.async<br/>每线程 16 字节" --> s1["<b>共享内存</b>"]
        s1 -- "普通读<br/>放哪里随意" --> r1["<b>寄存器</b><br/>a[8]、b[8]"]
        r1 -- "64 条 FFMA" --> acc1["<b>累加器</b><br/>属于一个线程"]
    end
    subgraph amp["Ampere"]
        direction TB
        g2["显存"] -- "cp.async<br/>每线程 16 字节" --> s2["<b>共享内存</b><br/>自己做 swizzle"]
        s2 -- "ldmatrix<br/>位置由硬件规定" --> r2["<b>寄存器</b><br/>fragment"]
        r2 -- "mma<br/>一个 warp 一条" --> acc2["<b>累加器</b><br/>属于一个 warp"]
    end
    subgraph hop["Hopper"]
        direction TB
        g3["显存"] -- "TMA<br/>一个线程一条，搬一整段" --> s3["<b>共享内存</b><br/>硬件做 swizzle"]
        s3 -- "wgmma<br/>直接读共享内存" --> acc3["<b>累加器</b><br/>属于 4 个 warp"]
    end
    cc ~~~ amp ~~~ hop
    classDef mem fill:#fde2e2,stroke:#c0392b
    classDef smem fill:#fdf1d6,stroke:#b9770e
    classDef reg fill:#dff5e1,stroke:#1e8449
    classDef acc fill:#dde9f7,stroke:#2e6da4
    class g1,g2,g3 mem
    class s1,s2,s3 smem
    class r1,r2 reg
    class acc1,acc2,acc3 acc
```

到了 Hopper，A 和 B 不再经过寄存器，寄存器里只剩累加器。上篇的每件活换了人干：

| 上篇线程自己做的 | Hopper 上谁做 | 在哪讲 |
|---|---|---|
| 256 个线程各算地址、各发 `cp.async` | 1 个线程发一条 TMA | [第三章](#三tma一条指令搬一整段) |
| 存的时候算 swizzle，读的时候再算一次 | TMA 和 `wgmma` 各自按声明的模式做 | [第三章](#三tma一条指令搬一整段)、[第四章](#四wgmma直接从共享内存读) |
| `ldmatrix` 装成 fragment | 不需要了 | [第四章](#四wgmma直接从共享内存读) |
| 每个 warp 又搬又算，每段一起等齐 | 一组只搬，其余只算 | [第五章](#五分工有的线程只搬有的只算) |

Table: 手写 kernel 的每一步，在 Hopper 上由谁接手

## 三、TMA：一条指令搬一整段

### 1. tensor map：先说清要搬什么

`cp.async` 一次 16 字节。A 的一段 128×64 个 BF16 是 16 KiB，要 1024 条，每个线程都要算自己那几条的地址。

Hopper 有一块专门搬数据的硬件，叫 **TMA**（Tensor Memory Accelerator）。一个线程发一条指令，它搬完整段：

```text title="一条 TMA 指令"
cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes
    [共享内存地址], [tensor_map, {x, y}], [mbarrier];
```

它怎么知道一段多大、一行多长？host 端先用 `cuTensorMapEncodeTiled` 填一个 128 字节的对象，叫 **tensor map**，作为参数传给 kernel。里面写着：

- 矩阵在显存的哪里，多大，行距多少，什么类型；
- 一次搬多大一块，比如 128×64；
- 摆进共享内存时用哪种 swizzle，有 32、64、128 字节三种；
- 超出矩阵的部分填什么，一般是 0。

指令里的 `{x, y}` 是这一块在矩阵里的位置。算地址、处理边界、swizzle，上篇 `load_tile` 和 `swz` 里的代码，加上[形状不整除时](/gemm-from-naive-to-tiled.html#八v6形状不是整数倍)的那些判断，都由硬件做了。

`shared::cluster` 里的 **cluster** 是几个 block 组成的一组，它们能互相读写共享内存，TMA 还能把一份数据同时送给组里的几个 block。第八章会看到怎么用它少读显存。

### 2. mbarrier：怎么知道搬完了

发指令的线程不等，等数据的线程又没有发过指令，`wait_group` 用不上。它们之间靠 **mbarrier** 通知。

mbarrier 是放在共享内存里的一个 8 字节的计数器，记着两件事：**还差几个线程没到，还差几个字节没到**。两个都归零，它就翻转一位，叫 **phase**，然后自动恢复计数，等下一轮。等的线程只看这一位。

一段包括 A 和 W 各 16 KiB，一个屏障从头到尾是这样：

| 发生了什么 | 还差几个线程 | 还差几个字节 | phase |
|---|---:|---:|---:|
| 开始 | 1 | 0 | 0 |
| 发指令的线程登记：我到了，后面还有 32768 字节 | 0 | 32768 | 0 |
| TMA 写完 A | 0 | 16384 | 0 |
| TMA 写完 W，两个都归零 | 1（恢复） | 0 | **1** |
| 等的线程看到 phase 翻了 | 1 | 0 | 1 |

Table: 一个 mbarrier 在一轮里的变化

**说明**：

- 登记用 `mbarrier.arrive.expect_tx`，要在发 TMA 之前做。字节数写少了会提前放行，写多了就一直等下去。
- 等的线程用 `mbarrier.try_wait.parity`，只问「这一轮翻了没有」，不关心是谁搬的、分几次搬的。

### 3. 和 Ampere 比省了什么

搬同样的 32 KiB，Ampere 是 256 个线程各发 8 条 `cp.async`，各算 8 个地址；Hopper 是 1 个线程发 2 条。

省下的有两样：发射的空位，以及每个线程用来存地址和行距的寄存器。带宽没有省，搬的字节数一样。

## 四、wgmma：直接从共享内存读

### 1. 一条指令 4 个 warp

`wgmma` 的形状是 `m64nNk16`，$$N$$ 是 8 的倍数，最大 256。一个 warpgroup 的 128 个线程合起来执行一条。最大的 `m64n256k16` 有 262144 次乘加，是 `m16n8k16` 的 128 倍，一个 SM 要算 128 个周期。

$$B$$ 必须在共享内存里，$$A$$ 可以在共享内存，也可以在寄存器。指令里不给数据，给的是一个 64 位的 **descriptor**，写着起始地址、行距和 swizzle 模式：

```text title="一条 wgmma（示意）"
wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16
    {d0, d1, …, d63},          // 每个线程 64 个 FP32 累加器：64×128 ÷ 128 线程
    desc_a, desc_b,            // 两个 descriptor，指向共享内存
    …;                         // 要不要清零、取负、转置
```

swizzle 模式要和 TMA 写入时一致，硬件就能按原来的顺序取数。于是 `ldmatrix`、fragment 的摆放、算两遍的 `swz`，都不用了。

累加器还在寄存器里，每个线程拿哪几个仍有公开规定。所以上篇的 fragment 没有白学，写回、softmax 都要用到。

![Hopper kernel 里的几个对象：tensor map、两段数据、屏障、descriptor 与累加器](/img/in-post/tensor-core-gemm-hopper-and-cutlass-objects.svg)

**说明**：

- **tensor map** 是 kernel 参数，整个 kernel 不变；换搬哪一块，只换指令里的坐标。
- **full、empty** 是每段一对的屏障，下一章讲怎么用。图上段 1 的 A 到了，W 还没到，所以还差 16384 字节。
- **descriptor** 是一个寄存器里的数，每条 `wgmma` 按当前这一段的地址现算。

### 2. 发出去不用等

一条 `wgmma` 要算几十到上百个周期。它是异步的，发出去立刻返回，和 `cp.async` 用同一套办法管理：

| 指令 | 作用 |
|---|---|
| `wgmma.mma_async` | 发一条，立刻返回 |
| `wgmma.commit_group` | 把前面发出的归成一组 |
| `wgmma.wait_group N` | 等到没完成的组不超过 N 个 |
| `wgmma.fence` | 动累加器寄存器之前后要加，保证读写的先后 |

Table: wgmma 的四条配套指令

等的时间可以拿来做别的：看下一段到了没有，或者处理上一块的写回。

> [!NOTE] fence 管不到共享内存
> `wgmma.fence` 只保证**寄存器**的先后。共享内存里的矩阵如果是普通写指令写进去的，`wgmma` 读之前还要一条 `fence.proxy.async`：异步的硬件走另一条通路去读，不保证看得到线程刚写的值。TMA 写的不需要，等 mbarrier 就够了。

### 3. 共享内存够不够了

一条 `m64n128k16` 读 $$A$$ 的 64×16 和 $$B$$ 的 128×16，一共 6 KiB，算 64 个周期：

| 一条指令 | 读 | 周期 | 需要 |
|---|---:|---:|---:|
| 4 个 warp 各管 64×32，用 `mma`（上篇） | 12 KiB | 64 | 192 B/周期 |
| `m64n128k16` | 6 KiB | 64 | 96 B/周期 |
| `m64n256k16` | 10 KiB | 128 | 80 B/周期 |

Table: 从共享内存读的带宽，按每个数只读一次推算（H100，上限 128 B/周期）

降下来的原因和前几篇一样：**一次读进来的数，给更多的输出用**。原来每个 warp 各读一份 $$B$$，现在 4 个 warp 共用一份。硬件内部怎么分发没有公开，表里假设每个数只读一次。

写要另算。一段 128×128×64 要写进 32 KiB，算这一段是 512 个周期，合 64 B/周期。tile 做到 256×128，写就降到 48。这是大矩阵上常用 256×128 的一个原因。

## 五、分工：有的线程只搬，有的只算

### 1. 两组屏障来回通知

上篇的每个 warp 又搬又算，每一段都要停下来等齐。现在搬只要一个线程，算只要发 `wgmma`，可以分开。CUTLASS 把这种结构叫 **warp specialization**：

- **搬的一方**（producer），一个 warpgroup，实际只有 1 个线程干活：等某一段空出来，登记字节数，发 TMA。
- **算的一方**（consumer），一到两个 warpgroup：等某一段到齐，发 `wgmma`，算完说一声「这段空了」。

共享内存还是分成几段轮着用。每段配两个屏障：`full[s]` 说「到齐了」，`empty[s]` 说「用完了」。取 2 段画出来：

![warp specialization 的时序：producer 发 TMA，consumer 做 wgmma](/img/in-post/tensor-core-gemm-hopper-and-cutlass-warp-specialization-timeline.svg)

图里的 stage 就是段的位置，t0、t1、t2 是沿 $$K$$ 的第几段，圈里的数字对应下面的步骤：

1. producer 登记 `full[0]`，发 TMA 搬第 0 段；
2. 同样搬第 1 段；
3. 第 2 段要用第 0 块地方，它还没空，producer 等 `empty[0]`；
4. 第 0 段到齐，`full[0]` 翻转；
5. consumer 对第 0 段发 `wgmma`，提交成一组；
6. 第 1 段到齐，`full[1]` 翻转；
7. consumer 对第 1 段发 `wgmma`，提交，再 `wait_group 1`：第 0 段的那组算完了；
8. consumer 通知 `empty[0]`；
9. `empty[0]` 翻转，producer 醒来；
10. producer 搬第 2 段，覆盖第 0 块。

{% include anim.html name="tensor-core-gemm-hopper-and-cutlass-warp-spec-steps" title="producer 与 consumer 围着 2 段共享内存的 10 个事件的逐步演示" %}

> [!NOTE] Java 经验参照：有界环形队列
> 结构上就是 `ArrayBlockingQueue`：定长数组轮流用，生产者等「不满」，消费者等「不空」。对不上的有三处。
>
> 一是没有锁，靠 phase 翻转表示「这一轮满了 / 空了」。二是 `full` 除了等生产者到场，还要等 TMA 写完，Java 里「放进去」和「数据到了」是同一件事。三是消费者拿到一段后并不取走，要等异步的 `wgmma` 读完才能释放，所以每轮释放的是**上一段**。

### 2. 伪代码

```text title="分工的主循环（伪代码）"
// 每段两个屏障：full[s]、empty[s]，phase 都从 0 开始
if (我是 producer) {
  setmaxnreg.dec 40                            // 让出寄存器
  if (我是那一个线程) {
    p = 1                                      // 从 1 等起，见说明
    for t in 0 .. T-1:
      s = t % S
      wait(empty[s], p)                        // 等这块地方空出来
      expect_tx(full[s], A 的字节数 + W 的字节数)
      tma(As[s], map_A, 第 t 段, full[s])
      tma(Ws[s], map_W, 第 t 段, full[s])
      if (s == S-1) p ^= 1                     // 绕完一圈，等的 phase 翻过来
  }
} else {
  setmaxnreg.inc 232                           // 多要寄存器放累加器
  p = 0
  for t in 0 .. T-1:
    s = t % S
    wait(full[s], p)                           // 等 TMA 写完
    wgmma(acc, desc(As[s]), desc(Ws[s]))       // 沿 k 发几条
    commit_group
    wait_group 1                               // 留一组在算，上一段的已经完了
    if (t > 0) arrive(empty[(t-1) % S])        // 释放上一段
    if (s == S-1) p ^= 1
  wait_group 0
  arrive(empty[(T-1) % S])                     // 最后一段也要释放
  写回 acc
}
```

两处容易写错：

- **第一圈谁也没说过「空了」。** 屏障的 phase 从 0 开始，consumer 等的是「第 0 轮翻了没有」，所以从 0 等起。producer 从 1 等起，等的是「再前一轮翻了没有」，硬件认为早就翻过，立刻放行。CUTLASS 的 `make_producer_start_state` 也是把起始 phase 设成 1。
- **第 0 轮没有上一段可以释放。** 少了 `t > 0` 这个判断，会提前通知最后一块「空了」，后面 producer 就可能覆盖还没读的数据。

### 3. 寄存器让给算的一方

一个 block 有 1 个 producer 和 2 个 consumer，一共 384 个线程，平均分是每线程 168 个寄存器。producer 用不了几十个，consumer 光累加器就要 128 个，再加别的就紧张了。

`setmaxnreg` 可以在运行时重新分：producer 降到 40，让出来的给 consumer，升到 232。总数不能超过一个 SM 的 65536：

$$
(40 + 232 + 232) \times 128 = 64512
$$

这就是 CUTLASS 在 Hopper 上的默认取值。

### 4. 两个 consumer 怎么配合

![Cooperative 与 Ping-pong 调度下 Tensor Core 的忙闲](/img/in-post/tensor-core-gemm-hopper-and-cutlass-cooperative-vs-pingpong.svg)

图里 mainloop 是沿 $$K$$ 的循环，epi（epilogue）是算完后写回，TC 是 Tensor Core。

- **Cooperative**：两个一起算一个 256×128，各管 128 行，同时开始，同时写回。tile 大，搬得少，但写回时 Tensor Core 空着。
- **Ping-pong**：各算各的 128×128，用一个屏障错开。一个写回的时候，另一个在算，Tensor Core 一直有活。

写回越重，Ping-pong 越划算，比如写回时还要乘量化的 scale。形状很大时，写回占比小，Cooperative 的大 tile 更好。vLLM 的配置里两种都有，第八章会看到。

## 六、只属于一代的指令

### 1. `sm_90a`：编译目标要多一个字母

PTX 一般是向前兼容的：为 `sm_80` 写的，以后各代都能再编译。这有个前提，用到的指令以后还有。`wgmma` 就不是，NVIDIA 只在 Hopper 上提供它。CUDA 12.0 为这类指令加了带 `a` 后缀的目标（architecture-specific）：

| 目标 | 能用什么 | 能跑在哪 |
|---|---|---|
| `sm_90` | Hopper 上以后各代也支持的部分，包括 TMA 的基本拷贝、cluster | SASS 只在 `sm_90`；PTX 可以在以后各代再编译 |
| `sm_90a` | 上面全部，加上 `wgmma`、`setmaxnreg`、在 kernel 里改 tensor map 的 `tensormap.replace` | 只有 `sm_90`，PTX 也不能拿去 Blackwell 再编译 |

Table: sm_90 与 sm_90a 的区别

**说明**：

- `wgmma` 只有 `sm_90a` 有。`setmaxnreg` 和 `tensormap.replace` 在 Blackwell 上还有，但也要用那一代的专属目标（[PTX ISA 的特性表](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)）。
- CUDA 12.9 又加了 `f` 后缀（family-specific），比如 `sm_100f`：只用同一家族共有的指令，在这个家族的几种卡之间通用。
- 源码用宏区分。编 `sm_90a` 时编译器定义 `__CUDA_ARCH_FEAT_SM90_ALL`，CUTLASS 看到它才打开 `CUTLASS_ARCH_MMA_SM90A_ENABLED`。只编了 `sm_90`，用 `wgmma` 的 GEMM 就编不进去。
- vLLM v0.35.0 的 `CMakeLists.txt` 也这样选：Hopper 的 GEMM 只对 `9.0a` 编译；Blackwell 的，CUDA 13 及以上用 `10.0f`，以下分别用 `10.0a`、`10.1a`、`10.3a`。

### 2. Blackwell 又换了一套

Blackwell（`sm_100`）的矩阵指令叫 `tcgen05`。最大的变化是累加器也搬走了，放进 Tensor Core 专用的一块片上存储，叫 **TMEM**（Tensor Memory）。`mma` 由单个线程发起，还可以由两个 block 组成一对一起算。

把四代放在一起，方向很清楚：

| | Volta | Ampere | Hopper | Blackwell |
|---|---|---|---|---|
| 显存 → 共享内存 | 先读进寄存器，再写 | `cp.async`，不经过寄存器 | TMA，1 个线程发 | TMA |
| 共享内存 → Tensor Core | 装进寄存器 | `ldmatrix` 装进寄存器 | `wgmma` 直接读 | `tcgen05` 直接读 |
| 累加器在哪 | 寄存器 | 寄存器 | 寄存器 | TMEM |
| 谁发一条矩阵乘 | 一个 warp | 一个 warp | 4 个 warp | 1 个线程 |
| 发出后等不等 | 等 | 等 | 不等 | 不等 |
| 半精度算力 | 125 TFLOPS | 312 | 989 | 约 2250 |

Table: 四代硬件上，喂 Tensor Core 的每一步由谁做

**线程要做的事一代比一代少，异步的越来越多。** 算力每代涨两三倍，只有搬和算完全重叠，才用得上。每代的算力、带宽和拐点见[《GPU 为什么这样设计》](/gpu-architecture-and-roofline.html#8-四代硬件的-ridge一直在几百)。

代价也很清楚：上篇的 kernel 在 H100 上能跑，但跑不快；为 Hopper 写的，到 Blackwell 连编译都过不了。生产里的 GEMM 每一代都要重写。所以需要一个库，把「算什么」和「这一代怎么算」分开。

## 七、CuTe：用一个 Layout 表示谁拿哪个数

### 1. Layout 是从坐标到位置的函数

手写 kernel 里最容易错的是下标：`row0 + i * 16 + g`、`lane / 8 % 2 * 8`、`swz(row, col)`。它们都在回答同一个问题：**第几个线程的第几个数，是矩阵的哪一格。** CuTe 是 CUTLASS 3.x 的基础库，把这类对应关系统一写成一个 **Layout**，由 shape 和 stride 两部分组成：

$$
\text{位置} = \sum_i \text{坐标}_i \times \text{stride}_i
$$

这和 PyTorch 张量的 `size`、`stride` 是一回事。多出来的有两点：

- **可以嵌套。** shape 的一维本身还能是一个 shape。`((2, 4), 8)` 配 stride `((1, 2), 8)`，坐标 `((1, 3), 2)` 的位置是 $$1 + 3 \times 2 + 2 \times 8 = 23$$。这样「第几个 warp 的第几个线程」就能写在一维里。
- **编译时就算好。** `_128` 是一个类型，不是变量。大部分下标在编译时已经变成常数，运行时没有开销。

### 2. fragment 就是一个 Layout

上篇第三章的 A fragment，在 CUTLASS 里是这样写的：

```cpp title="m16n8k16 的 A fragment（CUTLASS v4.7.1，mma_traits_sm80.hpp）"
using ALayout = Layout<Shape <Shape < _4,_8>,Shape < _2,_2,  _2>>,
                       Stride<Stride<_32,_1>,Stride<_16,_8,_128>>>;
```

前一半是线程，后一半是这个线程手里的第几个数。算出来的位置按 $$m + 16k$$ 理解，也就是 16×16 按列排。

先只看线程。lane 13 是 $$t = 1$$、$$g = 3$$，位置 $$1 \times 32 + 3 \times 1 = 35 = 3 + 16 \times 2$$，行 3、列 2。就是上篇表里 `a0` 的第一个数。

再加上后一半，拿 `a2` 的第二个数：

![一个坐标代入 Layout，得到矩阵里的一格](/img/in-post/tensor-core-gemm-hopper-and-cutlass-cute-lane13.svg)

五个 stride 各有含义：

| 坐标 | stride | 走一步 |
|---|---:|---|
| $$t$$ | 32 | 右移 2 列 |
| $$g$$ | 1 | 下移 1 行 |
| $$v_0$$ | 16 | 右移 1 列：同一个寄存器的第二个数 |
| $$v_1$$ | 8 | 下移 8 行：`a0` 到 `a1` |
| $$v_2$$ | 128 | 右移 8 列：`a0` 到 `a2` |

Table: A fragment 的 Layout 里每个 stride 的含义

上篇的一张图、一张表，变成了一行可以交给编译器、可以和别的 Layout 组合的类型。

### 3. 切块与交错

接着用它复现上篇的划分：128×128 的 $$C$$ 分给 8 个 warp，每个 64×32，再看 warp 3 的 lane 13 拿哪几个数。

```cpp title="cute_demo.cu：用 CuTe 算 warp 3 的 lane 13 负责哪几格"
#include <cstdio>
#include <vector>
#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
using namespace cute;

int main() {
  std::vector<float> buf(128 * 128);
  // !ref c-tensor
  auto C = make_tensor(buf.data(), make_layout(make_shape(_128{}, _128{}), make_stride(_128{}, _1{})));
  print(C.layout()); print("\n");

  // !ref c-tile +1
  auto tile = make_shape(_64{}, _32{});
  auto warp3 = local_tile(C, tile, make_coord(1, 1));
  print(zipped_divide(C.layout(), tile)); print("\n");
  print(warp3.layout()); print("\n");

  // !ref c-part +3
  using Atom = MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>;
  TiledMMA<Atom, Layout<Shape<_1, _1, _1>>> mma;
  auto lane13 = mma.get_slice(13).partition_C(warp3);
  print(lane13.layout()); print("\n");
  for (int r = 0; r < 4; ++r) {
    int off = &lane13(r, 0, 0) - C.data();
    printf("c%d -> C[%d][%d]\n", r, off / 128, off % 128);
  }

  // !ref c-block +1
  TiledMMA<Atom, Layout<Shape<_2, _4, _1>>> mma8;
  auto t109 = mma8.get_slice(3 * 32 + 13).partition_C(C);
  print(t109.layout()); print("\n");
}
```

它只用到头文件，在 CPU 上就能跑：`nvcc -std=c++17 -I cutlass/include cute_demo.cu`。输出：

```text title="cute_demo 的输出（CUTLASS v4.7.1）"
(_128,_128):(_128,_1)
((_64,_32),(_2,_4)):((_128,_1),(_8192,_32))
(_64,_32):(_128,_1)
((_2,_2),_4,_4):((_1,_1024),_2048,_8)
c0 -> C[67][34]
c1 -> C[67][35]
c2 -> C[75][34]
c3 -> C[75][35]
((_2,_2),_4,_4):((_1,_1024),_4096,_32)
```

**说明**：冒号前是 shape，后是 stride。

- 第 1 行：[128×128，按行存](#c-tensor)，下移一行是 128。
- 第 2、3 行：[切成 64×32 的块](#c-tile)。前半是块内的坐标，后半是第几块：下一块在 8192 = 64 行之后，右边一块在 32 列之后。`local_tile` 取出其中一块。
- 第 4 行：[按一条 `mma` 的分布](#c-part)划给 lane 13。`(_2,_2)` 是 4 个累加器，后面两个 `_4` 是 4×4 个小块，下一个小块隔 2048 = 16 行。
- 接着 4 行：第一个小块的 4 个数，和上篇[跟着 lane 13 走一遍](/tensor-core-gemm-from-mma-to-bf16-gemm.html#3-拿-lane-13-走一遍)手算的一样。
- 最后一行：[让 CUTLASS 自己分给 8 个 warp](#c-block)。下一个小块变成隔 4096，也就是 32 行，不再是 16 行。

最后一行说明 CUTLASS 默认的分法和上篇不同：

![连着分与交错分](/img/in-post/tensor-core-gemm-hopper-and-cutlass-cute-partition.svg)

上篇的 warp 3 拿一整块 64×32；`TiledMMA` 把小块轮流发给各个 warp。每个 warp 都是 16 个小块，活一样多，算出来的结果也一样。上篇那种叫**切块**，相邻的归同一个人；这种叫**交错**，隔几个归同一个人。读 CUTLASS 时按切块去猜下标，会对不上。

常用的操作就这几个，读 CUTLASS 的代码时会反复见到：

| 操作 | 得到什么 |
|---|---|
| `make_layout(shape, stride)` | 一个 Layout；不给 stride 时按列存，第一维的 stride 是 1 |
| `make_tensor(ptr, layout)` | Layout 加上起始地址 |
| `local_tile(tensor, tile, coord)` | 切块，取第 `coord` 块 |
| `local_partition(tensor, threads, idx)` | 交错地分给线程，取第 `idx` 个线程的那份 |
| `partition_A`、`partition_B`、`partition_C` | 按 `mma` 的 fragment 分，取这个线程的那份 |
| `partition_S`、`partition_D` | 按一条拷贝指令的源、目标分，取这个线程的那份 |

Table: CuTe 的常用操作

要看一个分布长什么样，不用自己画。`print_latex(MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>{})` 会打出 LaTeX 表格，标出每一格归哪个线程的第几个数。直接打印一个 Layout，标的只是位置编号。

> [!NOTE] 为什么 FlashAttention 也用 CuTe 写
> 一个 attention kernel 里有 Q、K、V、S、P、O 六个矩阵，各有各的 tile、swizzle 和 fragment，P 还要从 C 的分布转成 A 的分布，V 要转置着装。手算每一处下标，换一种 tile 就要全部重算。写成 Layout，改一个类型参数就行。

## 八、CUTLASS：把每个决定变成参数

### 1. 2.x 与 3.x

CUTLASS 是 NVIDIA 开源的 GEMM 模板库。它给的不是编译好的函数，而是一套零件，按参数拼出 kernel。

- **2.x**，Volta 到 Ampere。核心是三层 tile：block、warp、一条指令，再加段数。上篇的 128×128×32、64×32、16×8×16、3 段，都是它的参数。谁拿哪个数由一批专门的类实现，每种类型一套。
- **3.x 起**，围绕 Hopper 重写。谁拿哪个数统一用 CuTe 表示，主循环按 TMA、`wgmma` 和分工来组织。现在的 4.x 沿用这套结构，加上了 Blackwell。

2.x 的接口还在，Ampere 上的 kernel 现在也常用它写。

### 2. 分层：和手写 kernel 逐层对照

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：CUTLASS 3.x 的分层与上篇手写 kernel 的对照
flowchart LR
    subgraph cutlass["CUTLASS 3.x"]
        direction TB
        dev["<b>device::GemmUniversalAdapter</b><br/>检查参数、申请临时空间、启动"]
        ker["<b>kernel::GemmUniversal</b><br/>• __global__ 函数体<br/>• 算哪个 tile，谁搬谁算"]
        ml["<b>collective::CollectiveMma</b><br/>沿 K 的循环与多段轮转"]
        ep["<b>collective::CollectiveEpilogue</b><br/>写回，顺便做融合的运算"]
        tm["<b>TiledMma</b><br/>一条 mma 铺满整个 tile"]
        tc["<b>TiledCopy</b><br/>一条拷贝铺满整个 tile"]
        cute["<b>CuTe Layout</b><br/>谁拿哪个数"]
        dev --> ker --> ml
        ker --> ep
        ml --> tm
        ml --> tc
        tm & tc & ep --> cute
    end
    subgraph hand["上篇手写的 kernel"]
        direction TB
        h1["host 侧的 bf16_gemm"]
        h2["<b>bf16_gemm_kernel</b><br/>由 blockIdx 算 row0、col0"]
        h3["for t … 等、同步、发下一段"]
        h4["转成 BF16 写回"]
        h5["16 条 mma_16816"]
        h6["load_tile、6 条 ldmatrix_x4"]
        h7["swz、a_row、b_row、g、q"]
        h1 --> h2 --> h3
        h2 --> h4
        h3 --> h5
        h3 --> h6
        h5 & h6 & h4 --> h7
    end
    cutlass ~~~ hand
    classDef c fill:#dde9f7,stroke:#2e6da4
    classDef h fill:#dff5e1,stroke:#1e8449
    class dev,ker,ml,ep,tm,tc,cute c
    class h1,h2,h3,h4,h5,h6,h7 h
```

| CUTLASS 的一层 | 手写 kernel 里的 | 主要参数 |
|---|---|---|
| `GemmUniversalAdapter` | host 侧的函数 | — |
| `GemmUniversal` | `__global__` 函数、`blockIdx` 的换算 | tile 的发放顺序 |
| `CollectiveMma` | 沿 $$K$$ 的循环、三段轮转 | `TileShape`、`ClusterShape`、段数、调度方式 |
| `CollectiveEpilogue` | 转成 BF16 写回 | 融合什么运算 |
| `TiledMma` | 16 条 `mma` | 用哪条指令，几个 warp 怎么排 |
| `TiledCopy` | `load_tile`、`ldmatrix` | 用哪条拷贝指令 |
| CuTe Layout | `swz` 和各种下标 | shape、stride |

Table: CUTLASS 3.x 的每一层对应手写 kernel 的哪一部分

使用时很少逐层去写。`CollectiveBuilder` 按「哪一代、什么类型、多大的 tile、哪种调度」自动选好中间几层。

### 3. 读一个 Hopper 实例：vLLM 的量化 GEMM

vLLM 的 INT8、FP8 矩阵乘就是这样拼的。权重和输入是 8 位，算完要乘上各自的 scale，还原成 BF16。组装的模板在 `csrc/quantization/w8a8/cutlass/c3x/scaled_mm.cuh`：

```cpp title="cutlass_3x_gemm：拼出一个 Hopper kernel（vLLM v0.35.0，节选）"
// csrc/quantization/w8a8/cutlass/c3x/scaled_mm.cuh
struct cutlass_3x_gemm {
  // ...
  // !ref v-epi +5
  using CollectiveEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape,
          ClusterShape, cutlass::epilogue::collective::EpilogueTileAuto,
          ElementAcc, float, ElementC, StrideC, AlignmentCD, ElementD, StrideD,
          AlignmentCD, EpilogueSchedule, EVTCompute>::CollectiveOp;

  static constexpr size_t CEStorageSize =
      sizeof(typename CollectiveEpilogue::SharedStorage);
  // !ref v-stage +1
  using Stages = typename cutlass::gemm::collective::StageCountAutoCarveout<
      static_cast<int>(CEStorageSize)>;

  // clang-format off
  // !ref v-main +8
  using CollectiveMainloop =
      typename cutlass::gemm::collective::CollectiveBuilder<
          cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, 
          ElementAB, cutlass::layout::RowMajor, AlignmentAB, 
          ElementAB, cutlass::layout::ColumnMajor, AlignmentAB, 
          ElementAcc, TileShape, ClusterShape,
          Stages,
          KernelSchedule>::CollectiveOp;
  // clang-format on

  // !ref v-kernel +2
  using KernelType = enable_sm90_or_later<cutlass::gemm::kernel::GemmUniversal<
      cute::Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue,
      cutlass::gemm::PersistentScheduler>>;
```

**说明**：

- [写回](#v-epi)、[主循环](#v-main)各由一个 Builder 生成，再[拼成 kernel](#v-kernel)。没有一行提到 TMA、descriptor 或屏障。
- [段数](#v-stage)不写死：共享内存的上限减去写回要用的，剩下的能放几段就放几段。
- A 按行存，B 按列存，也就是上篇的 $$W$$ 按 $$N \times K$$ 存。
- `PersistentScheduler`：每个 SM 只启动固定几个 block，每个 block 算完一个 tile 接着领下一个，不用反复启动。

真正要选的是四个参数。FP8 的两种配置：

```cpp title="FP8 按形状选配置（vLLM v0.35.0，节选）"
// csrc/quantization/w8a8/cutlass/c3x/scaled_mm_sm90_fp8_dispatch.cuh
struct sm90_fp8_config_default {
  // M in (128, inf)
  // ...
  using KernelSchedule =
      cutlass::gemm::KernelTmaWarpSpecializedPingpongFP8FastAccum;
  using EpilogueSchedule = typename cutlass::epilogue::TmaWarpSpecialized;
  using TileShape = Shape<_128, _128, _128>;
  using ClusterShape = Shape<_2, _1, _1>;
  // ...
struct sm90_fp8_config_M8192_K6144 {
  // M >= 8192, K >= 6144
  // ...
  using KernelSchedule =
      cutlass::gemm::KernelTmaWarpSpecializedCooperativeFP8FastAccum;
  using EpilogueSchedule =
      typename cutlass::epilogue::TmaWarpSpecializedCooperative;
  using TileShape = Shape<_256, _128, _128>;
  using ClusterShape = Shape<_2, _1, _1>;
```

| 参数 | 含义 | 为什么这样取 |
|---|---|---|
| `TileShape` | $$BM \times BN \times BK$$ | FP8 每个数 1 字节，$$BK = 128$$ 和 BF16 的 64 搬得一样多；大形状用 256×128，搬得更少 |
| `ClusterShape` `<2,1,1>` | 沿 $$M$$ 相邻的 2 个 block 一组 | 它们用同一份 $$B$$，TMA 读一次送给两个，$$B$$ 的读取减半 |
| `KernelSchedule` | Ping-pong 或 Cooperative | 一般形状怕写回占时间，用前者；很大时要大 tile，用后者 |
| `EpilogueSchedule` | 写回的方式 | 先写进共享内存，再用一条 TMA 整块写出去 |

Table: 四个模板参数的含义与取值

`FP8FastAccum` 说的是累加的精度。普通的 FP8 模式让 Tensor Core 先累加到一组临时的累加器，每隔几条 `wgmma` 加进主累加器，再清零，误差更小；Fast 省掉这一步，直接累加。

还有融合的运算。vLLM 的 `ScaledEpilogue` 用嵌套的类型写成 `Sm90EVT<乘, ScaleA, Sm90EVT<乘, ScaleB, Accum>>`：累加器先乘 $$B$$ 的 scale，再乘 $$A$$ 的 scale，最后转成 BF16 写出。反量化不用另起一个 kernel。[《量化 GEMM——W4A16、FP8 与 NVFP4》](/quantized-gemm-w4a16-fp8-and-nvfp4.html#六fp8激活也量化)接着讲 scale 有哪几种。

### 4. 读一个 Ampere 实例：三层 tile 直接写出来

同一目录下，A100 用的是 2.x 的写法，和上篇的参数一眼就能对上：

```cpp title="A100 上 INT8 的默认配置（vLLM v0.35.0，节选）"
// csrc/quantization/w8a8/cutlass/scaled_mm_c2x_sm80_dispatch.cuh
struct sm80_config_default {
  // This config is used in 2 cases,
  //  - M in (128, inf)
  //  - M in (64, 128] and N >= 8192
  // Shared Memory required by this Gemm - 81920 bytes
  static_assert(std::is_same<InType, int8_t>());
  using TileShape = typename cutlass::gemm::GemmShape<128, 128, 64>;
  using WarpShape = typename cutlass::gemm::GemmShape<64, 64, 64>;
  using InstructionShape = typename cutlass::gemm::GemmShape<16, 8, 32>;
  using Cutlass2xGemm =
      cutlass_2x_gemm<cutlass::arch::Sm80, enable_sm80_to_sm89, InType, OutType,
                      Epilogue, TileShape, WarpShape, InstructionShape, 5>;
};
```

| | 上篇的 BF16 | 这里的 INT8 |
|---|---|---|
| block | 128×128，每段 32 | 128×128，每段 64，字节数相同 |
| warp | 64×32，8 个 warp | 64×64，4 个 warp |
| 一条指令 | `m16n8k16` | `m16n8k32` |
| 段数 | 3，48 KiB | 5，$$5 \times 256 \times 64 = 81920$$ 字节 |

Table: 上篇的手写参数与 vLLM 在 A100 上的配置

上篇[最后一章](/tensor-core-gemm-from-mma-to-bf16-gemm.html#七离-cublas-还差什么)说最先该改两处，warp tile 加大到 64×64，段数加深到 5。这里正是这样取的。

入口函数按显卡选 kernel，选之前先检查布局：

```cpp title="布局与对齐的检查（vLLM v0.35.0，scaled_mm_entry.cu 节选）"
  STD_TORCH_CHECK(a.stride(1) == 1 && c.stride(1) == 1);  // Row-major
  STD_TORCH_CHECK(b.stride(0) == 1);                      // Column-major
  STD_TORCH_CHECK(c.stride(0) % 16 == 0 &&
                  b.stride(1) % 16 == 0);  // 16 Byte Alignment
```

Hopper 和 Blackwell 走 3.x，Ada、Ampere、Turing 走 2.x。A 按行、B 按列、16 字节对齐，和上篇 kernel 的要求一样，原因也一样。

## 九、PyTorch 与 vLLM 怎样用 Tensor Core

### 1. `torch.matmul` 走哪条路

PyTorch 自己不写 GEMM。`torch.matmul`、`nn.Linear` 最后都到 `addmm_out_cuda_impl`，再交给 cuBLAS 或 cuBLASLt，代码在[《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html#2-比较对象cublas)里读过。用不用得上 Tensor Core，看 dtype；用哪个库，看有没有要融合的运算：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：PyTorch 的矩阵乘怎样分派：先看 dtype 决定用哪种计算单元，再看能不能融合 bias 与激活
flowchart TB
    dt{"输入是什么类型？"}
    bf["<b>BF16、FP16</b><br/>Tensor Core"]
    fp32["<b>FP32（默认）</b><br/>CUDA Core，A100 上限 19.5 TFLOPS"]
    tf32["<b>FP32，且 allow_tf32 = True</b><br/>截成 TF32，走 Tensor Core"]
    q["<b>FP8、INT8</b><br/>• 不走这条路<br/>• FP8 用 torch._scaled_mm<br/>• 或 vLLM 的 kernel"]
    dt --> bf
    dt --> fp32
    dt --> tf32
    dt --> q
    bias{"有能融合的一维 bias 吗？"}
    bf --> bias
    fp32 --> bias
    tf32 --> bias
    lt["<b>cuBLASLt</b><br/>bias、ReLU、GELU 和乘法在一个 kernel 里"]
    cb["<b>cuBLAS</b><br/>激活另起一个 kernel"]
    bias -->|"有"| lt
    bias -->|"没有"| cb
    lt -.->|"失败就退回"| cb
    classDef q fill:#fdf1d6,stroke:#b9770e
    classDef tc fill:#dff5e1,stroke:#1e8449
    classDef cc fill:#fde2e2,stroke:#c0392b
    classDef lib fill:#dde9f7,stroke:#2e6da4
    class dt,bias q
    class bf,tf32 tc
    class fp32 cc
    class lt,cb,q lib
```

**说明**：

- **FP32 默认不用 Tensor Core。** 要用就打开 `torch.backends.cuda.matmul.allow_tf32`，或 `torch.set_float32_matmul_precision("high")`，尾数只剩 10 位。
- **大多数 LLM 的 Linear 没有 bias**，走普通的 cuBLAS。
- **`nn.Linear` 后面接 `nn.GELU` 不会自动合并。** eager 模式下是两个 kernel，要合成一个，得显式调用 `torch._addmm_activation`。
- **形状最好是 64 或 128 的倍数。** 从上篇的 tile 就能看出原因：不整除时，边上的 block 有一部分白算。词表大小常常补到 64 的倍数，这是理由之一。

cuBLASLt 会按形状和对齐挑 kernel。它不开源，但选出来的，大体就是这两篇讲的结构。

### 2. vLLM 为什么自己拼

cuBLAS 覆盖的是标准类型的标准矩阵乘。推理里常常需要别的：

| 需要什么 | vLLM 里的 kernel | cuBLAS 缺什么 |
|---|---|---|
| 8 位矩阵乘，每行、每列各乘一个 scale | `scaled_mm_c3x_sm90.cu` 等 | 把反量化融合进写回 |
| 每 128×128 一个 scale | `scaled_mm_blockwise_sm90_fp8.cu` | 算到一半就要乘 scale |
| 一次算很多个专家，行数各不相同 | `moe/grouped_mm_c3x_sm90.cu` | 一次启动处理一组大小不同的矩阵 |
| 权重 4 位，输入 8 位 | `cutlass_w4a8/` | 这种类型组合 |

Table: vLLM v0.35.0 用 CUTLASS 自己拼的几类 GEMM

头一类 kernel 的主循环用的是 CUTLASS 现成的，vLLM 自己写的只有两样：**写回时融合什么，以及什么形状用哪组参数。** 其余几类要改到主循环，仍然是在 CUTLASS 的零件上改。最难的部分，fragment、swizzle、descriptor、两组屏障，都封装在库里。

所以遇到一个新需求，可以按这个顺序试：

1. cuBLAS、cuBLASLt 有没有，有就用；
2. 只差写回时的几步运算：用 CUTLASS，自己写融合的部分；
3. 主循环也要改，比如每个专家行数不同：在 CUTLASS 的零件上改主循环；
4. 不追求最后一两成性能：用 [Triton](/triton-block-level-programming.html)，fragment 和流水由编译器安排。

## 十、本文小结

### 1. 执行全貌回顾

一个 Hopper block 算一块 $$C$$，搬和算各走各的，靠屏障连起来：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：Hopper GEMM 的一个 block：搬的一方与算的一方围着共享内存轮转
flowchart TB
    subgraph P["搬的一方：1 个 warpgroup，1 个线程干活"]
        direction TB
        P1["等 empty[s]：这块地方空了"]
        P2["登记字节数，发 2 条 TMA（第三章）"]
        P1 --> P2
    end
    SM["<b>共享内存：几段轮流用</b><br/>• 硬件按 swizzle 摆好<br/>• 每段一对屏障"]
    subgraph Q["算的一方：1 到 2 个 warpgroup"]
        direction TB
        Q1["等 full[s]：这一段到齐了"]
        Q2["发 wgmma，直接读共享内存（第四章）"]
        Q3["上一段算完，通知 empty"]
        Q1 --> Q2 --> Q3
    end
    ACC["<b>累加器</b><br/>每线程 128 个 FP32，算完写回"]
    P -->|"TMA 写完，full[s] 翻转"| SM
    SM -->|"descriptor 指过去"| Q
    Q -->|"沿整个 K 累加"| ACC
```

| 对象 | 谁写、何时产生 | 存在哪里 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| tensor map | host 端，启动之前 | kernel 参数，128 字节 | 整个 kernel | 所有线程，实际只有发 TMA 的用 |
| A、W 的一段 | TMA 写入 | 共享内存 | 到 `empty` 翻转，被后面的段覆盖 | 整个 block；cluster 里的 block 也能访问 |
| `full[s]`、`empty[s]` | kernel 开头初始化 | 共享内存，各 8 字节 | 整个 kernel，每轮翻一次 | block 里的线程；TMA 会减 `full` 的字节数 |
| descriptor | consumer 每条 `wgmma` 现算 | 64 位寄存器 | 一条指令 | 4 个 warp 的值必须一样 |
| 累加器 | consumer 开头清零 | 寄存器 | 整个 $$K$$ 循环 | 本线程；一块结果分在 128 个线程里 |

Table: Hopper GEMM 里各对象的产生者、存放位置、寿命与可见范围

### 2. 两篇合起来：怎样让 Tensor Core 一直有活干

两篇回答的是同一个问题：怎样让数据以 Tensor Core 要的样子、赶在它要的时候送到。从头串一遍：

1. **Tensor Core 要的样子是固定的。** 一条 `mma` 把 32 个线程的寄存器合起来当操作数，[每个线程拿哪几个数由硬件规定](/tensor-core-gemm-from-mma-to-bf16-gemm.html#三fragment每个线程拿哪几个数)。
2. **在 Ampere 上，这个样子由线程自己摆。** [`ldmatrix` 按规定装，swizzle 错开 bank](/tensor-core-gemm-from-mma-to-bf16-gemm.html#四ldmatrix从共享内存装成-fragment)。
3. **算快了 16 倍，搬就跟不上。** 每个 block 各读各的要 1.07 毫秒，[靠 L2 让同一行、同一列的 block 共用](/tensor-core-gemm-from-mma-to-bf16-gemm.html#2-l2-把重复的读挡住)，才有可能接近 0.44 毫秒。
4. **于是最紧的变成共享内存。** [64×32 的 warp tile 要用掉它 75% 的带宽，还没算写](/tensor-core-gemm-from-mma-to-bf16-gemm.html#3-共享内存快用满了)。
5. **到了 H100，算力再翻倍，它就不够了。** 同样的写法[要 192 B/周期，只有 128](#1-两笔账)。
6. **硬件接手。** [TMA 搬](#三tma一条指令搬一整段)，[`wgmma` 直接读，4 个 warp 共用一份](#四wgmma直接从共享内存读)，读带宽降到 96 或更低；[线程只剩下发指令和互相通知](#五分工有的线程只搬有的只算)。
7. **代价是每一代都要重写。** 所以[谁拿哪个数写成 Layout](#七cute用一个-layout-表示谁拿哪个数)，[tile、段数、调度写成参数](#八cutlass把每个决定变成参数)，由库去拼。
8. **日常不用自己写。** [普通的走 cuBLAS，它没有的组合才用 CUTLASS 拼](#九pytorch-与-vllm-怎样用-tensor-core)。看得懂上篇的手写版，就知道每个参数在调什么。

### 3. 要点回顾

- **共享内存没有跟着算力变快**：A100 和 H100 都是每 SM 每周期 128 字节。
- **TMA**：搬什么写在 tensor map 里，搬完没有看 mbarrier。省的是指令和寄存器，不是带宽。
- **mbarrier**：还差几个线程、还差几个字节，都归零就翻一位。
- **`wgmma`**：4 个 warp 一条，操作数直接从共享内存读，异步。
- **分工**：`full` 说到齐了，`empty` 说用完了。第一圈 producer 等的 phase 要反过来，第 0 轮没有上一段可以释放。
- **`sm_90a`**：`wgmma` 只在 Hopper 上有，编译目标要带 `a`。
- **CuTe**：坐标乘 stride 求和得到位置。`TiledMMA` 默认是交错分，不是切块。
- **CUTLASS 的参数**：`TileShape`、`ClusterShape`、段数、调度方式，加上写回时融合什么。

### 4. 速查表

| | `wmma` | `mma.sync` | `wgmma` |
|---|---|---|---|
| 哪代 | Volta 起 | Volta 起，Ampere 主力 | 只有 Hopper（`sm_90a`） |
| 谁执行一条 | 一个 warp | 一个 warp | 4 个 warp |
| BF16 形状 | 16×16×16 | `m16n8k16` | `m64nNk16`，N 为 8 到 256 |
| 一条的乘加 | 4096 | 2048 | 最多 262144 |
| 操作数在哪 | 寄存器，分布不公开 | 寄存器，分布有规定 | B 在共享内存；A 在共享内存或寄存器 |
| 等不等 | 等 | 等 | 不等，用 `commit_group`、`wait_group` |

Table: 三种 Tensor Core 接口的对照

| 上篇手写 | Hopper | CUTLASS 参数 |
|---|---|---|
| `BM`、`BN`、`BK` | 一次 TMA 搬多大 | `TileShape` |
| `STAGES` | 几对屏障 | `StageCountAutoCarveout`，自动算 |
| `WARPS_M`、`WARPS_N` | 几个 consumer | `KernelSchedule` |
| `swz` | tensor map 与 descriptor 里的模式 | Builder 选好 |
| 写回那几行 | TMA 写回 | `EpilogueSchedule`、融合的运算 |
| block 的编号顺序 | — | `PersistentScheduler` |

Table: 同一个决定，在手写 kernel、Hopper 与 CUTLASS 里分别写在哪

这两篇里，线程、fragment、swizzle 都是看得见的，要么自己写，要么选参数。[《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)换一种写法：只写一块数据怎么算，这些全部交给编译器。它藏掉了什么，又藏不掉什么，是下一篇的问题。

## 十一、自测

1. 上篇的 kernel（64×32 的 warp tile）在 H100 上，只算共享内存的读，Tensor Core 最多能用到几成？

   <details markdown="1"><summary>答案</summary>

   喂满要 192 B/周期，只有 128，最多三分之二。

   </details>

2. 一段 A、W 各 16 KiB，登记时把 `expect_tx` 写成了 16384，会怎样？

   <details markdown="1"><summary>答案</summary>

   先写完的那 16 KiB 就让计数归零，`full` 提前翻转，consumer 读到还没到齐的另一半。结果是错的，而且时对时错。

   </details>

3. 两组屏障只留 `full`，去掉 `empty` 行不行？

   <details markdown="1"><summary>答案</summary>

   不行。producer 不知道哪一段用完了，会覆盖 `wgmma` 还在读的数据。

   </details>

4. 用 `sm_90` 而不是 `sm_90a` 编译一个 CUTLASS 的 Hopper GEMM，会怎样？

   <details markdown="1"><summary>答案</summary>

   `__CUDA_ARCH_FEAT_SM90_ALL` 没有定义，CUTLASS 不打开 `CUTLASS_ARCH_MMA_SM90A_ENABLED`，用 `wgmma` 的实现编不进去。

   </details>

5. 用第七章的 `ALayout`，算 lane 22 的坐标 $$(v_0, v_1, v_2) = (0, 1, 0)$$ 是矩阵的哪一格。

   <details markdown="1"><summary>答案</summary>

   lane 22 是 $$t = 2$$、$$g = 5$$。$$2 \times 32 + 5 + 8 = 77 = 13 + 16 \times 4$$，行 13、列 4，是 `a1` 的第一个数。

   </details>

6. `ClusterShape` 从 `<2,1,1>` 改成 `<1,2,1>`，少读的是哪个矩阵？

   <details markdown="1"><summary>答案</summary>

   A。沿 $$N$$ 相邻的两个 block 算的是同样的行，用同一份 A，TMA 读一次送给两个。

   </details>

[^q0]: 卡在共享内存和发射。H100 每个 SM 每周期能做 2048 次乘加，是 A100 的两倍，共享内存还是每周期 128 字节。上篇 64×32 的 warp tile 要 192 B/周期才喂得满，最多用到三分之二。一条 `mma` 只占 4 个周期，中间剩 3 个空位，而编译结果每条要配 2.2 条别的指令，也很勉强（[第二章](#二ampere-的写法为什么跟不上-h100)）。
[^q1]: TMA 接手搬运：一个线程发一条，硬件算地址、补 0、做 swizzle，搬完用 mbarrier 通知（[第三章](#三tma一条指令搬一整段)）。`wgmma` 接手装载：直接从共享内存读操作数，不再需要 `ldmatrix` 和 A、B 的 fragment，4 个 warp 共用一份 $$B$$，读带宽从 192 降到 96 B/周期或更低（[第四章](#四wgmma直接从共享内存读)）。分工接手等齐：搬的和算的各自循环，用 `full`、`empty` 两组屏障通知，寄存器也让给算的一方（[第五章](#五分工有的线程只搬有的只算)）。
[^q2]: `TileShape` 是 `BM`、`BN`、`BK`，段数是 `STAGES`，`KernelSchedule` 决定几个 warpgroup 怎么配合，`EpilogueSchedule` 和融合的运算对应写回那几行；`swz` 和下标由 CuTe 的 Layout 代替（[第八章](#八cutlass把每个决定变成参数)）。普通的矩阵乘用 cuBLAS、cuBLASLt。它们没有的组合才值得拼，比如写回时要乘 scale、一次算一组大小不同的矩阵、4 位权重配 8 位输入（[第九章](#2-vllm-为什么自己拼)）。
