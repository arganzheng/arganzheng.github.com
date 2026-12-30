---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（01）：GPU 为什么这样设计——硬件结构与 Roofline"
subtitle: "Why GPUs Look the Way They Do: Architecture and the Roofline Model"
tags: [CUDA, Triton, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-23
---

这个系列要回答的问题是：**一个 kernel 为什么快、为什么慢，以及如何把它写到接近硬件极限**。要谈"极限"，先得知道极限在哪里。所以本篇不写、也不运行任何完整的 kernel，只做一件事：把一块 GPU 拆开，看清它由什么组成、硬件如何把工作切成 warp 和 block 放到 SM 上、每个部分能以多快的速度搬数据和做乘加，然后把这些数字装进一个足够简单、又足够有用的模型——Roofline——用它回答：

> **在一块给定的 GPU 上，一段计算理论上最快能多快？[^q0]**

有了这个答案，后面每一篇的工作就有了明确的目标：elementwise kernel 的目标是把 HBM 带宽吃满；GEMM 的目标是把 Tensor Core 吃满；attention 的目标是先搞清楚自己属于哪一类。没有这个答案，"把 kernel 优化了 3 倍"是一句没有意义的话——3 倍之后可能仍然离屋顶差 10 倍，也可能已经无路可走。

## 一、总览

本文从芯片往上讲，先结构、后模型：GPU 为吞吐把晶体管花在了哪里（第二章），硬件怎样把工作切成 warp 和 block 放到 SM 上（第三章），SM 内部怎样执行这些 warp（第四章），执行单元的数据从哪几级存储来（第五章）；有了算力和带宽两组数字，用 Roofline 判定一个 kernel 受哪一边限制（第六章）。后三章往外看：这些数字随硬件代际怎样变（第七章），用哪些工具观察（第八章），哪些慢不归 kernel 管（第九章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从晶体管预算到 SM、warp 与存储层次，再用 Roofline 判定瓶颈
flowchart TB
    subgraph HW["硬件结构：从晶体管到存储（第二到五章）"]
        direction TB
        C2["<b>两种设计目标（第二章）</b><br/>• CPU 与 GPU 的晶体管预算<br/>• 零开销的 warp 切换<br/>• 一个 SM 的组成"]
        C3["<b>硬件怎么组织工作（第三章）</b><br/>• warp：32 个 lane 同一条指令（SIMT）<br/>• block：整块分派到一个 SM<br/>• 硬件层级与编程模型名字的对应"]
        C4["<b>SM 内部怎样执行（第四章）</b><br/>• 分歧的分支串行<br/>• 靠 warp 切换隐藏延迟<br/>• 4 个 warp 调度器与驻留上限<br/>• Tensor Core 与 CUDA Core"]
        C5["<b>内存层次（第五章）</b><br/>• 寄存器、shared、L2、HBM 的容量、带宽与延迟<br/>• 每一级给谁用<br/>• shared memory 怎样分配、怎样交换数据<br/>• 容量决定分块尺寸"]
        C2 -->|"执行单元有了，工作怎样分到 SM 上"| C3
        C3 -->|"warp 落到 SM 以后怎样执行"| C4
        C4 -->|"执行单元的操作数从哪里来"| C5
    end
    C6["<b>Roofline 模型（第六章）</b><br/>• 算术强度<br/>• 两条屋顶与 ridge point<br/>• GEMM 什么时候 compute-bound<br/>• 离屋顶多远：两个利用率"]
    subgraph OUT["往外看：代际、工具与边界（第七到九章）"]
        direction TB
        C7["<b>硬件代际（第七章）</b><br/>• Volta、Ampere、Hopper、Blackwell<br/>• ridge 右移，搬运越来越异步"]
        C8["<b>工具链地图（第八章）</b><br/>• nvcc、PTX 与 SASS<br/>• nsys、ncu、compute-sanitizer"]
        C9["<b>系统层与 kernel 层的边界（第九章）</b><br/>• 时间线上的间隙与色块<br/>• 一张诊断决策图"]
        C7 -->|"一个 kernel 落在哪，用工具看"| C8
        C8 -->|"慢在 kernel 之间还是 kernel 里面"| C9
    end
    C5 -->|"算力和带宽两组数字合成一个判定"| C6
    C6 -->|"屋顶的数字随代际变化"| C7
    classDef hw fill:#e3f2fd,stroke:#1565c0
    classDef model fill:#fff3e0,stroke:#b45309
    classDef out fill:#e8f5e9,stroke:#2e7d32
    class C2,C3,C4,C5 hw
    class C6 model
    class C7,C8,C9 out
```

**说明**：

- **两种设计目标**：CPU 把面积花在缩短单线程等待上，GPU 把面积换成执行单元和寄存器，靠大量线程把延迟藏起来；一个 SM 分 4 个 partition，各有调度器、寄存器和执行单元（[第二章](#二两种设计目标延迟与吞吐)）。
- **硬件怎么组织工作**：硬件只认两种批量，warp 是 32 个 lane 同一条指令，block 是整块分派到一个 SM 的单位；本章末尾给出硬件层级与 grid、block、thread 的对应（[第三章](#三硬件怎么组织工作warpblock-与-sm)）。
- **SM 内部怎样执行**：分歧的两条路径串行；一个 warp 等内存时调度器切到另一个就绪 warp，不做乱序执行；一个 SM 能驻留多少 warp 取几项上限里最紧的那项；Tensor Core 与 CUDA Core 由同一个调度器发射（[第四章](#四smwarp-与-simt-的硬件实现)）。
- **内存层次**：寄存器、shared、L2、HBM 各在哪、多大、多快，分别给 lane、block、整卡用；这些容量数字决定后面 kernel 的分块尺寸（[第五章](#五内存层次容量带宽延迟)）。
- **Roofline 模型**：算术强度与 ridge point 比，判定 memory-bound 还是 compute-bound；实测后用两个利用率看离屋顶多远（[第六章](#六roofline-模型)）。
- **硬件代际**：四代架构改的是上面各项的数字和指令，ridge 一代代右移（[第七章](#七硬件代际)）。
- **工具链地图**：从源码到机器码再到运行，每个工具挂在这条路径的一站上（[第八章](#八工具链地图)）。
- **系统层与 kernel 层的边界**：时间线上的间隙归系统层，实心色块归 kernel 层；最后用一张决策图从 Roofline 位置走到该查的指标（[第九章](#九系统层与-kernel-层的边界)）。

一个 kernel 跑多快，由两条路径中更慢的那条决定：指令从 launch 一路落到执行单元，数据从 HBM 一级级搬到寄存器。下图把 A100 上这两条路径画在一起，最后交给 Roofline 判定瓶颈：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：一次 kernel launch 在 A100 上的执行路径与数据路径，以及 Roofline 怎样判定瓶颈
flowchart TB
    L["<b>一次 kernel launch</b><br/>提交一批 thread block（grid）"]
    L -->|"按空闲资源分派，block 不迁移（第三章）"| SM["<b>SM：整卡 108 个</b><br/>• 最多驻留 2048 线程 = 64 warp、32 block<br/>• 寄存器与 shared 用量决定实际驻留数（第四章）"]
    SM --> SCH["<b>warp 调度器：每 SM 4 个</b><br/>• 每周期从就绪 warp 里挑一个发一条指令<br/>• 等内存的 warp 被切走，不乱序（第四章）"]
    SCH -->|"FFMA：32 个 lane 各一次 FMA"| CC["<b>CUDA Core</b><br/>FP32 19.5 TFLOPS（第二章）"]
    SCH -->|"mma.sync：整个 warp 一个小矩阵"| TC["<b>Tensor Core</b><br/>BF16 312 TFLOPS（第四章）"]
    HBM["<b>HBM2e：80 GB，2.0 TB/s</b><br/>kernel 输入输出的来源与去处（第五章）"] -->|"所有 SM 的流量都经过"| L2["<b>L2：40 MB，整卡共享</b><br/>拦下多个 block 对同一数据的重复读（第五章）"]
    L2 --> SHM["<b>L1 / shared：每 SM 192 KB</b><br/>block 内复用，整卡带宽约为 HBM 的 10 倍（第五章）"]
    SHM --> REG["<b>寄存器：每 SM 256 KB</b><br/>线程私有，操作数从这里进执行单元（第五章）"]
    REG --> CC
    REG --> TC
    CC --> RF["<b>Roofline</b><br/>$$T = \max(F / P_{peak},\ B / BW)$$<br/>• $$I = F / B$$ 与 ridge 156 比：左边 memory-bound，右边 compute-bound（第六章）"]
    TC --> RF
    HBM -.->|"B：最小 HBM 字节数"| RF
    RF -.->|"两条屋顶都没碰到"| LAT["<b>latency-bound</b><br/>驻留 warp 或在飞的访存太少（第九章）"]
```

- **一次 kernel launch**：交给硬件的是一批 block，不是一条指令流；launch 之间的空隙属于系统层，本系列不讨论（[第三章](#2-block硬件分派到-sm-的单位)、[第九章](#1-时间线上的间隙与色块)）。
- **SM**：block 整块落到一个 SM、不迁移；一个 SM 能同时驻留几个 block，取线程数、block 数、寄存器、shared memory 四个上限里最紧的那个（[「驻留」一节](#4-驻留2048-个线程64-个-warp32-个-block)）。
- **warp 调度器**：32 个线程一组同一条指令（SIMT），分歧的分支串行；一个 warp 等内存时调度器零开销切到另一个就绪 warp（[「延迟隐藏」一节](#2-延迟隐藏靠-warp-切换而不是乱序执行)）；每个 SM 4 个，各管一组固定的 warp（[「每个 SM 为什么是 4 个 warp 调度器」一节](#3-每个-sm-为什么是-4-个-warp-调度器)）。
- **CUDA Core**：NVIDIA 对一个 FP32 标量执行单元的叫法，不是 CPU 意义上的核心，没有自己的取指和调度；一条 FFMA 是 32 个 lane 各做一次标量 FMA；6912 个单元 × 2 FLOP × 1.41 GHz ≈ 19.5 TFLOPS（定义见[「一个 SM 长什么样」一节](#3-一个-sm-长什么样)）。
- **Tensor Core**：与 CUDA Core 并列、由同一个调度器发射，一条 `mma.sync m16n8k16` 是 4096 FLOP，吞吐是 CUDA Core 的 16 倍（[「Tensor Core」一节](#5-tensor-core-在哪里和-cuda-core-是什么关系)）。
- **HBM**：绝大多数 AI kernel 的下界就是把输入从这里读一遍、输出写一遍的时间（[第五章](#五内存层次容量带宽延迟)）。
- **L2**：GPU die 上的片上 SRAM，整卡共享；大 GEMM 之所以能跑到 compute-bound，靠它挡住 block 之间的重复读（[「GEMM 什么时候才真的 compute-bound」一节](#5-gemm-什么时候才真的-compute-bound)）。
- **L1 / shared**：同一块 SRAM，shared 是程序员显式管理的 block 内公共存储，也是数据复用的场所（[「每一级是给谁用的」一节](#2-每一级是给谁用的)）。
- **寄存器**：整卡 27 MiB，与 L2 同量级；每线程用得越多，能驻留的 warp 越少（[「容量数字决定了分块的尺寸」一节](#4-容量数字决定了分块的尺寸)）。
- **Roofline**：一段计算的理论最短时间取算力时间与带宽时间的较大者；A100 BF16 的 ridge 是 156 FLOP/byte（[第六章](#六roofline-模型)）。
- **latency-bound**：点悬在两条屋顶下方，带宽和算力利用率都低，要靠更多 warp、更多在飞的 load 解决（[「一张诊断决策图」一节](#2-一张诊断决策图)）。

[第七章](#七硬件代际)的四代架构改的是图中各框的数字和指令（ridge 一代代右移，搬运越来越异步）；[第八章](#八工具链地图)的工具分别观察图中的不同环节：`-Xptxas -v` 看寄存器与 shared 用量，`ncu` 看单个 kernel 离屋顶多远，`nsys` 看 launch 之间的空隙。

图里各级存储放的东西，最容易混的是「谁分配、谁能看见、活多久」：

| 对象 | 谁分配 | 存在哪里 | 谁能看见 | 活多久 |
|---|---|---|---|---|
| 寄存器里的变量 | 编译器（ptxas）给每个线程分配同样多个，`-Xptxas -v` 打印个数 | SM 的寄存器文件 | 本线程；warp 内其它 lane 只能用 shuffle 读 | block 驻留期间，block 结束才释放 |
| local memory（寄存器溢出） | 编译器在寄存器不够时 spill，SASS 里是 `LDL` / `STL` | 物理上在 HBM，名字里的 local 指作用域 | 本线程 | kernel 执行期间 |
| shared memory 数组 | 程序员用 `__shared__` 声明，block 落到 SM 时划出 | SM 内的 L1 / shared SRAM | 同一个 block 的所有线程 | block 结束才释放 |
| L1 cache 行 | 硬件自动装入 | SM 内，与 shared 共用一块 SRAM | 对程序员透明 | 由硬件替换 |
| L2 cache 行 | 硬件自动装入 | GPU die 上整卡共享的 40 MB SRAM | 对程序员透明，所有 SM 共用 | 由硬件替换，可能跨 kernel 留着——计时前要 flush L2 的原因（[「两个利用率」一节](#6-离屋顶多远两个利用率)） |
| HBM 上的输入输出 tensor | host 调 `cudaMalloc` | HBM（全局内存） | 所有 kernel 的所有线程；host 经 `cudaMemcpy` | 直到 `cudaFree` |

Table: 各级存储里的对象：谁分配、存在哪里、谁能看见、活多久

### 1. 硬件基线与数字约定

本文的硬件基线是 A100 SXM 80GB，随文标注 H100 SXM 80GB 的对应数字。所有算力和带宽数字均为公开**标称值**的近似，实测会因型号、频率和功耗上限而有差异；本系列没有 GPU 实测数据，所有时间都是可推导的理论下界，或者用"通常能达到"的措辞给出的区间。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 两种设计目标：延迟与吞吐 | CPU 与 GPU 的晶体管预算怎么分<br/>零开销上下文切换<br/>一个 SM 长什么样：partition、warp 调度器、CUDA Core |
| 三 | 硬件怎么组织工作 | warp：32 个 lane 一条指令（SIMT），寄存器文件里各占一列<br/>block：分派到 SM 的单位，两级调度<br/>硬件层级与编程模型名字的对应图 |
| 四 | SM、warp 与 SIMT 的硬件实现 | 分歧怎么串行<br/>靠 warp 切换而非乱序执行隐藏延迟<br/>每个 SM 为什么是 4 个 warp 调度器<br/>驻留上限<br/>Tensor Core 与 CUDA Core 的关系 |
| 五 | 内存层次 | 寄存器 / shared / L1 / L2 / HBM 的介质、位置、容量、带宽、延迟<br/>每一级给谁用<br/>shared memory 怎样分配、怎样交换数据<br/>容量决定分块尺寸<br/>用一个 SAXPY kernel 的 15 条 SASS 把前几章的部件串起来 |
| 六 | Roofline 模型 | 算术强度<br/>两条屋顶<br/>ridge point<br/>四个例子<br/>GEMM 何时真的 compute-bound<br/>两个利用率<br/>一个可运行的计算器 |
| 七 | 硬件代际 | Volta / Ampere / Hopper / Blackwell 各自引入了什么 |
| 八 | 工具链地图 | nvcc<br/>PTX / SASS<br/>cuobjdump、nvdisasm<br/>nsys、ncu<br/>compute-sanitizer |
| 九 | 系统层与 kernel 层的边界 | 哪些瓶颈属于系统层<br/>本系列只讨论时间线上的实心色块<br/>一张诊断决策图 |
| 十 | 本文小结 |  |
| 十一 | 自测 | 6 道题 |

Table: 本文的章节安排

本文只在第五章末尾用一个 3 行的 SAXPY kernel 把硬件串一遍，不讲 CUDA 语法。grid、block、thread 这些名字在代码里怎么写、怎么编号，是[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html)的内容；本文只在第三章末尾给出硬件层级与这些名字的对应图，作为两篇之间的桥。

## 二、两种设计目标：延迟与吞吐

### 1. 晶体管预算怎么分

CPU 和 GPU 都由晶体管构成，差别在于同一份晶体管预算花在了什么地方，从两块芯片的版图上就能看出来：

![CPU 与 GPU 芯片版图的对比。左：CPU 几个大核心，每个核心里 ALU 只占一角，其余是分支预测、乱序调度与私有缓存（L1D 32–48 KB、L2 约 1–2 MB），底部是几十 MB 的共享 L3；右：A100 由 108 个小 SM 铺满，每个 SM 是 64 个 FP32 单元 + 4 个 Tensor Core + 256 KB 寄存器 + 192 KB L1/shared，中间一条 40 MB 的 L2，底部接 HBM](/img/in-post/gpu-cpu-vs-gpu-die-layout.svg)

左边一颗 CPU 只有几个核心，每个核心的大部分面积不是算术单元；右边一颗 A100 是 108 个几乎一样的小格子，每个格子里主要是算术单元和寄存器，缓存只有中间那一条。会长成这样，是因为面对"一条指令要等内存"这个共同问题，两种芯片选了两条路：

![同一份晶体管预算，CPU 与 GPU 各花在了哪里](/img/in-post/gpu-architecture-and-roofline-budget-compare.svg)

一颗现代 CPU 核心的大部分面积不是 ALU。它把面积花在**让单条指令流尽快跑完**这件事上：多级分支预测器、几百项的乱序执行（out-of-order，OoO）重排缓冲、寄存器重命名、推测执行、每核心私有的 L1 数据缓存（32–48 KB）和 L2（约 1–2 MB），加上多核共享的几十 MB L3（当前服务器 CPU 的典型值）。ALU 本身——真正做加法和乘法的电路——只占核心面积很小的一部分。这是**延迟优化**的设计：单线程程序里下一条指令依赖上一条指令的结果，唯一的加速办法就是让每条指令的等待时间尽量短，而等待的主要来源是内存，所以缓存越大越好、预测越准越好。

GPU 把这套逻辑翻转过来。它假设手头有**成千上万个彼此独立的线程**可以调度，于是一个线程在等内存时，硬件不去猜它接下来要什么、不去重排它的指令，而是直接切到另一个线程去执行。这样一来：分支预测、OoO、大缓存这些"缩短单线程等待"的电路都可以省掉，省下的面积全部换成 ALU 和寄存器。同样的晶体管预算下，A100 一颗芯片有 6912 个 FP32 计算单元和 108 × 256 KiB = 27 MiB 的寄存器文件——与 40 MB 的 L2 同一量级（一颗服务器 CPU 的寄存器文件只有几十 KB）；每个 SM 的 L1/shared 合计 192 KB，一颗服务器 CPU 单个核心的 L2 都常常比这个大。GPU 的 cache 不是用来"让数据尽量在手边"的，而是用来合并访存、平滑突发流量的，这是**吞吐优化**的设计。

**CPU 用面积换单线程的低延迟，GPU 用面积换总吞吐，并用海量线程把延迟藏起来**。

这个取舍不是免费的。它要求负载本身具备两个性质：有足够多可以并行的独立工作，且这些工作的控制流大体一致。矩阵乘法、elementwise、reduction、卷积、attention 都满足；一个链表遍历或者一个递归下降解析器则完全不满足，放到 GPU 上会比 CPU 慢得多。理解这一点，就理解了为什么本系列后面所有 kernel 的写法都在做同一件事：**把问题重新组织成成千上万个形状相同的小任务**，让硬件有足够的 warp 可以切换。

### 2. 上下文切换零开销

CPU 上的线程切换是操作系统的事：保存几十个寄存器和状态到内存、切换页表、恢复另一个线程的状态，代价是微秒级，所以 CPU 不能靠切线程来掩盖一次 100 ns 的 cache miss。GPU 上的 warp 切换则由硬件调度器每个周期做一次，不搬任何东西。两者并排：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% CPU 线程切换（操作系统，微秒级）与 GPU warp 切换（硬件调度器，零开销）
flowchart TB
    subgraph CPUsw["CPU：线程 A 等内存，操作系统切到线程 B"]
        direction TB
        A1["线程 A 触发 cache miss / 时间片到"] --> A2["<b>陷入内核，把 A 的状态保存到内存</b><br/>• 几十个寄存器<br/>• 程序计数器<br/>• 标志位"] --> A3["<b>换到下一个线程</b><br/>• 切换页表<br/>• 刷 TLB<br/>• 选下一个线程"] --> A4["从内存恢复 B 的寄存器与状态"] --> A5["回到用户态执行 B"]
        A5 -.- AN["<b>≈ 1–数 µs，几千个周期</b><br/>远大于一次 100 ns 的 cache miss"]
    end
    subgraph GPUsw["GPU：warp 0 等内存，调度器切到 warp 1"]
        direction TB
        B1["<b>warp 0 的 load 指令发出</b><br/>结果要几百周期后才回来"] --> B2["<b>调度器在就绪的 warp 里挑一个：warp 1</b><br/>它的寄存器一直就在寄存器文件里"] --> B3["下一个周期发射 warp 1 的指令"]
        B3 -.- BN["<b>0 个额外周期</b><br/>不保存、不恢复，只是换一个 PC 取指"]
    end
    classDef c fill:#fef3c7,stroke:#b45309,color:#222
    classDef g fill:#dbeafe,stroke:#1d4ed8,color:#222
    classDef n fill:#f5f5f5,stroke:#999,stroke-dasharray:4 2,color:#222
    class A1,A2,A3,A4,A5 c
    class B1,B2,B3 g
    class AN,BN n
```

GPU 上不存在保存与恢复这一步，因为**所有驻留线程的状态都同时住在寄存器文件里**。一个 SM 的 256 KB 寄存器文件被静态划分给驻留的每一个 warp，每个 warp 的寄存器在它的整个生命周期里都不会被换出。调度器切换 warp 时不需要保存或恢复任何东西，只是换一个 PC 去取指令，开销为零，每个时钟周期都可以切。这就是 GPU 能用"换一个线程执行"来替代 OoO 的前提。代价是：驻留的线程数受寄存器总量硬性限制——每个线程用的寄存器越多，能同时驻留的 warp 就越少，这就是后面几篇会反复出现的 occupancy 问题。

### 3. 一个 SM 长什么样

GPU 的基本计算单元是 SM（Streaming Multiprocessor）。先看整卡：A100 有 108 个 SM，它们共享一块 40 MB 的 L2，L2 再接到 HBM——SM 之间没有任何直接通路，交换数据只能经过 L2 / HBM：

```mermaid
%% 整块 A100：108 个 SM 共享 L2，L2 接 HBM（不打开 SM 内部）
flowchart TB
    classDef sm fill:#dbeafe,stroke:#1d4ed8,color:#222
    classDef mem fill:#f3e8ff,stroke:#7e22ce,color:#222
    subgraph GPU["A100 SXM 80GB"]
        direction TB
        SM0["SM 0"]:::sm
        SM1["SM 1"]:::sm
        SMd["…"]:::sm
        SM107["SM 107"]:::sm
        L2["L2：40 MB，108 个 SM 共享；所有 SM 到 HBM 的流量都经过它"]:::mem
        SM0 & SM1 & SMd & SM107 --- L2
        L2 --- HBM["HBM2e：80 GB，约 2.0 TB/s"]:::mem
    end
```

每个 SM 内部又分为 4 个 **partition**（NVIDIA 白皮书里叫 processing block）：一个 partition 是 SM 的四分之一，自带一个 warp 调度器、一份 64 KB 的寄存器文件、16 个 FP32 单元、16 个 INT32 单元、8 个 FP64 单元和一个 Tensor Core；4 个 partition 共用一块 192 KB 的 L1/shared memory SRAM。**warp 调度器**是 partition 里决定「下一条指令发给谁」的电路：每个周期从分给本 partition 的驻留 warp 里挑一个操作数已经就绪的，发出它的下一条指令（warp 是 32 个线程一组，[第三章](#1-warp32-个线程同一条指令各自的数据simt)展开）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 一个 A100 SM 的内部：4 个 partition 各有调度器、寄存器与执行单元，共享 192 KB L1/shared
flowchart TB
    classDef sch fill:#fef3c7,stroke:#b45309
    classDef exe fill:#dbeafe,stroke:#1d4ed8
    classDef reg fill:#dcfce7,stroke:#15803d
    classDef mem fill:#f3e8ff,stroke:#7e22ce
    subgraph SM["一个 A100 SM（整卡 108 个）"]
        direction TB
        subgraph P0["Partition 0"]
            direction TB
            S0["warp 调度器"]:::sch --> E0["<b>执行单元</b><br/>• 16 FP32<br/>• 16 INT32<br/>• 8 FP64<br/>• 1 Tensor Core"]:::exe
            R0["寄存器 64 KB"]:::reg
        end
        subgraph P1["Partition 1"]
            direction TB
            S1["warp 调度器"]:::sch --> E1["<b>执行单元</b><br/>• 16 FP32<br/>• 16 INT32<br/>• 8 FP64<br/>• 1 Tensor Core"]:::exe
            R1["寄存器 64 KB"]:::reg
        end
        subgraph P2["Partition 2"]
            direction TB
            S2["warp 调度器"]:::sch --> E2["<b>执行单元</b><br/>• 16 FP32<br/>• 16 INT32<br/>• 8 FP64<br/>• 1 Tensor Core"]:::exe
            R2["寄存器 64 KB"]:::reg
        end
        subgraph P3["Partition 3"]
            direction TB
            S3["warp 调度器"]:::sch --> E3["<b>执行单元</b><br/>• 16 FP32<br/>• 16 INT32<br/>• 8 FP64<br/>• 1 Tensor Core"]:::exe
            R3["寄存器 64 KB"]:::reg
        end
        P0 ~~~ P2
        P1 ~~~ P3
        L1["<b>SM 的其他部件</b><br/>• L1 数据缓存 / shared memory：192 KB SRAM，4 个 partition 共享<br/>• load/store 单元<br/>• SFU（exp、rsqrt …）"]:::mem
        P2 --- L1
        P3 --- L1
    end
```

规格表里的 **CUDA Core** 是 NVIDIA 对一个 FP32 标量执行单元的叫法：一个 lane 的 FP32 流水线，每周期接收一条 FP32 运算：加（FADD）、乘（FMUL）或乘加（FFMA）。算峰值时用 FFMA，因为一条乘加算 2 FLOP，是它每周期能做的最多的浮点运算；整数乘法（IMUL、IMAD）也走这条流水线，位运算和其余整数指令走另一条 alu 流水线（[Nsight Compute Profiling Guide 2025.2](https://docs.nvidia.com/nsight-compute/2025.2/ProfilingGuide/index.html) 对 fma、alu 两条流水线的说明）。它不是 CPU 意义上的「核心」——没有自己的取指、译码和调度，16 个一组挂在一个 partition 的 warp 调度器下面，调度器发什么指令它就算什么。一条 warp 指令有 32 个 lane，一个 partition 只有 16 个 FP32 单元，所以一条 FFMA 要分两拍才发完：

![一个 partition 的内部：warp 调度器、CUDA Core 与一条 FFMA 的两拍](/img/in-post/gpu-architecture-and-roofline-partition-cuda-core.svg)

**说明**：

- A100 规格里的「6912 个 CUDA Core」= 108 个 SM × 64，数的是 FP32 单元，不是 6912 个能各自跑一段程序的核心；能独立挑 warp、发指令的是 108 × 4 = 432 个 warp 调度器。
- INT32、FP64 单元和 Tensor Core 是与 FP32 单元并列的另外几种执行单元，不算在 CUDA Core 里；FP32 与 INT32 是分开的单元，可以同时执行（[NVIDIA A100 白皮书](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf)「Simultaneous Execution of FP32 and INT32 Operations」一节）。
- 每个 SM 为什么切成 4 个 partition、warp 怎样分给 4 个调度器，见[「每个 SM 为什么是 4 个 warp 调度器」一节](#3-每个-sm-为什么是-4-个-warp-调度器)。

把 4 个 partition 加起来，一个 A100 SM 的资源是：

| A100 的一个 SM | 数量 |
|---|---|
| warp 调度器 | 4 个（每周期各发射一条 warp 指令；每个最多管 16 个驻留 warp） |
| FP32 CUDA Core | 64 个（4 × 16） |
| INT32 单元 / FP64 单元 | 64 个 / 32 个 |
| Tensor Core（第三代） | 4 个（4 × 1） |
| 寄存器文件 | 256 KB（65536 个 32-bit 寄存器） |
| L1 数据缓存 / shared memory | 192 KB（可配置，shared 最大 164 KB） |
| 最多驻留 | 2048 个线程 = 64 个 warp，最多 32 个 block |
| 其他 | load/store 单元、特殊函数单元（SFU：exp、rsqrt 等） |

Table: A100 一个 SM 的资源

**说明**：表里没有单独的「warp」一行，因为 warp 不是芯片上的部件：它是驻留在 SM 上的一组 32 个线程，寄存器放在某个 partition 的寄存器文件里，程序计数器等少量状态放在调度器里。warp 有多少个取决于 kernel 启动了多少线程、每个线程用多少寄存器，硬件只规定上限，即「最多驻留」那一行（64 个，平均每个调度器 16 个）。

FP32 峰值算力可以直接从这张表算出来：6912 个 FP32 单元，每个每周期做一次 FMA（2 FLOP），主频约 1.41 GHz：

$$
6912 \times 2 \times 1.41 \times 10^9 \approx 19.5 \text{ TFLOPS}
$$

这就是 A100 标称的 FP32 算力。H100 把每个 SM 的 FP32 单元翻倍到 128 个，SM 数增加到 132，主频提高到约 1.98 GHz，得到约 67 TFLOPS。这些数字后面 Roofline 里都会用到。

到这里知道了芯片上有什么。下一章看硬件如何把工作切开、放到这 108 个 SM 上。

## 三、硬件怎么组织工作：warp、block 与 SM

上一章看的是 SM 里有什么。这一章看硬件如何把一次计算切开、放到这些 SM 上执行。硬件只认两种"批量"：

1. **warp**：32 个线程被当作一条指令的 32 个 **lane**——lane 就是这 32 个线程在 warp 里各占的那个位置，编号 0–31（下面 SIMT 图里的 lane 0 … lane 31），像一条 32 路宽的流水线上的 32 条车道。
2. **block**：一批线程被当作一个整体分派到某个 SM。

这两个词也是 CUDA 编程模型里的名字，但本章只讲它们在硬件上意味着什么；它们在代码里怎么写、怎么编号，见[《CUDA 编程模型与第一个 kernel》的「三层结构与内建变量」一节](/cuda-programming-model-and-first-kernel.html#1-三层结构与内建变量)。本章最后给出一张硬件层级与编程模型名字的对应图，作为两篇之间的桥。

### 1. warp：32 个线程，同一条指令，各自的数据——SIMT

SM 调度的最小单位不是线程而是 **warp**：32 个线程在同一时刻执行**同一条指令**，但每个线程作用在自己的寄存器和自己的数据上。这里的"自己的寄存器"是字面意思：warp 里的 32 个线程**不共享**寄存器——编译器给 kernel 里每个线程分配同样多的寄存器（比如 40 个），32 个线程就各有自己那 40 个，物理上是寄存器文件里 32 份互不重叠的槽位，一条指令 `add r3, r1, r2` 在 32 个 lane 上各读各的 r1、r2、各写各的 r3。线程之间要交换数据只能走 shared memory，或者用 shuffle 指令在 warp 内互读（[《共享内存与 reduction》的「`__shfl_*_sync` 家族」一节](/shared-memory-reduction-and-softmax.html#1-__shfl__sync-家族)）。这也是上一章"寄存器文件被静态划分给每个 warp"的含义：一个 warp 占 32 × 每线程寄存器数个槽位，占满就不能再驻留新的 warp。这个执行方式叫 **SIMT**（Single Instruction, Multiple Threads）：

```mermaid
%% SIMT：一个 warp 的 32 个 lane 同一条指令、各自的数据；地址合并成一次事务
flowchart TB
    I["warp 的一条指令：从 x 读一个元素，乘 2，写回 y"]
    I --> T0["<b>lane 0</b><br/>处理元素 0"]
    I --> T1["<b>lane 1</b><br/>处理元素 1"]
    I --> T2["<b>lane 2</b><br/>处理元素 2"]
    I --> T3["<b>lane 3</b><br/>处理元素 3"]
    I --> Td["…"]
    I --> T31["<b>lane 31</b><br/>处理元素 31"]
    T0 --> M["<b>32 个地址一起交给内存系统</b><br/>连续对齐的 128 字节 → 4 个 32 B sector，一次请求"]
    T1 --> M
    T2 --> M
    T3 --> M
    Td --> M
    T31 --> M
```

![一个 partition 的寄存器文件按 warp 分块（逻辑视图）](/img/in-post/gpu-architecture-and-roofline-register-slots.svg)

**说明**：

- 列是 lane，行是寄存器编号；每线程 40 个寄存器时，一个 warp 在一个 partition 的寄存器文件里占 32 列 × 40 行 = 1280 个 32-bit 槽位。`add r3, r1, r2` 只有一条指令，32 个 lane 各在自己那一列读 r1、r2，写 r3。
- 这些槽位在 block 驻留到 SM 时按 warp 整块分好，block 的所有 warp 结束才释放；中间调度器换来换去，槽位一直不动，这就是[「上下文切换零开销」](#2-上下文切换零开销)一节说的「静态划分」。
- 一个 partition 有 16384 个槽位，放得下 12 个这样的块；每线程寄存器再多，块就更大、能放的 warp 更少。寄存器因此限制驻留 warp 数，算式见[「驻留」一节](#4-驻留2048-个线程64-个-warp32-个-block)。
- 这是逻辑视图，只表示谁占哪些槽位，不代表寄存器文件在芯片上的物理排布。

从程序员的角度，每个线程都是一个独立的标量程序：有自己的变量、自己的 `if`、自己的循环次数。从硬件的角度，一个 warp 就是一条 32 路宽的向量指令，每个线程占其中一个 **lane**。两种视角的差别在分支处显现：如果 32 个线程在一个 `if` 上走了不同的路，硬件只能把两条路径**先后**各执行一遍，每次让不满足条件的 lane "旁观"（被 mask 掉）。结果正确，但时间是两条路径之和。这叫 warp divergence，[第四章](#1-分歧怎么执行两条路径串行)展开。

warp 这一层是**几乎所有性能问题发生的地方**：32 个 lane 是否走同一条分支、32 个 lane 发出的地址能否合并成一次内存事务（上图最后一步）、32 个 lane 访问 shared memory 会不会撞上同一个 bank（shared memory 那块 SRAM 被分成 32 个能各自独立读写的子阵列，叫 bank，每个 bank 每周期服务一次 4 字节的访问；同一周期两个访问落在同一个 bank 的不同地址上，就只能排队先后进行）。这些是[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)和[《共享内存与 reduction》](/shared-memory-reduction-and-softmax.html)的主题；这里先记住"32 个一组"这个数字。

### 2. block：硬件分派到 SM 的单位

**一次 kernel launch 交给硬件的不是一个任务、也不是一条指令流，而是一批线程块。** 线程不是一个一个交给 SM 的。一次 kernel launch 提交的是一批 **thread block**（硬件文档里叫 CTA，cooperative thread array），每个 block 有几十到上千个线程；硬件的全局调度器按 SM 的空闲资源把 block 逐个分派下去。**一个 block 只会落在一个 SM 上、从头到尾不迁移；一个 SM 可以同时驻留多个 block**：

```mermaid
%% block 分派：全局调度器把 thread block 逐个放到有空闲资源的 SM 上，一个 block 不迁移
flowchart TB
    classDef c0 fill:#dbeafe,stroke:#1d4ed8
    classDef c1 fill:#dcfce7,stroke:#15803d
    classDef c2 fill:#ffedd5,stroke:#c2410c
    classDef dim fill:#f3f4f6,stroke:#9ca3af,color:#6b7280
    subgraph Grid["一次 kernel launch 提交的全部 block"]
        direction LR
        B0["Block 0"]:::c0 ~~~ B1["Block 1"]:::c1 ~~~ B2["Block 2"]:::c2 ~~~ B3["Block 3"]:::c0 ~~~ B4["Block 4"]:::c1 ~~~ B5["Block 5"]:::c2 ~~~ Bn["…"]:::dim
    end
    subgraph GPU["GPU：108 个 SM，每个 SM 可同时驻留多个 block"]
        direction LR
        subgraph SM0["SM 0"]
            direction TB
            X0["Block 0"]:::c0 ~~~ X3["Block 3"]:::c0
        end
        subgraph SM1["SM 1"]
            direction TB
            X1["Block 1"]:::c1 ~~~ X4["Block 4"]:::c1
        end
        subgraph SM2["SM 2"]
            direction TB
            X2["Block 2"]:::c2 ~~~ X5["Block 5"]:::c2
        end
        subgraph SMn["SM 3 … SM 107"]
            direction TB
            Xa["…"]:::dim ~~~ Xb["…"]:::dim
        end
        SM0 ~~~ SM1 ~~~ SM2 ~~~ SMn
    end
    Grid ==>|"硬件按空闲资源把 block 分派到 SM<br/>block 落到哪个 SM 就在哪个 SM 跑完，不迁移"| GPU
```

block 落到 SM 之后，SM 把它的线程按 32 个连续编号一组切成 warp，交给这个 SM 的 4 个 warp 调度器。这里的编号是线程在 block 内的线性编号 `threadIdx.x + threadIdx.y × blockDim.x + threadIdx.z × blockDim.x × blockDim.y`，0–31 号是第一个 warp，32–63 号是第二个，以此类推（[CUDA C++ Programming Guide 12.9「SIMT Architecture」](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-c-programming-guide/index.html#simt-architecture)）；NVIDIA 没有公开这一步由 SM 里的哪部分电路完成。调度因此分两级：全局 block 调度器（NVIDIA 白皮书里叫 GigaThread 引擎）决定每个 block 去哪个 SM；SM 里的 4 个 warp 调度器决定每个周期发哪个 warp 的指令：

![两级调度：block 分派到 SM，warp 分给 SM 内的 4 个调度器](/img/in-post/gpu-architecture-and-roofline-two-level-scheduling.svg)

**说明**：

- 第一级的单位是 block，整块分派、不拆开，所以同一个 block 的线程一定在同一个 SM 上。
- 第二级的单位是 warp：每个 warp 落在一个 partition 上，寄存器在那个 partition 的寄存器文件里，从驻留到结束都由同一个调度器发射。寄存器是驻留时就分给这个 warp 的；执行单元不分给哪个 warp，由调度器每周期挑一个 warp 用，见[「每个 SM 为什么是 4 个 warp 调度器」一节](#3-每个-sm-为什么是-4-个-warp-调度器)末尾的逐周期图。为什么是 4 个调度器、warp 按什么规则分给它们，见[「每个 SM 为什么是 4 个 warp 调度器」一节](#3-每个-sm-为什么是-4-个-warp-调度器)。

SM 会等到 block 内所有 warp 结束才释放它占用的寄存器和 shared memory。这个设计有两个直接后果：

- **block 内的线程可以协作，block 之间不能。** 同一个 block 的线程在同一个 SM 上，因此可以共用这个 SM 里那块 192 KB 的 SRAM（shared memory）、可以在硬件屏障上互相等待；不同 block 可能在不同 SM 上、也可能一个已经结束一个还没开始，硬件不提供它们之间的廉价通信手段。
- **block 之间彼此独立、无序。** 硬件不保证 block 的执行顺序，也不保证哪些 block 同时在跑；正因为不保证，同一份 kernel 才能不加修改地撒到 108 个、132 个或者下一代更多的 SM 上。

一个 SM 上能同时驻留多少个 block、多少个 warp，受寄存器和 shared memory 总量限制，这就是[第四章](#4-驻留2048-个线程64-个-warp32-个-block)要算的 occupancy。

### 3. 硬件层级与编程模型名字的对应

把本章和上一章拼起来，对应关系要分三栏看：左栏是芯片上真有的电路，从整卡、SM、warp 调度器到执行单元；右栏是 CUDA 编程模型给的名字；中间一栏是硬件出厂就定死、程序员改不了的执行规则，block 的派发与驻留、warp、lane 都在这一栏。warp 不是一块电路：芯片上没有「32 个 CUDA Core 绑成一组」的区域，真实存在的是 warp 调度器和它为每个驻留 warp 保存的状态，「32 个线程一起取指、发射、合并访存」是调度器定死的规则。[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html)会从右栏的名字出发写代码，这里先把对应关系画出来：

![三层结构的三栏对照（A100）：物理硬件、硬件定死的执行机制、CUDA 编程模型，warp 不是电路，也没有内建变量](/img/in-post/gpu-architecture-and-roofline-hw-sw-mapping.svg)

| 电路 | 硬件定死的执行规则 | 编程模型里的名字 | 关系 |
|---|---|---|---|
| 整块 GPU（108 个 SM） | block 派发 | **Grid** | 一次 launch 的全部 block 撒满整卡；block 间无序、无同步、无共享内存 |
| SM | block 驻留 | **Block** | 整块落到一个 SM，不迁移；block 内共享 shared memory，可在屏障上对齐 |
| warp 调度器 | warp（32 个线程） | （无名字） | block 落到 SM 时，SM 按线性编号每 32 个连续线程切一组<br/>同一条指令<br/>分歧时串行<br/>访存按 warp 合并 |
| 执行单元（每分区 16 个 FP32 单元） | lane | **Thread** | 有自己的寄存器、编号和分支路径；32 个 lane 由 16 个 FP32 单元分两拍算完 |

Table: 电路、硬件定死的执行规则与编程模型名字的对应

**block 是硬件分派的单位、也是程序员手里最小的"可协作"单位；warp 是硬件调度的单位，程序员看不见但必须时刻记着；SM 是执行这些 warp 的地方；SIMT 是 warp 内部的执行方式**。后面几篇所有优化，本质上都是在这几层之间对齐：让一个 warp 的 32 个 lane 访问连续地址、走同一条分支；让一个 block 的数据在 shared memory 里被复用；让一次 launch 有足够多的 block 填满 108 个 SM。

有了这幅画面，下一章看 SM 是怎么把一堆 warp 跑起来、遇到分歧和访存延迟时又是怎么处理的。

## 四、SM、warp 与 SIMT 的硬件实现

### 1. 分歧怎么执行：两条路径串行

第三章说过一个 warp 一条指令，分歧的分支要串行执行：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% warp divergence：一个 if 的两条路径在同一个 warp 里先后串行执行，不满足条件的 lane 被 mask
flowchart TB
    A["32 个线程到达 if (threadIdx.x % 2 == 0)"] --> B["<b>路径 1：a = f(x)</b><br/>• 偶数线程执行，奇数线程被 mask 掉旁观<br/>• 耗时 = f 的时间，有效线程 16/32"]
    B --> C["<b>路径 2：a = g(x)</b><br/>• 奇数线程执行，偶数线程被 mask 掉旁观<br/>• 耗时 = g 的时间，有效线程 16/32"]
    C --> D["重汇合：32 个线程继续执行 if 之后的指令"]
```

SIMT 和 CPU 的 SIMD 的区别就在这里。SIMD 里程序员要手动用 mask 处理向量内的分歧；SIMT 里编译器和硬件替你做，代码写起来像普通标量程序，但代价是隐藏的：两条路径的时间相加。它不影响正确性，只影响性能，所以写 kernel 时要尽量让同一个 warp 里的线程走同一条路：

```cpp title="warp 内奇偶分歧与按 warp 对齐的写法"
// 32 个线程的 warp 里，奇偶线程走不同分支：两条路径串行，各 16 个线程有效
if (threadIdx.x % 2 == 0) { a = f(x); } else { a = g(x); }

// 同样的工作量，按 warp 对齐地划分：每个 warp 内 32 个线程走同一条路，无分歧
if ((threadIdx.x / 32) % 2 == 0) { a = f(x); } else { a = g(x); }
```

（`threadIdx.x` 是线程在 block 内的编号，[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html#1-三层结构与内建变量)详述；这里只需知道相邻编号的 32 个线程在同一个 warp 里。）最常见的分歧来源其实不是这种人为的奇偶分支，而是**边界检查**：数组长度不是 32 的倍数时，最后一个 warp 里有一部分线程要跳过计算。这种分歧只发生在一个 warp 上，代价可以忽略；真正要避免的是每个 warp 都会碰到的、按数据内容分歧的分支。

一个 warp 一条指令，这个事实还决定了访存的粒度：当一个 warp 执行一条 load 指令时，32 个 lane 各自给出一个地址，硬件把这些地址合并成尽量少的内存事务——现代 GPU（CC 6.0+）的粒度是 **32 字节的 sector**，128 字节的 cache line 由 4 个 sector 组成。如果 32 个 lane 的 4 字节地址恰好是连续对齐的 128 字节，只需 4 个 sector（一次请求，第三章 SIMT 图里的情形）；如果散落在 32 个不同的 sector 上，就要搬 32 个 sector = 1024 字节来拿 128 字节有用数据，有效带宽掉到 1/8（不是常说的 1/32——那是按 128 B cache line 数的老口径；实际 HBM 流量还受 L1/L2 复用影响，[《访存合并与 elementwise kernel》的「32 字节 sector 与 128 字节 cache line」一节](/memory-coalescing-and-elementwise-kernels.html#1-32-字节-sector-与-128-字节-cache-line)会用 sector 格子精确数）。这就是 coalescing，《访存合并与 elementwise kernel》的主题。

### 2. 延迟隐藏靠 warp 切换，而不是乱序执行

每个 SM 有 4 个 warp 调度器，每个调度器每周期挑一个"就绪"的 warp 发射一条指令。一条 warp 指令发出去之后，如果它依赖的数据还没回来（比如上一条是 HBM load，要等几百周期），这个 warp 就变成"未就绪"，调度器不等它，转去发射另一个就绪 warp 的指令：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 延迟隐藏：一个 warp 等内存时调度器发射另一个就绪 warp 的指令，而不是乱序执行
flowchart TB
    classDef rdy fill:#dcfce7,stroke:#15803d
    classDef wait fill:#fee2e2,stroke:#b91c1c
    subgraph RDY["就绪的 warp"]
        direction LR
        w2["warp 2"]:::rdy ~~~ w5["warp 5"]:::rdy ~~~ w9["warp 9"]:::rdy
    end
    subgraph WAIT["等待中的 warp（load 未返回）"]
        direction LR
        w0["<b>warp 0</b><br/>还差 ~400 周期"]:::wait ~~~ w1["<b>warp 1</b><br/>还差 ~350 周期"]:::wait ~~~ w3["warp 3、4、6 …"]:::wait
    end
    SCH["<b>warp 调度器</b><br/>• 每周期从就绪者里挑一个发一条指令<br/>• 零切换开销：状态都在寄存器文件里"]
    EX["<b>执行单元</b><br/>FP32 / INT32 / Tensor Core / load-store"]
    RDY --> SCH --> EX
    EX -->|"发出 load 后进入等待"| WAIT
    WAIT -.->|"数据回来 → 重新就绪"| RDY
```

所以问题变成：**要有多少个 warp 才能把延迟填满？** 粗略地说，如果一次访存延迟是 $$L$$ 周期，而每个 warp 在两次访存之间只有 $$k$$ 条独立指令可以发射，那么每个调度器需要约 $$L / k$$ 个 warp 才能保证每周期都有活干。HBM 延迟按 850 周期算、$$k = 10$$ 的话就是 85 个 warp——而一个 SM 最多驻留 64 个 warp、分给 4 个调度器每个 16 个。这个粗算说明两件事：

- 光靠 warp 数量填不满 HBM 延迟，还要靠**单个 warp 内部的并行度**（ILP）：一次发出多条互不依赖的 load，让它们同时在飞（在 flight），一次等待换回多份数据；
- 驻留 warp 数太少时，SM 大部分时间在空转等数据，这种状态叫 **latency-bound**：既没碰到带宽上限，也没碰到算力上限。[第九章](#1-时间线上的间隙与色块)划分瓶颈类型时会回到它。

这里没有 OoO。一个 warp 内部的指令严格按程序顺序发射（编译器会做静态调度），硬件只在 warp 之间选择。硬件因此简单、面积小，把复杂度推给了编译器和程序员——这是 GPU 编程比 CPU 编程更"贴近硬件"的根本原因。

### 3. 每个 SM 为什么是 4 个 warp 调度器

一个 warp 调度器每周期最多发一条 warp 指令。A100 一个 SM 有 64 个 FP32 单元，要让它们每个周期都在做乘加，每周期得有 64 个 lane 的 FFMA 进来，也就是两条 warp 指令，一个调度器发不过来；何况指令流里还夹着地址计算、load/store、比较跳转，它们同样要占发射机会。NVIDIA 的做法是把 SM 切成 4 个 partition，每个 partition 一个调度器配 16 个 FP32 单元：一条 FFMA 在 16 个单元上占两拍（[「一个 SM 长什么样」一节](#3-一个-sm-长什么样)的 partition 图），4 个调度器各自每两拍发一条 FFMA，合起来每周期 4 × 16 = 64 个乘加，正好是第二章算 19.5 TFLOPS 用的数。FFMA 占着 FP32 单元的第二拍里，调度器还可以给 INT32 单元发一条地址计算之类的指令（FP32 与 INT32 单元分开、能同时执行）。

为什么切成 4 个各管一摊的 partition，而不是一个大调度器统管 64 个单元：NVIDIA 从 Maxwell（2014）起把 SM 分成 4 个 processing block，每个有自己的指令缓冲、调度器和一组执行单元，白皮书给的理由是这样分区「简化了设计和调度逻辑，省面积、省功耗，并降低计算延迟」（[NVIDIA GeForce GTX 750 Ti 白皮书](https://international.download.nvidia.com/geforce-com/international/pdfs/GeForce-GTX-750-Ti-Whitepaper.pdf)）。Volta（2017）起每个 processing block 还有自己的 L0 指令缓存和 64 KB 寄存器文件（[NVIDIA Tesla V100 白皮书](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)），A100 沿用这个结构。分开以后，一个 partition 的寄存器文件只需要连到本 partition 的执行单元；Jia 等人对 Volta 的测量也显示，一个 warp 的指令只能用它所在 processing block 的执行单元。

调度器也不是越多越好：每个调度器带着自己的指令缓存和挑 warp 的逻辑，这些是控制电路，不做算术，调度器越多，平摊到每个 ALU 上的控制面积越大，而这正是第二章说 GPU 要省掉的部分。NVIDIA 没有公开为什么定在 4 个，各代的切法并不一样：

| 架构 | 每 SM 的 processing block | 每个 block 的 FP32 单元 | 一条 FFMA 占几拍（32 ÷ FP32 单元数） | 来源 |
|---|---:|---:|---:|---|
| Maxwell（GM107，2014） | 4 | 32 | 1 | GTX 750 Ti 白皮书 |
| Pascal（GP100，2016） | 2 | 32 | 1 | [Tesla P100 白皮书](https://images.nvidia.com/content/pdf/tesla/whitepaper/pascal-architecture-whitepaper.pdf) |
| Volta（GV100，2017） | 4 | 16 | 2 | Tesla V100 白皮书 |
| Ampere（GA100，2020） | 4 | 16 | 2 | [A100 白皮书](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) |

Table: 各代 SM 的分区方式

**warp 怎样分给 4 个调度器**：block 驻留到 SM 时，它的每个 warp 被放到某一个 partition 上，寄存器就在那个 partition 的寄存器文件里分好，此后不换 partition——换就得把寄存器搬过去，而 warp 切换零开销的前提正是寄存器不搬。所以 4 个调度器各管一组互不相交的 warp，每个调度器只在自己那组里挑就绪的。A100 一个 SM 最多驻留 64 个 warp，平均到每个调度器是 16 个，[「延迟隐藏」一节](#2-延迟隐藏靠-warp-切换而不是乱序执行)的粗算就是拿 16 去比的。具体按什么规则分，NVIDIA 没有写进文档；Jia 等人对 Volta 做微基准测试（[Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking](https://arxiv.org/abs/1804.06826)，2018）测出的规律是「调度器编号 = warp 编号 % 4」，[两级调度图](#2-block硬件分派到-sm-的单位)里画的就是这个映射；Ampere 上是否完全相同，没有公开资料。

**驻留时分好的存储，每周期轮流用的执行单元**：warp 分到 partition 之后，一个 partition 上最多 16 个 warp 共用这一个调度器，以及它下面的 16 个 FP32 单元、16 个 INT32 单元、8 个 FP64 单元和 1 个 Tensor Core。这里的资源分两类：

- **寄存器和 shared memory 在驻留时分好，运行中不抢。** block 驻留到 SM 时，一次分给它的各个 warp，到 block 的所有 warp 结束才释放；分不下就不让这个 block 驻留。所以它们决定的是能驻留多少个 warp，即[下一节](#4-驻留2048-个线程64-个-warp32-个-block)的 occupancy。
- **执行单元不分给哪个 warp，按周期轮流用。** 调度器每周期在自己那组 warp 里挑一个下一条指令能发出的：操作数都已就绪，要用的执行单元这一拍空着。选中的发一条指令，其余的这一拍等着。没有加锁，也没有抢占，「并发控制」就是调度器每周期做的这一次选择。

下图是调度器 0 连续 6 个周期的情况（指令和时序是示意）：

![存储驻留时按 warp 分好，执行单元由调度器每周期挑一个 warp 使用](/img/in-post/gpu-architecture-and-roofline-issue-cycles.svg)

**说明**：

- 没被选中的 warp，Nsight Compute 的 Warp State Statistics 按原因计数：等 load 的数据是 long scoreboard，等上一条算术指令的结果是 wait，等执行单元空出来是 math pipe throttle，能发但这一拍没轮到是 not selected。各项的含义和怎么读，见[《剖析、测试与贡献——把 kernel 做成产品》的「Warp State Statistics」一节](/kernel-profiling-testing-and-contribution.html#4-warp-state-statisticswarp-在等什么)。
- 换 warp 不用保存现场。执行单元是流水线，每拍收进的指令自己带着 warp 号和目标寄存器，算完写回那个 warp 的寄存器，所以流水线里可以同时有几个 warp 的指令。周期 1 warp 0 发出 load 之后，这条 load 交给了 load/store 单元，warp 0 自己不占任何执行单元，只是 load 的目标寄存器被记分板（scoreboard）标成未就绪；几百个周期后数据写进 warp 0 的寄存器、标记清掉，warp 0 又可以被选中，就像周期 5 的 warp 16。
- 所以并发度受两层限制：能驻留多少个 warp 由寄存器和 shared memory 决定；驻留的 warp 再多，每个调度器每周期也只发一条指令，每种执行单元每拍只收一条（FP32、INT32 一条要占两拍），这是发射和吞吐的上限。

### 4. 驻留：2048 个线程、64 个 warp、32 个 block

一个 SM 同时驻留多少个 warp，由几个上限中最紧的那个决定。这些上限是芯片规格：A100 的计算能力是 8.0，下面列表里的数字出自 [CUDA C++ Programming Guide 12.9 的「Features and Technical Specifications」表](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-c-programming-guide/index.html#features-and-technical-specifications)中计算能力 8.0 那一列；寄存器按 warp、每 256 个一份分配，这个粒度是 Nsight Compute 计算 occupancy 用的数：

```mermaid
%% 驻留上限：一个 SM 最多 2048 线程 = 64 warp、32 block，受寄存器与 shared memory 共同限制
flowchart LR
    T["<b>线程数上限</b><br/>2048 线程 = 64 warp"] --> MIN["<b>取最紧的一项</b><br/>= 实际驻留 warp 数"]
    B["<b>block 数上限</b><br/>32 个 block"] --> MIN
    R["<b>寄存器</b><br/>65536 个 ÷（每线程 R × 每 block T）"] --> MIN
    S["<b>shared memory</b><br/>164 KB ÷ 每 block S 字节"] --> MIN
    MIN --> O["occupancy = 驻留 warp 数 / 64"]
```

- 线程数上限：2048 个线程 = 64 个 warp；
- block 数上限：32 个 block；
- 寄存器：65536 个 32-bit 寄存器，一个线程用 $$R$$ 个、block 有 $$T$$ 个线程，则最多 $$\lfloor 65536 / (R \cdot T) \rfloor$$ 个 block（实际分配以 warp 为粒度、按 256 个寄存器向上取整）；
- shared memory：A100 每 SM 最大 164 KB，一个 block 用 $$S$$ 字节则最多 $$\lfloor 164\ \text{KB} / S \rfloor$$ 个 block。

程序里可以用 `cudaGetDeviceProperties` 读出这几项，按手册，A100 上依次是 2048、32、65536 和 167936 字节（164 KB）：

```cpp
cudaDeviceProp p;
cudaGetDeviceProperties(&p, 0);
printf("threads/SM %d, blocks/SM %d, regs/SM %d, smem/SM %zu\n",
       p.maxThreadsPerMultiProcessor, p.maxBlocksPerMultiProcessor,
       p.regsPerMultiprocessor, p.sharedMemPerMultiprocessor);
```

实际驻留 warp 数与 64 的比值叫 **occupancy**。举一个数：一个 block 256 线程、每线程 64 个寄存器，寄存器一项允许 $$65536 / (64 \times 256) = 4$$ 个 block = 32 个 warp，occupancy 50%。[《CUDA 编程模型与第一个 kernel》的「两个必备的编译选项」一节](/cuda-programming-model-and-first-kernel.html#4-两个必备的编译选项)会用 `nvcc -Xptxas -v` 看到每个 kernel 的寄存器数，这个算式就派上用场。

### 5. Tensor Core 在哪里，和 CUDA Core 是什么关系

Tensor Core 不是独立于 SM 的另一块芯片，它就是 SM 每个 partition 里的一个执行单元（第二章 SM 图里每个 partition 的那个"1 Tensor Core"），和 FP32 单元并列，由同一个 warp 调度器发射指令。区别在于指令的形状：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% Tensor Core 与 CUDA Core 在 partition 里并列，前者做小矩阵乘、后者做标量运算（以 FFMA 为例）
flowchart TB
    SCH["同一个 partition 的同一个 warp 调度器"]
    SCH -->|"发一条 FFMA"| CC["<b>16 个 FP32 CUDA Core</b><br/>32 个线程各做一次标量 FMA = 64 FLOP"]
    SCH -->|"发一条 mma.sync m16n8k16"| TC["<b>1 个 Tensor Core</b><br/>整个 warp 合作完成 16×8×16 矩阵乘加 = 4096 FLOP"]
```

CUDA Core 的一条指令是"32 个线程各做一次标量运算"（FADD、FMUL、FFMA 等，下面以 FFMA 为例），Tensor Core 的一条指令是"整个 warp 合作完成一个小矩阵乘加"。Tensor Core 指令的形状写成 `mMnNkK`：算 $$D = A \times B + C$$，结果 D 是 M 行、N 列，K 是 A 的列数、也是 B 的行数，即相乘时累加掉的那一维。Ampere 上 BF16 最常用的形状是 `m16n8k16`：A 是 16×16，B 是 16×8，C、D 是 16×8；D 的 128 个元素每个是 16 次乘加，一条 `mma.sync` 指令合计 $$16 \times 8 \times 16 = 2048$$ 次乘加，即 4096 FLOP。`m16n8k16` 是形状，不是一块存储：四个矩阵都放在发出这条指令的 warp 的 32 个线程的寄存器里，每个线程拿一份：

![mma.sync m16n8k16 的形状，与四个矩阵在 warp 32 个线程寄存器里的分摊](/img/in-post/gpu-architecture-and-roofline-mma-shape.svg)

BF16 不是 Tensor Core 唯一的输入类型，`m16n8k16` 也不是唯一的形状。运算都是 $$D = A \times B + C$$，每种类型只有几种固定形状可选；A100（sm_80）能用的是：

| 输入类型（A、B） | 累加类型（C、D） | 形状 |
|---|---|---|
| FP16 | FP16 或 FP32 | `m16n8k8`、`m16n8k16`（另有 Volta 的 `m8n8k4`，在 A100 上慢） |
| BF16 | FP32 | `m16n8k8`、`m16n8k16` |
| TF32（加速 FP32 矩阵乘） | FP32 | `m16n8k4`、`m16n8k8` |
| FP64 | FP64 | `m8n8k4` |
| INT8 | INT32 | `m8n8k16`、`m16n8k16`、`m16n8k32` |
| INT4 | INT32 | `m8n8k32`、`m16n8k32`、`m16n8k64` |

Table: A100 上 mma 指令支持的类型与形状（来源：[PTX ISA 8.8「Matrix Shape」](https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/index.html#warp-level-matrix-shape)与 mma 的 Target ISA Notes）

**说明**：

- 任意大小的矩阵乘由 cuBLAS、CUTLASS 切成很多块，每块发一条这样的指令；CUDA C++ 的 `wmma` 接口提供 16×16×16 等形状，编译后也是几条上面的指令。
- FP8 要 sm_89（Ada、Hopper）起才有；Hopper 另有 `wgmma`，由 4 个 warp 合作、形状 `m64nNk16`（N 最大 256），B 直接从 shared memory 读。

一个 A100 SM 的 4 个第三代 Tensor Core 合起来每周期可以完成 **1024 次 dense BF16/FP16 FMA**。用和 FP32 一样的方法算峰值：

$$
108 \times 1024 \times 2 \times 1.41 \times 10^9 \approx 312 \text{ TFLOPS}
$$

对比 FP32 CUDA Core 的 19.5 TFLOPS，同一个 SM 里 Tensor Core 的吞吐是 CUDA Core 的 16 倍。H100 的第四代 Tensor Core 每 SM 每周期再翻倍到 2048 次 FMA，加上 SM 数和主频的提升，BF16 dense 达到约 989 TFLOPS；此外还支持 FP8，约 1979 TFLOPS。

Tensor Core 有两个约束决定了后面几篇的很多设计：

1. 它只做矩阵乘加，softmax、归一化、激活函数这些仍然要走 CUDA Core 和 SFU。
2. 它的操作数要按照特定的 **fragment 布局**分散在 warp 的 32 个线程的寄存器里，数据从 shared memory 搬进寄存器时必须按这个布局排好——这是 `ldmatrix`、CUTLASS 的 `Layout`、Hopper 的 TMA 存在的原因。

[《Tensor Core、CUTLASS 与 CuTe》的「fragment 布局与 ldmatrix」一节](/tensor-cores-cutlass-and-cute.html#三fragment-布局与-ldmatrix)专门讨论。

## 五、内存层次：容量、带宽、延迟

### 1. 各级存储的位置、容量、带宽与延迟

GPU 上一个字节从 HBM 到 ALU 要经过的每一级，和第三章的硬件层级是一一对应的：一个 lane（thread）私有的是寄存器，一个 block 共享的是 shared memory，整卡共享的是 L2 和 HBM：

![内存层次：寄存器（lane 私有）→ shared / L1（block 共享）→ L2 → HBM（整卡共享）](/img/in-post/gpu-architecture-and-roofline-memory-scope.svg)

上图按「谁能看到」排；这些存储在芯片上各在哪里、用什么介质做的，是另一张图：

![A100 各级存储的介质与位置：SM 内 SRAM、die 上 L2、封装内 HBM](/img/in-post/gpu-architecture-and-roofline-memory-placement.svg)

**说明**：

- 寄存器、L1/shared、L2 都是 SRAM，做在 GPU die 上；寄存器和 L1/shared 在每个 SM 里面，L2 在 SM 之外、夹在两排 SM 中间。
- A100 的 L2 分成两个分区，每个分区缓存直接连在它上面的那部分 SM 的访存，硬件维持两个分区之间的一致性，对程序员仍是一块 40 MB 的 L2；每个分区 40 个 512 KB 的 slice，每个内存控制器配 8 个 slice（[NVIDIA A100 白皮书](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf)）。
- HBM 是 DRAM，几层内存芯片叠成一个堆栈，放在 GPU die 旁边；A100 启用 5 个堆栈、10 个 512-bit 内存控制器。堆栈与 GPU die 一起放在一块无源硅中介层上、封在同一个封装里（[NVIDIA Tesla P100 白皮书](https://images.nvidia.com/content/pdf/tesla/whitepaper/pascal-architecture-whitepaper.pdf)介绍 HBM2 时的说法），所以 HBM 不在 GPU die 上，但也不出封装。

容量、带宽和延迟大致如下（A100，量级示意）：

| 层级 | 介质与位置 | 容量（每 SM / 整卡） | 带宽 | 延迟（周期） |
|---|---|---|---|---|
| 寄存器 | SRAM，每个 SM 内，按 partition 分成 4 份 | 256 KiB / SM（27 MiB 整卡） | 每 SM 每周期数 KB | ~0（流水线内） |
| shared memory / L1 | SRAM，每个 SM 内，4 个 partition 共用 | 192 KB / SM（shared ≤ 164 KB） | 每 SM 每周期 128 B（整卡 ≈ 19 TB/s） | ~20–30 |
| L2 | SRAM，GPU die 上、SM 与内存控制器之间，分两个分区 | 40 MB（整卡共享） | 数 TB/s 量级 | ~200 |
| HBM2e | DRAM 堆栈，GPU die 之外、同一封装内 | 80 GB | 约 2.0 TB/s（标称） | ~400–800 |

Table: A100 内存层级的介质、位置、容量、带宽与延迟

H100 对应的数字：shared/L1 每 SM 256 KB（shared 最大 228 KB），L2 50 MB，HBM3 80 GB 约 3.35 TB/s；每 SM 每周期 shared 带宽仍是 128 字节。

**说明**：

- **寄存器文件与 L2 同量级**。27 MiB 的寄存器文件对 40 MB 的 L2（寄存器略小，但是同一个数量级），这在 CPU 上不可想象——CPU 的寄存器是 KB 级、L2 是 MB 级。这就是第二章说的"把面积换成寄存器"。
- **shared memory 的带宽比 HBM 高一个数量级**。每 SM 每周期 128 字节，乘 108 个 SM 和 1.41 GHz，约 19.5 TB/s，是 HBM 的 10 倍。所以"把数据从 HBM 搬进 shared memory 然后反复使用"能提速，前提是重复使用的次数足够多。
- **HBM 延迟是数百周期**。本系列按约 600 ns 估算（负载高时会更长），在 1.41 GHz 下是约 850 个周期。一个 warp 发出一条 load 后要等这么久才能拿到数据，这就是第四章说的必须靠大量 warp 和 ILP 来隐藏的延迟。
- **每一级的带宽都不是免费的**。寄存器每 SM 每周期数 KB 听起来很大，但 64 个 FP32 FMA 每周期就要读 3 × 64 × 4 = 768 字节、写 256 字节；Tensor Core 每周期 1024 次 FMA 对操作数的需求更高。这就是为什么 Tensor Core 的操作数直接从寄存器读，而 Hopper 的 wgmma 甚至可以直接从 shared memory 读 B 矩阵。

### 2. 每一级是给谁用的

**寄存器**是每个线程私有的，编译器分配，程序员不能直接控制，但能通过代码结构影响（一个线程持有的中间结果越多，寄存器越多，occupancy 越低）。[《GEMM——从 naive 到分块》的寄存器分块](/gemm-from-naive-to-tiled.html#五v3寄存器分块含-v4-的加载优化)就是有意让每个线程在寄存器里持有一个 8×8 的输出 tile，用 occupancy 换数据复用。

**shared memory** 是一个 block 内所有线程共享的、程序员显式管理的片上存储，物理上和 L1 是同一块 SRAM，比例可配置。它是 block 内线程协作的唯一高速通道：reduction 里跨线程求和、GEMM 里把 A、B 的 tile 装进来让所有线程复用、attention 里放 K、V 的分块。它被分成 32 个 bank：每个 bank 是这块 SRAM 里一个能独立读写的子阵列，每周期服务一个 4 字节的访问，同一周期落到同一个 bank 不同地址上的访问只能串行。32 个线程恰好各访问一个不同 bank 时才能达到每周期 128 字节，否则发生 bank conflict、串行化。[《共享内存与 reduction》的「bank conflict」一节](/shared-memory-reduction-and-softmax.html#4-bank-conflict32-个-bank每个-4-字节)讨论。

**L1** 对程序员透明，主要用于缓存全局内存读取和合并访存事务。**L2** 是整卡共享的，所有 SM 的 HBM 流量都经过它；它的存在让"多个 block 读同一份数据"时实际 HBM 流量低于理论值——这一点在讨论 GEMM 为什么能是 compute-bound 时很关键。

**HBM** 是 kernel 输入输出的最终来源和去处。绝大多数 AI kernel 的性能上限就是"把输入从 HBM 读一遍、把输出写一遍"要花的时间——这个数字是本系列每一篇的起点。

### 3. shared memory 怎样分配、怎样用来交换数据

**每个 block 用多少，由写 kernel 的人定，不由硬件平均分。** 有两种写法：

- **静态**：kernel 里写 `__shared__ float part[4];`，大小在编译时确定，这里是 16 字节；
- **动态**：启动 kernel 时在 `<<<grid, block, bytes>>>` 的第三个参数里给出字节数，大小可以运行时再算。

同一次启动的所有 block 用量相同。默认一个 block 两种加起来最多 48 KB，要更多得在启动前用 `cudaFuncSetAttribute` 显式申请，A100 上单个 block 的上限约 163 KB。

**用得越多，同时驻留的 block 越少。** 一个 block 落到 SM 上时，硬件从这块 SRAM 里划出它要的一份，block 结束才收回；剩下的不够一份，下一个 block 就得等：

![A100 一个 SM 的 192 KB SRAM 分给 L1 和各个 block 的 shared memory：每 block 32 KB 放 5 个，48 KB 放 3 个](/img/in-post/gpu-architecture-and-roofline-shared-memory-capacity.svg)

**说明**：

- shared memory 和 L1 共用这 192 KB，shared memory 最多配到 164 KB，图里按这一档画；
- 这只是四个上限之一。线程数、block 数、寄存器哪个更紧，就由哪个决定驻留数（[「驻留」一节](#4-驻留2048-个线程64-个-warp32-个-block)）。一个 block 只用 16 字节时，shared memory 就不是瓶颈。

**线程之间靠「写、等齐、读」三步交换数据。** 一个线程看不到别人的寄存器，要给别人的数得先写进 shared memory。下面用一个只有 4 个线程的 block 求 1 到 16 的和：

```cpp title="4 个线程经 shared memory 求和（kernel 片段）"
__shared__ float part[4];           // 整个 block 共用一份
float sum = 0.0f;                   // 每个线程各有一份，在寄存器里
for (int i = 0; i < 4; ++i) sum += in[threadIdx.x * 4 + i];

part[threadIdx.x] = sum;            // 写：每个线程写自己的格子
__syncthreads();                    // 等齐：4 个线程都写完才往下走
if (threadIdx.x == 0)               // 读：线程 0 读所有人的格子
  out[blockIdx.x] = part[0] + part[1] + part[2] + part[3];
```

![一个 block 的 4 个线程经 shared memory 求 1 到 16 的和：部分和写进 part，同步，线程 0 汇总](/img/in-post/gpu-architecture-and-roofline-shared-memory-exchange.svg)

**说明**：

- 少了 `__syncthreads()`，线程 0 可能在线程 3 写入之前就去读 `part[3]`，读到的是上一个 block 留下的旧值；
- `__syncthreads()` 只管同一个 block。另一个 block 有自己的 `part`，两边互相看不见；
- 每个线程只写自己的格子，所以不会互相覆盖。

声明方式的细节、同步的代价、怎样少同步几次，在[《共享内存与 reduction》](/shared-memory-reduction-and-softmax.html#三shared-memoryblock-内的公共草稿纸)展开。

### 4. 容量数字决定了分块的尺寸

这张表里的容量不只是背景知识，它们直接决定了后面 kernel 的参数选择：

- GEMM 分块：一个 block 若用 $$128 \times 128$$ 的输出 tile、$$BK = 32$$、BF16、双缓冲，shared memory 需要 $$2 \times (128 + 128) \times 32 \times 2 = 32$$ KiB。A100 的 164 KB 可以放 5 个这样的 block，但 2048 线程的上限和寄存器（每线程持有 $$8 \times 8$$ 的累加器就是 64 个 FP32 寄存器，再加地址与 fragment）往往先成为约束。
- attention 分块：FlashAttention 的 HBM 流量与片上能放下的 K、V 块大小成反比——shared memory 越大、每次装进来的 K/V 越多，对 K/V 的重复读取次数就越少。H100 的 228 KB 相比 A100 的 164 KB，允许更大的 tile，这是同一个 kernel 在 Hopper 上换一组 tile 参数就能更快的原因之一。

所以读一个 kernel 的源码时，看到 `BLOCK_M = 128`、`BLOCK_N = 64`、`NUM_STAGES = 3` 之类的常数，应该能把它们换算回 shared memory 字节数和寄存器数，再对照这张表判断为什么是这些值。

### 5. 串起来：一个 SAXPY kernel 在 A100 上怎么执行

把前面讲过的部件放进一个最小的 kernel 里走一遍：SAXPY，`y[i] = a * x[i] + y[i]`。

```cpp
__global__ void saxpy(int n, float a, const float* __restrict__ x, float* __restrict__ y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + y[i];
}
// n = 1,000,000，每个 block 256 个线程，共 3907 个 block
saxpy<<<(n + 255) / 256, 256>>>(n, 2.0f, x, y);
```

**第一条指令执行之前**，硬件先做完这几件事：

1. GigaThread 引擎把 3907 个 block 分派到 108 个 SM。`ptxas -v` 报告这个 kernel 每线程用 10 个寄存器，一个 warp 320 个、按 256 取整为 512 个，寄存器一项允许 128 个 warp，不构成限制；256 线程的 block 受 2048 线程的上限约束，每个 SM 驻留 8 个 block = 64 个 warp，occupancy 100%（算法见[「驻留」一节](#4-驻留2048-个线程64-个-warp32-个-block)）。
2. block 落到 SM 后，SM 按线性编号把 256 个线程切成 8 个 warp。以 block 3 为例，threadIdx.x 32–63 是 warp 1，threadIdx.x = 37 是 warp 1 的 lane 5，它处理的元素是 $$i = 3 \times 256 + 37 = 805$$。
3. 每个 warp 放到一个 partition 上，在那个 partition 的寄存器文件里分到 32 列 × 10 行寄存器。
4. 参数 n、a、x、y 在 launch 时写进**常量 bank 0**：一块只读、整个 kernel 共用的常量内存，SM 里有专门的常量缓存，指令可以直接把它当操作数读，写作 `c[0x0][偏移]`。

nvcc 12.9 以 `-O3 -arch=sm_80` 编译出的 SASS 共 15 条（[Compiler Explorer](https://godbolt.org/z/arG9onarv)；去掉了末尾对齐用的 `BRA` / `NOP`）：

```text
MOV R1, c[0x0][0x28]
S2R R4, SR_CTAID.X
S2R R3, SR_TID.X
IMAD R4, R4, c[0x0][0x0], R3
ISETP.GE.AND P0, PT, R4, c[0x0][0x160], PT
@P0 EXIT
HFMA2.MMA R5, -RZ, RZ, 0, 2.384185791015625e-07
ULDC.64 UR4, c[0x0][0x118]
IMAD.WIDE R2, R4, R5, c[0x0][0x168]
IMAD.WIDE R4, R4, R5, c[0x0][0x170]
LDG.E.CONSTANT R2, [R2.64]
LDG.E R7, [R4.64]
FFMA R7, R2, c[0x0][0x164], R7
STG.E [R4.64], R7
EXIT
```

每条指令由哪个部件执行、读写哪些寄存器、碰到哪一级存储（执行部件用 [Nsight Compute Profiling Guide 2025.2](https://docs.nvidia.com/nsight-compute/2025.2/ProfilingGuide/index.html) 里流水线的名字）：

| # | 指令 | 做什么 | 执行部件 | 寄存器与存储 |
|---|---|---|---|---|
| 1 | `MOV R1, c[0x0][0x28]` | 设置栈指针；这个 kernel 用不到栈，编译器照例生成 | — | 常量 bank → R1 |
| 2 | `S2R R4, SR_CTAID.X` | 读 blockIdx.x | lsu（读特殊寄存器） | → R4 |
| 3 | `S2R R3, SR_TID.X` | 读 threadIdx.x | lsu | → R3 |
| 4 | `IMAD R4, R4, c[0x0][0x0], R3` | i = blockIdx.x × blockDim.x + threadIdx.x | fma（整数乘加也走这条流水线） | R4、R3、常量 bank → R4 |
| 5 | `ISETP.GE.AND P0, …` | P0 = (i ≥ n)，n 在 `c[0x0][0x160]` | alu | R4、常量 bank → 谓词寄存器 P0 |
| 6 | `@P0 EXIT` | P0 为真的线程退出 | 分支 | P0 |
| 7 | `HFMA2.MMA R5, …` | R5 = 4，即 sizeof(float)；编译器借一条 FP16 指令拼出整数 4 的位模式 | — | → R5 |
| 8 | `ULDC.64 UR4, c[0x0][0x118]` | 读全局内存描述符，后面的 LDG / STG（`.E`）要用 | uniform（整个 warp 只算一份） | 常量 bank → UR4、UR5 |
| 9 | `IMAD.WIDE R2, R4, R5, c[0x0][0x168]` | R2:R3 = x + i × 4，即 &x[i]；64 位地址占两个寄存器 | fma | → R2、R3 |
| 10 | `IMAD.WIDE R4, R4, R5, c[0x0][0x170]` | R4:R5 = &y[i] | fma | → R4、R5 |
| 11 | `LDG.E.CONSTANT R2, [R2.64]` | 读 x[i]；`const __restrict__` 让编译器走只读路径 | lsu → L1TEX → L2 → HBM | → R2 |
| 12 | `LDG.E R7, [R4.64]` | 读 y[i] | lsu → L1TEX → L2 → HBM | → R7 |
| 13 | `FFMA R7, R2, c[0x0][0x164], R7` | R7 = x[i] × a + y[i]，a 在 `c[0x0][0x164]` | fma（FP32 单元，两拍） | R2、R7、常量 bank → R7 |
| 14 | `STG.E [R4.64], R7` | 把结果写回 y[i] | lsu → L1TEX → L2 | R7 → 存储 |
| 15 | `EXIT` | 线程结束 | 分支 | — |

Table: SAXPY 的 15 条 SASS：执行部件、寄存器与存储

一个线程（block 3 的 warp 1、lane 5）的寄存器依次存过什么、参数放在哪、两条 LDG 和一条 STG 走过哪些存储：

![SAXPY 的一个 lane：寄存器里依次存过什么、参数在常量 bank 里、LDG / STG 走过哪些存储](/img/in-post/gpu-architecture-and-roofline-saxpy-registers.svg)

{% include anim.html name="gpu-architecture-and-roofline-saxpy-steps" title="SAXPY 的一个 lane 逐条执行 SASS 的逐步演示（block 3、warp 1、lane 5，x[805]、y[805] 取示意值）" %}

第 11–14 条之间发生的事，按时间顺序：

```mermaid
%% SAXPY 的 warp 1 两条 LDG 的往返：调度器不等，转去发其他 warp；数据写回寄存器、清掉记分板标记后才发 FFMA
sequenceDiagram
    participant SCH as warp 调度器
    participant RF as 寄存器文件与记分板
    participant LSU as LSU
    participant L1 as L1TEX
    participant L2 as L2
    participant HBM as HBM
    participant FP as FP32 单元
    SCH->>LSU: warp 1 的 LDG（读 x#91;i#93;）
    SCH->>RF: R2 标为未就绪
    SCH->>LSU: warp 1 的 LDG（读 y#91;i#93;）
    SCH->>RF: R7 标为未就绪
    Note over SCH: warp 1 的 FFMA 要读 R2、R7，发不出；转去发其他 warp 的指令
    LSU->>L1: 32 个连续地址合并成 4 个 32 字节 sector
    L1->>L2: 第一次读，L1 未命中
    L2->>HBM: L2 也未命中，读 DRAM
    HBM-->>L2: 数据（约 400–800 周期后）
    L2-->>L1: 数据
    L1-->>RF: 写进 R2、R7，清掉未就绪标记
    SCH->>FP: warp 1 的 FFMA
    FP-->>RF: 结果写进 R7
    SCH->>LSU: warp 1 的 STG
    LSU->>L1: 写 y#91;i#93;
    L1->>L2: 写进 L2，之后由 L2 写回 HBM
```

**说明**：

- 15 条里真正处理数据的只有两条 LDG、一条 FFMA 和一条 STG，其余都在算下标、地址和边界。每个元素 2 FLOP，读 8 字节、写 4 字节，算术强度 $$I = 2 / 12 \approx 0.17$$ FLOP/B，远低于 A100 的 ridge point 156，所以 SAXPY 是 memory-bound，耗时由 HBM 带宽决定（[第六章](#1-算术强度)）。
- 用到的存储：每个线程私有的寄存器、整个 kernel 共用的常量 bank、经过 L1TEX 和 L2 的 HBM。shared memory 没有用到，因为线程之间不交换数据。
- 一个 warp 等 LDG 的几百个周期里，同一个调度器的其他驻留 warp 接着发指令（[逐周期图](#3-每个-sm-为什么是-4-个-warp-调度器)）。SAXPY 每个 warp 只有一次长等待，前后的独立指令很少，能不能把 HBM 延迟藏住主要看驻留的 warp 够不够多；这里 occupancy 100%，每个调度器有 16 个 warp 可以轮换。

## 六、Roofline 模型

### 1. 算术强度

任何一段计算都可以用两个数字刻画：做了多少浮点运算 $$F$$（FLOPs），从 HBM 搬了多少字节 $$B$$。两者之比叫**算术强度**（arithmetic intensity）：

$$
I = \frac{F}{B} \quad \text{（FLOP/byte）}
$$

它是这段计算的内在属性，只和算法有关，与硬件无关。算 $$B$$ 时取**最小必要流量**：输入各读一次、输出各写一次，中间结果假设全部留在片上。这样得到的 $$I$$ 是这个算法能达到的**最高**算术强度；实际实现如果多读了几遍（比如 naive GEMM），$$I$$ 只会更低。

### 2. 两条屋顶

一块 GPU 用两个数字刻画：峰值算力 $$P_{peak}$$（FLOP/s）和 HBM 带宽 $$BW$$（byte/s）。一段算术强度为 $$I$$ 的计算，它在这块 GPU 上能达到的算力有两个上界：

- 算力上界：无论如何不能超过 $$P_{peak}$$；
- 带宽上界：每秒最多搬 $$BW$$ 字节，每字节最多支撑 $$I$$ 次运算，所以每秒最多 $$I \cdot BW$$ 次运算。

两者取小：

$$
P_{attainable}(I) = \min(P_{peak},\ I \cdot BW)
$$

在横轴为 $$I$$、纵轴为可达算力、双对数坐标的图上，$$I \cdot BW$$ 是一条斜率为 1 的斜线，$$P_{peak}$$ 是一条水平线，两条线拼成一个屋顶的形状，这就是 Roofline（Williams 等 2009）。斜线部分叫带宽屋顶，水平部分叫算力屋顶。

等价地写成时间：一段计算的理论最短时间是

$$
T = \max\left(\frac{F}{P_{peak}},\ \frac{B}{BW}\right)
$$

两项谁大谁是瓶颈。这个式子是本系列所有"理论下界"的来源。

### 3. 拐点：ridge point

两条屋顶的交点满足 $$I \cdot BW = P_{peak}$$，即

$$
I_{ridge} = \frac{P_{peak}}{BW}
$$

代入 A100 BF16 Tensor Core：$$312 / 2.0 \approx 156$$ FLOP/byte。也就是说，在 A100 上**每从 HBM 读一个字节，至少要做 156 次 BF16 运算，才有可能把 Tensor Core 喂饱**；做不到这么多，瓶颈就是带宽，Tensor Core 有多快都没用。

同一块卡上，用不同的执行单元有不同的算力屋顶，因此有不同的 ridge point。A100 上不走 Tensor Core、只用 FP32 CUDA Core 时，$$19.5 / 2.0 \approx 10$$ FLOP/byte。H100 的 BF16 ridge 是 $$989 / 3.35 \approx 295$$，FP32 CUDA Core 约 $$67 / 3.35 \approx 20$$。

注意 ridge point 的趋势：从 A100 到 H100，算力提高了 3.2 倍，带宽只提高了 1.7 倍，ridge 从 156 抬到 295。**每一代硬件都让更多的算子变成 memory-bound**。这是为什么 kernel 融合越来越重要——不是因为算力不够，而是因为算力太多了、带宽跟不上。

### 4. 四个例子

现在回答[总纲](/gpu-kernel-engineering.html)提出的核心问题。

**BF16 elementwise 加法** $$y = x + b$$，每个元素读 $$x$$、读 $$b$$、写 $$y$$，共 6 字节，做 1 次加法：

$$
I = \frac{1}{6} \approx 0.17 \text{ FLOP/byte}
$$

距 A100 的 ridge 156 差三个数量级，这是彻底的 memory-bound；即便和 FP32 CUDA Core 的 ridge 10 比也差 60 倍。它的理论时间就是字节数除以带宽：$$x$$、$$b$$、$$y$$ 各 1 GiB（$$2^{29}$$ 个元素）时流量 3 GiB，在 A100 上 $$3 \times 2^{30} / 2.0 \times 10^{12} \approx 1.61$$ ms。**无论做什么优化，这个 kernel 都不可能快于 1.61 ms**；能做的只是让它接近这个数——[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)的全部内容。

**RMSNorm**，一行 $$d = 4096$$ 个 BF16 元素，读 8 KiB、写 8 KiB，每个元素约做 4 次运算（平方、累加、乘 rsqrt、乘权重）：

$$
I \approx \frac{4 \times 4096}{16384} = 1 \text{ FLOP/byte}
$$

仍然是 memory-bound。8192 行时 128 MiB 流量，A100 理论时间约 67 µs。它比 elementwise 多了一个跨行的 reduction，需要 shared memory 或 warp shuffle，但性能目标不变：跑到带宽上限，见[《共享内存与 reduction》的「RMSNorm：读一次写一次」一节](/shared-memory-reduction-and-softmax.html#1-rmsnorm读一次写一次)。

**attention decode**，Llama-3-8B（32 层、8 个 KV 头、32 个 Q 头、$$d_{head} = 128$$）生成一个 token，上下文长 $$s$$。每层要读全部 KV cache：$$2 \times 8 \times 128 \times 2 = 4$$ KiB 每 token 每层，32 层共 128 KiB 每 token；每层算量是 $$QK^T$$ 和 $$PV$$ 各 $$2 \times 32 \times 128 \times s$$，合计 $$4 \times 4096 \times s$$。两者相除：

$$
I = \frac{4 \times 4096 \cdot s}{4096 \cdot s} = 4 \text{ FLOP/byte}
$$

这个 4 恰好是 GQA 的分组数（32 个 Q 头共享 8 个 KV 头）；MHA 时是 1。要注意 batch **不会**像权重 GEMM 那样线性抬高它：每个请求有自己的 KV，batch 加大时 FLOPs 与 KV 字节一起乘 $$B$$，比值不变——只有多个请求共享同一段 KV（前缀共享）时才会涨。所以 decode attention 的算术强度通常在 1–8 之间。$$s = 4096$$ 时 KV 读取 512 MiB，A100 理论 268 µs，memory-bound。这也解释了 PagedAttention 和各种 decode kernel 的优化方向都是"每读一次 KV 尽量多用"，见[《Attention Kernel——FlashAttention 与 PagedAttention》的 decode 一节](/attention-kernels-flashattention-and-pagedattention.html#2-decodeq-只有一行每-token-读全部-kv)。

**GEMM** $$4096 \times 4096 \times 4096$$，BF16：

$$
F = 2 \times 4096^3 \approx 137.4 \text{ GFLOP}, \quad B_{min} = 3 \times 4096^2 \times 2 = 96 \text{ MiB} \approx 100.7 \text{ MB}
$$

$$
I = \frac{2 \cdot 4096^3}{3 \cdot 4096^2 \cdot 2} = \frac{4096}{3} \approx 1365 \text{ FLOP/byte}
$$

远在 ridge 156 右侧，compute-bound。理论时间由算力决定：$$137.4 \times 10^9 / 312 \times 10^{12} \approx 0.44$$ ms，而搬 100.7 MB 只要 50 µs。如果不用 Tensor Core、只用 FP32 CUDA Core，则 $$137.4 / 19.5 \approx 7.0$$ ms。这就是[《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html)和[《Tensor Core、CUTLASS 与 CuTe》](/tensor-cores-cutlass-and-cute.html)的目标：从 naive 的几十甚至上百毫秒，走到 0.44 ms 的某个百分比。

四个例子放到一张 Roofline 图上（A100，双对数坐标，示意）：

![四个例子在 A100 Roofline 图上的位置](/img/in-post/2026-05-11-gpu-architecture-and-roofline-four-examples.svg)

三个 memory-bound 的点都落在斜线上，它们的"可达算力"分别只有 0.34、2、8 TFLOPS——不是因为 kernel 写得差，而是这类计算在这块卡上就只能这么快。只有 GEMM 落在水平屋顶上。

### 5. GEMM 什么时候才真的 compute-bound

$$I \approx 1365$$ 这个数有一个前提：**三个矩阵各从 HBM 读写一次**。这要求 $$C$$ 的每个元素只算一次、$$A$$ 的每一行和 $$B$$ 的每一列在片上被复用 4096 次。实际实现做不到把整个矩阵放进片上，只能分块：一个 block 负责 $$C$$ 的一个 $$BM \times BN$$ 的 tile，沿 $$K$$ 方向每次把 $$A$$ 的 $$BM \times BK$$、$$B$$ 的 $$BK \times BN$$ 装进 shared memory。这时每个 block 从全局内存读的数据是 $$(BM + BN) \cdot K$$ 个元素，所有 block 加起来是

$$
B_{tiled} = M \cdot N \cdot K \cdot \left(\frac{1}{BM} + \frac{1}{BN}\right) \text{ 个元素}
$$

比 naive 实现（每个输出元素独立读 $$2K$$ 个数，共 $$2MNK$$ 个元素）少了两个数量级（$$BM = BN$$ 时恰好少 $$BM$$ 倍，推导见[《GEMM——从 naive 到分块》的「分块把算术强度变成一个可设计的参数」一节](/gemm-from-naive-to-tiled.html#1-分块把算术强度变成一个可设计的参数)）；但对全局内存的算术强度只有几十 FLOP/byte 的量级，**仍然低于 156**。代入 4096³、$$BM = BN = 128$$、BF16 算一遍：

- 读取量：$$4096^3 \times 2 / 128 = 2^{30}$$ 个元素，即 2 GiB。
- 算术强度：$$137.4\ \text{GFLOP} / 2.15\ \text{GB} \approx 64$$ FLOP/byte，低于 156。
- 2 GiB 全走 HBM 要 $$2.15\ \text{GB} / 2.0\ \text{TB/s} \approx 1.07$$ ms，比 0.44 ms 的算力时间长。

也就是说，如果 tile 之间完全没有数据共享，128×128 的分块 GEMM 在 A100 上依然是 memory-bound。它在实践中能跑到 compute-bound，靠的是 L2：同时运行的 block 中有很多读的是 $$A$$ 的同一行块或 $$B$$ 的同一列块，40 MB 的 L2 把这些重复读取拦在了 HBM 之外，实际 HBM 流量远小于 $$B_{tiled}$$。

这给出一个重要结论，[《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html)会反复用到：**GEMM 是 compute-bound 不是天然的，而是 tile 足够大、片上复用足够多、并且 block 调度顺序对 L2 友好的结果**。小矩阵、瘦矩阵（decode 时 $$M = $$ batch size 只有几十）、或者 tile 太小，GEMM 都会滑回带宽屋顶。

### 6. 离屋顶多远：两个利用率

Roofline 给出上界，实际 kernel 离上界多远需要两个比值：

$$
\text{带宽利用率} = \frac{B / T_{actual}}{BW}, \qquad \text{算力利用率} = \frac{F / T_{actual}}{P_{peak}}
$$

一个 memory-bound kernel 的目标是带宽利用率，一个 compute-bound kernel 的目标是算力利用率；另一个比值不重要。

对 memory-bound kernel，**带宽利用率到 85–90% 就是终点**。HBM 的标称带宽是接口的理论峰值，刷新、读写切换、bank 冲突、地址映射不均等因素使得即便是精心写的 `cudaMemcpy` 设备内拷贝也通常只能达到标称值的 90% 左右。一个 elementwise kernel 跑到 A100 上 1.7–1.8 TB/s 的有效带宽，就已经没有什么可以做的了，剩下的路只有减少字节数——融合、换精度、不写中间结果。

对 compute-bound kernel，Tensor Core 的利用率通常低一些：cuBLAS 在大方阵上一般能达到 BF16 峰值的 70–85%（受功耗降频、tile 边界浪费、流水线填充和排空影响），手写 GEMM 能到 cuBLAS 的 80–90% 已经是很好的成绩。所以对 4096³ 的 BF16 GEMM，读者在 A100 上跑出来的 cuBLAS 数字大致应该落在 0.5–0.65 ms 之间，而不是 0.44 ms。

两个利用率都需要 $$T_{actual}$$，它的测量本身有讲究：要用 `cudaEvent` 而不是 CPU 时钟、要预热、要取多次运行的中位数，还要在两次运行之间把 L2 刷掉——否则一个 100 MB 的输入在第二次运行时有相当一部分还留在 40 MB 的 L2 里，测出来的"HBM 带宽"会超过 2.0 TB/s，让人误以为突破了屋顶。[《CUDA 编程模型与第一个 kernel》的「完整的 C++ 程序与 bench 脚手架」一节](/cuda-programming-model-and-first-kernel.html#3-完整的-c-程序与-bench-脚手架)会给出一个统一的 `bench()` 函数处理这些细节，后面所有篇的数字都用它测。

还要注意 Roofline 里的 $$B$$ 是**算法的最小流量**，而 `ncu` 报告的是**实际发生的 HBM 流量**。两者的比值是另一个有用的诊断量：如果一个 elementwise kernel 的实际流量是理论值的 2 倍，说明有一半的读取没有被 cache line 复用或者写入触发了额外的读（例如非对齐、非合并的访存模式）；如果一个 GEMM 的实际流量是理论 100.7 MB 的 5 倍，说明 tile 之间的复用不够、L2 没有拦住重复读取。单看"带宽利用率 90%"不能区分"读得又快又省"和"读得快但读了很多遍"，两个数字要一起看。

### 7. 一个可运行的 Roofline 计算器

把上面的推导写成代码，不需要 GPU：

```python title="roofline_time.py：纯 Python 的 Roofline 计算器"
# roofline_time.py —— 纯 Python，不需要 GPU
GPUS = {
    # 标称值：峰值算力 (FLOP/s) 与 HBM 带宽 (byte/s)
    "A100-fp32": {"peak": 19.5e12, "bw": 2.0e12},   # CUDA Core FP32
    "A100-bf16": {"peak": 312e12,  "bw": 2.0e12},   # Tensor Core BF16 dense
    "H100-fp32": {"peak": 67e12,   "bw": 3.35e12},
    "H100-bf16": {"peak": 989e12,  "bw": 3.35e12},
}

def roofline_time(flops, bytes_, gpu):
    """Roofline 理论时间下界：算力时间与带宽时间取较大者（秒）。"""
    t_compute = flops / gpu["peak"]
    t_memory = bytes_ / gpu["bw"]
    return max(t_compute, t_memory)

GiB = 1024 ** 3
KiB = 1024

def examples():
    # 1. BF16 elementwise: y = x + b，x/b/y 各 1 GiB（2^29 个元素），两读一写
    n = 2 ** 29
    yield "elementwise y=x+b, 3 GiB traffic", n, 3 * 2 * n, "fp32"
    # 2. RMSNorm: 8192 行 × d=4096 BF16，读 8 KiB 写 8 KiB，每元素约 4 FLOP
    rows, d = 8192, 4096
    yield "RMSNorm 8192x4096", 4 * rows * d, 2 * 2 * rows * d, "fp32"
    # 3. attention decode: Llama-3-8B，32 层、8 KV 头、d_head=128、32 Q 头，
    #    上下文 s=4096，单 token：每层读 KV 4 KiB×s，FLOPs 4·d_model·s
    s, L, d_model = 4096, 32, 4096
    yield "attention decode s=4096", 4 * d_model * s * L, 4 * KiB * s * L, "bf16"
    # 4. GEMM 4096^3 BF16：2·N^3 FLOP，三个矩阵各读/写一次
    N = 4096
    yield "GEMM 4096^3 BF16", 2 * N ** 3, 3 * N * N * 2, "bf16"

if __name__ == "__main__":
    print(f"{'kernel':<32}{'FLOPs':>10}{'bytes':>10}{'I':>9}"
          f"{'A100 (us)':>12}{'H100 (us)':>12}")
    for name, flops, bytes_, unit in examples():
        I = flops / bytes_
        ta = roofline_time(flops, bytes_, GPUS[f"A100-{unit}"])
        th = roofline_time(flops, bytes_, GPUS[f"H100-{unit}"])
        print(f"{name:<32}{flops:>10.3g}{bytes_:>10.3g}{I:>9.3g}"
              f"{ta * 1e6:>12.1f}{th * 1e6:>12.1f}")
```

输出：

| kernel | FLOPs | bytes | I | A100 (µs) | H100 (µs) |
|---|---:|---:|---:|---:|---:|
| elementwise y=x+b, 3 GiB traffic | 5.37e+08 | 3.22e+09 | 0.167 | 1610.6 | 961.6 |
| RMSNorm 8192x4096 | 1.34e+08 | 1.34e+08 | 1 | 67.1 | 40.1 |
| attention decode s=4096 | 2.15e+09 | 5.37e+08 | 4 | 268.4 | 160.3 |
| GEMM 4096^3 BF16 | 1.37e+11 | 1.01e+08 | 1.37e+03 | 440.5 | 139.0 |

Table: Roofline 计算器对几个 kernel 的输出

前三行 elementwise、RMSNorm、decode 用的是 CUDA Core 的算力屋顶（它们不走 Tensor Core），但结果与算力屋顶无关——时间全部由 bytes 决定，从 A100 换到 H100 的加速比恰好是带宽比 3.35/2.0 = 1.68。最后一行 GEMM 的时间由 FLOPs 决定，A100 到 H100 的加速比是算力比 989/312 = 3.17。**一个 kernel 换硬件后的加速比，本身就能告诉你它是哪一类**——这是一个不用 profiler 的诊断方法。

后面每一篇都会先用这个函数（或者它的手算版本）给出理论下界，再写 kernel，再解释差距。

## 七、硬件代际

本系列以 Ampere（A100，`sm_80`）为基线，代码默认 `-arch=sm_80`，Hopper 特性随文标注。读源码时会遇到四代架构的名字，各自引入了什么：

```mermaid
%% 硬件代际：Volta → Ampere → Hopper → Blackwell 各加了什么
timeline
    title 四代架构各自带来了什么
    2017 Volta V100 sm_70 : 第一代 Tensor Core，FP16 输入 FP32 累加
                          : 独立线程调度，warp 内不再隐式同步
    2020 Ampere A100 sm_80 : 第三代 Tensor Core，新增 BF16 与 TF32
                           : cp.async 异步拷贝，global 直达 shared
                           : 312 TFLOPS BF16，2.0 TB/s，ridge 156
    2022 Hopper H100 sm_90 : TMA 硬件搬 tile，wgmma 异步矩阵指令
                           : thread block cluster 与 DSMEM
                           : FP8；989 TFLOPS BF16，3.35 TB/s，ridge 295
    2024 Blackwell B200 sm_100 : 第五代 Tensor Core，tcgen05 指令与 TMEM
                               : FP4 与 FP6
                               : HBM3e 约 8 TB/s
```

**Volta（V100，2017，`sm_70`）**。第一代 Tensor Core（只支持 FP16 输入、FP32 累加），从此 GPU 的矩阵算力与标量算力分道扬镳。另一个影响深远的改动是**独立线程调度**（independent thread scheduling）：warp 内每个线程有自己的 PC 和调用栈，分歧的分支可以交错执行而不是严格串行到重汇合点。这带来了一个后果：Volta 之前默认成立的"warp 内线程隐式同步"不再成立，需要显式 `__syncwarp()`，用 `__shfl_sync` 等带 `_sync` 后缀和 mask 参数的新版 warp 原语。读 2017 年之前的 CUDA 代码时要注意这一点。

**Ampere（A100，2020，`sm_80`）**。第三代 Tensor Core，新增 BF16、TF32 输入和 FP64 矩阵运算；2:4 结构化稀疏（本系列不用稀疏算力）。对 kernel 写法影响最大的是 **`cp.async`**：从全局内存到 shared memory 的异步拷贝，不经过寄存器，配合异步 barrier（`cp.async.wait_group`、`mbarrier`）实现"一边算这一块、一边搬下一块"的多级流水线，取代了之前"先 load 到寄存器再 store 到 shared memory"的两步走。L2 增大到 40 MB，shared memory 每 SM 最大 164 KB。

**Hopper（H100，2022，`sm_90`/`sm_90a`）**。变化最大的一代，几乎重写了高性能 GEMM 的写法：

- **TMA**（Tensor Memory Accelerator）：一条指令让专用硬件把一个多维 tensor 的 tile 从全局内存搬到 shared memory（或反向），地址计算、边界处理、swizzle 都由硬件做，单个线程发起，不占用其他线程的指令槽；
- **wgmma**（warpgroup MMA）：Tensor Core 指令从 warp 级升为 4 个 warp 组成的 warpgroup 级，形状 `m64nNk16`（N 最大 256），**异步**执行，操作数可以直接从 shared memory 读，配合 TMA 形成"生产者 warp 搬数据、消费者 warpgroup 算矩阵"的 warp specialization 模式；
- **thread block cluster** 与**分布式 shared memory**（DSMEM）：多个 block 组成 cluster，可以直接读写彼此的 shared memory，在 block 之上多了一个协作层级；
- **FP8**（E4M3/E5M2）Tensor Core，约 1979 TFLOPS dense；shared memory 每 SM 最大 228 KB；L2 50 MB；HBM3 3.35 TB/s。

FlashAttention-3、CUTLASS 3.x 的 Hopper GEMM、DeepGEMM 都建立在 TMA + wgmma + warp specialization 之上，见[《Tensor Core、CUTLASS 与 CuTe》的「Hopper：TMA、wgmma 与 warp specialization」一节](/tensor-cores-cutlass-and-cute.html#五hoppertmawgmma-与-warp-specialization)和[《Attention Kernel——FlashAttention 与 PagedAttention》的「FlashAttention-2 与 FlashAttention-3」一节](/attention-kernels-flashattention-and-pagedattention.html#四flashattention-2-与-flashattention-3)。

**Blackwell（B200，2024/2025，`sm_100`）**。三处变化：

1. 第五代 Tensor Core，新增 FP4、FP6 精度。
2. Tensor Core 指令再次改写为 `tcgen05` 系列，引入独立于寄存器和 shared memory 的 Tensor Memory（<span class="inline-tip" data-tip="Tensor Memory，Tensor Core 专用的片上存储">TMEM</span>）存放累加器，MMA 由单个线程发起、以 CTA pair 为单位执行。
3. 双 die 封装，HBM3e 带宽约 8 TB/s。

它的编程模型与 Hopper 差异很大，本系列只在提到多架构适配时点到为止，不展开。

四代的共同趋势可以用 Roofline 的语言概括：算力屋顶每代抬高 2–3 倍，带宽屋顶每代抬高不到 2 倍，ridge point 持续右移；硬件用越来越多的**异步**机制（cp.async → TMA、mma.sync → wgmma → tcgen05）让搬数据和算矩阵重叠，因为只有重叠才能同时接近两条屋顶。

## 八、工具链地图

写 kernel 会接触到一串工具。先看源码变成机器码、再跑起来的路径，每个工具都挂在这条路径的某一站上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 290}}}%%
%% 工具链地图：nvcc、PTX、SASS、Nsight Systems、Nsight Compute 各看什么
flowchart TB
    classDef tool fill:#f3f4f6,stroke:#6b7280,stroke-dasharray:4 3
    CU[".cu 源码"] -->|"nvcc 前端"| PTX["<b>PTX</b><br/>虚拟 ISA，与具体 GPU 无关"]
    PTX -->|"ptxas"| SASS["<b>SASS</b><br/>sm_80 真实机器码"]
    SASS --> FAT["<b>fat binary</b><br/>几代架构的 SASS + 一份 PTX"]
    FAT -->|"加载；遇到没有对应 SASS 的新 GPU<br/>驱动 JIT 编译 PTX"| RUN["在 GPU 上执行"]
    PTX -.-> T1["<b>nvcc -ptx：编译器有没有发出想要的指令</b><br/>ld.global.v4 / cp.async / mma.sync / ldmatrix"]:::tool
    SASS -.-> T2["<b>看 SASS 的工具</b><br/>• -Xptxas -v：寄存器数、shared、spill 字节<br/>• cuobjdump -sass / nvdisasm：最终指令序列、控制流图"]:::tool
    RUN -.-> T3["<b>看运行过程的工具</b><br/>• nsys：kernel 之间的间隙、launch 开销、CPU/GPU 重叠<br/>• ncu：单 kernel 的带宽/算力利用率、occupancy、stall 原因<br/>• compute-sanitizer：越界、未初始化读、竞争"]:::tool
```

| 工具 / 产物 | 它是什么 | 看什么 |
| --- | --- | --- |
| `nvcc` | CUDA 编译器驱动 | `-arch=sm_80` 选择目标；`-Xptxas -v` 打印每个 kernel 的寄存器数、shared/spill 字节数 |
| `PTX` | 虚拟 ISA，与具体 GPU 无关的中间表示 | `nvcc -ptx` 生成<br/>检查编译器是否发出了想要的指令（`ld.global.v4`、`cp.async`、`mma.sync`、`ldmatrix`）<br/>Triton 的输出也是 PTX |
| `SASS` | 真实机器码，每代架构不同 | PTX 经 `ptxas` 汇编而来；寄存器分配、指令调度、是否有 spill（`LDL` / `STL`）都只有在这一层才能看到 |
| `cuobjdump -sass` | 从可执行文件 / `.cubin` 反汇编 SASS | 快速查看最终指令序列；`-ptx` 可同时导出 PTX |
| `nvdisasm` | 对 `.cubin` 反汇编并可输出控制流图 | 分析分支结构、循环体、指令延迟标注 |
| `nsys`（Nsight Systems） | 系统级时间线 | kernel 之间的间隙、launch 开销、CPU 与 GPU 的重叠、`memcpy`、多 stream 并发；回答「时间花在哪个 kernel / 哪段等待上」 |
| `ncu`（Nsight Compute） | 单 kernel 剖析器 | 带宽利用率、算力利用率、occupancy、warp stall 原因、L1/L2 命中率、bank conflict、自带 Roofline 图；回答「这个 kernel 为什么慢」 |
| `compute-sanitizer` | 内存与竞争检查 | 越界访问、未初始化读、遗漏 `__syncthreads()` 导致的竞争 |

Table: CUDA 工具链：各工具看什么

> [!NOTE] Java 经验参照：字节码 JIT 与 PTX JIT
> `.class` 里的字节码与具体 CPU 无关，HotSpot 先解释执行，再在运行时把执行频繁的热点代码编译掉；PTX 也与具体 GPU 无关，遇到 fat binary 里没有对应 SASS 的 GPU 时由驱动把它编成 SASS。对得上的是「中间表示可移植，真实机器码在目标机器上生成」。对不上的有两处：CUDA 的常规做法是编译时就用 `-gencode` 把目标架构的 SASS 生成好，驱动 JIT 只是缺 SASS 时的兜底，不按热点挑代码；驱动编出的二进制会自动缓存到磁盘（Linux 默认 `~/.nv/ComputeCache`，`CUDA_CACHE_PATH` 可改），之后的运行直接复用。

看 `-Xptxas -v` 的输出是[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html)写完第一个 kernel 后要做的第一件事，`ncu` 是[《剖析、测试与贡献——把 kernel 做成产品》](/kernel-profiling-testing-and-contribution.html#四nsight-compute看-kernel-内部)的主角。

## 九、系统层与 kernel 层的边界

### 1. 时间线上的间隙与色块

一个训练或推理程序慢，瓶颈可能在很多地方：Python 解释器、框架的 dispatch、kernel launch 的固定开销（每次几微秒）、`cudaStreamSynchronize` 或 `.item()` 造成的等待、多卡通信、数据加载。这些属于**系统层**，在 `nsys` 的时间线上表现为 GPU 空闲的间隙：

![nsys 时间线上的 GPU 空闲间隙](/img/in-post/2026-05-11-gpu-architecture-and-roofline-nsys-idle-gaps.svg)

系统层的解决手段是 CUDA Graph、算子融合减少 launch 次数、异步化、流水线——都不需要打开任何一个 kernel。本系列不讨论它们。

本系列讨论的是时间线上那些**实心的色块**：kernel 从开始到结束的这段时间里发生了什么。在这个范围内，Roofline 给出瓶颈只有两类：

- **memory-bound**：$$I < I_{ridge}$$，时间由字节数决定。优化目标是带宽利用率，手段是 coalescing、向量化、减少字节数（融合、低精度）、足够的 in-flight 请求；
- **compute-bound**：$$I > I_{ridge}$$，时间由 FLOPs 决定。优化目标是算力利用率，手段是用上 Tensor Core、把数据搬运隐藏在计算后面、减少非矩阵指令的占比。

还有第三种情况，它不是一类新的瓶颈，而是前两类都没有触及：**latency-bound**。kernel 的 occupancy 太低、每个 warp 的 in-flight 访存太少、或者 grid 太小填不满 108 个 SM，导致 SM 大部分时间在等——既没有把带宽用满，也没有把算力用满。它在 Roofline 图上的表现是**这个点悬在两条屋顶下方很远的地方**，带宽利用率和算力利用率都很低。诊断它靠 `ncu` 的 occupancy 与 warp stall 指标，解决它靠提高并行度：更多的 block、更少的寄存器、一次发出更多独立的 load。[《CUDA 编程模型与第一个 kernel》的第一个 kernel](/cuda-programming-model-and-first-kernel.html#5-结果应该落在哪里为什么跑不满)和[《GEMM——从 naive 到分块》的 naive GEMM](/gemm-from-naive-to-tiled.html#三v1naive每线程一个输出) 都是它的典型案例。

### 2. 一张诊断决策图

把第六章的 Roofline、两个利用率、实际流量与理论流量之比，和上面的三类情况串起来，就是本系列的方法论：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "nodeSpacing": 10, "padding": 10}}}%%
%% 诊断决策图：从 Roofline 位置到该查哪个指标
flowchart TD
    classDef mb fill:#dbeafe,stroke:#1d4ed8
    classDef cb fill:#ffedd5,stroke:#c2410c
    classDef done fill:#dcfce7,stroke:#15803d
    classDef fix fill:#fef9c3,stroke:#a16207
    A["<b>1. 算 F 和 B</b><br/>• F：FLOPs<br/>• B：最小字节数<br/>• I = F / B"] --> R{"I 与 ridge 比"}
    R -->|"I < ridge"| M["<b>memory-bound</b><br/>目标：带宽利用率 85–90%"]:::mb
    R -->|"I > ridge"| C["<b>compute-bound</b><br/>目标：Tensor Core 利用率 70–85%"]:::cb
    M --> T["<b>2. 用 cudaEvent 测 T_actual</b><br/>• 测法：预热、中位数、L2 flush<br/>• 算带宽利用率、算力利用率<br/>• 算实际流量 / 理论流量"]
    C --> T
    T -->|"对应利用率<br/>已接近上限"| D1["<b>到屋顶了</b><br/>• 只能减字节 / 减 FLOP<br/>• 融合、低精度<br/>• 不写中间结果"]:::done
    T -->|"两个利用率<br/>都低"| D2["<b>latency-bound</b><br/>• 提高 occupancy、ILP<br/>• 更多 block 填满 SM"]:::fix
    T -->|"实际流量<br/>≫ 理论流量"| D3["<b>访存模式问题</b><br/>• coalescing<br/>• tile 复用<br/>• L2 友好的 block 顺序"]:::fix
    T -->|"算力利用率低<br/>但流量正常"| D4["<b>搬运没藏在计算后面</b><br/>• 流水线<br/>• 异步拷贝<br/>• 减少非 MMA 指令"]:::fix
```

**先算字节数和 FLOPs，得到理论时间；再测；差距如果在带宽或算力利用率上，按对应的手段优化；如果两个利用率都低，先解决 latency**。

## 十、本文小结

这一篇没有写任何完整的 kernel，但建立了后面各篇都要用的坐标系：

- CPU 用晶体管买单线程延迟（分支预测、OoO、大 cache），GPU 用晶体管买吞吐（ALU、寄存器），并用零开销的 warp 切换代替 OoO 来隐藏延迟；所有驻留 warp 的状态同时住在寄存器文件里，因此驻留数受寄存器总量硬性限制（occupancy）；
- 硬件组织工作的两种批量：**warp**（32 个 lane 执行同一条指令，SIMT；每个 lane 在寄存器文件里有自己的一列槽位；分歧串行、访存按 warp 合并）和 **block**（分派到一个 SM 的单位，不迁移；block 内可共用 SM 的 shared memory，block 之间独立无序）；调度分两级：全局调度器把 block 分派到 SM，SM 内的 warp 调度器逐周期发射 warp 的指令；硬件四层（整卡 → SM → warp → lane）对应编程模型的 grid → block →（warp）→ thread；
- SM 是基本单元，A100 有 108 个、H100 有 132 个；每 SM 分成 4 个 partition，各有一个 warp 调度器、64 KB 寄存器文件、16 个 FP32 单元和 1 个 Tensor Core，合计 64 个 FP32 CUDA Core（H100 是 128 个）、4 个 Tensor Core、256 KiB 寄存器、最多 64 个驻留 warp；CUDA Core 是一个 FP32 执行单元、不是独立的核心，一条 FFMA 在 16 个单元上分两拍；warp 驻留后固定在一个 partition 上，4 个调度器各管一组；分歧的分支串行执行；
- 内存层次与作用域一一对应：寄存器（thread 私有，~0 周期）→ shared/L1（block 共享，~20–30 周期，每 SM 每周期 128 B）→ L2（整卡共享，~200 周期，数 TB/s）→ HBM（~400–800 周期，2.0 / 3.35 TB/s）；前三级是 GPU die 上的 SRAM，HBM 是 die 之外、同一封装内的 DRAM 堆栈；shared 的总带宽比 HBM 高一个数量级，是数据复用的场所；每个 block 用多少 shared memory 由程序声明，用得越多同时驻留的 block 越少，线程之间靠「写、`__syncthreads()`、读」交换数据；
- 一个 SAXPY kernel 的 15 条 SASS 用到了上面所有部件：S2R、IMAD、ISETP 算下标和边界，参数从常量 bank 读，LDG 经 L1TEX、L2 从 HBM 取数，FFMA 在 FP32 单元上算，STG 写回；等 LDG 时调度器转去发其他 warp；
- Tensor Core 是 SM 内与 CUDA Core 并列的执行单元，一条指令做一个小矩阵乘加，A100 每 SM 每周期 1024 次 dense BF16 FMA，是 CUDA Core 的 16 倍；
- Roofline：$$I = F / B$$，$$T = \max(F / P_{peak}, B / BW)$$，ridge $$= P_{peak} / BW$$；A100 BF16 156、FP32 约 10，H100 BF16 295；每代硬件 ridge 都右移，更多算子变成 memory-bound；
- elementwise（$$I = 1/6$$）、RMSNorm（$$I \approx 1$$）、decode attention（$$I \approx 4$$）在 ridge 左侧，时间由字节数决定，目标是 85–90% 的带宽利用率；GEMM 4096³（$$I \approx 1365$$）在右侧，时间由 FLOPs 决定，但只有 tile 足够大、L2 复用足够时才真正 compute-bound；
- latency-bound 是 occupancy 或并行度不足的特殊情况，在 Roofline 上表现为两条屋顶都没碰到；
- 系统层的开销（Python、launch、同步）不在本系列范围内；kernel 内部只有 memory 与 compute 两类瓶颈，都要量化到字节和 FLOP；
- 工具链：nvcc → PTX → SASS；`cuobjdump -sass` / `nvdisasm` 看指令，`nsys` 看时间线，`ncu` 看单 kernel 的利用率与 stall 原因。

硬件基线数字（标称值，全系列一致）：

| | A100 SXM 80GB | H100 SXM 80GB |
|---|---|---|
| SM 数 | 108 | 132 |
| 每 SM warp 调度器 | 4 | 4 |
| 每 SM 最大驻留线程 | 2048（64 warps） | 2048（64 warps） |
| 每 SM 寄存器文件 | 256 KB | 256 KB |
| 每 SM L1/shared 合计 | 192 KB（shared ≤ 164 KB） | 256 KB（shared ≤ 228 KB） |
| L2 | 40 MB | 50 MB |
| HBM | 80 GB HBM2e，约 2.0 TB/s | 80 GB HBM3，约 3.35 TB/s |
| FP32（CUDA Core） | 19.5 TFLOPS | 约 67 TFLOPS |
| TF32 Tensor Core（dense） | 156 TFLOPS | 约 495 TFLOPS |
| BF16/FP16 Tensor Core | 312 TFLOPS | 约 989 TFLOPS |
| FP8 Tensor Core | — | 约 1979 TFLOPS |
| ridge point（BF16） | 156 FLOP/byte | 295 FLOP/byte |
| ridge point（FP32） | 约 10 FLOP/byte | 约 20 FLOP/byte |
| warp 大小 | 32 | 32 |
| shared bank | 32 个 × 4 B | 同 |
| 每 SM 每周期 shared 带宽 | 128 B | 同 |

Table: A100 与 H100 的硬件基线数字

四个例子的算术强度与理论时间（Roofline 下界，非实测）：

| kernel | FLOPs | bytes | I（FLOP/byte） | 类型 | A100 下界 | H100 下界 |
|---|---:|---:|---:|---|---:|---:|
| elementwise y=x+b, 3 GiB | 5.4e8 | 3.2e9 | 0.17 | memory-bound | 1.61 ms | 0.96 ms |
| RMSNorm 8192×4096 BF16 | 1.3e8 | 1.3e8 | 1 | memory-bound | 67 µs | 40 µs |
| decode attn, 8B, s=4096 | 2.1e9 | 5.4e8 | 4 | memory-bound | 268 µs | 160 µs |
| GEMM 4096³ BF16 | 1.37e11 | 1.0e8 | 1365 | compute-bound | 0.44 ms | 0.14 ms |

Table: 四个 kernel 例子的算术强度与 Roofline 理论时间

下一篇[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html)进入 CUDA 编程模型：[第三章末尾那张对应图](#3-硬件层级与编程模型名字的对应)里的每个名字在代码里怎么写——`__global__`、`dim3`、内建变量、边界检查、block 与 grid 大小怎么选、二维 block 如何切成 warp——以及设备内存、stream、event、错误处理、nvcc 编译流程，然后写第一个 kernel、用 `cudaEvent` 正确计时，回答为什么一个看起来没问题的 vector add 只跑到带宽的一小部分：

> **同样是 1 GiB 的 elementwise 加法，理论下界 1.61 ms 已经算出来了；第一个 naive kernel 会离它有多远，差距来自哪里？**

## 十一、自测

1. A100 BF16 峰值 312 TFLOPS、HBM 2.0 TB/s：ridge point 是多少？一个 $$I = 40$$ FLOP/byte 的 kernel 在它上面是哪类？在 H100（989 T、3.35 TB/s）上呢？

   <details markdown="1"><summary>答案</summary>

   A100 ridge 156，40 < 156 是 memory-bound；H100 ridge 295，仍是 memory-bound且离屋顶更远——每代硬件 ridge 右移，同一个 kernel 更偏向带宽瓶颈。

   </details>

2. 一个 SM 有 256 KB 寄存器、最多 64 个驻留 warp。kernel 每线程用 128 个寄存器、block 256 线程，一个 SM 能驻留几个 block、几个 warp？占用率多少？

   <details markdown="1"><summary>答案</summary>

   每 block 寄存器 $$256 \times 128 \times 4$$ B = 128 KB，SM 放 2 个 block = 16 个 warp；占用率 $$16 / 64 = 25\%$$。寄存器是限制因素。

   </details>

3. warp 内 16 个线程走 `if`、16 个走 `else`，执行时间与无分歧比怎么变？

   <details markdown="1"><summary>答案</summary>

   两路串行执行、各用 mask 屏蔽一半 lane，时间约是无分歧的 2 倍（两段代码长度之和）；SIMT 下同一 warp 只能同时发一条指令。

   </details>

4. 寄存器、shared memory、L2、HBM 的访问延迟大约各多少周期？为什么说 shared 是“数据复用的场所”？

   <details markdown="1"><summary>答案</summary>

   约 0、20–30、200、400–800 周期；shared 每 SM 每周期 128 B，全卡合计比 HBM 带宽高一个数量级——把一块数据搬进 shared 后被 block 内多个线程反复读，是 GEMM 分块跨过 ridge 的机制。

   </details>

5. `ncu` 显示一个 kernel 的 Memory Throughput 30%、Compute Throughput 20%，它是哪类瓶颈？该看什么指标？

   <details markdown="1"><summary>答案</summary>

   两条屋顶都没碰到，latency-bound：看 achieved occupancy 与它的限制因素（寄存器 / shared / grid 大小），看 warp stall 原因（long scoreboard = 等全局访存、barrier = 等同步）；处方是提高占用率或每线程的 ILP。

   </details>

6. A100 一个 partition 有 16 个 FP32 单元，一条 warp 的 FFMA 要几拍才发完？规格里的「6912 个 CUDA Core」是 6912 个能各自执行程序的核心吗？

   <details markdown="1"><summary>答案</summary>

   2 拍：32 个 lane ÷ 16 个单元。不是：CUDA Core 是一个 FP32 执行单元，没有自己的取指、译码和调度，6912 = 108 × 64 数的是 FP32 单元；能独立挑 warp、发指令的是 108 × 4 = 432 个 warp 调度器。

   </details>

[^q0]: 由 Roofline 给出：$$T = \max(F / P_{peak},\ B / BW)$$——一段计算至少要做 $$F$$ 次 FLOP、至少要在 HBM 上搬 $$B$$ 字节，两者各除以峰值算力与峰值带宽，取大的那个就是下界。算术强度 $$I = F / B$$ 与 ridge $$= P_{peak} / BW$$ 比：低于 ridge 是 memory-bound（时间由字节数决定，目标是 85–90% 的带宽利用率），高于是 compute-bound（只有 tile 足够大、数据在 shared / L2 复用足够时才真的碰到算力顶）。A100 BF16 的 ridge 是 156、H100 是 295，每代硬件都右移——elementwise（$$I = 1/6$$）、RMSNorm（≈1）、decode attention（≈4）全是 memory-bound，只有大 GEMM（4096³ 约 1365）在右边。两条屋顶都没碰到是第三种情况：latency-bound，在飞的请求不够多，硬件在等。之所以这样算得准，是因为 GPU 用零开销的 warp 切换而不是乱序执行隐藏延迟、访存按 warp 合并成 sector、内存层次每层带宽差一个数量级。详见[第五章](#五内存层次容量带宽延迟)、[第六章](#六roofline-模型)，硬件基础在[第二](#二两种设计目标延迟与吞吐)至[四章](#四smwarp-与-simt-的硬件实现)。
