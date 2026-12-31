---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（01）：GPU 为什么这样设计——硬件结构与 Roofline"
subtitle: "Why GPUs Look the Way They Do: Architecture and the Roofline Model"
tags: [CUDA, Triton, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-05-04
---

这个系列要回答的问题是：**一个 kernel 为什么快、为什么慢，以及如何把它写到接近硬件极限**。kernel 就是交给 GPU 执行的一个函数，例如「两个数组逐元素相加」。要谈「极限」，先得知道极限在哪里。本篇不写 CUDA 代码，只把一块 GPU 拆开，看它由什么组成、怎样把工作分到各个部件上、每个部件搬数据和做乘加有多快，再用一个叫 Roofline 的模型回答：

> **在一块给定的 GPU 上，一段计算理论上最快能多快？[^q0]**

后面每一篇都先用它算出理论下界，再写 kernel，再解释差距。没有这个下界，「把 kernel 优化了 3 倍」说明不了什么：3 倍之后可能仍然离极限差 10 倍，也可能已经无路可走。

## 一、总览

本文从芯片往上讲，先结构、后模型。GPU 遇到内存等待时换一批线程接着算，所以第二到四章依次看它有哪些执行单元、工作怎样分上去、等内存时怎样换；第五章看数据放在哪几级存储，要等多久；第六章把算力和带宽合成一个判定；第七章说明哪些慢不归 kernel 管，并把全篇的部件合成一张图。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从晶体管预算到 warp 与存储层次，再用 Roofline 判定极限
flowchart TB
    C2["<b>两种设计目标（第二章）</b><br/>• 晶体管预算怎么分<br/>• 遇到一次内存等待：CPU 停等，GPU 换 warp<br/>• 一个 SM 的组成"]
    C3["<b>硬件怎么组织工作（第三章）</b><br/>• warp：32 个 lane 同一条指令<br/>• block：整块分派到一个 SM<br/>• 硬件层级与编程模型名字的对应"]
    C4["<b>warp 怎样隐藏延迟（第四章）</b><br/>• 分歧：两条路径先后执行<br/>• 要多少 warp 才盖得住一次等待<br/>• 一个 SM 能驻留多少 warp<br/>• Tensor Core 是什么、有多快"]
    C5["<b>内存层次（第五章）</b><br/>• 每一级的容量、带宽与延迟<br/>• 每一级给谁用<br/>• 容量决定分块尺寸"]
    C6["<b>Roofline 与硬件代际（第六章）</b><br/>• 算术强度、两条屋顶、ridge point<br/>• 四个例子与 GEMM<br/>• 四代硬件的 ridge"]
    C7["<b>系统层与 kernel 层的边界（第七章）</b><br/>• 慢在 kernel 之间还是里面<br/>• 诊断顺序<br/>• 执行全貌回顾"]
    C2 -->|"执行单元有了，工作怎样分上去"| C3
    C3 -->|"warp 等内存时怎么办"| C4
    C4 -->|"要等多久，看数据在哪一级"| C5
    C5 -->|"算力和带宽合成一个判定"| C6
    C6 -->|"极限知道了，哪些慢不归 kernel 管"| C7
    classDef hw fill:#e3f2fd,stroke:#1565c0
    classDef model fill:#fff3e0,stroke:#b45309
    classDef out fill:#e8f5e9,stroke:#2e7d32
    class C2,C3,C4,C5 hw
    class C6 model
    class C7 out
```

**说明**：

- **两种设计目标**：CPU 把面积花在缩短单个线程的等待上，GPU 把面积换成执行单元和寄存器，靠大量线程把等待藏起来（[第二章](#二两种设计目标延迟与吞吐)）。
- **硬件怎么组织工作**：硬件只认两种批量，warp 是 32 个线程同一条指令，block 是整块交给一个 SM 的单位（[第三章](#三硬件怎么组织工作warpblock-与-sm)）。
- **warp 怎样隐藏延迟**：一个 warp 等内存时调度器发另一个 warp 的指令；能藏住多少，取决于驻留了多少 warp、每个 warp 手里有多少活（[第四章](#四warp-怎样隐藏延迟)）。
- **内存层次**：寄存器、shared memory、L2、HBM 各多大、多快、谁能看见（[第五章](#五内存层次容量带宽延迟)）。
- **Roofline 与硬件代际**：用算术强度判断时间由字节数还是由运算次数决定，并比较四代硬件（[第六章](#六roofline-与硬件代际)）。
- **系统层与 kernel 层的边界**：时间线上的空隙不归 kernel 管，色块才是本系列的范围（[第七章](#七系统层与-kernel-层的边界)）。

本文的硬件基线是 A100 SXM 80GB，随文标注 H100 SXM 80GB 的数字。算力和带宽都是公开**标称值**的近似；本系列没有 GPU 实测数据，时间要么是推导出的理论下界，要么标明是估计。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 两种设计目标 | 晶体管预算怎么分<br/>一次内存等待：CPU 停等，GPU 换 warp<br/>一个 SM 长什么样 |
| 三 | 硬件怎么组织工作 | warp 与 SIMT<br/>block 与两级调度<br/>硬件层级与编程模型名字的对应 |
| 四 | warp 怎样隐藏延迟 | 分歧<br/>等内存时换一个 warp<br/>调度器每周期挑一个<br/>要多少个 warp<br/>能驻留多少个 warp<br/>Tensor Core |
| 五 | 内存层次 | 位置、容量、带宽与延迟<br/>每一级给谁用<br/>容量决定分块尺寸 |
| 六 | Roofline 与硬件代际 | 算术强度、两条屋顶、ridge point<br/>四个例子<br/>GEMM 什么时候才 compute-bound<br/>两个利用率<br/>计算器<br/>四代硬件的 ridge |
| 七 | 系统层与 kernel 层的边界 | 间隙与色块<br/>诊断决策图<br/>执行全貌回顾 |
| 八 | 本文小结 | 要点与基线数字 |
| 九 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、两种设计目标：延迟与吞吐

### 1. 晶体管预算怎么分

CPU 和 GPU 都由晶体管构成，差别在于同一份晶体管预算花在了什么地方，从两块芯片的版图上就能看出来：

![CPU 与 GPU 芯片版图的对比。左：CPU 几个大核心，每个核心里 ALU 只占一角，其余是分支预测、乱序调度与私有缓存（L1D 32–48 KB、L2 约 1–2 MB），底部是几十 MB 的共享 L3；右：A100 由 108 个小 SM 铺满，每个 SM 是 64 个 FP32 单元 + 4 个 Tensor Core + 256 KB 寄存器 + 192 KB L1/shared，中间一条 40 MB 的 L2，底部接 HBM](/img/in-post/gpu-cpu-vs-gpu-die-layout.svg)

左边一颗 CPU 只有几个核心，每个核心的大部分面积不是算术单元；右边一颗 A100 是 108 个几乎一样的小格子（SM，本章第 3 节展开），每个格子里主要是算术单元和寄存器。会长成这样，是因为面对「一条指令要等内存」这个共同问题，两种芯片选了两条路（图中的 **warp** 是 GPU 上一起执行的 32 个线程）：

![同一份晶体管预算，CPU 与 GPU 各花在了哪里](/img/in-post/gpu-architecture-and-roofline-budget-compare.svg)

**CPU 是延迟优化的设计。** 单线程程序里，下一条指令往往依赖上一条的结果，要快就得让每条指令少等；等待的主要来源是内存，所以缓存越大越好、预测越准越好。真正做加法和乘法的电路（ALU）只占核心面积很小的一部分，其余花在分支预测、乱序执行（out-of-order，OoO：先执行后面已经能执行的指令）和几级缓存上。

**GPU 是吞吐优化的设计。** 它假设手头有成千上万个彼此独立的线程，一个线程等内存时，硬件直接去执行另一个线程。缩短单线程等待的电路因此可以省掉，面积换成执行单元和寄存器：A100 有 6912 个 FP32 计算单元和 108 × 256 KiB = 27 MiB 的寄存器文件，与 40 MB 的 L2 同一量级，而一颗服务器 CPU 的寄存器文件只有几十 KB。

这个取舍对负载有要求：独立的工作要足够多，控制流要大体一致。矩阵乘法、逐元素运算、求和、attention 都满足；链表遍历不满足，放到 GPU 上会比 CPU 慢得多。所以后面所有 kernel 的写法都在做同一件事：**把问题组织成成千上万个形状相同的小任务**。

### 2. 遇到一次内存等待：CPU 停等，GPU 换 warp

同样是一条 load 要等内存，两边的处理放在时间轴上看：

![同一次内存等待：CPU 停下来等，GPU 换一个 warp 发指令](/img/in-post/gpu-architecture-and-roofline-wait-timelines.svg)

**说明**：

- **CPU 不能靠切线程躲开这次等待。** 线程切换由操作系统完成，要把几十个寄存器存进内存、挑下一个线程、再把它的寄存器读回来，代价是 1 到数微秒，比要躲的 100 ns 长 10 倍以上。操作系统只在等磁盘、等网络、等锁或时间片用完时才切。
- **GPU 换 warp 不花周期。** 所有驻留 warp 的寄存器同时放在寄存器文件里，换 warp 时没有东西要保存和恢复，调度器下一拍直接发另一个 warp 的指令。

代价是寄存器：每个 warp 从进驻到结束一直占着自己那份，每个线程用的寄存器越多，能同时驻留的 warp 就越少。[第四章](#5-一个-sm-能驻留多少-warp)会算这笔账。

### 3. 一个 SM 长什么样

GPU 的基本计算单元是 SM（Streaming Multiprocessor）。先看整卡：A100 有 108 个 SM，它们共享一块 40 MB 的 L2，L2 再接到 HBM。SM 之间没有直接通路，交换数据只能经过 L2 / HBM：

```mermaid
%% 图：整块 A100：108 个 SM 共享 L2，L2 接 HBM（不打开 SM 内部）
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

每个 SM 内部又分为 4 个 **partition**（NVIDIA 白皮书里叫 processing block）：一个 partition 是 SM 的四分之一，自带一个 warp 调度器、一份 64 KB 的寄存器文件、16 个 FP32 单元、16 个 INT32 单元、8 个 FP64 单元和一个 Tensor Core；4 个 partition 共用一块 192 KB 的 L1/shared memory SRAM。**warp 调度器**是 partition 里决定「下一条指令发给谁」的电路：每个周期从分给本 partition 的驻留 warp 里挑一个操作数已经就绪的，发出它的下一条指令（[第三章](#1-warp32-个线程同一条指令各自的数据)展开）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个 A100 SM 的内部：4 个 partition 各有调度器、寄存器与执行单元，共享 192 KB L1/shared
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
        L1["<b>SM 的其他部件</b><br/>• L1 / shared memory：192 KB，4 个 partition 共享<br/>• load/store 单元<br/>• SFU（exp、rsqrt …）"]:::mem
        P2 --- L1
        P3 --- L1
    end
```

规格表里的 **CUDA Core** 就是一个 FP32 执行单元，每周期接收一条 FP32 运算：加、乘，或者乘加（FFMA，一条算 2 FLOP）。它不是 CPU 意义上的「核心」，没有自己的取指、译码和调度，warp 调度器发什么指令它就算什么。一条 warp 指令有 32 个线程的数据，一个 partition 只有 16 个 FP32 单元，所以一条 FFMA 要分两拍才发完：

![一个 partition 的内部：warp 调度器、CUDA Core 与一条 FFMA 的两拍](/img/in-post/gpu-architecture-and-roofline-partition-cuda-core.svg)

**说明**：

- A100 规格里的「6912 个 CUDA Core」= 108 个 SM × 64，数的是 FP32 单元，不是 6912 个能各自跑一段程序的核心；能独立挑 warp、发指令的是 108 × 4 = 432 个 warp 调度器。
- INT32、FP64 单元和 Tensor Core 是与 FP32 单元并列的另外几种执行单元，不算在 CUDA Core 里；FP32 与 INT32 是分开的单元，可以同时执行（[NVIDIA A100 白皮书](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf)「Simultaneous Execution of FP32 and INT32 Operations」一节）。
- 剖析工具按流水线统计时，整数乘法和乘加（IMUL、IMAD）算在 FP32 乘加那条流水线（fma）里，整数加减、移位、比较算在另一条（alu）里（[Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)）。kernel 里算下标的乘法多，也会占用它。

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

FP32 峰值算力可以直接从这张表算出来：6912 个 FP32 单元，每个每周期做一次 FMA（2 FLOP），主频约 1.41 GHz：

$$
6912 \times 2 \times 1.41 \times 10^9 \approx 19.5 \text{ TFLOPS}
$$

这就是 A100 标称的 FP32 算力。H100 把每个 SM 的 FP32 单元翻倍到 128 个，SM 数增加到 132，主频提高到约 1.98 GHz，得到约 67 TFLOPS。

## 三、硬件怎么组织工作：warp、block 与 SM

一次计算要切开才能放到 108 个 SM 上。硬件只认两种批量：

1. **warp**：32 个线程一起执行同一条指令。每个线程在 warp 里占一个位置，叫 **lane**，编号 0–31。
2. **block**：一批线程作为一个整体交给某个 SM。

### 1. warp：32 个线程，同一条指令，各自的数据

SM 调度的最小单位不是线程而是 warp。32 个线程同一时刻执行同一条指令，但各用自己的寄存器和自己的数据，这叫 **SIMT**（Single Instruction, Multiple Threads，单指令多线程）。图里最后一步的 [sector](# "tip: 内存系统一次搬运的最小单位，32 字节；4 个 sector 组成一条 128 字节的 cache line")，《访存合并与 elementwise kernel》会讲：

```mermaid
%% 图：SIMT：一个 warp 的 32 个 lane 同一条指令、各自的数据；地址合并成一次事务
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

「各用自己的寄存器」是字面意思。编译器给每个线程分配同样多的寄存器，比如 40 个；32 个线程就有 32 份互不重叠的槽位，`add r3, r1, r2` 在每个 lane 上各读各的 r1、r2，各写各的 r3：

![一个 partition 的寄存器文件按 warp 分块（逻辑视图）](/img/in-post/gpu-architecture-and-roofline-register-slots.svg)

**说明**：

- 列是 lane，行是寄存器编号。每线程 40 个寄存器时，一个 warp 占 32 列 × 40 行 = 1280 个 32-bit 槽位。
- 一个 partition 有 16384 个槽位，放得下 12 个这样的块。每线程用的寄存器越多，块越大，能放的 warp 越少。
- 槽位在 block 进驻 SM 时按 warp 整块分好，block 的所有 warp 结束才释放。
- 这是逻辑视图，不代表寄存器文件在芯片上的物理排布。

写代码时，每个线程看起来是一个独立的标量程序，有自己的变量和 `if`；执行时，一个 warp 是一条 32 路宽的向量指令。所以后面几篇的性能问题大多出在「这 32 个线程是不是步调一致」上：是否走同一条分支、发出的 32 个地址是否连续。

### 2. block：硬件分派到 SM 的单位

一次启动 kernel（launch）交给硬件的是一批 **block**（硬件文档里叫 CTA，cooperative thread array），每个 block 有几十到上千个线程。硬件的全局调度器按 SM 的空闲资源把 block 逐个分派下去。**一个 block 只落在一个 SM 上，从头到尾不迁移；一个 SM 可以同时驻留多个 block**：

```mermaid
%% 图：block 分派：全局调度器把 thread block 逐个放到有空闲资源的 SM 上，一个 block 不迁移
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

block 落到 SM 之后，按线程编号每 32 个连续线程切成一个 warp，交给这个 SM 的 4 个 warp 调度器（[CUDA Programming Guide 13.2「Programming Model」](https://docs.nvidia.com/cuda/archive/13.2.1/cuda-programming-guide/01-introduction/programming-model.html)）。调度因此分两级：

![两级调度：block 分派到 SM，warp 分给 SM 内的 4 个调度器](/img/in-post/gpu-architecture-and-roofline-two-level-scheduling.svg)

**说明**：

- **第一级**决定每个 block 去哪个 SM，由全局 block 调度器完成，NVIDIA 白皮书叫它 GigaThread 引擎。
- **第二级**决定每个周期发哪个 warp 的指令，由 SM 里的 4 个 warp 调度器完成。每个 warp 固定归一个调度器管，寄存器也在那个 partition 里。

block 整块落在一个 SM 上，有两个后果：

- **block 内的线程可以协作。** 它们能共用这个 SM 里的一块片上存储（shared memory），也能互相等待。
- **block 之间彼此独立、没有顺序。** 不同 block 可能在不同 SM 上，也可能一个已经结束、另一个还没开始。正因为不保证顺序，同一份 kernel 才能不加修改地用在 108 个、132 个或者更多 SM 上。

### 3. 硬件层级与编程模型名字的对应

把前两章的部件和 CUDA 代码里的名字对上。左栏是芯片上真有的电路，右栏是代码里的名字，中间是硬件定死、程序员改不了的执行规则：

![三层结构的三栏对照（A100）：物理硬件、硬件定死的执行机制、CUDA 编程模型，warp 不是电路，也没有内建变量](/img/in-post/gpu-architecture-and-roofline-hw-sw-mapping.svg)

**说明**：

- **warp 在中间一栏**：芯片上没有「32 个 CUDA Core 绑成一组」的区域，真实存在的是 warp 调度器和它为每个驻留 warp 保存的状态。代码里也没有 warp 这个名字，但写代码的人必须时刻记着它。
- **lane 不等于 CUDA Core**：lane 是 warp 里的一个位置，32 个 lane 由 16 个 FP32 单元分两拍算完。
- 右栏的名字在代码里怎么写、怎么编号，见[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html)。

## 四、warp 怎样隐藏延迟

### 1. 分歧：两条路径先后执行

一个 warp 一次只能发一条指令。如果 32 个线程在一个 `if` 上走了不同的路，硬件只能把两条路径先后各执行一遍，每一遍让不满足条件的 lane 旁观，这叫**分歧**（divergence）：

![一个 if 的两条路径在同一个 warp 里先后执行（8 个 lane 示意）](/img/in-post/gpu-architecture-and-roofline-divergence-mask.svg)

结果是对的，时间是两条路径之和。这也是 SIMT 和 CPU 上 SIMD（单指令多数据）的区别：写 SIMD 代码的人要自己算 mask、自己处理向量里走了不同路的元素；SIMT 由编译器和硬件代劳，代码看起来是普通的标量程序，代价也因此藏了起来，从代码上看不出来。

分歧只发生在 warp 内部：如果一个 warp 的 32 个线程都走 `f`，另一个 warp 都走 `g`，就没有这个代价。代码怎么写、代价怎么算，见[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html)。

### 2. 等内存时换一个 warp

一条 warp 指令要用的数据还没回来（比如上一条是读 HBM，要等几百个周期），这个 warp 就是「未就绪」。调度器不等它，去发另一个就绪 warp 的指令：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：延迟隐藏：一个 warp 等内存时调度器发射另一个就绪 warp 的指令，而不是乱序执行
flowchart TB
    classDef rdy fill:#dcfce7,stroke:#15803d
    classDef wait fill:#fee2e2,stroke:#b91c1c
    subgraph RDY["就绪的 warp"]
        direction LR
        w2["warp 2"]:::rdy ~~~ w5["warp 5"]:::rdy ~~~ w9["warp 9"]:::rdy
    end
    subgraph WAIT["等待中的 warp（load 未返回）"]
        direction LR
        w0["<b>warp 0</b><br/>还差约 400 周期"]:::wait ~~~ w1["<b>warp 1</b><br/>还差约 350 周期"]:::wait ~~~ w3["warp 3、4、6 …"]:::wait
    end
    SCH["<b>warp 调度器</b><br/>• 每周期从就绪者里挑一个发一条指令<br/>• 零切换开销：状态都在寄存器文件里"]
    EX["<b>执行单元</b><br/>FP32 / INT32 / Tensor Core / load-store"]
    RDY --> SCH --> EX
    EX -->|"发出 load 后进入等待"| WAIT
    WAIT -.->|"数据回来 → 重新就绪"| RDY
```

硬件只在 warp 之间选择，一个 warp 内部的指令严格按程序顺序发出，没有乱序执行。电路因此简单、面积小；指令怎么排才能少等，交给编译器和写 kernel 的人。

### 3. 调度器每周期挑一个 warp

一个调度器管最多 16 个 warp，下面有 16 个 FP32 单元、16 个 INT32 单元、8 个 FP64 单元和 1 个 Tensor Core。这些资源分两类：

- **寄存器和 shared memory 在 block 进驻时分好，运行中不抢。** 分不下，这个 block 就不能进驻。它们决定能驻留多少 warp。
- **执行单元不分给哪个 warp，按周期轮流用。** 调度器每周期挑一个能发的 warp 发一条指令。能发的条件有两个：操作数已就绪，要用的执行单元这一拍空着。

下图是一个调度器连续 6 个周期的情况（指令和时序是示意）：

![存储驻留时按 warp 分好，执行单元由调度器每周期挑一个 warp 使用](/img/in-post/gpu-architecture-and-roofline-issue-cycles.svg)

**说明**：

- 换 warp 不用保存现场：每条指令带着自己的 warp 号和目标寄存器，算完写回那个 warp 的寄存器。周期 1 的 warp 0 发出 load 之后就不占任何执行单元，数据回来才重新可以被选中，就像周期 5 的 warp 16。
- 图例冒号后面的英文是剖析工具 Nsight Compute 对各种等待的叫法，[《剖析》](/kernel-profiling-from-lower-bound-to-ncu.html)会用到，这里不用记。

> [!NOTE] 为什么是 4 个调度器
> A100 一个 SM 有 64 个 FP32 单元，每周期喂满要 64 个 lane，也就是两条 warp 指令；指令流里还夹着地址计算、load 和比较，一个调度器发不过来。NVIDIA 从 Maxwell（2014）起把 SM 分成 4 份，每份有自己的调度器和一组执行单元，理由是分区简化了调度逻辑，省面积、省功耗（[GeForce GTX 750 Ti 白皮书](https://international.download.nvidia.com/geforce-com/international/pdfs/GeForce-GTX-750-Ti-Whitepaper.pdf)）。
>
> 分区以后，一个 partition 的寄存器文件只要连到自己的执行单元，一个 warp 的指令也只用自己 partition 里的单元。调度器也不是越多越好：它带着指令缓存和挑 warp 的逻辑，这些电路不做算术，多一个就多占一份本可以放 ALU 的面积。NVIDIA 没有公开为什么定在 4 个。
>
> 各代切法不完全一样：Pascal GP100 是 2 份、每份 32 个 FP32 单元；Volta 和 Ampere 是 4 份、每份 16 个，一条 FFMA 占两拍；Hopper 是 4 份、每份 32 个，一拍发完。
>
> warp 按什么规则分给 4 个调度器，NVIDIA 没有写进文档。Jia 等人对 Volta 的[微基准测试](https://arxiv.org/abs/1804.06826)（2018）测出的规律是「warp 编号 % 4」。

### 4. 要多少个 warp 才盖得住一次等待

设一次读 HBM 的延迟是 $$L$$ 个周期，一个 warp 在两次等待之间能发 $$k$$ 条指令。要让调度器在这 $$L$$ 个周期里每拍都有活干，需要的 warp 数约为

$$
W = \frac{L}{k}
$$

代入 A100 的数：

1. 延迟按 600 ns 估算，主频 1.41 GHz，$$L = 600 \times 1.41 \approx 850$$ 个周期。
2. 假设每个 warp 两次等待之间有 $$k = 10$$ 条指令，$$W = 850 / 10 = 85$$ 个 warp。
3. 一个 SM 最多驻留 64 个 warp，分给 4 个调度器，每个调度器只有 16 个，不到 85 的五分之一。

反过来算，16 个 warp 各发 10 条指令是 160 条，只填得满 850 个周期里的 19%。$$k$$ 变大时：

![每次等待之间能发 k 条指令时，16 个 warp 能填满多少周期](/img/in-post/gpu-architecture-and-roofline-warps-to-hide-latency.svg)

所以光靠 warp 数量盖不住 HBM 延迟，还要让**每个 warp 在一次等待里带回更多数据、做更多事**：连着发出几条互不依赖的 load，让它们同时在路上，再一起等。这叫指令级并行（Instruction-Level Parallelism，ILP）。

warp 太少、每个 warp 手里的活也太少时，SM 大部分时间在空转，既没用满带宽，也没用满算力，这种状态叫 **latency-bound**。

> [!NOTE] 逐元素的 kernel 要填满的是带宽
> 上面数的是指令，适合看执行单元忙不忙。逐元素相加这类 kernel 的瓶颈是带宽，要看的是同时在路上的**字节数**够不够，算法是「带宽 × 延迟」。[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html)量完第一个 kernel 之后会算这笔账。

### 5. 一个 SM 能驻留多少 warp

由四个上限里最紧的那个决定。A100 的数字出自 [CUDA Programming Guide 13.2 的「Compute Capabilities」表](https://docs.nvidia.com/cuda/archive/13.2.1/cuda-programming-guide/05-appendices/compute-capabilities.html)中 8.0 那一列：

```mermaid
%% 图：驻留上限：一个 SM 最多 2048 线程 = 64 warp、32 block，受寄存器与 shared memory 共同限制
flowchart LR
    T["<b>线程数上限</b><br/>2048 线程 = 64 warp"] --> MIN["<b>取最紧的一项</b><br/>= 实际驻留 warp 数"]
    B["<b>block 数上限</b><br/>32 个 block"] --> MIN
    R["<b>寄存器</b><br/>65536 个 ÷（每线程 R × 每 block T）"] --> MIN
    S["<b>shared memory</b><br/>164 KB ÷ 每 block S 字节"] --> MIN
    MIN --> O["occupancy = 驻留 warp 数 / 64"]
```

实际驻留的 warp 数除以 64，叫 **occupancy**（占用率）。算一个例子：block 有 256 个线程，每线程 64 个寄存器，不用 shared memory。

| 上限 | 算式 | 允许的 block 数 |
|---|---|---:|
| 线程数 | 2048 ÷ 256 | 8 |
| block 数 | 规格 | 32 |
| 寄存器 | 65536 ÷ (64 × 256) | **4** |
| shared memory | 不用 | 不限 |

Table: 一个 256 线程、每线程 64 个寄存器的 block 在 A100 上的驻留上限

最紧的是寄存器：驻留 4 个 block，每个 8 个 warp，共 32 个 warp，occupancy = 32 / 64 = **50%**。每线程寄存器减到 32 个，寄存器一项就允许 8 个 block，occupancy 回到 100%。

寄存器按 warp 分配，每 256 个一份，不足一份按一份算，折到每个线程就是向上取整到 8 的倍数：每线程用 33 个，实际占 40 个。

> [!NOTE] 查自己这张卡的上限
> 四个上限可以用 `cudaGetDeviceProperties` 读出来，换一张卡时不用翻手册：
>
> ```cpp title="读出当前 GPU 每个 SM 的四个上限"
> cudaDeviceProp p;
> cudaGetDeviceProperties(&p, 0);
> printf("threads/SM %d, blocks/SM %d, regs/SM %d, smem/SM %zu\n",
>        p.maxThreadsPerMultiProcessor, p.maxBlocksPerMultiProcessor,
>        p.regsPerMultiprocessor, p.sharedMemPerMultiprocessor);
> ```
>
> 按手册，A100 上依次是 2048、32、65536 和 167936 字节（164 KB）。

### 6. Tensor Core：做小矩阵乘加的执行单元

Tensor Core 是每个 partition 里的一个执行单元，和 FP32 单元并列，由同一个 warp 调度器发指令。区别在一条指令做多少事：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Tensor Core 与 CUDA Core 在 partition 里并列，前者做小矩阵乘、后者做标量运算（以 FFMA 为例）
flowchart TB
    SCH["同一个 partition 的同一个 warp 调度器"]
    SCH -->|"发一条 FFMA"| CC["<b>16 个 FP32 CUDA Core</b><br/>32 个线程各做一次标量 FMA = 64 FLOP"]
    SCH -->|"发一条矩阵乘加指令（mma）"| TC["<b>1 个 Tensor Core</b><br/>整个 warp 合作完成 16×8×16 矩阵乘加 = 4096 FLOP"]
```

图里的 16×8×16 指：A 是 16×16，B 是 16×8，结果是 16×8。结果的 128 个元素各是 16 次乘加，合计 2048 次乘加，即 4096 FLOP。

A100 一个 SM 的 4 个 Tensor Core 合起来每周期完成 **1024 次** BF16 乘加，是 64 个 CUDA Core 的 16 倍。峰值算力用同样的方法算：

$$
108 \times 1024 \times 2 \times 1.41 \times 10^9 \approx 312 \text{ TFLOPS}
$$

H100 每 SM 每周期 2048 次，132 个 SM，BF16 约 989 TFLOPS；它还支持 FP8，约 1979 TFLOPS。（989 对应的主频约 1.83 GHz，低于前面算 67 TFLOPS 用的 1.98 GHz：NVIDIA 给两个标称值用了不同的主频。）

Tensor Core 只做矩阵乘加，softmax、归一化、激活函数仍然走 CUDA Core 和 SFU。怎么用它，见[《Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM》](/tensor-core-gemm-from-mma-to-bf16-gemm.html)。

## 五、内存层次：容量、带宽、延迟

### 1. 各级存储的位置、容量、带宽与延迟

GPU 上一个字节从 HBM 到 ALU 要经过的每一级，和第三章的硬件层级是一一对应的：一个 lane（thread）私有的是寄存器，一个 block 共享的是 shared memory，整卡共享的是 L2 和 HBM：

![内存层次：寄存器（lane 私有）→ shared / L1（block 共享）→ L2 → HBM（整卡共享）](/img/in-post/gpu-architecture-and-roofline-memory-scope.svg)

上图按「谁能看到」排；这些存储在芯片上各在哪里、用什么介质做的，是另一张图：

![A100 各级存储的介质与位置：SM 内 SRAM、die 上 L2、封装内 HBM](/img/in-post/gpu-architecture-and-roofline-memory-placement.svg)

**说明**：

- 寄存器、L1/shared、L2 都是 SRAM，做在 GPU die 上；寄存器和 L1/shared 在每个 SM 里面，L2 在 SM 之外、夹在两排 SM 中间。
- A100 的 L2 分成两个分区，每个分区缓存直接连在它上面的那部分 SM 的访存，硬件维持两个分区之间的一致性，对程序员仍是一块 40 MB 的 L2（[NVIDIA A100 白皮书](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf)）。
- HBM 是 DRAM，几层内存芯片叠成一个堆栈，放在 GPU die 旁边；A100 启用 5 个堆栈、10 个 512-bit 内存控制器。堆栈与 GPU die 一起放在一块无源硅中介层上、封在同一个封装里（[NVIDIA Tesla P100 白皮书](https://images.nvidia.com/content/pdf/tesla/whitepaper/pascal-architecture-whitepaper.pdf)介绍 HBM2 时的说法），所以 HBM 不在 GPU die 上，但也不出封装。

容量、带宽和延迟大致如下（A100，量级示意）：

| 层级 | 介质与位置 | 容量（每 SM / 整卡） | 带宽 | 延迟（周期） |
|---|---|---|---|---|
| 寄存器 | SRAM，每个 SM 内，按 partition 分成 4 份 | 256 KiB / SM（27 MiB 整卡） | 每 SM 每周期数 KB | ~0（流水线内） |
| shared memory / L1 | SRAM，每个 SM 内，4 个 partition 共用 | 192 KB / SM（shared ≤ 164 KB） | 每 SM 每周期 128 B（整卡 ≈ 19 TB/s） | ~20–30 |
| L2 | SRAM，GPU die 上、SM 与内存控制器之间，分两个分区 | 40 MB（整卡共享） | 数 TB/s 量级 | ~200 |
| HBM2e | DRAM 堆栈，GPU die 之外、同一封装内 | 80 GB | 约 2.0 TB/s（标称） | ~400–800（空载） |

Table: A100 内存层级的介质、位置、容量、带宽与延迟

H100 对应的数字：shared/L1 每 SM 256 KB（shared 最大 228 KB），L2 50 MB，HBM3 80 GB 约 3.35 TB/s；每 SM 每周期 shared 带宽仍是 128 字节。

**说明**：

- **寄存器文件与 L2 同量级**。27 MiB 的寄存器文件对 40 MB 的 L2（寄存器略小，但是同一个数量级），CPU 上寄存器是 KB 级、L2 是 MB 级。这就是第二章说的「把面积换成寄存器」。
- **shared memory 的带宽比 HBM 高一个数量级**。每 SM 每周期 128 字节，乘 108 个 SM 和 1.41 GHz，约 19.5 TB/s，是 HBM 的 10 倍。所以把数据从 HBM 搬进 shared memory 再反复使用能提速，前提是重复使用的次数足够多。
- **HBM 延迟是数百周期**。空载时约 400–800 周期，负载高时更长；本系列统一按 600 ns、约 850 个周期估算，第四章用的就是这个数。
- **寄存器的带宽也用得完**。64 个 FP32 单元每周期就要读 3 × 64 × 4 = 768 字节、写 256 字节，shared memory 每周期 128 字节供不上，所以操作数要先放进寄存器。

### 2. 每一级是给谁用的

- **寄存器**：每个线程私有，由编译器分配。写代码的人不能直接控制，但代码结构会影响它：一个线程同时持有的中间结果越多，寄存器越多，occupancy 越低。
- **shared memory**：一个 block 内所有线程共享，由程序员显式管理。它是 block 内线程交换数据、反复使用同一份数据的地方：求和时放各线程的部分和，矩阵乘时放一小块 A 和 B。用法见[《按行归约（上）——共享内存与 reduction》](/row-wise-reduction-shared-memory.html)。
- **L1**：和 shared memory 是同一块 SRAM，对程序员透明，主要用来合并对全局内存的读取。
- **L2**：整卡共享，所有 SM 到 HBM 的流量都经过它。多个 block 读同一份数据时，后面的读由 L2 供给，HBM 的实际流量因此更小。
- **HBM**：kernel 输入输出的来源和去处。多数 AI kernel 的极限，就是把输入从 HBM 读一遍、把输出写一遍要花的时间。

### 3. 容量数字决定分块的尺寸

矩阵乘（GEMM）要把大矩阵切成小块（tile）搬进 shared memory。块切多大，由前面的容量数字决定。算一个例子：

1. 一个 block 负责 $$128 \times 128$$ 的输出，每次搬进 A 的 $$128 \times 32$$ 和 B 的 $$32 \times 128$$，BF16 每个数 2 字节：$$(128 + 128) \times 32 \times 2 = 16$$ KiB。
2. 为了一边算这一块、一边搬下一块，要准备两份：$$2 \times 16 = 32$$ KiB。
3. A100 每个 SM 最多 164 KB 可以当 shared memory，放得下 5 个这样的 block。

读 kernel 源码时看到 `BLOCK_M = 128`、`NUM_STAGES = 3` 这类常数，可以这样换算回字节数，再对照容量看为什么取这些值。[《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html)会反复做这件事。

## 六、Roofline 与硬件代际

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

两项谁大谁是瓶颈。这个式子是本系列所有「理论下界」的来源。

### 3. 拐点：ridge point

两条屋顶的交点满足 $$I \cdot BW = P_{peak}$$，即

$$
I_{ridge} = \frac{P_{peak}}{BW}
$$

代入 A100 BF16 Tensor Core：$$312 / 2.0 \approx 156$$ FLOP/byte。也就是说，在 A100 上**每从 HBM 读一个字节，至少要做 156 次 BF16 运算，才有可能把 Tensor Core 喂饱**；做不到这么多，瓶颈就是带宽，Tensor Core 有多快都没用。

同一块卡上，用不同的执行单元有不同的算力屋顶，因此有不同的 ridge point。A100 上不走 Tensor Core、只用 FP32 CUDA Core 时，$$19.5 / 2.0 \approx 10$$ FLOP/byte。H100 的 BF16 ridge 是 $$989 / 3.35 \approx 295$$，FP32 CUDA Core 约 $$67 / 3.35 \approx 20$$。

### 4. 四个例子

**BF16 逐元素加法** $$y = x + b$$：每个元素读 $$x$$、读 $$b$$、写 $$y$$，共 6 字节，做 1 次加法：

$$
I = \frac{1}{6} \approx 0.17 \text{ FLOP/byte}
$$

比 A100 的 ridge 156 小三个数量级，是彻底的 memory-bound，时间就是字节数除以带宽。$$x$$、$$b$$、$$y$$ 各 1 GiB（$$2^{29}$$ 个元素）时流量 3 GiB，$$3 \times 2^{30} / (2.0 \times 10^{12}) \approx 1.61$$ ms。**无论怎么优化，这个 kernel 都不可能快于 1.61 ms。** 怎样接近它，是[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)的内容。

**RMSNorm**，一行 $$d = 4096$$ 个 BF16 元素：读 8 KiB、写 8 KiB，每个元素约 4 次运算（平方、累加、乘缩放系数、乘权重）：

$$
I \approx \frac{4 \times 4096}{16384} = 1 \text{ FLOP/byte}
$$

仍然是 memory-bound。8192 行共 128 MiB 流量，A100 理论时间约 67 µs。

**attention decode**，Llama-3-8B（32 层、32 个 Q 头、8 个 KV 头、每头 128 维）生成一个 token，上下文长 $$s$$。每层：

- 读全部 KV cache：K、V 两份 × 8 头 × 128 维 × 2 字节 = 4096 字节每 token，共 $$4096 \cdot s$$ 字节；
- 算 $$QK^T$$ 和 $$PV$$：各 $$2 \times 32 \times 128 \times s$$，合计 $$4 \times 4096 \cdot s$$ FLOP。

$$
I = \frac{4 \times 4096 \cdot s}{4096 \cdot s} = 4 \text{ FLOP/byte}
$$

这个 4 就是 32 个 Q 头除以 8 个 KV 头：每份 KV 读一次，给 4 个 Q 头用。$$s = 4096$$ 时 32 层共读 512 MiB，A100 理论 268 µs，memory-bound。

> [!NOTE] 加大 batch 不会抬高 decode attention 的算术强度
> 每个请求有自己的 KV cache，batch 加大时运算次数和 KV 字节一起变多，比值不变。只有几个请求共享同一段 KV（前缀共享）时才会涨。权重 GEMM 不同：所有请求共用一份权重，batch 越大，每读一次权重做的运算越多。

**GEMM** $$4096 \times 4096 \times 4096$$，BF16：

$$
F = 2 \times 4096^3 \approx 137.4 \text{ GFLOP}, \quad B = 3 \times 4096^2 \times 2 = 96 \text{ MiB} \approx 100.7 \text{ MB}
$$

$$
I = \frac{2 \cdot 4096^3}{3 \cdot 4096^2 \cdot 2} = \frac{4096}{3} \approx 1365 \text{ FLOP/byte}
$$

远在 ridge 156 右侧，compute-bound。算力时间 $$137.4 \times 10^9 / (312 \times 10^{12}) \approx 0.44$$ ms，而搬 100.7 MB 只要 50 µs。如果不用 Tensor Core、只用 FP32 CUDA Core，则要 $$137.4 \times 10^9 / (19.5 \times 10^{12}) \approx 7.0$$ ms。

四个例子放到一张图上（A100，双对数坐标，示意）：

![四个例子在 A100 Roofline 图上的位置](/img/in-post/2026-05-11-gpu-architecture-and-roofline-four-examples.svg)

三个 memory-bound 的点都落在斜线上，可达算力分别只有 0.33、2、8 TFLOPS。这不是因为 kernel 写得差，而是这类计算在这块卡上就只能这么快。只有 GEMM 落在水平屋顶上。

### 5. GEMM 什么时候才真的 compute-bound

$$I \approx 1365$$ 有一个前提：三个矩阵各从 HBM 读写一次。片上放不下整个矩阵，实际做法是分块：一个 block 负责 $$C$$ 的一个 $$BM \times BN$$ 的小块，它要读 $$A$$ 的 $$BM$$ 行和 $$B$$ 的 $$BN$$ 列，共 $$(BM + BN) \cdot K$$ 个数。所有 block 加起来：

$$
B_{tiled} = M \cdot N \cdot K \cdot \left(\frac{1}{BM} + \frac{1}{BN}\right) \text{ 个元素}
$$

代入 4096³、$$BM = BN = 128$$、BF16：

1. 读取量：$$4096^3 \times 2 / 128 = 2^{30}$$ 个元素，即 2 GiB，约 2.15 GB。
2. 算术强度：$$137.4\ \text{GFLOP} / 2.15\ \text{GB} \approx 64$$ FLOP/byte，低于 156。
3. 时间：2 GiB 全走 HBM 要约 1.07 ms，比 0.44 ms 的算力时间长。

也就是说，如果 block 之间没有数据共享，128×128 的分块 GEMM 在 A100 上依然是 memory-bound。它在实践中能跑到 compute-bound，靠的是 L2：同时运行的 block 里，很多在读 $$A$$ 的同一批行或 $$B$$ 的同一批列，40 MB 的 L2 把这些重复读取拦在了 HBM 之外。

**GEMM 是 compute-bound 不是天然的，而是小块足够大、片上复用足够多的结果。** 矩阵很小、很瘦（decode 时 $$M$$ 等于 batch size，只有几十），或者块切得太小，GEMM 都会滑回带宽屋顶。

### 6. 离屋顶多远：两个利用率

Roofline 给出上界，实际 kernel 离上界多远需要两个比值：

$$
\text{带宽利用率} = \frac{B / T_{actual}}{BW}, \qquad \text{算力利用率} = \frac{F / T_{actual}}{P_{peak}}
$$

一个 memory-bound kernel 的目标是带宽利用率，一个 compute-bound kernel 的目标是算力利用率；另一个比值不重要。

| 类型 | 看哪个利用率 | 到多少算到头（估计） | 剩下的差距来自哪里 |
|---|---|---:|---|
| memory-bound | 带宽利用率 | 87–92% | DRAM 刷新<br/>读写切换<br/>bank 冲突 |
| compute-bound | 算力利用率 | 70–85% | 功耗降频<br/>边界上不满的块<br/>流水线填充和排空 |

Table: 两类 kernel 各看哪个利用率，以及经验上的上限

HBM 的标称带宽是接口的理论峰值，任何 kernel 都拿不满。逐元素 kernel 在 A100 上跑到 1.7–1.8 TB/s 就没有什么可做的了，剩下的路只有减少字节数：把几个 kernel 融合成一个、换更低的精度、不写中间结果。

compute-bound 的 kernel 离屋顶通常更远一些。4096³ 的 BF16 GEMM 理论上要 0.44 ms，按 70–85% 的算力利用率估计，在 A100 上用 cuBLAS（NVIDIA 自带的矩阵运算库）跑，大致落在 0.5–0.65 ms，而不是 0.44 ms。

用这两个比值要注意两点：

- **$$T_{actual}$$ 的测量有讲究。** 要用 GPU 自己的时间戳，要预热，要取多次的中位数，还要在两次运行之间清掉 L2。否则一个 30 MB 的输入第二次运行时还留在 40 MB 的 L2 里，测出来的「HBM 带宽」会超过 2.0 TB/s。[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html)会写一个统一的 `bench()` 处理这些细节。
- **$$B$$ 是算法的最小流量，不是实际流量。** 剖析工具能给出实际发生的 HBM 流量。逐元素 kernel 的实际流量是理论值的 2 倍，说明有一半的搬运没有用上（地址不连续、不对齐）；GEMM 是理论值 100.7 MB 的 5 倍，说明块与块之间复用不够，L2 没有拦住重复读。这时带宽利用率 90% 也不算好：它分不清「读得又快又省」和「读得快但读了很多遍」。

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

前三行的时间都由字节数决定，用哪条算力屋顶都一样；从 A100 换到 H100 的加速比是带宽比 3.35 / 2.0 = 1.68。最后一行 GEMM 由运算次数决定，加速比是算力比 989 / 312 = 3.17。**一个 kernel 换硬件后的加速比，本身就能告诉你它是哪一类**，不需要剖析工具。

### 8. 四代硬件的 ridge：一直在几百

| 架构（代表型号） | 半精度 Tensor Core 算力 | HBM 带宽 | ridge（FLOP/byte） | 对 kernel 写法影响最大的新东西 |
|---|---:|---:|---:|---|
| Volta（V100，2017） | 125 TFLOPS（FP16） | 0.9 TB/s | 139 | 第一代 Tensor Core |
| Ampere（A100 80GB，2020） | 312 TFLOPS | 2.0 TB/s | 156 | BF16<br/>从 HBM 到 shared memory 的异步拷贝 |
| Hopper（H100，2022） | 989 TFLOPS | 3.35 TB/s | 295 | FP8<br/>专门搬小块数据的硬件 TMA<br/>异步的矩阵指令 |
| Blackwell（B200，2024） | 约 2250 TFLOPS | 约 8 TB/s | 约 281 | FP4、FP6<br/>Tensor Core 专用的片上存储 |

Table: 四代 GPU 的半精度算力（dense）、带宽与 ridge

**说明**：

- **ridge 不是每代都右移。** V100 到 A100 只从 139 到 156；A100 到 H100 算力涨 3.2 倍、带宽只涨 1.7 倍，ridge 几乎翻倍；到 B200 带宽涨 2.4 倍，和算力同步，ridge 基本持平。
- **逐元素、归一化、decode attention 每一代都是 memory-bound。** 它们的算术强度只有 0.2 到 4，离几百的 ridge 差一到三个数量级。所以把几个 kernel 融合起来少搬数据，在每一代上都有用。
- **搬运越来越异步。** 从 Ampere 起，每代都在让搬数据和算矩阵重叠进行。具体指令见[《Tensor Core GEMM（下）——Hopper 与 CUTLASS》](/tensor-core-gemm-hopper-and-cutlass.html)。
- B200 的算力是单卡 dense 值（[Lenovo HGX B200 产品指南](https://lenovopress.lenovo.com/lp2226)：2.25 PFLOPS，稀疏翻倍）；带宽在公开资料里有 7.7 到 8 TB/s 几种写法，按 7.7 算 ridge 是 292，结论不变。

本系列的代码默认以 Ampere（编译目标 `sm_80`）为准，Hopper（`sm_90`）的特性随文标注。

## 七、系统层与 kernel 层的边界

### 1. 时间线上的间隙与色块

一个训练或推理程序慢，瓶颈可能在很多地方：Python 解释器、框架的 dispatch、kernel launch 的固定开销（每次几微秒）、`cudaStreamSynchronize` 或 `.item()` 造成的等待、多卡通信、数据加载。这些属于**系统层**，在 `nsys` 的时间线上表现为 GPU 空闲的间隙：

![nsys 时间线上的 GPU 空闲间隙](/img/in-post/2026-05-11-gpu-architecture-and-roofline-nsys-idle-gaps.svg)

系统层的解决手段是减少 launch 次数、异步化、流水线，都不需要打开任何一个 kernel，本系列不讨论。

本系列讨论的是那些**实心的色块**：一个 kernel 从开始到结束发生了什么。Roofline 把里面的瓶颈分成两类，再加上第四章见过的一种情况：

| 类型 | 判断 | 时间由什么决定 | 主要手段 |
|---|---|---|---|
| memory-bound | $$I < I_{ridge}$$ | 字节数 | 让访存合并、向量化<br/>减少字节数：融合、低精度 |
| compute-bound | $$I > I_{ridge}$$ | 运算次数 | 用上 Tensor Core<br/>把搬数据藏在计算后面 |
| latency-bound | 两个利用率都低 | 等待 | 更多 warp 驻留<br/>每个 warp 同时发更多 load |

Table: kernel 内部的三类瓶颈

latency-bound 不是第三条屋顶，而是两条屋顶都没碰到：在 Roofline 图上，这个点悬在屋顶下方很远的地方。

### 2. 一张诊断决策图

先算、再测、再按差距的样子决定改什么：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "nodeSpacing": 10, "padding": 10}}}%%
%% 图：诊断决策图：从 Roofline 位置到该查哪个指标
flowchart TD
    classDef mb fill:#dbeafe,stroke:#1d4ed8
    classDef cb fill:#ffedd5,stroke:#c2410c
    classDef done fill:#dcfce7,stroke:#15803d
    classDef fix fill:#fef9c3,stroke:#a16207
    A["<b>1. 算 F 和 B</b><br/>• F：FLOPs<br/>• B：最小字节数<br/>• I = F / B"] --> R{"I 与 ridge 比"}
    R -->|"I < ridge"| M["<b>memory-bound</b><br/>目标：带宽利用率 87–92%"]:::mb
    R -->|"I > ridge"| C["<b>compute-bound</b><br/>目标：Tensor Core 利用率 70–85%"]:::cb
    M --> T["<b>2. 用 cudaEvent 测 T_actual</b><br/>• 测法：预热、中位数、L2 flush<br/>• 算带宽利用率、算力利用率<br/>• 算实际流量 / 理论流量"]
    C --> T
    T -->|"对应利用率<br/>已接近上限"| D1["<b>到屋顶了</b><br/>• 只能减字节 / 减 FLOP<br/>• 融合、低精度<br/>• 不写中间结果"]:::done
    T -->|"两个利用率<br/>都低"| D2["<b>latency-bound</b><br/>• 提高 occupancy、ILP<br/>• 更多 block 填满 SM"]:::fix
    T -->|"实际流量<br/>≫ 理论流量"| D3["<b>访存模式问题</b><br/>• coalescing<br/>• tile 复用<br/>• L2 友好的 block 顺序"]:::fix
    T -->|"算力利用率低<br/>但流量正常"| D4["<b>搬运没藏在计算后面</b><br/>• 流水线<br/>• 异步拷贝<br/>• 减少非 MMA 指令"]:::fix
```

第 2 步要的数字怎么测，见[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html)；差距的原因怎么查，见[《剖析》](/kernel-profiling-from-lower-bound-to-ncu.html)。

### 3. 执行全貌回顾

一个 kernel 跑多快，由两条路径里更慢的那条决定：指令从启动一路落到执行单元，数据从 HBM 一级级搬到寄存器。把前几章的部件放回同一张图：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：一次 kernel launch 在 A100 上的执行路径与数据路径，以及 Roofline 怎样判定瓶颈
flowchart TB
    L["<b>一次 kernel launch</b><br/>提交一批 thread block（grid）"]
    L -->|"按空闲资源分派，block 不迁移（第三章）"| SM["<b>SM：整卡 108 个</b><br/>• 最多驻留 2048 线程 = 64 warp、32 block<br/>• 寄存器与 shared 用量决定实际驻留数（第四章）"]
    SM --> SCH["<b>warp 调度器：每 SM 4 个</b><br/>• 每周期从就绪 warp 里挑一个发一条指令<br/>• 等内存的 warp 被切走，不乱序（第四章）"]
    SCH -->|"FFMA：32 个 lane 各一次 FMA"| CC["<b>CUDA Core</b><br/>FP32 19.5 TFLOPS（第二章）"]
    SCH -->|"mma：整个 warp 一个小矩阵"| TC["<b>Tensor Core</b><br/>BF16 312 TFLOPS（第四章）"]
    HBM["<b>HBM2e：80 GB，2.0 TB/s</b><br/>kernel 输入输出的来源与去处（第五章）"] -->|"所有 SM 的流量都经过"| L2["<b>L2：40 MB，整卡共享</b><br/>拦下多个 block 对同一数据的重复读（第五章）"]
    L2 --> SHM["<b>L1 / shared：每 SM 192 KB</b><br/>block 内复用，整卡带宽约为 HBM 的 10 倍（第五章）"]
    SHM --> REG["<b>寄存器：每 SM 256 KB</b><br/>线程私有，操作数从这里进执行单元（第五章）"]
    REG --> CC
    REG --> TC
    CC --> RF["<b>Roofline</b><br/>$$T = \max(F / P_{peak},\ B / BW)$$<br/>• $$I = F / B$$ 与 ridge 156 比：左边 memory-bound，右边 compute-bound（第六章）"]
    TC --> RF
    HBM -.->|"B：最小 HBM 字节数"| RF
    RF -.->|"两条屋顶都没碰到"| LAT["<b>latency-bound</b><br/>驻留 warp 或在飞的访存太少（第四章）"]
```

图里各级存储放的东西，最容易混的是「谁分配、谁能看见、活多久」：

| 对象 | 谁分配 | 存在哪里 | 谁能看见 | 活多久 |
|---|---|---|---|---|
| 寄存器里的变量 | 编译器给每个线程分配同样多个 | SM 的寄存器文件 | 本线程 | block 驻留期间，block 结束才释放 |
| local memory（寄存器溢出） | 寄存器不够时由编译器溢出 | 物理上在 HBM，名字里的 local 指作用域 | 本线程 | kernel 执行期间 |
| shared memory 数组 | 程序员声明，block 落到 SM 时划出 | SM 内的 L1 / shared SRAM | 同一个 block 的所有线程 | block 结束才释放 |
| L1 cache 行 | 硬件自动装入 | SM 内，与 shared 共用一块 SRAM | 对程序员透明 | 由硬件替换 |
| L2 cache 行 | 硬件自动装入 | GPU die 上整卡共享的 40 MB SRAM | 对程序员透明，所有 SM 共用 | 由硬件替换，可能跨 kernel 留着，所以计时前要清 L2 |
| HBM 上的输入输出 tensor | CPU 上的程序分配 | HBM（全局内存） | 所有 kernel 的所有线程 | 直到程序释放 |

Table: 各级存储里的对象：谁分配、存在哪里、谁能看见、活多久

## 八、本文小结

- **两种设计**：CPU 用面积换单线程的低延迟，GPU 用面积换总吞吐，等内存时零开销地换一个 warp。
- **两种批量**：warp 是 32 个线程同一条指令，分歧时两条路径先后执行；block 整块落到一个 SM，内部可以协作，彼此独立无序。
- **SM**：A100 有 108 个，每个分 4 个 partition，各有一个 warp 调度器、64 KB 寄存器、16 个 FP32 单元和 1 个 Tensor Core。
- **驻留**：线程数、block 数、寄存器、shared memory 四个上限取最紧的一项，除以 64 个 warp 就是 occupancy。
- **隐藏延迟**：HBM 约 850 个周期，每个调度器只有 16 个 warp，必须让每个 warp 同时发出更多 load。
- **存储**：寄存器（线程私有）→ shared memory（block 共享，约 19 TB/s）→ L2（整卡共享）→ HBM（2.0 / 3.35 TB/s）。
- **Roofline**：$$I = F / B$$，$$T = \max(F / P_{peak},\ B / BW)$$，$$I_{ridge} = P_{peak} / BW$$。
- **ridge 四代都在 139 到 295 之间**，读写几个字节只算几次的 kernel 一直是 memory-bound。
- **GEMM 是 compute-bound 的前提**是块足够大、L2 复用足够。
- **空隙归系统层，色块归 kernel 层**；两个利用率都低是 latency-bound。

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

1.61 ms 的下界已经算出来了。[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html)写出这个加法，量它离下界有多远。

## 九、自测

1. A100 BF16 峰值 312 TFLOPS、HBM 2.0 TB/s：ridge point 是多少？一个 $$I = 40$$ FLOP/byte 的 kernel 在它上面是哪类？在 H100（989 TFLOPS、3.35 TB/s）上呢？

   <details markdown="1"><summary>答案</summary>

   A100 的 ridge 是 156，40 < 156，memory-bound。H100 的 ridge 是 295，仍是 memory-bound，而且离算力屋顶更远。

   </details>

2. 一个 SM 有 256 KB 寄存器、最多 64 个驻留 warp。kernel 每线程用 128 个寄存器、block 256 线程，一个 SM 能驻留几个 block、几个 warp？occupancy 多少？

   <details markdown="1"><summary>答案</summary>

   每个 block 的寄存器是 $$256 \times 128 \times 4$$ B = 128 KB，一个 SM 放 2 个 block = 16 个 warp，occupancy = 16 / 64 = 25%。寄存器是最紧的一项。

   </details>

3. warp 内 16 个线程走 `if`、16 个走 `else`，执行时间与没有分歧时比怎么变？

   <details markdown="1"><summary>答案</summary>

   是两条路径的时间之和。两条路径一样长时约为 2 倍：同一个 warp 一次只能发一条指令，两条路径先后执行，各有一半 lane 旁观。

   </details>

4. CPU 遇到一次 100 ns 的缓存缺失，为什么不切到别的线程？GPU 为什么可以？

   <details markdown="1"><summary>答案</summary>

   操作系统切一次线程要 1 到数 µs，比等待本身还长。GPU 的所有驻留 warp 的寄存器都在寄存器文件里，换 warp 不用保存和恢复，不花周期。

   </details>

5. 延迟 850 个周期、每个调度器 16 个 warp。每个 warp 两次等待之间能发 20 条指令时，调度器有多少周期有活干？要填满，每个 warp 至少要多少条？

   <details markdown="1"><summary>答案</summary>

   16 × 20 = 320 条，320 / 850 ≈ 38%。填满要 850 / 16 ≈ 54 条。

   </details>

6. 一个 kernel 的带宽利用率 30%、算力利用率 20%，它是哪类瓶颈？往哪个方向改？

   <details markdown="1"><summary>答案</summary>

   两条屋顶都没碰到，latency-bound。提高 occupancy，或者让每个 warp 同时发出更多互不依赖的 load。

   </details>

7. A100 一个 partition 有 16 个 FP32 单元，一条 warp 的 FFMA 要几拍才发完？规格里的「6912 个 CUDA Core」是 6912 个能各自执行程序的核心吗？

   <details markdown="1"><summary>答案</summary>

   2 拍：32 个 lane ÷ 16 个单元。不是：CUDA Core 是一个 FP32 执行单元，没有自己的取指和调度，6912 = 108 × 64 数的是 FP32 单元；能独立挑 warp、发指令的是 108 × 4 = 432 个 warp 调度器。

   </details>

[^q0]: 由 Roofline 给出：$$T = \max(F / P_{peak},\ B / BW)$$。一段计算至少要做 $$F$$ 次浮点运算、至少要在 HBM 上搬 $$B$$ 字节，各除以峰值算力与峰值带宽，取大的那个就是下界。算术强度 $$I = F / B$$ 低于 ridge $$= P_{peak} / BW$$ 是 memory-bound，时间由字节数决定；高于是 compute-bound，时间由运算次数决定。A100 BF16 的 ridge 是 156，H100 是 295。逐元素加法（$$I = 1/6$$）、RMSNorm（约 1）、decode attention（约 4）都是 memory-bound，只有大 GEMM（4096³ 约 1365）在右边，而且要块足够大、L2 复用足够才真的碰到算力屋顶。详见[第六章](#六roofline-与硬件代际)，带宽和算力数字的来历在[第四章](#四warp-怎样隐藏延迟)和[第五章](#五内存层次容量带宽延迟)。
