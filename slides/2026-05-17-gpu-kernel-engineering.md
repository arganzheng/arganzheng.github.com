---
layout: slides
title: "GPU Kernel 工程：从 CUDA 执行模型到 FlashAttention"
subtitle: "系列精华 · 十六篇正文每篇一页，按 ↓ 看字节、FLOPs 与 Roofline 上的位置"
permalink: /slides/gpu-kernel-engineering.html
series: gpu-kernel-engineering
date: 2026-05-17 23:30:00 +0800
author: arganzheng
description: "《GPU Kernel 工程》系列的分享用幻灯片：Roofline 与 ridge point、第一个 kernel 跑出多少带宽、nsys 与 ncu 的读法、访存合并与 Little's law、共享内存与 warp shuffle 归约、online softmax 与 Welford、GEMM 从 naive 到分块、Tensor Core 的 mma 与 Hopper 的 TMA / wgmma / CUTLASS、Triton 的边界、FlashAttention 与 PagedAttention、W4A16 / FP8 / NVFP4、融合与 MoE、容差与 benchmark、同一个 GEMM 的九种写法（CUTLASS、CuTe DSL、Triton、Gluon、TileLang、ThunderKittens、Helion、cuTile、FlyDSL）、归约的批不变、Ascend C 的 Add 三段流水与验证边界。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> 每个 kernel **先算它理论上应该多快，再测它实际多快，再用 profiler 解释差距，再动手缩小差距**。

$$
T \ge \max\!\left(\frac{\text{FLOPs}}{P_{peak}},\ \frac{\text{Bytes}}{BW}\right),\qquad
I = \frac{\text{FLOPs}}{\text{Bytes}}\ \ \text{vs}\ \ \text{ridge} = \frac{P_{peak}}{BW}
$$

| 硬件基线 | 带宽 | BF16 | FP32 | SM | ridge（BF16） |
|---|---|---|---|---|---|
| A100 | 2.0 TB/s | 312 TFLOPS | 19.5 TFLOPS | 108 | 156 |
| H100 | 3.35 TB/s | 989 TFLOPS | 67 TFLOPS | 132 | 295 |

<aside class="notes" markdown="1">
总纲：/gpu-kernel-engineering.html。理论下界来自 kernel 的两个数（字节、FLOPs）和硬件的两个数（峰值带宽、峰值算力）。
</aside>

---
## 十六篇怎么连起来

```mermaid
%% 图：CUDA 主线、九种写法对照与 Ascend C 独立对照的十六篇路径
%%{init: {"flowchart": {"wrappingWidth": 180}}}%%
flowchart LR
    G1["01 硬件与<br/>Roofline"] --> G2["02 CUDA<br/>编程模型"] --> G3["03 剖析<br/>nsys · ncu"]
    G3 --> G4["04 访存合并<br/>elementwise"]
    G4 --> G5["05–06 按行归约<br/>（上）（下）"] & G7["07 GEMM"]
    G5 & G7 --> NX["08–16 进阶<br/>（下图）"]
```

<aside class="notes" markdown="1">
总纲：/gpu-kernel-engineering.html。01 建立分析框架，02 写出第一个 kernel 并学会测量，03 把 profiler 的读法立起来，后面每一篇遇到「实际比下界慢」都回到 03。
</aside>

<!-- v -->

### 08–16：进阶

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 180}}}%%
flowchart TB
    G8["08–09 Tensor Core<br/>GEMM（上）（下）"] & G10["10 Triton"] --> G11["11 Attention"] & G12["12 量化 GEMM"]
    G12 --> G13["13 融合与 MoE"]
    G11 & G13 --> G14["14 测试与<br/>benchmark"]
    G8 & G10 --> G15["15 Kernel DSL<br/>九种写法"]
    G14 & G15 --> G16["16 昇腾"]
```

<!-- v -->

### 优化的对象：字节走过的路，和 ridge 的哪一侧

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 600}}}%%
flowchart LR
    MEM["<b>字节走过的路（01）</b><br/>HBM 2 TB/s · L2 40 MB · shared 192 KB/SM<br/>寄存器 256 KB/SM · CUDA Core / Tensor Core"]
    MEM --> J{"算术强度在 ridge 哪一侧"}
    J -->|"低"| MB["<b>字节决定时间</b><br/>合并与向量化（04）<br/>shuffle 归约（05）· online softmax（06）<br/>低精度（12）· 融合与 MoE（13）"]
    J -->|"高"| CB["<b>FLOPs 决定时间</b><br/>分块抬强度（07）<br/>mma 与流水（08）· TMA 与 wgmma（09）"]
```

<aside class="notes" markdown="1">
总纲 /gpu-kernel-engineering.html 的总览图。所有手段都落在这条路径的某一级，或者落在「少走一趟」上：02 是怎么写、怎么测，03 是怎么量，10 是同一组 kernel 的另一种写法，14 把它做成能合入的东西，15 把九种写法放在同一个 GEMM 上比，16 换一套硬件。
</aside>
---

## 01 · GPU 为什么这样设计：硬件结构与 Roofline

**GPU 用零开销 warp 切换隐藏延迟——面积给了 ALU 不给缓存**

![CPU 与 GPU 芯片版图的对比：CPU 几个大核心，ALU 只占一角，其余是分支预测、乱序调度与私有缓存（L1D 32–48 KB、L2 约 1–2 MB）；A100 由 108 个 SM 铺满，每个 SM 是四组简单的执行单元](/img/in-post/gpu-cpu-vs-gpu-die-layout.svg){: style="max-height: 340px"}

<aside class="notes" markdown="1">
原文 /gpu-architecture-and-roofline.html。延迟：寄存器 0 / shared 20–30 / L2 200 / HBM 400–800 周期。
结论原文：GPU 用**零开销 warp 切换**而非乱序执行隐藏延迟——芯片面积给了 ALU 而不是缓存与预测器；一段计算理论上最快多快由 $$T = \max(F/P_{peak},\ B/BW)$$ 决定。
各篇关键词：01 字节数 / FLOPs / ridge point；02 怎么写、怎么测；03 把带宽用满；04 softmax / LayerNorm / online softmax；05 复用让强度过 ridge；06 把分块接到 mma；07 编译器替你做前六篇的一半；08 FlashAttention / PagedAttention——汇合点。
全称：05 GEMM：naive→分块；08 Attention kernel；09 量化与融合 kernel；10 剖析、测试与贡献；11 从 CUDA 到昇腾。
</aside>

<!-- v -->

### 一个 SM 的 partition：CUDA Core 是 FP32 单元

**CUDA Core 是一个 FP32 执行单元，不是核心；一条 FFMA 分两拍**

![一个 partition 的内部：warp 调度器、CUDA Core 与一条 FFMA 的两拍](/img/in-post/gpu-architecture-and-roofline-partition-cuda-core.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
每 SM 4 个 partition，各有一个 warp 调度器、64 KB 寄存器、16 FP32 / 16 INT32 / 8 FP64 / 1 Tensor Core。6912 个 CUDA Core = 108 × 64 个 FP32 单元；能独立发指令的是 432 个 warp 调度器。
两级调度：全局 block 调度器（GigaThread 引擎）把 block 分派到 SM；SM 内 warp 驻留后固定在一个 partition，4 个调度器各管一组（Volta 微基准测得 warp 编号 % 4，NVIDIA 未写明）。为什么是 4 个：一个调度器每周期一条 warp 指令，喂不满 64 个 FP32 单元；Maxwell 起分 4 个 processing block，白皮书理由是简化设计与调度逻辑、省面积和功耗。
</aside>

<!-- v -->

### 存储驻留时分好，执行单元每周期轮流用

**寄存器按 warp 分好不抢；调度器每周期挑一个 warp 发一条指令**

![存储驻留时按 warp 分好，执行单元由调度器每周期挑一个 warp 使用](/img/in-post/gpu-architecture-and-roofline-issue-cycles.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
寄存器、shared memory 在 block 驻留时分给各 warp，决定 occupancy；执行单元不分给 warp，调度器每周期选一个操作数就绪、目标单元空着的 warp。没选中的在 Nsight Compute 里记为 long scoreboard / wait / math pipe throttle / not selected。换 warp 不保存现场：流水线里的指令自带 warp 号和目标寄存器，load 在途时 warp 不占执行单元。
</aside>

<!-- v -->

### m16n8k16 是形状，不是存储

**D(16×8) = A(16×16) × B(16×8) + C；四个矩阵都在 warp 32 个线程的寄存器里**

![mma.sync m16n8k16 的形状，与四个矩阵在 warp 32 个线程寄存器里的分摊](/img/in-post/tensor-core-gemm-from-mma-to-bf16-gemm-mma-shape.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
一条指令 2048 次乘加 = 4096 FLOP。BF16 不是唯一类型：A100 上还有 FP16、TF32、FP64（m8n8k4）、INT8、INT4，各有几种固定形状；大矩阵乘由 cuBLAS / CUTLASS 切成很多条 mma。FP8 从 sm_89 起；Hopper 另有 4 个 warp 合作的 wgmma（m64nNk16）。
</aside>

<!-- v -->

### 各级存储在哪里

**寄存器、shared、L2 是 die 上的 SRAM；HBM 是封装内的 DRAM 堆栈**

![A100 各级存储的介质与位置：SM 内 SRAM、die 上 L2、封装内 HBM](/img/in-post/gpu-architecture-and-roofline-memory-placement.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
L2 40 MB 分两个分区，挨着内存控制器；HBM2e 5 个堆栈 × 16 GB，与 GPU die 同在硅中介层上。延迟：寄存器 ~0 / shared 20–30 / L2 ~200 / HBM 400–800 周期。SM 放大图里每个 partition 有调度器、64 KB 寄存器文件和一组执行单元（16 FP32、16 INT32、8 FP64、1 Tensor Core）。
</aside>

<!-- v -->

### 串起来：一个 SAXPY kernel 的 15 条 SASS

**S2R / IMAD 算下标，参数在常量 bank，LDG 经 L1、L2 取 HBM，FFMA 算，STG 写回**

![SAXPY 的一个 lane：寄存器里依次存过什么、参数在常量 bank 里、LDG / STG 走过哪些存储](/img/in-post/gpu-architecture-and-roofline-saxpy-registers.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
nvcc 12.9 -O3 -arch=sm_80：10 个寄存器，256 线程 block，每 SM 8 个 block、occupancy 100%。两条 LDG 发出后 R2、R7 标为未就绪，warp 的 FFMA 发不出，调度器转去发其他 warp；数据从 HBM 经 L2、L1TEX 写回寄存器后才发 FFMA。2 FLOP / 12 字节，I ≈ 0.17，memory-bound。
</aside>

<!-- v -->

### 常见算子的算术强度

| 算子 | I（FLOP / Byte） | vs ridge 156（A100 BF16） |
|---|---|---|
| elementwise（add） | $$I = 1/6$$ | memory-bound，差三个数量级 |
| RMSNorm | ≈ 1 | memory-bound |
| decode attention（GQA g = 4） | ≈ 4 | memory-bound |
| GEMM 4096³ BF16 | ≈ 1365 | compute-bound |

<!-- v -->


### 常见误区

- 「GPU 利用率 90% 说明 kernel 跑得好」——利用率只说明有 kernel 在跑；访存糟糕的 kernel 可以占满 SM 只用 10% 带宽

---

## 02 · 第一个 kernel：五行 vector add 跑出多少带宽

**五行 kernel 估计跑出标称带宽的 80–90%；可达带宽本身只有标称的 87–92%**

```cuda
__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // 全局线程编号
    if (i < n) c[i] = a[i] + b[i];
}
// add<<<(n + 255) / 256, 256>>>(a, b, c, n);
```

| 量 | 数 |
|---|---|
| 3 × 1 GiB 读写 | 下界 3 GiB / 2.0 TB/s = **1.6 ms**；估计 1.8–2.0 ms |
| block 大小 | 32 的倍数，常用 128–256 |
| 计时 | `cudaEventRecord` 前后各一个 event——launch 立即返回，CPU 时钟量到的是提交时间 |
| L2 flush | 128 MB ≥ 2 × 40 MB，否则测的是 L2 |

<aside class="notes" markdown="1">
原文 /cuda-programming-model-and-first-kernel.html。
结论原文：五行 kernel 的等效带宽估计是标称的 **80–90%**；其中 DRAM 自身的物理开销让可达带宽只有标称的 87–92%，任何 kernel 都拿不到这部分。
</aside>

<!-- v -->

### 从源码到跑完

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 160}}}%%
flowchart LR
    SRC["<b>.cu 源码</b><br/>只写一个线程"] --> HOST["<b>CPU host</b><br/>控制流在这里"]
    HOST -->|"launch 立即返回"| ST["<b>stream</b><br/>有序队列"]
    ST --> SM["<b>block → SM → warp</b><br/>整块落一个 SM"]
    SM --> HBM["<b>HBM 2.0 TB/s</b><br/>3 GiB ≥ 1.6 ms"]
    ST -.->|"event 时间戳"| SY["<b>同步点</b><br/>异步错误在此报出"]
    classDef h fill:#fef3c7,stroke:#b45309
    classDef d fill:#dbeafe,stroke:#1d4ed8
    class SRC,HOST,SY h
    class ST,SM,HBM d
```

<!-- v -->

### 默认 stream 会切断并发

**默认 stream 上的 B 等之前的 A，之后提交的 C 又等 B**

![legacy 默认 stream 与其他 stream 的同步](/img/in-post/cuda-programming-model-and-first-kernel-default-stream.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /cuda-programming-model-and-first-kernel.html 「默认 stream 与其他 stream 的同步」一节。不指定 stream 的工作进入 legacy 默认 stream，它和 cudaStreamCreate 创建的阻塞式 stream 互相等待；cudaStreamNonBlocking 的 stream 不受影响。PyTorch stream 池里的 stream 都是 non-blocking 的，所以扩展里必须传 getCurrentCUDAStream()，否则是数据竞争。
</aside>

<!-- v -->

### fatbin 里装了什么

**有匹配的 cubin 直接加载 SASS，没有就把 PTX JIT 成 SASS**

![-arch=sm_80 编出的可执行文件里的 fatbin](/img/in-post/cuda-programming-model-and-first-kernel-fatbin-layout.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /cuda-programming-model-and-first-kernel.html 「两条编译路径」一节。device 代码 → PTX（虚拟指令集）→ ptxas → SASS，SASS 装进 cubin；-arch=sm_80 的 fatbin 是一份 sm_80 cubin 加一份 compute_80 PTX，嵌在可执行文件的 .nv_fatbin 段里。vector_add_f32 的 SASS 22 条指令、12 个寄存器（NVCC 12.6.2）。sm_90a / compute_90a 是架构专属目标：能用 wgmma、setmaxnreg 等只属于 Hopper 的指令，代价是只能在 sm_90 上跑，PTX 也不能 JIT 到下一代；vLLM v0.35.0 的 Hopper CUTLASS 3.x scaled GEMM 只对 9.0a 编译。
</aside>

<!-- v -->

### 一个 lane 逐条走 SASS

![vector_add_f32 的一个 lane 逐条执行 SASS：寄存器、记分板与 LDG / STG 走过的存储](/img/in-post/cuda-programming-model-and-first-kernel-sass-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /cuda-programming-model-and-first-kernel.html 七章，原文里这张图可以逐步播放。block 3、warp 1、lane 5：R5 = 3、R2 = 37，IMAD.WIDE.U32 得 i = 3 × 256 + 37 = 805；805 < n，不退出；再算出 &a[805]、&b[805]。两条 LDG 后记分板把目标寄存器标为未就绪，L1、L2 未命中，请求到 HBM 约 400–800 周期，调度器转去发其他 warp；数据回填后 FADD 相加，STG 经 L1TEX 写进 L2。
</aside>

<!-- v -->

### 写错了怎样找

| 现象 | 用什么 |
|---|---|
| 报错，不知道是哪个 kernel | `CUDA_LAUNCH_BLOCKING=1` |
| `illegal address`，不知道哪一行 | `compute-sanitizer`（编译加 `-lineinfo`） |
| 结果时对时错 | `--tool racecheck` |
| 要看中间值 | `cuda-gdb`（编译加 `-g -G`），单步以 warp 为单位 |
| 卡住 | `cuda-gdb -p <pid>`，`info cuda kernels` |
| 重现不了 | GPU core dump |

Table: 从现象到工具

<aside class="notes" markdown="1">
原文 /cuda-programming-model-and-first-kernel.html 「出错了怎么查」一章。越界几十个字节通常不报错，因为硬件按页检查；memcheck 记住每次 cudaMalloc 的地址和大小，所以能报。PyTorch 里要设 PYTORCH_NO_CUDA_MEMORY_CACHING=1，否则越界到旁边的 Tensor 查不出来。漏了 __syncthreads() 时结果可能碰巧正确，racecheck 只看读写之间有没有同步。
</aside>

<!-- v -->

### 没跑满带宽的四个来源

| 来源 | 量级 | 能不能消除 |
|---|---|---|
| DRAM refresh、行切换、读写 turnaround、协议开销 | 可达带宽只有标称的 87–92% | 不能 |
| launch 延迟与尾部：最后一波 block 填不满 108 个 SM | 固定几微秒 | grid-stride 摊薄 |
| grid 太小时 SM 没填满 | $$n = 10^5$$ 时只有 400 个 block | 调 grid |
| 每线程只搬一个元素，在飞请求不够 | 需要约 1.2 MB 在飞 | 每线程搬 16 B |

Table: vector add 没跑满带宽的四个来源

<aside class="notes" markdown="1">
原文 /cuda-programming-model-and-first-kernel.html。A100 是 108 个 SM。计时必须用 event：用 CPU 时钟量一个异步 launch，量到的是提交时间。
</aside>

---
## 03 · 剖析：先算下界，再开 profiler

**ncu 先看 SoL：任一接近顶就不用改，都低才查延迟**

| ncu 读法 | 判断 |
|---|---|
| SOL > 80% | 到顶，换算法或减字节 |
| 两者 < 40% | latency-bound：看 stall 原因与占用率 |
| Sectors/Req ≠ 每线程字节数 | 没合并 |
| 寄存器 > 32 | 压占用率；128+ 是 GEMM 常态 |
| stall long scoreboard 60% + 占用 25% | SOL 已满就不用改；都低才是加 ILP 或提占用 |

<aside class="notes" markdown="1">
原文 /kernel-profiling-from-lower-bound-to-ncu.html。
结论原文：ncu 先看 **Speed-of-Light**：访存或算力任一接近顶就什么都不用改；**两者都低才是 latency-bound**，再看占用率的限制因素、加 ILP、改一处测一次。
每个 profiler 数字都要有参照：同一个 1.6 TB/s，对 RMSNorm 是「做到头了」，对 4096³ BF16 GEMM 说明在反复读同一份数据（分块正确只需 0.23 TB/s）。ncu 默认把时钟锁在基频，报告里的 duration 比 benchmark 慢一些，两者不要直接比。
</aside>

<!-- v -->

### 顺序：先算下界，ncu 放最后

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 150}}}%%
flowchart LR
    T["<b>① 理论下界</b><br/>bytes / BW"] --> TP["<b>② torch.profiler</b><br/>哪个算子慢"] --> NS["<b>③ nsys</b><br/>时间线有空隙吗"]
    NS --> G{"时间在 kernel<br/>之间还是内部"}
    G -->|"之间"| BTW["<b>修 launch 与同步</b><br/>CUDA graph、去 .item()"]
    G -->|"内部"| NCU["<b>④ ncu</b><br/>按 实测 / 下界 排<br/>只看 1–2 个 kernel"]
```

⑤ 按决策树改 kernel，回到 ①。

<aside class="notes" markdown="1">
原文 /kernel-profiling-from-lower-bound-to-ncu.html。nsys 开销只有几个百分点，可以跑整个前向；ncu 要把一个 kernel 重放几十次，所以用 `-k` / `-c` 过滤。文中那张 BF16 vector add 的 ncu 量级表是按字节数与硬件参数**推算**出来的参照区间，不是某次实测报告。
</aside>

<!-- v -->

### 常见误区

- 「stall 原因是 profiler 最有用的信息」——SOL 已满时等访存是正常的
- 「先打开 profiler 看热点」——没有下界就不知道热点该多快
---

## 04 · 访存合并：跑到 90% 之后只能减字节

**按 32 B sector 合并：连续 100%、跨步 2 是 50%、跨步 ≥32 B 是 12.5%**

![四种访问模式触碰的 sector：连续对齐 4 个 100%，起点偏移 4 B 5 个 80%，跨步 2 8 个 50%，跨步 8 每线程独占一个 sector，32 个 12.5%](/img/in-post/memory-coalescing-access-patterns.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /memory-coalescing-and-elementwise-kernels.html。90% 贴着物理上限，之后唯一优化是融合减少总字节数。
</aside>

<!-- v -->

### 在飞字节与需要多少 warp

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 220}}}%%
flowchart LR
    BW["带宽 2.0 TB/s"] --> L["Little's law<br/>在飞字节 = 带宽 × 延迟"]
    LAT["HBM 延迟 ~600 ns"] --> L
    L --> F["整卡需保持 ≈ 1.2 MB 在飞<br/>÷ 108 SM ≈ 11 KB / SM"]
    F --> A["每 warp 一条 32-bit 加载 = 128 B<br/>→ 需 ≈ 88 warp / SM，超过上限 64"]
    F --> B["每 warp 一条 128-bit 加载 = 512 B<br/>→ 需 ≈ 22 warp / SM"]
    F --> C["每 warp 两条 128-bit 在飞（ILP）<br/>→ 需 ≈ 11 warp / SM"]
    classDef k fill:#dbeafe,stroke:#1d4ed8
    class BW,LAT k
```

<aside class="notes" markdown="1">
原文 /memory-coalescing-and-elementwise-kernels.html。
</aside>

<!-- v -->

### 在飞请求怎样填满延迟

![请求随时间发出、返回，在飞数量填满延迟（缩小为每时隙接收 2 个请求、延迟 4 个时隙）](/img/in-post/memory-coalescing-and-elementwise-kernels-littles-law-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /memory-coalescing-and-elementwise-kernels.html 四.2，原文里这张图可以逐步播放。内存每时隙接收 2 个请求、延迟 4 个时隙，填满要 2 × 4 = 8 个在飞。4 个 warp 各一条加载：t2、t3 无请求可发，在飞停在 4，带宽 50%；8 个 warp：在飞 2、4、6、8 后稳定在 8；4 个 warp 各两条独立加载（x4[i]、b4[i]）同样到 8。A100 每 SM 约 11 KB：128-bit 加载要 ≈ 22 个 warp，32-bit 要 ≈ 88 个（超过 64），两条 128-bit 要 ≈ 11 个。
</aside>

<!-- v -->

## 要点

**合并到 32 B sector；90% 之后只能减字节**

| 要点 | 细节 |
|---|---|
| 16 B / 线程的向量化加载 | 「memory-bound 不需要高占用率」——1.2 MB 必须在飞 |
| AoS 里只读一个字段 | stride 12 B，32 个 `x` 分布在 384 B、12 个 sector 里，有效 128 B，效率 **33%** |
| 三个 elementwise kernel 各读写 16 B → 融合成一个 8 B | 90% 之后唯一的优化是减总字节数 |

Table: 访存合并之后还能做的三件事

---

## 05 · 按行归约（上）：慢在形态不在字节

**两级 shuffle：warp 内 5 步在寄存器里，栅栏 8 → 1**

| 量 | 数 |
|---|---|
| 128 MiB 的 RMSNorm | 67 µs（接近带宽） |
| bank conflict | bank = (addr / 4) mod 32；stride s → gcd(s, 32)-way |
| d ≤ 1024 | 一行一个 warp |
| 行数很少时 | 把一行切给多个 block，但归约顺序会随 batch 变 |

<aside class="notes" markdown="1">
原文 /row-wise-reduction-shared-memory.html。
结论原文：4096 维 RMSNorm 是 memory-bound 的，naive 慢 10 倍是**归约的形态**不是字节数；**warp shuffle 在寄存器里 5 步完成 warp 内归约**，不碰共享内存也不要栅栏；**共享内存只用来汇总跨 warp 的那 8 个数**，栅栏从 8 次降到 1 次。用它的两个算子在下篇（[《按行归约（下）——softmax 与 LayerNorm》](/row-wise-reduction-softmax-and-layernorm.html)）。
</aside>

<!-- v -->

### 一行数据走的路

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 150}}}%%
flowchart LR
    HBM["<b>HBM 一行 x</b><br/>8 KiB，读一次写一次"] -->|"16 B 向量化"| REG["<b>寄存器部分和</b><br/>FP32 累加"]
    REG --> WS["<b>warp 内 32 → 1</b><br/>5 步 shfl_xor"]
    WS --> BC["<b>整行标量广播</b><br/>rstd 或 m、l"]
    BC --> OUT["<b>第二遍写回 y</b>"]
    WS -. "d > 1024 多一跳" .-> SH["<b>shared 32 个部分和</b><br/>syncthreads 后 warp 0"] -.-> BC
```

<!-- v -->

### 缩小到 4 warp × 4 lane 走一遍

![按行归约的数据路径（缩小为 4 warp × 4 lane、d = 32）](/img/in-post/row-wise-reduction-shared-memory-row-path.svg)

<aside class="notes" markdown="1">
原文 /row-wise-reduction-shared-memory.html 总览，原文里这张图可以逐步播放。32 个 x 分两次读进 16 个线程的 buf[0]、buf[1]，线程 0 的平方和是 3² + (−1)² = 10；warp 内 off = 2、off = 1 两步 shuffle 后四个 warp 的和是 49、28、36、15；lane 0 写 red[wid]，__syncthreads()；线程 0 到 3 读回，warp 0 再归约得 128；线程 0 写回 red[0]，再 __syncthreads()，所有线程读到 128，rstd = rsqrt(128 / 32) = 0.5；第二遍 y = x × 0.5。真实规模是 256 线程、32 lane、shuffle 5 步。
</aside>

<!-- v -->


### 批不变：规约顺序随 batch 变

![vLLM v0.35.0 的 rms_norm 按 num_tokens 选线程数时同一行平方和的累加顺序（示意，FP32）](/img/in-post/row-wise-reduction-shared-memory-batch-invariance.svg){: style="max-height: 420px"}

**block 大小只看 d、不看行数，同一行在任何 batch 里逐位相同**

<aside class="notes" markdown="1">
原文 /row-wise-reduction-shared-memory.html 第十章。FP32 里 2^24 + 1 = 2^24：8 个平方值 2^24 与 7 个 1，4 个线程得 2^24 + 6，2 个线程得 2^24 + 4，精确和 2^24 + 7。vLLM v0.35.0 的 rms_norm 在 d = 4096 BF16 时少于 256 行用 512 个线程、否则 256 个；Reduce.cuh 行少时把一行切给多个 block（ctas_per_output）。批不变写法：一行一个 block、拆法只看 d、树形写死、不用浮点原子加；测试用 atol = rtol = 0 比 255 行与 300 行。代价：Thinking Machines 2025-09 的博客里 Qwen-3-8B 1000 个请求 26 s → 55 s，改进 attention 后 42 s。
</aside>

<!-- v -->

### 常见误区

- 「用 `atomicAdd` 做行归约最简单」——同地址串行化；float 加法不满足结合律、不可复现；树形归约 + shuffle，跨 block 只用原子计数
- 「没有原子操作、每次结果一样，就是批不变」——host 按行数换启动参数，同一行换个 batch 就换了规约顺序

---
## 06 · 按行归约（下）：softmax 要扫几遍

**128256 个 logits 片上放不下：按公式三遍，online 两遍，写 y 那遍省不掉**

| 量 | 数 |
|---|---|
| 一行 128256 个 BF16 | 250.5 KiB——寄存器和共享内存都放不下 |
| $$e^x$$ 溢出 | FP16 于 x > 11.09，BF16 / FP32 于 88.7——softmax 必须减最大值 |
| 短行（d ≤ 2048） | 一行一个 warp，三遍都在寄存器里，80–90% 带宽 |
| 长行 | 一行一个 block，用 online 把三遍减到两遍 |

$$
m' = \max(m, x),\quad l' = l\,e^{m - m'} + e^{x - m'},\qquad
m = \max(m_a, m_b),\ \ l = l_a e^{m_a - m} + l_b e^{m_b - m}
$$

<aside class="notes" markdown="1">
原文 /row-wise-reduction-softmax-and-layernorm.html。合并公式满足结合律，所以能跨线程、跨块、跨 partition 用——这正是 FlashAttention 与 PagedAttention v2 的 reduce 用的同一个公式（[《Attention Kernel》](/attention-kernels-flashattention-and-pagedattention.html)）。PyTorch v2.14.0 的 SoftMax.cu 有四条路径，分界就在一行放不放得进片上存储；128256 个 logits 那条路径真的读三遍。
</aside>
<!-- v -->

### online softmax：4 个 lane 两两合并 (m, l)

![online softmax 在 warp 内并行合并 (m, l)（缩小为 4 个 lane、d = 8）](/img/in-post/row-wise-reduction-softmax-and-layernorm-online-merge.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /row-wise-reduction-softmax-and-layernorm.html 第三章，原文里这张图可以逐步播放。x = [1, 3, 2, 5, 0, 4, 6, 1]，lane t 持有 x[t] 与 x[t + 4]。局部 (m, l)：(1, 1.3679)、(4, 1.3679)、(6, 1.0183)、(5, 1.0183)；off = 2 合并时 max 小的一方乘 e^(Δm)，lane 0 是 1.3679 × e⁻⁵ + 1.0183 ≈ 1.0275；off = 1 之后 4 个 lane 都是 (6, 1.5873)。真实 32 个 lane 合并 5 步。
</aside>

<!-- v -->
### LayerNorm：方差怎么算才准

![两遍公式 E[x²] − E[x]² 在均值偏离 0 时的相消](/img/in-post/row-wise-reduction-softmax-and-layernorm-cancellation.svg){: style="max-height: 420px"}

**Welford 递推一遍算准，两份状态也能合并**

<aside class="notes" markdown="1">
原文 /row-wise-reduction-softmax-and-layernorm.html 第七章。$$E[x^2] - E[x]^2$$ 是两个大数相减，均值偏离 0 时有效位被消掉；Welford 维护均值与二阶中心矩，合并公式与 online softmax 同构。RMSNorm 只要平方和，不受这个问题影响。
</aside>

<!-- v -->

### 常见误区

- 「online softmax 一定更快」——它减的是遍数；短行三遍都在片上，用它反而多做乘法
- 「方差就是 E[x²] − E[x]²」——两个大数相减会把有效位消掉
---

## 07 · GEMM 从 naive 到分块：让算术强度成为可设计的参数

**naive 读 512 GiB、I=0.25；128×128 分块 → 4 GiB、I=32**

![六版 SGEMM 在 A100 FP32 Roofline 上的位置：naive 在斜线最下方，分块逐版右移上升，v5 到 FP32 峰值 70–80%](/img/in-post/gemm-from-naive-to-tiled-roofline.svg){: style="max-height: 340px"}

<aside class="notes" markdown="1">
原文 /gemm-from-naive-to-tiled.html。137.4 GFLOP、192 MiB。「25% 占用率一定没压满硬件」——寄存器分块用 128 个寄存器换 ILP，compute-bound GEMM 的常态是低占用率 + 高 ILP。
结论原文：4096³ FP32 的理论 I = 683、下界 7.0 ms；naive 实际读 512 GiB、I = 0.25、只到峰值 1–3%；**分块 $$MNK(1/BM + 1/BN)$$**：128 × 128 → 4 GiB、I = 32；瓶颈从 L1/L2 请求迁到 shared 带宽再迁到 LDS 指令，寄存器分块靠 ILP。
一线程一输出时每次 FMA 要两条 LDS：对 shared 的强度 0.25 FLOP/B，每 SM 每周期 128 B 的 shared 带宽只够 32 FLOP，而峰值是每 SM 每周期 64 FMA = 128 FLOP——所以只到 25%。
</aside>

<!-- v -->

### 六个版本：每解决一层瓶颈，下一层浮出来

| 版本 | 做了什么 | $$I_{\text{HBM}}$$ | FP32 峰值 | 浮出的下一个瓶颈 |
|---|---|---:|---:|---|
| v1 naive | 一线程一输出，操作数全从全局读 | 0.25 | 1–3% | L1/L2 请求数、load 延迟 |
| v2 shared 分块 | 32×32 tile 进 shared | 8 | 10–20% | shared 带宽，上限 25% |
| v3 寄存器分块 | 每线程 8×8 外积 | 32 | 40–60% | LDS 指令数、bank conflict |
| v4 加载优化 | float4 加载 + A 转置存入 | 32 | 55–70% | 加载与计算串行 |
| v5 cp.async 流水 | 3 级环形 buffer，每 tile 一次同步 | 32 | 70–80% | LDS/FFMA 配比、残余 conflict |
| cuBLAS | warp tile 重映射、swizzle、epilogue 重排 | —— | 85–95% | —— |

Table: 六个版本的瓶颈迁移

<aside class="notes" markdown="1">
原文 /gemm-from-naive-to-tiled.html。百分比是对 FP32 峰值 19.5 TFLOPS 的比例。
</aside>

<!-- v -->

### shared 分块：一个 block 沿 K 走两段

![v2 shared memory 分块（缩小为 BM = BN = BK = 2、K = 4）](/img/in-post/gemm-from-naive-to-tiled-smem-tiles.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /gemm-from-naive-to-tiled.html 四.1，原文里这张图可以逐步播放。A 条带 [[1, 2, 1, 0], [0, 1, 2, 1]]，B 条带 [[1, 0], [2, 1], [0, 1], [1, 2]]。每段：加载 → 同步 → 每线程 BK 次 FMA → 同步；第 0 段后 acc = [[5, 2], [2, 1]]，第 1 段后 [[5, 3], [3, 5]]。As 的每个数被同一行 BN 个线程用到，这就是分块省下的全局读取。
</aside>

<!-- v -->

### cp.async：S = 3 的环形 buffer 逐轮轮转

![cp.async 三 stage 环形 buffer（K 方向 5 个 tile）](/img/in-post/gemm-from-naive-to-tiled-cp-async-ring.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /gemm-from-naive-to-tiled.html 六.2，原文里这张图可以逐步播放。prologue 发出 tile 0、1；第 t 轮 wait_group(1) + 同步等 tile t 落地，把 tile t + 2 发进上一轮刚算完的 buffer，再算 tile t。没有新 tile 时也 commit 空 group，保证 wait_group(1) 在最后一轮仍等到 tile 4。
</aside>

---

## 08 · Tensor Core GEMM（上）：从一条 mma 到 BF16 GEMM

**Tensor Core 不是更快的 FMA——累加器属于 warp、布局由指令定**

| 量 | 数 |
|---|---|
| 312 TFLOPS | FP32 的 16 倍 |
| `mma.sync.m16n8k16` | 4096 FLOP，占 8 周期 |
| BF16 4096³ | 100.7 MB、I = 1365、下界 0.44 ms |
| 未 swizzle 时的 `ldmatrix` | 一行 64 B 落 2 个 bank 组 = 4 路 conflict；一行 128 B 全落一组 = 8 路 |
| 手写到 cuBLAS | 80–90% |

<aside class="notes" markdown="1">
原文 /tensor-core-gemm-from-mma-to-bf16-gemm.html。
结论原文：Tensor Core **不是更快的 FMA**——只换最里面一层：累加器从属于线程变成属于 warp、布局由指令规定；`mma` 只允许约 8 条伴随指令，装载必须用 `ldmatrix` 且 shared 必须 **swizzle**。外面两层（一个 block 管 128×128、沿 K 三段轮转）不动。Hopper 怎么做在下篇（/tensor-core-gemm-hopper-and-cutlass.html）。
</aside>

<!-- v -->

### 三条数据流：FFMA、mma.sync、wgmma

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 160}}}%%
flowchart LR
    subgraph cc["CUDA Core（07）"]
        direction TB
        s1["<b>shared</b><br/>padding / 转置"] -- "LDS.128" --> r1["<b>寄存器片段</b>"] -- "FFMA ×64" --> a1["<b>acc[8][8]</b><br/>属于线程"]
    end
    subgraph amp["Ampere（本篇）"]
        direction TB
        s2["<b>shared</b><br/>XOR swizzle"] -- "ldmatrix.x4" --> r2["<b>fragment</b>"] -- "mma 一条 4096 FLOP" --> a2["<b>acc[4]</b><br/>属于 warp"]
    end
    subgraph hop["Hopper"]
        direction TB
        s3["<b>shared</b><br/>硬件 swizzle"] -- "wgmma 读 shared" --> a3["<b>acc</b><br/>属于 warpgroup"]
    end
    cc ~~~ amp ~~~ hop
```

<aside class="notes" markdown="1">
原文 /tensor-core-gemm-from-mma-to-bf16-gemm.html。三列的差别就是累加器归属、装载指令、swizzle 由谁负责；Hopper 省掉了寄存器这一跳。
</aside>

<!-- v -->

### ldmatrix.x4：一条指令装好 A fragment

![ldmatrix.x4 把 16×16 A 子块装成 32 个 lane 的 r0..r3](/img/in-post/tensor-core-gemm-from-mma-to-bf16-gemm-ldmatrix-steps.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文 /tensor-core-gemm-from-mma-to-bf16-gemm.html 四.2，原文里这张图可以逐步播放。每个 lane 给一行地址：row = lane mod 16，col = 8 × ⌊lane / 16⌋；第 i 个 8×8 矩阵的第 r 行拆成 4 对，分给 lane 4r..4r+3 的 r_i。lane 5 拿到 A[1][2..3]、A[9][2..3]、A[1][10..11]、A[9][10..11]，正好是 a0..a3。
</aside>

---
## 09 · Tensor Core GEMM（下）：Hopper 与 CUTLASS

**上篇那份代码搬到 H100 上喂不饱：算力翻倍，共享内存带宽没变**

| 量 | A100 | H100 |
|---|---|---|
| 每 SM 每周期乘加 | 1024 | 2048 |
| 共享内存带宽 | 128 B/周期 | 128 B/周期 |
| 64×32 warp tile 需要 | 96 B/周期 | 192 B/周期——只能用到 2/3 |
| 一条 mma / wgmma 占用 | 8 周期（4096 FLOP） | 4 周期；`wgmma.m64n256k16` = 262144 次 FMA |

<aside class="notes" markdown="1">
原文 /tensor-core-gemm-hopper-and-cutlass.html。Hopper 的三件东西正对这两处：TMA 一条指令搬一整段、地址计算交给 tensor map；wgmma 直接从共享内存读操作数，寄存器只剩累加器；warp 特化把线程分成只搬和只算两拨，`setmaxnreg` 把 producer 压到 40 个寄存器、consumer 给 232 个。代价是这些指令只属于一代：`sm_90a` 的 wgmma 在 Blackwell 上换成 tcgen05。本篇没有 Hopper 实测，代码以 CUTLASS v4.7.1 与 vLLM v0.35.0 的实例为准。
</aside>
<!-- v -->

### warp specialization：producer / consumer 围着 stage 转

![producer 与 consumer 围着 2 个 stage 的 10 个事件](/img/in-post/tensor-core-gemm-hopper-and-cutlass-warp-spec-steps.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文 /tensor-core-gemm-hopper-and-cutlass.html 五.3，原文里这张图可以逐步播放。full[s]：producer expect_tx + TMA 写完，tx-count 归零才翻转；empty[s]：consumer wgmma.wait_group 1 确认上一 stage 读完后 arrive。producer 领先 STAGES − 1 个 tile，consumer 始终有一组 wgmma 在飞。
</aside>

<!-- v -->
### CUTLASS：把每个决定变成一个类型参数

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
flowchart LR
    D["<b>device</b><br/>launch 与工作区"] --> K["<b>kernel</b><br/>分块调度、persistent"] --> C["<b>collective</b><br/>mainloop + epilogue"] --> TM["<b>TiledMma / TiledCopy</b><br/>谁做哪条 mma、谁搬哪一段"] --> L["<b>CuTe Layout</b><br/>Shape + Stride，谁拿哪个数"]
    CB["<b>CollectiveBuilder</b><br/>SM90 起按架构补齐搬运、fragment、mma、流水级数"] -.-> C
```

<aside class="notes" markdown="1">
原文 /tensor-core-gemm-hopper-and-cutlass.html 七、八章。CuTe 的 Layout = Shape + Stride，把 fragment 布局、swizzle、分块写成可组合的代数；`partition` 由线程—值布局算出每个 lane 的索引。`torch.matmul` 走 cuBLAS / cuBLASLt；vLLM 自己拼 CUTLASS 是为了把量化的反量化放进 epilogue。
</aside>

<!-- v -->

### 常见误区

- 「换一代硬件只要改 `-arch`」——Ampere 的写法在 H100 上跑得起来但喂不饱，wgmma 这类指令连 PTX 层都不兼容
- 「CUTLASS 只是一堆模板，不如自己写」——它把七个决定变成类型参数、按架构补齐，正是为了让这部分代码跨代存活
---

## 10 · Triton：块级编程与编译器的边界

**编译器写 matmul：代码只剩三分之一，到 cuBLAS 80–95%**

| kernel | Triton | CUDA |
|---|---|---|
| vector add | 12 行 | 50–80 行 |
| softmax | 25 行 | 100–150 行 |
| matmul | 60 行 | 200–300 行 |

<aside class="notes" markdown="1">
原文 /triton-block-level-programming.html。
结论原文：编译器替你做了合并、流水、`ldmatrix`、swizzle、mma 选择——matmul **少 80% 代码、到 cuBLAS 80–95%**；差的 10% 在 warp specialization、epilogue 布局转换、小 shape tile、指令调度。
补充要点：两个旋钮：`num_warps`、`num_stages`；`tl.arange` 要 2 的幂——都是执行模型的影子；何时手写：热点 GEMM / attention、特殊指令、Hopper 特性、跨 block 协作
计时用 `triton.testing.do_bench`：默认每次迭代前写 256 MB 冲掉 L2，但 `return_mode` 默认是 `"mean"`（均值），要中位数得传 `return_mode="median"`。
</aside>

<!-- v -->

### 谁决定什么

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 170}}}%%
flowchart LR
    SRC["<b>程序员写</b><br/>块级张量代码<br/>没有 threadIdx"] --> JIT["<b>launch 时定下</b><br/>BLOCK、num_warps<br/>num_stages"]
    JIT --> TTGIR["<b>编译器决定</b><br/>每个张量选 layout<br/>合并、流水、swizzle"]
    TTGIR --> EDGE["<b>剩下那 10%</b><br/>warp 分工、epilogue<br/>小 shape、指令调度"]
    classDef code fill:#dff5e1,stroke:#1e8449
    classDef comp fill:#fdf1d6,stroke:#b9770e
    classDef edge fill:#fde2e2,stroke:#c0392b
    class SRC code
    class JIT,TTGIR comp
    class EDGE edge
```

<!-- v -->


### 常见误区

- 「用 Triton 就不必理解执行模型」——性能直觉全来自 CUDA；出问题读 TTGIR 与 PTX

---

## 11 · FlashAttention：省的是 IO 不是 FLOPs

**不物化 S、P：online softmax 逐块累加，HBM 132 → 66 MiB（近 4 MiB）**

![一个 block 沿 K/V 块扫过去做了什么：逐块算 S_ij、更新 m 与 l、累加进 O_i](/img/in-post/attention-kernels-flash-tile-scan.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /attention-kernels-flashattention-and-pagedattention.html。FLOPs 略多；decode 每步读全部 KV，分页只改地址不改字节。
</aside>

<!-- v -->

### 两行 Q 扫过两个 K/V tile：(m, l, O) 怎么 rescale

![一个 block 沿 K/V tile 更新 (m, l, O)（缩小为 2 行 Q、2 个 tile、d = 1）](/img/in-post/attention-kernels-flash-online-tiles.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /attention-kernels-flashattention-and-pagedattention.html 三.2，原文里这张图可以逐步播放。Q = [1, −1]，K = [1, 3, 2, 5]，V = [10, 20, 30, 40]。第 0 行 tile 1 后 m = 3、l ≈ 1.1353、O ≈ 21.35；tile 2 把 max 刷新成 5，α = e⁻² ≈ 0.1353，旧的 l、O 乘 α 后再加本块，l ≈ 1.2034、O ≈ 44.38，输出 36.88。第 1 行 max 不变，α = 1，输出 16.09。
</aside>

<!-- v -->

### PagedAttention v1：warp 轮流查 block table，跳到散落的物理块读 K

![paged_attention_v1 QK 段：2 个 warp 轮流查 block table、跳到物理块读 K（缩小为 2 个 warp、seq_len = 60）](/img/in-post/attention-kernels-paged-v1-qk-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /attention-kernels-flashattention-and-pagedattention.html 六.2，原文里这张图可以逐步播放。block_table[s] = [7, 2, 5, 4]，seq_len = 60，BLOCK_SIZE = 16：warp 0 处理逻辑块 0、2（物理块 7、5），warp 1 处理 1、3（物理块 2、4），`block_idx += NUM_WARPS`；token 60–63 被 mask 写 0；两个 warp 的 qk_max 经 red_smem 归约。真实是 4 个 warp，每个 warp 16 个 thread group 对应一个块的 16 个 token。
</aside>

<!-- v -->

### 标准三个 kernel 往返 HBM vs 一个 kernel

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 190}}}%%
flowchart TB
    subgraph std["标准：三个 kernel，S 与 P 往返 HBM"]
        direction LR
        q1["Q, K 各 1 MiB"] --> g1["GEMM #1"] -- "写 / 读 S 32 MiB" --> sm1["softmax"] -- "写 / 读 P 32 MiB" --> g2["GEMM #2"] --> o1["O 1 MiB"]
    end
    subgraph fa["FlashAttention：一个 kernel，S / P 只在片上"]
        direction LR
        q2["Qᵢ, Kⱼ, Vⱼ tile"] --> g3["Sᵢⱼ 寄存器"] --> sm2["online softmax<br/>更新 m, l"] --> g4["Oᵢ += P̃ᵢⱼ Vⱼ"] -- "遍历完写 1 次" --> o2["O 1 MiB"]
    end
    std ~~~ fa
    classDef hbm fill:#fde2e2,stroke:#c0392b
    classDef chip fill:#dff5e1,stroke:#1e8449
    class q1,o1,q2,o2 hbm
    class g3,sm2,g4 chip
```

<aside class="notes" markdown="1">
原文 /attention-kernels-flashattention-and-pagedattention.html。N = 4096、d = 128：4N²d = 8.6 GFLOP；标准 I ≈ 62；HBM 流量 Θ(N²d²/M)。
</aside>

<!-- v -->

### decode：每 token 读多少 KV，决定了什么

| 量 | 数 |
|---|---|
| Llama-3-8B 每 token KV | 128 KiB |
| B × s > 约 131k token 时 | KV 读取超过权重读取 |
| PagedAttention | block 表把逻辑块映射到物理块：**只改地址不改字节**，解决碎片与共享前缀 |
| FlashDecoding | 沿序列维切 split-K，让小 batch 也填满 SM |

<!-- v -->


### 常见误区

- 「FlashAttention 快是因为算得少」——FLOPs 略多，快在不物化 N² 矩阵

---

## 12 · 量化 GEMM：用指令换字节

**INT4 字节 ÷4、FLOPs 不变——decode 15.0 → 4.65 GB，快 3.2 倍**

![W4A16 与 BF16 GEMM 时间随 M 的变化：M 小时 W4A16 在下方；M ≈ 44 后差距缩小，M ≈ 170 后 BF16 略快](/img/in-post/quantized-gemm-w4a16-roofline.svg){: style="max-height: 340px"}

<aside class="notes" markdown="1">
原文 /quantized-gemm-w4a16-fp8-and-nvfp4.html。BF16 I ≈ M、W4A16 I ≈ 4M；E4M3 max 448 无 inf。
结论原文：INT4 weight-only GEMM **字节 ÷ 4、FLOPs 不变、多几条解包指令**——decode 在斜线上受益（15.0 → 4.65 GB，7.5 → 约 2.3 ms），prefill 在屋顶上不动甚至下沉；FP8 字节与 FLOPs **同时**减半；NVFP4 把块内 scale 交给硬件在 tcgen05 里直接乘。
转折点：M ≈ 44 时 INT4 开始卡算力，M ≈ 170 时 BF16 也卡算力、收益归零。Marlin 用权重重排让 ldmatrix 一次装满、stripe 切分加跨 block 归约，让 M 大一点也快。
</aside>

<!-- v -->

### INT4 反量化：magic number 代替 cvt

![一个 int32 的 8 个 INT4 经 lop3、hsub2、hfma2 解成 4 个 half2](/img/in-post/quantized-gemm-int4-dequant-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /quantized-gemm-w4a16-fp8-and-nvfp4.html 三.1，原文里这张图可以逐步播放。q = 0x320EB795，e0..e7 = 5, 9, 7, 11, 14, 0, 2, 3。lo = (q & 0x000f000f) | 0x64006400 = 0x640E6405，按 FP16 读是 1029、1038，hsub2 减 1032 得 −3、6；hi = 0x64006490 是 1168、1024，hfma2 乘 1/16 加 −72 得 1、−8。一次 dequant 只解 4 个元素（4 条指令）；调用方 q >> 8 = 0x00320EB7 再调一次，解出 e2、e6、e3、e7 = −1、−6、3、−5。
</aside>

<!-- v -->


### 常见误区

- 「INT4 量化全面提速」——M 小于约 44 时接近 4 倍，到约 170 归零；prefill 要 FP8
- 「FP8 就是把 BF16 换成 FP8」——激活要动态量化，per-block 的 scale 必须进 K 循环

---
## 13 · 融合与 MoE：GEMM 之外的那七八个 kernel

**融合省多少，取决于 GEMM 有多快**

| Llama-3-8B 一层 prefill（T = 8192，下界） | GEMM + attention | 小 kernel 合并前 → 后 | 整层快 |
|---|---|---|---|
| A100 · BF16 | 13.2 ms | 1.04 → 0.74 ms | **2%** |
| H100 · FP8 | 2.4 ms | 0.82 → 0.42 ms | **13%** |

**省的是中间结果往返显存的字节：残差 + RMSNorm + 量化 13 B → 7 B**

<aside class="notes" markdown="1">
原文 /fused-and-moe-kernels.html。decode 时字节可以忽略，省的是发射次数，这时该用的是 CUDA graph。所以「融合能省多少」没有脱离上下文的答案：GEMM 越快、精度越低，融合的相对收益越大。
</aside>
<!-- v -->

### decoder layer 的其余融合

| 融合 | 每元素字节 |
|---|---|
| residual + RMSNorm | 10 → 8 B |
| RMSNorm + FP8 量化 | 7 → 3 B |
| SiLU × up（SwiGLU 激活） | 三读一写 → 两读一写 |
| RoPE + KV 写入 | 省一次往返；Llama-3-8B、T = 8192 时 q 与 k 共 160 MiB 读写，A100 下界约 84 µs |

<!-- v -->

### moe_align_block_size：一次计数排序

![moe_align_block_size 计数、上取整、前缀和、原子散写（缩小为 T = 5、k = 2、E = 3、block_size = 4）](/img/in-post/fused-and-moe-kernels-moe-align-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /fused-and-moe-kernels.html 五.3，原文里这张图可以逐步播放。topk_ids 扁平后 [0, 2, 1, 0, 0, 1, 2, 0, 0, 1]；计数 5、3、2，上取整到 4 的倍数 8、4、4，exclusive 前缀和 0、8、12、16，num_tokens_post_pad = 16；expert_ids = [0, 0, 1, 2, −1]（缓冲区 cdiv(19, 4) = 5 个 tile）。第二个 kernel 对 cumsum_buffer[e] 原子加 1 拿位置，sorted_token_ids = 0 3 4 7 8 · · · | 2 5 9 · | 1 6 · ·，pad 位填 numel = 10。
</aside>

<!-- v -->
### 常见误区

- 「融合快是因为省了 launch」——赢的主要是中间结果往返显存的字节
- 「MoE 比 dense 省算力所以更快」——每个专家的 M 被 E 除小了，更靠 memory-bound 一侧
---
## 14 · 测试与 benchmark：证明它又对又快

**对：参考实现 + compute-sanitizer；快：先测准一个数，再判断差是不是噪声**

| 要证明的 | 两步 |
|---|---|
| 对（容差能看见的） | 输入转 FP32、用基本算子算、转回 BF16；BF16 一格 0.78%，rtol 1.6e-2 够用；形状覆盖 0 行、769、5125、不连续输入 |
| 对（容差看不见的） | 多读一个数在 d = 4096 时只差 0.01%——行间空隙填 1e4；越界、竞争、未初始化要关掉缓存分配器再跑 compute-sanitizer |
| 快（一个数准不准） | 空跑、冲 L2、GPU event、取中位数，并算出离带宽上限多远 |
| 快（两个数差多少） | 单次抖动 2% 时一次测量有 15% 的机会误报；新旧交替 ≥ 5 轮，超过 3% 的形状再测 9 轮 |

<aside class="notes" markdown="1">
原文 /testing-and-benchmarking-a-kernel.html。`load_inline` 出来的函数对 PyTorch 是黑盒：要用 `TORCH_LIBRARY` 注册、补 `register_fake`、用 `opcheck` 验证，否则 `torch.compile` 在这里 graph break。一份代码跑几代 GPU 靠编译期的 `__CUDA_ARCH__` 与 `-gencode`、运行期按 compute capability 选实现。
</aside>

<!-- v -->

### 容差看不见的两类错

![容差比对看不见的两类错误：多读一个数、shared memory 竞争](/img/in-post/testing-and-benchmarking-a-kernel-sanitizer-blind-spots.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /testing-and-benchmarking-a-kernel.html 第五章。memcheck / initcheck 要设 `PYTORCH_NO_CUDA_MEMORY_CACHING=1`，否则 2 MiB 段内的越界不报。
</aside>

<!-- v -->

### 噪声里的 4%

![同一个 kernel 多次测量的分布，以及两版交替测量时的判断](/img/in-post/testing-and-benchmarking-a-kernel-noise.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /testing-and-benchmarking-a-kernel.html 六、七章。五个噪声来源：时钟频率、其他进程、L2 残留、计时范围、尾部效应。不 flush L2（A100 40 MB、H100 50 MB）量到的是 L2 带宽，数字虚高数倍。
</aside>

<!-- v -->

### 常见误区

- 「测试全过就说明 kernel 是对的」——越界读在容差里看不见
- 「比原来快 4% 就是优化成功」——单次抖动 2% 时，一次测量有 15% 的机会误报
---

## 15 · Kernel DSL 的版图：同一个 GEMM 的九种写法

**写到哪一层，下面的决定就交给库或编译器**

| 写法 | 程序员写到 | 谁生成 PTX | 硬件 |
|---|---|---|---|
| CUDA C++ | 线程 | nvcc，构建时 | NVIDIA |
| CUTLASS / CuTe C++ | 线程—值布局（类型） | nvcc，构建时 | NVIDIA |
| CuTe DSL | 线程—值布局（Python） | MLIR，首次调用 | NVIDIA，SM80 起 |
| FlyDSL | 线程—值布局（Python） | MLIR，首次调用 | AMD |
| ThunderKittens | warp 的寄存器 tile | nvcc，构建时 | NVIDIA |
| Gluon | block tile + layout 自己写 | LLVM，首次调用 | NVIDIA |
| Triton | block tile | LLVM，首次调用 | NVIDIA、AMD |
| TileLang | block tile，存储层级与流水自己标 | 生成 CUDA C++ → nvcc / NVRTC | NVIDIA、AMD、Metal |
| Helion | 按什么切块，tile 大小交给 autotuner | 下降到 Triton | 与后端一致 |
| cuTile | tile 形状 + 几个编译提示 | Tile IR，首次调用 | NVIDIA |

<aside class="notes" markdown="1">
原文 /kernel-dsl-landscape-one-gemm-nine-ways.html。一个 BF16 Tensor Core GEMM 有七个决定：block tile、线程映射、global → shared 搬运、swizzle、fragment、mma 与 warp 排布、流水。CUDA C++ 全部手写（约 150 行）；CUTLASS 写成类型，CollectiveBuilder 按架构补齐；CuTe DSL 与 CuTe C++ 同构，换成 Python 与 JIT，FlyDSL 是 AMD 上同一类写法；ThunderKittens 的 tile 是类型，流水与 warp 分工手写；Triton 只给 BLOCK_*、num_warps、num_stages，Gluon 用同一个编译器但把 layout、共享内存、异步拷贝要回来；TileLang 显式分配 shared / fragment、T.Pipelined，布局由推断得出；Helion 连 tile 大小都交给 autotuner；cuTile 只给 tile 形状和几个编译提示。vLLM v0.35.0 同时用五种。版本：CUTLASS v4.7.1、nvidia-cutlass-dsl 4.8.0、TileLang 0.1.12、Helion 1.4.0、ThunderKittens 2.0 的 commit 41f4c2a、cuTile 随 CUDA Toolkit 13.2。TileLang 在 vLLM 里写的是 DeepSeek V4 的 mHC（流形约束超连接）：残差扩成 hc_mult 条流，子层前 mhc_pre 算 pre / post / comb 三组权重（comb 用 Sinkhorn 压成双随机矩阵），子层后 mhc_post 把子层输出和各条旧流混合成新流。
</aside>

<!-- v -->

### 写到哪一层

![同一个 BF16 GEMM 的 tile 层级，以及各种写法的程序员写到哪一层（A100，示意）](/img/in-post/kernel-dsl-landscape-one-gemm-nine-ways-tile-levels.svg){: style="max-height: 480px"}

<!-- v -->

### 谁生成 PTX

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
flowchart LR
    AOT["<b>构建时 nvcc</b><br/>CUDA C++、CUTLASS / CuTe C++、ThunderKittens"] --> PTX["<b>PTX</b><br/>ptxas → SASS"]
    TL["<b>TileLang（首次调用）</b><br/>生成 CUDA C++ → nvcc / NVRTC"] --> PTX
    DSL["<b>CuTe DSL / FlyDSL（首次调用）</b><br/>MLIR 下降"] --> PTX
    TR["<b>Triton / Gluon / Helion（首次调用）</b><br/>LLVM NVPTX"] --> PTX
    CT["<b>cuTile（首次调用）</b><br/>Tile IR → tileiras"] --> PTX
```

<!-- v -->

### 常见误区

- 「CuTe DSL 比 CuTe C++ 抽象层次更高」——两者同构，程序员做同样多的决定
- 「TileLang 就是另一个 Triton」——它显式分配 shared / fragment、可指定布局、能下到线程级，生成的是 CUDA C++

---

## 16 · 从 CUDA 到昇腾：同一个 Add 换执行模型

**不变**：每元素两读一写、一次加法；先正确性、后性能。

**改变**：线程索引 → 每核一段再分 tile；直接全局 load/store → 显式 `CopyIn → Compute → CopyOut`。

| CUDA 概念 | Ascend C 的对应与边界 |
|---|---|
| grid / blockIdx | launch 的 blockDim / GetBlockIdx（9.2 起叫 numBlocks / block_idx）；不要混淆 block 内线程数 |
| 显式暂存与生产者/消费者同步 | TPipe / TQue / LocalTensor；队列不是 warp |
| cp.async 与流水 | 两块 buffer 提供重叠机会，不承诺加速 |
| Tensor Core / CUTLASS | Cube / Matmul；只是功能角色与分层分块的类比 |

Table: CUDA 与 Ascend C 的核心映射

<aside class="notes" markdown="1">
原文 /ascend-cann-from-cuda-to-ascend-c.html。文档按 CANN 9.2.1，逐段读的样例源码是 CANN 8.0.0 配套的 samples tag v0.2-8.0.0.beta1，框架接入那条路读 vllm-ascend v0.35.0rc1；本文环境没有 CANN / NPU。
分离模式：AI Vector 核有 MTE2、MTE3、Vector、Scalar 四个执行单元和 GM、UB 两种存储；AI Cube 核有 MTE1、MTE2、Cube、Scalar 四个执行单元，以及 L1、L0A、L0B、L0C、BT、Fixpipe Buffer 加 GM。耦合模式对应 Atlas 推理 / 训练系列与 Atlas 200I/500 A2，分离模式对应 Atlas A2、A3 与 Ascend 950。
CANN 9.2 起 blockDim 改叫 numBlocks、GetBlockIdx() 改成 block_idx、QuePosition 改叫 TPosition，样例变成单文件 .asc；另有为 Ascend 950 架构新增的 SIMT 编程模型，那一套里有 threadIdx。旧名字没有失效。
</aside>

<!-- v -->

### TQue 双缓冲：两块 buffer 的 set / wait 怎么放行、怎么挡住

![TQue 双缓冲：inQueueX 两块 buffer 的 9 个依赖事件（缩小为前 3 个 tile，只讲依赖不画耗时）](/img/in-post/ascend-cann-from-cuda-to-ascend-c-tque-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /ascend-cann-from-cuda-to-ascend-c.html 六.3，原文里这张图可以逐步播放。EnQue 发 set、DeQue 发 wait 挡写后读；AllocTensor 发 wait、FreeTensor 发 set 挡读后写。tile 0、2 用 buffer 0，tile 1 用 buffer 1：CopyIn(1) 不等 Compute(0)；CopyIn(2) 要等 Add tile 0 读完、FreeTensor 发 set。每块 128 个 half（256 B），每核 16 轮。
</aside>

<!-- v -->

### 账本不是性能报告

- 固定 FP16 `[8,2048]`：8 个逻辑块，每块 16 轮 × 128 元素。
- 三队列各两块 buffer：payload **1536 B**；逻辑全局流量 **98304 B**；$$I = 1/6$$。
- NumPy 账本只验证覆盖与参考值；CANN CPU 调试、仿真、真机不能互相冒充。
- 本篇未编译或运行 Ascend C；**没有真实 NPU 性能数据**。

---
## 贯穿线：同一张 Roofline

| 篇 | 在 Roofline 上做了什么 |
|---|---|
| 01 | 画出这张图：ridge 156 / 295 |
| 02 · 03 | 先算下界、再测、再用 ncu 的 SOL 解释差距 |
| 04 | 斜线上的 kernel 贴到 90% 带宽；之后只能减字节（融合） |
| 05 · 06 | 归约形态让 memory-bound kernel 离斜线 10 倍；shuffle 贴回去，online softmax 再减一遍 |
| 07 · 08 · 09 | 分块把 I 从 0.25 抬到 32 再到 1365，从斜线爬上屋顶；Tensor Core 把屋顶抬高 16 倍，Hopper 再翻一倍 |
| 10 | 编译器替你走前面几篇的路，差一截在换手与小 M |
| 11 | FlashAttention 把 attention 从斜线搬到屋顶（减 IO） |
| 12 · 13 | INT4 沿斜线右移（减字节）、FP8 同时右移和抬顶；融合把中间结果留在片上 |
| 14 | 证明工作点真的移动了，而不是噪声 |
| 15 | 不移动工作点：换的是谁来决定 tile、布局、流水 |
| 16 | 账本可迁移，执行模型与 profiler 要换；小 Add 不代表 HBM 带宽 |

---

## 常见误区

- 「GPU 利用率 90% 说明 kernel 跑得好」——看字节、FLOPs 与 Roofline
- 「launch 后用 CPU 时钟计时」——量到的是提交时间
- 「stall 原因是 profiler 最有用的信息」——先看 SOL
- 「跑到 90% 带宽还能在 kernel 内部再挤」——可达带宽只有标称 87–92%
- 「memory-bound 不需要高占用率」——1.2 MB 必须在飞
- 「online softmax 一定更快」——短行三遍都在片上，用它反而多做乘法
- 「GEMM 算术强度 683 所以怎么写都 compute-bound」——naive 实际 0.25
- 「Tensor Core 只是更快的 FMA」——累加器归属、布局、装载、指令预算全变
- 「换一代硬件只要改 `-arch`」——Ampere 的写法在 H100 上喂不饱
- 「FlashAttention 快是因为算得少」——FLOPs 略多，省的是 HBM 往返
- 「INT4 量化全面提速」——M 小于约 44 时接近 4 倍，到约 170 归零
- 「融合快是因为省了 launch」——赢的主要是字节
- 「测试全过就说明 kernel 是对的」——越界读在容差里看不见
- 「CuTe DSL 比 CuTe C++ 抽象层次更高」——两者同构，换的是语言与编译方式
{: .fragments}

---

## 十六个出口

| 篇 | 一个公式 / 一个数 |
|---|---|
| 01 | $$T = \max(F/P,\ B/BW)$$；ridge 156 / 295 |
| 02 | 3 GiB → 1.61 ms；估计 80–90% |
| 03 | SOL > 80% 到顶、两者 < 40% latency-bound |
| 04 | 32 B sector；1.2 MB 在飞；≥ 22 warp / SM |
| 05 | bank = (addr/4) mod 32；两级 shuffle，栅栏 8 → 1 |
| 06 | $$l = l_a e^{m_a - m} + l_b e^{m_b - m}$$；三遍 → 两遍 |
| 07 | $$MNK(1/BM + 1/BN)$$；128×128 → I = 32 |
| 08 | mma m16n8k16 = 4096 FLOP；swizzle |
| 09 | H100 每 SM 2048 FMA / 周期，shared 仍 128 B；wgmma 读 shared |
| 10 | 60 行 vs 200–300 行；80–95% |
| 11 | 132 → 66 MiB（实际 4）；$$\Theta(N^2d^2/M)$$ |
| 12 | W4A16 I ≈ 4M；15.0 → 4.65 GB，快 3.2 倍；收益到 M ≈ 170 归零 |
| 13 | 13 B → 7 B；整层快 2%（A100 BF16）/ 13%（H100 FP8） |
| 14 | rtol 1.6e-2；一次测量误报率 15%，交替 ≥ 5 轮 |
| 15 | 七个决定；PTX 由 nvcc / MLIR / LLVM / Tile IR 四条路生成 |
| 16 | 8 × 2048；16 × 128；1536 B 队列 payload；性能留待 NPU 实测 |
---

## 下一步

- **往上**：《PyTorch 深度实践》的《扩展 PyTorch（上）》《性能优化与调试》——自定义算子怎么接入、profiler 怎么读；《vLLM 源码》——FlashAttention / PagedAttention 在引擎里的位置
- **往旁**：《ML 编译器》——Triton 之后编译器还做了什么；《通信与互连》——kernel 之外的另一半时间
- **算法侧**：《现代 LLM 结构》的《前向的算量与访存量》的 Roofline 是同一张图
- 原文总纲：`/gpu-kernel-engineering.html`；通关自测在系列总结
