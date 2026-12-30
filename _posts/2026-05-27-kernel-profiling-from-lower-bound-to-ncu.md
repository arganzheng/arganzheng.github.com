---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（03）：剖析——从理论下界到 ncu"
subtitle: "Profiling a Kernel: From the Lower Bound to Nsight Compute"
date: 2026-05-27 12:00:00
tags: [CUDA, GPU, Profiling, AI, AI-Infra]
catalog: true
---

[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html)写了两个只差数据类型的 vector add，算出 FP32 版接近可达屋顶，BF16 版估计只有标称带宽的 60–80%，并按硬件参数推断：BF16 版慢在同时在飞的读太少。推断要用工具证实。这一篇讲怎样用 Nsight Systems（nsys）和 Nsight Compute（ncu）找到一个 kernel 慢的原因，并回答剖析时最常碰到的问题：

> **ncu 报告说 occupancy 只有 25%、60% 的 stall 是 long scoreboard，下一步该改什么？[^q0]**

occupancy 是一个 SM 上驻留的 warp 数占上限 64 的比例；long scoreboard 是「warp 在等显存数据」这种等待的名字。两者都会在第四章讲清。

## 一、总览

剖析按从外到内的顺序做，每一步都决定要不要走下一步：先算下界，知道这个 kernel 该跑多快（第二章）；再看时间线，确认时间确实花在 kernel 里面（第三章）；然后打开这个 kernel 看它的计数器（第四章）；最后把几组数合起来，决定改哪里（第五章）。全篇的例子是上一篇的 BF16 vector add。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从理论下界、时间线到 kernel 内部，再把数字变成改法
flowchart TB
    C2["<b>先算下界，再开 profiler（第二章）</b><br/>• 同一个数字，可能是到头了，也可能全错<br/>• BF16 vector add：1.5 GiB，下界 0.81 ms"]
    C3["<b>nsys：时间花在 kernel 之间还是里面（第三章）</b><br/>• 时间线与 NVTX 标记<br/>• 空隙从哪来<br/>• 和 torch.profiler 怎么分工"]
    C4["<b>ncu：一个 kernel 的五组数（第四章）</b><br/>• 离屋顶多远（Speed of Light）<br/>• 搬了多少字节、一次搬多少（Memory）<br/>• warp 在等什么（stall）<br/>• 有多少 warp 在（occupancy）<br/>• 尾部、执行单元与源码行"]
    C5["<b>从数字到改法（第五章）</b><br/>• 决策树<br/>• 回答 occupancy 25%、long scoreboard 60%<br/>• 用回 BF16 vector add"]
    C2 -->|"差距有了，先定位在哪一层"| C3
    C3 -->|"确认是 kernel 里面慢"| C4
    C4 -->|"五组数合起来怎么判断"| C5
    classDef out fill:#e3f2fd,stroke:#1565c0
    classDef inn fill:#fff3e0,stroke:#b45309
    classDef act fill:#e8f5e9,stroke:#2e7d32
    class C2,C3 out
    class C4 inn
    class C5 act
```

**说明**：

- **先算下界**：profiler 只告诉你现在多快，不告诉你能多快；没有下界，数字没法判断好坏（[第二章](#二先算下界再开-profiler)）。
- **nsys**：看整个程序的时间线。kernel 之间的空隙不归 kernel 管，先排除（[第三章](#三nsys时间花在-kernel-之间还是里面)）。
- **ncu**：把一个 kernel 重放几十次，读出硬件计数器。报告很长，只看五组（[第四章](#四ncu一个-kernel-的五组数)）。
- **从数字到改法**：单独一个数不能定结论，要按固定顺序合起来看（[第五章](#五从数字到改法)）。

本文没有 GPU 实测数据。报告里该出现的数值，凡是能从字节数和硬件参数推出来的都标明是推算；举例用的测量值写成「假如测到」。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 先算下界，再开 profiler | 同一个 1.6 TB/s，两种结论<br/>本篇的例子 |
| 三 | nsys | 两个工具的分工<br/>给程序打标记、采集、读表<br/>空隙从哪来<br/>和 `torch.profiler` 的关系 |
| 四 | ncu | 命令行<br/>离屋顶多远<br/>访存<br/>warp 在等什么<br/>occupancy<br/>尾部、执行单元与源码行 |
| 五 | 从数字到改法 | 决策树<br/>四步回答核心问题<br/>BF16 vector add 的诊断 |
| 六 | 本文小结 | 要点与速查表 |
| 七 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、先算下界，再开 profiler

### 1. 同一个 1.6 TB/s，两种结论

假如 ncu 报告某个 kernel 的显存吞吐是 1.6 TB/s，A100 标称 2.0 TB/s，也就是 80%。这个数好不好，要看是哪个 kernel：

| | FP32 vector add，2²⁸ 个元素 | 4096 × 4096 的 BF16 矩阵乘 |
|---|---|---|
| 至少要搬多少字节 | 3 GiB | 三个矩阵各一遍，96 MiB |
| 类型 | memory-bound | compute-bound |
| 理论时间 | 1.61 ms，由字节数决定 | 0.44 ms，由 FLOPs 决定 |
| 在理论时间里需要的吞吐 | 2.0 TB/s | 96 MiB ÷ 0.44 ms ≈ 0.23 TB/s |
| 测到 1.6 TB/s 说明 | 接近可达屋顶，没多少可改 | 同一份数据被反复读了很多遍，写法有问题 |

Table: 同样测到 1.6 TB/s，两个 kernel 的结论相反

所以打开 profiler 之前先写下三个数：**至少要搬多少字节、要做多少 FLOPs、理论时间是多少**。算法见[《GPU 为什么这样设计》的「Roofline 与硬件代际」一章](/gpu-architecture-and-roofline.html#六roofline-与硬件代际)。

### 2. 本篇的例子：BF16 vector add

| 项 | 值 | 怎么来的 |
|---|---|---|
| 读 | 1 GiB | 2 个数组 × 2²⁸ × 2 B |
| 写 | 512 MiB | 1 个数组 |
| 理论下界 | 0.81 ms | 1.5 GiB ÷ 2.0 TB/s |
| 可达屋顶（估计） | 0.87–0.92 ms | 按 1.75–1.85 TB/s |
| 假如测到 | 1.2 ms | 标称带宽的 67% |

Table: BF16 vector add 剖析前的参照数（A100，n = 2²⁸）

1.2 ms 比可达屋顶慢三成多，值得查。下面就用这个「假如」一路查到底。

## 三、nsys：时间花在 kernel 之间还是里面

### 1. 两个工具的分工

| | Nsight Systems（nsys） | Nsight Compute（ncu） |
|---|---|---|
| 看什么 | 整个程序的时间线：CPU 在做什么，每个 kernel 何时开始、何时结束 | 单个 kernel 内部的硬件计数器 |
| 怎么采 | 程序正常跑一遍，边跑边记 | 把选中的 kernel 重放几十遍，每遍采一部分计数器 |
| 开销 | 小，可以跑完整的程序 | 大，只能选一两个 kernel |
| 回答 | 时间花在哪个 kernel、哪段空隙上 | 这个 kernel 为什么慢 |

Table: nsys 与 ncu 的分工

顺序是先 nsys 后 ncu。一个只占 2% 时间的 kernel 不值得开 ncu；GPU 大部分时间空着的程序，把 kernel 改快也没有用。

### 2. 打标记、采集、读表

程序里 kernel 多了以后，光看 kernel 名分不清是哪一步发射的。**NVTX** 是一组打标记的函数，在代码里圈出一段并起个名字，nsys 会把它画在时间线上。给上一篇的 `vector_add.cu` 加两对标记：

```cpp title="vector_add.cu：给两次测量打上 NVTX 标记"
#include <nvtx3/nvToolsExt.h>

  nvtxRangePushA("f32");                       // 从这里开始叫 f32
  float ms_f32 = bench([&](cudaStream_t s) {
    vector_add_f32<<<grid, block, 0, s>>>(d_a, d_b, d_c, n);
  });
  nvtxRangePop();                              // 到这里结束

  // …… 中间的检查与 BF16 数据准备不变 ……

  nvtxRangePushA("bf16");
  float ms_bf16 = bench([&](cudaStream_t s) {
    vector_add_bf16<<<grid, block, 0, s>>>(d_a16, d_b16, d_c16, n);
  });
  nvtxRangePop();
```

PyTorch 里对应的是 `with torch.cuda.nvtx.range("bf16"):`。Python 程序启动慢、预热长，可以只采中间一段：在要看的代码前后各调一次 `torch.cuda.profiler.start()` 和 `stop()`，采集时加 `--capture-range=cudaProfilerApi`。

采集并打印汇总表：

```bash title="用 nsys 采集并按 kernel 汇总"
nsys profile -t cuda,nvtx -o vadd --force-overwrite true ./vector_add

# 每个 kernel 的总时间、次数、平均值
nsys stats --report cuda_gpu_kern_sum vadd.nsys-rep
# 按 NVTX 标记分组
nsys stats --report nvtx_kern_sum vadd.nsys-rep
```

`cuda_gpu_kern_sum` 每行是一个 kernel。这个程序应该有三行：`vector_add_f32` 和 `vector_add_bf16` 各 110 次（10 次 warmup + 100 次计时），`f32_to_bf16` 2 次。读两件事：

1. **谁占的时间多。** 按总时间排序，先看前几行。
2. **平均时间是下界的几倍。** `vector_add_bf16` 假如平均 1.2 ms，是 0.81 ms 的 1.5 倍；`vector_add_f32` 假如平均 1.85 ms，是 1.61 ms 的 1.15 倍。倍数大的那个先查。

### 3. 空隙从哪来

汇总表看不到 kernel 之间的空隙，要在 `nsys-ui` 里打开 `vadd.nsys-rep` 看时间线。两种典型样子：

![两种 nsys 时间线：时间花在 kernel 里面，还是 kernel 之间（示意，非实测）](/img/in-post/kernel-profiling-from-lower-bound-to-ncu-timeline.svg)

**说明**：

- **甲**是上一篇的 `bench`。每次迭代 CPU 都要等 stop event，所以有一小段空隙，但和 1.2 ms 比可以忽略。时间在 kernel 里面，下一步开 ncu。
- **乙**是一串很小的 kernel。CPU 准备一次发射要 30 µs，GPU 5 µs 就做完了，剩下 25 µs 没活干。大模型逐个生成 token 时常是这个样子。

看到乙这样的空隙，按来源处理，都不用 ncu：

| 空隙的来源 | 时间线上的样子 | 怎么办 |
|---|---|---|
| CPU 发射太慢 | CPU 一直在忙，GPU 做完就等 | 把几个小 kernel 合成一个；用 [CUDA graph](# "tip: 把一串 kernel 的发射录下来，之后一次调用就整串重放，省掉逐个发射的 CPU 开销") |
| 程序里有同步 | 空隙前 CPU 停在 `cudaStreamSynchronize` 一类调用上 | 去掉不必要的 `.item()`、`.cpu()`、打印 |
| 分配显存 | 空隙里有 `cudaMalloc` / `cudaFree` | 复用缓冲区 |
| 该并行的没有并行 | 两个 stream 上的 kernel 或拷贝本应重叠，却一个接一个 | 找隐式同步，常见的是用了默认 stream（[上一篇讲过](/cuda-programming-model-and-first-kernel.html#3-默认-stream-与其他-stream-的同步)） |

Table: kernel 之间空隙的来源与处理

### 4. 和 torch.profiler 怎么分工

`torch.profiler` 和 nsys 用的是同一套底层采集接口（CUPTI），也能给出每个 kernel 的时间，并且能对应到 PyTorch 算子和 Python 调用栈（`with_stack=True`），导出的 trace 可以在 Perfetto 里看时间线。它不用另装工具，但 CPU 一侧的开销比 nsys 大，也看不到线程调度、缺页这类系统事件。三个工具从粗到细接着用：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：从粗到细的剖析顺序：torch.profiler 找算子，nsys 看时间线，ncu 看一个 kernel
flowchart TB
    T["<b>torch.profiler</b><br/>• 哪个 PyTorch 算子慢，是哪行 Python 调的"]
    N["<b>nsys</b><br/>• CPU 与 GPU 的时间线<br/>• 还能看到线程调度、CUDA API 调用"]
    Q{"时间在 kernel<br/>之间还是里面？"}
    B["<b>改发射方式</b><br/>• 合并小 kernel、CUDA graph<br/>• 去掉同步"]
    C["<b>ncu</b><br/>• 选平均时间 ÷ 下界最大的那个 kernel"]
    T -->|"怀疑 CPU 或发射有问题"| N --> Q
    Q -->|"之间"| B
    Q -->|"里面"| C
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    classDef c fill:#e8f5e9,stroke:#2e7d32
    class T,N a
    class C b
    class B c
```

## 四、ncu：一个 kernel 的五组数

### 1. 命令行

nsys 说明问题在 `vector_add_bf16` 里面，现在只对它采集：

```bash title="用 ncu 采集一次 vector_add_bf16"
# 跳过前 10 次（warmup），采第 11 次，采全部 section
ncu --set full -k regex:vector_add_bf16 -s 10 -c 1 -o vadd_bf16 ./vector_add

# 打开报告；或者不开界面，直接打印
ncu-ui vadd_bf16.ncu-rep
ncu --import vadd_bf16.ncu-rep --print-details all
```

**说明**：

- **`-k` 选 kernel，`-s` 跳过几次，`-c` 采几次**。`-s` 和 `-c` 只数名字匹配上的发射。
- **`--set full` 很慢**。硬件一次只能采少数几个计数器，ncu 就把同一次发射重放很多遍，每遍开始前恢复显存内容；NVIDIA 文档的例子是 46 遍。
- **ncu 里的时间不要和 `bench` 的直接比**。ncu 默认把 GPU 锁在基频（`--clock-control base`），还会在每遍之间清空缓存。要看真实频率，先用 `nvidia-smi` 锁频，再加 `--clock-control none`。
- **编译时带 `-lineinfo`、不带 `-G`**。前者让计数器对应到源码行，不影响优化；后者关掉优化，测出来的不是要上线的那个 kernel。

常用的另外几种采法：

```bash title="ncu 的几种常用采法"
# 只采几个 section，重放的遍数少得多
ncu --section SpeedOfLight --section MemoryWorkloadAnalysis \
    --section WarpStateStats --section Occupancy --section LaunchStats \
    -k regex:vector_add_bf16 -s 10 -c 1 ./vector_add

# 带上源码，报告里能看到每一行的计数器（编译时要有 -lineinfo）
ncu --set full --import-source yes \
    -k regex:vector_add_bf16 -s 10 -c 1 -o vadd_src ./vector_add

# 按 NVTX 标记选：只采 bf16 这一段里的 kernel
ncu --nvtx --nvtx-include "bf16/" -c 1 -o vadd_nvtx ./vector_add
```

用 `torch.utils.cpp_extension.load` 编译的扩展，`-lineinfo` 通过 `extra_cuda_cflags=["-lineinfo"]` 传进去。

报告分成很多个 section，下面按五个问题读。

### 2. 离屋顶多远：Speed of Light

第一个 section 是 **GPU Speed Of Light Throughput**（下面简称 SOL），给两个百分比：

- **Memory**：显存、L2、L1 几处里最忙的那个，用到了峰值的百分之几。
- **Compute (SM)**：SM 里几种执行单元中最忙的那个，用到了峰值的百分之几。

它们就是 Roofline 上离两条屋顶的距离，把 kernel 分成三类：

| Memory | Compute | 类型 | 含义 |
|---|---|---|---|
| ≥ 80% | 低 | memory-bound | 带宽用满了，只能减少要搬的字节 |
| 低 | ≥ 80% | compute-bound | 算力用满了，只能换算法或换精度 |
| 都 < 80% | | latency-bound | 两种资源都没喂饱，时间花在等上 |

Table: 用 SOL 的两个百分比给 kernel 分类（80% 是经验线，不是硬界限）

BF16 vector add 假如 1.2 ms，Memory 约 67%，Compute 很低，属于第三类：还有余量，继续往下查。

SOL 是整个 kernel 运行期间的平均值。前 80% 时间带宽全满、后 20% 只剩几个 block 在跑，平均出来也是 80% 多一点，真正的问题在尾部，要结合[本章第 6 节](#6-尾部执行单元与源码行)的 waves 看。

这个 section 还带一张 **Roofline 图**，把 kernel 画成一个点。它的横坐标用的是硬件数出来的 FLOPs 和 DRAM 字节，是**实际**算术强度，包含重复读；第二章手算的是按最少字节数得到的理论强度。两者差多少，就是多搬了多少：GEMM 的实际强度远低于理论强度，说明块与块之间复用不够。

### 3. 搬了多少、一次搬多少：Memory Workload Analysis

**1、总字节数对不对。** 看 DRAM 读写的总字节，和第二章算的最少字节数比。BF16 vector add 应当是读 1 GiB、写 512 MiB。多出很多，说明有数据被重复读。

旁边的 **L2 hit rate**（读请求在 L2 里找到数据的比例）要按 kernel 的类型看。vector add 这样每个字节只用一次的 kernel，命中率本来就该低，偏高反而说明有重复读被 L2 挡住了；GEMM 的很多 block 读同一批行和列，命中率应该高，偏低说明复用没做好。

**2、一条读指令搬多少。** 显存和缓存之间以 32 字节的 **sector** 为单位搬数据。一个 warp 的一条读指令算一个请求，**Sectors/Req** 是平均每个请求要几个 sector。32 个线程的地址连续时，它等于总字节数除以 32：

| 每线程读 | 一个 warp 的一条读 | 地址连续时的 Sectors/Req |
|---|---:|---:|
| 2 字节（一个 BF16） | 64 B | 2 |
| 4 字节（一个 FP32） | 128 B | 4 |
| 16 字节（8 个 BF16） | 512 B | 16 |

Table: 每线程读多少字节与 Sectors/Req

这个数要和同一行的值比，有两种读法：

- **比表里大**：地址没有连成片。例如每线程读 4 字节却测到 32，说明每个线程各占一个 sector，搬 32 字节只用 4 字节。
- **等于表里的值但本身很小**：地址是连续的，只是每条指令搬得少。BF16 vector add 会是 2，就是这种。

**3、有没有意外的流量。** local memory 的读写应当是 0，不是 0 说明寄存器不够，变量溢出到了显存。用 shared memory 的 kernel 还要看 bank conflict，[《按行归约（上）——共享内存与 reduction》](/row-wise-reduction-shared-memory.html)会讲。

### 4. warp 在等什么：Warp State Statistics

每个 SM 有 4 个 warp 调度器，每个周期各挑一个就绪的 warp 发一条指令。不能发的 warp 处于某种 **stall**。看一个缩小的例子：

![4 个 warp 逐周期的状态：发射、等数据、就绪但没被选中](/img/in-post/kernel-profiling-from-lower-bound-to-ncu-stall-cycles.svg)

ncu 统计的是：平均每发一条指令，一个 warp 在每种状态上花了多少周期。常见的几种：

| stall | warp 在等什么 | 占比高通常说明 |
|---|---|---|
| long scoreboard | 全局或 local 内存的数据 | 在等显存；是不是问题要看 SOL |
| short scoreboard | shared memory 或特殊函数（exp 等）的结果 | shared memory 访问太多，或 exp 一类太密 |
| LG throttle | 全局访存指令的队列有空位 | 访存指令太多、每条搬得太少 |
| MIO throttle | shared memory、特殊函数指令的队列有空位 | 这类指令太密 |
| barrier | 同一个 block 的其他 warp 到达 `__syncthreads()` | 同步太频繁，或 block 内快慢不均 |
| math pipe throttle | 算术单元有空 | 算力接近用满 |
| no instructions | 下一条指令从指令缓存取来 | kernel 太长，循环展开过头 |
| dispatch stall | 调度器选中了却没发出去，等派发器放行 | 少见 |
| wait | 上一条算术指令出结果（固定几个周期） | 指令一条依赖一条 |
| not selected | 不等什么：已就绪，这一拍调度器选了别的 warp | 好事，就绪的 warp 有富余 |

Table: 常见的 stall 原因

**stall 只说明 warp 在等，不说明等得对不对。** 带宽已经满了的 kernel，warp 当然都在等显存，long scoreboard 高是正常的；带宽只用了一半，同样高的 long scoreboard 才是问题。NVIDIA 的文档也写着：只有调度器没能每个周期都发出指令时，才需要看 stall 的原因（[Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)）。

> [!NOTE] Warp Cycles Per Issued Instruction 怎么读
> 这是本 section 的汇总数：同一个 warp 连续两条指令之间平均隔多少周期。调度器每个周期只能发一条，要让它不空转，手里的 warp 数就不能少于这个数。A100 每个调度器最多管 16 个 warp，所以这个数如果是 40，即使驻满 warp，调度器也有一多半的周期没有指令可发。上图的例子里每个 warp 每 9 个周期发一条，而调度器只有 4 个 warp，所以 9 个周期里有 5 个空着。

### 5. 有多少 warp 在：Occupancy

**1、最多能有多少（theoretical occupancy）。** 一个 SM 能同时放几个 block，由四个上限里最小的决定：

$$
\text{blocks/SM} = \min\left( \left\lfloor \frac{65536}{R \cdot T} \right\rfloor,\ \left\lfloor \frac{164\ \text{KB}}{S + 1\ \text{KB}} \right\rfloor,\ \left\lfloor \frac{2048}{T} \right\rfloor,\ 32 \right)
$$

- $$T$$ 是一个 block 的线程数。
- $$R$$ 是每线程占的寄存器数。硬件按 warp 分配，每次给 256 个，折到每线程就是取整到 8 的倍数：编译器报告 10 个，一个 warp 要 320 个，实际给 512 个，折合每线程 16 个。
- $$S$$ 是每个 block 用的 shared memory，另有 1 KB 由系统占用。
- 32 是 A100 一个 SM 最多放的 block 数。

三种配置各代入一遍：

| 配置 | 寄存器 | shared memory | 线程数 | 能放几个 block | occupancy |
|---|---:|---:|---:|---|---:|
| BF16 vector add：256 线程、10 个寄存器、不用 shared | 65536 ÷ (16 × 256) = 16 | 不限 | 2048 ÷ 256 = 8 | **8**（线程数） | 64 warp，100% |
| 128 线程、32 个寄存器、48 KB shared | 65536 ÷ (32 × 128) = 16 | 164 ÷ 49 → 3 | 2048 ÷ 128 = 16 | **3**（shared） | 12 warp，19% |
| 256 线程、128 个寄存器、32 KB shared | 65536 ÷ (128 × 256) = 2 | 164 ÷ 33 → 4 | 8 | **2**（寄存器） | 16 warp，25% |

Table: 三种配置的 theoretical occupancy（A100）

ncu 的 Occupancy section 会直接列出每个上限的值，不用手算，看哪个最小就行。

**2、实际有多少（achieved occupancy）。** 运行期间平均驻留的 warp 数。它一定不高于前者；低很多时，原因多半是 block 太少，或者尾部拖得长。

### 6. 尾部、执行单元与源码行

剩下三处，前面几组数解释不了时再看。

**1、尾部：Launch Statistics 里的 waves。** 一波（wave）是所有 SM 同时放满的 block 数。A100 上每个 SM 放 8 个 block 时，一波是 108 × 8 = 864 个，waves = grid ÷ 864：

![waves 为 0.4、1.2、9.5 时，block 位置被占用的比例随时间变化（示意）](/img/in-post/kernel-profiling-from-lower-bound-to-ncu-waves.svg)

waves 小于 1，位置从头到尾空着一部分；刚过 1，尾巴占近一半时间；远大于 1，尾巴可以忽略。BF16 vector add 有 1,048,576 个 block，waves ≈ 1214，没有这个问题。

**2、执行单元：Compute Workload Analysis。** 列出各种单元各忙了百分之几。只有 compute-bound 的 kernel 需要看：

| 报告里的名字 | 做什么 |
|---|---|
| FMA | 浮点加、乘、乘加，整数乘加 |
| ALU | 位运算、逻辑，乘法以外的整数运算 |
| Tensor | 矩阵乘加指令 |
| LSU | 发出访存指令 |
| XU | sin、rsqrt 等特殊函数，整数与浮点互转 |

Table: Compute Workload Analysis 里的主要执行单元

对矩阵乘和 attention，最重要的是 Tensor 这一行，cuBLAS 在大矩阵上通常有 70–90%。Tensor 不忙而 FMA、ALU 忙，说明时间花在了算地址、整理数据上；XU 忙，多半是特殊函数或类型转换太多。单元的划分见 [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) 的「Pipelines」一节。

**3、源码行：Source 页。** 采集时加 `--import-source yes`，`ncu-ui` 会把 stall 采样对应到源码和 SASS 的每一行。注意 stall 记在**等数据的那条指令**上，不在发出读的那条上：vector add 的 long scoreboard 会记在 `HFMA2`（加法）那一行，真正要改的是它前面的两条 `LDG`。这一页也按行给出多搬的 sector 数（列名里带 Excessive），能直接看出是哪一条读的地址没有连成片。

## 五、从数字到改法

### 1. 决策树

把上一章的几组数按顺序连起来：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：读 ncu 报告的决策树：先用 SOL 分类，再看 occupancy，最后才看 stall
flowchart TB
    S{"<b>SOL</b><br/>Memory 或 Compute ≥ 80%？"}
    M["<b>memory-bound：减少字节</b><br/>• 合并 kernel，中间结果不落显存<br/>• 用更小的数据类型存<br/>• 去掉重复读"]
    C["<b>compute-bound：看执行单元</b><br/>• Tensor Core 忙：换算法或精度<br/>• Tensor Core 不忙：先把它用上"]
    O{"<b>occupancy</b><br/>够不够？"}
    L["<b>找最紧的上限</b><br/>• 寄存器：减少同时活着的变量<br/>• shared memory：每个 block 少用一点<br/>• block 太少：切得更细"]
    T["<b>看主要的 stall</b><br/>• long scoreboard：每条读多搬，多发几条独立的读<br/>• short scoreboard、MIO：少访问 shared memory<br/>• barrier：减少同步<br/>• wait：打断指令之间的依赖"]
    S -->|"Memory"| M
    S -->|"Compute"| C
    S -->|"都不到"| O
    O -->|"低"| L
    O -->|"够，或者提不上去"| T
    classDef q fill:#e3f2fd,stroke:#1565c0
    classDef a fill:#e8f5e9,stroke:#2e7d32
    class S,O q
    class M,C,L,T a
```

先看 SOL，是因为三类的改法不通用：带宽已满时提高 occupancy 没有用，两边都没满时减少字节也治不了根。stall 放在最后，因为它单独看不出好坏。

### 2. 回答核心问题：occupancy 25%、long scoreboard 60%

occupancy 25% 是每个 SM 平均只有 16 个 warp，每个调度器 4 个；long scoreboard 占 60% 是大部分等待都在等显存。很容易得出「warp 太少，要提高 occupancy」，但还差两个条件。按决策树走：

#### 2.1 第一步：看 SOL，排除已经到头

SOL Memory 如果已经在 80% 以上，这个 kernel 就是 memory-bound，25% 和 60% 都是结果：带宽满了，warp 当然在等。这时只有减少字节有用。

SOL Memory 只有 30–40%，才说明等待没有被盖住，继续第二步。

#### 2.2 第二步：找 occupancy 低的原因

看是哪个上限最紧：

| 最紧的是 | 怎么改 | 代价 |
|---|---|---|
| 寄存器 | 减少每个线程同时处理的数据；或让编译器少用：`__launch_bounds__(每 block 线程数, 每 SM 至少几个 block)` 按目标驻留数算上限，编译选项 `-maxrregcount` 直接给上限 | 压过头会溢出到显存，改完要确认 local memory 流量还是 0 |
| shared memory | 每个 block 少用一点 | 每块数据变小，重复读可能变多 |
| block 太少（waves < 1，或 achieved 远低于 theoretical） | 把工作切得更细，让 block 变多。矩阵乘输出很小时，可以把求和的那一维也切开，各算一段再加起来（split-K） | 切得太细，每个 block 的固定开销变大 |

Table: occupancy 低的三种原因与改法

有的 kernel 是故意的。大块的矩阵乘让每个线程用 128 个以上的寄存器来少读内存，theoretical occupancy 本来就只有 25%。这时 occupancy 提不上去，直接到第三步。寄存器用到 255 个时 theoretical occupancy 只有 12.5%，照样能跑得快，靠的就是第三步。

#### 2.3 第三步：让每个 warp 多发几条独立的读

warp 数不够，可以让每个 warp 手里在飞的读更多。上一篇算过 vector add，那里三分之一流量是写；这里按只读不写的 kernel 算，喂满标称带宽要 13.1 字节/周期 × 850 周期 ≈ 11.2 KB：

![occupancy 25% 时，每个 warp 同时发几条读决定带宽够不够](/img/in-post/kernel-profiling-from-lower-bound-to-ncu-inflight-ilp.svg)

16 个 warp 各有一条 512 字节的读在飞，合计 8 KB，最多喂到 73%。同样 16 个 warp，每个先连发 4 条互不依赖的读再用数据，合计 32 KB，就有近 3 倍余量。这叫提高**指令级并行**（Instruction-Level Parallelism，ILP）。对 vector add 这类只搬数据的 kernel，写法有两种：

- **把读集中到前面**：循环里「读一个、用一个」改成「先读 4 个，再依次用」。循环次数在编译时已知、指针又加了 `__restrict__` 时，编译器展开后会自己这样排；次数要到运行时才知道，就得自己写成先读后用，[下一篇](/memory-coalescing-and-elementwise-kernels.html#4-每个-warp-多发几条读)有编译结果。
- **每条读多搬一些**：每个线程一次取 16 字节，而不是 2 或 4 字节。

计算量大的 kernel 还有第三种办法：**边算边搬**。算这一块数据的同时，让硬件把下一块从显存搬进 shared memory，等待就藏在计算后面。Ampere 用 `cp.async` 指令，Hopper 用专门的硬件 TMA，[《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html)和[《Tensor Core GEMM（下）——Hopper 与 CUTLASS》](/tensor-core-gemm-hopper-and-cutlass.html)会写。

#### 2.4 第四步：改完重新测

目标不是把 long scoreboard 降到零，memory-bound 的 kernel 永远在等显存。目标是 SOL 的某一项升到 80% 以上；到了就停，没到就从第一步再走一遍。

**结论**：先看 SOL，已经到头就只能减字节；没到头，再查 occupancy 是被寄存器、shared memory 还是 block 数限制住的，能提就提；提不上去或本来就该低，就让每个 warp 多发几条独立的读。每次只改一处，改完再测。

### 3. 用回 BF16 vector add

现在把两个版本的报告并排放。FP32 和 BF16 只差每线程读 4 字节还是 2 字节：

| 指标 | FP32 版 | BF16 版 | 怎么来的 |
|---|---:|---:|---|
| SOL Memory | 约 87%（假如 1.85 ms） | 约 67%（假如 1.2 ms） | 下界 ÷ 假如测到的时间 |
| DRAM 读 / 写 | 2 GiB / 1 GiB | 1 GiB / 512 MiB | 推算 |
| Sectors/Req | 4 | 2 | 推算 |
| theoretical occupancy | 100% | 100% | 推算 |
| waves | 1214 | 1214 | 推算 |
| 主要的 stall | long scoreboard | long scoreboard | 推断 |
| 在飞的读最多 | 16 KB，2.2 倍 | 8 KB，1.1 倍 | 上一篇第六章 |

Table: 两个 vector add 的 ncu 报告应有的样子（A100，推算与假设，非实测）

按决策树走一遍 BF16 版：

1. SOL Memory 67%，没到头。
2. occupancy 已经是 100%，没有可提的；waves 上千，没有尾部问题；DRAM 字节数正好是最少的，没有重复读。
3. 主要的 stall 是 long scoreboard，而 Sectors/Req 是 2，每条读只搬 64 字节。

warp 已经放满、地址也连续，剩下的只有**每条读搬得太少**。改法是让每个线程一次读 8 个 BF16。改完应当看到：Sectors/Req 从 2 变成 16，DRAM 字节数不变，SOL Memory 升到 80% 以上。三条里有一条不符，就说明诊断错了，要重新查。

怎么写这个版本、为什么 16 字节要对齐、剩下的尾巴怎么办，是[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)的内容。

## 六、本文小结

### 1. 要点回顾

- profiler 的数字要和理论下界比才有意义。同样 1.6 TB/s，对 vector add 是到头了，对矩阵乘是反复读。
- 先 nsys 后 ncu：nsys 看整个程序的时间线，确认时间在 kernel 里面；ncu 重放一个 kernel，读硬件计数器。
- kernel 之间的空隙来自 CPU 发射慢、同步、分配显存，改 kernel 解决不了。
- 读 ncu 报告的顺序是 SOL → occupancy → stall。stall 单独看不出好坏，SOL 高时等显存是正常的。
- occupancy 由寄存器、shared memory、线程数、block 数里最紧的一个决定；提不上去时，让每个 warp 多发几条独立的读。
- BF16 vector add：occupancy 已满、地址连续、字节数最少，带宽却没满，剩下的原因是每条读只搬 64 字节，要向量化。

### 2. 速查表

| 想知道 | section | 看哪个数 | BF16 vector add 应有的值（推算） |
|---|---|---|---|
| 离屋顶多远 | GPU Speed Of Light Throughput | Memory、Compute (SM) | Memory 约 60–80% |
| 有没有重复读 | Memory Workload Analysis | DRAM 读写总字节 | 读 1 GiB、写 512 MiB |
| 每条读搬多少 | ^^ | Sectors/Req | 2 |
| 寄存器有没有溢出 | ^^ | local memory 读写 | 0 |
| warp 在等什么 | Warp State Statistics | 占比最高的 stall | long scoreboard |
| 有多少 warp 在 | Occupancy | theoretical、achieved、各上限 | theoretical 100% |
| 有没有尾部 | Launch Statistics | waves | 约 1214 |
| 哪个单元忙 | Compute Workload Analysis | 各单元占比 | 都不高 |
| 是哪一行 | Source Counters | stall 采样 | 加法那一行 |

Table: ncu 报告速查

写脚本自动比较时，不用采整份报告，用 `ncu --metrics 名字1,名字2` 只取几个数。上面几项对应的原始指标名：

| 看什么 | 原始指标 |
|---|---|
| SOL Memory | `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed` |
| SOL Compute (SM) | `sm__throughput.avg.pct_of_peak_sustained_elapsed` |
| Sectors/Req（全局读） | `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` ÷ `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` |
| achieved occupancy | `sm__warps_active.avg.pct_of_peak_sustained_active` |
| Tensor Core 利用率 | `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active` |

Table: 速查表各项对应的 ncu 原始指标名

不同代 GPU、不同版本 ncu 的指标名不完全一样。写进脚本之前，先用 `ncu --query-metrics` 列出当前这张卡支持的指标，核对名字；名字不存在时 ncu 会报 n/a。

## 七、自测

1. 一个 kernel 读 256 MiB、写 256 MiB，测到 0.3 ms（A100，2.0 TB/s）。它是标称带宽的百分之几？还值得优化吗？

   <details markdown="1"><summary>答案</summary>

   512 MiB ÷ 2.0 TB/s ≈ 0.27 ms，0.27 ÷ 0.3 ≈ 89%，已经在可达屋顶附近。只靠改访存方式没有多少余地，要再快就得减少字节。

   </details>

2. nsys 时间线上，每个 kernel 4 µs，相邻两个之间空 20 µs，CPU 一直在忙。该开 ncu 吗？

   <details markdown="1"><summary>答案</summary>

   不该。GPU 有 20 ÷ 24 ≈ 83% 的时间空着，瓶颈是 CPU 发射。把小 kernel 合并，或用 CUDA graph 一次发射一串。

   </details>

3. 两份报告的 long scoreboard 都是 65%，一份 SOL Memory 85%，一份 35%。哪份有问题？

   <details markdown="1"><summary>答案</summary>

   第二份。第一份带宽已经用满，warp 等显存是正常的；第二份显存不忙，warp 却都在等，说明在飞的读太少。

   </details>

4. block 有 256 个线程，编译器报告每线程 33 个寄存器，不用 shared memory。A100 上 theoretical occupancy 是多少？

   <details markdown="1"><summary>答案</summary>

   一个 warp 要 33 × 32 = 1056 个，按 256 取整是 1280 个，折合每线程 40 个。65536 ÷ (40 × 256) = 6.4，取 6 个 block，即 48 个 warp，**75%**。如果是 32 个寄存器，正好放 8 个 block，100%；多用 1 个寄存器就少了四分之一。

   </details>

5. 每个线程读一个 FP32，测到 Sectors/Req 是 32。说明什么？

   <details markdown="1"><summary>答案</summary>

   地址连续时应该是 4。32 说明 32 个线程各落在不同的 sector 上，每搬 32 字节只用 4 字节，显存流量是需要的 8 倍。常见原因是按列访问按行存的矩阵。

   </details>

6. grid 有 950 个 block，每个 SM 能放 8 个，共 108 个 SM。waves 是多少？block 都一样长时，平均 occupancy 大约是多少？

   <details markdown="1"><summary>答案</summary>

   950 ÷ 864 ≈ 1.1。第一波放满，第二波只有 86 个 block，占 10% 的位置，两波时间一样长，平均约 (100% + 10%) ÷ 2 = 55%。把 block 切小，让 waves 变成几十，尾巴就不明显了。

   </details>

[^q0]: 先看 SOL。Memory 已经在 80% 以上，说明带宽用满了，25% 和 60% 都是正常结果，只能减少字节。Memory 只有 30–40%，再查 occupancy 被什么限制：寄存器、shared memory 还是 block 太少，分别是减少每线程的数据量、每个 block 少用 shared memory、切得更细。提不上去或本来就设计成这样（大块矩阵乘），就让每个 warp 多发几条互不依赖的读，或每条读多搬几倍字节。改一处测一次。详见[第五章](#五从数字到改法)。
