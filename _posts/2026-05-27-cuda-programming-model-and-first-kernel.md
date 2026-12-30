---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（02）：CUDA 编程模型与第一个 kernel"
subtitle: "The CUDA Programming Model and Your First Kernel, Measured"
tags: [CUDA, Triton, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-30
---

[《GPU 为什么这样设计——硬件结构与 Roofline》](/gpu-architecture-and-roofline.html)建立了本系列的分析框架，用到的结论可以压缩成三个数字。GPU 的基本执行单位是 **warp**：32 个线程共用一个指令流，一条指令同时作用在 32 个数据上。以 A100 SXM 80GB 为默认分析对象（标称值）：HBM2e 带宽约 **2.0 TB/s**，BF16 Tensor Core 算力 312 TFLOPS，两者相除得到 Roofline 的拐点（ridge point）：

$$
\text{ridge} = \frac{312 \times 10^{12}\ \text{FLOP/s}}{2.0 \times 10^{12}\ \text{byte/s}} \approx 156\ \text{FLOP/byte}
$$

算术强度低于 156 FLOP/byte 的计算，时间下界由字节数决定：$$T \ge \text{bytes} / (2.0\ \text{TB/s})$$；高于它的，由 FLOPs 决定。一个 BF16 的 elementwise 加法 $$y = x + b$$，每元素读 4 字节、写 2 字节、做 1 次 FLOP，算术强度 $$1/6 \approx 0.17$$，距拐点差三个数量级，是彻底的 memory-bound——它的时间只由要搬多少字节决定。

这一篇写这个 kernel。[《GPU 为什么这样设计》](/gpu-architecture-and-roofline.html)从硬件一侧讲了 SM、warp 和 block，并在[「硬件层级与编程模型名字的对应」一节](/gpu-architecture-and-roofline.html#3-硬件层级与编程模型名字的对应)给出了硬件层级与 grid / block / thread 的对应图；本篇从这些名字出发，把 CUDA 编程模型讲清楚：代码在哪里运行、线程如何组织和编号、内存在哪里、什么时候真正开始执行、错误什么时候报出来、编译器把源码变成了什么。这些是后面八篇每一段代码都依赖的基础。然后回答总纲提出的核心问题：

> **vector add 的 kernel 只有五行，它跑出了理论带宽的多少？[^q0] 没跑满的部分去了哪里？[^q1]**

## 一、总览

本篇先回答 CUDA 编程模型的六个问题：代码在哪里运行（第二章），线程怎样组织和编号（第三章），数据放在哪里、怎么搬（第四章），kernel 什么时候真正开始执行（第五章），错误什么时候报出来（第六章），编译器把源码变成了什么（第七章）。第八章回到硬件，看一个 warp 怎样执行这些线程的指令。第九章讲写错了怎样找：越界、漏了同步、卡住，各用什么工具。第十章用前面的全部知识测第一个 kernel，回答五行 vector add 跑出了理论带宽的多少。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先回答编程模型的六个问题，再看 warp 怎样执行、写错了怎样找，最后测第一个 kernel
flowchart TB
    subgraph PM["编程模型的六个问题（第二到七章）"]
        direction TB
        C2["<b>host、device 与 kernel（第二章）</b><br/>• 两个处理器、两个地址空间<br/>• 三个函数限定符<br/>• 发射一个 kernel"]
        C3["<b>线程层级（第三章）</b><br/>• grid、block、thread 与内建变量<br/>• 边界检查为什么不可省<br/>• block 与 grid 大小怎么选<br/>• block 如何切成 warp"]
        C4["<b>设备内存与数据搬运（第四章）</b><br/>• cudaMalloc、cudaMemcpy、cudaFree<br/>• PyTorch 为什么不直接用它们"]
        C5["<b>stream、event 与异步语义（第五章）</b><br/>• kernel launch 立即返回<br/>• stream 内有序，stream 间可并发<br/>• 默认 stream 与其他 stream 互相同步<br/>• event 计时与依赖"]
        C6["<b>错误处理（第六章）</b><br/>• 同步错误与异步错误<br/>• 错误是粘性的，只能重启进程<br/>• CUDA_CHECK 宏"]
        C7["<b>编译：nvcc 做了什么（第七章）</b><br/>• host、device 分离编译<br/>• -gencode 与 fatbin<br/>• compute_XX 与 sm_XX，前向兼容"]
        C2 -->|"kernel 只写一个线程，线程怎样编号"| C3
        C3 -->|"线程读写的数据放在哪"| C4
        C4 -->|"拷贝和发射什么时候真正执行"| C5
        C5 -->|"执行是异步的，出错什么时候知道"| C6
        C6 -->|"no kernel image 这类错误要看编译产物"| C7
    end
    C8["<b>warp 的执行方式（第八章）</b><br/>• 一条指令、32 个线程、一个 mask<br/>• 分支发散的代价<br/>• 独立线程调度与部分 warp"]
    C9["<b>调试 kernel（第九章）</b><br/>• 从现象到工具：报错、结果不对、卡住<br/>• compute-sanitizer：越界与漏了同步<br/>• cuda-gdb：停在某个线程上，单步以 warp 为单位<br/>• 重现不了时留 GPU core dump"]
    C10["<b>第一个 kernel 的测量（第十章）</b><br/>• 先算理论：3 GiB 至少 1.6 ms<br/>• L2 flush、event 计时与 bench 脚手架<br/>• 估计落在 80–90%，差距的来源"]
    C7 -->|"SASS 指令由 warp 发射执行"| C8
    C8 -->|"知道线程怎样执行，写错了怎样找"| C9
    C9 -->|"能确认写对，再测快不快"| C10
    classDef pm fill:#e3f2fd,stroke:#1565c0
    classDef ex fill:#fff3e0,stroke:#b45309
    classDef ms fill:#e8f5e9,stroke:#2e7d32
    class C2,C3,C4,C5,C6,C7 pm
    class C8,C9 ex
    class C10 ms
```

**说明**：

- **host、device 与 kernel**：CPU 和 GPU 各有地址空间，数据要显式拷贝；`__global__` 函数只写一个线程做什么，CPU 用 `<<<…>>>` 发射（[第二章](#二hostdevice-与-kernel)）。
- **线程层级**：一次 launch 是一个 grid，block 整块落到一个 SM；grid 向上取整所以要边界检查，block 线性化后每 32 个线程切成一个 warp（[第三章](#三线程层级gridblockthread)）。
- **设备内存与数据搬运**：显存的分配、拷贝、释放三个调用，以及 PyTorch 为什么用 Caching Allocator 代替它们（[第四章](#四设备内存与数据搬运)）。
- **stream、event 与异步语义**：launch 只是把命令放进 stream；不指定 stream 的工作进入默认 stream，它和其他阻塞式 stream 互相等待；计时要用 event 记下的 GPU 时间戳（[第五章](#五streamevent-与异步语义)）。
- **错误处理**：越界这类异步错误要到下一个同步点才报出，而且是粘性的；每个调用包一层检查（[第六章](#六错误处理)）。
- **编译**：nvcc 把 device 代码编成 PTX 和 SASS 打包进 fatbin，运行时 driver 挑匹配的 SASS 或 JIT 编译 PTX（[第七章](#七编译nvcc-做了什么)）。
- **warp 的执行方式**：每条指令带一个 active mask，warp 内分支两路都走；Volta 之后不能假定 lockstep（[第八章](#八warp-的执行方式)）。
- **调试 kernel**：越界和漏了同步大多不会当场报错，用 `compute-sanitizer` 找到线程和行号；要看中间值，用 `cuda-gdb` 停在某个线程上（[第九章](#九调试-kernel)）。
- **第一个 kernel 的测量**：vector add 时间只由字节数决定，先算下界，再用 L2 flush、warmup、多次取中位数测出等效带宽，解释为什么跑不满（[第十章](#十第一个-kernel-的测量)）。

一个 vector add 从源码到跑完，要经过编译、分配、发射、执行、同步五步。下图按这条路径画出本篇讲的每个机制，并标出它在哪一章展开：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：一个 kernel 从源码到跑完：nvcc 编译、CPU 发射进 stream、block 落到 SM、warp 带 mask 执行、在同步点取回结果与错误
flowchart TB
    classDef h fill:#fef3c7,stroke:#b45309
    classDef d fill:#dbeafe,stroke:#1d4ed8
    classDef bot fill:#fee2e2,stroke:#b91c1c
    SRC["<b>.cu 源码</b><br/>__global__ kernel 只写一个线程做什么（第二章）"]:::h
    SRC --> NVCC["<b>nvcc 分离编译</b><br/>• host 代码交给宿主编译器<br/>• device 代码 → PTX → SASS，打包成 fatbin（第七章）"]:::h
    NVCC --> HOST["<b>CPU 上的 host 程序</b><br/>控制流始终在这里（第二章）"]:::h
    HOST -->|"cudaMalloc / cudaMemcpy（第四章）"| HBM
    HOST -->|"kernel#lt;#lt;#lt;grid, block, 0, stream#gt;#gt;#gt;<br/>几微秒后立即返回（第五章）"| STREAM["<b>stream：GPU 上的有序队列</b><br/>memset、kernel、event 按提交顺序执行（第五章）"]:::d
    STREAM --> GRID["<b>grid → block → thread</b><br/>每个 block 整块落到一个 SM，不迁移（第三章）"]:::d
    NVCC -.->|"加载时 driver 挑匹配的 SASS<br/>没有就 JIT 编译 PTX（第七章）"| GRID
    GRID --> WARP["<b>warp：32 个连续编号的线程</b><br/>• 一条指令 + 一个 active mask<br/>• warp 内分支两路都走（第八章）"]:::d
    WARP <-->|"每线程读 8 字节、写 4 字节"| HBM["<b>HBM 显存：标称 2.0 TB/s</b><br/>vector add 的瓶颈：3 GiB 至少 1.6 ms（第十章）"]:::bot
    STREAM -.->|"event 记下 GPU 时间戳"| SYNC["<b>同步点</b><br/>• cudaEventSynchronize、cudaMemcpy 等<br/>• 异步错误在这里才报出（第五、六章）"]:::h
    SYNC -.->|"CPU 拿到时间、结果或错误码"| HOST
```

- **.cu 源码**：kernel 里没有循环，循环体拿出来、循环变量换成线程编号（[「三个函数限定符」一节](#2-三个函数限定符)）。
- **nvcc 分离编译**：同一个文件拆成两路，device 一路先出 PTX（虚拟指令集）再出 SASS（某一代 GPU 的机器码），两者都可以嵌进 fatbin（[第七章](#七编译nvcc-做了什么)）。
- **CPU 上的 host 程序**：分配显存、拷贝、发射、等待都由 CPU 发起；host 指针和 device 指针分属两个地址空间（[第二章](#二hostdevice-与-kernel)、[第四章](#四设备内存与数据搬运)）。
- **stream**：launch 只是把命令放进队列；同一 stream 内有序，不同 stream 之间可以并发（[第五章](#五streamevent-与异步语义)）。
- **grid → block → thread**：grid 大小向上取整，所以要边界检查；block 取 32 的倍数，常用 256（[第三章](#三线程层级gridblockthread)）。
- **加载时的选择**：有匹配的 SASS 直接加载，没有就 JIT 编译 PTX，两样都没有报 `cudaErrorNoKernelImageForDevice`（[「`compute_XX` 与 `sm_XX` 的区别，以及前向兼容」一节](#3-compute_xx-与-sm_xx-的区别以及前向兼容)）。
- **warp**：block 线性化后每 32 个线程一组，`x` 变化最快；分支只在 warp 内部发散才有代价（[「block 在硬件上如何切成 warp」一节](#5-block-在硬件上如何切成-warp)、[第八章](#八warp-的执行方式)）。
- **HBM**：vector add 的算术强度约 0.08 FLOP/byte，时间只由字节数决定；等效带宽估计是标称值的 80–90%，差距的四个来源见[「结果应该落在哪里，为什么跑不满」一节](#5-结果应该落在哪里为什么跑不满)。
- **同步点**：event 给 GPU 侧时间戳，计时靠它；越界这类异步错误要到下一个同步点才报出，而且是粘性的（[第五章](#五streamevent-与异步语义)、[第六章](#六错误处理)）。

图里的几样东西分属不同的存储和寿命，读代码时容易混：

| 对象 | 谁创建、何时 | 存在哪里 | 活多久 | 谁能看见 |
|---|---|---|---|---|
| host 数组 `h_a` | host 代码分配 | host 内存 | 到 host 释放 | 只有 CPU 能解引用 |
| device 数组 `d_a` | `cudaMalloc`（PyTorch 里由 Caching Allocator 切出） | HBM | 到 `cudaFree`（或还回缓存池） | 所有 kernel 的所有线程；CPU 只持有地址 |
| 内建变量 `threadIdx` / `blockIdx` / `blockDim` / `gridDim` | 硬件在 launch 时按 grid、block 形状初始化 | 每线程只读的特殊寄存器（PTX 的 `%tid`、`%ctaid`、`%ntid`、`%nctaid`） | 线程的整个生命期 | 本线程 |
| 线程局部变量（如 `i`） | 线程执行到时 | 寄存器，不够时溢出到 local memory | 到线程结束 | 只有本线程 |
| launch 请求 | CPU 执行 `<<<…>>>` 时 | stream 的命令队列 | 到 GPU 取走执行 | — |
| fatbin（SASS + PTX） | nvcc 编译时 | 嵌在可执行文件 / `.so` 里 | 随二进制文件 | driver 加载时从中挑选 |
| JIT 出的 SASS | driver 首次加载、没有匹配 SASS 时 | 磁盘上的 compute cache（Linux 默认 `~/.nv/ComputeCache`） | 跨进程复用，driver 升级后作废 | 同一用户之后的进程 |
| event 时间戳 | GPU 执行到 `cudaEventRecord` 的位置时 | event 对象里 | 到 `cudaEventDestroy` | CPU 用 `cudaEventElapsedTime` 读差值 |
| 粘性错误状态 | kernel 执行中出错时 | CUDA 上下文 | 到进程结束 | 之后的每一次 CUDA 调用 |

Table: CUDA 程序里几类对象的创建时机、存放位置、寿命与可见范围

### 1. 测量方法与性能数字的约定

回答这个问题需要一套可靠的测量方法。本篇结束时会留下一个 benchmark 脚手架——事件计时、warmup、多次迭代取中位数、L2 flush——它会一直用到[《剖析、测试与贡献——把 kernel 做成产品》](/kernel-profiling-testing-and-contribution.html)。

依照系列惯例，本文的所有性能数字要么是可推导的理论下界，要么用"通常能达到"的区间给出；本文没有 GPU 实测值，读者自己跑出的数字应当落在给出的区间里。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | host、device 与 kernel | 两个处理器、两个地址空间<br/>三个函数限定符<br/>发射一个 kernel |
| 三 | 线程层级：grid、block、thread | 三层结构与内建变量<br/>边界检查为什么不可省<br/>block 与 grid 大小怎么选<br/>block 如何切成 warp |
| 四 | 设备内存与数据搬运 | cudaMalloc / cudaMemcpy / cudaFree，以及 PyTorch 为什么不直接用它们 |
| 五 | stream、event 与异步语义 | kernel launch 是异步的<br/>stream<br/>默认 stream 与其他 stream 的同步<br/>event 的计时与依赖<br/>cudaDeviceSynchronize 的代价 |
| 六 | 错误处理 | 同步错误与异步错误<br/>一个 `CUDA_CHECK` 宏 |
| 七 | 编译：nvcc 做了什么 | host/device 分离编译<br/>-arch / -gencode 与 fatbin<br/>`compute_XX` 与 `sm_XX`<br/>两个必备的编译选项 |
| 八 | warp 的执行方式 | 一条指令一个 mask<br/>分支发散的代价<br/>独立线程调度<br/>active mask 与部分 warp |
| 九 | 调试 kernel | 从现象到工具<br/>`printf` 与 `assert`<br/>compute-sanitizer：越界与漏了同步<br/>cuda-gdb：焦点、单步、异常<br/>attach 与 GPU core dump |
| 十 | 第一个 kernel 的测量 | 先算理论<br/>L2 flush 为什么必要<br/>完整 C++ 程序与 bench 脚手架<br/>PyTorch 侧等价脚手架<br/>结果应该落在哪里 |
| 十一 | 本文小结 | 要点回顾与速查表 |
| 十二 | 自测 | 9 道题 |

Table: 本文的章节安排

## 二、host、device 与 kernel

### 1. 两个处理器、两个地址空间

一个 CUDA 程序同时运行在两个处理器上。**host** 是 CPU 和它的内存；**device** 是 GPU 和它的显存（[HBM](# "tip: High Bandwidth Memory，高带宽内存；A100 SXM 80GB 用的是 HBM2e")）。两边有各自独立的地址空间：host 上的指针不能在 GPU 上解引用，反之亦然。数据要从一边到另一边，必须显式拷贝（[统一内存](# "tip: Unified Memory，cudaMallocManaged 分配的内存 host 和 device 都能用同一个指针访问，由 driver 按页在两边迁移")可以让 driver 代为迁移，本系列不展开）。

控制流始终在 host 上。CPU 负责分配显存、拷贝数据、发起 GPU 上的计算、等待结果。GPU 上的计算从 **kernel** 开始：kernel 是用 `__global__` 标记、由 CPU"发射"（launch）出去的函数（kernel 也能由 GPU 上的另一个 kernel 发射，即动态并行，本系列不用）；kernel 里调用的 `__device__` 函数也在 GPU 上运行，但不能单独发射：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 180}}}%%
%% 图：两个处理器、两个地址空间：host 内存与显存之间只有显式拷贝，CPU 只传 device 指针发射 kernel
flowchart LR
    classDef h fill:#fef3c7,stroke:#b45309
    classDef d fill:#dbeafe,stroke:#1d4ed8
    subgraph HOST["host：CPU + 内存"]
        direction TB
        CPU["<b>CPU</b><br/>• 控制流在这里<br/>• 分配、拷贝、launch、等待"]:::h
        HM["<b>host 内存</b><br/>h_a、h_b、h_c"]:::h
    end
    subgraph DEV["device：GPU + HBM"]
        direction TB
        SMs["<b>108 个 SM</b><br/>执行 kernel"]:::d
        DM["<b>显存 HBM</b><br/>d_a、d_b、d_c"]:::d
    end
    HM ---|"cudaMemcpy（双向）<br/>经 PCIe / NVLink"| DM
    CPU -->|"kernel#lt;#lt;#lt;grid, block#gt;#gt;#gt;(d_a, d_b, d_c)<br/>只传 device 指针"| SMs
    SMs ---|"读写"| DM
```

两个地址空间的分界就是图中间那条线：`h_a` 只能在左边解引用，`d_a` 只能在右边；跨线的唯一通道是显式拷贝。

### 2. 三个函数限定符

CUDA C++ 用三个限定符标记一个函数在哪里运行、从哪里调用：

| 限定符 | 运行在 | 只能从哪里调用 | 备注 |
|---|---|---|---|
| __global__ | device | host（或 device 端动态并行） | 这就是 kernel；返回类型必须是 void |
| __device__ | device | device | kernel 内部调用的辅助函数 |
| __host__ | host | host | 默认值，通常省略 |

Table: 三个函数限定符

`__host__ __device__` 可以同时加在一个函数上，让它在两边各编译一份——`cuda_bf16.h` 里的 `__float2bfloat16` 就是这样，所以它既能在 kernel 里用，也能在 host 侧做数据准备。

一个 kernel 长这样：

```cpp title="vector_add_f32：第一个 kernel"
__global__ void vector_add_f32(const float* __restrict__ a,
                               const float* __restrict__ b,
                               float* __restrict__ c, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
```

它没有循环。kernel 描述的是**一个线程**做什么；host 在发射时说明要启动多少个线程，每个线程通过内建变量算出自己负责哪个元素。这是 CUDA 编程模型与 CPU 代码最根本的区别：把 `for` 循环的循环体拿出来，循环变量换成线程编号。

`__restrict__` 告诉编译器几个指针互不别名，允许它更自由地重排和缓存访存；对 elementwise kernel 这是习惯性写法。

### 3. 发射一个 kernel

host 用三尖括号语法发射：

```cpp title="三尖括号发射 kernel"
const int block = 256;
const unsigned grid = (unsigned)((n + block - 1) / block);
vector_add_f32<<<grid, block>>>(d_a, d_b, d_c, n);
```

`<<<grid, block, sharedMemBytes, stream>>>` 四个参数里后两个可省略。`grid` 是要启动多少个 block，`block` 是每个 block 多少线程。这两个数怎么定，是下一节的内容。

## 三、线程层级：grid、block、thread

### 1. 三层结构与内建变量

一次 kernel launch 启动一个 **grid**；grid 由若干 **block** 组成；block 由若干 **thread** 组成。这三个名字对应[《GPU 为什么这样设计》](/gpu-architecture-and-roofline.html)讲的硬件层级：grid 撒满整卡，一个 block 整块落到一个 SM 上、不迁移，block 内的线程由 SM 按线性编号每 32 个连续线程切成一个 warp，每个线程是 warp 里的一个 lane。

对应关系要分三栏看：左栏是芯片上真有的电路，右栏是写代码时用的名字，中间一栏是硬件出厂就定死、程序员改不了的执行规则。warp 属于中间一栏：

![三层结构的三栏对照（A100）：物理硬件、硬件定死的执行机制、CUDA 编程模型，warp 不是电路，也没有内建变量](/img/in-post/cuda-programming-model-and-first-kernel-hw-sw-layers.svg)

**说明**：

- **warp 不是一块电路**。芯片上找不到一块叫 warp 的区域，也没有「32 个 CUDA Core 固定绑成一组」：A100 每个分区只有 16 个 FP32 单元，一条 warp 的 FP32 指令要分 2 拍才发完。真实存在的是 warp 调度器和它为每个驻留 warp 保存的状态（各线程的 PC、active mask；PC 为什么是每线程一份，见[「独立线程调度」一节](#3-独立线程调度volta-之后不能再假定-lockstep)）。「32 个线程一起取指、一起发射、访存一起合并」是硬件定死的规则，所以 warp 放在中间一栏。
- **lane 也不是一个 CUDA Core**：它是 warp 里的第 0–31 号位置，有自己的一份寄存器。32 个 lane 的数据由分区里的 16 个 FP32 单元分两拍算完，lane 和执行单元不是一一对应的。
- **shared memory 的容量有三个数**：A100 每个 SM 有 192 KB 片上 SRAM，由 L1 和 shared memory 共用，其中最多 164 KB 可以划给 shared memory；单个 block 默认最多用 48 KB，要用更多必须先调用 `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` 申请（A100 上限 163 KB）。
- **block 之间不能同步**指普通 launch。用 `cudaLaunchCooperativeKernel` 启动、且整个 grid 能同时驻留在 GPU 上时，可以用 Cooperative Groups 的 `grid.sync()` 让所有 block 对齐，本系列不用。
- **右栏的 warp 加了括号、画成虚线**：CUDA C++ 没有 `warpIdx` 这样的内建变量，warp 号要自己算；多维 block 要先把线程坐标线性化成 `linear_tid` 再除以 32（[「block 在硬件上如何切成 warp」一节](#5-block-在硬件上如何切成-warp)）。warp 内的线程要交换数据，用 `__shfl_down_sync` 这类带 `_sync` 后缀的原语（[「独立线程调度」一节](#3-独立线程调度volta-之后不能再假定-lockstep)）。

| 概念 | 谁决定 | 典型大小 | 能做什么 / 不能做什么 |
|---|---|---|---|
| **Grid** | 程序员，launch 时给 `gridDim` | 几千到几百万个 block | block 间无序、无同步、无共享内存 |
| **Block** | 程序员，launch 时给 `blockDim` | 128 / 256 / 512 线程 | 共享 shared memory，`__syncthreads()` 对齐 |
| **Warp** | 硬件，固定 32 | 32 线程 | 同一条指令<br/>分歧时串行<br/>访存以 warp 为粒度合并 |
| **Thread** | 程序员写的代码 | 1 | 有自己的寄存器、编号、分支路径 |

Table: Grid、Block、Warp、Thread 的三层结构与内建变量

本章补上这幅画面在代码一侧的细节：坐标怎么编号、边界怎么检查、尺寸怎么选、block 如何切成 warp。grid 和 block 都可以是一维、二维或三维的，用 `dim3` 表示。每个线程可以读到四个内建变量：

- **threadIdx**：本线程在 block 内的坐标；(x, y, z)
- **blockDim**：block 的尺寸；(x, y, z)
- **blockIdx**：本 block 在 grid 内的坐标；(x, y, z)
- **gridDim**：grid 的尺寸；(x, y, z)

对一维问题，全局索引就是"跳过前面所有 block 的线程数，再加上自己在 block 里的位置"：

$$
i = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}
$$

对二维问题（比如一个 $$M \times N$$ 的矩阵、每线程一个元素）：

```cpp title="二维问题的 row / col 索引"
int col = blockIdx.x * blockDim.x + threadIdx.x;   // 沿 N
int row = blockIdx.y * blockDim.y + threadIdx.y;   // 沿 M
if (row < M && col < N) out[row * N + col] = ...;
```

注意 `x` 对应最内层、连续变化的维度。这不是随意约定：下一节会看到同一 warp 里的线程是沿 `threadIdx.x` 连续编号的，而[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)会说明让相邻线程访问相邻地址是 memory-bound kernel 的第一要求。

上面 `vector_add_f32` 里把 `blockDim.x` 转成 `size_t` 再乘，是因为 `blockIdx.x * blockDim.x` 是两个 `unsigned int` 相乘，元素数超过 $$2^{32}$$ 时会溢出。本篇 $$n = 2^{28}$$ 不会触发，但养成习惯比事后排查便宜。

### 2. 边界检查为什么不可省

grid 大小是向上取整算出来的，所以最后一个 block 里通常有一部分线程对应的索引 $$i \ge n$$。没有 `if (i < n)`，这些线程会越界读写，后果从静默地写坏相邻缓冲区到 `cudaErrorIllegalAddress` 都有可能，而且——后面第六章会讲——这个错误不会在 launch 时报出来。

唯一可以省掉边界检查的情形是 host 侧已经保证 $$n$$ 是 block 大小的整数倍，且这个保证写成了 `assert` 或 `TORCH_CHECK`（PyTorch C++ 的检查宏，条件不成立时抛出带说明的异常）。

### 3. block 大小怎么选

**经验规则**：

- **必须是 32 的倍数。** block 在硬件上被切成 warp，每 32 个线程一个；block 大小 100 会得到 4 个 warp，其中最后一个只有 4 个线程有效，剩下 28 个 lane 的执行槽位白白浪费。
- **128–256 是最常见的选择。** 上限是 1024。太小（比如 32）会让每个 SM 上驻留的 block 数触到"每 SM 最多 32 个 block"的限制，从而无法填满每 SM 2048 线程的容量；太大则让 block 成为粗粒度的调度单位，寄存器和 shared memory 的分配也更难与 SM 的容量匹配。
- **与 occupancy 的关系。** occupancy 是一个 SM 上实际驻留的 warp 数占上限 64 的比例（[《GPU 为什么这样设计》的「驻留」一节](/gpu-architecture-and-roofline.html#4-驻留2048-个线程64-个-warp32-个-block)）。一个 SM 能同时驻留多少个 block，由寄存器（65536 个 / SM）、shared memory、最大 32 block/SM、最大 2048 线程/SM 四个上限中最紧的那个决定；block 大小是这个计算的输入之一，具体展开留给[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)的[「grid-stride loop 与占用率」一章](/memory-coalescing-and-elementwise-kernels.html#四grid-stride-loop-与占用率)。

对一维 elementwise kernel，256 是一个几乎不会错的起点。

### 4. grid 大小

最直接的策略是"每线程一个元素"：

$$
\text{grid} = \left\lceil \frac{n}{\text{block}} \right\rceil = \frac{n + \text{block} - 1}{\text{block}}
$$

$$n = 2^{28}$$、block = 256 时 grid = 1,048,576 个 block。grid 的 x 维上限是 $$2^{31} - 1$$，y、z 维上限 65535，一维问题不必担心。

要注意 grid 与 SM 数量的关系。A100 有 108 个 SM，如果 grid 只有几十个 block，大部分 SM 是空的；这是[「结果应该落在哪里，为什么跑不满」一节](#5-结果应该落在哪里为什么跑不满)列出的原因之一。《访存合并与 elementwise kernel》会引入 grid-stride loop，让 grid 大小与元素数解耦。

### 5. block 在硬件上如何切成 warp

程序员看到的是 block 和 thread；硬件调度的是 warp。一个 block 被分配到一个 SM 之后，它的线程被**线性化**再按 32 个一组切分。一维 block 最直观：

```mermaid
%% 图：block 在硬件上如何切成 warp：256 线程线性化后按 32 个一组切成 8 个 warp，整块落到一个 SM
flowchart TB
    classDef w0 fill:#dbeafe,stroke:#1d4ed8
    classDef w1 fill:#dcfce7,stroke:#15803d
    classDef w2 fill:#ffedd5,stroke:#c2410c
    classDef w3 fill:#f3e8ff,stroke:#7e22ce
    classDef dim fill:#f3f4f6,stroke:#9ca3af,color:#6b7280
    subgraph Block["一个 Block（blockDim.x = 256）= 8 个 warp"]
        direction LR
        W0["<b>Warp 0</b><br/>threadIdx.x 0 … 31"]:::w0 ~~~ W1["<b>Warp 1</b><br/>32 … 63"]:::w1 ~~~ W2["<b>Warp 2</b><br/>64 … 95"]:::w2 ~~~ W3["<b>Warp 3</b><br/>96 … 127"]:::w3 ~~~ Wd["…"]:::dim ~~~ W7["<b>Warp 7</b><br/>224 … 255"]:::dim
    end
    Block ==>|"整个 block 落到一个 SM 上"| SM["<b>SM：4 个 warp 调度器</b><br/>轮流从驻留的所有 warp 里挑就绪者发射指令"]
```

代码里没有 `warpIdx` 这样的内建变量，需要时用 `threadIdx.x / 32` 自己算（lane 号是 `threadIdx.x % 32`）。多维 block 先线性化：

$$
\text{linear} = \text{threadIdx.x} + \text{threadIdx.y} \cdot \text{blockDim.x} + \text{threadIdx.z} \cdot \text{blockDim.x} \cdot \text{blockDim.y}, \qquad \text{warp} = \lfloor \text{linear} / 32 \rfloor
$$

`x` 是变化最快的维度。几个例子：

![block 形状到 warp 的切分示例](/img/in-post/2026-05-12-cuda-programming-model-and-first-kernel-block-to-warp.svg)

- `block (256)`：`warp k = 线程 32k … 32k+31`，共 8 个 warp。
- `block (32, 8)`：`linear = x + 32y` → 每一行 y 恰好是一个 warp，共 8 个 warp；`warp 0 = (0..31, 0)`，`warp 1 = (0..31, 1)`，…
- `block (16, 16)`：`linear = x + 16y` → 每两行合成一个 warp，共 8 个 warp；`warp 0 = (0..15, 0) ∪ (0..15, 1)`，`warp 1 = (0..15, 2) ∪ (0..15, 3)`，…
- `block (8, 8)`：`linear = x + 8y` → 64 线程 = 2 个 warp，每个 warp 覆盖 4 行。

这个划分决定了"哪 32 个线程会同时发出访存请求"，进而决定访存能否合并、shared memory 会不会 [bank conflict](# "tip: shared memory 分成 32 个 bank，同一 warp 的多个线程同一拍访问同一 bank 的不同地址时只能排队，详见《共享内存与 reduction》")——[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)与[《共享内存与 reduction》](/shared-memory-reduction-and-softmax.html)的核心。二维 block 里如果把行方向放在 `y`、列方向放在 `x`，那么 (16, 16) 的 block 里一个 warp 会跨两行；对行主序矩阵，这意味着一个 warp 的 32 个访问落在两段各 64 字节的连续地址上，而不是一段 128 字节。是好是坏取决于具体 kernel，但必须先知道这件事在发生。

同一个 block 内的线程可以通过 shared memory 通信、用 `__syncthreads()` 同步；不同 block 之间没有这两种手段（除了原子操作与 Hopper 的 [cluster](# "tip: thread block cluster，Hopper（sm_90）引入：几个 block 保证同时调度到相邻的 SM 上，可以互相读写对方的 shared memory")）。block 一旦开始执行就不会迁移到别的 SM，且 SM 会等到 block 内所有 warp 结束才释放它占的资源。

## 四、设备内存与数据搬运

### 1. `cudaMalloc`、`cudaMemcpy`、`cudaFree`

最基本的三个调用：

```cpp title="cudaMalloc / cudaMemcpy / cudaFree"
float* d_a = nullptr;
CUDA_CHECK(cudaMalloc(&d_a, bytes));                                   // 分配显存
CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));       // host → device
CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));       // device → host
CUDA_CHECK(cudaFree(d_a));
```

代码里的 `CUDA_CHECK` 不是 CUDA 自带的，而是本文定义的一个宏：检查调用返回的错误码，不是 `cudaSuccess` 就打印文件、行号和错误名后退出。为什么每个调用都要包一层、宏怎么写，见[「一个 `CUDA_CHECK` 宏」一节](#2-一个-cuda_check-宏)。

`cudaMalloc` 返回的是 device 地址空间里的指针，只能传给 kernel 或 CUDA API，不能在 host 上解引用。

`cudaMemcpy` 的行为还取决于 host 一侧的内存是哪一种。host 内存分两种：

- **pageable 内存**：`malloc`、`new`、`std::vector` 分配的普通内存。操作系统可以随时把这些页换出到磁盘，或者挪到别的物理页上。本文程序里的 `h_a`、`h_b`、`h_c` 都是这种。
- **pinned 内存**（锁页内存）：用 `cudaMallocHost` / `cudaHostAlloc` 分配，或用 `cudaHostRegister` 把已有的一段内存登记成锁页。这些页锁在物理内存里，物理地址不会变。

GPU 上的拷贝引擎用 [DMA](# "tip: Direct Memory Access，直接内存访问：拷贝引擎自己按物理地址读写 host 内存，不占用 CPU") 按物理地址搬数据，只能直接读 pinned 内存。从 pageable 内存拷贝要多走一步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：pageable 与 pinned host 内存的 H2D 拷贝路径：pageable 先由 CPU 拷进 driver 的 pinned staging buffer，再由 DMA 搬到显存
flowchart LR
    classDef h fill:#fef3c7,stroke:#b45309
    classDef d fill:#dbeafe,stroke:#1d4ed8
    subgraph PG["pageable：malloc / new / std::vector"]
        direction TB
        P1["<b>h_a：pageable 页</b><br/>• 可能被换出或挪走"]:::h -->|"① CPU memcpy"| P2["<b>staging buffer</b><br/>• driver 自己的 pinned 内存"]:::h
        P2 -->|"② DMA 经 PCIe"| P3["<b>d_a：显存 HBM</b>"]:::d
    end
    subgraph PN["pinned：cudaMallocHost / cudaHostRegister"]
        direction TB
        Q1["<b>h_a：pinned 页</b><br/>• 锁在物理内存里"]:::h -->|"DMA 经 PCIe 直接读"| Q3["<b>d_a：显存 HBM</b>"]:::d
    end
    PG ~~~ PN
```

**说明**：

- **`cudaMemcpy` 没有 pageable / pinned 参数**，runtime 按 host 指针自己判断。64 位系统上 host 和 device 共用一个虚拟地址空间（[UVA](# "tip: Unified Virtual Addressing，统一虚拟寻址：host 内存和各张卡的显存分在同一个 64 位虚拟地址空间的不同区间，看地址就知道它属于谁")），`cudaMallocHost` 分配的、`cudaHostRegister` 登记的地址区间都记在 driver 里，查不到的就是 pageable。`cudaPointerGetAttributes` 能看到同样的判断（见下面的代码）。
- **staging buffer** 是 driver 预先分配的一块 pinned 内存。pageable 数据先由 CPU 拷进去，再交给 DMA，所以 pageable 拷贝多占一次 CPU 拷贝，也不能和 kernel 真正重叠执行。
- **pinned 内存的代价**：锁住的物理内存操作系统不能再调度，分得太多会挤占系统内存，分配本身也比 `malloc` 慢得多。一般只给反复传输的缓冲区用，例如 PyTorch `DataLoader(pin_memory=True)` 的输出。

```cpp title="同一个 cudaMemcpy，runtime 按指针区分 pageable 与 pinned"
float* h_pageable = (float*)malloc(bytes);     // pageable
float* h_pinned = nullptr;
CUDA_CHECK(cudaMallocHost(&h_pinned, bytes));   // pinned

cudaPointerAttributes attr;
// attr.type == cudaMemoryTypeUnregistered
CUDA_CHECK(cudaPointerGetAttributes(&attr, h_pageable));
// attr.type == cudaMemoryTypeHost
CUDA_CHECK(cudaPointerGetAttributes(&attr, h_pinned));

// 经 staging buffer
CUDA_CHECK(cudaMemcpy(d_a, h_pageable, bytes, cudaMemcpyHostToDevice));
// DMA 直接读
CUDA_CHECK(cudaMemcpy(d_a, h_pinned, bytes, cudaMemcpyHostToDevice));
CUDA_CHECK(cudaFreeHost(h_pinned));
free(h_pageable);
```

`cudaMemcpy` 对 host 来说是**同步**的，但同步到什么程度要看方向和内存种类（CUDA 12.6 Runtime API 的「API synchronization behavior」页）。表里的「stream 同步」指等默认 stream 上之前提交的工作做完，stream 见[第五章](#五streamevent-与异步语义)：

| 方向 | `cudaMemcpy` 什么时候返回 |
|---|---|
| H2D，pageable host 内存 | 先做一次 stream 同步再开始拷贝；数据进了 DMA 用的 staging buffer 就可能返回，DMA 未必结束 |
| H2D，pinned host 内存 | 对 host 同步 |
| D2H（pageable 或 pinned） | 拷贝完成才返回 |
| D2D | host 侧不做同步，不阻塞 |

Table: 同步版 `cudaMemcpy` 按拷贝方向的返回时机

它隐含的是"与默认 stream 上之前的工作有序"，不是"等待所有 GPU 工作完成"。异步版本 `cudaMemcpyAsync` 需要配合 pinned host 内存才真正异步：源是 pageable 内存时，它同样要先经过 staging buffer，对 host 可能是同步的。

还有 `cudaMemset` / `cudaMemsetAsync`，把一段显存填成某个字节值；本篇会用它来做 L2 flush。

### 2. 为什么 PyTorch 不直接用它们

PyTorch 的每个 CUDA Tensor 的 Storage 背后并不是一次 `cudaMalloc`。原因是：**`cudaMalloc` 和 `cudaFree` 慢（微秒到毫秒级），并且 `cudaFree` 隐含一次设备同步**——它要等 GPU 上所有正在运行的工作结束，才能安全地回收这块内存。一个训练步里有成千次 Tensor 的创建与销毁，每次都同步会把 CPU-GPU 流水彻底打断。

所以 PyTorch 用 **Caching Allocator**（`c10/cuda/CUDACachingAllocator.cpp`，v2.10.0）：向驱动申请大块显存后自己切分和复用，Tensor 释放时只是把块还回缓存池而不调 `cudaFree`。这也是为什么 `del` 一个 Tensor 后 `nvidia-smi` 显示的显存占用不会下降。本系列不展开分配器的机制；kernel 开发者需要知道的只是：从 PyTorch 拿到的 `data_ptr()` 是分配器切出来的一段地址，**分配的起点**对齐是 512 字节（分配器的最小粒度），但 `data_ptr()` 是起点加 [`storage_offset`](# "tip: Tensor 的第一个元素相对底层 Storage 起点偏移了多少个元素；切片、view 只改它和 strides，不拷贝数据")——`x[1:]` 这样的连续切片 `is_contiguous()` 为 True、指针却只偏了 2 字节（CPU 上验证：base % 16 == 0，view % 16 == 2）。所以[向量化访存](# "tip: 一条指令读写 16 字节（如 float4），而不是 4 字节；要求地址按 16 字节对齐，详见《访存合并与 elementwise kernel》")前要在运行时检查指针对齐，不能"放心"（[《访存合并与 elementwise kernel》的「对齐要求、`reinterpret_cast` 与尾部处理」一节](/memory-coalescing-and-elementwise-kernels.html#3-对齐要求reinterpret_cast-与尾部处理)会做这个检查）。

## 五、stream、event 与异步语义

### 1. kernel launch 是异步的

`vector_add_f32<<<grid, block>>>(...)` 这一行在 CPU 上做的事情只是把一个"启动请求"放进 GPU 的命令队列，然后**立刻返回**——通常只需几微秒。GPU 何时真正执行、何时执行完，CPU 并不知道，除非显式等待。

这意味着下面的计时是错的：

```cpp title="错误的计时：只测到 launch 开销"
auto t0 = std::chrono::steady_clock::now();
vector_add_f32<<<grid, block>>>(d_a, d_b, d_c, n);
auto t1 = std::chrono::steady_clock::now();   // 只测到了 launch 的开销，kernel 可能还没开始
```

正确的方法有两种：在 `t1` 之前加 `cudaDeviceSynchronize()`（粗糙），或者用 CUDA event 让 GPU 自己给时间戳（推荐，见[「event」一节](#4-eventgpu-侧的时间戳与依赖)）。

```mermaid
%% 图：kernel launch 是异步的：CPU 连续发射三个 kernel 立即返回，cudaDeviceSynchronize() 才等它们完成
sequenceDiagram
    participant CPU
    participant Q as GPU 命令队列
    participant GPU
    CPU->>Q: launch k1（几微秒后返回）
    CPU->>Q: launch k2
    CPU->>Q: launch k3
    Note over CPU: t1 - t0 只量到三次 launch 的开销
    Q->>GPU: k1
    activate GPU
    Note over GPU: k1 运行 1.6 ms
    deactivate GPU
    Q->>GPU: k2
    activate GPU
    deactivate GPU
    CPU->>GPU: cudaDeviceSynchronize()
    Q->>GPU: k3
    activate GPU
    deactivate GPU
    GPU-->>CPU: 三个 kernel 全部完成，CPU 才返回
```

异步是 GPU 编程性能模型的核心。CPU 可以连续发射几十个 kernel 而不等待，GPU 按顺序消化；只要 CPU 发射得比 GPU 执行得快，GPU 就不会空转。反过来，任何让 CPU 停下来等 GPU 的调用，都是流水线上的一个气泡。

> [!NOTE] Java 经验参照：单线程 executor 与 stream
> 把任务 `submit` 给 `Executors.newSingleThreadExecutor()`：调用立刻返回一个 `Future`，任务在后台线程上按提交顺序一个接一个执行，`future.get()` 才阻塞到结果出来。kernel launch 进同一条 stream 也是这样：`<<<…>>>` 立即返回，GPU 按提交顺序执行，`cudaStreamSynchronize` / `cudaEventSynchronize` 相当于 `get()`；在 `submit` 前后各读一次 `System.nanoTime()`，量到的同样只是提交开销。对不上的是错误：`get()` 抛出的 `ExecutionException` 只属于那一个任务，executor 照常执行后面的任务；CUDA 的异步错误不归属于哪次调用，在之后任意一个同步调用上报出，而且是粘性的——上下文坏了，之后所有调用都失败（[第六章](#六错误处理)）。

### 2. stream

**stream** 是 GPU 上的一条有序工作队列。同一 stream 里的操作（kernel、memcpy、memset）严格按提交顺序执行；不同 stream 之间没有顺序保证，可以并发。

创建自己的 stream：

```cpp title="创建自己的 stream 并只等它"
cudaStream_t stream;
CUDA_CHECK(cudaStreamCreate(&stream));
vector_add_f32<<<grid, block, 0, stream>>>(d_a, d_b, d_c, n);
CUDA_CHECK(cudaStreamSynchronize(stream));   // 只等这一条 stream
CUDA_CHECK(cudaStreamDestroy(stream));
```

三种情形放在一条时间线上：

![同一 stream 与多 stream 的时间线](/img/in-post/2026-05-12-cuda-programming-model-and-first-kernel-stream-timelines.svg)

第三条时间线里默认 stream 为什么会把并发变回串行，下一节展开。

### 3. 默认 stream 与其他 stream 的同步

launch 时不给第 4 个参数（`kernel<<<grid, block>>>`），或者调用不带 stream 参数的 API（`cudaMemcpy`），工作进入**默认 stream**：编号 0（代码里写 `0` 或 `nullptr`），全称 legacy default stream。它和其他 stream 一样，自己内部按提交顺序串行；特殊之处在于它和别的 stream 之间也有顺序。

先分清两类 stream：

- **阻塞式 stream**：`cudaStreamCreate(&s)` 创建的 stream，默认就是这一类。「阻塞」指它会被默认 stream 挡住，不是指它阻塞 CPU。
- **非阻塞 stream**：`cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)` 创建，和默认 stream 之间没有任何隐式同步。

看一个例子：四个 kernel 依次提交到四条 stream。

```cpp title="四个 kernel 提交到 s1、默认 stream、s2、s3"
cudaStream_t s1, s2, s3;
CUDA_CHECK(cudaStreamCreate(&s1));                                  // 阻塞式
CUDA_CHECK(cudaStreamCreate(&s2));                                  // 阻塞式
CUDA_CHECK(cudaStreamCreateWithFlags(&s3, cudaStreamNonBlocking));  // 非阻塞

kernel_a<<<grid, block, 0, s1>>>(...);
kernel_b<<<grid, block>>>(...);          // 默认 stream
kernel_c<<<grid, block, 0, s2>>>(...);
kernel_d<<<grid, block, 0, s3>>>(...);
```

![legacy 默认 stream 与其他 stream 的同步：B 等之前提交的 A，之后提交的 C 等 B，非阻塞 stream 上的 D 不受影响](/img/in-post/cuda-programming-model-and-first-kernel-default-stream.svg)

**说明**：

- **向前等**：B 在默认 stream 上，要等**在它之前**提交到所有阻塞式 stream 的工作（这里是 s1 上的 A）做完才开始，哪怕 A 和 B 没有任何数据关系。
- **向后挡**：C 在 B **之后**提交到阻塞式的 s2，要等 B 做完才开始。所以 A → B → C 串成了一条线，本可以并发的 A 和 C 也错开了。
- **非阻塞 stream 不参与**：D 在 s3 上，不等 A、B、C，提交后就能和 A 一起跑。
- **等待发生在 GPU 一侧**：四次 launch 都立刻返回，CPU 一点都不等，这和 `cudaDeviceSynchronize` 不是一回事。

这条规则让只用默认 stream 写的代码不用操心和其他 stream 的顺序；代价是只要有一个操作落到默认 stream 上，多 stream 的并发就在那里断开。

还有一种默认 stream：用 `nvcc --default-stream per-thread` 编译（或在包含 CUDA 头文件之前定义宏 `CUDA_API_PER_THREAD_DEFAULT_STREAM`），每个 host 线程得到自己的默认 stream。它和自己创建的普通 stream 一样，不再与其他 stream 隐式同步；但它不算非阻塞 stream，程序里如果还显式用了 legacy 默认 stream（`cudaStreamLegacy`），两者之间仍然互相同步（CUDA 12.6 Runtime API 的「Stream synchronization behavior」页）。

**PyTorch 扩展要传当前 stream**：永远用 `at::cuda::getCurrentCUDAStream()` 拿当前 stream 再传给 launch。PyTorch 默认的当前 stream 就是 legacy 默认 stream，不传时碰巧一致；但用户一旦写了 `with torch.cuda.stream(s):`，`s` 来自 PyTorch 的 stream 池，池里的 stream 都用 `cudaStreamNonBlocking` 创建（`c10/cuda/CUDAStream.cpp` 的 `kDefaultFlags`，v2.10.0）。这时你的 kernel 落在默认 stream 上，和 `s` 之间没有任何顺序：前一个算子还没把输入写完，你的 kernel 就可能开始读。

### 4. event：GPU 侧的时间戳与依赖

**event** 是插进 stream 里的一个标记。GPU 执行到它时记录当前时间，CPU 可以等待它，也可以查两个 event 之间的时间差：

```cpp title="用 event 计时 kernel"
cudaEvent_t start, stop;
CUDA_CHECK(cudaEventCreate(&start));
CUDA_CHECK(cudaEventCreate(&stop));

CUDA_CHECK(cudaEventRecord(start, stream));
vector_add_f32<<<grid, block, 0, stream>>>(d_a, d_b, d_c, n);
CUDA_CHECK(cudaEventRecord(stop, stream));

CUDA_CHECK(cudaEventSynchronize(stop));       // CPU 等到 stop 被 GPU 执行到
float ms = 0.f;
CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));   // 毫秒，分辨率约 0.5 µs
```

![event 计时的 GPU 时间戳与 CPU 等待](/img/in-post/2026-05-12-cuda-programming-model-and-first-kernel-event-timing.svg)

`cudaEventElapsedTime` 测的是 GPU 上两个标记之间的时间，不受 CPU 何时调用 `cudaEventSynchronize` 影响；它也**不完全等于** kernel 的执行时间——两个 event 之间 GPU 若因为 host 还没把下一个 kernel 提交上来而空转，这段空档也计在里面。小 kernel 或 host 慢时要么先把一串 kernel 排进队列再计时，要么用 profiler 看 kernel 的实际占用。这是 kernel 计时的标准做法；PyTorch 的 `torch.cuda.Event` 是它的封装。

event 还可以用于 stream 之间建立依赖（`cudaStreamWaitEvent`），本系列用到的地方不多。

### 5. `cudaDeviceSynchronize` 的代价

`cudaDeviceSynchronize()` 让 CPU 阻塞直到 GPU 上**所有** stream 的所有工作完成。它简单、可靠，是调试时定位错误的最直接手段。但在生产代码里它是最昂贵的一类调用：

- CPU 停止发射新工作，GPU 队列被排空；
- GPU 做完最后一个 kernel 后必须等 CPU 醒来、再发射下一个 kernel、再等 launch 延迟——中间几微秒到几十微秒 GPU 是空的；
- LLM 推理的一个 [decode step](# "tip: 生成阶段的一步：为每个请求产生一个新 token，要把整个模型的每一层各跑一遍") 里有几百个小 kernel，每个只跑十几微秒，任何一次同步造成的空档（气泡）都与 kernel 本身同量级。

PyTorch 里 `.item()`、`.cpu()`、打印一个 CUDA Tensor 都隐含这种同步；这也是 `torch.cuda.set_sync_debug_mode` 存在的原因。kernel 开发者的原则：**只在 benchmark 与调试代码里同步，正式路径里让 stream 自己排序。**

## 六、错误处理

### 1. 同步错误与异步错误

CUDA API 的错误分两类。

**同步错误**在调用返回时就知道：`cudaMalloc` 显存不足、launch 配置非法（block 超过 1024 线程、shared memory 超限）、传了错的指针给 `cudaMemcpy`。这类错误通过 API 的返回值报出。

**异步错误**发生在 GPU 执行期间：越界访问、非法指令、断言失败。因为 launch 是异步的，CPU 在错误发生时早已往下走了；错误会被记录在上下文里，在**下一次任何与 GPU 同步的调用**时才报出来——可能是几十行之后的一个 `cudaMemcpy`，报出的是一个与它自身毫无关系的 `cudaErrorIllegalAddress`。而且这类错误是**粘性**的：上下文进入不可恢复状态，之后所有 CUDA 调用都返回同一个错误，只能重启进程。

```mermaid
%% 图：异步错误的报错位置：越界写在 kernel 里发生，错误在下一次同步点（cudaMemcpy）才报出，且粘性
sequenceDiagram
    participant CPU
    participant GPU
    CPU->>GPU: launch kernel（越界写）
    Note over CPU: launch 立刻返回 cudaSuccess，CPU 继续往下走
    CPU->>CPU: 几十行其他 host 代码
    Note over GPU: kernel 执行到越界处<br/>上下文记录 cudaErrorIllegalAddress，进入粘性错误态
    CPU->>GPU: cudaMemcpy(h_c, d_c, …)（第一个同步点）
    GPU-->>CPU: 返回 cudaErrorIllegalAddress
    Note over CPU: 错误报在 memcpy 这一行，<br/>与它本身无关；之后所有调用都返回同一错误
```

三尖括号 launch 本身没有返回值，所以要用两个 API 查询它：

- `cudaGetLastError()`：返回上一次错误并**清除**它；
- `cudaPeekAtLastError()`：返回但**不清除**。

launch 后紧跟一个 `cudaGetLastError()` 可以捕获同步的配置错误；要捕获 kernel 执行中的异步错误，必须在它后面同步一次再查。调试时可以设环境变量 `CUDA_LAUNCH_BLOCKING=1`，让每次 launch 变成同步的，错误就会精确地停在出错的那一行；PyTorch 的报错信息里推荐它也是这个原因。

### 2. 一个 `CUDA_CHECK` 宏

每个 CUDA 调用都要检查返回值，写一个宏：

```cpp title="CUDA_CHECK 宏"
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err_ = (call);                                                 \
    if (err_ != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(err_),  \
              __FILE__, __LINE__, cudaGetErrorString(err_));                   \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)
```

launch 之后的习惯写法是 `CUDA_CHECK(cudaGetLastError());`。PyTorch 里对应的是 `C10_CUDA_KERNEL_LAUNCH_CHECK()`（`c10/cuda/CUDAException.h`，v2.10.0），它展开为 `C10_CUDA_CHECK(cudaGetLastError())`，抛出带文件行号的 C++ 异常而不是 `exit`。

这一章的办法能告诉你是哪个 kernel 出了错。是哪个线程、哪一行，用 `compute-sanitizer` 和 `cuda-gdb` 找，要用到 warp 的知识，放在[第九章](#九调试-kernel)。

## 七、编译：nvcc 做了什么

### 1. host 与 device 分离编译

nvcc 不是一个编译器，而是一个驱动程序。它把一个 `.cu` 文件拆成两部分：

```mermaid
%% 图：nvcc 把 .cu 拆成 host 与 device 两路
flowchart LR
    CU[".cu"] --> HOST["<b>host 代码</b><br/>三尖括号改写成 cudaLaunchKernel 调用"]
    HOST --> COMPILER["<b>宿主 C++ 编译器</b><br/>(gcc / clang / MSVC)"]
    COMPILER --> OBJECT["目标文件"]
    CU --> DEVICE["device 代码"]
    DEVICE --> FRONTEND["前端（基于 LLVM）"]
    FRONTEND --> PTX["PTX（虚拟 ISA，文本）"]
    PTX --> PTXAS["ptxas"]
    PTXAS --> SASS["SASS（真实机器码，cubin）"]
    SASS --> FATBIN["打包成 fatbin"]
    FATBIN -- 嵌入 --> OBJECT
```

图里 device 一路先后出现五个名字。用本文的 `vector_add_f32`、`nvcc -O3 -arch=sm_80` 来认：

| 名字 | 是什么 | 由谁产出 | 本例里的样子 |
|---|---|---|---|
| PTX | Parallel Thread Execution，NVIDIA 定义的虚拟指令集：不绑定某一代 GPU，寄存器数量不限 | nvcc 的前端 NVVM（基于 LLVM） | 一段文本，见下面的代码块 |
| ptxas | PTX 汇编器：给指令分配真实寄存器、安排指令顺序，输出某一代 GPU 的机器码 | CUDA Toolkit 自带的程序，nvcc 自动调用 | `-Xptxas -v` 让它打印寄存器用量 |
| SASS | 某一代 GPU 的真实机器码，换一代 GPU 指令编码就不同 | ptxas | sm_80 的 22 条指令 |
| cubin | CUDA binary：装一份 SASS 的 ELF 文件，附带 kernel 名、参数布局、寄存器数等元数据 | ptxas | 一个 sm_80 的 cubin |
| fatbin | fat binary：把几份 cubin 和 PTX 装在一起的容器，嵌进 host 目标文件 | nvcc 调用的 `fatbinary` 工具 | 一份 sm_80 的 cubin 加一份 compute_80 的 PTX |

Table: nvcc device 一路的五个产物

下面是 NVCC 12.6.2 为 `vector_add_f32` 生成的 PTX（在 Compiler Explorer 上编译，`-O3 -arch=sm_80`）：

```text title="vector_add_f32 的 PTX（NVCC 12.6.2，-O3 -arch=sm_80）"
.visible .entry _Z14vector_add_f32PKfS0_Pfm(
	.param .u64 _Z14vector_add_f32PKfS0_Pfm_param_0,
	.param .u64 _Z14vector_add_f32PKfS0_Pfm_param_1,
	.param .u64 _Z14vector_add_f32PKfS0_Pfm_param_2,
	.param .u64 _Z14vector_add_f32PKfS0_Pfm_param_3
)
{
	// !ref ptx-params +3
	ld.param.u64 	%rd2, [_Z14vector_add_f32PKfS0_Pfm_param_0];
	ld.param.u64 	%rd3, [_Z14vector_add_f32PKfS0_Pfm_param_1];
	ld.param.u64 	%rd4, [_Z14vector_add_f32PKfS0_Pfm_param_2];
	ld.param.u64 	%rd5, [_Z14vector_add_f32PKfS0_Pfm_param_3];
	// !ref ptx-index +5
	mov.u32 	%r1, %ctaid.x;
	mov.u32 	%r2, %ntid.x;
	mul.wide.u32 	%rd6, %r1, %r2;
	mov.u32 	%r3, %tid.x;
	cvt.u64.u32 	%rd7, %r3;
	add.s64 	%rd1, %rd6, %rd7;
	// !ref ptx-guard +1
	setp.ge.u64 	%p1, %rd1, %rd5;
	@%p1 bra 	$L__BB0_2;
	cvta.to.global.u64 	%rd8, %rd2;
	shl.b64 	%rd9, %rd1, 2;
	add.s64 	%rd10, %rd8, %rd9;
	cvta.to.global.u64 	%rd11, %rd3;
	add.s64 	%rd12, %rd11, %rd9;
	// !ref ptx-load +1
	ld.global.nc.f32 	%f1, [%rd12];
	ld.global.nc.f32 	%f2, [%rd10];
	// !ref ptx-add
	add.f32 	%f3, %f2, %f1;
	cvta.to.global.u64 	%rd13, %rd4;
	add.s64 	%rd14, %rd13, %rd9;
	// !ref ptx-store
	st.global.f32 	[%rd14], %f3;
$L__BB0_2:
	ret;
}
```

对照源码：

- [四个参数](#ptx-params)先从参数空间读进 `%rd2`–`%rd5`。
- [全局索引](#ptx-index)：`%ctaid.x`、`%ntid.x`、`%tid.x` 就是 `blockIdx.x`、`blockDim.x`、`threadIdx.x`；`mul.wide.u32` 把两个 32 位数乘成 64 位，对应源码里先转 `size_t` 再乘。
- [边界检查](#ptx-guard)：`setp.ge.u64` 算 `i >= n`，结果放进谓词寄存器 `%p1`，为真就跳到末尾的 `ret`。
- [两次读](#ptx-load)用 `ld.global.nc`：`.nc` 走只读缓存路径，编译器敢这么做，是因为 `a`、`b` 带了 `const` 和 `__restrict__`。然后[相加](#ptx-add)、[写回](#ptx-store)。
- `%r`、`%rd`、`%f`、`%p` 都是虚拟寄存器，想用多少用多少；真实寄存器到 ptxas 那一步才分配。

ptxas 把这段 PTX 汇编成 sm_80 的 SASS（末尾一条自跳转的 `BRA` 和几条 `NOP` 是对齐填充，不会执行，这里略去）：

```text title="vector_add_f32 的 SASS（sm_80）"
_Z14vector_add_f32PKfS0_Pfm:
 IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28]
 // !ref sass-index +3
 S2R R2, SR_TID.X
 IMAD.MOV.U32 R3, RZ, RZ, RZ
 S2R R5, SR_CTAID.X
 IMAD.WIDE.U32 R2, R5, c[0x0][0x0], R2
 // !ref sass-guard +2
 ISETP.GE.U32.AND P0, PT, R2, c[0x0][0x178], PT
 ISETP.GE.U32.AND.EX P0, PT, R3, c[0x0][0x17c], PT, P0
 @P0 EXIT
 IMAD.SHL.U32 R6, R2.reuse, 0x4, RZ
 SHF.L.U64.HI R0, R2, 0x2, R3
 ULDC.64 UR4, c[0x0][0x118]
 IADD3 R4, P0, R6.reuse, c[0x0][0x160], RZ
 IADD3 R2, P1, R6, c[0x0][0x168], RZ
 IADD3.X R5, R0.reuse, c[0x0][0x164], RZ, P0, !PT
 IADD3.X R3, R0, c[0x0][0x16c], RZ, P1, !PT
 // !ref sass-load +1
 LDG.E.CONSTANT R5, [R4.64]
 LDG.E.CONSTANT R2, [R2.64]
 IADD3 R6, P0, R6, c[0x0][0x170], RZ
 IADD3.X R7, R0, c[0x0][0x174], RZ, P0, !PT
 // !ref sass-fadd
 FADD R9, R2, R5
 // !ref sass-store
 STG.E [R6.64], R9
 EXIT
```

对照 PTX：

- [全局索引](#sass-index)：`S2R` 从特殊寄存器读出 `threadIdx.x`（`SR_TID.X`）和 `blockIdx.x`（`SR_CTAID.X`），一条 `IMAD.WIDE.U32` 算出 64 位的 `i`。PTX 里的四条指令在这里合成了一条乘加。
- 操作数里的 `c[0x0][…]` 是 constant bank 0：`c[0x0][0x0]` 是 `blockDim.x`；kernel 的四个参数 `a`、`b`、`c`、`n` 依次在 `0x160`、`0x168`、`0x170`、`0x178`，各 8 字节。[「两个必备的编译选项」一节](#4-两个必备的编译选项)里 `-Xptxas -v` 打印的 `cmem[0]` 就是这块。
- [边界检查](#sass-guard)：两条 `ISETP` 分别比较 `i` 的低 32 位和高 32 位，越界的线程直接 `EXIT`。
- [读](#sass-load)、[加](#sass-fadd)、[写](#sass-store)是 `LDG`、`FADD`、`STG`，`G` 表示 global memory；`LDG.E.CONSTANT` 就是 PTX 里的 `.nc`。
- 寄存器换成了真实的 `R0`–`R9`；ptxas 报告这个 kernel 一共用 12 个寄存器。

host 一路和 device 一路在两处接上：三尖括号被改写成调用一个同名的桩函数，桩函数里调 `cudaLaunchKernel`；fatbin 作为一段数据嵌进可执行文件，程序启动时由 `__cudaRegisterFatBinary` 交给 CUDA runtime。同一次编译的 host 汇编（x86-64）节选，`...` 处省略的是参数打包：

```text title="host 汇编节选：桩函数与 fatbin 注册（NVCC 12.6.2，x86-64）"
_Z14vector_add_f32PKfS0_Pfm:
        ...
        call    __cudaPopCallConfiguration
        ...
        call    cudaLaunchKernel
        ...
_ZL24__sti____cudaRegisterAllv:
        ...
        movl    $_ZL15__fatDeviceText, %edi
        call    __cudaRegisterFatBinary
        ...
        call    __cudaRegisterFunction
        ...
_ZL15__fatDeviceText:
        .long   1180844977
        .long   1
        .quad   fatbinData
```

把这些拼起来，就是可执行文件里 fatbin 的样子：

![-arch=sm_80 编出的可执行文件：fatbin 嵌在 .nv_fatbin 段里，装一份 sm_80 的 cubin 和一份 compute_80 的 PTX](/img/in-post/cuda-programming-model-and-first-kernel-fatbin-layout.svg)

**说明**：

- `__fatDeviceText` 的第一个字 1180844977 就是 0x466243B1，fatbin 包装头的魔数；后面是版本号 1 和指向 `fatbinData` 的指针。Linux 上包装头放在 `.nvFatBinSegment` 段，`fatbinData` 放在 `.nv_fatbin` 段。
- `-arch=sm_80` 的 fatbin 里有两样东西：sm_80 的 cubin 和 compute_80 的 PTX，为什么是这两样见下一节。
- 运行时 driver 从 fatbin 里挑：A100 有匹配的 cubin，直接加载其中的 SASS；H100（sm_90）找不到匹配的 cubin，driver 就把 PTX 当场编译成 sm_90 的 SASS，这叫即时编译（JIT）。完整的挑选规则在[「`compute_XX` 与 `sm_XX` 的区别，以及前向兼容」一节](#3-compute_xx-与-sm_xx-的区别以及前向兼容)。
- 想看一个可执行文件里装了什么：`cuobjdump --list-elf --list-ptx ./vector_add` 列出 cubin 和 PTX，`cuobjdump -sass ./vector_add` 反汇编出上面那样的 SASS。

### 2. `-arch`、`-gencode` 与 fatbin

`-arch=sm_80` 是最常用的写法，它是下面这条的缩写：

```bash title="-arch=sm_80 的完整写法"
nvcc -gencode arch=compute_80,code=sm_80 -gencode arch=compute_80,code=compute_80 ...
```

也就是：生成 sm_80 的 SASS，**同时**把 compute_80 的 PTX 也嵌进去。前者让 A100 直接运行，后者让更新的 GPU 可以 JIT。

如果只想要 SASS、不带 PTX（二进制更小、无 JIT 可能）：

```bash title="只生成 SASS、不嵌 PTX"
nvcc -gencode arch=compute_80,code=sm_80 ...
```

要同时支持多代硬件，就写多个 `-gencode`，得到一个包含多份 SASS 的 fatbin：

```bash title="多个 -gencode 得到 fatbin"
nvcc -gencode arch=compute_80,code=sm_80 \
     -gencode arch=compute_86,code=sm_86 \
     -gencode arch=compute_90,code=sm_90 \
     -gencode arch=compute_90,code=compute_90 \
     -o kernel kernel.cu
```

PyTorch 的 wheel 就是这样构建的（`TORCH_CUDA_ARCH_LIST` 环境变量控制列表），所以一个 wheel 能在从 Volta 到 Hopper 的 GPU 上运行。代价是编译时间和二进制体积随架构数线性增长——一个 CUTLASS 重的项目多加一个架构，编译时间可能多几十分钟。

### 3. `compute_XX` 与 `sm_XX` 的区别，以及前向兼容

**说明**：

- `compute_XX` 是**虚拟架构**，决定生成的 PTX 可以用哪些指令特性（比如 `compute_80` 才有 [`cp.async`](# "tip: 从 global memory 异步拷贝到 shared memory 的指令，拷贝期间线程可以继续执行，详见《GEMM——从 naive 到分块》") 和 BF16 的 [`mma`](# "tip: warp 级矩阵乘加指令，由 Tensor Core 执行，详见《Tensor Core、CUTLASS 与 CuTe》")）；
- `sm_XX` 是**真实架构**，决定 SASS 给哪一代 GPU 用。

`arch=compute_80,code=sm_80` 的意思是"按 compute_80 的特性集生成 PTX，再把它汇编成 sm_80 的机器码"。`code=compute_80` 则是"把 PTX 本身也放进 fatbin"。

兼容规则：

- **SASS 在同一大版本内向前兼容**：sm_80 的 cubin 可以在 sm_86（RTX 30 系）、sm_89（RTX 40 系 / L40）上运行，但不能在 sm_90（H100）上运行；
- **PTX 向前兼容**：compute_80 的 PTX 可以被更新的 driver JIT 成任何 ≥ sm_80 的 SASS，包括 H100 甚至更新的架构；
- 反过来都不行：compute_90 的 PTX 不能跑在 A100 上。

JIT 的代价是第一次加载时几秒到几十秒的编译（结果缓存在 `~/.nv/ComputeCache`，默认上限可用 `CUDA_CACHE_MAXSIZE` 调），以及 JIT 出的代码可能不如 ptxas 针对该架构离线编译的优——它不知道新架构的调度细节，也无法用新架构独有的指令。所以生产环境的做法是：为所有目标架构提供 SASS，再附一份最高版本的 PTX 兜底。

> [!NOTE] Java 经验参照：字节码与 PTX
> `javac` 产出的字节码不绑定某种 CPU，由 JVM 在运行时编成本机机器码；PTX 同样不绑定某一代 GPU，由 driver 在加载时编成这张卡的 SASS，所以一份 PTX 能跑在编译时还不存在的架构上。对不上的有两处：HotSpot 先解释执行、找出热点方法再编译，CUDA 没有解释执行这一档，PTX 必须先编成 SASS 才能运行，而 fatbin 里有匹配的 SASS 时根本不做 JIT；JIT 出的 SASS 默认写进磁盘上的 compute cache，之后的进程直接复用，driver 升级后才作废。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：运行时加载 kernel 的选择：有匹配的 SASS 直接加载，否则找兼容的 SASS，再否则 JIT 编译 PTX，都没有就报错
flowchart TD
    classDef ok fill:#dcfce7,stroke:#15803d
    classDef jit fill:#fef9c3,stroke:#a16207
    classDef bad fill:#fee2e2,stroke:#b91c1c
    A["<b>driver 打开 fatbin</b><br/>当前 GPU 是 sm_XX"] --> B{"有 sm_XX 的 SASS？"}
    B -->|"有"| C["直接加载，零开销"]:::ok
    B -->|"没有"| D{"有同一大版本、更低小版本的 SASS？<br/>例如 sm_80 cubin 跑在 sm_86 上"}
    D -->|"有"| C
    D -->|"没有"| E{"有 compute_YY ≤ XX 的 PTX？"}
    E -->|"有"| F["<b>JIT 编译 PTX → SASS</b><br/>• 首次几秒到几十秒，缓存到 ~/.nv/ComputeCache<br/>• 可能不如离线 ptxas 的代码优"]:::jit
    E -->|"没有"| G["cudaErrorNoKernelImageForDevice"]:::bad
```

一个常见的错误现象：在 H100 上运行一个只有 `-gencode arch=compute_80,code=sm_80`（没有 PTX）编出来的程序，会得到 `cudaErrorNoKernelImageForDevice`——"no kernel image is available for execution on the device"。

**架构专属目标 `sm_90a`。** 上面「PTX 向前兼容」有个前提：PTX 里只用了以后各代都支持的指令。从 Hopper 起，有些指令只属于某一代，NVIDIA 不承诺下一代还有。CUDA 12.0 为它们加了带 `a` 后缀的目标 `compute_90a` / `sm_90a`（a 指 architecture-specific），写法和普通目标一样，例如 `-gencode arch=compute_90a,code=sm_90a`：

| 目标 | 能用的指令 | 编出的代码能跑在哪 |
|---|---|---|
| `compute_90` / `sm_90` | Hopper 上以后各代也支持的部分，包括 TMA 的张量拷贝 `cp.async.bulk.tensor`、thread block cluster | `sm_90` 的 SASS 只在 sm_90 上；`compute_90` 的 PTX 可以 JIT 到 sm_90 及以后各代 |
| `compute_90a` / `sm_90a` | 上面全部，加上只属于 Hopper 的指令：warpgroup 级矩阵乘 `wgmma.mma_async`（WGMMA）、`setmaxnreg`（在 warp 组之间重新分配寄存器）、在 kernel 里改写 TMA 描述符的 `tensormap.replace` | 只在 sm_90 上（H100、H200、H20）。`compute_90a` 的 PTX 也不能 JIT 到 Blackwell |

Table: compute_90 / sm_90 与 compute_90a / sm_90a 的区别

**说明**：

- `a` 目标不向后兼容：它换来的是这一代独有的指令，代价是这份代码只能在这一代上跑。Blackwell 的 `sm_100a` 同理，它独有的是第五代 Tensor Core 的 `tcgen05` 指令；
- 源码里靠编译器宏区分：只有编 `sm_90a` 时才定义 `__CUDA_ARCH_FEAT_SM90_ALL`。CUTLASS v4.5.1 的 `include/cutlass/arch/config.h` 在 `__CUDA_ARCH__ == 900` 时打开 TMA 等 sm_90 功能，再有 `__CUDA_ARCH_FEAT_SM90_ALL` 才定义 `CUTLASS_ARCH_MMA_SM90A_ENABLED`，打开 WGMMA；只编了 `sm_90`，WGMMA 的 GEMM 就编不进去；
- vLLM v0.20.0 的 `CMakeLists.txt` 就是这样选目标的：Hopper 上的 CUTLASS 3.x scaled GEMM（`scaled_mm_c3x_sm90.cu`）只对 `9.0a` 编译，A100 等走另一套不用 WGMMA 的实现；
- CUDA 12.9 又加了 `f` 后缀（family-specific，如 `sm_100f`）：只用同一家族共有的指令，在同一家族的几种卡（如 10.x）之间可移植。vLLM v0.20.0 在 CUDA 13 及以上用 `10.0f`，以下仍按 `10.0a`、`10.1a`、`10.3a` 分别编。

### 4. 两个必备的编译选项

`-lineinfo` 让 SASS 带上源码行号映射，Nsight Compute 的 Source 视图与 `compute-sanitizer` 的报错都靠它。它**不**影响优化（不同于 `-G`，后者关闭所有优化、只用于单步调试），所以 benchmark 时也可以开着。

`--ptxas-options=-v`（或 `-Xptxas -v`）让 ptxas 打印每个 kernel 的资源用量：

```text title="-Xptxas -v 打印的资源用量（NVCC 12.6.2，Compiler Explorer）"
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z14vector_add_f32PKfS0_Pfm' for 'sm_80'
ptxas info    : Function properties for _Z14vector_add_f32PKfS0_Pfm
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 12 registers, used 0 barriers, 384 bytes cmem[0]
```

寄存器数随 CUDA 版本略有不同。要看的数字：

- **registers**：每线程用了多少寄存器，直接决定 occupancy 上限。每 SM 65536 个寄存器，一个用 R 个寄存器、T 个线程的 block 最多能驻留 $$\lfloor 65536 / (R \cdot T) \rfloor$$ 个（还受其他限制）。R = 12、T = 256 时这一项允许 21 个（按每 warp 256 个寄存器的分配粒度取整后是 16 个），远超 2048 线程上限对应的 8 个，不构成限制；R = 128 时只剩 2 个 block、512 线程，占 SM 容量的 25%。寄存器文件怎样按 warp 切分，见[《GPU 为什么这样设计》的「驻留」一节](/gpu-architecture-and-roofline.html#4-驻留2048-个线程64-个-warp32-个-block)。
- **cmem[0]**：constant bank 0 的用量。kernel 参数就放在这里，上一节 SASS 里的 `c[0x0][0x160]`–`c[0x0][0x178]` 读的就是它。
- **spill stores / loads**：寄存器不够时编译器把变量溢出到 local memory（实际在 L1/L2/HBM）。非零就要警惕，[《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html)会反复看这个数字。
- **stack frame**：非零通常意味着递归、大数组或未内联的函数调用。
- **smem**：静态 shared memory 用量。本篇的 kernel 不用 shared memory，所以输出里没有这一项；从[《共享内存与 reduction》](/shared-memory-reduction-and-softmax.html)开始会出现 `bytes smem`。

本系列所有 CUDA 示例的默认编译命令：

```bash title="本系列 CUDA 示例的默认编译命令"
nvcc -O3 -arch=sm_80 -lineinfo --ptxas-options=-v -o vector_add vector_add.cu
```

## 八、warp 的执行方式

### 1. 一条指令、32 个线程、一个 mask

warp 是硬件调度和执行的单位。一个 warp 调度器每个周期选出一个就绪的 warp，发射它的下一条指令，这条指令同时作用于 32 个线程的数据（SIMT，单指令多线程，见[《GPU 为什么这样设计》的「warp」一节](/gpu-architecture-and-roofline.html#1-warp32-个线程同一条指令各自的数据simt)）。每条指令带一个 32 位的 **active mask**，哪些 lane 真正执行这条指令由 mask 决定。

程序员写的是"每个线程做什么"，硬件执行的是"每个 warp 做什么"。两者一致的前提是 warp 内 32 个线程走的是同一条路径。当它们不一致时，就出现了**分支发散**（branch divergence）。

### 2. 分支发散的代价

```cpp title="奇偶 lane 分支发散"
if (threadIdx.x % 2 == 0) {
  x = f(x);       // 偶数 lane 执行，奇数 lane 被 mask 掉，但仍占用发射槽位
} else {
  x = g(x);       // 奇数 lane 执行，偶数 lane 被 mask 掉
}
```

| 阶段 | active mask（lane 31 … lane 0） | 有效 lane | 说明 |
| --- | --- | ---: | --- |
| if 之前 | `11111111 11111111 11111111 11111111` | 32/32 | |
| 执行 f 的所有指令 | `01010101 01010101 01010101 01010101` | 16/32 | 奇数 lane 旁观，但占用发射槽位 |
| 执行 g 的所有指令 | `10101010 10101010 10101010 10101010` | 16/32 | 偶数 lane 旁观 |
| 会合之后 | `11111111 11111111 11111111 11111111` | 32/32 | |

Table: 分支发散下各阶段的 active mask

总时间 = T(f) + T(g)。

warp 不能一半执行 `f`、一半执行 `g`；它会**两路都走**：先以 mask = 偶数 lane 执行 `f` 的所有指令，再以 mask = 奇数 lane 执行 `g` 的所有指令，最后在 `if` 之后重新会合（reconverge）。执行时间是两路之和，而每一路只有一半的 lane 在做有用功——等效吞吐减半。嵌套 `if` 或 `switch` 的分支数越多，损失越大；极端情况是 32 路各不相同，吞吐降为 1/32。

关键是**发散只发生在 warp 内部**。按 warp 边界对齐的分支没有代价：

```cpp title="按 warp 边界对齐的分支：无发散"
if (threadIdx.x < 32) { ... }        // warp 0 全走 if，其他 warp 全跳过：无发散
if ((threadIdx.x / 32) % 2 == 0) { ... }   // 偶数 warp 走、奇数 warp 不走：无发散
if (i < n) c[i] = a[i] + b[i];       // 只有最后一个 warp 可能发散，可忽略
```

所以 vector add 的边界检查几乎是免费的：$$2^{28}$$ 个元素里，只有 grid 末尾的一个 warp 可能有一部分 lane 被 mask。真正要警惕的是数据依赖的分支——按元素值决定走哪条路径——那是 warp 内每个 lane 各不相同的情形。[《共享内存与 reduction》](/shared-memory-reduction-and-softmax.html)的 reduction 和[《Attention Kernel——FlashAttention 与 PagedAttention》的「因果掩码在分块中的处理」一节](/attention-kernels-flashattention-and-pagedattention.html#2-因果掩码在分块中的处理)都会回到这个问题。

### 3. 独立线程调度：Volta 之后不能再假定 lockstep

Volta（sm_70）之前，一个 warp 的 32 个线程共用一个程序计数器（PC，下一条要执行的指令地址），步调完全一致，这叫 lockstep：任何一拍，32 个线程要么执行同一条指令，要么被 mask 掉。发散时，硬件用一个分支栈记下另一路和汇合点，一路走完再走另一路，到汇合点必定汇合。

从 Volta 开始，硬件给**每个线程**维护独立的 PC 和调用栈，这叫**独立线程调度**（Independent Thread Scheduling）。一个 warp 每拍仍然只发一条指令，但这条指令发给哪些线程，由调度器按 PC 把线程凑成一组来决定。下面两张图用 NVIDIA V100 白皮书（2017）「Independent Thread Scheduling」一节的例子：

```cpp title="Volta 前后对比用的发散代码"
if (threadIdx.x < 4) { A; B; }   // lane 0–3
else                 { X; Y; }   // lane 4–31
Z;
```

先看状态存在哪里。图里是 lane 0–3 正要执行 B 的那一刻：

![Volta 前后 warp 的执行状态（示意）：之前整个 warp 一个 PC、一个 mask、一个分支栈；之后每个线程有自己的 PC 和调用栈](/img/in-post/cuda-programming-model-and-first-kernel-its-state.svg)

**说明**：

- **Volta 之前**：整个 warp 只有一个 PC，当前是 B，active mask 只开 lane 0–3。else 一路（从 X 开始，lane 4–31）和汇合点 Z 压在分支栈里，if 一路走完才弹出来执行。分支栈的具体格式 NVIDIA 没有公开，图里是示意。
- **Volta 起**：每个 lane 记着自己走到了哪里，lane 0–3 在 B，lane 4–31 已经走到 Y。调度器每拍挑出 PC 相同的一组线程发射，两路因此可以交错推进。

再看同一段代码怎样执行：

![同一段发散代码在 Volta 前后的执行顺序：之前两路串行、if 之后必定汇合；之后两路可交错，要靠 __syncwarp() 显式汇合](/img/in-post/cuda-programming-model-and-first-kernel-its-timeline.svg)

**说明**：

- **Volta 之前**：先 A、B，再 X、Y，Z 一定由 32 个 lane 一起执行。
- **Volta 起，不加同步**：A、X、B、Y 可以交错（图里是一种可能的顺序）。编译器和硬件不保证在 Z 之前汇合，Z 可能被两组线程分两次执行。
- **Volta 起，Z 之前加 `__syncwarp()`**：32 个 lane 都到达这里才往下走，Z 又由全 warp 一起执行。

改成这样，是为了让一个 warp 内的线程能做生产者-消费者同步。例如 lane 0 在 if 一路里自旋，等 else 一路的 lane 5 写一个标志：Volta 之前，if 一路不走完，else 一路永远轮不到，程序死锁；Volta 起 lane 5 可以插进来执行，把标志写上。代价是：**编译器和硬件不再保证发散后的线程何时、是否会合。** 很多早期代码依赖 lockstep 做"warp 同步编程"，比如 shared memory reduction 的最后几步不加 `__syncthreads()`，理由是"反正同一个 warp 里的线程是同步的"。这种写法从"恰好正确"变成了"可能读到没写完的值"。

因此 CUDA 9 起所有 warp 级原语都换成了带 `_sync` 后缀、显式接收 mask 的版本：

```cpp title="带 _sync 后缀的 warp 级原语"
// mask 指明哪些 lane 参与；这些 lane 必须全部执行到这条指令，硬件会在此处把它们会合
v = __shfl_down_sync(0xffffffffu, v, 16);
unsigned ballot = __ballot_sync(0xffffffffu, pred);
__syncwarp();                     // 等价于 __syncwarp(0xffffffff)：warp 内的内存屏障 + 会合点
```

- `__shfl_down_sync(mask, v, 16)`：每个 lane 取回 lane 号比自己大 16 的那个 lane 的 `v`，数据在寄存器之间直接交换，不经过 shared memory。
- `__ballot_sync(mask, pred)`：每个 lane 投一票 `pred`，返回一个 32 位整数，第 k 位是 lane k 的票。

不带 `_sync` 的旧版本（`__shfl`、`__ballot`、`__any`）已被标记废弃并在新架构上移除。规则很简单：**凡是假定"warp 内其他线程已经执行到某处"的地方，都要有一个 `_sync` 原语或 `__syncwarp()` 把这个假定写出来。**

`__syncwarp(mask)` 的语义是：mask 中的所有 lane 到达这里之前谁也不能往下走，并且它们在此之前对 shared/global memory 的写入对彼此可见。它比 `__syncthreads()` 便宜得多——后者同步整个 block。

### 4. active mask 与部分 warp

mask 参数通常填 `0xffffffff`（全 warp），但要保证 32 个 lane 确实都会执行到那条指令。在边界处这不成立——最后一个 warp 可能只有一部分 lane 满足 `i < n`：

```cpp title="边界处 warp 级原语的 mask 处理"
// 错误：i >= n 的 lane 不会执行到 __shfl_down_sync，但 mask 说它们参与 → 未定义行为
if (i < n) { v = __shfl_down_sync(0xffffffffu, v, 1); }

// 半对：先用 ballot 算出真正会进入分支的 lane 集合，再作为 mask
unsigned mask = __ballot_sync(0xffffffffu, i < n);
if (i < n) { v = __shfl_down_sync(mask, v, 1); }
// 仍有问题：mask 只规定谁参与同步，不补上缺席 lane 的值。参与的最后一个 lane 要读
// lane+1，而 lane+1 不在 mask 里——取回的值是未定义的（Programming Guide 7.22）

// 正确：让全 warp 都执行 shuffle，越界 lane 用单位元参与，谁用结果由 i < n 决定
float v_all = (i < n) ? v : 0.0f;              // 越界 lane 带单位元（求和时是 0）
float got = __shfl_down_sync(0xffffffffu, v_all, 1);
if (i < n) v = got;
```

假设最后一个 warp 里只有 lane 0–27 满足 `i < n`，三种写法的区别：

![最后一个 warp 只有 lane 0–27 满足 i < n 时，__shfl_down_sync(mask, v, 1) 的三种写法](/img/in-post/cuda-programming-model-and-first-kernel-partial-warp-shfl.svg)

**说明**：

- **错误写法**错在 mask：它声明 32 个 lane 都参与，lane 28–31 却根本走不到这条指令。
- **半对写法**的 mask 是对的，问题在数据：`shfl_down` 让 lane 27 读 lane 28 的 `v`，而 lane 28 没有参与，读回的值没有定义。
- **正确写法**让 32 个 lane 都执行 shuffle，越界的 lane 带上不影响结果的值（求和时是 0），用不用结果再由 `i < n` 决定。

`__activemask()` 返回"此刻哪些 lane 恰好活跃"，看起来像是 mask 的现成答案，但它**不是**同步点：独立线程调度下，两个本应一起到达的 lane 可能一先一后，`__activemask()` 只报告先到的那些。用 `__ballot_sync` 在一个明确的会合点算 mask 才是正确做法。

对本篇的 vector add 这一切都用不上——它没有线程间通信。但[《共享内存与 reduction》](/shared-memory-reduction-and-softmax.html)的[「warp 级原语与原子操作」一章](/shared-memory-reduction-and-softmax.html#五warp-级原语与原子操作)会立刻用到。

## 九、调试 kernel

前面几章说明了 kernel 怎样执行，也留下了几处容易写错的地方：漏掉边界检查（第三章），线程之间没有同步（第八章）。这些错误大多不会当场报错。本章讲怎样把它们找出来。

这一章的工具输出取自 NVIDIA 手册（Compute Sanitizer 2026.4、CUDA-GDB 13.5），例子的源码也来自手册和它配套的示例仓库。

### 1. 从现象到工具

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：从现象到工具：先看是报错、结果不对，还是卡住
flowchart TB
    S["<b>kernel 有问题</b>"]
    S -->|"报错"| A["<b>先定位是哪个 kernel</b><br/>• CUDA_LAUNCH_BLOCKING=1<br/>• 报错停在真正出错的 launch 上"]
    S -->|"不报错，结果不对或时对时错"| B["<b>查线程之间的配合</b><br/>• 先跑 memcheck，排除越界<br/>• racecheck：漏了同步<br/>• initcheck：读了没写过的显存"]
    S -->|"卡住不动"| C["<b>接到进程上看</b><br/>• cuda-gdb -p<br/>• 哪个 kernel 在跑，停在哪里"]
    A --> A2["<b>再定位是哪个线程、哪一行</b><br/>• memcheck：越界、未对齐<br/>• 断言失败的信息里已经写明"]
    A2 -->|"重现不了"| D["<b>留下 GPU core dump</b><br/>• 出错时把现场写进文件<br/>• 事后用 cuda-gdb 打开"]
    B -->|"工具都没有报告"| E["<b>看中间值</b><br/>• printf<br/>• cuda-gdb 断点、单步"]
    classDef s fill:#eceff1,stroke:#607d8b
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    class S s
    class A,B,C a
    class A2,D,E b
```

第一步总是缩小到一个 kernel。[第六章](#六错误处理)讲过，错误要到下一个同步点才报出来，设 `CUDA_LAUNCH_BLOCKING=1` 之后，每次 launch 都等 kernel 做完，报错就停在出错的那一次。它只告诉你是哪个 kernel，不告诉你是哪个线程、哪一行，后面的工具接着回答这个问题。

### 2. `printf` 与 `assert`

kernel 里可以直接写 `printf`，每个线程各打印一次。grid 往往有几百万个线程，所以要加条件，只让关心的那一个打印：

```cpp title="只让一个线程打印"
if (blockIdx.x == 3 && threadIdx.x == 231)
  printf("i=%zu a=%f b=%f\n", i, a[i], b[i]);
```

输出先写进 GPU 上一块固定大小的缓冲区，到同步点才送回 CPU 显示。缓冲区写满以后会从头覆盖，打印得太多，留下来的只有最后一部分。

`assert` 也能在 kernel 里用。条件不成立时，它打印是哪个线程，然后停掉 kernel：

```text title="断言失败的输出（CUDA C++ Programming Guide 的例子）"
test.cu:19: void testAssert(): block: [0,0,0], thread: [0,0,0] Assertion `should_be_one` failed.
```

PyTorch 用它检查下标。拿一个下标 Tensor 去取数时，下标的值在显存里，CPU 不知道有没有越界，只能由 kernel 自己检查：

```cpp title="aten/src/ATen/native/cuda/IndexKernel.cu（v2.10.0，节选）"
int64_t index = *reinterpret_cast<int64_t*>(index_ptrs[i] + offsets[2]);
CUDA_KERNEL_ASSERT(-sizes[i] <= index && index < sizes[i] && "index out of bounds");
```

用 PyTorch 时遇到 `CUDA error: device-side assert triggered`，就是这类断言失败了。报错的 Python 行往往不是出错的那一行，要做两件事：

- **看 stderr 里 `Assertion ... failed` 那一行**：它写明了是哪个文件、违反了什么条件。最常见的原因是标签或 token id 超出了范围。
- **把同样的输入放到 CPU 上再跑一次**：CPU 版本会当场报错，信息也更完整。

断言失败和越界一样是粘性错误，之后的 CUDA 调用都会失败，要重启进程。

### 3. `compute-sanitizer`：越界的是哪个线程

用一个小一点的 vector add：$$n = 1000$$，每个 block 256 个线程，grid 取 4，一共 1024 个线程。如果漏掉 `if (i < n)`，最后 24 个线程就会越界：

![n = 1000、每个 block 256 个线程，去掉边界检查后，最后一个 block 有 24 个线程越界](/img/in-post/cuda-programming-model-and-first-kernel-debug-out-of-bounds.svg)

不用工具时，这个程序很可能正常结束。硬件按页检查地址，一页比 4000 字节大得多，`c` 后面的几十个字节在同一页里，硬件认为可以访问。被写坏的是旁边的数据，等到有人用它时才会发现不对。CPU 上越界一个字节也不崩溃，是同样的原因（[《工具链（中）》](/cpp-toolchain-part-2-debugging-and-sanitizers.html)）。

`compute-sanitizer` 是 NVIDIA 的检查工具，随 CUDA Toolkit 一起安装。它不用重新编译程序，在加载 kernel 时往每条访存指令前面插入检查代码，同时记下每一次 `cudaMalloc` 的地址和大小。访问的地址不属于任何一次分配，就报告。默认的检查项叫 `memcheck`：

```bash title="用 memcheck 检查越界"
nvcc -O3 -arch=sm_80 -lineinfo -o vector_add vector_add.cu    # -lineinfo：报告里带上源码行号
compute-sanitizer ./vector_add
```

一条报告有五部分内容。下面是手册里的例子，kernel 往一个写死的地址 `0x87654320` 写了 4 个字节：

```text title="memcheck 的报告（Compute Sanitizer 手册，memcheck_demo）"
========= Invalid __global__ write of size 4 bytes
=========     at out_of_bounds_function()+0xb0 in memcheck_demo.cu:39
=========     by thread (0,0,0) in block (0,0,0)
=========     Address 0x87654320 is out of bounds
=========     and is 137,179,965,340,896 bytes before the nearest allocation at 0x7cc43a800000 of size 1,024 bytes
=========         Device Frame: out_of_bounds_kernel()+0x30 in memcheck_demo.cu:44
=========     Saved host backtrace up to driver entry point at kernel launch time
=========         Host Frame: run_out_of_bounds() [0xadb6] in memcheck_demo
=========         Host Frame: main [0xae66] in memcheck_demo
```

- **做了什么**：往 global memory 写 4 个字节，也就是一个 `float` 或 `int`。
- **在哪一行**：`memcheck_demo.cu:39`。没有 `-lineinfo`，这里只有函数名和指令偏移。
- **是哪个线程**：block 和 block 内的线程编号。漏了边界检查时，出错的线程都在最后一个 block 里，看编号就能猜到原因。
- **离最近的分配有多远**：`before` 或 `after` 后面的字节数。差几个字节，多半是下标多算了一两个；差得很远，多半是指针本身不对，例如把 CPU 的地址传了进来。
- **从哪里调用**：`Device Frame` 是 GPU 上的调用关系，`Host Frame` 是 CPU 上发射这个 kernel 的位置。

默认情况下，查到越界之后，后面的 CUDA 调用都会失败，所以先修第一条，再重新跑。加了检查之后，kernel 会慢很多，数据量要缩小。

**越界了却不报，有两种情况**：

- **正好落进另一块分配**：几块显存的地址可能首尾相接，越过 `a` 的末尾就进了 `b`，对 memcheck 来说是合法的地址。加 `--padding 32`，每块分配后面会多留 32 字节，越界就能被发现。也可以在编译时加 `-fdevice-sanitize=memcheck`，让编译器记住每个指针来自哪一次分配。
- **PyTorch 的缓存分配器**：它一次申请一大块，再切给各个 Tensor，memcheck 只看得到那一大块。在 PyTorch 里检查时，要设 `PYTORCH_NO_CUDA_MEMORY_CACHING=1`，让每个 Tensor 单独申请。

### 4. 结果时对时错：漏了同步

下面的 kernel 用一个 block、128 个线程求和。每个线程先往 shared memory 写一个数，然后由线程 0 把 128 个数加起来：

```cpp title="漏了同步的求和（NVIDIA compute-sanitizer-samples 的 block_error.cu，节选）"
__shared__ int smem[NumThreads];          // NumThreads = 128

__global__ void sumKernel(int *data_in, int *sum_out)
{
    int tx = threadIdx.x;
    smem[tx] = data_in[tx] + tx;          // 第 41 行；data_in 全是 0

    if (tx == 0)
    {
        *sum_out = 0;
        for (int i = 0; i < NumThreads; ++i)
            *sum_out += smem[i];          // 第 51 行
    }
}
```

写和读之间少了一个 `__syncthreads()`。线程 0 在 warp 0 里，它开始求和时，其他 warp 可能还没有写完：

![线程 0 对 128 个数求和：漏掉 __syncthreads() 时，结果取决于其他 warp 写完没有](/img/in-post/cuda-programming-model-and-first-kernel-debug-race.svg)

这就是**竞争**：两个线程访问同一个地址，至少一个在写，中间没有同步。`racecheck` 专门查 shared memory 上的竞争：

```text title="racecheck 的报告（Compute Sanitizer 手册，路径裁短）"
$ compute-sanitizer --tool racecheck --racecheck-report analysis ./block_error
========= Error: Race reported between Write access at sumKernel(int *, int *)+0x90 in block_error.cu:41
=========     and Read access at sumKernel(int *, int *)+0x100 in block_error.cu:51 [508 hazards]
```

它给出了写和读各在哪一行，中间加上 `__syncthreads()` 就好了。508 是按字节数的：除了线程 0 自己，另外 127 个线程各写 4 个字节，127 × 4 = 508。

另外两个检查项查的是别的错误：

| 检查项 | 查什么 | 例子 |
|---|---|---|
| `memcheck`（默认） | 越界、未对齐；加 `--leak-check full` 还查没有释放的显存 | 漏了 `if (i < n)` |
| `racecheck` | shared memory 上的竞争 | 漏了 `__syncthreads()` |
| `initcheck` | 读了没有写过的显存 | `cudaMemset` 的大小按元素个数写，忘了乘 `sizeof(int)`，后面 3/4 没有清零 |
| `synccheck` | 同步函数用错 | `__syncthreads()` 写在 `if` 里，只有一部分线程执行到 |

Table: compute-sanitizer 的四个检查项

**说明**：

- **一次只能跑一项**，用 `--tool` 指定。先跑 `memcheck`，其余三项都不检查越界。
- **racecheck 不查 global memory**。两个 block 写同一个显存地址，它不会报告。
- **synccheck 查不到「少来了几个线程」**。[「active mask 与部分 warp」一节](#4-active-mask-与部分-warp)的第一种错误写法，是 mask 声明了 32 个线程，实际只来了一部分。对 `__syncwarp()` 的同类错误，手册写明它查不出来，只能查出反过来的情况：来了，却没有写进 mask。

怎样把这四项放进自动测试，见[《剖析、测试与贡献》](/kernel-profiling-testing-and-contribution.html#4-compute-sanitizertolerance-比对看不见的错误)。

### 5. `cuda-gdb`：停在某个线程上

工具没有报告，结果还是不对，就要看中间值。`cuda-gdb` 是能停在 GPU 代码里的 gdb，原来的命令都能用，GPU 相关的命令前面加 `cuda`。编译时加 `-g -G`：`-g` 给 CPU 代码加调试信息，`-G` 给 GPU 代码加调试信息，并且关掉优化。

手册的例子是一个 256 个线程的 kernel，每个线程把一个 8 位数的二进制位倒过来，写进 shared memory 的 `array`：

```text title="cuda-gdb 的一次会话（CUDA-GDB 手册，bitreverse，节选）"
$ nvcc -g -G bitreverse.cu -o bitreverse
$ cuda-gdb bitreverse
(cuda-gdb) break bitreverse
(cuda-gdb) run
[Switching focus to CUDA kernel 0, grid 1, block (0,0,0), thread (0,0,0), device 0, sm 0, warp 0, lane 0]
Breakpoint 2, bitreverse<<<(1,1,1),(256,1,1)>>> (data=0x110000) at bitreverse.cu:9
(cuda-gdb) info cuda threads
  BlockIdx ThreadIdx To BlockIdx ThreadIdx Count            Virtual PC      Filename  Line
*  (0,0,0)   (0,0,0)     (0,0,0) (255,0,0)   256 0x0000000000866400 bitreverse.cu     9
…
(cuda-gdb) print array[0]@12
$7 = {0, 128, 64, 192, 32, 160, 96, 224, 16, 144, 80, 208}
(cuda-gdb) cuda thread 170
[Switching focus to CUDA kernel 0, grid 1, block (0,0,0), thread (170,0,0), device 0, sm 0, warp 5, lane 10]
```

和 CPU 上的 gdb 相比，多出来的概念是**焦点**（focus）。同时停下来的线程有很多，`print`、`next` 作用在哪一个上，由焦点决定，用 `cuda block 1 thread 3` 这样的命令切换。

最后一行同时给出了两套编号。kernel、block、thread 是代码里的编号，sm、warp、lane 是它在硬件上的位置。线程 170 在 warp 5 的 lane 10，和[第三章](#5-block-在硬件上如何切成-warp)的算法一致：

![256 个线程的 block 里，焦点在线程 170，单步时整个 warp 5 一起前进](/img/in-post/cuda-programming-model-and-first-kernel-debug-focus.svg)

**单步的单位是 warp**，因为硬件就是以 warp 为单位执行的。`next` 让焦点所在 warp 里的活跃线程一起前进，其他 warp 不动。遇到 `__syncthreads()` 时例外：要等所有线程到齐，所以整个 block 都会往前走到它后面。

| 想知道什么 | 命令 |
|---|---|
| 有哪些 kernel 在跑，grid 和 block 多大 | `info cuda kernels` |
| 每个 warp 有哪些线程活跃、哪些走了另一条分支 | `info cuda warps`，看 Active 和 Divergent 两个 mask |
| 当前 warp 里每个线程走到了哪里 | `info cuda lanes` |
| 哪些线程在等同步 | `info cuda barriers` |
| 是 CPU 上哪里发射的 | `info cuda kernel_launch_backtrace` |

Table: cuda-gdb 里常用的查看命令

从 Python 进来也一样，用 `cuda-gdb --args python test.py` 启动。官方 wheel 里的 kernel 没有调试信息，能看到名字，看不到源码行；自己的扩展在编译选项里加上 `-g -G`，就能断到行。

`-G` 关掉了优化，线程的快慢会变，竞争类的错误可能就不出现了。这时改用 `-lineinfo`，保留优化，只是单步时会在源码行之间来回跳。

### 6. 停下的那一行，不一定是出错的那一行

在 `cuda-gdb` 里运行到越界访问，程序会停下来，并打印异常的名字：

```text title="一次非法地址异常（CUDA-GDB 手册，裁短）"
CUDA Exception: Warp Illegal Address
The exception was triggered at PC 0x555555c08620 (memexceptions_kernel.cu:17)
Thread 1 "memexceptions" received signal CUDA_EXCEPTION_14, Warp Illegal Address.
0x0000555555c08fb0 in exception_kernel<<<(1,1,1),(1,1,1)>>> (…) at memexceptions_kernel.cu:50
```

这里有两个行号。出错的是第 17 行，停下来时已经执行到第 50 行。访存指令发出去之后，warp 不等结果就继续执行，硬件过一会儿才发现地址不对。所以要看 `triggered at` 那一行；想看出错的指令，用 `disas $errorpc,+16`。

没有给出 `triggered at` 时，用 `autostep`。它让指定的几行自动单步执行，异常就能准确地停在出错的指令上：

```text title="对可疑的几行自动单步"
(cuda-gdb) autostep example.cu:16 for 3 lines
(cuda-gdb) run
```

### 7. 卡住了，或者重现不了

**卡住时，接到正在运行的进程上**：`cuda-gdb -p <pid>`，然后看哪个 kernel 在跑：

```text title="info cuda kernels（CUDA-GDB 手册）"
(cuda-gdb) info cuda kernels
  Kernel Parent Dev Grid Status   SMs Mask   GridDim  BlockDim      Name Args
*      1      -   0    2 Active 0x00ffffff (240,1,1) (128,1,1) acos_main parms=...
```

列表是空的，说明 GPU 上没有活在跑，问题在 CPU 一侧，用 `py-spy` 或 gdb 看 CPU 的栈。一直是同一个 kernel，它要么有死循环，要么在等别人，多卡通信的 kernel 等对方的数据时就是这样。接上去之后，进程会暂停，看完用 `detach` 放开。权限的要求和 gdb 一样，见[《工具链（中）》](/cpp-toolchain-part-2-debugging-and-sanitizers.html#6-其他进入方式attach-与-cuda)。

**重现不了时，让程序出错的那一刻留下 GPU core dump**。它和 CPU 的 core dump 是一回事，把出错时 GPU 的寄存器和显存写进文件：

```bash title="出错时留下 GPU core dump"
export CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1
export CUDA_COREDUMP_FILE="/data/dump/gpu.%h.%p"            # %h 是主机名，%p 是进程号
export CUDA_COREDUMP_GENERATION_FLAGS="skip_global_memory"  # 不写显存内容，文件小得多
python serve.py
```

```text title="事后打开"
(cuda-gdb) target cudacore /data/dump/gpu.node1.1234
```

- **打开它不需要 GPU**，在普通的开发机上就能看是哪个 kernel、哪个线程、哪一行。
- **文件可能很大**。推理服务常常占着几十 GB 显存，全部写出来又慢又占地方。只想知道错在哪里，加 `skip_global_memory`；要看 Tensor 的内容，就不能加。
- **有代价**。手册提示，打开之后即使没有出错，性能也可能受影响，所以排查时再开。

还有一个办法是设 `CUDA_DEVICE_WAITS_ON_EXCEPTION=1`，出错时进程不退出，停在那里等 `cuda-gdb` 接上来。

> [!NOTE] Java 经验参照：heap dump 与 GPU core dump
> `-XX:+HeapDumpOnOutOfMemoryError` 让 JVM 在内存不足时留下堆的快照，事后用 MAT 分析，不必守着进程等它重现。GPU core dump 的用法一样：提前设好开关，出错时自动写文件，换一台机器打开。不同的是 JVM 的堆里有类型信息，能看到每个对象；GPU core dump 里只有寄存器和字节，要对应到变量，得靠编译时的 `-G`，只有 `-lineinfo` 则能对应到源码行。

## 十、第一个 kernel 的测量

### 1. 先算理论：3 GiB 要多久

取 $$n = 2^{28}$$ 个 float。每个数组 $$2^{28} \times 4 = 2^{30}$$ 字节 = 1 GiB；两读一写，总流量 3 GiB $$\approx 3.22 \times 10^9$$ 字节。A100 标称 2.0 TB/s：

$$
T_{\min} = \frac{3 \times 2^{30}}{2.0 \times 10^{12}} \approx 1.61\ \text{ms}
$$

按 3 GB 粗算是 1.5 ms，按精确的 3 GiB 是 1.6 ms；本文后面以"约 1.5–1.6 ms"称之。这是任何实现都不可能突破的下界，因为这 3 GiB 每个字节都必须经过 HBM 一次。

BF16 版本每个数组 512 MiB、总流量 1.5 GiB，下界约 0.8 ms。FLOPs 是 $$2^{28}$$ 次加法 = 0.27 GFLOP，在 19.5 TFLOPS 的 FP32 CUDA Core 上只需 14 µs，与访存时间相差两个数量级——Roofline 的判断再一次得到确认：算力无关紧要，只看字节。

### 2. L2 flush 为什么必要

A100 有 40 MB L2（HBM 和 SM 之间的一级共享缓存，详见[《GPU 为什么这样设计》的「内存层次」一章](/gpu-architecture-and-roofline.html#五内存层次容量带宽延迟)）。如果 benchmark 的工作集小于 40 MB（比如 $$n = 2^{20}$$ 的 float 数组，三个共 12 MB），第一次运行把数据从 HBM 搬进 L2，**第二次及以后的运行直接命中 L2**——L2 带宽是 HBM 的数倍，测出的"带宽"会远超 2.0 TB/s，是虚高的。而在真实工作负载里，一个 elementwise kernel 的输入通常是上一个 kernel 刚写出来的、可能在 L2 里也可能不在，取决于中间隔了多少其他 kernel——最保守、最可复现的假设是**不在**。

以 $$n = 2^{20}$$、工作集 12 MB 为例，连续几次计时：

![L2 flush 的作用（示意）：工作集 12 MB 小于 40 MB 的 L2，不 flush 时第二次起读的是 L2；每次先写 128 MB 才能每次都从 HBM 读](/img/in-post/cuda-programming-model-and-first-kernel-l2-flush.svg)

解决方法：在每次计时迭代之前，对一块**至少 2 倍 L2 大小**的缓冲区做一次 `cudaMemsetAsync`，把 L2 里的旧数据全部逐出。A100 取 128 MB（H100 L2 是 50 MB，128 MB 同样够用）。memset 在同一 stream 上排在 kernel 之前，`start` event 记录在 memset 之后，所以它的时间不会被算进去。

一次计时迭代在 stream 上的布置：

![一次计时迭代在 stream 上的布置](/img/in-post/2026-05-12-cuda-programming-model-and-first-kernel-timing-iteration.svg)

重复 N 次，取中位数；之前先跑几次 warmup（触发 JIT / 模块加载、让频率爬上来；源码默认 `N = iters = 100`、`warmup = 10`）。

本篇 $$n = 2^{28}$$ 的工作集是 3 GiB，远大于 L2，flush 与否差别不大；但脚手架要通用到本系列直到[《剖析、测试与贡献——把 kernel 做成产品》](/kernel-profiling-testing-and-contribution.html)的所有 kernel，其中很多（RMSNorm 一行 16 KiB、decode 阶段的小 GEMM）工作集都在 L2 以内，flush 是必需的。`triton.testing.do_bench` 默认也做同样的事。

### 3. 完整的 C++ 程序与 `bench` 脚手架

`bench(fn, warmup, iters, flush_l2)` 是本篇留给后面所有篇复用的计时函数，核心是下面两个函数：

```cpp title="flush_l2 与 bench：计时脚手架的核心"
// 对一块 128 MB（≥ 2 × A100 L2）的缓冲区做 memset，把 L2 中的数据全部逐出。
static void flush_l2(cudaStream_t stream) {
  static void* buf = nullptr;
  static const size_t bytes = 128u << 20;
  if (buf == nullptr) CUDA_CHECK(cudaMalloc(&buf, bytes));
  // !ref flush-memset
  CUDA_CHECK(cudaMemsetAsync(buf, 0, bytes, stream));
}

// fn(stream) 负责在给定 stream 上发射待测 kernel。返回中位数毫秒。
template <typename Fn>
float bench(Fn&& fn, int warmup = 10, int iters = 100, bool flush = true,
            cudaStream_t stream = 0) {
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  // !ref bench-warmup +2
  for (int i = 0; i < warmup; ++i) fn(stream);
  CUDA_CHECK(cudaGetLastError());                 // 捕获 launch 配置错误
  CUDA_CHECK(cudaStreamSynchronize(stream));      // 捕获 warmup 中的异步错误

  std::vector<float> times(iters);
  for (int i = 0; i < iters; ++i) {
    // !ref bench-record +4
    if (flush) flush_l2(stream);
    CUDA_CHECK(cudaEventRecord(start, stream));
    fn(stream);
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&times[i], start, stop));
  }
  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  // !ref bench-median +1
  std::sort(times.begin(), times.end());
  return times[iters / 2];
}
```

完整程序还包括 FP32 与 BF16 两个 kernel、`CUDA_CHECK`、`main` 里的分配、拷贝和正确性抽查，复现时直接编译：

<details markdown="1"><summary>展开完整程序 vector_add.cu（约 140 行）</summary>

```cpp title="vector_add.cu：完整程序与 bench 脚手架"
// vector_add.cu
// nvcc -O3 -arch=sm_80 -lineinfo --ptxas-options=-v -o vector_add vector_add.cu
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err_ = (call);                                                 \
    if (err_ != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(err_),  \
              __FILE__, __LINE__, cudaGetErrorString(err_));                   \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// ---------------------------------------------------------------- kernels
__global__ void vector_add_f32(const float* __restrict__ a,
                               const float* __restrict__ b,
                               float* __restrict__ c, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

__global__ void vector_add_bf16(const __nv_bfloat16* __restrict__ a,
                                const __nv_bfloat16* __restrict__ b,
                                __nv_bfloat16* __restrict__ c, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) c[i] = __hadd(a[i], b[i]);
}

__global__ void f32_to_bf16(const float* __restrict__ in,
                            __nv_bfloat16* __restrict__ out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2bfloat16(in[i]);
}

// ---------------------------------------------------------------- bench
// 对一块 128 MB（≥ 2 × A100 L2）的缓冲区做 memset，把 L2 中的数据全部逐出。
static void flush_l2(cudaStream_t stream) {
  static void* buf = nullptr;
  static const size_t bytes = 128u << 20;
  if (buf == nullptr) CUDA_CHECK(cudaMalloc(&buf, bytes));
  CUDA_CHECK(cudaMemsetAsync(buf, 0, bytes, stream));
}

// fn(stream) 负责在给定 stream 上发射待测 kernel。返回中位数毫秒。
template <typename Fn>
float bench(Fn&& fn, int warmup = 10, int iters = 100, bool flush = true,
            cudaStream_t stream = 0) {
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  for (int i = 0; i < warmup; ++i) fn(stream);
  CUDA_CHECK(cudaGetLastError());                 // 捕获 launch 配置错误
  CUDA_CHECK(cudaStreamSynchronize(stream));      // 捕获 warmup 中的异步错误

  std::vector<float> times(iters);
  for (int i = 0; i < iters; ++i) {
    if (flush) flush_l2(stream);
    CUDA_CHECK(cudaEventRecord(start, stream));
    fn(stream);
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&times[i], start, stop));
  }
  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  std::sort(times.begin(), times.end());
  return times[iters / 2];
}

// ---------------------------------------------------------------- main
int main() {
  const size_t n = size_t(1) << 28;                        // 2^28 个元素
  const size_t bytes_f32 = n * sizeof(float);              // 1 GiB
  const size_t bytes_bf16 = n * sizeof(__nv_bfloat16);     // 512 MiB

  // host 侧初始化
  std::vector<float> h_a(n), h_b(n), h_c(n);
  for (size_t i = 0; i < n; ++i) {
    h_a[i] = (float)(i % 1024) * 0.001f;
    h_b[i] = 1.0f;
  }

  float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
  CUDA_CHECK(cudaMalloc(&d_a, bytes_f32));
  CUDA_CHECK(cudaMalloc(&d_b, bytes_f32));
  CUDA_CHECK(cudaMalloc(&d_c, bytes_f32));
  CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes_f32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes_f32, cudaMemcpyHostToDevice));

  const int block = 256;
  const unsigned grid = (unsigned)((n + block - 1) / block);   // 1,048,576 个 block

  // ---- FP32
  float ms_f32 = bench([&](cudaStream_t s) {
    vector_add_f32<<<grid, block, 0, s>>>(d_a, d_b, d_c, n);
  });
  double traffic_f32 = 3.0 * (double)bytes_f32;                // 两读一写
  printf("f32  n=2^28: %.3f ms  %.0f GB/s  (理论下界 %.3f ms @ 2.0 TB/s)\n",
         ms_f32, traffic_f32 / (ms_f32 * 1e-3) / 1e9, traffic_f32 / 2.0e12 * 1e3);

  // 正确性抽查：步长要与输入的周期 1024 互质，否则 64 个点全落在 i % 1024 == 0、
  // 输入恒为 0 + 1，一个输出常量 1 的错 kernel 也能通过；再补上末尾几个元素
  CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bytes_f32, cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < n; i += n / 64 + 7) {
    if (h_c[i] != h_a[i] + h_b[i]) {
      fprintf(stderr, "mismatch at %zu: %f vs %f\n", i, h_c[i], h_a[i] + h_b[i]);
      return EXIT_FAILURE;
    }
  }

  // ---- BF16：在 device 上把 FP32 输入转成 BF16
  __nv_bfloat16 *d_a16 = nullptr, *d_b16 = nullptr, *d_c16 = nullptr;
  CUDA_CHECK(cudaMalloc(&d_a16, bytes_bf16));
  CUDA_CHECK(cudaMalloc(&d_b16, bytes_bf16));
  CUDA_CHECK(cudaMalloc(&d_c16, bytes_bf16));
  f32_to_bf16<<<grid, block>>>(d_a, d_a16, n);
  f32_to_bf16<<<grid, block>>>(d_b, d_b16, n);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  float ms_bf16 = bench([&](cudaStream_t s) {
    vector_add_bf16<<<grid, block, 0, s>>>(d_a16, d_b16, d_c16, n);
  });
  double traffic_bf16 = 3.0 * (double)bytes_bf16;
  printf("bf16 n=2^28: %.3f ms  %.0f GB/s  (理论下界 %.3f ms @ 2.0 TB/s)\n",
         ms_bf16, traffic_bf16 / (ms_bf16 * 1e-3) / 1e9, traffic_bf16 / 2.0e12 * 1e3);

  CUDA_CHECK(cudaFree(d_a));   CUDA_CHECK(cudaFree(d_b));   CUDA_CHECK(cudaFree(d_c));
  CUDA_CHECK(cudaFree(d_a16)); CUDA_CHECK(cudaFree(d_b16)); CUDA_CHECK(cudaFree(d_c16));
  return 0;
}
```

</details>

**说明**：

- **[warmup](#bench-warmup)**：第一次 launch 包含上下文初始化、模块加载（可能触发 JIT）、GPU 从低功耗状态升频等一次性开销，可能比稳态慢几倍到几十倍。10 次 warmup 足以进入稳态。
- **[中位数](#bench-median)而不是平均值**：GPU 计时的噪声是单边的——偶尔会有某次迭代因为时钟调整、其他进程抢占等原因慢很多，几乎不会有异常快的。平均值被这些离群点拉高，中位数不受影响。报告分布（最小值、中位数、P90）比一个数更好，[《剖析、测试与贡献》的「benchmark 方法」一章](/kernel-profiling-testing-and-contribution.html#九benchmark-方法)会回到这个话题。
- **[event 记录在 flush 之后](#bench-record)**：[flush](#flush-memset) 是对 128 MB 缓冲区的一次 `cudaMemsetAsync`，和 kernel 排在同一条 stream 上；`start` 记在它之后，memset 的时间不计入。
- **只在 warmup 后同步一次**：`cudaEventSynchronize(stop)` 每次迭代都会等 GPU，本身就是同步点，能捕获异步错误；额外的 `cudaStreamSynchronize` 只是让 warmup 阶段的错误更早暴露。
- **完整程序里的 BF16 版本用 `__hadd`**：`cuda_bf16.h` 提供的 BF16 加法内建函数；在 sm_80 及以上是原生指令，在更老的架构上会展开成 FP32 转换再加。PyTorch 和 vLLM 的 BF16 elementwise 通常先转 float 计算再转回去，精度更好，[《访存合并与 elementwise kernel》的「`float4`、`__nv_bfloat162` 与 `int4`」一节](/memory-coalescing-and-elementwise-kernels.html#2-float4__nv_bfloat162-与-int4)会讨论两者的选择。

### 4. Python/PyTorch 侧的等价脚手架

同一个 kernel 用 `torch.utils.cpp_extension.load_inline` 接进 PyTorch，用 `torch.cuda.Event` 计时。这是本系列后面测试正确性（`torch.testing.assert_close`）与对照 PyTorch 自带算子的标准方式。

PyTorch 一侧的关键是把 kernel 包成一个接收 Tensor 的 C++ 函数：

```cpp title="vector_add：PyTorch 扩展里的 launch 函数"
torch::Tensor vector_add(torch::Tensor a, torch::Tensor b) {
  // !ref ext-check +1
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(a.device() == b.device(), "inputs must be on the same device");
  // !ref ext-guard
  const c10::cuda::CUDAGuard guard(a.device());   // 多卡时把当前 device 切到输入所在卡
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(a.scalar_type() == torch::kBFloat16 && b.scalar_type() == torch::kBFloat16,
              "inputs must be bf16");
  TORCH_CHECK(a.sizes() == b.sizes(), "shape mismatch");
  auto c = torch::empty_like(a);
  size_t n = a.numel();
  if (n == 0) return c;
  const int block = 256;
  const unsigned grid = (unsigned)((n + block - 1) / block);
  // !ref ext-stream +1
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  vector_add_bf16<<<grid, block, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(a.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(c.data_ptr<at::BFloat16>()), n);
  // !ref ext-launch-check
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return c;
}
```

**说明**：

- [检查输入](#ext-check)用 `TORCH_CHECK`：条件不成立就抛出带说明的 Python 异常，而不是让 kernel 读到错误的数据。
- [`CUDAGuard`](#ext-guard) 把当前 device 切到输入所在的卡，多卡时 kernel 才会发到对的 GPU 上。
- [取当前 stream 并传给 launch](#ext-stream)，原因见[「默认 stream 与其他 stream 的同步」一节](#3-默认-stream-与其他-stream-的同步)。
- [`C10_CUDA_KERNEL_LAUNCH_CHECK()`](#ext-launch-check) 相当于 `CUDA_CHECK(cudaGetLastError())`，出错时抛出 C++ 异常。

完整脚本还包括 `load_inline` 编译、Python 版的 `bench` 和与 `torch.add` 的对照：

<details markdown="1"><summary>展开完整脚本 bench_vector_add.py（约 90 行）</summary>

```python title="bench_vector_add.py：load_inline 与 torch.cuda.Event"
# bench_vector_add.py
import torch
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

__global__ void vector_add_bf16(const __nv_bfloat16* __restrict__ a,
                                const __nv_bfloat16* __restrict__ b,
                                __nv_bfloat16* __restrict__ c, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) c[i] = __hadd(a[i], b[i]);
}

torch::Tensor vector_add(torch::Tensor a, torch::Tensor b) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(a.device() == b.device(), "inputs must be on the same device");
  const c10::cuda::CUDAGuard guard(a.device());   // 多卡时把当前 device 切到输入所在卡
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(a.scalar_type() == torch::kBFloat16 && b.scalar_type() == torch::kBFloat16,
              "inputs must be bf16");
  TORCH_CHECK(a.sizes() == b.sizes(), "shape mismatch");
  auto c = torch::empty_like(a);
  size_t n = a.numel();
  if (n == 0) return c;
  const int block = 256;
  const unsigned grid = (unsigned)((n + block - 1) / block);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  vector_add_bf16<<<grid, block, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(a.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(c.data_ptr<at::BFloat16>()), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return c;
}
"""
cpp_src = "torch::Tensor vector_add(torch::Tensor a, torch::Tensor b);"

# 目标架构由 PyTorch 根据当前 GPU（或 TORCH_CUDA_ARCH_LIST）自动加 -gencode，不要再手动传 -arch
mod = load_inline(
    name="vector_add_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["vector_add"],
    extra_cuda_cflags=["-O3", "-lineinfo"],
    verbose=False,
)


def bench(fn, warmup=10, iters=100, flush_l2=True):
    """返回中位数毫秒。与 C++ 版 bench 语义一致。"""
    flush_buf = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        if flush_l2:
            flush_buf.zero_()          # 在当前 stream 上排队，起 L2 flush 作用
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


if __name__ == "__main__":
    n = 1 << 28
    a = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, device="cuda", dtype=torch.bfloat16)

    c = mod.vector_add(a, b)
    torch.testing.assert_close(c, a + b)      # bf16 默认 rtol=1.6e-2, atol=1e-5

    traffic = 3 * n * a.element_size()        # 两读一写，字节
    for name, fn in [("ours", lambda: mod.vector_add(a, b)),
                     ("torch.add", lambda: torch.add(a, b))]:
        ms = bench(fn)
        print(f"{name:10s} {ms:.3f} ms  {traffic / (ms * 1e-3) / 1e9:.0f} GB/s"
              f"  (lower bound {traffic / 2.0e12 * 1e3:.3f} ms @ 2.0 TB/s)")
```

</details>

`torch.testing.assert_close` 对 BF16 的默认容差是 rtol = 1.6e-2、atol = 1e-5。这里两边都是单次 BF16 加法（`torch.add` 内部先转 float 再舍回 BF16，`__hadd` 在 sm_80 上直接做 BF16 加法并舍入），结果按 IEEE 舍入到最近的 BF16，通常逐位相同；即使因为舍入路径差异有 1 [ulp](# "tip: unit in the last place，最后一位有效数字的一个单位，即相邻两个可表示浮点数的间距") 的不同，也远在容差内。

也可以直接用 `triton.testing.do_bench(fn, warmup=..., rep=...)`，它内部做的事和上面的 `bench` 一样（默认也用 256 MB 的缓冲区 flush L2），并支持返回分位数。

### 5. 结果应该落在哪里，为什么跑不满

理论下界 1.6 ms、带宽 2.0 TB/s。读者在 A100 上跑上面的程序，FP32 版本的中位数估计会落在 **1.8–2.0 ms**，等效带宽 **1.6–1.8 TB/s**，即标称值的 **80–90%**；BF16 版本字节减半，估计在 0.9–1.0 ms。`torch.add` 会稍好一点，因为 ATen 的 elementwise kernel 做了向量化访存（[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)的主题）。差距去了哪里，可以分成四个部分。先把几个时间画在一条轴上：

![FP32 vector add（3 GiB）在 A100 上的时间：理论下界 1.61 ms、实际屋顶 1.74–1.84 ms、估计 1.8–2.0 ms（示意）](/img/in-post/cuda-programming-model-and-first-kernel-gap-sources.svg)

下面逐个说明四个来源：

**（1）可达带宽本身低于标称值。** 2.0 TB/s 是 HBM 接口的峰值数据率。DRAM 需要周期性刷新（refresh），行切换有时序约束，读写方向切换（read-write turnaround）有惩罚，每个事务还带协议开销。这些让**任何 kernel** 都只能达到标称值的约 **85–92%**——这就是"可达带宽"（achievable bandwidth）。用 [`nvbandwidth`](# "tip: NVIDIA 开源的带宽测试工具，测 host 与 device 之间、device 内部、多卡之间各种拷贝方式的实际带宽") 或简单的 `cudaMemcpyDeviceToDevice` 测出的设备内拷贝带宽就是这个数字，它才是 elementwise kernel 应当对照的实际屋顶。以 1.75–1.85 TB/s 计，3 GiB 的实际下界是 1.74–1.84 ms。**所以一个跑到 1.8 ms 的 vector add 已经几乎贴着实际屋顶了**——这是本篇最重要的一个校准。

**（2）launch 开销与尾部效应。** 一次 kernel launch 从 GPU 收到命令到第一个 warp 开始执行有几微秒的延迟；kernel 末尾，最后一波 block 结束时 SM 逐渐空闲，硬件不能瞬间填满——这叫尾部效应（tail effect）。两者合计在几微秒到十几微秒量级，对一个 1.6 ms 的 kernel 只占 1% 以下；但对一个 10 µs 的小 kernel（decode 阶段的典型情形）就是 50%。这是为什么小 kernel 永远跑不出高带宽、也是为什么融合（[《访存合并与 elementwise kernel》的「融合：90% 之后」一章](/memory-coalescing-and-elementwise-kernels.html#七融合90-之后)、[《量化与融合 kernel》](/quantization-and-fused-kernels.html)）重要。

**（3）grid 太小时 SM 未填满。** 本篇 grid 有一百万个 block，不存在这个问题。但如果 $$n$$ 只有 $$10^5$$，grid 只有 400 个 block，每个 SM 摊到不到 4 个 block、不到 1024 线程——占 SM 容量的一半，在飞的访存请求数不够，带宽自然上不去。[《GPU 为什么这样设计——硬件结构与 Roofline》](/gpu-architecture-and-roofline.html)的[「延迟隐藏靠 warp 切换，而不是乱序执行」一节](/gpu-architecture-and-roofline.html#2-延迟隐藏靠-warp-切换而不是乱序执行)讲的"GPU 靠并发隐藏延迟"在这里变成了具体的数字：一个 SM 要维持接近满带宽，需要足够多的字节在飞（bytes in flight ≈ 带宽 × 延迟；2 TB/s × 约 600 ns 的 HBM 延迟 ≈ 1.2 MB，摊到 108 个 SM 每个约 11 KB），每线程只发一个 4 字节的读请求时，需要几千个线程同时驻留才能凑够。

**（4）每线程一个元素，warp 数不足以隐藏延迟。** 这与（3）相关但不同。即使 grid 足够大，每个线程的工作也只是"读 8 字节、写 4 字节、结束"。一个 warp 发出加载请求后要等约几百个周期才能拿到数据，期间调度器必须切到别的 warp；而每个 warp 从开始到结束只发三条访存指令，warp 的生命周期太短，调度器频繁地在 block 退出和新 block 进驻之间切换，SM 的实际并发访存量达不到上限。解决方法是让每个线程做更多事：用 `float4` 一次读 16 字节（向量化访存），用 grid-stride loop 让一个线程处理多个元素。这两个手段是[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)的主线，它们能把 elementwise kernel 从 80% 推到可达带宽的 95% 以上。

| 来源 | 在本篇 FP32、$$n = 2^{28}$$ 上的量 | 能否消除 | 怎么处理 |
|---|---|---|---|
| （1）可达带宽低于标称 | 屋顶从 2.0 降到约 1.75–1.85 TB/s，下界从 1.61 ms 变成 1.74–1.84 ms | 不能，任何 kernel 都有 | 对照实测的设备内拷贝带宽，而不是标称值 |
| （2）launch 与尾部 | 几到十几 µs，不到 1% | 只能摊薄 | 融合，减少 kernel 个数 |
| （3）grid 太小 | 一百万个 block，不存在 | 能 | grid 远多于 SM 数，或用 grid-stride loop |
| （4）每线程工作量太小 | 可消除部分里最大的一块 | 能 | `float4` 向量化 + grid-stride loop |

Table: vector add 没跑满带宽的四个来源

回到核心问题：**vector add 的五行 kernel 跑出了理论带宽的 80–90%，没跑满的部分主要是 DRAM 本身的物理开销（不可消除）、加上每线程一个元素造成的访存并发不足（《访存合并与 elementwise kernel》消除）。** 一个只有五行的 kernel 能到这个水平，是因为它的访存模式恰好是理想的：warp 内 32 个线程读 32 个相邻的 float，正好是 128 字节一条 [cache line](# "tip: 缓存与内存之间搬运数据的最小单位；A100 的 L1 / L2 cache line 是 128 字节，分成 4 个 32 字节的 sector")。[《访存合并与 elementwise kernel》的「一个 warp 的内存请求发生了什么」一章](/memory-coalescing-and-elementwise-kernels.html#二一个-warp-的内存请求发生了什么)会说明这个"恰好"背后的规则，以及打破它的代价。

## 十一、本文小结

### 1. 要点回顾

- CUDA 程序跨两个处理器与两个地址空间。`__global__` 函数是 kernel，描述单个线程的工作；host 用 `<<<grid, block, shmem, stream>>>` 发射，launch 立即返回。
- 线程按 grid → block → thread 三层组织；全局索引 $$i = \text{blockIdx.x} \cdot \text{blockDim.x} + \text{threadIdx.x}$$，边界检查不可省。block 取 32 的倍数、常用 128–256；grid = ceil(n / block)。
- block 被线性化后每 32 个线程切成一个 warp，`x` 是变化最快的维度；二维 block (16, 16) 的一个 warp 跨两行。
- `cudaMemcpy` 没有 pageable / pinned 参数，runtime 按 host 指针判断；pageable 内存要先拷进 driver 的 pinned staging buffer 再 DMA。
- `cudaMalloc/cudaFree` 慢且 `cudaFree` 隐含同步，所以 PyTorch 用 Caching Allocator。
- stream 是有序队列，event 是 GPU 侧时间戳；不指定 stream 的工作进入 legacy 默认 stream，它与阻塞式 stream 互相等待，PyTorch 扩展里要传 `getCurrentCUDAStream()`；用 event 计时，不要用 CPU 时钟；`cudaDeviceSynchronize` 打断 CPU-GPU 流水，只在调试与 benchmark 里用。
- 异步错误在下一次同步点才报出、且粘性不可恢复；每个 CUDA 调用包 `CUDA_CHECK`，launch 后查 `cudaGetLastError`，调试用 `CUDA_LAUNCH_BLOCKING=1` 定位到 kernel。
- nvcc 分离编译 host 与 device；device 代码 → PTX（虚拟指令集）→ ptxas → SASS，SASS 装进 cubin，再和 PTX 一起打包成 fatbin 嵌进可执行文件；`-arch=sm_80` = SASS + PTX；SASS 同大版本内向前兼容，PTX 靠 JIT 跨大版本；`compute_XX` 是虚拟架构、`sm_XX` 是真实架构；`-lineinfo` 与 `--ptxas-options=-v` 常开。
- warp 内分支发散时两路都走、以 mask 屏蔽；Volta 之后线程有独立 PC 和调用栈，发散的两路可以交错执行，不能假定 lockstep，warp 内通信必须用 `_sync` 原语或 `__syncwarp()`。
- 越界常常不报错，结果也可能碰巧正确：`compute-sanitizer` 的 `memcheck` 查越界，`racecheck` 查 shared memory 上漏掉的同步；在 PyTorch 里要先设 `PYTORCH_NO_CUDA_MEMORY_CACHING=1`。`cuda-gdb` 停在某个线程上看变量，单步以 warp 为单位；重现不了的错误用 GPU core dump 留下现场。
- vector add：先算下界（3 GiB / 2.0 TB/s ≈ 1.6 ms），再测（估计 1.8–2.0 ms），差距来自 DRAM 物理开销（可达带宽约 85–92%）、launch 与尾部、SM 填充不足、每线程工作量太小。

### 2. 速查表

| 项 | 值 |
| --- | --- |
| 全局索引（1D） | `i = blockIdx.x * blockDim.x + threadIdx.x`（乘法用 `size_t`） |
| 全局索引（2D） | `row = blockIdx.y*blockDim.y + threadIdx.y`；`col` 用 `x` |
| `block` 大小 | 32 的倍数<br/>常用 128–256<br/>上限 1024 |
| `grid` 大小 | `(n + block - 1) / block`；`x` 维上限 `2^31 - 1` |
| `warp` 划分 | `linear = x + y*bdx + z*bdx*bdy`；`warp = linear / 32` |
| 每 SM 上限（A100） | 2048 线程 / 64 warp / 32 block / 65536 寄存器 / 164 KB shared |
| `block` 数 ≤ SM 数时 | 大部分 SM 空闲 → 带宽上不去 |

Table: launch 配置速查

| 项 | 值 |
| --- | --- |
| `-arch=sm_80` | `compute_80` PTX + `sm_80` SASS |
| `-gencode arch=compute_80,code=sm_80` | 只有 SASS，不能 JIT 到更新架构 |
| `-gencode arch=compute_90,code=compute_90` | 只有 PTX，靠 JIT |
| 多个 `-gencode` | fatbin，多份 SASS + 一份最高 PTX 兜底 |
| `-lineinfo` | 源码行号映射，不影响优化，常开 |
| `-G` | 关闭优化，仅单步调试 |
| `--ptxas-options=-v` | 打印 registers / spill / smem / stack |
| `-O3` | host 与 device 侧优化 |
| SASS 兼容 | 同大版本向前（`sm_80` → `sm_86/89`），跨大版本不行 |
| PTX 兼容 | 向前 JIT 到任意更新架构 |

Table: 编译选项速查

| 现象 | 用什么 |
| --- | --- |
| 报错，不知道是哪个 kernel | `CUDA_LAUNCH_BLOCKING=1` |
| `illegal address`，不知道哪一行 | `-lineinfo` 编译，`compute-sanitizer ./app` |
| 结果时对时错 | `compute-sanitizer --tool racecheck`，再试 `initcheck`、`synccheck` |
| `device-side assert triggered` | 看 stderr 里的 `Assertion ... failed`，或换到 CPU 上跑 |
| 要看中间值 | `-g -G` 编译，`cuda-gdb ./app` |
| 卡住 | `cuda-gdb -p <pid>`，`info cuda kernels` |
| 偶尔出错，重现不了 | `CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1` |

Table: 调试速查

| 项 | 值 |
| --- | --- |
| 计时 | `cudaEventRecord` / `ElapsedTime`；Python 用 `torch.cuda.Event` |
| warmup | ≥ 10 次：上下文、模块加载、JIT、升频 |
| 统计 | 中位数（噪声单边）；报告分布更好 |
| L2 flush | 每次迭代前 `cudaMemsetAsync` 一块 128 MB 缓冲（≥ 2 × 40 MB L2） |
| 错误 | warmup 后 `cudaGetLastError` + 同步；每次 `EventSynchronize` 也是同步点 |
| stream | PyTorch 扩展里用 `at::cuda::getCurrentCUDAStream()` |

Table: benchmark 脚手架要点：`bench(fn, warmup=10, iters=100, flush_l2=True)` → 中位数 ms

| 项 | 数值 | 说明 |
| --- | --- | --- |
| FP32 流量 | 3 GiB | 理论下界 ≈ 1.6 ms @ 2.0 TB/s；估计 1.8–2.0 ms |
| BF16 流量 | 1.5 GiB | 理论下界 ≈ 0.8 ms；估计 0.9–1.0 ms |
| FLOPs | 0.27 GFLOP → 14 µs @ 19.5 TFLOPS | 与访存差两个数量级 |
| 可达带宽 | 标称的 85–92% | DRAM refresh<br/>读写 turnaround<br/>协议开销 |
| 差距来源 | 可达带宽 > 每线程工作量太小 > launch/尾部 > SM 填充 | |

Table: vector add 数字（A100，`n = 2^28`）

## 十二、自测

1. `n = 10^7`、block 256：grid 该取多少？漏掉 `if (i < n)` 会怎样？

   <details markdown="1"><summary>答案</summary>

   $$\lceil 10^7 / 256 \rceil = 39063$$ 个 block，共 10,000,128 个线程，比 $$n$$ 多 128 个；没有边界检查这 128 个线程越界读写，`compute-sanitizer` 报 out-of-bounds，或静默写坏相邻内存。

   </details>

2. 二维 block `(16, 16)` 里 `threadIdx.x` 与 `threadIdx.y` 哪个变化最快？一个 warp 覆盖多少行？

   <details markdown="1"><summary>答案</summary>

   `x` 最快（线性化 `x + y * 16`），一个 warp 32 个线程跨 2 行（每行 16 个）；所以让 `x` 对应内存里连续的维度，warp 的访存才能合并。

   </details>

3. `kernel<<<grid, block>>>(...)` 返回后立刻用 `std::chrono` 计时，量到的是什么？正确做法？

   <details markdown="1"><summary>答案</summary>

   只量到 CPU 把 launch 放进 stream 的时间（几微秒），GPU 还没开始；用 `cudaEventRecord` 前后各一个 event、`cudaEventSynchronize` 后 `cudaEventElapsedTime`，或至少 `cudaDeviceSynchronize` 再读时钟。

   </details>

4. kernel 里越界写了一次，程序在几百行之后的 `cudaMemcpy` 报 “illegal memory access”——为什么在那里报？之后还能继续用这个 context 吗？

   <details markdown="1"><summary>答案</summary>

   CUDA 异步错误在下一次同步点才被报出；粘性错误让整个 context 不可恢复，之后所有调用都返回同一个错。调试用 `CUDA_LAUNCH_BLOCKING=1` 让每次 launch 同步以定位到真正的 kernel，或用 `compute-sanitizer`。

   </details>

5. 依次提交：s1 上的 kernel A、默认 stream 上的 kernel B、s2 上的 kernel C，s1、s2 都用 `cudaStreamCreate` 创建。三个 kernel 的执行顺序是什么？s2 改用 `cudaStreamNonBlocking` 创建呢？

   <details markdown="1"><summary>答案</summary>

   A → B → C 串行：B 在 legacy 默认 stream 上，要等之前提交到阻塞式 stream 的 A 做完；C 在 B 之后提交到阻塞式的 s2，要等 B 做完。s2 改成非阻塞后，C 不再等 B，可以和 A 并发；B 仍然等 A。三次 launch 都不阻塞 CPU。

   </details>

6. `-arch=sm_80` 编出的二进制在 H100（sm_90）上能跑吗？`-arch=compute_80` 呢？

   <details markdown="1"><summary>答案</summary>

   `sm_80` 生成 sm_80 的 SASS 加 compute_80 的 PTX；H100 是新的大版本，SASS 不兼容，驱动用 PTX JIT 编译后能跑（首次慢、用不上 Hopper 特性）；只有 `compute_80` 则只有 PTX，全靠 JIT。同一大版本内（sm_80 → sm_86）SASS 向前兼容。

   </details>

7. 在 PyTorch 里直接跑 `compute-sanitizer python test.py`，没有任何报告。能说明自己写的 kernel 没有越界吗？

   <details markdown="1"><summary>答案</summary>

   不能。PyTorch 的缓存分配器一次申请一大块显存，再切给各个 Tensor，越界写进旁边的 Tensor 时，地址仍在这一大块里，memcheck 不报。设 `PYTORCH_NO_CUDA_MEMORY_CACHING=1` 再跑。

   </details>

8. 一个 block 有 256 个线程，`cuda-gdb` 的焦点在线程 70。执行一次 `next`，哪些线程会前进？

   <details markdown="1"><summary>答案</summary>

   70 = 2 × 32 + 6，在 warp 2 的 lane 6。warp 2 里的活跃线程（64 到 95）一起前进，其他 7 个 warp 不动。如果这一行是 `__syncthreads()`，整个 block 都会走到它后面。

   </details>

9. 第九章的求和 kernel 漏了 `__syncthreads()`，跑了 100 次，每次都得到 8128。可以不改吗？

   <details markdown="1"><summary>答案</summary>

   不可以。100 次都正确，只说明这 100 次里其他 warp 恰好都先写完了。换一块卡、换一个编译选项，或者同时有别的 kernel 在跑，先后顺序就可能改变。racecheck 只看读写之间有没有同步，结果正确时也会报告。

   </details>

[^q0]: 先算下界：$$n = 2^{28}$$ 个 float 的 `c = a + b` 读 2 写 1 共 3 GiB，A100 2.0 TB/s 下约 1.6 ms；五行 kernel 估计 1.8–2.0 ms，即理论带宽的 **80–90%**。详见[第十章](#十第一个-kernel-的测量)。
[^q1]: 四处：DRAM 的物理开销（刷新、行切换、读写转向）让可达带宽只有标称的 85–92%，任何 kernel 都拿不到这部分；launch 延迟与尾部——最后一波 block 填不满 108 个 SM；grid 太小时 SM 没有填满；每线程只搬一个元素，warp 生命周期太短，在飞的访存请求不够多。另外，计时必须用 event：用 CPU 时钟量一个异步 launch，量到的是提交时间。要接近 90% 以上：每线程搬 16 字节（`float4`）、grid-stride 摊薄固定开销、block 取 128–256，是[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)的内容。详见[第五章](#五streamevent-与异步语义)、[第十章](#十第一个-kernel-的测量)。
