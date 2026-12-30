---
layout: post
series: gpu-kernel-engineering
title: "GPU Kernel 工程（02）：CUDA 编程模型与第一个 kernel"
subtitle: "The CUDA Programming Model and Your First Kernel, Measured"
tags: [CUDA, Triton, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-30
---

[《GPU 为什么这样设计——硬件结构与 Roofline》](/gpu-architecture-and-roofline.html)给出了判断极限的办法：先看一段计算每搬 1 字节做几次运算，再和硬件的拐点比。A100 SXM 80GB 的标称带宽约 2.0 TB/s、BF16 算力 312 TFLOPS，拐点是 156 FLOP/byte。两个数组逐元素相加（vector add），FP32 每个元素读 8 字节、写 4 字节、做 1 次加法，只有 0.08 FLOP/byte，所以它的时间只由搬多少字节决定。

这一篇把这个 kernel 写出来、跑起来、量出时间，再和下界对照：

> **vector add 的 kernel 只有五行，它跑出了理论带宽的多少？[^q0] 没跑满的部分去了哪里？[^q1]**

## 一、总览

全篇只用 vector add 这一个例子，按写一个 kernel 的顺序往下走：先写出来并跑通（第二到四章），再学会计时、量出它离下界多远（第五、六章），然后看编译器把五行源码变成了哪些指令、warp 怎样执行它们（第七、八章），最后故意写错两次，看错误怎样报出来，以及用哪个工具找到是哪个线程、哪一行（第九章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：跑通一个 kernel，量出它离下界多远，再看它的指令与报错
flowchart TB
    subgraph S1["写出来，跑通（第二到四章）"]
        direction TB
        C2["<b>host、device 与 kernel（第二章）</b><br/>• 两个地址空间、三个限定符<br/>• 发射一个 kernel"]
        C3["<b>grid、block、thread（第三章）</b><br/>• 内建变量与边界检查<br/>• block 与 grid 取多大<br/>• 300 线程的 block 切成几个 warp"]
        C4["<b>设备内存与第一次运行（第四章）</b><br/>• 分配、拷贝、释放<br/>• pageable 与 pinned 内存<br/>• 编译、运行、检查结果"]
    end
    subgraph S2["量出来（第五、六章）"]
        direction TB
        C5["<b>异步、stream 与计时（第五章）</b><br/>• launch 立即返回<br/>• 默认 stream 的同步<br/>• 用 event 计时"]
        C6["<b>第一次测量（第六章）</b><br/>• 下界：3 GiB 至少 1.61 ms<br/>• L2 flush 与 bench 脚手架<br/>• 差距在哪：屋顶、在飞的读"]
    end
    subgraph S3["看它怎样执行（第七、八章）"]
        direction TB
        C7["<b>编译器生成了什么（第七章）</b><br/>• 两条编译路径、PTX 与 SASS<br/>• 22 条指令逐条走一遍<br/>• -arch 怎么选、工具链地图"]
        C8["<b>warp 怎样执行分支（第八章）</b><br/>• 奇偶分支的代码与代价<br/>• 哪些分支没有代价"]
    end
    C9["<b>出错了怎么查（第九章）</b><br/>• 同步错误与异步错误<br/>• compute-sanitizer：越界与漏了同步<br/>• cuda-gdb：焦点、单步、异常<br/>• 卡住与 GPU core dump"]
    C2 -->|"kernel 只写一个线程，线程怎样编号"| C3
    C3 -->|"线程读写的数据放在哪"| C4
    C4 -->|"跑通了，要知道跑了多久"| C5
    C5 -->|"会计时了，和理论下界比"| C6
    C6 -->|"差距要看实际执行的指令"| C7
    C7 -->|"指令里有分支会怎样"| C8
    C8 -->|"写错了会怎样"| C9
    classDef run fill:#e3f2fd,stroke:#1565c0
    classDef ms fill:#e8f5e9,stroke:#2e7d32
    classDef ex fill:#fff3e0,stroke:#b45309
    classDef er fill:#fce4ec,stroke:#ad1457
    class C2,C3,C4 run
    class C5,C6 ms
    class C7,C8 ex
    class C9 er
```

**说明**：

- **host、device 与 kernel**：CPU 和 GPU 各有自己的地址空间；kernel 只写一个线程做什么，由 CPU 用 `<<<…>>>` 发射（[第二章](#二hostdevice-与-kernel)）。
- **grid、block、thread**：线程怎样得到自己的编号，block 取多大，又怎样切成 warp（[第三章](#三线程层级gridblockthread)）。
- **设备内存与第一次运行**：分配、拷贝、释放三个调用，加上一个能编译、能检查结果的最小程序（[第四章](#四设备内存与第一次运行)）。
- **异步、stream 与计时**：launch 只是把命令放进队列，所以计时要用 GPU 自己的时间戳（[第五章](#五异步stream-与计时)）。
- **第一次测量**：先算下界，再测，再解释差距；本系列后面每一篇都用这里的计时函数（[第六章](#六第一次测量)）。
- **编译器生成了什么**：五行源码变成 22 条机器指令，每一条做什么；为不同 GPU 编译时怎样选目标（[第七章](#七编译器生成了什么)）。
- **warp 怎样执行分支**：同一个 warp 里走了两条路，时间就是两条路之和（[第八章](#八warp-怎样执行分支)）。
- **出错了怎么查**：GPU 上的错误要晚一步才报出来；越界和漏掉的同步用 `compute-sanitizer` 查，中间值用 `cuda-gdb` 看，重现不了就留 GPU core dump（[第九章](#九出错了怎么查)）。

本文的带宽和算力都是标称值。没有 GPU 实测数据：时间要么是推导出的下界，要么标明是估计；代码用 NVCC 13.2.0 编译通过。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | host、device 与 kernel | 两个处理器、两个地址空间<br/>三个函数限定符<br/>发射一个 kernel |
| 三 | 线程层级：grid、block、thread | 内建变量与全局索引<br/>边界检查为什么不可省<br/>block 与 grid 取多大<br/>block 怎样切成 warp |
| 四 | 设备内存与第一次运行 | 分配、拷贝、释放<br/>pageable 与 pinned<br/>编译、运行、检查结果<br/>PyTorch 为什么不直接用它们 |
| 五 | 异步、stream 与计时 | launch 立即返回<br/>stream 与默认 stream<br/>用 event 计时<br/>同步的代价 |
| 六 | 第一次测量 | 下界<br/>L2 flush<br/>`bench` 脚手架（C++ 与 PyTorch）<br/>结果应该落在哪里<br/>差距去了哪里 |
| 七 | 编译器生成了什么 | 两条编译路径<br/>PTX 与 SASS<br/>逐条走一遍<br/>`-arch` 与 fatbin<br/>两个必备选项<br/>工具链地图 |
| 八 | warp 怎样执行分支 | 奇偶分支的代价<br/>没有代价的分支 |
| 九 | 出错了怎么查 | 同步错误与异步错误<br/>从现象到工具<br/>`printf` 与 `assert`<br/>compute-sanitizer：越界与漏了同步<br/>cuda-gdb：焦点、单步、异常<br/>卡住与 GPU core dump |
| 十 | 本文小结 | 执行全貌回顾<br/>要点与速查表 |
| 十一 | 自测 | 10 道题 |

Table: 本文的章节安排

## 二、host、device 与 kernel

### 1. 两个处理器、两个地址空间

一个 CUDA 程序同时运行在两个处理器上。**host** 是 CPU 和它的内存；**device** 是 GPU 和它的显存（[HBM](# "tip: High Bandwidth Memory，高带宽内存；A100 SXM 80GB 用的是 HBM2e")）。两边有各自独立的地址空间：host 上的指针不能在 GPU 上解引用，反之亦然。数据要从一边到另一边，必须显式拷贝（[统一内存](# "tip: Unified Memory，cudaMallocManaged 分配的内存 host 和 device 都能用同一个指针访问，由 driver 按页在两边迁移")可以让 driver 代为迁移，本系列不展开）。

控制流始终在 host 上。CPU 负责分配显存、拷贝数据、发起 GPU 上的计算、等待结果。GPU 上的计算从 **kernel** 开始：kernel 是用 `__global__` 标记、由 CPU 发射（launch）出去的函数（kernel 也能由 GPU 上的另一个 kernel 发射，即动态并行，本系列不用）；kernel 里调用的 `__device__` 函数也在 GPU 上运行，但不能单独发射：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 240}}}%%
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
| `__global__` | device | host（或 device 端动态并行） | 这就是 kernel；返回类型必须是 void |
| `__device__` | device | device | kernel 内部调用的辅助函数 |
| `__host__` | host | host | 默认值，通常省略 |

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

`<<<grid, block, sharedMemBytes, stream>>>` 四个参数里后两个可省略。`grid` 是要启动多少个 block，`block` 是每个 block 多少线程。这两个数怎么定，是下一章的内容。

## 三、线程层级：grid、block、thread

### 1. 内建变量与全局索引

一次 launch 启动一个 **grid**，grid 由若干 **block** 组成，block 由若干 **thread** 组成。block 整块落到一个 SM 上，block 内的线程每 32 个连续编号切成一个 warp（[《GPU 为什么这样设计》的「硬件怎么组织工作」一章](/gpu-architecture-and-roofline.html#三硬件怎么组织工作warpblock-与-sm)）。grid 和 block 都可以是一维、二维或三维的，用 `dim3` 表示。每个线程能读到四个内建变量：

- **threadIdx**：本线程在 block 内的坐标；(x, y, z)
- **blockDim**：block 的尺寸；(x, y, z)
- **blockIdx**：本 block 在 grid 内的坐标；(x, y, z)
- **gridDim**：grid 的尺寸；(x, y, z)

对一维问题，全局索引等于前面所有 block 的线程数，加上自己在 block 里的位置：

$$
i = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}
$$

对二维问题（比如一个 $$M \times N$$ 的矩阵、每线程一个元素）：

```cpp title="二维问题的 row / col 索引"
int col = blockIdx.x * blockDim.x + threadIdx.x;   // 沿 N
int row = blockIdx.y * blockDim.y + threadIdx.y;   // 沿 M
if (row < M && col < N) out[row * N + col] = ...;
```

`x` 对应最内层、连续变化的维度：同一 warp 里的线程沿 `threadIdx.x` 连续编号（[本章第 5 节](#5-block-怎样切成-warp)），[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)会说明，让相邻线程访问相邻地址是这类 kernel 的第一要求。

上面 `vector_add_f32` 里把 `blockDim.x` 转成 `size_t` 再乘，是因为 `blockIdx.x * blockDim.x` 是两个 `unsigned int` 相乘，元素数超过 $$2^{32}$$ 时会溢出。本篇 $$n = 2^{28}$$ 不会触发。

### 2. 边界检查为什么不可省

grid 大小是向上取整算出来的，所以最后一个 block 里通常有一部分线程对应的索引 $$i \ge n$$。没有 `if (i < n)`，这些线程会越界读写，后果从静默地写坏相邻缓冲区到 `cudaErrorIllegalAddress` 都有可能，而且——后面[第九章](#九出错了怎么查)会讲——这个错误不会在 launch 时报出来。

唯一可以省掉边界检查的情形是 host 侧已经保证 $$n$$ 是 block 大小的整数倍，且这个保证写成了 `assert` 或 `TORCH_CHECK`（PyTorch C++ 的检查宏，条件不成立时抛出带说明的异常）。

### 3. block 大小怎么选

block 大小影响一个 SM 能同时放下多少线程：

- **必须是 32 的倍数。** block 按 32 个线程一组切成 warp，不是 32 的倍数时最后一个 warp 有一部分 lane 空着（[本章第 5 节](#5-block-怎样切成-warp)）。
- **128–256 是最常见的选择。** 上限是 1024。太小（比如 32）会让每个 SM 上驻留的 block 数触到每 SM 最多 32 个 block 的限制，从而无法填满每 SM 2048 线程的容量；太大则让 block 成为粗粒度的调度单位，寄存器和 shared memory 的分配也更难与 SM 的容量匹配。
- **与 occupancy 的关系。** occupancy 是一个 SM 上实际驻留的 warp 数占上限 64 的比例（[《GPU 为什么这样设计》的「一个 SM 能驻留多少 warp」一节](/gpu-architecture-and-roofline.html#5-一个-sm-能驻留多少-warp)）。一个 SM 能同时驻留多少个 block，由寄存器（65536 个 / SM）、shared memory、最大 32 block/SM、最大 2048 线程/SM 四个上限中最紧的那个决定；block 大小是这个计算的输入之一，具体展开留给[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)的[「grid-stride loop 与占用率」一章](/memory-coalescing-and-elementwise-kernels.html#5-grid-stride-loopgrid-不必等于元素数)。

对一维 elementwise kernel，从 256 开始就行。

### 4. grid 大小

最直接的做法是每线程一个元素：

$$
\text{grid} = \left\lceil \frac{n}{\text{block}} \right\rceil = \frac{n + \text{block} - 1}{\text{block}}
$$

$$n = 2^{28}$$、block = 256 时 grid = 1,048,576 个 block。grid 的 x 维上限是 $$2^{31} - 1$$，y、z 维上限 65535，一维问题不必担心。

要注意 grid 与 SM 数量的关系。A100 有 108 个 SM，如果 grid 只有几十个 block，大部分 SM 是空的，带宽就上不去。《访存合并与 elementwise kernel》会引入 grid-stride loop，让 grid 大小与元素数解耦。

### 5. block 怎样切成 warp

代码里没有 `warpIdx` 这样的内建变量，要自己算。block 先按下式线性化，再每 32 个线程切一组：

$$
\text{linear} = \text{threadIdx.x} + \text{threadIdx.y} \cdot \text{blockDim.x} + \text{threadIdx.z} \cdot \text{blockDim.x} \cdot \text{blockDim.y}, \qquad \text{warp} = \lfloor \text{linear} / 32 \rfloor
$$

先看一维的例子，`blockDim.x = 300`，此时 linear 就是 `threadIdx.x`：

| 线程 `threadIdx.x` | warp = linear / 32 | lane = linear % 32 | 有效 lane |
|---|---:|---|---:|
| 0 – 31 | 0 | 0 – 31 | 32 |
| 32 – 63 | 1 | 0 – 31 | 32 |
| … | … | … | 32 |
| 256 – 287 | 8 | 0 – 31 | 32 |
| 288 – 299 | 9 | 0 – 11 | 12 |

Table: 300 个线程的 block 切成 9 个满的 warp 和 1 个只有 12 个线程的 warp

最后一个 warp 照样占一个 warp 的位置，每条指令照样发射一次，只是有 20 个 lane 空着。所以 block 取 32 的倍数。

再看二维。`x` 变化最快，同样是 256 或 64 个线程，形状不同，一个 warp 盖住的范围就不同：

![block 形状到 warp 的切分示例](/img/in-post/2026-05-12-cuda-programming-model-and-first-kernel-block-to-warp.svg)

- `block (256)`：`warp k = 线程 32k … 32k+31`，共 8 个 warp。
- `block (32, 8)`：`linear = x + 32y` → 每一行 y 恰好是一个 warp，共 8 个 warp；`warp 0 = (0..31, 0)`，`warp 1 = (0..31, 1)`，…
- `block (16, 16)`：`linear = x + 16y` → 每两行合成一个 warp，共 8 个 warp；`warp 0 = (0..15, 0) ∪ (0..15, 1)`，`warp 1 = (0..15, 2) ∪ (0..15, 3)`，…
- `block (8, 8)`：`linear = x + 8y` → 64 线程 = 2 个 warp，每个 warp 覆盖 4 行。

一个 warp 的 32 个线程会同时发出访存请求，所以这个划分决定了请求的地址连不连续。以每线程读一个 4 字节元素的行主序矩阵为例，(16, 16) 的 block 里一个 warp 跨两行，32 个地址落在两段各 64 字节上；(32, 8) 的 block 里一个 warp 正好是一行，落在一段 128 字节上。[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)会讲两者的差别。

同一个 block 内的线程可以通过 shared memory 交换数据，用 `__syncthreads()` 互相等待；不同 block 之间没有这两种手段。

## 四、设备内存与第一次运行

### 1. 分配、拷贝、释放

最基本的三个调用：

```cpp title="cudaMalloc / cudaMemcpy / cudaFree"
float* d_a = nullptr;
CUDA_CHECK(cudaMalloc(&d_a, bytes));                                   // 分配显存
CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));       // host → device
CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));       // device → host
CUDA_CHECK(cudaFree(d_a));
```

`cudaMalloc` 返回的是 device 地址空间里的指针，只能传给 kernel 或 CUDA API，不能在 host 上解引用。`cudaMemcpy` 要写明方向，对 CPU 来说是同步的（确切什么时候返回，见[下一节](#2-host-内存有两种pageable-与-pinned)）。

`CUDA_CHECK` 不是 CUDA 自带的，是本文定义的宏。每个 CUDA 调用都返回一个错误码，不检查就会带着错误继续往下跑，所以每个调用都包一层：

```cpp title="CUDA_CHECK 宏"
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

### 2. host 内存有两种：pageable 与 pinned

`cudaMemcpy` 走哪条路，取决于 host 一侧的内存是哪一种：

- **pageable 内存**：`malloc`、`new`、`std::vector` 分配的普通内存。操作系统可以随时把它的页换出到磁盘，或者挪到别的物理页上。本文程序里的 `h_a`、`h_b`、`h_c` 都是这种。
- **pinned 内存**（锁页内存）：用 `cudaMallocHost` 分配，或用 `cudaHostRegister` 把已有的一段内存登记成锁页。物理地址不会变。

GPU 的拷贝引擎用 [DMA](# "tip: Direct Memory Access，直接内存访问：拷贝引擎自己按物理地址读写 host 内存，不占用 CPU") 按物理地址搬数据，只能直接读 pinned 内存。从 pageable 内存拷贝要多走一步：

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

- **`cudaMemcpy` 没有参数区分两者**，runtime 按指针自己判断。host 和 device 共用一个 64 位虚拟地址空间（[UVA](# "tip: Unified Virtual Addressing，统一虚拟寻址：host 内存和各张卡的显存分在同一个 64 位虚拟地址空间的不同区间，看地址就知道它属于谁")），`cudaMallocHost` 分配的和 `cudaHostRegister` 登记的区间都记在 driver 里，查不到的就是 pageable。想知道一个指针是哪一种，用 `cudaPointerGetAttributes` 查：返回的 `type` 是 `cudaMemoryTypeHost` 就是 pinned，`cudaMemoryTypeUnregistered` 就是 pageable。
- **staging buffer** 是 driver 预先分配的一块 pinned 内存。pageable 数据先由 CPU 拷进去，再交给 DMA，多占一次 CPU 拷贝。
- **异步拷贝要配 pinned 内存。** `cudaMemcpyAsync` 的源是 pageable 内存时，同样要先经过 staging buffer，对 CPU 可能仍是同步的，也就不能一边拷贝一边算 kernel。
- **pinned 内存的代价**：它不能换出，分得太多会挤占系统内存，分配本身也比 `malloc` 慢得多。一般只给反复传输的缓冲区用，例如 PyTorch `DataLoader(pin_memory=True)` 的输出。

同步版 `cudaMemcpy` 什么时候返回，也随方向和内存种类不同（[CUDA 13.2 Runtime API「API synchronization behavior」](https://docs.nvidia.com/cuda/archive/13.2.1/cuda-runtime-api/api-sync-behavior.html)）：

| 方向 | `cudaMemcpy` 什么时候返回 |
|---|---|
| H2D，pageable host 内存 | 先做一次 stream 同步再开始拷贝；数据进了 DMA 用的 staging buffer 就可能返回，DMA 未必结束 |
| H2D，pinned host 内存 | 对 host 同步 |
| D2H（pageable 或 pinned） | 拷贝完成才返回 |
| D2D | host 侧不做同步，不阻塞 |

Table: 同步版 `cudaMemcpy` 按拷贝方向的返回时机

表里 H2D 是 host 到 device，D2H 反过来，D2D 是显存之间。

### 3. 编译、运行、检查结果

到这里已经够写一个完整的程序了：分配显存，把输入拷过去，发射 kernel，把结果拷回来和 CPU 算的逐个比较。先用 1000 个元素：

```cpp title="first_add.cu：第一个能跑的程序"
// first_add.cu
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err_ = (call);                                                 \
    if (err_ != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(err_),  \
              __FILE__, __LINE__, cudaGetErrorString(err_));                   \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

__global__ void vector_add_f32(const float* __restrict__ a,
                               const float* __restrict__ b,
                               float* __restrict__ c, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

int main() {
  const size_t n = 1000, bytes = n * sizeof(float);
  std::vector<float> h_a(n), h_b(n, 1.0f), h_c(n);
  for (size_t i = 0; i < n; ++i) h_a[i] = i * 0.001f;

  // ① 分配显存，把输入拷过去
  float *d_a, *d_b, *d_c;
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_b, bytes));
  CUDA_CHECK(cudaMalloc(&d_c, bytes));
  CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

  // ② 发射：4 个 block，每个 256 线程
  const int block = 256;
  const unsigned grid = (unsigned)((n + block - 1) / block);
  vector_add_f32<<<grid, block>>>(d_a, d_b, d_c, n);
  CUDA_CHECK(cudaGetLastError());

  // ③ 拷回结果，和 CPU 逐个比
  CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
  size_t bad = 0;
  for (size_t i = 0; i < n; ++i) bad += (h_c[i] != h_a[i] + h_b[i]);
  printf("%zu elements, %zu mismatches\n", n, bad);

  CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_c));
  return bad != 0;
}
```

编译并运行：

```bash title="编译并运行 first_add"
nvcc -O3 -arch=sm_80 -lineinfo -o first_add first_add.cu
./first_add
```

`-arch=sm_80` 表示为 A100 这一代编译，换成别的 GPU 要改（[第七章](#5--arch-怎么选fatbin-与前向兼容)）；`-lineinfo` 让工具能对应到源码行。结果正确时打印 `1000 elements, 0 mismatches`。

**说明**：

- ② 里 grid = ⌈1000 / 256⌉ = 4 个 block，共 1024 个线程，最后 24 个线程的 `i` 是 1000–1023，被 `if (i < n)` 挡住。[第九章](#九出错了怎么查)会把这一行去掉，看看会发生什么。
- 逐个比较用了 `!=`，因为 GPU 和 CPU 都按 IEEE 754 做一次 FP32 加法，结果应当逐位相同。运算多了、顺序不同时就不能这样比，要给容差。

### 4. PyTorch 为什么不直接用它们

PyTorch 的每个 CUDA Tensor 的 Storage 背后并不是一次 `cudaMalloc`。原因是：**`cudaMalloc` 和 `cudaFree` 慢（估计在微秒到毫秒级），并且 `cudaFree` 隐含一次设备同步**——它要等 GPU 上所有正在运行的工作结束，才能安全地回收这块内存。一个训练步里有成千次 Tensor 的创建与销毁，每次都同步会把 CPU-GPU 流水彻底打断。

所以 PyTorch 用 **Caching Allocator**（`c10/cuda/CUDACachingAllocator.cpp`，v2.14.0）：向驱动申请大块显存后自己切分和复用，Tensor 释放时只是把块还回缓存池而不调 `cudaFree`。这也是为什么 `del` 一个 Tensor 后 `nvidia-smi` 显示的显存占用不会下降。本系列不展开分配器的机制；kernel 开发者需要知道的只是：从 PyTorch 拿到的 `data_ptr()` 是分配器切出来的一段地址，**分配的起点**对齐是 512 字节（分配器的最小粒度），但 `data_ptr()` 是起点加 [`storage_offset`](# "tip: Tensor 的第一个元素相对底层 Storage 起点偏移了多少个元素；切片、view 只改它和 strides，不拷贝数据")——`x[1:]` 这样的连续切片 `is_contiguous()` 为 True、指针却只偏了 2 字节。所以[向量化访存](# "tip: 一条指令读写 16 字节（如 float4），而不是 4 字节；要求地址按 16 字节对齐，详见《访存合并与 elementwise kernel》")之前要在运行时检查指针对齐（[《访存合并与 elementwise kernel》的「对齐要求、`reinterpret_cast` 与尾部处理」一节](/memory-coalescing-and-elementwise-kernels.html#3-对齐要求reinterpret_cast-与尾部处理)会做这个检查）。

## 五、异步、stream 与计时

### 1. kernel launch 是异步的

`vector_add_f32<<<grid, block>>>(...)` 这一行在 CPU 上做的事情只是把一个启动请求放进 GPU 的命令队列，然后**立刻返回**，通常只要几微秒。GPU 何时真正执行、何时执行完，CPU 并不知道，除非显式等待。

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

CPU 可以连续发射几十个 kernel 而不等待，GPU 按顺序消化；只要 CPU 发射得比 GPU 执行得快，GPU 就不会空转。反过来，任何让 CPU 停下来等 GPU 的调用，都是流水线上的一个气泡。

> [!NOTE] Java 经验参照：单线程 executor 与 stream
> 把任务 `submit` 给 `Executors.newSingleThreadExecutor()`：调用立刻返回一个 `Future`，任务在后台线程上按提交顺序一个接一个执行，`future.get()` 才阻塞到结果出来。kernel launch 进同一条 stream 也是这样：`<<<…>>>` 立即返回，GPU 按提交顺序执行，`cudaStreamSynchronize` / `cudaEventSynchronize` 相当于 `get()`；在 `submit` 前后各读一次 `System.nanoTime()`，量到的同样只是提交开销。对不上的是错误：`get()` 抛出的 `ExecutionException` 只属于那一个任务，executor 照常执行后面的任务；CUDA 的异步错误不归属于哪次调用，在之后任意一个同步调用上报出，而且是粘性的——上下文坏了，之后所有调用都失败（[第九章](#九出错了怎么查)）。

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

还有一种默认 stream：用 `nvcc --default-stream per-thread` 编译（或在包含 CUDA 头文件之前定义宏 `CUDA_API_PER_THREAD_DEFAULT_STREAM`），每个 host 线程得到自己的默认 stream。它和自己创建的普通 stream 一样，不再与其他 stream 隐式同步；但它不算非阻塞 stream，程序里如果还显式用了 legacy 默认 stream（`cudaStreamLegacy`），两者之间仍然互相同步（[CUDA 13.2 Runtime API「Stream synchronization behavior」](https://docs.nvidia.com/cuda/archive/13.2.1/cuda-runtime-api/stream-sync-behavior.html)）。

**PyTorch 扩展要传当前 stream**：永远用 `at::cuda::getCurrentCUDAStream()` 拿当前 stream 再传给 launch。PyTorch 默认的当前 stream 就是 legacy 默认 stream，不传时碰巧一致；但用户一旦写了 `with torch.cuda.stream(s):`，`s` 来自 PyTorch 的 stream 池，池里的 stream 都用 `cudaStreamNonBlocking` 创建（`c10/cuda/CUDAStream.cpp` 的 `kDefaultFlags`，v2.14.0）。这时你的 kernel 落在默认 stream 上，和 `s` 之间没有任何顺序：前一个算子还没把输入写完，你的 kernel 就可能开始读。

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

## 六、第一次测量

### 1. 下界：3 GiB 至少 1.61 ms

取 $$n = 2^{28}$$ 个 float，每个数组 $$2^{28} \times 4 = 2^{30}$$ 字节，即 1 GiB。读 a、读 b、写 c，一共 3 GiB $$\approx 3.22 \times 10^9$$ 字节，每个字节都要经过 HBM 一次：

$$
T_{\min} = \frac{3 \times 2^{30}\ \text{B}}{2.0 \times 10^{12}\ \text{B/s}} \approx 1.61\ \text{ms}
$$

算力这一边是 $$2^{28}$$ 次加法。FP32 单元每周期做一次加法算 1 FLOP，只有 FMA 峰值 19.5 TFLOPS 的一半：

$$
\frac{2^{28}\ \text{FLOP}}{9.75 \times 10^{12}\ \text{FLOP/s}} \approx 28\ \text{µs}
$$

两者差近 60 倍，所以时间由字节决定。BF16 版本每个数组 512 MiB，总共 1.5 GiB，下界是一半，约 0.81 ms。

### 2. 计时前先把 L2 清掉

A100 有 40 MB L2，它在 HBM 和 SM 之间，内容可能跨 kernel 留着。如果 benchmark 的工作集小于 40 MB（比如 $$n = 2^{20}$$ 的 float 数组，三个共 12 MB），第一次运行把数据从 HBM 搬进 L2，**第二次及以后的运行直接命中 L2**——L2 比 HBM 快，算出来的带宽可能超过 2.0 TB/s，是虚高的。而在真实工作负载里，一个 elementwise kernel 的输入通常是上一个 kernel 刚写出来的、可能在 L2 里也可能不在，取决于中间隔了多少其他 kernel；最容易复现的假设是**不在**。

以 $$n = 2^{20}$$、工作集 12 MB 为例，连续几次计时：

![L2 flush 的作用（示意）：工作集 12 MB 小于 40 MB 的 L2，不 flush 时第二次起读的是 L2；每次先写 128 MB 才能每次都从 HBM 读](/img/in-post/cuda-programming-model-and-first-kernel-l2-flush.svg)

解决方法：在每次计时迭代之前，对一块**至少 2 倍 L2 大小**的缓冲区做一次 `cudaMemsetAsync`，把 L2 里的旧数据全部逐出。A100 取 128 MB（H100 L2 是 50 MB，128 MB 同样够用）。memset 在同一 stream 上排在 kernel 之前，`start` event 记录在 memset 之后，所以它的时间不会被算进去。

一次计时迭代在 stream 上的布置：

![一次计时迭代在 stream 上的布置](/img/in-post/2026-05-12-cuda-programming-model-and-first-kernel-timing-iteration.svg)

重复 N 次，取中位数；之前先跑几次 warmup（触发 JIT / 模块加载、让频率爬上来；源码默认 `N = iters = 100`、`warmup = 10`）。

本篇 $$n = 2^{28}$$ 的工作集是 3 GiB，远大于 L2，flush 与否差别不大；但 `bench` 后面每一篇都要用，其中很多 kernel（RMSNorm 一行 16 KiB、decode 阶段的小 GEMM）的工作集都在 L2 以内，flush 是必需的。`triton.testing.do_bench` 默认也做同样的事。

> [!NOTE] flush 自己也会留下痕迹
> memset 写完之后，L2 里留着最多 40 MB 还没写回 HBM 的数据（脏行）。被测 kernel 往 L2 里装新数据时，这些脏行要先写回，按 2.0 TB/s 推算最多约 20 µs。对 1.6 ms 的 kernel 是 1% 左右，对几十 µs 的小 kernel 就很可观。测小 kernel 时，可以在 memset 之后再顺序读一遍另一块同样大的缓冲区，让脏行在计时之前写回去。

### 3. `bench`：后面每一篇都用的计时函数

`bench` 接收一个发射 kernel 的函数，先跑几次 warmup，再重复「flush、计时一次」，返回中位数。核心是两个函数：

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

<details markdown="1"><summary>展开完整程序 vector_add.cu（约 145 行）</summary>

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

  // 正确性抽查：步长要与输入的周期 1024 互质，否则抽到的点全是 i % 1024 == 0，
  // 输入恒为 0 + 1，一个输出常量 1 的错 kernel 也能通过；最后一个 block 全查
  CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bytes_f32, cudaMemcpyDeviceToHost));
  auto check = [&](size_t i) {
    if (h_c[i] == h_a[i] + h_b[i]) return;
    fprintf(stderr, "mismatch at %zu: %f vs %f\n", i, h_c[i], h_a[i] + h_b[i]);
    exit(EXIT_FAILURE);
  };
  for (size_t i = 0; i < n; i += n / 64 + 7) check(i);
  for (size_t i = n - block; i < n; ++i) check(i);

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

- **[warmup](#bench-warmup)**：第一次 launch 包含上下文初始化、模块加载（可能触发 JIT）、GPU 从低功耗状态升频等一次性开销，比稳态慢得多，所以先空跑 10 次。
- **[中位数](#bench-median)而不是平均值**：GPU 计时的噪声是单边的：偶尔会有某次迭代因为时钟调整、其他进程抢占等原因慢很多，几乎不会有异常快的。平均值被这些离群点拉高，中位数不受影响。报告分布（最小值、中位数、P90）比一个数更好。
- **[event 记录在 flush 之后](#bench-record)**：[flush](#flush-memset) 是对 128 MB 缓冲区的一次 `cudaMemsetAsync`，和 kernel 排在同一条 stream 上；`start` 记在它之后，memset 的时间不计入。
- **只在 warmup 后同步一次**：`cudaEventSynchronize(stop)` 每次迭代都会等 GPU，本身就是同步点，能捕获异步错误；额外的 `cudaStreamSynchronize` 只是让 warmup 阶段的错误更早暴露。
- **完整程序里的 BF16 版本用 `__hadd`**：`cuda_bf16.h` 提供的 BF16 加法函数。A100（sm_80）没有单独的 BF16 加法指令，NVCC 13.2.0 把它编成一条 BF16 乘加，算 a × 1 + b；到 H100（sm_90）才有 `add.bf16`。PyTorch 的 BF16 elementwise 通常先转 float 计算再转回去，[《访存合并与 elementwise kernel》的「`float4`、`__nv_bfloat162` 与 `int4`」一节](/memory-coalescing-and-elementwise-kernels.html#2-float4__nv_bfloat162-与-int4)会讨论两者的选择。

### 4. 在 PyTorch 里测同一个 kernel

同一个 kernel 用 `torch.utils.cpp_extension.load_inline` 接进 PyTorch，用 `torch.cuda.Event` 计时。本系列后面用这种方式测正确性（`torch.testing.assert_close`），并和 PyTorch 自带的算子对照。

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

`torch.testing.assert_close` 对 BF16 的默认容差是 rtol = 1.6e-2、atol = 1e-5。这里两边都是单次 BF16 加法（`torch.add` 内部先转 float 再舍回 BF16，`__hadd` 的 a × 1 + b 只舍入一次），结果按 IEEE 舍入到最近的 BF16，通常逐位相同；即使因为舍入路径差异有 1 [ulp](# "tip: unit in the last place，最后一位有效数字的一个单位，即相邻两个可表示浮点数的间距") 的不同，也远在容差内。

也可以直接用 `triton.testing.do_bench(fn, warmup=..., rep=...)`，它内部做的事和上面的 `bench` 一样（默认也用 256 MB 的缓冲区 flush L2），并支持返回分位数。

### 5. 结果应该落在哪里

把两个版本的下界、可达屋顶和估计值画在同一条时间轴上：

![vector add 两个版本的理论下界、可达屋顶与估计时间（A100，估计值，非实测）](/img/in-post/cuda-programming-model-and-first-kernel-gap-sources.svg)

**说明**：

- **理论下界**按标称的 2.0 TB/s 算。
- **可达屋顶**是任何 kernel 都越不过去的实际上限。DRAM 要周期性刷新，换行、读写换向都要等，每个请求还带协议开销，这些让可达带宽低于标称值。这里按 1.75–1.85 TB/s（标称的 87–92%）估计。在自己的卡上，用 [`nvbandwidth`](# "tip: NVIDIA 开源的带宽测试工具，测 host 与 device 之间、device 内部、多卡之间各种拷贝方式的实际带宽") 测设备内拷贝，量到的就是它。
- **估计能测到**的时间，FP32 是 1.8–2.0 ms，即标称带宽的 80–90%；BF16 是 1.0–1.34 ms，即 60–80%。

FP32 版本离可达屋顶已经很近。BF16 版本要搬的字节少了一半，时间却没有少一半，下一节算原因。

### 6. 差距去了哪里：屋顶与在飞的读

**1、可达带宽低于标称。** 上一节已经说过，两个版本都有，改 kernel 消除不了。所以 kernel 应当和实测的设备内拷贝带宽比，不要和标称值比。

**2、在飞的读不够。** 一次读 HBM 要等约 600 ns，在 1.41 GHz 下是 850 个周期。要让带宽一直满着，这 850 个周期里必须始终有足够多的读请求已经发出、还没返回，这叫**在飞**（in flight）。先算一个 SM 需要多少：

1. 2.0 TB/s 分到 108 个 SM，再除以每秒 1.41 × 10⁹ 个周期，每个 SM 每周期搬 13.1 字节。
2. vector add 的流量里三分之二是读，所以每周期要读 8.8 字节。
3. 8.8 字节/周期 × 850 周期 ≈ **7.4 KB**。

再算一个 SM 能有多少。驻满时是 64 个 warp，每个 warp 有 a、b 两条读在飞。每线程读一个 BF16（2 字节）时，一条读指令是 32 × 2 = 64 字节，合计 64 × 2 × 64 B = 8 KB：

![每线程搬多少字节，决定一个 SM 能有多少读请求在飞](/img/in-post/cuda-programming-model-and-first-kernel-inflight-reads.svg)

| 写法 | 一条读指令 | 在飞的读，最多 | 是需要量的几倍 |
|---|---:|---:|---:|
| BF16，每线程 1 个元素 | 64 B | 8 KB | 1.1 |
| FP32，每线程 1 个元素 | 128 B | 16 KB | 2.2 |
| BF16，每线程 8 个元素 | 512 B | 64 KB | 8.8 |

Table: 一个 SM 驻满 64 个 warp 时在飞的读字节（需要约 7.4 KB）

**说明**：

- 表里是上限，要求每个 warp 的两条读从头到尾都在飞。实际上一个 warp 还要算编号和地址、写回结果，结束后还要等同一个 block 的其他 warp 都结束，位置才让给新的 block。这些时间里它没有读在飞。
- BF16 标量只有 1.1 倍，扣掉这些时间就不够了，带宽因此上不去。FP32 有 2.2 倍，经得起扣。
- 改法是让一条读指令搬更多：每个线程一次取 16 字节（8 个 BF16），叫**向量化访存**。这是[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)的主题。

**3、launch 与尾部。** 从 GPU 收到命令到第一个 warp 开始执行，估计要几微秒；最后一批 block 陆续结束时，SM 一个个空下来。对 1.6 ms 的 kernel 不到 1%，对 10 µs 的小 kernel 就占很大一块，办法是把几个小 kernel 合成一个。

**4、grid 太小。** 本例有一百万个 block，没有这个问题。如果 $$n = 10^5$$，只有 391 个 block，每个 SM 分不到 4 个，不到 1024 个线程，驻留只有一半，在飞的读也只有一半。

| 来源 | FP32 | BF16 | 怎么处理 |
|---|---|---|---|
| 可达带宽低于标称 | 1.61 → 1.74–1.84 ms | 0.81 → 0.87–0.92 ms | 消除不了 |
| 在飞的读不够 | 有 2.2 倍余量，影响小 | 主要原因 | 向量化访存 |
| launch 与尾部 | 不到 1% | 约 1% | 小 kernel 合并 |
| grid 太小 | 没有 | 没有 | 让 block 数远多于 SM 能放下的数 |

Table: 两个版本的差距各来自哪里（估计）

回到核心问题：**FP32 的 vector add 估计跑出标称带宽的 80–90%，没跑满的部分主要是 DRAM 自己的开销；同样五行换成 BF16，只有 60–80%，多丢的部分是在飞的读不够。** 这是按硬件参数推出来的判断，怎样用工具证实它，是[《剖析——从理论下界到 ncu》](/kernel-profiling-from-lower-bound-to-ncu.html)的内容。

## 七、编译器生成了什么

### 1. 两条编译路径

`nvcc` 是一个调度其他编译器的程序。它把一个 `.cu` 文件拆成两部分：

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

> [!NOTE] host 一路怎样找到 device 一路的产物
> 三尖括号被改写成调用一个同名的桩函数，桩函数里调 `cudaLaunchKernel`；fatbin 作为一段数据嵌进可执行文件，程序启动时由 `__cudaRegisterFatBinary` 交给 CUDA runtime。这是同一次编译的 host 汇编节选，`...` 处省略：
>
> ```text title="host 汇编节选：桩函数与 fatbin 注册（NVCC 13.2.0，x86-64）"
> _Z14vector_add_f32PKfS0_Pfm:
>         ...
>         call    __cudaPopCallConfiguration
>         ...
>         call    cudaLaunchKernel
>         ...
> _ZL24__sti____cudaRegisterAllv:
>         ...
>         movl    $_ZL15__fatDeviceText, %edi
>         call    __cudaRegisterFatBinary
>         ...
>         call    __cudaRegisterFunction
>         ...
> _ZL15__fatDeviceText:
>         .long   1180844977
>         .long   1
>         .quad   fatbinData
> ```
>
> 第一个字 1180844977 就是 0x466243B1，fatbin 包装头的魔数。

### 2. PTX：与具体 GPU 无关的指令

下面是 NVCC 13.2.0 为 `vector_add_f32` 生成的 PTX（在 Compiler Explorer 上编译，`-O3 -arch=sm_80`）：

```text title="vector_add_f32 的 PTX（NVCC 13.2.0，-O3 -arch=sm_80）"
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

### 3. SASS：真正执行的 22 条指令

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
- 操作数里的 `c[0x0][…]` 是 constant bank 0：`c[0x0][0x0]` 是 `blockDim.x`；kernel 的四个参数 `a`、`b`、`c`、`n` 依次在 `0x160`、`0x168`、`0x170`、`0x178`，各 8 字节。[「两个必备的编译选项」一节](#6-两个必备的编译选项)里 `-Xptxas -v` 打印的 `cmem[0]` 就是这块。
- [边界检查](#sass-guard)：两条 `ISETP` 分别比较 `i` 的低 32 位和高 32 位，越界的线程直接 `EXIT`。
- [读](#sass-load)、[加](#sass-fadd)、[写](#sass-store)是 `LDG`、`FADD`、`STG`，`G` 表示 global memory；`LDG.E.CONSTANT` 就是 PTX 里的 `.nc`。
- 寄存器换成了真实的 `R0`–`R9`；ptxas 报告这个 kernel 一共用 12 个寄存器。
- BF16 版本的结构一样，读写换成 `LDG.E.U16.CONSTANT` / `STG.E.U16`，加法是一条 `HFMA2.BF16_V2`（a × 1 + b），用 10 个寄存器。

### 4. 一个线程从头走到尾

取 block 3 里 `threadIdx.x = 37` 的线程，它在 warp 1 的 lane 5，负责 i = 3 × 256 + 37 = 805。把上面的 SASS 按顺序执行一遍，看每一步写了哪个寄存器、数据走到了哪一级存储。图里的**记分板**是调度器为每个 warp 保存的一份记录，记着哪些寄存器的数据还没回来：

{% include anim.html name="cuda-programming-model-and-first-kernel-sass-steps" title="vector_add_f32 的一个 lane 逐条执行 SASS（block 3、warp 1、lane 5，a 与 b 取 vector_add.cu 里的初始值）" %}

**说明**：

- **等待只发生在第 8 步**。两条读连着发出，不互相等；算 c 的地址也不用等。直到 `FADD` 要用 R5 和 R2，这个 warp 才停住，约 850 个周期后数据回来才能继续。
- **等待期间调度器在发别的 warp**。上一章算的「在飞的读」，就是所有停在第 8 步的 warp 手里的那两条读。
- **22 条指令里只有 1 条是加法**，2 条读、1 条写，其余都在算编号、比较和算地址。让一个线程处理多个元素，这些开销也被摊薄。

这 22 条指令分别由哪种执行单元做、用到哪些存储（单元的划分按 [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) 对各条流水线的说明）：

| 做什么 | 指令 | 条数 | 执行单元 | 寄存器与存储 |
|---|---|---:|---|---|
| 设栈指针 | `IMAD.MOV` | 1 | fma | 常量 bank → 寄存器；本例用不到栈，编译器照例生成 |
| 算 i | `S2R` × 2、`IMAD.MOV`、`IMAD.WIDE` | 4 | lsu 读特殊寄存器<br/>fma 做整数乘加 | 特殊寄存器、常量 bank → 寄存器 |
| 边界检查 | `ISETP` × 2、`EXIT` | 3 | alu 比较<br/>分支单元 | 寄存器、常量 bank → 谓词寄存器 P0 |
| 算 a、b 的地址 | `IMAD.SHL`、`SHF`、`ULDC`、`IADD3` × 4 | 7 | fma、alu<br/>`ULDC` 整个 warp 只做一份 | 64 位地址占两个寄存器 |
| 读 a、b | `LDG` × 2 | 2 | lsu | HBM → L2 → L1 → 寄存器 |
| 算 c 的地址 | `IADD3` × 2 | 2 | alu | 寄存器 |
| 相加 | `FADD` | 1 | fma（FP32 单元，一个 warp 分两拍） | 寄存器 |
| 写 c | `STG` | 1 | lsu | 寄存器 → L1 → L2，之后写回 HBM |
| 结束 | `EXIT` | 1 | 分支单元 | — |

Table: `vector_add_f32` 的 22 条 SASS：执行单元、寄存器与存储

再从整个 warp 的角度看中间那次等待：两条读怎样发出去，经过哪几级存储，数据怎样回来，调度器这段时间在做什么：

```mermaid
%% 图：vector add 的一个 warp 两条 LDG 的往返：调度器不等，转去发其他 warp；数据写回寄存器、清掉记分板标记后才发 FADD
sequenceDiagram
    participant SCH as warp 调度器
    participant RF as 寄存器与记分板
    participant LSU as load/store 单元
    participant L1 as L1
    participant L2 as L2
    participant HBM as HBM
    participant FP as FP32 单元
    SCH->>LSU: warp 1 的 LDG（读 a）
    SCH->>RF: R5 标为未就绪
    SCH->>LSU: warp 1 的 LDG（读 b）
    SCH->>RF: R2 标为未就绪
    Note over SCH: warp 1 的 FADD 要用 R5、R2，发不出<br/>转去发其他 warp 的指令
    LSU->>L1: 每条 LDG 的 32 个连续地址<br/>合并成 4 个 32 字节 sector
    L1->>L2: 第一次读，L1 没有
    L2->>HBM: L2 也没有，读 DRAM
    HBM-->>L2: 数据（约 850 个周期后）
    L2-->>L1: 数据
    L1-->>RF: 写进 R5、R2，清掉未就绪标记
    SCH->>FP: warp 1 的 FADD
    FP-->>RF: 结果写进 R9
    SCH->>LSU: warp 1 的 STG
    LSU->>L1: 写 c
    L1->>L2: 写进 L2，之后由 L2 写回 HBM
```

### 5. `-arch` 怎么选：fatbin 与前向兼容

`-arch=sm_80` 是下面这条的缩写：

```bash title="-arch=sm_80 的完整写法"
nvcc -gencode arch=compute_80,code=sm_80 -gencode arch=compute_80,code=compute_80 ...
```

两个名字管两件事：

- `compute_XX` 是**虚拟架构**，决定 PTX 里可以用哪些指令；
- `sm_XX` 是**真实架构**，决定 SASS 给哪一代 GPU 用。

所以这条命令往 fatbin 里放了两样东西：sm_80 的 SASS，和 compute_80 的 PTX。前者让 A100 直接加载，后者让更新的 GPU 也能跑：

![-arch=sm_80 编出的可执行文件：fatbin 嵌在 .nv_fatbin 段里，装一份 sm_80 的 cubin 和一份 compute_80 的 PTX](/img/in-post/cuda-programming-model-and-first-kernel-fatbin-layout.svg)

程序启动时，driver 按当前的 GPU 在 fatbin 里挑：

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

**说明**：

- **SASS 只在同一大版本内向前兼容**：sm_80 的 SASS 能在 sm_86（RTX 30 系）、sm_89（L40）上跑，不能在 sm_90（H100）上跑。
- **PTX 能编到以后的各代**：compute_80 的 PTX 可以由 driver 当场编成 sm_90 或更新的 SASS，这叫即时编译（JIT）。反过来不行，compute_90 的 PTX 不能在 A100 上用。
- **JIT 的代价**是第一次加载要多等几秒到几十秒（结果缓存在 `~/.nv/ComputeCache`），而且用不上新一代独有的指令。
- **两样都没有就报错**：只写 `-gencode arch=compute_80,code=sm_80`（没有 PTX）编出的程序，在 H100 上会得到 `cudaErrorNoKernelImageForDevice`。

要直接支持多代 GPU，就写多个 `-gencode`，每一代放一份 SASS，再附一份最高版本的 PTX 给以后的 GPU：

```bash title="多个 -gencode 得到 fatbin"
nvcc -gencode arch=compute_80,code=sm_80 \
     -gencode arch=compute_86,code=sm_86 \
     -gencode arch=compute_90,code=sm_90 \
     -gencode arch=compute_90,code=compute_90 \
     -o kernel kernel.cu
```

PyTorch 的 wheel 也这样编，目标列表由环境变量 `TORCH_CUDA_ARCH_LIST` 给出，随 CUDA 版本变：v2.14.0 的 CUDA 13.2 版（x86-64）包含 7.5、8.0、8.6、9.0、10.0、12.0，从 Turing 到 Blackwell（`.ci/manywheel/build_env_setup.py`）；正式版只放 SASS，不附 PTX。架构每多一个，编译时间和文件大小就多一份。

> [!NOTE] Java 经验参照：字节码与 PTX
> `javac` 产出的字节码不绑定某种 CPU，由 JVM 在运行时编成本机机器码；PTX 同样不绑定某一代 GPU，由 driver 在加载时编成这张卡的 SASS，所以一份 PTX 能跑在编译时还不存在的架构上。对不上的有两处：HotSpot 先解释执行、找出热点方法再编译，CUDA 没有解释执行这一档，PTX 必须先编成 SASS 才能运行，而 fatbin 里有匹配的 SASS 时根本不做 JIT；JIT 出的 SASS 默认写进磁盘上的 compute cache，之后的进程直接复用，driver 升级后才作废。

### 6. 两个必备的编译选项

`-lineinfo` 让 SASS 带上源码行号映射，Nsight Compute 的 Source 视图与 `compute-sanitizer` 的报错都靠它。它**不**影响优化（不同于 `-G`，后者关闭所有优化、只用于单步调试），所以 benchmark 时也可以开着。

`--ptxas-options=-v`（或 `-Xptxas -v`）让 ptxas 打印每个 kernel 的资源用量：

```text title="-Xptxas -v 打印的资源用量（NVCC 13.2.0，Compiler Explorer）"
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z14vector_add_f32PKfS0_Pfm' for 'sm_80'
ptxas info    : Function properties for _Z14vector_add_f32PKfS0_Pfm
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 12 registers, used 0 barriers, 384 bytes cmem[0]
ptxas info    : Compile time = 1.435 ms
```

寄存器数随 CUDA 版本略有不同。要看的数字：

- **registers**：每线程用了多少寄存器，直接决定 occupancy 上限。每 SM 65536 个寄存器，一个用 R 个寄存器、T 个线程的 block 最多能驻留 $$\lfloor 65536 / (R \cdot T) \rfloor$$ 个（还受其他限制）。R = 12、T = 256 时这一项允许 21 个（按每 warp 256 个寄存器的分配粒度取整后是 16 个），远超 2048 线程上限对应的 8 个，不构成限制；R = 128 时只剩 2 个 block、512 线程，占 SM 容量的 25%。寄存器文件怎样按 warp 切分，见[《GPU 为什么这样设计》的「一个 SM 能驻留多少 warp」一节](/gpu-architecture-and-roofline.html#5-一个-sm-能驻留多少-warp)。
- **cmem[0]**：constant bank 0 的用量。kernel 参数就放在这里，第 3 节 SASS 里的 `c[0x0][0x160]`–`c[0x0][0x178]` 读的就是它。
- **spill stores / loads**：寄存器不够时编译器把变量溢出到 local memory（实际在 L1/L2/HBM）。非零就要警惕，[《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html)会反复看这个数字。
- **stack frame**：非零通常意味着递归、大数组或未内联的函数调用。
- **smem**：静态 shared memory 用量。本篇的 kernel 不用 shared memory，所以输出里没有这一项；从[《按行归约（上）——共享内存与 reduction》](/row-wise-reduction-shared-memory.html)开始会出现 `bytes smem`。

本系列 CUDA 示例的默认编译命令：

```bash title="本系列 CUDA 示例的默认编译命令"
nvcc -O3 -arch=sm_80 -lineinfo --ptxas-options=-v -o vector_add vector_add.cu
```

### 7. 工具链地图

到这里已经用过 `nvcc`、`ptxas` 和 `-Xptxas -v`。把它们和后面要用的工具放到源码 → 机器码 → 执行这条路径上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：工具链地图：nvcc、PTX、SASS、Nsight Systems、Nsight Compute 各看什么
flowchart TB
    classDef tool fill:#f3f4f6,stroke:#6b7280,stroke-dasharray:4 3
    CU[".cu 源码"] -->|"nvcc 前端"| PTX["<b>PTX</b><br/>虚拟 ISA，与具体 GPU 无关"]
    PTX -->|"ptxas"| SASS["<b>SASS</b><br/>sm_80 真实机器码"]
    SASS --> FAT["<b>fat binary</b><br/>几代架构的 SASS + 一份 PTX"]
    FAT -->|"加载；遇到没有对应 SASS 的新 GPU<br/>驱动 JIT 编译 PTX"| RUN["在 GPU 上执行"]
    PTX -.-> T1["<b>nvcc -ptx：编译器有没有发出想要的指令</b><br/>例如本篇的 ld.global.nc、add.f32"]:::tool
    SASS -.-> T2["<b>看 SASS 的工具</b><br/>• -Xptxas -v：寄存器数、shared、spill 字节<br/>• cuobjdump -sass / nvdisasm：最终指令序列、控制流图"]:::tool
    RUN -.-> T3["<b>看运行过程的工具</b><br/>• nsys：kernel 之间的间隙、launch 开销、CPU/GPU 重叠<br/>• ncu：单 kernel 的带宽/算力利用率、occupancy、stall 原因<br/>• compute-sanitizer：越界、未初始化读、竞争"]:::tool
```

| 工具 | 看什么 |
|---|---|
| `nvcc -ptx` | 编译器有没有发出想要的指令 |
| `-Xptxas -v` | 每个 kernel 的寄存器数、shared memory、溢出字节 |
| `cuobjdump -sass` / `-ptx` / `--list-elf` | 从可执行文件里取出 SASS、PTX，或列出装了哪几代 |
| `nvdisasm` | 反汇编 cubin，能输出控制流图 |
| `nsys`（Nsight Systems） | 时间花在哪个 kernel、哪段空隙上 |
| `ncu`（Nsight Compute） | 单个 kernel 为什么慢：带宽、occupancy、warp 在等什么 |
| `compute-sanitizer` | 越界、未初始化读、竞争 |

Table: CUDA 工具链：各工具看什么

`compute-sanitizer` 在[第九章](#九出错了怎么查)用，`nsys` 和 `ncu` 是[《剖析——从理论下界到 ncu》](/kernel-profiling-from-lower-bound-to-ncu.html)的内容。

## 八、warp 怎样执行分支

vector add 里有一个 `if (i < n)`。每条指令发给 32 个 lane，如果它们在 `if` 上走了不同的路，会怎样？

### 1. 奇偶分支：两条路都走

每条 warp 指令带一个 32 位的 **active mask**，第 k 位表示 lane k 是否真正执行这条指令。看一个奇偶 lane 走不同路的例子：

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

一个 warp 一次只能发一条指令，所以它把两条路都走一遍：先只开偶数 lane 执行 `f`，再只开奇数 lane 执行 `g`。总时间 = T(f) + T(g)，每一趟只有一半 lane 在做有用功。分支越多损失越大，极端情况是 32 个 lane 各走各的路，吞吐降到 1/32。

### 2. 哪些分支没有代价

代价只在 warp 内部走了不同的路时才有。按 warp 边界对齐的分支没有代价：

```cpp title="按 warp 边界对齐的分支：无发散"
if (threadIdx.x < 32) { ... }        // warp 0 全走 if，其他 warp 全跳过：无发散
if ((threadIdx.x / 32) % 2 == 0) { ... }   // 偶数 warp 走、奇数 warp 不走：无发散
if (i < n) c[i] = a[i] + b[i];       // 只有最后一个 warp 可能发散，可忽略
```

所以 vector add 的边界检查几乎免费：整个 grid 里最多有一个 warp 会部分被挡住。要小心的是按元素值决定走哪条路的分支，那时同一个 warp 里的 lane 各不相同。

**分歧之后不能假定步调一致。** 从 Volta 起，每个线程有自己的程序计数器，编译器和硬件不保证走了不同分支的 lane 何时重新会合。warp 内的线程要交换数据时，必须用 `__syncwarp()` 或名字带 `_sync` 的原语写明谁参与。vector add 没有线程间通信，用不上；[《按行归约（上）——共享内存与 reduction》](/row-wise-reduction-shared-memory.html#四warp-shufflewarp-内交换数据)会用到，也在那里展开。

## 九、出错了怎么查

前面几章留下了几处容易写错的地方：漏掉边界检查（第三章），以及 warp 里的线程之间少了同步（第八章）。这些错误大多不会当场报错。这一章讲它们怎样报出来，以及怎样找到。

这一章的工具输出取自 NVIDIA 手册（Compute Sanitizer 2026.4、CUDA-GDB 13.5），例子的源码也来自手册和它配套的示例仓库。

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

launch 后紧跟一个 `cudaGetLastError()` 可以捕获同步的配置错误；要捕获 kernel 执行中的异步错误，必须在它后面同步一次再查。`CUDA_CHECK(cudaGetLastError());` 就是这个用法，[第一个程序](#3-编译运行检查结果)的 ② 里已经写了。PyTorch 里对应的是 `C10_CUDA_KERNEL_LAUNCH_CHECK()`（`c10/cuda/CUDAException.h`，v2.14.0），它抛出带文件行号的 C++ 异常。

调试时可以设环境变量 `CUDA_LAUNCH_BLOCKING=1`，让每次 launch 变成同步的，错误就会精确地停在出错的那一行；PyTorch 的报错信息里推荐它也是这个原因。

### 2. 从现象到工具

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：从现象到工具：先看是报错、结果不对，还是卡住
flowchart TB
    S["<b>kernel 有问题</b>"]
    S -->|"报错"| A["<b>先定位是哪个 kernel</b><br/>• CUDA_LAUNCH_BLOCKING=1<br/>• 报错停在真正出错的 launch 上"]
    S -->|"不报错，结果不对"| B["<b>查线程之间的配合</b><br/>• 先跑 memcheck，排除越界<br/>• racecheck：漏了同步<br/>• initcheck：读了没写过的显存"]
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

第一步总是缩小到一个 kernel。[上一节](#1-同步错误与异步错误)讲过，错误要到下一个同步点才报出来，设 `CUDA_LAUNCH_BLOCKING=1` 之后，每次 launch 都等 kernel 做完，报错就停在出错的那一次。它只告诉你是哪个 kernel，不告诉你是哪个线程、哪一行，后面的工具接着回答这个问题。

### 3. `printf` 与 `assert`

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

```cpp title="aten/src/ATen/native/cuda/IndexKernel.cu（v2.14.0，节选）"
int64_t index = *reinterpret_cast<int64_t*>(index_ptrs[i] + offsets[2]);
CUDA_KERNEL_ASSERT(-sizes[i] <= index && index < sizes[i] && "index out of bounds");
```

用 PyTorch 时遇到 `CUDA error: device-side assert triggered`，就是这类断言失败了。报错的 Python 行往往不是出错的那一行，要做两件事：

- **看 stderr 里 `Assertion ... failed` 那一行**：它写明了是哪个文件、违反了什么条件。最常见的原因是标签或 token id 超出了范围。
- **把同样的输入放到 CPU 上再跑一次**：CPU 版本会当场报错，信息也更完整。

断言失败和越界一样是粘性错误，之后的 CUDA 调用都会失败，要重启进程。

### 4. `compute-sanitizer`：越界的是哪个线程

用一个小一点的 vector add：$$n = 1000$$，每个 block 256 个线程，grid 取 4，一共 1024 个线程。如果漏掉 `if (i < n)`，最后 24 个线程就会越界：

把 `first_add.cu` 里的边界检查去掉就是这样：

```cpp title="去掉边界检查的 vector add"
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  c[i] = a[i] + b[i];          // 原来是 if (i < n) c[i] = a[i] + b[i];
```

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

### 5. 结果时对时错：漏了同步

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
- **synccheck 查不到「少来了几个线程」**。`__syncwarp()` 的 mask 里声明了 32 个线程、实际只来了一部分时，手册写明它查不出来；只能查出反过来的情况：线程来了，却没有写进 mask。

怎样把这四项放进自动测试，见[《测试与 benchmark——证明一个 kernel 又对又快》的「把测试放进 compute-sanitizer 里跑」一节](/testing-and-benchmarking-a-kernel.html#6-把测试放进-compute-sanitizer-里跑)。

### 6. `cuda-gdb`：停在某个线程上

工具没有报告，结果还是不对，就要看中间值。`cuda-gdb` 是能停在 GPU 代码里的 gdb，原来的命令都能用，GPU 相关的命令前面加 `cuda`。编译时加 `-g -G`：`-g` 给 CPU 代码加调试信息，`-G` 给 GPU 代码加调试信息，并且关掉优化。

手册的例子是一个 256 个线程的 kernel，每个线程把一个 8 位数的二进制位倒过来，写进 shared memory 的 `array`：

```text title="cuda-gdb 的一次会话（CUDA-GDB 手册，bitreverse，节选）"
$ nvcc -g -G bitreverse.cu -o bitreverse
$ cuda-gdb bitreverse
(cuda-gdb) break bitreverse
(cuda-gdb) run
[Switching focus to CUDA kernel 0, grid 1, block (0,0,0), thread (0,0,0),
 device 0, sm 0, warp 0, lane 0]
Breakpoint 2, bitreverse<<<(1,1,1),(256,1,1)>>> (data=0x110000) at bitreverse.cu:9
(cuda-gdb) info cuda threads
  BlockIdx ThreadIdx To BlockIdx ThreadIdx Count            Virtual PC      Filename  Line
*  (0,0,0)   (0,0,0)     (0,0,0) (255,0,0)   256 0x0000000000866400 bitreverse.cu     9
…
(cuda-gdb) print array[0]@12
$7 = {0, 128, 64, 192, 32, 160, 96, 224, 16, 144, 80, 208}
(cuda-gdb) cuda thread 170
[Switching focus to CUDA kernel 0, grid 1, block (0,0,0), thread (170,0,0),
 device 0, sm 0, warp 5, lane 10]
```

和 CPU 上的 gdb 相比，多出来的概念是**焦点**（focus）。同时停下来的线程有很多，`print`、`next` 作用在哪一个上，由焦点决定，用 `cuda block 1 thread 3` 这样的命令切换。

最后一行同时给出了两套编号。kernel、block、thread 是代码里的编号，sm、warp、lane 是它在硬件上的位置。线程 170 在 warp 5 的 lane 10，和[第三章](#5-block-怎样切成-warp)的算法一致：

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

### 7. 停下的那一行，不一定是出错的那一行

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

### 8. 卡住了，或者重现不了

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

## 十、本文小结

### 1. 执行全貌回顾

一个 vector add 从源码到跑完，经过编译、分配、发射、执行、同步五步。把前面各章的机制放回同一张图：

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
    WARP <-->|"每线程读 8 字节、写 4 字节"| HBM["<b>HBM 显存：标称 2.0 TB/s</b><br/>vector add 的瓶颈：3 GiB 至少 1.61 ms（第六章）"]:::bot
    STREAM -.->|"event 记下 GPU 时间戳"| SYNC["<b>同步点</b><br/>• cudaEventSynchronize、cudaMemcpy 等<br/>• 异步错误在这里才报出（第五、九章）"]:::h
    SYNC -.->|"CPU 拿到时间、结果或错误码"| HOST
```

图里的几样东西存放的地方和寿命各不相同，读代码时容易混：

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

### 2. 要点回顾

- kernel 只写一个线程做什么；CPU 用 `<<<grid, block, 0, stream>>>` 发射。全局索引是 `blockIdx.x * blockDim.x + threadIdx.x`，grid 向上取整，所以边界检查不可省。
- block 线性化后每 32 个线程切成一个 warp，`x` 变化最快；block 取 32 的倍数，从 256 开始。
- launch 立即返回，只是把命令放进 stream；不指定 stream 的工作进入默认 stream，它和阻塞式 stream 互相等待。计时用 event，不用 CPU 时钟。
- 测量前先算下界：FP32 3 GiB 是 1.61 ms，BF16 1.5 GiB 是 0.81 ms。计时要 flush L2、warmup、取中位数。
- FP32 版本估计 1.8–2.0 ms，接近可达屋顶；BF16 版本估计 1.0–1.34 ms，因为在飞的读最多 8 KB，而喂满带宽要 7.4 KB，几乎没有余量。
- device 代码先成 PTX，再由 ptxas 变成 SASS；`-arch=sm_80` 把两者都放进 fatbin。SASS 只在同一大版本内向前兼容，PTX 可以 JIT 到以后各代。
- 同一个 warp 走了两条路，时间是两条路之和；按 warp 对齐的分支没有代价。
- 异步错误到下一个同步点才报，而且之后所有调用都失败；越界可能根本不报，要用 `compute-sanitizer` 的 `memcheck`，漏掉的同步用 `racecheck`。要看中间值用 `cuda-gdb`，它的单步以 warp 为单位；卡住就 attach 上去看哪个 kernel 在跑，重现不了就留 GPU core dump。

### 3. 速查表

| 项 | 值 |
| --- | --- |
| 全局索引（1D） | `i = blockIdx.x * (size_t)blockDim.x + threadIdx.x` |
| 全局索引（2D） | `row` 用 `y`，`col` 用 `x` |
| block 大小 | 32 的倍数，常用 128–256，上限 1024 |
| grid 大小 | `(n + block - 1) / block` |
| warp 划分 | `linear = x + y*bdx + z*bdx*bdy`；`warp = linear / 32` |
| 每 SM 上限（A100） | 2048 线程 / 64 warp / 32 block / 65536 寄存器 / 164 KB shared |

Table: launch 配置速查

| 项 | 值 |
| --- | --- |
| `-arch=sm_80` | sm_80 的 SASS + compute_80 的 PTX |
| `-gencode arch=compute_80,code=sm_80` | 只有 SASS，不能在 H100 上跑 |
| 多个 `-gencode` | 每代一份 SASS，再附一份最高版本的 PTX |
| `-lineinfo` | 源码行号映射，不影响优化，常开 |
| `-Xptxas -v` | 打印寄存器、溢出、shared memory 用量 |
| `-G` | 关闭优化，仅单步调试，不能用来测性能 |

Table: 编译选项速查

| 项 | 值 |
| --- | --- |
| 计时 | `cudaEventRecord` / `cudaEventElapsedTime`；Python 用 `torch.cuda.Event` |
| warmup | 10 次：模块加载、JIT、升频 |
| L2 flush | 每次计时前对 128 MB 缓冲区 `cudaMemsetAsync` |
| 统计 | 中位数 |
| stream | PyTorch 扩展里用 `at::cuda::getCurrentCUDAStream()` |

Table: `bench` 脚手架要点

## 十一、自测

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

4. kernel 里越界写了一次，程序在几百行之后的 `cudaMemcpy` 报 illegal memory access，为什么在那里报？之后还能继续用这个 context 吗？

   <details markdown="1"><summary>答案</summary>

   CUDA 异步错误在下一次同步点才被报出；粘性错误让整个 context 不可恢复，之后所有调用都返回同一个错。调试用 `CUDA_LAUNCH_BLOCKING=1` 让每次 launch 同步以定位到真正的 kernel，或用 `compute-sanitizer`。

   </details>

5. 依次提交：s1 上的 kernel A、默认 stream 上的 kernel B、s2 上的 kernel C，s1、s2 都用 `cudaStreamCreate` 创建。三个 kernel 的执行顺序是什么？s2 改用 `cudaStreamNonBlocking` 创建呢？

   <details markdown="1"><summary>答案</summary>

   A → B → C 串行：B 在 legacy 默认 stream 上，要等之前提交到阻塞式 stream 的 A 做完；C 在 B 之后提交到阻塞式的 s2，要等 B 做完。s2 改成非阻塞后，C 不再等 B，可以和 A 并发；B 仍然等 A。三次 launch 都不阻塞 CPU。

   </details>

6. `-arch=sm_80` 编出的二进制在 H100（sm_90）上能跑吗？`-arch=compute_80` 呢？

   <details markdown="1"><summary>答案</summary>

   `sm_80` 生成 sm_80 的 SASS 加 compute_80 的 PTX；H100 是新的大版本，SASS 不兼容，driver 用 PTX JIT 编译后能跑（首次慢，用不上 Hopper 独有的指令）；只有 `compute_80` 则只有 PTX，全靠 JIT。同一大版本内（sm_80 → sm_86）SASS 向前兼容。

   </details>

7. BF16 vector add 改成 H100（132 个 SM、1.98 GHz、3.35 TB/s，延迟仍按 600 ns），每 SM 需要多少字节的读在飞？每线程一个元素够不够？

   <details markdown="1"><summary>答案</summary>

   读占三分之二：$$3.35 \times 10^{12} \times \tfrac{2}{3} \times 600 \times 10^{-9} / 132 \approx 10.2$$ KB。每线程一个 BF16 时最多 64 × 2 × 64 B = 8 KB，连上限都不够，只有需要量的 0.8 倍。

   </details>

8. 在 PyTorch 里直接跑 `compute-sanitizer python test.py`，没有任何报告。能说明自己写的 kernel 没有越界吗？

   <details markdown="1"><summary>答案</summary>

   不能。PyTorch 的缓存分配器一次申请一大块显存，再切给各个 Tensor，越界写进旁边的 Tensor 时，地址仍在这一大块里，memcheck 不报。设 `PYTORCH_NO_CUDA_MEMORY_CACHING=1` 再跑。

   </details>

9. 一个 block 有 256 个线程，`cuda-gdb` 的焦点在线程 70。执行一次 `next`，哪些线程会前进？

   <details markdown="1"><summary>答案</summary>

   70 = 2 × 32 + 6，在 warp 2 的 lane 6。warp 2 里的活跃线程（64 到 95）一起前进，其他 7 个 warp 不动。如果这一行是 `__syncthreads()`，整个 block 都会走到它后面。

   </details>

10. 第九章的求和 kernel 漏了 `__syncthreads()`，跑了 100 次，每次都得到 8128。可以不改吗？

   <details markdown="1"><summary>答案</summary>

   不可以。100 次都正确，只说明这 100 次里其他 warp 恰好都先写完了。换一块卡、换一个编译选项，或者同时有别的 kernel 在跑，先后顺序就可能改变。racecheck 只看读写之间有没有同步，结果正确时也会报告。

   </details>

[^q0]: 下界先算：$$n = 2^{28}$$ 时 FP32 版读 2 写 1 共 3 GiB，A100 标称 2.0 TB/s 下至少 1.61 ms。估计能测到 1.8–2.0 ms，即标称带宽的 **80–90%**；BF16 版 1.5 GiB、下界 0.81 ms，估计 1.0–1.34 ms，即 **60–80%**。详见[第六章](#六第一次测量)。
[^q1]: 两个版本都有的一块是 DRAM 自己的开销（刷新、换行、读写换向），可达带宽约为标称的 87–92%，改 kernel 消除不了；FP32 版剩下的差距很小。BF16 版多丢的部分是在飞的读不够：喂满标称带宽，每个 SM 要约 7.4 KB 的读在飞，而每线程只读 2 字节时最多 8 KB，扣掉 warp 算地址、写回和等待 block 收尾的时间就不够了，要靠每线程一次取 16 字节来解决。launch 与尾部、grid 太小在本例里影响不到 1% 或不存在。详见[「差距去了哪里」一节](#6-差距去了哪里屋顶与在飞的读)。
