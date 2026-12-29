---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（11）：性能优化与调试"
subtitle: "Performance Optimization and Debugging in PyTorch"
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

前面八篇建立了 PyTorch 的执行模型：Tensor 如何存储（[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)），Autograd 如何记录反向（[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)），算子如何分发到 Kernel（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)），编译器如何把多个算子融合成更少的 Kernel（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）。每一篇都在某处留下一句"性能问题后面单独讨论"。

这一篇集中讨论性能，回答一个问题：

> **如何判断一个 PyTorch 程序慢，以及如何定位它为什么慢？[^q0]**

这个问题比"如何让它变快"更基础。AI-Infra 工作中大量的性能优化失败，不是因为不知道优化手段，而是因为**没有正确地测量**，或者**对着错误的瓶颈用力**：GPU 利用率只有 30% 时去优化 Kernel，显存碎片导致 OOM 时去减 batch，Python 开销占主导时去换更快的 cuBLAS 版本。

所以本文的重心是**性能模型**和**测量方法**，优化手段是模型推导出来的结论。

> **性能优化的第一步不是修改代码，而是回答"时间花在哪一层"。答错这个问题，之后所有努力都在错误的地方。**

本文的数字（延迟、带宽、利用率）除明确标注的硬件规格外均为示意，用于说明数量级和比例关系；具体值随硬件、驱动、PyTorch 版本变化。测量方法和分析框架比数字本身持久。

## 一、总览：一次 step 的时间去哪了

本文按**先测对、再归类、再开处方**组织：第二到第四章是度量，先弄清异步执行下怎样正确计时、怎样得到可信的数字、怎样从 Profiler 和 Nsight 的输出看出瓶颈属于哪一类；第五到第七章是时间维度的五类瓶颈，按 CPU 侧、GPU 侧、两侧之间分章，每章给出诊断和处方；第八章是空间维度，显存；第九章用一个 Transformer block 的训练 step 把这套流程完整走一遍。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：度量三章、时间维度三章、空间维度一章，最后一个完整案例
flowchart TB
    subgraph MEASURE["度量（第二至四章）"]
        direction TB
        C2["<b>异步执行模型（第二章）</b><br/>• time.time() 为什么会骗你<br/>• Stream 是队列<br/>• 同步是测量的边界"]
        C3["<b>Benchmark 方法（第三章）</b><br/>• torch.utils.benchmark 与 warmup<br/>• 口径决定结论<br/>• 正确性测试先于性能"]
        C4["<b>Profiler 与 Nsight（第四章）</b><br/>• torch.profiler 的表格与时间线<br/>• Nsight Systems 与 Nsight Compute<br/>• 从形态到归类"]
        C2 -- "计时边界定了，怎样得到稳定的数" --> C3
        C3 -- "数可信了，看时间花在哪一类" --> C4
    end
    subgraph TIME["时间维度（第五至七章）"]
        direction TB
        C5["<b>CPU 侧瓶颈（第五章）</b><br/>• Python-bound 与 Launch-bound<br/>• 六个处方：增大 batch、融合、CUDA Graphs 等"]
        C6["<b>GPU 侧瓶颈（第六章）</b><br/>• Memory-bound 与 Compute-bound<br/>• Roofline<br/>• 处方：融合、低精度、数据布局"]
        C7["<b>两侧之间的瓶颈（第七章）</b><br/>• Sync-bound 与隐式同步点<br/>• 批量取回、异步拷贝、多 Stream 重叠<br/>• 特例：数据加载"]
        C5 -- "Kernel 变大后，瓶颈移到 GPU" --> C6
        C6 -- "两侧互相等待" --> C7
    end
    C8["<b>显存（第八章）</b><br/>• 构成与 Caching Allocator<br/>• 碎片、峰值、泄漏<br/>• 时间与空间的交换"]
    C9["<b>完整案例（第九章）</b><br/>• Transformer block 的训练 step<br/>• 四轮修改与优化报告"]
    C4 -- "GPU 稀疏、CPU 在忙" --> C5
    C7 -- "时间之外的另一个维度" --> C8
    C8 -- "诊断流程在一个真实 step 上走一遍" --> C9
    classDef measure fill:#f4f4f4,stroke:#888,color:#222
    classDef time fill:#fdecea,stroke:#c62828,color:#222
    classDef space fill:#e8f5e9,stroke:#2e7d32,color:#222
    classDef case fill:#eef4fb,stroke:#5b8dc9,color:#222
    class C2,C3,C4 measure
    class C5,C6,C7 time
    class C8 space
    class C9 case
```

**说明**：

- **异步执行模型**：CPU 把 Kernel 提交到 Stream 后立即返回，计时必须在同步点之间做（[第二章](#二度量1异步执行模型正确计时的前提)）。
- **Benchmark 方法**：用 `torch.utils.benchmark`、先 warmup、明确测什么、先过正确性测试、控制变量（[第三章](#三度量2benchmark-方法怎么得到可信的数字)）。
- **Profiler 与 Nsight**：读 `torch.profiler` 的表格和时间线，必要时用 Nsight Systems 看系统时间线、Nsight Compute 看单个 Kernel，把形态归到五类之一（[第四章](#四度量3profiler-与-nsight怎么看出瓶颈属于哪一类)）。
- **CPU 侧瓶颈**：每个算子在 CPU 上有固定成本，Kernel 太小或 Python 太多时 GPU 空等；六个处方从增大 batch 到把非计算工作移出循环（[第五章](#五时间维度1cpu-侧python-bound-与-launch-bound)）。
- **GPU 侧瓶颈**：用 Arithmetic Intensity 和 Roofline 判断 Kernel 卡在带宽还是算力，处方是融合、低精度和数据布局（[第六章](#六时间维度2gpu-侧memory-bound-与-compute-bound)）。
- **两侧之间的瓶颈**：隐式同步点让两侧轮流空闲，处方是降低同步频率、异步拷贝、多 Stream 重叠（[第七章](#七时间维度3两侧之间sync-bound)）。
- **显存**：训练显存的构成、`allocated` 与 `reserved`、碎片、峰值和泄漏，以及 Activation Checkpointing 这类时间与空间的交换（[第八章](#八空间维度显存)）。
- **完整案例**：一个 Transformer block 的训练 step，按诊断流程归类、修改、复测，最后写出优化报告（[第九章](#九一个完整案例transformer-block-的训练-step)）。

一次训练 step 从取 batch 到参数更新，要穿过下面这些环节。本文的五类时间瓶颈和显存问题，各自落在其中一个环节上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：一次训练 step 穿过的环节，以及五类瓶颈和显存各自所在的位置
flowchart TB
    DL["<b>DataLoader（第七章 §8）</b><br/>• worker 进程加载与 collate<br/>• pin-memory 线程把 batch 放进 pinned memory"]
    PY["<b>Python 训练循环（第五章）</b><br/>• 解释执行、nn.Module 钩子、日志<br/>• 时间花在这里：Python-bound"]
    OP["<b>每个算子的 CPU 路径（第五章）</b><br/>• Python Binding、Dispatcher、Autograd 记录、cudaLaunchKernel<br/>• Kernel 太小时这段成本占主导：Launch-bound"]
    ST["<b>CUDA Stream（第二章）</b><br/>命令队列：入队即返回，GPU 按序取出"]
    KN["<b>GPU 执行 Kernel（第六章）</b><br/>• 搬数据先到显存带宽上限：Memory-bound<br/>• 做算术先到峰值算力上限：Compute-bound"]
    SY["<b>同步点（第七章）</b><br/>• .item()、.cpu()、synchronize()<br/>• CPU 阻塞到队列排空；过于频繁：Sync-bound"]
    AL["<b>CUDA Caching Allocator（第八章）</b><br/>• 向驱动申请 Segment，切成 Block 分给 Tensor<br/>• reserved 与 allocated、碎片、峰值、泄漏"]
    OB["<b>测量（第二至四章）</b><br/>• synchronize、CUDA Event 定计时边界<br/>• torch.profiler、Nsight Systems 看两条时间线<br/>• Nsight Compute 看单个 Kernel"]
    DL -- "取出 batch，发起 H2D 拷贝" --> PY
    PY -- "逐个调用算子" --> OP
    OP -- "提交 Kernel" --> ST
    ST -- "按提交顺序执行" --> KN
    KN -- "CPU 需要结果时" --> SY
    SY -- "返回后继续下一行、下一步" --> PY
    OP -- "为输出 Tensor 申请显存" --> AL
    AL -- "Kernel 读写这些 Block" --> KN
    OB -. "CPU 时间线" .-> OP
    OB -. "GPU 时间线" .-> KN
    classDef cpu fill:#fde9d9,stroke:#c0392b;
    classDef gpu fill:#e8f5e9,stroke:#1e8449;
    classDef mid fill:#fff4d6,stroke:#b9770e;
    classDef obs fill:#f4f4f4,stroke:#888;
    class DL,PY,OP cpu;
    class KN,AL gpu;
    class ST,SY mid;
    class OB obs;
```

图里橙色是 CPU 侧，绿色是 GPU 侧，黄色是连接两侧的队列与同步。

- **DataLoader**：worker 进程加载样本并 collate，主进程的 pin-memory 线程把 batch 放进 pinned memory，训练循环取到后发起 Host 到 Device 的拷贝。它供不上时，GPU 整段空闲。
- **Python 训练循环**：主进程里解释执行的部分——循环本身、`nn.Module` 的调用钩子、日志。时间花在这里而不在提交 Kernel 上，是 Python-bound。
- **每个算子的 CPU 路径**：一次算子调用在 CPU 上经过 Python Binding、Dispatcher、Autograd 记录，最后 `cudaLaunchKernel`，固定成本约 10～30 µs，与 Tensor 大小无关。Kernel 的 GPU 时间比它还短，就是 Launch-bound。
- **CUDA Stream**：GPU 的命令队列。CPU 入队后立即返回，GPU 按提交顺序执行，所以 CPU 与 GPU 是两条异步的时间线，计时必须知道队列何时排空。
- **GPU 执行 Kernel**：一个 Kernel 只做搬数据和做算术两件事。先到显存带宽上限是 Memory-bound，先到峰值算力上限是 Compute-bound。
- **同步点**：CPU 要拿到 GPU 上的值（`.item()`、`.cpu()`）或显式调用 `synchronize()` 时，阻塞到队列排空。测量需要它；训练循环里太频繁，两侧轮流空闲，是 Sync-bound。
- **CUDA Caching Allocator**：进程内的显存分配器，向驱动申请大块 Segment，切成 Block 分给 Tensor，Tensor 释放后 Block 留在缓存池。显存的构成、碎片、峰值和泄漏都在这一层观察。
- **测量**：`synchronize` 与 CUDA Event 决定计时边界，`torch.profiler` 和 Nsight Systems 给出 CPU、GPU 两条时间线，Nsight Compute 给出单个 Kernel 的硬件指标。

第九章用一个 Transformer block 的训练 step，把这些环节上的诊断和处方完整走一遍。

### 1. 两条时间线

理解 PyTorch 性能的起点是一个事实：**CPU 和 GPU 是两个独立运行的处理器，通过一条队列连接**。

![CPU 提交与 GPU 执行的两条时间线](/img/in-post/pytorch-performance-optimization-and-debugging-cpu-gpu-queue.svg)

CPU 执行 Python 代码，走完[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)里的入口和分发，把 Kernel **提交**到 GPU 的队列（CUDA Stream）后**立即返回**，继续执行下一行 Python。GPU 从队列中按序取出 Kernel 执行。两者异步。

这意味着一次训练 step 的耗时由两条时间线中**较长的那条**决定，而且两条线上各有不同的瓶颈：

| 时间线 | 可能的瓶颈 | 典型表现 |
|---|---|---|
| CPU 侧 | Python 解释开销、Dispatcher 开销、Kernel launch 开销、数据加载 | GPU 空闲等待 CPU 提交，利用率低 |
| GPU 侧 | Kernel 计算受限、Kernel 访存受限 | GPU 忙，CPU 等待 GPU 完成 |
| 两者之间 | 同步点：CPU 必须等 GPU 结果才能继续 | 两条线都有空闲 |

Table: CPU 与 GPU 两条时间线上的瓶颈

### 2. 时间维度：五类瓶颈

把上表展开，一个 PyTorch 程序慢，几乎总是以下五类之一或其组合：

| 位置 | 类别 | 时间花在 | 判断依据 | 主要处方 |
|---|---|---|---|---|
| CPU 侧 | **Python-bound** | Python 解释、框架逻辑 | GPU 利用率低，CPU 100%，Profiler 中 Python 函数占主导 | 减少 Python 层操作次数、`torch.compile`、向量化 |
| ^^ | **Launch-bound** | 提交大量小 Kernel | GPU 利用率低，Kernel 平均耗时几微秒，数量多 | 增大 batch、算子融合、CUDA Graphs |
| GPU 侧 | **Memory-bound** | 搬运数据 | Kernel 达到显存带宽上限，算力利用低 | 融合减少中间结果、降低精度、改变数据布局 |
| ^^ | **Compute-bound** | 做算术 | Kernel 达到算力上限 | 用 Tensor Core（低精度）、更好的算法、更少的计算量 |
| 两侧之间 | **Sync-bound** | CPU 等 GPU 或 GPU 等 CPU | 时间线上两侧都有空洞，同步调用频繁 | 消除隐式同步点、异步数据传输、重叠通信与计算 |

Table: 五类瓶颈的判断依据与处方

同一个程序在不同条件下会落入不同类别：batch 很小时 launch-bound，batch 大了变 memory-bound，换成低精度后可能变 compute-bound。**优化就是不断把瓶颈从一类推到另一类，直到达到硬件上限或成本上限。**

### 3. 空间维度：显存

时间不是唯一的维度。显存决定了 batch 能开多大、模型能放多大——而 batch 大小反过来决定了上面五类中的哪一类是瓶颈。所以显存分析是性能分析的一部分，不是独立话题。

显存问题有自己的分类：

- **真的不够**：参数 + 梯度 + 优化器状态 + 激活值 超过物理显存
- **碎片**：allocated 远小于 reserved，有空间但不连续
- **泄漏**：allocated 随 step 单调增长
- **峰值**：平均占用不高，某一时刻（如反向开始时）尖峰 OOM

两个维度之间可以交换：Activation Checkpointing 用时间换空间；混合精度同时省时间和空间，代价是数值精度。

### 4. 工具地图

每种工具只能观察模型中的某几层。用错工具，看到的是噪声。

| 工具 | 观察什么 | 看不到什么 |
|---|---|---|
| `time.time()` + `synchronize` | 端到端墙钟时间 | 时间花在哪一层 |
| `torch.utils.benchmark` | 单个操作的稳定耗时 | 整体程序的行为 |
| `torch.profiler` | CPU 算子 / GPU Kernel 时间线、调用栈、显存事件 | Kernel 内部为什么慢 |
| Nsight Systems | 系统级时间线：CPU 线程、CUDA API、Kernel、内存拷贝、NVTX 标记 | Kernel 内部为什么慢 |
| Nsight Compute | 单个 Kernel 的硬件指标：占用率、带宽利用、指令吞吐 | 程序整体 |
| `torch.cuda.memory_*` / memory snapshot | 显存分配的时间线与调用栈 | 时间性能 |

Table: 性能工具地图：每种工具能看到什么

顺序通常是：先用 Profiler 或 Nsight Systems 确定**哪一类**瓶颈，再决定是否需要 Nsight Compute 深入**某个 Kernel**。绝大多数问题在第一步就能定位。

### 5. 诊断流程

所有性能工作遵循同一条流程，第九章的案例会完整走一遍：

1. 建立基线          可复现的测量脚本，固定输入、固定环境，记录数字
2. 设计正确性测试    改之前就要有：与参考实现比对，容差明确
3. 采集性能数据      Profiler / Nsight，看时间线而不是猜
4. 定位瓶颈          归入五类之一，确认是主要矛盾
5. 修改实现          一次只改一件事
6. 重新 Benchmark    同一脚本、同一环境
7. 确认没有回归      正确性测试通过；显存、精度、编译时间是否变差

其中"定位瓶颈"一步是一棵决策树：先看 GPU 泳道的形态，再看是谁在占时间，最后落到五类之一及其处方（工具与处方的完整对照见 §4 的表格和第四章 §6）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：定位瓶颈的决策树：先看 GPU 泳道形态，再看谁占时间，落到 Launch / Python / Sync / Memory / Compute 五类之一
flowchart TB
    tl["采集时间线：torch.profiler / nsys"] --> q1{"GPU 泳道的形态？"}
    q1 -->|"稀疏，大段空闲"| q2{"CPU 在忙什么？"}
    q1 -->|"与 CPU 泳道交替空洞"| sync["<b>Sync-bound</b><br/>第七章"]
    q1 -->|"密集，Kernel 首尾相接"| q3{"CUDA 时间被谁占？"}
    q2 -->|"cudaLaunchKernel 占大头<br/>Kernel 多而短"| launch["<b>Launch-bound</b><br/>第五章"]
    q2 -->|"Python 函数 / 框架逻辑"| py["<b>Python-bound</b><br/>第五章"]
    q3 -->|"add / layer_norm<br/>softmax 等逐元素与归约"| mem["<b>Memory-bound</b><br/>第六章"]
    q3 -->|"mm / bmm / conv"| comp["<b>Compute-bound</b><br/>第六章"]
    launch --> launch_rx["<b>处方</b><br/>• 增大 batch<br/>• 融合<br/>• fused 优化器<br/>• CUDA Graphs"]
    py --> py_rx["<b>处方</b><br/>• 向量化<br/>• compile<br/>• 预处理移出循环"]
    sync --> data["<b>特例：数据加载</b><br/>GPU 大段空白，CPU 停在 DataLoader"]
    data --> sync_rx["<b>处方</b><br/>• 批量 .item()<br/>• pinned + non_blocking<br/>• num_workers<br/>• prefetch"]
    mem --> mem_rx["<b>处方</b><br/>• 融合 / SDPA<br/>• bf16<br/>• 数据布局"]
    comp --> comp_rx["<b>处方</b><br/>• Tensor Core<br/>• bf16 / TF32<br/>• 减少计算量"]
    classDef cpu fill:#fde9d9,stroke:#c0392b;
    classDef gpu fill:#e8f5e9,stroke:#1e8449;
    classDef mid fill:#fff4d6,stroke:#b9770e;
    classDef rx fill:#f4f4f4,stroke:#888;
    class launch,py cpu;
    class mem,comp gpu;
    class sync,data mid;
    class launch_rx,py_rx,sync_rx,mem_rx,comp_rx rx;
```

### 6. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| | **度量与工具地图：归类之前必须先测对** | |
| 二 | 度量（1）：异步执行模型 | 正确计时的前提：Stream、同步是测量的边界 |
| 三 | 度量（2）：Benchmark 方法 | 怎么得到可信的数字：warmup、口径、正确性先于性能 |
| 四 | 度量（3）：Profiler 与 Nsight | 怎么看出瓶颈属于哪一类：表格、时间线、nsys、ncu |
| | **时间维度：五类瓶颈** | |
| 五 | 时间维度（1）：CPU 侧 | Python-bound 与 Launch-bound，六个处方 |
| 六 | 时间维度（2）：GPU 侧 | Memory-bound 与 Compute-bound（含处方：融合、低精度、数据布局） |
| 七 | 时间维度（3）：两侧之间 | Sync-bound（含数据加载） |
| 八 | 空间维度：显存 | 构成、Caching Allocator、碎片、峰值、泄漏、时间换空间 |
| 九 | 完整案例 | 一个 Transformer block 的训练 step |
| 十 | 本文小结 | |
| 十一 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、度量（1）：异步执行模型——正确计时的前提

### 1. 为什么 `time.time()` 会骗你

```python title="time.time() 测到的是提交耗时"
import time
start = time.time()
y = model(x)                    # 提交几百个 Kernel 到队列，立即返回
elapsed = time.time() - start   # 测到的是"提交"耗时，不是"执行"耗时
```

如果 GPU 侧的工作比 CPU 侧多，`elapsed` 会远小于真实耗时；如果之后某处发生了同步，那一行代码会显得异常慢——但慢的不是它，是它在等前面所有 Kernel 完成。

这是性能分析中最常见的误读来源。修正方法是在计时前后显式同步：

```python title="计时前后显式 synchronize"
torch.cuda.synchronize()
start = time.time()
y = model(x)
torch.cuda.synchronize()        # 等待队列中所有 Kernel 完成
elapsed = time.time() - start
```

或者用 CUDA Event 在 GPU 时间线上打点，避免 CPU 参与：

```python title="用 CUDA Event 在 GPU 时间线上打点"
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

start.record()
y = model(x)
end.record()
torch.cuda.synchronize()
elapsed_ms = start.elapsed_time(end)
```

Event 记录的是 GPU 执行到该位置的时刻，因此测量的是 GPU 侧的真实区间，包括其间所有 Kernel 的执行时间，也包括 GPU 在两个 Event 之间**空等** CPU 提交下一个 Kernel 的空档。所以它不等于"纯 Kernel 时间之和"：模型小、launch 密集时，Event 区间会被 CPU 侧拖长——这恰恰是第五章要诊断的 launch-bound；要分开两者，看 Profiler 时间线里 GPU 行的空隙。

> [!NOTE] Java 经验参照：提交与完成
> 用 `System.nanoTime()` 围住 `executor.submit(task)`，量到的是任务入队的耗时，要量执行得等 `future.get()` 返回。`time.time()` 围住 `model(x)` 是同一个错误：`model(x)` 相当于 `submit`，`torch.cuda.synchronize()` 相当于 `get()`。不同的是 PyTorch 不返回 Future——`model(x)` 返回的 Tensor 用起来和已经算完的没有区别；而且 `synchronize()` 等的是当前设备上已提交的全部工作，不是某一个任务。

### 2. Stream：队列本身

CUDA Stream 是 GPU 的一条命令队列。同一 Stream 内的 Kernel 按提交顺序串行执行；不同 Stream 之间可以并发。PyTorch 默认所有操作提交到当前设备的默认 Stream，这保证了 `y = f(x); z = g(y)` 的顺序正确——`g` 的 Kernel 排在 `f` 的后面。

多 Stream 是第七章 §5 重叠传输与计算的基础。跨 Stream 的依赖需要用 Event 或 `wait_stream` 显式表达，否则会读到未完成的数据——这是多 Stream 最常见的 bug。

### 3. 同步是测量的边界

任何需要 CPU 拿到 GPU 数据的操作都会阻塞 CPU 直到队列排空——这就是同步。对测量而言，同步是**必要的**：没有同步就测不到 GPU 时间。对性能而言，同步是**有代价的**：它让两条时间线互相等待。

把 §1 的三段代码放到两条时间线上，就能看清 `time.time()` 到底测到了什么、`synchronize()` 在哪里把 CPU 拖住：

![time.time() 与 synchronize() 的测量边界](/img/in-post/pytorch-performance-optimization-and-debugging-wall-clock-timing.svg)

1. CPU 在 `t0 = time.time()` 后依次 launch Kernel A、B、C。每次入队后立即返回，GPU 可以同时执行已提交的 Kernel。
2. `t1 = time.time()` 时，`t1 - t0` 只覆盖三次 launch 的 CPU 开销（示意为几十微秒），不保证 GPU 已完成。
3. `torch.cuda.synchronize()` 阻塞 CPU，直到设备上的工作完成。图中只画一条 default stream；它依次执行 A、B、C。
4. 返回后取 `t2 = time.time()`。`t2 - t0` 是端到端墙钟时间，包含提交、执行和等待；两侧有重叠，不能把各项时间简单相加。

CUDA Event 则把"打点"这件事交给 GPU 自己做——Event 也是入队的一条命令，GPU 执行到它时记下时间戳，CPU 全程不必参与：

![CUDA Event 的 GPU 计时区间与 launch 空档](/img/in-post/pytorch-performance-optimization-and-debugging-cuda-event-timing.svg)

1. `start.record()`、Kernel A、B、C、`end.record()` 按序入队。CPU 立即继续，不必等 GPU 打点。
2. GPU 执行到 start Event 时记下 `Ts`，执行到 end Event 时记下 `Te`。两个 Event 之间也可能空等 CPU 提交下一个 Kernel。
3. CPU 在 `torch.cuda.synchronize()` 返回后读取 `start.elapsed_time(end) = Te - Ts`。这是 GPU 两次打点之间的区间，不是纯 Kernel 时间之和。

哪些操作会隐式同步、代价何时显现，是第七章 Sync-bound 的内容。这一章的结论是：**测量必须同步，且只在测量边界同步**。

## 三、度量（2）：Benchmark 方法——怎么得到可信的数字

### 1. 用 `torch.utils.benchmark`

手写计时循环需要处理 warmup、同步、多次采样、统计。`torch.utils.benchmark` 把这些封装好了：

```python title="用 torch.utils.benchmark.Timer 测 matmul"
import torch.utils.benchmark as benchmark

x = torch.randn(4096, 4096, device="cuda")
w = torch.randn(4096, 4096, device="cuda")

t = benchmark.Timer(
    stmt="x @ w",
    globals={"x": x, "w": w},
    label="matmul 4096",
    description="fp32",
)
m = t.blocked_autorange(min_run_time=1.0)
print(m)
```

```text title="benchmark 的输出（示意）：Median 与 IQR"
matmul 4096: fp32
  Median: 8.21 ms
  IQR:    0.03 ms (8.20 to 8.23)
  122 measurements, 1 runs per measurement, 1 thread
```

它自动在每次测量前后 `synchronize`，自动决定运行次数直到累计时间达到 `min_run_time`，报告中位数和四分位距（IQR）而不是均值——性能数据通常是右偏分布（偶发的慢），中位数更稳健。

`Compare` 可以把多个 `Measurement` 排成表格对比不同实现、不同 dtype、不同 shape。

> [!NOTE] Java 经验参照：JMH
> `torch.utils.benchmark` 解决的是 JMH 解决的那类问题：微基准很容易测错，所以把预热、重复采样和统计交给工具。GPU 上还多一层异步，计时边界必须同步。
>
> | JMH | `torch.utils.benchmark` |
> | :--- | :--- |
> | 多轮迭代后报告分布，而不是单次耗时 | `blocked_autorange` 重复测量，报告中位数与 IQR |
> | `Blackhole` 防止 JIT 把结果没人用的计算当死代码消除 | Eager 下每个算子都会真正执行，不需要；经过 `torch.compile` 的函数里没被用到的计算可能被消掉，要把结果返回出来 |
> | `Mode.Throughput` 与 `Mode.AverageTime` | 吞吐与延迟两种口径（本章 §3），由测量者选定并写明 |

### 2. warmup 为什么必须

第一次运行总是慢的，原因来自多层：

- **CUDA 上下文初始化**：首次使用 GPU 时创建，数百毫秒
- **cuBLAS / cuDNN 句柄与算法选择**：首次调用时初始化，cuDNN 可能对多个算法测速（benchmark 模式）
- **Caching Allocator 预热**：首次分配要向驱动申请，之后复用（第八章）
- **torch.compile 冷编译**：秒级到分钟级（见[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）
- **Python 层的惰性初始化**：模块属性缓存、参数展平等

Benchmark 必须先跑几次不计时的迭代把这些排除，否则测到的是初始化成本而不是稳态性能。`torch.utils.benchmark` 会做 warmup；手写循环要自己做。

> [!NOTE] Java 经验参照：预热
> JMH 的 `@Warmup` 排除的是类加载和 JIT 编译，这里的 warmup 排除的是 CUDA 上下文初始化、cuDNN 算法选择、分配器预热和 `torch.compile` 冷编译。JVM 的热点代码要运行一段时间才被逐级编译，预热要多少轮不好预估；这里的初始化大多在第一次调用时一次做完，几次迭代就进入稳态。例外是输入 shape 变化：它会让 cuDNN 重新选算法、让 `torch.compile` 重编译，这些成本会再次落进计时区间。

### 3. 测什么：口径决定结论

同一个模型，可以报告很多种数字，结论可能相反：

| 口径 | 含义 | 陷阱 |
|---|---|---|
| 单次前向延迟 | batch 固定，一次 `model(x)` 耗时 | batch=1 时几乎总是 launch-bound，不反映训练性能 |
| 吞吐（samples/s） | 单位时间处理的样本数 | 大 batch 吞吐高，但延迟和显存也高 |
| 训练 step 时间 | 前向 + 反向 + 优化器更新 | 反向通常是前向的 2 倍，优化器对大模型不可忽略 |
| 端到端 epoch 时间 | 含数据加载、日志、checkpoint | 数据加载可能是真正的瓶颈 |
| MFU（模型 FLOPs 利用率） | 实际 FLOPs / 硬件峰值 FLOPs | 需要正确计算模型 FLOPs |

Table: 几种性能口径及其陷阱

报告 Benchmark 时必须写明口径、batch、序列长度、dtype、硬件、PyTorch 版本。缺任何一项，数字不可比。

### 4. 正确性测试先于性能

优化必然改变实现。改之前就要有测试证明改之后结果仍然正确：

```python title="check：优化前后用 assert_close 对照"
def check(fn_new, fn_ref, *inputs, rtol=1e-3, atol=1e-3):
    out_new = fn_new(*inputs)
    out_ref = fn_ref(*inputs)
    torch.testing.assert_close(out_new, out_ref, rtol=rtol, atol=atol)
```

容差要有依据：fp32 实现之间的差异通常在 `1e-5` 量级；涉及 bf16 时 `1e-2` 是常见起点（第六章 §6 解释为什么）；融合改变了浮点结合顺序，`1e-6` 的容差几乎必然失败。训练场景还应比对若干 step 后的 loss 曲线，而不只是单次前向。

没有正确性测试的"加速"不是优化，是待发现的 bug。

### 5. 控制变量

- 固定随机种子和输入数据；
- 关闭其他 GPU 进程（`nvidia-smi` 确认）；
- 注意 GPU 时钟：连续高负载会触发降频，长 Benchmark 的后半段可能比前半段慢；
- `torch.backends.cudnn.benchmark = True` 会让 cuDNN 为每个新 shape 试跑多个算法——对固定 shape 有益，对动态 shape 有害，且首次调用极慢；
- 一次只改一个变量。

## 四、度量（3）：Profiler 与 Nsight——怎么看出瓶颈属于哪一类

Benchmark 告诉你"多慢"。要知道"为什么慢"，必须看时间线。

### 1. `torch.profiler`

```python title="torch.profiler 的典型用法：schedule 与 record_function"
from torch.profiler import profile, ProfilerActivity, schedule, record_function

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=schedule(wait=1, warmup=2, active=3),      # 跳过 1 步，预热 2 步，记录 3 步
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
    on_trace_ready=torch.profiler.tensorboard_trace_handler("./log"),
) as prof:
    for step, batch in enumerate(loader):
        with record_function("forward"):
            loss = model(batch).sum()
        with record_function("backward"):
            loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        prof.step()
        if step >= 6:
            break

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
```

它同时记录 CPU 侧的算子调用（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)里的入口、分发）和 GPU 侧的 Kernel 执行，并把两者关联起来。`record_function` 在时间线上打自定义标记，`schedule` 避免记录 warmup。

> [!NOTE] Java 经验参照：JFR 与 async-profiler
> `torch.profiler` 更接近 JFR 的事件记录，而不是 async-profiler 的调用栈采样：每次算子调用、每个 Kernel 都是一条带起止时间的事件，所以调用次数是精确的，开销也随算子数量增长（开 `with_stack=True` 时更明显）。JVM 的 profiler 面对一种处理器；`torch.profiler` 要把 CPU 侧的算子事件和 GPU 侧的 Kernel 事件放到同一条时间轴上，并标出哪次提交对应哪个 Kernel。

### 2. 表格怎么读

`key_averages().table()` 输出类似：

```text title="key_averages().table() 的输出（示意数字，列有删减）"
Name                          Self CPU %  Self CPU   CPU total  Self CUDA   CUDA total  # of Calls
aten::mm                           8.5%    3.5 ms     5.8 ms      4.3 ms      4.3 ms       288
aten::add_                         8.5%    3.5 ms     6.6 ms      1.5 ms      1.5 ms       384
aten::layer_norm                   0.5%    0.2 ms     1.3 ms      0.0 ms      0.4 ms        48
aten::native_layer_norm            1.7%    0.7 ms     1.1 ms      0.4 ms      0.4 ms        48
aten::gelu                         0.5%    0.2 ms     0.4 ms      0.1 ms      0.1 ms        24
cudaLaunchKernel                  35.5%   14.7 ms    14.7 ms      0.0 ms      0.0 ms      1840
...
Self CPU time total: 41.4 ms
Self CUDA time total: 12.9 ms
```

**说明**：

- **先和墙钟时间比**：设这 3 个 step 的墙钟时间是 45 ms。`Self CUDA time total` 是 12.9 ms，GPU 只忙了 29%；`Self CPU time total` 是 41.4 ms，CPU 忙了 92%。CPU 一直在忙、GPU 在等，瓶颈在 CPU 侧。
- **再看 CPU 忙的是不是提交**：1840 次 `cudaLaunchKernel` 自己花了 14.7 ms，占 CPU 时间 35.5%，是最大的一项。把算子的分发等开销也算上，平均每个 Kernel 用掉 CPU 41.4 ms ÷ 1840 ≈ 22.5 µs，而它在 GPU 上平均只跑 12.9 ms ÷ 1840 ≈ 7 µs。提交比执行慢，这是 launch-bound。
- **如果两个合计都远小于墙钟时间**：时间花在没有被记录的地方，可能是 Python 代码，也可能是在等数据或等同步，要看时间线（§3）。
- **`# of Calls` 大、`Self CUDA` 小的算子**：`aten::add_` 384 次共 1.5 ms，每次约 4 µs——小 Kernel，融合的候选。
- **Self 与 total 的区别**：Self 只算这个算子自己，total 还包括它内部调用的算子。`aten::layer_norm` 的 Self CUDA 是 0、CUDA total 是 0.4 ms：它自己不提交 Kernel，只调用 `aten::native_layer_norm`，Kernel 记在后者名下（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)里的 Composite 路径）。

### 3. 时间线怎么读

导出的 trace 用 Chrome 的 `chrome://tracing` 或 Perfetto 打开，能看到两条（或更多）泳道：

![trace 中 CPU 密集、GPU 稀疏的时间线](/img/in-post/pytorch-performance-optimization-and-debugging-trace-timeline.svg)

看一眼时间线的**形态**，比读任何数字都更快地判断瓶颈类型。

**编译后的 Kernel 名字**：模型开了 `torch.compile`，GPU 泳道和 `key_averages()` 的表里出现的不再是 `aten::add_` 这类算子，而是 Inductor 生成的 Triton Kernel。它们的名字由 `torch/_inductor/codegen/triton.py` 的 `TritonScheduling.define_kernel` 拼成：

```text title="Inductor 生成的 Triton Kernel 的命名"
triton_<类别的前三个字母>_fused_<算子名…>_<序号>
```

《编译执行与图优化》第五章里 `add` + `relu` 融成的 Kernel 就是 `triton_poi_fused_add_relu_0`。**类别**取自 Kernel 源码上的装饰器 `@triton_heuristics.<类别>`（`wrapper_benchmark.py` 的 `get_kernel_category_by_source_code`），截前三个字母，所以前缀直接说明这个 Kernel 是哪种融合：

| 前缀 | 类别 | 这个 Kernel 做什么 |
|---|---|---|
| `triton_poi_` | pointwise | 逐元素：每个输出元素独立算出，相邻的逐元素算子融在一起 |
| `triton_red_` | reduction | 规约：沿一维求和、求最大值等，规约维度按块循环着读；前面的逐元素算子作为规约的输入被吸收进来 |
| `triton_per_` | persistent_reduction | 也是规约，但规约维度短，整行一次装进一个 block，不循环。是否这样生成看 `choices.py` 的 `should_use_persistent_reduction`：规约在最内维时，长度不超过 1024 |
| `triton_tem_` | template | `max-autotune` 下用 Triton 模板生成的矩阵乘等，后面的逐元素算子作为收尾计算融进去 |
| `triton_for_` | foreach | 一批张量做同一种运算（例如编译后的优化器里的 `_foreach_*` 算子）合成一个 Kernel |
| `triton_spl_` | split_scan | 沿较长的一维做前缀累积（如 `cumsum`），分块计算再接起来 |

Table: Triton Kernel 名字的前缀与融合类别（PyTorch v2.16.0）

**说明**：

- **`fused_` 后面的算子名**默认取分解之前的 ATen 算子名（配置项 `triton.descriptive_names`，默认 `"original_aten"`），去重后**按字母序**排列，不是执行顺序。算子名本身以下划线开头时（如 `_softmax`），名字里会出现两个连续的下划线；
- **序号**是这个 Kernel 在所属编译产物里的定义顺序，不是全局编号，两张图里各有一个 `_0`；
- 这些名字只覆盖 Inductor 生成的 Kernel。交给厂商库的矩阵乘（`extern_kernels.mm`）在 GPU 泳道上是 cuBLAS 自己的 Kernel 名；Inductor 当作外部调用的算子（没有 lowering 的 ATen 算子、自定义算子）照常显示成 `aten::…` 或 `<命名空间>::…` 的算子事件，下面挂着它自己的 Kernel；
- profiler 打开时，Inductor 在 launch 每个 Triton Kernel 的地方用 `_RecordFunctionFast` 记一条同名的 CPU 事件（`runtime/triton_heuristics.py`），所以 CPU 泳道和 GPU 泳道上能按名字对上。

读 trace 时，一串 `triton_poi_` 之间夹着一个 `aten::` 或自定义算子，往往说明那里断开了融合（[《编译执行与图优化》「融合决策」](/pytorch-compilation-and-graph-optimization.html#3-融合决策)）。

### 4. Nsight Systems：系统级时间线

`torch.profiler` 看的是 PyTorch 眼中的世界。Nsight Systems（`nsys`）看的是操作系统眼中的世界：所有线程、CUDA API 调用、Kernel、内存拷贝、甚至 NCCL 通信（[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)），以及 PyTorch 之外的进程。

```bash title="nsys profile 采集系统级时间线"
nsys profile -t cuda,nvtx,osrt -o report python train.py
```

PyTorch 用 NVTX 在时间线上标记算子，也可以手动标记：

```python title="手动 NVTX 标记"
torch.cuda.nvtx.range_push("attention")
...
torch.cuda.nvtx.range_pop()
```

用 Nsight Systems 而非 `torch.profiler` 的场景：

- 怀疑瓶颈在 PyTorch 之外（数据预处理进程、文件 I/O、其他进程抢 GPU）。
- 多 GPU 训练看通信与计算的重叠。
- 需要看 CUDA 驱动层的行为（内存拷贝方向、Stream 依赖）。

### 5. Nsight Compute：单个 Kernel 的内部

前两个工具回答"哪个 Kernel 慢"。Nsight Compute（`ncu`）回答"这个 Kernel **为什么**慢"：它重放单个 Kernel，采集硬件计数器。

```bash title="ncu 重放单个 Kernel"
ncu --set full --kernel-name regex:triton_poi_fused_add_relu -c 1 python demo.py
```

关键指标：

| 指标 | 含义 | 判断 |
|---|---|---|
| DRAM Throughput | 显存带宽利用率 | 接近 100% → memory-bound |
| SM Throughput / Compute Throughput | 算力利用率 | 接近 100% → compute-bound |
| Achieved Occupancy | 实际驻留的 warp 数 / 最大值 | 过低 → 无法隐藏延迟 |
| Registers / Shared Memory per Block | 资源占用 | 是限制 occupancy 的原因 |
| Memory Coalescing / L2 Hit Rate | 访存效率 | 低 → 访存模式差（如非连续 stride） |

Table: Nsight Compute 的关键指标

这是最深的一层，只在已经确认某个 Kernel 是瓶颈、且要动手写或改 Kernel（[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)）时才需要。理解它的指标需要第六章的性能模型。

> [!NOTE] Java 经验参照：系统级追踪与硬件计数器
> Nsight Systems 的位置相当于在 JVM 之外用 `perf` 或操作系统级追踪看整个进程：所有线程、系统调用和设备活动，不限于框架自己记录的事件。Nsight Compute 在 Java 的常用工具里没有直接对应物，最接近的是用 `perf stat` 看一个热点函数的硬件计数器（cache miss、IPC）——两者回答的都是"这一小段代码在硬件上为什么慢"。

### 6. 从形态到归类

测量结果按下表对应到五类瓶颈，各类在第五至七章展开：

| 时间线形态 | Profiler 表格特征 | 归类 | 章节 |
|---|---|---|---|
| CPU 泳道密集无空隙，GPU 泳道稀疏、Kernel 短 | `cudaLaunchKernel` 占 CPU 大头；Kernel 数多、平均几微秒 | Launch-bound | 五 |
| CPU 泳道密集，但大部分时间不在算子上 | Python 函数、`DataLoader`、框架逻辑占 CPU 大头 | Python-bound | 五 |
| GPU 泳道密集首尾相接，逐元素算子占 CUDA 时间大头 | `add`、`mul`、`layer_norm`、`softmax` 等累计占比高 | Memory-bound | 六 |
| GPU 泳道密集，矩阵乘占 CUDA 时间大头 | `mm`、`bmm`、`conv` 占比高 | Compute-bound | 六 |
| 两条泳道周期性交替空洞 | `cudaStreamSynchronize`、`cudaMemcpy` 频繁出现 | Sync-bound | 七 |
| GPU 泳道大段空白，CPU 停在数据加载 | `DataLoader.__next__` 耗时长 | Sync-bound 的特例：数据加载 | 七 |

Table: 从时间线形态到瓶颈归类

## 五、时间维度（1）：CPU 侧——Python-bound 与 Launch-bound

CPU 侧的两类瓶颈有同一个症状——**GPU 在等 CPU**——但原因不同：Python-bound 是 CPU 在做与 Kernel 提交无关的事；Launch-bound 是 CPU 在提交 Kernel，但每个 Kernel 太小，提交的固定成本超过了 GPU 执行它的时间。

### 1. 每个算子在 CPU 上的固定成本

回到[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)：一次 `torch.add(x, y)` 在 CPU 上要经过 Python Binding 解析参数、Dispatcher 合并 DispatchKeySet 并查表、Autograd 包装记录反向节点、TensorIterator 构造、最后 `cudaLaunchKernel`。这一串在现代 CPU 上大约需要**10～30 µs**，与 Tensor 大小无关。

对比 GPU 侧：对 `[128, 64]` 的 fp32 Tensor 做一次 `add`，Kernel 执行时间约 3～5 µs，其中搬 98 KB 数据只要约 0.05 µs（按 2 TB/s 算），其余是 Kernel 启动、结束的固定开销。CPU 提交它的时间是执行时间的几倍。此时 GPU 大部分时间空转，等下一个 Kernel 到达。

![Launch-bound 的提交成本与 GPU 空档](/img/in-post/pytorch-performance-optimization-and-debugging-launch-bound.svg)

图里把 Kernel 起点简化为对应提交调用结束的时刻。CPU 提交共 65 µs，最后的 `mm` 再执行 8 µs，端到端为 73 µs；GPU 忙碌 4 + 3 + 8 = 15 µs，利用率约 21%。

**只要单个 Kernel 的 GPU 时间低于 CPU 提交它的时间，就是 launch-bound**。这个阈值大约在 10～20 µs。

> [!NOTE] Java 经验参照：逐条调用与批量
> Launch-bound 与逐条执行 JDBC `insert`、细粒度 RPC 是同一种形态：每次调用的固定开销远大于它携带的工作量。处方也同构——`addBatch()` 加 `executeBatch()` 对应增大 batch 与算子融合，让一次调用带更多工作。不同的是这里的调用方不阻塞：提交是异步的，CPU 不等 GPU，症状是 GPU 空闲，而不是调用方卡住。

### 2. 小 Kernel 从哪来

- **小 batch / 小 shape**：每个算子处理的数据少；推理 batch=1 几乎必然 launch-bound；
- **逐元素算子链**：LayerNorm → 残差加 → GeLU → Dropout → cast，每个一到几个 Kernel；
- **优化器更新**：每个参数 Tensor 一组 Kernel；100 个参数 Tensor × Adam 的 ~10 个算子 = 1000 次 launch；
- **Python 循环中的 Tensor 操作**：`for i in range(seq_len)`，每次迭代 launch 几个 Kernel；
- **autocast 的类型转换**：每次进出低精度区域插入 cast Kernel。

### 3. Python-bound：不在提交上的 CPU 时间

Launch-bound 的 CPU 至少在提交 Kernel。Python-bound 的 CPU 在做别的：

- **Python 解释**：纯 Python 的循环、条件、字典操作、对象构造
- **框架逻辑**：nn.Module 的 __call__ 钩子、参数遍历、shape 检查
- **数据预处理在主进程**：tokenize、augmentation、collate 在训练循环里同步执行
- **日志与监控**：每步 .item()、格式化字符串、写 TensorBoard

Profiler 里的信号是：CPU 泳道密集，但顶部的耗时项不是 `aten::*` 算子，而是 Python 函数或 `DataLoader`。`with_stack=True` 能看到具体是哪行代码。

> [!NOTE] Java 经验参照：时间不在业务计算上
> Java 服务里相似的情形是 profile 的热点落在反射、序列化、日志格式化上，而不是业务计算本身。差别在后果：那里只是这个线程变慢；这里主线程负责向 GPU 提交 Kernel，GPU 在等它的时候，它在别的事情上每多花 1 ms，GPU 就多空 1 ms。

### 4. 处方一：增大 batch，让 Kernel 变大

Launch-bound 的本质是 Kernel 的 GPU 时间低于 CPU 提交时间。最直接的解法是让每个 Kernel 处理更多数据。以 `[8, 128, 512]` 的 fp32 Tensor 为例，两个同形状的输入相加要搬 6.3 MB，按 2 TB/s 算约 3 µs；batch 从 8 到 64，搬的数据是 8 倍，约 25 µs，超过了提交它的 20 µs，GPU 不再空转。`relu` 少读一个输入，从约 2 µs 变成 17 µs。

![增大 batch 后 GPU 成为长边](/img/in-post/pytorch-performance-optimization-and-debugging-larger-batch.svg)

图中 `add` 从 20 µs 执行到 45 µs，`relu` 已在 40 µs 提交，等 `add` 结束后执行到 62 µs。被隐藏的是后续提交，不是最初的启动成本。

这一步不减少 Kernel 数量，只是让 GPU 时间线变长直到超过 CPU 时间线。前提是显存允许（第八章）。推理场景 batch 由请求决定，对应的手段是**动态 batching**——把时间窗口内到达的多个请求合并成一个 batch 执行。

它也是最应该先做的一步：batch 太小时，后面所有 GPU 侧优化的效果都测不出来，因为 GPU 本来就在等。

### 5. 处方二：融合，减少 Kernel 数量

[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)讨论的算子融合在这里的价值是 CPU 侧的：N 个逐元素 Kernel 融合成 1 个，提交成本从 N × 20 µs 变成 20 µs。

```python title="torch.compile 融合逐元素 Kernel 链"
compiled_model = torch.compile(model)      # Inductor 把 LayerNorm → 残差 → GeLU → cast 链融合
```

对第九章案例里的 Transformer block，`torch.compile` 把每 step 的 Kernel 数从 2100 降到 640。融合同时也是 GPU 侧 memory-bound 的处方（第六章 §4），所以它在两侧都有收益——这是 `torch.compile` 对小模型也常常有效的原因，即使小模型的 GPU 侧根本不是瓶颈。

### 6. 处方三：fused 优化器，合并参数更新

优化器是 launch-bound 的高发区，且常被忽略。一个有 100 个参数 Tensor 的模型，朴素的 Adam 实现每个参数要做约 10 个逐元素操作：

```text title="朴素 Adam 的 launch 次数"
100 个参数 × 10 个操作 = 1000 次 launch，每次处理一个参数 Tensor（可能只有几千个元素）
```

PyTorch 提供两级合并：

```python title="foreach 与 fused 两级合并"
torch.optim.AdamW(params, foreach=True)    # 默认：把同一操作对所有参数的调用合并成一次多 Tensor Kernel
torch.optim.AdamW(params, fused=True)      # 更进一步：整个 Adam 更新一个 Kernel；要求浮点参数，CUDA、CPU、MPS 等设备都支持
```

`foreach` 把 1000 次 launch 降到约 10 次（每个操作一次，内部遍历所有参数）；`fused` 降到个位数。对参数 Tensor 多而小的模型，优化器从 step 时间的 20% 降到 2% 是常见的。

### 7. 处方四：向量化，消除 Python 循环

Python 循环里的 Tensor 操作是 launch-bound 和 Python-bound 的叠加：每次迭代既有解释开销，又有几次 launch。

```python title="Python 循环里的 Tensor 操作：慢与向量化写法"
# 慢：seq_len 次迭代，每次 3 个 Kernel，seq_len=512 时 1500 次 launch
out = []
for t in range(seq_len):
    h = torch.tanh(x[:, t] @ W + h @ U)
    out.append(h)

# 快：能并行的部分一次算完
xW = x @ W                                  # [B, T, H]，一个大 mm 代替 T 个小 mm
for t in range(seq_len):
    h = torch.tanh(xW[:, t] + h @ U)        # 循环里只剩真正有时序依赖的部分
```

真正的循环依赖（RNN 的 `h @ U`）无法消除，但循环体外的部分应全部提前批量计算。更彻底的做法是换成没有时序依赖的结构（Transformer 取代 RNN 的动机之一就是这个），或用 `torch.compile` 让 Inductor 把循环体融合成一个 Kernel。

Python 侧的其他细节同理：`x.shape[0]` 比 `x.size(0)` 慢一点、`torch.tensor(...)` 在循环里反复构造、用 Python 标量参与 Tensor 运算触发隐式转换——单个微不足道，在每 step 几千次的循环里累积起来可观。`with_stack=True` 的 Profiler 能定位到行。

### 8. 处方五：CUDA Graphs，消除提交本身

前四条处方减少 Kernel 数量或增大 Kernel。CUDA Graphs 走另一条路：**不减少 Kernel，但让提交它们几乎免费**。

原理是把一段固定的 Kernel 序列（含参数、依赖关系）录制成一张图，之后每次只需一次 `cudaGraphLaunch` 就能整体重放，CPU 侧成本从"每 Kernel 十几微秒"降到"每图几微秒"。GPU 侧也受益：图内 Kernel 之间的调度间隙更小。

```python title='mode="reduce-overhead"：CUDA Graphs'
compiled_model = torch.compile(model, mode="reduce-overhead")     # Inductor 自动录制并重放
```

手动用 `torch.cuda.CUDAGraph` 也可以，但需要自己处理静态输入 buffer 和 warmup。

限制来自"录制"这个前提：图内的 shape、控制流、内存地址都必须固定。动态 shape 会触发重新录制；图内不能有 CPU 同步（第七章）；每张图占用一份固定的显存池。它最适合**推理**——shape 固定、无反向、launch 占比高——是 LLM 推理引擎的标配。

### 9. 处方六：把非计算工作移出训练循环

Python-bound 的处方与 launch 无关，是把 CPU 在做的"别的事"挪走：

| 工作 | 移出热路径的做法 |
|---|---|
| 数据预处理 | 交给 DataLoader 的 worker 进程（第七章 §4），主进程只负责取现成的 batch |
| 日志与监控 | 每 N 步一次；`.item()` 批量取回（第七章 §3）；TensorBoard 写入放到后台线程 |
| 框架开销 | 推理用 `torch.inference_mode()` 而非 `no_grad()`，跳过更多 Autograd 簿记；<br/>`torch.compile` 消掉 `nn.Module` 的 `__call__` 钩子、参数遍历、shape 检查 |
| Python 对象 | 避免在循环里构造 Tensor、dict、字符串；预先分配、复用 |

Table: Python-bound 的处方：把非计算工作挪走

训练循环的每次迭代里，除了 `model(x)`、`loss.backward()`、`optimizer.step()` 之外的每一行代码，都要确认它是否必须在这里、每步都做。

### 10. 处方的顺序

- 增大 batch：→ 先做，否则后面的效果测不出来
- fused 优化器：→ 一行改动，零风险
- torch.compile 融合：→ 收益大，代价是编译时间和 shape 约束
- 向量化：→ 需要改代码结构
- CUDA Graphs：→ 约束最多，收益在前几条做完后才明显
- 移出非计算工作：→ 与上面并行进行

### 11. 何时停止

当 Profiler 显示 GPU 利用率超过 90%、`cudaLaunchKernel` 占 CPU 时间不到 10%，CPU 侧不再是瓶颈。此时继续融合、继续减 launch 已无收益，瓶颈转移到 GPU 侧——进入下一章。

## 六、时间维度（2）：GPU 侧——Memory-bound 与 Compute-bound

GPU 已经满负荷，问题变成：它在忙什么？GPU 执行一个 Kernel 只做两件事——搬数据、做算术。哪一件先到上限，Kernel 就受哪一件限制。

### 1. 一个 Kernel 的时间下界

本章会用到 warp、SM、occupancy、shared memory 这几个 CUDA 执行模型的概念，[《C++ 扩展与自定义算子》第七章的「读懂一个 Kernel 需要的几个概念」](/extending-pytorch-cpp-extensions-and-custom-operators.html#2-读懂一个-kernel-需要的几个概念)有一节最小集介绍；这里默认读者知道它们指什么。

从显存读入数据、写出结果是**访存**；对数据做算术是**计算**。两者在硬件上由不同单元执行，可以重叠。因此一个 Kernel 的时间下界是：

```text title="一个 Kernel 的时间下界"
T ≥ max( 数据量 / 显存带宽 ,  运算量 / 峰值算力 )
```

哪一项更大，Kernel 就受哪一项限制。这就是 memory-bound 与 compute-bound 的定义。

### 2. Arithmetic Intensity 与 Roofline

把两项的比值定义为 **Arithmetic Intensity**（算术强度）：

```text title="Arithmetic Intensity 的定义"
AI = 运算量 (FLOPs) / 数据量 (Bytes)
```

硬件也有一个对应的比值：峰值算力 / 显存带宽，称为 **ridge point**。以 A100 为例（取整）：

| 指标 | A100（取整） |
|---|---|
| FP32 算力 | 19.5 TFLOPs |
| FP16/BF16 算力 | 312 TFLOPs（Tensor Core） |
| 显存带宽 | 2 TB/s |
| ridge point（FP32） | 19.5e12 / 2e12 ≈ 10 FLOP/Byte |
| ridge point（FP16） | 312e12 / 2e12 ≈ 156 FLOP/Byte |

Table: A100 的算力、显存带宽与 ridge point

Kernel 的 AI 低于 ridge point → memory-bound，能达到的算力 = AI × 带宽；高于 → compute-bound，能达到的算力 = 峰值。画成图就是 Roofline：横轴 AI，纵轴可达算力，一条斜线接一条水平线。下图用上面的 A100 数字画出两条 roof（FP32 与 BF16 Tensor Core 共用同一条带宽斜线，ridge point 不同），并把 §3 将要分析的几个算子标在图上：

![A100 的两条 Roofline 与典型算子的理论上界](/img/in-post/pytorch-performance-optimization-and-debugging-roofline.svg)

图上各点表示理想的带宽 / 算力上界，不是实测性能。add、relu、softmax 位于带宽斜线左下段，小 mm 接近 FP32 的 ridge（约 10 FLOP/Byte）；4096³ 的 bf16 mm 位于 312 TFLOPS 水平线，BF16 的 ridge 约 156 FLOP/Byte。

逐元素算子挤在斜线最左下角——它们能达到的算力只有峰值的百分之一以下，唯一的出路是沿斜线向右（减少访存、提高 AI）；大矩阵乘落在水平线上，只能靠抬高水平线（Tensor Core）或减少运算量。

### 3. 把 mm、add、relu 三个算子归类

[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)的 `f` 里有 `mm`、`add`、`relu`。用 fp32、`x: [128, 32]`、`weight: [32, 64]`：

| 算子 | 运算量 | 数据量 | AI | 类别 |
|---|---|---|---|---|
| `mm` | 2 × 128 × 32 × 64 = 524k FLOPs | (128×32 + 32×64 + 128×64) × 4 B ≈ 57 KB | ≈ 9 | 接近 ridge point，但规模太小，实际为 launch-bound（第五章） |
| `add`（加 `bias`） | 128 × 64 = 8k FLOPs | (2 × 128 × 64 + 64) × 4 B ≈ 66 KB | ≈ 0.12 | 严重 memory-bound |
| `relu` | 8k 次比较 | 2 × 128 × 64 × 4 B ≈ 65 KB | ≈ 0.12 | 严重 memory-bound |

Table: mm、add、relu 三个算子的算术强度归类

这里的 `bias` 只有 64 个数，靠广播加到每一行，读它几乎不花带宽。如果两个输入都是完整的 `[128, 64]`，`add` 的数据量是 98 KB，AI ≈ 0.08，上面 Roofline 图里的 `add` 画的是这种情形。

换成大模型尺度，`mm` 为 `[4096, 4096] × [4096, 4096]` fp16：

| 项 | 值 |
|---|---|
| 运算量 | 2 × 4096³ ≈ 137 GFLOPs |
| 数据量 | 3 × 4096² × 2 B ≈ 100 MB |
| AI | ≈ 1370 ≫ 156 → compute-bound |

Table: 4096³ fp16 矩阵乘的运算量、数据量与算术强度

结论：

- **逐元素算子几乎总是 memory-bound**。它们的 AI 在 0.1 量级，与硬件 ridge point 差两到三个数量级，让它们变快的主要途径是**减少访存**。例外是小 shape（launch 与延迟主导，见第五章）和含 `exp`/`erf` 等特殊函数、按 SFU 吞吐而非 FMA 吞吐计算的算子——Roofline 的两条线只覆盖显存带宽与 FMA 算力，不覆盖所有瓶颈。
- **大矩阵乘是 compute-bound**。让它变快的途径是用更高算力的单元，或减少计算量。
- **小矩阵乘两头不靠**，规模不足以填满 GPU，实际受 launch 开销和低 occupancy 限制。回到第五章。

归约类算子（`sum`、`softmax`、`layer_norm`）介于两者之间但更接近 memory-bound：每个元素读一次，做常数次运算。Attention 的 `softmax(q @ k.T) @ v` 手写时 score 矩阵要写出再读回，是 memory-bound 的典型；融合实现（FlashAttention）不物化它，把整个 attention 变成 compute-bound。

> [!NOTE] Java 经验参照：访存受限与计算受限
> CPU 程序里也有这两类：遍历链表比遍历数组慢，时间花在 cache miss 上而不在指令上；热点是密集算术、IPC 高的循环才是计算受限。边界不同：CPU 上的 cache miss 多半能靠改善局部性（数组代替链表、顺序访问）消掉；GPU 上的逐元素 Kernel 已经是顺序访问，照样受显存带宽限制，能做的只有少搬字节——融合掉中间结果，或者降低精度。

### 4. 处方一：融合，减少访存

对 memory-bound 算子，融合的收益是精确可算的。对 `N` 个元素的 `add` + `relu`：

| `add` 的两个输入 | 分开执行 | 融合执行 |
|---|---|---|
| 都是 N 个元素 | add 读 2N、写 N；relu 读 N、写 N：共 5N | 读 2N、写 N：共 3N |
| 一个是广播的 `bias` | add 读约 N、写 N；relu 读 N、写 N：共约 4N | 读约 N、写 N：共约 2N |

Table: 分开执行与融合执行的访存次数

时间几乎按访存量线性下降。[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)讨论了编译器如何自动融合逐元素链；本章要补充的是**算法级融合**——编译器发现不了、需要人知道存在的融合算子：

- **F.scaled_dot_product_attention**：不物化 attention score 矩阵
- **融合的 LayerNorm / RMSNorm**：归约与归一化一个 Kernel
- **融合的优化器（fused=True）**：所有参数的 Adam 更新一个 Kernel

这类算子的收益往往比编译器融合大一个量级，因为它们改变的是算法的访存模式，不只是消掉中间结果。

### 5. 处方二：低精度，同时提升算力上限和降低数据量

对照 Roofline，降低精度同时移动两条线：

- **Compute-bound 的矩阵乘**：Tensor Core 的 bf16 算力是 fp32 的 16 倍，水平线上移
- **Memory-bound 的逐元素**：bf16 数据量减半，斜线上的位置右移，时间大致减半
- **Launch-bound**：没有作用，Kernel 数量不变；autocast 插入的 cast Kernel 反而增加 launch

所以低精度对 launch-bound 的小模型几乎无效甚至变慢。**先解决第五章的问题，再上低精度**。

三种低精度格式：

| 格式 | 指数位 | 尾数位 | 范围 | 精度 | 用途 |
|---|---|---|---|---|---|
| FP32 | 8 | 23 | ~1e±38 | ~7 位十进制 | 基线；主参数、优化器状态、归约 |
| TF32 | 8 | 10 | 与 FP32 相同 | ~3 位 | Tensor Core 内部格式，fp32 矩阵乘的免费加速 |
| FP16 | 5 | 10 | ±65504，最小正规数 6.1e-5，非正规数可到 6e-8 | ~3 位 | 需 GradScaler 防下溢 |
| BF16 | 8 | 7 | 与 FP32 相同 | ~2 位 | 大模型训练默认 |

Table: FP32、TF32、FP16、BF16 四种精度格式

- **TF32** 不是存储格式：输入输出仍是 fp32 Tensor，矩阵乘内部把尾数截到 10 位。`torch.set_float32_matmul_precision("high")` 开启。对用户几乎透明，代价是矩阵乘精度降到 fp16 水平。
- **FP16** 指数位少，**容易溢出和下溢**：梯度小于 6.1e-5 就进入非正规数区间、有效位逐位丢失，小于约 3e-8 才真正归零（`torch.tensor(1e-5).half()` 仍是 1.0014e-5，不是 0）；激活值大于 65504 变 inf。[《训练系统》的「GradScaler：给 float16 的梯度留出范围」一节](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html#2-gradscaler给-float16-的梯度留出范围)里的 `GradScaler` 为它存在：把 loss 放大后反向，让小梯度不下溢。
- **BF16** 范围与 fp32 相同，不需要 GradScaler，但尾数只有 7 位——相近的数相减会损失大部分有效位。它是当前大模型训练的默认，因为范围问题比精度问题更难处理。

> [!NOTE] Java 经验参照：把 double 换成 float
> Java 服务里把 `double` 换成 `float` 通常只为省内存，标量运算的速度差别不大，所以很少有人为了快去降精度。GPU 上情况不同，原因在上面的 Roofline：矩阵乘走 Tensor Core 时 bf16 的峰值算力是 fp32 的 16 倍，逐元素算子要搬的数据量减半，降精度直接换成时间和显存。所以 PyTorch 的基线已经是 fp32，训练还要继续降到 bf16。

[《训练系统》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)讲过 `autocast` 的用法。它不是把所有 Tensor 变成 bf16，而是按算子分类：

| autocast 的处理 | 算子 | 为什么 |
|---|---|---|
| 转到低精度 | matmul、conv、linear、bmm | compute-bound，受益最大，对精度最不敏感 |
| 保持 fp32 | softmax、log_softmax、layer_norm、loss、sum、exp、pow | 涉及大范围或累加 |
| 跟随输入 | add、mul、relu 等逐元素算子 | 输入是什么就算什么 |

Table: autocast 对三类算子的处理

因此在 autocast 下，Profiler 里会出现大量 `aten::to` / `aten::_to_copy`——精度转换 Kernel。它们是逐元素 memory-bound 算子，`torch.compile` 可以把它们融合进相邻算子。

### 6. 处方二的代价：数值稳定性

低精度不是免费的。它放大了三类数值问题，这些问题在 fp32 下往往被掩盖：

**溢出**。Attention score `q @ k.T / sqrt(d)` 在长序列、大 hidden 下容易超过 fp16 范围。softmax 前减去最大值是标准做法，PyTorch 的 `softmax` 内部已经这样做，但手写的 `exp(x) / exp(x).sum()` 没有。

**下溢与精度丢失**。fp16 梯度小于 6.1e-5 就落进非正规数区间开始丢有效位，深层网络的早期层梯度容易落入此区间。bf16 的相邻可表示数在 $$[1, 2)$$ 区间内相距 $$2^{-7}$$，加法按最近舍入，所以 `x + delta` 当 `delta` 小于半个 ulp（约 `x / 256`，且与 `x` 在二进制区间里的位置有关）时直接等于 `x`——优化器更新 `lr × grad` 相对参数值极小，用 bf16 存参数会导致更新丢失，这是 fp32 主参数这份 recipe 的由来（另一条路是随机舍入：`x + delta` 落在两个可表示数之间时，按离两边的远近以相应的概率取其中一个，多步平均下来更新不会丢）。

**累加误差**。对 N 个 bf16 数求和，如果累加器也是 bf16，误差随 N 增长。PyTorch 的 CUDA 归约 Kernel 内部用 fp32 累加，矩阵乘的 Tensor Core 同样以 fp32 累加，但用户手写的循环累加不会。

几个规则：

- loss 计算保持 fp32；用 F.cross_entropy(logits) 而不是 log(softmax(logits))
- 归约（sum、mean、norm）在 fp32 中做，或确认算子内部已用 fp32 累加
- 优化器状态和主参数保持 fp32
- 对比 bf16 与 fp32 的 loss 曲线，而不只是单步输出
- 出现 NaN 时用 torch.autograd.detect_anomaly() 定位第一个 NaN 的算子

> [!NOTE] Java 经验参照：同样的浮点陷阱，更少的有效位
> `0.1 + 0.2 != 0.3`、大数吃小数、累加误差在这里都还在，只是有效位少得多：`double` 有 53 位二进制有效位，`float` 有 24 位，bf16 只有 8 位。`float` 要到 2 的 24 次方（约 1677 万）以上，加 1 才没有效果；bf16 到 256 就是这样。上面的规则——loss 与归约用 fp32、主参数和优化器状态用 fp32——对付的就是这些陷阱。

这也解释了第三章 §4 的容差依据：bf16 有效精度约 2～3 位十进制，实现之间的差异在 `1e-2` 量级是正常的，`1e-5` 的容差对 bf16 没有意义。

不该用低精度的情形：

- 模型很小、launch-bound（没有收益，有 cast 开销）。
- 数值敏感的任务。
- 推理时精度要求高于速度。
- 还没有 fp32 基线和正确性测试。

### 7. 处方三：数据布局

[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)讲过 stride 和连续性。对 memory-bound 的 Kernel，访存模式直接决定实际带宽：warp 内相邻线程访问相邻地址才能合并成整扇区，跨 stride 的访问浪费带宽。但"非连续就慢"是一个常见的误解——TensorIterator 会**按物理布局重排遍历顺序**（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)），一个转置 view 单独参与运算时，输出会按同样的 stride 分配，遍历仍然沿着内存连续方向走，速度与连续情形相当。真正吃亏的是**多个输入布局互相打架**的情形：

```python title="单输入转置不慢，多输入布局打架才慢"
x = torch.randn(4096, 4096, device="cuda")
y = x.t()                    # view，非连续
z = y + 1                    # 单输入：TensorIterator 沿 y 的物理布局遍历，输出也按该布局分配，不慢
w = y + x                    # 两个输入的连续方向正交：无论按谁的顺序走，另一个都跨 stride，带宽掉一半以上
w = y.contiguous() + x       # 先复制一次（一读一写），之后逐元素按同一布局跑满带宽
```

哪种更快取决于后续用几次：只用一次时让 TensorIterator 直接遍历，之后还要与连续 Tensor 反复运算时先 `contiguous()`。`channels_last` 内存格式对卷积网络的加速也是同一原理——让 cuDNN 的访存模式与数据布局匹配。

### 8. Occupancy：为什么达不到 Roofline

GPU 靠大量并发线程隐藏访存延迟：一个 warp 等数据时，调度器切换到另一个 warp。能同时驻留多少 warp 称为 **Occupancy**，受每个线程的寄存器数、每个 Block 的共享内存、Block 大小限制。

Occupancy 低的 Kernel 即使 AI 合适也达不到 Roofline，因为访存延迟暴露出来了。这是第四章 §5 Nsight Compute 里 "Achieved Occupancy" 指标的意义。它只在自己写 Kernel 时（[《C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)）需要直接关心；用 PyTorch 原生算子和 Inductor 生成的 Kernel 时，这一层通常已经处理好。

### 9. 何时停止

当矩阵乘 Kernel 的 Tensor Core 利用率接近峰值、逐元素算子已融合到不能再融合、Nsight Compute 显示主要 Kernel 的 DRAM 或 SM Throughput 接近 100%——GPU 侧到了硬件上限。剩下的路只有减少计算量本身（模型结构、序列长度、稀疏化），或增加硬件（[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)）。

## 七、时间维度（3）：两侧之间——Sync-bound

前两章各自假设另一侧不是问题。Sync-bound 是两侧**互相等待**：CPU 等 GPU 排空，然后 GPU 等 CPU 重新填队列。时间线上的形态是两条泳道**交替出现空洞**。

### 1. 隐式同步点

显式的 `synchronize()` 容易发现。危险的是**隐式**同步：任何需要 CPU 拿到 GPU 数据的操作都会阻塞 CPU，直到队列排空。

| 操作 | 为什么同步 |
|---|---|
| `tensor.item()`、`float(tensor)`、`int(tensor)` | 把一个值传回 CPU |
| `tensor.cpu()`、`tensor.numpy()`、`tensor.tolist()` | 把数据传回 CPU |
| `print(tensor)` | 内部调用 `.cpu()` |
| `if tensor > 0:` | 需要 `bool`，即 `.item()` |
| `tensor[mask]`（布尔索引）、`torch.nonzero` | 输出 shape 依赖数据，CPU 必须知道 shape 才能分配 |
| `torch.cuda.empty_cache()` | 等跨 Stream 使用的已释放 Block 上的 Event 完成，再用 `cudaFree` 归还空闲 Segment |
| 非 pinned memory 的 `.to("cuda")` | 同步拷贝 |

Table: 常见的隐式同步点

训练循环里一行看似无害的 `loss.item()` 累加日志，每个 step 都会把 CPU 拖住等 GPU 排空，然后 GPU 再等 CPU 重新提交。

### 2. 同步的代价何时显现

同步点本身不消耗 GPU 时间，它只是让 CPU 等待。代价取决于同步时**队列的深度**：

| 场景 | 发生了什么 | 同步的代价 |
|---|---|---|
| GPU-bound | CPU 领先 GPU 很多，队列深；同步让 CPU 等一会儿，GPU 一直有活干 | 小 |
| CPU-bound | 队列本来就浅；同步后 GPU 立即空闲，等 CPU 重新提交 | 大 |
| 高频同步 | 每步一次，队列永远填不深，两侧交替空闲 | 最坏 |

Table: 同一次同步在三种场景下的代价

所以 sync-bound 的信号不是"有同步"，而是**同步频繁且发生时队列很浅**。它常与第五章的 launch-bound 叠加：小 Kernel 让队列浅，频繁 `.item()` 让队列反复排空。

> [!NOTE] Java 经验参照：Future.get() 的位置
> 高频同步相当于在循环里每 `submit` 一个任务就立刻 `get()`：线程池形同虚设，提交方和执行方轮流空闲。把 `get()` 挪到一批任务都提交之后，对应这里的每 N 步取回一次。不同的是 Java 里的 `get()` 写在明处；PyTorch 的同步藏在 `.item()`、`print`、`if tensor > 0` 这类看不出阻塞的调用里，所以需要本章 §7 的 `set_sync_debug_mode` 把它们找出来。

### 3. 处方一：批量取回，降低同步频率

同步的代价与频率成正比。把每步的 `loss` 留在 GPU 上累加，每 N 步 `.item()` 一次：

```python title="loss 留在 GPU 上累加，每 N 步 .item() 一次"
running = torch.zeros((), device="cuda")
for step, batch in enumerate(loader, start=1):
    loss = train_step(batch)
    running += loss.detach()                  # GPU 上累加，不同步
    if step % 100 == 0:
        log(running.item() / 100)             # 每 100 步同步一次（start=1，第一次 log 时确实累了 100 步）
        running.zero_()
if step % 100:                                # 收尾：不足 100 步的余数也要汇报
    log(running.item() / (step % 100))
```

同步次数从每步一次降到每百步一次，队列在绝大多数 step 里保持深度。同样的思路适用于梯度范数、准确率等所有监控指标：在 GPU 上累积，定期取回。

### 4. 处方二：pinned memory 与异步拷贝

Host 到 Device 的传输默认是同步的：CPU 发起拷贝后等它完成。让它异步需要两个条件：源内存是 **pinned memory**（页锁定，不会被操作系统换出，GPU 的 DMA 引擎可以直接读），且调用时指定 `non_blocking=True`：

```python title="pin_memory 加 non_blocking 的异步拷贝"
loader = DataLoader(dataset, batch_size=64, pin_memory=True, num_workers=4)
for batch in loader:
    batch = batch.to("cuda", non_blocking=True)     # 拷贝在传输引擎上进行，CPU 不等
    ...
```

缺任一条件，`non_blocking` 就不能保证异步——不报错，只是可能退化：源在 pageable 内存时，CUDA 先把数据搬进一块内部的 pinned 中转区，H2D 调用要等这一步完成才返回（大 batch 时就是一次同步拷贝的大部分时间），真正的 DMA 才是异步的。多 worker 下，worker 负责加载与 collate，主进程的 pin-memory 线程再把 batch 搬到 pinned memory，主进程拿到的已经是可以异步传输的数据。反方向（Device 到 Host）同理：目标是 pinned Tensor 且 `non_blocking=True`，之后需要显式同步再读值。

### 5. 处方三：多 Stream 重叠传输与计算

`non_blocking` 让 CPU 不等拷贝，但拷贝仍在默认 Stream 上排队，与计算 Kernel 串行。要让传输与计算真正并发，需要把它们放到不同的 Stream：

```python title="用独立 copy_stream 重叠传输与计算"
copy_stream = torch.cuda.Stream()
compute_stream = torch.cuda.current_stream()

it = iter(loader)
with torch.cuda.stream(copy_stream):
    current = next(it).to("cuda", non_blocking=True)          # 预取第 0 个 batch
for batch in it:
    compute_stream.wait_stream(copy_stream)                   # 只等已提交的第 i 个拷贝
    with torch.cuda.stream(copy_stream):
        next_batch = batch.to("cuda", non_blocking=True)      # 在另一条队列上传输第 i+1 个
    current.record_stream(compute_stream)                     # 告知 allocator：这块内存在 compute_stream 上还在用
    y = model(current)                                        # 默认队列上计算第 i 个，与第 i+1 个的传输并发
    current = next_batch
compute_stream.wait_stream(copy_stream)                       # 最后一个 batch：拷贝完再算
current.record_stream(compute_stream)
y = model(current)
```

这里要先 `wait_stream`，再提交第 $$i+1$$ 个拷贝。[v2.16.0 的 `Stream.wait_stream`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/cuda/streams.py) 只覆盖调用时已经提交的工作：它在 copy_stream 上记录 Event，再让 compute_stream 等这个 Event。这样计算第 $$i$$ 个 batch 不会被第 $$i+1$$ 个拷贝挡住。

这段代码里四个角色的交互如下图，两条 Stream 上哪些部分并发、哪些依赖必须串行：

![copy_stream 与 compute_stream 的重叠及依赖](/img/in-post/pytorch-performance-optimization-and-debugging-stream-overlap.svg)

1. worker 加载并 collate batch $$i+1$$，主进程的 pin-memory 线程准备 pinned buffer。
2. 对 batch $$i$$ 调用 `compute_stream.wait_stream(copy_stream)`，把依赖边界放在它的 H2D 拷贝之后、下一个拷贝之前。这个调用不阻塞 CPU。
3. `to("cuda", non_blocking=True)` 把 batch $$i+1$$ 的 H2D 入队；DMA 搬它时，compute_stream 执行 batch $$i$$ 的前向 / 反向，Kernel 队列可以继续推进。上面的最小代码只画出 `model(current)`，训练时再接反向。
4. `current.record_stream(compute_stream)` 告知 allocator 这块显存还在被 compute_stream 使用。它不建立拷贝依赖，也不是给 copy_stream 发命令。
5. 下一轮对 batch $$i+1$$ 建立同样的等待，再计算它。图上的回环只表示迭代关系；worker 可以提前预取 batch $$i+2$$，不必等 GPU。pinned 源 buffer 在 DMA 完成前不能被写入覆盖。

`wait_stream` 表达跨 Stream 依赖；`record_stream` 解决另一件事：这块显存是在 copy_stream 上分配的，`current = next_batch` 之后 Python 引用一丢，caching allocator 就认为它空闲、可以给 copy_stream 上的下一次分配复用——而 compute_stream 上的前向可能还没读完它。`record_stream` 让 allocator 等 compute_stream 也走过这个点再回收。这两行漏掉任何一行都会产生难以复现的数据错误——这是多 Stream 的主要风险。

{% include anim.html name="pytorch-performance-optimization-and-debugging-record-stream-steps" title="copy_stream 上 batch 显存块的生命周期：wait_stream、record_stream 与 Event 回收的逐步演示（缩小为 3 个 batch、每个 4 MiB）" %}

`DataLoader` 加 `pin_memory` 加 `non_blocking` 在大多数情况下已经足够，显式多 Stream 用于传输时间与计算时间同量级的场景。

### 6. 处方四：消除数据依赖的 shape

`tensor[mask]`、`torch.nonzero`、`torch.unique` 的同步来自输出 shape 未知：CPU 必须等 GPU 算出有多少个元素，才能分配输出。这类同步无法用异步手段消除，只能改写算法让 shape 固定：

```python title="tensor[mask] 的同步与固定 shape 的改写"
# 同步：输出长度取决于 mask 中 True 的个数
selected = x[mask]
loss = selected.pow(2).mean()

# 不同步：输出 shape 与 x 相同，用 0 填充未选中的位置
loss = torch.where(mask, x.pow(2), 0.0).sum() / mask.sum()
```

变长序列同理：用固定长度加 padding 加 attention mask，代替按实际长度切分。这也是[《编译执行与图优化》第六章](/pytorch-compilation-and-graph-optimization.html#六运行时编译何时发生到哪停止何时复用)讲 Dynamic Shape 时"数据依赖的 shape 会导致 graph break"的同一个问题——在 Eager 下表现为同步，在编译下表现为无法捕获。

### 7. 处方五：`set_sync_debug_mode`，找出所有同步点

前四条处方针对已知的同步点。未知的同步点用调试模式找：

```python title="set_sync_debug_mode 找出隐式同步"
torch.cuda.set_sync_debug_mode("warn")     # 检测到隐式同步时发出警告，带触发它的代码行
# 或 "error"：直接抛异常，用于 CI 中检查热路径
```

在训练循环上跑几步，警告列表能给出大部分同步点。它是实验性功能，不是每种同步操作都会报，`torch.distributed` 和 `torch.sparse` 里的就不覆盖；漏掉的在时间线上找 `cudaStreamSynchronize`。逐条判断：是必要的（如每百步的日志），还是意外的（如某个工具函数里的 `.item()`）。

### 8. 特例：数据加载

数据加载是 sync-bound 的一种常见形态：GPU 泳道大段空白，CPU 停在 `DataLoader.__next__`。GPU 不是在等同步，而是在等数据到达。

- **症状**：GPU 利用率周期性掉到零，周期等于一个 batch 的加载时间；
- **原因**：`num_workers` 不足；预处理太重；磁盘或网络 I/O 慢；collate 在主进程做了大量工作；
- **处方**：增加 `num_workers`；预处理离线化（提前 tokenize、缓存为二进制格式）；`prefetch_factor` 增大预取深度；`pin_memory=True`；把 augmentation 移到 GPU 上做。

判断方法：单独 Benchmark `DataLoader` 的迭代速度（不带模型），与训练 step 时间对比。如果加载一个 batch 的时间接近或超过训练一个 batch 的时间，数据加载就是瓶颈——此时优化模型毫无意义。

## 八、空间维度：显存

时间维度上的每一类处方几乎都与显存有关：增大 batch 消耗显存，融合减少中间 Tensor 节省显存，低精度减半激活值。所以显存分析不是独立话题，它决定了时间维度上有多少操作空间。

### 1. 训练时显存的构成

- **参数**：P × 每参数字节数
- **梯度**：与参数同形状、同 dtype
- **优化器状态**：Adam：两份 fp32 状态（m、v）；SGD with momentum：一份
- **激活值**：前向保存供反向使用的中间结果，∝ batch × seq × hidden × layers
- **临时工作区**：cuBLAS / cuDNN workspace，Attention 的 score 矩阵
- **Caching Allocator 的保留量**：已向驱动申请但当前未分配给 Tensor 的部分

前三项是**静态**的，与 batch 无关；激活值随 batch 线性增长，是单卡训练中可调节的主要部分。

### 2. 混合精度对显存的两面

第六章把低精度作为时间维度的处方。它对空间的影响不是单向的：

- **激活值**：bf16 减半——主要收益，∝ batch；
- **参数与梯度**：只有把参数本身存成 bf16 的写法才减半；原生 autocast 的参数和 `.grad` 仍是 fp32，不变；
- **主参数**：参数存成 bf16 时，必须另留一份 fp32 副本（第六章 §6：bf16 存不住小的更新量）——额外开销；
- **优化器状态**：保持 fp32。

以 Adam 为例，每个参数的静态占用，取三种常见 recipe：

| recipe | 每参数的静态占用 | 合计 |
|---|---|---|
| 纯 fp32 | fp32 参数 4 + fp32 梯度 4 + m 4 + v 4 | 16 B/参数 |
| PyTorch 原生 autocast | fp32 参数 4 + fp32 梯度 4 + m 4 + v 4<br/>参数 leaf 仍是 fp32，autocast 只在算子内部临时转 bf16；`.grad` 也是 fp32 | 16 B/参数 |
| DeepSpeed / Megatron 式 bf16 参数 | bf16 参数 2 + bf16 梯度 2 + fp32 主参数 4 + m 4 + v 4 | 16 B/参数 |

Table: Adam 下每个参数的静态占用：三种 recipe

三种写法的静态部分都是 16 B/参数，**没有减少**，收益全在激活值上。7B 参数的模型仅静态部分就是 112 GB，单卡放不下——这是[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)的起点。要把静态部分真正压下去，得换 recipe：bf16 参数 + bf16 的 m/v（DeepSeek-V3 的做法）、8-bit 优化器、或把 optimizer 状态分片到多卡（ZeRO）。

### 3. Caching Allocator：`allocated` 与 `reserved`

`cudaMalloc` / `cudaFree` 很慢（微秒到毫秒级，且 `cudaFree` 隐式同步）。PyTorch 的 CUDA Caching Allocator 在中间加了一层：向驱动申请大块（Segment），切成 Block 分配给 Tensor；Tensor 释放时 Block 回到缓存池，不还给驱动。

```python title="Caching Allocator 的四个查询接口"
torch.cuda.memory_allocated()       # 当前 Tensor 实际占用
torch.cuda.memory_reserved()        # 已向驱动申请的总量（allocated + 缓存中的空闲 Block）
torch.cuda.max_memory_allocated()   # 峰值，OOM 分析的关键数字
torch.cuda.reset_peak_memory_stats()
```

`nvidia-smi` 显示的是 `reserved`（加上 CUDA 上下文本身），不是模型真正在用的量。**`reserved` 高而 `allocated` 低不是泄漏，是缓存**。

> [!NOTE] Java 经验参照：committed 与 used
> `reserved` 与 `allocated` 的关系相当于 JVM 堆的 committed 与 used：GC 回收之后，堆通常不会马上把内存还给操作系统，进程的 RSS 不降；这里 Tensor 释放后 Block 留在缓存池，`nvidia-smi` 的数字同样不降。两边都要看实际在用的那个数，而不是进程向外申请的那个数。

### 4. 碎片

缓存池中的空闲 Block 可能总量足够但没有一块连续的足够大：

{% include anim.html name="pytorch-performance-optimization-and-debugging-allocator-steps" title="20 MiB Segment 的分配、切分、释放合并直到请求 5 MiB 失败，以及 expandable segments 尾部扩展的逐步演示" %}

OOM 报错信息里能直接看到这个状态：

```text title="CUDA OOM 的报错信息（数字为示意，末尾的文档链接略去）"
CUDA out of memory. Tried to allocate 5.00 GiB. GPU 0 has a total capacity of 79.15 GiB
of which 2.31 GiB is free. Including non-PyTorch memory, this process has 76.84 GiB
memory in use. Of the allocated memory 68.12 GiB is allocated by PyTorch, and 7.91 GiB
is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try
setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.
```

"reserved but unallocated" 接近 8 GB 是碎片的**线索**而不是证明：这个数还包含刚释放、等着下一步复用的正常缓存，以及峰值过后留下的空闲块。判断办法是看它在稳态里是否持续偏大、且 OOM 时请求的大小小于空闲总量——那才是"有空间但不连续"。下面把一个 Segment 内部按大小比例画出来，并标出两种常见"处方"各自作用在哪一层。这里按 [PyTorch v2.16.0 的 native allocator](https://github.com/pytorch/pytorch/blob/v2.16.0/c10/cuda/CUDACachingAllocator.cpp) 核对，单位用 MiB，对齐源码的大池映射粒度：

![20 MiB Segment 的碎片、尾部扩展与 empty_cache 的边界](/img/in-post/pytorch-performance-optimization-and-debugging-expandable-segments.svg)

- 普通 Segment：reserved 20 MiB，allocated 11 MiB，空闲 9 MiB。三块空闲各 3 MiB，没有一块 ≥ 5 MiB，只能尝试申请新 Segment；驱动空间不足时可能 OOM。
- 对照路径是假设从分配开始就启用 `expandable_segments:True`，不是把已有的 `cudaMalloc` Segment 原地改造成可扩展 Segment。5 MiB 的新分配从偏移 17 MiB 开始，复用尾部 3 MiB，再接新映射空间，不会跳过尾部空闲块。
- 这个例子还缺 2 MiB，但大池按 20 MiB 粒度映射。扩展后 reserved 为 40 MiB，allocated 为 16 MiB，空闲为 24 MiB；映射失败仍可能 OOM。图中的紫线是 20 MiB 映射边界，不是新 Block 的边界。
- `empty_cache()` 不能搬动活跃块，也不能归还上面仍有 used 块的普通 Segment。对 expandable Segment，它还能解映射完整的空闲物理页；不能把“只归还全空 Segment”当成所有模式下的规则。

缓解手段：

- `PYTORCH_ALLOC_CONF=expandable_segments:True`（报错里的 `PYTORCH_CUDA_ALLOC_CONF` 是旧名字，仍然有效）：让 Segment 可以扩展而不是新申请，显著减少碎片（2.x 引入）；
- 让 shape 稳定：动态 shape 是碎片的主要来源，因为每种 shape 的 Block 大小不同；
- `torch.cuda.empty_cache()` 归还缓存给驱动——普通 Segment 要整块全空才可归还，对上图这种"块内碎片"无能为力；expandable Segment 可以解映射完整的空闲物理页。它不会整理活跃块，只在多进程共享 GPU、或想让驱动重新分出一整块大 Segment 时有用（官方文档措辞是"某些情况下可能有帮助"），且会引入同步（第七章）。

> [!NOTE] Java 经验参照：碎片与整理
> G1 里大对象需要连续的 region，堆的空闲总量够却分配失败，与这里 reserved but unallocated 很大却 OOM 是同一类问题。JVM 最后可以靠移动对象来整理堆（Full GC 的 compaction）；Caching Allocator 不能——Tensor 里存的是显存地址，活跃的 Block 搬不动，只能从来源上减少碎片（稳定 shape、`expandable_segments`）。另外 `torch.cuda.empty_cache()` 不是 `System.gc()` 的对应物：它不回收任何还被引用的 Tensor，只把已经空闲的缓存还给驱动。

### 5. 峰值在哪里

平均占用不高但 OOM，说明某一时刻有尖峰。典型位置：

- **反向开始时**：所有激活值都还在，第一个反向 Kernel 又要分配梯度
- **优化器 step 时**：foreach 优化器可能一次性为所有参数分配临时 Tensor
- **Attention**：score 矩阵 batch × heads × seq × seq，seq=8k 时单层就是 GB 级
- **evaluation**：忘了 torch.no_grad()，保存了不需要的激活值

用 memory snapshot 精确定位：

```python title="memory snapshot 定位峰值"
torch.cuda.memory._record_memory_history(max_entries=100000)
train_step()
torch.cuda.memory._dump_snapshot("snapshot.pickle")
```

把 `snapshot.pickle` 拖进 `pytorch.org/memory_viz`，得到每个分配的时间线、大小和**分配时的 Python 调用栈**。这是 OOM 排查最有效的工具：直接看到峰值时刻哪几个 Tensor 占了显存、是哪行代码分配的。

### 6. 泄漏

`allocated` 随 step 单调增长，常见原因都是**无意中持有了计算图**：

```python title="total_loss 累加的三种写法"
total_loss += loss            # loss 带 grad_fn，整张图被引用，激活值无法释放
total_loss += loss.item()     # 正确，但是同步点（第七章）
total_loss += loss.detach()   # 正确且不同步
```

其他来源：把 Tensor 存进跨 step 的 list 或 dict；hook 中保存了中间结果；异常路径没有走到 `zero_grad`。

> [!NOTE] Java 经验参照：泄漏与引用
> 形态与 Java 一样：一个长生命周期的容器（静态 Map、缓存）还引用着对象，对象就回收不了；这里是一个跨 step 的变量引用着带 `grad_fn` 的 Tensor，整张计算图连同激活值都留着。排查工具也对应：堆 dump 加 MAT，对应 memory snapshot 加 memory_viz。不同的是回收时机：JVM 的对象要等 GC 判定不可达才回收；CPython 用引用计数，最后一个引用消失时 Tensor 立即释放（成环的对象要等 Python 的循环垃圾回收）。所以 `allocated` 持续上涨时，几乎总能找到一个还活着的具体引用。

### 7. 用时间换空间：Activation Checkpointing

激活值占用 ∝ 层数。Activation Checkpointing 只保存部分层的输入，反向时重新计算这段前向：

```python title="checkpoint 包住一个 transformer_block"
from torch.utils.checkpoint import checkpoint

y = checkpoint(transformer_block, x, use_reentrant=False)
```

两种模式下前向保存什么、反向到达时做什么，对比如下（L 层，每 k 层一个 checkpoint block）：

```mermaid
%% 图：Activation Checkpointing 的保存边界与反向重算
flowchart TB
    subgraph normal["默认：前向保存每层激活，显存 O(L)"]
        direction TB
        n_in["输入 x"] --> n_l1["<b>层 1 前向</b><br/>保存激活 a1"]
        n_l1 --> n_l2["<b>层 2 前向</b><br/>保存激活 a2"]
        n_l2 --> n_l3["<b>… 层 L 前向</b><br/>保存激活 aL"]
        n_l3 --> n_bw["<b>反向：直接读 aL … a1</b><br/>时间 = 1 次前向 + 1 次反向"]
    end
    subgraph ckpt["checkpoint：入口 O(L/k)，重算临时激活 O(k)"]
        direction TB
        c_in["输入 x"] --> c_b1["<b>block 1 前向（k 层）</b><br/>只保存入口 x1，内部激活即弃"]
        c_b1 --> c_b2["<b>… block L/k 前向</b><br/>只保存入口"]
        c_b2 --> c_arrive["反向到达 block j"]
        c_arrive --> c_re["<b>用入口 xj 重算所需前向</b><br/>临时激活至多 k 层"]
        c_re --> c_bw["<b>对 block j 做 backward</b><br/>释放重算的激活"]
        c_bw -->|"下一个 block j-1"| c_arrive
        c_bw -->|"全部 block 完成"| c_done["<b>时间 ≈ 2 次前向 + 1 次反向</b><br/>完整重算估算约 +30%"]
    end
    classDef save fill:#fde9d9,stroke:#c0392b;
    classDef light fill:#e8f5e9,stroke:#1e8449;
    classDef recompute fill:#fff4d6,stroke:#b9770e;
    class n_l1,n_l2,n_l3 save;
    class c_b1,c_b2 light;
    class c_re recompute;
```

上图按每层激活大小相同的模型估算。保存的 block 入口是 O(L/k)，反向重算一个 block 还需要 O(k) 临时激活，所以峰值是 O(L/k + k)，取 k ≈ √L 时为 O(√L)。时间按完整重算估算为约 2 次前向 + 1 次反向，比默认约多 30%；这里用的 `use_reentrant=False` 会在所需激活重建后提前停止，不一定把整个 block 重跑完（[v2.16.0 checkpoint 源码](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/checkpoint.py)）。[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)提过，AOTAutograd 的切分器在编译时自动做局部版本的这个权衡。

它是否值得取决于：省下的显存能否换来更大的 batch，更大的 batch 是否让 Kernel 从 launch-bound 变成 compute-bound（第五章）——如果能，总吞吐反而上升；如果 GPU 已经饱和，就是纯损失。第九章的案例会给出一个"不值得"的实例。

### 8. 用空间换时间

反方向的交换同样常见：

- **KV Cache**：推理时缓存已计算的 key/value，避免重算，显存 ∝ 序列长度
- **cuDNN workspace**：给 cuDNN 更多工作区，它能选择更快的算法
- **更大的 batch**：本身就是用显存换 GPU 利用率
- **预分配**：提前分配固定大小的 buffer，避免运行时分配与碎片

### 9. 内存：CPU 侧的空间什么时候重要

时间维度上 CPU 与 GPU 对称，空间维度上不对称：CPU 内存很少成为"时间去哪了"意义上的瓶颈，但在几个场景下是硬约束。

- **DataLoader 多 worker**：每个 worker 是一个进程；用 Python list 持有的数据集会因引用计数触发 copy-on-write，N 个 worker 复制 N 份。用 numpy 数组、内存映射文件或 Arrow 格式避免；
- **pinned memory**：页锁定内存不能换出，总量受操作系统限制；`pin_memory=True` 加大 prefetch 时可能耗尽；
- **CPU offload**：把优化器状态或部分参数放到内存（[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)里的 ZeRO-Offload），用 PCIe 带宽换显存容量；此时 CPU 内存容量和 PCIe 带宽同时成为约束；
- **数据集缓存**：把预处理结果全部放进内存加速 epoch，前提是放得下。

诊断手段是操作系统级的（`free`、`/proc/<pid>/status`、`psutil`），PyTorch 没有对应 `memory_allocated` 的 API——因为 CPU Tensor 用的是系统分配器，没有 Caching Allocator 那一层。

## 九、一个完整案例：Transformer block 的训练 step

把前面的工具和模型串起来，走一遍第一章 §5 的流程。耗时、吞吐和显存数字是示意，用来演示流程和记录方式，没有按第六章 §1 的时间下界校准，不要当作这个模型的真实性能。

### 1. 对象

一个标准的 Transformer block（Pre-LN）：

```python title="Block：标准的 Pre-LN Transformer block"
class Block(nn.Module):
    def __init__(self, d=512, heads=8):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.heads = heads

    def attention(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q = q.view(B, T, self.heads, -1).transpose(1, 2)
        k = k.view(B, T, self.heads, -1).transpose(1, 2)
        v = v.view(B, T, self.heads, -1).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        att = att.softmax(dim=-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        return self.proj(y)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x

model = nn.Sequential(*[Block() for _ in range(12)]).cuda()
```

训练 step：前向 → `loss.backward()` → `optimizer.step()`（AdamW）→ `zero_grad()`。序列长度 512。

### 2. 基线与正确性测试

```python title="step 函数与正确性测试"
def step(model, x):
    loss = model(x).float().pow(2).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss

# 正确性：保存 fp32、batch=8、固定种子下 20 步的 loss 序列作为参考
ref_losses = run_steps(model_ref, 20)

# 基线：Benchmark 一个 step
t = benchmark.Timer(stmt="step(model, x)", globals={...})
print(t.blocked_autorange(min_run_time=5))
```

```text title="基线：batch=8 fp32 eager"
基线  batch=8   fp32   eager        step: 48.2 ms      吞吐: 166 samples/s     峰值显存: 3.1 GB
```

### 3. 第一轮：采集与归类

```text title="第一轮 Profiler 归类：GPU 只忙 44%"
Profiler 表格
  Self CUDA total: 21 ms / step          ← GPU 只忙了 44%
  cudaLaunchKernel: 2100 次 / step       ← 平均 12 µs CPU 成本，共 25 ms
  aten::mm: 平均 18 µs                   ← 小 Kernel

时间线形态：CPU 泳道密集，GPU 泳道稀疏
```

对照第四章 §6 的表：**Launch-bound**（第五章）。batch=8、d=512 下每个 Kernel 太小，GPU 等 CPU。此时优化任何 Kernel 都无效。

### 4. 修改一：增大 batch（第五章处方一）

最直接的处方。显存有余量（3.1 GB），把 batch 提到 64：

```text title="修改一 batch=64：吞吐 3.3 倍"
batch=64  fp32   eager        step: 118 ms       吞吐: 542 samples/s     峰值显存: 19.6 GB
```

吞吐提升 3.3 倍。再看 Profiler：

```text title="batch=64 后的 Profiler：矩阵乘主导"
  Self CUDA total: 112 ms / step         ← GPU 忙 95%
  aten::mm: 68 ms（61%）                 ← 矩阵乘主导
  aten::softmax + aten::_softmax_backward_data: 14 ms
  aten::layer_norm / gelu / add / mul 等逐元素与归约: 22 ms
```

瓶颈从 launch-bound 变成了 GPU-bound，其中矩阵乘占六成——**Compute-bound**（第六章）。这才是可以谈 Kernel 性能的起点。

### 5. 修改二：低精度（第六章处方二）

矩阵乘 compute-bound，fp32 只能用 19.5 TFLOPs 的算力。切到 bf16 autocast：

```text title="修改二 bf16 autocast：吞吐 1255 samples/s"
batch=64  bf16   eager        step: 51 ms        吞吐: 1255 samples/s    峰值显存: 12.8 GB
```

```text title="bf16 后的 Profiler：Tensor Core 与新出现的 cast"
  aten::mm: 21 ms（Tensor Core，约 3 倍）
  逐元素与归约: 13 ms（数据量减半）
  aten::_to_copy: 4 ms                   ← 新出现：autocast 的 cast Kernel
```

正确性：bf16 的 20 步 loss 与 fp32 参考的相对差异在 1% 以内，曲线趋势一致。通过。显存：激活值减半，静态部分不变（第八章 §2）。

### 6. 修改三：`torch.compile`（第六章处方一，兼第五章处方二）

剩余时间里逐元素算子链（LayerNorm → 残差 → GeLU → cast）仍是一串独立的 memory-bound Kernel。交给 Inductor 融合：

```text title="修改三 torch.compile：吞吐 1684 samples/s"
batch=64  bf16   compile      step: 38 ms        吞吐: 1684 samples/s    峰值显存: 11.9 GB
                              首次调用: 47 s（冷编译）
```

- Kernel 数: 2100 → 640 / step
- aten::_to_copy: 消失（融合进相邻 Kernel）
- triton_*_fused_*: 9 ms（替代了原来 17 ms 的逐元素与归约）
- aten::mm: 21 ms（不变，Extern Kernel）

代价：47 秒冷编译；输入 shape 变化会触发重编译（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）。训练场景 shape 固定，可接受。

### 7. 修改四：算法级融合（第六章处方一）

Profiler 里 `softmax` 及其反向仍占 8 ms，且 memory snapshot 显示峰值处最大的 Tensor 是 `att`，有 `64 × 8 × 512 × 512 ≈ 1.34 亿`个元素。autocast 让 `softmax` 在 fp32 下算（第六章 §5），反向要用的有两份：

- `softmax` 的 fp32 输出：1.34 亿 × 4 B ≈ 537 MB，`softmax` 自己的反向要用；
- 转成 bf16、交给 `att @ v` 的那份：1.34 亿 × 2 B ≈ 268 MB，矩阵乘的反向要用。

Eager 下每层约 805 MB，12 层约 9.7 GB；`torch.compile` 之后保存哪几份由切分器决定，可能更少。手写的 attention 把 score 矩阵完整写到显存再读回来做 softmax，是典型的 memory-bound 模式。

换成融合的 `scaled_dot_product_attention`：

```python title="attention 换成 scaled_dot_product_attention"
def attention(self, x):
    ...
    y = F.scaled_dot_product_attention(q, k, v)      # 内部选择 FlashAttention 等融合实现
    ...
```

```text title="修改四 sdpa：吞吐 2207 samples/s"
batch=64  bf16   compile+sdpa step: 29 ms        吞吐: 2207 samples/s    峰值显存: 8.4 GB
```

score 矩阵不再物化，显存降 3.5 GB，时间降 9 ms。这是编译器发现不了的融合。

### 8. 第二轮：时间换空间是否值得（第八章 §7）

峰值显存降到 8.4 GB 后，可以考虑用 checkpointing 换更大的 batch：

```text title="第二轮：checkpoint 换更大 batch 的结果"
batch=64  + checkpoint 每个 Block   step: 36 ms    峰值显存: 4.1 GB
batch=128 + checkpoint 每个 Block   step: 68 ms    吞吐: 1882 samples/s    峰值显存: 7.6 GB
```

checkpoint 后加大 batch 的吞吐（1882）反而低于不 checkpoint 的 batch=64（2207）——GPU 在 batch=64 时已经饱和（第六章 §9），再加 batch 没有 launch 收益，而重算增加了 30% 计算。**这个案例里不值得**。如果基线是 batch=8 时显存就满了，结论会反过来。

### 9. 优化报告

每项改动不只说"快了多少"：

| 改动 | step 时间 | 节省的是 | 显存 | 精度 | shape 依赖 | 转移的成本 |
|---|---|---|---|---|---|---|
| batch 8→64 | 48 → 118 ms（吞吐 ×3.3） | Launch 开销 | +16.5 GB | 无 | — | 无 |
| bf16 autocast | 118 → 51 ms | 计算（Tensor Core）+ 访存（减半） | −6.8 GB | loss 相对差 <1% | — | 无 |
| `torch.compile` | 51 → 38 ms | 访存（融合）+ Launch | −0.9 GB | 浮点结合顺序 | shape 变化触发重编译 | 47 s 冷编译 |
| SDPA | 38 → 29 ms | 访存（不物化 score） | −3.5 GB | 与手写实现容差内一致 | 要求 head_dim 等满足 Kernel 约束 | 无 |
| checkpoint | 29 → 36 ms | — | −4.3 GB | 无 | — | +30% 计算，**未采用** |

Table: 优化报告：每项改动的收益与转移的成本

把这几步的 step 时间与峰值显存画在一起，能看到两条曲线并不同向：第一步 batch 加大让 step 变长、显存暴涨，却是吞吐提升最大的一步；之后三步在 batch=64 不变的前提下同时压低时间和显存。

![Transformer 案例各轮优化的 step 时间与峰值显存](/img/in-post/pytorch-performance-optimization-and-debugging-case-steps.svg)

从 166 到 2207 samples/s，13 倍。其中没有一项是"优化某个 Kernel"，全部是**改变瓶颈类别**：先消灭 launch-bound，再对 compute-bound 用 Tensor Core，再对 memory-bound 做融合。

### 10. 这条路径的通用性

案例的顺序不是偶然：

1. 先看 GPU 利用率：低 → CPU 侧或同步（第五章、第七章），先解决它，否则其他优化无法测量；
2. 再看 Kernel 时间分布：矩阵乘主导 → 低精度；逐元素主导 → 融合（第六章）；
3. 再看显存峰值组成：大 Tensor 能否不物化；激活值能否重算；是否值得（第八章）；
4. 每步回到正确性测试和 Benchmark。

不同模型的具体数字不同，但顺序几乎总是这样。跳过第一步直接做第二步，是性能优化中最常见的浪费。

## 十、本文小结

### 1. 两个维度、一种交换

1. **时间**——两条时间线：CPU 提交 / GPU 执行，异步，由较长者决定 step 时间。
   - CPU 侧：Python-bound / Launch-bound（第五章）；
   - GPU 侧：Memory-bound / Compute-bound（第六章，$$T \ge \max(\text{数据量}/\text{带宽},\ \text{运算量}/\text{算力})$$）；
   - 两侧之间：Sync-bound（第七章）。
2. **空间**——显存 = 参数 + 梯度 + 优化器状态 + 激活值 + 工作区 + 缓存（第八章）。
3. **交换**——时间 ↔ 空间：checkpointing 用时间换空间、加大 batch 用空间换时间；低精度同时省两者，代价是数值精度。

### 2. 症状 → 归类 → 工具 → 处方

| 症状 | 归类 | 观察工具 | 处方 | 位置 |
|---|---|---|---|---|
| GPU 利用率低，CPU 100%，Kernel 多而小 | Launch-bound | Profiler 表格（`cudaLaunchKernel` 占比）、时间线形态 | 增大 batch、融合、CUDA Graphs、fused 优化器 | 五 |
| GPU 利用率低，CPU 时间不在算子上 | Python-bound | Profiler `with_stack` | 向量化、`torch.compile`、预处理移出循环 | 五 |
| GPU 忙，逐元素算子占比高 | Memory-bound | Profiler 按 CUDA 时间排序、ncu DRAM Throughput | 融合、算法级融合、bf16、数据布局 | 六 |
| GPU 忙，矩阵乘占比高 | Compute-bound | Profiler、ncu SM Throughput | Tensor Core（bf16 / TF32）、减少计算量 | 六 |
| 时间线两侧交替空洞 | Sync-bound | `set_sync_debug_mode`、时间线 | 批量取回、pinned memory + 异步拷贝、避免数据依赖 shape | 七 |
| GPU 大段空白，CPU 停在 DataLoader | 数据加载 | 单独 Benchmark DataLoader | `num_workers`、离线预处理、prefetch | 七 |
| `reserved` ≫ `allocated`，OOM | 碎片 | OOM 信息、`memory_reserved` | `expandable_segments`、稳定 shape | 八 |
| `allocated` 单调增长 | 泄漏 | memory snapshot | 找到持有 `grad_fn` 的引用 | 八 |
| 平均显存不高但 OOM | 峰值 | memory snapshot 时间线 | 不物化大 Tensor、checkpoint、`no_grad` | 八 |

Table: 症状、归类、工具与处方速查

### 3. 测量的纪律

- 计时必须同步，或用 CUDA Event；
- warmup 后再测，报告中位数与分布；
- 写明口径：batch / seq / dtype / 硬件 / 版本；
- 正确性测试先于性能改动，容差有依据；
- 一次只改一件事，每次回到同一个 Benchmark。

### 4. 优化报告的五个问题

1. 节省的是计算、访存、同步还是 launch？
2. 是否增加了显存？
3. 是否改变了数值精度？
4. 是否只对特定输入 shape 有效？
5. 是否把成本转移到了编译或初始化阶段？

### 5. 与前几篇的连接

| 本篇的结论 | 在哪 | 依赖哪一篇的哪个机制 |
|---|---|---|
| 访存模式决定 memory-bound Kernel 的实际带宽 | 第六章 §7 | [《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)：stride / contiguous |
| 泄漏几乎总是持有了带 `grad_fn` 的 Tensor | 第八章 §6 | [《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)：`grad_fn` 持有计算图 |
| 混合精度为什么快、快在哪类瓶颈、代价的边界 | 第六章 §5–6 | [《训练系统》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)：autocast / GradScaler |
| 每个算子在 CPU 上的固定成本从哪来 | 第五章 §1 | [《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)：入口 / 分发 / 执行 |
| 融合是 memory-bound 算子的处方 | 第六章 §4 | [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)：融合与内存规划 |

Table: 本篇各结论与前几篇机制的对应

### 6. 本篇涉及的源码位置

本篇讨论的机制在源码中的位置（对应[《PyTorch 整体介绍》第七章「代码视角——源码目录与库的分层」](/pytorch-overall-introduction.html#七第三张地图代码视角源码目录与库的分层)的代码地图）：

| 路径 | 内容 |
|---|---|
| `torch/utils/benchmark/` | `Timer`、`Compare`：处理预热、同步与统计的 Benchmark 工具 |
| `torch/profiler/profiler.py`、`torch/csrc/profiler/`、`third_party/kineto/` | Profiler 的 Python 接口、C++ 采集与 CUPTI 集成 |
| `c10/cuda/CUDAStream.h`、`torch/cuda/streams.py` | Stream 与 Event：异步执行模型的实现 |
| `c10/cuda/CUDAFunctions.cpp` | `set_sync_debug_mode` 检测隐式同步的实现 |
| `c10/cuda/CUDACachingAllocator.cpp`、`torch/cuda/memory.py` | 缓存分配器：block 池、碎片、`allocated` / `reserved`、memory snapshot |
| `torch/cuda/graphs.py`、`aten/src/ATen/cuda/CUDAGraph.cpp` | CUDA Graphs：消除 launch 开销 |
| `torch/utils/checkpoint.py` | Activation Checkpointing：用 `saved_tensors_hooks` 实现的重算 |
| `aten/src/ATen/native/transformers/` | `scaled_dot_product_attention` 的 FlashAttention / 内存高效实现选择 |

Table: 本篇涉及的源码位置

到这里，单卡上的 PyTorch 已经讲完：Tensor、Autograd、Module、算子、扩展、编译、性能。第八章算过，7B 模型仅静态显存就要 112 GB，单卡放不下。[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)进入多卡：

> **当一张卡放不下模型或跑不完数据时，PyTorch 如何把计算和状态切分到多个设备，并让通信与计算重叠？**

## 十一、自测

1. 不加 `torch.cuda.synchronize()` 用 `time.time()` 量一个 GPU 算子，量到的是什么？

   <details markdown="1"><summary>答案</summary>

   只量到 CPU 把 kernel 提交进 stream 的时间（微秒级），GPU 还没算完；必须同步后再读时间，或用 CUDA Event。`torch.utils.benchmark.Timer` 自动处理这件事以及预热与多次重复。

   </details>

2. Profiler 时间线上 GPU 大部分时间空闲、CPU 一直忙、每个 kernel 只有几微秒——是哪类瓶颈？三个处方？

   <details markdown="1"><summary>答案</summary>

   launch-bound：每个 kernel 太小，CPU 提交一个的时间比 GPU 执行一个还长；增大 batch（让每个 kernel 更大）、算子融合 / `torch.compile`（减少 kernel 数）、CUDA Graphs（一次提交整段）；优化器用 `fused=True` / `foreach`。

   </details>

3. `memory_reserved()` 40 GB 但 `memory_allocated()` 只有 20 GB 且报 OOM，发生了什么？开哪个开关？

   <details markdown="1"><summary>答案</summary>

   碎片化：caching allocator 缓存的块被切成不连续的小段，新的大请求放不进任何一段；`PYTORCH_ALLOC_CONF=expandable_segments:True` 让段可增长，或让每步的 shape 稳定。

   </details>

4. 训练时 GPU 时间线每隔一段就有对称的空洞、`nvidia-smi` 利用率上下跳——最可能是什么？怎么抓到源头？

   <details markdown="1"><summary>答案</summary>

   sync-bound：循环里有 `.item()`、`print(loss)`、`tensor.tolist()` 或依赖数据的 shape（`nonzero`、`masked_select`）强制 CPU 等 GPU；`torch.cuda.set_sync_debug_mode("warn")` 能抓到其中大部分，在触发的代码行发出警告。

   </details>

5. 逐元素算子（`add`、`gelu`、`layernorm`）在 profiler 里占了 40% 的 GPU 时间，能靠换更快的 GPU 解决吗？

   <details markdown="1"><summary>答案</summary>

   收益有限——它们是 memory-bound，时间由字节数 / 带宽决定；处方是融合（`torch.compile` 把相邻逐元素算子合进一个 kernel）、用 bf16 减半字节、或算法级融合（FlashAttention 不物化中间矩阵）。

   </details>

[^q0]: **判断慢**：先量而不是猜——用 `torch.utils.benchmark.Timer` 处理预热、同步与统计，与一个理论下界比（FLOPs / 峰值算力、字节数 / 带宽），离下界几倍才叫慢（[第二章](#二度量1异步执行模型正确计时的前提)、[第三章](#三度量2benchmark-方法怎么得到可信的数字)）。**定位为什么慢**：用 `torch.profiler` 的时间线把症状归到五类——GPU 空闲、CPU 忙、kernel 多而小是 **launch-bound**（融合、CUDA Graphs）；CPU 时间不在算子上是 **Python-bound**（`with_stack` 找到、向量化或 compile）；GPU 忙且逐元素算子占比高是 **memory-bound**（融合、bf16、布局）；GPU 忙且 GEMM 占比高是 **compute-bound**（Tensor Core、减算量）；时间线两侧交替空洞是 **sync-bound**（`.item()`、`nonzero`，用 `set_sync_debug_mode` 抓），GPU 大段空白、CPU 停在 DataLoader 是它的特例（[第四](#四度量3profiler-与-nsight怎么看出瓶颈属于哪一类)至[七章](#七时间维度3两侧之间sync-bound)）。显存另一张表：`reserved ≫ allocated` 是碎片、`allocated` 单调涨是泄漏（memory snapshot 找持有 `grad_fn` 的引用）、平均不高但 OOM 是峰值（[第八章](#八空间维度显存)）。原则：先分层再动手，改完再量。[第九章](#九一个完整案例transformer-block-的训练-step)在一个 Transformer block 上完整走一遍。
