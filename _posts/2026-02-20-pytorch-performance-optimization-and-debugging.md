---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（11）：性能优化与调试"
subtitle: "Performance Optimization and Debugging in PyTorch"
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-02-20
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

前面几篇建立了 PyTorch 的执行模型：Tensor 如何存储（[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)），Autograd 如何记录反向（[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)），算子如何分发到 Kernel（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)），编译器如何把多个算子融合成更少的 Kernel（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）。这一篇集中讨论性能，回答一个问题：

> **如何判断一个 PyTorch 程序慢，以及如何定位它为什么慢？[^q0]**

很多性能优化没有效果，不是因为不知道优化手段，而是因为**没有正确地测量**，或者**对着错误的瓶颈用力**：GPU 利用率只有 30% 时去优化 Kernel，显存碎片导致 OOM 时去减 batch，Python 开销占主导时去换更快的 cuBLAS 版本。所以本文的重心是**性能模型**和**测量方法**，优化手段是从模型推导出来的结论。

本文的数字分三种，出现时都会标明：

- **规格**：A100 的算力和带宽，来自 NVIDIA 公布的数字，取整使用；
- **推算**：从形状、dtype 和规格算出来的时间下界与显存，不是实测；
- **公开实测**：别人发表的数字，附出处。

讲机制的示意图用整数画出比例，图题里写「示意」。

## 一、总览：一次 step 的时间去哪了

全文用同一个例子：12 层 Transformer，hidden 512、8 个头，序列长度 512，在一张 A100 上训练，batch=1，fp32。跑起来觉得慢，`nvidia-smi` 里 GPU 利用率也不高。它到底慢不慢，慢在哪里，先改什么？只看这几个症状回答不了，要先算出这一步最快能有多快，再量出实际用了多久，最后看差出来的时间在哪一侧。

本文就按**先测对、再归类、再开处方**组织：第二到第四章是度量，弄清异步执行下怎样正确计时、怎样算出下界、怎样从 Profiler 和 Nsight 的输出看出瓶颈属于哪一类；第五到第七章是时间维度的六类瓶颈，按 CPU 侧、GPU 侧、两侧之间与输入分章，前两章末尾各把处方用到这个例子上一次；第八章是空间维度，显存；第九章把各步的账合成一份优化报告，再和公开的实测对照。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：度量三章、时间维度三章、空间维度一章，最后合成优化报告
flowchart TB
    subgraph MEASURE["度量（第二至四章）"]
        direction TB
        C2["<b>异步执行模型（第二章）</b><br/>• time.time() 为什么会骗你<br/>• Stream 是队列<br/>• 同步是测量的边界"]
        C3["<b>Benchmark 方法与时间下界（第三章）</b><br/>• torch.utils.benchmark 与 warmup<br/>• 口径决定结论，正确性先于性能<br/>• 从形状和规格算出最快能有多快"]
        C4["<b>Profiler 与 Nsight（第四章）</b><br/>• 表格：Self 与 total<br/>• 时间线的形态<br/>• 从形态到归类"]
        C2 -- "计时边界定了，怎样得到稳定的数、和谁比" --> C3
        C3 -- "知道差几倍了，看时间花在哪一类" --> C4
    end
    subgraph TIME["时间维度（第五至七章）"]
        direction TB
        C5["<b>CPU 侧瓶颈（第五章）</b><br/>• Python-bound 与 Launch-bound<br/>• 六个处方：增大 batch、融合、CUDA Graphs 等"]
        C6["<b>GPU 侧瓶颈（第六章）</b><br/>• Memory-bound 与 Compute-bound<br/>• Roofline<br/>• 处方：融合、低精度、数据布局"]
        C7["<b>两侧之间与输入（第七章）</b><br/>• Sync-bound：隐式同步点<br/>• 批量取回、异步拷贝、多 Stream 重叠<br/>• Data-bound：等输入"]
        C5 -- "Kernel 变大后，瓶颈移到 GPU" --> C6
        C6 -- "两侧互等，或都在等数据" --> C7
    end
    C8["<b>显存（第八章）</b><br/>• 构成与 Caching Allocator<br/>• 碎片、峰值、泄漏<br/>• 时间与空间的交换"]
    C9["<b>优化报告（第九章）</b><br/>• 案例各步的下界、提交次数、显存<br/>• 和公开实测对照"]
    C4 -- "GPU 稀疏、CPU 在忙" --> C5
    C7 -- "时间之外的另一个维度" --> C8
    C8 -- "把案例各步的账合在一起" --> C9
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
- **Benchmark 方法与时间下界**：先 warmup、明确测什么、先过正确性测试、控制变量；再从形状和规格算出下界，实际时间除以下界才知道慢几倍（[第三章](#三度量2benchmark-方法与时间下界)）。
- **Profiler 与 Nsight**：读 `torch.profiler` 的表格和时间线，必要时用 Nsight Systems 看系统时间线、Nsight Compute 看单个 Kernel，把形态归到六类之一（[第四章](#四度量3profiler-与-nsight怎么看出瓶颈属于哪一类)）。
- **CPU 侧瓶颈**：每个算子在 CPU 上有固定成本，Kernel 太小或 Python 太多时 GPU 空等；六个处方从增大 batch 到把非计算工作移出循环（[第五章](#五时间维度1cpu-侧python-bound-与-launch-bound)）。
- **GPU 侧瓶颈**：用 Arithmetic Intensity 和 Roofline 判断 Kernel 卡在带宽还是算力，处方是融合、低精度和数据布局（[第六章](#六时间维度2gpu-侧memory-bound-与-compute-bound)）。
- **两侧之间与输入**：隐式同步点让两侧轮流空闲，处方是降低同步频率、异步拷贝、多 Stream 重叠；数据供不上时两侧都在等（[第七章](#七时间维度3两侧之间与输入sync-bound-与-data-bound)）。
- **显存**：训练显存的构成、分配器怎样切分与合并、碎片、峰值和泄漏，以及 Activation Checkpointing 这类时间与空间的交换（[第八章](#八空间维度显存)）。
- **优化报告**：把案例每一步的下界、提交次数和显存排成一张表，再看公开实测里同样几步的效果（[第九章](#九优化报告与公开实测)）。

### 1. 两条时间线

理解 PyTorch 性能的起点是：**CPU 和 GPU 是两个独立运行的处理器，通过一条队列连接**。

![CPU 提交与 GPU 执行的两条时间线](/img/in-post/pytorch-performance-optimization-and-debugging-cpu-gpu-queue.svg)

CPU 执行 Python 代码，走完[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)里的入口和分发，把 Kernel **提交**到 GPU 的队列（CUDA Stream）后**立即返回**，继续执行下一行 Python。GPU 从队列中按序取出 Kernel 执行。两者异步，所以一次训练 step 的耗时由两条时间线中**较长的那条**决定，而且两条线上各有不同的瓶颈。

### 2. 时间维度：六类瓶颈

一次训练 step 从取 batch 到参数更新，要穿过下面这些环节。六类时间瓶颈和显存问题，各自落在其中一个环节上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：一次训练 step 穿过的环节，以及六类瓶颈和显存各自所在的位置
flowchart TB
    DL["<b>DataLoader（第七章 §8）</b><br/>• worker 进程加载与 collate<br/>• pin-memory 线程把 batch 放进 pinned memory<br/>• 供不上时：Data-bound"]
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

图里橙色是 CPU 侧，绿色是 GPU 侧，黄色是连接两侧的队列与同步。六类瓶颈按位置排开：

| 位置 | 类别 | 时间花在 |
|---|---|---|
| CPU 侧 | **Python-bound** | Python 解释、框架逻辑 |
| ^^ | **Launch-bound** | 提交大量小 Kernel |
| GPU 侧 | **Memory-bound** | 搬运数据 |
| ^^ | **Compute-bound** | 做算术 |
| 两侧之间 | **Sync-bound** | CPU 等 GPU 排空，GPU 再等 CPU 提交 |
| 输入 | **Data-bound** | 两侧都在等下一个 batch |

Table: 六类时间瓶颈的位置

同一个程序在不同条件下会落入不同类别：batch 很小时可能是 launch-bound，batch 大了变 compute-bound，换成低精度后矩阵乘变快，又轮到 memory-bound。**优化就是不断把瓶颈从一类推到另一类，直到达到硬件上限或成本上限。** 本文的例子会把这条路走一遍。

### 3. 空间维度：显存

显存决定了 batch 能开多大、模型能放多大，而 batch 大小反过来决定了上面六类中的哪一类是瓶颈。所以显存分析是性能分析的一部分。显存问题有自己的分类：

- **真的不够**：参数 + 梯度 + 优化器状态 + 激活值 超过物理显存
- **碎片**：allocated 远小于 reserved，有空间但不连续
- **泄漏**：allocated 随 step 单调增长
- **峰值**：平均占用不高，某一时刻（如反向开始时）尖峰 OOM

两个维度之间可以交换：Activation Checkpointing 用时间换空间；混合精度同时省时间和空间，代价是数值精度。

### 4. 诊断流程

所有性能工作遵循同一条流程：

1. **建立基线**：可复现的测量脚本，固定输入、固定环境，记录数字，并和时间下界比；
2. **设计正确性测试**：改之前就要有，与参考实现比对，容差明确；
3. **采集性能数据**：用 Profiler 或 Nsight 看时间线，而不是猜；
4. **定位瓶颈**：归入六类之一，确认是主要矛盾（决策树见第四章 §8）；
5. **修改实现**：一次只改一件事；
6. **重新 Benchmark**：同一脚本、同一环境；
7. **确认没有回归**：正确性测试通过；检查显存、精度、编译时间是否变差。

### 5. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| | **度量：归类之前必须先测对** | |
| 二 | 度量（1）：异步执行模型 | 正确计时的前提：Stream、同步是测量的边界 |
| 三 | 度量（2）：Benchmark 方法与时间下界 | warmup、口径、正确性先于性能；下界怎么算；案例的基线 |
| 四 | 度量（3）：Profiler 与 Nsight | 工具地图、表格、时间线、nsys、ncu、决策树 |
| | **时间维度：六类瓶颈** | |
| 五 | 时间维度（1）：CPU 侧 | Python-bound 与 Launch-bound，六个处方；用到案例上 |
| 六 | 时间维度（2）：GPU 侧 | Memory-bound 与 Compute-bound，三个处方；用到案例上 |
| 七 | 时间维度（3）：两侧之间与输入 | Sync-bound 与 Data-bound |
| | **空间维度与汇总** | |
| 八 | 空间维度：显存 | 构成、分配器、碎片、snapshot、OOM 排查、时间换空间 |
| 九 | 优化报告与公开实测 | 案例各步的总账，和两组公开实测对照 |
| 十 | 本文小结 | |
| 十一 | 自测 | 6 道题 |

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

## 三、度量（2）：Benchmark 方法与时间下界

这一章解决两件事：怎样量出一个可信的数（§1–§5），以及怎样判断这个数是快还是慢（§6、§7）。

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

它自动在每次测量前后 `synchronize`，自动决定运行次数直到累计时间达到 `min_run_time`。打印出来的是中位数（Median）、四分位距（IQR）和测量次数，而不是均值：性能数据通常是右偏分布（偶发的慢），中位数更稳健。IQR 相对中位数很大，说明环境不稳定，先别急着下结论。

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

容差要有依据：fp32 实现之间的差异通常在 `1e-5` 量级；涉及 bf16 时 `1e-2` 是常见起点（第六章 §5 解释为什么）；融合改变了浮点结合顺序，`1e-6` 的容差几乎必然失败。训练场景还应比对若干 step 后的 loss 曲线，而不只是单次前向。

没有正确性测试的"加速"不是优化，是待发现的 bug。

### 5. 控制变量

- 固定随机种子和输入数据；
- 关闭其他 GPU 进程（`nvidia-smi` 确认）；
- 注意 GPU 时钟：连续高负载会触发降频，长 Benchmark 的后半段可能比前半段慢；
- `torch.backends.cudnn.benchmark = True` 会让 cuDNN 为每个新 shape 试跑多个算法——对固定 shape 有益，对动态 shape 有害，且首次调用极慢；
- 一次只改一个变量。

### 6. 多慢才叫慢：先算时间下界

量出一个数之后，它是快是慢，要有东西可比。能用来比的是**时间下界**：这点工作在这块硬件上最快也要多久。

一个 Kernel 做两件事：从显存读入数据、写出结果，是**访存**；对数据做算术，是**计算**。两者在硬件上由不同单元执行，可以重叠，所以时间不会少于其中较长的一项：

$$
T \ge \max\left(\frac{\text{数据量}}{\text{显存带宽}},\ \frac{\text{运算量}}{\text{峰值算力}}\right)
$$

数据量是读和写的字节数之和。本文用 A100 80GB 的规格（取整）代入：

| 指标 | A100 80GB（取整） |
|---|---:|
| fp32 算力 | 19.5 TFLOP/s |
| bf16 算力（Tensor Core） | 312 TFLOP/s |
| 显存带宽 | 2 TB/s |

Table: A100 80GB 的算力与显存带宽

数字出自 [NVIDIA A100 的规格页](https://www.nvidia.com/en-us/data-center/a100/)，带宽原值是 2039 GB/s。

**例子**：§1 的 `x @ w`，两个 `[4096, 4096]` 的 fp32 矩阵相乘。

1. 运算量：输出有 4096² 个数，每个数要 4096 次乘和 4096 次加，共 $$2 \times 4096^3 \approx 137$$ GFLOP；
2. 算术时间：137 GFLOP ÷ 19.5 TFLOP/s ≈ 7.05 ms；
3. 数据量：读两个、写一个矩阵，$$3 \times 4096^2 \times 4$$ B ≈ 201 MB；
4. 访存时间：201 MB ÷ 2 TB/s ≈ 0.10 ms；
5. 取大的一项，下界是 7.05 ms。

量出来 8 ms，说明已经接近极限，换写法没有用；量出来 70 ms，说明差了 10 倍，一定有别的东西在占时间。一个训练 step 的下界，就是把每个算子的下界加起来：同一条 Stream 上的 Kernel 是一个接一个执行的。

### 7. 案例的基线：下界与提交次数

现在把这个算法用到贯穿全文的例子上。模型由 12 个相同的 block（Pre-LN）组成：

```python title="Block：标准的 Pre-LN Transformer block"
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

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
```

```python title="案例的模型、优化器与一个训练 step"
device = "cuda"
model = nn.Sequential(*[Block() for _ in range(12)]).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False)   # 逐个参数更新
x = torch.randn(1, 512, 512, device=device)                                 # batch=1，T=512，d=512

def step(model, x):
    loss = model(x).float().pow(2).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss
```

`foreach=False` 是故意的：很多自己写的优化器就是这样一个参数一个参数更新的，第五章会改掉它。

**矩阵乘的运算量。** 记 $$n = B \times T$$ 是 token 数，$$d = 512$$。一个 $$[n, a] \times [a, b]$$ 的矩阵乘是 $$2nab$$ 次运算，一层里有：

| 位置 | 形状 | 运算量 |
|---|---|---:|
| `qkv` | `[n, d] × [d, 3d]` | $$6nd^2$$ |
| `proj` | `[n, d] × [d, d]` | $$2nd^2$$ |
| `fc1`、`fc2` | `[n, d] × [d, 4d]`、`[n, 4d] × [4d, d]` | $$16nd^2$$ |
| `q @ k`、`att @ v` | 每个头各做一次，8 个头合计 | $$4BT^2d$$ |

Table: 一层前向里矩阵乘的运算量

batch=1 时 $$n = 512$$：$$24nd^2 = 3.22$$ GFLOP，$$4BT^2d = 0.54$$ GFLOP，一层前向 3.76 GFLOP。反向要分别对两个输入求梯度，每个矩阵乘变成两个，所以整步是前向的 3 倍：3.76 × 12 × 3 ≈ 135 GFLOP。

**时间下界。** 135 GFLOP ÷ 19.5 TFLOP/s ≈ 6.94 ms。其余算子（LayerNorm、softmax、GeLU、加法、优化器）按读写字节数算，合计 4.88 GB，÷ 2 TB/s ≈ 2.44 ms。整步下界 **9.38 ms**。

**提交次数。** 光有 GPU 的时间不够，还要数 CPU 提交了多少次。一个改数据的 ATen 算子至少提交一个 Kernel，`view`、`transpose` 这类只改元数据的不提交：

| 阶段 | 次数 | 怎么来的 |
|---|---:|---|
| 前向 | 170 | 每层 14 个，加上算 loss 的 2 个 |
| 反向 | 316 | 每层约 26 个：每个线性层 3 个（两个矩阵乘、一个对 bias 求和），其余是各算子自己的反向 |
| 优化器 | 1152 | 144 个参数 Tensor × 每个 8 次逐元素运算 |
| 合计 | 1638 | |

Table: 案例基线一步的提交次数（推算）

> [!NOTE] 这些数是怎么数出来的
> 用 `FakeTensorMode` 跑同一个 `step`：Tensor 只有形状和 dtype，没有数据，所以不需要 GPU。再用 `TorchDispatchMode` 拦下每一个 ATen 算子，记下它读写多少字节、分配了哪些 Storage。后面各章案例的次数、字节数和显存都是这样得到的。没有算进去的有：Kernel 自己的启动时间、cuBLAS 的临时工作区、一个算子拆成几个 Kernel 的情况。所以实际时间和显存只会更大。

**临界提交成本。** GPU 这边至少要 9.38 ms，CPU 这边要提交 1638 次。平均每次提交只要超过 9.38 ms ÷ 1638 ≈ **5.7 µs**，CPU 就比 GPU 的下界还慢，GPU 只能等。用这个数可以预先判断基线会卡在哪里，第四、五章接着用。

**要量的数。** 在自己的卡上用 §1 的 `Timer(stmt="step(model, x)", ...)` 量这个 step，把中位数除以 9.38 ms，就是「离下界几倍」。同时按 §4 存一份参考：fp32、固定种子下 20 步的 loss，后面每次修改都和它比。

## 四、度量（3）：Profiler 与 Nsight——怎么看出瓶颈属于哪一类

Benchmark 告诉你"多慢"。要知道"为什么慢"，必须看时间线。

### 1. 工具地图

每种工具只能看到某几层。用错工具，看到的是噪声。

| 工具 | 观察什么 | 看不到什么 |
|---|---|---|
| `time.time()` + `synchronize` | 端到端墙钟时间 | 时间花在哪一层 |
| `torch.utils.benchmark` | 单个操作的稳定耗时 | 整体程序的行为 |
| `torch.profiler` | CPU 算子 / GPU Kernel 时间线、调用栈、显存事件 | Kernel 内部为什么慢 |
| Nsight Systems | 系统级时间线：CPU 线程、CUDA API、Kernel、内存拷贝、NVTX 标记 | Kernel 内部为什么慢 |
| Nsight Compute | 单个 Kernel 的硬件指标：占用率、带宽利用、指令吞吐 | 程序整体 |
| `torch.cuda.memory_*` / memory snapshot | 显存分配的时间线与调用栈 | 时间性能 |

Table: 性能工具地图：每种工具能看到什么

先用 Profiler 或 Nsight Systems 确定**哪一类**瓶颈，再决定是否需要 Nsight Compute 深入**某个 Kernel**。多数问题在第一步就能定位。

### 2. `torch.profiler`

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

print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15))
```

它同时记录 CPU 侧的算子调用（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)里的入口、分发）和 GPU 侧的 Kernel 执行，并把两者关联起来。`record_function` 在时间线上打自定义标记，`schedule` 避免记录 warmup。

> [!NOTE] Java 经验参照：JFR 与 async-profiler
> `torch.profiler` 更接近 JFR 的事件记录，而不是 async-profiler 的调用栈采样：每次算子调用、每个 Kernel 都是一条带起止时间的事件，所以调用次数是精确的，开销也随算子数量增长（开 `with_stack=True` 时更明显）。JVM 的 profiler 面对一种处理器；`torch.profiler` 要把 CPU 侧的算子事件和 GPU 侧的 Kernel 事件放到同一条时间轴上，并标出哪次提交对应哪个 Kernel。

### 3. 表格怎么读

#### 3.1 Self 与 total

先看一张真实的表。下面这个小模型只有 LayerNorm、两个线性层、GeLU 和残差，在 CPU 上就能跑：

```python title="在 CPU 上得到一张 profiler 表格"
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity

torch.manual_seed(0)
torch.set_num_threads(1)

class Tiny(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.ln, self.fc1, self.fc2 = nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.ln(x))))

tiny = nn.Sequential(*[Tiny() for _ in range(4)])
data = torch.randn(8, 128, 256)
tiny(data)                                                 # 预热
with torch.no_grad(), profile(activities=[ProfilerActivity.CPU]) as prof:
    tiny(data)
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=12))
```

```text title="PyTorch 2.2.2、Intel i7-4770HQ、单线程上的输出（省去两列百分比中的一列和后几行）"
                   Name    Self CPU %      Self CPU     CPU total  CPU time avg    # of Calls
           aten::linear         0.07%     224.000us     277.157ms      34.645ms             8
            aten::addmm        79.54%     268.207ms     276.636ms      34.580ms             8
             aten::gelu        16.21%      54.670ms      54.670ms      13.668ms             4
            aten::copy_         2.49%       8.399ms       8.399ms       1.050ms             8
       aten::layer_norm         0.01%      43.000us       3.058ms     764.500us             4
aten::native_layer_norm         0.88%       2.965ms       3.015ms     753.750us             4
              aten::add         0.68%       2.304ms       2.304ms     576.000us             4
Self CPU time total: 337.189ms
```

`aten::linear` 的 total 是 277 ms，排在第一；它的 Self 却只有 0.224 ms。两列的意思不同：

- **total**：从进入这个算子到它返回，包括它调用的其他算子；
- **Self**：total 减去它直接调用的那些算子，只剩它自己的部分。

以 `aten::layer_norm` 为例，把 3058 µs 拆开：

![layer_norm 的 total 由自己的 Self 和 native_layer_norm 的 total 组成](/img/in-post/pytorch-performance-optimization-and-debugging-self-total.svg)

`layer_norm` 只做转交（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)里的 Composite 路径），真正计算的是 `native_layer_norm`。所以找谁在花时间，要按 **Self** 排序：这张表里是 `addmm`（79.54%）和 `gelu`（16.21%）。total 会把同一段时间在父、子两行各算一次，几行 total 不能相加；Self 可以，全部加起来就是最后一行的 `Self CPU time total`。

#### 3.2 有 GPU 时多出来的列

加上 `ProfilerActivity.CUDA` 之后，表里多出 `Self CUDA` 和 `CUDA total`，还会出现 `cudaLaunchKernel` 这样的 CUDA API 行：

- **`Self CPU`**：这个算子在 CPU 上花的时间，也就是分发和提交，不含 GPU 执行；
- **`Self CUDA`**：由这个算子自己提交的 Kernel 在 GPU 上执行的时间。所以 `aten::layer_norm` 的 `Self CUDA` 是 0，Kernel 记在 `aten::native_layer_norm` 名下；
- **`cudaLaunchKernel` 的 `# of Calls`**：提交了多少个 Kernel；
- **`cudaStreamSynchronize`**：CPU 停下来等 GPU 的时间。

归类要用三个数：录制区间的墙钟时间 $$W$$、`Self CPU time total`（记作 $$C$$）、`Self CUDA time total`（记作 $$G$$）。

| $$G / W$$ | $$C / W$$ | 说明什么 | 接着看 |
|---|---|---|---|
| 接近 1 | 任意 | GPU 一直在忙，瓶颈在 GPU 侧 | 按 `Self CUDA` 排序，看是矩阵乘还是逐元素算子 |
| 明显小于 1 | 接近 1 | CPU 一直在执行算子，GPU 在等 | CPU 在忙什么：`cudaLaunchKernel` 次数多、每个 Kernel 只有几微秒，就是提交比执行慢 |
| 明显小于 1 | 也明显小于 1 | 时间花在没有被记录的地方 | 看时间线：Python 代码、等同步，还是等数据 |

Table: 用墙钟、CPU 合计、GPU 合计三个数判断瓶颈在哪一侧

`# of Calls` 很大、平均 `Self CUDA` 只有几微秒的算子，是融合的候选。

> [!NOTE] C 里混进了等待时间
> 如果某个算子内部触发了同步，它等 GPU 的时间也会记进 CPU 时间，让 $$C$$ 看起来很大。`cudaStreamSynchronize` 那一行的时间要先减掉。

### 4. 时间线怎么读

导出的 trace 用 Chrome 的 `chrome://tracing` 或 Perfetto 打开，能看到两条（或更多）泳道：

![CPU 密集、GPU 稀疏的时间线（示意）](/img/in-post/pytorch-performance-optimization-and-debugging-trace-timeline.svg)

看一眼时间线的**形态**，比读任何数字都更快地判断瓶颈类型。上图里 CPU 泳道一段接一段，GPU 泳道隔很久才有一小段：GPU 在等 CPU 提交。各种形态对应哪一类，见 §8 的决策树。

### 5. 编译后的 Kernel 名字

模型开了 `torch.compile`，GPU 泳道和 `key_averages()` 的表里出现的不再是 `aten::add_` 这类算子，而是 Inductor 生成的 Triton Kernel。它们的名字由 `torch/_inductor/codegen/triton.py` 的 `TritonScheduling.define_kernel` 拼成：

```text title="Inductor 生成的 Triton Kernel 的命名"
triton_<类别的前三个字母>_fused_<算子名…>_<序号>
```

[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)里 `add` + `relu` 融成的 Kernel 就是 `triton_poi_fused_add_relu_0`。**类别**取自 Kernel 源码上的装饰器 `@triton_heuristics.<类别>`（`wrapper_benchmark.py` 的 `get_kernel_category_by_source_code`），截前三个字母，所以前缀直接说明这个 Kernel 是哪种融合：

| 前缀 | 类别 | 这个 Kernel 做什么 |
|---|---|---|
| `triton_poi_` | pointwise | 逐元素：每个输出元素独立算出，相邻的逐元素算子融在一起 |
| `triton_red_` | reduction | 规约：沿一维求和、求最大值等，规约维度按块循环着读；前面的逐元素算子作为规约的输入被吸收进来 |
| `triton_per_` | persistent_reduction | 也是规约，但规约维度短，整行一次装进一个 block，不循环。是否这样生成看 `choices.py` 的 `should_use_persistent_reduction`：规约在最内维时，长度不超过 1024 |
| `triton_tem_` | template | `max-autotune` 下用 Triton 模板生成的矩阵乘等，后面的逐元素算子作为收尾计算融进去 |
| `triton_for_` | foreach | 一批张量做同一种运算（例如编译后的优化器里的 `_foreach_*` 算子）合成一个 Kernel |
| `triton_spl_` | split_scan | 沿较长的一维做前缀累积（如 `cumsum`），分块计算再接起来 |

Table: Triton Kernel 名字的前缀与融合类别（PyTorch v2.16.0）

读 trace 时，一串 `triton_poi_` 之间夹着一个 `aten::` 或自定义算子，往往说明那里断开了融合（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）。

> [!NOTE] 名字的其余部分
> - **`fused_` 后面的算子名**默认取分解之前的 ATen 算子名（配置项 `triton.descriptive_names`，默认 `"original_aten"`），去重后**按字母序**排列，不是执行顺序。算子名本身以下划线开头时（如 `_softmax`），名字里会出现两个连续的下划线；
> - **序号**是这个 Kernel 在所属编译产物里的定义顺序，不是全局编号，两张图里各有一个 `_0`；
> - 这些名字只覆盖 Inductor 生成的 Kernel。交给厂商库的矩阵乘（`extern_kernels.mm`）在 GPU 泳道上是 cuBLAS 自己的 Kernel 名；Inductor 当作外部调用的算子（没有 lowering 的 ATen 算子、自定义算子）照常显示成 `aten::…` 或 `<命名空间>::…` 的算子事件，下面挂着它自己的 Kernel；
> - profiler 打开时，Inductor 在 launch 每个 Triton Kernel 的地方用 `_RecordFunctionFast` 记一条同名的 CPU 事件（`runtime/triton_heuristics.py`），所以 CPU 泳道和 GPU 泳道上能按名字对上。

### 6. Nsight Systems：系统级时间线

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

### 7. Nsight Compute：单个 Kernel 的内部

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

这是最深的一层，只在已经确认某个 Kernel 是瓶颈、且要动手写或改 Kernel（[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)）时才需要。理解它的指标需要第六章的性能模型。

> [!NOTE] Java 经验参照：系统级追踪与硬件计数器
> Nsight Systems 的位置相当于在 JVM 之外用 `perf` 或操作系统级追踪看整个进程：所有线程、系统调用和设备活动，不限于框架自己记录的事件。Nsight Compute 在 Java 的常用工具里没有直接对应物，最接近的是用 `perf stat` 看一个热点函数的硬件计数器（cache miss、IPC）——两者回答的都是"这一小段代码在硬件上为什么慢"。

### 8. 从形态到归类

把前面几节合起来，定位瓶颈是一棵决策树：先看 GPU 泳道的形态，再看是谁在占时间，最后落到六类之一：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：定位瓶颈的决策树：先看 GPU 泳道形态，再看谁占时间，落到六类瓶颈之一
flowchart TB
    tl["采集时间线：torch.profiler / nsys"] --> q1{"GPU 泳道的形态？"}
    q1 -->|"稀疏，大段空闲"| q2{"CPU 在忙什么？"}
    q1 -->|"与 CPU 泳道交替空洞<br/>cudaStreamSynchronize 多"| sync["<b>Sync-bound</b><br/>第七章"]
    q1 -->|"密集，Kernel 首尾相接"| q3{"CUDA 时间被谁占？"}
    q2 -->|"cudaLaunchKernel 占大头<br/>Kernel 多，平均几微秒"| launch["<b>Launch-bound</b><br/>第五章"]
    q2 -->|"Python 函数 / 框架逻辑"| py["<b>Python-bound</b><br/>第五章"]
    q2 -->|"停在 DataLoader.__next__"| data["<b>Data-bound</b><br/>第七章 §8"]
    q3 -->|"add / layer_norm<br/>softmax 等逐元素与归约"| mem["<b>Memory-bound</b><br/>第六章"]
    q3 -->|"mm / bmm / conv"| comp["<b>Compute-bound</b><br/>第六章"]
    launch --> launch_rx["<b>处方</b><br/>• 增大 batch<br/>• 融合<br/>• fused 优化器<br/>• CUDA Graphs"]
    py --> py_rx["<b>处方</b><br/>• 向量化<br/>• compile<br/>• 预处理移出循环"]
    data --> data_rx["<b>处方</b><br/>• num_workers<br/>• 离线预处理<br/>• prefetch"]
    sync --> sync_rx["<b>处方</b><br/>• 批量 .item()<br/>• pinned + non_blocking<br/>• 固定 shape"]
    mem --> mem_rx["<b>处方</b><br/>• 融合 / SDPA<br/>• bf16<br/>• 数据布局"]
    comp --> comp_rx["<b>处方</b><br/>• Tensor Core<br/>• bf16 / TF32<br/>• 减少计算量"]
    classDef cpu fill:#fde9d9,stroke:#c0392b;
    classDef gpu fill:#e8f5e9,stroke:#1e8449;
    classDef mid fill:#fff4d6,stroke:#b9770e;
    classDef rx fill:#f4f4f4,stroke:#888;
    class launch,py,data cpu;
    class mem,comp gpu;
    class sync mid;
    class launch_rx,py_rx,data_rx,sync_rx,mem_rx,comp_rx rx;
```

矩阵乘也可能受带宽限制：低精度下、输出很大而中间维很小时就会这样，第六章 §9 的 `q @ k` 就是一例。分不清时用 §7 的 ncu 看 DRAM 和 SM 哪个先到顶。

**用到案例上。** 第三章 §7 算出基线的临界提交成本是 5.7 µs。录 3 步，读两个数就能判断：

1. $$C$$ ÷ `cudaLaunchKernel` 的次数，得到平均每次提交用多少 CPU 时间，和 5.7 µs 比；
2. $$G / W$$ 是不是明显小于 1。

两条都成立，就是 launch-bound，从第五章开始改；如果平均提交成本低于 5.7 µs、GPU 泳道已经密集，就直接跳到第六章。

## 五、时间维度（1）：CPU 侧——Python-bound 与 Launch-bound

CPU 侧的两类瓶颈有同一个症状——**GPU 在等 CPU**——但原因不同：Python-bound 是 CPU 在做与 Kernel 提交无关的事；Launch-bound 是 CPU 在提交 Kernel，但每个 Kernel 太小，提交的固定成本超过了 GPU 执行它的时间。

### 1. 每个算子在 CPU 上的固定成本

一次 `torch.add(x, y)` 在 CPU 上要经过 Python Binding 解析参数、Dispatcher 合并 DispatchKeySet 并查表、Autograd 包装记录反向节点、TensorIterator 构造、申请输出的显存，最后 `cudaLaunchKernel`（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)）。这一串与 Tensor 大小无关，通常是**几微秒到几十微秒**，随 CPU、PyTorch 版本、要不要记录反向而变。

GPU 侧，对 `[128, 64]` 的 fp32 Tensor 做一次 `add`，要搬 3 × 8192 × 4 B ≈ 98 KB 数据，按 2 TB/s 算只要 0.05 µs；Kernel 实际要几微秒，几乎全是启动和结束的开销。CPU 提交它的时间比执行它还长，GPU 大部分时间空转，等下一个 Kernel 到达。

![Launch-bound 的提交成本与 GPU 空档（示意）](/img/in-post/pytorch-performance-optimization-and-debugging-launch-bound.svg)

图里每次提交按 20 µs 左右画，并把 Kernel 起点简化为对应提交调用结束的时刻。CPU 提交共 65 µs，最后的 `mm` 再执行 8 µs，端到端为 73 µs；GPU 忙碌 4 + 3 + 8 = 15 µs，利用率约 21%。

**只要单个 Kernel 的 GPU 时间低于 CPU 提交它的时间，就是 launch-bound**。所以先要知道自己机器上提交一次要多久。让同一个 `add` 的元素数从 1 涨到一千多万，量两个时间：

```python title="量一次提交的固定成本"
import time

torch.set_num_threads(1)
sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
print("元素数  提交一次(µs)  到算完(µs)")
for size in [1, 256, 65536, 1048576, 16777216]:
    a, b, out = (torch.ones(size, device=device) for _ in range(3))
    for _ in range(20):
        torch.add(a, b, out=out)                 # 预热
    sync()
    n = 500 if size < 1_000_000 else 20
    t0 = time.perf_counter()
    for _ in range(n):
        torch.add(a, b, out=out)
    t1 = time.perf_counter()                     # 只是提交完
    sync()
    t2 = time.perf_counter()                     # 全部算完
    print(size, round((t1 - t0) / n * 1e6, 1), round((t2 - t0) / n * 1e6, 1))
```

**说明**：

- 「提交一次」这一列在 GPU 上应当基本不随元素数变化，它就是固定成本；
- 「到算完」这一列在元素少时也是一条水平线，元素多到搬数据的时间超过固定成本之后才开始上升。拐点告诉你：Tensor 至少要多大，GPU 才不用等 CPU；
- 没有 GPU 时在 CPU 上也能跑，两列相同，前面几行的水平段就是 CPU 路径的固定成本；
- 这里没有记录反向，真实训练里的每次提交会更贵一些。

> [!NOTE] Java 经验参照：逐条调用与批量
> Launch-bound 与逐条执行 JDBC `insert`、细粒度 RPC 是同一种形态：每次调用的固定开销远大于它携带的工作量。处方也同构——`addBatch()` 加 `executeBatch()` 对应增大 batch 与算子融合，让一次调用带更多工作。不同的是这里的调用方不阻塞：提交是异步的，CPU 不等 GPU，症状是 GPU 空闲，而不是调用方卡住。

### 2. 小 Kernel 从哪来

- **小 batch / 小 shape**：每个算子处理的数据少；推理 batch=1 几乎必然 launch-bound；
- **逐元素算子链**：LayerNorm → 残差加 → GeLU → Dropout → cast，每个一到几个 Kernel；
- **优化器更新**：每个参数 Tensor 一组 Kernel；逐个更新时每个参数约 8 次运算，案例里 144 个参数 Tensor 就是 1152 次 launch；
- **Python 循环中的 Tensor 操作**：`for i in range(seq_len)`，每次迭代 launch 几个 Kernel；
- **autocast 的类型转换**：每次进出低精度区域插入 cast Kernel。

### 3. Python-bound：不在提交上的 CPU 时间

Launch-bound 的 CPU 至少在提交 Kernel。Python-bound 的 CPU 在做别的：

- **Python 解释**：纯 Python 的循环、条件、字典操作、对象构造；
- **框架逻辑**：`nn.Module` 的 `__call__` 钩子、参数遍历、shape 检查；
- **数据预处理在主进程**：tokenize、augmentation、collate 在训练循环里同步执行；
- **日志与监控**：每步 `.item()`、格式化字符串、写 TensorBoard。

Profiler 里的信号是：CPU 泳道密集，但顶部的耗时项不是 `aten::*` 算子，而是 Python 函数。`with_stack=True` 能看到具体是哪行代码。

> [!NOTE] Java 经验参照：时间不在业务计算上
> Java 服务里相似的情形是 profile 的热点落在反射、序列化、日志格式化上，而不是业务计算本身。差别在后果：那里只是这个线程变慢；这里主线程负责向 GPU 提交 Kernel，GPU 在等它的时候，它在别的事情上每多花 1 ms，GPU 就多空 1 ms。

### 4. 处方的顺序

六个处方，按这个顺序试：

| 顺序 | 处方 | 为什么排在这里 |
|---:|---|---|
| 1 | 增大 batch（§5） | 先做，否则 GPU 本来就在等，后面的效果测不出来 |
| 2 | 融合：`torch.compile`（§6） | 一行改动、收益大，代价是编译时间和对 shape 的约束 |
| 3 | fused 优化器（§7） | 一行改动，不改变计算 |
| 4 | 向量化（§8） | 需要改代码结构 |
| 5 | CUDA Graphs（§9） | 约束最多，前几条做完后还不够再用 |
| 任何时候 | 把非计算工作移出循环（§10） | 对付的是 Python-bound，和上面几条互不影响 |

Table: CPU 侧六个处方的先后

### 5. 处方一：增大 batch，让 Kernel 变大

Launch-bound 的本质是 Kernel 的 GPU 时间低于 CPU 提交时间。最直接的解法是让每个 Kernel 处理更多数据。以 `[8, 128, 512]` 的 fp32 Tensor 为例，两个同形状的输入相加要搬 6.3 MB，按 2 TB/s 算约 3 µs；batch 从 8 到 64，搬的数据是 8 倍，约 25 µs。设提交一次要 20 µs，GPU 就不再空转。`relu` 少读一个输入，从约 2 µs 变成 17 µs。

![增大 batch 后 GPU 成为长边（示意）](/img/in-post/pytorch-performance-optimization-and-debugging-larger-batch.svg)

图中 `add` 从 20 µs 执行到 45 µs，`relu` 已在 40 µs 提交，等 `add` 结束后执行到 62 µs。被隐藏的是后续提交，不是最初的启动成本。

这一步不减少 Kernel 数量，只是让 GPU 时间线变长直到超过 CPU 时间线。前提是显存允许（第八章）。推理场景 batch 由请求决定，对应的手段是**动态 batching**——把时间窗口内到达的多个请求合并成一个 batch 执行。

它也是最应该先做的一步：batch 太小时，后面所有 GPU 侧优化的效果都测不出来，因为 GPU 本来就在等。

### 6. 处方二：融合，减少 Kernel 数量

[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)讨论的算子融合在这里的价值是 CPU 侧的：N 个逐元素 Kernel 融合成 1 个，提交成本从 N 次变成 1 次。

```python title="torch.compile 融合逐元素 Kernel 链"
compiled_model = torch.compile(model)      # Inductor 把 LayerNorm → 残差 → GeLU → cast 链融合
```

对案例的 bf16 版本，夹在矩阵乘之间的算子全部融合时，一步的提交次数从 847 降到 363（推算，第六章 §9）。融合同时也是 GPU 侧 memory-bound 的处方（第六章 §3），所以它在两侧都有收益——这是 `torch.compile` 对小模型也常常有效的原因，即使小模型的 GPU 侧根本不是瓶颈。

### 7. 处方三：fused 优化器，合并参数更新

优化器是 launch-bound 的高发区，且常被忽略。朴素的 AdamW 实现对每个参数 Tensor 要做 8 次逐元素运算，案例里：

```text title="朴素 Adam 的 launch 次数"
144 个参数 Tensor × 8 次运算 = 1152 次 launch，每次只处理一个参数 Tensor（最小的只有 512 个元素）
```

PyTorch 提供两级合并：

```python title="foreach 与 fused 两级合并"
torch.optim.AdamW(params, foreach=True)    # 默认：把同一操作对所有参数的调用合并成一次多 Tensor Kernel
torch.optim.AdamW(params, fused=True)      # 更进一步：整个 Adam 更新一个 Kernel；要求浮点参数，CUDA、CPU、MPS 等设备都支持
```

`foreach` 每种运算只调用一次，内部遍历所有参数；`fused` 把 8 种运算也合到一起。参数 Tensor 越多、越小，省得越多。

### 8. 处方四：向量化，消除 Python 循环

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

### 9. 处方五：CUDA Graphs，消除提交本身

前四条处方减少 Kernel 数量或增大 Kernel。CUDA Graphs 走另一条路：**不减少 Kernel，但让提交它们几乎免费**。

原理是把一段固定的 Kernel 序列（含参数、依赖关系）录制成一张图，之后每次只需一次 `cudaGraphLaunch` 就能整体重放，CPU 侧成本从"每个 Kernel 提交一次"降到"每张图提交一次"。GPU 侧也受益：图内 Kernel 之间的调度间隙更小。

```python title='mode="reduce-overhead"：CUDA Graphs'
compiled_model = torch.compile(model, mode="reduce-overhead")     # Inductor 自动录制并重放
```

手动用 `torch.cuda.CUDAGraph` 也可以，但需要自己处理静态输入 buffer 和 warmup。

限制来自"录制"这个前提：图内的 shape、控制流、内存地址都必须固定。动态 shape 会触发重新录制；图内不能有 CPU 同步（第七章）；每张图占用一份固定的显存池。它最适合**推理**——shape 固定、无反向、launch 占比高——是 LLM 推理引擎的标配。

### 10. 处方六：把非计算工作移出训练循环

Python-bound 的处方与 launch 无关，是把 CPU 在做的"别的事"挪走：

| 工作 | 移出热路径的做法 |
|---|---|
| 数据预处理 | 交给 DataLoader 的 worker 进程（第七章 §8），主进程只负责取现成的 batch |
| 日志与监控 | 每 N 步一次；`.item()` 批量取回（第七章 §3）；TensorBoard 写入放到后台线程 |
| 框架开销 | 推理用 `torch.inference_mode()` 而非 `no_grad()`，跳过更多 Autograd 簿记；<br/>`torch.compile` 消掉 `nn.Module` 的 `__call__` 钩子、参数遍历、shape 检查 |
| Python 对象 | 避免在循环里构造 Tensor、dict、字符串；预先分配、复用 |

Table: Python-bound 的处方：把非计算工作挪走

训练循环的每次迭代里，除了 `model(x)`、`loss.backward()`、`optimizer.step()` 之外的每一行代码，都要确认它是否必须在这里、每步都做。

### 11. 何时停止

当 Profiler 显示 GPU 利用率超过 90%、`cudaLaunchKernel` 占 CPU 时间不到 10%，CPU 侧不再是瓶颈。此时继续融合、继续减 launch 已无收益，瓶颈转移到 GPU 侧——进入下一章。

### 12. 用到案例上：合并优化器，再增大 batch

基线的瓶颈在 CPU 侧：一步提交 1638 次，GPU 的下界只有 9.38 ms，平均每次提交超过 5.7 µs，GPU 就要等。1638 次里有 1152 次来自优化器，先改它，再加 batch。

**修改一（1）：换成 fused 优化器。**

```python title="修改一（1）：fused 优化器"
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
```

- 提交次数：1152 次变成 1 次，整步从 1638 降到 487；
- GPU 侧也受益：逐个运算时每个参数前后要读写 21 遍（8 次运算各自读、写），共 3.18 GB；合并后读参数、梯度、`m`、`v`，写回参数、`m`、`v`，只有 7 遍，1.06 GB。下界从 9.38 ms 降到 8.32 ms；
- 临界提交成本：8.32 ms ÷ 487 ≈ 17 µs。每次提交要慢到 17 µs 才会拖住 GPU，是否还是 launch-bound 就要看自己机器上量出来的数了。

**修改一（2）：batch 从 1 加到 32。**

- 每个 Kernel 处理的数据是 32 倍，矩阵乘的运算量从 0.135 TFLOP 变成 4.33 TFLOP，下界 222 ms；其余算子 29.4 ms；整步 251.5 ms；
- 提交次数几乎不变，535 次。多出来的 48 次是 batch 大于 1 之后，`reshape` 要真的拷贝一次数据；
- 临界提交成本：251.5 ms ÷ 535 ≈ 470 µs，远高于任何正常的提交成本。CPU 侧不再是瓶颈；
- 每个样本的下界从 8.32 ms 变成 7.86 ms，只少了一点。增大 batch 省的不是 GPU 的计算，而是 GPU 的**等待**：基线里等得越久，这一步的吞吐涨得越多；
- 代价是显存：推算的峰值从 0.77 GB 涨到 10.33 GB（第八章 §7 讲怎么看）。

**怎样判断生效**：重录一次 Profiler，看 `cudaLaunchKernel` 的次数有没有降到 500 左右，$$G / W$$ 有没有接近 1。没有的话，说明 CPU 侧还有别的东西，回到第四章 §8。

**顺序上的一个例外**：§4 说先加 batch，这里先换了优化器。原因是优化器的提交次数不随 batch 变化，占了七成，又只要改一行。

## 六、时间维度（2）：GPU 侧——Memory-bound 与 Compute-bound

GPU 已经满负荷，问题变成：它在忙什么？第三章 §6 说过，一个 Kernel 只做两件事——搬数据、做算术，时间下界是两项中较长的那一项。哪一项更大，Kernel 就受哪一项限制，这就是 memory-bound 与 compute-bound 的定义。

### 1. Arithmetic Intensity 与 Roofline

判断是哪一项更大，不必每次都算出两个时间。把运算量和数据量相除，定义为 **Arithmetic Intensity**（算术强度）：

$$
\text{AI} = \frac{\text{运算量（FLOP）}}{\text{数据量（Byte）}}
$$

硬件也有一个对应的比值：峰值算力 ÷ 显存带宽，称为 **ridge point**。它的意思是：每搬 1 个字节，要做多少次运算，才能让算术单元和显存同时跑满。A100 的两个 ridge point：

| 精度 | 峰值算力 ÷ 带宽 | ridge point |
|---|---|---:|
| fp32 | 19.5e12 ÷ 2e12 | ≈ 10 FLOP/Byte |
| bf16（Tensor Core） | 312e12 ÷ 2e12 | ≈ 156 FLOP/Byte |

Table: A100 的 ridge point

Kernel 的 AI 低于 ridge point → memory-bound，能达到的算力 = AI × 带宽；高于 → compute-bound，能达到的算力 = 峰值。画成图就是 Roofline：横轴 AI，纵轴可达算力，一条斜线接一条水平线。

![A100 的两条 Roofline 与典型算子的理论上界](/img/in-post/pytorch-performance-optimization-and-debugging-roofline.svg)

图上各点表示理想的带宽 / 算力上界，不是实测性能。拿两个点从头算一遍：

- **`add`**（两个 N 元 fp32 输入）：每个元素做 1 次加法，读 8 字节、写 4 字节，AI = 1 ÷ 12 ≈ 0.083。0.083 < 10，在斜线上，可达算力 = 0.083 × 2 TB/s ≈ 0.17 TFLOP/s，是 fp32 峰值的 0.9%。
- **4096³ 的 bf16 矩阵乘**：137 GFLOP ÷ 101 MB ≈ 1365。1365 > 156，在水平线上，可达算力就是峰值 312 TFLOP/s。

逐元素算子都挤在斜线最左下角，唯一的出路是沿斜线向右（减少访存、提高 AI）；大矩阵乘落在水平线上，只能靠抬高水平线（Tensor Core）或减少运算量。

### 2. 把 mm、add、relu 三个算子归类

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

归约类算子（`sum`、`softmax`、`layer_norm`）介于两者之间，更接近 memory-bound：每个元素读一次，做常数次运算。

> [!NOTE] Java 经验参照：访存受限与计算受限
> CPU 程序里也有这两类：遍历链表比遍历数组慢，时间花在 cache miss 上而不在指令上；热点是密集算术、IPC 高的循环才是计算受限。边界不同：CPU 上的 cache miss 多半能靠改善局部性（数组代替链表、顺序访问）消掉；GPU 上的逐元素 Kernel 已经是顺序访问，照样受显存带宽限制，能做的只有少搬字节——融合掉中间结果，或者降低精度。

### 3. 处方一：融合，减少访存

融合有两种：编译器自动做的，和要人换算子的。

#### 3.1 编译器做的融合

对 memory-bound 算子，融合的收益是精确可算的。对 `N` 个元素的 `add` + `relu`：

| `add` 的两个输入 | 分开执行 | 融合执行 |
|---|---|---|
| 都是 N 个元素 | add 读 2N、写 N；relu 读 N、写 N：共 5N | 读 2N、写 N：共 3N |
| 一个是广播的 `bias` | add 读约 N、写 N；relu 读 N、写 N：共约 4N | 读约 N、写 N：共约 2N |

Table: 分开执行与融合执行的访存次数

时间几乎按访存量线性下降。哪些算子能自动融合、在哪里断开，见[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)。

#### 3.2 算法级融合

有些融合编译器发现不了，需要人知道存在专门的融合算子：

- `F.scaled_dot_product_attention`：不写出 attention score 矩阵；
- 融合的 LayerNorm / RMSNorm：归约与归一化一个 Kernel；
- 融合的优化器（`fused=True`）：所有参数的 Adam 更新一个 Kernel。

它们改变的是算法的访存方式，不只是消掉中间结果，所以收益常常比编译器的融合大。以 attention 为例，案例的 batch=32、bf16 autocast 下，一层的 `att` 有 `32 × 8 × 512 × 512 ≈ 6711 万`个数，bf16 是 134.2 MB，fp32 是 268.4 MB。手写的 attention 每一步都要把它读一遍、写一遍：

![手写 attention 六个 Kernel 与 SDPA 一个 Kernel 的读写量（batch=32、bf16 autocast，一层前向，推算）](/img/in-post/pytorch-performance-optimization-and-debugging-attention-bytes.svg)

**说明**：

- 橙色是 bf16 的 `att`，红色是 fp32 的 `att`：autocast 让 `softmax` 在 fp32 下算（§4），前后各多一次类型转换；
- 六个 Kernel 里只有两个矩阵乘在做正事，它们的算术时间合计 0.055 ms；整串的访存时间是 0.97 ms，约 18 倍；
- 连两个矩阵乘本身都是 memory-bound：`q @ k` 每个输出只做 2 × 64 次运算，写出 2 字节，AI 约 51，低于 156；
- FlashAttention 把 `att` 分成小块，在芯片内的存储里算完 softmax 立刻乘上 `v`，不写回显存。它只读 `q`、`k`、`v`，写 `y`，共 67.1 MB，下界由算术决定：0.055 ms。

### 4. 处方二：低精度，同时提升算力上限和降低数据量

对照 Roofline，降低精度同时移动两条线：

- **Compute-bound 的矩阵乘**：Tensor Core 的 bf16 算力是 fp32 的 16 倍，水平线上移；
- **Memory-bound 的逐元素**：bf16 数据量减半，时间大致减半；
- **Launch-bound**：没有作用，Kernel 数量不变；autocast 插入的 cast Kernel 反而增加提交次数。

所以低精度对 launch-bound 的小模型几乎无效甚至变慢。**先解决第五章的问题，再上低精度**。

可选的格式有四种：

| 格式 | 指数位 | 尾数位 | 范围 | 精度 | 用途 |
|---|---:|---:|---|---|---|
| FP32 | 8 | 23 | ~1e±38 | ~7 位十进制 | 基线；主参数、优化器状态、归约 |
| TF32 | 8 | 10 | 与 FP32 相同 | ~3 位 | 只在矩阵乘内部使用：输入输出仍是 fp32 Tensor |
| FP16 | 5 | 10 | ±65504，最小正规数 6.1e-5 | ~3 位 | 需 GradScaler 防下溢 |
| BF16 | 8 | 7 | 与 FP32 相同 | ~2 位 | 大模型训练默认 |

Table: FP32、TF32、FP16、BF16 四种精度格式

`torch.set_float32_matmul_precision("high")` 允许 fp32 的矩阵乘走 TF32，不用改别的代码。FP16 与 BF16 用 `autocast` 打开，怎样写、为什么 fp16 需要 `GradScaler`，见[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)。这里只看它对性能的影响：autocast 不是把所有 Tensor 变成 bf16，而是按算子分类。

| autocast 的处理 | 算子 | 为什么 |
|---|---|---|
| 转到低精度 | matmul、conv、linear、bmm、SDPA | 多为 compute-bound，受益最大，对精度最不敏感 |
| 保持 fp32 | softmax、log_softmax、layer_norm、loss、sum、exp、pow | 涉及大范围或累加 |
| 跟随输入 | add、mul、relu、gelu 等逐元素算子 | 输入是什么就算什么 |

Table: autocast 对三类算子的处理

相邻两个算子属于不同类别时，中间就要插一个精度转换 Kernel，Profiler 里显示为 `aten::to` / `aten::_to_copy`。它们是逐元素的 memory-bound 算子，`torch.compile` 可以把它们融合进相邻算子。

> [!NOTE] Java 经验参照：把 double 换成 float
> Java 服务里把 `double` 换成 `float` 通常只为省内存，标量运算的速度差别不大，所以很少有人为了快去降精度。GPU 上情况不同，原因在上面的 Roofline：矩阵乘走 Tensor Core 时 bf16 的峰值算力是 fp32 的 16 倍，逐元素算子要搬的数据量减半，降精度直接换成时间和显存。所以 PyTorch 的基线已经是 fp32，训练还要继续降到 bf16。

### 5. 低精度的代价：数值稳定性

低精度放大了三类数值问题，它们在 fp32 下往往被掩盖：

| 问题 | 什么时候出现 | 怎样避免 |
|---|---|---|
| 溢出 | fp16 超过 65504 变成 inf，例如没缩放的 attention score、手写的 `exp(x)` | 用 PyTorch 的 `softmax`（内部先减最大值），不要手写 `exp(x) / exp(x).sum()` |
| 小更新丢失 | bf16 只有 8 位有效位，`x + delta` 在 `delta` 小于约 `x / 256` 时可能就等于 `x` | 主参数和优化器状态保持 fp32 |
| 累加误差 | 用 bf16 的累加器对很多数求和 | 归约放在 fp32 里；PyTorch 的 CUDA 归约 Kernel 内部已经用 fp32 累加 |

Table: 低精度放大的三类数值问题

几个规则：

- 用 `F.cross_entropy(logits)` 而不是 `log(softmax(logits))`，loss 的计算保持 fp32；
- 对比 bf16 与 fp32 的 loss 曲线，而不只是单步输出；
- 出现 NaN 时用 `torch.autograd.detect_anomaly()` 找到反向里第一个产生 NaN 的算子。

> [!NOTE] Java 经验参照：同样的浮点陷阱，更少的有效位
> `0.1 + 0.2 != 0.3`、大数吃小数、累加误差在这里都还在，只是有效位少得多：`double` 有 53 位二进制有效位，`float` 有 24 位，bf16 只有 8 位。`float` 要到 2 的 24 次方（约 1677 万）以上，加 1 才没有效果；bf16 到 256 就是这样。上面的规则——loss 与归约用 fp32、主参数和优化器状态用 fp32——对付的就是这些陷阱。

这也解释了第三章 §4 的容差依据：bf16 有效精度约 2～3 位十进制，实现之间的差异在 `1e-2` 量级是正常的，`1e-5` 的容差对 bf16 没有意义。

不该用低精度的情形：模型很小、launch-bound（没有收益，有 cast 开销）；数值敏感的任务；还没有 fp32 基线和正确性测试。

### 6. 处方三：数据布局

[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)讲过 stride 和连续性。对 memory-bound 的 Kernel，访存模式直接决定实际带宽：warp 内相邻线程访问相邻地址才能合并成整扇区，跨 stride 的访问浪费带宽。但"非连续就慢"是一个常见的误解——TensorIterator 会**按物理布局重排遍历顺序**（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)），一个转置 view 单独参与运算时，输出会按同样的 stride 分配，遍历仍然沿着内存连续方向走，速度与连续情形相当。真正吃亏的是**多个输入布局互相打架**的情形：

```python title="单输入转置不慢，多输入布局打架才慢"
x = torch.randn(4096, 4096, device="cuda")
y = x.t()                    # view，非连续
z = y + 1                    # 单输入：TensorIterator 沿 y 的物理布局遍历，输出也按该布局分配，不慢
w = y + x                    # 两个输入的连续方向正交：无论按谁的顺序走，另一个都跨 stride，浪费带宽
w = y.contiguous() + x       # 先复制一次（一读一写），之后逐元素按同一布局跑满带宽
```

哪种更快取决于后续用几次：只用一次时让 TensorIterator 直接遍历，之后还要与连续 Tensor 反复运算时先 `contiguous()`。`channels_last` 内存格式对卷积网络的加速也是同一原理——让 cuDNN 的访存模式与数据布局匹配。

### 7. Occupancy：为什么达不到 Roofline

GPU 里负责计算的单元叫 SM，一次以 **warp**（32 个线程一组）为单位执行指令（[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)有完整介绍）。一个 warp 等数据时，SM 切换到另一个 warp 继续算，靠大量并发的线程隐藏访存延迟。能同时驻留多少 warp 称为 **Occupancy**，受每个线程的寄存器数、每个 Block 的共享内存、Block 大小限制。

Occupancy 低的 Kernel 即使 AI 合适也达不到 Roofline，因为访存延迟暴露出来了。这是第四章 §7 Nsight Compute 里 "Achieved Occupancy" 指标的意义。它只在自己写 Kernel 时（[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)）需要直接关心；用 PyTorch 原生算子和 Inductor 生成的 Kernel 时，这一层通常已经处理好。

### 8. 何时停止

当矩阵乘 Kernel 的 Tensor Core 利用率接近峰值、逐元素算子已融合到不能再融合、Nsight Compute 显示主要 Kernel 的 DRAM 或 SM Throughput 接近 100%——GPU 侧到了硬件上限。剩下的路只有减少计算量本身（模型结构、序列长度、稀疏化），或增加硬件（[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)）。

### 9. 用到案例上：bf16、torch.compile、SDPA

修改一之后，batch=32、fp32，下界 251.5 ms，其中矩阵乘 222 ms，占 88%：compute-bound。

**修改二：bf16 autocast。**

```python title="修改二：bf16 autocast"
def step(model, x):
    with torch.autocast(device, dtype=torch.bfloat16):
        y = model(x)
    loss = y.float().pow(2).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss
```

| 项 | fp32 | bf16 autocast | 原因 |
|---|---:|---:|---|
| 矩阵乘 | 222.0 ms | 17.9 ms | 算力是 16 倍，本该是 13.9 ms；两次 attention 矩阵乘变成受带宽限制，多出 4 ms |
| 其余算子 | 29.4 ms | 32.8 ms | 逐元素的数据减半，但多了 312 次类型转换，占 11.7 ms |
| 合计 | 251.5 ms | 50.7 ms | |
| 提交次数 | 535 | 847 | 多出来的都是类型转换 |

Table: 修改二前后的下界（推算）

瓶颈换了位置：矩阵乘只剩 35%，其余算子占了 65%。这时整步是 **memory-bound**，继续提高矩阵乘的速度意义不大。

**怎样判断生效**：`aten::mm`、`aten::bmm`、`aten::addmm` 的 `Self CUDA` 应当大幅下降，表里新出现 `aten::_to_copy`；20 步的 loss 与 fp32 参考的相对差在事先定好的容差内。

**修改三：`torch.compile`。**

```python title="修改三：torch.compile"
model = torch.compile(model)
```

夹在两次矩阵乘之间的算子——类型转换、除法、softmax、加法、LayerNorm、GeLU——可以融合。假设它们**全部**融成一个 Kernel，只读外部的输入、只写后面还要用的结果：

- 其余算子的访存从 65.6 GB 降到 29.7 GB，下界从 32.8 ms 降到 14.9 ms；
- 矩阵乘交给 cuBLAS，不变，17.9 ms；
- 整步的下界是 32.8 ms，提交次数 363。

这是融合能达到的极限，实际的 Inductor 不会全部融成（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)讲了哪些能融、哪些不能），会落在 32.8 ms 与 50.7 ms 对应的位置之间。代价是第一次调用的冷编译，以及输入 shape 变化时的重编译。训练时 shape 固定，可以接受。

**怎样判断生效**：`aten::_to_copy` 应当基本消失，GPU 泳道上出现 `triton_` 开头的 Kernel，`cudaLaunchKernel` 次数下降；冷编译时间单独记录，不混进 step 时间。

**修改四：换成 `scaled_dot_product_attention`。**

```python title="修改四：Block.attention 换成 SDPA"
def attention(self, x):
    B, T, D = x.shape
    q, k, v = self.qkv(x).split(D, dim=-1)
    q = q.view(B, T, self.heads, -1).transpose(1, 2)
    k = k.view(B, T, self.heads, -1).transpose(1, 2)
    v = v.view(B, T, self.heads, -1).transpose(1, 2)
    y = F.scaled_dot_product_attention(q, k, v)            # 满足条件时选 FlashAttention
    return self.proj(y.transpose(1, 2).reshape(B, T, D))
```

- `att` 不再写到显存，attention 的矩阵乘回到算术受限，矩阵乘合计回到 13.9 ms；
- 其余算子（同样按理想融合）从 14.9 ms 降到 7.5 ms，整步 21.4 ms；
- 显存也降了，第八章 §7 细看。

**怎样判断生效**：表里不再有 `aten::_softmax`，换成 `aten::_scaled_dot_product_flash_attention`。如果看到的是 `aten::_scaled_dot_product_attention_math`，说明某个条件不满足，退回了普通实现；用 `torch.nn.attention.sdpa_kernel(SDPBackend.FLASH_ATTENTION)` 强制选择，它会报出原因。

## 七、时间维度（3）：两侧之间与输入——Sync-bound 与 Data-bound

前两章各自假设另一侧不是问题。Sync-bound 是两侧**互相等待**：CPU 等 GPU 排空，然后 GPU 等 CPU 重新填队列。时间线上的形态是两条泳道**交替出现空洞**。§1 到 §7 讲它；§8 讲另一种两侧都闲着的情况，等输入数据，也就是 Data-bound。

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

缺任一条件，`non_blocking` 就不能保证异步——不报错，只是可能退化：源在 pageable 内存时，CUDA 先把数据搬进一块内部的 pinned 中转区，H2D 调用要等这一步完成才返回（大 batch 时就是一次同步拷贝的大部分时间），真正的 DMA 才是异步的。`pin_memory=True` 时，主进程的一个线程会把 worker 送来的 batch 搬到 pinned memory（[《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html)），拿到手的已经是可以异步传输的数据。反方向（Device 到 Host）同理：目标是 pinned Tensor 且 `non_blocking=True`，之后需要显式同步再读值。

### 5. 处方三：多 Stream 重叠传输与计算

`non_blocking` 让 CPU 不等拷贝，但拷贝仍在默认 Stream 上排队，与计算 Kernel 串行。要让传输与计算真正并发，需要把它们放到不同的 Stream。这带来一个新问题：分配器只知道一块显存属于哪条 Stream，不知道别的 Stream 还在读它，要由代码告诉它（下面的 `record_stream`）：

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

变长序列同理：用固定长度加 padding 加 attention mask，代替按实际长度切分。这和[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)里"数据依赖的 shape 会导致 graph break"是同一个问题——在 Eager 下表现为同步，在编译下表现为无法捕获。

### 7. 处方五：`set_sync_debug_mode`，找出所有同步点

前四条处方针对已知的同步点。未知的同步点用调试模式找：

```python title="set_sync_debug_mode 找出隐式同步"
torch.cuda.set_sync_debug_mode("warn")     # 检测到隐式同步时发出警告，带触发它的代码行
# 或 "error"：直接抛异常，用于 CI 中检查热路径
```

在训练循环上跑几步，警告列表能给出大部分同步点。它是实验性功能，不是每种同步操作都会报，`torch.distributed` 和 `torch.sparse` 里的就不覆盖；漏掉的在时间线上找 `cudaStreamSynchronize`。逐条判断：是必要的（如每百步的日志），还是意外的（如某个工具函数里的 `.item()`）。

### 8. Data-bound：等输入

前面几类瓶颈里，两侧至少有一侧在干活。还有一种情况是两侧都闲着：GPU 泳道大段空白，CPU 停在 `DataLoader.__next__`，因为下一个 batch 还没准备好。这不是同步造成的，去找 `.item()` 找不到原因。

设加载一个 batch 要 300 ms，训练一步要 100 ms：

![数据加载跟不上时的时间线（示意）](/img/in-post/pytorch-performance-optimization-and-debugging-data-bound.svg)

- 一个 worker 时，每 300 ms 才有一个 batch，GPU 干 100 ms、等 200 ms，利用率 33%；
- 三个 worker 同时加载不同的 batch，平均每 100 ms 出来一个，正好跟上。更多的 worker 不会让 GPU 更快，只是留出余量。

所以判断条件是：

$$
\frac{\text{加载一个 batch 的时间}}{\text{num\_workers}} \ \gtrsim\ \text{训练一步的时间}
\quad\Rightarrow\quad \text{Data-bound}
$$

**怎样确认**：把训练那几行去掉，只迭代 `DataLoader`，量出每个 batch 的平均间隔，和训练 step 的时间比。更快的办法是反过来：用一个固定的 batch 反复训练，如果 step 时间明显变短，差的那部分就是数据加载。

**处方**，按先后：

1. 增加 `num_workers`，到间隔小于 step 时间为止；CPU 核数不够时加了也没用；
2. 把重活挪到训练之前：提前 tokenize、把小文件合并成二进制格式；
3. `pin_memory=True` 加 `non_blocking=True`（§4）；
4. 间隔时快时慢，增大 `prefetch_factor`，用预先存好的 batch 填平波动；
5. 图像增强这类算术放到 GPU 上做。

worker 怎样领任务、`prefetch_factor` 限制的是什么、慢样本为什么会卡住所有 worker，见[《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html)。

案例用的是一个固定的、已经在 GPU 上的 `x`，也没有在 step 里取 loss，所以不会遇到本章的两类瓶颈。换成真实数据后要重新检查一遍。

## 八、空间维度：显存

时间维度上的每一类处方几乎都与显存有关：增大 batch 消耗显存，融合减少中间 Tensor 节省显存，低精度减半激活值。显存决定了时间维度上有多少操作空间。

### 1. 训练时显存里有什么

一张 GPU 上的显存可以分成三层：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：GPU 显存的分层：memory_allocated() 是活跃 Tensor 占用的部分，memory_reserved() 还包括分配器缓存的块
flowchart TB
    subgraph RESERVED["memory_reserved()：Caching Allocator 向 CUDA 申请并持有的显存"]
        direction TB
        subgraph ALLOCATED["memory_allocated()：当前被活跃 Tensor 占用的部分"]
            direction TB
            PARAM["<b>模型参数</b><br/>numel × itemsize，训练全程存活"]
            GRAD["<b>梯度 .grad</b><br/>与参数同形状，backward 后出现"]
            OPT["<b>Optimizer state</b><br/>Adam：每个参数额外 2 份 FP32 状态"]
            ACT["<b>前向保存的激活</b><br/>Autograd 为 backward 保留，随 batch / 序列长度增长"]
            WS["<b>Kernel 临时 workspace</b><br/>cuBLAS / cuDNN 的中间缓冲，用完即还给分配器"]
        end
        CACHE["<b>已释放、仍被缓存的块</b><br/>• reserved 但未 allocated<br/>• del / 出作用域后 allocated 下降，reserved 不降<br/>• 供后续分配直接复用，empty_cache() 才归还 CUDA"]
    end
    OUTSIDE["<b>不在 reserved 之内</b><br/>• CUDA context、cuBLAS handle、NCCL 缓冲<br/>• nvidia-smi 能看到，torch.cuda.memory_* 看不到"]

    PARAM ~~~ GRAD ~~~ OPT ~~~ ACT ~~~ WS
    ALLOCATED ~~~ CACHE
    RESERVED ~~~ OUTSIDE

    classDef live fill:#e3f4e1,stroke:#2e7d32;
    classDef cache fill:#fff3cd,stroke:#b8860b;
    classDef ext fill:#eeeeee,stroke:#777777;
    class PARAM,GRAD,OPT,ACT,WS live;
    class CACHE cache;
    class OUTSIDE ext;
```

参数、梯度、优化器状态是**静态**的，与 batch 无关；激活值随 batch 线性增长，是单卡训练中可调节的主要部分。

```python title="Caching Allocator 的四个查询接口"
torch.cuda.memory_allocated()       # 当前 Tensor 实际占用
torch.cuda.memory_reserved()        # 已向驱动申请的总量（allocated + 缓存中的空闲 Block）
torch.cuda.max_memory_allocated()   # 峰值，OOM 分析的关键数字
torch.cuda.reset_peak_memory_stats()
```

`nvidia-smi` 显示的是 `reserved` 加上分配器之外的部分，不是模型真正在用的量。**`reserved` 高而 `allocated` 低不是泄漏，是缓存**。`del` 了 Tensor 显存却不降的其他原因，见[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)。

> [!NOTE] Java 经验参照：committed 与 used
> `reserved` 与 `allocated` 的关系相当于 JVM 堆的 committed 与 used：GC 回收之后，堆通常不会马上把内存还给操作系统，进程的 RSS 不降；这里 Tensor 释放后 Block 留在缓存池，`nvidia-smi` 的数字同样不降。两边都要看实际在用的那个数，而不是进程向外申请的那个数。

### 2. 混合精度对显存的两面

第六章把低精度作为时间维度的处方。它对空间的影响不是单向的。激活值用 bf16 减半，这是主要收益；静态部分却不变。以 Adam 为例，取三种常见写法：

| 写法 | 每参数的静态占用 | 合计 |
|---|---|---|
| 纯 fp32 | fp32 参数 4 + fp32 梯度 4 + m 4 + v 4 | 16 B/参数 |
| PyTorch 原生 autocast | fp32 参数 4 + fp32 梯度 4 + m 4 + v 4<br/>参数仍是 fp32，autocast 只在算子内部临时转 bf16；`.grad` 也是 fp32 | 16 B/参数 |
| DeepSpeed / Megatron 式 bf16 参数 | bf16 参数 2 + bf16 梯度 2 + fp32 主参数 4 + m 4 + v 4 | 16 B/参数 |

Table: Adam 下每个参数的静态占用：三种写法

第三种写法把参数存成 bf16，就必须另留一份 fp32 主参数，否则小的更新量会丢失（第六章 §5），省下的又加了回来。

案例有 37,828,608 个参数，静态部分是 37.8M × 16 B ≈ 605 MB。7B 参数的模型是 112 GB，单卡放不下，要靠[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)的办法分到多张卡上。要把静态部分真正压下去，得换做法：连 `m`、`v` 也存成 bf16、8-bit 优化器，或把优化器状态分片到多卡（ZeRO）。

### 3. 为什么要缓存

Tensor 的创建和释放非常频繁：案例一步有几百次。如果每次都向 CUDA 驱动申请和归还，有两个问题：

- `cudaMalloc` / `cudaFree` 本身很慢，比提交一个 Kernel 慢得多；
- `cudaFree` 会等 GPU 把已提交的工作做完，相当于每释放一个 Tensor 就同步一次，两条时间线的并行就没有了（第七章）。

所以 PyTorch 在中间加了一层 Caching Allocator。它向驱动申请大块显存，切开分给 Tensor；Tensor 释放后留着，给后面的 Tensor 用。两个名词后面一直用到：

- **Segment**：一次 `cudaMalloc` 得到的一整段连续显存；
- **Block**：从 Segment 里切出来、分给一个 Tensor 的一段。同一个 Segment 里的 Block 首尾相接，用 `prev` / `next` 指针连成链表；空闲的 Block 另外放在一个按大小排序的集合里，叫 pool。

同一条 Stream 上，刚释放的 Block 可以马上给下一个 Tensor，不用等 GPU：Kernel 按提交顺序执行，后来者一定排在前者后面。

### 4. 一次申请怎么走

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Caching Allocator 处理一次申请的步骤
flowchart TB
    A["<b>1. 取整</b><br/>向上取整到 512 B 的倍数"] --> B["<b>2. 选 pool</b><br/>• 不超过 1 MiB：小池<br/>• 超过 1 MiB：大池"]
    B --> C{"pool 里同一条 Stream 上<br/>有够大的空闲 Block？"}
    C -->|"有，取最小的一块"| D["<b>5. 切开，给出</b><br/>• 小池：剩余不少于 512 B 就切<br/>• 大池：剩余超过 1 MiB 才切，否则整块给出"]
    C -->|"没有"| E["<b>3. cudaMalloc 一个 Segment</b><br/>• 小池：2 MiB<br/>• 超过 1 MiB、不到 10 MiB：20 MiB<br/>• 10 MiB 及以上：按 2 MiB 的倍数取整"]
    E -->|"成功"| D
    E -->|"驱动给不出"| F["<b>4. 归还整块空闲的 Segment</b><br/>等未完成的跨 Stream 使用结束，再 cudaFree"]
    F --> G{"再申请一次？"}
    G -->|"成功"| D
    G -->|"仍失败"| H["抛出 OutOfMemoryError"]
    classDef ok fill:#e8f5e9,stroke:#1e8449;
    classDef slow fill:#fff4d6,stroke:#b9770e;
    classDef bad fill:#fdecea,stroke:#c62828;
    class A,B,D ok;
    class E,F slow;
    class H bad;
```

绿色的几步只改 CPU 上的数据结构，很快；黄色的要调用驱动，慢。训练跑过第一、二步之后，需要的 Block 都已经在 pool 里，几乎只走绿色的路。规则出自 [v2.16.0 的 `CUDACachingAllocator.cpp`](https://github.com/pytorch/pytorch/blob/v2.16.0/c10/cuda/CUDACachingAllocator.cpp)，阈值在 `c10/core/AllocatorConfig.h`，这里说的是默认配置。

拿案例里的几个 Tensor 走一遍，假设 pool 都是空的：

| Tensor | 字节数 | 取整后 | 走哪个 pool | `cudaMalloc` 多大 | 切完剩下 |
|---|---:|---:|---|---:|---:|
| `loss`，1 个 fp32 | 4 B | 512 B | 小池 | 2 MiB | 2 MiB − 512 B |
| `ln1.weight`，512 个 fp32 | 2 KiB | 2 KiB | 小池 | 2 MiB | 2 MiB − 2 KiB |
| `fc1.weight`，`[2048, 512]` fp32 | 4 MiB | 4 MiB | 大池 | 20 MiB | 16 MiB |
| `fc1` 的输出，`[32, 512, 2048]` bf16 | 64 MiB | 64 MiB | 大池 | 64 MiB | 0 |
| `att`，`[32, 8, 512, 512]` fp32 | 256 MiB | 256 MiB | 大池 | 256 MiB | 0 |

Table: 案例里五个 Tensor 各自怎样申请显存

小 Tensor 拿大段再切，是为了少调 `cudaMalloc`；大 Tensor 差不多要多少拿多少，避免浪费。

### 5. 一次释放怎么走

Tensor 的引用计数归零时：

1. 看它在 Segment 里的左右邻居。邻居也空闲，就合并成一块更大的；
2. 把合并后的 Block 放回 pool；
3. `allocated` 减少，`reserved` 不变，因为没有还给驱动。

例外是用 `record_stream` 登记过别的 Stream 的 Block（第七章 §5）：要等那条 Stream 走过登记的位置，才做上面三步。

下面用一个 20 MiB 的 Segment 把申请和释放连起来走一遍。A 就是上表的 `fc1.weight`，4 MiB，后面依次来 3、5、3、2 MiB：

{% include anim.html name="pytorch-performance-optimization-and-debugging-allocator-steps" title="20 MiB Segment 的分配、切分、释放合并直到请求 5 MiB 失败，以及 expandable segments 尾部扩展的逐步演示" %}

### 6. 碎片

动画走到「D 释放」时，`allocated` 是 11 MiB，`reserved` 是 20 MiB，空闲 9 MiB，但分成了三块不相邻的 3 MiB。这时来一个 5 MiB 的请求，9 > 5 也给不出来：总量够，没有一块连续的够大。这就是**碎片**。活跃的 Block 不能挪动，因为 Tensor 里存的就是显存地址。

#### 6.1 碎片从哪来

每步的 shape 都一样时，第二步要的大小和第一步释放的一一对应，几乎没有碎片。shape 会变时就不同了。例如 batch 从 $$N$$ 变成 $$N+1$$，每个激活值都大了一点：原来的 Block 放不下它自己的新版本，却能放下另一个更小的 Tensor。于是大块被小 Tensor 占掉一部分，剩下一条用不上的边角，大 Tensor 又要重新 `cudaMalloc`。层数越多，边角越多。

#### 6.2 怎样减少碎片

- **让 shape 稳定**：padding 到固定长度，或只用少数几种长度；
- **`PYTORCH_ALLOC_CONF=expandable_segments:True`**：先向驱动保留一大段地址，需要时再往后接物理显存。同一条 Stream 的 Block 都排在一个可以变长的 Segment 里，尾部的边角能和新接的显存连成一块。它默认关闭；
- **`max_split_size_mb`**：不许切开超过这个大小的 Block，防止小 Tensor 占掉大块。要自己试出合适的值，所以一般先试上一条。

下图把同一个 5 MiB 请求在两种 Segment 上的结果画出来：

![20 MiB Segment 的碎片、尾部扩展与 empty_cache 的边界](/img/in-post/pytorch-performance-optimization-and-debugging-expandable-segments.svg)

- 普通 Segment：reserved 20 MiB，allocated 11 MiB，空闲 9 MiB。三块空闲各 3 MiB，没有一块 ≥ 5 MiB，只能尝试申请新 Segment；驱动空间不足时就 OOM。
- 对照路径是假设从分配开始就启用 `expandable_segments:True`，不是把已有的 `cudaMalloc` Segment 原地改造成可扩展 Segment。5 MiB 的新分配从偏移 17 MiB 开始，复用尾部 3 MiB，再接新映射空间，不会跳过尾部空闲块。
- 这个例子还缺 2 MiB，但大池按 20 MiB 粒度映射。扩展后 reserved 为 40 MiB，allocated 为 16 MiB，空闲为 24 MiB；映射失败仍可能 OOM。图中的紫线是 20 MiB 映射边界，不是新 Block 的边界。
- `torch.cuda.empty_cache()` 对这种碎片没有用：它不能搬动活跃块，也不能归还上面仍有活跃块的普通 Segment。对 expandable Segment，它还能把完整空闲的物理页还回去。它只在多个进程共用一张 GPU、要把缓存让给别人时有用，而且会引入同步（第七章）。

> [!NOTE] Java 经验参照：碎片与整理
> G1 里大对象需要连续的 region，堆的空闲总量够却分配失败，与这里 reserved but unallocated 很大却 OOM 是同一类问题。JVM 最后可以靠移动对象来整理堆（Full GC 的 compaction）；Caching Allocator 不能，只能从来源上减少碎片。另外 `torch.cuda.empty_cache()` 不是 `System.gc()` 的对应物：它不回收任何还被引用的 Tensor，只把已经空闲的缓存还给驱动。

### 7. 用 memory snapshot 看峰值和泄漏

`max_memory_allocated()` 只给一个数，不告诉你是谁占的。memory snapshot 记下每一次分配和释放，连同当时的 Python 调用栈。

#### 7.1 怎样录

```python title="录两步，出错时也落盘"
torch.cuda.memory._record_memory_history(max_entries=100_000)     # 开始记录
try:
    for _ in range(2):
        step(model, x)
finally:                                                          # OOM 时同样会执行到这里
    torch.cuda.memory._dump_snapshot("snapshot.pickle")
    torch.cuda.memory._record_memory_history(enabled=None)        # 停止记录
```

把 `snapshot.pickle` 拖进 [pytorch.org/memory_viz](https://pytorch.org/memory_viz)，选 Active Memory Timeline。记录有开销，只录一两步；只保留最近 `max_entries` 条事件，更早的会被覆盖。

#### 7.2 图里有什么

- 横轴是分配和释放的先后，纵轴是显存；
- 一条**色带**是一次分配：左端是申请，右端是释放，高度是大小；
- 点一条色带，能看到大小和分配它的调用栈，精确到哪个文件哪一行。

一个正常的训练 step 是一座山：前向时激活值一层层留下，往上爬；反向每算完一层就释放一层，往下走。山顶在**反向刚开始**的地方，那时所有激活值都还在，反向的临时张量又加了上来。

#### 7.3 例子一：峰值是谁占的

下图是按形状和 dtype 推算出来的案例曲线：batch=32、bf16 autocast，把色带按类别合并了。真实的 snapshot 里每次分配是单独一条，形状应当与它一致：

![一个训练 step 的 allocated 曲线：手写 attention 与 SDPA（推算，未计分配器取整和 Kernel 工作区）](/img/in-post/pytorch-performance-optimization-and-debugging-memory-timeline.svg)

山顶 9.23 GB。每往上一层，手写 attention 留下的东西是：

| 前向留给反向的 Tensor | 大小 |
|---|---:|
| `softmax` 的 fp32 输出，`softmax` 的反向要用 | 268.4 MB |
| 它转成 bf16 的副本，`att @ v` 的反向要用 | 134.2 MB |
| 两次残差相加的结果（fp32） | 67.1 MB |
| `fc1` 的输出、GeLU 的输出（bf16） | 134.2 MB |
| `q`、`k`、`v` 和拼回去的 `y`（bf16） | 67.1 MB |
| 两个 LayerNorm 输出的 bf16 副本 | 33.6 MB |
| 权重的 bf16 副本等 | 6.6 MB |
| 合计 | 711 MB |

Table: 一层前向留下的激活值（batch=32、bf16 autocast，推算）

前两行是同一个 `att` 的两份，共 402.7 MB，占一半以上，12 层就是 4.83 GB。在真实的 snapshot 里，点开山顶最厚的那些色带，调用栈会指向 `att = att.softmax(dim=-1)` 和 `y = att @ v` 这两行。

换成 SDPA 后这两份都不存在，峰值降到 4.33 GB，也就是图的下半部分。

> [!NOTE] torch.compile 之后还要再量
> 编译后保存哪些激活值由切分器决定：它可能选择重算便宜的算子来少存一些（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）。上面是 Eager 的账，编译后的峰值以 snapshot 为准。

其他常见的山顶：优化器 step 时 `foreach` 实现为所有参数申请临时 Tensor；evaluation 忘了 `torch.no_grad()`，留下了不需要的激活值。

#### 7.4 例子二：泄漏

连录三步，看每步结束时落回哪里：

![正常与泄漏在 snapshot 时间线上的形态（示意）](/img/in-post/pytorch-performance-optimization-and-debugging-snapshot-patterns.svg)

正常时每步回到同一条底线。泄漏时底线一步比一步高，抬高的部分是从某一步开始、再也没有结束的色带。点开它，调用栈说明是在哪里分配的；再去找是谁还引用着它。

最常见的是在 evaluation 里累加 loss：

```python title="累加 loss 的几种写法"
for x in val_loader:
    loss = loss_fn(model(x))
    total += loss              # loss 带 grad_fn：每个 batch 的计算图和激活值都留着
    total += loss.detach()     # 正确，不同步
    total += loss.item()       # 正确，但是同步点（第七章）
```

第一种写法里没有 `backward()`，图不会被释放，每个 batch 都留下一整份激活值。案例在 batch=32、bf16、手写 attention 时，一个 batch 就是 711 MB × 12 ≈ 8.5 GB，80 GB 的卡不到十个 batch 就 OOM。根治的办法是整段放进 `torch.no_grad()`。

训练循环里同样写 `total += loss` 就没这么严重：`backward()` 结束时图里保存的激活值已经释放，留下的只有每步一个很小的 `loss` 和 CPU 上的图节点。但它们也在一直增长，照样应该写 `loss.detach()`。

其他来源：把 Tensor 存进跨 step 的 list 或 dict；hook 中保存了中间结果；`backward(retain_graph=True)` 之后图一直被引用；忘了 `zero_grad` 会让梯度跨步存活，但它只多一份，不会一直涨。

> [!NOTE] Java 经验参照：泄漏与引用
> 形态与 Java 一样：一个长生命周期的容器（静态 Map、缓存）还引用着对象，对象就回收不了；这里是一个跨 step 的变量引用着带 `grad_fn` 的 Tensor。排查工具也对应：堆 dump 加 MAT，对应 memory snapshot 加 memory_viz。不同的是回收时机：JVM 的对象要等 GC 判定不可达才回收；CPython 用引用计数，最后一个引用消失时 Tensor 立即释放（成环的对象要等 Python 的循环垃圾回收）。所以 `allocated` 持续上涨时，几乎总能找到一个还活着的具体引用。

### 8. OOM 了先看哪里

OOM 的报错里已经有分流需要的数：

```text title="CUDA OOM 的报错信息（数字为示意，末尾的文档链接略去）"
CUDA out of memory. Tried to allocate 5.00 GiB. GPU 0 has a total capacity of 79.15 GiB
of which 2.31 GiB is free. Including non-PyTorch memory, this process has 76.84 GiB
memory in use. Of the allocated memory 68.12 GiB is allocated by PyTorch, and 7.91 GiB
is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try
setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.
```

（报错里的 `PYTORCH_CUDA_ALLOC_CONF` 是旧名字，和 `PYTORCH_ALLOC_CONF` 都有效。）

| 报错里的样子 | 含义 | 下一步 |
|---|---|---|
| allocated 接近总量 | 真的不够，或者有尖峰 | snapshot 看山顶上最大的几条色带；减 batch、不写出大 Tensor、checkpoint |
| reserved but unallocated 比申请量还大 | 空闲的总量够，却不连续：碎片 | `expandable_segments`，稳定 shape |
| 前几步正常，跑一阵才 OOM，每步 allocated 抬高 | 泄漏 | snapshot 找跨步不结束的色带 |
| PyTorch 的两个数都不大，free 却很少 | 别的进程，或者 CUDA 上下文、NCCL 占用 | `nvidia-smi` 看进程列表 |

Table: 按 OOM 报错里的数字分流

上面那段报错属于第二行：要 5 GiB，手里有 7.91 GiB 空闲，仍然给不出来。抛出 OOM 之前，分配器已经把能整块归还的 Segment 都还给了驱动，所以剩下的空闲都夹在活跃的 Block 中间，这正是碎片。

### 9. 用时间换空间：Activation Checkpointing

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

它是否值得，取决于省下的显存用来做什么。用案例算一遍：每个 Block 包一层 checkpoint，其余与修改四之后相同。

| 配置 | 峰值显存（Eager） | 整步下界（理想融合） | 每个样本 |
|---|---:|---:|---:|
| batch=32 | 4.33 GB | 21.4 ms | 0.67 ms |
| batch=32 + checkpoint | 1.25 GB | 26.9 ms | 0.84 ms |
| batch=64 + checkpoint | 2.04 GB | 53.0 ms | 0.83 ms |

Table: 案例用不用 checkpoint 的显存与下界（推算）

显存降到不到三分之一，每个样本的时间下界多了 26%。把省下的显存拿去加倍 batch，每个样本的时间几乎没有变化，因为 batch=32 时 GPU 已经是长边，再加 batch 没有等待可省。所以**这个案例里不值得**。如果情况反过来——不开 checkpoint 时显存只够 batch=1，瓶颈还在 CPU 侧——换来的大 batch 就能填满 GPU，总吞吐反而上升。

### 10. 用空间换时间

反方向的交换同样常见：

- **KV Cache**：推理时缓存已计算的 key/value，避免重算，显存 ∝ 序列长度；
- **cuDNN workspace**：给 cuDNN 更多工作区，它能选择更快的算法；
- **更大的 batch**：本身就是用显存换 GPU 利用率；
- **预分配**：提前分配固定大小的 buffer，避免运行时分配与碎片。

### 11. 内存：CPU 侧的空间什么时候重要

时间维度上 CPU 与 GPU 对称，空间维度上不对称：CPU 内存很少成为"时间去哪了"意义上的瓶颈，但在几个场景下是硬约束。

- **DataLoader 多 worker**：每个 worker 是一个进程；用 Python list 持有的数据集会因引用计数触发 copy-on-write，N 个 worker 复制 N 份。用 numpy 数组、内存映射文件或 Arrow 格式避免；
- **pinned memory**：页锁定内存不能换出，总量受操作系统限制；`pin_memory=True` 加大 prefetch 时可能耗尽；
- **CPU offload**：把优化器状态或部分参数放到内存（[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)里的 CPU offload），用 PCIe 带宽换显存容量；此时 CPU 内存容量和 PCIe 带宽同时成为约束；
- **数据集缓存**：把预处理结果全部放进内存加速 epoch，前提是放得下。

诊断手段是操作系统级的（`free`、`/proc/<pid>/status`、`psutil`），PyTorch 没有对应 `memory_allocated` 的 API——因为 CPU Tensor 用的是系统分配器，没有 Caching Allocator 那一层。

## 九、优化报告与公开实测

第五、六、八章各改了案例的一部分，这里把账合在一起。

### 1. 总账

![案例各步的每样本时间下界、提交次数与临界提交成本（A100，推算）](/img/in-post/pytorch-performance-optimization-and-debugging-case-lower-bound.svg)

| 改动 | 整步下界（ms） | 每个样本（ms） | 改变的是 | 峰值显存（Eager） | 精度 | shape 依赖 | 转移的成本 |
|---|---:|---:|---|---:|---|---|---|
| 基线 | 9.38 | 9.38 | | 0.77 GB | | | |
| fused 优化器 | 8.32 | 8.32 | 提交次数、优化器的访存 | 不变 | 浮点运算次序 | 无 | 无 |
| batch 1→32 | 251.5 | 7.86 | GPU 的等待 | 10.33 GB | 无 | 无 | 显存 |
| bf16 autocast | 50.7 | 1.59 | 矩阵乘的算力 | 9.23 GB | 有，要比 loss | 无 | 多 312 次类型转换 |
| `torch.compile` | 32.8 | 1.02 | 逐元素的访存、提交次数 | 待量 | 浮点结合次序 | shape 变化触发重编译 | 冷编译时间 |
| SDPA | 21.4 | 0.67 | `att` 的访存与显存 | 4.33 GB | 容差内一致 | 要满足 Kernel 的条件 | 无 |
| checkpoint | 26.9 | 0.84 | 显存 | 1.25 GB | 无 | 无 | 多一次前向，**不采用** |

Table: 案例的优化报告：每项改动改变了什么（A100，推算；后三行按理想融合）

**说明**：

- 时间都是**下界**，不是实测。前两步的下界看起来没降多少，因为它们省的是 GPU 的等待，而下界里本来就没有等待。它们的效果只能用实际时间看；
- 每样本的下界从 9.38 ms 到 0.67 ms，差 14 倍。没有一步是「优化某个 Kernel」，全部是**改变瓶颈类别**：先消灭等待，再对 compute-bound 用 Tensor Core，再对 memory-bound 做融合；
- 在自己的卡上照这张表量一遍时，每行补上实际的 step 时间、「实际 ÷ 下界」和 $$G / W$$。哪一行的比值突然变大，那一步就有预料之外的开销。

### 2. 同样几步的公开实测

下界只说明最多能快多少。真实训练里能拿到多少，有两组公开的数字可以参考，它们做的正是同样几步。

**第一组：Karpathy 的「Let's reproduce GPT-2 (124M)」。** 模型 12 层、hidden 768、序列长度 1024。视频的[章节标题](https://www.youtube.com/watch?v=l8pRSuU81PU)写了每一步之后的 step 时间；从加 TF32 到补齐词表的几次提交里（例如[加 `torch.compile` 的提交](https://github.com/karpathy/build-nanogpt/blob/fb8bd6efd1/train_gpt2.py)），代码里都是 batch=16、T=1024。用第三章 §7 的方法算，这样一步的矩阵乘是 14.0 TFLOP（多算一项输出层：$$2 \times n \times 768 \times 50257$$），除以时间就是实际用到的算力：

| 改动 | step 时间 | 相对上一步 | 用到的算力 | 对应本文 |
|---|---:|---:|---:|---|
| 起点，fp32 | 1000 ms | | 14 TFLOP/s | |
| TF32 | 333 ms | 3.0 倍 | 42 TFLOP/s | 低精度（第六章 §4） |
| bf16 autocast | 300 ms | 1.1 倍 | 47 TFLOP/s | 低精度 |
| `torch.compile` | 130 ms | 2.3 倍 | 108 TFLOP/s | 编译器融合（第六章 §3） |
| FlashAttention | 96 ms | 1.35 倍 | 146 TFLOP/s | 算法级融合（第六章 §3） |
| 词表 50257 → 50304 | 93 ms | 1.03 倍 | 151 TFLOP/s | 让矩阵的边长是 64 的倍数 |

Table: 公开实测一：GPT-2 124M 逐步加速（step 时间来自视频章节标题，算力是本文换算）

**说明**：

- 在 A100 的规格里，TF32 的矩阵乘算力是 fp32 的 8 倍（156 对 19.5 TFLOP/s），这里 step 只快了 3 倍：矩阵乘变快之后，剩下的时间大多在别处。这和案例推算的「修改二之后矩阵乘只剩 35%」方向一致；
- 所以接下来最有效的不是继续降精度（bf16 只有 1.1 倍），而是融合（2.3 倍）；
- 章节标题没有写 GPU 型号，所以这里不换算成利用率。

**第二组：PyTorch 官方博客的[《Accelerating Large Language Models with Accelerated Transformers》](https://pytorch.org/blog/accelerating-large-language-models/)**，用 A100 80GB 测 nanoGPT，只比较 attention 的实现：

| attention 的实现 | 每个 batch |
|---|---:|
| nanoGPT 原来手写的 | 约 143 ms |
| SDPA，普通实现 | 约 134 ms |
| SDPA，memory-efficient | 约 119 ms |
| SDPA，FlashAttention | 约 113 ms |
| FlashAttention + 词表补齐到 64 的倍数 | 约 87 ms |

Table: 公开实测二：同一个 nanoGPT 换不同的 attention 实现（A100 80GB）

只换 attention，时间降了 21%。同一篇还给出了显存的效果：手写实现最大能开到 batch 24，FlashAttention 能开到 39。

### 3. 这条路径的通用性

1. 先看 GPU 利用率：低 → CPU 侧、同步或数据（第五章、第七章），先解决它，否则其他优化无法测量；
2. 再看 Kernel 时间分布：矩阵乘主导 → 低精度；逐元素主导 → 融合（第六章）；
3. 再看显存峰值组成：大 Tensor 能否不写出来；激活值能否重算；是否值得（第八章）；
4. 每步回到正确性测试和 Benchmark。

不同模型的具体数字不同，顺序通常不变。跳过第一步直接做第二步，是性能优化中最常见的浪费。

## 十、本文小结

### 1. 两个维度、一种交换

1. **时间**——两条时间线：CPU 提交 / GPU 执行，异步，由较长者决定 step 时间。
   - CPU 侧：Python-bound / Launch-bound（第五章）；
   - GPU 侧：Memory-bound / Compute-bound（第六章）；
   - 两侧之间：Sync-bound；输入：Data-bound（第七章）。
2. **下界**——$$T \ge \max(\text{数据量}/\text{带宽},\ \text{运算量}/\text{算力})$$，实际时间除以它，才知道慢几倍（第三章）。
3. **空间**——显存 = 参数 + 梯度 + 优化器状态 + 激活值 + 工作区 + 缓存（第八章）。
4. **交换**——checkpointing 用时间换空间，加大 batch 用空间换时间；低精度同时省两者，代价是数值精度。

### 2. 症状 → 归类 → 工具 → 处方

| 症状 | 归类 | 观察工具 | 处方 | 位置 |
|---|---|---|---|---|
| GPU 利用率低，CPU 100%，Kernel 多而小 | Launch-bound | Profiler 表格（`cudaLaunchKernel` 次数）、时间线形态 | 增大 batch、融合、CUDA Graphs、fused 优化器 | 五 |
| GPU 利用率低，CPU 时间不在算子上 | Python-bound | Profiler `with_stack` | 向量化、`torch.compile`、预处理移出循环 | 五 |
| GPU 忙，逐元素算子占比高 | Memory-bound | Profiler 按 CUDA 时间排序、ncu DRAM Throughput | 融合、算法级融合、bf16、数据布局 | 六 |
| GPU 忙，矩阵乘占比高 | Compute-bound | Profiler、ncu SM Throughput | Tensor Core（bf16 / TF32）、减少计算量 | 六 |
| 时间线两侧交替空洞 | Sync-bound | `set_sync_debug_mode`、时间线 | 批量取回、pinned memory + 异步拷贝、避免数据依赖 shape | 七 |
| GPU 大段空白，CPU 停在 DataLoader | Data-bound | 单独 Benchmark DataLoader | `num_workers`、离线预处理、prefetch | 七 |
| OOM，且 reserved but unallocated 很大 | 碎片 | OOM 信息、`memory_reserved` | `expandable_segments`、稳定 shape | 八 |
| `allocated` 单调增长 | 泄漏 | memory snapshot | 找到持有 `grad_fn` 的引用 | 八 |
| 平均显存不高但 OOM | 峰值 | memory snapshot 时间线 | 不写出大 Tensor、checkpoint、`no_grad` | 八 |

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
| 访存模式决定 memory-bound Kernel 的实际带宽 | 第六章 §6 | [《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)：stride / contiguous |
| 泄漏几乎总是持有了带 `grad_fn` 的 Tensor | 第八章 §7 | [《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)：`grad_fn` 持有计算图 |
| 加载间隔由 worker 数决定 | 第七章 §8 | [《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html)：worker 与预取 |
| 混合精度快在哪类瓶颈、代价的边界 | 第六章 §4–5 | [《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)：autocast / GradScaler |
| 每个算子在 CPU 上的固定成本从哪来 | 第五章 §1 | [《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)：入口 / 分发 / 执行 |
| 融合是 memory-bound 算子的处方 | 第六章 §3 | [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)：融合与内存规划 |

Table: 本篇各结论与前几篇机制的对应

### 6. 本篇涉及的源码位置

| 路径 | 内容 |
|---|---|
| `torch/utils/benchmark/` | `Timer`、`Compare`：处理预热、同步与统计的 Benchmark 工具 |
| `torch/profiler/profiler.py`、`torch/csrc/profiler/`、`third_party/kineto/` | Profiler 的 Python 接口、C++ 采集与 CUPTI 集成 |
| `c10/cuda/CUDAStream.h`、`torch/cuda/streams.py` | Stream 与 Event：异步执行模型的实现 |
| `c10/cuda/CUDAFunctions.cpp` | `set_sync_debug_mode` 检测隐式同步的实现 |
| `c10/core/AllocatorConfig.h`、`c10/cuda/CUDACachingAllocator.cpp`、`torch/cuda/memory.py` | 缓存分配器：block 池、碎片、`allocated` / `reserved`、memory snapshot |
| `torch/cuda/graphs.py`、`aten/src/ATen/cuda/CUDAGraph.cpp` | CUDA Graphs：消除 launch 开销 |
| `torch/utils/checkpoint.py` | Activation Checkpointing：用 `saved_tensors_hooks` 实现的重算 |
| `aten/src/ATen/native/transformers/` | `scaled_dot_product_attention` 的 FlashAttention / 内存高效实现选择 |

Table: 本篇涉及的源码位置

到这里讲的都是一张卡。第八章 §2 算过，7B 模型仅静态显存就要 112 GB，单卡放不下。[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)进入多卡：

> **当一张卡放不下模型或跑不完数据时，PyTorch 如何把计算和状态切分到多个设备，并让通信与计算重叠？**

## 十一、自测

1. 不加 `torch.cuda.synchronize()` 用 `time.time()` 量一个 GPU 算子，量到的是什么？

   <details markdown="1"><summary>答案</summary>

   只量到 CPU 把 Kernel 提交进 Stream 的时间，GPU 还没算完；必须同步后再读时间，或用 CUDA Event。`torch.utils.benchmark.Timer` 自动处理同步、预热与多次重复。

   </details>

2. 一个训练 step 的时间下界是 20 ms，一步提交 1000 个 Kernel。在自己的机器上量到平均每次提交要 30 µs。这是哪类瓶颈？先试哪两个处方？

   <details markdown="1"><summary>答案</summary>

   临界提交成本是 20 ms ÷ 1000 = 20 µs，量到的 30 µs 比它大。CPU 提交一遍要 30 ms，比 GPU 的下界还长，很可能是 launch-bound；再看 $$G / W$$ 是不是明显小于 1 来确认。先增大 batch（下界变大，提交次数几乎不变），再用 `torch.compile` 或 fused 优化器减少提交次数。

   </details>

3. 两个 1 亿元素的 bf16 Tensor 相加，A100 上最快要多久？换成 fp32 呢？

   <details markdown="1"><summary>答案</summary>

   读两个、写一个：3 × 10⁸ × 2 B = 600 MB，÷ 2 TB/s = 0.3 ms。算术只有 10⁸ 次，时间可以忽略，所以是 memory-bound。fp32 的字节数翻倍，0.6 ms。

   </details>

4. OOM 报错说要申请 5 GiB，reserved but unallocated 有 8 GiB。发生了什么？先试什么？

   <details markdown="1"><summary>答案</summary>

   碎片：空闲的 Block 加起来够，却没有一块连续的够大，而且它们所在的 Segment 里还有活跃的 Block，不能整块还给驱动。先试 `PYTORCH_ALLOC_CONF=expandable_segments:True`，再让每步的 shape 稳定。减 batch 不是对症的办法。

   </details>

5. GPU 时间线每隔一段就有空洞。怎样区分是 sync-bound 还是 data-bound？

   <details markdown="1"><summary>答案</summary>

   看空洞时 CPU 停在哪。停在 `cudaStreamSynchronize`，是同步：找 `.item()`、`print(loss)`、`nonzero` 这类调用，`torch.cuda.set_sync_debug_mode("warn")` 能抓到大部分。停在 `DataLoader.__next__`，是数据没到：用一个固定的 batch 反复训练，step 明显变短就能确认。

   </details>

6. 逐元素算子（`add`、`gelu`、`layer_norm`）在 Profiler 里占了 65% 的 GPU 时间，再把矩阵乘的算力提高一倍有多大用？该怎么办？

   <details markdown="1"><summary>答案</summary>

   矩阵乘只占 35%，快一倍也只省 17.5%。逐元素算子是 memory-bound，时间由字节数 ÷ 带宽决定，处方是少搬字节：融合（`torch.compile`）、算法级融合（SDPA 不写出 `att`）、减少类型转换。案例的修改二之后就是这个比例。

   </details>

[^q0]: **判断慢**：先量而不是猜——用 `torch.utils.benchmark.Timer` 处理预热、同步与统计，再与时间下界比（字节数 / 带宽、FLOP / 峰值算力取大），离下界几倍才叫慢（[第二章](#二度量1异步执行模型正确计时的前提)、[第三章](#三度量2benchmark-方法与时间下界)）。**定位为什么慢**：用 `torch.profiler` 的表格和时间线把症状归到六类——GPU 空闲、CPU 忙、Kernel 多而小是 **launch-bound**（增大 batch、融合、CUDA Graphs）；CPU 时间不在算子上是 **Python-bound**（`with_stack` 找到、向量化或 compile）；GPU 忙且逐元素算子占比高是 **memory-bound**（融合、bf16、布局）；GPU 忙且矩阵乘占比高是 **compute-bound**（Tensor Core、减算量）；两侧交替空洞是 **sync-bound**（`.item()`、`nonzero`，用 `set_sync_debug_mode` 抓）；GPU 大段空白、CPU 停在 DataLoader 是 **data-bound**（`num_workers`、离线预处理）（[第四](#四度量3profiler-与-nsight怎么看出瓶颈属于哪一类)至[七章](#七时间维度3两侧之间与输入sync-bound-与-data-bound)）。显存另有一张表：reserved but unallocated 很大是碎片，`allocated` 单调涨是泄漏，平均不高但 OOM 是峰值（[第八章](#八空间维度显存)）。原则：先归类再动手，改完再量。详见[第九章](#九优化报告与公开实测)。
