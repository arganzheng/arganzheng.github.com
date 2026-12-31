---
layout: post
title: GPU Kernel 工程：从 CUDA 执行模型到 FlashAttention（总纲）
subtitle: GPU Kernel Engineering, from the CUDA Execution Model to FlashAttention
tags: [CUDA, Triton, GPU, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-05-03
---


## 内容简介

> **更新 @2026-12-30**：正文从十二篇重排为十六篇，剖析、测试、量化、融合、Tensor Core 各自成篇。版本全系列统一钉到 PyTorch v2.14.0、Triton v3.8.0、CUTLASS v4.7.1、vLLM v0.35.0、CUDA Toolkit 13.2.1，按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的这几个版本发布于本文日期之后。

《GPU Kernel 工程：从 CUDA 执行模型到 FlashAttention》是一组共十六篇正文加一篇总结的系列文章，面向已经理解 PyTorch 运行时、准备向下进入 GPU 执行层的工程师，系统讲解如何读懂、写出和优化运行在 GPU 上的 kernel。

它回答的问题是：

> **一个 kernel 为什么快、为什么慢，以及如何把它写到接近硬件极限？[^q0]**

站在框架和推理系统的层面看，kernel 始终是一个黑盒：Profiler 告诉你"这个算子是 memory-bound 的"，论文告诉你"FlashAttention 把 HBM 流量压下去了"，推理引擎的文档告诉你"用了 PagedAttention 所以显存碎片少了"。这些结论是对的，但它们都建立在一个没有展开的前提上——**kernel 内部发生了什么**。

这个系列把黑盒打开。它会从 GPU 的硬件结构出发，建立一套用数字说话的分析方法，然后沿着 AI 负载里最重要的几类 kernel 逐个写过去：

| kernel 类型 | 讲什么 |
|---|---|
| elementwise | 访存合并与向量化，memory-bound 的极限是什么 |
| reduction | 共享内存与 warp 协作，softmax 与 LayerNorm 怎么写 |
| GEMM | 分块、寄存器、边搬边算，compute-bound 的极限是什么 |
| Tensor Core | 从一条 `mma` 到 Hopper 的 TMA、wgmma 与 CUTLASS，硬件矩阵单元怎么用 |
| Triton | 同样的 kernel 用块级编程重写，编译器替你做了哪一层 |
| Attention | FlashAttention 与 PagedAttention 的推导和实现 |
| 量化 GEMM | W4A16、FP8、NVFP4：字节少了、FLOPs 没少，收益落在 Roofline 的哪一侧 |
| 融合与 MoE | RoPE、SiLU-mul、fused norm 与 MoE 的 grouped GEMM，融合省下的到底是什么 |
| Kernel DSL | 同一个 GEMM 用九种写法各写一遍，看每种写法把哪些决定交给了谁 |
| 昇腾 Ascend C | 换一套硬件，哪些概念一对一映射、哪些必须重写 |

Table: 系列覆盖的 kernel 类型

每一个 kernel 都遵循同一套方法：**先算它理论上应该多快，再测它实际多快，再用 profiler 解释差距，再动手缩小差距**。这套方法本身也各有一篇：[《剖析——从理论下界到 ncu》](/kernel-profiling-from-lower-bound-to-ncu.html)在系列前段就把 nsys 与 ncu 的读法立起来，后面每篇都用它；[《测试与 benchmark——证明一个 kernel 又对又快》](/testing-and-benchmarking-a-kernel.html)在系列末尾回答「怎么证明它是对的、怎么证明它真的更快」。

系列使用两种写法：CUDA C++ 和 Triton。前者是 PyTorch ATen、vLLM `csrc/`、FlashAttention、CUTLASS 的语言；后者是 `torch.compile` 生成代码和 vLLM 中大量融合算子的语言。两者会在同一组 kernel 上并行推进、互相对照。CUTLASS / CuTe C++、CuTe DSL、FlyDSL、ThunderKittens、Gluon、TileLang、Helion、cuTile 这几种写法，在[《Kernel DSL 的版图——同一个 GEMM 的九种写法》](/kernel-dsl-landscape-one-gemm-nine-ways.html)里与这两种放在同一个 GEMM 上并排比较。


## 总览：优化的对象与路径

一个 kernel 的快慢只由两件事决定：字节从 HBM 走到计算单元要花多少时间，计算单元做完这些 FLOP 要花多少时间。所有手段都落在这条路径上的某一级，或者落在「少走一趟」上。下图把十六篇放回这条路径：上半是硬件与字节经过的层级，中间是 Roofline 的判定与 profiler 的确认，下半是两侧各自的手段与两种写法，括号里是展开它的那一篇。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：kernel 优化的对象与路径——存储层级、Roofline 判定与两侧的手段（括号里是展开它的那一篇）
flowchart TB
    HW["硬件（《GPU 为什么这样设计》）：A100 有 108 个 SM，每个 SM 最多驻留 64 个 warp，延迟靠零开销的 warp 切换隐藏"]
    subgraph MEM["字节走过的路：从 HBM 到计算单元（《GPU 为什么这样设计》）"]
        direction TB
        HBM["HBM：80 GB、约 2 TB/s、400–800 周期，kernel 的字节账只算这一层"]
        L2["L2：40 MB、约 200 周期，重读命中这里 HBM 流量才降下来"]
        SMEM["shared memory / L1：与 L1 共 192 KB，shared 最多 164 KB，数据复用发生在这里"]
        REG["寄存器：每 SM 65536 个 32 位，最内层缓存，也是 Tensor Core 操作数所在"]
        CORE["计算单元：CUDA Core 逐元素 FMA，Tensor Core 一条指令一个小矩阵乘加、吞吐是前者的 16 倍"]
        HBM --> L2 --> SMEM --> REG --> CORE
    end
    JUDGE{"<b>Roofline 判定（《GPU 为什么这样设计》）</b><br/>算术强度在 ridge 的哪一侧"}
    PROF["<b>再用 profiler 确认（《剖析——从理论下界到 ncu》）</b><br/>• 先算下界，再开 profiler<br/>• nsys 看 kernel 之间，ncu 看 kernel 里面<br/>• SOL 两条都低才是 latency-bound"]
    MB["<b>低于 ridge：时间由字节决定</b><br/>• 合并与向量化，每线程搬 16 字节（《访存合并与 elementwise kernel》）<br/>• shared 汇总 + warp shuffle 做归约（《按行归约（上）》）<br/>• 一遍扫出 max 与指数和（《按行归约（下）》）<br/>• 让字节变少：低精度权重（《量化 GEMM》）、融合与 MoE（《融合与 MoE》）"]
    CB["<b>高于 ridge：时间由 FLOPs 决定</b><br/>• shared 分块 + 寄存器分块把强度提上去（《GEMM——从 naive 到分块》）<br/>• fragment、ldmatrix、边搬边算（《Tensor Core GEMM（上）》）<br/>• TMA、wgmma、搬算分工与 CUTLASS（《Tensor Core GEMM（下）》）"]
    ATT["<b>Attention：两侧各占一半（《Attention Kernel》）</b><br/>• prefill：tiling 不物化中间矩阵，拉回 FLOPs 一侧<br/>• decode：每步读全部 KV，只能减字节、填满 SM"]
    WRITE["<b>写法</b><br/>• CUDA C++ 从线程写起（《CUDA 编程模型与第一个 kernel》）<br/>• Triton 以块为单位写，编译器接手（《Triton》）<br/>• 九种写法并排（《Kernel DSL 的版图》）"]
    subgraph OUT["写完之后"]
        direction LR
        ENG["<b>做成产品（《测试与 benchmark》）</b><br/>• 注册成算子、一份代码跑几代 GPU<br/>• 容差、容差看不见的错、测准一个数"]
        PORT["<b>换一套硬件（《从 CUDA 到昇腾》）</b><br/>• 算法不变量留下<br/>• 访存与同步重写：搬入 / 计算 / 搬出三段"]
    end
    HW --> MEM --> JUDGE
    JUDGE --> PROF
    PROF -->|"低于 ridge"| MB
    PROF -->|"高于 ridge"| CB
    MB --> ATT
    CB --> ATT
    ATT --> OUT
    WRITE -.->|"同一组 kernel 的两种实现"| ATT
```

**说明**：

- **硬件与分析框架**：GPU 的晶体管买的是吞吐，延迟靠零开销的 warp 切换隐藏，所以驻留 warp 的状态同时住在寄存器文件里、驻留数受寄存器总量硬性限制。这一篇不写 kernel，只建立「一段计算理论上最快能多快」的算法。见[《GPU 为什么这样设计——硬件结构与 Roofline》](/gpu-architecture-and-roofline.html)。
- **字节走过的层级**：每一级的带宽差一个数量级，优化的本质是把数据尽量停在靠上的那几级、少往 HBM 跑。层级的容量与延迟见《GPU 为什么这样设计》的[「内存层次：容量、带宽、延迟」一节](/gpu-architecture-and-roofline.html#五内存层次容量带宽延迟)。
- **Roofline 判定**：$$I = F / B$$、$$T = \max(F / P_{peak},\, B / BW)$$、$$\text{ridge} = P_{peak} / BW$$。A100 的 BF16 ridge 是 156 FLOP/byte，低于它优化字节、高于它优化 FLOPs，两条屋顶都没碰到就是 latency-bound。见《GPU 为什么这样设计》的[「Roofline 与硬件代际」一节](/gpu-architecture-and-roofline.html#六roofline-与硬件代际)。
- **再用 profiler 确认**：下界是推出来的，实际时间要量出来，两者的差距才是优化的对象。nsys 回答「慢在 kernel 之间还是里面」，ncu 的五组数回答「里面慢在哪」，SOL 是 profiler 里的 Roofline。见[《剖析——从理论下界到 ncu》](/kernel-profiling-from-lower-bound-to-ncu.html)。
- **低于 ridge 的一侧**：elementwise 把带宽吃到 87–92% 就到头了，之后只能融合或少做，见[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)；归约类算子要把跨 warp 的汇总搬到 shared、warp 内的归约搬到寄存器，见[《按行归约（上）——共享内存与 reduction》](/row-wise-reduction-shared-memory.html)，放不进片上的长行还要用 online softmax 把三遍减到两遍，见[《按行归约（下）——softmax 与 LayerNorm》](/row-wise-reduction-softmax-and-layernorm.html)；让字节本身变少有两条路，把权重与激活换成低精度见[《量化 GEMM——W4A16、FP8 与 NVFP4》](/quantized-gemm-w4a16-fp8-and-nvfp4.html)，把中间结果留在片上见[《融合与 MoE——GEMM 之外的 kernel》](/fused-and-moe-kernels.html)。
- **高于 ridge 的一侧**：分块是把算术强度从 0.25 提到 32 的手段，见[《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html)；接上 Tensor Core 之后操作数变成按硬件布局分散在 32 个线程寄存器里的 fragment，装载与流水随之改写，见[《Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM》](/tensor-core-gemm-from-mma-to-bf16-gemm.html)；Hopper 把搬运交给 TMA、让 `wgmma` 直接读共享内存、把线程分成只搬和只算两拨，这一层的写法已经由 CUTLASS 承担，见[《Tensor Core GEMM（下）——Hopper 与 CUTLASS》](/tensor-core-gemm-hopper-and-cutlass.html)。
- **Attention**：同一个算子在两侧各占一半——prefill 靠 tiling 把 naive 实现从字节一侧拉回 FLOPs 一侧，decode 每步读全部 KV、只能靠减字节与填满 SM。见[《Attention Kernel——FlashAttention 与 PagedAttention》](/attention-kernels-flashattention-and-pagedattention.html)。
- **两种写法**：CUDA C++ 从线程写起，先把执行模型建立在直觉上，见[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html)；Triton 把线程拿掉、以块为单位写，编译器接手上面那些手工活，剩下的差距才是手写的理由，见[《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)；在两者之间，CUTLASS / CuTe C++、CuTe DSL、FlyDSL、ThunderKittens、Gluon、TileLang、Helion、cuTile 各自把一个 GEMM 的七个决定（tile、线程映射、搬运、swizzle、fragment、mma、流水）分给程序员、库或编译器，见[《Kernel DSL 的版图——同一个 GEMM 的九种写法》](/kernel-dsl-landscape-one-gemm-nine-ways.html)。
- **做成产品**：一个 kernel 要能合入，先得证明它对——和 FP32 参考比、把容差看不见的错查出来；再证明它真的更快——测准一个数，再判断两个数的差是不是噪声。见[《测试与 benchmark——证明一个 kernel 又对又快》](/testing-and-benchmarking-a-kernel.html)。
- **换一套硬件**：把这套路径挪到昇腾上，算法不变量留下，访存与同步要重写。见[《从 CUDA 到昇腾——用 Ascend C 重写一个算子》](/ascend-cann-from-cuda-to-ascend-c.html)。

路径上流动的不只有输入输出张量。一个 kernel 跑起来时，shared 里的 tile、寄存器里的 fragment 与累加器、HBM 里的 KV block、磁盘上的 cubin 各有各的分配者和寿命，混起来就说不清「这一步到底在动哪一级存储」：

| 对象 | 谁分配 | 住在哪一级 | 活多久 | 哪一篇 |
|---|---|---|---|---|
| 输入 / 输出张量 | host 侧，PyTorch 的 Caching Allocator | HBM | 跨 kernel，由框架持有 | [《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html) |
| tile（A、B 的分块） | kernel 内的 `__shared__` 声明，或 Triton 编译器 | shared memory，每 SM 最多 164 KB | 一个 block 的一轮 K 循环 | [《按行归约（上）——共享内存与 reduction》](/row-wise-reduction-shared-memory.html)<br/>[《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html) |
| 累加器 | 编译器分给每个线程的寄存器（8×8 外积约 128 个） | 寄存器 | 整个 K 循环，最后才写回 | [《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html)<br/>[《Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM》](/tensor-core-gemm-from-mma-to-bf16-gemm.html) |
| fragment（`mma` 的操作数） | 编译器分配寄存器，`ldmatrix` 按硬件布局填 | 一个 warp 32 个线程的寄存器 | 一条 `mma.sync` 的前后 | [《Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM》](/tensor-core-gemm-from-mma-to-bf16-gemm.html) |
| TMA 的描述符与 mbarrier | host 侧建描述符，kernel 内声明 mbarrier | 描述符在全局内存、kernel 里以常量形式引用，mbarrier 在 shared | 描述符随权重同寿，mbarrier 随一轮流水 | [《Tensor Core GEMM（下）——Hopper 与 CUTLASS》](/tensor-core-gemm-hopper-and-cutlass.html) |
| online softmax 的 $$(m, l)$$ | kernel 自己维护 | 寄存器，跨 warp 汇总时过一趟 shared | 一行或一个 Q 块的扫描过程 | [《按行归约（下）——softmax 与 LayerNorm》](/row-wise-reduction-softmax-and-layernorm.html)<br/>[《Attention Kernel》](/attention-kernels-flashattention-and-pagedattention.html) |
| 量化 scale | 与权重一起由 host 放进 HBM，kernel 内读进寄存器 | HBM → 寄存器 | 与权重同寿 | [《量化 GEMM——W4A16、FP8 与 NVFP4》](/quantized-gemm-w4a16-fp8-and-nvfp4.html) |
| KV cache 的 block | 推理引擎的 block 管理器 | HBM，kernel 经 block table 间接寻址 | 一个请求的生命周期 | [《Attention Kernel》](/attention-kernels-flashattention-and-pagedattention.html) |
| MoE 的 `sorted_token_ids` 与 `expert_ids` | 一个前置的小 kernel 现算 | HBM，grouped GEMM 读它决定每个 tile 用哪份权重 | 一次 MoE 层前向 | [《融合与 MoE——GEMM 之外的 kernel》](/fused-and-moe-kernels.html) |
| fatbin 里的 SASS 与 PTX | nvcc 编译时 | 嵌在可执行文件或 `.so` 里；缺 SASS 时由 driver JIT 并缓存到磁盘 | 随二进制文件，JIT 产物跨进程复用 | [《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html)<br/>[《测试与 benchmark》](/testing-and-benchmarking-a-kernel.html) |
| Triton 的 cubin 与 autotune 结果 | `@triton.jit` 首次调用时编译，`@triton.autotune` 按 key 搜一次 | cubin 缓存在磁盘（`~/.triton/cache/`），autotune 结果只在进程内的字典里 | cubin 跨进程，autotune 结果随进程消失 | [《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html) |

Table: kernel 里的对象各由谁分配、住在哪一级存储、活多久


## 缩写

{% include glossary-table.html series="gpu-kernel-engineering" %}

## 为什么写这个系列？

### AI-Infra 项目里最有价值的贡献落在 kernel 层

看一下 vLLM、SGLang、FlashInfer、PyTorch 的 changelog，性能相关的重大改进大多是某个 kernel 的新实现或优化：一个新的 attention 后端、一个融合的 MoE kernel、一个 FP8 GEMM、一个更快的采样 kernel。这些改动的门槛不在框架知识，而在 GPU 编程本身。

Python 层的调度、内存管理、API 设计当然重要，但贡献者多、竞争密。能写 kernel 的人少，而需求一直在增长——每一代新硬件、每一种新量化格式、每一个新模型结构都需要新的 kernel。

### "GPU 利用率 90%"什么都不说明

`nvidia-smi` 的利用率只说明 GPU 上有 kernel 在跑，不说明它跑得好不好。一个访存模式糟糕的 kernel 可以把 SM 占满、把利用率打到 100%，同时只用到带宽的 10%。要判断一个 kernel 好不好，必须知道：

- 它读写了多少字节，理论上需要多长时间；
- 它做了多少浮点运算，理论上需要多长时间；
- 两者哪个是上界，实际时间离上界差多远；
- 差距来自访存模式、占用率、同步、还是指令发射。

这些问题的答案都在 kernel 内部，需要 Roofline 模型和 Nsight Compute 来回答。这也是本系列贯穿始终的分析框架。

### Triton 降低了门槛，但没有消灭底层

Triton 让写一个融合 kernel 的成本从几百行 CUDA 变成几十行 Python，`torch.compile` 更是完全自动。这会让人觉得手写 CUDA 已经不必要，其实不然：

- Triton 的编程模型本身就是 GPU 执行模型的抽象——不理解 warp、shared memory、coalescing，写不出快的 Triton；
- Triton 的性能上限低于精心手写的 CUDA/CUTLASS，FlashAttention-3、DeepGEMM、vLLM 的量化 GEMM 都不是 Triton 写的；
- Triton 出问题时（性能不如预期、编译失败、数值不对），排查手段是看它生成的 PTX——需要读懂底层。

所以本系列的顺序是：**先用 CUDA 把执行模型建立在直觉上，再用 Triton 看编译器把哪些事情自动化了，最后在 Attention 上两条路线对照**。读者读完后可以按场景选择工具，而不是只会其中一种。

### 现有材料的断层

- **CUDA 官方文档**（Programming Guide、Best Practices）是权威参考，但不是学习路径，也不讲 AI 负载；
- **经典 GPU 编程课程**（PMPP 教材、Udacity CS344）建立了正确的基础，但停留在 2015 年前的硬件，没有 Tensor Core、TMA、Triton；
- **FlashAttention、CUTLASS 的论文和源码**是当前实践的前沿，但假设读者已经是 GPU 编程专家；
- **博客与教程**大多讲单个 kernel 的优化技巧，缺少从硬件到 Attention 的连续路径。

本系列想填补的是从"会写 vector add"到"能读 FlashAttention 源码并写出自己的 attention kernel"之间的那段路。


## 适合哪些读者？

### 理解 PyTorch 运行时、想继续向下的工程师

你已经理解 Tensor 的 stride（《PyTorch 深度实践》的[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)）、Dispatcher 如何找到 CUDA kernel（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)）、Profiler 如何显示 kernel 时间线（[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)），也许还写过一个简单的 CUDA 扩展（[《扩展 PyTorch（上）——C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)）。你想知道的是：**那个 kernel 内部为什么是那个速度，如何让它更快**。

### 准备给 vLLM / SGLang / FlashInfer / PyTorch 贡献 kernel 的开发者

这些项目的 `csrc/` 目录和 Triton kernel 是本系列的源码阅读对象。读完后你应该能读懂它们的 attention、量化、MoE、norm kernel，并按同样的标准写新的。

### 做推理性能优化的工程师

你需要判断一个模型在特定硬件上的瓶颈是哪个 kernel、这个 kernel 离硬件极限有多远、值不值得为它写一个定制实现。本系列的 Roofline 方法和 Nsight Compute 读法是直接工具。

### 做硬件适配的工程师

新硬件（新一代 NVIDIA GPU、AMD、国产加速器）的适配工作，很大一部分是把已有 kernel 移植和重新调优。理解 kernel 为什么这样写，才知道换硬件后哪些假设失效。


## 系列的整体主线

十六篇正文按"从硬件到应用"的顺序推进，同时也是 kernel 复杂度递增的顺序：

| 篇 | 一句话 |
|---|---|
| [GPU 为什么这样设计——硬件结构与 Roofline](/gpu-architecture-and-roofline.html) | 建立分析框架：一段计算理论上最快能多快 |
| [CUDA 编程模型与第一个 kernel](/cuda-programming-model-and-first-kernel.html) | 第一个 kernel 与它的测量 |
| [剖析——从理论下界到 ncu](/kernel-profiling-from-lower-bound-to-ncu.html) | nsys 看 kernel 之间，ncu 看 kernel 里面 |
| [访存合并与 elementwise kernel](/memory-coalescing-and-elementwise-kernels.html) | memory-bound 的极限 |
| [按行归约（上）——共享内存与 reduction](/row-wise-reduction-shared-memory.html) | 256 个部分和怎样合成一个数 |
| [按行归约（下）——softmax 与 LayerNorm](/row-wise-reduction-softmax-and-layernorm.html) | online softmax 与方差怎么算才准 |
| [GEMM——从 naive 到分块](/gemm-from-naive-to-tiled.html) | compute-bound 的极限 |
| [Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM](/tensor-core-gemm-from-mma-to-bf16-gemm.html) | fragment、`ldmatrix` 与一条 `mma` |
| [Tensor Core GEMM（下）——Hopper 与 CUTLASS](/tensor-core-gemm-hopper-and-cutlass.html) | TMA、wgmma、搬算分工与 CuTe |
| [Triton——块级编程与编译器的边界](/triton-block-level-programming.html) | 块级编程与编译器的边界 |
| [Attention Kernel——FlashAttention 与 PagedAttention](/attention-kernels-flashattention-and-pagedattention.html) | FlashAttention 与 PagedAttention |
| [量化 GEMM——W4A16、FP8 与 NVFP4](/quantized-gemm-w4a16-fp8-and-nvfp4.html) | 字节减了、FLOPs 没减，收益落在哪一侧 |
| [融合与 MoE——GEMM 之外的 kernel](/fused-and-moe-kernels.html) | 一层里那七八个小 kernel |
| [测试与 benchmark——证明一个 kernel 又对又快](/testing-and-benchmarking-a-kernel.html) | 容差、容差看不见的错、噪声里的 4% |
| [Kernel DSL 的版图——同一个 GEMM 的九种写法](/kernel-dsl-landscape-one-gemm-nine-ways.html) | 七个决定各由谁做、谁生成 PTX |
| [从 CUDA 到昇腾——用 Ascend C 重写一个算子](/ascend-cann-from-cuda-to-ascend-c.html) | Ascend C 的搬入 / 计算 / 搬出三段与概念映射 |
| [系列总结与通关自测](/gpu-kernel-engineering-series-recap-and-self-test.html) | 把十六篇连起来用 |

Table: 十六篇正文加一篇总结的主题与一句话概括

其中有两个主题各分上下两篇：**按行归约**的上篇讲机制（共享内存、shuffle、六个版本的 reduction），下篇讲用它的算子（softmax 的遍数、online softmax、LayerNorm 的方差）；**Tensor Core GEMM** 的上篇讲一条 `mma` 与 fragment 这一层、能写出 Ampere 上的完整 GEMM，下篇讲同一份代码在 Hopper 上为什么跟不上、以及 TMA / wgmma / 搬算分工与 CUTLASS。两处都是一个主题撑不进一篇，上篇给整个主题的主线与分工，下篇开头承接、小结收尾。

三条交织的线索：

| 线索 | 从硬件到 attention 的演进 |
|---|---|
| 硬件线 | SM 与 warp → 内存层次 → Tensor Core 的 `mma` → Hopper 的 TMA / wgmma → 低精度格式与硬件 scale |
| 方法线 | Roofline → 带宽测量 → nsys 与 ncu 的五组数 → 从数字到改法 → 容差与 benchmark |
| 应用线 | elementwise → norm 与 softmax → GEMM → attention → 量化 GEMM → 融合与 MoE → 一个完整的 decoder layer |

Table: 贯穿 CUDA 十四篇的三条线索

两种写法在系列里的分工：

1. 前九篇的所有 kernel 用 CUDA 写；
2. [《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)用 Triton 把前面的 elementwise、归约与 GEMM 重写一遍；
3. [《Attention Kernel》](/attention-kernels-flashattention-and-pagedattention.html)与[《融合与 MoE》](/fused-and-moe-kernels.html)两种写法并行；
4. [《剖析——从理论下界到 ncu》](/kernel-profiling-from-lower-bound-to-ncu.html)与[《测试与 benchmark》](/testing-and-benchmarking-a-kernel.html)的方法对两者通用；
5. [《Kernel DSL 的版图》](/kernel-dsl-landscape-one-gemm-nine-ways.html)把两种写法与 CUTLASS / CuTe C++、CuTe DSL、FlyDSL、ThunderKittens、Gluon、TileLang、Helion、cuTile 放在同一个 GEMM 上并排；
6. [《从 CUDA 到昇腾》](/ascend-cann-from-cuda-to-ascend-c.html)换一套硬件与语言（Ascend C），用《访存合并与 elementwise kernel》那个算子做概念映射。

CUDA 仍是系列主线。

## 章节结构与分章导读

### 1. GPU 为什么这样设计：硬件结构与 Roofline

开篇建立整个系列的分析框架。它不写任何 kernel，只回答一个问题：**在一块给定的 GPU 上，一段计算理论上最快能多快？**

这一篇会讨论：

- CPU 与 GPU 的设计目标差异：晶体管预算花在缩短单个线程的等待上，还是花在执行单元与寄存器上；
- 硬件怎么组织工作：warp（32 个 lane 一条指令，SIMT）、block（整块分派到一个 SM 的单位）；以及一张硬件层级与编程模型名字（grid / block / thread）的对应图，作为通往[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html)的桥；
- warp 怎样隐藏延迟：分歧、等内存时换一个 warp、调度器每周期挑一个、要多少 warp 才盖得住一次访存、一个 SM 能驻留多少；
- Tensor Core 的位置和它与 CUDA Core 的吞吐差距；
- 内存层次：寄存器、shared memory / L1、L2、HBM，各层的容量、带宽和延迟，以及容量怎样决定分块尺寸；
- Roofline 模型：算术强度、带宽屋顶、算力屋顶、ridge point，以及两个利用率；
- 用 Roofline 判断一个算子是 memory-bound 还是 compute-bound，以及 GEMM 什么时候才真的碰到算力屋顶；
- 硬件代际：Volta 引入 Tensor Core、Ampere 的异步拷贝、Hopper 的 TMA / wgmma / 线程块集群、Blackwell 的 FP4，四代硬件的 ridge 各是多少；本系列以 Ampere 为基线、标注 Hopper 特性。

核心问题是：

> **把 A100 的 312 TFLOPS 和 2 TB/s 放在一起，得到拐点约 156 FLOP/byte。一个 BF16 的 elementwise 加法算术强度是多少？一个 4096×4096 的 GEMM 呢？这决定了后面每一篇的优化目标是什么。[^q1]**

这一篇也会划清本系列的边界：在**系统**层面，一个训练或推理程序的瓶颈可能在 Python 开销、kernel launch、同步等待，也可能在 kernel 本身；本系列只关注 kernel 内部，那里只剩 memory 和 compute 两类瓶颈，但要把它们量化到字节和 FLOP。

### 2. CUDA 编程模型与第一个 kernel

接着讲 CUDA 编程模型本身，写出第一个 kernel，并建立**测量**的习惯。

这一篇会覆盖：

- host 与 device；`__global__`、`__device__`、`__host__`；
- kernel、grid、block、thread；`blockIdx`、`blockDim`、`threadIdx`；索引计算与边界检查；
- block 和 grid 的维度怎么选；一个 block 在硬件上如何被分成 warp；
- 设备内存：`cudaMalloc`、`cudaMemcpy`、`cudaFree`，以及为什么 PyTorch 不直接用它们（Caching Allocator 的存在理由）；
- stream 与 event；kernel launch 的异步语义；`cudaDeviceSynchronize` 的代价；
- 第一次测量：vector add 测出的带宽，与[《GPU 为什么这样设计》](/gpu-architecture-and-roofline.html)算出的下界比，差距分给哪几处；warmup、多次计时、CUDA event、L2 flush；
- 编译：nvcc 做了什么，`-arch=sm_80`、`-gencode`、fatbin 与 JIT，PTX 前向兼容；以及 PTX 与 SASS 里能看到什么；
- warp 的执行方式：分支发散、`__syncwarp`、warp 内的 lockstep 直觉与 Volta 之后独立线程调度的差别；
- 错误处理：`cudaGetLastError`、异步错误为什么在后面才报出来；
- 调试 kernel：`compute-sanitizer` 查越界和漏掉的同步，`cuda-gdb` 停在某个线程上看变量，重现不了时留 GPU core dump。

核心问题是：

> **vector add 的 kernel 只有五行，它跑出了理论带宽的多少？没跑满的部分去了哪里？[^q2]**

这一篇结束时读者会有一个 benchmark 脚手架，后面每一篇的测量都用它；把它做成能进 CI 的回归测试，是[《测试与 benchmark——证明一个 kernel 又对又快》](/testing-and-benchmarking-a-kernel.html)的事。

### 3. 剖析：从理论下界到 ncu

下界是推出来的，实际时间要量出来，两者的差距才是优化的对象。这一篇把 profiler 的读法立在系列前段，后面每一篇遇到「实际比下界慢」都回到这里。

这一篇会覆盖：

- 为什么先算下界再开 profiler：同一个 1.6 TB/s 的 DRAM 吞吐，对 RMSNorm 是「做到头了」，对 4096³ 的 BF16 GEMM 说明在反复读同一份数据；
- nsys 与 ncu 的分工：前者看 kernel 之间，后者看 kernel 里面；
- nsys：给程序打 NVTX 标记、采集、读表，时间线上的空隙从哪来，和 `torch.profiler` 是什么关系；
- ncu 的五组数：Speed of Light（离两条屋顶多远）、Memory Workload（访存请求与 sector）、Warp State（warp 在等什么）、Occupancy（被寄存器、shared 还是 block 数限制）、尾部与执行单元占比，以及怎样定位到源码行；
- 一棵决策树：SOL 任一接近顶就只能减字节；两条都低才是 latency-bound，stall 原因这时才有诊断价值；占用率提不上去时先加 ILP；
- 把决策树用在[《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html)那个 BF16 vector add 上，四步走完一次诊断。

核心问题是：

> **ncu 报告说 occupancy 只有 25%、60% 的 stall 是 long scoreboard，下一步该改什么？[^q3]**

这一篇不含真机 profiler 报告：文中的指标数值是按字节数与硬件参数**推算**出来的参照区间，用来示范读法，不是某次实测的截图。

### 4. 访存合并与 elementwise kernel

第一类 kernel 是 memory-bound 的极限。AI 负载里大部分非 GEMM 算子——激活函数、残差加、dtype 转换、RoPE、掩码——都是 elementwise，把它们写到带宽极限是最基本的功课。

这一篇会覆盖：

- 内存事务：一个 warp 的 32 个线程访问内存时硬件如何合并成 32 B 的 sector；对齐、连续、跨步访问各多付多少；
- 向量化访存：`float4`、`half2`、`__nv_bfloat162`，每线程搬 16 字节；
- 让足够多的读同时在飞：Little's Law 下 A100 需要约 1.2 MB 在飞字节，grid-stride loop 为什么让 grid 大小不必等于元素数；
- 非连续 Tensor：stride 参数怎么传进 kernel，broadcast 怎么处理；ATen 的 TensorIterator 在 host 侧为 kernel 准备了什么；
- 读 ATen 的 elementwise 实现：`aten/src/ATen/native/cuda/CUDALoops.cuh` 里的 `vectorized_elementwise_kernel` 和 `elementwise_kernel`，它们如何在运行时选择向量化路径；多 dtype 的模板化与 `AT_DISPATCH`——运行期 dtype 如何变成编译期类型；
- 融合的动机：三个 elementwise 分开是每元素 16 字节，融合成一个是 8 字节，这是 Inductor 融合全部收益的来源；
- 实践：把一个 BF16 add 从 naive 推到 90% 带宽，最后那 8–10% 为什么拿不到。

核心问题是：

> **一个 elementwise kernel 跑出了 90% 带宽，还有什么可优化的？[^q4]**

### 5. 按行归约（上）：共享内存与 reduction

归约是所有 norm、softmax、loss、统计类算子的核心，也是 FlashAttention 的关键部件。这个主题分上下两篇：上篇讲机制——线程之间怎样交换数据、一个归约最少付多少代价。

这一篇会覆盖：

- 先算下界：8192 行 × 4096 维的 BF16 RMSNorm 读写 128 MiB，A100 上 67 µs；写得不好慢在哪；
- 共享内存：写、等齐、读的三步；静态与动态声明、超过 48 KB 的写法、与 L1 共用 192 KB；`__syncthreads()` 的规则与代价；bank conflict、padding 与 swizzle；
- warp shuffle：`__shfl_*_sync` 家族在寄存器里交换数据，不碰 shared、不需要栅栏；独立线程调度与 `__syncwarp()`；不满的 warp 怎么填 mask；投票、整数硬件归约、cooperative groups；
- reduction 的六个版本：每一版去掉一个代价，从交错寻址到两级 shuffle；
- 原子操作：`atomicAdd` 的代价，以及用原子计数选出最后一个 block 做跨 block 汇总；
- 一行交给一个 block 还是一个 warp：按行长选择，行数很少时怎么办；
- 实践：RMSNorm——FP32 累加、归约模板、残差融合、测试与量级估计；
- 读源码：vLLM 的 `rms_norm_kernel`、PyTorch 的 `BlockReduceSum` 与 `Reduce.cuh`；
- 批不变：浮点加法不满足结合律，host 按行数选 block 大小、行少时把一行切给多个 block，都会让同一行的归约顺序随 batch 变；怎样写一个归约顺序固定的 RMSNorm，代价是什么。

核心问题是：

> **一行 4096 个数由 256 个线程分着加，256 个部分和怎样合成一个数，代价最小？[^q5]**

### 6. 按行归约（下）：softmax 与 LayerNorm

下篇讲用这套机制的两个算子，重点在**遍数**和**数值**：softmax 最少读几遍，方差怎么算才准。

这一篇会覆盖：

- softmax 要扫几遍：为什么先减最大值、三遍的先后、一行放不放得进片上存储；
- online softmax 的推导：维护 $$(m, l)$$，最大值变了就给 $$l$$ 乘一个系数，一遍同时得到两个数；两份状态怎样合并、空状态与 $$-\infty$$ 怎么处理；这正是 FlashAttention 的数学基础；
- 短行：一行一个 warp，三遍都在寄存器里完成，寄存器用量与驻留的权衡；
- 长行：一行一个 block、用 online，什么时候真的省；
- 读 PyTorch 的 `SoftMax.cu`：四条路径与它们的界限，为什么 128256 个 logits 那条路径真的读三遍；
- LayerNorm：两遍公式的相消问题、Welford 递推与两份状态的合并、PyTorch 的 `layer_norm` 怎么做；
- 测试与量级：容差怎么取、边界样例有哪些、估计出的时间是多少。

核心问题是：

> **一行 128256 个 logits，寄存器和共享内存都放不下。softmax 要读几遍？能不能少读一遍？[^q6]**

两篇合起来给出一套写按行归约 kernel 的流程，下篇小结里把它收成一张表。

### 7. GEMM：从 naive 到分块

GEMM 是 compute-bound 的代表，也是所有模型里占比最大的一类 kernel。这一篇在 CUDA Core 上把它从 naive 推到接近 cuBLAS 的七成。

这一篇会覆盖：

- 先算下界：4096³ 的 FP32 GEMM 是 137.4 GFLOP，A100 上 7.0 ms，算术强度 683 远在 ridge 右边；
- v1 每个线程算一个输出：每次乘加配两次全局读，逻辑读取 512 GiB，只有峰值的 1–3%；
- v2 把一块矩阵搬进共享内存：128×128 分块后每个数被用 128 次，读取量降到 4 GiB；
- v3 每个线程算 8×8 个输出：瓶颈从全局内存换到共享内存，寄存器分块把 `LDS` 减少 8 倍；
- v4 换存放方式省寄存器，v5 边搬边算（`cp.async` 的多级流水），v6 处理形状不是整数倍的情况；
- tile 取多大：共享内存容量、寄存器数量与占用率三者的约束；
- 各版本在 Roofline 上的位置对照，以及 $$M$$ 很小时（decode 的 GEMV）为什么分块和 Tensor Core 都帮不上；
- 实践：用 `load_inline` 把 kernel 接到 PyTorch 上测一遍。

核心问题是：

> **一个 4096³ 的 FP32 GEMM，直接写要读多少字节，按 128×128 分块之后要读多少？[^q7]**

### 8. Tensor Core GEMM（上）：从一条 mma 到 BF16 GEMM

Tensor Core 把 BF16 的峰值算力提到 CUDA Core 的 16 倍，ridge 也随之从 10 移到 156。这个主题同样分上下两篇：上篇在 Ampere 上从一条 `mma` 讲到一个完整的 BF16 GEMM。

这一篇会覆盖：

- Tensor Core 做什么：一条 `mma.sync.m16n8k16` 让一个 warp 做 4096 FLOP 的小矩阵乘加，占 Tensor Core 8 个周期；
- fragment：操作数与累加器按硬件规定的布局分散在 32 个线程的寄存器里，每个线程拿哪几个数；
- `ldmatrix`：一次为整个 warp 读 8 行 × 16 字节并分发到正确的线程，代价是共享内存必须按它的访问模式做 XOR swizzle；
- 先算下界：4096³ 的 BF16 GEMM 在 A100 上 0.44 ms；
- 实践：三层 tile（block 128×128、warp 64×32、一条 `mma` 16×8×16），主循环、swizzle、写回，跑到 cuBLAS 的八成；
- 离 cuBLAS 还差什么。

核心问题是：

> **同样是 128×128 的分块，改用 Tensor Core 要换掉 kernel 的哪一部分？[^q8]**

### 9. Tensor Core GEMM（下）：Hopper 与 CUTLASS

下篇把上篇那份代码原样搬到 H100 上，看它卡在哪，然后讲 Hopper 为解决这个问题引入的三件东西，最后说明为什么这一层的代码今天由 CUTLASS 承担。

这一篇会覆盖：

- 两笔账：H100 每个 SM 每周期能做 2048 次乘加、共享内存还是每周期 128 字节，上篇的 warp tile 最多用到三分之二；一条 `mma` 只占 4 个周期，指令发射也排不满；
- TMA：一条指令搬一整段，tensor map 与 mbarrier；
- `wgmma`：直接从共享内存读操作数，形状、descriptor 与异步语义，带宽账重算一遍；
- 分工：有的 warp 只搬、有的只算（warp specialization），两组屏障的时序、寄存器在两拨人之间再分配、两种调度方式；
- 只属于一代的指令：`sm_90a` 与 `f` 后缀，Blackwell 又换了什么；
- CuTe：用一个 Layout 表示「谁拿哪个数」，坐标到偏移、fragment 写成 Layout、切块与交错；
- CUTLASS：把每个决定变成类型参数，2.x 与 3.x 的分层，vLLM 的 Hopper 与 Ampere 实例；
- PyTorch 的 `torch.matmul` 走哪条路，vLLM 为什么还要自己拼 CUTLASS。

核心问题是：

> **上篇的写法原样搬到 H100 上，会卡在哪里？[^q9]**

这一篇没有 Hopper 实测：wgmma 与 TMA 的代码以 CUTLASS 与 vLLM 的实例为准，时间与带宽是按硬件参数推算的。

### 10. Triton：块级编程与编译器的边界

Triton 把线程拿掉，程序员只写「一块数据怎么算」。这一篇把前面写过的 kernel 用 Triton 重写，然后看编译器到底接手了哪些工作、做得怎么样。

这一篇会覆盖：

- 编程模型：`tl.program_id`、`tl.arange`、`tl.load` / `tl.store` 与 mask，块级张量运算；
- 三个 kernel：elementwise、按行归约、matmul 的 Triton 版本，与前面的 CUDA 版对照；
- 留给程序员的三个旋钮：tile 形状、`num_warps`、`num_stages`，以及 `@triton.autotune` 怎样搜；GROUP_SIZE_M 的 swizzle 为什么能把一波的工作集压小；
- 编译器做了什么：从 Python AST 到 TTIR 到 TTGIR，layout 的推断、合并访存、改成边搬边算、错开 bank、插入同步；读生成的 PTX，和手写版对一遍；
- 编译器的边界：哪些场景 Triton 与手写相当，哪些差一截，差距出在循环里的换手、小 $$M$$ 的 tile、指令的先后；
- 生产中的 kernel：vLLM 的 `fused_moe_kernel`、`triton_unified_attention` 与 Inductor 生成的代码长什么样。

核心问题是：

> **代码只剩三分之一，少掉的那些工作是谁做的，做得和手写一样好吗？[^q10]**

### 11. Attention Kernel：FlashAttention 与 PagedAttention

attention 是本系列的目标算子，也是唯一一个在 Roofline 两侧各占一半的算子。

这一篇会覆盖：

- 先算账：序列 4096、head dim 128 时，标准实现物化 $$S$$ 与 $$P$$ 要读写约 132 MiB，FlashAttention 约 66 MiB，重读大多命中 L2；
- FlashAttention：中间结果只活一个 tile，用 online softmax 逐块累加 $$PV$$、最后一次重缩放；
- FlashAttention-2 与 -3 的改动：循环顺序、warp 分工、让 Tensor Core 不停；
- 掩码与变长 batch：因果掩码怎样跳过整块、变长怎样打包；
- prefill 与 decode：同一个公式，两种瓶颈；decode 每步读全部 KV，瓶颈由字节决定；
- decode 怎样读分页的 KV：PagedAttention 的 block table、v1 与 v2 的分工、Flash-decoding 的 split-KV 与合并公式；
- 实现：Triton 版的完整前向与 CUDA 版的核心循环，以及 vLLM 当前在用的后端。

核心问题是：

> **序列长 4096、head dim 128 的 attention，标准实现和 FlashAttention 各要从显存读写多少？[^q11]**

### 12. 量化 GEMM：W4A16、FP8 与 NVFP4

从这一篇开始进入推理系统里那些「不是标准 GEMM」的 kernel。量化只改一个变量——权重或激活的字节数，收益落在 Roofline 的哪一侧完全取决于 $$M$$。

这一篇会覆盖：

- 低精度格式：INT4、E4M3 / E5M2、NVFP4 的位布局与范围，scale 放在哪，累加用什么精度，CUDA 侧的类型与指令；
- 在寄存器里解包 INT4：magic number 的位技巧（`lop3` + `hsub2` + `hfma2`）、BF16 版本的差异、主循环怎样改；
- 为什么 decode 快、prefill 不快：强度随 $$M$$ 变，decode 是字节账、prefill 是指令账，两个交叉点各在哪；
- Marlin：权重重排让 `ldmatrix` 一次装满、stripe 切分与跨 block 归约、流水与小 $$M$$ 的处理，以及 Machete 在 Hopper 上的做法；
- FP8：scale 的三种粒度与位置、128×128 分块、动态量化、Ampere 上没有 FP8 Tensor Core 时怎么办；
- NVFP4：两级 scale 与硬件直接乘 scale；
- 实践：写一个 INT4 GEMV，和谁比对，离 Marlin 还差什么。

核心问题是：

> **一个 INT4 weight-only 的 GEMM，decode 时比 BF16 快 3 倍，prefill 时反而慢。为什么？[^q12]**

### 13. 融合与 MoE：GEMM 之外的 kernel

一层里 GEMM 和 attention 之外还有七八个小 kernel。这一篇先算它们各自该花多久，再回答融合到底省了什么，最后把 FFN 换成 MoE。

这一篇会覆盖：

- 每个小 kernel 该花多久：prefill 与 decode 两种形状下的下界，和 GEMM、attention 放在同一张时间表上；
- 融合省的是往返显存：一行数走一遍、逐对算账（残差 + RMSNorm 从 10 B 降到 8 B，RMSNorm + 量化从 7 B 降到 3 B），整层能快百分之几，以及 vLLM 里谁来做这件事；
- 每个小 kernel 怎样写：SiLU-and-mul、两种 RoPE 配对布局、写 KV cache；
- MoE：一层的流水线、选专家、`moe_align_block_size` 的排队与补齐、grouped GEMM 为什么难跑满；
- 实践：三个 kernel 加一层前向，和 PyTorch eager 的参考实现对照；
- 验收：用 nsys 看这些小 kernel 在时间线上占多少、用 ncu 确认它们贴着带宽。

核心问题是：

> **一层里 GEMM 和 attention 之外还有七八个小 kernel，合并它们能省多少时间？[^q13]**

到这一篇结束，读者手上有一个用自己写的 kernel 跑通的 decoder layer 前向。

### 14. 测试与 benchmark：证明一个 kernel 又对又快

能跑通与能合入之间差的是证明。这一篇回答两件事：怎么证明它是对的，怎么证明它真的更快。

这一篇会覆盖：

- 注册成算子：为什么 `load_inline` 出来的函数对 PyTorch 是黑盒，`TORCH_LIBRARY` 的 C++ 侧与 `register_fake` 的 Python 侧，`opcheck` 查什么，不注册会在哪里 graph break；
- 一份代码跑几代 GPU：`__CUDA_ARCH__` 条件编译与 `-gencode` 的编译期选择，运行期按 compute capability 选实现与 fallback；
- 和参考实现比：参考实现怎么写（同一份输入转 FP32、用基本算子算、再转回来）、容差怎么取（BF16 一格 0.78%，默认 1.6% 够用）、误差落在哪些位置、边界清单（0 行、很小和不整齐的宽度、不连续输入）、测试文件长什么样；
- 容差看不见的错：多读一个数在 $$d = 4096$$ 时只差 0.01%，在行间空隙里填 1e4 就藏不住；多读了但没用上的、竞争、没初始化，都要靠 compute-sanitizer，而且要关掉 PyTorch 的缓存分配器；
- 测准一个数：五个噪声来源、空跑与冲 L2、计时范围、取中位数、算出离带宽上限多远；
- 比较两个数：和谁比、测几次才敢说快了 4%（单次抖动 2% 时每版只测一次有 15% 的机会误报）、脚本与 CI 的阈值。

核心问题是：

> **测试全部通过，kernel 仍然读越了界；比原来快 4%，也可能只是噪声。怎样证明一个 kernel 又对又快？[^q14]**

### 15. Kernel DSL 的版图：同一个 GEMM 的九种写法

[《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)的决策树只有两片叶子：Triton，或者手写 CUDA / CUTLASS。两者之间这几年多了一层写法。vLLM v0.35.0 一个仓库里就同时有五种：`csrc/` 的 CUDA C++、CUTLASS C++ 的 scaled GEMM、CuTe DSL 写的线性层 kernel、几百个 `@triton.jit`、TileLang 写的 mHC。这一篇用同一个 BF16 GEMM 把九种写法放在一起。

这一篇会覆盖：

- 一个 Tensor Core GEMM 要做的七个决定：block tile、线程映射、global → shared 搬运、swizzle、fragment、`mma` 与 warp 排布、流水；CUDA C++ 七个全部手写，当基准；
- 写到线程与布局这一层：CUTLASS / CuTe C++ 把决定写成类型、`CollectiveBuilder` 按架构补齐；CuTe DSL 与 AMD 上的 FlyDSL 是同一套 Layout 换成 Python；ThunderKittens 把布局与 swizzle 封进 tile 类型，warp 分工与流水仍然手写；
- 写到块这一层：Triton 只留三类数；Gluon 用同一个编译器但把 layout、共享内存、异步拷贝写回源码；TileLang 把存储层级、线程数与流水级数写进源码、布局由推断得出并可手动改；Helion 连 tile 大小都交给 autotuner；cuTile 只给 tile 形状和几个编译提示；
- 九种写法并排：七个决定各由谁做，换来什么、锁定什么；
- 什么时候编译：谁生成 PTX（C++ 前端、MLIR、LLVM、Tile IR），JIT 与 AOT 各自的代价；
- 怎么选：按硬件覆盖、要不要编译器没暴露的结构、团队情况，并算上每多一种写法的工程成本。

核心问题是：

> **同一个 GEMM，换一种写法，程序员要亲手做的决定少了哪些、交给了谁？这九种写法各由谁生成 PTX、什么时候编译、换来什么、锁定什么，一个新 kernel 该用哪一种？[^q15]**

实践是对照读各项目的官方示例；本篇没有 GPU 实测，不比较各写法的速度。

### 16. 从 CUDA 到昇腾：用 Ascend C 重写一个算子

最后一篇正文把前面建立的编程模型挪到另一套硬件上，看哪些部分是 CUDA 特有的、哪些是 GPU 类加速器共有的。国内集群里昇腾已有相当规模，框架层能屏蔽大部分差异，算子层屏蔽不掉。

这一篇会覆盖：

- CANN 的分层与 CUDA 工具链的对照：Ascend C ↔ CUDA C++、AscendCL ↔ CUDA 运行时、msprof ↔ Nsight、`torch_npu` ↔ PyTorch CUDA 后端；Kernel 直调与框架接入两条路，后者从一次 Python 调用一直跟到 AI Core；
- AI Core 的结构：Scalar / Vector / Cube 三类计算单元，耦合模式与分离模式各覆盖哪些型号、融合算子的中间结果落在哪，核内的存储层次（L1、L0A/L0B/L0C、Unified Buffer）与 MTE 搬运单元；
- 一个 Add 算子的全文逐段读：先看数据怎么切，再读 `Init` 的多核切分与 buffer 预分配、`Process` 的 `CopyIn / Compute / CopyOut` 三段；
- `TPipe`、`TQue`、`LocalTensor`：核内空间的分配与段间的执行序约束（`EnQue` / `DeQue` 各挡住哪一种依赖），以及为什么 `TQue` 既不是 warp 也不是 stream；
- 切分：`blockDim` 为什么是"用几个核"、核内分块的容量约束、双缓冲为什么**可能**让搬运与计算重叠而不保证更快、官方样例回避的尾块与对齐；
- host 侧：AscendCL 与 CUDA 运行时的逐行对照，tiling 为什么放在 host，CPU 调试 / 仿真 / 真机三种运行模式各能回答什么；
- 从 Add 到 Matmul：Cube 的数据流、分形排布、`TCubeTiling` 与 `Matmul` 高阶 API 和 CUTLASS 模板参数的类比；
- 一张 CUDA ↔ Ascend C 的概念映射总表，分成一对一、要改写、没有对应物三类，加一份迁移清单；
- 昇腾上的其他写法：triton-ascend、TileLang 与 CATLASS 各覆盖到哪一层；
- CANN 9.2 之后变了什么：`blockDim` 改叫 `numBlocks`、`QuePosition` 改叫 `TPosition`、单文件 `.asc` 与新的编译方式，以及为 Ascend 950 架构新增的 SIMT 编程模型——昇腾上现在也有 `threadIdx`。

核心问题是：

> **把[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)的 elementwise kernel 迁到昇腾上，哪些概念一对一映射、哪些没有对应物？为什么 Ascend C 要你显式写出搬入、计算、搬出三段，而 CUDA 不用？[^q16]**

本篇是独立对照篇，不是双硬件教程：只写一个 elementwise 算子，GEMM 只点到 Cube 与高阶 API 的入口；昇腾的代际谱系、多卡通信、昇腾侧的 FlashAttention 都不在范围内。写作环境没有 CANN 与昇腾硬件，因此文中不含真机性能数字，只给机制与应该怎么测。

实践：原样收录官方 Add 样例（CANN 8.0.0 配套的 `v0.2-8.0.0.beta1`），补一个确定性输入生成器、一个严格的逐元素验证器和一个可在普通 CPU 上运行的 NumPy 分块账本，见配套工程 [`ai-learning-labs/gpu-kernel-engineering/ascend-add`](https://github.com/arganzheng/ai-learning-labs/tree/main/gpu-kernel-engineering/ascend-add)；有 CANN 时按 README 跑 CPU 调试 / 仿真 / 真机三种模式。

### 17. 系列总结与通关自测

最后一篇不讲新内容：把十六篇正文压成一张「问题 → 结论 → 必记数字」的表并逐篇回顾——上面每篇导读末尾抛出的问题在那里逐条作答——拎出贯穿全系列的几条线与常见误区，然后给一套三段式通关自测：判断与计算、跨篇综合、面试题，答案各自折叠，附「读过 / 掌握 / 能教人」的判据。各篇末尾的自测检验的是一篇读懂了没有，这一篇检验的是十六篇能不能连起来用；读完正文再做。

## 贯穿全系列的实践线

系列的练手项目是**一个 Transformer decoder layer 的 kernel 全集**。选它是因为它覆盖了 LLM 推理里所有主要的 kernel 类型，而且体量足够小，每个 kernel 都能单独讨论：

| 篇 | kernel | 内容 |
|---|---|---|
| [《CUDA 编程模型与第一个 kernel》](/cuda-programming-model-and-first-kernel.html) | benchmark 脚手架 | 事件计时 · warmup · L2 flush |
| [《剖析——从理论下界到 ncu》](/kernel-profiling-from-lower-bound-to-ncu.html) | 一次完整诊断 | nsys 打标记 · ncu 五组数 · 决策树 |
| [《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html) | elementwise | residual add · 激活 · dtype cast，推到 90% 带宽 |
| [《按行归约（上）——共享内存与 reduction》](/row-wise-reduction-shared-memory.html) | RMSNorm | 六个版本的 reduction · FP32 累加 · 残差融合 |
| [《按行归约（下）——softmax 与 LayerNorm》](/row-wise-reduction-softmax-and-layernorm.html) | softmax · LayerNorm | online softmax · 短行与长行两条路 · Welford |
| [《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html) | SGEMM | 六个版本，到 cuBLAS 的 70–80% |
| [《Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM》](/tensor-core-gemm-from-mma-to-bf16-gemm.html) | BF16 Tensor Core GEMM | `mma.sync` · `ldmatrix` · swizzle，到 cuBLAS 的 80%+ |
| [《Tensor Core GEMM（下）——Hopper 与 CUTLASS》](/tensor-core-gemm-hopper-and-cutlass.html) | Hopper 的同一个 GEMM | TMA · wgmma · 搬算分工（以 CUTLASS 与 vLLM 的实例为准） |
| [《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html) | 以上三类的 Triton 版本 | 三个旋钮 · 读生成的 PTX · 性能对照 |
| [《Attention Kernel》](/attention-kernels-flashattention-and-pagedattention.html) | FlashAttention 前向 | 因果掩码 · GQA · Triton 完整版 + CUDA 核心循环 |
| [《量化 GEMM——W4A16、FP8 与 NVFP4》](/quantized-gemm-w4a16-fp8-and-nvfp4.html) | INT4 GEMV | 寄存器里解包 · 和谁比对 · 离 Marlin 差什么 |
| [《融合与 MoE——GEMM 之外的 kernel》](/fused-and-moe-kernels.html) | RoPE · SiLU-mul · fused norm · 写 KV | 组装成完整 layer 前向 |
| [《测试与 benchmark》](/testing-and-benchmarking-a-kernel.html) | 把上面的 kernel 做成能合入的样子 | `TORCH_LIBRARY` · `opcheck` · compute-sanitizer · CI 阈值 |
| [《Kernel DSL 的版图》](/kernel-dsl-landscape-one-gemm-nine-ways.html) | 同一个 BF16 GEMM 的九种写法 | 七个决定由谁做 · 编译路径 · 选型（无 GPU 实测） |
| [《从 CUDA 到昇腾》](/ascend-cann-from-cuda-to-ascend-c.html) | 同一个 elementwise 的 Ascend C 版 | 搬入 / 计算 / 搬出三段 · 队列深度 · 概念映射 |

Table: 练手项目：decoder layer 各 kernel 的分篇安排

到《融合与 MoE》结束，读者手上有一个用自己写的 kernel 跑通的 decoder layer 前向，可以和 PyTorch eager 对照正确性、和 `torch.compile` 对照性能。它不是一个可用的推理引擎，但每一个 kernel 都能拿出来单独测、单独优化、单独讨论离 Roofline 有多远。

与它平行的源码阅读线：

| 篇 | 项目 | 文件 |
|---|---|---|
| [《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html) | ATen | `native/cuda/CUDALoops.cuh`<br/>`native/cuda/Loops.cuh`<br/>`native/cuda/MemoryAccess.cuh` |
| [《按行归约（上）——共享内存与 reduction》](/row-wise-reduction-shared-memory.html) | ATen<br/>vLLM | `native/cuda/Reduce.cuh`<br/>`csrc/layernorm_kernels.cu` |
| [《按行归约（下）——softmax 与 LayerNorm》](/row-wise-reduction-softmax-and-layernorm.html) | ATen | `native/cuda/SoftMax.cu`<br/>`native/cuda/layer_norm_kernel.cu` |
| [《GEMM——从 naive 到分块》](/gemm-from-naive-to-tiled.html) | CUTLASS<br/>PyTorch | `examples` 的 SGEMM<br/>cuBLAS 调用路径 `native/cuda/Blas.cpp` |
| [《Tensor Core GEMM（下）——Hopper 与 CUTLASS》](/tensor-core-gemm-hopper-and-cutlass.html) | CUTLASS<br/>vLLM | `include/cutlass/gemm/{device,kernel,collective}`<br/>`csrc/libtorch_stable/quantization/w8a8/cutlass/` |
| [《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html) | Triton<br/>vLLM<br/>Inductor | `python/tutorials`<br/>`model_executor/layers/fused_moe/fused_moe.py`<br/>生成的 kernel |
| [《Attention Kernel》](/attention-kernels-flashattention-and-pagedattention.html) | flash-attention<br/>vLLM<br/>FlashInfer | `csrc/flash_attn/src`<br/>`csrc/attention/`、`attention/ops/triton_unified_attention.py`<br/>`include/flashinfer/attention/` |
| [《量化 GEMM——W4A16、FP8 与 NVFP4》](/quantized-gemm-w4a16-fp8-and-nvfp4.html) | vLLM | `csrc/quantization/{marlin,gptq_marlin,machete,fp8}/`<br/>`csrc/quantization/fp4/` |
| [《融合与 MoE——GEMM 之外的 kernel》](/fused-and-moe-kernels.html) | vLLM | `csrc/activation_kernels.cu`<br/>`csrc/pos_encoding_kernels.cu`<br/>`csrc/cache_kernels.cu`、`csrc/moe/` |
| [《测试与 benchmark》](/testing-and-benchmarking-a-kernel.html) | vLLM | `csrc/torch_bindings.cpp`<br/>`vllm/_custom_ops.py`<br/>`tests/kernels/` |
| [《Kernel DSL 的版图》](/kernel-dsl-landscape-one-gemm-nine-ways.html) | CUTLASS<br/>TileLang<br/>ThunderKittens<br/>vLLM | `examples/python/CuTeDSL/`、`examples/48_hopper_warp_specialized_gemm`<br/>`examples/gemm/example_gemm.py`、`tilelang/engine/phase.py`<br/>`kernels/gemm/`<br/>`vllm/model_executor/layers/mhc.py` |
| [《从 CUDA 到昇腾》](/ascend-cann-from-cuda-to-ascend-c.html) | Ascend/samples<br/>vllm-ascend | `operator/ascendc/0_introduction/3_add_kernellaunch/`<br/>`11_matmul_kernellaunch/`<br/>`csrc/kernels/`、`vllm_ascend/` |

Table: 各篇平行的源码阅读线


## 前置要求与说明

### 前置要求

- 理解 PyTorch 运行时的基本结构：Tensor 的 shape/stride/dtype、算子如何分发到 CUDA 实现、Profiler 显示的 kernel 时间线是什么；最好写过一个简单的 CUDA 扩展；
- 知道 memory-bound 与 compute-bound 的区别，用过 `torch.profiler` 或 Nsight Systems 看过 kernel 时间线；
- 能写 C++：模板、RAII、lambda；
- 线性代数基础：矩阵乘法、softmax 的定义；
- 一块可用的 NVIDIA GPU：**Ampere（sm_80，如 A100、RTX 30 系）或更新**；Hopper 专属内容（wgmma、TMA、FlashAttention-3）以源码阅读为主，明确标注。

不要求：

- 写过 CUDA；
- 了解 CUTLASS 或 Triton；
- 了解 FlashAttention 的原理。

### 硬件与版本基线

硬件以 **A100 SXM 80GB** 为默认分析对象（约 2.0 TB/s，BF16 Tensor Core 约 312 TFLOPS dense，ridge 156），Hopper 特性随文标注 **H100 SXM 80GB** 的数字（3.35 TB/s，BF16 989 TFLOPS，FP8 1979 TFLOPS，ridge 295）。文中给出的带宽和算力是公开**标称值**的近似，实测会因型号、频率和功耗设置而异。

**本系列没有 GPU 实测数据**：时间要么是推导出的理论下界，要么明确标明是估计或推算，profiler 报告里的数值是按字节数与硬件参数算出的参照区间。

软件全系列钉同一组版本：

| 软件 | 版本 |
|---|---|
| PyTorch | v2.14.0 |
| Triton（含 Gluon） | v3.8.0 |
| CUTLASS（含 CuTe C++） | v4.7.1 |
| CUDA Toolkit | 13.2.1 |
| vLLM | v0.35.0 |
| FlashAttention | v2.8.3.post2 |

Table: 全系列统一的版本

少数地方另钉，都在原处写明原因：[《Attention Kernel》](/attention-kernels-flashattention-and-pagedattention.html)读的 `paged_attention` 取自 vLLM v0.24.0（v0.35.0 已经把它删掉，但这段代码仍是理解分页读取的最好材料）；[《Kernel DSL 的版图》](/kernel-dsl-landscape-one-gemm-nine-ways.html)的九种写法各有各的版本，那一章自己列了一张表（CuTe DSL 4.8.0、TileLang 0.1.12、Helion 1.4.0、ThunderKittens 2.0 的 commit `41f4c2a`、cuTile 随 CUDA Toolkit 13.2）；[《从 CUDA 到昇腾》](/ascend-cann-from-cuda-to-ascend-c.html)的文档按 CANN 9.2.1，逐段读的样例源码停在 CANN 8.0.0 配套的那一版，框架接入那条路读 `vllm-ascend` v0.35.0rc1。

版本敏感处随文标注：Triton 对 Hopper / Blackwell 特性的支持进度、`AT_DISPATCH_V2`、vLLM attention 后端的默认选择、CANN 9.2 改掉的那批名字。

### 关于 AMD 与其他硬件

本系列以 NVIDIA CUDA 为主线：前十五篇的所有代码、硬件数字与 profiler 指标都是 CUDA 侧的。

ROCm/HIP 的编程模型与 CUDA 高度对应（wavefront 64 vs warp 32、LDS vs shared memory、MFMA vs mma），Triton 对 AMD 的支持也在推进；[《Kernel DSL 的版图》](/kernel-dsl-landscape-one-gemm-nine-ways.html)把 AMD 上与 CuTe DSL 同类的 FlyDSL 放进了九种写法里。正文会在相关位置提及差异，但不单独成篇。

国产加速器以**一篇独立对照篇**的形式进入系列：[《从 CUDA 到昇腾——用 Ascend C 重写一个算子》](/ascend-cann-from-cuda-to-ascend-c.html)用昇腾的 Ascend C 重写[《访存合并与 elementwise kernel》](/memory-coalescing-and-elementwise-kernels.html)那个 elementwise 算子，目的是把 CUDA 特有的概念和加速器共有的概念分开，不是把系列改写成双硬件教程。它只讲编程模型，不含真机性能数字（写作环境没有昇腾硬件），也不涉及昇腾的代际谱系与多卡通信。其他国产加速器不在范围内。


## 章节目录

1. [GPU 为什么这样设计——硬件结构与 Roofline](/gpu-architecture-and-roofline.html)
2. [CUDA 编程模型与第一个 kernel](/cuda-programming-model-and-first-kernel.html)
3. [剖析——从理论下界到 ncu](/kernel-profiling-from-lower-bound-to-ncu.html)
4. [访存合并与 elementwise kernel](/memory-coalescing-and-elementwise-kernels.html)
5. [按行归约（上）——共享内存与 reduction](/row-wise-reduction-shared-memory.html)
6. [按行归约（下）——softmax 与 LayerNorm](/row-wise-reduction-softmax-and-layernorm.html)
7. [GEMM——从 naive 到分块](/gemm-from-naive-to-tiled.html)
8. [Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM](/tensor-core-gemm-from-mma-to-bf16-gemm.html)
9. [Tensor Core GEMM（下）——Hopper 与 CUTLASS](/tensor-core-gemm-hopper-and-cutlass.html)
10. [Triton——块级编程与编译器的边界](/triton-block-level-programming.html)
11. [Attention Kernel——FlashAttention 与 PagedAttention](/attention-kernels-flashattention-and-pagedattention.html)
12. [量化 GEMM——W4A16、FP8 与 NVFP4](/quantized-gemm-w4a16-fp8-and-nvfp4.html)
13. [融合与 MoE——GEMM 之外的 kernel](/fused-and-moe-kernels.html)
14. [测试与 benchmark——证明一个 kernel 又对又快](/testing-and-benchmarking-a-kernel.html)
15. [Kernel DSL 的版图——同一个 GEMM 的九种写法](/kernel-dsl-landscape-one-gemm-nine-ways.html)
16. [从 CUDA 到昇腾——用 Ascend C 重写一个算子](/ascend-cann-from-cuda-to-ascend-c.html)
17. [系列总结与通关自测](/gpu-kernel-engineering-series-recap-and-self-test.html)


## 最终目标

读完这套系列之后，面对任何一个 GPU kernel——无论是自己写的、PyTorch 里的、还是 vLLM PR 里的——读者应该能够回答：

| 问题 | 看什么 |
|---|---|
| 它读写多少字节、做多少 FLOP？ | Roofline 上的位置 |
| 它理论上最快多少？实际多少？ | 带宽 / 算力利用率 |
| 差距来自哪里？ | Nsight Compute 的指标 |
| 访存模式对不对？ | 合并、向量化、bank conflict |
| 线程协作方式对不对？ | shared memory、shuffle、同步 |
| 用上 Tensor Core 了吗？用对了吗？ | mma 指令、fragment 布局、流水 |
| 换低精度能省多少？ | 字节减了、FLOPs 没减，看 $$M$$ 落在 ridge 哪一侧 |
| 用 Triton 写会怎样？ | 编译器能自动化到哪一层 |
| 换一种 DSL 写会怎样？ | 七个决定各交给了程序员、库还是编译器 |
| 它在别的架构上会怎样？ | 多架构与 fallback |
| 怎么证明它是对的、没变慢？ | 参考实现、容差、compute-sanitizer、benchmark |

Table: 读完 GPU kernel 系列后应能回答的问题

最终目标是三种能力：

1. **阅读能力**：读懂 ATen、vLLM、FlashAttention、CUTLASS 中的 kernel 源码，理解每个设计决定的原因；
2. **诊断能力**：面对一个慢的 kernel，用数字而不是猜测定位它的瓶颈；
3. **实现能力**：为一个新的算子、新的量化格式或新的硬件写出接近硬件极限的 kernel，并把它以可合入的质量交付。

这是 AI-Infra 执行平面的最底层，也是贡献者最稀缺的一层。

[^q0]: 快慢由两个上限之一决定：**memory-bound** 时时间 = 搬运字节数 / 带宽，**compute-bound** 时时间 = FLOPs / 峰值算力，分界是硬件的算术强度拐点（A100 的 BF16 约 156 FLOP/byte）；一个 kernel 的算术强度低于拐点就只能靠少搬字节（融合、复用 shared memory、向量化访存、避免非合并访问、换低精度），高于拐点才靠 Tensor Core、流水与指令级并行。写到接近极限的方法是**先算后写**：用 Roofline 算出这个 kernel 的理论下界，用 profiler 量出实际带宽 / 算力利用率，差距在哪就修哪——系列按 elementwise（带宽 90%+）、按行归约、GEMM（分块、shared memory、Tensor Core、边搬边算）、attention（online softmax 与 tiling）、量化 GEMM、融合与 MoE 逐类演示，再用 Triton 和另外八种写法把同一组 kernel 重写一遍。
[^q1]: BF16 加法：每个元素读 2 个输入、写 1 个输出，共 6 字节，做 1 次 FLOP，算术强度 $$1/6\approx 0.17$$ FLOP/byte——比拐点 156 低三个数量级，彻底 memory-bound，优化目标只能是把带宽用满。$$4096\times4096$$ 的 BF16 GEMM：$$2\cdot4096^3\approx 1.37\times10^{11}$$ FLOPs，读写三个矩阵 $$3\cdot4096^2\cdot2 \approx 1.0\times10^8$$ 字节，算术强度约 **1365 FLOP/byte**——远高于拐点，compute-bound，优化目标是喂饱 Tensor Core（分块复用、边搬边算、指令级并行）。所以后面每一篇的目标不同：elementwise 与归约看带宽利用率，GEMM 与 attention 看算力利用率，attention 的特殊之处是 naive 实现因为 $$T^2$$ 的中间矩阵从 compute-bound 退化成 memory-bound，FlashAttention 用 tiling 把它拉回来。详见[《GPU 为什么这样设计》的「Roofline 与硬件代际」一章](/gpu-architecture-and-roofline.html#六roofline-与硬件代际)。
[^q2]: $$n = 2^{28}$$ 个 float 的 `c = a + b` 读两个写一个共 3 GiB，A100 的下界约 1.61 ms；五行 kernel 估计跑 1.8–2.0 ms，即标称带宽的 **80–90%**。没跑满的部分分四处，按影响排序：DRAM 的刷新、行切换与读写转向让可达带宽只有标称值的 87–92%；每线程只搬 4 字节，在飞的请求不够多；kernel launch 的延迟与最后一波填不满所有 SM 的尾部；以及计时本身——用 CPU 时钟量到的是异步 launch 的提交时间，必须改用 CUDA event。详见[《CUDA 编程模型与第一个 kernel》的「第一次测量」一章](/cuda-programming-model-and-first-kernel.html#六第一次测量)。
[^q3]: 先别改，这两个数字单独看不说明问题，判断顺序是四步。**第一步看 Speed of Light**：Memory 已经在 80% 以上说明带宽用满了，25% 与 60% 都是正常结果（寄存器分块的 GEMM 常态就是低占用率 + 高指令级并行），只能去减字节；两条都低（40% 以下）才是 latency-bound，stall 原因这时才有诊断价值。**第二步看占用率被什么限制**：寄存器（`__launch_bounds__`、减少每线程的数据量）、shared（缩小 tile 或改动态 shared）、还是 block 太少（切得更细或用 grid-stride）。**第三步不论如何先加指令级并行**：让每个 warp 多发几条互不依赖的读、每条读多搬几倍字节，memory-bound 靠在飞字节数压满带宽，不是靠线程数。**第四步改一处测一次**。前提是先算下界：同一个 1.6 TB/s，对 RMSNorm 是「做到头了」，对 4096³ BF16 GEMM 则说明在反复读同一份数据。详见[《剖析——从理论下界到 ncu》的「从数字到改法」一章](/kernel-profiling-from-lower-bound-to-ncu.html#五从数字到改法)。
[^q4]: 没有了，要么融合，要么少做：90% 已经贴着 DRAM 87–92% 的物理上限，kernel 内部几乎没有余地。剩下的工作只有两件。一是确认没有隐藏的浪费——一个 warp 的 32 个地址是否落在最少的 32 B sector 里（AoS 结构体、最内维 stride 不为 1、未对齐都会多付 sector）、是否每线程 16 字节向量化、在飞字节数是否够（A100 约 1.2 MB，128-bit 加载下每 SM 至少约 22 个 warp）。二是让 kernel 消失——三个 elementwise 分开算每元素 16 B，融合成一个只要 8 B，也可以合进前后的 GEMM 或归约，这是 Inductor 融合全部收益的来源。详见[《访存合并与 elementwise kernel》的「融合：90% 之后」一章](/memory-coalescing-and-elementwise-kernels.html#七融合90-之后)。
[^q5]: 用两级 shuffle。每个 warp 先在自己的 32 个线程之间用 `__shfl_xor_sync` 合并，5 步得到 1 个数，不用栅栏；8 个 warp 的 8 个数写进共享内存，`__syncthreads()` 等齐一次，第一个 warp 读回来再 shuffle 一次。跨 warp 只能通过共享内存交换数据，这样把交换的量压到每个 warp 一个 float。如果每合并一级都让整个 block 等齐，256 个线程要等 8 次；如果每个线程都用原子加，就要排队，浮点结果还不可复现。$$d \le 1024$$ 时甚至可以一行一个 warp，零共享内存、零栅栏。详见[《按行归约（上）——共享内存与 reduction》的「reduction 的六个版本」一章](/row-wise-reduction-shared-memory.html#五reduction-的六个版本)。
[^q6]: 先减最大值再求指数和，按公式写要读三遍：求 $$m$$、求 $$l$$、写 $$y$$。行放得进寄存器或共享内存时，三遍里只有第一遍碰 HBM；128256 个 BF16 是 250.5 KiB，寄存器和共享内存都放不下，就真的要读三次，PyTorch v2.14.0 正是这样。online softmax 维护 $$(m, l)$$，最大值变了就给 $$l$$ 乘一个系数，一遍同时得到两个数，于是减到两次。剩下的一次用来写 $$y$$，省不掉，除非输出也能边算边修正——那就是 FlashAttention 的做法。详见[《按行归约（下）——softmax 与 LayerNorm》的「online softmax」一章](/row-wise-reduction-softmax-and-layernorm.html#三online-softmax一遍求出最大值与指数和)。
[^q7]: 直接写，每次乘加都要从显存读两个数，$$2 \times 4096^3 \times 4$$ 字节 = **512 GiB**，算术强度 0.25，只能跑到峰值的 1–3%。按 128×128 分块，$$A$$ 的每个数搬进共享内存后被 128 个输出用到，$$B$$ 也是，读取量降到 $$MNK(1/128 + 1/128) \times 4$$ 字节 = **4 GiB**，少 128 倍，算术强度 32，过了 FP32 的 ridge 10。此时瓶颈换成共享内存：一线程一输出时每次 FMA 要两条 `LDS`，每 SM 每周期 128 B 的 shared 带宽成了 25% 的天花板；寄存器分块减的正是这个——8×8 外积读 16 个数做 64 次 FMA，`LDS` 少 8 倍。六个版本依次从 1–3% 走到 70–80%，cuBLAS 是 85–95%。详见[《GEMM——从 naive 到分块》的「v2：把一块矩阵搬进共享内存」一章](/gemm-from-naive-to-tiled.html#四v2把一块矩阵搬进共享内存)。
[^q8]: 换掉最里面一层，外面两层不动。累加器从「每个线程 8×8 个输出」变成「每个 warp 64×32 个，按硬件规定分给 32 个线程」——这就是 **fragment**；从共享内存装进寄存器改用 `ldmatrix`；乘加改用 `mma.sync.m16n8k16`；写回按同样的规定算行列。必须关心 fragment 的布局，是因为一条 `mma` 占 Tensor Core 8 个周期、其间只能发约 8 条其他指令：用普通 `LDS` 去凑这个布局要十几条指令还带大量 bank conflict，会把 Tensor Core 饿死。`ldmatrix` 一次为整个 warp 读 8 行 × 16 字节并分发到正确的线程，代价是共享内存必须按它的访问模式做 XOR swizzle，否则 64 B 行 4 路、128 B 行 8 路冲突。一个 block 管 128×128、沿 $$K$$ 分段轮转这两层都不变。详见[《Tensor Core GEMM（上）——从一条 mma 到 BF16 GEMM》的「fragment：每个线程拿哪几个数」一章](/tensor-core-gemm-from-mma-to-bf16-gemm.html#三fragment每个线程拿哪几个数)。
[^q9]: 卡在共享内存和指令发射。H100 每个 SM 每周期能做 2048 次乘加，是 A100 的两倍，共享内存还是每周期 128 字节。上篇 64×32 的 warp tile 要 192 B/周期才喂得满，最多用到三分之二。一条 `mma` 只占 4 个周期，中间剩 3 个空位，而编译结果每条要配 2.2 条别的指令，也很勉强。Hopper 的三件东西正是针对这两处：TMA 让一条指令搬一整段、把地址计算从线程手里拿走；`wgmma` 直接从共享内存读操作数，不必先装进寄存器；warp 特化把线程分成只搬和只算两拨，各自的寄存器按需分配。详见[《Tensor Core GEMM（下）——Hopper 与 CUTLASS》的「Ampere 的写法为什么跟不上 H100」一章](/tensor-core-gemm-hopper-and-cutlass.html#二ampere-的写法为什么跟不上-h100)。
[^q10]: 编译器做的，主要在 TTGIR 这一层：给每块数定下哪个线程拿哪几个、合并访存、把循环改成边搬边算、错开 bank、插入同步。拿 128×128×32 的 tile 对比编译结果，Triton 每个 warp 管 64×64，每条 `ldmatrix` 供 4 条 `mma`，写回每次 16 字节，都好过本系列的手写版。和专家手写的差距出在三处：循环里的换手（warp 特化与流水的精细控制）、小 $$M$$ 的 tile 选择、指令的先后。所以 Triton 在 memory-bound 的 elementwise 与归约上与手写相当，matmul 在大形状上到 cuBLAS 的 80–95%，decode 那种 $$M = 16$$ 的形状只有约 60%。值得手写的是四类场景：占端到端 30% 以上的热点 GEMM 与 attention、需要特殊指令、需要压榨 Hopper / Blackwell 特性、需要跨 block 协作；其余场景少掉的代码量比那点差距值钱。详见[《Triton——块级编程与编译器的边界》的「编译器的边界」一章](/triton-block-level-programming.html#六编译器的边界)。
[^q11]: $$N = 4096$$、$$d = 128$$、单 head BF16：标准实现物化 $$S$$ 与 $$P$$ 两个 $$N^2$$ 矩阵，各写一次读一次，合计约 **132 MiB**，而 FLOPs 只有 $$4N^2d = 8.6$$ GFLOP，$$I \approx 62$$，落在字节一侧（约 69 µs）。FlashAttention 分块后 $$Q$$ 读、$$O$$ 写各 1 MiB，$$K$$、$$V$$ 各重读 $$N / B_r$$ 次（$$B_r = 128$$ 时 32 次、64 MiB），共约 **66 MiB**，而且重读大多命中 L2，真实 HBM 流量接近 4 MiB——$$S$$、$$P$$ 只存在于共享内存与寄存器里，靠 online softmax 逐块累加，于是变成 compute-bound（约 28 µs）。decode 时 Llama-3-8B 每 token 的 KV 是 **128 KiB**，每个 K/V 元素只参与 $$g = 4$$ 次 FLOP，彻底由字节决定：一步的下界是（权重字节 + $$B \times s \times 128$$ KiB）/ 带宽，$$B \times s$$ 超过约 131k 时 KV 项才开始超过权重项。所以 decode attention 的目标是带宽利用率——split-KV 填满 SM，分页只改地址不改字节，减字节只能靠 GQA 与 KV 量化。详见[《Attention Kernel》的「先算账」一章](/attention-kernels-flashattention-and-pagedattention.html#二先算账时间花在搬中间结果上)。
[^q12]: decode 时 $$M$$ 是 batch，每读一字节只算几十次，低于 A100 的拐点 156，时间就是读权重的时间。Llama-3-8B 每步读的权重从 15.0 GB 降到 4.65 GB（输出层不量化），所以快 **3.2 倍**。prefill 时 $$M$$ 是几百到几千，卡在算力，而 INT4 解包后算的还是同样多的 BF16 `mma`，一点没省，还多了解包的指令和按 64 行反复读权重，所以不会更快；warp 调度器排得满时，就比 BF16 慢。转折点在 $$M \approx 44$$（INT4 开始卡算力）和 $$M \approx 170$$（BF16 也卡算力）。在 Roofline 上，W4A16 把工作点沿横轴右移 4 倍，只有还在斜线上的点能上移。详见[《量化 GEMM——W4A16、FP8 与 NVFP4》的「为什么 decode 快、prefill 不快」一章](/quantized-gemm-w4a16-fp8-and-nvfp4.html#四为什么-decode-快prefill-不快)。
[^q13]: 看 GEMM 有多快。Llama-3-8B 一层 prefill 8192 个 token，按下界算：A100 用 BF16 时，GEMM 和 attention 要 13.2 ms，小 kernel 合并后从 1.04 ms 降到 0.74 ms，整层只快 **2%**；H100 用 FP8 时，前者只要 2.4 ms，小 kernel 从 0.82 ms 降到 0.42 ms，整层快 **13%**。省下的都是中间结果写回显存再读回来的字节——残差相加、RMSNorm、量化合起来从每元素 13 B 降到 7 B。decode 时字节可以忽略，省的是发射次数，这时该用的是 CUDA graph。所以「融合能省多少」这个问题没有脱离上下文的答案：GEMM 越快、精度越低，融合的相对收益越大。详见[《融合与 MoE——GEMM 之外的 kernel》的「融合省的是往返显存」一章](/fused-and-moe-kernels.html#三融合省的是往返显存)。
[^q14]: **对**分两步证明。先和参考比：同一份输入转成 FP32，用基本算子算，最后转回 BF16。BF16 一格 0.78%，正确的 kernel 最多差一格，默认容差 1.6% 够用；形状要覆盖 0 行、很小和不整齐的宽度、不连续的输入。再查容差看不见的错：多读一个数在 $$d = 4096$$ 时只差 0.01%，在行间空隙里填 1e4 就藏不住；多读了但没用上的，要关掉 PyTorch 的缓存分配器、用 compute-sanitizer 查，竞争和没初始化也靠它。**快**也分两步。先测准一个数：空跑、冲 L2、用 GPU event、取中位数，并算出带宽利用率。再比两个数：单次抖动 2% 时，每版只测一次有 15% 的机会误报；新旧交替至少 5 轮，超过 3% 的形状再测 9 轮，仍然超过才当真。详见[《测试与 benchmark——证明一个 kernel 又对又快》的「和参考实现比」一章](/testing-and-benchmarking-a-kernel.html#四和参考实现比容差取多大)。
[^q15]: 一个 BF16 Tensor Core GEMM 有七个决定：block tile、线程映射、global → shared 搬运、shared 布局与 swizzle、shared → fragment、`mma` 与 warp 排布、流水与同步。CUDA C++ 全部手写；CUTLASS / CuTe C++ 把它们写成类型，SM90 的 `CollectiveBuilder` 按架构补齐搬运、fragment、`mma` 与流水级数；CuTe DSL 与 AMD 上的 FlyDSL 一个也不少，只换成 Python 对象；ThunderKittens 把线程映射、swizzle、fragment 封进 tile 类型，流水与 warp 分工手写；Triton 只留 tile 形状、`num_warps`、`num_stages`，其余交给编译器的 layout；Gluon 用同一个编译器，但 layout、共享内存、异步拷贝、`mma` 指令都写回源码；TileLang 写到 block tile，线程数、shared / fragment 的分配与流水级数写进源码、布局由推断得出并可手动改；Helion 连 tile 大小都交给 autotuner；cuTile 只给 tile 形状和几个编译提示。生成 PTX 的也各不相同：C++ 前端、MLIR、LLVM、Tile IR 各有一条路，JIT 与 AOT 的代价不一样。控制越多锁定越多：CUDA / CUTLASS / CuTe DSL / ThunderKittens / Gluon / cuTile 只在 NVIDIA，Triton、TileLang、Helion 换来多家硬件、交出线程级的控制。详见[《Kernel DSL 的版图》的「九种写法并排」一章](/kernel-dsl-landscape-one-gemm-nine-ways.html#九九种写法并排七个决定各由谁做)。
[^q16]: 一对一的是核间切分与 host 侧这一层：`gridDim`/`blockIdx` ↔ `blockDim`/`GetBlockIdx()`（CANN 9.2 起叫 `numBlocks`/`block_idx`）、CUDA 运行时与 stream ↔ AscendCL 与 `aclrtStream`、Global Memory ↔ GM、Tensor Core ↔ Cube。要改写但概念相同的是切分、访存与同步：shared 分块 ↔ `TPipe` + `TQue` + `LocalTensor`、`__syncthreads()` ↔ `EnQue`/`DeQue` 的次序约束、`float4` 向量化 ↔ `DataCopy` 的长度与对齐、`cp.async` 双缓冲 ↔ 队列深度。**没有对应物**的是 `threadIdx`、warp 与 shuffle——Ascend C 的 SIMD 编程模型里不存在线程维度，核内并行由向量 API 的长度表达（CANN 9.2 为 Ascend 950 架构新增的 SIMT 模型是例外），以及「直接读全局地址做计算」。最后一条正是要显式写三段的原因：Vector 与 Cube 单元只能对核内 buffer 做运算，GM 与核内之间的搬运由 MTE 单元执行、由代码指挥，所以 `CopyIn / Compute / CopyOut` 必须写出来；CUDA 的线程可以直接从全局地址读进寄存器计算，shared 分块只是一项可选优化。详见[《从 CUDA 到昇腾》的「概念映射总表与迁移清单」一章](/ascend-cann-from-cuda-to-ascend-c.html#九概念映射总表与迁移清单)。
