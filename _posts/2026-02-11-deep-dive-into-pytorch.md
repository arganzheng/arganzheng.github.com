---
layout: post
title: PyTorch 深度实践：从 Tensor 到深度学习运行时（总纲）
subtitle: Deep Dive into PyTorch, from Tensor to Deep Learning Runtime
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-02-11 22:00:00
---

> **更新 @2026-12-29**：本系列的 PyTorch 源码引用与行为以 v2.16.0 为准。

## 总览：PyTorch 在系统里负责哪一段

《PyTorch 深度实践：从 Tensor 到深度学习运行时》是一组共十四篇正文加一篇总结的系列文章，面向有后端工程经验、尤其是 Java 背景、准备进入 AI-Infra 方向的工程师，系统梳理 PyTorch 从 Python API 到 C++、CUDA、编译器、性能分析和分布式运行时的主要机制。

一次训练调用，看起来只有四行：

```python title="一次训练调用的四行"
output = model(inputs)
loss = criterion(output, targets)
loss.backward()
optimizer.step()
```

这四行在 PyTorch 内部经过下面这些部件，每个部件由一到两篇文章展开：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：一次训练 step 在 PyTorch 内部经过的部件，以及各篇展开的位置
flowchart TB
    DATA["<b>DataLoader</b><br/>• 把样本编号变成 GPU 上的 batch<br/>• 见《训练系统（上）》"]
    USER["<b>用户代码</b><br/>• model(inputs)<br/>• loss.backward()<br/>• optimizer.step()"]
    MOD["<b>nn.Module</b><br/>• 登记子模块、Parameter、Buffer<br/>• 见《nn.Module》"]
    OPT["<b>Optimizer 与 checkpoint</b><br/>• 读 .grad，原地改参数<br/>• 见《训练系统（下）》"]
    TEN["<b>Tensor</b><br/>• 元数据：shape、stride、dtype、device<br/>• Storage：一段设备内存<br/>• 见《Tensor 与内存布局》"]
    OP["<b>forward 里的每一次算子调用</b><br/>• 例如 torch.add(x, y)"]
    DISP["<b>Dispatcher</b><br/>• 按输入的 DispatchKeySet 查算子表<br/>• 见《Dispatcher 与算子系统》"]
    AUTO["<b>Autograd</b><br/>• 前向时记录 grad_fn<br/>• backward 时引擎沿图反向执行<br/>• 见《自动求导与动态计算图》"]
    KER["<b>后端 kernel</b><br/>• CPU / CUDA 的实现<br/>• 加一个算子：见《扩展 PyTorch（上）》<br/>• 加一种设备：见《扩展 PyTorch（下）》"]
    HW["CPU / GPU / 其他加速卡"]
    COMP["<b>torch.compile</b><br/>• 把一段逐算子执行换成编译生成的代码<br/>• 见《编译执行与图优化》"]
    DIST["<b>分布式运行时</b><br/>• 多个进程各跑同一份训练代码<br/>• 只分片状态：见《分布式 PyTorch（上）》<br/>• 计算也切开：见《分布式 PyTorch（下）》"]

    DATA -->|"inputs, targets"| USER
    USER -->|"model(inputs)"| MOD
    USER -->|"optimizer.step()"| OPT
    OPT -->|"改的是同一批参数"| MOD
    MOD --> OP
    TEN -->|"作为输入"| OP
    OP --> DISP
    DISP -->|"第一次查表"| AUTO
    AUTO -->|"再分发"| DISP
    DISP -->|"第二次查表"| KER
    KER --> HW
    COMP -.->|"整段替换"| OP
    DIST -.->|"每个进程一份"| USER
```

- **DataLoader**：多个 worker 进程并行取样本、拼 batch，再送上 GPU。
- **`nn.Module`**：模型是一棵模块树，参数、Buffer 和子模块在赋值时登记到树上，`parameters()`、`.to()`、`state_dict()` 都沿这棵树找。
- **Optimizer 与 checkpoint**：优化器拿着同一批参数的引用，`step()` 读梯度、改数值；checkpoint 把参数、优化器状态和数据位置一起存盘。
- **Tensor**：一小块元数据（shape、stride、dtype、device 等）加一段 Storage。元数据决定这段内存怎样被解释，也决定 Dispatcher 选哪个实现。
- **Dispatcher**：所有算子共用一张表，一个算子一行，一个 DispatchKey 一列。需要求导的调用查两次：先取到 Autograd 那一列，再取到 CPU 或 CUDA 那一列。
- **Autograd**：前向时给结果挂上 `grad_fn`，把反向要用的值存下来；`loss.backward()` 时引擎从 loss 出发沿这张图反向执行，梯度累加进叶子 Tensor 的 `.grad`。
- **后端 kernel**：真正做计算的 C++ / CUDA 代码。自定义算子和新硬件都通过往同一张表里登记来接入。
- **`torch.compile`**：不改变上面的语义，把一段可捕获的计算整体编译，省掉逐算子的 Python 与分发开销并做融合。
- **分布式运行时**：每个进程都跑上面这一整套，区别在参数、梯度等状态是复制还是分片，计算切不切，以及何时通信。

图上没有画的三篇是横切的：[《PyTorch 整体介绍》](/pytorch-overall-introduction.html)先把这张图展开成三张地图；[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)讲怎样测量这条路径上的时间和显存花在哪；[《PyTorch 的工程体系》](/pytorch-engineering-system.html)讲这套系统的一次改动怎样经过测试、CI 和发布到达用户。

这个系列不是 PyTorch API 速查表，也不是机器学习算法教程，它要回答的问题是：

> **PyTorch 如何把张量计算表达成可求导、可扩展、可优化、可分布式执行的深度学习系统？[^q0]**

[《AI 算法工程师学习地图》](/ai-algorithm-engineer-learning-roadmap.html)的[《算法工程师的工具箱》](/tooling-for-ai-algorithm-engineers.html)讲 PyTorch 的“用”：五个对象、二十行训练循环、显存的账。本系列讲“改”：Dispatcher、Autograd 引擎、编译、分布式。算法方向的读者按需读。

## 缩写

{% include glossary-table.html series="deep-dive-into-pytorch" %}

## 为什么写这个系列？

### 会调用 PyTorch，不等于理解 PyTorch

照着教程，很快就能让开头那四行跑起来。真正进入训练框架、推理框架或算子开发之后，问题会变成下面这些。只停留在 API 层，它们往往只能靠搜索和经验解决；这个系列把它们还原成可以理解和验证的机制。

| 问题 | 回答它的文章 |
|---|---|
| 一行 `torch.add(x, y)` 是怎样从 Python 走到 C++ 和硬件的？ | [《PyTorch 整体介绍》](/pytorch-overall-introduction.html) |
| 为什么 `view()` 有时不需要复制数据，有时却直接失败？ | [《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html) |
| `loss.backward()` 是怎样得到梯度的？ | [《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html) |
| 为什么 `model(x)` 不等于 `model.forward(x)`？优化器怎样找到 `nn.Parameter`？ | [《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html) |
| 为什么 DataLoader 会让 GPU“吃不饱”？ | [《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html) |
| 恢复训练时只加载模型权重，会发生什么？ | [《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html) |
| 同一个算子为什么能同时运行在 CPU 和 CUDA 上？ | [《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html) |
| 自己写的 C++ / CUDA 算子怎样接进来，还能求导、能编译？ | [《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html) |
| 一块 PyTorch 不认识的加速卡，不改源码怎样接入？ | [《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html) |
| `torch.compile()` 为什么有时加速，有时反而变慢？ | [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html) |
| GPU 利用率不高时，问题究竟在模型、数据、Kernel 还是同步？ | [《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html) |
| DDP 怎样同步梯度？FSDP 为什么能省显存？ | [《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html) |
| 一条样本一张卡算不完时，计算怎样切开？ | [《分布式 PyTorch（下）》](/pytorch-distributed-tp-pp-cp-and-ep.html) |
| 怎样为算子设计跨设备、跨 dtype 的测试？PyTorch 升级后怎样保证还能用？ | [《PyTorch 的工程体系》](/pytorch-engineering-system.html) |

Table: 系列要回答的问题与对应的文章

### PyTorch 不是一个单纯的 Python 库

PyTorch 的用户入口主要是 Python，但它的执行能力来自 Python、C++ 运行时和各后端 Kernel 的协作，路径见[《PyTorch 整体介绍》的导读](#1-pytorch-整体介绍)里的图。只看 `torch.nn` 的 Python 代码，或者直接跳到 CUDA Kernel，都看不全。

## 适合哪些读者？

### 从后端转向 AI-Infra 的工程师

这是本系列的主要读者。适合有 Java、Go、C++ 等后端工程经验，已经掌握基本 Python，准备参与以下工作的工程师：

- 模型训练平台；
- 推理服务；
- GPU 资源管理；
- 深度学习框架；
- 自定义算子与硬件适配；
- 分布式训练；
- AI 平台和中间件。

正文在用得上旧经验的地方给出“Java 经验参照”，写明哪里对得上、哪里对不上。

### 想读懂 PyTorch 和训练框架源码的开发者

适合准备阅读或贡献 PyTorch、Transformers、DeepSpeed、TorchTitan、Triton 等项目的开发者。

这些项目中的很多复杂性并不来自 Python 语法，而来自不同层次的协作：

- Tensor metadata 决定数据如何解释；
- Autograd 决定梯度如何传播；
- Dispatcher 决定算子如何分发；
- C++ 和 CUDA 决定底层执行；
- 编译器决定计算图如何变换；
- 分布式运行时决定参数、梯度和激活值如何通信。

### 已经会训练模型、但希望提升工程能力的开发者

适合已经能够使用 PyTorch 训练模型，但遇到过以下问题的读者：

- 训练速度不稳定；
- GPU 利用率很低；
- 显存逐步增长；
- 换一个 batch size 就 OOM；
- 多卡训练速度没有线性提升；
- 训练中断后恢复，loss 曲线对不上；
- 自定义算子无法处理非连续 Tensor；
- 代码只能在当前机器和当前 CUDA 环境运行。

### 希望进入深度学习框架和系统方向的开发者

如果你希望从“使用模型”进一步走向“理解和开发模型执行系统”，这套系列可以作为从 Python 工程到深度学习运行时之间的桥梁。

## 系列的整体主线

十四篇正文从用户写下的对象出发，往下走到一次算子调用，再往外走到编译、测量、多卡，最后讲这套系统怎样持续改进：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：系列主线：全局地图 → 编程模型 → 训练系统 → 算子系统 → 单卡性能 → 分布式 → 工程体系
flowchart TB
    P01["<b>01 PyTorch 整体介绍</b><br/>• 三张地图：职责、动态路径、源码"]
    subgraph G1["编程模型：数据、梯度、模型"]
        direction LR
        P02["<b>02 Tensor 与内存布局</b><br/>• 一段内存怎样解释"] --> P03["<b>03 自动求导与动态计算图</b><br/>• 梯度怎样算出来"] --> P04["<b>04 nn.Module</b><br/>• 参数怎样登记和找到"]
    end
    subgraph G2["训练系统：一次迭代"]
        direction LR
        P05["<b>05 训练系统（上）</b><br/>• 数据怎样来"] --> P06["<b>06 训练系统（下）</b><br/>• 参数怎样变、怎样恢复"]
    end
    subgraph G3["算子系统：一张 Operator Table"]
        direction LR
        P07["<b>07 Dispatcher 与算子系统</b><br/>• 表怎样填、怎样查"] --> P08["<b>08 扩展 PyTorch（上）</b><br/>• 加一行：新算子"] --> P09["<b>09 扩展 PyTorch（下）</b><br/>• 加一列：新硬件"]
    end
    subgraph G4["单卡性能：编译与测量"]
        direction LR
        P10["<b>10 编译执行与图优化</b><br/>• 多个算子合成一段代码"] --> P11["<b>11 性能优化与调试</b><br/>• 时间和显存花在哪"]
    end
    subgraph G5["分布式：五类状态的复制与分片"]
        direction LR
        P12["<b>12 分布式 PyTorch（上）</b><br/>• 计算不切开"] --> P13["<b>13 分布式 PyTorch（下）</b><br/>• 把计算也切开"]
    end
    P14["<b>14 PyTorch 的工程体系</b><br/>• 一次改动怎样到达用户"]

    P01 --> G1
    G1 -->|"有了模型，把它训起来"| G2
    G2 -->|"每一步都由算子组成"| G3
    G3 -->|"逐个算子执行有固定开销"| G4
    G4 -->|"一张卡用满了还不够"| G5
    G5 -->|"怎样保证一直正确"| P14
```

有三个主题各分成上、下两篇，分法如下：

| 主题 | 上篇 | 下篇 | 按什么分 |
|---|---|---|---|
| 训练系统 | [《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html)：一个 batch 从样本编号变成 GPU 上的 Tensor，中断后从哪里接着读 | [《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)：拿到 batch 之后，参数怎样更新、怎样换成低精度、怎样存盘恢复 | 数据怎样来，参数怎样变；两篇在 batch 和“数据读到哪里”两处相接 |
| 扩展 PyTorch | [《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)：设备是已有的，算子是新的 | [《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html)：算子是已有的，设备是新的 | 往 Operator Table 里加一行，还是加一列 |
| 分布式 PyTorch | [《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)：DDP、FSDP2，每条样本仍在一张卡上算完，卡间传梯度和参数 | [《分布式 PyTorch（下）》](/pytorch-distributed-tp-pp-cp-and-ep.html)：TP、PP、CP、EP，一条样本要几张卡合作，卡间传激活值 | 计算切不切开 |

Table: 分成上、下两篇的三个主题

这条主线可以归纳为三条相互交织的线索：

| 线索 | 路径 |
|---|---|
| 抽象线 | Tensor → Autograd → Module → Operator → Compiler |
| 执行线 | Python → C++ → CUDA → Kernel → Hardware |
| 工程线 | Training → Profiling → Distributed → Testing → Build |

Table: 三条相互交织的线索：抽象线、执行线、工程线

主线按**职责层**推进，而不是按源码目录。PyTorch 的源码按库分层是 `torch/`（Python）→ `torch/csrc/`（绑定、Autograd 引擎、c10d）→ `aten/src/ATen/`（Dispatcher、算子）→ `c10/`（TensorImpl、Device、Allocator），两种分层并不重合：[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)讲的 Tensor 元数据在源码上住在最底层的 c10，却是用户最先接触、其余一切所依赖的抽象，所以放在最前面。[《PyTorch 整体介绍》](/pytorch-overall-introduction.html)给出一张“组件 → 源码位置 → 职责层 → 展开篇”的对照表；从[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)到[《分布式 PyTorch（下）》](/pytorch-distributed-tp-pp-cp-and-ep.html)，每篇小结各附一张源码位置表，把该篇讨论的机制落到具体文件。

各篇之间不是严格的单向依赖，下面几处会回头用到前面的内容：

- [《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)沿用[《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html)的小模型和[《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html)的数据；
- [《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)用到[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)的 stride、dtype 和 device；
- [《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)和[《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html)都在往[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)讲的那张表里填格子；
- [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)同时用到 Tensor 元数据、反向图和 Meta 实现；
- [《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)的方法可以判断[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)的自定义 Kernel 是否真的快；
- [《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)用到[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)的 hook 和[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)的时间下界；
- [《PyTorch 的工程体系》](/pytorch-engineering-system.html)把[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)的自定义算子重新拿出来，让它走完一次完整的工程生命周期。

## 章节结构与分章导读

### 1. PyTorch 整体介绍

- **核心问题**：**执行 `torch.add(x, y)` 时，PyTorch 内部发生了什么？[^q1]**
- **用什么例子**：两个 CPU 上、都要求梯度的 Tensor，`x = [1, 2, 3]`、`y = [10, 20, 30]`，跟着这一次相加走七步。
- **读完能做什么**：拿到一个陌生的类名或目录，能说出它属于哪一层、在调用路径的哪一步起作用、该读哪一篇。

这次调用真正经过的路径是：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 480}}}%%
%% 图：torch.add(x, y) 的调用路径，x、y 在 CPU 上且要求梯度
flowchart TB
    A["<b>torch.add(x, y)</b><br/>• Python API"]
    B["<b>torch._C 里的绑定</b><br/>• 把 Python 参数解析成 self、other、alpha"]
    C["<b>at::add</b><br/>• ATen 的算子接口<br/>• 选定算子 aten::add.Tensor"]
    D["<b>Dispatcher，第一次查表</b><br/>• 最高优先级的 Key 是 AutogradCPU"]
    E["<b>Autograd 包装</b><br/>• 建反向节点 AddBackward0<br/>• 去掉 Autograd 这个 Key"]
    F["<b>Dispatcher，第二次查表</b><br/>• 剩下的最高优先级是 CPU"]
    G["<b>CPU kernel</b><br/>• 分配输出，算出 [11, 22, 33]"]
    H["<b>返回 z</b><br/>• 带着 grad_fn"]
    A --> B --> C --> D --> E --> F --> G --> H
```

- **Schema 不在路径上**：`add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor` 是这个算子的契约，规定参数、默认值和返回值，供绑定和 Dispatcher 使用，不是调用要经过的一站。
- **换成 GPU**：两次查到的是 AutogradCUDA 和 CUDA，kernel 把计算提交到 GPU 的 Stream 就返回。
- **不是所有算子都这样走**：有的算子由几个小算子拼成，会多次进入 Dispatcher；`torch.compile` 之后，整段计算换成编译出的代码。

### 2. Tensor 与内存布局

- **核心问题**：**Tensor 到底是什么？[^q2]**
- **用什么例子**：几个小矩阵的切片、转置和广播，每一步画出下标落在内存的哪一格；最后写一个只支持 CPU 的简化版 Tensor。
- **读完能做什么**：给出 shape 和 stride，能判断一个操作复不复制、`view` 会不会失败、哪些显存还没释放。

### 3. 自动求导与动态计算图

- **核心问题**：**模型输出发生变化时，参数应该沿着什么方向、以多大的幅度变化？[^q3]**
- **用什么例子**：可以手算的标量和小矩阵，先算出每一步的梯度，再和 PyTorch 对照；最后写一个只有加法和乘法的 Mini-Autograd。
- **读完能做什么**：能说出一张反向图保存了哪些值、什么时候释放，能写自定义反向并用 `gradcheck` 核对。

### 4. nn.Module——登记、遍历与调用

- **核心问题**：**写下 `self.fc = nn.Linear(4, 8)` 之后，`parameters()`、`.to()`、`train()`、`state_dict()` 是怎么找到这个 `Linear` 和它的权重的？`model(x)` 与 `model.forward(x)` 又差在哪里？[^q4]**
- **用什么例子**：一个带嵌套、BatchNorm 和 Dropout 的小模型 `Net`，共 12 个 Parameter、243 个数，逐项看它的登记表。
- **读完能做什么**：能判断一个参数为什么没被训练、没被保存或没搬上 GPU，能处理 `state_dict` 的键对不上。

### 5. 训练系统（上）——DataLoader：一个 batch 是怎么造出来的

- **核心问题**：**多个 worker 进程怎样并行准备数据，又不把内存撑爆？训练在一轮中间断了，怎样从断的地方接着读？[^q5]**
- **用什么例子**：10 个样本的数据集，跟着样本编号看它被分到哪个 worker、拼进哪个 batch，再在一轮中间打断、接着读。
- **读完能做什么**：能算出 worker 数够不够、预取占多少内存，能让中断的训练不重读也不漏读。

### 6. 训练系统（下）——Optimizer、混合精度与 checkpoint

- **核心问题**：**拿到 batch 之后，模型、优化器各自持有什么，谁读、谁写同一批参数？训练中断后，要恢复哪些状态，才能和没中断过一样？[^q6]**
- **用什么例子**：沿用上篇的 10 个样本和[《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html)的 `Net`，手算 AdamW 的一步，再做一次中断恢复，逐位比较参数。
- **读完能做什么**：能写出带梯度累积、混合精度、裁剪的训练循环，能列全 checkpoint 里要存的东西。

### 7. Dispatcher 与算子系统

- **核心问题**：**`z = x + y` 到底执行了哪段代码，由谁决定？[^q7]**
- **用什么例子**：`x + y`，从 Python 一路走到 CUDA Kernel，再看 `add`、`add_`、`add.out` 三个变体在表里各占一行。
- **读完能做什么**：给出输入的设备和当前的上下文，能说出 Dispatcher 依次命中哪些 Key，能在源码里找到对应的函数。

### 8. 扩展 PyTorch（上）——C++ 扩展与自定义算子

- **核心问题**：**PyTorch 里没有的算子，怎样写一个接进去，让它像自带的算子一样能选设备、能求导、能被编译？[^q8]**
- **用什么例子**：`scale_shift(x, alpha, beta) = alpha * x + beta`。先定 Schema，再依次写 Python、C++、CUDA 实现，最后补反向与 Fake。
- **读完能做什么**：能写一个支持多种 dtype、非连续输入、求导和 `torch.compile` 的算子，并知道 `opcheck` 查得出什么、查不出什么。

### 9. 扩展 PyTorch（下）——用 PrivateUse1 接入新硬件

- **核心问题**：**一块 PyTorch 源码里没有的加速卡，要登记什么，`x + y` 才能跑？卡上没写加法，结果又是谁算出来的？[^q9]**
- **用什么例子**：还是 `x + y`，这次放在 PyTorch 源码树里的参考设备 OpenReg 上，它用主机内存模拟一块加速卡。
- **读完能做什么**：能列出接入一种新设备的顺序，能看出一个算子是在卡上算的，还是悄悄退回了 CPU。

### 10. 编译执行与图优化

- **核心问题**：**`torch.compile` 到底做了什么？[^q10]**
- **用什么例子**：下面这个带 shape 分支的小函数，先后用 batch 128、128、256、32 调用四次。
- **读完能做什么**：能解释一次调用为什么重新编译、图断在哪里，能把手写的算子换进编译的图里，能选择用 `torch.compile` 还是导出成不依赖 Python 的共享库。

```python title="贯穿《编译执行与图优化》全文的函数 f"
def f(x, weight, bias):
    y = x @ weight + bias
    if x.shape[0] > 64:
        return torch.relu(y)
    return torch.tanh(y)
```

直线的矩阵计算让编译器的前端、中端、后端各有事可做；依赖输入 shape 的 `if` 则带出从 Python 程序中取图的全部难点。

### 11. 性能优化与调试

- **核心问题**：**如何判断一个 PyTorch 程序慢，以及如何定位它为什么慢？[^q11]**
- **用什么例子**：一个 Transformer block 的训练 step，按 A100 的规格推算每一步修改前后的时间下界、提交次数和显存，再对照公开的实测。
- **读完能做什么**：能把一段慢的代码归到六类时间瓶颈或四类显存问题之一，再选对应的改法。

六类时间瓶颈按发生的位置分：

| 位置 | 瓶颈 |
|---|---|
| CPU 侧 | Python-bound、Launch-bound |
| GPU 侧 | Memory-bound、Compute-bound |
| 两侧之间 | Sync-bound |
| 输入 | Data-bound |

Table: 六类时间瓶颈

显存问题另有四类：真的不够、碎片、泄漏、峰值。

### 12. 分布式 PyTorch（上）——DDP 与 FSDP2：计算不切开

- **核心问题**：**多卡怎样算出和单卡一样的梯度？参数放不下时怎样切？通信能不能藏在计算后面？[^q12]**
- **用什么例子**：一个 2 行 4 列的小矩阵 W，从 DDP 跟到 FSDP2，每一步可以手算；再用 1B 和 8B 两个公开的模型结构，推算 8 卡和 4 机 32 卡的显存与通信。
- **读完能做什么**：给出参数量、卡数和带宽，能算出每卡显存和通信时间，在 DDP、FSDP2、HSDP 之间选。

这一篇和下一篇共用一条主线：

> **每种并行策略，都是对训练中的五类状态（数据、参数、梯度、优化器状态、激活值）各自做一个决定：复制还是分片。每个决定对应一种集合通信原语和一个通信时机；所有决定加起来，决定了显存占用和通信量。**

### 13. 分布式 PyTorch（下）——TP、PP、CP 与 EP：把计算也切开

- **核心问题**：**一层算不完、层数太多、序列太长、expert 太多，各切哪里？切开之后，卡与卡之间要传什么？[^q13]**
- **用什么例子**：沿用上篇的矩阵 W，看张量并行的前向和反向；案例是 70B 模型在 4 机 32 卡上的三种方案，和 8B 模型的 128k 序列。
- **读完能做什么**：能判断该切层内、层间、序列还是 expert，能说出每种切法放在节点内还是跨节点。

### 14. PyTorch 的工程体系——一次改动如何安全地到达用户

- **核心问题**：**PyTorch 每天都在改，它是怎么做到一直正确、一直可用的？[^q14]**
- **用什么例子**：[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)的 `scale_shift` 算子（`myops` 项目），让它走完七关。
- **读完能做什么**：能给一个算子配齐测试、基线和 CI，能判断一次 Schema 改动兼不兼容，能安排一次 PyTorch 升级。

| 关卡 | 涉及的内容 |
|---|---|
| ① 本地构建能跑 | 构建流程与 Codegen，改实现与改 Schema 的重编范围 |
| ② 结果正确 | 五种 oracle、OpInfo、容差、`gradcheck` 内部、确定性 |
| ③ 没有变慢 | 微基准与指令数、TorchBench 与编译器看板、噪声与阈值 |
| ④ 审查、CI 与合入 | 合入前后各跑什么、flaky 测试的处理、审批与回滚 |
| ⑤ 发布 | 节奏与 release 分支、wheel 矩阵、平台支持窗口 |
| ⑥ 用户升级不坏 | Python API 弃用周期、Schema 的 BC / FC、C++ 稳定 ABI、`state_dict` 版本 |
| ⑦ 使用者跟随演进 | 版本固定与升级节奏、弃用警告当错误、升级八步、兼容矩阵、RC |

Table: 一次改动的七个关卡

### 15. 系列总结与通关自测

不讲新内容：把十四篇正文压成一张“问题 → 结论 → 必记”的表并逐篇回顾，列出贯穿全系列的几条线与常见误区，再给一套通关自测：十道判断与计算、五道跨篇综合、八道面试题，答案各自折叠，附“读过 / 掌握 / 能教人”的判据。读完正文再做。

## 贯穿全系列的例子

系列不追求重新实现 PyTorch，而是用两个最小实现和几个反复出现的例子，把机制落到代码和数字上。

两个最小实现，用来检验机制有没有看懂：

| 篇 | 最小实现 | 做什么 |
|---|---|---|
| [《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html) | 简化版 Tensor | 用 shape、stride、offset 实现索引、转置和连续化拷贝 |
| [《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html) | Mini-Autograd | 用加法和乘法节点实现保存父节点、拓扑排序和反向传播 |

Table: 两个最小实现

跨篇出现或贯穿整篇的例子：

| 例子 | 用在哪里 | 看什么 |
|---|---|---|
| 两个 Tensor 相加 `x + y` | [《PyTorch 整体介绍》](/pytorch-overall-introduction.html) → [《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html) → [《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html) | 同一行代码，在 CPU、CUDA 和一块新硬件上各由哪段代码算出来 |
| 小模型 `Net` | [《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html) → [《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html) | 参数怎样登记、更新，中断后怎样恢复到逐位相同 |
| 自定义算子 `scale_shift` | [《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html) → [《PyTorch 的工程体系》](/pytorch-engineering-system.html) | 先把它实现出来，再让它走完构建、测试、性能、CI、发布、兼容、升级七关 |
| 带 shape 分支的函数 `f` | [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html) | 四次调用各自是编译、复用还是重编译 |
| 一个 Transformer block 的训练 step | [《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html) | 每一步修改消除了哪一类瓶颈 |
| 2 行 4 列的矩阵 W | [《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html) → [《分布式 PyTorch（下）》](/pytorch-distributed-tp-pp-cp-and-ep.html) | 复制、分片、切开计算之后，每张卡上各有哪几个数 |

Table: 贯穿全系列的例子

共同的要求只有一条：**每个结论都能在代码或数据上验证，而不是停留在示意图。**

## 前置要求与说明

### 前置要求

建议读者具备：

- 一门静态类型语言的工程经验，Java、C++、Go 均可；
- 基本 Python 语法和面向对象基础；
- 基本的 Linux 命令行使用能力；
- 向量、矩阵、导数和链式法则的基础概念；
- 能够阅读简单的 C++ 代码。

不要求一开始就掌握：

- CUDA Kernel 编程；
- 分布式训练；
- 编译器原理；
- 深度学习框架源码；
- 某个具体模型的完整实现。

### 数学内容的安排

本系列不会先单独展开一整套机器学习数学课程，而是将必要数学放在对应机制旁边：

| PyTorch 主题 | 同步补充的数学 |
|---|---|
| Tensor | 向量、矩阵和维度 |
| Broadcasting | 维度对齐 |
| Linear | 矩阵乘法 |
| Loss | 函数与误差 |
| Autograd | 导数与链式法则 |
| Backward | 梯度和 Jacobian |
| Attention | 点积和 softmax |
| Distributed | 矩阵切分与通信 |

Table: 各 PyTorch 主题同步补充的数学

数学在这里的目标不是完成考试，而是回答：

- 这个 Tensor 的 shape 为什么是这样？
- 这个算子的计算量是多少？
- 梯度从哪里来？
- 为什么 batch size 会影响显存和吞吐？
- 为什么某种并行策略会减少显存，却增加通信？

### 版本基线

正文的源码链接、源码摘录和对行为的描述（默认值、签名、报错文字等）以 **PyTorch v2.16.0** 为准。正文中涉及某个版本才引入或行为发生变化的 API（例如 `torch.library.custom_op`、FSDP2 的 `fully_shard`、`torch.load` 的 `weights_only` 默认值）时，会在使用处随文标注版本。

vLLM 等推理类系列用的是 PyTorch v2.14.0，因为 vLLM v0.35.0 搭配的就是这一版；本系列讲 PyTorch 本身，用最新的稳定版。

文中的数字和输出分四类：

- **程序输出**（Tensor 的值、shape、stride、报错文字等）是实际运行的结果。运行时用的 PyTorch 不全是 v2.16.0，涉及的行为对照 v2.16.0 源码核对过；
- **推算**：[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)、[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)和[《分布式 PyTorch（下）》](/pytorch-distributed-tp-pp-cp-and-ep.html)的案例按公开的硬件规格和模型结构算出时间下界、显存和通信量，不是实测。真实时间比下界长，长多少要在自己的机器上测；
- **公开实测**：[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)另引了几组公开的测量结果，随文注明来源；
- **示意**：讲机制的时间线图只表示先后和比例，图题或正文里标了“示意”。

PyTorch 的以下部分变化较快：

- AMP API；
- `torch.compile` 内部实现；
- `torch.export` 与 AOTInductor；
- Triton 集成；
- 分布式训练 API；
- C++/CUDA 扩展构建方式；
- CUDA 与硬件后端支持。

因此，文章会区分两类内容：

- **长期稳定的机制**：Tensor metadata、Autograd、算子分发、通信原语等；
- **版本敏感的实现**：编译器内部路径、具体 API、构建命令和配置参数。

阅读时应以对应版本的官方文档和源码为准。机制和分析方法通常比某个版本的命令更持久。

### 关于 AI-Infra 本身

本系列聚焦 PyTorch 的编程模型、执行引擎、算子系统、编译器、性能和分布式运行时，不试图覆盖所有 AI-Infra 领域。以下内容与本系列紧邻，但不在范围内：

- **Python 语言本身**：CPython 的对象模型、GIL、异步、类型系统。本系列假设读者已经掌握，只在 Python 与 C++ 边界处涉及；
- **C++ 语言本身**：模板、RAII、静态注册等在源码阅读中反复出现的特性。本系列解释它们在 PyTorch 中的用途，不讲语言机制；
- **单个 CUDA Kernel 的内部优化**：访存合并、共享内存、Tensor Core 编程。[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)给出读懂一个 Kernel 所需的最小概念，[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)在系统层面判断瓶颈类型，Kernel 内部如何写到硬件极限不展开；
- **LLM 推理系统**：请求生命周期、Continuous Batching、KV Cache 管理、Prefill/Decode 分离、集群路由。本系列覆盖它们所依赖的模型计算、GPU 执行、显存和通信基础，不讨论 Serving 系统自身的设计。

## 章节目录

| 篇 | 标题 | 所在线索 | 核心源码目录 |
|---|---|---|---|
| 01 | [PyTorch 整体介绍](/pytorch-overall-introduction.html) | 三条线的起点 | 全仓库四层：`torch/` → `torch/csrc/` → `aten/src/ATen/` → `c10/` |
| 02 | [Tensor 与内存布局](/pytorch-tensor-and-memory-layout.html) | 抽象线：Tensor | `c10/core/` |
| 03 | [自动求导与动态计算图](/pytorch-autograd-and-dynamic-computation-graph.html) | 抽象线：Autograd | `torch/csrc/autograd/` |
| 04 | [nn.Module——登记、遍历与调用](/pytorch-nn-module-registration-traversal-and-call.html) | 抽象线：Module | `torch/nn/` |
| 05 | [训练系统（上）——DataLoader：一个 batch 是怎么造出来的](/pytorch-training-system-dataloader-how-a-batch-is-made.html) | 工程线：Training | `torch/utils/data/` |
| 06 | [训练系统（下）——Optimizer、混合精度与 checkpoint](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html) | 工程线：Training | `torch/optim/`、`torch/amp/`、`torch/serialization.py` |
| 07 | [Dispatcher 与算子系统](/pytorch-dispatcher-and-operator-system.html) | 抽象线：Operator<br/>执行线：C++ | `aten/src/ATen/`、`torchgen/` |
| 08 | [扩展 PyTorch（上）——C++ 扩展与自定义算子](/extending-pytorch-cpp-extensions-and-custom-operators.html) | 执行线：Python → C++ → CUDA → Kernel | `torch/library.h`、`torch/library.py`、`torch/utils/cpp_extension.py` |
| 09 | [扩展 PyTorch（下）——用 PrivateUse1 接入新硬件](/extending-pytorch-new-hardware-with-privateuse1.html) | 执行线：Kernel → Hardware | `c10/core/`、`aten/src/ATen/native/CPUFallback.cpp`、`test/cpp_extensions/open_registration_extension/` |
| 10 | [编译执行与图优化](/pytorch-compilation-and-graph-optimization.html) | 抽象线：Compiler | `torch/_dynamo/`、`torch/_functorch/`、`torch/_inductor/`、`torch/export/` |
| 11 | [性能优化与调试](/pytorch-performance-optimization-and-debugging.html) | 工程线：Profiling | `torch/profiler/`、`c10/cuda/`、`torch/cuda/` |
| 12 | [分布式 PyTorch（上）——DDP 与 FSDP2：计算不切开](/pytorch-distributed-ddp-and-fsdp2.html) | 工程线：Distributed | `torch/csrc/distributed/c10d/`、`torch/distributed/fsdp/`、`torch/distributed/checkpoint/` |
| 13 | [分布式 PyTorch（下）——TP、PP、CP 与 EP：把计算也切开](/pytorch-distributed-tp-pp-cp-and-ep.html) | 工程线：Distributed | `torch/distributed/tensor/`、`torch/distributed/pipelining/` |
| 14 | [PyTorch 的工程体系——一次改动如何安全地到达用户](/pytorch-engineering-system.html) | 工程线：Testing → Build | `test/`、`torch/testing/`、`tools/`、`.github/` |
| 15 | [系列总结与通关自测](/deep-dive-into-pytorch-series-recap-and-self-test.html) | 三条线的回顾 | 无 |

Table: 全部文章的标题、线索与源码目录

## 最终目标

读完这套系列之后，读者应该能够从开头那四行训练代码出发，一路追问并回答：

1. Tensor 如何表示输入？（[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)）
2. Module 如何组织模型？（[《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html)）
3. Autograd 如何构建计算图？（[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)）
4. DataLoader、Optimizer 和 checkpoint 怎样围绕同一次迭代配合？（[《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html)、[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)）
5. Dispatcher 如何选择算子？（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)）
6. 新算子和新硬件如何接入同一张表？（[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)、[《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html)）
7. Compiler 如何对计算进行变换？（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）
8. Profiler 如何暴露瓶颈在哪里？（[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)）
9. Distributed Runtime 如何让多卡协同？（[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)、[《分布式 PyTorch（下）》](/pytorch-distributed-tp-pp-cp-and-ep.html)）
10. Tests、Build 和 CI 如何保证系统可持续演进？（[《PyTorch 的工程体系》](/pytorch-engineering-system.html)）

最终的目标不是“会用 PyTorch”，而是具备下面三种能力：

1. **阅读能力**：能够读懂 PyTorch、训练框架和推理框架中的关键源码；
2. **诊断能力**：能够解释错误、显存增长、性能下降和分布式故障的原因；
3. **扩展能力**：能够设计、实现、测试和优化一个新的算子或运行时组件。

这正是从后端工程师走向 AI-Infra 工程师时，PyTorch 最值得深入学习的部分。

[^q0]: 四种能力都建立在同一个算子系统上，所以能叠加。数据由 **Tensor** 表达：一份元数据加一段 Storage。每次算子调用经 **Dispatcher** 查一张表：先取到 Autograd 那一列，记录 `grad_fn`（**可求导**），再取到 CPU、CUDA 或第三方设备那一列的 kernel；加一行就是新算子，加一列就是新硬件（**可扩展**）。**编译**把一段计算整体取出来（Dynamo），得到反向图（AOTAutograd），融合成少数几个 kernel（Inductor），替换掉逐算子的分发（**可优化**）。**分布式**对数据、参数、梯度、优化器状态、激活值五类状态各选复制或分片，用集合通信补齐，并尽量与计算重叠（**可分布式执行**）。详见[系列的整体主线](#系列的整体主线)。
[^q1]: 七步。① Python 调 `torch.add`；② `torch._C` 里的绑定把参数解析成 `self`、`other`、`alpha`；③ `at::add` 选定算子 `aten::add.Tensor`；④ Dispatcher 第一次查表，命中 AutogradCPU，包装函数因为输入要求梯度而建 `AddBackward0`；⑤ 去掉 Autograd 后第二次查表，命中 CPU；⑥ CPU kernel 分配输出，算出 `[11, 22, 33]`；⑦ 返回带 `grad_fn` 的 `z`。输入在 GPU 上时，第六步只把计算提交到 Stream 就返回。详见[《PyTorch 整体介绍》](/pytorch-overall-introduction.html)。
[^q2]: 一份元数据（sizes、strides、storage_offset、dtype、device）加一段 Storage。下标 `[i, j]` 落在 `storage_offset + i × stride[0] + j × stride[1]`。切片、转置、`view`、`expand` 只新建元数据，共享 Storage；目标形状在现有存储上找不出一组 stride 时才必须复制，`reshape` 这时复制，`view` 报错。最后一个引用消失，Storage 才释放。详见[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)。
[^q3]: 方向和幅度就是 loss 对每个参数的梯度。前向时，每执行一个需要梯度的算子就建一个反向节点，保存反向要用的值；`backward()` 从 loss 出发沿节点往回走，每一步只算“上游梯度乘本步的 Jacobian”，不构造 Jacobian 本身；到叶子 Tensor 时累加进 `.grad`。loss 只有一个，参数有很多，所以从 loss 往回走一遍就得到全部梯度。详见[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)。
[^q4]: 赋值时 `__setattr__` 看值的类型，把它记进这个实例的 `_modules`、`_parameters`、`_buffers` 三张表之一；`parameters()`、`.to()`、`train()`、`state_dict()` 都从根沿 `_modules` 递归，对每个节点的表做同一件事。放在普通 list 里的 `Linear` 没有登记，所以找不到。`model(x)` 经过 `__call__`，在 `forward` 前后执行登记的 hook；直接调 `model.forward(x)` 会跳过它们。详见[《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html)。
[^q5]: 主进程把样本编号按 batch 分好，轮流派给各个 worker，一个 batch 由一个 worker 做完，经共享内存交回。内存靠派发限量：一开始只派出 `num_workers × prefetch_factor` 个，训练循环取走一个才补派一个。续读要存两样东西：这一轮开始前 `generator` 的状态，和已经用完的 batch 数；恢复时重新生成同一个排列，跳过已经用完的。详见[《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html)。
[^q6]: 模型和优化器的 `param_groups` 指向同一批 Parameter 对象，优化器另存每个参数的统计量。`backward()` 写 `.grad`，`step()` 读 `.grad`、原地改参数，下一次前向读到新值。恢复时要加载模型、优化器、调度器、缩放器的 `state_dict`，以及训练进度、数据位置和随机数状态；文中的例子都恢复后，参数与不中断时逐位相同。详见[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)。
[^q7]: 由 Dispatcher 决定。它把输入 Tensor 自带的 Key 和线程局部状态合成 DispatchKeySet，取优先级最高的一个，到 Operator Table 里取函数。输入需要梯度、在 GPU 上时，第一次取到 Autograd 包装，第二次取到 CUDA 的实现，由它启动 Kernel。表由 torchgen 生成的注册代码在共享库加载时填好。详见[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)。
[^q8]: 给 Operator Table 加一行。先写 Schema，再分四个阶段填：Python 实现留作参考答案，C++ 写 CPU 实现，再写 CUDA 实现，最后注册反向与 Fake。C++ 代码编成 `.so`，加载时 `TORCH_LIBRARY` 把 Schema 和函数登记进表，之后按设备选择、求导、编译都与自带算子走同一条路。用 `opcheck` 查注册，用 float64 的 `gradcheck` 查反向公式。详见[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)。
[^q9]: 占用预留的 Key PrivateUse1，登记三类东西：设备名，设备运行时（切换设备的 Guard、分配内存的 Allocator），以及算子。最少只要 13 个管内存的算子，没有一个做计算。没写的加法退回 CPU：把 `x`、`y`、`out` 拷到主机，用 CPU 实现算完，再把 `out` 拷回，一共四次拷贝。详见[《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html)。
[^q10]: 第一次调用时，Dynamo 从 Python 字节码里取出 Tensor 计算，记成 FX Graph；AOTAutograd 得到反向图；Inductor 融合相邻的逐元素算子，生成 Triton 或 C++ 代码。同时记下 Guard，即这份产物成立的条件。以后每次调用先查 Guard，通过就复用，不通过就再编译一份；取不出来的代码处断图，交还 Python 执行。要脱离 Python 运行，用 `torch.export` 加 AOTInductor。详见[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)。
[^q11]: 先从形状、dtype 和硬件规格算出时间下界，再用同步过的计时量实际时间，相除就知道慢几倍。定位时看 CPU 提交和 GPU 执行这两条时间线谁在等谁：GPU 忙，就分 memory-bound 还是 compute-bound；GPU 闲，就分 Python-bound、launch-bound、sync-bound、data-bound。显存另看真的不够、碎片、泄漏、峰值四类。详见[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)。
[^q12]: 每张卡算自己那部分样本的梯度，再取平均；loss 取平均、各卡样本数相同、没有跨样本的层时，与单卡一致，DDP 用 all_reduce 做这件事。放不下时用 FSDP2，把参数、梯度、优化器状态都切成 1/N，算到一层才凑齐这一层，静态显存从 16P 降到 16P/N 字节。通信异步发起，和不依赖它的计算同时进行：DDP 靠分桶，FSDP2 靠 prefetch，跨节点时 HSDP 把计算要等的那部分留在节点内。详见[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)。
[^q13]: 一层太大切层内的矩阵（TP），层数太多切层与层之间（PP），序列太长切 token（CP），expert 太多切 expert（EP）。切开之后传的都是激活值，大小由 batch 和序列长度决定：TP 每层做 all_reduce，PP 只在 stage 边界传，CP 在 attention 里传 K、V，EP 用两次 all_to_all 把 token 送去、送回。TP 的通信在关键路径上，留在节点内；PP 传得少，适合跨节点。详见[《分布式 PyTorch（下）》](/pytorch-distributed-tp-pp-cp-and-ep.html)。
[^q14]: 每次改动都要过七关：本地构建能跑、结果正确、没有变慢、审查与 CI 合入、发布、用户升级不坏、使用者跟随演进。正确性靠五种 oracle 和由 OpInfo 自动生成的几十万个测试，性能靠指令数和由噪声推出的阈值，兼容性靠弃用周期、Schema 的 BC 检查和 `state_dict` 的版本号。使用者把驱动、CUDA、PyTorch、扩展、上层框架当成一组版本，按八步升级，坏了整组退回。详见[《PyTorch 的工程体系》](/pytorch-engineering-system.html)。
