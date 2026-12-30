---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（15）：系列总结与通关自测"
subtitle: "Deep Dive into PyTorch: Series Recap and Final Self-Test"
tags: [PyTorch, AI, AI-Infra]
catalog: true
date: 2026-03-01 20:00:00
updated: 2026-12-29
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

十四篇正文回答了一个问题：**PyTorch 如何把 Python 里写下的张量计算，变成可求导、可扩展、可优化、可分布式执行的运行时系统**。

本文不讲新内容，做三件事：

1. 把十四篇压成一张表与十四段回顾。
2. 列出贯穿全系列的几条线，看同一个概念在各篇里分别是什么样子。
3. 给一套通关自测：判断与计算、跨篇综合、面试题。

各篇末尾的自测检验的是这一篇读懂了没有，这里检验的是十四篇能不能连起来用。

> **读完这十四篇，你应该能回答哪些问题？[^q0] 哪些数字与结论要记住？[^q1] 怎么判断自己是“读过”还是“掌握”了？[^q2]**

下图是各篇之间的依赖：箭头从被依赖的一篇指向用到它的一篇。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：十四篇之间的依赖：箭头从被依赖的一篇指向用到它的一篇
flowchart TB
    P01["<b>01 PyTorch 整体介绍</b><br/>• 三张地图"]
    P02["<b>02 Tensor 与内存布局</b><br/>• stride 与 Storage"]
    P03["<b>03 自动求导与动态计算图</b><br/>• grad_fn 与保存的值"]
    P04["<b>04 nn.Module</b><br/>• 三张登记表"]
    P05["<b>05 训练系统（上）</b><br/>• DataLoader"]
    P06["<b>06 训练系统（下）</b><br/>• Optimizer 与 checkpoint"]
    P07["<b>07 Dispatcher 与算子系统</b><br/>• Operator Table"]
    P08["<b>08 扩展 PyTorch（上）</b><br/>• 加一行：新算子"]
    P09["<b>09 扩展 PyTorch（下）</b><br/>• 加一列：新硬件"]
    P10["<b>10 编译执行与图优化</b><br/>• 捕获、变换、生成"]
    P11["<b>11 性能优化与调试</b><br/>• 时间下界与六类瓶颈"]
    P12["<b>12 分布式 PyTorch（上）</b><br/>• DDP 与 FSDP2"]
    P13["<b>13 分布式 PyTorch（下）</b><br/>• TP、PP、CP、EP"]
    P14["<b>14 PyTorch 的工程体系</b><br/>• 七个关卡"]

    P01 --> P02
    P02 -->|"元数据"| P03
    P03 --> P04
    P04 -->|"同一批 Parameter"| P06
    P05 -->|"batch 与数据位置"| P06
    P02 -->|"stride、dtype"| P07
    P03 -->|"Autograd 是一列"| P07
    P07 --> P08
    P08 -->|"注册与加载"| P09
    P07 -->|"Meta 实现"| P10
    P10 -->|"融合"| P11
    P06 -->|"16 字节 / 参数"| P11
    P11 -->|"时间下界"| P12
    P12 -->|"五类状态"| P13
    P08 -->|"scale_shift"| P14
    P13 --> P14
```

## 一、总览

每一篇的问题、结论和要记住的数字：

| 篇 | 问题 | 一句话结论 | 必记 |
|---|---|---|---|
| [《PyTorch 整体介绍》](/pytorch-overall-introduction.html) | 执行 `torch.add(x, y)` 时，内部发生了什么？ | 绑定解析参数，查两次表，Kernel 算出结果 | 职责五层、源码四层<br/>调用七步 |
| [《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html) | Tensor 到底是什么？ | 一份元数据加一段 Storage；能只改元数据就不复制 | `offset = storage_offset + Σ i_k × stride_k`<br/>(2, 3, 4) 的 stride 是 (12, 4, 1) |
| [《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html) | 链式法则怎样变成一次反向传播？ | 前向建反向节点，反向逐个算 VJP，累加进叶子的 `.grad` | `.grad` 是累加<br/>`gradcheck` 用 float64 |
| [《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html) | 框架怎样找到模型里的参数？ | 赋值时登记进三张表，遍历都沿 `_modules` 递归 | list 里的 Module 不登记<br/>`eval()` 不关梯度 |
| [《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html) | 怎样并行准备数据，断了怎样接着读？ | 靠派发限量；续读靠存生成器状态和已用 batch 数 | 内存里最多 `num_workers × prefetch_factor` 个 batch |
| [《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html) | 谁读谁写参数，恢复要存什么？ | 模型和优化器指向同一批参数；存全七类状态才能逐位一致 | 16 字节 / 参数<br/>`GradScaler` 初值 65536 |
| [《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html) | `x + y` 执行哪段代码，由谁决定？ | Dispatcher 按 DispatchKeySet 查 Operator Table | 普通、`no_grad`、`inference_mode` 各查 2、2、1 次 |
| [《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html) | 怎样加一个算子？ | 先定 Schema，再分四个阶段填一行 | 跨步 2 只用到扇区的 50%，最差搬 8 倍<br/>`opcheck` 查不出反向公式写错 |
| [《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html) | 怎样加一种硬件？ | 占用 PrivateUse1 这一列，缺的算子退回 CPU | 13 个最小算子<br/>退回一次 `x + y` 拷 4 次 |
| [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html) | `torch.compile` 做了什么？ | 捕获、变换、生成各一段，靠 Guard 决定能否复用 | 缓存上限 8 条<br/>`f` 的 launch 从 3 次降到 2 次 |
| [《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html) | 怎样判断慢、定位为什么慢？ | 先算时间下界，再看两条时间线谁在等谁 | 六类时间瓶颈、四类显存问题<br/>A100 ridge point 约 10 和 156 FLOP/Byte |
| [《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html) | 多卡怎样得到同样的梯度，放不下怎样切？ | 五类状态各选复制或分片 | DDP 16P 字节，FSDP2 16P/N<br/>通信 2P 对 3P 个元素 |
| [《分布式 PyTorch（下）》](/pytorch-distributed-tp-pp-cp-and-ep.html) | 一条样本一张卡算不完时怎样切？ | 切层内、层间、序列或 expert，卡间传激活值 | TP 每层每步 4 次 all_reduce<br/>PP 气泡 $$(K-1)/(M+K-1)$$ |
| [《PyTorch 的工程体系》](/pytorch-engineering-system.html) | 怎样做到一直正确、一直可用？ | 每次改动过七关 | 五种 oracle<br/>末尾加带默认值的参数，BC 成立 |

Table: 十四篇的问题、结论与必记

其余各章的安排：

| 章 | 内容 |
|---|---|
| 二 | 逐篇回顾：核心问题、结论、必记、常见误解 |
| 三 | 贯穿全系列的五条线与概念表 |
| 四 | 常见误区 |
| 五 | 通关自测：A 判断与计算 10 题、B 跨篇综合 5 题、C 面试题 8 题、D 掌握判据 |
| 六 | 下一步 |

Table: 本文的章节安排

## 二、逐篇回顾

### 1. PyTorch 整体介绍

**核心问题**：执行 `torch.add(x, y)` 时，PyTorch 内部发生了什么？

**结论**：

- **经过哪几步**：Python API → 绑定解析参数 → `at::add` 选定算子 `aten::add.Tensor` → 第一次查表，取到 Autograd 包装，建 `AddBackward0` → 第二次查表，取到 CPU 实现 → Kernel 算出 `[11, 22, 33]` → 返回带 `grad_fn` 的 `z`。
- **为什么查两次表**：求导和计算分开登记在同一张表的两列里。包装做完记录，去掉 Autograd 这个 Key 再查一次。
- **东西归在哪一层**：按职责分五层，按目录分四层。五层是归类，不是调用的先后顺序。
- **编译在哪里**：普通的一次 `add` 不经过图与编译那一层，加了 `torch.compile` 才经过。

**必记**：

- 源码四层 `torch/` → `torch/csrc/` → `aten/src/ATen/` → `c10/`，上层依赖下层。
- 职责五层：编程接口与应用表达、图表示与编译、算子与分发运行时、设备与通信支撑、计算内核与底层库。
- 普通状态和 `no_grad` 查两次表，`inference_mode` 查一次。
- CPU 上返回时已经算完；CUDA 上提交到 Stream 就返回，计时前要同步。
- 三个数相加，`a + b` 是 1 次算子调用，写成 Python 循环是 15 次。
- `torch.compile` 随 2.0 发布，时间是 2023 年 3 月 15 日。

**常见误解**：「五层就是一次调用从上到下经过的五站」：本例不经过图与编译那一层，Autograd 引擎也不属于某一站。另一个：「Schema 是调用中的一步」：它是算子的约定（参数、默认值、返回值），由绑定和 Dispatcher 使用，自己不执行。

### 2. Tensor 与内存布局

**核心问题**：Tensor 到底是什么？

**结论**：

- **由什么组成**：逻辑视图加物理存储。sizes、strides、storage_offset、dtype、device 说明怎样解释一段内存，数据本身在 Storage 里。
- **下标落在哪一格**：`storage_offset + i × stride[0] + j × stride[1]`。
- **哪些操作不复制**：切片、`transpose`、`permute`、`view`、`expand` 只新建一份元数据，与原 Tensor 共享 Storage。
- **什么时候必须复制**：目标形状在现有存储上找不出一组 stride 时。`reshape` 这时抄一份，`view` 直接报错。
- **什么时候释放**：最后一个指向 Storage 的 Tensor 消失时，再小的 view 也算一个。

**必记**：

- 连续布局的 stride 从最后一维往前累乘：shape (2, 3, 4) 的 stride 是 (12, 4, 1)。
- 相邻两维能并成一块的条件：`strides[i] = sizes[i+1] × strides[i+1]`。新形状的每一维都落在某一块之内，`view` 就成功。
- 广播把 stride 设为 0：同一格被读多次，不复制。
- `float16` 最大 65504，`bfloat16` 的范围与 `float32` 相当、精度更低。
- `clone()` 复制数据但仍连着计算图；`detach()` 断开计算图但仍共享数据；两者都要，写 `detach().clone()`。
- Storage 释放后显存先回到缓存分配器：allocated 下降，reserved 不降。

**常见误解**：「不连续就不能 `view`」：`torch.arange(12).view(2, 6)[:, ::2]` 不连续，`view(-1)` 照样成功。另一个：「`del x` 之后显存就还给驱动了」：先要没有别的引用，还要 `empty_cache()`。

### 3. 自动求导与动态计算图

**核心问题**：模型输出发生变化时，参数应该沿着什么方向、以多大的幅度变化？

**结论**：

- **方向和幅度从哪里来**：loss 对每个参数的梯度。每一步只算「上游梯度乘本步的 Jacobian」（VJP），不构造 Jacobian。
- **怎样知道沿哪条路算**：前向每执行一个需要梯度的算子，就建一个反向节点，`backward()` 沿节点走回参数。
- **为什么从 loss 往回走**：loss 只有一个，参数有很多个，走一遍就得到全部梯度。
- **梯度放在哪里**：累加进叶子的 `.grad`，由 `zero_grad()` 清掉。

**必记**：

- 没有 `grad_fn` 就是 leaf；反向默认只写需要梯度的 leaf 的 `.grad`。
- 反向节点保存前向的输入或输出，这些保存值大多是激活，随 batch 增长。
- `y = Wx`：算 `x` 的梯度要用 `W`，算 `W` 的梯度要用 `x`，`W.grad[i, j] = v[i] × x[j]`。
- 梯度累积 k 次，每个 loss 先除以 k。
- `no_grad()` 不建图；`inference_mode()` 还跳过 Autograd 分发和版本计数，产出的 Tensor 不要再拿去训练；两者都不等于 `model.eval()`。
- 自己写的 backward 用 `gradcheck` 核对，输入必须是 float64。

**常见误解**：「`backward()` 会覆盖上一次的梯度」：它是累加，两次 3 和 4 得到 7。另一个：「训练循环里 `losses.append(loss)` 会留住每一步的激活」：普通 `backward()` 之后激活已经释放，留住激活的是没有 `backward()` 的验证循环，或用了 `retain_graph=True`。

### 4. nn.Module——登记、遍历与调用

**核心问题**：写下 `self.fc = nn.Linear(4, 8)` 之后，`parameters()`、`.to()`、`train()`、`state_dict()` 是怎么找到这个 `Linear` 和它的权重的？`model(x)` 与 `model.forward(x)` 又差在哪里？

**结论**：

- **怎样登记**：`__setattr__` 按值的运行时类型，把它记进实例的 `_modules`、`_parameters`、`_buffers` 三张表之一。
- **怎样找到**：这几个 API 都从根沿 `_modules` 递归，对每个节点的表做同一件事。
- **`state_dict` 是什么**：遍历得到的「路径名 → Tensor」字典，没有类定义、超参数和训练状态。
- **`model(x)` 多做了什么**：经过 `__call__`，在 `forward` 前后执行登记在这个实例上的 hook。

**必记**：

- 包在 list 里的 Module、普通 Tensor 都不会登记，前向照常能跑，优化器却看不到，要用 `ModuleList`、`nn.Parameter`、`register_buffer`。
- `.to()` 给 Parameter 换数据、对象不换；给 Buffer 换表项。
- `eval()` 只改 `training` 标志，不关梯度记录；推理要再加 `inference_mode()`。
- `state_dict()` 返回引用，训练继续时它跟着变，要留一份就 `clone()`。
- DDP 包一层，键多出 `module.`；`torch.compile` 包一层，键多出 `_orig_mod.`。保存时取里面的模型。
- `load_state_dict` 默认把值拷进原有的 Parameter；`assign=True` 换成新对象，优化器要在加载之后建。

**常见误解**：「`strict=False` 没报错就是加载成功了」：键多一层前缀时一个都对不上，模型仍是随机初始值，要看返回的 `missing_keys`。另一个：「`Net` 有 243 个参数，`_parameters` 表里就有它们」：参数在各个叶子模块自己的表里，`Net` 的这张表是空的。

### 5. 训练系统（上）——DataLoader

**核心问题**：多个 worker 进程怎样并行准备数据，又不把内存撑爆？训练在一轮中间断了，怎样从断的地方接着读？

**结论**：

- **怎样并行**：主进程把样本编号分好组，轮流派给各个 worker；一个 batch 由一个 worker 从取样本做到 `collate`，经共享内存交回，主进程默认按派发顺序交给训练循环。
- **怎样限量**：两种队列都没有设容量，靠派发限量。一开始派出 `num_workers × prefetch_factor` 个 batch 的索引，训练循环取走一个才补派一个。
- **随机性归谁管**：样本顺序由主进程的 `generator` 决定，与 `num_workers` 无关；数据增强由每个 worker 的种子 `base_seed + k` 决定，换 `num_workers` 就会变。
- **怎样续读**：记两样东西，这一轮开始前 `generator` 的状态，和这一轮已经用完的 batch 数 `consumed`。恢复时重新生成同一个排列，在 Sampler 里跳过已经用完的。

**必记**：

- 内存里做好未取走的 batch 最多 `num_workers × prefetch_factor` 个，`prefetch_factor` 默认 2。4 个 worker、每个 batch 256 张 3 × 224 × 224 的 float32 图片，上限约 1.23 GB。
- GPU 不等数据的条件：单个 worker 准备一个 batch 的时间 ÷ `num_workers` ≤ 训练一步的时间。
- `spawn` / `forkserver` 要求主模块有 `__main__` 保护，Dataset 和 `collate_fn` 能 pickle。Linux 从 Python 3.14 起默认是 `forkserver`。
- `pin_memory=True` 把进锁页内存的那次拷贝挪到另一个线程，`non_blocking=True` 让 CPU 不等拷贝完成，两个一起开才有效。拷贝和计算在同一条 stream 里，仍然先后执行。

**常见误解**：「续读时存下中断那一刻的随机数状态就行」：整轮的排列在取第一个 batch 时就生成了，从中断那一刻的状态出发得到的是一个新排列。另一个：「`IterableDataset` 开几个 worker 就快几倍」：不分片时每个 worker 都从头读一遍，样本重复 `num_workers` 次。

### 6. 训练系统（下）——Optimizer、混合精度与 checkpoint

**核心问题**：拿到 batch 之后，模型、优化器各自持有什么，谁读、谁写同一批参数？训练中断后，要恢复哪些状态，才能和没中断过一样？

**结论**：

- **谁持有什么**：模型和优化器的 `param_groups` 指向同一批 Parameter 对象；优化器的 `state` 另存每个参数的统计量，第一次 `step()` 才创建。
- **谁读谁写**：`backward()` 把梯度累加进 `.grad`；`step()` 读 `.grad`，原地改参数的值；下一次前向读到的就是新值。
- **混合精度改了什么**：参数仍是 float32，autocast 按算子选执行时的精度。float16 的范围窄，要 `GradScaler` 先放大 loss；bfloat16 不需要。
- **恢复什么**：模型、优化器、调度器、缩放器的 `state_dict`，训练进度，数据位置（`epoch_rng`、`consumed`），随机数状态。都恢复了，文中例子的参数与不中断时逐位相同。

**必记**：

- 每个参数 16 字节 = 参数 4 + 梯度 4 + `exp_avg` 4 + `exp_avg_sq` 4，一半是优化器状态。
- AdamW 第一步每个参数的步长都等于学习率，只看梯度的符号；之后方向一致的走大步，来回摆动的走小步。
- 梯度累积每份的 loss 除以份数；各份大小不等时，要求和后除以总数。
- `.grad is None` 的参数 `step()` 整个跳过，权重衰减也不做。
- `GradScaler` 初值 65536，溢出就跳过这一步并减半，连续 2000 步正常则翻倍。先 `unscale_` 再裁剪梯度。
- 模型的 `state_dict` 按名字对齐，优化器的按位置对齐。先构造全部对象、把模型放到设备上，再加载优化器，随机数状态最后恢复。

**常见误解**：「冻结了参数，这一层就完全不变了」：BatchNorm 的 `running_mean` 是 Buffer，训练状态下的前向仍会改它。另一个：「恢复后 loss 接得上就说明恢复对了」：loss 是更新之前算的，漏掉优化器状态时第一步的 loss 完全一样，参数却从这一步起就偏了。

### 7. Dispatcher 与算子系统

**核心问题**：`z = x + y` 到底执行了哪段代码，由谁决定？

**结论**：

- **由谁决定**：Dispatcher。它查一张表（Operator Table）：一个算子一行，一个 DispatchKey 一列，格子里是函数。
- **依据什么**：DispatchKeySet，由输入 Tensor 自带的 Key 和线程局部状态现算，取其中优先级最高的一列。
- **执行了哪段代码**：`x` 需要梯度时查两次表。第一次取到 AutogradCUDA 格的包装，记录 `AddBackward0`；去掉 Autograd 后第二次取到 CUDA 格的 `wrapper_CUDA_add_Tensor`，由它定输出、启动 Kernel。
- **格子是谁填的**：开发者写 Schema、反向公式和函数主体，torchgen 生成入口和注册代码，共享库加载时填进表里。

**必记**：

- Schema 是一行表的契约（参数、返回值、alias、mutability），不是调用经过的一站。
- `add.Tensor`、`add.out`、`add_.Tensor` 是三行，各自注册实现；重载在 Python 绑定里选，进了 Dispatcher 不再换行。
- 合并 KeySet 的三步：各输入取 OR → 加 TLS included、减 TLS excluded → 用非 fallthrough 掩码去掉没事可做的 Key。
- 普通状态、`no_grad`、`inference_mode` 分别查两次、两次、一次表。
- 实现函数有五种写法：TensorIterator、直接 Kernel、厂商库、Composite、Meta。只有 Composite 会再进 Dispatcher：一次 `torch.softmax` 一共进三次。
- 没写 `dispatch` 的算子注册到 `CompositeImplicitAutograd`，后端格和 Autograd 格都填同一个函数，反向由子算子各自记录。

**常见误解**：「`requires_grad=False` 的 Tensor 不经过 Autograd」：它的 KeySet 里同样有 Autograd Key，包装被调用之后才去读 `requires_grad`。另一个：「所有算子都走 TensorIterator」：矩阵乘走 cuBLAS，softmax 用直接 Kernel。

### 8. 扩展 PyTorch（上）——C++ 扩展与自定义算子

**核心问题**：PyTorch 里没有的算子，怎样写一个接进去，让它像自带的算子一样能选设备、能求导、能被编译？

**结论**：

- **接进哪里**：给 Operator Table 加一行。先定 Schema，再分四个阶段填格子，换实现时 Schema 不变。
- **四个阶段**：Python 实现（`custom_op`，留作参考答案）→ C++ 写的 CPU 实现 → CUDA 实现 → 反向与 Fake。
- **C++ 代码怎样变成算子**：编成 `.so`，加载时静态初始化执行 `TORCH_LIBRARY`，把 Schema 和函数指针登记进表里。pybind11 导出的只是普通函数，不进表。
- **能求导、能编译**：`register_autograd` 填 Autograd 格子，`register_fake` 让编译器推断输出的 shape 和 stride。

**必记**：

- 实现要处理四件事：device（`CUDAGuard` 与当前 stream）、dtype（`AT_DISPATCH`）、stride（`contiguous()` 或 `TensorIterator`）、生命周期（`data_ptr` 只在 Tensor 存活期间有效）。
- block 数 = `(n + threads - 1) / threads`，Kernel 里要有 `if (i < n)`。
- 一个 warp 32 个线程各读 4 字节：连续访问取 4 个 32 B 扇区；隔一个读一个取 8 个，有效 50%；最差取 32 个，搬运量是连续时的 8 倍。
- `AT_DISPATCH_FLOATING_TYPES_AND_HALF` 不含 bfloat16。
- `opcheck` 查 Schema、反向是否放错格子、Fake 与真实输出是否一致、编译前后是否相同。漏注册反向、反向公式写错，它都查不出，要靠 `gradcheck`，而且必须用 float64。
- 扩展针对一个 PyTorch 主次版本编译，换版本要重新编译；例外是只用 LibTorch Stable ABI 的扩展。

**常见误解**：「没注册反向会报错」：C++ 定义的算子只给一条警告，`x.grad` 是 `None`，参数悄悄不更新。另一个：「连续输入测对了就行」：忽略 stride 的实现传入 `x.t()` 时，每个数都算对了，位置却放错，也不报错。

### 9. 扩展 PyTorch（下）——用 PrivateUse1 接入新硬件

**核心问题**：一块 PyTorch 源码里没有的加速卡，要登记什么，`x + y` 才能跑？卡上没写加法，结果又是谁算出来的？

**结论**：

- **占哪一列**：PyTorch 预留了后端 Key PrivateUse1，树内没有任何 kernel 为它注册。一个进程只能有一个 PrivateUse1 后端。
- **登记什么**：设备名（`rename_privateuse1_backend`）、设备运行时（Guard 切换当前设备，Allocator 分配内存）、算子。扩展包通过 entry point 在 `import torch` 时自动加载。
- **先写哪些算子**：13 个只管内存的（`empty`、`view`、`as_strided`、`_copy_from` 等），没有一个做计算。
- **谁算的加法**：CPU。`add.Tensor` 走 Codegen 生成的默认实现，在卡上分配 `out` 再调 `add.out`；`add.out` 落到回退函数，把三个张量拷到主机，算完拷回。

**必记**：

- 一格的来源依次看四处：直接注册、默认实现、拆成小算子、后端回退。
- `x + y` 退回 CPU 要四次拷贝：`x`、`y`、`out` 三次下行，`out` 的副本一次上行。`out` 的旧值没有用也要拷，因为从 Schema 只看得出它会被改写。
- 视图算子不能回退：结果要和原张量共用同一块设备存储。
- 接入顺序：改名 → Guard 与 Allocator → 13 个最小算子 → 全局回退 → 按 Profiler 补热点算子 → Dynamo 与 Inductor 的登记。

**常见误解**：「接入新硬件要把几千个算子都实现一遍」：最小集合加全局回退就能让绝大多数算子得到正确结果，之后按需补。另一个：「能跑就说明在卡上算」：回退是静默的，只会觉得慢，要用 Profiler 找。

### 10. 编译执行与图优化

**核心问题**：`torch.compile` 到底做了什么？

**结论**：

- **编译一次做什么**：前端 Dynamo 从字节码里取出 Tensor 计算，记成 FX Graph；中端 AOTAutograd 得到反向图；后端 Inductor 把相邻的逐元素算子融合，生成 Triton 或 C++ 源码。
- **什么时候编译**：第一次调用时，不是写下 `torch.compile(f)` 时。
- **什么时候复用**：每次调用先查 Guard，全部成立就执行已有产物，都不成立就再编译一份。
- **取不出来的代码怎么办**：在那里断图（Graph Break），交还 Python 执行。
- **没有 Python 的进程怎么用**：`torch.export` 导出整张图，AOTInductor 编译成共享库；捕获不了就报错，不断图。

**必记**：

- 条件读 shape，编译时能算出来，特化成一支并记 Guard；条件读数值，编译时不知道，断图。
- `f` 的四次调用，batch 为 128、128、256、32：编译、复用、重编译（第 0 维变成符号，Guard 是 `s0 > 64`）、再编译 `tanh` 那一支。
- 一个函数默认最多 8 个缓存条目，超过就退回 Eager。
- `add` 加 `relu` 融合后，访存从约 4N 降到约 2N，launch 从 2 次降到 1 次；`mm` 是外部 Kernel，不参与融合。
- 整个编译区域在 Eager 的反向图里只是一个 `grad_fn` 节点。
- 手写的算子用自定义图 pass 换进图里，挂在 post-grad 钩子上就不用另写反向；匹配不到时不报错，要数替换了几处。
- 导出的图只有示例输入走到的那一支；两支都要，用 `torch.cond`，并把那一维声明成动态。

**常见误解**：「`torch.compile` 把 Python 翻译成 CUDA」：它只取出 Tensor 计算，其余仍由 Python 执行。另一个：「编译后的函数换了 shape 会算错」：Guard 不通过就不会进入那份产物；AOTInductor 的共享库才默认不检查 shape。

### 11. 性能优化与调试

**核心问题**：如何判断一个 PyTorch 程序慢，以及如何定位它为什么慢？

**结论**：

- **怎样算慢**：先从形状、dtype 和硬件规格算出时间下界，再用同步过的计时量实际时间，实际 ÷ 下界就是慢几倍。
- **慢在哪一侧**：CPU 提交、GPU 执行是两条异步的时间线，step 时间由较长的一条决定。看录制区间里 GPU 忙的比例 $$G/W$$ 和 CPU 忙的比例 $$C/W$$。
- **六类时间瓶颈**：CPU 侧 Python-bound、Launch-bound；GPU 侧 Memory-bound、Compute-bound；两侧之间 Sync-bound；输入 Data-bound。
- **四类显存问题**：真的不够、碎片、泄漏、峰值，用 memory snapshot 区分。
- **先改什么**：先让 GPU 不用等，再换低精度，再融合。优化是把瓶颈从一类推到另一类。

**必记**：

- 一个 Kernel 的下界：$$T \ge \max(\text{数据量}/\text{带宽},\ \text{运算量}/\text{算力})$$；一个 step 的下界是各算子之和。
- A100：fp32 19.5 TFLOP/s、bf16 312 TFLOP/s、带宽 2 TB/s，ridge point ≈ 10 和 156 FLOP/Byte。
- 临界提交成本 = 整步下界 ÷ 提交次数。案例基线 9.38 ms ÷ 1638 ≈ 5.7 µs，每次提交超过它就是 launch-bound。
- `add` 加 `relu`：两个 N 元输入时访存 5N → 3N，`bias` 广播时约 4N → 2N。
- 案例每个样本的下界（A100，推算）：9.38 → 8.32（fused 优化器）→ 7.86（batch 32）→ 1.59（bf16）→ 1.02（`torch.compile`，理想融合）→ 0.67 ms（SDPA）。checkpoint 把峰值从 4.33 GB 降到 1.25 GB，每个样本却多 26%，不采用。
- 混合精度下静态显存仍是 16 字节 / 参数，省的是激活值。

**常见误解**：「GPU 利用率低就去优化 Kernel」：利用率低说明 GPU 在等 CPU、等同步或等数据，这时改 Kernel 没有用。另一个：「`reserved` 高是泄漏」：那是分配器的缓存；泄漏看的是每步结束时 `allocated` 有没有抬高。

### 12. 分布式 PyTorch（上）——DDP 与 FSDP2

**核心问题**：多卡怎样算出和单卡一样的梯度？参数放不下时怎样切？通信能不能藏在计算后面？

**结论**：

- **统一的看法**：数据、参数、梯度、优化器状态、激活值这五类状态，每一类要么复制，要么分片。每个决定对应一种集合通信和一个时机。
- **和单卡一样的梯度**：各 rank 算自己那部分样本，再取平均。条件是 loss 取平均、各 rank 样本数相同、没有 BatchNorm 这类跨样本的层。DDP 用 all_reduce 做这件事。
- **参数放不下**：FSDP2 把参数、梯度、优化器状态都按 `Shard(0)` 切开，算到某一层才 all_gather，梯度算完 reduce_scatter 回去。计算本身没有切。
- **藏通信**：集合通信异步发起时跑在单独的 Stream 上，紧接着的计算不依赖它才能重叠。DDP 靠分桶，FSDP2 靠 prefetch，跨节点时 HSDP 把计算必须等的 all_gather 留在节点内。

**必记**：

- all_reduce = reduce_scatter + all_gather。DDP 做整个，FSDP 只对梯度做前一半。
- ring all_reduce 每个 rank 收发 $$2(N-1)/N \cdot n$$ 字节，共 $$2(N-1)$$ 步。
- 每 rank 静态显存（字节）：DDP 16P，ZeRO-1 4P + 12P/N，ZeRO-2 2P + 14P/N，ZeRO-3 / FSDP2 16P/N。
- 通信按元素数 DDP 2P、FSDP2 3P；参数用 bf16、梯度用 fp32 时，两者都是 8P 字节。
- 单向带宽：NVLink（H100）450 GB/s，NDR 网卡 50 GB/s，每张 GPU 差 9 倍。
- 案例（H100，推算）：1B 用 DDP，每卡 60.3 GB，通信约为计算的 14%；8B 的静态状态 128.5 GB，DDP 放不下，FSDP2 加 checkpointing 每卡 39.2 GB，通信约 12%；总 batch 不变扩到 32 卡，通信占比升到 59%，改用 HSDP，每卡 24.1 GB。

**常见误解**：「FSDP2 省显存也省通信」：它不省通信，按元素数比 DDP 多一个 P，省的是 16P → 16P/N 的显存。另一个：「HSDP 大幅减少跨节点流量」：每个节点送出的字节数只少两成多（62.2 → 48.2 GB），主要好处是计算不用等跨节点的参数。

### 13. 分布式 PyTorch（下）——TP、PP、CP 与 EP

**核心问题**：一层算不完、层数太多、序列太长、expert 太多，各切哪里？切开之后，卡与卡之间要传什么？

**结论**：

- **一层太大用 TP**：切层内的矩阵，列并行直接接行并行，MLP 前向只通信一次。
- **层数太多用 PP**：按层分成 K 个 stage，一个 batch 切成 M 个 micro-batch 依次流过，只在 stage 边界传激活。
- **序列太长用 CP**：每个 rank 持有一段 token，只有 attention 要传 K、V。
- **expert 太多用 EP**：每个 rank 持有几个完整的 expert，token 用两次 all_to_all 送过去、送回来。
- **传的是什么**：都是激活值，大小由 batch 和序列长度决定，不由参数量决定；TP 和 EP 的通信在关键路径上，尽量留在节点内，PP 适合跨节点。

**必记**：

- TP 每层每步 4 次 all_reduce（前向 2、反向 2），逻辑量 $$16\,BSHL$$ 字节。Sequence Parallel 不增加通信，把层边界上复制的激活也切成 1/N。
- PP 的气泡 $$(K-1)/(M+K-1)$$：K = 4 时，M = 4 是 43%，M = 32 是 9%。1F1B 不减少气泡，它让激活显存 ∝ K 而不是 M。
- CP 用 zigzag 切分让各 rank 算得一样多：8 个 token、4 个 rank，按顺序切是 3 / 7 / 11 / 15 格，zigzag 都是 9 格。
- 多维 mesh 的最后一维落在同一台机器内，留给 TP。
- 案例（H100，推算）：70B 的静态状态 1129 GB，至少切成 32 份。4 机 32 卡、网卡配满时，先试 FSDP2 跨 32 卡（通信 1.37 s 对计算 2.39 s）；跨节点慢时用 TP = 8 加 PP = 4。
- 8B、128k 序列：不切序列每卡 180 GB，CP = 8 后 39.2 GB，通信约 100 ms 对计算 3.27 s。

**常见误解**：「卡多就该上 TP」：TP 的通信要直接加在计算上，8B 结构 TP = 8，节点内 67 ms，跨节点 602 ms，而计算只有 100 ms。另一个：「显存不够就用 FSDP2」：它只分片状态，长序列超出的是激活值，要切序列。

### 14. PyTorch 的工程体系——一次改动如何安全地到达用户

**核心问题**：PyTorch 每天都在改，它是怎么做到一直正确、一直可用的？

**结论**：

- **靠什么**：一次改动从写下到进入用户的生产环境要过七关：本地构建能跑、结果正确、没有变慢、审查与 CI 合入、发布、用户升级不坏、使用者跟随演进。
- **守住什么**：第二关守正确性，第三关守性能，第六关守兼容性；其余几关让这些检查跑得起来、绕不过去。
- **怎样测得过来**：组合太多，测试不能手写。每个算子写一份声明（OpInfo），测试写成模板，两者相乘生成几十万个测试。
- **使用者要做什么**：把驱动、CUDA、PyTorch、扩展、上层框架当成一组版本固定下来，升级按八步走，坏了整组退回。

**必记**：

- 五种 oracle：参考实现、数学恒等式、跨后端一致、跨模式一致、元数据一致。新算子至少要有前两种之一。
- 5 × 2 × 6 × 3 × 3 = 540 种组合 / 算子，约 700 条 OpInfo 就是 378 000 种。
- `gradcheck` 必须用 float64：f(x) = x²、x = 3，用 float32 差分算出 5.72，正确值是 6。
- 噪声 ±3% 时，阈值不能低于 1.06；取 1.15，要慢到 1.22 倍才保证发现。
- 合入前跑 `pull` 和 `trunk`；100 个失败率 0.1% 的测试，会让 9.5% 的 PR 无故变红。
- Schema 末尾加带默认值的参数：BC 成立；FC 在没有显式传这个参数时成立。改名、插在中间、不给默认值，两样都不成立。
- 约两个月一个小版本；弃用的 Python API 警告后至少再留一个小版本；C++ API 没有保证，默认每个小版本重编，稳定 ABI 的 C 接口承诺至少两年。

**常见误解**：「flaky 测试重跑到过就行」：一直没人管，大家就会习惯忽略红色的 CI。PyTorch 由机器人开 issue 禁用、定期重跑、稳定后恢复。另一个：「Schema 没变就是兼容的」：把 `alpha * x + beta` 改成 `alpha * (x + beta)`，Schema 一字不变，旧模型的结果却变了。

## 三、贯穿全系列的几条线

### 1. Tensor 的元数据决定访存

shape、stride、dtype 不只解释 `view` 为什么不复制，还决定下面每一层要搬多少字节。

| 篇 | 在这一篇里的样子 | 数字 |
|---|---|---|
| [《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html) | stride 决定下标落在哪一格，也决定顺着读还是跳着读 | 一条 64 字节的缓存行，按行读用满 16 个 float32，按列读只用 1 个 |
| [《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html) | TensorIterator 读入 shape、stride、dtype，统一处理广播和遍历顺序，算子只写一个元素怎样算 | 广播那一维的 stride 是 0 |
| [《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html) | 自己写的 Kernel 要自己处理 stride：先 `contiguous()`，或用 TensorIterator | 一个 warp 连续读取 4 个扇区，隔一个读取 8 个，最差 32 个 |
| [《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html) | 逐元素算子的时间由字节数除以带宽决定 | fp32 换成 bf16，字节数减半，时间下界也减半 |

Table: Tensor 元数据在各篇里的作用

### 2. Autograd 是 Operator Table 的一列

求导没有另起一套系统，它是同一张表里优先级更高的一列。

| 篇 | 在这一篇里的样子 | 数字 |
|---|---|---|
| [《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html) | 用户看到的一面：`grad_fn`、保存的值、`.grad` | 梯度 3 和 4 累加得 7 |
| [《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html) | 这一列的包装由 torchgen 按 `derivatives.yaml` 生成，做完记录后去掉自己，再次分发 | 需要求导的 `add` 查 2 次表 |
| [《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html) | 自定义算子要自己填这一格：`register_autograd` | C++ 定义的算子漏填时只有一条警告，`x.grad` 是 `None` |
| [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html) | AOTAutograd 提前得到反向图，运行时整段编译区域只剩一个节点 | `f` 的反向节点从 3 个变成 1 个 |
| [《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html) | DDP 的 hook 挂在把梯度写进 `.grad` 的节点上，桶满就发起 all_reduce | 每桶 25 MiB |
| [《PyTorch 的工程体系》](/pytorch-engineering-system.html) | `gradcheck` 用数值差分核对反向公式 | float64 才准，float32 把 6 算成 5.72 |

Table: Autograd 在各篇里的样子

### 3. 每次提交都有固定成本，所以要少而大

一个算子不管处理多少数据，从 Python 到启动 Kernel 的 CPU 开销大致不变。通信也一样：每条消息都有固定延迟。

| 篇 | 在这一篇里的样子 | 数字 |
|---|---|---|
| [《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html) | 成本的来源：入口、分发、执行 | 一次 `torch.softmax` 进 3 次 Dispatcher |
| [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html) | 把几个算子合成一个 Kernel | `f` 的热路径：launch 3 → 2，中间 Tensor 2 → 0 |
| [《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html) | 整步下界 ÷ 提交次数 = 临界提交成本，超过它就是 launch-bound | 基线 5.7 µs；fused 优化器后 17 µs；batch 32 时 470 µs |
| [《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html) | 小消息的时间都花在固定延迟 α 上，所以把梯度攒成桶再发 | 每桶 25 MiB |
| [《PyTorch 的工程体系》](/pytorch-engineering-system.html) | 用指令数守住 CPU 侧的开销，它比计时稳定 | 计时噪声 ±3% 时，阈值不能低于 1.06 |

Table: 固定成本在各篇里的样子

### 4. 每个参数 16 字节

float32 加 Adam 时，每个参数对应四块各 4 字节：参数、梯度、`exp_avg`、`exp_avg_sq`。

| 篇 | 在这一篇里的样子 | 数字 |
|---|---|---|
| [《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html) | 这笔账的来源 | 4 + 4 + 4 + 4，一半是优化器状态 |
| [《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html) | 静态显存与 batch 无关，激活值随 batch 增长；混合精度只减少后者 | 案例模型 3783 万个参数，静态部分约 605 MB |
| [《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html) | DDP 每卡都存一份，FSDP2 切成 1/N | 8B 模型 128.5 GB，8 卡分片后每卡 16.1 GB |
| [《分布式 PyTorch（下）》](/pytorch-distributed-tp-pp-cp-and-ep.html) | 一个节点 8 张卡也放不下时，要跨节点切 | 70B 模型 1129 GB，8 卡分片每卡 141 GB，32 卡分片每卡 35.3 GB |

Table: 16 字节 / 参数在各篇里的样子

### 5. 契约与实现分开

Schema 规定一个算子的参数、返回值、会不会改写输入；每个后端怎样实现，各写各的。

| 篇 | 在这一篇里的样子 | 数字 |
|---|---|---|
| [《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html) | Schema 声明一行，实现逐格登记 | `add`、`add_`、`add.out` 是三行 |
| [《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html) | Schema 先定下来，Python、C++、CUDA 三次换实现都不改它 | 四个阶段共用一个 Schema |
| [《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html) | 回退函数只看 Schema 就能处理任何算子，也只能知道 Schema 写了的事 | 四次拷贝里有一次拷的是 `out` 没用的旧值 |
| [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html) | 编译器用 Fake 实现推断输出，不碰真实数据 | 缺 Fake 时默认断图，`fullgraph=True` 时报错 |
| [《PyTorch 的工程体系》](/pytorch-engineering-system.html) | 改 Schema 要过 BC / FC 检查，改实现只要过测试 | 改实现重编 1 个文件，改 Schema 重编所有包含相关头文件的源文件 |

Table: 契约与实现分开在各篇里的样子

### 6. 概念对照

| 概念 | 出现在 | 关系 |
|---|---|---|
| FakeTensor / Meta | [《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)<br/>[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)<br/>[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)<br/>[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)<br/>[《PyTorch 的工程体系》](/pytorch-engineering-system.html) | 只有元数据、没有数据的 Tensor<br/>Meta 实现只推断输出的 shape 和 dtype<br/>自定义算子用 `register_fake` 补上<br/>编译全程在 FakeTensor 上进行<br/>元数据一致是五种 oracle 之一 |
| 两条异步时间线与 Stream | [《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html)<br/>[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)<br/>[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html) | pinned memory 加 `non_blocking`，CPU 不等拷贝<br/>计时前要同步；谁等谁决定瓶颈属于哪一类<br/>通信在单独的 Stream 上，才能与计算重叠 |
| `state_dict` 与恢复 | [《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html)<br/>[《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html)<br/>[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)<br/>[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)<br/>[《PyTorch 的工程体系》](/pytorch-engineering-system.html) | 键从哪里来<br/>数据读到哪里<br/>一个 checkpoint 里要有的全部状态<br/>各卡存各自的分片，换卡数也能加载<br/>`_version` 让旧 checkpoint 能在新版本加载 |
| 融合 | [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)<br/>[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html) | 编译器怎样决定哪些算子合在一起<br/>两个 N 元输入的 `add` 加 `relu`，访存 5N → 3N |
| 低精度 | [《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)<br/>[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)<br/>[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html) | float16 最大 65504，bfloat16 范围与 float32 相当<br/>float16 要 `GradScaler`，bfloat16 不用<br/>A100 上 bf16 矩阵乘的峰值算力是 fp32 的 16 倍 |
| 复制与分片 | [《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)<br/>[《分布式 PyTorch（下）》](/pytorch-distributed-tp-pp-cp-and-ep.html) | 状态分片，计算不切：`Shard(0)` 的参数算之前凑齐<br/>计算也切：列并行、行并行，部分和再相加 |

Table: 跨篇出现的概念及其关系

## 四、常见误区

| 误区 | 为什么错 | 正确的说法 | 出处 |
|---|---|---|---|
| PyTorch 是一个 Python 库 | Python 只是表达与控制层 | Python 表达和组织，C++ 运行时分发和求导，各后端的 Kernel 执行 | [《PyTorch 整体介绍》](/pytorch-overall-introduction.html) |
| 不连续的 Tensor 不能 `view` | 条件是目标形状能不能用一组 stride 表达，不是连不连续 | 能表达就共享，不能表达时 `reshape` 复制、`view` 报错 | [《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html) |
| `del x` 后显存就释放了 | 小 view 仍持有同一段 Storage；释放的块先回到缓存 | 用 `.clone()` 切断共享；`reserved` 不降是缓存，不是泄漏 | [《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html) |
| 把 `loss` 存进 list 只是保存一个数 | 没有 `backward()` 的验证循环里，`loss` 通过 `grad_fn` 留住整张图和激活 | 用 `loss.item()` 或 `.detach()`，验证循环放进 `no_grad()` | [《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html) |
| `model.eval()` 关闭了梯度 | 它只改 `training` 标志，影响 Dropout、BatchNorm | 评估时 `eval()` 和 `inference_mode()` 一起用 | [《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html) |
| `self.layers = [nn.Linear(...), ...]` 会被 Module 管理 | list 不会被登记 | 用 `nn.ModuleList`，否则不进优化器、不进 `state_dict`、不随 `.to()` 走 | [《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html) |
| 续读时存下中断那一刻的随机数状态就行 | 整轮的排列在取第一个 batch 时就生成了 | 存这一轮开始前的生成器状态，加上已经用完的 batch 数 | [《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html) |
| 恢复后 loss 接得上，就说明恢复对了 | loss 是更新之前算的，漏掉优化器状态时第一步的 loss 也一样 | 多跑几步再比，或直接逐位比较参数 | [《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html) |
| Dispatcher 是按 device 的 if / else | Key 由元数据与线程局部状态合成，功能 Key 做完事再次分发 | 一次调用可以查多次表；需要求导的 `add` 查两次 | [《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html) |
| `opcheck` 过了，算子就写对了 | 它不检查反向公式和数值 | 数值对照参考实现，反向用 float64 的 `gradcheck`，再加非连续输入 | [《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html) |
| 接入新硬件要实现几千个算子 | 默认实现和后端回退能处理大多数 | 先写 13 个管内存的，再按 Profiler 补热点 | [《扩展 PyTorch（下）》](/extending-pytorch-new-hardware-with-privateuse1.html) |
| `torch.compile` 把 Python 翻译成 CUDA | 它只取出 Tensor 计算 | 取不出来的地方断图，由 Python 执行；假设记成 Guard | [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html) |
| 换 batch size 变慢是编译器的 bug | 第一次换 shape 会重编译，把这一维变成符号 | 默认只慢一次；每次都慢，查 `dynamic=False` 或被特化的维度 | [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html) |
| GPU 利用率低就优化 Kernel | 利用率低说明 GPU 在等 CPU、同步或数据 | 先归到 Python、launch、sync、data-bound 之一，解决后再谈 Kernel | [《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html) |
| 低精度总能加速 | launch-bound 时提交次数不变，GPU 本来就在等 | 先解决 CPU 侧的问题，再上 bf16 | [《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html) |
| FSDP2 比 DDP 省显存也省通信 | 参数分片后，用之前要凑齐，多出一个 P | 按元素数 3P 对 2P；bf16 参数加 fp32 梯度时按字节相同；省的是 16P → 16P/N 的显存 | [《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html) |
| 加卡就该线性加速 | 每卡的通信量几乎不变，计算却变少 | 四组原因：通信时间、同步等待、计算效率、算法效率 | [《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html) |
| 卡多就该上张量并行 | TP 的通信在关键路径上，直接加在计算时间上 | 状态放得下、通信藏得住，先用 FSDP2；一层算不动或卡数多于样本数时再用 TP | [《分布式 PyTorch（下）》](/pytorch-distributed-tp-pp-cp-and-ep.html) |
| 给 Schema 加参数一定破坏兼容 | 末尾带默认值的参数，旧模型照样能加载 | BC 成立；FC 在没有显式传这个参数时也成立 | [《PyTorch 的工程体系》](/pytorch-engineering-system.html) |

Table: 常见误区与正确说法

## 五、通关自测

### A. 判断与计算（10 题）

1. 形状 `[3, 4, 5]` 的连续 Tensor，stride 是什么？`x.permute(2, 0, 1)` 之后 shape 与 stride 是什么、连续吗？

   <details markdown="1"><summary>答案</summary>

   stride 是 `(20, 5, 1)`。permute 后 shape `[5, 3, 4]`、stride `(1, 20, 5)`，不连续，只重排了元数据，没有复制数据。此时 `view(-1)` 报错，`reshape(-1)` 会复制。

   </details>

2. `x = torch.zeros(4, 6); y = x[1:3, ::2]`：`y` 的 shape、stride、`storage_offset` 各是什么？

   <details markdown="1"><summary>答案</summary>

   `x` 的 stride 是 `(6, 1)`。`y` 的 shape 是 `[2, 3]`，stride 是 `(6, 2)`，`storage_offset = 1 × 6 + 0 = 6`。它与 `x` 共享 Storage，不连续。

   </details>

3. 一个 13B 参数的模型用 Adam 训练，静态显存多少？开 AMP（autocast）后呢？8 张卡用 ZeRO-1、用 FSDP2，每卡各多少？

   <details markdown="1"><summary>答案</summary>

   1. 静态显存：$$13 \times 10^9 \times 16 = 208$$ GB。
   2. 开 autocast 后仍是 208 GB：参数、梯度、两份动量都还是 float32，省的是激活值。
   3. ZeRO-1 按 DeepSpeed / Megatron 的布局算：bf16 参数 2、bf16 梯度 2，每卡都有；fp32 主参数 4、m 4、v 4，切成 8 份。每卡 $$4P + 12P/8 = 5.5P = 71.5$$ GB。这个式子只对这种布局成立。
   4. FSDP2：$$16P/8 = 2P = 26$$ GB。

   </details>

4. `x` 是一个中间结果，`(x * x).sum()` 已经算完，这时执行 `y = x.detach(); y.add_(1)`。`x` 的值变了吗？`y.requires_grad` 是什么？接着 `backward()` 会怎样？

   <details markdown="1"><summary>答案</summary>

   变了，`detach()` 返回的 Tensor 与 `x` 共享数据。`y.requires_grad` 是 `False`。`backward()` 报错 “modified by an inplace operation”：`x * x` 的反向保存了 `x`，而 `y` 与 `x` 共用版本号，原地修改让它加了 1，与保存时的对不上。

   </details>

5. 两个 CUDA Tensor 都 `requires_grad=True`，开了 autocast。`torch.mm(a, b)` 依次命中哪些 Key？`a + b` 呢？放进 `no_grad()`、`inference_mode()`，`a + b` 又怎样？

   <details markdown="1"><summary>答案</summary>

   1. `mm`：AutocastCUDA（把输入转成低精度）→ AutogradCUDA → CUDA，三次。
   2. `a + b`：AutogradCUDA → CUDA，两次。`add` 没有 autocast 实现，AutocastCUDA 这一格是 fallthrough，合并 KeySet 时就去掉了。
   3. `no_grad()`：仍是两次。包装照样被调用，读到梯度模式关闭，不建节点。
   4. `inference_mode()`：只有 CUDA 一次，Autograd 在合并 KeySet 时就去掉了。

   </details>

6. 两个各 1 亿个 fp32 元素的 Tensor 相加，再做 `relu`。分开执行与融合各访存多少字节？按 A100 的 2 TB/s 各需多久？换成两个 `[2048, 2048]` 的 bf16 矩阵相乘，是 memory-bound 还是 compute-bound？

   <details markdown="1"><summary>答案</summary>

   1. 分开：`add` 读 2N 写 N，`relu` 读 N 写 N，共 5N × 4 字节 = 2 GB，1 ms。
   2. 融合：读 2N 写 N，共 3N × 4 字节 = 1.2 GB，0.6 ms。
   3. 矩阵乘：运算量 $$2 \times 2048^3 \approx 17.2$$ GFLOP，数据量 $$3 \times 2048^2 \times 2 \approx 25.2$$ MB，比值约 683 FLOP/Byte，高于 bf16 的 ridge point 156，是 compute-bound，融合帮不上忙。

   </details>

7. 训练一步 100 ms，一个 worker 准备一个 batch 要 350 ms，每个 batch 是 256 张 3 × 224 × 224 的 float32 图片。至少开几个 worker，GPU 才不等数据？`prefetch_factor` 用默认值，内存里最多有多少数据？

   <details markdown="1"><summary>答案</summary>

   1. 条件是 350 ÷ `num_workers` ≤ 100，所以至少 4 个（87.5 ms）。3 个时是 117 ms，每步要等。
   2. 一个 batch 是 256 × 3 × 224 × 224 × 4 字节 ≈ 154 MB。最多 4 × 2 = 8 个，约 1.23 GB。

   </details>

8. 8 张卡做 ring all_reduce，梯度 1 GB。每卡收发多少字节、多少步？NVLink 单向 450 GB/s，时间下界是多少？卡数增到 128 时，字节数和步数怎样变？

   <details markdown="1"><summary>答案</summary>

   1. 8 卡：$$2 \times 7/8 \times 1 = 1.75$$ GB，$$2 \times 7 = 14$$ 步，下界 1.75 ÷ 450 ≈ 3.9 ms。
   2. 128 卡：$$2 \times 127/128 \approx 1.98$$ GB，254 步。字节数趋近 2 GB，几乎不再变；步数随卡数线性增长，固定延迟也跟着增长。

   </details>

9. 流水线并行 K = 8 个 stage，M = 8 个 micro-batch，气泡占多少？M = 64 呢？要把气泡压到 5% 以下，M 至少多少？为什么增大 M 时要用 1F1B？

   <details markdown="1"><summary>答案</summary>

   1. 按 $$(K-1)/(M+K-1)$$：M = 8 时 $$7/15 \approx 47\%$$，M = 64 时 $$7/71 \approx 10\%$$。
   2. 小于 5% 要求 $$M + 7 > 140$$，M 至少 134。
   3. 1F1B 不减少气泡，但激活显存与 K 成正比，不随 M 增长。GPipe 先做完全部前向，激活显存与 M 成正比。

   </details>

10. [《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)的 `f`，默认配置下依次用 batch 128、200、64、100 调用，各发生了什么？最后有几条缓存？

    <details markdown="1"><summary>答案</summary>

    1. 128：第一次编译，走 `relu`，第 0 维的 Guard 是等于 128。
    2. 200：Guard 不成立，重编译。第 0 维变成符号，仍走 `relu`，Guard 是 `s0 > 64`。
    3. 64：`64 > 64` 为假，两条都不成立，第三次编译，走 `tanh`，Guard 是 `s0 <= 64`。
    4. 100：满足 `s0 > 64`，复用第二条。

    共 3 次编译、3 条缓存，上限是 8 条。

    </details>

### B. 跨篇综合（5 题）

1. 验证循环忘了 `torch.no_grad()`，每步 `losses.append(loss)`，`memory_allocated()` 一直增长。训练循环里同样这样写，却没有这么严重。为什么？怎样定位和修复？

   <details markdown="1"><summary>答案</summary>

   - **原因**（[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)）：`loss` 通过 `grad_fn` 连着整张图和保存的激活。训练循环做了 `backward()`，激活已经释放；验证循环没有，每步都多留一张完整的图。
   - **为什么算占用**（[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)）：Storage 要等最后一个引用消失才释放，这里引用在 list 里。
   - **定位**（[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)）：每步结束时 `allocated` 抬高是泄漏，用 memory snapshot 找是哪一行分配的。
   - **修复**：验证循环放进 `no_grad()` 或 `inference_mode()`，累计指标用 `loss.item()`。

   </details>

2. 自定义算子只注册了 CPU 与 CUDA 实现。直接调用正常，`torch.compile` 之后变慢，加上 `fullgraph=True` 就报错。为什么？缺的是表里的哪一格？

   <details markdown="1"><summary>答案</summary>

   - **缺的一格**（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)）：Meta。它只推断输出的 shape 和 dtype，不碰数据。
   - **编译器为什么要它**（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）：捕获时全程用 FakeTensor，没有 Fake 实现就不知道输出长什么样。默认在这个算子处断图，退回 eager 执行，两侧的算子不能融合，所以慢；`fullgraph=True` 不允许断图，所以报错。
   - **补法**（[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)）：用 `register_fake` 注册，再用 `opcheck` 检查它与真实输出是否一致。

   </details>

3. 单卡 batch 32 跑得很满，用 DDP 扩到 8 卡、总 batch 不变，扩展效率只有 60%。Profiler 显示每张卡的 GPU 时间线稀疏，CPU 很忙。原因与处方？

   <details markdown="1"><summary>答案</summary>

   - **原因**（[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)）：总 batch 不变时，每卡只剩 4 条样本，Kernel 变小。这是加卡不线性的四组原因里的“计算效率”。
   - **怎样判断**（[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)）：batch 变小，整步下界变小，提交次数几乎不变，临界提交成本跟着下降。案例里 batch 32 时是 470 µs，batch 1 时只有 17 µs。实际的提交成本超过它，就是 launch-bound。
   - **处方**：增大每卡的 batch（学习率要重新调）；减少提交次数，用 fused 优化器、`torch.compile`、CUDA Graphs。
   - **还要排除两件事**：GPU 大段空白、CPU 停在 DataLoader 时是数据供不上（[《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html)）；通信没有与计算重叠时，看最后一个桶露出来多少。

   </details>

4. 一个手写的 CUDA Kernel 按连续内存遍历，输入 `x.transpose(0, 1)` 时结果错误，也不报错；先调 `x.contiguous()` 后结果对了但变慢。解释两件事，并说另一个选项。

   <details markdown="1"><summary>答案</summary>

   - **为什么错**（[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)）：转置只改了 stride，数据没动。Kernel 拿到起始地址后从头往后读，每个数都算对了，写出的位置却不是转置后的位置。
   - **为什么慢**：`contiguous()` 多读写一遍全部数据，时间 = 字节数 ÷ 带宽（[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)）。
   - **另一个选项**（[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)）：用 TensorIterator 按 stride 算地址，不拷贝。跨步读写会浪费扇区：一个 warp 连续读 float32 取 4 个扇区，隔一个读取 8 个，只有 50% 有用，最差取 32 个。后面还有多个 Kernel 要用这份数据时，先连续化一次更划算。

   </details>

5. 给 `scale_shift` 的 Schema 末尾加一个 `Tensor? mask=None`。要改哪几处？旧模型和旧版本的库各受什么影响？

   <details markdown="1"><summary>答案</summary>

   - **要改的六处**（[《PyTorch 的工程体系》](/pytorch-engineering-system.html)）：Schema 与 CPU 实现；CUDA 实现；反向（保存 `mask`，多返回一个梯度）；Fake（`mask` 广播时输出的 shape 会变）；OpInfo 的 `sample_inputs`；写死 Schema 的快照测试和发布说明。
   - **旧模型给新版库**：能加载，用默认值 `None`。BC 成立。
   - **新模型给旧版库**：没有显式传 `mask` 的能加载，因为取默认值的参数不写进文件；传了的加载失败。
   - **为什么要改这么多处**（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)、[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)）：Schema 是一行表的契约，这一行的每一格都按它接收参数。改完重跑 `opcheck`、`gradcheck` 和性能基线。

   </details>

### C. 面试题（8 题）

1. 从 `z = torch.add(x, y)` 出发，讲一遍 PyTorch 内部发生了什么，以及 Autograd 在哪一步介入。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. Python API 进入 `torch._C` 里生成的绑定，解析参数，选定重载 `add.Tensor`，调用 `at::add`。
   2. Dispatcher 合并 DispatchKeySet：各输入的 Key 取 OR，加减线程局部状态，去掉 fallthrough 的 Key，取优先级最高的。
   3. 第一次命中 Autograd：需要梯度就建 `AddBackward0`，然后去掉 Autograd 再分发。
   4. 第二次命中后端：TensorIterator 处理广播、类型提升和 stride，再执行 Kernel。CPU 上当场算完；CUDA 上提交后立即返回。
   5. 返回的 `z` 带着 `grad_fn`。

   **追问方向**：`no_grad` 与 `inference_mode` 各少了什么；`add_` 和 `add.out` 在哪一步与 `add` 分开；`torch.compile` 后这条路径怎样变；输入在 PrivateUse1 设备上、又没写加法时怎样变。

   **好答案与一般答案的区别**：一般答案说“查表找到 CUDA Kernel”；好答案讲出两次查表各做什么，以及 GPU 上返回时还没算完。

   </details>

2. `view`、`reshape`、`contiguous`、`clone` 各做什么？转置过的输入一定会让算子变慢吗？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. `view` 只改元数据，要求目标形状能用一组 stride 表达；`reshape` 能共享就共享，否则复制；`contiguous` 在已经连续时返回自己，否则复制；`clone` 一定复制。
   2. 单个转置的输入做逐元素运算不慢：TensorIterator 按存储顺序遍历。
   3. 两个输入的排列方向相反时，总有一个要跳着读，缓存行或扇区用不满。
   4. 自己写的 Kernel 没有这层处理，要么先连续化，要么用 TensorIterator。

   **追问方向**：`x[:, ::2]` 不连续，什么时候还能 `view`；`expand` 的 stride 为 0 时为什么不能原地写；判断两维能不能合并的条件。

   **好答案与一般答案的区别**：一般答案说“view 不复制，不连续就要 contiguous”；好答案说得出能不能 `view` 的真正条件，以及慢发生在哪种组合上。

   </details>

3. 评估阶段显存持续上涨、速度也慢，代码里已经调了 `model.eval()`。会查什么？`no_grad` 与 `inference_mode` 选哪个？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. `eval()` 只改 `training` 标志，前向仍建图、保存激活。
   2. 加 `inference_mode()`：不建图，还跳过 Autograd 分发和版本计数。产出的 Tensor 之后要参与训练时，用 `no_grad()`。
   3. 查有没有把输出或 `loss` 存进容器，留住了 `grad_fn`。
   4. 看每步结束时的 `allocated`：抬高是泄漏；只有 `reserved` 高，是分配器的缓存。

   **追问方向**：`detach` 与 `no_grad` 的作用范围；BatchNorm 在 `eval` 下用什么统计量；`inference_mode` 的产物再去训练会报什么错。

   **好答案与一般答案的区别**：一般答案说“加 `torch.no_grad()`”；好答案说清三种开关各管什么，以及怎样用工具确认。

   </details>

4. `torch.compile` 做了什么？什么情况下它反而变慢或没效果？要部署到没有 Python 的进程里怎么办？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. 三段：Dynamo 从字节码取出 FX Graph 并记下 Guard，AOTAutograd 得到反向图，Inductor 融合并生成 Triton 或 C++。
   2. 收益：少几次 launch，少几趟中间结果的读写，少几次分发。逐元素算子链收益最大，外部的 `mm` 默认不参与融合。
   3. 变慢或无效：断图多（依赖数值的 `if`、`.item()`）；shape 总在变，又设了 `dynamic=False`，超过 8 条退回 Eager；调用次数少，编译时间摊不回来；时间本来就花在矩阵乘上。
   4. 排查：`torch._dynamo.explain`、`TORCH_LOGS=graph_breaks`、`TORCH_LOGS=recompiles`，再用 `backend="eager"`、`"aot_eager"` 分段隔离。
   5. 部署：`torch.export` 导出整张图，AOTInductor 编译成共享库。它不断图，捕获不了就报错；设备定死；默认不检查输入的 shape。

   **追问方向**：依赖数值的分支怎样改成一张图（`torch.where`、`torch.cond`）；`reduce-overhead` 用 CUDA Graphs 省的是什么；导出时只有一支进图，动态维的范围怎样声明。

   **好答案与一般答案的区别**：一般答案说“图优化、算子融合”；好答案分得清断图和 Guard 失败：前者是捕获到哪里为止，后者是产物还能不能用。

   </details>

5. 一个训练作业 GPU 利用率只有 30%，怎么定位？给出流程与每一步的判据。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. 先建基线：计时前后同步、预热、取中位数；同时算出时间下界。
   2. 录几步 Profiler，看 GPU 在等谁：

      | 时间线上的样子 | 归类 | 先试什么 |
      |---|---|---|
      | Kernel 多而短，CPU 一直在提交 | Launch-bound | 增大 batch、fused 优化器、`torch.compile` |
      | CPU 忙，但时间不在算子上 | Python-bound | 用 `with_stack` 找到代码，向量化 |
      | 两侧交替出现空洞 | Sync-bound | 去掉 `.item()`、`nonzero` |
      | GPU 大段空白，CPU 停在 DataLoader | Data-bound | 加 worker、离线预处理 |

      Table: GPU 空闲时的四种归类

   3. GPU 不再等之后，才看 Kernel：矩阵乘占比高是 compute-bound，用 bf16；逐元素算子占比高是 memory-bound，用融合。
   4. 一次只改一件事，每步回到同一个 Benchmark。

   **追问方向**：不同步计时量到了什么；`set_sync_debug_mode` 怎样用；`reserved` 远大于 `allocated` 又报 OOM 怎么办。

   **好答案与一般答案的区别**：一般答案说“用 Profiler 找最慢的 Kernel”；好答案先判断 GPU 是不是在等，再归到六类之一。

   </details>

6. 4 台 8 卡 H100（每卡一张单向 50 GB/s 的网卡）训一个 70B 模型，怎么选并行策略？说出显存与通信的账。

   <details markdown="1"><summary>答案</summary>

   **答案要点**（都是按规格推算的下界，总 batch 32 条、序列长 4096、做 checkpointing）：

   1. 显存：16P = 1129 GB。只在节点内切 8 份，每卡 141 GB，放不下；切 32 份，每卡 35.3 GB。
   2. 计算：每卡 2.39 s。
   3. 三种切成 32 份的办法：

      | 方案 | 节点内通信 | 跨节点通信 | 其他代价 |
      |---|---|---|---|
      | FSDP2 跨 32 卡 | 与跨节点是同一个环 | 1.37 s，可重叠 | 每卡至少 1 条样本 |
      | TP 8 × FSDP2 4 | 0.67 s，关键路径 | 1.06 s，可重叠 | 每卡的矩阵变小 |
      | TP 8 × PP 4 | 0.67 s，关键路径 | 约 11 ms | 气泡 8.6% |

      Table: 70B 在 32 卡上的三种方案

   4. 选择：网卡配满时先试 FSDP2，代码不用改，通信有机会藏在计算后面；每台机器只有一张网卡时，它的跨节点通信变成 10.9 s，改用 TP 加 PP（0.09 s）；卡数多于样本数时用 TP 加 FSDP2。

   **追问方向**：TP 为什么留在节点内；1F1B 的激活显存为什么不随 M 增长；序列变成 128k 时哪一项先放不下；怎样在自己的机器上验证。

   **好答案与一般答案的区别**：一般答案直接报“TP = 8、PP = 4”；好答案先算放不放得下，再比通信能不能藏住，并说出换了网络条件结论怎样变。

   </details>

7. 你写了一个融合算子准备放进公司的训练框架，怎样让它具备生产质量，并在 PyTorch 升级后还能用？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. **接入完整**：先定 Schema，再填 CPU、CUDA、Autograd、Fake 四样。
   2. **实现处理四件事**：device、dtype（需要 bf16 要显式加上）、stride、生命周期。
   3. **正确性**：对照参考实现；`gradcheck` 用 float64；`opcheck` 查注册；输入覆盖非连续、空 Tensor、不同 dtype。`opcheck` 不能代替前两项。
   4. **性能**：与原生的几个算子比，基线提交进仓库，阈值由噪声推出。
   5. **兼容**：C++ API 没有保证，默认每个 PyTorch 小版本重编一次；用稳定 ABI 可以一份产物用于多个版本。Schema 只在末尾加带默认值的参数，改变含义就新增一个算子。
   6. **升级八步**：读发布说明 → 重编扩展 → CPU 单元测试 → 单卡小模型 → checkpoint → 多卡与 compile → 性能基线 → 灰度。

   **追问方向**：`opcheck` 查不出哪几类错误；BC 与 FC 各指谁加载谁；怎样让弃用警告在 CI 里变成错误。

   **好答案与一般答案的区别**：一般答案停在“写 Kernel、测正确性”；好答案说得出每一种检查守什么、漏掉什么，以及 PyTorch 升级时哪些要重做。

   </details>

8. 训练跑到一轮中间，机器挂了。怎样恢复，才能和没中断过一样？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：

   1. 要存的状态：模型、优化器、调度器、缩放器的 `state_dict`，训练进度，数据位置，随机数状态。
   2. 数据位置是两样：这一轮开始前生成器的状态，和已经用完的 batch 数。只存中断那一刻的随机数状态不行，排列早就生成了。
   3. 恢复顺序：先构造全部对象，模型放到设备上，再加载优化器，最后恢复随机数状态。
   4. 写文件：先写临时文件再改名，免得写到一半把好的那份弄坏。
   5. 多卡：一个 rank 挂掉，整个作业都要从 checkpoint 重启；分片保存，换了卡数也要能加载。

   **追问方向**：漏掉优化器状态，第一步的 loss 为什么看不出来；优化器的 `state_dict` 按位置对齐会带来什么问题；`weights_only=True` 拒绝加载时怎么办。

   **好答案与一般答案的区别**：一般答案说“保存模型和优化器”；好答案列得全，并说得出每一样漏掉之后会看到什么现象。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出十四篇各讲什么；知道 stride、`grad_fn`、DispatchKey、Guard、launch-bound、all_reduce、OpInfo 这些名词 |
| 掌握 | A 组能不翻书算出 8 题以上<br/>B 组能说出每题用了哪几篇的什么<br/>拿到一段慢的训练代码，能先判断 GPU 在等谁<br/>拿到一个分布式配置，能算出每卡显存与每步通信量 |
| 能教人 | C 组每题能给出全部要点并预判追问<br/>能解释这些结论为什么成立：Autograd 只是表里的一列，FSDP2 的通信按元素数比 DDP 多 50%，低精度对 launch-bound 无效，退回 CPU 时 `out` 的旧值也要拷 |

Table: 掌握程度的判据

通关标准：A 组至少 8 题、B 组至少 4 题、C 组每题能说出一半以上要点。没过的部分回到[第二章](#二逐篇回顾)对应篇的“必记”，再回该篇正文的相应章节。

## 六、下一步

本系列讲的是 PyTorch 这一层：编程模型、算子系统、编译器、性能、分布式运行时和工程体系。以下内容与它紧邻，但不在范围内：

- **Python 语言本身**：CPython 的对象模型、GIL、异步、类型系统。本系列只在 Python 与 C++ 的边界处用到它们，展开在[《Python 在 AI-Infra：从语言机制到生产交付》](/python-for-ai-infra.html)。
- **C++ 语言本身**：模板、RAII、静态初始化。本系列只解释它们在 PyTorch 源码里做什么用，语言机制在[《C++ 在 AI-Infra：从对象模型到算子扩展》](/cpp-for-ai-infra.html)。
- **单个 CUDA Kernel 写到极限**：共享内存、访存模式、Tensor Core 编程。[《扩展 PyTorch（上）》](/extending-pytorch-cpp-extensions-and-custom-operators.html)只给出读懂一个 Kernel 所需的概念，怎样写快在[《GPU Kernel 工程：从 CUDA 执行模型到 FlashAttention》](/gpu-kernel-engineering.html)。
- **更大规模的训练**：几百到几千张卡上的策略组合、故障恢复和稳定性。[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)和[《分布式 PyTorch（下）》](/pytorch-distributed-tp-pp-cp-and-ep.html)算到 4 机 32 卡为止，再往上在[《大规模训练工程：从并行策略到容错恢复》](/large-scale-training-from-parallelism-to-fault-tolerance.html)。
- **LLM 推理系统**：请求调度、KV Cache 管理、Continuous Batching、Prefill 与 Decode 分离。本系列只讲它们依赖的模型执行、显存和编译，服务端在[《大模型推理系统揭秘：从 vLLM 看 LLM Serving Infra 核心技术》](/deep-dive-into-vllm.html)。
- **PyTorch 的日常用法**：五个对象、二十行训练循环、显存的账。本系列讲怎样改 PyTorch，怎样用在[《算法工程师的工具箱》](/tooling-for-ai-algorithm-engineers.html)。
- **本系列在整张地图上的位置**：[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)的 03，在 Python、C++ 之后，GPU Kernel 之前；三张地图怎样拼在一起，见[《AI 全栈学习地图》](/ai-fullstack-learning-roadmap.html)。

回到总纲：[《PyTorch 深度实践：从 Tensor 到深度学习运行时》](/deep-dive-into-pytorch.html)。

[^q0]: 十四篇各一个核心问题：`torch.add(x, y)` 经过哪几步（七步，查两次表）；Tensor 是什么（元数据加共享的 Storage）；链式法则怎样变成反向传播（前向建节点，反向算 VJP）；框架怎样找到参数（三张登记表）；数据怎样并行准备、断了怎样接着读（派发限量；生成器状态加已用 batch 数）；谁读谁写参数、恢复要存什么（同一批 Parameter；七类状态）；谁决定执行哪段代码（Dispatcher 查 Operator Table）；怎样加一个算子（填一行）；怎样加一种硬件（填 PrivateUse1 一列，缺的退回 CPU）；`torch.compile` 做了什么（捕获、变换、生成，Guard 决定复用）；怎样判断慢、慢在哪（时间下界，六类瓶颈）；多卡怎样得到同样的梯度、放不下怎样切（五类状态各选复制或分片）；一条样本算不完怎样切（TP、PP、CP、EP）；怎样一直正确可用（七关）。详见[第二章](#二逐篇回顾)。
[^q1]: 先记十条，其余见[第一章的表](#一总览)。① 下标的位置：`storage_offset + Σ i_k × stride_k`。② float32 加 Adam 每个参数 16 字节，混合精度下不变。③ 需要求导的一次 `add` 查两次表，`inference_mode` 下一次。④ 一个 Kernel 的时间下界：$$\max(\text{数据量}/\text{带宽},\ \text{运算量}/\text{算力})$$。⑤ 临界提交成本 = 整步下界 ÷ 提交次数，实际超过它就是 launch-bound。⑥ `add` 加 `relu` 融合，两个 N 元输入时访存 5N → 3N。⑦ A100 的 ridge point：fp32 约 10，bf16 约 156 FLOP/Byte。⑧ ring all_reduce 每卡收发 $$2(N-1)/N \cdot n$$ 字节。⑨ 静态显存 DDP 16P、FSDP2 16P/N 字节；通信按元素数 2P 对 3P。⑩ 单向带宽 NVLink（H100）450 GB/s、NDR 网卡 50 GB/s，相差 9 倍，所以关键路径上的通信留在节点内。
[^q2]: 用第五章的自测：A 组 10 题至少对 8 题，B 组 5 题至少 4 题，C 组 8 题每题说出一半以上要点；D 组的表给出“读过 / 掌握 / 能教人”三级的表现。详见[第五章](#五通关自测)。
