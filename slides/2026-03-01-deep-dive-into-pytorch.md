---
layout: slides
title: "PyTorch 深度实践：从 Tensor 到深度学习运行时"
subtitle: "系列精华 · 十四篇正文每篇一页，按 ↓ 看机制图与数字"
permalink: /slides/deep-dive-into-pytorch.html
series: deep-dive-into-pytorch
date: 2026-03-01 23:30:00 +0800
author: arganzheng
description: "《PyTorch 深度实践》系列的分享用幻灯片：一次 torch.add 的七步、Tensor 的 stride 与 view 合并规则、两步 VJP、nn.Module 的三张登记表、一个 batch 怎样造出来与断点续读、checkpoint 恢复、Dispatcher 的两次查表、自定义算子与 PrivateUse1、torch.compile 与整图导出、性能的六类瓶颈与时间下界、DTensor 与 FSDP2、TP / PP / CP / EP、PyTorch 的工程体系。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> PyTorch 不是一个 Python 库，而是一条**分层的运行时链路**——Python 表达、C++ 运行时、CUDA 执行——每一层各解决一件事；而所有能力（求导、跨设备、编译、分布式）都建立在**同一个算子系统**之上。

| 线索 | 路径 |
|---|---|
| 抽象线 | Tensor → Autograd → Module → Operator → Compiler |
| 执行线 | Python → C++ → CUDA → Kernel → Hardware |
| 工程线 | Training → Profiling → Distributed → Testing → Build |

读每一篇问同一组问题：**这一层的职责是什么、边界在哪、代价是多少。**

<aside class="notes" markdown="1">
总纲：/deep-dive-into-pytorch.html。源码四层 torch/ → torch/csrc/ → aten/src/ATen/ → c10/，依赖只能向下。
</aside>

---

## 十四篇怎么连起来：一次训练 step 经过的部件

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
flowchart LR
    M["<b>04 nn.Module</b><br/><b>05、06 训练系统</b>"] --> OP["<b>一次算子调用</b><br/>输入是 02 Tensor"] --> D["<b>07 Dispatcher</b><br/>查 Operator Table"] --> A["<b>03 Autograd</b><br/>记录 grad_fn"] --> K["<b>后端 Kernel</b><br/>08 自定义算子<br/>09 新硬件"]
    C["<b>10 torch.compile</b><br/>把这一段整体编译"] -.-> OP
    R["<b>12、13 分布式</b><br/>每个进程跑一份"] -.-> M
```

横切的三篇：**01** 把这张图展开成三张地图 · **11** 测量这条路径上的时间和显存 · **14** 让一次改动安全到达用户

<aside class="notes" markdown="1">
05 / 06 是训练系统的上下篇：上篇讲一个 batch 怎样造出来，下篇讲优化器、混合精度与 checkpoint。08 / 09 是扩展 PyTorch 的上下篇：给 Operator Table 加一行、加一列。12 / 13 是分布式的上下篇：计算不切开、计算也切开。15 是系列总结与自测。
</aside>

---

## 01 · 整体介绍：`torch.add(x, y)` 走七步

**前五步决定由谁来算，第六步才算**

| 步 | 在哪里 | `[1, 2, 3] + [10, 20, 30]` 发生了什么 |
|---|---|---|
| 1 | Python API | 调用 `torch.add(x, y)` |
| 2 | Python Binding | 解析出 `self`、`other`、`alpha = 1` |
| 3 | ATen 算子接口 | `at::add` 选定 `aten::add.Tensor` |
| 4 | 第一次查表 | 命中 `AutogradCPU`，建立 `AddBackward0` |
| 5 | 第二次查表 | 命中 `CPU` |
| 6 | Kernel | 逐元素算出 `[11, 22, 33]` |
| 7 | 返回 | `z` 带着 `grad_fn` 回到 Python |

<aside class="notes" markdown="1">
原文 /pytorch-overall-introduction.html 第六章，原文有同一个例子的七步数据图。例子在 CPU 上，x、y 都需要梯度；换成 CUDA Tensor，两次查表命中的是 AutogradCUDA 和 CUDA。
Autograd 只是 Operator Table 上优先级更高的一个 Key，所以同一个算子要查两次表。
源码四层 torch/ → torch/csrc/ → aten/src/ATen/ → c10/，依赖只能向下。
</aside>

<!-- v -->

### 五个职责层：各管一件事，不是调用顺序

| 职责层 | 里面有什么 | 展开在 |
|---|---|---|
| 编程接口与应用表达 | Tensor、`nn.Module`、Optimizer、DataLoader | 02～06 |
| 图表示与编译 | Dynamo、FX、AOTAutograd、Inductor、`torch.export` | 10 |
| 算子与分发运行时 | Schema、Dispatcher、ATen | 07、08 |
| 设备与通信支撑 | 内存分配、Stream、进程组 | 09、11～13 |
| 计算内核与底层库 | CUDA Kernel、cuBLAS、cuDNN | 07、08 |

Eager 调用不经过「图表示与编译」这一层

<aside class="notes" markdown="1">
原文 /pytorch-overall-introduction.html 第五章。五层是职责划分：一次 Eager 的 torch.add 从编程接口直接进入分发运行时，不经过编译层。Autograd 横跨编程接口与分发运行时。
</aside>

<!-- v -->

### 融合之后，中间结果不落内存

**`(x + y) * 2`：读写从 15 个元素降到 9 个**

![计算 (x + y) * 2 的两种方式：Eager 用两个 Kernel，中间结果写进内存再读出来；融合成一个 Kernel 后不写中间结果](/img/in-post/pytorch-overall-introduction-eager-vs-fused.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-overall-introduction.html。Eager 读 x、y，写中间结果，读中间结果，写输出，5 × 3 = 15 个元素；融合后读 x、y，写输出，3 × 3 = 9 个。N 个元素时是 5N 对 3N。这是 10 讲的编译器存在的理由。
</aside>

---

## 02 · Tensor 与内存布局：stride 决定读哪一格

**view 只改元数据，`contiguous` / `clone` 才复制**

![x 与 y = x.t() 共享同一份 storage：x 的 stride (3, 1) 按逻辑顺序访问连续；y 的 stride (1, 3) 访问跳着走](/img/in-post/pytorch-tensor-transpose-shared-storage.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /pytorch-tensor-and-memory-layout.html。$$\text{offset} = \text{storage\_offset} + \sum_k i_k \cdot \text{stride}_k$$。连续排列时 strides[i] = sizes[i+1] × strides[i+1]，例如 [2, 3, 4] 的 strides 是 (12, 4, 1)。
.to() 只有 device 或 dtype 真的变了才复制；contiguous() 对本来就连续的 Tensor 返回自己。
</aside>

<!-- v -->

### 三维 stride：每一维各跨多远

![x：shape=(2, 3, 4)、stride=(12, 4, 1)：i 选平面（+12）、j 选行（+4）、k 选列（+1），底层存储仍是 0..23 一条直线](/img/in-post/pytorch-tensor-stride-3d.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-tensor-and-memory-layout.html 第四章。shape (2, 3, 4)、stride (12, 4, 1)：k 加 1 到相邻元素，j 加 1 跨过一行 4 个，i 加 1 跨过一个平面 12 个。
</aside>

<!-- v -->

### expand：stride = 0，两行读同一段内存

![y.expand(2, 3)：右对齐补成 (1, 3)，造一个 shape=(2, 3)、stride=(0, 1) 的视图，两行都指向 y 的三个元素，不复制](/img/in-post/pytorch-tensor-expand-stride-zero.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-tensor-and-memory-layout.html 第七章。广播先右对齐、缺的维度补 1，长度为 1 的维度扩展后 stride 记成 0，不分配新 Storage。所以不能往 expand 出来的 Tensor 里原地写。
</aside>

<!-- v -->

### view 的合并规则：步长接得上才能并

**前一维的 stride = 后一维的 size × 后一维的 stride**

![t 的 shape 是 (3, 2, 4)、stride 是 (4, 12, 1)：view(3, 8) 和 view(6, 4) 失败，view(3, 2, 2, 2) 成功](/img/in-post/pytorch-tensor-and-memory-layout-merge-rule-three-dims.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /pytorch-tensor-and-memory-layout.html 第六章第 2 节。t 的 shape (3, 2, 4)、stride (4, 12, 1)。
view(3, 8)：要并第 1、2 维，需要 12 = 4 × 1，不成立，从 3 到 12 跨了 9 格。view(6, 4)：要并第 0、1 维，需要 4 = 2 × 12，不成立，步长在 +12 和 −8 之间变。view(3, 2, 2, 2)：只拆第 2 维，拆开总是可以。
reshape 先试 view，不行再抄一份。源码 aten/src/ATen/TensorUtils.cpp 的 computeStride。
</aside>

<!-- v -->

### 切出 512 B，拖住 4 GiB

**小 view 还在，大 Storage 就不释放**

![四步里大 storage 的引用、allocated 与 reserved：切出 small、del x、换成 clone、empty_cache](/img/in-post/pytorch-tensor-and-memory-layout-storage-lifetime.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-tensor-and-memory-layout.html，数字是推算。切出 small 后 allocated、reserved 都是 4 GiB；del x 后不变，small 还指着同一个 Storage；small 换成 clone 后 allocated 降到 512 B，reserved 是 4 GiB + 2 MiB；empty_cache 后 reserved 降到 2 MiB。
</aside>

<!-- v -->

### 三个误区

- **「`reshape` 总是零拷贝」**：目标形状不能用一组 stride 表达时，先复制再改形状
- **「`del x` 后显存就释放了」**：小 view 仍持有同一个 Storage；释放的块先回到缓存分配器
- **「`allocated` 与 `reserved` 是一个东西」**：前者是活着的 Tensor 占的，后者是分配器向驱动要来的

---

## 03 · Autograd：链式法则变成一次沿图的反向遍历

**`backward()` 之前，保存一个输出等于保存整张图**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
flowchart TB
    subgraph fwd["forward：数据流"]
        direction LR
        X["x（leaf）"] --> M[["mul"]] --> Y["y = x·x"] --> A[["add 3"]] --> Z["z"] --> S[["sum"]] --> L["loss"]
    end
    subgraph bwd["Autograd 记下的反向节点（next_functions）"]
        direction LR
        sm(["SumBackward0"]) -.-> ad(["AddBackward0"]) -.-> mu(["MulBackward0<br/>saved: x"]) -.-> ac(["AccumulateGrad<br/>→ x.grad"])
    end
    fwd -. "loss.grad_fn" .-> bwd
```

<aside class="notes" markdown="1">
原文 /pytorch-autograd-and-dynamic-computation-graph.html。前向就地建图，每个 Node 的 apply 算一次 VJP，梯度 += 到叶子的 .grad，所以每步要 zero_grad()。
「把 loss 存进 list 只是保存一个数」：backward 之前，loss 通过 grad_fn 持有整张图与保存的激活，没有 backward 的验证循环会一直占着；用 .item() 或 .detach()。
</aside>

<!-- v -->

### 两步 VJP 连算：从 1 一路乘回 `x.grad`

**每一步只要上游梯度和本步保存的值**

![三步运算的前向与反向数值：起点 1，经过 (1, 1)、(−4, −4)，得到 x.grad 和 W.grad；绿线是反向要用的前向值](/img/in-post/pytorch-autograd-and-dynamic-computation-graph-two-steps.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /pytorch-autograd-and-dynamic-computation-graph.html 第二章第 3 节。W = [[1, 2, 3], [4, 5, 6]]，x = (1, 0, −1)：y = Wx = (−2, −2)，z = y² = (4, 4)，L = 8。
反向：1 → (1, 1) → 2y × 上游 = (−4, −4)，这时一分为二：乘 W 得 x.grad = (−20, −28, −36)；和 x 逐对相乘得 W.grad = [[−4, 0, 4], [−4, 0, 4]]。
每一步算的都是 $$v^\top J$$，不把 Jacobian 写出来。
</aside>

<!-- v -->

### 为什么从后往前

**6 个梯度：从前往后走 6 遍，从后往前走 1 遍**

![求 L 对 W 的 6 个梯度：从前往后每遍只变动一个参数，要走 6 遍；从后往前走 1 遍，得到全部 6 个](/img/in-post/pytorch-autograd-and-dynamic-computation-graph-passes.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-autograd-and-dynamic-computation-graph.html 第二章第 3 节。训练时输入（参数）有几十亿个，输出（loss）只有一个，所以用反向模式。
</aside>

<!-- v -->

### 一次 backward：依赖计数、not_ready_ 与 InputBuffer

![一次 backward 中的反向图节点、依赖计数、就绪队列与梯度缓冲区](/img/in-post/pytorch-autograd-and-dynamic-computation-graph-graphtask-steps.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
原文 /pytorch-autograd-and-dynamic-computation-graph.html 五.1，原文里这张图可以逐步播放。x = 2.0、y = x * x、loss = y + 1：`compute_dependencies` 按边数计数，MulBackward0: 1、AccumulateGrad: 2（两条边指向同一个 AccumulateGrad）；根节点 AddBackward0 连同 buffer[0] = 1 直接进 `heap_`。MulBackward0 执行完先 `release_variables()` 清空 `self_`、`other_`，再交出两路 2：第 0 路的 InputBuffer 留在 `not_ready_`，第 1 路加进同一个 buffer[0] 得 4 才进 `heap_`；AccumulateGrad 执行后 x.grad = 4.0。
</aside>

<!-- v -->

### 自定义 Function：apply 立即执行，引擎回调 backward

![自定义 Function 的时间线：forward 由 apply 立即执行，backward 由引擎回调，ctx 在两者之间传状态](/img/in-post/pytorch-autograd-custom-function-timeline.svg){: style="max-height: 380px"}

<aside class="notes" markdown="1">
原文 /pytorch-autograd-and-dynamic-computation-graph.html 第八章。写完 backward 用 gradcheck 验证，输入必须是 float64。
</aside>

---

## 04 · nn.Module：三张登记表，一个递归

**`parameters()`、`.to()`、`state_dict()` 都沿 `_modules` 遍历**

![Net 实例在内存里：每个 Module 实例的 __dict__ 里有 _modules、_parameters、_buffers 三张表](/img/in-post/pytorch-module-instance-tables.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /pytorch-nn-module-registration-traversal-and-call.html。`__setattr__` 按值的类型登记 Parameter / Module / Buffer；**list 不是 Module**，用 `ModuleList`。名字 = 路径上 `_modules` 的键用点号连起来。
`model.eval()` 只改 `training` 标志，**不关梯度**——评估要 `eval()` + `inference_mode()` 一起用。`state_dict()` 返回引用；hook 在 `__call__` 里，直接调 `forward` 会跳过。
</aside>

<!-- v -->

### `.to()` / `.half()`：Parameter 对象不换，Buffer 换成新 Tensor

![net.double() 之后：_parameters 里的 Parameter 对象不变、只换数据，optimizer 的引用仍有效；_buffers 里的表项指向新 Tensor](/img/in-post/pytorch-module-apply-before-after.svg){: style="max-height: 400px"}

<!-- v -->

### BatchNorm：同一个输入，两种输出

**`eval()` 只改 `training` 标志，不关梯度**

![同一个输入 1、2、3、6 经过 BatchNorm1d(1)：训练状态用 batch 的均值和方差并更新 Buffer；评估状态用 Buffer](/img/in-post/pytorch-nn-module-registration-traversal-and-call-batchnorm-values.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /pytorch-nn-module-registration-traversal-and-call.html 四.4。训练状态用 batch 的均值 3、方差 3.5，输出 −1.069 到 1.604，并更新 Buffer；评估状态用 Buffer 里的 0.3 和 1.367，输出 0.599 到 4.876。验证要 eval() 和 inference_mode() 两件都做。
</aside>

<!-- v -->

### hook 在 `__call__` 里：嵌套调用逐层检查，直接调 `forward` 就跳过

![net(x) 里嵌套的模块调用与 hook 日志：blocks[0] 的 pre-hook、fc 的 forward hook、blocks[0] 的 forward hook 依次记下；直接调 blk.forward 只剩 fc 那一条](/img/in-post/pytorch-nn-module-registration-traversal-and-call-hook-stack-steps.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
原文 /pytorch-nn-module-registration-traversal-and-call.html 六.2，原文里这张图可以逐步播放。x 形状 (16, 4)；hook 登记在 blocks[0]（pre 与 post）和 blocks[0].fc（post）上。Net、embed、bn、blocks[1]、drop、head 没有 hook，走快速路径直接 forward；log 依次是 ('pre ', 'Block', (16, 8))、('post', 'Linear', (16, 8))、('post', 'Block', (16, 8))。直接调 blk.forward(net.embed(x)) 时栈上没有 blocks[0] 的 _call_impl，只剩 ('post', 'Linear', (16, 8))。全局 hook 先于实例 hook 执行。源码 torch/nn/modules/module.py `_call_impl`（v2.16.0）。
</aside>

---

## 05 · 训练系统（上）：一个 batch 怎样造出来

**给索引、分组、取样本、`collate_fn` 拼接**

![10 个样本分组、取出、拼成 batch 的过程](/img/in-post/pytorch-training-system-dataloader-how-a-batch-is-made-grouping.svg){: style="max-height: 450px"}

<aside class="notes" markdown="1">
原文 /pytorch-training-system-dataloader-how-a-batch-is-made.html 第二章。10 个样本，batch_size = 2，shuffle 后的分组是 [3, 7] [5, 2] [0, 8] [1, 6] [9, 4]。Dataset 回答第 i 个样本是什么，Sampler 给出顺序，DataLoader 分组、派发、收取。
IterableDataset 没有 Sampler，每个 worker 都从头读一遍，要用 get_worker_info() 自己分片。
</aside>

<!-- v -->

### DataLoader：按派发顺序交出，取走一个才补派一个

![两个 worker 时的派发、乱序到达、按序交出与补派：b1 先到暂存在 _task_info，b0 到了才按序交出并补派 b4](/img/in-post/pytorch-training-system-dataloader-how-a-batch-is-made-worker-queue-steps.svg){: style="max-height: 520px"}

<aside class="notes" markdown="1">
原文 /pytorch-training-system-dataloader-how-a-batch-is-made.html 三.4，原文里这张图可以逐步播放。Toy(10)、batch_size=2、num_workers=2、prefetch_factor=2：5 个 batch，_reset 先派 2 × 2 = 4 个（b0、b2 给 w0，b1、b3 给 w1）。假设 w1 先交回 b1：1 ≠ rcvd_idx 0，暂存进 _task_info[1]；b0 到了才交出，_process_data 先补派 b4 给 w0 再返回；下一次 next 直接从 _task_info 取 b1。rcvd_idx 走到 5 = send_idx 时抛 StopIteration。源码 torch/utils/data/dataloader.py `_next_data`、`_try_put_index`（v2.16.0）。
已派出未交出的 batch 不超过 num_workers × prefetch_factor 个；一个慢样本会让后面的 batch 一起等，in_order=False 可以先做完先交出，但顺序不可复现。
</aside>

<!-- v -->

### 换 `num_workers`：样本顺序不变，增强会变

**顺序由主进程决定，增强由 worker 的种子决定**

![同一个 generator，2 个和 3 个 worker 时各样本抽到的随机数](/img/in-post/pytorch-training-system-dataloader-how-a-batch-is-made-worker-seeds.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-training-system-dataloader-how-a-batch-is-made.html 第四章。第 k 个 worker 的种子是 base_seed + k。要让增强与 num_workers 无关，按（总种子，第几轮，样本编号）定种子。
</aside>

<!-- v -->

### 断点续读：记两样东西

**这一轮开始前的 `epoch_rng`，加上已用完的 `consumed`**

![从第 2 个 batch 之后中断，一种正确的续读和三种错误的续读](/img/in-post/pytorch-training-system-dataloader-how-a-batch-is-made-resume.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-training-system-dataloader-how-a-batch-is-made.html 第六章。整轮的排列在取第一个 batch 时就生成了，所以状态要在这一轮开始前存；个数要在一步训练做完后才加一。
错法一：存中断那一刻的状态、不跳，得到全新的排列。错法二：存中断那一刻的状态再跳 2 个，3、5 读两遍，1、9 没读。错法三：按已派出的个数跳，丢掉 [0, 8] 和 [1, 6]。
跳过在 Sampler 里做，不读样本。可以类比消息队列的消费位点：已拉取不等于已提交。
</aside>

---

## 06 · 训练系统（下）：两边指向同一批 Parameter

**fp32 + Adam 每参数 16 字节：7B 要 112 GB**

![FP32 + Adam(W) 下每个参数的 16 字节：param、grad 各 4 B 由 Module 持有，exp_avg、exp_avg_sq 各 4 B 由 Optimizer 持有](/img/in-post/pytorch-module-16-bytes-per-parameter.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html。backward() 写 .grad，step() 读 .grad 原地改参数；state 第一次 step() 才创建。这里只算参数、梯度、优化器状态，不含激活值。
冻结参数后 BatchNorm 的 Buffer 仍在更新，要 .eval()。
</aside>

<!-- v -->

### 一次迭代：谁读谁写

![一次训练迭代的全貌：本篇讲 Module、Autograd、Optimizer 三行与存盘](/img/in-post/pytorch-training-system-optimizer-mixed-precision-and-checkpoint-overview.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文 /pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html 第一章。模型和优化器之间没有直接调用，靠同一批 Parameter 对象传递：backward() 写 .grad，step() 读 .grad、改值，下一次前向读到新值。
</aside>

<!-- v -->

### AdamW：第一步只看梯度的符号

**方向一致的参数走大步，来回摆动的走小步**

![AdamW 连走两步：梯度反号的数步长缩小，方向一致的数步长不变](/img/in-post/pytorch-training-system-optimizer-mixed-precision-and-checkpoint-adamw-two-steps.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html 第二章第 2 节。第一步不管梯度多大，步长都等于学习率。
</aside>

<!-- v -->

### GradScaler：float16 的小梯度靠放大 loss 保住

![两个梯度经过 GradScaler：小梯度被救回，大梯度溢出后跳过一步并把倍数减半](/img/in-post/pytorch-training-system-optimizer-mixed-precision-and-checkpoint-gradscaler-values.svg){: style="max-height: 300px"}

- 初始倍数 65536；溢出就跳过这一步，倍数减半；连续 2000 步正常，倍数翻倍
- bf16 的指数位和 fp32 一样多，不需要 `GradScaler`

<aside class="notes" markdown="1">
原文 /pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html 第四章第 2 节。autocast 不改参数的精度，改的是算子执行时的精度，所以每参数 16 字节不变，省的是激活值。
</aside>

<!-- v -->

### checkpoint 恢复：与不中断逐位相同

**第 7 步中断再恢复，15 步后参数最大差 0.0**

![第 7 步中断再恢复：两段拼起来与不中断的 15 步相同](/img/in-post/pytorch-training-system-optimizer-mixed-precision-and-checkpoint-resume-steps.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html 第五章第 4 节。要存：模型、优化器、调度器、缩放器、训练进度、数据位置（epoch_rng 与 consumed）、随机数状态。
模型按名字对齐，优化器按位置对齐。先构造全部对象、模型放到设备上，再加载优化器；随机数状态最后恢复。GPU 上有些算子每次结果略有不同，要逐位相同还要打开 use_deterministic_algorithms(True)。
</aside>

<!-- v -->

### 漏掉一样都不报错

**漏了优化器偏得最多，恢复后第一步的 loss 却一样**

| 漏掉 | 参数最大差 | 恢复后头三步的 loss |
|---|---|---|
| 不漏 | 0.0 | 0.5266、0.8919、1.2825 |
| 优化器 | **0.046** | **0.5266**、0.9112、1.7018 |
| 调度器 | 0.004 | 0.5266、0.8919、1.2825 |
| 随机数状态 | 0.011 | 1.3497、0.774、1.4382 |
| `consumed` | 0.016 | 0.7196、2.7394、0.9522 |

<aside class="notes" markdown="1">
原文 /pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html 第五章第 5 节，数字是原文脚本的输出。loss 在更新之前算，这时参数还没变，所以第一步看不出来。漏掉优化器后动量清零、步数归 0，学习率也回到初始值，恢复后第一步 embed.weight 平均改动 0.0100，不中断时是 0.0016。
</aside>

---

## 07 · Dispatcher：开发态填表、运行态查表

**一次 `add` 查两次表：先 Autograd，再后端**

![x + y 的两次查表：第一次取到 AutogradCUDA 一格的 Autograd 包装；包装把 Autograd 从集合里去掉，第二次取到 CUDA 一格的实现，算出 z](/img/in-post/pytorch-dispatcher-and-operator-system-two-lookups.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文 /pytorch-dispatcher-and-operator-system.html 第二章；七.4 有逐步播放的版本，画到位图和数组下标。
功能 Key 的实现做完自己的事，把自己从 KeySet 里去掉再查一次表；后端 Key 的实现计算数值。开了 autocast 再调 mm，会先经过 AutocastCUDA，共三次。no_grad 下仍查两次，inference_mode 下只查一次。
</aside>

<!-- v -->

### 开发态填表、运行态查表：交汇于 Operator Table

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
flowchart TB
    subgraph DEV["开发态"]
        direction TB
        A1["定义 Schema"] --> A2["注册 DispatchKey"] --> A3["编写实现"]
    end
    OT[("Operator Table<br/>算子 → Key → Kernel")]
    subgraph RUN["运行态"]
        direction TB
        B1["入口 at::add"] --> B2["分发：查表"] --> B3["执行 Kernel"]
    end
    A2 -->|填表| OT -->|查表| B2
```

<aside class="notes" markdown="1">
原文 /pytorch-dispatcher-and-operator-system.html 第一章。注册发生在共享库加载时；查表发生在每次算子调用时。
</aside>

<!-- v -->

### KeySet 是一个 64 位整数，最高位决定读哪一格

![DispatchKeySet 的位图、三步位运算与 dispatchTable_ 下标的计算](/img/in-post/pytorch-dispatcher-keyset-bits.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
原文 /pytorch-dispatcher-and-operator-system.html 七.2。KeySet = ((各输入 OR | TLS included) − TLS excluded) & 这个算子的非 fallthrough 掩码。
x + y：输入 {AutocastCUDA, AutogradCUDA, ADInplaceOrView, CUDA}；减去默认 excluded 的 Autocast 一族；掩掉 ADInplaceOrView 和 BackendSelect；剩 {AutogradCUDA, CUDA}，读 dispatchTable_[97]。去掉 Autograd 后读 [2]。
</aside>

<!-- v -->

### Operator Table 在内存里：哈希表找算子，定长数组找 Key

![Operator Table 的物理结构：Dispatcher 里一张按算子名查的哈希表，每个 OperatorEntry 里一个按 DispatchKey 下标的定长数组](/img/in-post/pytorch-dispatcher-and-operator-system-table-layout.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文 /pytorch-dispatcher-and-operator-system.html 第四章第 4 节。按算子名查哈希表只在 at::add 第一次调用时做一次，句柄缓存；之后每次调用只读 dispatchTable_[最高优先级 Key 的下标]。ADInplaceOrView 在 add 上是 fallthrough，合并 KeySet 时被掩码去掉。功能 Key（functionality key）的实现做完自己的事再分发，后端 Key（backend key）的实现计算数值。一行是一个重载：add.Tensor、add.Scalar、add.out 各占一行；torch.ops.aten.add 是 OpOverloadPacket，调用时按顺序套各重载的 Schema，.default 指重载名为空的那一行。别名 Key 不占列，注册时展开：CompositeExplicitAutograd 到所有后端 Key（backend_dispatch_keyset），CompositeImplicitAutograd 再加 Autograd Key（math_dispatch_keyset）；自己注册的格不被覆盖，例如 _fused_rms_norm 的 CUDA 格是专用 Kernel，CPU 与 AutogradCPU 格是 rms_norm_composite。
</aside>

---

## 08 · 扩展 PyTorch（上）：给 Operator Table 加一行

**先定 Schema，再分四个阶段填满这一行**

![四个阶段与 Operator Table 的格子：每个阶段新填的格子用橙色标出](/img/in-post/extending-pytorch-cpp-extensions-and-custom-operators-stage-slots.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /extending-pytorch-cpp-extensions-and-custom-operators.html。例子是 scale_shift。阶段一 Python 实现留下参考结果；阶段二 C++ CPU；阶段三 CUDA；阶段四注册反向和 Fake。换实现时 Schema 不变。
实现里必须处理四件事：device、dtype、stride、生命周期。官方包按 cxx11 ABI 编译，换一个 PyTorch 小版本通常要重新编译扩展。
</aside>

<!-- v -->

### 从源码到被调用：注册发生在库加载时

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
flowchart LR
    S["扩展源码<br/>实现 + TORCH_LIBRARY"] --> SO["共享库 .so"] --> INIT["加载时静态初始化<br/>m.def 写 Schema、m.impl 填槽位"] --> T[("Operator Table<br/>myops::scale_shift 一行")]
    PY["torch.library<br/>register_autograd、register_fake"] --> T
    T --> DSP["Dispatcher<br/>按 DispatchKeySet 取槽位"] --> IMPL["Autograd 包装<br/>→ CPU / CUDA 实现"]
```

<aside class="notes" markdown="1">
库没被加载，它的实现就不在表里；`torch.compile` 追踪时走的是 Fake 实现，只给出输出的 shape / dtype / device。
</aside>

<!-- v -->

### CPU 实现：按 stride 取数，不按内存顺序

**拿 `data_ptr` 从头扫，非连续输入就会错位**

![对 x.t() 按内存顺序遍历与按 stride 取数的结果对照，错位的四个格子标红](/img/in-post/extending-pytorch-cpp-extensions-and-custom-operators-stride-values.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /extending-pytorch-cpp-extensions-and-custom-operators.html 第五章第 3 节。两种办法选一个：先 contiguous() 用一次拷贝换 Kernel 简单，或用 TensorIterator 按 stride 遍历。dtype 用 AT_DISPATCH 展开。
</aside>

<!-- v -->

### CUDA 实现：访存按 32 B 扇区取

**同样 32 个数，取 4、8 或 32 个扇区**

![一个 warp 的 32 个线程在三种访问模式下各取多少个扇区](/img/in-post/extending-pytorch-cpp-extensions-and-custom-operators-sectors.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /extending-pytorch-cpp-extensions-and-custom-operators.html 第六章第 2 节。连续访问 4 个扇区，带宽利用 100%；stride 2 是 8 个，50%；完全分散是 32 个，1/8，最多多搬 8 倍。block 数 = (n + 255) / 256。Kernel 提交到当前 stream 后立即返回。
</aside>

<!-- v -->

### 反向要自己注册，漏了不报错

**没有反向时 `x.grad` 是 `None`；写错了要靠 `gradcheck`**

![同一组数的前向与反向：x 里的 2 变成 y 里的 5，再变成 x.grad 里的 10](/img/in-post/extending-pytorch-cpp-extensions-and-custom-operators-backward-values.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /extending-pytorch-cpp-extensions-and-custom-operators.html 第七章第 2 节、第八章。opcheck 检查 Schema、Fake 与真实输出是否一致，查不出漏写或写错的反向；gradcheck 用数值差分核对反向公式，输入要 float64。Fake 的 stride 也要和真实输出一致，默认的 empty_like 对 x.t() 会报错误的 stride。
</aside>

---

## 09 · 扩展 PyTorch（下）：给 Operator Table 加一列

**新硬件填 PrivateUse1 这一列，不改 PyTorch 源码**

![扩展 PyTorch 的两个方向：加一个算子是加一行，加一种设备是加一列](/img/in-post/extending-pytorch-new-hardware-with-privateuse1-two-directions.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /extending-pytorch-new-hardware-with-privateuse1.html。ROCm 借用 CUDA 的 Key，XPU 是树内 Key，源码里没有的卡共用预留的 PrivateUse1。参考实现是 PyTorch v2.16.0 源码树里的 OpenReg，用主机内存模拟一块卡。
</aside>

<!-- v -->

### 接入一块新卡：六步

| 步 | 做什么 | 做完能跑什么 |
|---|---|---|
| 1 | 改名 `rename_privateuse1_backend` | `torch.device("openreg")` |
| 2 | Guard 与 Allocator | 切换设备、分配内存 |
| 3 | 13 个只管内存的算子 | `x.to("openreg")`、`x.view(...)`、`x.item()` |
| 4 | 全局回退到 CPU | `x + y` 和绝大多数算子，结果对，但慢 |
| 5 | 按 Profiler 补热点 Kernel | 同样的代码变快 |
| 6 | Dynamo、Inductor 各登记一次 | `torch.compile` 为这块卡生成 Kernel |

<aside class="notes" markdown="1">
原文 /extending-pytorch-new-hardware-with-privateuse1.html 第九章。视图算子不能回退：视图要和原张量共用存储，CPU 上建出来的结果做不到，所以 view、as_strided 在 13 个最小算子里。
</aside>

<!-- v -->

### `import` 之后，各张表里多了一格

![加载 torch_openreg 之后各登记表里 PrivateUse1 那一格：c10 的 Guard 与分配器数组、钩子与设备名，Dispatcher 里各算子的 PrivateUse1 槽位与 backendFallbackKernels_](/img/in-post/pytorch-dispatcher-privateuse1-registries.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
原文 /extending-pytorch-new-hardware-with-privateuse1.html 第三章第 4 节。设备扩展经 entry point 组 torch.backends 在 import torch 时自动加载。一个算子的 PrivateUse1 槽位依次取：直接注册的、Composite 或默认实现、backend fallback。
</aside>

<!-- v -->

### 退回 CPU 的 `x + y`：4 次拷贝

**6 次加法，搬了 96 字节**

![x + y 退回 CPU 的四次拷贝：x、y、out 依次从设备拷到主机，CPU 把结果写进 out 的副本，再从主机拷回设备上的 out](/img/in-post/extending-pytorch-new-hardware-with-privateuse1-four-copies.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /extending-pytorch-new-hardware-with-privateuse1.html 第七章。add.Tensor 有默认实现：在卡上分配 out，再调 add.out；add.out 没有实现，落到回退函数。第 3 次拷 out 看起来多余，但回退函数对所有算子是同一段代码，不知道旧值会不会被读到。
代价随数据量放大：回退的是 4096 × 4096 bf16 权重的 mm 时，光权重每次就要拷 32 MiB，按 PCIe 4.0 x16 约 1 ms；在卡上算约 17 µs（按带宽估算）。
</aside>

---

## 10 · 编译执行：`torch.compile` 到底做了什么

**编译发生在调用时，Guard 决定能不能复用**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
flowchart LR
    CALL["调用"] --> GD{"Guard 成立?"} -->|是| RUN["执行产物"]
    GD -->|都不成立| TRIG["触发编译"] --> DY["编译器三段<br/>见下一页"]
    DY -->|"写入新条目"| RUN
```

<aside class="notes" markdown="1">
原文 /pytorch-compilation-and-graph-optimization.html。Dynamo 捕获 → AOTAutograd 变换 → Inductor 生成，三段共享 FX Graph；捕获不了的地方 graph break，交还 Python 按 Eager 执行。
</aside>

<!-- v -->

### 编译器：触发时跑一次

**三段共享 FX Graph，触发编译时各跑一遍**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 190}}}%%
flowchart LR
    DY["Dynamo 捕获<br/>Graph Break 划边界"] --> FX1[("FX Graph<br/>torch 级")]
    FX1 --> AOT["AOTAutograd<br/>反向展开 · 分解"] --> FX2[("FX × 2<br/>ATen 级")]
    FX2 --> IND["Inductor<br/>融合 · 内存规划"] --> CODE["Triton / C++"]
```

<aside class="notes" markdown="1">
原文 /pytorch-compilation-and-graph-optimization.html。backend="eager" / "aot_eager" / "inductor" 三档定位问题在哪一段。AOT 是 Ahead-Of-Time：反向图在编译时提前得到。编译产物分两层：外层是改写后的 Python 字节码，仍由 CPython 执行；它调用 call()，call() 启动的 Kernel 才是机器码。FX Graph × 2 指前向图和反向图，都是 ATen 级 FX Graph。add + relu 的 Kernel 融合发生在 Inductor 的 Scheduler，改的是 Inductor IR，不是 FX Graph。Guard 和改写后的字节码成对存成一条 CacheEntry，挂在原 code object 上；f.__code__ 不变，每次调用时钩子检查 Guard，命中就用新 code object 另建一帧执行。前向图多返回的保存值由 ctx.save_for_backward 存进这次调用的 CompiledFunctionBackward 节点；反向图默认到第一次 backward() 才交给 Inductor 编译。Inductor 每张图生成一个 Python 文件，Kernel 源码以字符串写在里面；CUDA 默认生成 Triton，CPU 默认生成 C++，都可以用配置项换。
</aside>

<!-- v -->

### Dynamo 逐条符号求值字节码：`128 > 64` 在编译期折叠成 True

![Dynamo 逐条符号求值 f 的字节码：模拟栈、FX 节点与 Guard](/img/in-post/pytorch-compilation-and-graph-optimization-bytecode-steps.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
原文 /pytorch-compilation-and-graph-optimization.html 三.2，原文里这张图可以逐步播放。x [128, 32]、weight [32, 64]、bias [64]，字节码按 CPython 3.12（省略 RESUME 和 NULL）共 18 条。栈上放 T(·)（持有 FakeTensor 的 VariableTracker），Tensor 操作追加 FX 节点；x.shape → Size(128, 32) → [0] 得 128 → 与 64 比较得 True，都在栈上折叠，并记 Guard x 的 size == [128, 32]；POP_JUMP_IF_FALSE 方向已定，tanh 分支 5 条不追踪；torch.relu 记身份 Guard。FX Graph 共 7 个节点：3 个 placeholder、matmul、add、relu、output。
</aside>

<!-- v -->

### 融合改的是数据：3 个 buffer 变成 1 次分配

![融合前后的 IR 节点与 buffer，以及融合 Kernel 怎样按下标读写](/img/in-post/pytorch-compilation-and-graph-optimization-fusion-buffers.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
add 和 relu 都是按下标算一个元素的函数，复合成一个循环体 max(buf0[i] + bias[i % 64], 0)，add 的输出只在寄存器里。mm 的输出只被融合节点读，且每个下标先读后写同一位置，所以直接写回 mm 的那块内存：三个 buffer 变成一次分配。bias 只有 64 个元素，下标 i 读 bias[i % 64]。
</aside>

<!-- v -->

### Inductor 的内存规划：三个逻辑值共用一次分配

![call() 里 buffer 的生命周期：三个逻辑值共用一次分配](/img/in-post/pytorch-compilation-and-graph-optimization-buffer-lifetime.svg){: style="max-height: 380px"}

<aside class="notes" markdown="1">
原文 /pytorch-compilation-and-graph-optimization.html 第五章第 4 节。
</aside>

<!-- v -->

### 融合 Kernel 不查 Operator Table：入口比一次 Guard

![按设备选实现：Eager 查 Operator Table，编译后比 Guard 选缓存条目](/img/in-post/pytorch-compilation-and-graph-optimization-dispatch-vs-guard.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
融合 Kernel 没有 Schema，Operator Table 里没有它的行。按 device、dtype 选实现在编译时做完：Inductor 按 Tensor 的 device 选 Triton 或 C++。运行时 Guard 在入口比较每个 Tensor 的 DispatchKeySet、dtype、device 编号、requires_grad、shape；换成 CPU Tensor 则 Guard 不通过，重新编译出 CPU 版，作为第二个缓存条目。extern_kernels.mm 就是 torch.mm，仍走一次 Dispatcher；没有 lowering 的算子（如 aten.histc）也照常走。自定义算子没有分解、没有 lowering 时变成 FallbackKernel（ExternKernel 的子类），Scheduler 不让它和前后融合。外部的图改写经 torch._inductor.config 的钩子插入：pre_grad_custom_pass 在 AOTAutograd 之前（有 uuid 时只在缓存没命中才跑），post_grad_custom_pre_pass / post_grad_custom_post_pass 在之后、lowering 之前；post-grad 的 pass 要实现 CustomGraphPass.uuid()，它进 FX Graph 缓存的 key（vLLM 的 PostGradPassManager 就挂在 post_grad_custom_post_pass 上）。
</aside>

<!-- v -->

### 缓存条目链表：从表头逐条查 Guard，新条目和命中的条目都放表头

![f 的五次调用里缓存条目链表与 Guard 的逐条检查](/img/in-post/pytorch-compilation-and-graph-optimization-cache-entry-steps.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文 /pytorch-compilation-and-graph-optimization.html 七.5，原文里这张图可以逐步播放。PyTorch v2.16.0 默认 LRU（extra_state.cpp：新条目用 entries.splice 插到表头，命中时 move_to_front）。[128, 32] 冷编译出 A（0/0，size[0] == 128）→ [A]；再来 [128, 32] 命中 A；[256, 32] 查 A 失败，自动动态编译出 B（0/1，s0 > 64）→ [B, A]；[32, 32] 先查 B 再查 A 都失败，编译出 tanh 版 C（0/2，s0 ≤ 64）→ [C, B, A]；再来 [128, 32] 查 C 失败、查 B 通过，B 移回表头 → [B, C, A]。A 排在表尾，不会再被命中。上限 recompile_limit = 8。
</aside>

<!-- v -->

### 三个算子的小函数：Eager 与热路径

| | Eager | `torch.compile` 热路径 |
|---|---|---|
| Python 进入 C++ | 3 次 | 1 次 |
| Dispatcher 分发 | 3 个算子，各 2 次 | 只剩 `mm` 一个算子 |
| 前向 Kernel launch | 3 | 2 |
| 中间 Tensor | 2 个 | 0 个 |
| Autograd 节点 | 3 个 | 1 个 |
| 第一次调用 | 无额外成本 | 秒级编译 |
| shape 变化 | 无感 | Guard 失败，重编译 |

<aside class="notes" markdown="1">
原文 /pytorch-compilation-and-graph-optimization.html 第七章第 6 节。f 是 x @ weight + bias，再 relu 或 tanh。Guard 从 size[0] == 128 放宽到 s0 > 64；缓存条目上限 8。
</aside>

<!-- v -->

### 自定义图 pass：把手写的算子换进图里

**匹配不到时不报错，所以要数替换了几处**

![自定义图 pass 改写前后的图与每个节点的输出](/img/in-post/pytorch-compilation-and-graph-optimization-graph-pass-rewrite.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /pytorch-compilation-and-graph-optimization.html 第八章。Inductor 不知道 mm、add、relu 合起来等于手写的 linear_relu，要由写算子的人写成 pass。默认挂在 post-grad 钩子上：这时反向图已经生成，手写算子不用另注册反向。CPU 上内置 pass 会先把 mm 和 add 合成 addmm，所以要用 post_grad_custom_pre_pass。uuid 从源文件算，否则改了 pass 还会加载旧代码。
</aside>

<!-- v -->

### 整图导出：C++ 服务里没有 Python 可以退

**`torch.export` 捕获不了就报错，调用时不再编译**

![同样四次调用：torch.compile 按需编译，导出的图或执行或报错](/img/in-post/pytorch-compilation-and-graph-optimization-export-four-calls.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-compilation-and-graph-optimization.html 第九章。默认导出用 FakeTensor 执行一遍 forward，if 只留下示例输入走到的那一支。batch 会变要声明 Dim("batch", min=65)；想两支都留在图里，把 if 换成 torch.cond。
</aside>

<!-- v -->

### `torch.compile` 与 `torch.export`：同一套图和 Inductor

| | `torch.compile` | `torch.export` + AOTInductor |
|---|---|---|
| 何时捕获 | 调用时，Dynamo 求值字节码 | 运行前，FakeTensor 执行一遍 |
| 捕获不了 | graph break，交还 Python | 报错 |
| 换了 shape | 重新编译一份 | 超出声明的范围就不支持 |
| 图 | 前向、反向 | 只有前向 |
| 在哪里运行 | Python 进程 | Python 或 C++，加载 `.pt2` |

<aside class="notes" markdown="1">
原文 /pytorch-compilation-and-graph-optimization.html 第九章第 1、5、6 节。ExportedProgram 自带参数，不需要原来的 Python 类；它里面没有 Kernel，ep.module()(x) 逐个算子按 Eager 执行。AOTInductor 的产物默认不检查输入 shape，要由调用方保证。
</aside>

<!-- v -->

### 常见误区

- 「换 batch size 变慢是编译器 bug」：默认只慢一次：重编译把这一维改成符号；每次都慢是 `dynamic=False` 或被特化
- 「编译后完全不经过 Dispatcher」：融合 Kernel 不经过；`extern_kernels.mm` 和没有 lowering 的算子照常分发
- 「`if x.sum() > 0` 把函数切成前后两张图」：是 `if` 之前一张、两个分支各一张；分支的图第一次走到才编译

---

## 11 · 性能优化：CPU 与 GPU 是两条异步时间线

**优化是把瓶颈从一类推到另一类**

![CPU 提交与 GPU 执行的两条时间线](/img/in-post/pytorch-performance-optimization-and-debugging-cpu-gpu-queue.svg){: style="max-height: 420px"}

<aside class="notes" markdown="1">
原文 /pytorch-performance-optimization-and-debugging.html。六类瓶颈：Python / Launch-bound（CPU 侧）、Memory / Compute-bound（GPU 侧）、Sync-bound（两侧之间）、Data-bound（输入）。计时必须先同步。
</aside>

<!-- v -->

### 按 GPU 泳道形态定瓶颈类别

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 170}}}%%
flowchart LR
    tl["profiler 时间线"] --> q1{"GPU 泳道？"}
    q1 -->|"稀疏，大段空闲"| q2{"CPU 在忙什么？"}
    q1 -->|"与 CPU 交替空洞"| sync["Sync-bound<br/>.item() 过多"]
    q1 -->|"密集"| q3{"时间被谁占？"}
    q2 -->|"停在 DataLoader"| data["Data-bound<br/>加 worker、离线预处理"]
    q2 -->|"launch 占大头"| launch["Launch-bound<br/>增大 batch、融合"]
    q2 -->|"框架逻辑"| py["Python-bound<br/>向量化"]
    q3 -->|"逐元素"| mem["Memory-bound<br/>融合、SDPA"]
    q3 -->|"mm / conv"| comp["Compute-bound<br/>bf16、Tensor Core"]
    classDef cpu fill:#fde9d9,stroke:#c0392b
    classDef gpu fill:#e8f5e9,stroke:#1e8449
    classDef mid fill:#fff4d6,stroke:#b9770e
    class launch,py,data cpu
    class mem,comp gpu
    class sync mid
```

<aside class="notes" markdown="1">
原文 /pytorch-performance-optimization-and-debugging.html 第四章第 8 节。每个算子在 CPU 上的固定成本是几微秒到几十微秒，与 Tensor 大小无关。
开了 torch.compile，GPU 泳道里是 Inductor 的 Kernel：triton_poi_ 逐元素、triton_red_ 规约、triton_per_ 短规约整行一次装下、triton_tem_ 模板矩阵乘；fused_ 后面是分解前的 ATen 算子名，按字母序。
</aside>

<!-- v -->

### Roofline：先算下界，再说慢不慢

**时间下界 = max(数据量 / 带宽，运算量 / 算力)**

![A100 Roofline：横轴算术强度，纵轴可达算力，斜线是 HBM 2.0 TB/s，两条水平线分别是 FP32 19.5 TFLOPS 与 BF16 312 TFLOPS；逐元素算子在斜线上，GEMM 在平台上](/img/in-post/pytorch-performance-optimization-and-debugging-roofline.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
原文 /pytorch-performance-optimization-and-debugging.html 第三章第 6 节、第六章第 1 节。A100 的 ridge：FP32 ≈ 10、BF16 ≈ 156 FLOP/Byte。实际时间除以下界，才知道慢几倍。
</aside>

<!-- v -->

### SDPA：省的是访存，不是算术

**六个 Kernel 变一个，中间的 `att` 不再写出**

![手写 attention 六个 Kernel 与 SDPA 一个 Kernel 的读写量（batch=32、bf16 autocast，一层前向，推算）](/img/in-post/pytorch-performance-optimization-and-debugging-attention-bytes.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /pytorch-performance-optimization-and-debugging.html 第六章第 9 节，推算。一层手写 attention 的下界 0.97 ms，其中算术只要 0.055 ms；SDPA 读写 67.1 MB。
</aside>

<!-- v -->

### 案例：每样本下界从 9.38 ms 到 0.67 ms

**差 14 倍，每一步都在换瓶颈类别**

![案例各步的每样本时间下界、提交次数与临界提交成本（A100，推算）](/img/in-post/pytorch-performance-optimization-and-debugging-case-lower-bound.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-performance-optimization-and-debugging.html 第九章。A100，12 层、d = 512、T = 512，数字全部是按公开规格推算的下界，不是实测。
每样本：基线 9.38 → fused 优化器 8.32 → batch 32 7.86 → bf16 1.59 → torch.compile 1.02 → SDPA 0.67 ms。基线提交 1638 次，平均每次提交超过 5.7 µs 就是 launch-bound。前两步下界降得少，因为它们省的是 GPU 的等待，下界里本来没有等待。
峰值显存 0.77 → 10.33 → 9.23 → 4.33 GB（编译一步待量）；再加 checkpoint 降到 1.25 GB，但每样本回到 0.84 ms，不采用。
</aside>

<!-- v -->

### 公开实测：同样几步，GPT-2 124M 快了约 10 倍

| 改动 | step 时间 | 相对上一步 |
|---|---:|---:|
| 起点，fp32 | 1000 ms | |
| TF32 | 333 ms | 3.0 倍 |
| bf16 autocast | 300 ms | 1.1 倍 |
| `torch.compile` | 130 ms | 2.3 倍 |
| FlashAttention | 96 ms | 1.35 倍 |
| 词表 50257 → 50304 | 93 ms | 1.03 倍 |

矩阵乘变快之后，剩下的时间大多在别处，所以融合比继续降精度有效

<aside class="notes" markdown="1">
原文 /pytorch-performance-optimization-and-debugging.html 第九章第 2 节。数据来自 Karpathy《Let's reproduce GPT-2 (124M)》的视频章节标题，标题没有写 GPU 型号。另一组是 PyTorch 官方博客：A100 80GB 上 nanoGPT 只换 attention，每个 batch 约 143 → 113 ms，再补齐词表到 87 ms。
</aside>

<!-- v -->

### record_stream：块等 compute_stream 的 Event 才回 pool

![copy_stream 上 3 个 batch 的显存块：wait_stream、record_stream、Event 回收，以及漏写 record_stream 时被提前复用](/img/in-post/pytorch-performance-optimization-and-debugging-record-stream-steps.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
原文 /pytorch-performance-optimization-and-debugging.html 七.5，原文里这张图可以逐步播放。3 个 batch 各 4 MiB，落在 copy_stream 的同一个 20 MiB Segment：X0 [0,4)、X1 [4,8)、X2 [8,12)。record_stream 只把 compute 记进 stream_uses；free(X0) 时在 compute_stream 上 record E0，memory_allocated 先减 4 MiB，块不回 pool；分配 b2 时 E0 未完成，切新块 X2；之后的 malloc 查到 E0、E1 完成，X0、X1 合并成 [0,8)。漏写 record_stream：X0 立即回 pool，b2 的 best-fit 拿到 X0，H2D b2 覆盖 model(b0) 正在读的数据。源码 PyTorch v2.16.0 CUDACachingAllocator.cpp free / recordStream / insert_events / process_events。
</aside>

<!-- v -->

### 碎片：空闲 9 MiB，给不出连续的 5 MiB

![20 MiB Segment 的碎片、尾部扩展与 empty_cache 的边界](/img/in-post/pytorch-performance-optimization-and-debugging-expandable-segments.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
原文 /pytorch-performance-optimization-and-debugging.html 第八章第 6 节；八.5 有逐步播放的切分与合并。普通 Segment：reserved 20 MiB、allocated 11 MiB，三块空闲各 3 MiB，没有一块够 5 MiB，只能再申请 20 MiB，驱动不够就 OOM。
expandable_segments:True：从尾部空闲的 3 MiB 接着映射 20 MiB，从偏移 17 切出 5 MiB，reserved 40、allocated 16。empty_cache() 不能搬动活跃块，对这种碎片没有用。
</aside>

<!-- v -->

### 两个误区

- **「GPU 利用率低就优化 Kernel」**：GPU 在等，先看是等 CPU 提交、等同步还是等数据
- **「低精度总能加速」**：launch-bound 时 Kernel 数不变，autocast 还多出类型转换的 Kernel；先解决 CPU 侧，再上 bf16

---

## 12 · 分布式（上）：DDP 与 FSDP2，计算不切开

**五类状态，每一类选复制还是分片**

![DDP、FSDP2 与 TP、PP、CP、EP 对五类状态的决定：上篇计算不切开，下篇计算也切开](/img/in-post/pytorch-distributed-ddp-and-fsdp2-map.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-distributed-ddp-and-fsdp2.html。五类状态：数据、参数、梯度、优化器状态、激活值。
ring all_reduce 每 rank 收发 $$2(N-1)/N \cdot n \to 2n$$，不随 N 减少。NCCL 的集合通信在 GPU 上是通信 Kernel，异步发起时和计算 Kernel 排在不同的 Stream 上。SPMD：程序一份，进程 N 个。
</aside>

<!-- v -->

### 计算切不切：上下两篇的分工

![同一个 Linear 层 y = xW：FSDP 先凑齐再算，TP 列并行把计算也切开](/img/in-post/pytorch-distributed-training-gather-vs-split.svg){: style="max-height: 420px"}

FSDP 分片的是存储，仍是**数据并行**；TP / PP / CP / EP 切开计算，是**模型并行**

<aside class="notes" markdown="1">
原文 /pytorch-distributed-ddp-and-fsdp2.html 的「计算切不切：上下两篇的分工」一节。W 是 2 行 4 列，N = 2。FSDP：两个 rank 各存一行，all_gather 后各用自己的输入算出完整输出。TP 列并行：各存两列，不凑齐，同一个输入各算出输出的一半，拼接后才完整。前者省静态显存，单层仍要放进一张卡；后者能处理单层放不下，代价是通信在前向的关键路径上。
</aside>

<!-- v -->

### DDP Reducer：pending 归零，按桶号顺序发 all_reduce

![DDP Reducer：layer 4、2、1、3 的梯度依次就位，b1 先归零也要等 b0，同一次循环发出 all_reduce b0、b1，再逐桶等待拷回 .grad](/img/in-post/pytorch-distributed-training-reducer-steps.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
原文 /pytorch-distributed-ddp-and-fsdp2.html 三.2，原文里这张图可以逐步播放。4 个参数各 3276800 个 fp32 = 12.5 MiB，显式 bucket_cap_mb=25，重建后 buckets_[0] = layer 4、layer 3，buckets_[1] = layer 2、layer 1，2 个 rank。每就位一个梯度，乘 1/2 拷进桶、pending 减 1。layer 3 最后到：b1 先归零，mark_bucket_ready(1) 因 next_bucket_ 为 0 直接返回；b0 归零后同一次循环依次发 b0、b1，next_bucket_ 到 2 后排队 finalize_backward，逐桶 wait 并把平均值 0.4、0.3、0.7、0.6 拷回 .grad。不传 bucket_cap_mb 时首桶上限 1 MiB，同样 4 个参数会分成 {layer 4}、{layer 3, 2}、{layer 1} 三个桶。
</aside>

<!-- v -->

### DTensor：同一个 W，四种摆法

**`Shard` 按哪一维切，`Replicate` 各一份，`Partial` 待相加**

![同一个 2×4 的 W 在两个 rank 上的四种摆法：Shard(0)、Shard(1)、Replicate、Partial](/img/in-post/pytorch-distributed-ddp-and-fsdp2-placements.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-distributed-ddp-and-fsdp2.html 第四章第 2 节。Placement 有三种：Shard(dim)、Replicate、Partial；图里 Shard 画了两个维度。橙色的格子跟着 W 里的 5 走：Partial 时两边是 2 和 3，相加才是 5。
</aside>

<!-- v -->

### 换一种摆法，就是一次集合通信

![W 的五种摆法转换：all_gather、all_to_all、all_reduce、reduce_scatter 和不通信](/img/in-post/pytorch-distributed-ddp-and-fsdp2-redistribute.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文 /pytorch-distributed-ddp-and-fsdp2.html 第四章第 3 节。all_reduce = reduce_scatter + all_gather：DDP 做整个，FSDP2 的梯度只做前一半。
</aside>

<!-- v -->

### FSDP2 的六步：用前凑齐，用完释放

![FSDP2 一步的数值：W 从分片、凑齐、前向、反向、归约到更新](/img/in-post/pytorch-distributed-ddp-and-fsdp2-fsdp-steps.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
原文 /pytorch-distributed-ddp-and-fsdp2.html 第五章第 2 节。W = [[1, 2, 3, 4], [5, 6, 7, 8]]，rank 0 的输入 [1, 1]，rank 1 的输入 [1, 0]。跟着 5 走：平时只在 rank 1；凑齐后两边都有；梯度分别是 1 和 0，平均 0.5 只留给 rank 1；5 − 0.1 × 0.5 = 4.95。前向后释放完整参数，反向再 all_gather 一次。
</aside>

<!-- v -->

### 显存与通信：省的是 16P → 16P/N

| 策略 | 每卡静态显存（字节） | 每步通信（元素数） | 按字节（bf16 参数、fp32 梯度） |
|---|---|---|---|
| DDP | $$16P$$ | $$2P$$ | $$8P$$ |
| ZeRO-1 | $$4P + 12P/N$$ | $$2P$$ | — |
| ZeRO-2 | $$2P + 14P/N$$ | $$2P$$ | — |
| ZeRO-3 / FSDP2 | $$16P/N$$ | $$3P$$ | $$8P$$ |

参数与梯度的 dtype 相同时，FSDP2 的通信才比 DDP 多 50%

<aside class="notes" markdown="1">
原文 /pytorch-distributed-ddp-and-fsdp2.html 第五章第 1 节。ZeRO-3 通信：两次 all_gather 参数加一次 reduce_scatter 梯度，共 3P 个元素。按字节：2 × P × 2 + P × 4 = 8P，和 DDP 归约 fp32 梯度的 2 × P × 4 = 8P 相同。
</aside>

<!-- v -->

### 案例：先算每卡放不放得下

**8B 用 DDP 光静态状态就要 128.5 GB，FSDP2 降到 39.2 GB**

![案例各步的每卡显存（推算）：DDP 放不下 8B，FSDP2 降到 39 GB，HSDP 介于 FSDP2 的 8 卡与 32 卡之间](/img/in-post/pytorch-distributed-ddp-and-fsdp2-case-memory.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-distributed-ddp-and-fsdp2.html 第七章，H100 80 GB，全部按公开规格推算。1B DDP 8 卡 60.3 GB；8B FSDP2 8 卡 39.2 GB，已含 activation checkpointing；32 卡 FSDP2 12.0 GB，HSDP 24.1 GB。DDP 的 16P 不随卡数下降，加多少张卡都放不下。
</aside>

<!-- v -->

### 案例：再算通信藏不藏得住

**总 batch 不变时加卡，计算变短，通信几乎不变**

![案例各步的计算与通信时间下界（推算）：扩到 32 卡后计算缩短、通信几乎不变](/img/in-post/pytorch-distributed-ddp-and-fsdp2-case-bounds.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-distributed-ddp-and-fsdp2.html 第七章，推算。8B FSDP2 从 8 卡到 32 卡，总 batch 保持 32 条：计算 1066 → 266 ms，通信 125 → 156 ms，占比从 12% 升到 59%。HSDP 让 all_gather 留在节点内（125 ms），跨节点只有梯度归约（120 ms），两段走不同链路，可以同时进行。代价是每卡多 12 GB 显存。
</aside>

<!-- v -->

### 三个误区

- **「FSDP 比 DDP 省显存也省通信」**：省的是显存；通信按元素数是 3P 对 2P，常见 dtype 下按字节相同
- **「参数分片了就是模型并行」**：FSDP 计算前把一层凑齐，仍是数据并行；计算也切开的才是
- **「加卡就该线性加速」**：带宽项通信量不随 N 减少，每卡计算随 N 缩小；藏不住就换策略

---

## 13 · 分布式（下）：TP、PP、CP 与 EP，计算也切开

**传的从参数变成激活值，计算多数要等它**

| 策略 | 切什么 | 传什么 | 要注意 |
|---|---|---|---|
| TP | 一层内部的矩阵 | 每层前向 2 次、反向 2 次 all_reduce | 在关键路径上，留在节点内 |
| PP | 层与层之间 | stage 边界的激活 | 气泡 $$(K-1)/(M+K-1)$$ |
| CP | 序列 | attention 的 K、V | 可以与计算重叠 |
| EP | expert | token，两次 all_to_all | 各 expert 负载要均衡 |

单层太大、序列太长，一张卡算不完一条样本时才必须用

<aside class="notes" markdown="1">
原文 /pytorch-distributed-tp-pp-cp-and-ep.html。8B 模型 TP = 8：通信 67 ms 在关键路径上，对 100 ms 的计算；同样的通信跨节点要 602 ms，所以 TP 留在节点内。
PP 的气泡：K = 4 时，M = 4 是 43%，M = 32 约 9%。
</aside>

<!-- v -->

### TP：列并行直接接行并行，前向只通信一次

![TP 前向的数值：W 按列切、V 按行切，最后 all_reduce 得到与单卡相同的结果](/img/in-post/pytorch-distributed-tp-pp-cp-and-ep-tp-forward.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
原文 /pytorch-distributed-tp-pp-cp-and-ep.html 第二章第 1 节。橙色跟着第一个 token：rank 0 的部分和是 6，rank 1 是 22，相加得 28，与单卡一致。反向时 W、V 的梯度各算各的，对 X 的梯度还要一次 all_reduce。
</aside>

<!-- v -->

### 异步 TP：两条流交替拷贝与 matmul

![异步 TP：rank 1 先把 A1 拷进对称内存并 barrier，再在当前流与 backend_stream 上交替拷贝 rank 2、3、0 的分片和计算 matmul](/img/in-post/pytorch-distributed-training-async-tp-steps.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
原文 /pytorch-distributed-tp-pp-cp-and-ep.html 二.7，原文里这张图可以逐步播放。TP = 4，A_r 是 1 × 2，rank 1 的 B = [3, 1]。各 rank 先把分片拷进对称内存的 p2p 缓冲区并 barrier(channel=1)，本地分片 A1·B = 1 才开算；step 1、3 在 backend_stream，step 2 在当前流，remote_rank = (step + rank) % 4 依次是 2、3、0，输出 4、7、3。同一条流上拷贝和 matmul 串行，重叠来自两条流交替；最后当前流 wait_stream(backend_stream) 并 barrier(channel=0)。
</aside>

<!-- v -->

### CP：因果 attention 要按 zigzag 切

**按顺序切是 3、7、11、15 格，zigzag 后各 9 格**

![因果 attention 的两种切法：按顺序切时四个 rank 分别算 3、7、11、15 格，zigzag 时各 9 格](/img/in-post/pytorch-distributed-tp-pp-cp-and-ep-zigzag.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-distributed-tp-pp-cp-and-ep.html 第四章第 3 节。每一步的时间由最忙的 rank 决定。K、V 沿环传一圈，可以边传边算。128k 长度的 8B：每卡显存 180 → 39.2 GB，CP 通信 100 ms 对 3.27 s 的计算（推算）。
</aside>

<!-- v -->

### EP：token 送到 expert 那里，算完送回原位

![EP 中 6 个 token 的一次往返：选 expert、送出、计算、送回原位置](/img/in-post/pytorch-distributed-tp-pp-cp-and-ep-ep-tokens.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文 /pytorch-distributed-tp-pp-cp-and-ep.html 第五章第 1 节。橙色跟着 11 走：rank 0 的第二个 token 选了 expert 3，送到 rank 1，乘 4 得 44，再送回 rank 0 的第二个位置。
</aside>

<!-- v -->

### 案例：70B 在 4 机 32 卡上，三种切法

**跨节点快选 FSDP2，跨节点慢选 TP × PP**

| 方案 | 计算要等的通信 | 可以重叠的通信 | 每机只有一张 50 GB/s 网卡时 |
|---|---|---|---|
| A：FSDP2 = 32 | 无 | 1.37 s，跨节点 | 10.9 s |
| B：TP = 8、FSDP2 = 4 | 0.67 s，节点内 | 1.06 s，跨节点 | 8.5 s |
| C：TP = 8、PP = 4 | 0.67 s，节点内 | 约 11 ms，跨节点 | 0.09 s |

三种方案的计算时间下界都是 2.39 s；C 另有 8.6% 的气泡

<aside class="notes" markdown="1">
原文 /pytorch-distributed-tp-pp-cp-and-ep.html 第七章，H100，每机 8 张网卡合计 400 GB/s，全部按公开规格推算。70B 静态状态 16P = 1129 GB，8 卡分片每卡 141 GB 放不下，至少切 32 份（35.3 GB）。A 的“无”以 prefetch 生效为前提。最后一列是跨节点通信的时间。
</aside>

---

## 14 · 工程体系：一次改动过七关

**守住三件事：正确性、性能、兼容性**

| 关 | 守住什么 |
|---|---|
| ① 本地构建能跑 | 改实现只重编一个文件；改 Schema 要重跑代码生成 |
| ② 结果正确 | OpInfo 声明一次，测试自动展开；五种 oracle |
| ③ 没有变慢 | 指令数看 CPU 开销，逐日曲线看端到端 |
| ④ 审查与 CI | 合入前跑 `pull`、`trunk`，更慢的合入后跑 |
| ⑤ 发布 | 约两个月一个小版本；距发布约 3～4 周 cut 分支 |
| ⑥ 用户升级不坏 | Python API 有弃用周期；Schema 查 BC / FC |
| ⑦ 使用者跟随 | 驱动、CUDA、PyTorch、扩展一起升，从驱动倒推 |

<aside class="notes" markdown="1">
原文 /pytorch-engineering-system.html。五种 oracle：参考实现、数学恒等式、跨后端一致、跨模式一致、元数据一致。新算子至少要有前两种之一，否则跨后端一致只能证明两个实现错得一样。
flaky 测试由机器人禁用、定期重跑、通过后恢复，不是让作者重跑到过。
</aside>

<!-- v -->

### OpInfo：算子清单 × 测试模板

**一个算子 540 种组合，约 700 个条目就是 37.8 万**

![op_db 的三行与三个测试模板相乘：绿格生成测试，红格被 skips 跳过，白格不展开](/img/in-post/pytorch-engineering-system-opinfo-grid.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-engineering-system.html 第一章第 2 节、第三章第 2 节。5 × 2 × 6 × 3 × 3 = 540。给一个算子加测试，就是往 op_db 里加一个 OpInfo，所有模板自动覆盖它。
</aside>

<!-- v -->

### `gradcheck`：用差分独立算一遍导数

![gradcheck 在 f(x) = x²、x = 3 处算出的数值导数与解析导数](/img/in-post/pytorch-engineering-system-gradcheck-values.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-engineering-system.html 第三章第 4 节。数值导数用中心差分，和 backward 给出的解析导数逐元素比较；必须用 float64，float32 的舍入误差会盖过差分。
</aside>

<!-- v -->

### Schema 加参数：放末尾、带默认值

![末尾加一个带默认值的参数之后，新旧版本互相加载的六种情况](/img/in-post/pytorch-engineering-system-bc-fc-cells.svg){: style="max-height: 360px"}

<aside class="notes" markdown="1">
原文 /pytorch-engineering-system.html 第七章第 3 节。BC 是新版本能读旧产物，FC 是旧版本能读新产物。在末尾加带默认值的参数是最安全的改法。
</aside>

<!-- v -->

### C++ 扩展：默认每个版本重编，稳定 ABI 例外

![普通写法的 .so 直接引用 C++ 符号，稳定 ABI 写法的 .so 只引用 C 函数](/img/in-post/pytorch-engineering-system-stable-abi-symbols.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
原文 /pytorch-engineering-system.html 第七章第 4 节。at::Tensor 这些 C++ 接口没有兼容承诺，每个小版本都可能改。torch/csrc/stable/ 用一层 C 接口隔开，承诺发布后至少两年不改，可以编一次、跨版本加载。代价：没有 TensorIterator，要先 contiguous() 再循环。
</aside>

<!-- v -->

### 性能阈值由噪声推出来

**噪声 ±3% 时，阈值不能低于 1.06**

![噪声 ±3% 时，慢 2% 与慢 20% 的测量范围（示意）](/img/in-post/pytorch-engineering-system-noise-threshold.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-engineering-system.html 第四章第 3 节，示意。基线偏低 3%、新结果偏高 3%，什么都没改比值也有 1.03 / 0.97 = 1.06。阈值定在 1.15 时，慢 2% 自动拦不住，要看多天的曲线；慢 20% 跑一次就能发现。
</aside>

---

## 五条贯穿线

| 线 | 落点 |
|---|---|
| **元数据决定访存** | view 改 stride → TensorIterator 按 stride 遍历 → Guard 检查的也是元数据 |
| **Autograd 是一个 Key** | 一次 `add` 查两次表；自定义算子自己填这一格；AOTAutograd 把反向提前做成一个节点 |
| **算子的固定成本** | 每算子几微秒到几十微秒 → 融合、增大 batch；小消息的通信同理 |
| **每参数 16 字节** | 7B 112 GB → DDP 16P、FSDP2 16P/N；混合精度不改这个数，省的是激活值 |
| **契约与实现分离** | Schema 不变，换后端、换设备、换编译器；OpInfo 与 BC / FC 检查守住它 |

<aside class="notes" markdown="1">
原文 /deep-dive-into-pytorch-series-recap-and-self-test.html「贯穿全系列的几条线」。
</aside>

---

## 常见误区（一）

- 「PyTorch 是一个 Python 库」：Python 只是表达层，下面是 C++ 运行时和设备执行
- 「`del x` 后显存就释放了」：小 view 还持有整个 Storage；`reserved` 不降是缓存
- 「把 `loss` 存进 list 只是保存一个数」：`backward()` 之前它持有整张图
- 「`model.eval()` 关闭了梯度」：它只改 `training` 标志
- 「权重加载成功，训练就恢复了」：漏掉优化器不报错，参数已经偏了
{: .fragments}

---

## 常见误区（二）

- 「Dispatcher 是按 device 的 if/else」：一次调用可以查多次表，Autograd、autocast 也是 Key
- 「`torch.compile` 把 Python 翻译成 CUDA」：只捕获可分析的 Tensor 计算，其余变成 Guard 或断图
- 「GPU 利用率低就优化 Kernel」：先看在等 CPU、等同步还是等数据
- 「FSDP 省显存也省通信」：省的是显存；通信按字节在常见配置下与 DDP 相同
- 「加卡就该线性加速」：总 batch 不变时，计算变短，通信几乎不变
{: .fragments}

---

## 十四个出口（一）

| 篇 | 一个公式 / 一个数 |
|---|---|
| 01 | 七步，两次查表；前五步决定由谁来算 |
| 02 | $$\text{offset} = \text{storage\_offset} + \sum i_k\,\text{stride}_k$$；expand 的 stride = 0 |
| 03 | 每步只算 $$v^\top J$$；`.grad` 累加；`gradcheck` 用 float64 |
| 04 | 三张登记表：子模块、Parameter、Buffer；`eval()` 不关梯度 |
| 05 | 在途 batch ≤ `num_workers × prefetch_factor`；续读记 `epoch_rng` 与 `consumed` |
| 06 | 16 B / 参数；模型按名字对齐，优化器按位置对齐 |
| 07 | KeySet = 输入 OR + TLS include − exclude；取最高位 |

---

## 十四个出口（二）

| 篇 | 一个公式 / 一个数 |
|---|---|
| 08 | block 数 = (n + 255) / 256；stride 2 带宽利用 50% |
| 09 | 13 个最小算子；退回 CPU 的 `x + y` 拷 4 次 |
| 10 | Dynamo → AOTAutograd → Inductor；缓存条目上限 8；导出不重编译 |
| 11 | 下界 = max(数据量 / 带宽，运算量 / 算力)；A100 的 ridge：BF16 ≈ 156 |
| 12 | ring all_reduce $$2n$$；DDP $$16P$$，FSDP2 $$16P/N$$ |
| 13 | TP 每层 4 次 all_reduce；PP 气泡 $$(K-1)/(M+K-1)$$ |
| 14 | 540 × 700 ≈ 37.8 万个组合；噪声 ±3% 时阈值 > 1.06 |

---

## 下一步

- **往下**：《GPU Kernel 工程》把《扩展 PyTorch（上）》的 CUDA 阶段展开成一个系列；《ML 编译器》展开《编译执行与图优化》的 Inductor
- **往上**：《大规模训练》讲《分布式 PyTorch（上）（下）》的切法在几千卡上怎么用；《通信与互连》讲 NCCL 之下
- **算法侧**：《算法工程师的工具箱》的《PyTorch 使用层》《训练的显存账》两篇是本系列的使用层摘要
- 原文总纲：`/deep-dive-into-pytorch.html`；通关自测在系列总结
