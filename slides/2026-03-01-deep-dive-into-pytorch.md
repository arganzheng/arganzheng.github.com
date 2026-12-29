---
layout: slides
title: "PyTorch 深度实践：从 Tensor 到深度学习运行时"
subtitle: "系列精华 · 十一篇正文每篇一页，按 ↓ 看机制图与数字"
permalink: /slides/deep-dive-into-pytorch.html
series: deep-dive-into-pytorch
date: 2026-03-01 23:30:00 +0800
author: arganzheng
description: "《PyTorch 深度实践》系列的分享用幻灯片：三层运行时链路、Tensor 的 Storage / stride、Autograd 的反向图、nn.Module 的注册机制、Dispatcher 的填表与查表、自定义算子的四个阶段、torch.compile 的三段、性能瓶颈的五类、DDP / FSDP 的通信量、PyTorch 的工程体系。"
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

## 十一篇怎么连起来：一次训练 step 经过的部件

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 190}}}%%
flowchart LR
    M["<b>04 nn.Module</b><br/><b>05 训练系统</b>"] --> OP["<b>一次算子调用</b><br/>输入是 02 Tensor"] --> D["<b>06 Dispatcher</b><br/>查 kernel 表"] --> A["<b>03 Autograd</b><br/>记录 grad_fn"] --> K["<b>07 后端 kernel</b><br/>CPU / CUDA"]
    C["<b>08 torch.compile</b><br/>把这一段整体编译"] -.-> OP
    R["<b>10 分布式</b><br/>每个进程跑一份"] -.-> M
```

横切的三篇：**01** 把这张图展开成三张地图 · **09** 测量这条路径上的时间和显存 · **11** 让一次改动安全到达用户

---

## 01 · 整体介绍：`torch.add(x, y)` 经过了哪几层

**Autograd 只是 Operator Table 上优先级更高的一个 Key**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    L1["① 编程接口<br/>Tensor · Autograd 接口 · nn.Module<br/>Optimizer · DataLoader"] --> L2["② 图表示与编译<br/>Dynamo · FX · AOTAutograd · Inductor"] --> L3["③ 算子与分发运行时<br/>Schema · Dispatcher · ATen"] --> L4["④ 设备与通信<br/>内存分配 · Stream · 进程组"] --> L5["⑤ 计算内核<br/>CUDA kernel · cuBLAS · cuDNN"]
```

<aside class="notes" markdown="1">
原文 /pytorch-overall-introduction.html。PyTorch 2.0 于 2023 年 3 月 15 日发布。
结论原文：五个职责层、一条动态调用路径、四层源码；**Autograd 只是 Operator Table 上优先级更高的一个 Key**。
各篇关键词：01 三层运行时链路；02 Storage / shape / stride；03 反向图；04 三张登记表；05 训练循环与 checkpoint；06 一切能力建立在算子系统上；07 自定义算子；08 torch.compile；09 profiler / Roofline；10 DDP / FSDP / 并行；11 一次改动怎么到达用户。
</aside>

<!-- v -->

## 要点

**三层分工：Python 表达、C++ 运行、CUDA 执行**

| 要点 | 细节 |
|---|---|
| Python 只是表达和控制层 | C++ 是运行时和抽象；CUDA 是设备执行——「PyTorch 是一个 Python 库」是第一个误区 |
| 源码四层 `torch/` → `torch/csrc/` → `aten/src/ATen/` → `c10/`，依赖只能向下 | |

---

## 02 · Tensor 与内存布局：view 只改元数据

**view 只改元数据，`contiguous` / `.to()` / `clone` 才复制**

![x 与 y = x.t() 共享同一份 storage：x 的 stride (3, 1) 按逻辑顺序访问连续；y 的 stride (1, 3) 访问跳着走](/img/in-post/pytorch-tensor-transpose-shared-storage.svg){: style="max-height: 360px"}

<aside class="notes" markdown="1">
原文 /pytorch-tensor-and-memory-layout.html。[2,3,4] 连续 strides (12, 4, 1)；fp16 最大 65504、bf16 尾数 7 位。
结论原文：Tensor = 数据 + 形状 + 布局 + 类型 + 设备 + 生命周期；$$\text{offset} = \text{storage\_offset} + \sum_k i_k \cdot \text{stride}_k$$；**view 只改元数据，`contiguous` / `.to()` / `clone` 才复制**。
</aside>

<!-- v -->

### 三维 stride 与 expand 的 stride = 0

![x：shape=(2, 3, 4)、stride=(12, 4, 1)：i 选平面（+12）、j 选行（+4）、k 选列（+1），底层存储仍是 0..23 一条直线](/img/in-post/pytorch-tensor-stride-3d.svg){: style="max-height: 250px"}

![y.expand(2, 3)：右对齐补成 (1, 3)，造一个 shape=(2, 3)、stride=(0, 1) 的视图，两行都指向 y 的三个元素，不复制](/img/in-post/pytorch-tensor-expand-stride-zero.svg){: style="max-height: 220px"}

<!-- v -->

### 三个误区

- **`reshape` 总是零拷贝**——不连续时先 `contiguous()` 复制再 view；返回值是否共享内存不确定
- **`del x` 后显存就释放了**——小 view 仍持有同一 Storage；释放的块只回缓存分配器，`reserved` 不降是缓存不是泄漏
- **`allocated` 与 `reserved` 是一个东西**——前者是 Tensor 实际占用，后者是分配器向 CUDA 要来的；差值是碎片与缓存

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
原文 /pytorch-autograd-and-dynamic-computation-graph.html。「把 loss 存进 list 只是保存一个数」——backward 之前，loss 通过 grad_fn 持有整张图与所有激活，没有 backward 的验证循环会一直占着；用 .item() 或 .detach()。
结论原文：前向就地建图，每个 `Node.apply` 算一次 **VJP**（不物化 Jacobian），梯度 `+=` 到叶子的 `.grad`；**`backward()` 之前，保存一个输出等于保存整张图**。
</aside>

<!-- v -->

## 要点

**VJP 只算 $$v^\top J$$——不物化 Jacobian**

| 要点 | 细节 |
|---|---|
| `[B, 4096]` 的一层若物化 Jacobian 每样本 $$4096^2$$ 个数 | VJP 只算 $$v^\top J$$ |
| `.grad` 是累加，所以要 `zero_grad()` | version counter 抓 in-place；`gradcheck` 必须 float64 |

<!-- v -->

### 一次 backward：依赖计数、not_ready_ 与 InputBuffer

![一次 backward 中的反向图节点、依赖计数、就绪队列与梯度缓冲区](/img/in-post/pytorch-autograd-and-dynamic-computation-graph-graphtask-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /pytorch-autograd-and-dynamic-computation-graph.html 五.1，原文里这张图可以逐步播放。x = 2.0、y = x * x、loss = y + 1：`compute_dependencies` 按边数计数，MulBackward0: 1、AccumulateGrad: 2（两条边指向同一个 AccumulateGrad）；根节点 AddBackward0 连同 buffer[0] = 1 直接进 `heap_`。MulBackward0 执行完先 `release_variables()` 清空 `self_`、`other_`，再交出两路 2：第 0 路的 InputBuffer 留在 `not_ready_`，第 1 路加进同一个 buffer[0] 得 4 才进 `heap_`；AccumulateGrad 执行后 x.grad = 4.0。
</aside>

<!-- v -->

### 自定义 Function：apply 立即执行，引擎回调 backward

![自定义 Function 的时间线：forward 由 apply 立即执行，backward 由引擎回调，ctx 在两者之间传状态](/img/in-post/pytorch-autograd-custom-function-timeline.svg){: style="max-height: 380px"}

---

## 04 · nn.Module：三张登记表，一个递归

**`parameters()`、`.to()`、`train()`、`state_dict()` 都是沿 `_modules` 走遍整棵树**

![Net 实例在内存里：每个 Module 实例的 __dict__ 里有 _modules、_parameters、_buffers 三张表](/img/in-post/pytorch-module-instance-tables.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-nn-module-registration-traversal-and-call.html。`__setattr__` 按值的类型登记 Parameter / Module / Buffer；**list 不是 Module**，用 `ModuleList`。名字 = 路径上 `_modules` 的键用点号连起来。
`model.eval()` 只改 `training` 标志，**不关梯度**——评估要 `eval()` + `inference_mode()` 一起用。`state_dict()` 返回引用；hook 在 `__call__` 里，直接调 `forward` 会跳过。
</aside>

<!-- v -->

### `.to()` / `.half()`：Parameter 对象不换，Buffer 换成新 Tensor

![net.double() 之后：_parameters 里的 Parameter 对象不变、只换数据，optimizer 的引用仍有效；_buffers 里的表项指向新 Tensor](/img/in-post/pytorch-module-apply-before-after.svg){: style="max-height: 400px"}

<!-- v -->

### hook 在 `__call__` 里：嵌套调用逐层检查，直接调 `forward` 就跳过

![net(x) 里嵌套的模块调用与 hook 日志：blocks[0] 的 pre-hook、fc 的 forward hook、blocks[0] 的 forward hook 依次记下；直接调 blk.forward 只剩 fc 那一条](/img/in-post/pytorch-nn-module-registration-traversal-and-call-hook-stack-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /pytorch-nn-module-registration-traversal-and-call.html 六.2，原文里这张图可以逐步播放。x 形状 (16, 4)；hook 登记在 blocks[0]（pre 与 post）和 blocks[0].fc（post）上。Net、embed、bn、blocks[1]、drop、head 没有 hook，走快速路径直接 forward；log 依次是 ('pre ', 'Block', (16, 8))、('post', 'Linear', (16, 8))、('post', 'Block', (16, 8))。直接调 blk.forward(net.embed(x)) 时栈上没有 blocks[0] 的 _call_impl，只剩 ('post', 'Linear', (16, 8))。全局 hook 先于实例 hook 执行。源码 torch/nn/modules/module.py `_call_impl`（v2.16.0）。
</aside>

---

## 05 · 训练系统：模型和优化器指向同一批 Parameter

**Adam 每参数 16 字节——7B = 112 GB 放不下的根源**

![FP32 + Adam(W) 下每个参数的 16 字节：param、grad 各 4 B 由 Module 持有，exp_avg、exp_avg_sq 各 4 B 由 Optimizer 持有](/img/in-post/pytorch-module-16-bytes-per-parameter.svg){: style="max-height: 340px"}

<aside class="notes" markdown="1">
原文 /pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html。`backward()` 写 `.grad`，`step()` 读 `.grad` 原地改参数；`state` 第一次 `step()` 才创建。冻结参数后 BatchNorm 的 Buffer 仍在更新，要 `.eval()`。
GradScaler 初始 65536、溢出 ÷2、连续 2000 步 ×2；prefetch_factor 默认 2；DataLoader worker 是进程。恢复训练只加载模型不报错，但优化器统计量从 0 开始，轨迹变了。
</aside>

<!-- v -->

### 一次训练迭代穿过的对象

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 150}}}%%
flowchart LR
    DL["DataLoader<br/>供给 batch"] --> F["model(inputs)<br/>得到 loss"] --> B["backward()<br/>写 .grad"] --> O["Optimizer"]
    MT["Module 树<br/>三张登记表"] -->|"读参数"| F
    O -->|"step() 更新"| MT
    MT --> SD["state_dict"] --> CK["checkpoint"]
    O --> CK
```

<!-- v -->

### DataLoader：按派发顺序交出，取走一个才补派一个

![两个 worker 时的派发、乱序到达、按序交出与补派：b1 先到暂存在 _task_info，b0 到了才按序交出并补派 b4](/img/in-post/pytorch-training-system-optimizer-dataloader-and-checkpoint-worker-queue-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html 三.3，原文里这张图可以逐步播放。Toy(10)、batch_size=2、num_workers=2、prefetch_factor=2：5 个 batch，_reset 先派 2 × 2 = 4 个（b0、b2 给 w0，b1、b3 给 w1）。假设 w1 先交回 b1：1 ≠ rcvd_idx 0，暂存进 _task_info[1]；b0 到了才交出，_process_data 先补派 b4 给 w0 再返回；下一次 next 直接从 _task_info 取 b1。rcvd_idx 走到 5 = send_idx 时抛 StopIteration。源码 torch/utils/data/dataloader.py `_next_data`、`_try_put_index`（v2.16.0）。
</aside>

---

## 06 · Dispatcher：开发态填表、运行态查表

**一次 `add` 两次经过 Dispatcher：功能 Key 做完事再次分发**

![一次 add 调用两次经过 Dispatcher：先命中 AutogradCUDA 包装，去掉 Autograd 后再分发到 CUDA kernel](/img/in-post/pytorch-dispatcher-add-two-dispatches.svg){: style="max-height: 380px"}

<aside class="notes" markdown="1">
原文 /pytorch-dispatcher-and-operator-system.html。DispatchKeySet = 各输入 OR + TLS include − exclude，取最高优先级。
</aside>

<!-- v -->

### z = x + y：三步位运算、两次查表、再次分发

![z = x + y 的 DispatchKeySet 三步位运算、两次查表与再次分发，最后对比 inference_mode](/img/in-post/pytorch-dispatcher-and-operator-system-add-dispatch-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /pytorch-dispatcher-and-operator-system.html 七.2–4，原文里这张图可以逐步播放。x、y 是 CUDA Tensor，KeySet 都是第 47、36、34、16、1 位（AutocastCUDA、Autograd、ADInplaceOrView、Dense、CUDABit）。① OR 不变；② 加 TLS included（34、26）减 excluded（47）；③ 与 add 的非 fallthrough 掩码做 AND，剩 36、16、1 = {AutogradCUDA, CUDA}。第一次查表：功能下标 36 − 16 + 1 = 21，offset 96，后端下标 1，dispatchTable_[97] = AutogradCUDA。包装建 AddBackward0，用 ks & after_autograd_keyset 去掉第 36 位，剩 {CUDA}；第二次查表：功能下标 1，offset 1，[2] = CUDA。inference_mode 下 excluded 多了 Autograd 一族，③ 直接是 {CUDA}，不进包装。dispatchTable_ 共 137 格。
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
原文 /pytorch-dispatcher-and-operator-system.html。实现函数的五种写法；Autograd 只是优先级更高的一个 Key（呼应《PyTorch 整体介绍》）。
</aside>

<!-- v -->

### Operator Table 在内存里：哈希表找算子，定长数组找 Key

![Operator Table 的物理结构：Dispatcher 里一张按算子名查的哈希表，每个 OperatorEntry 里一个按 DispatchKey 下标的定长数组](/img/in-post/pytorch-dispatcher-operator-table-layout.svg){: style="max-height: 500px"}

<aside class="notes" markdown="1">
原文 /pytorch-dispatcher-and-operator-system.html 第三章。按算子名查哈希表只在 at::add 第一次调用时做一次，句柄缓存；之后每次调用只读 dispatchTable_[最高优先级 Key 的下标]。ADInplaceOrView 在 add 上是 fallthrough，合并 KeySet 时被掩码去掉。功能 Key（functionality key）的实现做完自己的事再分发，后端 Key（backend key）的实现计算数值。一行是一个重载：add.Tensor、add.Scalar、add.out 各占一行；torch.ops.aten.add 是 OpOverloadPacket，调用时按顺序套各重载的 Schema，.default 指重载名为空的那一行。别名 Key 不占列，注册时展开：CompositeExplicitAutograd 到所有后端 Key（backend_dispatch_keyset），CompositeImplicitAutograd 再加 Autograd Key（math_dispatch_keyset）；自己注册的格不被覆盖，例如 _fused_rms_norm 的 CUDA 格是专用 Kernel，CPU 与 AutogradCPU 格是 rms_norm_composite。
</aside>

<!-- v -->

## 要点

**多维可多次分发——不是按 device 的 if/else**

| 要点 | 细节 |
|---|---|
| 开 autocast 调 `mm`（有 autocast 实现）：AutocastCUDA → AutogradCUDA → CUDA，autocast 先 cast，autograd 记图，最后 kernel | 「Dispatcher 是按 device 的 if/else」是误区 |

<!-- v -->

### 新硬件：填 PrivateUse1 一列，缺的退回 CPU

**设备扩展只写 13 个管内存的算子，其余先靠 `cpu_fallback`**

![加载 torch_openreg 之后各登记表里 PrivateUse1 那一格：c10 的 Guard 与分配器数组、钩子与设备名，Dispatcher 里各算子的 PrivateUse1 槽位与 backendFallbackKernels_](/img/in-post/pytorch-dispatcher-privateuse1-registries.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
原文 /pytorch-dispatcher-and-operator-system.html 第十章。ROCm 借用 CUDA 的 Key，XPU 是树内 Key，源码里没有的卡共用预留的 PrivateUse1（16 个后端位里的第 12 号）。设备扩展经 entry point 组 torch.backends 在 import torch 时自动加载，登记 Guard、Allocator、钩子，给 empty、view、as_strided、_copy_from 等 13 个最小算子注册 kernel。其余算子的 PrivateUse1 槽位依次取直接注册、Composite 实现、backend fallback。cpu_fallback 把参数拷到 CPU、跑 CPU kernel、再拷回：x + y 先走自动生成的默认实现，到 add.out 才回退，多三次设备到主机、一次主机到设备的拷贝；视图算子不能回退。torch.compile 还要登记 Dynamo 的 DeviceInterface 和 Inductor 的 register_backend_for_device。参考实现：PyTorch v2.16.0 源码树里的 OpenReg。
</aside>

---

## 07 · C++ 扩展与自定义算子：三步、两种接入、四个阶段

**三步接入；实现层管 device、dtype、stride、生命周期**

| 阶段 | 做什么 | 要处理的 |
|---|---|---|
| 一 · Python 实现 | 先用 torch 算子拼出正确答案 | 作为 oracle |
| 二 · C++ CPU | `AT_DISPATCH` 展开 dtype、`TensorIterator` 或 `contiguous()` | dtype、stride、空 Tensor |
| 三 · CUDA | `blocks = (n + 255) / 256`；`CUDAGuard` 切设备 | 合并访存：warp 32 线程按 32 B 扇区取数 |
| 四 · Autograd 与 Meta | `autograd.Function` 或 `register_autograd`；`register_fake` 给 compile | `gradcheck` 用 float64 |

<aside class="notes" markdown="1">
原文 /extending-pytorch-cpp-extensions-and-custom-operators.html。「自定义 Kernel 处理连续 float32 就够了」——dtype、device、stride、空 Tensor、生命周期、backward 都要处理。
结论原文：定义 / 注册 / 实现三步；`torch.library` 或 `TORCH_LIBRARY` 接入；Python → C++ CPU → CUDA → Autograd 与 Meta 四阶段；实现层必须处理 **device、dtype、stride、生命周期**四件事。
补充要点：stride 2 访问带宽利用 50%，最坏多搬 8 倍；ABI：官方包固定按 cxx11 ABI 编译，扩展别把 `_GLIBCXX_USE_CXX11_ABI` 设成 0，否则符号找不到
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

---

## 08 · 编译执行：`torch.compile` 到底做了什么

**Dynamo 捕获 → AOTAutograd 变换 → Inductor 生成**，共享 FX Graph；运行时 **Guard** 定复用，捕获不了就 graph break 退 Eager。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 170}}}%%
flowchart LR
    CALL["调用"] --> GD{"Guard 成立?"} -->|是| RUN["执行产物"]
    GD -->|都不成立| TRIG["触发编译"] --> DY["编译器链（下图）<br/>磁盘缓存在链内部查"]
    DY -->|"写入新条目"| RUN
```

<!-- v -->

### 编译器：触发时跑一次

**Dynamo 定边界 → AOTAutograd 展开反向 → Inductor 融合出 Triton/C++，共享 FX Graph**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 150}}}%%
flowchart LR
    DY["Dynamo 捕获<br/>Graph Break 定边界"] --> FX1[("FX Graph<br/>torch 级")]
    FX1 --> AOT["AOTAutograd<br/>反向展开 · 分解"] --> FX2[("FX × 2<br/>ATen 级")]
    FX2 --> IND["Inductor<br/>融合 · 内存规划"] --> CODE["Triton / C++"]
```

<aside class="notes" markdown="1">
原文 /pytorch-compilation-and-graph-optimization.html。backend="eager" / "aot_eager" / "inductor" 三档定位问题在哪一段。AOT 是 Ahead-Of-Time：反向图在编译时提前得到。编译产物分两层：外层是改写后的 Python 字节码，仍由 CPython 执行；它调用 call()，call() 启动的 Kernel 才是机器码。FX Graph × 2 指前向图和反向图，都是 ATen 级 FX Graph。add + relu 的 Kernel 融合发生在 Inductor 的 Scheduler，改的是 Inductor IR，不是 FX Graph。Guard 和改写后的字节码成对存成一条 CacheEntry，挂在原 code object 上；f.__code__ 不变，每次调用时钩子检查 Guard，命中就用新 code object 另建一帧执行。前向图多返回的保存值由 ctx.save_for_backward 存进这次调用的 CompiledFunctionBackward 节点；反向图默认到第一次 backward() 才交给 Inductor 编译。Inductor 每张图生成一个 Python 文件，Kernel 源码以字符串写在里面；CUDA 默认生成 Triton，CPU 默认生成 C++，都可以用配置项换。
</aside>

<!-- v -->

### 融合改的是数据：3 个 buffer 变成 1 次分配

![融合前后的 IR 节点与 buffer，以及融合 Kernel 怎样按下标读写](/img/in-post/pytorch-compilation-and-graph-optimization-fusion-buffers.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
add 和 relu 都是按下标算一个元素的函数，复合成一个循环体 max(buf0[i] + bias[i % 64], 0)，add 的输出只在寄存器里。mm 的输出只被融合节点读，且每个下标先读后写同一位置，所以直接写回 mm 的那块内存：三个 buffer 变成一次分配。bias 只有 64 个元素，下标 i 读 bias[i % 64]。
</aside>

<!-- v -->

### 融合 Kernel 不查 Operator Table：入口比一次 Guard

![按设备选实现：Eager 查 Operator Table，编译后比 Guard 选缓存条目](/img/in-post/pytorch-compilation-and-graph-optimization-dispatch-vs-guard.svg){: style="max-height: 540px"}

<aside class="notes" markdown="1">
融合 Kernel 没有 Schema，Operator Table 里没有它的行。按 device、dtype 选实现在编译时做完：Inductor 按 Tensor 的 device 选 Triton 或 C++。运行时 Guard 在入口比较每个 Tensor 的 DispatchKeySet、dtype、device 编号、requires_grad、shape；换成 CPU Tensor 则 Guard 不通过，重新编译出 CPU 版，作为第二个缓存条目。extern_kernels.mm 就是 torch.mm，仍走一次 Dispatcher；没有 lowering 的算子（如 aten.histc）也照常走。自定义算子没有分解、没有 lowering 时变成 FallbackKernel（ExternKernel 的子类），Scheduler 不让它和前后融合。外部的图改写经 torch._inductor.config 的钩子插入：pre_grad_custom_pass 在 AOTAutograd 之前（有 uuid 时只在缓存没命中才跑），post_grad_custom_pre_pass / post_grad_custom_post_pass 在之后、lowering 之前；post-grad 的 pass 要实现 CustomGraphPass.uuid()，它进 FX Graph 缓存的 key（vLLM 的 PostGradPassManager 就挂在 post_grad_custom_post_pass 上）。
</aside>

<!-- v -->

### Dynamo 逐条符号求值字节码：`128 > 64` 在编译期折叠成 True

![Dynamo 逐条符号求值 f 的字节码：模拟栈、FX 节点与 Guard](/img/in-post/pytorch-compilation-and-graph-optimization-bytecode-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /pytorch-compilation-and-graph-optimization.html 三.2，原文里这张图可以逐步播放。x [128, 32]、weight [32, 64]、bias [64]，字节码按 CPython 3.12（省略 RESUME 和 NULL）共 18 条。栈上放 T(·)（持有 FakeTensor 的 VariableTracker），Tensor 操作追加 FX 节点；x.shape → Size(128, 32) → [0] 得 128 → 与 64 比较得 True，都在栈上折叠，并记 Guard x 的 size == [128, 32]；POP_JUMP_IF_FALSE 方向已定，tanh 分支 5 条不追踪；torch.relu 记身份 Guard。FX Graph 共 7 个节点：3 个 placeholder、matmul、add、relu、output。
</aside>

<!-- v -->

### 缓存条目链表：从表头逐条查 Guard，新条目和命中的条目都放表头

![f 的五次调用里缓存条目链表与 Guard 的逐条检查](/img/in-post/pytorch-compilation-and-graph-optimization-cache-entry-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /pytorch-compilation-and-graph-optimization.html 七.5，原文里这张图可以逐步播放。PyTorch v2.16.0 默认 LRU（extra_state.cpp：新条目 emplace_front，命中 move_to_front）。[128, 32] 冷编译出 A（0/0，size[0] == 128）→ [A]；再来 [128, 32] 命中 A；[256, 32] 查 A 失败，自动动态编译出 B（0/1，s0 > 64）→ [B, A]；[32, 32] 先查 B 再查 A 都失败，编译出 tanh 版 C（0/2，s0 ≤ 64）→ [C, B, A]；再来 [128, 32] 查 C 失败、查 B 通过，B 移回表头 → [B, C, A]。A 排在表尾，不会再被命中。上限 recompile_limit = 8。
</aside>

<!-- v -->

## 要点

**热路径：3 个算子分发 → 1 个、3 launch → 2**

| 要点 | 细节 |
|---|---|
| 热路径：3 个算子分发 → 只剩 mm 一个、3 次 launch → 2 次 | Guard `size[0] == 128` → `s0 > 64`；缓存条目上限 8 |

<!-- v -->


### 常见误区

- 「换 batch size 变慢是编译器 bug」——默认只慢一次：重编译把这一维改成符号；每次都慢是 `dynamic=False` 或被特化
- 「编译后完全不经过 Dispatcher」——融合 Kernel 不经过；`extern_kernels.mm` 和没有 lowering 的算子照常分发
- 「`if x.sum() > 0` 把函数切成前后两张图」——是 `if` 之前一张、两个分支各一张；分支的图第一次走到才编译

<!-- v -->

### Inductor 的内存规划：三个逻辑值共用一次分配

![call() 里 buffer 的生命周期：三个逻辑值共用一次分配](/img/in-post/pytorch-compilation-and-graph-optimization-buffer-lifetime.svg){: style="max-height: 380px"}

---

## 09 · 性能优化：CPU 与 GPU 是两条异步时间线

**CPU 提交与 GPU 执行是两条异步时间线；优化是把瓶颈从一类推到另一类**

![CPU 提交与 GPU 执行的两条时间线](/img/in-post/pytorch-performance-optimization-and-debugging-cpu-gpu-queue.svg){: style="max-height: 360px"}

<aside class="notes" markdown="1">
原文 /pytorch-performance-optimization-and-debugging.html。五类瓶颈：launch / Python / sync-bound（CPU 侧）、memory / compute-bound（GPU 侧）。
</aside>

<!-- v -->

### 按 GPU 泳道形态定瓶颈类别

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 160}}}%%
flowchart LR
    tl["profiler 时间线"] --> q1{"GPU 泳道？"}
    q1 -->|"稀疏，大段空闲"| q2{"CPU 在忙什么？"}
    q1 -->|"与 CPU 交替空洞"| sync["Sync-bound<br/>.item() 过多"]
    q1 -->|"密集"| q3{"时间被谁占？"}
    q2 -->|"launch 占大头"| launch["Launch-bound<br/>增大 batch"]
    q2 -->|"框架逻辑"| py["Python-bound<br/>向量化"]
    q3 -->|"逐元素"| mem["Memory-bound<br/>融合 / bf16"]
    q3 -->|"mm / conv"| comp["Compute-bound<br/>Tensor Core"]
    classDef cpu fill:#fde9d9,stroke:#c0392b
    classDef gpu fill:#e8f5e9,stroke:#1e8449
    classDef mid fill:#fff4d6,stroke:#b9770e
    class launch,py cpu
    class mem,comp gpu
    class sync mid
```

<aside class="notes" markdown="1">
原文 /pytorch-performance-optimization-and-debugging.html。CPU 每算子固定成本 10–30 µs；T ≥ max(字节/带宽, FLOPs/算力)；A100 ridge FP32 ≈ 10、BF16 ≈ 156 FLOP/Byte。开了 torch.compile，GPU 泳道里是 Inductor 的 Kernel：triton_poi_ 逐元素、triton_red_ 规约、triton_per_ 短规约整行一次装下、triton_tem_ 模板矩阵乘；fused_ 后面是分解前的 ATen 算子名，按字母序。
</aside>

<!-- v -->

### 案例：五步 166 → 2207 samples/s（13 倍）

![案例五步的 step 时间（柱）与峰值显存（折线）：基线 48.2 ms / 3.1 GB → batch=64 118 ms / 19.6 GB → bf16 → torch.compile → SDPA 29 ms / 8.4 GB](/img/in-post/pytorch-performance-optimization-and-debugging-case-steps.svg){: style="max-height: 380px"}

<!-- v -->


### 常见误区

- 「低精度总能加速」——launch-bound 下 Kernel 数不变，autocast 还插入 cast Kernel；**先解决 CPU 侧问题，再上 bf16**

<!-- v -->

### Roofline：A100

![A100 Roofline：横轴算术强度，纵轴可达算力，斜线是 HBM 2.0 TB/s，两条水平线分别是 FP32 19.5 TFLOPS 与 BF16 312 TFLOPS；逐元素算子在斜线上，GEMM 在平台上](/img/in-post/pytorch-performance-optimization-and-debugging-roofline.svg){: style="max-height: 400px"}

<aside class="notes" markdown="1">
补充要点：融合把两个 N 元输入的 5N 访存变 3N，bias 广播时 4N 变 2N；ridge FP32 ≈ 10、BF16 ≈ 156 FLOP/Byte
</aside>

<!-- v -->

### record_stream：块等 compute_stream 的 Event 才回 pool

![copy_stream 上 3 个 batch 的显存块：wait_stream、record_stream、Event 回收，以及漏写 record_stream 时被提前复用](/img/in-post/pytorch-performance-optimization-and-debugging-record-stream-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /pytorch-performance-optimization-and-debugging.html 七.5，原文里这张图可以逐步播放。3 个 batch 各 4 MiB，落在 copy_stream 的同一个 20 MiB Segment：X0 [0,4)、X1 [4,8)、X2 [8,12)。record_stream 只把 compute 记进 stream_uses；free(X0) 时在 compute_stream 上 record E0，memory_allocated 先减 4 MiB，块不回 pool；分配 b2 时 E0 未完成，切新块 X2；之后的 malloc 查到 E0、E1 完成，X0、X1 合并成 [0,8)。漏写 record_stream：X0 立即回 pool，b2 的 best-fit 拿到 X0，H2D b2 覆盖 model(b0) 正在读的数据。源码 PyTorch v2.16.0 CUDACachingAllocator.cpp free / recordStream / insert_events / process_events。
</aside>

<!-- v -->

### Caching Allocator：切分、合并与碎片

![20 MiB Segment 依次切出 A4、B3、C5、D3、E2，E 释放合并，G2 再切，B、D 释放后剩三块不相邻的 3 MiB，请求 5 MiB 失败；expandable segments 在尾部映射 20 MiB](/img/in-post/pytorch-performance-optimization-and-debugging-allocator-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /pytorch-performance-optimization-and-debugging.html 八.4，原文里这张图可以逐步播放。请求 4 MiB：> 1 MiB 走大池，< 10 MiB 时 cudaMalloc 20 MiB；best-fit 取够大的最小块，大池剩余 > 1 MiB 才切（expandable 下 ≥ 512 B）；释放时与相邻空闲块合并。终态 allocated 11、reserved 20、三块空闲各 3 MiB，请求 5 MiB 只能再 cudaMalloc 20 MiB（reserved 40、allocated 16），驱动不够就 OOM。expandable：尾部 3 MiB 后映射 20 MiB 合并成 23，从偏移 17 切出 5 MiB，空闲 24 MiB。源码 PyTorch v2.16.0 CUDACachingAllocator.cpp should_split / get_allocation_size / get_free_block / free_block / map_block。
</aside>

---

## 10 · 分布式：五类状态各做一个决定

**五类状态各选复制还是分片——ring all_reduce 每 rank 收发 → 2n**

| 策略 | 计算 | 每 rank 静态显存 | 每步通信 | 范围 |
|---|---|---|---|---|
| DDP | 不切 | $$16P$$ | $$2P$$（梯度 all_reduce，按桶与反向重叠） | 任意 |
| FSDP | 不切，用前凑齐 | $$16P/N$$ | $$3P$$（all_gather 参数 ×2 + reduce_scatter 梯度） | 任意 |
| TP | 切层内 | 参数 / N | 每层 4 次 all_reduce | 节点内 |
| PP | 切层间 | 参数 / K | 层间激活 | 气泡 $$(K-1)/(M+K-1)$$ |

<aside class="notes" markdown="1">
原文 /pytorch-distributed-ddp-and-fsdp2.html。DDP Reducer 第一次迭代默认只有一个桶，之后按梯度就位顺序重建，每桶 25 MiB（不传 bucket_cap_mb 时首桶上限 1 MiB）；compute stream 与 NCCL stream 两条 stream 重叠。
结论原文：参数、梯度、优化器状态、激活、数据——各选**复制还是分片**，每个决定对应一种集合通信原语与一个时机；ring all_reduce 每 rank 收发 $$2(N-1)/N \cdot n \to 2n$$。
「计算」列：DDP、FSDP 是数据并行，每个 rank 算完整的一层；TP、PP 是模型并行，一条样本的前向要多个 rank 合作。SPMD 的 Single 指程序一份，进程有 N 个；MASTER_ADDR 指向启动时互相发现用的 TCPStore，不是调度进程。NCCL 的集合通信在 GPU 上是通信 Kernel（ncclDevKernel_ 开头），异步发起（DDP、FSDP 都是）时和计算 Kernel 排在不同的 Stream 上；async_op=False 时排进当前 Stream。
</aside>

<!-- v -->

### 分片的两种用法：先凑齐再算，还是计算也切开

![同一个 Linear 层 y = xW：FSDP 先凑齐再算，TP 列并行把计算也切开](/img/in-post/pytorch-distributed-training-gather-vs-split.svg){: style="max-height: 440px"}

FSDP 分片的是存储，仍是**数据并行**；TP / PP / CP / EP 切开计算，是**模型并行**

<aside class="notes" markdown="1">
原文 /pytorch-distributed-ddp-and-fsdp2.html 的「分片之后：计算切不切」一节。W 是 2 行 4 列，N = 2。FSDP：两个 rank 各存一行，all_gather 后各用自己的输入算出完整输出。TP 列并行：各存两列，不凑齐，同一个输入各算出输出的一半，拼接后才完整。前者省静态显存，单层仍要放进一张卡；后者能处理单层放不下，代价是通信在前向的关键路径上。
</aside>

<!-- v -->

### DDP Reducer：pending 归零，按桶号顺序发 all_reduce

![DDP Reducer：layer 4、2、1、3 的梯度依次就位，b1 先归零也要等 b0，同一次循环发出 all_reduce b0、b1，再逐桶等待拷回 .grad](/img/in-post/pytorch-distributed-training-reducer-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /pytorch-distributed-ddp-and-fsdp2.html 三.2，原文里这张图可以逐步播放。4 个参数各 3276800 个 fp32 = 12.5 MiB，显式 bucket_cap_mb=25，重建后 buckets_[0] = layer 4、layer 3，buckets_[1] = layer 2、layer 1，2 个 rank。每就位一个梯度，乘 1/2 拷进桶、pending 减 1。layer 3 最后到：b1 先归零，mark_bucket_ready(1) 因 next_bucket_ 为 0 直接返回；b0 归零后同一次循环依次发 b0、b1，next_bucket_ 到 2 后排队 finalize_backward，逐桶 wait 并把平均值 0.4、0.3、0.7、0.6 拷回 .grad。不传 bucket_cap_mb 时首桶上限 1 MiB，同样 4 个参数会分成 {layer 4}、{layer 3, 2}、{layer 1} 三个桶。
</aside>

<!-- v -->

### 异步 TP：两条流交替拷贝与 matmul

![异步 TP：rank 1 先把 A1 拷进对称内存并 barrier，再在当前流与 backend_stream 上交替拷贝 rank 2、3、0 的分片和计算 matmul](/img/in-post/pytorch-distributed-training-async-tp-steps.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
原文 /pytorch-distributed-ddp-and-fsdp2.html 五.7，原文里这张图可以逐步播放。TP = 4，A_r 是 1 × 2，rank 1 的 B = [3, 1]。各 rank 先把分片拷进对称内存的 p2p 缓冲区并 barrier(channel=1)，本地分片 A1·B = 1 才开算；step 1、3 在 backend_stream，step 2 在当前流，remote_rank = (step + rank) % 4 依次是 2、3、0，输出 4、7、3。同一条流上拷贝和 matmul 串行，重叠来自两条流交替；最后当前流 wait_stream(backend_stream) 并 barrier(channel=0)。
</aside>

<!-- v -->


### 常见误区

- 「FSDP 比 DDP 省显存也省通信」——按元素数 3P 对 2P 多 50%，bf16 参数 + fp32 梯度时按字节相同；省的是 16P → 16P/N
- 「参数分片了就是模型并行」——FSDP 计算前把一层凑齐，仍是数据并行；计算也切开的才是
- 「加卡就该线性加速」——带宽项通信量不随 N 减少，per-rank 计算随 N 缩小；藏不住就换策略

---

## 11 · 工程体系：一次改动过七关

**2000+ 算子 × 15 dtype × 设备 × 布局——在组合爆炸下求可行**

| 关 | 守住什么 |
|---|---|
| ① 本地构建能跑 | Codegen 是构建的一步；改 Schema 比改实现贵 |
| ② 结果正确 | OpInfo 一处声明、万处生成；五种 oracle |
| ③ 没有变慢 | 指令数守 CPU 开销，TorchBench 守端到端 |
| ④ 审查与 CI | 每个 PR 跑 `pull` → 合入前跑 `trunk` → `periodic`；flaky 自动隔离 |
| ⑤ 发布 | 小版本约两个月一个；wheel 按 Python × 后端 × 平台分格 |
| ⑥ 用户升级不坏 | 弃用保留至少一个小版本；Schema 有 BC / FC 检查 |
| ⑦ 使用者跟随 | pin 具体版本、弃用警告当 CI 错误、nightly / RC 冒烟 |

<aside class="notes" markdown="1">
原文 /pytorch-engineering-system.html。
结论原文：守住**正确性、性能、兼容性**；框架工程是在**组合爆炸**下求可行——2000+ 算子 × 约 15 种 dtype × 设备 × 布局 × 模式 → 几十万测试实例；五种 oracle 是参考实现、数学恒等式、跨后端一致、跨模式一致、元数据一致。
补充要点：flaky 测试：自动开 disable issue 隔离、定期重跑、连续通过后恢复——不是让作者重跑到过；`gradcheck`：数值 Jacobian（float64、中心差分）对解析 Jacobian 逐元素比
</aside>

---

## 五条贯穿线

| 线 | 落点 |
|---|---|
| **一切建立在算子系统上** | Autograd 是一个 Key；autocast 是一个 Key；compile 捕获的是算子；自定义算子填的是同一张表 |
| **元数据 vs 数据** | view / stride / expand 只改元数据；state_dict 是元数据到 Tensor 的映射；Guard 检查的是元数据 |
| **异步与同步点** | CUDA stream 异步；`.item()` / `.cpu()` 是同步点；`async_op=True` 的 NCCL 通信走另一条 stream；DDP 桶与反向重叠 |
| **每参数多少字节** | 16 B（4 + 4 + 4 + 4）→ 7B 112 GB → DDP 16P、FSDP 16P/N → 混合精度不改这个数，省的是激活值 |
| **代价** | CPU 每算子 10–30 µs；VJP 不物化 Jacobian；FSDP 按元素数多 50% 通信；compile 缓存上限 8 |

---

## 常见误区（一）

- 「PyTorch 是一个 Python 库」——三层分工，Python 只是表达层
- 「`reshape` 总是零拷贝」——不连续时先复制
- 「`del x` 后显存就释放了」——view 共享 Storage；`reserved` 不降是缓存
- 「把 `loss` 存进 list 只是保存一个数」——`backward()` 之前它持有整张图与所有激活
- 「`model.eval()` 关闭了梯度」——只切换 dropout / BN
{: .fragments}

---

## 常见误区（二）

- 「Dispatcher 是按 device 的 if/else」——多维、可多次的运行时分发
- 「`torch.compile` 把 Python 翻译成 CUDA」——只捕获可分析的 Tensor 计算，其余变 Guard
- 「GPU 利用率低就优化 Kernel」——先看 GPU 泳道：在等 CPU 还是同步点
- 「FSDP 省显存也省通信」——按元素数通信多 50%，按字节在常见配置下相同
- 「加卡就该线性加速」——通信、同步等待、计算效率、算法效率四组原因
{: .fragments}

---

## 十一个出口

| 篇 | 一个公式 / 一个数 |
|---|---|
| 01 | 源码四层 torch/ → csrc/ → ATen/ → c10/，依赖只向下 |
| 02 | $$\text{offset} = \text{storage\_offset} + \sum i_k\,\text{stride}_k$$；expand 的 stride = 0 |
| 03 | VJP 不物化 Jacobian；`.grad` 累加；gradcheck float64 |
| 04 | 三张登记表：参数、buffer、子模块；`eval()` 不关梯度 |
| 05 | 16 B / 参数；GradScaler 65536、÷2、2000 步 ×2 |
| 06 | KeySet = 输入 OR + TLS include − exclude；一次 add 两次分发 |
| 07 | blocks = (n + 255) / 256；stride 2 带宽 50% |
| 08 | Dynamo → AOTAutograd → Inductor；Guard；缓存 8 |
| 09 | CPU 每算子 10–30 µs；ridge A100 BF16 ≈ 156；13 倍 |
| 10 | ring all_reduce $$2n$$；DDP $$2P$$ / FSDP $$3P$$；PP 气泡 $$(K-1)/(M+K-1)$$ |
| 11 | 2000+ 算子 × 15 dtype × …；cut 距发布约 3～4 周 |

---

## 下一步

- **往下**：《GPU Kernel 工程》——《C++ 扩展与自定义算子》的 CUDA 阶段展开成一个系列；《ML 编译器》——《编译执行与图优化》的 Inductor 展开
- **往上**：《大规模训练》——《分布式 PyTorch》的五类状态在几千卡上怎么切；《通信与互连》——NCCL 之下
- **算法侧**：《算法工程师的工具箱》的《PyTorch 使用层（上 / 下）》是本系列的使用层摘要
- 原文总纲：`/deep-dive-into-pytorch.html`；通关自测在系列总结
