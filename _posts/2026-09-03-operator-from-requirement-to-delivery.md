---
layout: post
series: operator-development
title: "算子开发（01）：一个算子从需求到交付"
subtitle: "An Operator from Requirement to Delivery: Contract, Implementations, Tests and Packaging"
date: 2026-09-03 08:00:00 +0800
tags: [Operator, Kernel, PyTorch, vLLM, Architecture, AI-Infra]
catalog: true
updated: 2026-12-19
redirect_from:
  - /anatomy-of-an-operator.html
comments_path: /anatomy-of-an-operator.html
---

> **更新 @2026-12-19**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。vLLM IR 在 v0.35.0 里仍在使用，但上游已标为弃用，本文只讲它的思想。

[《算子开发：从一个 kernel 到接进训练与推理引擎》](/operator-development-from-kernel-to-engine.html)的总纲把算子按「绑什么」分类：低比特线性层绑权重的内存布局，attention 绑跨步存在的 KV cache，MoE 层几样都绑。RMSNorm 属于什么都不绑的一类，输出只由这一次的输入决定，接法最简单，所以从它开始。这一篇把手写一个算子的全过程走一遍，后面各篇讲的算子都是在这些步骤上多做几样。

例子是 vLLM v0.35.0 里 Llama 解码层的第一层归一化：

```python title="vllm/model_executor/models/llama.py：LlamaDecoderLayer.forward 的第一层归一化（v0.35.0）"
hidden_states = self.input_layernorm(hidden_states)
```

`input_layernorm` 是一个 RMSNorm（Root Mean Square Layer Normalization，均方根归一化；第二章先用四个数把它手算一遍）。假设 vLLM 里还没有这个算子，由你来加：它要在 NVIDIA、AMD、Intel 的 GPU 上各用合适的 kernel，没有专用 kernel 的平台也要能跑，[开不开编译](# "tip: vLLM 默认用 torch.compile 把模型编译成融合后的 kernel 再跑；部署者加 --enforce-eager 或 -O0 才不编译，逐个算子直接执行。两种模式下各项默认值的区别在第四章第 2、5 节。")结果都要一致。本文先把它做成一个普通的 PyTorch 算子，看一个 PyTorch 算子由哪几部分组成；再用 vLLM 的 `CustomOp` 把它接进模型层，看同一个层在各个平台上怎样走到各自的实现。核心问题是：

> **`torch.ops._C.rms_norm` 这个名字背后是哪几样东西，各写在哪个文件里？[^q0] vLLM 的 `RMSNorm` 层在 CUDA、ROCm、CPU 上各走到哪个方法，是什么时候定下来的？[^q1]**

> **写一个算子，kernel 只占其中一步。之前要先定契约，之后要测试、要打包交付。每一步交出的东西都落在固定的文件里，错了也在固定的时刻暴露。**

## 一、总览

本文按**开发一个算子的先后步骤**组织：先定需求（第二章），做成一个 PyTorch 算子（第三章），接进 vLLM 的模型层（第四章），测试（第五章）。这四步每个算子都要走；第六章看别的算子在这四步上多交什么。

算子发出去之后怎样被调用、怎样和编译器配合、怎样排障，不在本文，在[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。同一份契约不手写还有哪些做法，在[《算子的实现路线》](/operator-implementation-routes.html)。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一个 RMSNorm 算子从需求到交付的开发步骤
flowchart TB
    C2["<b>需求（第二章）</b><br/>• RMSNorm 算什么，四个数手算一遍<br/>• 两个都对的实现差一格<br/>• atol 与 rtol：什么样的输出算对"]
    C3["<b>先做成一个 PyTorch 算子（第三章）</b><br/>• schema、DispatchKey、Fake 实现<br/>• 测试与 opcheck<br/>• .so、wheel 与 stable ABI"]
    C4["<b>接进 vLLM：CustomOp（第四章）</b><br/>• 按平台分方法，构造时选一个<br/>• RMSNorm 的几个方法各写了什么<br/>• forward_native 里的 vLLM IR：只讲思想<br/>• 一次调用穿过 CustomOp、IR、Dispatcher 三层"]
    C5["<b>测试（第五章）</b><br/>• 原语写的参考实现当基准<br/>• 每个实现按容忍度和它比<br/>• 三类检查各挡一种错"]
    C6["<b>别的算子多交什么（第六章）</b><br/>• 绑什么，就多交什么<br/>• 训练侧多交一个反向<br/>• 缺一步会怎样"]
    C2 -- "先定它算什么、什么算对" --> C3
    C3 -- "模型代码不直接调 PyTorch 算子" --> C4
    C4 -- "同一个层背后有几个实现，要证明它们可以互换" --> C5
    C5 -- "这几步每个算子都要走" --> C6
    classDef need fill:#f5f5f5,stroke:#616161
    classDef pt fill:#e8f5e9,stroke:#2e7d32
    classDef eng fill:#e3f2fd,stroke:#1565c0
    class C2,C5,C6 need
    class C3 pt
    class C4 eng
```

**说明**：

- **需求**：`[1, 2, 3, 4]` 一行手算出结果；两种乘法顺序得到 1.859375 和 1.8671875，都符合公式；「算对」定义成与基准的差不超过 atol + rtol × 基准值（[第二章](#二需求模型里要一个-rmsnorm)）。
- **PyTorch 算子**（绿色，PyTorch 定的规矩，换成别的推理引擎也一样）：`torch.ops._C.rms_norm` 的 schema 怎么读，实现怎样挂到 `CUDA` 这个 DispatchKey 上，编译时靠什么推形状，用什么测，`.so` 怎样进 wheel（[第三章](#三先做成一个-pytorch-算子torchops_crms_norm)）。
- **接进 vLLM**（蓝色，vLLM 自己的一层）：模型层用 `CustomOp` 按平台分方法，让一份模型代码跑在多种硬件上；`RMSNorm` 的 `forward_cuda`、`forward_native` 各写了什么；`forward_native` 里调用的 vLLM IR 是什么想法；一次调用怎样依次穿过 `CustomOp`、IR、PyTorch Dispatcher 三层（[第四章](#四接进-vllmcustomop)）。
- **测试**：原语写的那一份当基准，每个实现按数据类型的容忍度和它比，另用 `opcheck` 查登记（[第五章](#五测试和参考实现比对)）。
- **别的算子多交什么**：低比特线性层、attention 后端、MoE 层、训练算子各在 RMSNorm 的基础上多交哪几样，缺一样时的后果（[第六章](#六别的算子多交什么)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 需求 | 公式与一行的循环<br/>四个数手算一遍<br/>两个都对的实现差一格<br/>什么样的输出算对：atol 与 rtol |
| 三 | PyTorch 算子 | 一个 PyTorch 算子由哪几部分组成<br/>schema<br/>Dispatcher 与 DispatchKey<br/>把 kernel 挂到 CUDA 键上<br/>Fake 实现<br/>测试<br/>交付 |
| 四 | 接进 vLLM | 为什么要有 `CustomOp`<br/>`CustomOp` 的机制<br/>`RMSNorm` 的几个方法各写了什么<br/>vLLM IR 的思想<br/>一次调用怎样穿过三层 |
| 五 | 测试 | 每个实现和参考实现做的四项比对<br/>参考实现自己的用例与 `opcheck`<br/>三类检查各挡一种错 |
| 六 | 别的算子多交什么 | 各类算子多交的东西<br/>训练侧的算子多交一个反向<br/>缺一步会怎样 |
| 七 | 本文小结 |  |
| 八 | 自测 | 10 道题 |

Table: 本文的章节安排

## 二、需求：模型里要一个 RMSNorm

这一章只用纸笔和几行 PyTorch，把 RMSNorm 算一遍，并定下什么样的输出算对。

全文用同一个场景：Llama 3 8B（`hidden_size` 4096，32 层，[bf16](# "tip: bfloat16，16 位浮点：8 位指数、7 位尾数，有效位只有 8 位（fp32 是 24 位），指数范围与 fp32 相同。") 权重）在一块 H100 上做一步 decode，batch 里有 4 个请求。推理引擎生成文本分两个阶段：prefill 一次处理整段提示词，decode 每一步给每个请求生成 1 个新 token。所以 decode 这一步，每个请求只有 1 个 token 进模型，4 个请求拼成 4 行。于是 `hidden_states` 是一个形状 `[4, 4096]`、数据类型 bf16 的张量：每行是一个 token 的 4096 维向量，占 4 × 4096 × 2 B = 32 KiB；`weight` 是 4096 个 bf16，占 8 KiB。

### 1. 公式与一行的循环

![RMSNorm 在 4 × 4096 输入上的数据：每行一个缩放系数，weight 各行共用](/img/in-post/operator-from-requirement-to-delivery-row-shapes.svg)

RMSNorm 对每一行单独做。图里是 decode 这一步的数据：

- 左边 `x` 的每一行 4096 个数，先**规约**成一个数 `r[i]`：这一行平方的均值，加上 $$\epsilon$$，开方取倒数。4 行得到 4 个 `r`，在 fp32 里算；
- 中间的箭头把 `r[i]` 乘到第 `i` 行的每个位置上；
- 上方的 `weight` 是一个可学习的向量，4096 个 bf16，第 `j` 个乘到每一行的第 `j` 列，4 行共用一份。

写成公式，一行里第 $$i$$ 个数的输出是

$$y_i = \frac{x_i}{\sqrt{\frac{1}{n}\sum_{j=1}^{n} x_j^2 + \epsilon}} \cdot w_i$$

其中 $$n$$ = 4096，分母就是图里的 `1 / r`；$$\epsilon$$ 是防止除以 0 的小常数，Llama 3 8B 取 1e-5。换成循环就是：

```python title="RMSNorm 一行的计算（示意：纯 Python 循环）"
def rms_norm_row(x, w, eps):
    n = len(x)
    s = 0.0
    for j in range(n):          # 唯一的规约：一行求平方和
        s += x[j] * x[j]
    r = 1.0 / (s / n + eps) ** 0.5
    return [x[i] * r * w[i] for i in range(n)]
```

**说明**：

- 输入一行 `x` 和一个 `weight`，输出同样长度的一行。行与行之间互不相干，`[4, 4096]` 的输入就是把这个函数对图里的 4 行各做一遍；循环里求 `s` 的那一段就是图里的规约；
- 它的作用是把每个 token 向量的大小拉回到同一个量级：不管上一层输出的数是大是小，归一化之后这一行的均方根都接近 1，再由 `weight` 按维度缩放。这样几十层叠起来，数值不会越传越大或越传越小。Llama 3 8B 每层用两次，32 层之后再用一次，一步推理一共 65 次；
- 根号里的 $$\frac{1}{n}\sum x_j^2$$ 是**平方的均值**，没有减去均值，不是统计上的方差。vLLM 的源码把它存在名叫 `variance` 的变量里，相关的参数也叫 `variance_epsilon`、`variance_size`；本文提到这个量时叫平方均值，只在引用源码标识符时保留 `variance`。

### 2. 四个数手算一遍

把 `hidden_size` 缩到 4，拿一行能手算的数走一遍：`x = [1, 2, 3, 4]`，`weight = [1, 0.5, 1.7, 1]`，两者都是 bf16（1.7 存成 bf16 是 1.703125），`epsilon = 1e-5`。图里每一行左边是 PyTorch 的写法，右边是这一步之后的数：

![rms_norm 参考实现在一行 4 个数上的逐步结果](/img/in-post/anatomy-of-an-operator-rms-norm-toy.svg)

**说明**：

- 第三步是整个算子里唯一的**规约**：一行 4 个数汇成一个平方均值 (1 + 4 + 9 + 16) / 4 = 7.5。其余各步都是逐元素的，彼此独立；
- 第五步把同一个缩放系数 0.36515 乘到这一行的每个位置上。真实形状下，一行 4096 个数共用一个系数，4 行各有各的系数；
- 平方、求均值、乘系数都在 fp32 里做，第六步才舍入回 bf16，第七步的乘 `weight` 是 bf16 乘法，乘完又舍入一次。第三个元素的结果是 1.859375；
- 这七行是后文说的**参考实现**：用 PyTorch [原语](# "tip: PyTorch 自带的基础运算，如 pow、mean、rsqrt、乘法、类型转换。每个原语本身也是一个 PyTorch 算子（aten::pow 等），调用时各自经过 Dispatcher 找到对应设备的 kernel，见第三章第 3 节。")一步一步写出来、拿来当基准的那一份。

### 3. 两个都对的实现差一格

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：两种乘法顺序算第三个元素：每一处舍入与中间值
flowchart LR
    subgraph A["先舍入再乘：参考实现，舍入两次"]
        direction TB
        A1["<b>x × r（fp32）</b><br/>3 × 0.36515 = 1.0954444"]
        A2["<b>① 舍入成 bf16</b><br/>1.09375"]
        A3["<b>× weight（bf16 乘法）</b><br/>1.09375 × 1.703125 = 1.8627930"]
        A4["<b>② 舍入成 bf16</b><br/>1.859375"]
        A1 --> A2
        A2 --> A3
        A3 --> A4
    end
    subgraph B["连乘完再舍入：CUDA kernel，舍入一次"]
        direction TB
        B1["<b>x × r（fp32）</b><br/>3 × 0.36515 = 1.0954444"]
        B2["<b>× weight（fp32）</b><br/>1.0954444 × 1.703125 = 1.8656788"]
        B3["<b>① 舍入成 bf16</b><br/>1.8671875"]
        B1 --> B2
        B2 --> B3
    end
    A ~~~ B
    classDef rnd fill:#fff3e0,stroke:#b45309
    class A2,A4,B3 rnd
```

公式只规定了乘哪几个数，没有规定在哪种数据类型里乘、什么时候舍入。图里是第三个元素（`x` = 3，`weight` = 1.703125）的最后两步，橙色框是舍入成 bf16 的地方：

1. **先舍入再乘**（左）：`x × r` 得到 1.0954444，先舍入成 bf16 的 1.09375，丢掉了 0.0017；再做 bf16 乘法乘 `weight`，乘完再舍入一次。上一节的图就是这样算的；
2. **连乘完再舍入**（右）：在 fp32 里把 `x × r × weight` 一次乘完，1.8656788 只舍入一次。

两边的差别在左边第一次舍入：1.09375 比 1.0954444 小，乘 1.703125 之后得到 1.8627930，离下面的 1.859375 更近；右边的 1.8656788 离上面的 1.8671875 更近。舍入到最近的 bf16 数，就落到了相邻的两格上。

手写 CUDA kernel 常写成第二种：数据已经在寄存器里，转成 fp32 连乘完再写回，只舍入一次。vLLM 里两种写法都有，第一种是参考实现，第二种是它的 CUDA kernel。在一台 Intel Mac、PyTorch 2.2.2（CPU）上按两种顺序各算一遍（图里的中间值也是在这台机器上打印的），第三个元素的结果不同：

| 计算顺序 | 第三个元素 |
|---|---:|
| 先舍入再乘：舍入成 bf16 → 乘 weight → 再舍入 | 1.859375 |
| 连乘完再舍入：fp32 里连乘 → 舍入一次 | 1.8671875 |

Table: 两种乘法顺序在玩具输入第三个元素上的结果

```python title="按两种顺序计算玩具输入的 rms_norm"
import torch

bf = torch.bfloat16
x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=bf)
w = torch.tensor([1.0, 0.5, 1.7, 1.0], dtype=bf)
r = torch.rsqrt(x.float().pow(2).mean() + 1e-5)

native = ((x.float() * r).to(bf) * w).to(bf)       # 先舍入再乘：参考实现的顺序
kernel = (x.float() * r * w.float()).to(bf)        # 连乘完再舍入：CUDA kernel 的顺序
print(native[2].item(), kernel[2].item())          # 1.859375 1.8671875
```

两者相差 0.0078125，正好是 1 到 2 之间 bf16 相邻两个数的间距，也就是差了一格。两个结果都符合公式，没有哪个是错的。

### 4. 什么样的输出算对：atol 与 rtol

![bf16 在 1.859375 附近的可表示数与 rms_norm 的容忍度带](/img/in-post/anatomy-of-an-operator-bf16-tolerance.svg)

图里是第三个元素附近的 bf16 数轴，相邻两个数相差 0.0078125。参考实现算出 1.859375，CUDA kernel 算出 1.8671875，差一格；阴影是 vLLM 对 bf16 允许的范围，基准上下各约 3 格。图里的 `native` 和 `vllm_c` 是 vLLM 给这两种写法起的名字：`native` 是参考实现，`vllm_c` 是那个手写 CUDA kernel。

既然两个结果都对，「算对」就不能定义成和某个结果逐位相等，只能这样定义：

1. 指定一个实现当基准。vLLM 指定的是先舍入再乘的参考实现；
2. 其他实现的输出和基准逐个元素比，差值在允许范围内就算对。

允许范围由两个数决定：

- **atol**（absolute tolerance，绝对容忍度）：一个固定的差值，不管元素多大，都允许差这么多；
- **rtol**（relative tolerance，相对容忍度）：一个比例，元素的基准值越大，允许的差越大。

记实现的输出为 $$a$$、基准的输出为 $$e$$，两项相加就是这个元素的界：

$$\lvert a - e \rvert \le \text{atol} + \text{rtol} \times \lvert e \rvert$$

要两个数，是因为浮点数一格的大小随数值变化：bf16 在 1 到 2 之间一格是 0.0078125，在 0.25 到 0.5 之间一格只有 0.001953125。界里的 rtol 一项跟着数值走，大的数允许差得多，小的数允许差得少，折算下来都是差不多几格；只用 rtol 的话，接近 0 的元素界也趋近 0，连一次正常的舍入都会被判错，atol 给这些元素兜底。

vLLM 给 bf16 的是 atol = 1e-3、rtol = 1.6e-2。代入这一行的四个基准值：

| 元素 | 基准值 $$e$$ | atol | rtol × $$e$$ | 界 | 这里 bf16 一格 | 界约合几格 |
|---|---:|---:|---:|---:|---:|---:|
| 第 1 个 | 0.365234375 | 0.001 | 0.00584 | 0.00684 | 0.001953125 | 3.5 |
| 第 2 个 | 0.365234375 | 0.001 | 0.00584 | 0.00684 | 0.001953125 | 3.5 |
| 第 3 个 | 1.859375 | 0.001 | 0.02975 | 0.03075 | 0.0078125 | 3.9 |
| 第 4 个 | 1.4609375 | 0.001 | 0.02338 | 0.02438 | 0.0078125 | 3.1 |

Table: bf16 的 atol、rtol 代入玩具输入四个基准值得到的界

第三个元素两种写法差 0.0078125，是 1 格，在界 0.03075 之内，判为对。PyTorch 的 `torch.testing.assert_close` 做的就是这个判定，接着上面的代码：

```python title="用 assert_close 按 bf16 的容忍度比较两种写法"
torch.testing.assert_close(kernel, native, atol=1e-3, rtol=1.6e-2)  # 通过
```

假设某个实现在第三个元素上算出 1.890625，差 0.03125，是 4 格，超过 0.03075，这一行就判为不过（同一台机器、同一个 PyTorch 版本上的输出）：

```python title="第三个元素差 4 格时的判定"
bad = native.clone()
bad[2] = 1.890625
torch.testing.assert_close(bad, native, atol=1e-3, rtol=1.6e-2)
```

```text title="assert_close 的报错"
Tensor-likes are not close!

Mismatched elements: 1 / 4 (25.0%)
Greatest absolute difference: 0.03125 at index (2,) (up to 0.001 allowed)
Greatest relative difference: 0.016845703125 at index (2,) (up to 0.016 allowed)
```

报错里的两个 allowed 分别是 `atol` 和 `rtol` 本身；判定用的是两者合起来的界 0.03075，也就是本节开头那张图里的阴影：1.8671875 在阴影里，1.890625 在阴影外。

**说明**：

- bf16 的 rtol 定成 1.6e-2，大约是它的机器精度 7.8e-3 的两倍，加上 atol，在 1.86 附近允许上下各 3 格；
- **容忍度按数据类型给，本质上是在说「允许差几个最低位」**：舍入顺序不同造成的一两格差别算对，差得更多就要查实现。vLLM 把各数据类型的默认取值放在一张表里（`vllm/ir/tolerances.py`），RMSNorm 用到的三种：

| 数据类型 | atol | rtol | `rms_norm` 的取值 |
|---|---:|---:|---|
| fp32 | 1e-5 | 1.3e-6 | 用默认值 |
| fp16 | 1e-3 | 1e-3 | 单独放宽到 atol = 1e-2、rtol = 2e-3 |
| bf16 | 1e-3 | 1.6e-2 | 用默认值 |

表：vLLM 对三种浮点类型的默认容忍度与 rms_norm 的取值（v0.35.0）

fp16 那一行放宽的理由写在源码注释里：`rms_norm` 里的规约在大形状（例如 32768 × 16384）下累积舍入误差，几百万个元素里有几个会超出默认值。

## 三、先做成一个 PyTorch 算子：`torch.ops._C.rms_norm`

只为 NVIDIA GPU 写的话，最直接的做法是把第二章第 1 节的循环写成一个 CUDA kernel，登记成一个 PyTorch 算子，模型里像调用 `torch.add` 一样调用它。vLLM 的 `torch.ops._C.rms_norm` 就是这样一个算子。本章用它把一个 PyTorch 算子的组成走一遍：这些都是 PyTorch 定的规矩，与用它的是哪个推理引擎无关。

同一份契约有几种做出来的办法：

1. 用 PyTorch 原语拼；
2. 让编译器生成；
3. 编译时按模式换成融合 kernel；
4. 调外部库；
5. 自己手写。

这一篇走手写这一条，因为它要交的东西最全。用原语拼出来的那一份（第二章的七行）本身也是一个能跑的实现，第四章会看到它在 vLLM 里叫 `forward_native`。其余几条见[《算子的实现路线》](/operator-implementation-routes.html)。

### 1. 一个 PyTorch 算子由哪几部分组成

| 部分 | 回答的问题 | `_C::rms_norm` 里是什么 | 写在哪 |
|---|---|---|---|
| schema | 参数和返回值是什么，哪些参数会被改写 | `rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) -> ()` | `csrc/torch_bindings.cpp` |
| 各 DispatchKey 上的实现 | 张量在某种设备上时，调用哪个函数 | `CUDA` 键上的 C++ 函数 `rms_norm`，由它启动 CUDA kernel | `csrc/layernorm_kernels.cu`<br/>`csrc/torch_bindings.cpp` |
| Fake 实现 | 编译时不算数值，输出是什么形状和类型 | 没有单独写：它只改写参数、没有返回值，PyTorch 自动生成 | — |
| 测试 | 怎样证明它算对了、登记得对 | 与 PyTorch 原语写的版本比对<br/>`opcheck` | `tests/kernels/core/test_layernorm.py` |
| 交付 | 编好的代码怎样到达用户的机器 | `_C_stable_libtorch` 扩展，打进 wheel | `CMakeLists.txt` |

Table: 一个 PyTorch 算子的五个部分（以 vLLM v0.35.0 的 _C::rms_norm 为例）

一次调用从 Python 走到 GPU，经过这几部分里的三样：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：调用 torch.ops._C.rms_norm 时从 Python 到 GPU 经过的三层
flowchart TB
    P["<b>Python 里的调用</b><br/>• out = torch.empty_like(x)<br/>• torch.ops._C.rms_norm(out, x, weight, 1e-5)"]
    D["<b>PyTorch Dispatcher</b><br/>• 按 schema 解析参数<br/>• 按张量的 DispatchKey 查表，落到 CUDA 那一格"]
    C["<b>C++ 函数 rms_norm</b><br/>• 在 layernorm_kernels.cu<br/>• 检查步长、按 token 数定线程块大小"]
    K["<b>CUDA kernel rms_norm_kernel</b><br/>• 一个线程块处理一行<br/>• 结果写进 out"]
    P --> D
    D -- "CUDA 格里的函数" --> C
    C -- "启动 kernel，网格大小 = 行数" --> K
```

**说明**：

- Python 这一侧找不到 `_C.rms_norm` 的定义，它是 `.so` 被加载时登记进 Dispatcher 的（本章第 7 节）；
- Dispatcher 和 kernel 之间隔着一个普通的 C++ 函数：它检查输入的步长，按形状算出启动参数，再启动 kernel。kernel 里面怎样把一行分给线程，在[《算子的实现路线》](/operator-implementation-routes.html)。

### 2. schema：调用者分配输出

![_C::rms_norm 的 schema 逐段含义](/img/in-post/operator-from-requirement-to-delivery-schema-parts.svg)

PyTorch 的 schema 是一种描述算子签名的小语言，写成一行字符串。图里是 `_C::rms_norm` 的 schema，登记在 `csrc/torch_bindings.cpp` 里；每一段下面是它的含义，以及 decode 这一步传进去的东西：

- 类型后面的 `!` 表示这个参数会被原地写入，`?` 表示可以传 `None`；不带标记的 `Tensor input` 只读；
- `-> ()` 表示没有返回值：结果写进第一个参数 `result`，调用者要先把它分配好。

几个读 schema 的地方各取所需：

- Dispatcher 按它解析参数：第几个参数是张量、哪些可以为空、默认值是多少；
- 编译时推输出（本章第 5 节）按它知道输出有几个、是不是张量；
- 编译器按 `!` 判断哪些输入会被改写，改写了输入的节点不能随意重排或删掉。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：调用者分配输出与函数式两种 schema 下，输出缓冲区由谁分配
flowchart LR
    subgraph CA["调用者分配：_C::rms_norm（本章）"]
        direction TB
        CA1["<b>调用者</b><br/>• out = torch.empty_like(x)：分配 32 KiB<br/>• 把 out 连同 x、weight 传进去"]
        CA2["<b>算子</b><br/>• 结果写进 out<br/>• 不返回任何东西"]
        CA3["<b>调用之后</b><br/>• 结果在调用者分配的 out 里"]
        CA1 -- "rms_norm(out, x, weight, 1e-5)" --> CA2
        CA2 --> CA3
    end
    subgraph FN["函数式：算子自己分配输出"]
        direction TB
        FN1["<b>调用者</b><br/>• 只传 x、weight"]
        FN2["<b>算子</b><br/>• 自己分配 32 KiB 的输出<br/>• 结果写进去并返回"]
        FN3["<b>调用之后</b><br/>• 结果在返回的新张量里<br/>• 没有任何输入被改写"]
        FN1 -- "y = rms_norm(x, weight, 1e-5)" --> FN2
        FN2 --> FN3
    end
    CA ~~~ FN
```

`Tensor! result` 加 `-> ()` 是手写 kernel 常见的写法，图的左边：**调用者先分配好 `result`，kernel 把结果写进去**。好处是调用者能决定输出放在哪：可以复用一块已有的内存，也可以让它落在 [CUDA Graph](# "tip: CUDA 的一种执行方式：先把一串 kernel 启动连同它们读写的显存地址录下来，之后整串一次重放，省掉逐个启动的 CPU 开销。代价是重放时地址不能变，输入输出都要放在录制时的那几块显存里。vLLM 的 decode 默认用它。") 录制时固定下来的地址上。图的右边是**函数式**的写法：算子自己分配输出并返回，不改任何输入，schema 写成 `(Tensor input, Tensor? weight, float epsilon) -> Tensor`。函数式的好处是编译器看得懂：输入不会被改，输出是新的，节点之间只有数据依赖。第四章第 4 节的 `ir.ops.rms_norm` 用的就是函数式写法。

### 3. Dispatcher 与 DispatchKey：按设备挂实现

**Dispatcher** 是 PyTorch 里负责「一个算子调用该交给哪个函数」的部件。它维护一张大表：**每个 PyTorch 算子占一行**（`torch.add`、`torch.ops._C.rms_norm` 都是 PyTorch 算子），**每一列是一个 DispatchKey**，**每个格子里最多放一个函数**。DispatchKey 是 PyTorch 定义的一组名字（枚举值，见 `c10/core/DispatchKey.h`），一个名字描述「张量是什么样的」：在 CPU 上、在 CUDA 上、需不需要记录求导信息……

先看表里的三行长什么样（只画几列）：

| 算子（行）＼ DispatchKey（列） | `CPU` | `CUDA` | `XPU` | `AutogradCUDA` |
|---|---|---|---|---|
| `aten::add.Tensor`（`torch.add`） | CPU 上的加法 kernel | CUDA 上的加法 kernel | XPU 上的加法 kernel | 记下反向要用的信息，再转给 `CUDA` 那一格 |
| `_C::rms_norm`（本章的算子） | 空 | C++ 函数 `rms_norm` | 空 | 空 |
| `vllm_ir::rms_norm`（第四章第 5 节） | `IrOp._inner_call` | `IrOp._inner_call` | `IrOp._inner_call` | 空 |

Table: Dispatcher 表的样子：一行一个算子，一列一个 DispatchKey，格子里放函数（节选）

**说明**：

- **一次调用 = 查一格**：调用 `torch.ops._C.rms_norm(out, x, weight, eps)` 时，Dispatcher 先看传进来的张量身上带着哪些键（`x` 在 CUDA 上，就带 `CUDA`），再到这个算子那一行、对应那一列取出函数来执行。CPU 张量调 `_C::rms_norm`，那一格是空的，直接报错；
- **格子由谁填**：每一格都是某段代码「注册」进去的。第 4 节会看到 `_C::rms_norm` 的 CUDA 格是怎么填的；第三行的三个 `IrOp._inner_call` 是 vLLM 的 IR 这一层注册的（第四章第 4、5 节），现在只需要看出它的特别：所有后端列填的都是同一个函数；
- **空格**：没注册的格子就是空的。求导那一列空着，对推理没有影响，下面会讲为什么。

列（DispatchKey）分三类：

- **后端键**：`CPU`、`CUDA`、`XPU`、`Meta`（只推形状、不算数值）等，格里是真正干活的函数，通常就是启动 kernel；
- **功能键**：`AutogradCUDA` 等，格里的函数不算结果，只做一件附加的事（比如记录反向要用的信息），做完把调用转给下一个键；
- **别名键**：`CompositeExplicitAutograd`、`CompositeImplicitAutograd`。它们**在表里没有自己的列**，是一种注册时的简写：往别名键上注册一个函数，PyTorch 把这个函数填进它代表的那一组列里没有专用函数的格子。`CompositeExplicitAutograd` 代表所有后端列（`c10/core/DispatchKeySet.cpp` 里映射到 `backend_dispatch_keyset`），上表第三行就是这样一次填满的；`CompositeImplicitAutograd` 除了后端列，还会填求导相关的列。已经单独注册了专用 kernel 的格子不会被覆盖。

别名键只在注册这一步出现。表里的列、张量身上带的键都是具体键，调用时查表用不到别名键：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：别名键只在注册时用到：注册时展开成几个具体键的格子，调用时只按具体键查表
flowchart LR
    subgraph REG["注册时：vLLM 启动、创建 IrOp"]
        direction TB
        R1["<b>lib.impl('rms_norm', _inner_call,<br/>dispatch_key='CompositeExplicitAutograd')</b><br/>• 登记在别名键上"]
        R2["<b>算子的注册账本 kernels_</b><br/>• CompositeExplicitAutograd → _inner_call"]
        R3["<b>重算这一行的格子</b><br/>• CPU 格 → _inner_call<br/>• CUDA 格 → _inner_call<br/>• XPU 格 → _inner_call<br/>• AutogradCUDA 格 → 空"]
        R1 --> R2
        R2 -- "按别名键代表的那组列展开" --> R3
    end
    subgraph RUN["调用时：每次 torch.ops.vllm_ir.rms_norm(x, …)"]
        direction TB
        U1["<b>x 身上的键集合</b><br/>• CUDA 等具体键<br/>• inference_mode 下没有 Autograd 类的键"]
        U2["<b>取优先级最高的键：CUDA</b><br/>• 由键集合算出表里的下标"]
        U3["<b>vllm_ir::rms_norm 行、CUDA 格</b><br/>• 取出 _inner_call 执行"]
        U1 --> U2
        U2 --> U3
    end
    REG ~~~ RUN
```

**说明**：

- **运行时只有具体键**：张量的键集合里是 `CUDA`、`AutogradCUDA` 这类键，不会有 `CompositeExplicitAutograd`。Dispatcher 用键集合算出下标（`c10/core/DispatchKeySet.h` 的 `getDispatchTableIndexForDispatchKeySet`），直接取那一格；
- **注册的先后不影响结果**：别名键和具体键上的注册都留在账本里。每多一次注册，PyTorch 按固定顺序重算受影响的格子：这个键上自己注册的优先，其次是 `CompositeExplicitAutograd`，再次是 `CompositeImplicitAutograd`。所以无论先注册哪个，专用 kernel 都不会被别名键盖掉（[「别名 Key 怎样展开成格子」](/pytorch-dispatcher-and-operator-system.html#5-别名-key-怎样展开成格子)）。

一次调用时，Dispatcher 把所有输入张量身上的键合成一个集合（DispatchKeySet，实现上是一个 64 位的位图），再按线程上的开关加减几个键，取其中优先级最高的一个去查表。用 `torch.add(a, b)` 举两个例子：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：torch.add 在两种情况下怎样经过 Dispatcher
flowchart TB
    subgraph T1["训练：a、b 是 requires_grad=True 的 CUDA 张量"]
        direction TB
        A1["<b>键集合</b><br/>• AutogradCUDA、CUDA 等"]
        A2["<b>AutogradCUDA 格</b><br/>• 记下反向要用的节点"]
        A3["<b>CUDA 格</b><br/>• 启动加法 kernel"]
        A1 -- "最高的是 AutogradCUDA" --> A2
        A2 -- "转给下一个键" --> A3
    end
    subgraph T2["vLLM 推理：torch.inference_mode() 下的 CUDA 张量"]
        direction TB
        B1["<b>键集合</b><br/>• 没有 Autograd 类的键"]
        B3["<b>CUDA 格</b><br/>• 启动加法 kernel"]
        B1 -- "最高的是 CUDA" --> B3
    end
    T1 ~~~ T2
```


**说明**：vLLM 的 `execute_model` 带着 `@torch.inference_mode()` 装饰器，前向里产生的张量都不带求导相关的键，Dispatcher 直接落到后端那一格，少走一站。更细的机制（键的优先级顺序、redispatch）在[《PyTorch 深度实践（06）：Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)里；别名键展开到哪些列、一个格子按什么顺序取实现，见同篇[「别名 Key 怎样展开成格子」](/pytorch-dispatcher-and-operator-system.html#5-别名-key-怎样展开成格子)一节。

两个别名键的差别要到编译时才看得出来。

> [!NOTE] 背景：torch.compile 的三段流水线
> 不编译时 PyTorch 按 **eager** 方式执行：Python 一行一行跑，每个算子调用当场经过 Dispatcher、启动 kernel。`torch.compile` 先把模型录成**图**，再为整张图生成代码，分三段：
>
> | 段 | 组件 | 产出 | `rms_norm` 在这一段之后的样子 |
> |---|---|---|---|
> | 前端 | Dynamo | torch 级 FX 图：一个节点是一次算子调用，边是张量 | 一个自定义算子节点 |
> | 中端 | AOTAutograd | ATen 级 FX 图（训练时另有反向图）；同时做**分解**（decomposition）：把一个算子节点换成它用更基础的算子写成的函数体 | 看实现挂在哪个键：被分解成 `pow → mean → …`，或保留成一个节点（下表） |
> | 后端 | Inductor | GPU 上是 [Triton](/triton-block-level-programming.html) kernel 的源码 | 相邻的逐元素、规约原语融合成一个 kernel；不透明的节点原样调用 |
>
> Table: torch.compile 三段各产出什么
>
> - 追踪时张量是没有数据的 FakeTensor（本章第 5 节）；
> - 改写图的函数叫 **pass**：遍历节点、按规则替换。vLLM 在 AOTAutograd 之后、Inductor 生成代码之前插进自己的一组 pass（第四章第 5 节），插的位置是 Inductor 留给外部的 post-grad 钩子（[「自定义图 pass」](/pytorch-compilation-and-graph-optimization.html#8-自定义图-passpre-grad-与-post-grad-两个钩子)一节）；
> - 三段各自的输入输出与例子见[《PyTorch 深度实践（08）：编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html#2-编译器前端中端后端)，分解见同篇[「词汇下降与函数化」](/pytorch-compilation-and-graph-optimization.html#4-词汇下降与函数化)一节。

`CompositeImplicitAutograd` 求导借用 `pow`、`mean` 等原语的规则，不用给整个算子另写反向；AOTAutograd 也把它的函数体当成现成的分解，展开成原语。`CompositeExplicitAutograd` 和 `CUDA` 这类后端键一样，要支持训练得另行注册求导规则；没有另外注册分解规则时，AOTAutograd 保留这个算子节点。同一个算子把实现挂在三种键上的区别：

| 实现挂在哪个键 | CUDA 张量调用它时 | AOTAutograd 处理后，图里是什么 | 例子 |
|---|---|---|---|
| `CUDA` | 落到这一格的函数 | 一个节点，里面是什么编译器看不见 | `_C::rms_norm`（本章） |
| `CompositeImplicitAutograd` | 后端格为空时落到它；函数体里的原语再各自分发 | 函数体里的那串原语，原来的算子节点没了 | PyTorch 的 `_fused_rms_norm` 在没有专用 kernel 的设备上用的 `rms_norm_composite`（第六章第 1 节） |
| `CompositeExplicitAutograd` | 后端格为空时落到它 | 一个节点 | vLLM 的 IR 算子 `vllm_ir::rms_norm`（第四章第 5 节） |

Table: 同一个算子的实现挂在三种 DispatchKey 上的区别

把同一个用 PyTorch 原语写的 RMSNorm（`x * rsqrt(mean(x²) + eps) * w`）分别挂到 `CPU`、`CompositeExplicitAutograd`、`CompositeImplicitAutograd` 上，交给 `torch.compile`，看两张图里各有哪些节点：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：同一个 RMSNorm 挂在三种键上，Dynamo 的图与 AOTAutograd 前向图里的节点
flowchart LR
    subgraph C1["挂在 CPU 后端键"]
        direction TB
        P1["<b>Dynamo 的图</b><br/>• demo.rms 一个节点"]
        P2["<b>AOTAutograd 前向图</b><br/>• demo.rms 一个节点"]
        P1 -- "不拆" --> P2
    end
    subgraph C2["挂在 CompositeExplicitAutograd"]
        direction TB
        E1["<b>Dynamo 的图</b><br/>• demo.rms 一个节点"]
        E2["<b>AOTAutograd 前向图</b><br/>• demo.rms 一个节点"]
        E1 -- "不拆" --> E2
    end
    subgraph C3["挂在 CompositeImplicitAutograd"]
        direction TB
        I1["<b>Dynamo 的图</b><br/>• demo.rms 一个节点"]
        I2["<b>AOTAutograd 前向图：六个节点</b><br/>• aten.pow<br/>• aten.mean<br/>• aten.add<br/>• aten.rsqrt<br/>• aten.mul（乘 rsqrt）<br/>• aten.mul（乘 w）"]
        I1 -- "展开函数体" --> I2
    end
    C1 ~~~ C2
    C2 ~~~ C3
    style I2 fill:#fff3e0,stroke:#e65100
```

**说明**：

- **三栏的上半一样**：Dynamo 只记下「调用了一次 `demo.rms`」，不看实现挂在哪个键上；
- **差别出在 AOTAutograd**：它追踪到一个算子时，只拆有 `CompositeImplicitAutograd` 实现的那种（PyTorch `torch/fx/experimental/proxy_tensor.py` 的 `proxy_call` 调 `func.decompose()`），把函数体里的六次原语调用逐个记成节点。`CPU` 和 Explicit 没有可拆的函数体，各留一个节点；
- 实验在 PyTorch 2.14.0（macOS arm64，两张图）和 2.2.2（x86_64，AOTAutograd 前向图）的 CPU 上做过，结果相同。

本文用到的是下面两个性质：

- **按身份选，不按策略选**：键描述的是「这是什么张量」，不描述「这次用哪个 kernel 更快」。同一个 CUDA 张量，一个算子在 CUDA 键上只有一个实现；
- **后注册的覆盖先注册的**：一个键上只能挂一个实现，没有「排第几」。

### 4. 把 kernel 挂到 CUDA 键上

![torch_bindings.cpp 的两个宏块与 Dispatcher 里 _C::rms_norm 的表](/img/in-post/operator-from-requirement-to-delivery-dispatch-row.svg)

图的上方是 `csrc/torch_bindings.cpp` 里登记 `_C::rms_norm` 的两个宏块，下方是这两个块执行完之后，Dispatcher 里这个算子的表：

- `FRAGMENT` 块里的 `ops.def` 登记 schema，填进表的 schema 行；
- `IMPL(_C, CUDA, ops)` 块里的 `ops.impl` 把 C++ 函数 `rms_norm` 挂进 CUDA 这一格；
- 其余各格都是空的。CUDA 张量调用它，落到 CUDA 格；CPU 张量调用它，CPU 格是空的（它没有往别名键上注册，没有函数能填进来），Dispatcher 直接报错，说这个算子在 CPU 后端上没有实现。

源码里这两个块是这样写的：

```cpp title="csrc/torch_bindings.cpp：_C::rms_norm 的注册（v0.35.0，节选）"
// Register ops with STABLE_TORCH_LIBRARY for libtorch stable ABI compatibility.
// Note: We register under namespace "_C" so ops are accessible as
// torch.ops._C.<op_name> for compatibility with existing code.
STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  // !ref def +5
  // Apply Root Mean Square (RMS) Normalization to the input tensor.
  ops.def(
      "rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) "
      "-> "
      "()");
  ...
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
  // !ref impl
  ops.impl("rms_norm", TORCH_BOX(&rms_norm));
  ...
}
```

**说明**：

- `FRAGMENT` 块[定义 schema](#def)，`IMPL(_C, CUDA, ...)` 块把 C++ 函数[挂到 CUDA 这个 DispatchKey 上](#impl)。两个块都在 `.so` 被加载时执行（本章第 7 节），调用 `torch.ops._C.rms_norm` 时，Dispatcher 按张量所在的设备查的就是图里那张表；
- 宏的名字是 `STABLE_TORCH_LIBRARY`，不是常见的 `TORCH_LIBRARY`：它只用 PyTorch 头文件 `torch/csrc/stable/` 下的稳定接口，`TORCH_BOX` 把普通 C++ 函数包装成稳定接口要求的形式。

C++ 函数本身在 `csrc/layernorm_kernels.cu`，参数和 schema 一一对应：`Tensor! result` 是 `torch::stable::Tensor& out`，`Tensor? weight` 是 `std::optional<torch::stable::Tensor>`，`float` 在 C++ 里是 `double`。它做三件事：

1. 检查 `out` 连续、`weight` 的形状对得上，`input` 最后一维不连续时先复制一份连续的；
2. 按 token 数算出网格和线程块的大小：一行一个线程块，token 数少于 256 时线程块最多 1024 个线程，否则最多 256 个。decode 这一步 4 行，就是 4 个线程块；
3. 按数据类型选模板实例，启动 `rms_norm_kernel`。

第 1 步查的「连续」和「步长」是张量在内存里怎么排的：

> [!NOTE] 背景：步长与连续
> 张量的数据是一段一维内存，**步长**（stride）记录每一维的下标加 1 要在内存里跳过几个元素。
>
> | 张量 | 形状 | 步长 | 连续吗 |
> |---|---|---|---|
> | `x`（decode 这一步的输入） | `[4, 4096]` | `(4096, 1)` | 是：行与行紧挨着 |
> | `x[:, :2048]`（每行只取前一半） | `[4, 2048]` | `(4096, 1)` | 否：一行内部紧挨着，行与行之间隔着没取的 2048 个 |
> | `x.t()`（转置） | `[4096, 4]` | `(1, 4096)` | 否：最后一维相邻两个元素隔 4096 个 |
>
> Table: 同一块内存上三种视图的步长
>
> `rms_norm` 的 kernel 按行读，要求每行内部紧挨着（最后一维步长为 1），行与行之间的距离从 `input.stride(-2)` 取，所以第二种可以直接算，第三种要先复制成连续的。详见[《PyTorch 深度实践（02）：Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html#1-什么是-stride)和同篇[「什么是 contiguous」](/pytorch-tensor-and-memory-layout.html#1-什么是-contiguous)一节。

### 5. Fake 实现：编译时只推形状

`torch.compile` 追踪模型时，张量都是 Fake 张量（FakeTensor）：只有形状、数据类型、设备和步长，没有数据。遇到一个算子，追踪器不能真的启动 kernel，要调用这个算子的 **Fake 实现**，拿到一个同样是 Fake 的输出，再继续往下追。

| | 运行时的真张量 | 编译期的 FakeTensor |
|---|---|---|
| 形状、数据类型、设备、步长 | 有 | 有，与真张量相同 |
| 数据 | HBM 上 32 KiB | 没有 |
| 遇到 `_C::rms_norm` 时 | 启动 CUDA kernel，写入 `result` | 不运行 kernel，直接返回 `None`；`result` 的元数据已经给定 |

Table: 真张量与 FakeTensor 遇到同一个算子时的区别（[4, 4096] bf16 的 x）

FakeTensor 的形状还可以是**符号**：把某一维标成动态时，这一维记成一个符号。vLLM 编译模型时调的是 `torch.compile(..., dynamic=False)`，只把 token 数这一维用 `mark_dynamic` / `mark_unbacked` 单独标出来（`vllm/compilation/decorators.py`）：token 数记成符号 `s0`，`x` 的形状是 `[s0, 4096]`，同一份编译结果对 4 行、8 行、256 行都能用，不必每个 batch 大小各编一次。Fake 实现推出的输出形状也带着 `s0`。符号形状怎样建立、什么时候会被特化成具体的数，见[《PyTorch 深度实践（08）：编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html#3-dynamic-shape不为每个-shape-重编)。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：追踪时遇到两种自定义算子：只改写参数的走空操作，返回新张量的要有 Fake 实现
flowchart LR
    subgraph L["只改写参数、没有返回值：_C::rms_norm"]
        direction TB
        L1["<b>追踪时调用</b><br/>• rms_norm(result, x, weight, 1e-5)<br/>• result、x 都是 FakeTensor #91;4, 4096#93; bf16"]
        L2["<b>can_generate_trivial_fake_impl</b><br/>• 不是 PyTorch 内置算子<br/>• schema 里有带 ! 的参数<br/>• 没有返回值"]
        L3["<b>直接返回 None</b><br/>• 不跑 kernel<br/>• result 的元数据调用前就定了，追踪继续"]
        L1 --> L2
        L2 -- "三条都成立" --> L3
    end
    subgraph R["返回新张量：-> Tensor，只挂了后端键"]
        direction TB
        R1["<b>追踪时调用</b><br/>• y = rms_norm(x, weight, 1e-5)<br/>• y 的形状、类型要有人推出来"]
        R2{"登记了 Fake 实现吗"}
        R3["<b>register_fake 登记的函数</b><br/>• 返回 FakeTensor #91;4, 4096#93; bf16<br/>• 追踪继续"]
        R4["<b>UnsupportedOperatorException</b><br/>• opcheck 的 test_faketensor 同样失败"]
        R1 --> R2
        R2 -- "是" --> R3
        R2 -- "否" --> R4
    end
    L ~~~ R
```

自定义算子的编译路径要能处理 Fake 张量。图的左边是 `_C::rms_norm`：它不用登记单独的 Fake 实现，因为它只改写 `result` 的数据，不改形状、类型等元数据，也没有返回值。PyTorch 2.14.0 的 `can_generate_trivial_fake_impl` 按图里的三条识别这类算子；FakeTensor 遇到它，直接返回 `None`，不执行真实 kernel，`result` 的元数据在调用前已经由调用者给定。

图的右边是返回新张量的算子：输出的形状和类型没人给定，必须有一个 Fake 实现把它推出来，通常用 `torch.library.register_fake` 登记。

在 macOS arm64、PyTorch 2.14.0 CPU 上把两边各试了一次：

- **左边**：用同样的 `Tensor! result`、`-> ()` 签名注册一个写入 RMSNorm 输出的 CPU 实现，不注册 Fake。`FakeTensorMode` 下调用返回 `None`，`torch.compile(backend="aot_eager", fullgraph=True, dynamic=True)` 的结果和参考实现一致，`opcheck` 的四项（本章第 6 节）都返回 `SUCCESS`；
- **右边**：把它改成返回张量、仍只注册 CPU 实现，Fake 调用和 `test_faketensor` 都报 `UnsupportedOperatorException`。用能处理 Fake 张量的 PyTorch 原语写成复合实现，则可以借用那些原语的 Fake 支持，不必单独登记。

### 6. 测试：比对与 `opcheck`

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：test_rms_norm 的两类检查：模型层的数值比对与 _C::rms_norm 的登记检查
flowchart TB
    IN["<b>参数化的一组输入</b><br/>• num_tokens 取 7、83、4096<br/>• hidden_size 取 8 到 8192 的六种<br/>• dtype 取 fp16、bf16、fp32；x 可以是不连续的切片<br/>• layer = RMSNorm(hidden_size)，weight 随机"]
    subgraph NUM["① 数值：同一个 x 走两条路"]
        direction LR
        A["<b>layer.forward_native(x)</b><br/>• PyTorch 原语写的版本"]
        B["<b>layer(x)</b><br/>• CustomOp 选中的 forward_cuda<br/>• 这个测试没设优先级表，最后落到的还是原语版本"]
    end
    CMP["<b>torch.testing.assert_close</b><br/>• atol = 1e-2，rtol = 1e-2，写在这个测试里"]
    OC["<b>② 登记：opcheck</b><br/>• 对象：torch.ops._C.rms_norm(out, x, weight, eps)<br/>• test_schema、test_autograd_registration<br/>• test_faketensor、test_aot_dispatch_dynamic"]
    IN --> NUM
    NUM -- "两个输出" --> CMP
    CMP -- "通过后" --> OC
```

`tests/kernels/core/test_layernorm.py` 里的 `test_rms_norm` 做图里的两类检查：

1. **数值**：同一组输入，经模型层的 `RMSNorm` 调用（`layer(x)`）的结果，和它的 `forward_native` 比。判定方法是第二章第 4 节的 atol、rtol，取值都是 1e-2，直接写在这个测试里。v0.35.0 里 `forward_cuda` 在非批不变模式下转调 `forward_native`，这个测试又没有设置第四章第 4 节讲的优先级表，所以两边最后跑的都是原语版本：这一项查的是模型层的转调没有接错。手写 kernel `_C::rms_norm` 自己的数值比对在 `tests/kernels/ir/test_layernorm.py`，见第五章；
2. **登记**：对 `torch.ops._C.rms_norm` 跑 `torch.library.opcheck`，四项检查全开。

`opcheck` 不拿输出和 RMSNorm 的数学参考实现对比；它检查登记是否合规，并比较同一算子在 eager 和编译下的结果。四项各查一样：

| 检查项 | 检查什么 | 挡住的错 |
|---|---|---|
| `test_schema` | 实际改写、输入输出是否共享存储，与 schema 的声明是否一致 | 改写了 `input` 却没标 `!`，编译器会把节点重排错 |
| `test_autograd_registration` | 对需要梯度的输入，求导规则是否正确登记；不验证梯度的数值 | 要支持训练却没登记求导规则 |
| `test_faketensor` | Fake 实现推出的元数据与真实输出是否一致 | 编译时推出的形状和运行时的对不上 |
| `test_aot_dispatch_dynamic` | 用动态形状走编译路径，并比较 eager 与编译的输出和适用时的梯度 | 追踪失败，或编译后行为与 eager 不一致 |

Table: torch.library.opcheck 的四项检查（PyTorch v2.14.0）

### 7. 交付：`.so`、wheel 与 stable ABI

从源码到 Python 里能调用 `torch.ops._C.rms_norm`，中间隔着构建和加载两段。用户机器上没有编译器也能用，是因为 vLLM 以 wheel 发布：wheel 是 Python 的二进制安装包（一个 zip），`pip install` 解开就能用，里面带着事先编好的 `.so`（Linux 的动态链接库，运行时由进程加载）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：_C::rms_norm 从源码到可调用的两段（构建期与运行时）
flowchart TB
    subgraph BUILD["构建期：打 wheel 时"]
        direction TB
        B1["<b>CMake 编译</b><br/>• csrc/layernorm_kernels.cu<br/>• csrc/torch_bindings.cpp 等"]
        B2["<b>vllm/_C_stable_libtorch.abi3.so</b><br/>• 打进 vLLM 的 wheel"]
        B1 -- "链接" --> B2
    end
    subgraph RUN["运行时：vLLM 进程启动"]
        direction TB
        R1["<b>vllm/platforms/cuda.py</b><br/>• 模块开头 import vllm._C_stable_libtorch"]
        R2["<b>.so 加载时的静态初始化</b><br/>• 执行 STABLE_TORCH_LIBRARY_FRAGMENT：登记 schema<br/>• 执行 STABLE_TORCH_LIBRARY_IMPL：挂上 CUDA 实现"]
        R3["<b>torch.ops._C.rms_norm 可以调用</b><br/>• Dispatcher 表里有了 CUDA 这一格"]
        R1 -- "dlopen" --> R2
        R2 -- "登记完成" --> R3
    end
    B2 -- "pip install 后在用户机器上" --> R1
```

**说明**：Python 代码里找不到 `_C.rms_norm` 的定义，它是在 `.so` 被导入的那一刻，由两个宏展开出的静态初始化代码登记进 Dispatcher 的。导入失败（比如 `.so` 和机器上的 PyTorch 对不上）时，`vllm/platforms/cuda.py` 开头那一行直接抛 `ImportError`，CUDA 平台加载不起来，进程在启动阶段就退出。

vLLM 的 `CMakeLists.txt` 里，CUDA 算子已经整体迁到一个叫 `_C_stable_libtorch` 的扩展里构建；旧的 `_C` 扩展的注释写着「ROCm only — CUDA ops migrated to _C_stable_libtorch」。迁移换来的是不随 PyTorch 版本重编，这要从 ABI 说起。

> [!NOTE] 背景：ABI 与 stable ABI
> **ABI**（Application Binary Interface，二进制接口）是编译好的代码之间的约定：函数的符号名、参数怎么传、对象的每个字段在第几个字节。C++ 把字段偏移直接编进调用方的机器码：扩展里调一次内联的取步长函数，`.so` 里留下的是「从对象地址 + 某个固定偏移处读数」的指令，不是字段名。libtorch 升级后只要类的布局变了，旧 `.so` 照样能加载，却读错位置。
>
> **stable ABI** 换一种访问方式：扩展只拿一个不透明句柄，读任何属性都调 libtorch 导出的 C 函数（`aoti_torch_get_strides` 等）。偏移写在 libtorch 自己的机器码里，跟着 libtorch 一起编；扩展只记函数名，PyTorch 承诺这组函数跨版本保留。
>
> 一个字段偏移的玩具例子（含实测的机器码和内存图）见[《C++ 在 AI-Infra（07）：与 Python 之间——pybind11、Python C API 与 ABI》第十章](/cpp-pybind11-python-c-api-and-abi.html#十abiname-mangling_glibcxx_use_cxx11_abiglibcxx_34x-与-manylinux)开头；libtorch stable ABI 的头文件、句柄和 C 函数见同篇[第九章第 3 节](/cpp-pybind11-python-c-api-and-abi.html#3-libtorch-stable-abipytorch-torchcsrcstable-的现状vllm-015-尚未使用)。

落到 vLLM 上：普通的 C++ 扩展直接用 libtorch 的 C++ 类（`at::Tensor` 等），要针对每个 PyTorch 版本各编一份；stable ABI 的扩展编一次，PyTorch 升级后不用重编。

![普通 C++ 扩展与 stable ABI 扩展对 libtorch 的依赖](/img/in-post/anatomy-of-an-operator-abi-stacks.svg)

**说明**：

- `rms_norm` 的 C++ 函数里有一句 `input.stride(-2)`。左边的写法里，它是 `at::Tensor` 的内联成员函数，编译时直接按 2.14 里 `TensorImpl` 的内存布局去读字段；PyTorch 2.15 只要调整了这个布局，旧 `.so` 读到的就是错的位置；
- 右边的写法里，同一句经过 `torch::stable::Tensor` 转成 `aoti_torch_get_strides(handle, &strides)`，一个 `extern "C"` 函数，布局由 libtorch 自己解释。`.so` 只记着这个函数名，PyTorch 承诺这组函数跨版本保留；
- 代价是每次取步长、取数据指针都多一次函数调用。这些调用都发生在 kernel 启动前的 CPU 上，次数等于 C++ 函数里取属性的次数，与张量大小无关。

vLLM v0.35.0 自己钉的是 PyTorch 2.14.0（`requirements/cuda.txt`）。`_C_stable_libtorch` 则是按 `TORCH_TARGET_VERSION` 为 2.11 编的：`CMakeLists.txt` 的注释写着只用 PyTorch 2.11 里就有的 C 接口，这个扩展「abi compatible with PyTorch >= TORCH_TARGET_VERSION」。钉的版本和扩展兼容的最低版本是两个数，交付这一层随工具链变化，变化的节奏和契约、实现都不一样。

注意命名空间仍然叫 `_C`：**交付方式换了，契约（`torch.ops._C.rms_norm` 这个名字和它的 schema）没有动，调用它的上层代码一行不用改**。

## 四、接进 vLLM：`CustomOp`

到这里，`_C::rms_norm` 在 H100 上已经能用了。但 vLLM 的模型代码并不直接调用 PyTorch 算子：`llama.py` 里写的是 `self.input_layernorm(hidden_states)`，`input_layernorm` 是一个 `RMSNorm` 层，`RMSNorm` 是 `CustomOp` 的子类。`CustomOp` 是 vLLM 放在模型层和 PyTorch 算子之间的一层，按平台分方法；SGLang 的 `BaseFusedOp` 是同类做法。第 1 节讲为什么要有这一层，第 2 节讲它的机制，第 3 节看 `RMSNorm` 的几个方法各写了什么、`CustomOp` 做不到什么，第 4 节讲 `forward_native` 里调用的 vLLM IR，第 5 节把一次调用经过的各层串起来。

### 1. 为什么要有 `CustomOp`

vLLM 的模型代码只有一份：`llama.py` 在 H100、AMD 的 MI300、x86 CPU、TPU 上是同一个文件。各种硬件手里的 kernel 却不一样。以 SwiGLU 的激活 `SiluAndMul`（算 `silu(x[:d]) * x[d:]`）为例。`LlamaMLP.forward` 里调用它的一行是 `x = maybe_fused_act_quant(self.act_fn, x, self.down_proj)`：下游的线性层 `down_proj` 没有登记输入的量化格式时（权重没量化的 Llama 3 8B 就是这样），这个函数直接返回 `self.act_fn(x)`。这一次 `self.act_fn(x)` 在 v0.35.0 里落到这些地方：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：同一行模型代码、同一个 SiluAndMul 层，在不同平台和配置下落到不同的实现（vLLM v0.35.0）
flowchart LR
    M["<b>llama.py 里的一次调用</b><br/>• self.act_fn(x)，由 maybe_fused_act_quant 转调<br/>• 所有硬件共用这一份代码"]
    L["<b>SiluAndMul（CustomOp 的子类）</b><br/>• 构造时按配置和平台选一个方法"]
    P1["<b>H100、MI300、Intel GPU</b><br/>• forward_cuda（ROCm、XPU 的方法转调它）<br/>• torch.ops._C.silu_and_mul，手写 kernel"]
    P2["<b>x86 CPU</b><br/>• forward_cpu<br/>• 转调 forward_native：PyTorch 原语"]
    P3["<b>TPU</b><br/>• forward_tpu，用基类的默认<br/>• 转调 forward_native：PyTorch 原语"]
    P4["<b>外部平台插件</b><br/>• forward_oot，或用 register_oot 把整个类换掉<br/>• 插件自己的 kernel"]
    P5["<b>任何平台，开编译时（vLLM 默认）</b><br/>• custom_ops 默认 none，不启用<br/>• forward_native，交给 Inductor 融合"]
    M --> L
    L -- "启用，按平台" --> P1
    L -- "启用，按平台" --> P2
    L -- "启用，按平台" --> P3
    L -- "启用，按平台" --> P4
    L -- "不启用" --> P5
```

**说明**：`CustomOp` 存在，是为了下面三件事：

- **一份模型代码跑在多种硬件上，平台判断只写一处**：`torch.ops._C.silu_and_mul` 只在 CUDA、ROCm、XPU 和 CPU 的构建里有，TPU 上调它直接报错。没有 `CustomOp`，每个层、每个模型文件都要自己写一串「是哪个平台」的 `if`。`CustomOp` 把这串判断收进基类的一个函数（下一节的 `dispatch_forward`），层只管写 `forward_cuda`、`forward_cpu` 这些方法，没写的方法由基类兜底：ROCm 默认用 `forward_cuda`，CPU、XPU、TPU、外部平台默认用 `forward_native`；
- **每个层都带一份 PyTorch 原语写的 `forward_native`**：没有 kernel 的平台用它；开编译时也故意用它，让 Inductor 看见原语、和前后的运算融合（`custom_ops` 默认 `none` 就是这个用意，见下一节的表）；
- **硬件厂商不改 vLLM 的代码就能换实现**：外部平台插件（例如昇腾的 vllm-ascend）用 `register_oot` 把某个层的类整个换成自己的，或者实现 `forward_oot`，vLLM 的模型代码一行不动。

这件事看着像 PyTorch Dispatcher 的活（按设备选函数），但选的依据不同。x86 CPU 的构建里也有 `_C.silu_and_mul`，CPU 那一格并不空，vLLM 却只在 POWERPC 的 CPU 上用它，其余 CPU 走原语（`SiluAndMul.forward_cpu`）；开编译时更是故意不用 kernel。这些是 vLLM 按平台和配置定的策略，「张量在哪个设备上」回答不了；外部平台要换的也常常是整个层（层里持有的参数、调用的几个算子），不只是一个算子。

### 2. `CustomOp` 的机制：注册、构造时选方法、调用

模型里的 `RMSNorm`、`SiluAndMul` 这些层都是 `CustomOp` 的子类。v0.35.0 的 `vllm/` 下一共 46 个：44 个继承 `vllm/model_executor/custom_op.py` 里的 `CustomOp`，另外 2 个在 `vllm/model_executor/hw_agnostic/` 下，继承的是那个目录自己的一个同名基类（见下面的说明）。一个子类给每个平台写一个方法（`forward_cuda`、`forward_hip`、`forward_cpu` 等），再写一个用 PyTorch 原语的 `forward_native`；从注册到被调用分三步，用 H100 上的 `SiluAndMul` 走一遍：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM 的 CustomOp 从注册、构造到调用的三步（H100 上的 SiluAndMul，不开编译）
flowchart TB
    subgraph R["① 注册：import 模块时，一次"]
        R1["<b>@CustomOp.register('silu_and_mul')</b><br/>• 给类记下名字 silu_and_mul<br/>• 把类登记进 op_registry"]
    end
    subgraph C["② 构造：建模型、创建这个层时，每个层一次"]
        direction TB
        C1["<b>__new__</b><br/>• 查 op_registry_oot：外部平台用 register_oot 换过这个类吗<br/>• 换过就构造替换的类"]
        C2{"dispatch_forward：custom_ops 启用它吗"}
        C3["<b>不启用：forward_native</b><br/>• PyTorch 原语，留给编译器融合"]
        C4{"启用：当前是哪个平台"}
        C5["<b>CUDA：forward_cuda</b><br/>• ROCm 是 forward_hip，CPU 是 forward_cpu<br/>• XPU、TPU、外部平台各有一个"]
        C6["<b>self._forward_method</b><br/>• 选中的方法存在这里"]
        C1 --> C2
        C2 -- "否" --> C3
        C2 -- "是" --> C4
        C4 --> C5
        C3 --> C6
        C5 --> C6
    end
    subgraph K["③ 调用：每次前向"]
        direction TB
        K1["<b>forward(x)</b><br/>• 直接调 self._forward_method(x)<br/>• 不再判断平台"]
        K2["<b>SiluAndMul.forward_cuda</b><br/>• torch.empty 分配输出<br/>• 调 torch.ops._C.silu_and_mul"]
        K1 --> K2
    end
    R1 --> C1
    C6 --> K1
```

**说明**：

- **① 注册**：`CustomOp.register` 是一个类装饰器，只做登记，不涉及平台；
- **② 构造时先查替换、再选方法**：`__new__` 先查 `op_registry_oot`，看{% include tip.html text="外部平台（OOT）" tip="Out-of-Tree：不在 vLLM 主仓库里、以独立 Python 包发布的硬件适配，例如昇腾的 vllm-ascend。它可以用 CustomOp.register_oot 把某个层整类换成自己的实现；平台判断里的 is_out_of_tree 和 forward_oot 也是给它用的。" url="/hardware-abstraction-and-portability.html#五out-of-tree-插件架构把新硬件放到主仓库之外" %}有没有把这个类整个换掉。H100 上没有外部平台，构造的就是 `SiluAndMul` 本身。之后选方法：选择发生在 `CustomOp.__init__` 里，一个层实例只选一次。先问配置：`custom_ops` 以 `all` 或 `none` 打底，再用 `+silu_and_mul`、`-silu_and_mul` 单独打开或关掉某一个。不开编译时默认是 `all`，开编译（Inductor）时默认是 `none`，原因是关掉的算子走 `forward_native`，交给 Inductor 去融合。vLLM 默认开编译（见下面的提示），所以默认配置下选中的是 `forward_native`。启用了再按平台走一串 `if/elif`；
- **③ 调用时不再选**：`forward` 只有一行，直接调构造时存下的方法；
- 选中 `forward_cuda` 之后，真正干活的是第三章那种 PyTorch 算子：`SiluAndMul.forward_cuda` 分配好输出，调 `torch.ops._C.silu_and_mul`，再经过 PyTorch 的 Dispatcher 落到 CUDA 那一格；
- **另一套 `CustomOp`**：`vllm/model_executor/hw_agnostic/` 下有一个同名的 `CustomOp` 基类和它的两个子类（`RMSNorm`、`SiluAndMul`），带自己的一张 `op_registry_oot`。环境变量 `VLLM_USE_HW_AGNOSTIC=1` 打开时，[Transformers 建模后端](# "tip: vLLM 加载模型的一条路径：不用 vLLM 自己重写的模型文件，直接复用 Hugging Face Transformers 里的模型定义。")从这里取层；`llama.py` 这类 vLLM 自己实现的模型不受影响，用的仍是 `vllm/model_executor/layers/` 下的类。外部平台想两条路径都换掉，按 `docs/design/custom_op.md` 的写法，先用 `hw_agnostic.resolve(...)` 取到类，再调这个类的 `register_oot`。

> [!NOTE] 背景：vLLM 默认开编译
> vLLM v0.35.0 的优化级别默认是 O2（`VllmConfig.optimization_level`）：模型用 `torch.compile` 编译（编译模式 `VLLM_COMPILE`，后端 Inductor），还录 CUDA Graph。部署者加 `--enforce-eager` 或 `-O0` 才不编译：编译模式变成 `NONE`，也不录 CUDA Graph。本文说「开编译」就是这个默认配置，「不开编译」指加了 `--enforce-eager` 的配置。
>
> `custom_ops` 写在编译配置里，例如 `--compilation-config '{"custom_ops": ["none", "+rms_norm"]}'` 只打开 RMSNorm 的平台实现。开不开编译时各项默认值怎样翻转、开编译时融合由谁来做、O0 到 O3 各打开什么、`--enforce-eager` 与 `-O0` 差在哪，见[《大模型推理系统揭秘（06）：GPU 执行：如何让每个 Token 算得更快？》](/gpu-execution-kernels-and-graphs.html#4-编译期融合开编译时由-pass-在图上换成融合-kernel)的「编译期融合」一节；算子这一层另有两个随它翻转的默认值（torch wrap、优先级表），本章第 5 节汇总成一张表。

② 的源码，平台判断就是一串 `if/elif`：

```python title="vllm/model_executor/custom_op.py：CustomOp.dispatch_forward（v0.35.0，节选）"
def dispatch_forward(self, compile_native: bool):
    # NOTE(woosuk): Here we assume that vLLM was built for only one
    # specific backend. Currently, we do not support dynamic dispatching.
    ...
    enabled = self._enforce_enable or self.enabled()
    ...
    if not enabled:
        return self.maybe_compile(self.forward_native, enable=compile_native)

    if current_platform.is_rocm():
        return self.forward_hip
    elif current_platform.is_cpu():
        return self.forward_cpu
    elif current_platform.is_tpu():
        return self.forward_tpu
    elif current_platform.is_xpu():
        return self.forward_xpu
    elif current_platform.is_out_of_tree():
        return self.forward_oot
    else:
        return self.forward_cuda
```

节选省略了把启用与否记进 `compilation_config` 的几行。源码注释写明了这种做法的前提：一个 vLLM 只为一种后端构建，不做动态分发。

同一个 H100，不同配置下 `SiluAndMul` 选中的方法：

| 配置 | `custom_ops` | 选中的方法 | 最终调用 |
|---|---|---|---|
| 不开编译（`--enforce-eager`） | 默认 `all` | `forward_cuda` | `torch.ops._C.silu_and_mul`，一个手写 kernel |
| 开编译（vLLM 默认） | 默认 `none` | `forward_native` | `F.silu(x[..., :d]) * x[..., d:]`，由 Inductor 和前后的运算融合 |
| 开编译，部署者写了 `+silu_and_mul` | `none,+silu_and_mul` | `forward_cuda` | 手写 kernel，编译图里是一个不透明的调用 |

Table: H100 上 SiluAndMul 在三种配置下选中的方法（vLLM v0.35.0）

**SGLang 的同类做法**：SGLang v0.5.18 的 `RMSNorm` 继承 `BaseFusedOp`，也是按平台分方法，外层多了几样：环境变量 `SGLANG_FORCE_FUSED_OP_BACKEND` 可以全模型强制走某个后端（比如 `native`，用来排查数值），可以按 `priority` 挑后端，`enable_fused_op_trace` 能记下每次调用走了哪条路径。`RMSNorm` 在 CUDA 上仍落到 `forward_cuda`，方法体里用 `if` 在 `sgl_kernel` 的 `rmsnorm`、`fused_add_rmsnorm`、批不变 kernel 和 `forward_native` 之间挑，外层看不到这一层的选择。ROCm 上没开 AITER 时，它直接调 vLLM 的 `torch.ops._C.rms_norm`：PyTorch 算子这一层确实与引擎无关。

### 3. `RMSNorm` 的几个方法各写了什么

`RMSNorm` 用 `@CustomOp.register("rms_norm")` 注册，自己写了 `forward_native`、`forward_cuda`、`forward_xpu` 三个方法，其余平台用基类的默认。

```python title="vllm/model_executor/layers/layernorm.py：RMSNorm.forward_cuda（v0.35.0，节选）"
def forward_cuda(self, x, residual=None):
    # !ref bi
    if envs.VLLM_BATCH_INVARIANT:
        ...
        return rms_norm_batch_invariant(
            x,
            self.weight.data if pass_weight else None,
            self.variance_epsilon,
            residual=residual,
        )

    # !ref to-native
    return self.forward_native(x, residual)
```

**说明**：

- [第一个分支](#bi)只管{% include tip.html text="批不变模式" tip="环境变量 VLLM_BATCH_INVARIANT=1 打开：同一个请求的输出不随它和哪些请求拼成一个 batch 而变，逐位相同。做法是换成规约顺序固定的 kernel，代价是变慢。" url="/shared-memory-reduction-and-softmax.html#十一批不变规约顺序与-batch-组成" %}：打开时调 `rms_norm_batch_invariant`；
- 其余情况[转调 `forward_native`](#to-native)。方法体里没有出现 `torch.ops._C.rms_norm`；
- 第二个参数 `residual` 是可选的：Llama 解码层在第二次归一化之前要先加残差，模型代码写成 `self.input_layernorm(hidden_states, residual)`，把「加残差」和归一化合成一次调用。本文只跟不带 `residual` 的调用。

| 方法 | 写在哪 | 做什么 |
|---|---|---|
| `forward_native` | `RMSNorm` | 调 `ir.ops.rms_norm`（下一节）<br/>传了 `residual` 时调带残差相加的 `ir.ops.fused_add_rms_norm` |
| `forward_cuda` | `RMSNorm` | 批不变模式打开：调 `rms_norm_batch_invariant`<br/>否则：转调 `forward_native` |
| `forward_xpu` | `RMSNorm` | 批不变模式打开且传了 `residual`：直接调带残差版本的参考实现<br/>否则：转调 `forward_cuda` |
| `forward_hip` | 基类 `CustomOp` | 转调 `forward_cuda` |
| `forward_cpu`、`forward_tpu`、`forward_oot` | 基类 `CustomOp` | 转调 `forward_native` |

表：RMSNorm 各平台方法的出处与内容（vLLM v0.35.0）

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：RMSNorm 在各平台上选中的方法与最后走到的地方（vLLM v0.35.0，不带 residual）
flowchart LR
    D{"custom_ops 启用 rms_norm 吗"}
    PL{"当前是哪个平台"}
    C["<b>CUDA：forward_cuda</b><br/>• RMSNorm 自己写的"]
    H["<b>ROCm：forward_hip</b><br/>• 基类的默认"]
    X["<b>XPU：forward_xpu</b><br/>• RMSNorm 自己写的"]
    P["<b>CPU、TPU、外部平台</b><br/>• forward_cpu、forward_tpu、forward_oot<br/>• 基类的默认"]
    B["<b>rms_norm_batch_invariant</b><br/>• 批不变模式用的实现"]
    N["<b>forward_native</b><br/>• 调 ir.ops.rms_norm"]
    D -- "是：不开编译时的默认" --> PL
    D -- "否：开编译时的默认" --> N
    PL --> C
    PL --> H
    PL --> X
    PL --> P
    H -- "转调" --> C
    X -- "转调" --> C
    C -- "VLLM_BATCH_INVARIANT 打开" --> B
    C -- "其余情况" --> N
    P -- "转调" --> N
```

**说明**：

- **选中的方法在构造时就定了**（上一节的 ②）：ROCm 上存进 `self._forward_method` 的是 `forward_hip`，CPU 上是 `forward_cpu`，之后每次前向直接调它；
- **各条路最后都汇到 `forward_native`**，例外只有批不变模式。v0.35.0 的 `RMSNorm` 在 `CustomOp` 这一层没有直接调手写 kernel，这和上一节的 `SiluAndMul` 不同：`SiluAndMul.forward_cuda` 里就是 `torch.ops._C.silu_and_mul`；
- **`forward_native` 里也不是一串原语**，而是又一次调用 `ir.ops.rms_norm`。手写 kernel 还是原语，是在那里面选的，下一节讲。

`CustomOp` 管的是「这个层在这个平台上走哪个方法」。下面三件事它不管：

1. **同一个平台上的多个实现**。H100 上能算 RMSNorm 的有两个：`_C::rms_norm` 这个手写 kernel，和第二章那七行 PyTorch 原语；Blackwell 上还有外部插件 [oink](# "tip: 另装的一个 Python 包，在 vLLM 启动时往 PyTorch 里注册自己的算子，其中有 RMSNorm 的 kernel。") 的 kernel，AMD 的 GPU 上还有 [AITER](# "tip: AI Tensor Engine for ROCm，AMD 为 ROCm 提供的高性能算子库。") 库的 kernel。`CustomOp` 一个平台只有一个方法，同一平台上想在几个实现之间选（比如 `_C::rms_norm` 要求 `weight` 和输入是同一种数据类型，不一致时要退回原语），要么在方法体里写 `if`，要么再加一层。`forward_cuda` 里的批不变分支是前一种写法；v0.35.0 的 RMSNorm 在几个 kernel 之间选，用的是后一种，见下一节。PyTorch 的 Dispatcher 在这里同样帮不上：第三章第 3 节说过，一个键上只挂一个实现，这几个实现处理的都是 GPU 上的张量，只能往 `CUDA` 这一格放；
2. **编译器要什么**。`custom_ops` 打开，编译出的图里是一个看不进去的 kernel 调用；关掉，图里是一串原语，没有一个代表整个算子的节点。编译器对一个算子的这两个要求，以及 vLLM 怎样同时满足，见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#四与编译器的接口)的「与编译器的接口」一章；
3. **「对」的定义**。`forward_native` 是现成的基准，但允许差多少没有和算子写在一起，由测试给（第五章）。

### 4. `forward_native` 里的 `ir.ops.rms_norm`：vLLM IR 的思想

上一节的 `RMSNorm.forward_native` 没有直接写公式，而是调了一个函数：

```python title="vllm/model_executor/layers/layernorm.py：RMSNorm.forward_native（v0.35.0，节选）"
def forward_native(self, x, residual=None):
    if residual is None:
        # !ref ir-call
        return ir.ops.rms_norm(
            x,
            self.weight.data if self.pass_weight else None,
            self.variance_epsilon,
            self.variance_size_override,
        )
```

[`ir.ops.rms_norm`](#ir-call) 属于 vLLM IR（`vllm/ir/`）。它在模型层和各家 kernel 之间又加了一层，想法有三条：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：vLLM IR 的三条想法：一份参考实现当语义，各家实现登记在它名下，优先级表取第一个能用的（v0.35.0）
flowchart LR
    L["<b>RMSNorm.forward_native</b><br/>• 调 ir.ops.rms_norm"]
    subgraph IR["IR 算子 rms_norm"]
        direction TB
        R["<b>① 参考实现</b><br/>• vllm/ir/ops/layernorm.py<br/>• 只用 PyTorch 原语写<br/>• 它就是这个算子的语义"]
        P["<b>③ 优先级表</b><br/>• CUDA 不开编译：vllm_c、native<br/>• CUDA 开编译：native<br/>• 从前往后取第一个能用的"]
    end
    subgraph IMPL["② 登记在它名下的实现"]
        direction TB
        I1["<b>native</b><br/>• 就是参考实现"]
        I2["<b>vllm_c</b><br/>• 调 torch.ops._C.rms_norm"]
        I3["<b>oink、aiter</b><br/>• 外部库的 kernel"]
    end
    L --> P
    P --> I1
    P --> I2
    P -.-> I3
    I2 --> K["<b>第三章做的 PyTorch 算子</b><br/>• Dispatcher 按设备找到 CUDA kernel"]
```

**说明**：

1. **语义和实现分开**。`vllm/ir/ops/layernorm.py` 里有一个只用 PyTorch 原语写的 `rms_norm` 函数（转成 float32、平方、求均值、乘 `rsqrt`、乘权重、转回原类型）。它既是能跑的实现（名字叫 `native`），也是「这个算子应该算出什么」的定义，别的实现都拿它当基准；
2. **各家实现登记在算子名下**。`vllm/kernels/vllm_c.py` 用 `@ir.ops.rms_norm.register_impl("vllm_c", …)` 登记一个实现，函数体里调的就是第三章做的 `torch.ops._C.rms_norm`。登记时声明自己在哪些平台可用、能处理哪些参数；
3. **一张优先级表决定用哪个**。每个平台给一份有序的名单，调用时从前往后取第一个能用的。CUDA 上不开编译时是 `["vllm_c", "native"]`，开编译时只有 `["native"]`（`vllm/platforms/cuda.py` 的 `get_default_ir_op_priority`）。开编译时用参考实现的原因在[《算子的实现路线》](/operator-implementation-routes.html#三开编译时默认走参考实现的原因)里讲。

所以在 v0.35.0 里，RMSNorm 的一次调用实际经过三层：`CustomOp` 选方法，IR 选实现，PyTorch Dispatcher 选设备上的 kernel。

> [!WARNING] vLLM IR 已弃用
> 上游在 [PR #63371](https://github.com/vllm-project/vllm/pull/63371) 把 vLLM IR 标为弃用，`docs/design/vllm_ir.md` 顶部写明「Do not port new ops to vLLM IR」。该 PR 列出的后续步骤是把 IR 里的算子迁回 `CustomOp` 分发，再删除 `vllm/ir`。v0.35.0 里它还在，`rms_norm`、`fused_add_rms_norm`、RoPE 等五个算子仍然经过它。
>
> 写新算子时不要用这一层：平台的选择写在 `CustomOp` 的 `forward_*` 方法里（本章第 2、3 节）。

IR 的做法里有两条和这层代码无关，后面还会用到：

- **拿一份原语写的参考实现当基准**，别的实现都和它比。第五章的测试就是这么做的，`CustomOp` 的 `forward_native` 本来也是这个角色；
- **实现自己声明能力，选择的一方按顺序取第一个能用的**。低比特线性层的候选表、attention 后端的选择都是这个形状，见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

### 5. 一次调用怎样穿过三层：CustomOp、IR 算子、PyTorch Dispatcher

到这里出现了三种「选」：`CustomOp` 选方法（本章第 2 节），IR 选实现（本章第 4 节），PyTorch 的 Dispatcher 按 DispatchKey 选函数（第三章第 3 节）。它们是一层套一层的关系，一次调用从上往下依次经过。

走之前先讲一个开关：**torch wrap**。vLLM 给每个 IR 算子做出两样东西：一个 Python 对象 `ir.ops.rms_norm`（`vllm/ir/op.py` 里的 `IrOp`，模型层调的就是它），和一个同名的 PyTorch 算子 `torch.ops.vllm_ir.rms_norm`（Dispatcher 表里的一行，第三章第 3 节表格的第三行，各后端列填的都是 `IrOp._inner_call`）。torch wrap 决定调用 `ir.ops.rms_norm(...)` 时要不要**套上这层 PyTorch 算子的壳**：

```python title="vllm/ir/op.py：IrOp.__call__（v0.35.0）"
def __call__(self, *args, **kwargs) -> Any:
    if not _ENABLE_TORCH_WRAP:
        return self._inner_call(*args, **kwargs)

    return self.torch_op(*args, **kwargs)
```

**说明**：

- **不套壳**（`_ENABLE_TORCH_WRAP` 为假）：直接调 Python 函数 `_inner_call`，由它按优先级表选实现。PyTorch 完全不知道发生过一次 `rms_norm` 调用；
- **套壳**（为真）：调 PyTorch 算子 `torch.ops.vllm_ir.rms_norm`。调用先进 Dispatcher，Dispatcher 再到那一行的格子里找函数。PyTorch 知道这是一次 `vllm_ir::rms_norm` 调用，编译器追踪时才能把它记成图里的一个节点；
- **默认值**：worker 启动时按 `CompilationConfig.ir_enable_torch_wrap` 设一次（`vllm/v1/worker/worker_base.py`）。这个配置没写时，开编译（`VLLM_COMPILE` 模式加 Inductor 后端）就是真，否则是假（`vllm/config/vllm.py`）。配置项的文档给的理由：不开编译时省掉一次 PyTorch 分发的开销，开编译时让编译器看见这个算子；
- **worker 之外默认是开的**：`vllm/ir/op.py` 里 `_ENABLE_TORCH_WRAP` 的初值是 `True`，只有 worker 启动时才按配置改。单元测试这类不启动 worker 的代码，直接调 `ir.ops.rms_norm(...)` 也会套壳、经过 Dispatcher。

前面几节随「开不开编译」变化的默认值，合在一起是这样（H100，vLLM v0.35.0）：

| 默认值 | 不开编译（`--enforce-eager` 或 `-O0`） | 开编译（默认，O2） |
|---|---|---|
| 编译模式 | `NONE` | `VLLM_COMPILE`，后端 Inductor |
| CUDA Graph | 不录 | 录（`FULL_AND_PIECEWISE`） |
| `custom_ops`（本章第 2 节） | `all`：`RMSNorm` 选 `forward_cuda`，再转调 `forward_native` | `none`：`RMSNorm` 选 `forward_native` |
| torch wrap（本节） | 关：直接进 `_inner_call` | 开：`ir.ops.rms_norm` 经过 `torch.ops.vllm_ir.rms_norm` |
| `rms_norm` 的优先级表（本章第 4 节） | `vllm_c, native` | `native` |
| `rms_norm` 最后变成什么 | 每次调用选一次：`vllm_c` 接受就是手写 kernel，不接受就是原语逐个执行 | 参考实现的原语，由 Inductor 和前后的运算融成 Triton kernel |

Table: 开不开编译时算子这一层的默认值（H100，vLLM v0.35.0）

下图用 H100 上 Llama 第一层的 `input_layernorm` 把两列各走一遍，输入是第二章的 `[4, 4096]` bf16，`weight` 也是 bf16；左栏不开编译，右栏开编译：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：一次 rms_norm 调用怎样依次穿过 CustomOp、IR 算子、PyTorch Dispatcher 三层（H100，vLLM v0.35.0）
flowchart LR
    subgraph E["不开编译（--enforce-eager）：每次调用都走一遍"]
        direction TB
        E1["<b>模型代码</b><br/>• self.input_layernorm(x)"]
        E2["<b>CustomOp 层</b><br/>• RMSNorm.forward 调 _forward_method<br/>• 构造时已选定 forward_cuda"]
        E3["<b>forward_cuda → forward_native</b><br/>• 没开批不变模式<br/>• 转调 forward_native<br/>• forward_native 调 ir.ops.rms_norm"]
        E4["<b>IR 层：IrOp.__call__</b><br/>• torch wrap 关着（不开编译时的默认）<br/>• 直接进 _inner_call<br/>• 不经过 Dispatcher"]
        E5["<b>IR 层：按优先级表选实现</b><br/>• 优先级表 #91;vllm_c, native#93;<br/>• vllm_c 声明能处理这组参数<br/>• 选中 vllm_c"]
        E6["<b>vllm_c 这个实现的函数</b><br/>• torch.empty 分配输出<br/>• 调 torch.ops._C.rms_norm"]
        E7["<b>PyTorch Dispatcher</b><br/>• 按 CUDA 键找到 C++ 函数 rms_norm"]
        E8["<b>CUDA kernel</b><br/>• 4 行，4 个线程块"]
        E1 --> E2 --> E3 --> E4 --> E5 --> E6 --> E7 --> E8
    end
    subgraph G["开编译（默认）：选择在编译时做一次"]
        direction TB
        G1["<b>编译时：Dynamo 追踪模型</b><br/>• custom_ops 默认 none<br/>• CustomOp 层选 forward_native"]
        G2["<b>IR 层：IrOp.__call__</b><br/>• torch wrap 开着<br/>• 调 PyTorch 算子 torch.ops.vllm_ir.rms_norm"]
        G3["<b>图里留下一个 vllm_ir.rms_norm 节点</b><br/>• Dynamo 不进函数体<br/>• 用 Fake 实现推出输出形状"]
        G4["<b>AOTAutograd</b><br/>• 节点挂在 CompositeExplicitAutograd 上<br/>• 不拆开"]
        G5["<b>VllmIRLoweringPass</b><br/>• 拿 Fake 张量查同一张优先级表<br/>• 开编译时默认表 #91;native#93;<br/>• 节点换成参考实现的一串原语"]
        G6["<b>Inductor</b><br/>• 原语和前后的运算融成 Triton kernel"]
        G7["<b>运行时</b><br/>• 直接跑编译好的 kernel<br/>• 不再经过 CustomOp 和 IR 层"]
        G1 --> G2 --> G3 --> G4 --> G5 --> G6 --> G7
    end
    E ~~~ G
    classDef co fill:#e3f2fd,stroke:#1565c0
    classDef ir fill:#fff3e0,stroke:#b45309
    classDef pt fill:#e8f5e9,stroke:#2e7d32
    class E2,E3,G1 co
    class E4,E5,E6,G2,G3,G5 ir
    class E7,E8,G4,G6 pt
```

**说明**：

- **三层各选一次，各管一件事**（蓝色是 `CustomOp`，橙色是 IR，绿色是 PyTorch）：`CustomOp` 选「这个层用哪个方法」，按配置和平台，构造时选一次；IR 选「用哪个实现」，按优先级表和这一次的参数；Dispatcher 选「这个 PyTorch 算子在这种设备上用哪个函数」，按 DispatchKey。CUDA 上 `RMSNorm` 的 `CustomOp` 层只剩一个决定：批不变模式打开时改走 `rms_norm_batch_invariant`，其余都转进 IR 层；
- **两栏查的是同一张优先级表**：左栏每次调用时用真张量查，右栏的 lowering pass 在编译时用 Fake 张量查一次；
- **左栏不套壳**：IR 层根本不经过 PyTorch 的 Dispatcher，Dispatcher 只在最后 `_C.rms_norm` 那一站出现一次；
- **右栏的 lowering pass**：`VllmIRLoweringPass` 是 vLLM 插在 AOTAutograd 之后、Inductor 生成代码之前的一个 pass。lowering 指把高层的节点换成更底层的实现：对图里每个 `vllm_ir` 节点，它拿节点上记录的 Fake 张量按优先级表选出实现，再把这个实现的函数追踪成一段子图，换掉这个节点。选中的是默认表里的 `native`，换上的是参考实现的原语，Inductor 能把它们和前后的运算融在一起；部署者把表改成 `vllm_c, native` 时，换上的是 `torch.empty` 加一个 `_C.rms_norm` 调用，Inductor 看不进 `_C.rms_norm` 里面，融合在这里断开。替换前后的图见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#2-vllmirloweringpass-的替换)；
- **右栏套壳**：`torch.ops.vllm_ir.rms_norm` 这一行和 `CompositeExplicitAutograd` 才开始起作用，见下表；
- **`weight` 换成 fp32 时**（输入仍是 bf16）：左栏在选实现那一站，`vllm_c` 声明不接这组参数（它要求 `weight` 与输入是同一种数据类型），轮到表里的下一个 `native`，于是不再调 `_C.rms_norm`，而是逐个执行参考实现里的原语，每个原语各自经过 Dispatcher 的 CUDA 格。

`vllm_ir::rms_norm` 那一行的格子里填的是 `IrOp._inner_call`（第三章第 3 节的表）。「走到那一格」分两种情况，一种是那个函数真的被执行，一种是编译器只查了这一行有没有某种实现，函数本身不跑：

| | 情况一：用真张量调用 | 情况二：编译时追踪 |
|---|---|---|
| 什么时候发生 | 套壳并且传进去的是真张量：部署者在不开编译时手动打开 torch wrap；不启动 worker 的代码（单元测试）直接调 `ir.ops.rms_norm`；测试里对 `torch.ops.vllm_ir.rms_norm` 跑 `opcheck`；开编译但 lowering pass 没换掉这个节点（日志里有 `Failed to lower vLLM IR ops`），节点留到了运行时 | 开编译时 Dynamo 和 AOTAutograd 追踪模型，张量都是 Fake 张量 |
| Dispatcher 做什么 | 按 `x` 的 `CUDA` 键查 `vllm_ir::rms_norm` 那一行的 CUDA 格，取出 `IrOp._inner_call` 执行 | 推形状：调这个算子的 Fake 实现。决定拆不拆：AOTAutograd 的追踪器调 `func.decompose()`，它只找 `CompositeImplicitAutograd` 的实现（PyTorch `torch/_ops.py`），找不到就把算子整个记成一个节点 |
| `_inner_call` 执行吗 | 执行：按优先级表选出 `vllm_c`，`vllm_c` 再调 `_C.rms_norm`，Dispatcher 进第二次，落到 C++ 函数 | 不执行 |
| `CompositeExplicitAutograd` 起什么作用 | 给 IR 算子一个用真张量也能跑的入口，不管张量在哪个设备上都转回 vLLM 的选择逻辑；没有它，这一行没有任何函数可调 | 它不是 Implicit，没有可拆的实现，所以追踪器不拆，`vllm_ir.rms_norm` 节点一直留到 lowering pass |

Table: vllm_ir::rms_norm 的 CompositeExplicitAutograd 格在两种情况下的作用（vLLM v0.35.0）

在 vLLM 里不开编译（`--enforce-eager`）时，两种情况都不发生：torch wrap 关着，左栏那样直接调 `_inner_call`。默认开编译时只发生情况二，lowering pass 把节点换掉之后，运行时不再经过这一格。

v0.35.0 里 RMSNorm 仍然是「`CustomOp` + IR」两层：`RMSNorm` 是 `CustomOp` 的子类，保管 `weight`、`eps` 这些属于这一层的状态；选哪个实现交给 `forward_native` 里的 `ir.ops.rms_norm`。上游的方向是去掉 IR 这一层，由平台直接选 kernel：`vllm/config/kernel.py` 里优先级表配置项的文档写的是「Kernels will be selected by the platform, as for other custom ops」。`CustomOp` 和 `PluggableLayer`（`custom_op.py` 里的另一个基类：外部平台可以把整个类换掉，但不按平台分 `forward_*` 方法）的分工，见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#2-customopir-算子与-pluggablelayer-的分工)的「CustomOp、IR 算子与 PluggableLayer 的分工」一节；左栏每一站的源码在同篇的[「不开编译的路径」](/operator-runtime-and-troubleshooting.html#2-不开编译的路径)一节。

## 五、测试：和参考实现比对

> **一个新实现用什么证据证明它没算错？[^q2]**

第二章第 4 节定了「算对」的办法：指定原语写的那一份当基准，其他实现按数据类型的容忍度和它比。这个办法不挑哪一层代码：`CustomOp` 的 `forward_native`、IR 的参考实现，担的都是基准这个角色。

v0.35.0 里 RMSNorm 的测试在两个文件：`tests/kernels/core/test_layernorm.py`（第三章第 6 节）和 `tests/kernels/ir/test_layernorm.py`。后一个文件对登记在 `rms_norm` 名下的每个实现逐个检查，本章讲它查了哪几样、各挡什么错。

### 1. 每个实现和参考实现做的四项比对

`tests/kernels/ir/test_layernorm.py` 的 `test_impls` 用参数化把当前平台可用的每个实现（`native` 除外，它是基准）跑一遍：数据类型取 fp16、bf16、fp32 三种，token 数取 1、8、17、32、512、2048 六种，隐藏维度取 2048、4096、5120、7168、8192 五种（对应 Llama 3.2 1B、Llama 3 8B、Llama 4 Scout、DeepSeek V3、Llama 3 70B），epsilon 取 1e-6、1e-5 两种。在 H100 上可用的只有 `vllm_c`，参数化出 3 × 6 × 5 × 2 = 180 组。实现声明不接的参数组合会被跳过，不算失败；测试生成的输入 `vllm_c` 全部接受，所以这 180 组都真正执行。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：test_impls 对一个实现、一组参数做的四项比对
flowchart TB
    G["<b>一组参数化的输入</b><br/>• 由 num_tokens、hidden_size、dtype、epsilon 生成<br/>• 得到 x、weight、epsilon"]
    S{"这个实现接这组参数吗"}
    SK["<b>跳过这一组</b>"]
    C1["<b>① 和参考实现比</b><br/>• 输出与 native 的输出<br/>• 用这个算子、这个 dtype 的容忍度"]
    C2["<b>② 经过选择和直接调用比</b><br/>• 把优先级表设成 #91;这个实现, native#93; 后调用 ir.ops.rms_norm<br/>• 与直接调用这个实现的函数逐位相同"]
    C3["<b>③ 不支持的参数被拒绝</b><br/>• 传 variance_size=4 时，实现声明不接"]
    C4["<b>④ weight 为空等于全 1</b><br/>• 不传 weight 的输出<br/>• 与传全 1 的 weight 在容忍度内相同"]
    G --> S
    S -- "否" --> SK
    S -- "是" --> C1
    C1 --> C2
    C2 --> C3
    C3 --> C4
```

**说明**：

1. **和参考实现比**：同一组输入，这个实现的输出和 `native` 的输出用[第二章第 4 节](#4-什么样的输出算对atol-与-rtol)的容忍度比。第二章那个差一格的 1.8671875 就是在这里被判为通过的；
2. **经过选择和直接调用比**：两次结果要**逐位相同**（atol 和 rtol 都是 0），证明选择这一层只是转发，没有改动参数或结果；
3. **不支持的参数确实被拒绝**：`rms_norm` 有一个可选参数 `variance_size`（只用前几维求平方均值），登记的几个 kernel 都不支持它。这一项只断言实现对 `variance_size=4` 声明不接，位置参数和关键字参数各检查一次；不检查最后选中了谁；
4. **`weight` 为空的行为**：不传 `weight` 和传一个全 1 的 `weight` 结果要相同。

### 2. 参考实现自己的用例与 `opcheck`

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：test_impls 之外的两个用例：参考实现自己的性质与经过选择的 opcheck
flowchart LR
    subgraph NS["test_native_semantics：基准自己对不对"]
        direction TB
        N0["<b>输入</b><br/>• 4 个 token、hidden_size 为 8"]
        N1["<b>四条性质</b><br/>• 形状、数据类型、设备与输入一致<br/>• x 放大 2 倍，输出在容忍度内不变<br/>• 除掉 weight 后每行平方均值接近 1<br/>• weight 为空等于全 1"]
        N0 --> N1
    end
    subgraph OC["test_torch_opcheck：与编译器的接口"]
        direction TB
        O0["<b>实现的名单，写在测试里</b><br/>• vllm_c、aiter、native<br/>• 当前平台用不了的跳过：H100 上跳过 aiter"]
        O1["<b>把优先级表设成 #91;这个实现, native#93;</b>"]
        O2["<b>opcheck(torch.ops.vllm_ir.rms_norm, args)</b><br/>• 经过选择调用到这个实现"]
        O0 --> O1
        O1 --> O2
    end
    NS ~~~ OC
```

`native` 不进 `test_impls`，它是比对的基准，图的左边是它自己的用例。它自己的性质由 `test_native_semantics` 检查：输出的形状、数据类型、设备与输入一致，输入放大 2 倍输出在容忍度内不变（epsilon 不随输入放大，所以只是近似相等），除掉 `weight` 后每行的平方均值接近 1，`weight` 为空等于全 1。

图的右边 `test_torch_opcheck` 是另一个独立的用例：对 `vllm_c`、`aiter`、`native` 三个实现（平台不支持的跳过）各把优先级表设成「这个实现在前、`native` 在后」，经过选择对 `torch.ops.vllm_ir.rms_norm` 跑第三章第 6 节的 `torch.library.opcheck`。这三个名字是写在测试里的，新实现要自己加进去。这一项保护的是与编译器的接口：Fake 实现推出的形状和真实输出对不上，编译后的图就会出错。

### 3. 三类检查各挡一种错

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：几种实现错误分别被哪一项检查挡住
flowchart LR
    E1["<b>kernel 在 bf16 里累加平方和</b>"]
    E2["<b>选择这一层没有原样转发参数</b>"]
    E3["<b>能力声明漏了 variance_size</b>"]
    E4["<b>weight 为 None 时漏了分支</b>"]
    E5["<b>Fake 推出的元数据和真实输出对不上</b>"]
    C1["<b>① 和参考实现比</b><br/>• 差值超出容忍度"]
    C2["<b>② 经过选择和直接调用比</b><br/>• 两次结果不是逐位相同"]
    C3["<b>③ 不支持的参数被拒绝</b><br/>• 对 variance_size=4 声明了能接"]
    C4["<b>④ weight 为空等于全 1</b><br/>• 两次结果超出容忍度"]
    C5["<b>opcheck 的 test_faketensor</b>"]
    E1 --> C1
    E2 --> C2
    E3 --> C3
    E4 --> C4
    E5 --> C5
    classDef num fill:#e8f5e9,stroke:#2e7d32
    classDef cap fill:#fff3e0,stroke:#b45309
    classDef comp fill:#e3f2fd,stroke:#1565c0
    class C1,C4 num
    class C2,C3 cap
    class C5 comp
```

**一个新实现只要登记上、在当前平台可用，测试矩阵中它接受的组合就自动进入这四项比对**；矩阵以外的参数仍需另写用例。

图里左边是写实现时容易犯的错，右边是挡住它的那一项，按颜色分成三类：

- **数值比对**（①、④，绿色）挡算错。例如参考实现先把输入转成 fp32 再求平方均值；kernel 如果直接在 bf16 里累加，bf16 只有 8 位有效位，逐个累加 4096 个 1，加到 256 就不再增长（256 + 1 舍入回 256），平方均值差出 16 倍，在 ① 露出来；
- **对选择这一层的断言**（②、③，橙色）分别检查经过选择的结果与直接调用是否一致，以及能力声明是否拒绝了不支持的参数；
- **`opcheck`**（蓝色）挡编译期推出的形状、类型与真实输出不一致。

这三类与中间有没有 IR 这一层无关。只用 `CustomOp` 的算子，数值比对和 `opcheck` 两类同样要有，第三章第 6 节的 `test_rms_norm` 做的就是这两类；中间一类查的是选择，模型层和 kernel 之间有几层选择，就各查一次。

在装了 vLLM 开发环境的 GPU 机器上，这个文件的全部用例用一条命令运行：

```bash title="运行 rms_norm 与 fused_add_rms_norm 的测试"
pytest tests/kernels/ir/test_layernorm.py
```

## 六、别的算子多交什么

RMSNorm 交的这六样（契约、实现、选择、与编译器的接口、测试、交付）是每个算子都要交的：契约是第二章的公式和容忍度，实现是第三章的 kernel 和第四章的 `forward_native`，选择是 `CustomOp` 的 `forward_*` 方法，与编译器的接口是 schema 和 Fake 实现，测试在第五章，交付是 `.so` 和 wheel。别的算子因为绑了别的东西，要在这上面多交几样：

| 算子 | 绑什么 | 在 RMSNorm 的基础上多交的 | 哪一篇讲 |
|---|---|---|---|
| 低比特线性层 | 权重的内存布局 | 读懂权重格式<br/>加载后把权重重排成 kernel 要的布局<br/>声明能处理哪些格式和位宽 | [《低比特线性层》](/low-bit-linear-layer-operators.html) |
| attention 后端 | 跨步存在的 KV cache | 对 KV cache 的布局和块大小提的要求<br/>每步的写入和读取<br/>把公共元数据加工成 kernel 要的每步元数据<br/>CUDA Graph 能支持到哪一级 | [《attention 后端与 KV cache》](/attention-backends-and-kv-cache-operators.html) |
| MoE 层 | 专家权重布局、跨卡通信、本步 token 数 | 路由、分发、专家计算、合并各段的接口<br/>各段怎样拼装<br/>按 GPU 型号调好的分块参数 | [《MoE 层》](/moe-layer-operators.html) |
| all-reduce、采样 | 本步的消息大小、请求参数 | 每个实现一个「这个输入我接不接」的判断，调用时逐个问 | [《每步动态选择的算子——all-reduce 与采样》](/per-step-selected-operators-all-reduce-and-sampling.html) |
| 训练算子 | autograd 图里为反向保存的张量 | 反向怎么算<br/>为反向保存哪些张量<br/>重计算时能否原样重放 | [《带反向的算子》](/operators-with-backward.html) |

表：各类算子在 RMSNorm 的基础上多交的东西

**说明**：

- 表里每一行，「绑什么」决定了「多交什么」：绑权重布局就得交重排权重的代码，绑 KV cache 就得把 cache 的形状一起定下来；
- 它也决定了用哪个实现最晚什么时候定：RMSNorm 什么都不绑，构造模型层时定就行；线性层的权重一旦重排就不能换 kernel，所以在加载时定；all-reduce 要看这一步的消息有多大，只能到调用时定。总纲的[「这些算子为什么不能用同一套办法接」](/operator-development-from-kernel-to-engine.html#这些算子为什么不能用同一套办法接)一节有完整的表。

### 1. 训练侧的算子多交一个反向

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：同一个 RMSNorm 在训练与推理里：训练多一个 rstd 输出、一条求导规则、一个反向 kernel
flowchart LR
    subgraph TR["训练：PyTorch 的 _fused_rms_norm"]
        direction TB
        T1["<b>前向</b><br/>• 输出 y：#91;4, 4096#93;<br/>• 输出 rstd：每行一个 fp32，共 16 字节"]
        T2["<b>autograd 存下来</b><br/>• input、weight、rstd"]
        T3["<b>反向 _fused_rms_norm_backward</b><br/>• 求导规则把 rstd 作为 result1 传进来<br/>• 不用重读 x、不用再规约"]
        T1 --> T2
        T2 --> T3
    end
    subgraph IF["推理：vLLM 的 rms_norm"]
        direction TB
        F1["<b>前向</b><br/>• 输出 y：#91;4, 4096#93;<br/>• 只有这一个输出"]
        F2["<b>什么都不存</b><br/>• 没有求导规则，不做反向"]
        F1 --> F2
    end
    TR ~~~ IF
```

前面各章都是推理侧。PyTorch 自己也有 RMSNorm，它面向训练。图里是同一个 `[4, 4096]` 输入在两边的差别：训练的前向多交一个 `rstd`，autograd 把它存下来，留给反向用；推理的前向算完就结束。

六样东西在 PyTorch v2.14.0 里各有对应物：

| 组成部分 | PyTorch v2.14.0 | vLLM v0.35.0 |
|---|---|---|
| 契约 | `native_functions.yaml` 的 2585 个 schema 条目<br/>`derivatives.yaml` 的 688 条求导规则<br/>`tags.yaml` 的标签（193 个条目带 [`core`](# "tip: core 标签标出 core ATen 算子集：编译器后端只需支持的一小组基础算子，其余算子都能分解成它们。")） | 原语写的参考实现<br/>`STABLE_TORCH_LIBRARY_FRAGMENT` 里的 schema 字符串 |
| 实现 | `aten/src/ATen/native/` 下各设备的 kernel<br/>cuBLAS、cuDNN 调用<br/>`CompositeImplicitAutograd` 的组合实现 | `csrc/` 下的 CUDA kernel<br/>`vllm/kernels/` 下包着各家 kernel 的 Python 函数 |
| 选择 | Dispatcher（按 DispatchKey）<br/>cuBLAS、cuDNN 内部的启发式 | `CustomOp`、IR 优先级表（已弃用）、[`choose_mp_linear_kernel`](# "tip: vLLM 给量化权重的线性层选 kernel 的函数：按 GPU 的 compute capability 和量化格式，在本平台的候选 kernel 列表里取第一个能实现的。") |
| 与编译器的接口 | Meta / Fake 实现<br/>[decomposition 表](# "tip: 算子到分解函数的对照表：编译时把一个算子换成用更基础的算子写成的版本，见第三章第 3 节的提示块。")<br/>core ATen 算子集 | Fake 实现<br/>`VllmIRLoweringPass`<br/>编译缓存键 |
| 测试 | [OpInfo](# "tip: PyTorch 测试用的算子描述库：每个算子一条记录，带样例输入的生成函数、支持的数据类型等，各类测试按它自动生成用例。") 测试数据库<br/>`torch.library.opcheck`、[`gradcheck`](# "tip: 用有限差分数值地验证求导规则算出的梯度对不对。") | `vllm/ir/tolerances.py` 的容忍度表<br/>`tests/kernels/` |
| 交付 | 按 CUDA 版本分别构建的 wheel<br/>`torch/csrc/stable/` 的 stable ABI | `_C_stable_libtorch` 扩展 |

Table: 六样东西在 PyTorch 与 vLLM 里的对应物

两边的重心不同，看 PyTorch 自己的 RMSNorm 就清楚，图里 `rstd` 和反向 kernel 的出处在这两个文件里：

```yaml title="aten/src/ATen/native/native_functions.yaml 与 tools/autograd/derivatives.yaml：_fused_rms_norm（v2.14.0，节选）"
# native_functions.yaml
- func: _fused_rms_norm(Tensor input, int[] normalized_shape,
    Tensor? weight, float? eps) -> (Tensor, Tensor)
  dispatch:
    CUDA: _fused_rms_norm_cuda
    MPS: _fused_rms_norm_mps
    XPU: _fused_rms_norm_xpu
    CompositeImplicitAutograd: rms_norm_composite

# derivatives.yaml
- name: _fused_rms_norm(Tensor input, int[] normalized_shape,
    Tensor? weight, float? eps) -> (Tensor, Tensor)
  input, weight: "... _fused_rms_norm_backward(grads[0], input,
    normalized_shape, result1, weight, grad_input_mask) ..."
```

两处签名和求导公式在源文件里各占一行，这里为了排版折成两行（YAML 的普通标量可以跨行，含义不变）；`derivatives.yaml` 的求导公式很长，节选只留了用到的部分。

**说明**：

- PyTorch 的 `_fused_rms_norm` 返回**两个**张量：归一化的结果，和每一行的 `rstd`（平方均值加 epsilon 后开方的倒数）。第二个输出不是给调用者用的，是存下来留给反向 `_fused_rms_norm_backward` 用的（求导规则里的 `result1`）；
- vLLM 的 `rms_norm` 只返回一个张量，没有求导规则，也不保存任何东西：推理不做反向。

为什么反向要 `rstd`：训练时要算损失对输入的梯度。记 $$r = 1/\sqrt{\frac{1}{n}\sum_j x_j^2 + \epsilon}$$（就是 `rstd`），$$g_i$$ 是从后面传回来的、损失对 $$y_i$$ 的梯度，对 $$y_i = x_i \, r \, w_i$$ 求导得到

$$\frac{\partial L}{\partial x_i} = r \, w_i \, g_i - \frac{r^3}{n} \, x_i \sum_{j=1}^{n} w_j \, g_j \, x_j$$

两项里都有 $$r$$。前向已经算过它，存下来每行只要一个 fp32，`[4, 4096]` 的输入一共 4 个数、16 字节；不存的话，反向要把 `x` 整个再读一遍（32 KiB）、再做一次规约。**这是训练侧算子契约比推理侧多出来的典型东西：为反向多交一个输出**。

PyTorch 的契约是几百万用户代码依赖的公共接口，每个算子要有 schema、别名标注、求导规则和标签，契约这一样最重；选择交给 DispatchKey 机械地完成，最薄。推理引擎正相反：契约多是内部接口（`torch.ops._C.*` 不对外承诺），选择最厚。

同一个 RMSNorm，训练要多出一个输出、一条求导规则和一个反向 kernel。训练侧还要多出哪些东西（两种求导规则的写法、为反向保存的张量占多少内存、重计算对算子的要求），是本系列[《带反向的算子》](/operators-with-backward.html)一篇的内容。

### 2. 缺一步会怎样

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：缺了哪一样，会在加实现、换平台、开编译、升版本中的哪个时候暴露
flowchart LR
    M1["<b>契约没有参考实现</b>"]
    M5["<b>测试不成体系</b>"]
    M2["<b>选择写进了实现</b>"]
    M3["<b>选择写进了模型代码</b>"]
    M4["<b>实现绕过编译器接口</b>"]
    M6["<b>交付绑死版本</b>"]
    E1["<b>加一个实现时</b><br/>• 只能和老 kernel 对拍<br/>• 阈值各写各的，误差算不算 bug 没有定论"]
    E2["<b>换一个平台时</b><br/>• kernel 里的 if 配不了、看不到<br/>• 每个模型文件都要改"]
    E3["<b>开编译或 CUDA Graph 时</b><br/>• 没有能融合的版本、没有 Fake 实现<br/>• 报错、断图或捕获失败"]
    E4["<b>升 PyTorch 版本时</b><br/>• 扩展要重编、重新发布"]
    M1 --> E1
    M5 --> E1
    M2 --> E2
    M3 --> E2
    M1 --> E3
    M4 --> E3
    M6 --> E4
```

六样东西少了任何一样，问题不会马上出现，但会在图右边这几个时候出现：加实现、换平台、开编译、升版本。逐项的样子和后果：

| 缺了什么 | 典型样子 | 后果 |
|---|---|---|
| 契约没有参考实现 | 第一个 CUDA kernel 就是定义，没有 PyTorch 原语写的版本 | 新实现只能和老 kernel 对拍，老 kernel 的 bug 成了契约；没有可以回退的实现；编译器拿不到能融合的版本；也没有现成的 Fake 实现 |
| 选择写进了实现 | kernel 的 launch 函数里 `if (sm >= 90) launch_a(); else launch_b();` | 无法配置、无法观测；CI 只覆盖碰巧走到的那条分支；选择结果不进编译缓存键 |
| 选择写进了模型代码 | 模型文件里 `if current_platform.is_rocm(): ...` | 每加一个平台要改所有模型文件 |
| 实现绕过编译器接口 | 返回张量的后端算子没有 Fake 路径；在 forward 里直接调用 ctypes 加载的函数 | 编译时可能报错或[断图](# "tip: graph break：Dynamo 遇到录不进图的调用时，把模型切成两张图，中间那段回到 eager 执行；切开处前后的运算不能融合。")；CUDA Graph 捕获也可能失败 |
| 测试不成体系 | 每个 kernel 的测试由作者自由发挥，阈值各写各的 | 同一个 dtype 在不同测试里阈值差十倍，「这个误差算不算 bug」没有统一答案 |
| 交付绑死版本 | 扩展直接使用 libtorch 的 C++ 类 | PyTorch 每升一个版本，扩展都要重编、重新发布 |

Table: 缺少某个组成部分时的典型样子与后果

成熟的框架里也能找到这些痕迹，而且框架自己通常知道：`CustomOp.maybe_compile` 的注释提醒，不透明算子内部即使编译了 `forward_native`，也得不到跨算子的融合，所以不透明的算子应该尽量拆开。

## 七、本文小结

1. **写一个算子要交六样**：契约、实现、选择、与编译器的接口、测试、交付，kernel 只是「实现」里的一步。RMSNorm 什么都不绑，它交的是最少的一份；别的算子绑了权重布局、KV cache 或反向，在这六样上各多交几样。
2. **算对的定义**：同一个公式的两种舍入顺序差一格，都对。「算对」定义成每个元素与基准的差不超过 atol + rtol × 基准值；atol 是固定的差，给接近 0 的元素兜底，rtol 是比例，随数值大小变化。bf16 在 1.86 附近允许上下各 3 格。
3. **PyTorch 算子**：schema 写明参数和哪些会被改写；一个 DispatchKey 只挂一个实现。AOTAutograd 展开 `CompositeImplicitAutograd`，默认保留 `CompositeExplicitAutograd` 和后端键上的节点。只改写参数数据、不返回值的自定义算子可走空操作的 Fake 路径；`opcheck` 检查登记是否合规、编译后的行为是否一致；stable ABI 让 `.so` 不随 PyTorch 版本重编。
4. **`CustomOp`**：vLLM 放在模型层和 PyTorch 算子之间、按平台分方法的一层。构造时 `dispatch_forward` 先看 `custom_ops` 启不启用这个算子，再按平台选一个 `forward_*` 存进 `self._forward_method`，之后每次前向直接调它；不启用（开编译时的默认）一律走 `forward_native`。一个平台只有一个方法。
5. **v0.35.0 的 `RMSNorm`**：`forward_cuda` 只处理批不变模式，其余转调 `forward_native`；`forward_native` 调 `ir.ops.rms_norm`，由 IR 按优先级表在 `vllm_c`、`native` 等实现里取第一个能用的。一次调用依次穿过 `CustomOp`、IR、PyTorch Dispatcher 三层。
6. **vLLM IR 只留思想**：上游已把它标为弃用，新算子的平台选择写在 `CustomOp` 的 `forward_*` 方法里。留下来的是两条做法：拿一份原语写的参考实现当基准；实现自己声明能力，选择的一方按顺序取第一个能用的。
7. **测试**：参考实现当基准，每个实现按数据类型的容忍度和它比（bf16 是 atol = 1e-3、rtol = 1.6e-2）。数值比对挡算错，对选择的断言挡转发和能力声明的错，`opcheck` 挡编译期推出的元数据与真实输出不一致。
8. **训练与推理的重心不同**：PyTorch 的契约最重（求导规则、为反向多返回的 `rstd`），选择最薄；推理引擎的选择最厚。

## 八、自测

1. `_C::rms_norm` 的 schema 是 `rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) -> ()`。`!`、`?`、`-> ()` 各表示什么？调用之前调用者要先做什么？

   <details markdown="1"><summary>答案</summary>
   `!` 表示这个参数会被原地写入，`?` 表示可以传 `None`，`-> ()` 表示没有返回值。结果写进第一个参数 `result`，所以调用者要先把它分配好，例如 `out = torch.empty_like(x)`。
   </details>

2. 把一个 CPU 上的张量传给 `torch.ops._C.rms_norm` 会怎样？为什么？

   <details markdown="1"><summary>答案</summary>
   Dispatcher 报错，说这个算子在 CPU 后端上没有实现。`csrc/torch_bindings.cpp` 只在 `STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops)` 块里给它挂了 `CUDA` 这一格，没有往 `CPU` 键或别名键上注册，CPU 那一格是空的。
   </details>

3. `_C::rms_norm` 没有写 Fake 实现，开编译时为什么不出错？如果把它的 schema 改成函数式的 `rms_norm(Tensor input, Tensor? weight, float epsilon) -> Tensor`，实现仍只挂在 `CUDA` 键上，还能不写吗？

   <details markdown="1"><summary>答案</summary>
   它只改写 `result` 的数据，不改元数据，也没有返回值；PyTorch 2.14.0 的 FakeTensor 路径可以直接返回 `None`。仍然只挂 CUDA 键的函数式版本不再符合这个条件：它要返回新张量，必须另有能推导输出元数据的实现，比如用 `torch.library.register_fake` 注册一个，否则追踪和 `test_faketensor` 都会失败。
   </details>

4. `_C_stable_libtorch` 用 stable ABI 构建。PyTorch 从 2.14 升到 2.15 时它要重编吗？为什么？stable ABI 的代价是什么？

   <details markdown="1"><summary>答案</summary>
   不用。扩展里不直接读 `TensorImpl` 的字段，取步长、取数据指针都调 libtorch 导出的 C 函数（`aoti_torch_get_strides` 等），`.so` 里只记函数名，PyTorch 承诺这组函数跨版本保留。代价是每次取属性多一次函数调用，次数与张量大小无关，都发生在启动 kernel 之前的 CPU 上。
   </details>

5. `CustomOp` 在什么时候选方法？一次前向里 `forward` 做几次平台判断？

   <details markdown="1"><summary>答案</summary>
   构造时：`CustomOp.__init__` 调 `dispatch_forward`，把选中的方法存进 `self._forward_method`，一个层实例只选一次。前向里 0 次：`forward` 只有一行，直接调 `self._forward_method`。
   </details>

6. H100 上用 vLLM 的默认配置，`SiluAndMul` 选中哪个方法？加 `--enforce-eager` 呢？想在开编译时仍用手写 kernel，怎么配？

   <details markdown="1"><summary>答案</summary>
   默认开编译，`custom_ops` 默认 `none`，选中 `forward_native`，原语交给 Inductor 融合。加 `--enforce-eager` 后 `custom_ops` 默认 `all`，按平台选中 `forward_cuda`，调 `torch.ops._C.silu_and_mul`。开编译时想用手写 kernel：`--compilation-config '{"custom_ops": ["none", "+silu_and_mul"]}'`，编译出的图里它是一个不透明的调用。
   </details>

7. ROCm 上不开编译，`RMSNorm` 存进 `self._forward_method` 的是哪个方法？这个方法写在哪个类里？没开批不变模式时，它最后调到什么？

   <details markdown="1"><summary>答案</summary>
   `forward_hip`。`RMSNorm` 自己没写它，用的是基类 `CustomOp` 的默认实现，转调 `forward_cuda`。`RMSNorm.forward_cuda` 在没开批不变模式时转调 `forward_native`，`forward_native` 调 `ir.ops.rms_norm`。
   </details>

8. H100 上不开编译，输入是 bf16、`weight` 是 fp32。这一次 RMSNorm 最后由哪个实现算？

   <details markdown="1"><summary>答案</summary>
   `native`，也就是参考实现的那串原语。不开编译时 `rms_norm` 的优先级表是 `vllm_c, native`；`vllm_c` 要求 `weight` 与输入是同一种数据类型，这组参数它不接，轮到下一个 `native`，原语逐个经过 Dispatcher 的 CUDA 格执行。
   </details>

9. 一个新实现在 bf16 上对某个元素算出 1.875，参考实现的输出是 1.859375（1 到 2 之间 bf16 相邻两个数相差 0.0078125）。这个元素能通过和参考实现的比对吗？差几格？

   <details markdown="1"><summary>答案</summary>
   能通过。差值 0.015625，是 2 格；bf16 的容忍度是 $$10^{-3} + 1.6 \times 10^{-2} \times 1.859375 = 0.03075$$，0.015625 在范围内。`rms_norm` 只对 fp16 放宽过容忍度，bf16 用默认值。
   </details>

10. PyTorch 的 `_fused_rms_norm` 返回两个张量，vLLM 的 `rms_norm` 只返回一个。多出来的那个是什么？为什么推理不需要它？

    <details markdown="1"><summary>答案</summary>
    每一行的 `rstd`（平方均值加 epsilon 后开方的倒数）。它是为反向准备的：`derivatives.yaml` 里 `_fused_rms_norm` 的求导规则把它作为 `result1` 传给 `_fused_rms_norm_backward`，反向不必重算平方均值。推理不做反向，存它只会多占显存。
    </details>

[^q0]: 五样。schema：一行字符串，写在 `csrc/torch_bindings.cpp` 的 `STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops)` 块里。`CUDA` 这个 DispatchKey 上的实现：C++ 函数 `rms_norm` 和它启动的 `rms_norm_kernel` 在 `csrc/layernorm_kernels.cu`，挂到 `CUDA` 键的那一行在 `csrc/torch_bindings.cpp` 的 `STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops)` 块里。Fake 实现：没有单独写，它只改写参数、没有返回值，PyTorch 按空操作处理。测试：`tests/kernels/core/test_layernorm.py`。交付：`CMakeLists.txt` 里的 `_C_stable_libtorch` 扩展，编成 `.so` 打进 wheel，`vllm/platforms/cuda.py` 导入它时登记进 Dispatcher。详见[第三章](#三先做成一个-pytorch-算子torchops_crms_norm)。

[^q1]: 构造时定：`CustomOp.__init__` 调 `dispatch_forward` 选一个方法存进 `self._forward_method`，之后每次 `forward` 直接调它。`custom_ops` 没启用 `rms_norm` 时（开编译时的默认），任何平台都是 `forward_native`。启用时（不开编译时的默认）：CUDA 是 `forward_cuda`；ROCm 是 `forward_hip`，基类里它转调 `forward_cuda`；CPU 是 `forward_cpu`，基类里它转调 `forward_native`。`RMSNorm.forward_cuda` 只在批不变模式下调 `rms_norm_batch_invariant`，其余也转调 `forward_native`，所以三个平台最后都走到 `forward_native` 里的 `ir.ops.rms_norm`。详见[第四章第 2 节](#2-customop-的机制注册构造时选方法调用)和[第 3 节](#3-rmsnorm-的几个方法各写了什么)。

[^q2]: 证据是和参考实现的比对全部通过。同一组输入，新实现的输出与参考实现 `native` 的输出逐元素相差不超过 atol + rtol × 基准值（bf16 是 1e-3 和 1.6e-2）；经过选择调用与直接调用逐位相同；不支持的参数被拒绝；`weight` 为空等于全 1。v0.35.0 的 `test_impls` 把这四项参数化到三种数据类型、六种 token 数、五种隐藏维度、两种 epsilon 上。另有 `opcheck` 检查 schema、Fake 实现和真实实现三者一致。详见[第五章](#五测试和参考实现比对)。
