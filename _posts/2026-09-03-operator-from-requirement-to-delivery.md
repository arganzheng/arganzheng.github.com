---
layout: post
series: operator-engineering
title: "算子工程（01）：一个算子从需求到交付"
subtitle: "An Operator from Requirement to Delivery: Contract, Implementations, Tests and Packaging"
date: 2026-09-03 08:00:00 +0800
tags: [Operator, Kernel, PyTorch, vLLM, Architecture, AI-Infra]
catalog: true
redirect_from:
  - /anatomy-of-an-operator.html
comments_path: /anatomy-of-an-operator.html
---

[《算子工程：从一个 kernel 到算子库生态》](/operator-engineering-from-kernel-to-library-ecosystem.html)的总纲说，这个系列先讲一个算子本身，再讲一类负载、一个框架、整个生态。一个算子本身分三篇：这一篇讲开发，从拿到需求到把二进制发出去；[《算子的实现路线》](/operator-implementation-routes.html)讲开发中的一个决定，同一份契约用哪种办法实现；[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)讲发出去以后，一次调用怎样选到实现，出了问题先查哪里。

例子是 vLLM v0.28.0 里 Llama 解码层的第一层归一化：

```python title="vllm/model_executor/models/llama.py：LlamaDecoderLayer.forward 的第一层归一化（v0.28.0）"
hidden_states = self.input_layernorm(hidden_states)
```

`input_layernorm` 是一个 RMSNorm（Root Mean Square Layer Normalization，均方根归一化；第二章先用四个数把它手算一遍）。假设 vLLM 里还没有这个算子，由你来加：它要在 NVIDIA、AMD、Intel 的 GPU 上各用最快的 kernel，没有专用 kernel 的平台也要能跑，[开不开编译](# "tip: vLLM 默认用 torch.compile 把模型编译成融合后的 kernel 再跑；部署者加 --enforce-eager 或 -O0 才不编译，逐个算子直接执行。两种模式下各项默认值的区别在第四章第 2、5 节。")结果都要一致。本文先把它做成一个普通的 PyTorch 算子，看一个 PyTorch 算子由哪几部分组成；再看只有这一层为什么满足不了上面的需求，vLLM 又在上面加了一层什么。核心问题是：

> **给 vLLM v0.28.0 加一个 RMSNorm 算子，要交出哪几样东西、各写在哪个文件里？[^q0] 一个新 [provider](# "tip: vLLM 对一个算子的一种具体实现的叫法，例如包着手写 CUDA kernel 的 vllm_c。参考实现是用 PyTorch 原语写的、当基准的那一份。两者在第二章第 2 节、第四章第 4 节讲。") 的签名比参考实现多了一个带默认值的参数，会在什么时候、以什么方式失败？[^q1]**

> **写一个算子，kernel 只占其中一步。之前要先定契约，之后要测试、要打包交付。每一步交出的东西都落在固定的文件里，错了也在固定的时刻暴露。**

## 一、总览

本文按**开发一个算子的先后步骤**组织，分两层：

- **PyTorch 算子这一层**：第二章是需求，RMSNorm 算什么，同一个公式的两种写法为什么差一格，什么样的输出算对。第三章把它做成一个 PyTorch 算子：schema、DispatchKey 上的实现、Fake 实现、测试、交付。这一层是 PyTorch 定的规矩，换成别的推理引擎也一样；
- **vLLM IR 算子这一层**：第四章看只有 PyTorch 算子为什么不够，vLLM 和 SGLang 各怎样补。第五到七章是 vLLM 的补法：IR 算子的契约、写实现并注册、测试。

第八章把两层交出的东西放在一起对照。算子发出去之后怎样被调用、怎样选实现、怎样排障，不在本文，在[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一个 RMSNorm 算子从需求到交付的开发步骤
flowchart TB
    C2["<b>需求（第二章）</b><br/>• RMSNorm 算什么，四个数手算一遍<br/>• 两个都对的实现差一格<br/>• atol 与 rtol：什么样的输出算对"]
    subgraph PT["PyTorch 算子这一层：各推理引擎通用"]
        direction TB
        C3["<b>先做成一个 PyTorch 算子（第三章）</b><br/>• schema、DispatchKey、Fake 实现<br/>• 测试与 opcheck<br/>• .so、wheel 与 stable ABI"]
    end
    C4["<b>为什么只有 PyTorch 算子还不够（第四章）</b><br/>• 按平台分方法：CustomOp 为什么要有<br/>• 一个键、一个平台都只挂一个实现<br/>• 编译器的两个要求<br/>• 一次调用穿过 CustomOp、IR、Dispatcher 三层"]
    subgraph IR["vLLM IR 算子这一层：vLLM 的补法"]
        direction TB
        C5["<b>IR 算子的契约（第五章）</b><br/>• 参考实现、容忍度<br/>• @register_op、schema、原地重载"]
        C6["<b>写实现并注册（第六章）</b><br/>• provider 与能力声明<br/>• 注册时的检查、四关"]
        C7["<b>测试（第七章）</b><br/>• 与参考实现自动比对"]
        C5 -- "按契约写实现" --> C6
        C6 -- "证明实现没算错" --> C7
    end
    C8["<b>对照（第八章）</b><br/>• 两层各交出什么<br/>• 训练侧多交什么、缺一步会怎样"]
    C2 -- "先定它算什么、什么算对" --> C3
    C3 -- "同一块 GPU 上有多个实现时" --> C4
    C4 -- "把语义、实现、选择分开" --> C5
    C7 -- "两层放在一起看" --> C8
    classDef need fill:#f5f5f5,stroke:#616161
    classDef def fill:#fff3e0,stroke:#b45309
    classDef keep fill:#e8f5e9,stroke:#2e7d32
    class C2,C4,C8 need
    class C3 keep
    class C5,C6,C7 def
```

**说明**：

- **需求**：`[1, 2, 3, 4]` 一行手算出结果；两种乘法顺序得到 1.859375 和 1.8671875，都符合公式；「算对」定义成与基准的差不超过 atol + rtol × 基准值（[第二章](#二需求模型里要一个-rmsnorm)）。
- **PyTorch 算子**：`torch.ops._C.rms_norm` 的 schema 怎么读，实现怎样挂到 `CUDA` 这个 DispatchKey 上，编译时靠什么推形状，用什么测，`.so` 怎样进 wheel（[第三章](#三先做成一个-pytorch-算子torchops_crms_norm)）。
- **为什么不够**：引擎在模型层用 `CustomOp`（SGLang 是 `BaseFusedOp`）按平台分方法，让一份模型代码跑在多种硬件上；但一个 DispatchKey、一个平台都只挂一个实现，同一块 GPU 上的多个实现没处放，按参数挑只能写成 `if`；编译器要一个能拆开的版本，也要一个能整体替换的节点；最后用一张图画出一次调用怎样依次穿过 `CustomOp`、IR 算子、PyTorch Dispatcher 三层（[第四章](#四为什么只有-pytorch-算子还不够)）。
- **IR 算子的契约**：参考实现就是语义，容忍度按数据类型给，schema 从签名推出，IR 算子挂在 `CompositeExplicitAutograd` 上（[第五章](#五vllm-ir-算子的契约参考实现容忍度schema)）。
- **写实现并注册**：一个 provider 怎么写，`supported` 与 `supports_args` 怎样声明能力，注册时过哪些检查，新实现在哪一关被拒、哪一关回退（[第六章](#六写实现并注册)）。
- **测试**：每个注册上的 provider 自动和参考实现比对（[第七章](#七测试与参考实现自动比对)）。
- **对照**：两层各交出什么，训练侧的同一个算子多交什么，缺一步时的后果（[第八章](#八对照pytorch-算子与-vllm-ir-算子)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 需求 | 公式与一行的循环<br/>四个数手算一遍<br/>两个都对的实现差一格<br/>什么样的输出算对：atol 与 rtol |
| 三 | PyTorch 算子 | 一个 PyTorch 算子由哪几部分组成<br/>schema<br/>Dispatcher 与 DispatchKey<br/>把 kernel 挂到 CUDA 键上<br/>Fake 实现<br/>测试<br/>交付 |
| 四 | 为什么不够 | 按平台分方法：`CustomOp` 与 SGLang 的 `BaseFusedOp`<br/>同一块 GPU 上有多个能用的实现<br/>编译器的两个要求<br/>vLLM 的办法：IR 算子<br/>一次调用怎样穿过三层 |
| 五 | IR 算子的契约 | 参考实现就是语义<br/>按数据类型的容忍度<br/>`@register_op` 做的四件事<br/>schema 怎样从签名推出来<br/>原地修改的重载<br/>输入生成器 |
| 六 | 写实现并注册 | 一个 provider 的写法<br/>已有的四个 provider<br/>`supported` 与 `supports_args` 为什么分开<br/>注册时的检查<br/>原地实现怎样保持函数式语义<br/>一个新 provider 依次经过的四关 |
| 七 | 测试 | `test_impls` 做的四项比对<br/>`native` 的用例与 `opcheck`<br/>三类检查各挡一种错 |
| 八 | 对照 | 两层各交出什么<br/>训练侧的算子多交什么<br/>缺一步会怎样 |
| 九 | 本文小结 |  |
| 十 | 自测 | 10 道题 |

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
- **容忍度按数据类型给，本质上是在说「允许差几个最低位」**：舍入顺序不同造成的一两格差别算对，差得更多就要查实现。其他数据类型的取值在 vLLM 的一张表里，第五章第 2 节列出。

## 三、先做成一个 PyTorch 算子：`torch.ops._C.rms_norm`

只为 NVIDIA GPU 写的话，最直接的做法是把第二章第 1 节的循环写成一个 CUDA kernel，登记成一个 PyTorch 算子，模型里像调用 `torch.add` 一样调用它。vLLM 的 `torch.ops._C.rms_norm` 就是这样一个算子。本章用它把一个 PyTorch 算子的组成走一遍：这些都是 PyTorch 定的规矩，与用它的是哪个推理引擎无关。

### 1. 一个 PyTorch 算子由哪几部分组成

| 部分 | 回答的问题 | `_C::rms_norm` 里是什么 | 写在哪 |
|---|---|---|---|
| schema | 参数和返回值是什么，哪些参数会被改写 | `rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) -> ()` | `csrc/libtorch_stable/torch_bindings.cpp` |
| 各 DispatchKey 上的实现 | 张量在某种设备上时，调用哪个函数 | `CUDA` 键上的 C++ 函数 `rms_norm`，由它启动 CUDA kernel | `csrc/libtorch_stable/layernorm_kernels.cu`<br/>`torch_bindings.cpp` |
| Fake 实现 | 编译时不算数值，输出是什么形状和类型 | 没有单独写：它只改写参数、没有返回值，PyTorch 自动生成 | — |
| 测试 | 怎样证明它算对了、登记得对 | 与 PyTorch 原语写的版本比对<br/>`opcheck` | `tests/kernels/core/test_layernorm.py` |
| 交付 | 编好的代码怎样到达用户的机器 | `_C_stable_libtorch` 扩展，打进 wheel | `CMakeLists.txt` |

Table: 一个 PyTorch 算子的五个部分（以 vLLM v0.28.0 的 _C::rms_norm 为例）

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

PyTorch 的 schema 是一种描述算子签名的小语言，写成一行字符串。图里是 `_C::rms_norm` 的 schema，登记在 `csrc/libtorch_stable/torch_bindings.cpp` 里；每一段下面是它的含义，以及 decode 这一步传进去的东西：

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
    subgraph FN["函数式：IR 算子（第五章）"]
        direction TB
        FN1["<b>调用者</b><br/>• 只传 x、weight"]
        FN2["<b>算子</b><br/>• 自己分配 32 KiB 的输出<br/>• 结果写进去并返回"]
        FN3["<b>调用之后</b><br/>• 结果在返回的新张量里<br/>• 没有任何输入被改写"]
        FN1 -- "y = rms_norm(x, weight, 1e-5)" --> FN2
        FN2 --> FN3
    end
    CA ~~~ FN
```

`Tensor! result` 加 `-> ()` 是手写 kernel 常见的写法，图的左边：**调用者先分配好 `result`，kernel 把结果写进去**。好处是调用者能决定输出放在哪：可以复用一块已有的内存，也可以让它落在 [CUDA Graph](# "tip: CUDA 的一种执行方式：先把一串 kernel 启动连同它们读写的显存地址录下来，之后整串一次重放，省掉逐个启动的 CPU 开销。代价是重放时地址不能变，输入输出都要放在录制时的那几块显存里。vLLM 的 decode 默认用它。") 录制时固定下来的地址上。图的右边是**函数式**的写法：算子自己分配输出并返回，不改任何输入，schema 写成 `(Tensor input, Tensor? weight, float epsilon) -> Tensor`。函数式的好处是编译器看得懂：输入不会被改，输出是新的，节点之间只有数据依赖。第五章的 IR 算子用的就是函数式写法。

### 3. Dispatcher 与 DispatchKey：按设备挂实现

**Dispatcher** 是 PyTorch 里负责「一个算子调用该交给哪个函数」的部件。它维护一张大表：**每个 PyTorch 算子占一行**（`torch.add`、`torch.ops._C.rms_norm` 都是 PyTorch 算子），**每一列是一个 DispatchKey**，**每个格子里最多放一个函数**。DispatchKey 是 PyTorch 定义的一组名字（枚举值，见 `c10/core/DispatchKey.h`），一个名字描述「张量是什么样的」：在 CPU 上、在 CUDA 上、需不需要记录求导信息……

先看表里的三行长什么样（只画几列）：

| 算子（行）＼ DispatchKey（列） | `CPU` | `CUDA` | `XPU` | `AutogradCUDA` |
|---|---|---|---|---|
| `aten::add.Tensor`（`torch.add`） | CPU 上的加法 kernel | CUDA 上的加法 kernel | XPU 上的加法 kernel | 记下反向要用的信息，再转给 `CUDA` 那一格 |
| `_C::rms_norm`（本章的算子） | 空 | C++ 函数 `rms_norm` | 空 | 空 |
| `vllm_ir::rms_norm`（第五章注册） | `IrOp._inner_call` | `IrOp._inner_call` | `IrOp._inner_call` | 空 |

Table: Dispatcher 表的样子：一行一个算子，一列一个 DispatchKey，格子里放函数（节选）

**说明**：

- **一次调用 = 查一格**：调用 `torch.ops._C.rms_norm(out, x, weight, eps)` 时，Dispatcher 先看传进来的张量身上带着哪些键（`x` 在 CUDA 上，就带 `CUDA`），再到这个算子那一行、对应那一列取出函数来执行。CPU 张量调 `_C::rms_norm`，那一格是空的，直接报错；
- **格子由谁填**：每一格都是某段代码「注册」进去的。第 4 节会看到 `_C::rms_norm` 的 CUDA 格是怎么填的；第三行的三个 `IrOp._inner_call` 是第五章 vLLM 注册的，现在只需要看出它的特别：所有后端列填的都是同一个函数；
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
> - 改写图的函数叫 **pass**：遍历节点、按规则替换。vLLM 在 AOTAutograd 之后、Inductor 生成代码之前插进自己的一组 pass（第四章第 3、5 节），插的位置是 Inductor 留给外部的 post-grad 钩子（[「自定义图 pass」](/pytorch-compilation-and-graph-optimization.html#8-自定义图-passpre-grad-与-post-grad-两个钩子)一节）；
> - 三段各自的输入输出与例子见[《PyTorch 深度实践（08）：编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html#2-编译器前端中端后端)，分解见同篇[「词汇下降与函数化」](/pytorch-compilation-and-graph-optimization.html#4-词汇下降与函数化)一节。

`CompositeImplicitAutograd` 求导借用 `pow`、`mean` 等原语的规则，不用给整个算子另写反向；AOTAutograd 也把它的函数体当成现成的分解，展开成原语。`CompositeExplicitAutograd` 和 `CUDA` 这类后端键一样，要支持训练得另行注册求导规则；没有另外注册分解规则时，AOTAutograd 保留这个算子节点。同一个算子把实现挂在三种键上的区别：

| 实现挂在哪个键 | CUDA 张量调用它时 | AOTAutograd 处理后，图里是什么 | 例子 |
|---|---|---|---|
| `CUDA` | 落到这一格的函数 | 一个节点，里面是什么编译器看不见 | `_C::rms_norm`（本章） |
| `CompositeImplicitAutograd` | 后端格为空时落到它；函数体里的原语再各自分发 | 函数体里的那串原语，原来的算子节点没了 | PyTorch 的 `_fused_rms_norm` 在没有专用 kernel 的设备上用的 `rms_norm_composite`（第八章第 2 节） |
| `CompositeExplicitAutograd` | 后端格为空时落到它 | 一个节点 | vLLM 的 IR 算子 `vllm_ir::rms_norm`（第五章第 3 节） |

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

图的上方是 `csrc/libtorch_stable/torch_bindings.cpp` 里登记 `_C::rms_norm` 的两个宏块，下方是这两个块执行完之后，Dispatcher 里这个算子的表：

- `FRAGMENT` 块里的 `ops.def` 登记 schema，填进表的 schema 行；
- `IMPL(_C, CUDA, ops)` 块里的 `ops.impl` 把 C++ 函数 `rms_norm` 挂进 CUDA 这一格；
- 其余各格都是空的。CUDA 张量调用它，落到 CUDA 格；CPU 张量调用它，CPU 格是空的（它没有往别名键上注册，没有函数能填进来），Dispatcher 直接报错，说这个算子在 CPU 后端上没有实现。

源码里这两个块是这样写的：

```cpp title="csrc/libtorch_stable/torch_bindings.cpp：_C::rms_norm 的注册（v0.28.0，节选）"
// Register ops with STABLE_TORCH_LIBRARY for libtorch stable ABI compatibility.
// Note: We register under namespace "_C" so ops are accessible as
// torch.ops._C.<op_name> for compatibility with existing code.
STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  // !ref def +4
  // Apply Root Mean Square (RMS) Normalization to the input tensor.
  ops.def(
      "rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) "
      "-> ()");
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

C++ 函数本身在 `csrc/libtorch_stable/layernorm_kernels.cu`，参数和 schema 一一对应：`Tensor! result` 是 `torch::stable::Tensor& out`，`Tensor? weight` 是 `std::optional<torch::stable::Tensor>`，`float` 在 C++ 里是 `double`。它做三件事：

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

FakeTensor 的形状还可以是**符号**：开动态形状（`torch.compile(dynamic=True)`，vLLM 编译模型时对 token 数这一维就是这样做的）时，token 数记成一个符号 `s0`，`x` 的形状是 `[s0, 4096]`，同一份编译结果对 4 行、8 行、256 行都能用，不必每个 batch 大小各编一次。Fake 实现推出的输出形状也带着 `s0`。符号形状怎样建立、什么时候会被特化成具体的数，见[《PyTorch 深度实践（08）：编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html#3-dynamic-shape不为每个-shape-重编)。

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
%% 图：test_rms_norm 对 _C::rms_norm 的两类检查
flowchart TB
    IN["<b>参数化的一组输入</b><br/>• num_tokens 取 7、83、4096<br/>• hidden_size 取 8 到 8192 的六种<br/>• dtype 取 fp16、bf16、fp32；x 可以是不连续的切片<br/>• layer = RMSNorm(hidden_size)，weight 随机"]
    subgraph NUM["① 数值：同一个 x 走两条路"]
        direction LR
        A["<b>layer.forward_native(x)</b><br/>• PyTorch 原语写的版本"]
        B["<b>layer(x)</b><br/>• 底下调用 torch.ops._C.rms_norm"]
    end
    CMP["<b>torch.testing.assert_close</b><br/>• atol = 1e-2，rtol = 1e-2，写在这个测试里"]
    OC["<b>② 登记：opcheck</b><br/>• 对象：torch.ops._C.rms_norm(out, x, weight, eps)<br/>• test_schema、test_autograd_registration<br/>• test_faketensor、test_aot_dispatch_dynamic"]
    IN --> NUM
    NUM -- "两个输出" --> CMP
    CMP -- "通过后" --> OC
```

`tests/kernels/core/test_layernorm.py` 里的 `test_rms_norm` 对 `_C::rms_norm` 做图里的两类检查：

1. **数值**：同一组输入，经模型层的 `RMSNorm` 调用（底下是 `_C::rms_norm`）的结果，和它的 `forward_native`（用 PyTorch 原语写的版本）比。判定方法是第二章第 4 节的 atol、rtol，取值 atol、rtol 都是 1e-2，直接写在这个测试里；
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
        B1["<b>CMake 编译</b><br/>• csrc/libtorch_stable/layernorm_kernels.cu<br/>• csrc/libtorch_stable/torch_bindings.cpp 等"]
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

- `rms_norm` 的 C++ 函数里有一句 `input.stride(-2)`。左边的写法里，它是 `at::Tensor` 的内联成员函数，编译时直接按 2.13 里 `TensorImpl` 的内存布局去读字段；PyTorch 2.14 只要调整了这个布局，旧 `.so` 读到的就是错的位置；
- 右边的写法里，同一句经过 `torch::stable::Tensor` 转成 `aoti_torch_get_strides(handle, &strides)`，一个 `extern "C"` 函数，布局由 libtorch 自己解释。`.so` 只记着这个函数名，PyTorch 承诺这组函数跨版本保留；
- 代价是每次取步长、取数据指针都多一次函数调用。这些调用都发生在 kernel 启动前的 CPU 上，次数等于 C++ 函数里取属性的次数，与张量大小无关。

vLLM v0.28.0 自己钉的是 PyTorch 2.13.0（`requirements/cuda.txt`），`CMakeLists.txt` 里还为 2.13 打了一个稳定头文件的补丁，注释写着「升到 2.14 后删掉」。交付这一层随工具链变化，变化的节奏和契约、实现都不一样。

注意命名空间仍然叫 `_C`：**交付方式换了，契约（`torch.ops._C.rms_norm` 这个名字和它的 schema）没有动，调用它的上层代码一行不用改**。

## 四、为什么只有 PyTorch 算子还不够

到这里，`_C::rms_norm` 在 H100 上已经能用了。但模型代码并不直接调用 PyTorch 算子：vLLM 和 SGLang 都在模型层和 PyTorch 算子之间放了一层「按平台分方法」的机制（第 1 节）。有了这一层，还有两件事办不到：同一块 GPU 上的多个实现怎样选（第 2 节），编译器要什么（第 3 节）。第 4 节是 vLLM 补这两件事的办法，第 5 节把一次调用经过的各层串起来。

### 1. 按平台分方法：vLLM 的 `CustomOp` 与 SGLang 的 `BaseFusedOp`

vLLM 的模型代码只有一份：`llama.py` 在 H100、AMD 的 MI300、x86 CPU、TPU 上是同一个文件。各种硬件手里的 kernel 却不一样。以 SwiGLU 的激活 `SiluAndMul`（算 `silu(x[:d]) * x[d:]`）为例，同一行 `self.act_fn(x)` 在 v0.28.0 里落到这些地方：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：同一行模型代码、同一个 SiluAndMul 层，在不同平台和配置下落到不同的实现（vLLM v0.28.0）
flowchart LR
    M["<b>llama.py 里的一行</b><br/>• self.act_fn(x)<br/>• 所有硬件共用这一份代码"]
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

- **一份模型代码跑在多种硬件上，平台判断只写一处**：`torch.ops._C.silu_and_mul` 只在 CUDA、ROCm、XPU 和 CPU 的构建里有，TPU 上调它直接报错。没有 `CustomOp`，每个层、每个模型文件都要自己写一串「是哪个平台」的 `if`。`CustomOp` 把这串判断收进基类的一个函数（下面的 `dispatch_forward`），层只管写 `forward_cuda`、`forward_cpu` 这些方法，没写的方法由基类兜底：ROCm 默认用 `forward_cuda`，CPU、XPU、TPU、外部平台默认用 `forward_native`；
- **每个层都带一份 PyTorch 原语写的 `forward_native`**：没有 kernel 的平台用它；开编译时也故意用它，让 Inductor 看见原语、和前后的运算融合（`custom_ops` 默认 `none` 就是这个用意，下面的表）；
- **硬件厂商不改 vLLM 的代码就能换实现**：外部平台插件（例如昇腾的 vllm-ascend）用 `register_oot` 把某个层的类整个换成自己的，或者实现 `forward_oot`，vLLM 的模型代码一行不动。

这件事看着像 PyTorch Dispatcher 的活（按设备选函数），但选的依据不同。x86 CPU 的构建里也有 `_C.silu_and_mul`，CPU 那一格并不空，vLLM 却只在 POWERPC 的 CPU 上用它，其余 CPU 走原语（`SiluAndMul.forward_cpu`）；开编译时更是故意不用 kernel。这些是 vLLM 按平台和配置定的策略，「张量在哪个设备上」回答不了；外部平台要换的也常常是整个层（层里持有的参数、调用的几个算子），不只是一个算子。

`CustomOp` 的做法：模型里的 `RMSNorm`、`SiluAndMul` 这些层都是它的子类，v0.28.0 里一共 42 个。一个子类给每个平台写一个方法（`forward_cuda`、`forward_hip`、`forward_cpu` 等），再写一个用 PyTorch 原语的 `forward_native`；从注册到被调用分三步，用 H100 上的 `SiluAndMul` 走一遍：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM 的 CustomOp 从注册、构造到调用的三步（H100 上的 SiluAndMul，不开编译）
flowchart TB
    subgraph R["① 注册：import 模块时，一次"]
        R1["<b>@CustomOp.register(#quot;silu_and_mul#quot;)</b><br/>• 给类记下名字 silu_and_mul<br/>• 把类登记进 op_registry"]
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
- 选中 `forward_cuda` 之后，真正干活的是第三章那种 PyTorch 算子：`SiluAndMul.forward_cuda` 分配好输出，调 `torch.ops._C.silu_and_mul`，再经过 PyTorch 的 Dispatcher 落到 CUDA 那一格。

> [!NOTE] 背景：vLLM 默认开编译
> vLLM v0.28.0 的优化级别默认是 O2（`VllmConfig.optimization_level`）：模型用 `torch.compile` 编译（编译模式 `VLLM_COMPILE`，后端 Inductor），还录 CUDA Graph。部署者加 `--enforce-eager` 或 `-O0` 才不编译：编译模式变成 `NONE`，也不录 CUDA Graph。本文说「开编译」就是这个默认配置，「不开编译」指加了 `--enforce-eager` 的配置。
>
> `custom_ops` 写在编译配置里，例如 `--compilation-config '{"custom_ops": ["none", "+rms_norm"]}'` 只打开 RMSNorm 的平台实现。开不开编译时各项默认值怎样翻转、开编译时融合由谁来做、O0 到 O3 各打开什么、`--enforce-eager` 与 `-O0` 差在哪，见[《大模型推理系统揭秘（06）：GPU 执行：如何让每个 Token 算得更快？》](/gpu-execution-kernels-and-graphs.html#4-编译期融合开编译时由-pass-在图上换成融合-kernel)的「编译期融合」一节；算子这一层另有两个随它翻转的默认值（torch wrap、优先级表），本章第 5 节汇总成一张表。

② 的源码，平台判断就是一串 `if/elif`：

```python title="vllm/model_executor/custom_op.py：CustomOp.dispatch_forward（v0.28.0，节选）"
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

Table: H100 上 SiluAndMul 在三种配置下选中的方法（vLLM v0.28.0）

`RMSNorm` 也是 `CustomOp` 的子类，但在 v0.28.0 里它的 `forward_cuda` 已经不直接调手写 kernel 了：除了{% include tip.html text="批不变模式" tip="环境变量 VLLM_BATCH_INVARIANT=1 打开：同一个请求的输出不随它和哪些请求拼成一个 batch 而变，逐位相同。做法是换成规约顺序固定的 kernel，代价是变慢。" url="/shared-memory-reduction-and-softmax.html#十一批不变规约顺序与-batch-组成" %}，它转调 `forward_native`，而 `forward_native` 调的是本章第 4 节要讲的 IR 算子 `ir.ops.rms_norm`。真正选手写 kernel 还是原语的那一步，挪到了 IR 这一层（本章第 5 节画了全程）。

**SGLang 的同类做法**：SGLang v0.5.18 的 `RMSNorm` 继承 `BaseFusedOp`，也是按平台分方法，外层多了几样：环境变量 `SGLANG_FORCE_FUSED_OP_BACKEND` 可以全模型强制走某个后端（比如 `native`，用来排查数值），可以按 `priority` 挑后端，`enable_fused_op_trace` 能记下每次调用走了哪条路径。`RMSNorm` 在 CUDA 上仍落到 `forward_cuda`，方法体里用 `if` 在 `sgl_kernel` 的 `rmsnorm`、`fused_add_rmsnorm`、批不变 kernel 和 `forward_native` 之间挑，外层看不到这一层的选择。ROCm 上没开 AITER 时，它直接调 vLLM 的 `torch.ops._C.rms_norm`：PyTorch 算子这一层确实与引擎无关。

`CustomOp` 管的是「这一层在这个平台上走哪段代码」。下面几件事它管不了：

- **同一块 GPU 上有多个实现时怎样选**（第 2 节）：一个平台只能选一个方法；
- **编译器要什么**（第 3 节）：`custom_ops` 打开，图里是一个看不进去的 kernel 调用；关掉，图里是一串原语，没有一个代表整个算子的节点。两样不能兼得；
- **「对」的定义不在算子里**：`forward_native` 是现成的基准，但允许差多少没有和算子写在一起，由各个测试自己给（IR 算子把它写进契约，第五章第 2 节）。

### 2. 同一块 GPU 上有多个能用的实现

![_C::rms_norm 的 CUDA 格只能放一个函数，同一块 GPU 上却有多个候选](/img/in-post/operator-from-requirement-to-delivery-cuda-cell-full.svg)

图的左边是上一章那张表，CUDA 一格已经挂着手写 kernel；右边是能算 RMSNorm 的实现：

- H100 上有两个：`_C::rms_norm` 这个手写 kernel，和第二章那七行 PyTorch 原语；
- Blackwell 上有三个：再加上外部插件提供的 kernel（第六章第 2 节的 `oink`：另装的一个 Python 包，在 vLLM 启动时往 PyTorch 里注册自己的算子）。AMD 的 GPU 上还有 [AITER](# "tip: AI Tensor Engine for ROCm，AMD 为 ROCm 提供的高性能算子库。") 库的 kernel。

用哪个，要能配置；选了哪个，要能看见；某个实现不接受某组参数（比如 `_C::rms_norm` 要求 `weight` 和输入同一种数据类型）时，要能退到下一个，例如输入是 bf16、`weight` 是 fp32 时，就要退回原语写的版本。

DispatchKey 帮不上忙：上一章第 3 节说过，一个键上只能挂一个实现，键只回答「这是什么张量」。图里三个候选处理的都是 GPU 上的张量，都只能往 `CUDA` 这一格放，放进第二个就覆盖了第一个；表里也没有「排第几」「这组参数不接时换谁」的位置。

上一节的 `CustomOp` 也帮不上：它按平台选，一个平台只选一个方法。H100 上的手写 kernel 和原语只能二选一，靠 `custom_ops` 整个打开或关掉；想按参数挑（比如 `weight` 的数据类型不一致时退回原语），只能在 `forward_cuda` 里写 `if`，从外面配不了，也看不到这一次选了谁，CI 只覆盖碰巧走到的分支。SGLang 的 `BaseFusedOp` 外层能按 `priority` 挑后端，但 `forward_cuda` 方法体里的 `if` 外层同样看不到。

### 3. 编译器的两个要求

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：同一个 RMSNorm 挂在三种键上：Dynamo 的图、AOTAutograd 之后的图、编译器能做什么
flowchart LR
    subgraph IM["挂在 CompositeImplicitAutograd"]
        direction TB
        IM1["<b>Dynamo 的 FX 图</b><br/>• 一个 rms_norm 节点"]
        IM2["<b>AOTAutograd 之后</b><br/>• pow → mean → add → rsqrt → mul → mul"]
        IM3["<b>对编译器</b><br/>• 能融合：原语都看得见<br/>• 不能整体替换：节点没了"]
        IM1 -- "展开函数体" --> IM2
        IM2 --> IM3
    end
    subgraph EX["挂在 CompositeExplicitAutograd"]
        direction TB
        EX1["<b>Dynamo 的 FX 图</b><br/>• 一个 rms_norm 节点"]
        EX2["<b>AOTAutograd 之后</b><br/>• 仍是一个 rms_norm 节点"]
        EX3["<b>对编译器</b><br/>• 能整体替换：节点还在<br/>• 要融合：先由 pass 换成原语"]
        EX1 -- "保留" --> EX2
        EX2 --> EX3
    end
    subgraph CU["挂在 CUDA 后端键：_C::rms_norm"]
        direction TB
        CU1["<b>Dynamo 的 FX 图</b><br/>• 一个 rms_norm 节点"]
        CU2["<b>AOTAutograd 之后</b><br/>• 仍是一个节点，里面看不见"]
        CU3["<b>对编译器</b><br/>• 能整体替换：节点还在<br/>• 不能融合：里面是 kernel"]
        CU1 -- "保留" --> CU2
        CU2 --> CU3
    end
    IM ~~~ EX
    EX ~~~ CU
```

图里是同一个 RMSNorm 的实现挂在三种键上时，编译经过的两张图。上一章第 3 节在 PyTorch 2.14.0 CPU 上做过这个实验（后端键用的是 `CPU`）：Dynamo 产出的 FX 图里三种都只有一个节点，差别出在 AOTAutograd，只有挂在 `CompositeImplicitAutograd` 上的被展开成原语。开编译时，编译器对一个算子有两个相反的要求，三列各满足一部分：

1. **要一个能拆开的版本**（左列做到）。Inductor 能把相邻的逐元素运算融合成一个 kernel，前提是看得到原语。`_C::rms_norm` 挂在 `CUDA` 键上（右列），在图里是一个看不进去的节点，融合不了；
2. **要一个能整体替换的节点**（中、右两列做到）。vLLM 的融合 pass 按模式匹配，比如「RMSNorm 后面跟一个 FP8 量化」整体换成一个手写的融合 kernel。图里要留一个代表整个 RMSNorm 的节点，pass 才能每个算子只写一个匹配模式；如果选用 `CompositeImplicitAutograd`（左列），到 AOTAutograd 处理之后就找不到这个节点了。

中列两样都能做到：节点一直保留到 vLLM 自己的 pass，由 pass 换成选中的实现；选中的是原语写的版本时，Inductor 照样能融合。下一节的 IR 算子挂的就是这个键。

开不开编译，结果还要一致：两种运行方式要用同一份语义、同一套选择规则，差别只能是舍入级别的。

### 4. vLLM 的办法：在 PyTorch 算子上面加一层 IR 算子

第 2、3 节的两件事，Dispatcher 和 `CustomOp` 都做不到：一个按张量在哪个设备上选，一个按平台选，都不看这一次的参数，也给不出编译器要的那种节点。

vLLM v0.28.0 的设计文档 `docs/design/vllm_ir.md` 给的办法是把算子的**语义**、**实现**和**选择**三者分开，做成一个 IR 算子（IR 是 Intermediate Representation，中间表示：模型调用 IR 算子，由这一层再选具体实现，编译器也在这一层做替换）。文档同时写明，IR 算子与 `CustomOp`「coexist with and gradually replace」：两者并存，按算子一个个迁过来（RMSNorm 迁到了哪一步，见第 5 节末尾）。模型层只写一次调用，不写平台判断：

```python title="vllm/model_executor/layers/layernorm.py：模型层对 rms_norm 的调用（v0.28.0，节选）"
return ir.ops.rms_norm(
    x,
    self.weight.data if self.pass_weight else None,
    self.variance_epsilon,
    self.variance_size_override,
)
```

这一层和第三章那个 PyTorch 算子的关系：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM IR 算子与第三章的 PyTorch 算子之间的关系
flowchart TB
    M["<b>模型层</b><br/>• ir.ops.rms_norm(x, weight, eps)"]
    subgraph IRL["vLLM IR 这一层"]
        direction TB
        OP["<b>IR 算子 rms_norm</b><br/>• 语义：参考实现（一个 PyTorch 函数）<br/>• 选择：优先级表，例如 vllm_c, native"]
        N["<b>provider native</b><br/>• 就是参考实现，一串 PyTorch 原语"]
        V["<b>provider vllm_c</b><br/>• 分配输出，调用 torch.ops._C.rms_norm"]
        OP -- "表里第一个能用的" --> V
        OP -- "参数不接时退到" --> N
    end
    PT["<b>PyTorch 算子 _C::rms_norm（第三章）</b><br/>• CUDA 键上的 C++ 函数与 kernel"]
    M --> OP
    V --> PT
```

**说明**：

- **两个名字**：vLLM 把每个实现叫一个 provider。参考实现的 provider 名是 `native`，包着 `_C::rms_norm` 的那个叫 `vllm_c`。第二章的两种乘法顺序就是这两个：`native` 先舍入再乘，`vllm_c` 连乘完再舍入；
- **第三章的 PyTorch 算子没有被替换**，它成了 `vllm_c` 这个 provider 的底层。IR 这一层加的是语义（参考实现）和选择（优先级表）；
- **编译器的两个要求都由参考实现满足**：它用 PyTorch 原语写成，需要拆开时有现成的原语；IR 算子本身挂在 `CompositeExplicitAutograd` 上，追踪后是一个整体节点。

模型代码调的 `ir.ops.rms_norm` 不是一个普通函数，而是一个 `IrOp` 对象（`vllm/ir/op.py`），图里「IR 算子 rms_norm」那个方框装着这些字段：

| 字段 | 装什么 | `rms_norm` 里的值 | 什么时候用 |
|---|---|---|---|
| `name` | 算子名 | `"rms_norm"` | 注册、日志 |
| `impls` | 字典：provider 名 → `IrOpImpl`。一个 `IrOpImpl` 装着实现函数 `impl_fn` 和两道能力检查 `supported`、`supports_args` | 先只有 `native`；`import vllm.kernels` 之后加上 `vllm_c`、`oink`、`aiter` | 注册时填，选择时查 |
| `_priority_impls` | 装好的优先级表：按名单顺序排好、去掉了当前平台用不了的 `IrOpImpl` 列表 | H100 不开编译时是 `vllm_c`、`native` 两个；开编译时只有 `native` | 每次选择 |
| `_schema_str` | 从参考实现签名推出的 schema 字符串 | `(Tensor x, Tensor? weight, float epsilon, SymInt? variance_size=None) -> Tensor` | 注册新 provider 时逐字比对 |
| `torch_op` | 同名的 PyTorch 算子 | `torch.ops.vllm_ir.rms_norm`，Dispatcher 表里的一行 | torch wrap 开着时经过它（本章第 5 节） |
| `_fake_fn` | 编译时推输出形状用的函数 | 参考实现本身 | 编译器追踪时 |
| `_tolerance_overrides`<br/>`_input_generator` | 容忍度覆盖、输入生成器 | float16 的覆盖<br/>`_rms_norm_input_generator` | 测试 |

Table: IrOp 对象的字段（以 rms_norm 为例，vLLM v0.28.0）

**说明**：

- 对象上的两个方法用这些字段做选择：`dispatch(...)` 按 `_priority_impls` 的顺序对这一次的参数求 `supports_args`，返回第一个接受的 `IrOpImpl`；`_inner_call(...)` 只有两步，先 `impl = self.dispatch(...)`，再调 `impl.func_impl_fn(...)`（实现函数外面再包一层处理原地写入的逻辑，第六章第 5 节）；
- 这些字段由谁、在什么时候填进去，是第五章（契约）和第六章（provider）的内容；第六章第 2 节有四个 provider 都登记上之后的完整结构图。

开发者按顺序交出四样东西：

| 步骤 | 交出什么 | 写在哪 | 回答的问题 |
|---|---|---|---|
| ① 设计契约 | 参考实现（一个 PyTorch 函数）<br/>容忍度<br/>输入生成器 | `vllm/ir/ops/layernorm.py` | 它算什么、什么样的输出算对 |
| ② 写实现并注册 | 每种做法一个 provider<br/>手写 kernel 另有 C++ / CUDA 源码 | `vllm/kernels/` 下的 Python 文件<br/>`csrc/libtorch_stable/` | 在某块硬件上怎么算 |
| ③ 测试 | 参数化用例：每个 provider 自动和参考实现比对 | `tests/kernels/ir/test_layernorm.py` | 怎样证明一个新实现是对的 |
| ④ 交付 | C++ 算子的注册<br/>编进 wheel 的 `.so` | `csrc/libtorch_stable/torch_bindings.cpp`<br/>`CMakeLists.txt` | C++ / CUDA 代码怎样到达用户的机器 |

Table: 开发 rms_norm 要交出的四样东西（vLLM v0.28.0）

**说明**：

- **多个实现之间怎样选**：每个算子有一张优先级表，是一个有序的 provider 名单，一次调用从前往后取第一个能用的。默认名单由平台给（CUDA 上是 `CudaPlatform.get_default_ir_op_priority`），随开不开编译而变：
  - 开编译（vLLM 默认）：`native`。源码注释的理由是开编译时默认用参考实现，让 Inductor 拿到原语去融合；
  - 不开编译（`--enforce-eager`）：`vllm_c, native`，有手写 kernel 就用手写 kernel；
  - 环境变量 `VLLM_USE_OINK_OPS` 打开时，`rms_norm` 和 `fused_add_rms_norm` 的名单最前面再加一个 `oink`；部署者也可以用 `--ir-op-priority` 直接指定（第六章第 3 节）。

  本文后面讲 provider 的选择时，用的是不开编译时的 `vllm_c, native`，因为它有两个候选可比。表怎样合成、开编译时在哪一步选，在[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)；
- **对开发者的约束**：参考实现要用 PyTorch 原语写，并且是函数式的（不修改输入）。编译器怎样用它，同样在[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

### 5. 一次调用怎样穿过三层：CustomOp、IR 算子、PyTorch Dispatcher

到这里出现了三种「选」：`CustomOp` 选方法（本章第 1 节），IR 算子选 provider（本章第 4 节），PyTorch 的 Dispatcher 按 DispatchKey 选函数（第三章第 3 节）。它们是一层套一层的关系，一次调用从上往下依次经过。

走之前先讲一个开关：**torch wrap**。注册一个 IR 算子时，vLLM 做出两样东西：一个 Python 对象 `ir.ops.rms_norm`（模型代码调的就是它），和一个同名的 PyTorch 算子 `torch.ops.vllm_ir.rms_norm`（Dispatcher 表里的一行，第三章第 3 节表格的第三行；怎么注册的见第五章第 3 节）。torch wrap 决定调用 `ir.ops.rms_norm(...)` 时要不要**套上这层 PyTorch 算子的壳**：

```python title="vllm/ir/op.py：IrOp.__call__（v0.28.0）"
def __call__(self, *args, **kwargs) -> Any:
    if not _ENABLE_TORCH_WRAP:
        return self._inner_call(*args, **kwargs)

    return self.torch_op(*args, **kwargs)
```

**说明**：

- **不套壳**（`_ENABLE_TORCH_WRAP` 为假）：直接调 Python 函数 `_inner_call`，由它按优先级表选 provider。PyTorch 完全不知道发生过一次 `rms_norm` 调用；
- **套壳**（为真）：调 PyTorch 算子 `torch.ops.vllm_ir.rms_norm`。调用先进 Dispatcher，Dispatcher 再到那一行的格子里找函数。PyTorch 知道这是一次 `vllm_ir::rms_norm` 调用，编译器追踪时才能把它记成图里的一个节点；
- **默认值**：worker 启动时按 `CompilationConfig.ir_enable_torch_wrap` 设一次（`vllm/v1/worker/worker_base.py`）。这个配置没写时，开编译（`VLLM_COMPILE` 模式加 Inductor 后端）就是真，否则是假（`vllm/config/vllm.py`）。配置项的文档给的理由：不开编译时省掉一次 PyTorch 分发的开销，开编译时让编译器看见这个算子；
- **worker 之外默认是开的**：`vllm/ir/op.py` 里 `_ENABLE_TORCH_WRAP` 的初值是 `True`，只有 worker 启动时才按配置改。单元测试、第六章的 CPU 练习这类不启动 worker 的代码，直接调 `ir.ops.rms_norm(...)` 也会套壳、经过 Dispatcher。

前面几节随「开不开编译」变化的默认值，合在一起是这样（H100，vLLM v0.28.0）：

| 默认值 | 不开编译（`--enforce-eager` 或 `-O0`） | 开编译（默认，O2） |
|---|---|---|
| 编译模式 | `NONE` | `VLLM_COMPILE`，后端 Inductor |
| CUDA Graph | 不录 | 录（`FULL_AND_PIECEWISE`） |
| `custom_ops`（本章第 1 节） | `all`：`RMSNorm` 选 `forward_cuda`，再转调 `forward_native` | `none`：`RMSNorm` 选 `forward_native` |
| torch wrap（本节） | 关：直接进 `_inner_call` | 开：`ir.ops.rms_norm` 经过 `torch.ops.vllm_ir.rms_norm` |
| `rms_norm` 的优先级表（本章第 4 节） | `vllm_c, native` | `native` |
| `rms_norm` 最后变成什么 | 每次调用选一次：`vllm_c` 接受就是手写 kernel，不接受就是原语逐个执行 | 参考实现的原语，由 Inductor 和前后的运算融成 Triton kernel |

Table: 开不开编译时算子这一层的默认值（H100，vLLM v0.28.0）

下图用 H100 上 Llama 第一层的 `input_layernorm` 把两列各走一遍，输入是调用一（`[4, 4096]` bf16，`weight` 也是 bf16）；左栏不开编译，右栏开编译：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：一次 rms_norm 调用怎样依次穿过 CustomOp、IR 算子、PyTorch Dispatcher 三层（H100，调用一）
flowchart LR
    subgraph E["不开编译（--enforce-eager）：每次调用都走一遍"]
        direction TB
        E1["<b>模型代码</b><br/>• self.input_layernorm(x)"]
        E2["<b>CustomOp 层</b><br/>• RMSNorm.forward 调 _forward_method<br/>• 构造时已选定 forward_cuda"]
        E3["<b>forward_cuda → forward_native</b><br/>• 没开批不变模式<br/>• 转调 forward_native<br/>• forward_native 调 ir.ops.rms_norm"]
        E4["<b>IR 层：IrOp.__call__</b><br/>• torch wrap 关着（不开编译时的默认）<br/>• 直接进 _inner_call<br/>• 不经过 Dispatcher"]
        E5["<b>IR 层：IrOp.dispatch</b><br/>• 优先级表 #91;vllm_c, native#93;<br/>• vllm_c 的 supports_args 接受<br/>• 选中 vllm_c"]
        E6["<b>provider vllm_c 的函数</b><br/>• torch.empty 分配输出<br/>• 调 torch.ops._C.rms_norm"]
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
        G5["<b>VllmIRLoweringPass</b><br/>• 拿 Fake 张量调同一个 IrOp.dispatch<br/>• 开编译时默认表 #91;native#93;<br/>• 节点换成参考实现的一串原语"]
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

- **三层各选一次，各管一件事**（蓝色是 `CustomOp`，橙色是 IR，绿色是 PyTorch）：`CustomOp` 选「这个层用哪个方法」，按配置和平台，构造时选一次；IR 选「用哪个 provider」，按优先级表和这一次的参数；Dispatcher 选「这个 PyTorch 算子在这种设备上用哪个函数」，按 DispatchKey。`RMSNorm` 的 `CustomOp` 层只剩一个决定：批不变模式打开时改走 `rms_norm_batch_invariant`，其余都转进 IR 层（为什么还留着这一层，见本节末尾）；
- **`ir.ops.rms_norm` 就是那个 `IrOp` 对象**，第六章第 2 节有它的结构图。左栏的 `IrOp.dispatch` 和右栏的 lowering pass 查的是同一张优先级表 `_priority_impls`，只是一个在每次调用时用真张量查，一个在编译时用 Fake 张量查一次；
- **左栏不套壳**：IR 层根本不经过 PyTorch 的 Dispatcher，Dispatcher 只在最后 `_C.rms_norm` 那一站出现一次；
- **右栏的 lowering pass**：`VllmIRLoweringPass` 是 vLLM 插在 AOTAutograd 之后、Inductor 生成代码之前的一个 pass。lowering 指把高层的节点换成更底层的实现：对图里每个 `vllm_ir` 节点，它拿节点上记录的 Fake 张量调 `IrOp.dispatch` 选出 provider，再把这个 provider 的 `func_impl_fn` 追踪成一段子图，换掉这个节点。选中的是默认表里的 `native`，换上的是参考实现的原语，Inductor 能把它们和前后的运算融在一起；部署者把表改成 `vllm_c, native` 时，换上的是 `torch.empty` 加一个 `_C.rms_norm` 调用，Inductor 看不进 `_C.rms_norm` 里面，融合在这里断开。替换前后的图见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#2-vllmirloweringpass-的替换)；
- **右栏套壳**：`torch.ops.vllm_ir.rms_norm` 这一行和 `CompositeExplicitAutograd` 才开始起作用，见下表；
- **换成调用二**（`weight` 换成 fp32）：左栏在 `IrOp.dispatch` 那一站，`vllm_c` 的 `supports_args` 拒绝，退到 `native`，于是不再调 `_C.rms_norm`，而是逐个执行参考实现里的原语，每个原语各自经过 Dispatcher 的 CUDA 格。

`vllm_ir::rms_norm` 那一行的格子里填的是 `IrOp._inner_call`（第三章第 3 节的表）。「走到那一格」分两种情况，一种是那个函数真的被执行，一种是编译器只查了这一行有没有某种实现，函数本身不跑：

| | 情况一：用真张量调用 | 情况二：编译时追踪 |
|---|---|---|
| 什么时候发生 | 套壳并且传进去的是真张量：部署者在不开编译时手动打开 torch wrap；不启动 worker 的代码（单元测试、第六章的 CPU 练习）直接调 `ir.ops.rms_norm`；测试里对 `torch.ops.vllm_ir.rms_norm` 跑 `opcheck`；开编译但 lowering pass 没换掉这个节点（日志里有 `Failed to lower vLLM IR ops`），节点留到了运行时 | 开编译时 Dynamo 和 AOTAutograd 追踪模型，张量都是 Fake 张量 |
| Dispatcher 做什么 | 按 `x` 的 `CUDA` 键查 `vllm_ir::rms_norm` 那一行的 CUDA 格，取出 `IrOp._inner_call` 执行 | 推形状：调这个算子的 Fake 实现 `IrOp._fake_call`。决定拆不拆：AOTAutograd 的追踪器调 `func.decompose()`，它只找 `CompositeImplicitAutograd` 的实现（PyTorch `torch/_ops.py`），找不到就把算子整个记成一个节点 |
| `_inner_call` 执行吗 | 执行：`IrOp.dispatch` 选出 `vllm_c`，`vllm_c` 再调 `_C.rms_norm`，Dispatcher 进第二次，落到 C++ 函数 | 不执行 |
| `CompositeExplicitAutograd` 起什么作用 | 给 IR 算子一个用真张量也能跑的入口，不管张量在哪个设备上都转回 vLLM 的选择逻辑；没有它，这一行没有任何函数可调 | 它不是 Implicit，没有可拆的实现，所以追踪器不拆，`vllm_ir.rms_norm` 节点一直留到 lowering pass |

Table: vllm_ir::rms_norm 的 CompositeExplicitAutograd 格在两种情况下的作用（vLLM v0.28.0）

在 vLLM 里不开编译（`--enforce-eager`）时，两种情况都不发生：torch wrap 关着，左栏那样直接调 `_inner_call`。默认开编译时只发生情况二，lowering pass 把节点换掉之后，运行时不再经过这一格。

**有了 IR，为什么 `RMSNorm` 还是 `CustomOp`**：迁移做了一半。v0.28.0 的 `RMSNorm` 已经把「选哪个实现」交给 IR，层本身还是 `CustomOp` 的子类；设计文档写的终点是把它改成 `PluggableLayer`：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：RMSNorm 这一层在 v0.28.0 与设计文档的迁移终点各是什么
flowchart LR
    subgraph NOW["v0.28.0"]
        direction TB
        N1["<b>RMSNorm（CustomOp 的子类）</b><br/>• 保管 weight、eps 等这一层的状态<br/>• forward_cuda：批不变模式时走 rms_norm_batch_invariant<br/>• 外部平台可用 register_oot 整类替换"]
        N2["<b>ir.ops.rms_norm</b><br/>• 按优先级表选 provider"]
        N3["<b>PyTorch Dispatcher</b><br/>• 按 DispatchKey 选函数"]
        N1 -- "forward_native 里调用" --> N2
        N2 --> N3
    end
    subgraph END["设计文档的迁移终点"]
        direction TB
        T1["<b>RMSNorm（PluggableLayer 的子类）</b><br/>• 保管 weight、eps 等这一层的状态<br/>• 不再按平台分 forward_* 方法<br/>• 外部平台仍可整类替换"]
        T2["<b>ir.ops.rms_norm</b><br/>• 按优先级表选 provider"]
        T3["<b>PyTorch Dispatcher</b><br/>• 按 DispatchKey 选函数"]
        T1 -- "forward 里直接调用" --> T2
        T2 --> T3
    end
    NOW ~~~ END
```

**说明**：

- **层要有人当**：IR 算子是一个函数，只接收张量和参数，不保存任何东西。`weight`、`eps`、`var_hidden_size` 这些属于某一层的状态，要由一个 `nn.Module` 保管，模型代码 `self.input_layernorm(x)` 调的也是这个模块。所以 IR 取代的是 `CustomOp` 里「按平台选方法」那部分，不是这一层本身；
- **还有一个判断没搬进 IR**：`RMSNorm.forward_cuda` 里，`VLLM_BATCH_INVARIANT` 打开时调 `rms_norm_batch_invariant`，其余情况才转调 `forward_native`（`vllm/model_executor/layers/layernorm.py`）。只要这个分支还在，`forward_cuda` 就还要有；
- **`PluggableLayer`**：`vllm/model_executor/custom_op.py` 里的另一个基类，文档字符串写的是「有状态、可以持有参数，外部平台可以在构造时把整个类换掉，但不提供按平台的 `forward_*` 分发」。设计文档「Migration from CustomOp」一节的四步：把 `CustomOp` 类改成 `PluggableLayer`，`forward_native` 改成 `@register_op` 函数，层里改调 `ir.ops.xxx`，配置从 `custom_ops` 换成 IR 的优先级表。改完以后，前面三层图里蓝色的 `CustomOp` 那一站就从调用路径上去掉了；
- **多数层还没迁**：v0.28.0 里 IR 算子只有 `rms_norm`、`fused_add_rms_norm` 两个，`CustomOp` 的子类有 42 个。`SiluAndMul` 这类层仍然只有 `CustomOp` 这一层选择。三种机制在 vLLM 里各管什么，见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#2-customopir-算子与-pluggablelayer-的分工)。

每一站的源码在[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#2-不开编译的路径)。第五到七章讲开发者要为 IR 层交什么：第五章的契约定义了 `IrOp` 对象，第六章的 provider 是 `IrOp.dispatch` 的候选，第七章的测试保证候选之间可以互换。

## 五、vLLM IR 算子的契约：参考实现、容忍度、schema

契约回答「这个算子算什么、什么样的输出算对」。vLLM 把 `rms_norm` 的契约写成一个普通的 Python 函数，容忍度和输入生成器也放在同一个文件里。

### 1. 参考实现就是语义

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：rms_norm 参考实现的数据流：在哪一步换数据类型、两个参数怎样改变走向
flowchart TB
    X["<b>输入 x</b><br/>• bf16 #91;4, 4096#93;，记下 orig_dtype = bf16"]
    F["<b>x.to(torch.float32)</b><br/>• 之后的规约和缩放都在 fp32 里"]
    V{"variance_size 为空吗"}
    VA["<b>整行求平方均值</b><br/>• 4096 个数"]
    VB["<b>只用前 variance_size 个求平方均值</b><br/>• x#91;..., :variance_size#93;"]
    R["<b>缩放整行</b><br/>• x = x × rsqrt(平方均值 + epsilon)<br/>• 4096 个数都乘"]
    W{"weight 为空吗"}
    WA["<b>x.to(weight.dtype) × weight</b><br/>• weight 是 bf16 时：先舍入成 bf16，再做 bf16 乘法"]
    O["<b>x.to(orig_dtype)</b><br/>• 输出 bf16 #91;4, 4096#93;"]
    X --> F
    F --> V
    V -- "是" --> VA
    V -- "否" --> VB
    VA --> R
    VB --> R
    R --> W
    W -- "否" --> WA
    W -- "是" --> O
    WA --> O
    classDef bf fill:#fff3e0,stroke:#b45309
    classDef f32 fill:#e8f5e9,stroke:#2e7d32
    class X,WA,O bf
    class F,VA,VB,R f32
```

图里是 vLLM 给 `rms_norm` 写的参考实现的数据流，绿色的步骤在 fp32 里算，橙色的是 bf16。源码就是下面这个函数：

```python title="vllm/ir/ops/layernorm.py：rms_norm 的契约（v0.28.0，节选）"
@register_op
def rms_norm(
    x: Tensor, weight: Tensor | None, epsilon: float, variance_size: int | None = None
) -> Tensor:
    """Weighted root-mean-square layer normalization"""
    # !ref fp32 +1
    orig_dtype = x.dtype
    x = x.to(torch.float32)
    x_var = x if variance_size is None else x[..., :variance_size]
    variance = x_var.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + epsilon)
    if weight is not None:
        x = x.to(weight.dtype) * weight
    # !ref back
    return x.to(orig_dtype)


# !ref tol
rms_norm.override_tolerance(torch.float16, atol=1e-2, rtol=2e-3)
```

节选省略了同一文件里的输入生成器（本章第 6 节）和 `fused_add_rms_norm` 的定义。

**说明**：

- 函数体就是这个算子的语义：[先转成 fp32](#fp32) 再算平方均值（变量名叫 `variance`），`variance_size` 不为空时只用前 `variance_size` 维求平方均值，乘完权重后[转回输入的数据类型](#back)。这些细节没有写在任何文档里，也不需要写：**任何实现「对不对」，都是拿它的输出和这段代码的输出比**；
- [最后一行](#tol)给 float16 单独放宽容忍度，本章第 2 节讲为什么；
- 同一个文件就是契约的全部：名字（函数名）、参数与返回值（签名）、语义（函数体）、容忍度（`override_tolerance`）。

第二章手算图里的七行，对应这段代码从 `x.to(torch.float32)` 到 `* weight` 的七个操作；「先舍入再乘」的 1.859375 是它算出来的。

**为什么先转 fp32**：求平方均值那一步要把一行 4096 个平方加起来。假设一行全是 1，在 bf16 里逐个累加，和加到 256 以后就不再增长：bf16 只有 8 位有效位，256 附近相邻两个数相差 2，256 + 1 舍入回 256。最后均值算成 256 / 4096 = 0.0625，不是 1，缩放系数差了 4 倍。在一台 Intel Mac、PyTorch 2.2.2（CPU）上逐个累加的结果：

```python title="bf16 与 fp32 逐个累加 4096 个 1"
import torch

s = torch.tensor(0.0, dtype=torch.bfloat16)
for _ in range(4096):
    s = s + 1
print(s.item())     # 256.0

s = torch.tensor(0.0, dtype=torch.float32)
for _ in range(4096):
    s = s + 1
print(s.item())     # 4096.0
```

GPU 上的 kernel 不是逐个累加，而是分组求和再汇总，误差没有这么极端，但道理相同：**规约要在更宽的类型里做**。参考实现把这一点写进了语义，任何 provider 用 bf16 累加，都会在和它比对时露出来。

### 2. 按数据类型的容忍度

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：rms_norm.get_tolerance(dtype) 先查算子自己的覆盖，再查默认表
flowchart TB
    Q["<b>rms_norm.get_tolerance(dtype)</b><br/>• 测试比对前，按输出的 dtype 取 atol、rtol"]
    OV{"dtype 在 _tolerance_overrides 里吗"}
    DF{"dtype 在 DEFAULT_TOLERANCES 里吗"}
    A1["<b>用算子自己的覆盖值</b><br/>• rms_norm 只覆盖了 float16：atol 1e-2、rtol 2e-3"]
    A2["<b>用 tolerances.py 的默认值</b><br/>• bfloat16：atol 1e-3、rtol 1.6e-2"]
    E["<b>ValueError</b><br/>• 提示用 override_tolerance 或补进默认表"]
    Q --> OV
    OV -- "在" --> A1
    OV -- "不在" --> DF
    DF -- "在" --> A2
    DF -- "不在" --> E
```

图里是测试取容忍度的顺序：先查这个算子自己放宽过的，没有再查全局的默认表，两处都没有就报错，不会悄悄用一个兜底值。`rms_norm` 的 bf16 输出不在覆盖里，用默认值，就是第二章第 4 节判断两种写法时的 atol 1e-3、rtol 1.6e-2；fp16 输出用覆盖值。

默认表在 `vllm/ir/tolerances.py` 里，每一行的注释都写了数值从哪来：

| dtype | 尾数位 | atol | rtol | 数值来源（源码注释） |
|---|---:|---:|---:|---|
| float64 | 52 | 1e-8 | 1e-8 | — |
| float32 | 23 | 1e-5 | 1.3e-6 | PyTorch `test_transformers.py` 的默认值 |
| float16 | 10 | 1e-3 | 1e-3 | vLLM kernel 测试的常用值 |
| bfloat16 | 7 | 1e-3 | 1.6e-2 | 尾数更粗，rtol 比 float16 放宽 |
| float8_e4m3fn | 3 | 1e-1 | 1e-1 | vLLM 的 fp8 kernel 测试 |
| float8_e5m2 | 2 | 2e-1 | 2e-1 | 尾数比 e4m3 少一位，再放宽 |
| float4_e2m1fn_x2 | 1 | 3e-1 | 3e-1 | vLLM 的 fp4 测试 |
| int8 | — | 1 | 0 | 舍入差一是正常的；小整数的相对误差没有意义 |

Table: vLLM IR 算子的默认容忍度（v0.28.0 tolerances.py）

`rms_norm` 在默认值之上把 float16 放宽到 atol 1e-2、rtol 2e-3（上一节代码的最后一行），这一条就是图里的覆盖值。源码注释写了理由：规约（求均值）在 32768×16384 这样的大形状上累积舍入误差，几百万个元素里会有少数几个超出默认容忍度。**放宽容忍度是契约的一部分，要写在契约文件里、写明原因**，而不是在某个测试里悄悄改一个阈值。

### 3. `@register_op` 做的四件事

`@register_op` 用这个函数构造一个 `IrOp` 对象，登记到 `IrOp.registry` 里。`IrOp.__init__` 做了四件事：

1. 用 PyTorch 的 `torch.library.infer_schema` 从函数签名推出 schema 字符串，存进 `_schema_str`。后来注册的任何实现，都必须推出**逐字相同**的 schema；
2. 把这个函数登记为名叫 `native` 的实现，`supported=True`、`supports_args=None`，表示任何平台、任何参数都能用；
3. 在 `vllm_ir` 命名空间下定义一个 PyTorch 算子 `torch.ops.vllm_ir.rms_norm`：实现挂在 `CompositeExplicitAutograd` 这个 DispatchKey 上，Fake 实现默认就用 `native` 本身；
4. 留出容忍度（`_tolerance_overrides`）和输入生成器（`_input_generator`）两个槽位给测试用。

`import vllm.ir.ops.layernorm` 执行到 `@register_op` 这一行时，一个 Python 函数被登记到了四个地方：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：@register_op 把一个参考函数登记到的四个地方
flowchart TB
    F["<b>参考实现 rms_norm</b><br/>• def rms_norm(x, weight, epsilon, variance_size=None)<br/>• 在 vllm/ir/ops/layernorm.py"]
    O["<b>IrOp 对象</b><br/>• IrOp.registry#91;'rms_norm'#93; 指向它<br/>• ir.ops.rms_norm 就是它"]
    S["<b>_schema_str</b><br/>• infer_schema 从签名推出的字符串"]
    N["<b>impls#91;'native'#93;</b><br/>• 一个 IrOpImpl，impl_fn 就是这个函数<br/>• supported = True，supports_args = None"]
    T["<b>torch.ops.vllm_ir.rms_norm</b><br/>• lib.define：登记 schema<br/>• CompositeExplicitAutograd 键 → IrOp._inner_call<br/>• Fake 实现 → _fake_call → 这个函数"]
    Q["<b>两个空槽位</b><br/>• _tolerance_overrides<br/>• _input_generator"]
    F -- "@register_op 构造" --> O
    O -- "签名" --> S
    O -- "函数本身" --> N
    O -- "PyTorch 算子" --> T
    O -- "留给测试" --> Q
```

**说明**：

- 同一个函数在图里出现了三次：作为 `native` 的 `impl_fn`、作为 Fake 实现（开编译时用它推出输出的形状和数据类型）、作为推出 schema 的来源；
- 第 3 件事对应 `IrOp.__init__` 里的三行：`lib.define(self.name + self._schema_str)` 在 Dispatcher 表里新增 `vllm_ir::rms_norm` 这一行；`lib.impl(self.name, self._inner_call, dispatch_key="CompositeExplicitAutograd")` 往别名键上注册 `_inner_call`，PyTorch 把它填进所有后端列，就是第三章第 3 节表格的第三行；`lib._register_fake(self.name, self._fake_call)` 另外登记 Fake 实现。这一格什么时候被真正执行、什么时候只在编译时被查一下，是第四章第 5 节表格里的两种情况。它挂的是 Explicit 而不是 Implicit，是为了让这个节点在编译时保持完整（第三章第 3 节的表）：`IrOp.__init__` 在这一行上面的源码注释写着「CompositeExplicitAutograd is not decomposed by ATen IR normalization in AOTAutograd」，节点能一直保留到 vLLM 的 lowering pass 来替换。求导规则没有注册，推理不做反向，用不到；
- 这时还没有任何 GPU 实现，`vllm_c` 等 provider 要等 `vllm/kernels/` 被导入时才登记进 `impls`（第六章）。

另外还有两条约定：

- 参数名以 `x` 开头的被当作激活（activation），`rms_norm` 里是 `x`，`fused_add_rms_norm` 里是 `x` 和 `x_residual`。原地修改的重载只允许修改激活；
- 参数不能是只能按关键字传的（keyword-only），否则构造时就抛 `ValueError`。源码给的理由是编译 pass 替换节点时不允许带关键字参数。

### 4. schema 怎样从签名推出来

`infer_schema` 按固定的规则把 Python 注解翻译成第三章第 2 节那种 schema 字符串：

| Python 参数 | schema 里的写法 | 规则 |
|---|---|---|
| `x: Tensor` | `Tensor x` | 张量 |
| `weight: Tensor | None` | `Tensor? weight` | 可以为空的类型加 `?` |
| `epsilon: float` | `float epsilon` | 浮点数 |
| `variance_size: int | None = None` | `SymInt? variance_size=None` | Python 的 `int` 写成 `SymInt`（可以是符号整数，编译时形状可能是符号）；默认值原样写进去 |
| 返回值 `-> Tensor` | `-> Tensor` | 一个张量输出 |

Table: rms_norm 的 Python 签名与推出的 schema

`SymInt` 是「符号整数」：编译时某个整数可能还不是具体的数，而是一个符号。vLLM 编译模型时不把 token 数当成固定的 4，而是记成符号（比如 `s0`），`x` 的形状记成 `[s0, 4096]`，同一份编译结果对 4 行、8 行、256 行都能用。参数写成 `SymInt`，就允许调用者传进一个由这类形状算出来的整数。

合起来，`rms_norm` 的契约 schema 是：

```text title="由 infer_schema 的映射规则推出的 rms_norm schema"
(Tensor x, Tensor? weight, float epsilon, SymInt? variance_size=None) -> Tensor
```

注意这个 schema 里**没有感叹号**：IR 算子是函数式的，不修改任何输入，输出是新分配的张量。对照第三章的 `_C::rms_norm`：

```text title="csrc/libtorch_stable/torch_bindings.cpp 里 _C::rms_norm 的 schema（v0.28.0）"
rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) -> ()
```

两份 schema 描述的是同一个计算，一份给编译器看（函数式，便于分析和融合），一份给 kernel 用（调用者管内存，省一次分配）。**契约层的 schema 是函数式的，实现层的 schema 可以不是**，第六章的 `vllm_c` provider 就是在两者之间做转换的那层胶水。用第二章的 `[4, 4096]` 输入画出来：

![函数式 schema 与调用者分配输出的 schema：输出缓冲区由谁分配](/img/in-post/anatomy-of-an-operator-out-variant.svg)

**说明**：

- 两种写法读写的缓冲区一样多：读 x（32 KiB）和 weight（8 KiB），写一块 32 KiB 的输出。差别只在 `torch.empty` 写在算子里面还是外面；
- 两种写法各自的好处在第三章第 2 节：调用者分配，调用者能决定输出放在哪；函数式，编译器看得懂；
- `vllm_c` 的函数体正好是下半部分的「调用者」：它在 Python 里 `torch.empty` 出 `output`，再交给 `_C.rms_norm`。从外面看，它又是上半部分那个函数式的算子。

### 5. 原地修改的重载

Llama 每层用两次 RMSNorm，attention 前一次、MLP 前一次；32 层之后再用一次，一共 65 次。除了第一层入口的那一次，其余 64 次都带着残差：vLLM 的 `LlamaDecoderLayer.forward` 把「加残差」和 RMSNorm 合在一次调用里。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM 的 Llama 解码层里两次 RMSNorm 的位置
flowchart TB
    IN["<b>层输入</b><br/>• hidden_states #91;4, 4096#93;<br/>• residual #91;4, 4096#93;（首层入口为 None）"]
    N1["<b>input_layernorm</b><br/>• 首层：存原输入为 residual，再归一化<br/>• 其余层：先相加更新 residual，再归一化"]
    AT["<b>self_attn</b><br/>• QKV 投影、attention、输出投影"]
    N2["<b>post_attention_layernorm</b><br/>• attention 输出 + residual，存为新 residual，再归一化"]
    ML["<b>mlp</b><br/>• gate、up、down 三个投影"]
    OUT["<b>交给下一层</b><br/>• hidden_states：MLP 输出<br/>• residual：未归一化的残差和"]
    IN --> N1
    N1 -- "归一化结果" --> AT
    N1 -- "未归一化的 residual" --> N2
    AT -- "attention 输出" --> N2
    N2 -- "归一化结果" --> ML
    N2 -- "未归一化的 residual" --> OUT
    ML --> OUT
```

**说明**：`residual` 是沿旁路传递的未归一化累加值。`fused_add_rms_norm` 把当前子层的输出加进去，返回两路：未归一化的和作为新 `residual`，归一化的结果送进 attention 或 MLP。MLP 的输出留到下一层开头再加；最后一层由模型末尾的 `self.norm` 完成这次相加和归一化。

带残差的调用写作 `hidden_states, residual = self.input_layernorm(hidden_states, residual)`。这一步要先算 `x + residual`，把和存回 `residual`，再对和做 RMSNorm。手写 kernel 最省的做法是原地改写两个输入，不分配新张量。

可是契约要求函数式。vLLM 的办法是注册时加 `allow_inplace=True`：

```python title="vllm/ir/ops/layernorm.py：fused_add_rms_norm 的注册（v0.28.0，节选）"
@register_op(allow_inplace=True)
def fused_add_rms_norm(
    x: Tensor,
    x_residual: Tensor,
    weight: Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> tuple[Tensor, Tensor]:
    ...
```

这时构造出来的是 `IrOpInplace`，它比 `IrOp` 多一个 `maybe_inplace` 重载，schema 由同一个参考实现推出，只是把激活标成可写：

```text title="fused_add_rms_norm 的两个重载（由 infer_schema 的映射规则推出）"
默认重载：
(Tensor x, Tensor x_residual, Tensor? weight,
 float epsilon, SymInt? variance_size=None) -> (Tensor, Tensor)

maybe_inplace：
(Tensor(a0!) x, Tensor(a1!) x_residual, Tensor? weight,
 float epsilon, SymInt? variance_size=None) -> (Tensor, Tensor)
```

**重载**是 PyTorch 算子的概念：同一个算子名下几个 schema 不同的版本，写成「算子名.重载名」，在 Dispatcher 表里各占一行，各自注册实现。`aten::add` 就有 `add.Tensor`、`add.out` 等几个（[《PyTorch 深度实践（06）：Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html#4-重载一个算子名下按-schema-区分的几个版本)）。这里的两个是 `vllm_ir::fused_add_rms_norm.default` 和 `vllm_ir::fused_add_rms_norm.maybe_inplace`，在 Python 里这样调：

```python title="调用 fused_add_rms_norm 的两个重载"
out, res = ir.ops.fused_add_rms_norm(x, residual, weight, eps)                # 默认重载
out, res = ir.ops.fused_add_rms_norm.maybe_inplace(x, residual, weight, eps)  # maybe_inplace 重载
```

`maybe_inplace` 是 `IrOpInplace` 对象上的一个属性，自己也有 `__call__` 和 `_inner_call`：torch wrap 开着时先经过 PyTorch 算子 `torch.ops.vllm_ir.fused_add_rms_norm.maybe_inplace`，它在 Dispatcher 表里的那一行同样往 `CompositeExplicitAutograd` 上注册了自己的 `_inner_call`。模型层 `RMSNorm.forward_native` 带残差时调的就是这个重载（`vllm/model_executor/layers/layernorm.py`）。

`Tensor(a0!)` 表示这个参数可能被原地写入，`a0` 是别名标记。调用 `maybe_inplace` 的人（这里是模型层的 `RMSNorm`）承诺：调用之后不再使用 `x` 和 `x_residual` 原来的值。于是实现可以原地写，也可以不写，「maybe」就是这个意思。

一个实现到底写不写原地，由这个 provider 注册时自己声明。算子级的 `allow_inplace` 和 provider 级的 `inplace` 是两个参数：

| 参数 | 写在哪 | 说的是什么 | `fused_add_rms_norm` 里 |
|---|---|---|---|
| `allow_inplace=True` | `@register_op`，整个算子一个 | 这个算子多注册一个 `maybe_inplace` 重载，允许调用者把输入让出来 | 契约文件里写了 |
| `inplace=True` | `register_impl`，每个 provider 一个 | 这个实现会原地改写激活参数，返回的就是传进来的那几个张量 | `vllm_c` 写了：它调 `_C.fused_add_rms_norm`，直接改写 `x` 和 `x_residual`<br/>`native` 没写：返回新张量 |

Table: allow_inplace 与 inplace 两个参数的区别

```python title="vllm/kernels/vllm_c.py：fused_add_rms_norm 的 vllm_c provider（v0.28.0，节选）"
@ir.ops.fused_add_rms_norm.register_impl(
    "vllm_c",
    supports_args=rms_add_no_var_size,
    supported=GPGPU_DEVICE,
    inplace=True,
)
def fused_add_rms_norm(
    x: Tensor,
    x_residual: Tensor,
    weight: Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> tuple[Tensor, Tensor]:
    assert variance_size is None
    torch.ops._C.fused_add_rms_norm(x, x_residual, weight, epsilon)
    return x, x_residual
```

节选省略了 ROCm 上的两个分支。经 `maybe_inplace` 调用时，这个原地实现直接作用在调用者的张量上；经默认重载调用时，默认重载仍然是函数式的，[第六章第 5 节](#5-原地实现怎样保持函数式语义)讲它怎样在原地实现之上保住函数式语义。

用一组小数看两个重载的差别：`x = [0, 1, 2, 3]`，`x_residual = [1, 1, 1, 1]`，`weight` 沿用第二章的 `[1, 0.5, 1.7, 1]`。`x + x_residual = [1, 2, 3, 4]`，正好是第二章的输入，所以归一化的结果也和第二章一样。

![fused_add_rms_norm 两个重载调用前后的缓冲区](/img/in-post/anatomy-of-an-operator-inplace-buffers.svg)

**说明**：

- 默认重载：调用前后 `x` 和 `x_residual` 都没变，两个结果放在新分配的张量里。真实形状下多分配两块 32 KiB，一层一次；
- `maybe_inplace`：没有新张量，`x` 变成归一化结果，`x_residual` 变成相加的和，返回的两个张量就是传进去的那两个。调用者之后只能用返回值，`x` 原来的 `[0, 1, 2, 3]` 已经没了；
- Llama 的解码层正好满足这个承诺：下一步只需要「归一化结果」送进 attention、「相加的和」作为新的残差，旧的 `x` 和 `x_residual` 都不再用。

### 6. 输入生成器

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：输入生成器造出的一组参数，原样交给每个 provider
flowchart TB
    G["<b>rms_norm.generate_inputs</b><br/>• num_tokens = 4，hidden_size = 4096，dtype = bf16"]
    A["<b>一组参数</b><br/>• x = randn(4, 4096)：bf16，32 KiB<br/>• weight = randn(4096)：bf16，有正有负<br/>• epsilon = 1e-5"]
    N["<b>native</b><br/>• 算出参考输出"]
    P["<b>其他 provider</b><br/>• vllm_c、oink、aiter 各算一份"]
    C["<b>逐元素比</b><br/>• 容忍度按本章第 2 节取"]
    G --> A
    A --> N
    A --> P
    N --> C
    P --> C
```

图里是测试怎样用它：给定 token 数、隐藏维度和数据类型，生成器造出一组参数，同一组参数交给参考实现和每个 provider，再逐元素比。生成器注册在参考实现的同一个文件里：

```python title="vllm/ir/ops/layernorm.py：rms_norm 的输入生成器（v0.28.0）"
@rms_norm.register_input_generator
def _rms_norm_input_generator(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    epsilon: float = 1e-5,
    device: torch.device | str | None = None,
) -> tuple:
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    weight = torch.randn(hidden_size, dtype=dtype, device=device)
    return x, weight, epsilon
```

它把「这个算子的合法输入长什么样」也放进了契约：给定 token 数、隐藏维度和数据类型，生成一组可以直接传给任何 provider 的参数。测试不用为每个 provider 各写一遍造数据的代码。比如 `generate_inputs(num_tokens=4, hidden_size=4096, dtype=torch.bfloat16)` 得到的正是第二章那组形状：`x` 是 `[4, 4096]` bf16，`weight` 是 4096 个 bf16，`epsilon` 取默认的 1e-5。`weight` 用 `randn` 生成而不是全 1，有正有负、大小不一，kernel 里把 `weight` 读错位置、漏乘一次，都会在比对里露出来。

## 六、写实现并注册

实现回答「在某块硬件上怎么算」。`rms_norm` 在 `vllm/kernels/` 下另外注册了三个实现。本章先看一个 provider 怎么写，再看它要声明的两种能力、注册时过的检查，最后把一个新 provider 从注册到被用上要过的几关排在一起。

### 1. 一个 provider 的写法：`vllm_c`

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一次 ir.ops.rms_norm 调用经过 vllm_c 走到 kernel（x 为 [4, 4096] bf16）
flowchart TB
    C["<b>模型层调用</b><br/>• ir.ops.rms_norm(x, weight, 1e-5, None)"]
    S["<b>选择</b><br/>• supported：H100 上为真<br/>• supports_args：接受这组参数<br/>• 没有 variance_size，weight 也是 bf16"]
    subgraph PY["vllm/kernels/vllm_c.py：Python provider"]
        direction TB
        E["<b>分配输出</b><br/>• output = torch.empty(x.shape)：bf16，32 KiB"]
        T["<b>调用 PyTorch 算子</b><br/>• torch.ops._C.rms_norm(output, x, weight, 1e-5)"]
        E --> T
    end
    subgraph CPP["第三章的 PyTorch 算子 _C::rms_norm"]
        direction TB
        D["<b>Dispatcher</b><br/>• CUDA 格：C++ 函数 rms_norm"]
        K["<b>rms_norm_kernel</b><br/>• 4 个线程块，结果写进 output"]
        D --> K
    end
    R["<b>返回 output</b><br/>• 从外面看是函数式的"]
    C --> S
    S -- "选中 vllm_c" --> PY
    PY --> CPP
    CPP --> R
```

图里是一次调用的全程，中间两层就是这一节要写的东西：上面一层是 Python 写的 provider，下面一层是第三章那个 PyTorch 算子。`vllm_c` 的注册是最典型的写法：

```python title="vllm/kernels/vllm_c.py：把 C++ kernel 注册成 rms_norm 的一个 provider（v0.28.0，节选）"
GPGPU_DEVICE = CUDA_ALIKE or current_platform.is_xpu()

# !ref sa
rms_no_var_size = lambda x, weight, epsilon, variance_size=None: (
    variance_size is None and (weight is None or weight.dtype == x.dtype)
)

@ir.ops.rms_norm.register_impl(
    "vllm_c", supports_args=rms_no_var_size, supported=GPGPU_DEVICE
)
def rms_norm(
    x: Tensor, weight: Tensor | None, epsilon: float, variance_size: int | None = None
) -> Tensor:
    assert variance_size is None
    # !ref glue +2
    output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    torch.ops._C.rms_norm(output, x, weight, epsilon)
    return output
```

节选省略了 ROCm 上把高维输入展平成二维的分支。

**说明**：

- [`supports_args`](#sa) 是一个和参考实现签名完全相同的函数，返回这组参数能不能用这个实现：C++ kernel 不支持 `variance_size`，也要求权重和输入同一种数据类型。图里「选择」那一步求的就是它；
- [函数体](#glue)就是第五章第 4 节说的胶水，图里的 Python provider 那一层：先按函数式契约分配输出，再按 C++ 算子的「调用者管内存」约定把它传进去；
- 函数签名照抄参考实现，连 `variance_size: int | None = None` 这个它根本不支持的参数也照抄。原因在本章第 4 节。

一个手写 kernel 的 provider 由三层文件组成，上面这段是最外面一层：

| 层 | 文件 | 内容 |
|---|---|---|
| CUDA kernel | `csrc/libtorch_stable/layernorm_kernels.cu` | 在 GPU 上算一行的 kernel<br/>按输入形状启动它的 C++ 函数 `rms_norm` |
| C++ 算子注册 | `csrc/libtorch_stable/torch_bindings.cpp` | 把 C++ 函数登记成 `torch.ops._C.rms_norm`（[第三章第 4 节](#4-把-kernel-挂到-cuda-键上)） |
| Python provider | `vllm/kernels/vllm_c.py` | 按契约的签名包一层<br/>声明能力 |

Table: vllm_c 这个 provider 的三层文件

下面两层就是第三章的 PyTorch 算子，`vllm_c` 只是在它外面按 IR 契约包了一层。kernel 里面怎样把一行分给线程、要读写多少显存，是选实现路线时算的账，在[《算子的实现路线》](/operator-implementation-routes.html)。

### 2. `rms_norm` 已有的四个 provider

四个 provider 放在一起：

| provider | 文件 | 最终调用 | `supported`：这个平台能不能用 | `supports_args`：这组参数能不能用 |
|---|---|---|---|---|
| `native` | `vllm/ir/ops/layernorm.py` | 一串 PyTorch 原语 | 恒为真 | 全部支持 |
| `vllm_c` | `vllm/kernels/vllm_c.py` | `torch.ops._C.rms_norm`（vLLM 自己的 CUDA kernel） | CUDA、ROCm、XPU | 没有 `variance_size`<br/>权重为空或与输入同 dtype |
| `oink` | `vllm/kernels/oink_ops.py` | `torch.ops.oink.rmsnorm`（外部插件注册的算子） | [compute capability](# "tip: NVIDIA 给每代 GPU 架构编的版本号：A100 是 8.0，H100 是 9.0，B200 是 10.0。kernel 用到的硬件指令要求这个号不低于某个值。") ≥ 10.0（Blackwell），且有插件注册了 `oink::rmsnorm` | 没有 `variance_size`<br/>权重不为空、连续、与输入同 dtype<br/>输入能不复制地看成二维，行步长满足对齐 |
| `aiter` | `vllm/kernels/aiter_ops.py` | `torch.ops.vllm_aiter.rms_norm`（AMD 的 AITER 库） | 装了 AITER | 没有 `variance_size`<br/>输入只能是 fp16 或 bf16<br/>权重为空或与输入同 dtype |

Table: rms_norm 的四个 provider（vLLM v0.28.0）

`oink` 的情况值得多看一眼：vLLM 不依赖 oink 这个包，`oink_ops.py` 的文件说明写着，外部插件通过 vLLM 的通用插件机制往 `oink::` 命名空间注册算子，注册了，这个 provider 就变成可用。**一个算子的实现可以来自引擎之外**，契约和选择机制都不用为它改一行。

![vLLM v0.28.0 中 rms_norm 的 IrOp 对象与四个 IrOpImpl](/img/in-post/anatomy-of-an-operator-irop-rms-norm.svg)

**说明**：

- 左边的 `IrOp` 是契约与选择的交汇点：`name`、`torch_op`、`_schema_str`、`_fake_fn` 属于契约和编译器接口，`impls` 是实现的登记簿，`_priority_impls` 是装表后的选择结果，`_tolerance_overrides` 和 `_input_generator` 属于测试；
- 右边四个 `IrOpImpl` 各带两道检查：`supported` 在注册时就算好，是一个布尔值；`supports_args` 是一个函数，每次选择时求值；
- 绿色的两个是 H100 上不开编译（`--enforce-eager`）时进了优先级表的；默认开编译时表里只有 `native`。`oink`、`aiter` 已经登记，但不在表里，不会被选中。

两道检查在 H100 上对三种调用的结果：调用一用第二章的那组输入，`x` 是 `[4, 4096]` 的 bf16，`weight` 也是 bf16，不带 `variance_size`；调用二把 `weight` 换成 fp32（输入仍是 bf16）；调用三带 `variance_size=4`，只用每行前 4 个数求平方均值。

| provider | `supported`（H100） | 调用一：bf16，`weight` bf16 | 调用二：`weight` 换成 fp32 | 调用三：`variance_size=4` |
|---|---|---|---|---|
| `native` | 真 | 接受 | 接受 | 接受 |
| `vllm_c` | 真 | 接受 | 拒绝：dtype 不一致 | 拒绝：不支持 `variance_size` |
| `oink` | 假：compute capability 9.0 < 10.0 | 不检查 | 不检查 | 不检查 |
| `aiter` | 假：没装 AITER | 不检查 | 不检查 | 不检查 |

Table: 三种调用在 H100 上各被哪些 provider 接受

`supported` 为假的 provider 在装表时就被拿掉了，调用时根本轮不到它的 `supports_args`。调用二、调用三在 H100 上都只剩 `native` 能接，所以优先级表的末尾必须有一个什么参数都接的实现，vLLM 在装表时保证这一点。上表和下一节的图按不开编译时的表 `vllm_c, native` 走；默认开编译时表里只有 `native`，三种调用在 lowering 时选中的都是 `native`。

### 3. `supported` 与 `supports_args` 为什么分开

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：H100 上 supported 与 supports_args 各在什么时候求值，以及上一节三种调用的结果
flowchart TB
    subgraph T1["启动时：一次"]
        direction TB
        P1["<b>四个 provider 的 supported</b><br/>• native：真<br/>• vllm_c：真，CUDA 平台<br/>• oink：假，compute capability 9.0<br/>• aiter：假，没装 AITER"]
        P0["<b>优先级名单</b><br/>• 平台默认：不开编译 vllm_c, native；开编译 native<br/>• 或部署者用 --ir-op-priority 指定"]
        P2["<b>装表</b><br/>• 名单里 supported 为假的去掉<br/>• 不开编译时的结果：vllm_c, native"]
        P1 --> P2
        P0 --> P2
    end
    subgraph T2["每次调用：按表的顺序求 supports_args"]
        direction TB
        C1["<b>调用一：weight 是 bf16</b><br/>• vllm_c 接受 → 用 vllm_c"]
        C2["<b>调用二：weight 是 fp32</b><br/>• vllm_c 拒绝 → native 接受 → 用 native"]
        C3["<b>调用三：variance_size=4</b><br/>• vllm_c 拒绝 → native 接受 → 用 native"]
        C1 ~~~ C2
        C2 ~~~ C3
    end
    T1 -- "表定下来以后" --> T2
```

两道检查都是「能不能用」，分开写是因为它们的求值时机和代价不同，图的上下两部分：

- `supported` 回答平台问题：这块硬件、这个库在不在。进程启动后不会变，注册时算一次，装表时就把不支持的过滤掉；
- `supports_args` 回答参数问题：这组张量的数据类型、形状、步长行不行。每次选择都要求值，所以要写得很便宜。

开发者写一个 provider 时要做的决定是：一个启用条件该写在哪。按条件依赖什么来分：

| 条件依赖什么 | 写在哪 | 什么时候求值 | 例子 |
|---|---|---|---|
| 平台：硬件型号、某个库装没装 | `supported` | 注册时一次 | `oink` 要求 compute capability ≥ 10.0 |
| 这一次调用的参数：数据类型、形状、步长 | `supports_args` | 每次选择 | `vllm_c` 不接 `variance_size` |
| 部署策略：是否启用某个 IR provider | 优先级表（`--ir-op-priority`） | worker 启动装表时 | `VLLM_USE_OINK_OPS` 打开时，平台把 `oink` 加进优先级表 |

Table: 一个启用条件该写在 supported、supports_args 还是优先级表

**说明**：

- `supports_args` 只能读张量的元数据（形状、数据类型、步长），不能读数值：开编译时它拿到的是没有数据的 Fake 张量；
- 第三行是 `register_impl` 的文档规定的：依赖全局状态的启用逻辑不该写在前两处。一个理由是编译缓存。vLLM 开编译时把编译结果存到磁盘，按一个哈希值（缓存键）索引，下次启动算出的键相同就直接加载、跳过编译。算进这个键的有优先级表，也有 `vllm/envs.py` 里登记过的环境变量（`envs.compile_factors()` 收集）；provider 自己读取的、没有登记的环境变量不进。它一变，键不变，磁盘上的旧编译结果仍按原来的选择编出，就会用错实现；
- 这张表只管 IR provider 的启用。不经过 IR 选择的开关不在其内：`VLLM_BATCH_INVARIANT` 打开后，模型层的 `forward_cuda` 直接调用批不变实现，不查优先级表；
- 两道检查在进程启动、每次调用、编译时各在哪一刻求值，[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#1-全貌启动时注册装表之后分两条执行路径)有一张图；缓存键由哪几段组成，在[同一篇](/operator-runtime-and-troubleshooting.html#4-编译缓存键)。

### 4. 注册时的检查

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：register_impl 构造 IrOpImpl 时的检查，以签名多了 block_size 的 my_kernel 为例
flowchart TB
    R["<b>import 注册 my_kernel 的模块</b><br/>• register_impl 构造 IrOpImpl"]
    K1["<b>① provider 名</b><br/>• 没被注册过，不是保留名"]
    K2["<b>② schema</b><br/>• infer_schema(impl_fn) 与参考实现的逐字相同"]
    K3["<b>③ 到 ⑤ supports_args 的签名</b><br/>• 没有只能按关键字传的参数<br/>• 参数个数与参考实现相同<br/>• 参数名、默认值逐个对应<br/>• 没传 supports_args 时整块跳过"]
    OK["<b>登记进 impls</b><br/>• 之后才轮到装表、选择"]
    E1["<b>AssertionError</b>"]
    E2["<b>ValueError</b><br/>• my_kernel 停在这里：末尾多了 SymInt block_size=256<br/>• 报错里两份 schema 并排打印"]
    E3["<b>ValueError</b>"]
    R --> K1
    K1 -- "通过" --> K2
    K2 -- "通过" --> K3
    K3 -- "通过" --> OK
    K1 -- "不通过" --> E1
    K2 -- "不通过" --> E2
    K3 -- "不通过" --> E3
    classDef err fill:#ffebee,stroke:#c62828
    class E1,E2,E3 err
```

`register_impl` 构造一个 `IrOpImpl`，构造函数在注册时就按图里的顺序做完下面这些检查，任何一项不满足都当场抛异常，进程在加载模型之前就退出：

1. 同一个 provider 名不能注册两次，也不能用保留的名字；
2. 实现函数用 `infer_schema` 推出的 schema，必须和参考实现的逐字相同。源码注释说这一项「管住了名字、类型和默认值」；
3. `supports_args` 不能有只能按关键字传的参数；
4. `supports_args` 的参数个数必须和参考实现相同；
5. `supports_args` 每个参数的名字和默认值必须和参考实现一一对应。源码注释给的理由是：签名一致，热路径上的分发就可以直接把参数原样转发，不用做任何适配。

第 2 项回答了本文的第二个核心问题。图里的 `my_kernel` 是这样一个新 provider，签名多了一个调参用的 `block_size: int = 256`：

```python title="一个签名多了参数的 provider（示意）"
@ir.ops.rms_norm.register_impl("my_kernel", supported=True)
def rms_norm(x, weight, epsilon, variance_size=None, block_size=256):
    ...
```

`infer_schema` 推出的 schema 末尾多了一段 `SymInt block_size=256`，和参考实现的不同。`IrOpImpl.__init__` 的这几行在 `import` 这个模块时就会执行：

```python title="vllm/ir/op.py：IrOpImpl.__init__ 里的 schema 检查（v0.28.0）"
# Enforce the exact same schema as the native implementation.
# This takes care of names, types, and defaults.
schema = infer_schema(impl_fn, mutates_args=[])
if schema != op._schema_str:
    raise ValueError(
        f"Implementation for provider {provider} has schema '{schema}' which "
        f"does not match native schema '{op._schema_str}' for op {op.name}."
    )
```

两份 schema 只有末尾不同（为了排版折成两行）：

```text title="参考实现与 my_kernel 推出的 schema（按 infer_schema 的映射规则写出）"
native：
(Tensor x, Tensor? weight, float epsilon,
 SymInt? variance_size=None) -> Tensor

my_kernel：
(Tensor x, Tensor? weight, float epsilon,
 SymInt? variance_size=None, SymInt block_size=256) -> Tensor
```

比较的是整个字符串，所以下面这些改动同样过不了：把 `epsilon` 改名成 `eps`、把 `variance_size` 的默认值改成 `0`、把 `weight` 的注解去掉 `| None`。错误在 `import vllm.kernels` 时抛出（`vllm/model_executor/layers/layernorm.py` 在文件开头就导入它），这时模型权重还没开始加载，报错信息里两份 schema 并排打印。

**签名不一致在注册时失败，参数不支持在调用时回退**：前者是契约错了，越早暴露越好；后者是这个实现做不了这组参数，交给表里的下一个实现。`block_size` 这类调参的东西属于实现内部，应该写在函数体里或者调优配置里，不能扩进契约。

### 5. 原地实现怎样保持函数式语义

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：fused_add_rms_norm 的两个重载调用原地实现 vllm_c 时，输入有没有被改写（第五章第 5 节的小例子）
flowchart LR
    subgraph DF["默认重载：经过 func_impl_fn"]
        direction TB
        A1["<b>调用</b><br/>• x = #91;0, 1, 2, 3#93;，x_residual = #91;1, 1, 1, 1#93;"]
        A2["<b>clone 激活参数</b><br/>• activation_indices：第 0、1 个<br/>• 得到副本 x′、x_residual′"]
        A3["<b>impl_fn 在副本上原地写</b><br/>• x′ = 对 #91;1, 2, 3, 4#93; 归一化的结果<br/>• x_residual′ = #91;1, 2, 3, 4#93;"]
        A4["<b>返回 x′、x_residual′</b><br/>• x、x_residual 原值未动"]
        A1 --> A2
        A2 --> A3
        A3 --> A4
    end
    subgraph MI["maybe_inplace：直接调用 impl_fn"]
        direction TB
        B1["<b>调用</b><br/>• x = #91;0, 1, 2, 3#93;，x_residual = #91;1, 1, 1, 1#93;"]
        B3["<b>impl_fn 在原张量上写</b><br/>• x = 对 #91;1, 2, 3, 4#93; 归一化的结果<br/>• x_residual = #91;1, 2, 3, 4#93;"]
        B4["<b>返回 x、x_residual 本身</b><br/>• 原值没了，调用者承诺不再用"]
        B1 --> B3
        B3 --> B4
    end
    DF ~~~ MI
```

第五章第 5 节说过，`fused_add_rms_norm` 的 `vllm_c` provider 注册时带了 `inplace=True`，它会原地改写 `x` 和 `x_residual`。可默认重载的契约是函数式的，编译器假定调用后输入不变。`IrOpImpl.func_impl_fn` 处理这个矛盾，图的左边就是它做的事：

```python title="vllm/ir/op.py：IrOpImpl.func_impl_fn（v0.28.0，节选）"
def func_impl_fn(self, *args, **kwargs) -> Any:
    if not self.inplace:
        return self.impl_fn(*args, **kwargs)

    # copy activations to ensure functional semantics
    new_args = list(args)
    # !ref clone-loop +3
    for i in self.op.activation_indices:
        assert isinstance(args[i], torch.Tensor)
        new_args[i] = args[i].clone()

    return self.impl_fn(*new_args, **kwargs)
```

**说明**：

- 实现不是原地的，直接调用；
- 实现是原地的，[把每个激活参数 `clone()` 一份](#clone-loop)，在副本上调用，原输入不受影响。`activation_indices` 是第五章第 3 节那条约定算出来的：参数名以 `x` 开头的位置，`fused_add_rms_norm` 里是第 0 和第 1 个。

拿第五章第 5 节的小例子对照：默认重载那一列里「`x`、`x_residual` 原值未动，另有两个新张量」，在 `vllm_c` 上就是这样做到的。两个新张量其实是 `x` 和 `x_residual` 的副本，`_C.fused_add_rms_norm` 在副本上原地写完，函数把副本返回。

默认重载的调用，以及开编译时把节点替换成具体实现的 pass，用的都是 `func_impl_fn`。代价是拷贝：真实形状下每次调用复制两块 32 KiB；一步 decode 里 `fused_add_rms_norm` 调用 64 次（除第一层的 `input_layernorm` 外，每个 RMSNorm 都带残差），都走默认重载就是 128 次拷贝。想省掉拷贝的调用者，改调 `maybe_inplace` 重载，它直接调用 `impl_fn`，不复制。模型层的 `RMSNorm` 走的就是这条路。

### 6. 一个新 provider 依次经过的四关

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个新 provider 从写完到被用上依次经过的四关，每关不过时的表现
flowchart TB
    G1["<b>① 注册</b><br/>• import 时，IrOpImpl.__init__<br/>• 查名字、schema、supports_args 的签名"]
    G2["<b>② 装表</b><br/>• worker 启动时，_filter_priority_impls<br/>• 查 supported"]
    G3["<b>③ 选择</b><br/>• 不开编译每次调用、开编译每个节点一次<br/>• IrOp.dispatch 求 supports_args"]
    G4["<b>④ 测试</b><br/>• CI 里的 test_impls<br/>• 与 native 比对等四项"]
    U["<b>被用上</b>"]
    F1["<b>抛异常</b><br/>• AssertionError 或 ValueError<br/>• 进程在加载模型前退出"]
    F2["<b>不报错，从表里去掉</b>"]
    F3["<b>不报错，轮到表里的下一个</b><br/>• 不开编译时记一条 debug 日志"]
    F4["<b>用例失败</b>"]
    G1 -- "通过" --> G2
    G2 -- "通过" --> G3
    G3 -- "通过" --> G4
    G4 -- "通过" --> U
    G1 -- "不过" --> F1
    G2 -- "不过" --> F2
    G3 -- "不过" --> F3
    G4 -- "不过" --> F4
    classDef err fill:#ffebee,stroke:#c62828
    classDef fb fill:#eceff1,stroke:#607d8b
    class F1,F4 err
    class F2,F3 fb
```

一个新 provider 从写完到被线上用到，按时间先后过图里的四关。红色的两关不过会报错，灰色的两关不过不报错，只是这个 provider 没被用上。逐关的细节：

| 关 | 发生在 | 检查什么 | 不过时的表现 |
|---|---|---|---|
| ① 注册 | `import` 注册它的模块时<br/>（`IrOpImpl.__init__`） | provider 名没被占用、不是保留名<br/>schema 与参考实现逐字相同<br/>`supports_args` 的参数个数、名字、默认值与参考实现一致 | 第一项抛 `AssertionError`，后两项抛 `ValueError`<br/>进程在加载模型前退出 |
| ② 装表 | worker 启动时，或测试里 `set_priority` 时<br/>（`_filter_priority_impls`） | `supported` | 不报错，这个 provider 从表里去掉 |
| ③ 选择 | 不开编译：每次调用<br/>开编译：编译时每个节点一次<br/>（`IrOp.dispatch`） | `supports_args` 对这组参数的返回值 | 不报错，轮到表里的下一个<br/>不开编译时记一条 debug 日志 |
| ④ 测试 | CI<br/>（`test_impls`） | 输出与 `native` 的差在容忍度内等四项（[第七章](#七测试与参考实现自动比对)） | 用例失败 |

Table: 一个新 provider 依次经过的四关

**说明**：

- **被拒的是 ①**：签名属于契约，契约不符在导入时就报错，报错信息里两份 schema 并排打印；
- **回退的是 ②、③**：这个实现在这个平台、这组参数上做不了，交给表里的下一个，用户看不到报错；
- 回退没有报错，所以「注册上了、测试也过了、线上却没被用到」是可能的：provider 不在优先级表里，或者线上的参数它不接。怎样查实际选中了谁，在[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

**练习：给 `rms_norm` 加一个 provider。** 下面这个 provider 用 PyTorch 原语按「连乘完再舍入」的顺序算，任何平台都能跑，不接 `variance_size`：

```python title="练习：一个按「连乘完再舍入」顺序计算的 rms_norm provider"
import torch
from torch import Tensor

from vllm import ir


def _no_var_size(x, weight, epsilon, variance_size=None):
    return variance_size is None


@ir.ops.rms_norm.register_impl("fp32_mul", supported=True, supports_args=_no_var_size)
def rms_norm(
    x: Tensor, weight: Tensor | None, epsilon: float, variance_size: int | None = None
) -> Tensor:
    xf = x.to(torch.float32)
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + epsilon)
    out = xf * r
    if weight is not None:
        out = out * weight.to(torch.float32)
    return out.to(x.dtype)
```

**先在 CPU 上验证机制。** Clone vLLM 的 `v0.28.0` 源码，把上面的 provider 存成 `fp32_mul.py`，放在源码根目录。将下段存成同目录的 `check_fp32_mul.py`，用装有 PyTorch 2.14.0 的 Python 运行 `python check_fp32_mul.py`。它绕开 vLLM 的包启动，只替换日志接入和 IR 用到的正则模块；注册、装表、选择和参考实现都来自 vLLM 源码。不安装 vLLM，也不需要 GPU。

```python title="CPU 练习：查契约、比数值、断言回退"
import logging
from pathlib import Path
import re
import sys
from types import ModuleType

import torch


def source_package(name, path):
    package = ModuleType(name)
    package.__path__ = [str(path)]
    sys.modules[name] = package
    return package


source = Path(__file__).resolve().parent / "vllm"
source_package("vllm", source)
sys.modules["regex"] = re
logger = ModuleType("vllm.logger")
logger.init_logger = logging.getLogger
sys.modules[logger.__name__] = logger
logging_utils = source_package("vllm.logging_utils", source / "logging_utils")

from vllm.logging_utils.lazy import lazy
from vllm.logging_utils.torch_tensor import tensors_str_no_data

logging_utils.lazy = lazy
logging_utils.tensors_str_no_data = tensors_str_no_data

import fp32_mul
from vllm import ir

torch.manual_seed(0)
op = ir.ops.rms_norm
args = op.generate_inputs(
    num_tokens=8, hidden_size=4096, dtype=torch.bfloat16, device="cpu"
)
impl = op.impls["fp32_mul"]
with op.set_priority(["fp32_mul", "native"]):
    print("priority:", op.get_priority())
    if impl.supported:
        assert op.dispatch(*args).provider == "fp32_mul"
        ref = op.impls["native"].impl_fn(*args)
        torch.testing.assert_close(op(*args), ref, **op.get_tolerance(ref.dtype))
        print("bf16 numerical check: PASS")
    else:
        assert op.dispatch(*args).provider == "native"
    assert not impl.supports_args(*args, variance_size=4)
    picked = op.dispatch(*args, variance_size=4).provider
    assert picked == "native"
    print("variance_size=4:", picked)
```

PyTorch 2.14.0 CPU、vLLM v0.28.0 IR 源码上的输出：

```text title="CPU 练习的实跑输出"
priority: ['fp32_mul', 'native']
bf16 numerical check: PASS
variance_size=4: native
```

只把签名里的 `epsilon` 改成 `eps` 再跑：导入时报 `ValueError`，两份 schema 分别出现 `float eps` 和 `float epsilon`。恢复签名、改成 `supported=False` 再跑：第一行变成 `priority: ['native']`。连同脚本最后那次带 `variance_size=4` 的调用，三种情况各停在一关：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：CPU 练习里的三种情况分别停在四关中的哪一关
flowchart LR
    M1["<b>签名里 epsilon 改成 eps</b>"]
    M2["<b>注册时 supported=False</b>"]
    M3["<b>调用时传 variance_size=4</b>"]
    G1["<b>① 注册</b><br/>• import 时 ValueError<br/>• 两份 schema：float eps 对 float epsilon"]
    G2["<b>② 装表</b><br/>• 不报错，priority 变成 #91;'native'#93;"]
    G3["<b>③ 选择</b><br/>• 不报错，dispatch 选中 native"]
    M1 -- "停在" --> G1
    M2 -- "停在" --> G2
    M3 -- "回退在" --> G3
    classDef err fill:#ffebee,stroke:#c62828
    classDef fb fill:#eceff1,stroke:#607d8b
    class G1 err
    class G2,G3 fb
```

第一种没注册成功，第二种注册了但没装进表，第三种装进了表、只是这组参数不合用，是三回事。

**再在 GPU 上跑集成测试。** 在装好 vLLM v0.28.0 对应开发依赖的 GPU 环境中，把 provider 放进 `vllm/kernels/fp32_mul.py`，在 `vllm/kernels/__init__.py` 中导入它，再执行 `pytest tests/kernels/ir/test_layernorm.py -k fp32_mul`。它会把 `supported=True` 的新 provider 纳入 [`test_impls` 的矩阵](#1-test_impls-做的四项比对)。这个测试类在普通 CPU 平台上会跳过，跳过不算通过。若还要运行不带 `-k` 的整个文件，先把新名字加入 `test_rms_norm_registration` 的预期字典与 `test_torch_opcheck` 的 provider 名单。

## 七、测试：与参考实现自动比对

> **一个新 provider 用什么证据证明它没算错？[^q2]**

测试回答「怎样证明一个新实现是对的」。契约已经给了基准（参考实现）、允许的差（容忍度）和输入（输入生成器），测试把这三样接起来。

### 1. `test_impls` 做的四项比对

`tests/kernels/ir/test_layernorm.py` 用参数化把每个可用的 provider（`native` 除外）跑一遍：数据类型取 fp16、bf16、fp32 三种，token 数取 1、8、17、32、512、2048 六种，隐藏维度取 2048、4096、5120、7168、8192 五种（对应 Llama 3.2 1B、Llama 3 8B、Llama 4 Scout、DeepSeek V3、Llama 3 70B），epsilon 取 1e-6、1e-5 两种。在 H100 上可用的 provider 只有 `vllm_c`，参数化出 3 × 6 × 5 × 2 = 180 组。`supports_args` 不接的组合会被跳过，不算失败；生成器给出的输入 `vllm_c` 全部接受，所以这 180 组都真正执行。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：test_impls 对一个 provider、一组参数做的四项比对
flowchart TB
    G["<b>输入生成器</b><br/>• generate_inputs(num_tokens, hidden_size, dtype, epsilon)<br/>• 得到 x、weight、epsilon"]
    S{"supports_args 接受吗"}
    SK["<b>跳过这一组</b>"]
    C1["<b>① 和参考实现比</b><br/>• 输出与 native 的输出<br/>• 用这个算子、这个 dtype 的容忍度"]
    C2["<b>② 经过分发和直接调用比</b><br/>• set_priority(#91;provider, native#93;) 后调用 ir.ops.rms_norm<br/>• 与直接调用 impl_fn 逐位相同"]
    C3["<b>③ 不支持的参数被拒绝</b><br/>• supports_args(x, weight, eps, 4) 为假"]
    C4["<b>④ weight 为空等于全 1</b><br/>• impl_fn(x, None, eps)<br/>• 与 impl_fn(x, ones, eps) 在容忍度内相同"]
    G --> S
    S -- "否" --> SK
    S -- "是" --> C1
    C1 --> C2
    C2 --> C3
    C3 --> C4
```

**说明**：

1. **和参考实现比**：同一组输入，provider 的输出和 `native` 的输出用[第二章第 4 节](#4-什么样的输出算对atol-与-rtol)和第五章第 2 节的容忍度比。第二章那个差一格的 1.8671875 就是在这里被判为通过的；超了，报错信息里直接提示「用 `ir.ops.rms_norm.override_tolerance(...)` 调整」；
2. **经过分发和直接调用比**：两次结果要**逐位相同**（atol 和 rtol 都是 0），证明分发层只是转发，没有改动参数或结果；
3. **不支持的参数确实被拒绝**：这项测试只断言 `supports_args` 对 `variance_size=4` 返回假，位置参数和关键字参数各检查一次；不检查最后选中了谁。上面的练习另用 `dispatch(...).provider` 断言在 `[fp32_mul, native]` 这张表上选到了 `native`；
4. **`weight` 为空的行为**：不传 `weight` 和传一个全 1 的 `weight` 结果要相同，对应参考实现里 `if weight is not None` 那个分支。

### 2. `native` 的用例与 `opcheck`

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：test_impls 之外的两个用例：native 自己的性质与经分发的 opcheck
flowchart LR
    subgraph NS["test_native_semantics：基准自己对不对"]
        direction TB
        N0["<b>输入</b><br/>• generate_inputs(num_tokens=4, hidden_size=8)"]
        N1["<b>四条性质</b><br/>• 形状、数据类型、设备与输入一致<br/>• x 放大 2 倍，输出不变<br/>• 除掉 weight 后每行平方均值接近 1<br/>• weight 为空等于全 1"]
        N0 --> N1
    end
    subgraph OC["test_torch_opcheck：与编译器的接口"]
        direction TB
        O0["<b>provider 名单，写在测试里</b><br/>• vllm_c、aiter、native<br/>• supported 为假的跳过：H100 上跳过 aiter"]
        O1["<b>set_priority(#91;provider, native#93;)</b>"]
        O2["<b>opcheck(torch.ops.vllm_ir.rms_norm, args)</b><br/>• 经分发调用到这个 provider"]
        O0 --> O1
        O1 --> O2
    end
    NS ~~~ OC
```

`native` 不进 `test_impls`，它是比对的基准，图的左边是它自己的用例。它自己的性质由 `test_native_semantics` 检查：输出的形状、数据类型、设备与输入一致，输入放大 2 倍输出不变，除掉 `weight` 后每行的平方均值接近 1，`weight` 为空等于全 1。

图的右边 `test_torch_opcheck` 是另一个独立的用例：对 `vllm_c`、`aiter`、`native` 三个 provider（平台不支持的跳过）各把优先级设成 `[provider, native]`，经分发对 `torch.ops.vllm_ir.rms_norm` 跑第三章第 6 节的 `torch.library.opcheck`。这三个名字是写在测试里的，新 provider 要自己加进去。这一项保护的是与编译器的接口：Fake 实现推出的形状和真实输出对不上，编译后的图就会出错。

### 3. 三类检查各挡一种错

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：几种实现错误分别被哪一项检查挡住
flowchart LR
    E1["<b>kernel 在 bf16 里累加平方和</b>"]
    E2["<b>分发层没有原样转发参数</b>"]
    E3["<b>supports_args 漏了 variance_size</b>"]
    E4["<b>weight 为 None 时漏了分支</b>"]
    E5["<b>Fake 推出的元数据和真实输出对不上</b>"]
    C1["<b>① 和参考实现比</b><br/>• 差值超出容忍度"]
    C2["<b>② 经过分发和直接调用比</b><br/>• 两次结果不是逐位相同"]
    C3["<b>③ 不支持的参数被拒绝</b><br/>• supports_args 对 variance_size=4 返回了真"]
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

**一个新 provider 只要注册上、`supported` 为真，测试矩阵中它接受的组合就自动进入这四项比对**；矩阵以外的参数仍需另写用例。

图里左边是写 provider 时容易犯的错，右边是挡住它的那一项，按颜色分成三类：

- 数值比对（①、④，绿色）挡算错，第五章第 1 节那种 bf16 累加就会在 ① 露出来；
- 分发与拒绝的断言（②、③，橙色）分别检查分发结果与直接调用是否一致，以及能力声明是否拒绝了不支持的参数；
- `opcheck`（蓝色）挡编译期推出的形状、类型与真实输出不一致。

在装了 vLLM 开发环境的 GPU 机器上，这个文件的全部用例用一条命令运行：

```bash title="运行 rms_norm 与 fused_add_rms_norm 的 IR 算子测试"
pytest tests/kernels/ir/test_layernorm.py
```

## 八、对照：PyTorch 算子与 vLLM IR 算子

### 1. 两层各交出什么

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：同一个 rms_norm 的两层：vLLM IR 算子的 vllm_c 落到下层的 PyTorch 算子
flowchart TB
    subgraph IR["vLLM IR 算子 rms_norm：vLLM 自己加的一层（第五到七章）"]
        I1["<b>契约</b><br/>• 参考实现就是语义<br/>• 容忍度按数据类型<br/>• schema 从签名推出，函数式"]
        I2["<b>选择</b><br/>• 优先级表 vllm_c, native<br/>• supported、supports_args"]
        I3["<b>provider vllm_c</b><br/>• 分配输出，调用下层算子"]
        I4["<b>测试与交付</b><br/>• test_impls 自动比对<br/>• 纯 Python，随 vLLM 发布"]
    end
    subgraph PT["PyTorch 算子 _C::rms_norm：各引擎通用的一层（第三章）"]
        P1["<b>schema</b><br/>• 手写字符串<br/>• 调用者分配输出"]
        P2["<b>Dispatcher 的 CUDA 格</b><br/>• C++ 函数 rms_norm<br/>• 启动 rms_norm_kernel"]
        P3["<b>测试与交付</b><br/>• 数值比对与 opcheck<br/>• .so 打进 wheel"]
    end
    SG["<b>SGLang 的 RMSNorm</b><br/>• ROCm 上没开 AITER 时"]
    I3 -- "torch.ops._C.rms_norm" --> P2
    SG -. "同样调用" .-> P2
    classDef def fill:#fff3e0,stroke:#b45309
    classDef keep fill:#e8f5e9,stroke:#2e7d32
    class I1,I2,I3,I4 def
    class P1,P2,P3 keep
```

图里上层是 vLLM 自己加的 IR 算子，下层是第三章那个 PyTorch 算子；`vllm_c` 这个 provider 往下调用的就是下层的 `_C::rms_norm`，SGLang 在 ROCm 上也直接调用它。两层各交出的东西逐项放在一起：

| 部分 | PyTorch 算子 `_C::rms_norm`（第三章） | vLLM IR 算子 `rms_norm`（第五到七章） |
|---|---|---|
| 语义 | 没有单独的定义，kernel 算出什么就是什么 | 参考实现，一个用 PyTorch 原语写的函数 |
| 什么算对 | 各个测试里自己写 atol、rtol | `tolerances.py` 按数据类型统一给，放宽要写在契约文件里 |
| schema | 手写字符串，调用者分配输出（`Tensor!`、`-> ()`） | 从参考实现的签名推出，函数式 |
| 实现 | 每个 DispatchKey 一个 | 每个 provider 一个，同一平台可以有多个 |
| 选择 | Dispatcher 按张量的 DispatchKey | 优先级表加 `supported`、`supports_args` |
| 编译时 | 调用者已给定 `result` 的元数据，Fake 路径直接返回 `None`；节点不透明 | 参考实现兼作 Fake 实现；节点可被 lowering pass 换成选中的实现 |
| 测试 | 数值比对与 `opcheck` | `test_impls` 自动覆盖每个 provider，另有 `opcheck` |
| 交付 | `STABLE_TORCH_LIBRARY` 注册、`.so`、wheel | 纯 Python，随 vLLM 的包发布 |
| 错了在哪里暴露 | 导入 `.so` 时 `ImportError`；schema 与实现不符，`opcheck` 失败 | 签名不符：导入时 `ValueError`<br/>平台或参数不支持：装表、选择时回退 |

Table: 同一个 rms_norm 在 PyTorch 算子与 vLLM IR 算子两层各交出什么

**说明**：

- 左列是 PyTorch 的规矩，与引擎无关：SGLang 在 ROCm 上直接调用的就是这个 `_C::rms_norm`。右列是 vLLM 自己加的一层；SGLang 的选择做在模型层的 `BaseFusedOp` 里（外层的 backend 优先级加平台方法，第四章第 1 节），不在算子层；
- 两层不是二选一：vLLM IR 算子的 `vllm_c` provider 底下就是左列那个 PyTorch 算子。

算子还有两样东西在运行时起作用：**选择**（这一次用哪个实现）和**与编译器的接口**（编译器怎样把它留在图里、换成具体实现）。它们不由每个算子的开发者各写一遍，而是 vLLM IR 这一层统一提供的（`IrOp.dispatch`、优先级表、`VllmIRLoweringPass`）；开发者通过 `supported`、`supports_args` 和函数式的参考实现与它们对接。这两样在[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

### 2. 训练侧的算子多交什么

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

上面两层都是推理侧。PyTorch 自己也有 RMSNorm，它面向训练。图里是同一个 `[4, 4096]` 输入在两边的差别：训练的前向多交一个 `rstd`，autograd 把它存下来，留给反向用；推理的前向算完就结束。

六样东西（契约、实现、选择、与编译器的接口、测试、交付）在 PyTorch v2.14.0 里各有对应物：

| 组成部分 | PyTorch v2.14.0 | vLLM v0.28.0 |
|---|---|---|
| 契约 | `native_functions.yaml` 的 2585 个 schema 条目<br/>`derivatives.yaml` 的 688 条求导规则<br/>`tags.yaml` 的标签（193 个条目带 [`core`](# "tip: core 标签标出 core ATen 算子集：编译器后端只需支持的一小组基础算子，其余算子都能分解成它们。")） | IR 算子的参考实现与推出的 schema<br/>`STABLE_TORCH_LIBRARY_FRAGMENT` 里的 schema 字符串 |
| 实现 | `aten/src/ATen/native/` 下各设备的 kernel<br/>cuBLAS、cuDNN 调用<br/>`CompositeImplicitAutograd` 的组合实现 | `vllm/kernels/` 下的 provider<br/>`csrc/` 下的 CUDA kernel |
| 选择 | Dispatcher（按 DispatchKey）<br/>cuBLAS、cuDNN 内部的启发式 | `CustomOp`、IR 优先级表、[`choose_mp_linear_kernel`](# "tip: vLLM 给量化权重的线性层选 kernel 的函数：按 GPU 的 compute capability 和量化格式，在本平台的候选 kernel 列表里取第一个能实现的。") |
| 与编译器的接口 | Meta / Fake 实现<br/>[decomposition 表](# "tip: 算子到分解函数的对照表：编译时把一个算子换成用更基础的算子写成的版本，见第三章第 3 节的提示块。")<br/>core ATen 算子集 | Fake 实现<br/>`VllmIRLoweringPass`<br/>编译缓存键 |
| 测试 | [OpInfo](# "tip: PyTorch 测试用的算子描述库：每个算子一条记录，带样例输入的生成函数、支持的数据类型等，各类测试按它自动生成用例。") 测试数据库<br/>`torch.library.opcheck`、[`gradcheck`](# "tip: 用有限差分数值地验证求导规则算出的梯度对不对。") | `tolerances.py`、输入生成器、`tests/kernels/ir/` |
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

同一个 RMSNorm，训练要多出一个输出、一条求导规则和一个反向 kernel。训练侧还要多出哪些东西，是[《训练侧算子》](/training-side-operators.html)一篇的内容；两边放在一起对照，是[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)一篇的内容。

### 3. 缺一步会怎样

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

成熟的框架里也能找到这些痕迹，而且框架自己通常知道：CUDA 平台用环境变量 `VLLM_USE_OINK_OPS` 把 `oink` 加进优先级表，旁边的 TODO 写着「这个环境变量应该删掉，用户可以直接用 IR 优先级配置」；`CustomOp.maybe_compile` 的注释提醒，不透明算子内部即使编译了 `forward_native`，也得不到跨算子的融合。

## 九、本文小结

1. **开发一个算子分两层**：PyTorch 算子这一层交出 schema、各 DispatchKey 上的实现、Fake 实现、测试和 `.so`，各推理引擎都一样；vLLM 在上面加一层 IR 算子，交出契约、provider 和测试。kernel 只是其中一步。
2. **算对的定义**：同一个公式的两种舍入顺序差一格，都对。「算对」定义成每个元素与基准的差不超过 atol + rtol × 基准值；atol 是固定的差，给接近 0 的元素兜底，rtol 是比例，随数值大小变化。bf16 在 1.86 附近允许上下各 3 格。
3. **PyTorch 算子**：schema 写明参数和哪些会被改写；一个 DispatchKey 只挂一个实现。AOTAutograd 展开 `CompositeImplicitAutograd`，默认保留 `CompositeExplicitAutograd` 和后端键上的节点。只改写参数数据、不返回值的自定义算子可走空操作的 Fake 路径；`opcheck` 检查登记是否合规、编译后的行为是否一致；stable ABI 让 `.so` 不随 PyTorch 版本重编。
4. **为什么不够**：同一块 GPU 上有多个实现时，DispatchKey 没处放；按平台分方法（vLLM 的 `CustomOp`、SGLang `RMSNorm` 的 `forward_cuda`）把方法体里的选择写成 `if`，外层配不了也看不到；编译器既要能拆开的原语，又要能整体替换的节点。vLLM 的办法是把语义、实现和选择分开，做成 IR 算子。
5. **IR 算子的契约**：`rms_norm` 的契约是一个用 PyTorch 原语写的函数，连「规约在 fp32 里做」这样的细节也写在函数体里；schema 由 `infer_schema` 从签名推出，是函数式的；IR 算子挂在 `CompositeExplicitAutograd` 上，编译时保持完整；放宽容忍度要写在契约文件里并写明原因；需要原地修改时用 `allow_inplace=True` 多注册一个 `maybe_inplace` 重载。
6. **实现**：`rms_norm` 有 `native`、`vllm_c`、`oink`、`aiter` 四个 provider，可以来自引擎之外。`supported` 管平台，注册时算一次；`supports_args` 管参数，每次选择时求值，只能看形状、数据类型这类元数据。
7. **被拒与回退**：签名与参考实现不是逐字相同，导入时抛 `ValueError`；平台不支持，装表时被去掉；参数不支持，选择时轮到下一个。后两种都不报错。
8. **测试**：每个注册上、`supported` 为真的 provider 自动进入 `test_impls`，和参考实现做四项比对；`opcheck` 检查 schema、Fake 实现和真实实现三者一致。
9. **训练与推理的重心不同**：PyTorch 的契约最重（求导规则、为反向多返回的 `rstd`），选择最薄；推理引擎的选择最厚。

## 十、自测

1. vLLM v0.28.0 里，`rms_norm` 的语义由什么定义？一个新 provider 在 bf16 上的输出和它差多少算对？

   <details markdown="1"><summary>答案</summary>
   由 `vllm/ir/ops/layernorm.py` 里那段参考实现定义：转 fp32 算平方均值，乘权重后转回输入的数据类型。bf16 用 `tolerances.py` 的默认值：每个元素满足 $$\lvert a - e \rvert \le 10^{-3} + 1.6 \times 10^{-2} \times \lvert e \rvert$$ 就算对。`rms_norm` 只对 float16 单独放宽，bf16 没有放宽。
   </details>

2. 开发 `rms_norm` 的四步各交出什么文件？给它加一个手写 CUDA kernel 的 provider，要动其中哪几个？

   <details markdown="1"><summary>答案</summary>
   契约在 `vllm/ir/ops/layernorm.py`；实现在 `vllm/kernels/` 下的 Python 文件和 `csrc/libtorch_stable/` 下的 C++ / CUDA 源码；测试在 `tests/kernels/ir/test_layernorm.py`；交付是 `torch_bindings.cpp` 里的注册和 `CMakeLists.txt`。加一个手写 kernel 的 provider 不动契约，要写三层：`.cu` 里的 kernel 与启动它的 C++ 函数、`torch_bindings.cpp` 里的 schema 与实现注册、`vllm/kernels/` 下的 Python provider。`test_impls` 会自动覆盖它；`test_torch_opcheck` 的 provider 名单是写死的，要自己加。
   </details>

3. 一个 provider 的 `supports_args` 写成 `lambda x, weight, eps, variance_size=None: ...`（第三个参数名是 `eps`，参考实现里叫 `epsilon`），会发生什么？

   <details markdown="1"><summary>答案</summary>
   注册时抛 `ValueError`。`IrOpImpl.__init__` 逐个比较 `supports_args` 和参考实现的参数名与默认值，`eps` 和 `epsilon` 对不上就报错。要求一致是为了让 `dispatch` 在热路径上把参数原样转发给 `supports_args`。
   </details>

4. 有人想让某个 provider 只在环境变量 `MY_FAST_RMS=1` 时启用，于是在 `supports_args` 里读这个环境变量。这样写有什么问题？应该怎样写？

   <details markdown="1"><summary>答案</summary>
   `MY_FAST_RMS` 没有登记在 `vllm/envs.py` 里，不进编译缓存键，`supports_args` 的结果也不进：开编译时，这个环境变量变了，磁盘上缓存的编译结果仍然是按旧的选择编出来的，会用错实现。`register_impl` 的文档要求依赖全局状态的启用逻辑写进优先级表：部署者用 `--ir-op-priority.rms_norm=...` 把它排进去，优先级表本身进缓存键。
   </details>

5. `fused_add_rms_norm` 的 `vllm_c` 实现是原地改写输入的，而默认重载的契约是函数式的。经默认重载调用时，怎样保证输入不被改写？代价是什么？

   <details markdown="1"><summary>答案</summary>
   默认重载调用的是 `func_impl_fn`：对原地实现，它先把所有激活参数（`x`、`x_residual`）`clone()` 一份，在副本上调用，原输入不变。代价是每次多两次张量拷贝。想省掉拷贝的调用者改调 `maybe_inplace` 重载，并承诺调用后不再使用原来的输入。
   </details>

6. PyTorch 的 `_fused_rms_norm` 返回两个张量，vLLM 的 `rms_norm` 只返回一个。多出来的那个是什么？为什么推理不需要它？

   <details markdown="1"><summary>答案</summary>
   每一行的 `rstd`（平方均值加 epsilon 后开方的倒数）。它是为反向准备的：`derivatives.yaml` 里 `_fused_rms_norm` 的求导规则把它作为 `result1` 传给 `_fused_rms_norm_backward`，反向不必重算平方均值。推理不做反向，存它只会多占显存。
   </details>

7. 一个新 provider 注册时写了 `supported=False`（比如它依赖的库没装）。导入会报错吗？`test_impls` 会测它吗？线上会选中它吗？

   <details markdown="1"><summary>答案</summary>
   三个都是否。`supported` 不参与注册时的检查，导入正常。`test_impls` 的 provider 名单只取 `supported` 为真的，它不进参数化。装表时 `_filter_priority_impls` 把 `supported` 为假的直接去掉，即使部署者把它写进优先级表，也不会被选中，并且不报错。
   </details>

8. 一个新 provider 在 bf16 上对某个元素算出 1.875，`native` 的输出是 1.859375（1 到 2 之间 bf16 相邻两个数相差 0.0078125）。这个元素能通过 `test_impls` 的第一项比对吗？差几格？

   <details markdown="1"><summary>答案</summary>
   能通过。差值 0.015625，是 2 格；bf16 的默认容忍度是 $$10^{-3} + 1.6 \times 10^{-2} \times 1.859375 = 0.03075$$，0.015625 在范围内。`rms_norm` 只对 float16 放宽过容忍度，bf16 用默认值。
   </details>

9. `torch.ops.vllm_ir.rms_norm` 的实现挂在 `CompositeExplicitAutograd` 上。如果改挂到 `CompositeImplicitAutograd` 上，不开编译时会怎样？开编译时会怎样？

   <details markdown="1"><summary>答案</summary>
   不能只改一个键：先挂 `CompositeImplicitAutograd` 再登记 Fake 实现，PyTorch 2.14.0 注册时就会报错，要求让复合实现通过内部原语处理 Fake 张量。假定去掉单独的 Fake 登记，并让前向函数能用 Fake 张量执行：不开编译时，CUDA 后端格为空，仍由通用实现接手；开编译时，AOTAutograd 会展开函数体，后续的 vLLM 融合和 lowering pass 就找不到原来的 IR 算子节点了。
   </details>

10. `_C::rms_norm` 没有写 Fake 实现，开编译时为什么不出错？如果把它的 schema 改成函数式的 `rms_norm(Tensor input, Tensor? weight, float epsilon) -> Tensor`，实现仍只挂在 `CUDA` 键上，还能不写吗？

    <details markdown="1"><summary>答案</summary>
    它只改写 `result` 的数据，不改元数据，也没有返回值；PyTorch 2.14.0 的 FakeTensor 路径可以直接返回 `None`。仍然只挂 CUDA 键的函数式版本不再符合这个条件：它要返回新张量，必须另有能推导输出元数据的实现，比如用 `torch.library.register_fake` 注册一个，否则追踪和 `test_faketensor` 都会失败。
    </details>

[^q0]: 分两层。PyTorch 算子这一层：`torch_bindings.cpp` 里的 schema 与 `CUDA` 键上的实现注册，`csrc/libtorch_stable/` 下的 C++ / CUDA 源码，编进 wheel 的 `_C_stable_libtorch` 扩展，测试在 `tests/kernels/core/test_layernorm.py`。vLLM IR 这一层：契约，是 `vllm/ir/ops/layernorm.py` 里用 `@register_op` 注册的参考实现，连同容忍度和输入生成器；实现，是 `vllm/kernels/` 下用 `register_impl` 注册的 provider；测试，是 `tests/kernels/ir/test_layernorm.py` 里的参数化用例，每个 provider 自动和参考实现比对。选择和与编译器的接口由 vLLM IR 这一层统一提供，不用每个算子各写一遍。详见[第三章](#三先做成一个-pytorch-算子torchops_crms_norm)、[第四章第 4 节](#4-vllm-的办法在-pytorch-算子上面加一层-ir-算子)和[第八章第 1 节](#1-两层各交出什么)。

[^q1]: 在 `import` 注册这个 provider 的模块时就失败，抛 `ValueError`。`register_impl` 构造 `IrOpImpl` 时，用 `torch.library.infer_schema` 从实现函数推出 schema，与参考实现的 schema 逐字比较：多一个 `block_size: int = 256`，schema 末尾就多一段 `SymInt block_size=256`，比较不通过，错误信息里同时打印两份 schema。签名属于契约，契约错了在注册时暴露；平台或参数不支持则不报错，装表或选择时回退到表里的下一个实现。详见[第六章第 4 节](#4-注册时的检查)和[第 6 节](#6-一个新-provider-依次经过的四关)。

[^q2]: 证据是 `test_impls` 的四项比对全部通过：同一组由输入生成器给出的输入，provider 的输出与参考实现 `native` 的输出逐元素相差不超过 atol + rtol × 基准值（bf16 是 1e-3 和 1.6e-2）；经过分发调用与直接调用逐位相同；不支持的参数被 `supports_args` 拒绝；`weight` 为空等于全 1。参数化覆盖三种数据类型、六种 token 数、五种隐藏维度、两种 epsilon。另有 `opcheck` 检查 schema、Fake 实现和真实实现三者一致。详见[第七章](#七测试与参考实现自动比对)。
