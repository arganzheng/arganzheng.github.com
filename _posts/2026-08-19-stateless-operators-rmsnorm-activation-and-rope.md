---
layout: post
series: operator-development
title: "算子开发（02）：无状态小算子——RMSNorm、激活与 RoPE"
subtitle: "Stateless Small Operators: RMSNorm, Activations and RoPE, from Formula to Kernel"
date: 2026-08-19
tags: [Operator, Kernel, PyTorch, vLLM, Architecture, AI-Infra]
catalog: true
updated: 2026-12-30
---

> **说明**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《算子开发：从一个 kernel 到接进训练与推理引擎》](/operator-development-from-kernel-to-engine.html)的总纲把算子按「绑什么」分类：低比特线性层绑权重的内存布局，attention 绑跨步存在的 KV cache，MoE 层几样都绑。RMSNorm、激活、RoPE 是第一类，什么都不绑：不绑权重在显存里的布局，也不绑跨步存在的状态，输出只由这一次的输入决定。这一类有两个特点：

- **「用哪个实现」在哪个时间点定都行**：可以在构造模型层时定，也可以推迟到编译时；
- **耗时由搬多少字节决定**：每个元素只做几次运算，算力闲着等数据，所以能不能和前后的算子融合，比单个 kernel 快不快重要（[《算子的实现路线》](/operator-implementation-routes.html#2-gpu-怎样执行一个-kernel为什么只数读写的字节)的「为什么只数读写的字节」）。

Llama 解码层里，这三种算子各出现在这些地方：

```python title="vllm/model_executor/models/llama.py：三种小算子在一层里的调用（v0.35.0，节选）"
hidden_states = self.input_layernorm(hidden_states)          # RMSNorm：attention 之前
q, k = self.rotary_emb(positions, q, k)                      # RoPE：attention 里，算 q·k 之前
x = maybe_fused_act_quant(self.act_fn, x, self.down_proj)    # SwiGLU 的激活：MLP 里
```

这一篇回答它们算什么、kernel 怎样写、什么时候用哪一份。写好的 kernel 怎样接进 PyTorch 和 vLLM、怎样测试，在[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html)。核心问题是：

> **同一个公式，两份实现算出来的数不完全一样，什么样算对？[^q0] 三种算子都不带状态，它们的 kernel 在「一行怎么分给线程」上差在哪？[^q1] 同一个 RMSNorm，vLLM 开编译时默认用参考实现，不开时默认用手写 kernel，为什么？[^q2]**

## 一、总览

本文先把三种算子各算一遍，再看它们有哪些实现、怎么选。RMSNorm 是其中最复杂的一个：一行之内要先规约再缩放，所以讲得最细；激活和 RoPE 都是逐元素的，只讲和它不同的地方。

本文用到[《算子的实现路线》](/operator-implementation-routes.html)里的两组名字。**实现路线**说的是 kernel 从哪来：

- **原语组合**：只用 PyTorch 原语写，用后端已有的 kernel；
- **直接手写**：自己写 kernel、自己维护；
- **调外部库**：kernel 由别人写、别人维护，自己只写一层封装。

**融合办法**说的是怎样把相邻几步合进一个 kernel、少读写几遍显存：

- **编译器自动融合**：开编译时，Inductor 把原语合成一个 kernel；
- **图上按模式替换**：开编译时，一个 pass 在图里认出固定的几步，换成写好的融合 kernel；
- **在模型代码里直接调融合算子**：模型代码自己把几步写成一次调用，不开编译也生效。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：三种无状态小算子算什么，有哪些实现，什么时候用哪个
flowchart TB
    subgraph G1["算什么（第二、三章）"]
        direction TB
        C2["<b>RMSNorm 算什么（第二章）</b><br/>• 公式，四个数手算一遍<br/>• 两个都对的实现差一格<br/>• atol 与 rtol：什么样的输出算对"]
        C3["<b>激活与 RoPE 算什么（第三章）</b><br/>• SwiGLU：8 个数切成两半再相乘<br/>• RoPE：4 维向量按位置 0、1、2 旋转<br/>• 三种算子放在一起比"]
        C2 -- "同样不带状态、但没有规约的另外两种" --> C3
    end
    subgraph G2["怎么做、用哪个（第四至六章）"]
        direction TB
        C4["<b>最小实现（第四章）</b><br/>• 三种算子各用几行 PyTorch 原语<br/>• 它就是 vLLM 里的参考实现"]
        C5["<b>现有实现各是怎么做的（第五章）</b><br/>• 先看层次：模型层、CustomOp、算子、kernel<br/>• RMSNorm：CUDA、Inductor、融合 kernel、外部库<br/>• 激活与 RoPE 各有哪些实现<br/>• CPU 上的手写：向量指令与 OpenMP"]
        C6["<b>什么时候选哪种实现（第六章）</b><br/>• 不开编译：手写 kernel 单点快<br/>• 开编译：参考实现能被融合<br/>• 例外：块量化模型<br/>• 三种算子的默认选择合成一张表"]
        C4 -- "同一份语义，别人还怎么做" --> C5
        C5 -- "几种实现里默认用哪个" --> C6
    end
    C3 -- "语义定了，先写最短的一份" --> C4
    classDef need fill:#f5f5f5,stroke:#616161
    classDef impl fill:#fff3e0,stroke:#b45309
    class C2,C3 need
    class C4,C5,C6 impl
```

**说明**：

- **[RMSNorm 算什么（第二章）](#二rmsnorm-算什么)**：`[1, 2, 3, 4]` 一行手算出结果；两种乘法顺序得到 1.859375 和 1.8671875，都符合公式；「算对」定义成与基准的差不超过 atol + rtol × 基准值；
- **[激活与 RoPE 算什么（第三章）](#三激活与-rope-算什么)**：各用几个数手算一遍，再和 RMSNorm 放在一起，看读什么、写什么、有没有规约；
- **[最小实现（第四章）](#四最小实现用-pytorch-原语写的参考实现)**：把手算的步骤写成只用 PyTorch 原语的函数，在 CPU 上就能跑；
- **[现有实现各是怎么做的（第五章）](#五现有实现各是怎么做的)**：手写的 kernel 怎样把一行分给线程，开编译时 Inductor 生成的 kernel，把前后几步做进同一个 kernel 的融合 kernel，外部库，还有 CPU 上的写法；
- **[什么时候选哪种实现（第六章）](#六什么时候选哪种实现)**：把这些实现放到 vLLM 的两种运行方式里，比 kernel 数和显存读写量，得出默认值。

| 章节 | 标题 | 内容 |
|---|---|---|
| 二 | RMSNorm 算什么 | 公式与一行的循环；四个数手算；两个都对的实现差一格；atol 与 rtol |
| 三 | 激活与 RoPE 算什么 | SwiGLU 的激活；RoPE 与 cos / sin 表；三种算子的对照 |
| 四 | 最小实现 | RMSNorm 的七行原语；vLLM 里的同一份；激活与 RoPE 的几行 |
| 五 | 现有实现各是怎么做的 | 层次；`vllm_c` 的 CUDA kernel；Inductor 生成的 kernel；融合 kernel；Oink 与 AITER；激活；RoPE；CPU 上的手写 |
| 六 | 什么时候选哪种实现 | 不开编译；开编译；例外；默认选择汇总；练习 |

表：本文的章节安排

## 二、RMSNorm 算什么

这一章只用纸笔和几行 PyTorch，把 RMSNorm 算一遍，并定下什么样的输出算对。后面的激活和 RoPE 用同一个标准。

全文用同一个场景：Llama 3 8B（`hidden_size` 4096，32 层，[bf16](# "tip: bfloat16，16 位浮点：8 位指数、7 位尾数，有效位只有 8 位（fp32 是 24 位），指数范围与 fp32 相同。") 权重）在一块 H100 上做一步 decode，batch 里有 4 个请求。推理引擎生成文本分两个阶段：prefill 一次处理整段提示词，decode 每一步给每个请求生成 1 个新 token。所以 decode 这一步，每个请求只有 1 个 token 进模型，4 个请求拼成 4 行。于是 `hidden_states` 是一个形状 `[4, 4096]`、数据类型 bf16 的张量：每行是一个 token 的 4096 维向量，占 4 × 4096 × 2 B = 32 KiB；`weight` 是 4096 个 bf16，占 8 KiB。

### 1. 公式与一行的循环

![RMSNorm 在 4 × 4096 输入上的数据：每行一个缩放系数，weight 各行共用](/img/in-post/stateless-operators-rmsnorm-activation-and-rope-row-shapes.svg)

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
- 这七行是后文说的**参考实现**：用 PyTorch [原语](# "tip: PyTorch 自带的基础运算，如 pow、mean、rsqrt、乘法、类型转换。每个原语本身也是一个 PyTorch 算子（aten::pow 等），调用时各自经过 Dispatcher 找到对应设备的 kernel，见《算子接入》的「Dispatcher：按设备找到函数」一节。")一步一步写出来、拿来当基准的那一份。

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

表：两种乘法顺序在玩具输入第三个元素上的结果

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

表：bf16 的 atol、rtol 代入玩具输入四个基准值得到的界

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

## 三、激活与 RoPE 算什么

RMSNorm 之外，Llama 的一层里还有两种不带状态的小算子。它们都没有规约，每个输出只由一两个输入元素决定。

### 1. SwiGLU 的激活：一半当门，乘到另一半上

Llama 的 MLP 先用一个线性层把每个 token 的向量放大，输出分成等长的两半：前一半叫 **gate**，后一半叫 **up**。激活做的事是：对 gate 逐个做 SiLU，再和 up 同位置的数相乘：

$$\text{out}_i = \text{silu}(\text{gate}_i) \times \text{up}_i, \qquad \text{silu}(v) = v \times \text{sigmoid}(v) = \frac{v}{1 + e^{-v}}$$

gate 像一扇门：`silu(0) = 0`，这个位置就关掉；gate 是比较大的正数时，silu(gate) 接近 gate 本身，up 就放过去。拿一行 8 个数走一遍：

![SwiGLU 的激活：前半做 silu，再和后半逐位相乘](/img/in-post/stateless-operators-rmsnorm-activation-and-rope-swiglu-halves.svg)

**说明**：

- **输出宽度减半**：读 2d 个数，写 d 个数。Llama 3 8B 的 d 是 14336；
- **没有规约**：第 i 个输出只要 gate 的第 i 个和 up 的第 i 个，各个位置互不相干。

别的模型换的是门上用的函数：GeGLU 用 GELU，Gemma 3n 的稀疏激活先按每行的均值和标准差定一个门槛，低于门槛的置 0。后一种又有了按行的规约。

### 2. RoPE：按位置把 query 和 key 两两旋转

#### 2.1 公式

attention 用 query 和 key 的点积算相关程度，点积本身看不出两个 token 谁在前、隔多远。**RoPE**（旋转位置编码）在算点积之前，把 query 和 key 各按自己所在的位置转一个角度；转完之后，点积就只和两个 token 的相对距离有关（推导见[《位置编码与外推》](/positional-encoding-and-long-context.html#三rope-的推导)）。

一个头的向量有 d 维，两两一组分成 d/2 组。位置 p 上的第 k 组转的角度是

$$\theta_{p,k} = p \times \text{base}^{-2k/d}$$

组号越大，转得越慢。每组两个数 (a, b) 换成

$$a' = a\cos\theta - b\sin\theta, \qquad b' = b\cos\theta + a\sin\theta$$

取 d = 4、base = 10000：第 0 组每个位置转 1 弧度，第 1 组每个位置转 0.01 弧度。同一个 query 放在位置 0、1、2 上：

![RoPE：按位置取一行 cos/sin，两两一对旋转，原地写回](/img/in-post/stateless-operators-rmsnorm-activation-and-rope-rope-rotate.svg)

**说明**：

- **先查表，再旋转**：每个 token 按自己的位置从 cos / sin 表里取一行，同一个 token 的所有头共用这一行；
- **每个输出要两个输入**：下标 0 的新值由下标 0 和 2 算出，下标 2 的新值也由这两个算出。所以要先把两个旧值都读出来，再写回，否则第二个算式会读到已经改过的数；
- **没有规约**：各组之间、各个 token 之间互不相干。

> [!NOTE] 哪两个下标是一对
> 有两种配法。图里是 NeoX 式：前半和后半配对，d = 4 时是 (0, 2)、(1, 3)；另一种是 GPT-J 式，相邻两个配对，(0, 1)、(2, 3)。两种算出来的数不同，要和训练时用的一致。vLLM 用一个布尔参数 `is_neox` 区分，Llama 用的是 NeoX 式。

#### 2.2 cos / sin 表

角度只和位置、组号有关，和输入无关，所以 cos 和 sin 可以先算好存成一张表：每个位置一行，前一半是各组的 cos，后一半是各组的 sin，形状是 `[max_position, d]`。Llama 3 8B 每个头 128 维、最多 8192 个位置，存成 bf16 是 8192 × 128 × 2 B = 2 MiB。

这张表不算「绑状态」：它由配置里的 `rotary_dim`、`max_position_embeddings`、`base` 在构造时算出来，不进 checkpoint，每一步只读。

### 3. 三种算子放在一起比

场景还是第二章那一步 decode：4 个 token，bf16。

| 算子 | 读什么 | 写什么 | 一行之内有规约吗 | 每个输出元素要几个输入元素 |
|---|---|---|---|---|
| RMSNorm | `x`：`[4, 4096]`<br/>`weight`：`[4096]` | 新张量 `[4, 4096]` | 有：整行求一个平方均值 | 整行 |
| `SiluAndMul` | `x`：`[4, 28672]` | 新张量 `[4, 14336]` | 没有 | 2 个：gate 和 up 各一个 |
| RoPE | `positions`：`[4]`<br/>`q`：`[4, 4096]`（32 个头）<br/>`k`：`[4, 1024]`（8 个头）<br/>cos / sin 表里的 4 行 | 改写 `q` 和 `k` | 没有 | 2 个，外加一个 cos、一个 sin |

表：RMSNorm、SwiGLU 激活、RoPE 的输入输出（Llama 3 8B，4 个 token）

有没有规约，决定了 kernel 里线程之间要不要交换数据。第五章会看到，RMSNorm 的 kernel 比另外两个多出来的部分都是为它。

## 四、最小实现：用 PyTorch 原语写的参考实现

手算的每一步都是一个 PyTorch 原语。把它们写进一个函数，就是最小实现：不写任何 kernel，PyTorch 支持的设备上都能跑。它是三条实现路线里的「原语组合」（[《算子的实现路线》](/operator-implementation-routes.html#4-原语组合参考实现本身就能跑)），也是后面每一种实现对拍的基准。

### 1. RMSNorm：一个函数，七行原语

```python title="rms_norm_min.py：用 PyTorch 原语写的 RMSNorm"
import torch

def rms_norm_ref(x, weight, eps):
    orig_dtype = x.dtype
    # !ref m-f32
    x = x.to(torch.float32)
    # !ref m-var
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    # !ref m-scale
    x = x * torch.rsqrt(variance + eps)
    if weight is not None:
        # !ref m-w
        x = x.to(weight.dtype) * weight
    # !ref m-back
    return x.to(orig_dtype)

bf = torch.bfloat16
x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 2.0, 2.0]], dtype=bf)
w = torch.tensor([1.0, 0.5, 1.7, 1.0], dtype=bf)
y = rms_norm_ref(x, w, 1e-5)
print(y.shape, y.dtype)
print(y.float().tolist())
```

```text title="PyTorch 2.2.2 CPU 上的输出"
torch.Size([2, 4]) torch.bfloat16
[[0.365234375, 0.365234375, 1.859375, 1.4609375], [1.0, 0.5, 1.703125, 1.0]]
```

**说明**：

- [转成 fp32](#m-f32)：平方和要在 fp32 里累加。bf16 只有 8 位有效位，直接在 bf16 里累加 4096 个数会丢精度，[《算子接入》](/operator-integration-pytorch-and-vllm.html#3-每类检查挡哪种错)里有一个加到 256 就不再增长的例子；
- [求平方均值](#m-var)：`dim=-1` 表示沿最后一维（一行之内）规约；`keepdim=True` 让结果保持 `[行数, 1]` 的形状，下一行才能和 `[行数, n]` 的 `x` 逐行相乘；
- [乘缩放系数](#m-scale)：`rsqrt` 是开方取倒数，每行一个系数；
- [乘 `weight`](#m-w)：先把 `x` 转成 `weight` 的数据类型再乘。`weight` 是 bf16 时，转换舍入一次，bf16 乘法乘完又舍入一次，就是第二章第 3 节「先舍入再乘」的顺序；
- [转回输入的类型](#m-back)：`weight` 和输入同为 bf16 时，这一行什么都不做；`weight` 是 fp32、输入是 bf16 时才真正转换；
- 输出的第一行就是第二章手算的结果，第三个元素是 1.859375。第二行 `[2, 2, 2, 2]` 的平方均值是 4，缩放系数约 0.5，每个元素归一化成 1，输出就是 `weight` 本身（1.7 存成 bf16 是 1.703125）。两行各用各的系数。

### 2. vLLM 里的同一份：`ir.ops.rms_norm` 的参考实现

vLLM v0.35.0 的参考实现在 `vllm/ir/ops/layernorm.py`，比上面的函数多一个参数：

```python title="vllm/ir/ops/layernorm.py：rms_norm 的参考实现（v0.35.0）"
@register_op
def rms_norm(
    x: Tensor, weight: Tensor | None, epsilon: float, variance_size: int | None = None
) -> Tensor:
    """Weighted root-mean-square layer normalization."""
    orig_dtype = x.dtype
    x = x.to(torch.float32)
    # !ref ref-vs
    x_var = x if variance_size is None else x[..., :variance_size]
    variance = x_var.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + epsilon)
    if weight is not None:
        x = x.to(weight.dtype) * weight
    return x.to(orig_dtype)
```

**说明**：

- 多出的 [`variance_size`](#ref-vs) 让平方均值只用每行的前几维算，缩放仍然作用在整行上。第五章的手写 kernel 和外部库都不支持它，遇到就退回这份参考实现；
- `@register_op` 把这个函数登记成 vLLM IR 的一个算子，名字是 `rms_norm`。vLLM IR 是一层已经弃用的选择机制（[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#4-多一层的写法vllm-ir已弃用)）；这里只需要知道：模型层的 `RMSNorm.forward_native` 最后调到的就是这个函数，vLLM 给它起的名字是 `native`；
- 参考实现担三个角色：**语义**，别的实现算出来的要和它对得上；**兜底**，没有专用 kernel 的平台、专用 kernel 不接的参数都用它；**开编译时交给编译器融合的原料**（第六章）。

### 3. 激活与 RoPE 的参考实现

激活只要两行，RoPE 多一张表：

```python title="small_ops_min.py：用 PyTorch 原语写的 SwiGLU 激活与 RoPE"
import torch
import torch.nn.functional as F

def silu_and_mul_ref(x):
    # !ref a-half +1
    d = x.shape[-1] // 2
    return F.silu(x[..., :d]) * x[..., d:]

def rope_cache(rotary_dim, max_position, base=10000.0):
    # !ref r-inv +1
    inv_freq = 1.0 / base ** (torch.arange(0, rotary_dim, 2).float() / rotary_dim)
    freqs = torch.outer(torch.arange(max_position).float(), inv_freq)
    # !ref r-cat
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1)

def rope_ref(positions, q, cache):
    # !ref r-row
    cos, sin = cache.index_select(0, positions).chunk(2, dim=-1)
    q1, q2 = q.chunk(2, dim=-1)
    # !ref r-rot
    return torch.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1)

torch.set_printoptions(precision=4, sci_mode=False)
print(silu_and_mul_ref(torch.tensor([[1.0, 0.0, -1.0, 2.0, 2.0, 3.0, 4.0, 0.5]])))

cache = rope_cache(rotary_dim=4, max_position=3)
q = torch.tensor([[1.0, 2.0, 3.0, 4.0]]).repeat(3, 1)
print(cache.shape)
print(rope_ref(torch.tensor([0, 1, 2]), q, cache))
```

```text title="PyTorch 2.2.2 CPU 上的输出"
tensor([[ 1.4621,  0.0000, -1.0758,  0.8808]])
torch.Size([3, 4])
tensor([[ 1.0000,  2.0000,  3.0000,  4.0000],
        [-1.9841,  1.9599,  2.4624,  4.0198],
        [-3.1440,  1.9196, -0.3391,  4.0392]])
```

**说明**：

- [切成两半](#a-half)用的是切片，不复制数据；
- [每组的转速](#r-inv)就是公式里的 base 的 -2k/d 次方；
- [cos 在前、sin 在后拼成一行](#r-cat)，和第三章的表一样；
- [按位置取行](#r-row)之后切成 cos、sin 两半；[旋转](#r-rot)用切片出来的旧值算两个式子，再拼成新张量，没有「先写后读」的问题；
- 两段输出和第三章手算的数一致。

vLLM 里的同一份：激活在 `SiluAndMul.forward_native`，也是这两行；RoPE 在 `vllm/ir/ops/rotary_embedding.py`，多处理了只旋转前几维、GPT-J 式配对两种情况。RoPE 每个输出是两个乘积相减，两数接近时相对误差会放大，所以 vLLM 给它单独放宽了容忍度：fp16 是 atol 5e-3、rtol 2e-3，bf16 是 atol 3e-2、rtol 2e-2。

## 五、现有实现各是怎么做的

### 1. 从模型代码到 kernel：中间有几层

讲各个实现之前，先看一次调用从模型代码走到 GPU 要经过哪几层。后面每一节只讲其中的一层。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：三种小算子从模型代码到 GPU kernel 经过的几层（vLLM v0.35.0，H100）
flowchart TB
    M["<b>模型代码</b><br/>• self.input_layernorm(x)<br/>• self.act_fn(x)<br/>• self.rotary_emb(positions, q, k)"]
    C["<b>层：CustomOp 的子类</b><br/>• RMSNorm、SiluAndMul、RotaryEmbedding<br/>• 构造时按配置和平台选定一个 forward_* 方法"]
    P["<b>优先级表：在几份实现里取第一个能用的</b><br/>• RMSNorm、RoPE 经过这一层，SiluAndMul 不经过<br/>• 候选：vllm_c、native、oink、aiter"]
    O1["<b>手写 kernel 的入口</b><br/>• torch.ops._C.rms_norm<br/>• torch.ops._C.silu_and_mul<br/>• torch.ops._C.rotary_embedding"]
    O2["<b>参考实现：PyTorch 原语</b><br/>• 不开编译：一个原语一个 kernel<br/>• 开编译：Inductor 融成一个 kernel"]
    K["<b>GPU 上的 kernel</b>"]
    M --> C
    C -- "RMSNorm、RoPE" --> P
    P --> O1
    P --> O2
    C -- "SiluAndMul" --> O1
    C -- "SiluAndMul" --> O2
    O1 --> K
    O2 --> K
    classDef here fill:#fff3e0,stroke:#b45309
    class O1,O2,K here
```

**说明**：

- 本章讲橙色的部分：kernel 由谁写、里面怎样把活分给线程；
- 上面两层怎样登记、怎样选，在[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#四接进-vllmcustomop)。这里只需要知道：**优先级表**是一份有序的实现名单，调用时从前往后取第一个能用的；`native`、`vllm_c`、`oink`、`aiter` 是 vLLM 给几份实现起的名字。

第 2 到 5 节讲 RMSNorm，v0.35.0 里有下面几种做法。每一种都从两方面看：kernel 从哪来，怎样和前后的算子融合。

| 做法 | 实现路线 | 怎样融合 | kernel 在哪 | 什么时候用到 |
|---|---|---|---|---|
| `native`，不开编译 | 原语组合 | 不融合：一个原语启动一个 kernel | PyTorch 自带的原语 kernel | 兜底 |
| `native`，开编译（第 3 节） | 原语组合 | 编译器自动融合 | 引擎启动时由 Inductor 生成的 Triton kernel | 开编译时的默认 |
| `vllm_c`（第 2 节） | 直接手写 | 不融合：只做 RMSNorm | `csrc/layernorm_kernels.cu` | CUDA、ROCm 平台不开编译时的默认 |
| 融合 kernel（第 4 节） | 直接手写 | 加残差的由模型层直接调<br/>带量化的由融合 pass 按模式换进图 | `csrc/layernorm_kernels.cu`<br/>`csrc/layernorm_quant_kernels.cu`<br/>`csrc/quantization/fused_kernels/` | 带残差的调用；量化模型打开融合 pass 时 |
| `oink`、`aiter`（第 5 节） | 调外部库 | 不融合：只做 RMSNorm | Oink 插件、AMD 的 AITER 库 | Blackwell 上装了 Oink 插件并打开开关；ROCm 上打开 AITER |

表：RMSNorm 在 vLLM v0.35.0 里的几种做法

前两行是同一份代码：`native` 就是第四章那七行原语，写的人只交这一份。开不开编译是部署者的开关，打开之后，同样的原语由 Inductor 生成一个融合好的 kernel。

### 2. RMSNorm 的 CUDA kernel `vllm_c`：一行交给一个线程块

`vllm_c` 走的是「直接手写」这条路线，不是「调外部库」。它在 Python 一侧只是一个很薄的函数，分配输出，再调 `torch.ops._C.rms_norm`，看上去很像在调别人的库；但 `_C` 是 vLLM 自己的扩展模块，被调的 CUDA kernel 就在 vLLM 仓库的 `csrc/` 里，由 vLLM 编写、编译和维护。**区分这两条路线看 kernel 由谁写、谁维护，不看 Python 里怎么调。**真正调外部库的是第 5 节的 `oink` 和 `aiter`：

```python title="vllm/kernels/vllm_c.py：rms_norm 的 vllm_c 实现（v0.35.0，节选）"
# !ref vc-cap +2
rms_no_var_size = lambda x, weight, epsilon, variance_size=None: (
    variance_size is None and (weight is None or weight.dtype == x.dtype)
)

@ir.ops.rms_norm.register_impl(
    "vllm_c", supports_args=rms_no_var_size, supported=GPGPU_DEVICE
)
def rms_norm(x, weight, epsilon, variance_size=None):
    assert variance_size is None
    ...
    # !ref vc-call +1
    output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    torch.ops._C.rms_norm(output, x, weight, epsilon)
    return output
```

节选去掉了类型注解，省略了 ROCm 上先把输入摊平成二维的分支。

**说明**：

- [能力声明](#vc-cap)有两条：不带 `variance_size`；`weight` 为空，或者和输入是同一种数据类型。不满足时这个实现不接，轮到优先级表里的下一个。`supported=GPGPU_DEVICE` 说的是平台：CUDA、ROCm、XPU 上才有这个实现；
- [调用](#vc-call)分两步：调用者先分配输出，再把它连同输入传给 `torch.ops._C.rms_norm`。这个名字是 C++ 写的 kernel 注册成 PyTorch 算子后在 Python 里的入口，怎样注册见[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#三注册成-pytorch-算子)。

#### 2.1 kernel 里怎样分工

kernel 本身在 `csrc/layernorm_kernels.cu`。输入取 4 个请求的一步 decode：`x` 是 `[4, 4096]` 的 bf16，共 32 KiB。图里的 grid、block、线程是 GPU 执行一个 kernel 的三级单位，见[《算子的实现路线》](/operator-implementation-routes.html#2-gpu-怎样执行一个-kernel为什么只数读写的字节)。

![vllm_c 的 rms_norm kernel 怎样把 [4, 4096] 分给线程](/img/in-post/anatomy-of-an-operator-kernel-threads.svg)

**说明**：

- 上半部分是 grid：`rms_norm` 的 C++ 函数让 grid 取 token 数，一行交给一个 block，4 行就是 4 个 block。四个 block 互不通信，各算各的一行：RMSNorm 的规约只在一行之内，行与行之间没有依赖；
- 下半部分展开 block 0。一个线程一次读 16 字节，也就是 8 个 bf16，所以一行 4096 个数要 4096 / 8 = 512 个线程（token 数少于 256 时一个 block 最多 1024 个线程，大于等于 256 时最多 256 个；批不变模式下固定最多 1024 个）；
- ①② 一行之内要把 4096 个平方加起来，分两步：先每个线程把自己的 8 个数加成一个部分和，再由 `cub::BlockReduce`（NVIDIA CUB 库提供的 block 内规约）把 512 个部分和加成一个。这一步要线程之间交换数据，所以必须在同一个 block 里；
- ③④ 缩放系数只算一次，由线程 0 写进共享内存，其他线程等它写完（`__syncthreads()`）再读，然后各自把自己那 8 个数乘完写回。整个 kernel 读两遍 `x`（求平方和一遍，乘系数一遍）、读一遍 `weight`、写一遍输出；
- 图里两个黄色方框是整个 block 只有一份的值，存放的位置不同。`s_variance` 是 kernel 里声明的共享内存变量（`__shared__ float s_variance`），线程 0 写、其余线程读；它存的是缩放系数（平方均值加 epsilon 后开方的倒数），名字沿用源码。Σx² 是 `BlockReduce` 的返回值，是每个线程的局部变量，源码只在线程 0 里用它，它不是 kernel 声明的共享内存变量；`BlockReduce` 做规约的中间过程用了另一块共享内存当临时存储（源码里的 `reduceStore`），图里没有画。

#### 2.2 启动 kernel 之前的 C++ 函数

Python 调到的不是 kernel 本身，中间还有一个普通的 C++ 函数，也叫 `rms_norm`，和 kernel 在同一个文件里。它的参数和 schema 一一对应：`Tensor! result` 是 `torch::stable::Tensor& out`，`Tensor? weight` 是 `std::optional<torch::stable::Tensor>`，`float` 在 C++ 里是 `double`。它做三件事：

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
> 表：同一块内存上三种视图的步长
>
> `rms_norm` 的 kernel 按行读，要求每行内部紧挨着（最后一维步长为 1），行与行之间的距离从 `input.stride(-2)` 取，所以第二种可以直接算，第三种要先复制成连续的。详见[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html#1-什么是-stride)和同篇[「什么是 contiguous」](/pytorch-tensor-and-memory-layout.html#3-什么是-contiguous)一节。

### 3. 开编译时 Inductor 生成的 kernel

开编译时默认的优先级表里只有 `native`（原因在第六章）。编译图里的 `rms_norm` 节点被换成第四章那串原语，交给 Inductor 生成代码。Inductor 不给 RMSNorm 单独生成一个 kernel，它把这串原语和前后能合并的逐元素运算放进同一个 Triton kernel（CPU 上是 C++ kernel）。

数据怎么走和 `vllm_c` 相同：一行交给一组线程，组内先规约出缩放系数，再各自乘完写回。差别在 kernel 的边界：

| 对比项 | `vllm_c` | Inductor 生成的 kernel |
|---|---|---|
| kernel 什么时候有 | 构建 wheel 时编好 | 引擎启动、编译模型时生成，结果缓存到磁盘 |
| kernel 的边界 | 固定，只做 RMSNorm | 由编译器定：RMSNorm 的原语，加上前后能合并的运算 |
| 归一化结果落不落显存 | 落：写进调用者分配的输出 | 后面的运算并进同一个 kernel 时不落 |
| 前后换一种运算 | 想融合就要另写一个融合 kernel | 不用改 |

表：vllm_c 与 Inductor 生成的 kernel

Inductor 怎样把 16 个原语节点合成一个 kernel、为什么「一行交给一组线程」可行，见[《算子的实现路线》](/operator-implementation-routes.html#1-编译器自动融合inductor-把原语融成一个-kernel)的「编译器自动融合」一节。

### 4. 融合 kernel：加残差 + RMSNorm、RMSNorm + 量化

模型里的 RMSNorm 很少单独出现：Llama 解码层里它前面是加残差，量化模型里它后面接着把结果量化成 FP8。手写 kernel 对编译器不透明，编译器没法把它和前后的运算合起来，所以 vLLM 另外写了几个把这些步骤做在一起的 kernel。`csrc/torch_bindings.cpp` 里与 RMSNorm 有关的算子一共六个：

| `_C` 里的算子 | 一个 kernel 里做了什么 | 源文件 |
|---|---|---|
| `rms_norm` | RMSNorm | `csrc/layernorm_kernels.cu` |
| `fused_add_rms_norm` | 加残差 + RMSNorm；原地写：归一化结果写回 `input`，和写回 `residual` | `csrc/layernorm_kernels.cu` |
| `rms_norm_static_fp8_quant` | RMSNorm + 静态 FP8 量化 | `csrc/layernorm_quant_kernels.cu` |
| `fused_add_rms_norm_static_fp8_quant` | 加残差 + RMSNorm + 静态 FP8 量化 | `csrc/layernorm_quant_kernels.cu` |
| `rms_norm_dynamic_per_token_quant` | RMSNorm + 动态 per-token FP8 量化，`residual` 可选 | `csrc/quantization/fused_kernels/` |
| `rms_norm_per_block_quant` | RMSNorm + 按组的动态 FP8 量化，`residual` 可选 | `csrc/quantization/fused_kernels/` |

表：_C 扩展里与 RMSNorm 有关的六个手写算子（vLLM v0.35.0）

**说明**：

- 思路都一样：第 2 节的 kernel 在一行之内读两遍，第一遍求平方和，第二遍乘系数写回。融合 kernel 把加残差放进第一遍、把量化放进第二遍，归一化的中间结果不落显存。`fused_add_rms_norm_static_fp8_quant` 在一行四个数上的两遍循环，见[《算子的实现路线》](/operator-implementation-routes.html#5-直接手写在-kernel-里把三步做完)的「直接手写」一节；
- 接进模型的办法有两种。`fused_add_rms_norm` 是在模型代码里直接调：`RMSNorm` 的调用带 `residual`、优先级表选中 `vllm_c` 时走它（[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#3-每个平台的方法里写什么)）。带量化的四个是图上按模式替换，由融合 pass 换进编译图（[《算子的实现路线》](/operator-implementation-routes.html#2-图上按模式替换认出一段子图换成手写的融合-kernel)），什么时候会换见第六章第 2、3 节；
- 代价是每种组合一个 kernel：静态、动态 per-token、按组三种量化方式各要一个，换一种归一化或量化方式就要再写。

### 5. 外部库：Oink 与 AITER

`rms_norm` 名下还登记着两个不是 vLLM 自己写的 kernel。它们的 Python 封装和 `vllm_c` 一样薄，区别是 kernel 的源码不在 vLLM 仓库里：

| 对比项 | `oink` | `aiter` |
|---|---|---|
| kernel 来自 | Oink：一个外部插件，往 PyTorch 里注册 `oink::` 命名空间下的算子；vLLM 不依赖这个包 | [AITER](# "tip: AI Tensor Engine for ROCm，AMD 为自家 GPU 维护的算子库，里面有归一化、RoPE、attention、MoE 等 kernel。")：AMD 的 ROCm 算子库 |
| 登记在哪 | `vllm/kernels/oink_ops.py` | `vllm/kernels/aiter_ops.py` |
| 什么时候算可用 | GPU 是 [Blackwell](# "tip: NVIDIA 继 Hopper（H100）之后的一代 GPU 架构，B200 属于这一代。源码里的判断是 has_device_capability(100)。")，并且 `torch.ops.oink` 下有 `rmsnorm` 这个算子 | Python 环境里找得到 `aiter` 这个包 |
| 能力声明：接哪些参数 | 不带 `variance_size`<br/>`weight` 不为空、连续、和输入同类型<br/>输入不拷贝就能看成二维，行内步长为 1，行间步长是 16 个元素的整数倍（fp32 是 8 个） | 不带 `variance_size`<br/>输入是 fp16 或 bf16<br/>`weight` 为空或和输入同类型<br/>输入不拷贝就能摊平成二维 |
| 封装里做什么 | 输入 `view` 成二维，调 `torch.ops.oink.rmsnorm`，结果 `view` 回原形状 | `weight` 为空时补一个全 1 的，调 `torch.ops.vllm_aiter.rms_norm`；它是把 AITER 的 `rms_norm` 函数连同一个 Fake 实现登记成的 PyTorch 算子 |
| 怎样排到优先级表前面 | 环境变量 `VLLM_USE_OINK_OPS=1`，或用 `--ir-op-priority` 指定 | ROCm 平台在录 CUDA Graph、`VLLM_ROCM_USE_AITER` 和 `VLLM_ROCM_USE_AITER_RMSNORM` 都打开、GPU 不是 gfx90a 时，把 `aiter` 排在最前 |

表：rms_norm 名下的两个外部库实现（vLLM v0.35.0）

**说明**：

- 两处交的东西和 `vllm_c` 一样少：一个转调的 Python 函数，加一条能力声明。kernel 怎样写、怎样随硬件换代调优，由库的维护者负责；
- 能力声明比 `vllm_c` 的长，因为库对输入的内存布局有自己的要求。AITER 的 kernel 只收稠密的二维输入，`aiter_ops.py` 的注释说明了为什么要先判断「摊平是不是免费的」：摊平如果要整块拷贝一次，花的时间比 kernel 省下的多；
- 调外部库这条路线一般要交的三样（薄封装、版本钉、能力声明），见[《算子的实现路线》](/operator-implementation-routes.html#6-调外部库用别人写好的-kernel自己只写一层封装)。

### 6. 激活的几种实现

激活的实现比 RMSNorm 少一层：`SiluAndMul` 不经过优先级表，`forward_native` 是原语，`forward_cuda` 直接调手写 kernel `_C.silu_and_mul`。

#### 6.1 `_C.silu_and_mul`：每个线程只管自己那一段

![act_and_mul_kernel 里两个线程各处理一段](/img/in-post/stateless-operators-rmsnorm-activation-and-rope-silu-kernel-threads.svg)

```cpp title="csrc/activation_kernels.cu：act_and_mul_kernel 的主体（v0.35.0，节选）"
const int64_t token_idx = blockIdx.x;
// !ref k-ptr +2
const scalar_t* x_ptr = input + token_idx * 2 * d;
const scalar_t* y_ptr = x_ptr + d;
scalar_t* out_ptr = out + token_idx * d;
...
// !ref k-loop
for (int i = threadIdx.x; i < num_vecs; i += blockDim.x) {
  pvec_t x, y;
  ...
    ld128(x, &x_vec[i]);
    ld128(y, &y_vec[i]);
  ...
  for (int j = 0; j < pvec_t::NUM_ELTS; j++) {
    x.elts[j] =
        packed_compute<packed_t, PACKED_ACT_FN, act_first, HAS_CLAMP>(
            x.elts[j], y.elts[j], limit, alpha, beta);
  }
  ...
    st128(x, &out_vec[i]);
  ...
}
```

节选省略了一次读写 256 位的分支（Blackwell 上 token 数超过 128 时用），和 `d` 不能被向量宽度整除时逐个元素处理的分支。

**说明**：

- [行号就是 `blockIdx.x`](#k-ptr)：一行交给一个线程块，gate 从 `x_ptr` 开始，up 从 `x_ptr + d` 开始；
- [第 t 个线程处理第 t、t + 线程数、t + 2 × 线程数…段](#k-loop)：一段是 128 位，8 个 bf16。Llama 3 8B 的一行有 14336 / 8 = 1792 段，一个块最多 1024 个线程，所以前 768 个线程各做两段，其余各做一段；
- 和 RMSNorm 的 kernel 比，少了 `BlockReduce`、共享内存和 `__syncthreads()`：没有规约，线程之间不用等；
- SiLU 在 fp32 里算，结果转回 bf16 再写。

#### 6.2 别的激活

换一种激活，差的多是门上那个函数：

| 激活 | 算什么 | `CustomOp` 类（注册名） | 有哪些实现 | 和 `SiluAndMul` 差在哪 |
|---|---|---|---|---|
| GeGLU | `gelu(x[:d]) * x[d:]` | `GeluAndMul`（`gelu_and_mul`） | 原语：`forward_native`<br/>手写：`_C.gelu_and_mul`、`_C.gelu_tanh_and_mul` | GELU 有精确和 tanh 近似两种算法，构造时按 `approximate` 定下用哪个 kernel |
| 带截断的 SwiGLU | `silu(x[:d])` 截到不超过 `limit`，`x[d:]` 截到 ±`limit`，再相乘 | `SwigluStepAndMul`（`swiglustep_and_mul`） | 原语：`forward_native`<br/>手写：Triton kernel `_swiglustep_and_mul_kernel`，和类在同一个文件 | 手写 kernel 是 Triton 写的，`forward_cuda` 直接调，不注册成 PyTorch 算子 |
| Gemma 3n 的稀疏激活 | 每行算 gate 的均值和标准差，定一个门槛；gate 减去门槛、负的置 0，再 `gelu(gate) * up` | `GeluAndMulSparse`（`gelu_and_mul_sparse`） | 原语：`vllm/ir/ops/activation.py`<br/>手写：Triton kernel，在 `vllm/kernels/triton/activation.py` | 有按行的规约，做法接近 RMSNorm<br/>经过优先级表：CUDA 上是 `["triton", "native"]`，开不开编译都一样 |

表：另外三种激活在 vLLM v0.35.0 里的类与实现

和量化做在一起的融合 kernel 也有：`_C.silu_and_mul_quant` 等一个 kernel 里做完「激活 + 量化」。它们不靠编译器换进图，而是模型代码里的 `maybe_fused_act_quant` 直接查表调用（[《算子的实现路线》](/operator-implementation-routes.html#3-在模型代码里直接调融合算子)）。

### 7. RoPE 的几种实现

RoPE 的类是 `RotaryEmbeddingBase` 和它的子类 `RotaryEmbedding`（注册名 `rotary_embedding`），和 RMSNorm 一样经过优先级表。

| 实现 | 路线 | kernel 在哪 |
|---|---|---|
| `native` | 原语组合 | `vllm/ir/ops/rotary_embedding.py` |
| `vllm_c` | 直接手写 | `_C.rotary_embedding`，在 `csrc/pos_encoding_kernels.cu` |
| `aiter` | 调外部库 | AITER 的 Triton kernel，AMD GPU 上用 |
| 融合 kernel | 图上按模式替换 | 和 q/k 归一化、写 KV cache 做在一起，由 `QKNormRoPEFusionPass`、`RopeKVCacheFusionPass` 换进图 |

表：RoPE 在 vLLM v0.35.0 里的几种实现

手写 kernel 也是一个 token 交给一个线程块，核心是这几行：

```cpp title="csrc/pos_encoding_kernels.cu：rotary_embedding_kernel 与旋转一对数的函数（v0.35.0，节选）"
// rotary_embedding_kernel
const int token_idx = blockIdx.x;
int64_t pos = positions[token_idx];
// !ref p-row
const cache_t* cache_ptr = cos_sin_cache + pos * rot_dim;

// apply_token_rotary_embedding
// !ref p-read +1
const float x_f = static_cast<float>(arr[x_index]);
const float y_f = static_cast<float>(arr[y_index]);
// !ref p-write +1
arr[x_index] = static_cast<scalar_t>(x_f * cos_f - y_f * sin_f);
arr[y_index] = static_cast<scalar_t>(y_f * cos_f + x_f * sin_f);
```

**说明**：

- [按位置取行](#p-row)：整个线程块只算一个 token，共用表里的同一行；
- 一个线程一次处理**一对**数。Llama 3 8B 的一个 token 有 32 个 query 头、每头 64 对，共 2048 对，分给 512 个线程（代码里的上限），每个线程 4 对；key 只有 8 个头、512 对，每个线程 1 对；
- [先把一对的两个旧值都读进寄存器](#p-read)，[再写回原处](#p-write)。一对数由同一个线程读写，别的线程不碰，所以原地改写是安全的，也不用同步；
- 参考实现返回新张量，手写 kernel 原地改写。`RotaryEmbedding.forward_cuda` 里做了衔接：不开编译时，选中的实现如果返回了新张量，就再拷回 `q`、`k`，调用者看到的总是原地改写。

### 8. CPU 上的手写：向量指令、OpenMP 与现成的库

CPU 上没有线程块，写法是另一套。vLLM 的 CPU kernel 在 `csrc/cpu/` 下，共 94 个文件，编成 CPU 版的 `_C` 扩展，用到这几种办法：

| 办法 | 在 vLLM v0.35.0 里的证据 | 例子 |
|---|---|---|
| 向量指令包成向量类型 | `cpu_types.hpp` 按编译目标只包含一个头文件：x86、ARM、RISC-V、POWER（VSX）、s390x（VXE）各一个，都不是时退回标量版 | x86 的 `FP32Vec8` 里是一个 `__m256`，8 个 fp32 |
| [OpenMP](# "tip: C / C++ 的多线程并行标准：在循环前写一行 #pragma omp parallel for，编译器就把各次迭代分给多个线程。") 按行并行 | 28 个文件里有 `#pragma omp`；`cmake/cpu_extension.cmake` 加 `-fopenmp` | 下面的 `rms_norm_impl` |
| 按指令集各写一份 | attention 有 13 个 `cpu_attn*` 文件，`micro_gemm/` 下有 8 个头文件，按 AMX、NEON、RVV、VSX、VXE 等分 | `cpu_attn_amx.hpp`：用 x86 的矩阵扩展 [AMX](# "tip: Advanced Matrix Extensions，Intel 自 Sapphire Rapids 起的矩阵扩展指令：一组二维的 tile 寄存器加上 tile 之间的点积指令，用来加速 bf16、int8 的矩阵乘。") |
| 同一份源码按指令集编三遍 | x86 上扩展库名是 `_C`（AVX512，加 BF16、VNNI、AMX）、`_C_AVX512` 和 `_C_AVX2`，导入时三选一（`CpuPlatform.import_kernels`） | |
| 调库 | oneDNN（`dnnl_kernels.cpp`）、zentorch | 见[《算子的实现路线》](/operator-implementation-routes.html#6-调外部库用别人写好的-kernel自己只写一层封装) |
| 从别的引擎移植 | `sgl-kernels/` 下 31 个文件，其中 29 个的文件头注明改自 SGLang 的 CPU kernel | `moe.cpp`、`gemm.cpp`、`flash_mla.cpp` |

Table: vLLM v0.35.0 里 CPU kernel 的几种写法（csrc/cpu/）

CPU 版的 RMSNorm 可以和第 2 节的 CUDA 版逐句对照：

```cpp title="csrc/cpu/layernorm.cpp：rms_norm_impl 的第一遍循环（v0.35.0，节选）"
// !ref c-omp +1
#pragma omp parallel for
for (int i = 0; i < num_tokens; ++i) {
  vec_op::FP32Vec8 variance(0.0);
  auto input_p = input + i * hidden_size;
  auto output_p = out + i * hidden_size;
  // !ref c-sum +4
  for (int j = 0; j < hidden_size; j += VEC_ELEM_NUM) {
    scalar_vec_t x(input_p + j);
    vec_op::FP32Vec8 fp32_x(x);
    variance = variance + fp32_x * fp32_x;
  }

  // !ref c-rsqrt +1
  float s_variance =
      1.0f / sqrtf(variance.reduce_sum() / (float)hidden_size + epsilon);
  vec_op::FP32Vec8 fp32_s_variance(s_variance);
```

节选省略了第二遍循环：它把每 8 个元素乘上 `fp32_s_variance` 和 `weight`，转回原类型写出去。

**说明**：

| 对比项 | CUDA 版 | CPU 版 |
|---|---|---|
| 一行交给谁 | 一个 block，`blockIdx.x` 是行号 | [OpenMP 的一次循环迭代](#c-omp)，由一个线程从头做到尾 |
| 一行之内怎样并行 | 几百个线程各拿 8 个元素 | 一个线程用向量指令，[每次处理 8 个元素](#c-sum) |
| 平方和怎样合并 | `BlockReduce` 在 block 内合并各线程的部分和，要 `__syncthreads()` | 向量的 8 个分量各自累加，[最后 `reduce_sum()` 加成一个数](#c-rsqrt)；一行只在一个线程里，不用同步 |
| 换硬件要改什么 | 每个架构重编；新指令要新写 | 换一个 `cpu_types_*.hpp`，kernel 本身不动 |

Table: rms_norm 的 CUDA 版与 CPU 版

v0.35.0 的 CPU 平台上，优先级表默认只有 `native`，RMSNorm 实际走的是原语（PyTorch 自带的 CPU kernel 本身已经向量化）；`rms_norm_impl` 登记在 `torch.ops._C.rms_norm` 的 CPU 键上（`csrc/cpu/torch_bindings.cpp`）。这里拿它做例子，是因为它和 CUDA 版算的是同一件事。真正离不开手写的是矩阵乘、attention 和 MoE：`fused_moe/experts/` 下的 `cpu_moe.py`、`cpu_int4_moe.py` 把 `csrc/cpu/cpu_fused_moe.cpp` 等 kernel 接成 MoE 的专家后端，`zentorch_moe.py` 接的是 zentorch 库。

另外两种算子在 CPU 上：

- **激活**：`csrc/cpu/activation.cpp` 的 `activation_kernel` 同样是一行一个线程、每次 8 个元素。`SiluAndMul.forward_cpu` 只在 POWERPC 上用它，其余 CPU 走原语；
- **RoPE**：`RotaryEmbedding.forward_cpu` 直接调手写的 `rotary_embedding`（`csrc/cpu/pos_encoding.cpp`），各种 CPU 都用，不走原语。

> [!NOTE] CPU 上也有 Triton
> `requirements/cpu.txt` 在 x86_64 上装的是 triton-cpu 3.8.0，`vllm/platforms/cpu.py` 在 x86 上发现没有 Triton 会直接报错。

## 六、什么时候选哪种实现

vLLM 的默认选法是：**不开编译用手写的 kernel，开编译用原语写的参考实现。** 手写 kernel 明明更快，开编译时却不用它，这一章用 kernel 个数和显存读写量说明为什么。前两节各算一种运行方式，第 3 节看一个例外，第 4 节把三种算子的默认选择汇总成表。

例子从单个 RMSNorm 扩成 Llama 解码层里连着的三步：加残差、RMSNorm、把结果量化成 FP8 交给下一个线性层。读之前要知道两件事：

- **三步各算什么**：FP8、静态 scale 的含义和一行四个数的手算，见[《算子的实现路线》](/operator-implementation-routes.html#3-例子加残差rmsnorm量化三步)；
- **量化那一步也有两种实现**：它在模型里是 `QuantFP8` 层，由 `--compilation-config` 里的 `custom_ops` 决定用哪个，`all` 用手写的，`none` 用原语（机制见[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#2-注册构造时选方法调用)）。

`torch.compile` 怎样把原语合成一个 kernel，见[《算子的实现路线》](/operator-implementation-routes.html#1-编译器自动融合inductor-把原语融成一个-kernel)的「编译器自动融合」一节。

### 1. 不开编译：手写 kernel 单点快

> [!NOTE] 背景：kernel 启动开销与 CUDA Graph
>
> CPU 每启动一个 kernel，要算参数、调 CUDA 的启动接口，提交一次通常要 2 到 5 µs。启动是异步的：CPU 提交完就去提交下一个，GPU 按队列执行。kernel 在 GPU 上跑得比提交还快时（decode 里常见，第 2 节估算三步融合后只要 0.55 µs），GPU 算完一个就得等 CPU 提交下一个，kernel 越多，空等越多。
>
> **CUDA Graph** 的办法是录一次、放多次：启动时用一组固定的输入缓冲区把整串 kernel 跑一遍并录下来，记下每个 kernel、它的启动参数和读写的显存地址；之后每一步把新数据拷进这组缓冲区，一次调用重放整串，CPU 一侧只剩一次调用。vLLM 开编译时默认打开（`FULL_AND_PIECEWISE`），`--enforce-eager` 和 `-O0` 时关掉。
>
> 详见[《GPU 执行：如何让每个 Token 算得更快？》](/gpu-execution-kernels-and-graphs.html#1-痛点gpu-等-cpu-提交-kernel)的 kernel 启动开销与 [CUDA Graph](/gpu-execution-kernels-and-graphs.html#2-办法先录一遍之后一次重放) 两节；vLLM 怎样按 batch 选捕获方式，见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#1-录一次放很多次)。

本节的情形没有 CUDA Graph，下面的启动次数每一次都由 CPU 提交。

不开编译时，没有编译器去融合原语，`native` 只能按原语组合的方式逐个执行。以不带残差的 `rms_norm` 为例，对 `[T, 4096]` 的 bf16 输入，逐个 kernel 估算主体张量的读写量：每次读写只计一遍，略去 `[T, 1]` 的规约结果和 `[4096]` 的权重：

![不开编译时 rms_norm 的 native 与 vllm_c：kernel 启动次数与每元素读写字节](/img/in-post/operator-implementation-routes-rms-norm-eager-bytes.svg)

**说明**：

- 上面 8 行是 `native` 的函数体在 eager 下的 8 次 kernel 启动，顺序和参考实现的代码一致。它们正是[《算子的实现路线》](/operator-implementation-routes.html#4-原语组合参考实现本身就能跑)那张 16 行表里 RMSNorm 的部分（第 5 到 11 行，加上开头把 `x` 转 fp32 的一次）；
- 每个 `[T,4096]` 的中间结果都要整块写出去，后面的 kernel 再读回来。例如第 1 行写出的 fp32 `x`（橙色 4 字节），第 2 行和第 6 行各读一遍（蓝色 4 字节）。`add(epsilon)`、`rsqrt` 只处理 `[T,1]`，记 0；
- 代入 T = 64：`native` 是 8 次启动、262,144 × 36 B = 9 MiB，`vllm_c` 是 1 次启动、1 MiB。手写 kernel 少 7 次启动，在这个模型下字节数是九分之一；
- 虚线是计数口径的差别：`vllm_c` 源码对 `x` 有两遍读取（求平方和一遍、乘系数一遍），把第二遍也计入就是 6 字节/元素，T = 64 时为 1.5 MiB。同一行只有 8 KiB，第二遍读可能命中缓存，所以 4 和 6 字节是两种计数，不是实测 [HBM](# "tip: High Bandwidth Memory，GPU 的显存，在计算芯片之外。H100 上 80 GB、约 3.35 TB/s，比片上的寄存器和共享内存慢得多。") 流量，也不是严格的上下界。下文各表仍用单次读写模型。

CUDA 平台的默认优先级表于是按「开没开编译」分两种：

```python title="vllm/platforms/cuda.py：CudaPlatformBase.get_default_ir_op_priority（v0.35.0，节选）"
# Native used by default when compiling,
# use vllm_c kernels where available when no codegen
cc = vllm_config.compilation_config
# !ref prio-inductor +1
using_inductor = cc.backend == "inductor" and cc.mode != CompilationMode.NONE
default = ["native"] if using_inductor else ["vllm_c", "native"]
```

节选省略了 `VLLM_USE_OINK_OPS` 打开时在 `rms_norm` 前面加 `oink` 的分支、RoPE 和 GELU 两类算子各自的名单，以及最后把这些名单装进 `IrOpPriorityConfig` 的几行。`rms_norm` 和 `fused_add_rms_norm` 用的是同一份名单。

**说明**：

- [判断条件](#prio-inductor)只看两件事：编译后端是不是 Inductor、编译模式是不是 `NONE`。`--enforce-eager` 和 `-O0` 都会让编译模式变成 `NONE`；
- 不开编译时 `vllm_c` 排第一，`native` 的作用只剩兜底：`vllm_c` 登记时声明不接受的参数（例如带 `variance_size`）回退到它；
- 开编译时表里只有 `native`，`vllm_c` 根本不在候选里。下一节说为什么。

### 2. 开编译：参考实现能被融合

开编译时，问题变成「这一段计算在整张图里会变成几个 kernel」。把这三步放进四种配置，对比 kernel 数和中间结果：

![加残差、RMSNorm 与静态 FP8 量化在四种配置下的 kernel 与 buffer（主体张量单次读写模型）](/img/in-post/operator-implementation-routes-norm-quant-buffers.svg)

**说明**：

- 字节数的口径和上一节相同：主体张量每次读写只计一遍，略去权重和 scale 的摊销项。手写的融合 kernel 第二个循环会再读一遍刚写回的那一行 `residual`，一行 8 KiB，这里不计；
- ① 不开编译，两步不融合：两个手写 kernel 各自单点最快，但 `_C.fused_add_rms_norm` 必须把归一化结果写回 `x`（它是原地算子：结果直接写进输入张量那块显存，不另外分配输出），`_C.static_scaled_fp8_quant` 再把它读出来。每元素 11 字节；
- ② 开编译的默认配置，编译器自动融合：`custom_ops` 为 `none`，`QuantFP8` 走 `forward_native`，`RMSNorm` 走 IR 算子，`rms_norm` 和 `fused_add_rms_norm` 的优先级表都是 `["native"]`。lowering 之后三步全是原语，Inductor 生成一个 kernel，每元素 7 字节；
- ③ 融合被手写 kernel 挡住：假设开编译但优先级表把 `vllm_c` 排第一，又没有对应的融合 kernel：lowering 换进图的是 `_C.fused_add_rms_norm` 这个外部调用，Inductor 只能把后面的量化单独生成一个 kernel。手写 kernel 单点更快，整段反而回到 11 字节、两次启动；
- ④ 开编译，图上按模式替换：融合 pass 匹配成功，也是一个 kernel、7 字节，kernel 由人写。

[《算子的实现路线》](/operator-implementation-routes.html#2-gpu-怎样执行一个-kernel为什么只数读写的字节)说过，这段计算带宽受限，代入本例的数核对一下：三步每个元素只做 8 次左右的浮点运算（加残差 1 次、平方 1 次、累加 1 次、乘系数 1 次、乘 weight 1 次、乘 scale 倒数 1 次、截断的上下限比较 2 次），按单次读写模型要搬 7 字节，约 1.1 FLOP/B，远小于 H100 的约 20 FLOP/B（67 TFLOPS 的 fp32 算力 ÷ 3.35 TB/s 的 HBM 读写合计带宽，NVIDIA H100 数据手册）。用 3.35 TB/s 估算两种跑法只搬数据要花多久：

| 场景 | 元素数（T × 4096） | ①③：11 B/元素 | ②④：7 B/元素 |
|---|---:|---:|---:|
| decode，64 个请求 | 262,144 | 2.75 MiB，0.86 µs | 1.75 MiB，0.55 µs |
| prefill，8192 个 token | 33,554,432 | 352 MiB，110 µs | 224 MiB，70 µs |

Table: 加残差、RMSNorm、静态 FP8 量化的单次读写模型与峰值带宽估算

**说明**：

- 时间只按「模型字节数 ÷ 峰值带宽 3.35 TB/s」算，不含 kernel 启动等开销，也不是实测耗时；
- 带残差的归一化每层两次（attention 前、MLP 前），但第一层 attention 前那次没有残差可加，再加上最后的 `model.norm`，32 层的模型每步做 31 + 32 + 1 = 64 次，其中 63 次后面接量化（最后的 `model.norm` 后面是通常不量化的 `lm_head`）。按同一带宽模型，prefill 每次约差 40 µs，63 次合计约差 2.5 ms；这不是端到端实测节省。
- decode 时字节数很小，两次启动和一次启动的差别比字节数的差别更显眼。不开编译时没有 CUDA Graph，每次启动都由 CPU 提交；默认配置下 decode 整串重放，CPU 一侧的提交开销大多省掉，但每个 kernel 在 GPU 上的开始和收尾仍在，少一个 kernel 仍少一份。

②和④的结果一样，那为什么默认选②？因为④要求每一种「归一化 + 后继操作」的组合都有人写好融合 kernel 和模式（`RMSNormQuantFusionPass` 注册 72 个模式，覆盖的只是 RMSNorm 后接 FP8 量化；Blackwell 上装了 FlashInfer 时再加 4 个 [NVFP4](# "tip: NVIDIA 的 4 位浮点量化格式：每 16 个元素一组，共用一个 FP8 的 scale，Blackwell 的 Tensor Core 能直接算。") 的），而②对后面接什么都适用：换一种量化方式、换成 Gemma 那样权重加一的 RMSNorm、后面多一个逐元素操作，Inductor 都照样融。**开编译时默认 `["native"]`，是让编译器拿到能融合的原语；不开编译时默认 `["vllm_c", "native"]`，是因为没有编译器，单点快就是全部。**

④ 什么时候发生，由 `PassConfig.fuse_norm_quant` 决定，它管 `RMSNormQuantFusionPass` 跑不跑。部署者没写时，O1 以上的档位用 `enable_norm_fusion` 算出它的值：

```python title="vllm/config/vllm.py：enable_norm_fusion（v0.35.0）"
def enable_norm_fusion(cfg: "VllmConfig") -> bool:
    """Enable if either RMS norm or quant FP8 custom op is active;
    otherwise Inductor handles fusion."""
    return (
        cfg.compilation_config.is_custom_op_enabled("rms_norm")
        or cfg.compilation_config.is_custom_op_enabled("quant_fp8")
        or cfg.kernel_config.ir_op_priority.rms_norm[0] != "native"
    )
```

**说明**：

- 三个条件任一成立就打开：`custom_ops` 打开了 `rms_norm` 或 `quant_fp8` 这个 `CustomOp`，或 `rms_norm` 的优先级表首项不是 `native`。三者都意味着图里会出现不透明的手写调用，Inductor 融不了，只能靠融合 pass；
- 默认配置下 `custom_ops` 是 `none`、表是 `["native"]`，三条都不成立，`fuse_norm_quant` 为假，融合交给 Inductor；
- 部署者可以在 `--compilation-config` 里写 `"pass_config": {"fuse_norm_quant": true}` 直接打开，不经过这个函数。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：加残差、RMSNorm、量化三步在 vLLM 里最终变成什么 kernel
flowchart TB
    S["<b>加残差 + RMSNorm + 量化</b><br/>• post_attention_layernorm 加 gate_up_proj 的输入量化"] --> C{"开编译了吗"}
    C -- "否：--enforce-eager 或 -O0" --> E["<b>①两个手写 kernel</b><br/>• _C.fused_add_rms_norm<br/>• _C.static_scaled_fp8_quant"]
    C -- "是" --> N{"CustomOp 全关、首项 native 吗"}
    N -- "是：默认" --> G["<b>②Inductor 生成一个 Triton kernel</b><br/>• fuse_norm_quant 不打开"]
    N -- "否：fuse_norm_quant 打开" --> F{"模式匹配上了吗"}
    F -- "是" --> H["<b>④一个手写融合 kernel</b><br/>• _C.fused_add_rms_norm_static_fp8_quant"]
    F -- "否：epsilon、量化方式或 dtype 不在模式里" --> B["<b>③外部调用加 Inductor kernel</b><br/>• 或两个手写 kernel，看哪一侧不透明"]
```

**说明**：

- 默认配置走中间那条，结果是②；
- 进入右边的分支有两种常见原因：部署者在 `custom_ops` 里写了 `+rms_norm`、`+quant_fp8`，或用 `--ir-op-priority` 把 `vllm_c` 排到前面；vLLM 自己打开了 `quant_fp8`，下一节讲。

### 3. 例外：单点快得多时，打开 CustomOp 再用融合 pass 补回来

默认值也有例外，出在「块量化」的 FP8 模型上。块量化指权重按 128 × 128 的块各存一个 scale；与之配套，激活在运行时按每个 token 每 128 个元素一组做动态量化，即[《算子的实现路线》](/operator-implementation-routes.html#4-原语组合参考实现本身就能跑)里三种量化粒度那张图最右边的一种。`hidden_size` 4096 的激活 `[T, 4096]`，每行 32 组，要在运行时求出 `[T, 32]` 个 scale：每组先求 128 个数的绝对值最大值，再除以 448。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：块量化 FP8 模型里融合怎样被打断又接回
flowchart TB
    subgraph G1["假如不打开 quant_fp8"]
        direction TB
        A1["<b>全部交给 Inductor 生成</b><br/>• 加残差、RMSNorm、求每组最大值、量化都是原语"]
    end
    subgraph G2["打开 quant_fp8，没有融合 pass"]
        direction TB
        B1["<b>Inductor 生成的 kernel</b><br/>• 加残差、RMSNorm，结果写回 HBM"]
        B2["<b>_C.per_token_group_fp8_quant</b><br/>• 手写分组量化，读回归一化结果"]
        B1 --> B2
    end
    subgraph G3["打开 quant_fp8，RMSNormQuantFusionPass 匹配成功"]
        direction TB
        C1["<b>_C.rms_norm_per_block_quant</b><br/>• 手写的 1 个 kernel：加残差、RMSNorm、分组量化"]
    end
    G1 -- "量化改用手写：融合断开" --> G2
    G2 -- "融合 pass 接回" --> G3
```

**说明**：

- 第一种只是对照：把量化也交给 Inductor 生成。vLLM 在 H100 上不这样做，源码注释说 H100 上手写的 CUDA kernel 比原语实现快（注释指向 vLLM 的 issue 25094），于是对权重按块量化的模型自动打开 `quant_fp8` 这个 CustomOp；
- 第二种是只打开 CustomOp 的结果：量化在图里成了不透明的 `_C.per_token_group_fp8_quant`，Inductor 不能把它和 RMSNorm 融在一起。手写量化快了，但归一化结果多了一次写回 HBM 和读出，又回到上一节 ③ 那样两个 kernel 的情形；
- 第三种是 vLLM 实际得到的：`enable_norm_fusion` 因为 `quant_fp8` 打开而返回真，`RMSNormQuantFusionPass` 随之打开，用 group 量化的模式把「`fused_add_rms_norm` + 分组量化」换成手写的 `_C.rms_norm_per_block_quant`。手写的单点速度和融合都要到了，代价是这个 kernel 和那 64 个分组量化的模式要有人写、有人维护。

自动打开 `quant_fp8` 的是 `VllmConfig.__post_init__` 里的这一段：

```python title="vllm/config/vllm.py：块量化权重时打开 quant_fp8 这个 CustomOp（v0.35.0，节选）"
# Enable quant_fp8 CUDA ops (TODO disable in follow up)
# On H100 the CUDA kernel is faster than
# native implementation
# https://github.com/vllm-project/vllm/issues/25094
if has_blocked_weights():
    self.compilation_config.enable_custom_op_by_default("quant_fp8")
```

`enable_custom_op_by_default`（`vllm/config/compilation.py`）留了一个口子：`custom_ops` 里已经有 `+quant_fp8` 或 `-quant_fp8` 时它什么都不做。所以用户写了 `-quant_fp8`，就不会再追加 `+quant_fp8`，量化回到第一种。

这是[「图上按模式替换」](/operator-implementation-routes.html#2-图上按模式替换认出一段子图换成手写的融合-kernel)这种融合办法存在的典型场景：**某一步的手写 kernel 单点快到值得放弃编译器自动融合，融合 pass 负责把因此断开的融合接回去。**

### 4. 默认选择汇总

「加残差 + RMSNorm + 静态 FP8 量化」这三步，前三节一共出现了这几种配置：

| 配置 | 归一化和量化各用什么 | 融合由谁做 | kernel 数与每元素读写 | 什么时候是这种 |
|---|---|---|---|---|
| ① 不开编译 | `_C.fused_add_rms_norm`<br/>`_C.static_scaled_fp8_quant` | 没有人做 | 2 个，11 B | `--enforce-eager` 的默认 |
| ② 开编译，全部原语 | `native`<br/>`forward_native` | Inductor | 1 个，7 B | 开编译的默认 |
| ③ 开编译，手写 kernel 排前 | `_C.fused_add_rms_norm`<br/>量化用原语或手写 | 融不了 | 2 个，11 B | 改了优先级表或 `custom_ops`，又没有模式匹配上 |
| ④ 开编译，换进融合 kernel | 两步合在一个算子里（`…_static_fp8_quant`） | 融合 pass | 1 个，7 B | 打开了 `fuse_norm_quant`，模式匹配上 |

表：加残差、RMSNorm、静态 FP8 量化的四种配置（主体张量单次读写模型）

激活和 RoPE 是同一笔账：

| 算子 | 不开编译 | 开编译 | 说明 |
|---|---|---|---|
| RMSNorm | `vllm_c`：1 个 kernel、4 B | `native`，由 Inductor 融合 | 不开编译时 `native` 是 8 个 kernel、36 B |
| `SiluAndMul` | `_C.silu_and_mul`：1 个 kernel、6 B | `forward_native`，由 Inductor 融合 | 不开编译时原语是 2 个 kernel、10 B：silu 读 2 写 2，乘法读 4 写 2 |
| RoPE | `vllm_c` | `native`；打开了 RoPE 的 `CustomOp` 或任何一个 RoPE 融合 pass 时用 `vllm_c` | 融合 pass 只认得一部分写法，没匹配上的 RoPE 也留在手写 kernel 上 |

表：三种算子在 CUDA 平台上的默认选择（vLLM v0.35.0；字节数按每个输出元素、主体张量单次读写计，bf16）

融合这件事本身由谁来做，是交给编译器，还是像 `LlamaMLP.forward` 里的 `maybe_fused_act_quant` 那样写进模型代码，见[《算子的实现路线》](/operator-implementation-routes.html#2-融合交给编译器还是写进模型代码)。

### 5. 练习：在 CPU 上看融合在哪里断开

下面的脚本在 CPU 上用 Inductor 把同一段「加残差 + RMSNorm + 量化」编译两次，看 kernel 的边界落在哪里。CPU 上用 int8 量化代替 FP8，因为这里只看边界，不看数值：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：练习里两种写法交给 Inductor 后，kernel 的边界在哪里
flowchart TB
    subgraph NAT["layer_native：三步全是原语"]
        direction TB
        subgraph NK["Inductor 看得见、可以融合的范围"]
            direction TB
            N1["<b>加残差</b><br/>• float()、add，to(bf16) 得新 residual"]
            N2["<b>RMSNorm</b><br/>• pow、mean、rsqrt、mul、乘 weight"]
            N3["<b>int8 量化</b><br/>• 乘 1/scale、round、clamp、to(int8)"]
            N1 --> N2 --> N3
        end
    end
    subgraph OPQ["layer_opaque：前两步包成 demo::add_rms_norm"]
        direction TB
        O1["<b>外部调用 torch.ops.demo.add_rms_norm.default</b><br/>• 编译时只从 Fake 实现知道输出形状<br/>• y 和新 residual 作为完整张量写出"]
        subgraph OPK["Inductor 看得见、可以融合的范围"]
            direction TB
            O3["<b>int8 量化</b><br/>• 乘 1/scale、round、clamp、to(int8)"]
        end
        O1 -- "融合在这里断开：读回 y" --> OPK
    end
    NAT ~~~ OPQ
    classDef gen fill:#e8f5e9,stroke:#2e7d32
    classDef ext fill:#ffebee,stroke:#c62828
    class N1,N2,N3,O3 gen
    class O1 ext
```

**说明**：

- 上方 `layer_native` 全用原语：三步都在 Inductor 看得见的图里，合成几个 kernel 由它的调度器决定，中间结果可以不写出去；
- 下方 `layer_opaque` 把加残差和 RMSNorm 包成自定义算子 `demo::add_rms_norm`，只注册 Fake 实现（只给出输出的形状和类型，不算数值），模拟 `vllm_c` 那样的不透明调用。Inductor 不知道它里面做什么，生成的代码里只能原样调用它，`y` 和新 `residual` 都作为完整张量写出来；
- 红框和绿框之间就是融合断开的地方：量化读回 `y`，由 Inductor 单独生成 kernel。这是第 2 节 ③ 的情形，只是不透明的一侧从 CUDA kernel 换成了自定义算子。

脚本需要 PyTorch 2.4 及以上（`torch.library.custom_op`）和一个 C++ 编译器。

```python title="inductor_fusion_demo.py：原语版本与不透明算子版本各生成几个 kernel"
import re

import torch
from torch._inductor.utils import run_and_get_code

H = 4096
EPS = 1e-5

def add_rms_norm_ref(x, residual, weight):
    # 与 vllm/ir/ops/layernorm.py 的 fused_add_rms_norm 同一算法
    orig = x.dtype
    s = x.float() + residual.float()
    new_residual = s.to(orig)
    var = s.pow(2).mean(dim=-1, keepdim=True)
    y = (s * torch.rsqrt(var + EPS)).to(orig) * weight
    return y, new_residual

def quant_int8(y, scale):
    q = (y.float() * (1.0 / scale)).round()
    return q.clamp(-128, 127).to(torch.int8)

def layer_native(x, residual, weight, scale):
    y, residual = add_rms_norm_ref(x, residual, weight)
    return quant_int8(y, scale), residual

@torch.library.custom_op("demo::add_rms_norm", mutates_args=())
def add_rms_norm_opaque(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return add_rms_norm_ref(x, residual, weight)

@add_rms_norm_opaque.register_fake
def _(x, residual, weight):
    return torch.empty_like(x), torch.empty_like(residual)

def layer_opaque(x, residual, weight, scale):
    y, residual = torch.ops.demo.add_rms_norm(x, residual, weight)
    return quant_int8(y, scale), residual

def kernels(fn):
    torch._dynamo.reset()
    x = torch.randn(64, H, dtype=torch.bfloat16)
    residual = torch.randn(64, H, dtype=torch.bfloat16)
    weight = torch.randn(H, dtype=torch.bfloat16)
    scale = torch.tensor(0.05)
    compiled = torch.compile(fn, backend="inductor")
    _, codes = run_and_get_code(compiled, x, residual, weight, scale)
    code = "\n".join(codes)
    names = re.findall(r"^(cpp_fused_\w+|triton_\w+) = async_compile", code, re.M)
    extern = re.findall(r"=\s*torch\.ops\.demo\.add_rms_norm\.default\(", code)
    return names, len(extern)

for fn in (layer_native, layer_opaque):
    names, extern = kernels(fn)
    print(fn.__name__, "generated kernels:", names, "extern calls:", extern)
```

运行 `python inductor_fusion_demo.py`，对比两行输出里生成的 kernel 个数，以及第二行的外部调用次数。想看生成的代码本身，运行时加上环境变量 `TORCH_LOGS=output_code`。

在 Linux、PyTorch 2.14.0（CPU，g++）上，两种写法各生成一个 kernel，名字里列着被融进去的原语：

| 写法 | Inductor 生成的 kernel | 融进去的步骤 |
|---|---|---|
| `layer_native` | `cpp_fused__to_copy_add_clamp_mean_mul_pow_round_rsqrt_0` | 加残差（`add`）、RMSNorm（`pow`、`mean`、`rsqrt`、`mul`）、量化（`round`、`clamp`）全在一个 kernel 里 |
| `layer_opaque` | `cpp_fused__to_copy_clamp_mul_round_0` | 只有量化；加残差和 RMSNorm 在它前面的一次外部调用里 |

表：练习的两种写法在 PyTorch 2.14.0 CPU 上各生成的 kernel

`layer_opaque` 生成的代码里，自定义算子是原样的一行调用，前后的原语没有并进去：

```python title="layer_opaque 生成的代码里对自定义算子的调用（PyTorch 2.14.0 CPU，节选）"
buf0 = torch.ops.demo.add_rms_norm.default(arg0_1, arg1_1, arg2_1)
```

脚本里数外部调用的正则只匹配这种赋值形式的调用行。生成的代码里还有几行断言和注释也带着算子的名字，不算调用。

## 七、本文小结

1. **无状态小算子的两个特点**：不绑权重布局、不绑跨步状态，「用哪个实现」哪个时间点定都行；每个元素只做几次运算，耗时由搬多少字节决定。RMSNorm、激活、RoPE 都属于这一类。
2. **算对的定义**：同一个公式的两种舍入顺序差一格，都对。「算对」定义成每个元素与基准的差不超过 atol + rtol × 基准值；atol 是固定的差，给接近 0 的元素兜底，rtol 是比例，随数值大小变化。bf16 在 1.86 附近允许上下各 3 格。
3. **三种算子算什么**：RMSNorm 每行求一个平方均值，再用它缩放整行；SwiGLU 的激活把输入切成两半，一半做 SiLU 后乘到另一半上，宽度减半；RoPE 按 token 的位置从 cos / sin 表取一行，把 query、key 两两一对旋转，原地写回。只有 RMSNorm 有规约。
4. **最小实现就是参考实现**：几行 PyTorch 原语。它是语义、兜底，也是开编译时交给编译器融合的原料。
5. **手写 kernel 都是一行交给一个线程块**：RMSNorm 要在块内把部分和合成一个，线程之间有同步；激活和 RoPE 每个线程各算各的，不用共享内存。
6. **现有实现三条路线都有**：原语组合是 `native`，开编译时由 Inductor 融合；直接手写是 `vllm_c`，另有把前后几步做进同一个 kernel 的融合 kernel，每种组合一个；调外部库是 Oink 和 AITER。CPU 上的手写用向量类型加 OpenMP，一行交给一个线程。
7. **什么时候选哪种**：不开编译时手写 kernel 单点快，`rms_norm` 的 `native` 是 8 个 kernel、每元素 36 字节，`vllm_c` 是 1 个 kernel、4 字节（按主体张量单次读写计），默认名单是 `["vllm_c", "native"]`。开编译时参考实现能被融合，「加残差 + RMSNorm + 静态 FP8 量化」融成一个 kernel 是每元素 7 字节，选 `vllm_c` 又没有融合 kernel 是两个 kernel、11 字节，默认名单是 `["native"]`。块量化 FP8 模型是例外：H100 上自动打开手写的量化 kernel，再用融合 pass 把融合补回来。

这一篇的三种算子都靠融合省字节：它们本身算得很少，快慢取决于中间结果落不落显存，所以开编译时交给编译器最合算。从[《低比特线性层》](/low-bit-linear-layer-operators.html)起是绑了持久布局的大算子：耗时由运算量决定，权重或 KV cache 的布局又和 kernel 绑在一起，编译器融不动，主要靠手写和外部库，「用哪个实现」也要在加载或构造时就定下来。

## 八、自测

1. SwiGLU 的一行输入是 `[0, 2, 1, -1, 5, 0.5, 2, 3]`，d = 4。输出有几个数？第 0 个是多少，为什么？

   <details markdown="1"><summary>答案</summary>
   4 个。gate 是 `[0, 2, 1, -1]`，up 是 `[5, 0.5, 2, 3]`。第 0 个是 silu(0) × 5 = 0：silu(0) = 0 × sigmoid(0) = 0，门关掉，up 是多少都一样。第 1 个是 1.7616 × 0.5 = 0.8808。
   </details>

2. RoPE 的 cos / sin 表由输入决定吗？为什么它不算「带状态」？

   <details markdown="1"><summary>答案</summary>
   不由输入决定。角度只和位置、组号有关，表由配置里的 `rotary_dim`、`max_position_embeddings`、`base` 在构造时算出来，之后每一步只读。它不进 checkpoint，也不跨步更新，所以 RoPE 换一个实现不需要搬运或重排任何东西。
   </details>

3. 一个新实现在 bf16 上对某个元素算出 1.875，参考实现的输出是 1.859375（1 到 2 之间 bf16 相邻两个数相差 0.0078125）。这个元素能通过和参考实现的比对吗？差几格？

   <details markdown="1"><summary>答案</summary>
   能通过。差值 0.015625，是 2 格；bf16 的容忍度是 $$10^{-3} + 1.6 \times 10^{-2} \times 1.859375 = 0.03075$$，0.015625 在范围内。`rms_norm` 只对 fp16 放宽过容忍度，bf16 用默认值。
   </details>

4. `rms_norm` 的手写 kernel 里有 `BlockReduce` 和 `__syncthreads()`，`act_and_mul_kernel` 里没有。为什么？

   <details markdown="1"><summary>答案</summary>
   RMSNorm 每个输出都要用到整行的平方均值。一行分给几百个线程，每个线程只有自己那 8 个数的部分和，要合成一个，再把缩放系数交回所有线程，中间必须同步。激活的第 i 个输出只要 gate 和 up 的第 i 个数，都在同一个线程手里，线程之间没有要交换的东西。
   </details>

5. 不开编译时，`rms_norm` 的参考实现（优先级表里的 `native`）对一个 `[T, 4096]` 的 bf16 输入要启动几个 kernel、每元素读写多少字节？`vllm_c` 呢？

   <details markdown="1"><summary>答案</summary>
   `native`：8 个 kernel（`to(float32)`、`pow`、`mean`、`add`、`rsqrt`、`mul`、`to(bfloat16)`、`mul(weight)`），按每个张量读写一次计，每元素 36 字节。`vllm_c`：1 个 kernel，读 2 写 2，每元素 4 字节。
   </details>

6. RoPE 的手写 kernel 原地改写 query。如果把 `x_f`、`y_f` 两行去掉，直接写 `arr[x] = arr[x] * cos - arr[y] * sin; arr[y] = arr[y] * cos + arr[x] * sin;`，会错在哪？

   <details markdown="1"><summary>答案</summary>
   第二个式子读到的 `arr[x]` 已经被第一个式子改写过了。拿正文的例子，位置 1、下标 0 和 2：第一个式子写入 −1.9841，第二个式子本该用旧值 1，得到 3 × 0.5403 + 1 × 0.8415 = 2.4624，现在用了 −1.9841，得到 1.6209 − 1.6696 = −0.0487。
   </details>

7. H100 上把 vLLM 从默认配置换成 `--enforce-eager`，`SiluAndMul` 从哪份实现换到哪份？只看这一个算子的 kernel 数和读写量，不开编译时为什么不用原语？

   <details markdown="1"><summary>答案</summary>
   从 `forward_native`（原语，由 Inductor 和前后的运算融合）换到 `forward_cuda`（手写的 `_C.silu_and_mul`）。不开编译时没有人融合，原语要启动 2 个 kernel：`F.silu` 读 2 字节写 2 字节，乘法读 4 字节写 2 字节，每个输出元素 10 字节；手写的是 1 个 kernel，读 4 写 2，共 6 字节。
   </details>

[^q0]: 指定一份用 PyTorch 原语写的实现当基准，别的实现的每个元素与它的差不超过 atol + rtol × 基准值，就算对。例如 bf16 的默认容忍度是 atol = 1e-3、rtol = 1.6e-2：基准是 1.859375 时允许差 0.03075，两种乘法顺序得到的 1.859375 和 1.8671875 只差一格（0.0078125），都对。不能要求逐位相同，因为公式没有规定舍入的先后。详见[第二章第 3、4 节](#3-两个都对的实现差一格)。

[^q1]: 三种 kernel 都是一行（一个 token）交给一个线程块，差在块内要不要交换数据。RMSNorm 要整行的平方均值，每个线程先加自己那 8 个数，再由 `BlockReduce` 合成一个，缩放系数经共享内存交回各线程，中间要同步。激活的每个输出只要 gate 和 up 各一个数，线程读自己那一段、算完就写。RoPE 每个线程处理若干对数，按 token 的位置从表里取 cos、sin，一对数由同一个线程读写，也不用同步。详见[第五章](#五现有实现各是怎么做的)。

[^q2]: 因为开编译时有融合可做，不开时没有。不开编译时，`native` 只能按原语逐个执行（`rms_norm` 是 8 个 kernel、每元素 36 字节），手写的 `vllm_c` 是 1 个 kernel；单次读写模型是 4 字节，计入第二次读 `x` 是 6 字节，单点快就是全部，所以默认名单是 `["vllm_c", "native"]`。开编译时，`VllmIRLoweringPass` 把 `native` 的原语替换进图，Inductor 能把加残差、RMSNorm 和后面的量化融成一个 kernel（每元素 7 字节）；若选 `vllm_c`，换进图的是不透明的外部调用，Inductor 对非 Triton 的外部节点一律不融，整段变成两个 kernel、11 字节，所以默认名单是 `["native"]`。手写融合 kernel 加融合 pass 也能做到一个 kernel，但每种组合都要人写，Inductor 对任何后继操作都适用，所以融合 pass 只在 `CustomOp` 打开或优先级表首项不是 `native` 时打开。详见[第六章](#六什么时候选哪种实现)。
