---
layout: post
series: operator-development
title: "算子开发（02）：无状态小算子——RMSNorm、激活与 RoPE"
subtitle: "Stateless Small Operators: RMSNorm, Activations and RoPE, from Formula to Engine"
date: 2026-09-04 08:00:00 +0800
tags: [Operator, Kernel, PyTorch, vLLM, Architecture, AI-Infra]
catalog: true
updated: 2026-12-19
---

> **更新 @2026-12-19**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。vLLM IR 在 v0.35.0 里仍在使用，但上游已标为弃用，本文只讲它的思想。

[《算子开发：从一个 kernel 到接进训练与推理引擎》](/operator-development-from-kernel-to-engine.html)的总纲把算子按「绑什么」分类：低比特线性层绑权重的内存布局，attention 绑跨步存在的 KV cache，MoE 层几样都绑。RMSNorm、激活、RoPE 是第一类，什么都不绑：不绑权重在显存里的布局，也不绑跨步存在的状态，输出只由这一次的输入决定。这一类有两个特点：

- **「用哪个实现」在哪个时间点定都行**：可以在构造模型层时定，也可以推迟到编译时；
- **耗时由搬多少字节决定**：每个元素只做几次运算，算力闲着等数据，所以能不能和前后的算子融合，比单个 kernel 快不快重要（[《算子的实现路线》](/operator-implementation-routes.html#3-原语组合参考实现本身就能跑)的背景提示「为什么只数读写字节」）。

这一篇以 RMSNorm 为主角，按后面各篇共用的顺序走一遍：算什么，自己实现一个最小的，现有几种实现各是怎么做的，什么时候选哪种，怎样接进引擎，怎样测试。最后看同一类的激活与 RoPE，以及别的算子在这些步骤上多交什么。

例子是 vLLM v0.35.0 里 Llama 解码层的第一层归一化：

```python title="vllm/model_executor/models/llama.py：LlamaDecoderLayer.forward 的第一层归一化（v0.35.0）"
hidden_states = self.input_layernorm(hidden_states)
```

`input_layernorm` 是一个 RMSNorm（Root Mean Square Layer Normalization，均方根归一化；第二章先用四个数把它手算一遍）。假设 vLLM 里还没有这个算子，由你来加：它要在 NVIDIA、AMD、Intel 的 GPU 上各用合适的 kernel，没有专用 kernel 的平台也要能跑，[开不开编译](# "tip: vLLM 默认用 torch.compile 把模型编译成融合后的 kernel 再跑；部署者加 --enforce-eager 或 -O0 才不编译，逐个算子直接执行。两种模式下各项默认值的区别在第五章和第七章第 2 节。")结果都要一致。核心问题是：

> **`torch.ops._C.rms_norm` 这个名字背后是哪几样东西，各写在哪个文件里？[^q0] vLLM 的 `RMSNorm` 层在 CUDA、ROCm、CPU 上各走到哪个方法，是什么时候定下来的？[^q1] 同一个 RMSNorm，vLLM 开编译时默认用参考实现，不开时默认用手写 kernel，为什么？[^q2]**

> **写一个算子，kernel 只占其中一步。之前要先定契约，之后要测试、要打包交付。每一步交出的东西都落在固定的文件里，错了也在固定的时刻暴露。**

## 一、总览

本文按**实现一类算子的六块**组织，和本系列后面各篇相同：算什么（第二章），自己实现一个最小的（第三章），现有几种实现各是怎么做的（第四章），什么时候选哪种（第五章），接进引擎（第六、七章），测试与验收（第八章）。接进引擎分两章，因为它跨两套规矩：第六章把 kernel 注册成 PyTorch 算子并交付出去，这是 PyTorch 定的，换哪个引擎都一样；第七章用 vLLM 的 `CustomOp` 把算子按平台接进模型层，这是 vLLM 自己的做法。测试放在这两章之后：登记是否合规（`opcheck`）和数值是否对得上，在第八章一起验收。六块都用 RMSNorm 走；第九章换成同一类的激活与 RoPE，看要改哪几处；第十章看别的算子在这六块上多交什么。

本文用到[《算子的实现路线》](/operator-implementation-routes.html)里的两组名字。**实现路线**说的是 kernel 从哪来：

- **原语组合**：只用 PyTorch 原语写，用后端已有的 kernel；
- **直接手写**：自己写 kernel、自己维护；
- **调外部库**：kernel 由别人写、别人维护，自己只写一层封装。

**融合办法**说的是怎样把相邻几步合进一个 kernel、少读写几遍显存：

- **编译器自动融合**：开编译时，Inductor 把原语合成一个 kernel；
- **图上按模式替换**：开编译时，一个 pass 在图里认出固定的几步，换成写好的融合 kernel；
- **在模型代码里直接调融合算子**：模型代码自己把几步写成一次调用，不开编译也生效。

算子发出去之后怎样被调用、怎样和编译器配合、怎样排障，在[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：RMSNorm 的六块，再到同一类的其他算子和别的算子
flowchart TB
    subgraph SIX["RMSNorm 的六块（第二至八章）"]
        direction TB
        C2["<b>RMSNorm 算什么（第二章）</b><br/>• 公式，四个数手算一遍<br/>• 两个都对的实现差一格<br/>• atol 与 rtol：什么样的输出算对"]
        C3["<b>最小实现（第三章）</b><br/>• 七行 PyTorch 原语<br/>• 它就是 vLLM 里的参考实现"]
        C4["<b>现有实现各是怎么做的（第四章）</b><br/>• vllm_c 的 CUDA kernel<br/>• 开编译时 Inductor 生成的 kernel<br/>• 融合 kernel<br/>• 外部库：Oink 与 AITER"]
        C5["<b>什么时候选哪种实现（第五章）</b><br/>• 不开编译：手写 kernel 单点快<br/>• 开编译：参考实现能被融合<br/>• 例外：块量化模型<br/>• 融合交给编译器，还是写进模型代码"]
        C6["<b>PyTorch 算子的注册与交付（第六章）</b><br/>• schema：调用者分配输出<br/>• Dispatcher：把 kernel 挂到 CUDA 键<br/>• Fake 实现：编译时只推形状<br/>• .so、wheel 与 stable ABI"]
        C7["<b>接进 vLLM：CustomOp 与分发（第七章）</b><br/>• 构造时按配置和平台选 forward_* 方法<br/>• RMSNorm 的几个方法<br/>• vLLM IR：只讲思想<br/>• 一次调用穿过三层"]
        C8["<b>测试与验收（第八章）</b><br/>• 模型层比对与 opcheck<br/>• 每个实现按容忍度和参考实现比<br/>• 三类检查各挡一种错"]
        C2 -- "先定它算什么、什么算对" --> C3
        C3 -- "同一份语义，别人还怎么做" --> C4
        C4 -- "几种实现里默认用哪个" --> C5
        C5 -- "选出来的 kernel 先做成 PyTorch 算子" --> C6
        C6 -- "模型代码怎样按平台调到它" --> C7
        C7 -- "同一个层背后有几个实现，要证明它们可以互换" --> C8
    end
    subgraph MORE["从 RMSNorm 往外（第九、十章）"]
        direction TB
        C9["<b>同一类的其他算子：激活与 RoPE（第九章）</b><br/>• 对应的 CustomOp 类与实现<br/>• 和 RMSNorm 的做法差在哪"]
        C10["<b>别的算子多交什么（第十章）</b><br/>• 绑什么，就多交什么<br/>• 训练侧多交一个反向<br/>• 缺一步会怎样"]
        C9 -- "同一类之外" --> C10
    end
    C8 -- "换一个算子要改哪几处" --> C9
    classDef need fill:#f5f5f5,stroke:#616161
    classDef impl fill:#fff3e0,stroke:#b45309
    classDef eng fill:#e3f2fd,stroke:#1565c0
    classDef more fill:#e8f5e9,stroke:#2e7d32
    class C2,C8 need
    class C3,C4,C5 impl
    class C6,C7 eng
    class C9,C10 more
```

**说明**：

- **RMSNorm 算什么**：`[1, 2, 3, 4]` 一行手算出结果；两种乘法顺序得到 1.859375 和 1.8671875，都符合公式；「算对」定义成与基准的差不超过 atol + rtol × 基准值（[第二章](#二rmsnorm-算什么)）。
- **最小实现**：把手算的七步写成一个只用 PyTorch 原语的函数，在 CPU 上就能跑；vLLM 里的参考实现和它是同一份（[第三章](#三最小实现用-pytorch-原语写的参考实现)）。
- **现有实现各是怎么做的**：手写的 CUDA kernel 怎样把一行分给线程，开编译时 Inductor 生成的 kernel，把加残差、量化做进同一个 kernel 的融合 kernel，Oink 与 AITER 两个外部库（[第四章](#四现有实现各是怎么做的)）。
- **什么时候选哪种实现**：把这些实现放到 vLLM 的两种运行方式里比 kernel 数和显存读写量，得出默认值；再看 vLLM 正在把融合从编译器 pass 挪进模型代码的取舍（[第五章](#五什么时候选哪种实现)）。
- **PyTorch 算子的注册与交付**（蓝色）：`torch.ops._C.rms_norm` 的 schema 怎么读，实现怎样挂到 `CUDA` 这个 DispatchKey 上，编译时靠什么推形状，`.so` 怎样进 wheel、为什么不随 PyTorch 版本重编（[第六章](#六pytorch-算子的注册与交付)）。
- **接进 vLLM**（蓝色）：模型层用 `CustomOp` 按配置和平台分方法，`RMSNorm` 的几个方法各写了什么，`forward_native` 里调用的 vLLM IR 是什么想法，一次调用怎样穿过 `CustomOp`、IR、Dispatcher 三层（[第七章](#七接进-vllmcustomop-与分发)）。
- **测试与验收**：模型层和参考实现比、对 `_C::rms_norm` 跑 `opcheck`；原语写的那一份当基准，每个实现按数据类型的容忍度和它比（[第八章](#八测试与验收)）。
- **同一类的其他算子**：`SiluAndMul`、`GeluAndMul`、RoPE 等各有哪些实现，换一个算子要改哪几处（[第九章](#九同一类的其他算子激活与-rope)）。
- **别的算子多交什么**：低比特线性层、attention 后端、MoE 层、训练算子各在 RMSNorm 的基础上多交哪几样，缺一样时的后果（[第十章](#十别的算子多交什么)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | RMSNorm 算什么 | 公式与一行的循环<br/>四个数手算一遍<br/>两个都对的实现差一格<br/>什么样的输出算对：atol 与 rtol |
| 三 | 最小实现 | 一个函数，七行原语<br/>vLLM 里的同一份参考实现 |
| 四 | 现有实现各是怎么做的 | `vllm_c` 的 CUDA kernel<br/>开编译时 Inductor 生成的 kernel<br/>融合 kernel<br/>外部库：Oink 与 AITER |
| 五 | 什么时候选哪种实现 | 不开编译：手写 kernel 单点快<br/>开编译：参考实现能被融合，带宽受限<br/>例外：块量化模型打开 CustomOp 再用融合 pass 补回来<br/>融合交给编译器，还是写进模型代码<br/>练习 |
| 六 | PyTorch 算子的注册与交付 | 一个 PyTorch 算子由哪几部分组成<br/>schema：调用者分配输出<br/>Dispatcher 与 DispatchKey<br/>把 kernel 挂到 CUDA 键上<br/>Fake 实现<br/>交付：`.so`、wheel 与 stable ABI |
| 七 | 接进 vLLM：`CustomOp` 与分发 | 为什么要有 `CustomOp`<br/>`CustomOp` 的机制<br/>`RMSNorm` 的几个方法各写了什么<br/>vLLM IR 的思想<br/>一次调用怎样穿过三层 |
| 八 | 测试与验收 | 模型层的比对与 `_C::rms_norm` 的 `opcheck`<br/>每个实现和参考实现做的四项比对<br/>参考实现自己的用例与 `opcheck`<br/>三类检查各挡一种错 |
| 九 | 同一类的其他算子 | 激活与 RoPE 的 `CustomOp` 类、实现，和 RMSNorm 的差别 |
| 十 | 别的算子多交什么 | 各类算子多交的东西<br/>训练侧的算子多交一个反向<br/>缺一步会怎样 |
| 十一 | 本文小结 |  |
| 十二 | 自测 | 10 道题 |

表：本文的章节安排

## 二、RMSNorm 算什么

这一章只用纸笔和几行 PyTorch，把 RMSNorm 算一遍，并定下什么样的输出算对。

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
- 这七行是后文说的**参考实现**：用 PyTorch [原语](# "tip: PyTorch 自带的基础运算，如 pow、mean、rsqrt、乘法、类型转换。每个原语本身也是一个 PyTorch 算子（aten::pow 等），调用时各自经过 Dispatcher 找到对应设备的 kernel，见第六章第 3 节。")一步一步写出来、拿来当基准的那一份。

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

## 三、最小实现：用 PyTorch 原语写的参考实现

第二章第 2 节手算的七步，每一步都是一个 PyTorch 原语。把它们写进一个函数，就是 RMSNorm 的最小实现：不写任何 kernel，PyTorch 支持的设备上都能跑。它是三条实现路线里的「原语组合」（[《算子的实现路线》](/operator-implementation-routes.html#3-原语组合参考实现本身就能跑)），也是后面每一种实现对拍的基准。

### 1. 一个函数，七行原语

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

- [转成 fp32](#m-f32)：平方和要在 fp32 里累加。bf16 只有 8 位有效位，直接在 bf16 里累加 4096 个数会丢精度，第八章第 4 节有一个加到 256 就不再增长的例子；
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

- 多出的 [`variance_size`](#ref-vs) 让平方均值只用每行的前几维算，缩放仍然作用在整行上。第四章的手写 kernel 和外部库都不支持它，遇到就退回这份参考实现；
- `@register_op` 把这个函数登记成 vLLM IR 的一个算子，名字是 `rms_norm`。vLLM IR 是什么、为什么已弃用，在第七章第 4 节；这里只需要知道：模型层的 `RMSNorm.forward_native` 最后调到的就是这个函数，vLLM 给它起的名字是 `native`；
- 参考实现担三个角色：**语义**，别的实现算出来的要和它对得上；**兜底**，没有专用 kernel 的平台、专用 kernel 不接的参数都用它；**开编译时交给编译器融合的原料**（第五章）。

## 四、现有实现各是怎么做的

同一个 RMSNorm，v0.35.0 里有下面几种做法。每一种都从两方面看：kernel 从哪来，怎样和前后的算子融合。

| 做法 | 实现路线 | 怎样融合 | kernel 在哪 | 什么时候用到 |
|---|---|---|---|---|
| `native`，不开编译 | 原语组合 | 不融合：一个原语启动一个 kernel | PyTorch 自带的原语 kernel | 兜底 |
| `native`，开编译（第 2 节） | 原语组合 | 编译器自动融合 | 引擎启动时由 Inductor 生成的 Triton kernel | 开编译时的默认 |
| `vllm_c`（第 1 节） | 直接手写 | 不融合：只做 RMSNorm | `csrc/layernorm_kernels.cu` | CUDA、ROCm 平台不开编译时的默认 |
| 融合 kernel（第 3 节） | 直接手写 | 加残差的由模型层直接调<br/>带量化的由融合 pass 按模式换进图 | `csrc/layernorm_kernels.cu`<br/>`csrc/layernorm_quant_kernels.cu`<br/>`csrc/quantization/fused_kernels/` | 带残差的调用；量化模型打开融合 pass 时 |
| `oink`、`aiter`（第 4 节） | 调外部库 | 不融合：只做 RMSNorm | Oink 插件、AMD 的 AITER 库 | Blackwell 上装了 Oink 插件并打开开关；ROCm 上打开 AITER |

表：RMSNorm 在 vLLM v0.35.0 里的几种做法

前两行是同一份代码：`native` 就是第三章那七行原语，写的人只交这一份。开不开编译是部署者的开关，打开之后，同样的原语由 Inductor 生成一个融合好的 kernel。

表里的 `native`、`vllm_c`、`oink`、`aiter` 是 vLLM 给这几种实现起的名字。v0.35.0 里它们登记在同一个算子名 `rms_norm` 下，每个平台有一份有序的名单，下文叫**优先级表**，调用时从前往后取第一个能用的。登记和选择的机制在第七章第 4 节；本章和第五章只用到「名单里排第一的是谁」。

### 1. `vllm_c` 的 CUDA kernel：一行交给一个线程块

`vllm_c` 走的是「直接手写」这条路线，不是「调外部库」。它在 Python 一侧只是一个很薄的函数，分配输出，再调 `torch.ops._C.rms_norm`，看上去很像在调别人的库；但 `_C` 是 vLLM 自己的扩展模块，被调的 CUDA kernel 就在 vLLM 仓库的 `csrc/` 里，由 vLLM 编写、编译和维护。**区分这两条路线看 kernel 由谁写、谁维护，不看 Python 里怎么调。**真正调外部库的是第 4 节的 `oink` 和 `aiter`：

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
- [调用](#vc-call)分两步：调用者先分配输出，再把它连同输入传给 `torch.ops._C.rms_norm`。这个名字是 C++ 写的 kernel 注册成 PyTorch 算子后在 Python 里的入口，怎样注册在第六章。

kernel 本身在 `csrc/layernorm_kernels.cu`。输入取 4 个请求的一步 decode：`x` 是 `[4, 4096]` 的 bf16，共 32 KiB。图里的 grid、block、线程是 GPU 执行一个 kernel 的三级单位，见[《算子的实现路线》](/operator-implementation-routes.html#2-例子加残差rmsnorm量化三步)的背景提示「GPU 怎样执行一个 kernel，数据放在哪」。

![vllm_c 的 rms_norm kernel 怎样把 [4, 4096] 分给线程](/img/in-post/anatomy-of-an-operator-kernel-threads.svg)

**说明**：

- 上半部分是 grid：`rms_norm` 的 C++ 函数让 grid 取 token 数，一行交给一个 block，4 行就是 4 个 block。四个 block 互不通信，各算各的一行：RMSNorm 的规约只在一行之内，行与行之间没有依赖；
- 下半部分展开 block 0。一个线程一次读 16 字节，也就是 8 个 bf16，所以一行 4096 个数要 4096 / 8 = 512 个线程（token 数少于 256 时一个 block 最多 1024 个线程，大于等于 256 时最多 256 个；批不变模式下固定最多 1024 个）；
- ①② 一行之内要把 4096 个平方加起来，分两步：先每个线程把自己的 8 个数加成一个部分和，再由 `cub::BlockReduce`（NVIDIA CUB 库提供的 block 内规约）把 512 个部分和加成一个。这一步要线程之间交换数据，所以必须在同一个 block 里；
- ③④ 缩放系数只算一次，由线程 0 写进共享内存，其他线程等它写完（`__syncthreads()`）再读，然后各自把自己那 8 个数乘完写回。整个 kernel 读两遍 `x`（求平方和一遍，乘系数一遍）、读一遍 `weight`、写一遍输出；
- 图里两个黄色方框是整个 block 只有一份的值，存放的位置不同。`s_variance` 是 kernel 里声明的共享内存变量（`__shared__ float s_variance`），线程 0 写、其余线程读；它存的是缩放系数（平方均值加 epsilon 后开方的倒数），名字沿用源码。Σx² 是 `BlockReduce` 的返回值，是每个线程的局部变量，源码只在线程 0 里用它，它不是 kernel 声明的共享内存变量；`BlockReduce` 做规约的中间过程用了另一块共享内存当临时存储（源码里的 `reduceStore`），图里没有画。

### 2. 开编译时 Inductor 生成的 kernel

开编译时默认的优先级表里只有 `native`（原因在第五章）。编译图里的 `rms_norm` 节点被换成第三章那串原语，交给 Inductor 生成代码。Inductor 不给 RMSNorm 单独生成一个 kernel，它把这串原语和前后能合并的逐元素运算放进同一个 Triton kernel（CPU 上是 C++ kernel）。

数据怎么走和 `vllm_c` 相同：一行交给一组线程，组内先规约出缩放系数，再各自乘完写回。差别在 kernel 的边界：

| 对比项 | `vllm_c` | Inductor 生成的 kernel |
|---|---|---|
| kernel 什么时候有 | 构建 wheel 时编好 | 引擎启动、编译模型时生成，结果缓存到磁盘 |
| kernel 的边界 | 固定，只做 RMSNorm | 由编译器定：RMSNorm 的原语，加上前后能合并的运算 |
| 归一化结果落不落显存 | 落：写进调用者分配的输出 | 后面的运算并进同一个 kernel 时不落 |
| 前后换一种运算 | 想融合就要另写一个融合 kernel | 不用改 |

表：vllm_c 与 Inductor 生成的 kernel

Inductor 怎样把 16 个原语节点合成一个 kernel、为什么「一行交给一组线程」可行，见[《算子的实现路线》](/operator-implementation-routes.html#1-编译器自动融合inductor-把原语融成一个-kernel)的「编译器自动融合」一节。

### 3. 融合 kernel：加残差 + RMSNorm、RMSNorm + 量化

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

- 思路都一样：第 1 节的 kernel 在一行之内读两遍，第一遍求平方和，第二遍乘系数写回。融合 kernel 把加残差放进第一遍、把量化放进第二遍，归一化的中间结果不落显存。`fused_add_rms_norm_static_fp8_quant` 在一行四个数上的两遍循环，见[《算子的实现路线》](/operator-implementation-routes.html#4-直接手写在-kernel-里把三步做完)的「直接手写」一节；
- 接进模型的办法有两种。`fused_add_rms_norm` 是在模型代码里直接调：`RMSNorm` 的调用带 `residual`、优先级表选中 `vllm_c` 时走它（第七章第 3 节）。带量化的四个是图上按模式替换，由融合 pass 换进编译图（[《算子的实现路线》](/operator-implementation-routes.html#3-图上按模式替换认出一段子图换成手写的融合-kernel)），什么时候会换见第五章第 2、3 节；
- 代价是每种组合一个 kernel：静态、动态 per-token、按组三种量化方式各要一个，换一种归一化或量化方式就要再写。

### 4. 外部库：Oink 与 AITER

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
- 调外部库这条路线一般要交的三样（薄封装、版本钉、能力声明），见[《算子的实现路线》](/operator-implementation-routes.html#5-调外部库用别人写好的-kernel自己只写一层封装)。

## 五、什么时候选哪种实现

vLLM 的默认选法是：**不开编译用手写的 `vllm_c`，开编译用原语写的 `native`。** 手写 kernel 明明更快，开编译时却不用它，这一章用 kernel 个数和显存读写量说明为什么。前两节各算一种运行方式，第 3 节看一个例外，第 4 节看融合为什么正在从编译器挪进模型代码。

例子从单个 RMSNorm 扩成 Llama 解码层里连着的三步：加残差、RMSNorm、把结果量化成 FP8 交给下一个线性层。读之前要知道两件事：

- **三步各算什么**：FP8、静态 scale 的含义和一行四个数的手算，见[《算子的实现路线》](/operator-implementation-routes.html#2-例子加残差rmsnorm量化三步)；
- **量化那一步也有两种实现**：它在模型里是 `QuantFP8` 层，由 `--compilation-config` 里的 `custom_ops` 决定用哪个，`all` 用手写的，`none` 用原语（机制在第七章第 2 节）。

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

- 上面 8 行是 `native` 的函数体在 eager 下的 8 次 kernel 启动，顺序和参考实现的代码一致。它们正是[《算子的实现路线》](/operator-implementation-routes.html#3-原语组合参考实现本身就能跑)那张 16 行表里 RMSNorm 的部分（第 5 到 11 行，加上开头把 `x` 转 fp32 的一次）；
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

[《算子的实现路线》](/operator-implementation-routes.html#3-原语组合参考实现本身就能跑)的背景提示说过，这段计算带宽受限，代入本例的数核对一下：三步每个元素只做 8 次左右的浮点运算（加残差 1 次、平方 1 次、累加 1 次、乘系数 1 次、乘 weight 1 次、乘 scale 倒数 1 次、截断的上下限比较 2 次），按单次读写模型要搬 7 字节，约 1.1 FLOP/B，远小于 H100 的约 20 FLOP/B（67 TFLOPS 的 fp32 算力 ÷ 3.35 TB/s 的 HBM 读写合计带宽，NVIDIA H100 数据手册）。用 3.35 TB/s 估算两种跑法只搬数据要花多久：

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

默认值也有例外，出在「块量化」的 FP8 模型上。块量化指权重按 128 × 128 的块各存一个 scale；与之配套，激活在运行时按每个 token 每 128 个元素一组做动态量化，即[《算子的实现路线》](/operator-implementation-routes.html#3-原语组合参考实现本身就能跑)里三种量化粒度那张图最右边的一种。`hidden_size` 4096 的激活 `[T, 4096]`，每行 32 组，要在运行时求出 `[T, 32]` 个 scale：每组先求 128 个数的绝对值最大值，再除以 448。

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

这是[「图上按模式替换」](/operator-implementation-routes.html#3-图上按模式替换认出一段子图换成手写的融合-kernel)这种融合办法存在的典型场景：**某一步的手写 kernel 单点快到值得放弃编译器自动融合，融合 pass 负责把因此断开的融合接回去。**

### 4. 融合交给编译器，还是写进模型代码

前三节用的是前两种融合办法，都发生在编译器里：编译器自动融合，由 Inductor 融原语；图上按模式替换，由融合 pass 把一段子图换成融合 kernel。模型代码里看不出哪里融合了。v0.35.0 里还有第三种：**在模型代码里直接调融合算子**。`LlamaMLP.forward` 里的激活就是这样写的：

```python title="vllm/model_executor/models/llama.py：LlamaMLP.forward（v0.35.0）"
def forward(self, x):
    x, _ = self.gate_up_proj(x)
    # !ref mf-call
    x = maybe_fused_act_quant(self.act_fn, x, self.down_proj)
    x, _ = self.down_proj(x)
    return x
```

[这一行](#mf-call)把激活 `self.act_fn`（`SiluAndMul`）和它下游的线性层 `self.down_proj` 一起交给 `maybe_fused_act_quant`。「激活 + 给下一个线性层做输入量化」和本章的「RMSNorm + 量化」是同一类融合，只是前一步从归一化换成了激活：

```python title="vllm/model_executor/layers/fusion/fused_act_quant.py：maybe_fused_act_quant（v0.35.0，节选）"
def maybe_fused_act_quant(act_fn, x, linear):
    # !ref mf-key
    key = get_input_quant_key(linear)
    if key is not None:
        registry_key = (type(act_fn), key)
        # !ref mf-lookup +1
        producer = _FUSED_ACT_QUANT.get(registry_key)
        support = _FUSED_ACT_QUANT_SUPPORT.get(registry_key)
        if producer is not None and (support is None or support(act_fn, x, linear)):
            # !ref mf-fused
            return producer(x, linear)
    # !ref mf-plain
    return act_fn(x)
```

节选去掉了类型注解和文档字符串。

**说明**：

1. [问下游的线性层](#mf-key)：你的 kernel 能直接接收哪种已经量化好的输入。线性层选定 kernel 后，把这个量化键登记在层上（同目录 `quant_activation.py` 的 `expose_input_quant_key`）；kernel 要自己量化输入时不登记，这里拿到 `None`；
2. [查两张表](#mf-lookup)：键是（激活的类型，量化键）。`_FUSED_ACT_QUANT` 给出融合 kernel 的调用函数，例如（`SiluAndMul`，静态 per-tensor FP8）对应 `_C.silu_and_mul_quant`；`_FUSED_ACT_QUANT_SUPPORT` 给出可选的输入检查，例如要求输入是连续的 bf16；
3. [查到就调融合 kernel](#mf-fused)，返回一个 `QuantizedActivation`：量化后的数据、scale、原来的数据类型和形状、量化键。`down_proj` 的 kernel 认得这个类型，直接拿去做矩阵乘，不再量化一遍；
4. [查不到就照常调激活](#mf-plain)，线性层自己量化。所以模型代码可以无条件这样写，没量化的 Llama 3 8B 走的就是这一支。

哪些线性层 kernel 会登记量化键，在 v0.35.0 里是少数：`scaled_mm` 的 PyTorch 和 FlashInfer 两个 kernel 登记静态 per-tensor FP8，AITER 的两个 kernel 登记动态 per-token FP8，NVFP4 的 PyTorch kernel 登记 NVFP4（各自的 `input_quant_key` 方法）；其余 kernel 仍然自己量化输入。

`vllm/model_executor/layers/fusion/` 这个目录是 v0.35.0 里这类手写融合的落点，一共 5 个文件：

| 文件 | 内容 |
|---|---|
| `fused_act_quant.py` | `maybe_fused_act_quant` 和那两张表 |
| `quant_activation.py` | `QuantizedActivation`，以及线性层登记、查询、校验量化键的三个函数 |
| `act_nvfp4_quant.py` | 激活 + NVFP4 量化的 Triton kernel |
| `relu2_fp8_quant.py` | ReLU² + 静态 FP8 量化 |
| `mm_input_norm.py` | 多模态输入的归一化，合成一次按通道的仿射变换 |

Table: vllm/model_executor/layers/fusion/ 下的文件（v0.35.0）

`fused_act_quant.py` 的文件说明把它叫作 `ActivationQuantFusionPass` 的手写对应物：这里融合了，激活和量化在图里就已经是一个调用，编译器的 pass 不会再去融同一处。

这不是一处孤立的写法。vLLM 在 [RFC #42770](https://github.com/vllm-project/vllm/issues/42770)（2026-05-15 提出）里调整了模型的开发方式，和本文有关的是两条：

1. **不再要求整图 `torch.compile`**，融合直接写在模型代码里（RFC 的说法是「fusion should be expressed directly in model code」）。RFC 同时说明，局部相邻算子的融合有收益时仍会用 `torch.compile`；
2. **模型代码按硬件厂商分开**，每家按自己手里的 kernel 设计融合，目录形如 `models/<模型>/<厂商>/model.py`。

v0.35.0 里能看到的落地：`vllm/models/` 下有 20 个模型目录和一个 `common`，其中 19 个有 `nvidia/` 子目录，15 个有 `amd/`；`deepseek_v4` 有 `nvidia`、`amd`、`cpu`、`xpu`、`common` 五个。老的模型定义仍在 `vllm/model_executor/models/`，其中 128 个文件带 `@support_torch_compile`，Llama 是其中之一；默认档位也仍是 O2。所以 v0.35.0 是两种做法并存的状态。

两种做法各有代价：

| 对比项 | 融合交给编译器 | 融合写进模型代码 |
|---|---|---|
| 模型代码 | 只写原语和单个层，一份代码各种硬件共用 | 调用点写明融合算子；按 RFC 的方向，每家硬件一份模型代码 |
| 融合是否发生由谁保证 | Inductor 的调度，或模式能否匹配上；模型代码稍有变化，模式可能不再匹配 | 调用点自己：查表查到就融合，和图的形状无关 |
| 新增一种组合要交什么 | Inductor：什么都不用交<br/>融合 pass：一个 kernel 加一个模式 | 一个 kernel，加表里的一行或模型代码里的一处调用 |
| 不开编译时 | 没有融合 | 照样融合 |
| 启动时间 | 要等整图编译 | 不依赖整图编译 |
| 主要代价 | 要维护一批 pass；受编译器能力限制；启动慢 | 每个模型、每种硬件各写一份；融合点分散在模型代码里 |

Table: 融合交给编译器与写进模型代码的对比

**说明**：

- RFC 给出的理由有三条：靠编译器 pass 和抽象层做融合、选 kernel，让代码变得不透明、难优化；一份模型定义在每种硬件上都跑好并不现实，不同硬件适合的融合方式不同；整图编译拖慢启动，也带来编译器固有的限制；
- 代价是第四章第 3 节的「每种组合一个 kernel」变成「每个模型、每种硬件一份模型代码加若干 kernel」。RFC 自己列的目录结构就是按模型、按厂商分的；
- 这是 vLLM 当前的方向性取舍，不改变本章前三节的账：一段带宽受限的计算，要省的仍然是中间结果的那次写回和读出。变的是由谁来保证这次融合发生：以前是编译器，现在越来越多由模型代码直接写明。对写算子的人，结论是**融合 kernel 仍然要写，接进去的位置从「注册一个模式」变成「在模型代码里调用」**。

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

## 六、PyTorch 算子的注册与交付

前面几章的实现要让模型代码调到，在 v0.35.0 里要过三层：先把 C++ / CUDA 写的 kernel 注册成 PyTorch 算子（本章），再用 vLLM 的 `CustomOp` 把它按平台接进模型层（第七章第 1 到 3 节）；RMSNorm 在 `CustomOp` 下面还经过已弃用的 vLLM IR（第七章第 4、5 节）。

**第一层不是每个 kernel 都要过**。注册成 PyTorch 算子只在两种情况下需要：kernel 是 C++ / CUDA 写的，Python 调不到；或者要让它带着 schema 出现在 `torch.compile` 的图里。Triton 写的 kernel 本身是 Python 对象，外部库有自己的 Python 包，都可以直接调（[《算子的实现路线》](/operator-implementation-routes.html#五手写的-kernel-怎样让-python-调到)）。`vllm_c` 的 `rms_norm` 是 CUDA C++ 写的，属于第一种：把第二章第 1 节的循环写成一个 CUDA kernel，登记成一个 PyTorch 算子，模型里像调用 `torch.add` 一样调用它。vLLM 的 `torch.ops._C.rms_norm` 就是这样一个算子。本章用它把一个 PyTorch 算子的组成走一遍：这些都是 PyTorch 定的规矩，与用它的是哪个推理引擎无关。五个组成部分里的测试和别的测试一起放在第八章。

### 1. 一个 PyTorch 算子由哪几部分组成

| 部分 | 回答的问题 | `_C::rms_norm` 里是什么 | 写在哪 |
|---|---|---|---|
| schema | 参数和返回值是什么，哪些参数会被改写 | `rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) -> ()` | `csrc/torch_bindings.cpp` |
| 各 DispatchKey 上的实现 | 张量在某种设备上时，调用哪个函数 | `CUDA` 键上的 C++ 函数 `rms_norm`，由它启动 CUDA kernel | `csrc/layernorm_kernels.cu`<br/>`csrc/torch_bindings.cpp` |
| Fake 实现 | 编译时不算数值，输出是什么形状和类型 | 没有单独写：它只改写参数、没有返回值，PyTorch 自动生成 | — |
| 测试 | 怎样证明它算对了、登记得对 | 与 PyTorch 原语写的版本比对<br/>`opcheck` | `tests/kernels/core/test_layernorm.py` |
| 交付 | 编好的代码怎样到达用户的机器 | `_C_stable_libtorch` 扩展，打进 wheel | `CMakeLists.txt` |

表：一个 PyTorch 算子的五个部分（以 vLLM v0.35.0 的 _C::rms_norm 为例）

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

- Python 这一侧找不到 `_C.rms_norm` 的定义，它是 `.so` 被加载时登记进 Dispatcher 的（本章第 6 节）；
- Dispatcher 和 kernel 之间隔着一个普通的 C++ 函数：它检查输入的步长，按形状算出启动参数，再启动 kernel。kernel 里面怎样把一行分给线程，在[第四章第 1 节](#1-vllm_c-的-cuda-kernel一行交给一个线程块)。

### 2. schema：调用者分配输出

![_C::rms_norm 的 schema 逐段含义](/img/in-post/stateless-operators-rmsnorm-activation-and-rope-schema-parts.svg)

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

`Tensor! result` 加 `-> ()` 是手写 kernel 常见的写法，图的左边：**调用者先分配好 `result`，kernel 把结果写进去**。好处是调用者能决定输出放在哪：可以复用一块已有的内存，也可以让它落在 [CUDA Graph](# "tip: CUDA 的一种执行方式：先把一串 kernel 启动连同它们读写的显存地址录下来，之后整串一次重放，省掉逐个启动的 CPU 开销。代价是重放时地址不能变，输入输出都要放在录制时的那几块显存里。vLLM 的 decode 默认用它。") 录制时固定下来的地址上。图的右边是**函数式**的写法：算子自己分配输出并返回，不改任何输入，schema 写成 `(Tensor input, Tensor? weight, float epsilon) -> Tensor`。函数式的好处是编译器看得懂：输入不会被改，输出是新的，节点之间只有数据依赖。第七章第 4 节的 `ir.ops.rms_norm` 用的就是函数式写法。

### 3. Dispatcher 与 DispatchKey：按设备挂实现

**Dispatcher** 是 PyTorch 里负责「一个算子调用该交给哪个函数」的部件。它维护一张大表：**每个 PyTorch 算子占一行**（`torch.add`、`torch.ops._C.rms_norm` 都是 PyTorch 算子），**每一列是一个 DispatchKey**，**每个格子里最多放一个函数**。DispatchKey 是 PyTorch 定义的一组名字（枚举值，见 `c10/core/DispatchKey.h`），一个名字描述「张量是什么样的」：在 CPU 上、在 CUDA 上、需不需要记录求导信息……

表里的两行（只画几列）：

| 算子（行）＼ DispatchKey（列） | `CPU` | `CUDA` | `XPU` | `AutogradCUDA` |
|---|---|---|---|---|
| `aten::add.Tensor`（`torch.add`） | CPU 上的加法 kernel | CUDA 上的加法 kernel | XPU 上的加法 kernel | 记下反向要用的信息，再转给 `CUDA` 那一格 |
| `_C::rms_norm`（本章的算子） | 空 | C++ 函数 `rms_norm` | 空 | 空 |

表：Dispatcher 表的样子：一行一个算子，一列一个 DispatchKey，格子里放函数（节选）

**说明**：

- **一次调用 = 查一格**：调用 `torch.ops._C.rms_norm(out, x, weight, eps)` 时，Dispatcher 先看传进来的张量身上带着哪些键（`x` 在 CUDA 上，就带 `CUDA`），再到这个算子那一行、对应那一列取出函数来执行。CPU 张量调 `_C::rms_norm`，那一格是空的，直接报错；
- **格子由谁填**：每一格都是某段代码「注册」进去的。第 4 节会看到 `_C::rms_norm` 的 CUDA 格是怎么填的；
- **空格**：没注册的格子就是空的。求导那一列空着，对推理没有影响：vLLM 的 `execute_model` 带着 `@torch.inference_mode()` 装饰器，前向里产生的张量都不带求导相关的键，Dispatcher 直接落到后端那一格。

列（DispatchKey）分两类，另有一类只在注册时出现：

- **后端键**：`CPU`、`CUDA`、`XPU`、`Meta`（只推形状、不算数值）等，格里是真正干活的函数，通常就是启动 kernel；
- **功能键**：`AutogradCUDA` 等，格里的函数不算结果，只做一件附加的事（比如记录反向要用的信息），做完把调用转给下一个键；
- **别名键**：`CompositeExplicitAutograd`、`CompositeImplicitAutograd`。它们在表里没有自己的列，是注册时的简写：往别名键上注册一个函数，PyTorch 把它填进一组列里还空着的格子。`_C::rms_norm` 没有用它，所以 CPU 那一格是空的。

本文用到的是下面两个性质：

- **按身份选，不按策略选**：键描述的是「这是什么张量」，不描述「这次用哪个 kernel 更快」。同一个 CUDA 张量，一个算子在 CUDA 键上只有一个实现；
- **后注册的覆盖先注册的**：一个键上只能挂一个实现，没有「排第几」。

键的优先级顺序、功能键怎样把调用转给下一个键、别名键展开到哪些列，在[《PyTorch 深度实践（06）：Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)的[「按优先级选 Key，查表」](/pytorch-dispatcher-and-operator-system.html#3-按优先级选-key查表)、[「功能 Key 与再次分发」](/pytorch-dispatcher-and-operator-system.html#4-功能-key-与再次分发)和[「别名 Key 怎样展开成格子」](/pytorch-dispatcher-and-operator-system.html#5-别名-key-怎样展开成格子)三节。

### 4. 把 kernel 挂到 CUDA 键上

![torch_bindings.cpp 的两个宏块与 Dispatcher 里 _C::rms_norm 的表](/img/in-post/stateless-operators-rmsnorm-activation-and-rope-dispatch-row.svg)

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

- `FRAGMENT` 块[定义 schema](#def)，`IMPL(_C, CUDA, ...)` 块把 C++ 函数[挂到 CUDA 这个 DispatchKey 上](#impl)。两个块都在 `.so` 被加载时执行（本章第 6 节），调用 `torch.ops._C.rms_norm` 时，Dispatcher 按张量所在的设备查的就是图里那张表；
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
> 表：同一块内存上三种视图的步长
>
> `rms_norm` 的 kernel 按行读，要求每行内部紧挨着（最后一维步长为 1），行与行之间的距离从 `input.stride(-2)` 取，所以第二种可以直接算，第三种要先复制成连续的。详见[《PyTorch 深度实践（02）：Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html#1-什么是-stride)和同篇[「什么是 contiguous」](/pytorch-tensor-and-memory-layout.html#1-什么是-contiguous)一节。

### 5. Fake 实现：编译时只推形状

`torch.compile` 追踪模型时，张量都是 Fake 张量（FakeTensor）：只有形状、数据类型、设备和步长，没有数据。遇到一个算子，追踪器不能真的启动 kernel，要调用这个算子的 **Fake 实现**，拿到一个同样是 Fake 的输出，再继续往下追。

| | 运行时的真张量 | 编译期的 FakeTensor |
|---|---|---|
| 形状、数据类型、设备、步长 | 有 | 有，与真张量相同 |
| 数据 | HBM 上 32 KiB | 没有 |
| 遇到 `_C::rms_norm` 时 | 启动 CUDA kernel，写入 `result` | 不运行 kernel，直接返回 `None`；`result` 的元数据已经给定 |

表：真张量与 FakeTensor 遇到同一个算子时的区别（[4, 4096] bf16 的 x）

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

- **左边**：用同样的 `Tensor! result`、`-> ()` 签名注册一个写入 RMSNorm 输出的 CPU 实现，不注册 Fake。`FakeTensorMode` 下调用返回 `None`，`torch.compile(backend="aot_eager", fullgraph=True, dynamic=True)` 的结果和参考实现一致，`opcheck` 的四项（第八章第 1 节）都返回 `SUCCESS`；
- **右边**：把它改成返回张量、仍只注册 CPU 实现，Fake 调用和 `test_faketensor` 都报 `UnsupportedOperatorException`。用能处理 Fake 张量的 PyTorch 原语写成复合实现，则可以借用那些原语的 Fake 支持，不必单独登记。

### 6. 交付：`.so`、wheel 与 stable ABI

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

## 七、接进 vLLM：`CustomOp` 与分发

第六章做出的 `torch.ops._C.rms_norm` 是一个 PyTorch 算子，模型代码还调不到它。本章讲 vLLM 怎样把它接进模型层：`CustomOp` 在构造层时按配置和平台给每个层选一个方法（第 1 到 3 节）；RMSNorm 的方法下面还经过已弃用的 vLLM IR，由它在几个实现里选一个（第 4 节）；最后看一次调用怎样依次穿过 `CustomOp`、IR、PyTorch Dispatcher 三层（第 5 节）。和第六章不同，这一层是 vLLM 自己的做法，SGLang 的同类做法见第 2 节末尾。

### 1. 为什么要有 `CustomOp`

到这里，`_C::rms_norm` 在 H100 上已经能用了。但 vLLM 的模型代码并不直接调用 PyTorch 算子：`llama.py` 里写的是 `self.input_layernorm(hidden_states)`，`input_layernorm` 是一个 `RMSNorm` 层，`RMSNorm` 是 `CustomOp` 的子类。`CustomOp` 是 vLLM 放在模型层和 PyTorch 算子之间的一层，按平台分方法；SGLang 的 `BaseFusedOp` 是同类做法。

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
- **② 构造时先查替换、再选方法**：`__new__` 先查 `op_registry_oot`，看{% include tip.html text="外部平台（OOT）" tip="Out-of-Tree：不在 vLLM 主仓库里、以独立 Python 包发布的硬件适配，例如昇腾的 vllm-ascend。它可以用 CustomOp.register_oot 把某个层整类换成自己的实现；平台判断里的 is_out_of_tree 和 forward_oot 也是给它用的。" url="/hardware-shapes-platform-and-plugins.html#六硬件插件实现放在主仓库之外" %}有没有把这个类整个换掉。H100 上没有外部平台，构造的就是 `SiluAndMul` 本身。之后选方法：选择发生在 `CustomOp.__init__` 里，一个层实例只选一次。先问配置：`custom_ops` 以 `all` 或 `none` 打底，再用 `+silu_and_mul`、`-silu_and_mul` 单独打开或关掉某一个。不开编译时默认是 `all`，开编译（Inductor）时默认是 `none`，原因是关掉的算子走 `forward_native`，交给 Inductor 去融合。vLLM 默认开编译（见下面的提示），所以默认配置下选中的是 `forward_native`。启用了再按平台走一串 `if/elif`；
- **③ 调用时不再选**：`forward` 只有一行，直接调构造时存下的方法；
- 选中 `forward_cuda` 之后，真正干活的是第六章那种 PyTorch 算子：`SiluAndMul.forward_cuda` 分配好输出，调 `torch.ops._C.silu_and_mul`，再经过 PyTorch 的 Dispatcher 落到 CUDA 那一格；
- **另一套 `CustomOp`**：`vllm/model_executor/hw_agnostic/` 下有一个同名的 `CustomOp` 基类和它的两个子类（`RMSNorm`、`SiluAndMul`），带自己的一张 `op_registry_oot`。环境变量 `VLLM_USE_HW_AGNOSTIC=1` 打开时，[Transformers 建模后端](# "tip: vLLM 加载模型的一条路径：不用 vLLM 自己重写的模型文件，直接复用 Hugging Face Transformers 里的模型定义。")从这里取层；`llama.py` 这类 vLLM 自己实现的模型不受影响，用的仍是 `vllm/model_executor/layers/` 下的类。外部平台想两条路径都换掉，按 `docs/design/custom_op.md` 的写法，先用 `hw_agnostic.resolve(...)` 取到类，再调这个类的 `register_oot`。

> [!NOTE] 背景：vLLM 默认开编译
> vLLM v0.35.0 的优化级别默认是 O2（`VllmConfig.optimization_level`）：模型用 `torch.compile` 编译（编译模式 `VLLM_COMPILE`，后端 Inductor），还录 CUDA Graph。部署者加 `--enforce-eager` 或 `-O0` 才不编译：编译模式变成 `NONE`，也不录 CUDA Graph。本文说「开编译」就是这个默认配置，「不开编译」指加了 `--enforce-eager` 的配置。
>
> `custom_ops` 写在编译配置里，例如 `--compilation-config '{"custom_ops": ["none", "+rms_norm"]}'` 只打开 RMSNorm 的平台实现。开不开编译时各项默认值怎样翻转、开编译时融合由谁来做、O0 到 O3 各打开什么、`--enforce-eager` 与 `-O0` 差在哪，见[《大模型推理系统揭秘（07）：GPU 执行：如何让每个 Token 算得更快？》](/gpu-execution-kernels-and-graphs.html#4-编译期融合开编译时由-pass-在图上换成融合-kernel)的「编译期融合」一节；算子这一层另有两个随它翻转的默认值（优先级表、torch wrap），见本章第 4、5 节，各开关的默认值汇总在[《算子的实现路线》](/operator-implementation-routes.html#6-vllm-里由什么开关选到哪种实现)的表里。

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

表：H100 上 SiluAndMul 在三种配置下选中的方法（vLLM v0.35.0）

**SGLang 的同类做法**：SGLang v1.0.0 的 `RMSNorm` 继承 `BaseFusedOp`，也是按平台分方法，外层多了几样：环境变量 `SGLANG_FORCE_FUSED_OP_BACKEND` 可以全模型强制走某个后端（比如 `native`，用来排查数值），可以按 `priority` 挑后端，`enable_fused_op_trace` 能记下每次调用走了哪条路径。`RMSNorm` 在 CUDA 上仍落到 `forward_cuda`，方法体里用 `if` 在 `sgl_kernel` 的 `rmsnorm`、`fused_add_rmsnorm`、运行时编译的同名 kernel（只为 Blackwell 调过，别的卡不走）、批不变 kernel 和 `forward_native` 之间挑，外层看不到这一层的选择。ROCm 上没开 AITER 时，它从 `vllm._custom_ops` 导入 `rms_norm`，调的就是 vLLM 的 `torch.ops._C.rms_norm`，没装 vLLM 才退到 `forward_native`：PyTorch 算子这一层确实与引擎无关。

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
- 第二个参数 `residual` 是可选的：Llama 解码层里，除了第一层的第一次归一化，每次归一化之前都要先加残差，模型代码写成 `self.input_layernorm(hidden_states, residual)` 和 `self.post_attention_layernorm(hidden_states, residual)`，把「加残差」和归一化合成一次调用。本文只跟不带 `residual` 的调用。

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

1. **同一个平台上的多个实现**。H100 上能算 RMSNorm 的有两个：`_C::rms_norm` 这个手写 kernel，和第三章那七行 PyTorch 原语；Blackwell 上还有外部插件 Oink 的 kernel，AMD 的 GPU 上还有 AITER 库的 kernel（第四章第 4 节）。`CustomOp` 一个平台只有一个方法，同一平台上想在几个实现之间选（比如 `_C::rms_norm` 要求 `weight` 和输入是同一种数据类型，不一致时要退回原语），要么在方法体里写 `if`，要么再加一层。`forward_cuda` 里的批不变分支是前一种写法；v0.35.0 的 RMSNorm 在几个 kernel 之间选，用的是后一种，见下一节。PyTorch 的 Dispatcher 在这里同样帮不上：第六章第 3 节说过，一个键上只挂一个实现，这几个实现处理的都是 GPU 上的张量，只能往 `CUDA` 这一格放；
2. **编译器要什么**。`custom_ops` 打开，编译出的图里是一个看不进去的 kernel 调用；关掉，图里是一串原语，没有一个代表整个算子的节点。编译器对一个算子的这两个要求，以及 vLLM 怎样同时满足，见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#四编译器要什么)的「与编译器的接口」一章；
3. **「对」的定义**。`forward_native` 是现成的基准，但允许差多少没有和算子写在一起，由测试给（第八章）。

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
    I2 --> K["<b>第六章做的 PyTorch 算子</b><br/>• Dispatcher 按设备找到 CUDA kernel"]
```

**说明**：

1. **语义和实现分开**。`vllm/ir/ops/layernorm.py` 里有一个只用 PyTorch 原语写的 `rms_norm` 函数（转成 float32、平方、求均值、乘 `rsqrt`、乘权重、转回原类型）。它既是能跑的实现（名字叫 `native`），也是「这个算子应该算出什么」的定义，别的实现都拿它当基准；
2. **各家实现登记在算子名下**。`vllm/kernels/vllm_c.py` 用 `@ir.ops.rms_norm.register_impl("vllm_c", …)` 登记一个实现，函数体里调的就是第六章做的 `torch.ops._C.rms_norm`。登记时声明自己在哪些平台可用、能处理哪些参数；
3. **一张优先级表决定用哪个**。每个平台给一份有序的名单，调用时从前往后取第一个能用的。CUDA 上不开编译时是 `["vllm_c", "native"]`，开编译时只有 `["native"]`（`vllm/platforms/cuda.py` 的 `get_default_ir_op_priority`）。开编译时用参考实现的原因在[第五章](#五什么时候选哪种实现)。

所以在 v0.35.0 里，RMSNorm 的一次调用实际经过三层：`CustomOp` 选方法，IR 选实现，PyTorch Dispatcher 选设备上的 kernel。

> [!WARNING] vLLM IR 已弃用
> 上游在 [PR #63371](https://github.com/vllm-project/vllm/pull/63371) 把 vLLM IR 标为弃用，`docs/design/vllm_ir.md` 顶部写明「Do not port new ops to vLLM IR」。该 PR 列出的后续步骤是把 IR 里的算子迁回 `CustomOp` 分发，再删除 `vllm/ir`。v0.35.0 里它还在，`rms_norm`、`fused_add_rms_norm`、RoPE 等五个算子仍然经过它。
>
> 写新算子时不要用这一层：平台的选择写在 `CustomOp` 的 `forward_*` 方法里（本章第 2、3 节）。

IR 的做法里有两条和这层代码无关，后面还会用到：

- **拿一份原语写的参考实现当基准**，别的实现都和它比。第八章的测试就是这么做的，`CustomOp` 的 `forward_native` 本来也是这个角色；
- **实现自己声明能力，选择的一方按顺序取第一个能用的**。低比特线性层的候选表、attention 后端的选择都是这个形状，见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

### 5. 一次调用怎样穿过三层：CustomOp、IR 算子、PyTorch Dispatcher

到这里出现了三种「选」：`CustomOp` 选方法（本章第 2 节），IR 选实现（本章第 4 节），PyTorch 的 Dispatcher 按 DispatchKey 选函数（第六章第 3 节）。它们是一层套一层的关系，一次调用从上往下依次经过。下图用 H100 上 Llama 第一层的 `input_layernorm` 走一遍，输入是第二章的 `[4, 4096]` bf16，`weight` 也是 bf16；左栏不开编译，右栏开编译：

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
- **两栏查的是同一张优先级表**：左栏每次调用时用真张量查，右栏在编译时用 Fake 张量查一次；
- **torch wrap** 是 IR 这一层的一个开关：调用 `ir.ops.rms_norm` 时，要不要套上一个同名的 PyTorch 算子 `torch.ops.vllm_ir.rms_norm`。不开编译时默认关，省掉一次 Dispatcher 分发，左栏里 Dispatcher 只在最后 `_C.rms_norm` 那一站出现一次；开编译时默认开，编译器追踪时才能把这次调用记成图里的一个节点；
- **右栏的节点一直留到 lowering pass**：这个 PyTorch 算子的实现注册在别名键 `CompositeExplicitAutograd` 上，AOTAutograd 只把 `CompositeImplicitAutograd` 的实现拆成原语，所以不拆它。`VllmIRLoweringPass` 是 vLLM 插在 AOTAutograd 之后、Inductor 生成代码之前的一个 pass，lowering 指把高层的节点换成更底层的实现：它拿节点上记录的 Fake 张量按优先级表选出实现，换掉这个节点。选中默认表里的 `native`，换上的是参考实现的原语，Inductor 能把它们和前后的运算融在一起；部署者把表改成 `vllm_c, native` 时，换上的是 `torch.empty` 加一个 `_C.rms_norm` 调用，融合在这里断开。替换前后的图见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#2-换成选中的实现)；
- **`weight` 换成 fp32 时**（输入仍是 bf16）：左栏在选实现那一站，`vllm_c` 声明不接这组参数（它要求 `weight` 与输入是同一种数据类型），轮到表里的下一个 `native`，于是不再调 `_C.rms_norm`，而是逐个执行参考实现里的原语，每个原语各自经过 Dispatcher 的 CUDA 格。

v0.35.0 里 RMSNorm 仍然是「`CustomOp` + IR」两层：`RMSNorm` 是 `CustomOp` 的子类，保管 `weight`、`eps` 这些属于这一层的状态；选哪个实现交给 `forward_native` 里的 `ir.ops.rms_norm`。上游的方向是去掉 IR 这一层，由平台直接选 kernel：`vllm/config/kernel.py` 里优先级表配置项的文档写的是「Kernels will be selected by the platform, as for other custom ops」。`CustomOp` 和 `PluggableLayer`（`custom_op.py` 里的另一个基类：外部平台可以把整个类换掉，但不按平台分 `forward_*` 方法）的分工，见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#1-四个选择点)的「CustomOp、IR 算子与 PluggableLayer 的分工」一节；左栏每一站的源码在同篇的[「同一行代码的两条路径」](/operator-runtime-and-troubleshooting.html#2-同一行代码的两条路径)一节。

## 八、测试与验收

> **一个新实现用什么证据证明它没算错？[^q3]**

第二章第 4 节定了「算对」的办法：指定原语写的那一份当基准，其他实现按数据类型的容忍度和它比。这个办法不挑哪一层代码：`CustomOp` 的 `forward_native`、IR 的参考实现，担的都是基准这个角色。

v0.35.0 里 RMSNorm 的测试在两个文件。`tests/kernels/core/test_layernorm.py` 查第七章的模型层有没有接错，并对第六章的 `_C::rms_norm` 跑 `opcheck`，查登记是否合规（第 1 节）；`tests/kernels/ir/test_layernorm.py` 对登记在 `rms_norm` 名下的每个实现逐个和参考实现比（第 2 节），另查参考实现自己的性质，并经过选择再跑一次 `opcheck`（第 3 节）。第 4 节把各项检查挡住的错放在一起看。

### 1. 模型层的比对与 `_C::rms_norm` 的 `opcheck`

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

1. **数值**：同一组输入，经模型层的 `RMSNorm` 调用（`layer(x)`）的结果，和它的 `forward_native` 比。判定方法是第二章第 4 节的 atol、rtol，取值都是 1e-2，直接写在这个测试里。v0.35.0 里 `forward_cuda` 在非批不变模式下转调 `forward_native`，这个测试又没有设置第七章第 4 节讲的优先级表，所以两边最后跑的都是原语版本：这一项查的是模型层的转调没有接错。手写 kernel `_C::rms_norm` 自己的数值比对在 `tests/kernels/ir/test_layernorm.py`，见本章第 2 节；
2. **登记**：对 `torch.ops._C.rms_norm` 跑 `torch.library.opcheck`，四项检查全开。

`opcheck` 不拿输出和 RMSNorm 的数学参考实现对比；它检查登记是否合规，并比较同一算子在 eager 和编译下的结果。四项各查一样：

| 检查项 | 检查什么 | 挡住的错 |
|---|---|---|
| `test_schema` | 实际改写、输入输出是否共享存储，与 schema 的声明是否一致 | 改写了 `input` 却没标 `!`，编译器会把节点重排错 |
| `test_autograd_registration` | 对需要梯度的输入，求导规则是否正确登记；不验证梯度的数值 | 要支持训练却没登记求导规则 |
| `test_faketensor` | Fake 实现推出的元数据与真实输出是否一致 | 编译时推出的形状和运行时的对不上 |
| `test_aot_dispatch_dynamic` | 用动态形状走编译路径，并比较 eager 与编译的输出和适用时的梯度 | 追踪失败，或编译后行为与 eager 不一致 |

表：torch.library.opcheck 的四项检查（PyTorch v2.14.0）

### 2. 每个实现和参考实现做的四项比对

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

### 3. 参考实现自己的用例与 `opcheck`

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

图的右边 `test_torch_opcheck` 是另一个独立的用例：对 `vllm_c`、`aiter`、`native` 三个实现（平台不支持的跳过）各把优先级表设成「这个实现在前、`native` 在后」，经过选择对 `torch.ops.vllm_ir.rms_norm` 跑第 1 节的 `torch.library.opcheck`。这三个名字是写在测试里的，新实现要自己加进去。这一项保护的是与编译器的接口：Fake 实现推出的形状和真实输出对不上，编译后的图就会出错。

### 4. 三类检查各挡一种错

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

这三类与中间有没有 IR 这一层无关。只用 `CustomOp` 的算子，数值比对和 `opcheck` 两类同样要有，第 1 节的 `test_rms_norm` 做的就是这两类；中间一类查的是选择，模型层和 kernel 之间有几层选择，就各查一次。

在装了 vLLM 开发环境的 GPU 机器上，这个文件的全部用例用一条命令运行：

```bash title="运行 rms_norm 与 fused_add_rms_norm 的测试"
pytest tests/kernels/ir/test_layernorm.py
```

## 九、同一类的其他算子：激活与 RoPE

什么都不绑的小算子不止 RMSNorm。Llama 3 8B 的一层里还有 RoPE 和 `SiluAndMul`，别的模型换成别的激活。它们在 v0.35.0 里都是 `CustomOp` 的子类：激活在 `vllm/model_executor/layers/activation.py`，RoPE 在 `vllm/model_executor/layers/rotary_embedding/`。

| 算子 | 算什么 | `CustomOp` 类（注册名） | 有哪些实现 | 和 RMSNorm 的做法差在哪 |
|---|---|---|---|---|
| SwiGLU 的激活 | `silu(x[:d]) * x[d:]`，`d` 是输入最后一维的一半，输出宽度减半 | `SiluAndMul`（`silu_and_mul`） | 原语：`forward_native`<br/>手写：`_C.silu_and_mul`，在 `csrc/activation_kernels.cu`<br/>融合：`_C.silu_and_mul_quant` 等「激活 + 量化」的 kernel | 纯逐元素，没有规约，线程之间不用交换数据<br/>不经过 vLLM IR：`forward_cuda` 直接调手写 kernel<br/>融合写在模型代码里：`maybe_fused_act_quant`（第五章第 4 节） |
| GeGLU 的激活 | `gelu(x[:d]) * x[d:]` | `GeluAndMul`（`gelu_and_mul`） | 原语：`forward_native`<br/>手写：`_C.gelu_and_mul`、`_C.gelu_tanh_and_mul` | 同上<br/>GELU 有精确和 tanh 近似两种算法，构造时按 `approximate` 定下用哪个 kernel |
| 带截断的 SwiGLU | `silu(x[:d])` 截到不超过 `limit`，`x[d:]` 截到 ±`limit`，再相乘 | `SwigluStepAndMul`（`swiglustep_and_mul`） | 原语：`forward_native`<br/>手写：Triton kernel `_swiglustep_and_mul_kernel`，和类在同一个文件 | 手写 kernel 是 Triton 写的，`forward_cuda` 直接调，不注册成 PyTorch 算子 |
| Gemma 3n 的稀疏激活 | 每行算 gate 的均值和标准差，定一个门槛；gate 减去门槛、负的置 0，再 `gelu(gate) * up` | `GeluAndMulSparse`（`gelu_and_mul_sparse`） | 原语：`vllm/ir/ops/activation.py`<br/>手写：Triton kernel，在 `vllm/kernels/triton/activation.py` | 有按行的规约，和 RMSNorm 一样一行交给一个线程块<br/>经过 vLLM IR<br/>CUDA 上优先级表是 `["triton", "native"]`，开不开编译都一样 |
| RoPE | 按 token 的位置，把 query、key 每两维一组旋转一个角度 | `RotaryEmbeddingBase` 和它的子类 `RotaryEmbedding`（`rotary_embedding`） | 原语：`vllm/ir/ops/rotary_embedding.py`<br/>手写：`_C.rotary_embedding`，在 `csrc/pos_encoding_kernels.cu`<br/>外部库：AITER 的 Triton kernel<br/>融合：和 q/k 归一化、写 KV cache 做在一起的 kernel，由 `QKNormRoPEFusionPass`、`RopeKVCacheFusionPass` 换进图 | 多两个输入：位置，和一张构造时算好的 cos/sin 表<br/>原地改写 query 和 key，输出是两个张量<br/>经过 vLLM IR；打开 RoPE 的 `CustomOp` 或任何一个 RoPE 融合 pass 时，优先级表把 `vllm_c` 排到最前 |

表：同一类的其他算子：激活与 RoPE 在 vLLM v0.35.0 里的类与实现

**说明**：

- RoPE 的 cos/sin 表不算「绑状态」：它由 `rotary_dim`、`max_position_embeddings`、`base` 这几个配置在构造时算出来（`_compute_cos_sin_cache`），不进 checkpoint，每一步只读；
- 五个算子里只有 `GeluAndMulSparse` 和 RoPE 经过 vLLM IR（`vllm/ir/ops/` 下只有归一化、这个激活和 RoPE 三个文件）。其余激活走的就是 `CustomOp` 的本来用法：`forward_native` 写原语，`forward_cuda` 调手写 kernel。vLLM IR 弃用之后，新算子都这样写。

换一个同类的算子，RMSNorm 的六块里要改的地方：

| 六块 | RMSNorm | 换成 `SiluAndMul` 时 |
|---|---|---|
| 算什么 | 第二章的公式；「算对」是和基准的差不超过 atol + rtol × 基准值 | 公式换掉；「算对」的定义不变，基准仍是原语写的那一份 |
| 最小实现 | 第三章的七行 | `F.silu(x[..., :d]) * x[..., d:]` 一行 |
| 现有实现 | 一行一个线程块，块内规约 | 没有规约，每个线程各算各的元素；kernel 更简单 |
| 什么时候选哪种 | 开编译用原语交给 Inductor，不开编译用手写 kernel | 同一笔账：`custom_ops` 开编译时默认 `none`，不开时默认 `all`（第七章第 2 节的表） |
| 接进引擎 | schema、挂到 CUDA 键、`CustomOp` 的 `forward_*`，再加一层 vLLM IR | `csrc/torch_bindings.cpp` 里多一条 `silu_and_mul(Tensor! result, Tensor input) -> ()` 和一行 `ops.impl`；`CustomOp` 子类写 `forward_native` 和 `forward_cuda`；没有 IR 这一层 |
| 测试与验收 | 每个实现和参考实现比，加 `opcheck` | `tests/kernels/core/test_activation.py` 的 `test_act_and_mul`：`layer(x)` 和 `layer.forward_native(x)` 比，再对 `_C` 算子跑 `opcheck` |

表：从 RMSNorm 换成 SiluAndMul，六块各改什么

RoPE 的对应测试在 `tests/kernels/core/test_pos_encoding.py`（和 `forward_native` 比）和 `tests/kernels/core/test_rotary_embedding.py`（`opcheck`）。

## 十、别的算子多交什么

RMSNorm 交的这六样（契约、实现、选择、与编译器的接口、测试、交付）是每个算子都要交的：契约是第二章的公式和容忍度，实现是第三章的参考实现和第四章的 kernel，选择是第七章 `CustomOp` 的 `forward_*` 方法，与编译器的接口是第六章的 schema 和 Fake 实现，测试在第八章，交付是第六章的 `.so` 和 wheel。别的算子因为绑了别的东西，要在这上面多交几样：

| 算子 | 绑什么 | 在 RMSNorm 的基础上多交的 | 哪一篇讲 |
|---|---|---|---|
| 低比特线性层 | 权重的内存布局 | 读懂权重格式<br/>加载后把权重重排成 kernel 要的布局<br/>声明能处理哪些格式和位宽 | [《低比特线性层》](/low-bit-linear-layer-operators.html) |
| attention 后端 | 跨步存在的 KV cache | 对 KV cache 的布局和块大小提的要求<br/>每步的写入和读取<br/>把公共元数据加工成 kernel 要的每步元数据<br/>CUDA Graph 能支持到哪一级 | [《attention 后端与 KV cache》](/attention-backends-and-kv-cache-operators.html) |
| MoE 层 | 专家权重布局、跨卡通信、本步 token 数 | 路由、分发、专家计算、合并各段的接口<br/>各段怎样拼装<br/>按 GPU 型号调好的分块参数 | [《MoE 层（上）：算什么、怎样分段、现有实现》](/moe-layer-operators-computation-and-implementations.html) |
| all-reduce、采样 | 本步的消息大小、请求参数 | 每个实现一个「这个输入我接不接」的判断，调用时逐个问 | [《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html) |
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
| 与编译器的接口 | Meta / Fake 实现<br/>[decomposition 表](# "tip: 算子到分解函数的对照表：编译时把一个算子换成用更基础的算子写成的版本。")<br/>core ATen 算子集 | Fake 实现<br/>`VllmIRLoweringPass`<br/>编译缓存键 |
| 测试 | [OpInfo](# "tip: PyTorch 测试用的算子描述库：每个算子一条记录，带样例输入的生成函数、支持的数据类型等，各类测试按它自动生成用例。") 测试数据库<br/>`torch.library.opcheck`、[`gradcheck`](# "tip: 用有限差分数值地验证求导规则算出的梯度对不对。") | `vllm/ir/tolerances.py` 的容忍度表<br/>`tests/kernels/` |
| 交付 | 按 CUDA 版本分别构建的 wheel<br/>`torch/csrc/stable/` 的 stable ABI | `_C_stable_libtorch` 扩展 |

表：六样东西在 PyTorch 与 vLLM 里的对应物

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

表：缺少某个组成部分时的典型样子与后果

成熟的框架里也能找到这些痕迹，而且框架自己通常知道：`CustomOp.maybe_compile` 的注释提醒，不透明算子内部即使编译了 `forward_native`，也得不到跨算子的融合，所以不透明的算子应该尽量拆开。

这一篇的三种算子都靠融合省字节：它们本身算得很少，快慢取决于中间结果落不落显存，所以开编译时交给编译器最合算。从[《低比特线性层》](/low-bit-linear-layer-operators.html)起是绑了持久布局的大算子：耗时由运算量决定，权重或 KV cache 的布局又和 kernel 绑在一起，编译器融不动，主要靠手写和外部库，「用哪个实现」也要在加载或构造时就定下来。

## 十一、本文小结

1. **无状态小算子的两个特点**：不绑权重布局、不绑跨步状态，「用哪个实现」哪个时间点定都行；每个元素只做几次运算，耗时由搬多少字节决定。RMSNorm、激活、RoPE 都属于这一类。
2. **算对的定义**：同一个公式的两种舍入顺序差一格，都对。「算对」定义成每个元素与基准的差不超过 atol + rtol × 基准值；atol 是固定的差，给接近 0 的元素兜底，rtol 是比例，随数值大小变化。bf16 在 1.86 附近允许上下各 3 格。
3. **最小实现就是参考实现**：七行 PyTorch 原语。它是语义、兜底，也是开编译时交给编译器融合的原料。
4. **现有实现**：三条路线都有。原语组合是 `native`，开编译时 Inductor 把它和前后的运算融成一个 kernel；直接手写是 `vllm_c`，一行交给一个线程块，另有把加残差、量化做进同一个 kernel 的融合 kernel，每种组合一个；调外部库是 Oink 和 AITER，vLLM 只写封装和能力声明。
5. **什么时候选哪种**：不开编译时手写 kernel 单点快，`rms_norm` 的 `native` 是 8 个 kernel、每元素 36 字节，`vllm_c` 是 1 个 kernel、4 字节（按主体张量单次读写计），默认名单是 `["vllm_c", "native"]`。开编译时参考实现能被融合，「加残差 + RMSNorm + 静态 FP8 量化」融成一个 kernel 是每元素 7 字节，选 `vllm_c` 又没有融合 kernel 是两个 kernel、11 字节，默认名单是 `["native"]`。块量化 FP8 模型是例外：H100 上自动打开手写的量化 kernel，再用融合 pass 把融合补回来。
6. **融合正在从编译器挪进模型代码**：v0.35.0 的 `LlamaMLP.forward` 用 `maybe_fused_act_quant` 直接调「激活 + 量化」的融合 kernel。融合 kernel 仍然要写，接进去的位置从「注册一个模式」变成「在模型代码里调用」。
7. **接进引擎**：C++ kernel 注册成 PyTorch 算子要交 schema、挂在 DispatchKey 上的实现、Fake 实现、`opcheck`、`.so`；stable ABI 让 `.so` 不随 PyTorch 版本重编。`CustomOp` 是 vLLM 放在模型层和 PyTorch 算子之间、按平台分方法的一层：构造时 `dispatch_forward` 先看 `custom_ops` 启不启用，再按平台选一个 `forward_*` 存起来，之后每次前向直接调它。v0.35.0 的 `RMSNorm` 在 `forward_native` 里还经过已弃用的 vLLM IR；留下来的是两条做法：拿一份原语写的参考实现当基准；实现自己声明能力，选择的一方按顺序取第一个能用的。
8. **测试**：参考实现当基准，每个实现按数据类型的容忍度和它比（bf16 是 atol = 1e-3、rtol = 1.6e-2）。数值比对挡算错，对选择的断言挡转发和能力声明的错，`opcheck` 挡编译期推出的元数据与真实输出不一致。
9. **换一个同类的算子**：公式、原语实现、kernel 换掉；「算对」的定义、开不开编译的那笔账、`CustomOp` 的接法、测试的做法都不变。
10. **别的算子**绑了权重布局、KV cache 或反向，在这些步骤上各多交几样。训练侧的契约最重（求导规则、为反向多返回的 `rstd`），选择最薄；推理引擎的选择最厚。

## 十二、自测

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

4. 不开编译时，`rms_norm` 的参考实现（优先级表里的 `native`）对一个 `[T, 4096]` 的 bf16 输入要启动几个 kernel、每元素读写多少字节？`vllm_c` 呢？

   <details markdown="1"><summary>答案</summary>
   `native`：8 个 kernel（`to(float32)`、`pow`、`mean`、`add`、`rsqrt`、`mul`、`to(bfloat16)`、`mul(weight)`），按每个张量读写一次计，每元素 36 字节。`vllm_c`：1 个 kernel，读 2 写 2，每元素 4 字节。
   </details>

5. `CustomOp` 在什么时候选方法？一次前向里 `forward` 做几次平台判断？

   <details markdown="1"><summary>答案</summary>
   构造时：`CustomOp.__init__` 调 `dispatch_forward`，把选中的方法存进 `self._forward_method`，一个层实例只选一次。前向里 0 次：`forward` 只有一行，直接调 `self._forward_method`。
   </details>

6. H100 上用 vLLM 的默认配置，`SiluAndMul` 选中哪个方法？加 `--enforce-eager` 呢？想在开编译时仍用手写 kernel，怎么配？

   <details markdown="1"><summary>答案</summary>
   默认开编译，`custom_ops` 默认 `none`，选中 `forward_native`，原语交给 Inductor 融合。加 `--enforce-eager` 后 `custom_ops` 默认 `all`，按平台选中 `forward_cuda`，调 `torch.ops._C.silu_and_mul`。开编译时想用手写 kernel：`--compilation-config '{"custom_ops": ["none", "+silu_and_mul"]}'`，编译出的图里它是一个不透明的调用。
   </details>

7. H100 上不开编译，输入是 bf16、`weight` 是 fp32。这一次 RMSNorm 最后由哪个实现算？

   <details markdown="1"><summary>答案</summary>
   `native`，也就是参考实现的那串原语。不开编译时 `rms_norm` 的优先级表是 `vllm_c, native`；`vllm_c` 要求 `weight` 与输入是同一种数据类型，这组参数它不接，轮到下一个 `native`，原语逐个经过 Dispatcher 的 CUDA 格执行。
   </details>

8. 一个新实现在 bf16 上对某个元素算出 1.875，参考实现的输出是 1.859375（1 到 2 之间 bf16 相邻两个数相差 0.0078125）。这个元素能通过和参考实现的比对吗？差几格？

   <details markdown="1"><summary>答案</summary>
   能通过。差值 0.015625，是 2 格；bf16 的容忍度是 $$10^{-3} + 1.6 \times 10^{-2} \times 1.859375 = 0.03075$$，0.015625 在范围内。`rms_norm` 只对 fp16 放宽过容忍度，bf16 用默认值。
   </details>

9. vLLM v0.35.0 的 `LlamaMLP.forward` 调 `maybe_fused_act_quant(self.act_fn, x, self.down_proj)`。模型是没量化的 Llama 3 8B 时，它返回什么？为什么模型代码可以无条件这样调用？

   <details markdown="1"><summary>答案</summary>
   返回 `self.act_fn(x)` 的结果，一个普通张量。没量化的线性层不登记量化键，`get_input_quant_key(self.down_proj)` 得到 `None`，函数直接走最后一行。可以无条件调用，是因为查不到量化键、查不到对应的融合 kernel、或者输入检查不通过时，它都退回普通的激活，线性层照常自己处理输入。
   </details>

10. PyTorch 的 `_fused_rms_norm` 返回两个张量，vLLM 的 `rms_norm` 只返回一个。多出来的那个是什么？为什么推理不需要它？

    <details markdown="1"><summary>答案</summary>
    每一行的 `rstd`（平方均值加 epsilon 后开方的倒数）。它是为反向准备的：`derivatives.yaml` 里 `_fused_rms_norm` 的求导规则把它作为 `result1` 传给 `_fused_rms_norm_backward`，反向不必重算平方均值。推理不做反向，存它只会多占显存。
    </details>

[^q0]: 五样。schema：一行字符串，写在 `csrc/torch_bindings.cpp` 的 `STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops)` 块里。`CUDA` 这个 DispatchKey 上的实现：C++ 函数 `rms_norm` 和它启动的 `rms_norm_kernel` 在 `csrc/layernorm_kernels.cu`，挂到 `CUDA` 键的那一行在 `csrc/torch_bindings.cpp` 的 `STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops)` 块里。Fake 实现：没有单独写，它只改写参数、没有返回值，PyTorch 按空操作处理。测试：`tests/kernels/core/test_layernorm.py`。交付：`CMakeLists.txt` 里的 `_C_stable_libtorch` 扩展，编成 `.so` 打进 wheel，`vllm/platforms/cuda.py` 导入它时登记进 Dispatcher。详见[第六章](#六pytorch-算子的注册与交付)，测试见[第八章第 1 节](#1-模型层的比对与-_crms_norm-的-opcheck)。

[^q1]: 构造时定：`CustomOp.__init__` 调 `dispatch_forward` 选一个方法存进 `self._forward_method`，之后每次 `forward` 直接调它。`custom_ops` 没启用 `rms_norm` 时（开编译时的默认），任何平台都是 `forward_native`。启用时（不开编译时的默认）：CUDA 是 `forward_cuda`；ROCm 是 `forward_hip`，基类里它转调 `forward_cuda`；CPU 是 `forward_cpu`，基类里它转调 `forward_native`。`RMSNorm.forward_cuda` 只在批不变模式下调 `rms_norm_batch_invariant`，其余也转调 `forward_native`，所以三个平台最后都走到 `forward_native` 里的 `ir.ops.rms_norm`。详见[第七章第 2 节](#2-customop-的机制注册构造时选方法调用)和[第 3 节](#3-rmsnorm-的几个方法各写了什么)。

[^q2]: 因为开编译时有融合可做，不开时没有。不开编译时，`native` 只能按原语逐个执行（`rms_norm` 是 8 个 kernel、每元素 36 字节），手写的 `vllm_c` 是 1 个 kernel；单次读写模型是 4 字节，计入第二次读 `x` 是 6 字节，单点快就是全部，所以默认名单是 `["vllm_c", "native"]`。开编译时，`VllmIRLoweringPass` 把 `native` 的原语替换进图，Inductor 能把加残差、RMSNorm 和后面的量化融成一个 kernel（每元素 7 字节）；若选 `vllm_c`，换进图的是不透明的外部调用，Inductor 对非 Triton 的外部节点一律不融，整段变成两个 kernel、11 字节，所以默认名单是 `["native"]`。手写融合 kernel 加融合 pass 也能做到一个 kernel，但每种组合都要人写，Inductor 对任何后继操作都适用，所以融合 pass 只在 CustomOp 打开或优先级表首项不是 `native` 时打开。详见[第五章](#五什么时候选哪种实现)。

[^q3]: 证据是和参考实现的比对全部通过。同一组输入，新实现的输出与参考实现 `native` 的输出逐元素相差不超过 atol + rtol × 基准值（bf16 是 1e-3 和 1.6e-2）；经过选择调用与直接调用逐位相同；不支持的参数被拒绝；`weight` 为空等于全 1。v0.35.0 的 `test_impls` 把这四项参数化到三种数据类型、六种 token 数、五种隐藏维度、两种 epsilon 上。另有 `opcheck` 检查 schema、Fake 实现和真实实现三者一致。详见[第八章](#八测试与验收)。
