---
layout: post
series: operator-development
title: "算子开发（11）：带反向的算子"
subtitle: "Operators with a Backward: Derivative Rules, Saved Tensors and Recomputation"
tags: [Operator, Kernel, PyTorch, Autograd, Training, AI-Infra]
catalog: true
updated: 2026-12-19
---

> **更新 @2026-12-20**：第五章 Triton kernel 的运行输出取自 Triton 3.9.0 的解释器（kernel 按 3.8.0 写，3.9.0 晚于本文日期）。

[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)手写的 RMSNorm 只有前向：给一行 `x` 和一个 `weight`，算出一行 `y`，推理到此结束。训练时同一个算子还要参加[反向传播](# "tip: backpropagation：从损失出发，按链式法则把梯度一层层往回传，得到每个参数的梯度，优化器再用梯度更新参数。")：损失对 `y` 的梯度传回来，它要算出损失对 `x` 和 `weight` 的梯度。这一篇把那个只有前向的 RMSNorm 改成能训练的算子，沿用同一组数：`x = [1, 2, 3, 4]`，`weight = [1, 0.5, 1.7, 1]`，`eps = 1e-5`。

源码引用的版本：PyTorch v2.14.0、Megatron-LM core_v0.18.0、[Transformer Engine](# "tip: NVIDIA 的 Transformer 训练算子库，简称 TE：融合的归一化与线性层、attention、FP8 训练配方。Megatron-LM 默认用它做底层算子。") v2.18、torchtitan v0.3.0。本文的核心问题是：

> **把一个只有前向的 RMSNorm 变成能训练的算子，要多交哪几样东西？[^q0] 反向有哪几种写法，各在什么时候选？[^q1]**

> **训练算子比推理算子多三样：一个反向、一份从前向留到反向的张量、能被原样重放。反向写得对不对，一个 `gradcheck` 就能查出来；后两样决定显存够不够用、重计算之后梯度还对不对，出了错程序不会报。**

## 一、总览

本文按**把一个推理算子改成训练算子时依次要回答的问题**来组织：先弄清反向算的是什么（第二章），再看 PyTorch 用什么数据结构把前向和反向连起来（第三章）；有了这两样，比较写反向的五种方式（第四章），并把 RMSNorm 用其中三种各写一遍，再用最后一种写一个前向、反向各一个 Triton kernel 的 GPU 版（第五章）；写完之后算代价：为反向保存的张量占多少显存、怎样省（第六章），省到不存时这一段要重算一遍，算子为此要满足什么（第七章）；最后是验收和接进训练框架（第八章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从反向算什么到一个带反向的算子的验收
flowchart TB
    subgraph GA["反向是什么（第二、三章）"]
        direction TB
        C2["<b>反向算什么（第二章）</b><br/>• 给定输出的梯度，算每个输入的梯度<br/>• RMSNorm 四个数手算，有限差分核对<br/>• SwiGLU 两个数手算"]
        C3["<b>autograd 图（第三章）</b><br/>• 节点、边、保存的张量<br/>• 反向沿图走一遍<br/>• 图在一次反向后释放"]
        C2 -- "公式里的前向量由谁留着" --> C3
    end
    subgraph GB["反向怎么写（第四、五章）"]
        direction TB
        C4["<b>写反向的五种方式（第四章）</b><br/>• 原语自动求导、derivatives.yaml<br/>• autograd.Function、custom_op 的 register_autograd<br/>• 前向反向各一个手写融合 kernel"]
        C5["<b>RMSNorm 的四个版本（第五章）</b><br/>• 原语版、Function 版、custom_op 版<br/>• gradcheck 验证<br/>• 各自保存几个张量、多少字节<br/>• Triton 版：dw 跨行求和分两步"]
        C4 -- "挑四种写出来" --> C5
    end
    subgraph GC["多出来的代价（第六、七章）"]
        direction TB
        C6["<b>为反向保存的张量（第六章）</b><br/>• 保存的是前向那块内存，原地修改被拦下<br/>• 三种省法：只存输入、存低精度、卸载到 CPU"]
        C7["<b>重计算（第七章）</b><br/>• 前向不存，反向时把这一段重跑<br/>• 随机数、有状态算子、原地修改三条要求"]
        C6 -- "第四种省法：不存" --> C7
    end
    C8["<b>验收与接进训练框架（第八章）</b><br/>• gradcheck、gradgradcheck、opcheck<br/>• Megatron-LM 里一个层算子的几种实现怎样选<br/>• 同一个算子在推理与训练里各交什么"]
    C3 -- "图上的节点可以由谁来建" --> C4
    C5 -- "保存的张量叠到 32 层" --> C6
    C7 -- "写完怎样确认是对的" --> C8
    classDef what fill:#e3f2fd,stroke:#1565c0
    classDef how fill:#fff3e0,stroke:#b45309
    classDef cost fill:#e8f5e9,stroke:#2e7d32
    classDef check fill:#f3e5f5,stroke:#6a1b9a
    class C2,C3 what
    class C4,C5 how
    class C6,C7 cost
    class C8 check
```

**说明**：

- **反向是什么 ① 反向算什么**：反向的输入是输出的梯度，输出是每个输入的梯度；RMSNorm 和 SwiGLU 各手算一遍（[第二章](#二反向算什么rmsnorm-与-swiglu-的手算)）。
- **反向是什么 ② autograd 图**：反向公式里要用前向的量，PyTorch 在前向时建一张图把它们留住（[第三章](#三autograd-图前向时建反向时走)）。
- **反向怎么写 ① 五种方式**：图上的节点可以由 autograd 自动建、由 PyTorch 的代码生成器建，也可以自己写（[第四章](#四写反向的五种方式)）。
- **反向怎么写 ② RMSNorm 的四个版本**：原语版、`torch.autograd.Function` 版、`torch.library.custom_op` 版在 CPU 上写出来并验证；再把 custom_op 版的函数体换成前向、反向两个 Triton kernel，反向里跨行求 `dw` 用两步归约（[第五章](#五最小实现rmsnorm-的四个版本)）。
- **代价 ① 为反向保存的张量**：一层保存的量乘上层数才是显存里的量，三种办法各省多少（[第六章](#六为反向保存的张量)）。
- **代价 ② 重计算**：不存、到反向时重算，要求这一段两遍前向给出同样的结果（[第七章](#七重计算被重算的一段要能重放)）。
- **验收**：公式、登记、选择三件事各用什么查（[第八章](#八验收与接进训练框架)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 反向算什么 | 反向的输入与输出<br/>RMSNorm 的两条梯度公式<br/>四个数手算一遍<br/>用有限差分核对<br/>第二个例子：SwiGLU |
| 三 | autograd 图 | 节点、边、保存的张量<br/>RMSNorm 原语版建出的图<br/>反向沿图走一遍<br/>图在一次反向后释放 |
| 四 | 写反向的五种方式 | 什么都不写<br/>`derivatives.yaml`<br/>`torch.autograd.Function`<br/>`custom_op` 的 `register_autograd`<br/>前向反向各一个手写融合 kernel<br/>什么时候选哪种 |
| 五 | RMSNorm 的四个版本 | 原语版<br/>Function 版<br/>custom_op 版<br/>`gradcheck` 验证<br/>三个版本各保存什么<br/>Triton 版的前向 kernel<br/>Triton 版的反向 kernel：`dw` 两步归约<br/>接成 custom_op 并对拍 |
| 六 | 为反向保存的张量 | 保存的是前向那块内存<br/>SwiGLU 三种写法各存多少<br/>只存输入、存低精度、卸载到 CPU<br/>几种省法的账 |
| 七 | 重计算 | 重计算是什么<br/>`torch.utils.checkpoint` 的用法与实现<br/>对算子的三条要求<br/>Megatron-LM 与 TE 补上的两样状态<br/>练习：带 dropout 的一段 |
| 八 | 验收与接进训练框架 | `gradcheck` 与 `gradgradcheck`<br/>`opcheck` 的两项<br/>Megatron-LM 里一个层算子的几种实现<br/>推理与训练的对照 |
| 九 | 本文小结 |  |
| 十 | 自测 | 8 道题 |

Table: 本文的章节安排

## 二、反向算什么：RMSNorm 与 SwiGLU 的手算

### 1. 反向的输入与输出

训练的目标是让一个标量**损失** $$L$$ 变小。$$L$$ 由模型输出和标签算出，中间隔着几十层算子。优化器要的是 $$L$$ 对每个参数的[梯度](# "tip: 损失对某个量的偏导数，形状和这个量相同：它的第 i 个元素，等于这个量的第 i 个元素增加一个很小的量时，损失的增量除以这个很小的量。")：`weight` 的第 $$i$$ 个元素加一点，$$L$$ 变多少。

一个算子不需要知道它后面有多少层。它只做一件事：**后面的层把 $$L$$ 对它输出的梯度交给它，它算出 $$L$$ 对它每个输入的梯度**，再交给前面的层。这就是这个算子的**反向**（backward）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：RMSNorm 前向与反向各自的输入和输出
flowchart LR
    subgraph FW["前向"]
        direction TB
        F1["<b>输入</b><br/>• x：#91;4#93;<br/>• weight：#91;4#93;"]
        F2["<b>输出</b><br/>• y：#91;4#93;"]
        F1 --> F2
    end
    subgraph BW["反向"]
        direction TB
        B1["<b>输入</b><br/>• g：损失对 y 的梯度，#91;4#93;<br/>• 前向留下的 x、weight、r"]
        B2["<b>输出</b><br/>• 损失对 x 的梯度：#91;4#93;<br/>• 损失对 weight 的梯度：#91;4#93;"]
        B1 --> B2
    end
    FW -- "前向留下反向要用的量" --> BW
```

**说明**：

- 反向的输入 `g` 和前向的输出 `y` 形状相同，反向的每个输出和前向对应的输入形状相同；
- 反向的输入里还有一行「前向留下的量」。它们是哪几个，由下一节的公式决定；
- 数学上，反向算的是[雅可比矩阵](# "tip: Jacobian：输出的每个元素对输入的每个元素的偏导数排成的矩阵。4 个输入、4 个输出时是 4 × 4。")的转置乘 `g`。算子不需要把 4 × 4 的矩阵写出来，只要直接算出乘积，PyTorch 的源码注释把它叫 vector-Jacobian product。

### 2. RMSNorm 的两条梯度公式

前向是 $$y_i = x_i \cdot r \cdot w_i$$，其中 $$r$$ 是这一行共用的缩放系数：

$$m = \frac{1}{n}\sum_{j=1}^{n} x_j^2, \qquad r = \frac{1}{\sqrt{m + \epsilon}}$$

记后面传回来的梯度为 $$g_i = \partial L / \partial y_i$$。

**对 `weight`**：$$w_i$$ 只出现在 $$y_i$$ 里，$$\partial y_i / \partial w_i = x_i r$$，所以

$$\frac{\partial L}{\partial w_i} = g_i \, x_i \, r$$

**对 `x`**：$$x_k$$ 影响 $$y$$ 有两条路。一条是直接的：$$y_k = x_k r w_k$$ 里的那个 $$x_k$$；另一条经过 $$r$$：$$x_k$$ 变了，$$m$$ 变，$$r$$ 变，这一行的**每个** $$y_i$$ 都跟着变。先求 $$r$$ 对 $$x_k$$ 的导数：

$$\frac{\partial r}{\partial x_k} = -\frac{1}{2}(m + \epsilon)^{-3/2} \cdot \frac{2 x_k}{n} = -\frac{r^3 x_k}{n}$$

两条路加起来：

$$\frac{\partial L}{\partial x_k} = \underbrace{g_k \, w_k \, r}_{\text{直接的一条}} \; - \; \underbrace{\frac{r^3}{n} \, x_k \sum_{i=1}^{n} g_i \, w_i \, x_i}_{\text{经过 } r \text{ 的一条}}$$

第二项里的求和对整行只算一次，是反向里唯一的[规约](# "tip: reduction：把一行多个数汇成一个数的运算，如求和、求均值。")。写成循环：

```python title="RMSNorm 一行的反向（示意：纯 Python 循环）"
def rms_norm_row_backward(g, x, w, r):
    n = len(x)
    s = 0.0
    for i in range(n):          # 唯一的规约：一行求 g·w·x 的和
        s += g[i] * w[i] * x[i]
    c = r ** 3 / n * s          # 这一行共用的一个数
    dx = [g[k] * w[k] * r - c * x[k] for k in range(n)]
    dw = [g[i] * x[i] * r for i in range(n)]
    return dx, dw
```

**说明**：

- 参数里的 `x`、`w`、`r` 都是**前向的量**：`x`、`w` 是前向的输入，`r` 是前向算出的中间结果。反向要用，前向就得有人把它们留着；
- `r` 也可以不留，反向时从 `x` 重新算一遍（再做一次平方和规约）。留着只占每行一个数，所以各家实现都选择留，PyTorch 自己的融合 RMSNorm 为此让前向多返回一个输出（第四章第 2 节）；
- `dw` 是一行的结果。真实的输入有很多行，`weight` 各行共用，各行的 `dw` 要加起来。

### 3. 四个数手算一遍

取 `x = [1, 2, 3, 4]`，`w = [1, 0.5, 1.7, 1]`，`eps = 1e-5`，传回来的梯度取 `g = [1, 0, -1, 2]`。全部用双精度算，保留 6 位小数。

前向：

| 步骤 | 算式 | 结果 |
|---|---|---|
| 平方和 | $$1 + 4 + 9 + 16$$ | 30 |
| 平方均值 $$m$$ | $$30 / 4$$ | 7.5 |
| 缩放系数 $$r$$ | $$1 / \sqrt{7.5 + 10^{-5}}$$ | 0.365148 |
| $$y_i = x_i \, r \, w_i$$ | $$[1, 2, 3, 4] \times 0.365148 \times [1, 0.5, 1.7, 1]$$ | [0.365148, 0.365148, 1.862255, 1.460593] |

Table: RMSNorm 在四个数上的前向

反向：

| 步骤 | 算式 | 结果 |
|---|---|---|
| $$\partial L / \partial w_i = g_i \, x_i \, r$$ | $$[1, 0, -1, 2] \times [1, 2, 3, 4] \times 0.365148$$ | [0.365148, 0, −1.095444, 2.921185] |
| 规约 $$s = \sum g_i w_i x_i$$ | $$1 \cdot 1 \cdot 1 + 0 + (-1) \cdot 1.7 \cdot 3 + 2 \cdot 1 \cdot 4$$ | 3.9 |
| 共用的数 $$c = r^3 s / n$$ | $$0.048686 \times 3.9 / 4$$ | 0.047469 |
| 直接的一条 $$g_k w_k r$$ | $$[1, 0, -1.7, 2] \times 0.365148$$ | [0.365148, 0, −0.620752, 0.730296] |
| 经过 $$r$$ 的一条 $$c \, x_k$$ | $$0.047469 \times [1, 2, 3, 4]$$ | [0.047469, 0.094938, 0.142408, 0.189877] |
| $$\partial L / \partial x_k$$ | 上两行相减 | [0.317679, −0.094938, −0.763159, 0.540419] |

Table: RMSNorm 在四个数上的反向

**说明**：

- `g[1] = 0`，`weight` 的第 2 个梯度就是 0：后面的层不在乎 `y[1]`，`w[1]` 怎么变都不影响损失；
- `x` 的第 2 个梯度不是 0，是 −0.094938。它全部来自经过 $$r$$ 的那一条：`x[1]` 变大会让 $$r$$ 变小，把另外三个 `y` 一起缩小。只写了直接那一条的反向，在这个位置上会得到 0，这是手写 RMSNorm 反向最容易漏掉的一项；
- 一个不依赖程序的核对：把 `x` 整体放大一点，$$r$$ 同比缩小，`y` 几乎不变（只差 `eps` 那一点），所以梯度和 `x` 应当几乎垂直。$$\sum x_k \cdot \partial L/\partial x_k = 0.317679 - 0.189876 - 2.289477 + 2.161676 = 0.000002$$，符合。

### 4. 用有限差分核对

梯度的定义本身给出另一种算法：把 `x[0]` 加上、减去一个小量 $$h$$，各做一次前向，看损失差多少。这个办法叫**有限差分**，不需要任何求导公式。

`g` 固定时，可以把损失当成 $$L = \sum_i g_i y_i$$（它对 $$y_i$$ 的梯度正好是 $$g_i$$）。取 $$h = 0.001$$：

| `x[0]` | $$m$$ | $$r$$ | `y` | $$L = y_0 - y_2 + 2 y_3$$ |
|---:|---:|---:|---|---:|
| 1.001 | 7.500500 | 0.365136 | [0.365501, 0.365136, 1.862193, 1.460544] | 1.424395 |
| 0.999 | 7.499500 | 0.365160 | [0.364795, 0.365160, 1.862318, 1.460641] | 1.423760 |

Table: 把 x[0] 加减 0.001 后各做一次前向

$$\frac{\partial L}{\partial x_0} \approx \frac{L(1.001) - L(0.999)}{2 \times 0.001} = \frac{1.42439535 - 1.42375999}{0.002} = 0.317679$$

和上一节公式算出的第一个数一致。PyTorch 的 `torch.autograd.gradcheck` 做的就是这件事：对每个输入元素各差分一次，拼出整个雅可比矩阵，再和反向算出的逐元素比（第八章）。

### 5. 第二个例子：SwiGLU

[SwiGLU](# "tip: Swish-Gated Linear Unit：silu(gate) 逐元素乘 up，Llama 一族 FFN 的激活。gate 和 up 是同一个输入经两个线性层得到的两个张量。") 是 Llama 的 FFN 里的激活：$$s = \mathrm{silu}(a) \cdot b$$，其中 $$\mathrm{silu}(a) = a \, \sigma(a)$$，$$\sigma$$ 是 [sigmoid](# "tip: σ(a) = 1 / (1 + exp(-a))，把任意实数压到 0 和 1 之间。它的导数是 σ(a)(1 - σ(a))。")，$$a$$ 叫 gate，$$b$$ 叫 up。它没有规约，每个位置独立。

$$\frac{\partial L}{\partial b} = g \cdot \mathrm{silu}(a), \qquad \frac{\partial L}{\partial a} = g \cdot b \cdot \sigma(a)\bigl(1 + a(1 - \sigma(a))\bigr)$$

第二条里的 $$\sigma(a)(1 + a(1-\sigma(a)))$$ 是 silu 的导数：对 $$a\,\sigma(a)$$ 用乘积法则，得 $$\sigma(a) + a\,\sigma(a)(1-\sigma(a))$$。

取 `a = [1, -2]`，`b = [2, 0.5]`，`g = [1, 1]`：

| 量 | 位置 0 | 位置 1 |
|---|---:|---:|
| $$\sigma(a)$$ | 0.731059 | 0.119203 |
| $$\mathrm{silu}(a) = a\,\sigma(a)$$ | 0.731059 | −0.238406 |
| 前向输出 $$s = \mathrm{silu}(a) \cdot b$$ | 1.462117 | −0.119203 |
| $$\partial L/\partial b = g \cdot \mathrm{silu}(a)$$ | 0.731059 | −0.238406 |
| silu 的导数 $$\sigma(a)(1 + a(1-\sigma(a)))$$ | 0.927671 | −0.090784 |
| $$\partial L/\partial a = g \cdot b \cdot$$ 上一行 | 1.855341 | −0.045392 |

Table: SwiGLU 在两个位置上的前向与反向

两个例子的反向各用到哪些前向的量：

| 算子 | 反向要用的前向输入 | 反向要用的前向中间结果 | 不需要的 |
|---|---|---|---|
| RMSNorm | `x`、`weight` | `r`（也可以从 `x` 重算） | 输出 `y` |
| SwiGLU | `a`、`b` | $$\sigma(a)$$、$$\mathrm{silu}(a)$$（都可以从 `a` 重算） | 输出 `s` |

Table: 两个算子的反向用到的前向量

**反向公式里出现了哪些前向的量，决定了前向要为反向留下什么**。留哪些、不留的怎么办，是第四章到第七章反复出现的选择。

## 三、autograd 图：前向时建、反向时走

PyTorch 的自动求导（autograd）负责两件事：记住每个张量是哪个算子从哪些输入算出来的；反向时按这份记录把每个算子的反向依次调起来。基础机制在[《PyTorch 深度实践（03）：自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)里讲过，这里只讲写算子要用到的三样：节点、边、保存的张量。

### 1. 节点、边、保存的张量

把第二章的 SwiGLU 在 PyTorch 里跑一遍，把图打印出来：

```python title="autograd_graph.py：看 s = silu(y1) * y2 建出的图"
import torch
import torch.nn.functional as F

y1 = torch.tensor([1.0, -2.0], dtype=torch.float64, requires_grad=True)
y2 = torch.tensor([2.0, 0.5], dtype=torch.float64, requires_grad=True)
h = F.silu(y1)
s = h * y2

node = s.grad_fn
print(type(node).__name__, [type(f).__name__ for f, _ in node.next_functions])
print("Mul 保存的", node._saved_self.tolist(), node._saved_other.tolist())
print("Silu 保存的", h.grad_fn._saved_self.tolist())

s.sum().backward()
print("y1.grad", [round(v, 4) for v in y1.grad.tolist()])
print("y2.grad", [round(v, 4) for v in y2.grad.tolist()])
```

在一台 Intel Mac、PyTorch 2.2.2（CPU）上的输出：

```text title="autograd_graph.py 在 PyTorch 2.2.2 CPU 上的输出"
MulBackward0 ['SiluBackward0', 'AccumulateGrad']
Mul 保存的 [0.7310585786300049, -0.2384058440442351] [2.0, 0.5]
Silu 保存的 [1.0, -2.0]
y1.grad [1.8553, -0.0454]
y2.grad [0.7311, -0.2384]
```

**说明**：

- **节点**：每个由可求导算子算出的张量带一个 `grad_fn`，指向一个节点对象（`MulBackward0`、`SiluBackward0`）。一个节点代表「某个算子的一次调用的反向」。图是前向时一边算一边建的，前向调一次算子就多一个节点；
- **边**：节点的 `next_functions` 是一个列表，第 $$k$$ 项指向产生这个算子第 $$k$$ 个输入的节点。C++ 里一条边是（目标节点，目标节点的第几个输入）一对值（`torch/csrc/autograd/edge.h` 的 `Edge`）。叶子张量（参数，或用户创建并设了 `requires_grad=True` 的张量）对应 `AccumulateGrad` 节点，梯度走到这里就累加进张量的 `.grad`；
- **保存的张量**：节点上的 `_saved_*` 属性。`MulBackward0` 存了两个乘数，`SiluBackward0` 存了它的输入。存哪些由这个算子的求导规则决定（第四章第 2 节）。`h = silu(y1)` 是前向算出的中间结果，被 `MulBackward0` 存下了；
- `y1.grad`、`y2.grad` 和第二章第 5 节手算的 1.855341、−0.045392、0.731059、−0.238406 一致。

### 2. RMSNorm 原语版建出的图

把 RMSNorm 用 PyTorch [原语](# "tip: PyTorch 自带的基础运算，如 pow、mean、rsqrt、乘法。每个原语本身是一个 PyTorch 算子，各有自己的求导规则。")写成一行，前向时就建出六个节点：

```python title="RMSNorm 的原语写法"
r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
y = x * r * weight
```

![RMSNorm 两种写法在四个数上建出的 autograd 图：节点、边与保存的张量](/img/in-post/operators-with-backward-autograd-graph.svg)

**说明**：

- 上半部分自上而下是反向走的顺序，也就是前向的倒序。箭头是主干上的那条 `next_functions` 边，节点里的第二行列出它全部的边；
- 右列是每个节点保存的张量。`x` 被两个节点各存一次（第一次乘法和 `pow`），`r` 也被两个节点各存一次（`rsqrt` 存自己的输出，乘法存乘数），存的都是对同一块内存的引用，不重复占内存；
- `u = x * r` 是前向的中间结果，和 `x` 一样大。只因为最后那次乘法的求导规则要用它，它就得活到反向。第二章的反向公式里并没有 `u` 这个量：**原语版多存的这一份，来自「每个原语各管各的」，不来自数学上的需要**；
- `AddBackward0` 和 `MeanBackward1` 不存张量：加法的梯度原样传回，求均值的梯度只需要知道输入的形状；
- 下半部分是同一个算子手写反向之后的图：一个节点，只存 `x`、`w`、`r`。它怎样写出来是第四、五章的内容。

### 3. 反向沿图走一遍

调用 `y.backward(g)` 后，autograd 引擎从 `y` 的节点出发，把梯度沿边往回传。一个节点要等它收到的梯度全部到齐才执行；同一个节点从几条边收到的梯度先相加。拿第二章的数走一遍：

| 顺序 | 节点 | 收到的梯度 | 用保存的张量算出、沿边传出去的 |
|---:|---|---|---|
| 1 | `MulBackward0`（`y = u * w`） | `g = [1, 0, -1, 2]` | 给 `u`：`g * w = [1, 0, -1.7, 2]`<br/>给 `w`：`g * u = [0.365148, 0, -1.095444, 2.921185]` |
| 2 | `AccumulateGrad`（`w`） | 上一行给 `w` 的 | 写进 `w.grad` |
| 3 | `MulBackward0`（`u = x * r`） | `[1, 0, -1.7, 2]` | 给 `x`：乘 `r`，得 `[0.365148, 0, -0.620752, 0.730296]`<br/>给 `r`：乘 `x` 再求和，得 3.9 |
| 4 | `RsqrtBackward0` | 3.9 | $$-0.5 \times 3.9 \times r^3 = -0.094938$$ |
| 5 | `AddBackward0` | −0.094938 | 原样传回 |
| 6 | `MeanBackward1` | −0.094938 | 除以 4，分给 4 个位置：每个 −0.023735 |
| 7 | `PowBackward0` | 4 个 −0.023735 | 乘 $$2x$$：`[-0.047469, -0.094938, -0.142408, -0.189877]` |
| 8 | `AccumulateGrad`（`x`） | 第 3 行和第 7 行各给一份 | 相加：`[0.317679, -0.094938, -0.763159, 0.540419]`，写进 `x.grad` |

Table: 反向在 RMSNorm 原语版的图上走一遍

**说明**：

- 表里的先后是满足「梯度到齐才执行」的一种顺序，引擎实际的调度顺序可以不同，结果一样；
- 第 3 行给 `x` 的那份就是第二章公式里「直接的一条」，第 4 到 7 行一路算出的是「经过 $$r$$ 的一条」，两份在 `x` 的 `AccumulateGrad` 处相加。autograd 没有推导出第二章那条合并后的公式，它只是把六条简单的规则串起来，结果相同；
- 第 4 行用的是 `rsqrt` 的规则 $$-0.5 \cdot \text{grad} \cdot \text{result}^3$$，其中 `result` 就是保存的 `r`；
- 六个节点各做一次逐元素运算或规约，在 GPU 上就是反向的六个左右的 kernel。手写的反向可以把它们合成一个。

### 4. 图在一次反向后释放

节点保存的张量从前向活到反向。反向走过一个节点后，它保存的张量就被释放。之后再访问（再调一次 `backward`，或读 `node._saved_self`）会报错，文案在 `torch/csrc/autograd/saved_variable.cpp`：

```cpp title="torch/csrc/autograd/saved_variable.cpp：ERR_BACKWARD_TWICE（v2.14.0）"
const char* ERR_BACKWARD_TWICE =
    "Trying to backward through the graph a second time (or directly access saved "
    "tensors after they have already been freed). Saved intermediate values "
    "of the graph are freed when you call .backward() or autograd.grad(). Specify "
    "retain_graph=True if you need to backward through the graph a second time or "
    "if you need to access saved tensors after calling backward.";
```

`retain_graph=True` 让张量继续留着，代价是那块内存也继续占着。训练里每一步都重新做前向、重新建图，所以默认用完就放。保存的值与生命周期的细节见[《自动求导与动态计算图》的「计算图中的保存值与生命周期」一章](/pytorch-autograd-and-dynamic-computation-graph.html#六计算图中的保存值与生命周期)。

对写算子的人，这张图给出三个事实：

1. 一个算子的反向以**节点**的形式存在，节点由谁建、节点里存什么，就是「反向怎么写」的全部内容；
2. 节点保存的张量占的是**前向那块内存**，一直占到反向走到这个节点；
3. 模型有多少层，前向结束时就叠着多少层节点保存的张量。

## 四、写反向的五种方式

同一个 RMSNorm，图上的节点可以有五种来历。前两种是 PyTorch 自带算子的做法，后三种是自己写算子时的做法。

| 方式 | 节点由谁建 | 反向写在哪里 |
|---|---|---|
| 什么都不写 | 前向用到的每个原语各自的节点 | 不用写 |
| `derivatives.yaml` | 构建 PyTorch 时生成的节点类 | PyTorch 源码树里的一条 YAML 规则 |
| `torch.autograd.Function` | Python 类对应的节点 | 类的 `backward` 静态方法 |
| `custom_op` 的 `register_autograd` | PyTorch 替算子生成的一个 `autograd.Function` | 登记进去的一个 Python 函数 |
| 前向反向各一个手写融合 kernel | 上面两种之一 | `backward` 里调用一个专门的反向 kernel |

Table: 写反向的五种方式

### 1. 什么都不写：前向用可求导的原语拼

第三章第 2 节的两行就是这种写法。作者只写前向，每个原语的求导规则 PyTorch 已经有了，autograd 把它们串起来。

PyTorch 自己在没有专用 kernel 的设备上也这样做。`nn.RMSNorm` 最终调用 ATen 算子 `_fused_rms_norm`，它只在 CUDA、MPS、XPU 上登记了专用实现，CPU 上落到一个组合实现：

```cpp title="aten/src/ATen/native/layer_norm.cpp：rms_norm_composite（v2.14.0，节选）"
c10::ScalarType opmath_t = toOpMathType(input.scalar_type());
Tensor upcasted_input = input.to(opmath_t);
// ...
rqrst_input = rsqrt(at::pow(upcasted_input, 2).mean(dims_to_reduce_ref, /*keepdim=*/true).add_(eps_val));
// ...
Tensor upcasted_result = upcasted_input.mul(rqrst_input);

if (weight_opt.has_value()) {
  upcasted_result = upcasted_result.mul(weight_opt.value());
}
```

节选省略了按数据类型分支、取 `eps` 默认值和最后转回输入类型的代码。

**说明**：

- 和第三章的两行是同一串原语：`pow`、`mean`、加 `eps`、`rsqrt`、两次 `mul`。它登记在 [`CompositeImplicitAutograd`](# "tip: PyTorch 的一个别名 DispatchKey：登记在它上面的实现完全由别的可求导算子组成，autograd 直接对这些算子逐个求导，不需要为它单写求导规则。") 键上，含义就是「反向由里面的原语自动得到」；
- 输入是 bf16 或 fp16 时，它先整体转成 fp32 再算（`toOpMathType`），于是 `pow` 和第一次乘法保存的是 fp32 的那份副本，比输入大一倍；
- 加 `eps` 用的是原地的 `add_`。这里可以原地改，是因为 `mean` 的求导规则不保存它的输出；第六章讲为什么不能随便这样做。

代价有两样：

1. **保存得多**。每个原语按自己的规则存，RMSNorm 多存一份和输入一样大的 `u`；
2. **kernel 多**。前向六个原语六次调用，反向也是六个节点，每个都把整块数据从显存读一遍、写一遍。

第 2 条在打开 `torch.compile` 时由编译器解决：前向和反向各被融合成少数几个 kernel，见[《算子的实现路线》的「编译器自动融合」](/operator-implementation-routes.html#1-编译器自动融合inductor-把原语融成一个-kernel)。第 1 条编译器也能管一部分（第八章第 3 节）。不开编译时，两样代价都在。

### 2. `derivatives.yaml`：PyTorch 自带算子的做法

每个原语的求导规则写在 PyTorch 源码树的 `tools/autograd/derivatives.yaml` 里，v2.14.0 有 688 条。三条和本文有关的：

```yaml title="tools/autograd/derivatives.yaml：rsqrt、mul.Tensor、silu 的求导规则（v2.14.0）"
- name: rsqrt(Tensor self) -> Tensor
  # !ref dy-rsqrt
  self: -0.5 * grad * result.pow(3).conj()
  # !ref dy-fwd
  result: auto_element_wise

- name: mul.Tensor(Tensor self, Tensor other) -> Tensor
  # !ref dy-mul +1
  self: mul_tensor_backward(grad, other, self.scalar_type())
  other: mul_tensor_backward(grad, self, other.scalar_type())
  result: other_t * self_p + self_t * other_p

- name: silu(Tensor self) -> Tensor
  # !ref dy-silu
  self: "GradMode::is_enabled()
    ? infinitely_differentiable_silu_backward(grad, self)
    : silu_backward(grad, self)"
  result: auto_element_wise
```

`silu` 的公式在源文件里占一行，这里按三元表达式折了行。一条规则里各个名字的含义：

| 名字 | 出现在哪 | 含义 |
|---|---|---|
| `name:` | 每条的第一行 | 这条规则对应的 ATen 算子的签名，参数名在下面的公式里直接用 |
| `self:`、`other:` | 冒号左边 | 「对这个输入的梯度」怎么算。右边是一个 C++ 表达式 |
| `grad` | 公式里 | 传回来的、损失对输出的梯度，即第二章的 $$g$$。多个输出时写 `grads[0]`、`grads[1]` |
| `self`、`other` | 公式里 | **前向的输入**。公式里用到哪个，生成的节点就保存哪个 |
| `result` | 公式里 | **前向的输出**。多个输出时写 `result0`、`result1`。用到了就保存输出 |
| `result:` | 冒号左边 | 前向模式求导的公式，和反向无关；`self_p` 是输入本身，`self_t` 是输入的切向量。`auto_element_wise` 表示逐元素算子可以自动推出 |
| `grad_input_mask` | 公式里 | 一个布尔数组，第 $$i$$ 项表示第 $$i$$ 个输入要不要梯度，反向 kernel 据此跳过不需要的部分 |

Table: derivatives.yaml 一条规则里的名字

**说明**：

- [`rsqrt` 的规则](#dy-rsqrt)用的是 `result`：$$r = v^{-1/2}$$ 的导数 $$-\frac{1}{2}v^{-3/2}$$ 正好是 $$-\frac{1}{2}r^3$$，用输出表示比用输入表示省一次开方。所以第三章的图里 `RsqrtBackward0` 存的是 `_saved_result`；
- [`mul.Tensor` 的规则](#dy-mul)：对 `self` 的梯度要用 `other`，对 `other` 的梯度要用 `self`，两个乘数都存。只有一个乘数需要梯度时，生成的代码只存另一个；
- [`silu` 的规则](#dy-silu)用的是输入 `self`，并且放了两个实现：平时调用反向 kernel `silu_backward`；要对梯度再求一次导（调用方传了 `create_graph=True`，此时 `GradMode::is_enabled()` 为真）时，走一个由可求导原语组成的版本。**一条规则里可以放两个反向**；
- [`result:` 一行](#dy-fwd)和本文讲的反向无关，读规则时跳过即可。

构建 PyTorch 时，`tools/autograd/` 下的代码生成器读这个文件，生成两类 C++ 代码：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：derivatives.yaml 的一条规则怎样变成图上的一个节点
flowchart TB
    Y["<b>tools/autograd/derivatives.yaml</b><br/>• 一条规则：签名加每个输入的梯度公式"]
    G1["<b>gen_autograd_functions.py</b><br/>• 生成节点类，如 RsqrtBackward0<br/>• 公式引用的张量变成 SavedVariable 字段<br/>• 公式本身填进 apply() 方法"]
    G2["<b>gen_variable_type.py</b><br/>• 生成登记在 Autograd 键上的包装函数<br/>• 负责建节点、存张量、连边"]
    O["<b>torch/csrc/autograd/generated/</b><br/>• Functions.h、Functions.cpp<br/>• VariableType 系列文件<br/>• 构建产物，源码树里没有"]
    R1["<b>前向调用 torch.rsqrt 时</b><br/>• Dispatcher 先到 Autograd 键上的包装函数<br/>• 新建 RsqrtBackward0，把输出存进 result_<br/>• 再转到 CPU 或 CUDA 键上的 kernel"]
    R2["<b>反向走到这个节点时</b><br/>• 调用 apply()，执行公式"]
    Y -- "构建时读取" --> G1
    Y -- "构建时读取" --> G2
    G1 -- "按 templates/Functions.cpp 生成" --> O
    G2 -- "按 templates/VariableType.cpp 生成" --> O
    O -- "编进 libtorch" --> R1
    R1 -- "backward()" --> R2
```

**说明**：

- `torch/csrc/autograd/generated/` 是构建时才出现的目录。读源码时看不到 `RsqrtBackward0` 的定义，要看的是模板和生成器；
- 类名是算子名的驼峰形式加 `Backward` 再加一个序号，同名算子的几个重载按在文件里出现的顺序编号：`mean` 是 `MeanBackward0`，`mean.dim` 是 `MeanBackward1`；
- 保存的字段在 Python 里以 `_saved_<名字>` 的属性露出来，第三章用的 `_saved_self`、`_saved_other`、`_saved_result` 就是这样来的。

节点类的骨架在生成器里是一段模板，`${op}` 填节点类名，`${saved_variables}` 填一行行的 `SavedVariable 名字_;`，`release_variables()` 是第三章第 4 节「一次反向后释放」的实现位置：

```cpp title="tools/autograd/gen_autograd_functions.py：节点类声明的模板 FUNCTION_DECLARATION（v2.14.0，节选）"
struct TORCH_API ${op} : public ${superclass} {
  using ${superclass}::${superclass};
  variable_list apply(variable_list&& grads) override;
  std::string name() const override { return "${op}"; }
  void release_variables() override {
    ${thread_lock}
    ${release_variables}
  }
  ${will_release_variables}
  // ...
  ${saved_variables}
  ${saved_list_sizes}
};
```

PyTorch 给融合的 RMSNorm 写的规则，把上面几样都用上了：

```yaml title="tools/autograd/derivatives.yaml：_fused_rms_norm 的求导规则（v2.14.0）"
- name: _fused_rms_norm(Tensor input, int[] normalized_shape,
    Tensor? weight, float? eps) -> (Tensor, Tensor)
  input, weight: "GradMode::is_enabled() || grads[1].defined()
    ? infinitely_differentiable_native_rms_norm_backward(grads[0], grads[1],
        input, normalized_shape, result1, weight, grad_input_mask)
    : (grads[0].defined()
        ? _fused_rms_norm_backward(grads[0], input, normalized_shape,
            result1, weight, grad_input_mask)
        : std::tuple<Tensor, Tensor>())"
  result0: rms_norm_jvp(input_p, input_t, weight_p, weight_t, result1, normalized_shape)
  result1: rms_norm_rstd_jvp(input_p, input_t, result1, normalized_shape)
```

源文件里签名与反向公式各占一行，这里按三元表达式的结构折了行，内容没有删减。

**说明**：

- 前向返回**两个**张量：`result0` 是归一化的结果，`result1` 是每行的 $$r$$（源码里叫 `rstd`）。第二个输出不是给模型用的，是给这条规则里的 `result1` 用的：**为了让反向不必重算 $$r$$，前向的输出列表多了一项**；
- `input, weight:` 表示一条公式同时给出两个输入的梯度；
- 公式引用了 `input`、`weight`、`result1`，生成的节点 `FusedRmsNormBackward0` 就保存这三个张量。和第三章下半张图的 `x`、`w`、`r` 是同一组；
- 平常训练走后一个分支，调用反向算子 `_fused_rms_norm_backward`，它在 `native_functions.yaml` 里登记了 CUDA 和 XPU 的 kernel。前向一个 kernel、反向一个 kernel，这已经是第 5 节「前向反向各一个手写融合 kernel」的形态，只是登记方式用的是 `derivatives.yaml`。

这种方式只对进 PyTorch 主仓库的算子开放：规则在构建 PyTorch 时才生效，改了要重新编译整个 PyTorch。

### 3. `torch.autograd.Function`：自己写一个节点

仓库外的代码要手写反向，最直接的办法是继承 `torch.autograd.Function`，写 `forward` 和 `backward` 两个静态方法。Megatron-LM 的 SwiGLU 就是这样写的：

```python title="megatron/core/fusions/fused_bias_swiglu.py：SwiGLUFunction 与它的两个融合函数（core_v0.18.0，节选）"
@jit_fuser
def swiglu(y):
    y_1, y_2 = torch.chunk(y, 2, -1)
    return F.silu(y_1) * y_2


@jit_fuser
def swiglu_back(g, y):
    y_1, y_2 = torch.chunk(y, 2, -1)
    # !ref back-math +6
    return torch.cat(
        (
            g * torch.sigmoid(y_1) * (1 + y_1 * (1 - torch.sigmoid(y_1))) * y_2,
            g * F.silu(y_1),
        ),
        -1,
    )


class SwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, fp8_input_store, cpu_offload_input):
        # !ref fp8-cast
        input_for_backward = input.to(torch.float8_e4m3fn) if fp8_input_store else input
        if cpu_offload_input:
            input_for_backward.activation_offloading = True
        # !ref save +3
        ctx.save_for_backward(input_for_backward)
        ctx.ori_input_dtype = input.dtype
        ctx.fp8_input_store = fp8_input_store
        return swiglu(input)

    @staticmethod
    def backward(ctx, grad_output):
        input = ctx.saved_tensors[0]
        # !ref cast-back
        input = input.to(ctx.ori_input_dtype) if ctx.fp8_input_store else input
        tmp = swiglu_back(grad_output, input)
        # !ref nones
        return tmp, None, None
```

节选去掉了文档字符串和 `nvtx_decorator` 装饰器；`swiglu_back` 的 `return` 在源码里是三行，这里按元组的两个元素折行。这个算子的输入 `y` 是 gate 和 up 沿最后一维拼在一起的一个张量，`torch.chunk` 把它切回两半。

**说明**：

- 调用方式是 `SwiGLUFunction.apply(y, False, False)`。`apply` 新建一个节点（类名加 `Backward`，这里是 `SwiGLUFunctionBackward`），把它作为 `ctx` 传给 `forward`；`forward` 在关闭梯度记录的状态下执行，里面的 `silu`、乘法不再各自建节点。于是整个算子在图上只有这一个节点；
- [存什么由作者决定](#save)：`ctx.save_for_backward` 只存输入 `y` 一个张量。不是张量的东西（原来的数据类型、一个布尔开关）直接挂成 `ctx` 的属性；
- [反向公式](#back-math)是第二章第 5 节的两条：前一段是对 gate 的梯度，后一段是对 up 的梯度，拼回和输入一样的形状。`sigmoid` 和 `silu` 在反向里重算，不保存；
- `backward` 的返回值[和 `forward` 的参数一一对应](#nones)：`forward` 有三个参数，就返回三个值，两个开关不是张量，给 `None`；
- 打开 `fp8_input_store` 时，[存进去的是输入的 FP8 副本](#fp8-cast)，反向[先转回原类型](#cast-back)再算。这是 `derivatives.yaml` 做不到的：那边存的只能是原张量。第六章讲这个开关的账。

`ctx` 上和写反向有关的接口（都在 `torch/autograd/function.py`）：

| 接口 | 在哪里调用 | 作用 |
|---|---|---|
| `ctx.save_for_backward(*tensors)` | `forward` 里，最多一次 | 存反向要用的张量。必须用它存张量，不能直接挂成 `ctx` 的属性：只有经它保存的张量才有原地修改检查（第六章），也才会被卸载到 CPU、重计算这类机制看到 |
| `ctx.saved_tensors` | `backward` 里 | 取回保存的张量，取的时候做版本检查 |
| `ctx.needs_input_grad` | `backward` 里 | 一个布尔元组，第 $$i$$ 项表示 `forward` 的第 $$i$$ 个参数要不要梯度。不要的可以不算，返回 `None` |
| `ctx.mark_non_differentiable(*outputs)` | `forward` 里 | 声明某个输出不可求导（如排序返回的下标，或只留给反向用的 `rstd`）。`backward` 仍然会为它收到一个梯度参数，值恒为 0 |
| `ctx.set_materialize_grads(False)` | `forward` 里 | 默认情况下，没有梯度传回来的输出会收到一个全 0 张量；关掉后收到 `None`，可以省掉这次分配，`backward` 要自己判断 |
| `@once_differentiable` | 装饰 `backward` | 声明这个反向不支持再求一次导。`backward` 在关闭梯度记录的状态下运行，有人对它的结果再求导时报错 |

Table: 写 autograd.Function 用到的接口（PyTorch v2.14.0）

什么时候要加 `@once_differentiable`：`save_for_backward` 的文档写明，如果保存的是既不是输入也不是输出的**中间结果**，这个 Function 可能不支持二阶导。原因是 `backward` 里用到这个中间结果时，autograd 不知道它和输入的关系，二阶导会漏掉一项。保存了中间结果又不打算支持二阶导时，加上这个装饰器，让误用变成报错而不是算错。报错文案是「trying to differentiate twice a function that was marked with @once_differentiable」。

### 4. `torch.library.custom_op` 的 `register_autograd`

`torch.autograd.Function` 只是一个 Python 对象，不是 PyTorch 的算子：它没有 [schema](# "tip: 算子的签名字符串，写明名字、每个参数和返回值的类型、哪个参数会被原地修改。Dispatcher、编译器和导出工具都靠它认识这个算子。")，Dispatcher 不认识它。`torch.library.custom_op` 定义的是一个真正的算子（[《PyTorch 深度实践（07）：C++ 扩展与自定义算子》](/pytorch-cpp-extension-and-custom-operators.html)讲过它的登记），反向用它的 `register_autograd` 方法登记：

```python title="torch/_library/custom_ops.py：CustomOpDef.register_autograd 的签名（v2.14.0）"
def register_autograd(
    self,
    backward: Callable,
    /,
    *,
    setup_context: Callable | None = None,
) -> None:
```

两个函数的分工：

- `setup_context(ctx, inputs, output)` 在前向时运行，拿到算子的全部输入和输出，用 `ctx.save_for_backward` 或给 `ctx` 挂属性来保存反向要用的东西。算子有只能按关键字传的参数时，签名是 `setup_context(ctx, inputs, keyword_only_inputs, output)`；
- `backward(ctx, *grads)` 在反向时运行，语义和 `torch.autograd.Function.backward` 相同，每个输出对应一个梯度参数，每个输入对应一个返回值。

`ctx` 就是上一节那个 `ctx`。PyTorch 在内部替这个算子生成了一个 `torch.autograd.Function`，登记到 Autograd 键上：

```python title="torch/_library/autograd.py：make_autograd_impl（v2.14.0，节选）"
def forward(ctx, *args):
    metadata = args[-1]
    args = args[:-1]

    with _C._AutoDispatchBelowAutograd():
        keyset = metadata.keyset
        kwargs = metadata.keyword_only_args
        # !ref redispatch
        result = op.redispatch(keyset & _C._after_autograd_keyset, *args, **kwargs)
        if info._setup_context_fn:
            args, kwargs = utils.fill_defaults(op._schema, args, kwargs)
            # !ref call-setup
            info._setup_context_fn(ctx=ctx, inputs=args, output=result)
        return result

# ...
Generated = type(
    name,
    (autograd.Function,),
    {
        "forward": staticmethod(forward),
        "backward": staticmethod(backward),
    },
)

def autograd_impl(keyset, *args, **keyword_only_args):
    # !ref need-grad +3
    if _C.is_grad_enabled() and _C._any_requires_grad(*args):
        result = Generated.apply(*args, Metadata(keyset, keyword_only_args))
    else:
        result = redispatch_no_grad(keyset, args, keyword_only_args)
    return result
```

节选省略了注释、带关键字参数时的分支、`backward` 的包装和对 `out=` 变体的检查。`name` 是 `GeneratedBackwardFor_<命名空间>_<算子名>_<重载名>`。

**说明**：

- `autograd_impl` 是登记在 Autograd 键上的函数。[有输入需要梯度时](#need-grad)才走生成的 Function，否则直接转到后面的键，一个节点都不建；
- 生成的 `forward` 先[转到 Autograd 之后的键](#redispatch)，也就是 CPU 或 CUDA 上真正的实现，再[调用作者的 `setup_context`](#call-setup)。**`setup_context` 只看得到输入和输出**，看不到实现内部的中间结果。RMSNorm 的反向想用前向算好的 $$r$$，就得让算子把 $$r$$ 作为第二个输出返回，这和 PyTorch 给 `_fused_rms_norm` 加 `result1` 是同一个原因；
- 没登记反向就对它求导，`backward` 抛 `RuntimeError`，文案是「Trying to backward through … but no autograd formula was registered. Please use register_autograd to add one.」

`register_autograd` 对算子有三条限制，都写在它的源码和文档字符串里：

1. 只接受**函数式**的算子：schema 里声明了原地修改某个参数（`mutates_args` 非空）的算子，登记时直接报错，「Cannot register autograd formula for non-functional operator」。要给一个原地写输出的推理算子加反向，得先另做一个返回新张量的函数式版本；
2. `setup_context` 和 `backward` 必须能被追踪：不能直接读张量的数据指针，不能依赖或修改全局状态。反向要调用外部 kernel 时，把反向本身再做成一个 `custom_op`，在 `backward` 里调它；
3. 不同设备需要不同的反向时，文档建议做成两个算子，在调用处切换。

### 5. 前向反向各一个手写融合 kernel

前三种方式里，`backward` 的函数体仍然是一串 PyTorch 原语，在 GPU 上是好几个 kernel。最后一步是把它也做成**一个** kernel：前向一个，反向一个，各读一遍输入、写一遍输出。

Megatron-LM 的 `swiglu` 和 `swiglu_back`（上一节的代码）是轻的做法：函数体还是原语，但各自套了 `@jit_fuser`。`jit_fuser` 在 `megatron/core/jit.py` 里定义，默认是 `torch.jit.script`，调用 `enable_jit_fuser()` 后在 PyTorch 2.2 及以上换成 `torch.compile`，由编译器把每个函数融合成一个 kernel。

Transformer Engine 的 RMSNorm 是重的做法：前向、反向各是一个手写的 CUDA kernel。Python 一侧：

```python title="transformer_engine/pytorch/ops/basic/rmsnorm.py：RMSNorm.op_forward 与 op_backward（v2.18，节选）"
# op_forward
y, _, rstdevs = rmsnorm_fwd(
    x,
    w,
    self.eps,
    None,
    next_op_input_quantizer,
    TE_DType[dtype],
    sm_margin,
    self.zero_centered_gamma,
)

# Save state for backward pass
if ctx.requires_grad:
    if is_cpu_offload_enabled():
        mark_activation_offload(x, rstdevs)
    # !ref te-save
    ctx.save_for_backward(x, rstdevs)
    ctx.dtype = dtype

# op_backward
x, rstdevs = ctx.saved_tensors
# ...
dx, dw = rmsnorm_bwd(
    dy,
    x,
    rstdevs,
    w,
    self._sm_margins["backward"],
    self.zero_centered_gamma,
)

# !ref te-clear +1
clear_tensor_data(x)
clear_tensor_data(rstdevs)
```

节选省略了形状检查、类型转换、输出的 reshape 和一行注释。

`rmsnorm_fwd`、`rmsnorm_bwd` 是 C++ 扩展里的函数，它们调用的 C 接口是：

```c title="transformer_engine/common/include/transformer_engine/normalization.h：RMSNorm 前向与反向的接口（v2.18）"
void nvte_rmsnorm_fwd(const NVTETensor x, const NVTETensor gamma, const float epsilon, NVTETensor z,
                      NVTETensor rsigma, NVTETensor workspace, const int multiprocessorCount,
                      const bool zero_centered_gamma, cudaStream_t stream);

void nvte_rmsnorm_bwd(const NVTETensor dz, const NVTETensor x, const NVTETensor rsigma,
                      const NVTETensor gamma, NVTETensor dx, NVTETensor dgamma,
                      NVTETensor workspace, const int multiprocessorCount,
                      const bool zero_centered_gamma, cudaStream_t stream);
```

**说明**：

- 前向 kernel 写两个输出：`z`（形状 [N, H]）和 `rsigma`（形状 [N]，每行的 $$r$$）。反向 kernel 的输入正好是第二章公式里的四样：`dz`（即 $$g$$）、`x`、`rsigma`、`gamma`（即 `weight`），输出 `dx` 和 `dgamma`。**三家的 RMSNorm（PyTorch 的 `_fused_rms_norm`、TE 的 `nvte_rmsnorm_*`、本文第五章的练习）为反向留下的是同一组量**；
- [保存的是 `x` 和 `rstdevs`](#te-save)；`weight` 是模块的参数，反向时直接从模块上取，不用存；
- 反向算完后[主动释放保存的张量](#te-clear)，不等节点被回收。这是手写时才能做的事；
- kernel 在 `transformer_engine/common/normalization/rmsnorm/` 下，前向、反向各一个 `.cu` 文件。一行内先规约再逐元素写回的 kernel 怎么写，见[《GPU Kernel 工程（04）：共享内存与 reduction》](/shared-memory-reduction-and-softmax.html)，这里不重讲；
- 这些 `op_forward`、`op_backward` 经 TE 的 `_OperationFuserAutogradFunction`（`transformer_engine/pytorch/ops/fuser.py`，一个 `torch.autograd.Function`）调起。也就是说，节点仍然是第 3 节那种，换掉的只是 `backward` 里面的内容。

Megatron-LM 的 LayerNorm 还可以走 [Apex](# "tip: NVIDIA 早期的 PyTorch 扩展库，提供混合精度工具和一批融合的 CUDA 算子。")：`megatron/core/fusions/fused_layer_norm.py` 的 `FusedLayerNorm`（文档字符串写的是「Layer Norm, fused into a single CUDA kernel」）导入 `apex.normalization.fused_layer_norm` 的 `FusedLayerNormAffineFunction` 和 `apex.contrib.layer_norm.layer_norm` 的 `FastLayerNormFN`。Apex 的源码本文没有核对，不展开。

### 6. 什么时候选哪种

五种方式按四个问题比较：

| 方式 | 前向要能用原语拼出来 | 保存什么 | 前向 / 反向各几个 kernel（不开编译） | 进 PyTorch 主仓库 | 反向的正确性由谁保证 |
|---|---|---|---|---|---|
| 什么都不写 | 必须 | 每个原语各存各的，常多出中间结果 | 各等于原语个数 | 不需要 | PyTorch |
| `derivatives.yaml` | 不必 | 公式引用了什么就存什么，只能存原张量 | 取决于公式调用的反向算子，可以各一个 | 必须 | PyTorch 的测试 |
| `torch.autograd.Function` | 不必 | 作者定，可以换格式 | `backward` 里写了几个原语就是几个 | 不需要 | 作者 |
| `custom_op` 的 `register_autograd` | 不必 | 作者定，但只能从输入和输出里取 | 同上 | 不需要 | 作者 |
| 手写融合 kernel | 不必 | 作者定 | 各一个 | 不需要 | 作者，kernel 也要自己测 |

Table: 五种写反向方式的比较

选的时候依次问五个问题：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：给一个算子选写反向的方式
flowchart TB
    Q1{"前向能用 PyTorch 原语拼出来吗"}
    Q2{"原语版的保存量或 kernel 数成问题吗"}
    Q3{"开 torch.compile 能解决吗"}
    Q4{"要让编译器、导出工具把它当成一个算子吗"}
    Q5{"反向的几次读写值得合成一个 kernel 吗"}
    A1["<b>什么都不写</b><br/>• 反向由原语的规则自动得到<br/>• 不用自己测梯度"]
    A2["<b>交给编译器</b><br/>• 前向反向一起被融合<br/>• 存什么由编译器决定"]
    A3["<b>torch.autograd.Function</b><br/>• Python 里写 forward、backward<br/>• 配 gradcheck"]
    A4["<b>custom_op 加 register_autograd</b><br/>• 有 schema，能过 opcheck<br/>• 前向可以是外部 kernel"]
    A5["<b>前向反向各一个融合 kernel</b><br/>• 套在前两种的 backward 里<br/>• kernel 另配数值比对"]
    Q1 -- "不能：外部 kernel" --> Q4
    Q1 -- "能" --> Q2
    Q2 -- "不成问题" --> A1
    Q2 -- "成问题" --> Q3
    Q3 -- "能" --> A2
    Q3 -- "不开编译，或要换保存格式" --> Q4
    Q4 -- "不需要" --> A3
    Q4 -- "需要" --> A4
    A3 --> Q5
    A4 --> Q5
    Q5 -- "值得" --> A5
```

**例子 1：Megatron-LM 的 SwiGLU**。前向能用 `silu` 和乘法拼出来（第一问「能」）；原语版每层多存一个和 gate 一样大的 `silu` 输出，Llama 3 8B 上是 224 MiB（第二问「成问题」，第六章算）；Megatron-LM 不编译整个模型，并且想把保存的输入换成 FP8，这是编译器不做的事（第三问）；它只在自己的模型代码里用，不需要 schema（第四问「不需要」）。结论是 `torch.autograd.Function`，再给前向、反向各套一个 `jit_fuser`。

**例子 2：给模型换一个激活**，比如把 SwiGLU 换成 `torch.square(F.relu(x))`。能用原语拼（第一问「能」）。按 `derivatives.yaml`，`relu` 的规则是 `threshold_backward(grad, result, 0)`，用的是输出；`square` 落到 `pow`，用的是输入。`relu` 的输出就是 `pow` 的输入，是同一个张量，只存一份（第二问「不成问题」）。结论是什么都不写。

**例子 3：把[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)里手写的 CUDA RMSNorm kernel 用到训练里**。前向是外部 kernel（第一问「不能」）；它已经是一个登记过的算子，训练框架开编译时要认得它（第四问「需要」）。结论是 `custom_op` 加 `register_autograd`。但那个算子把结果写进调用者传入的 `out`，schema 里声明了修改参数，`register_autograd` 不接受，要先做一个函数式的、多返回一个 `r` 的版本；反向再写一个 kernel（第五问「值得」，因为它每层调用两次）。第五章第 6 到 8 节用 Triton 把这个组合写了一遍。

`derivatives.yaml` 不在图里：它只在「这个算子要进 PyTorch 主仓库」时才是选项，那时它是唯一的写法。

## 五、最小实现：RMSNorm 的四个版本

前三个版本都在 CPU 上用 PyTorch 写，前向的数学完全相同，区别只在反向由谁提供、节点存什么。第四个版本把第三个的函数体换成前向、反向各一个 Triton kernel，在 GPU 上跑（第 6 到 8 节）。

### 1. 原语版：靠自动求导

```python title="rmsnorm_backward.py：(a) 原语版"
def rms_norm_primitives(x, weight, eps):
    r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x * r * weight
```

没有反向代码。`keepdim=True` 让 `r` 的形状是 [行数, 1]，乘回去时按行广播。它建出的图是第三章第 2 节的上半张。

### 2. Function 版：手写反向，只存三个张量

```python title="rmsnorm_backward.py：(b) torch.autograd.Function 版"
class RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        # !ref fn-save
        ctx.save_for_backward(x, weight, r)
        # !ref fn-ret
        return x * r * weight

    @staticmethod
    # !ref fn-once
    @once_differentiable
    def backward(ctx, g):
        x, weight, r = ctx.saved_tensors
        n = x.shape[-1]
        dx = dw = None
        # !ref fn-dx +4
        if ctx.needs_input_grad[0]:
            gw = g * weight
            s = (gw * x).sum(-1, keepdim=True)
            dx = gw * r - x * (r.pow(3) * s / n)
        # !ref fn-dw +1
        if ctx.needs_input_grad[1]:
            dw = (g * x * r).reshape(-1, n).sum(0)
        # !ref fn-none
        return dx, dw, None
```

**说明**：

- `forward` 里的几行和原语版一样，但它在关闭梯度记录的状态下运行，这些原语不建节点。[`x * r` 算完直接乘 `weight` 返回](#fn-ret)，中间那个和 `x` 一样大的张量没有人保存，函数返回后就释放；
- [保存 `x`、`weight`、`r`](#fn-save)。`r` 是中间结果，不是输入也不是输出，所以按第四章第 3 节的说法[加上 `@once_differentiable`](#fn-once)；
- [对 `x` 的梯度](#fn-dx)逐行对应第二章的公式：`gw` 是 $$g_k w_k$$，`s` 是每行的规约 $$\sum g_i w_i x_i$$，最后一行是「直接的一条」减去「经过 $$r$$ 的一条」；
- [对 `weight` 的梯度](#fn-dw)：每行是 $$g_i x_i r$$，`weight` 各行共用，所以把所有行加起来。`reshape(-1, n)` 让它对 [行数, n] 和 [批, 序列, n] 两种输入都成立；
- `ctx.needs_input_grad` 让不需要的那一半不算：只训练一部分参数、`weight` 被冻结时，对 `weight` 的那一半直接跳过；
- `forward` 有三个参数，`backward` [返回三个值](#fn-none)，`eps` 不是张量，给 `None`。

调用时写 `RMSNormFn.apply(x, weight, 1e-5)`。

### 3. custom_op 版：登记成一个算子

```python title="rmsnorm_custom_op.py：(c) torch.library.custom_op 加 register_autograd"
import torch
from torch import Tensor


# !ref co-def +3
@torch.library.custom_op("lab::rms_norm", mutates_args=())
def rms_norm_op(x: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x * r * weight, r


# !ref co-fake +2
@rms_norm_op.register_fake
def _(x, weight, eps):
    return torch.empty_like(x), x.new_empty(*x.shape[:-1], 1)


def setup_context(ctx, inputs, output):
    x, weight, eps = inputs
    y, r = output
    # !ref co-nondiff
    ctx.mark_non_differentiable(r)
    ctx.save_for_backward(x, weight, r)


# !ref co-back
def backward(ctx, grad_y, grad_r):
    x, weight, r = ctx.saved_tensors
    n = x.shape[-1]
    dx = dw = None
    if ctx.needs_input_grad[0]:
        gw = grad_y * weight
        s = (gw * x).sum(-1, keepdim=True)
        dx = gw * r - x * (r.pow(3) * s / n)
    if ctx.needs_input_grad[1]:
        dw = (grad_y * x * r).reshape(-1, n).sum(0)
    return dx, dw, None


rms_norm_op.register_autograd(backward, setup_context=setup_context)


# !ref co-wrap +2
def rms_norm(x, weight, eps=1e-5):
    y, _ = rms_norm_op(x, weight, eps)
    return y
```

**说明**：

- [`custom_op` 从类型标注推出 schema](#co-def)，`mutates_args=()` 声明它不原地修改任何参数。函数体这里用的是原语，换成调用外部 kernel 也一样，PyTorch 不看里面；
- 算子[返回两个张量](#co-def)，多出来的 `r` 是为了让 `setup_context` 拿得到它。模型代码通过[外面包的一层 `rms_norm`](#co-wrap) 调用，只拿 `y`；
- [`mark_non_differentiable(r)`](#co-nondiff) 声明 `r` 这个输出不参与求导：它只是留给反向的，没有人会对它求梯度；
- 算子有两个输出，[`backward` 就有两个梯度参数](#co-back)。`grad_r` 不用；
- [`register_fake`](#co-fake) 给编译器一个只推形状的实现，和反向无关，但没有它这个算子在 `torch.compile` 下不能用（见[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)讲 Fake 实现的一节）；
- 反向的函数体和 Function 版一字不差。两种方式的区别不在公式，在这个算子对 PyTorch 的其余部分是什么：Function 版只是一段 Python，这一版有名字（`torch.ops.lab.rms_norm`）、有 schema、能被 `opcheck` 检查。

### 4. 在四个数上核对，再跑 `gradcheck`

先用第二章的四个数看三个版本是否给出手算的梯度，再用 `gradcheck` 在随机输入上查：

```python title="rmsnorm_backward.py：核对与 gradcheck"
eps = 1e-5
x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float64, requires_grad=True)
w = torch.tensor([1.0, 0.5, 1.7, 1.0], dtype=torch.float64, requires_grad=True)
g = torch.tensor([[1.0, 0.0, -1.0, 2.0]], dtype=torch.float64)
for name, fn in (("(a) 原语版", rms_norm_primitives), ("(b) Function 版", RMSNormFn.apply)):
    x.grad = w.grad = None
    y = fn(x, w, eps)
    # !ref gc-backward
    y.backward(g)
    print(name)
    print("  y      ", [round(v, 6) for v in y.detach().flatten().tolist()])
    print("  x.grad ", [round(v, 6) for v in x.grad.flatten().tolist()])
    print("  w.grad ", [round(v, 6) for v in w.grad.tolist()])

torch.manual_seed(0)
xs = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
ws = torch.randn(4, dtype=torch.float64, requires_grad=True)
# !ref gc-check
ok = torch.autograd.gradcheck(lambda a, b: RMSNormFn.apply(a, b, eps), (xs, ws))
print("gradcheck (b)：", ok)
```

在一台 Intel Mac、PyTorch 2.2.2（CPU）上的输出：

```text title="rmsnorm_backward.py 在 PyTorch 2.2.2 CPU 上的输出（前 10 行）"
(a) 原语版
  y       [0.365148, 0.365148, 1.862255, 1.460593]
  x.grad  [0.317679, -0.094938, -0.763159, 0.540419]
  w.grad  [0.365148, 0.0, -1.095444, 2.921185]
(b) Function 版
  y       [0.365148, 0.365148, 1.862255, 1.460593]
  x.grad  [0.317679, -0.094938, -0.763159, 0.540419]
  w.grad  [0.365148, 0.0, -1.095444, 2.921185]
有限差分 dL/dx[0]：(1.42439535 - 1.42375999) / 0.002 = 0.317679
gradcheck (b)： True
```

**说明**：

- [`y.backward(g)`](#gc-backward) 把 `g` 作为损失对 `y` 的梯度传进去，等价于对 $$L = \sum g_i y_i$$ 求导。两个版本的 `y`、`x.grad`、`w.grad` 逐位相同，等于第二章第 3 节手算的 `[0.365148, 0.365148, 1.862255, 1.460593]`、`[0.317679, -0.094938, -0.763159, 0.540419]` 和 `[0.365148, 0, -1.095444, 2.921185]`；
- 「有限差分」一行是脚本把第二章第 4 节的算式照做了一遍（上面的代码块没有贴这几行）：`x[0]` 加减 0.001 各做一次前向，两个损失和差商与那一节手算的 1.42439535、1.42375999、0.317679 相同；
- [`gradcheck`](#gc-check) 的输入必须是 float64、`requires_grad=True`。它对 `xs` 的 12 个元素、`ws` 的 4 个元素各做一次第二章第 4 节那样的差分，和 `backward` 算出的雅可比矩阵逐元素比，全部通过返回 `True`（输出的最后一行），否则抛 `GradcheckError`；
- `eps` 不是张量，用 `lambda` 把它固定住，`gradcheck` 只对张量参数求导；
- custom_op 版的检查在 `rmsnorm_custom_op.py` 里，写法相同：`gradcheck(lambda a, b: rms_norm(a, b, eps), (xs, ws))`。

`torch.library.custom_op` 从 PyTorch 2.4 起才有，`rmsnorm_custom_op.py` 是在 Linux、PyTorch 2.14.0（CPU）上跑的：

```text title="rmsnorm_custom_op.py 在 PyTorch 2.14.0 CPU 上的输出（前 8 行）"
(c) custom_op 版
  x.grad  [0.317679, -0.094938, -0.763159, 0.540419]
  w.grad  [0.365148, 0.0, -1.095444, 2.921185]
gradcheck (c)： True
opcheck test_schema: SUCCESS
opcheck test_autograd_registration: SUCCESS
opcheck test_faketensor: SUCCESS
opcheck test_aot_dispatch_dynamic: SUCCESS
```

**说明**：

- 它的 `backward` 和 Function 版逐行相同，四个数上的 `x.grad`、`w.grad` 和上面两个版本逐位相同，`gradcheck (c)` 也是 `True`；
- `opcheck` 的四项全部是 `SUCCESS`。四项各查什么见第八章第 2 节。

### 5. 三个版本各保存什么

节点保存的张量可以直接从图上读出来：从输出的 `grad_fn` 出发，沿 `next_functions` 走遍整张图。

```python title="rmsnorm_backward.py：遍历图，列出每个节点保存的张量"
def saved_tensors_of(node):
    found = []
    # !ref st-custom +1
    if hasattr(node, "saved_tensors"):
        found += [(f"saved_tensors[{i}]", t) for i, t in enumerate(node.saved_tensors)]
    # !ref st-builtin +5
    for name in dir(node):
        if name.startswith("_saved_"):
            value = getattr(node, name)
            if isinstance(value, torch.Tensor):
                found.append((name, value))
    return found


def report(title, out):
    seen, queue, storages, count = set(), [out.grad_fn], {}, 0
    print(f"== {title}")
    while queue:
        node = queue.pop(0)
        if node is None or node in seen:
            continue
        seen.add(node)
        for name, t in saved_tensors_of(node):
            count += 1
            # !ref st-storage +1
            storage = t.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
            kind, shape = type(node).__name__, str(tuple(t.shape))
            print(f"  {kind:<20} {name:<18} {shape:<9} {storage.nbytes():>5} B")
        # !ref st-next
        queue.extend(fn for fn, _ in node.next_functions)
    total = sum(storages.values())
    print(f"  节点 {len(seen)} 个，保存的张量 {count} 个，不同的存储 {len(storages)} 块，共 {total} B")


xf = torch.randn(8, 16, requires_grad=True)
wf = torch.randn(16, requires_grad=True)
report("(a) 原语版", rms_norm_primitives(xf, wf, eps))
report("(b) Function 版", RMSNormFn.apply(xf, wf, eps))
```

同一次运行输出的后半段（PyTorch 2.2.2，CPU）：

```text title="rmsnorm_backward.py 在 PyTorch 2.2.2 CPU 上的输出（第 11 行起）"
== (a) 原语版
  MulBackward0         _saved_other       (16,)        64 B
  MulBackward0         _saved_self        (8, 16)     512 B
  MulBackward0         _saved_other       (8, 1)       32 B
  MulBackward0         _saved_self        (8, 16)     512 B
  RsqrtBackward0       _saved_result      (8, 1)       32 B
  PowBackward0         _saved_self        (8, 16)     512 B
  节点 8 个，保存的张量 6 个，不同的存储 4 块，共 1120 B
== (b) Function 版
  RMSNormFnBackward    saved_tensors[0]   (8, 16)     512 B
  RMSNormFnBackward    saved_tensors[1]   (16,)        64 B
  RMSNormFnBackward    saved_tensors[2]   (8, 1)       32 B
  节点 3 个，保存的张量 3 个，不同的存储 3 块，共 608 B
```

**说明**：

- `torch.autograd.Function` 的节点[用 `saved_tensors` 读](#st-custom)，PyTorch 自带算子的节点[读 `_saved_` 开头的属性](#st-builtin)；`_saved_exponent` 这类不是张量的属性跳过；
- 同一个张量会被几个节点各存一次，所以[按底层存储的地址去重](#st-storage)再算字节数；
- [`next_functions` 里的每一项是（节点，序号）](#st-next)，叶子对应的 `AccumulateGrad` 也会被走到，它不保存张量。

custom_op 版用同一个 `report` 函数，在 PyTorch 2.14.0（CPU）上的输出：

```text title="rmsnorm_custom_op.py 在 PyTorch 2.14.0 CPU 上的输出（第 9 行起）"
== (c) custom_op 版
  GeneratedBackwardFor_lab_rms_norm_defaultBackward saved_tensors[0]   (8, 16)     512 B
  GeneratedBackwardFor_lab_rms_norm_defaultBackward saved_tensors[1]   (16,)        64 B
  GeneratedBackwardFor_lab_rms_norm_defaultBackward saved_tensors[2]   (8, 1)       32 B
  节点 3 个，保存的张量 3 个，不同的存储 3 块，共 608 B
```

节点的类名 `GeneratedBackwardFor_lab_rms_norm_default` 是 PyTorch 替 `lab::rms_norm` 生成的那个 `autograd.Function`（第四章第 4 节）。

输入是 [8, 16] 的 float32 时，`x` 占 512 字节，`weight` 64 字节，`r`（[8, 1]）32 字节。把输出里每一行对回是哪个张量（形状 (8, 16) 的 `_saved_self` 在最后一次乘法里是 `u`，在第一次乘法和 `pow` 里是 `x`），三个版本保存的是：

| 版本 | 节点数（含两个 `AccumulateGrad`） | 保存的张量 | 不同的存储 | 字节数 |
|---|---:|---|---|---:|
| (a) 原语版 | 8 | `u`、`w`（最后一次乘法）<br/>`x`、`r`（第一次乘法）<br/>`r`（`rsqrt`）<br/>`x`（`pow`） | `x`、`w`、`r`、`u` | 1120 |
| (b) Function 版 | 3 | `x`、`w`、`r` | `x`、`w`、`r` | 608 |
| (c) custom_op 版 | 3 | `x`、`w`、`r` | `x`、`w`、`r` | 608 |

Table: 三个版本在 [8, 16] 的 float32 输入上保存的张量（三行的数字都来自上面的运行输出）

差的 512 字节就是 `u = x * r`，和输入一样大。换到 Llama 3 8B 的一层、一个 8192 token 的序列（隐藏维度 4096，bf16）：`x` 是 $$8192 \times 4096 \times 2$$ 字节 = 64 MiB，原语版每个 RMSNorm 多存 64 MiB；每层两个 RMSNorm、32 层，一共多 4 GiB。`x` 自己本来就在（它是上一个算子的输出），`r` 只有 $$8192 \times 2$$ 字节 = 16 KiB。

### 6. Triton 版：前向一个 program 算一行，留下 `rstd`

前三个版本的函数体都是 PyTorch 原语，在 GPU 上是好几个 kernel。第四章第 5 节的最后一种方式是把前向、反向各换成一个 kernel，TE 的 `nvte_rmsnorm_fwd`、`nvte_rmsnorm_bwd` 就是这样。这一节和下面两节在最小的规模上把它写一遍：前向、反向各一个 [Triton](# "tip: OpenAI 开源的 GPU kernel 语言：在 Python 里按数据块写 kernel，块内由哪个线程算哪个元素由编译器决定。本文对照 Triton 3.8.0。") kernel，再照 (c) custom_op 版的结构接成一个算子，记作 **(d) Triton 版**。脚本是 `triton_rmsnorm_fwd_bwd.py`。

Triton 的执行单位是 **program**。一次 kernel 启动开一个网格（grid）的 program，`tl.program_id(0)` 是一个 program 在网格里的编号；一个 program 对应 CUDA 的一个线程块，它一次处理一块数据（一个长度为 2 的幂的向量），块内的线程怎样分工由编译器定。`tl.arange`、`tl.load` / `tl.store` 和掩码这几个原语见[《GPU Kernel 工程（07）：Triton——块级编程与编译器的边界》的「四个原语」一节](/triton-block-level-programming.html#2-四个原语program_idarangeloadstoremask)，本节只讲 RMSNorm 用到的部分。

前向 kernel 的分工是**一个 program 算一行**：输入摊平成 [M, N]，网格开 M 个 program。下面是 kernel：

```python title="triton_rmsnorm_fwd_bwd.py：前向 kernel"
import torch
import triton
import triton.language as tl
from torch import Tensor

from rmsnorm_backward import rms_norm_primitives

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@triton.jit
def rms_fwd_kernel(X, W, Y, RSTD, stride, N, eps, BLOCK_N: tl.constexpr, ACC: tl.constexpr):
    # !ref tf-row
    row = tl.program_id(0)
    # !ref tf-mask +1
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    # !ref tf-load +1
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(ACC)
    w = tl.load(W + cols, mask=mask, other=0.0).to(ACC)
    # !ref tf-r
    r = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    # !ref tf-rstd
    tl.store(RSTD + row, r)
    # !ref tf-y
    tl.store(Y + row * stride + cols, (x * r * w).to(Y.dtype.element_ty), mask=mask)
```

**说明**：

- [每个 program 先取自己的行号](#tf-row)。参数 `X`、`W`、`Y`、`RSTD` 是四个张量第 0 个元素的地址，`stride` 是相邻两行在内存里隔几个元素（包装函数先把输入摊平成连续的 [M, N]，所以 `stride` 就是 N）；
- [`cols` 是这一行的列号 0 到 BLOCK_N − 1](#tf-mask)。`tl.arange` 要求长度是 2 的幂，所以 `BLOCK_N` 取不小于 N 的 2 的幂；N = 6 时 `BLOCK_N` = 8，`mask` 把第 6、7 列标成假；
- [读一行](#tf-load)：`X + row * stride + cols` 是这一行 BLOCK_N 个元素的地址。掩掉的两列不读，取 `other=0.0`，它们的平方是 0，不进平方和；均值除的是 N 不是 `BLOCK_N`。读进来立刻转成 `ACC`：输入是 bf16、fp16、fp32 时为 `tl.float32`，是 float64 时为 `tl.float64`（给 `gradcheck` 用；Triton 3.8.0 的 `tl.rsqrt` 接受 fp32 和 fp64 两种，`python/triton/language/math.py:167`）。`ACC` 和 `BLOCK_N` 都是 `tl.constexpr`：编译时就定下的常量，每种取值编出一份 kernel；
- [求 `r`](#tf-r) 对应 CPU 版的 `torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)`，`tl.sum(..., axis=0)` 是这一行之内的规约，交给编译器在一个线程块内做完；
- [把 `r` 写进 `RSTD` 的第 `row` 个位置](#tf-rstd)，每行一个数。它就是 (c) 版返回的第二个输出，留给反向；
- [写 `y`](#tf-y) 时转回输出的类型，`mask` 让掩掉的两列不写。

这个 kernel 一次把整行装进一个块，N 很大时寄存器装不下。Triton 3.8.0 的 LayerNorm 教程把前向写成按块循环一行（`python/tutorials/05-layer-norm.py:68-95`），包装函数里还限制一行不超过 64 KB（同文件 `:245-248`）。一行之内先规约、再逐元素写回的 kernel 怎样调快，见[《GPU Kernel 工程（04）：共享内存与 reduction》的「RMSNorm：均方在 FP32 累加」一节](/shared-memory-reduction-and-softmax.html#1-rmsnorm均方在-fp32-累加)；这里只求写对。

### 7. Triton 版的反向：`dx` 按行算，`dw` 分两步跨行求和

回到第二章第 2 节的循环。`dx` 只用本行的 `g`、`x`、`r` 和 `weight`，和前向一样，一个 program 算一行就行。`dw` 不同：每行先算 $$g_i x_i r$$，再**把所有行加起来**，CPU 版里是 `reshape(-1, n).sum(0)` 一句。到了 GPU 上，行分给了不同的 program，program 之间没有共享内存，也不能等彼此算完，这次跨行的加法要另想办法。这是 GPU 上的反向比前向多出来的难点，CPU 参考版里看不到。

常见的做法有三种：

| 做法 | 怎样把各行加起来 | 同样的输入算两次 | 谁这样做 |
|---|---|---|---|
| ① 原子加 | 每个 program 用 `tl.atomic_add` 直接加进同一个 `dw`，硬件保证不丢，先到先加 | 结果可能差在最后几位：加的先后由调度决定，浮点加法不满足结合律 | 本节脚本里只作对照（`ATOMIC=True`） |
| ② 分组缓冲区加锁 | 第 i 行加进第 i mod G 个缓冲区，靠自旋锁保证一次只有一个 program 写；第二个 kernel 把 G 个缓冲区按列加起来 | 可能不同：同一个缓冲区里各行谁先拿到锁由调度决定 | Triton 3.8.0 的 LayerNorm 教程 |
| ③ 固定分组，两步归约 | 每个 program 负责固定的一组行，在寄存器里加完，写一行部分和；第二步按列把部分和加起来 | 逐位相同：每一次加法的先后都是固定的 | TE 的 `rmsnorm_bwd`；本节的 kernel |

Table: 反向里跨行求 dw 的三种做法

②的出处：`05-layer-norm.py:153-157` 用 `row % GROUP_SIZE_M` 选缓冲区和锁，`:177-194` 是加锁、累加、解锁，`:197-221` 的 `_layer_norm_bwd_dwdb` 是第二步；`GROUP_SIZE_M` 按 N 取 64 到 256（`:267-270`）。③的出处：TE 的 `rmsnorm_bwd_tuned_kernel` 让每个线程块按跨步取行（`transformer_engine/common/normalization/rmsnorm/rmsnorm_bwd_kernels.cuh:112-114`），把 `dz * y` 累加在寄存器里的 `dzy_sum`（`:146`），最后写进 `dgamma_part`（`:186`），由另一个 kernel `rmsnorm_bwd_finalize_tuned_kernel`（`:223`）按列加起来；`dgamma_part` 的大小是「线程块数 × 列数 × fp32」（`rmsnorm_bwd_semi_cuda_kernel.cu:36-37`），线程块数取 SM 数乘每个 SM 能同时驻留的线程块数（同文件 `:28-29`）。

本节用③。7 行、N = 6、3 个 program 时，数据这样走：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：反向 kernel 的两步归约：7 行分给 3 个 program，先写部分和，再按列求和
flowchart TB
    subgraph IN["x、g、dx：#91;7, 6#93;，每个 program 连续的 3 行"]
        P0["<b>program 0</b><br/>• 第 0、1、2 行<br/>• 每行写一行 dx"]
        P1["<b>program 1</b><br/>• 第 3、4、5 行<br/>• 每行写一行 dx"]
        P2["<b>program 2</b><br/>• 第 6 行，不满 3 行<br/>• 写一行 dx"]
    end
    subgraph PART["① dw_part：#91;3, 6#93;，fp32，一个 program 一行"]
        D0["<b>dw_part 第 0 行</b><br/>• 第 0 到 2 行的 g·x·r 之和"]
        D1["<b>dw_part 第 1 行</b><br/>• 第 3 到 5 行的 g·x·r 之和"]
        D2["<b>dw_part 第 2 行</b><br/>• 第 6 行的 g·x·r"]
    end
    DW["<b>② dw：#91;6#93;</b><br/>• dw_part.sum(0)：按列把 3 行加起来<br/>• 转成 weight 的类型"]
    P0 -- "寄存器里累加，写一次" --> D0
    P1 -- "寄存器里累加，写一次" --> D1
    P2 -- "写一次" --> D2
    D0 --> DW
    D1 --> DW
    D2 --> DW
```

**说明**：

- 上面一层是反向 kernel 的网格：3 个 program，每个负责连续的 `ceil(7 / 3)` = 3 行，最后一个只剩第 6 行。每个 program 对自己的每一行算出一行 `dx` 直接写回，同时把这一行的 $$g_i x_i r$$ 加进寄存器里的 `dw_acc`；
- 中间一层是第一步的结果 `dw_part`，形状 [program 数, N]，每个 program 只写自己那一行，没有两个 program 写同一个地址，不用原子操作也不用锁；
- 最下面是第二步：按列把 3 行加起来。`dw_part` 只有 program 数那么多行（GPU 上取 SM 数，H100 SXM 是 132），比 M 小得多，用 `torch.sum` 就够；Triton 教程和 TE 都另写了一个 kernel 做这一步。

反向 kernel：

```python title="triton_rmsnorm_fwd_bwd.py：反向 kernel"
@triton.jit
def rms_bwd_kernel(DY, X, W, RSTD, DX, DW_PART, stride, M, N, ROWS_PER_PROG,
                   BLOCK_N: tl.constexpr, ACC: tl.constexpr, ATOMIC: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    # !ref tb-w +1
    w = tl.load(W + cols, mask=mask, other=0.0).to(ACC)
    dw_acc = tl.zeros([BLOCK_N], dtype=ACC)
    # !ref tb-range +1
    row_start = pid * ROWS_PER_PROG
    row_end = tl.minimum(row_start + ROWS_PER_PROG, M)
    for row in range(row_start, row_end):
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(ACC)
        g = tl.load(DY + row * stride + cols, mask=mask, other=0.0).to(ACC)
        r = tl.load(RSTD + row).to(ACC)
        # !ref tb-dx +3
        gw = g * w
        s = tl.sum(gw * x, axis=0)
        dx = gw * r - x * (r * r * r * s / N)
        tl.store(DX + row * stride + cols, dx.to(DX.dtype.element_ty), mask=mask)
        # !ref tb-acc
        dw_acc += g * x * r
    if ATOMIC:
        # !ref tb-atomic
        tl.atomic_add(DW_PART + cols, dw_acc, mask=mask)
    else:
        # !ref tb-part
        tl.store(DW_PART + pid * N + cols, dw_acc, mask=mask)
```

**说明**：

- [`weight` 和部分和](#tb-w)：`weight` 各行共用，每个 program 只读一次；`dw_acc` 是长度 `BLOCK_N` 的向量，初值 0，在寄存器里；
- [这个 program 负责的行](#tb-range)：第 `pid * ROWS_PER_PROG` 行起，最多 `ROWS_PER_PROG` 行，`tl.minimum` 让最后一个 program 不越过 M。`ROWS_PER_PROG` 由包装函数算成 `ceil(M / program 数)`；
- [对 `x` 的梯度](#tb-dx)和 (b)、(c) 版 `backward` 里的三行一一对应：`gw` 是 $$g_k w_k$$，`s` 是一行之内的规约 $$\sum g_i w_i x_i$$，`dx` 是「直接的一条」减「经过 $$r$$ 的一条」。`r` 从前向写下的 `RSTD` 里读，不重算平方和；
- [累加这一行对 `dw` 的贡献](#tb-acc)，对应 CPU 版 `(g * x * r)` 的一行。行与行之间的加法只发生在本 program 的寄存器里，先后固定；
- 循环结束后，默认[把部分和写进 `dw_part` 的第 `pid` 行](#tb-part)，这是第一步；第二步在包装函数里。`ATOMIC` 为真时改成[原子加进同一行](#tb-atomic)，就是上表的①，`dw_part` 只有一行，只用来和③对照。

选③不选①，原因有两条：

1. **确定**。同样的输入，③每次逐位相同，①不一定。`gradcheck` 会把反向算两遍，默认要求两遍的雅可比矩阵完全相等（`nondet_tol=0.0`），不相等就报「Backward is not reentrant」（PyTorch v2.14.0 的 `torch/autograd/gradcheck.py:793-818`）；用①时，只能给 `gradcheck` 放宽 `nondet_tol`。训练里要复现一次损失曲线的抖动，也要求梯度逐位可复现；
2. **不争用**。①里 P 个 program 对同一组 N 个地址做原子加，同一地址上的原子操作只能一个接一个执行（[《GPU Kernel 工程（04）》的「原子操作」一节](/shared-memory-reduction-and-softmax.html#4-原子操作什么时候用什么时候避免)）；③的第一步每个地址只写一次，代价是一块 [P, N] 的 fp32 缓冲区和第二步多读一遍它。P = 132、N = 4096 时缓冲区是 132 × 4096 × 4 字节 ≈ 2.1 MiB，和 `x` 本身（8192 个 token 时 64 MiB）比很小。

确定和[批不变](/shared-memory-reduction-and-softmax.html#十一批不变规约顺序与-batch-组成)是两回事。`dx` 每行只用本行的数，同一行放进哪个 batch 结果都一样；`dw` 本来就是整个 batch 的和，③里行怎样分组随 M 和 program 数变，换一种 batch 组成或换一张 SM 数不同的卡，`dw` 的最后几位可能不同，但同一张卡上同样的输入每次相同。

### 8. 接成 custom_op，和 CPU 参考对拍

两个 kernel 照 (c) 版的结构接成一个算子：

```python title="triton_rmsnorm_fwd_bwd.py：用 custom_op 把两个 kernel 接成一个算子"
def _acc(dtype):
    return (tl.float64, torch.float64) if dtype == torch.float64 else (tl.float32, torch.float32)


@torch.library.custom_op("lab::rms_norm_triton", mutates_args=())
def rms_norm_triton_op(x: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    N = x.shape[-1]
    x2 = x.reshape(-1, N).contiguous()
    M = x2.shape[0]
    y = torch.empty_like(x2)
    rstd = torch.empty(M, dtype=_acc(x.dtype)[1], device=x.device)
    # !ref to-launch +1
    rms_fwd_kernel[(M,)](x2, weight, y, rstd, N, N, eps,
                         BLOCK_N=triton.next_power_of_2(N), ACC=_acc(x.dtype)[0])
    return y.view(x.shape), rstd.view(*x.shape[:-1], 1)


# !ref to-fake +2
@rms_norm_triton_op.register_fake
def _(x, weight, eps):
    return x.new_empty(x.shape), x.new_empty(*x.shape[:-1], 1, dtype=_acc(x.dtype)[1])


# !ref to-bwdop +2
@torch.library.custom_op("lab::rms_norm_triton_bwd", mutates_args=())
def rms_norm_triton_bwd(dy: Tensor, x: Tensor, weight: Tensor, rstd: Tensor,
                        num_programs: int, atomic: bool = False) -> tuple[Tensor, Tensor]:
    N = x.shape[-1]
    x2 = x.reshape(-1, N).contiguous()
    # !ref to-dy
    dy2 = dy.reshape(-1, N).contiguous()
    M = x2.shape[0]
    # !ref to-grid +1
    rows_per_prog = triton.cdiv(M, num_programs)
    grid = triton.cdiv(M, rows_per_prog)
    dx = torch.empty_like(x2)
    dw_part = torch.zeros(1 if atomic else grid, N, dtype=rstd.dtype, device=x.device)
    rms_bwd_kernel[(grid,)](dy2, x2, weight, rstd, dx, dw_part, N, M, N, rows_per_prog,
                            BLOCK_N=triton.next_power_of_2(N), ACC=_acc(x.dtype)[0], ATOMIC=atomic)
    # !ref to-sum
    return dx.view(x.shape), dw_part.sum(0).to(weight.dtype)


@rms_norm_triton_bwd.register_fake
def _(dy, x, weight, rstd, num_programs, atomic=False):
    return x.new_empty(x.shape), weight.new_empty(weight.shape)


# !ref to-progs +3
def default_programs(device):
    if device.type == "cuda":
        return torch.cuda.get_device_properties(device).multi_processor_count
    return 3


def setup_context(ctx, inputs, output):
    x, weight, eps = inputs
    _, rstd = output
    ctx.mark_non_differentiable(rstd)
    ctx.save_for_backward(x, weight, rstd)


def backward(ctx, grad_y, grad_rstd):
    x, weight, rstd = ctx.saved_tensors
    # !ref to-backward
    dx, dw = rms_norm_triton_bwd(grad_y, x, weight, rstd, default_programs(x.device))
    return dx, dw, None


rms_norm_triton_op.register_autograd(backward, setup_context=setup_context)


def rms_norm_triton(x, weight, eps=1e-5):
    y, _ = rms_norm_triton_op(x, weight, eps)
    return y
```

和 (c) 版比，`setup_context`、外面包的 `rms_norm_triton`、`mark_non_differentiable` 都一样，不同的是下面几处：

| 对比项 | (c) custom_op 版 | (d) Triton 版 |
|---|---|---|
| 前向的函数体 | 原语，返回 `(x * r * weight, r)` | 分配 `y`、`rstd`，[启动前向 kernel](#to-launch)，网格 M 个 program |
| `r` 的数据类型 | 和 `x` 相同 | 累加精度：bf16、fp16、fp32 输入是 fp32，float64 输入是 float64；[Fake 实现](#to-fake)要照这个报 |
| `backward` 的函数体 | 原语写的三行公式 | [调另一个算子](#to-backward) `lab::rms_norm_triton_bwd`，里面启动反向 kernel 并做第二步求和 |
| 反向的登记 | 不用另外登记 | 反向本身[也是一个 custom_op](#to-bwdop)，有自己的 Fake 实现 |
| `needs_input_grad` | 不需要的一半不算 | `dx` 和 `dw` 部分和在同一个 kernel 里一起算，总是都算 |

Table: (c) custom_op 版与 (d) Triton 版的差别

**说明**：

- 反向要单独做成算子，是第四章第 4 节说的第二条限制：`backward` 要能被编译器追踪，而 Triton kernel 的启动在追踪时拿到的是没有数据的 Fake 张量，没法直接跑。做成 custom_op 之后，编译器追踪到的是 `lab::rms_norm_triton_bwd` 这一个节点，形状由它的 Fake 实现给出；
- [传回来的梯度先变成连续的](#to-dy)：`y.sum().backward()` 这样的调用里，`g` 是一个标量 expand 出来的张量，步长是 0，kernel 按 `stride = N` 去读会读错；
- [行怎样分给 program](#to-grid)：每个 program `ceil(M / num_programs)` 行，网格再按这个数取整，不开空的 program。7 行、`num_programs` = 3 时是 3、3、1 行；`num_programs` = 4 时是 2、2、2、1 行；
- [第二步](#to-sum)：`dw_part.sum(0)` 按列求和，再转成 `weight` 的类型；
- [program 数](#to-progs)：GPU 上取 SM 个数；CPU 上的解释器取 3，让 7 行分不均；
- `eps` 是 Python 的 `float`，Triton 把这类参数按 fp32 标量传进 kernel（`python/src/specialize.cc:387`），float64 那条路径里的 `eps` 因此有约 $$2.5 \times 10^{-14}$$ 的舍入。它对 `gradcheck` 没有影响（差分和反向用的是同一个函数），和 CPU 参考对拍时容忍度取 1e-10 而不是更小。

检查分五段，参考实现是同目录 `rmsnorm_backward.py` 的 (a) 原语版，在 CPU 上用 float64、autograd 求梯度，和本文的公式互不依赖：

```python title="triton_rmsnorm_fwd_bwd.py：对拍、gradcheck、opcheck 与两种归约的对照"
def grads(fn, x, w, g, eps):
    x = x.detach().clone().requires_grad_(True)
    w = w.detach().clone().requires_grad_(True)
    y = fn(x, w, eps)
    y.backward(g)
    return y.detach(), x.grad, w.grad


def main():
    eps = 1e-5
    f64 = dict(dtype=torch.float64, device=DEVICE)
    print("device:", DEVICE)

    # !ref tc-toy +6
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], **f64)
    w = torch.tensor([1.0, 0.5, 1.7, 1.0], **f64)
    g = torch.tensor([[1.0, 0.0, -1.0, 2.0]], **f64)
    y, dx, dw = grads(rms_norm_triton, x, w, g, eps)
    print("(d) Triton 版")
    print("  y      ", [round(v, 6) for v in y.flatten().tolist()])
    print("  x.grad ", [round(v, 6) for v in dx.flatten().tolist()])
    print("  w.grad ", [round(v, 6) for v in dw.tolist()])

    torch.manual_seed(0)
    # !ref tc-shapes
    for shape in [(7, 6), (5, 20), (2, 3, 33)]:
        for dtype in (torch.float64, torch.float32):
            x = torch.randn(shape, dtype=dtype, device=DEVICE)
            w = torch.randn(shape[-1], dtype=dtype, device=DEVICE)
            g = torch.randn(shape, dtype=dtype, device=DEVICE)
            got = grads(rms_norm_triton, x, w, g, eps)
            ref = grads(rms_norm_primitives, *(t.cpu().double() for t in (x, w, g)), eps)
            tol = 1e-10 if dtype == torch.float64 else 1e-5
            errs = [(a.cpu().double() - b).abs().max().item() for a, b in zip(got, ref)]
            ok = all(torch.allclose(a.cpu().double(), b, atol=tol, rtol=tol) for a, b in zip(got, ref))
            name = str(dtype).replace("torch.", "")
            print(f"  {str(shape):<11} {name:<8} max|Δ| y {errs[0]:.1e}  dx {errs[1]:.1e}"
                  f"  dw {errs[2]:.1e}  allclose {ok}")

    x = torch.randn(7, 6, **f64)
    w = torch.randn(6, **f64)
    g = torch.randn(7, 6, **f64)
    _, rstd = rms_norm_triton_op(x, w, eps)
    _, ref_dx, ref_dw = grads(rms_norm_primitives, x.cpu(), w.cpu(), g.cpu(), eps)
    # !ref tc-progs
    for p in (1, 3, 4):
        dx, dw = rms_norm_triton_bwd(g, x, w, rstd, p)
        print(f"  num_programs={p}  max|Δ| dx {(dx.cpu() - ref_dx).abs().max().item():.1e}"
              f"  dw {(dw.cpu() - ref_dw).abs().max().item():.1e}")

    xs = torch.randn(3, 5, **f64, requires_grad=True)
    ws = torch.randn(5, **f64, requires_grad=True)
    # !ref tc-gradcheck
    check = torch.autograd.gradcheck(lambda a, b: rms_norm_triton(a, b, eps), (xs, ws))
    print("gradcheck (d)：", check)
    xf = torch.randn(7, 6, device=DEVICE, requires_grad=True)
    wf = torch.randn(6, device=DEVICE, requires_grad=True)
    # !ref tc-opcheck +1
    for name, status in torch.library.opcheck(rms_norm_triton_op, (xf, wf, eps),
                                              raise_exception=False).items():
        print(f"opcheck {name}: {status}")

    x = torch.randn(512, 1000, device=DEVICE)
    w = torch.randn(1000, device=DEVICE)
    g = torch.randn(512, 1000, device=DEVICE)
    _, rstd = rms_norm_triton_op(x, w, eps)
    p = default_programs(x.device)
    # !ref tc-atomic +5
    for atomic in (False, True):
        dw1 = rms_norm_triton_bwd(g, x, w, rstd, p, atomic)[1]
        dw2 = rms_norm_triton_bwd(g, x, w, rstd, p, atomic)[1]
        label = "atomic_add" if atomic else "两步归约 "
        print(f"  {label} programs={p}  两次 dw 逐位相同 {torch.equal(dw1, dw2)}")


if __name__ == "__main__":
    main()
```

**说明**：

1. [第二章的四个数](#tc-toy)：`y`、`x.grad`、`w.grad` 应当和第 4 节 (a)、(b)、(c) 三个版本打印的数相同；
2. [三种形状、两种精度和 CPU 参考对拍](#tc-shapes)：N = 6、20、33 都不是 2 的幂，掩码要起作用；`(2, 3, 33)` 是三维输入，检查摊平成 [6, 33] 再还原形状的那几行。每组打印 `y`、`dx`、`dw` 三者的最大绝对误差和 `torch.allclose` 的结果，float32 的容忍度是 1e-5；
3. [直接调反向算子，把 7 行分给 1、3、4 个 program](#tc-progs)：3 个时最后一个 program 只有 1 行，4 个时是 2、2、2、1 行，`dw` 的误差不应随分法变大；
4. [`gradcheck`](#tc-gradcheck) 用 float64，走的是 `ACC = tl.float64` 的那份 kernel，它同时把反向算两遍比较（上面第 1 条理由）；[`opcheck`](#tc-opcheck) 查前向算子的四项登记，`test_aot_dispatch_dynamic` 会在编译路径里调到 `lab::rms_norm_triton_bwd`；
5. [③和①各算两遍 `dw`，看是否逐位相同](#tc-atomic)：[512, 1000] 的 float32，program 数取 GPU 的 SM 数。在 `TRITON_INTERPRET=1` 下，解释器按网格顺序一个接一个地跑 program（`python/triton/runtime/interpreter.py:1409-1411`），原子加的先后也是固定的，两行都会是 `True`；①的不确定只在真 GPU 上才可能出现。

运行方式：有 NVIDIA GPU 时 `python triton_rmsnorm_fwd_bwd.py`；没有 GPU 时 `TRITON_INTERPRET=1 python triton_rmsnorm_fwd_bwd.py`，解释器在 CPU 上逐个 program 执行，默认尺寸都很小。脚本需要 PyTorch 2.4 及以上和 Triton 3.8。

```text title="triton_rmsnorm_fwd_bwd.py 在 TRITON_INTERPRET=1 下的输出（PyTorch 2.14.0 CPU、Triton 3.9.0）"
device: cpu
(d) Triton 版
  y       [0.365148, 0.365148, 1.862255, 1.460593]
  x.grad  [0.317679, -0.094938, -0.763159, 0.540419]
  w.grad  [0.365148, 0.0, -1.095444, 2.921185]
  (7, 6)      float64  max|Δ| y 0.0e+00  dx 4.4e-16  dw 4.4e-16  allclose True
  (7, 6)      float32  max|Δ| y 2.0e-07  dx 9.0e-07  dw 2.5e-07  allclose True
  (5, 20)     float64  max|Δ| y 0.0e+00  dx 1.1e-16  dw 4.4e-16  allclose True
  (5, 20)     float32  max|Δ| y 1.3e-07  dx 1.6e-07  dw 2.4e-07  allclose True
  (2, 3, 33)  float64  max|Δ| y 0.0e+00  dx 1.1e-16  dw 8.9e-16  allclose True
  (2, 3, 33)  float32  max|Δ| y 3.9e-07  dx 3.1e-07  dw 5.4e-07  allclose True
  num_programs=1  max|Δ| dx 8.9e-16  dw 8.9e-16
  num_programs=3  max|Δ| dx 8.9e-16  dw 4.4e-16
  num_programs=4  max|Δ| dx 8.9e-16  dw 4.4e-16
gradcheck (d)： True
opcheck test_schema: SUCCESS
opcheck test_autograd_registration: SUCCESS
opcheck test_faketensor: SUCCESS
opcheck test_aot_dispatch_dynamic: SUCCESS
  两步归约  programs=3  两次 dw 逐位相同 True
  atomic_add programs=3  两次 dw 逐位相同 True
```

<!-- TODO-OUTPUT: operator-development/backward-operators/triton_rmsnorm_fwd_bwd.py 在 NVIDIA GPU 上运行的最后两行（两步归约与 atomic_add 各算两遍 dw 是否逐位相同），注明 GPU 型号 -->

## 六、为反向保存的张量

### 1. 保存的是前向那块内存，原地修改会被拦下

节点保存张量时不复制数据。C++ 里每个保存的张量是一个 `SavedVariable`，它持有对原张量的引用（保存的是算子自己的输出时，持有一个共享同一块存储的浅拷贝），另外记下张量当时的**版本号**。

每个张量带一个计数器，Python 里读作 `t._version`。每做一次原地修改（`add_`、`mul_`、`copy_`、带 `out=` 的写入），计数器加 1。反向取用保存的张量时，`SavedVariable` 比较当前版本号和保存时的版本号，不一致就报错：那块内存里已经不是前向用过的值了。

| 时刻 | 发生了什么 | `y1._version` | `SiluBackward0` 记下的版本号 |
|---|---|---:|---:|
| 前向 | `y1 = x * 1` | 0 | |
| 前向 | `F.silu(y1)`：节点保存 `y1` | 0 | 0 |
| 前向之后 | `y1.add_(1)`：原地改了保存的那块内存 | 1 | 0 |
| 反向 | 节点取用 `y1`，比较两个版本号 | 1 | 0，不一致，报错 |

Table: 保存之后原地修改时版本号的变化

```python title="inplace_after_save.py：保存之后原地修改"
import torch
import torch.nn.functional as F

x = torch.tensor([1.0, -2.0], requires_grad=True)
y1 = x * 1
s = F.silu(y1) * 2
print("silu 保存时 y1._version =", y1._version)
y1.add_(1)
print("原地加 1 后 y1._version =", y1._version)
s.sum().backward()
```

在一台 Intel Mac、PyTorch 2.2.2（CPU）上的输出（省略了中间几行调用栈）：

```text title="inplace_after_save.py 在 PyTorch 2.2.2 CPU 上的输出"
silu 保存时 y1._version = 0
原地加 1 后 y1._version = 1
Traceback (most recent call last):
  ...
RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [2]], which is output 0 of AddBackward0, is at version 1; expected version 0 instead. Hint: enable anomaly detection to find the operation that failed to compute its gradient, with torch.autograd.set_detect_anomaly(True).
```

v2.14.0 里拼出这条消息的源码：

```cpp title="torch/csrc/autograd/saved_variable.cpp：SavedVariable::unpack 的版本检查（v2.14.0，节选）"
if (saved_version_ != current_version) {
  std::stringstream message;
  message
      << "one of the variables needed for gradient computation has been "
         "modified by an inplace operation: ["
      << data_.toString() << ' ';
  // ...
  if (grad_fn) {
    message << ", which is output " << output_nr_ << " of "
            << grad_fn->forward_op_name() << ',';
  }
  message << " is at version " << current_version << "; expected version "
          << saved_version_ << " instead.";
  if (!AnomalyMode::is_enabled()) {
    message << " Hint: enable anomaly detection to find the operation "
               "that failed to compute its gradient, with torch.autograd."
               "set_detect_anomaly(True, check_nan=False).";
  }
```

**说明**：

- 消息里的 `[torch.FloatTensor [2]]` 是被改的张量的类型和形状，后面是产生它的算子、当前版本号和保存时的版本号。v2.14.0 用 `forward_op_name()` 把节点名里的 `Backward0` 去掉，同样的情形会写成 `output 0 of Add`（`y1.add_(1)` 之后，`y1` 的 `grad_fn` 已经换成这次加法的节点）；提示里的调用也多了 `check_nan=False`；
- 形状往往就够定位：一层 Llama 3 8B 里，[8192, 14336] 的张量只可能是 FFN 中间那几个。要定位到行，按提示打开 `torch.autograd.set_detect_anomaly`，反向报错时会打印那个节点前向时的调用栈；
- 这段检查前面有一个条件：用了 `saved_tensors_hooks`（本章第 5 节）时不检查版本号，因为保存的已经不是原张量；
- 修法是不在原张量上改：`y1 = y1 + 1` 生成新张量。

对写算子的人，这条检查有两个后果：

1. **训练侧的算子不能原地改写别的节点保存的张量**。推理侧常见的原地写法（把归一化的结果写回输入那块内存，省一次分配）搬到训练里，只要输入被前一个节点保存着，反向就会撞上这条检查。所以训练算子默认是函数式的，输出写进新分配的张量；
2. **能不能原地改，取决于被改的张量有没有被保存**。第四章第 1 节的 `rms_norm_composite` 对 `mean` 的输出做 `add_`，是合法的，因为 `mean` 的规则不保存输出。换成对 `rsqrt` 的输出做原地修改就不行，`rsqrt` 的规则保存 `result`。

不复制让保存本身几乎不花时间，代价只有一样：那块内存从前向一直占到反向。

### 2. SwiGLU 三种写法各存多少

RMSNorm 多存的是一份 64 MiB。FFN 中间的张量更大：Llama 3 8B 的 FFN 中间维度是 14336，一个 [8192, 14336] 的 bf16 张量是 $$8192 \times 14336 \times 2$$ 字节 = 224 MiB。只算 SwiGLU 逐元素这一段：

| 写法 | 保存的张量 | 一层 | 32 层 |
|---|---|---:|---:|
| 原语：torchtitan 的 `F.silu(self.w1(x)) * self.w3(x)` | `silu` 存它的输入 `w1(x)`<br/>乘法存两个乘数 `silu(w1(x))` 和 `w3(x)` | 672 MiB | 21 GiB |
| Megatron-LM 的 `SwiGLUFunction`，bf16 保存 | 输入 `y`，[8192, 28672] bf16 | 448 MiB | 14 GiB |
| Megatron-LM 的 `SwiGLUFunction`，打开 `fp8_input_store` | `y` 的 FP8 副本，[8192, 28672]，每个元素 1 字节 | 224 MiB | 7 GiB |

Table: 三种 SwiGLU 写法为反向保存的字节数（Llama 3 8B，8192 个 token，不开重计算、不开编译；按求导规则和源码推出）

**说明**：

- 第一行的 `F.silu(self.w1(x)) * self.w3(x)` 在 `torchtitan/models/common/feed_forward.py`（v0.3.0）。三个 [8192, 14336] 张量里，`silu(w1(x))` 是前向新算出的中间结果，只因为乘法的规则要用它才被留下；
- 第二行只存一个 [8192, 28672] 的输入，大小等于两个 [8192, 14336]，`silu` 的结果在反向里重算。省的正是第一行多出的那 224 MiB；
- 「32 层」一列才是显存里的量。前向从第 1 层走到第 32 层，每层的节点都还没用过，保存的张量一层层叠上去；反向从第 32 层倒回来，每层用完才释放。**峰值在前向刚结束、反向刚开始的那一刻**；
- torchtitan 的 `llama3_8b` 配置用的是 `SelectiveAC`（逐算子决定存还是重算），这一段实际保存的比第一行少，见[《大规模训练工程（07）：千卡配置实战》讲 torchtitan 三种 AC 的一节](/thousand-gpu-configuration-and-mfu-tuning.html#3-torchutilscheckpoint-与-torchtitan-的三种-ac)。训练任务整体的显存账见[《大规模训练工程（01）：训练任务的状态解剖》](/training-state-anatomy-memory-and-mfu.html)。

### 3. 省法一：只存输入，中间结果反向时重算

`SwiGLUFunction` 和第五章的 `RMSNormFn` 用的都是这个办法：前向的中间结果不保存，反向时从保存的输入重新算出来。这里说的重算发生在一个算子**内部**，整段前向的重计算是第七章。

哪些存、哪些重算，看两个数：存它要占多少，重算它要花多少。

| 中间结果 | 存下来占多少 | 反向重算要做什么 | 各家的选择 |
|---|---|---|---|
| RMSNorm 的 $$r$$ | 每行一个数，16 KiB | 把 64 MiB 的 `x` 再读一遍，做一次规约 | 存（PyTorch、TE、本文的练习） |
| RMSNorm 的 `u = x * r` | 64 MiB | 反向公式里不出现，不需要 | 不存（原语版除外） |
| SwiGLU 的 $$\mathrm{silu}(a)$$ | 224 MiB | 对已经在读的 `a` 多算一次 sigmoid，不多读内存 | 不存（Megatron-LM） |

Table: 中间结果存还是重算

规则是：**小的、重算要多读一遍内存的，存；大的、重算只是多几次算术的，不存**。

### 4. 省法二：存低精度

Megatron-LM 的 `--activation-func-fp8-input-store` 让 `SwiGLUFunction` 保存输入的 [FP8](# "tip: 8 位浮点。这里用的 float8_e4m3fn 有 4 位指数、3 位尾数，能表示的最大值是 448，最小的正数是 2 的 -9 次方。") 副本，代码在第四章第 3 节：前向 `input.to(torch.float8_e4m3fn)`，反向转回原类型。配置检查限定它只对 SwiGLU 有效：

```python title="megatron/core/transformer/transformer_config.py：fp8_input_store 的检查（core_v0.18.0，节选）"
if self.activation_func_fp8_input_store:
    if self.activation_func != F.silu or not self.gated_linear_unit:
        raise ValueError("Storing activation input in FP8 is supported only for SwiGLU.")
```

每个元素从 2 字节变成 1 字节，一层省 224 MiB。代价有三样：

1. **精度**。转换没有缩放，按数值直接转。`float8_e4m3fn` 只有 3 位尾数，1 到 2 之间只有 8 个可表示的数，相邻两个差 0.125；绝对值超过 448 的数存不下。前向的输出仍由 bf16 的输入算出，不受影响；反向用的是量化过的输入，算出的梯度带着这份误差往前传；
2. **时间**。前向多一次转换（读 448 MiB、写 224 MiB），反向再一次（读 224 MiB、写 448 MiB）；
3. **反向时的临时内存**。反向转回 bf16 的那一刻，这一层临时多出一个 448 MiB 的张量。省下的是「从前向留到反向」这段时间里 32 层叠在一起的量。

精度一项拿 7 个数看。前 6 个在 PyTorch 2.2.2（CPU）上实际转换；第 7 个 470 超出了 FP8 的范围，按 PyTorch v2.14.0 的转换函数推出，不用 2.2.2 的结果，原因在下面「超出范围的值」一段：

![fp8_input_store 存进 ctx 的 FP8 副本与反向取回的值](/img/in-post/training-side-operators-fp8-store-toy.svg)

**说明**：

- `float8_e4m3fn` 在 1 到 2 之间相邻两个数差 0.125，2 到 4 之间差 0.25，所以普通大小的数相对误差在 3% 上下，比 bf16 自己的舍入（1 到 2 之间相邻差 1/128）大一个数量级；
- 两头更糟：0.00090 小于 FP8 最小的正数 $$2^{-9} \approx 0.00195$$ 的一半，变成 0，**误差 100%**；470 超过最大值 448，饱和成 448；
- 放大到一个矩阵看：在 [64, 512] 的随机 bf16 输入（标准差 2）上，用 FP8 副本算出的 `swiglu_back` 梯度和用 bf16 输入算的相比，相对误差（Frobenius 范数之比）是 2.9%；作为对照，只把 float32 结果舍入成 bf16 带来的误差是 0.17%（PyTorch 2.2.2 CPU 上实算）。**FP8 保存把反向的误差放大了一个数量级以上**。

**超出范围的值，CPU 和 GPU 上转出来的结果曾经不同**。超出范围的值转成 `float8_e4m3fn` 时，CUDA 端一直用 `__nv_cvt_*_to_fp8(..., __NV_SATFINITE, __NV_E4M3)` 饱和到 ±448（`aten/src/ATen/native/cuda/Copy.cu`）；CPU 端的转换函数 `fp8e4m3fn_from_fp32_value` 到 v2.13.0 才改成饱和（[PR #178817](https://github.com/pytorch/pytorch/pull/178817)），之前得到的是 NaN。在 PyTorch 2.2.2（CPU）上，470、500、−600 转出来都是 `nan`。所以在 CPU 上用 2.13 之前的 PyTorch 复现 FP8 保存的数值，会看到 GPU 上没有的 NaN；反过来，GPU 上饱和的值不会报任何错，只是悄悄变成 448。

Transformer Engine 做 FP8 训练时，线性层为反向保存的输入也是 FP8，走的是另一套：量化张量带着 scale，量化前按 scale 把数值放缩到 FP8 的范围里，不会像这里一样直接饱和或变成 0（scale 怎样定见[《FP8 训练算子：缩放系数从哪来》的「FP8 训练的 scale 算什么」](/fp8-training-operators.html#二fp8-训练的-scale-算什么)）。`fp8_input_store` 不依赖 FP8 训练，bf16 训练也能单独打开。

2.9% 是单步、单个算子的梯度误差，它能不能接受不能从这个数判断，要用收敛实验对比损失曲线。

### 5. 省法三：卸载到 CPU

第三种办法不改保存的内容，改保存的位置：前向时把要保存的张量搬到主机内存，反向用到时再搬回 GPU。

PyTorch 提供的机制是 `torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)`：在这个上下文里，每个要被保存的张量先经过 `pack_hook`，节点存的是它的返回值；反向取用时经过 `unpack_hook` 换回张量。`torch.autograd.graph.save_on_cpu()` 是现成的一对钩子，`pack_hook` 把张量搬到 CPU，`unpack_hook` 搬回原设备。

Transformer Engine v2.18 默认的卸载实现也建在这对钩子上（`transformer_engine/pytorch/cpu_offload.py`）：在每一层外面装一对钩子，这一层里被保存的张量，凡是在 GPU 上、元素数不少于 256 × 1024、不是参数、没有被标记为 `_TE_do_not_offload` 的，搬到 CPU。第四章第 5 节 TE 的 RMSNorm 在保存前调用的 `mark_activation_offload(x, rstdevs)`，和 Megatron-LM 的 `SwiGLUFunction` 给张量挂的 `activation_offloading = True`，是给旧版卸载实现（环境变量 `NVTE_CPU_OFFLOAD_V1=1` 时启用）读的标记，默认实现不看它。

这对算子意味着两件事：

1. 反向要用的张量必须经 `ctx.save_for_backward` 保存，钩子才看得到它。直接挂在 `ctx` 属性上的张量不会被卸载；
2. 代价是 CPU 和 GPU 之间的传输。448 MiB 搬一次，按 [PCIe](# "tip: CPU 与 GPU 之间的总线。Gen5 x16 的理论带宽单向约 64 GB/s。") Gen5 x16 的理论带宽（单向约 64 GB/s）估算约 7.3 ms，前向、反向各一次，所以卸载必须和计算重叠着做。

Megatron-LM 不允许卸载和重计算同时打开，`TransformerConfig` 里的检查是「CPU offloading does not work when activation recomputation is enabled」。

### 6. 几种省法的账

以 Llama 3 8B 一层的 SwiGLU 为例（8192 个 token，bf16），基准是原语写法的 672 MiB：

| 做法 | 这一段保存 | 比基准省 | 多花的时间（一层） | 别的代价 |
|---|---:|---:|---|---|
| 原语写法 | 672 MiB | 0 | 无 | 无 |
| 只存输入（`SwiGLUFunction`） | 448 MiB | 224 MiB | 反向多算一次 sigmoid，不多读内存 | 反向要自己写、自己测 |
| 只存输入，再转 FP8 | 224 MiB | 448 MiB | 两次类型转换，各读写 672 MiB，各约 0.21 ms | 反向梯度带量化误差（本章第 4 节实测 2.9%）<br/>反向时临时多 448 MiB |
| 只存输入，再卸载到 CPU | GPU 上 0 | 672 MiB | 前向、反向各搬 448 MiB，各约 7.3 ms | 占主机内存<br/>要和计算重叠<br/>和重计算互斥 |
| 重算整个 MLP（第七章） | 0（只留 MLP 的输入） | 672 MiB 以上 | 两个线性层再跑一遍，约 2.9 ms | 这一段必须能重放 |

Table: SwiGLU 一段的几种省法（Llama 3 8B，8192 个 token）

**数字的来源**：

- 字节数：张量形状乘每个元素的字节数，见本章第 2 节；
- 0.21 ms：672 MiB 除以 H100 的显存带宽 3.35 TB/s，是只算访存的下限；
- 7.3 ms：448 MiB 除以 PCIe Gen5 x16 的理论带宽，单向约 64 GB/s，也是下限；
- 2.9 ms：两个线性层的浮点运算量 $$2 \times 8192 \times 4096 \times 28672 + 2 \times 8192 \times 14336 \times 4096 \approx 2.89 \times 10^{12}$$，除以 H100 的 bf16 峰值 989 TFLOPS，是下限。

这些时间都是按硬件峰值算的估计，不是实测。用它们排序够了：转 FP8 最便宜但动了数值，卸载最贵，重算居中但对算子有要求。

## 七、重计算：被重算的一段要能重放

### 1. 重计算是什么

**重计算**（activation checkpointing）把「存」换成「再算一遍」：前向时某一段只留下它的输入，段内所有节点都不保存张量；反向走到这一段时，用留下的输入把这一段的前向重跑一遍，重新得到节点要用的张量，再接着做反向。

代价是这一段的前向多算一次；省下的是这一段全部保存的张量从前向活到反向的那段显存。训练系统层面怎样选重算哪些层、对吞吐的影响，见[《大规模训练工程（07）：千卡配置实战》的「激活重计算与 offload」一章](/thousand-gpu-configuration-and-mfu-tuning.html#四激活重计算与-offload)。这里只讲它对算子提出的要求。

### 2. `torch.utils.checkpoint` 的用法与实现

用法是把一段前向包进 `checkpoint`：

```python title="torch.utils.checkpoint 的用法"
from torch.utils.checkpoint import checkpoint

# 不重算
h = block(x)
# 重算：block 里的节点不保存张量，反向时用 x 把 block 再跑一遍
h = checkpoint(block, x, use_reentrant=False)
```

v2.14.0 的 `checkpoint` 有两套实现，由 `use_reentrant` 选。不传这个参数时会发出警告并按 `True` 处理；文档推荐显式传 `False`。

| 参数 | 默认值 | 含义 |
|---|---|---|
| `use_reentrant` | 不传时警告并取 `True` | `False` 用下面讲的钩子实现；`True` 用一个 `torch.autograd.Function` 把整段包起来，在它的 `backward` 里再调用一次 `torch.autograd.backward` |
| `preserve_rng_state` | `True` | 前向时记下随机数生成器的状态，重算前恢复 |
| `determinism_check` | `"default"` | 重算出的张量和第一遍比什么。默认比形状、数据类型、设备；`"none"` 不比 |
| `context_fn` | 空 | 返回两个上下文管理器，分别套在第一遍前向和重算外面。逐算子决定存或重算的 `create_selective_checkpoint_contexts` 从这里接入 |
| `early_stop` | `True` | 重算到拿齐需要的张量就停，不把整段跑完 |

Table: torch.utils.checkpoint.checkpoint 的主要参数（PyTorch v2.14.0）

`use_reentrant=False` 的实现建在上一章的 `saved_tensors_hooks` 上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：use_reentrant=False 时 checkpoint 的前向与反向
flowchart TB
    F1["<b>进入 checkpoint</b><br/>• 记下 CPU 与当前设备的 RNG 状态、autocast 设置<br/>• 把这一段的输入存进 _CheckpointFrame"]
    F2["<b>第一遍前向，套着 _checkpoint_hook</b><br/>• 段内算子照常建节点<br/>• 每个要保存的张量经 pack_hook，换成一个空的 _Holder<br/>• 只记下它的形状、数据类型、设备"]
    F3["<b>段外继续前向、开始反向</b><br/>• 段内的节点都在，只是没有张量"]
    B1["<b>反向走到段内第一个节点</b><br/>• 它取用保存的张量，触发 unpack_hook<br/>• 发现这一段还没重算"]
    B2["<b>recompute_fn：重算</b><br/>• fork_rng 里把 RNG 状态设回第一遍开始时的值<br/>• 套着 _recomputation_hook 把这一段再跑一遍<br/>• 每个要保存的张量按顺序放进 frame.recomputed<br/>• 拿齐了就抛 _StopRecomputationError 停下"]
    B3["<b>check_recomputed_tensors_match</b><br/>• 两遍保存的张量个数要相同<br/>• 逐个比形状、数据类型、设备"]
    B4["<b>段内的节点依次反向</b><br/>• 每次取用从 frame.recomputed 里拿对应的那个<br/>• 拿过一次就清掉"]
    F1 --> F2 --> F3 --> B1 --> B2 --> B3 --> B4
```

第一遍前向的钩子很短：

```python title="torch/utils/checkpoint.py：_checkpoint_hook 的 pack_hook（v2.14.0，节选）"
def pack_hook(x):
    # See Rule 4 above
    holder = _Holder()
    frame.weak_holders.append(weakref.ref(holder))
    # Save metadata to detect non-determinism
    if frame.metadata_fn is not None:
        with torch.no_grad():
            frame.x_metadatas.append(frame.metadata_fn(x))
    return holder
```

**说明**：

- 节点以为自己保存了张量，实际存的是 `pack_hook` 返回的 `_Holder`，原张量没有被任何人引用，前向一过就释放；
- 重算时，第 $$k$$ 个被保存的张量对应第一遍的第 $$k$$ 个 `_Holder`。**两遍前向必须以相同的顺序保存相同个数的张量**，否则对不上，报「A different number of tensors was saved during the original forward and recomputation」；
- `frame.metadata_fn` 默认只取形状、数据类型和设备（`_default_meta_extractor`）。**默认的检查不比数值**：两遍算出的数不同，只要形状相同就不报错。

重算时恢复随机数状态的代码：

```python title="torch/utils/checkpoint.py：recompute_fn 恢复 RNG 状态（v2.14.0，节选）"
def recompute_fn(*args) -> None:
    rng_devices = []
    if preserve_rng_state and had_device_in_fwd:
        rng_devices = fwd_devices
    # !ref ck-fork +2
    with torch.random.fork_rng(
        devices=rng_devices, enabled=preserve_rng_state, device_type=device_type
    ):
        # !ref ck-set +3
        if preserve_rng_state:
            torch.set_rng_state(fwd_cpu_state)
            if had_device_in_fwd:
                set_device_states(fwd_devices, fwd_device_states, device_type=device_type)
        # ...
        fn(*args, **kwargs)
```

节选省略了 autocast、设备上下文等几个上下文管理器。

**说明**：

- [`fork_rng`](#ck-fork) 进入时记下当前的状态，退出时恢复：重算消耗的随机数不影响重算之后的代码；
- 进入之后[把状态设回第一遍开始时的值](#ck-set)，重算消耗的随机数就和第一遍相同。恢复的是 **CPU 的全局生成器和输入所在设备的默认生成器**。

### 3. 对算子的三条要求

重算把一段前向执行两遍，并且假定两遍给出同样的结果。段内的算子要让这个假定成立：

| 要求 | 违反时会怎样 | `torch.utils.checkpoint` 管到哪里 |
|---|---|---|
| 随机数从全局默认生成器取 | 两遍的随机数不同，如 dropout 丢掉的位置不同，梯度对应的是另一个网络 | 恢复 CPU 与当前设备的默认生成器；算子自建的 `torch.Generator`、框架自管的命名状态不恢复 |
| 前向不能有只该发生一次的副作用 | 副作用发生两次：BatchNorm 的滑动统计量被更新两次，计数器多加一次；用到会随时间变的状态时，两遍读到的值不同 | 不管 |
| 不原地修改这一段的输入，也不在两遍之间修改它 | 第二遍读到的输入已经不是第一遍的输入 | 段的输入作为保存的张量存着，被改后取用时触发第六章的版本检查 |

Table: 重计算对段内算子的三条要求

前两条违反时**程序不报错**：默认的检查只比形状。损失照样能算出来，只是梯度是错的。

第二条的例子：

1. BatchNorm 在训练模式下每次前向用当前批的均值、方差更新 `running_mean`、`running_var`。被重算的一段里有它，每一步就更新两次；
2. FP8 训练里，线性层量化输入用的缩放系数 scale 由前几步的统计量决定，每步前向结束时更新。重算发生在反向，那时 scale 已经是更新后的值，用它重新量化，第二遍的输入就和第一遍不同（下一节）。

### 4. Megatron-LM 与 TE 补上的两样状态

**命名的随机数状态**。Megatron-LM 里张量并行区域的 dropout 不从默认生成器取随机数（如 `dot_product_attention.py` 里的 `with tensor_parallel.get_cuda_rng_tracker().fork():`）。它用 `CudaRNGStatesTracker` 管理几个有名字的 CUDA RNG 状态（`megatron/core/tensor_parallel/random.py`）：

| 名字 | 种子 | 用途 |
|---|---|---|
| `data-parallel-rng` | `seed` | 张量并行区域之外 |
| `model-parallel-rng` | `seed + 2718 + tp_rank` | [张量并行](# "tip: Tensor Parallelism：把一层的权重切到几张卡上，各算一部分再通信合并。同一组里各卡的序号叫 tp_rank。")区域里，各卡的 dropout 要互相独立 |
| `expert-parallel-rng` | `seed + 1024 + 100 * ep_rank + etp_rank` | MoE 专家层 |

Table: Megatron-LM 的 RNG tracker 里的三个命名状态

`torch.utils.checkpoint` 不认识这些状态，所以 Megatron-LM 自己写了重计算：

```python title="megatron/core/tensor_parallel/random.py：CheckpointFunction（core_v0.18.0，节选）"
class CheckpointFunction(torch.autograd.Function):
    """Checkpoint Function

    This function is adapted from torch.utils.checkpoint with two main changes:
    1) torch.cuda.set_rng_state is replaced with `_set_cuda_rng_state`
    2) the states in the model parallel tracker are also properly tracked/set/reset.
    """

    @staticmethod
    def forward(ctx, run_function, distribute_saved_activations, *args):
        ctx.run_function = run_function
        # !ref mg-get
        ctx.rng_states = _get_all_rng_states()

        with torch.no_grad():
            outputs = run_function(*args)

        ctx.save_for_backward(*args)
        return outputs

    @staticmethod
    def backward(ctx, *args):
        inputs = ctx.saved_tensors
        with _fork_rng():
            # !ref mg-set
            _set_all_rng_states(*ctx.rng_states)

            detached_inputs = detach_variable(inputs)
            with torch.enable_grad():
                outputs = ctx.run_function(*detached_inputs)
        # ...
```

节选省略了类型标注、行内注释、`distribute_saved_activations` 的分支、`_set_checkpointing` 的调用和 `backward` 后半段。

**说明**：

- 它本身是一个 `torch.autograd.Function`：整段前向在 `no_grad` 下跑，图上只有这一个节点，保存的只有这一段的输入。这是第 2 节表里 `use_reentrant=True` 的结构；
- [`_get_all_rng_states()`](#mg-get) 返回三样：CPU 状态、默认 CUDA 状态、tracker 里全部命名状态。[重算前三样都写回](#mg-set)；
- 这给算子定了一条规矩：**Megatron-LM 里的随机算子必须从 tracker 取随机数**。自己另建生成器的算子，重算时不会被恢复。

**FP8 的 scale**。TE 在 `TransformerEngineBaseModule.prepare_forward`（`transformer_engine/pytorch/module/base.py`）里处理：

1. 第一遍前向，且打开了重计算：`copy_forward_fp8_meta_tensors_for_recompute` 把当时的 scale 等状态复制一份存起来；
2. 重算那一遍：`get_old_fp8_meta_tensors_for_recompute` 把第一遍的副本换回模块；
3. 重算结束（`end_forward`）：`restore_fp8_meta_tensors` 把更新后的值写回去。

只有 TE 知道哪次前向是「第二遍」，所以 Megatron-LM 在打开 FP8 时不用自己的 `CheckpointFunction`，改用 TE 的 `checkpoint`（`transformer_layer.py` 里按 `self.config.fp8 or self.config.fp4` 分支，经 `te_checkpoint` 调用）。FP8 的 scale 怎样产生、怎样进 checkpoint，是本系列[《融合优化器》](/fused-optimizer-operators.html)一篇的内容。

**能被重放，不只是随机数的事：任何在两遍前向之间会变的状态，都要有人在重算前换回去。**

### 5. 练习：带 dropout 的一段

下面一段「矩阵乘加 dropout」被重算。第一遍前向之后、反向之前，用 `manual_seed(123)` 模拟后面的层又消耗了随机数：

```python title="recompute_rng.py：重算时恢复与不恢复 RNG 状态"
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

torch.manual_seed(0)
w = torch.randn(8, 8, requires_grad=True)
x = torch.randn(4, 8)


def block(x):
    return F.dropout(x @ w, p=0.5, training=True)


def grad_of_w(recompute, preserve_rng_state=True):
    w.grad = None
    torch.manual_seed(42)
    if recompute:
        out = checkpoint(block, x, use_reentrant=False,
                         preserve_rng_state=preserve_rng_state)
    else:
        out = block(x)
    torch.manual_seed(123)          # 后面的层又用了随机数
    out.sum().backward()
    return w.grad.clone()


ref = grad_of_w(recompute=False)
print("恢复 RNG 状态：", (grad_of_w(True, True) - ref).abs().max().item())
print("不恢复 RNG 状态：", (grad_of_w(True, False) - ref).abs().max().item())
```

在一台 Intel Mac、PyTorch 2.2.2（CPU）上的输出：

```text title="recompute_rng.py 在 PyTorch 2.2.2 CPU 上的输出"
恢复 RNG 状态： 0.0
不恢复 RNG 状态： 6.444975852966309
```

**说明**：

- `ref` 是不重算时 `w` 的梯度。三次调用都在段前设同一个种子 42，所以第一遍前向的 dropout 掩码三次相同；
- 恢复状态时，重算用的掩码和第一遍相同，`w` 的梯度和不重算时逐位相等；
- 不恢复时，重算用的是 `manual_seed(123)` 之后的状态，掩码换了一批，梯度最大差 6.44。两遍 dropout 的输出形状相同，`determinism_check` 查不出来，程序正常结束；
- 这也是验收一个随机算子能否被重算的办法：**同一个种子，开、关重计算各跑一次，比较梯度**。

## 八、验收与接进训练框架

一个带反向的算子要过三类检查，各查一样东西：

| 检查 | 查什么 | 不查什么 |
|---|---|---|
| `gradcheck` / `gradgradcheck` | 反向公式和前向在数学上对得上 | kernel 在 bf16 下的数值、登记是否合规 |
| `opcheck` | 算子的登记是否合规，编译后的结果与梯度是否和不编译时一致 | 公式本身对不对 |
| 数值比对 | 融合 kernel 的输出和参考实现在容忍度内一致 | 见[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html) |

Table: 带反向的算子的三类检查

### 1. `gradcheck` 与 `gradgradcheck`

`torch.autograd.gradcheck(func, inputs)` 的做法是第二章第 4 节的有限差分：对每个需要梯度的输入的每个元素，加减 `eps` 各做一次前向，得到数值雅可比矩阵；再用反向算出解析雅可比矩阵；两者用 `torch.allclose` 比。

| 参数 | 默认值 | 含义 |
|---|---|---|
| `eps` | `1e-6` | 差分的步长 $$h$$ |
| `atol` | `1e-5` | 绝对容忍度 |
| `rtol` | `1e-3` | 相对容忍度。判定是 $$\lvert a - n \rvert \le \text{atol} + \text{rtol} \cdot \lvert n \rvert$$，$$a$$ 是解析值，$$n$$ 是数值 |
| `raise_exception` | `True` | 不通过时抛 `GradcheckError`，否则返回 `False` |
| `nondet_tol` | `0.0` | 同样的输入算两次反向，结果允许差多少。有不确定性的 kernel（如用原子加跨行求和，见第五章第 7 节）要放宽 |
| `fast_mode` | `False` | 不逐元素差分，改用随机方向各差分一次，大输入时快得多 |

Table: torch.autograd.gradcheck 的主要参数（PyTorch v2.14.0）

用它时的三条规矩：

1. **输入用 float64**。步长 $$10^{-6}$$ 的差分在 float32 里大半被舍入掉，bf16 里完全看不见。输入不是双精度时 `gradcheck` 会给出警告，写着「This check will likely fail if all the inputs are not of double precision floating point or complex」。所以带反向的算子至少要有一条能在 float64 上跑的路径，哪怕生产里只用 bf16；
2. **形状要小**。每个输入元素要两次前向，[3, 4] 的 `x` 加 [4] 的 `weight` 是 32 次前向。形状里要包含会出错的情形：多行（检查 `weight` 的梯度有没有跨行相加）、不止一个需要梯度的输入；
3. **避开不可导的点**。差分跨过 `relu` 在 0 处的折点时，数值导数没有意义。随机输入一般碰不到，手工构造的输入要留意。

`gradcheck` 查的是公式。第二章提到的「漏掉经过 $$r$$ 的那一条」，前向完全正常，训练也照样跑，损失只是降得慢，从曲线上很难看出来；`gradcheck` 会在第一个元素上就报 `Jacobian mismatch for output 0 with respect to input 0`，并打印两个雅可比矩阵。

`torch.autograd.gradgradcheck` 用同样的办法查二阶导：对反向再求一次导，和数值结果比，默认参数相同。只有模型用到二阶导（梯度惩罚、某些元学习方法）时才需要过它。第五章的 Function 版加了 `@once_differentiable`，对它跑 `gradgradcheck` 会直接报错，这是预期的：它声明了自己不支持。

### 2. `opcheck` 的两项

`torch.library.opcheck` 检查 `custom_op` 的登记，默认跑四项（[《无状态小算子——RMSNorm、激活与 RoPE》的「模型层的比对与 _C::rms_norm 的 opcheck」一节](/stateless-operators-rmsnorm-activation-and-rope.html#1-模型层的比对与-_crms_norm-的-opcheck)讲了全部四项）。和反向有关的是两项：

| 检查项 | 做什么 | 挡住的错 |
|---|---|---|
| `test_autograd_registration` | 把 autograd 的兜底行为关掉，直接调用算子，看输出是否带着梯度信息。只有在后端键（CPU、CUDA）的实现里用了可求导的 PyTorch 运算或 `autograd.Function`，才会出现这种情况 | 反向没有登记在 Autograd 键上，而是「碰巧」从实现内部漏出来。这样的算子在换设备、开编译后行为会变 |
| `test_aot_dispatch_dynamic` | 把算子放进编译路径跑一遍，比较编译前后的输出；输入需要梯度时也比较梯度。同时检查反向能不能被追踪 | `setup_context` 或 `backward` 里有编译器追踪不了的操作；编译后的梯度和不编译时不一致 |

Table: opcheck 里和反向有关的两项（PyTorch v2.14.0）

第一项对输入有要求：没有任何输入 `requires_grad=True` 时它无法检查，会直接报错，所以给 `opcheck` 的样例输入里要有需要梯度的张量。

`opcheck` 的文档里有一段警告，说明它和 `gradcheck` 的分工：`opcheck` 查的是 `torch.library` 的 API 用得对不对，`gradcheck` 查的是求导公式在数学上对不对，支持求导的自定义算子两个都要跑。

第五章 custom_op 版的检查：

```python title="rmsnorm_custom_op.py：opcheck"
xf = torch.randn(8, 16, requires_grad=True)
wf = torch.randn(16, requires_grad=True)
results = torch.library.opcheck(rms_norm_op, (xf, wf, eps), raise_exception=False)
for name, status in results.items():
    print(f"opcheck {name}: {status}")
```

四项的输出在第五章第 4 节，全部是 `SUCCESS`。

### 3. 和编译的关系

打开 `torch.compile` 训练时，[AOTAutograd](# "tip: torch.compile 里负责训练的一层：在抓到的前向图上追踪出对应的反向图，合成一张联合图，再切成前向、反向两张图交给后端编译。") 把前向和反向追踪成一张联合图，再切成两半，哪些中间结果保存、哪些在反向里重算由切分器决定，机制见[《PyTorch 深度实践（08）：编译执行与图优化》的「中端：AOTAutograd 变换」一章](/pytorch-compilation-and-graph-optimization.html#四中端aotautograd-变换)。这时原语版的「多存一份 `u`」由编译器处理，而 `custom_op` 对编译器不透明，存什么仍然是 `setup_context` 说了算。

`custom_op` 登记过 schema 和反向，所以能整个进编译图，不会把图打断。拿第五章的 custom_op 版验证：

```python title="rmsnorm_custom_op.py：torch.compile 下的前向、反向与图中断数（python rmsnorm_custom_op.py --compile）"
torch.manual_seed(0)
x0, w0, g0 = torch.randn(8, 16), torch.randn(16), torch.randn(8, 16)

xe, we = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
ye = rms_norm(xe, we, eps)
ye.backward(g0)                                  # eager 的结果当基准

# !ref cc-compile
compiled = torch.compile(rms_norm, fullgraph=True)
xc, wc = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
yc = compiled(xc, wc, eps)
yc.backward(g0)

# !ref cc-explain
exp = torch._dynamo.explain(rms_norm)(
    x0.clone().requires_grad_(True), w0.clone().requires_grad_(True), eps
)
print(f"graph_count       : {exp.graph_count}")
print(f"graph_break_count : {exp.graph_break_count}")
print(f"graph_ops         : {[[str(n.target) for n in g.graph.nodes if n.op == 'call_function'] for g in exp.graphs]}")
print(f"y      max diff   : {(yc - ye).abs().max().item():.3e}")
print(f"x.grad max diff   : {(xc.grad - xe.grad).abs().max().item():.3e}")
print(f"w.grad max diff   : {(wc.grad - we.grad).abs().max().item():.3e}")
```

```text title="rmsnorm_custom_op.py --compile 在 PyTorch 2.14.0 CPU 上的输出"
graph_count       : 1
graph_break_count : 0
graph_ops         : [['lab.rms_norm.default', '<built-in function getitem>']]
y      max diff   : 0.000e+00
x.grad max diff   : 5.960e-08
w.grad max diff   : 4.768e-07
```

**说明**：

- [`fullgraph=True`](#cc-compile) 要求整个函数编成一张图，中途断开就报错。这里没有报错；
- [`torch._dynamo.explain`](#cc-explain) 报告 1 张图、0 次图中断。图里只有两个调用：`lab.rms_norm.default` 和取返回值第 0 项的 `getitem`（算子返回 `(y, r)` 两个张量，包装函数只要 `y`）。编译器看到的是一个节点，不看它里面；
- 前向和 eager 逐位相同。反向差在 float32 的最后一两位（10⁻⁷ 量级）：`backward` 是原语写的，编译后这几步被融成一个 kernel，运算顺序和 eager 逐个执行时不同。

### 4. Megatron-LM 里一个层算子的几种实现

同一个层算子，Megatron-LM core_v0.18.0 里常常有三种来历的实现并存，正好对应第四章的几种方式。归一化和 FFN 的激活是两个例子：

| 层算子 | 实现 | 反向的来历 | 什么时候用到 |
|---|---|---|---|
| RMSNorm | `TENorm`，转到 `te.pytorch.RMSNorm` | TE 的 `autograd.Function` 加前向、反向两个 CUDA kernel | `transformer_impl` 是 `transformer_engine`（默认值） |
| ^^ | `WrappedTorchNorm`，转到 `torch.nn.RMSNorm` | PyTorch 的 `derivatives.yaml`（CUDA 上是 `_fused_rms_norm`） | `transformer_impl` 是 `local` |
| LayerNorm | `FusedLayerNorm`，转到 Apex | Apex 的 `FusedLayerNormAffineFunction` 或 `FastLayerNormFN` | `local`，且能导入 `apex` |
| ^^ | `WrappedTorchNorm`，转到 `torch.nn.LayerNorm` | PyTorch 的 `derivatives.yaml` | `local`，且导入 `apex` 失败 |
| SwiGLU | TE 的激活算子 | TE 的 `autograd.Function` | `use_te_activation_func` 为真 |
| ^^ | `bias_swiglu_impl`，即 `SwiGLUFunction` | 手写的 `autograd.Function` | `bias_activation_fusion` 为真 |
| ^^ | `MLP.forward` 里的闭包 `glu`：`activation_func(x_glu) * x_linear` | 原语自动求导 | 上面两个开关都没开 |

Table: Megatron-LM core_v0.18.0 里三个层算子的几种实现

选择发生在两个地方：

**构造模型时，按后端选模块类**。`megatron/core/models/backends.py` 定义了一个协议 `BackendSpecProvider`，每类层一个方法（`layer_norm()`、`activation_func()`、`column_parallel_linear()` 等），返回要用的类。`LocalSpecProvider` 和 `TESpecProvider` 各实现一套，`gpt_builders.py` 按 `args.transformer_impl == "transformer_engine"` 选其中一个。本地后端的归一化是这样定的：

```python title="megatron/core/models/backends.py：Apex 不可用时退到 PyTorch 的归一化（core_v0.18.0，节选）"
try:
    import apex  # pylint: disable=unused-import

    from megatron.core.fusions.fused_layer_norm import FusedLayerNorm

    HAVE_APEX = True
    LNImpl = FusedLayerNorm
except ImportError:
    warnings.warn("Apex is not installed. Falling back to Torch Norm")
    FusedLayerNorm = None
    HAVE_APEX = False
    LNImpl = WrappedTorchNorm
```

**说明**：

- 这是导入时决定的静默回退：装了 Apex 用融合 kernel，没装就用 PyTorch 自带的，只留一条警告；
- `LocalSpecProvider.layer_norm` 在要 RMSNorm 时把 `LNImpl` 改成 `WrappedTorchNorm`：Apex 的融合 kernel 只有 LayerNorm；
- TE 后端没有回退：`TENorm` 在 TE 没装时直接抛 `ImportError`。

**前向时，按配置开关选分支**。`megatron/core/transformer/mlp.py` 的 `MLP.forward` 里是一个三分支的 `if`：`use_te_activation_func`、`bias_activation_fusion`、都不是。`TransformerConfig` 在构造时检查两个开关不能同时为真。

三种实现的前向在数学上相同，为反向保存的东西不同，所以**换实现会改变显存占用**：SwiGLU 从闭包换到 `SwiGLUFunction`，这一段每层少存 224 MiB（第六章）。排查「同一个模型换了后端显存不一样」时，先看每个层算子落到了哪一行。选择机制本身的设计（候选怎样登记、回退该不该静默）见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)；融合优化器的多级回退属于本系列[《融合优化器》](/fused-optimizer-operators.html)。

### 5. 同一个算子在推理与训练里各交什么

| 项目 | 推理算子 | 训练算子多交的 |
|---|---|---|
| 契约里的输出 | 只有 `y` | 可能多一个留给反向的输出，如 RMSNorm 的 `r` |
| 反向 | 没有 | 一条求导规则，或一个 `backward`；要追求速度时再加一个反向 kernel |
| 保存 | 什么都不存，算完输入就可以释放 | 反向要用的张量从前向占到反向；要决定存哪些、以什么格式、放在哪里 |
| 原地修改 | 常把输出写回输入的内存 | 默认函数式；`register_autograd` 不接受原地修改参数的算子 |
| 可重放 | 不需要 | 随机数从可恢复的生成器取；前向没有只该发生一次的副作用 |
| 数据类型 | 只需支持部署用的类型，如 bf16 | 还要有一条 float64 的路径给 `gradcheck` |
| 测试 | 和参考实现做数值比对，`opcheck` | 再加 `gradcheck`；随机算子加「开、关重计算比梯度」 |
| 谁决定用哪个实现 | 推理引擎的选择层 | 训练框架的后端与配置开关；换实现会改变保存量 |

Table: 同一个算子在推理与训练里各交什么

## 九、本文小结

1. **反向的契约**：输入是损失对输出的梯度和前向留下的量，输出是损失对每个输入的梯度。RMSNorm 的反向要用 `x`、`weight` 和每行的 $$r$$；对 `x` 的梯度有两项，直接的一条和经过 $$r$$ 的一条，后一项是整行的一次规约。在 `x = [1, 2, 3, 4]`、`w = [1, 0.5, 1.7, 1]`、`g = [1, 0, -1, 2]` 上，对 `x` 的梯度是 `[0.317679, -0.094938, -0.763159, 0.540419]`，有限差分给出同样的数。
2. **autograd 图**：前向每调一次可求导的算子建一个节点，`next_functions` 是边，`_saved_*` 是保存的张量。RMSNorm 的原语写法建六个节点，多存一份和输入一样大的 `u = x * r`；反向公式里并不需要它。保存的张量在反向走过节点后释放。
3. **五种写反向的方式**：什么都不写（原语自动求导）、`derivatives.yaml`（进 PyTorch 主仓库的算子，构建时生成节点类，公式引用什么就存什么）、`torch.autograd.Function`（自己写 `forward`、`backward`，存什么自己定）、`custom_op` 的 `register_autograd`（有 schema 的算子，`setup_context` 只看得到输入和输出，只接受函数式算子）、前向反向各一个手写融合 kernel（套在后两种里面）。
4. **为了反向，前向的输出会多一项**：PyTorch 的 `_fused_rms_norm`、TE 的 `nvte_rmsnorm_fwd` 和本文的 custom_op 版都多返回每行的 $$r$$。
5. **GPU 上的反向 kernel**：`dx` 只用本行的数，一个 program 算一行；`dw` 要跨行求和，而行分给了不同的 program。常见做法是两步归约：每个 program 负责固定的一组行，在寄存器里加完写一行部分和（[program 数, N]），第二步按列求和，同样的输入每次逐位相同（TE 的 `rmsnorm_bwd` 也是这样）。用 `tl.atomic_add` 直接加进同一个 `dw`，加的先后由调度决定，结果可能差在最后几位，`gradcheck` 默认把反向算两遍并要求完全相等。Triton kernel 接进 `custom_op` 时，反向本身也要做成一个 `custom_op`。
6. **保存的张量**：节点存的是对前向那块内存的引用加一个版本号，原地修改被保存的张量会在反向时报错，所以训练算子默认是函数式的。Llama 3 8B、8192 个 token 时，SwiGLU 一段三种写法每层存 672、448、224 MiB，32 层叠起来是 21、14、7 GiB，峰值在前向结束时。
7. **省法**：算子内只存输入、中间结果反向时重算（小的存、大的重算）；存低精度（`fp8_input_store`，动了反向的数值：随机输入上 `swiglu_back` 的梯度误差实测 2.9%，bf16 舍入是 0.17%）；卸载到 CPU（靠 `saved_tensors_hooks`，要和计算重叠）；整段重计算。
8. **重计算的要求**：一段前向被执行两遍，随机数要从可恢复的生成器取，前向不能有只该发生一次的副作用，输入不能被原地改。`torch.utils.checkpoint` 默认只恢复 CPU 和当前设备的默认 RNG 状态，只比两遍张量的形状；Megatron-LM 为命名的 RNG 状态自己写了 `CheckpointFunction`，TE 为 FP8 的 scale 在重算前换回旧值。
9. **验收**：`gradcheck` 用 float64 的有限差分查公式，`opcheck` 的 `test_autograd_registration` 和 `test_aot_dispatch_dynamic` 查登记和编译后的一致性，随机算子再加「同一个种子，开、关重计算比梯度」。

**落地顺序**：

1. 先写原语版，在几个数上手算核对，它同时是之后各版本的参考实现；
2. 按 `derivatives.yaml` 逐个原语列出它保存什么，换成真实形状算字节数，乘上层数；
3. 保存量或 kernel 数成问题、编译器又解决不了时，写 `torch.autograd.Function` 或 `custom_op`，只存反向公式里出现的量，前向必要时多返回一个输出；
4. 用 float64 的小形状跑 `gradcheck`；`custom_op` 再跑 `opcheck`，样例输入要有需要梯度的；
5. 需要时把前向、`backward` 各换成一个 kernel，跨行求 `dw` 用两步归约，反向也登记成一个 `custom_op`，和第 1 步的参考实现做数值比对；
6. 段内有随机数或状态时，开、关重计算各跑一次比梯度。

**配套代码**：`ai-learning-labs` 仓库的 `operator-development/backward-operators/`。`triton_rmsnorm_fwd_bwd.py` 需要 PyTorch 2.4 及以上和 Triton 3.8，有 NVIDIA 显卡时直接跑，没有时加 `TRITON_INTERPRET=1` 用 Triton 的解释器在 CPU 上跑；其余五个脚本都只依赖 PyTorch，在笔记本的 CPU 上就能跑，不需要 GPU。`rmsnorm_custom_op.py` 需要 PyTorch 2.4 及以上，它的输出是在 Linux、PyTorch 2.14.0（CPU）上跑出来的；其余四个的输出都是在一台 Intel Mac、PyTorch 2.2.2（CPU）上跑出来的。文中 TE 与 Megatron-LM 的融合 kernel、FP8 保存和 CPU 卸载需要 NVIDIA 显卡，本文只读它们的源码，没有运行。

## 十、自测

1. `x = [3, 4]`，`weight = [1, 1]`，`eps` 取 0，`g = [1, 0]`。RMSNorm 对 `x` 的梯度是多少？

   <details markdown="1"><summary>答案</summary>
   $$m = (9 + 16)/2 = 12.5$$，$$r = 1/\sqrt{12.5} = 0.282843$$，$$r^3 = 0.022627$$。规约 $$s = \sum g_i w_i x_i = 3$$，$$c = r^3 s / n = 0.022627 \times 3 / 2 = 0.033941$$。直接的一条是 $$[r, 0] = [0.282843, 0]$$，经过 $$r$$ 的一条是 $$c \cdot x = [0.101823, 0.135765]$$，相减得 `[0.181019, -0.135765]`。核对：$$3 \times 0.181019 - 4 \times 0.135765 = 0$$，梯度和 `x` 垂直。
   </details>

2. RMSNorm 的原语写法 `x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight` 建出几个反向节点（不算 `AccumulateGrad`）？哪个节点保存了反向公式里并不需要的张量？

   <details markdown="1"><summary>答案</summary>
   六个：`PowBackward0`、`MeanBackward1`、`AddBackward0`、`RsqrtBackward0` 和两个 `MulBackward0`。最后一次乘法（`u * weight`）的 `MulBackward0` 保存了 `u = x * r`，它和 `x` 一样大，而合并后的反向公式只用 `x`、`weight`、`r`。
   </details>

3. `derivatives.yaml` 里 `rsqrt` 的规则是 `self: -0.5 * grad * result.pow(3).conj()`。`RsqrtBackward0` 保存的是输入还是输出？对 `rsqrt` 的输出做原地修改（如 `r.add_(1)`）之后再反向，会怎样？

   <details markdown="1"><summary>答案</summary>
   保存的是输出：公式里引用的是 `result`，生成的节点有一个 `result_` 字段，Python 里读作 `_saved_result`。对输出原地修改会让它的版本号加 1，反向取用时 `SavedVariable` 发现版本号和保存时不一致，抛 `RuntimeError`，消息以「one of the variables needed for gradient computation has been modified by an inplace operation」开头。
   </details>

4. 第五章的 custom_op 版为什么要让算子返回两个张量？如果只返回 `y`，反向还能不能写？

   <details markdown="1"><summary>答案</summary>
   `setup_context(ctx, inputs, output)` 只拿得到算子的输入和输出，拿不到实现内部算出的 $$r$$。要让反向直接用前向算好的 $$r$$，只能把它作为第二个输出返回，再在 `setup_context` 里存下并用 `mark_non_differentiable` 标成不可求导。只返回 `y` 也能写：`setup_context` 存 `x` 和 `weight`，`backward` 里从 `x` 把 $$r$$ 重算一遍，代价是反向多读一遍 `x`、多做一次规约。
   </details>

5. Llama 3 8B、8192 个 token、bf16。SwiGLU 用原语写法时这一段每层保存多少？换成 `SwiGLUFunction` 再打开 `fp8_input_store` 后每层保存多少？32 层一共省多少？

   <details markdown="1"><summary>答案</summary>
   一个 [8192, 14336] 的 bf16 张量是 224 MiB。原语写法存三个（`silu` 的输入、乘法的两个乘数），672 MiB。`SwiGLUFunction` 只存 [8192, 28672] 的输入，FP8 下每个元素 1 字节，224 MiB。每层省 448 MiB，32 层省 14 GiB。
   </details>

6. 一个被 `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` 包起来的段里有一个 dropout，它用的是模块自己创建的 `torch.Generator`。`preserve_rng_state=True` 时，重算出的梯度对吗？程序会报错吗？

   <details markdown="1"><summary>答案</summary>
   不对，也不报错。`preserve_rng_state` 恢复的是 CPU 的全局生成器和输入所在设备的默认生成器，模块自建的生成器不在其中，重算时它接着第一遍之后的状态往下取，掩码和第一遍不同。默认的 `determinism_check` 只比两遍保存的张量的形状、数据类型和设备，掩码不同查不出来。
   </details>

7. 一个自定义算子的 `gradcheck` 通过了，`opcheck` 的 `test_autograd_registration` 没过。这说明什么？

   <details markdown="1"><summary>答案</summary>
   公式在数学上是对的，但反向没有登记在 Autograd 键上：梯度是从后端键的实现里漏出来的（实现里直接用了可求导的 PyTorch 运算或一个 `autograd.Function`）。这样的算子在当前设备、不编译时梯度碰巧正确，换设备或打开 `torch.compile` 后行为可能改变。修法是用 `register_autograd` 登记反向，让后端键上的实现只做计算。
   </details>

8. RMSNorm 的 Triton 反向 kernel 处理 [10, 6] 的输入，`num_programs` 取 4。每个 program 负责几行？`dw_part` 是什么形状？把第一步的 `tl.store` 换成 `tl.atomic_add` 加进同一行后，`gradcheck` 可能报什么错？

   <details markdown="1"><summary>答案</summary>
   每个 program `ceil(10 / 4)` = 3 行，网格取 `ceil(10 / 3)` = 4 个 program，分别是 3、3、3、1 行。`dw_part` 是 [4, 6]，一个 program 一行，第二步按列求和得到 [6] 的 `dw`。换成原子加后，各 program 加进去的先后由调度决定，浮点加法不满足结合律，同样的输入两次反向的结果可能差在最后几位；`gradcheck` 默认 `nondet_tol=0.0`，两遍的雅可比矩阵不完全相等时报「Backward is not reentrant」。
   </details>

[^q0]: 三样。一是反向：给定损失对输出的梯度 $$g$$，算出对 `weight` 的梯度 $$g_i x_i r$$ 和对 `x` 的梯度 $$g_k w_k r - \frac{r^3}{n} x_k \sum_i g_i w_i x_i$$，以一条求导规则或一个 `backward` 的形式交出。二是为反向保存的张量：`x`、`weight` 和每行的 $$r$$，为了不在反向重算 $$r$$，前向通常多返回它作为第二个输出；保存的是前向那块内存的引用，要一直占到反向，所以算子不能原地改写被保存的张量。三是可重放：打开重计算时这一段前向会被执行两遍，算子的随机数要从可恢复的生成器取，前向不能有只该发生一次的副作用。验收上再多一个 float64 下的 `gradcheck`。详见[第二章](#二反向算什么rmsnorm-与-swiglu-的手算)、[第六章](#六为反向保存的张量)、[第七章](#七重计算被重算的一段要能重放)。

[^q1]: 五种。前向能用原语拼出来、保存量和 kernel 数都可接受时，什么都不写，反向由每个原语的规则自动得到；算子要进 PyTorch 主仓库时，在 `derivatives.yaml` 里写一条规则，构建时生成节点类；原语版多存了中间结果、或反向 kernel 太多、而编译器又解决不了（不开编译，或想换保存的格式）时，写 `torch.autograd.Function`，自己决定存什么；前向是外部 kernel、并且要让编译器和导出工具把它当成一个有 schema 的算子时，用 `torch.library.custom_op` 加 `register_autograd`，它只接受函数式的算子；反向的几次读写值得合并时，把后两种的 `backward` 换成一个手写的融合 kernel，如 Transformer Engine 的 `nvte_rmsnorm_bwd`。详见[第四章](#四写反向的五种方式)。
