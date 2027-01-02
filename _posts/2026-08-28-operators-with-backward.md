---
layout: post
series: operator-development
title: "算子开发（14）：带反向的算子"
subtitle: "Operators with a Backward: Derivative Rules, Saved Tensors and Recomputation"
tags: [Operator, Kernel, PyTorch, Autograd, Training, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-08-28
---

> **更新 @2026-12-29**：文中的框架源码引用基于 PyTorch v2.14.0、Megatron-LM core_v0.21.0、Transformer Engine v2.22.0、torchtitan v0.5.0 和 Megatron-Bridge v0.8.0。第五章 Triton kernel 的运行输出取自 Triton 3.9.0 的解释器（kernel 按 3.8.0 写）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)写的 RMSNorm 只有前向：给一行 `x`，算出一行 `y`，推理到此结束。训练时还要倒着走一遍：后面的层告诉它「`y` 变大一点，损失会变多少」，它要算出「`x` 和 `weight` 变大一点，损失会变多少」。这叫**反向**。

这一篇把那个只有前向的 RMSNorm 改成能训练的算子，用的还是同一组数。本文的核心问题是：

> **把一个只有前向的 RMSNorm 变成能训练的算子，要多交哪几样东西？[^q0] 反向有哪几种写法，各在什么时候选？[^q1]**

读完本文，应该能给一个算子写出反向，用 CPU 验证，再写成 GPU kernel；能算出它为反向占多少显存，知道有哪几种省法；能判断一段前向能不能放心地重算；还能把它换进 torchtitan 或 Megatron-LM 的一个模型里，并确认真的换上了。

## 一、总览

本文按**把一个推理算子改成训练算子的先后**组织：先弄清反向算什么，再自己写一遍，写成 GPU kernel，然后看 PyTorch、Megatron-LM 和 Transformer Engine 是怎么写的；再讲反向带来的两笔代价：占显存，或者重算；最后把它测好，换进一个训练框架的模型层。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：从反向算什么到一个能训练的算子
flowchart TB
    subgraph GA["反向是什么（第二、三章）"]
        direction TB
        C2["<b>反向算什么（第二章）</b><br/>• 对 x 的梯度有两份<br/>• 对 weight 的梯度要跨行相加<br/>• 不用公式也能核对"]
        C3["<b>PyTorch 怎样串起来（第三章）</b><br/>• 前向时建图<br/>• 梯度沿图往回走<br/>• 保存的张量活到反向"]
        C2 -- "几十个算子怎样连起来" --> C3
    end
    subgraph GB["反向怎么写（第四至六章）"]
        direction TB
        C4["<b>自己写反向（第四章）</b><br/>• autograd.Function<br/>• gradcheck<br/>• 注册成一个算子"]
        C5["<b>GPU 上的反向 kernel（第五章）</b><br/>• 跨行相加的难点<br/>• 分两步加"]
        C6["<b>现有的写法（第六章）</b><br/>• derivatives.yaml<br/>• Megatron-LM、TE<br/>• 什么时候选哪种<br/>• 框架里怎样选实现"]
        C4 -- "合成一个 kernel" --> C5
        C5 -- "别人是怎么写的" --> C6
    end
    subgraph GC["两笔代价（第七、八章）"]
        direction TB
        C7["<b>为反向保存的张量（第七章）</b><br/>• 原地修改会被发现<br/>• 三种省法<br/>• 挂上 LoRA 多存一份输入"]
        C8["<b>重计算（第八章）</b><br/>• 不存，用时再算<br/>• 两遍必须一样"]
        C7 -- "干脆不存" --> C8
    end
    subgraph GD["验过再换进模型（第九、十章）"]
        direction TB
        C9["<b>测试（第九章）</b><br/>• 公式、注册、数值、重计算四类检查<br/>• 开了编译会怎样"]
        C10["<b>接进训练框架（第十章）</b><br/>• 参数不动，只换 forward<br/>• torchtitan 用 override<br/>• Megatron-LM 用 spec<br/>• 确认真的换上了"]
        C9 -- "测过了，换进模型" --> C10
    end
    GA -- "自己来写" --> GB
    GB -- "一层的代价乘 32 层" --> GC
    GC -- "怎样确认没写错" --> GD
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    classDef c fill:#e8f5e9,stroke:#2e7d32
    classDef d fill:#f3e5f5,stroke:#6a1b9a
    class C2,C3 a
    class C4,C5,C6 b
    class C7,C8 c
    class C9,C10 d
```

**说明**：

- **反向是什么 ① 算什么**：拿 4 个数手算一遍，再用另一种办法核对（[第二章](#二反向算什么)）。
- **反向是什么 ② 怎样串起来**：前向时记下谁是谁算的，反向时倒着走（[第三章](#三pytorch-怎样把反向串起来)）。
- **反向怎么写 ① 自己写**：先在 CPU 上写对（[第四章](#四自己写反向)）。
- **反向怎么写 ② 写成 kernel**：前向没有的一个难点（[第五章](#五gpu-上的反向-kernel)）。
- **反向怎么写 ③ 现有的写法**：五种写法，各在什么时候选，Megatron-LM 又怎样在几种实现里挑（[第六章](#六现有的几种写法)）。
- **代价 ① 保存**：存多少、怎样省，挂上 LoRA 后为什么又多一份（[第七章](#七为反向保存的张量)）。
- **代价 ② 重算**：不存就要再算一遍，算子要满足什么（[第八章](#八重计算不存用时再算)）。
- **换进模型 ① 测试**：四类检查各查什么（[第九章](#九测试)）。
- **换进模型 ② 接进框架**：把写好的 RMSNorm 换进一个模型层，从注册到确认选中（[第十章](#十接进训练框架)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 反向算什么 | 前向和反向各读写什么<br/>对 x 的梯度有两份<br/>weight 的梯度跨行相加<br/>不用公式核对<br/>SwiGLU |
| 三 | PyTorch 怎样串起来 | 前向时建图<br/>梯度往回走<br/>保存的张量活多久 |
| 四 | 自己写反向 | 靠自动求导<br/>`autograd.Function`<br/>各存多少<br/>`gradcheck`<br/>注册成一个算子 |
| 五 | GPU 上的反向 kernel | 前向 kernel<br/>跨行相加的难点<br/>分两步加<br/>接成算子 |
| 六 | 现有的几种写法 | `derivatives.yaml`<br/>Megatron-LM 的 SwiGLU<br/>Transformer Engine 的 RMSNorm<br/>什么时候选哪种<br/>Megatron-LM 怎样选实现 |
| 七 | 为反向保存的张量 | 存的是同一块内存<br/>SwiGLU 存多少<br/>存低精度<br/>搬到 CPU<br/>几种省法的账<br/>挂上 LoRA 多存什么 |
| 八 | 重计算 | 用时再算<br/>随机数要恢复<br/>三条要求<br/>PyTorch 的实现<br/>Megatron-LM 与 TE 补的两样 |
| 九 | 测试 | 四类检查<br/>`gradcheck` 怎样用<br/>`opcheck`<br/>和编译的关系 |
| 十 | 接进训练框架 | 换的时候什么不能动<br/>在小模型里换一遍<br/>torchtitan 的 override<br/>Megatron-LM 的 spec<br/>确认换上了<br/>和推理算子的对照 |
| 十一 | 本文小结 |  |
| 十二 | 自测 | 10 道题 |
| 十三 | 附录 | 几张接口与参数表<br/>LoRA 的摆法与融合 |

表：本文的章节安排

版本：PyTorch v2.14.0、Megatron-LM core_v0.21.0、[Transformer Engine](# "tip: NVIDIA 的 Transformer 训练算子库，简称 TE：融合的归一化与线性层、attention、FP8 训练配方。Megatron-LM 默认用它做底层算子。") v2.22.0、torchtitan v0.5.0。

## 二、反向算什么

### 1. 前向和反向各读写什么

训练要让一个数变小，它叫**损失**。损失由模型的输出算出来，中间隔着几十层算子。优化器想知道的是：每个参数变大一点，损失变多少。这个比值就是**梯度**。

一个算子不用管后面有多少层。后面的层把「损失对 `y` 的梯度」交给它，记作 `g`；它算出「损失对 `x`、对 `weight` 的梯度」，交给前面的层：

![RMSNorm 的前向与反向各读写什么](/img/in-post/operators-with-backward-io.svg)

反向要用到前向的 `x`、`weight` 和 `r`（`r` 是这一行的缩放系数，等于 1 除以均方根）。前向算完，这三样不能丢。

### 2. 对 `x` 的梯度有两份

前向是 $$y_i = x_i \cdot r \cdot w_i$$。

**对 `weight` 的梯度很直接**：`w[i]` 只影响 `y[i]`，所以是 `g[i] * x[i] * r`。

**对 `x` 的梯度有两份**，因为 `x[k]` 影响 `y` 有两条路：一条是它自己乘进 `y[k]`；另一条是它变大会让 `r` 变小，这一行的每个 `y` 都跟着变小。

![对 x 的梯度由两份相减得到](/img/in-post/operators-with-backward-two-paths.svg)

第二份里 `r` 随 `x[k]` 变多少，分三步得到。记 $$m$$ 是这一行平方的均值（加上 eps）：

1. `x[k]` 变大一点，均值变多少：$$\partial m / \partial x_k = 2 x_k / n$$；
2. $$r = m^{-1/2}$$，均值变大一点，`r` 变多少：$$\partial r / \partial m = -\tfrac{1}{2} m^{-3/2} = -\tfrac{1}{2} r^3$$；
3. 两步相乘：$$\partial r / \partial x_k = -r^3 x_k / n$$。负号就是「`x[k]` 变大，`r` 变小」。

而 `r` 变一点，每个 `y[i]` 变 $$x_i w_i$$，乘上 `g[i]` 加起来就是对损失的影响。两份合在一起：

$$\frac{\partial L}{\partial x_k} = \underbrace{g_k \, w_k \, r}_{\text{直接的一份}} \; - \; \underbrace{\frac{r^3}{n} \, x_k \sum_{i} g_i \, w_i \, x_i}_{\text{经过 } r \text{ 的一份}}$$

写成循环，只有 `s` 那一步要看整行：

```python title="RMSNorm 一行的反向（纯 Python 循环）"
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

**一个手算核对**：把 `x` 整体放大一点，`r` 同比缩小，`y` 几乎不变。所以梯度和 `x` 逐个相乘再加起来应该约等于 0：0.318 × 1 − 0.095 × 2 − 0.763 × 3 + 0.540 × 4 ≈ 0。对得上。

### 3. `weight` 的梯度要跨行相加

真实的输入有很多行，每个 token 一行。`weight` 只有一份，每行都用它：

![7 行各算一份 g·x·r，按列加起来得到对 weight 的梯度](/img/in-post/operators-with-backward-dw-rows.svg)

前向和「对 `x` 的梯度」都是一行管一行，互不相干。只有这里要把所有行加到一起。第五章写成 GPU kernel 时，难点就在这一步。

### 4. 不用公式也能核对

梯度的意思是「变一点，损失变多少」。那就真的变一点试试，这叫**有限差分**：

![用有限差分核对 x 第 0 个数的梯度](/img/in-post/operators-with-backward-finite-diff.svg)

它慢（每个数要做两次前向），但不需要任何求导公式，所以正好用来查公式写没写对。PyTorch 的 `gradcheck` 做的就是这件事，第四章会用。

### 5. 另一个例子：SwiGLU

[SwiGLU](# "tip: Swish-Gated Linear Unit，Llama 一族 FFN 里的激活。a 和 b 是同一个输入经两个线性层得到的两个张量。") 是 `y = silu(a) * b`，每个位置各算各的，没有跨行也没有整行的求和。取 `a = [1, −2]`、`b = [2, 0.5]`、`g = [1, 1]`：

| 量 | 位置 0 | 位置 1 |
|---|---:|---:|
| 前向：`silu(a)` | 0.7311 | −0.2384 |
| 前向：`y = silu(a) * b` | 1.4621 | −0.1192 |
| 对 `b` 的梯度：`g * silu(a)` | 0.7311 | −0.2384 |
| 对 `a` 的梯度：`g * b * silu 的斜率` | 1.8553 | −0.0454 |

表：SwiGLU 在两个位置上的前向与反向

它的反向要用 `a`、`b`，还有 `silu(a)`。最后这个可以留着，也可以从 `a` 再算一遍。**留还是重算**，第七章会看到差多少显存。

## 三、PyTorch 怎样把反向串起来

### 1. 前向时建图

几十个算子的反向要倒着依次调用，谁来记顺序？PyTorch 的自动求导（autograd）在前向时一边算一边记：每调一次可求导的算子，就建一个**节点**，记下「反向时该做什么、结果传给谁、要用哪些张量」。

看一个最小的：

```python title="autograd_graph.py：看 s = silu(y1) * y2 建出的图"
y1 = torch.tensor([1.0, -2.0], dtype=torch.float64, requires_grad=True)
y2 = torch.tensor([2.0, 0.5], dtype=torch.float64, requires_grad=True)
h = F.silu(y1)
s = h * y2

node = s.grad_fn
print(type(node).__name__, [type(f).__name__ for f, _ in node.next_functions])
print("Mul 保存的", node._saved_self.tolist(), node._saved_other.tolist())
print("Silu 保存的", h.grad_fn._saved_self.tolist())
```

```text title="autograd_graph.py 在 PyTorch 2.2.2 CPU 上的输出（节选）"
MulBackward0 ['SiluBackward0', 'AccumulateGrad']
Mul 保存的 [0.7310585786300049, -0.2384058440442351] [2.0, 0.5]
Silu 保存的 [1.0, -2.0]
```

- `grad_fn` 是算出这个张量的节点；
- `next_functions` 是反向时结果要传给谁。`AccumulateGrad` 表示走到头了，把梯度加进 `.grad`；
- `_saved_` 开头的是节点保存的张量。

RMSNorm 用 PyTorch 自带的运算写出来是两行：

```python title="RMSNorm 的前向"
r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
y = x * r * weight
```

它建出的图是下图的上半部分，下半部分是自己写反向之后的图：

![RMSNorm 两种写法在四个数上建出的 autograd 图：节点、边与保存的张量](/img/in-post/operators-with-backward-autograd-graph.svg)

看右边那一列。上半部分保存了 `u = x * r`，它和 `x` 一样大，但第二章的公式里根本没有它。这是因为每个节点只管自己：第二次乘法的反向要用它的乘数，就把乘数留下了。

### 2. 梯度沿图往回走

![梯度沿 RMSNorm 的图从 y 走回 x](/img/in-post/operators-with-backward-graph-walk.svg)

从上往下，每一步只用到上一步的结果和这个节点自己存的张量：

1. **第二次乘法**：`g` 乘 `w`，得 `[1, 0, −1.7, 2]`，传给 `u`；`g` 乘 `u` 是对 `weight` 的梯度，到头了；
2. **第一次乘法**：传来的 `[1, 0, −1.7, 2]` 乘 `r`，得到给 `x` 的第一份；它再乘 `x` 加起来，1 + 0 − 5.1 + 8 = 3.9，传给 `r`；
3. **开方取倒数**：−0.5 × 3.9 × 0.365³ = −0.095；
4. **求均值**：4 个数平分，每个位置拿到 −0.095 ÷ 4 = −0.024；
5. **平方**：乘 `2x`，得 `[−0.047, −0.095, −0.142, −0.190]`，这是给 `x` 的第二份。

两份加起来就是对 `x` 的梯度。第一份是第二章的「直接的一份」，第二份是「经过 `r` 的一份」，负号已经带在里面。

### 3. 保存的张量活到什么时候

![四层模型里保存的张量在各时刻还剩几份](/img/in-post/operators-with-backward-alive.svg)

节点保存的张量，要等反向走到这个节点、用完，才释放。所以算显存要看**一层存多少，再乘层数**。Llama 3 8B 每层有两个 RMSNorm，每个用自带运算写都多存一份 `u`。释放之后再反向一次会报错；确实要走两次，就传 `retain_graph=True`。

自动求导的更多细节见[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)。

## 四、自己写反向

### 1. 什么都不写：靠自动求导

```python title="rmsnorm_backward.py：只写前向"
def rms_norm_primitives(x, weight, eps):
    r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x * r * weight
```

最省事，反向由每个自带运算自己的规则串起来，一定对。它也是后面几个版本的**参考答案**。代价有两样：多存一份 `u`；反向是五六个小 kernel，每个都把整块数据读一遍、写一遍。

### 2. `torch.autograd.Function`：自己写一个节点

```python title="rmsnorm_backward.py：自己写前向和反向"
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

- `forward` 里的运算不再各自建节点，整个算子在图上只有一个。[存什么由自己定](#fn-save)，这里只存三样；
- [`x * r` 算完直接乘 `weight` 返回](#fn-ret)，没有人保存它；
- [对 `x` 的梯度](#fn-dx)就是第二章的公式：直接的一份减去经过 `r` 的一份；
- [对 `weight` 的梯度](#fn-dw)把所有行加起来；
- `needs_input_grad` 说明这个输入要不要梯度，不要就跳过；
- [返回值和 `forward` 的参数一一对应](#fn-none)，`eps` 不是张量，给 `None`；
- [`@once_differentiable`](#fn-once) 声明「不支持对梯度再求一次梯度」。存了 `r` 这种中间结果时要加上，不然真有人这么用，会悄悄算错。

用的时候写 `RMSNormFn.apply(x, weight, 1e-5)`。

### 3. 两种写法各存多少

![RMSNorm 两种写法为反向保存的字节数](/img/in-post/operators-with-backward-saved-bytes.svg)

这些数是从图上读出来的：从 `y.grad_fn` 出发走遍整张图，把每个节点保存的张量列出来，同一块内存只算一次。

输出里的数和第三章的图对不上，是因为例子换了：

- **节点**：图里只画了 6 个运算节点，这里的 8 个还包括两个 `AccumulateGrad`，一个给 `x`，一个给 `weight`；
- **字节数**：图里的输入是 4 个 float64，这里是 8 行 16 列的 float32。

```text title="rmsnorm_backward.py 在 PyTorch 2.2.2 CPU 上的输出（节选）"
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

### 4. 用 `gradcheck` 查公式

```python title="rmsnorm_backward.py：gradcheck（节选）"
torch.manual_seed(0)
xs = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
ws = torch.randn(4, dtype=torch.float64, requires_grad=True)
ok = torch.autograd.gradcheck(lambda a, b: RMSNormFn.apply(a, b, eps), (xs, ws))
print("gradcheck (b)：", ok)
```

```text title="rmsnorm_backward.py 在 PyTorch 2.2.2 CPU 上的输出（节选）"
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

`gradcheck` 把 16 个输入元素（`xs` 12 个、`ws` 4 个）各加一点、减一点，和自己写的 `backward` 逐个比。要用 float64：差分的步长只有百万分之一，精度低了全被舍掉。

如果漏写了「经过 `r` 的一份」，前向完全正常，训练也照样跑，只是损失降得慢，很难从曲线上看出来。`gradcheck` 会直接报 `Jacobian mismatch`，并打印两边的数。

### 5. 注册成 PyTorch 的一个算子

`autograd.Function` 只是一段 Python，编译器和导出工具不认识它。要让它们把这个算子当成一个整体，用 `torch.library.custom_op`：

```python title="rmsnorm_custom_op.py：torch.library.custom_op 加 register_autograd"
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

反向的函数体和上一版一字不差，不同的是外面：

- [`custom_op`](#co-def) 从类型标注得到算子的签名；
- 算子要[返回两个张量](#co-def)。`setup_context` 只看得到算子的输入和输出，看不到里面的中间结果，想把 `r` 留给反向，就得把它当成输出交出来。模型代码用[外面包的一层](#co-wrap)，只拿 `y`；
- [`mark_non_differentiable(r)`](#co-nondiff) 说明 `r` 不参与求导；
- 有两个输出，[`backward` 就收到两个梯度](#co-back)，`grad_r` 不用；
- [`register_fake`](#co-fake) 告诉编译器输出是什么形状。

它有一条限制：算子不能原地改自己的输入。推理时常见的「把结果写回输入那块内存」，在这里不行。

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

`opcheck` 查的是注册得对不对，第九章再讲。

## 五、GPU 上的反向 kernel

上一章的 `backward` 里还是好几个小运算，每个都要把数据读一遍、写一遍。这一章把前向、反向各写成**一个** Triton kernel。

kernel 里有两个新名字：

- `RSTD` 就是前面的 `r`，每行一个数。TE 和 PyTorch 的源码也叫它 rstd；
- `ACC` 是中间累加用的类型。输入是 bf16 或 float32 时取 float32，输入是 float64 时取 float64。

### 1. 前向：一个 program 算一行

![Triton 前向：每个 program 读一行 x，写一行 y 和一个 r](/img/in-post/operators-with-backward-fwd-kernel.svg)

```python title="triton_rmsnorm_fwd_bwd.py：前向 kernel"
@triton.jit
def rms_fwd_kernel(X, W, Y, RSTD, stride, N, eps, BLOCK_N: tl.constexpr, ACC: tl.constexpr):
    row = tl.program_id(0)                                   # 一个 program 一行
    # !ref tf-mask +1
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N                                          # BLOCK_N 是 2 的幂，N 不一定是
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(ACC)
    w = tl.load(W + cols, mask=mask, other=0.0).to(ACC)
    # !ref tf-r
    r = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)            # 掩掉的列是 0，不进平方和
    # !ref tf-rstd
    tl.store(RSTD + row, r)                                  # 每行一个数，留给反向
    tl.store(Y + row * stride + cols, (x * r * w).to(Y.dtype.element_ty), mask=mask)
```

- [`cols` 的长度必须是 2 的幂](#tf-mask)，一行只有 6 个数时取 8，多出来的两个用 `mask` 挡住；
- [`r` 在一个 program 之内求和就能得到](#tf-r)，不用和别的 program 商量；
- [多写一个 `r`](#tf-rstd)，留给反向。

Triton 的基本写法见[《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)。

### 2. 反向的难点：都要往同一个梯度里加

对 `x` 的梯度，一个 program 算一行就行。对 `weight` 的梯度要把所有行加起来，而行已经分给了不同的 program：

![几个 program 往同一个梯度里加，先后不定](/img/in-post/operators-with-backward-dw-race.svg)

Triton 有 `tl.atomic_add`（原子加），几个 program 同时加也不会丢数。但先后不定，于是同样的输入算两次，最后几位可能不同。`gradcheck` 默认会把反向算两遍，要求完全相等，这时就会报错；训练出了问题想重现，也重现不了。

### 3. 分两步加，每次结果都一样

![两步归约：3 个 program 各写一行部分和，再按列相加](/img/in-post/operators-with-backward-two-step.svg)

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

- [每个 program 负责固定的几行](#tb-range)，最后一个可能不满；
- [对 `x` 的梯度](#tb-dx)和第四章的三行一样，算一行写一行。`r` 直接读前向写下的，不用重算；
- [`weight` 只读一次](#tb-w)，部分和放在寄存器里，[每算完一行就加上去](#tb-acc)；
- [几行都加完，写进自己那一行](#tb-part)，这是第一步。第二步在外面，一句 `dw_part.sum(0)`；
- [`ATOMIC` 那个分支](#tb-atomic)是原子加的写法，只用来对照。

> [!NOTE] TE 和 Triton 教程怎样处理跨行相加
>
> - **Transformer Engine**：和这里一样。反向 kernel 的每个线程块写一行部分和，再由第二个 kernel 按列加起来；
> - **Triton 自带的 LayerNorm 教程**：几个 program 共用一份部分和，靠加锁排队，所以先后还是不定。

「每次结果一样」只说同一张卡、同样的输入。换一张 SM 数不同的卡，每个 program 分到的行数变了，最后几位还是可能不同。

### 4. 接成一个算子

照第四章的 `custom_op` 写，函数体换成启动 kernel。先是前向：

```python title="triton_rmsnorm_fwd_bwd.py：前向算子（节选）"
# !ref tw-acc +1
def _acc(dtype):
    return (tl.float64, torch.float64) if dtype == torch.float64 else (tl.float32, torch.float32)


@torch.library.custom_op("lab::rms_norm_triton", mutates_args=())
def rms_norm_triton_op(x: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    N = x.shape[-1]
    # !ref tw-flat
    x2 = x.reshape(-1, N).contiguous()
    M = x2.shape[0]
    y = torch.empty_like(x2)
    rstd = torch.empty(M, dtype=_acc(x.dtype)[1], device=x.device)
    # !ref tw-launch +1
    rms_fwd_kernel[(M,)](x2, weight, y, rstd, N, N, eps,
                         BLOCK_N=triton.next_power_of_2(N), ACC=_acc(x.dtype)[0])
    # !ref tw-ret
    return y.view(x.shape), rstd.view(*x.shape[:-1], 1)


@rms_norm_triton_op.register_fake
def _(x, weight, eps):
    return x.new_empty(x.shape), x.new_empty(*x.shape[:-1], 1, dtype=_acc(x.dtype)[1])


def rms_norm_triton(x, weight, eps=1e-5):
    y, _ = rms_norm_triton_op(x, weight, eps)
    return y
```

- [把前面的维都摊平](#tw-flat)，kernel 只认「M 行、每行 N 个数」；
- [M 行就启动 M 个 program](#tw-launch)。两个 N，一个是相邻两行隔多少个数，一个是一行多少个数，摊平之后相等；
- [`rstd` 按累加类型存](#tw-acc)：输入是 bf16，它也是 float32，反向用它时不会先丢一截精度；
- [`rstd` 当第二个输出交出来](#tw-ret)，和第四章的 `r` 是同一个道理。

再是反向：

```python title="triton_rmsnorm_fwd_bwd.py：反向算子与注册（节选）"
@torch.library.custom_op("lab::rms_norm_triton_bwd", mutates_args=())
def rms_norm_triton_bwd(dy: Tensor, x: Tensor, weight: Tensor, rstd: Tensor,
                        num_programs: int, atomic: bool = False) -> tuple[Tensor, Tensor]:
    N = x.shape[-1]
    x2 = x.reshape(-1, N).contiguous()
    # !ref to-dy
    dy2 = dy.reshape(-1, N).contiguous()
    M = x2.shape[0]
    rows_per_prog = triton.cdiv(M, num_programs)
    grid = triton.cdiv(M, rows_per_prog)
    dx = torch.empty_like(x2)
    dw_part = torch.zeros(1 if atomic else grid, N, dtype=rstd.dtype, device=x.device)
    rms_bwd_kernel[(grid,)](dy2, x2, weight, rstd, dx, dw_part, N, M, N, rows_per_prog,
                            BLOCK_N=triton.next_power_of_2(N), ACC=_acc(x.dtype)[0], ATOMIC=atomic)
    # !ref to-sum
    return dx.view(x.shape), dw_part.sum(0).to(weight.dtype)


# !ref to-programs +3
def default_programs(device):
    if device.type == "cuda":
        return torch.cuda.get_device_properties(device).multi_processor_count
    return 3


def backward(ctx, grad_y, grad_rstd):
    x, weight, rstd = ctx.saved_tensors
    # !ref to-backward
    dx, dw = rms_norm_triton_bwd(grad_y, x, weight, rstd, default_programs(x.device))
    return dx, dw, None


rms_norm_triton_op.register_autograd(backward, setup_context=setup_context)
```

- **反向自己也要做成一个算子**，在 [`backward` 里调它](#to-backward)。编译时 PyTorch 会用没有数据的假张量把 `backward` 走一遍，kernel 直接写在里面就跑不动；做成算子，编译器只看它报的形状；
- [传回来的梯度先变成连续的](#to-dy)。`y.sum().backward()` 传回来的 `g` 是一个 1 撑开的，内存里只有一个数，kernel 按整行去读会读错；
- [第二步相加](#to-sum)；
- [program 数](#to-programs)在 GPU 上取 SM 数，在解释器里取 3，故意让 7 行分不匀；
- `setup_context` 和第四章的一样，存 `x`、`weight`、`rstd`。

```text title="triton_rmsnorm_fwd_bwd.py 在 TRITON_INTERPRET=1 下的输出（PyTorch 2.14.0 CPU、Triton 3.9.0，节选）"
(d) Triton 版
  y       [0.365148, 0.365148, 1.862255, 1.460593]
  x.grad  [0.317679, -0.094938, -0.763159, 0.540419]
  w.grad  [0.365148, 0.0, -1.095444, 2.921185]
  (7, 6)      float64  max|Δ| y 0.0e+00  dx 4.4e-16  dw 4.4e-16  allclose True
  (7, 6)      float32  max|Δ| y 2.0e-07  dx 9.0e-07  dw 2.5e-07  allclose True
  num_programs=1  max|Δ| dx 8.9e-16  dw 8.9e-16
  num_programs=3  max|Δ| dx 8.9e-16  dw 4.4e-16
  num_programs=4  max|Δ| dx 8.9e-16  dw 4.4e-16
gradcheck (d)： True
opcheck test_schema: SUCCESS
opcheck test_autograd_registration: SUCCESS
opcheck test_faketensor: SUCCESS
opcheck test_aot_dispatch_dynamic: SUCCESS
```

和第四章的参考答案一致，7 行分给 1、3、4 个 program 都对。这里是解释器在 CPU 上一个接一个地跑 program，没有在 GPU 上跑过，所以看不到原子加先后不定的现象，也不说明快慢。

## 六、现有的几种写法

### 1. PyTorch 自带的算子：`derivatives.yaml`

PyTorch 自己的算子不手写节点，每个算子在 `tools/autograd/derivatives.yaml` 里写一条规则，构建时生成 C++ 类：

![derivatives.yaml 的一条规则与它生成的节点](/img/in-post/operators-with-backward-yaml-node.svg)

真实文件里的三条：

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

- [`rsqrt`](#dy-rsqrt) 用输出表示，比用输入表示省一次开方；
- [`mul`](#dy-mul) 对一个乘数的梯度要用另一个乘数，所以两个都存。第三章多存的 `u` 就是这样来的；
- [`silu`](#dy-silu) 放了两个反向：平时用专门的 kernel；要对梯度再求梯度时，换成一个能继续求导的版本。

> [!NOTE] 冒号左边是 result 的行
>
> [这些行](#dy-fwd)写的是前向模式求导的公式：从输入往输出推「输入变一点，输出变多少」。训练用的反向不经过它，读规则时可以跳过。

PyTorch 自带的 RMSNorm（`_fused_rms_norm`）也返回两个张量，第二个就是 `r`，规则里写成 `result1`：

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

节选把源文件里的长行折开了，求导公式只留了用到的部分。它和第四章的 `custom_op` 版是同一个办法。vLLM 的 `rms_norm` 只返回一个张量，也没有求导规则：推理不做反向。

这种写法只对进 PyTorch 主仓库的算子开放。规则里各个名字的含义见[附录](#1-derivativesyaml-里的名字)。

### 2. Megatron-LM 的 SwiGLU：`autograd.Function`

#### 2.1 前向和反向各调一个 Triton kernel

```python title="megatron/core/fusions/fused_swiglu_triton.py：TritonSwiGLUFunction 与它的反向 kernel（core_v0.21.0，节选）"
class TritonSwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, fp8_input_store=False, cpu_offload_input=False, clamp=None):
        # !ref fp8-cast
        x_saved = x.to(torch.float8_e4m3fn) if fp8_input_store else x
        if cpu_offload_input:
            x_saved.activation_offloading = True
        # !ref save
        ctx.save_for_backward(x_saved)
        ctx.x_dtype, ctx.clamp = x.dtype, clamp
        # !ref fwd-call
        return _kernels(x.shape[-1] // 2)[0](x, clamp=clamp)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        bwd = _kernels(x.shape[-1] // 2)[1]
        # !ref nones
        return bwd(grad, x, out_dtype=ctx.x_dtype, clamp=ctx.clamp), None, None, None


# _bwd_kernel 的函数体
row = tl.program_id(0).to(tl.int64)
cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
mask = cols < n_cols
x_row = x_ptr + row * x_row_stride
# !ref tri-load +2
g = tl.load(grad_ptr + row * grad_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
gate_raw = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
up_raw = tl.load(x_row + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
gate, up, sig = _act(gate_raw, up_raw, clamp, CLAMP)
# !ref back-math +1
d_gate = g * sig * (1.0 + gate * (1.0 - sig)) * up
d_up = g * (gate * sig)
# ...
dx_row = dx_ptr + row * dx_row_stride
out_ty = dx_ptr.dtype.element_ty
# !ref tri-store +1
tl.store(dx_row + cols, d_gate.to(out_ty), mask=mask)
tl.store(dx_row + n_cols + cols, d_up.to(out_ty), mask=mask)
```

这里的输入 `x` 是把第二章的 `a`、`b` 拼在一起的一个张量，前一半叫 gate，后一半叫 up。代入第二章的数：

![Megatron-LM 的 SwiGLU Triton kernel：前向和反向各读写什么](/img/in-post/operators-with-backward-swiglu-triton.svg)

- [前向调一个 kernel](#fwd-call)，反向调另一个；
- 反向的 kernel [把 `g`、gate、up 各读一次](#tri-load)，[算出两半梯度](#back-math)，[直接写进同一个输出](#tri-store)；
- `forward` 有四个参数，所以 `backward` [返回四个值](#nones)，后三个是开关，给 `None`。

上面是一个 program 只算一行里一段的版本，一段最多 2048 个数：Llama 3 8B 的 `a` 每行 14336 个数，要 7 个 program。每行不超过 1024 个数时，换成一个 program 算几行的版本，公式一样。

#### 2.2 只存输入，还可以存成 FP8

- [只存输入](#save)，不存 `silu(a)`，反向的 kernel 从 gate 重算它；
- 打开 `fp8_input_store` 时，[存的是 FP8 副本](#fp8-cast)，反向的 kernel 直接读它，读进来再转成 float32。存什么格式由自己定，这是 `derivatives.yaml` 做不到的。

#### 2.3 什么时候走到这个 kernel

`bias_activation_fusion` 打开后（训练脚本默认打开，`--no-bias-swiglu-fusion` 关掉），Megatron-LM 自己判断，没有单独的开关：

```python title="megatron/core/fusions/fused_bias_swiglu.py：选 Triton kernel 的条件（core_v0.21.0，节选）"
def _use_triton_swiglu(input, gate_clamp_scale, linear_clamp_scale) -> bool:
    return HAVE_TRITON and input.is_cuda and gate_clamp_scale is None and linear_clamp_scale is None
```

#### 2.4 没装 Triton 时退到哪

条件不满足时（最常见的是环境里没装 Triton），退到同一个文件里的 `SwiGLUFunction`。它也是 `autograd.Function`，也只存输入，但函数体是 PyTorch 的运算：

```python title="megatron/core/fusions/fused_bias_swiglu.py：swiglu_back（core_v0.21.0，节选）"
@jit_fuser
def swiglu_back(g, y):
    y_1, y_2 = torch.chunk(y, 2, -1)
    return torch.cat(
        (g * torch.sigmoid(y_1) * (1 + y_1 * (1 - torch.sigmoid(y_1))) * y_2, g * F.silu(y_1)), -1
    )
```

`@jit_fuser` 就是 `torch.compile`，由编译器把这几步融起来。这条路上存了 FP8 副本的话，要先整个转回原来的类型，再进 `swiglu_back`。线性层带 bias 时走 `BiasSwiGLUFunction`，写法相同，多存一个 bias。

### 3. Transformer Engine 的 RMSNorm：前向反向各一个 CUDA kernel

```python title="transformer_engine/pytorch/ops/basic/rmsnorm.py：RMSNorm.op_forward 与 op_backward（v2.22.0，节选）"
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

- 前向多返回 `rstdevs`，就是每行的 `r`；[保存 `x` 和它](#te-save)。`weight` 是模块自己的参数，用时直接取；
- 反向[用完立刻释放](#te-clear)，不等节点被回收。

**三家为反向留下的是同一组东西**：`x`、`weight`、每行一个 `r`。

### 4. 什么时候选哪种

#### 4.1 五种写法的差别

| 写法 | 存什么 | 反向几个 kernel | 对不对由谁保证 |
|---|---|---|---|
| 什么都不写 | 每个运算各存各的，常有多余 | 和运算个数差不多 | PyTorch |
| `derivatives.yaml` | 规则里写到谁就存谁 | 可以只有一个 | PyTorch 的测试，要进主仓库 |
| `autograd.Function` | 自己定，格式也能换 | `backward` 里写了几个就是几个 | 自己 |
| `custom_op` + `register_autograd` | 自己定，只能从输入输出里取 | 同上 | 自己 |
| 前向反向各一个 kernel | 自己定 | 一个 | 自己，kernel 还要另测 |

表：五种写反向的方式

#### 4.2 从「能不能拼出来」问起

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：给一个算子选写反向的方式
flowchart TB
    Q1{"前向能用 PyTorch 自带的运算拼出来吗"}
    Q2{"保存量或 kernel 数成问题吗"}
    Q3{"开 torch.compile 能解决吗"}
    Q4{"要让编译器、导出工具把它当成一个算子吗"}
    Q5{"反向的几次读写值得合成一个 kernel 吗"}
    A1["<b>什么都不写</b><br/>• 反向自动得到<br/>• 不用自己测梯度"]
    A2["<b>交给编译器</b><br/>• 前向反向一起融合<br/>• 存什么由编译器定"]
    A3["<b>autograd.Function</b><br/>• 写 forward、backward<br/>• 跑 gradcheck"]
    A4["<b>custom_op 加 register_autograd</b><br/>• 前向可以是外部 kernel<br/>• 再跑 opcheck"]
    A5["<b>前向反向各一个 kernel</b><br/>• 放进前两种的 backward 里<br/>• 和参考答案比数值"]
    Q1 -- "不能：外部 kernel" --> Q4
    Q1 -- "能" --> Q2
    Q2 -- "不成问题" --> A1
    Q2 -- "成问题" --> Q3
    Q3 -- "能" --> A2
    Q3 -- "不开编译，或要换保存的格式" --> Q4
    Q4 -- "不需要" --> A3
    Q4 -- "需要" --> A4
    A3 --> Q5
    A4 --> Q5
    Q5 -- "值得" --> A5
```

#### 4.3 三个例子

**例子 1：把激活换成 `relu(x)` 的平方**。能用自带运算拼。`relu` 的反向用输出，平方的反向用输入，正好是同一个张量，只存一份。不成问题，**什么都不写**。

**例子 2：Megatron-LM 的 SwiGLU**。能拼，但自动求导每层多存 224 MiB；它又不编译整个模型，还想存成 FP8。只在自己的模型里用。所以是 **`autograd.Function`**。反向要读 `g`、`a`、`b`，写两半梯度，合成一个 kernel 就不用拼接，也没有临时张量，所以 `backward` 里再放一个 **Triton kernel**。

**例子 3：把推理用的 CUDA RMSNorm 拿来训练**。前向是外部 kernel，开编译时要认得它，所以是 **`custom_op`**；RMSNorm 每层两次，反向也值得写成一个 kernel。推理版把结果写进传进来的张量，`register_autograd` 不接受，要改成返回新张量，并多返回一个 `r`。第五章做的就是这个组合。

### 5. Megatron-LM 怎样选实现

同一个层算子，Megatron-LM 里常有几种实现：

| 层算子 | 实现 | 反向是哪种写法 | 什么时候用 |
|---|---|---|---|
| RMSNorm | `te.pytorch.RMSNorm` | 前向反向各一个 CUDA kernel | 默认（`transformer_impl` 是 `transformer_engine`） |
| ^^ | `torch.nn.RMSNorm` | `derivatives.yaml` | `transformer_impl` 是 `local` |
| SwiGLU | TE 的激活算子 | `autograd.Function` | `use_te_activation_func` 打开 |
| ^^ | `TritonSwiGLUFunction` | 前向反向各一个 Triton kernel | `bias_activation_fusion` 打开，没有 bias，装了 Triton |
| ^^ | `SwiGLUFunction` | `autograd.Function` | 同上，但没装 Triton |
| ^^ | `activation_func(x_glu) * x_linear` | 什么都不写 | 两个都没开 |

表：Megatron-LM core_v0.21.0 里两个层算子的几种实现

选择分两处：构造模型时，按 `transformer_impl` 决定整套层用 TE 的还是 PyTorch 的；前向时，按配置开关走 `if` 分支。SwiGLU 还多看一样：环境里有没有 Triton。同一份配置换个镜像，跑的可能就是另一个 kernel。

算出来的 `y` 一样，存的东西却不同，所以**换实现会改变显存占用**。「同一个模型换了后端，显存不一样」，先查每个层算子用的是表里哪一行。

## 七、为反向保存的张量

### 1. 存的是同一块内存，不是副本

![保存之后原地修改，反向靠版本号发现](/img/in-post/operators-with-backward-version.svg)

```text title="inplace_after_save.py 在 PyTorch 2.2.2 CPU 上的输出"
silu 保存时 y1._version = 0
原地加 1 后 y1._version = 1
Traceback (most recent call last):
  ...
RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [2]], which is output 0 of AddBackward0, is at version 1; expected version 0 instead. Hint: enable anomaly detection to find the operation that failed to compute its gradient, with torch.autograd.set_detect_anomaly(True).
```

看到这个报错时，先看消息里的形状，往往就能认出是哪个张量；再不行，按提示打开 `set_detect_anomaly`，会打印出问题的那一行。改法是不在原地改：`y1 = y1 + 1`。

所以**训练用的算子默认写进新张量**，不把结果写回输入。推理时那样写能省一次分配，训练时输入可能正被前一个算子保存着。

保存不花时间，只占地方，而且从前向一直占到反向。

### 2. SwiGLU 三种写法各存多少

![SwiGLU 三种写法为反向保存的张量](/img/in-post/operators-with-backward-swiglu-saved.svg)

第一种是 torchtitan 的 `F.silu(gate) * up`，不编译时的情形（它自带的 Llama 3 配方默认编译这一段，存什么就由编译器定）；后两种是第六章 Megatron-LM 的 SwiGLU，不开和打开 `fp8_input_store`，走不走 Triton 存的都一样。字节数按张量形状算：8192 个 token、每个 14336 维、每个数 2 字节，就是 224 MiB。

**存还是重算**，看两头：

- `r` 每行一个数，8192 行才 32 KiB；重算却要把 64 MiB 的 `x` 再读一遍。**存**；
- `silu(a)` 有 224 MiB；重算只是在读 `a` 的时候多算一步。**不存**。

### 3. 存低精度

打开 `fp8_input_store` 后，2 字节的数压成 1 字节再存，反向的 kernel 读进来时再转回去。代价是数变了：

![fp8_input_store 存进 ctx 的 FP8 副本与反向取回的值](/img/in-post/training-side-operators-fp8-store-toy.svg)

- 普通大小的数，误差在 3% 上下；
- 太小的变成 0，太大的顶到 448，都不报错；
- 前向不受影响，用的还是原来的数。受影响的是反向：在 [64, 512] 的随机输入上，`swiglu_back` 算出的梯度误差是 2.9%；作为对照，只舍入到 bf16 是 0.17%（PyTorch 2.2.2 CPU 上实算）。

2.9% 能不能接受，从这个数看不出来，要训练一段比损失曲线。

> [!NOTE] 在 CPU 上复现时超出范围的数
>
> PyTorch 2.13 之前，CPU 上超出 FP8 范围的数转出来是 NaN，不是 448；GPU 上一直是 448。

TE 做 FP8 训练时存的也是 FP8，但会先乘一个系数，把数放大或缩小到 FP8 合适的范围，不会像这里直接变 0 或顶到头。见[《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html)。

### 4. 搬到 CPU 内存

内容不变，换个地方放：前向时搬到 CPU，反向用到时再搬回来。

PyTorch 提供一对钩子 `saved_tensors_hooks(pack_hook, unpack_hook)`：节点每存一个张量，先过 `pack_hook`；每取一个，过 `unpack_hook`。TE 的 CPU 卸载就建在这上面：256 × 1024 个元素以上、不是参数的才搬。

![三层模型保存的张量在 GPU 与 CPU 之间的来去](/img/in-post/operators-with-backward-offload-hooks.svg)

对写算子的人只有一条要求：**张量要用 `ctx.save_for_backward` 存**。直接写成 `ctx.x = x`，钩子看不到，原地修改也查不出来。

### 5. 几种省法的账

Llama 3 8B 一层的 SwiGLU，8192 个 token：

| 做法 | GPU 上存多少 | 多花的时间 | 别的代价 |
|---|---:|---|---|
| 自动求导 | 672 MiB | 无 | 无 |
| 只存输入 | 448 MiB | 反向多算一次 sigmoid | 反向要自己写、自己测 |
| 只存输入，转 FP8 | 224 MiB | 前向时转一次，约 0.21 ms | 梯度有误差<br/>没装 Triton 时，反向要先转回来，再花约 0.21 ms，临时多 448 MiB |
| 只存输入，搬到 CPU | 0 | 来回各约 7.3 ms | 占 CPU 内存<br/>要和计算同时进行 |
| 整段重算（下一章） | 0 | 约 2.9 ms | 这一段要能原样再算一遍 |

表：SwiGLU 一段的几种省法（时间按硬件峰值估算，是下限，不是实测）

时间的算法：0.21 ms 是读写 672 MiB 除以 H100 的显存带宽 3.35 TB/s；7.3 ms 是 448 MiB 除以 PCIe Gen5 x16 的单向带宽 64 GB/s；2.9 ms 是两个线性层的运算量除以 H100 的 bf16 峰值 989 TFLOPS。

### 6. 挂上 LoRA：多存一份输入

LoRA 微调时基座的 $$W$$ 冻结，只训旁边一条低秩支路的 A、B：$$y = xW + s \cdot (xA)B$$。整批用同一对 A、B，前向就是多两次普通矩阵乘。变化在反向要存的东西：基座冻结之后，本来用不到输入 $$x$$；挂上 LoRA，又得把它整个存下来。

![挂上 LoRA 后，反向为什么又要存整个 x](/img/in-post/lora-operators-train-memory.svg)

设 $$G = \partial L / \partial y$$：

```python title="LoRA 线性层的前向与反向（基座冻结）"
h = x @ A                      # 前向：[T, in] × [in, r]，存 h
y = x @ W + s * (h @ B)        # 前向：存 x
dB = s * h.T @ G               # [r, out]：要 h，T × r，很小
dh = s * G @ B.T               # [T, r]
dA = x.T @ dh                  # [in, r]：要 x，T × in，大
dx = G @ W.T + dh @ A.T        # 传给前一层；W 冻结，没有 dW = x.T @ G
```

多出来的主要就是这一份 $$x$$：2048 个 token、4096 维、bf16 时是 16 MiB，$$h$$ 在 rank 16 时只有 64 KiB。

**张量并行加序列并行时，这一份更大**。[序列并行](# "tip: Sequence Parallel：张量并行时把 LayerNorm、dropout 这些逐 token 的计算按序列维切到各卡，进入线性层前再 all-gather。")打开后，列并行层的输入是 all-gather 之后的完整序列，A 要存的就是完整的一份，每张卡都存。Megatron-Bridge v0.8.0 的 `sequence_parallel_input_regather`（默认关）用通信换显存：前向临时 gather、算完 A 就释放，反向算 $$dA$$ 时再 gather 一次。它只对 `linear_qkv`、`linear_fc1` 这类列并行层生效，开了 CUDA Graph 或整层重算时退回原来的做法。

A、B 在各卡上怎样摆、怎样和基座融合，见附录第 7 节。

## 八、重计算：不存，用时再算

### 1. 反向走到这一层时，把前向再跑一遍

![三层模型不重算与重计算的执行顺序](/img/in-post/operators-with-backward-recompute.svg)

用法只有一行：

```python title="torch.utils.checkpoint 的用法"
from torch.utils.checkpoint import checkpoint

h = block(x)                                    # 照常：block 里的节点各自保存
h = checkpoint(block, x, use_reentrant=False)   # 只留 x，反向时用它把 block 再跑一遍
```

重算哪些层、对速度影响多大，见[《千卡配置与调优（上）》的「放不下时：重计算与 offload」一章](/thousand-gpu-configuration-deriving-parallelism.html#五放不下时重计算与-offload)。这里只讲它对算子的要求：**两遍必须算得一样**。

### 2. 有随机数时，要先恢复

![重算 dropout 时恢复与不恢复随机数状态](/img/in-post/operators-with-backward-dropout.svg)

```python title="backward_steps.py：重算带 dropout 的一段（节选）"
def block(w):
    y = F.dropout(a * w, p=0.5, training=True)
    seen.append((y.detach() != 0).int().tolist())
    return y * y                               # 平方的反向要用 y，所以要重算

torch.manual_seed(1)
y = checkpoint(block, w, use_reentrant=False, preserve_rng_state=keep)
torch.manual_seed(5)                           # 后面的层又用了随机数
y.sum().backward()
```

```text title="backward_steps.py 在 PyTorch 2.2.2 CPU 上的输出（节选）"
不重算：各遍留下的位置 [[0, 1, 1, 0, 1, 1]]，梯度 [0.0, 32.0, 72.0, 0.0, 200.0, 288.0]
恢复：各遍留下的位置 [[0, 1, 1, 0, 1, 1], [0, 1, 1, 0, 1, 1]]，梯度 [0.0, 32.0, 72.0, 0.0, 200.0, 288.0]
不恢复：各遍留下的位置 [[0, 1, 1, 0, 1, 1], [1, 0, 0, 0, 1, 0]]，梯度 [8.0, 0.0, 0.0, 0.0, 200.0, 0.0]
```

`preserve_rng_state` 默认就是 `True`，平常不用操心。但它只恢复 CPU 和当前 GPU 的**默认**随机数发生器。算子自己建了一个 `torch.Generator`，就没人管了。

这也给出了测试办法：**同一个种子，开、关重计算各跑一次，比梯度**。

### 3. 对算子的三条要求

| 要求 | 违反时会怎样 | 会报错吗 |
|---|---|---|
| 随机数从会被恢复的发生器取 | 两遍丢的位置不同，梯度对不上 | 不会 |
| 前向不能有「只该发生一次」的动作 | BatchNorm 的滑动平均更新两次；计数器多加一次 | 不会 |
| 不原地修改这一段的输入 | 第二遍读到的输入已经变了 | 会，靠上一章的版本号 |

表：重计算对段内算子的三条要求

「会被恢复的发生器」是哪个，看重算由谁来做：

- `torch.utils.checkpoint` 恢复 CPU 和当前 GPU 的默认发生器；
- Megatron-LM 恢复的是它自己管的几套，见本章第 5 节。

### 4. PyTorch 的实现

就用上一章的那对钩子：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：use_reentrant=False 时 checkpoint 的前向与反向
flowchart TB
    F1["<b>第一遍前向</b><br/>• 记下随机数状态，留住这一段的输入<br/>• 段内节点照常建<br/>• 每个要保存的张量换成一个空占位"]
    B1["<b>反向走到段内第一个节点</b><br/>• 来取张量，发现是占位"]
    B2["<b>重算</b><br/>• 恢复随机数状态<br/>• 把这一段再跑一遍<br/>• 第 k 个被保存的张量，填进第 k 个占位"]
    B3["<b>核对</b><br/>• 个数要相同<br/>• 形状、类型、设备要相同<br/>• 不比数值"]
    B4["<b>段内节点依次反向</b><br/>• 各自取走填好的张量"]
    F1 -- "段外继续前向，再开始反向" --> B1
    B1 --> B2 --> B3 --> B4
```

拿上面的 dropout 例子看这张占位表。这一段里有三次乘法，一共要存 4 个张量：

![checkpoint 的占位表：前向后为空，重算时按顺序填回](/img/in-post/operators-with-backward-checkpoint-slots.svg)

核对时**不比数值**，所以没恢复随机数也不会报错。`checkpoint` 的其他参数见[附录](#3-checkpoint-的参数)。

### 5. Megatron-LM 与 TE 补上的两样

有两样状态 `torch.utils.checkpoint` 不认识，要框架自己恢复。

#### 5.1 有名字的随机数状态

张量并行时，各卡切到的是不同的部分，dropout 要各丢各的；切开之外的地方，各卡又要丢得一样。所以 Megatron-LM 管着三套各有名字的随机数状态，用哪套由代码指定：

![Megatron-LM 两张卡上的三套随机数状态](/img/in-post/operators-with-backward-rng-tracker.svg)

它自己写了一个 `CheckpointFunction`，前向时把三套都记下，重算前都写回：

```python title="megatron/core/activation_policy/recompute/checkpointing.py：CheckpointFunction（core_v0.21.0，节选）"
class CheckpointFunction(torch.autograd.Function):
    """Checkpoint Function

    This function is adapted from torch.utils.checkpoint with two main changes:
    1) torch.cuda.set_rng_state is replaced with `_set_cuda_rng_state`
    2) the states in the model parallel tracker are also properly tracked/set/reset.
    """

    @staticmethod
    def forward(
        ctx: Any,
        run_function: Callable[[Unpack[_Ts]], _R],
        distribute_saved_activations: bool,
        *args: Unpack[_Ts],
    ) -> _R:
        # ...
        ctx.run_function = run_function
        # ...
        # !ref mg-get
        ctx.rng_states = _tp_random()._get_all_rng_states()

        with torch.no_grad():
            outputs = run_function(*args)

        ctx.save_for_backward(*args)
        return outputs

    @staticmethod
    def backward(ctx, *args):
        inputs = ctx.saved_tensors
        with _tp_random()._fork_rng():
            # !ref mg-set
            _tp_random()._set_all_rng_states(*ctx.rng_states)

            detached_inputs = detach_variable(inputs)
            # ...
            with torch.enable_grad(), autocast_context, suspend_tensor_observations():
                outputs = ctx.run_function(*detached_inputs)
        # ...
```

[记下](#mg-get)和[写回](#mg-set)各一行。`autocast_context` 用同样的办法，恢复第一遍前向时的混合精度设置。对写算子的人，这就是一条规矩：在 Megatron-LM 里，随机数要从它的 tracker 取。

#### 5.2 FP8 的缩放系数

FP8 训练里，量化用的系数每步前向结束时会更新。重算发生在反向，那时系数已经是新的，直接用就和第一遍不同。TE 在第一遍存一份副本，重算前换回去，算完再换回来。所以 Megatron-LM 打开 FP8 时，改用 TE 自己的 `checkpoint`。

#### 5.3 一条通用的规矩

**凡是两遍前向之间会变的东西，都要有人在重算前换回去。** 自己写的算子带了状态，这件事就归写算子的人。

## 九、测试

### 1. 四类检查

| 检查 | 查什么 | 查不出什么 |
|---|---|---|
| `gradcheck` | 反向的公式对不对 | bf16 下的数值误差，注册对不对 |
| `opcheck` | 注册对不对，编译后结果变没变 | 公式对不对，数值误差 |
| 和参考答案比数值 | kernel 在 bf16、float32 下算得准不准 | 注册对不对，编译后变没变 |
| 开、关重计算比梯度 | 能不能原样再算一遍 | 公式、注册、精度都查不出 |

表：带反向的算子要做的检查

### 2. `gradcheck` 怎样用

1. **输入用 float64**，所以训练算子至少要有一条能在 float64 上跑的路，哪怕生产里只用 bf16；
2. **形状要小，但要多行**。每个元素要两次前向；只有一行的话，「跨行相加」写没写对查不出来；
3. **避开拐点**。`relu` 在 0 处斜率突变，差分跨过它没有意义；
4. 用了原子加的 kernel，要把 `nondet_tol` 放宽，允许两次反向有一点差别。

参数表见[附录](#4-gradcheck-的参数)。

### 3. `opcheck` 里和反向有关的两项

- **`test_autograd_registration`**：反向是不是正经注册的。如果没注册，但实现里碰巧用了可求导的运算，平时梯度也对，换个设备或开了编译就变了。这一项专查它。样例输入里要有需要梯度的张量，否则没法查；
- **`test_aot_dispatch_dynamic`**：放进编译流程跑一遍，结果和梯度都要和不编译时一致。

其余两项见[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#1-模型层的比对与-opcheck)。

### 4. 和编译的关系

开了 `torch.compile`，编译器会把前向和反向一起看，自己决定存什么、重算什么。所以「什么都不写」的版本多存的 `u`，编译器能处理掉。`custom_op` 对编译器是一个黑盒，存什么仍由 `setup_context` 决定。

用第四章的 `custom_op` 版验证：

```text title="rmsnorm_custom_op.py --compile 在 PyTorch 2.14.0 CPU 上的输出"
graph_count       : 1
graph_break_count : 0
graph_ops         : [['lab.rms_norm.default', '<built-in function getitem>']]
y      max diff   : 0.000e+00
x.grad max diff   : 5.960e-08
w.grad max diff   : 4.768e-07
```

整个函数是一张图，没有断开；RMSNorm 在里面是一个节点。前向和不编译时逐位相同，反向差在 float32 的最后一两位，因为 `backward` 里的几步被融成了一个 kernel，运算次序变了。

## 十、接进训练框架

到这里，自己写的 RMSNorm 还只在测试脚本里跑过。这一章把它换进一个模型，换的步骤在哪个框架里都一样：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：把自写的算子换进训练框架的一个模型层
flowchart TB
    S1["<b>注册算子</b><br/>• custom_op：前向、反向各一个<br/>• register_autograd 把反向挂上"]
    S2["<b>包成模块</b><br/>• 继承原来的 RMSNorm<br/>• 参数不动，只换 forward"]
    S3["<b>告诉框架用它</b><br/>• torchtitan：@override 加启动参数<br/>• Megatron-LM：--spec 指向自己的函数"]
    S4["<b>框架构造模型</b><br/>• 每处 RMSNorm 都建成自己的模块"]
    S5{"图上的节点是自己的算子吗"}
    S6["<b>比第一步</b><br/>• 损失、每个参数的梯度<br/>• 开、关重计算"]
    S7["<b>回头查第三步</b><br/>• 匹配到了几处<br/>• 路径写对没有"]
    S1 --> S2 --> S3 --> S4 --> S5
    S5 -- "是" --> S6
    S5 -- "不是" --> S7
    S7 --> S3
```

### 1. 换的时候，什么不能动

| 要保住的 | 不保住会怎样 | 怎样保住 |
|---|---|---|
| 参数的名字和形状 | 旧 checkpoint 读不进来 | 继承原来的模块，沿用它的 `weight` |
| 初始化 | 第一步的损失就对不上 | 不写自己的初始化 |
| 输出的数据类型 | 后面的层收到 float32，显存和速度都变 | kernel 里算完转回输入的类型 |
| 参数上的标记 | 张量并行时梯度少一次求和；权重衰减分错组 | 把框架挂在 `weight` 上的属性照样挂上 |
| 不支持时的行为 | 悄悄换回旧实现，自己不知道 | 构造时就报错，不在前向里绕开 |

表：换掉一个层算子时要保住的五样东西

### 2. 在一个小模型里换一遍

先在 CPU 上走通。模型两层，每层两个归一化，末尾还有一个，一共 5 处：

![把小模型里 5 处 RMSNorm 换成自己的实现](/img/in-post/operators-with-backward-swap-layer.svg)

```python title="swap_into_layer.py：换掉每个 RMSNorm（节选）"
class MyRMSNorm(RMSNorm):
    """参数、名字、初始化都沿用父类，只换 forward。"""

    # !ref sw-kernel
    kernel = staticmethod(RMSNormFn.apply)

    def forward(self, x):
        return self.kernel(x, self.weight, self.eps)


def swap_rmsnorm(model):
    """把每个 RMSNorm 换成 MyRMSNorm，沿用原来那个 weight；返回换掉的名字。"""
    swapped = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            # !ref sw-type
            if type(child) is RMSNorm:
                new = MyRMSNorm(child.weight.numel(), child.eps)
                # !ref sw-weight
                new.weight = child.weight
                setattr(module, child_name, new)
                swapped.append(f"{name}.{child_name}".lstrip("."))
    return swapped
```

- [换进去的是第四章的 `RMSNormFn`](#sw-kernel)。加 `--impl triton` 时换成第五章的 `rms_norm_triton`，别的一行不用改；
- [指向原来那个 `weight`](#sw-weight)，不新建。优化器里拿着的也是它，不用重建；
- [只换类型正好是 `RMSNorm` 的](#sw-type)。它的子类可能另有做法，不能一起换掉。

```text title="swap_into_layer.py 在 PyTorch 2.2.2 CPU 上的输出"
换掉的模块： ['norm', 'layers.0.attention_norm', 'layers.0.ffn_norm', 'layers.1.attention_norm', 'layers.1.ffn_norm']
参数名不变： True
换之前的节点： MulBackward0
换之后的节点： RMSNormFnBackward
logits 最大差：0.0e+00
15 个参数的梯度最大差：1.1e-08
开、关重计算，梯度逐位相同：True
为反向保存：换之前 52412 B，换之后 49212 B
第 1 步损失：换之前 3.710876  换之后 3.710876
第 2 步损失：换之前 3.228206  换之后 3.228206
第 3 步损失：换之前 2.807763  换之后 2.807763
第 4 步损失：换之前 2.442879  换之后 2.442879
第 5 步损失：换之前 2.123406  换之后 2.123406
```

- **节点名变了**，说明模型里走的真是自己的算子；
- **前向逐位相同**，因为 `RMSNormFn` 的前向和原来是同样几步。**梯度差在最后一两位**，因为反向合成了一个公式，运算次序变了；
- **少存 3200 字节**，正好是 5 份 `u`，和图里算的一样。

损失曲线几乎重合只能说明没有大错。能查出问题的是前面几行：第一步的梯度、节点名、保存的字节数。

### 3. torchtitan：注册算子，再用 override 换掉

torchtitan 的模型先写成一棵**配置树**，再按配置逐个建出模块。Llama 3 每层的两处归一化，配置都是 `RMSNorm.Config`。它提供一个 `@override`：在建模块之前，把树上某一类配置换成另一类，模型和配方的代码都不用改。

```python title="triton_rms_norm.py：把 torchtitan 的 RMSNorm 换成第五章的算子（没有运行）"
from dataclasses import dataclass, replace

import torch
from torchtitan.config import derive, override
from torchtitan.models.common.nn_modules import RMSNorm

from triton_rmsnorm_fwd_bwd import rms_norm_triton


class TritonRMSNorm(RMSNorm):
    # !ref tt-config +2
    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return rms_norm_triton(input, self.weight, self.eps)


# !ref tt-override +5
@override(
    target=RMSNorm.Config,
    exact=True,
    description="RMSNorm：前向、反向各一个 Triton kernel",
)
def triton_rms_norm(cfg: RMSNorm.Config) -> TritonRMSNorm.Config:
    # !ref tt-check +1
    if not cfg.elementwise_affine:
        raise ValueError("triton_rms_norm 只支持带 weight 的 RMSNorm")
    sharding_config = cfg.sharding_config
    if sharding_config is not None:
        # !ref tt-local
        sharding_config = replace(sharding_config, local_spmd=True)
    # !ref tt-derive
    return derive(cfg, TritonRMSNorm.Config, sharding_config=sharding_config)
```

- [`Config` 要自己定义一个](#tt-config)，哪怕是空的：框架靠它找到该建哪个类；
- [`@override`](#tt-override) 声明要换的是 `RMSNorm.Config`。`exact=True` 表示它的子类不换；
- [`derive`](#tt-derive) 把原配置的维度、`eps`、初始化都抄过来，只改点名的字段；
- [`local_spmd=True`](#tt-local) 用在张量并行时。torchtitan 要推导每个张量怎样切在各卡上，而 Triton 算子对它是黑盒，这一项让它按配置里写明的输入、输出布局来，不去看里面；
- [不支持的情形在这里就报错](#tt-check)，不等到前向。

写好了还不会生效，要在启动参数里点名：

```bash title="启动 torchtitan 时点名要用的 override"
python -m torchtitan.train --module torchtitan_recipes.models.llama3 --config llama3_8b \
    --override triton_rms_norm.triton_rms_norm
```

参数是「模块路径.函数名」。启动时框架导入这个模块，找出树上所有 `RMSNorm.Config`，逐个交给这个函数，把返回的配置换上去，再开始建模型。

> [!TIP] 可以直接照着读的完整例子
>
> torchtitan 自带一个同样结构的 `torchtitan_recipes/overrides/higher_precision_rms_norm.py`：平方和用补偿求和或 float64 累加，对 `weight` 的梯度也是分两步加、不用原子加；前向、反向各注册成一个 `custom_op`，反向用 `register_autograd` 挂上。它的测试 `tests/unit_tests/gpu/recipes/test_higher_precision_rms_norm_override.py` 查了和 float64 参考比、两次结果相同、和原模块比、编译不断图、`opcheck`，正是第九章那几类。

### 4. Megatron-LM：用 `--spec` 换掉两个归一化

Megatron-LM 的一层由一份 **spec** 描述：每个位置（归一化、attention、MLP）放哪个类。构造一层时，它按 spec 里的类逐个建。`--spec 模块 函数` 让它改用自己写的函数返回的那一份：

```python title="lab_megatron_spec.py：换掉一层里的两个归一化（没有运行）"
import torch
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec

from triton_rmsnorm_fwd_bwd import rms_norm_triton


class TritonRMSNorm(torch.nn.RMSNorm):
    # !ref mg-residual
    returns_residual = False

    # !ref mg-init
    def __init__(self, config, hidden_size, eps=1e-5):
        super().__init__(hidden_size, eps=eps)
        # !ref mg-marks +1
        self.weight.is_rmsnorm_weight = True
        self.weight.sequence_parallel = config.sequence_parallel

    def forward(self, x):
        return rms_norm_triton(x, self.weight, self.eps)


def layer_spec(model_config):
    spec = get_gpt_layer_local_spec(normalization="RMSNorm")
    # !ref mg-slots +1
    spec.submodules.input_layernorm = TritonRMSNorm
    spec.submodules.pre_mlp_layernorm = TritonRMSNorm
    return spec
```

```bash title="启动 Megatron-LM 时指定自己的 spec（只列相关参数）"
python pretrain_gpt.py --spec lab_megatron_spec layer_spec --normalization RMSNorm ...
```

- [换的是两个位置](#mg-slots)：attention 之前的和 MLP 之前的。构造一层时，Megatron-LM 用 `config`、`hidden_size`、`eps` 三个参数去建它，所以 [`__init__` 要收这三个](#mg-init)；
- [两个标记](#mg-marks)：`is_rmsnorm_weight` 用来单独设权重衰减；`sequence_parallel` 告诉框架，序列并行时这个参数的梯度要跨卡求和。漏了第二个不报错，各卡的 `weight` 会慢慢变得不一样；
- [`returns_residual`](#mg-residual) 说明只返回 `y`。TE 有的归一化会把输入也一起返回，给残差用。

这份 spec 有两处没管到：

- **最后一个归一化**。它不在层里，由外面的 `TransformerBlock` 决定，装了 TE 就仍是 TE 的；要一起换，得返回整个 block 的 spec；
- **整套层变成 PyTorch 版**。`get_gpt_layer_local_spec` 里线性层也不是 TE 的，用不了 TE 的 FP8。只想换归一化又要留着 TE，就从 `get_gpt_layer_with_transformer_engine_spec` 出发，但那里的归一化已经和后面的线性层合成了一个算子，没有单独的位置可换。

### 5. 怎样确认换上了

| 看什么 | 换上了是什么样 | 没换上是什么样 |
|---|---|---|
| 启动日志 | torchtitan 打印 `[Override] triton_rms_norm.triton_rms_norm: RMSNorm.Config -> TritonRMSNorm.Config matched=65`，65 是 Llama 3 8B 的 32 层 × 2 加末尾 1 个 | 只有一条警告：没有匹配到任何节点 |
| 模块类型 | `print(model)` 里是自己的类 | 还是原来的类 |
| `y.grad_fn` 的名字 | 自己的节点 | 自带运算的节点 |
| profiler 里的 kernel 名 | `rms_fwd_kernel`、`rms_bwd_kernel` | 别的归一化 kernel |

表：确认自写算子已经换进模型的四处证据

前两处只说明模块换了；后两处才说明前向真的走到了自己的 kernel。

### 6. 同一个算子，推理和训练各交什么

| 项目 | 推理 | 训练多出来的 |
|---|---|---|
| 输出 | 只有 `y` | 可能多一个留给反向的，如 `r` |
| 反向 | 没有 | 一条规则，或一个 `backward` |
| 保存 | 算完就放 | 占到反向，要决定存什么、什么格式、放哪 |
| 原地修改 | 常把结果写回输入 | 写进新张量 |
| 再算一遍 | 不需要 | 随机数能恢复，没有只该发生一次的动作 |
| 数据类型 | 部署用的那种 | 再加一条 float64 的路 |
| 测试 | 比数值、`opcheck` | 再加 `gradcheck` 和开关重计算 |

表：同一个算子在推理与训练里各交什么

放到整个框架上看也是这样。一个算子要交六样东西，PyTorch 和 vLLM 各把它们放在这些地方：

| 组成部分 | PyTorch v2.14.0 | vLLM v0.35.0 |
|---|---|---|
| 契约 | `native_functions.yaml` 的 2585 个 schema 条目<br/>`derivatives.yaml` 的 688 条求导规则<br/>`tags.yaml` 的标签（193 个条目带 [`core`](# "tip: core 标签标出 core ATen 算子集：编译器后端只需支持的一小组基础算子，其余算子都能分解成它们。")） | 原语写的参考实现<br/>`STABLE_TORCH_LIBRARY_FRAGMENT` 里的 schema 字符串 |
| 实现 | `aten/src/ATen/native/` 下各设备的 kernel<br/>cuBLAS、cuDNN 调用<br/>`CompositeImplicitAutograd` 的组合实现 | `csrc/` 下的 CUDA kernel<br/>`vllm/kernels/` 下包着各家 kernel 的 Python 函数 |
| 选择 | Dispatcher（按 DispatchKey）<br/>cuBLAS、cuDNN 内部的启发式 | `CustomOp`、IR 优先级表（已弃用）、[`choose_mp_linear_kernel`](# "tip: vLLM 给量化权重的线性层选 kernel 的函数：按 GPU 的 compute capability 和量化格式，在本平台的候选 kernel 列表里取第一个能实现的。") |
| 与编译器的接口 | Meta / Fake 实现<br/>[decomposition 表](# "tip: 算子到分解函数的对照表：编译时把一个算子换成用更基础的算子写成的版本。")<br/>core ATen 算子集 | Fake 实现<br/>`VllmIRLoweringPass`<br/>编译缓存键 |
| 测试 | [OpInfo](# "tip: PyTorch 测试用的算子描述库：每个算子一条记录，带样例输入的生成函数、支持的数据类型等，各类测试按它自动生成用例。") 测试数据库<br/>`torch.library.opcheck`、[`gradcheck`](# "tip: 用有限差分数值地验证求导规则算出的梯度对不对。") | `vllm/ir/tolerances.py` 的容忍度表<br/>`tests/kernels/` |
| 交付 | 按 CUDA 版本分别构建的 wheel<br/>`torch/csrc/stable/` 的 stable ABI | `_C_stable_libtorch` 扩展 |

表：六样东西在 PyTorch 与 vLLM 里的对应物

两边的重心不同。PyTorch 的契约是大量用户代码依赖的公共接口，每个算子要有 schema、别名标注、求导规则和标签，这一样最重；选择交给 DispatchKey 机械地完成，最薄。推理引擎正相反：契约多是内部接口（`torch.ops._C.*` 不对外承诺），选择最厚。

## 十一、本文小结

一个推理算子要能训练，多交三样：一个反向，一份从前向留到反向的数据，还有「能原样再算一遍」。反向写错了，`gradcheck` 一查就知道；后两样出了错，程序不报，只是显存不够，或者梯度悄悄变错。

- **反向算什么**：给定损失对 `y` 的梯度，算出对 `x` 和 `weight` 的梯度。对 `x` 有两份，漏掉经过 `r` 的那份是最常见的错；对 `weight` 要把所有行加起来。
- **怎样串起来**：前向时建图，反向时倒着走。节点保存的张量从前向活到反向，最满的时刻在前向刚结束时。
- **怎么写**：什么都不写最省事，但常多存；`autograd.Function` 自己定存什么；要让编译器认得，用 `custom_op`；PyTorch 自带的写在 `derivatives.yaml`；最快的是前向反向各一个 kernel。
- **GPU 上的难点**：很多 program 要往同一个 `weight` 梯度里加。先各加各的，再按固定顺序合起来，每次结果都一样。
- **保存的代价**：存的是同一块内存，原地改了会报错。SwiGLU 一层三种写法是 672、448、224 MiB。
- **省法**：能便宜重算的不存；存成低精度；搬到 CPU；整段重算。
- **挂上 LoRA**：基座冻结后本来不用存输入，A 的梯度又要用它，于是整个 `x` 又存回来，一层 2048 个 token 就是 16 MiB。
- **重计算**：两遍必须一样。默认的随机数会恢复，自建的不会；不一样也不报错。
- **测试**：`gradcheck` 查公式，`opcheck` 查注册，和参考答案比数值，再开、关重计算比梯度。
- **换进模型**：参数的名字、形状和初始化不动，只换 `forward`。torchtitan 用 `@override` 换掉配置，Megatron-LM 用 `--spec` 换掉层里的两个归一化；换完看图上的节点名，确认走的是自己的算子。

**落地顺序**：

1. 先用自带运算写一版，手算几个数核对，它就是参考答案；
2. 列出它为反向存了什么，换成真实大小，乘层数；
3. 存得太多或 kernel 太多，编译器又解决不了，再自己写反向，只存公式里出现的；
4. 用小的 float64 输入跑 `gradcheck`；用 `custom_op` 的再跑 `opcheck`；
5. 需要更快，把前向、反向各换成一个 kernel，跨行相加分两步；
6. 有随机数或状态的，开、关重计算各跑一次；
7. 换进模型：沿用原来的参数，先比第一步的损失和每个参数的梯度，再看节点名和保存的字节数。

**配套代码**：[`operator-development/backward-operators/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/backward-operators)。

- `rmsnorm_backward.py`、`autograd_graph.py`、`backward_steps.py`、`inplace_after_save.py`、`recompute_rng.py`：只要 PyTorch，笔记本 CPU 上就能跑；
- `swap_into_layer.py`：默认换进 `autograd.Function` 版，只要 PyTorch；加 `--impl triton` 换进 Triton 版；
- `rmsnorm_custom_op.py`：要 PyTorch 2.4 及以上，CPU 即可；
- `triton_rmsnorm_fwd_bwd.py`：没有 GPU 时加 `TRITON_INTERPRET=1` 用解释器跑。

文中 TE、Megatron-LM 的融合 kernel、FP8 保存和 CPU 卸载要 NVIDIA 显卡，本文只读了源码，没有运行；第十章接进 torchtitan 和 Megatron-LM 的两段代码也没有运行。

## 十二、自测

1. `x = [3, 4]`，`weight = [1, 1]`，`eps` 取 0，`g = [1, 0]`。对 `x` 的梯度是多少？

   <details markdown="1"><summary>答案</summary>
   均方是 (9 + 16) ÷ 2 = 12.5，r = 0.2828。直接的一份是 [0.2828, 0]。经过 r 的一份：整行的和是 3，r³ × 3 ÷ 2 = 0.0339，乘 x 得 [0.1018, 0.1358]。相减得 [0.1810, −0.1358]。核对：3 × 0.1810 − 4 × 0.1358 = 0。
   </details>

2. RMSNorm 用自带运算写时，哪个节点保存了反向公式里不需要的张量？

   <details markdown="1"><summary>答案</summary>
   第二次乘法（`u * weight`）的节点。它对 `weight` 的梯度要用 `u`，就把 `u = x * r` 留下了，和 `x` 一样大。合并后的公式里只有 `x`、`weight`、`r`。
   </details>

3. `rsqrt` 的规则是 `-0.5 * grad * result.pow(3)`。对它的输出做 `r.add_(1)` 再反向，会怎样？

   <details markdown="1"><summary>答案</summary>
   报错。规则写到了 `result`，节点存的是输出；原地加 1 之后版本号变了，反向来取时对不上。
   </details>

4. `custom_op` 版为什么要返回两个张量？只返回 `y` 行不行？

   <details markdown="1"><summary>答案</summary>
   因为 `setup_context` 只看得到输入和输出，想留下 `r` 就得把它交出来。只返回 `y` 也行：反向时从 `x` 重算 `r`，代价是把 `x` 多读一遍。
   </details>

5. Llama 3 8B、8192 个 token，SwiGLU 从自动求导换成 Megatron-LM 的融合版，再打开 `fp8_input_store`，32 层一共省多少？

   <details markdown="1"><summary>答案</summary>
   每层从 672 MiB 降到 224 MiB，省 448 MiB；32 层省 14 GiB。
   </details>

6. 一段被 `checkpoint` 包住的前向里有 dropout，用的是模块自己建的 `torch.Generator`。梯度对吗？会报错吗？

   <details markdown="1"><summary>答案</summary>
   不对，也不报错。恢复的只有默认发生器，自建的会接着上次的状态往下取，两遍丢的位置不同。核对时只比个数、形状、类型、设备，查不出来。
   </details>

7. `gradcheck` 通过了，`opcheck` 的 `test_autograd_registration` 没过。说明什么？

   <details markdown="1"><summary>答案</summary>
   公式是对的，但反向没有正式注册，梯度是从实现里碰巧漏出来的。现在能用，换设备或开编译后可能变。用 `register_autograd` 注册即可。
   </details>

8. 反向 kernel 处理 10 行，`num_programs` 取 4。每个 program 几行？部分和是几行？

   <details markdown="1"><summary>答案</summary>
   10 ÷ 4 向上取整是 3，所以是 3、3、3、1 行，正好 4 个 program，部分和 4 行。
   </details>

9. LoRA 微调时基座冻结，挂了 A、B 的线性层为什么还要存整个 `x`？`h = xA` 存着不够吗？

   <details markdown="1"><summary>答案</summary>
   不够。`h` 只够算 B 的梯度（`s * h.T @ G`）；A 的梯度是 `x.T @ dh`，要用 `x`。`x` 是 T × in，`h` 是 T × r，所以多出来的显存几乎都是 `x`。
   </details>

10. 用 `@override` 把 torchtitan 的 RMSNorm 换成自己的，启动日志里没有报错，但显存和速度都没变。先查什么？

    <details markdown="1"><summary>答案</summary>
    先看日志里有没有 `[Override] …: RMSNorm.Config -> … matched=…` 这一行。没有匹配到任何节点时只打一条警告，训练照样用原来的实现跑。再打印归一化输出的 `grad_fn`，看节点是不是自己的算子。
    </details>

## 十三、附录

查资料时用，顺着读可以跳过。

### 1. `derivatives.yaml` 里的名字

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

节点类由 `tools/autograd/gen_autograd_functions.py` 按模板生成，放在 `torch/csrc/autograd/generated/`。源码树里没有这个目录，构建之后才有。

### 2. `autograd.Function` 的 `ctx` 接口

| 接口 | 在哪里调用 | 作用 |
|---|---|---|
| `ctx.save_for_backward(*tensors)` | `forward` 里，最多一次 | 存反向要用的张量。必须用它存张量，不能直接挂成 `ctx` 的属性：只有经它保存的张量才有原地修改检查（第七章），也才会被卸载到 CPU、重计算这类机制看到 |
| `ctx.saved_tensors` | `backward` 里 | 取回保存的张量，取的时候做版本检查 |
| `ctx.needs_input_grad` | `backward` 里 | 一个布尔元组，第 $$i$$ 项表示 `forward` 的第 $$i$$ 个参数要不要梯度。不要的可以不算，返回 `None` |
| `ctx.mark_non_differentiable(*outputs)` | `forward` 里 | 声明某个输出不可求导（如排序返回的下标，或只留给反向用的 `rstd`）。`backward` 仍然会为它收到一个梯度参数，值恒为 0 |
| `ctx.set_materialize_grads(False)` | `forward` 里 | 默认情况下，没有梯度传回来的输出会收到一个全 0 张量；关掉后收到 `None`，可以省掉这次分配，`backward` 要自己判断 |
| `@once_differentiable` | 装饰 `backward` | 声明这个反向不支持再求一次导。`backward` 在关闭梯度记录的状态下运行，有人对它的结果再求导时报错 |

Table: 写 autograd.Function 用到的接口（PyTorch v2.14.0）

### 3. `checkpoint` 的参数

| 参数 | 默认值 | 含义 |
|---|---|---|
| `use_reentrant` | 不传时警告并取 `True` | `False` 用第八章讲的钩子实现；`True` 用一个 `torch.autograd.Function` 把整段包起来，在它的 `backward` 里再调用一次 `torch.autograd.backward` |
| `preserve_rng_state` | `True` | 前向时记下随机数生成器的状态，重算前恢复 |
| `determinism_check` | `"default"` | 重算出的张量和第一遍比什么。默认比形状、数据类型、设备；`"none"` 不比 |
| `context_fn` | 空 | 返回两个上下文管理器，分别套在第一遍前向和重算外面。逐算子决定存或重算的 `create_selective_checkpoint_contexts` 从这里接入 |
| `early_stop` | `True` | 重算到拿齐需要的张量就停，不把整段跑完 |

Table: torch.utils.checkpoint.checkpoint 的主要参数（PyTorch v2.14.0）

### 4. `gradcheck` 的参数

| 参数 | 默认值 | 含义 |
|---|---|---|
| `eps` | `1e-6` | 差分的步长 $$h$$ |
| `atol` | `1e-5` | 绝对容忍度 |
| `rtol` | `1e-3` | 相对容忍度。判定是 $$\lvert a - n \rvert \le \text{atol} + \text{rtol} \cdot \lvert n \rvert$$，$$a$$ 是解析值，$$n$$ 是数值 |
| `raise_exception` | `True` | 不通过时抛 `GradcheckError`，否则返回 `False` |
| `nondet_tol` | `0.0` | 同样的输入算两次反向，结果允许差多少。有不确定性的 kernel（如用原子加跨行求和，见第五章）要放宽 |
| `fast_mode` | `False` | 不逐元素差分，改用随机方向各差分一次，大输入时快得多 |

Table: torch.autograd.gradcheck 的主要参数（PyTorch v2.14.0）

对梯度再求一次梯度时用 `gradgradcheck`，默认参数相同。只有模型真的用到二阶导时才需要。

### 5. Megatron-LM 的三套随机数状态

| 名字 | 种子 | 用途 |
|---|---|---|
| `data-parallel-rng` | `seed` | 张量并行区域之外 |
| `model-parallel-rng` | `seed + 2718 + tp_rank` | [张量并行](# "tip: Tensor Parallelism：把一层的权重切到几张卡上，各算一部分再通信合并。同一组里各卡的序号叫 tp_rank。")区域里，各卡的 dropout 要互相独立 |
| `expert-parallel-rng` | `seed + 1024 + 100 * ep_rank + etp_rank` | MoE 专家层 |

Table: Megatron-LM 的 RNG tracker 里的三个命名状态

### 6. LayerNorm 在 Megatron-LM 里的回退

`transformer_impl` 是 `local` 时，LayerNorm 装了 Apex 就用它的融合 kernel，没装就退到 `torch.nn.LayerNorm`，不报错。RMSNorm 没有这一层，因为 Apex 的融合 kernel 只有 LayerNorm。TE 后端没有退路：没装 TE 直接报错。

### 7. 训练侧 LoRA 的摆法与融合（Megatron-Bridge v0.8.0）

**张量并行时 A、B 怎样摆**。`ParallelLinearAdapter`（`src/megatron/bridge/peft/utils.py`）跟着基座层的切法走：

| 基座层 | A（`linear_in`） | B（`linear_out`） | A 一侧的通信 |
|---|---|---|---|
| 行并行（输入已按卡切开） | `RowParallelLinear`：每张卡乘自己那段输入维，得到 `[T, r]` 的部分和 | `ColumnParallelLinear`，`gather_output=True`：各卡算一段输出维，再 all-gather 成完整的输出 | `[T, r]` 的部分和求和 |
| 列并行 | `ColumnParallelLinear`，`gather_output=True`：rank 维按卡切，算完 gather 回完整的 `r` | `ColumnParallelLinear`：输出维和基座一样按卡切 | `[T, r]` 的 all-gather |

Table: LoRA 的 A、B 按基座层的张量并行方式摆放

A 一侧只通信 `[T, r]`，是基座同一位置 `[T, in]` 或 `[T, out]` 的 $$r / H$$ 量级（$$H$$ 是隐藏维）；行并行时 B 的输出还要 all-gather 一次，这一次是 `[T, out]`。推理侧 vLLM 的做法不同，行并行层把 LoRA 增量直接加进基座的部分和，跟着基座一起 all-reduce，见[《LoRA》的「层的替换」](/lora-operators.html#2-层的替换withlora-怎样包住基座层)。

**和基座融合**。`use_transformer_engine_op_fuser`（默认关）打开时，LoRA 层换成 `TEFusedLoRALinear`（`peft/lora_layers.py`），用 Transformer Engine 的 `te.ops.Sequential` 把两条支路各拼成一串可融合的算子：

- **主支路**：（LayerNorm 或 RMSNorm）→ `MakeExtraOutput`（把归一化后的输入分一份给 LoRA 支路）→ 基座线性层。LoRA 支路传回的 $$dx$$ 在反向的矩阵乘里直接累加，不另开一次加法；
- **LoRA 支路**：`Linear`（A）→ `Linear`（B）→ `ConstantScale`（乘 $$s$$）→ `AddExtraInput(in_place=True)`。LoRA 的输出在前向的矩阵乘里直接加到基座输出上；
- 这条路径还不支持张量并行，列、行并行都抛 `NotImplementedError`。LoRA 支路在 `te.fp8_autocast(enabled=False)` 下运行，基座用 FP8 训练时，LoRA 也按高精度算；
- MoE 的专家层换成 `TEFusedLoRAMergeLinear`：基座线性层照常算，只把 LoRA 支路融合进它的输出，也就是只有上面的第二条。

[^q0]: 三样。一是反向：给定损失对 y 的梯度 g，算出对 weight 的梯度 g·x·r（所有行加起来），和对 x 的梯度（直接的一份减去经过 r 的一份）。二是从前向留到反向的数据：x、weight 和每行一个 r；为了不重算 r，前向通常多返回它；存的是同一块内存，所以算子不能原地改别人存着的张量。三是能原样再算一遍：开了重计算，前向会跑两次，随机数要能恢复，不能有只该发生一次的动作。测试上再加 `gradcheck`，所以还要有一条 float64 的路。写完以后不动参数，只把模型里那个模块的 forward 换成它。详见[第二章](#二反向算什么)、[第七章](#七为反向保存的张量)、[第八章](#八重计算不存用时再算)、[第十章](#十接进训练框架)。
[^q1]: 五种。能用自带运算拼出来、存得不多，就什么都不写；要进 PyTorch 主仓库，写 `derivatives.yaml`；存得太多而编译器解决不了，写 `torch.autograd.Function`，自己定存什么；前向是外部 kernel、又要让编译器认得，用 `custom_op` 加 `register_autograd`；反向的几次读写值得合并，就把 `backward` 换成一个 kernel，如 TE 的 RMSNorm、Megatron-LM 的 SwiGLU。详见[第六章第 4 节](#4-什么时候选哪种)。
