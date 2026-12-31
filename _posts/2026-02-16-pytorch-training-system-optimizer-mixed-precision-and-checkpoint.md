---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（06）：训练系统（下）——Optimizer、混合精度与 checkpoint"
subtitle: "The Training System, Part 2: Optimizer, Mixed Precision and Checkpoints"
tags: [PyTorch, AI, AI-Infra]
catalog: true
date: 2026-02-16 12:00:00
updated: 2026-12-29
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

[《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html)讲了一个 batch 怎样从样本编号变成 GPU 上的 Tensor，以及中断后数据怎样接着读。本篇从拿到 batch 开始：前向、反向、更新这几步里，模型、优化器和 Autograd 怎样配合，最后怎样把它们的状态和上篇的数据位置一起存盘、恢复。

> **拿到 batch 之后，模型、优化器各自持有什么，谁读、谁写同一批参数？[^q0]训练中断后，要恢复哪些状态，才能和没中断过一样？[^q1]**

## 一、总览：拿到 batch 之后

### 1. 接着上篇的那张图

上篇讲完了第一行 DataLoader，留下两个接口：① 交出的 `inputs, targets`，和 ⑥ 存盘时要一起存的「数据位置」。本篇讲其余三行，以及最右一列怎样合成一个 checkpoint 文件：

![一次训练迭代的全貌：本篇讲 Module、Autograd、Optimizer 三行与存盘](/img/in-post/pytorch-training-system-optimizer-mixed-precision-and-checkpoint-overview.svg)

**说明**：

- ② `zero_grad()` 清掉上一步的梯度。
- ③ 前向用当前的参数算出 loss，Autograd 同时记下计算图。
- ④ `backward()` 沿计算图往回走，把梯度写进每个参数的 `.grad`。
- ⑤ `step()` 读 `.grad`，改参数的值。
- ⑥ 每隔若干步，把参数、优化器的状态、数据位置写进同一个文件。计算图不用存，它每一步都重新建。

### 2. 谁读谁写

| 对象 | 它持有的状态 | 谁写 | 谁读 |
|---|---|---|---|
| Module | Parameter 的值 | `optimizer.step()` | 前向 |
| ^^ | Parameter 的 `.grad` | `loss.backward()` 写入<br/>`optimizer.zero_grad()` 清空 | `optimizer.step()` |
| ^^ | Buffer，如 BatchNorm 的 `running_mean` | 训练状态下的前向 | 评估状态下的前向 |
| Optimizer | `param_groups`：超参数和 Parameter 的引用 | 构造时<br/>学习率调度器改 `lr` | `step()` |
| ^^ | `state`：每个参数的动量等统计量 | `step()` | `step()` |
| Autograd | 这次前向的计算图和中间结果 | 前向 | `backward()`，用完释放 |
| DataLoader（上篇） | 这一轮的索引顺序、已经用完几个 batch | 迭代器 | 迭代器 |

Table: 一次迭代里各对象持有的状态和读写者

整套机制靠一件事连起来：模型和优化器指向**同一批 Parameter 对象**。`backward()` 把梯度写在这些对象上，`step()` 从同一批对象上读梯度、改它们的值，下一次前向读到的就是新值。

### 3. 本篇的主线

本篇先讲优化器怎样读写这批参数，再把它放进完整的循环，换成低精度执行，最后存盘和恢复。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先讲优化器怎样读写参数，拼成完整的循环，换成混合精度，最后把每个对象的状态存盘再恢复
flowchart TB
    C2["<b>Optimizer（第二章）</b><br/>• 拿着同一批 Parameter 的引用<br/>• AdamW 连走两步<br/>• 清零与梯度累积<br/>• 参数组与冻结"]
    C3["<b>完整的循环（第三章）</b><br/>• 训练函数与评估函数<br/>• 四种常见错误<br/>• 裁剪和调度器放在哪一行"]
    C4["<b>混合精度（第四章）</b><br/>• autocast 改了什么<br/>• GradScaler：下溢与溢出各走一遍"]
    C5["<b>checkpoint 与恢复（第五章）</b><br/>• 要存哪些状态，优化器怎样对齐<br/>• 完整的保存与恢复函数<br/>• 验证接得上，漏掉一样会怎样"]
    C2 -->|"拼进一次迭代"| C3
    C3 -->|"同一个循环换成低精度"| C4
    C4 -->|"每个对象的状态都要存"| C5
    classDef x fill:#e8f5e9,stroke:#2e7d32,color:#222;
    class C2,C3,C4,C5 x;
```

**说明**：

- **Optimizer**：`param_groups` 持有和模型同一批 Parameter 的引用，`state` 放每个参数的统计量；`step()` 读 `.grad`、原地改值（[第二章](#二optimizer拿着同一批-parameter-的引用)）。
- **完整的循环**：把前向、反向、更新拼成训练与评估函数，漏一行或放错位置就出问题（[第三章](#三完整的循环)）。
- **混合精度**：循环不变，算子换成低精度执行；float16 要 `GradScaler`（[第四章](#四混合精度循环的一个变体)）。
- **checkpoint 与恢复**：模型、优化器、调度器、缩放器、随机数状态和数据位置都要存，恢复后参数与不中断时逐位相同（[第五章](#五checkpoint-与恢复)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | Optimizer | `param_groups` 和 `state` 两个数据结构<br/>AdamW 两步对三个数做了什么<br/>`.grad` 的清零与累积<br/>参数组与冻结<br/>每个参数 16 字节 |
| 三 | 完整的循环 | 训练与评估函数<br/>四种常见错误<br/>梯度裁剪和学习率调度器放在哪一行 |
| 四 | 混合精度 | autocast 改了什么<br/>GradScaler 怎样处理下溢与溢出 |
| 五 | checkpoint 与恢复 | 要存哪些状态<br/>优化器按位置对齐<br/>完整的保存与恢复函数<br/>验证与漏掉一样的后果 |
| 六 | 本文小结 | 含源码位置 |
| 七 | 自测 | 9 道题 |

Table: 本文的章节安排

### 4. 贯穿的例子

模型沿用[《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html)的 `Net`：一个 `Linear` 接两个带 BatchNorm 的残差块，再接 Dropout 和输出层，共 12 个 Parameter、243 个数。它很小，但训练时会遇到的几样东西都有：参数、Buffer、随机性。第二、三章用一个固定的 batch，第五章用上篇那 10 个样本。

<details markdown="1"><summary>公共准备代码：import、Net、一个固定的 batch、上篇的数据集与 SkipBatches</summary>

```python title='公共准备代码'
import itertools
import os
import random
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import (BatchSampler, DataLoader, Dataset, RandomSampler,
                              Sampler, TensorDataset)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(width, width)
        self.bn = nn.BatchNorm1d(width)

    def forward(self, x):
        return x + torch.relu(self.bn(self.fc(x)))


class Net(nn.Module):
    def __init__(self, in_dim=4, width=8, n_blocks=2, n_classes=3):
        super().__init__()
        self.embed = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(n_blocks))
        self.drop = nn.Dropout(0.5)
        self.head = nn.Linear(width, n_classes)
        self.n_blocks = n_blocks

    def forward(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        return self.head(self.drop(x))


class Toy(Dataset):                 # 上篇的 10 个样本
    def __init__(self, n=10):
        self.x = torch.arange(n).unsqueeze(1) + torch.tensor([0.0, 0.1, 0.2, 0.3])
        self.y = torch.arange(n) % 3

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i], i


class SkipBatches(Sampler):         # 上篇的「恢复后跳过前几个 batch」
    def __init__(self, batch_sampler):
        self.batch_sampler = batch_sampler
        self.skip = 0

    def __iter__(self):
        skip, self.skip = self.skip, 0
        yield from itertools.islice(self.batch_sampler, skip, None)

    def __len__(self):
        return len(self.batch_sampler)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)                # 固定随机种子，x、y 每次运行都相同
x = torch.randn(16, 4)              # 一个固定的 batch：16 个样本，4 个特征
y = torch.randint(0, 3, (16,))      # 16 个标签，取值 0、1、2
```

</details>

后面的代码按顺序接着它运行。涉及 Dropout 和随机初始化的输出，是在 x86 CPU 上从头依次跑出来的；硬件不同，或者只挑其中一段跑，具体数值可能不同，结论不变。

## 二、Optimizer：拿着同一批 Parameter 的引用

### 1. 它持有什么：`param_groups` 与 `state`

```python title='构造 AdamW，走一步，看它里面有什么'
net = Net()
opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
g = opt.param_groups[0]
print(len(opt.param_groups), {k: g[k] for k in ('lr', 'betas', 'eps', 'weight_decay')})
print(len(g['params']), g['params'][0] is net.embed.weight, len(opt.state))

loss = F.cross_entropy(net(x), y)
loss.backward()
opt.step()
st = opt.state[net.embed.weight]
print(len(opt.state), sorted(st.keys()), st['step'], tuple(st['exp_avg'].shape))
```

```text title='输出'
1 {'lr': 0.001, 'betas': (0.9, 0.999), 'eps': 1e-08, 'weight_decay': 0.01}
12 True 0
12 ['exp_avg', 'exp_avg_sq', 'step'] tensor(1.) (8, 4)
```

![Module 与 Optimizer 共同引用的 Parameter 对象](/img/in-post/pytorch-module-optimizer-references.svg)

**说明**：

- **`param_groups`** 是一个列表，每组是一个字典：`params` 是这一组的 Parameter 列表，其余是这一组的超参数。只传 `net.parameters()` 时只有一组，12 个 Parameter 都在里面。
- **`params` 里是引用**。`g['params'][0] is net.embed.weight` 为 `True`：优化器没有拷贝参数，它和模型的 `_parameters` 表指向同一个对象。
- **`state`** 是一个以 Parameter 对象为键的字典，构造时是空的（`len(opt.state)` 为 0）。第一次 `step()` 才为每个参数建一项：`step` 是已经更新的次数，`exp_avg`、`exp_avg_sq` 是梯度的一阶、二阶滑动平均，形状与参数相同。
- **超参数一组一份，统计量一个参数一份**。改学习率改的是 `param_groups[i]['lr']`，学习率调度器做的就是这件事。

（源码：[`Optimizer.__init__`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/optimizer.py#L433) 里的 `self.state` 和 `self.param_groups`。）

### 2. `step()`：AdamW 连走两步

`optimizer.step()` 不算梯度，它只读每个参数的 `.grad`，按更新规则原地改参数的值。

#### 2.1 更新规则

对每个数 $$w$$ 和它的梯度 $$g$$，AdamW 的第 $$t$$ 步依次做五件事：

| 步骤 | 公式 | 做什么 |
|---|---|---|
| ① 权重衰减 | $$w \leftarrow w\,(1 - \text{lr} \cdot \lambda)$$ | 把参数往 0 拉一点，与梯度无关 |
| ② 一阶平均 `exp_avg` | $$m \leftarrow \beta_1 m + (1 - \beta_1)\, g$$ | 梯度的滑动平均：近来往哪个方向走 |
| ③ 二阶平均 `exp_avg_sq` | $$v \leftarrow \beta_2 v + (1 - \beta_2)\, g^2$$ | 梯度平方的滑动平均：梯度一般有多大 |
| ④ 偏差修正 | $$\hat m = m / (1 - \beta_1^t)$$<br/>$$\hat v = v / (1 - \beta_2^t)$$ | $$m$$、$$v$$ 从 0 开始，头几步偏小，除回来 |
| ⑤ 更新 | $$w \leftarrow w - \text{lr} \cdot \hat m / (\sqrt{\hat v} + \epsilon)$$ | 方向看 $$\hat m$$，大小用 $$\sqrt{\hat v}$$ 归一化 |

Table: AdamW 一步的五件事

$$m$$、$$v$$ 和步数 $$t$$ 要留到下一步继续用，所以放在 `state` 里。

#### 2.2 第一步：只剩符号

拿一个只有三个数的参数，手算一遍。取 $$\text{lr} = 0.1$$，$$\lambda = 0.01$$，$$\beta_1 = 0.9$$，$$\beta_2 = 0.999$$，$$m$$ 和 $$v$$ 的初值是 0：

| 步骤 | 第 0 个数 | 第 1 个数 | 第 2 个数 |
|---|---:|---:|---:|
| 参数 $$w$$ | 1.0 | −2.0 | 3.0 |
| 梯度 $$g$$ | 0.5 | −1.0 | 0.0 |
| ① 衰减后，$$w \times 0.999$$ | 0.999 | −1.998 | 2.997 |
| ② $$m = 0.1\,g$$ | 0.05 | −0.1 | 0.0 |
| ③ $$v = 0.001\,g^2$$ | 0.00025 | 0.001 | 0.0 |
| ④ $$\hat m = m / 0.1$$ | 0.5 | −1.0 | 0.0 |
| ④ $$\hat v = v / 0.001$$ | 0.25 | 1.0 | 0.0 |
| ⑤ 步长 $$0.1 \times \hat m / \sqrt{\hat v}$$ | 0.1 | −0.1 | 0.0 |
| 更新后的 $$w$$ | 0.899 | −1.898 | 2.997 |

Table: AdamW 第一步的手算

- 前两个数的梯度大小差一倍，步长却都是 0.1。第一步里 $$\hat m = g$$、$$\hat v = g^2$$，两者相除只剩符号。用 $$\sqrt{\hat v}$$ 把每个数的步长归一化，是 Adam 与 SGD 最大的区别：SGD 的步长与梯度成正比，这里会差一倍。
- 第 2 个数梯度是 0，仍然从 3.0 变成了 2.997：权重衰减直接作用在参数上，不经过梯度。这是 AdamW 里的 W（decoupled weight decay）。

#### 2.3 第二步：看得出方向是否一致

「步长都等于学习率」是第一步才有的现象。再走一步，梯度取 $$(-0.5, -1.0, 0)$$：第 0 个数的梯度反了号，第 1 个数的梯度和上一步相同。

![AdamW 连走两步：梯度反号的数步长缩小，方向一致的数步长不变](/img/in-post/pytorch-training-system-optimizer-mixed-precision-and-checkpoint-adamw-two-steps.svg)

跟着橙色的第 0 个数看第二步：

1. 衰减：$$0.899 \times 0.999 = 0.898101$$。
2. $$m = 0.9 \times 0.05 + 0.1 \times (-0.5) = -0.005$$。上一步的 $$0.045$$ 和这一步的 $$-0.05$$ 几乎抵消。
3. $$v = 0.999 \times 0.00025 + 0.001 \times 0.25 = 0.00049975$$。平方没有正负，不会抵消。
4. $$\hat m = -0.005 / (1 - 0.9^2) = -0.0263$$，$$\hat v = 0.00049975 / (1 - 0.999^2) = 0.25$$。
5. 步长 $$0.1 \times (-0.0263) / \sqrt{0.25} = -0.00526$$，更新后 $$0.898101 + 0.00526 = 0.90336$$。

第 0 个数的步长从 0.1 缩到 0.005，因为两步的方向不一致；第 1 个数两步方向一致，步长仍是 0.1。Adam 对来回摆动的参数走小步，对一直朝一个方向的参数走大步，靠的就是 `state` 里存着的 $$m$$ 和 $$v$$。第五章会看到，恢复训练时漏掉它们，等于让每个参数都退回到「第一步」。

用 `torch` 核对：

```python title='三个数的参数，AdamW 走两步'
w = nn.Parameter(torch.tensor([1.0, -2.0, 3.0]))
o = torch.optim.AdamW([w], lr=0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
r = lambda t, n: [round(v, n) for v in t.tolist()]

for g in ([0.5, -1.0, 0.0], [-0.5, -1.0, 0.0]):
    w.grad = torch.tensor(g)
    o.step()
    print(r(w, 5), r(o.state[w]["exp_avg"], 4), r(o.state[w]["exp_avg_sq"], 8))
```

```text title='输出'
[0.899, -1.898, 2.997] [0.05, -0.1, 0.0] [0.00025, 0.001, 0.0]
[0.90336, -1.7961, 2.994] [-0.005, -0.19, 0.0] [0.00049975, 0.001999, 0.0]
```

②③ 更新的是 `state` 里的两个 Tensor，①⑤ 更新的是参数本身，都是原地操作。对象没有换，模型下一次前向用到的就是新值。（源码：[`_single_tensor_adam`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/adam.py#L348)，`AdamW` 是打开了 `decoupled_weight_decay` 的 `Adam`。）

### 3. `.grad`：清零与梯度累积

#### 3.1 为什么要清零

`backward()` 往 `.grad` 里写的方式是累加（[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)讲过）：

```python title='连续两次 backward，再清零'
w = nn.Parameter(torch.tensor([1.0, 2.0]))
o = torch.optim.SGD([w], lr=0.1)
for _ in range(2):
    (w * torch.tensor([3.0, 4.0])).sum().backward()
    print(w.grad.tolist())
o.zero_grad()
print(w.grad)
```

```text title='输出'
[3.0, 4.0]
[6.0, 8.0]
None
```

第二次 `backward()` 之后，梯度是两次之和。每步之前不清零，`step()` 用的就是历史上所有梯度的累加。

`zero_grad()` 默认 `set_to_none=True`：把 `.grad` 设成 `None`，不是填 0。这样省一次写内存，而且 `step()` 遇到 `.grad is None` 的参数会直接跳过。

#### 3.2 有意不清零：梯度累积

显存放不下大 batch 时，可以把它切成 k 个小 batch，依次做前向和 `backward()`，让梯度在 `.grad` 里累加，最后只 `step()` 一次。这叫**梯度累积**（gradient accumulation）。

loss 通常取平均，所以每个小 batch 的 loss 要先除以 k。设大 batch 的 $$N$$ 个样本平均切成 k 份，每份 $$N/k$$ 个：

$$
\sum_{j=1}^{k} \frac{1}{k} \underbrace{\left( \frac{1}{N/k} \sum_{i \in \text{第 } j \text{ 份}} g_i \right)}_{\text{第 } j \text{ 份的平均梯度}} = \frac{1}{N} \sum_{i=1}^{N} g_i
$$

右边就是整批一次算出的梯度。用 4 个样本验算，它们各自的梯度是 1、3、5、7：

![梯度累积的数值例子：等分时与整批相等，不等分时要按总数归一](/img/in-post/pytorch-training-system-optimizer-mixed-precision-and-checkpoint-accumulation.svg)

**说明**：

- **整批**：$$(1 + 3 + 5 + 7) / 4 = 4$$。
- **等分成两份**：$$(1 + 3)/2 \div 2 + (5 + 7)/2 \div 2 = 1 + 3 = 4$$，相等。
- **分成 3 个和 1 个**：每份仍除以 2，得 $$3 \div 2 + 7 \div 2 = 5$$，不对，7 的分量偏大了。应该让每份求和，再除以总数 4：$$9/4 + 7/4 = 4$$。

训练语言模型时，各个小 batch 的有效 token 数往往不同，要按第三种情况处理：先数出这 k 份一共多少个有效 token，每份的 loss 求和后除以这个总数。

写成循环，只有两处改动：

```python title='每 4 个小 batch 更新一次'
accum = 4
net = Net()
opt = torch.optim.AdamW(net.parameters(), lr=1e-2)

opt.zero_grad()
for i, (xb, yb) in enumerate(zip(x.chunk(accum), y.chunk(accum))):
    # !ref accum-div
    loss = F.cross_entropy(net(xb), yb) / accum
    loss.backward()
    # !ref accum-step
    if (i + 1) % accum == 0:
        opt.step()
        opt.zero_grad()
```

一处是 [loss 除以 `accum`](#accum-div)，一处是[攒够 `accum` 次才更新和清零](#accum-step)。

> [!NOTE] 模型里有 BatchNorm 时不再等价
> 上面的推导要求每个样本的梯度与同一个 batch 里的其他样本无关。BatchNorm 打破了这一点：它用当前 batch 的均值和方差做归一化，小 batch 和整批算出的均值方差不同。
>
> 用 `Net` 实测：关掉 Dropout，16 个样本分 4 次累积，与整批梯度的最大差是 0.29；把 BatchNorm 换成 `nn.Identity()`，最大差是 3 × 10⁻⁸，只剩浮点误差。LayerNorm 只在一个样本内部归一化，没有这个问题。

### 4. 参数组与冻结

#### 4.1 参数组：不同的参数用不同的超参数

```python title='两个参数组：前面的层学习率小，输出层学习率大'
optimizer = torch.optim.AdamW([
    {"params": list(net.embed.parameters()) + list(net.blocks.parameters()), "lr": 1e-5},
    {"params": net.head.parameters(), "lr": 1e-3},
], weight_decay=0.01)
```

列表里每个字典成为 `param_groups` 的一项，字典里没写的超参数（这里的 `weight_decay`）用构造函数的默认值。微调预训练模型时常这样分：原有的层用小学习率，新加的输出层用大学习率。

另一种几乎每份训练代码都有的分法，是 bias 和归一化层的参数不做权重衰减。它们有一个共同点，都是一维的，按维数分就行：

```python title='二维及以上的参数做权重衰减，一维的不做'
decay = [p for p in net.parameters() if p.ndim >= 2]
no_decay = [p for p in net.parameters() if p.ndim < 2]
optimizer = torch.optim.AdamW([
    {"params": decay, "weight_decay": 0.1},
    {"params": no_decay, "weight_decay": 0.0},
], lr=1e-3)
print([len(g["params"]) for g in optimizer.param_groups])
```

```text title='输出'
[4, 8]
```

`Net` 的 4 个权重矩阵（`embed`、两个 `fc`、`head`）做衰减；4 个对应的 bias，加上两个 BatchNorm 各自的 `weight` 和 `bias`，共 8 个不做。

一个 Parameter 只能出现在一个组里，重复出现会报错。

#### 4.2 冻结参数冻住了什么

冻结一部分层的常见写法是 `requires_grad_(False)`。冻结第一个 `Block`，训练一步：

```python title='冻结 blocks[0]，训练一步'
net = Net()
opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=0.1)
for p in net.blocks[0].parameters():
    p.requires_grad_(False)

w0 = net.blocks[0].fc.weight
before = w0.clone()
bn = net.blocks[0].bn
rm = bn.running_mean.clone()

net.train()
F.cross_entropy(net(x), y).backward()
opt.step()
print(w0.grad is None, torch.equal(before, w0), w0 in opt.state)
print(torch.equal(rm, bn.running_mean), bn.num_batches_tracked.item())
```

```text title='输出'
True True False
False 1
```

**说明**：

- 第一行：冻结的参数没有梯度（`.grad` 是 `None`），值没变，优化器也没有为它建 `state`。虽然它在 `param_groups` 里，而且设了权重衰减，`step()` 遇到 `.grad is None` 就整个跳过，衰减也不做。
- 第二行：`BatchNorm1d` 的 `running_mean` 变了，`num_batches_tracked` 是 1。`requires_grad_(False)` 只管 Parameter；Buffer 由训练状态下的前向更新，与梯度无关。
- 要让冻结的层在统计量上也不动，还要把它切到评估状态：`net.blocks[0].eval()`。注意之后每次 `net.train()` 都会把它改回训练状态，要重新调一次。

| 想冻住的东西 | 怎么做 |
|---|---|
| Parameter 的值 | `p.requires_grad_(False)`，或不把它交给优化器 |
| 这些层的计算图和反向的开销 | `p.requires_grad_(False)`。冻结开头的若干层时，Autograd 不会为它们建图；冻结中间的层时，反向仍要穿过它传到前面的层，只省掉它自己参数的梯度 |
| BatchNorm 的统计量、Dropout 的随机性 | 对这些模块调 `.eval()`，并且每次 `model.train()` 之后重调 |

Table: 冻结的三个层面

### 5. 每个参数 16 字节

用 float32 和 Adam 类优化器训练时，一个标量参数在显存里对应四个同样大小的数：

![FP32 + Adam(W) 下每个参数的 16 字节](/img/in-post/pytorch-module-16-bytes-per-parameter.svg)

`Net` 有 243 个参数，走一步之后 `state` 里的 `exp_avg` 和 `exp_avg_sq` 合计 486 个数，正好两倍。优化器状态占这 16 字节里的 8 字节，正好一半；激活值另算。混合精度不减少这 16 字节，减少的是激活值。[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)把这几块放在一起算；多卡训练时，[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)的 ZeRO 最先切分的是优化器状态，FSDP 把参数、梯度和优化器状态一起切。

## 三、完整的循环

### 1. 训练函数与评估函数

```python title='train_one_epoch 与 evaluate'
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, total_count = 0.0, 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = F.cross_entropy(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.detach() * inputs.size(0)    # 在 GPU 上累加，不等
        total_count += inputs.size(0)
    return (total_loss / total_count).item()            # 一轮取一次


def evaluate(model, loader, device):
    model.eval()
    total_loss, total_count = 0.0, 0
    with torch.inference_mode():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            loss = F.cross_entropy(model(inputs), targets)
            total_loss += loss * inputs.size(0)
            total_count += inputs.size(0)
    return (total_loss / total_count).item()
```

两个函数的差别：

| | 训练 | 评估 |
|---|---|---|
| 模块状态 | `model.train()` | `model.eval()` |
| 梯度记录 | 开着 | `torch.inference_mode()` 关掉 |
| `zero_grad` / `backward` / `step` | 有 | 没有 |
| 数据顺序 | 打乱 | 不打乱 |

Table: 训练函数与评估函数的差别

`evaluate` 把模型切到了评估状态。它返回之后要再训练，必须重新 `model.train()`。把这一行写在 `train_one_epoch` 的开头，就不会忘。

loss 按样本数加权平均，是因为最后一个 batch 可能不满。

### 2. 四种常见错误

| 写法 | 症状 | 原因 |
|---|---|---|
| 没有 `optimizer.step()` | loss 不下降，只在初始值附近波动 | 算了梯度，没有更新参数 |
| 没有 `optimizer.zero_grad()` | loss 震荡或发散 | 每步用的是历史梯度的累加 |
| `zero_grad()` 写在 `backward()` 和 `step()` 之间 | loss 不下降，只在初始值附近波动 | 梯度刚算出来就被清掉，`step()` 跳过所有参数 |
| 验证时没有 `eval()` 或没关梯度 | 没有 `eval()`：验证指标抖动，BatchNorm 的统计量被验证数据改掉<br/>没关梯度：结果对，显存和时间多花 | 两件事各管各的，见[《nn.Module》的「`train()` 与 `eval()`：递归改一个布尔值」一节](/pytorch-nn-module-registration-traversal-and-call.html#4-train-与-eval递归改一个布尔值) |

Table: 训练循环里的四种常见错误

`zero_grad()` 放在循环体开头还是 `step()` 之后都可以。要保证的是：每次 `backward()` 之前，`.grad` 里只有你想保留的东西。

### 3. 梯度裁剪和学习率调度器放在哪一行

实际的训练循环里常常还有两样东西：梯度裁剪和学习率调度器。它们各自读写的状态决定了位置：

| 操作 | 读写什么 | 放在哪里 |
|---|---|---|
| `clip_grad_norm_(model.parameters(), max_norm)` | 读所有参数的 `.grad`，总范数超过 `max_norm` 时原地按比例缩小 | `backward()` 之后、`optimizer.step()` 之前 |
| `scheduler.step()` | 改 `optimizer.param_groups[i]['lr']` | `optimizer.step()` 之后 |

Table: 梯度裁剪和学习率调度器读写的状态与位置

```python title='带梯度裁剪和 StepLR 的五步'
net = Net()
opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)

for step in range(5):
    opt.zero_grad()
    F.cross_entropy(net(x), y).backward()
    before = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=0.5)
    after = torch.sqrt(sum((p.grad ** 2).sum() for p in net.parameters()))
    opt.step()
    scheduler.step()
    print(step, round(before.item(), 3), round(after.item(), 3), opt.param_groups[0]["lr"])
```

```text title='输出'
0 3.765 0.5 0.01
1 2.908 0.5 0.005
2 2.236 0.5 0.005
3 1.858 0.5 0.0025
4 2.03 0.5 0.0025
```

**说明**：

- 第二、三列是裁剪前后全部梯度的总范数。`clip_grad_norm_` 返回裁剪前的值，并把 `.grad` 原地缩小到总范数等于 0.5。它改的是 `.grad`，所以必须在 `backward()` 写完梯度之后、`step()` 读梯度之前。
- 最后一列是这一步结束后的学习率。`StepLR` 每调用 2 次 `scheduler.step()` 把 `lr` 乘以 0.5；它直接改写 `param_groups` 里的 `lr`，下一次 `optimizer.step()` 读到的就是新值。
- `scheduler.step()` 放在 `optimizer.step()` 之后，这一步用的才是调度器为这一步定的学习率。顺序反过来，第一个学习率值会被跳过，PyTorch 会给出警告。
- 调度器按「步」还是按「轮」调用，取决于它的参数是按什么单位写的。上面是每步调一次；按轮调度的写法是在 `train_one_epoch` 返回之后调一次。
- 调度器自己记着已经调用了多少次（`last_epoch`），这就是 checkpoint 里要存 `scheduler.state_dict()` 的原因（[第五章](#五checkpoint-与恢复)）。

## 四、混合精度：循环的一个变体

### 1. autocast 改了什么

混合精度指参数仍以 float32 保存，前向里的大部分计算用 16 位浮点做。计算量集中的矩阵乘法在 16 位下更快，中间结果占的显存也减半。写法是把前向包在 `autocast` 里：

```python title='autocast 下各处的 dtype'
net = Net().eval()
inputs = torch.randn(4, 4)
with torch.autocast("cpu", dtype=torch.bfloat16):
    h = net.embed(inputs)
    out = net(inputs)
    loss = F.cross_entropy(out, torch.tensor([0, 1, 2, 0]))
print(net.embed.weight.dtype, h.dtype, out.dtype, loss.dtype)
```

```text title='输出'
torch.float32 torch.bfloat16 torch.bfloat16 torch.float32
```

**说明**：

- 参数还是 `float32`。autocast 不改模型，它改的是每个算子执行时用的精度：`Linear` 的输入和权重在算子入口被转成 `bfloat16`，输出也是 `bfloat16`。
- loss 是 `float32`。autocast 给每个算子定了策略：矩阵乘法、卷积这类算子用低精度；交叉熵、softmax、求和这类对精度敏感的算子转回 `float32` 做。这是 CUDA 的策略；上面的例子跑在 CPU 上，CPU 的策略表里有交叉熵，没有 softmax 和求和，这两个仍输出 `bfloat16`。
- 它是在算子分发这一层实现的（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)），所以不用改模型代码。
- 上面在 CPU 上演示。GPU 上写 `torch.autocast("cuda", dtype=torch.float16)` 或 `dtype=torch.bfloat16`。
- `backward()` 写在 `autocast` 块外面。反向时每个算子用它前向时的精度。

### 2. GradScaler：给 float16 的梯度留出范围

#### 2.1 float16 能存的数太窄

float16 能表示的数，两头都有限：

| 梯度的大小 | 存进 float16 | 叫什么 |
|---|---|---|
| 小于约 $$3 \times 10^{-8}$$ | 变成 0 | 下溢 |
| $$3 \times 10^{-8}$$ 到 $$6 \times 10^{-5}$$ | 能存，但有效位逐渐变少 | |
| $$6 \times 10^{-5}$$ 到 65504 | 正常 | |
| 大于 65504 | 变成 inf | 上溢 |

Table: float16 的表示范围

训练后期很多梯度很小，落在下溢那一头。梯度变成 0，对应的参数就不更新了。

#### 2.2 先放大 loss，更新前再缩回

求导是线性的：loss 乘以 65536，每个梯度也都乘以 65536。`GradScaler` 利用这一点，先把 loss 放大，让反向时的小梯度避开下溢，更新参数之前再除回去：

```python title='float16 训练的循环'
scaler = torch.amp.GradScaler("cuda")

for inputs, targets in loader:
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        loss = F.cross_entropy(model(inputs), targets)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

![GradScaler 的一次迭代：梯度正常与溢出两条分支](/img/in-post/pytorch-training-system-optimizer-mixed-precision-and-checkpoint-gradscaler-timeline.svg)

**说明**：

- ① 前向在 `autocast` 里用 float16 做，算出 loss。
- ② `scaler.scale(loss)` 返回 loss 乘以放大倍数。倍数的初值是 $$2^{16} = 65536$$。
- ③ `backward()` 算出的梯度也都是原来的 65536 倍。
- ④ `scaler.step(optimizer)` 先把每个参数的 `.grad` 除以倍数，同时检查里面有没有 inf 或 NaN。没有，就调 `optimizer.step()`；有，说明放大之后溢出了，这一步不更新参数。
- ⑤ `scaler.update()` 调整倍数：这一步溢出了就减半；连续 2000 步没有溢出就翻倍。

与普通循环相比，`loss.backward()` 换成 `scaler.scale(loss).backward()`，`optimizer.step()` 换成 `scaler.step(optimizer)`，多一行 `scaler.update()`。

#### 2.3 下溢与溢出各走一遍

拿两个梯度代进去，一个很小，一个不小：

![两个梯度经过 GradScaler：小梯度被救回，大梯度溢出后跳过一步并把倍数减半](/img/in-post/pytorch-training-system-optimizer-mixed-precision-and-checkpoint-gradscaler-values.svg)

**说明**：

- **小梯度 $$2 \times 10^{-8}$$**：直接存成 float16 是 0。乘 65536 之后是 0.00131，能存。参数是 float32，它的 `.grad` 也是 float32，所以除回去的时候在 float32 里做，得到 $$2.0 \times 10^{-8}$$，没有丢。
- **不小的梯度 1.5**：乘 65536 是 98304，超过 65504，变成 inf。这一步跳过，参数不动，倍数减到 32768。下一步同样的梯度乘 32768 是 49152，能存，恢复正常。

所以刚开始训练时跳过几步是正常的，倍数会自己降到合适的位置。它也是一个要存盘的状态：恢复后如果倍数回到 65536，又要重新跳几步。

#### 2.4 与梯度裁剪一起用

`backward()` 之后，`.grad` 里还是放大过的值，直接裁剪会拿放大了几万倍的总范数去比 `max_norm`。要先 `unscale_` 把梯度缩回真实大小，再裁剪：

```python title='混合精度下的梯度裁剪'
scaler.scale(loss).backward()
scaler.unscale_(optimizer)                                # 缩回真实大小
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
scaler.step(optimizer)                                    # 记得已经缩过，不会再除一次
scaler.update()
```

> [!NOTE] bfloat16 不需要 GradScaler
> bfloat16 的指数位数与 float32 相同，表示范围一样大，不会有上面的下溢和上溢。代价是它的有效数字比 float16 少。现在的 GPU 大多支持 bfloat16，训练时通常直接用它，循环里只多一个 `autocast`。

混合精度什么时候快、快多少，取决于硬件对 16 位计算的支持和模型里各类算子的比例，[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)讲怎样测。（源码：[`GradScaler`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/amp/grad_scaler.py#L53)。）

## 五、checkpoint 与恢复

### 1. 要存哪些状态

只为了以后推理，存模型的 `state_dict` 就够了。为了中断之后接着训练，要存的是「会影响之后每一步结果的全部状态」：

| 状态 | 从哪里取 | 不恢复会怎样 |
|---|---|---|
| 参数和 Buffer | `model.state_dict()` | 从随机初始化重新开始 |
| 优化器的统计量和超参数 | `optimizer.state_dict()` | 动量从 0 开始，头几步的步长变大 |
| 学习率调度器的位置 | `scheduler.state_dict()` | 学习率变化的时间点错开 |
| 梯度缩放倍数 | `scaler.state_dict()` | 倍数回到 65536，可能连续几步溢出 |
| 训练进度 | 自己记的 `epoch`、`global_step` | 不知道该训到哪里停 |
| 数据位置 | 上篇的 `epoch_rng`、`consumed` | 有的样本重读，有的漏读 |
| 随机数状态 | `torch.get_rng_state()`（CPU）<br/>`torch.cuda.get_rng_state_all()`（各张 GPU）<br/>`random.getstate()`（Python） | Dropout 等丢弃的位置与原来不同 |

Table: 恢复训练需要的状态

数据位置的两样东西，上篇的[「从中断处接着读」一章](/pytorch-training-system-dataloader-how-a-batch-is-made.html#六从中断处接着读)讲过：`epoch_rng` 是这一轮开始前数据顺序生成器的状态，`consumed` 是这一轮已经用完的 batch 数。

随机数状态那一行，漏掉不影响训练的正确性，只是结果不再和原来逐位相同。

### 2. 优化器的状态按位置对齐

模型的 `state_dict` 按名字对齐。优化器不一样：

```python title='AdamW 的 state_dict'
net = Net()
opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
F.cross_entropy(net(x), y).backward()
opt.step()
sd = opt.state_dict()
print(list(sd.keys()))
print(list(sd["state"].keys())[:3], sorted(sd["state"][0].keys()))
print(sd["param_groups"][0]["params"][:3])
```

```text title='输出'
['state', 'param_groups']
[0, 1, 2] ['exp_avg', 'exp_avg_sq', 'step']
[0, 1, 2]
```

内存里 `opt.state` 的键是 Parameter 对象，对象没法写进文件。导出时，每个参数按它在 `param_groups` 里出现的顺序编号：0、1、2……，`state` 的键和 `param_groups[i]["params"]` 里放的都是这个编号。加载时再按编号，依次分给新优化器里的第 0、1、2 个参数。

所以恢复时，传给优化器的参数顺序、分组必须和保存时一样。顺序换了会怎样，用两个形状相同的参数试一下，保存时是 `[a, b]`，加载时写成 `[b, a]`：

```python title='参数顺序换了，加载不报错，统计量对错了人'
a, b = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(2))
saved = torch.optim.AdamW([a, b], lr=0.1)
a.grad, b.grad = torch.tensor([0.5, 0.5]), torch.tensor([-2.0, -2.0])
saved.step()

loaded = torch.optim.AdamW([b, a], lr=0.1)                # 顺序反了
loaded.load_state_dict(saved.state_dict())
for name, p in (("a", a), ("b", b)):
    print(name, r(saved.state[p]["exp_avg"], 2), "->", r(loaded.state[p]["exp_avg"], 2))
```

```text title='输出'
a [0.05, 0.05] -> [-0.2, -0.2]
b [-0.2, -0.2] -> [0.05, 0.05]
```

![优化器状态按编号对齐：顺序反了，a 拿到 b 的动量](/img/in-post/pytorch-training-system-optimizer-mixed-precision-and-checkpoint-state-by-position.svg)

加载时只检查组数和每组的参数个数，个数对得上就不报错，a 从此带着 b 的动量往下走。形状不同的参数对错了，也要到 `step()` 时才报形状不匹配。

`param_groups` 里的超参数也存在里面。加载之后学习率是保存时的值，会覆盖构造优化器时写的 `lr`。（源码：[`Optimizer.state_dict`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/optimizer.py#L719)、[`Optimizer.load_state_dict`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/optimizer.py#L916)。）

### 3. 完整的保存与恢复函数

#### 3.1 先把构造写成一个函数

checkpoint 里只有数值，没有类定义，也没有「用什么优化器、怎样分组」。恢复时要先用和原来一样的代码，把对象全部构造出来，再往里填状态。所以把构造写成一个函数，开始训练和恢复训练都调它：

```python title='build：构造一次训练要用的全部对象'
def build(seed=0):
    torch.manual_seed(seed)
    model = Net().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    dataset = Toy(10)
    order_rng = torch.Generator().manual_seed(seed)       # 只管数据顺序
    batches = SkipBatches(BatchSampler(RandomSampler(dataset, generator=order_rng),
                                       batch_size=2, drop_last=False))
    loader = DataLoader(dataset, batch_sampler=batches, generator=order_rng)
    return SimpleNamespace(model=model, optimizer=optimizer, scheduler=scheduler,
                           scaler=scaler, loader=loader, batches=batches, order_rng=order_rng)
```

`GradScaler` 只在 GPU 上打开。关着的时候它原样放行，`state_dict()` 是空字典，保存和恢复的代码不用分两种情况写。

#### 3.2 保存

```python title='save_checkpoint'
def save_checkpoint(path, run, epoch, global_step, consumed, epoch_rng):
    checkpoint = {
        "model": run.model.state_dict(),
        "optimizer": run.optimizer.state_dict(),
        "scheduler": run.scheduler.state_dict(),
        "scaler": run.scaler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        # !ref save-data +1
        "consumed": consumed,
        "epoch_rng": epoch_rng,
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all(),       # 没有 GPU 时是空列表
        "rng_python": random.getstate(),
    }
    # !ref save-atomic +1
    torch.save(checkpoint, path + ".tmp")
    os.replace(path + ".tmp", path)
```

- [`consumed` 和 `epoch_rng`](#save-data) 就是上篇的两样数据位置，和模型写在同一个文件里，两边不会错开。
- [先写临时文件再改名](#save-atomic)：写到一半进程被杀时，原来那个完好的 checkpoint 还在。改名是一个不可分割的操作，要么是旧文件，要么是新文件。
- 模型的宽度、层数、学习率这些构造参数，也可以作为一个普通字典一起存进去。恢复时用它来构造，就不会和保存时对不上。

> [!NOTE] 用到 NumPy 随机数时
> `np.random.get_state()` 返回的元组里有 NumPy 数组。`torch.load` 默认 `weights_only=True`，只允许还原 Tensor、数字、字符串、元组、字典这类安全的类型，读到 NumPy 数组会报错。把数组转成 Tensor 再存，恢复时转回来即可。

#### 3.3 恢复

恢复按这个顺序走，前一步是后一步的前提：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：恢复训练的顺序：先用代码构造对象，再依次填入模型、优化器、调度器、数据位置和随机数状态
flowchart TB
    R0["<b>① 用代码构造全部对象，模型已在目标设备上</b><br/>checkpoint 里没有类定义，也没有分组方式"]
    R1["<b>② torch.load(path, map_location='cpu')</b><br/>先读到主机内存"]
    R2["<b>③ model.load_state_dict</b><br/>按名字对齐，键对不上就报错"]
    R3["<b>④ optimizer.load_state_dict</b><br/>按位置对齐，统计量转到对应参数所在的设备"]
    R4["<b>⑤ scheduler、scaler 各自 load_state_dict</b>"]
    R5["<b>⑥ 数据位置：拨回 epoch_rng，跳过 consumed 个 batch</b>"]
    R6["<b>⑦ 随机数状态放在最后</b><br/>构造模型时已经用掉了一些随机数"]
    R0 --> R1 --> R2 --> R3 --> R4 --> R5 --> R6
```

```python title='load_checkpoint'
def load_checkpoint(path, run):
    # !ref load-read
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    # !ref load-model
    run.model.load_state_dict(ckpt["model"])
    # !ref load-optim
    run.optimizer.load_state_dict(ckpt["optimizer"])
    # !ref load-sched +1
    run.scheduler.load_state_dict(ckpt["scheduler"])
    run.scaler.load_state_dict(ckpt["scaler"])
    # !ref load-data +1
    run.order_rng.set_state(ckpt["epoch_rng"])
    run.batches.skip = ckpt["consumed"]
    # !ref load-rng +2
    random.setstate(ckpt["rng_python"])
    torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
    torch.set_rng_state(ckpt["rng_cpu"])
    return ckpt["epoch"], ckpt["global_step"], ckpt["consumed"]
```

**说明**：

- ① 是调用它之前的 `build()`。模型要先 `.to(device)`，再加载优化器：[优化器加载时](#load-optim)会把每个参数的统计量转到这个参数当前所在的设备。模型还在 CPU 上就加载，统计量也留在 CPU 上，之后模型上了 GPU，`step()` 时两边设备不一致。
- ② [先读到 CPU](#load-read)：文件里的 Tensor 默认回到保存时的那张 GPU，多卡训练时会全挤到 0 号卡上；随机数状态也必须是 CPU 上的 Tensor。
- ⑤ 调度器的 `load_state_dict` 只恢复自己的计数，不碰优化器。但**构造**调度器会改写优化器的 `lr`，所以要先构造完调度器，再加载优化器，学习率才是存下来的那个。`build()` 里一次构造完，自然满足。
- ⑦ [随机数状态放在最后](#load-rng)：① 里初始化参数已经用掉一些随机数，更早恢复也会被后面的步骤推走。

> [!NOTE] 加载时的精度转换
> 优化器的统计量与参数精度不同时（比如参数是 bfloat16，统计量存的是 float32），`load_state_dict` 目前默认把统计量转成参数的精度，并给出 `FutureWarning`：以后的版本默认保留存下来的精度。想现在就明确选一种，用 `torch.optim.preserve_state_dtype_on_load`。

### 4. 验证：中断再恢复，与不中断逐位相同

把前面的部分合成一个训练函数。10 个样本、每 2 个一组，一轮 5 步，训练 3 轮共 15 步：

```python title='train：可以中断，也可以从 checkpoint 恢复'
def train(path, n_epochs=3, stop_after=None, resume=False):
    run = build()
    epoch, global_step, consumed = 0, 0, 0
    if resume:
        epoch, global_step, consumed = load_checkpoint(path, run)

    run.log = []
    run.model.train()
    while epoch < n_epochs:
        epoch_rng = run.order_rng.get_state()             # 这一轮开始前，还没生成排列
        run.batches.skip = consumed
        for inputs, targets, idx in run.loader:
            inputs, targets = inputs.to(device), targets.to(device)
            run.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                loss = F.cross_entropy(run.model(inputs), targets)
            run.scaler.scale(loss).backward()
            run.scaler.step(run.optimizer)
            run.scaler.update()
            run.scheduler.step()

            global_step += 1
            consumed += 1                                 # 更新完才算用掉
            run.log.append((global_step, idx.tolist(), round(loss.item(), 4)))
            if global_step == stop_after:                 # 模拟中断
                save_checkpoint(path, run, epoch, global_step, consumed, epoch_rng)
                return run
        epoch, consumed = epoch + 1, 0
    return run
```

在第 7 步之后中断，也就是第二轮用完 2 个 batch 的时候。再从文件恢复，训完剩下的 8 步，和一口气训完 15 步的比较：

```python title='第 7 步中断再恢复，与不中断比较'
def max_diff(p, q):
    return max((u - v).abs().max().item() for u, v in zip(p.values(), q.values()))


full = train("ckpt.pt")
train("ckpt.pt", stop_after=7)
resumed = train("ckpt.pt", resume=True)

print(full.log[7:10])
print(resumed.log[:3])
print(max_diff(full.model.state_dict(), resumed.model.state_dict()))
```

```text title='输出'
[(8, [5, 9], 0.5266), (9, [0, 6], 0.8919), (10, [4, 8], 1.2825)]
[(8, [5, 9], 0.5266), (9, [0, 6], 0.8919), (10, [4, 8], 1.2825)]
0.0
```

![第 7 步中断再恢复：两段拼起来与不中断的 15 步相同](/img/in-post/pytorch-training-system-optimizer-mixed-precision-and-checkpoint-resume-steps.svg)

**说明**：

- 恢复后的第 8 步读到 `[5, 9]`，正是第二轮剩下的第一个 batch；每一步的 loss 都与不中断时相同。
- `state_dict` 里包括全部参数和 BatchNorm 的 Buffer，最大差是 0.0，也就是**逐位相同**，不是「差得很小」。优化器里的 `exp_avg`、`exp_avg_sq` 逐个比过，也相同。
- GPU 上有些算子每次运行的结果本来就略有不同，要做到逐位相同，还要打开 `torch.use_deterministic_algorithms(True)`。

> [!NOTE] 数据顺序要用自己的生成器
> `build()` 给数据顺序单独建了 `order_rng`。如果不传 `generator`，DataLoader 每次新建迭代器都会从全局生成器里抽一个数。恢复时，全局状态刚拨回中断那一刻，马上又被多抽一次，后面 Dropout 丢弃的位置就全错开了。

### 5. 漏掉优化器状态会怎样

训练恢复时最容易漏的是优化器：模型加载成功，loss 接着降，看起来一切正常。把 checkpoint 里的某一样换成刚构造时的样子，再恢复，看最后的参数差多少：

```python title='分别漏掉一样，与不中断比较'
fresh = build()


def resume_without(**replaced):
    ckpt = torch.load("ckpt.pt", weights_only=True)
    ckpt.update(replaced)
    torch.save(ckpt, "broken.pt")
    run = train("broken.pt", resume=True)
    a, b = dict(full.model.named_parameters()), dict(run.model.named_parameters())
    return round(max_diff(a, b), 3), [loss for _, _, loss in run.log[:3]]


print("不漏  ", resume_without())
print("优化器", resume_without(optimizer=fresh.optimizer.state_dict()))
print("调度器", resume_without(scheduler=fresh.scheduler.state_dict()))
print("随机数", resume_without(rng_cpu=torch.Generator().manual_seed(0).get_state()))
print("已消费", resume_without(consumed=0))
os.remove("ckpt.pt")
os.remove("broken.pt")
```

```text title='输出'
不漏   (0.0, [0.5266, 0.8919, 1.2825])
优化器 (0.046, [0.5266, 0.9112, 1.7018])
调度器 (0.004, [0.5266, 0.8919, 1.2825])
随机数 (0.011, [1.3497, 0.774, 1.4382])
已消费 (0.016, [0.7196, 2.7394, 0.9522])
```

每行第一个数是与不中断相比的参数最大差，后面是恢复后头三步的 loss。

**说明**：

- **都不报错**，训练照常往下跑。
- **漏掉优化器，参数偏得最多，而恢复后第一步的 loss 却完全一样。** loss 是更新之前算的，这时参数还没变。看 loss 曲线发现不了，要比较参数才看得出来。
- 偏差来自两处。一是 `exp_avg`、`exp_avg_sq` 清零、步数归 0，每个参数都退回[第二章第 2 节](#2-stepadamw-连走两步)的「第一步」：不管梯度多大，步长都等于学习率。二是 `lr` 存在优化器的 `param_groups` 里，也一起回到了初始的 0.01，而不中断时这一步已经降到 0.005。实测恢复后第一步，`embed.weight` 平均改动 0.0100，不中断时是 0.0016，差了 6 倍。
- **漏掉调度器**，学习率下一次减半的时间推迟了，差别要晚几步才出现。
- **漏掉随机数状态**，Dropout 丢弃的位置不同，所以第一步的 loss 就不一样。这不是错误，只是不能逐位复现。
- **`consumed` 记成 0**，第二轮的前两个 batch 重读一遍，总共多训练了 2 步。

> [!NOTE] Java 经验参照：恢复训练与重启有状态服务
> 这和重启一个有状态的消费服务是同一类问题：只把业务对象的字段读回来（相当于只加载权重）不够，还要恢复消费位点（`epoch`、`consumed`）、定时任务的进度（scheduler）和内存里累积的统计（优化器的动量）。不同之处在于，漏掉其中一项时训练不会报错，loss 曲线上也不一定看得出来。

> [!NOTE] 包了 compile、DDP 或 FSDP 之后
> - **键会多出前缀**：`torch.compile(model)` 返回的外层模块，键前面多 `_orig_mod.`；`DistributedDataParallel` 多 `module.`。存里面那个模型的 `state_dict`（`model._orig_mod`、`model.module`），以后不包也能加载。
> - **FSDP 要先包模型、再建优化器**：它会把 Parameter 换成分片后的新对象。优化器拿的是引用，先建优化器，手里就还是旧对象，`step()` 改不到真正参与计算的参数。
> - **分片之后不能只用 `torch.save`**：每个 rank 只有自己那一份，保存和恢复要用 `torch.distributed.checkpoint`，见[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)。

## 六、本文小结

### 1. 要点回顾

- 模型和优化器指向同一批 Parameter 对象。`backward()` 把梯度写在对象的 `.grad` 上，`step()` 读 `.grad` 并原地改值，下一次前向读到新值。
- 优化器有两个数据结构：`param_groups` 放 Parameter 的引用和每组的超参数；`state` 以 Parameter 为键放每个参数的统计量，第一次 `step()` 才创建。float32 加 Adam 类优化器，每个参数 16 字节，一半在优化器里。
- AdamW 的第一步只看梯度的符号，步长都等于学习率；之后方向一致的参数走大步，来回摆动的走小步。
- `.grad` 是累加的，每步之前要清；有意不清就是梯度累积，每份的 loss 要按总数归一，有 BatchNorm 时与整批不等价。
- `.grad` 为 `None` 的参数 `step()` 整个跳过，权重衰减也不做。`requires_grad_(False)` 只冻结 Parameter，BatchNorm 的 Buffer 要靠 `.eval()` 才不动。
- 裁剪放在 `backward()` 之后、`step()` 之前；调度器放在 `step()` 之后。
- 混合精度不改参数的精度，改的是算子执行时的精度。float16 需要 `GradScaler`：放大 loss 避开下溢，溢出就跳过这一步并把倍数减半。bfloat16 不需要。
- 恢复训练要恢复模型、优化器、调度器、缩放器、训练进度、数据位置和随机数状态。都恢复了，参数与不中断时逐位相同；漏掉优化器不报错，loss 上也不容易看出来，但参数已经偏了。
- 模型按名字对齐，优化器按位置对齐。先构造全部对象、模型放到设备上，再加载优化器；随机数状态最后恢复。

### 2. 两篇合起来：一次迭代怎样转，断了怎样接

两篇共同的问题是：**一次训练迭代里，数据、模型、优化器怎样配合；中断之后，怎样接得和没断过一样？**

1. **先有顺序，再有数据。** Sampler 给出样本的编号，分好组派给 worker，worker 取样本、拼成 batch，主进程按派发的顺序交出（上篇[第二章](/pytorch-training-system-dataloader-how-a-batch-is-made.html#二索引样本与-batch)、[第三章](/pytorch-training-system-dataloader-how-a-batch-is-made.html#三worker-进程)）。随机数分两处管：样本顺序由主进程的 `generator` 定，数据增强由每个 worker 的种子定（上篇[第四章](/pytorch-training-system-dataloader-how-a-batch-is-made.html#四随机性)）。
2. **batch 送上 GPU，训练循环不停下来等。** `pin_memory` 把中转拷贝挪到另一个线程，`non_blocking` 让 CPU 发出拷贝就往下走（上篇[第五章](/pytorch-training-system-dataloader-how-a-batch-is-made.html#五从主机内存到-gpu)）。
3. **模型和优化器靠同一批 Parameter 对象配合。** `backward()` 把梯度写在上面，`step()` 读梯度、原地改值，下一次前向读到的就是新值（[第二章](#二optimizer拿着同一批-parameter-的引用)）。
4. **这几步按固定的顺序拼成循环**（[第三章](#三完整的循环)）。混合精度换的是算子执行时的精度，参数仍是 float32（[第四章](#四混合精度循环的一个变体)）。
5. **存盘就是把每个对象的状态收齐。** DataLoader 一侧是这一轮开始前 `generator` 的状态和已经用完的 batch 数（上篇[第六章](/pytorch-training-system-dataloader-how-a-batch-is-made.html#六从中断处接着读)）；其余是模型、优化器、调度器、缩放器、训练进度和随机数状态（[第五章](#五checkpoint-与恢复)）。
6. **全部放回去，再往下训练，参数与不中断时逐位相同**（[第五章](#五checkpoint-与恢复)）。

一样东西要不要存，两篇用的是同一个判断：**下一次迭代会读到它，又没法重新算出来，就要存。**优化器的动量、数据读到哪里都是这样；计算图每一步都重新建，所以不用存。

### 3. 本篇涉及的源码位置

| 路径 | 内容 |
|---|---|
| [`torch/optim/optimizer.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/optimizer.py) | `Optimizer` 基类：`param_groups`、`state`、`zero_grad`、`state_dict`、`load_state_dict` |
| [`torch/optim/adam.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/adam.py)<br/>[`torch/optim/adamw.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/adamw.py) | Adam 的更新规则；`AdamW` 是解耦权重衰减的 `Adam` |
| [`torch/optim/lr_scheduler.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/lr_scheduler.py) | 学习率调度器 |
| [`torch/amp/autocast_mode.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/amp/autocast_mode.py)<br/>[`torch/amp/grad_scaler.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/amp/grad_scaler.py) | autocast 的 Python 入口；`GradScaler` |
| [`torch/nn/utils/clip_grad.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/utils/clip_grad.py) | `clip_grad_norm_` |
| [`torch/serialization.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/serialization.py) | `torch.save`、`torch.load` |

Table: 本篇涉及的源码位置

## 七、自测

1. `opt = AdamW(net.parameters())` 刚构造完，`len(opt.state)` 是多少？什么时候变？

   <details markdown="1"><summary>答案</summary>

   0。第一次 `step()` 时才为每个有梯度的参数建一项（`step`、`exp_avg`、`exp_avg_sq`）。`Net` 走一步之后是 12。见[第二章第 1 节](#1-它持有什么param_groups-与-state)。
   </details>

2. AdamW 第一步，两个参数的梯度分别是 0.5 和 −1.0，学习率 0.1，不计权重衰减。它们各变化多少？第二步梯度变成 −0.5 和 −1.0，哪个走得更远？

   <details markdown="1"><summary>答案</summary>

   第一步都是 0.1，方向与梯度相反（−0.1 和 +0.1），因为 $$\hat m / \sqrt{\hat v} = g / \lvert g \rvert$$，只剩符号。第二步，第一个参数的方向反了，步长只有约 0.005；第二个方向一致，仍是 0.1。见[第二章第 2 节](#2-stepadamw-连走两步)。
   </details>

3. 4 个样本的梯度是 2、4、6、12，分成 `[2, 4, 6]` 和 `[12]` 两份做梯度累积。每份取平均再除以 2，得到多少？正确的整批梯度是多少？

   <details markdown="1"><summary>答案</summary>

   $$4/2 + 12/2 = 8$$；整批是 $$(2 + 4 + 6 + 12)/4 = 6$$。两份大小不同，应该各自求和再除以总数 4。见[第二章第 3 节](#3-grad清零与梯度累积)。
   </details>

4. 一个参数 `requires_grad=False`，但在优化器里，而且优化器设了 `weight_decay=0.1`。`step()` 之后它的值会不会因为权重衰减而变小？

   <details markdown="1"><summary>答案</summary>

   不会。它的 `.grad` 是 `None`，`step()` 遇到 `.grad is None` 的参数整个跳过，衰减也不做。见[第二章第 4 节](#4-参数组与冻结)。
   </details>

5. 对一个 `Block` 的所有参数 `requires_grad_(False)`，模型在 `train()` 状态下跑前向。这个 `Block` 里 BatchNorm 的 `running_mean` 变不变？

   <details markdown="1"><summary>答案</summary>

   变。`running_mean` 是 Buffer，由训练状态下的前向更新，与 `requires_grad` 无关。要让它不变，对这个 `Block` 调 `.eval()`，并且每次 `model.train()` 之后重调。见[第二章第 4 节](#4-参数组与冻结)。
   </details>

6. 放大倍数是 65536，某个梯度的真实值是 2.0。这一步会发生什么？下一步倍数是多少，这个梯度还会不会溢出？

   <details markdown="1"><summary>答案</summary>

   2.0 × 65536 = 131072，超过 65504，变成 inf，这一步不更新参数，倍数减到 32768。下一步 2.0 × 32768 = 65536，仍然超过 65504，再跳过一次，倍数减到 16384，这时是 32768，能存。见[第四章第 2 节](#2-gradscaler给-float16-的梯度留出范围)。
   </details>

7. 用 bfloat16 做混合精度训练，需不需要 `GradScaler`？为什么？

   <details markdown="1"><summary>答案</summary>

   不需要。`GradScaler` 解决的是 float16 表示范围小的问题；bfloat16 的指数位数与 float32 相同，范围一样大。见[第四章第 2 节](#2-gradscaler给-float16-的梯度留出范围)。
   </details>

8. 保存时优化器的参数顺序是 `[a, b]`，恢复时写成了 `[b, a]`，两者形状相同。会不会报错？

   <details markdown="1"><summary>答案</summary>

   不会。优化器按编号对齐，加载时只检查组数和每组的参数个数。a 会拿到 b 的 `exp_avg` 和 `exp_avg_sq`。见[第五章第 2 节](#2-优化器的状态按位置对齐)。
   </details>

9. 恢复训练时只加载了模型的 `state_dict`，优化器是新建的。恢复后第一步的 loss 与不中断时相比怎样？能不能据此判断恢复对了？

   <details markdown="1"><summary>答案</summary>

   相同（数据和随机数状态都恢复了的话），因为 loss 是用更新前的参数算的。不能据此判断：从这一步的更新开始，步长就不对了，例子里训完 15 步，参数最大差 0.046。见[第五章第 5 节](#5-漏掉优化器状态会怎样)。
   </details>

[^q0]: **持有**：模型持有 Parameter（值和 `.grad`）与 Buffer；优化器的 `param_groups` 持有同一批 Parameter 的引用和超参数，`state` 持有每个参数的统计量；Autograd 持有这次前向的计算图。**读写**：前向读参数、训练状态下写 Buffer；`backward()` 写 `.grad`；`step()` 读 `.grad`、写参数和 `state`；`zero_grad()` 清 `.grad`。详见[第一章](#一总览拿到-batch-之后)、[第二章](#二optimizer拿着同一批-parameter-的引用)。

[^q1]: 模型、优化器、调度器、梯度缩放器各自的 `state_dict`，训练进度（`epoch`、`global_step`），数据位置（这一轮开始前的 `epoch_rng` 和已用完的 batch 数 `consumed`），以及随机数状态。先用同样的代码构造全部对象，模型放到设备上，再依次加载，随机数状态最后。都恢复了，参数与不中断时逐位相同；只恢复模型不报错，第一步的 loss 也一样，但优化器的统计量从 0 开始，参数从这一步起就偏了。详见[第五章](#五checkpoint-与恢复)。
