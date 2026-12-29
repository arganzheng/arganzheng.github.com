---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（06）：训练系统（下）——Optimizer、混合精度与 checkpoint"
subtitle: "The Training System, Part 2: Optimizer, Mixed Precision and Checkpoints"
tags: [PyTorch, AI, AI-Infra]
catalog: true
date: 2026-02-23 12:00:00
updated: 2026-12-29
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

[《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html)讲了模型对象自己：参数登记在哪里、怎样被遍历、怎样导出成 `state_dict`。训练时模型只是其中一个对象，旁边还有优化器、数据管线，可能还有梯度缩放器和学习率调度器。它们各自持有状态，在每一步里按固定的顺序读写同一批 Parameter。

> **一次训练迭代里，模型、优化器、数据管线各自持有什么、谁读谁写？训练中断之后，要恢复哪些状态才能接着原来的轨迹走？[^q0]**

## 一、总览：一次迭代里的对象

本文按一次迭代里出场的顺序讲：先是持有参数引用的 Optimizer（第二章），再是供给 batch 的数据管线（第三章），然后把循环拼完整（第四章），加上混合精度这个变体（第五章），最后是把所有状态存下来再恢复（第六章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先讲循环里的两个对象 Optimizer 与数据管线，再拼成完整的循环和它的混合精度变体，最后把循环里所有状态存下来再恢复
flowchart TB
    subgraph OBJ["循环里的两个对象（第二、三章）"]
        direction TB
        C2["<b>Optimizer（第二章）</b><br/>• param_groups 与 state 两个数据结构<br/>• step() 改参数，.grad 的累加与清零<br/>• 每个参数 16 字节"]
        C3["<b>数据管线（第三章）</b><br/>• Dataset、Sampler、DataLoader 的分工<br/>• collate_fn、worker 进程与队列<br/>• pin_memory 与 non_blocking"]
        C2 -->|"step() 要的梯度来自一个 batch"| C3
    end
    subgraph LOOP["循环与它的变体（第四、五章）"]
        direction TB
        C4["<b>完整的循环（第四章）</b><br/>• 训练函数与评估函数<br/>• 四种常见错误<br/>• 梯度裁剪、学习率调度器的位置"]
        C5["<b>混合精度（第五章）</b><br/>• autocast 改算子的执行精度<br/>• GradScaler 给 float16 梯度留范围"]
        C4 -->|"同一个循环换成低精度执行"| C5
    end
    C6["<b>checkpoint 与恢复（第六章）</b><br/>• 要存哪些状态<br/>• 恢复的顺序<br/>• 漏掉优化器状态会怎样"]
    C3 -->|"两个对象拼进一次迭代"| C4
    C5 -->|"循环里每个对象的状态都要存"| C6
    classDef obj fill:#e3f2fd,stroke:#1565c0;
    classDef loop fill:#e8f5e9,stroke:#2e7d32;
    classDef ckpt fill:#fff3e0,stroke:#ef6c00;
    class C2,C3 obj;
    class C4,C5 loop;
    class C6 ckpt;
```

**说明**：

- **Optimizer**：`param_groups` 持有和模型同一批 Parameter 的引用，`state` 放每个参数的统计量；`step()` 读 `.grad`、原地改值（[第二章](#二optimizer拿着同一批-parameter-的引用)）。
- **数据管线**：Sampler 给顺序，Dataset 给样本，`collate_fn` 拼 batch，worker 进程经队列交回主进程，再拷到 GPU（[第三章](#三数据管线一个-batch-是怎么造出来的)）。
- **完整的循环**：把两个对象和前向、反向拼成训练与评估函数，漏一行或放错位置就出问题（[第四章](#四完整的循环)）。
- **混合精度**：循环不变，算子换成低精度执行；float16 要 `GradScaler`（[第五章](#五混合精度循环的一个变体)）。
- **checkpoint 与恢复**：模型、优化器、调度器、缩放器和训练进度都要存，按固定顺序恢复（[第六章](#六checkpoint-与恢复)）。

例子沿用[《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html)的 `Net`：一个 `Linear` 接两个带 BatchNorm 的残差块，再接 Dropout 和输出层，共 12 个 Parameter、243 个数。训练它的循环：

```python title='训练循环'
model = Net().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)

model.train()
for inputs, targets in loader:
    inputs = inputs.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)

    optimizer.zero_grad(set_to_none=True)
    outputs = model(inputs)
    loss = F.cross_entropy(outputs, targets)
    loss.backward()
    optimizer.step()
```

文中的代码片段都假定先执行了下面这段准备代码（`Net` 的定义与[《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html)相同）：

<details markdown="1"><summary>公共准备代码：import、Net 的定义、一个固定的 batch</summary>

```python title='公共准备代码'
import os

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, get_worker_info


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


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)                # 固定随机种子，x、y 每次运行都相同
x = torch.randn(16, 4)              # 一个固定的 batch：16 个样本，4 个特征
y = torch.randint(0, 3, (16,))      # 16 个标签，取值 0、1、2
```

</details>

循环体的五行各动了哪些状态：

![一次训练迭代里各对象的状态读写](/img/in-post/pytorch-module-train-iteration-timeline.svg)

| 对象 | 它持有的状态 | 谁写 | 谁读 |
|---|---|---|---|
| Module | Parameter 的值 | `optimizer.step()` | 前向 |
| ^^ | Parameter 的 `.grad` | `loss.backward()` 写入<br/>`optimizer.zero_grad()` 清空 | `optimizer.step()` |
| ^^ | Buffer，如 BatchNorm 的 `running_mean` | 训练状态下的前向 | 评估状态下的前向 |
| Optimizer | `param_groups`：超参数和 Parameter 的引用 | 构造时<br/>学习率调度器改 `lr` | `step()` |
| ^^ | `state`：每个参数的动量等统计量 | `step()` | `step()` |
| DataLoader | 这一轮的索引顺序、已经取到第几个 batch | 迭代器 | 迭代器 |
| Autograd | 这次前向的计算图和中间结果 | 前向 | `backward()`，用完释放 |

Table: 一次迭代里各对象持有的状态和读写者

整套机制靠一件事连起来：模型和优化器指向**同一批 Parameter 对象**。`backward()` 把梯度写在这些对象上，`step()` 从同一批对象上读梯度、改它们的值，下一次前向读到的就是新值。

本文的章节安排：

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | Optimizer | `param_groups` 和 `state` 两个数据结构<br/>AdamW 一步对三个数做了什么<br/>`.grad` 的累加与清零<br/>参数组<br/>冻结参数冻住了什么<br/>每个参数 16 字节 |
| 三 | 数据管线 | Dataset、Sampler、DataLoader 的分工<br/>`collate_fn`<br/>worker 进程与队列<br/>从主机内存到 GPU |
| 四 | 完整的循环 | 训练与评估函数<br/>四种常见错误<br/>梯度裁剪和学习率调度器放在哪一行 |
| 五 | 混合精度 | autocast 改了什么<br/>GradScaler 的一次迭代 |
| 六 | checkpoint 与恢复 | 要存哪些状态<br/>优化器的 `state_dict` 长什么样<br/>恢复的顺序<br/>不恢复优化器状态会怎样 |
| 七 | 本文小结 | 含源码位置 |
| 八 | 自测 | 8 道题 |

Table: 本文的章节安排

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

### 2. `step()`：AdamW 一步对三个数做了什么

`optimizer.step()` 不算梯度，它只读每个参数的 `.grad`，按更新规则原地改参数的值。拿一个只有三个数的参数走一步 AdamW，手算一遍：

```python title='三个数的参数，AdamW 走一步'
w = nn.Parameter(torch.tensor([1.0, -2.0, 3.0]))
o = torch.optim.AdamW([w], lr=0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
w.grad = torch.tensor([0.5, -1.0, 0.0])
o.step()
r = lambda t, n: [round(v, n) for v in t.tolist()]
print(r(w, 6), r(o.state[w]['exp_avg'], 6), r(o.state[w]['exp_avg_sq'], 8))
```

| 步骤 | 公式 | 第 0 个数 | 第 1 个数 | 第 2 个数 |
|---|---|---:|---:|---:|
| 参数 $$w$$ | | 1.0 | −2.0 | 3.0 |
| 梯度 $$g$$ | | 0.5 | −1.0 | 0.0 |
| ① 权重衰减 | $$w \leftarrow w\,(1 - \text{lr} \cdot \lambda)$$ | 0.999 | −1.998 | 2.997 |
| ② 一阶平均 `exp_avg` | $$m = 0.9\,m + 0.1\,g$$ | 0.05 | −0.1 | 0.0 |
| ③ 二阶平均 `exp_avg_sq` | $$v = 0.999\,v + 0.001\,g^2$$ | 0.00025 | 0.001 | 0.0 |
| ④ 偏差修正 | $$\hat m = m / (1 - 0.9^1)$$ | 0.5 | −1.0 | 0.0 |
| ^^ | $$\hat v = v / (1 - 0.999^1)$$ | 0.25 | 1.0 | 0.0 |
| ⑤ 更新 | $$w \leftarrow w - \text{lr} \cdot \hat m / (\sqrt{\hat v} + \epsilon)$$ | 0.899 | −1.898 | 2.997 |

Table: AdamW 一步的手算（lr = 0.1，λ = 0.01，m 和 v 的初值是 0）

```text title='torch 的输出'
[0.899, -1.898, 2.997] [0.05, -0.1, 0.0] [0.00025, 0.001, 0.0]
```

**说明**：

- 手算和 `torch` 的结果一致。
- 前两个数的梯度大小差一倍（0.5 和 −1.0），更新的步长却都是 0.1。第一步里 $$\hat m / \sqrt{\hat v} = g / \lvert g \rvert$$，只剩符号。Adam 用二阶平均把每个参数的步长归一化，这是它与 SGD 最大的区别。
- 第 2 个数梯度是 0，仍然从 3.0 变成了 2.997：权重衰减直接作用在参数上，不经过梯度。这是 AdamW 里的 W（decoupled weight decay）。
- ②③ 更新的是 `state` 里的两个 Tensor，①⑤ 更新的是参数本身，都是原地操作。对象没有换，模型下一次前向用到的就是新值。

（源码：[`_single_tensor_adam`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/adam.py#L348)，`AdamW` 是打开了 `decoupled_weight_decay` 的 `Adam`。）

### 3. `.grad`：累加与清零

`backward()` 往 `.grad` 里写的方式是累加（[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)讲过）：

```python title='连续两次 backward，再清零'
w = nn.Parameter(torch.tensor([1.0, 2.0]))
o = torch.optim.SGD([w], lr=0.1)
(w * torch.tensor([3.0, 4.0])).sum().backward(); print(w.grad.tolist())
(w * torch.tensor([3.0, 4.0])).sum().backward(); print(w.grad.tolist())
o.zero_grad(); print(w.grad)
```

```text title='输出'
[3.0, 4.0]
[6.0, 8.0]
None
```

**说明**：

- 第二次 `backward()` 之后梯度是两次之和。每步之前不清零，`step()` 用的就是历史上所有梯度的累加。
- `zero_grad()` 默认 `set_to_none=True`：把 `.grad` 设成 `None`，不是填 0。这样省一次写内存，而且 `step()` 遇到 `.grad is None` 的参数会直接跳过。
- 累加也可以是有意的。显存放不下大 batch 时，连续做 k 次前向和 `backward()` 再 `step()` 一次，每次的 loss 除以 k，累加出的梯度就相当于 k 倍 batch 的梯度。这种写法叫梯度累积。它有两个前提：
  - 各个小 batch 的样本数（语言模型是有效 token 数）相同。不同时不能简单除以 k，要按总数归一；
  - 模型里没有 BatchNorm。`Net` 里有，每个小 batch 各用自己的均值方差做归一化，累加出的梯度与整批算的不相等。

### 4. 参数组：不同的参数用不同的超参数

```python title='两个参数组：前面的层学习率小，输出层学习率大'
optimizer = torch.optim.AdamW([
    {"params": list(net.embed.parameters()) + list(net.blocks.parameters()), "lr": 1e-5},
    {"params": net.head.parameters(), "lr": 1e-3},
], weight_decay=0.01)
```

列表里每个字典成为 `param_groups` 的一项，字典里没写的超参数（这里的 `weight_decay`）用构造函数的默认值。常见的分法：

- 微调预训练模型：原有的层用小学习率，新加的输出层用大学习率；
- bias 和归一化层的参数不做权重衰减（`weight_decay=0`），其余参数做。

一个 Parameter 只能出现在一个组里，重复出现会报错。

### 5. 冻结参数冻住了什么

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

### 6. 每个参数 16 字节

用 float32 和 Adam 类优化器训练时，一个标量参数在显存里对应四个同样大小的数：

![FP32 + Adam(W) 下每个参数的 16 字节](/img/in-post/pytorch-module-16-bytes-per-parameter.svg)

`Net` 有 243 个参数，走一步之后 `state` 里的 `exp_avg` 和 `exp_avg_sq` 合计 486 个数，正好两倍。优化器状态占这 16 字节里的 8 字节，正好一半；激活值另算。混合精度不减少这 16 字节，减少的是激活值。[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)把这几块放在一起算；多卡训练时，[《分布式 PyTorch（上）》](/pytorch-distributed-ddp-and-fsdp2.html)的 ZeRO 最先切分的是优化器状态，FSDP 把参数、梯度和优化器状态一起切。

## 三、数据管线：一个 batch 是怎么造出来的

### 1. 三个角色

| 角色 | 回答的问题 | 接口 |
|---|---|---|
| Dataset | 第 i 个样本是什么 | `__len__()`、`__getitem__(i)` |
| Sampler | 按什么顺序取 | 迭代出一串索引 |
| DataLoader | 怎样把样本拼成 batch、用几个进程取 | 迭代出一个个 batch |

Table: Dataset、Sampler、DataLoader 的分工

一个 10 个样本的数据集，每个样本除了特征和标签，还返回自己的索引和处理它的 worker 编号，方便观察：

```python title='Toy 数据集'
class Toy(Dataset):
    def __init__(self, n=10):
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(n, 4, generator=g)
        self.y = torch.randint(0, 3, (n,), generator=g)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        info = get_worker_info()
        return self.x[i], self.y[i], i, -1 if info is None else info.id
```

`DataLoader` 根据参数自己建 Sampler：

```python title='shuffle 决定用哪个 Sampler'
ds = Toy(10)
dl = DataLoader(ds, batch_size=4, shuffle=False)
print(type(dl.sampler).__name__, [batch[2].tolist() for batch in dl])   # batch[2] 是样本索引

dl = DataLoader(ds, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(0))
print(type(dl.sampler).__name__, [batch[2].tolist() for batch in dl])
print([batch[2].tolist() for batch in dl])
```

```text title='输出'
SequentialSampler [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
RandomSampler [[3, 7, 5, 2], [0, 8, 1, 6], [9, 4]]
[[1, 3, 2, 7], [5, 9, 0, 6], [4, 8]]
```

**说明**：

- `sampler` 一次给一个索引，`batch_sampler`（`BatchSampler`）把它们每 `batch_size` 个包成一个列表。DataLoader 实际发给 worker 的是这些索引列表。
- `shuffle=True` 用 `RandomSampler`：每一轮是 0～9 的一个新排列，每个样本恰好出现一次。上面连续迭代两次，得到两个不同的排列。
- 10 个样本、batch 大小 4，最后一个 batch 只有 2 个。`drop_last=True` 会丢掉它，得到 2 个 batch。BatchNorm 遇到只有 1 个样本的 batch 会出错，所以训练时常开。
- 顺序由 `generator` 的随机数状态决定。要让数据顺序可复现，就要固定它的种子。每次开始迭代 `dl`，会先用它抽一个给 worker 用的 `base_seed`，再生成排列，所以单独打印 `list(dl.batch_sampler)` 得到的不是训练时的顺序。多卡训练用的 `DistributedSampler` 另外负责把索引分给各个进程。

不能按索引随机访问的数据（日志流、比本地磁盘还大的数据、在线生成的数据）实现 `IterableDataset`，只提供 `__iter__`。它没有 Sampler；多个 worker 时每个 worker 都会各自把整个流读一遍，要在 `__iter__` 里用 `get_worker_info()` 自己分片。

### 2. `collate_fn`：把样本拼成 batch

一个 batch 从索引到 Tensor 要经过四步。以上面 `shuffle=True` 时的第一个 batch 为例：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：一个 batch 的产生过程：Sampler 出索引，BatchSampler 分组，Dataset 取样本，collate_fn 拼成 batch
flowchart TB
    S["<b>RandomSampler</b><br/>把 0 到 9 打乱，一次给一个索引：3、7、5、2、0、8……"]
    BS["<b>BatchSampler</b><br/>每 4 个包成一个列表：#91;3, 7, 5, 2#93;"]
    DS["<b>Dataset.__getitem__</b><br/>• 对列表里的每个索引调用一次，得到 4 个样本<br/>• 每个样本的特征形状是 (4,)，标签是零维 Tensor"]
    CO["<b>collate_fn</b><br/>把 4 个样本的同一个字段堆在一起"]
    B["<b>一个 batch</b><br/>特征形状 (4, 4)，标签形状 (4,)"]

    S --> BS
    BS --> DS
    DS --> CO
    CO --> B

    classDef out fill:#e8f5e9,stroke:#2e7d32;
    class B out;
```

后两步在同一个地方做：拿到一个索引列表，对每个索引调 `dataset[i]`，再把得到的样本列表交给 `collate_fn`（`num_workers=0` 时在主进程里，否则在 worker 进程里，见下一节）。默认的 `collate_fn` 按位置把各个样本的同一个字段堆起来：

```python title='默认 collate 的结果'
xb, yb, ib, wb = next(iter(DataLoader(ds, batch_size=4)))
print(tuple(xb.shape), xb.dtype, tuple(yb.shape), yb.dtype, ib.tolist())
```

```text title='输出'
(4, 4) torch.float32 (4,) torch.int64 [0, 1, 2, 3]
```

**说明**：

- 4 个形状 `(4,)` 的特征堆成 `(4, 4)`；4 个零维的标签堆成 `(4,)`；Python 整数的索引变成一个整数 Tensor。
- 堆叠要求各样本同一字段的形状相同。变长序列形状不同，要自己写 `collate_fn`，在里面补齐：

```python title='变长序列的 collate_fn'
def collate_fn(batch):
    sequences, labels = zip(*batch)
    padded = pad_sequence(sequences, batch_first=True, padding_value=0)
    return padded, torch.tensor(labels)
```

（源码：[`default_collate`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/_utils/collate.py#L340)。）

### 3. worker 进程与队列

`num_workers=0` 时，取样本和拼 batch 都在主进程里做，训练循环要等它做完才能继续。`num_workers > 0` 时，这部分工作交给子进程：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：DataLoader 的进程与队列：主进程发索引，worker 进程取样本并拼 batch，结果经队列回到主进程
flowchart TB
    subgraph main["主进程"]
        SM["<b>BatchSampler</b><br/>产生一个 batch 的索引列表"]
        IQ["<b>index_queue</b><br/>每个 worker 一个，主进程轮流往里放"]
        RQ["<b>worker_result_queue</b><br/>所有 worker 共用"]
        PIN["<b>pin_memory 线程</b><br/>pin_memory=True 时才有：把 batch 拷进锁页内存"]
        IT["<b>训练循环</b><br/>for inputs, targets in loader"]
    end
    subgraph workers["worker 进程（num_workers 个）"]
        GI["<b>Dataset.__getitem__(i)</b><br/>读盘、解码、预处理"]
        CO["<b>collate_fn</b><br/>拼成 batch"]
    end
    SM --> IQ
    IQ --> GI
    GI --> CO
    CO --> RQ
    RQ --> PIN
    PIN --> IT

    classDef knob fill:#fff8e1,stroke:#f9a825;
    classDef par fill:#e3f2fd,stroke:#1565c0;
    class IQ,RQ,PIN knob;
    class GI,CO par;
```

用 2 个 worker 迭代 `Toy`，打印每个 batch 的样本索引和处理它的 worker 编号：

```python title='两个 worker 轮流出 batch'
dl = DataLoader(ds, batch_size=2, num_workers=2)
print([(b[2].tolist(), b[3].tolist()) for b in dl])
print(dl.prefetch_factor)
```

```text title='输出'
[([0, 1], [0, 0]), ([2, 3], [1, 1]), ([4, 5], [0, 0]), ([6, 7], [1, 1]), ([8, 9], [0, 0])]
2
```

**说明**：

- **一个 batch 由一个 worker 从头做到尾**：取这个 batch 的全部样本，再 `collate`。batch 0、2、4 是 worker 0 做的，batch 1、3 是 worker 1 做的，主进程轮流派发。
- **交给训练循环的顺序与派发的顺序一致**。worker 1 先做完也要等 worker 0 的那个 batch 先交出去，所以一个慢的样本会卡住后面已经做好的 batch。
- **预取有上限**：主进程最多预先派出 `num_workers × prefetch_factor` 个 batch 的索引（这里是 2 × 2 = 4），训练循环取走一个才补派一个。消费得慢，生产自然停下，不会无限堆积。（源码：[`_try_put_index`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/dataloader.py#L1532)。）
- **worker 是进程，不是线程**。Python 的预处理代码受 GIL 限制，多线程不能并行，所以用多进程。代价是 Dataset 对象要复制到每个子进程里，做好的 batch 要经过进程间通信传回主进程（Tensor 的数据放在共享内存里，传的是句柄）。
- **worker 默认每一轮重新启动**。进程启动和 Dataset 初始化慢的时候，用 `persistent_workers=True` 让它们跨轮保留。

{% include anim.html name="pytorch-training-system-optimizer-dataloader-and-checkpoint-worker-queue-steps" title="两个 worker 时派发、乱序到达、按序交出与补派的逐步演示（Toy(10)、batch_size=2、prefetch_factor=2）" %}

**说明**：b1 比 b0 先到是演示用的假设，上面的输出只能看出派发顺序。主进程用 `_send_idx` 记下一个要派的编号、`_rcvd_idx` 记下一个要交出的编号，提前到的 batch 暂存在 `_task_info` 里，等轮到它再交出。（源码：[`_next_data`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/dataloader.py#L1469)。）

`num_workers` 加大，能并行准备的 batch 变多，同时进程数、主机内存、进程间通信的开销也变大。超过 CPU 核数或者数据源的读取能力之后，再加没有收益。调的办法是逐档测量（0、2、4、8……），看每一步的总耗时和 GPU 利用率什么时候不再改善。

GPU 利用率低，原因可能在这里：数据准备得比 GPU 消费得慢，结果队列空了，GPU 在等下一个 batch。[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)讲怎样在 Profiler 的时间线上把「GPU 在等数据」和「GPU 在等 Python」分开。

> [!NOTE] Java 经验参照：DataLoader 与线程池
> 结构上这是一个带上限的生产者—消费者系统：worker 生产 batch，结果队列暂存，训练循环消费，GPU 再消费训练循环送来的输入；主进程最多只预先发出 `num_workers × prefetch_factor` 个 batch 的索引，训练循环取走一个才补发一个，消费慢时生产自然停下。但它不能当成一个 `ExecutorService` 来调：worker 是**进程**而不是线程（为了绕开 GIL），Dataset 对象要随进程启动被复制或 pickle 过去，做好的 batch 要经共享内存跨进程传回；队列后面还接着锁页内存和 CPU 到 GPU 的复制。所以 `num_workers` 不能照搬线程池大小的经验，要连同数据格式、CPU 核数、主机内存、总线带宽和 GPU 的消费速度一起测。

### 4. 从主机内存到 GPU

DataLoader 交出的 batch 在主机内存里，前向之前要拷到 GPU。这一段有两个开关：

| 开关 | 写在哪里 | 做了什么 |
|---|---|---|
| `pin_memory=True` | `DataLoader(...)` | 把每个 batch 拷进锁页内存（操作系统不会把它换出到磁盘的内存）。有 worker 时由主进程里的一个线程做，`num_workers=0` 时由主进程自己做 |
| `non_blocking=True` | `inputs.to(device, non_blocking=True)` | 源在锁页内存里时，拷贝异步进行：把拷贝排进当前 stream 就立刻返回 |

Table: 主机内存到 GPU 的两个开关

**说明**：

- 两个开关要一起用。普通内存里的数据拷到 GPU 之前，驱动要先把它搬到一块锁页的中转区；数据本来就在锁页内存里，这一步就省了，拷贝也才可以异步。
- 异步省的是 CPU 的等待：`.to()` 立刻返回，CPU 接着提交后面的计算。拷贝和计算排在同一条 stream 里，先后执行，所以计算不会读到没拷完的数据，拷贝也不会与 GPU 上的计算重叠。要让两者重叠，得另开一条 stream 做拷贝（源码：[`copy_kernel_cuda`](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/cuda/Copy.cu#L817-L820)）。
- 锁页内存不能被换出，开得太多会挤占系统内存。

理想的状态是 CPU 准备下一个 batch 与 GPU 计算当前 batch 同时进行：

![CPU 准备数据与 GPU 计算重叠的训练流水线](/img/in-post/pytorch-module-ideal-pipeline.svg)

反方向的拷贝要少做。`output.cpu()`、`loss.item()`、`print(tensor)` 都要把数据从 GPU 取回主机，取之前必须等 GPU 上排着的计算全部做完，训练循环在这里停住。即使只取一个标量（`loss.item()`），每步取一次也就是每步等一次；把一个大 Tensor 搬回来再转 NumPy，还要加上拷贝的时间。要累计的指标先在 GPU 上累加，隔若干步或一轮结束再取一次。

## 四、完整的循环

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
torch.manual_seed(0)
net = Net()
opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
x, y = torch.randn(16, 4), torch.randint(0, 3, (16,))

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
0 1.395 0.5 0.01
1 1.962 0.5 0.005
2 0.711 0.5 0.005
3 1.204 0.5 0.0025
4 1.279 0.5 0.0025
```

**说明**：

- 第二、三列是裁剪前后全部梯度的总范数。`clip_grad_norm_` 返回裁剪前的值，并把 `.grad` 原地缩小到总范数等于 0.5。它改的是 `.grad`，所以必须在 `backward()` 写完梯度之后、`step()` 读梯度之前。
- 最后一列是这一步结束后的学习率。`StepLR` 每调用 2 次 `scheduler.step()` 把 `lr` 乘以 0.5；它直接改写 `param_groups` 里的 `lr`，下一次 `optimizer.step()` 读到的就是新值。
- `scheduler.step()` 放在 `optimizer.step()` 之后，这一步用的才是调度器为这一步定的学习率。顺序反过来，第一个学习率值会被跳过，PyTorch 会给出警告。
- 调度器按「步」还是按「轮」调用，取决于它的参数是按什么单位写的。上面是每步调一次；按轮调度的写法是在 `train_one_epoch` 返回之后调一次。
- 调度器自己记着已经调用了多少次（`last_epoch`），这就是 checkpoint 里要存 `scheduler.state_dict()` 的原因（[第六章](#六checkpoint-与恢复)）。

## 五、混合精度：循环的一个变体

### 1. autocast 改了什么

混合精度指参数仍以 float32 保存，前向里的大部分计算用 16 位浮点做。计算量集中的矩阵乘法在 16 位下更快、占的显存减半。写法是把前向包在 `autocast` 里：

```python title='autocast 下各处的 dtype'
net = Net().eval()
x = torch.randn(4, 4)
with torch.autocast("cpu", dtype=torch.bfloat16):
    h = net.embed(x)
    out = net(x)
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

float16 的表示范围小：小于约 $$6 \times 10^{-5}$$ 的数开始逐位丢失有效位，小于约 $$3 \times 10^{-8}$$ 的直接变成 0。训练后期很多梯度落在这个范围里。`GradScaler` 的办法是先把 loss 放大，让反向传播中的梯度一起放大，更新之前再缩回去：

```python title='float16 训练的循环'
scaler = torch.amp.GradScaler("cuda")

for inputs, targets in loader:
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        outputs = model(inputs)
        loss = F.cross_entropy(outputs, targets)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

![GradScaler 的一次迭代](/img/in-post/pytorch-module-gradscaler-timeline.svg)

**说明**：

1. `scaler.scale(loss)` 返回 loss 乘以放大倍数。倍数的初值是 $$2^{16} = 65536$$。
2. `backward()` 算出的梯度也都是原来的 65536 倍，小梯度不再变成 0。
3. `scaler.step(optimizer)` 先把每个参数的 `.grad` 除以倍数，同时检查里面有没有 inf 或 NaN。没有，就调 `optimizer.step()`；有，说明放大之后溢出了，这一步不更新参数。
4. `scaler.update()` 调整倍数：这一步溢出了就减半；连续 2000 步没有溢出就翻倍。

与普通循环相比，`loss.backward()` 换成 `scaler.scale(loss).backward()`，`optimizer.step()` 换成 `scaler.step(optimizer)`，多一行 `scaler.update()`。要在更新之前裁剪梯度，得先调 `scaler.unscale_(optimizer)` 把梯度缩回真实大小，再裁剪。

bfloat16 的指数位数与 float32 相同，表示范围一样大，不会有上面的下溢问题，所以用 bfloat16 训练不需要 `GradScaler`。代价是它的有效数字比 float16 少。

混合精度什么时候快、快多少，取决于硬件对 16 位计算的支持和模型里各类算子的比例，[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)讲怎样测。

（源码：[`GradScaler`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/amp/grad_scaler.py#L53)。）

## 六、checkpoint 与恢复

### 1. 要存哪些状态

只为了以后推理，存模型的 `state_dict` 就够了。为了中断之后接着训练，要存的是「会影响之后每一步结果的全部状态」：

| 状态 | 从哪里取 | 不恢复会怎样 |
|---|---|---|
| 参数和 Buffer | `model.state_dict()` | 从随机初始化重新开始 |
| 优化器的统计量和超参数 | `optimizer.state_dict()` | 动量从 0 开始，恢复后的更新与原来不同 |
| 学习率调度器的位置 | `scheduler.state_dict()` | 学习率回到起点，比如重新 warmup |
| 梯度缩放倍数 | `scaler.state_dict()` | 倍数回到 65536，可能连续几步溢出 |
| 训练进度 | 自己记的 `epoch`、`global_step` | 不知道该训到哪里停、该从数据的哪里接着读 |
| 随机数状态 | `torch.get_rng_state()`（CPU）<br/>`torch.cuda.get_rng_state_all()`（各张 GPU）<br/>用到 Python `random`、NumPy 时也要各自存 | 数据顺序、Dropout 与原来不同；不影响正确性，影响逐位复现 |

Table: 恢复训练需要的状态

```python title='保存 checkpoint'
checkpoint = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "scheduler": scheduler.state_dict(),
    "scaler": scaler.state_dict(),
    "epoch": epoch,
    "global_step": global_step,
    "rng_cpu": torch.get_rng_state(),
    "rng_cuda": torch.cuda.get_rng_state_all(),   # 没有 GPU 时是空列表
}
torch.save(checkpoint, path + ".tmp")
os.replace(path + ".tmp", path)
```

先写临时文件再改名，是为了写到一半进程被杀时，原来那个完好的 checkpoint 还在。

### 2. 优化器的 `state_dict` 长什么样

```python title='AdamW 的 state_dict'
sd = optimizer.state_dict()
print(list(sd.keys()))
print(list(sd["state"].keys())[:3], sorted(sd["state"][0].keys()))
print(sd["param_groups"][0]["params"][:3])
```

```text title='输出'
['state', 'param_groups']
[0, 1, 2] ['exp_avg', 'exp_avg_sq', 'step']
[0, 1, 2]
```

**说明**：

- 内存里 `optimizer.state` 的键是 Parameter 对象，对象没法写进文件。导出时每个参数按它在 `param_groups` 里的出现顺序编号：0、1、2……，`state` 的键和 `param_groups[i]["params"]` 里放的都是这个编号。
- 所以优化器的状态是**按位置**对齐的，与模型 `state_dict` 按名字对齐不同。恢复时构造优化器传入参数的顺序、分组必须与保存时一样，否则统计量会对到别的参数上。加载时只检查每组的参数个数，个数对得上就不报错。
- `param_groups` 里的超参数也存了。加载之后学习率是保存时的值，会覆盖构造优化器时写的 `lr`。

（源码：[`Optimizer.state_dict`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/optimizer.py#L719)、[`Optimizer.load_state_dict`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/optimizer.py#L916)。）

### 3. 恢复的顺序

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：恢复训练的顺序：先用代码构造对象，加载模型并迁移到设备，再加载优化器状态
flowchart TB
    R0["<b>① 用代码构造 model、optimizer、scheduler、scaler</b><br/>checkpoint 里没有类定义，也没有超参数"]
    R1["<b>② ckpt = torch.load(path, map_location='cpu')</b><br/>先读到主机内存"]
    R2["<b>③ model.load_state_dict(ckpt#91;'model'#93;)</b><br/>按名字对齐，strict=True 检查键"]
    R3["<b>④ model.to(device)</b>"]
    R4["<b>⑤ optimizer.load_state_dict(ckpt#91;'optimizer'#93;)</b><br/>按位置对齐；统计量被转到对应参数所在的设备"]
    R5["<b>⑥ scheduler、scaler 各自 load_state_dict</b>"]
    R6["<b>⑦ 恢复随机数状态，取出 epoch、global_step，从下一步接着训</b>"]
    R0 --> R1 --> R2 --> R3 --> R4 --> R5 --> R6
```

**说明**：

- ① 说明 checkpoint 之外还需要构造模型的代码和超参数。把超参数也存进 checkpoint（一个普通的字典）可以省去对不上的麻烦。
- ④ 在 ⑤ 之前：`optimizer.load_state_dict` 会把每个参数的统计量转到这个参数当前所在的设备和精度（精度要转换时给出 `FutureWarning`：以后的版本默认保留存下来的 dtype，想现在就明确选一种，用 `torch.optim.preserve_state_dtype_on_load`）。模型还在 CPU 上时就加载，统计量也留在 CPU 上；之后模型上了 GPU，`step()` 时两边设备不一致。
- 数据要从中断的地方接着读。按轮保存时，下一轮重新打乱即可；在一轮中间保存时，要么记下这一轮的随机种子和已经读过的 batch 数，恢复时跳过它们，要么接受这一轮里有些样本被多读或少读。

### 4. 不恢复优化器状态会怎样

用 20 个固定的 batch 做三次训练，比较最后的参数：

- A：连续训练 20 步；
- B：训练 10 步，保存模型和优化器的 `state_dict`，构造新的模型和优化器，加载两者，再训练 10 步；
- C：与 B 相同，但只加载模型，优化器是新建的。

```python title='三种做法：A 连续训练，B 恢复模型和优化器，C 只恢复模型'
g = torch.Generator().manual_seed(0)
batches = [(torch.randn(16, 4, generator=g), torch.randint(0, 3, (16,), generator=g))
           for _ in range(20)]


def run(mode):
    torch.manual_seed(1)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
    for i, (x, y) in enumerate(batches):
        if i == 10 and mode != "A":                  # 模拟中断：保存，再全部重新构造
            model_sd = {k: v.clone() for k, v in net.state_dict().items()}
            opt_sd = opt.state_dict()
            rng = torch.get_rng_state()
            net = Net()
            net.load_state_dict(model_sd)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
            if mode == "B":
                opt.load_state_dict(opt_sd)
            torch.set_rng_state(rng)                 # 让后 10 步的 Dropout 与 A 相同
        opt.zero_grad()
        F.cross_entropy(net(x), y).backward()
        opt.step()
    return net


def diff(a, b):
    return max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters()))


net_a, net_b, net_c = run("A"), run("B"), run("C")
print(diff(net_a, net_b))
print(round(diff(net_a, net_c), 6))
```

```text title='输出'
0.0
0.098031
```

**说明**：

- B 与 A 逐位相同。模型和优化器的状态都恢复了，训练接上了原来的轨迹。脚本里还恢复了随机数状态（`torch.set_rng_state`）：重新构造 `Net()` 会消耗随机数，不恢复的话后 10 步 Dropout 丢弃的位置与 A 不同，B 也不会逐位相同。这对应上面表里「随机数状态」那一行。
- `diff` 是两个模型对应参数之间最大的绝对差。
- C 与 A 的参数最大相差约 0.1。只恢复了模型，优化器的 `exp_avg`、`exp_avg_sq` 从 0 开始、`step` 从 0 计数，偏差修正重新生效，恢复后头几步的步长与原来差很多。
- C 不报错，loss 曲线也看不出异常：恢复后每步的 loss 与 A 只差百分之几，没有跳变。要比较参数才看得到差别。

> [!NOTE] Java 经验参照：恢复训练与重启有状态服务
> 这和重启一个有状态的消费服务是同一类问题：只把业务对象的字段读回来（相当于只加载权重）不够，还要恢复消费位点（`epoch`、`global_step`、数据读到哪里）、定时任务的进度（scheduler）和内存里累积的统计（Optimizer 的动量）。不同之处在于漏掉其中一项时训练不会报错，照常往下跑，只是不再沿原来的优化轨迹——loss 曲线上也不一定看得出来。

## 七、本文小结

- 模型和优化器指向同一批 Parameter 对象。`backward()` 把梯度写在对象的 `.grad` 上，`step()` 读 `.grad` 并原地改值，下一次前向读到新值。
- 优化器有两个数据结构：`param_groups` 放 Parameter 的引用和每组的超参数；`state` 以 Parameter 为键放每个参数的统计量，第一次 `step()` 才创建。float32 加 Adam 类优化器，每个参数 16 字节，一半在优化器里。
- `.grad` 是累加的，每步之前要清；`.grad` 为 `None` 的参数 `step()` 整个跳过，权重衰减也不做。`requires_grad_(False)` 只冻结 Parameter，BatchNorm 的 Buffer 要靠 `.eval()` 才不动。
- 数据管线三个角色：Dataset 回答第 i 个样本是什么，Sampler 给出顺序，DataLoader 派发索引、拼 batch。`num_workers > 0` 时一个 batch 由一个 worker 进程从取样本做到 `collate`，主进程最多预先派出 `num_workers × prefetch_factor` 个。
- `pin_memory=True` 与 `non_blocking=True` 一起用，主机到 GPU 的拷贝才可以异步；从 GPU 取数据回主机会让训练循环停下来等。
- 混合精度不改参数的精度，改的是算子执行时的精度。float16 需要 `GradScaler` 防止小梯度变成 0，bfloat16 不需要。
- 恢复训练要恢复模型、优化器、调度器、缩放器的 `state_dict` 和训练进度。模型按名字对齐，优化器按位置对齐。先 `model.to(device)` 再加载优化器状态。漏掉优化器状态不报错，但训练轨迹变了。

| 路径 | 内容 |
|---|---|
| [`torch/optim/optimizer.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/optimizer.py) | `Optimizer` 基类：`param_groups`、`state`、`zero_grad`、`state_dict`、`load_state_dict` |
| [`torch/optim/adam.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/adam.py)<br/>[`torch/optim/adamw.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/adamw.py) | Adam 的更新规则；`AdamW` 是解耦权重衰减的 `Adam` |
| [`torch/utils/data/dataloader.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/dataloader.py) | `DataLoader`、单进程和多进程两种迭代器、索引的派发 |
| [`torch/utils/data/sampler.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/sampler.py) | `SequentialSampler`、`RandomSampler`、`BatchSampler` |
| [`torch/utils/data/_utils/`](https://github.com/pytorch/pytorch/tree/v2.16.0/torch/utils/data/_utils) | `worker.py`：worker 进程的主循环<br/>`collate.py`：`default_collate`<br/>`pin_memory.py`：pin_memory 线程 |
| [`torch/amp/autocast_mode.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/amp/autocast_mode.py)<br/>[`torch/amp/grad_scaler.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/amp/grad_scaler.py) | autocast 的 Python 入口；`GradScaler` |
| [`torch/serialization.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/serialization.py) | `torch.save`、`torch.load` |

Table: 本篇涉及的源码位置

## 八、自测

1. `opt = AdamW(net.parameters())` 刚构造完，`len(opt.state)` 是多少？什么时候变？

   <details markdown="1"><summary>答案</summary>

   0。第一次 `step()` 时才为每个有梯度的参数建一项（`step`、`exp_avg`、`exp_avg_sq`）。`Net` 走一步之后是 12。见[第二章第 1 节](#1-它持有什么param_groups-与-state)。
   </details>

2. AdamW 第一步，两个参数的梯度分别是 0.5 和 −1.0，学习率 0.1，不计权重衰减。它们各变化多少？

   <details markdown="1"><summary>答案</summary>

   都是 0.1，方向与梯度相反（−0.1 和 +0.1）。第一步偏差修正之后 $$\hat m / \sqrt{\hat v} = g / \lvert g \rvert$$，只剩符号。见[第二章第 2 节](#2-stepadamw-一步对三个数做了什么)。
   </details>

3. 一个参数 `requires_grad=False`，但在优化器里，而且优化器设了 `weight_decay=0.1`。`step()` 之后它的值会不会因为权重衰减而变小？

   <details markdown="1"><summary>答案</summary>

   不会。它的 `.grad` 是 `None`，`step()` 遇到 `.grad is None` 的参数整个跳过，衰减也不做。例子里冻结的权重在 `step()` 前后完全相同。见[第二章第 5 节](#5-冻结参数冻住了什么)。
   </details>

4. 对一个 `Block` 的所有参数 `requires_grad_(False)`，模型在 `train()` 状态下跑前向。这个 `Block` 里 BatchNorm 的 `running_mean` 变不变？

   <details markdown="1"><summary>答案</summary>

   变。`running_mean` 是 Buffer，由训练状态下的前向更新，与 `requires_grad` 无关。要让它不变，对这个 `Block` 调 `.eval()`，并且每次 `model.train()` 之后重调。见[第二章第 5 节](#5-冻结参数冻住了什么)。
   </details>

5. `DataLoader(ds, batch_size=2, num_workers=2)`，10 个样本。样本 4、5 是哪个 worker 处理的？主进程最多预先派出几个 batch？

   <details markdown="1"><summary>答案</summary>

   worker 0。一个 batch 由一个 worker 完成，主进程轮流派发：batch 0、2、4 给 worker 0，样本 4、5 是 batch 2。最多预先派出 `num_workers × prefetch_factor` = 2 × 2 = 4 个。见[第三章第 3 节](#3-worker-进程与队列)。
   </details>

6. `pin_memory=True` 但 `.to(device)` 没写 `non_blocking=True`，拷贝是异步的吗？

   <details markdown="1"><summary>答案</summary>

   不是。`pin_memory` 只是把 batch 放进锁页内存，让异步拷贝成为可能；要 `.to(device, non_blocking=True)` 才真的不等拷贝完成就返回。见[第三章第 4 节](#4-从主机内存到-gpu)。
   </details>

7. 用 bfloat16 做混合精度训练，需不需要 `GradScaler`？为什么？

   <details markdown="1"><summary>答案</summary>

   不需要。`GradScaler` 解决的是 float16 表示范围小、小梯度变成 0 的问题；bfloat16 的指数位数与 float32 相同，范围一样大。见[第五章第 2 节](#2-gradscaler给-float16-的梯度留出范围)。
   </details>

8. 恢复训练时只加载了模型的 `state_dict`，优化器是新建的。会不会报错？结果与连续训练相比怎样？

   <details markdown="1"><summary>答案</summary>

   不报错。优化器的统计量从 0 开始，恢复后的更新与原来不同；例子里 10 步之后参数最大相差约 0.1，而两者都恢复时差是 0。见[第六章第 4 节](#4-不恢复优化器状态会怎样)。
   </details>

[^q0]: **谁持有什么**：模型持有 Parameter（值和 `.grad`）与 Buffer；优化器的 `param_groups` 持有同一批 Parameter 的引用和超参数，`state` 持有每个参数的统计量；DataLoader 持有这一轮的索引顺序；Autograd 持有这次前向的计算图。**谁读谁写**：前向读参数、训练状态下写 Buffer；`backward()` 写 `.grad`；`step()` 读 `.grad`、写参数和 `state`；`zero_grad()` 清 `.grad`。**恢复**：模型、优化器、调度器、梯度缩放器各自的 `state_dict`，加上训练进度，要逐位复现还要随机数状态；模型按名字对齐，优化器按位置对齐，先 `model.to(device)` 再加载优化器状态。只恢复模型不报错，但优化器的统计量从 0 开始，轨迹变了。详见[第一章](#一总览一次迭代里的对象)、[第二章](#二optimizer拿着同一批-parameter-的引用)、[第六章](#六checkpoint-与恢复)。
