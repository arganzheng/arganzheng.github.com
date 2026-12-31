---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（05）：训练系统（上）——DataLoader：一个 batch 是怎么造出来的"
subtitle: "The Training System, Part 1: DataLoader, How a Batch Is Made"
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-02-16
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

[《nn.Module》](/pytorch-nn-module-registration-traversal-and-call.html)讲了模型对象自己。训练时，模型旁边还有供给数据的 DataLoader、更新参数的优化器，隔一段时间还要把所有状态存成 checkpoint。训练系统分两篇讲：本篇讲数据这一侧，[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)讲拿到 batch 之后的事。

> **多个 worker 进程怎样并行准备数据，又不把内存撑爆？[^q0]训练在一轮中间断了，怎样从断的地方接着读，不多读也不漏读？[^q1]**

## 一、总览：一次迭代和它的数据

### 1. 一次迭代的全貌

训练循环每转一圈做五件事，隔若干圈再把状态存一次盘：

```python title='训练循环的骨架'
for inputs, targets in loader:          # ① 取 batch
    optimizer.zero_grad()               # ② 清掉上一步的梯度
    loss = loss_fn(model(inputs), targets)   # ③ 前向，算出 loss
    loss.backward()                     # ④ 反向，算出每个参数的梯度
    optimizer.step()                    # ⑤ 用梯度更新参数
    # ⑥ 每隔若干步：torch.save(...)，把状态存成 checkpoint
```

![一次训练迭代的全貌：本篇讲 DataLoader 一行，下篇讲其余各行](/img/in-post/pytorch-training-system-dataloader-how-a-batch-is-made-overview.svg)

**说明**：

- **一行是一个对象**，方块是它在这一步做的事，竖箭头是它交给别人的东西。
- **本篇（蓝色）**只讲 DataLoader 这一行：① 里的 `next(loader)` 背后发生了什么，以及 ⑥ 存盘时，数据读到了哪里该怎样记。
- **下篇（灰色）**讲其余各行：模型和优化器怎样通过同一批参数配合，怎样换成低精度计算，最后把所有对象的状态连同本篇的「数据读到哪里」一起存盘、恢复。
- 两篇在两个地方相接：① 交出的 batch，和 ⑥ 里的数据位置。

### 2. 本篇的主线

DataLoader 这一行里，一个 batch 从「第几个样本」这样的编号开始，到变成 GPU 上的 Tensor 为止。本篇沿着这条路讲，最后一章讲路走到一半断了怎样接上。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：索引先分组变成 batch，由 worker 进程并行去做，弄清其中的随机数，送到 GPU，中断后再接着读
flowchart TB
    C2["<b>索引、样本与 batch（第二章）</b><br/>• Dataset、Sampler、DataLoader 的分工<br/>• collate_fn 怎样把样本拼成 batch<br/>• IterableDataset 为什么会重复读"]
    C3["<b>worker 进程（第三章）</b><br/>• fork 与 spawn<br/>• 靠派发索引限量，不靠队列容量<br/>• 按顺序交出，慢样本会卡住谁"]
    C4["<b>随机性（第四章）</b><br/>• 谁决定样本的顺序<br/>• 每个 worker 的种子<br/>• 换 num_workers 为什么结果会变"]
    C5["<b>从主机内存到 GPU（第五章）</b><br/>• pin_memory 省掉哪一次等待<br/>• non_blocking 省的是谁的时间"]
    C6["<b>从中断处接着读（第六章）</b><br/>• 记下这一轮开始前的随机状态<br/>• 记下已消费的 batch 数，恢复时跳过"]
    C2 -->|"分好组的索引交给谁去读"| C3
    C3 -->|"几个进程各自产生随机数"| C4
    C4 -->|"batch 做好了，要送到 GPU"| C5
    C5 -->|"训练中断了怎么办"| C6
    classDef x fill:#e3f2fd,stroke:#1565c0,color:#222;
    class C2,C3,C4,C5,C6 x;
```

**说明**：

- **索引、样本与 batch**：Sampler 决定顺序，Dataset 按编号取样本，`collate_fn` 把几个样本拼成一个 batch（[第二章](#二索引样本与-batch)）。
- **worker 进程**：取样本和拼 batch 可以交给子进程并行做；主进程靠「手里有几个没交出的 batch」来限量（[第三章](#三worker-进程)）。
- **随机性**：样本顺序由主进程的一个随机数生成器决定，数据增强由每个 worker 自己的种子决定（[第四章](#四随机性)）。
- **从主机内存到 GPU**：两个开关一起用，训练循环才不必停下来等拷贝（[第五章](#五从主机内存到-gpu)）。
- **从中断处接着读**：记下两样东西就够，本篇给出能运行的代码（[第六章](#六从中断处接着读)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 索引、样本与 batch | 三个角色的分工<br/>`collate_fn`<br/>`IterableDataset` 与分片 |
| 三 | worker 进程 | 主进程、worker 与两种队列<br/>`fork` 与 `spawn`<br/>限量<br/>按顺序交出<br/>`num_workers` 取多少 |
| 四 | 随机性 | 样本顺序<br/>worker 的种子<br/>让增强的结果与 `num_workers` 无关 |
| 五 | 从主机内存到 GPU | `pin_memory`<br/>`non_blocking`<br/>反方向的拷贝 |
| 六 | 从中断处接着读 | 要记的两样东西<br/>代码与验证 |
| 七 | 本文小结 | 含源码位置 |
| 八 | 自测 | 8 道题 |

Table: 本文的章节安排

### 3. 贯穿全文的 10 个样本

全文只用一个 10 个样本的数据集。样本 $$i$$ 的特征是 $$[i,\ i+0.1,\ i+0.2,\ i+0.3]$$，标签是 $$i \bmod 3$$，看到数值就知道它来自哪个样本。每次取样本时把编号 `i` 也一起返回，方便观察顺序：

```python title='公共准备代码：10 个样本的数据集'
import itertools

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import (BatchSampler, DataLoader, Dataset, IterableDataset,
                              RandomSampler, Sampler, get_worker_info)


class Toy(Dataset):
    def __init__(self, n=10):
        self.x = torch.arange(n).unsqueeze(1) + torch.tensor([0.0, 0.1, 0.2, 0.3])
        self.y = torch.arange(n) % 3

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i], i


ds = Toy(10)
```

后面的代码按顺序接着它运行。存成脚本时，类和函数的定义放在最外层，其余要执行的语句放在 `if __name__ == "__main__":` 下面，原因在[第三章第 2 节](#2-fork-与-spawnworker-进程怎样启动)讲。

## 二、索引、样本与 batch

### 1. Dataset、Sampler、DataLoader 的分工

| 角色 | 回答的问题 | 接口 |
|---|---|---|
| Dataset | 第 i 个样本是什么 | `__len__()`、`__getitem__(i)` |
| Sampler | 按什么顺序取 | 迭代出一串索引 |
| DataLoader | 怎样把样本拼成 batch、用几个进程取 | 迭代出一个个 batch |

Table: Dataset、Sampler、DataLoader 的分工

「索引」就是样本的编号，这里是 0 到 9。`DataLoader` 根据 `shuffle` 自己建 Sampler：

```python title='shuffle 决定用哪个 Sampler'
dl = DataLoader(ds, batch_size=2, shuffle=False)
print(type(dl.sampler).__name__, [idx.tolist() for _, _, idx in dl])

dl = DataLoader(ds, batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(0))
print(type(dl.sampler).__name__, [idx.tolist() for _, _, idx in dl])   # 第一轮
print([idx.tolist() for _, _, idx in dl])                              # 第二轮
```

```text title='输出'
SequentialSampler [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
RandomSampler [[3, 7], [5, 2], [0, 8], [1, 6], [9, 4]]
[[1, 3], [2, 7], [5, 9], [0, 6], [4, 8]]
```

**说明**：

- `SequentialSampler` 按 0、1、2……给索引；`RandomSampler` 每一轮给出 0～9 的一个新排列，每个样本恰好出现一次。
- 把全部样本读完一遍叫一轮（epoch）。对同一个 `dl` 再写一次 `for`，就开始新的一轮，顺序也换成新的。
- 第一轮的 `[3, 7] [5, 2] [0, 8] [1, 6] [9, 4]` 后面每一章都会用到。`generator` 是一个随机数生成器，种子固定为 0，所以每次运行都得到这个顺序。

> [!NOTE] 最后一个 batch 可能不满
> 10 个样本、每 4 个一组，三个 batch 是 `[3, 7, 5, 2]`、`[0, 8, 1, 6]`、`[9, 4]`，最后一个只有 2 个样本。`drop_last=True` 会丢掉它。训练时常打开，因为只有 1 个样本的 batch 会让 BatchNorm 报错（一个数算不出方差），大小不齐的 batch 也会让编译过的模型重新编译。

### 2. 从索引到 batch：分组、取样本、collate

一个 batch 从索引到 Tensor 要经过四步：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：一个 batch 的产生过程：Sampler 出索引，BatchSampler 分组，Dataset 取样本，collate_fn 拼成 batch
flowchart TB
    S["<b>Sampler</b><br/>一次给一个索引"]
    BS["<b>BatchSampler</b><br/>每 batch_size 个索引包成一个列表"]
    DS["<b>Dataset.__getitem__</b><br/>对列表里的每个索引调用一次，得到一个样本列表"]
    CO["<b>collate_fn</b><br/>把各个样本的同一个字段堆在一起"]
    B["<b>一个 batch</b><br/>每个字段一个 Tensor，第一维是 batch_size"]

    S --> BS
    BS --> DS
    DS --> CO
    CO --> B

    classDef out fill:#e8f5e9,stroke:#2e7d32;
    class B out;
```

代入第一轮的真实数值，跟着橙色的第一组走：

![10 个样本分组、取出、拼成 batch 的过程](/img/in-post/pytorch-training-system-dataloader-how-a-batch-is-made-grouping.svg)

代码里取第一个 batch 看，和图里一样：

```python title='默认 collate 的结果'
dl = DataLoader(ds, batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(0))
xb, yb, ib = next(iter(dl))
print(xb)
print(tuple(xb.shape), yb.tolist(), ib.tolist())
```

```text title='输出'
tensor([[3.0000, 3.1000, 3.2000, 3.3000],
        [7.0000, 7.1000, 7.2000, 7.3000]])
(2, 4) [0, 1] [3, 7]
```

默认的 `collate_fn` 做的就是堆叠：2 个形状 `(4,)` 的特征堆成 `(2, 4)`，2 个零维的标签堆成 `(2,)`，Python 整数的编号变成一个整数 Tensor（源码：[`default_collate`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/_utils/collate.py#L340)）。

堆叠要求各样本同一字段的形状相同。一条句子 3 个 token、另一条 2 个，就堆不起来，要自己写 `collate_fn`，先把短的补齐：

```python title='变长序列的 collate_fn'
def pad_collate(batch):
    sequences, labels = zip(*batch)
    padded = pad_sequence(sequences, batch_first=True, padding_value=0)
    return padded, torch.tensor(labels)


print(pad_collate([(torch.tensor([11, 12, 13]), 0), (torch.tensor([21, 22]), 1)]))
```

```text title='输出'
(tensor([[11, 12, 13],
        [21, 22,  0]]), tensor([0, 1]))
```

第二条句子末尾补了一个 0，两条都是 3 个 token，堆成 `(2, 3)`。用的时候写 `DataLoader(..., collate_fn=pad_collate)`。

### 3. IterableDataset 为什么会重复读

有些数据没法按编号随机取：日志流、压缩包里只能从头读的文件、在线生成的数据。这时实现 `IterableDataset`，只提供 `__iter__`，从头到尾吐出样本。它没有 Sampler，也就没有人来分配索引。

`num_workers=2` 让 DataLoader 启动两个子进程来取数据，每个子进程叫一个 worker（下一章细讲）。两个 worker 手里各有一份 Dataset，各自从头跑一遍 `__iter__`，每个样本就读了两遍：

```python title='同样 10 个数的流，不分片与分片'
class Stream(IterableDataset):
    def __init__(self, n, shard):
        self.n, self.shard = n, shard

    def __iter__(self):
        info = get_worker_info()                     # 主进程里是 None
        if self.shard and info is not None:
            yield from range(info.id, self.n, info.num_workers)   # 每隔 num_workers 个取一个
        else:
            yield from range(self.n)


for shard in (False, True):
    print([b.tolist() for b in DataLoader(Stream(10, shard), batch_size=2, num_workers=2)])
```

```text title='输出'
[[0, 1], [0, 1], [2, 3], [2, 3], [4, 5], [4, 5], [6, 7], [6, 7], [8, 9], [8, 9]]
[[0, 2], [1, 3], [4, 6], [5, 7], [8], [9]]
```

![两个 worker 读同一个流：不分片时每个样本读两遍，分片后各读一半](/img/in-post/pytorch-training-system-dataloader-how-a-batch-is-made-iterable-shard.svg)

`get_worker_info()` 告诉当前代码「我是第几个 worker、一共几个」。分片后，worker 0 读偶数，worker 1 读奇数，每个样本恰好一次。真实数据通常按文件分：第 k 个 worker 读第 k、k + num_workers……个文件。多卡训练时还要再按 rank 分一层，分片数是「卡数 × 每张卡的 worker 数」。

## 三、worker 进程

### 1. 主进程、worker 与两种队列

`num_workers=0` 时，取样本和拼 batch 都在主进程里做，训练循环要等它做完才能继续。`num_workers > 0` 时，主进程只管分组，取样本和拼 batch 交给 worker：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：DataLoader 的进程与队列：主进程把一组索引放进某个 worker 的 index_queue，worker 做好 batch 放进共用的结果队列
flowchart TB
    subgraph main1["主进程：派发"]
        SM["<b>BatchSampler</b><br/>给出一个 batch 的索引列表"]
    end
    IQ["<b>index_queue</b><br/>每个 worker 一个，主进程轮流往里放"]
    subgraph workers["worker 进程（num_workers 个）"]
        GI["<b>Dataset.__getitem__(i)</b><br/>读盘、解码、数据增强"]
        CO["<b>collate_fn</b><br/>拼成 batch"]
        GI --> CO
    end
    RQ["<b>worker_result_queue</b><br/>所有 worker 共用一个"]
    subgraph main2["主进程：收取"]
        PIN["<b>pin_memory 线程</b><br/>把 batch 拷进锁页内存（第五章）"]
        IT["<b>训练循环</b><br/>for inputs, targets in loader"]
        PIN --> IT
    end
    SM --> IQ
    IQ --> GI
    CO --> RQ
    RQ -->|"pin_memory=True"| PIN
    RQ -->|"pin_memory=False"| IT

    classDef knob fill:#fff8e1,stroke:#f9a825;
    classDef par fill:#e3f2fd,stroke:#1565c0;
    class IQ,RQ,PIN knob;
    class GI,CO par;
```

让每个样本带上处理它的 worker 编号，看活是怎样分的：

```python title='哪个 worker 做了哪个 batch'
class WhoDid(Toy):
    def __getitem__(self, i):
        return i, get_worker_info().id


dl = DataLoader(WhoDid(), batch_size=2, shuffle=True, num_workers=2,
                generator=torch.Generator().manual_seed(0))
print([(idx.tolist(), who.tolist()) for idx, who in dl])
```

```text title='输出'
[([3, 7], [0, 0]), ([5, 2], [1, 1]), ([0, 8], [0, 0]), ([1, 6], [1, 1]), ([9, 4], [0, 0])]
```

**说明**：

- **一个 batch 由一个 worker 从头做到尾**：取这个 batch 的全部样本，再 `collate`。样本 3 和 7 都是 worker 0 取的。
- **主进程轮流派发**：第 0、2、4 个 batch 给 worker 0，第 1、3 个给 worker 1。
- **样本顺序和 `num_workers=0` 时一样**，还是 `[3, 7] [5, 2] ……`。顺序在主进程里就定好了，worker 只负责干活。
- **worker 是进程，不是线程**。Python 的预处理代码受 GIL 限制（同一时刻一个进程里只有一个线程能执行 Python 代码），多线程不能并行，所以用多进程。

> [!NOTE] 做好的 batch 怎样传回主进程
> Tensor 的数据放在共享内存里，结果队列里传的只是「在哪块共享内存」，主进程拿到后直接映射过来，不用再拷一遍。
>
> 容器里常在这里出问题：Docker 默认只给 64 MB 共享内存（`/dev/shm`），放不下几个 batch 时，worker 会收到 bus error，报错里写着「This might be caused by insufficient shared memory (shm)」。启动容器时加 `--shm-size=8g` 或 `--ipc=host`。

### 2. fork 与 spawn：worker 进程怎样启动

worker 要用到 Dataset 对象，可它在主进程的内存里。子进程怎样得到它，取决于启动方式：

![fork 与 spawn 两种方式下，worker 怎样得到 Dataset](/img/in-post/pytorch-training-system-dataloader-how-a-batch-is-made-fork-spawn.svg)

| | `fork` | `spawn` |
|---|---|---|
| 子进程从哪里开始 | 复制主进程的内存映射，从 fork 那一刻接着跑 | 启动一个新的 Python 解释器，重新导入主模块 |
| Dataset 怎样过去 | 不用传。两边先共用同一批内存页，谁写谁才复制那一页 | 主进程 pickle 成字节，子进程还原成一个新对象 |
| 代价 | 启动快 | 启动慢，每个 worker 都要重新 `import torch`；Dataset 里的大数组每个 worker 一份 |
| 限制 | 主进程已经用过 CUDA 时，子进程里不能再用 CUDA | 主模块要有 `__main__` 保护<br/>Dataset、`collate_fn` 都要能 pickle，`lambda` 不行 |
| 默认用在 | Linux（Python 3.13 及以前） | macOS、Windows |

Table: fork 与 spawn 的差别

Linux 上从 Python 3.14 起默认改成 `forkserver`：先启动一个干净的服务进程，再由它 fork 出 worker。对代码的要求和 `spawn` 一样。所以现在写代码，最好直接按 `spawn` 的要求写，换到哪里都能跑。

**主模块为什么要有保护。** `spawn` 出来的子进程会重新导入你的脚本。如果创建 DataLoader 的语句直接写在最外层，子进程一导入又要创建 worker，Python 会发现这种情况并报错「An attempt has been made to start a new process before the current process has finished its bootstrapping phase」。把要执行的语句放进保护里，子进程导入时就不会执行它们：

```python title='脚本的写法'
if __name__ == "__main__":
    dl = DataLoader(ds, batch_size=2, num_workers=2)
    for inputs, targets, idx in dl:
        ...
```

**`collate_fn` 写成 `lambda` 为什么不行。** `pickle` 传函数时只传模块名和函数名，子进程按名字去找；`lambda` 没有名字，报错是 `Can't pickle <function <lambda> ...>`。改成最外层的 `def` 就可以。

不想用默认方式时，给 DataLoader 传 `multiprocessing_context="spawn"`。

> [!NOTE] fork 之后内存还是慢慢涨
> 写时复制省下的内存，在 Dataset 里存着几百万个 Python 对象（比如一个很长的字符串列表）时会逐渐还回去：Python 每读一个对象都要改它的引用计数，改就是写，写就要复制那一页。换成一个大的 NumPy 数组或 Tensor，引用计数只有一个，数据页就能一直共用。

> [!NOTE] worker 默认每一轮重新启动
> 每次写 `for ... in dl` 都会新建一批 worker，这一轮结束就关掉。启动慢（`spawn`，或 Dataset 初始化慢）时，用 `persistent_workers=True` 让它们跨轮保留。

### 3. 靠派发索引限量，不靠队列容量

训练循环比 worker 慢时，做好的 batch 会越堆越多。常见的办法是给队列设一个容量，满了就让生产者等。DataLoader 没有这样做：`index_queue` 和 `worker_result_queue` 都没有设容量，worker 做好就能放进去，不会被挡住。

限量发生在更前面。**主进程只在交出一个 batch 时，才补派一个新的索引列表。** 没有新的索引，worker 做完手里的活就只能等。规则是两条：

1. 一开始，派出 `num_workers × prefetch_factor` 个 batch 的索引（[源码](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/dataloader.py#L1276)）。`prefetch_factor` 默认是 2。
2. 之后，训练循环每取走一个，补派一个（源码：[`_process_data`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/dataloader.py#L1564) 调 [`_try_put_index`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/dataloader.py#L1532)）。

于是已经派出、还没交给训练循环的 batch 始终不超过 `num_workers × prefetch_factor` 个。用两个 worker 走一遍，假设训练循环先停着不取：

![训练循环停着不取时，5 个 batch 各在哪里](/img/in-post/pytorch-training-system-dataloader-how-a-batch-is-made-dispatch-limit.svg)

**说明**：

1. **刚开始**：派出 2 × 2 = 4 个，`[9, 4]` 还留在 BatchSampler 里。
2. **训练循环不取**：4 个都做好了，放在结果队列里。两个 `index_queue` 都空了，两个 worker 都停在 `index_queue.get()` 上。`[9, 4]` 没有人派，也就没有人做，内存里最多只有这 4 个。
3. **取走 `[3, 7]`**：主进程这时才补派 `[9, 4]`，worker 0 有活干了。总数还是 4 个。

`_send_idx` 是主进程记的「已经派出几个 batch」，打印它就能看到这个规则（带下划线的是内部字段，只用来观察）：

```python title='每取走一个 batch，已经派出几个'
for prefetch in (1, 2):
    it = iter(DataLoader(ds, batch_size=2, num_workers=2, prefetch_factor=prefetch))
    sent = [it._send_idx]                    # 还没取
    for _ in it:
        sent.append(it._send_idx)            # 每取走一个记一次
    print(prefetch, sent)
```

```text title='输出'
1 [2, 3, 4, 5, 5, 5]
2 [4, 5, 5, 5, 5, 5]
```

`prefetch_factor=1` 那一行看得最清楚：一开始派出 2 个，取走 1 个变成 3，再取走 1 个变成 4，始终是「已取走的 + 2」。到 5 就停了，一共只有 5 个 batch。

有了这个上限，内存就能事先算出来。以 4 个 worker、每个 batch 256 张 3 × 224 × 224 的 float32 图片为例：

$$
\underbrace{4 \times 2}_{\text{最多 8 个 batch}} \times \underbrace{256 \times 3 \times 224 \times 224 \times 4\ \text{B}}_{\text{一个 batch 约 154 MB}} \approx 1.23\ \text{GB}
$$

把 `prefetch_factor` 从 2 加到 8，这块内存就变成 4 倍。

### 4. 按顺序交出：慢样本会卡住谁

#### 4.1 主进程怎样记账

worker 快慢不一，后派的 batch 可能先做完。DataLoader 默认仍按派发的顺序交出，做法是给每个 batch 一个编号，记三样东西：

- `_send_idx`：下一个要派出的编号；
- `_rcvd_idx`：下一个要交给训练循环的编号；
- `_task_info`：一个字典，编号 → 派给了哪个 worker；提前做完的 batch 也暂存在这里。

{% include anim.html name="pytorch-training-system-dataloader-how-a-batch-is-made-worker-queue-steps" title="两个 worker 时派发、乱序到达、按序交出与补派的逐步演示（10 个样本、batch_size=2、prefetch_factor=2）" %}

`[5, 2]` 先做完，但轮到的是 0 号 `[3, 7]`，它只能先进 `_task_info` 等着。（b1 比 b0 先到是演示用的假设。源码：[`_next_data`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/dataloader.py#L1469)。）

#### 4.2 一个慢样本的影响

假设样本 3 特别慢，`[3, 7]` 要 7 个时间单位，其余 batch 都是 2 个，训练一步 1 个：

![worker 0 遇到慢样本时，按顺序交出与先做完先交出的时间线（示意）](/img/in-post/pytorch-training-system-dataloader-how-a-batch-is-made-slow-sample.svg)

**说明**：

- **`in_order=True`（默认）**：`[5, 2]` 在时刻 2 就好了，却要等到时刻 7。更糟的是，没有 batch 交出，就没有新索引派出，worker 1 从时刻 4 起也闲着。一个慢样本卡住的是所有人。
- **`in_order=False`**：先做完的先交出，训练从时刻 2 就开始。交出时补派的索引给还有空位的 worker，所以 `[9, 4]` 给了 worker 1。全部训练完从时刻 12 提前到时刻 10。
- **代价是顺序不可复现**：交出的顺序取决于谁先做完，每次运行都可能不同。慢的样本还会总是排在后面，数据的分布跟着偏。

慢样本偶尔才有时，加大 `prefetch_factor` 多备几个 batch 就能盖过去；经常有，先把慢的那步预处理移到离线做。

### 5. num_workers 取多少

先算一笔账。让 GPU 不等数据，要求 worker 们平均每隔一段时间交出一个 batch，这段时间不长于训练一步：

$$
\frac{\text{单个 worker 准备一个 batch 的时间}}{\text{num\_workers}} \le \text{训练一步的时间}
$$

比如准备一个 batch 要 200 ms，训练一步 60 ms（假设的数字）：

| `num_workers` | 平均多久交出一个 batch | 与 60 ms 相比 | GPU 每步等多久 |
|---:|---:|---|---:|
| 1 | 200 ms | 慢 | 140 ms |
| 2 | 100 ms | 慢 | 40 ms |
| 4 | 50 ms | 够快 | 0 |
| 8 | 25 ms | 够快 | 0 |

Table: 准备一个 batch 要 200 ms、训练一步 60 ms 时，num_workers 的影响

GPU 利用率低时，先看它是不是停在「等数据」上。照表里的数，取 4 就够了，取 8 只会多占一倍内存。这笔账假设 CPU 核数和磁盘跟得上；worker 数超过核数之后，单个 batch 的准备时间自己会变长，再加没有收益。所以算完还要实测：从算出的值开始，上下各试一档，看 GPU 在等数据的时间有没有消失。怎样在时间线上认出「GPU 在等数据」，见[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)。

> [!NOTE] Java 经验参照：DataLoader 与线程池
> 结构上这是一个带上限的生产者—消费者系统，和 `ThreadPoolExecutor` 加 `ArrayBlockingQueue` 有三处不同：
>
> - **限量的位置**：有界队列在 `put()` 处挡住生产者；DataLoader 不挡 worker，而是不给它派新任务，更像用 `Semaphore` 限制「已提交未取走」的任务数。
> - **worker 是进程**：Dataset 要复制或 pickle 过去，结果要经共享内存传回，所以线程池的大小经验不能照搬。
> - **默认按提交顺序取结果**：相当于按顺序对一串 `Future` 调 `get()`；`in_order=False` 相当于换成 `ExecutorCompletionService`。

## 四、随机性

一次训练里，数据这一侧有两类随机数：样本按什么顺序来，和每个样本做怎样的数据增强（随机裁剪、翻转、加噪声）。它们在不同的进程里产生，由不同的种子决定。

### 1. 谁决定样本的顺序

`DataLoader(..., generator=g)` 里的 `g` 是主进程的一个随机数生成器。每开始一轮，它被用两次：

1. 先抽一个很大的整数，叫 `base_seed`，留给 worker 用（[源码](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/dataloader.py#L689-L694)）；
2. 再由 `RandomSampler` 生成 0～9 的一个排列，**一次就把整轮的顺序定好**。

| 轮次 | 先抽的 `base_seed` | 再生成的排列 |
|---|---|---|
| 第一轮 | 900450186894289455 | 3, 7, 5, 2, 0, 8, 1, 6, 9, 4 |
| 第二轮 | 5381377035038509607 | 1, 3, 2, 7, 5, 9, 0, 6, 4, 8 |

Table: 种子为 0 的 generator 在前两轮依次产生的随机数

随机数生成器有一个内部状态，每用一次，状态就往前走一步，所以第二轮的数和第一轮不同。种子决定起点，起点相同，后面的数就全都相同。

不传 `generator` 时，用的是 `torch.manual_seed()` 设置的那个全局生成器。它同时还供 Dropout、参数初始化使用，中间谁多用一次，后面的数据顺序就跟着变。想让数据顺序可复现，最好像本文这样单独给一个。

### 2. 每个 worker 的种子

数据增强写在 `Dataset.__getitem__` 里，在 worker 进程里执行。每个 worker 启动时设一次种子：

$$
\text{seed}_k = \text{base\_seed} + k \qquad (k\ \text{是 worker 编号})
$$

Python 的 `random`、`torch` 都用这个种子，NumPy 用由 `base_seed` 和 `k` 混合出的另一个种子（[源码](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/_utils/worker.py#L275-L282)）。这样各个 worker 的随机数互不相同，而且每一轮换一个 `base_seed`，增强也跟着换。

用 `torch.randint(0, 100, ...)` 代替真实的增强，看每个样本抽到了什么：

```python title='每个样本由哪个 worker 处理、抽到哪个随机数'
class Augment(Toy):
    def __getitem__(self, i):
        info = get_worker_info()
        return i, info.id, info.seed, torch.randint(0, 100, (1,)).item()


for num_workers in (2, 3):
    dl = DataLoader(Augment(), batch_size=2, shuffle=True, num_workers=num_workers,
                    generator=torch.Generator().manual_seed(0))
    print(f"num_workers={num_workers}")
    for idx, who, seed, r in dl:
        print(" ", idx.tolist(), "worker", who[0].item(), "seed", seed[0].item(), r.tolist())
```

```text title='输出'
num_workers=2
  [3, 7] worker 0 seed 900450186894289455 [6, 10]
  [5, 2] worker 1 seed 900450186894289456 [24, 2]
  [0, 8] worker 0 seed 900450186894289455 [4, 13]
  [1, 6] worker 1 seed 900450186894289456 [24, 13]
  [9, 4] worker 0 seed 900450186894289455 [69, 35]
num_workers=3
  [3, 7] worker 0 seed 900450186894289455 [6, 10]
  [5, 2] worker 1 seed 900450186894289456 [24, 2]
  [0, 8] worker 2 seed 900450186894289457 [98, 50]
  [1, 6] worker 0 seed 900450186894289455 [4, 13]
  [9, 4] worker 1 seed 900450186894289456 [24, 13]
```

两个 worker 的种子是 `base_seed` 和 `base_seed + 1`（末三位 455、456），`base_seed` 就是上一节表里第一轮的那个数。

> [!NOTE] Dataset 里自己建的随机数生成器
> 如果在 `Dataset.__init__` 里写 `self.rng = np.random.default_rng(0)`，DataLoader 不会替你重设它。每个 worker 拿到的是同一个对象的一份副本，状态也相同，于是 `[3, 7]` 和 `[5, 2]` 抽到同样的两个数，两个 worker 做出一模一样的增强；下一轮重新启动 worker，又从头重复一遍。
>
> 解决办法是传一个 `worker_init_fn`，它在每个 worker 启动时执行一次，用这个 worker 的种子重建生成器：
>
> ```python
> def reseed(worker_id):
>     info = get_worker_info()
>     info.dataset.rng = np.random.default_rng(info.seed)
> ```

### 3. 换 num_workers，结果为什么会变

看上面输出里的样本 0：2 个 worker 时抽到 4，3 个 worker 时抽到 98。把每个 worker 的随机数序列摊开就清楚了：

![同一个 generator，2 个和 3 个 worker 时各样本抽到的随机数](/img/in-post/pytorch-training-system-dataloader-how-a-batch-is-made-worker-seeds.svg)

每个 worker 的随机数序列没有变，变的是谁去用它：第 3 个 batch `[0, 8]` 在 2 个 worker 时轮到 worker 0，在 3 个 worker 时轮到 worker 2。所以：

- 固定 `generator` 并且 `num_workers` 不变，顺序和增强都能复现；
- 只改 `num_workers`，**样本顺序不变，增强变了**。

想让增强与 `num_workers` 无关，就不要用 worker 的随机数序列，而是**给每个样本单独算一个种子**。种子由（总种子，第几轮，样本编号）三个数决定，谁来做都一样：

```python title='按样本定种子：结果与 num_workers 无关'
class AugmentBySample(Toy):
    seed, epoch = 0, 0

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        return i, int(rng.integers(100))


for num_workers in (0, 2, 3):
    dl = DataLoader(AugmentBySample(), batch_size=2, shuffle=True, num_workers=num_workers,
                    generator=torch.Generator().manual_seed(0))
    print(num_workers, [r.tolist() for _, r in dl])
```

```text title='输出'
0 [[72, 99], [86, 22], [85, 54], [88, 54], [65, 24]]
2 [[72, 99], [86, 22], [85, 54], [88, 54], [65, 24]]
3 [[72, 99], [86, 22], [85, 54], [88, 54], [65, 24]]
```

三行完全相同。每一轮开始前把 `epoch` 加一，下一轮的增强就会换。（`persistent_workers=True` 时 worker 手里是旧的副本，在主进程改 `epoch` 传不过去，要换别的办法把轮数带进去。）

## 五、从主机内存到 GPU

DataLoader 交出的 batch 在主机内存里，前向之前要拷到 GPU。这一段有两个开关，一般一起打开：

```python title='两个开关'
loader = DataLoader(ds, batch_size=2, num_workers=2, pin_memory=True)      # 开关一
for inputs, targets, idx in loader:
    inputs = inputs.to(device, non_blocking=True)                          # 开关二
    targets = targets.to(device, non_blocking=True)
```

### 1. pin_memory：把中转拷贝挪出训练循环

普通内存叫可分页内存（pageable memory）：内存紧张时，操作系统可以把其中的页换到磁盘上，页的物理地址不固定。GPU 从主机取数据靠 DMA，也就是不经过 CPU、由硬件按物理地址直接搬，这要求页固定不动。固定住的内存叫**锁页内存**（pinned memory）。

所以从普通内存拷到 GPU，一定要经过一块锁页内存中转：

![普通内存与锁页内存两条路径：中转那次拷贝由谁做](/img/in-post/pytorch-training-system-dataloader-how-a-batch-is-made-pinned-path.svg)

**说明**：

- **不开 `pin_memory`**：执行 `.to()` 时，由 CUDA 驱动把数据搬进它自己的锁页中转区，再搬到 GPU。第一段要 CPU 动手，训练循环只能等着。
- **开了 `pin_memory`**：主进程里另有一个线程，提前把每个 batch 拷进锁页内存。轮到训练循环时，数据已经在锁页内存里，只剩 DMA 一段。拷贝的次数没有少，少的是训练循环等的时间。
- `num_workers=0` 时没有这个线程，锁页那次拷贝由主进程自己做，好处就小了。
- 锁页内存不能换出，开得太多会挤占系统内存。它的总量同样受 `num_workers × prefetch_factor` 限制。

### 2. non_blocking：省的是 CPU 的时间，不是 GPU 的

GPU 上的工作排成一条队列，叫 stream：CPU 把拷贝、计算一个个排进去，GPU 按顺序执行。`non_blocking` 决定的是 CPU 把拷贝排进去之后，要不要等它做完。

![阻塞与非阻塞拷贝的时间线（示意）](/img/in-post/pytorch-training-system-dataloader-how-a-batch-is-made-non-blocking.svg)

**说明**：

- **阻塞（默认）**：`.to()` 要等拷贝完成才返回，而拷贝排在上一步的计算后面，所以 CPU 连上一步的计算也一起等了。等到拷贝结束，CPU 才开始提交这一步的计算，GPU 在这段时间里没活干。
- **非阻塞**：`.to()` 把拷贝排进队列就返回，CPU 接着提交计算，再去取下一个 batch。GPU 做完一件，下一件已经在队列里。
- **两种情况下，拷贝和计算都是先后执行的**，因为它们在同一条 stream 里（源码：[`copy_kernel_cuda`](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/cuda/Copy.cu#L817-L820) 取当前 stream，把拷贝排进去）。所以不用担心计算读到没拷完的数据；反过来，这样写也不能让拷贝与 GPU 计算重叠，要重叠得另开一条 stream。

非阻塞要求源数据在锁页内存里，这就是两个开关要一起开的原因。只开 `pin_memory` 不写 `non_blocking=True`，`.to()` 仍然会等。

### 3. 反方向的拷贝：每取一次就等一次

`loss.item()`、`output.cpu()`、`print(tensor)` 都要把数据从 GPU 取回主机，取之前必须等队列里排在前面的计算全部做完，训练循环就停在这里。哪怕只取一个标量，每步取一次也是每步等一次。

要累计的指标先在 GPU 上累加，隔若干步或一轮结束再取一次。[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)的训练函数就是这样写的。

## 六、从中断处接着读

训练一轮可能要几天，中间机器故障、任务被抢占都会打断它。模型和优化器的状态存盘就能恢复，数据这一侧还要知道读到了哪里。`DataLoader` 没有 `state_dict()`，这件事要自己做。

### 1. 要记的两样东西

用第一轮的 10 个样本，假设训练循环用完前 2 个 batch 之后中断，正确的续读应该从 `[0, 8]` 开始。要恢复到这里，需要：

1. **`epoch_rng`：这一轮开始前 `generator` 的状态。** 有了它，恢复后能重新生成同一个排列。
2. **`consumed`：这一轮已经用完了几个 batch。** 重新生成排列后，跳过这么多个。

两样都容易记错。下图是一种对的做法和三种错的做法，都从同一个中断点恢复：

![从第 2 个 batch 之后中断，一种正确的续读和三种错误的续读](/img/in-post/pytorch-training-system-dataloader-how-a-batch-is-made-resume.svg)

**说明**：

- **错法一：存中断那一刻的状态，不跳。** 整轮的排列在取第一个 batch 时就一次生成了，`generator` 的状态也已经走到排列之后。从这个状态出发，得到的是一个全新的排列，3、7、5、2 会再读一遍。
- **错法二：存中断那一刻的状态，再跳 2 个。** 跳过的是新排列的前两个 batch。3、5 读了两遍，1、9 一遍也没读。
- **错法三：跳过的个数按「已派出」算。** 2 个 worker、`prefetch_factor=1` 时，训练循环用完 2 个，主进程已经派出 4 个。跳过 4 个，`[0, 8]` 和 `[1, 6]` 就丢了。worker 预先做好但训练没用到的，都不能算。

所以状态要在**这一轮开始前**存，个数要在**一步训练做完后**才加一。

> [!NOTE] Java 经验参照：消费位点
> 这和 Kafka 消费者重启是同一个问题。`poll()` 拉到本地的消息，相当于 worker 预取的 batch；已提交的 offset，相当于 `consumed`。没处理完就提交 offset 会丢消息，对应错法三。不同的是，Kafka 的消息顺序固定在日志里，这里的顺序是随机生成的，所以除了位点，还要存下能重新生成这个顺序的随机状态。

### 2. 代码：在 Sampler 里跳过索引

跳过有两种写法。一种是照常迭代，把前 `consumed` 个 batch 扔掉；这样每个样本仍要读盘、解码、增强一遍，跳过 1 万个 batch 就白读 1 万个。另一种是在分组那一步就跳过索引，worker 根本不知道有这些 batch。这里用后一种，包一层 `BatchSampler`：

```python title='SkipBatches：恢复后的第一轮跳过前几个 batch 的索引'
class SkipBatches(Sampler):
    def __init__(self, batch_sampler):
        self.batch_sampler = batch_sampler
        self.skip = 0

    def __iter__(self):
        # !ref skip-once
        skip, self.skip = self.skip, 0
        # !ref skip-slice
        yield from itertools.islice(self.batch_sampler, skip, None)

    def __len__(self):
        return len(self.batch_sampler)


def make_loader(dataset, seed=0, num_workers=0):
    order_rng = torch.Generator().manual_seed(seed)
    batches = SkipBatches(BatchSampler(RandomSampler(dataset, generator=order_rng),
                                       batch_size=2, drop_last=False))
    loader = DataLoader(dataset, batch_sampler=batches, generator=order_rng,
                        num_workers=num_workers)
    return loader, batches, order_rng
```

**说明**：

- [`islice`](#skip-slice) 从底层的 `BatchSampler` 里丢掉前 `skip` 个列表，只过一遍整数，没有读样本。
- [取出 `skip` 的同时把它清零](#skip-once)，只对恢复后的第一轮有效，下一轮从头读。
- `RandomSampler` 和 `DataLoader` 用同一个 `order_rng`，与前面 `shuffle=True, generator=...` 的效果完全相同：先抽 `base_seed`，再生成排列。

训练循环里，记位置和恢复位置各两行：

```python title='read：读若干轮数据，可以中断，也可以从某个位置接着读'
def read(n_epochs, position=None, stop_after=None, num_workers=0):
    loader, batches, order_rng = make_loader(Toy(10), num_workers=num_workers)
    epoch, consumed, log = 0, 0, []
    if position is not None:
        # !ref restore +1
        order_rng.set_state(position["epoch_rng"])
        epoch, consumed = position["epoch"], position["consumed"]

    while epoch < n_epochs:
        # !ref before-epoch
        epoch_rng = order_rng.get_state()
        batches.skip = consumed
        for inputs, targets, idx in loader:
            log.append(idx.tolist())          # 真实训练在这里做前向、反向和更新
            # !ref count-after
            consumed += 1
            if len(log) == stop_after:        # 模拟中断：交出此刻的位置
                return log, {"epoch": epoch, "epoch_rng": epoch_rng, "consumed": consumed}
        epoch, consumed = epoch + 1, 0
    return log, None
```

1. [每一轮开始前](#before-epoch)存下 `order_rng` 的状态，这时排列还没有生成。
2. [一步训练做完后](#count-after) `consumed` 才加一。
3. [恢复时](#restore)先把 `order_rng` 拨回那一轮开始前，再把 `consumed` 交给 `batches.skip`。

### 3. 验证：在每一个位置中断都接得上

先在第 2 个 batch 之后中断，看接着读到什么；再把两轮共 10 个 batch 的每个位置都试一遍，用 0 个和 2 个 worker 各试一次：

```python title='中断再续读，与不中断的顺序比较'
full, _ = read(2)
head, position = read(2, stop_after=2)
tail, _ = read(2, position=position)
print(head)
print(tail[:3], tail[3:])

for num_workers in (0, 2):
    ok = []
    for k in range(1, 10):
        head, position = read(2, stop_after=k, num_workers=num_workers)
        tail, _ = read(2, position=position, num_workers=num_workers)
        ok.append(head + tail == full)
    print(num_workers, ok)
```

```text title='输出'
[[3, 7], [5, 2]]
[[0, 8], [1, 6], [9, 4]] [[1, 3], [2, 7], [5, 9], [0, 6], [4, 8]]
0 [True, True, True, True, True, True, True, True, True]
2 [True, True, True, True, True, True, True, True, True]
```

第一轮剩下的 `[0, 8] [1, 6] [9, 4]` 接上了，第二轮也和不中断时一样。`k = 5` 恰好在一轮的末尾，这时 `consumed` 等于 5，恢复后这一轮一个也不剩，直接进入下一轮，不用单独处理。

续读只和主进程里的顺序有关，所以恢复后换一个 `num_workers` 也接得上。

> [!NOTE] 打开 persistent_workers 时要分开两个生成器
> `persistent_workers=True` 时，worker 跨轮保留，`base_seed` 只在第一轮抽一次，第二轮起只生成排列。恢复后的 DataLoader 是新建的，第一轮又会先抽一次 `base_seed`，和中断前就错开了一步。实测从第二轮中断处恢复，顺序对不上。解决办法是给 `RandomSampler` 和 `DataLoader` 各用一个 `Generator`，位置里存 `RandomSampler` 的那个。

> [!NOTE] 数据增强也要接得上
> 上面恢复的是样本顺序。worker 自己的随机数序列没有恢复：新的 worker 从序列开头用起，而不中断时，它已经用掉了前几个。要让增强也逐位一致，用第四章「按样本定种子」的写法，增强只取决于（总种子，第几轮，样本编号），与做到哪里无关。

> [!NOTE] 多卡训练与现成的实现
> - `DistributedSampler` 每一轮用 `seed + epoch` 作种子生成排列（[源码](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/distributed.py#L111)），不依赖生成器的状态，存 `epoch` 和 `consumed` 就够，恢复后记得调 `set_epoch(epoch)`。
> - `IterableDataset` 没有索引可跳，要由每个 worker 自己记读到了哪个文件的哪个位置。
> - [torchdata](https://github.com/meta-pytorch/data) 的 `StatefulDataLoader` 给 DataLoader 加上了 `state_dict()` 和 `load_state_dict()`，把这些位置一起管起来，torchtitan 用的就是它。

`epoch_rng` 和 `consumed` 要和模型、优化器的状态存在同一个文件里：分开存，中断恰好发生在两次写盘之间，两边就对不上了。[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)的 `save_checkpoint` 会把它们存在一起，并用这 10 个样本验证恢复后的参数与不中断时逐位相同。

## 七、本文小结

- 一次迭代是取 batch、清梯度、前向、反向、更新，隔若干步存盘。本篇讲取 batch 和存盘时的数据位置，其余在下篇。
- Dataset 回答第 i 个样本是什么，Sampler 给出顺序，DataLoader 分组、派发、收取。一个 batch 从索引到 Tensor 经过四步：给索引、分组、取样本、`collate_fn` 拼接。
- `IterableDataset` 没有 Sampler，每个 worker 都会从头读一遍，要用 `get_worker_info()` 自己分片。
- 一个 batch 由一个 worker 从头做到尾。`spawn`、`forkserver` 要求主模块有 `__main__` 保护，Dataset 和 `collate_fn` 能 pickle。
- 两种队列都没有设容量。限量靠派发：已派出未交出的 batch 不超过 `num_workers × prefetch_factor` 个，训练循环取走一个才补派一个。
- 默认按派发顺序交出，一个慢样本会让后面的 batch 和别的 worker 一起等；`in_order=False` 先做完先交出，但顺序不可复现。
- 样本顺序由主进程的 `generator` 决定，与 `num_workers` 无关；增强由每个 worker 的种子 `base_seed + k` 决定，换 `num_workers` 就会变，除非按样本定种子。
- `pin_memory=True` 把中转拷贝挪到另一个线程，`non_blocking=True` 让 CPU 不等拷贝完成。拷贝和计算在同一条 stream 里，仍然先后执行。
- 续读要记两样：这一轮开始前 `generator` 的状态，和这一轮已经用完的 batch 数。跳过在 Sampler 里做，不读样本。

| 路径 | 内容 |
|---|---|
| [`torch/utils/data/dataloader.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/dataloader.py) | `DataLoader`、单进程和多进程两种迭代器、索引的派发与按序交出 |
| [`torch/utils/data/sampler.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/sampler.py) | `SequentialSampler`、`RandomSampler`、`BatchSampler` |
| [`torch/utils/data/distributed.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/distributed.py) | `DistributedSampler` |
| [`torch/utils/data/_utils/`](https://github.com/pytorch/pytorch/tree/v2.16.0/torch/utils/data/_utils) | `worker.py`：worker 进程的主循环与种子<br/>`collate.py`：`default_collate`<br/>`pin_memory.py`：pin_memory 线程 |

Table: 本篇涉及的源码位置

数据这一侧讲完了：batch 已经在 GPU 上，中断后也能从原处接着读。一次迭代里剩下的几行，由[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)接着讲：

> **拿到 batch 之后，模型和优化器怎样配合着改同一批参数？存盘时除了数据位置，还要存哪些状态，恢复后才和没中断过一样？**

## 八、自测

1. 10 个样本，`batch_size=4`，`drop_last=False`。一轮有几个 batch？最后一个有几个样本？

   <details markdown="1"><summary>答案</summary>

   3 个，最后一个有 2 个样本（4 + 4 + 2 = 10）。`drop_last=True` 时是 2 个 batch，丢掉 2 个样本。见[第二章第 1 节](#1-datasetsamplerdataloader-的分工)。
   </details>

2. 一个 `IterableDataset` 吐出 0～9，没有做分片，`num_workers=3`。一轮一共读到多少个样本？

   <details markdown="1"><summary>答案</summary>

   30 个。每个 worker 各有一份 Dataset，都从头读一遍，每个数出现 3 次。用 `get_worker_info()` 分片后是 10 个。见[第二章第 3 节](#3-iterabledataset-为什么会重复读)。
   </details>

3. `num_workers=4`，`prefetch_factor=2`，训练循环停在一个断点上不动。worker 会一直把数据做下去吗？内存里最多有几个做好的 batch 等着？

   <details markdown="1"><summary>答案</summary>

   不会，最多 4 × 2 = 8 个。训练循环不取，主进程就不补派索引，worker 做完手里的就停在 `index_queue.get()` 上。见[第三章第 3 节](#3-靠派发索引限量不靠队列容量)。
   </details>

4. 2 个 worker，第 0 个 batch 要 7 个时间单位，其余都是 2 个。默认设置下，训练循环最早什么时候拿到第 1 个 batch（编号从 0 开始）？

   <details markdown="1"><summary>答案</summary>

   它在时刻 2 就做好了，但要等第 0 个 batch 在时刻 7 先交出；训练第 0 个 batch 用 1 个单位，所以时刻 8 才拿到。`in_order=False` 时时刻 2 就能拿到。见[第三章第 4 节](#4-按顺序交出慢样本会卡住谁)。
   </details>

5. 准备一个 batch 要 300 ms，训练一步 80 ms，CPU 核数足够。`num_workers` 至少取多少，GPU 才不用等？

   <details markdown="1"><summary>答案</summary>

   4。300 ÷ 3 = 100 ms，比 80 ms 慢；300 ÷ 4 = 75 ms，够快。见[第三章第 5 节](#5-num_workers-取多少)。
   </details>

6. 固定了 `generator` 的种子，把 `num_workers` 从 2 改成 3。样本顺序变不变？在 `__getitem__` 里用 `torch.rand` 做的增强变不变？

   <details markdown="1"><summary>答案</summary>

   顺序不变，它在主进程里由 `generator` 决定。增强会变：第 3 个 batch 从 worker 0 换到了 worker 2，用的是另一个种子的随机数。按（总种子，第几轮，样本编号）给每个样本定种子，就都不变了。见[第四章第 3 节](#3-换-num_workers结果为什么会变)。
   </details>

7. `pin_memory=True`，但 `.to(device)` 没写 `non_blocking=True`。训练循环会不会停下来等拷贝？

   <details markdown="1"><summary>答案</summary>

   会。`pin_memory` 只是让数据提前进了锁页内存，要不要等由 `non_blocking` 决定。见[第五章第 2 节](#2-non_blocking省的是-cpu-的时间不是-gpu-的)。
   </details>

8. 这一轮的顺序是 `[3, 7] [5, 2] [0, 8] [1, 6] [9, 4]`，用完第 3 个 batch 后中断。`consumed` 应该是多少？恢复后第一个 batch 是什么？如果存的是中断那一刻的 `generator` 状态，会怎样？

   <details markdown="1"><summary>答案</summary>

   `consumed = 3`，恢复后第一个是 `[1, 6]`。存中断那一刻的状态，恢复后生成的是一个新的排列，跳过它的前 3 个，会有样本重复读、有样本漏读。见[第六章第 1 节](#1-要记的两样东西)。
   </details>

[^q0]: **并行**：主进程把样本编号分好组，轮流派给各个 worker，每个 worker 把一个 batch 从取样本做到拼接，再经共享内存交回，主进程按派发顺序交给训练循环。**不撑爆内存**：靠派发限量，不靠队列容量。一开始只派出 `num_workers × prefetch_factor` 个 batch 的索引，训练循环取走一个才补派一个，worker 没有新索引就停下，所以已派出未交出的 batch 不会超过这个数。详见[第三章](#三worker-进程)。

[^q1]: 记两样东西：这一轮开始前 `generator` 的状态，和这一轮已经用完的 batch 数。恢复时把 `generator` 拨回那个状态，重新生成同一个排列，再在 Sampler 里跳过已经用完的那几个。不能存中断那一刻的状态，因为整轮的排列在取第一个 batch 时就生成了；也不能按已派出的个数跳，worker 预取了但训练没用到的会丢。详见[第六章](#六从中断处接着读)。
