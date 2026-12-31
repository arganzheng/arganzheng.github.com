---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（04）：nn.Module——登记、遍历与调用"
subtitle: "nn.Module: Registration, Traversal and the Call Protocol"
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-02-15
---

> **更新 @2026-12-29**：本文的 PyTorch 源码引用与行为以 v2.16.0 为准。

[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)讲的是一次前向怎样记成计算图、`backward()` 怎样把梯度写回 leaf Tensor。真实的模型有成百上千个这样的 leaf Tensor，分散在层层嵌套的对象里。写模型的人只是把它们赋成属性，之后却可以用一行代码把它们全部交给优化器、全部搬到 GPU、全部存成文件。

这一篇讲这些「全部」是怎么做到的：

> **写下 `self.fc = nn.Linear(4, 8)` 之后，`parameters()`、`.to()`、`train()`、`state_dict()` 是怎么找到这个 `Linear` 和它的权重的？`model(x)` 与 `model.forward(x)` 又差在哪里？[^q0]**

## 一、总览：一个例子和四个机制

本篇按 `nn.Module` 的四个机制组织，顺序就是一个模型对象从建好到被使用的先后：先看登记完成之后内存里是什么样（第二章），再看登记和取值是怎么实现的（第三章），然后是遍历（第四章）和它最重要的一个产物 `state_dict`（第五章），最后是调用（第六章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先看实例里的三张表，再看它们怎样被填上、怎样被递归遍历，遍历拍平成 state_dict，最后是 net(x) 的调用
flowchart TB
    C2["<b>实例里有什么（第二章）</b><br/>• _modules、_parameters、_buffers 三张表<br/>• Parameter、Buffer 与普通属性"]
    C3["<b>登记与取值（第三章）</b><br/>• __setattr__ 按类型写进三张表<br/>• __getattr__ 回到三张表里找<br/>• 漏登记的写法与三种容器"]
    subgraph TR["遍历及其产物（第四、五章）"]
        direction TB
        C4["<b>遍历（第四章）</b><br/>• named_modules 沿 _modules 先序递归<br/>• parameters()、.to()、train() 都走这个递归"]
        C5["<b>state_dict（第五章）</b><br/>• 按「路径 + 名字」拍平成字典<br/>• 返回引用，load_state_dict 按键对齐<br/>• 大模型先在 meta 上构造，再换进权重"]
        C4 -->|"遍历时把表项写进一个字典"| C5
    end
    C6["<b>调用（第六章）</b><br/>• __call__ 在 forward 前后执行 hook<br/>• 直接调 forward 跳过 hook"]
    C2 -->|"三张表是谁填的"| C3
    C3 -->|"登记好的树怎样被找全"| C4
    C5 -->|"树建好、能存取之后，用它做前向"| C6
    classDef st fill:#e3f2fd,stroke:#1565c0;
    classDef tr fill:#e8f5e9,stroke:#2e7d32;
    classDef cfwd fill:#fff3e0,stroke:#ef6c00;
    class C2,C3 st;
    class C4,C5 tr;
    class C6 cfwd;
```

**说明**：

- **实例里有什么**：`Module.__init__` 建三张表，`Net` 实例的内存图上每个子模块、参数、Buffer 各在哪张表里（[第二章](#二实例里有什么三张登记表)）。
- **登记与取值**：赋值时 `__setattr__` 按值的类型决定进哪张表，读属性时 `__getattr__` 再去三张表里找；包在 list 里的 Module 不会被登记（[第三章](#三登记与取值)）。
- **遍历**：`parameters()`、`.to()`、`train()` 都是从根沿 `_modules` 递归，对每个节点的表做同一件事（[第四章](#四遍历所有自动的事是同一个递归)）。
- **`state_dict`**：遍历的一个产物，把 Parameter 和要保存的 Buffer 按路径名写进字典，返回的是引用（[第五章](#五state_dict把树拍平成一个字典)）。
- **调用**：`net(x)` 经过 `__call__`，在 `forward` 前后执行登记在实例上的 hook（[第六章](#六调用netx-到-forward-之间)）。

全文用下面这个模型做例子。它有嵌套的子模块、一个数量由参数决定的列表、会随训练状态改变行为的 Dropout 和 BatchNorm，还有一个普通的 Python 属性：

```python title='贯穿全文的例子：Net'
import torch
from torch import nn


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


net = Net()
```

`nn.Module` 为这个对象做的事可以归成四个机制，后面一章讲一个：

| 机制 | 什么时候发生 | 做了什么 | 靠它工作的 API |
|---|---|---|---|
| 登记 | 给属性赋值时 | 按值的类型，把它记进实例的三张表之一 | `self.x = ...`<br/>`register_buffer` |
| 取值 | 读属性时 | 普通查找找不到，再去三张表里找 | `self.fc`、`net.embed.weight` |
| 遍历 | 调用这些 API 时 | 沿 `_modules` 递归走遍整棵树，对每个节点的表做同一件事 | `parameters()`<br/>`.to()`、`.half()`<br/>`train()`、`eval()`<br/>`state_dict()` |
| 调用 | `net(x)` 时 | 在 `forward` 前后执行登记在这个实例上的 hook | `net(x)`<br/>`register_forward_hook` |

Table: nn.Module 的四个机制

本文的章节安排：

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 实例里有什么 | `Module.__init__` 建的三张表<br/>`Net` 实例的内存图<br/>Parameter、Buffer、普通属性的区别<br/>一个模型对象包含什么 |
| 三 | 登记与取值 | `__setattr__` 的判断顺序<br/>`__getattr__` 去哪里找<br/>漏登记的两种写法和症状<br/>三种容器 |
| 四 | 遍历 | `named_modules` 的递归和名字的由来<br/>`parameters()` 怎样去重<br/>`.to()` 对 Parameter 和 Buffer 的不同做法<br/>`train()` / `eval()` 改了什么、谁读它 |
| 五 | `state_dict` | 怎样把树拍平成字典，包一层后键怎样变<br/>返回的是引用<br/>`load_state_dict` 怎样对齐<br/>在 meta 设备上构造再加载<br/>它不包含什么 |
| 六 | 调用 | `__call__` 到 `forward` 之间的 hook<br/>直接调 `forward` 少了什么<br/>hook 的用途和代价 |
| 七 | 本文小结 | 含源码位置 |
| 八 | 自测 | 10 道题 |

Table: 本文的章节安排

DataLoader 在[《训练系统（上）》](/pytorch-training-system-dataloader-how-a-batch-is-made.html)，Optimizer、训练循环、混合精度和 checkpoint 在[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)。

## 二、实例里有什么：三张登记表

### 1. `Module.__init__` 建了什么

`Net.__init__` 的第一行是 `super().__init__()`。它在实例上建了一批空的容器，其中三个字典是后面所有机制的基础（源码：[`Module.__init__`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/module.py#L482)）：

```python title='Module.__init__ 的核心几行'
super().__setattr__("training", True)
super().__setattr__("_parameters", {})
super().__setattr__("_buffers", {})
super().__setattr__("_non_persistent_buffers_set", set())
...                                        # 十一张 hook 表
super().__setattr__("_modules", {})
```

`Net()` 构造完之后，打印实例的 `__dict__` 有哪些键：

```python title='Net 实例的 __dict__ 里有什么'
for key in vars(net):
    print(key)
print(list(net._modules.keys()), list(net._parameters.keys()), list(net._buffers.keys()))
print('embed' in vars(net), 'n_blocks' in vars(net))
```

```text title='输出'
training
_parameters
_buffers
_non_persistent_buffers_set
_backward_pre_hooks
_backward_hooks
_is_full_backward_hook
_forward_hooks
_forward_hooks_with_kwargs
_forward_hooks_always_called
_forward_pre_hooks
_forward_pre_hooks_with_kwargs
_state_dict_hooks
_state_dict_pre_hooks
_load_state_dict_pre_hooks
_load_state_dict_post_hooks
_modules
n_blocks
['embed', 'blocks', 'drop', 'head'] [] []
False True
```

**说明**：

- `__dict__` 一共 18 个键。名字里带 `hook` 的 12 个是十一张 hook 表加一个标志位，第六章讲。
- `__dict__` 里没有 `embed`、`blocks`、`drop`、`head` 这四个键。它们被放进了 `_modules` 这张表。
- `n_blocks` 是一个整数，留在 `__dict__` 里，是普通属性。
- `Net` 自己的 `_parameters` 和 `_buffers` 是空的。它的 243 个参数都在子模块的表里。

### 2. `Net` 实例的内存图

![Net 各实例的三张登记表与子模块引用](/img/in-post/pytorch-module-instance-tables.svg)

**说明**：

- **每个 Module 实例都有自己的三张表**，不是整个模型共用一份。`Net`、`Linear`、`ModuleList`、`Block`、`BatchNorm1d` 各有各的 `_modules`、`_parameters`、`_buffers`。
- **树的边在 `_modules` 里**。`Net._modules['blocks']` 指向 `ModuleList`，`ModuleList._modules['0']` 指向第一个 `Block`，`Block._modules['bn']` 指向 `BatchNorm1d`。从根沿 `_modules` 一路走，就能走到每一个子模块。
- **在 `Net` 里，Tensor 都挂在叶子上**。有参数的是 `Linear` 和 `BatchNorm1d`，有 Buffer 的只有 `BatchNorm1d`。`Net`、`ModuleList`、`Block` 三层的 `_parameters`、`_buffers` 都是空的。这不是规定：任何 Module 都可以直接有自己的 Parameter，下一节的 `M` 就是；ViT 的 `cls_token` 也常常直接挂在模型最外层。
- **`ModuleList` 也是一个 Module**。它没有 `forward`，作用就是提供一张 `_modules` 表，键是 `'0'`、`'1'` 这样的字符串。
- `training` 是每个实例上的一个布尔值，初始为 `True`。

### 3. Parameter、Buffer 与普通属性

三张表里，`_modules` 放子模块，另外两张放 Tensor。一个 Tensor 属于模型，有三种放法：

| 放法 | 怎么写 | 放在哪里 | `parameters()` | `state_dict()` | `.to()` / `.half()` |
|---|---|---|---|---|---|
| Parameter | `self.w = nn.Parameter(t)` | `_parameters` | 有 | 有 | 跟着变 |
| Buffer | `self.register_buffer("m", t)`<br/>`self.m = nn.Buffer(t)` | `_buffers` | 没有 | 有 | 跟着变 |
| 不保存的 Buffer | `self.register_buffer("m", t, persistent=False)` | `_buffers`<br/>名字另记在 `_non_persistent_buffers_set` | 没有 | 没有 | 跟着变 |
| 普通属性 | `self.t = torch.ones(3)` | `__dict__` | 没有 | 没有 | 不变 |

Table: 一个 Tensor 放进 Module 的四种方式

**说明**：

- **Parameter** 是 `Tensor` 的子类，构造时 `requires_grad` 默认为 `True`。它表示「这个 Tensor 要交给优化器更新」。
- **Buffer** 是属于模型、但不由优化器更新的 Tensor。`BatchNorm1d` 的 `running_mean` 就是：它由前向时的统计量更新，推理时要用，所以要随模型保存和迁移，但没有梯度。
- **不保存的 Buffer** 用于可以从别的状态重新算出来的东西，比如一张固定的 mask：它要跟着模型上 GPU，但没必要占 checkpoint 的空间。
- `requires_grad=True` 和「是 Parameter」是两回事。`self.weight = torch.randn(4, 2, requires_grad=True)` 能参与求导，但它是普通属性，`parameters()` 里没有它，优化器拿不到。

用一个小类把四种放法都写上，看它们各自的去向：

```python title='四种放法的去向'
class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.ones(3)
        self.register_buffer("offset", torch.zeros(3))
        self.register_buffer("mask", torch.ones(3), persistent=False)
        self.gain = nn.Parameter(torch.ones(3))

m = M()
print([n for n, _ in m.named_parameters()])
print([n for n, _ in m.named_buffers()])
print(list(m.state_dict().keys()))
m.double()
print(m.scale.dtype, m.offset.dtype, m.mask.dtype, m.gain.dtype)
```

```text title='输出'
['gain']
['offset', 'mask']
['gain', 'offset']
torch.float32 torch.float64 torch.float64 torch.float64
```

`mask` 是 Buffer 但不进 `state_dict`；`scale` 是普通属性，`m.double()` 之后仍是 `float32`。

### 4. 一个模型对象包含什么

`Net` 这个对象由下面几部分组成：

| 组成部分 | 在 `Net` 里是什么 | 放在哪里 | 哪里讲 |
|---|---|---|---|
| 子模块，组成一棵树 | `embed`、`blocks`、`drop`、`head`，连同里面的共 11 个 Module | 各实例的 `_modules` | 本章、[第四章](#四遍历所有自动的事是同一个递归) |
| 要训练的 Tensor | 12 个 Parameter，243 个数 | `Linear`、`BatchNorm1d` 实例的 `_parameters` | 本章、[第三章](#三登记与取值) |
| 不训练但属于模型的 Tensor | 6 个 Buffer：两个 BatchNorm 的统计量 | `BatchNorm1d` 实例的 `_buffers` | 本章 |
| 普通属性 | `n_blocks`，以及各层的超参数如 `in_features`、`p` | 各实例的 `__dict__` | 本章 |
| 训练 / 评估状态 | 11 个 `training` 布尔值 | 各实例的 `__dict__` | [第四章第 4 节](#4-train-与-eval递归改一个布尔值) |
| hook | 十一张 hook 表，默认都是空的 | 各实例的 `__dict__` | [第六章](#六调用netx-到-forward-之间) |
| 前向的计算 | 每个类的 `forward` 方法，自己写的有 `Net.forward`、`Block.forward` | 类上的方法，不在实例里 | [第六章](#六调用netx-到-forward-之间) |

Table: Net 对象的组成部分和它们放在哪里

**说明**：

- **结构是静态的，数据流是动态的**。前四行是 `__init__` 执行完就定下来的，存在实例里，可以遍历、保存、迁移；`training` 和 hook 也存在实例里，但随时可以改（`eval()` 改前者，`register_*_hook` 改后者）。最后一行是代码：数据按什么顺序经过哪些子模块，要到 `forward` 被调用时才决定，每次调用可以不同。
- **`forward` 里用到的不全在 Module 树上**。`Block.forward` 里的 `torch.relu` 和残差的 `x + ...` 是直接调用的 Tensor 运算，没有参数，也不是子模块，树上没有它们。`print(net)` 和 `named_modules()` 列出的是结构，看不出这条旁路。
- **Module 树不是计算图**。梯度记录开着时，每次前向 Autograd 另外记一张计算图，记的是这一次实际执行了哪些运算；它在 `backward()` 之后释放，下一次前向重新建（[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)）。Module 树从构造到销毁一直在。

## 三、登记与取值

### 1. 赋值时：`__setattr__` 的判断顺序

Python 里 `self.fc = value` 会调用 `type(self).__setattr__(self, "fc", value)`。`nn.Module` 重写了这个方法，按值的类型决定把它放到哪里（源码：[`Module.__setattr__`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/module.py#L1981)）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：__setattr__ 的判断顺序：先看是不是 Parameter，再看是不是 Module，再看是不是 Buffer，都不是才当普通属性
flowchart TB
    S["self.name = value"]
    Q1{"value 是 nn.Parameter？"}
    Q2{"value 是 nn.Module？"}
    Q3{"value 是 nn.Buffer，<br/>或 name 已在 _buffers 里？"}
    P["<b>登记进 _parameters</b><br/>register_parameter(name, value)"]
    M["<b>登记进 _modules</b><br/>_modules#91;name#93; = value"]
    B["<b>登记进 _buffers</b><br/>register_buffer(name, value)"]
    D["<b>普通属性</b><br/>object.__setattr__，写进 __dict__"]

    S --> Q1
    Q1 -->|"是"| P
    Q1 -->|"否"| Q2
    Q2 -->|"是"| M
    Q2 -->|"否"| Q3
    Q3 -->|"是"| B
    Q3 -->|"否"| D

    classDef visible fill:#e8f5e9,stroke:#2e7d32;
    classDef plain fill:#eeeeee,stroke:#757575;
    classDef q fill:#fff8e1,stroke:#f9a825;
    class P,M,B visible;
    class D plain;
    class Q1,Q2,Q3 q;
```

**说明**：

- **判断依据是值的运行时类型**，与属性叫什么名字无关。`self.fc = nn.Linear(4, 8)` 进 `_modules`，`self.fc = [nn.Linear(4, 8)]` 的值是 list，三个判断都答「否」，成为普通属性。
- **同一个名字只会在一个地方**。登记 Parameter 之前，代码先把这个名字从 `__dict__`、`_buffers`、`_modules` 里删掉；登记 Module 时同理。
- **名字已经登记过，就不能再赋成别的类型**。给一个已是 Parameter 的名字赋普通 Tensor 会报错，只接受 `Parameter` 或 `None`：

  ```text title='lin.weight = torch.randn(8, 4) 的报错'
  TypeError: cannot assign 'torch.FloatTensor' as parameter 'weight' (torch.nn.Parameter or None expected)
  ```

- **Buffer 有两条登记路径**。一条是值的类型是 `nn.Buffer`（PyTorch 2.5 加入，写法与 `nn.Parameter` 对称）；另一条是名字已经用 `register_buffer` 登记过，之后 `self.running_mean = new_tensor` 更新的仍是 `_buffers` 里那一项。普通 Tensor 赋给一个没登记过的名字，只是普通属性。
- **必须先调 `super().__init__()`**。三张表是它建的，表还不存在时给属性赋 Module 会报错：

  ```text title='忘了 super().__init__() 的报错'
  AttributeError: cannot assign module before Module.__init__() call
  ```

> [!NOTE] Java 经验参照：字段赋值时的登记
> Java 里给字段赋值没有可拦截的入口，对象不知道自己被赋了什么；框架要发现「哪些字段归它管」，通常靠注解加反射（如 Spring 的 `@Autowired`、JPA 的 `@Column`），是声明式的。Python 的属性赋值会经过 `__setattr__`，`nn.Module` 在这里按**值的运行时类型**决定是否登记：一个 `double[]` 字段不会因为放进对象就被优化器看到，一个 `nn.Parameter` 属性却会；换成普通 `Tensor` 或 Python list，同样的赋值语句就只是普通属性。后果是漏登记没有任何编译期或运行期报错，只能靠 `named_parameters()`、`state_dict().keys()` 自查。

### 2. 取值时：`__getattr__` 去哪里找

`embed` 不在 `__dict__` 里，`net.embed` 却能取到。Python 读属性时先做普通查找（实例的 `__dict__`、类和父类），找不到才调用 `__getattr__`。`nn.Module` 的 `__getattr__` 依次查三张表（源码：[`Module.__getattr__`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/module.py#L1964)）：

```python title='Module.__getattr__（省略了表不存在时的判断）'
def __getattr__(self, name):
    if name in self._parameters:
        return self._parameters[name]
    if name in self._buffers:
        return self._buffers[name]
    if name in self._modules:
        return self._modules[name]
    raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
```

```python title='取出来的就是表里的那个对象'
print(net.embed is net._modules['embed'])
print(net.embed.weight is net.embed._parameters['weight'])
```

```text title='输出'
True
True
```

**说明**：

- `net.embed.weight` 走了两次 `__getattr__`：第一次在 `Net._modules` 里找到 `Linear`，第二次在 `Linear._parameters` 里找到 `weight`。
- 普通属性（`net.n_blocks`、`net.training`）在第一步的普通查找里就找到了，不经过 `__getattr__`。
- 读子模块和参数比读普通属性多一次 Python 函数调用和最多三次字典查找，`forward` 里每一次 `self.fc` 都要走这条路。与一次 `Linear` 的计算相比，这点开销可以忽略。

### 3. 漏登记：两种常见写法和症状

登记只发生在「值的类型是 Parameter、Module 或 Buffer」的那一刻。把它们包在别的东西里，或者用普通 Tensor，就漏了：

```python title='BadNet：list 里的 Linear 和普通 Tensor 都没有登记'
class BadNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 8), nn.Linear(8, 3)]
        self.offset = torch.zeros(3)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x + self.offset


bad = BadNet()
print(bad(torch.randn(2, 4)).shape)
print(sum(p.numel() for p in bad.parameters()), list(bad.state_dict().keys()))
bad.double()
print(bad.layers[0].weight.dtype, bad.offset.dtype)
torch.optim.SGD(bad.parameters(), lr=0.1)
```

```text title='输出'
torch.Size([2, 3])
0 []
torch.float32 torch.float32
ValueError: optimizer got an empty parameter list
```

**说明**：

- 前向正常。`forward` 里用的是 `self.layers` 这个普通属性，Python 层面没有任何问题。
- `parameters()` 是空的，`state_dict()` 是空的，`bad.double()` 一个 Tensor 也没改。这三个 API 都只看三张表。
- 这个例子里所有参数都漏了，优化器直接报错。更隐蔽的情形是只漏一部分：模型里既有正常登记的层，又有一个 list 里的层。这时优化器不报错，训练能跑，loss 也会降，只是 list 里的层一直停在初始值，存下来的 checkpoint 里也没有它们。
- 换成 `.to("cuda")` 时症状是前向报设备不一致：登记过的参数上了 GPU，漏掉的还在 CPU。

修法是让值的类型对上：

| 漏登记的写法 | 改成 |
|---|---|
| `self.layers = [nn.Linear(...), ...]` | `self.layers = nn.ModuleList([...])` |
| `self.heads = {"cls": nn.Linear(...)}` | `self.heads = nn.ModuleDict({...})` |
| `self.offset = torch.zeros(3)`，要训练 | `self.offset = nn.Parameter(torch.zeros(3))` |
| `self.offset = torch.zeros(3)`，不训练 | `self.register_buffer("offset", torch.zeros(3))` |

Table: 漏登记的写法与对应的改法

### 4. 三种容器

`ModuleList`、`ModuleDict`、`Sequential` 自己都是 Module，所以赋给属性时会被登记，里面的子模块再登记在它们自己的 `_modules` 表里。三者的区别在怎么取、有没有 `forward`：

| 容器 | `_modules` 的键 | 有没有 `forward` | 适合 |
|---|---|---|---|
| `ModuleList` | `'0'`、`'1'`、…… | 没有，自己写循环 | 数量由参数决定的一组同类层，循环里还要插别的逻辑 |
| `ModuleDict` | 你给的字符串 | 没有，自己按名字取 | 按名字选用的一组子模块，如多任务的几个输出头 |
| `Sequential` | `'0'`、`'1'`、…… | 有，依次调用每个子模块 | 上一个的输出就是下一个的输入，没有分支和旁路 |

Table: 三种 Module 容器

`Net` 用 `ModuleList` 装 `Block`，因为层数由 `n_blocks` 决定。`Block.forward` 里有一条旁路（`x + ...`），所以它是自定义 Module，不能写成 `Sequential`。

## 四、遍历：所有「自动」的事是同一个递归

`parameters()`、`.to()`、`train()`、`state_dict()` 的实现是同一个模式：沿 `_modules` 走遍整棵树，对每个节点自己的表做一件事。

### 1. `named_modules`：走的顺序和名字的由来

```python title='Module.named_modules 的核心（省略文档和去重参数）'
def named_modules(self, memo=None, prefix=""):
    if memo is None:
        memo = set()
    if self not in memo:
        memo.add(self)
        yield prefix, self
        for name, module in self._modules.items():
            submodule_prefix = prefix + ("." if prefix else "") + name
            yield from module.named_modules(memo, submodule_prefix)
```

（源码：[`Module.named_modules`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/module.py#L2850)）

它先交出自己，再按 `_modules` 里的顺序对每个子模块递归，是一次先序深度优先遍历。`Net` 走出来的顺序：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：named_modules 在 Net 上的访问顺序和每个节点的名字
flowchart TB
    N1["① ''（空字符串）<br/>Net"]
    N2["② 'embed'<br/>Linear"]
    N3["③ 'blocks'<br/>ModuleList"]
    N4["④ 'blocks.0'<br/>Block"]
    N5["⑤ 'blocks.0.fc'<br/>Linear"]
    N6["⑥ 'blocks.0.bn'<br/>BatchNorm1d"]
    N7["⑦ 'blocks.1'<br/>Block"]
    N8["⑧ 'blocks.1.fc'<br/>Linear"]
    N9["⑨ 'blocks.1.bn'<br/>BatchNorm1d"]
    N10["⑩ 'drop'<br/>Dropout"]
    N11["⑪ 'head'<br/>Linear"]
    N1 --> N2
    N1 --> N3
    N1 --> N10
    N1 --> N11
    N3 --> N4
    N3 --> N7
    N4 --> N5
    N4 --> N6
    N7 --> N8
    N7 --> N9
```

**说明**：

- **名字是路径**：从根到这个节点，一路上 `_modules` 的键用点号连起来。`'blocks.0.bn'` 就是 `Net._modules['blocks']._modules['0']._modules['bn']`。根的名字是空字符串。
- **顺序是赋值的顺序**：`_modules` 是字典，保持插入顺序。`embed` 排在 `blocks` 前面，因为 `__init__` 里先写的 `self.embed`。
- **`memo` 保证同一个对象只交出一次**。同一个 Module 实例挂在树上的两个位置时，只有第一个位置会出现。

### 2. `parameters()`：每个节点的 `_parameters` 加上路径前缀

`named_parameters` 调用 `_named_members`，对 `named_modules` 交出的每个节点，取它自己的 `_parameters`，把节点的名字加在前面（源码：[`Module._named_members`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/module.py#L2655)）：

```python title='Module._named_members 的核心'
memo = set()
for module_prefix, module in self.named_modules(prefix=prefix):
    # 对 named_parameters 来说，get_members_fn(module) 是 module._parameters.items()
    for k, v in get_members_fn(module):
        if v is None or v in memo:
            continue
        memo.add(v)
        yield module_prefix + ("." if module_prefix else "") + k, v
```

```python title='Net 的全部参数'
for name, p in net.named_parameters():
    print(name, tuple(p.shape))
print(sum(p.numel() for p in net.parameters()))
```

```text title='输出'
embed.weight (8, 4)
embed.bias (8,)
blocks.0.fc.weight (8, 8)
blocks.0.fc.bias (8,)
blocks.0.bn.weight (8,)
blocks.0.bn.bias (8,)
blocks.1.fc.weight (8, 8)
blocks.1.fc.bias (8,)
blocks.1.bn.weight (8,)
blocks.1.bn.bias (8,)
head.weight (3, 8)
head.bias (3,)
243
```

**说明**：

- `parameters()` 就是 `named_parameters()` 去掉名字。`torch.optim.AdamW(net.parameters())` 拿到的是这 12 个 Parameter 对象的引用。
- `named_buffers()` 是同一段代码，只是取每个节点的 `_buffers`。`Net` 有 6 个 Buffer，都在两个 `BatchNorm1d` 上。
- **同一个 Parameter 只交出一次**。这对共享权重很重要：把同一个 `Linear` 放在 `Sequential` 的第 0 和第 2 个位置，`parameters()` 只有 2 个 Tensor、20 个数，优化器不会把同一个参数更新两遍。GPT-2 的 `lm_head.weight` 与 `wte.weight` 共享（weight tying）也是靠这一点才只算一份。
- **`state_dict()` 不去重**。它对每个节点直接写自己的表，没有 `memo`，共享的权重会以两个名字各出现一次，两项指向同一块存储：

  ```python title='共享权重：参数一个，键两个'
  tied = nn.ModuleDict({"a": nn.Linear(4, 4, bias=False), "b": nn.Linear(4, 4, bias=False)})
  tied["b"].weight = tied["a"].weight
  print([n for n, _ in tied.named_parameters()])
  print(list(tied.state_dict().keys()))
  ```

  ```text title='输出'
  ['a.weight']
  ['a.weight', 'b.weight']
  ```

### 3. `.to()`、`.half()`、`.double()`：`_apply` 对两张表的不同做法

`.to(device)`、`.cuda()`、`.half()`、`.double()` 都是把一个「Tensor → Tensor」的函数 `fn` 交给 `_apply`。`_apply` 先对子模块递归，再处理自己的两张表（源码：[`Module._apply`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/module.py#L930)）：

```python title='Module._apply 的骨架（默认配置下走到的分支）'
def _apply(self, fn):
    for module in self.children():
        module._apply(fn)

    for key, param in self._parameters.items():
        with torch.no_grad():
            param_applied = fn(param)
        param.data = param_applied                 # Parameter 对象不换，换它里面的数据
        if param.grad is not None:
            param.grad.data = fn(param.grad)       # .grad 一起转

    for key, buf in self._buffers.items():
        self._buffers[key] = fn(buf)               # 表里这一项换成新 Tensor
    return self
```

#### 3.1 Parameter 换数据，Buffer 换表项

![net.double() 前后的 Parameter 与 Buffer](/img/in-post/pytorch-module-apply-before-after.svg)

```python title='验证：Parameter 对象没换，Buffer 换了'
w = net.embed.weight
rm = net.blocks[0].bn.running_mean
opt = torch.optim.SGD(net.parameters(), lr=0.1)
net.double()
print(net.embed.weight is w, net.blocks[0].bn.running_mean is rm, rm.dtype)
print(opt.param_groups[0]['params'][0] is net.embed.weight)
```

```text title='输出'
True False torch.float32
True
```

**说明**：

- **Parameter 的对象身份保持不变**，所以迁移之前建好的优化器仍然指向正确的参数。
- **Buffer 是换掉表项**。迁移之前把 `running_mean` 存进别的变量，迁移之后那个变量指向的是旧 Tensor。要用 Buffer 时每次从模块上取。
- `fn` 改的是 dtype 或 device，不改形状和数值含义。`net.half()` 之后 243 个参数占的字节数减半，名字和结构都不变。

> [!NOTE] 让 Parameter 也换成新对象
> 「Parameter 对象不换」是默认行为。`torch.__future__.set_overwrite_module_params_on_conversion(True)` 之后，`_apply` 会新建 Parameter 放回表里，先建的优化器手里就是旧对象了。习惯上先 `model.to(device)` 再构造优化器，两种配置下都不会出问题。

#### 3.2 改 dtype 时只动浮点 Tensor

`.half()`、`.to(torch.float16)` 交给 `_apply` 的函数里有一个判断：只有浮点或复数 Tensor 才转 dtype，整数 Tensor 只跟着换设备（源码：[`Module.to` 里的 `convert`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/module.py#L1366-L1379)）。`BatchNorm1d` 的计数器 `num_batches_tracked` 是 int64，`net.half()` 之后仍是 int64：

```python title='half() 不改整数 Buffer'
bn = Net().half().blocks[0].bn
print(bn.running_mean.dtype, bn.num_batches_tracked.dtype)
```

```text title='输出'
torch.float16 torch.int64
```

#### 3.3 哪些 Tensor 它碰不到

`_apply` 只处理两张表，下面两种都不在表里：

| Tensor | `.to()` 之后 | 改法 |
|---|---|---|
| 普通属性，如第二章里的 `self.scale` | 留在原来的设备和 dtype 上 | 改成 Parameter 或 Buffer |
| `forward` 里临时创建的，如 `torch.zeros(n)` | 默认建在 CPU 上、dtype 是 float32，模型在 GPU 上时和输入运算会报设备不一致 | 写成 `torch.zeros(n, device=x.device, dtype=x.dtype)`，跟着输入走 |

Table: _apply 碰不到的两种 Tensor

### 4. `train()` 与 `eval()`：递归改一个布尔值

```python title='Module.train 和 Module.eval'
def train(self, mode=True):
    self.training = mode
    for module in self.children():
        module.train(mode)
    return self

def eval(self):
    return self.train(False)
```

（源码：[`Module.train`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/module.py#L2899)）

它做的事只有一件：把树上每个节点的 `training` 改成同一个值。真正改变行为的是读这个值的模块：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：net.eval() 的作用范围：11 个节点的 training 都被改写，只有 Dropout 和 BatchNorm1d 在 forward 里读它
flowchart TB
    E["net.eval()，即 net.train(False)"]
    W["<b>沿 _modules 递归</b><br/>11 个 Module 实例的 training 都改成 False"]
    L["<b>Net、ModuleList、Block、Linear</b><br/>forward 里不读 training，行为不变"]
    D["<b>Dropout</b><br/>forward 里读 self.training"]
    B["<b>BatchNorm1d</b><br/>forward 里读 self.training"]

    E --> W
    W --> L
    W --> D
    W --> B

    classDef same fill:#eeeeee,stroke:#757575;
    classDef diff fill:#e3f2fd,stroke:#1565c0;
    class L same;
    class D,B diff;
```

`Net` 里读它的两个模块，各自在两种状态下做什么：

| 模块 | 读 `self.training` 的地方 | `training=True` | `training=False` |
|---|---|---|---|
| `Dropout` | [`F.dropout(input, self.p, self.training, self.inplace)`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/dropout.py#L73) | 每个元素以概率 p 置 0，其余除以 1 − p | 原样返回 |
| `BatchNorm1d` | [`_BatchNorm.forward`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/batchnorm.py#L176) | 用这个 batch 的均值方差归一化<br/>更新 `running_mean`、`running_var`<br/>`num_batches_tracked` 加 1 | 用 `running_mean`、`running_var` 归一化<br/>三个 Buffer 都不变 |

Table: Net 里读 training 标志的两个模块

```python title='Dropout 在两种状态下'
d = nn.Dropout(0.5)
x = torch.ones(8)
print(d(x))
d.eval()
print(d(x))
```

```text title='输出'
tensor([0., 2., 2., 0., 0., 2., 0., 0.])
tensor([1., 1., 1., 1., 1., 1., 1., 1.])
```

`BatchNorm1d` 在两种状态下的公式相同，用的均值和方差不同：

$$
\text{输出} = \frac{x - \text{均值}}{\sqrt{\text{方差} + \epsilon}}
$$

训练状态用这个 batch 自己的均值和方差，同时把它们按 0.1 的比例并进 Buffer，供评估状态使用。0.1 是默认的 `momentum`：

$$
\text{running} \leftarrow 0.9 \times \text{running} + 0.1 \times \text{batch 的值}
$$

代入一个特征、4 个样本 1、2、3、6（$$\epsilon = 10^{-5}$$，对下面的三位小数没有影响）：

![同一个输入 1、2、3、6 经过 BatchNorm1d(1)：训练状态用 batch 的均值 3、方差 3.5，输出 −1.069 到 1.604，并更新 Buffer；评估状态用 Buffer 里的 0.3 和 1.367，输出 0.599 到 4.876](/img/in-post/pytorch-nn-module-registration-traversal-and-call-batchnorm-values.svg)

**说明**：

- **batch 的均值和方差**：均值是 `(1 + 2 + 3 + 6) / 4 = 3`；离均值的平方和是 `4 + 1 + 0 + 9 = 14`，归一化用的方差是 `14 / 4 = 3.5`。
- **橙色的第一个样本**：训练状态下是 `(1 - 3) / √3.5 = -1.069`，评估状态下是 `(1 - 0.3) / √1.367 = 0.599`。同一个输入，输出差得很远，因为只训练了一步，Buffer 离真实的统计量还远；训练很多步之后，两者会接近。
- **写进 Buffer 的方差除以 3，不是 4**：`14 / 3 = 4.667`。这是样本方差，用一个 batch 估计整体的方差时用它。

```python title='BatchNorm1d 在两种状态下'
bn = nn.BatchNorm1d(1)
x = torch.tensor([[1.], [2.], [3.], [6.]])
print(bn(x).flatten())
print(bn.running_mean, bn.running_var)
bn.eval()
print(bn(x).flatten())
```

```text title='输出'
tensor([-1.0690, -0.5345,  0.0000,  1.6036], grad_fn=<ViewBackward0>)
tensor([0.3000]) tensor([1.3667])
tensor([0.5988, 1.4542, 2.3096, 4.8758], grad_fn=<ViewBackward0>)
```

对整个 `Net`，同一个输入连续算两次：

```python title='train 与 eval 下各算两次'
net = Net()                   # 上一节把 net 转成了 float64，这里新建一个
x = torch.randn(16, 4)
bn = net.blocks[0].bn
net.train(); a = net(x); b = net(x)
print(torch.equal(a, b), bn.num_batches_tracked.item())
net.eval(); a = net(x); b = net(x)
print(torch.equal(a, b), bn.num_batches_tracked.item(), a.requires_grad)
```

```text title='输出'
False 2
True 2 True
```

**说明**：

- 训练状态下两次结果不同（Dropout 每次随机丢弃），BatchNorm 记下「看过 2 个 batch」。
- 评估状态下两次结果相同，Buffer 不再变。
- 最后一个 `True`：`eval()` 之后输出的 `requires_grad` 仍是 `True`。`eval()` 只改 `training` 标志，不关梯度记录，Autograd 照样建计算图。

`train()` / `eval()` 管模块的行为，`torch.no_grad()` / `torch.inference_mode()` 管 Autograd 记不记录，两者互不影响，一共六种组合。下表的行决定模块行为，列决定建不建图：

| | 梯度开启（默认） | `torch.no_grad()` | `torch.inference_mode()` |
|---|---|---|---|
| `model.train()` | Dropout 随机丢弃，BN 用 batch 统计并更新 Buffer<br/>建图<br/>用途：正常的训练一步 | 模块行为同左<br/>不建图<br/>用途：训练中临时的无梯度计算，如 EMA 权重更新 | 模块行为同左<br/>不建图，输出不能再进入 Autograd<br/>少见 |
| `model.eval()` | Dropout 关闭，BN 用 Buffer 且不更新<br/>建图<br/>用途：要对输入求梯度时，如对抗样本、显著性图 | 模块行为同左<br/>不建图<br/>用途：验证，输出之后还可能参与求导时 | 模块行为同左<br/>不建图，还跳过版本计数与 view 追踪<br/>用途：纯推理和验证的默认选择 |

Table: train / eval 与梯度模式的六种组合

验证和推理要两件事都做：`model.eval()` 加 `torch.inference_mode()`。只做后一件，Dropout 还在随机丢弃；只做前一件，结果是对的，但白白建了一张计算图。

## 五、`state_dict`：把树拍平成一个字典

### 1. 怎样拍平

#### 1.1 键是一层层拼出来的

`state_dict()` 也是一次遍历。每个节点把自己的 `_parameters` 和 `_buffers` 写进同一个字典，键是「节点的路径 + 表里的名字」（源码：[`Module._save_to_state_dict`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/module.py#L2153)）：

```python title='Module._save_to_state_dict 的核心'
for name, param in self._parameters.items():
    if param is not None:
        destination[prefix + name] = param.detach()
for name, buf in self._buffers.items():
    if buf is not None and name not in self._non_persistent_buffers_set:
        destination[prefix + name] = buf.detach()
```

`state_dict()` 对每个子模块递归调用自己，调用时把「到这个子模块为止的路径」作为 `prefix` 传下去（源码：[`Module.state_dict`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/module.py#L2204)）。以第一个 `Block` 里 BatchNorm 的 `running_mean` 为例，它的键是这样一层层拼出来的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：state_dict 键的由来：每递归一层，prefix 后面接上这一层在 _modules 里的键和一个点
flowchart TB
    N0["<b>net.state_dict()</b><br/>prefix 是空字符串"]
    N1["<b>ModuleList（blocks）.state_dict()</b><br/>prefix 是 'blocks.'"]
    N2["<b>Block（0）.state_dict()</b><br/>prefix 是 'blocks.0.'"]
    N3["<b>BatchNorm1d（bn）.state_dict()</b><br/>prefix 是 'blocks.0.bn.'"]
    K["<b>写进字典的一项</b><br/>• 键：'blocks.0.bn.' 加上 _buffers 里的名字 'running_mean'<br/>• 值：running_mean.detach()"]

    N0 -- "_modules#91;'blocks'#93;" --> N1
    N1 -- "_modules#91;'0'#93;" --> N2
    N2 -- "_modules#91;'bn'#93;" --> N3
    N3 -- "_save_to_state_dict" --> K

    classDef out fill:#e8f5e9,stroke:#2e7d32;
    class K out;
```

所有节点写的是同一个字典，所以结果是扁平的：

```python title='Net 的 state_dict'
sd = net.state_dict()
print(type(sd).__name__, len(sd))
for key in sd:
    print(key)
```

```text title='输出'
OrderedDict 18
embed.weight
embed.bias
blocks.0.fc.weight
blocks.0.fc.bias
blocks.0.bn.weight
blocks.0.bn.bias
blocks.0.bn.running_mean
blocks.0.bn.running_var
blocks.0.bn.num_batches_tracked
blocks.1.fc.weight
blocks.1.fc.bias
blocks.1.bn.weight
blocks.1.bn.bias
blocks.1.bn.running_mean
blocks.1.bn.running_var
blocks.1.bn.num_batches_tracked
head.weight
head.bias
```

**说明**：

- 18 项 = 12 个 Parameter + 6 个 Buffer。对照第二章的内存图，每一项都能找到它在哪个实例的哪张表里。
- `Dropout`、`ModuleList`、`Block`、`Net` 自己没有 Tensor，不产生任何键。它们只在别人的键里以路径的形式出现。
- `n_blocks` 这类普通属性不在里面，`training` 也不在。
- 键的顺序是遍历的顺序，每个节点先 Parameter 后 Buffer。
- 键是由属性名拼出来的，所以**改属性名就是改 checkpoint 的格式**。把 `self.head` 改名为 `self.classifier`，旧文件里的 `head.weight` 就对不上了。

#### 1.2 包一层，键就多一段前缀

`DistributedDataParallel(net)` 和 `torch.compile(net)` 都返回一个新的 Module，把原来的模型登记成自己的子模块。按 1.1 的规则，`state_dict()` 从外层开始递归，每个键前面就多出这个子模块的名字：

| 对谁调 `state_dict()` | 原模型登记成的子模块名 | `embed.weight` 的键变成 |
|---|---|---|
| `net` | 没有外层 | `embed.weight` |
| `DistributedDataParallel(net)` | `module`（[源码](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/parallel/distributed.py#L967)） | `module.embed.weight` |
| `torch.compile(net)` | `_orig_mod`（[源码](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/_dynamo/eval_frame.py#L613)） | `_orig_mod.embed.weight` |

Table: 模型被包一层之后 state_dict 的键

不启动分布式环境，自己写一个这样的外层也能看到：

```python title='外层把原模型登记成 module，所有键都多一段前缀'
class Wrapper(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

wrapped = Wrapper(net)
print(list(wrapped.state_dict())[:2])
print(list(wrapped.module.state_dict())[:2])
r = net.load_state_dict(wrapped.state_dict(), strict=False)
print(len(r.missing_keys), len(r.unexpected_keys))
```

```text title='输出'
['module.embed.weight', 'module.embed.bias']
['embed.weight', 'embed.bias']
16 18
```

最后一行：把带前缀的字典加载回没有外层的 `net`，一个键都对不上，什么都没有加载进去。所以保存时取里面那个模型的字典：DDP 用 `ddp.module.state_dict()`，编译后的模型用 `net.state_dict()`，`net` 就是传给 `torch.compile` 的那个对象，两者共用参数。存下来的文件与外面包没包一层无关。

### 2. 返回的是引用，不是拷贝

`destination[prefix + name] = param.detach()` 里的 `detach()` 新建了一个 Tensor 对象，但它和原来的参数共用同一块存储（[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)讲过 Tensor 对象与 Storage 的关系）：

```python title='state_dict 里的 Tensor 与参数共用存储'
sd = net.state_dict()
w = sd['embed.weight']
print(w is net.embed.weight, w.data_ptr() == net.embed.weight.data_ptr(), w.requires_grad)
before = sd['head.bias'][0].item()
with torch.no_grad():
    net.head.bias += 1
print(sd['head.bias'][0].item() - before)
```

```text title='输出'
False True False
0.9999999701976776
```

参数原地加 1，之前取出的 `sd` 跟着变了：

![state_dict 里的 Tensor 与参数共用的存储](/img/in-post/pytorch-module-state-dict-shared-storage.svg)

**说明**：

- `net.head.bias` 和 `sd['head.bias']` 是两个对象，各有各的 `requires_grad`，但指向同一块存储 A。
- `optimizer.step()` 和上面的 `net.head.bias += 1` 都是原地改写存储 A，两个对象读到的都是新值。
- `clone()` 把 3 个数复制到存储 B，之后的训练只改存储 A。

所以：

- 「记下目前最好的一版权重，训完再恢复」要拷贝：`{k: v.clone() for k, v in sd.items()}`。
- 把 `state_dict()` 交给后台线程异步保存，也要先拷贝，否则写盘期间训练还在改它。
- `torch.save(model.state_dict(), path)` 是同步的，调用返回时已经写完，直接传没问题。

### 3. `load_state_dict`：按键对齐，按形状检查

加载是反过来的过程：先用代码构造出一个结构相同的模型，再把字典里的值按键放进它的参数和 Buffer。

#### 3.1 键对不上：`missing_keys` 与 `unexpected_keys`

`strict=True`（默认）要求键完全一致。用 `Net` 的字典加载到层数不同的模型上：

```python title='键不一致时'
from pprint import pprint

sd = Net(n_blocks=2).state_dict()
r = Net(n_blocks=1).load_state_dict(sd, strict=False)
pprint(r.unexpected_keys, width=80, compact=True)
r = Net(n_blocks=3).load_state_dict(sd, strict=False)
pprint(r.missing_keys, width=80, compact=True)
Net(n_blocks=3).load_state_dict(sd)
```

```text title='输出'
['blocks.1.fc.weight', 'blocks.1.fc.bias', 'blocks.1.bn.weight',
 'blocks.1.bn.bias', 'blocks.1.bn.running_mean', 'blocks.1.bn.running_var',
 'blocks.1.bn.num_batches_tracked']
['blocks.2.fc.weight', 'blocks.2.fc.bias', 'blocks.2.bn.weight',
 'blocks.2.bn.bias', 'blocks.2.bn.running_mean', 'blocks.2.bn.running_var']
RuntimeError: Error(s) in loading state_dict for Net:
	Missing key(s) in state_dict: "blocks.2.fc.weight", "blocks.2.fc.bias", ...
```

**说明**：

- **`unexpected_keys`**：字典里有、模型里没有的键。这些值被丢掉。
- **`missing_keys`**：模型里有、字典里没有的键。这些参数保持构造时的随机初始值。
- `strict=False` 时两种情况都不报错，只在返回值里列出来。「加载了 checkpoint，效果却像没训练过」多半是这样来的：键名多了一层 [1.2 说的](#12-包一层键就多一段前缀) `module.` 前缀，所有键都成了 missing，模型其实还是随机初始化的。
- `strict=False` 只该用在有意只加载一部分的时候，比如换了分类头。用的时候要看返回值。

> [!NOTE] missing 里为什么少了一项
> `blocks.2.bn` 有三个 Buffer，上面只列出两个，没有 `num_batches_tracked`。字典里没有 `blocks.2.bn` 的版本记录，`BatchNorm` 就按没有这一项的旧格式处理，加载前自己补上（源码：[`_NormBase._load_from_state_dict`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/batchnorm.py#L127-L138)）。1.2 里 18 个键只报了 16 个 missing，也是因为两个 BatchNorm 各补了一项。

#### 3.2 形状对不上：总是报错

键一致、形状不同时，`strict=False` 也不放过：

```text title='Net(width=16).load_state_dict(sd, strict=False) 的报错'
size mismatch for embed.weight: copying a param with shape torch.Size([8, 4]) from checkpoint, the shape in current model is torch.Size([16, 4]).
```

#### 3.3 值是拷进去的，Parameter 对象不换

键和形状都对上之后，默认做的是**把值拷进模型已有的 Tensor**，不是用字典里的 Tensor 把它们换掉。源码里是 `torch.no_grad()` 下的 `param.copy_(input_param)`（[`Module._load_from_state_dict`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/module.py#L2355)）：

```python title='加载之后 Parameter 还是原来那个对象'
src, dst = Net(), Net()
w = dst.embed.weight
opt = torch.optim.SGD(dst.parameters(), lr=0.1)
dst.load_state_dict(src.state_dict())
print(dst.embed.weight is w, opt.param_groups[0]['params'][0] is w)
print(torch.equal(w, src.embed.weight), w.data_ptr() == src.embed.weight.data_ptr())
```

```text title='输出'
True True
True False
```

**说明**：

- 第一行：加载之后 `dst.embed.weight` 还是原来的对象，加载之前建的优化器仍然指向它。
- 第二行：值与 `src` 的相同，但两边各有各的存储。加载之后继续训练 `dst`，不会改到 `src` 或那个字典。
- 值是拷进去的，所以**参数留在它原来的设备和 dtype 上**。模型在 GPU 上，字典是 `torch.load(..., map_location="cpu")` 读出来的，加载之后参数仍在 GPU 上。

> [!NOTE] torch.load 与 pickle
> `torch.load` 读文件用的是 pickle，反序列化时可以执行任意代码。PyTorch 2.6 起 `weights_only=True` 是默认值，只允许还原 Tensor、基本容器和明确列入白名单的类型。文件里只有 `state_dict` 时天然满足这个限制。

#### 3.4 先在 meta 设备上构造，再用 `assign=True` 换进去

拷贝的做法对大模型有两处浪费：构造模型时先花时间随机初始化一遍，马上又被覆盖；加载那一刻内存里有两份权重，模型一份、字典一份。70 亿参数按 bf16 存是 14 GB，两份就是 28 GB。

避免的办法是让构造出来的模型不带数据，再把字典里的 Tensor 直接用作参数：

1. **在 meta 设备上构造**。meta Tensor 只有 shape、dtype 这些元数据，没有数据（[《Tensor 与内存布局》](/pytorch-tensor-and-memory-layout.html)讲过）。构造得到完整的 Module 树，权重占 0 字节，也不做随机初始化。
2. **读出字典**，权重只有这一份。
3. **`load_state_dict(sd, assign=True)`**。不拷贝，把三张表里的 Parameter 和 Buffer 换成用字典里的 Tensor 建的。

![加载 embed.weight 的两种做法：默认做法有存储 A、B 两份各 128 字节，把 B 拷进 A；meta 上构造再 assign=True 时，表项换成新的 Parameter，与字典里的 Tensor 共用存储 B](/img/in-post/pytorch-nn-module-registration-traversal-and-call-meta-assign.svg)

```python title='meta 上构造，再 assign=True'
sd = Net().state_dict()          # 代替 torch.load(path)

with torch.device("meta"):
    big = Net()
print(big.embed.weight.device, tuple(big.embed.weight.shape))

old = big.embed.weight
big.load_state_dict(sd, assign=True)
print(big.embed.weight is old, big.embed.weight.device)
print(big.embed.weight.data_ptr() == sd['embed.weight'].data_ptr())
```

```text title='输出'
meta (8, 4)
False cpu
True
```

**说明**：

- **Parameter 对象换了**（第二行的 `False`），和 3.3 正好相反。优化器必须在加载之后再建，否则它手里是没有数据的旧对象。
- **设备和 dtype 跟着字典走**，因为用的就是字典里的 Tensor。
- **忘了写 `assign=True`**：往 meta Tensor 里拷贝什么也不会发生，PyTorch 只给一条警告，模型仍在 meta 上，前向时才报错。
- **字典里没有的 Tensor 仍在 meta 上**：`persistent=False` 的 Buffer 和普通属性不在 `state_dict` 里，加载之后要自己重新创建。

### 4. `state_dict` 不包含什么

`state_dict` 只有名字和 Tensor。下面这些都不在里面：

- 类的定义和 `forward` 的代码；
- 普通属性，包括超参数（`n_blocks`、`width`）；
- `training` 标志；
- 优化器、学习率调度器的状态；
- 训练进度和随机数状态。

所以拿到一个权重文件，还需要构造模型的代码和超参数才能用。后三项是恢复训练时要另外保存的，[《训练系统（下）》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html)讲。

> [!NOTE] Java 经验参照：state_dict 与序列化
> Java 的 `ObjectOutputStream` 序列化的是整张对象图：类名和字段结构写进流里，反序列化时按类名找到类、直接重建对象。`state_dict` 只是「名字 → Tensor」的字典，不带任何类信息，更接近把对象的状态导出成一个 `Map`：加载前必须先用代码构造出结构相同的 Module，再按 key 和 shape 逐项回填。好处是权重文件与模型代码解耦，状态边界明确；代价是模型结构一变（属性改名、shape 变化），key 的兼容要自己显式处理。PyTorch 里与 Java 序列化对应的是 `torch.save(model)`——把整个 Module 对象 pickle 下来，加载时同样要求原来的类能按原路径导入，所以一般不这样保存。

## 六、调用：`net(x)` 到 `forward` 之间

### 1. `__call__` 做了什么

`net(x)` 调用的是 `Module.__call__`，它最终调到 `_call_impl`。实例上没有登记任何 hook 时，`_call_impl` 直接调 `self.forward` 并返回；有 hook 时，按下面的顺序执行（源码：[`Module._call_impl`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/module.py#L1792)）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：net(x) 到 forward 之间：_call_impl 在 forward 前后执行登记在这个实例上的 hook
flowchart TB
    C["net(x)，即 Module.__call__"]
    Q{"这个实例或全局<br/>登记过 hook 吗？"}
    F0["直接调 self.forward(x)，返回"]
    P["<b>① forward pre-hook</b><br/>• 参数：module、输入<br/>• 可以返回新的输入来替换"]
    F["<b>② self.forward(输入)</b>"]
    H["<b>③ forward hook</b><br/>• 参数：module、输入、输出<br/>• 可以返回新的输出来替换"]
    R["返回输出"]
    C --> Q
    Q -->|"没有"| F0
    Q -->|"有"| P --> F --> H --> R
    classDef q fill:#fff8e1,stroke:#f9a825;
    class Q q;
```

图里只画了前向时执行的 hook。用 `register_full_backward_hook` 登记的 backward hook 不在这条线上执行：`_call_impl` 在 ① 之后、② 之前包住输入，在 ③ 之后包住输出，为的是在计算图上记下这个模块的边界；hook 本身要等 `backward()` 反向经过这个模块时才执行。

子模块的调用是嵌套的：`Net.forward` 里写的 `block(x)` 又是一次 `Block.__call__`，`Block.forward` 里的 `self.fc(x)` 又是一次 `Linear.__call__`。每一层各自检查自己的 hook 表。

### 2. 一个例子：hook 的执行顺序

在第一个 `Block` 上登记一前一后两个 hook，在它里面的 `Linear` 上登记一个：

```python title='登记三个 hook，看执行顺序'
log = []
blk = net.blocks[0]


def pre_hook(module, args):
    log.append(("pre ", type(module).__name__, tuple(args[0].shape)))


def post_hook(module, args, output):
    log.append(("post", type(module).__name__, tuple(output.shape)))


h1 = blk.register_forward_pre_hook(pre_hook)
h2 = blk.register_forward_hook(post_hook)
h3 = blk.fc.register_forward_hook(post_hook)

net(x)
print(log)

log.clear()
blk.forward(net.embed(x))
print(log)
```

```text title='输出'
[('pre ', 'Block', (16, 8)), ('post', 'Linear', (16, 8)), ('post', 'Block', (16, 8))]
[('post', 'Linear', (16, 8))]
```

**说明**：

- 第一行是 `net(x)` 的记录：先是 `Block` 的 pre-hook，然后 `Block.forward` 执行到 `self.fc(x)` 时触发 `Linear` 的 hook，`Block.forward` 返回后才是 `Block` 自己的 forward hook。
- 第二行是直接调 `blk.forward(...)` 的记录：`Block` 上的两个 hook 都没有执行。`forward` 只是一个普通方法，hook 是 `__call__` 里的逻辑。里面的 `self.fc(x)` 仍然走 `__call__`，所以 `Linear` 的 hook 还在。
- 所以调用模型一律写 `model(x)`，不写 `model.forward(x)`。

{% include anim.html name="pytorch-nn-module-registration-traversal-and-call-hook-stack-steps" title="net(x) 里嵌套的模块调用与 hook 日志逐条追加的逐步演示，以及直接调 blk.forward 的对照" %}

hook 登记在实例的 hook 表里（第二章 `__dict__` 里那十一张表），`register_*` 返回一个句柄，用完要移除：

```python title='移除 hook'
print(len(blk._forward_pre_hooks), len(blk._forward_hooks))
h1.remove(); h2.remove(); h3.remove()
print(len(blk._forward_pre_hooks), len(blk._forward_hooks))
```

```text title='输出'
1 1
0 0
```

### 3. hook 用来做什么，代价是什么

用途：

- 不改模型代码，取出某一层的输出：特征提取、可视化激活、统计各层输出的形状和数值范围；
- 调试：确认某个模块有没有被执行、按什么顺序执行；
- 替换某一层的输入或输出：做消融实验，或在特定层上加扰动。

代价：

- 每次调用多一次 Python 函数调用。登记在每一层上的 hook，一次前向就是几十到几百次回调。
- hook 里把输出存进列表，就多了一个对这个 Tensor 的引用。它如果挂在计算图上，整张图和图里的中间结果都不会释放，显存越积越多。存之前先 `detach()`，不需要留在 GPU 上的再 `.cpu()`。
- 忘了 `remove()` 的 hook 会一直留在表里，每次前向都执行。
- 和 `torch.compile` 一起用时：编译前装好、之后不再改的 forward hook 会被一起追踪，不会因此中断编译出的图；backward hook 和装在常用层（如卷积）上的 hook 目前会造成中断（graph break）。编译之后再加或删 hook，默认不会被发现，执行的仍是编译时的版本；要让它重新编译，得设 `torch._dynamo.config.skip_nnmodule_hook_guards = False`，每次调用多一次检查（[官方说明](https://github.com/pytorch/pytorch/blob/v2.16.0/docs/source/user_guide/torch_compiler/torch.compiler_nn_module.md)）。[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)讲 graph break。

## 七、本文小结

- 每个 Module 实例的 `__dict__` 里有三张表：`_modules` 放子模块，`_parameters` 放 Parameter，`_buffers` 放 Buffer。它们由 `Module.__init__` 建立，所以子类的 `__init__` 要先调 `super().__init__()`。
- **登记**发生在属性赋值时：`__setattr__` 按值的运行时类型把它放进三张表之一，都不是才写进 `__dict__`。**取值**时普通查找找不到，`__getattr__` 再去三张表里找。
- 包在 list / dict 里的 Module 和普通 Tensor 不会被登记，前向照常能跑，但 `parameters()`、`.to()`、`state_dict()` 都看不到它们。要用 `ModuleList` / `ModuleDict`、`nn.Parameter`、`register_buffer`。
- **遍历**是同一个递归：沿 `_modules` 先序走遍整棵树。名字是路径上各级键用点号连起来；`parameters()` 收集每个节点的 `_parameters` 并去重；`_apply` 给 Parameter 换数据、给 Buffer 换表项；`train()` 把每个节点的 `training` 改成同一个值。
- `eval()` 只改 `training` 标志，读它的是 Dropout、BatchNorm 这样的模块；关梯度记录是 `no_grad` / `inference_mode` 的事。验证和推理两件都要做。
- **`state_dict`** 是遍历时把 Parameter 和要保存的 Buffer 按「路径 + 名字」写进一个字典。它返回的是引用；它没有类定义、普通属性和训练状态。`load_state_dict` 按键对齐，`strict=False` 时要看返回的 `missing_keys` 和 `unexpected_keys`。模型外面包一层（DDP、`torch.compile`），键就多一段前缀，保存时取里面的模型。
- **加载**默认把值拷进原有的 Parameter，对象不换；`assign=True` 换成字典里的 Tensor，配合 meta 设备上的构造，权重在内存里只有一份，优化器要在加载之后建。
- **调用** `net(x)` 经过 `__call__`，在 `forward` 前后执行登记在这个实例上的 hook；直接调 `forward` 会跳过它们。

| 路径 | 内容 |
|---|---|
| [`torch/nn/modules/module.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/module.py) | `Module`：`__init__`、`__setattr__`、`__getattr__`、`register_buffer`、`named_modules`、`_named_members`、`_apply`、`train`、`state_dict`、`load_state_dict`、`_call_impl` |
| [`torch/nn/parameter.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/parameter.py) | `Parameter`、`Buffer` |
| [`torch/nn/modules/container.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/container.py) | `Sequential`、`ModuleList`、`ModuleDict` |
| [`torch/nn/modules/dropout.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/dropout.py)<br/>[`torch/nn/modules/batchnorm.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/batchnorm.py) | 读 `self.training` 的两个模块 |
| [`torch/utils/hooks.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/hooks.py) | `RemovableHandle`：`register_*_hook` 返回的句柄 |
| [`torch/serialization.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/serialization.py) | `torch.save` / `torch.load`、`weights_only` 的受限 unpickler |

Table: 本篇涉及的源码位置

## 八、自测

1. `self.layers = [nn.Linear(4, 4) for _ in range(3)]` 之后，`len(list(model.parameters()))` 是多少？前向能不能跑？

   <details markdown="1"><summary>答案</summary>

   0（假设模型没有别的参数）。值是 list，`__setattr__` 的三个判断都不满足，`layers` 成为普通属性，三个 `Linear` 不在 `_modules` 里。前向能跑，因为 `forward` 里用 `self.layers` 只是普通的属性读取。见[第三章第 3 节](#3-漏登记两种常见写法和症状)。
   </details>

2. `Net` 实例的 `_parameters` 里有几项？`net.parameters()` 交出几个 Tensor？为什么不一样？

   <details markdown="1"><summary>答案</summary>

   0 项和 12 个。`Net` 自己没有直接赋过 Parameter，参数都在 `Linear` 和 `BatchNorm1d` 实例的 `_parameters` 里；`parameters()` 沿 `_modules` 遍历整棵树，把每个节点的 `_parameters` 都收集起来。见[第二章第 2 节](#2-net-实例的内存图)、[第四章第 2 节](#2-parameters每个节点的-_parameters-加上路径前缀)。
   </details>

3. `'embed' in vars(net)` 是 `False`，`net.embed` 为什么能取到？

   <details markdown="1"><summary>答案</summary>

   普通查找失败后 Python 调用 `__getattr__`，`nn.Module` 的实现依次查 `_parameters`、`_buffers`、`_modules`，在 `_modules` 里找到。见[第三章第 2 节](#2-取值时__getattr__-去哪里找)。
   </details>

4. `register_buffer("mask", t, persistent=False)` 的 `mask`：`model.to("cuda")` 会不会搬它？`state_dict()` 里有没有它？

   <details markdown="1"><summary>答案</summary>

   会搬，没有。它在 `_buffers` 里，`_apply` 处理全部 Buffer；它的名字同时记在 `_non_persistent_buffers_set` 里，`_save_to_state_dict` 跳过这个集合里的名字。见[第二章第 3 节](#3-parameterbuffer-与普通属性)。
   </details>

5. 先 `opt = SGD(net.parameters())` 再 `net.double()`，默认配置下 `opt` 还能更新到 `net` 的参数吗？

   <details markdown="1"><summary>答案</summary>

   能。`_apply` 默认只给 `param.data` 换数据，Parameter 对象不换，优化器手里的引用还是同一个对象。打开 `torch.__future__.set_overwrite_module_params_on_conversion(True)` 后会换成新对象，那时就不能了，所以习惯上先迁移再建优化器。见[第四章第 3 节](#3-tohalfdouble_apply-对两张表的不同做法)。
   </details>

6. `model.eval()` 之后做前向，Autograd 还建不建计算图？

   <details markdown="1"><summary>答案</summary>

   建。`eval()` 只把每个节点的 `training` 改成 `False`，影响 Dropout、BatchNorm 的行为；是否建图由 `no_grad` / `inference_mode` 决定。例子里 `eval()` 之后输出的 `requires_grad` 仍是 `True`。见[第四章第 4 节](#4-train-与-eval递归改一个布尔值)。
   </details>

7. `best = model.state_dict()` 之后继续训练 100 步，再 `model.load_state_dict(best)`，模型回到 100 步之前了吗？

   <details markdown="1"><summary>答案</summary>

   没有。`state_dict()` 里的 Tensor 与参数共用存储，训练原地更新参数时 `best` 跟着变，加载的就是当前的值。要先 `{k: v.clone() for k, v in model.state_dict().items()}`。见[第五章第 2 节](#2-返回的是引用不是拷贝)。
   </details>

8. 在某一层上登记了 forward hook，然后调用 `model.forward(x)`。这个 hook 会执行吗？如果 hook 登记在模型的子模块上呢？

   <details markdown="1"><summary>答案</summary>

   登记在 `model` 自己上的不会执行：hook 是 `__call__` 里的逻辑，直接调 `forward` 跳过了它。登记在子模块上的会执行，因为 `forward` 里写的 `self.sub(x)` 仍然走子模块的 `__call__`。见[第六章第 2 节](#2-一个例子hook-的执行顺序)。
   </details>

9. 训练时保存的是 `ddp.state_dict()`，推理时用 `net.load_state_dict(sd)` 加载，会发生什么？怎样改？

   <details markdown="1"><summary>答案</summary>

   报错：所有键都带 `module.` 前缀，和 `net` 的键一个也对不上。加 `strict=False` 就不报错，但什么都没加载。保存时改用 `ddp.module.state_dict()`；已经存下的文件，把键开头的 `module.` 去掉再加载。见[第五章第 1.2 小节](#12-包一层键就多一段前缀)。
   </details>

10. 模型在 meta 上构造，先建优化器，再 `load_state_dict(sd, assign=True)`，训练有没有效果？

    <details markdown="1"><summary>答案</summary>

    没有。`assign=True` 换了 Parameter 对象，优化器手里还是 meta 上的旧对象，它们收不到梯度，`step()` 更新不到模型。要先加载再建优化器。见[第五章第 3.4 小节](#34-先在-meta-设备上构造再用-assigntrue-换进去)。
    </details>

[^q0]: `nn.Module` 重写了 `__setattr__`：赋值时值的类型是 `Module`，就把它记进这个实例的 `_modules` 表；是 `Parameter` 记进 `_parameters`；是 Buffer 记进 `_buffers`。`Linear` 自己的 `weight`、`bias` 以同样的方式记在 `Linear` 实例的 `_parameters` 里。`parameters()`、`.to()`、`train()`、`state_dict()` 都是从根出发沿 `_modules` 递归走遍整棵树，对每个节点的表做同一件事，所以登记过的对象都能被找到，没登记的（list 里的 Module、普通 Tensor）都找不到。`model(x)` 走 `__call__`，在 `forward` 前后执行登记在这个实例上的 hook；`model.forward(x)` 跳过它们。详见[第二章](#二实例里有什么三张登记表)、[第三章](#三登记与取值)、[第四章](#四遍历所有自动的事是同一个递归)、[第六章](#六调用netx-到-forward-之间)。
