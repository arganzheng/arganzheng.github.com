---
layout: post
series: deep-dive-into-pytorch
title: "PyTorch 深度实践（04）：nn.Module 与训练系统"
subtitle: "nn.Module and Training Systems in PyTorch"
tags: [PyTorch, AI, AI-Infra]
catalog: true
updated: 2026-11-17
---

[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)讨论了 Autograd：Tensor 运算如何形成动态计算图，`backward()` 如何沿图传播梯度，以及梯度状态和计算图生命周期之间有什么关系。

但一个真实的模型不会只是几个散落的 Tensor 运算。它通常包含：

- 多层嵌套的网络结构；
- 需要训练的参数；
- 不参与梯度更新但属于模型状态的 Buffer；
- 优化器和优化器状态；
- 训练、验证和推理三种不同阶段；
- 数据集、采样器和 DataLoader；
- CPU 到 GPU 的数据搬运；
- checkpoint、恢复训练和混合精度。

PyTorch 用 `nn.Module` 把这些对象组织起来，再通过 Optimizer、Dataset 和 DataLoader 将它们连接成训练系统：

1. Module 树
2. Parameter / Buffer / state_dict
3. forward
4. Loss
5. backward
6. Optimizer
7. Parameter 更新

本文要回答的不是“如何调用 `nn.Linear`”，而是：

> **PyTorch 如何把模型结构、参数状态、数据管线和训练循环组织成一个可以保存、迁移、复用和扩展的系统？[^q0]**

## 一、总览：从模型对象到训练系统

一次训练迭代里，batch 从数据管线出来，穿过 Module 树算出 loss，梯度写回 Parameter，Optimizer 再原地更新它们；模型和 Optimizer 的状态随时可以导出成 `state_dict`，合起来就是 checkpoint。下图把本文涉及的对象按「谁持有谁、数据往哪走」连在一起：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 540}}}%%
%% 图：一次训练迭代穿过的对象：数据管线、Module 树、Optimizer 与 checkpoint
flowchart TB
    DL["<b>Dataset / Sampler / DataLoader（第八、九章）</b><br/>• worker 进程取样本、collate 成 batch<br/>• pin_memory 后搬到 GPU"]
    subgraph MOD["nn.Module 树（第二章）"]
        REG["<b>三张登记表（第三、四章）</b><br/>• _modules：子 Module<br/>• _parameters：Parameter<br/>• _buffers：Buffer"]
        MODE["<b>training 标志（第六章）</b><br/>train() / eval() 递归切换"]
        REG ~~~ MODE
    end
    FWD["<b>model(inputs)（第十、十一、十二章）</b><br/>• Module 调用协议：hook 与 forward()<br/>• 可包在 autocast 里"]
    GRAD["<b>loss.backward()（第十章）</b><br/>梯度写进每个 Parameter 的 .grad"]
    OPT["<b>Optimizer（第七章）</b><br/>• param_groups：持有 Parameter 的引用<br/>• state：动量等逐参数统计量"]
    SD["<b>state_dict（第五章）</b><br/>属性路径 → Tensor 的有序字典"]
    CK["<b>checkpoint（第十三章）</b><br/>• 模型、Optimizer、scheduler、scaler 的 state_dict<br/>• 加训练进度"]

    DL -- "inputs、targets" --> FWD
    MOD -- "forward 读取 Parameter 与 Buffer" --> FWD
    FWD -- "loss" --> GRAD
    GRAD -- ".grad" --> OPT
    OPT -- "step()：原地更新 Parameter" --> MOD
    MOD -- "state_dict()：按登记表收集" --> SD
    SD --> CK
    OPT -- "optimizer.state_dict()" --> CK
```

- **nn.Module 树**：`__init__` 里把子 Module 赋给属性形成的对象树，构造模型时建成；`forward()` 每次调用时才决定数据怎么流过它。
- **三张登记表**：每个 Module 实例上的 `_modules`、`_parameters`、`_buffers` 三个字典，属性赋值时由 `__setattr__` 按值的类型填入；`parameters()`、`.to()`、`state_dict()`、`train()` 都靠遍历它们找到对象。
- **training 标志**：每个 Module 上的一个布尔属性，`train()` / `eval()` 递归改写它，Dropout、BatchNorm 据此切换行为；它不控制是否记录梯度。
- **DataLoader**：主进程按 Sampler 给出的索引把任务发给 worker 进程，worker 调 `Dataset.__getitem__` 和 `collate_fn` 得到 batch，经结果队列交回训练循环。
- **model(inputs)**：进入 Module 的调用协议，依次执行已注册的 hook 和 `forward()`；开着梯度记录时，Autograd 同时为这次前向建一张计算图。
- **.grad**：`loss.backward()` 的产物，存在每个 Parameter 上；Optimizer 不算梯度，只读它。
- **Optimizer**：构造时从 `model.parameters()` 拿到 Parameter 的引用放进 `param_groups`，第一次 `step()` 起在 `state` 里为每个参数保存动量等统计量。
- **state_dict**：调用 `state_dict()` 时按登记表现收集的字典，只含 Parameter 和持久化 Buffer，不含类定义和 `forward` 代码。
- **checkpoint**：训练脚本自己组装的字典，至少放模型和 Optimizer 的 `state_dict` 与训练进度，用 `torch.save` 写盘。

### 1. 本文的主线

本文沿着这条从 Module 树到参数更新的链路展开：先看一个模型对象里到底包含什么，`nn.Module` 靠什么机制发现子模块、Parameter 和 Buffer，`state_dict` 如何把模型状态变成可保存、可迁移的快照；再进入训练系统的其余部分——训练 / 评估 / 推理三种状态、Optimizer、Dataset / Sampler / DataLoader、CPU 到 GPU 的数据搬运；然后把这些部件拼成一个完整训练循环，并补上混合精度、Hook 和 checkpoint 三个工程上绕不开的话题。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 从模型对象到训练系统 | 一个模型包含什么、Module 树、forward、生命周期容器 |
| 三 | `nn.Module` 与模块注册 | `__setattr__` 的注册机制、ModuleList / ModuleDict / Sequential |
| 四 | Parameter、Buffer 与模型状态 | 三类属性的区别、为什么普通 Tensor 不会自动迁移 |
| 五 | `state_dict` | 保存什么、不是完整模型、保存与加载、可恢复 checkpoint |
| 六 | 训练、评估与推理状态 | `train()` / `eval()`、eval 不等于关闭梯度、完整评估函数 |
| 七 | Optimizer 与参数更新 | Optimizer 管理什么、梯度清零、参数组、冻结、state |
| 八 | Dataset、Sampler 与 DataLoader | 三者的职责、`collate_fn`、瓶颈与 `num_workers` |
| 九 | CPU-GPU 数据传输与训练流水线 | 设备兼容、模型迁移、pinned memory、理想流水线 |
| 十 | 完整训练循环 | 最小循环、完整程序、一次迭代的状态流、常见顺序错误 |
| 十一 | 混合精度训练入门 | autocast、GradScaler 及其边界 |
| 十二 | Hooks 与模型观测 | Hook 能做什么、成本与风险 |
| 十三 | Checkpoint 与可恢复训练 | 保存什么、何时保存、resume 不只是加载权重 |
| 十四 | 本文小结 |  |
| 十五 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、从模型对象到训练系统

### 1. 一个模型包含什么？

一个最小的训练模型可以写成：

```python title='最小训练模型：两层 MLP'
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.fc1(x)
        hidden = self.activation(hidden)
        return self.fc2(hidden)
```

模型的定义由两个部分组成：

1. `__init__`：
    定义有哪些子 Module、Parameter 和 Buffer
    形成模型的静态对象结构

2. `forward`：
    定义数据如何经过这些 Module
    形成一次执行中的计算关系

对应到上面的 `MLP`：

__init__ 定义的 Module 树：

- **MLP**
  - fc1: Linear
    - weight
    - bias
  - activation: ReLU
  - fc2: Linear
    - weight
    - bias

forward 定义的数据流是 `x → fc1 → activation → fc2 → output`。

因此，这个对象从训练系统的角度同时包含：

- **MLP**
  - Module 层级结构
  - Linear 的 Parameter
  - ReLU 的行为
  - forward 定义的数据流
  - state_dict
  - train / eval 状态
  - device / dtype 迁移能力
  - hook 和序列化协议

`nn.Module` 的价值不只是提供一个可以继承的基类，而是定义了一套模型对象协议。

**TIPS** 对于上面这个简单的 MLP，其实可以直接使用 `Sequential`：

```python title='用 nn.Sequential 改写同一个 MLP'
class SequentialMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
```

`Sequential` 内部已经固化了“按顺序调用每个子模块”的 `forward()` 逻辑，因此对于这种没有分支、旁路和多输入的模型，它非常合适。使用 `Sequential` 并不意味着没有计算关系，只是把这部分固定流程交给了容器类。两个版本在这个简单例子中的计算结果等价，区别在于 `forward()` 的控制权：

| 写法 | Module 结构 | forward 关系 | 适合场景 |
|---|---|---|---|
| `Sequential` | 通过容器注册子模块 | 容器内部固定为顺序调用 | 线性、固定流程 |
| 显式 `__init__` + `forward` | 在 `__init__` 中显式注册 | 在 `forward` 中自由编排 | 分支、残差、多输入、多输出 |

Table: Sequential 与自定义 Module 的适合场景


### 2. Module 树：`__init__` 定义的静态结构

模型通常是一个树状结构。对于上面的 `MLP`，`__init__` 执行完成后，Module 树是：

- **MLP**
  - fc1: Linear
    - weight
    - bias
  - activation: ReLU
  - fc2: Linear
    - weight
    - bias

可以查看这棵树：

```python title='print(model) 看 Module 树'
model = MLP(128, 256, 10)
print(model)
```

也可以查看命名模块和参数：

```python title='named_modules 与 named_parameters'
for name, module in model.named_modules():
    print(name, type(module).__name__)

for name, parameter in model.named_parameters():
    print(name, parameter.shape)
```

这里得到的 `fc1`、`activation`、`fc2` 是静态对象结构的一部分。它们会影响：

- 参数发现；
- `state_dict` 的 key；
- `.to(device)` 的递归迁移；
- `train()` 和 `eval()` 的递归传播；
- hook 的注册；
- 分布式包装；
- checkpoint 加载。

但 Module 树只说明“有哪些模块和状态”，还没有说明一次输入会按照什么顺序经过它们。这个关系由 `forward()` 定义。

### 3. `forward()` 定义动态数据流

`__init__()` 和 `forward()` 描述的是两个不同层次：

- **__init__()**
  - 定义可复用的模块、参数和 Buffer
  - 通常在模型构造时执行一次
- **forward()**
  - 定义输入、模块和 Tensor 运算之间的数据流
  - 每次调用都可能形成一条新的执行路径

对于当前的 `MLP`，`forward()` 定义的是：

1. x
2. fc1
3. activation
4. fc2
5. output

在 Eager Mode 下，forward 中的每个 Tensor 运算会立即执行；如果开启梯度记录，Autograd 还会为本次调用记录一张动态计算图。这里要区分两张图：

- **Module 树**
  - __init__ 中注册的模块、参数和 Buffer
  - 主要描述模型有哪些组件
- **Tensor / Autograd 计算图**
  - forward 本次执行产生的运算关系
  - 主要描述数据如何流过这些组件

`forward()` 不只是把层按顺序排列，也可以表达分支、跳跃连接和条件路径：

```python title='ResidualBlock：forward 里的旁路'
class ResidualBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x + residual
```

它的 Module 树只有两个 Linear，但 forward 的数据流包含一条旁路：

![ResidualBlock 的数据流：x 依次经过 fc1（Linear）、torch.relu、fc2（Linear），再与从 x 分出的 residual 相加得到 output](/img/in-post/pytorch-module-residual-dataflow.svg)

蓝框是登记在 Module 树里的两个 `nn.Linear`；`torch.relu` 和最后的 `+` 只是 forward 里直接调用的 Tensor 运算，Module 树里没有它们。

因此，更准确的说法是：

> `__init__()` 定义模型的静态组件结构，`forward()` 定义一次执行中的数据流；后者在开启 Autograd 时还会形成当前输入对应的动态计算图。

### 4. Module 是模型的生命周期容器

```mermaid
%% 图：nn.Module 是模型的生命周期容器：它持有的状态、它的行为、进出的通道
flowchart TB
    A[nn.Module]
    B[子 Module]
    C[Parameter]
    D[Buffer]
    E[Forward 行为]
    F[训练 / 评估状态]
    G[state_dict]
    H[设备与 dtype 迁移]

    subgraph STATE["它持有的状态"]
        direction TB
        B --> C --> D
    end
    subgraph BEH["它的行为"]
        direction TB
        E --> F
    end
    subgraph IO["进出的通道"]
        direction TB
        G --> H
    end
    A --> STATE
    A --> BEH
    A --> IO
    linkStyle 0,1,2,3 stroke-width:0px;
```

后续所有训练行为，都建立在 Module 能够找到并管理这些对象的前提上。

> [!NOTE] Java 经验参照：Module 不是 POJO
> Java 的 POJO 只是一组字段，谁来遍历、保存、迁移这些字段由外部框架决定；只有一个方法的接口则只约定行为、不带状态。`nn.Module` 两样都不是：它是一棵组合模式的树，节点既可以是叶子（一个 `Linear`）也可以是装着子节点的容器，基类自己带着参数与 Buffer 的登记、`train()` / `eval()` 切换、设备与 dtype 迁移、`state_dict` 导入导出、hook 这几套协议，并且都沿树递归。所以自定义层只要继承 `nn.Module`、把状态赋成属性，这些能力就都有了，不需要另写遍历代码。

## 三、`nn.Module` 与模块注册

### 1. 为什么需要注册？

第二章的 `MLP` 里写的 `self.fc1 = nn.Linear(...)`、`self.fc2 = nn.Linear(...)` **已经是注册**了——不是"没注册的写法"。`nn.Module` 重写了 Python 的属性赋值（下一节的 `__setattr__`），凡是把一个 `Parameter`、一个子 `Module` 赋给 `self.xxx`，它就悄悄把这个对象登记进自己的内部字典（`_parameters` / `_modules`）。你什么都不用多做，注册在赋值的那一刻就发生了。

那为什么还要有"注册"这个概念？因为训练系统里有一大堆事是**替你自动做**的，它们都靠这份登记簿：

| 你调用的 | 它其实在做什么 | 靠什么找到对象 |
|---|---|---|
| `optimizer = AdamW(model.parameters())` | 收集全部要训练的张量 | 递归遍历 `_modules`，收集每个的 `_parameters` |
| `model.to("cuda")` / `model.half()` | 把每个参数、Buffer 搬到 GPU / 转精度 | 同上 |
| `torch.save(model.state_dict())` | 把每个参数、Buffer 按"属性路径"存成字典 | 同上，路径就是登记时的名字 |
| `model.train()` / `model.eval()` | 递归切换每个子模块的模式 | `_modules` |
| `register_forward_hook` | 在每个子模块前后插钩子 | `_modules` |

Table: 训练系统替你自动做的五件事，都依赖注册

登记簿上没有的对象，这五件事全部对它视而不见。下面就是唯一一种常见的"漏登记"：把子模块放进一个**普通 Python list**——list 既不是 `Parameter` 也不是 `Module`，`__setattr__` 只会把它当普通属性存起来，里面的两个 `Linear` 于是从登记簿上消失：

```python title='BadMLP 与 GoodMLP：普通 list 让子模块漏登记'
class BadMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = [                       # 普通 list：__setattr__ 看到的是 list，不是 Module
            nn.Linear(10, 20),
            nn.Linear(20, 1),
        ]

    def forward(self, x):
        for layer in self.layers:             # forward 里照样能用——问题不在这里
            x = layer(x)
        return x


class GoodMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([         # ModuleList 自己是一个 Module，里面的 Linear 会被登记
            nn.Linear(10, 20),
            nn.Linear(20, 1),
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
```

两者的 `forward` 一模一样、都能算出结果，差别只在登记簿：

```python title='漏登记的后果：0 个参数、空 state_dict、to("cuda") 不搬动'
bad, good = BadMLP(), GoodMLP()
print(sum(p.numel() for p in bad.parameters()))    # 0     ← 优化器拿到 0 个参数
print(sum(p.numel() for p in good.parameters()))   # 241   ← 10×20+20 + 20×1+1
print(bad.state_dict().keys())                     # odict_keys([])：checkpoint 里什么都没有
bad.to("cuda"); print(bad.layers[0].weight.device) # cpu   ← 没搬动，前向时报 device mismatch
```

用 `BadMLP` 训练的症状很典型：代码不报错、loss 一直不降——因为 `AdamW(bad.parameters())` 拿到的是空列表，`optimizer.step()` 每步什么都没更新。

这就是注册机制的意义：

> **只有被 Module 登记过的对象，才能自动参与参数遍历、状态保存、设备迁移和训练生命周期管理。** 直接赋值 `Parameter` / `Module` 会自动登记；装在 list / dict / tuple 里的不会——要用 `ModuleList` / `ModuleDict`（第 3、4 节），它们自己是 Module，所以既能像容器一样用，又会把里面的东西登记上。

下面几节会用到 `Parameter`（可训练的张量）和 `Buffer`（随模型保存、但不训练的张量，比如 BatchNorm 的均值）两个词，第四章再给完整定义，这里知道它们是登记簿上除子模块之外的另两类条目即可。

### 2. `__setattr__()` 的作用

当执行：

```python title='给 Module 属性赋一个 nn.Linear'
self.layer = nn.Linear(10, 20)
```

Module 的属性设置逻辑会识别右侧对象是不是：

- Parameter；
- Module；
- 普通对象。

概念上可以简化为：

1. 赋值 self.name = value
2. value 是 Parameter？ → 注册到 _parameters
3. value 是 Module？    → 注册到 _modules
4. 否则                 → 作为普通属性保存

把 Buffer 也算进来，`__setattr__()` 的完整决策路径如下——绿色分支的对象会进入 Module 的内部字典，从而被框架“看见”；灰色分支的对象只是 Python 对象属性：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：__setattr__ 的决策路径：Parameter、Module、已登记的 Buffer 进入内部字典，其余只是普通属性
flowchart TB
    S["self.name = value"]
    Q1{"value 是 nn.Parameter？"}
    Q2{"value 是 nn.Module？"}
    Q3{"name 已在 _buffers 中？"}
    P["_parameters#91;name#93; = value<br/>可训练参数"]
    M["_modules#91;name#93; = value<br/>子模块"]
    B["_buffers#91;name#93; = value<br/>模型状态 Buffer"]
    D["__dict__#91;name#93; = value<br/>普通属性"]
    V["<b>框架可见</b><br/>• parameters()<br/>• state_dict()<br/>• .to()<br/>• train()"]
    I["<b>框架不可见</b><br/>• 不进 parameters()、state_dict()<br/>• .to(device) 不会迁移"]

    S --> Q1
    Q1 -->|"是"| P
    Q1 -->|"否"| Q2
    Q2 -->|"是"| M
    Q2 -->|"否"| Q3
    Q3 -->|"是"| B
    Q3 -->|"否"| D
    P --> V
    M --> V
    B --> V
    D --> I

    classDef visible fill:#e8f5e9,stroke:#2e7d32;
    classDef plain fill:#eeeeee,stroke:#757575;
    classDef q fill:#fff8e1,stroke:#f9a825;
    class P,M,B,V visible;
    class D,I plain;
    class Q1,Q2,Q3 q;
```

图里三个菱形都答"否"时走最下面的灰色分支：值只是存进 Python 对象的 `__dict__`，成为一个普通属性——`self.counter = 0`、`self.config = cfg`、以及上一节那个 `self.layers = [...]` 都在这里。它们照常可以在 `forward` 里读写，只是框架的五件自动化的事都不认识它们。

注意 Buffer 有两条登记路径：一是“名字已经被 `register_buffer()` 登记过”——之后 `self.scale = new_tensor` 会更新 Buffer 而不是变成普通属性；二是 value 的类型是 `torch.nn.Buffer`（2.5 起，`module.py` 里 `__setattr__` 有一个 `isinstance(value, Buffer)` 分支）——`self.scale = nn.Buffer(torch.ones(10))` 与 `register_buffer` 等价，写法上和 `Parameter` 对称。普通 `Tensor` 直接赋值仍然只是属性。

这也是为什么下面几种对象的行为不同：

```python title='三种赋值的不同去向：Parameter、Module、普通属性'
self.weight = nn.Parameter(torch.randn(10, 20))
self.layer = nn.Linear(10, 20)
self.counter = 0
```

分别属于：

- Parameter → 参数
- Module → 子模块
- int → 普通属性

> [!NOTE] Java 经验参照：字段赋值时的登记
> Java 里给字段赋值没有可拦截的入口，对象不知道自己被赋了什么；框架要发现「哪些字段归它管」，通常靠注解加反射（如 Spring 的 `@Autowired`、JPA 的 `@Column`），是声明式的。Python 的属性赋值会经过 `__setattr__`，`nn.Module` 在这里按**值的运行时类型**决定是否登记：一个 `double[]` 字段不会因为放进对象就被优化器看到，一个 `nn.Parameter` 属性却会；换成普通 `Tensor` 或 Python list，同样的赋值语句就只是普通属性。后果是漏登记没有任何编译期或运行期报错，只能靠 `named_parameters()`、`state_dict().keys()` 自查。

### 3. `ModuleList`

三种容器解决的都是同一个问题：**子模块的数量或名字在写代码时不固定**（层数由配置决定、有几个输出头由任务决定），没法一个个写 `self.layer1 = ...`、`self.layer2 = ...`；又不能用普通 list / dict，否则第 1 节的漏登记就发生了。容器自己是一个 `Module`，赋给 `self.layers` 时被登记，它再把里面的每个子模块登记到自己名下（名字是 `layers.0`、`layers.1`……或 dict 的键）。三者的选择只看你需要哪种访问方式：

| 容器 | 什么时候用 | forward 里怎么用 |
|---|---|---|
| `ModuleList` | 一组同类子模块、按下标访问，层数由参数决定（Transformer 的 N 层 block） | 自己写循环：`for layer in self.layers: x = layer(x)`，中间可以插别的逻辑 |
| `ModuleDict` | 一组子模块要按**名字**取（多任务的多个输出头、按类型选专家） | `self.heads["classification"](x)` |
| `Sequential` | 严格"上一个的输出就是下一个的输入"的直线结构 | 不用写 forward，`model(x)` 自动串着跑 |

Table: 三种 Module 容器的用途与用法

当需要保存一组按顺序执行的子模块时，可以使用：

```python title='StackedMLP：用 ModuleList 保存一组按顺序执行的层'
class StackedMLP(nn.Module):
    def __init__(self, dims: list[int]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Linear(left, right)
            for left, right in zip(dims, dims[1:])
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
            x = torch.relu(x)
        return x
```

`ModuleList` 提供列表式访问，同时保留 Module 的注册语义。

### 4. `ModuleDict`

当子模块需要使用有意义的名字时，可以使用：

```python title='MultiHead：用 ModuleDict 给子模块起名字'
class MultiHead(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.heads = nn.ModuleDict({
            "classification": nn.Linear(input_dim, output_dim),
            "regression": nn.Linear(input_dim, 1),
        })

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            name: head(x)
            for name, head in self.heads.items()
        }
```

### 5. `Sequential`

`Sequential` 是一种更强约束的 Module 容器：

```python title='三层 Sequential'
model = nn.Sequential(
    nn.Linear(10, 20),
    nn.ReLU(),
    nn.Linear(20, 1),
)
```

它适合“前一个模块的输出直接作为下一个模块的输入”的线性结构。

如果 forward 需要：

- 多个输入；
- 多个输出；
- 分支；
- 跳跃连接；
- 条件判断；

则通常应该使用自定义 Module，而不是强行塞进 Sequential。

## 四、Parameter、Buffer 与模型状态

### 1. Parameter 是什么？

`Parameter` 是 Tensor 的特殊封装，用来表示：**这是 Module 的可训练参数**。

```python title='nn.Parameter 默认 requires_grad=True'
from torch import nn

weight = nn.Parameter(torch.randn(4, 2))
print(weight.requires_grad)  # True
```

当它被赋值为 Module 的属性时，会自动注册：

```python title='LinearLike：Parameter 赋成属性即自动注册'
class LinearLike(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_dim, input_dim))
        self.bias = nn.Parameter(torch.zeros(output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.t() + self.bias
```

```python title='看 LinearLike 的 named_parameters'
model = LinearLike(4, 2)
print(list(model.named_parameters()))
```

### 2. 普通 Tensor 不会自动成为参数

```python title='NotAParameter：普通 Tensor 不会被注册'
class NotAParameter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.randn(4, 2, requires_grad=True)
```

这里的 `weight` 可以参与 Autograd，但它不会自动出现在：

```python title='它不会出现在 parameters() 与 state_dict() 里'
list(model.parameters())
model.state_dict()
```

这再次说明：

- **requires_grad**：是否参与梯度计算
- **Parameter 注册**：是否被 Module 和 Optimizer 发现

### 3. Buffer 是什么？

有些 Tensor 属于模型状态，但不是需要 Optimizer 更新的参数。例如 BatchNorm 的运行统计量：

```python title='RunningMean：用 register_buffer 保存非参数状态'
class RunningMean(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.register_buffer("running_mean", torch.zeros(size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - self.running_mean
```

Buffer 的典型特征是：

- 不会出现在 `parameters()` 中；
- 会出现在 `state_dict()` 中；
- 会随 `.to(device)` 迁移；
- 可以是持久化的，也可以设置 `persistent=False`。

```python title='persistent=False 的 Buffer'
self.register_buffer(
    "temporary_mask",
    mask,
    persistent=False,
)
```

### 4. Parameter、Buffer 和普通属性

| 对象 | 怎么产生 | 保存在哪里 | `parameters()` | `state_dict()` | `.to(device)` | Optimizer 更新 |
|---|---|---|---:|---:|---:|---:|
| `nn.Parameter` | `self.w = nn.Parameter(t)` | `_parameters` | 是 | 是 | 是 | 是 |
| persistent Buffer | `register_buffer("m", t)` 或 `self.m = nn.Buffer(t)` | `_buffers` | 否 | 是 | 是 | 否 |
| non-persistent Buffer | `register_buffer("m", t, persistent=False)` | `_buffers`，名字另记在 `_non_persistent_buffers_set` | 否 | 否 | 是 | 否 |
| 普通 Tensor 属性 | `self.t = torch.ones(10)` | 实例的 `__dict__` | 否 | 否 | 否 | 否 |
| 普通 Python 属性 | `self.counter = 0` | 实例的 `__dict__` | 否 | 否 | 否 | 否 |

Table: Parameter、Buffer 与普通属性的行为

### 5. 为什么普通 Tensor 不会自动迁移？

```python title='BadModule：普通 Tensor 属性'
class BadModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.ones(10)
```

```python title='.cuda() 之后 scale 仍留在 cpu'
model = BadModule().cuda()
print(model.scale.device)  # 仍可能是 cpu
```

因为普通属性没有经过 Module 的注册机制。需要把它注册为 Buffer：

```python title='GoodModule：注册成 Buffer 才会一起迁移'
class GoodModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("scale", torch.ones(10))
```

## 五、`state_dict`：模型状态的结构化快照

### 1. `state_dict()` 保存什么？

```python title='看 LinearLike 的 state_dict keys'
model = LinearLike(4, 2)
state = model.state_dict()

print(state.keys())
```

通常会得到：

- weight
- bias

一个容易踩的坑：`state_dict()` 返回的 Tensor 是**参数本体的引用**（`detach()` 过，但共享 Storage），不是拷贝——`state = model.state_dict()` 之后再训练一步，`state["weight"]` 跟着变。所以“先记下最好的一版权重、训完再恢复”必须 `{k: v.clone() for k, v in state.items()}`（或 `copy.deepcopy`），异步保存 checkpoint 也要先拷贝一份再交给后台线程；`torch.save` 是同步序列化，直接传 `state_dict()` 没问题。

嵌套模块会使用点号组织 key：

- layers.0.weight
- layers.0.bias
- layers.2.weight
- layers.2.bias

`state_dict` 是一个从名字到 Tensor 的映射：

1. 模块路径 + 参数 / Buffer 名称
2. state_dict key
3. Tensor 状态

把 Module 树和 `state_dict` 并排放在一起看会更直观：左边两列是嵌套的对象树（子模块 → 属性），右边是按"模块路径 + 属性名"拍平后的 key。Parameter 和持久化 Buffer 都会生成 key，无状态模块（如 ReLU）什么也不产生；下面以一个加了 BatchNorm 的 MLP 为例：

| MLP 的子模块 | 属性 | 类别 | state_dict key（→ Tensor） |
|---|---|---|---|
| `fc1`: Linear | `weight` | Parameter | `"fc1.weight"` |
| ^^ | `bias` | Parameter | `"fc1.bias"` |
| `act`: ReLU | — | 无状态 | 不产生任何 key |
| `bn`: BatchNorm1d | `weight` | Parameter | `"bn.weight"` |
| ^^ | `bias` | Parameter | `"bn.bias"` |
| ^^ | `running_mean` | Buffer | `"bn.running_mean"` |
| ^^ | `running_var` | Buffer | `"bn.running_var"` |
| ^^ | `num_batches_tracked` | Buffer | `"bn.num_batches_tracked"` |
| `fc2`: Linear | `weight` | Parameter | `"fc2.weight"` |
| ^^ | `bias` | Parameter | `"fc2.bias"` |

Table: Module 树（嵌套对象）与 state_dict（扁平 key → Tensor）的对照

state_dict 里不包含：类定义、forward 逻辑、optimizer 状态、scheduler、RNG 状态。

### 2. `state_dict` 不是完整模型

```python title='state_dict 只是状态快照'
state = model.state_dict()
```

它主要保存参数和持久化 Buffer，不包含：

- Python 类定义；
- forward 代码；
- Optimizer 状态；
- scheduler 状态；
- 随机数状态；
- 数据加载位置；
- 训练进度。

因此，**模型状态快照 ≠ 可独立运行的完整模型**。

> [!NOTE] Java 经验参照：state_dict 与序列化
> Java 的 `ObjectOutputStream` 序列化的是整张对象图：类名和字段结构写进流里，反序列化时按类名找到类、直接重建对象。`state_dict` 只是「名字 → Tensor」的字典，不带任何类信息，更接近把对象的状态导出成一个 `Map`：加载前必须先用代码构造出结构相同的 Module，再按 key 和 shape 逐项回填。好处是权重文件与模型代码解耦，状态边界明确；代价是模型结构一变（属性改名、shape 变化），key 的兼容要自己显式处理。PyTorch 里与 Java 序列化对应的是 `torch.save(model)`——把整个 Module 对象 pickle 下来，加载时同样要求原来的类能按原路径导入，所以一般不这样保存。

### 3. 保存和加载模型状态

```python title='保存与加载 state_dict'
torch.save(model.state_dict(), "model.pt")

model = LinearLike(4, 2)
state = torch.load("model.pt", map_location="cpu")
model.load_state_dict(state)
```

加载时应该关注：

- key 是否一致；
- shape 是否一致；
- dtype 是否兼容；
- device 是否正确；
- 是否使用 strict 模式。

```python title='strict=True 时 load_state_dict 的返回值'
result = model.load_state_dict(state, strict=True)
print(result)
```

`strict=False` 可以允许缺失或多余 key，但不应该用来掩盖模型结构错误。

`torch.load` 底层是 pickle，反序列化可以执行任意代码。PyTorch 2.6 起 `weights_only=True` 成为默认值：只允许加载 Tensor、基本容器和显式加入白名单的类型。只保存 `state_dict` 的做法天然满足这个限制；如果 checkpoint 里放了自定义对象，在新版本上会遇到 `UnpicklingError`。这类版本行为的变化和 `state_dict` 自身的版本迁移，[《PyTorch 的工程体系》](/pytorch-engineering-system.html)会作为兼容性问题专门讨论。

### 4. 保存可恢复训练的 checkpoint

如果需要中断后继续训练，通常需要保存更多状态：

```python title='可恢复训练的 checkpoint：model、optimizer、scheduler、进度'
checkpoint = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "scheduler": scheduler.state_dict(),
    "epoch": epoch,
    "global_step": global_step,
}

torch.save(checkpoint, "checkpoint.pt")
```

更完整的训练系统还可能保存：

- AMP GradScaler；
- Python 随机状态；
- NumPy 随机状态；
- PyTorch CPU 随机状态；
- CUDA 随机状态；
- 数据采样器状态；
- 配置和代码版本。

## 六、训练、评估与推理状态

### 1. `train()` 与 `eval()`

```python title='train() 与 eval()'
model.train()
model.eval()
```

这两个方法会切换 Module 的训练状态，并递归作用于子模块。

典型受影响的模块包括：

- Dropout；
- BatchNorm；
- 某些自定义模块。

```python title='训练态与评估态各跑一次前向'
model.train()
output = model(inputs)

model.eval()
with torch.inference_mode():
    output = model(inputs)
```

### 2. `eval()` 不等于关闭梯度

```python title='eval() 下仍能 backward'
model.eval()
output = model(inputs)
loss = criterion(output, targets)
loss.backward()
```

即使在 `eval()` 状态下，如果梯度记录开启，Autograd 仍然可以构建计算图。

反过来：

```python title='train() 下也能 no_grad'
model.train()
with torch.no_grad():
    output = model(inputs)
```

训练状态下也可以临时关闭梯度记录。

两者控制的是不同维度：

- **train / eval**：Module 行为
- **no_grad / inference_mode**：Autograd 记录

两个维度正交，组合起来一共六种状态。下表每个格子写的是：Dropout / BatchNorm 的行为、是否构建计算图、典型用途：

| | 梯度开启（默认） | `torch.no_grad()` | `torch.inference_mode()` |
|---|---|---|---|
| `model.train()` | Dropout 随机丢弃，BN 用 batch 统计并更新 `running_*`<br/>**建图**<br/>正常训练 step | Dropout 随机丢弃，BN 用 batch 统计并更新 `running_*`<br/>不建图<br/>训练中临时的无梯度计算（如 EMA 权重更新、手写参数修改） | 同上，BN 仍更新 `running_*`<br/>不建图，且输出 Tensor 不能再进入 Autograd<br/>少见，通常没有理由这样组合 |
| `model.eval()` | Dropout 关闭（恒等），BN 用 `running_*`，不更新<br/>**建图**（显存和时间白白浪费）<br/>需要对输入求梯度的场景：对抗样本、显著性图、部分蒸馏 | Dropout 关闭，BN 用 `running_*`<br/>不建图<br/>验证 / 评估，输出后续还可能参与梯度计算时 | Dropout 关闭，BN 用 `running_*`<br/>不建图，跳过版本计数与 view 追踪，最省<br/>纯推理 / 验证：默认首选 |

Table: train / eval 与梯度模式组合出的六种状态

纯推理的默认选择是右下角那一格：`eval()` 负责让 Module 行为确定，`inference_mode()` 负责让 Autograd 彻底退出。中间那格 `eval()` + `no_grad()` 同样是合法的推理写法，只是少省一点开销，而且产物之后还能参与求导——如果推理结果要喂给别的可微计算（蒸馏、评分器回传），就该用它。少了 `eval()` 才是错误：Dropout 会随机丢弃、BN 会用 batch 统计（MC-Dropout 之类刻意保留随机性的场景除外）。

### 3. 一个完整的评估函数

```python title='一个完整的 evaluate 函数'
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_count = 0

    with torch.inference_mode():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            batch_size = inputs.size(0)
            total_loss += loss.item() * batch_size
            total_count += batch_size

    return total_loss / total_count
```

这里同时处理了：

- Module 评估状态；
- 不记录梯度；
- 输入设备迁移；
- loss 转 Python 标量；
- 按样本数量汇总指标。

## 七、Optimizer 与参数更新

### 1. Optimizer 管理什么？

Optimizer 不只是一个“调用 `step()` 的对象”，它通常管理：

- 参数引用；
- 学习率；
- 参数组；
- 动量；
- 一阶和二阶统计量；
- weight decay 状态；
- step 计数。

```python title='构造 AdamW'
model = LinearLike(4, 2)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
```

训练过程为：

1. Parameter
2. forward
3. loss
4. backward
5. Parameter.grad
6. optimizer.step()
7. Parameter.data 更新

![Module 的 _parameters、Optimizer 的 param_groups 与 state 指向同一批 Parameter 对象](/img/in-post/pytorch-module-optimizer-references.svg)

**说明**：

- **三处引用，一个对象**：`model._parameters`、`param_groups[0]['params']`、`state` 的键都指向同一个 Parameter，没有一处持有副本。
- **更新是原地的**：`step()` 从 `params` 找到 Parameter，读 `.grad`，改 `.data` 里的值；对象没有换，Module 下一次 forward 用的就是新值。
- **`param_groups` 放超参数，`state` 放逐参数的统计量**：`lr`、`betas` 等一组一份；`step`、`exp_avg`、`exp_avg_sq` 每个参数一份，第一次 `step()` 才创建，后两者与参数同形。

### 2. Optimizer 不负责计算梯度

`loss.backward()` 负责根据计算图计算梯度；`optimizer.step()` 负责根据已有梯度和自身状态更新参数。

二者职责不同：

- Autograd → 计算应该往哪个方向变化
- Optimizer → 决定采用什么更新规则和步长

### 3. 梯度清零

典型训练循环为：

```python title='典型训练循环三步'
optimizer.zero_grad(set_to_none=True)
loss.backward()
optimizer.step()
```

如果不清零，梯度会按照[《自动求导与动态计算图》](/pytorch-autograd-and-dynamic-computation-graph.html)介绍的规则继续累积。

- 第 1 步梯度 → grad
- 第 2 步梯度 → grad + 新梯度

### 4. 参数组

不同参数可以使用不同的学习率和 weight decay：

```python title='参数组：backbone 与 head 用不同学习率'
optimizer = torch.optim.AdamW([
    {
        "params": model.backbone.parameters(),
        "lr": 1e-5,
    },
    {
        "params": model.head.parameters(),
        "lr": 1e-3,
    },
])
```

参数组常用于：

- 微调预训练模型；
- 冻结部分层；
- 对 bias 和 normalization 参数使用不同正则化；
- 新增 head 使用更大学习率。

### 5. 冻结参数

```python title='冻结 backbone：requires_grad_(False)'
for parameter in model.backbone.parameters():
    parameter.requires_grad_(False)
```

冻结参数意味着它们通常不参与梯度计算，但还需要注意：

- 是否仍然被放入 Optimizer；
- 模块是否处于 train 状态；
- BatchNorm 的 Buffer 是否仍然更新；
- forward 是否仍然消耗计算资源。

冻结参数不等于冻结整个模块的所有行为。

### 6. Optimizer state

AdamW 等 Optimizer 会为参数保存额外状态，可以通过 `optimizer.state_dict()` 查看。这些状态可能包括：

- step；
- exp_avg；
- exp_avg_sq。

因此训练显存通常不仅是“参数 + 梯度”，而是“参数 + 梯度 + Optimizer State”。

以 FP32 + Adam(W) 为例，每一个标量参数在显存里对应四块同样大小的内存，其中一半属于 Optimizer state：

![FP32 + Adam(W) 下每个参数的 16 字节：param、grad 各 4 B 由 Module 持有，exp_avg、exp_avg_sq 各 4 B 由 Optimizer.state 持有；7B 模型换算 112 GB，其中 Optimizer state 56 GB](/img/in-post/pytorch-module-16-bytes-per-parameter.svg)

这也是大模型训练中 Optimizer state 可能成为显存主要消耗者的原因之一：Adam 训练下每个参数要占 16 字节（参数、梯度、两个动量），[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)会算这笔账。多卡训练时 Optimizer state 是最先被切分到各卡上的状态——[《分布式 PyTorch》](/pytorch-distributed-training.html)的 ZeRO 与 FSDP 从这里开始。

## 八、Dataset、Sampler 与 DataLoader

### 1. Dataset 的职责

一个 Map-style Dataset 通常实现：

```python title='RegressionDataset：Map-style Dataset 的三个方法'
from torch.utils.data import Dataset


class RegressionDataset(Dataset):
    def __init__(self, features: torch.Tensor, targets: torch.Tensor) -> None:
        self.features = features
        self.targets = targets

    def __len__(self) -> int:
        return self.features.size(0)

    def __getitem__(self, index: int):
        return self.features[index], self.targets[index]
```

它提供两个基本协议：

- **__len__**：数据集大小
- **__getitem__**：根据索引取得一个样本

Dataset 不负责：

- 模型 forward；
- loss 计算；
- 参数更新；
- GPU 训练。

### 2. `IterableDataset`

对于流式数据或无法随机访问的数据，可以实现 `IterableDataset`：

```python title='StreamingDataset：IterableDataset 只实现 __iter__'
from torch.utils.data import IterableDataset


class StreamingDataset(IterableDataset):
    def __iter__(self):
        for record in stream_records():
            yield encode(record)
```

它适合：

- 日志流；
- 大于本地磁盘的数据；
- 在线生成的数据；
- 顺序读取的数据源。

但多 worker 场景需要显式处理 worker 分片，否则多个 worker 可能重复读取相同数据。

### 3. Sampler 的职责

Sampler 决定索引访问顺序：

- **Dataset**：提供样本
- **Sampler**：产生索引顺序
- **DataLoader**：组织 batch 和 worker

常见 Sampler 包括：

- `SequentialSampler`；
- `RandomSampler`；
- `WeightedRandomSampler`；
- `DistributedSampler`。

数据顺序会影响：

- 训练随机性；
- 类别平衡；
- 分布式数据切分；
- 可复现性。

### 4. DataLoader 的职责

```python title='DataLoader 的常见参数'
from torch.utils.data import DataLoader

loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
)
```

DataLoader 通常负责：

- 读取样本；
- 组织 batch；
- 调用 `collate_fn`；
- 启动 worker；
- 预取数据；
- 将 CPU 数据放入 pinned memory。

### 5. `collate_fn`

默认 collate 可以处理形状一致的样本：样本 1、2、3 的 shape 都是 `(3,)`，堆成一个 shape 为 `(3, 3)` 的 batch。

但变长序列通常需要自定义 padding：

```python title='变长序列的 collate_fn：pad_sequence'
def collate_fn(batch):
    sequences, labels = zip(*batch)
    padded = pad_sequence(
        sequences,
        batch_first=True,
        padding_value=0,
    )
    return padded, torch.tensor(labels)
```

### 6. DataLoader 为什么会成为瓶颈？

训练的一次迭代可以表示为：

1. 磁盘读取
2. 数据解码
3. CPU 预处理
4. collate
5. Pinned Memory
6. CPU → GPU
7. GPU 计算

把这条链路展开到进程 / 线程层面，就能看到 `num_workers`、`prefetch_factor`、`pin_memory` 三个参数各自作用在哪一段，以及瓶颈最终在哪里表现出来：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：DataLoader 的进程 / 线程链路：num_workers、prefetch_factor、pin_memory 各作用在哪一段
flowchart TB
    subgraph main["DataLoader 主进程"]
        SM["<b>Sampler</b><br/>产生本 batch 的索引列表"]
        IQ["<b>index_queue</b><br/>把索引分发给 worker"]
        RQ["<b>结果队列（worker_result_queue）</b><br/>深度 = num_workers × prefetch_factor"]
        PIN["<b>pin_memory 线程</b><br/>把 batch 复制到 pinned memory"]
        IT["for inputs, targets in loader:<br/>训练循环取走 batch"]
    end
    subgraph workers["worker 进程池（num_workers 个）"]
        GI["<b>Dataset.__getitem__(idx)</b><br/>读盘、解码、预处理（CPU 密集）"]
        CO["<b>collate_fn</b><br/>把样本堆叠成 batch Tensor"]
    end
    H2D["inputs.to(device, non_blocking=True)<br/>CPU -> GPU 复制（PCIe）"]
    GPU["GPU forward / backward / step"]
    WAIT["<b>瓶颈点：GPU 等 batch</b><br/>结果队列为空 -> GPU 空转"]

    SM --> IQ
    IQ --> GI
    GI --> CO
    CO --> RQ
    RQ --> PIN
    PIN --> IT
    IT --> H2D
    H2D --> GPU
    RQ -.->|"队列空"| WAIT
    WAIT -.-> GPU

    classDef knob fill:#fff8e1,stroke:#f9a825;
    classDef par fill:#e3f2fd,stroke:#1565c0;
    classDef gpu fill:#e8f5e9,stroke:#2e7d32;
    classDef bad fill:#ffebee,stroke:#c62828;
    class RQ,PIN knob;
    class GI,CO par;
    class GPU,H2D gpu;
    class WAIT bad;
```

- `num_workers` 决定蓝色部分有多少个进程并行执行 `__getitem__` + `collate_fn`；
- `prefetch_factor`（默认 2）决定每个 worker 最多提前准备多少个 batch，也就是结果队列的深度；
- `pin_memory=True` 才会启动 pin_memory 线程，后面的 `non_blocking=True` 复制才可能真正异步。

如果前面的数据准备速度低于 GPU 消耗速度，就会出现：

1. GPU 计算完成
2. 等待下一个 batch
3. GPU 利用率下降

所以 GPU 利用率低不一定是模型 Kernel 的问题，也可能是 DataLoader 没有及时提供数据。[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)把这种情况单列为一类瓶颈（GPU 在等数据到达），并给出在 Profiler 时间线上把它与"GPU 在等 Python"区分开的方法。

### 7. `num_workers` 不是越大越好

增加 worker 可能提升并行数据准备能力，但也会增加：

- 进程数量；
- CPU 内存；
- 进程间通信；
- 文件句柄；
- 数据复制或序列化；
- worker 启动时间。

正确的调优方式是逐档测量：`num_workers=0` → `2` → `4` → `8`，每一档观察：

- batch 等待时间；
- GPU 利用率；
- CPU 使用率；
- 主机内存；
- 端到端 step time。

> [!NOTE] Java 经验参照：DataLoader 与线程池
> 结构上这是一个带上限的生产者—消费者系统：worker 生产 batch，结果队列暂存，训练循环消费，GPU 再消费训练循环送来的输入；主进程最多只预先发出 `num_workers × prefetch_factor` 个 batch 的索引，训练循环取走一个才补发一个，消费慢时生产自然停下。但它不能当成一个 `ExecutorService` 来调：worker 是**进程**而不是线程（为了绕开 GIL），Dataset 对象要随进程启动被复制或 pickle 过去，做好的 batch 要经共享内存跨进程传回；队列后面还接着 pinned memory 和 CPU 到 GPU 的复制。所以 `num_workers` 不能照搬线程池大小的经验，要连同数据格式、CPU 核数、主机内存、总线带宽和 GPU 的消费速度一起测。

## 九、CPU-GPU 数据传输与训练流水线

### 1. 模型和数据必须位于兼容设备

```python title='模型与每个 batch 都搬到同一 device'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

for inputs, targets in loader:
    inputs = inputs.to(device)
    targets = targets.to(device)
    outputs = model(inputs)
```

`.to(device)` 需要分别作用于：

- 模型参数；
- 模型 Buffer；
- 输入 Tensor；
- target Tensor；
- 运行时创建的辅助 Tensor。

### 2. 模型迁移的递归性

`model.cuda()` 会递归迁移已注册的 Parameter 和 Buffer，以及子 Module 中的对应状态。

但不会自动迁移普通属性中的 Tensor：

```python title='普通属性里的 Tensor 不会被搬动'
self.mask = torch.ones(10)
```

这正是 Buffer 注册重要的原因。

### 3. Pinned Memory

CPU 普通内存与 GPU 之间的数据复制，可能受到主机内存页锁定状态的影响。DataLoader 可以配置：

```python title='DataLoader 开 pin_memory'
loader = DataLoader(
    dataset,
    batch_size=64,
    pin_memory=True,
)
```

再配合：

```python title='配合 non_blocking=True'
inputs = inputs.to("cuda", non_blocking=True)
```

在满足条件时，数据复制可以与其他 GPU 工作重叠。

但需要注意：

- `pin_memory=True` 会增加主机内存压力；
- `non_blocking=True` 不保证所有场景都异步；
- 如果后面立刻读取结果，仍可能发生同步；
- 数据预处理和 PCIe 带宽仍可能是瓶颈。

### 4. 训练流水线的理想状态

![理想的训练流水线：CPU Worker 依次准备 Batch N、N+1、N+2、N+3，GPU 晚一格依次计算 Batch N、N+1、N+2；CPU 准备 N+1 与 GPU 计算 N 在同一时段](/img/in-post/pytorch-module-ideal-pipeline.svg)

目标是让 CPU 数据准备和 GPU 计算尽量重叠，而不是：

1. CPU 准备 Batch N
2. GPU 计算 Batch N
3. CPU 准备 Batch N+1
4. GPU 等待

[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)会用 Profiler 分析这种等待具体发生在哪里。

### 5. 不要在训练循环中频繁搬回 CPU

```python title='每步都 .cpu().numpy() 搬回 CPU'
for batch in loader:
    output = model(batch)
    value = output.cpu().numpy()
```

如果每个 step 都把大 Tensor 搬回 CPU，可能导致：

- GPU 与 CPU 同步；
- PCIe 带宽消耗；
- Python 线程等待；
- 显存和主机内存之间频繁交换。

如果只是记录标量，应优先使用：

```python title='只记录标量：detach().item()'
value = loss.detach().item()
```

## 十、完整训练循环

### 1. 最小训练循环

```python title='train_one_epoch：最小训练循环'
def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_count = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        batch_size = inputs.size(0)
        total_loss += loss.detach().item() * batch_size
        total_count += batch_size

    return total_loss / total_count
```

### 2. 一个完整的训练程序

```python title='一个完整的训练程序：先 to(device) 再建 optimizer'
model = MLP(input_dim=128, hidden_dim=256, output_dim=10)
criterion = nn.CrossEntropyLoss()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)                                              # 先迁移
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)    # 再构造 optimizer（官方文档对 Module.to/cuda 的提醒）

for epoch in range(10):
    train_loss = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        device,
    )
    valid_loss = evaluate(
        model,
        valid_loader,
        criterion,
        device,
    )
    print(epoch, train_loss, valid_loss)
```

### 3. 一次训练迭代的状态流

![一次训练迭代的状态流：zero_grad 清空 grad，DataLoader 交出 batch，Module 前向时 Autograd 记录计算图，backward 写入 grad，step 原地更新参数](/img/in-post/pytorch-module-train-iteration-timeline.svg)

1. `optimizer.zero_grad(set_to_none=True)`：把每个 Parameter 的 `.grad` 置为 None。
2. DataLoader 交出 `inputs, targets`。
3. Module 执行 `forward(inputs)` 并算 loss；Autograd 在前向的同时构建这次的动态计算图，outputs 和 loss 都挂在这张图上。
4. `loss.backward()`：Autograd 沿图反传，把梯度写进 `Parameter.grad`。
5. `optimizer.step()`：读每个参数的 `.grad`，原地更新 Parameter，然后进入下一个 batch。

### 4. 训练循环中的常见顺序错误

**忘记调用 `optimizer.step()`**

```python title='忘记 optimizer.step()'
loss.backward()
# 没有 optimizer.step()
```

这样只计算了梯度，没有更新参数。

**忘记清空梯度**

```python title='忘记清空梯度'
loss.backward()
optimizer.step()
```

如果没有在下一步前清零，梯度会继续累积。

**清零放在哪一行**

通常推荐：

```python title='推荐的顺序：zero_grad 放在前向之前'
optimizer.zero_grad()
outputs = model(inputs)
loss = criterion(outputs, targets)
loss.backward()
optimizer.step()
```

关键不是某一行绝对不能换位置，而是每一次 backward 前必须明确当前 `.grad` 中应该保留什么。

**验证阶段仍然构建计算图**

```python title='验证阶段没关梯度记录'
model.eval()
for batch in valid_loader:
    output = model(batch)
```

这可能产生不必要的 Autograd 和显存开销。验证通常应使用：

```python title='验证用 eval 加 inference_mode'
model.eval()
with torch.inference_mode():
    ...
```

## 十一、混合精度训练入门

### 1. 为什么使用混合精度？

低精度计算可能带来：

- 更小的存储空间；
- 更低的内存带宽需求；
- 更高的硬件吞吐；
- 更低的通信成本。

但低精度也可能带来：

- 溢出；
- 下溢；
- 梯度数值不稳定；
- 不同算子支持差异。

### 2. autocast

现代 PyTorch 中可以使用：

```python title='autocast 到 bfloat16'
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    outputs = model(inputs)
    loss = criterion(outputs, targets)
```

autocast 会根据算子和设备选择适合的计算 dtype。它不是把整个模型的所有 Tensor 无条件转换成一种类型。

### 3. GradScaler

对于 FP16 训练，通常还需要梯度缩放：

```python title='FP16 训练：GradScaler 的用法'
scaler = torch.amp.GradScaler("cuda")

for inputs, targets in loader:
    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        outputs = model(inputs)
        loss = criterion(outputs, targets)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

![GradScaler 的一次迭代：autocast 前向返回 outputs 和 loss，scale 放大 loss，backward，step 内部 unscale 并查溢出、梯度正常才调用 optimizer.step，update 调整 scale](/img/in-post/pytorch-module-gradscaler-timeline.svg)

1. `with autocast(dtype=float16)`：forward 中 matmul 等算子用 FP16 计算，loss 等归约算子保持 FP32，返回 outputs、loss。
2. `scaler.scale(loss)`：返回 loss × scale（scale 初始 65536）。
3. `(loss × scale).backward()`：梯度被同比例放大，避免 FP16 下小梯度下溢成 0。
4. `scaler.step(optimizer)`：
   - 先 `unscale_(optimizer)`：grad ÷= scale，同时检查所有 grad 是否含 inf / nan（同一个 `_amp_foreach_non_finite_check_and_unscale_` 调用里完成）；
   - 梯度正常：调用 `optimizer.step()`，参数更新；
   - 发现 inf / nan：跳过本步 `optimizer.step()`，参数保持不变（所以图里 `optimizer.step()` 画成虚线框）。
5. `scaler.update()`：本步溢出 → scale ÷= 2；连续 2000 步正常 → scale ×= 2。

**说明**：

1. `scaler.step()` 内部才做 unscale 和溢出检查，所以如果需要在 step 前做梯度裁剪，必须先显式调用 `scaler.unscale_(optimizer)`。
2. `scaler.update()` 让 scale 自适应——溢出就减半、长期稳定就翻倍，这也是它必须在每步 `step()` 之后调用的原因。

BF16 的指数范围接近 FP32，很多训练场景不需要和 FP16 完全相同的缩放策略，但具体行为仍取决于硬件、算子和版本。

### 4. 混合精度的边界

混合精度不是“免费加速”：

- 首次运行可能有额外上下文开销；
- 某些算子可能回退到 FP32；
- dtype 转换本身需要成本；
- 数值结果可能发生变化；
- 不同 GPU 的收益不同。

应使用正确性测试和 Benchmark 验证，而不是只看代码中出现了 `autocast`。本节只介绍混合精度作为训练 API 的用法；它为什么能加速（Tensor Core 与访存量减半）、什么时候加速不明显、如何用 Benchmark 确认收益，[《性能优化与调试》](/pytorch-performance-optimization-and-debugging.html)作为一条性能处方展开。

## 十二、Hooks 与模型观测

### 1. Hook 能做什么？

Module 提供多种 hook，用于观察或干预执行过程：

```python title='注册一个 forward hook 打印输出形状'
def log_shape(module, inputs, output):
    print(type(module).__name__, output.shape)

handle = model.register_forward_hook(log_shape)
```

使用结束后应移除：

```python title='用完移除 hook'
handle.remove()
```

Hook 常用于：

- 观察中间激活；
- 调试 shape；
- 统计耗时；
- 采集特征；
- 检查模块执行顺序；
- 研究模型行为。

### 2. Hook 的成本和风险

Hook 会改变或包裹执行路径，可能带来：

- Python 回调开销；
- 额外 Tensor 引用；
- 计算图被意外保留；
- 编译器 graph break；
- 并发和生命周期复杂化。

因此，不应在生产热路径中无条件挂载大量 hook。

### 3. Hook 与 `forward()` 的关系

`output = model(inputs)` 通常会经过 Module 的调用协议，而不是简单执行 `model.forward(inputs)`。Hook 正是 Module 调用协议中的一部分。直接调用 `forward()` 可能绕过部分 Module 行为，因此业务代码通常应调用 `model(inputs)`，而不是 `model.forward(inputs)`。这与[《PyTorch 整体介绍》](/pytorch-overall-introduction.html)对 PyTorch 调用路径的介绍相互呼应。

## 十三、Checkpoint 与可恢复训练

### 1. 只保存模型权重

适合部署或只需要推理的场景：

```python title='只保存权重'
torch.save(model.state_dict(), "weights.pt")
```

### 2. 保存完整训练状态

适合训练中断后恢复：

```python title='保存完整训练状态'
checkpoint = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "epoch": epoch,
    "global_step": global_step,
}
```

如果使用 scheduler 和 AMP，还应加入：

```python title='scheduler 与 scaler 也要进 checkpoint'
checkpoint["scheduler"] = scheduler.state_dict()
checkpoint["scaler"] = scaler.state_dict()
```

### 3. 保存 checkpoint 的时机

常见选择包括：

- 每个 epoch 结束；
- 每隔固定 global step；
- 验证集指标刷新时；
- 训练发生异常前；
- 周期性保存最新和最佳版本。

生产系统还需要考虑：

- 原子写入；
- 临时文件；
- 文件损坏；
- 并发保存；
- 远程对象存储；
- 版本和元数据；
- 清理旧 checkpoint。

### 4. Resume 不只是加载权重

```python title='Resume：恢复 model、optimizer 与 epoch'
checkpoint = torch.load(path, map_location="cpu")
model.load_state_dict(checkpoint["model"])
optimizer.load_state_dict(checkpoint["optimizer"])
start_epoch = checkpoint["epoch"] + 1
```

如果只加载模型而不加载 Optimizer state，训练可能不能从原来的优化轨迹继续。

save 时是“收集所有会影响后续训练轨迹的状态”，resume 时则有严格的先后顺序——模型对象必须先由代码构造出来，`optimizer` 又必须在 `model.to(device)` 之后才能 `load_state_dict`，否则 Optimizer state 会留在 CPU 上、与参数设备不一致：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：save 时收集的全部状态：模型、优化器、scheduler、scaler、进度、RNG 与 Sampler 位置
flowchart TB
    subgraph trainer["训练器持有的状态（save 时收集）"]
        S1["<b>model.state_dict()</b><br/>• 参数<br/>• 持久化 Buffer"]
        S2["<b>optimizer.state_dict()</b><br/>• exp_avg / exp_avg_sq<br/>• step / param_groups"]
        S3["<b>scheduler.state_dict()</b><br/>• last_epoch<br/>• base_lrs"]
        S4["<b>scaler.state_dict()</b><br/>• 当前 scale<br/>• growth_tracker"]
        S5["<b>epoch + global_step</b><br/>训练进度"]
        S6["<b>RNG 状态</b><br/>• random<br/>• numpy<br/>• torch<br/>• cuda"]
        S7["<b>DataLoader / Sampler 位置</b><br/>epoch 内已消费的 batch 数"]
        S1 ~~~ S2
        S3 ~~~ S4
        S5 ~~~ S6
    end
    CK["<b>写 checkpoint</b><br/>1. checkpoint = dict(...) 收齐全部状态<br/>2. torch.save(checkpoint, tmp)<br/>3. os.replace(tmp, path) 原子写入"]
    S2 --> CK
    S4 --> CK
    S6 --> CK
    S7 --> CK

    classDef st fill:#e3f2fd,stroke:#1565c0;
    classDef io fill:#fff8e1,stroke:#f9a825;
    class S1,S2,S3,S4,S5,S6,S7 st;
    class CK io;
```

resume 是 save 的逆过程，但顺序不能乱：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 620}}}%%
%% 图：resume 的六步顺序：先构造对象，load 权重，to(device)，再 load 优化器状态
flowchart TB
    R0["<b>torch.load(path, map_location='cpu')</b><br/>weights_only=True 默认，只含 Tensor / 基本容器"]
    R1["<b>1. 用代码重新构造 model / optimizer / scheduler</b><br/>state_dict 里没有类定义和 forward"]
    R2["<b>2. model.load_state_dict(ckpt#91;'model'#93;, strict=True)</b><br/>校验 key 与 shape"]
    R3["3. model.to(device)"]
    R4["<b>4. optimizer.load_state_dict(ckpt#91;'optimizer'#93;)</b><br/>必须在 to(device) 之后：state 会被搬到参数所在设备"]
    R5["5. scheduler / scaler.load_state_dict"]
    R6["<b>6. 恢复 RNG 状态，start_epoch = epoch + 1</b><br/>Sampler.set_epoch / 跳过已消费 batch"]
    R0 --> R1 --> R2 --> R3 --> R4 --> R5 --> R6

    classDef io fill:#fff8e1,stroke:#f9a825;
    classDef step fill:#e8f5e9,stroke:#2e7d32;
    classDef warn fill:#ffebee,stroke:#c62828;
    class R0 io;
    class R1,R2,R3,R5,R6 step;
    class R4 warn;
```

> [!NOTE] Java 经验参照：恢复训练与重启有状态服务
> 这和重启一个有状态的消费服务是同一类问题：只把业务对象的字段读回来（相当于只加载权重）不够，还要恢复消费位点（`epoch`、`global_step`、Sampler 位置）、定时任务的进度（scheduler）和内存里累积的统计（Optimizer 的动量）。不同之处在于漏掉其中一项时训练不会报错，照常往下跑，只是不再沿原来的优化轨迹——问题要到 loss 曲线在恢复点出现跳变时才看得出来。

## 十四、本文小结

本文讨论了 PyTorch 如何把 Module、参数、状态、数据和训练循环组织成完整系统。

### 1. Module 是模型生命周期容器

- **Module**
    - 子 Module
    - Parameter
    - Buffer
    - forward
    - train / eval
    - state_dict
    - device / dtype 迁移
    - hooks

### 2. 注册机制决定框架能否发现对象

- **普通 Python list**：不自动注册子 Module
- **ModuleList / ModuleDict**：注册子 Module
- **普通 Tensor 属性**：不自动进入 state_dict，也不自动迁移
- **register_buffer()**：注册模型状态，但不参与 Optimizer 更新

### 3. 训练系统的状态流

1. DataLoader
2. inputs / targets
3. model(inputs)
4. loss
5. loss.backward()
6. Parameter.grad
7. optimizer.step()
8. Parameter 更新

### 4. 训练和推理的边界

- **train()**：训练态 Module 行为
- **eval()**：评估态 Module 行为
- **no_grad()**：关闭梯度记录
- **inference_mode()**：面向纯推理的更强上下文

### 5. 分析一个训练问题的顺序

1. Module 是否正确注册？
2. Parameter 是否被发现？
3. Buffer 是否正确迁移？
4. 输入和模型是否在同一 device？
5. DataLoader 是否及时供给 batch？
6. loss 是否连接到目标参数？
7. grad 是否正确清零和更新？
8. checkpoint 是否保存了完整状态？

### 6. 本篇涉及的源码位置

本篇讨论的机制在源码中的位置（对应[《PyTorch 整体介绍》第七章「代码视角——源码目录与库的分层」](/pytorch-overall-introduction.html#七第三张地图代码视角源码目录与库的分层)的代码地图）：

| 路径 | 内容 |
|---|---|
| `torch/nn/modules/module.py` | `Module`：`__setattr__` 注册、`register_buffer`、`state_dict` / `load_state_dict`、`_apply`（`.to()` 的递归）、hook 链 |
| `torch/nn/parameter.py`、`torch/nn/modules/container.py` | `Parameter`；`Sequential`、`ModuleList`、`ModuleDict` |
| `torch/optim/optimizer.py`、`torch/optim/adamw.py` | Optimizer 基类：param groups、`state`、`zero_grad`；AdamW 的 fused / foreach 实现 |
| `torch/utils/data/dataloader.py`、`sampler.py`、`_utils/` | DataLoader 的 worker 进程、预取<br/>Sampler<br/>`collate`、`pin_memory` 线程 |
| `torch/amp/autocast_mode.py`、`torch/amp/grad_scaler.py` | autocast 的 Python 入口与 GradScaler |
| `aten/src/ATen/autocast_mode.cpp` | autocast 的 C++ 实现：作为一个 DispatchKey 拦截算子并转换 dtype（机制见[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)） |
| `torch/serialization.py` | `torch.save` / `torch.load`、`weights_only` 的受限 unpickler |
| `torch/utils/hooks.py` | `RemovableHandle` 与 hook 注册机制 |

Table: 本篇涉及的源码位置

下一篇[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)将进入 PyTorch 的算子运行时：

> **同一个 `add` 算子为什么能够运行在 CPU、CUDA、Autograd 和 Meta 等不同后端上？Dispatcher 又是如何选择具体实现的？**

## 十五、自测

1. `self.layers = [nn.Linear(4, 4) for _ in range(3)]` 会有什么问题？`parameters()` 能看到它们吗？

   <details markdown="1"><summary>答案</summary>

   看不到——list 不是 Module，`__setattr__` 不登记，参数不进优化器、不进 `state_dict`、`.to("cuda")` 也不迁移；要用 `nn.ModuleList`（或 `nn.Sequential`）。

   </details>

2. `register_buffer("running_mean", t)` 与 `self.running_mean = t`（普通 Tensor 属性）差在哪？

   <details markdown="1"><summary>答案</summary>

   buffer 进 `state_dict`（能保存 / 加载）、随 `.to()` 迁移、随 `train()`/`eval()` 无关但可被 hook 访问；普通属性都不会，换设备后停在 CPU 上、checkpoint 里也没有。`persistent=False` 的 buffer 迁移但不保存。

   </details>

3. `load_state_dict(sd, strict=False)` 会隐藏什么错误？什么时候该用？

   <details markdown="1"><summary>答案</summary>

   缺失的键（模型里有、文件里没有的参数保持随机初始化）与多余的键都只记录不报错——最常见的“加载了 checkpoint 但效果像没训过”的来源；只在刻意加载部分权重（换了分类头）时用，并检查返回的 `missing_keys` / `unexpected_keys`。

   </details>

4. `torch.load(path)` 默认为什么不安全？`weights_only=True` 做了什么？

   <details markdown="1"><summary>答案</summary>

   `torch.save` 用 pickle，任意 Python 对象（含 `__reduce__` 里的代码）都能被反序列化执行——加载不可信文件等于执行任意代码；`weights_only=True` 用受限 unpickler 只允许 Tensor、基本容器等白名单类型。

   </details>

5. `DataLoader(num_workers=4)` 的 4 个 worker 是线程还是进程？`pin_memory=True` 在哪个线程做、为什么能加速？

   <details markdown="1"><summary>答案</summary>

   进程（绕开 GIL 做 Python 预处理，每个 epoch 重新启动除非 `persistent_workers`）；pin 在主进程的一个专用线程里把 batch 拷到页锁定内存，之后 `to("cuda", non_blocking=True)` 才能真正异步 DMA，与计算重叠。

   </details>

[^q0]: 靠 `nn.Module` 的**注册机制**：`__setattr__` 拦截赋值，把 `Parameter` 登进 `_parameters`、子 Module 登进 `_modules`、`register_buffer` 登进 `_buffers`——只有被登记的对象才参与 `parameters()` 遍历、`state_dict()` 保存、`.to()` 的递归迁移与 `train()` / `eval()` 切换；Python list 里的 Module 不会被登记，要用 `ModuleList`（[第三章](#三nnmodule-与模块注册)、[第四章](#四parameterbuffer-与模型状态)）。**状态**由 `state_dict` 统一表示为「限定名 → Tensor」的有序字典，`load_state_dict` 按名字对齐，优化器有自己的 `state_dict`，两者一起就是 checkpoint；`torch.save` 是 pickle，`weights_only=True` 防任意代码执行（[第五章](#五state_dict模型状态的结构化快照)、[第十三章](#十三checkpoint-与可恢复训练)）。**数据管线**由 `Dataset`（取一条）、`Sampler`（出索引）、`DataLoader`（worker 进程、`collate`、`pin_memory`、预取）组成，与模型解耦（[第八章](#八datasetsampler-与-dataloader)、[第九章](#九cpu-gpu-数据传输与训练流水线)）。**训练循环**把它们串起来：前向 → loss → `backward` → `optimizer.step` → `zero_grad`，autocast 在算子层转换 dtype、`GradScaler` 处理 fp16 缩放，hooks 是观测与扩展点（[第七章](#七optimizer-与参数更新)、[第十章](#十完整训练循环)至[十二章](#十二hooks-与模型观测)）。可扩展性来自「一切都是 Module、一切状态都在 `state_dict` 里」这两条约定。
