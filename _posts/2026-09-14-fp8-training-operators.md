---
layout: post
series: operator-development
title: "算子开发（13）：FP8 训练算子：缩放系数从哪来"
subtitle: "FP8 Training Operators: Where the Scaling Factors Come From — Delayed, Current, Block and MXFP8"
tags: [Operator, Kernel, PyTorch, FP8, Training, Quantization, AI-Infra]
catalog: true
updated: 2026-12-20
---

训练里的线性层用 [FP8](# "tip: 8 位浮点格式。训练里常用两种：E4M3（4 位指数、3 位尾数，最大 448）和 E5M2（5 位指数、2 位尾数，最大 57344）。") 做矩阵乘时，要先把输入和权重转成 FP8，转之前乘一个缩放系数 scale，让张量里的数落在 FP8 能表示的范围里。推理侧也这样做，但推理时权重不变，权重的 scale 在加载时就定了；训练时权重每步在变，激活每步不同，scale 每一步都要重新定。scale 从哪来，决定了这个算子长什么样：

- **用前面若干步见过的最大值定**（delayed scaling）。量化只读一遍张量，但算子带上了**跨步的状态**：这一步算出来的东西，下一步还要用。状态一旦存在，就有四个推理算子不用回答的问题：它存在哪里、谁在什么时候更新它、怎样进 [checkpoint](# "tip: 训练中途保存的快照：模型参数、优化器状态、步数等，用来中断后接着训练。本文里 checkpoint 都指这个意思；「激活重计算」另用「重计算」一词。")、一段前向被重放时怎么办；
- **用这一步自己的最大值定**（current scaling）。没有跨步状态，代价是量化前多读一遍张量；
- **把「一个张量一个 scale」缩小成「一块一个 scale」**（按块缩放、[MXFP8](# "tip: Microscaling FP8：每 32 个连续元素共用一个 scale 的 FP8 格式，scale 是 8 位、只能表示 2 的整数次幂的 E8M0。TE 文档：Blackwell GPU 有硬件支持。")）。每块的 scale 也取自这一步，同样没有跨步状态，粒度更细，量级差很多的数能各用各的 scale。

[Transformer Engine](# "tip: NVIDIA 的 Transformer 训练加速库，简称 TE，提供 FP8 线性层、融合的归一化加线性层、融合优化器等。")（下文简称 TE）把这几种做法各做成一个 [recipe](# "tip: TE 里一种低精度训练方案的配置对象：用哪种 FP8 格式、scale 怎样算、粒度多大。训练时传给 autocast。")。训练里另一类带跨步状态的算子是优化器，见[《融合优化器》](/fused-optimizer-operators.html)；两者和推理侧 KV cache 的对照放在本文最后一章。

源码对着 Transformer Engine v2.18 和 Megatron-LM core_v0.18.0。核心问题：

> **delayed scaling 的缩放系数，状态存在哪里，怎样进 checkpoint？[^q0] 它在一步里什么时候读、什么时候写，重计算和多卡各对它提出什么要求？[^q1] TE 的另外三种 FP8 recipe（current scaling、按块缩放、MXFP8），scale 各从哪来、粒度多大，换用它们以后哪些约束不再成立，什么时候该选哪一种？[^q2]**

## 一、总览

本文按 **scale 的来源**组织。先把带跨步状态的 delayed scaling 从头讲到尾：算什么、自己写一个、TE 怎么实现、状态带来哪些约束。再讲 scale 取自这一步的三种做法，按同样的顺序：算什么、在同一个假 FP8 层上实现、TE 怎么实现，然后把第五章的约束逐条拿到新 recipe 下对照，给出选择的判断表，最后是怎样接进训练框架。最后一章把带跨步状态的两类训练算子和推理侧的 KV cache 放在一起。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先讲带跨步状态的 delayed scaling，再讲 scale 取自这一步的三种 recipe
flowchart TB
    subgraph GD["delayed scaling：带跨步状态（第二至五章）"]
        direction TB
        C2["<b>FP8 训练的 scale 算什么（第二章）</b><br/>• amax 与缩放<br/>• current 与 delayed 两种定法<br/>• 三步历史定下一步的 scale"]
        C3["<b>自己实现假 FP8 线性层（第三章）</b><br/>• 读历史、量化、写历史<br/>• buffer 与 get_extra_state 两种存法"]
        C4["<b>Transformer Engine 的 delayed scaling（第四章）</b><br/>• fp8_meta 的结构<br/>• 一步里的读写时间线<br/>• 状态进 checkpoint，Megatron-LM 怎样用"]
        C5["<b>跨步状态带来的约束（第五章）</b><br/>• 重计算要换回第一遍的状态<br/>• 多卡要归约 amax<br/>• CUDA Graph 与推理侧"]
        C2 -- "公式落成代码" --> C3
        C3 -- "对照真实源码" --> C4
        C4 -- "状态牵出的要求" --> C5
    end
    subgraph GN["scale 取自这一步：current、按块、MXFP8（第六至十章）"]
        direction TB
        C6["<b>不带跨步状态的三种 scale（第六章）</b><br/>• 四种 recipe 的 scale 从哪来<br/>• E4M3 的间距与三组手算<br/>• scale 的个数与开销"]
        C7["<b>在假 FP8 层上实现（第七章）</b><br/>• 真实的 E4M3 舍入<br/>• 尖峰、跨行量级差、通道异常值<br/>• 反向梯度的 E5M2 与 E4M3<br/>• 两份布局与重算<br/>• 什么输入下按块占优"]
        C8["<b>TE 里的其他 recipe（第八章）</b><br/>• 配方、状态、量化器、张量四层<br/>• 行方向与列方向两份布局<br/>• 硬件检查"]
        C9["<b>什么时候选哪种（第九章）</b><br/>• 第五章的约束逐条对照<br/>• 按硬件和数据的判断表"]
        C10["<b>接进训练框架（第十章）</b><br/>• autocast 的参数<br/>• Megatron-LM 的 --fp8-recipe<br/>• checkpoint 里存什么"]
        C6 -- "公式落成代码" --> C7
        C7 -- "对照真实源码" --> C8
        C8 -- "能用哪些、该用哪个" --> C9
        C9 -- "选定之后" --> C10
    end
    C11["<b>带跨步状态的算子的共同点与验收（第十一章）</b><br/>• 和优化器、KV cache 对照<br/>• 验收清单"]
    C5 -- "去掉跨步状态" --> C6
    C10 -- "和优化器放在一起" --> C11
    classDef ds fill:#fff3e0,stroke:#b45309
    classDef cur fill:#e3f2fd,stroke:#1565c0
    classDef both fill:#e8f5e9,stroke:#2e7d32
    class C2,C3,C4,C5 ds
    class C6,C7,C8,C9,C10 cur
    class C11 both
```

**说明**：

- **delayed ① 算什么**：为什么要 scale，两种定 scale 的办法，手算（[第二章](#二fp8-训练的-scale-算什么)）。
- **delayed ② 自己实现**：带 amax 历史的假 FP8 线性层，状态的两种存法（[第三章](#三自己实现一个带-amax-历史的假-fp8-线性层)）。
- **delayed ③ TE 的实现**：数据结构、读写时间线、checkpoint、Megatron-LM（[第四章](#四transformer-engine-的-delayed-scaling-实现)）。
- **delayed ④ 约束**：重计算、多卡、CUDA Graph，以及推理侧为什么没有这些约束（[第五章](#五跨步状态带来的约束)）。
- **新 recipe ① 算什么**：current、1×128 与 128×128、MXFP8 的手算，scale 的个数（[第六章](#六不带跨步状态的三种-scale-算什么)）。
- **新 recipe ② 自己实现**：四种 recipe 共用的假 FP8 层；尖峰、跨行量级差、行内通道异常值三类输入和反向梯度的误差；两份布局与重算；按块与 MXFP8 在什么输入下占优（[第七章](#七在假-fp8-线性层上加-current-与按块两种)）。
- **新 recipe ③ TE 的实现**：状态类、量化器、张量类，两份布局，硬件检查（[第八章](#八transformer-engine-里的其他-recipe)）。
- **选择**：约束对照表与判断表（[第九章](#九什么时候选哪种)）。
- **接入**：`autocast`、Megatron-LM 的开关、checkpoint（[第十章](#十接进训练框架)）。
- **合起来**：和优化器状态、KV cache 的对照，验收清单（[第十一章](#十一带跨步状态的算子的共同点与验收)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | FP8 训练的 scale 算什么 | 缩放与 amax<br/>current scaling 与 delayed scaling<br/>手算 |
| 三 | 自己实现假 FP8 线性层 | 前向与状态更新<br/>buffer 存法<br/>`get_extra_state` 存法 |
| 四 | Transformer Engine 的 delayed scaling | `fp8_meta`<br/>一步里的读写<br/>`get_extra_state`<br/>Megatron-LM 怎样用 |
| 五 | 跨步状态带来的约束 | 重计算<br/>多卡归约<br/>CUDA Graph 与编译<br/>推理侧<br/>其他有状态算子 |
| 六 | 不带跨步状态的三种 scale | 四种 recipe 对照<br/>E4M3 的间距<br/>current、按块、MXFP8 手算<br/>scale 的个数 |
| 七 | 在假 FP8 层上实现 | 量化函数<br/>共用的线性层<br/>核对手算<br/>尖峰输入<br/>尖峰放大到 40000<br/>跨行的量级差<br/>行内的通道异常值<br/>反向梯度的格式<br/>两份布局与重算<br/>小结与实验的边界 |
| 八 | TE 里的其他 recipe | 四层的类<br/>current 的量化器<br/>按块的量化器<br/>MXFP8 与 E8M0<br/>两份布局<br/>硬件检查 |
| 九 | 什么时候选哪种 | 约束对照表<br/>判断表 |
| 十 | 接进训练框架 | `autocast`<br/>Megatron-LM<br/>checkpoint |
| 十一 | 共同点与验收 | 与优化器、KV cache 对照<br/>验收清单 |
| 十二 | 本文小结 |  |
| 十三 | 自测 | 10 道题 |

表：本文的章节安排
## 二、FP8 训练的 scale 算什么

### 1. 为什么要 scale

FP8 的 E4M3 格式只有 8 位，能表示的最大值是 448，而且数值越大间距越宽。神经网络里的激活和权重常常在 $$10^{-2}$$ 到 $$10$$ 之间，直接转成 E4M3，用到的只是 256 个编码里靠近 0 的一小部分。办法是转之前先乘一个系数 `scale`，把张量里绝对值最大的元素正好放到 448 上，用完除回来：

$$
\text{scale} = \frac{448}{\text{amax}}, \qquad
x_{\text{fp8}} = \text{转成 FP8}(x \times \text{scale}), \qquad
x \approx x_{\text{fp8}} / \text{scale}
$$

`amax` 是 absolute maximum：张量所有元素绝对值的最大值。一个张量配一个 scale，矩阵乘在 FP8 上做完之后，结果除以两个输入的 scale 之积。E4M3、E5M2 两种格式的位布局和 FP8 矩阵乘本身，见[《现代 LLM 结构（10）：浮点格式、数值稳定性与混合精度》](/floating-point-formats-and-mixed-precision.html#七fp8-训练)和[《GPU Kernel 工程（09）：量化与融合 kernel——推理系统的其余部分》](/quantization-and-fused-kernels.html#四fp8-gemmw8a8与动态量化)。

推理时权重不变，权重的 scale 在离线量化时算一次就行。训练时权重每步在变，激活更是每步不同，**scale 每一步都要重新定**。问题是 amax 从哪来。

### 2. 两种定 scale 的办法

**方案一：current scaling，用这一步的 amax。** 量化之前先把整个张量读一遍求 amax，算出 scale，再读一遍做转换。解决的是「scale 永远合适」：最大的元素正好落在 448，不会超出范围。没解决的是开销：每个要量化的张量多读一遍；多卡时，同一个逻辑张量切在几张卡上，各卡要先把 amax 归约成同一个值，才能用同一个 scale，这是插在前向中间的一次通信。

**方案二：delayed scaling，用前面若干步的 amax。** 这一步量化用的 scale，在上一步结束时就已经算好了；量化 kernel 在转换的同时顺带求出这一步的 amax，记进一个历史缓冲区，留给以后用。解决的是开销：张量只读一遍，多卡的 amax 归约可以攒到一步结束时，所有层合成一次通信。没解决的是「这一步的数比历史上都大」：scale 偏大，超出 448 的元素被截断。

delayed scaling 省下那一遍读，代价是算子有了**跨步的状态**：scale 和 amax 历史。

第三至五章先把带状态的 delayed scaling 讲完。current scaling 还能再走一步：把 scale 的粒度从整个张量缩小到一块，就是按块缩放和 MXFP8，第六章起讲。

### 3. 手算：三步的历史定第四步的 scale

一个量化点（比如某个线性层的输入）前三步的 amax 依次是 2.0、2.5、1.6。历史里取最大：

$$
\text{amax} = \max(2.0, 2.5, 1.6) = 2.5, \qquad \text{scale} = 448 / 2.5 = 179.2
$$

第四步的输入是 $$[0.5, 1.9, -3.0]$$，它自己的 amax 是 3.0，比历史上都大。用「乘 scale、四舍五入到整数、超出 ±448 的截到 ±448、除回 scale」模拟量化：

| 定 scale 的办法 | scale | 0.5 | 1.9 | −3.0 |
|---|---:|---:|---:|---:|
| delayed，取历史最大（2.5） | 179.2 | 0.5022 | 1.8973 | **−2.5** |
| delayed，取最近一步（1.6） | 280 | 0.5 | **1.6** | **−1.6** |
| current，取本步（3.0） | 149.33 | 0.5022 | 1.9018 | −3.0 |

表：同一个输入在三种 scale 下量化再还原的结果（整数舍入模拟，不是真实的 E4M3 间距）

逐格的算法，以第一行为例：$$0.5 \times 179.2 = 89.6$$，舍入成 90，$$90 / 179.2 = 0.5022$$；$$-3.0 \times 179.2 = -537.6$$，超出 −448，截成 −448，$$-448 / 179.2 = -2.5$$。

**说明**：

- 取历史最大时，−3.0 被截成 −2.5，误差 17%；取最近一步时 scale 更激进，1.9 和 −3.0 都被截到 ±1.6；
- 用本步 amax 时没有截断；
- 这一步结束后，3.0 被记进历史，下一步的 scale 变成 $$448 / 3.0 = 149.33$$。**delayed scaling 挡不住第一次出现的尖峰，只能在下一步改正**；历史取得长、取最大，是让 scale 保守一些，少被截断，代价是平时的数值用不满 448 的范围。

## 三、自己实现一个带 amax 历史的假 FP8 线性层

CPU 上没有 FP8 矩阵乘，这一章用上一节的「乘 scale、舍入、截断、除回」**模拟**量化：它只模拟缩放、舍入和饱和，不模拟 E4M3 的非均匀间距，矩阵乘也仍是 float32 的。要练的是状态：读、写、存。

### 1. 前向与状态更新

```python title="假 FP8 线性层：前向里读 scale、写 amax，一步结束时更新 scale"
FP8_MAX = 448.0

def fake_quant(t, scale):
    return torch.clamp(torch.round(t * scale), -FP8_MAX, FP8_MAX) / scale

class _FakeFP8Base(nn.Module):
    """两个量化点：第 0 列是输入，第 1 列是权重。"""

    def forward(self, x):
        # !ref q-read +1
        x_q = fake_quant(x, self.scale[0])
        w_q = fake_quant(self.weight, self.scale[1])
        y = F.linear(x_q, w_q)
        # !ref q-write +3
        if self.training:
            with torch.no_grad():
                self.amax_history[0, 0] = x.abs().max()
                self.amax_history[0, 1] = self.weight.abs().max()
        return y

    @torch.no_grad()
    def update_scale(self):
        # !ref q-amax +3
        if self.algo == "max":
            amax = self.amax_history.max(dim=0).values
        else:  # "most_recent"
            amax = self.amax_history[0].clone()
        # !ref q-scale +1
        ok = torch.isfinite(amax) & (amax > 0)
        self.scale.copy_(torch.where(ok, FP8_MAX / amax, self.scale))
        # !ref q-roll +1
        self.amax_history.copy_(torch.roll(self.amax_history, -1, 0))
        self.amax_history[0].zero_()
```

状态是两个张量：`scale` 形状 [2]，`amax_history` 形状 [历史长度, 2]，一列一个量化点。

**说明**：

- [前向读 scale](#q-read)：用的是上一步结束时算好的值，这一步的输入长什么样不影响它；
- [前向写 amax](#q-write)：这一步的 amax 写进历史的**第 0 行**。真实的 kernel 在转换的同时求 amax，这里单独算；
- [取 amax](#q-amax)：`"max"` 取整个历史每列的最大值（包括刚写进去的第 0 行），`"most_recent"` 只取第 0 行；
- [算 scale](#q-scale)：amax 是 0、inf 或 NaN 时保留旧的 scale；
- [滚动历史](#q-roll)：整体上移一行，第 0 行移到最后一行，然后把第 0 行清零留给下一步写。滚动前的第 1 行（最旧的一条）被覆盖掉；
- `forward` 和 `update_scale` 分开，是因为它们发生在不同的时刻：前向里只读 scale、只写第 0 行；scale 的更新要等这一步的前向全部结束。这个分工在第五章讲重计算时要用到。

拿上一章的数走一遍，历史长度取 4，只看输入这一列：

| 步 | 这一步用的 scale | 输入的 amax | 写入后、更新前的历史 | 更新后的 scale | 滚动后的历史 |
|---:|---:|---:|---|---:|---|
| 1 | 1 | 2.0 | [2.0, 0, 0, 0] | 224 | [0, 0, 0, 2.0] |
| 2 | 224 | 2.5 | [2.5, 0, 0, 2.0] | 179.2 | [0, 0, 2.0, 2.5] |
| 3 | 179.2 | 1.6 | [1.6, 0, 2.0, 2.5] | 179.2 | [0, 2.0, 2.5, 1.6] |
| 4 | 179.2 | 3.0 | [3.0, 2.0, 2.5, 1.6] | 149.33 | [0, 2.5, 1.6, 3.0] |

表：历史长度为 4、取最大时，amax 历史与 scale 逐步的变化（方括号里从左到右是第 0 行到第 3 行）

**说明**：

- **第 1 步用的 scale 是初值 1**：还没有任何历史。scale 为 1 时，绝对值小于 0.5 的数全被舍入成 0。状态丢了之后的第一步就是这个样子；
- 第 4 步用的 179.2 正是上一章手算的结果；这一步结束后，最旧的 2.0 被挤出去；
- 长度为 4 的历史里有一行永远留给「当前这一步」，所以 scale 看到的是当前步加之前 3 步。

下面的 `FakeFP8Linear` 是下一节给出的子类，只比基类多了创建权重和状态的几行。

```python title="逐步打印 scale 与历史"
layer = FakeFP8Linear(3, 1, history_len=4, algo="max")
steps = [
    torch.tensor([[2.0, 0.1, -0.3]]),
    torch.tensor([[-2.5, 1.0, 0.2]]),
    torch.tensor([[1.6, -0.4, 0.8]]),
    torch.tensor([[0.5, 1.9, -3.0]]),
]
for t, x in enumerate(steps, start=1):
    used = layer.scale[0].item()
    x_q = fake_quant(x, layer.scale[0])
    layer(x)
    layer.update_scale()
    print(f"step {t}: 用的 scale = {used:.4f}  输入量化后 = {x_q.flatten().tolist()}"
          f"  更新后 scale = {layer.scale[0].item():.4f}"
          f"  历史 = {layer.amax_history[:, 0].tolist()}")
```

在一台 Intel Mac、PyTorch 2.2.2（CPU）上的输出：

```text title="fake_fp8_linear.py 的输出（PyTorch 2.2.2，CPU，第 1 段）"
== 1. 手算例子 ==
step 1: 用的 scale = 1.0000  输入量化后 = [2.0, 0.0, -0.0]  更新后 scale = 224.0000  历史 = [0.0, 0.0, 0.0, 2.0]
step 2: 用的 scale = 224.0000  输入量化后 = [-2.0, 1.0, 0.2008928507566452]  更新后 scale = 179.2000  历史 = [0.0, 0.0, 2.0, 2.5]
step 3: 用的 scale = 179.2000  输入量化后 = [1.6015625, -0.4017857313156128, 0.7979910969734192]  更新后 scale = 179.2000  历史 = [0.0, 2.0, 2.5, 1.600000023841858]
step 4: 用的 scale = 179.2000  输入量化后 = [0.5022321343421936, 1.8973214626312256, -2.5]  更新后 scale = 149.3333  历史 = [0.0, 2.5, 1.600000023841858, 3.0]
```

**说明**：

- 每步「用的 scale」「更新后 scale」「历史」和上表逐格一致。`1.600000023841858` 是 1.6 存成 float32 再打印出来的值，`149.3333` 是 448 / 3.0；
- 第 1 步 scale 是 1，0.1 和 −0.3 被舍入成 0；
- 第 2 步用的 224 是按第 1 步的 amax 2.0 定的，这一步的 −2.5 超出范围，被截成 −2.0；
- 第 4 步量化后的 `[0.5022, 1.8973, -2.5]` 就是上一章手算表的第一行。

### 2. 状态存成 buffer

`nn.Module` 里的张量有三种身份：[`Parameter`](# "tip: 会被优化器更新的张量，模块的 parameters 和 state_dict 都会列出它。")、buffer、普通属性。buffer 是「不被优化器更新、但属于模块状态」的张量：用 `register_buffer` 登记后，它会出现在 `state_dict()` 里，随 `.to(device)` 一起搬到别的设备上。三者的区别见[《PyTorch 深度实践（04）：nn.Module——登记、遍历与调用》](/pytorch-nn-module-registration-traversal-and-call.html#3-parameterbuffer-与普通属性)。scale 和 amax 历史正是这种东西：

```python title="FakeFP8Linear：状态登记成 buffer"
class FakeFP8Linear(_FakeFP8Base):
    def __init__(self, in_features, out_features, history_len=4, algo="max"):
        super().__init__()
        self.algo = algo
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.5)
        self.register_buffer("scale", torch.ones(2))
        self.register_buffer("amax_history", torch.zeros(history_len, 2))
```

`state_dict()` 的键是 `weight`、`scale`、`amax_history` 三个。验证「保存再加载后，下一步的输出一致」：

```python title="状态进 checkpoint：恢复全部状态与只恢复权重的对比"
def run_steps(layer, xs):
    for x in xs:
        layer(x)
        layer.update_scale()

def checkpoint_demo(cls, xs):
    torch.manual_seed(0)
    layer_a = cls(8, 4)
    run_steps(layer_a, xs[:3])                         # 走 3 步
    sd = roundtrip(layer_a.state_dict())               # 存、读
    print("state_dict 的键：", list(sd.keys()))

    layer_b = cls(8, 4)
    layer_b.load_state_dict(sd)                        # 恢复全部状态
    layer_c = cls(8, 4)
    missing = layer_c.load_state_dict({"weight": sd["weight"]}, strict=False)
    print("只读权重时缺的键：", missing.missing_keys)   # 只恢复权重

    y_a = layer_a(xs[3])
    y_b = layer_b(xs[3])
    y_c = layer_c(xs[3])
    print("第 4 步用的 scale：a =", layer_a.scale.tolist(), " c =", layer_c.scale.tolist())
    print(f"恢复了状态，第 4 步输出与不中断的差：{(y_a - y_b).abs().max().item():.3e}")
    print(f"只恢复权重，第 4 步输出与不中断的差：{(y_a - y_c).abs().max().item():.3e}")

torch.manual_seed(1)
base_x = torch.randn(2, 8)
xs = [base_x * s for s in (1.0, 2.0, 0.5, 3.0)]      # 四步的输入，幅度不同
checkpoint_demo(FakeFP8Linear, xs)
```

```text title="fake_fp8_linear.py 的输出（PyTorch 2.2.2，CPU，第 2 段）"
== 2. 状态注册成 buffer ==
state_dict 的键： ['weight', 'scale', 'amax_history']
只读权重时缺的键： ['scale', 'amax_history']
第 4 步用的 scale：a = [132.77114868164062, 423.5967102050781]  c = [1.0, 1.0]
恢复了状态，第 4 步输出与不中断的差：0.000e+00
只恢复权重，第 4 步输出与不中断的差：4.559e+00
```

恢复了全部状态的 `layer_b`，第 4 步的输出和不中断的 `layer_a` 逐位相同。`layer_c` 只拿到了权重，两个 scale 都是初值 1（`layer_a` 用的是 132.77 和 423.60），第 4 步的前向相当于上表的第 1 步，输出最大差 4.56。`strict=False` 时 `load_state_dict` 不报错，缺了哪些键只写在返回值的 `missing_keys` 里：**不看返回值，状态丢了也不会知道**。

### 3. 状态经 get_extra_state 进 state_dict

buffer 要求模块构造时就知道状态的形状。有的状态做不到：它的形状取决于运行时才定的配置，或者根本不是一个张量。PyTorch 为这种情况留了一对钩子：模块实现 `get_extra_state()`，返回值会以 `<模块路径>._extra_state` 为键放进 `state_dict`；加载时 `load_state_dict` 把这一项交给 `set_extra_state()`。

```python title="FakeFP8LinearExtra：状态是普通属性，经 extra state 进 state_dict"
class FakeFP8LinearExtra(_FakeFP8Base):
    def __init__(self, in_features, out_features, history_len=4, algo="max"):
        super().__init__()
        self.algo = algo
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.5)
        # !ref x-plain +1
        self.scale = torch.ones(2)
        self.amax_history = torch.zeros(history_len, 2)

    # !ref x-get +5
    def get_extra_state(self):
        return {
            "algo": self.algo,
            "scale": self.scale.clone(),
            "amax_history": self.amax_history.clone(),
        }

    # !ref x-set +3
    def set_extra_state(self, state):
        self.algo = state["algo"]
        self.scale = state["scale"].clone()
        self.amax_history = state["amax_history"].clone()
```

把上一节的 `checkpoint_demo` 换成这个类再跑一遍（`checkpoint_demo(FakeFP8LinearExtra, xs)`）：

```text title="fake_fp8_linear.py 的输出（PyTorch 2.2.2，CPU，第 3 段）"
== 3. 状态经 get_extra_state 进 state_dict ==
state_dict 的键： ['weight', '_extra_state']
只读权重时缺的键： ['_extra_state']
第 4 步用的 scale：a = [132.77114868164062, 423.5967102050781]  c = [1.0, 1.0]
恢复了状态，第 4 步输出与不中断的差：0.000e+00
只恢复权重，第 4 步输出与不中断的差：4.559e+00
```

**说明**：

- [普通属性](#x-plain)：`state_dict()`、`.to(device)` 都看不到它们，要自己管；
- [`get_extra_state`](#x-get) 可以返回任何能序列化的对象，这里连配置 `algo` 一起存。`state_dict()` 的键变成 `weight` 和 `_extra_state` 两个，只读权重时缺的也就是 `_extra_state` 这一个键。种子和输入与上一节相同，所以后三行的数和 buffer 版一样；
- [`set_extra_state`](#x-set) 直接换掉属性，所以加载的历史长度可以和构造时不同，buffer 做不到这一点（形状不符会报错）；
- 两种存法怎么选：

| 项 | buffer | extra state |
|---|---|---|
| 形状 | 构造时确定，加载时检查 | 加载时才定也行 |
| 能存什么 | 张量 | 任何能序列化的对象 |
| `.to(device)`、`.half()` | 自动跟着走 | 不跟，自己处理 |
| 加载时的设备 | `load_state_dict` 把值拷进已有的 buffer，设备不变 | 交给 `set_extra_state`，自己负责搬到对的设备上 |
| 只认张量的工具（重分片、safetensors 等） | 能处理 | 返回的不是张量时处理不了 |

表：模块状态存成 buffer 与经 extra state 保存的差别

## 四、Transformer Engine 的 delayed scaling 实现

### 1. fp8_meta：状态的数据结构

TE 的每个模块（`Linear`、`LayerNormLinear` 等，基类是 `transformer_engine/pytorch/module/base.py` 的 `TransformerEngineBaseModule`）有一个普通的 Python 字典 `self.fp8_meta`。用 delayed scaling 时里面有两份 `DelayedScalingRecipeState`，一份管前向，一份管反向：

```python title="transformer_engine/pytorch/quantization.py：DelayedScalingRecipeState.__init__（v2.18，节选）"
self.scale = torch.ones(num_quantizers, dtype=torch.float32, device=device)
self.amax_history = torch.zeros(
    recipe.amax_history_len,
    num_quantizers,
    dtype=torch.float32,
    device=device,
)
```

`num_quantizers` 由 `set_meta_tensor` 定：每个矩阵乘在前向有 3 个量化点（输入、权重、输出），反向有 2 个（输出的梯度、输入的梯度）。只有一个矩阵乘的 `Linear`，历史长度 1024 时：

| 字段 | 形状与类型 | 大小 | 含义 |
|---|---|---:|---|
| `fp8_meta["scaling_fwd"].scale` | [3] float32 | 12 B | 输入、权重、输出各一个 scale，初值全 1 |
| `fp8_meta["scaling_fwd"].amax_history` | [1024, 3] float32 | 12 KiB | 三个量化点最近的 amax，初值全 0 |
| `fp8_meta["scaling_bwd"].scale` | [2] float32 | 8 B | 输出的梯度、输入的梯度各一个 |
| `fp8_meta["scaling_bwd"].amax_history` | [1024, 2] float32 | 8 KiB | 同上 |
| `fp8_meta["recipe"]` | `DelayedScaling` 对象 | — | 配方：格式、历史长度、取法、margin、是否归约 |
| `fp8_meta["fp8_group"]` | 进程组 | — | 多卡时在哪一组里归约 amax |

表：一个 TE Linear 模块在 delayed scaling 下的 fp8_meta（v2.18，amax_history_len = 1024）

这些张量被三处同时引用，不复制：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：TE 里 delayed scaling 的状态张量被模块、量化器、全局缓冲三处引用（v2.18）
flowchart TB
    M["<b>模块的 fp8_meta 字典</b><br/>• scaling_fwd、scaling_bwd：两份 DelayedScalingRecipeState<br/>• recipe、fp8_group<br/>• 另有若干标量：num_gemms、fp8_checkpoint 等"]
    S["<b>DelayedScalingRecipeState（前向那份）</b><br/>• scale：#91;3#93; float32<br/>• amax_history：#91;1024, 3#93; float32"]
    Q["<b>3 个 Float8Quantizer</b><br/>• 第 i 个拿着 scale#91;i#93;<br/>• 和 amax_history#91;0#93;#91;i#93;：第 0 行的一格"]
    G["<b>FP8GlobalStateManager 的全局缓冲</b><br/>• global_amax_buffer：各模块的 amax_history#91;0#93;<br/>• global_amax_history_buffer：各模块的 amax_history<br/>• global_scale_buffer：各模块的 scale"]
    K["<b>量化 kernel</b><br/>• 读 scale，转成 FP8<br/>• 同时把这个张量的 amax 写进量化器拿着的那一格"]
    U["<b>一步结束时的更新 kernel</b><br/>• 对全局缓冲里所有模块一次做完<br/>• 取 amax、算 scale、滚动历史"]
    M -- "持有" --> S
    S -- "make_quantizers 建出，共享张量" --> Q
    M -- "prepare_forward 时登记一次" --> G
    Q -- "前向、反向里每次量化" --> K
    G -- "退出 autocast 或反向结束时" --> U
```

**说明**：

- 量化器拿到的 amax 是 `amax_history[0][i]` 这一格的视图。量化 kernel（`transformer_engine/common/util/vectorized_pointwise.h`）在逐元素转换时顺带求最大值，用原子操作 `atomicMaxFloat` 写进这一格。所以 delayed scaling 的量化只读一遍张量；
- current scaling 的量化器（`Float8CurrentScalingQuantizer`）在 C++ 里依次做：`nvte_compute_amax_with_config` 求 amax，需要时在进程组里做一次取最大的 [all-reduce](# "tip: 一种集合通信：组里每个进程出一个同形状的张量，逐元素归约（求和、取最大等）后每个进程都拿到同一个结果。")，`nvte_compute_scale_from_amax` 算 scale，最后才 `nvte_quantize_v2` 转换。它对应的 `Float8CurrentScalingRecipeState` 没有 `scale` 和 `amax_history` 这两个字段，文档字符串写的是不需要状态（第八章第 2 节）；
- 全局缓冲把所有模块的状态张量按「前向 / 反向 + 配方 + 进程组」分组收在一起，更新时不用逐模块调用；
- **这些张量不是在模块构造时建的**。`fp8_meta` 在 `__init__` 里只有 `fp8_checkpoint`、`fp8_group` 两项，`scaling_fwd`、`scaling_bwd` 要到第一次在 FP8 上下文里前向（`prepare_forward` 调 `init_fp8_metadata`）才建，因为形状取决于那时的配方。这就是 TE 不用 buffer 而用 extra state 的原因。

历史的更新规则和上一章的 `update_scale` 相同，TE 的 Python 版本：

```python title="transformer_engine/pytorch/quantization.py：历史滚动与 scale 的计算（v2.18，节选）"
def _update_amax_history(amax_history: torch.Tensor) -> torch.Tensor:
    """Update amax history and set next amax to zero."""
    if amax_history.shape[0] > 1:
        new_amax_history = torch.roll(amax_history, -1, 0)
        amax_history.copy_(new_amax_history)
    amax_history[0].fill_(0.0)
    return amax_history
...
    if amax_compute_algo == "max":
        amax = torch.max(amax_history, dim=0).values
    else:  # amax_compute_algo == "most_recent"
        amax = amax_history[0].clone()
...
    sf = (fp8_max / amax) / (2**margin)
    sf = torch.where(amax > 0.0, sf, scale)
    sf = torch.where(torch.isfinite(amax), sf, scale)
    sf = torch.where(torch.isinf(sf), torch.full_like(sf, _fp32_max), sf)
    scale.copy_(sf)
```

节选取自 `_update_amax_history`、`_default_get_amax_and_update_history`、`_default_sf_compute` 三个函数。

**说明**：

- `fp8_max` 按格式取：E4M3 是 448，E5M2 是 57344。`Format.HYBRID`（`DelayedScaling` 的默认值）前向用 E4M3、反向用 E5M2：梯度的数值范围跨度大，用指数位多的那种；
- `margin` 默认 0，每加 1，scale 减半，给尖峰多留一倍余量；
- 默认走的不是这段 Python，而是一个 CUDA kernel（`transformer_engine/common/recipe/delayed_scaling.cu`），一次启动更新全局缓冲里的所有模块，规则相同。设环境变量 `NVTE_UNFUSED_FP8_UPDATE=1`，或者 amax 的取法、scale 的算法传的是自定义函数时，才逐模块走 Python。

### 2. 一步里什么时候读、什么时候写

```mermaid
%% 图：delayed scaling 的状态在一步训练里的读写顺序（TE v2.18，一个 Linear 模块，不开重计算）
sequenceDiagram
    participant L as 训练循环
    participant M as Linear 模块
    participant S as scale 与 amax_history
    participant G as FP8GlobalStateManager
    participant R as 同组的其他 rank
    L->>G: 进入 autocast，登记配方和归约用的进程组
    L->>M: 前向
    M->>G: prepare_forward 把状态张量登记进全局缓冲（每个模块只登记一次）
    M->>S: 读 scale_fwd，量化输入和权重
    M->>S: 写 amax_history_fwd 的第 0 行
    L->>G: 退出 autocast
    G->>R: 所有模块的第 0 行拼成一个张量，一次 all-reduce 取最大
    G->>S: 一次 kernel 启动更新全部模块的 scale_fwd，滚动历史
    L->>M: 反向
    M->>S: 读 scale_bwd，写 amax_history_bwd 的第 0 行
    M->>G: 前向时排第一的 FP8 模块，反向结束时触发
    G->>R: 反向的 amax 同样归约一次
    G->>S: 更新全部模块的 scale_bwd，滚动历史
    L->>L: 优化器更新参数
```

**说明**：

- **前向只读 `scale_fwd`、只写历史的第 0 行；scale 的更新发生在退出 [autocast](# "tip: TE 的上下文管理器，包住的那段前向使用 FP8。Megatron-LM 调用的是同一功能的 fp8_autocast。") 的时候**（`FP8GlobalStateManager.autocast_exit` 调 `reduce_and_update_fp8_tensors(forward=True)`）。所以同一步里所有模块用的都是上一步留下的 scale；
- 退出时要同时满足几个条件才更新，其中两条是：这是最外层的 autocast，且当时在记录梯度（`torch.is_grad_enabled()`）。在 `torch.no_grad()` 下做验证不会动训练的 scale；
- 反向那一份由「前向时排第一的 FP8 模块」触发：它在反向里最后一个执行，它的 `backward` 结束时调用 `reduce_and_update_fp8_tensors(forward=False)`；
- 所有模块的 amax 先 `torch.cat` 成一个张量再归约，所以**一步的前向只多一次 all-reduce，反向一次**，和层数无关。

### 3. 状态怎样进 checkpoint

```python title="transformer_engine/pytorch/module/base.py：TransformerEngineBaseModule.get_extra_state（v2.18，节选）"
def get_extra_state(self) -> torch.Tensor:
    """Save before checkpointing."""
    ...
    # Store FP8 state if needed
    state = None
    # !ref te-empty +6
    fp8_checkpoint = self.fp8_meta["fp8_checkpoint"] or self.fp8 or self.fp8_calibration
    if not fp8_checkpoint:
        return torch.empty(0, dtype=torch.uint8)

    recipe = self.fp8_meta["recipe"]
    if is_stateless_recipe(recipe):
        return torch.empty(0, dtype=torch.uint8)

    # Copy tensors to CPU and store
    state = {}
    state["recipe"] = recipe
    if _has_delayed_scaling_state(self.fp8_meta):
        # !ref te-four +3
        state["scale_fwd"] = to_cpu(self.fp8_meta["scaling_fwd"].scale)
        state["amax_history_fwd"] = to_cpu(self.fp8_meta["scaling_fwd"].amax_history)
        state["scale_bwd"] = to_cpu(self.fp8_meta["scaling_bwd"].scale)
        state["amax_history_bwd"] = to_cpu(self.fp8_meta["scaling_bwd"].amax_history)

    # Store other pickelable values
    extra = {}
    for k, v in self.fp8_meta.items():
        if k != "buffer_index_and_autocast_key" and isinstance(
            v, (bool, int, float, str, tuple, list)
        ):
            extra[k] = v
    state["extra_fp8_variables"] = extra

    # !ref te-pickle +4
    # Serialize state into byte tensor
    torch.cuda.synchronize()
    state_serialized = bytearray(pickle.dumps(state))
    state_serialized = torch.frombuffer(state_serialized, dtype=torch.uint8)
    return state_serialized
```

节选省略了开头一段说明为什么这样实现的注释和 `to_cpu` 的定义。

**说明**：

- [没开 FP8，或者配方没有状态](#te-empty)（current scaling 等）时，返回一个空的 `uint8` 张量；
- [四个张量](#te-four)先复制到 CPU；
- 连同配方对象和字典里的标量，[pickle 成字节，包成一个一维的 `uint8` 张量](#te-pickle)。所以 `state_dict` 里每个 TE 模块多一个键 `<模块路径>._extra_state`，值是一个 `uint8` 张量，和权重并列；
- 为什么不直接返回字典，省略的那段注释给了三条理由：PyTorch 对非张量的 extra state 不保证兼容（导出 ONNX 时出过问题）；extra state 不像普通的 state dict 那样在加载时重映射设备，放在 GPU 上可能加载到错的卡；小张量很多，逐个从 GPU 拷回 CPU 开销大。这正是上一章那张表最后两行的问题，TE 的解法是把一切伪装成一个 CPU 上的张量。

`set_extra_state` 反过来：拆包，按存下来的配方先把 `fp8_meta` 的张量建出来（`init_fp8_meta_tensors`），再把四个张量拷进去。加载时有两处要知道：

1. **空的 `_extra_state` 被静默跳过**。`state.numel() == 0` 时直接返回，scale 留在全 1、历史留在全 0。从一个没开 FP8 的 checkpoint 接着做 FP8 训练，就是这种情况；
2. **有状态的 `_extra_state` 默认拒绝加载**。pickle 反序列化可能执行任意代码。v2.18 的 `transformer_engine/pytorch/_extra_state.py` 先不执行地扫一遍 pickle 的内容，认出是 delayed scaling 的状态时，除非设了环境变量 `NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1`，否则抛 `RuntimeError`，消息以「Refusing to load pickled Transformer Engine extra state for」开头，后面跟模块的类名。确认 checkpoint 来源可信后再设这个变量。

### 4. Megatron-LM 怎样用它

Megatron-LM 的线性层在打开 FP8 时就是 TE 的模块，它自己做四件事：

| 事 | 位置（core_v0.18.0） | 做法 |
|---|---|---|
| 把配置变成配方 | `megatron/core/fp8_utils.py` 的 `get_fp8_recipe` | `fp8_recipe="delayed"`（默认）建 `TEDelayedScaling`，传入 `fp8_margin`、`fp8_amax_history_len`、`fp8_amax_compute_algo`<br/>`"tensorwise"` 建 `Float8CurrentScaling` |
| 包住前向 | 同一文件的 `get_fp8_context` | `fp8_autocast(enabled=True, fp8_recipe=..., fp8_group=...)`，`fp8_group` 来自 `parallel_state.get_amax_reduction_group` |
| 重计算 | `megatron/core/recompute.py` | 配置了 `fp8` 时用 TE 的 `checkpoint`（经 `te_checkpoint`），否则用自己的 `tensor_parallel.checkpoint` |
| 存 checkpoint | `megatron/core/transformer/utils.py` 的 `make_sharded_tensors_for_checkpoint` | 键以 `_extra_state` 结尾的项包成 `ShardedObject`，其余包成 `ShardedTensor` |

表：Megatron-LM 使用 TE delayed scaling 的四个接点

**说明**：

- `TransformerConfig` 的默认值是 `fp8_amax_history_len = 1`、`fp8_amax_compute_algo = "most_recent"`：历史只有一行，下一步的 scale 就是 448 除以这一步的 amax。TE 的 `DelayedScaling` 自己的默认值是 1024 和 `"max"`，Megatron-LM 仓库里的 Llama 3 8B FP8 示例脚本（`examples/llama/train_llama3_8b_h100_fp8.sh`）用 `--fp8-amax-history-len 1024 --fp8-amax-compute-algo max` 改回了这组值；
- `fp8`（命令行 `--fp8-format`）默认是 `None`，不设就不走 FP8；
- 一个模块的 `_extra_state` 是一个 `ShardedObject`：它按对象整体保存，不像 `ShardedTensor` 那样带着沿哪一维、怎样切分的信息。

## 五、跨步状态带来的约束

### 1. 重计算：第二遍前向要用第一遍的状态

[激活重计算](# "tip: 前向时不保存一段网络的中间激活，反向到这一段时把前向再跑一遍。用时间换显存。PyTorch 里是 torch.utils.checkpoint。")把一段前向跑两遍：第一遍在正常前向里，不保存中间结果；第二遍在反向里，重新算出中间结果供求导用。两遍必须算出同样的数，否则梯度对应的就不是第一遍那个前向。

对 delayed scaling，两遍之间隔着一次状态更新：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：重计算时 delayed scaling 的状态在两遍前向之间的暂存、换回与恢复（TE v2.18）
flowchart TB
    A["<b>第一遍前向之前</b><br/>• 复制 amax_history_fwd 和 scale_fwd，放进一个队列"]
    B["<b>第一遍前向</b><br/>• 用 scale 量化，写历史第 0 行"]
    C["<b>退出 autocast</b><br/>• scale 更新成新值，历史滚动"]
    D["<b>反向里，第二遍前向之前</b><br/>• 把更新后的值另存到 fp8_meta<br/>• 从队列取出第一遍之前的副本，写回"]
    E["<b>第二遍前向</b><br/>• 用的 scale 和第一遍相同，输出相同"]
    F["<b>第二遍前向结束</b><br/>• 把更新后的值写回去"]
    A --> B --> C --> D --> E --> F
```

三个动作在 `FP8GlobalStateManager` 里各是一个方法，由模块基类调用：

| 时刻 | 调用点 | 方法 |
|---|---|---|
| 第一遍前向之前 | `prepare_forward`，条件是训练模式且处在重计算区域里 | `copy_forward_fp8_meta_tensors_for_recompute` |
| 第二遍前向之前 | `prepare_forward`，条件是 `in_fp8_activation_recompute_phase()` | `get_old_fp8_meta_tensors_for_recompute` |
| 第二遍前向结束 | `end_forward` | `restore_fp8_meta_tensors` |

表：TE 在重计算时暂存与恢复 delayed scaling 状态的三个调用点（v2.18）

**说明**：

- 暂存的只是前向的那一份（`scaling_fwd`）。反向的量化点在重算的前向里不出现；
- 第二遍前向也会往历史第 0 行写 amax，但写的是换回来的副本，随后被更新后的值覆盖，**历史不会被同一步的 amax 记两次**；
- 「现在是不是第二遍」由 TE 的 `checkpoint`（`transformer_engine/pytorch/distributed.py`）用 `activation_recompute_forward` 这个上下文管理器标记。PyTorch 自带的 `torch.utils.checkpoint` 不知道这回事，这就是 Megatron-LM 在 FP8 时必须换用 TE 的 `checkpoint` 的原因。

第三章的假 FP8 层也能复现这个问题：

```python title="重计算：不暂存时两遍前向不一致，暂存并换回后一致"
torch.manual_seed(0)
base = FakeFP8Linear(8, 4)
run_steps(base, xs[:3])
x = xs[3]

wrong = copy.deepcopy(base)
y1 = wrong(x)               # 第一遍前向
wrong.update_scale()        # 前向结束，scale 已更新
y2 = wrong(x)               # 反向里重算：用的是新 scale
print(f"不暂存：两遍前向输出的最大差 = {(y1 - y2).abs().max().item():.3e}")

right = copy.deepcopy(base)
stash = (right.scale.clone(), right.amax_history.clone())      # 第一遍前向之前
y1 = right(x)
right.update_scale()
updated = (right.scale.clone(), right.amax_history.clone())
right.scale.copy_(stash[0])                                    # 重算之前换回
right.amax_history.copy_(stash[1])
y2 = right(x)
right.scale.copy_(updated[0])                                  # 重算之后恢复
right.amax_history.copy_(updated[1])
print(f"暂存并换回：两遍前向输出的最大差 = {(y1 - y2).abs().max().item():.3e}")
print("重算之后的 scale 与不重算时一致：", torch.equal(right.scale, wrong.scale))
```

```text title="fake_fp8_linear.py 的输出（PyTorch 2.2.2，CPU，第 4 段）"
== 4. 重计算 ==
不暂存：两遍前向输出的最大差 = 2.520e+00
暂存并换回：两遍前向输出的最大差 = 0.000e+00
重算之后的 scale 与不重算时一致： True
```

不暂存时两遍前向的输出最大差 2.52；暂存并换回后逐位相同，重算结束时的 scale 也和不重算时一样，是更新后的值。四步的输入是同一个随机张量分别乘 1.0、2.0、0.5、3.0。第 4 步的 amax 是历史最大值的 1.5 倍，第一遍之后输入的 scale 一定变成之前的三分之二，不暂存时第二遍用的就是另一个 scale。

优化器状态没有这个问题：优化器不在前向里，重计算不会重放它（[《融合优化器》的「重计算与多卡」](/fused-optimizer-operators.html#1-重计算与多卡)）。

### 2. 多卡：amax 要不要跨 rank 归约

[张量并行](# "tip: Tensor Parallelism，简称 TP：把一个权重矩阵按行或按列切到几张卡上，各算一部分再通信合并。")时，一个逻辑上的权重或激活切在几张卡上。每张卡只看得到自己那一片的 amax：

| 卡 | 本地 amax | 各用各的 scale | 归约后的 amax | 归约后的 scale |
|---|---:|---:|---:|---:|
| rank 0 | 2.5 | 179.2 | 4.0 | 112 |
| rank 1 | 4.0 | 112 | 4.0 | 112 |

表：同一个张量切在两张卡上时，归约与不归约 amax 得到的 scale

TE 的做法是配方上的开关 `reduce_amax`，默认打开。`reduce_and_update_fp8_tensors` 里：

```python title="transformer_engine/pytorch/quantization.py：reduce_and_update_fp8_tensors（v2.18，节选）"
# Retrieve autocast specific args and concat amaxes.
recipe, group = qstate.autocast_arguments[autocast_key]
contiguous_amax = torch.cat(amax_buffer)

# Reduction.
if (
    recipe.reduce_amax
    and torch.distributed.is_initialized()
    and torch.distributed.get_world_size(group=group) > 1
):
    cls.reduce_tensor_across_group_op_max(contiguous_amax, group)
```

`reduce_tensor_across_group_op_max` 就是一次 `torch.distributed.all_reduce(..., op=ReduceOp.MAX)`。

**说明**：

- 归约之后，组里每张卡的 amax 历史和 scale 完全相同，状态变成「全组一份」；
- 在哪个组里归约由调用方传。Megatron-LM 默认传的是张量并行 × 数据并行（含上下文并行）的组，打开 `tp_only_amax_red` 时只在张量并行（含上下文并行）的组里归约；
- [序列并行](# "tip: Sequence Parallelism：在张量并行的基础上，把归一化等逐 token 的运算沿序列维切到各卡上；进线性层之前要 all-gather 拼回完整的输入。")时必须归约：`prepare_forward` 里有一条断言，`sequence_parallel` 为真而 `reduce_amax` 为假（且不是自定义配方）时直接报错，消息是「Amax reduction across tensor parallel group is necessary when using sequence parallelism with FP8.」；
- 关掉 `reduce_amax`，每张卡维护自己的 amax 和 scale。配方的文档写明了后果：要让 checkpoint 前后数值一致，**所有 rank 都得保存自己的那一份状态**。打开时存一份就够；
- TE 的 autocast 文档还有一条限制：`reduce_amax` 打开时，同一个模块在一个 autocast 区域里不能被调用超过一次。归约在退出 autocast 时才做，同一个模块调两次，后一次的 amax 会在归约之前盖掉前一次的。

优化器状态在多卡下没有「归约」的问题，它跟着参数切分，见[《融合优化器》的「重计算与多卡」](/fused-optimizer-operators.html#1-重计算与多卡)。

### 3. CUDA Graph 与编译

[CUDA Graph](# "tip: 把一串 kernel 启动录下来，之后整串一次回放，省掉每次启动的 CPU 开销。回放的是录制时的 kernel 和参数地址，Python 代码不再执行。") 回放时 Python 代码不执行，只有录下来的 kernel 在跑。跨步状态要活过回放，必须满足两条：状态在 GPU 上、地址不变；更新它的操作要么是录进去的 kernel，要么放在回放之外。

delayed scaling 的状态两条都满足：

- scale 与 amax 历史本来就是 GPU 上地址固定的张量，量化 kernel 读写它们；
- 登记进全局缓冲、amax 归约、scale 更新都放在回放之外：TE 的 `make_graphed_callables` 在每次回放前登记，反向回放结束后调 `reduce_and_update_fp8_tensors(forward=False)`；录制期间的 autocast 退出时不做更新。

优化器的步数要怎样处理，见[《融合优化器》的「CUDA Graph 与 capturable」](/fused-optimizer-operators.html#2-cuda-graph-与-capturable)。

**说明**：

- 图里的量化 kernel 每次读同一个地址上的 scale；scale 的值在两次回放之间被改掉，图不用重录；
- `torch.compile` 这边，TE 把全局的 FP8 状态收在一个对象实例上（`FP8GlobalState`），类的文档字符串写了原因：往类上写属性的做法，`torch.compile` 在整图模式下无法追踪。不过 v2.18 在编译时遇到 `DelayedScaling` 会直接抛错（`check_recipe_support`：「DelayedScaling is not supported under torch.compile. Please use other recipes instead.」），要编译就得换别的 recipe（第九章）；
- CUDA Graph 对算子的一般要求见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

### 4. 推理侧为什么没有这些约束

推理算子也用 FP8，也有 scale，但它的 scale 是**加载时定死的**：权重的 scale 在离线量化时算好，随 checkpoint 一起读进来；激活的 scale 要么也是离线校准出来的常数，要么每次前向按当前的张量现算，算完就丢。两种情况都没有「这一步写、下一步读」的东西，见本系列[《低比特线性层》](/low-bit-linear-layer-operators.html)。

所以上面三条在推理侧都不成立：

- 没有东西每步在变，也就不用为它存 checkpoint；
- 推理不做反向，没有重计算；
- 各卡的 scale 来自同一个文件，天然一致，不用归约。

推理侧跨步的状态是另一样东西：KV cache。它和这两类训练状态的区别放在第十一章的对照表里。

### 5. 其他有状态的算子

同一类的算子在训练里还有几个，都是「前向里读、每步更新、要进 checkpoint」：

- **BatchNorm 的滑动统计量**。`running_mean`、`running_var` 是每步用当前批的均值和方差做滑动平均得到的，推理时用它们代替批统计量。PyTorch 把它们和 `num_batches_tracked` 一起登记成 buffer（`torch/nn/modules/batchnorm.py`）；
- **EMA**（Exponential Moving Average，参数的指数滑动平均）。每步把当前参数按一个衰减系数并进一份影子参数，评测和发布用影子参数。状态和模型一样大。PyTorch 的 `torch.optim.swa_utils.AveragedModel` 把影子参数存成一份模型的深拷贝（`self.module`），另有一个 buffer `n_averaged` 记平均过几次；
- **量化感知训练的 observer**。训练时在每个量化点记录见过的最小值、最大值（或直方图），用来定量化参数。`torch.ao.quantization.observer.MinMaxObserver` 把 `min_val`、`max_val` 登记成 buffer。它和 delayed scaling 的 amax 历史是同一件事的两种写法。

它们都要回答同样的四个问题。BatchNorm 的滑动统计量还有和 delayed scaling 一样的多卡问题：各卡各算各的批统计，还是先同步再算。

## 六、不带跨步状态的三种 scale 算什么

### 1. 四种 recipe 的 scale 各从哪来

第二章的两种定法都是「一个张量一个 scale」。TE v2.18 的 `transformer_engine/common/recipe/__init__.py` 里，FP8 训练的 recipe 有四个类；另有一个 4 bit 的 `NVFP4BlockScaling`，和一个由用户自己提供量化器的 `CustomRecipe`。

| recipe 类 | scale 从哪来 | 粒度 | scale 的格式 | 跨步状态 | 默认的 FP8 格式 |
|---|---|---|---|---|---|
| `DelayedScaling` | 前面若干步的 amax（历史长度默认 1024，默认取最大） | 整个张量 | FP32 | 有：`scale` 与 `amax_history` | `HYBRID`（前向 E4M3、反向 E5M2） |
| `Float8CurrentScaling` | 这一步、这个张量的 amax | 整个张量 | FP32；设 `NVTE_FP8_CURRENT_SCALING_POWER_2_SCALES=1` 时取 2 的整数次幂 | 无 | `HYBRID` |
| `Float8BlockScaling` | 这一步、这一块的 amax | 1×128 或 128×128；默认激活和梯度 1×128，权重 128×128 | FP32，默认取 2 的整数次幂；设 `NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1` 时不取 | 无 | `E4M3` |
| `MXFP8BlockScaling` | 这一步、这一块的 amax | 1×32 | E8M0：8 位指数、0 位尾数，只能表示 2 的整数次幂 | 无 | `E4M3` |

表：TE v2.18 的四种 FP8 recipe

**说明**：

- 128 这个块长不在 recipe 类里，在量化器 `Float8BlockQuantizer.__init__`：`self.block_len = 128`。recipe 里的是方向：`x_block_scaling_dim = 1`、`w_block_scaling_dim = 2`、`grad_block_scaling_dim = 1`，`__post_init__` 要求三者里至多一个是 2，否则断言失败（「2D by 2D block gemm not supported.」）；
- 32 是 `transformer_engine/pytorch/constants.py` 里的 `MXFP8_BLOCK_SCALING_SIZE = 32`。`MXFP8BlockScaling` 的文档字符串：「Each group of 32 consecutive values is scaled together using their own scaling factor. The type of the scaling factor is E8M0 (8 bits of exponent, 0 bits of mantissa), equivalent to scaling by a power of 2.」；
- 「无跨步状态」的依据：`transformer_engine/pytorch/quantization.py` 里 `Float8CurrentScalingRecipeState`、`MXFP8BlockScalingRecipeState`、`Float8BlockScalingRecipeState` 的文档字符串都写着不需要状态（does not require state），构造时一个张量也不建；
- 后两种默认前向、反向都用 E4M3。TE 文档 `docs/features/low_precision_training/fp8_blockwise_scaling/fp8_blockwise_scaling.rst` 给的理由：「with multiple scaling factors per tensor the dynamic range requirement is lowered, so E4M3 is usually sufficient」。一个张量有多个 scale 时，每个 scale 只需覆盖一块的数值范围，梯度不必再用指数位多的 E5M2；
- `NVFP4BlockScaling` 是两级：每 16 个元素一个 E4M3 的 scale，外加整个张量一个 FP32 的 scale，两级都取自这一步，也没有跨步状态。本文只讲 FP8 的四种；4 bit 格式的打包见[《低比特线性层》](/low-bit-linear-layer-operators.html#8-微缩放格式mxfp4nvfp4mxfp8mxfp6)。

一次量化里，scale 是怎样得到的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：四种 recipe 在一次量化里怎样得到 scale（TE v2.18）
flowchart TB
    subgraph SD["delayed scaling"]
        direction TB
        D1["<b>读上一步定好的 scale</b><br/>• 不读张量"]
        D2["<b>转换，顺带求 amax</b><br/>• 张量读一遍<br/>• amax 写进历史第 0 行"]
        D3["<b>一步结束时</b><br/>• 归约 amax、更新 scale<br/>• 滚动历史"]
        D1 --> D2 --> D3
        D3 -. "状态留到下一步" .-> D1
    end
    subgraph SC["current scaling"]
        direction TB
        C1["<b>求整个张量的 amax</b><br/>• 张量读第一遍"]
        C2["<b>序列并行时归约 amax</b><br/>• 组内 all-reduce 取最大"]
        C3["<b>算 scale，转换</b><br/>• 张量读第二遍"]
        C1 --> C2 --> C3
    end
    subgraph SB["按块缩放、MXFP8"]
        direction TB
        B1["<b>一块读进共享内存</b><br/>• 1×128、128×128 或 1×32"]
        B2["<b>每块求 amax、定 scale</b><br/>• 默认取 2 的整数次幂"]
        B3["<b>转换，写出数据和每块的 scale</b><br/>• 张量读一遍"]
        B1 --> B2 --> B3
    end
```

**说明**：

- delayed scaling 读一遍张量，scale 来自上一步，状态从这一步留到下一步（虚线）；
- current scaling 读两遍，第一遍只为求 amax。TE 的文档 `fp8_current_scaling.rst` 把这一点列为它的主要开销：「This is a significant overhead compared to other recipes, which typically require only a single memory read.」；
- 按块缩放和 MXFP8 的 amax 也取自这一步，但一块只有 128、128×128 或 32 个元素，求 amax 和转换在同一个 kernel 里做完，张量只从显存读一遍。`transformer_engine/common/transpose/quantize_transpose_vector_blockwise.cu` 开头的注释写了 1×128 的做法：先把 128×128 个元素读进[共享内存](# "tip: shared memory：GPU 每个 SM 上由程序自己管理的片上存储，读写比显存快得多。")，再每 8 个线程归约出一行的 amax、转换、写出。

### 2. E4M3 的取值间距

第二章的手算用「舍入到整数」模拟量化：放大后的数在 [−448, 448] 里间距处处是 1。真实的 E4M3 不是这样。它有 3 位尾数，每个区间 $$[2^e, 2^{e+1})$$ 里只有 8 个等距的值，间距是 $$2^{e-3}$$：

| 区间 | 间距 | 区间里的值 |
|---|---:|---|
| [1, 2) | 0.125 | 1、1.125、…、1.875 |
| [64, 128) | 8 | 64、72、…、120 |
| [128, 256) | 16 | 128、144、…、240 |
| [256, 448] | 32 | 256、288、…、448 |
| 小于 $$2^{-6}$$ = 0.015625（次正规数） | $$2^{-9}$$ ≈ 0.00195 | 0、0.00195、0.0039、… |

表：E4M3 在几个区间里的取值间距

**说明**：

- 正规数的舍入误差不超过所在区间间距的一半，相对它自己不超过 $$2^{-4}$$ = 6.25%；
- 小于 $$2^{-6}$$ 的数落进[次正规数](# "tip: subnormal：指数已经是最小值、靠尾数前面补 0 表示的更小的数。E4M3 里它们的间距固定为 2 的 -9 次方，越小的数相对误差越大。")区，间距固定为 $$2^{-9}$$，数越小相对误差越大，小于 $$2^{-10}$$ 的舍成 0；
- 由此有一个后面反复用到的性质：**scale 是 2 的整数次幂时，乘 scale 只改指数、不改尾数**。只要放大后的数还在正规数区、不超过 448，舍入的相对误差和不乘 scale 时完全一样。这时 scale 的作用只剩两件：别让小的数掉进次正规数区或变成 0，别让大的数超出 448。

### 3. 手算：current scaling

沿用第二章第四步的输入 $$[0.5, 1.9, -3.0]$$：amax 是 3.0，scale = 448 / 3.0 = 149.33。

| 元素 | 乘 scale | 所在区间，间距 | 舍入到 | 除回 scale | 误差 |
|---:|---:|---|---:|---:|---:|
| 0.5 | 74.67 | [64, 128)，8 | 72 | 0.4821 | −3.6% |
| 1.9 | 283.73 | [256, 448]，32 | 288 | 1.9286 | +1.5% |
| −3.0 | −448 | 正好是最大值 | −448 | −3.0 | 0 |

表：current scaling 的手算（真实 E4M3 舍入）

**说明**：

- 74.67 离 72 差 2.67、离 80 差 5.33，舍入到 72；283.73 离 288 差 4.27、离 256 差 27.73，舍入到 288；
- 第二章那张表里「current，取本步」一行是 0.5022、1.9018、−3.0，误差小一个数量级：那张表按整数间距模拟，448 附近的间距只有 1，真实的 E4M3 在 256 以上间距是 32。那张表只用来比三种 scale 会不会截断，误差大小以这里为准；
- scale 取 2 的整数次幂时，149.33 向下取成 128：0.5 × 128 = 64，1.9 × 128 = 243.2 舍入成 240，−3.0 × 128 = −384，还原是 0.5、1.875、−3.0。这三个数直接转成 E4M3 也是这三个值，就是上一节说的「只改指数」；
- 向下取而不是向上取，保证放大后最大的元素不超过 448。

### 4. 手算：按块缩放

一行 8 个数，前 4 个是普通大小，后 4 个小 5 个数量级。梯度里常有这样的行：有的 token 的梯度比别的小几个数量级。真实的块长是 128，这里为了手算缩成 4，scale 取 2 的整数次幂（`Float8BlockScaling` 的默认）：

$$
x = [\,0.5,\ 1.9,\ -3.0,\ 0.2,\ \ 2\times10^{-5},\ -1.2\times10^{-5},\ 6\times10^{-6},\ 1.5\times10^{-5}\,]
$$

| 做法 | 第 1 块的 scale | 第 2 块的 scale | 第 2 块还原后 |
|---|---:|---:|---|
| 整个张量一个 scale | 448 / 3.0 = 149.33，取成 128 | 同左，128 | 1.526e−5、−1.526e−5、**0**、1.526e−5 |
| 每 4 个一块 | 448 / 3.0 = 149.33，取成 128 | 448 / 2e−5 = 2.24e7，取成 $$2^{24}$$ = 16,777,216 | 1.907e−5、−1.240e−5、6.199e−6、1.526e−5 |

表：一行 8 个数在整个张量一个 scale 与每块一个 scale 下的结果（块长缩成 4 便于手算）

以第 2 块里的 6e−6 为例：

- 整个张量一个 scale：6e−6 × 128 = 0.000768，不到次正规数间距 0.00195 的一半，舍成 0；
- 每块一个 scale：6e−6 × $$2^{24}$$ = 100.66，在 [64, 128) 里，间距 8，舍入成 104，104 / $$2^{24}$$ = 6.199e−6，误差 +3.3%。

**说明**：

- 第 1 块在两种做法下的 scale 都是 128，还原值相同：0.5、1.875、−3.0、0.2031；
- 整个张量一个 scale 时，第 2 块的 4 个数放大后全在次正规数区：3 个被舍到最小的次正规数（误差 −24%、+27%、+1.7%），1 个变成 0。按块时它们有自己的 scale，误差都在 ±5% 以内（−4.6%、+3.3%、+3.3%、+1.7%）。

二维的 128×128 块规则相同，只是 amax 取整块。一个 4×4 的权重按 2×2 分块（同样为了手算缩小）：

| 行 | 第 0、1 列 | 第 2、3 列 |
|---|---|---|
| 第 0、1 行 | [[0.5, −0.25], [1.0, 0.75]]<br/>amax 1.0，scale 448 取成 256 | [[0.01, 0.02], [−0.03, 0.005]]<br/>amax 0.03，scale 14933 取成 8192 |
| 第 2、3 行 | [[−6.0, 2.0], [0.3, 0.6]]<br/>amax 6.0，scale 74.67 取成 64 | [[0.1, −0.2], [0.05, 0.4]]<br/>amax 0.4，scale 1120 取成 1024 |

表：4×4 权重按 2×2 分块时每块的 scale

把这个权重转置，第 (i, j) 块变成第 (j, i) 块，块里还是那几个元素，amax 和 scale 都不变，scale 表跟着转置就能用。一维的块做不到这一点：行方向的一块是一行里连续 4 个数，列方向的一块是一列里连续 4 个数，元素不同，scale 也不同。第八章讲两份布局时要用到这个差别。

### 5. 手算：MXFP8 与 E8M0

MXFP8 的块是 32 个连续元素。TE 存的不是量化时乘上去的 scale，而是还原时乘回去的系数 $$X$$（字段名叫 `scale_inv`），由 `float_to_e8m0`（`transformer_engine/common/util/ptx.cuh`）算出：

$$
X = 2^{\lceil \log_2(\text{amax} / 448) \rceil}, \qquad
x_{\text{fp8}} = \text{转成 E4M3}(x / X), \qquad
x \approx x_{\text{fp8}} \times X
$$

E8M0 只存 $$X$$ 的指数，偏置 127，存的字节是 $$\log_2 X + 127$$。仍用上一节那一行，块长缩成 4：

| 块 | amax | amax / 448 | $$X$$ | E8M0 的字节 |
|---|---:|---:|---:|---:|
| 第 1 块 | 3.0 | 0.0067 | $$2^{-7}$$ = 0.0078125 | 120 |
| 第 2 块 | 2e−5 | 4.46e−8 | $$2^{-24}$$ ≈ 5.96e−8 | 103 |

表：MXFP8 的 scale 手算（块长缩成 4 便于手算）

**说明**：

- 0.0067 落在 $$2^{-8}$$ = 0.0039 和 $$2^{-7}$$ 之间，向上取到 $$2^{-7}$$；向上取保证 amax / X ≤ 448，最大的元素不会超出 E4M3 的范围。`float_to_e8m0` 在非 [Blackwell](# "tip: NVIDIA 的 GPU 架构代号，计算能力（SM 版本号）10.0 起；TE 文档里 Ada 是 SM 8.9，Hopper 是 SM 9.0。") 的分支里就是这样做的：取 FP32 的指数位，尾数不为 0 时指数加 1；
- $$1/X$$ 正好是上一节的 2 的幂 scale（$$2^7$$ = 128、$$2^{24}$$），因为 $$\lceil \log_2(a/448) \rceil = -\lfloor \log_2(448/a) \rfloor$$。所以同样的一块数，MXFP8 和「scale 取 2 的幂」的按块缩放量化出的值相同。两者的差别在块的大小（32 对 128，MXFP8 没有二维块）和 scale 的存法（1 字节对 4 字节）。

### 6. scale 的个数与存储开销

以 Llama 3 8B 的 `qkv_proj` 权重为例：输出维 6144（32 个 query 头加 2 × 8 个 KV 头，每头 128 维），输入维 4096，FP8 数据 6144 × 4096 字节，24 MiB。

| recipe 与粒度 | 一份布局的 scale 个数 | 每个 scale | scale 合计 | 占数据的比例 |
|---|---:|---|---:|---:|
| delayed、current：整个张量 | 1 | FP32 | 4 B | 可以忽略 |
| 按块，权重默认的 128×128 | 48 × 32 = 1,536 | FP32 | 6 KiB | 0.024% |
| 按块，假如权重也用 1×128 | 6144 × 32 = 196,608 | FP32 | 768 KiB | 3.1% |
| MXFP8，1×32 | 6144 × 128 = 786,432 | E8M0，1 字节 | 768 KiB | 3.1% |

表：Llama 3 8B 的 qkv_proj 权重在各种粒度下的 scale 个数（不计 TE 为矩阵乘对齐做的填充）

**说明**：

- 1×128 用 4 字节的 scale 管 128 个元素，MXFP8 用 1 字节的 scale 管 32 个元素，开销都是 3.1%；
- delayed scaling 的跨步状态不在这张表里：它按量化点算，一个 `Linear` 前向 3 个、反向 2 个，历史长度 1024 时约 20 KiB（第四章）；
- 表里是「一份布局」。按块缩放和 MXFP8 在训练时往往要行方向、列方向各一份数据和 scale，第八章讲。

## 七、在假 FP8 线性层上加 current 与按块两种

第三章的假 FP8 层只为看清状态，量化用「舍入到整数」模拟。这一章比较的是粒度，结果取决于上一章那张间距表，所以换成真正的 E4M3 转换：PyTorch 从 2.1 起有 `torch.float8_e4m3fn` 类型，CPU 上能转过去再转回来。线性层前向的输入和权重转 E4M3，反向梯度的格式在第 8 节单独比；矩阵乘仍是 float32 的，这条边界在第 10 节说明。

### 1. 量化函数

```python title="fp8_scaling_recipes.py：E4M3 转换与四种粒度的量化再还原（节选）"
FP8_MAX = 448.0
E4M3 = torch.float8_e4m3fn

def cast_e4m3(t):
    # !ref c-clamp
    return t.clamp(-FP8_MAX, FP8_MAX).to(E4M3).to(torch.float32)

def scale_from_amax(amax, pow2):
    amax = amax.to(torch.float32)
    safe = torch.where(amax > 0, amax, torch.ones_like(amax))
    scale = FP8_MAX / safe
    if pow2:
        # !ref c-pow2
        scale = torch.exp2(torch.floor(torch.log2(scale)))
    return torch.where(amax > 0, scale, torch.ones_like(scale))

def qdq_per_tensor(t, scale):
    return cast_e4m3(t * scale) / scale

def qdq_1d(t, block, pow2=True):
    *lead, k = t.shape
    # !ref c-1d +1
    tb = t.reshape(*lead, k // block, block)
    scale = scale_from_amax(tb.abs().amax(dim=-1, keepdim=True), pow2)
    return (cast_e4m3(tb * scale) / scale).reshape(t.shape), scale.squeeze(-1)

def qdq_2d(t, block, pow2=True):
    n, k = t.shape
    # !ref c-2d +1
    tb = t.reshape(n // block, block, k // block, block)
    scale = scale_from_amax(tb.abs().amax(dim=(1, 3), keepdim=True), pow2)
    return (cast_e4m3(tb * scale) / scale).reshape(n, k), scale.reshape(n // block, k // block)

def qdq_mxfp8(t, block=32):
    *lead, k = t.shape
    tb = t.reshape(*lead, k // block, block)
    amax = tb.abs().amax(dim=-1, keepdim=True)
    safe = torch.where(amax > 0, amax, torch.ones_like(amax))
    # !ref c-e8m0 +3
    x_exp = torch.ceil(torch.log2(safe / FP8_MAX))
    x_exp = torch.where(amax > 0, x_exp, torch.full_like(x_exp, -127.0))
    scale_inv = torch.exp2(x_exp)
    code = (x_exp + 127).to(torch.int64)
    return (cast_e4m3(tb / scale_inv) * scale_inv).reshape(t.shape), code.squeeze(-1)
```

**说明**：

- [转换前先饱和](#c-clamp)：PyTorch 转 `float8_e4m3fn` 时不饱和，超出 448 的数会变成 NaN，所以先截到 ±448，再按最近偶数舍入；
- [取 2 的幂](#c-pow2)：$$\lfloor \log_2 \text{scale} \rfloor$$ 再取 2 的这么多次方，和 TE 把 FP32 尾数位清零（`recipe_common.cuh` 里的 `scale_bits &= 0xFF800000`）结果相同；amax 为 0 时 scale 取 1，也和 TE 一样（`compute_scale_from_amax` 对 amax 为 0、inf、NaN 都直接返回 1）；
- [一维的块](#c-1d)：最后一维（矩阵乘的 K 维）切成 `k // block` 段，每段求 amax；[二维的块](#c-2d)：切成 `block × block` 的方块，amax 取方块里的全部元素；
- [MXFP8](#c-e8m0)：先求还原系数的指数 $$\lceil \log_2(\text{amax}/448) \rceil$$，E8M0 的字节是它加 127，量化时除以 $$X$$、还原时乘回去；
- 全 0 的块没有「scale 取 1」这条规则：MXFP8 的块把指数定成 −127，E8M0 的字节是 0，$$X = 2^{-127}$$。这照的是 TE 的 `float_to_e8m0`：非 Blackwell 分支里 `val == 0.0f` 时直接返回 `0x00`，量化 kernel 再用 `exp2f_rcp` 取它的倒数 $$2^{127}$$ 乘到块上。块里全是 0，乘多少都还是 0，所以还原值和「scale 取 1」相同，差别只在存下来的 scale：current 和按块存 1，MXFP8 存字节 0。

### 2. 四种 recipe 共用的线性层

```python title="FakeFP8LinearRecipe：同一个线性层，按 recipe 换量化方式"
class FakeFP8LinearRecipe(nn.Module):
    def __init__(self, in_features, out_features, recipe, history_len=4, pow2=False):
        super().__init__()
        self.recipe = recipe
        self.pow2 = pow2
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.05)
        # !ref r-state +2
        if recipe == "delayed":
            self.register_buffer("scale", torch.ones(2))
            self.register_buffer("amax_history", torch.zeros(history_len, 2))

    def quantize_input(self, x):
        if self.recipe == "delayed":
            return qdq_per_tensor(x, self.scale[0])
        # !ref r-cur +1
        if self.recipe == "current":
            return qdq_per_tensor(x, scale_from_amax(x.abs().max(), pow2=self.pow2))
        if self.recipe == "block":
            return qdq_1d(x, 128)[0]
        return qdq_mxfp8(x)[0]

    def quantize_weight(self):
        w = self.weight
        if self.recipe == "delayed":
            return qdq_per_tensor(w, self.scale[1])
        if self.recipe == "current":
            return qdq_per_tensor(w, scale_from_amax(w.abs().max(), pow2=self.pow2))
        # !ref r-wblock +1
        if self.recipe == "block":
            return qdq_2d(w, 128)[0]
        return qdq_mxfp8(w)[0]

    def forward(self, x):
        y = F.linear(self.quantize_input(x), self.quantize_weight())
        if self.recipe == "delayed" and self.training:
            with torch.no_grad():
                self.amax_history[0, 0] = x.abs().max()
                self.amax_history[0, 1] = self.weight.abs().max()
        return y

    @torch.no_grad()
    def end_step(self):
        # !ref r-end +1
        if self.recipe != "delayed":
            return
        amax = self.amax_history.max(dim=0).values
        ok = torch.isfinite(amax) & (amax > 0)
        self.scale.copy_(torch.where(ok, FP8_MAX / amax, self.scale))
        self.amax_history.copy_(torch.roll(self.amax_history, -1, 0))
        self.amax_history[0].zero_()
```

**说明**：

- [只有 delayed 建状态](#r-state)，还是第三章那两个 buffer，历史长度 4、取最大；
- [current](#r-cur) 每次前向从输入本身求 amax。`pow2` 默认是假，scale 不取 2 的幂，是 `Float8CurrentScaling` 的默认；设成真对应 TE 里的 `NVTE_FP8_CURRENT_SCALING_POWER_2_SCALES=1`。下面的实验同时跑这两种，记作 `current` 和 `current-pow2`：按块和 MXFP8 的 scale 都是 2 的幂，`current-pow2` 和它们只差粒度一个变量；
- `"block"` 的输入用 1×128，[权重用 128×128](#r-wblock)，是 `Float8BlockScaling` 的默认分法；`"mxfp8"` 的输入和权重都沿 K 维每 32 个一块。前向 $$y = x W^\top$$ 沿 K 维求和，四种 recipe 的块都沿 K 维切；
- 这个层只模拟前向，输入和权重都转 E4M3；
- [`end_step`](#r-end) 是一步结束时的钩子，只有 delayed 有事做，对应 TE 里退出 autocast 时的那次更新。

### 3. 核对手算

```python title="把上一章的三组手算交给这些函数"
x = torch.tensor([0.5, 1.9, -3.0])
s = scale_from_amax(x.abs().max(), pow2=False)
print(f"current，scale = {s.item():.4f}：{qdq_per_tensor(x, s).tolist()}")
s2 = scale_from_amax(x.abs().max(), pow2=True)
print(f"current，scale 取 2 的幂 = {s2.item():.0f}：{qdq_per_tensor(x, s2).tolist()}")

v = torch.tensor([[0.5, 1.9, -3.0, 0.2, 2e-5, -1.2e-5, 6e-6, 1.5e-5]])
s_t = scale_from_amax(v.abs().max(), pow2=True)
print(f"整个张量一个 scale（{s_t.item():.0f}）：{[f'{a:.4g}' for a in qdq_per_tensor(v, s_t)[0].tolist()]}")
out, sc = qdq_1d(v, 4)
print(f"每 4 个一块，scale = {sc[0].tolist()}：{[f'{a:.4g}' for a in out[0].tolist()]}")
out, code = qdq_mxfp8(v, block=4)
print(f"MXFP8 式（每 4 个一块），E8M0 编码 = {code[0].tolist()}：{[f'{a:.4g}' for a in out[0].tolist()]}")
```

在一台 Intel Mac、PyTorch 2.2.2（CPU）上的输出：

```text title="fp8_scaling_recipes.py 的输出（PyTorch 2.2.2，CPU，第 1 段）"
== 1. 手算例子 ==
current，scale = 149.3333：[0.482142835855484, 1.928571343421936, -2.999999761581421]
current，scale 取 2 的幂 = 128：[0.5, 1.875, -3.0]
整个张量一个 scale（128）：['0.5', '1.875', '-3', '0.2031', '1.526e-05', '-1.526e-05', '0', '1.526e-05']
每 4 个一块，scale = [128.0, 16777216.0]：['0.5', '1.875', '-3', '0.2031', '1.907e-05', '-1.24e-05', '6.199e-06', '1.526e-05']
MXFP8 式（每 4 个一块），E8M0 编码 = [120, 103]：['0.5', '1.875', '-3', '0.2031', '1.907e-05', '-1.24e-05', '6.199e-06', '1.526e-05']
```

**说明**：

- 五行和上一章第 3 至 5 节的手算逐格一致。`-2.999999761581421` 是 448 / 149.3333 在 float32 里的舍入，−448 本身没有误差；
- 最后两行相同：MXFP8 和「scale 取 2 的幂」的按块缩放，同样的块得到同样的值。

### 4. 同一组带尖峰的输入

四步的输入是同一个 4 × 256 的随机张量分别乘 1.0、2.0、0.5、1.0，第 4 步再把一个元素改成 40.0，比前三步见过的最大值大 5 倍。各 recipe 建一个层（权重相同），current 分 scale 取不取 2 的幂两种，逐步前向，和不量化的 `F.linear` 比：

```python title="各 recipe 走 4 步：输出误差、尖峰还原成多少、跨步状态有多大"
def make_inputs():
    torch.manual_seed(1)
    base = torch.randn(4, 256)
    xs = [base * s for s in (1.0, 2.0, 0.5, 1.0)]
    xs[3] = xs[3].clone()
    xs[3][0, 5] = 40.0
    return xs

def rel_err(a, ref):
    return ((a - ref).norm() / ref.norm()).item()

# !ref s-recipes +3
STATELESS = (("current", "current", False),
             ("current-pow2", "current", True),
             ("block", "block", True),
             ("mxfp8", "mxfp8", True))

xs = make_inputs()
print("各步输入的 amax：", [round(x.abs().max().item(), 3) for x in xs])
for name, recipe, pow2 in (("delayed", "delayed", False),) + STATELESS:
    torch.manual_seed(0)
    layer = FakeFP8LinearRecipe(256, 256, recipe, pow2=pow2)
    errs = []
    for x in xs:
        y = layer(x)
        ref = F.linear(x, layer.weight)
        errs.append(rel_err(y, ref))
        spike = layer.quantize_input(x)[0, 5].item()
        layer.end_step()
    n_state = sum(b.numel() for b in layer.buffers())
    print(f"{name:12s} 输出相对误差 = {['%.4f' % e for e in errs]}"
          f"  第 4 步尖峰 40.0 还原成 {spike:.3f}  跨步状态 {n_state} 个数")
```

```text title="fp8_scaling_recipes.py 的输出（PyTorch 2.2.2，CPU，第 2 段）"
== 2. 同一组带尖峰的输入，各 recipe 走 4 步 ==
各步输入的 amax： [3.946, 7.891, 1.973, 40.0]
delayed      输出相对误差 = ['0.0373', '0.1514', '0.0382', '0.6226']  第 4 步尖峰 40.0 还原成 7.891  跨步状态 10 个数
current      输出相对误差 = ['0.0382', '0.0382', '0.0382', '0.0309']  第 4 步尖峰 40.0 还原成 40.000  跨步状态 0 个数
current-pow2 输出相对误差 = ['0.0373', '0.0373', '0.0373', '0.0327']  第 4 步尖峰 40.0 还原成 40.000  跨步状态 0 个数
block        输出相对误差 = ['0.0373', '0.0373', '0.0373', '0.0327']  第 4 步尖峰 40.0 还原成 40.000  跨步状态 0 个数
mxfp8        输出相对误差 = ['0.0373', '0.0373', '0.0373', '0.0327']  第 4 步尖峰 40.0 还原成 40.000  跨步状态 0 个数
```

**说明**：

- 输出相对误差是 $$\lVert y_{\text{量化}} - y \rVert / \lVert y \rVert$$。[`STATELESS`](#s-recipes) 是 scale 取自这一步的四种做法，后面几节都用它。这四行四步都在 3%–4%，尖峰 40.0 原样还原；
- delayed 第 2 步的误差是 0.15：这一步用的 scale 是按第 1 步的 amax 3.946 定的，第 2 步的输入翻了一倍，大于 3.946 的元素都被截断。第 4 步的尖峰被截成历史最大值 7.891，误差 0.62。这就是第二章说的「delayed scaling 挡不住第一次出现的尖峰」；
- `current-pow2`、`block`、`mxfp8` 三行四步的误差打印出来的四位都相同。三者的 scale 都是 2 的整数次幂，这组输入放大后都在正规数区，按上一章的性质，舍入结果和不缩放直接转 E4M3 一样，scale 管多大一块不起作用。delayed 第 1 步的 scale 是初值 1，也是 2 的幂，所以也是 0.0373；
- `current` 和它们的差别（0.0382 对 0.0373，第 4 步 0.0309 对 0.0327）来自 scale 不取 2 的幂：放大后的数落在 E4M3 格子的不同位置，舍入误差跟着变，大小方向都不固定，和粒度无关；
- 跨步状态：delayed 是 2 个 scale 加 4 × 2 的历史共 10 个数，其余四种是 0。

这组输入里的尖峰只是平时 amax（约 3.9）的 10 倍，离 E4M3 正规数 2.9 万倍的跨度（第 6 节）很远，块的粒度用不上；误差又是对整个输出算的一个数。下面三节换三类输入，把粒度的作用逐类找出来。

### 5. 尖峰放大到 40000：没有尖峰的行被拖累

还是上一节第 4 步的输入，尖峰分别取 40 和 40000，只用 scale 取自这一步的四种做法。第 0 行有尖峰，第 1 至 3 行没有，误差分开算，再数第 1 至 3 行的输入量化后变成 0 的元素：

```python title="尖峰 40 与 40000：尖峰行、无尖峰行分开统计"
x4 = make_inputs()[3]
print("尖峰     recipe        尖峰还原成  第 0 行误差  第 1-3 行误差  第 1-3 行变成 0  全局误差")
for spike in (40.0, 40000.0):
    x = x4.clone()
    x[0, 5] = spike
    for name, recipe, pow2 in STATELESS:
        torch.manual_seed(0)
        layer = FakeFP8LinearRecipe(256, 256, recipe, pow2=pow2)
        y = layer(x)
        ref = F.linear(x, layer.weight)
        qx = layer.quantize_input(x)
        # !ref s-zeros
        zeros = int((qx[1:] == 0).sum())
        print(f"{spike:<8g} {name:12s} {qx[0, 5].item():10.1f}  {rel_err(y[0], ref[0]):10.4f}"
              f"  {rel_err(y[1:], ref[1:]):12.4f}  {zeros:6d} / 768  {rel_err(y, ref):8.4f}")
```

```text title="fp8_scaling_recipes.py 的输出（PyTorch 2.2.2，CPU，第 3 段）"
== 3. 第 4 步的尖峰取 40 与 40000：第 0 行有尖峰，第 1 至 3 行没有 ==
尖峰     recipe        尖峰还原成  第 0 行误差  第 1-3 行误差  第 1-3 行变成 0  全局误差
40       current            40.0      0.0268        0.0399       0 / 768    0.0309
40       current-pow2       40.0      0.0299        0.0394       0 / 768    0.0327
40       block              40.0      0.0299        0.0394       0 / 768    0.0327
40       mxfp8              40.0      0.0299        0.0394       0 / 768    0.0327
40000    current         40000.0      0.0248        0.0572      51 / 768    0.0248
40000    current-pow2    40960.0      0.0402        0.0786      66 / 768    0.0402
40000    block           40960.0      0.0402        0.0394       0 / 768    0.0402
40000    mxfp8           40960.0      0.0402        0.0394       0 / 768    0.0402
```

尖峰 40 的四行就是上一节第 4 步，第 1 至 3 行没有元素变成 0。尖峰 40000 时，整个张量一个 scale，scale 由这一个元素定：

$$
\text{scale} = 448 / 40000 = 0.0112, \qquad
\frac{2^{-6}}{0.0112} \approx 1.40, \qquad
\frac{2^{-10}}{0.0112} \approx 0.087
$$

第 1 至 3 行是标准正态的数，绝对值小于 1.40 的放大后进了次正规数区，那里的间距 $$2^{-9}$$ 折回原值是 0.174；小于 0.087 的变成 0（[按元素数](#s-zeros)，768 个里 51 个）。

**说明**：

- 无尖峰的行：`current` 的误差从 0.0399 涨到 0.0572；`current-pow2` 的 scale 向下取到 $$2^{-7}$$，变成 0 的阈值升到 $$2^{-10} \times 128$$ = 0.125，66 个变成 0，误差 0.0786。`block` 和 `mxfp8` 是 0.0394，和尖峰 40 时一样，一个也没有变成 0：第 1 至 3 行有自己的 scale，第 0 行的尖峰影响不到它们；
- 尖峰所在的行：`current-pow2`、`block`、`mxfp8` 都是 0.0402。尖峰所在那一块的 scale 就是尖峰定的，和整个张量一个 scale 时相同，块缩到 32 也救不了块里的其他数；
- 只看全局误差会得出相反的结论：`current` 0.0248，比 `block` 的 0.0402 还低。输出第 0 行的范数是 32817，第 1 至 3 行是 12 到 14，全局误差几乎就是第 0 行的误差，第 1 至 3 行变差多少在这个数里看不出来；
- 第 0 行 `current` 更好，来自 scale 不取 2 的幂：448 / 40000 把尖峰正好放到 448，还原没有误差；2 的幂的 scale 是 $$2^{-7}$$，40000 × $$2^{-7}$$ = 312.5，在 [256, 448] 里间距 32，舍入到 320，还原成 40960，误差 +2.4%。第 0 行的输出由尖峰那一项主导，这 2.4% 直接进了第 0 行的误差。这一点和粒度无关，`current-pow2` 同样是 40960。

### 6. 跨行的量级差

前两节的数大多是同一量级，尖峰只是少数几个元素。换一个每行量级不同的张量：8 行，第 $$i$$ 行是标准正态乘 $$10^{-i}$$，逐行比较还原误差：

```python title="每行一个量级：整个张量一个 scale 与按块 scale 的逐行误差"
torch.manual_seed(2)
g = torch.randn(8, 256) * torch.tensor([10.0 ** -i for i in range(8)]).unsqueeze(1)
cur = qdq_per_tensor(g, scale_from_amax(g.abs().max(), pow2=False))
cur2 = qdq_per_tensor(g, scale_from_amax(g.abs().max(), pow2=True))
blk = qdq_1d(g, 128)[0]
mx = qdq_mxfp8(g)[0]
print("行  量级    current  current-pow2  1x128   MXFP8   current 下变成 0 的元素")
for i in range(8):
    zeros = int((cur[i] == 0).sum().item())
    print(f"{i}   1e-{i}  {rel_err(cur[i], g[i]):7.4f}  {rel_err(cur2[i], g[i]):12.4f}  "
          f"{rel_err(blk[i], g[i]):6.4f}  {rel_err(mx[i], g[i]):6.4f}  {zeros:3d} / 256")
```

```text title="fp8_scaling_recipes.py 的输出（PyTorch 2.2.2，CPU，第 4 段）"
== 4. 跨行的量级差：8 行，第 i 行的量级是 10 的 -i 次方 ==
行  量级    current  current-pow2  1x128   MXFP8   current 下变成 0 的元素
0   1e-0   0.0243        0.0276  0.0276  0.0276    0 / 256
1   1e-1   0.0258        0.0245  0.0245  0.0245    0 / 256
2   1e-2   0.0283        0.0264  0.0264  0.0264    0 / 256
3   1e-3   0.0251        0.0274  0.0273  0.0273    1 / 256
4   1e-4   0.0372        0.0442  0.0281  0.0281    8 / 256
5   1e-5   0.3276        0.4288  0.0270  0.0270  112 / 256
6   1e-6   1.0000        1.0000  0.0279  0.0279  256 / 256
7   1e-7   1.0000        1.0000  0.0274  0.0274  256 / 256
```

**说明**：

- 整个张量一个 scale 时，scale 由第 0 行定。从第 3 行起开始有元素变成 0（第 3 行 1 个、第 4 行 8 个），第 5 行有 112 个变成 0、相对误差 33%，第 6、7 行全部变成 0；
- `current-pow2` 救不了小的行，第 4、5 行反而更差（0.0442、0.4288）：scale 向下取到 2 的幂，比 448 / amax 小，小的数被推得更深；
- 1×128 和 MXFP8 每行都有自己的 scale，8 行的误差都在 2.4%–2.9%。两列完全相同：量级差在行与行之间，一行之内是同一量级的正态数，块从 128 缩到 32 没有可以分开的东西；
- 这是按块缩放解决的第一类问题。E4M3 的正规数从 $$2^{-6}$$ 到 448，跨度 448 / $$2^{-6}$$ ≈ 2.9 万倍：整个张量一个 scale 时，比 amax 小 2.9 万倍以上的元素放大后进了次正规数区，小约 46 万倍以上（放大后不到 $$2^{-10}$$）的变成 0。量级差不到这么多时，第 4 节已经看到，三种取自这一步的 scale 差不多。

### 7. 行内的通道异常值：1×128 与 1×32 的差别

上一节里 1×128 和 1×32 没有差别，因为一行之内没有量级差。激活里常见的是另一种分布：少数几个通道（K 维上固定的几列）在每个 token 上都比其余大很多，[《低比特线性层》的「激活有没有异常值」](/low-bit-linear-layer-operators.html#3-激活有没有异常值int8-还是-fp8)里用这样的激活比过 int8 和 FP8。这里把它推到极端：8 行，每行第 5 列都是 50000，其余 255 列是标准正态。

块沿 K 维切，第 5 列落在每行的第一块里。三种粒度下，一行里和异常值共用一个 scale 的列：

| 粒度 | 第 0–31 列（含第 5 列） | 第 32–127 列 | 第 128–255 列 | 每行被异常值拖累的列数 |
|---|---|---|---|---:|
| 整个张量 | 共用 | 共用 | 共用 | 255 |
| 1×128 | 共用 | 共用 | 自己的 scale | 127 |
| MXFP8，1×32 | 共用 | 自己的 scale（3 块） | 自己的 scale（4 块） | 31 |

表：每行第 5 列是异常值时，三种粒度下和它共用 scale 的列

按这三段列分别统计其余 255 列的误差：

```python title="行内的通道异常值：按与异常值的位置分组统计误差"
torch.manual_seed(4)
g = torch.randn(8, 256)
g[:, 5] = 50000.0
col = torch.arange(256)
rest = col != 5
groups = (rest & (col < 32),
          (col >= 32) & (col < 128),
          col >= 128,
          rest)
outs = (("current", qdq_per_tensor(g, scale_from_amax(g.abs().max(), pow2=False))),
        ("current-pow2", qdq_per_tensor(g, scale_from_amax(g.abs().max(), pow2=True))),
        ("1x128", qdq_1d(g, 128)[0]),
        ("MXFP8", qdq_mxfp8(g)[0]))
print("              第 0-31 列  第 32-127 列  第 128-255 列  其余 255 列  其余列变成 0")
for name, q in outs:
    errs = [rel_err(q[:, m], g[:, m]) for m in groups]
    zeros = int((q[:, rest] == 0).sum())
    print(f"{name:12s}  {errs[0]:9.4f}  {errs[1]:11.4f}  {errs[2]:12.4f}  {errs[3]:10.4f}"
          f"  {zeros:5d} / {8 * 255}")
```

```text title="fp8_scaling_recipes.py 的输出（PyTorch 2.2.2，CPU，第 5 段）"
== 5. 行内的通道异常值：8 行，每行第 5 列是 50000，其余 255 列标准正态 ==
              第 0-31 列  第 32-127 列  第 128-255 列  其余 255 列  其余列变成 0
current          0.0563       0.0619        0.0623      0.0613    170 / 2040
current-pow2     0.0678       0.0728        0.0724      0.0719    191 / 2040
1x128            0.0678       0.0728        0.0266      0.0538     97 / 2040
MXFP8            0.0678       0.0280        0.0266      0.0359     26 / 2040
```

**说明**：

- 和异常值共用 scale 的列，三种 2 的幂的做法误差相同：第 0–31 列都是 0.0678，第 32–127 列在 `current-pow2` 和 1×128 下都是 0.0728。scale 由 50000 定（448 / 50000 = 0.00896，取 2 的幂是 $$2^{-7}$$），标准正态的数放大后大多落进次正规数区；
- 有自己 scale 的列回到 2.7% 上下：1×128 的第 128–255 列 0.0266，MXFP8 的第 32–127 列 0.0280、第 128–255 列 0.0266；
- 其余 255 列合计：`current` 0.0613、1×128 0.0538、MXFP8 0.0359；变成 0 的元素 170、97、26 个（共 2040 个）。1×128 只救下了另一块的 128 列，MXFP8 把拖累的范围缩到和异常值同一块的 31 列，这是块长从 128 缩到 32 的收益；
- 代价在第六章第 6 节：MXFP8 的 scale 个数是 1×128 的 4 倍，靠 1 字节的 E8M0 把存储开销拉回同一水平（都是 3.1%）。

### 8. 反向的梯度：E5M2 与 E4M3

前几节比的都是前向，输入和权重都是 E4M3。第六章第 1 节的表里，`DelayedScaling` 和 `Float8CurrentScaling` 的默认格式是 `HYBRID`，反向的梯度用 [E5M2](# "tip: 5 位指数、2 位尾数的 FP8 格式，最大 57344。每个 2 的幂区间只有 4 个值，正规数从 2 的 -14 次方到 57344。")；`Float8BlockScaling` 和 `MXFP8BlockScaling` 默认 `E4M3`，反向也用 E4M3。E5M2 少一位尾数、多一位指数：

| 格式 | 尾数位 | 每个 2 的幂区间的值 | 正规数的相对误差上限 | 正规数的跨度 |
|---|---:|---:|---:|---:|
| E4M3 | 3 | 8 | $$2^{-4}$$ = 6.25% | 448 / $$2^{-6}$$ ≈ 2.9 万倍 |
| E5M2 | 2 | 4 | $$2^{-3}$$ = 12.5% | 57344 / $$2^{-14}$$ ≈ 9.4 亿倍 |

表：E4M3 与 E5M2 的精度和跨度

TE 里决定格式的是 `get_fp8_te_dtype(recipe, fprop_tensor)`：格式是 `E4M3`，或者是 `HYBRID` 且是前向的张量，返回 E4M3，否则返回 E5M2。delayed、current、MXFP8 的状态类定格式时传 `mode == "forward"`，按块的状态类给梯度传 `False`，所以 `HYBRID` 下梯度是 E5M2。current scaling 的 scale 用输出格式的最大值算（`current_scaling.cu` 里 `max_fp8 = Quantized_Limits<DType>::max_norm`），E5M2 时是 57344 / amax。

梯度取两种：没有尖峰的标准正态，和第 6 节那个每行一个量级的张量（梯度里常有不同 token 的梯度差几个数量级）。四种做法：current 的默认 E5M2、current 改用 E4M3（`Float8CurrentScaling(fp8_format=Format.E4M3)`）、1×128 E4M3、MXFP8 E4M3：

```python title="反向梯度：整个张量一个 scale 的 E5M2，与 E4M3 的三种粒度"
E5M2_MAX = 57344.0
E5M2 = torch.float8_e5m2

def qdq_per_tensor_e5m2(t):
    scale = E5M2_MAX / t.abs().max()
    return (t * scale).clamp(-E5M2_MAX, E5M2_MAX).to(E5M2).to(torch.float32) / scale

torch.manual_seed(5)
dy = torch.randn(8, 256)
torch.manual_seed(2)
wide = torch.randn(8, 256) * torch.tensor([10.0 ** -i for i in range(8)]).unsqueeze(1)
names = ("current E5M2", "current E4M3", "1x128 E4M3", "MXFP8 E4M3")
for label, g in (("标准正态 8x256", dy), ("8 行，第 i 行的量级是 10 的 -i 次方", wide)):
    print(f"-- {label} --")
    print("格式与粒度      整体误差  最差一行误差  变成 0 的元素")
    qs = (qdq_per_tensor_e5m2(g),
          qdq_per_tensor(g, scale_from_amax(g.abs().max(), pow2=False)),
          qdq_1d(g, 128)[0],
          qdq_mxfp8(g)[0])
    for name, q in zip(names, qs):
        worst = max(rel_err(q[i], g[i]) for i in range(8))
        zeros = int((q == 0).sum())
        print(f"{name:12s}  {rel_err(q, g):10.4f}  {worst:12.4f}  {zeros:6d} / {g.numel()}")
```

```text title="fp8_scaling_recipes.py 的输出（PyTorch 2.2.2，CPU，第 6 段）"
== 6. 反向的梯度：current 默认 E5M2，按块与 MXFP8 默认 E4M3 ==
-- 标准正态 8x256 --
格式与粒度      整体误差  最差一行误差  变成 0 的元素
current E5M2      0.0538        0.0637       0 / 2048
current E4M3      0.0263        0.0290       0 / 2048
1x128 E4M3        0.0274        0.0291       0 / 2048
MXFP8 E4M3        0.0274        0.0291       0 / 2048
-- 8 行，第 i 行的量级是 10 的 -i 次方 --
格式与粒度      整体误差  最差一行误差  变成 0 的元素
current E5M2      0.0535        0.0594       0 / 2048
current E4M3      0.0243        1.0000     633 / 2048
1x128 E4M3        0.0276        0.0281       0 / 2048
MXFP8 E4M3        0.0276        0.0281       0 / 2048
```

**说明**：

- 标准正态的梯度：current 默认的 E5M2 误差 0.0538，是 E4M3 的两倍上下，少一位尾数，间距翻倍。current 改用 E4M3 是 0.0263，和 1×128、MXFP8 的 0.0274 同一水平。这组输入上，current 与按块、MXFP8 在反向的差别来自格式，不来自粒度；
- 每行一个量级的梯度：current 用 E4M3 时最差一行误差 1.0，633 个元素变成 0；用 E5M2 一个也没有变成 0，每行误差 4.7%–5.9%。E5M2 的 9.4 亿倍跨度装得下 $$10^7$$ 的量级差。这是整个张量一个 scale 的 recipe 反向默认用 E5M2 的理由：一个 scale 要盖住整个梯度张量的范围，只能拿尾数换范围；
- 按块以后每块只需盖住一块的范围，E4M3 够用（第六章第 1 节引的 TE 文档：「with multiple scaling factors per tensor the dynamic range requirement is lowered, so E4M3 is usually sufficient」），1×128 和 MXFP8 在两种梯度上整体误差是 0.0274、0.0276，最差一行不到 3%，比 E5M2 低一半。DeepSeek-V3 技术报告（arXiv:2412.19437，2024）第 3.3 节也是这样做的：按 1×128、128×128 分块以后「we adopt the E4M3 format on all tensors for higher precision」；
- 用 Megatron-LM 时要注意：`--fp8-format hybrid` 会让按块和 MXFP8 的梯度也变成 E5M2（第十章第 2 节），这一节的收益就没有了。

### 9. 两份布局与重算

两个对比留给第八章和第九章用：

```python title="行方向、列方向各量化一次，比较两份结果；无状态的层重算两遍"
torch.manual_seed(3)
x = torch.randn(256, 256)
x[7, 200] = 30.0
row = qdq_1d(x, 128)[0]
col = qdq_1d(x.t().contiguous(), 128)[0].t()
print(f"1x128：两份结果不同的元素 {int((row != col).sum())} / {x.numel()}")
row = qdq_1d(x, 128, pow2=False)[0]
col = qdq_1d(x.t().contiguous(), 128, pow2=False)[0].t()
print(f"1x128，scale 不取 2 的幂：两份结果不同的元素 {int((row != col).sum())} / {x.numel()}")
row = qdq_mxfp8(x)[0]
col = qdq_mxfp8(x.t().contiguous())[0].t()
print(f"MXFP8（1x32）：两份结果不同的元素 {int((row != col).sum())} / {x.numel()}")
a = qdq_2d(x, 128)[0]
b = qdq_2d(x.t().contiguous(), 128)[0].t()
print(f"128x128：两份结果不同的元素 {int((a != b).sum())} / {x.numel()}")
s = scale_from_amax(x.abs().max(), pow2=False)
a = qdq_per_tensor(x, s)
b = qdq_per_tensor(x.t().contiguous(), s).t()
print(f"整个张量一个 scale：两份结果不同的元素 {int((a != b).sum())} / {x.numel()}")

xs = make_inputs()
for recipe in ("delayed", "current", "block", "mxfp8"):
    torch.manual_seed(0)
    layer = FakeFP8LinearRecipe(256, 256, recipe)
    for x in xs[:3]:
        layer(x)
        layer.end_step()
    # !ref re-run +3
    y1 = layer(xs[3])
    layer.end_step()
    y2 = layer(xs[3])
    print(f"{recipe:8s} state_dict 的键 = {list(layer.state_dict().keys())}"
          f"  不暂存时重算两遍的最大差 = {(y1 - y2).abs().max().item():.3e}")
```

```text title="fp8_scaling_recipes.py 的输出（PyTorch 2.2.2，CPU，第 7、8 段）"
== 7. 两份布局：行方向量化与列方向量化 ==
1x128：两份结果不同的元素 1 / 65536
1x128，scale 不取 2 的幂：两份结果不同的元素 65281 / 65536
MXFP8（1x32）：两份结果不同的元素 2 / 65536
128x128：两份结果不同的元素 0 / 65536
整个张量一个 scale：两份结果不同的元素 0 / 65536
== 8. 无状态的 recipe：state_dict 与重算 ==
delayed  state_dict 的键 = ['weight', 'scale', 'amax_history']  不暂存时重算两遍的最大差 = 4.758e+00
current  state_dict 的键 = ['weight']  不暂存时重算两遍的最大差 = 0.000e+00
block    state_dict 的键 = ['weight']  不暂存时重算两遍的最大差 = 0.000e+00
mxfp8    state_dict 的键 = ['weight']  不暂存时重算两遍的最大差 = 0.000e+00
```

**说明**：

- 一维的块，行方向和列方向分到的元素不同，scale 也不同。scale 不取 2 的幂时，两份结果几乎每个元素都不一样（65281 个）；取 2 的幂时只差 1、2 个元素，因为 2 的幂 scale 不改尾数，只有放大后落进次正规数区的那几个元素会因 scale 不同而舍入不同；
- 128×128 的块转置后还是同一块，整个张量一个 scale 时两份用同一个 scale，两份结果完全相同；
- [第一遍前向、一步结束、第二遍前向](#re-run)模拟「不暂存状态的重计算」。delayed 两遍差 4.76，就是第五章第 1 节的问题；另外三种两遍逐位相同：scale 只取决于这一次的输入，同一个输入算两遍得到同一个 scale。它们的 `state_dict` 里也只有权重。

### 10. 小结：按块与 MXFP8 在什么输入下占优

第 4 至 8 节的结果按输入分成三种情形：

| 输入 | 例子（本章的节） | current | `current-pow2` | 1×128 | MXFP8 1×32 |
|---|---|---:|---:|---:|---:|
| 同一个 scale 管的数都在正规数区 | 尖峰 40，第 4 步（第 4 节） | 0.0309 | 0.0327 | 0.0327 | 0.0327 |
| 尖峰把别的行拖进次正规数区 | 尖峰 40000，第 1–3 行（第 5 节） | 0.0572 | 0.0786 | 0.0394 | 0.0394 |
| 行与行量级差 $$10^5$$ | 第 5 行（第 6 节） | 0.3276 | 0.4288 | 0.0270 | 0.0270 |
| 每行有一列 50000 | 其余 255 列（第 7 节） | 0.0613 | 0.0719 | 0.0538 | 0.0359 |
| 和尖峰在同一块里的数 | 第 7 节第 0–31 列 | 0.0563 | 0.0678 | 0.0678 | 0.0678 |

表：前向 E4M3 下各输入的相对误差（前两行是输出误差，后三行是输入还原误差）

**说明**：

- **没有区别的输入**：同一个 scale 管的数放大后都在正规数区。2 的幂的 scale 只改指数、不改尾数（第六章第 2 节），`current-pow2`、1×128、MXFP8 的结果逐位相同，粒度不起作用。这时 current 和它们的差别只来自 scale 取不取 2 的幂，大小方向都不固定；
- **按块占优的输入**：同一个 scale 管的范围里，有数比 amax 小 2.9 万倍以上，放大后进了次正规数区，小 46 万倍以上的变成 0。三种来源：一行里的尖峰拖累别的行，行与行的量级差，行内固定的通道异常值。前两种 1×128 和 1×32 一样；第三种只有 MXFP8 能把拖累的范围缩到同一块的 31 个数；
- **按块也救不了的**：和尖峰、异常值在同一块里的数。这一块的 scale 就是尖峰定的，几种 2 的幂的做法误差相同；
- **反向**：整个张量一个 scale 的 recipe 默认把梯度转成 E5M2，靠多两位指数盖住量级差，代价是误差约为 E4M3 的两倍；按块和 MXFP8 用 E4M3，在两种梯度上都不到 3%（第 8 节）；
- **怎样比粒度**：全局误差被尖峰所在的行主导，会把结论弄反（第 5 节：current 0.0248 对 1×128 0.0402）。比粒度要按行算误差，单看没有尖峰的部分，并数变成 0 的元素。

**实验的边界**：本章的矩阵乘是 float32 的 `F.linear`，量化之后的乘加没有误差，上面的数都只是量化误差。真实的 FP8 矩阵乘还有累加精度的问题，本实验不涉及。DeepSeek-V3 技术报告（arXiv:2412.19437，2024）第 3.3.2 节给了数字：H800 上 FP8 GEMM 的累加「is limited to retaining around 14 bits」，K = 4096 的两个随机矩阵相乘，最大相对误差接近 2%。他们的做法是 Tensor Core 每累加 $$N_C = 128$$ 个元素（4 条 [WGMMA](# "tip: warpgroup matrix multiply-accumulate：Hopper 上由 4 个 warp 组成的 warpgroup 一起发出的异步矩阵乘加指令。") 指令），就把部分和拷到 CUDA Core 的 FP32 寄存器里累加，每组沿 K 维的 scale 也在这一步乘上，作为反缩放。1×128 和 128×128 的块沿 K 维正好是 128，和这个间隔对齐。TE 里对应的是 `use_split_accumulator`：`Float8BlockScaling` 的 `__post_init__` 断言三个矩阵乘都打开它，文档字符串写着「FP8 block scaling requires split accumulation for numerical accuracy」；`Float8CurrentScaling` 默认只在两个反向矩阵乘上打开，前向不开。

## 八、Transformer Engine 里的其他 recipe

### 1. 配方、状态、量化器、张量四层

第四章那张图里，模块的 `fp8_meta` 持有 `DelayedScalingRecipeState`，状态对象建出量化器，量化器在前向里把高精度张量变成 FP8 张量。换了 recipe，这四层各换一个类，状态类由 `RecipeState.create` 按 recipe 的类型挑：

```python title="transformer_engine/pytorch/quantization.py：RecipeState.create（v2.18，节选）"
cls = None
if recipe.delayed():
    cls = DelayedScalingRecipeState
elif recipe.mxfp8():
    cls = MXFP8BlockScalingRecipeState
elif recipe.float8_current_scaling():
    cls = Float8CurrentScalingRecipeState
elif recipe.float8_block_scaling():
    cls = Float8BlockScalingRecipeState
elif recipe.nvfp4():
    cls = NVFP4BlockScalingRecipeState
elif recipe.custom():
    cls = CustomRecipeState
else:
    raise ValueError(f"{recipe.__class__.__name__} is not supported")
```

| recipe | 状态类里有什么 | 量化器 | 量化后的张量类 | scale 存在哪 |
|---|---|---|---|---|
| `DelayedScaling` | `scale` [n]、`amax_history` [L, n] | `Float8Quantizer`：拿着 `scale[i]` 和历史第 0 行的一格 | `Float8Tensor` | 模块的 `fp8_meta`，跨步；张量里另存一份还原用的 `_scale_inv` |
| `Float8CurrentScaling` | 没有张量 | `Float8CurrentScalingQuantizer`：`with_amax_reduction`、`amax_reduction_group`、`force_pow_2_scales` | `Float8Tensor` | 每次量化现算，只存在张量的 `_scale_inv` 里 |
| `Float8BlockScaling` | 没有张量 | `Float8BlockQuantizer`：`block_len = 128`、`block_scaling_dim`、`force_pow_2_scales` | `Float8BlockwiseQTensor` | 张量的 `_rowwise_scale_inv`、`_columnwise_scale_inv`，FP32 |
| `MXFP8BlockScaling` | 没有张量 | `MXFP8Quantizer`：只有 FP8 的类型 | `MXFP8Tensor` | 张量的 `_rowwise_scale_inv`、`_columnwise_scale_inv`，E8M0，用 `uint8` 存 |

表：四种 recipe 在 TE 里的状态类、量化器与张量类（v2.18）

以 MXFP8 为例，一个 `Linear` 的对象关系：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：MXFP8 下一个 TE Linear 的 fp8_meta、量化器与量化后的张量（v2.18）
flowchart TB
    M["<b>模块的 fp8_meta 字典</b><br/>• scaling_fwd、scaling_bwd：MXFP8BlockScalingRecipeState，里面没有张量<br/>• recipe、fp8_group"]
    Q["<b>3 个 MXFP8Quantizer（前向）</b><br/>• dtype：E4M3<br/>• rowwise_usage、columnwise_usage：要不要行、列两份"]
    K["<b>量化 kernel</b><br/>• 每 32 个元素求 amax，算出 E8M0<br/>• 行方向、列方向各量化一次"]
    T["<b>MXFP8Tensor（量化后的输入或权重，形状 #91;M, K#93;）</b><br/>• _rowwise_data：#91;M, K#93; 的 FP8<br/>• _rowwise_scale_inv：#91;M, K/32#93; 的 E8M0<br/>• _columnwise_data：#91;M, K#93; 的 FP8，不转置<br/>• _columnwise_scale_inv：#91;M/32, K#93; 的 E8M0"]
    M -- "make_quantizers 建出" --> Q
    Q -- "前向里每次量化" --> K
    K -- "写出，用完即弃" --> T
```

**说明**：

- 和第四章的图比，少了全局缓冲那一支：`add_fp8_tensors_to_global_buffer` 的开头是「noop unless delayed scaling state is present」，非 delayed 的模块不登记，一步结束时也就没有要更新的东西；
- scale 跟着量化后的张量走，张量用完，scale 也就没了。下一步重新量化，重新算；
- 形状取自 `MXFP8Quantizer.get_scale_shape` 和 `get_columnwise_shape`，不计对齐填充（行方向的 scale 补到 [128, 4] 的倍数，列方向补到 [4, 128] 的倍数）。列方向的数据和行方向形状相同、不转置，第 5 节讲原因。

### 2. current scaling 的量化器

`Float8CurrentScalingQuantizer` 的量化在 C++ 里分四步：

```cpp title="transformer_engine/pytorch/csrc/quantizer.cpp：Float8CurrentScalingQuantizer::quantize_impl（v2.18，节选）"
// Compute amax
if (compute_amax) {
  NVTE_SCOPED_GIL_RELEASE(
      { nvte_compute_amax_with_config(input.data(), out.data(), quant_config, stream); });
}

// Perform amax reduction if needed
if (with_amax_reduction) {
  // allreduce amax tensor
  c10d::AllreduceOptions opts;
  opts.reduceOp = c10d::ReduceOp::MAX;
  std::vector<at::Tensor> tensors = {amax_buf};
  NVTE_SCOPED_GIL_RELEASE({ amax_reduction_group->allreduce(tensors, opts)->wait(); });
}

// Compute scaling factor
NVTE_SCOPED_GIL_RELEASE({ nvte_compute_scale_from_amax(out.data(), quant_config, stream); });

// Cast to FP8
out.set_amax(nullptr, DType::kFloat32, out.defaultShape);  // Avoid atomic amax updates
NVTE_SCOPED_GIL_RELEASE({ nvte_quantize_v2(input.data(), out.data(), quant_config, stream); });
```

**说明**：

- 求 amax 是单独一个 kernel，读一遍输入；转换是另一个 kernel，再读一遍。`compute_amax` 为假时跳过第一步，用于前一个算子已经顺带算出 amax 的情形；
- 转换之前把输出的 amax 指针清空（注释：Avoid atomic amax updates），转换 kernel 就不再像 delayed scaling 那样往历史里写 amax；
- 归约是 `with_amax_reduction` 为真时才做的一次 all-reduce，插在求 amax 和转换之间。谁会打开它：`module/linear.py` 在序列并行时给列并行层的输入量化器、行并行层的输出梯度量化器设上张量并行组；`module/base.py` 在权重以 FP8 存放且是 DTensor 时给权重量化器设上分片所在的组。这几个张量都要在 FP8 下 all-gather，各卡必须用同一个 scale。TE 文档 `fp8_current_scaling.rst`：「Tensors that are gathered across nodes (e.g. input and gradient in sequence parallelism) require amax synchronization before quantization.」

### 3. 按块缩放的量化器与 scale 的形状

```python title="transformer_engine/pytorch/tensor/float8_blockwise_tensor.py：Float8BlockQuantizer（v2.18，节选）"
def __init__(
    self,
    fp8_dtype: Union[DType, tex.DType],
    *,
    rowwise: bool,
    columnwise: bool,
    amax_epsilon: float = 0.0,
    force_pow_2_scales: bool = True,
    block_scaling_dim: int = 2,
) -> None:
    super().__init__(rowwise=rowwise, columnwise=columnwise)
    self.dtype = DType.cast(fp8_dtype)
    self.block_len = 128
    ...

def get_scale_shape(self, shape: Iterable[int], columnwise: bool) -> Tuple[int, int]:
    # Flatten tensor to 2D
    dim0 = math.prod(shape[:-1])
    dim1 = shape[-1] if shape else 1
    ...
    # 128x128 block scaling
    if self.block_scaling_dim == 2:
        scale_dim0 = (dim0 + self.block_len - 1) // self.block_len
        scale_dim1 = (dim1 + self.block_len - 1) // self.block_len
        if columnwise:
            return (scale_dim1, round_up_to_nearest_multiple(scale_dim0, 4))
        return (scale_dim0, round_up_to_nearest_multiple(scale_dim1, 4))

    # 1x128 block scaling
    if columnwise:
        return (
            (dim0 + self.block_len - 1) // self.block_len,
            round_up_to_nearest_multiple(dim1, 4),
        )
    return (
        (dim1 + self.block_len - 1) // self.block_len,
        round_up_to_nearest_multiple(dim0, 4),
    )
```

**说明**：

- 张量先按「最后一维 × 其余各维之积」看成二维 [dim0, dim1]，矩阵乘的 K 维是最后一维；
- 128×128 时 scale 是 [⌈dim0/128⌉, ⌈dim1/128⌉]，列方向那份把两维对调；
- 1×128 时行方向的 scale 形状是 [⌈dim1/128⌉, dim0]：一行有 dim1/128 个 scale，存成「先按块号、再按行号」的转置布局，这是矩阵乘 kernel 读 scale 的顺序；
- `is_quantizable` 要求张量至少二维，最后一维和其余各维之积都是 128 的倍数；
- 2 的幂由 `force_pow_2_scales` 控制，在 C++ 的 `compute_scale_from_amax`（`transformer_engine/common/recipe/recipe_common.cuh`）里先算 448 / amax，再把 FP32 的尾数位清零（`scale_bits &= 0xFF800000`），等于向下取到 2 的整数次幂。

### 4. MXFP8 的量化器与 E8M0

`MXFP8Quantizer` 在 Python 这边只有 FP8 类型和两个 usage，块长 32 写在常量里，scale 的计算在 kernel 里：

```cpp title="transformer_engine/common/cast/mxfp8/quantize_mxfp8.cuh：每块的 scale（v2.18，节选）"
// 2. Compute E8M0 scaling factor
const e8m0_t biased_exponent =
    ptx::float_to_e8m0(thread_amax * Quantized_Limits<OType>::max_norm_rcp);
...
scales_colwise[scale_idx] = biased_exponent;

const float block_scale_inverse = ptx::exp2f_rcp<float>(biased_exponent);
```

```cpp title="transformer_engine/common/util/ptx.cuh：float_to_e8m0 的非 Blackwell 分支（v2.18，节选）"
uint32_t val_u32 = *reinterpret_cast<uint32_t *>(&val);
e8m0_t exponent = (val_u32 >> FP32_MANTISSA_BITS);
uint32_t mantissa = val_u32 & 0x7FFFFF;
// Round up exponent and deal with satfinite.
if ((mantissa > 0 && exponent != 0xFE) && !(exponent == 0 && mantissa <= 0x400000)) {
  ++exponent;
}
return exponent;
```

**说明**：

- `max_norm_rcp` 是 1/448，所以传进去的是 amax / 448；
- FP32 的指数位偏置也是 127，右移 23 位得到的就是 E8M0 的字节；尾数不为 0 时加 1，即第六章第 5 节的向上取整。Blackwell 上同一件事用一条 [PTX](# "tip: NVIDIA GPU 的虚拟汇编语言，CUDA 代码先编译成 PTX，再由驱动或 ptxas 编译成机器码。") 指令 `cvt.rp.satfinite.ue8m0x2.f32` 做（`rp` 是向正无穷舍入）；
- 存进 scale 张量的是这个字节；转换时用的是它的倒数 $$1/X$$（`exp2f_rcp`），乘到每个元素上。

### 5. 行方向与列方向：两份布局

线性层的一步里，输入和权重各被两个矩阵乘用到（$$x$$ 是 [M, K] 的输入，$$W$$ 是 [N, K] 的权重，$$dy$$ 是 [M, N] 的输出梯度）：

| 矩阵乘 | 公式 | 沿哪一维求和 | $$x$$ 怎样被读 | $$W$$ 怎样被读 |
|---|---|---|---|---|
| 前向 | $$y = x W^\top$$ | K | 按行（每行沿 K） | 按行（每行沿 K） |
| 输入的梯度 | $$dx = dy\, W$$ | N | 不用 | 按列（每列沿 N） |
| 权重的梯度 | $$dW = dy^\top x$$ | M | 按列（每列沿 M） | 不用 |

表：线性层一步里输入和权重被读的方向

按块缩放的矩阵乘要求块沿求和的那一维切：一块的元素共用一个 scale，乘加时这个 scale 才能提到求和外面（这部分 kernel 怎样处理每块的 scale，见[《GPU Kernel 工程（09）：量化与融合 kernel——推理系统的其余部分》的「scale 的三种粒度与 epilogue」](/quantization-and-fused-kernels.html#2-scale-的三种粒度与-epilogue)）。所以反向用到的「按列」那一份，块的方向和前向的不同。TE 文档：「Activations and weights use the rowwise version in the forward pass and the columnwise version in the backward pass.」各 recipe 怎样得到列方向那一份（SM 是 GPU 的计算能力版本号：TE 文档里 Ada 是 SM 8.9，Hopper 是 SM 9.0，Blackwell 从 SM 10.0 起）：

| recipe 与粒度 | 列方向那一份怎么来 | 和行方向那份数值相同吗 | 依据（v2.18） |
|---|---|---|---|
| delayed、current，SM 8.9 与 9.0 | 把 FP8 数据转置一份 | 相同：同一个 scale | `Float8TensorStorage.update_usage` 调 `_create_transpose`（`tex.fp8_transpose`） |
| delayed、current，SM 10.x 与 SM 13.0 起 | 不转置，行、列共用一份数据 | 只有一份 | `is_non_tn_fp8_gemm_supported()` 为真时 `update_usage` 不建转置 |
| 按块，1×128 | 从高精度输入另外量化，每列 128 个一块 | 一般不同 | `Float8BlockScaling` 的文档字符串；`quantize_transpose_vector_blockwise.cu` 第 3 步注释「calculate the amax of each column」 |
| 按块，128×128 | 同一个 kernel 把量化后的值转置写出，scale 也转置 | 相同 | `quantize_transpose_square_blockwise.cu` 把同一个 `scale_inv` 写进 `tile_scales_inv_c` 和 `tile_scales_inv_t` |
| MXFP8，1×32 | 从高精度输入另外量化，每列 32 个一块；数据不转置 | 一般不同 | `MXFP8BlockScaling` 的文档字符串；`MXFP8Quantizer.get_columnwise_shape` 返回原形状 |

表：五种情形下列方向那份数据的来源

**说明**：

- SM 8.9、9.0 的 FP8 矩阵乘只支持一种布局（TE 文档：Hopper「natively supports FP8 Matrix Multiplication only in TN layout」），按列读就得真转置一份；`is_non_tn_fp8_gemm_supported` 的条件是 SM 在 [10.0, 12.0) 或 ≥ 13.0；
- 「一般不同」：第七章第 9 节的实验里，1×128 的 scale 不取 2 的幂时两份几乎处处不同；取 2 的幂（默认）时只差落进次正规数区的一两个元素。两份不能互相推出，所以 `Float8BlockScaling` 和 `MXFP8BlockScaling` 的文档字符串都写着两份都从高精度输入量化（「both versions are computed from the high precision input to avoid double quantization errors」）。量化一个要在训练里用的张量，要读一遍高精度输入、写出两份 FP8 数据和两份 scale；
- 权重默认用 128×128，正是因为二维块的两份相同。TE 文档 `fp8_blockwise_scaling.rst`：「Experiments have shown that 2D scaling for weights is more helpful for numerical stability than for activations, so by default 1D scaling is used for activations – as it is more granular – and 2D scaling is used for weights.」

### 6. 硬件检查

能不能用哪种 recipe，由 `quantization.py` 里的几个函数按 GPU 的计算能力（SM 版本号）判断：

```python title="transformer_engine/pytorch/quantization.py：MXFP8 与按块缩放的硬件检查、默认 recipe（v2.18，节选）"
def _compute_mxfp8_support() -> Tuple[bool, str]:
    """Return if fp8 support is available"""
    if get_device_compute_capability() >= (12, 0):
        return False, "MXFP8 (for all gemm layouts) is not supported on 12.0+ architectures yet."
    if get_device_compute_capability() >= (10, 0):  # blackwell and above
        return True, ""
    return False, "Device compute capability 10.0 or higher required for MXFP8 execution."
...
def _compute_fp8_block_scaling_support() -> Tuple[bool, str]:
    """Return if fp8 block scaling support is available"""
    if get_device_compute_capability() >= (9, 0) and float(torch.version.cuda) >= 12.9:
        return True, ""
    return (
        False,
        "FP8 block scaled GEMM requires compute capability 9.0 or higher and CUDA >= 12.9.",
    )
...
def get_default_fp8_recipe() -> Recipe:
    ...
    if check_mxfp8_support()[0]:
        return MXFP8BlockScaling()
    if get_device_compute_capability() >= (12, 0):
        # This is a temporary restriction until MXFP8 is supported for all gemm layouts.
        return Float8CurrentScaling()
    return DelayedScaling()
```

| recipe | 检查的函数 | 条件 |
|---|---|---|
| `DelayedScaling`、`Float8CurrentScaling` | `_compute_fp8_support` | SM ≥ 9.0；SM 8.9 另要 cuBLASLt ≥ 12.1.3、CUDA ≥ 12.1；更早的不支持 |
| `Float8BlockScaling` | `_compute_fp8_block_scaling_support` | SM ≥ 9.0 且 CUDA ≥ 12.9；SM ≥ 10.0 上矩阵乘换成 MXFP8 来做 |
| `MXFP8BlockScaling` | `_compute_mxfp8_support` | SM 10.x；SM ≥ 12.0 明确不支持 |
| `NVFP4BlockScaling` | `_compute_nvfp4_support` | SM ≥ 10.0 |

表：各 recipe 的硬件条件（TE v2.18 源码里的检查）

**说明**：

- 检查发生在进入 autocast 时：`autocast.__enter__` 先调 `check_recipe_support`，不满足就抛 `RuntimeError`，消息就是上面代码里的字符串；`autocast_enter` 里再对 MXFP8、按块、NVFP4 各断言一次；
- 「SM ≥ 10.0 上矩阵乘换成 MXFP8」：`transformer_engine/pytorch/csrc/extensions/gemm.cpp` 的注释「Emulate the FP8 block scaling recipe with MXFP8 on Blackwell and newer as it is not natively supported by cublasLt」。这能成立，靠的是第六章第 5 节的结论：2 的幂的 FP32 scale 能原样换成 E8M0，一个 1×128 的 scale 复制成 4 个 1×32 的。TE 文档也写了 Blackwell 上只支持 2 的幂 scale；
- 不传 recipe 时（`autocast(recipe=None)`）用 `get_default_fp8_recipe()`：SM 10.x 上是 MXFP8，SM ≥ 12.0 上是 current scaling（注释写明是暂时的限制），其余（SM 8.9、9.0）是 delayed scaling。

## 九、什么时候选哪种

### 1. 第五章的约束在新 recipe 下

第五章的四条约束都来自「scale 是上一步留下的」。scale 取自这一步以后：

| 约束 | delayed | current | 按块、MXFP8 | 依据（TE v2.18） |
|---|---|---|---|---|
| 重计算要换回第一遍的状态 | 要；必须用 TE 的 `checkpoint` | 不要：同一个输入算两遍得到同一个 scale | 同 current | 暂存、换回、恢复三个方法开头都是「delayed scaling only function, noop for any other recipe」；第七章第 9 节两遍逐位相同 |
| 多卡同步 scale | 每步前向、反向各一次 all-reduce，归约所有模块的 amax；序列并行时强制 | 只在要 FP8 all-gather 的张量上，每次量化一次 all-reduce，插在前向、反向中间 | 不需要，scale 只管自己那一块 | `quantizer.cpp` 的 `quantize_impl`；文档：「The blockwise scaled tensor does not need any scale synchronization among the nodes.」 |
| 状态进 checkpoint | pickle 成 `uint8` 张量，默认拒绝加载 | `_extra_state` 是空张量 | 同 current | `get_extra_state` 对 `is_stateless_recipe` 返回 `torch.empty(0, dtype=torch.uint8)` |
| CUDA Graph | 登记、归约、更新放在回放之外 | 没有要放在回放之外的事 | 同 current | `add_fp8_tensors_to_global_buffer`：noop unless delayed scaling state is present |
| `torch.compile` | 不支持 | 可以 | 可以 | `check_recipe_support`：「DelayedScaling is not supported under torch.compile.」 |
| 同一模块在一个 autocast 里只能调一次 | 是（`reduce_amax` 打开时） | 没有这条 | 没有这条 | autocast 的文档字符串把这条限制写在 `recipe.reduce_amax==True` 上，只有 `DelayedScaling` 有这个字段 |
| 每次量化读几遍输入 | 一遍 | 两遍 | 一遍 | 第六章第 1 节 |
| 尖峰的那一步 | 截断，下一步才改正 | 不截断 | 不截断 | 第七章第 4 节：40.0 被截成 7.891 |

表：第五章的约束与其他几项差别在四种 recipe 下的对照

**说明**：

- 换成 current、按块或 MXFP8 以后，第五章讲的重计算、多卡归约、CUDA Graph 三件事都不再需要专门处理，checkpoint 里也不再有 scale；代价换成了别的东西：current 多读一遍，并在序列并行时把 all-reduce 插到前向中间；按块和 MXFP8 要存每块的 scale，训练时还要两份布局；
- 推理侧本来就没有这些约束（第五章第 4 节）。新 recipe 让训练侧的 FP8 线性层也变成了「这一次的输出只由这一次的输入决定」的算子。

### 2. 判断表

| 情形 | 选 | 依据 |
|---|---|---|
| GPU 是 SM 10.x | `MXFP8BlockScaling` | TE 在这类 GPU 上的默认（`get_default_fp8_recipe`）；文档 `fp8_blockwise_scaling.rst`：「MXFP8 is the preferred recipe on Blackwell」；1×32 粒度、无跨步状态 |
| GPU 是 SM 12.0 及以上 | `Float8CurrentScaling` | MXFP8 在这类 GPU 上检查不通过；TE 的默认就是它 |
| SM 9.0，张量里有量级差很多的部分（梯度的行、大的尖峰、通道异常值） | `Float8BlockScaling` | 第七章第 5、6 节：量级差到 $$10^5$$ 时整个张量一个 scale 有 44% 的元素变成 0（112 / 256），按块误差不变；尖峰 40000 时无尖峰的行误差 0.0572 对 0.0394；梯度用 E4M3，误差约为 E5M2 的一半（第 8 节）；要求 CUDA ≥ 12.9 |
| SM 8.9 或 9.0，CUDA 低于 12.9 | `Float8CurrentScaling` 或 `DelayedScaling` | 按块缩放的检查要求 CUDA ≥ 12.9；这两种只要求 SM ≥ 8.9 |
| 激活里有突发的尖峰 | 不选 `DelayedScaling` | 第七章第 4 节：尖峰那一步被截断，输出误差 0.62 |
| 要用 `torch.compile` 编译含 TE 模块的模型 | 不选 `DelayedScaling` | `check_recipe_support` 在编译时遇到它直接抛错 |
| 要 FP8 attention（`fp8_dpa`、`fp8_mha`） | 不选 `Float8BlockScaling` | 它的 `__post_init__` 断言「FP8 attention is not supported for Float8BlockScaling.」 |
| 量化这一步的显存带宽是瓶颈，且能接受第五章的约束 | `DelayedScaling` | 每次量化少读一遍输入（文档 `fp8_delayed_scaling.rst`：「this reduces tensor reads per quantization from two to one」） |

表：FP8 recipe 的选择（TE v2.18）

表里没有「哪种收敛更好」一列：TE v2.18 的源码和文档里能核实的只有上面这些条件，收敛性要在自己的模型上比。

## 十、接进训练框架

### 1. 用 autocast 选 recipe

TE 文档里 MXFP8 的 PyTorch 示例：

```python title="docs/features/low_precision_training/mxfp8/pytorch_mxfp8_example.py（TE v2.18，节选）"
import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import MXFP8BlockScaling, Format

# Create MXFP8 recipe
recipe = MXFP8BlockScaling(
    fp8_format=Format.E4M3,  # E4M3 (default) or HYBRID; pure E5M2 not supported
)

# Create a linear layer with bfloat16 parameters
layer = te.Linear(1024, 1024, params_dtype=torch.bfloat16)

# Forward and backward pass
inp = torch.randn(32, 128, 1024, dtype=torch.bfloat16, device="cuda")

with te.autocast(enabled=True, recipe=recipe):
    output = layer(inp)
    loss = output.sum()

loss.backward()
```

**说明**：

- 换 recipe 就是换传给 `autocast` 的对象，模块不用改。`autocast` 的另一个参数 `amax_reduction_group` 是 delayed scaling 在一步结束时归约 amax 用的组；current scaling 在序列并行时用的是模块自己的张量并行组（第八章第 2 节），不看这个参数；
- 反向在 autocast 之外调用，沿用前向时的设置（TE 文档 `introduction.rst`：「the `.backward()` call should be outside of it」）；
- `fp8_autocast` 在 v2.18 里是 `autocast` 的一层包装，调用时发 `DeprecationWarning`，参数名 `fp8_recipe`、`fp8_group` 对应 `recipe`、`amax_reduction_group`；
- 同一个模型可以分段用不同的 recipe：几个 autocast 依次包住不同的层，或者嵌套，里层覆盖外层（`introduction.rst` 的「Sequential contexts」「Nested contexts」）。

### 2. Megatron-LM 的开关

Megatron-LM 用两个配置项：`--fp8-format`（`TransformerConfig.fp8`，`e4m3` 或 `hybrid`，不设就不用 FP8）和 `--fp8-recipe`（`TransformerConfig.fp8_recipe`，默认 `delayed`）。把配置变成 TE recipe 的是 `get_fp8_recipe`：

```python title="megatron/core/fp8_utils.py：get_fp8_recipe（core_v0.18.0，节选）"
if config.fp8 == "e4m3":
    fp8_format = transformer_engine.common.recipe.Format.E4M3
elif config.fp8 == "hybrid":
    fp8_format = transformer_engine.common.recipe.Format.HYBRID
...
    if config.fp8_recipe == Fp8Recipe.delayed:
        fp8_recipe = TEDelayedScaling(
            config=config,
            fp8_format=fp8_format,
            override_linear_precision=(False, False, not config.fp8_wgrad),
        )
    elif config.fp8_recipe == Fp8Recipe.tensorwise and is_te_min_version("2.2.0.dev0"):
        fp8_recipe = transformer_engine.common.recipe.Float8CurrentScaling(
            fp8_format=fp8_format, fp8_dpa=config.fp8_dot_product_attention
        )
    elif config.fp8_recipe == Fp8Recipe.blockwise and is_te_min_version("2.3.0.dev0"):
        fp8_recipe = transformer_engine.common.recipe.Float8BlockScaling(
            fp8_format=fp8_format
        )
    elif config.fp8_recipe == Fp8Recipe.mxfp8:
        fp8_recipe = transformer_engine.common.recipe.MXFP8BlockScaling(
            fp8_format=fp8_format, fp8_dpa=config.fp8_dot_product_attention
        )
```

**说明**：

- `--fp8-recipe` 的五个取值：`delayed`、`tensorwise`（current scaling）、`blockwise`、`mxfp8`、`custom`（`megatron/core/enums.py` 的 `Fp8Recipe`）；
- **四种 recipe 都传 `fp8_format=fp8_format`**，所以 TE 给按块缩放和 MXFP8 定的默认格式 E4M3 在 Megatron-LM 里不起作用，要 `--fp8-format e4m3` 才是前向、反向都用 E4M3；设 `hybrid` 时反向用 E5M2；
- `--fp8-amax-history-len`、`--fp8-amax-compute-algo`、`--fp8-margin` 只进 `TEDelayedScaling`，对其他 recipe 没有作用；
- 包住前向的 `get_fp8_context` 对所有 recipe 都传同一个 `fp8_group`（`get_amax_reduction_group` 的结果），只有 delayed scaling 用到它；
- 几处只对 delayed scaling 的限制，都是配置校验时直接报错：
  1. `first_last_layers_bf16`（头尾几层用 bf16）：`TransformerConfig` 校验抛「Delayed scaling does not support first / last layer in BF16.」，`get_fp8_context` 里的注释给了原因：要逐层进出 FP8 上下文，amax 归约就不对了；
  2. 对 `moe_act`、`layernorm` 做重计算：抛「Delayed scaling does not support moe_act and layernorm recompute for fp8.」；
  3. `--fp8-param-gather` 配优化器的 CPU 卸载时，反过来要求必须是 `--fp8-recipe delayed`（`megatron/training/arguments.py` 的断言）；
- 4 bit 的 NVFP4 走另一组开关：`--fp4-format` 和 `Fp4Recipe`（`nvfp4`、`custom`），要求 TE ≥ 2.7.0.dev0。

### 3. 状态怎样进 checkpoint

第四章第 3 节的 `get_extra_state` 里有一行 `if is_stateless_recipe(recipe): return torch.empty(0, dtype=torch.uint8)`。哪些 recipe 算无状态，定义在 `transformer_engine/pytorch/_extra_state.py`：

```python title="transformer_engine/pytorch/_extra_state.py：各 recipe 的 checkpoint 策略（v2.18，节选）"
# Pickle keys that FP8 delayed scaling stores in its ``_extra_state``. This is
# purely a backward-compatibility hack for that recipe; any future stateful
# recipe is expected to checkpoint without pickling.
...
_RECIPE_POLICIES: dict[tuple[str, str], CheckpointExtraStatePolicy] = {
    (_RECIPE_MODULE, "DelayedScaling"): CheckpointExtraStatePolicy.STATEFUL_FP8_DELAYED_SCALING,
    (_RECIPE_MODULE, "Float8CurrentScaling"): CheckpointExtraStatePolicy.STATELESS,
    (_RECIPE_MODULE, "MXFP8BlockScaling"): CheckpointExtraStatePolicy.STATELESS,
    (_RECIPE_MODULE, "Float8BlockScaling"): CheckpointExtraStatePolicy.STATELESS,
    (_RECIPE_MODULE, "NVFP4BlockScaling"): CheckpointExtraStatePolicy.STATELESS,
    (_RECIPE_MODULE, "CustomRecipe"): CheckpointExtraStatePolicy.DYNAMIC,
}
```

**说明**：

- 用 current、按块、MXFP8、NVFP4 训练时，`state_dict` 里每个 TE 模块仍有 `<模块路径>._extra_state` 这个键，值是一个元素个数为 0 的 `uint8` 张量；加载时 `set_extra_state` 看到 `numel() == 0` 直接返回。Megatron-LM 照样把它包成 `ShardedObject` 存（第四章第 4 节）；
- `CustomRecipe` 是 `DYNAMIC`：要看它的量化器里有没有 delayed scaling 那一类，才知道有没有状态（`_has_delayed_scaling_state`）；
- 加载时 TE 先不执行地扫一遍 pickle（`_classify_extra_state_pickle`）：认出是 delayed scaling 的状态就要求 `NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1`，否则抛 `RuntimeError`，跟这次训练用的是什么 recipe 无关。所以从一个 delayed scaling 存下的 checkpoint 改用 MXFP8 接着训，加载这一步同样要设这个变量；新 recipe 的量化器不读 scale 和历史，这份状态加载进来也用不上；
- 源码注释里那句「any future stateful recipe is expected to checkpoint without pickling」说的是 TE 对以后新增的有状态 recipe 的要求：不再用 pickle 存。

## 十一、带跨步状态的算子的共同点与验收

### 1. 状态的四个问题

训练里带跨步状态的算子有两类：优化器（[《融合优化器》](/fused-optimizer-operators.html#二adamw-的一步算什么)）和 delayed scaling 的 FP8 线性层。推理侧跨步的状态是 KV cache。三者对照：

| 问题 | 优化器状态（AdamW） | FP8 的 scale 与 amax 历史（TE delayed scaling） | 推理侧的 KV cache |
|---|---|---|---|
| 是什么 | 每个参数一份 $$m$$、$$v$$，加步数 | 每个模块：前向 scale [3]、历史 [L, 3]，反向 [2]、[L, 2] | 每个请求、每层、每个已处理 token 的 K 和 V |
| 多大 | 参数的 2 倍：Llama 3 8B 是 64.2 GB | 每个模块约 20 KiB（L = 1024） | 随并发请求数和上下文长度涨 |
| 存在哪 | 优化器对象的 `self.state[p]` 字典，张量和参数同设备 | 模块的 `fp8_meta` 字典，GPU 上；同时被全局缓冲引用 | 引擎预先分配的一大块显存，按块分给请求 |
| 谁更新、何时 | 优化器的 `step()`，每步一次，在反向之后 | 量化 kernel 在前向、反向里写当前步的 amax；全局管理器在前向结束、反向结束时各更新一次 scale | attention 算子，每生成一个 token 追加一次 |
| 活多久 | 整个训练任务，跨进程重启 | 整个训练任务，跨进程重启 | 到请求结束（或被前缀缓存留用），不跨进程 |
| 怎样进 checkpoint | `optimizer.state_dict()`，键是参数的序号；惰性创建，没走过一步时是空的 | `get_extra_state()`，pickle 成 `uint8` 张量，键是 `<模块路径>._extra_state` | 不进 |
| 丢了会怎样 | 不报错；$$m$$、$$v$$ 从 0 重新累积，步数从 1 开始，头一段更新量偏离 | 不报错；scale 回到 1，第一步量化严重失真，之后随历史重建恢复 | 该请求从头重算 |
| 重计算时 | 不涉及，优化器不在前向里 | 第二遍前向要换回第一遍之前的状态，结束后恢复 | 不涉及，推理没有反向 |
| 多卡时 | 跟着参数切分，各卡更新自己的那片，不通信 | 默认把 amax 在组内取最大，一步两次 all-reduce；关掉则每卡都要存 | 每卡存自己那一份注意力头对应的 K、V |
| CUDA Graph 下 | 步数要在 GPU 上，参数组要设 `capturable` | 状态张量地址固定；归约与更新放在回放之外 | 缓存是预先分配、地址固定的显存，每步变的是传入的索引 |

表：两类训练状态与推理侧 KV cache 的对照

**说明**：

- 两类训练状态的共同点是最后几行之前的那一行：**丢了不报错**。它们都有一个合法的初值（0 和 1），算子拿着初值照样能算，只是算出来的东西和不中断的训练不一样。所以这类算子的验收必须包含「存、读、再走一步」的对照；
- 它们和 KV cache 的分界在「活多久」：KV cache 是可以重算出来的缓存，训练状态是算不回来的历史；
- 两类之间的差别在大小和更新者。优化器状态大，更新它的就是这个算子本身，约束集中在访存和 checkpoint 的体积上；FP8 状态小，但由前向里的算子顺带更新，于是被重计算、多卡、图捕获逐一牵扯。

写一个带跨步状态的新算子，对着这张表的行逐个回答，就是它的设计文档。current scaling、按块缩放和 MXFP8 不在这张表里：它们没有跨步状态，表里除了「是什么」，每一行都是「不涉及」。

### 2. 测试与验收

| 验收项 | 有状态的前向算子（delayed scaling） | scale 取自这一步的算子（current、按块、MXFP8） |
|---|---|---|
| 数值对不对 | 与一个无状态的参考实现比：把参考实现的 scale 设成被测算子当步用的值，输出应一致 | 与参考实现逐元素比：同样的块、同样的 scale 规则（2 的幂、向上或向下取），量化后的值应逐位相同 |
| 状态更新对不对 | 手算一段 amax 序列，逐步比 scale 和历史的每一行；amax 为 0 或 inf 时 scale 不变 | 不涉及；改测边界：amax 为 0 的块，按块缩放的 scale 取 1，MXFP8 的 E8M0 字节是 0（$$X = 2^{-127}$$）；形状不是块长整数倍时 `is_quantizable` 为假 |
| checkpoint | 存、读、再走一步，与不中断的一致；另查加载的返回值里没有缺 `_extra_state` | `_extra_state` 是空张量；只恢复权重时下一步与不中断的逐位相同 |
| 重放 | 开、关重计算各跑一次，同一个种子，比梯度 | 不暂存状态，重算两遍前向逐位相同 |
| 多卡 | 开归约时各 rank 的 scale 相等；关归约时每个 rank 的状态都进了 checkpoint | current 在序列并行时各 rank 的 scale 相等；按块、MXFP8 不需要同步 |
| 两份布局 | 不涉及 | 1×128、1×32 的行、列两份分别从高精度输入量化；128×128 的两份互为转置 |
| 确认真的被选中 | 打印模块的 `fp8_meta["recipe"]`；看 scale 是否离开了初值 1 | 打印 `fp8_meta["recipe"]`；看量化后张量的类型（`Float8Tensor`、`Float8BlockwiseQTensor`、`MXFP8Tensor`） |

表：FP8 训练算子的验收清单

现成的测试在哪：

- TE v2.18 的 `tests/pytorch/test_recipe.py`：`test_fp8_scale_update_with_linear_module`、`test_scale_update_numeric_scenarios` 测 delayed scaling 的更新；`test_stateless_pickled_extra_state_is_ignored` 测无状态 recipe 的 `_extra_state`；
- `tests/pytorch/test_float8_current_scaling_exact.py` 的 `test_current_scaling_quantization_versus_reference`、`tests/pytorch/test_float8_blockwise_scaling_exact.py` 的 `test_quantization_block_tiling_versus_reference`：和 `tests/pytorch/references/` 下的纯 PyTorch 参考实现逐位比。scale 的参考算法在 `references/quantize_scale_calc.py`，取 2 的幂用的是 `torch.frexp`；
- 本文的练习脚本：`fake_fp8_linear.py` 的第 2 至 4 段对应左列的 checkpoint 和重放；`fp8_scaling_recipes.py` 的第 1、7、8 段对应右列的数值、两份布局、checkpoint 与重放。

## 十二、本文小结

1. **delayed scaling 用历史的 amax 定这一步的 scale**，省掉量化前求 amax 的那一遍读和插在前向中间的通信，换来的是跨步状态：TE 的每个 `Linear` 前向 `scale` [3]、`amax_history` [L, 3]，反向 [2]、[L, 2]。前向只读 scale、只写历史第 0 行；退出 autocast 时归约 amax、更新 scale、滚动历史。
2. **这份状态经 `get_extra_state` pickle 成 `uint8` 张量进 checkpoint**，因为它在第一次前向时才创建，不能登记成 buffer。TE v2.18 默认拒绝加载这份 pickle，要设 `NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1`；空的 `_extra_state` 被静默跳过。
3. **跨步状态带来三条约束**：重计算时第二遍前向要换回第一遍之前的 scale 和历史（Megatron-LM 因此在 FP8 时改用 TE 的 `checkpoint`）；多卡时默认把 amax 在组内取最大，关掉则每个 rank 都要存状态；CUDA Graph 下状态要在 GPU 上、地址不变，更新放在回放之外。推理侧的 scale 加载时定死，三条都不存在。状态丢了不报错，验收必须有「存、读、再走一步」的对照。
4. **TE v2.18 另有三种 FP8 recipe，scale 都取自这一步**：`Float8CurrentScaling` 整个张量一个 FP32 scale；`Float8BlockScaling` 默认激活和梯度 1×128、权重 128×128，FP32 scale 取 2 的整数次幂；`MXFP8BlockScaling` 每 32 个一块，scale 是 E8M0。三者的状态类里没有张量。
5. **E4M3 每个 2 的幂区间只有 8 个值**，正规数的相对误差不超过 6.25%，小于 $$2^{-6}$$ 进次正规数区、小于 $$2^{-10}$$ 舍成 0。scale 取 2 的幂时只改指数不改尾数，所以同一个 scale 管的数都在正规数区时，current（scale 取 2 的幂）、1×128、MXFP8 的结果逐位相同；粒度的作用只是让量级差很多的部分各自不掉进次正规数区。第七章的实验里：比最大的一行小 $$10^5$$ 倍的那一行，整个张量一个 scale 时 44% 的元素被舍成 0，按块时误差不变；尖峰 40000 让无尖峰的行误差从 0.0399 涨到 0.0572，按块不受影响；每行一列 50000 的通道异常值，其余列的误差 current 0.0613、1×128 0.0538、MXFP8 0.0359，块越短被拖累的数越少。比粒度要按行统计、数变成 0 的元素，全局误差会被尖峰行主导。反向梯度上，整个张量一个 scale 的 recipe 默认用 E5M2 换范围，误差约是按块 E4M3 的两倍。
6. **1×128、1×32 的块，行方向和列方向分到的元素不同**，反向用的那份必须从高精度输入另外量化；128×128 的两份互为转置，这是权重默认用二维块的原因。per-tensor 的 scale 在 SM 8.9、9.0 上转置 FP8 数据即可，SM 10.x 上不用转置。
7. **硬件**：delayed 与 current 要 SM ≥ 8.9；按块要 SM ≥ 9.0 且 CUDA ≥ 12.9，SM ≥ 10.0 上矩阵乘换成 MXFP8 做；MXFP8 只在 SM 10.x。不传 recipe 时，TE 在 SM 10.x 上用 MXFP8，SM ≥ 12.0 上用 current，其余用 delayed。`DelayedScaling` 不能用于 `torch.compile`。
8. **接入**：TE 里换 recipe 就是换传给 `autocast` 的对象；Megatron-LM 用 `--fp8-format` 打开 FP8、`--fp8-recipe` 选 recipe（默认 `delayed`），格式总是取 `--fp8-format`。无状态 recipe 的 `_extra_state` 是空张量；从 delayed 的 checkpoint 改用别的 recipe，加载时仍要设那个环境变量。

**落地顺序**：

1. 先写 CPU 上的模拟版，把「读 scale、量化、写 amax、更新 scale」几个时刻分开，用手算的几步核对；
2. 依次过 checkpoint、重计算、多卡三项测试，确认只恢复权重时结果确实不同；
3. 换成真实的 E4M3 舍入，加 current 与按块两种，current 的 scale 也取 2 的幂跑一遍，把粒度和取整分开；输入至少有大的尖峰、跨行量级差、行内通道异常值三类，按行算误差、数变成 0 的元素，不只看全局误差；
4. 按 GPU 的 SM 版本和 CUDA 版本查第九章的判断表选 recipe，在 `autocast` 里换上，确认量化后张量的类型对了；
5. 换成无状态的 recipe 后，复查第五章的三条约束是否还在代码里被特殊处理（TE 的 `checkpoint`、关掉的 `torch.compile`、CUDA Graph 的登记），不再需要的可以去掉。

配套代码：[`operator-development/training-only-operators/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/training-only-operators)，`fake_fp8_linear.py` 是第三、五章的假 FP8 线性层、两种存法和重计算的对照（量化用「舍入到整数」模拟）；`fp8_scaling_recipes.py` 是第六、七章的四种 recipe，用 `torch.float8_e4m3fn` 做真实的 E4M3 舍入。两个脚本只依赖 PyTorch，在笔记本的 CPU 上就能跑；文中贴的输出是在一台 Intel Mac、PyTorch 2.2.2（CPU）上跑出来的。矩阵乘都是 float32 的模拟，不是 FP8 矩阵乘。第四、八章的 Transformer Engine 需要 NVIDIA 显卡（FP8 矩阵乘要求 SM 8.9 及以上，各 recipe 的条件见第八章第 6 节），本文只读它们的源码，没有运行。

## 十三、自测

1. delayed scaling、历史长度 4、取最大。某个量化点滚动后的历史是 [0, 1.0, 4.0, 2.0]（第 0 行到第 3 行），当前 scale 是 112。这一步输入的 amax 是 1.5。这一步用的 scale 是多少？这一步结束后 scale 和历史各是什么？

   <details markdown="1"><summary>答案</summary>
   这一步用的是已经算好的 112。前向把 1.5 写进第 0 行，历史变成 [1.5, 1.0, 4.0, 2.0]；取最大是 4.0，scale = 448 / 4.0 = 112，不变。滚动：整体上移一行，第 0 行移到最后，得到 [1.0, 4.0, 2.0, 1.5]，再把第 0 行清零，历史是 [0, 4.0, 2.0, 1.5]，最旧的 1.0 被丢掉。
   </details>

2. TE 的 delayed scaling 状态为什么不登记成 buffer，而走 `get_extra_state`？从一个没开 FP8 的 checkpoint 接着做 FP8 训练，加载时会发生什么，第一步用的 scale 是多少？

   <details markdown="1"><summary>答案</summary>
   状态张量在模块构造时还不存在：`fp8_meta` 里的 `scaling_fwd`、`scaling_bwd` 要到第一次在 FP8 上下文里前向时才按当时的配方创建，形状取决于配方的历史长度和模块的矩阵乘个数；buffer 要求构造时登记。没开 FP8 时保存的 `_extra_state` 是空的 `uint8` 张量，`set_extra_state` 看到 `numel() == 0` 直接返回，不报错；状态在第一次前向时按初值创建，scale 全 1、历史全 0，第一步用 scale 1 量化。
   </details>

3. 打开激活重计算和 delayed scaling。如果用 `torch.utils.checkpoint` 而不是 TE 的 `checkpoint` 包住一段含 TE 线性层的网络，会出什么问题？程序会报错吗？

   <details markdown="1"><summary>答案</summary>
   第一遍前向用旧的 scale 量化；退出 autocast 时 scale 被更新。反向里重算这一段时，`torch.utils.checkpoint` 不会设置 TE 的「重计算第二遍」标记，模块不会换回第一遍之前的 scale 和历史，第二遍用的是更新后的 scale，量化结果和第一遍不同，求出的梯度对应的不是第一遍那个前向。程序不报错。TE 的 `checkpoint` 用 `activation_recompute_forward` 标出两遍，模块在 `prepare_forward` 里暂存和换回状态，在 `end_forward` 里恢复；Megatron-LM 在配置了 `fp8` 时就是为此改用 `te_checkpoint`。
   </details>

4. current scaling、scale 不取 2 的幂。一个张量的 amax 是 4.0，里面有一个元素 1e−5。量化再还原后它是多少？误差多大？

   <details markdown="1"><summary>答案</summary>
   scale = 448 / 4.0 = 112，1e−5 × 112 = 0.00112，小于 $$2^{-6}$$，在次正规数区，间距 $$2^{-9}$$ ≈ 0.001953。0.00112 / 0.001953 ≈ 0.57，舍入到 1 个间距，即 0.001953，除回 112 得 1.744e−5，误差 +74%。
   </details>

5. 一个 MXFP8 块的 amax 是 0.9。E8M0 存的字节是多少？块里的 0.9 还原后是多少？

   <details markdown="1"><summary>答案</summary>
   0.9 / 448 ≈ 0.00201，落在 $$2^{-9}$$ ≈ 0.00195 和 $$2^{-8}$$ ≈ 0.0039 之间，向上取到 $$X = 2^{-8}$$，字节是 −8 + 127 = 119。0.9 / $$2^{-8}$$ = 230.4，在 [128, 256) 里间距 16，离 224 差 6.4、离 240 差 9.6，舍入到 224，乘回 $$2^{-8}$$ 是 0.875。
   </details>

6. 在 Hopper 上用 `Float8BlockScaling` 的默认设置训练。权重和激活各用什么块？反向用到的列方向那一份，各是怎样得到的？

   <details markdown="1"><summary>答案</summary>
   权重 128×128，激活（和梯度）1×128。权重的列方向那份由同一个量化 kernel 把量化后的值和 scale 一起转置写出，和行方向那份数值相同，因为 128×128 的块转置后还是同一块。激活的列方向那份要从高精度输入另外量化一遍，每列 128 个一块，和行方向那份一般不同（scale 取 2 的幂时只在落进次正规数区的少数元素上不同）。
   </details>

7. 用 `Float8CurrentScaling` 训练，打开激活重计算。从 scale 这一点看，第二遍前向会和第一遍不一致吗？TE 的暂存、换回、恢复三个方法做了什么？

   <details markdown="1"><summary>答案</summary>
   不会。scale 只由这一次的输入定，第二遍前向的输入和第一遍相同，amax 相同，scale 相同。`copy_forward_fp8_meta_tensors_for_recompute`、`get_old_fp8_meta_tensors_for_recompute`、`restore_fp8_meta_tensors` 一开头检查 `_has_delayed_scaling_state`，不是 delayed scaling 就直接返回，什么也不做。
   </details>

8. 用 `MXFP8BlockScaling` 训练时存下的 checkpoint，每个 TE 模块的 `_extra_state` 是什么？反过来，加载一个用 `DelayedScaling` 存下的 checkpoint 接着用 MXFP8 训练，不设任何环境变量，会怎样？

   <details markdown="1"><summary>答案</summary>
   键 `<模块路径>._extra_state` 还在，值是元素个数为 0 的 `uint8` 张量：`get_extra_state` 看到 `is_stateless_recipe` 为真就返回 `torch.empty(0, dtype=torch.uint8)`。加载 delayed scaling 的 checkpoint 时，`set_extra_state` 先不执行地扫描 pickle，认出 delayed scaling 的状态键，没有设 `NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1` 就抛 `RuntimeError`（「Refusing to load pickled Transformer Engine extra state for」开头），跟这次用什么 recipe 无关。
   </details>

9. 一台 H100（SM 9.0）、CUDA 12.8 的机器，用 `te.autocast(enabled=True, recipe=Float8BlockScaling())` 会怎样？不传 recipe 呢？

   <details markdown="1"><summary>答案</summary>
   进入 autocast 时 `check_recipe_support` 调 `check_fp8_block_scaling_support`，要求 SM ≥ 9.0 且 CUDA ≥ 12.9，不满足，抛 `RuntimeError`：「FP8 block scaled GEMM requires compute capability 9.0 or higher and CUDA >= 12.9.」。不传 recipe 时用 `get_default_fp8_recipe()`：MXFP8 检查不过（要 SM 10.x），SM 也不到 12.0，返回 `DelayedScaling()`。
   </details>

10. 一个 [8, 256] 的激活，每行第 5 列是 50000，其余列是标准正态，scale 取 2 的幂。分别用整个张量一个 scale、1×128、MXFP8，每行有几个数和这个异常值共用 scale？它们的 scale 是多少？和异常值不共用 scale 的数，还原误差大致多少？

   <details markdown="1"><summary>答案</summary>
   整个张量一个 scale：255 个；1×128：同一块里的 127 个；MXFP8：同一个 32 元素块里的 31 个。共用的 scale 由 50000 定，448 / 50000 = 0.00896，向下取到 2 的幂是 $$2^{-7}$$（MXFP8 的还原系数是 $$2^{\lceil \log_2(50000/448) \rceil} = 2^7$$，量化效果相同）；标准正态的数乘 $$2^{-7}$$ 后大多小于 $$2^{-6}$$，落进次正规数区。不共用的数有自己的 scale，回到 E4M3 正常的 2.7% 左右（第七章第 7 节：0.0266、0.0280）。
   </details>

[^q0]: delayed scaling 的状态是每个 TE 模块的 `scale` 和 `amax_history`（`Linear` 前向 [3] 与 [L, 3]，反向 [2] 与 [L, 2]，L 默认 1024），存在模块的 `fp8_meta` 字典里，同时被 `FP8GlobalStateManager` 的全局缓冲引用；第一次在 FP8 上下文里前向时才按配方创建，所以不能登记成 buffer。它经 `get_extra_state()` 连同配方一起 pickle 成一个 `uint8` 张量，以 `<模块路径>._extra_state` 为键进 `state_dict`；TE v2.18 加载时默认拒绝这份 pickle，要设 `NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1`。丢了不报错：scale 回到 1，第一步量化严重失真。详见[第三章](#三自己实现一个带-amax-历史的假-fp8-线性层)、[第四章](#四transformer-engine-的-delayed-scaling-实现)。

[^q1]: 前向里，量化 kernel 读 `scale_fwd`，并把本步的 amax 写进 `amax_history_fwd` 的第 0 行；退出最外层 autocast 且在记录梯度时，`FP8GlobalStateManager` 把所有模块的第 0 行拼成一个张量，按 `reduce_amax` 在进程组里做一次取最大的 all-reduce，再一次更新全部模块的 scale 并滚动历史。反向同理，读写 `scale_bwd` 那一份，由前向时排第一的 FP8 模块在反向结束时触发更新。重计算要求第二遍前向用第一遍之前的 scale 和历史：TE 在第一遍之前复制一份，第二遍之前换回，第二遍结束后恢复更新后的值，所以必须用 TE 自己的 `checkpoint`。多卡要求同一组里的 scale 一致：默认归约 amax，序列并行时强制；关掉归约则每个 rank 都要把自己的状态存进 checkpoint。详见[第四章](#四transformer-engine-的-delayed-scaling-实现)、[第五章](#五跨步状态带来的约束)。

[^q2]: `Float8CurrentScaling` 用这一步整个张量的 amax，scale = 448 / amax，FP32；`Float8BlockScaling` 用这一步每块的 amax，块是 1×128（默认用于激活和梯度）或 128×128（默认用于权重），FP32 的 scale 默认向下取到 2 的整数次幂；`MXFP8BlockScaling` 每 32 个一块，还原系数 $$X = 2^{\lceil \log_2(\text{amax}/448) \rceil}$$ 以 E8M0（1 字节，只存指数）保存。三者的状态类里没有张量，于是重计算不用换回状态（TE 的暂存、换回、恢复三个方法对非 delayed 直接返回），`_extra_state` 是空张量，CUDA Graph 下没有要放在回放之外的更新，`torch.compile` 可以用；current 只在序列并行时对要 all-gather 的张量做一次 all-reduce，按块和 MXFP8 不需要同步 scale。代价是 current 每次量化多读一遍输入，1×128、1×32 的块在训练时要从高精度输入量化行、列两份。按块和 MXFP8 的误差优势只在同一个 scale 管的范围里有数比 amax 小 2.9 万倍以上时出现（大的尖峰、跨行量级差、行内通道异常值，最后一种 1×32 明显好于 1×128）；数都在正规数区时，2 的幂的 scale 下三种粒度逐位相同。选择：SM 10.x 上用 MXFP8，SM 12.0 及以上用 current（两者都是 TE 在这类 GPU 上的默认）；SM 9.0、CUDA ≥ 12.9 且张量里有量级差很多的部分时用按块；激活有尖峰或要 `torch.compile` 时不选 delayed。详见[第六章](#六不带跨步状态的三种-scale-算什么)、[第七章](#七在假-fp8-线性层上加-current-与按块两种)、[第八章](#八transformer-engine-里的其他-recipe)、[第九章](#九什么时候选哪种)。
