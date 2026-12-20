---
layout: post
series: operator-development
title: "算子开发（12）：融合优化器"
subtitle: "Fused Optimizers: Three Implementations of AdamW, How Frameworks Choose, and Optimizer State"
tags: [Operator, Kernel, PyTorch, Optimizer, Training, AI-Infra]
catalog: true
updated: 2026-12-20
redirect_from:
  - /training-only-operators-fused-optimizers-and-stateful-fp8.html
comments_path: /training-only-operators-fused-optimizers-and-stateful-fp8.html
---

推理引擎里的算子，输出由这一次的输入和加载时定下的权重决定。优化器的一步不是这样，推理侧也找不到对应物：它不在模型的前向里，每步训练的最后调用一次，把全部参数原地改掉；它的输入除了参数和梯度，还有上一步留下的两份和参数一样大的张量。

这两份张量是**跨步的状态**：这一步算出来的东西，下一步还要用。状态一旦存在，就有四个推理算子不用回答的问题：它存在哪里、谁在什么时候更新它、怎样进 [checkpoint](# "tip: 训练中途保存的快照：模型参数、优化器状态、步数等，用来中断后接着训练。本文里 checkpoint 都指这个意思；「激活重计算」另用「重计算」一词。")、一段计算被重放时怎么办。训练里另一类带跨步状态的算子是 FP8 线性层的缩放系数，它的状态很小、约束却多，见[《FP8 训练算子：缩放系数从哪来》](/fp8-training-operators.html)。

本文用 Llama 3 8B（8,030,261,248 个参数）做账，源码对着 PyTorch v2.14.0、Transformer Engine v2.18、Megatron-LM core_v0.18.0 和 torchtitan v0.3.0。核心问题：

> **优化器的一步，状态存在哪里，怎样进 checkpoint？[^q0] PyTorch 的 AdamW 有三种实现，它们各把一步变成多少次算子调用、读写多少字节，没有指定时默认用哪种？[^q1]**

## 一、总览

本文按**一步的开销从哪来**组织。优化器的状态是参数的两倍，一步的开销全在读写这些状态上，所以几种实现的差别就是「读写几遍」。先讲公式和状态有多大，再自己把同一个公式写成三种形状，然后对照 PyTorch 的三种实现、训练框架怎样在几个库之间选，接着是自己写一个融合优化器要交什么，最后是状态带来的约束和验收。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：从 AdamW 的公式到交付一个融合优化器
flowchart TB
    C2["<b>AdamW 的一步算什么（第二章）</b><br/>• 公式与两步手算<br/>• 状态是每个参数一份 m、v，加步数<br/>• 8B 参数时状态占 64 GB"]
    C3["<b>自己实现三种写法（第三章）</b><br/>• 单张量循环、foreach、逐元素融合<br/>• 与 torch.optim.AdamW 逐步比对"]
    C4["<b>PyTorch 里的三种实现（第四章）</b><br/>• 三个函数与 _fused_adamw_ 的 kernel<br/>• 默认选择、fused 的限制、与 GradScaler 的配合<br/>• 调用次数、kernel 启动次数、访存量"]
    C5["<b>训练框架怎样选（第五章）</b><br/>• torchtitan 默认 fused<br/>• Megatron-LM 在三个库之间回退<br/>• 什么时候选哪种"]
    C6["<b>自己写一个融合优化器（第六章）</b><br/>• 张量列表上的原地算子 schema<br/>• Optimizer 子类、state_dict、测试"]
    C7["<b>优化器状态的约束与验收（第七章）</b><br/>• 和重计算、多卡归约无关<br/>• CUDA Graph 要 capturable<br/>• 验收清单与现成的测试"]
    C2 -- "公式落成代码" --> C3
    C3 -- "对照真实源码" --> C4
    C4 -- "框架在几个库之间选" --> C5
    C5 -- "现有的都不合用时" --> C6
    C6 -- "交付前：状态牵出的要求" --> C7
    classDef opt fill:#e3f2fd,stroke:#1565c0
    class C2,C3,C4,C5,C6,C7 opt
```

**说明**：

- **算什么**：AdamW 一步的公式，2 个参数手算两步，状态的内存账（[第二章](#二adamw-的一步算什么)）。
- **自己实现**：同一个公式的三种写法，各发起多少次算子调用（[第三章](#三自己实现三种写法)）。
- **PyTorch 的实现**：`_single_tensor_adam`、`_multi_tensor_adam`、`_fused_adam` 和 CUDA kernel，默认选择与限制（[第四章](#四pytorch-里的三种实现)）。
- **框架怎样选**：torchtitan、Megatron-LM、Transformer Engine 的做法和一张判断表（[第五章](#五训练框架怎样选优化器实现)）。
- **自己写**：schema、`Optimizer` 子类、`state_dict`、测试（[第六章](#六自己写一个融合优化器要交什么)）。
- **约束与验收**：重计算、多卡、CUDA Graph 对优化器状态的要求，验收清单（[第七章](#七优化器状态的约束与验收)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | AdamW 的一步算什么 | 公式<br/>2 个参数手算两步<br/>状态占多少内存 |
| 三 | 自己实现三种写法 | 单张量循环<br/>foreach<br/>逐元素融合<br/>与 `torch.optim.AdamW` 比对 |
| 四 | PyTorch 里的三种实现 | 三个函数<br/>`_fused_adamw_` 的 schema 与 kernel<br/>按块分批<br/>默认选择与限制<br/>与 `GradScaler` 的配合<br/>调用次数、启动次数、访存量 |
| 五 | 训练框架怎样选 | torchtitan<br/>Megatron-LM 的三级回退<br/>Transformer Engine 的 `FusedAdam`<br/>DTensor 的要求<br/>判断表 |
| 六 | 自己写一个融合优化器 | schema<br/>`step` 里怎样调<br/>状态进 `state_dict`<br/>测试 |
| 七 | 优化器状态的约束与验收 | 重计算与多卡<br/>CUDA Graph 与 `capturable`<br/>验收清单 |
| 八 | 本文小结 |  |
| 九 | 自测 | 5 道题 |

表：本文的章节安排
## 二、AdamW 的一步算什么

### 1. 公式

优化器拿到的是每个参数 $$p$$ 和它的梯度 $$g$$。[AdamW](# "tip: Adam 加上解耦的权重衰减：衰减直接乘在参数上，不混进梯度里。LLM 训练的默认优化器。") 为每个参数额外记两个数：

- $$m$$：梯度的滑动平均（一阶矩），PyTorch 里叫 `exp_avg`；
- $$v$$：梯度平方的滑动平均（二阶矩），PyTorch 里叫 `exp_avg_sq`。

第 $$t$$ 步（$$t$$ 从 1 开始，$$\eta$$ 是学习率，$$\lambda$$ 是权重衰减系数）依次做四件事：

$$
\begin{aligned}
p &\leftarrow p\,(1 - \eta\lambda) && \text{权重衰减} \\
m &\leftarrow \beta_1 m + (1-\beta_1)\, g && \text{一阶矩} \\
v &\leftarrow \beta_2 v + (1-\beta_2)\, g^2 && \text{二阶矩} \\
p &\leftarrow p - \eta \, \frac{m / (1-\beta_1^t)}{\sqrt{v / (1-\beta_2^t)} + \epsilon} && \text{更新}
\end{aligned}
$$

**说明**：

- 权重衰减让每个参数每步缩小一点，和梯度无关；
- $$m$$、$$v$$ 从 0 开始。头几步它们被初值 0 拉低，除以 $$1-\beta_1^t$$、$$1-\beta_2^t$$ 把这个偏差补回来，叫偏差修正。$$t$$ 越大，修正项越接近 1；
- 更新量是「修正后的 $$m$$」除以「修正后的 $$v$$ 开方」，再乘学习率。分子分母同量纲，所以更新量的大小由学习率定，不随梯度的大小变。

公式里每个参数的每个元素各算各的，没有跨元素的求和。写成循环就是：

```python title="AdamW 一步的逐元素循环（示意）"
for i in range(numel):                    # 每个元素互不相干
    p[i] = p[i] * (1 - lr * wd)
    m[i] = beta1 * m[i] + (1 - beta1) * g[i]
    v[i] = beta2 * v[i] + (1 - beta2) * g[i] * g[i]
    m_hat = m[i] / (1 - beta1**t)
    v_hat = v[i] / (1 - beta2**t)
    p[i] = p[i] - lr * m_hat / (v_hat**0.5 + eps)
```

这个循环体读 `p[i]`、`g[i]`、`m[i]`、`v[i]` 各一次，写 `p[i]`、`m[i]`、`v[i]` 各一次。后面三种实现的差别，就是这个循环体被拆成了几遍。公式的来历和 Adam 与 AdamW 的区别见[《深度学习基础（06）：优化器——从 SGD 到 AdamW 与学习率调度》](/optimizers-from-sgd-to-adamw.html#五adamw-与-l2-正则的区别)。

### 2. 两个参数手算两步

取 $$p = [1.0, -0.5]$$，$$\eta = 0.01$$，$$\beta_1 = 0.9$$，$$\beta_2 = 0.95$$，$$\lambda = 0.1$$，$$\epsilon = 10^{-8}$$（小到不影响下面保留的位数）。第一步的梯度是 $$[0.2, -0.01]$$，第二步是 $$[0.1, -0.03]$$。

第一步（$$t = 1$$，修正项 $$1-\beta_1 = 0.1$$、$$1-\beta_2 = 0.05$$）：

| 量 | 第 0 个参数 | 第 1 个参数 |
|---|---:|---:|
| 权重衰减后 $$p \times 0.999$$ | 0.999 | −0.4995 |
| $$m = 0.1 g$$ | 0.02 | −0.001 |
| $$v = 0.05 g^2$$ | 0.002 | 0.000005 |
| 修正后 $$m / 0.1$$ | 0.2 | −0.01 |
| 修正后 $$\sqrt{v / 0.05}$$ | 0.2 | 0.01 |
| 更新量 $$-\eta \times$$ 两者之比 | −0.01 | +0.01 |
| 新的 $$p$$ | 0.989 | −0.4895 |

表：AdamW 第一步的手算

第二步（$$t = 2$$，修正项 $$1-\beta_1^2 = 0.19$$、$$1-\beta_2^2 = 0.0975$$）：

| 量 | 第 0 个参数 | 第 1 个参数 |
|---|---:|---:|
| 权重衰减后 $$p \times 0.999$$ | 0.988011 | −0.4890105 |
| $$m = 0.9 m + 0.1 g$$ | 0.028 | −0.0039 |
| $$v = 0.95 v + 0.05 g^2$$ | 0.0024 | 0.00004975 |
| 修正后 $$m / 0.19$$ | 0.147368 | −0.020526 |
| 修正后 $$\sqrt{v / 0.0975}$$ | 0.156893 | 0.022589 |
| 更新量 $$-\eta \times$$ 两者之比 | −0.009393 | +0.009087 |
| 新的 $$p$$ | 0.978618 | −0.479924 |

表：AdamW 第二步的手算

**说明**：

- 第一步时，修正后的 $$m$$ 就是 $$g$$，修正后的 $$v$$ 开方就是 $$\lvert g \rvert$$，两者之比是 ±1。两个参数的梯度差 20 倍，**更新量都是 $$\eta$$ = 0.01**；
- 第二步的更新量是 0.0094 和 0.0091，仍然贴着学习率。第 0 个参数两步梯度同号，$$m$$ 累积起来，比值 0.94；
- 第二步用到了第一步留下的 $$m$$、$$v$$，还用到了步数 $$t$$。**这三样就是优化器的状态**：丢了 $$m$$、$$v$$，下一步只能从 0 重新累积；丢了 $$t$$，偏差修正就按第一步来算。

### 3. 状态占多少内存

PyTorch 的 Adam 给每个参数张量建三样状态（`torch/optim/adam.py` 的 `_init_group`）：

| 状态 | 形状 | 类型 | 初值 |
|---|---|---|---|
| `exp_avg` | 和参数相同 | 和参数相同 | 全 0 |
| `exp_avg_sq` | 和参数相同 | 和参数相同 | 全 0 |
| `step` | 标量张量 | float32 | 0 |

表：torch.optim.Adam 为每个参数张量保存的状态（v2.14.0）

**说明**：

- 状态是惰性创建的：第一次 `step()` 时，参数有梯度才建。所以一个刚构造、还没走过一步的优化器，`state_dict()` 里的 `state` 是空的；
- `step` 是一个标量张量而不是 Python 整数。默认放在 CPU 上，源码注释写的理由是在 CUDA 上启动一次 kernel 很贵；用 `fused` 或 `capturable` 时放到参数所在的设备上，类型固定为 float32。

按 Llama 3 8B 算账。它有 32 层，每层 4 个 attention 投影、3 个 MLP 投影、2 个归一化权重，共 9 个参数张量，加上词嵌入、最后的归一化和输出层，一共 $$32 \times 9 + 3 = 291$$ 个参数张量、8,030,261,248 个参数。全部用 float32 存（混合精度训练里参数、$$m$$、$$v$$ 通常都是 float32，原因见[《PyTorch 深度实践（05）：训练系统——Optimizer、DataLoader 与 checkpoint》](/pytorch-training-system-optimizer-dataloader-and-checkpoint.html#五混合精度循环的一个变体)）：

| 内容 | 字节 / 参数 | 合计 |
|---|---:|---:|
| 参数 | 4 | 32.1 GB |
| 梯度 | 4 | 32.1 GB |
| `exp_avg`（$$m$$） | 4 | 32.1 GB |
| `exp_avg_sq`（$$v$$） | 4 | 32.1 GB |
| `step` | 291 个标量 | 1164 B |
| 优化器状态小计（$$m$$ + $$v$$ + `step`） | 8 | 64.2 GB |

表：Llama 3 8B 用 float32 的 AdamW 训练时，优化器一步碰到的四份张量

**优化器状态是参数的两倍**，优化器的一步就是把这 128 GB 里的每个字节至少读一遍。多卡训练时这 128 GB 切到各卡上，每张卡各更新自己的那一份，总量不变。

## 三、自己实现三种写法

三种写法算的是同一个公式，差别只在「循环体被拆成几遍、每一遍覆盖几个张量」。

### 1. 单张量循环

把公式的每一步写成一个张量运算，对每个参数张量依次做：

```python title="adamw_single：对每个参数张量依次做 8 个张量运算"
def adamw_single(params, grads, ms, vs, step, *, lr, beta1, beta2, eps, weight_decay):
    bc1 = 1 - beta1**step
    bc2_sqrt = (1 - beta2**step) ** 0.5
    for p, g, m, v in zip(params, grads, ms, vs):
        # !ref s-decay
        p.mul_(1 - lr * weight_decay)
        # !ref s-m
        m.lerp_(g, 1 - beta1)
        # !ref s-v +1
        v.mul_(beta2)
        v.addcmul_(g, g, value=1 - beta2)
        # !ref s-denom +2
        denom = v.sqrt()
        denom.div_(bc2_sqrt)
        denom.add_(eps)
        # !ref s-update
        p.addcdiv_(m, denom, value=-lr / bc1)
```

**说明**：

- [权重衰减](#s-decay)是一次原地乘；
- [`lerp_`](#s-m) 是线性插值：`m.lerp_(g, w)` 算的是 $$m + w(g - m)$$，$$w = 1-\beta_1$$ 时正好是 $$\beta_1 m + (1-\beta_1) g$$，一次运算完成一阶矩；
- [二阶矩](#s-v)要两次：先乘 $$\beta_2$$，再 `addcmul_`（$$v \mathrel{+}= \text{value} \times g \times g$$）；
- [分母](#s-denom)要一个和参数一样大的临时张量：开方、除以 $$\sqrt{1-\beta_2^t}$$、加 $$\epsilon$$。除的是 $$\sqrt{1-\beta_2^t}$$ 而不是先除后开方，两者相等，省一次运算；
- [更新](#s-update)用 `addcdiv_`（$$p \mathrel{+}= \text{value} \times m / \text{denom}$$），把 $$1/(1-\beta_1^t)$$ 并进 `value`。

每个参数张量 8 次张量运算，$$N$$ 个参数张量就是 $$8N$$ 次。每次运算都把它碰到的张量从头到尾读或写一遍。

### 2. foreach

PyTorch 有一组以 `_foreach_` 开头的算子，参数是**张量列表**：`torch._foreach_mul_(tensors, s)` 等于对列表里每个张量做一次 `mul_(s)`，但只算一次算子调用。v2.14.0 的 `native_functions.yaml` 里这样的条目有 147 条，覆盖 92 个算子名。把上面的 8 个运算逐个换成对应的 `_foreach_` 算子：

```python title="adamw_foreach：同样的 8 个运算，每个运算一次处理整个张量列表"
def adamw_foreach(params, grads, ms, vs, step, *, lr, beta1, beta2, eps, weight_decay):
    bc1 = 1 - beta1**step
    bc2_sqrt = (1 - beta2**step) ** 0.5
    torch._foreach_mul_(params, 1 - lr * weight_decay)
    torch._foreach_lerp_(ms, grads, 1 - beta1)
    torch._foreach_mul_(vs, beta2)
    torch._foreach_addcmul_(vs, grads, grads, 1 - beta2)
    # !ref f-tmp
    denoms = torch._foreach_sqrt(vs)
    torch._foreach_div_(denoms, bc2_sqrt)
    torch._foreach_add_(denoms, eps)
    torch._foreach_addcdiv_(params, ms, denoms, -lr / bc1)
```

**说明**：

- `for` 循环没有了，不管有几个参数张量，都是 8 次算子调用；
- 名字以下划线结尾的是原地版本（`_foreach_mul_`），不带的返回新列表（`_foreach_sqrt`）；
- [`denoms`](#f-tmp) 是**所有参数的分母同时存在**的一个列表。单张量循环里临时张量用完一个放一个，这里峰值多占一份和全部参数一样大的内存。PyTorch 文档对 `foreach` 参数的说明里也写了这一点。

foreach 减少的是算子调用次数，**每个元素被读写的遍数没有变**，还是 8 遍。

### 3. 逐元素融合

把 8 个运算合成第二章那个循环体，每个元素只过一遍。真正的融合 kernel 让 GPU 的每个线程执行这个循环体；下面用 Python 的逐元素循环模拟，只为看清它读什么、写什么：

```python title="adamw_fused_reference：每个元素读 4 个数、写 3 个数（逐元素循环只用于很小的张量）"
def adamw_fused_reference(params, grads, ms, vs, step, *, lr, beta1, beta2, eps, weight_decay):
    bc1 = 1 - beta1**step
    bc2_sqrt = (1 - beta2**step) ** 0.5
    for p, g, m, v in zip(params, grads, ms, vs):
        pf, gf, mf, vf = p.view(-1), g.view(-1), m.view(-1), v.view(-1)
        for i in range(pf.numel()):
            # !ref u-load +3
            x = pf[i].item()
            gi = gf[i].item()
            mi = mf[i].item()
            vi = vf[i].item()
            x -= lr * weight_decay * x
            mi = beta1 * mi + (1 - beta1) * gi
            vi = beta2 * vi + (1 - beta2) * gi * gi
            denom = vi**0.5 / bc2_sqrt + eps
            x -= (lr / bc1) * mi / denom
            # !ref u-store +2
            pf[i] = x
            mf[i] = mi
            vf[i] = vi
```

**说明**：

- [读 4 个数](#u-load)到局部变量，中间结果（衰减后的参数、分母）都留在局部变量里，不落到内存；
- [写回 3 个数](#u-store)。梯度只读不写；
- 没有临时张量。

三种写法的调用次数和每个元素的读写遍数：

| 写法 | 张量运算的调用次数 | 每个元素被读写 | 临时张量 |
|---|---|---|---|
| 单张量循环 | $$8N$$ | 20 次 | 一次一个参数张量大小 |
| foreach | 8 | 20 次 | 全部参数大小 |
| 逐元素融合 | 1（这里用 Python 循环模拟） | 7 次 | 无 |

表：AdamW 三种写法的调用次数与访存（N 是参数张量的个数）

「20 次」按每个运算读、写它碰到的张量各算一次：

| 运算 | 读 | 写 | 小计 |
|---|---|---|---:|
| `p.mul_` | p | p | 2 |
| `m.lerp_` | m、g | m | 3 |
| `v.mul_` | v | v | 2 |
| `v.addcmul_` | v、g | v | 3 |
| `v.sqrt()` | v | 临时 | 2 |
| `denom.div_` | 临时 | 临时 | 2 |
| `denom.add_` | 临时 | 临时 | 2 |
| `p.addcdiv_` | p、m、临时 | p | 4 |
| 合计 |  |  | 20 |

表：8 个张量运算各读写哪些张量

float32 下 20 次是 80 字节，7 次是 28 字节。逐元素运算的时间几乎全花在访存上（原因见[《GPU Kernel 工程（09）：量化与融合 kernel——推理系统的其余部分》](/quantization-and-fused-kernels.html#1-融合为什么赢只有字节)），所以**融合省下的就是 80 比 28 这 2.86 倍的访存**。

### 4. 与 torch.optim.AdamW 逐步比对

三个函数接口相同，用同一组初值和梯度各跑几步，和 `torch.optim.AdamW` 比：

```python title="三种写法与 torch.optim.AdamW 的比对（float64，4 个张量，5 步）"
HP = dict(lr=0.01, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1)
KERNELS = {"single": adamw_single, "foreach": adamw_foreach, "fused": adamw_fused_reference}

def run_functional(kernel, params0, grad_seq):
    params = [p.clone() for p in params0]
    ms = [torch.zeros_like(p) for p in params]
    vs = [torch.zeros_like(p) for p in params]
    for step, grads in enumerate(grad_seq, start=1):
        kernel(params, grads, ms, vs, step, **HP)
    return params, ms, vs

def run_optimizer(cls, params0, grad_seq, **extra):
    params = [torch.nn.Parameter(p.clone()) for p in params0]
    opt = cls(params, lr=HP["lr"], betas=(HP["beta1"], HP["beta2"]),
              eps=HP["eps"], weight_decay=HP["weight_decay"], **extra)
    for grads in grad_seq:
        for p, g in zip(params, grads):
            p.grad = g.clone()
        opt.step()
    return [p.detach() for p in params], opt

torch.manual_seed(0)
shapes = [(4, 3), (3,), (2, 5), (1,)]
params0 = [torch.randn(s, dtype=torch.float64) for s in shapes]
grad_seq = [[torch.randn(s, dtype=torch.float64) for s in shapes] for _ in range(5)]

def max_abs_diff(xs, ys):
    return max((x - y).abs().max().item() for x, y in zip(xs, ys))

ref, _ = run_optimizer(torch.optim.AdamW, params0, grad_seq, foreach=False)
for name, kernel in KERNELS.items():
    got, _, _ = run_functional(kernel, params0, grad_seq)
    print(f"{name:8s} vs torch.optim.AdamW(foreach=False): {max_abs_diff(got, ref):.3e}")
got, _ = run_optimizer(torch.optim.AdamW, params0, grad_seq, foreach=True)
print(f"torch.optim.AdamW(foreach=True) vs (foreach=False): {max_abs_diff(got, ref):.3e}")
# !ref cmp-fused +4
try:
    got, _ = run_optimizer(torch.optim.AdamW, params0, grad_seq, fused=True)
    print(f"torch.optim.AdamW(fused=True) vs (foreach=False): {max_abs_diff(got, ref):.3e}")
except RuntimeError as e:
    print(f"torch.optim.AdamW(fused=True) 在这个版本的 CPU 上不可用：{e}")
```

`adamw_three_ways.py` 在这段比对之前，先用 `adamw_single` 把第二章第 2 节的手算例子走两步，打印每步之后的 $$m$$、$$v$$、$$p$$。在一台 Intel Mac、PyTorch 2.2.2（CPU）上，这两段的输出：

```text title="adamw_three_ways.py 的输出（PyTorch 2.2.2，CPU，第 1、2 段）"
== 1. 手算例子：2 个参数、两步 ==
step 1: m = [0.019999999999999997, -0.0009999999999999998]
        v = [0.0020000000000000018, 5.000000000000005e-06]
        p = [0.9890000004999999, -0.48950000999999]
step 2: m = [0.027999999999999997, -0.003899999999999999]
        v = [0.002400000000000002, 4.9750000000000044e-05]
        p = [0.9786180704152501, -0.47992359261542866]
== 2. 与 torch.optim.AdamW 比对（float64，4 个张量，5 步）==
single   vs torch.optim.AdamW(foreach=False): 0.000e+00
foreach  vs torch.optim.AdamW(foreach=False): 0.000e+00
fused    vs torch.optim.AdamW(foreach=False): 0.000e+00
torch.optim.AdamW(foreach=True) vs (foreach=False): 0.000e+00
torch.optim.AdamW(fused=True) 在这个版本的 CPU 上不可用：`fused=True` requires all the params to be floating point Tensors of supported devices: ['cuda', 'xpu', 'privateuseone'].
```

**说明**：

- 第 1 段和第二章的两张手算表一致：两步的 $$m$$、$$v$$ 相同（差在第 16 位之后，是 0.1、0.05 这些数在二进制里不能精确表示）；第二步的 $$p$$ 是 0.978618、−0.479924。第一步的 $$p$$ 比手算的 0.989、−0.4895 多出 $$5 \times 10^{-10}$$ 和 $$-10^{-8}$$，是分母里的 $$\epsilon$$；
- 第 2 段的前四行都是 `0.000e+00`：三种写法走完 5 步的参数，和 `torch.optim.AdamW` 的逐位相同；
- [最后一行](#cmp-fused)是 2.2.2 的行为：这个版本的 fused 实现只支持 `cuda`、`xpu` 和自定义后端，参数在 CPU 上时构造优化器就抛 `RuntimeError`，脚本接住后把消息打印出来。v2.14.0 的支持列表里有 `cpu`（第四章第 5 节）。同一个脚本在 Linux、PyTorch 2.14.0（CPU）上跑，前面各行相同，最后一行变成差值：

  ```text title="adamw_three_ways.py 第 2 段的最后一行（PyTorch 2.14.0，CPU）"
  torch.optim.AdamW(fused=True) vs (foreach=False): 0.000e+00
  ```

  PyTorch 自带的 fused 实现走完 5 步，参数和 for-loop 逐位相同；
- 比对用 float64：三种写法的运算顺序不完全相同，浮点舍入的位置可以不同，float64 下这种差别最多在最后几位（这次运行里参数一位都不差），容易和真正的错误区分开。PyTorch 自己的 `test_foreach_matches_forloop` 也只用 float64；
- 要比的不只是参数，还有 $$m$$、$$v$$：参数对了而状态错了，要多走几步才会暴露。这个脚本只打印了参数的差；
- 至少走两步以上。第一步时 $$m$$、$$v$$ 的初值是 0，偏差修正恰好把很多错误抵消掉（第二章的手算里第一步的比值恒为 ±1），第二步起才用到上一步的状态。

## 四、PyTorch 里的三种实现

`torch.optim.AdamW` 是 `torch.optim.Adam` 的子类，只多传一个 `decoupled_weight_decay=True`（`torch/optim/adamw.py`）。真正干活的是 `torch/optim/adam.py` 里的三个函数，正好对应上一章的三种写法。

### 1. 三个函数

`Adam.step` 对每个参数组先调 `_init_group` 把有梯度的参数、梯度、两个矩、步数收成 6 个列表，再交给函数 `adam`，由它选三者之一。

**`_single_tensor_adam`** 是单张量循环：

```python title="torch/optim/adam.py：_single_tensor_adam 的主循环（v2.14.0，节选）"
for i, param in enumerate(params):
    grad = grads[i] if not maximize else -grads[i]
    exp_avg = exp_avgs[i]
    exp_avg_sq = exp_avg_sqs[i]
    step_t = state_steps[i]
    ...
    # update step
    step_t += 1

    if weight_decay != 0:
        if decoupled_weight_decay:
            # Perform step weight decay
            param.mul_(1 - lr * weight_decay)
    ...
    exp_avg.lerp_(grad, 1 - device_beta1)
    ...
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)  # type: ignore[arg-type]
    ...
        step = _get_value(step_t)

        bias_correction1 = 1 - beta1**step
        bias_correction2 = 1 - beta2**step

        step_size = lr / bias_correction1

        bias_correction2_sqrt = bias_correction2**0.5
        ...
            denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(eps)

        param.addcdiv_(exp_avg, denom, value=-step_size)  # type: ignore[arg-type]
```

节选省略了 `capturable`、`differentiable`、`amsgrad`、复数参数和非解耦权重衰减的分支。和上一章的 `adamw_single` 相比多一次 `step_t += 1`，每个参数张量 9 次运算。

**`_multi_tensor_adam`** 是 foreach 版：

```python title="torch/optim/adam.py：_multi_tensor_adam 的主体（v2.14.0，节选）"
# !ref mt-group +2
grouped_tensors = Optimizer._group_tensors_by_device_and_dtype(
    [params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps]  # type: ignore[list-item]
)
...
    if not torch.compiler.is_compiling() and device_state_steps[0].is_cpu:
        torch._foreach_add_(
            device_state_steps, torch.tensor(1.0, device="cpu"), alpha=1.0
        )
    else:
        torch._foreach_add_(device_state_steps, 1)

    if weight_decay != 0:
        if decoupled_weight_decay:
            # Perform step weight decay
            torch._foreach_mul_(device_params, 1 - lr * weight_decay)
    ...
    torch._foreach_lerp_(
        device_exp_avgs, device_grads, cast(float, 1 - device_beta1)
    )

    torch._foreach_mul_(device_exp_avg_sqs, beta2)
    ...
    torch._foreach_addcmul_(
        device_exp_avg_sqs, scaled_device_grads, device_grads, value
    )
    ...
        # !ref mt-bc +9
        bias_correction1 = [
            1 - beta1 ** _get_value(step) for step in device_state_steps
        ]
        bias_correction2 = [
            1 - beta2 ** _get_value(step) for step in device_state_steps
        ]

        step_size = _stack_if_compiling([(lr / bc) * -1 for bc in bias_correction1])

        bias_correction2_sqrt = [bc**0.5 for bc in bias_correction2]  # type: ignore[arg-type]
        ...
            exp_avg_sq_sqrt = torch._foreach_sqrt(device_exp_avg_sqs)

        torch._foreach_div_(exp_avg_sq_sqrt, bias_correction2_sqrt)
        torch._foreach_add_(exp_avg_sq_sqrt, eps)
        torch._foreach_addcdiv_(  # type: ignore[arg-type]
            device_params,
            device_exp_avgs,
            exp_avg_sq_sqrt,
            step_size,
        )
```

**说明**：

- 进循环之前先[按（设备，数据类型）分组](#mt-group)：`_foreach_` 算子要求一个列表里的张量在同一个设备上、类型相同，所以每组各做一遍。全部参数在一张卡上、类型相同时只有一组；
- [偏差修正](#mt-bc)是 Python 列表：每个参数张量有自己的 `step`（某个参数某一步没有梯度时不计数），所以修正项逐张量算，`_foreach_div_` 和 `_foreach_addcdiv_` 用的是「每个张量配一个标量」的重载；
- 一组 9 次算子调用：`_foreach_add_`（步数）、`_foreach_mul_`、`_foreach_lerp_`、`_foreach_mul_`、`_foreach_addcmul_`、`_foreach_sqrt`、`_foreach_div_`、`_foreach_add_`、`_foreach_addcdiv_`。

**`_fused_adam`** 把一步交给一个算子：

```python title="torch/optim/adam.py：_fused_adam 的主体（v2.14.0，节选）"
grouped_tensors = Optimizer._group_tensors_by_device_and_dtype(
    [params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps]  # type: ignore[list-item]
)
for (device, _), ((...), _) in grouped_tensors.items():
    ...
    # !ref fu-step
    torch._foreach_add_(device_state_steps, 1)
    # !ref fu-pick
    func = torch._fused_adam_ if not decoupled_weight_decay else torch._fused_adamw_
    # pyrefly: ignore [no-matching-overload]
    func(
        device_params,
        device_grads,
        device_exp_avgs,
        device_exp_avg_sqs,
        device_max_exp_avg_sqs,  # type: ignore[arg-type]
        device_state_steps,
        amsgrad=amsgrad,
        lr=lr,  # type: ignore[arg-type]
        beta1=beta1,
        beta2=beta2,
        weight_decay=weight_decay,
        eps=eps,
        maximize=maximize,
        # !ref fu-amp +1
        grad_scale=device_grad_scale,
        found_inf=device_found_inf,
    )
    # !ref fu-undo +3
    if device_found_inf is not None:
        torch._foreach_sub_(
            device_state_steps, [device_found_inf] * len(device_state_steps)
        )
```

节选把 `for` 语句里解包六个列表的那几行写成了 `(...)`，并省略了把 `grad_scale`、`found_inf`、张量形式的 `lr` 搬到当前设备的几行。

**说明**：

- [步数加 1](#fu-step) 仍是一次 `_foreach_add_`。fused 时 `step` 是参数设备上的 float32 标量，kernel 直接读它的地址来算偏差修正；
- [`_fused_adam_` 还是 `_fused_adamw_`](#fu-pick) 由 `decoupled_weight_decay` 决定，`torch.optim.AdamW` 走后者；
- 一组 2 次算子调用；
- [`grad_scale`、`found_inf`](#fu-amp) 和[步数回退](#fu-undo)是给混合精度的 `GradScaler` 准备的，本章第 6 节讲。

### 2. `_fused_adamw_` 的 schema 与 kernel

`_fused_adamw_` 是一个登记在 `native_functions.yaml` 里的原生算子：

```yaml title="aten/src/ATen/native/native_functions.yaml：_fused_adamw_（v2.14.0）"
- func: _fused_adamw_(Tensor(a!)[] self, Tensor(b!)[] grads, Tensor(c!)[] exp_avgs,
        Tensor(d!)[] exp_avg_sqs, Tensor(e!)[] max_exp_avg_sqs, Tensor[] state_steps, *,
        float lr, float beta1, float beta2, float weight_decay, float eps, bool amsgrad,
        bool maximize, Tensor? grad_scale=None, Tensor? found_inf=None) -> ()
  # Unlike "foreach" functions, lists of tensors should be guaranteed to be on the same device (for now).
  variants: function
  dispatch:
    CPU: _fused_adamw_kernel_cpu_
    CUDA: _fused_adamw_kernel_cuda_
    MPS: _fused_adamw_kernel_mps_
    XPU: _fused_adamw_kernel_xpu_
  autogen: _fused_adamw, _fused_adamw.out
```

`func:` 那一条在源码里是一行，这里折成四行。

**说明**：

- `Tensor[]` 是张量列表。`Tensor(a!)[]` 里的 `a` 是别名标记，`!` 表示**这个列表里的张量会被原地修改**。前 5 个列表都带 `!`：参数、两个矩（以及 AMSGrad 的第三个矩）要写回；梯度也带 `!`，因为配合 `GradScaler` 时 kernel 会把反缩放后的梯度写回去；
- `state_steps` 不带 `!`：kernel 只读步数，加 1 是 Python 端另一次调用做的；
- 返回 `()`，结果全部体现在被修改的输入上；
- `dispatch` 给了四个后端各自的 kernel 函数名。同一个文件里还有 `_fused_adam_`、`_fused_sgd_`、`_fused_adagrad_`，每个都带一个 `lr` 为张量的 `.tensor_lr` 重载；
- schema 的写法和 `dispatch` 表的含义见[《PyTorch 深度实践（06）：Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html#1-operator-schema)。

CUDA 上的调用链是三层：

| 层 | 文件（`aten/src/ATen/native/cuda/`） | 做什么 |
|---|---|---|
| 入口 | `FusedAdamWKernel.cu` 的 `_fused_adamw_kernel_cuda_` | 检查各列表的类型、设备、布局一致，按是否 AMSGrad 分两路 |
| 分发 | `fused_adamw_impl.cu` 的 `_fused_adamw_cuda_impl_` | 按参数的数据类型实例化 kernel，调用 `multi_tensor_apply_for_fused_optimizer<4>` |
| 循环体 | `fused_adam_utils.cuh` 的 `adam_math` | 每个元素的更新公式 |

表：`_fused_adamw_` 在 CUDA 上的三层（v2.14.0）

循环体就是第二章那个逐元素循环：

```cpp title="aten/src/ATen/native/cuda/fused_adam_utils.cuh：adam_math（v2.14.0，节选）"
for (int ii = 0; ii < kILP; ii++) {
  // Load values.
  auto param = static_cast<opmath_t>(r_args[kParamIdx][ii]);
  auto grad = static_cast<opmath_t>(r_args[kGradIdx][ii]);
  auto exp_avg = static_cast<opmath_t>(r_args[kExpAvgIdx][ii]);
  auto exp_avg_sq = static_cast<opmath_t>(r_args[kExpAvgSqIdx][ii]);
  ...
  // Scale gradient for AMP.
  if (grad_scale_ptr) {
    grad /= (static_cast<opmath_t>(*grad_scale_ptr));
  }
  const opmath_t grad_to_store = grad;
  ...
  // Update param, grad, 1st and 2nd order momentum.
  if (weight_decay != 0) {
    if constexpr (adam_mode == ADAM_MODE::ORIGINAL) {
      grad += param * weight_decay;
    } else if constexpr (adam_mode == ADAM_MODE::ADAMW) {
      param -= lr * weight_decay * param;
    }
  }
  exp_avg = std::fma(beta1, exp_avg, std::fma(-beta1, grad, grad));
  exp_avg_sq =
      std::fma(beta2, exp_avg_sq, std::fma(-beta2, grad * grad, grad * grad));
  const opmath_t step_size = lr / bias_correction1;
  opmath_t denom;
  ...
    denom = (std::sqrt(exp_avg_sq) / bias_correction2_sqrt) + eps;
  ...
  param -= step_size * exp_avg / denom;

  // Store results.
  r_args[kParamIdx][ii] = param;
  if (grad_scale_ptr) {
    r_args[kGradIdx][ii] = grad_to_store;
  }
  r_args[kExpAvgIdx][ii] = exp_avg;
  r_args[kExpAvgSqIdx][ii] = exp_avg_sq;
  ...
}
```

节选省略了 AMSGrad 和 `maximize` 的分支。

**说明**：

- `kILP` 是 4：每个线程一次取 4 个相邻元素放进 `r_args`，算完一起写回；
- `std::fma(a, b, c)` 算 $$ab + c$$ 且只舍入一次。`fma(beta1, exp_avg, fma(-beta1, grad, grad))` 就是 $$\beta_1 m + (1-\beta_1) g$$。这和 for-loop 的 `lerp_` 舍入位置不同，所以两种实现的结果不保证逐位相等；
- 梯度只有在 `grad_scale_ptr` 非空时才写回。不用 `GradScaler` 时，一个元素读 4 个数、写 3 个数。

### 3. 按块分批：一次调用不等于一次 kernel 启动

`multi_tensor_apply_for_fused_optimizer` 要让一次 kernel 启动处理很多个张量，办法是把「哪个线程块处理哪个张量的哪一段」编成一张表，作为 kernel 的参数传进去。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：multi_tensor_apply 把一组张量切块、装进若干次 kernel 启动
flowchart TB
    A["<b>4 个张量列表</b><br/>• 参数、梯度、exp_avg、exp_avg_sq<br/>• 各 N 个张量，逐个对应"]
    B["<b>切块</b><br/>• 每个张量按 65536 个元素切成若干块<br/>• 不足一块的张量算一块"]
    C["<b>填表</b><br/>• 记下每个张量在 4 个列表里的地址、元素数、步数的地址<br/>• 记下每一块属于哪个张量、是它的第几块"]
    D{"张量数或块数到上限了吗"}
    E["<b>启动一次 kernel</b><br/>• 线程块数等于表里的块数，每块 512 个线程<br/>• 每个线程块查表找到自己的那 65536 个元素"]
    F["<b>清空表，接着装</b><br/>• 一个大张量可以跨多次启动"]
    A --> B --> C --> D
    D -- "到了" --> E --> F --> C
    D -- "没到，继续装下一块" --> C
```

这张表是 `MultiTensorApply.cuh` 里的一个结构体，融合优化器用的是 `FusedOptimizerTensorListMetadata<4>`（4 是列表个数）：

| 字段 | 含义 | 容量（用 CUDA 12 构建） | 容量（用 CUDA 13 构建） |
|---|---|---:|---:|
| `addresses[4][...]` | 每个张量在 4 个列表里的数据地址 | 36 个张量 | 252 个张量 |
| `numel_for_tensor[...]` | 每个张量的元素数 | 36 | 252 |
| `state_steps_addresses[...]` | 每个张量的 `step` 的地址 | 36 | 252 |
| `block_to_tensor[...]` | 第几个线程块处理第几个张量 | 320 块 | 2240 块 |
| `block_to_chunk[...]` | 这个线程块处理该张量的第几块 | 320 块 | 2240 块 |

表：FusedOptimizerTensorListMetadata&lt;4&gt; 的字段与一次启动的容量（v2.14.0）

**说明**：

- 容量有上限，是因为整张表作为 kernel 的参数传递，而 kernel 参数区有大小限制。源码注释写的是旧版本 4 KB、CUDA 13 起保证 32 KB，所以用 CUDA 13 构建时每次启动能装的块数是 7 倍；
- 一块 65536 个元素，一次启动最多 320 块，即约 2097 万个元素。Llama 3 8B 的一个 MLP 投影有 $$14336 \times 4096 = 58{,}720{,}256$$ 个元素，要切成 896 块，单这一个张量就至少要 3 次启动；
- foreach 算子在 CUDA 上用的是同一套机制（`multi_tensor_apply`），块数上限相同。

按这个装法，把 Llama 3 8B 的 291 个参数张量全部放在一个设备上算账（账面数字：这些张量加起来 128 GB，一张卡放不下，实际是各卡各算自己的分片，启动次数按元素数等比缩小）：291 个张量共切成 122,593 块。

| 实现 | 算子调用次数（过 Dispatcher） | kernel 启动次数，CUDA 12 构建 | kernel 启动次数，CUDA 13 构建 |
|---|---:|---:|---:|
| for-loop | $$9 \times 291 = 2619$$ | $$8 \times 291 = 2328$$ | 2328 |
| foreach | 9 | 约 $$8 \times 384 = 3072$$ | 约 $$8 \times 55 = 440$$ |
| fused | 2 | 384 | 55 |

表：Llama 3 8B 的 AdamW 一步在三种实现下的调用次数与 kernel 启动次数（按 v2.14.0 的装表规则推算，未在 GPU 上实测）

**说明**：

- 384 是 $$\lceil 122593 / 320 \rceil$$，55 是 $$\lceil 122593 / 2240 \rceil$$：大张量多时，启动次数由块数上限决定；按源码里的循环逐块模拟，fused 的结果也正是 384 和 55；
- for-loop 的每个张量运算是一次 kernel 启动，不管张量多大；步数在 CPU 上，不算 kernel 启动；
- **对这种大模型，foreach 的 kernel 启动次数不比 for-loop 少**（CUDA 12 构建时还更多）。foreach 省的是 Python 和 [Dispatcher](# "tip: PyTorch 里按张量的设备、类型等把一次算子调用送到具体 kernel 的那一层。每次调用都要过它，有固定开销。") 的调用次数：2619 次变成 9 次。参数张量又多又小的模型，才同时省 kernel 启动；
- fused 两样都省，但「融合成一个 kernel」不等于「启动一次」：一步是几十到几百次启动。

### 4. 没有指定时默认用哪种

`adam()` 里选实现的几行：

```python title="torch/optim/adam.py：adam() 里选择实现的部分（v2.14.0，节选）"
# Respect when the user inputs False/True for foreach or fused. We only want to change
# the default when neither have been user-specified. Note that we default to foreach
# and pass False to use_fused. This is not a mistake--we want to give the fused impl
# bake-in time before making it the default, even if it is typically faster.
if fused is None and foreach is None:
    _, foreach = _default_to_fused_or_foreach(
        params, differentiable, use_fused=False
    )
    # Do not flip on foreach for the unsupported case where lr is a Tensor and capturable=False.
    if foreach and isinstance(lr, Tensor) and not capturable:
        foreach = False
if fused is None:
    fused = False
if foreach is None:
    foreach = False
...
if fused and not torch.jit.is_scripting():
    func = _fused_adam
elif foreach and not torch.jit.is_scripting():
    func = _multi_tensor_adam
else:
    func = _single_tensor_adam
```

`_default_to_fused_or_foreach` 在 `torch/optim/optimizer.py`：

```python title="torch/optim/optimizer.py：_default_to_fused_or_foreach（v2.14.0）"
def _default_to_fused_or_foreach(
    params: list[torch.Tensor], differentiable: bool, use_fused: bool = False
) -> tuple[bool, bool]:
    if torch.jit.is_scripting() or differentiable:
        return False, False

    fused_supported_devices = _get_fused_kernels_supported_devices()
    foreach_supported_devices = _get_foreach_kernels_supported_devices()
    fused = use_fused and all(
        p is None
        or (
            type(p) in _foreach_supported_types
            and p.device.type in fused_supported_devices
            and torch.is_floating_point(p)
        )
        for p in params
    )
    foreach = not fused and all(
        p is None
        or (
            type(p) in _foreach_supported_types
            and p.device.type in foreach_supported_devices
        )
        for p in params
    )
    return fused, foreach
```

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：torch.optim.Adam / AdamW 选择三种实现的判断顺序（v2.14.0）
flowchart TB
    Q1{"fused=True 吗"}
    Q2{"foreach=True 吗"}
    Q3{"fused 和 foreach 都没指定吗"}
    Q4{"differentiable 或 TorchScript 吗"}
    Q5{"每个参数都是 Tensor 或 Parameter 本身，且都在 foreach 支持的设备上吗"}
    FU["<b>_fused_adam</b><br/>• 一组 2 次算子调用"]
    MT["<b>_multi_tensor_adam</b><br/>• 一组 9 次算子调用"]
    ST["<b>_single_tensor_adam</b><br/>• 每个参数张量 9 次运算"]
    Q1 -- "是" --> FU
    Q1 -- "不是" --> Q2
    Q2 -- "是" --> MT
    Q2 -- "不是" --> Q3
    Q3 -- "有一个指定为 False" --> ST
    Q3 -- "都没指定" --> Q4
    Q4 -- "是" --> ST
    Q4 -- "不是" --> Q5
    Q5 -- "是" --> MT
    Q5 -- "不是" --> ST
```

**说明**：

- **默认不会选 fused**。`adam()` 调用时写死 `use_fused=False`，注释给了理由：fused 通常更快，但想让它多磨合一段时间再设为默认。要用 fused 必须显式传 `fused=True`；
- foreach 支持的设备列表是 `cuda`、`xpu`、`mtia` 和自定义后端（`torch/utils/_foreach_utils.py`），**不含 `cpu`**。所以参数在 CPU 上、什么都不指定时，走的是 `_single_tensor_adam`；
- `type(p) in _foreach_supported_types` 要求参数的类型正好是 `torch.Tensor` 或 `torch.nn.Parameter`，张量子类不行，会落到 for-loop；
- 图里省略了一处：`lr` 是张量而 `capturable=False` 时，默认也不开 foreach。

### 5. fused 的限制

| 限制 | 出处 | 不满足时 |
|---|---|---|
| 参数是浮点类型，设备在 `mps`、`cuda`、`xpu`、`hpu`、`cpu`、`mtia` 或自定义后端里 | `_device_dtype_check_for_fused`，建状态时逐参数检查 | `RuntimeError`，消息以「fused=True requires all the params to be floating point Tensors of supported devices」开头 |
| 不能对优化器这一步求导 | `Adam.__init__` | `RuntimeError`，消息是「fused does not support differentiable」 |
| 不能同时 `foreach=True` | `Adam.__init__` | `RuntimeError`，消息是「fused and foreach cannot be True together.」 |
| 不能用 TorchScript | `adam()` | `RuntimeError`，消息是「torch.jit.script not supported with fused optimizers」 |
| 一次调用里的张量在同一个设备上 | `native_functions.yaml` 的注释 | Python 端先按（设备，类型）分组，每组调一次，所以用户不用管 |
| 参数、梯度、两个矩类型相同；唯一的例外是 float32 的参数和梯度配 bf16 的两个矩 | `FusedAdamWKernel.cu`、`fused_adam_utils.cuh` 的 `validate_mixed_precision_dtypes` | `TORCH_CHECK` 失败 |

表：fused=True 的限制（v2.14.0）

**说明**：

- 文档字符串写的支持类型是 float64、float32、float16、bfloat16；
- 最后一行的例外是一条混合精度路径：参数和梯度仍是 float32，$$m$$、$$v$$ 存成 bf16，kernel 里先转成 float32 算、算完转回 bf16 存（`FusedAdamMathFunctorMP`）。优化器状态从 8 字节 / 参数降到 4 字节，Llama 3 8B 的状态从 64.2 GB 降到 32.1 GB。源码注释说明这是目前唯一验证过收敛的组合。PyTorch 不会自动这样建状态，要由调用方在第一步之前把状态建成 bf16（第五章 torchtitan 的做法）。

### 6. 与 GradScaler 的配合

用 float16 做混合精度训练时，损失先乘一个大的缩放系数再反向，免得小梯度在 float16 里下溢成 0；优化器更新前要把梯度除回去，并检查有没有溢出成 inf。做这件事的是 `torch.amp.GradScaler`（原理见[《PyTorch 深度实践（05）：训练系统——Optimizer、DataLoader 与 checkpoint》](/pytorch-training-system-optimizer-dataloader-and-checkpoint.html#2-gradscaler给-float16-的梯度留出范围)）。`scaler.step(optimizer)` 对普通优化器和 fused 优化器走两条路：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：GradScaler.step 对普通优化器与 fused 优化器的两条路径（v2.14.0）
flowchart TB
    S{"优化器有 _step_supports_amp_scaling 吗"}
    subgraph N["普通优化器"]
        direction TB
        N1["<b>unscale_</b><br/>• 一个 kernel 把全部梯度除以缩放系数，同时查 inf<br/>• 梯度被读写一遍"]
        N2["<b>_maybe_opt_step</b><br/>• found_inf.item() 把结果取回 CPU，等 GPU 算完<br/>• 没有 inf 才调 optimizer.step()"]
        N1 --> N2
    end
    subgraph F["fused 优化器"]
        direction TB
        F1["<b>挂两个属性</b><br/>• optimizer.grad_scale：缩放系数<br/>• optimizer.found_inf：有没有 inf，都留在 GPU 上"]
        F2["<b>optimizer.step()</b><br/>• kernel 里每个元素先除以 grad_scale<br/>• found_inf 为 1 时整个 kernel 直接返回"]
        F3["<b>步数回退</b><br/>• state_steps 减去 found_inf"]
        F1 --> F2 --> F3
    end
    S -- "没有" --> N
    S -- "有" --> F
```

**说明**：

- `Adam.__init__` 在 `fused=True` 时设 `self._step_supports_amp_scaling = True`，这就是 fused 优化器告诉 `GradScaler`「反缩放和跳过我自己来」的方式；
- 普通路径里 `found_inf.item()` 是一次同步：CPU 要等 GPU 把前面的活全干完才知道该不该更新。fused 路径把这个判断放进 kernel，CPU 不用等；
- 这就是 `_fused_adamw_` 的 schema 里 `grad_scale`、`found_inf` 两个可选参数的来历，也是梯度列表带 `!` 的原因：kernel 把除过的梯度写回去，让梯度在 `step()` 之后和普通路径一样是反缩放过的。这时每个元素写 4 个数，访存 32 字节；
- 跳过更新时步数不能涨。`_fused_adam` 先把步数加了 1，kernel 返回后再[减去 `found_inf`](#fu-undo)（没有 inf 时减 0）；
- bf16 混合精度一般不用 `GradScaler`（bf16 的指数范围和 float32 一样大），这条路径主要服务 float16。

### 7. 一步的访存量

把前面的数合成一张表，按 float32 的参数、梯度、两个矩算：

| 实现 | 每个参数读写的字节 | Llama 3 8B 一步合计 | 临时张量 |
|---|---:|---:|---|
| for-loop | 80 | 642 GB | 一次一个参数张量大小 |
| foreach | 80 | 642 GB | 和全部参数一样大（32.1 GB） |
| fused | 28 | 225 GB | 无 |
| fused，配 `GradScaler` | 32 | 257 GB | 无 |
| fused，两个矩用 bf16 | 20 | 161 GB | 无 |

表：torch.optim.AdamW 各实现一步的访存量（账面数字，合计是所有卡加起来）

最后一行：读参数、梯度各 4 字节，两个矩各 2 字节，写参数 4 字节、两个矩各 2 字节，共 20 字节。

## 五、训练框架怎样选优化器实现

### 1. torchtitan：配置项默认 fused

torchtitan 用的是 PyTorch 自带的优化器，选哪种实现是一个配置项。`OptimizersContainer.Config.implementation` 的类型是四选一：`"for-loop"`、`"foreach"`、`"fused"`、`"fused_opt_states_bf16"`，默认 `"fused"`。构造优化器时转成 PyTorch 的两个参数：

```python title="torchtitan/components/optimizer/optimizer.py：_build_impl_kwargs（v0.3.0，节选）"
fused = config.implementation in ("fused", "fused_opt_states_bf16")
return {
    "fused": fused,
    "foreach": config.implementation == "foreach",
}
```

**说明**：

- 显式传 `fused=True` 这一步不能省，否则按上一章的默认逻辑会落到 foreach；
- `"for-loop"` 对应 `fused=False, foreach=False`；
- 能选的优化器在 `_resolve_optimizer_factory` 里：`Adam`、`AdamW` 是 `torch.optim` 的类，另有一个 `DistMuon`；
- `"fused_opt_states_bf16"` 用的就是上一章那条混合精度路径。torchtitan 注册一个 `step` 之前执行的钩子（`register_step_pre_hook`），在 Adam 惰性建状态之前，先把 `exp_avg`、`exp_avg_sq` 建成 bf16。`_init_group` 看到状态已经存在就不再建 float32 的那份，kernel 看到参数和状态类型不同，走 `FusedAdamMathFunctorMP`。

优化器状态是惰性创建的，这对 checkpoint 是个麻烦：还没走过一步时状态不存在，没有东西可存，也没有地方可读。torchtitan 的 `OptimizersContainer.state_dict()` 和 `load_state_dict()` 都先调 `init_optim_state`：给每个参数一个全 0 的梯度、把学习率临时设成 0，走一步，参数不变而状态被建出来。

### 2. Megatron-LM：按导入是否成功在三个库之间回退

Megatron-LM 不只用 PyTorch 的优化器。选哪个库发生在 `import` 时：

```python title="megatron/core/optimizer/__init__.py：优化器的三级回退（core_v0.18.0，节选）"
try:
    from transformer_engine.pytorch.optimizers import FusedAdam as Adam
    from transformer_engine.pytorch.optimizers import FusedSGD as SGD

    USING_PYTORCH_OPTIMIZER = False
except ImportError:
    try:
        from apex.optimizers import FusedAdam as Adam
        from apex.optimizers import FusedSGD as SGD

        USING_PYTORCH_OPTIMIZER = False
    except ImportError:
        warnings.warn(
            f'Transformer Engine and Apex are not installed. Falling back to Torch optimizers.'
        )

        # Apex's FusedAdam is a drop-in replacement for torch's AdamW.
        ...
        from torch.optim import SGD
        from torch.optim import AdamW as Adam

        USING_PYTORCH_OPTIMIZER = True
```

节选省略了注释后面指向 Apex 源码的链接和一行 pylint 指令。[Transformer Engine](# "tip: NVIDIA 的 Transformer 训练加速库，简称 TE，提供 FP8 线性层、融合的归一化加线性层、融合优化器等。")（下文简称 TE）和 [Apex](# "tip: NVIDIA 较早的 PyTorch 扩展库，提供融合优化器和混合精度工具。") 各有一个 `FusedAdam`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：Megatron-LM 选择 Adam 实现的回退链与各级的差别
flowchart TB
    Q1{"能 import TE 的 FusedAdam 吗"}
    Q2{"能 import Apex 的 FusedAdam 吗"}
    TE["<b>TE FusedAdam</b><br/>• 构造时传 adam_w_mode = decoupled_weight_decay<br/>• 唯一支持 precision-aware 选项的一级"]
    AP["<b>Apex FusedAdam</b><br/>• 构造时传 adam_w_mode = decoupled_weight_decay<br/>• 不支持 precision-aware"]
    PT["<b>torch.optim.AdamW 或 Adam</b><br/>• 按 decoupled_weight_decay 选类<br/>• 没有传 fused，CUDA 上默认走 foreach<br/>• 只发一次 warnings.warn"]
    Q1 -- "能" --> TE
    Q1 -- "ImportError" --> Q2
    Q2 -- "能" --> AP
    Q2 -- "ImportError" --> PT
```

构造优化器的地方靠 `USING_PYTORCH_OPTIMIZER` 分两路：

```python title="megatron/core/optimizer/__init__.py：构造 Adam（core_v0.18.0，节选）"
kwargs = {
    "params": param_groups,
    "lr": config.lr,
    "weight_decay": config.weight_decay,
    "betas": (config.adam_beta1, config.adam_beta2),
    "eps": config.adam_eps,
    "capturable": config.optimizer_cuda_graph,
}

# set Adam class and weight decay mode depending
# on source of optimizer (Torch or TE/Apex)
if USING_PYTORCH_OPTIMIZER:
    adam_cls = torch.optim.AdamW if config.decoupled_weight_decay else torch.optim.Adam
else:
    kwargs["adam_w_mode"] = config.decoupled_weight_decay
    adam_cls = Adam
```

**说明**：

- **回退的条件只是「装没装」**：`try/except ImportError` 在模块导入时执行一次，不看 GPU 型号，不看参数类型，也不检查装上的版本支持哪些参数；
- 前两级把「是不是 AdamW」当成 `adam_w_mode` 参数，最后一级换成不同的类；
- 传给 `torch.optim.AdamW` 的参数里没有 `fused`。按第四章的默认逻辑，CUDA 上走 foreach：每个参数读写 80 字节，而不是 28 字节。**退到最后一级，名字还叫 Adam，一步的访存多了近两倍**；
- `--use-precision-aware-optimizer`（把 $$m$$、$$v$$ 等存成更低的精度）只有 TE 的 `FusedAdam` 支持。`OptimizerConfig` 校验时会 `import` TE 的 `FusedAdam` 并检查它的构造参数里有没有 `master_weight_dtype`、`exp_avg_dtype`、`exp_avg_sq_dtype`、`use_decoupled_grad`，导入失败直接抛 `RuntimeError`；
- Megatron-LM 整个文件里只有一处传了 `fused=True`：打开优化器的 CPU 卸载（`optimizer_cpu_offload`）时，给放在 CPU 上的那个 `torch.optim.AdamW` 用；
- 回退只留一条 `warnings.warn`。这种「按导入是否成功回退」和 vLLM 的「按能力声明逐个检查」是两种不同的选择方式，对比见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#五回退设计静默回退还是报错)。

**排查这次训练到底用了哪个 Adam**：

1. 搜启动日志里的 `Transformer Engine and Apex are not installed. Falling back to Torch optimizers.`，有这一行就是退到了最后一级；
2. 在训练进程里看 `megatron.core.optimizer.USING_PYTORCH_OPTIMIZER`，再打印优化器对象的类型；
3. 在 profiler 里看优化器那一段：PyTorch 给每次 `step` 包了一个名为 `Optimizer.step#<类名>.step` 的记录区间（`torch/optim/optimizer.py` 的 `profile_hook_step`），区间里是一个融合算子，还是 `_foreach_` 开头的一串算子，一眼可分。

### 3. Transformer Engine 的 FusedAdam：状态可以不是 float32

TE 的 `FusedAdam`（`transformer_engine/pytorch/optimizers/fused_adam.py`）也是 `torch.optim.Optimizer` 的子类，类的文档字符串写明它做两种融合：把逐元素运算融成一个 kernel，以及用 multi-tensor apply 把所有参数的更新装进一次或几次 kernel 启动。和 PyTorch 的 fused 相比，不同之处在状态：

| 项 | `torch.optim.AdamW(fused=True)` | TE `FusedAdam` |
|---|---|---|
| 步数存在哪 | 每个参数张量一个 `state[p]["step"]` | 每个参数组一个 `group["step"]`，源码注释：假定同组步数相同 |
| $$m$$、$$v$$ 的类型 | 和参数相同，或 float32 参数配 bf16 状态 | `exp_avg_dtype`、`exp_avg_sq_dtype` 可选 float32、float16、bfloat16、uint8（表示 FP8） |
| 参数的高精度副本 | 没有，参数本身就是被更新的那份 | `master_weights=True` 时在状态里多存一份 `master_param` |
| AMSGrad | 支持 | 不支持，构造时报错 |
| 设备 | CPU、CUDA、MPS、XPU 各有 kernel | 只支持 GPU |
| kernel | `_fused_adam_` / `_fused_adamw_` | 5 个：`multi_tensor_adam`、`_param_remainder`、`_fp8`、`_capturable`、`_capturable_master` |

表：PyTorch 的 fused AdamW 与 TE FusedAdam 在状态上的差别（PyTorch v2.14.0、TE v2.18）

**说明**：

- 低精度的状态配一个 float32 的标量缩放系数（文档字符串：类型不是 float32 时，优化器会建一个 FP32 标量缩放系数来保证精度）；
- `master_param` 解决的是「模型参数是 bf16、更新要在 float32 上做」的情形：模型用 bf16 的那份做前向，优化器更新 float32 的那份再写回去。`store_param_remainders=True` 时只存 float32 比 bf16 多出来的低 16 位，高 16 位就是 bf16 参数本身，这份副本的开销从 4 字节降到 2 字节；
- **状态进 checkpoint 之前统一换回 float32**。`FusedAdam.state_dict()` 的文档字符串写的就是这件事：返回之前把所有非 float32 的状态转成 float32。`load_state_dict()` 反过来，注释给了理由：PyTorch 的 `load_state_dict` 会把状态强制转成和参数相同的类型，所以要手动再设一遍。这样 checkpoint 的格式不随训练时选的状态精度变。

### 4. 分布式张量对优化器算子的要求

torchtitan 用 [FSDP2](# "tip: PyTorch 的第二代 Fully Sharded Data Parallel：每个参数沿第 0 维切到各卡上，前向时临时 all-gather 成完整参数。") 时，参数是 [DTensor](# "tip: PyTorch 的分布式张量：一个逻辑张量加上它在设备网格上的放置方式（Shard 是切分，Replicate 是每卡一份完整副本）。")，优化器拿到的参数、梯度都是各卡上的分片。对 DTensor 调用任何算子，PyTorch 都要先查这个算子的**分片策略**：输入怎样分布时可以直接在各卡的本地分片上算，输出又是怎样分布。没登记策略的算子直接报错（`torch/distributed/tensor/_sharding_prop.py`：「Operator ... does not have a sharding strategy registered.」）。

优化器用到的算子都登记了，在 `torch/distributed/tensor/_ops/_pointwise_ops.py` 的逐元素算子表里：

- `_foreach_mul_`、`_foreach_lerp_`、`_foreach_addcmul_`、`_foreach_addcdiv_`、`_foreach_sqrt`、`_foreach_div_`、`_foreach_add_` 的各个重载；
- `_fused_adam_`、`_fused_adamw_` 及其 `.tensor_lr` 重载。

逐元素算子的策略很直接：参数、梯度、两个矩的分片方式相同，各卡在本地分片上更新，不需要通信。融合优化器算子有一处特殊：`state_steps` 是每卡一个的标量计数，它所在的设备网格可能比参数的小（参数在数据并行 × 张量并行的二维网格上，步数只在数据并行的一维网格上），源码为此给名字以 `aten::_fused_` 开头的算子单独标了「下标为 5 的参数（`state_steps`）可以在不同的网格上」。

**自己写的融合优化器算子没有现成策略**，第一次用 DTensor 调用就会报上面那条错。PyTorch v2.14.0 给了一个实验性的接口 `torch.distributed.tensor.experimental.register_sharding` 来登记。分布式这一层见[《PyTorch 深度实践（10）：分布式 PyTorch》](/pytorch-distributed-training.html)。

### 5. 什么时候选哪种

| 情形 | 选 | 依据 |
|---|---|---|
| 参数在 GPU 上，float32 / bf16 / float16，不需要对优化器求导 | `fused=True`，显式传 | 每个参数读写 28 字节，foreach 和 for-loop 是 80 字节；默认不会选它 |
| 用 `GradScaler`（float16 混合精度） | `fused=True` | 反缩放和 inf 检查并进 kernel，省掉 `unscale_` 的一遍读写和一次同步 |
| 优化器状态占的显存太多 | PyTorch fused 的混合精度路径（torchtitan 的 `fused_opt_states_bf16`），或 TE `FusedAdam` 的 `exp_avg_dtype` | 状态从 8 字节 / 参数降到 4 字节；PyTorch 这条路径只在 CUDA kernel 里 |
| 模型参数是 bf16，要 float32 的高精度副本由优化器管 | TE `FusedAdam` 的 `master_weights` | PyTorch 的 fused 没有这个概念 |
| 要对优化器这一步求导（元学习等），或要 TorchScript | for-loop | fused 报错，foreach 在函数里直接断言不支持 autograd |
| 参数是张量子类 | for-loop（默认就会落到这里） | `_default_to_fused_or_foreach` 要求类型正好是 `Tensor` 或 `Parameter` |
| 显存紧，又不能用 fused | for-loop | foreach 的临时张量和全部参数一样大 |
| 参数张量又多又小，不能用 fused | foreach | 算子调用和 kernel 启动都从 $$8N$$ 降到几次 |
| 参数在 CPU 上 | 默认是 for-loop；v2.14.0 可以显式 `fused=True` | foreach 的设备列表不含 `cpu`；`_fused_adamw_` 有 CPU kernel |
| 要把优化器一步录进 CUDA Graph | `capturable=True`（PyTorch 的 for-loop 与 foreach），或 TE `FusedAdam(capturable=True)` | 步数要是 GPU 上的张量，否则回放时不会涨（第七章） |
| Megatron-LM | 装上 TE | 不装会经 Apex 退到 PyTorch 的 foreach，并失去 precision-aware 选项 |
| 参数是 DTensor | PyTorch 的 foreach 或 fused 都可以 | 两者都登记了分片策略；自定义算子要自己登记 |

表：AdamW 实现的选择（PyTorch v2.14.0、TE v2.18、Megatron-LM core_v0.18.0、torchtitan v0.3.0）

训练系统层面的配置（各卡上优化器状态怎样分片、micro-batch 与梯度累加）见[《大规模训练工程（07）：千卡配置实战——并行搭配、micro-batch、激活重计算与 MFU 调优》](/thousand-gpu-configuration-and-mfu-tuning.html#七融合低精度与-torchcompile)。

## 六、自己写一个融合优化器要交什么

一种新的更新规则（比如在 AdamW 的更新量上加一道裁剪）想要 fused 的访存量，就得自己写。要交四样：kernel、算子的 schema、一个 `Optimizer` 子类、测试。kernel 的内层循环就是第二章那个循环体换成新公式，怎样让它跑满显存带宽见[《GPU Kernel 工程（09）：量化与融合 kernel——推理系统的其余部分》](/quantization-and-fused-kernels.html#五融合-kernel-的常见模式)；下面讲另外三样。

### 1. schema：张量列表上的原地算子

照 `_fused_adamw_` 的样子定：

```text title="一个自定义融合优化器算子的 schema（示意）"
mylib::fused_my_adamw_(Tensor(a!)[] params, Tensor[] grads, Tensor(b!)[] exp_avgs,
                       Tensor(c!)[] exp_avg_sqs, Tensor[] state_steps, *,
                       float lr, float beta1, float beta2, float weight_decay, float eps) -> ()
```

**说明**：

- 张量参数全是列表，逐个对应：第 i 个参数配第 i 个梯度、第 i 份状态；
- **每一个会被写的列表都要标 `!`**，各用一个不同的别名字母。PyTorch 靠 schema 判断一个算子改不改它的输入，漏标了，这次调用就被当成只读的；
- 不配合 `GradScaler` 时梯度只读，不标 `!`。要配合，就照 `_fused_adamw_` 加上 `grad_scale`、`found_inf` 两个可选张量，并把梯度标成 `!`；
- 步数只读。加 1 留给 Python 端，kernel 只取它的值。

不想改 PyTorch 源码时，用 `torch.library.custom_op` 在 Python 里登记，schema 由类型标注和 `mutates_args` 推出来。v2.14.0 的 `torch/_library/infer_schema.py` 把 `Sequence[Tensor]`、`list[Tensor]` 映射成 `Tensor[]`，对列在 `mutates_args` 里的参数在 `Tensor` 后面加上 `(a<序号>!)`，所以列表参数也能标成原地修改。算子登记的完整步骤见[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)。

### 2. 在 Optimizer 子类的 step 里调它

`torch.optim.Optimizer` 的子类要做三件事：把超参数放进 `defaults`，在 `step` 里为每个参数惰性地建状态，把参数、梯度、状态收成列表交给算子。把第三章的三个函数当成「算子」接进去：

```python title="MyAdamW：把三种写法接成一个 torch.optim.Optimizer 子类"
class MyAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=1e-2, impl="foreach"):
        if impl not in KERNELS:
            raise ValueError(f"unknown impl: {impl}")
        # !ref o-defaults +1
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, impl=impl)
        super().__init__(params, defaults)

    # !ref o-nograd
    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params, grads, ms, vs = [], [], [], []
            for p in group["params"]:
                # !ref o-skip +1
                if p.grad is None:
                    continue
                # !ref o-lazy +5
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                params.append(p)
                grads.append(p.grad)
                ms.append(state["exp_avg"])
                vs.append(state["exp_avg_sq"])
            if not params:
                continue
            step = self.state[params[0]]["step"]
            beta1, beta2 = group["betas"]
            # !ref o-call +4
            KERNELS[group["impl"]](
                params, grads, ms, vs, step,
                lr=group["lr"], beta1=beta1, beta2=beta2,
                eps=group["eps"], weight_decay=group["weight_decay"],
            )
        return loss
```

**说明**：

- [`defaults`](#o-defaults) 里的每一项都会复制进每个参数组，训练中改学习率就是改 `group["lr"]`。把 `impl` 也放进去，它就随参数组进了 `state_dict`；
- [`@torch.no_grad()`](#o-nograd)：参数是 `requires_grad=True` 的叶子张量，不关掉梯度记录，原地修改会报错；
- [没有梯度的参数跳过](#o-skip)，它的状态和步数都不动；
- [状态惰性创建](#o-lazy)，放在 `self.state[p]` 这个以参数对象为键的字典里；
- [调用算子](#o-call)时传的是列表。这里简化为同组参数步数相同，取第一个的（TE 的 `FusedAdam` 也是这样假定）；要像 PyTorch 那样支持各参数步数不同，就把步数做成张量列表传进去；
- 真要接 GPU 上的融合算子，调用之前还要像 `_fused_adam` 那样按（设备，类型）分组。

### 3. 状态怎样进 state_dict

基类的 `Optimizer.state_dict()` 已经把这件事做了，子类只要把状态放在 `self.state[p]` 和 `self.param_groups` 里。它返回两项：

- `state`：把 `self.state` 的键从参数对象换成序号（参数在各组里出现的顺序），值原样保留。`MyAdamW` 的每一项是 `{"step": 整数, "exp_avg": 张量, "exp_avg_sq": 张量}`；
- `param_groups`：每组的超参数，`params` 换成序号列表。

参数本身不在里面，它在模型的 `state_dict` 里。加载时 `load_state_dict` 按「序号 → 当前优化器里同一位置的参数」对上，只检查参数组的个数和每组的参数个数，所以**恢复时构造优化器传入参数的顺序必须和保存时一致**。它还会把状态里的张量转成和对应参数相同的类型与设备；`step` 例外，fused 或 capturable 时转成参数设备上的 float32，否则原样保留。状态类型和参数不同的优化器要自己重写 `state_dict` / `load_state_dict`，TE 的 `FusedAdam` 就是例子。

`state_dict()` 返回的是状态张量本身，不是副本。写 checkpoint 时 `torch.save` 会把它们序列化；只在内存里留一份「快照」而不复制，下一步 `step()` 就把它改了。

```python title="优化器状态进 checkpoint：存、读、再走一步"
def roundtrip(obj):                       # torch.save 再 torch.load
    buf = io.BytesIO()
    torch.save(obj, buf)
    buf.seek(0)
    return torch.load(buf)

def make_optimizer(cls, params, **extra):
    return cls(params, lr=HP["lr"], betas=(HP["beta1"], HP["beta2"]),
               eps=HP["eps"], weight_decay=HP["weight_decay"], **extra)

params_a = [torch.nn.Parameter(p.clone()) for p in params0]
opt_a = make_optimizer(MyAdamW, params_a, impl="foreach")
for grads in grad_seq[:4]:                # 先走 4 步
    for p, g in zip(params_a, grads):
        p.grad = g.clone()
    opt_a.step()
sd = opt_a.state_dict()
print("state_dict 的键：", list(sd.keys()))
print("state[0] 的键：", list(sd["state"][0].keys()), "step =", sd["state"][0]["step"])
print("param_groups[0]：", {k: v for k, v in sd["param_groups"][0].items()})
ckpt = roundtrip({"params": [p.detach() for p in params_a], "optim": sd})

def resume(load_optim_state):             # 从 checkpoint 恢复，走第 5 步
    params = [torch.nn.Parameter(p.clone()) for p in ckpt["params"]]
    opt = make_optimizer(MyAdamW, params, impl="foreach")
    if load_optim_state:
        opt.load_state_dict(roundtrip(ckpt["optim"]))
    for p, g in zip(params, grad_seq[4]):
        p.grad = g.clone()
    opt.step()
    return [p.detach() for p in params]

for p, g in zip(params_a, grad_seq[4]):   # 不中断：接着走第 5 步
    p.grad = g.clone()
opt_a.step()
uninterrupted = [p.detach() for p in params_a]
print(f"恢复了优化器状态，第 5 步与不中断的差：{max_abs_diff(resume(True), uninterrupted):.3e}")
print(f"只恢复参数，第 5 步与不中断的差：{max_abs_diff(resume(False), uninterrupted):.3e}")
```

脚本在这一段之前，先把 `MyAdamW` 的三种 `impl` 各走 5 步，和第三章第 4 节的 `torch.optim.AdamW(foreach=False)` 比参数（`run_optimizer(MyAdamW, params0, grad_seq, impl=impl)`）。同一次运行（PyTorch 2.2.2，CPU）的后两段输出：

```text title="adamw_three_ways.py 的输出（PyTorch 2.2.2，CPU，第 3、4 段）"
== 3. MyAdamW（三种 impl）vs torch.optim.AdamW ==
MyAdamW(impl='single'): 0.000e+00
MyAdamW(impl='foreach'): 0.000e+00
MyAdamW(impl='fused'): 0.000e+00
== 4. 优化器状态进 checkpoint ==
state_dict 的键： ['state', 'param_groups']
state[0] 的键： ['step', 'exp_avg', 'exp_avg_sq'] step = 4
param_groups[0]： {'lr': 0.01, 'betas': (0.9, 0.95), 'eps': 1e-08, 'weight_decay': 0.1, 'impl': 'foreach', 'params': [0, 1, 2, 3]}
恢复了优化器状态，第 5 步与不中断的差：0.000e+00
只恢复参数，第 5 步与不中断的差：1.335e-02
```

**说明**：

- 第 3 段：接成优化器之后，三种 `impl` 的参数和 `torch.optim.AdamW` 的逐位相同；
- `state_dict()` 的两项就是上面说的 `state` 和 `param_groups`。第 0 个参数的状态有 `step`、`exp_avg`、`exp_avg_sq` 三个键，走了 4 步所以 `step = 4`；`impl` 跟着 `param_groups` 进了 `state_dict`，`params` 换成了序号 `[0, 1, 2, 3]`；
- 恢复了优化器状态时，第 5 步和不中断的逐位相同；只恢复参数时差 0.0134，和学习率 0.01 同一个量级。

`resume(False)` 只恢复参数：$$m$$、$$v$$ 从 0 开始，步数从 1 开始，第 5 步被当成第 1 步，更新量回到 ±$$\eta$$（第二章手算的第一步就是这个情形）。训练不会报错，只是恢复后的头几百步和不中断的训练走得不一样。多卡时优化器状态怎样分片保存、换卡数后怎样重分片，见[《大规模训练工程（08）：分布式 checkpoint——格式、异步保存与重分片恢复》](/distributed-checkpoint-format-async-save-and-resharding.html#3-优化器状态为什么最难)。

### 4. 测试

和谁比、比什么，照 PyTorch 自己的测试来。`test/test_optim.py` 的 `test_fused_matches_forloop` 和 `test_foreach_matches_forloop` 共用一个 `_compare_between`：

| 做法 | PyTorch 的测试里怎样做 |
|---|---|
| 和谁比 | 同一个优化器类，`fused`（或 `foreach`）开和关各建一个，模型和输入相同 |
| 走几步 | 7 步 |
| 比什么 | 每一步之后比更新后的参数，和优化器状态里的每一项 |
| 中途的扰动 | 第 3 步（从 0 数的 `i == 2`）不算梯度就调 `step()`；之后冻结一层两步再解冻 |
| 边界形状 | 参数列表最后加一个零维张量 |
| 类型 | foreach 只测 float64；fused 测 float64、float32、float16、bfloat16 |
| inf | `test_fused_does_not_step_if_foundinf`：设 `found_inf` 为 1，`step()` 后参数不变、步数为 0 |

表：PyTorch 对优化器多种实现做一致性测试的方法（v2.14.0 的 test/test_optim.py）

**说明**：

- 「中途的扰动」测的正是状态：没有梯度的那一步，参数、$$m$$、$$v$$、步数都不能动；冻结的那一层，步数要比别的层少；
- 容忍度：float64 下两种实现应当只差舍入；低精度类型用放宽的容忍度，该文件里给 float16 留的常量是 `{"atol": 1e-5, "rtol": 1e-4}`；
- 自己的算子还要加三项：存一次 checkpoint 再恢复，下一步与不中断的一致（上一节的 `resume(True)`）；参数是 DTensor 时能调用；在 profiler 里确认 `step` 区间内确实是自己的融合算子，而不是悄悄走了回退。

## 七、优化器状态的约束与验收

### 1. 重计算与多卡

[激活重计算](# "tip: 前向时不保存一段网络的中间激活，反向到这一段时把前向再跑一遍。用时间换显存。PyTorch 里是 torch.utils.checkpoint。")把一段前向跑两遍，两遍必须算出同样的数。优化器没有这个问题：它不在前向里，重计算不会重放它。FP8 的缩放系数在前向里被读写，重计算时要专门处理，见[《FP8 训练算子：缩放系数从哪来》的「重计算：第二遍前向要用第一遍的状态」](/fp8-training-operators.html#1-重计算第二遍前向要用第一遍的状态)。

优化器状态在多卡下没有「归约」的问题，它跟着参数走：参数怎样切，$$m$$、$$v$$ 就怎样切，各卡更新各自的那片。它的问题在 checkpoint 的重分片上，见[《大规模训练工程（08）：分布式 checkpoint——格式、异步保存与重分片恢复》](/distributed-checkpoint-format-async-save-and-resharding.html#3-优化器状态为什么最难)。

### 2. CUDA Graph 与 capturable

[CUDA Graph](# "tip: 把一串 kernel 启动录下来，之后整串一次回放，省掉每次启动的 CPU 开销。回放的是录制时的 kernel 和参数地址，Python 代码不再执行。") 回放时 Python 代码不执行，只有录下来的 kernel 在跑。跨步状态要活过回放，必须满足两条：状态在 GPU 上、地址不变；更新它的操作要么是录进去的 kernel，要么放在回放之外。

| 算子 | 状态 | 处理 |
|---|---|---|
| PyTorch 的 Adam，for-loop 与 foreach | `step` 默认是 CPU 上的张量，偏差修正在 Python 里算成标量 | `capturable=True`：`step` 放到 GPU 上，偏差修正改用张量运算。`Adam.step` 开头有检查，正在录制而有参数组没设 `capturable` 时抛 `RuntimeError` |
| PyTorch 的 Adam，fused | `step` 已经在 GPU 上，kernel 读它的地址；步数加 1 是一次 `_foreach_add_` | 同样要设 `capturable=True` 才能通过上面的检查 |
| TE `FusedAdam` | `group["step"]` 默认是 Python 整数 | `capturable=True`：步数和学习率都变成 GPU 上的张量。Megatron-LM 用 `optimizer_cuda_graph` 配置项打开 |

表：CUDA Graph 下优化器的跨步状态

CUDA Graph 对算子的一般要求见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

### 3. 测试与验收

| 验收项 | 优化器 |
|---|---|
| 数值对不对 | 与单张量循环版逐步比参数和状态，float64，至少走过两步 |
| 状态更新对不对 | 没有梯度的一步不动；冻结的参数步数不涨；`found_inf` 时整步跳过且步数回退 |
| checkpoint | 存、读、再走一步，与不中断的一致；只恢复参数时应当不一致（确认测试真的测到了状态） |
| 重放 | 不涉及 |
| 多卡 | 参数是 DTensor 时能调用；各卡结果与单卡切片一致 |
| 确认真的被选中 | profiler 的 `Optimizer.step#…` 区间里是融合算子；Megatron-LM 看 `USING_PYTORCH_OPTIMIZER` 和优化器对象的类型 |

表：优化器的验收清单

现成的测试在哪：

- PyTorch v2.14.0 的 `test/test_optim.py`：`test_foreach_matches_forloop`、`test_fused_matches_forloop`、`test_fused_does_not_step_if_foundinf`、`test_fused_mixed_precision_state_init`（验证混合精度路径下状态确实是 bf16）；
- 本文练习脚本 `adamw_three_ways.py` 的第 2 至 4 段，对应上表的前三行。

优化器状态和 FP8 的缩放系数、推理侧的 KV cache 放在一起的对照表，见[《FP8 训练算子：缩放系数从哪来》的「带跨步状态的算子的共同点与验收」](/fp8-training-operators.html#十一带跨步状态的算子的共同点与验收)。

## 八、本文小结

1. **优化器的一步是作用在全部参数上的原地算子**。AdamW 每个元素读参数、梯度、$$m$$、$$v$$，写参数、$$m$$、$$v$$。状态是每个参数张量一份 `exp_avg`、`exp_avg_sq` 和一个 `step`，惰性创建；Llama 3 8B 用 float32 时状态占 64.2 GB，是参数的两倍。
2. **三种实现算同一个公式，差在循环体拆成几遍**。for-loop 每个参数张量 9 次运算；foreach 用 `torch._foreach_*` 把它们变成 9 次算子调用，但每个元素仍被读写 20 次（80 字节）；fused 是 `_foreach_add_` 加一次 `_fused_adamw_`，每个元素读写 7 次（28 字节）。
3. **`_fused_adamw_` 是张量列表上的原地算子**：schema 里 `Tensor(a!)[]` 标出会被写的列表；CUDA 上经 `FusedAdamWKernel.cu`、`fused_adamw_impl.cu` 到 `fused_adam_utils.cuh` 的 `adam_math`。一次调用按 65536 个元素一块、每次启动最多 320 块（CUDA 13 构建时 2240 块）分批，Llama 3 8B 账面上是 384 次或 55 次启动。
4. **默认不是 fused**。`fused`、`foreach` 都不指定时，参数全在 CUDA 等设备上就用 foreach，在 CPU 上用 for-loop；fused 必须显式传。fused 不支持对优化器求导和 TorchScript，配合 `GradScaler` 时把反缩放和 inf 检查并进 kernel。
5. **框架的选法**：torchtitan 的配置项默认 `"fused"`，另有把 $$m$$、$$v$$ 存成 bf16 的 `"fused_opt_states_bf16"`；Megatron-LM 按 `import` 是否成功在 TE、Apex、PyTorch 之间回退，退到 PyTorch 时没有传 `fused`，走的是 foreach，并失去 precision-aware 选项。
6. **自己写融合优化器交四样**：kernel、标好 `!` 的 schema、把状态放在 `self.state[p]` 里的 `Optimizer` 子类、与单张量循环版逐步比对并覆盖「没有梯度的一步」「存读 checkpoint」的测试。
7. **优化器状态不受重计算和多卡归约牵扯**：它不在前向里，跟着参数切分。要录进 CUDA Graph 时步数必须在 GPU 上，参数组要设 `capturable`。状态丢了不报错，只是恢复后的训练和不中断的不一样，所以验收必须有「存、读、再走一步」的对照，并且确认只恢复参数时结果确实不同。

**落地顺序**：

1. 在 CPU 上写出单张量循环版，用手算的两步核对；
2. 写 foreach 版和逐元素版，与单张量版、`torch.optim.AdamW` 逐步比对参数和状态；
3. 接成 `Optimizer` 子类，做「存、读、再走一步」的测试；
4. 定 schema，登记成算子，把逐元素版换成真正的 kernel；
5. 上多卡前登记 DTensor 的分片策略，在 profiler 里确认调用的是自己的算子。

配套代码：[`operator-development/training-only-operators/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/training-only-operators)，`adamw_three_ways.py` 是第三、六章的三种写法、`MyAdamW` 和优化器 checkpoint 的对照。脚本只依赖 PyTorch，在笔记本的 CPU 上就能跑；文中贴的输出是在一台 Intel Mac、PyTorch 2.2.2（CPU）上跑出来的，第三章另有一行是 Linux、PyTorch 2.14.0（CPU）上的。第四章的 CUDA 融合 kernel 需要 NVIDIA 显卡，本文只读它的源码，没有运行；第四章的 kernel 启动次数是按源码规则推算的账面数字。

## 九、自测

1. 一个参数当前是 0.5，梯度是 −0.04，AdamW 第一步，$$\eta = 0.01$$、$$\lambda = 0.1$$、$$\beta_1 = 0.9$$、$$\beta_2 = 0.95$$。更新后是多少？如果梯度是 −4.0 呢？

   <details markdown="1"><summary>答案</summary>
   权重衰减：$$0.5 \times (1 - 0.01 \times 0.1) = 0.4995$$。第一步偏差修正后的 $$m$$ 等于 $$g$$，修正后的 $$v$$ 开方等于 $$\lvert g \rvert$$，比值是 −1，更新量 $$-0.01 \times (-1) = +0.01$$，结果 0.5095。梯度换成 −4.0，比值仍是 −1，结果还是 0.5095：第一步的更新量只由学习率定。
   </details>

2. 一个模型有 100 个参数张量，全在一张 GPU 上，类型相同。`torch.optim.AdamW` 的三种实现，一步各发起多少次张量运算或算子调用？

   <details markdown="1"><summary>答案</summary>
   for-loop：每个张量 9 次（步数加 1、权重衰减、`lerp_`、`mul_`、`addcmul_`、`sqrt`、除、`add_`、`addcdiv_`），共 900 次。foreach：只有一个（设备，类型）组，9 次 `_foreach_` 算子调用。fused：`_foreach_add_` 给步数加 1，加一次 `_fused_adamw_`，共 2 次。
   </details>

3. 参数、梯度、$$m$$、$$v$$ 都是 float32。for-loop 和 fused 每个参数各读写多少字节？配合 `GradScaler` 时 fused 是多少，为什么多了？

   <details markdown="1"><summary>答案</summary>
   for-loop：8 个运算合计读写 20 次，80 字节。fused：读参数、梯度、两个矩 4 次，写参数、两个矩 3 次，28 字节。配合 `GradScaler` 时 kernel 把除以 `grad_scale` 之后的梯度写回，多写一次，32 字节；这样 `step()` 之后梯度是反缩放过的，和普通路径的行为一致。
   </details>

4. 构造 `torch.optim.AdamW(model.parameters(), lr=3e-4)`，什么都不多传。模型在 CUDA 上时用哪种实现？模型在 CPU 上呢？为什么不是 fused？

   <details markdown="1"><summary>答案</summary>
   CUDA 上是 foreach（`_multi_tensor_adam`），CPU 上是 for-loop（`_single_tensor_adam`）。`fused`、`foreach` 都是 `None` 时，`adam()` 调 `_default_to_fused_or_foreach(params, differentiable, use_fused=False)`：`use_fused` 写死为 `False`，源码注释说要给 fused 实现留磨合时间；foreach 支持的设备列表是 `cuda`、`xpu`、`mtia` 和自定义后端，不含 `cpu`。
   </details>

5. 一个 Megatron-LM 训练环境里没装 Transformer Engine，也没装 Apex，`decoupled_weight_decay` 为真。优化器是哪个类、哪种实现？再打开 `--use-precision-aware-optimizer` 会怎样？

   <details markdown="1"><summary>答案</summary>
   两次 `ImportError` 后回退到 PyTorch，`USING_PYTORCH_OPTIMIZER` 为 `True`，类是 `torch.optim.AdamW`。Megatron-LM 构造它时没有传 `fused`，参数在 CUDA 上，PyTorch 默认用 foreach，每个参数读写 80 字节。打开 `--use-precision-aware-optimizer` 时，`OptimizerConfig` 的校验要 `import` TE 的 `FusedAdam`，导入失败抛 `RuntimeError`（'--use-precision-aware-optimizer requires FusedAdam from TransformerEngine, but not found.'）。
   </details>

[^q0]: 优化器的状态是每个参数张量一份 `exp_avg`、`exp_avg_sq`（形状、类型、设备都和参数相同）和一个标量 `step`，存在优化器对象的 `self.state[p]` 字典里，第一次 `step()` 时才创建；Llama 3 8B 用 float32 时占 64.2 GB。它经 `optimizer.state_dict()` 进 checkpoint，键是参数的序号，加载时按构造优化器时的参数顺序对回去。丢了不报错：$$m$$、$$v$$ 从 0 重新累积，步数从 1 开始，头一段更新量和不中断的训练不同。详见[第二章](#二adamw-的一步算什么)、[第六章](#六自己写一个融合优化器要交什么)。

[^q1]: for-loop（`_single_tensor_adam`）对每个参数张量做 9 次运算，N 个张量 9N 次，每个参数读写 80 字节（float32）；foreach（`_multi_tensor_adam`）每个（设备，类型）组 9 次 `torch._foreach_*` 算子调用，读写量不变，另有一份和全部参数一样大的临时张量；fused（`_fused_adam`）每组 2 次调用（`_foreach_add_` 加步数，`_fused_adamw_` 做其余全部），每个参数读写 28 字节，配合 `GradScaler` 时 32 字节。一次 `_fused_adamw_` 调用在 CUDA 上按块分批成多次 kernel 启动。`fused`、`foreach` 都不指定时不会选 fused：参数都是 `Tensor` / `Parameter` 且在 `cuda`、`xpu`、`mtia` 等设备上时用 foreach，否则（包括 CPU）用 for-loop。详见[第四章](#四pytorch-里的三种实现)。
