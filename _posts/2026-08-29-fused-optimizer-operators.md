---
layout: post
series: operator-development
title: "算子开发（15）：融合优化器"
subtitle: "Fused Optimizers: Three Implementations of AdamW, How Frameworks Choose, and Optimizer State"
tags: [Operator, Kernel, PyTorch, Optimizer, Training, AI-Infra]
catalog: true
updated: 2026-12-29
date: 2026-08-29
---

> **更新 @2026-12-29**：框架源码引用基于 PyTorch v2.14.0、Transformer Engine v2.22.0、Megatron-LM core_v0.21.0 和 torchtitan v0.5.0。第四章自己写的 Triton kernel，输出取自 Triton 3.9.0、PyTorch 2.16.0 的解释器运行。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《带反向的算子》](/operators-with-backward.html)算出了 RMSNorm 的 `weight` 的梯度：`[4.58, 2.76, −1.76, 5.52]`。拿到梯度，下一步就是改参数。做这件事的是**优化器**，每个训练步的最后跑一次，把全部参数改一遍。

它和前面讲过的算子有两处不同：一是公式很短，却要碰一遍所有的参数；二是它有**记忆**，这一步算出的东西，下一步还要用。本文的核心问题是：

> **PyTorch 的 AdamW 有三种实现，它们差在哪，没有指定时默认用哪种？[^q0] 优化器要跨步记住什么，存在哪里，丢了会怎样？[^q1] 换成 Muon 这样要做矩阵乘的更新，算子又该怎样写？[^q2]**

读完本文，应该能手算一步 AdamW，写出一个融合 kernel 并接成优化器，能算出一步要读写多少显存，能查出一次训练到底用了哪种实现，也能说出 Muon 和它差在哪。

## 一、总览

本文按**从公式到一个能用的优化器**组织：先手算两步，再把同一个公式写成三种样子，写成 GPU kernel，接成一个优化器；然后看 PyTorch 和训练框架里现成的实现，把自己写的接进 torchtitan；再讲它的记忆怎样保存、怎样测试。最后换一个更新要做矩阵乘的优化器 Muon，看哪些结论不再成立。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：从 AdamW 的公式到交付一个融合优化器
flowchart TB
    subgraph GA["写出来：从公式到一个优化器（第二至五章）"]
        direction TB
        C2["<b>AdamW 的一步算什么（第二章）</b><br/>• 4 个参数手算两步<br/>• 状态是 m、v 和步数"]
        C3["<b>同一个公式的三种写法（第三章）</b><br/>• for 循环、foreach、融合<br/>• 每个数读写 20 遍还是 7 遍"]
        C4["<b>自己写融合 kernel（第四章）</b><br/>• 一个 program 算一段<br/>• 多个张量怎样一次启动<br/>• 注册成原地算子"]
        C5["<b>接成一个 Optimizer（第五章）</b><br/>• 参数组放超参数<br/>• 状态第一次用到时才建"]
        C2 -- "落成代码" --> C3
        C3 -- "七遍的那种写成 kernel" --> C4
        C4 -- "kernel 只管算，状态要有人管" --> C5
    end
    subgraph GB["用起来：现成的怎样选，自己的怎样接（第六至八章）"]
        direction TB
        C6["<b>PyTorch 的三种实现（第六章）</b><br/>• 默认用哪种<br/>• 和 GradScaler 的配合"]
        C7["<b>训练框架怎样选（第七章）</b><br/>• torchtitan、Megatron-LM、TE<br/>• 判断表"]
        C8["<b>接进 torchtitan（第八章）</b><br/>• 切分规则<br/>• 配置类和参数匹配"]
        C6 -- "框架再包一层" --> C7
        C7 -- "现成的不够用" --> C8
    end
    subgraph GC["管好它：跨步的记忆（第九、十章）"]
        direction TB
        C9["<b>优化器的状态（第九章）</b><br/>• 怎样存、怎样读回<br/>• 丢一样会怎样<br/>• CUDA Graph"]
        C10["<b>测试与验收（第十章）</b><br/>• 没有梯度、溢出的一步<br/>• 切开与不切要一样"]
        C9 --> C10
    end
    C11["<b>Muon（第十一章）</b><br/>• 更新要做矩阵乘<br/>• 参数分给两个优化器<br/>• 切在几张卡上要通信"]
    GA -- "对照真实源码" --> GB
    GB -- "跨步的记忆要管好" --> GC
    GC -- "更新不再逐个数算时" --> C11
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    classDef c fill:#e8f5e9,stroke:#2e7d32
    classDef d fill:#f3e5f5,stroke:#6a1b9a
    class C2,C3,C4,C5 a
    class C6,C7,C8 b
    class C9,C10 c
    class C11 d
```

**说明**：

- **写出来 ① 公式**：用 4 个数走两步，看清状态是什么（[第二章](#二adamw-的一步算什么)）。
- **写出来 ② 三种写法**：在 CPU 上写，和 PyTorch 对数（[第三章](#三同一个公式的三种写法)）。
- **写出来 ③ kernel**：Triton 二十来行（[第四章](#四自己写融合-kernel)）。
- **写出来 ④ 优化器**：谁来放 `m`、`v`，什么时候建（[第五章](#五接成一个-optimizer)）。
- **用起来 ① PyTorch**：三种实现、默认选择、各要读写多少（[第六章](#六pytorch-里的三种实现)）。
- **用起来 ② 框架**：几个训练框架各怎样选，附判断表（[第七章](#七训练框架怎样选优化器实现)）。
- **用起来 ③ 接自己的**：切分规则、配置类、checkpoint（[第八章](#八把自己写的算子接进-torchtitan)）。
- **管好它 ① 状态**：存、读、恢复（[第九章](#九优化器的状态)）。
- **管好它 ② 验收**：六条检查（[第十章](#十测试与验收)）。
- **换一种更新**：Muon 的原理、写法、多卡，和三个框架里的实现（[第十一章](#十一muon更新要做矩阵乘的优化器)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | AdamW 的一步算什么 | 读写什么<br/>手算两步<br/>为什么要修正<br/>状态占多少内存 |
| 三 | 同一个公式的三种写法 | for 循环<br/>foreach<br/>融合<br/>和 `torch.optim.AdamW` 比对 |
| 四 | 自己写融合 kernel | 一个 program 算一段<br/>多个张量一次启动<br/>注册成原地算子 |
| 五 | 接成一个 `Optimizer` | 参数组和状态各放什么<br/>`MyAdamW` |
| 六 | PyTorch 里的三种实现 | 三个函数<br/>融合 kernel<br/>默认用哪种<br/>和 `GradScaler` 的配合<br/>一步的账 |
| 七 | 训练框架怎样选 | torchtitan<br/>Megatron-LM<br/>Transformer Engine<br/>判断表 |
| 八 | 接进 torchtitan | 分布式张量<br/>`register_sharding`<br/>配置类<br/>初始化那一步的坑 |
| 九 | 优化器的状态 | 存进 checkpoint<br/>读回来再走一步<br/>CUDA Graph<br/>重计算与多卡 |
| 十 | 测试与验收 | 清单<br/>没有梯度的一步<br/>溢出的一步<br/>切在两张卡上 |
| 十一 | Muon | 原理<br/>小矩阵手算<br/>怎样写成算子<br/>参数怎样分<br/>多卡怎样算<br/>三个框架的实现 |
| 十二 | 本文小结 |  |
| 十三 | 自测 | 10 道题 |
| 十四 | 附录 | 限制、测试方法、排查 |

表：本文的章节安排

版本：PyTorch v2.14.0、[Transformer Engine](# "tip: NVIDIA 的 Transformer 训练加速库，简称 TE，提供 FP8 线性层、融合的归一化加线性层、融合优化器等。") v2.22.0、Megatron-LM core_v0.21.0、torchtitan v0.5.0。

## 二、AdamW 的一步算什么

### 1. 一步读写什么

[AdamW](# "tip: Adam 加上解耦的权重衰减：衰减直接乘在参数上，不混进梯度里。LLM 训练的默认优化器。") 给每个参数多记两个数：

- `m`：梯度的滑动平均，记「最近往哪边走」。PyTorch 里叫 `exp_avg`；
- `v`：梯度平方的滑动平均，记「最近的梯度有多大」。PyTorch 里叫 `exp_avg_sq`。

![优化器一步读写什么](/img/in-post/fused-optimizer-operators-io.svg)

全部是**原地**改写：不产生新的输出张量，直接写回原来的位置。

### 2. 手算第一步

学习率 0.01，$$\beta_1 = 0.9$$，$$\beta_2 = 0.95$$，权重衰减 0.1：

![AdamW 第一步的手算](/img/in-post/fused-optimizer-operators-step1.svg)

`m` 除以 √`v`，梯度的大小就约掉了。**第一步走多远只由学习率定，梯度只决定方向**。以后的每一步，学习率定的是量级，具体走多远还要看梯度的方向稳不稳定，见下一节。

写成公式，第 $$t$$ 步依次做四件事（$$\eta$$ 是学习率，$$\lambda$$ 是权重衰减，$$\epsilon$$ 是防止除以 0 的小数）：

$$
\begin{aligned}
p &\leftarrow p\,(1 - \eta\lambda) && \text{权重衰减} \\
m &\leftarrow \beta_1 m + (1-\beta_1)\, g && \text{梯度的滑动平均} \\
v &\leftarrow \beta_2 v + (1-\beta_2)\, g^2 && \text{梯度平方的滑动平均} \\
p &\leftarrow p - \eta \, \frac{m / (1-\beta_1^t)}{\sqrt{v / (1-\beta_2^t)} + \epsilon} && \text{更新}
\end{aligned}
$$

### 3. 第二步用到上一步留下的数

第二步的梯度是 `[4, −2, −2, 1]`。`m` 里还留着九成上一步的：

![AdamW 第二步的手算](/img/in-post/fused-optimizer-operators-step2.svg)

方向来回变的参数走得慢，方向一直不变的走得快。这就是 `m` 的用处，也是为什么它不能丢。

### 4. 为什么要除以 1 − 0.9ᵗ

`m` 从 0 开始，头几步偏小。设梯度每一步都是 g：

- 第 1 步，m = 0.1g，只有该有的十分之一，除以 0.1 才变回 g；
- 第 2 步，m = 0.9 × 0.1g + 0.1g = 0.19g，要除以 0.19；
- 第 t 步，该除的正好是 1 − 0.9ᵗ。步数多了，它趋近 1，就不用修了。

`v` 同理，除以 1 − 0.95ᵗ。两个都不修，比值就不是 1：

![不做偏差修正时头几步的比值](/img/in-post/fused-optimizer-operators-bias.svg)

这一步叫**偏差修正**。它要知道现在是第几步，所以步数也要记住。

公式的来历和 Adam 与 AdamW 的区别见[《深度学习基础（06）：优化器——从 SGD 到 AdamW 与学习率调度》](/optimizers-from-sgd-to-adamw.html#五adamw-与-l2-正则的区别)。

### 5. 状态占多少内存

换成真实的大小。Llama 3 8B 有 291 个参数张量、8,030,261,248 个参数：

![Llama 3 8B 的参数、梯度与优化器状态各占多少](/img/in-post/fused-optimizer-operators-state-mem.svg)

参数、`m`、`v` 通常都用 float32 存，原因在第七章第 3 节。多卡训练时这 128 GB 切到各卡上，每张卡只更新自己那一份。

**优化器一步的开销，就是把这 128 GB 读写一遍**。公式本身几乎不花时间，读写几遍才是关键。下一章就围绕这一点。

## 三、同一个公式的三种写法

### 1. for 循环：一个张量一个张量来

公式里每一小步写成一个张量运算，对每个参数张量依次做：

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

- [`p.mul_`](#s-decay) 是权重衰减；[`lerp_`](#s-m) 一次算完 `0.9 × m + 0.1 × g`；[`v`](#s-v) 要两次运算；
- [分母](#s-denom)要一个和参数一样大的临时张量；
- [最后一行](#s-update)更新参数，`m` 的修正并进了系数里。

291 个张量，就要发起 291 × 8 次运算。每发起一次都有固定开销：过一遍 Python 和 [Dispatcher](# "tip: PyTorch 里按张量的设备、类型等把一次算子调用送到具体 kernel 的那一层。每次调用都要过它，有固定开销。")。

### 2. foreach：一次交一批张量

PyTorch 有一组名字以 `_foreach_` 开头的算子，参数是**张量的列表**。`torch._foreach_mul_(params, 0.999)` 等于对每个张量做一次 `mul_`，但只算一次调用：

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

`for` 不见了。两种写法做的事一样多，只是先后不同：

![for 循环与 foreach 的执行顺序](/img/in-post/fused-optimizer-operators-order.svg)

代价是[分母那份临时张量](#f-tmp)：所有参数的同时存在，等于多占一整份参数的内存。

### 3. 融合：一个数只过一遍

把 8 个运算合成一个，每个数从头算到尾。先用 Python 循环写出来，看清读什么、写什么：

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

[读 4 个数](#u-load)，中间结果都是局部变量，最后[写 3 个数](#u-store)。和前两种比：

![八个小运算与一个融合 kernel 各读写每个数几遍](/img/in-post/fused-optimizer-operators-passes.svg)

| 写法 | 发起的次数（N 个张量） | 每个数读写 | 临时张量 |
|---|---|---|---|
| for 循环 | 8 × N | 20 次 | 一个张量那么大 |
| foreach | 8 | 20 次 | 全部参数那么大 |
| 融合 | 1 | 7 次 | 没有 |

表：AdamW 三种写法的发起次数与读写次数

foreach 省的是发起的次数，融合才省读写。为什么这种运算的时间都花在读写上，见[《融合与 MoE——GEMM 之外的 kernel》](/fused-and-moe-kernels.html#三融合省的是往返显存)。

### 4. 和 `torch.optim.AdamW` 比对

三个函数用同一组初值和梯度各走 5 步，和 PyTorch 自带的比（`adamw_three_ways.py`）：

```text title="adamw_three_ways.py 第 2 段的输出（PyTorch 2.2.2，CPU）"
== 2. 与 torch.optim.AdamW 比对（float64，4 个张量，5 步）==
single   vs torch.optim.AdamW(foreach=False): 0.000e+00
foreach  vs torch.optim.AdamW(foreach=False): 0.000e+00
fused    vs torch.optim.AdamW(foreach=False): 0.000e+00
torch.optim.AdamW(foreach=True) vs (foreach=False): 0.000e+00
```

一位都不差。比对时要注意两点：

- **用 float64**。三种写法的运算先后不完全一样，舍入可能不同；用 float64，舍入的差别很小，不会和真正的错混在一起；
- **至少走两步**。第一步 `m`、`v` 从 0 开始，比值恒为 ±1，很多错看不出来。第二步才用到上一步的状态。

## 四、自己写融合 kernel

### 1. 一个 program 算一段

![融合 AdamW 的一个 program 读写什么](/img/in-post/fused-optimizer-operators-program.svg)

写成 Triton，和上一章的 Python 循环几乎一样：

```python title="triton_adamw.py：一个 program 更新 BLOCK 个参数"
@triton.jit
def adamw_kernel(P, G, M, V, numel, lr, beta1, beta2, eps, weight_decay, bc1, bc2_sqrt, BLOCK: tl.constexpr):
    # !ref ta-seg +1
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)       # 这个 program 负责的一段
    mask = i < numel
    # !ref ta-load +3
    p = tl.load(P + i, mask=mask, other=0.0)
    g = tl.load(G + i, mask=mask, other=0.0)
    m = tl.load(M + i, mask=mask, other=0.0)
    v = tl.load(V + i, mask=mask, other=0.0)
    # !ref ta-math +3
    p = p * (1.0 - lr * weight_decay)
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * g * g
    p = p - lr * (m / bc1) / (tl.sqrt(v) / bc2_sqrt + eps)
    # !ref ta-store +2
    tl.store(P + i, p, mask=mask)
    tl.store(M + i, m, mask=mask)
    tl.store(V + i, v, mask=mask)
```

**说明**：

- [每个 program 领一段](#ta-seg)，最后一段可能不满，用 `mask` 挡住；
- [读 4 次](#ta-load)、[在寄存器里算](#ta-math)、[写 3 次](#ta-store)；
- 没有跨行、跨 program 的求和，所以不会有[《带反向的算子》](/operators-with-backward.html#2-反向的难点都要往同一个梯度里加)里那种先后不定的问题。

### 2. 多个张量怎样一次启动

上面的 kernel 一次只管一个张量，291 个张量要启动 291 次。小张量很多时，启动的开销比计算还大。

**办法一：查表**。把所有张量切成块，填一张表交给 kernel，每个线程块查表领活。PyTorch 用的就是这种：

![把多个张量切块装进两次 kernel 启动](/img/in-post/fused-optimizer-operators-chunk-table.svg)

装表在 CPU 上做，先把每个张量切成块，再每满一次的量就装成一次启动：

```python title="chunk_table.py：把多个张量切块、装进几次启动"
def build_launches(numels, chunk, max_blocks):
    """返回每次启动的表，一行是（第几个张量，第几块）；线程块号就是行号。"""
    # !ref ct-table
    table = [(t, c) for t, n in enumerate(numels) for c in range((n + chunk - 1) // chunk)]
    # !ref ct-split
    return [table[i:i + max_blocks] for i in range(0, len(table), max_blocks)]

def blocks_of(launch, numels, chunk):
    """每个线程块按表算出自己负责的一段：起点和个数。"""
    # !ref ct-block
    return [(t, c * chunk, min(chunk, numels[t] - c * chunk)) for t, c in launch]
```

```text title="chunk_table.py 的输出：三个张量 5、10、3 个数，每块 4 个，一次最多 4 块"
第 1 次启动
  线程块 0：张量 0，从第 0 个起 4 个数
  线程块 1：张量 0，从第 4 个起 1 个数
  线程块 2：张量 1，从第 0 个起 4 个数
  线程块 3：张量 1，从第 4 个起 4 个数
第 2 次启动
  线程块 0：张量 1，从第 8 个起 2 个数
  线程块 1：张量 2，从第 0 个起 3 个数
```

- [先排成一张长表](#ct-table)，[再按一次能装的块数切开](#ct-split)；
- [最后一步在 GPU 上做](#ct-block)：线程块拿自己的编号查表，算出起点和个数。

表是作为 kernel 的参数传进去的，参数区有大小限制，所以一次装的块数有上限。**融合成一个 kernel，不等于只启动一次**。

**办法二：先拼成一整块**。开训前把所有参数搬进一块连续内存，各参数变成这块内存上的一段。`m`、`v`、梯度也这样放，一步就只启动一次：

![把三个张量搬进一整块连续内存](/img/in-post/fused-optimizer-operators-flatten.svg)

```python title="triton_adamw.py：把一组参数搬进一整块连续内存"
def flatten(params):
    """把一组参数搬进一整块连续内存，参数变成这块内存上的视图。之后一次启动就能更新全部。"""
    flat = torch.cat([p.detach().reshape(-1) for p in params])
    off = 0
    for p in params:
        # !ref ta-view
        p.data = flat[off:off + p.numel()].view_as(p)
        off += p.numel()
    return flat
```

[参数还是原来的参数](#ta-view)，只是数据换了地方，模型不用改。限制是这一组参数的类型、学习率和权重衰减要相同。

### 3. 注册成原地算子

要让 PyTorch 认得它，用 `torch.library.custom_op` 注册。比前几篇多一件事：**写明哪些输入会被改掉**。

```python title="triton_adamw.py：注册成改写三个张量列表的算子"
# !ref ta-mut
@torch.library.custom_op("lab::fused_adamw_", mutates_args=("params", "exp_avgs", "exp_avg_sqs"))
def fused_adamw_(params: Sequence[Tensor], grads: Sequence[Tensor], exp_avgs: Sequence[Tensor],
                 exp_avg_sqs: Sequence[Tensor], step: int, *, lr: float, beta1: float, beta2: float,
                 eps: float, weight_decay: float, block: int = 1024) -> None:
    global LAUNCHES
    bc1, bc2_sqrt = 1 - beta1**step, (1 - beta2**step) ** 0.5
    # !ref ta-loop +4
    for p, g, m, v in zip(params, grads, exp_avgs, exp_avg_sqs):
        n = p.numel()
        adamw_kernel[(triton.cdiv(n, block),)](
            p, g, m, v, n, lr, beta1, beta2, eps, weight_decay, bc1, bc2_sqrt, BLOCK=block)
        LAUNCHES += 1
```

**说明**：

- [`mutates_args`](#ta-mut) 列出参数、`m`、`v`。漏写一个，PyTorch 就当它没变过，编译时可能把读它的运算挪到前面去；
- 参数是张量的列表，返回空；
- [循环](#ta-loop)里每个张量启动一次。

PyTorch 由这些推出 schema。`Tensor(a0!)[]` 里的 `!` 就是「会被改写」。用解释器运行的输出：

```text title="triton_adamw.py 的输出（Triton 3.9.0 解释器，PyTorch 2.16.0 CPU）"
schema: lab::fused_adamw_(Tensor(a0!)[] params, Tensor[] grads, Tensor(a2!)[] exp_avgs, Tensor(a3!)[] exp_avg_sqs, SymInt step, *, float lr, float beta1, float beta2, float eps, float weight_decay, SymInt block=1024) -> ()
== 1. 接进 MyAdamW，走 5 步，和 torch.optim.AdamW 比（float32）==
  参数最大误差 2.4e-07
  exp_avg 最大误差 8.9e-08
  exp_avg_sq 最大误差 1.2e-07
  4 个张量、5 步，启动 kernel 20 次
== 2. 先拼成一整块，一步只启动一次 ==
  参数最大误差 2.4e-07，启动 kernel 5 次
```

误差在 10⁻⁷ 量级，是 float32 舍入的大小。解释器只能验对错，不能测快慢。输出里的 `MyAdamW` 是下一章写的优化器类。

## 五、接成一个 `Optimizer`

### 1. 参数组和状态各放什么

kernel 只管算。`m`、`v`、步数放在哪、什么时候建，由 `torch.optim.Optimizer` 的子类管。它手里有两样东西：

![param_groups、参数与 state 的关系](/img/in-post/fused-optimizer-operators-state-tree.svg)

- **`param_groups`**：参数分成几组，每组一套超参数。常见的分法是矩阵做权重衰减，归一化的 `weight` 和偏置不做；
- **`state`**：以参数为键的字典，每个参数一份自己的记忆。

### 2. 把三种写法接进去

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

- [`defaults`](#o-defaults) 里的每一项会复制进每个参数组。训练中改学习率，改的就是 `group["lr"]`；
- [`no_grad`](#o-nograd) 不能少，不然原地改参数会报错；
- [没有梯度的参数跳过](#o-skip)，状态和步数都不动；
- [状态第一次用到时才建](#o-lazy)，放在 `self.state[p]` 里；
- [最后把几个列表交给算子](#o-call)。这里假定同组参数的步数相同，TE 也这样假定。

`KERNELS` 是一张「名字到函数」的表，里面有第三章的三种写法。第四章的 Triton 算子也加进这张表，用 `impl="triton"` 选中，上一章末尾的输出就是这样跑出来的。

## 六、PyTorch 里的三种实现

### 1. 三个函数对应三种写法

`torch/optim/adam.py` 里有三个函数，正好是第三章的三种写法：

| 函数 | 写法 | 一步发起几次 |
|---|---|---|
| `_single_tensor_adam` | for 循环 | 每个张量 9 次 |
| `_multi_tensor_adam` | foreach | 每组 9 次 |
| `_fused_adam` | 融合 | 每组 2 次 |

表：torch.optim.AdamW 的三种实现（v2.14.0）

**说明**：

- 比第三章多出的一次，是给步数加 1；
- 「组」是指设备和类型都相同的一批张量。全部参数在一张卡上、类型相同，就只有一组；
- 每个张量有自己的步数。某个参数某一步没有梯度，它的步数就不加。

最短的是 `_fused_adam`，除了步数，全交给一个算子：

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

**说明**：[步数先加 1](#fu-step)；[AdamW 走 `_fused_adamw_`](#fu-pick)，Adam 走另一个；[`grad_scale`、`found_inf`](#fu-amp) 和[退回步数](#fu-undo)在第 4 节讲。

### 2. `_fused_adamw_` 的 kernel

CUDA 版的循环体和第四章的 Triton 版一一对应：

```cpp title="aten/src/ATen/native/cuda/fused_adam_utils.cuh：adam_math（v2.14.0，节选）"
// !ref am-load +3
auto param = static_cast<opmath_t>(r_args[kParamIdx][ii]);
auto grad = static_cast<opmath_t>(r_args[kGradIdx][ii]);
auto exp_avg = static_cast<opmath_t>(r_args[kExpAvgIdx][ii]);
auto exp_avg_sq = static_cast<opmath_t>(r_args[kExpAvgSqIdx][ii]);
...
    param -= lr * weight_decay * param;
...
// !ref am-math +7
exp_avg = std::fma(beta1, exp_avg, std::fma(-beta1, grad, grad));
exp_avg_sq =
    std::fma(beta2, exp_avg_sq, std::fma(-beta2, grad * grad, grad * grad));
const opmath_t step_size = lr / bias_correction1;
...
denom = (std::sqrt(exp_avg_sq) / bias_correction2_sqrt) + eps;
...
param -= step_size * exp_avg / denom;
```

**说明**：

- [读 4 个数](#am-load)，[算完](#am-math)再写 3 个；
- 多个张量用第四章第 2 节的查表办法，每块 65536 个数；
- 调用链是 `FusedAdamWKernel.cu` → `fused_adamw_impl.cu` → `fused_adam_utils.cuh`。它在 `native_functions.yaml` 里的 schema 见附录第 1 节。

> [!NOTE] 为什么和 for 循环可能差最后一位
>
> `std::fma(a, b, c)` 是 a × b + c，乘完不舍入，加完才舍入一次。for 循环版的乘和加是两次运算，各舍入一次。

### 3. 没有指定时默认用哪种

**默认是 foreach，不是最快的 fused**。源码注释说明了原因：fused 通常更快，但想让它多用一段时间，再设成默认：

```python title="torch/optim/adam.py：adam() 里选择实现的部分（v2.14.0，节选）"
# Respect when the user inputs False/True for foreach or fused. We only want to change
# the default when neither have been user-specified. Note that we default to foreach
# and pass False to use_fused. This is not a mistake--we want to give the fused impl
# bake-in time before making it the default, even if it is typically faster.
if fused is None and foreach is None:
    _, foreach = _default_to_fused_or_foreach(
        params, differentiable, use_fused=False
    )
```

判断的顺序：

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

三个例子：

| 怎样构造 | 参数在哪 | 用哪种 |
|---|---|---|
| `AdamW(params)` | GPU | foreach |
| `AdamW(params)` | CPU | for 循环 |
| `AdamW(params, fused=True)` | GPU 或 CPU | fused |

表：三种构造方式各用哪种实现（v2.14.0）

**所以要用 fused，必须自己传 `fused=True`**。它有几条限制（参数是浮点、不能对这一步求导等），列在附录第 2 节。

### 4. 和 `GradScaler` 的配合

用 float16 训练时，太小的梯度会变成 0，所以先把损失放大，梯度跟着变大，更新前再除回去。放大过头会溢出成 inf，那一步就要跳过。这些由 `torch.amp.GradScaler` 管（原理见[《训练系统（下）——Optimizer、混合精度与 checkpoint》](/pytorch-training-system-optimizer-mixed-precision-and-checkpoint.html#2-gradscaler给-float16-的梯度留出范围)）。

fused 优化器把「除回去」和「要不要跳过」都放进自己的 kernel：

![fused 优化器配合 GradScaler 的正常一步与溢出一步](/img/in-post/fused-optimizer-operators-scaler.svg)

步数为什么先加 1、溢出了再减回去：kernel 做偏差修正要用这一步的新步数，所以必须在启动之前加好；而这一步有没有溢出，要等 kernel 读到 `found_inf` 才知道，这时已经来不及不加，只能事后减掉 `found_inf`。正常时它是 0，减了等于没减，所以不用判断。

普通优化器做不到这一点：`GradScaler` 要先单独跑一个 kernel 把梯度除一遍，再把「有没有 inf」取回 CPU，等 GPU 干完活才能决定。fused 省掉一遍读写和一次等待。

代价是除过的梯度要写回去，每个参数多写 4 字节。用 bf16 训练一般不需要 `GradScaler`，bf16 能表示的范围和 float32 一样大。

### 5. 一步的账：发起几次、读写多少

![五种配置下每个参数一步读写的字节数](/img/in-post/fused-optimizer-operators-bytes.svg)

再算次数。假设 291 个张量全在一个设备上：

| 实现 | 从 Python 发起 | 启动 kernel |
|---|---:|---:|
| for 循环 | 2619 | 2328 |
| foreach | 9 | 约 3072 |
| fused | 2 | 387 |

表：Llama 3 8B 的 AdamW 一步在三种实现下的发起与启动次数（按 v2.14.0 用 CUDA 12 构建时的装表规则推算，未在 GPU 上实测）

**说明**：

- 387 是这样来的：291 个张量共切成 122,593 块，每次最多 320 块，要 384 次；另有 291 个步数要加 1，一次最多 110 个张量，要 3 次；
- **foreach 启动 kernel 的次数不一定比 for 循环少**。这个模型的张量都很大，一个张量就要好几次启动。foreach 省的是从 Python 发起的次数。张量又多又小时，它才两样都省。

> [!NOTE] 用 CUDA 13 构建的 PyTorch
>
> kernel 的参数区更大，一次能装 2240 块而不是 320 块。foreach 降到约 440 次，fused 降到 56 次，for 循环不变。

## 七、训练框架怎样选优化器实现

### 1. torchtitan：配置项，默认 fused

torchtitan 用 PyTorch 自带的优化器，`foreach`、`fused` 两个参数直接写在配置里，默认 `fused=True`：

```python title="torchtitan/components/optim/optimizer.py：AdamW.Config（v0.5.0，节选）"
foreach: bool | None = None
fused: bool | None = True
moment_dtype: MomentDType = "parameter"
moment_cpu_offload_fraction: float = 0.0
```

后两项管 `m`、`v` 怎么存，都要求 `fused=True`，否则构造时报错：

- **`moment_dtype="bfloat16"`**：把 `m`、`v` 存成 bf16，状态从 64.2 GB 减到 32.1 GB。做法是在第一步之前先把这两份状态按 bf16 建好；PyTorch 的 kernel 看到类型不同，就读进来转成 float32 算，算完再转回去；
- **`moment_cpu_offload_fraction`**：把这一比例的 `m`、`v` 放在 CPU 的锁页内存里，fused 的 kernel 直接在那里读写，只支持 CUDA。

### 2. Megatron-LM：按导入是否成功在三个库之间回退

```python title="megatron/core/optimizer/__init__.py：优化器的三级回退（core_v0.21.0，节选）"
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

**说明**：

- **只看装没装**，不看 GPU 型号，也不看参数类型；
- 退到最后一级，没有传 `fused`，按上一章的规则走 foreach。**名字还叫 Adam，每个参数的读写却从 28 字节变成 80**，只有一条警告；
- `--use-precision-aware-optimizer`（把 `m`、`v` 存成低精度）要靠 TE，没装 TE 会直接报错；只有同时打开 `optimizer_cpu_offload` 时例外，那时用的是 Megatron-LM 自己的 `HybridDeviceOptimizer`。

怎样查一次训练实际用了哪种，见附录第 4 节。按能力逐个检查的另一种选法见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#五选不到时悄悄换还是报错)。

### 3. Transformer Engine：参数是 bf16 时怎么办

模型常用 bf16 存参数。但优化器不能直接改 bf16：

![bf16 参数丢掉小更新与两种保存高精度副本的办法](/img/in-post/fused-optimizer-operators-remainder.svg)

只存 16 位的那个数是这样来的：float32 的 0.996 和它舍入成的 bf16 差 0.996 − 0.99609375 = −0.00009375。float32 在这附近每格是 2⁻²⁴，所以差 −0.00009375 ÷ 2⁻²⁴ ≈ −1573 格，一个 int16 放得下。

TE 的 `FusedAdam` 两种都支持：`master_weights=True` 存整份，再加 `store_param_remainders=True` 只存 16 位。PyTorch 的 fused 没有这个功能。bf16 参数它也收，但直接在 bf16 上改，小的更新照样会丢。

TE 和 PyTorch 的 fused 其余的差别：

| 项 | PyTorch `fused=True` | TE `FusedAdam` |
|---|---|---|
| `m`、`v` 的类型 | 和参数相同，或 bf16 | float32、float16、bf16、FP8 可选 |
| 步数 | 每个张量一个 | 每组一个 |
| 高精度副本 | 没有 | 整份或只存 16 位 |
| 设备 | CPU、CUDA、MPS、XPU | 只有 GPU |

表：PyTorch 的 fused AdamW 与 TE FusedAdam 的差别（PyTorch v2.14.0、TE v2.22.0）

TE 存 checkpoint 之前，会把低精度的状态都转回 float32。这样换一种状态精度训练，旧的 checkpoint 还能读。

### 4. 什么时候选哪种

| 情形 | 选 | 原因 |
|---|---|---|
| 参数在 GPU 上，浮点类型 | `fused=True`，自己传 | 28 字节对 80 字节；默认不会选它 |
| float16 加 `GradScaler` | `fused=True` | 少一遍读写，少一次等待 |
| 状态太占显存 | torchtitan 的 `moment_dtype="bfloat16"`，或 TE 的低精度状态 | 状态减半 |
| 参数是 bf16 | TE `FusedAdam` 加 `master_weights` | 更新要在 float32 上做 |
| 要对优化器这一步求导 | for 循环 | 另外两种都不支持 |
| 不能用 fused，张量又多又小 | foreach | 发起和启动的次数都少 |
| 不能用 fused，显存又紧 | for 循环 | foreach 要多占一整份参数 |
| Megatron-LM | 装上 TE | 不装会悄悄退到 foreach |
| 用 Muon | 三个框架都带了，见第十一章 | 更新要做矩阵乘，不能逐个数融合 |
| 更新规则是新的 | 自己写（第四、五、八章） | 自带的只有固定几种 |

表：AdamW 实现的选择（PyTorch v2.14.0、TE v2.22.0、Megatron-LM core_v0.21.0、torchtitan v0.5.0）

训练系统层面的配置见[《大规模训练工程（08）：千卡配置与调优（下）——MFU 只有 32%，缺的 10 个点怎样找回来》](/thousand-gpu-tuning-finding-lost-mfu.html#五处置二融合fp8编译cuda-graph)。

## 八、把自己写的算子接进 torchtitan

训练框架要拿到自己写的优化器，还差三样：

1. 参数切在多张卡上时，PyTorch 要知道这个算子能不能各卡只算自己那片；
2. 框架能按配置把它建出来，把参数交给它；
3. 它的状态能进框架的 checkpoint。

### 1. 分布式张量：参数怎样切，状态就怎样切

![参数切在两张卡上时各卡只更新自己的分片](/img/in-post/fused-optimizer-operators-dtensor.svg)

torchtitan 的参数是 [DTensor](# "tip: PyTorch 的分布式张量：一个逻辑张量加上它在各卡上的切分方式。")。对它调用一个算子，PyTorch 要先知道各卡只算自己那片对不对。`_foreach_*` 和 `_fused_adamw_` 的规则 PyTorch 都带了；**自己写的算子没有规则，第一次调用就报错**：`Operator ... does not have a sharding strategy registered.`。

### 2. 用 `register_sharding` 写一条切分规则

规则写起来最简单的是「一次更新一个张量」的算子。第四章那个收张量列表的版本，列表里每个参数的切法可以不同，一条规则写不下，所以这里另包一个只收一组 p、g、m、v 的，kernel 不变：

```python title="triton_adamw_dtensor.py：只更新一个张量的算子和它的切分规则（没有运行）"
import torch
import triton
from torch import Tensor
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.experimental import register_sharding
from triton_adamw import adamw_kernel

@torch.library.custom_op("lab::adamw_one_", mutates_args=("p", "m", "v"))
def adamw_one_(p: Tensor, g: Tensor, m: Tensor, v: Tensor, step: int, *, lr: float, beta1: float,
               beta2: float, eps: float, weight_decay: float, block: int = 1024) -> None:
    n = p.numel()
    adamw_kernel[(triton.cdiv(n, block),)](
        p, g, m, v, n, lr, beta1, beta2, eps, weight_decay,
        1 - beta1**step, (1 - beta2**step) ** 0.5, BLOCK=block)

# !ref rs-op
@register_sharding(torch.ops.lab.adamw_one_.default)
def adamw_one_sharding(p, g, m, v, step, **hyper):
    # !ref rs-rep
    ok = [([], [Replicate()] * 4)]
    # !ref rs-shard
    ok += [([], [Shard(d)] * 4) for d in range(len(p.shape))]
    return ok
```

- [规则挂在算子上](#rs-op)，函数的参数和算子一样，只是张量换成了描述它形状和切法的对象；
- 返回一张清单，每项是「输出怎样放，输入怎样放」。这个算子没有输出，所以前一半是空的；
- [四个输入都是完整的](#rs-rep)，可以；
- [四个输入都沿同一维切开](#rs-shard)，也可以。

实际的切法不在清单里时，要看是哪个输入（按 v2.14.0 的源码推出，没有在多卡上跑过）：

- **`p` 不在清单里**：报错。算子名以 `_` 结尾，DTensor 就当它原地改写第一个输入，第一个输入不能搬；
- **`g` 的切法和 `p` 不同**：PyTorch 先把 `g` 搬成和 `p` 一样，再算；
- **`m`、`v` 的切法和 `p` 不同**：也会先搬，但搬出来的是一份新张量，更新写进新张量就丢了，**不报错**。所以 `m`、`v` 必须和 `p` 切法一样。torchtitan 里状态跟着参数切，平时遇不到。

`register_sharding` 还标着实验性，以后可能改。背景见[《分布式 PyTorch（上）——DDP 与 FSDP2：计算不切开》](/pytorch-distributed-ddp-and-fsdp2.html)。

### 3. 继承 `torch.optim.AdamW`，只换 `step`

第五章的 `MyAdamW` 是从 `Optimizer` 继承的，状态要自己建。接进框架时换个办法：继承 PyTorch 的 `AdamW`，状态的名字、类型、什么时候建都沿用它的，只重写 `step`：

```python title="titan_adamw.py：torchtitan 能按配置建出来的优化器（没有运行）"
from dataclasses import dataclass

import torch
from torchtitan.components.optim import BaseOptimizer
from torchtitan_recipes.models.llama3 import llama3_8b
from triton_adamw_dtensor import adamw_one_

class TritonAdamW(torch.optim.AdamW, BaseOptimizer):
    # !ref ti-config +5
    @dataclass(kw_only=True, slots=True)
    class Config(BaseOptimizer.Config):
        lr: float = 8e-4
        betas: tuple[float, float] = (0.9, 0.95)
        eps: float = 1e-8
        weight_decay: float = 0.1

    # !ref ti-init
    def __init__(self, config, *, params, parallelism_context=None):
        super().__init__(params, lr=config.lr, betas=config.betas, eps=config.eps,
                         weight_decay=config.weight_decay, foreach=False, fused=False)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            params, grads, ms, vs, steps = [], [], [], [], []
            # !ref ti-group
            self._init_group(group, params, grads, ms, vs, [], steps)
            for p, g, m, v, t in zip(params, grads, ms, vs, steps):
                t += 1
                # !ref ti-call +1
                adamw_one_(p, g, m, v, int(t), lr=group["lr"], beta1=beta1, beta2=beta2,
                           eps=group["eps"], weight_decay=group["weight_decay"])

def llama3_8b_triton_adamw():
    config = llama3_8b()
    # !ref ti-pattern
    config.optim.optimizer.optimizers = [TritonAdamW.Config(pattern=r".*", lr=3e-4)]
    return config
```

```bash title="用这份配置启动"
python -m torchtitan.train --module titan_adamw --config llama3_8b_triton_adamw
```

- [`Config` 列出能配的项](#ti-config)。基类里还有一项 `pattern`，是正则表达式，拿参数的名字去配；
- [构造函数的参数是定死的](#ti-init)：框架传进 `config`、已经挑好的参数，和一个管通信组的对象；
- [`_init_group`](#ti-group) 是 `torch.optim.AdamW` 自带的：跳过没有梯度的参数，第一次用到时建状态，把几个列表填好；
- [`pattern=r".*"`](#ti-pattern) 把全部参数都给它。列表里可以放几个优化器，按顺序匹配，先配上的先拿走。一个参数都没配上，或者有参数没人要，构造时都报错；
- [每个张量启动一次](#ti-call)，291 个张量就是 291 次。要减少启动次数，得回到第四章的两种办法。

启动日志里会有一行 `Optimizer TritonAdamW (model_part=0): 291 params [.*] {...}`，看到类名才算真的用上了。

### 4. 为什么不直接从 `Optimizer` 继承

torchtitan 存、读 checkpoint 之前，状态必须已经建好。如果还没走过一步，它就自己走一步：梯度全 0、学习率 0，参数不动，状态建出来。走完再把步数和 `m`、`v` 清零，**但清零只对 `torch.optim.Adam`、`AdamW` 和它们的子类做**：

```python title="torchtitan/components/optim/utils.py：init_optim_state（v0.5.0，节选）"
if isinstance(optim, (torch.optim.Adam, torch.optim.AdamW)):
    for param in params_to_initialize:
        state = optim.state[param]
        state["step"].zero_()
        state["exp_avg"].zero_()
        state["exp_avg_sq"].zero_()
```

从 `Optimizer` 直接继承的优化器不会被清零。步数停在 1，真正的第一步就成了第 2 步，修正的分母用错：

| 真正的第一步 | 修正后的 `m` | 修正后的 √`v` | 比值 |
|---|---|---|---:|
| 步数是 1（对） | 0.1g ÷ 0.1 = g | √(0.05g² ÷ 0.05) = g 的绝对值 | 1 |
| 步数是 2（错） | 0.1g ÷ 0.19 = 0.526g | √(0.05g² ÷ 0.0975) = 0.716 × g 的绝对值 | 0.735 |

表：初始化那一步没有清零时，第一步走多远（β₁ = 0.9，β₂ = 0.95）

第一步少走了四分之一，不报错。继承 `AdamW` 就没有这个问题，而且状态的名字和 torchtitan 自带的 `AdamW` 一样，两边的 checkpoint 可以互相读。

## 九、优化器的状态

### 1. 存进 checkpoint

`optimizer.state_dict()` 不用自己写，基类已经做好。它返回两样：每个参数的状态、每组的超参数。参数对象没法存盘，所以换成**序号**：

![参数顺序换了，状态就对错了人](/img/in-post/fused-optimizer-operators-state-order.svg)

另外要注意：

- 它返回的是状态本身，不是副本。只在内存里留一份，下一步就被改掉了；
- 状态是第一次 `step()` 才建的。还没走过一步就存，存下来是空的；
- 读回时，状态会被转成和参数一样的类型。状态精度和参数不同的优化器，要自己重写这两个函数，TE 就是这样做的。

### 2. 读回来再走一步

恢复得对不对，再走一步就知道：

![从 checkpoint 恢复后第 3 步的更新量](/img/in-post/fused-optimizer-operators-resume.svg)

`adamw_three_ways.py` 第 4 段在随机张量上做同样的事：走 4 步，存、读，再走第 5 步，和不中断的比。

```text title="adamw_three_ways.py 第 4 段的输出（PyTorch 2.2.2，CPU，节选）"
恢复了优化器状态，第 5 步与不中断的差：0.000e+00
只恢复参数，第 5 步与不中断的差：1.335e-02
```

第二行也要看：它应当**不是** 0。是 0，说明这个测试没测到状态。

多卡时各卡只有一片状态，换了卡数怎样重新切，见[《大规模训练工程（09）：分布式 checkpoint——格式、异步保存与重分片恢复》](/distributed-checkpoint-format-async-save-and-resharding.html#5-优化器状态按什么名字存)。

### 3. CUDA Graph 要 `capturable`

[CUDA Graph](# "tip: 把一串 kernel 启动录下来，之后整串一次回放，省掉每次启动的 CPU 开销。回放的是录制时的 kernel 和参数地址，Python 代码不再执行。") 把一串 kernel 录下来反复回放。步数如果由 Python 来数，回放时就不会涨：

![CUDA Graph 回放时步数停住与不停住的差别](/img/in-post/fused-optimizer-operators-capturable.svg)

PyTorch 有检查：正在录制，而参数组没设 `capturable=True`，`Adam.step` 直接报错。fused 的步数本来就在 GPU 上，也要设它才能过检查。Megatron-LM 的开关是 `optimizer_cuda_graph`。

更多要求见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

### 4. 重计算与多卡

- **重计算和优化器无关**。它重跑的是前向，优化器不在前向里。FP8 的缩放系数在前向里更新，才有这个问题，见[《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html#2-重计算第二遍前向要用第一遍的状态)；
- **多卡也不用求和**。AdamW 的状态跟着参数切，各更新各的。

## 十、测试与验收

### 1. 验收清单

| 查什么 | 怎样查 |
|---|---|
| 数值 | 和 for 循环版逐步比参数、`m`、`v`；float64，至少两步 |
| 没有梯度的一步 | 参数、状态、步数都不能动 |
| 溢出的一步 | `found_inf` 为 1 时什么都不变，步数退回 |
| checkpoint | 存、读、再走一步，和不中断的一致；只恢复参数时应当不一致 |
| 多卡 | 参数是 DTensor 时能调用；和单卡结果切开后一致 |
| 真的用上了 | profiler 里 `Optimizer.step#…` 这一段是自己的算子 |

表：优化器的验收清单

数值和 checkpoint 两条，第三章第 4 节和第九章第 2 节已经做过。下面补上另外三条的写法。PyTorch 自己的测试怎样写，见附录第 3 节。

### 2. 没有梯度的一步

冻结一层、或者某一步没走到某个专家时，参数的 `grad` 是 `None`。两个参数各走一步之后，第 2 步拿掉 `a` 的梯度：

```python title="optimizer_acceptance.py：没有梯度的一步（节选）"
a, b = (torch.nn.Parameter(torch.ones(3, dtype=torch.float64) * k) for k in (1, 2))
opt = MyAdamW([a, b], lr=0.01, impl=impl)
a.grad, b.grad = torch.ones_like(a), torch.ones_like(b)
opt.step()
before_a, before_b = snapshot(a, opt), snapshot(b, opt)
a.grad = None                                     # 第 2 步 a 没有梯度
opt.step()
```

```text title="optimizer_acceptance.py 第 1 段的输出（PyTorch 2.2.2，CPU）"
== 1. 没有梯度的一步 ==
  single   a 没动 True，b 动了 True，步数 a=1 b=2
  foreach  a 没动 True，b 动了 True，步数 a=1 b=2
  fused    a 没动 True，b 动了 True，步数 a=1 b=2
```

`a`、`b` 的步数从此不同。`MyAdamW` 假定同组参数步数相同，再走一步就会拿 `a` 的步数去修正 `b`。有参数会间歇没有梯度时，要像 `torch.optim.AdamW` 那样每个张量记一个步数。

### 3. 溢出的一步

直接设 `found_inf`，不用真的训练到溢出：

```python title="optimizer_acceptance.py：溢出的一步（节选）"
before = snapshot(p, opt)
p.grad = torch.tensor([float("inf"), 1.0, 1.0], device=dev)
opt.found_inf = torch.tensor(1.0, device=dev)
opt.step()
print(f"  参数、m、v、步数都没动 {same(before, snapshot(p, opt))}，步数 {opt.state[p]['step'].item():.0f}")
```

这一段测的是 `torch.optim.AdamW(fused=True)`，要这个设备上有融合实现。PyTorch 2.2.2 的 CPU 上没有，脚本会跳过，所以这里没有输出。

### 4. 参数切在两张卡上

`triton_adamw_dtensor.py` 起两个进程，把一个 6 × 4 的参数按行切开走两步，再拼回来和不切时比，要求逐位相同：每个数的算法和切不切无关，差一位就说明有哪个数看错了地方。它要 PyTorch 2.6 及以上，这里没有运行。

## 十一、Muon：更新要做矩阵乘的优化器

前面的一切都建立在一件事上：每个数只看自己的 p、g、m、v。所以怎样切段都行，多卡也不用通信。**Muon** 不是这样。它把一个权重矩阵的梯度当成整体来处理，更新里要做矩阵乘。Moonlight、Kimi K2 的预训练用的都是它，PyTorch、torchtitan、Megatron-LM 也都带了实现。

### 1. 原理：把强弱悬殊的几个方向拉平

一个矩阵可以拆成几个互相垂直的方向，每个方向有一个强度，叫**奇异值**。线性层的梯度往往只有少数几个方向很强，其余都很弱。照这样更新，弱的方向几乎学不到。AdamW 逐个数去调大小，看不见「方向」这回事。

![AdamW 与 Muon 对同一个梯度矩阵的第一步](/img/in-post/fused-optimizer-operators-muon-why.svg)

Muon 的做法是：方向不动，把强度都拉到 1 附近。写成公式，把梯度分解成 $$G = U \Sigma V^\top$$，$$\Sigma$$ 是奇异值，理想的更新就是去掉它，只留 $$U V^\top$$。

精确的分解在 GPU 上很慢。[Muon 的作者](https://kellerjordan.github.io/posts/muon/)改用**牛顿–舒尔茨迭代**（Newton–Schulz），只用矩阵乘就能逼近。先除以范数，让奇异值都落进 0 到 1，再反复做：

$$X \leftarrow a X + b\,(X X^\top) X + c\,(X X^\top)^2 X$$

系数是 $$a = 3.4445$$，$$b = -4.7750$$，$$c = 2.0315$$。这个式子不动 $$U$$ 和 $$V$$，只把每个奇异值 $$s$$ 换成 $$p(s) = a s + b s^3 + c s^5$$。

一步 Muon 从头到尾是这样：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：Muon 更新一个权重矩阵的一步
flowchart TB
    S1["<b>动量</b><br/>• B 是梯度的滑动平均，系数 0.95<br/>• 只有这一份状态，没有 v"]
    S2["<b>取待处理的矩阵</b><br/>• Nesterov：梯度和 B 按 0.05、0.95 混合<br/>• 行比列多就先转置"]
    S3["<b>除以范数</b><br/>• 所有数的平方和开方<br/>• 奇异值落进 0 到 1"]
    S4["<b>迭代 5 次</b><br/>• 每次三次矩阵乘<br/>• 奇异值被推到 1 附近"]
    S5["<b>更新参数</b><br/>• 先做权重衰减<br/>• 学习率按矩阵形状再乘一个系数"]
    S1 --> S2 --> S3 --> S4 --> S5
```

### 2. 手算一次迭代，再看五次

还是那个 2 × 3 的梯度。先除以范数 5.08，再做第一次迭代：

![Newton–Schulz 的一次迭代：三次矩阵乘](/img/in-post/fused-optimizer-operators-muon-iteration.svg)

五次下来，两个方向的强度这样变：

![五次迭代里各方向的奇异值](/img/in-post/fused-optimizer-operators-muon-converge.svg)

```text title="muon_steps.py 第 1 段的输出（PyTorch 2.2.2，CPU）"
== 1. 一个 2 × 3 的梯度 ==
G         [[4.0, 2.0, 1.0], [2.0, 0.6, 0.7]]  奇异值 [5.07, 0.387]
第 0 步后  [[0.787, 0.393, 0.197], [0.393, 0.118, 0.138]]  奇异值 [0.997, 0.076]
第 1 步后  [[0.534, 0.35, 0.092], [0.321, -0.069, 0.195]]  奇异值 [0.703, 0.26]
第 2 步后  [[0.803, 0.694, 0.055], [0.593, -0.406, 0.5]]  奇异值 [1.111, 0.814]
第 3 步后  [[0.475, 0.599, -0.062], [0.475, -0.58, 0.527]]  奇异值 [0.955, 0.718]
第 4 步后  [[0.796, 0.663, 0.067], [0.572, -0.358, 0.465]]  奇异值 [1.094, 0.744]
第 5 步后  [[0.45, 0.629, -0.089], [0.49, -0.66, 0.575]]  奇异值 [1.059, 0.7]
只对奇异值套 p(s) 五次： [0.7, 1.059]
精确的 UVᵀ [[0.696, 0.718, -0.011], [0.591, -0.563, 0.577]]
AdamW 第一步的比值 [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
```

- **奇异值按大小打印**，所以第 3 步和第 5 步两个数换了位置，原来弱的反而更大；
- **和精确的结果不相等**：左上角 0.45 对 0.696。这是有意的。系数挑的是「小的数涨得最快」，代价是停不到 1。作者的实验里，强度落在 1 附近就够用；
- **「只对奇异值套 p(s)」和整个矩阵算的一样**，说明迭代确实只改强度，不改方向。

### 3. 怎样写成算子：瓶颈换了

| 项 | AdamW | Muon |
|---|---|---|
| 一个新的数要看 | 自己的 4 个数 | 整行整列 |
| 状态 | `m`、`v`、步数 | 只有动量 `B` |
| 时间花在 | 读写显存 | 矩阵乘 |
| 融合成一个 kernel | 有用，80 字节降到 28 | 用处不大，时间本来就不花在读写上 |
| 怎样加速 | 一次启动装下多个张量 | 用低精度的矩阵乘；同形状的叠成一批；少做一半 |

表：AdamW 与 Muon 的算子差别

所以写 Muon 不用从头写 kernel，核心是把矩阵乘调好。PyTorch 的迭代只有几行：

```python title="torch/optim/_muon.py：_zeropower_via_newtonschulz 的主体（v2.14.0，节选）"
# !ref mu-bf16
ortho_grad = grad.bfloat16()
if grad.size(0) > grad.size(1):
    # !ref mu-tall
    ortho_grad = ortho_grad.T
...
for _ in range(ns_steps):
    # !ref mu-gram
    gram_matrix = ortho_grad @ ortho_grad.T
    # !ref mu-poly +2
    gram_update = torch.addmm(
        gram_matrix, gram_matrix, gram_matrix, beta=b, alpha=c
    )
    # !ref mu-back
    ortho_grad = torch.addmm(ortho_grad, gram_update, ortho_grad, beta=a)
```

- [转成 bf16 算](#mu-bf16)：结果只要大致落在 1 附近，不需要高精度；
- [行多于列时先转置](#mu-tall)，让 [`X` 乘自己的转置](#mu-gram)得到短边 × 短边的小矩阵；
- [`torch.addmm`](#mu-poly) 一次做完「乘以系数再加一个矩阵乘」，对应图里的 ②；[最后一句](#mu-back)对应 ③。

**能省的有两处**：

- **同形状的矩阵叠成一批**。专家权重有几百个一样大的矩阵，一个个算，时间都花在启动 kernel 上。叠起来用 `torch.baddbmm` 一次算完；
- **少算一半**。`X` 乘自己的转置是对称的，只算上三角就行，这种矩阵乘叫 [SYRK](# "tip: Symmetric Rank-K update：专算一个矩阵乘自己转置的 BLAS 运算，只算结果的一半。")。Megatron-LM 的 `--muon-use-syrk` 换用一个 Triton 写的 SYRK，近方阵时约省三分之一的运算。

按形状成批，写进优化器是这样：

```python title="muon_optimizer.py：按形状分桶，一桶一次 Newton–Schulz（节选）"
for p in group["params"]:
    # ... 取出 state 和 buf
    buf.lerp_(p.grad, 1 - mom)
    key = p.shape if group["batched"] else id(p)
    # !ref mb-bucket
    buckets[key].append((p, p.grad.lerp(buf, mom)))      # Nesterov
for items in buckets.values():
    # !ref mb-stack
    out = newton_schulz_batch(torch.stack([u for _, u in items]), group["steps"])
    self.calls += 1
    for (p, _), u in zip(items, out):
        # !ref mb-scale
        scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
        p.mul_(1 - group["lr"] * group["weight_decay"])
        p.add_(u, alpha=-group["lr"] * scale)
```

- [形状相同的进同一个桶](#mb-bucket)，[叠成三维张量](#mb-stack)交给批量矩阵乘；
- [学习率按形状调整](#mb-scale)：拉平之后每个方向的强度都是 1，和矩阵大小无关，所以要另乘一个系数。这里是默认的 √max(1, 行 ÷ 列)；`match_rms_adamw` 用 0.2 × √max(行, 列)，让一步的大小和 AdamW 接近，可以沿用 AdamW 的学习率。

### 4. 参数怎样分给两个优化器

Muon 只对隐藏层的权重矩阵有意义。其余参数还要另一个优化器：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个参数给 Muon 还是给 AdamW
flowchart TB
    Q1{"是权重矩阵吗"}
    Q2{"是 embedding 或输出层吗"}
    Q3{"里面拼了几个各自独立的矩阵吗"}
    A["<b>AdamW</b><br/>• 归一化的 weight、偏置<br/>• embedding、输出层"]
    M1["<b>Muon，整个矩阵一起</b><br/>• FFN 的权重<br/>• attention 的输出投影"]
    M2["<b>Muon，先切开再各做各的</b><br/>• 合在一起的 q、k、v 切成三块<br/>• 也可以每个 head 一块"]
    Q1 -- "不是" --> A
    Q1 -- "是" --> Q2
    Q2 -- "是" --> A
    Q2 -- "不是" --> Q3
    Q3 -- "不是" --> M1
    Q3 -- "是" --> M2
```

专家权重常叠成三维存，每个专家仍各是一个矩阵，第一问算「是」。第三问容易漏。q、k、v 常存成一个大矩阵，只是为了少做几次矩阵乘。不切开就去拉平，会把三个不相干的矩阵混在一起，结果不同，也不报错。

`muon_optimizer.py` 用一个三层的小模型走通了分组和成批：

```text title="muon_optimizer.py 的输出（PyTorch 2.2.2，CPU，节选）"
== 1. 参数怎样分 ==
Muon ： ['layers.0.w1.weight (32, 16)', 'layers.0.w2.weight (16, 32)', 'layers.1.w1.weight (32, 16)', 'layers.1.w2.weight (16, 32)', 'layers.2.w1.weight (32, 16)', 'layers.2.w2.weight (16, 32)']
AdamW： ['emb.weight', 'layers.0.norm.weight', 'layers.0.norm.bias', 'layers.1.norm.weight', 'layers.1.norm.bias', 'layers.2.norm.weight', 'layers.2.norm.bias', 'head.weight']
== 2. 同形状叠成一批 ==
10 步里 Newton–Schulz 启动：逐个 60 次，按形状成批 20 次
两种做法的参数最大差 0.0e+00
== 3. 训练 10 步 ==
损失 [3.621, 3.43, 3.248, 3.073, 2.903, 2.737, 2.573, 2.41, 2.248, 2.088]
Muon 的状态： ['momentum_buffer']
```

每步 6 个矩阵只有两种形状，所以成批之后每步算 2 次。这里在 CPU 上用 float64，两种做法逐位相同；GPU 上用 bf16 时，批量和逐个的矩阵乘舍入次序不同，最后几位会有差别。

### 5. 矩阵切在几张卡上时怎样算

张量并行时，一张卡上只有矩阵的几行或几列。AdamW 各算各的就行，Muon 不行：强度是整个矩阵的，只看自己那片算不出来。好在要通信的可以很小：

![参数按列切在两张卡上时怎样算 Muon](/img/in-post/fused-optimizer-operators-muon-tp.svg)

```text title="muon_steps.py 第 2 段的输出（PyTorch 2.2.2，CPU）"
== 2. 按列切到两张卡（卡 0 拿前 2 列，卡 1 拿第 3 列）==
整个的 gram       [[0.8124, 0.383], [0.383, 0.1876]]
两张卡各算再相加  [[0.8124, 0.383], [0.383, 0.1876]]
每步只对 gram 求和，结果与整个算的最大差 0.0e+00
各卡只管自己那片  [[0.378, 0.693, 0.571], [0.693, -0.8, 0.399]]  最大差 0.66
```

输出里的 gram 就是图里的 S。Megatron-LM 把几种算法都做成了选项（`--muon-tp-mode`）：

| 选项 | 怎样算 | 通信 | 和不切时一样吗 |
|---|---|---|---|
| `duplicated`（默认） | 先把整个矩阵收齐，每张卡都算一遍，取自己那片 | 一次，整个矩阵 | 一样 |
| `distributed` | 各算自己的 S，加起来，再各乘各的 | 每次迭代一次，短边 × 短边 | 一样 |
| `layer_sharded` | 每个矩阵指定一张卡，送过去算完再送回来 | 来回各一次 | 一样 |
| `blockwise` | 各卡只拉平自己那片 | 没有 | 不一样，换了卡数结果就变 |
| `auto` | 按运算量和带宽估一下，逐个稠密权重在前两种里选 | 看选了哪种 | 一样 |

表：Megatron-LM 的 Muon 在张量并行时的几种算法（core_v0.21.0）

`layer_sharded` 有前提：要同时开 `--use-distributed-optimizer` 和 `--muon-no-split-qkv`，后者关掉默认的 q、k、v 切开。只改 `--muon-tp-mode` 会报错。

`duplicated` 不省运算，几张卡重复算同一个矩阵；`distributed` 省运算，但每次迭代都要等一次通信。

### 6. 三个框架里的实现

| 项 | PyTorch v2.14.0 | torchtitan v0.5.0 | Megatron-LM core_v0.21.0 |
|---|---|---|---|
| 类 | `torch.optim.Muon` | `DistMuon` | `TensorParallelMuon`、`LayerShardedMuon` |
| 收哪些参数 | 只收二维的，否则报错 | `pattern` 配上的，二维或叠起来的专家权重 | 自动分：二维且不是 embedding、输出层的给 Muon |
| 其余参数 | 自己另建一个 AdamW | 列表里再放一个 `AdamW.Config` | `--muon-scalar-optimizer`，默认 adam |
| q、k、v 切开 | 不管，要自己切 | 用 `BlockShard` 写明每块几行 | 默认切成三块，可以每个 head 一块 |
| 多卡 | 没有专门处理 | 整个矩阵交给一张卡算，算完送回 | 上一节的几种选项 |
| 成批 | 没有，一个张量一个张量来 | 叠起来的专家权重用 `baddbmm` | `--muon-ns-batch-size`，默认 1；只在 `layer_sharded` 或张量并行域只有一张卡时有用 |
| 动量系数默认值 | 0.95，用 Nesterov | 0.95，用 Nesterov | 命令行 0.9（直接建 `OptimizerConfig` 时 0.95）<br/>Nesterov 要自己打开 |
| 迭代代码在哪 | `torch/optim/_muon.py` | `flex_shard/dist_muon.py` | 外部包 `emerging_optimizers` |

表：三个框架里的 Muon

**说明**：

- **同样叫 Muon，默认值不同**。把 torchtitan 的配置搬到 Megatron-LM，动量、Nesterov、迭代系数（`--muon-coefficient-type`，默认 `quintic`）和更新量的缩放（`--muon-scale-mode`，默认 `spectral`）都要对一遍；
- **PyTorch 的 Muon 没有 foreach 和 fused**，传 `foreach=True` 会报错；
- **torchtitan 要为每个矩阵写明怎样算**：`Owned()` 表示整个矩阵交给一张卡，`BlockShard(dim=0, block_sizes=(R,))` 表示每 R 行是一个独立的矩阵。两个外面都要再包一层 `ComputeLayout`，写明用在哪个 mesh 轴上，直接传会报 `ValueError`。它的参数必须是 DTensor；
- **Transformer Engine v2.22.0 没有 Muon 优化器**，只有其中 Newton–Schulz 那一步的多卡实现（`optimizers/newton_schulz.py`）。

在 torchtitan 里，配方把两个优化器按顺序放进列表，Muon 在前，AdamW 的 `r".*"` 收下剩下的：

```python title="torchtitan 里同时用 Muon 和 AdamW 的配置骨架（照 v0.5.0 的配方简写）"
OptimizersContainer.Config(
    optimizers=[
        DistMuon.Config(
            pattern=muon_pattern,                      # 只配隐藏层矩阵的名字
            compute_sharding_by_fqn=compute_sharding,  # 参数名 → ComputeLayout(shardings_by_mesh_axis={"dp_shard": Owned()})
            bucket_configs=bucket_configs,             # 哪些矩阵一起搬、一起算
            lr=muon_lr,
            weight_decay=0.1,
        ),
        AdamW.Config(pattern=r".*", lr=adamw_lr),
    ],
)
```

完整的例子见 `torchtitan_recipes/models/kimi_k3.py`。

### 7. 一步要多做多少运算

```text title="muon_steps.py 第 3 段的输出（PyTorch 2.2.2，CPU）"
== 3. Llama 3 8B 一步的运算量（只算隐藏层的矩阵）==
  wq (4096, 4096)  2.06 T 次
  wk (1024, 4096)  0.10 T 次
  wv (1024, 4096)  0.10 T 次
  wo (4096, 4096)  2.06 T 次
  w1 (14336, 4096)  5.50 T 次
  w2 (4096, 14336)  5.50 T 次
  w3 (14336, 4096)  5.50 T 次
32 层共 6.98 G 个参数，0.67 P 次；按 989 T 次/秒算 673 ms
同样这些参数，融合 AdamW 读写 28 字节/个，按 3.35 TB/s 算 58 ms
```

这是按 H100 的 bf16 峰值和显存带宽估的下限，不是实测，而且假定整个模型在一张卡上算。

**更新的运算量和 batch 无关**。训练一个 token 的前向加反向，大约是每个参数 6 次运算，8B 模型就是 48 G 次。所以这 0.67 P 次，相当于多训练约 1.4 万个 token。一步训练几十万个 token 时，它只占百分之几；拿小 batch 试跑，就会觉得 Muon 特别慢。

## 十二、本文小结

AdamW 的三种实现算的是同一个公式，差在每个数被读写几遍。默认用的不是最快的那种。优化器还有跨步的记忆，丢了不报错，只是训练悄悄走偏。

- **AdamW 算什么**：`m` 记方向，`v` 记大小，相除之后梯度的大小约掉。第一步走多远正好是学习率，以后学习率只定量级，方向越稳走得越远。状态是 `m`、`v` 和步数，Llama 3 8B 用 float32 时占 64.2 GB，是参数的两倍。
- **三种写法**：公式一样。for 循环和 foreach 每个数读写 20 次，80 字节；融合 7 次，28 字节。
- **写 kernel**：每个数互不相干，一个 program 管一段就行。多个张量一次启动，靠查表，或先拼成一整块。
- **注册**：会被改写的张量列表都要写进 `mutates_args`。
- **默认**：什么都不传，GPU 上是 foreach，CPU 上是 for 循环。要 fused 必须自己传。
- **框架**：torchtitan 默认 fused；Megatron-LM 没装 TE 会悄悄退到 foreach。
- **bf16 参数**：小更新会被舍掉，要另存高精度的一份，或只存差的 16 位。
- **接进 torchtitan**：给算子注册切分规则；继承 `torch.optim.AdamW`，只换 `step`；用 `pattern` 把参数交给它。
- **状态**：按序号对参数，顺序不能变；丢了不报错。验收要「存、读、再走一步」。
- **Muon**：把梯度矩阵各方向的强度拉到 1 附近，靠 5 次迭代、每次三次矩阵乘。时间花在矩阵乘，不在读写。只给隐藏层的矩阵用，其余仍是 AdamW；矩阵切在几张卡上时必须通信。

**落地顺序**：

1. CPU 上写 for 循环版，手算两步核对；
2. 写融合版，和它、和 `torch.optim.AdamW` 逐步比参数和状态；
3. 接成 `Optimizer`，测「没有梯度的一步」和「存、读、再走一步」；
4. 换成 Triton 或 CUDA 的 kernel，注册成原地算子；
5. 上多卡前注册 DTensor 的切分规则，接进框架的配置，在日志和 profiler 里确认用的是自己的。

**配套代码**：[`operator-development/training-only-operators/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/training-only-operators)。

- `adamw_steps.py`：本文各张图里的数；
- `adamw_three_ways.py`：三种写法、`MyAdamW`、checkpoint 的对照；
- `chunk_table.py`：多个张量怎样切块装表，只用标准库；
- `optimizer_acceptance.py`：没有梯度的一步、溢出的一步；
- `muon_steps.py`、`muon_optimizer.py`：Muon 的小矩阵例子，和按形状成批、按参数分组的最小实现；
- `triton_adamw.py`：Triton kernel 和算子注册，要 PyTorch 2.4 及以上；没有 GPU 时加 `TRITON_INTERPRET=1`；
- `triton_adamw_dtensor.py`、`titan_adamw.py`：切分规则和接进 torchtitan，前一个要两个进程，后一个要 torchtitan v0.5.0 和 GPU。

前四行的脚本只要 PyTorch 或标准库，笔记本 CPU 上就能跑。PyTorch 的 CUDA kernel、TE 和三个框架的 Muon 本文只读了源码，没有运行；启动次数、读写量和运算量是按源码算的账。

## 十三、自测

1. 一个参数是 0.5，梯度 −0.04，走 AdamW 第一步，学习率 0.01，权重衰减 0.1。新的值是多少？梯度换成 −4 呢？

   <details markdown="1"><summary>答案</summary>
   衰减后 0.5 × 0.999 = 0.4995。第一步比值是 −1，再加 0.01，得 0.5095。梯度换成 −4，结果一样：第一步只看方向。
   </details>

2. 某个参数连着 10 步的梯度是 +1、−1、+1、−1……它大约走多快？

   <details markdown="1"><summary>答案</summary>
   很慢。`m` 正负抵消，接近 0；`v` 一直接近 1。比值远小于 1，每步只走学习率的一小部分。
   </details>

3. 100 个张量，全在一张 GPU 上，类型相同。`torch.optim.AdamW` 三种实现各发起多少次？

   <details markdown="1"><summary>答案</summary>
   for 循环每个张量 9 次，共 900 次；foreach 9 次；fused 2 次，一次给步数加 1，一次更新。
   </details>

4. 同学说：「我换成了 foreach，发起次数少了 99%，更新应该快很多。」对吗？

   <details markdown="1"><summary>答案</summary>
   不一定。张量又多又小时会快很多。张量都很大时，时间花在读写上，foreach 还是 80 字节，几乎不变，还多占一整份参数的内存。要换成 fused。
   </details>

5. 自己写的优化器算子，注册时 `mutates_args` 漏写了 `exp_avgs`。会怎样？

   <details markdown="1"><summary>答案</summary>
   直接调用时看不出来，`m` 照样被改。但 PyTorch 以为 `m` 没变，编译时可能调换读写的先后，结果就错了。
   </details>

6. 参数存成 bf16，值是 1，每步该减 0.001，直接改 bf16。走 1000 步后是多少？

   <details markdown="1"><summary>答案</summary>
   还是 1。1 下方最近的 bf16 是 0.99609375，差 0.0039；减 0.001 每次都舍入回 1。要在 float32 的副本上更新。
   </details>

7. 训练中断后恢复，只读回了参数，没读优化器状态。会报错吗？怎样测出来？

   <details markdown="1"><summary>答案</summary>
   不报错。`m`、`v` 从 0 开始，步数从 1 开始，等于又走一次第一步，每个参数都走满学习率。测法：存、读、再走一步，和不中断的比。
   </details>

8. Megatron-LM 的环境里没装 TE 也没装 Apex。优化器用哪种实现？打开 `--use-precision-aware-optimizer` 呢？

   <details markdown="1"><summary>答案</summary>
   退到 `torch.optim.AdamW`，没传 `fused`，在 GPU 上走 foreach，每个参数读写 80 字节，只有一条警告。打开那个选项会直接报错，因为它要用 TE 的 `FusedAdam`。
   </details>

9. 自己写的优化器从 `Optimizer` 直接继承，接进 torchtitan。训练前读过一次 checkpoint 的状态字典，之后从头训练，第一步少走了约四分之一。为什么？

   <details markdown="1"><summary>答案</summary>
   torchtitan 为了把状态建出来，先用全 0 的梯度走了一步，步数变成 1。清零只对 `Adam`、`AdamW` 的子类做，所以真正的第一步被当成第 2 步，比值从 1 变成 0.735。改成继承 `torch.optim.AdamW`。
   </details>

10. 一个 4096 × 4096 的权重按列切在 4 张卡上。各卡用 Muon 只更新自己那 4096 × 1024，不通信。会报错吗？最少要通信什么才对？

    <details markdown="1"><summary>答案</summary>
    不报错，但等于对四个小矩阵分别拉平，是另一条更新规则，换了卡数结果就变。最少要在每次迭代里把各卡的 S（4096 × 4096）加起来，开头的范数也要各卡一起算。也可以把整个矩阵收齐再算。
    </details>

## 十四、附录

查资料时用，顺着读可以跳过。

### 1. `_fused_adamw_` 的 schema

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

梯度也带 `!`：配合 `GradScaler` 时，除过的梯度要写回去。`max_exp_avg_sqs` 是 AMSGrad 变体用的第三份状态。schema 的写法见[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html#1-operator-schema)。

### 2. `fused=True` 的限制

| 限制 | 不满足时 |
|---|---|
| 参数是浮点，在 `cuda`、`cpu`、`mps`、`xpu`、`hpu`、`mtia` 或自定义后端上 | `RuntimeError` |
| 不能对这一步求导（`differentiable=True`） | `RuntimeError` |
| 不能同时传 `foreach=True` | `RuntimeError` |
| 不能用 TorchScript | `RuntimeError` |
| 参数、梯度、`m`、`v` 类型相同；例外是 float32 的参数配 bf16 的 `m`、`v` | 检查失败，报错 |

表：fused=True 的限制（v2.14.0）

PyTorch 2.2.2 的 fused 只支持 `cuda`、`xpu` 和自定义后端，在 CPU 上会报错；v2.14.0 支持 CPU。

### 3. PyTorch 怎样测优化器的几种实现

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

相关的测试：`test_foreach_matches_forloop`、`test_fused_matches_forloop`、`test_fused_does_not_step_if_foundinf`、`test_fused_mixed_precision_state_init`。

### 4. 查一次训练用了哪种优化器

1. 搜启动日志：有 `Transformer Engine and Apex are not installed. Falling back to Torch optimizers.`，就是退到了 PyTorch；
2. 在训练进程里看 `megatron.core.optimizer.USING_PYTORCH_OPTIMIZER`，再打印优化器对象的类型；
3. 看 profiler：PyTorch 给每次 `step` 包了一段 `Optimizer.step#<类名>.step`。里面是一个融合算子，还是一串 `_foreach_`，一眼能分。

[^q0]: 差在每个数读写几遍。for 循环每个张量发起 9 次运算，每个参数读写 80 字节；foreach 一组只发起 9 次，读写仍是 80 字节，还多占一整份参数的内存；fused 一组 2 次，读写 28 字节。什么都不传时，GPU 上用 foreach，CPU 上用 for 循环；fused 要自己传。详见[第三章](#三同一个公式的三种写法)、[第六章](#六pytorch-里的三种实现)。

[^q1]: 要记住 `m`、`v`（和参数一样大）和步数，放在优化器的 `self.state[p]` 里，第一次 `step()` 时才建；Llama 3 8B 用 float32 时占 64.2 GB。它经 `state_dict()` 进 checkpoint，按参数的序号对应，所以恢复时参数的顺序不能变。丢了不报错：只恢复参数，等于又走一次第一步；只丢步数，步子会偏大。详见[第二章](#二adamw-的一步算什么)、[第五章](#五接成一个-optimizer)、[第九章](#九优化器的状态)。

[^q2]: AdamW 每个数只看自己，瓶颈是读写显存，所以要融合成一个 kernel；Muon 把整个梯度矩阵的各个方向拉到差不多强，要做 5 次迭代、每次三次矩阵乘，瓶颈是运算，所以要用 bf16 的矩阵乘、把同形状的矩阵叠成一批。它只用在隐藏层的二维权重上，embedding、输出层和一维参数仍用 AdamW；矩阵切在几张卡上时，至少要把每次迭代的小矩阵 S 跨卡求和。详见[第十一章](#十一muon更新要做矩阵乘的优化器)。
