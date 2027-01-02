---
layout: post
series: operator-development
title: "算子开发（16）：低精度训练算子：FP8 与 NVFP4"
subtitle: "Low-Precision Training Operators: FP8 Scaling Recipes and NVFP4"
tags: [Operator, Kernel, PyTorch, FP8, NVFP4, Training, Quantization, AI-Infra]
catalog: true
updated: 2027-01-03
date: 2026-08-30
---

> **更新 @2027-01-03**：框架源码引用基于 Transformer Engine v2.22.0 和 Megatron-LM core_v0.21.0。第七章自己写的 Triton kernel，输出取自 Triton 3.9.0、PyTorch 2.16.0 的解释器运行。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[FP8](# "tip: 8 位浮点格式。训练里常用两种：E4M3（4 位指数、3 位尾数，最大 448）和 E5M2（5 位指数、2 位尾数，最大 57344）。") 一个数只占 1 字节，矩阵乘比 bf16 快。代价是它能表示的数很少，直接转过去，小的数会变成 0。所以转之前先乘一个**缩放系数**（scale），用完再除回来。

推理时这不难：权重不变，scale 离线算一次就行。训练时权重每步都在变，激活每步都不同，scale 每一步都要重新定。**怎样定 scale，决定了这个算子长什么样**。本文的核心问题是：

> **用前几步的数来定 scale，要跨步记住什么，存在哪、怎样进 checkpoint？[^q0] 它给重计算和多卡带来什么麻烦？[^q1] 用这一步自己的数来定，有哪几种做法，什么时候选哪一种？[^q2] 反向怎样写，写好的 kernel 怎样接进训练框架？[^q3] 再降到 4 位（NVFP4），还要多做什么，值不值得？[^q4]**

读完本文，应该能手算每种做法的 scale，写出量化 kernel 和带反向的 FP8 线性层，说清 NVFP4 训练多出来的三件事各解决什么，看懂 [Transformer Engine](# "tip: NVIDIA 的 Transformer 训练加速库，简称 TE，提供 FP8 线性层、融合的归一化加线性层、融合优化器等。")（简称 TE）的几种方案，并按 GPU 型号和数据选出合适的一种。

## 一、总览

本文按 **scale 从哪来**组织：先讲「看前几步」和它带来的麻烦，再讲「看这一步」的三种做法；然后自己写量化 kernel，补上反向。FP8 讲完整了，再降到 4 位，看多出什么。最后看 TE 怎样实现、怎样选、怎样接进训练框架、怎样验收。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：scale 从前几步来，还是从这一步来
flowchart TB
    C2["<b>FP8 线性层里的 scale（第二章）</b><br/>• 为什么要乘 scale<br/>• 三种来源"]
    subgraph GA["看前几步（第三、四章）"]
        direction TB
        C3["<b>用历史定 scale（第三章）</b><br/>• 手算四步<br/>• 什么时候读、什么时候改"]
        C4["<b>有记忆带来的麻烦（第四章）</b><br/>• checkpoint、重计算<br/>• 多卡、CUDA Graph"]
        C3 -- "记忆要管好" --> C4
    end
    subgraph GB["看这一步（第五、六章）"]
        direction TB
        C5["<b>用这一步定 scale（第五章）</b><br/>• 整个张量一个<br/>• 每块一个：按块、MXFP8"]
        C6["<b>块分多小才有用（第六章）</b><br/>• 每行大小不同<br/>• 一列特别大<br/>• 梯度用哪种格式"]
        C5 -- "用真实舍入做实验" --> C6
    end
    subgraph GC["写出来、用起来（第七至十一章）"]
        direction TB
        C7["<b>自己写量化 kernel（第七章）</b><br/>• 三种做法各读几遍<br/>• 三个 Triton kernel"]
        C8["<b>反向（第八章）</b><br/>• 量化梯度，再乘两次<br/>• 手算、CPU 实现、kernel<br/>• 分块时要另一份布局"]
        C9["<b>降到 4 位：NVFP4（第九章）</b><br/>• 权重 16 × 16 一个 scale<br/>• 梯度随机舍入<br/>• 随机 Hadamard 变换<br/>• 值不值得换"]
        C10["<b>TE 的实现与怎样选（第十章）</b><br/>• 五种 recipe<br/>• 硬件条件、判断表"]
        C11["<b>接进训练框架（第十一章）</b><br/>• autocast、Megatron-LM<br/>• 换上自己的量化 kernel"]
        C7 -- "能转换了，还要能训练" --> C8
        C8 -- "再降一半，多做三件事" --> C9
        C9 -- "对照真实源码" --> C10
        C10 -- "选好了，接上去" --> C11
    end
    C12["<b>有状态的算子怎样验收（第十二章）</b><br/>• 和优化器、KV cache 对照<br/>• 反向、重计算的测试"]
    C2 --> GA
    GA -- "去掉记忆" --> GB
    GB -- "公式定了，写成 kernel" --> GC
    GC --> C12
    classDef a fill:#fff3e0,stroke:#b45309
    classDef b fill:#e3f2fd,stroke:#1565c0
    classDef c fill:#e8f5e9,stroke:#2e7d32
    classDef d fill:#f3e5f5,stroke:#6a1b9a
    class C2,C12 d
    class C3,C4 a
    class C5,C6 b
    class C7,C8,C9,C10,C11 c
```

**说明**：

- **scale 是什么**：一次 FP8 矩阵乘怎样算，scale 的三种来源（[第二章](#二fp8-线性层里的-scale)）。
- **看前几步 ① 算法**：历史怎样滚动，什么时候读、什么时候改（[第三章](#三用历史定-scaledelayed-scaling)）。
- **看前几步 ② 麻烦**：有记忆的算子要多操心什么（[第四章](#四有记忆带来的麻烦)）。
- **看这一步 ① 三种做法**：整个张量一个，每 128 个一个，每 32 个一个（[第五章](#五用这一步定-scale)）。
- **看这一步 ② 效果**：什么样的数据分块才有用（[第六章](#六块分多小才有用)）。
- **写 kernel**：三种做法各读几遍数（[第七章](#七自己写量化-kernel)）。
- **补上反向**：手算、CPU 实现、和前向共用的 kernel、注册；分块时要按列再存一份（[第八章](#八反向再做两次矩阵乘)）。
- **降到 4 位**：权重、梯度、算权重梯度的输入各多做一件事，精度和速度换来什么（[第九章](#九降到-4-位nvfp4-训练多做的三件事)）。
- **TE 与选择**：五种方案、硬件条件、判断表（[第十章](#十te-的实现与怎样选)）。
- **接入**：TE 的 `autocast`、Megatron-LM 的开关、用 `CustomRecipe` 换上自己的 kernel（[第十一章](#十一接进训练框架)）。
- **验收**：和优化器、KV cache 放在一起比，测反向和重计算（[第十二章](#十二有状态的算子怎样验收)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | FP8 线性层里的 scale | 一次 FP8 矩阵乘<br/>为什么要乘 scale<br/>三种来源 |
| 三 | 用历史定 scale | 手算四步<br/>突然变大的那一步<br/>写成代码<br/>一步里的时刻<br/>TE 里的状态 |
| 四 | 有记忆带来的麻烦 | checkpoint<br/>重计算<br/>多卡<br/>CUDA Graph 与编译<br/>推理为什么没有 |
| 五 | 用这一步定 scale | 整个张量一个<br/>每块一个<br/>MXFP8<br/>四种做法对照 |
| 六 | 块分多小才有用 | 每行大小不同<br/>一列特别大<br/>没有区别的情形<br/>梯度的格式 |
| 七 | 自己写量化 kernel | 读几遍<br/>三个 kernel |
| 八 | 反向 | 量化什么、乘什么<br/>手算<br/>CPU 最小实现<br/>FP8 矩阵乘 kernel<br/>注册、装进模块<br/>按行与按列两份布局 |
| 九 | 降到 4 位：NVFP4 | 三次矩阵乘各用什么输入<br/>权重的方块 scale<br/>梯度随机舍入<br/>随机 Hadamard 变换<br/>哪些层留在高精度<br/>值不值得换 |
| 十 | TE 的实现与怎样选 | 五种 recipe 的类<br/>硬件条件<br/>麻烦还在不在<br/>判断表 |
| 十一 | 接进训练框架 | `autocast`<br/>Megatron-LM<br/>checkpoint<br/>`CustomRecipe` |
| 十二 | 有状态的算子怎样验收 | 三类状态对照<br/>验收清单<br/>反向和重计算的测试 |
| 十三 | 本文小结 |  |
| 十四 | 自测 | 12 道题 |
| 十五 | 附录 | 源码里的细节 |

表：本文的章节安排

版本：Transformer Engine v2.22.0、Megatron-LM core_v0.21.0。

## 二、FP8 线性层里的 scale

### 1. 一次 FP8 矩阵乘

![一次 FP8 矩阵乘里两个 scale 的用法](/img/in-post/fp8-training-operators-quant-points.svg)

输入和权重各有自己的 scale。每个要转成 FP8 的地方叫一个**量化点**。一个线性层，前向有输入、权重、输出 3 个，反向有两个梯度，一共 5 个，第八章有图。

### 2. 为什么要乘 scale

![权重不乘 scale 与乘 scale 后转 FP8 的结果](/img/in-post/fp8-training-operators-why-scale.svg)

原因在 FP8 的格式。前向常用的是 E4M3，它能表示的数是这样分布的：

![E4M3 在几个区间里的取值与间距](/img/in-post/fp8-training-operators-spacing.svg)

中间很宽的一段（0.0156 到 448，差 2.9 万倍）里，误差都差不多。所以 scale 不用很准，**只要把数挪进这一段**。这一点后面反复用到。

FP8 格式的细节见[《现代 LLM 结构（10）：浮点格式、数值稳定性与混合精度》](/floating-point-formats-and-mixed-precision.html#七fp8-训练)。

### 3. scale 的三种来源

![定 scale 的三种办法各看哪些数](/img/in-post/fp8-training-operators-three-sources.svg)

「最大的绝对值」下文常写成 `amax`，源码里也这么叫。

## 三、用历史定 scale：delayed scaling

### 1. 手算四步

历史留 4 格，scale 用历史里最大的来算：

![delayed scaling 四步里历史与 scale 的变化](/img/in-post/fp8-training-operators-delayed-steps.svg)

第 1 步还没有历史，scale 是初值 1。第 4 步的最大值是 3.0，用的 scale 却是上一步定的 179.2：3.0 × 179.2 = 537.6，超过 448，截到 448，还原回来是 448 ÷ 179.2 = 2.5。

### 2. 突然变大的那一步

第 4 步的 −3 比历史上都大：

![尖峰出现的那一步三种 scale 还原出的值](/img/in-post/fp8-training-operators-spike.svg)

历史越长、越保守，越不容易截断。TE 默认留 1024 格、取最大。

### 3. 写成代码

用 PyTorch 自带的 `torch.float8_e4m3fn` 做真实的 FP8 舍入，矩阵乘仍用 float32。这样 CPU 上就能跑：

```python title="fake_fp8_linear.py：前向里读 scale、写最大值，一步结束时更新 scale"
def fake_quant(t, scale):
    """乘 scale、转成 E4M3、再转回来除掉 scale。torch 的转换不饱和，所以先截到 ±448。"""
    q = (t * scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.to(torch.float32) / scale

class _FakeFP8Base(nn.Module):
    """两个量化点：第 0 列是输入，第 1 列是权重。

    子类负责创建 self.scale（形状 [2]）和 self.amax_history（形状 [history_len, 2]）。
    """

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
        """每步前向结束后调用一次：由历史算出下一步的 scale，再滚动历史。"""
        # !ref q-amax +3
        if self.algo == "max":
            amax = self.amax_history.max(dim=0).values
        else:  # "most_recent"
            amax = self.amax_history[0].clone()
        ok = torch.isfinite(amax) & (amax > 0)
        # !ref q-scale
        self.scale.copy_(torch.where(ok, FP8_MAX / amax, self.scale))
        # !ref q-roll +1
        self.amax_history.copy_(torch.roll(self.amax_history, -1, 0))
        self.amax_history[0].zero_()
```

**说明**：

- [前向读 scale](#q-read)，用的是上一步定好的；
- [前向写最大值](#q-write)，写进历史第 0 格；
- 一步结束时[取历史最大](#q-amax)、[算新 scale](#q-scale)、[滚动历史](#q-roll)；
- 读、写和更新分在两个函数里，因为它们发生在不同的时刻。第四章讲重计算时要用到。

这个线性层只有前向。带反向的版本在第八章，转换这一步的 GPU kernel 在第七章。

### 4. 一步里什么时候读、什么时候改

![delayed scaling 在一个训练步里的读写时刻](/img/in-post/fp8-training-operators-timeline.svg)

TE 把这件事交给一个全局的管理器 `FP8GlobalStateManager`：

- 前向结束，指退出 `autocast` 的时候。包着前向的 `with te.autocast(...)` 一结束，就更新前向的 scale；
- 反向结束，由「前向时排第一的那一层」触发，因为反向时它最后一个跑完；
- 所有层的最大值先拼成一个张量，再跨卡取一次最大。所以通信次数和层数无关；
- 在 `torch.no_grad()` 下做验证，不会改动 scale。

### 5. TE 里的状态长什么样

![TE 一个线性层在 delayed scaling 下的状态](/img/in-post/fp8-training-operators-state-layout.svg)

这些张量放在模块的 `fp8_meta` 字典里。负责转换的对象叫**量化器**，每个量化点一个，它手里拿着自己那一个 scale 和历史第 0 格的那一个位置，转换时直接读、直接写。

## 四、有记忆带来的麻烦

历史和 scale 是这一步写、下一步读的，和优化器的 `m`、`v` 一样，叫**跨步状态**。它小得多，麻烦却更多，因为它是在**前向里**改的。

### 1. 要进 checkpoint

PyTorch 里存模块状态有两种办法：

| 办法 | 怎样做 | 适合 |
|---|---|---|
| buffer | 构造时 `register_buffer`，自动进 `state_dict` | 形状一开始就知道 |
| extra state | 实现 `get_extra_state` / `set_extra_state`，返回什么存什么 | 形状运行时才定，或者不是张量 |

表：模块状态进 `state_dict` 的两种办法

`fake_fp8_linear.py` 两种都写了。走 3 步，存、读，再走第 4 步：

```text title="fake_fp8_linear.py 第 3 段的输出（PyTorch 2.2.2，CPU）"
state_dict 的键： ['weight', '_extra_state']
只读权重时缺的键： ['_extra_state']
第 4 步用的 scale：a = [132.77114868164062, 105899.1796875]  c = [1.0, 1.0]
恢复了状态，第 4 步输出与不中断的差：0.000e+00
只恢复权重，第 4 步输出与不中断的差：1.329e-02
```

**丢了状态不报错**。scale 回到 1，权重本来在 0.002 左右，不放大就转 FP8，很多会掉进最粗的那一段。

TE 用的是 extra state，因为它的状态第一次前向时才建。它把几个张量打包成一串字节，存成一个 `uint8` 张量：

![delayed scaling 的状态打包成一个 uint8 张量再还原](/img/in-post/fp8-training-operators-extra-state.svg)

有两处容易踩：

- **没开 FP8 时存的是空的**，读回来直接跳过。从 bf16 的 checkpoint 接着训 FP8，第一步的 scale 就是 1；
- **有内容的默认不让读**。字节是用 pickle 打包的，读它可能执行任意代码。确认来源可信后，要设环境变量 `NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1`。

### 2. 重计算：第二遍前向要用第一遍的状态

[重计算](# "tip: 前向时不保存一段网络的中间激活，反向到这一段时把前向再跑一遍。用时间换显存。PyTorch 里是 torch.utils.checkpoint。")要把前向跑两遍，两遍必须一样（[《带反向的算子》](/operators-with-backward.html#八重计算不存用时再算)）。但两遍之间，scale 已经更新过了：

![重计算时换回与不换回 scale 的差别](/img/in-post/fp8-training-operators-recompute.svg)

第二遍算完，再把更新后的 scale 放回去。所以历史不会被同一步记两次。

**PyTorch 自带的 `checkpoint` 不知道要换，也不报错**。必须用 TE 的 `te.checkpoint`。Megatron-LM 打开 FP8 时会自动换成它。

### 3. 多卡：要不要取全局最大

![张量切在两张卡上时归约与不归约最大值](/img/in-post/fp8-training-operators-multi-card.svg)

TE 的开关是 `reduce_amax`，默认打开。

- 打开：每张卡的状态都一样，checkpoint 存一份就够；
- 关掉：每张卡各有一份，**每张卡都要存**；
- 输入要跨卡拼起来时（[序列并行](# "tip: Sequence Parallelism：在张量并行的基础上，把归一化等逐 token 的运算沿序列维切到各卡上；进线性层之前要拼回完整的输入。")），不许关，TE 会报错；
- 打开时，同一层在一个 `autocast` 里只能调用一次。跨卡取最大是最后才做的，调两次，后一次的最大值会盖掉前一次的。例如第一次的最大值是 4.0，第二次是 1.5，历史里只剩 1.5，下一步的 scale 是 448 ÷ 1.5 = 298.7，4.0 就会被截断。

### 4. CUDA Graph 与编译

- **CUDA Graph** 回放时不跑 Python。scale 本来就在 GPU 上、地址不变，录下来的 kernel 每次都能读到新值；跨卡取最大和更新放在回放之外做。
- **`torch.compile`**：TE v2.22.0 直接报错，`DelayedScaling is not supported under torch.compile. Please use other recipes instead.`

### 5. 推理为什么没有这些麻烦

推理的 scale 在加载时就定死了，没有东西每步在变：不用每步存，没有反向也就没有重计算，各卡读的是同一个文件。见[《低比特线性层》](/low-bit-linear-layer-operators.html)。

同样有这类麻烦的还有 BatchNorm 的滑动平均、量化感知训练里记录最大最小值的 observer，都是前向里改、下一步用。

## 五、用这一步定 scale

不看历史，只看这一步的数，状态就没有了。TE 有三种做法。

### 1. 整个张量一个：current scaling

先把整个张量读一遍求最大值，再读一遍做转换。前面 −3 的例子里，scale 是 448 ÷ 3 = 149.33，不会截断。

多读的那一遍就是它的代价。序列并行时，还要在前向中间跨卡取一次最大。

### 2. 每块一个：按块缩放

有的数比别的小很多时，整个张量一个 scale 就不够了：

![一行 8 个数共用一个 scale 与每块一个 scale](/img/in-post/fp8-training-operators-block.svg)

TE 的 `Float8BlockScaling` 有两种块：激活和梯度每行 128 个数一块，权重 128 × 128 一块。

**scale 为什么取 2 的幂**：乘 2 的幂只改浮点数的指数，数字部分不变，不会带来新的舍入误差。

### 3. 每 32 个一个：MXFP8

[MXFP8](# "tip: Microscaling FP8：每 32 个连续元素共用一个 scale 的 FP8 格式，scale 是 8 位、只能表示 2 的整数次幂的 E8M0。TE v2.22.0 要求 SM 在 10.0 以上、12.0 以下。") 的块更小。scale 多了，就得存得省一些。既然是 2 的幂，只存指数就行：

![MXFP8 每块的 scale 怎样变成一个字节](/img/in-post/fp8-training-operators-e8m0.svg)

这种只有 8 位指数的格式叫 E8M0。

TE 里还有一个 `NVFP4BlockScaling`，数据只有 4 位，每 16 个数一个 scale。它除了 scale 还要多做三件事，放在[第九章](#九降到-4-位nvfp4-训练多做的三件事)讲。

### 4. 四种做法对照

| TE 里的名字 | 看哪些数 | 块 | scale 存成 | 有记忆吗 | 默认格式 |
|---|---|---|---|---|---|
| `DelayedScaling` | 前几步 | 整个张量 | float32 | 有 | 前向 E4M3，反向 E5M2 |
| `Float8CurrentScaling` | 这一步 | 整个张量 | float32 | 没有 | 前向 E4M3，反向 E5M2 |
| `Float8BlockScaling` | 这一步 | 1 × 128、128 × 128 | float32，取 2 的幂 | 没有 | 都用 E4M3 |
| `MXFP8BlockScaling` | 这一步 | 1 × 32（默认） | E8M0，1 字节 | 没有 | 都用 E4M3 |

表：TE v2.22.0 的四种 FP8 recipe

TE 把一种方案叫一个 **recipe**。MXFP8 设 `enable_2d_quantization=True` 时，权重改用二维的块。反向为什么有的用 E5M2，下一章讲。

块分小了，scale 要多占多少地方？以 Llama 3 8B 的 `qkv_proj` 权重为例（6144 × 4096，FP8 下 24 MiB）：

| 块 | scale 个数 | 合计 | 占数据的 |
|---|---:|---:|---:|
| 整个张量 | 1 | 4 字节 | 0 |
| 128 × 128 | 1,536 | 6 KiB | 0.024% |
| 1 × 128，每个 4 字节 | 196,608 | 768 KiB | 3.1% |
| 1 × 32，每个 1 字节 | 786,432 | 768 KiB | 3.1% |

表：qkv_proj 权重在各种块下的 scale 开销

## 六、块分多小才有用

用真实的 E4M3 舍入，在 CPU 上做几组实验（`fp8_scaling_recipes.py`）。下面的误差都是「转成 FP8 再还原，和原来差多少」。

### 1. 每行大小不同：分块就有用

![每行一个量级时两种粒度的逐行误差](/img/in-post/fp8-training-operators-row-levels.svg)

这里每 128 个和每 32 个没有区别，因为一行之内的数大小差不多。

### 2. 有一列特别大：块越小越好

有些模型的激活，固定的几列比其余的大几千倍，每个 token 都是这样：

![一列异常值在三种粒度下拖累哪些列](/img/in-post/fp8-training-operators-outlier-cols.svg)

### 3. 大多数时候没有区别

数都在 2.9 万倍的范围里时，怎样分块结果都一样。同一组随机输入，里面混一个比别的大 10 倍的数，各种做法的输出误差：

| 做法 | 平时 | 突然变大的那一步 |
|---|---:|---:|
| 看历史 | 3.7% | 62% |
| 整个张量一个，scale 不取 2 的幂 | 3.8% | 3.1% |
| 整个张量一个，取 2 的幂 | 3.7% | 3.3% |
| 每 128 个一个 | 3.7% | 3.3% |
| 每 32 个一个 | 3.7% | 3.3% |

表：普通输入与突然变大的那一步，各做法的输出误差（PyTorch 2.2.2，CPU）

后三行一模一样。只有看历史的在那一步吃了亏。

**要按行比，不要只看一个总的误差**。总的误差被最大的那几个数主导，小的那几行全变成 0，它也几乎不动。除了每行的误差，还要统计有多少个数变成了 0。

### 4. 梯度用哪种格式

另一种 FP8 格式 [E5M2](# "tip: 5 位指数、2 位尾数的 FP8 格式，最大 57344。")，多一位指数、少一位尾数：范围大得多，但粗一倍。

| 做法 | 普通梯度的误差 | 每行小 10 倍的梯度，最差一行 |
|---|---:|---:|
| 整个张量一个，E5M2 | 5.4% | 5.9% |
| 整个张量一个，E4M3 | 2.6% | 全部变成 0 |
| 每 128 个一个，E4M3 | 2.7% | 2.8% |
| 每 32 个一个，E4M3 | 2.7% | 2.8% |

表：反向的梯度用两种格式的误差（PyTorch 2.2.2，CPU）

梯度里不同行差几个数量级很常见。一个 scale 管整个张量，只能靠 E5M2 的大范围兜住，代价是误差翻倍。每块一个 scale，就能放心用更准的 E4M3。

> [!NOTE] 这些实验没有算进去的误差
>
> 实验里的矩阵乘是 float32 的。真正的 FP8 矩阵乘在硬件里累加时也有误差。DeepSeek-V3 的技术报告（arXiv:2412.19437）第 3.3.2 节讲了他们怎样处理：每累加 128 个数，就把部分和转到 float32 里。每 128 个一块，正好和它对齐。

## 七、自己写量化 kernel

### 1. 三种办法各读几遍

![三种定 scale 的办法各启动几个 kernel、读几遍输入](/img/in-post/fp8-training-operators-read-passes.svg)

量化没有多少计算，时间都花在读写显存上。所以读一遍还是两遍，差别很大。

### 2. 看历史：转换时顺带记下最大值

```python title="triton_fp8_quant.py：用给定的 scale 转换，顺带记下最大值"
@triton.jit
def quant_kernel(X, Y, SCALE, AMAX, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    x = tl.load(X + i, mask=mask, other=0.0)
    s = tl.load(SCALE)
    # !ref tq-clamp
    y = tl.minimum(tl.maximum(x * s, -448.0), 448.0)         # 先截断，超出的变成 ±448
    # !ref tq-store
    tl.store(Y + i, y.to(tl.float8e4nv), mask=mask)
    # !ref tq-amax
    tl.atomic_max(AMAX, tl.max(tl.abs(x), axis=0))           # 顺带求 amax，留给下一步
```

**说明**：

- [先截断](#tq-clamp)：超过 448 的变成 448。不截断，转换后可能变成非数；
- [转成 FP8 写出](#tq-store)；
- [`atomic_max`](#tq-amax)：很多 program 同时往一个格子里写，只留最大的。取最大和先后无关，所以不会有加法那种「每次结果不一样」的问题。

TE 的 kernel 也是这样，写的那个格子就是历史第 0 格。

### 3. 看这一步：多一个求最大值的 kernel

```python title="triton_fp8_quant.py：只求最大值"
@triton.jit
def amax_kernel(X, AMAX, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, mask=i < n, other=0.0)
    tl.atomic_max(AMAX, tl.max(tl.abs(x), axis=0))
```

它跑完，算出 scale，再跑上面那个转换。

### 4. MXFP8：一个 program 管一块

```python title="triton_fp8_quant.py：每 32 个数求最大值、定 scale、转换"
@triton.jit
def mxfp8_kernel(X, Y, E, stride_x, stride_y, stride_e):
    row, blk = tl.program_id(0), tl.program_id(1)            # 一个 program 管一行里的一块
    col = blk * 32 + tl.arange(0, 32)
    # !ref tm-load
    x = tl.load(X + row * stride_x + col)
    ratio = tl.max(tl.abs(x), axis=0) * (1.0 / 448.0)
    # !ref tm-exp +2
    bits = ratio.to(tl.int32, bitcast=True)
    e = bits >> 23                                           # float32 的指数位，偏置也是 127
    e = tl.where((bits & 0x7FFFFF) != 0, e + 1, e)           # 有尾数就向上取一档
    # !ref tm-inv
    inv = ((254 - e) << 23).to(tl.float32, bitcast=True)     # 2 的 -(e-127) 次方
    y = tl.minimum(tl.maximum(x * inv, -448.0), 448.0)
    tl.store(Y + row * stride_y + col, y.to(tl.float8e4nv))
    # !ref tm-store
    tl.store(E + row * stride_e + blk, e.to(tl.uint8))
```

**说明**：

- [32 个数读进寄存器](#tm-load)，求最大值和转换都在寄存器里做，不用再读；
- [向上取到 2 的幂](#tm-exp)不用算对数：float32 的指数位本来就存着它，尾数不是 0 就加 1；
- [倒数](#tm-inv)同样直接拼出指数位；
- [存下指数这一个字节](#tm-store)。

以最大值是 3 的一块为例：

1. 3 ÷ 448 = 0.0067，写成 1.714 × 2⁻⁸，float32 的指数位是 −8 + 127 = 119；
2. 尾数不是 0，向上取一档，变成 120，存进 scale 的那一个字节；
3. 倒数的指数位是 254 − 120 = 134，134 − 127 = 7，所以乘的是 2⁷ = 128；
4. 3 × 128 = 384，没有超过 448。

TE 的 `float_to_e8m0` 用的也是这个办法。用解释器运行的输出：

```text title="triton_fp8_quant.py 的输出（Triton 3.9.0 解释器，PyTorch 2.16.0 CPU）"
== 1. delayed：用上一步的 scale，顺带记下 amax ==
  FP8 的值 [88.0, 352.0, -448.0]  记下的 amax 3.0
== 2. current：先求 amax，再转换 ==
  scale 149.33  FP8 的值 [72.0, 288.0, -448.0]
  1000 个随机数和参考实现比：不同 25 个，其中解释器丢进位 25 个，其余 0 个
== 3. MXFP8：每 32 个一块 ==
  E8M0 字节不同的个数 0
  8 × 256 个数和参考实现比：不同 38 个，其中解释器丢进位 38 个，其余 0 个
  每行第 0 块的 E8M0 字节 [120, 117, 113, 110, 107, 103, 100, 97]
```

> [!NOTE] 输出里那几十个不同的数
>
> 是解释器造成的，不是 kernel 的错。它把 float32 转成 FP8 时，像 1.95 进位到 2 这种情形，进位可能丢掉。脚本把这类单独数出来，其余的和参考实现一个不差。真正在 GPU 上，转换由硬件指令做，不走这段代码；本文没有在 GPU 上跑过。

## 八、反向：再做两次矩阵乘

### 1. 反向要量化什么、乘什么

第七章只管「转成 FP8」。一个能训练的线性层，还要把 FP8 矩阵乘和反向补上：

![一个 FP8 线性层前向和反向的五个量化点与三次矩阵乘](/img/in-post/fp8-training-operators-backward-points.svg)

前向一次矩阵乘，反向两次。**反向只需要新量化一样东西：梯度 g**。x 和 w 前向时已经转成 FP8，存下来直接用，不留 float32 的那份。

### 2. 手算反向

x 还是 [0.5, 1.9, −3]。权重加到两行，第一行仍是 [0.2, −0.1, 0.4]，所以两个 scale 不变，还是 149.33 和 1120。上游传来的梯度 g 是 [0.5, −0.2]，用 E5M2，它最大能表示 57344，scale 就是 57344 ÷ 0.5 = 114688：

![一个 1 × 3 输入、2 × 3 权重的 FP8 反向手算](/img/in-post/fp8-training-operators-backward-numbers.svg)

以 dx 的第一个数为例：57344 × 224 − 24576 × 112 = 10092544，除以 114688 × 1120，得 0.0786。

### 3. 在 CPU 上写成最小实现

转换用真实的 FP8 舍入，矩阵乘用 float32 代替：

```python title="fp8_linear_backward.py：带反向的 FP8 线性层"
class FP8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, sx, sw):
        qx, qw = to_fp8(x, sx, E4M3), to_fp8(w, sw, E4M3)
        # !ref fb-save
        ctx.save_for_backward(qx, qw, sx, sw)
        return matmul(qx, qw.t(), sx * sw)

    @staticmethod
    def backward(ctx, g):
        qx, qw, sx, sw = ctx.saved_tensors
        # !ref fb-g +1
        sg = amax_scale(g, E5M2)
        qg = to_fp8(g, sg, E5M2)
        # !ref fb-two +1
        dx = matmul(qg, qw, sg * sw)
        dw = matmul(qg.t(), qx, sg * sx)
        # !ref fb-none
        return dx, dw, None, None
```

- [存的是 FP8 的 x、w 和各自的 scale](#fb-save)。scale 必须一起存：delayed 的 scale 到反向时已经更新过了；
- [反向先量化 g](#fb-g)，[再做两次矩阵乘](#fb-two)，各除掉自己那两个 scale 之积；
- [scale 不求梯度](#fb-none)，返回 `None`。

```text title="fp8_linear_backward.py 第 1、2 段的输出（PyTorch 2.2.2，CPU）"
== 1. 手算例子 ==
scale：x 149.33  w 1120  g 114688
FP8 的 x [[72.0, 288.0, -448.0]]  w [[224.0, -112.0, 448.0], [112.0, 384.0, -224.0]]
FP8 的 g [[57344.0, -24576.0]]
y  [[-1.2964, 1.3094]]  float32 算 [[-1.29, 1.315]]
dx [[0.0786, -0.1235, 0.2429]]  float32 算 [[0.08, -0.12, 0.24]]
dw [[0.2411, 0.9643, -1.5], [-0.1033, -0.4133, 0.6429]]  float32 算 [[0.25, 0.95, -1.5], [-0.1, -0.38, 0.6]]
== 2. 随机输入：和 float32 的梯度比 ==
相对误差：y 3.7%  dx 6.0%  dw 5.9%
为反向存的字节：FP8 20480，float32 81920
```

**反向公式里没有「转成 FP8」这一步的导数**。舍入是一级一级的台阶，导数处处是 0，照实求导，梯度就全没了。通行的做法是当它不存在，只对矩阵乘求导，这叫**直通估计**（straight-through estimator）。

### 4. 三次矩阵乘共用一个 Triton kernel

三次矩阵乘的算法一样，只是谁按行读、谁按列读不同。把步长当参数传进去，一个 kernel 就够：

```python title="triton_fp8_linear.py：FP8 矩阵乘"
@triton.jit
def matmul_kernel(A, B, C, INV, M, N, K, a_i, a_k, b_k, b_j,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """C[i, j] = INV * sum_k A[i, k] * B[k, j]，A、B 是 FP8，各维的步长由调用方给。"""
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    # !ref mm-acc
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        # !ref mm-load +3
        a = tl.load(A + i[:, None] * a_i + k[None, :] * a_k,
                    mask=(i[:, None] < M) & (k[None, :] < K), other=0.0)
        b = tl.load(B + k[:, None] * b_k + j[None, :] * b_j,
                    mask=(k[:, None] < K) & (j[None, :] < N), other=0.0)
        # !ref mm-dot
        acc = tl.dot(a, b, acc)
    # !ref mm-inv
    out = acc * tl.load(INV)
    tl.store(C + i[:, None] * N + j[None, :], out, mask=(i[:, None] < M) & (j[None, :] < N))
```

- [读进来的就是 FP8](#mm-load)，不用先转成 float32；
- [`tl.dot`](#mm-dot) 的两个输入都是 FP8 时，E4M3 和 E5M2 可以混用，反向的 g 是 E5M2、w 是 E4M3，正好用得上；
- [累加在 float32 里做](#mm-acc)，[全部加完才除一次 scale](#mm-inv)。

这里能「最后只除一次」，是因为整个张量只有一个 scale。前向和反向就是这样拼起来的：

```python title="triton_fp8_linear.py：前向和反向"
def forward_impl(x, w):
    qx, ix = quantize(x, E4M3)
    qw, iw = quantize(w, E4M3)
    return matmul(qx, qw.t(), ix * iw), qx, qw, ix, iw


def backward_impl(g, qx, qw, ix, iw):
    qg, ig = quantize(g, E5M2)
    return matmul(qg, qw, ig * iw), matmul(qg.t(), qx, ig * ix)
```

`quantize` 就是第七章第 3 节的两遍：先求最大值，再转换。`ix`、`iw` 是 scale 的倒数。`.t()` 只交换步长，不搬数据。

这个 kernel 只为讲清算法。真实训练里这三次矩阵乘一般交给 cuBLASLt：PyTorch 的 `torch._scaled_mm`、TE 都是这样。自己写 kernel 通常只写量化那一步。

### 5. 注册成算子，装进模块

前向把反向要用的四样一起返回，反向单独是一个算子：

```python title="triton_fp8_linear.py：注册反向（没有运行，要 PyTorch 2.4 及以上）"
def setup(ctx, inputs, output):
    # !ref rg-save
    ctx.save_for_backward(*output[1:])
    ctx.set_materialize_grads(False)

def backward(ctx, g, *unused):
    # !ref rg-bwd
    return bwd(g, *ctx.saved_tensors)

fwd.register_autograd(backward, setup_context=setup)
```

```python title="triton_fp8_linear.py：换进模块（没有运行）"
class TritonFP8Linear(torch.nn.Linear):
    """只换前向；参数名和 nn.Linear 一样，checkpoint 可以直接互换。"""

    def forward(self, x):
        # !ref rg-call
        y = FP8_LINEAR(x.reshape(-1, x.shape[-1]).float(), self.weight.float())[0]
        y = y.reshape(*x.shape[:-1], -1).to(x.dtype)
        return y if self.bias is None else y + self.bias.to(x.dtype)
```

- [第一个输出是 y](#rg-call)，后四个是 FP8 的 x、w 和 scale 的倒数，[存给反向](#rg-save)；
- [反向也是一个注册过的算子](#rg-bwd)，这样 `torch.compile` 才看得到它；
- 用的是 current scaling，没有跨步状态，所以模块里不用加 buffer。换成 delayed，就要像第三章的 `fake_fp8_linear.py` 那样，存 scale 和历史。

注册的每一步见[《带反向的算子》](/operators-with-backward.html#4-接成一个算子)。

### 6. 分块之后，反向要按列读

上面反向直接用了前向存下的 FP8 数据，因为整个张量一个 scale，怎样读都一样。分块就不行了。

线性层的前向沿一行求和，反向算梯度时要沿一列求和。FP8 矩阵乘是先把一段乘积直接加起来，再除一次 scale。所以**一起相加的数必须用同一个 scale**，块要沿着求和的方向切。方向变了，块就变了：

![按行分块、按列分块与方块包含的数](/img/in-post/fp8-training-operators-two-layouts.svg)

### 7. 各种做法怎样得到第二份

| 做法 | 按列的那一份 | 要不要重新量化 |
|---|---|---|
| 整个张量一个 | 把 FP8 数据转置；新一点的 GPU（SM 10.x）连转置也不用 | 不要 |
| 128 × 128（权重） | 数据和 scale 一起转置 | 不要 |
| 1 × 128（激活、梯度） | 从原来的高精度数据再量化一次 | 要 |
| 1 × 32（MXFP8，默认） | 同上 | 要 |

表：按列读的那一份怎样得到（TE v2.22.0）

重新量化要从高精度数据来，不能从已经是 FP8 的那份来，不然舍入两次，误差更大。TE 在一个 kernel 里把两份一起写出来。MXFP8 的两份是这样：

![MXFP8 按行、按列各存一份数据和 scale](/img/in-post/fp8-training-operators-mxfp8-two-copies.svg)

SM 是 GPU 的计算能力版本号：H100 是 9.0，数据中心的 Blackwell 是 10.0 和 10.3，Rubin 是 10.7。

## 九、降到 4 位：NVFP4 训练多做的三件事

[NVFP4](# "tip: NVIDIA 给 Blackwell 定的 4 位浮点格式。数据是 E2M1：1 位符号、2 位指数、1 位尾数，最大 6。每 16 个数一个 E4M3 的 scale，整个张量再有一个 float32 的 scale。") 一个数只有 4 位，能表示的绝对值一共 8 个：0、0.5、1、1.5、2、3、4、6。每 16 个数一个 scale，整个张量还有一个总的 scale。两级 scale 怎样手算，见[《量化 GEMM》](/quantized-gemm-w4a16-fp8-and-nvfp4.html#七nvfp4scale-交给硬件乘)。

它和 MXFP8 一样，scale 取自这一步，没有跨步状态。但格子太稀，照搬 MXFP8 的做法训不稳。论文 [Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149)（arXiv:2509.25149）的附录 E.1 里，什么都不加的 NVFP4 训练早期就发散。TE 的 `NVFP4BlockScaling` 因此默认多做三件事：权重按方块定 scale，梯度随机舍入，算权重梯度前先做随机 Hadamard 变换。

**说明**：本章的 scale 按 NVFP4 的习惯写，是「存下的 4 位数乘上它，还原成原来的数」，所以 scale = 最大值 ÷ 6。前面几章的 scale 是转换前乘上去的，正好是它的倒数。

### 1. 一次 NVFP4 线性层

还是三次矩阵乘，只是每次的输入准备得不一样：

![NVFP4 线性层的三次矩阵乘各用什么输入](/img/in-post/low-precision-training-operators-nvfp4-matmuls.svg)

- **块沿着求和的方向切**，和第八章第 6 节的道理一样。算权重梯度时沿 token 求和，所以一块是同一列里相邻的 16 个 token；
- 三件事各管一处：方块 scale 只用在 w，随机舍入只用在 g，Hadamard 变换只用在算 dw 的那两个输入；
- 矩阵乘的结果是 BF16。优化器更新的那份权重仍是高精度的，每步从它重新量化出 4 位的一份。

### 2. 权重：16 × 16 一个 scale

前向按行分块，反向按列分块，同一个权重就有了两份不同的 4 位数。下面用 4 × 4 的小矩阵代替 16 × 16，scale 都是块内最大值 ÷ 6：

![4 × 4 权重按行、按列、整块定 scale 各得到什么](/img/in-post/low-precision-training-operators-nvfp4-weights.svg)

前向算的是 y = x · w₁ᵀ，反向却拿 w₂ 去算 dx，求的是另一个函数的导数。FP8 的格子密，两份差得很少；4 位时差别就大了，第二行第一个数，一边是 0.017，一边是 0。

方块里只有一个 scale，行和列读到的是同一份，差别就没有了。代价是一个 scale 要管 256 个数，离最大值太远的会变成 0，图里的 0.02 就是。

激活也有两份，为什么不用方块？论文的解释是，训练对激活的两份不一致没有对权重那么敏感，而激活分细一点更准。

### 3. 梯度：随机舍入

前面的舍入都是取最近的一格。一个数离 0 更近，就每次都变成 0，累加多少次都是 0。**随机舍入**按距离掷骰子：0.2 在 0 和 0.5 之间走了 40%，就有 40% 的机会变成 0.5。单次更不准，平均起来却是对的：

![就近舍入与随机舍入累加后的差别](/img/in-post/low-precision-training-operators-nvfp4-rounding.svg)

梯度要跨很多个 token、很多步累加，正好用得上。放进一个完整的线性层（256 个 token，256 → 128），同一批梯度量化 64 次再平均：

| g 的舍入 | dw 的误差：一次 | dw 的误差：平均 64 次 | dx 的误差：一次 | dx 的误差：平均 64 次 |
|---|---:|---:|---:|---:|
| 就近 | 14.7% | 14.7% | 14.6% | 14.6% |
| 随机 | 18.2% | 11.2% | 17.7% | 11.2% |

表：梯度用两种舍入时，一次和平均 64 次的误差（PyTorch 2.2.2，CPU）

就近舍入的误差怎样平均都不变。随机舍入剩下的 11.2%，来自 x 和 w 自己的量化误差，它们仍是就近舍入。

x 和 w 为什么不也用随机舍入？论文附录 E.3 在 1.2B 的模型上试过，用在激活或权重上会发散。它推测的原因是，随机舍入单次的误差比就近的大。

### 4. 算权重梯度之前：随机 Hadamard 变换

一块里只要有一个特别大的数，scale 就被它撑大，其余的全变成 0。算权重梯度时，一块是同一个通道的 16 个 token，而有些 token（例如开头的那个）在某些通道上的激活就是特别大。

**做法**是先把这 16 个数混匀，再量化。右乘一个 16 × 16 的矩阵 H，它的元素只有 +1/4 和 −1/4：

$$
H = \frac{1}{\sqrt{16}}\, S\, H_{16}, \qquad H H^{\mathsf T} = I
$$

$$H_{16}$$ 是 [Hadamard 矩阵](# "tip: 元素只有 +1 和 −1、各行两两正交的方阵。乘它不用乘法，只有加减。")，$$S$$ 是对角线上随机取 ±1 的矩阵，用来打乱符号，免得数据正好和 Hadamard 矩阵的某一行合拍。

**为什么不用变换回来**：g 和 x 都乘了 H，矩阵乘时自己就抵消了。两边都是沿 token 方向乘的，写成转置的形式：

$$
(g^{\mathsf T} H)(x^{\mathsf T} H)^{\mathsf T} = g^{\mathsf T} H H^{\mathsf T} x = g^{\mathsf T} x
$$

代入一组数看：

![一个通道 16 个 token 直接量化与先做 Hadamard 变换再量化](/img/in-post/low-precision-training-operators-nvfp4-hadamard.svg)

直接量化，15 个 token 对这个通道的权重梯度一点贡献都没有；只要第 0 个每步都这么大，就每步都丢。先变换，每个数都留下了一些。上面那个线性层的实验里，有大数的通道中，变成 0 的激活从 53% 降到 1%。

**总误差并没有变小**。图里的误差平方和，直接量化是 6.56，先变换是 8.96：最大的那个数从完全准确变成差了一点，其余的从全丢变成粗略保留。所以这一步有没有用，只能看训练曲线。论文附录 E.4.1 的结果是：用在算权重梯度上，验证 loss 变好；用在前向或算输入梯度上，反而变差。论文的推测也是变换会带来额外的量化误差。

TE 的实现还有三点要知道：

- **符号不是每步随机取的**。`get_wgrad_sign_vector` 写死了一组 16 个 ±1，所有层、所有步共用。g 和 x 必须用同一个 H，不然抵消不掉；
- 变换只接受 BF16 的输入，别的类型直接报错；
- 变换后的最大值和原来的不同，所以按行、按列两份各有自己的总 scale。

### 5. 哪些层留在高精度

三件事都做了，也不是每一层都换成 4 位。NVIDIA 用 NVFP4 预训练的 Nemotron 3 Super（1200 亿参数的 MoE，25 万亿 token），在[技术报告](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf)表 3 里这样分：

| 层 | 精度 | 报告给的理由 |
|---|---|---|
| 其余的线性层 | NVFP4 | |
| 网络最后 15% 的层 | BF16 | 大规模训练时更稳 |
| attention 的 QKV 和输出投影 | BF16 | 层数少，保住精度 |
| MoE 的 latent 投影 | BF16 | 对一步的时间几乎没有影响 |
| MTP 层 | BF16 | 保住多 token 预测的能力 |
| Mamba 的输出投影 | MXFP8 | 小规模试验时，用 NVFP4 有大量的数变成 0 |
| embedding | BF16 | |

表：Nemotron 3 Super 预训练时各层的精度

留在高精度的主要是**末尾**的层。论文的 12B 模型留的是前 2 块和后 8 块，占线性层的 16%。

softmax、归一化、attention 里 Q 和 K、权重和 V 的两次矩阵乘也不用 4 位：TE 的 `NVFP4BlockScaling` 默认不量化 attention。

### 6. 值不值得换

**精度**，和 FP8 比。论文的 12B 模型，两边各训练 10 万亿 token：

| 测试 | FP8 | NVFP4 |
|---|---:|---:|
| MMLU | 77.36 | 76.57 |
| MMLU-Pro | 62.62 | 62.58 |
| GSM8K | 89.08 | 92.27 |
| MATH | 83.32 | 81.48 |
| HumanEval+ | 59.93 | 57.43 |
| MBPP+ | 59.11 | 55.91 |

表：12B 模型用 FP8 与 NVFP4 预训练后的准确率（%，arXiv:2509.25149 表 2，节选）

互有高低，代码的两项都低一些，论文怀疑是评测的波动。

更大的模型没有从头训两遍来比。Nemotron 3 Ultra（5500 亿参数）的[报告](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf)第 2.2 节，从训练中途的三个 checkpoint 各切到 BF16，再训 740 亿 token，和继续用 NVFP4 的比：训练 loss 平均相差不到 0.4%。

**速度**，不一定更快：

- 理论上，4 位的 Tensor Core 算力是 FP8 的 2 倍（GB200）或 3 倍（GB300）；
- 实际上，[Megatron-Bridge 的 issue #6352](https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues/6352) 报告，Nemotron 3 Ultra 在 256 张卡上预训练，NVFP4 每张卡的有效算力比 MXFP8 还低：GB300 上低 2.0%（1348 对 1376 TFLOPs），GB200 上低 8.3%（888 对 968）。这是单个报告，没有给出原因，仓库归档时也没有答复。

矩阵乘快了，量化却更贵：要先求一遍最大值，梯度要产生随机数，两个张量要做变换；还有一部分层根本不走 4 位。所以换之前，先用自己的模型在目标 GPU 上各跑几百步，比一步的时间；有收益，再比 loss。

**loss 差得多怎么办**：论文附录 D 的做法是，学习率开始下降之前切到 BF16，只占全程约 18%，loss 就追上了 FP8。不过 Nemotron 3 Super 试过类似的切法（切到 MXFP8），loss 变好，下游任务的准确率没有变化，最后全程都用了 NVFP4。

## 十、TE 的实现与怎样选

### 1. 换 recipe，换哪些类

| recipe | 状态 | 量化器 | 转出来的张量 |
|---|---|---|---|
| `DelayedScaling` | `scale`、`amax_history` | `Float8Quantizer` | `Float8Tensor` |
| `Float8CurrentScaling` | 空 | `Float8CurrentScalingQuantizer` | `Float8Tensor` |
| `Float8BlockScaling` | 空 | `Float8BlockQuantizer` | `Float8BlockwiseQTensor` |
| `MXFP8BlockScaling` | 空 | `MXFP8Quantizer` | `MXFP8Tensor` |
| `NVFP4BlockScaling` | 空 | `NVFP4Quantizer` | `NVFP4Tensor` |

表：五种 recipe 在 TE 里的类（v2.22.0）

后四种，scale 跟着转出来的张量走，张量用完，scale 也就没了。current 在源码里分四步，和第七章第 3 节的顺序一样：求最大值、需要时跨卡取最大、算 scale、转换。

```cpp title="transformer_engine/pytorch/csrc/quantizer.cpp：Float8CurrentScalingQuantizer::quantize_impl（v2.22.0，节选）"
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

### 2. 哪种 GPU 能用哪种

| recipe | 条件 |
|---|---|
| delayed、current | SM ≥ 9.0；SM 8.9 另要 CUDA ≥ 12.1、cuBLASLt ≥ 12.1.3 |
| 按块 | SM ≥ 9.0，且 CUDA ≥ 12.9 |
| MXFP8 | SM ≥ 10.0 且 < 12.0 |
| NVFP4 | SM ≥ 10.0；文档只写了 SM 10.0 和 10.3 支持训练 |

表：各 recipe 的硬件条件（TE v2.22.0 源码里的检查）

**说明**：

- 条件不满足，进入 `autocast` 时直接报错；
- 不传 recipe 时，能用 MXFP8 的默认 MXFP8，SM ≥ 12.0 默认 current，其余默认 delayed。NVFP4 从不作默认，要自己传。

> [!NOTE] 按块缩放在 SM 10.0 以上是用 MXFP8 模拟的
>
> 一个 1 × 128 的 scale 复制成 4 个 1 × 32 的。MXFP8 的 scale 只有指数，所以这时关掉「取 2 的幂」会直接报错。

### 3. 有记忆带来的麻烦，换一种 recipe 还在不在

| 事情 | delayed | current | 按块、MXFP8 | NVFP4 |
|---|---|---|---|---|
| 重计算要换回旧 scale | 要 | 不要 | 不要 | 不要 |
| 跨卡取最大 | 每步前向、反向各一次 | 只有要跨卡拼的张量 | 不要 | 只有要跨卡拼的张量 |
| checkpoint 里有状态 | 有 | 空的 | 空的 | 空的 |
| 能用 `torch.compile` | 不能 | 能 | 能 | 源码没有拦，文档没写 |
| 突然变大的那一步 | 截断 | 不截断 | 不截断 | 不截断 |
| 量化时读几遍 | 1 | 2 | 1 | 2 |
| 反向要重新量化一份 | 不要 | 不要 | 1 × 128、1 × 32 要 | 激活要，权重不要 |

表：有记忆的麻烦在五种 recipe 下还在不在（TE v2.22.0）

重计算不用管了，是因为同样的输入算两遍，得到的 scale 一定相同。NVFP4 虽然有随机舍入，但只用在梯度上，重跑的前向里没有随机数。

### 4. 什么时候选哪种

| 情形 | 选 | 原因 |
|---|---|---|
| 数据中心的 Blackwell、Rubin（SM 10.x） | MXFP8 | 硬件支持，TE 的默认；块最小，又没有记忆 |
| SM 10.0、10.3，MXFP8 已经训稳，还想更快 | 试 NVFP4 | 不一定更快，先比一步的时间，再比 loss（第九章第 6 节） |
| SM ≥ 12.0 | current | MXFP8 目前用不了 |
| H100（SM 9.0），数据大小差很多，CUDA ≥ 12.9 | 按块 | 第六章：小的那几行不会变成 0 |
| H100，CUDA 低于 12.9 | current 或 delayed | 按块用不了 |
| 会突然出现很大的数 | 不选 delayed | 那一步会截断 |
| 要用 `torch.compile` | 不选 delayed | 直接报错 |
| 要 FP8 的 attention | 不选按块 | TE 不支持这个组合 |
| 量化的读写是瓶颈，又能接受第四章的麻烦 | delayed | 只读一遍，也不用第二份布局 |

表：低精度训练 recipe 的选择（TE v2.22.0）

表里没有「哪种收敛更好」。从源码和文档里核实不了，要在自己的模型上比。

## 十一、接进训练框架

### 1. TE：换传给 `autocast` 的对象

```python title="docs/features/low_precision_training/mxfp8/pytorch_mxfp8_example.py（TE v2.22.0，节选）"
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

模块不用改。反向要写在 `autocast` 外面，它会沿用前向时的设置。

换成 NVFP4，只把 `recipe` 换成 `NVFP4BlockScaling()`。三件事各有一个关掉的参数：`disable_2d_quantization`、`disable_stochastic_rounding`、`disable_rht`，查问题时逐个关。线性层输入的最后一维，和其余各维的乘积，都要是 32 的倍数。

### 2. Megatron-LM：开关

- `--fp8-format`：`e4m3` 或 `hybrid`（前向 E4M3，反向 E5M2）。不设就不用 FP8；
- `--fp8-recipe`：`delayed`（默认）、`tensorwise`（就是 current）、`blockwise`、`mxfp8`、`custom`（量化器由自己写的函数给，见本章第 4 节）。

**容易踩的一处**：四种 recipe 用的格式都取自 `--fp8-format`，TE 自己的默认不起作用。按块和 MXFP8 要写 `--fp8-format e4m3`；写成 `hybrid`，梯度就成了更粗的 E5M2，第六章第 4 节的好处没有了。

还有几条只针对 delayed：

- 头尾几层想留在 bf16，不行，会报错；
- 对 `layernorm`、`moe_act`、`shortcut_pre_mlp_layernorm` 单独做重计算，不行，会报错；
- 历史长度默认是 1、取最近一步，和 TE 的 1024、取最大不同。用 `--fp8-amax-history-len 1024 --fp8-amax-compute-algo max` 改回来。

**NVFP4 用另一组开关**，和 `--fp8-format` 不能同时设：

- `--fp4-format e2m1` 打开，`--fp4-recipe` 默认就是 `nvfp4`；
- `--first-last-layers-bf16` 加 `--num-layers-at-start-in-bf16`、`--num-layers-at-end-in-bf16`，把首尾几层留在 BF16。两个层数默认都是 1，照第九章第 5 节的比例，末尾要多留；
- `--fp8-output-proj`：输出层单独走 MXFP8。

### 3. checkpoint 里存什么

- 没有记忆的四种，`_extra_state` 这个键还在，值是空的；
- **从 delayed 的 checkpoint 改用别的 recipe 接着训**：读的时候一样会被拦下，要设第四章第 1 节那个环境变量。读进来的旧 scale 用不上。

### 4. 把自己的量化 kernel 接进 TE：`CustomRecipe`

不想重写线性层，只想换掉量化那一步，可以用 TE 的 `CustomRecipe`。它收一个函数，TE 要建量化器时就来问它：这个量化点用哪个量化器？

```python title="te_custom_recipe.py：第七章的 kernel 包成 TE 的量化器（没有运行）"
import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import CustomRecipe
from transformer_engine.pytorch.custom_recipes.reference_current_scaling import CurrentScalingQuantizerRef
from triton_fp8_linear import quantize


# !ref cr-class
class TritonQuantizer(CurrentScalingQuantizerRef):
    calls = 0

    def _quantize(self, tensor):
        assert not self.with_amax_reduction, "跨卡取最大还没写"
        TritonQuantizer.calls += 1
        q, scale_inv = quantize(tensor.float(), self.dtype)
        # !ref cr-col
        q_t = q.t().contiguous() if self.columnwise_usage else None
        return (q if self.rowwise_usage else None, scale_inv if self.rowwise_usage else None,
                q_t, scale_inv if self.columnwise_usage else None)


def triton_factory(role):
    # !ref cr-role
    backward = role is not None and role.tensor_type == "grad_output"
    return TritonQuantizer(dtype=torch.float8_e5m2 if backward else torch.float8_e4m3fn)


layer = te.Linear(4096, 4096, bias=False, params_dtype=torch.bfloat16, device="cuda")
x = torch.randn(64, 4096, dtype=torch.bfloat16, device="cuda")
with te.autocast(enabled=True, recipe=CustomRecipe(qfactory=triton_factory)):
    y = layer(x)
```

- [继承 TE 自带的参考实现](#cr-class)，只重写量化这一步。矩阵乘沿用它的，里面调的是 `torch._scaled_mm`；
- [`role.tensor_type`](#cr-role) 说明在问哪个量化点：`input`、`weight`、`grad_output` 等。梯度给 E5M2，其余给 E4M3；
- [`columnwise_usage`](#cr-col) 为真时，要连按列的那一份一起返回。整个张量一个 scale，转置就行；
- 不想量化的点，返回 `IdentityQuantizer()`。返回 `None` 会报错。

`CustomRecipe` 标着实验性，接口可能改。用了没有，看 `calls` 是不是在涨：一层走一次前向和反向，至少涨 3。

Megatron-LM 里写 `--fp8-recipe custom --fp8-quantizer-factory te_custom_recipe.triton_factory`，后一项是「模块.函数」的路径。`--fp8-format` 仍然要设，不然 FP8 根本不开。

## 十二、有状态的算子怎样验收

### 1. 三类跨步状态

| 问题 | 优化器的 `m`、`v`、步数 | delayed scaling 的 scale 和历史 | 推理的 KV cache |
|---|---|---|---|
| 多大 | 参数的两倍，Llama 3 8B 是 64.2 GB | 每层约 20 KiB | 随请求数和长度涨 |
| 谁改、什么时候 | 优化器，反向之后 | 量化 kernel，前向和反向里 | attention，每个 token 一次 |
| 进 checkpoint 吗 | 进 | 进 | 不进 |
| 丢了会怎样 | 不报错，更新量不对 | 不报错，头一步精度变差 | 重新算一遍 |
| 重计算 | 无关 | 要换回旧的 | 无关 |
| 多卡 | 跟着参数切 | 取全局最大 | 各卡存各自的头 |

表：两类训练状态与 KV cache 的对照

**训练的两类状态丢了都不报错**，因为它们都有一个能用的初值。所以验收一定要做「存、读、再走一步」。写一个有状态的新算子，把这张表的每一行答一遍，就是它的设计文档。优化器见[《融合优化器》](/fused-optimizer-operators.html#九优化器的状态)。

### 2. 验收清单

| 查什么 | 有记忆的（delayed） | 没有记忆的（其余四种） |
|---|---|---|
| 数值 | 用同一个 scale，和参考实现比 | 和参考实现逐个比，应当完全相同<br/>NVFP4 的梯度先关掉随机舍入再比；打开后多量化几次，平均值应当靠近原值 |
| 边界 | 最大值是 0 或 inf 时，scale 不变 | 整块是 0；长度不是块的整数倍 |
| 状态 | 手算几步，比 scale 和历史每一格 | 不用 |
| checkpoint | 存、读、再走一步，和不中断的一致 | 只读权重，结果也应一致 |
| 反向 | 和 float32 的梯度比，和参考实现比 | 同左；分块的还要查按列那一份 |
| 重计算 | 开、关各跑一次，比梯度 | 前向跑两遍，应当完全相同 |
| 多卡 | 各卡的 scale 相等 | current 查要跨卡拼的张量 |
| 真的用上了 | 看 scale 离开了初值 1 | 看转出来的张量是什么类 |

表：低精度训练算子的验收清单

TE 自己的测试：`tests/pytorch/test_recipe.py`，以及和参考实现逐位比的 `test_float8_current_scaling_exact.py`、`test_float8_blockwise_scaling_exact.py`。

### 3. 反向和重计算怎样测

**反向不能用 `gradcheck`**。它把输入挪一点点，看输出变多少。FP8 的输出是一级一级的，挪一点点要么不变，要么跳一格，和直通估计的梯度对不上。改成比两样：

- 和 float32 算的梯度比，误差应当和格式的精度相称。第八章第 3 节用 E5M2，是 6% 左右；
- 和参考实现比。把同样的 FP8 数据交给 kernel 和参考实现，矩阵乘应当只差舍入。

`triton_fp8_linear.py` 里的 `check` 就是第二种：矩阵乘和量化分开比，哪一边错了一眼看得出。它要 GPU 或 Triton 的解释器，这里没有贴输出。

**重计算开、关各跑一次，比权重的梯度**：

```python title="fp8_linear_backward.py：重计算的测试（节选）"
for ckpt in (False, True):
    ...
        y = checkpoint(layer, x, use_reentrant=False) if ckpt else layer(x)
        layer.update_scale()                    # 前向结束，反向还没开始
        y.square().mean().backward()
    grads.append(layer.weight.grad.clone())
print(f"  {recipe:8s} 逐位相同 {torch.equal(*grads)}，相对差 {rel(grads[1], grads[0]):.1%}")
```

```text title="fp8_linear_backward.py 第 3 段的输出（PyTorch 2.2.2，CPU）"
== 3. 重计算：开和关各跑一次，比权重的梯度 ==
  current  逐位相同 True，相对差 0.0%
  delayed  逐位相同 False，相对差 9.1%
```

两种都没有报错。这里用的是 PyTorch 自带的 `checkpoint`，delayed 的第二遍前向读到了更新后的 scale，梯度差了 9.1%。只看 loss 会不会降，很难发现。

## 十三、本文小结

看前几步，量化只读一遍数，但算子从此有了记忆，重计算、多卡、checkpoint 都要专门处理。看这一步，就没有记忆，这些麻烦一起消失，代价是多读一遍，或者多存一些 scale。块分得越小，越不怕个别特别大的数。

- **为什么要 scale**：FP8 能表示的数少，小于 0.0156 就很粗，不到 0.001 就成 0。scale 把数挪进误差稳定的那一段。
- **看前几步（delayed）**：只读一遍数，scale 上一步就定好。突然变大的那一步会截断。
- **记忆的麻烦**：要进 checkpoint，丢了不报错；重计算要换回旧 scale，得用 TE 的 `checkpoint`；多卡默认取全局最大；不能用 `torch.compile`。
- **看这一步**：没有记忆，这些麻烦都没了。current 多读一遍；按块和 MXFP8 要存很多 scale，反向还要重新量化一份。
- **分块什么时候有用**：同一个 scale 管的数，大小差到 2.9 万倍以上。平时没有区别。每 32 个一块，比每 128 个一块更不怕固定几列特别大。
- **反向**：存下 FP8 的 x、w，只新量化梯度，再做两次矩阵乘。求导时当「转成 FP8」不存在。
- **梯度的格式**：一个 scale 管整个张量，只能用粗一倍的 E5M2；分块就能用 E4M3。
- **NVFP4**：没有记忆，但多做三件事。权重 16 × 16 一个 scale，让前向反向用同一份数；梯度随机舍入，让误差平均得掉；算权重梯度前做随机 Hadamard 变换，不让一个大数把同块的 15 个压成 0。末尾的层留在高精度。不一定更快。
- **选择**：SM 10.x（数据中心的 Blackwell、Rubin）用 MXFP8；H100 上数据大小差很多用按块；有突发的大数或要编译，就别用 delayed。
- **接入**：换 recipe 只改 `autocast` 的参数；只想换量化 kernel，用 `CustomRecipe`。

**落地顺序**：

1. 在 CPU 上用真实的 FP8 舍入写一版，带上反向，手算几步核对；
2. 有记忆的，先过 checkpoint 和重计算两项测试，并确认只恢复权重时结果确实不同；
3. 查 GPU 的 SM 版本和 CUDA 版本，按判断表选 recipe；
4. 在 `autocast` 里换上，打印转出来的张量类型，确认换对了；
5. 从 delayed 换成别的，把为它写的特殊处理（换用的 `checkpoint`、关掉的编译）清掉。

**配套代码**：[`operator-development/training-only-operators/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/training-only-operators)。

- `fp8_steps.py`：本文各张图里的数；
- `fake_fp8_linear.py`：带历史的假 FP8 线性层，两种存法，重计算；
- `fp8_scaling_recipes.py`：四种做法和第六章的实验；
- `fp8_linear_backward.py`：带反向的 FP8 线性层，重计算的测试；
- `nvfp4_training.py`：第九章的三组小例子和误差表；
- `triton_fp8_quant.py`：三个量化 kernel，要 PyTorch 2.4 及以上；没有 GPU 时加 `TRITON_INTERPRET=1`；
- `triton_fp8_linear.py`：FP8 矩阵乘 kernel、前向和反向、注册，要求同上；
- `te_custom_recipe.py`：把量化 kernel 接进 TE，要 NVIDIA 显卡和 TE v2.22.0。

前五个只要 PyTorch，笔记本 CPU 上就能跑。TE 和 Megatron-LM 的 FP8、NVFP4 要 NVIDIA 显卡，本文只读了源码，没有运行。

## 十四、自测

1. 历史滚动后是 `[0, 1.0, 4.0, 2.0]`，scale 是 112。这一步的最大值是 1.5。这一步用的 scale 是多少？结束后 scale 和历史各是什么？

   <details markdown="1"><summary>答案</summary>
   用的是 112。1.5 写进第 0 格，历史最大仍是 4.0，新 scale 还是 448 ÷ 4 = 112。滚动后是 [0, 4.0, 2.0, 1.5]，最旧的 1.0 丢掉。
   </details>

2. 从一个 bf16 训练的 checkpoint 接着做 FP8 训练，用 delayed。读的时候报错吗？第一步的 scale 是多少？

   <details markdown="1"><summary>答案</summary>
   不报错：没开 FP8 时存的是空的，读到空的直接跳过。scale 是初值 1，第一步精度差一些，之后有了历史就正常。
   </details>

3. delayed scaling 加重计算，用了 `torch.utils.checkpoint`。会怎样？

   <details markdown="1"><summary>答案</summary>
   不报错，梯度悄悄变错。第一遍用旧 scale，前向结束后 scale 更新了，第二遍用的是新的，两遍算出的数不同。要用 TE 的 checkpoint，它会换回旧的。
   </details>

4. 一个 MXFP8 块里最大的数是 0.9。存的字节是多少？0.9 还原后是多少？

   <details markdown="1"><summary>答案</summary>
   0.9 ÷ 448 ≈ 0.00201，向上取到 2 的 −8 次方，字节是 −8 + 127 = 119。0.9 × 256 = 230.4，附近的 E4M3 是 224 和 240，取 224，还原成 0.875。
   </details>

5. 数据都在 0.01 到 10 之间。把 current 换成 MXFP8，量化误差会小很多吗？

   <details markdown="1"><summary>答案</summary>
   不会。大小只差一千倍，一个 scale 就能把它们都放进误差稳定的那一段，分块没有好处。换成 MXFP8 可能还有别的理由，比如只读一遍、不用跨卡取最大。
   </details>

6. 为什么权重默认用 128 × 128 的方块，激活用 1 × 128？

   <details markdown="1"><summary>答案</summary>
   方块按行按列看是同样的数，反向那一份转置一下就行，不用重新量化。激活更容易有大小差很多的行，1 × 128 分得更细，代价是反向要从高精度数据再量化一份。
   </details>

7. H100、CUDA 12.8，写 `te.autocast(enabled=True, recipe=Float8BlockScaling())`。会怎样？不传 recipe 呢？

   <details markdown="1"><summary>答案</summary>
   进入 `autocast` 时报错，按块要 CUDA ≥ 12.9。不传的话，H100 是 SM 9.0，默认用 delayed。
   </details>

8. Megatron-LM 上用 `--fp8-recipe mxfp8 --fp8-format hybrid`。有什么不妥？

   <details markdown="1"><summary>答案</summary>
   梯度会用 E5M2，误差大约是 E4M3 的两倍。MXFP8 每 32 个一个 scale，用不着那么大的范围，应当写 `--fp8-format e4m3`。
   </details>

9. FP8 线性层的反向，要新量化几个张量，做几次矩阵乘？为反向存的 x、w，和 float32 比省多少？

   <details markdown="1"><summary>答案</summary>
   新量化 1 个，就是上游传来的梯度。做 2 次矩阵乘，一次得输入的梯度，一次得权重的梯度。每个数 1 字节，是 float32 的四分之一。
   </details>

10. 自己写了一个 1 × 32 分块的量化器，用 `CustomRecipe` 接进 TE。按列的那一份，直接把按行的 FP8 数据转置返回。会怎样？

    <details markdown="1"><summary>答案</summary>
    数据能转置，scale 不能：按行的块转过来，一列里相邻的 32 个数来自 32 个不同的块，scale 各不相同，而矩阵乘要求它们共用一个。照用会算出错的梯度。要从高精度数据按列再量化一次。
    </details>

11. 一个梯度换算到 4 位的格子上是 0.1。就近舍入 100 次、随机舍入 100 次，合计各大约是多少？

    <details markdown="1"><summary>答案</summary>
    就近每次都是 0，合计 0。随机有 20% 的机会变成 0.5，100 次大约 20 次，合计约 10，正好是真值 0.1 × 100。
    </details>

12. 算权重梯度时，只给 x 做了 Hadamard 变换，忘了 g。会怎样？给两边都做，还要不要变换回来？

    <details markdown="1"><summary>答案</summary>
    H 抵消不掉，同一块里 16 个 token 的对应关系被打乱，形状对、数值错，也不会报错。两边都做，H 和它的转置相乘是单位阵，矩阵乘完就是原来的梯度，不用再变换。
    </details>

## 十五、附录

查资料时用，顺着读可以跳过。

### 1. delayed scaling 在 TE 里的更新规则

```python title="transformer_engine/pytorch/quantization.py：历史滚动与 scale 的计算（v2.22.0，节选）"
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

- `fp8_max`：E4M3 是 448，E5M2 是 57344；
- `margin` 默认 0，每加 1，scale 减半，给突然变大的数多留一倍余地；
- 平时走的是一个 CUDA kernel（`delayed_scaling.cu`），一次更新所有层，规则相同。

### 2. TE 怎样把状态存进 checkpoint

`get_extra_state` 把 recipe 对象、前向和反向的 scale 与历史、几个标量一起 pickle，包成 `uint8` 张量，不直接返回字典。源码注释给了三条理由：PyTorch 对不是张量的 extra state 支持不好；它不会像普通张量那样自动换设备，可能读到错的卡上；很多小张量逐个从 GPU 拷出来太慢。

哪些 recipe 没有状态，注册在 `transformer_engine/pytorch/_extra_state.py` 里。

### 3. 重计算时 TE 的三个动作

| 时刻 | 方法 |
|---|---|
| 第一遍前向之前，存一份旧的 | `copy_forward_fp8_meta_tensors_for_recompute` |
| 第二遍前向之前，换回旧的 | `get_old_fp8_meta_tensors_for_recompute` |
| 第二遍前向之后，放回新的 | `restore_fp8_meta_tensors` |

表：TE 在重计算时处理 delayed scaling 状态的三个方法（v2.22.0）

三个方法对别的 recipe 直接返回，什么也不做。「现在是不是第二遍」由 TE 的 `checkpoint` 标记。

### 4. E8M0 的计算

```cpp title="transformer_engine/common/util/ptx_arch_spec.cuh：float_to_e8m0 的非 Blackwell 分支（v2.22.0，节选）"
uint32_t val_u32 = *reinterpret_cast<uint32_t *>(&val);
e8m0_t exponent = (val_u32 >> FP32_MANTISSA_BITS);
uint32_t mantissa = val_u32 & 0x7FFFFF;
// Round up exponent and deal with satfinite.
if ((mantissa > 0 && exponent != 0xFE) && !(exponent == 0 && mantissa <= 0x400000)) {
  ++exponent;
}
return exponent;
```

Blackwell 上同一件事是一条硬件指令。整块都是 0 时，存的字节是 0。

### 5. Megatron-LM 怎样把开关变成 recipe

```python title="megatron/core/fp8_utils.py：get_fp8_recipe（core_v0.21.0，节选）"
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

[^q0]: 要记住每个量化点的 scale，和最近若干步的最大值。一个线性层前向 3 个、反向 2 个量化点，历史 1024 格，约 20 KiB，放在模块的 `fp8_meta` 里。它第一次前向时才建，所以经 `get_extra_state` 打包成一个 `uint8` 张量进 `state_dict`；TE v2.22.0 默认不让读这份打包的内容，要设一个环境变量。丢了不报错，scale 回到 1。详见[第三章](#三用历史定-scaledelayed-scaling)、[第四章](#四有记忆带来的麻烦)。

[^q1]: 前向里各层读 scale、写最大值，前向结束时一起更新。重计算要把前向再跑一遍，那时 scale 已经变了，得换回旧的，所以必须用 TE 的 `checkpoint`。多卡时，一个张量切在几张卡上，默认取全局最大，让各卡的 scale 相同；关掉的话每张卡都要存自己的状态。详见[第四章](#四有记忆带来的麻烦)。

[^q2]: 三种：整个张量一个（current），每 128 个或 128 × 128 一个（按块），每 32 个一个（MXFP8）。它们没有记忆，重计算和 checkpoint 都不用专门处理。current 要多读一遍；后两种要存很多 scale，反向还要重新量化一份。SM 10.x（数据中心的 Blackwell、Rubin）用 MXFP8；H100 上数据大小差很多时用按块，要 CUDA 12.9 以上；会突然出现大数、或者要 `torch.compile`，就不要用 delayed。详见[第五章](#五用这一步定-scale)、[第六章](#六块分多小才有用)、[第十章](#十te-的实现与怎样选)。

[^q3]: 前向存下 FP8 的 x、w 和各自的 scale；反向先把上游的梯度转成 FP8，再和 w、x 各做一次矩阵乘，除掉两个 scale 之积。求导时当「转成 FP8」不存在。分块之后，反向要沿列读，得从高精度数据按列再量化一份。写好的量化 kernel 包成 TE 的量化器，写一个「按量化点返回量化器」的函数，经 `CustomRecipe` 传给 `autocast`；Megatron-LM 用 `--fp8-recipe custom`。详见[第八章](#八反向再做两次矩阵乘)、[第十一章](#十一接进训练框架)。

[^q4]: NVFP4 也没有跨步状态，但 4 位的格子太稀，要多做三件事。权重 16 × 16 一个 scale，前向按行、反向按列读到的是同一份数。梯度用随机舍入，单次更不准，累加起来没有偏差。算权重梯度的两个输入先做随机 Hadamard 变换，把一块里特别大的数摊开，变换在矩阵乘里自己抵消。网络末尾的层要留在 BF16。精度和 FP8 互有高低；速度不一定更快，有报告说 Nemotron 3 Ultra 预训练反而慢 2% 到 8%，要在自己的模型上先测。详见[第九章](#九降到-4-位nvfp4-训练多做的三件事)。
