---
layout: post
series: operator-development
title: "算子开发（03）：低比特线性层"
subtitle: "Low-Bit Linear Layers: Weight Formats, Repacking, Kernels and Integration"
tags: [Operator, Kernel, vLLM, Quantization, GEMM, AI-Infra]
catalog: true
updated: 2026-12-30
---

> **说明**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。Triton kernel 的运行输出取自 Triton 3.9.0 的解释器（kernel 按 3.8.0 写，3.9.0 晚于本文日期）。

[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)里的 RMSNorm 什么都不绑：输出只由这一次的输入决定，换一个实现不用动任何别的东西。线性层不一样。量化模型里，一个线性层的权重以 4 bit 或 8 bit 存放，kernel 要一边读这些压缩过的权重一边做矩阵乘，而「怎样读」取决于权重在显存里是怎么排的。每个 kernel 都有自己要求的排法，所以这类算子比 RMSNorm 多出三样东西：读懂权重格式、加载后把权重重排成 kernel 要的布局、向引擎声明自己能处理哪些格式。

贯穿全篇的例子是 Llama 3 8B 的 `qkv_proj`：输入维 4096，输出维是 32 个 query 头加 2 × 8 个 KV 头、每头 128 维，$$(32 + 2 \times 8) \times 128 = 6144$$。未量化时它的权重是 $$4096 \times 6144$$ 个 bf16，约 50.3 MB；[GPTQ](# "tip: 一种训练后量化方法：逐层求解，把权重量化到 4 bit 或 8 bit，同时用二阶信息补偿误差。") 4 bit 量化后约 12.6 MB。本文的核心问题是：

> **低比特线性层为什么必须在加载模型时就定下用哪个 kernel，运行中不能换？[^q0] 自己写一个低比特线性层 kernel 接进 vLLM v0.35.0，要实现哪几个方法，各在什么时候被调？[^q1] 候选全都做不了这一层时，vLLM 是报错还是退回一个慢的实现？[^q2]**

> **低比特线性层的实现由三部分组成：权重在显存里的布局、把 checkpoint 排成这个布局的重排函数、按这个布局读权重的 kernel。三者是一起设计的，选了 kernel 就等于选了布局，所以选择只能发生在权重重排之前。**

量化算法本身（GPTQ、AWQ 怎样求出量化后的整数）不在本文范围，见[《高效推理与压缩（03）：训练后量化：误差模型、GPTQ、AWQ 与旋转》](/post-training-quantization-gptq-awq-and-rotation.html)。kernel 内层循环（解包与乘加的指令怎样排）也不重讲，指向《GPU Kernel 工程》的[《量化与融合 kernel——推理系统的其余部分》](/quantization-and-fused-kernels.html)。

## 一、总览

本文先讲清**一个低比特线性层由什么组成**（第二、三章），再讲**现成的有哪些、怎样选**（第四到六章），最后讲**自己写的怎样接进去**（第七、八章）。选分两步，做决定的人不同：部署者先选量化格式，vLLM 再按格式、硬件和形状选 kernel。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：从权重格式到接进 vLLM
flowchart TB
    subgraph GA["由什么组成（第二、三章）"]
        direction TB
        C2["<b>低比特线性层算什么（第二章）</b><br/>• W4A16、W8A8 这些名字怎么读<br/>• 八个权重手算一遍量化与打包<br/>• int8、FP8 与四种新格式"]
        C3["<b>自己写一个最小实现（第三章）</b><br/>• CPU 上：打包、解包、乘 scale、矩阵乘<br/>• 同一份权重的两种打包布局<br/>• GPU 上：Triton kernel，边读边解包"]
        C2 -- "把手算的步骤写成代码" --> C3
    end
    subgraph GB["现成的有哪些、怎样选（第四到六章）"]
        direction TB
        C4["<b>现有实现的做法（第四章）</b><br/>• 选 kernel、重排、前向三个时间点<br/>• 每个 kernel 要的权重布局<br/>• 同一层在各 kernel 下的布局对照"]
        C5["<b>部署者怎样选量化格式（第五章）</b><br/>• 受访存限制还是受算力限制<br/>• GPU 是哪一代<br/>• 激活有没有异常值"]
        C6["<b>vLLM 怎样选 kernel（第六章）</b><br/>• 候选表与选择循环<br/>• 三代 GPU 上各走一遍<br/>• 选不到时的行为与开关"]
        C4 -- "先定格式" --> C5
        C5 -- "格式定了，再选 kernel" --> C6
    end
    subgraph GC["自己写的怎样接进去（第七、八章）"]
        direction TB
        C7["<b>把自己的 kernel 接进 vLLM（第七章）</b><br/>• 基类的方法<br/>• 量化方法类与 kernel 的分工<br/>• 把第三章的 Triton kernel 接进去<br/>• 登记，让它被选中"]
        C8["<b>测试与验收（第八章）</b><br/>• 重排、矩阵乘、选择三类测试<br/>• 确认每一层选中了哪个 kernel"]
        C7 -- "怎样确认接对了" --> C8
    end
    C3 -- "真实 kernel 的布局各不相同" --> C4
    C6 -- "在候选表里加一个自己的" --> C7
    classDef basic fill:#e3f2fd,stroke:#1565c0
    classDef impl fill:#fff3e0,stroke:#b45309
    classDef eng fill:#e8f5e9,stroke:#2e7d32
    class C2,C3 basic
    class C4,C5,C6 impl
    class C7,C8 eng
```

**说明**：

- **算什么**：名字怎么读，权重怎样变成一个 int32，每种格式一个能手算的例子（[第二章](#二低比特线性层算什么)）；
- **最小实现**：先在 CPU 上用 PyTorch 写，再写一个 GPU 上的 Triton kernel，和 CPU 参考对拍（[第三章](#三自己写一个最小实现)）；
- **现有实现**：一层权重从加载到前向经过什么，Marlin、Machete 等各把权重排成什么样（[第四章](#四现有实现的做法)）；
- **选格式**：部署者看三件事，一步有多少 token、GPU 是哪一代、激活有没有异常值（[第五章](#五部署者怎样选量化格式)）；
- **选 kernel**：vLLM 按候选表从前往后问，取第一个能用的（[第六章](#六vllm-怎样选-kernel)）；
- **接进去**：要实现哪几个方法，把第三章写好的 kernel 真的接进去，登记在哪才会被选中（[第七章](#七把自己的-kernel-接进-vllm)）；
- **测试**：和什么比、容忍度多少、怎样确认真的用上了（[第八章](#八测试与验收)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 低比特线性层算什么 | 名字怎么读<br/>公式与循环<br/>W4A16 手算与打包<br/>group_size、zero point<br/>int8、FP8 手算<br/>微缩放格式：MXFP4、NVFP4 等 |
| 三 | 自己写一个最小实现 | 打包与前向<br/>和 `F.linear` 比<br/>两种打包布局<br/>scaled_mm 的最小版<br/>Triton 版：为什么边读边解包、一轮循环做什么、约束、对拍 |
| 四 | 现有实现的做法 | 三个时间点<br/>kernel 的四种来源<br/>Marlin、Machete、ExLlama、Triton、CPU<br/>scaled_mm、新格式与模拟实现、Humming<br/>各 kernel 的布局对照<br/>最小 kernel 还差什么 |
| 五 | 部署者怎样选量化格式 | 访存还是算力<br/>哪一代 GPU<br/>int8 还是 FP8<br/>格式的判断表 |
| 六 | vLLM 怎样选 kernel | 选择循环、入口与候选表<br/>三代 GPU 上的例子<br/>候选表的排序依据<br/>按硬件和格式的判断表<br/>没有候选能用时<br/>开关 |
| 七 | 把自己的 kernel 接进 vLLM | 基类的方法<br/>量化方法类<br/>第三章的 kernel 的包装类<br/>登记与被选中<br/>清单 |
| 八 | 测试与验收 | 三类测试<br/>容忍度<br/>确认每一层选中了哪个 kernel |
| 九 | 本文小结 | |
| 十 | 自测 | 11 道题 |
| 十一 | 附录 | 九张候选表全表<br/>各 kernel 要求的 GPU 版本<br/>kernels/linear/ 的目录 |

表：本文的章节安排

## 二、低比特线性层算什么

### 1. 名字怎么读：W4A16、W8A8、W4A4

![W4A16 这类名字的读法：权重位数、激活位数、乘加在哪里做](/img/in-post/low-bit-linear-layer-operators-names.svg)

**说明**：

- **W 后面是权重（Weight）每个数的 bit 数，A 后面是激活（Activation）每个数的 bit 数**。激活就是这一层的输入 $$x$$。A16 表示激活不量化，仍是 bf16 或 fp16；
- [Tensor Core](# "tip: NVIDIA GPU 上专做小矩阵乘加的硬件单元。一条指令由 32 个线程共同执行，每个线程在寄存器里持有矩阵的固定几个元素。") 只能把同一类精度的两个数相乘。W4A16 的权重虽然只存 4 bit，乘之前要先解成 bf16，用的还是 BF16 的 Tensor Core：**省的是读权重的字节，不是乘加的时间**。激活也低精度（A8、A4）时，才用得上更快的低精度 Tensor Core；
- [GPTQ](/post-training-quantization-gptq-awq-and-rotation.html) 和 [AWQ](# "tip: Activation-aware Weight Quantization，另一种训练后量化方法：按激活的大小给权重逐通道缩放后再量化，保护重要的通道。") 是两种求 4 bit 权重的算法，产出的都是 W4A16 的 checkpoint，存放格式略有不同。

哪一代 GPU 有哪种 Tensor Core，vLLM 用 **compute capability** 判断，它是 NVIDIA 给 GPU 架构编的版本号，下文简写成 **CC**：

| GPU | T4 | A100 | L4、L40S | H100 | B200 |
|---|---|---|---|---|---|
| 架构 | Turing | Ampere | Ada | Hopper | Blackwell |
| CC | 75 | 80 | 89 | 90 | 100 |
| 新增的低精度 Tensor Core | int8 | BF16 | FP8 | FP8 | FP4 |

表：几代 GPU 的 compute capability（vLLM 的两位整数写法）

### 2. 线性层的公式与循环

线性层算的是 $$y = xW^\top + b$$。$$x$$ 是 M 行 K 列的激活（M 是这一步的 token 数，K 是输入维），$$W$$ 是 N 行 K 列的权重（N 是输出维），$$y$$ 是 M 行 N 列。写成循环：

```python title="线性层的三重循环（不含 bias）"
for m in range(M):          # 每个 token
    for n in range(N):      # 每个输出通道
        acc = 0.0
        for k in range(K):  # 沿输入维累加
            acc += x[m][k] * W[n][k]
        y[m][n] = acc
```

这就是 [GEMM](# "tip: General Matrix Multiply，通用矩阵乘。")。本文沿用 kernel 源码里的字母：M、N、K 分别是 token 数、输出维、输入维。

M 的大小在 decode 和 prefill 里差得很远，后面选格式、选 kernel 都要看它：decode 时每个请求只算 1 个 token，**M 约等于同时在跑的请求数**，几到几百；prefill 时 M 是这批 prompt 的 token 总数，常有几千。

低比特线性层算的是同一个式子，区别只在 $$W$$（有时还有 $$x$$）不是直接存的浮点数，而是「整数 + 缩放系数」，kernel 在最内层循环里把它们还原：

| 类别 | 权重怎么存 | 激活 | 最内层循环算什么 | 常见来源 |
|---|---|---|---|---|
| [W4A16](# "tip: 权重 4 bit、激活 16 bit 的写法。W8A8 是权重和激活都 8 bit。") | 4 bit 整数，每组一个 scale（有的还带 zero point） | bf16 / fp16，不量化 | `acc += x * ((u - z) * s)` | GPTQ、AWQ |
| W8A8（int8） | int8，每个输出通道或整个张量一个 scale | int8，每个 token 或整个张量一个 scale | 整数乘加，最后乘两个 scale | 静态或动态 int8 量化 |
| W8A8（FP8） | 8 bit 浮点，整个张量、每通道或每块一个 scale | 8 bit 浮点，带 scale | 8 bit 浮点乘加，最后乘两个 scale | FP8 量化 |

表：两大类低比特线性层

### 3. W4A16：八个权重手算

4 bit 只能表示 16 个整数。对称量化把它们取成 −8 到 7：把一组权重除以一个共同的缩放系数 scale，就近取整，存整数；用的时候乘回 scale。

![八个权重量化成 4 bit，再装进一个 int32](/img/in-post/low-bit-linear-layer-operators-pack.svg)

图里从上往下三步：除以共同的 scale 0.08 取整，加 8 变成 0 到 15，再把 8 个 4 bit 数首尾相接。第 i 个占 int32 的第 4i 到 4i+3 位，所以下标 0 在最右边。结果 `0xC7F59C3A` 就是 checkpoint 里 `qweight` 张量的一个元素。

用的时候反过来：取出 u，减 8，乘 0.08。取整丢掉的部分找不回来：

| 下标 i | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原权重 w | 0.13 | −0.40 | 0.33 | 0.05 | −0.21 | 0.56 | −0.07 | 0.30 |
| w ÷ 0.08 | 1.625 | −5 | 4.125 | 0.625 | −2.625 | 7 | −0.875 | 3.75 |
| 解回的 ŵ = q × 0.08 | 0.16 | −0.40 | 0.32 | 0.08 | −0.24 | 0.56 | −0.08 | 0.32 |
| 误差 ŵ − w | 0.03 | 0 | −0.01 | 0.03 | −0.03 | 0 | −0.01 | 0.02 |

表：八个权重量化成 4 bit 再解回（一组，scale = 0.08）

**说明**：

- **scale 怎么来**：要让最大的正数不超过 7、最负的数不低于 −8。最大值 0.56 需要 $$0.56 \div 7 = 0.08$$，最小值 −0.40 需要 $$0.40 \div 8 = 0.05$$，取大的那个，scale = 0.08。这是最简单的取法（vLLM 测试工具 `quantize_weights` 也这样取）；GPTQ、AWQ 挑整数和 scale 的办法更讲究，但存下来的东西是同一种；
- **存的不是 q，而是 q + 8**：存储值落在 0 到 15，是一个无符号的 4 bit 数。vLLM 把这种类型叫 `uint4b8`（4 bit 无符号、偏置 8）。读的时候减 8 就得到 q，不需要另存 zero point；
- **误差的上限是半个 scale**：就近取整最多差 0.5 格，乘回 0.08 就是 0.04。表里最大的误差是 0.03；
- **整组一共存了什么**：8 个 4 bit 数（32 bit）和 1 个 scale（16 bit）。量化前这 8 个 bf16 权重占 $$8 \times 16 = 128$$ bit。

再用这组权重算一次点积。取激活 $$x = (1,\ 2,\ -1,\ 0.5,\ 2,\ 1,\ -2,\ 1)$$：

```text title="用原权重和量化后的权重各算一次点积"
Σ x·w ：  1×0.13 + 2×(-0.40) - 1×0.33 + 0.5×0.05 + 2×(-0.21) + 1×0.56 - 2×(-0.07) + 1×0.30
       =  0.13 - 0.80 - 0.33 + 0.025 - 0.42 + 0.56 + 0.14 + 0.30 = -0.395
Σ x·ŵ ：  Σ x·q × 0.08
       =  (2 - 10 - 4 + 0.5 - 6 + 7 + 2 + 4) × 0.08 = -4.5 × 0.08 = -0.36
相差   ：  0.035
```

w 是原权重，ŵ 是量化后解回的权重。算 Σ x·ŵ 时先对整数 q 求和，再乘一次 scale。同一组里 scale 相同，可以这样提出来；跨组不行，每组要用自己的 scale。

### 4. group_size：多少个权重共用一个 scale

`group_size` 是沿**输入维**相邻的多少个权重共用一个 scale。上面的例子是 group_size = 8。GPTQ checkpoint 常见的是 128：`qkv_proj` 的每个输出通道有 4096 个权重，分成 $$4096 \div 128 = 32$$ 组，每组一个 scale。整层的 scale 是一个 32 行 6144 列的 bf16 张量。

#### 4.1 scale 存在哪，怎样和权重对应

权重和 scale 是两个独立的张量，在 checkpoint 和显存里各占一块连续的内存，不挨着：

![权重和 scale 是两个张量，靠下标对应（qkv_proj，group_size 128）](/img/in-post/low-bit-linear-layer-operators-scale-mapping.svg)

- **先找行，再对列**。箭头的意思是「这一段 k 的权重，scale 到右边第几行去查」：k 在 128 到 255 之间，就查第 1 行。查到这一行后按列对列取，第 3 列的权重用这一行第 3 列的 scale；
- **共用一个 scale 的是一竖条**，不是一整块：同一列里连续的 128 个权重（16 个 int32）共用 1 个，相邻两列各用各的；
- **对应关系是算出来的，不另外存**：第 k 个输入位置、第 n 个输出通道的权重，scale 就是 `scales[k // group_size, n]`（`//` 是整除）；
- **kernel 要读两处**：每处理一块权重，要从 `qweight` 读几行 int32，再从 `scales` 读对应的那一行。第三章的 kernel 里就是两次 `tl.load`。

这是 GPTQ checkpoint 的存法。有的 kernel 加载后会换一种排法，比如 Arm CPU 上的 `Dynamic4bitLinearKernel` 把 scale 和权重打进同一个包（第四章第 7 节）。

#### 4.2 组大小决定 scale 的个数和误差

**组大小变了，变的只是 scale 的个数**，权重部分完全一样：

![group_size 取 128、32、−1 时，各配几个 scale](/img/in-post/low-bit-linear-layer-operators-group-size.svg)

乘到整层，就是下面的开销：

| group_size | 含义 | `qkv_proj` 的 scale 个数 | 每个权重摊到的 bit |
|---:|---|---:|---:|
| 128 | 每 128 个输入位置一组 | $$32 \times 6144 = 196{,}608$$ | $$4 + 16 \div 128 = 4.125$$ |
| 32 | 每 32 个一组，scale 更贴合局部 | $$128 \times 6144 = 786{,}432$$ | $$4 + 16 \div 32 = 4.5$$ |
| −1 | 整个输出通道一组（按通道量化） | $$6144$$ | 约 4.004 |

表：group_size 的三种取值与存储开销（Llama 3 8B 的 qkv_proj）

**组越小，误差越小**。scale 就是相邻两个格子的间隔，由组里绝对值最大的数决定，误差最多半个 scale。组越大，越容易混进一个特别大的数，把整组的 scale 撑大。

举个例子：128 个权重里有一个 0.7，其余都在 −0.1 到 0.1 之间。拿其中三个小权重 −0.06、0.03、0.08 来看：

![同样三个小权重，大组和小组各把它们放到哪个格子](/img/in-post/low-bit-linear-layer-operators-group-error.svg)

- **一组 128 个**：为了装下 0.7，scale 是 0.1。其余 127 个数只能落到 −0.1、0、0.1 三个格子，误差最大 0.05；
- **一组 32 个**：只有 0.7 所在的那一组 scale 仍是 0.1；另外三组最大只有 0.1，scale 降到约 0.014，误差最大约 0.007，是原来的七分之一。

代价是 scale 多占地方：组 32 时每个权重摊到 4.5 bit，比组 128 的 4.125 bit 多约 9%。

#### 4.3 组大小对 kernel 的影响

group_size 还决定了内层循环每走多少个 k 要换一次 scale，这影响两件事：

1. **多读多少字节**。decode 时时间主要花在读权重上，多读 9%，时间下界就高约 9%。组再缩到 8，每个权重要 $$4 + 16 \div 8 = 6$$ bit，4 bit 省下的字节被 scale 吃掉一大块；
2. **循环怎样切**。kernel 沿 k 不是一个一个走，而是一次处理一块，常见是 32、64 或 128 行。一组能装下整数块时最省事：块内共用一行 scale，走完一组才换下一行。一组比一块还小时，一块里就要用到几行 scale，要么多读几行并逐段对应，要么把块切小。

| | 一组 ≥ 一块 | 一组 < 一块 |
|---|---|---|
| 例子 | group_size 128、一块 32：每 4 块换一次 scale | group_size 32、一块 64：一块里有两组 |
| Marlin | 只在新的一组开始时才读 scale | 一块读几行 scale（模板里的 `s_tb_groups`） |
| Machete | 要求 group_size 是块大小的整数倍，或整个通道一组 | 不支持 |
| Triton W4A16 | 每块读一行 scale | 把块缩到和组一样大 |

表：三个 W4A16 kernel 怎样处理组与块的大小关系（vLLM v0.35.0 源码）

所以每个 kernel 只支持固定的几个取值：Marlin 是 −1、32、64、128，Machete 是 −1、64、128。组和块对不齐又不处理，会用错 scale 而不报错，第三章第 8 节有图。

### 5. 带 zero point 的非对称量化

对称量化把 0 固定在格子的中间，正负两边各分一半格子。一组权重偏向一边时，另一边的格子就空着。拿四个权重 −0.12、0.48、0.11、0.31 来看：

![同样四个权重，对称与非对称量化的 16 个格子各放在哪](/img/in-post/low-bit-linear-layer-operators-sym-vs-asym.svg)

- **对称**：为了装下 0.48，scale 是 0.069。权重最小只到 −0.12，−8 到 −3 这 6 个格子没有数会用到；如果这组权重全是正数，负的 8 格全部空着，正好浪费一半；
- **非对称**：第 0 格对准最小值 −0.12，第 15 格对准最大值 0.48，16 格都落在有数据的区间里，间隔缩到 0.04。

0 不再固定在中间，就要另存一个整数，记录真实的 0 落在第几格，这就是 zero point（记作 z）。图里 z = 3：

$$\hat{w} = (u - z) \times s,\qquad s = \frac{w_{\max} - w_{\min}}{15},\qquad z = \operatorname{round}\!\left(\frac{-w_{\min}}{s}\right)$$

代进这四个权重：$$s = (0.48 + 0.12) \div 15 = 0.04$$，$$z = 0.12 \div 0.04 = 3$$。

| 下标 | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| 原权重 w | −0.12 | 0.48 | 0.11 | 0.31 |
| round(w ÷ 0.04) | −3 | 12 | 3 | 8 |
| 存储值 u = 上一行 + z | 0 | 15 | 6 | 11 |
| 解回的 ŵ = (u − 3) × 0.04 | −0.12 | 0.48 | 0.12 | 0.32 |

表：四个权重的非对称 4 bit 量化（scale = 0.04，zero point = 3）

同样四个权重用对称量化，解回来是 −0.137、0.480、0.137、0.343，最大误差 0.033；非对称的最大误差是 0.01。

AWQ checkpoint 用这种格式，vLLM 里对应的类型是 `uint4`（没有固定偏置，zero point 作为单独的张量 `qzeros` 存在 checkpoint 里，每组一个）。代价是对 kernel 来说多了一个要读的张量，内层循环要减的数也从固定的 8 变成每组各不相同。**对称还是非对称、有没有 zero point，是每个 kernel 都要声明的能力**：`MPLinearLayerConfig` 里有一个 `zero_points` 字段专门描述它。

### 6. W8A8：int8 手算

W8A8 把激活也量化。权重和激活各自除以自己的 scale 取整成 int8，矩阵乘在整数上做，最后把两个 scale 乘回去：

$$y \approx \Big(\sum_k q^x_k \cdot q^w_k\Big) \times s_x \times s_w$$

取一个输出通道的 4 个权重和一个 token 的 4 个激活：

![int8 W8A8 的一次点积：四个权重、四个激活](/img/in-post/low-bit-linear-layer-operators-int8-dot.svg)

激活的 scale 是 $$s_x = 2.0 \div 127 \approx 0.015748$$。和不量化的结果比：

```text title="int8 结果与精确结果"
int8：  13834 × 0.01 × (2 ÷ 127) = 2.1786
精确：  0.50×2.0 + (-1.27)×(-0.5) + 0.25×1.2 + 0.80×0.3 = 1.0 + 0.635 + 0.30 + 0.24 = 2.175
相差：  0.0036
```

**说明**：

- scale 取的是「绝对值最大的数 ÷ 127」，让最大的数正好落在 127：权重这边是 1.27，激活这边是 2.0；
- 整数乘加没有舍入误差，误差全部来自两次取整；
- **权重的 scale 是加载时就有的，激活的 scale 有两种来法**：静态的由校准数据事先定好、存在 checkpoint 里（`input_scale`）；动态的每次前向现算。vLLM 的动态 int8 量化对每个 token 取一次绝对值最大值再除以 127（`csrc/quantization/w8a8/int8/scaled_quant.cu` 的 `dynamic_scaled_int8_quant_kernel`），和图里的算法一样；
- **右边一列是四件事发生的地方**：权重在加载前就量化好了，激活每次前向量化，乘加在 Tensor Core 上做，两个 scale 最后才乘；
- 「矩阵乘 + 两个 scale」这个算子在 vLLM 里叫 **scaled_mm**（scaled matrix multiply），`scale_a` 是激活的 scale，`scale_b` 是权重的 scale。

### 7. FP8：E4M3 与手算

FP8 用 8 bit **浮点数**代替 8 bit 整数。常用的 E4M3 格式是 1 位符号、4 位指数、3 位尾数，能表示的最大值是 448。完整的位布局见[《现代 LLM 结构（10）：浮点格式、数值稳定性与混合精度》](/floating-point-formats-and-mixed-precision.html)。

#### 7.1 格子的疏密

FP8 和 int8 的区别在格子的疏密：int8 的 255 个格子等距，E4M3 的格子在 0 附近密、远处疏。

| 区间 | 相邻两个可表示数的间隔 | 区间内的可表示数 |
|---|---:|---|
| 64 到 128 | 8 | 64、72、80、88、…、120 |
| 128 到 256 | 16 | 128、144、160、176、…、240 |
| 256 到 448 | 32 | 256、288、320、…、448 |

表：E4M3 在三个区间里的可表示数

同样四个权重，int8 和 FP8 各把它们放到哪个格子：

![同样四个权重在 int8 与 E4M3 的格子上各落在哪](/img/in-post/low-bit-linear-layer-operators-int8-vs-e4m3-grid.svg)

#### 7.2 四个权重手算

整个张量用一个 scale，把绝对值最大的 1.27 映射到 448：$$s = 1.27 \div 448 \approx 0.0028348$$。

| 下标 k | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| 权重 w | 0.50 | −1.27 | 0.25 | 0.80 |
| w ÷ s | 176.38 | −448 | 88.19 | 282.20 |
| 舍入到最近的 E4M3 数 | 176 | −448 | 88 | 288 |
| 解回的 ŵ = 上一行 × s | 0.4989 | −1.27 | 0.2495 | 0.8164 |
| 误差 ŵ − w | −0.0011 | 0 | −0.0005 | 0.0164 |

表：四个权重量化成 FP8 E4M3（整个张量一个 scale）

**说明**：

- 0.80 落在 256 到 448 这一段，格子间隔 32，舍入误差最大；0.25 落在间隔 8 的一段，误差小得多。**FP8 的相对误差大致恒定，int8 的绝对误差恒定**。数值大小相近、没有异常值时 int8 更准；少数值比其余大几十倍、动态范围跨几个数量级时 FP8 更准，第五章第 3 节有两组对照；
- FP8 的矩阵乘也是 scaled_mm：两边都是 FP8 数，乘加之后乘两个 scale。vLLM 认为 CC 89 及以上的 GPU 支持 FP8（`CudaPlatformBase.supports_fp8`）。

#### 7.3 scale 的四种粒度

下图里 A 是激活、B 是权重：

![FP8 的四种 scale 粒度，以及各自在 kernel 的哪里乘](/img/in-post/quantization-and-fused-kernels-scale-granularity.svg)

**说明**：

- 权重的 scale 有三种粒度：整个张量一个（per-tensor）、每个输出通道一个（per-channel）、每 128 × 128 的块一个（per-block，DeepSeek-V3 的 checkpoint 用的）；激活可以整个张量一个，也可以每个 token 一个（per-token）；
- 前几种粒度的 scale 沿 K 不变，矩阵乘全部算完再乘一次就行。算完之后、写回结果之前的这一段叫 [epilogue](# "tip: GEMM kernel 里乘加循环之后、写回结果之前的那一段代码，用来做缩放、加 bias、类型转换。")；
- 按块的 scale 沿 K 每 128 个就换一次，只能边累加边乘。kernel 的写法不同，所以 vLLM 把按块的单独放在一张候选表里。

### 8. 微缩放格式：MXFP4、NVFP4、MXFP8、MXFP6

**MX 是 Microscaling（微缩放）的缩写**，MXFP4 就是 Microscaling Floating Point 4 bit。它是 [OCP](# "tip: Open Compute Project，开放计算项目，一个制定数据中心硬件开放标准的行业组织。") 在 2023 年发布的规范，由 AMD、Arm、Intel、Meta、Microsoft、NVIDIA、Qualcomm 一起制定。

#### 8.1 和 W4A16 差在哪

它的办法和前面的分组量化一样，一小块数共用一个 scale，这里的「块」就是前面的 group。和常见的 W4A16 相比有三处不同：

- **元素是低比特浮点数**，不是整数；
- **scale 只有 8 bit**，不再是 16 bit；
- **块大小由格式规定**，MX 固定 32 个，NVFP4 固定 16 个。W4A16 的 group_size 则是量化时可以选的，常用 128。

![四种微缩放格式：一小块元素配一个 8 bit 的 scale](/img/in-post/low-bit-linear-layer-operators-microscaling.svg)

图里几个名字的读法都是「E 后面是指数位数，M 后面是尾数位数」：

- **E2M1**：4 bit 浮点，1 位符号、2 位指数、1 位尾数，绝对值只有 8 种：0、0.5、1、1.5、2、3、4、6；
- **E8M0**：8 位全是指数、没有尾数，只能表示 2 的整数次幂。乘这样的 scale 只要改指数，硬件做起来便宜；
- **E4M3**：就是上一节的 FP8，能表示带小数的 scale。

块小一点误差更小，但 scale 的个数更多，本来是更占地方的。**省下来的是 scale 的位数**，这样才用得起更小的块：

![每个数平均占多少 bit：元素加上摊到的 scale](/img/in-post/low-bit-linear-layer-operators-scale-overhead.svg)

同样是 32 个一块，MXFP4 比 W4A16 少 0.25 bit；同样花 4.5 bit，W4A16 只能做到 32 个一组，NVFP4 能做到 16 个一块。

NVFP4 是 NVIDIA 自己的变体，不属于 MX 规范：块更小（16 个），scale 用 E4M3，更贴合数据；代价是每个数多 0.25 bit，还要一个全局 scale 把块的 scale 拉回 FP8 能表示的范围。

#### 8.2 手算一块

还是第 3 节那 8 个权重，当作一块（真实的块是 32 或 16 个）。最大的 0.56 要能放进 E2M1 的最大值 6，scale 至少要 $$0.56 \div 6 \approx 0.0933$$：

- MXFP4 只能取 2 的整数次幂，向上取到 $$2^{-3} = 0.125$$；
- NVFP4 可以取 0.0933（这里先忽略 E4M3 自身的舍入和全局 scale，下一小节补上）。

| 原权重 w | 0.13 | −0.40 | 0.33 | 0.05 | −0.21 | 0.56 | −0.07 | 0.30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MXFP4：存的 E2M1 数 | 1 | −3 | 3 | 0.5 | −1.5 | 4 | −0.5 | 2 |
| MXFP4：解回 | 0.125 | −0.375 | 0.375 | 0.063 | −0.188 | 0.5 | −0.063 | 0.25 |
| NVFP4：存的 E2M1 数 | 1.5 | −4 | 4 | 0.5 | −2 | 6 | −1 | 3 |
| NVFP4：解回 | 0.14 | −0.373 | 0.373 | 0.047 | −0.187 | 0.56 | −0.093 | 0.28 |

表：同样 8 个权重按 MXFP4 和 NVFP4 量化再解回（−0.07 除以 0.0933 是 −0.75，正好在 0.5 和 1 中间，按取偶舍到 1）

MXFP4 的 scale 被迫取大，最大的 0.56 只存成 4，解回 0.5，误差 0.06；NVFP4 正好用满 6，误差为 0。

#### 8.3 NVFP4 的两级 scale

E4M3 的正规数从 0.0156 到 448，比 0.0156 还小的数精度掉得很快，而权重的块 scale 常常就这么小。所以 NVFP4 把 scale 拆成两级，让块的 scale 落进 E4M3 的好范围：每块一个 8 bit 的 scale，整个张量再共用一个 fp32 的全局 scale。假设这个张量里绝对值最大的权重是 1.27：

![NVFP4 的一块：16 个 E2M1 数、一个块的 scale、一个全局 scale](/img/in-post/low-bit-linear-layer-operators-nvfp4-scales.svg)

- **全局 scale 先定**：让最大的那个权重用上 E2M1 的 6 和 E4M3 的 448，$$1.27 \div (6 \times 448) \approx 0.000472$$；
- **块的 scale 再定**：这一块最大的是 0.56，$$0.0933 \div 0.000472 \approx 197.5$$，舍入到最近的 E4M3 数 192；
- **两级相乘才是真正的 scale**：$$192 \times 0.000472 \approx 0.0907$$。0.56 解回来是 0.54，多出来的误差来自 197.5 舍成 192。

#### 8.4 vLLM 里怎样打包

E2M1 的编码和更多手算见[《浮点格式、数值稳定性与混合精度》的「从 FP8 到 4 位浮点」](/floating-point-formats-and-mixed-precision.html#4-从-fp8-到-4-位浮点e2m1mxfp4-与-nvfp4)，和 GPTQ、NF4 等格式的比较见[《训练后量化》的「微缩放」](/post-training-quantization-gptq-awq-and-rotation.html#2-微缩放microscaling)。

vLLM 里四种格式各有一个配置类，打包方式写在它们的说明里：

| 格式 | 权重元素 | 怎样打包 | 块大小 | 块的 scale | 额外的 scale | 配置类 |
|---|---|---|---:|---|---|---|
| MXFP4 | 4 bit 浮点（E2M1） | 2 个值占 1 字节，偶数下标在低 4 位 | 32 | 8 bit，2 的整数次幂（E8M0） | 无 | `mxfp4/base.py` 的 `MxFp4LinearLayerConfig` |
| NVFP4 | 4 bit 浮点（E2M1） | 2 个值占 1 字节 | 16 | FP8 E4M3 | 权重和激活各一个标量的全局 scale | `nvfp4/base.py` 的 `NvFp4LinearLayerConfig` |
| MXFP8 | FP8 E4M3 | 1 个值 1 字节 | 32 | 8 bit（E8M0） | 无 | `mxfp8/Mxfp8LinearKernel.py` 的 `Mxfp8LinearLayerConfig` |
| MXFP6 | 6 bit 浮点（E2M3 或 E3M2） | 4 个值占 3 字节 | 32 | 8 bit（E8M0） | 无 | `mxfp6/base.py` 的 `MxFp6LinearLayerConfig` |

表：四种按块带 scale 的浮点格式（vLLM v0.35.0 的配置类说明）

**说明**：

- E2M1 只有 8 个绝对值，所以 4 bit 浮点的解量化就是查一张 8 项的表（`nvfp4_emulation_utils.py` 的 `kE2M1ToFloat_handle`）再乘块的 scale；
- MXFP4 的解量化是 `表里的值 × 块的 scale`（`mxfp4_utils.py` 的 `dequantize_mxfp4_e8m0`）；NVFP4 是 `表里的值 × 块的 scale × 全局 scale`（`nvfp4_emulation_utils.py` 的 `dequantize_to_dtype`）；
- 这些格式和 W4A16 的差别在 kernel 里很大：块 scale 的排列方式是布局的一部分，每个 kernel 有自己的要求。例如 CUTLASS 和 FlashInfer 的 NVFP4 kernel 要的是源码里叫 swizzled 的顺序（`nvfp4_utils.py` 的 `swizzle_blockscale`）：scale 矩阵每 128 行、4 列为一组，组内先放第 0、32、64、96 行各 4 个，再放第 1、33、65、97 行，依次类推。

## 三、自己写一个最小实现

这一章把第二章的手算写成代码。第 1 到 5 节在 CPU 上用 PyTorch，看清一个低比特线性层由哪几段组成，不追求速度；第 6 到 9 节用 Triton 写一个 GPU 上的 W4A16 kernel，只解决真实 kernel 最难的一件事：解量化后的权重不落回显存。

先看 CPU 版里内存中的数据怎样一步步变，例子是第 3 节要跑的那一层（K = 256、N = 64、group_size 32，输入 4 个 token）：

![第三章的最小实现里，内存中的数据怎样一步步变](/img/in-post/low-bit-linear-layer-operators-memory-steps.svg)

- **跟着橙色的 8 个数走一遍**：它们是第二章手算过的那组权重，在 `w` 里是第 0 列竖着相邻的 8 个。除以 0.08 再加 8，变成 10、3、12……；这 8 个数拼成 `packed` 里的**一格** `C7F59C3A`；前向时再拆回来，减 8、乘 0.08，得到 0.16、−0.40、0.32……；
- 旁边第 1 列的 8 个数有自己的 scale 0.05，拼成 `packed` 的下一格。`scale` 的一格管同一列的 32 行，图里只画出前 8 行；
- 量化之后长期留下的只有绿色的两块：`packed` 和 `scale`，一共 10,240 字节，约是 fp32 权重的六分之一；
- 前向时又临时展开出两块 65,536 字节的灰色矩阵。CPU 版为了看清步骤这样写，GPU 版要去掉的正是它们。

### 1. 量化与打包

```python title="W4A16 最小实现：量化成 0..15 的存储值，再沿输入维打包"
import torch
import torch.nn.functional as F

BITS = 4
PACK = 32 // BITS      # 一个 int32 装 8 个 4 bit 数
BIAS = 8               # uint4b8：存的是 q + 8
MASK = (1 << BITS) - 1


def quantize_sym(w, group_size):
    """w 是 [K, N]（输入维在前），沿 K 每 group_size 个一组。"""
    K, N = w.shape
    # !ref qgroup
    g = w.reshape(K // group_size, group_size, N)
    # !ref qscale
    scale = torch.maximum(g.amax(dim=1) / 7, -g.amin(dim=1) / 8)
    q = torch.round(g / scale[:, None, :]).clamp(-8, 7)
    # !ref qbias
    u = (q + BIAS).to(torch.int32).reshape(K, N)
    return u, scale    # u: [K, N]；scale: [K // group_size, N]


def pack_along_k(u):
    """[K, N] -> [K // 8, N]：沿输入维每 8 个装进一个 int32。"""
    K, N = u.shape
    out = torch.zeros(K // PACK, N, dtype=torch.int32)
    for i in range(PACK):
        # !ref packshift
        out |= u[i::PACK, :] << (BITS * i)
    return out
```

**说明**：

- `//` 是 Python 的整除：`32 // 4` 得到整数 `8`；普通除法 `32 / 4` 得到浮点数 `8.0`，不能拿来当张量的形状。`K // group_size` 就是「K 行能分成几组」；
- [按组变形](#qgroup)：把 K 行切成 `K // group_size` 段，每段 `group_size` 行，之后的最大、最小值都在段内取；
- [scale](#qscale) 和第二章第 3 节的取法相同：最大值除以 7、最小值的相反数除以 8，取大的；
- [加偏置](#qbias)之后是 0 到 15 的存储值；
- [打包](#packshift)：`u[i::PACK, :]` 取出每 8 行里的第 i 行，左移 4i 位，按位或进结果。第二章的 `0xC7F59C3A` 就是这样拼出来的。vLLM 的 `pack_quantized_values_into_int32` 是同一种写法：

```python title="vllm/model_executor/layers/quantization/utils/quant_utils.py：pack_quantized_values_into_int32 的打包循环（v0.35.0，节选）"
pack_factor = 32 // wtype.size_bits
mask = (1 << wtype.size_bits) - 1
...
res = torch.zeros(new_shape_perm, dtype=torch.int32, device=w_q.device)
for i in range(pack_factor):
    res |= (w_q_perm[..., i::pack_factor] & mask) << wtype.size_bits * i
```

打包之后的张量形状是 `[K // 8, N]`。GPTQ checkpoint 的 `qweight` 就是这个布局：`qkv_proj` 的 `qweight` 是 $$(4096 \div 8,\ 6144) = (512,\ 6144)$$ 的 int32。

### 2. 前向：解包、乘 scale、矩阵乘

```python title="W4A16 最小实现：解包与前向"
def unpack_along_k(p):
    """[K // 8, N] -> [K, N]"""
    Kp, N = p.shape
    out = torch.zeros(Kp * PACK, N, dtype=torch.int32)
    for i in range(PACK):
        out[i::PACK, :] = (p >> (BITS * i)) & MASK
    return out


def w4a16_linear(x, packed, scale, group_size, unpack):
    """x 是 [M, K]，返回 [M, N]。unpack 是一个函数，由调用方传进来。"""
    # !ref fwd-unpack
    u = unpack(packed)                                       # [K, N]，0..15
    # !ref fwd-bias
    q = (u - BIAS).to(x.dtype)                               # -8..7
    # !ref fwd-scale
    w_hat = q * scale.repeat_interleave(group_size, dim=0)   # [K, N]
    # !ref fwd-mm
    return x @ w_hat
```

**说明**：

- **`unpack` 是当作参数传进来的函数**：第 3 节调用时传 `unpack_along_k`（只写函数名，不带括号），函数里的 `unpack(packed)` 执行的就是它。这样写，第 4 节换一种打包布局时只要传另一个解包函数，前向不用改；
- 四步依次是[解包](#fwd-unpack)、[减偏置](#fwd-bias)、[乘 scale](#fwd-scale)、[矩阵乘](#fwd-mm)；
- `repeat_interleave` 把每组的 scale 沿 K 重复 `group_size` 次，展开成和权重一样大。真实的 kernel 不展开：它知道「第 k 行属于第 `k // group_size` 组」，直接去读那一个 scale；
- 这个实现把整块权重解成了浮点矩阵 `w_hat` 再相乘，占用和未量化一样多的内存。**真实 kernel 的难点就在不这样做**：一小块一小块地读 int32，在寄存器里解包、乘 scale，直接参加乘加，解量化后的权重从不落到显存里。这部分见[《量化与融合 kernel——推理系统的其余部分》的「Weight-only 量化 GEMM（W4A16）」](/quantization-and-fused-kernels.html#三weight-only-量化-gemmw4a16)。

### 3. 和未量化的 `F.linear` 比

```python title="W4A16 最小实现：和未量化的 F.linear 比误差"
torch.manual_seed(0)
M, K, N, G = 4, 256, 64, 32
weight = torch.randn(N, K) * 0.05        # nn.Linear 的布局 [out, in]
x = torch.randn(M, K)
ref = F.linear(x, weight)                # 未量化的参考

w_kn = weight.t().contiguous()           # [K, N]
u, scale = quantize_sym(w_kn, G)
packed_a = pack_along_k(u)               # [K // 8, N]

out_a = w4a16_linear(x, packed_a, scale, G, unpack_along_k)
rel = (out_a - ref).abs().mean() / ref.abs().mean()
print("float32 权重字节 :", weight.numel() * 4)
print("布局 A 形状/字节 :", tuple(packed_a.shape), packed_a.numel() * 4)
print("scale 形状/字节  :", tuple(scale.shape), scale.numel() * 4)
print("与 F.linear 的平均相对误差:", round(rel.item(), 4))
```

```text title="w4a16_linear.py 的输出（PyTorch 2.2.2，CPU；节选：K=256、N=64 一段的前四行）"
float32 权重字节 : 65536
布局 A 形状/字节 : (32, 64) 8192
scale 形状/字节  : (8, 64) 2048
与 F.linear 的平均相对误差: 0.0889
```

**说明**：

- 形状和字节数可以直接算：float32 权重 $$64 \times 256 \times 4 = 65{,}536$$ 字节；打包后（输出里的「布局 A」，即沿输入维打包）是 `(32, 64)` 的 int32，$$32 \times 64 \times 4 = 8{,}192$$ 字节，正好八分之一；scale 是 `(8, 64)`，按 float32 存占 2,048 字节；
- 误差指标用的是「平均绝对误差 ÷ 参考值的平均绝对值」，和 vLLM 的 Marlin 测试用的 `compute_max_diff` 是同一个式子（第八章）；
- 这里的参考是**未量化**的权重，0.0889 这个误差里包含了量化本身的损失。测 kernel 时参考要换成**解量化后**的权重 `w_hat`：kernel 的职责是把量化后的权重算对，量化损失不归它管。

### 4. 同一份权重的两种打包布局

GPTQ checkpoint 沿输入维打包，`pack_along_k` 就是这样做的。同样的 4 bit 数也可以沿**输出维**打包。两种排法里，一个 int32 装的是不同的 8 个数：

![布局 A 与布局 B：一个 int32 里是哪 8 个权重](/img/in-post/low-bit-linear-layer-operators-layout-a-b.svg)

布局 B 的打包和解包，只是把上面代码里的下标从第一维换到第二维：

```python title="W4A16 最小实现：沿输出维打包的另一种布局"
def pack_along_n(u):
    """[K, N] -> [K, N // 8]：沿输出维每 8 个装进一个 int32。"""
    K, N = u.shape
    out = torch.zeros(K, N // PACK, dtype=torch.int32)
    for i in range(PACK):
        out |= u[:, i::PACK] << (BITS * i)
    return out


def unpack_along_n(p):
    K, Np = p.shape
    out = torch.zeros(K, Np * PACK, dtype=torch.int32)
    for i in range(PACK):
        out[:, i::PACK] = (p >> (BITS * i)) & MASK
    return out


packed_b = pack_along_n(u)               # [K, N // 8]
out_b = w4a16_linear(x, packed_b, scale, G, unpack_along_n)
print("布局 B 形状/字节 :", tuple(packed_b.shape), packed_b.numel() * 4)
print("A 与 B 输出逐位相同   :", torch.equal(out_a, out_b))

# 用错解包方式：把布局 B 的字节当成布局 A 来读
wrong = unpack_along_k(packed_b.reshape(K // PACK, N))
q = (wrong - BIAS).to(x.dtype)
out_wrong = x @ (q * scale.repeat_interleave(G, dim=0))
rel_wrong = (out_wrong - ref).abs().mean() / ref.abs().mean()
print("布局读错时的平均相对误差  :", round(rel_wrong.item(), 4))
```

```text title="w4a16_linear.py 的输出（PyTorch 2.2.2，CPU；节选：K=256、N=64 一段的后三行）"
布局 B 形状/字节 : (256, 8) 8192
A 与 B 输出逐位相同   : True
布局读错时的平均相对误差  : 1.3877
```

两种布局存的是同样的 $$K \times N$$ 个 4 bit 数，字节数相同，区别只在一个 int32 里的 8 个数是哪 8 个：

| | 布局 A：沿输入维打包 | 布局 B：沿输出维打包 |
|---|---|---|
| 张量形状 | `[K // 8, N]` | `[K, N // 8]` |
| 一个 int32 里的 8 个权重 | 同一个输出通道 n，输入位置 k 到 k+7 | 同一个输入位置 k，输出通道 n 到 n+7 |
| 读出它们后能直接算什么 | 一个输出通道的 8 项乘加 | 一个激活 x[k] 对 8 个输出通道的贡献 |
| v0.35.0 里谁用 | GPTQ checkpoint 的 `qweight` | `TritonW4A16LinearKernel` 重排后的 `qweight`；AWQ checkpoint 也沿输出维打包，但位序不同 |

表：同一份 4 bit 权重的两种打包布局

**说明**：

- 两种布局用各自的解包函数读，解出来的 `[K, N]` 整数矩阵完全相同，前向结果逐位相同；
- 把 B 的字节按 A 的方式读，不会报错，形状也对得上，算出来的是另一组权重：平均相对误差 1.3877，误差比参考输出本身的平均幅度还大。**布局错了没有任何运行时信号，只有结果是错的**；
- 一个 kernel 的内层循环是按某一种布局写死的：它一次读进一个 int32，假定里面的 8 个数是它要的那 8 个。所以解包函数不是可以独立替换的部件，**打包布局、重排函数、内层循环三者是一套**。

### 5. scaled_mm 的最小版

int8 的版本：

```python title="scaled_mm 最小实现：int8 的 W8A8"
def quant_int8(t, dim):
    """沿 dim 取绝对值最大值，每一行一个 scale。"""
    scale = t.abs().amax(dim=dim, keepdim=True) / 127
    q = torch.round(t / scale).clamp(-127, 127).to(torch.int32)
    return q, scale


def scaled_mm_int8(x_q, w_q, x_scale, w_scale):
    """x_q [M, K]、w_q [N, K] 是整数；x_scale [M, 1]、w_scale [N, 1]。"""
    # !ref int-acc
    acc = x_q @ w_q.t()
    # !ref int-scale
    return acc.to(torch.float32) * x_scale * w_scale.t()


w_q, w_s = quant_int8(weight, dim=1)     # 每个输出通道一个 scale
x_q, x_s = quant_int8(x, dim=1)          # 每个 token 一个 scale（动态）
out = scaled_mm_int8(x_q, w_q, x_s, w_s)
print("int8 W8A8 平均相对误差:", round(((out - ref).abs().mean() / ref.abs().mean()).item(), 4))
```

**说明**：

- [整数累加](#int-acc)用 int32，没有舍入误差。4 个 int8 的乘积之和在第二章是 13834，K 是几千时也远在 int32 范围内；
- [乘两个 scale](#int-scale)：`x_scale` 是 `[M, 1]`，对每一行（每个 token）乘一个数；`w_scale.t()` 是 `[1, N]`，对每一列（每个输出通道）乘一个数。在真实 kernel 里这一步发生在矩阵乘之后、把结果写回显存之前，也就是第二章说的 epilogue；
- 激活的量化（`quant_int8(x, dim=1)`）是每次前向都要做的一步，在 vLLM 里是一个单独的算子 `scaled_int8_quant`，线性层 kernel 的 `apply_weights` 先调它再调矩阵乘。

FP8 的版本只把「取整成 int8」换成「舍入到最近的 E4M3 数」。E4M3 一共 127 个非负的可表示数，直接列成一张表：

```python title="scaled_mm 最小实现：FP8 E4M3 的 W8A8"
def e4m3_table():
    """E4M3 能表示的全部非负数，升序。4 位指数（偏置 7）、3 位尾数。"""
    vals = []
    for e in range(16):
        for m in range(8):
            if e == 15 and m == 7:
                continue                         # 这个编码是 NaN
            if e == 0:
                vals.append(m / 8 * 2.0**-6)     # 次正规数
            else:
                vals.append((1 + m / 8) * 2.0 ** (e - 7))
    return torch.tensor(vals)


E4M3 = e4m3_table()                              # 127 个数，最大 448


def round_to_e4m3(t):
    a = t.abs().clamp(max=E4M3[-1].item())
    hi = torch.bucketize(a, E4M3).clamp(max=len(E4M3) - 1)
    lo = (hi - 1).clamp(min=0)
    pick_hi = (E4M3[hi] - a) < (a - E4M3[lo])
    return torch.where(pick_hi, E4M3[hi], E4M3[lo]) * t.sign()


def quant_fp8(t):
    scale = t.abs().max() / 448                  # 整个张量一个 scale
    return round_to_e4m3(t / scale), scale


def scaled_mm_fp8(x_q, w_q, x_scale, w_scale):
    return (x_q @ w_q.t()) * x_scale * w_scale


w_f, w_fs = quant_fp8(weight)                    # 整个权重一个 scale
x_f, x_fs = quant_fp8(x)                         # 整个激活一个 scale
out = scaled_mm_fp8(x_f, w_f, x_fs, w_fs)
print("fp8  W8A8 平均相对误差:", round(((out - ref).abs().mean() / ref.abs().mean()).item(), 4))
print("E4M3 表项数 / 最大值  :", len(E4M3), E4M3[-1].item())
```

`weight`、`x`、`ref` 和第 3 节是同一组（K = 256、N = 64，随机种子 0）。两段的输出：

```text title="scaled_mm.py 的输出（PyTorch 2.2.2，CPU；节选：K=256、N=64 一段）"
int8 W8A8 平均相对误差: 0.0104
fp8  W8A8 平均相对误差: 0.0383
E4M3 表项数 / 最大值  : 127 448.0
```

**说明**：

- 表有 127 项，最后一项是 $$(1 + 6/8) \times 2^{8} = 448$$，和第二章第 7 节一致；
- 这一层上 int8 的误差是 0.0104，FP8 是 0.0383。这组权重和激活都是大小相近的随机数，换成有异常值的激活，结论会反过来，第五章第 3 节用这两个函数再比一次；
- `round_to_e4m3` 返回的仍是 float32，只是每个值都落在表里。真实的 FP8 张量每个元素只占 1 字节，scaled_mm kernel 直接把这些字节交给 Tensor Core；
- 和 W4A16 不同，FP8 的权重**不需要解包**：一个字节就是一个数。所以 FP8 kernel 的重排通常只是转置和补齐（第四章第 8 节），布局上的讲究少得多。

### 6. Triton 版（一）：为什么要边读边解包

第 2 节的 `w4a16_linear` 先把整块权重解成浮点矩阵 `w_hat`，再做矩阵乘。GPU 上这样做，量化就白做了。下面四节写一个四十多行的 [Triton](# "tip: 用 Python 写 GPU kernel 的 DSL，以块为单位编程，运行时编译成 PTX 或 AMD 的机器码。") kernel：权重在显存里一直是第 1 节打包出来的 int32（布局 A，`[K // 8, N]`），kernel 每次只读一小块 int32，在寄存器里解包、减偏置、乘 scale，然后马上参加矩阵乘。

线性层在 decode 时 M 很小，每一步仍要把整块权重从显存读一遍，时间花在读权重上（第五章第 1 节算这笔账）。拿 `qkv_proj`（K = 4096、N = 6144、group_size 128）比三种做法一步要搬的字节：

![三种做法一步要搬的权重字节（qkv_proj，M 很小时激活只有几 KB，忽略）](/img/in-post/low-bit-linear-layer-operators-bytes.svg)

**说明**：

- int32 是 $$4096 \div 8 \times 6144 \times 4 = 12{,}582{,}912$$ 字节；scale 是 $$32 \times 6144 \times 2 = 393{,}216$$ 字节；bf16 的 `w_hat` 是 $$4096 \times 6144 \times 2 = 50{,}331{,}648$$ 字节；
- 先解包的做法比不量化还多搬一倍多：`w_hat` 写一次、读一次。4 bit 省下的只有「从显存读的字节」，解包后的权重一旦落回显存，这部分就又回来了；
- 边读边解包时，搬的字节约为 bf16 的四分之一；多出来的是寄存器里每个权重的几条整数和浮点指令（移位、掩码、减法、乘 scale）。

### 7. Triton 版（二）：一轮 K 循环做什么

下面把矩阵缩小到能手算，点「下一步」看两轮循环。第 0 列前 8 个权重就是第二章的那一组：

{% include anim.html name="low-bit-linear-layer-operators-k-loop" title="W4A16 kernel 的两轮 K 循环：读 int32、解包、乘 scale、累加" %}

**说明**：

- 灰底的 `qweight`、`scales`、`x` 一直在显存里，从头到尾不变；解出来的 `u` 和 `w` 只活在这一轮的寄存器里，下一轮就被覆盖；
- 真实尺寸下 `BLOCK_K` = 32，一轮要读 4 行 int32；N 方向也只处理一块。处理输出 `y` 的一个 `[BLOCK_M, BLOCK_N]` 块的，叫一个 [program](# "tip: Triton 里一次 kernel 启动由许多 program 组成，每个 program 对应 CUDA 的一个线程块，处理输出的一块。")。

一轮里一个 `BLOCK_K = 32` 的 K 块怎样落到 int32 上：

| K 块里的行 k（相对 `k0`） | 读 `qweight` 的第几行 | 取 int32 的哪几位 | 用哪一行 scale |
|---|---|---|---|
| 0 到 7 | `k0 // 8` | 第 0–3、4–7、…、28–31 位，依次 | `k0 // group_size` |
| 8 到 15 | `k0 // 8 + 1` | 同上 | 同上 |
| 16 到 23 | `k0 // 8 + 2` | 同上 | 同上 |
| 24 到 31 | `k0 // 8 + 3` | 同上 | 同上 |

表：`BLOCK_K = 32` 时一个 K 块的 32 行在 `qweight` 和 `scales` 里的位置（`group_size` 是 `BLOCK_K` 的整数倍）

完整代码（[`tl.program_id`、`tl.arange`、`tl.load` 的掩码](/triton-block-level-programming.html#2-四个原语program_idarangeloadstoremask)和 [`tl.dot` 的分块矩阵乘](/triton-block-level-programming.html#3-matmultldot-与-l2-swizzle)见《GPU Kernel 工程》系列）：

```python title="triton_w4a16.py：W4A16 GEMM kernel 与启动函数"
import torch
import triton
import triton.language as tl


@triton.jit
def w4a16_gemm_kernel(x_ptr, qw_ptr, s_ptr, y_ptr, M, N, K,
                      stride_xm, stride_qk, stride_sk, stride_ym,
                      GROUP_SIZE: tl.constexpr, BLOCK_M: tl.constexpr,
                      BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # !ref tw-pid +1
    pid_m = tl.program_id(0)                     # 第几个 M 块
    pid_n = tl.program_id(1)                     # 第几个 N 块
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    # !ref tw-mask +1
    m_mask = offs_m < M                          # decode 时 M 只有 1..4，其余行是补的
    n_mask = offs_n < N                          # 最后一个 N 块可能不满
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # !ref tw-loop
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        # !ref tw-x +1
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)                     # [BLOCK_M, BLOCK_K] fp16
        # !ref tw-packed +1
        packed = tl.load(qw_ptr + (offs_k // 8)[:, None] * stride_qk + offs_n[None, :],
                         mask=n_mask[None, :], other=0)                  # [BLOCK_K, BLOCK_N] int32
        # !ref tw-unpack
        u = (packed >> ((offs_k % 8) * 4)[:, None]) & 0xF              # 第 k 行取第 k % 8 个 4 bit
        # !ref tw-scale +1
        s = tl.load(s_ptr + (k0 // GROUP_SIZE) * stride_sk + offs_n,
                    mask=n_mask, other=0.0)                              # 本组的一行 scale [BLOCK_N]
        # !ref tw-deq
        w = (u - 8).to(tl.float16) * s[None, :]                           # 减偏置、乘 scale
        # !ref tw-dot
        acc += tl.dot(x, w)                                               # fp16 × fp16，fp32 累加
    # !ref tw-store +1
    tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
             acc.to(y_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


def w4a16_triton(x, qweight, scales, group_size, BLOCK_M=16, BLOCK_N=32, BLOCK_K=32):
    """x: [M, K] fp16；qweight: [K // 8, N] int32；scales: [K // group_size, N] fp16。"""
    M, K = x.shape
    N = qweight.shape[1]
    assert qweight.shape[0] * 8 == K and K % group_size == 0
    # !ref tw-assert
    assert group_size % BLOCK_K == 0, "一个 K 块必须落在同一组里，才能只读一行 scale"
    assert x.is_contiguous() and qweight.is_contiguous() and scales.is_contiguous()
    y = torch.empty(M, N, dtype=x.dtype, device=x.device)
    # !ref tw-grid
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    w4a16_gemm_kernel[grid](x, qweight, scales, y, M, N, K,
                            x.stride(0), qweight.stride(0), scales.stride(0), y.stride(0),
                            GROUP_SIZE=group_size, BLOCK_M=BLOCK_M,
                            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
    return y
```

**说明**：

- **program 与 grid**：一个 program 由[两个下标](#tw-pid)定位，[grid](#tw-grid) 按 M、N 两个方向各切成块。`BLOCK_M`、`BLOCK_N`、`BLOCK_K` 是 `tl.constexpr`，编译时定死，`tl.arange` 要求它们是 2 的幂；
- **指针怎么算**：`x`、`qweight`、`scales` 的最后一维都是连续的，所以每个张量只传一个步长。[读激活](#tw-x)是 `x_ptr + 行号 × stride_xm + 列号`，一次得到一个二维的指针块；[读 int32](#tw-packed) 的行号是 `offs_k // 8`：K 块里相邻的 8 行指向 `qweight` 的同一行，同一个 int32 被读了 8 次；
- **掩码管什么**：[`m_mask`](#tw-mask) 盖住 M 方向补出来的行，decode 时 16 行里只有 1 到 4 行是真的，其余读成 0、不写回；`n_mask` 盖住最后一个 N 块里超出 N 的列。K 方向不需要掩码：启动函数保证 K 是 `BLOCK_K` 的整数倍；
- **解包**：[`u`](#tw-unpack) 这一行对应 CPU 参考的 [`unpack`](#fwd-unpack)，只是每次只解 `[BLOCK_K, BLOCK_N]` 个。int32 的右移是算术右移，最高 4 位是 8 到 15 时会带出符号位，`& 0xF` 把它们清掉；
- **减偏置、乘 scale**：[`w`](#tw-deq) 对应 CPU 参考的[减偏置](#fwd-bias)和[乘 scale](#fwd-scale)。[scale 只读一行](#tw-scale)：本轮的 K 块整个落在第 `k0 // group_size` 组里，这就是[启动函数里那条断言](#tw-assert)；
- **矩阵乘与累加精度**：[`tl.dot`](#tw-dot) 对应 CPU 参考的[矩阵乘](#fwd-mm)。两个操作数是 fp16，结果默认是 fp32，`acc` 也是 fp32，整个 K 循环在 fp32 里累加，[写回](#tw-store)时才转成输出的 fp16。

### 8. Triton 版（三）：解包放在哪一层循环，K 块为什么不能跨组

**解包放在哪一层循环**。可选的位置有三处：

1. 放在 kernel 之外：就是第 2 节的做法，`w_hat` 落回显存，第 6 节的图算过，比不量化还多搬字节；
2. 放在 program 开头、K 循环之前：一个 program 要先解出 `[K, BLOCK_N]` 的整列权重。`qkv_proj` 的 K 是 4096，`BLOCK_N = 32` 时是 $$4096 \times 32 \times 2 = 262{,}144$$ 字节，放不进一个 SM 的共享内存（H100 每个 SM 最多 228 KB），更放不进寄存器；
3. 放在 [K 循环](#tw-loop)里、`tl.load` 之后、`tl.dot` 之前：每轮只解 `[BLOCK_K, BLOCK_N]` 个，`BLOCK_K = BLOCK_N = 32` 时是 1024 个 fp16，2 KB。第 7 节的 kernel 选这一处。

第三种也有代价：M 大到要切成几个 M 块时，每个 M 块的 program 都把同一块 int32 读一遍、解一遍。所以 M 大时 `BLOCK_M` 要取大，vLLM 的 Triton W4A16 在 CUDA 上 M 不超过 32 时取 32，超过 64 时取 128（`mixed_precision/triton_w4a16.py:243–249`）。

**group_size 与 BLOCK_K 的约束**。kernel 每轮只读一行 scale，前提是一个 K 块不跨组，即 `group_size % BLOCK_K == 0`：

![一个 K 块跨两组时，后一半用错 scale（画出 K 的前 128 行）](/img/in-post/low-bit-linear-layer-operators-block-vs-group.svg)

**说明**：

- 中间那种情况举个数：第 0 组的 scale 是 0.08、第 1 组是 0.02，第 32 行的 q = 5，正确的权重是 $$5 \times 0.02 = 0.10$$，kernel 却算成 $$5 \times 0.08 = 0.40$$。形状都对，不会报错；
- vLLM 的 Triton W4A16 遇到这种情况把 `BLOCK_K` 缩成 `group_size`，就是图里右边的做法（`mixed_precision/triton_w4a16.py:251–257`）；
- 下限来自 `tl.dot`：Triton 3.8 在 NVIDIA 上要求 16 bit 操作数的 K 维至少 16（`third_party/nvidia/backend/compiler.py:25–33`），所以 `BLOCK_K` 至少 16，`group_size` 也至少 16。按通道量化（`group_size` = −1）时把整个 K 当一组传进去即可。

### 9. Triton 版（四）：和 CPU 参考对拍

对拍用第 1、2 节的函数生成权重和参考结果，覆盖 decode 的小 M、K 跨多组、N 不是 `BLOCK_N` 的整数倍：

```python title="triton_w4a16.py：和 w4a16_linear.py 对拍"
from w4a16_linear import pack_along_k, quantize_sym, unpack_along_k, w4a16_linear

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def check(name, M, K, N, G, BLOCK_K=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(K, N, generator=g) * 0.05          # [K, N]，输入维在前
    x = torch.randn(M, K, generator=g)
    u, scale = quantize_sym(w, G)                      # 第三章第 1 节
    qweight = pack_along_k(u)                          # [K // 8, N]，布局 A
    x16, s16 = x.half(), scale.half()
    # 参考：CPU 上整块解包成 w_hat 再相乘（第三章第 2 节），输入用同样舍入到 fp16 的 x、scale
    # !ref tw-ref
    ref = w4a16_linear(x16.float(), qweight, s16.float(), G, unpack_along_k)
    y = w4a16_triton(x16.to(DEVICE), qweight.to(DEVICE), s16.to(DEVICE), G,
                     BLOCK_K=BLOCK_K).float().cpu()
    err = (y - ref).abs().max().item()
    ok = torch.allclose(y, ref, rtol=1e-2, atol=1e-2)
    ...                                                # 打印形状、组数、最大绝对误差和 ok


print(f"device = {DEVICE}")
check("decode，M=1", M=1, K=256, N=72, G=32)
check("decode，M=4，一组跨两个 K 块", M=4, K=256, N=72, G=64)
check("M=3，K 块比一组小", M=3, K=128, N=40, G=128, BLOCK_K=16)
check("M=20，跨两个 M 块", M=20, K=192, N=64, G=32)
```

没有 NVIDIA 显卡时用 Triton 的解释器跑：`TRITON_INTERPRET=1 python triton_w4a16.py`。解释器在 CPU 上逐个 program 执行 kernel，`tl.dot` 用 NumPy 的矩阵乘代替，所以这四组尺寸都取得很小。

```text title="triton_w4a16.py 在 TRITON_INTERPRET=1 下的输出（PyTorch 2.14.0 CPU、Triton 3.9.0）"
device = cpu
decode，M=1: M=1、K=256、N=72、group_size=32、BLOCK_K=32，K 方向 8 组，N 方向 3 块（最后一块 8 列）
  最大绝对误差 4.50e-04，allclose(rtol=1e-2, atol=1e-2): True
decode，M=4，一组跨两个 K 块: M=4、K=256、N=72、group_size=64、BLOCK_K=32，K 方向 4 组，N 方向 3 块（最后一块 8 列）
  最大绝对误差 5.64e-04，allclose(rtol=1e-2, atol=1e-2): True
M=3，K 块比一组小: M=3、K=128、N=40、group_size=128、BLOCK_K=16，K 方向 1 组，N 方向 2 块（最后一块 8 列）
  最大绝对误差 4.69e-04，allclose(rtol=1e-2, atol=1e-2): True
M=20，跨两个 M 块: M=20、K=192、N=64、group_size=32、BLOCK_K=32，K 方向 6 组，N 方向 2 块（最后一块 32 列）
  最大绝对误差 8.33e-04，allclose(rtol=1e-2, atol=1e-2): True
```

**说明**：

- 四组覆盖的边界：N = 72、40 都不是 `BLOCK_N` = 32 的整数倍，最后一块只有 8 列；K = 256、group_size 32 时 K 方向 8 组；group_size 64、`BLOCK_K` 32 时一组跨两个 K 块；M = 20 时 M 方向两个块，第二块只有 4 行；
- [参考](#tw-ref)用的是第 2 节的 `w4a16_linear`，输入是同样舍入到 fp16 的 `x` 和 scale，所以差别只来自 kernel 里 fp16 的 `q × scale`、fp16 的输出和累加顺序，容忍度取 1e-2。和第 3 节一样，测 kernel 时参考是解量化后的权重，不是未量化的权重。

## 四、现有实现的做法

第三章的 kernel 直接读 checkpoint 的布局。vLLM 里的 kernel 几乎都先把权重重排成自己要的布局。本章先看重排发生在什么时候（第 1 节），再逐个看每个 kernel 排成什么样（第 2 到 10 节），最后并排对照（第 11、12 节）。

### 1. 选 kernel、重排、前向：三个时间点

![一层 qkv_proj 的参数在四个时刻是什么样（以 Marlin 为例）](/img/in-post/low-bit-linear-layer-operators-layer-states.svg)

一个线性层 kernel 在 vLLM 里是一个 Python 类，要实现的就是图底部那几个方法。本章反复用到它们：

| 方法 | 回答什么或做什么 | 什么时候调 |
|---|---|---|
| `is_supported` | 这台机器能不能跑：平台、GPU 是哪一代、包装了没有 | 选 kernel 时 |
| `can_implement` | 这一层能不能做：权重类型、激活类型、group_size、形状 | 选 kernel 时 |
| `process_weights_after_loading` | 把 checkpoint 布局的权重换成自己的布局 | 权重读完后，每层一次 |
| `apply_weights` | 调真正的 kernel，算出输出 | 每次前向 |

表：线性层 kernel 的四个方法

这些方法由谁调、按什么顺序调：

```mermaid
%% 图：一个 GPTQ 线性层从构造到前向：选 kernel、重排权重、调 kernel 的三个时间点
sequenceDiagram
    participant LD as 模型加载器
    participant LY as 线性层（LinearBase 的子类）
    participant QM as 量化方法类（AutoGPTQLinearMethod）
    participant SEL as choose_mp_linear_kernel
    participant KN as kernel（如 MarlinLinearKernel）
    Note over LD,KN: ① 构造层时选 kernel（权重还没读）
    LD->>LY: 构造模型，逐层 __init__
    LY->>QM: create_weights(layer, 形状, dtype)
    QM->>SEL: choose_mp_linear_kernel(MPLinearLayerConfig)
    SEL->>KN: is_supported() 与 can_implement(config)
    SEL-->>QM: 返回选中的 kernel 类
    QM->>LY: 登记 checkpoint 布局的空参数
    QM->>KN: 实例化，记下参数名 qweight、scales、qzeros
    Note over LD,KN: ② 加载后重排权重（只做一次）
    LD->>LY: 把 checkpoint 的张量读进参数
    LD->>QM: process_weights_after_loading(layer)
    QM->>KN: process_weights_after_loading(layer)
    KN->>LY: 把参数换成 kernel 布局
    Note over LD,KN: ③ 每次前向调 kernel
    LY->>QM: apply(layer, x, bias)
    QM->>KN: apply_weights(layer, x, bias)
    KN-->>LY: 输出
```

**说明**：

- **① 发生在权重读进来之前**：选择只看形状、类型、group_size 这些配置，不看权重的数值，所以构造层的时候就能做；
- **② 是不可逆的一步**：`process_weights_after_loading` 之后，层上的参数是 kernel 的布局，checkpoint 的布局不在显存里了；
- **③ 里没有任何选择**：`apply` 直接转给构造时存下的 kernel 实例；
- 三个调用点分别在 `vllm/model_executor/layers/linear.py`（各线性层的 `__init__` 调 `self.quant_method.create_weights`，`forward` 调 `self.quant_method.apply`）和 `vllm/model_executor/model_loader/utils.py`（`process_weights_after_loading` 遍历所有带 `quant_method` 的模块）。

### 2. kernel 的四种来源

vLLM v0.35.0 把线性层的 kernel 放在 `vllm/model_executor/kernels/linear/` 下，按格式分目录，全部文件列在[附录第 3 节](#3-kernelslinear-的目录)。目录里的 Python 类是**包装**：它实现上一节那四个方法，真正的 kernel 在别处。kernel 有四种来源：

| 来源 | 例子 | kernel 在哪 |
|---|---|---|
| vLLM 自己的 CUDA / C++ 源码 | Marlin、Machete、ExLlama、[CUTLASS](# "tip: NVIDIA 的 C++ 模板库，用来写 Tensor Core 上的高性能 GEMM 与卷积 kernel。") scaled_mm、CPU WNA16 | `csrc/quantization/` 与 `csrc/cpu/` |
| 写在 Python 文件里的 Triton kernel | `TritonW4A16LinearKernel` | `mixed_precision/triton_w4a16.py` 里的 `triton_w4a16_gemm_kernel` |
| PyTorch 自带的算子 | `torch._scaled_mm`、`torch.ops.aten._dyn_quant_matmul_4bit` | PyTorch |
| 外部包 | FlashInfer、DeepGEMM、Conch、[Humming](# "tip: PyPI 包 humming-kernels（导入名 humming）里的一组量化 GEMM kernel，v0.35.0 的 CUDA 依赖钉了 0.1.20。本章第 10 节讲它。")、AMD 的 AITER | 各自的 Python 包，没装就不可用 |

表：线性层 kernel 的四种来源

下面对每个实现回答三个问题：它要求权重排成什么布局、kernel 在哪、适用什么硬件和格式。

### 3. Marlin：按 Tensor Core 的线程分工重排

`MarlinLinearKernel` 是 NVIDIA GPU 上适用面最广的 W4A16 kernel：`get_min_capability` 返回 75，从 Turing（T4）起都能用。kernel 源码在 `csrc/quantization/marlin/`（`marlin.cu`、`marlin_template.h`），重排在 `gptq_marlin_repack.cu`。

**Marlin 要的布局**：先看 Tensor Core 怎么用权重。它的一条矩阵乘指令由一个 [warp](# "tip: GPU 上一起执行同一条指令的 32 个线程。")（32 个线程）共同执行，每个线程在自己的寄存器里持有矩阵的固定几个元素。Marlin 让每个线程从显存读进来的那一个 int32 里，正好就是它自己要持有的 8 个权重：

![Marlin 的一个 tile：两个线程各拿哪 8 个权重（按 gptq_marlin_repack.cu 推出）](/img/in-post/low-bit-linear-layer-operators-marlin-tile.svg)

**说明**：

- 权重按 16（输入维）× 64（输出维）切成 tile，每个 tile 由 4 个 warp 分；
- 对照第三章的布局 A：GPTQ checkpoint 里一个 int32 是同一列的 8 个相邻位置；这里是两列、四个不相邻的位置。**4 bit 数还是那些，字节数也一样，顺序完全不同**；
- 8 个数在 int32 里还是交错放的（先第 0、8 行，再第 1、9 行），为的是 kernel 里解包能少用几条指令，见[《量化与融合 kernel——推理系统的其余部分》的「INT4 打包与 magic number 反量化」](/quantization-and-fused-kernels.html#4-int4-打包与magic-number反量化)。

图里的位置来自重排函数的这一段：

```cpp title="csrc/quantization/marlin/gptq_marlin_repack.cu：一个线程从 tile 里取 8 个数拼成一个 int32（v0.35.0，节选）"
auto warp_id = threadIdx.x / 32;
auto th_id = threadIdx.x % 32;
...
int tc_col = th_id / 4;
int tc_row = (th_id % 4) * 2;

constexpr int tc_offsets[4] = {0, 1, 8, 9};

// !ref m-curn
int cur_n = warp_id * 16 + tc_col;
...
for (int i = 0; i < 4; i++) {
  // !ref m-elem
  int cur_elem = tc_row + tc_offsets[i];
  int cur_int = cur_elem / pack_factor;
  int cur_pos = cur_elem % pack_factor;

  vals[i] = (b1_vals[cur_int] >> (cur_pos * num_bits)) & mask;
  vals[4 + i] = (b2_vals[cur_int] >> (cur_pos * num_bits)) & mask;
}
...
if constexpr (num_bits == 4) {
  // !ref m-idx
  int pack_idx[8] = {0, 2, 4, 6, 1, 3, 5, 7};

  uint32_t res = 0;
  for (int i = 0; i < 8; i++) {
    res |= vals[pack_idx[i]] << (i * 4);
  }

  // !ref m-out
  out_ptr[out_offset + th_id * 4 + warp_id] = res;
```

**说明**：

- [`cur_n`](#m-curn)：warp 号决定在 64 列里的哪 16 列，`tc_col` 决定其中哪一列；`b1_vals` 读第 `cur_n` 列，`b2_vals` 读第 `cur_n + 8` 列；
- [`cur_elem`](#m-elem)：每个线程取 `tc_row`、`tc_row + 1`、`tc_row + 8`、`tc_row + 9` 四个输入位置。图里 5 号线程的 `tc_row` 是 $$(5 \bmod 4) \times 2 = 2$$，所以是 2、3、10、11；
- [`pack_idx`](#m-idx) 决定 8 个数的交错顺序；
- [写出位置](#m-out)是 `th_id * 4 + warp_id`：warp 2 的 5 号线程写到第 $$5 \times 4 + 2 = 22$$ 个。

`process_weights_after_loading` 做四件事：

```python title="vllm/model_executor/kernels/linear/mixed_precision/marlin.py：MarlinLinearKernel.process_weights_after_loading（v0.35.0，节选）"
size_k, size_n = c.partition_weight_shape
# !ref m-pad
padded_n, padded_k = marlin_padded_nk(size_n, size_k, c.group_size)
...
def transform_w_q(x):
    assert isinstance(x, BasevLLMParameter)
    permute_param_layout_(x, input_dim=0, output_dim=1, packed_dim=0)
    # !ref m-repack +7
    x.data = ops.gptq_marlin_repack(
        marlin_pad_qweight(
            x.data.contiguous(), size_n, size_k, padded_n, padded_k
        ),
        size_k=padded_k,
        size_n=padded_n,
        num_bits=c.weight_type.size_bits,
    )
    return x

def transform_w_s(x):
    assert isinstance(x, BasevLLMParameter)
    permute_param_layout_(x, input_dim=0, output_dim=1)
    # !ref m-scales
    x.data = marlin_permute_scales(
        marlin_pad_scales(...),
        size_k=padded_k,
        size_n=padded_n,
        group_size=c.group_size,
    )
    return x

if c.zero_points:
    ...
else:
    # Marlin takes an empty zp; a loaded unused one keeps its data.
    self._retire_unused_zp(layer)
    self.w_zp_name = "w_zp"
    # !ref m-zp
    replace_parameter(layer, self.w_zp_name, marlin_make_empty(device))
self._transform_param(layer, self.w_q_name, transform_w_q)
self._transform_param(layer, self.w_s_name, transform_w_s)
```

**说明**：

- [补齐](#m-pad)：Marlin 的 GEMM 要求形状满足「N 是 64 的倍数且 K 是 128 的倍数」或「N 是 128 的倍数且 K 是 64 的倍数」之一。不满足的形状由 `marlin_padded_nk` 补零到最近的一种，之后每次前向要给激活补零、把输出多出来的列切掉，vLLM 会打一条告警说性能可能下降；
- [重排权重](#m-repack)：`gptq_marlin_repack` 是一个 CUDA kernel，输出形状是 `[K // 16, N * 16 // 8]`。`qkv_proj` 从 `(512, 6144)` 变成 `(256, 12288)`，字节数不变；
- [重排 scale](#m-scales)：`marlin_permute_scales` 把每 64 个输出通道的 scale（分组量化时）按一张固定的置换表换序，让 kernel 里各线程读 scale 的顺序和读权重的顺序一致。**换 kernel 不只是重排权重，scale 也要跟着重排**；
- [zero point](#m-zp)：对称量化不需要 zero point，但 kernel 的入口要求这个参数存在，于是挂一个长度为 0 的空张量。

Marlin 的适用范围写在 `can_implement` 里：

| 检查 | 条件 |
|---|---|
| 平台 | 只在 CUDA 上（源码注释：Marlin 用了内联 PTX，只能配 NVIDIA） |
| 激活 | 不能是 8 bit 类型 |
| 权重类型 | 无 zero point：`uint4b8`、`uint8b128`、`float8_e4m3fn`、`float4_e2m1f`；有 zero point：`uint4` |
| group_size | −1、32、64、128 |
| 张量并行下的分组 | 每张卡的输入维要能被 group_size 整除（一个组不能跨两张卡，补零修不了） |

表：MarlinLinearKernel.can_implement 的条件（v0.35.0）

权重类型一行里有 FP8 和 FP4：Marlin 的模板也能处理权重是 FP8、FP4 而激活是 16 bit 的情况，所以 `scaled_mm/`、`mxfp4/`、`mxfp8/`、`nvfp4/` 下各有一个 Marlin 的包装类。Marlin 的线程分工、流水线与内层循环见[《量化与融合 kernel——推理系统的其余部分》的「Marlin 的结构」](/quantization-and-fused-kernels.html#3-marlin-的结构)。

### 4. Machete：为 Hopper 预打包

`MacheteLinearKernel` 是基于 CUTLASS 的 W4A16 kernel，源码在 `csrc/quantization/machete/`。它的 Readme 说明了思路：把权重预先打包成更贴近 Tensor Core 布局的样子，使读权重时能用更宽的共享内存加载；并且因为基于 CUTLASS 的模板，新的类型组合比 Marlin 容易加。

#### 4.1 按 64 × 128 的块收拢

![Machete 的预打包：按 64 × 128 的块收拢，块内按线程排](/img/in-post/low-bit-linear-layer-operators-machete-prepack.svg)

**说明**：

- **一块对应一次搬运和一组指令**：Machete 每次把几个整块从显存搬进共享内存，再由 256 个线程一起算。重排之后一块是一段连续的地址；
- **一个线程的数也连在一起**：它要的 32 个 4 bit 数正好 16 字节，一条指令读完。源码注释（`machete_prepacked_layout.cuh`）说明块的大小就是这样定出来的；
- 32 个数里面，每 8 个还按[第 5 节](#5-exllama最小的重排)的交错顺序放，解包时少用指令。

#### 4.2 重排函数

```python title="vllm/model_executor/kernels/linear/mixed_precision/machete.py：MacheteLinearKernel.process_weights_after_loading（v0.35.0，节选）"
def transform_w_q(x):
    assert isinstance(x, BasevLLMParameter)
    permute_param_layout_(x, input_dim=0, output_dim=1, packed_dim=0)
    # !ref mc-prepack +5
    x.data = ops.machete_prepack_B(
        x.data.t().contiguous().t(),
        a_type=c.act_type,
        b_type=c.weight_type,
        group_scales_type=c.act_type,
    )
    return x

def transform_w_zp(x):
    ...
    x_unpacked = unpack_quantized_values_into_int32(
        x.data, c.weight_type, packed_dim=1
    )
    w_s = getattr(layer, self.w_s_name).data
    # pre-apply scales to zero-points
    # !ref mc-zp
    x.data = (-1.0 * w_s * (x_unpacked.to(w_s.dtype))).contiguous()
    return x
```

**说明**：

- [预打包](#mc-prepack)由 CUDA 侧的 `machete_prepack_B` 完成，输出张量的形状和输入相同，元素顺序是上图下面那一行。分块大小是 `MACHETE_PREPACKED_BLOCK_SHAPE = [64, 128]`，所以 `can_implement` 要求输入维是 64 的倍数、输出维是 128 的倍数；
- 预打包的参数里有激活类型 `a_type`：**同一份权重，为 bf16 激活和为 fp16 激活打包出来的结果可以不同**。布局不只取决于权重格式，还取决于 kernel 打算怎样用它；
- [zero point 预乘 scale](#mc-zp)：Machete 算的是 $$u \times s - z \times s$$，先乘 scale 再减，这样能用一条乘加指令。于是它在加载时把 zero point 解包成浮点、乘上 scale 和 −1 存起来：第二章第 5 节的 z = 3、s = 0.04，存下来的是 −0.12，前向算 $$u \times 0.04 + (-0.12)$$。这又是一个「显存里的参数属于这个 kernel」的例子：别的 kernel 要的是整数的 zero point。

#### 4.3 适用范围

| 检查 | 条件 |
|---|---|
| 平台 | CUDA，且 CC **正好是 90**（`is_device_capability(90)`） |
| 权重类型 | 无 zero point：`uint4b8`、`uint8b128`；有 zero point：`uint4`、`uint8` |
| group_size | 激活是 bf16 / fp16 时 −1、64、128；其他激活类型 −1、128 |
| 形状 | 输入维是 64 的倍数，输出维是 128 的倍数 |

表：MacheteLinearKernel.can_implement 的条件（v0.35.0）

`get_min_capability` 返回 90 只给了下限，「只在 Hopper 上」这个上限写在 `can_implement` 里。Blackwell（100）比 Hopper 新，却用不了 Machete。

### 5. ExLlama：最小的重排

`ExllamaLinearKernel` 包的是 `csrc/quantization/gptq/q_gemm.cu`，文件头注明改编自 ExLlamaV2 和 GPTQ-for-LLaMa 两个项目。它的重排只有一次原地换序，形状不变，每个 int32 内部的 8 个数换个位置：

![交错排列：相邻两个数分到高、低 16 位的同一位置](/img/in-post/low-bit-linear-layer-operators-interleave.svg)

**说明**：

- **为什么要交错**：第 0、1 个数分别落在低、高 16 位的最低 4 位，一次按位与就能同时取出，再拼上固定的指数位，直接得到两个 fp16。fp16 在 1024 到 2048 之间正好每格相差 1，所以 1024 + 10 就是把 10 写进尾数；
- **按原来的顺序放就做不到**：相邻两个数挨着，取出来都在同一个 16 位里，还要各自移位；
- **这个顺序很常见**：Marlin 重排时的 `pack_idx`、Machete 给 16 bit 激活用的交错布局，还有 AWQ checkpoint 自己的位序，都是图里这一种。


```python title="vllm/model_executor/kernels/linear/mixed_precision/exllama.py：ExllamaLinearKernel.process_weights_after_loading（v0.35.0，节选）"
# For Exllama, we need to set a zero-point tensor if there is not one
if not c.zero_points:
    self.w_zp_name = "qzeros"
    ...
    if c.weight_type.has_bias():
        # !ref ex-zeros +6
        zeros = torch.full(
            (groups, out_features),
            c.weight_type.bias - 1,
            dtype=torch.int32,
            device=device,
        )
    ...
    zeros = pack_quantized_values_into_int32(zeros, c.weight_type, packed_dim=1)
    replace_parameter(layer, self.w_zp_name, zeros)

def transform_w_q(x):
    assert isinstance(x, BasevLLMParameter)
    permute_param_layout_(x, input_dim=0, output_dim=1, packed_dim=0)
    x_cont = x.data.contiguous()
    # !ref ex-shuffle
    ops.gptq_shuffle(x_cont, c.weight_type.size_bits)
    return x_cont
```

**说明**：

- [`gptq_shuffle`](#ex-shuffle) 原地改写 `qweight`，做的就是图里的交错（`csrc/quantization/gptq/qdq_4.cuh` 的 `shuffle_4bit_8`）；
- [zero point 填的是偏置减 1](#ex-zeros)：这个 kernel 一定要一个 zero point 张量，而且在推理时会给 zero point 加 1（源码注释说明这是最初的 GPTQ checkpoint 格式遗留的行为）。`uint4b8` 的偏置是 8，于是每一格填 7。按这个 kernel 的约定填参数，也是重排的一部分；
- 适用范围：CUDA 与 ROCm，`get_min_capability` 返回 60；激活**只能是 fp16**；group_size 必须为正（不支持按通道）；权重类型 `uint4b8`、`uint8b128`。bf16 的模型用不了它。

### 6. Triton W4A16：换一个打包方向

`TritonW4A16LinearKernel` 的 kernel 就写在 `mixed_precision/triton_w4a16.py` 里，用 Triton 写成，同一份源码能在 AMD 和 NVIDIA 的 GPU 上编译。文件开头的说明写着它要的布局：

```python title="vllm/model_executor/kernels/linear/mixed_precision/triton_w4a16.py：文件说明里的布局（v0.35.0，节选）"
"""...
Weight layout expected by this kernel (post-process_weights_after_loading):
  qweight: [K, N//8]  int32  — rows=K (input), cols=N//8 (N is packed)
  scales:  [K//G, N]  fp16/bf16
  qzeros:  [K//G, N//8]  int32  (optional; None for symmetric uint4b8)
"""
```

这就是第三章的布局 B：沿输出维打包。第三章第 7 节的 kernel 直接读布局 A，K 块里相邻 8 行读同一个 int32；改成布局 B 后，一个 int32 里的 8 个数属于同一个输入位置、8 个输出通道，读一次就能在寄存器里复制给 8 列。GPTQ checkpoint 是布局 A，所以它的 `process_weights_after_loading` 做的事和第三章第 4 节一样：把 `qweight` 完全解包成整数矩阵，转置，再沿另一个方向重新打包（源码注释：这需要一次完整的重新打包，不是转置能解决的；在加载时做一次）。`qkv_proj` 从 `(512, 6144)` 变成 `(4096, 768)`。

kernel 的内层循环按块读 `[BLOCK_K, BLOCK_N // 8]` 个 int32，把每个 int32 复制 8 份、各右移不同的位数，得到 `[BLOCK_K, BLOCK_N]` 的整数，再 `(w - zero) * scale` 解量化后和激活块相乘。Triton 的块级写法见 [《GPU Kernel 工程（07）：Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)。

| 检查 | 条件 |
|---|---|
| 平台 | CUDA 或 ROCm；`get_min_capability` 返回 0（源码注释：Triton 自己处理能力检查） |
| 权重类型 | `uint4b8`、`uint4`、`uint8b128`；其中 8 bit 权重和 group_size 16 只在 ROCm 上 |
| 激活 | fp16 或 bf16 |
| group_size | −1、16、32、64、128、256，或等于整个输入维 |
| 形状 | 输出维是打包因子（4 bit 时为 8）的倍数；输入维能被 group_size 整除 |

表：TritonW4A16LinearKernel.can_implement 的条件（v0.35.0）

### 7. CPU 上的两个实现

**`CPUWNA16LinearKernel`**（`mixed_precision/cpu.py`）包的是 `csrc/cpu/cpu_wna16.cpp` 里的 `cpu_gemm_wna16`。它的重排分两步：先把沿输入维打包换成沿输出维打包，再把每 16 个输出通道归成一块、让一块的数据在内存里连续：

```python title="vllm/model_executor/kernels/linear/mixed_precision/cpu.py：CPUWNA16LinearKernel._process_gptq_weights_w4a16（v0.35.0，节选）"
# convert input dim packed to output dim packed
weight = unpack_quantized_values_into_int32(
    packed_weight, self.config.weight_type, 0
)
weight = pack_quantized_values_into_int32(weight, self.config.weight_type, 1)
# make 16 output channel as a block and transpose to the make
# the block contiguous
weight = (
    weight.view(input_size, -1, 16 // pack_factor)
    .permute(1, 0, 2)
    .reshape(-1, input_size * 16 // pack_factor)
    .contiguous()
)
```

`qkv_proj` 经过这一步变成 $$(6144 \div 16,\ 4096 \times 2) = (384,\ 8192)$$ 的 int32：每一行是 16 个输出通道的全部权重，CPU 的向量指令沿这一行顺序读下去。它要求输入维和输出维都是 32 的倍数，权重类型是 `uint4` 或 `uint4b8`。加载时还会按 CPU 的指令集记下一个提示（`amx`、`rvv`、`vsx` 或 `vec`），前向时传给 C++ 侧选向量化路径。

**`Dynamic4bitLinearKernel`**（`mixed_precision/dynamic_4bit.py`）走的是另一条路：它不自己写 kernel，而是调 PyTorch 自带的两个算子。加载时用 `torch.ops.aten._dyn_quant_pack_4bit_weight` 把权重**连同 scale 和 bias** 打成一个不透明的包，前向时调 `torch.ops.aten._dyn_quant_matmul_4bit`。文件说明写着它背后是 Arm 的 KleidiAI 微内核：把激活动态量化成 int8，把 4 bit 权重解成 int8，做 int8 × int8 的整数矩阵乘，再解量化回浮点。打包之后 scale 已经在包里，层上原来的 scale 参数不再被读。

这两个实现放在一起看，「布局」的含义又宽了一层：CPU 版把布局做成了按向量寄存器宽度分块；Arm 版干脆把权重、scale、bias 合成一个只有那个库认识的缓冲区。

### 8. scaled_mm：CUTLASS、PyTorch 与 FlashInfer

FP8 和 int8 的权重一个字节一个数，不需要解包，重排的工作量小得多。

#### 8.1 CUTLASS

包装类在 `scaled_mm/cutlass.py`，kernel 在 `csrc/quantization/w8a8/cutlass/`。C++ 侧按 GPU 代际各有一份实现：文件名里的 `c2x_sm75`、`c2x_sm80`、`c2x_sm89`、`c3x/…sm90`、`sm100`、`sm120` 对应不同的 CC，入口文件 `scaled_mm_entry.cu` 里声明了 `cutlass_scaled_mm_sm75` 到 `cutlass_scaled_mm_sm120` 各代的函数。FP8 的 kernel 要求 CC 89 及以上（`cutlass_scaled_mm_supports_fp8`）。它的重排是补齐：

```python title="vllm/model_executor/kernels/linear/scaled_mm/cutlass.py：CutlassFP8ScaledMMLinearKernel.process_weights_after_loading（v0.35.0，节选）"
# keep the logical output width so runtime can slice away static padding.
self.logical_output_size = weight.shape[1]

pad_k = (16 - weight.shape[0] % 16) % 16
pad_n = (16 - weight.shape[1] % 16) % 16
if pad_k == 0 and pad_n == 0:
    return

# B is column-major [K, N]
padded_weight = torch.nn.functional.pad(
    weight.t().contiguous(),
    (0, pad_k, 0, pad_n),
).t()
replace_parameter(layer, weight_name, padded_weight.data)
```

两个维度都补到 16 的倍数；形状本来就对齐时什么都不做。int8 的版本（`CutlassInt8ScaledMMLinearKernel`）多一些：转置权重；一个融合层（比如 QKV 三个投影拼成一个）如果每个投影各有一个按张量的 scale，要展开成按通道的 scale；激活非对称量化时，预先算好一个修正项 `azp_adj`（权重沿输入维求和），前向时用它抵消激活的 zero point。

#### 8.2 PyTorch 的 `torch._scaled_mm`

包装类在 `scaled_mm/pytorch.py`。几个 `Torch*` 类按 scale 的粒度分：`PerTensorTorchFP8ScaledMMLinearKernel` 要求权重和激活的 scale 都是整个张量一个，`ChannelWiseTorchFP8ScaledMMLinearKernel` 处理按通道的。它们不依赖 vLLM 自己编译的 kernel，所以也出现在 CPU 和 Intel XPU 的候选表里。

#### 8.3 FlashInfer

包装类在 `scaled_mm/flashinfer.py`。`FlashInferFP8ScaledMMLinearKernel` 要求装了 FlashInfer、CC 100 及以上、权重和激活的 scale 都是按张量的。

#### 8.4 Marlin FP8

包装类在 `scaled_mm/marlin.py`。类的说明是「给没有 FP8 硬件支持的 GPU 用」：它把 FP8 权重按 Marlin 的布局重排，激活不量化，按 W8A16 来算。`executed_activation_key` 返回 `None`，告诉选择函数「checkpoint 要求的激活量化我不做」。第六章第 1 节讲这个声明怎样变成一条告警或一个拒绝。

FP8 的 Tensor Core、scale 的三种粒度和 epilogue 的写法见[《量化与融合 kernel——推理系统的其余部分》的「FP8 GEMM（W8A8）与动态量化」](/quantization-and-fused-kernels.html#四fp8-gemmw8a8与动态量化)。

### 9. 新格式与模拟实现

`mxfp4/`、`mxfp6/`、`mxfp8/`、`nvfp4/` 四个目录的结构相同：一个基类、若干包装外部库（FlashInfer、Humming 等）或 vLLM 自己 kernel 的类，再加一个 `emulation.py`。

模拟实现的做法是第三章的最小实现：把权重解量化成 bf16，再调普通的矩阵乘。以 NVFP4 为例：

```python title="vllm/model_executor/kernels/linear/nvfp4/emulation.py：EmulationNvFp4LinearKernel（v0.35.0，节选）"
class EmulationNvFp4LinearKernel(NvFp4LinearKernel):
    """Software emulation fallback for NVFP4 (dequant → BF16 matmul)."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        # Always available as a last-resort fallback.
        return True, None

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Move the E2M1 lookup table to the device now, because
        # `.to(device)` is not allowed during CUDA graph capture.
        kE2M1ToFloat_handle.val = kE2M1ToFloat_handle.val.to(layer.weight.device)
```

**说明**：

- `is_supported` 和 `can_implement` 都无条件返回真：它是一个必定能用的兜底；
- 它不重排权重，`process_weights_after_loading` 只把第二章第 8 节那张 8 项的查找表搬到 GPU 上；
- 代价在速度或显存。MXFP8 的模拟实现默认在加载时就把权重解成 bf16（环境变量 `VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD` 默认开），按 `envs.py` 的注释，关掉它能保住 1 字节的权重（约一半的权重显存），代价是每步前向都要解量化，慢得多。

### 10. Humming：覆盖格式最多的外部包

Humming 是 PyPI 包 `humming-kernels`（导入名 `humming`），提供一组量化 GEMM 的 kernel。上面几个 kernel 各管一两种格式，它几乎每种都有：W4A16、W4A8、int8、FP8、MXFP4、MXFP6、MXFP8、NVFP4。v0.35.0 把它列进了 CUDA 的依赖，装好 vLLM 时它通常已经在了：

```text title="requirements/cuda.txt：Humming 的依赖（v0.35.0，节选）"
# Humming kernels for quantization gemm
humming-kernels[cu13]==0.1.20
```

`setup.py` 在 CUDA 12 的构建里把 `[cu13]` 换成 `[cu12]`。各个类判断「装了没有」用的是 `vllm/utils/import_utils.py` 的 `has_humming()`，只看 `humming` 模块能不能导入。kernel 的源码在这个包里，不在 vLLM 仓库里；vLLM 一侧能看到的是怎样调它。

**怎样接进来**。以 mixed precision 的包装类 `HummingLinearKernel`（`mixed_precision/humming.py`）为例，kernel 全在外部包里时，包装类只剩三步：

1. **声明能力**。平台要是 CUDA、CC 75 起（和 Marlin 一样从 Turing 起）、`humming` 装了，没装的理由是「Humming is not installed」。激活是 8 bit 时只接 int8 和 FP8，两者都按 token 动态量化；
2. **加载后重排，分两段**。第一段在 vLLM 里：`convert_linear_layer_to_humming_standard` 把层上的参数改名、转置成 Humming 的「标准格式」（`weight` 为 int32、`weight_scale` 等）。第二段在包里：`prepare_and_transform_humming_tensors` 排成 kernel 要的布局，调用时要求输出维补到 256 的倍数、输入维补到 128 的倍数（`pad_n_to_multiple=256`、`pad_k_to_multiple=128`）。排出来是什么样，vLLM 源码看不到；
3. **前向调包里的 `humming_forward`**。

**说明**：

- vLLM 不直接 `import humming`，而是经过 `vllm/utils/humming.py` 延迟导入（文件说明：`import humming` 有导入时的副作用，推迟到第一次用到）；
- 第 1 步里「激活可以是 8 bit」意味着它能跑 W4A8，这一点 Marlin 做不到：v0.35.0 的文档 `docs/features/quantization/README.md` 写明 Marlin 只跑 16 bit 激活，要让 GPTQ、AWQ 这类只量化权重的 checkpoint 用 8 bit 激活，用 `--quantization humming` 加环境变量 `VLLM_HUMMING_INPUT_QUANT_CONFIG`（如 `'{"dtype":"int8"}'`）；
- 其他格式的 Humming 类也是 CC 75 起，写在 `is_supported` 里（`has_device_capability(75)`，消息「Humming only supported on SM75+」）。

它在自动选择里通常排在后面，只有 H100 上被提到 Marlin 之前（第六章第 3 节）。

Humming 还有一个不经过自动选择的入口：`--quantization humming` 是一个独立的量化方法（`vllm/model_executor/layers/quantization/humming.py`），它的 `HummingLinearMethod.apply` 直接调 `humming_forward`，不和 Marlin、Machete 竞争。MoE 层也有一套 Humming 的实现（`fused_moe/experts/fused_humming_moe.py`），见[《MoE 层（上）：算什么、怎样分段、现有实现》](/moe-layer-operators-computation-and-implementations.html)。

### 11. 同一层在各 kernel 下的布局

还是第二章手算过的那 8 个权重，放在 `qkv_proj` 第 0 列的最上面，看它们在四种布局里各落到哪些格子：

![同一组权重在四种布局里各落在哪（qkv_proj 左上角，涂色以外的数是随手填的）](/img/in-post/low-bit-linear-layer-operators-four-layouts.svg)

- **跟着橙色的 8 个数走一遍**：它们是 A、3、C、9、5、F、7、C，在矩阵里竖着相邻；
  - GPTQ：8 个全在第 0 个 int32 里，就是第三章拼出来的 `C7F59C3A`；
  - Marlin：分进第 0、4、8、12 个 int32，每个装 2 个。第 0 个 int32 从右往左是 A、5、B、8、3、E、5、F，回左上的矩阵里找，是第 0、1、8、9 行与第 0、8 列相交的 8 格，也就是 warp 0 的 0 号线程要的 8 个；
  - Triton：一个 int32 装同一行的 8 列，所以 8 个数分进 8 个 int32，每个只占最低 4 bit。相邻两个隔着一整行，即 768 个 int32；
  - CPU：int32 的内容和 Triton 一样，差别在先后顺序。每 16 列归成一块，块里一行只有 2 个 int32，所以下一行紧跟在后面，8 个数首尾只跨 60 字节；
- 蓝色的第 1 列同理：GPTQ 里自成一个 int32，Marlin 里归另外四个线程，Triton 和 CPU 里就挨在橙色左边；
- **数本身没变，变的只是谁和谁装在同一个 int32 里、int32 按什么顺序排**。拿一种布局的 kernel 去读另一种，每一格都能读出合法的 4 bit 数，只是对错了行列。

把 Llama 3 8B 的 `qkv_proj`（K = 4096，N = 6144，对称 4 bit，group_size 128，单卡）交给不同的 kernel，加载后显存里的参数是这样：

| | `qweight` 形状（int32） | 一个 int32 里的 8 个权重 | `scales` | zero point |
|---|---|---|---|---|
| GPTQ checkpoint（刚读进来） | `(512, 6144)` | 同一输出通道、8 个相邻输入位置 | `(32, 6144)`，原序 | `qzeros (32, 768)`，对称量化不用 |
| Marlin | `(256, 12288)` | 一个线程在 Tensor Core 里持有的 8 个：两列、四个输入位置，交错 | `(32, 6144)`，每 64 列按置换表换序 | 长度为 0 的空张量 |
| Machete | `(512, 6144)` | 按 64 × 128 的块预打包 | `(32, 6144)`，原序 | 不读 |
| ExLlama | `(512, 6144)` | 原地洗牌后的顺序 | `(32, 6144)`，转成激活的类型 | `(32, 768)`，每格填 7 |
| Triton W4A16 | `(4096, 768)` | 同一输入位置、8 个相邻输出通道 | `(32, 6144)`，原序 | 不读，用标量偏置 8 |
| CPU WNA16 | `(384, 8192)` | 同一输入位置、8 个相邻输出通道，每 16 个输出通道一行 | `(32, 6144)` | 不读 |

表：Llama 3 8B 的 qkv_proj 在各 W4A16 kernel 下加载后的参数布局（按 vLLM v0.35.0 源码推出）

**说明**：

- 六行的 `qweight` 字节数都是 $$4096 \times 6144 \div 2 = 12{,}582{,}912$$，约 12.6 MB；
- 没有任何两个 kernel 的布局相同，连 zero point 的处理都各不相同。ExLlama 一行假设模型的激活是 fp16（它不接 bf16）；
- 所以运行中换 kernel 只有两条路：重新从 checkpoint 加载并重排，或者同时存两份布局。Llama 3 8B 的全部线性层权重 4 bit 存一份约 3.5 GB，多存一份就少 3.5 GB 给 KV cache。**这就是选择只能在加载时做一次的原因**。

**布局相同的 kernel 之间，运行中可以换**。v0.35.0 里有两个这样的例子，都是把两个 kernel 包在一个类里，按这一步的 token 数 M 切换：

| 类 | M 小时用 | M 大时用 | 共用的布局 |
|---|---|---|---|
| `RDNAHybridW4A16LinearKernel`（AMD，W4A16） | [HIP](# "tip: AMD 的 GPU 编程接口，写法和 CUDA C++ 接近。") kernel | Triton kernel | 权重只存一份 ExLlama 式打包的 int8，Triton 一侧把同一块内存看成 int32 来读 |
| `FlashInferFp8DeepGEMMDynamicBlockScaledKernel`（H100，按块 FP8） | FlashInfer（M < 32） | DeepGEMM（M ≥ 32） | 源码注释：两个 kernel 的参数布局相同，重排一次就够 |

表：两个运行中按 M 切换 kernel 的类（vLLM v0.35.0）

### 12. 第三章的 kernel 和真实 kernel 还差什么

第三章的 Triton kernel 只做了「不把解量化后的权重落回显存」这一件事。看过这些实现之后，可以逐项对照它还缺什么：

| 方面 | 第三章的 kernel | vLLM v0.35.0 的做法 | 位置 |
|---|---|---|---|
| 权重布局 | 直接读 checkpoint 的布局 A，同一个 int32 被 8 行各读一次 | Triton W4A16 先重排成布局 B，每个 int32 只读一次，用 `tl.interleave` 在寄存器里复制 8 份 | `mixed_precision/triton_w4a16.py:118–132` |
| ^^ | ^^ | Marlin 按 Tensor Core 指令里每个线程持有的元素重排，一个线程读进的 int32 正好是它要的 8 个数（本章第 3 节） | `csrc/quantization/marlin/gptq_marlin_repack.cu:132` |
| ^^ | ^^ | Machete 按 Hopper 的 [wgmma](# "tip: Hopper 的 Tensor Core 指令，由 4 个 warp（128 个线程）一起执行，操作数可以直接从共享内存读。") 指令预打包，共享内存一次读 128 bit | `csrc/quantization/machete/machete_mainloop.cuh:8–13` |
| 解包指令 | 移位、掩码、减 8、整数转 fp16 | Marlin 用一条 [`lop3`](# "tip: NVIDIA GPU 的三输入按位逻辑指令，一条完成「取低 4 位再拼上固定的指数位」。") 把 4 bit 数直接拼进 fp16 的尾数位（`EX = 0x64006400`），省掉整数转浮点 | `csrc/quantization/marlin/dequant.h:107–119` |
| 小 M | `BLOCK_M` 固定 16 | Marlin 在 M 不超过 8 时用 8 行的 M 块；Triton W4A16 按 M 选块大小 | `csrc/quantization/marlin/marlin.cu:308`；`mixed_precision/triton_w4a16.py:243–249` |
| 显存到共享内存的流水线 | 交给 Triton 编译器的默认设置 | Marlin 的模板参数 `stages`：显存到共享内存的异步多级流水线 | `csrc/quantization/marlin/marlin_template.h:52–53` |
| K 方向的并行 | 一个 program 走完全部 K | Marlin 可以把一个输出块的 K 分给几个线程块，经 fp32 暂存 `C_tmp` 和全局锁 `locks` 归约 | `csrc/quantization/marlin/marlin_template.h:62`、`68–69` |
| Tensor Core 指令的操作数 | `tl.dot` 自己决定 | Machete 算 $$Y^\top = W^\top X^\top$$，让权重做 wgmma 从寄存器取的那个操作数，解量化后直接喂给 Tensor Core | `csrc/quantization/machete/machete_mainloop.cuh:15–19` |
| zero point | 只支持固定偏置 8（`uint4b8`） | Triton W4A16 读打包的 `qzeros`，用同样的方式解包 | `mixed_precision/triton_w4a16.py:143–156` |

表：第三章的最小 kernel 与 vLLM v0.35.0 的 W4A16 kernel 的差别

前三行说的是同一件事：**解包的指令数和读 int32 的方式由布局决定**，所以真实 kernel 都在加载时把权重重排成自己的布局。寄存器里解包、乘加的内层细节见[《量化与融合 kernel——推理系统的其余部分》的「结构：INT4 tile → 寄存器解包 → mma fragment」](/quantization-and-fused-kernels.html#1-结构int4-tile--寄存器解包--mma-fragment)，M 很小时矩阵乘退化成矩阵向量乘、受访存限制的分析见[《GEMM——从 naive 到分块》的「GEMV：GEMM 的 memory-bound 极限」](/gemm-from-naive-to-tiled.html#2-gemvgemm-的-memory-bound-极限)。

## 五、部署者怎样选量化格式

同一个模型常有 W4A16、W8A8 int8、W8A8 FP8、NVFP4 等几种 checkpoint，用哪一种是部署者定的。看三件事：一步里有多少 token（第 1 节）、GPU 是哪一代（第 2 节）、激活有没有异常值（第 3 节）。

### 1. 这一步受访存限制还是受算力限制

![三种格式的时间下界随 M 的变化（qkv_proj，H100 SXM，由标称值计算）](/img/in-post/low-bit-linear-layer-operators-time-bound.svg)

**从图上读**：

- **M 小于 164，W4A16 最快**。时间花在读权重上，权重字节越少越快：M = 8 时 W4A16 是 3.92 µs，FP8 是 7.55 µs，BF16 是 15.07 µs；
- **M 大于 164，FP8 W8A8 最快**。时间花在乘加上，W4A16 的乘加仍在 BF16 的 Tensor Core 上做，读得再少也没用；FP8 的 Tensor Core 快一倍；
- **M 超过 336，W4A16 和 BF16 一样快**，这时量化权重只省显存，不省时间。

M 是这一步的 token 数，所以可以直接对到自己的负载：并发几十路、以 decode 为主，落在左边；prefill 一次几千个 token，落在右边。这些是理论下界，实际的 kernel 每个权重要多几条解包指令，W4A16 被追上的点会更靠左。

**图是怎么算出来的**。一次矩阵乘的时间有两个下界，取大的那个：

- **访存下界**：读写的字节数 ÷ 显存带宽；
- **算力下界**：FLOPs ÷ Tensor Core 的峰值算力。

FLOPs 与字节数之比叫[算术强度](# "tip: 一次计算的 FLOPs ÷ 它读写的字节数。高于硬件的 ridge point（峰值算力 ÷ 带宽，H100 的 BF16 约 295）时受算力限制，低于时受访存限制。")，推导见[《前向的算量与访存量》的「时间下界」](/transformer-flops-bytes-and-roofline.html#六时间下界)。

硬件数字用 H100 SXM 的公开标称值：BF16 dense 989 TFLOPS，FP8 dense 1979 TFLOPS，HBM3 3.35 TB/s。先手算 BF16、M = 8 这一格：

```text title="BF16、M = 8 的 qkv_proj：两个下界"
FLOPs    = 2 × M × K × N = 2 × 8 × 4096 × 6144 = 402,653,184
字节     = 权重 4096 × 6144 × 2 + 输入 8 × 4096 × 2 + 输出 8 × 6144 × 2
         = 50,331,648 + 65,536 + 98,304 = 50,495,488
访存下界 = 50,495,488 ÷ 3.35e12 = 15.07 µs
算力下界 = 402,653,184 ÷ 989e12  = 0.41 µs        → 受访存限制
```

换格式只改两处：权重和激活各占多少字节，乘加用哪种 Tensor Core。

| 格式 | 权重字节 | 激活每个数的字节 | 乘加用的 Tensor Core |
|---|---:|---:|---|
| BF16 | $$4096 \times 6144 \times 2 = 50{,}331{,}648$$ | 2 | BF16，989 TFLOPS |
| W4A16（group_size 128） | $$4096 \times 6144 \div 2 + 32 \times 6144 \times 2 = 12{,}976{,}128$$ | 2 | BF16（权重在寄存器里解成 bf16），989 TFLOPS |
| W8A8 FP8（按张量的 scale） | $$4096 \times 6144 = 25{,}165{,}824$$ | 1 | FP8，1979 TFLOPS |

表：三种格式下 qkv_proj 的字节数与算力（H100 SXM 标称值）

```python title="format_roofline.py：每种格式、M = 8 与 M = 4096 的两个下界"
K, N = 4096, 6144
BW = 3.35e12                                          # 字节 / 秒
PEAK = {"bf16": 989e12, "fp8": 1979e12}               # FLOP / 秒
FORMATS = {                                           # 权重字节、激活每个数的字节、Tensor Core
    "BF16":     (K * N * 2, 2, "bf16"),
    "W4A16":    (K * N // 2 + (K // 128) * N * 2, 2, "bf16"),
    "W8A8 FP8": (K * N * 1, 1, "fp8"),
}


def cost(fmt, M):
    w_bytes, a_elem, core = FORMATS[fmt]
    flops = 2 * M * K * N
    bytes_ = w_bytes + M * K * a_elem + M * N * 2     # 权重 + 输入激活 + bf16 输出
    return flops, bytes_, bytes_ / BW, flops / PEAK[core]


for M in (8, 4096):
    for fmt in FORMATS:
        ...                                           # 打印 cost(fmt, M) 与「受谁限制」
# 再从 M = 1 往上找访存下界 ≤ 算力下界的第一个 M
```

```text title="format_roofline.py 在 Python 3.9 上的输出（只用标准库）"
格式             M    GFLOP       MB   FLOP/B     访存 µs     算力 µs  受谁限制
BF16           8    0.403    50.50      8.0     15.07      0.41  访存
W4A16          8    0.403    13.14     30.6      3.92      0.41  访存
W8A8 FP8       8    0.403    25.30     15.9      7.55      0.20  访存
BF16        4096  206.158   134.22   1536.0     40.06    208.45  算力
W4A16       4096  206.158    96.86   2128.4     28.91    208.45  算力
W8A8 FP8    4096  206.158    92.27   2234.2     27.54    104.17  算力

访存时间 = 算力时间 的 M（交叉点）：
BF16       M = 336
W4A16      M = 87
W8A8 FP8   M = 366
```

**说明**：

- 输出里的「交叉点」是一种格式**自己**从受访存限制转为受算力限制的 M，也就是图里每条线的拐弯处：W4A16 在 87，BF16 在 336，FP8 在 366。它不是换格式的门槛：M 在 87 到 164 之间，W4A16 已经受算力限制，仍比 FP8 快；
- [《量化与融合 kernel——推理系统的其余部分》的「Roofline 两侧」](/quantization-and-fused-kernels.html#2-roofline-两侧核心问题的答案)只算权重字节，得到 W4A16 的拐弯处约 74；这里多算了激活和输出的字节，所以大一些；
- 图里没有画 int8 和 NVFP4。int8 W8A8 的字节数和 FP8 相同，H100 上 int8 的标称峰值也是 1979 TOPS，曲线和 FP8 重合；NVFP4 在 H100 上没有对应的 Tensor Core，只能当 W4A16 算；
- W8A8 每次前向要多一次激活量化（第三章的 `quant_fp8`，vLLM 里是单独的算子），图里没有算进去。

### 2. 哪一代 GPU 能用哪种格式

激活也低精度时，乘加要在对应精度的 Tensor Core 上做，老的 GPU 没有。checkpoint 往往仍能加载，只是激活退回 16 bit 来算：

![五代 GPU 加载各种量化格式时，默认实际怎样算（按 vLLM v0.35.0 各 kernel 的条件推出）](/img/in-post/low-bit-linear-layer-operators-gpu-format.svg)

**说明**：

- **FP8 的 W8A8 从 Ada（89）起**，不是从 Hopper 起：CUTLASS 的判断函数 `cutlass_scaled_mm_supports_fp8` 对 89 返回真（要 CUDA 12.4），`CudaPlatformBase.supports_fp8` 也是 89。v0.35.0 的文档 `llm_compressor/fp8.md` 写的是同一件事：compute capability 8.9 起做 FP8 计算，7.5 起按只量化权重的 W8A16 跑；
- **按块的 FP8 要 Hopper 起才有专用 kernel**：CUTLASS 按块是 CC 90 起，DeepGEMM 是 90、10.x、12.x，FlashInfer 与 DeepGEMM 的组合只认 90。L4 这类 89 的卡上，这几项都不过，表里接下来的是 Marlin FP8，于是默认按 W8A16 算并打告警；
- **FP4 的 W4A4 要 Blackwell**：NVFP4、MXFP4 里激活也量化的 kernel，最低都是 100（B12x 是 12.x）。H100 上加载 NVFP4 checkpoint，默认选到的是只量化权重的实现；
- 只量化权重的后备从 Turing 起就有，所以「checkpoint 能不能加载」和「能不能用上低精度的 Tensor Core」是两回事。后备打的告警和 `VLLM_STRICT_QUANT_SCHEME` 见第六章第 1 节。
- 图里没有画 W4A8：4 bit checkpoint 也可以配 8 bit 激活，H100 上有 CUTLASS 的 W4A8，T4 起可以用 Humming（第四章第 10 节）；
- 每种格式具体由哪些 kernel 支持、各要求什么 CC，列在[附录第 2 节](#2-各量化格式要求的-compute-capability)。

### 3. 激活有没有异常值：int8 还是 FP8

真实模型的激活里常有少数几个通道比其余大一两个数量级。假设某个 token 的 8 个激活是 0.05、0.2、−0.3、0.4、−0.6、0.9、1.1 和一个异常值 50，整行共用一个 scale：

![一行激活里有一个 50 时，其余 7 个数落到哪些格子（取绝对值画）](/img/in-post/low-bit-linear-layer-operators-outlier-grid.svg)

scale 由最大的 50 决定。int8 是 $$50 \div 127 \approx 0.394$$，FP8 是 $$50 \div 448 \approx 0.112$$：

| 激活 x | 0.05 | 0.2 | −0.3 | 0.4 | −0.6 | 0.9 | 1.1 | 50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| int8 存的整数 | 0 | 1 | −1 | 1 | −2 | 2 | 3 | 127 |
| int8 解回 | 0 | 0.394 | −0.394 | 0.394 | −0.787 | 0.787 | 1.181 | 50 |
| E4M3 存的数 | 0.4375 | 1.75 | −2.75 | 3.5 | −5.5 | 8 | 10 | 448 |
| FP8 解回 | 0.049 | 0.195 | −0.307 | 0.391 | −0.614 | 0.893 | 1.116 | 50 |

表：同一行激活分别用 int8 和 FP8 量化再解回

int8 把 0.2 和 0.4 变成同一个数，0.05 变成 0；FP8 每个数的误差都在 3% 以内。

换成第三章那一层（K = 256、N = 64）实际算一遍：把 `x` 的前 2 个通道乘 50，两种格式都用整个张量一个 scale。

```python title="对照：激活有无异常值，int8 与 FP8 用同一粒度的 scale"
def quant_int8_tensor(t):
    scale = t.abs().max() / 127                  # 整个张量一个 scale，和 quant_fp8 相同
    return torch.round(t / scale).clamp(-127, 127), scale


x_outlier = x.clone()
# !ref outlier-make
x_outlier[:, :2] *= 50

for name, xx in [("无异常值", x), ("有异常值", x_outlier)]:
    ref = F.linear(xx, weight)
    w_i, w_is = quant_int8_tensor(weight)
    x_i, x_is = quant_int8_tensor(xx)
    out_i = (x_i @ w_i.t()) * x_is * w_is
    w_f, w_fs = quant_fp8(weight)
    x_f, x_fs = quant_fp8(xx)
    out_f = scaled_mm_fp8(x_f, w_f, x_fs, w_fs)
    # !ref outlier-zero
    zero_i = (x_i == 0).float().mean()
    zero_f = (x_f == 0).float().mean()
    ...                                          # 打印两种格式的平均相对误差和 zero_i、zero_f
```

```text title="scaled_mm.py 的输出（PyTorch 2.2.2，CPU；节选：对照一段）"
== 对照：激活有无异常值（两种格式都是整个张量一个 scale） ==
无异常值 int8 误差 0.0117  量化成 0 的激活占比 0.0156
无异常值 fp8  误差 0.0383  量化成 0 的激活占比 0.0
有异常值 int8 误差 0.0502  量化成 0 的激活占比 0.2314
有异常值 fp8  误差 0.0258  量化成 0 的激活占比 0.0
```

| 激活 | int8 的误差 | FP8 的误差 | int8 量化成 0 的激活 | 更准的 |
|---|---|---|---|---|
| 无异常值 | 0.0117 | 0.0383 | 1.56% | int8 |
| 前 2 个通道乘 50 | 0.0502 | 0.0258 | 23.14% | FP8 |

表：激活有无异常值时 int8 与 FP8 的输出误差（K = 256、N = 64，整个张量一个 scale）

**说明**：

- [乘 50](#outlier-make) 之后，激活的最大值变成原来的几十倍，int8 的格子间隔（最大值 ÷ 127）跟着变大。其余 254 个通道的值大多只有零点几到一点几，[落到 0 那一格](#outlier-zero)的从 1.56% 涨到 23.14%，没落到 0 的也只剩一两格的分辨率，误差从 0.0117 涨到 0.0502；
- FP8 的格子间隔随数值大小变：大数附近疏，小数附近密。最大值变大以后，小的激活仍然有 3 位尾数的精度，没有一个被量化成 0。它的误差是 0.0258，和没有异常值时的 0.0383 在同一个量级；
- 所以选格式要看分布：数值大小相近时 int8 的等距格子更准，动态范围宽时 FP8 的浮点格子更稳。int8 每行（每个 token）取一个 scale 解决不了这个例子，异常值在通道方向上，每一行里都有。

### 4. 格式的判断表

把三件事合起来：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：部署者选量化格式的判断顺序（NVIDIA GPU，按 vLLM v0.35.0 的 kernel 条件）
flowchart TB
    Q1{"一步的 token 数 M<br/>多数时候较小吗<br/>（H100 上约 164 以下）"}
    Q5{"GPU 是 Blackwell，而且<br/>prefill 也要快吗"}
    W4["<b>W4A16</b><br/>• GPTQ、AWQ，group_size 128<br/>• T4 起都有 kernel<br/>• 权重字节约为 BF16 的 1/3.8"]
    Q2{"GPU 是 Blackwell<br/>（CC 100 起）吗"}
    FP4["<b>NVFP4 或 MXFP4</b><br/>• 权重、激活都 4 bit<br/>• FP4 Tensor Core"]
    Q3{"GPU 是 Ada 或 Hopper<br/>（CC 89、90）吗"}
    Q4{"激活有异常值吗"}
    FT["<b>FP8 W8A8</b><br/>• 按张量或按通道：CC 89 起<br/>• 按 128 × 128 的块：CC 90 起"]
    IF["<b>int8 或 FP8 W8A8 都可以</b><br/>• 分布均匀时 int8 误差略小"]
    I8["<b>int8 W8A8</b><br/>• T4、A100 没有 FP8 Tensor Core<br/>• 激活有异常值时先做 SmoothQuant"]
    Q1 -- "是，decode 为主" --> Q5
    Q5 -- "是" --> FP4
    Q5 -- "否" --> W4
    Q1 -- "否，prefill 或大 batch 为主" --> Q2
    Q2 -- "是" --> FP4
    Q2 -- "否" --> Q3
    Q3 -- "是" --> Q4
    Q3 -- "否（Turing、Ampere）" --> I8
    Q4 -- "有" --> FT
    Q4 -- "没有" --> IF
```

decode 为主时，W4A16 每个权重约 4.125 bit，比 NVFP4 的 4.5 bit 还少一点，只看读权重 W4A16 不吃亏；Blackwell 上要连 prefill 一起加速，才值得换成 NVFP4。

[SmoothQuant](# "tip: 一种量化前的处理：把激活里特别大的通道除以一个系数，同时把对应的权重乘回去，让激活的分布更均匀。") 能减轻异常值的影响。各种格式的优缺点并排列出来：

| 格式 | 存的是什么 | 适合 | 不适合或代价 | 依据 |
|---|---|---|---|---|
| W4A16 | 权重 4 bit + 每 128 个一个 bf16 scale，约 4.125 bit / 权重；激活 bf16 | decode 小 batch 为主、显存紧的部署；T4 起的 NVIDIA 卡 | prefill 大 batch 不变快；4 bit 的量化误差比 8 bit 大 | 第 1、2 节 |
| W8A8 int8 | 权重 int8 按通道一个 scale；激活 int8，按 token 动态求 scale | 激活分布比较均匀的模型；没有 FP8 的 Turing、Ampere 上也要 prefill 变快 | 激活有异常值时误差大：第 3 节的对照里从 0.0117 涨到 0.0502，23.14% 的激活被量化成 0 | 第 2、3 节 |
| W8A8 FP8，按张量 / 按通道 | 权重 E4M3，按张量或按通道的 scale；激活 E4M3，静态按张量或动态按 token | Ada、Hopper、Blackwell 上 prefill 和 decode 都要省；激活有异常值的模型 | 激活均匀时比 int8 略差：对照里 0.0383 对 0.0117；CC 89 以下的卡只能当 W8A16 跑 | 第 2、3 节 |
| W8A8 FP8，按块 | 权重 E4M3，每 128 × 128 一个 scale；激活每个 token 每 128 个数一个 scale，只能动态 | DeepSeek-V3 一类以这种格式发布的 checkpoint；Hopper 起 | 激活不能静态量化（`Fp8Config` 构造时拒绝）；Ada 及更老的卡上默认是 Marlin 的 W8A16 | 第 2 节；第六章第 1 节 |
| NVFP4 | E2M1 + 每 16 个一个 FP8 scale + 一个全局 scale，约 4.5 bit / 数；权重和激活都可以是 | Blackwell 上要同时省字节和算力 | Blackwell 之前只能当 W4A16 跑 | 第二章第 8 节；第 2 节 |
| MXFP4 | E2M1 + 每 32 个一个 E8M0 scale，约 4.25 bit / 数 | 以这种格式发布的 checkpoint；Blackwell 上激活也 4 bit | Blackwell 之前只能当只量化权重跑 | 第二章第 8 节；第 2 节 |

表：量化格式的判断表（NVIDIA GPU，vLLM v0.35.0）

## 六、vLLM 怎样选 kernel

格式定了，剩下的由 vLLM 自动选。规则只有一句话：**每种格式一张候选表，从前往后逐个问，取第一个能用的**。

### 1. 选择循环

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：choose_mp_linear_kernel 对每个候选做的三道检查
flowchart TB
    T["<b>取候选表</b><br/>• 按平台取 _POSSIBLE_KERNELS<br/>• CC 90 时把 Humming 挪到 Marlin 前<br/>• 按 --linear-backend 过滤"]
    N{"还有下一个候选吗"}
    D{"类名在 VLLM_DISABLED_KERNELS 里吗"}
    S{"is_supported 通过吗"}
    C{"can_implement 通过吗"}
    R["<b>记一条理由</b><br/>• 追加进 failure_reasons"]
    OK["<b>返回这个 kernel 类</b><br/>• 后面的候选不再检查"]
    ERR["<b>抛 ValueError</b><br/>• 消息里是全部理由"]
    T --> N
    N -- "有" --> D
    N -- "没有了" --> ERR
    D -- "在" --> R
    D -- "不在" --> S
    S -- "否" --> R
    S -- "是" --> C
    C -- "否" --> R
    C -- "是" --> OK
    R --> N
```

#### 1.1 W4A16 的选择函数

代码就是这张图：

```python title="vllm/model_executor/kernels/linear/__init__.py：choose_mp_linear_kernel（v0.35.0，节选）"
platform_kernels = _POSSIBLE_KERNELS.get(current_platform._enum, [])

# !ref s-backend +5
platform_kernels = _resolve_backend_kernels(
    platform_kernels,
    "mixed-precision",
    quantization="mixed_precision",
    compute_capability=compute_capability,
)

failure_reasons = []
for kernel in platform_kernels:
    # !ref s-disabled +5
    if kernel.__name__ in envs.VLLM_DISABLED_KERNELS:
        failure_reasons.append(
            f" {kernel.__name__} disabled by environment variable"
        )
        continue
    # !ref s-supported +4
    is_supported, failure_reason = kernel.is_supported(compute_capability)
    if not is_supported:
        failure_reasons.append(f"{kernel.__name__} {failure_reason}")
        continue

    # !ref s-impl +8
    can_implement, failure_reason = kernel.can_implement(config)
    if can_implement:
        logger.debug_once("Using %s for mixed-precision linear", kernel.__name__)
        return kernel
    else:
        failure_reasons.append(
            f" {kernel.__name__} cannot implement due to: {failure_reason}"
        )

# !ref s-raise +4
raise ValueError(
    "Failed to find a kernel that can implement the "
    "WNA16 linear layer. Reasons: \n" + "\n".join(failure_reasons)
)
```

**说明**：

- 进循环之前先[调整候选表](#s-backend)：`_resolve_backend_kernels` 做两件事，在 H100 上把 Humming 挪到 Marlin 前面（第 3 节），再按 `--linear-backend` 过滤；
- 循环里对每个候选做三道检查：[是否被环境变量禁用](#s-disabled)、[`is_supported`](#s-supported)、[`can_implement`](#s-impl)。每道不过都记一条理由；
- 第一个三道都过的候选立即返回，后面的不再看；
- 循环跑完还没返回就[抛 `ValueError`](#s-raise)，消息里是全部理由。

#### 1.2 scaled_mm 和新格式多出的检查

scaled_mm 的选择函数 `choose_scaled_mm_linear_kernel` 结构相同，多两样：

1. **`force_kernel` 参数**：调用方可以指定一个 kernel 先试。它能用就直接返回；不能用就打一条日志，继续走候选表。
2. **激活回退检查**：一个候选通过了 `is_supported` 和 `can_implement` 之后，还要问它 `executed_activation_key`。如果层要求激活量化而这个 kernel 不做（比如 Marlin FP8），默认放行并打一条告警；设了环境变量 `VLLM_STRICT_QUANT_SCHEME=1` 时改为拒绝，继续看下一个候选。

拿第 2 点举例：一个 FP8 W8A8 的 checkpoint 放到 A100 上，前面的候选都要 CC 89 以上，轮到 Marlin FP8 时它能算，但激活不量化。默认是选中它并打告警；设了 `VLLM_STRICT_QUANT_SCHEME=1` 就跳过它，最后启动报错。

四种新格式的选择函数（`init_mxfp4_linear_kernel` 等）共用一个辅助函数 `_first_usable_kernel`，循环体是上面这些检查的合集：禁用 → `is_supported` → `_supports_quant_scheme` → `can_implement` → 激活回退。`init_*_linear_kernel` 这一组函数和 `choose_*` 的区别是它们连实例化一起做了，返回的是 kernel 实例。

#### 1.3 哪种格式用哪张表

量化方法类各调各的入口：

| 入口 | 用哪张表 | 谁调（例） |
|---|---|---|
| `choose_mp_linear_kernel(config)` | `_POSSIBLE_KERNELS` | `auto_gptq.py`、`auto_awq.py`、`compressed_tensors_wNa16.py` |
| `init_fp8_linear_kernel(...)` | 激活的 scale 按组时用 `_POSSIBLE_FP8_BLOCK_KERNELS`，否则 `_POSSIBLE_FP8_KERNELS` | `fp8.py`、`compressed_tensors_w8a8_fp8.py` |
| `init_int8_linear_kernel(...)` | `_POSSIBLE_INT8_KERNELS` | `compressed_tensors_w8a8_int8.py` |
| `init_wfp8_a16_linear_kernel(...)` | `_POSSIBLE_WFP8A16_KERNELS` | `compressed_tensors_w8a16_fp8.py` |
| `init_mxfp8_linear_kernel(...)`、`init_mxfp4_linear_kernel(...)`、`init_mxfp6_linear_kernel(...)`、`init_nvfp4_linear_kernel(...)` | 各自的表 | `online/`、`compressed_tensors/schemes/`、`quark/schemes/` 下对应的文件 |

表：选择函数、候选表与调用方（vLLM v0.35.0）

#### 1.4 例子：按块 FP8 从配置走到哪张表

按块 FP8 在 vLLM 里没有单独的配置类，它是 `Fp8Config`（`quantization/fp8.py`）带上 `weight_block_size` 的情形。checkpoint 的 `quantization_config` 里写了 `weight_block_size: [128, 128]`，线性层的量化方法就按块来定两个 key：

```python title="vllm/model_executor/layers/quantization/fp8.py：Fp8LinearMethod.__init__ 里定 scale 粒度的一段（v0.35.0，节选）"
self.weight_block_size = self.quant_config.weight_block_size
self.block_quant = self.weight_block_size is not None
self.act_q_static = self.quant_config.activation_scheme == "static"

if self.block_quant:
    assert not self.act_q_static
    assert self.weight_block_size is not None

    # !ref fb-act +4
    self.activation_quant_key = create_fp8_quant_key(
        static=self.act_q_static,
        group_shape=GroupShape(1, self.weight_block_size[0]),
    )
    # !ref fb-w +2
    self.weight_quant_key = create_fp8_quant_key(
        static=True, group_shape=GroupShape(*self.weight_block_size)
    )
else:
    # !ref fb-tensor
    self.weight_quant_key = kFp8StaticTensorSym
    ...
```

**说明**：

- [激活](#fb-act)是每个 token、每 128 个输入通道一个 scale（`GroupShape(1, 128)`），动态求；`Fp8Config` 的构造函数在 `weight_block_size` 不为空而 `activation_scheme` 不是 `dynamic` 时抛 `ValueError`；
- [权重](#fb-w)是每 128 × 128 一个 scale，静态，存在 checkpoint 里。源码在登记这个参数处有一行注释，说参数名 `weight_scale_inv` 是特意和 DeepSeek-V3 的 checkpoint 对齐的；
- 激活的 scale 按组，`init_fp8_linear_kernel` 于是用 `_POSSIBLE_FP8_BLOCK_KERNELS` 这张表；[不带 `weight_block_size`](#fb-tensor) 的 FP8 checkpoint 权重是按张量一个 scale，走 `_POSSIBLE_FP8_KERNELS`。

### 2. 例子：同一层在三代 GPU 上选到谁

拿 `qkv_proj`（对称 4 bit、group_size 128、bf16 激活、单卡）走一遍：

![同一层 qkv_proj 在三代 GPU 上选到哪个 kernel（按 vLLM v0.35.0 源码推出）](/img/in-post/low-bit-linear-layer-operators-selection.svg)

**说明**：

- A100 上前两个候选在 `is_supported` 就被拒，它们的最低 CC 是 90；
- H100 上 CutlassW4A8 能跑但不接 16 bit 激活，下一个 Machete 类型、group_size、形状都满足，选中；
- B200 比 H100 新，CC 是 100，过得了「最低 90」这一关，却过不了 `can_implement` 里的「正好是 90」，仍然落到 Marlin。

### 3. 候选表与排序的依据

`vllm/model_executor/kernels/linear/__init__.py` 里有九张候选表，每张是一个字典：键是平台，值是排好顺序的 kernel 类列表。九张表共 110 个条目，全表在[附录第 1 节](#1-九张候选表)，这里看最常用的两张。

| 表 | 平台 | 候选（从前往后） |
|---|---|---|
| `_POSSIBLE_KERNELS`（权重低比特整数：W4A16、W8A16、W4A8） | CUDA | `CutlassW4A8LinearKernel`<br/>`MacheteLinearKernel`<br/>`MarlinLinearKernel`<br/>`ConchLinearKernel`<br/>`ExllamaLinearKernel`<br/>`TritonW4A16LinearKernel`<br/>`HummingLinearKernel` |
| ^^ | ROCm | `RDNA3W4A16LinearKernel`<br/>`RDNAHybridW4A16LinearKernel`<br/>`TritonW4A16LinearKernel`<br/>`ConchLinearKernel`<br/>`ExllamaLinearKernel` |
| ^^ | XPU | `XPUW4A8IntLinearKernel`<br/>`XPUwNa16LinearKernel` |
| ^^ | CPU | `Dynamic4bitLinearKernel`<br/>`ZentorchWNA16LinearKernel`<br/>`CPUWNA16LinearKernel` |

表：mixed precision 的候选表（vLLM v0.35.0）

| 平台 | FP8 W8A8 的候选（从前往后） |
|---|---|
| CUDA | `FlashInferFP8ScaledMMLinearKernel`<br/>`CutlassFP8ScaledMMLinearKernel`<br/>`B12xTensorFP8ScaledMMLinearKernel`<br/>`PerTensorTorchFP8ScaledMMLinearKernel`<br/>`ChannelWiseTorchFP8ScaledMMLinearKernel`<br/>`MarlinFP8ScaledMMLinearKernel`<br/>`HummingFP8ScaledMMLinearKernel` |

表：FP8 候选表的 CUDA 一行（scale 按张量、按通道、按 token；vLLM v0.35.0）

大体上，专用的排在前面，通用的排在后面，兜底的在最后。源码里能核实的依据：

| 现象 | 依据 |
|---|---|
| 专用的排在通用的前面 | `CutlassW4A8LinearKernel` 和 `MacheteLinearKernel` 都只认 CC 90，排在从 CC 75 起都能用的 Marlin 前面。专用的做不了时自然落到通用的 |
| 需要外部包的排在后面，没装就跳过 | `ConchLinearKernel`（要 `conch-triton-kernels`）、`HummingLinearKernel`（要 `humming`）的 `can_implement` 里检查包是否装了 |
| 不做激活量化的排在做的后面 | NVFP4 表里 `FlashInferCuteDslNvFp4W4A16LinearKernel` 上方的注释：只量化权重的实现，对一个能跑 W4A4 的 checkpoint 来说是后备，不是首选 |
| 模拟实现排在有专用 kernel 的实现后面 | `EmulationNvFp4LinearKernel` 的说明：最后的兜底 |
| ROCm 上按芯片型号从专到通 | `tests/kernels/quantization/test_w4a16_kernel_selection.py` 里的说明：RDNA3（gfx1100、对称 `uint4b8`）→ Hybrid（gfx11 / gfx12）→ Triton |
| CPU 上 W8A8 优先于 W8A16 | 按块 FP8 的 CPU 列表里的注释：W8A8 preferred; falls back to W8A16 below |

表：候选表顺序背后的依据（均来自 v0.35.0 源码里的注释、类说明或条件）

表里的顺序在运行时还会动一次：**CC 是 90 时，`prioritize_humming` 把 Humming 的类挪到 Marlin 的类正前面**（`_HUMMING_PREFERRED_CAPABILITIES = frozenset({90})`）。两张表在 H100 上的实际顺序：

![H100 上 Humming 在候选表里的位置怎样变](/img/in-post/low-bit-linear-layer-operators-candidates.svg)

**说明**：

- 这次挪动对 NVFP4 影响最大。`HummingNvFp4LinearKernel` 在表里排在必定成功的模拟实现**后面**，别的 GPU 上自动选择到不了它；H100 上它被挪到 Marlin 前面，才选得到；
- **表尾放了兜底之后，再往后追加的候选要靠别的入口才能被选中**。第七章第 4 节把自己的 kernel 登记到表尾，会碰到同一个问题。

只量化权重的 NVFP4（W4A16）不完全走这张表：`init_nvfp4_linear_kernel` 在 CC 100、103 上直接指定 FlashInfer CuTe-DSL 的 W4A16 kernel，在不偏好 Humming 的 GPU 上直接指定 Marlin，只有 H100 才查表；设了 `VLLM_BATCH_INVARIANT` 时直接指定 Humming。

### 4. 按硬件和格式的判断表

把候选表和各类的条件合起来，常见组合的结果如下。每一格都可以把配置代进对应类的 `is_supported` 和 `can_implement` 推出来：

| 格式 | 硬件 | 选到 | 依据 |
|---|---|---|---|
| W4A16（对称，bf16 激活，group_size 128） | H100（CC 90） | Machete | CutlassW4A8 要 FP8 激活被拒；Machete 的类型、group_size 满足，形状是 64 / 128 的倍数 |
| ^^ | H100，形状不是 64 / 128 的倍数 | Humming（装了时），否则 Marlin | Machete 的形状检查不过；Marlin 靠补零接住 |
| ^^ | T4、A100、L4 | Marlin | CutlassW4A8、Machete 的最低 CC 是 90 |
| ^^ | B200 | Marlin | Machete 要求 CC 正好是 90 |
| ^^ | AMD MI300 | Triton W4A16 | 前两个候选只认 RDNA 架构的 gfx11 / gfx12；`rdna3_w4a16.py` 的说明写明 MI300 这类 CDNA 设备落到 Triton |
| ^^ | Intel 的 x86 CPU | CPU WNA16 | Dynamic4bit 只接 `int4` 类型；Zentorch 要 AMD Zen |
| W4A16（AWQ，`uint4` 加 zero point） | NVIDIA，CC ≥ 75 | Marlin（H100 上是 Machete） | 两者都支持 `uint4` 加 zero point |
| W4A8（`int4` 权重，FP8 激活，group_size 128） | H100 | CutlassW4A8 | 只认 CC 90、FP8 激活、bf16 输出，K 和 N 是 128 的倍数 |
| FP8，scale 按张量，激活动态量化 | H100 | CUTLASS | FlashInfer 要 CC ≥ 100；CUTLASS 要 ≥ 89 |
| ^^ | A100 | Marlin FP8（只量化权重） | CUTLASS、`torch._scaled_mm` 都要 CC ≥ 89；Marlin 把它当 W8A16 算，并打一条告警 |
| FP8，scale 按张量，激活静态量化 | B200，装了 FlashInfer | FlashInfer | CC 和 scale 粒度都满足 |
| int8 | NVIDIA | CUTLASS | `CutlassInt8ScaledMMLinearKernel` 在 CUDA 上无条件可用 |
| NVFP4、MXFP4、MXFP8、MXFP6 | 没有专用 kernel 的 GPU | 模拟实现 | 表里的 `Emulation*` 类无条件可用 |

表：常见格式与硬件组合选到的 kernel 及依据（按 vLLM v0.35.0 源码推出）

自己加一个新实现时，这张表也回答「排在哪」：只覆盖一代 GPU 或一种形状、但更快的，排在前面，做不了的情况让后面的通用实现接；适用面广的，排在专用的后面；纯解量化的兜底，排在最后。

### 5. 没有候选能用时，vLLM 怎样处理

候选全被拒时会怎样，各表不同：

| 表 | 表里有必定成功的实现吗 | 全都做不了时 |
|---|---|---|
| mixed precision、int8、FP8、按块 FP8、FP8 权重 16 bit 激活 | 没有 | 抛 `ValueError`，消息以「Failed to find a kernel that can implement the …」开头，后面每个候选一条理由 |
| NVFP4 | 有，`EmulationNvFp4LinearKernel` | 退到模拟实现，并打一条告警，列出前面每个候选不可用的理由 |
| MXFP4、MXFP8、MXFP6 | CUDA、ROCm 上有 `Emulation*`（MXFP8 的 XPU 上也有） | 退到模拟实现；MXFP4、MXFP6 的模拟实现只接几种激活格式，不在其中时仍然抛 `ValueError` |

表：各候选表在全部候选被拒时的行为（vLLM v0.35.0）

**说明**：

- **报错发生在构造模型时**，权重还没开始读，服务没上线就能看到；
- W4A16 没有兜底。把 4 bit 权重解量化成 bf16 再做矩阵乘的实现并不难写（第三章就是），但那样要读的权重字节是 4 倍，而低比特权重的收益正是少读字节。这张表宁可报错让部署者处理；
- NVFP4 的告警来自 `init_nvfp4_linear_kernel`：选中的是模拟实现、且前面有候选被拒时，打「falling back to the slow and unoptimized emulation backend」并附上理由；
- 还有两处在选择循环之前就会失败：`AutoGPTQLinearMethod.__init__` 先调 `verify_marlin_supported` 检查权重类型和 group_size 是否在 Marlin 支持的范围内，不在就抛 `ValueError`；`desc_act: true`（按激活大小重排输入通道的 GPTQ 变体）的 checkpoint 在读配置时就被 `normalize_and_validate_gptq_desc_act` 拒绝，消息是「GPTQ group activation ordering (desc_act=True) is no longer supported」。

### 6. 部署者能动的开关

| 开关 | 形式 | 在选择过程里的位置 | 作用 |
|---|---|---|---|
| `VLLM_DISABLED_KERNELS` | 环境变量，逗号分隔的类名 | 循环里的第一道检查 | 名字在列表里的候选跳过，记一条「disabled by environment variable」。九张表的选择函数都读它 |
| `--linear-backend` | 命令行参数，对应 `KernelConfig.linear_backend`，默认 `auto` | 循环之前，`_resolve_backend_kernels` | 按 `_LINEAR_BACKEND_KERNEL_MAP` 只保留属于这个后端的候选 |
| `KernelConfig.linear_backend_per_quant` | 字典，键是格式名（如 `nvfp4_w4a16`），值是后端名 | 同上，优先于 `linear_backend` | 只对一种格式指定后端 |
| `VLLM_STRICT_QUANT_SCHEME` | 环境变量，默认 0 | 候选通过前两道检查之后 | 禁止「checkpoint 要求激活量化、kernel 却不做」的回退 |
| `VLLM_BATCH_INVARIANT` | 环境变量，默认 0 | 部分选择函数和量化方法类里 | 要求一行的输出不受同批其他行影响。GPTQ 在这个模式下不选 kernel，改为解量化后走普通矩阵乘 |

表：影响低比特线性层选择的开关（vLLM v0.35.0）

**说明**：

- `--linear-backend` 的取值有 21 个：`auto` 加上 20 个后端名 `cutlass`、`flashinfer_cutlass`、`flashinfer_cutedsl`、`flashinfer_trtllm`、`flashinfer_cudnn`、`flashinfer_b12x`、`b12x`、`marlin`、`humming`、`triton`、`deep_gemm`、`torch`、`aiter`、`machete`、`fbgemm`、`conch`、`exllama`、`emulation`、`xpu`、`xpu_woq`；
- 指定的后端在这一种格式里一个 kernel 都没有时，`_resolve_backend_kernels` 打一条告警并退回不过滤的表。源码里的理由是：一个模型里常有几种格式的层（比如 NVFP4 的 MoE 投影挨着 FP8 的 attention 投影），指定的后端通常只覆盖其中一种。有 kernel 但做不了这一层时则报错。MXFP6 是例外，后端里没有它的 kernel 就直接抛 `ValueError`；
- `VLLM_DISABLED_KERNELS` 的解析只有一次 `split(",")`，不去空格。`"MacheteLinearKernel, MarlinLinearKernel"` 切出来的第二项带着前导空格，Marlin 不会被禁掉，也不会报错。写这个变量不要带空格；
- 两个删候选的开关都只能**删**，不能**排**：没有办法让 Marlin 排在 Machete 前面而又保留 Machete 作后备。

## 七、把自己的 kernel 接进 vLLM

第三章写好的 `w4a16_triton` 还只是一个 Python 函数。这一章把它接进 vLLM，让 `qkv_proj` 的前向真的调到它。先看基类要哪几个方法（第 1 节）、参数由谁准备好（第 2 节），再写包装类（第 3 节）、登记并让它被选中（第 4 节）。

### 1. 基类的方法

所有线性层 kernel 的共同基类是 `kernels/linear/base.py` 里的 `LinearKernel`：

```python title="vllm/model_executor/kernels/linear/base.py：LinearKernel（v0.35.0，节选）"
class LinearKernel(ABC, Generic[_LinearConfigT]):
    """Base class of every quantized linear kernel."""

    def __init__(self, config: _LinearConfigT) -> None:
        assert self.can_implement(config)[0]
        assert self.is_supported()[0]
        self.config = config

    @classmethod
    @abstractmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        """Whether the kernel runs on this device (the current one if
        `compute_capability` is None), and if not, why."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def can_implement(cls, config: _LinearConfigT) -> tuple[bool, str | None]:
        """Whether the kernel handles `config`, and if not, why."""
        raise NotImplementedError

    ...

    @abstractmethod
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Convert the loaded weights on `layer` in place to the kernel's format."""
        raise NotImplementedError

    @abstractmethod
    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the quantized GEMM."""
        raise NotImplementedError
```

| 方法 | 类方法还是实例方法 | 什么时候被调 | 要回答或要做什么 |
|---|---|---|---|
| `is_supported(compute_capability)` | 类方法 | 选择循环里，对每个候选 | 这台机器能不能跑：平台、GPU 代际、外部包。返回（能不能，不能的理由） |
| `can_implement(config)` | 类方法 | 选择循环里，`is_supported` 通过之后 | 这一层能不能做：权重类型、激活类型、group_size、zero point、形状。返回（能不能，理由） |
| `__init__(config, 参数名…)` | 实例方法 | 选中之后，量化方法类的 `create_weights` 里 | 记下配置和层上参数的名字 |
| `process_weights_after_loading(layer)` | 实例方法 | 权重加载完之后，每层一次 | 把 `layer` 上的参数原地换成 kernel 的布局 |
| `apply_weights(layer, x, bias)` | 实例方法 | 每次前向 | 从 `layer` 上取出重排后的参数，调 kernel，返回输出 |
| `supports_batch_invariance()` | 类方法 | 设了 `VLLM_BATCH_INVARIANT` 时选择函数过滤候选 | 一行的输出是否不受同批其他行影响。默认假 |
| `executed_activation_key(key)` | 类方法 | 选择循环里，前两项通过之后 | 层要求激活按 `key` 量化时，这个 kernel 实际按什么量化。只量化权重的 kernel 返回 `None` |
| `input_quant_key()` | 实例方法 | 构造之后，决定上游能否替它把激活量化好 | 接不接受已经量化好的激活。默认 `None`，表示自己量化 |

表：LinearKernel 的方法与调用时间（vLLM v0.35.0）

前两个是类方法，因为它们在实例化**之前**被调：选择函数拿着一堆类逐个问。两者分开的理由是输入不同：`is_supported` 只看机器，`can_implement` 看这一层。

三个家族在这个基类上各加了一点东西：

**mixed precision：`MPLinearKernel`**（`mixed_precision/MPLinearKernel.py`）。配置是一个七个字段的 dataclass：

```python title="vllm/model_executor/kernels/linear/mixed_precision/MPLinearKernel.py：MPLinearLayerConfig 与 MPLinearKernel（v0.35.0，节选）"
@dataclass(slots=True)
class MPLinearLayerConfig:
    full_weight_shape: tuple[int, int]  # [in, out]
    partition_weight_shape: tuple[int, int]
    weight_type: ScalarType
    act_type: torch.dtype
    group_size: int
    zero_points: bool
    out_type: torch.dtype | None = None


class MPLinearKernel(LinearKernel[MPLinearLayerConfig]):
    @classmethod
    @abstractmethod
    def get_min_capability(cls) -> int:
        raise NotImplementedError

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        ...
        min_capability = cls.get_min_capability()
        if compute_capability is not None and min_capability > compute_capability:
            return False, (
                f"requires capability {min_capability}, current compute "
                f" capability is {compute_capability}"
            )
        return True, None

    def __init__(
        self,
        c: MPLinearLayerConfig,
        w_q_param_name: str,
        w_s_param_name: str,
        w_zp_param_name: str | None = None,
    ) -> None:
        ...
```

**说明**：

- `full_weight_shape` 是整个权重的（输入维，输出维），`partition_weight_shape` 是这张卡上的那一份。[张量并行](# "tip: Tensor Parallelism，把一个矩阵按行或按列切到几张卡上，各算一部分再通信合并。")时两者不同；
- 子类不直接写 `is_supported`，而是实现 `get_min_capability` 返回一个最低的 compute capability，基类用它拼出 `is_supported`。其他条件（平台、上限、外部包）都写在 `can_implement` 里；
- 构造函数多收三个字符串：权重、scale、zero point 在层上的**参数名**。GPTQ 传的是 `qweight`、`scales`、`qzeros`，别的量化方法传别的名字。kernel 靠这三个名字用 `getattr(layer, name)` 取参数，所以同一个 kernel 能服务参数命名不同的几种 checkpoint 格式。

**scaled_mm：`ScaledMMLinearKernel`**（`scaled_mm/ScaledMMLinearKernel.py`）。配置按 int8 和 FP8 分成两个 dataclass；FP8 的 `FP8ScaledMMLinearLayerConfig` 有五个字段：`weight_quant_key`、`activation_quant_key`、`weight_shape`、`input_dtype`、`out_dtype`。两个 `*_quant_key` 描述 scale 的粒度和是否静态。FP8 的基类 `FP8ScaledMMLinearKernel` 把 `apply_weights` 写好了：先把激活量化成 FP8（或者接受上游已经量化好的），再调子类实现的 `apply_scaled_mm(A, B, out_dtype, As, Bs, bias, output_shape)`。**FP8 的子类通常只需要写 `is_supported`、`can_implement`、`apply_scaled_mm` 三个方法**，`process_weights_after_loading` 默认什么都不做。

**新格式**：`MxFp4LinearKernel`、`Mxfp8LinearKernel` 多一个类方法 `_supports_quant_scheme(weight_key, activation_key)`，在 `is_supported` 和 `can_implement` 之间被调，声明自己支持哪种「权重格式 × 激活格式」的组合。

### 2. 量化方法类怎样用 kernel

kernel 不直接和线性层打交道，中间隔着一个**量化方法类**。它在 `vllm/model_executor/layers/quantization/` 下，一种 checkpoint 格式一个：`auto_gptq.py`（GPTQ）、`auto_awq.py`（AWQ）、`fp8.py`（FP8）、`compressed_tensors/`（llm-compressor 产出的各种格式）、`modelopt.py`、`quark/` 等。量化方法类懂 checkpoint：有哪些张量、叫什么名字、什么形状；kernel 懂怎么算。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：两段重排的分工：量化方法类归一 checkpoint，kernel 排成自己的布局
flowchart TB
    G["<b>GPTQ checkpoint</b><br/>• 沿输入维打包"]
    A["<b>AWQ checkpoint</b><br/>• 沿输出维打包，位序不同"]
    CT["<b>compressed-tensors</b><br/>• llm-compressor 产出"]
    STD["<b>约定的布局</b><br/>• 权重、scale、zero point 三个张量<br/>• 参数名在构造 kernel 时传入<br/>• 每个张量标明输入维、输出维、打包维"]
    M["<b>Marlin 的布局</b>"]
    MC["<b>Machete 的布局</b>"]
    ME["<b>你的 kernel 的布局</b>"]
    G -- "原样登记" --> STD
    A -- "转置、换位序" --> STD
    CT -- "原样登记" --> STD
    STD -- "重排" --> M
    STD -- "重排" --> MC
    STD -- "重排" --> ME
```

上半段由量化方法类负责（AWQ 的转换是 `_convert_awq_to_standard_format`），下半段由 kernel 的 `process_weights_after_loading` 负责。所以**一个新 kernel 只要认约定的布局，三种来源的 checkpoint 就都能用**，不用改任何量化方法类。

GPTQ 的量化方法类在三个地方用到 kernel：

```python title="vllm/model_executor/layers/quantization/auto_gptq.py：AutoGPTQLinearMethod 用到 kernel 的三处（v0.35.0，节选）"
def create_weights(
    self,
    layer: torch.nn.Module,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    input_size: int,
    output_size: int,
    params_dtype: torch.dtype,
    **extra_weight_attrs,
) -> None:
    ...
    # !ref g-config +10
    mp_linear_kernel_config = MPLinearLayerConfig(
        full_weight_shape=(input_size, output_size),
        partition_weight_shape=(
            input_size_per_partition,
            output_size_per_partition,
        ),
        weight_type=self.quant_config.quant_type,
        act_type=params_dtype,
        group_size=self.quant_config.group_size,
        zero_points=False,
    )
    ...
    # !ref g-choose
    kernel_type = choose_mp_linear_kernel(mp_linear_kernel_config)
    ...
    # !ref g-qweight +11
    qweight = PackedvLLMParameter(
        data=torch.empty(
            input_size_per_partition // self.quant_config.pack_factor,
            output_size_per_partition,
            dtype=torch.int32,
        ),
        input_dim=0,
        output_dim=1,
        packed_dim=0,
        packed_factor=self.quant_config.pack_factor,
        weight_loader=weight_loader,
    )
    ...
    layer.register_parameter("qweight", qweight)
    layer.register_parameter("scales", scales)
    layer.register_parameter("qzeros", qzeros)

    # !ref g-inst +6
    if kernel_type is not None:
        self.kernel = kernel_type(
            mp_linear_kernel_config,
            w_q_param_name="qweight",
            w_s_param_name="scales",
            w_zp_param_name="qzeros",
        )

def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
    ...
    assert self.kernel is not None
    # !ref g-process
    self.kernel.process_weights_after_loading(layer)

def apply(
    self,
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    ...
    assert self.kernel is not None
    # !ref g-apply
    return self.kernel.apply_weights(layer, x, bias)
```

**说明**：

- [填配置](#g-config)：`weight_type` 来自 checkpoint 的 `bits` 和 `sym`（4 bit 对称对应 `uint4b8`，8 bit 对称对应 `uint8b128`）；`zero_points` 写死为假；
- [选 kernel](#g-choose) 在登记参数之前；
- [登记的参数是 checkpoint 的布局](#g-qweight)：`qweight` 的形状是 `[K // 8, N]`，并标明哪一维是输入、哪一维是输出、哪一维被打包。这些标注（`input_dim`、`output_dim`、`packed_dim`）是量化方法类和 kernel 之间的约定：不同 checkpoint 格式的维度顺序不同，kernel 的重排函数开头都有一行 `permute_param_layout_(x, input_dim=0, output_dim=1, packed_dim=0)`，先把参数转成自己认的顺序再动手；
- [实例化](#g-inst)时把三个参数名交给 kernel；
- [`process_weights_after_loading`](#g-process) 和 [`apply`](#g-apply) 都是一行转调。

AWQ 的量化方法类多一步：AWQ checkpoint 的 `qweight` 是 `[K, N // 8]`，沿输出维打包，每个 int32 里还是第四章第 5 节那种交错的位序。比如同一行相邻 8 列是 A、3、C、9、5、F、7、C，GPTQ 的位序会拼成 `C7F59C3A`，AWQ 存的是 `CF9375CA`。它在调 kernel 之前先用 `_convert_awq_to_standard_format` 拆开、换回顺序、沿输入维重新打包，变成和 GPTQ 一样的 `[K // 8, N]`。**量化方法类负责把各种 checkpoint 归一成一种约定的布局，kernel 负责从这种约定的布局排成自己的**。两段都是重排，分工不同。

线性层上挂了 LoRA 时，基座的矩阵乘仍走本文的 kernel：`vllm/lora/layers/base_linear.py` 的 `BaseLinearLayerWithLoRA` 先调基座层的 `quant_method.apply`，也就是上面那一行转调，最后到 kernel 的 `apply_weights`；LoRA 的低秩增量由另一组算子单独算出（`punica_wrapper.add_lora_linear`，输入是激活和各 adapter 的 A、B 矩阵），再加到这个输出上。这组算子见[《LoRA：按请求挂不同 adapter 的线性层》](/lora-operators.html)。所以写低比特 kernel 不用考虑 LoRA，LoRA 的算子也不读基座权重的低比特布局。

### 3. 把第三章的 Triton kernel 接进来

要写的东西有两块：把启动函数注册成算子，再写一个包装类。

#### 3.1 注册成算子

vLLM 默认用 `torch.compile` 编译模型，编译时要把前向录成图。`w4a16_triton` 里有断言、有 Triton 的启动调用，录不进去，所以先包成一个算子，图里只留一个节点（注册的来龙去脉见[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#三注册成-pytorch-算子)）：

```python title="vllm_w4a16_kernel.py：把 w4a16_triton 注册成算子"
BLOCK_K = 32


def _gemm(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, group_size: int) -> torch.Tensor:
    return w4a16_triton(x, qweight, scales, group_size, BLOCK_K=BLOCK_K)


# !ref lw-fake +1
def _gemm_fake(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, group_size: int) -> torch.Tensor:
    return x.new_empty(x.shape[0], qweight.shape[1])


# !ref lw-reg
direct_register_custom_op(op_name="lab_w4a16_gemm", op_func=_gemm, fake_impl=_gemm_fake)
```

- [Fake 实现](#lw-fake)只回答输出的形状和类型：M 行、N 列，类型和 x 相同；
- [注册](#lw-reg)之后，Python 里用 `torch.ops.vllm.lab_w4a16_gemm` 调它。

#### 3.2 包装类

```python title="vllm_w4a16_kernel.py：LabW4A16LinearKernel"
class LabW4A16LinearKernel(MPLinearKernel):
    @classmethod
    def get_min_capability(cls) -> int:
        return 0                                             # Triton 自己编译到当前 GPU

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if not current_platform.is_cuda():
            return False, "requires CUDA"
        if c.zero_points or c.weight_type != scalar_types.uint4b8:
            return False, f"only symmetric uint4b8 weights, got {c.weight_type}"
        # !ref lw-act +1
        if c.act_type != torch.float16:
            return False, f"only float16 activations, got {c.act_type}"
        K = c.partition_weight_shape[0]
        group_size = K if c.group_size == -1 else c.group_size
        # !ref lw-group +1
        if group_size % BLOCK_K != 0:
            return False, f"group size {group_size} is not a multiple of {BLOCK_K}"
        if K % group_size != 0:
            return False, f"input size {K} is not a multiple of group size {group_size}"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        def to_layout_a(x):                                  # [K // 8, N]
            # !ref lw-permute +1
            permute_param_layout_(x, input_dim=0, output_dim=1, packed_dim=0)
            x.data = x.data.contiguous()
            return x

        def to_group_rows(x):                                # [K // group_size, N]
            permute_param_layout_(x, input_dim=0, output_dim=1)
            x.data = x.data.contiguous()
            return x

        self._transform_param(layer, self.w_q_name, to_layout_a)
        self._transform_param(layer, self.w_s_name, to_group_rows)
        # !ref lw-zp
        self._retire_unused_zp(layer)

    def apply_weights(self, layer, x, bias=None) -> torch.Tensor:
        K, N = self.config.partition_weight_shape
        group_size = K if self.config.group_size == -1 else self.config.group_size
        w_q, w_s, _ = self._get_weight_params(layer)
        # !ref lw-2d
        x_2d = x.reshape(-1, K).contiguous()                 # 输入可能是 [batch, seq, K]
        # !ref lw-call
        y = torch.ops.vllm.lab_w4a16_gemm(x_2d, w_q, w_s, group_size)
        if bias is not None:
            y.add_(bias)
        return y.reshape(*x.shape[:-1], N)
```

**说明**，按四个方法来看：

- **`get_min_capability` 返回 0**：Triton 按当前 GPU 现编译，没有哪一代不能跑；
- **`can_implement` 逐条写出第三章 kernel 的限制**：
  - 只减固定的 8，所以只接对称的 `uint4b8`；
  - kernel 里 `w` 转成 fp16，和 x 相乘要同类型，所以[只接 fp16 激活](#lw-act)。Llama 3 8B 默认是 bf16，要加 `--dtype float16` 启动；
  - 一个 K 块不能跨组，所以 [group_size 要是 32 的倍数](#lw-group)。这就是第三章启动函数里的那条断言，提前到选 kernel 时检查；
- **`process_weights_after_loading` 不重排 4 bit 数**：第三章的 kernel 直接读布局 A，也就是 GPTQ checkpoint 的 `[K // 8, N]`。仍要[统一维度顺序](#lw-permute)，因为 compressed-tensors 的 checkpoint 是输出维在前的 `[N, K // 8]`，要转置过来，并让内存连续。[zero point 用不到](#lw-zp)，标成不用；
- **`apply_weights` 只整理形状**：输入可能是 `[batch, seq, K]`，先[摊成二维](#lw-2d)再[调算子](#lw-call)，加上 bias，恢复原来的形状。

#### 3.3 `qkv_proj` 走一遍

拿 Llama 3 8B 的 `qkv_proj`，GPTQ 4 bit、group_size 128、`--dtype float16`：

| 时刻 | 谁调 | 数据 |
|---|---|---|
| 构造层 | `choose_mp_linear_kernel` 调 `can_implement` | 配置：`partition_weight_shape` = (4096, 6144)，`weight_type` = `uint4b8`，`act_type` = fp16，`group_size` = 128，`zero_points` = 假。$$128 \bmod 32 = 0$$，$$4096 \bmod 128 = 0$$，返回真 |
| 加载后 | `AutoGPTQLinearMethod.process_weights_after_loading` | `qweight` 是 `(512, 6144)` 的 int32，`scales` 是 `(32, 6144)` 的 fp16，都原样留下 |
| 每次前向 | `AutoGPTQLinearMethod.apply` | x 是 `[M, 4096]` 的 fp16；算子返回 `[M, 6144]` |

表：qkv_proj 在 LabW4A16LinearKernel 下的三个时刻

和 Marlin 那一层比，前后两步是同样的调用，差别全在中间：Marlin 把 `(512, 6144)` 排成 `(256, 12288)`，这里不动。省下了重排，代价是第四章第 12 节列的那些：同一个 int32 要读 8 次，解包指令也多。它的用处是跑通接入、给后面的优化版本当对照，不是替换 Marlin。

这个包装类只在 CPU 上用 vLLM v0.35.0 的基类和选择函数核对过接法，kernel 换成了第三章的 CPU 参考实现；没有在 GPU 上随完整的 vLLM 运行。

### 4. 登记，并让它被选中

#### 4.1 登记：树内与树外

在 vLLM 仓库里加 kernel，直接改 `kernels/linear/__init__.py`：把类插进候选表里合适的位置。不在仓库里的 kernel 用 `register_linear_kernel` 往表里加候选：

```python title="vllm/model_executor/kernels/linear/__init__.py：register_linear_kernel（v0.35.0，节选）"
def register_linear_kernel(
    kernel_class: type,
    platform: PlatformEnum,
    kernel_type: str = "mp",
) -> None:
    ...
    if kernel_type == "mp":
        if platform not in _POSSIBLE_KERNELS:
            _POSSIBLE_KERNELS[platform] = []
        # !ref r-append
        _POSSIBLE_KERNELS[platform].append(kernel_class)
    elif kernel_type == "int8":
        ...
    else:
        raise ValueError(f"Unrecognized kernel type: {kernel_type}")
```

**说明**：

- `kernel_type` 有八个取值，对应九张表里的八张：`mp`、`int8`、`fp8`、`fp8_block`、`mxfp8`、`nvfp4`、`mxfp4`、`mxfp6`。`_POSSIBLE_WFP8A16_KERNELS` 没有对应的取值；
- 插件平台的枚举值是 `PlatformEnum.OOT`，九张表里都没有这个键。不登记的话，选择函数取到空表，直接抛 `ValueError`；
- [追加到表尾](#r-append)：在一个已有候选的平台上登记，新 kernel 只有在前面的都做不了时才会被选中；
- v0.35.0 的测试 `test_register_oot_linear_kernel`（`test_scaled_mm_kernel_selection.py`）做的就是这件事：登记一个四个方法全是空壳的 int8 类，再断言选中的是它。

#### 4.2 做成插件

登记要在每个 vLLM 进程里、构造模型之前执行。vLLM 启动时会执行 `vllm.general_plugins` 这个入口点（entry point）下的所有函数，把登记写成一个函数、挂上去就行：

```python title="vllm_w4a16_kernel.py：登记函数"
def register() -> None:
    from vllm.model_executor.kernels.linear import register_linear_kernel

    register_linear_kernel(LabW4A16LinearKernel, PlatformEnum.CUDA, "mp")
```

```toml title="插件包的 pyproject.toml（节选）"
[project.entry-points."vllm.general_plugins"]
lab_w4a16 = "vllm_w4a16_kernel:register"
```

#### 4.3 登记了还不够：前面的候选先被选中

`qkv_proj` 在 H100 上，登记之后的候选表是：

```text title="W4A16 候选表在 H100 上的实际顺序，末尾是登记进来的"
CutlassW4A8 → Machete → Humming → Marlin → Conch → ExLlama → Triton → LabW4A16
```

问到 Machete 就返回了，轮不到最后一个。两种办法：

- **不改 vLLM**：用 `VLLM_DISABLED_KERNELS` 把前面能用的都禁掉。激活是 fp16，ExLlama 也能用，要一起列上：

```bash title="让 LabW4A16LinearKernel 被选中（一行里不能有空格）"
VLLM_DISABLED_KERNELS=MacheteLinearKernel,HummingLinearKernel,MarlinLinearKernel,ConchLinearKernel,ExllamaLinearKernel,TritonW4A16LinearKernel \
  vllm serve <GPTQ 4 bit 的 Llama 3 8B> --dtype float16
```

- **改 vLLM 源码**：把类插到 `_POSSIBLE_KERNELS` 里想要的位置，位置按第六章第 3 节的排序依据定。

禁用对整个进程生效：每个 W4A16 层都会走它，形状或分组不满足的层没有别的候选可用，启动时报 `ValueError`。有没有真的选中，用[第八章第 3 节](#3-怎样确认每一层选中了哪个-kernel)的办法确认。

### 5. 写一个新 kernel 的清单

把前面几节合起来，给 vLLM 加一个 W4A16 kernel 要交的东西：

| 要交的 | 写在哪 | 内容 |
|---|---|---|
| kernel 本身 | `csrc/quantization/<名字>/`，或 Python 文件里的 Triton kernel，或外部包 | 按自己的布局读权重、解量化、乘加。内层循环见《GPU Kernel 工程》 |
| 重排函数 | kernel 旁边（CUDA kernel 或 PyTorch 代码） | 输入是约定的布局（沿输入维打包的 `[K // 8, N]`），输出是 kernel 的布局。直接读约定布局的 kernel 不用写 |
| 包装类 | `kernels/linear/mixed_precision/<名字>.py`，继承 `MPLinearKernel` | `get_min_capability`、`can_implement`、`process_weights_after_loading`、`apply_weights`；调 Python 写的 kernel 时先注册成算子 |
| 登记 | `kernels/linear/__init__.py`：导入、加进 `_POSSIBLE_KERNELS` 的某个位置、加进 `_LINEAR_BACKEND_KERNEL_MAP`、加进 `__all__`；树外用 `register_linear_kernel` | 位置按第六章第 3 节的排序依据定 |
| 测试 | `tests/kernels/quantization/` | 第八章的三类 |

表：给 vLLM v0.35.0 加一个 W4A16 kernel 要交的东西

`can_implement` 里要逐项回答的问题，照已有实现列出来就是：在哪个平台上、哪几代 GPU；激活是什么类型；权重类型和有没有 zero point；group_size 取哪几个值；形状要是多少的倍数，不满足时补零还是拒绝；张量并行切开之后每张卡的那一份还满不满足；依赖的外部包装了没有。**每一条不满足都返回一句人能读懂的理由**，因为全部候选被拒时，这些理由就是部署者看到的错误信息。

## 八、测试与验收

### 1. 三类测试

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：重排测试与矩阵乘测试各比什么
flowchart TB
    Q["<b>随机权重，量化成 q 和 scale</b>"]
    PR["<b>Python 写的参考重排</b>"]
    KR["<b>被测的重排函数</b>"]
    EQ["<b>重排测试</b><br/>• 整数逐元素相等<br/>• 没有容忍度"]
    DQ["<b>解量化后的权重 ŵ</b><br/>• 用 torch.matmul 乘 x"]
    KM["<b>被测的 kernel</b><br/>• 读重排后的权重，乘同一个 x"]
    CL["<b>矩阵乘测试</b><br/>• 差别在容忍度以内"]
    Q --> PR --> EQ
    Q --> KR --> EQ
    KR -- "重排已经确认是对的" --> KM --> CL
    Q --> DQ --> CL
```

`tests/kernels/quantization/` 下有 58 个文件，和线性层有关的可以分成三类：

| 类别 | 测什么 | 和什么比 | 例 |
|---|---|---|---|
| 重排 | 重排函数的输出 | 用 Python 写的参考重排，逐元素相等 | `test_marlin_gemm.py` 的 `test_gptq_marlin_repack`<br/>`test_triton_w4a16.py` 的 `…repacks_layout` |
| 矩阵乘 | kernel 的输出 | 激活 × **解量化后的权重**，用 `torch.matmul` | `test_marlin_gemm.py` 的 `test_marlin_gemm`<br/>`test_machete_mm.py`<br/>`test_cutlass_scaled_mm.py`<br/>`test_triton_w4a16.py` |
| 选择 | 给定配置和平台，选到的类名 | 写死的期望类名 | `test_w4a16_kernel_selection.py`<br/>`test_scaled_mm_kernel_selection.py`<br/>`test_nvfp4_kernel_selection.py`<br/>`test_mxfp4_kernel_selection.py` 等 |

表：tests/kernels/quantization/ 下线性层相关的三类测试（vLLM v0.35.0）

重排测试是这类算子特有的。Marlin 的写法：

```python title="tests/kernels/quantization/test_marlin_gemm.py：test_gptq_marlin_repack（v0.35.0，节选）"
# Quantize
_, q_w, _ = gptq_quantize_weights(b_weight, quant_type, group_size)

# Pack to GPTQ format
q_w_gptq = gptq_pack(q_w, quant_type.size_bits, size_k, size_n)

# Pack to Marlin format
weight_perm = get_weight_perm(quant_type.size_bits)
# !ref t-ref +3
marlin_q_w_1 = marlin_weights(
    q_w, size_k, size_n, quant_type.size_bits, weight_perm
)
...
# !ref t-gpu +3
marlin_q_w_2 = ops.gptq_marlin_repack(
    q_w_gptq, size_k, size_n, quant_type.size_bits
)
torch.accelerator.synchronize()

# !ref t-eq
torch.testing.assert_close(marlin_q_w_1, marlin_q_w_2)
```

**说明**：

- [参考](#t-ref)是纯 Python 写的同一个重排：`get_weight_perm` 用几行循环生成置换表，`marlin_weights` 按表换序再打包。它在 `vllm/model_executor/layers/quantization/utils/marlin_utils_test.py`，读它比读 CUDA 源码更容易看懂 Marlin 的布局；
- [被测的](#t-gpu)是 CUDA kernel；
- [比较](#t-eq)是整数张量的逐元素相等，没有容忍度。**重排要么完全对，要么错**。

把重排和矩阵乘分开测，是因为两者错了的症状一样（输出不对）而原因不同。重排有参考实现可以精确比对，先把它钉死，矩阵乘的测试里出了问题才能确定是内层循环的事。

### 2. 容忍度

矩阵乘测试的参考是「激活 × 解量化后的权重」，不是未量化的权重（第三章第 3 节）。剩下的误差来自浮点累加的顺序和精度，各测试取的容忍度不同：

| 测试 | 误差指标 | 容忍度 |
|---|---|---|
| `test_marlin_gemm.py` 的 `test_marlin_gemm` | 平均绝对误差 ÷ 参考的平均绝对值（`compute_max_diff`） | 小于 0.04 |
| `test_machete_mm.py` | `torch.testing.assert_close` | `rtol` 0.1（激活是 8 bit 类型时 0.2）<br/>`atol` 取 $$\min(0.05\sqrt{K},\ 1)$$，有 zero point 时取 1 |
| `test_triton_w4a16.py` 的 `…matches_reference` | `assert_close` | `rtol` 0.01，`atol` 0.01 |
| `test_cutlass_scaled_mm.py`（FP8，其中一组） | `assert_close` | `rtol` 0.5，`atol` 0.15 |
| `test_cutlass_scaled_mm.py`（int8，其中一组） | `assert_close` | `rtol` 0.1，`atol` 1.0 |

表：矩阵乘测试的容忍度（vLLM v0.35.0）

**说明**：

- Machete 的 `atol` 随 $$\sqrt{K}$$ 增长：测试里的注释说，累加的维度越大，舍入误差越多；有 zero point 时再放宽，因为 Machete 先乘 scale 再减 zero point（第四章第 4 节），在 0 附近会多出噪声；
- 这些容忍度比 RMSNorm 那类算子（[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)）宽得多。原因是 fp16 / bf16 下几千项的累加本身误差就不小，kernel 和参考的累加顺序又不同。**容忍度宽意味着它查不出小错**，所以重排要单独用逐元素相等来测；
- `test_marlin_tile_padding.py` 专门测补零：各格式各有一个 `…_padded_round_trip` 用例，对不对齐的形状把补零、重排、矩阵乘、切掉多余列整条路走一遍。

### 3. 怎样确认每一层选中了哪个 kernel

测试过了，部署时还要确认真的用上了。v0.35.0 里能看的地方：

| 手段 | 怎么做 | 能看到什么 |
|---|---|---|
| DEBUG 日志 | 启动前设 `VLLM_LOGGING_LEVEL=DEBUG` | `Using … for mixed-precision linear`（每种 kernel 一行）<br/>`Using … for AutoGPTQLinearMethod`<br/>scaled_mm 的 `Selected … for …` |
| 告警 | 默认日志级别就有 | Marlin 补零的告警<br/>激活回退的告警（`… runs … activations as unquantized`）<br/>NVFP4 退到模拟实现的告警 |
| 读层对象 | 遍历模型的 `named_modules()`，读每层的 `quant_method.kernel`（FP8 是 `quant_method.fp8_linear`） | 每一层选中的 kernel 实例 |
| 启动报错 | 读 `ValueError` 的消息 | 每个候选被拒的理由 |

表：确认低比特线性层选中了哪个 kernel 的手段（vLLM v0.35.0）

选择成功时，被跳过的候选为什么被跳过**不记日志**：`failure_reasons` 随函数返回被丢弃。要回答「为什么没选 Machete」，只能把这一层的配置代进 Machete 的 `can_implement` 自己推一遍，像第六章第 2 节那张图那样。选择是逐层的，同一个模型里形状不同的层可能选到不同的 kernel，日志按 kernel 名去重，不说哪一层选了哪一个；逐层确认要读层对象。各套选择机制在可观测性上的比较见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)，排查流程见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

## 九、本文小结

**回到开头的问题：线性层算子为什么和 RMSNorm 不一样？** 因为它的权重要按 kernel 的要求排在显存里，kernel 和这份排好的权重绑在了一起：

| | RMSNorm | 低比特线性层 |
|---|---|---|
| kernel 读什么 | 这一次的输入，加一个很小的权重向量 | 这一次的输入，加一大块压缩过的权重 |
| 对显存里的排法有没有要求 | 没有，普通张量就行 | 有，每个 kernel 各不相同 |
| 换一个实现要动什么 | 什么都不用动 | 把权重重新排一遍 |
| 什么时候定用哪个 | 随时可以换 | 加载时定，之后不能换 |
| 自己写一个要交什么 | kernel | kernel、重排函数、声明能处理哪些格式的包装类 |

表：低比特线性层比 RMSNorm 多绑了什么

开头说的「多出三样东西」都来自这一点：权重是压缩的，所以要读懂格式；排法是 kernel 定的，所以要重排；不是每种格式都能处理，所以要声明能力。全文要点：

1. **名字和组成**：W 后面是权重的 bit 数，A 后面是激活的 bit 数。低比特权重存成「整数 + 每组一个 scale」，前向四步：解包、减偏置、乘 scale、矩阵乘。
2. **难点是不把解包结果写回显存**：`qkv_proj` 一步只搬 13.0 MB，先解包写回再乘要搬 113.6 MB。代价是一个 K 块必须落在同一组里，否则用错 scale 而不报错。
3. **布局、重排函数、内层循环是一套**：同一份 4 bit 权重，Marlin、Machete、Triton、CPU 各有各的排法，字节数相同、顺序不同。读错布局不报错，只是结果错。
4. **所以 kernel 在加载时选一次**：选定之后权重被重排，checkpoint 的布局不在显存里了。运行中能切换的（AMD 的 hybrid kernel、FlashInfer 与 DeepGEMM 的组合），都是因为两个 kernel 共用一种布局。
5. **部署者选格式看三件事**：
   - 一步的 token 数 M：H100 上约 164 以下 W4A16 最快，以上 FP8 W8A8 最快；
   - GPU 代际：FP8 W8A8 从 CC 89 起，按块 FP8 从 90 起，W4A4 从 100 起，更老的卡退回 16 bit 激活；
   - 激活分布：有异常值时 FP8 比 int8 稳。
6. **vLLM 选 kernel 看候选表**：从前往后，取第一个 `is_supported` 和 `can_implement` 都通过的。专用的在前、通用的在后。W4A16、int8、FP8 全都不行时启动报错，四种新格式退到模拟实现。
7. **接一个新 kernel**：注册成算子，实现四个方法，按约定的布局写重排（能直接读约定布局就不用重排），登记进候选表。登记在表尾的，前面的候选能用就轮不到它。重排用逐元素相等来测，矩阵乘和「激活 × 解量化后的权重」比。

**落地顺序**：

1. 先定布局：一个 int32（或一个字节）里装哪几个数，scale 和 zero point 怎么排，是否需要补齐；
2. 用 PyTorch 写出重排函数和一个解量化再矩阵乘的参考前向，在 CPU 上和 `F.linear` 对上；
3. 写 kernel 和 GPU 上的重排，重排先和 PyTorch 版逐元素对上，再测矩阵乘；可以先写第三章那样直接读 checkpoint 布局的 Triton 版，作为后面优化版本的对照；
4. 写包装类，把 `can_implement` 的每一条限制写清理由；
5. 登记进候选表，定位置，补选择测试；
6. 在真实 checkpoint 上启动，读层对象确认每一层选中的是它。

配套代码：[`operator-development/low-bit-linear/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/low-bit-linear)，`w4a16_linear.py` 是第三章的 W4A16 实现和两种布局的对比，`scaled_mm.py` 是 int8 与 FP8 的 scaled_mm，`format_roofline.py` 是第五章第 1 节三种格式的时间下界，`triton_w4a16.py` 是第三章第 7 节的 Triton kernel 和对拍，`vllm_w4a16_kernel.py` 是第七章第 3 节的包装类和登记函数。前两个脚本只依赖 PyTorch，第三个只用 Python 标准库，都在笔记本的 CPU 上就能跑；`triton_w4a16.py` 要装 Triton 3.8 以上，有 NVIDIA 显卡时直接运行，没有时用 `TRITON_INTERPRET=1` 在 CPU 上解释执行；`vllm_w4a16_kernel.py` 要装 vLLM v0.35.0 并有 NVIDIA 显卡；第四章讲的 Marlin、Machete、CUTLASS 等真实 kernel 需要 NVIDIA 显卡，本文只读它们的源码，没有运行。

## 十、自测

1. 一组 8 个权重里最大的是 0.35、最小的是 −0.56，对称 4 bit 量化（整数范围 −8 到 7）。scale 取多少？权重 0.21 存下来的值（`uint4b8`）是多少，解回来是多少？

   <details markdown="1"><summary>答案</summary>
   scale 取 $$\max(0.35 \div 7,\ 0.56 \div 8) = \max(0.05,\ 0.07) = 0.07$$。$$0.21 \div 0.07 = 3$$，q = 3，存储值是 $$3 + 8 = 11$$，解回来是 $$3 \times 0.07 = 0.21$$。
   </details>

2. 8 个存储值按下标 0 到 7 依次是 8、8、8、8、8、8、8、9，沿这一维打包成一个 int32，十六进制是多少？对应的 8 个整数 q 是什么？

   <details markdown="1"><summary>答案</summary>
   第 i 个占第 4i 到 4i+3 位，下标 7 在最高 4 位，所以是 `0x98888888`。q = u − 8，是七个 0 和一个 1。
   </details>

3. Llama 3 8B 的 `qkv_proj`（输入维 4096、输出维 6144，对称 4 bit）的 `qweight` 在 GPTQ checkpoint、Marlin、Triton W4A16 三种布局下各是什么形状？字节数各是多少？

   <details markdown="1"><summary>答案</summary>
   GPTQ checkpoint 是 `(512, 6144)`，沿输入维每 8 个打包；Marlin 是 `(256, 12288)`，即 `[K // 16, N * 16 // 8]`；Triton W4A16 是 `(4096, 768)`，沿输出维打包。三者都是 int32，字节数都是 $$4096 \times 6144 \div 2 = 12{,}582{,}912$$。
   </details>

4. 同一个 GPTQ 4 bit checkpoint（对称、group_size 128、bf16 激活），`qkv_proj` 在 H100、A100、B200 上各选到哪个 kernel？

   <details markdown="1"><summary>答案</summary>
   H100 选 `MacheteLinearKernel`：`CutlassW4A8LinearKernel` 要求 FP8 激活被拒，Machete 的类型、group_size、形状都满足。A100 选 `MarlinLinearKernel`：前两个候选的最低 CC 是 90，`is_supported` 不过。B200 也选 Marlin：前两个候选的 `can_implement` 要求 CC 正好是 90。
   </details>

5. 一个 group_size 为 256 的对称 4 bit 权重、bf16 激活的层，在 NVIDIA GPU 上 Marlin、Machete、Triton W4A16 三者谁的 `can_implement` 会通过（只看 group_size 这一项）？

   <details markdown="1"><summary>答案</summary>
   只有 Triton W4A16。Marlin 支持 −1、32、64、128；Machete 在 bf16 激活下支持 −1、64、128；Triton W4A16 支持 −1、16、32、64、128、256（其中 16 只在 ROCm 上）。
   </details>

6. 一个 FP8 checkpoint 部署在 A100 上，启动日志里出现一条告警，说某个 kernel「runs … activations as unquantized」。选中的是哪个 kernel？设 `VLLM_STRICT_QUANT_SCHEME=1` 再启动会怎样？

   <details markdown="1"><summary>答案</summary>
   选中的是 `MarlinFP8ScaledMMLinearKernel`：A100 的 CC 是 80，CUTLASS 的 FP8 kernel 和 `torch._scaled_mm` 都要 89 及以上，Marlin 只量化权重、把这一层当 W8A16 算，`executed_activation_key` 返回 `None`，于是打这条告警。设了 `VLLM_STRICT_QUANT_SCHEME=1` 后这个回退被禁止，Marlin 被跳过；它后面的 `HummingFP8ScaledMMLinearKernel` 的 `executed_activation_key` 同样返回 `None`，装没装 Humming 都过不了。候选全部被拒，启动时抛 `ValueError`。
   </details>

7. 一个树外硬件插件调用 `register_linear_kernel(MyKernel, PlatformEnum.OOT, "mp")` 登记了一个 W4A16 kernel，但没有登记任何 FP8 kernel。在这个平台上加载一个 FP8 checkpoint 会怎样？

   <details markdown="1"><summary>答案</summary>
   抛 `ValueError`。`_POSSIBLE_FP8_KERNELS` 里没有 `PlatformEnum.OOT` 这个键，选择函数用 `.get(current_platform._enum, [])` 取到空表，循环一次都不执行，直接走到末尾的 `raise`，消息里的理由列表是空的。要支持 FP8，得再用 `kernel_type="fp8"`（按块的用 `"fp8_block"`）登记一个 kernel。
   </details>

8. Llama 3 8B 的 `qkv_proj`（K = 4096、N = 6144）在 H100 SXM 上、M = 16 时，BF16 和 W4A16（group_size 128）的访存下界各约多少微秒？换成 FP8 W8A8，算力下界和访存下界各约多少，受谁限制？（3.35 TB/s，BF16 989 TFLOPS，FP8 1979 TFLOPS）

   <details markdown="1"><summary>答案</summary>
   BF16 读写 $$50{,}331{,}648 + 16 \times 4096 \times 2 + 16 \times 6144 \times 2 = 50{,}659{,}328$$ 字节，约 15.12 µs；W4A16 是 $$12{,}976{,}128 + 131{,}072 + 196{,}608 = 13{,}303{,}808$$ 字节，约 3.97 µs。FP8 的 FLOPs 是 $$2 \times 16 \times 4096 \times 6144 = 805{,}306{,}368$$，算力下界约 0.41 µs；字节 $$25{,}165{,}824 + 65{,}536 + 196{,}608 = 25{,}427{,}968$$，访存下界约 7.59 µs，受访存限制。
   </details>

9. 一个 DeepSeek-V3 那样按块量化的 FP8 checkpoint（`weight_block_size: [128, 128]`），部署在 L4（CC 89）上，不设任何开关，线性层选到哪个 kernel？激活按什么精度算？

   <details markdown="1"><summary>答案</summary>
   `MarlinFP8ScaledMMLinearKernel`，激活按 16 bit 算（W8A16），并打一条激活回退的告警。按块的表里排在它前面的四个都要 Hopper 或更新：FlashInfer 与 DeepGEMM 的组合只认 90，DeepGEMM 要 90、10.x 或 12.x，CUTLASS 按块要 90 起，B12x 要 12.x。Marlin FP8 从 75 起可用，`executed_activation_key` 返回 `None`。
   </details>

10. 第三章第 7 节的 Triton kernel 里，`group_size = 32`，把 `BLOCK_K` 从 32 改成 64、去掉启动函数里的断言，`qkv_proj`（K = 4096）的结果会怎样？decode 时 M = 1、`BLOCK_M = 16`，一个 program 里 `tl.dot` 算的行有几行是真的？

   <details markdown="1"><summary>答案</summary>
   结果错但不报错：每轮只读第 `k0 // 32` 行 scale，一个 64 行的 K 块后 32 行属于下一组，用的是前一组的 scale，K 方向一半的权重乘错 scale。M = 1 时 16 行里只有 1 行是真的，其余 15 行由 `m_mask` 读成 0、不写回。
   </details>

11. 把第七章的 `LabW4A16LinearKernel` 登记进 vLLM，H100 上加载一个 GPTQ 4 bit（对称、group_size 128）的 Llama 3 8B，不加任何别的参数。`qkv_proj` 会选到它吗？列出两个原因。

   <details markdown="1"><summary>答案</summary>
   不会。第一，`register_linear_kernel` 把它追加到表尾，前面的 Machete 能用就先返回了。第二，Llama 3 8B 默认是 bf16，`can_implement` 只接 fp16 激活，就算轮到它也会被拒。要用上它，得加 `--dtype float16`，并用 `VLLM_DISABLED_KERNELS` 禁掉前面能用的候选。
   </details>

## 十一、附录：全表备查

### 1. 九张候选表

W4A16 等 mixed precision 的一张在第六章第 3 节，其余八张如下。表里没有列出的平台，就是没有那个键（比如 NVFP4 没有 CPU 和 XPU），选择函数取到空表，结果是报错。同一个类可以出现在多张表里。

| 表 | 平台 | 候选（从前往后） |
|---|---|---|
| `_POSSIBLE_INT8_KERNELS` | CPU | `ZentorchInt8ScaledMMLinearKernel`<br/>`CPUInt8ScaledMMLinearKernel` |
| ^^ | CUDA | `CutlassInt8ScaledMMLinearKernel`<br/>`TritonInt8ScaledMMLinearKernel`<br/>`HummingInt8ScaledMMLinearKernel` |
| ^^ | ROCm | `AiterInt8ScaledMMLinearKernel`<br/>`TritonInt8ScaledMMLinearKernel` |
| ^^ | XPU | `TritonInt8ScaledMMLinearKernel` |
| `_POSSIBLE_FP8_KERNELS`（scale 按张量、按通道、按 token） | CUDA | `FlashInferFP8ScaledMMLinearKernel`<br/>`CutlassFP8ScaledMMLinearKernel`<br/>`B12xTensorFP8ScaledMMLinearKernel`<br/>`PerTensorTorchFP8ScaledMMLinearKernel`<br/>`ChannelWiseTorchFP8ScaledMMLinearKernel`<br/>`MarlinFP8ScaledMMLinearKernel`<br/>`HummingFP8ScaledMMLinearKernel` |
| ^^ | ROCm | `AiterHipbMMPerTokenFp8ScaledMMLinearKernel`<br/>`AiterPreshuffledPerTokenFp8ScaledMMLinearKernel`<br/>`AiterPerTokenFp8ScaledMMLinearKernel`<br/>`AiterTritonPerTensorFp8ScaledMMLinearKernel`<br/>`ROCmFP8ScaledMMLinearKernel`<br/>`PerTensorTorchFP8ScaledMMLinearKernel`<br/>`RowWiseTorchFP8ScaledMMLinearKernel`<br/>`ChannelWiseTorchFP8ScaledMMLinearKernel` |
| ^^ | CPU | `CPUFP8W8A8ScaledMMLinearKernel`<br/>`CPUFp8PerTensorScaledMMLinearKernel`<br/>`CPUFp8ChannelWiseScaledMMLinearKernel`<br/>`PerTensorTorchFP8ScaledMMLinearKernel`<br/>`ChannelWiseTorchFP8ScaledMMLinearKernel` |
| ^^ | XPU | `XPUW8A16FP8LinearKernel`<br/>`XPUW8A8FP8LinearKernel`<br/>`PerTensorTorchFP8ScaledMMLinearKernel`<br/>`ChannelWiseTorchFP8ScaledMMLinearKernel` |
| `_POSSIBLE_FP8_BLOCK_KERNELS`（scale 按块） | CUDA | `FlashInferFp8DeepGEMMDynamicBlockScaledKernel`<br/>`DeepGemmFp8BlockScaledMMKernel`<br/>`CutlassFp8BlockScaledMMKernel`<br/>`B12xFp8BlockScaledMMKernel`<br/>`MarlinFP8ScaledMMLinearKernel`<br/>`HummingFP8ScaledMMLinearKernel`<br/>`TritonFp8BlockScaledMMKernel`<br/>`BlockWiseTorchFP8ScaledMMLinearKernel` |
| ^^ | ROCm | `AiterFp8BlockScaledMMKernel`<br/>`TritonFp8BlockScaledMMKernel` |
| ^^ | CPU | `CPUFp8W8A8BlockScaledMMKernel`<br/>`CPUFp8BlockScaledMMKernel` |
| ^^ | XPU | `XPUFp8BlockScaledMMKernel`<br/>`TritonFp8BlockScaledMMKernel`<br/>`BlockWiseTorchFP8ScaledMMLinearKernel` |
| `_POSSIBLE_WFP8A16_KERNELS`（FP8 权重、16 bit 激活） | CUDA | `HummingFP8ScaledMMLinearKernel`<br/>`MarlinFP8ScaledMMLinearKernel` |
| ^^ | ROCm、CPU | 空列表（源码注释：To be added） |
| ^^ | XPU | `XPUW8A16FP8LinearKernel` |

表：scaled_mm 的四张候选表（vLLM v0.35.0）

| 表 | 平台 | 候选（从前往后） |
|---|---|---|
| `_POSSIBLE_MXFP8_KERNELS` | CUDA | `FlashInferCutedslMxfp8LinearKernel`<br/>`FlashInferCutlassMxfp8LinearKernel`<br/>`MarlinMxfp8LinearKernel`<br/>`B12xMxfp8LinearKernel`<br/>`EmulationMxfp8LinearKernel`<br/>`HummingMxfp8LinearKernel`<br/>`FlashInferTrtllmMxfp8LinearKernel`<br/>`TorchMxFp8LinearKernel` |
| ^^ | ROCm | `AiterFlyDSLMxfp8LinearKernel`<br/>`AiterTritonMxfp8LinearKernel`<br/>`RocmDotScaledMxfp8LinearKernel`<br/>`EmulationMxfp8LinearKernel` |
| ^^ | XPU | `XPUMxFp8LinearKernel`<br/>`TorchMxFp8LinearKernel`<br/>`EmulationMxfp8LinearKernel` |
| `_POSSIBLE_NVFP4_KERNELS` | CUDA | `FlashInferCuteDslNvFp4LinearKernel`<br/>`FlashInferCutlassNvFp4LinearKernel`<br/>`FlashInferB12xNvFp4LinearKernel`<br/>`CutlassNvFp4LinearKernel`<br/>`FlashInferCuteDslNvFp4W4A16LinearKernel`<br/>`MarlinNvFp4LinearKernel`<br/>`FlashInferTrtllmNvFp4LinearKernel`<br/>`FlashInferCudnnNvFp4LinearKernel`<br/>`FbgemmNvFp4LinearKernel`<br/>`B12xNvFp4LinearKernel`<br/>`B12xNvFp4W4A16LinearKernel`<br/>`TorchNvFp4LinearKernel`<br/>`EmulationNvFp4LinearKernel`<br/>`HummingNvFp4LinearKernel` |
| ^^ | ROCm | `EmulationNvFp4LinearKernel` |
| `_POSSIBLE_MXFP6_KERNELS` | CUDA | `HummingMxFp6LinearKernel`<br/>`EmulationMxfp6LinearKernel` |
| ^^ | ROCm | `EmulationMxfp6LinearKernel` |
| `_POSSIBLE_MXFP4_KERNELS` | CUDA | `FlashInferMxFp4LinearKernel`<br/>`MarlinMxFp4LinearKernel`<br/>`HummingMxFp4LinearKernel`<br/>`B12xMxFp4LinearKernel`<br/>`EmulationMxfp4LinearKernel` |
| ^^ | ROCm | `Rdna3W4A8MxFp4LinearKernel`<br/>`AiterMxfp4LinearKernel`<br/>`EmulationMxfp4LinearKernel` |
| ^^ | XPU | `XPUMxFp4LinearKernel`<br/>`TorchMxFp4LinearKernel` |

表：四种新格式的候选表（vLLM v0.35.0）

### 2. 各量化格式要求的 compute capability

第五章第 2 节的图来自候选表各个类的 `is_supported` 里（mixed precision 家族是 `get_min_capability`）。数字都是 CC，12.x 是 RTX Pro 6000、DGX Spark 这一类：

| 格式 | 激活也低精度的 kernel：要求的 CC | 只量化权重的后备：要求的 CC |
|---|---|---|
| int4 权重（W4A16，或 W4A8） | W4A8 的 CutlassW4A8（FP8 激活）：只认 90<br/>Humming 的 W4A8（int8 或 FP8 激活）：75 起，要装包 | Machete：只认 90<br/>Marlin：75 起<br/>Humming：75 起，要装包<br/>ExLlama：60 起，只接 fp16 激活<br/>Triton W4A16：不限 |
| W8A8 int8 | CUTLASS int8：`is_supported` 只查是不是 CUDA；C++ 入口 `cutlass_scaled_mm` 按 CC 分派，最低一档是 sm75<br/>Triton int8：不限 | 无 |
| W8A8 FP8，按张量 / 按通道 / 按 token | CUTLASS：89 起（89 要 CUDA 12.4，90 起要 CUDA 12.0）<br/>`torch._scaled_mm`：89 起<br/>FlashInfer：100 起，只接按张量的 scale<br/>B12x：12.x | Marlin FP8：75 起，按 W8A16 算<br/>Humming：75 起 |
| W8A8 FP8，按块 | FlashInfer 与 DeepGEMM 的组合：只认 90<br/>DeepGEMM：90、10.x、12.x，还要装了包、`VLLM_USE_DEEP_GEMM` 开着、nvcc ≥ 12.9<br/>CUTLASS 按块：90 起<br/>`torch._scaled_mm` 按块：只认 90<br/>B12x：12.x<br/>Triton 按块：不限，但排在 Marlin、Humming 后面 | Marlin FP8：75 起<br/>Humming：75 起 |
| NVFP4（W4A4） | CUTLASS NVFP4：100 到 129（且编进了对应的 SM、CUDA runtime ≥ 12.8）<br/>FlashInfer CuTe-DSL、TRTLLM、`torch._scaled_mm`：10.x<br/>FlashInfer Cutlass、FlashInfer cuDNN、fbgemm：100 起<br/>B12x：12.x | Marlin NVFP4：75 起<br/>FlashInfer CuTe-DSL W4A16：100、103、12.x<br/>Humming：75 起<br/>模拟实现：不限 |
| MXFP4 | FlashInfer：100 起，要有 CuTe DSL<br/>B12x：12.x | Marlin：75 起<br/>Humming：75 起<br/>模拟实现：不限 |

表：各量化格式在 NVIDIA GPU 上要求的 compute capability（按 vLLM v0.35.0 各 kernel 的 is_supported 逐个读出）

### 3. `kernels/linear/` 的目录

vLLM v0.35.0 把线性层的 kernel 放在 `vllm/model_executor/kernels/linear/` 下，按格式分目录：

| 目录 | 格式 | 基类 | 文件 |
|---|---|---|---|
| `mixed_precision/` | 权重低比特整数，激活 bf16 / fp16（W4A16、W8A16），或激活 FP8（W4A8） | `MPLinearKernel` | `marlin.py`、`machete.py`、`exllama.py`、`conch.py`、`cutlass.py`、`triton_w4a16.py`、`humming.py`、`cpu.py`、`dynamic_4bit.py`、`zentorch.py`、`xpu.py`、`rdna3_w4a16.py`、`rdna_hybrid_w4a16.py` |
| `scaled_mm/` | int8 或 FP8 的权重与激活，带 scale | `Int8ScaledMMLinearKernel`、`FP8ScaledMMLinearKernel`、`Fp8BlockScaledMMLinearKernel` | `cutlass.py`、`flashinfer.py`、`pytorch.py`、`triton.py`、`deep_gemm.py`、`marlin.py`、`b12x.py`、`humming.py`、`aiter.py`、`rocm.py`、`cpu.py`、`xpu.py`、`zentorch.py` |
| `mxfp4/`、`mxfp6/`、`mxfp8/`、`nvfp4/` | 第二章第 8 节的四种格式 | `MxFp4LinearKernel` 等 | 各有 `emulation.py`，另有 `flashinfer.py`、`marlin.py`、`humming.py` 等 |
| `cute_dsl/` | 不是低比特格式：用 [CuTe DSL](# "tip: NVIDIA CUTLASS 提供的 Python DSL，用 Python 写 Tensor Core 上的 GEMM kernel，运行时编译。") 写的 bf16 小矩阵乘（`ll_bf16.py`、`skinny_gemm.py` 等，MoE 的路由层等处用） | 无 | 不在任何候选表里，由模型代码直接调用 |

表：vLLM v0.35.0 的 kernels/linear/ 目录

[^q0]: 因为每个 kernel 要求权重按它自己的方式排在显存里，而重排是不可逆的一次性操作。选中 kernel 之后，`process_weights_after_loading` 把 checkpoint 布局的权重（GPTQ 是沿输入维每 8 个 4 bit 数装一个 int32）排成这个 kernel 的布局：Marlin 排成 16 × 64 的 tile、每个 int32 装一个线程在 Tensor Core 里持有的 8 个元素，Machete 按 64 × 128 的块预打包，Triton W4A16 改成沿输出维打包；scale 和 zero point 也各有各的处理。之后显存里只有这一种布局，别的 kernel 读不了；想在运行中换，要么重新加载并重排，要么同时存两份（Llama 3 8B 的 4 bit 线性层权重一份约 3.5 GB）。选择只看形状、类型、group_size 等配置，不看权重数值，所以在构造层、权重还没读进来时就能做。详见[第四章](#四现有实现的做法)。
[^q1]: 四个方法，外加登记。`is_supported`（mixed precision 家族里是 `get_min_capability`，由基类拼成 `is_supported`）和 `can_implement(config)` 是类方法，在构造线性层、选择函数遍历候选表时被调，各返回（能不能，不能的理由）；`process_weights_after_loading(layer)` 在权重加载完之后每层调一次，把层上的参数原地换成 kernel 的布局；`apply_weights(layer, x, bias)` 在每次前向被调，从层上取参数、调 kernel、返回输出。然后把类加进 `kernels/linear/__init__.py` 里对应的候选表（树外用 `register_linear_kernel`，追加到表尾，前面的候选能用就轮不到它）。kernel 是 Python 函数时，先注册成算子，编译时才能录进图里。详见[第七章](#七把自己的-kernel-接进-vllm)。
[^q2]: 看格式。mixed precision（W4A16 等）、int8、FP8 的候选表里没有必定成功的实现，全部被拒时 `choose_mp_linear_kernel` 或 `choose_scaled_mm_linear_kernel` 抛 `ValueError`，消息里每个候选一条理由，发生在构造模型时。NVFP4、MXFP4、MXFP8、MXFP6 的表里有 `Emulation*` 类（解量化成 bf16 再做普通矩阵乘），`is_supported` 无条件为真，专用 kernel 都不可用时退到它；NVFP4 退到它时打一条告警并列出前面各候选不可用的理由。详见[第六章](#六vllm-怎样选-kernel)的「没有候选能用时，vLLM 怎样处理」一节。
