---
layout: post
series: operator-development
title: "算子开发（13）：采样算子——每步按请求选实现"
subtitle: "Sampling Operators: Choosing an Implementation per Step from the Batch's Requests"
tags: [Operator, Kernel, vLLM, Sampling, Speculative Decoding, Structured Output, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-08-27
---

> **更新 @2026-12-19**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

模型每一步算完，给每个请求留下一行数，词表里每个 token 一个。从这行数里挑出下一个 token，就是**采样**。

最快的办法是一个 kernel 做完「删掉不要的 token」和「随机抽一个」。可是批里只要混进一个带 `seed` 的请求，或者一个要贪心的请求，这个 kernel 就用不了，整批都得换成另一套。而请求每一步都在进进出出。本文的核心问题是：

> **采样为什么不能像线性层、attention 那样在启动时就定下实现？[^q0] 每步才能定的选择写在哪里，代价是什么？[^q1] 投机解码的验证怎样保证输出的分布和不投机时完全一样？[^q2]**

读完本文，应该能自己写一种采样 kernel 并接进 vLLM，说得出 vLLM v0.35.0 里几种采样实现各是怎么做的、每步怎样在它们之间选；也能写出语法约束的屏蔽和投机解码的验证，知道它们放在哪、会不会影响选择。

## 一、总览

本文按**一行 logits 怎样变成一个 token** 组织：先把最普通的采样写出来，再看怎样写得快、每步怎样挑实现；然后往前看抽之前对 logits 的改写，往后看投机解码时怎样验证草稿。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：采样从计算走到每步的选择，再到前后的改写与验证
flowchart TB
    subgraph GA["普通的采样（第二至六章）"]
        direction TB
        C2["<b>采样算什么（第二章）</b><br/>• 5 行 logits 变成 5 个 token<br/>• 温度、top-k、top-p、抽样<br/>• 加噪声取最大"]
        C3["<b>自己写（第三章）</b><br/>• 排序版的过滤<br/>• 每个请求自己的 seed<br/>• 最小的 Triton kernel"]
        C4["<b>不排序的过滤（第四章）</b><br/>• 找一个门槛<br/>• 先抽再核对<br/>• 请求少时一行切几段"]
        C5["<b>每步怎样选（第五章）</b><br/>• 五个请求逐个加进来<br/>• 四个条件<br/>• 判断只读 CPU 上的数"]
        C6["<b>接进 vLLM（第六章）</b><br/>• 改四处<br/>• 要满足什么"]
        C2 -- "写成代码" --> C3
        C3 -- "排序太慢" --> C4
        C4 -- "两种各有做不到的事" --> C5
        C5 -- "自己加一种" --> C6
    end
    subgraph GB["抽之前和投机解码（第七、八章）"]
        direction TB
        C7["<b>抽之前的改写（第七章）</b><br/>• 语法约束的 bitmask<br/>• 惩罚、温度、min-p 的先后<br/>• 整批一个 kernel"]
        C8["<b>投机解码的验证（第八章）</b><br/>• 接受、拒绝、重抽<br/>• 分布为什么不变<br/>• 四个 kernel 接力"]
        C7 -- "一个请求有好几行 logits 时" --> C8
    end
    subgraph GC["验收与代价（第九、十章）"]
        direction TB
        C9["<b>测试（第九章）</b><br/>• 两种随机的实现怎么比<br/>• 怎样确认走了哪条路"]
        C10["<b>每步才选的代价（第十章）</b><br/>• 每步的判断、常备的候选<br/>• 结果会随拼批变<br/>• 要测的组合变多"]
        C9 -- "要付什么" --> C10
    end
    C6 -- "抽之前还有一串改写" --> C7
    C8 -- "怎么验" --> C9
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    classDef c fill:#e8f5e9,stroke:#2e7d32
    class C2,C3,C4,C5,C6 a
    class C7,C8 b
    class C9,C10 c
```

**说明**：

- **普通的采样 ① 算什么**：五个请求各带一组参数，手算一遍（[第二章](#二采样算什么)）。
- **普通的采样 ② 自己写**：先用排序写对，再把抽样写成 Triton（[第三章](#三自己写采样)）。
- **普通的采样 ③ 不排序**：vLLM 和 FlashInfer 各用一种办法（[第四章](#四不排序的过滤)）。
- **普通的采样 ④ 每步怎样选**：哪个请求会让整批换路（[第五章](#五每步怎样选实现)）。
- **普通的采样 ⑤ 接进 vLLM**：加一种新的 kernel 要写什么（[第六章](#六把一种新的采样-kernel-接进-vllm)）。
- **抽之前**：语法约束、惩罚、min-p 在哪里做（[第七章](#七抽之前对-logits-的改写)）。
- **投机解码**：一次验几个草稿 token（[第八章](#八投机解码的验证)）。
- **测试**：每次结果都不同的东西怎么测（[第九章](#九测试与验收)）。
- **代价**：每步才选要付哪四样（[第十章](#十每步才选的代价)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 采样算什么 | 5 行 logits<br/>四步<br/>加噪声取最大 |
| 三 | 自己写 | 排序版过滤<br/>两种抽法<br/>每个请求的 seed<br/>Triton kernel |
| 四 | 不排序的过滤 | 找一个门槛（甩掉大多数、并列、−∞、top-p）<br/>先抽再核对（中点、三个函数）<br/>一行切成几段<br/>两条路的差别 |
| 五 | 每步怎样选 | 两次判断<br/>五个请求逐个加<br/>默认参数的影响<br/>按卡分开采样 |
| 六 | 接进 vLLM | 要改的四处<br/>要满足什么<br/>测试怎么写 |
| 七 | 抽之前的改写 | bitmask<br/>logit bias、惩罚、min-p 与先后<br/>怎样整批做<br/>对选择的影响 |
| 八 | 投机解码的验证 | 逐个验<br/>分布为什么不变<br/>vLLM 的四个 kernel<br/>每步怎样选中 |
| 九 | 测试与验收 | 四类测试<br/>确认走了哪条路 |
| 十 | 每步才选的代价 | 四项代价 |
| 十一 | 本文小结 |  |
| 十二 | 自测 | 10 道题 |
| 十三 | 附录 | 启动时的检查、过滤的几种实现、噪声的精度、CPU 与 XPU、验证方法、测试文件 |

表：本文的章节安排

版本：vLLM v0.35.0（依赖 PyTorch 2.14.0、FlashInfer 0.7.6.post1）。练习代码在笔记本 CPU 上就能跑。

## 二、采样算什么

### 1. 7 个 token，5 行 logits

还是前几篇的那一批：R0 有 3 个 token（t0–t2），R1–R4 各 1 个（t3–t6）。模型最后一层给每个要预测的位置输出一行 **logits**：词表里每个 token 一个数，越大表示模型越倾向它。

![7 个 token 里只有 5 行 logits 进采样，每行带自己的参数](/img/in-post/sampling-operators-rows.svg)

为了能手算，词表只留 6 个 token。为了不和 t0–t6 混淆，下文把词表里的 token 叫「词」，编号 0 到 5。

五个请求的参数各不相同，这是本文要反复用的：

- **R0**：温度、top-k、top-p 都开了；
- **R1**：只开 top-p；
- **R2**：带了 `seed`，要求重跑结果一样；
- **R3**：贪心，直接取最大的，不要随机；
- **R4**：[结构化输出](# "tip: 要求模型的输出符合某种格式，比如一个 JSON schema。做法是每一步只允许抽语法允许的 token。")，语法这一步只允许词 1、3、4。

### 2. 四步：温度、top-k、top-p、抽样

![R0 的一行 logits 依次经过温度、top-k、top-p，得到抽样用的概率](/img/in-post/sampling-operators-four-steps.svg)

1. **温度**（τ）：每个数除以 τ。τ 小于 1，差距拉大，更倾向第一名；τ 等于 0 约定为贪心；
2. **top-k**：只留最大的 k 个；
3. **top-p**：从大到小累加概率，一过 p 就停，后面的全删；
4. **抽样**：剩下的换成概率，按概率抽一个。

每个参数怎样取值，见[《输出形态的扩展：采样参数与结构化输出》的「采样参数」一章](/output-shapes-sampling-and-structured-output.html#二采样参数每个请求用自己的规则)。

### 3. 加噪声取最大：不用算概率也能抽

第 4 步照字面做，要先对整行求和、做除法得到概率，再累加，看随机数落在哪一段。还有个办法只要扫一遍：**给每个词加一个随机数，取最大的那个**。

![Gumbel-max：logits 加噪声后取最大，两次手算](/img/in-post/sampling-operators-gumbel.svg)

这个随机数不能随便取，要按下面的式子算，它叫 Gumbel 噪声，这种抽法叫 **Gumbel-max**：

$$
g_i = -\ln(-\ln u_i)
$$

$$u_i$$ 是 0 到 1 之间的均匀随机数，每个词各取一个。这样抽到每个词的概率，和先算概率再抽一模一样。

可以这么理解：每个词一个闹钟，logit 越大响得越早，但有随机性，谁先响选谁。

- $$z_i + g_i$$ 最大，等价于 $$-\ln u_i / e^{z_i}$$ 最小，后者就是闹钟 i 响的时刻；
- 这个时刻服从指数分布，快慢是 $$e^{z_i}$$；
- 几个独立的指数分布里，第 i 个最先到的概率是 $$e^{z_i} / \sum_j e^{z_j}$$，正是 softmax 给它的概率。

写成循环：

```python title="Gumbel-max 采样（纯 Python 循环，一行）"
best, best_i = -math.inf, -1
for i in range(V):
    if z[i] == -math.inf:
        continue
    g = -math.log(-math.log(u[i]))     # u[i] 是 0 到 1 之间的均匀随机数
    if z[i] + g > best:
        best, best_i = z[i] + g, i
```

**好处**：

- **不用先求和**。每个词只看自己，词表可以切成很多块一起算；
- **贪心顺手就有**。不加噪声就是取最大，一批里贪心和随机的可以混着算；
- **噪声可以现算**。不用保存随机数发生器，第三章会用到。

## 三、自己写采样

### 1. 排序版的 top-k / top-p

把一行从小到大排好，要删的就全在左边：

![排序版的 top-k / top-p 过滤](/img/in-post/sampling-operators-filter-by-sort.svg)

```python title="排序版的过滤（PyTorch，CPU）"
def filter_by_sort(logits, k, p):
    """logits: [B, V]；k: [B] 整数；p: [B] 浮点。"""
    s, idx = logits.sort(dim=-1)                                   # 从小到大
    # !ref fs-kth +1
    kth = s.gather(1, (logits.shape[-1] - k).unsqueeze(1))
    s = s.masked_fill(s < kth, -INF)                               # top-k
    # !ref fs-tail
    tail = s.softmax(-1).cumsum(-1) <= (1 - p).unsqueeze(1)
    tail[:, -1] = False                                            # 至少留一个
    s = s.masked_fill(tail, -INF)                                  # top-p
    return torch.empty_like(logits).scatter_(-1, idx, s)           # 放回原位置
```

- [倒数第 k 个数](#fs-kth)就是 top-k 的门槛。不想做 top-k 的行传 `k = 词表大小`；
- [从左往右累加](#fs-tail)，不超过 `1 - p` 的那一截是尾巴，删掉。不想做 top-p 的行传 `p = 1`；
- 一次处理整批，每行用自己的 k 和 p。

五行都过滤一遍（R4 先屏蔽掉语法不允许的词，R0 先除以温度）：

```text title="sampling.py 的输出（PyTorch 2.2.2，CPU；左边是过滤后的 logits，右边是概率）"
R0 [4.0, 2.0, '-inf', '-inf', '-inf', '-inf'] [0.8808, 0.1192, 0.0, 0.0, 0.0, 0.0]
R1 ['-inf', 1.95, '-inf', 2.3, 1.32, '-inf'] [0.0, 0.3388, 0.0, 0.4808, 0.1804, 0.0]
R2 [1.0, 2.0, '-inf', 1.5, '-inf', 0.5] [0.1674, 0.4551, 0.0, 0.276, 0.0, 0.1015]
R3 [0.5, 0.0, 3.0, 1.0, -1.0, 2.0] [0.0496, 0.0301, 0.6048, 0.0819, 0.0111, 0.2225]
R4 ['-inf', 1.0, '-inf', 2.0, 0.0, '-inf'] [0.0, 0.2447, 0.0, 0.6652, 0.09, 0.0]
```

### 2. 两种抽法，分布一样

```python title="按概率抽与 Gumbel-max（PyTorch，CPU）"
def sample_multinomial(logits, generator=None):
    return torch.multinomial(logits.softmax(-1), 1, generator=generator).view(-1)


def sample_gumbel(logits, generator=None):
    u = torch.rand(logits.shape, generator=generator, dtype=torch.float64)
    g = -torch.log(-torch.log(u.clamp_min(1e-300)))
    return (logits.double() + g).argmax(-1)
```

拿 R0 过滤后的那一行，两种各抽 20 万次：

```text title="sampling.py 的输出（PyTorch 2.2.2，CPU；节选）"
理论     [0.8808, 0.1192, 0.0, 0.0, 0.0, 0.0]
按概率抽 [0.8825, 0.1175, 0.0, 0.0, 0.0, 0.0]
Gumbel   [0.8813, 0.1187, 0.0, 0.0, 0.0, 0.0]
```

频率都对得上，被删掉的词一次都没出现。但逐次看，两边抽到的并不相同：用的随机数不一样。这叫**统计等价**，采样算子之间比对，比的就是这个。

### 3. 每个请求自己的 seed

R2 带了 `seed = 42`，它要的是：同样的 prompt、同样的 seed，重跑得到同样的输出，**不管这次和谁拼在一批**。

![共用随机数发生器与由 seed 计算噪声的对比](/img/in-post/sampling-operators-noise-source.svg)

上半部分是普通的随机数发生器，R2 的结果取决于前面有几行。给每个带 seed 的请求单独配一个发生器也行，但要一行一行地生成噪声，还要跨步保存它们的状态。

下半部分的办法更好：把 seed、位置、词的编号三个整数搅在一起，直接**算**出噪声。

```python title="由（seed，位置，词的编号）算出噪声（纯 Python）"
def mix(h):
    """把 32 位整数打散（MurmurHash3 的收尾步骤）。"""
    h ^= h >> 16
    h = h * 0x85EBCA6B & 0xFFFFFFFF
    h ^= h >> 13
    h = h * 0xC2B2AE35 & 0xFFFFFFFF
    return h ^ (h >> 16)


def noise(seed, pos, token):
    h = mix(mix(mix(seed) ^ pos) ^ token)
    u = ((h >> 8) + 0.5) / (1 << 24)           # 落在 0 和 1 之间，取不到两端
    return -math.log(-math.log(u))


def sample_row(row, seed, pos, greedy=False):
    best, best_i = -INF, -1
    for i, z in enumerate(row):
        if z == -INF:
            continue
        # !ref sr-greedy
        s = z if greedy else z + noise(seed, pos, i)
        if s > best:
            best, best_i = s, i
    return best_i
```

`mix` 是一个散列函数：输入差一点，输出就完全不同，看起来和随机数没有区别；输入相同，输出一定相同。

```text title="sampling.py 的输出（PyTorch 2.2.2，CPU；R2 连续 10 个位置；节选）"
位置 5–14 [1, 3, 0, 1, 3, 5, 1, 3, 3, 1]
再来一遍  [1, 3, 0, 1, 3, 5, 1, 3, 3, 1]
seed = 43 [1, 3, 3, 0, 1, 3, 0, 3, 3, 3]
贪心（R3） 2
理论       [0.1674, 0.4551, 0.0, 0.276, 0.0, 0.1015]
5 万个 seed [0.1676, 0.4521, 0.0, 0.2772, 0.0, 0.1031]
```

重跑结果相同，换个 seed 就不同；5 万个 seed 各抽一次，频率和理论值一致。[贪心的行](#sr-greedy)不加噪声，走的是同一段代码。

### 4. 最小的 Triton kernel

加噪声取最大很适合 GPU：一行切成几块，每块各求各的最大值，再比一次。

![Gumbel-max 的两个 kernel：每块求最大，再合并](/img/in-post/sampling-operators-block-max.svg)

```python title="每块求最大的 Triton kernel"
@triton.jit
def block_max_kernel(logits_ptr, seed_ptr, pos_ptr, temp_ptr, max_ptr, idx_ptr,
                     vocab, num_blocks, BLOCK: tl.constexpr):
    # !ref tg-pid +1
    row, block = tl.program_id(0), tl.program_id(1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    mask = token < vocab
    z = tl.load(logits_ptr + row * vocab + token, mask=mask, other=-float("inf"))
    # !ref tg-greedy
    if tl.load(temp_ptr + row) != 0.0:                    # 贪心的行不加噪声
        seed = tl.load(seed_ptr + row).to(tl.uint32)
        pos = tl.load(pos_ptr + row).to(tl.uint32)
        # !ref tg-noise +2
        h = mix(mix(mix(seed) ^ pos) ^ token.to(tl.uint32))
        u = ((h >> 8).to(tl.float32) + 0.5) / 16777216.0
        z = z - tl.log(-tl.log(u))
    best, i = tl.max(z, axis=0, return_indices=True)
    tl.store(max_ptr + row * num_blocks + block, best)
    tl.store(idx_ptr + row * num_blocks + block, block * BLOCK + i)
```

```python title="合并各块的 Triton kernel"
@triton.jit
def combine_kernel(max_ptr, idx_ptr, out_ptr, num_blocks, N: tl.constexpr):
    row = tl.program_id(0)
    block = tl.arange(0, N)
    best = tl.load(max_ptr + row * num_blocks + block, mask=block < num_blocks, other=-float("inf"))
    # !ref tg-comb
    _, i = tl.max(best, axis=0, return_indices=True)
    tl.store(out_ptr + row, tl.load(idx_ptr + row * num_blocks + i))
```

**说明**：

- 第一个 kernel 的网格是（行数 × 块数），[每个 program 认领一行里的一块](#tg-pid)；
- [贪心的行跳过整段噪声](#tg-greedy)，于是一批里贪心和随机的行混着算；
- [噪声](#tg-noise)和上一节 Python 版的算法完全一样，`mix` 在这里写成 Triton 函数，几十个词一起算；
- 第二个 kernel 每行一个 program，[从各块的最大值里挑出最大的一块](#tg-comb)，查出它对应哪个词。

```text title="triton_gumbel.py 的输出（Triton 3.9.0，TRITON_INTERPRET=1，在 CPU 上解释执行）"
R0 各块最大 [5.85, -inf] 在 [0, 4] -> 0
R1 各块最大 [6.44, 0.11] 在 [3, 4] -> 3
R2 各块最大 [3.69, 0.2] 在 [1, 5] -> 1
R3 各块最大 [3.0, 2.0] 在 [2, 5] -> 2
R4 各块最大 [1.32, -0.96] 在 [1, 4] -> 1
和 Python 版相同 True
400 个 seed 和 Python 版相同 True 换个块大小也相同 True
```

最后一行说明，结果和怎样切块无关。这里是解释器在 CPU 上模拟，只说明算得对，没有在 GPU 上跑过，也不说明快慢。

vLLM 的 `gumbel_sample`（`vllm/v1/worker/gpu/sample/gumbel.py`）也是这样两个 kernel，块大小 1024，散列函数用的是完整的 MurmurHash3，seed 是 64 位。没带 seed 的请求，入队时随机分配一个，照样走这条路。

## 四、不排序的过滤

排序版每行都要把整个词表排一遍。Llama 3 有 128256 个词，而我们只想知道最大的几十个是谁，它们之间谁先谁后并不重要。

### 1. 找一个门槛

#### 1.1 三分法

要留 3 个，就找一个数，恰好有 3 个比它大：

![用三分法给 R0 找 top-k = 3 的门槛](/img/in-post/sampling-operators-find-threshold.svg)

```python title="三分法找 top-k 的门槛（纯 Python，没有相等的数时）"
def topk_threshold(row, k):
    """找一个门槛，使得大于它的数正好 k 个（没有相等的数时）。"""
    finite = [z for z in row if z > -INF]
    if len(finite) <= k:
        return -INF
    lo, hi = min(finite), max(finite)
    while True:
        a, b = lo + (hi - lo) / 3, lo + (hi - lo) * 2 / 3
        na, nb = sum(z > a for z in row), sum(z > b for z in row)
        if na == k:
            return a
        if nb == k:
            return b
        if nb > k:
            lo = b
        elif na > k:
            lo = a
        if na < k:
            hi = a
        elif nb < k:
            hi = b
```

vLLM 的 Triton 过滤 `apply_top_k_top_p_triton` 就是这个办法，一行一个 program，算法出自论文 [Qrita](# "tip: Qrita: High-performance Top-k and Top-p Algorithm for GPUs using Pivot-based Truncation and Selection，arXiv 2602.01518。")。照上面的代码写还有两个问题：每一轮都要扫整行；遇到相等的数会死循环。下面逐个解决。

#### 1.2 先甩掉绝大多数，之后只扫剩下的

词表有十几万个词，要的只有几十个。先扫一遍求出平均值和标准差，估一个**偏低**的门槛，把超过它的抄进一个小缓冲区：

![先用均值和标准差估一个门槛，把超过它的 3 个数抄进缓冲区](/img/in-post/sampling-operators-pre-cut.svg)

- **倍数怎样来**：把 logits 当成正态分布，「最大的那 k / V 比例从平均值往上几个标准差算起」是一张固定的表，按 k / V 查；
- **为什么有意估低**：估低了只是多抄几个，估高了就会漏掉该留的。源码估低 15%（top-p 估低 25%；第 3 节切段的那套 kernel 不估）；
- **平均值只看前 8192 个词**，不扫整行；
- **抄出来的不多于 k 个**，说明这一行不像正态分布，退回去，每一轮都扫整行。结果仍然对，只是慢。

#### 1.3 相等的数：数着留

第 k 名和第 k+1 名一样大时，没有哪个门槛能正好隔出 k 个：

![第 3 名有三个并列时，Triton 版正好留 3 个，排序版留 5 个](/img/in-post/sampling-operators-ties.svg)

所以源码数的时候多记两样：比门槛大的那些数里，最小的是几、有几个。设大于门槛的有 n 个，其中最小的有 m 个：

- n ≥ k，而 n − m < k：第 k 名就是这个最小的数，它要留 m − (n − k) 个；
- 其他情况：门槛高了或低了，继续三分。

图里 n = 5、m = 3、k = 3，留 3 − (5 − 3) = 1 个。

#### 1.4 −∞ 与轮数上限

- **−∞ 不算进平均值，也不算进个数**。不然有语法约束的行，平均值直接变成 −∞，估不出门槛；
- **不是 −∞ 的数本来就不到 k 个**：一个都不删，直接返回；
- **最多 18 轮**。三分时区间每轮缩到原来的三分之一，18 轮后只剩约四亿分之一，再找下去没有意义；写死上限也保证不会死循环。

#### 1.5 top-p：把「数个数」换成「加概率」

top-p 用同样的框架，三处不同：

| | top-k | top-p |
|---|---|---|
| 比门槛大的，统计什么 | 有几个 | 概率加起来多少 |
| 够了的条件 | 达到 k | 达到 p |
| 每轮取几个门槛 | 两个（三分） | 一个（取中点） |

表：vLLM 的 Triton 过滤里，top-k 与 top-p 的差别（一行一个 program 时）

一行两样都开时先做 top-k，留下的再做 top-p，次序和第二章的四步一致。

> [!NOTE] 另一种找法：按位分桶
> 一个数的高几位先决定它落在哪个桶里。数一遍每个桶有几个数，从大往小累加，就知道第 k 大的数在哪个桶，其余的桶整个丢掉，再按下面几位接着分。扫两三遍就找到门槛，同样不用排序。这叫 radix select。三分法每轮要看剩下的数重新取门槛，按位分桶的轮数由位数定死，和数据怎样分布无关。

### 2. 先抽再核对

#### 2.1 做法，以及分布为什么不变

另一种办法更省：反正最后只要一个词，干脆**先抽一个，再看它够不够格**。

![FlashInfer 的先抽再核对：R1 用三次抽到一个够格的词](/img/in-post/sampling-operators-sample-then-check.svg)

- **够格**：比它大的词，概率加起来还没到 p，说明它在该留的那一截里；
- **不够格**：它和比它小的词都不该留，以后不再抽它们，在剩下的里重抽。

每次重抽删掉的都是本来就该删的词，所以最后抽到每个词的概率，和先过滤再抽一样。

```python title="先抽再核对（纯 Python，一行）"
def sample_then_check(probs, k, p, draws):
    """probs：一行概率。draws：依次取用的均匀随机数。"""
    low, high, total = 0.0, 1.0, 1.0
    while True:
        u, acc = next(draws) * total, 0.0
        for i, q in enumerate(probs):                       # 在概率大于 low 的词里抽一个
            if q > low:
                acc, x = acc + q, i
                if acc > u:
                    break
        # !ref sc-mid
        mid = (probs[x] + high) / 2
        bigger = [q for q in probs if q > probs[x]]         # 比它大的有几个、加起来多少
        above = [q for q in probs if q > mid]
        ok = len(bigger) < k and sum(bigger) < p
        if ok:
            return x
        if len(above) < k and sum(above) < p:
            low, high, total = probs[x], mid, sum(bigger)   # 不大于它的全部排除
        else:
            low, total = mid, sum(above)                    # 连中点都太低，直接跳到中点
```

```text title="sampling.py 的输出（PyTorch 2.2.2，CPU；R1，top-p = 0.8；节选）"
  在概率大于 0.0 的词里抽到 5，比它大的加起来 0.91，重抽
  在概率大于 0.05 的词里抽到 0，比它大的加起来 0.83，重抽
  在概率大于 0.08 的词里抽到 3，比它大的加起来 0，留下
理论     [0.0, 0.3388, 0.0, 0.4808, 0.1804, 0.0]
10 万次  [0.0, 0.3404, 0.0, 0.4784, 0.1812, 0.0] 平均 1.18 轮
```

#### 2.2 多试一个中点，防的是运气差

不够格时，上面的代码没有直接重抽，而是[多试了一个更高的门槛](#sc-mid)：抽中的概率和区间上限的中点。连这个中点都不够格，就一次把它以下的全部排除。

R1 的词表太小，用不上它。换一行 10 个词的：

![先抽再核对：第 3 轮的中点一次排除词 3 到词 7](/img/in-post/sampling-operators-midpoint.svg)

- 第 1、2 轮的中点太高，比它大的加起来不到 60%，说明**中点以下还有该留的词**，不能跳，只能排除抽中的那个；但区间上限降到了中点，下一轮的中点就更低；
- 第 3 轮的中点降到 0.146，比它大的已经有 70%，中点以下的都不该留，于是一次排除 5 个词。

它对平均轮数几乎没有影响，压低的是最坏情况：

```text title="threshold_details.py 的输出（Python 3.12，CPU；节选）"
== 4. 随机抽时中点省多少（2000 个词，概率正比于 1/名次，各 400 次）==
top-p = 0.9：不用中点平均 1.11 轮、最多 3 轮；用中点平均 1.11 轮、最多 3 轮
top-p = 0.5：不用中点平均 1.73 轮、最多 5 轮；用中点平均 1.73 轮、最多 5 轮
top-p = 0.1：不用中点平均 2.99 轮、最多 8 轮；用中点平均 2.92 轮、最多 5 轮
```

一批要等最慢的那一行，所以最坏情况也要管。真正决定轮数的是 p：每一轮抽中该留的词，概率不低于 p，p 越小越容易重抽。

#### 2.3 vLLM 调的是哪个函数

这是 [FlashInfer](# "tip: 一个外部的 GPU kernel 库，提供 attention、低比特矩阵乘、通信、采样等 kernel。") 的做法。vLLM 按这一批开了什么，调它三个函数中的一个：

```python title="vllm/v1/sample/ops/topk_topp_sampler.py：flashinfer_sample（v0.35.0，节选）"
assert not (k is None and p is None)
if k is None:
    # Top-p only.
    probs = logits.softmax(dim=-1, dtype=torch.float32)
    next_token_ids = flashinfer.sampling.top_p_sampling_from_probs(
        probs, p, deterministic=True
    )
elif p is None:
    # Top-k only.
    probs = logits.softmax(dim=-1, dtype=torch.float32)
    next_token_ids = flashinfer.sampling.top_k_sampling_from_probs(
        probs, k, deterministic=True
    )
else:
    # Both top-k and top-p.
    next_token_ids = flashinfer.sampling.top_k_top_p_sampling_from_logits(
        logits, k, p, deterministic=True
    )

return next_token_ids.view(-1)
```

- **只有 top-p**：就是 2.1 节的过程；
- **只有 top-k**：核对的条件换成「比它大的不到 k 个」；
- **两者都有**：FlashInfer 先用另一个 kernel 做掉 top-k，剩下的再按 top-p 先抽再核对。R0、R1、R4 拼在一批时就是这样。

### 3. 请求少时，把一行切成几段

一行一个 program 有个问题：请求少的时候，GPU 大部分闲着。

![小批量时每行一个 program 与每行切 16 段的对比](/img/in-post/sampling-operators-split-row.svg)

所以 vLLM 的 Triton 过滤里还有一次按批大小的选择：

- 不超过 64 行时，**只开 top-p 的行**切成几段并行扫。段数由 `_topp_split_count` 按 SM 数和每段的长度定，最多 32 段。找门槛的办法也换了：不先估，每轮同时试 8 个按等比排开的门槛，固定找 5 轮；
- 开了 top-k 的行不切。它们先甩掉了绝大多数词，剩下的一个 program 扫得过来；
- 一批里两种行都有时，两套 kernel 都跑，各管各的行。

```python title="vllm/v1/sample/ops/topk_topp_triton.py：_topp_split_count（v0.35.0）"
def _topp_split_count(batch_size: int, vocab_size: int, num_sm: int) -> int:
    splits = 1
    while splits < _SPLIT_MAX_SPLITS and (
        splits * 2 * batch_size <= num_sm or splits * 2 * _SPLIT_MIN_SLICE <= vocab_size
    ):
        splits *= 2
    return splits
```

5 行、132 个 SM 时，16 段共 80 个 program，再翻倍就超过 132 了，每段也会短于 7168 个词，所以停在 16。FlashInfer 在 Hopper（H100 这一代）上也会把一行切给几个线程块，思路相同。Triton kernel 的写法见[《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)。

### 4. 两条路的差别

![分步采样与融合采样各读写什么](/img/in-post/sampling-operators-two-paths.svg)

**融合采样**指过滤和抽样在一个调用里做完，用的是「先抽再核对」。**分步采样**是先用「找门槛」把该删的写成 −∞，再加噪声取最大。

融合通常更快。但**按 vLLM 现在的调法**，它有三件事做不到：

- 按每个请求的 seed 出随机数；
- 对某一行直接取最大；
- 交出过滤后的 logits。

下一章的四个条件，三个来自这里。

> [!NOTE] 限制来自调法，不全是 FlashInfer 的能力
> FlashInfer 0.7.6 的 `top_k_top_p_sampling_from_logits` 有一个 `batch_invariant=True` 的模式：随机数只由每行的 seed 和偏移决定，和行号、批大小无关；温度可以每行不同，还能一起返回 logprob。它只支持三种架构（SM100、SM103，即数据中心的 Blackwell；SM107，即 Rubin），温度为 0 的行仍然不能算。vLLM v0.35.0 没有用这个模式。它要是用上了，下一章「带 seed」和「要处理后的 logprobs」两个条件在这些卡上就可以重新考虑，贪心那一条还在。

## 五、每步怎样选实现

### 1. 判断分两次

| 什么时候 | 问什么 | 结果 |
|---|---|---|
| 启动时，一次 | 这台机器上有没有融合采样可用 | 存成一个布尔值，之后不变 |
| 每一步 | 这一批有没有谁不能用融合采样 | 整批走融合，或整批走分步 |

表：融合采样的两次判断

启动时的那次很普通：是不是 NVIDIA 的卡、FlashInfer 的 kernel 能不能用、有没有被环境变量关掉，清单在[附录](#1-启动时检查什么)。本章讲每一步的那次。

### 2. 五个请求，一个一个加进来

![同一批请求逐个加入时，整批走融合还是分步](/img/in-post/sampling-operators-batch-choice.svg)

判断写在 `Sampler.sample` 里：

```python title="vllm/v1/worker/gpu/sample/sampler.py：Sampler.sample（v0.35.0，节选）"
top_k, top_p, has_topp_only_rows = self.sampling_states.get_top_k_top_p(
    expanded_idx_mapping, idx_mapping_np, logits.shape[-1]
)
# !ref smp-elig +5
fused_sampler_eligible = not (
    (top_k is None and top_p is None)
    or (return_logprobs and self.logprobs_mode in PROCESSED_LOGPROBS_MODES)
    or self.sampling_states.any_greedy(idx_mapping_np)
    or self.sampling_states.any_explicit_seed(idx_mapping_np)
)
# !ref smp-use +2
use_fused_sampler = (
    self.use_flashinfer or self.use_xpu_sampler
) and fused_sampler_eligible
```

[四个条件](#smp-elig)有一个成立，整批就不走融合；最后[再看一眼启动时的结果](#smp-use)。

| 条件 | 说的是什么 | 现在的融合采样为什么不行 |
|---|---|---|
| `top_k` 和 `top_p` 都是 `None` | 没有一个请求要过滤 | 没有东西可融合，直接加噪声取最大就行 |
| 要返回处理后的 logprobs | 用户要看过滤之后的概率 | `flashinfer_sample` 只交出抽到的词 |
| `any_greedy` | 有请求的温度是 0 | 它对每一行都随机抽 |
| `any_explicit_seed` | 有请求自己带了 `seed` | vLLM 没有把 seed 传给它，它用整张卡共用的发生器 |

表：一批请求不走融合采样的四个条件（vLLM v0.35.0）

FlashInfer 的函数其实收得下每行的 seed。但在 vLLM 用的默认模式里，kernel 生成随机数时把**行号**也算了进去，同一个请求换一行，结果照样会变，做不到 R2 要的那种可复现。

### 3. 判断只读 CPU 上的数

```python title="vllm/v1/worker/gpu/sample/states.py：any_greedy 与 any_explicit_seed（v0.35.0）"
def any_greedy(self, idx_mapping_np: np.ndarray) -> bool:
    return bool(np.any(self.temperature.np[idx_mapping_np] == 0.0))

def any_explicit_seed(self, idx_mapping_np: np.ndarray) -> bool:
    return bool(np.any(self.seeds_set[idx_mapping_np]))
```

每个请求的参数放在 `SamplingStates` 里。它给每个参数开一个数组，长度是最多同时跑几个请求（`max_num_reqs`）。请求进来时领一格，用到结束；每一步的批里有谁、谁排第几行都会变，靠 `idx_mapping` 从行号查到格子：

![SamplingStates 的数组：每个请求占一格，一批的各行通过 idx_mapping 找到自己的格子](/img/in-post/sampling-operators-states.svg)

- **CPU 上的一面**（`.np`）是 NumPy 数组，以它为准，判断就读它；
- **GPU 上的一面**（`.gpu`）给 kernel 读。它是一块 GPU 能直接访问的主机内存（没有这个能力的平台上是显存里的副本），只在有请求进出时从 `.np` 更新；
- **格子从后往前发**，所以图里先来的 R1 占格 7。图上行的顺序照本文的 R0–R4 排，真实的一批会把正在生成的请求排在前面，不影响查表。

所以每步的判断不用等 GPU。请求进来时就把「有没有自己带 seed」记下：

```python title="vllm/v1/worker/gpu/sample/states.py：SamplingStates.add_request（v0.35.0，节选）"
seed = sampling_params.seed
self.seeds_set[req_idx] = seed is not None
if seed is None:
    seed = np.random.randint(_NP_INT64_MIN, _NP_INT64_MAX)
self.seeds.np[req_idx] = seed
```

然后按结果分两条路：

```python title="vllm/v1/worker/gpu/sample/sampler.py：Sampler._sample_random（v0.35.0，节选）"
if use_fused_sampler:
    if self.use_flashinfer:
        sampled = flashinfer_sample(processed_logits, top_k, top_p).to(
            torch.int64
        )
    else:  # Use XPU sampler
        sampled, _ = xpu_sample(processed_logits, top_k, top_p)
else:
    processed_logits = apply_top_k_top_p(
        processed_logits, top_k, top_p, has_topp_only_rows=has_topp_only_rows
    )
    sampled = gumbel_sample(
        processed_logits,
        expanded_idx_mapping,
        self.sampling_states.temperature.gpu,
        self.sampling_states.seeds.gpu,
        pos,
        apply_temperature=False,
        is_drafting=False,
        use_fp64=self.use_fp64_gumbel,
    )
return sampled, processed_logits
```

### 4. 什么参数都不带，走哪条路

「请求什么都没写」不等于「没有 top-k、top-p」。vLLM 默认会读模型目录里的 `generation_config.json`，把里面的值当作默认参数。以 Qwen3-8B 为例，它写的是 temperature 0.6、top-k 20、top-p 0.95。于是：

- 大家都不带参数时，每个请求都开了 top-k 和 top-p，整批走**融合**；
- 其中一个人设了 `temperature=0` 做评测，那几步整批改走**分步**；
- 启动时加 `--generation-config vllm`，不读这个文件，大家都不过滤，直接加噪声取最大，也不走融合。

要 logprobs 的请求，默认**不影响**选择。`logprobs_mode` 默认是 `raw_logprobs`，要的是改写之前的概率，模型算完就有；改成 `processed_` 开头的两种才会让整批走分步。

| 这一批 | NVIDIA 卡，FlashInfer 可用 | FlashInfer 不可用 |
|---|---|---|
| 有人开 top-k 或 top-p，四个条件都不成立 | **融合**：`flashinfer_sample` | 分步：Triton 过滤 + Gumbel |
| 混进一个贪心的，或一个带 `seed` 的 | 分步 | 分步 |
| 要处理后的 logprobs | 分步 | 分步 |
| 谁都不过滤 | 只跑 Gumbel | 只跑 Gumbel |
| 全是贪心 | 只跑 Gumbel，每行都不加噪声 | 同左 |

表：一批请求走哪条路（vLLM v0.35.0；CPU 与 Intel GPU 见附录）

### 5. 按卡分开采样时，每张卡各自选

张量并行时，默认每张卡都把整批采一遍，结果相同，工作重复。打开 `enable_batch_sharded_sampling` 之后，每张卡只采自己分到的请求：

![按卡分开采样前后，每张卡各自的选择](/img/in-post/sampling-operators-batch-sharded.svg)

这时「一批」指的是这张卡分到的那几个，两张卡可以走不同的路。它默认关着，要两张卡以上，并且模型实现了 `compute_logits_local`。

## 六、把一种新的采样 kernel 接进 vLLM

### 1. 要改的四处

照 FlashInfer 和 XPU 两个现成的例子：

| 位置 | 写什么 |
|---|---|
| `vllm/v1/sample/ops/topk_topp_sampler.py` | 两个函数：<br/>`xxx_sampler_supported()`：启动时调一次，查平台、开关、硬件<br/>`xxx_sample(logits, k, p)`：真正采样，返回每行一个词的编号 |
| `Sampler.__init__` | `self.use_xxx = not return_sampling_mask and xxx_sampler_supported()` |
| `Sampler.sample` | 把 `self.use_xxx` 加进 `use_fused_sampler` 的那个「或」 |
| `Sampler._sample_random` | 在 `if use_fused_sampler:` 下加一个分支 |

表：加一种融合采样 kernel 要改的四处（vLLM v0.35.0）

第三处要多想一步：四个条件是按现有的 kernel 写的。新 kernel 如果认每个请求的 seed，就让「带 seed」那条对它不生效；如果多一样做不到，就多加一条。

kernel 是运行时编译的，还要登记预热，不然第一个请求要等它编译。`register_top_k_top_p_warmups` 是现成的例子。

### 2. kernel 要满足什么

1. **分布要对，不要求逐次相同**。抽到每个词的概率，等于先过滤再换算出来的概率；
2. **删掉的词一次都不能抽到**。被 top-k、top-p 删的，和输入里已经是 −∞ 的（语法约束留下的），都算。这一条没有「误差范围」；
3. **`k`、`p` 可以是 `None`**，表示这一批没人用。某一行不用时，它的 k 等于词表大小，p 等于 1；
4. **输入坏了也不能崩**。logits 里出现 NaN 时，也要返回一个合法的编号；
5. **不要把数据读回 CPU**。一读就要等 GPU 做完，异步调度就白做了；
6. **说清随机数从哪来**。

### 3. 测试怎么写

结果是随机的，不能逐个比。v0.35.0 的做法是抽很多次，看频率和理论值差得像不像偶然：

```python title="tests/v1/sample/test_topk_topp_sampler.py：TestFlashInferDistributionMatch（v0.35.0，节选）"
class TestFlashInferDistributionMatch:
    """Chi-square goodness-of-fit: FlashInfer and PyTorch-native samplers
    both reproduce the expected token distribution after top-k / top-p.
    ...
    """

    VOCAB = 32
    N_SAMPLES = 50_000
    ALPHA = 1e-6
```

- **和理论分布比**，不和另一个实现比。两个实现都对得上理论，它们之间自然等价；
- **词表取小**，32 个词抽 5 万次，每个词才有足够多的样本；
- **误报率取百万分之一**。平常用的 5% 意味着没有错也每 20 次挂一次，CI 里没法用。

## 七、抽之前对 logits 的改写

> **结构化输出把不允许的词改成 −∞ 之后，这一批还能不能走融合采样？[^q3]**

### 1. bitmask：语法允许哪些词

R4 要求输出符合语法。CPU 上有一个状态机跟着输出往前走，每一步告诉 GPU「这一步允许哪些词」。允许不允许只要一个二进制位，32 个词拼成一个 int32：

![结构化输出的 bitmask 怎样作用到 R4 的 logits 上](/img/in-post/sampling-operators-bitmask.svg)

```python title="打包 bitmask 并应用（PyTorch，CPU）"
def make_bitmask(allowed, vocab_size):
    """第 j 个 int32 的第 i 位管编号 32j + i 的词，1 表示允许。"""
    words = [0] * ((vocab_size + 31) // 32)
    for t in allowed:
        words[t // 32] |= 1 << (t % 32)
    # 最高位是 1 时按有符号 int32 存
    words = [w - (1 << 32) if w >= (1 << 31) else w for w in words]
    return torch.tensor(words, dtype=torch.int32)


def apply_bitmask(row, bitmask):
    bits = (bitmask[:, None] >> torch.arange(32, dtype=torch.int32)[None, :]) & 1
    return row.masked_fill(bits.reshape(-1)[:len(row)] == 0, -INF)
```

```text title="logits_pipeline.py 的输出（PyTorch 2.2.2，CPU；节选）"
[26] 0b11010
['-inf', 1.0, '-inf', 2.0, 0.0, '-inf']
40 个词，允许 0、31、33： [-2147483647, 2]
```

最后一行是词表有 40 个词的情况，要两个 int32。第 31 位是符号位，所以第一个数是负的；取位的时候只看最低一位，符号不碍事。

vLLM 里这一步是一个 Triton kernel，每个 program 管 8192 个词：

```python title="vllm/v1/worker/gpu/structured_outputs.py：_apply_grammar_bitmask_kernel（v0.35.0，节选）"
# Load the bitmask.
block_id = tl.program_id(1)
bitmask_offset = (block_id * BLOCK_SIZE) // 32 + tl.arange(0, BLOCK_SIZE // 32)
packed_bitmask = tl.load(
    bitmask_ptr + bitmask_idx * bitmask_stride + bitmask_offset,
    mask=bitmask_offset < bitmask_stride,
)
# !ref gb-unpack
bitmask = ((packed_bitmask[:, None] >> (tl.arange(0, 32)[None, :])) & 1) == 0
bitmask = bitmask.reshape(BLOCK_SIZE)

# Apply the bitmask to the logits.
block_offset = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
tl.store(
    logits_ptr + logits_idx * logits_stride + block_offset,
    -float("inf"),
    mask=position_is_active & bitmask & (block_offset < vocab_size),
)
```

[右移、取最低位](#gb-unpack)，和上面的 Python 版一样。它只写 −∞，连 logits 都不用读。kernel 改自 [xgrammar](# "tip: 一个结构化输出库：把 JSON schema、正则、语法编译成状态机，每一步给出允许 token 的 bitmask。vLLM 的结构化输出后端之一。")。

**必须先屏蔽，再 top-k**：

![先屏蔽后 top-k 与先 top-k 后屏蔽的结果对比](/img/in-post/sampling-operators-mask-order.svg)

反过来做，top-k 的 3 个名额被不允许的词 0、2 占掉两个，本来允许的词 1、4 就没机会了。

### 2. logit bias、惩罚与 min-p

#### 2.1 一行 logits 依次经过哪几步

除了语法，还有几种参数要改 logits。假设 R0 把它们都用上：

- 语法不允许词 5；
- `logit_bias` 给词 3 加 1.5；
- 词 0 在 prompt 里出现过，词 1 已经输出过 2 次；
- 重复惩罚 1.2，频率惩罚 0.1，出现惩罚 0.2；
- min-p = 0.1，其余和原来一样。

![一行 logits 依次经过 bitmask、logit bias、惩罚、温度、min-p、top-k 与 top-p](/img/in-post/sampling-operators-logits-chain.svg)

#### 2.2 logit bias 与三种惩罚：直接加减乘除

**logit bias** 给指定的词加一个数：词 3 从 0 变成 1.5。

**三种惩罚**都是压低出现过的词，压法不同：

- **重复惩罚** r：正数除以 r，负数乘以 r。prompt 里的也算；
- **频率惩罚** f：输出过几次，就减几个 f；
- **出现惩罚** e：输出过就减 e，不管几次。

词 0 只在 prompt 里出现，2.0 ÷ 1.2 = 1.67。词 1 三种都占：1.0 ÷ 1.2 − 0.1 × 2 − 0.2 = 0.43。

```python title="logit bias 与惩罚（PyTorch，CPU）"
def apply_logit_bias(row, bias):                       # bias: {词的编号: 加多少}
    row = row.clone()
    for t, b in bias.items():
        row[t] += b
    return row


def apply_penalties(row, in_prompt, out_counts, rep, freq, pres):
    """in_prompt：prompt 里出现过的词；out_counts：{词: 已经输出过几次}。"""
    row = row.clone()
    for t in range(len(row)):
        n = out_counts.get(t, 0)
        if t in in_prompt or n > 0:
            row[t] = row[t] / rep if row[t] > 0 else row[t] * rep
        row[t] -= freq * n + pres * (n > 0)
    return row
```

#### 2.3 min-p：按最大的那个定门槛

**min-p** 删掉概率不到「最大概率 × min-p」的词。不用真的算概率，在 logits 上减一个数就是门槛：3.33 + ln 0.1 = 1.03，比它小的都删。

```python title="min-p（PyTorch，CPU）"
def apply_min_p(row, min_p):
    return row.masked_fill(row < row.max() + math.log(min_p), -INF)
```

#### 2.4 vLLM 里的先后顺序

```python title="vllm/v1/worker/gpu/sample/sampler.py：Sampler.apply_sampling_params（v0.35.0，节选）"
# !ref ap-skip +1
if not np.any(self.needs_logits_processing[idx_mapping_np]):
    return logits

# Copy logits to a new FP32 tensor.
logits = torch.empty_like(logits, dtype=torch.float32).copy_(logits)

ctx = LogitsContext(...)

# !ref ap-chain +1
for processor in self.logits_processors:
    logits = processor.apply(logits, ctx)

# Forcing runs last so no stage can overwrite the forced end marker
# or weaken it by scaling.
self.thinking_budget_state.apply(logits, ctx)

# Apply temperature in place.
self.sampling_states.apply_temperature(
    logits, expanded_idx_mapping, idx_mapping_np
)

# Apply min_p in place.
self.sampling_states.apply_min_p(logits, expanded_idx_mapping, idx_mapping_np)

# !ref ap-topk +1
if skip_top_k_top_p:
    return logits
```

- bitmask 更早，在 model runner 里就做完了；
- [这一批谁都不用改写](#ap-skip)时，连副本都不做，原样返回；
- [一串 processor 的顺序](#ap-chain)是写死的：logit bias、惩罚、屏蔽词，最后是用户自己加的。先加后乘和先乘后加结果不同，所以不能换；
- 普通采样时 [top-k 和 top-p 先跳过](#ap-topk)，因为融合和分步处理它们的办法不同。

### 3. 怎样整批一起做

每个请求的参数都不同，但每种改写都是**一个 kernel 处理整批**：

- **参数放在槽位表里**。和[第五章的 `SamplingStates`](#3-判断只读-cpu-上的数)一样，每种改写一组数组，请求进来时把自己的值写进自己那一格；
- **program 怎样分**。惩罚、温度和 bitmask 是一个 program 管一行里的一块；min-p 要先求整行的最大值，logit bias 只改几个词，都是一行一个 program。program 先用 `idx_mapping` 查这行是哪一格，再去那一格取参数；
- **某一行没开**：program 读到后立刻返回，不碰 logits；
- **整批都没开**：CPU 上就能看出来，kernel 都不发起。

惩罚要读的最多，除了三个系数，还要知道哪些词出现过：

![惩罚 kernel 处理 R0 这一行时读的数组：三个系数、prompt 位图、输出计数](/img/in-post/sampling-operators-penalty-arrays.svg)

- `prompt_bin_mask`：prompt 里出现过哪些词。只要知道有没有，所以一个词一位，和语法的 bitmask 一样 32 个拼一个；
- `output_bin_counts`：每个词输出过几次。频率惩罚要次数，所以一个词一个计数，留在显存里，每步抽完词就加一。

**自己加一种改写**，实现 `LogitsProcessor` 的两个方法：`add_request` 在请求进来时调，返回会不会改它的 logits；`apply` 每步对整批调一次。用 Python 包的 [entry point](# "tip: Python 包的插件登记机制：包在元数据里声明「某个组下有某个类」，别的程序用 importlib.metadata.entry_points 按组名找到它。") 登记在 `vllm.logits_processors` 组下，或者启动时写完整类名。它排在语法和惩罚之后、温度之前，不能把已经是 −∞ 的词改回来。

### 4. 对选择的影响

第五章的四个条件，没有一条提到 bitmask、惩罚或 min-p。它们都在判断之前做完，只是改了几个数。所以**有结构化输出的请求照样可以走融合采样**，前提是 kernel 守住上一章的第 2 条：−∞ 的词一次都不能抽到。

真正会改变选择的，除了那四个条件，还有一个：**这一步有没有草稿**。

## 八、投机解码的验证

### 1. 猜几个，一次验完

[投机解码](# "tip: Speculative Decoding：用便宜的小模型先猜几个 token，再让大模型一次前向把它们全部验一遍。猜对几个，就省下几次大模型的前向。")时，R1 不再是一步出一个词。便宜的草稿模型先往后猜两个，目标模型一次前向算出三个位置的分布，然后从左到右验：

![R1 的两个草稿词逐个验证](/img/in-post/sampling-operators-verify.svg)

为了少一层数，这一章的 R1 不开 top-p，目标分布就是它那行 logits 直接换成的概率。

1. 草稿 x 被接受的可能是 $$\min(1, p(x)/q(x))$$：p 是目标模型给的概率，q 是草稿模型给的。目标比草稿还看好它，一定接受；
2. 第一个被拒的位置，在「目标比草稿多出来」的部分里重抽一个，后面的草稿全部作废；
3. 全部接受，就从最后一个位置的分布里多抽一个，叫 **bonus token**。

所以两个草稿时，一轮输出 1 到 3 个词。

```python title="一个请求的验证（PyTorch，CPU）"
def residual(p, q):
    r = (p - q).clamp_min(0)
    return r / r.sum()


def verify(p_rows, q_rows, draft, u, pick):
    """u：每个位置一个均匀随机数；pick(dist)：从分布 dist 抽一个词。"""
    out = []
    for i, x in enumerate(draft):
        if u[i] < p_rows[i][x] / q_rows[i][x]:
            out.append(x)                              # 接受，看下一个
        else:
            out.append(pick(residual(p_rows[i], q_rows[i])))
            return out                                 # 第一个被拒：重抽一个，后面作废
    out.append(pick(p_rows[len(draft)]))               # 全部接受：多送一个
    return out
```

三组随机数，三种结局（演示时重抽固定取概率最大的）：

```text title="spec_decode_rejection.py 的输出（PyTorch 2.2.2，CPU；节选）"
u = [0.5, 0.7] 输出 [3, 1] 最后一个抽自 [0.0, 0.75, 0.0, 0.0, 0.25, 0.0]
u = [0.9, 0.7] 输出 [4] 最后一个抽自 [0.0, 0.5, 0.0, 0.0, 0.5, 0.0]
u = [0.5, 0.1] 输出 [3, 2, 0] 最后一个抽自 [0.5, 0.1, 0.1, 0.1, 0.1, 0.1]
```

第一组就是图上的情况；第二组第一个草稿就被拒，只输出一个词；第三组两个都接受，多送一个。

### 2. 分布为什么不变

![接受的部分加上重抽的部分等于目标分布](/img/in-post/sampling-operators-verify-sum.svg)

一个位置上输出某个词，只有两种来路：草稿抽中它并且接受，概率是 $$\min(p, q)$$；草稿被拒，重抽抽中它，概率正好是 $$p$$ 比 $$q$$ 多出来的那一截。两块加起来就是 $$p$$。完整推导见[《投机解码——草稿、验证与收益条件》的「投机解码的算法与分布等式」一章](/speculative-decoding-draft-verify-and-payoff.html#三投机解码的算法与分布等式)。

跑 50 万次核对：

```text title="spec_decode_rejection.py 的输出（PyTorch 2.2.2，CPU；节选）"
位置 1 500000 次有输出 [0.08, 0.281, 0.04, 0.399, 0.15, 0.05]
位置 2 399424 次有输出 [0.099, 0.401, 0.1, 0.1, 0.2, 0.1]
位置 3 239654 次有输出 [0.5, 0.1, 0.101, 0.1, 0.1, 0.1]
平均每轮输出 2.278 个词
```

三个位置的频率都和目标分布一致。位置 1 有 80% 接受，位置 2 有 60%，所以平均每轮输出 1 + 0.8 + 0.8 × 0.6 = 2.28 个。

**两种特殊情况**：

- **请求是贪心的**（R3）：草稿等于目标模型的第一名就接受，否则直接输出第一名，不用随机数；
- **草稿模型是贪心的**：它总是猜自己的第一名，等于 q 在这个词上是 100%。接受的可能就是 $$p(x)$$，被拒之后把这个词去掉再抽。这是 vLLM 的默认（`draft_sample_method="greedy"`），好处是不用保存草稿模型的整行 logits。

### 3. vLLM 的实现

#### 3.1 一个请求占好几行 logits

有草稿时，每个草稿一行，再加多抽一个用的一行：

![投机解码时一批 5 个请求的 13 行 logits](/img/in-post/sampling-operators-spec-rows.svg)

**先改写**。`RejectionSampler` 直接调用 `Sampler.apply_sampling_params`，把第七章的那一串原样做一遍，这次 top-k 和 top-p 也不跳过。得到的就是目标分布 p。

#### 3.2 四个 kernel 接力，中间传什么

再验证。分成四个 kernel，是因为「扫整行词表」和「一个请求内从左到右验」要的并行方式不同：前者按块切，后者一个请求一个 program。

| kernel | 一个 program 管什么 | 做什么 |
|---|---|---|
| `_compute_local_logits_stats_kernel` | 一行里的 8192 个词 | 求这一块的最大值和指数和，后面换算概率要用 |
| `_rejection_kernel` | 一个请求 | 从左到右验草稿，遇到第一个不过的就停 |
| `_resample_kernel` | 一个请求的 1024 个词 | 在停下的位置算「多出来的部分」，加噪声取最大 |
| `_insert_resampled_kernel` | 一个请求 | 比各块的最大值，写进输出 |

表：`rejection_sample` 的四个 Triton kernel（vLLM v0.35.0）

R1 的例子走一遍（每块 3 个词；草稿模型那边的两个数组略去）：

![验证的四个 kernel 之间传的中间数组](/img/in-post/sampling-operators-four-kernels.svg)

1. **第一个 kernel** 只做「扫整行」的事。一个词的概率取对数，等于它的 logit 减去整行的「指数求和再取对数」（logsumexp）；每块先各出一个最大值和一个指数和，第二个 kernel 读几个数就能拼出整行的 3.22；
2. **第二个 kernel** 得到词 3 的 ln p = 2.30 − 3.22 = −0.92，大于 ln 0.5 + ln 0.6 = −1.20，接受；词 2 的 −2.30 小于 ln 0.7 + ln 0.5 = −1.05，拒绝；
3. **第三个 kernel** 只在停下的那一行算。0.40 − 0.10 = 0.30，0.20 − 0.10 = 0.10，其余的 p 不比 q 多，是 0。取对数、加噪声，每块出一个最大值。不用除以总和：各词同乘一个数，谁最大不变；
4. **第四个 kernel** 挑出词 1，写进第二个位置。

```text title="spec_decode_four_kernels.py 的输出（Python 3.12，CPU；节选）"
== kernel 2：从左到右验 ==
草稿 3：ln p = -0.92，ln u + ln q = -1.20 → 接受
草稿 2：ln p = -2.30，ln u + ln q = -1.05 → 拒绝
sampled [3, 2, None] num_sampled 1
== kernel 3：在停下的那一行重抽 ==
行 2 多出来的部分取对数 ['-inf', -1.2, '-inf', '-inf', -2.3, '-inf']
加噪声             ['-inf', -1.39, '-inf', '-inf', -1.63, '-inf']
每块最大值 [-1.39, -1.63] 在词 [1, 4]
== kernel 4：比各块，写进输出 ==
sampled [3, 1, None] num_sampled 2 → 输出 [3, 1]
```

没有保存草稿模型的整行 logits 时（草稿模型贪心，vLLM 的默认），第三步改成：拿目标模型那一行，把被拒的词写成 −∞，再加噪声取最大。

#### 3.3 接受的判断怎样写

判断在第二个 kernel 里：

```python title="vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py：_rejection_kernel（v0.35.0，节选）"
pos = tl.load(pos_ptr + logit_idx)
step_seed = spec_step_seed(seed, i) if USE_BLOCK_VERIFICATION else seed
# !ref rk-u
u = tl_rand32(step_seed, pos, includes_zero=False)
if is_greedy:
    # Greedy sampling. Accept IFF draft matches target argmax.
    # NOTE: Target argmax is stored directly so that resampling
    # can be skipped upon rejection.
    target_argmax = _compute_global_target_argmax(...)
    ...
        # !ref rk-greedy
        accepted = target_argmax == draft_sampled
...
else:
    # Speculative decoding (Leviathan et al., 2023): https://arxiv.org/abs/2211.17192
    target_logprob, draft_logprob, step_target_lse, step_draft_lse = (
        _compute_global_logprobs_and_logsumexp(...)
    )
    ...
        # Probability ratio test: p(x) > u * q(x)
        # Equivalent log form: log_p(x) > log(u) + log_q(x)
        # !ref rk-test
        accepted = target_logprob > tl.log(u) + draft_logprob
```

- [接受的条件](#rk-test)就是 $$u < p/q$$，两边取了对数；
- [随机数 u](#rk-u) 也由 seed 和位置算出，所以 R2 开了投机解码照样可复现；
- [贪心的请求](#rk-greedy)比对目标模型的第一名。

#### 3.4 草稿和重抽不能用同一组噪声

草稿模型抽词和被拒后重抽，都是加噪声取最大。两次共用一组噪声，分布就不对了：

![草稿和重抽共用噪声与各用各的噪声，输出频率的差别](/img/in-post/sampling-operators-noise-reuse.svg)

原因是：草稿在位置 1 抽中词 3，说明词 3 的噪声大、别的词的噪声小；重抽再用这组噪声，等于在一组「偏小」的数里挑，不再是独立的随机。两边的 seed 和位置都相同，不处理的话算出来的噪声就相同。vLLM 的办法是草稿模型采样时给位置加上 2 的 30 次方（`_DRAFT_NOISE_SALT`），真实的位置永远到不了那么大，两组噪声就错开了。

> [!NOTE] FlashInfer 把整条链写成一个 kernel
> 最直接的写法是每个位置比一次，发射十几个小 kernel，还要把「接受了几个」读回 CPU，才知道在哪里重抽。时间大半花在发射和等待上。FlashInfer 的 `chain_speculative_sampling` 在一个 kernel 里从头验到尾，直接给出接受的长度和抽到的词，中间不用回 CPU。vLLM 的四个 kernel 也在 GPU 上接力，同样省掉了这次等待。

### 4. 每步怎样选中它

```python title="vllm/v1/worker/gpu/model_runner.py：GPUModelRunner.sample（v0.35.0，节选）"
# !ref mr-plain
elif input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
    assert self.sampler is not None
    sampler_output = self.sampler(logits, input_batch)
else:
    # Rejection sampling for spec decoding.
    assert self.rejection_sampler is not None
    assert self.speculator is not None
    sampler_output = self.rejection_sampler(
        logits,
        input_batch,
        # Draft logits are needed for probabilistic rejection sampling.
        self.speculator.draft_logits,
    )
```

也是整批一起定：

- [一个草稿都没有](#mr-plain)，走第五章的 `Sampler`；
- 有一个请求带着草稿，**整批**交给 `RejectionSampler`。没有草稿的 R0 只有一行，直接当成「多抽一个」；
- 这条路里没有融合采样，第五章的四个条件不起作用。

逐个验证之外还有三种验证方法，见[附录](#6-四种验证方法)。

## 九、测试与验收

### 1. 四类测试

| 测什么 | 怎么比 |
|---|---|
| 过滤：删掉了哪些词 | 结果是确定的，各实现之间直接比 |
| 抽样：分布对不对 | 抽很多次，和理论分布做卡方检验 |
| 可复现：同样的 seed 和位置 | 两次结果相同；换个 seed 就不同 |
| 不该出现的词 | 抽多少次都不能出现一次 |

表：采样算子的四类测试

边界上还要补几种输入：

- 大部分词是 −∞ 的行（语法约束），整行都是 −∞ 的行，有 NaN 的行；
- 第 k 名和第 k+1 名相等的行；
- 词表大小不是块大小的整数倍；
- 一批里贪心、带 seed、不过滤的行都有。

投机解码的验证也用卡方检验，每个位置单独验，参照物是目标分布。上一章的 50 万次试验就是它的缩小版。测试文件清单见[附录](#7-测试文件清单)。

### 2. 确认走了哪条路

- **融合可不可用**：启动日志里有 `Using FlashInfer for top-p & top-k sampling.`；不可用时是一条 `FlashInfer top-p/top-k sampling unavailable: ...; falling back.`；
- **某一步走没走融合**：没有日志，看那一批里有没有贪心的、带 seed 的请求；
- **走没走投机解码的验证**：看那一步有没有草稿。

按症状排查的顺序见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

## 十、每步才选的代价

1. **每步多几次判断**。都是读几个 NumPy 数组，但写在 Python 里，算进每一步的 CPU 时间。采样在 CUDA Graph 之外，每步都真的执行。
2. **候选要一直备着**。采样的候选只是代码和预热，几乎不占显存。换成别的算子就不一定：all-reduce 的每个候选都占着自己的缓冲区，见[《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html#41-没用上的也占着显存)。
3. **同一个请求，结果可能因为拼批而变**。R0 和 R1 一批时走融合，和 R2 一批时走分步，用的随机数不同，抽到的词就可能不同。分布没有变，但逐字比对会对不上。给请求带上 `seed` 能固定随机数：它在哪一批，哪一批就走 Gumbel，噪声不变。但 logits 本身也会因为拼批差在末位，偶尔照样选到另一个词；要逐字相同，还得设 `VLLM_BATCH_INVARIANT=1`。
4. **要测的组合变多**。每个候选要测，混批也要测。

采样能每步换，是因为它不留下任何按自己格式存的东西。线性层和 attention 为什么不能、all-reduce 和采样的选法有什么相同，见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#6-每次才选的两个例子all-reduce-与采样)。

## 十一、本文小结

能不能用最快的融合采样，要看这一批请求各自带了什么参数，而这一批每步都在变。所以启动时先查好机器上有没有它，每步再看这一批有没有谁不能用；有一个不能用，整批就分两步做。

- **采样算什么**：每个请求只有最后一个 token 的那行 logits 进采样，经过温度、top-k、top-p，再按概率抽一个词。
- **加噪声取最大**：和按概率抽等价，但只扫一遍，切块就能并行，不加噪声就是贪心。
- **每个请求的 seed**：噪声由（seed，位置，词的编号）算出，和谁拼批、排第几行都不影响。
- **不排序的两种过滤**：找一个门槛，正好 k 个比它大，并列的数着留（vLLM 的 Triton 过滤）；先抽一个，再核对够不够格（FlashInfer 的融合采样）。
- **每步怎样选**：每步只读 CPU 上的槽位表，看这一批有没有贪心的、带 seed 的、要处理后 logprobs 的，或者根本没人过滤。有一条成立，整批走分步。
- **抽之前的改写**：bitmask 最先，然后是 logit bias、惩罚、温度、min-p。它们只改数，不影响选择。
- **投机解码的验证**：按 $$\min(1, p/q)$$ 接受，被拒就在 p 比 q 多的部分里重抽，两块加起来正好是 p。vLLM 用四个 kernel 接力，中间不回 CPU。有一个请求带草稿，整批都走它。
- **代价**：每步都要判断，候选要一直备着，要测的组合变多；同一个请求的结果可能因为拼批而变，带 seed 只能固定随机数，要逐字相同还得开批不变模式。

**落地顺序**（加一种融合采样 kernel 时）：

1. 写 kernel，先测不该出现的词：大量 −∞、整行 −∞、NaN；
2. 再测分布：只有 top-k、只有 top-p、两者都有；
3. 写 `xxx_sampler_supported`，接进 `Sampler.__init__`；
4. 接进 `sample` 和 `_sample_random`，逐条核对四个条件对它还成不成立；
5. 登记预热，再测混批。

**配套代码**：[`operator-development/per-step-selection/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/per-step-selection) 下六个脚本。

- `sampling.py`（第二至四章）、`threshold_details.py`（第四章）、`logits_pipeline.py`（第七章）、`spec_decode_rejection.py` 与 `spec_decode_four_kernels.py`（第八章）：只要 PyTorch，笔记本 CPU 上就能跑；
- `triton_gumbel.py`（第三章）：没有 GPU 时用 Triton 的解释器跑。

它们验证的是数值和分布，没有在 GPU 上跑过，也不说明快慢。真实的 Triton kernel 要一张能跑 Triton 的 GPU；FlashInfer 的采样要一张 SM 数多于 16 的 NVIDIA 卡。

## 十二、自测

1. 第二章 R0 的例子，把 top-p 改成 0.8，最后留下几个词，概率各是多少？

   <details markdown="1"><summary>答案</summary>
   只留词 0，概率 1。top-k 之后词 0 的概率是 84.4%，已经过了 80%。按升序的写法核对：1 − p = 0.2，累加是 4.2%、15.6%、100%，前两个都不超过 20%，删掉词 2 和词 1。
   </details>

2. R2 的 `seed` 是 42。它这次排在第 3 行，下次排在第 1 行，同一个位置抽到的词一样吗？换成全局发生器呢？

   <details markdown="1"><summary>答案</summary>
   用 seed 算噪声时一样：噪声只看 seed、位置和词的编号，不看行号。用全局发生器时不一定一样：排在第几行就拿到第几份随机数，图里的例子就从词 0 变成了词 1。
   </details>

3. R1 的例子里，先抽到了词 4（15%），top-p = 0.8。它够格吗？

   <details markdown="1"><summary>答案</summary>
   够格。比它大的是词 3 和词 1，加起来 68%，没到 80%，所以它在该留的那一截里，直接输出。
   </details>

4. 32 个请求都是 temperature 0.7、top-p 0.9，跑在 FlashInfer 可用的 H100 上。这时进来一个 temperature = 0 的请求，和它们拼成一批。前 32 个的采样路径变不变？分布变不变？

   <details markdown="1"><summary>答案</summary>
   路径变：有一个贪心的，整批改走分步。分布不变：两条路统计等价。但随机数来源换了，具体抽到的词可能不同。
   </details>

5. 词表 70 个词，语法只允许词 2、32、64。bitmask 是哪几个数？

   <details markdown="1"><summary>答案</summary>
   要 3 个 int32。词 2 在第 0 个的第 2 位，值 4；词 32 在第 1 个的第 0 位，值 1；词 64 在第 2 个的第 0 位，值 1。所以是 [4, 1, 1]。
   </details>

6. 一行 logits 是 [3, 2, 1, 0]，温度 1，min-p = 0.2，没有别的参数。留下哪几个？

   <details markdown="1"><summary>答案</summary>
   门槛是 3 + ln 0.2 = 1.39。留下 3 和 2，也就是词 0、1。换成概率看：词 1 是词 0 的 0.37 倍，超过 0.2；词 2 是 0.14 倍，不到。
   </details>

7. 第八章的例子里，把草稿模型在位置 2 的分布改成和目标模型一样，平均每轮输出几个词？

   <details markdown="1"><summary>答案</summary>
   两边一样时，任何草稿的 p/q 都是 1，位置 2 一定接受。位置 1 仍是 80%。平均 1 + 0.8 + 0.8 × 1 = 2.6 个。
   </details>

8. 开着投机解码和 FlashInfer，40 个请求里 39 个带着草稿，1 个没有。没有草稿的那个走融合采样吗？

   <details markdown="1"><summary>答案</summary>
   不走。只要有一个请求带草稿，整批都交给 `RejectionSampler`，那里面没有融合采样。它只有一行 logits，直接加噪声取最大。
   </details>

9. 一行 logits 是 [5, 2, 2, 1]，k = 2。vLLM 的 Triton 过滤留下哪几个？排序版呢？

   <details markdown="1"><summary>答案</summary>
   第 2 名是 2，有两个并列。大于 1.5 的有 3 个，其中最小的 2 有 2 个，所以留 2 − (3 − 2) = 1 个。Triton 版留 5 和第一个 2，也就是词 0、1；排序版留词 0、1、2。
   </details>

10. 第八章的例子里，把 u 换成 [0.9, 0.7]。第二个 kernel 写出的 `sampled` 和 `num_sampled` 是什么，第三个 kernel 在哪一行重抽？

    <details markdown="1"><summary>答案</summary>
    词 3 的 ln p = −0.92，ln 0.9 + ln 0.6 = −0.62，拒绝，验证到此停下。`sampled` 的第一格先写着 3，`num_sampled` 是 0。第三个 kernel 在行 1 重抽，多出来的部分是词 1 的 0.10 和词 4 的 0.10。
    </details>

## 十三、附录

查资料时用，顺着读可以跳过。都来自 vLLM v0.35.0 的源码。

### 1. 启动时检查什么

`flashinfer_sampler_supported()` 按顺序检查，前一项过了才看下一项：

| 查什么 | 不过时怎样 |
|---|---|
| 平台是 CUDA | 用分步 |
| `VLLM_USE_FLASHINFER_SAMPLER` 没有设成 0（默认开） | 用分步，打一条 info |
| FlashInfer 这个 Python 包能导入 | 直接抛 `ImportError`，**不会**退回分步 |
| FlashInfer 的 kernel 拿得到：装了预编译包 `flashinfer-cubin`，或者机器上有 `nvcc` 和 `ninja` 能现编 | 用户自己设了 `=1`：报错<br/>没设：警告一条，用分步 |
| GPU 的架构在 FlashInfer 支持的范围内 | ^^ |
| SM 数多于 16 | ^^ |
| FlashInfer 能给当前的 GPU 和 CUDA 版本编译代码 | ^^ |

表：`flashinfer_sampler_supported()` 的检查顺序（vLLM v0.35.0）

- 包没装为什么不退回：它是 vLLM CUDA 版的必装依赖，缺了说明环境装坏了；
- 后四项按「是不是用户点名要的」分开处理：默认值可以悄悄退回去，用户点名要的不行，见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

另外两种情况也会关掉融合采样：启动时要求返回采样掩码（`return_sampling_mask`）；XPU 上要求用 fp64 的噪声。

### 2. 过滤的几种实现

`apply_top_k_top_p` 选哪种，大部分在导入时就定了：

| 条件 | 实现 | 做法 |
|---|---|---|
| 装了 Triton | `apply_top_k_top_p_triton` | 找门槛，小批量时切段 |
| CPU，架构是 ARM、POWER 或 s390x | `apply_top_k_top_p_cpu` | C++ 写的，也是三分法找门槛 |
| 其余 | `apply_top_k_top_p_pytorch` | 第三章的排序版。在 CPU 上且只有 top-k 时，改用 `topk` 取最大的几个，不排整行 |

表：`apply_top_k_top_p` 的三种实现（vLLM v0.35.0）

### 3. 噪声的精度

```python title="vllm/v1/worker/gpu/sample/gumbel.py：gumbel_noised_argmax（v0.35.0，节选）"
if temp != 0.0:
    if IS_DRAFTING:
        pos = pos + _DRAFT_NOISE_SALT
    if USE_FP64:
        u = murmur3_uniform64(seed, pos, keys)
        gumbel_noise = -tl.log(-tl.log(u))
    else:
        # !ref gum-u
        u = murmur3_uniform32(seed, pos, keys)
        # Draw the large-noise tail (which decides the argmax winner) from
        # u -> 0, where fp32 has fine resolution. Avoid backend-specific
        # log1p while preserving precision in the winning tail.
        gumbel_noise = -tl.log(-_log1p_neg_stable(u))
    logits = tl.where(mask, logits + gumbel_noise, float("-inf"))

return tl.max(logits, axis=0, return_indices=True)
```

fp32 在 0 附近分得很细，在 1 附近分得很粗。按 $$-\ln(-\ln u)$$ 直接算，特别大的噪声对应 u 接近 1，正好落在粗的那一头，而赢家往往就是噪声特别大的那个。所以源码换了一个等价的算式，让大噪声对应 [u 接近 0](#gum-u)。还不够时可以打开 `use_fp64_gumbel`。

### 4. CPU 与 Intel GPU

**CPU** 用另一套采样器（`vllm/v1/worker/cpu/sampler.py`），没有融合采样，固定走分步：过滤，再调 C++ 写的 `gumbel_sample_cpu`。`csrc/cpu/sampling_kernels.cpp` 里还有 `greedy_argmax` 和 `fused_gumbel_argmax` 两个算子，后者把生成噪声和取最大放进一个循环，省掉一块和 logits 一样大的内存；v0.35.0 的 `vllm/` 目录下没有 Python 代码调用它们，只有测试在用。`vllm/v1/worker/gpu/sample/greedy_argmax.py` 里还有一个同名的 `greedy_argmax`，那是另一个函数：GPU 上的 Triton 版，给草稿模型贪心抽词用。

**Intel GPU** 有自己的融合采样 `xpu_sample`，四个条件和 FlashInfer 共用。它用设备默认的发生器出随机数，所以也不认每个请求的 seed。它其实会把过滤后的 logits 一起返回，不过 `Sampler` 没有用，要处理后 logprobs 时照样走分步。

### 5. 会整个换掉采样器的两种情况

- **文本水印**：配置了 `watermark_config` 时，用 `GPUWatermarkSampler` 代替 `Sampler`；
- **模型自带采样器**：模型实现了 `custom_sampler` 时，`Sampler` 和 `RejectionSampler` 都换成它给的。

### 6. 四种验证方法

由 `SpeculativeConfig.rejection_sample_method` 选：

| 取值 | 做法 | 分布等于目标分布吗 |
|---|---|---|
| `standard`（默认） | 第八章的逐个验证（Leviathan et al., 2023） | 等于 |
| `block` | 把几个草稿当成一个整体验，平均接受的不比逐个验少（Sun et al., 2024） | 等于 |
| `synthetic` | 不看目标分布，按配置的接受率接受 | 不等于 |
| `fly` | 目标模型拿不准时放宽要求 | 不等于，源码写明是有损的 |

表：`rejection_sample_method` 的四个取值（vLLM v0.35.0）

### 7. 测试文件清单

| 文件 | 测什么 |
|---|---|
| `tests/v1/sample/test_topk_topp_sampler.py` | 各种过滤互相一致<br/>大量 −∞ 的输入<br/>FlashInfer 的分布和健壮性<br/>启动检查的回退 |
| `tests/v1/worker/test_gpu_gumbel_sample.py` | 散列函数<br/>分布<br/>贪心<br/>草稿用独立的噪声 |
| `tests/v1/worker/test_gpu_sampler_flags.py` | 哪些请求需要改写、哪些行只开了 top-p |
| `tests/kernels/test_cpu_fused_sampling.py` | CPU 的两个算子 |
| `tests/v1/worker/test_gpu_logit_bias.py` | logit bias 与最短输出长度 |
| `tests/v1/worker/test_gpu_bad_words.py` | 屏蔽词 |
| `tests/v1/worker/test_gpu_logits_processors.py` | 自己加的改写 |
| `tests/v1/worker/test_logits_processor_loader.py` | 从 entry point 和类名加载 |
| `tests/v1/worker/cpu/test_cpu_structured_outputs.py` | CPU 上的 bitmask |
| `tests/v1/spec_decode/test_rejection_sampler_utils.py` | 每个位置的分布<br/>贪心<br/>草稿和重抽不共用噪声<br/>块验证 |
| `tests/v1/worker/test_gpu_rejection_sampler_chunking.py` | 分块验证和整批验证一致 |

表：采样相关的测试文件（vLLM v0.35.0）

[^q0]: 线性层和 attention 都留下了按自己格式存的东西：重排过的权重、分配好的 KV cache，启动时就要定，定了就换不了。采样什么都不留，但最快的融合采样按 vLLM 现在的调法有几件事做不到：按每个请求的 seed 出随机数、对某一行直接取最大、交出过滤后的 logits。能不能用它，要看这一批请求带了什么参数；要不要走投机解码的验证，要看这一步有没有草稿。请求每步都在进出，启动时不知道。详见[第五章](#五每步怎样选实现)、[第八章](#八投机解码的验证)。
[^q1]: 写在每步都会经过的代码里：`GPUModelRunner.sample` 先看这一批有没有草稿，决定交给 `Sampler` 还是 `RejectionSampler`；`Sampler.sample` 再看四个条件，决定走融合还是分步。判断只读 CPU 上的数组，不等 GPU。代价是每步多几次判断、候选要一直备着、同一个请求的结果可能因为拼批而变（带 seed 固定随机数，logits 的末位差要靠批不变模式）、要测的组合变多。详见[第五章](#五每步怎样选实现)、[第十章](#十每步才选的代价)。
[^q2]: 草稿 x 按 min(1, p(x)/q(x)) 的可能接受，所以草稿抽中并接受 x 的概率是 min(p, q)；被拒之后只在 p 比 q 多的部分里重抽，补上的正好是 p 比 q 多的那一截。两块相加就是 p。R1 的例子里，草稿给词 3 的 60% 拒掉 20%，剩 40%；词 1、词 4 各补 10%，得到 28% 和 15%，都等于目标。50 万次模拟的频率也一致。草稿差只会拒得多，不会改变分布。详见[第八章](#八投机解码的验证)。
[^q3]: 能。bitmask 在判断之前就把不允许的词改成了 −∞，四个条件里没有一条和它有关。前提是融合采样的 kernel 保证 −∞ 的词一次都抽不到。会改变选择的是贪心、`seed`、处理后的 logprobs、没人过滤这四个条件，还有这一步有没有草稿。详见[第七章](#七抽之前对-logits-的改写)。
