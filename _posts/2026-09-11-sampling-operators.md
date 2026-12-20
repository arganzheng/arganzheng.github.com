---
layout: post
series: operator-development
title: "算子开发（10）：采样算子——每步按请求选实现"
subtitle: "Sampling Operators: Choosing an Implementation per Step from the Batch's Requests"
tags: [Operator, Kernel, vLLM, Sampling, Speculative Decoding, Structured Output, AI-Infra]
catalog: true
updated: 2026-12-19
---

> **更新 @2026-12-19**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。

低比特线性层在加载权重时就定下了用哪个 kernel，attention 在构造层时就定下了用哪个后端，之后整个进程不再换。采样做不到这一点。它的入口函数里有一个每步都要重新算一遍的条件：

```python title="vllm/v1/worker/gpu/sample/sampler.py：Sampler.sample（v0.35.0，节选）"
fused_sampler_eligible = not (
    (top_k is None and top_p is None)
    or (return_logprobs and self.logprobs_mode in PROCESSED_LOGPROBS_MODES)
    or self.sampling_states.any_greedy(idx_mapping_np)
    or self.sampling_states.any_explicit_seed(idx_mapping_np)
)
```

这一段问的是「这一批请求里有没有谁不能走融合采样」。判断依据是**这一步这一批请求各自带了什么采样参数**：有没有贪心的、有没有带 seed 的、要不要处理后的 logprobs。请求每步都在进进出出，启动时不知道下一批是什么样，所以选择只能写在调用路径上。

采样前后还有两件事。采样之前，logits 要先经过一串改写：结构化输出把语法不允许的 token 置成 −∞，还有 logit bias、重复惩罚、min-p。打开投机解码时，采样换成另一套做法：草稿模型先猜几个 token，目标模型一次算出这几个位置的分布，再用拒绝采样决定接受几个。本文的核心问题是：

> **采样为什么不能像线性层、attention 那样在启动时就定下实现？[^q0] 每步才能定的选择写在哪里，代价是什么？[^q1] 投机解码的验证怎样保证输出的分布和不投机时完全一样？[^q2]**

> **用哪个实现取决于这一批请求的采样参数，而这一批的组成每步都在变。所以候选在启动时探测好，每步按这一批的参数判断能不能走融合采样；只要有一个请求不满足，整批走分步采样。投机解码的验证用拒绝采样：按 min(1, p/q) 接受草稿，第一个被拒的位置从 (p − q)+ 重采样，输出的分布严格等于目标分布。**

读完本文，应该能自己写一种采样 kernel 并接进 vLLM，说得出 vLLM v0.35.0 里几种采样实现各是怎么做的、每步怎样在它们之间选；也能写出 logits 改写的流水、结构化输出的 bitmask 和投机解码的拒绝采样，知道它们在 vLLM 里的位置和对选择的影响。

all-reduce 也是每次调用才定实现的算子，选择依据是消息大小，见[《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html)；第九章把两者放在一起比较。

## 一、总览

本文按**一个 token 从 logits 到被输出经过的步骤**组织：先把普通采样按「算什么 → 自己实现一个最小的 → vLLM 的实现与每步的选择 → 接进引擎」走一遍（第二至五章）；再往前看采样之前对 logits 的改写（第六章），往后看投机解码时采样换成的验证（第七章）。第八章讲测试，第九章把采样和 all-reduce 的「每步才定」放在一起比较。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：采样从计算走到接进 vLLM，再到前后的改写与验证
flowchart TB
    subgraph GA["一次普通采样（第二至五章）"]
        direction TB
        C2["<b>采样算什么（第二章）</b><br/>• temperature、top-k、top-p、抽样<br/>• 6 个词手算<br/>• Gumbel-max"]
        C3["<b>最小实现（第三章）</b><br/>• 过滤 + 抽样、Gumbel-max<br/>• 每请求 seed 的两种做法"]
        C4["<b>vLLM 的实现与每步的选择（第四章）</b><br/>• 融合采样的四个排除条件<br/>• Triton 过滤、Gumbel kernel、CPU 路径"]
        C5["<b>接进 vLLM（第五章）</b><br/>• 加一种融合采样要改的四处<br/>• 统计等价"]
        C2 -- "写成代码" --> C3
        C3 -- "真实实现怎样分两条路" --> C4
        C4 -- "自己加一个" --> C5
    end
    subgraph GB["采样之前与投机解码（第六、七章）"]
        direction TB
        C6["<b>logits processor 与 bitmask（第六章）</b><br/>• 一步里的改写顺序<br/>• bitmask 的格式与应用<br/>• 对融合采样选择的影响"]
        C7["<b>投机解码的验证（第七章）</b><br/>• min(1, p/q) 接受，(p − q)+ 重采样<br/>• 词表 4、k = 2 手算<br/>• vLLM 的四个 Triton kernel"]
        C6 -- "一个请求不止一行 logits" --> C7
    end
    subgraph GC["验收与比较（第八、九章）"]
        direction TB
        C8["<b>测试与验收（第八章）</b><br/>• 分布检验<br/>• 支撑集与可复现性"]
        C9["<b>每步才定的共同结构与代价（第九章）</b><br/>• 和 all-reduce 对照<br/>• 与构造时定、加载时定对比"]
        C8 -- "放回全系列看" --> C9
    end
    C5 -- "过滤之前还有一串改写" --> C6
    C7 -- "怎么验" --> C8
    classDef a fill:#e3f2fd,stroke:#1565c0
    classDef b fill:#fff3e0,stroke:#b45309
    classDef c fill:#e8f5e9,stroke:#2e7d32
    class C2,C3,C4,C5 a
    class C6,C7 b
    class C8,C9 c
```

**说明**：

- **采样 ① 算什么**：四步流水和 Gumbel-max（[第二章](#二采样算什么)）。
- **采样 ② 最小实现**：两种抽法和两种 seed 做法（[第三章](#三自己实现采样)）。
- **采样 ③ vLLM 的实现**：两条路各自的 kernel 和每步的判断（[第四章](#四vllm-的采样实现与每步的选择)）。
- **采样 ④ 接进 vLLM**：加一种融合采样 kernel（[第五章](#五把一种新的融合采样-kernel-接进-vllm)）。
- **采样之前**：model runner 和 `Sampler` 里对 logits 的改写，结构化输出的 bitmask，它们和融合采样的关系（[第六章](#六采样之前logits-processor-与结构化输出的-bitmask)）。
- **投机解码**：拒绝采样的算法、手算、最小实现，vLLM 的实现和每步怎样被选中（[第七章](#七投机解码的验证与拒绝采样)）。
- **测试**：v0.35.0 的测试文件（[第八章](#八测试与验收)）。
- **共同结构**：和 all-reduce 对照，选择的三个时间点对比（[第九章](#九每步才定的共同结构与代价)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 采样算什么 | 四步与手算<br/>Gumbel-max |
| 三 | 最小实现 | 过滤<br/>两种抽法<br/>每请求 seed<br/>不存状态的噪声 |
| 四 | vLLM 的采样 | 一步的流水<br/>四个排除条件<br/>融合采样<br/>过滤 kernel<br/>Gumbel kernel<br/>CPU<br/>判断表 |
| 五 | 接进 vLLM | 要改的四处<br/>契约<br/>测试怎么写 |
| 六 | logits processor 与 bitmask | 一步里的改写顺序<br/>bitmask<br/>Sampler 里的几步<br/>怎样批量做<br/>对融合采样的影响 |
| 七 | 投机解码的验证 | 算什么<br/>手算与最小实现<br/>vLLM 的实现<br/>每步怎样被选中 |
| 八 | 测试与验收 | 采样的测试<br/>logits 改写与投机解码的测试<br/>确认选中了谁 |
| 九 | 共同结构与代价 | 结构<br/>四项代价<br/>CUDA Graph<br/>对比表 |
| 十 | 本文小结 |  |
| 十一 | 自测 | 7 道题 |

表：本文的章节安排

版本：vLLM v0.35.0（依赖 PyTorch 2.14.0、FlashInfer 0.7.6.post1）；练习代码只用 PyTorch 的基本张量运算，CPU 即可。

## 二、采样算什么

### 1. 从 logits 到一个 token：四步

模型最后一层给每个请求输出一行 **logits**：词表里每个 token 一个实数，越大表示模型越倾向这个 token。采样把这一行数变成一个 token 编号：

1. **temperature**（温度 τ）：每个 logit 除以 τ。τ 小于 1 拉大差距，分布更尖；τ 大于 1 更平；τ = 0 约定为直接取最大的那个（贪心）；
2. **top-k**：只保留最大的 k 个，其余置为 −∞；
3. **top-p**：把剩下的按概率从大到小排，保留累计概率刚好达到 p 的最小前缀，其余置为 −∞；
4. **抽样**：对剩下的做 softmax 得到概率，按概率抽一个。

每个参数的含义和取值建议，见[《输出在变：采样参数与结构化输出》的「采样语义」一章](/output-changes-sampling-and-structured-output.html#二采样语义让同一个-batch-里的每一行按自己的规矩走)。

### 2. 手算：6 个词的词表

logits = [2.0, 1.0, 0.5, 0.0, −1.0, −2.0]，τ = 0.5，top-k = 3，top-p = 0.9。

| 步骤 | token 0 | token 1 | token 2 | token 3 | token 4 | token 5 |
|---|---:|---:|---:|---:|---:|---:|
| 原始 logits | 2.0 | 1.0 | 0.5 | 0.0 | −1.0 | −2.0 |
| ① 除以 0.5 | 4 | 2 | 1 | 0 | −2 | −4 |
| 取 exp | 54.5982 | 7.3891 | 2.7183 | 1.0000 | 0.1353 | 0.0183 |
| （不过滤时的概率，和为 65.8591） | 0.8290 | 0.1122 | 0.0413 | 0.0152 | 0.0021 | 0.0003 |
| ② top-k = 3 后的概率（和为 64.7055） | 0.8438 | 0.1142 | 0.0420 | 0 | 0 | 0 |
| 从大到小累计 | 0.8438 | 0.9580 | 1.0000 | | | |
| ③ top-p = 0.9：保留到累计首次达到 0.9 | 留 | 留 | 去 | | | |
| ④ 最终概率（和为 61.9873） | 0.8808 | 0.1192 | 0 | 0 | 0 | 0 |

表：6 个词的词表上采样四步的中间结果

**说明**：

- 第 ③ 步：token 0 的累计是 0.8438，没到 0.9；加上 token 1 是 0.9580，到了，所以保留前两个；
- 第 ④ 步：54.5982 ÷ (54.5982 + 7.3891) = 0.8808；
- 抽样：取一个 0 到 1 之间均匀分布的随机数 u，u < 0.8808 输出 token 0，否则输出 token 1；
- 过滤的实现方式是把不要的 logit 置成 −∞，这样后面的 softmax 自然给它们 0。过滤后的 logits 是 [4, 2, −∞, −∞, −∞, −∞]。

第 ②③ 步写成循环（一行 logits）：

```python title="top-k 与 top-p 过滤（纯 Python 循环，一行）"
order = sorted(range(V), key=lambda i: z[i], reverse=True)   # 从大到小的下标
keep = order[:k]                                             # top-k
m = max(z[i] for i in keep)
e = {i: math.exp(z[i] - m) for i in keep}
s = sum(e.values())
acc, kept = 0.0, []
for i in keep:                                               # top-p
    kept.append(i)
    acc += e[i] / s
    if acc >= p:
        break
z = [z[i] if i in kept else -math.inf for i in range(V)]
```

### 3. Gumbel-max：不做 softmax 也能按概率抽

第 ④ 步的直接做法要三趟：softmax（一趟求和、一趟除）、求前缀和、找 u 落在哪一段。有一个等价的做法只要一趟：

$$
\text{token} = \arg\max_i \left( z_i + g_i \right), \qquad g_i = -\ln(-\ln u_i)
$$

其中 $$z_i$$ 是过滤后的 logit，$$u_i$$ 是给**每个 token 各取一个**的 0 到 1 之间均匀分布的随机数，$$g_i$$ 叫 Gumbel 噪声。这个 argmax 落在 token i 上的概率正好是 softmax 给它的概率。

写成循环：

```python title="Gumbel-max 采样（纯 Python 循环，一行）"
best, best_i = -math.inf, -1
for i in range(V):
    if z[i] == -math.inf:
        continue
    g = -math.log(-math.log(u[i]))     # u[i] 是 (0, 1) 上的均匀随机数
    if z[i] + g > best:
        best, best_i = z[i] + g, i
```

**手算**：过滤后只剩 token 0（z = 4）和 token 1（z = 2）。

| | u₀、u₁ | g₀ = −ln(−ln u₀) | g₁ = −ln(−ln u₁) | z₀ + g₀ | z₁ + g₁ | 结果 |
|---|---|---:|---:|---:|---:|---|
| 第一次 | 0.30、0.95 | −0.1856 | 2.9702 | 3.8144 | 4.9702 | token 1 |
| 第二次 | 0.30、0.60 | −0.1856 | 0.6717 | 3.8144 | 2.6717 | token 0 |

表：Gumbel-max 的两次手算

token 1 的 logit 比 token 0 低 2，要靠噪声高出 2 以上才能赢，这种情况出现的概率就是 0.1192。

**为什么等价**，可以这么理解：

- $$z_i + g_i$$ 最大，等价于 $$-\ln u_i / e^{z_i}$$ 最小（两边取负、取指数）；
- $$-\ln u_i$$ 服从速率为 1 的指数分布，除以 $$e^{z_i}$$ 后服从速率为 $$e^{z_i}$$ 的指数分布；
- 几个互相独立的指数分布变量里，第 i 个最小的概率是它的速率占总速率的比例，即 $$e^{z_i} / \sum_j e^{z_j}$$，正是 softmax。

可以想成每个 token 各有一个闹钟，响得快慢和 $$e^{z_i}$$ 成正比，谁先响选谁。

**实现里用它的原因**：

1. 不需要归一化。softmax 要先对整行求和，12 万个词的词表就是一次全行规约再一次全行除法；Gumbel-max 每个位置只看自己；
2. 好并行。把词表切成块，每块各自求块内最大值和它的位置，再在几十个块的结果里取最大。vLLM 的 Gumbel kernel 就是这样两步（第四章）；
3. 贪心是它的特例。τ = 0 时不加噪声，同一个 kernel 直接做 argmax，一批里贪心和随机的请求可以混着跑；
4. 噪声可以由「种子、位置、token 编号」算出来，不需要保存随机数发生器的状态（第三章第 4 节）。

## 三、自己实现采样

### 1. top-k / top-p 过滤

一批 logits 是 `[B, V]`，每行有自己的 k 和 p。照 vLLM 里纯 PyTorch 那个版本的做法：升序排序，在排好序的副本上做两次掩码，再按原位置放回去。

```python title="top-k / top-p 过滤（PyTorch，CPU）"
def apply_top_k_top_p(logits, k, p):
    """logits: [B, V]；k: [B] 整数；p: [B] 浮点。"""
    logits_sort, logits_idx = logits.sort(dim=-1, descending=False)   # 升序
    V = logits.shape[-1]
    # !ref lab-topk +1
    kth = logits_sort.gather(1, (V - k).unsqueeze(1))
    logits_sort = logits_sort.masked_fill(logits_sort < kth, float("-inf"))
    probs_sum = logits_sort.softmax(dim=-1).cumsum(dim=-1)
    # !ref lab-topp
    mask = probs_sum <= (1 - p).unsqueeze(1)
    mask[:, -1] = False                                               # 至少留一个
    logits_sort = logits_sort.masked_fill(mask, float("-inf"))
    return torch.empty_like(logits).scatter_(-1, logits_idx, logits_sort)

z = torch.tensor([[2.0, 1.0, 0.5, 0.0, -1.0, -2.0]]) / 0.5
f = apply_top_k_top_p(z, torch.tensor([3]), torch.tensor([0.9]))
print(f[0].tolist())
print([round(v, 4) for v in f.softmax(-1)[0].tolist()])
```

```text title="sampling.py 的输出（PyTorch 2.2.2，CPU；节选「第三章第 1 节：过滤」一段）"
[4.0, 2.0, -inf, -inf, -inf, -inf]
[0.8808, 0.1192, 0.0, 0.0, 0.0, 0.0]
```

和第二章的手算一致：过滤后的 logits 是 [4, 2, −∞, −∞, −∞, −∞]，概率是 [0.8808, 0.1192, 0, 0, 0, 0]。

**说明**：

- [top-k](#lab-topk)：升序里下标 `V - k` 的那个数是第 k 大的，比它小的全部去掉。不想做 top-k 的行传 `k = V`，门槛就是最小的那个数，什么都不去掉；
- [top-p](#lab-topp)：升序累加，累加和不超过 `1 - p` 的那一段是「尾巴」，去掉。例子里升序的后三个概率是 0.0420、0.1142、0.8438，累加是 0.0420、0.1562、1；`1 - p` = 0.1，只有第一个不超过，所以只去掉 token 2，和从大到小数的结果一致。不想做 top-p 的行传 `p = 1`；
- 这个写法每行都要排序整个词表。它是对的，但慢，所以真实实现想方设法绕开排序。

### 2. 两种抽法

```python title="softmax 后抽样与 Gumbel-max（PyTorch，CPU）"
def sample_multinomial(logits, generator=None):
    probs = logits.softmax(dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).view(-1)

def sample_gumbel(logits, generator=None):
    u = torch.rand(logits.shape, generator=generator, dtype=torch.float64)
    g = -torch.log(-torch.log(u.clamp_min(1e-300)))
    return (logits.double() + g).argmax(dim=-1)

N = 200_000
big = f.expand(N, -1)
a = sample_multinomial(big, torch.Generator().manual_seed(0))
b = sample_gumbel(big, torch.Generator().manual_seed(0))
print((torch.bincount(a, minlength=6) / N).tolist())
print((torch.bincount(b, minlength=6) / N).tolist())
```

```text title="sampling.py 的输出（PyTorch 2.2.2，CPU；节选「第三章第 2 节：两种抽法」一段）"
[0.8824999928474426, 0.11749999970197678, 0.0, 0.0, 0.0, 0.0]
[0.8812549710273743, 0.11874499917030334, 0.0, 0.0, 0.0, 0.0]
```

两种抽法各抽 20 万次，其余四个 token 的频率都是 0。token 0 的频率，softmax 后抽样是 0.8825，Gumbel-max 是 0.8813，理论值是 0.8808。抽 20 万次时频率的标准差约为 0.0007，两者分别偏了 0.0017（约 2.3 个标准差）和 0.0005（不到 1 个标准差），是抽样误差的量级。

**说明**：

- 两种抽法用了同一个种子，但**逐次的结果不同**：它们消耗随机数的方式不一样（一个每行用 1 个随机数，一个每行用 V 个）。相同的只是分布。这就是「统计等价」：频率对得上，单次对不上；
- −∞ 的位置加上任何有限的噪声还是 −∞，永远不会被 argmax 选中，所以过滤和 Gumbel-max 可以直接接起来。

### 3. 每个请求一个 seed

用户给请求带上 `seed`，期望的是：同样的 prompt、同样的 seed，重跑得到同样的输出，**不管这一次和哪些别的请求拼在一批**。一个全局随机数发生器做不到：别的请求先抽，轮到它时发生器的状态就变了。

直接的做法是每个带 seed 的请求一个 `torch.Generator`：

```python title="每请求一个 generator 的 Gumbel-max（PyTorch，CPU）"
def sample_gumbel_per_request(logits, generators):
    """generators: {行号: torch.Generator}；没有的行用全局随机源。"""
    u = torch.rand(logits.shape, dtype=torch.float64)
    # !ref lab-gen-loop +1
    for i, gen in generators.items():
        u[i] = torch.rand(logits.shape[-1], generator=gen, dtype=torch.float64)
    g = -torch.log(-torch.log(u.clamp_min(1e-300)))
    return (logits.double() + g).argmax(dim=-1)

def run(batch_rows, my_index):
    gens = {my_index: torch.Generator().manual_seed(42)}
    logits = torch.stack(batch_rows)
    return [int(sample_gumbel_per_request(logits, gens)[my_index]) for _ in range(8)]

row, other = z[0], torch.randn(6)
print(run([row], 0))
print(run([other, row], 1))
print(run([row, other, other], 0))
```

```text title="sampling.py 的输出（PyTorch 2.2.2，CPU；节选「第三章第 3 节：每请求 seed」一段）"
[0, 0, 0, 0, 2, 0, 0, 2]
[0, 0, 0, 0, 2, 0, 0, 2]
[0, 0, 0, 0, 2, 0, 0, 2]
```

三次 `run` 里「我」的 8 个结果完全相同，不管它单独一批、排在第 1 行还是和另外两行拼在一起：它的噪声只来自自己的 generator。这里用的 `row` 是没过滤的那一行，所以结果里会出现 token 2。

代价在[那个循环](#lab-gen-loop)：带 seed 的请求要一行一行地生成噪声，批处理被拆开了；每个 generator 还是一个要跨步保存的对象。

### 4. 不存状态的噪声

换一个思路：不保存发生器，而是让第 i 个 token 的噪声直接由（seed，这个 token 在序列里的位置 pos，token 编号 i）**算**出来。把这三个数喂给一个散列函数，输出当作均匀随机数：

```python title="由 (seed, pos, token) 直接算出噪声的 Gumbel-max（纯 Python）"
def _splitmix64(z):
    mask = (1 << 64) - 1
    z = (z + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return z ^ (z >> 31)

def counter_uniform(seed, pos, token_id):
    h = _splitmix64(seed & ((1 << 64) - 1))
    h = _splitmix64(h ^ pos)
    h = _splitmix64(h ^ token_id)
    return ((h >> 11) + 0.5) / (1 << 53)          # (0, 1) 开区间

def sample_gumbel_counter(logits_row, seed, pos, temperature=1.0):
    best, best_i = -math.inf, -1
    for i, zi in enumerate(logits_row.tolist()):
        if zi == -math.inf:
            continue
        # !ref lab-greedy
        if temperature != 0.0:
            u = counter_uniform(seed, pos, i)
            zi = zi / temperature - math.log(-math.log(u))
        if zi > best:
            best, best_i = zi, i
    return best_i

print([sample_gumbel_counter(z[0], seed=42, pos=p) for p in range(10)])
print([sample_gumbel_counter(z[0], seed=42, pos=p) for p in range(10)])
print([sample_gumbel_counter(z[0], seed=43, pos=p) for p in range(10)])
print(sample_gumbel_counter(z[0], seed=42, pos=0, temperature=0.0))
cnt = [0] * 6
for s in range(20000):                              # f 是上面过滤后的那一行
    cnt[sample_gumbel_counter(f[0], seed=s, pos=0)] += 1
print([c / 20000 for c in cnt])
```

```text title="sampling.py 的输出（PyTorch 2.2.2，CPU；节选「第三章第 4 节：不存状态的噪声」一段）"
[0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
[0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
[0, 0, 0, 4, 0, 0, 0, 0, 0, 0]
0
[0.884, 0.116, 0.0, 0.0, 0.0, 0.0]
```

前两行完全相同（同一个 seed 重跑），第三行换了 seed，与它们不同；第四行是温度为 0 时的结果，是 logit 最大的 token 0；最后一行是 20000 个不同的 seed 在过滤后的那一行上各抽一次的频率，0.884 和 0.116，理论值是 0.8808 和 0.1192（抽 20000 次时频率的标准差约为 0.0023）。前三行用的是没过滤的 `z[0]`，所以第三行里出现了概率只有 0.0021 的 token 4。

**说明**：

- 结果只由（seed，pos，logits）决定，和 batch 里有谁、这一行排在第几行、kernel 把词表切成多大的块都无关；
- 没有要保存的状态：每个请求只要记一个 64 位的 seed；
- 所有请求走同一个 kernel，不需要把带 seed 的行单独拿出来；
- [温度为 0 时跳过噪声](#lab-greedy)，就是贪心。

vLLM v0.35.0 的 Gumbel kernel 用的就是这个思路，散列函数换成了 MurmurHash3。没给 seed 的请求，入队时随机分配一个。

## 四、vLLM 的采样实现与每步的选择

### 1. 一步里采样的流水

采样由 model runner 在模型 `forward` 之后调用（`vllm/v1/worker/gpu/model_runner.py` 的 `self.sampler(logits, input_batch)`）。`Sampler.sample` 分三段：

```python title="vllm/v1/worker/gpu/sample/sampler.py：Sampler.sample（v0.35.0，节选）"
# !ref smp-params +10
processed_logits = self.apply_sampling_params(
    logits,
    expanded_idx_mapping,
    idx_mapping,
    idx_mapping_np,
    pos,
    input_ids,
    expanded_local_pos,
    seq_lens_upper_bound_np,
    skip_top_k_top_p=True,
)
# !ref smp-topk +2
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

1. [前处理](#smp-params)：logit bias、各种惩罚、temperature、min-p，全部原地改 logits。**top-k / top-p 先跳过**（`skip_top_k_top_p=True`），因为后面两条路处理它们的方式不同；
2. [取出这一批的 k 和 p](#smp-topk)：这一批没有任何请求开 top-k，`top_k` 就是 `None`；top-p 同理；
3. [算这一批能不能走融合采样](#smp-elig)，[再与上启动时的探测结果](#smp-use)。源码在这一段上方的注释是 `Don't use a fused sampler if no requests use top_k/top_p, if there are any greedy requests or per-request seeds, or if post-processed logprobs need to be returned for any requests`。

然后分两条路：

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

- **融合采样**：一个 kernel 同时完成「top-k / top-p 过滤」和「抽样」，中间不产出过滤后的 logits；
- **分步采样**：先一个 kernel 把过滤结果写回 logits，再一个 Gumbel kernel 抽样。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM v0.35.0 一步采样的两条路与分叉点
flowchart TB
    LG["<b>logits</b><br/>• 每个请求一行，V 个数"]
    PRE["<b>前处理（原地）</b><br/>• logit bias、惩罚、屏蔽词<br/>• temperature<br/>• min-p"]
    DEC{"这一批能走融合采样？"}
    FUS["<b>融合采样</b><br/>• flashinfer_sample 或 xpu_sample<br/>• 过滤和抽样在一个 kernel 里<br/>• 随机数来自库自己或设备默认的发生器"]
    FIL["<b>过滤</b><br/>• apply_top_k_top_p<br/>• 不要的 logit 置为负无穷"]
    GUM["<b>Gumbel-max 抽样</b><br/>• gumbel_sample<br/>• 噪声由 seed、位置、token 编号算出<br/>• temperature 为 0 的行直接 argmax"]
    OUT["<b>sampled</b><br/>• 每个请求一个 token 编号"]
    LG --> PRE --> DEC
    DEC -- "是" --> FUS --> OUT
    DEC -- "否" --> FIL --> GUM --> OUT
```

### 2. 四个排除条件

[`fused_sampler_eligible`](#smp-elig) 里四个条件任一成立，这一批就不走融合采样：

| 条件 | 这一批的什么属性 | 为什么融合采样做不了 |
|---|---|---|
| `top_k is None and top_p is None` | 没有任何请求开 top-k 或 top-p | 没有东西可融合；`flashinfer_sample` 开头就断言 k 和 p 不能都是 `None`。Gumbel kernel 直接抽就行 |
| 要返回处理后的 logprobs | 有请求要 logprobs，且 `logprobs_mode` 是 `processed_logits` 或 `processed_logprobs` | 要的是**过滤之后**的 logits，融合 kernel 不产出这个中间结果 |
| `any_greedy` | 有请求的 temperature 是 0 | 融合 kernel 对每一行都随机抽，没有「这一行取最大」的分支 |
| `any_explicit_seed` | 有请求显式带了 `seed` | 融合 kernel 的随机数不受每请求的 seed 控制 |

表：一批请求不走融合采样的四个条件（`Sampler.sample`，vLLM v0.35.0）

**带 seed 的请求为什么不能进融合 kernel**：两条路的噪声来源不同。

- Gumbel kernel 的噪声是 `murmur3(seed, pos, token 编号)`，seed 来自 `SamplingStates.seeds` 里这个请求的那一格。请求带了 `seed` 就用它的，没带就入队时随机取一个；
- `flashinfer_sample` 调 FlashInfer 的三个采样函数时没有传任何种子，它的 `generators` 参数在函数体里没有被用到；
- `xpu_sample` 的文档字符串写明：`The noise comes from the device's default generator, so per-request generators aren't supported`。

所以 `SamplingStates` 专门留了一个标记，注释是 `Tracks whether seed was set explicitly by the user, so callers can fall back from RNG paths that don't honor per-request seeds`：

```python title="vllm/v1/worker/gpu/sample/states.py：SamplingStates.add_request（v0.35.0，节选）"
seed = sampling_params.seed
self.seeds_set[req_idx] = seed is not None
if seed is None:
    seed = np.random.randint(_NP_INT64_MIN, _NP_INT64_MAX)
self.seeds.np[req_idx] = seed
```

**这四个判断读的是什么**：`any_greedy` 和 `any_explicit_seed` 各是一行 NumPy：

```python title="vllm/v1/worker/gpu/sample/states.py：any_greedy 与 any_explicit_seed（v0.35.0）"
def any_greedy(self, idx_mapping_np: np.ndarray) -> bool:
    return bool(np.any(self.temperature.np[idx_mapping_np] == 0.0))

def any_explicit_seed(self, idx_mapping_np: np.ndarray) -> bool:
    return bool(np.any(self.seeds_set[idx_mapping_np]))
```

每个请求的采样参数存两份：一份在 GPU 上给 kernel 读（`.gpu`），一份在 CPU 上的 NumPy 数组里（`.np`）。每步的判断只读 CPU 那一份，不需要等 GPU，也不发起 kernel。这和 all-reduce 的 `should_*` 只读元信息是同一个要求，见[《通信算子》的「什么时候选哪种（all-reduce）」一章](/communication-operators-all-reduce-and-overlap.html#五什么时候选哪种all-reduce)。

**一批的选择是全批一起定的**：只要有一个请求带 seed，整批（包括其他几十个普通请求）都走分步采样。

### 3. 启动时的探测

`use_flashinfer` 和 `use_xpu_sampler` 在 `Sampler.__init__` 里定，之后不变：

```python title="vllm/v1/worker/gpu/sample/sampler.py：Sampler.__init__（v0.35.0，节选）"
self.use_flashinfer = (
    not return_sampling_mask and flashinfer_sampler_supported()
)
# The XPU kernel draws fp32 exponential noise, so it can't honor fp64.
self.use_xpu_sampler = (
    not return_sampling_mask and not use_fp64_gumbel and xpu_sampler_supported()
)
```

`flashinfer_sampler_supported()`（`vllm/v1/sample/ops/topk_topp_sampler.py`）按顺序检查：

1. 平台是 CUDA；
2. `VLLM_USE_FLASHINFER_SAMPLER` 没有被设成 0（默认开）；
3. FlashInfer 可用；
4. compute capability 在 FlashInfer 支持的范围内；
5. GPU 的 SM 数多于 16（源码注释：FlashInfer 0.7 起在不多于 16 个 SM 的设备上拒绝多 CTA 的 top-k 掩码）；
6. FlashInfer 的 JIT 能给当前 GPU 和 CUDA 工具链生成代码。

第 3 到 6 项不过时：用户**显式**设了 `VLLM_USE_FLASHINFER_SAMPLER=1` 就抛 `RuntimeError`；没设就打一条警告并返回 `False`。「默认值可以静默回退，用户点名要的不能」这条规矩，在[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)里展开。

### 4. 融合采样：`flashinfer_sample` 与 `xpu_sample`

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

这里又按这一批的属性分了三岔：只有 top-p、只有 top-k、两者都有。函数的文档字符串说明了它快在哪：`this function is faster because it avoids sorting the logits tensor via rejection sampling`，即用拒绝采样绕开排序，统计上和「先过滤再按权重抽」等价。

`xpu_sample` 调的是 Intel GPU 上的一个融合 kernel `torch.ops.vllm.xpu_topk_topp_sampler`。它从设备默认发生器里取出当前状态（种子和偏移）传给 kernel，kernel 用完后 Python 一侧把偏移往前推 `logits.numel()`（向上取到 4 的倍数），让之后的随机数不重复。

### 5. 分步采样的过滤：`apply_top_k_top_p` 的几种实现

`apply_top_k_top_p` 自己也是一个小分发，不过大部分在导入时就定了：

| 条件 | 实现 | 做法 |
|---|---|---|
| 装了 Triton | `apply_top_k_top_p_triton`（`topk_topp_triton.py`） | 不排序整行，用基于 pivot（门槛值）的截断与选择找出要保留的那些。文件头注明算法来自论文 Qrita: High-performance Top-k and Top-p Algorithm for GPUs using Pivot-based Truncation and Selection（arXiv 2602.01518） |
| CPU，架构是 ARM、POWER 或 s390x | `apply_top_k_top_p_cpu` | C++ kernel（`cpu_topk_sampling`、`cpu_topp_sampling`、`cpu_topk_topp_sampling`），三分搜索找门槛 |
| 其余 | `apply_top_k_top_p_pytorch` | 第三章那个排序的写法。在 CPU 上且只有 top-k 时改用 `apply_top_k_only`：`topk` 取出最大的若干个，不排整行 |

表：`apply_top_k_top_p` 的三种实现（vLLM v0.35.0）

Triton 版内部还有一处每步的选择：

```python title="vllm/v1/sample/ops/topk_topp_triton.py：apply_top_k_top_p_triton（v0.35.0，节选）"
use_split = (
    topp_enabled and batch_size <= _SPLIT_MAX_BATCH and logits.device.type == "cuda"
)
if use_split and not topk_enabled:
    _apply_topp_split(logits, None, p_ptr, mask_value, num_sm)
    return logits
```

`_SPLIT_MAX_BATCH` 是 64。主 kernel 每行一个程序，只做 top-p 时要对整个词表扫好几遍；batch 小的时候 GPU 上大部分 SM 闲着，于是换一套把**一行切成几段并行扫**的 kernel。batch 大于 64 时每行一个程序已经能占满 GPU，就不切。这是「看这一批的大小才能定」的又一个例子。Triton kernel 的写法见[《Triton——块级编程与编译器的边界》](/triton-block-level-programming.html)。

### 6. 分步采样的抽样：`gumbel_sample`

`gumbel_sample`（`vllm/v1/worker/gpu/sample/gumbel.py`）是两个 Triton kernel：

1. `_gumbel_sample_kernel`：网格是（token 行数 × 块数），块大小 1024。每个程序读一行 logits 的一块，加噪声，求块内最大值和它的位置，写进两个 `[行数, 块数]` 的小表；
2. `_gumbel_combine_kernel`：每行一个程序，在这一行各块的最大值里取最大，输出对应的 token 编号。

Llama 3 的词表是 128256，切成 126 块。噪声的计算：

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

**说明**：

- [`u` 由三个数散列得到](#gum-u)：这个请求的 `seed`、这个 token 在序列里的位置 `pos`、词表里的编号 `keys`。和第三章第 4 节的做法一一对应；
- `temp == 0.0` 的行整个 `if` 不进，最后的 `tl.max` 就是 argmax。所以一批里有贪心请求时，分步采样这条路不需要再分叉；
- fp32 下不是直接算 `-log(-log(u))`，而是换了一个在 u 接近 0 处精度更好的等价式。argmax 的赢家往往是噪声特别大的那个，正落在这一段；
- 投机解码的草稿模型采样时给 `pos` 加一个偏移（`_DRAFT_NOISE_SALT`，2 的 30 次方），让草稿和主模型用的噪声不重合，为什么必须分开见第七章第 3 节。

块内求最大再合并是一个两级规约，写法见[《共享内存与 reduction》](/shared-memory-reduction-and-softmax.html)。

### 7. CPU 上的采样

CPU 平台用另一套 runner 和采样器（`vllm/v1/worker/cpu/sampler.py`）。它的 `_sample_random` 开头是 `assert not use_fused_sampler`：CPU 上**没有**把过滤和抽样融在一起的采样，源码里留着一条 TODO。固定走分步：`apply_top_k_top_p`（上表的第二或第三行），然后 `torch.ops._C.gumbel_sample_cpu`，一个和 GPU 版参数相同的 C++ kernel。

`csrc/cpu/sampling_kernels.cpp` 里还有两个算子，由 `tests/kernels/test_cpu_fused_sampling.py` 测试：

- `greedy_argmax(logits)`：每行取最大；
- `fused_gumbel_argmax(logits, seeds)`：每行一个 seed，噪声是 `SplitMix64(seed, i)`。这里的「融合」指的是**生成噪声和求 argmax 在一趟循环里完成**，不分配 `[B, V]` 的噪声张量（测试里有一项专门检查没有中间分配），和 GPU 上「过滤 + 抽样」的融合不是一回事。v0.35.0 的 `vllm/` 目录下没有 Python 代码调用它。

### 8. 判断表

| 这一批请求的属性 | CUDA，FlashInfer 采样可用 | CUDA，FlashInfer 采样不可用 | CPU |
|---|---|---|---|
| 都开了 top-k 或 top-p，都没带 seed，temperature 都不为 0，不要处理后的 logprobs | 融合：`flashinfer_sample` | 分步：Triton 过滤 + Gumbel | 分步：CPU 过滤 + `gumbel_sample_cpu` |
| 同上，但混进一个 temperature = 0 的请求 | 分步 | 分步 | 分步 |
| 同上，但混进一个带 `seed` 的请求 | 分步 | 分步 | 分步 |
| 有请求要 logprobs，且 `logprobs_mode` 是处理后的 | 分步 | 分步 | 分步 |
| 没有任何请求开 top-k 或 top-p | Gumbel（过滤是空操作） | Gumbel | `gumbel_sample_cpu` |
| 全是贪心 | Gumbel kernel 里每行都走 argmax | 同左 | 同左 |

表：一批请求的属性对应的采样路径（vLLM v0.35.0）

XPU 平台把第一列的 `flashinfer_sample` 换成 `xpu_sample`，其余相同；启动参数要求 fp64 的 Gumbel 噪声时 XPU 的融合采样也不启用。

## 五、把一种新的融合采样 kernel 接进 vLLM

### 1. 要改的四处

照 FlashInfer 和 XPU 两个现成的例子：

| 位置 | 写什么 |
|---|---|
| `vllm/v1/sample/ops/topk_topp_sampler.py` | 两个函数。`xxx_sampler_supported() -> bool`：启动时调一次，检查平台、开关、硬件，决定能不能用。`xxx_sample(logits, k, p)`：`logits` 是 `[N, V]`，`k`、`p` 是 `[N]` 或 `None`，返回 `[N]` 的 token 编号 |
| `Sampler.__init__` | `self.use_xxx = not return_sampling_mask and xxx_sampler_supported()`。kernel 不能满足的启动参数（比如 fp64 噪声）也在这里排除 |
| `Sampler.sample` | 把 `self.use_xxx` 加进 `use_fused_sampler` 的那个「或」里。kernel 比现有的多一条限制，就往 `fused_sampler_eligible` 里加一条；少一条（比如它能按每请求的 seed 出噪声），就让那一条对它不生效 |
| `Sampler._sample_random` | 在 `if use_fused_sampler:` 下加一个分支 |

表：加一种融合采样 kernel 要改的四处（vLLM v0.35.0）

kernel 是运行时编译的（Triton、JIT）时，还要登记预热（`register_top_k_top_p_warmups` 是现成的例子），不然第一个请求要等编译。

### 2. kernel 要满足的契约

1. **统计等价，不要求逐位相等**。对每一行，输出 token i 的概率要等于「先按 k、p 过滤，再 softmax」给 i 的概率。不同实现用不同的随机数、不同的算法（排序、找门槛、拒绝采样），逐次结果没有可比性；
2. **支撑集必须严格**。被 top-k / top-p 去掉的 token、输入里已经是 −∞ 的 token（语法约束、屏蔽词留下的），一次都不能抽到。这一条是硬的，不是统计意义上的；
3. **`k`、`p` 任一可以是 `None`**，表示这一批没人用；某一行不用 top-k 时它的 k 等于词表大小，不用 top-p 时 p 等于 1；
4. **坏输入不能崩**。logits 被污染时也要返回合法范围内的编号。`tests/v1/sample/test_topk_topp_sampler.py` 的 `TestFlashInferTopkToppRobustness` 专门测这个（测试里的说法是 `flashinfer_sample must return valid ids even on poisoned logits`）；
5. **不要回读 GPU**。`apply_top_k_only` 的文档字符串提醒过：GPU 到 CPU 的同步会损害异步调度的性能；
6. **说清随机数从哪来**。做不到按请求的 seed 出噪声，就留在 `any_explicit_seed` 的排除范围里；做得到，要保证结果不依赖这一行在 batch 里的位置。

### 3. 测试怎么写

等价性不能用 `allclose`。v0.35.0 的做法是抽很多次，对频率做卡方拟合优度检验：

```python title="tests/v1/sample/test_topk_topp_sampler.py：TestFlashInferDistributionMatch（v0.35.0，节选）"
class TestFlashInferDistributionMatch:
    """Chi-square goodness-of-fit: FlashInfer and PyTorch-native samplers
    both reproduce the expected token distribution after top-k / top-p.
    ...
    Each impl is compared to the theoretical distribution (softmax of
    filtered logits); if both pass they are statistically equivalent
    to each other by transitivity.
    """

    VOCAB = 32
    N_SAMPLES = 50_000
    ALPHA = 1e-6
```

**说明**：

- 参照物是**理论分布**（过滤后 logits 的 softmax），不是另一个实现的输出。每个实现各自和理论分布比，都通过就互相等价；
- 词表取小（32），每个 token 才有足够多的样本；
- 显著性水平取得很小（一百万分之一）。检验本身有随机性，水平取 0.05 的话每跑 20 次就会误报一次，CI 上不可用；
- 参数组合覆盖只有 top-k、只有 top-p、两者都有（测试里是 7 组）。

## 六、采样之前：logits processor 与结构化输出的 bitmask

> **结构化输出把不允许的 token 置成 −∞ 之后，这一批还能不能走融合采样？[^q3]**

### 1. 一步里 logits 经过的改写

第四章第 1 节的「前处理」只用一句话带过。展开来，模型算出 logits 之后、`Sampler` 抽样之前，logits 要依次经过下面这些改写，前两步在 model runner 里，其余在 `Sampler.apply_sampling_params` 里：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一步里 logits 在采样之前经过的改写（vLLM v0.35.0 的 GPU model runner）
flowchart TB
    LG["<b>logits</b><br/>• 每个要采样的位置一行，V 个数"]
    subgraph MR["model runner：GPUModelRunner.sample"]
        direction TB
        M1["<b>屏蔽固定的 token</b><br/>• masked_token_ids 置为负无穷"]
        M2["<b>结构化输出的 bitmask</b><br/>• apply_grammar_bitmask<br/>• 语法不允许的 token 置为负无穷"]
        M1 --> M2
    end
    subgraph SP["Sampler.apply_sampling_params"]
        direction TB
        S0["<b>复制成 fp32</b><br/>• 这一批没人需要改写就整个跳过"]
        S1["<b>logits processor 链</b><br/>• LogitBiasState：allowed_token_ids、logit_bias、min_tokens<br/>• PenaltiesState：重复、频率、出现惩罚<br/>• BadWordsState：屏蔽词<br/>• 自定义 processor"]
        S2["<b>思考预算</b><br/>• 预算用完时强制输出结束思考的 token"]
        S3["temperature：每个 logit 除以 τ"]
        S4["min-p：去掉概率小于「最大概率 × min_p」的 token"]
        S0 --> S1 --> S2 --> S3 --> S4
    end
    DEC{"融合采样？"}
    FUS["<b>融合采样</b><br/>• top-k、top-p 和抽样在一个 kernel 里"]
    STEP["<b>分步采样</b><br/>• apply_top_k_top_p，再 Gumbel"]
    LG --> M1
    M2 --> S0
    S4 --> DEC
    DEC -- "是" --> FUS
    DEC -- "否" --> STEP
```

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

**说明**：

- [这一批没有任何请求需要改写](#ap-skip)时，连 fp32 的副本都不做，原样返回。`needs_logits_processing` 在请求加入时就按它的采样参数算好，每步只读 CPU 上的 NumPy 数组；
- [processor 链](#ap-chain)的顺序在 `Sampler.__init__` 里写死：`logit_bias_state`、`penalties_state`、`bad_words_state`，然后是自定义的 processor。源码注释：`List order is pipeline order: bias adds, penalties scale, so the two do not commute`，加偏置和乘惩罚不能交换；
- 普通采样时 [top-k / top-p 跳过](#ap-topk)，留给融合采样或 `apply_top_k_top_p`（第四章）；投机解码的验证不传 `skip_top_k_top_p`，top-k / top-p 在这里就做掉（第七章）。

### 2. 结构化输出的 bitmask

结构化输出（JSON schema、正则、语法）要求每一步只能输出语法允许的 token。语法状态机在调度器进程里推进，每一步为每个受约束的请求生成一行 **bitmask**：

- 一行是 `ceil(V / 32)` 个 int32；
- 第 j 个 int32 的第 i 位管 token 32j + i，**1 表示允许**，0 表示不允许；
- 开了投机解码时，一个请求每个可能被采样的位置各要一行（`mask_stride` = 草稿 token 数 + 1），因为草稿 token 每被接受一个，语法状态就往前走一步。

GPU 上的应用是一个 Triton kernel，每个程序处理一行 bitmask 的 8192 个 token：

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

[每个 int32 右移 0 到 31 位、取最低位](#gb-unpack)，得到 32 个 token 各自的那一位；位是 0 的 token 写成 −∞，位是 1 的不动。kernel 只写 −∞、不读 logits。文件头注明它改自 [xgrammar](# "tip: 一个结构化输出库：把 JSON schema、正则、语法编译成状态机，每一步给出允许 token 的 bitmask。vLLM 的结构化输出后端之一。") 的 `apply_token_bitmask_inplace_triton`。

**手算**：沿用第二章的 6 个词，logits = [2.0, 1.0, 0.5, 0.0, −1.0, −2.0]，语法只允许 token 1、3、4。

| token | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| 允许吗 | 否 | 是 | 否 | 是 | 是 | 否 |
| 位（第 i 位 = token i） | 0 | 1 | 0 | 1 | 1 | 0 |
| bitmask 后的 logits | −∞ | 1.0 | −∞ | 0.0 | −1.0 | −∞ |

表：6 个词、只允许 token 1、3、4 时的 bitmask

位 1、3、4 为 1，这个 int32 是 $$2^1 + 2^3 + 2^4 = 2 + 8 + 16 = 26$$，二进制 `11010`。

```python title="打包 bitmask 并应用（PyTorch，CPU）"
NEG_INF = float("-inf")

def show(name, x):
    print(f"{name:<14}", [("-inf" if v == NEG_INF else round(v, 4)) for v in x.tolist()])

def make_bitmask(allowed, vocab_size):
    """allowed：允许的 token 编号。第 j 个 int32 的第 i 位管 token 32j + i，1 表示允许。"""
    words = [0] * ((vocab_size + 31) // 32)
    for t in allowed:
        words[t // 32] |= 1 << (t % 32)
    # 第 31 位为 1 时按有符号 int32 存（和 xgrammar 的 int32 数组一致）
    words = [w - (1 << 32) if w >= (1 << 31) else w for w in words]
    return torch.tensor(words, dtype=torch.int32)

def apply_bitmask(logits, bitmask):
    V = logits.shape[-1]
    bits = torch.arange(32, dtype=torch.int32)
    allowed = ((bitmask[:, None] >> bits[None, :]) & 1).reshape(-1)[:V] == 1
    return logits.masked_fill(~allowed, NEG_INF)

logits = torch.tensor([2.0, 1.0, 0.5, 0.0, -1.0, -2.0])
bm = make_bitmask([1, 3, 4], vocab_size=6)
print(bm.tolist(), bin(int(bm[0])))
z = apply_bitmask(logits, bm)
show("masked", z)
print(make_bitmask([0, 31, 33], vocab_size=40).tolist())
```

```text title="logits_pipeline.py 的输出（PyTorch 2.2.2，CPU；节选「第六章第 2 节：bitmask」一段）"
[26] 0b11010
masked         ['-inf', 1.0, '-inf', 0.0, -1.0, '-inf']
[-2147483647, 2]
```

最后一行是词表 40、允许 token 0、31、33 的 bitmask：第一个 int32 的第 0 位和第 31 位为 1，是 $$1 + 2^{31}$$，按有符号 int32 存就是 $$1 + 2^{31} - 2^{32} = -2147483647$$；token 33 在第二个 int32 的第 1 位，是 2。第 31 位是符号位，kernel 里右移之后只取最低位，所以符号不影响结果。

**顺序有影响**：bitmask 必须在 top-k / top-p 之前。下面用 τ = 0.5、top-k = 3 比较两种顺序：

```python title="先 bitmask 后 top-k，和反过来（PyTorch，CPU）"
def top_k_top_p_row(logits, k, p):
    """一行 logits 的 top-k / top-p：留最大的 k 个里累计概率首次达到 p 的最小前缀。"""
    order = torch.argsort(logits, descending=True)
    keep = order[:k]
    probs = torch.softmax(logits[keep], dim=-1)
    acc, kept = 0.0, []
    for i, t in enumerate(keep.tolist()):
        if logits[t] == NEG_INF:
            break
        kept.append(t)
        acc += float(probs[i])
        if acc >= p:
            break
    out = torch.full_like(logits, NEG_INF)
    out[kept] = logits[kept]
    return out

a = top_k_top_p_row(apply_bitmask(logits / 0.5, bm), k=3, p=1.0)
b = apply_bitmask(top_k_top_p_row(logits / 0.5, k=3, p=1.0), bm)
show("mask->topk", a)
show("topk->mask", b)
```

```text title="logits_pipeline.py 的输出（PyTorch 2.2.2，CPU；节选「第六章第 2 节：先 bitmask 后 top-k，和反过来」一段）"
mask->topk     ['-inf', 2.0, '-inf', 0.0, -2.0, '-inf']
topk->mask     ['-inf', 2.0, '-inf', '-inf', '-inf', '-inf']
```

先 bitmask，top-k 在允许的 token 1、3、4 里挑最大的 3 个，三个都留下；先 top-k，留下的是 token 0、1、2，再被 bitmask 去掉 0 和 2，只剩 token 1。后一种把语法允许、概率也不低的 token 3、4 错误地排除了。vLLM 里 bitmask 在 model runner 里做，排在 `Sampler` 的所有步骤之前，自定义 processor 的文档字符串也写明它在 `grammar stages` 之后运行，`must not re-inflate grammar-masked tokens`。

### 3. Sampler 里的几步

| 步骤 | 对一行 logits 做什么 | 写在哪 |
|---|---|---|
| allowed_token_ids | 只留列出的 token，其余置为 −∞ | `logit_bias.py`：`_bias_kernel` |
| logit bias | 给指定的 token 加上一个数 | 同上 |
| min_tokens | 输出长度不够时，把停止 token 置为 −∞ | 同上 |
| 重复惩罚 `repetition_penalty` = r | prompt 或已输出里出现过的 token：logit 为正时除以 r，为负时乘以 r | `penalties.py`：`_penalties_kernel` |
| 频率惩罚 `frequency_penalty` = f | 减去 f × 这个 token 已输出的次数 | 同上 |
| 出现惩罚 `presence_penalty` = e | 已输出过的 token 减去 e | 同上 |
| 屏蔽词 | 前缀已经匹配上时，把屏蔽词的最后一个 token 置为 −∞ | `bad_words.py` |
| temperature | 除以 τ | `states.py`、`apply_temperature` |
| min-p | logit 小于「最大 logit + ln(min_p)」的置为 −∞，即概率小于「最大概率 × min_p」的去掉 | `min_p.py`：`_min_p_kernel` |

表：`Sampler` 里对 logits 的改写（vLLM v0.35.0，`vllm/v1/worker/gpu/sample/`）

重复惩罚的 kernel 里这一段：

```python title="vllm/v1/worker/gpu/sample/penalties.py：_penalties_kernel（v0.35.0，节选）"
# If token appears in prompt or output, apply, otherwise use 1.0 for no-op.
scale = tl.where(prompt_bin_mask | output_bin_mask, rep_penalty, 1.0)
# If logits are positive, divide by penalty, otherwise multiply by penalty.
logits *= tl.where(logits > 0, 1.0 / scale, scale)

# Apply frequency penalties.
logits -= freq_penalty * output_bin_counts
# Apply presence penalties.
logits -= pres_penalty * output_bin_mask
```

**手算**：还是 6 个词，logits = [2.0, 1.0, 0.5, 0.0, −1.0, −2.0]。这个请求的条件：语法不允许 token 5；logit_bias 给 token 3 加 1.5；prompt 里有 token 0，已经输出过 2 次 token 1；重复惩罚 1.2、频率惩罚 0.1、出现惩罚 0.2；τ = 0.5；min-p = 0.1；top-k = 3、top-p = 0.9。

| 步骤 | token 0 | token 1 | token 2 | token 3 | token 4 | token 5 |
|---|---:|---:|---:|---:|---:|---:|
| 原始 | 2.0 | 1.0 | 0.5 | 0.0 | −1.0 | −2.0 |
| bitmask | 2.0 | 1.0 | 0.5 | 0.0 | −1.0 | −∞ |
| logit bias | 2.0 | 1.0 | 0.5 | 1.5 | −1.0 | −∞ |
| 惩罚 | 2.0 ÷ 1.2 = 1.6667 | 1.0 ÷ 1.2 − 0.1 × 2 − 0.2 = 0.4333 | 0.5 | 1.5 | −1.0 | −∞ |
| ÷ τ | 3.3333 | 0.8667 | 1.0 | 3.0 | −2.0 | −∞ |
| min-p：门槛 3.3333 + ln 0.1 = 1.0307 | 3.3333 | −∞ | −∞ | 3.0 | −∞ | −∞ |
| top-k = 3、top-p = 0.9 | 3.3333 | −∞ | −∞ | 3.0 | −∞ | −∞ |
| 概率 | 0.5826 | 0 | 0 | 0.4174 | 0 | 0 |

表：一个请求的 logits 依次经过各步改写（6 个词）

**说明**：

- 惩罚：token 0 只在 prompt 里出现，只受重复惩罚；token 1 输出过 2 次，三种惩罚都受；token 3 被 logit bias 抬高到 1.5，但没出现过，不受惩罚；
- min-p 去掉了 token 1、2、4：它们的概率不到最大概率的 0.1。这一步之后只剩两个 token，top-k = 3 不起作用；token 0 的概率是 $$e^{3.3333} \div (e^{3.3333} + e^{3.0}) = 0.5826$$，不到 0.9，加上 token 3 到 1，两个都留下。

```python title="一个请求的 logits 依次经过各步（PyTorch，CPU）"
def apply_logit_bias(logits, bias):              # bias: {token: 加多少}
    logits = logits.clone()
    for t, b in bias.items():
        logits[t] += b
    return logits

def apply_penalties(logits, seen_prompt, out_counts, rep, freq, pres):
    """seen_prompt：prompt 里出现过的 token；out_counts：{token: 已输出次数}。"""
    logits = logits.clone()
    for t in range(logits.shape[-1]):
        cnt = out_counts.get(t, 0)
        if rep != 1.0 and (t in seen_prompt or cnt > 0):
            logits[t] = logits[t] / rep if logits[t] > 0 else logits[t] * rep
        logits[t] -= freq * cnt
        logits[t] -= pres * (1.0 if cnt > 0 else 0.0)
    return logits

def apply_min_p(logits, min_p):
    threshold = logits.max() + math.log(min_p)
    return logits.masked_fill(logits < threshold, NEG_INF)

z = apply_bitmask(logits, make_bitmask([0, 1, 2, 3, 4], vocab_size=6))
show("bitmask", z)
z = apply_logit_bias(z, {3: 1.5})
show("logit_bias", z)
z = apply_penalties(z, seen_prompt={0}, out_counts={1: 2}, rep=1.2, freq=0.1, pres=0.2)
show("penalties", z)
z = z / 0.5
show("temperature", z)
z = apply_min_p(z, min_p=0.1)
show("min_p", z)
z = top_k_top_p_row(z, k=3, p=0.9)
show("top_k_top_p", z)
show("probs", torch.softmax(z, dim=-1))
```

```text title="logits_pipeline.py 的输出（PyTorch 2.2.2，CPU；节选「第六章第 3 节：一步里的顺序」一段）"
bitmask        [2.0, 1.0, 0.5, 0.0, -1.0, '-inf']
logit_bias     [2.0, 1.0, 0.5, 1.5, -1.0, '-inf']
penalties      [1.6667, 0.4333, 0.5, 1.5, -1.0, '-inf']
temperature    [3.3333, 0.8667, 1.0, 3.0, -2.0, '-inf']
min_p          [3.3333, '-inf', '-inf', 3.0, '-inf', '-inf']
top_k_top_p    [3.3333, '-inf', '-inf', 3.0, '-inf', '-inf']
probs          [0.5826, 0.0, 0.0, 0.4174, 0.0, 0.0]
```

和手算一致。这几个函数逐 token 循环，和上表的公式一一对应；vLLM 里每一步是一个按（行 × 词表块）并行的 Triton kernel。

### 4. 怎样批量做

一批里每个请求的参数都不同，但所有这些改写都是一个 kernel 处理整批：

- **每个参数一个按请求槽位排的数组**：`repetition_penalty`、`min_p`、`temperature` 等在 GPU 上各是一个 `[max_num_reqs]` 的数组，请求加入时写进它的槽位；
- **每行 logits 找到自己的请求**：kernel 的网格是（logits 行数 × 词表块数），每个程序先读 `expanded_idx_mapping[行号]` 得到请求槽位，再读这个槽位的参数。投机解码时一个请求有好几行 logits（第七章），它们指向同一个槽位；
- **参数是空操作的行提前返回**：`_penalties_kernel` 里三种惩罚都没开的行不读 logits 直接返回，`_min_p_kernel` 里 `min_p == 0` 的行同样；
- **整批都不需要时不发起 kernel**：`apply_temperature` 先在 CPU 上判断这一批的温度是不是全为 0 或 1，是就不发起 kernel；`apply_min_p` 同理；
- **投机解码的草稿 token 也算「已输出」**：惩罚 kernel 在第 i 个草稿位置上，把同一请求前面 i 个草稿 token 也计入输出次数，所以每个位置看到的是「假设前面的草稿都被接受」时的输出历史。

**自定义 processor** 实现 `LogitsProcessor`（`vllm/v1/worker/gpu/sample/logits_processor/interface.py`）：`add_request(req_idx, sampling_params)` 在请求加入时调，返回这个 processor 会不会改这个请求的 logits；`apply(logits, ctx)` 每步对整批调一次，`ctx.expanded_idx_mapping` 给出每行属于哪个请求槽位，优先原地改。来源有两个：安装的包在 [entry point](# "tip: Python 包的插件登记机制：包在元数据里声明「某个组下有某个类」，别的程序用 importlib.metadata.entry_points 按组名找到它。") 组 `vllm.logits_processors` 下登记，或者启动时用完整类名列出（`loader.py`）。文档字符串规定了它在流水里的位置：在偏置、惩罚、屏蔽词和语法之后，在温度、min-p、top-k / top-p 之前，所以它看到的是没有缩放过的 logits。

### 5. 对融合采样选择的影响

第四章第 2 节的四个排除条件里，没有一条和 bitmask、logit bias、惩罚、min-p 有关：这些改写都在 `fused_sampler_eligible` 之前做完，只改 logits 的值。所以**有结构化输出的请求，这一批照样可以走融合采样**。

条件是融合 kernel 要满足第五章契约的第 2 条：输入里已经是 −∞ 的 token 一次都不能抽到，而且大部分 token 是 −∞ 时不能出 NaN。v0.35.0 对过滤 kernel 有专门的测试：`tests/v1/sample/test_topk_topp_sampler.py` 里 `TestTritonTopkTopp` 的 `test_topk_with_neginf_logits` 等三个测试，注释写的是 `Tests for -inf logits (e.g. from grammar / structured output masks)`。

真正会改变选择的是两件事：

1. **要不要返回处理后的 logprobs**。`logprobs_mode` 是 `processed_logits` 或 `processed_logprobs` 时，用户要的是这些改写之后的值，融合 kernel 不产出，这一批走分步采样（四个排除条件之一）；
2. **这一步有没有草稿 token**。有就整批走投机解码的验证，不再经过 `fused_sampler_eligible`（第七章第 4 节）。

`Sampler` 另外为每个请求记一个 `may_mask_logits`：这个请求的改写会不会留下 −∞（min-p、top-k、top-p、思考预算、各个 processor 的 `add_request` 返回值）。它不参与融合采样的选择，投机解码的重采样 kernel 用它决定能不能跳过整块都是 −∞ 的词表块（第七章第 3 节）。

## 七、投机解码的验证与拒绝采样

### 1. 算什么

投机解码的一轮：一个便宜的草稿模型先接着当前上下文猜 k 个 token $$x_1, \dots, x_k$$，第 i 个是从草稿的分布 $$q_i$$ 里抽的；目标模型再对「上下文 + 这 k 个 token」做一次前向，一次得到 k + 1 个位置的分布 $$p_1, \dots, p_{k+1}$$（$$p_i$$ 是看到前 i − 1 个草稿 token 之后、第 i 个位置的分布）。验证决定接受几个：

1. 从 i = 1 开始，以概率 $$\min\left(1, \frac{p_i(x_i)}{q_i(x_i)}\right)$$ 接受 $$x_i$$。具体做法是取一个 0 到 1 之间均匀分布的随机数 u，$$u < p_i(x_i) / q_i(x_i)$$ 就接受；
2. 第一个被拒的位置 i，不再用 $$x_i$$，而是从**剩余分布**里重新抽一个：

   $$
   r_i(x) = \frac{\max\left(0,\ p_i(x) - q_i(x)\right)}{\sum_y \max\left(0,\ p_i(y) - q_i(y)\right)}
   $$

   这个位置之后的草稿全部作废，这一轮结束；
3. k 个全部接受，再从 $$p_{k+1}$$ 多抽一个（bonus token），这一轮输出 k + 1 个。

所以一轮输出 1 到 k + 1 个 token，每个位置的输出分布都严格等于 $$p_i$$。一个位置上输出 x 的概率是两部分之和：草稿抽中 x 并被接受，概率 $$q(x) \cdot \min(1, p(x)/q(x)) = \min(p(x), q(x))$$；草稿被拒（概率 $$1 - \sum_y \min(p(y), q(y))$$）后从 r 里抽中 x。两部分相加正好是 $$p(x)$$，完整推导见[《投机解码——草稿、验证与收益条件》的「投机解码的算法与分布等式」一章](/speculative-decoding-draft-verify-and-payoff.html#三投机解码的算法与分布等式)。

写成循环：

```python title="拒绝采样的验证（纯 Python 循环，一个请求）"
out = []
for i in range(k):
    x = draft[i]
    if u[i] < min(1.0, p[i][x] / q[i][x]):
        out.append(x)                        # 接受，看下一个
        continue
    r = [max(0.0, p[i][y] - q[i][y]) for y in range(V)]
    out.append(sample(r, normalize=True))    # 第一个被拒：从剩余分布重抽
    break
else:
    out.append(sample(p[k]))                 # 全部接受：多送一个
```

两种特殊情况：

- **贪心请求**（temperature = 0）：目标分布退化成「只有 argmax 一个 token」。草稿 token 等于目标的 argmax 就接受，否则这个位置直接输出目标的 argmax；
- **草稿也是贪心的**：草稿每步取自己的 argmax，相当于 $$q_i$$ 是只在 $$x_i$$ 上为 1 的分布。接受概率变成 $$\min(1, p_i(x_i)) = p_i(x_i)$$，剩余分布是「把 $$x_i$$ 去掉后的 $$p_i$$ 重新归一化」。vLLM 的 `draft_sample_method` 默认是 `greedy`，就是这种（源码说明：`the draft probabilities are treated as one-hot during rejection sampling`）；设成 `probabilistic` 时草稿按自己的分布抽，验证时要用到完整的草稿 logits，多占显存。

### 2. 手算：词表 4、k = 2

草稿猜了 2 个 token：$$x_1$$ = token 0、$$x_2$$ = token 2。为了能手算，例子里假设目标在各位置的分布不随前面的草稿 token 变化。

| 分布 | token 0 | token 1 | token 2 | token 3 |
|---|---:|---:|---:|---:|
| $$q_1$$（草稿，位置 1） | 0.6 | 0.2 | 0.1 | 0.1 |
| $$p_1$$（目标，位置 1） | 0.5 | 0.3 | 0.1 | 0.1 |
| $$q_2$$（草稿，位置 2） | 0.1 | 0.2 | 0.6 | 0.1 |
| $$p_2$$（目标，位置 2） | 0.2 | 0.4 | 0.3 | 0.1 |
| $$p_3$$（目标，bonus） | 0.25 | 0.25 | 0.25 | 0.25 |

表：词表 4、k = 2 的草稿分布与目标分布

**逐步**（取 $$u_1 = 0.4$$、$$u_2 = 0.7$$）：

1. 位置 1：$$x_1$$ = token 0，接受概率 $$\min(1, 0.5 / 0.6) = 0.8333$$。$$u_1 = 0.4 < 0.8333$$，接受，输出 token 0；
2. 位置 2：$$x_2$$ = token 2，接受概率 $$\min(1, 0.3 / 0.6) = 0.5$$。$$u_2 = 0.7 \ge 0.5$$，拒绝；
3. 剩余分布：$$p_2 - q_2$$ = [0.1, 0.2, −0.3, 0]，取正部 [0.1, 0.2, 0, 0]，和为 0.3，归一化得 [1/3, 2/3, 0, 0]。从中抽一个：token 0 的概率 1/3，token 1 的概率 2/3。token 2（被拒的那个）和 token 3 在这里不可能出现；
4. 这一轮输出 2 个 token：token 0，和从 [1/3, 2/3, 0, 0] 抽出的那个。$$p_3$$ 用不到。

换两组随机数：$$u_1 = 0.9$$ 时位置 1 就被拒（0.9 ≥ 0.8333），剩余分布是 $$p_1 - q_1$$ = [−0.1, 0.1, 0, 0] 的正部归一化，即 [0, 1, 0, 0]，这一轮只输出 token 1；$$u_1 = 0.4$$、$$u_2 = 0.3$$ 时两个都接受，再从 $$p_3$$ 抽 bonus，输出 3 个。

**验算位置 2 的输出分布确实是 $$p_2$$**：

| | token 0 | token 1 | token 2 | token 3 | 合计 |
|---|---:|---:|---:|---:|---:|
| $$\min(p_2, q_2)$$：草稿抽中且被接受 | 0.1 | 0.2 | 0.3 | 0.1 | 0.7 |
| 被拒的概率 × $$r_2$$ | 0.3 × 1/3 = 0.1 | 0.3 × 2/3 = 0.2 | 0 | 0 | 0.3 |
| 合计 | 0.2 | 0.4 | 0.3 | 0.1 | 1 |
| $$p_2$$ | 0.2 | 0.4 | 0.3 | 0.1 | 1 |

表：位置 2 上两条路径的概率相加等于目标分布

位置 1 同样：$$\min(p_1, q_1)$$ = [0.5, 0.2, 0.1, 0.1]，和为 0.9；被拒的概率 0.1 乘 $$r_1$$ = [0, 1, 0, 0] 得 [0, 0.1, 0, 0]；相加 [0.5, 0.3, 0.1, 0.1] = $$p_1$$。

平均每轮输出几个 token：位置 1 总有输出；位置 1 被接受（概率 0.9）才有位置 2 的输出；两个都接受（0.9 × 0.7 = 0.63）才有 bonus。期望是 1 + 0.9 + 0.63 = 2.53 个。

**最小实现**：一个请求的验证照上面的循环写，重采样的函数作为参数传进去。演示时让它直接取概率最大的那个，并记下它收到的分布：

```python title="一个请求的验证（PyTorch，CPU）"
def verify_one(p_rows, q_rows, draft, u_accept, resample):
    out = []
    k = len(draft)
    for i in range(k):
        x = draft[i]
        p, q = p_rows[i][x], q_rows[i][x]
        # !ref sd-accept
        if u_accept[i] < min(1.0, p / q):
            out.append(x)                                  # 接受，看下一个
            continue
        # !ref sd-res
        residual = (p_rows[i] - q_rows[i]).clamp_min(0)   # 第一个被拒的位置
        out.append(resample(residual / residual.sum()))
        return out                                         # 后面的草稿全部作废
    # !ref sd-bonus
    out.append(resample(p_rows[k]))                        # 全部接受：多送一个
    return out

p_rows = torch.tensor([[0.5, 0.3, 0.1, 0.1],      # p1：位置 1 的目标分布
                       [0.2, 0.4, 0.3, 0.1],      # p2
                       [0.25, 0.25, 0.25, 0.25]]) # p3：两个都接受时的 bonus
q_rows = torch.tensor([[0.6, 0.2, 0.1, 0.1],      # q1：草稿在位置 1 的分布
                       [0.1, 0.2, 0.6, 0.1]])     # q2

picked = []
def resample(dist):
    picked.append([round(v, 4) for v in dist.tolist()])
    return int(torch.argmax(dist))                # 演示用：取概率最大的
print(verify_one(p_rows, q_rows, [0, 2], [0.4, 0.7], resample), picked)
picked.clear()
print(verify_one(p_rows, q_rows, [0, 2], [0.9, 0.7], resample), picked)
picked.clear()
print(verify_one(p_rows, q_rows, [0, 2], [0.4, 0.3], resample), picked)
```

```text title="spec_decode_rejection.py 的输出（PyTorch 2.2.2，CPU；节选「第七章第 2 节：手算例子」一段）"
[0, 1] [[0.3333, 0.6667, 0.0, 0.0]]
[1] [[0.0, 1.0, 0.0, 0.0]]
[0, 2, 0] [[0.25, 0.25, 0.25, 0.25]]
```

三行对应手算的三组随机数：第一行位置 2 被拒，[剩余分布](#sd-res)是 [1/3, 2/3, 0, 0]，演示用的 `resample` 取了概率大的 token 1；第二行位置 1 就被拒，剩余分布是 [0, 1, 0, 0]；第三行两个都[接受](#sd-accept)，[bonus](#sd-bonus) 从 $$p_3$$ 抽（四个概率相同，`argmax` 取第一个，即 token 0）。

**验证分布**：把整个过程重复 50 万次，草稿真的从 $$q_i$$ 抽，重采样真的按剩余分布抽，统计每个位置输出的频率。逻辑和 `verify_one` 相同，只是 50 万次试验一起算：

```python title="50 万次试验一起验证（PyTorch，CPU）"
def verify_batch(p_rows, q_rows, n_trials, gen):
    """返回 [n_trials, k+1] 的输出（没有输出的位置填 -1）和每次输出的个数。"""
    k, V = q_rows.shape
    out = torch.full((n_trials, k + 1), -1, dtype=torch.long)
    alive = torch.ones(n_trials, dtype=torch.bool)        # 前面都接受了
    for i in range(k):
        x = torch.multinomial(q_rows[i].expand(n_trials, V), 1, True, generator=gen)[:, 0]
        ratio = (p_rows[i][x] / q_rows[i][x]).clamp(max=1.0)
        u = torch.rand(n_trials, generator=gen)
        acc = alive & (u < ratio)
        rej = alive & ~acc
        residual = (p_rows[i] - q_rows[i]).clamp_min(0)
        y = torch.multinomial((residual / residual.sum()).expand(n_trials, V), 1, True,
                              generator=gen)[:, 0]
        out[acc, i] = x[acc]
        out[rej, i] = y[rej]
        alive = acc
    bonus = torch.multinomial(p_rows[k].expand(n_trials, V), 1, True, generator=gen)[:, 0]
    out[alive, k] = bonus[alive]
    return out, (out >= 0).sum(dim=1)

N = 500_000
out, n_out = verify_batch(p_rows, q_rows, N, torch.Generator().manual_seed(0))
for i in range(3):
    col = out[:, i]
    col = col[col >= 0]
    freq = torch.bincount(col, minlength=4).double() / col.numel()
    print(i + 1, col.numel(), [round(v, 4) for v in freq.tolist()])
print("平均每步输出", round(float(n_out.double().mean()), 4), "个 token")
```


```text title="spec_decode_rejection.py 的输出（PyTorch 2.2.2，CPU；节选「第七章第 2 节：50 万次试验的频率」一段）"
1 500000 [0.5012, 0.3002, 0.0992, 0.0995]
2 450140 [0.2, 0.3995, 0.3, 0.1005]
3 315277 [0.2502, 0.2505, 0.2502, 0.2491]
平均每步输出 2.5308 个 token
```

每行依次是位置、有输出的试验次数、这个位置输出 token 0 到 3 的频率：

- 位置 1 的频率对 $$p_1$$ = [0.5, 0.3, 0.1, 0.1]，位置 2 对 $$p_2$$ = [0.2, 0.4, 0.3, 0.1]，bonus 对 $$p_3$$。偏差都在 0.002 以内；50 万次里概率 0.5 的频率标准差约 0.0007，位置 1 上 token 0 偏了 0.0012，不到 2 个标准差；
- 有输出的次数：位置 2 是 450140，约 0.9 × 50 万；位置 3 是 315277，约 0.63 × 50 万；
- 平均每轮 2.5308 个，手算的期望是 2.53。

草稿分布 $$q$$ 和目标分布 $$p$$ 差得多（位置 2 上草稿把 0.6 放在 token 2，目标只给 0.3），输出的分布照样是 $$p$$。草稿差只影响接受率，不影响正确性。

### 3. vLLM v0.35.0 的实现

**数据布局**。开投机解码时，一个请求这一步有「1 + 草稿数」行 logits：第 0 行是上一轮最后一个 token 之后的位置，后面每行对应一个草稿 token 之后的位置。一批里各请求的行连续排，`cu_num_logits` 是每个请求起始行的前缀和：

| logits 行 | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 属于哪个请求 | A | A | A | B | C |
| 请求内的位置（`expanded_local_pos`） | 0 | 1 | 2 | 0 | 0 |
| 这一行验证哪个草稿 token | A 的第 1 个 | A 的第 2 个 | A 的 bonus | B 的 bonus | C 的 bonus |

表：一批 3 个请求的 logits 行（A 有 2 个草稿 token，B、C 这一步没有），`cu_num_logits` = [0, 3, 4, 5]

**入口**：`RejectionSampler.__call__`（`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`）。

1. `gather_draft_sampled`：从输入里取出每行对应的草稿 token 和位置。请求还在 prefill 阶段时排进来的草稿位置是占位的，token 置为 −1，验证时一律拒绝；
2. 按请求分块：fp32 的目标 logits 一块不超过 1 GiB（`MAX_CHUNK_BYTES`），不把一个请求切开；
3. `_verify`：先调**普通采样用的同一个** `self.sampler.apply_sampling_params`，logit bias、惩罚、温度、min-p，以及 top-k / top-p，全部照第六章做一遍，得到的就是目标分布 $$p$$；再调 `rejection_sample`。

```python title="vllm/v1/worker/gpu/spec_decode/rejection_sampler.py：RejectionSampler._verify（v0.35.0，节选）"
processed_logits = self.sampler.apply_sampling_params(
    logits,
    expanded_idx_mapping,
    idx_mapping,
    idx_mapping_np,
    pos,
    draft_sampled,
    expanded_local_pos,
    seq_lens_upper_bound_np,
)
sampled, num_sampled = rejection_sample(
    processed_logits,
    draft_logits,
    draft_sampled,
    cu_num_logits,
    pos,
    idx_mapping,
    expanded_idx_mapping,
    expanded_local_pos,
    self.sampler.sampling_states.temperature.gpu,
    self.sampler.sampling_states.seeds.gpu,
    self.num_speculative_steps,
    ...
)
```

`rejection_sample`（`rejection_sampler_utils.py`）依次发起四个 Triton kernel：

| kernel | 网格 | 做什么 |
|---|---|---|
| `_compute_local_logits_stats_kernel` | logits 行数 × 词表块数（块大小 8192） | 每块求目标 logits 的最大值、指数和、argmax，草稿 logits 的最大值、指数和。后面要的 softmax 分母的对数（logsumexp，即 $$\log \sum_j e^{z_j}$$）和贪心用的 argmax 都由这些块内结果合并 |
| `_rejection_kernel` | 每个请求一个程序 | 沿这个请求的草稿位置循环，逐个做接受检验，遇到第一个拒绝就停；记下接受了几个 |
| `_resample_kernel` | 请求数 × 词表块数（块大小 1024） | 在第一个被拒的位置（全部接受时是 bonus 位置）算剩余分布，用 Gumbel-max 抽，每块出一个候选 |
| `_insert_resampled_kernel` | 每个请求一个程序 | 在各块的候选里取最大，写进输出，输出个数加 1 |

表：`rejection_sample` 的四个 Triton kernel（vLLM v0.35.0）

接受检验在 `_rejection_kernel` 里：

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

**说明**：

- [接受检验](#rk-test)在对数域里做：$$p(x) > u \cdot q(x)$$ 等价于 $$\log p(x) > \log u + \log q(x)$$。$$\log p(x)$$ 是这个 token 的 logit 减去整行的 logsumexp，logsumexp 由第一个 kernel 的块内结果合并，不需要对整行做 softmax；
- 草稿是贪心的（没有草稿 logits）时，`_compute_global_logprobs_and_logsumexp` 直接取 $$\log q = 0$$（源码注释：`One-hot draft: q(token) = 1, log_q = 0`），检验变成 $$u < p(x)$$；
- [贪心请求](#rk-greedy)不用随机数，比较草稿 token 和目标的 argmax，被拒时把目标的 argmax 直接写进输出，重采样 kernel 对它直接返回；
- 剩余分布在 `_resample_kernel` 里也是在对数域算的：$$\log(p - q) = \log p + \log(1 - q/p)$$，用 `log1p` 保持精度，$$q \ge p$$ 的位置置为 −∞；然后和普通采样一样做 Gumbel-max。草稿是贪心的时，剩余分布就是把被拒的那个 token 置为 −∞ 的目标 logits；
- 重采样 kernel 遇到整块都是 −∞ 的词表块（被 top-k / top-p、语法掩掉的）时可以跳过，前提是这一批里有请求的 `may_mask_logits` 为真（第六章第 5 节）。测试里有一项专门确认跳过前后结果逐位相同。

**随机数和普通采样怎样共用**：

- 种子和温度用的就是 `Sampler` 的 `SamplingStates`：`seeds.gpu`、`temperature.gpu`。请求带了 `seed` 用它的，没带就是入队时随机分配的那个（第四章第 2 节）；
- [接受检验的 u](#rk-u) 由（seed，位置）算出：`tl_rand32` 调的是 Triton 的 `tl.rand`；
- 重采样和 bonus 的抽样走 `gumbel_block_argmax`，噪声和普通采样的 Gumbel kernel 一样由（seed，位置，token 编号）散列得到（第四章第 6 节），带 seed 的请求开了投机解码照样可复现；
- 草稿模型自己采样时给位置加一个偏移 `_DRAFT_NOISE_SALT`（第四章第 6 节）。测试 `test_gumbel_drafted_rejection_sample_is_unbiased` 的文档字符串解释了为什么必须分开：草稿 token 是在某组噪声下赢得 argmax 的，如果剩余分布的重采样用同一组噪声，其他 token 的噪声都被「截」在赢家之下，草稿排得靠前的那些 token 会被少抽；去掉这个偏移，测试里的卡方统计量从约 12 升到约 1500（门槛约 70）。

**几种验证方法**：`SpeculativeConfig.rejection_sample_method` 有四个取值。

| 取值 | 做法 |
|---|---|
| `standard`（默认） | 上面的逐个检验（Leviathan et al., 2023） |
| `block` | 块验证（Sun et al., 2024）：把整串草稿当作一个整体检验；按期望接受的前缀不比逐个检验短，每个位置的输出分布仍等于目标分布（测试 `test_block_verification_accepts_at_least_as_many`、`test_block_verification_rejection_sample`） |
| `synthetic` | 不看目标分布，按配置里给定的各位置接受率接受（`accepted = u < rate`） |
| `fly` | FLy：在逐个检验的基础上，按目标分布的熵推迟拒绝，有损 |

表：`rejection_sample_method` 的四个取值（vLLM v0.35.0，`vllm/config/speculative.py`）

只有 `standard` 和 `block` 保证输出分布等于目标分布；`synthetic` 不看目标分布，`fly` 的配置说明自己写的是 `lossy`。

### 4. 每步怎样被选中

普通采样和投机解码的验证在 model runner 里按这一步的 batch 二选一：

```python title="vllm/v1/worker/gpu/model_runner.py：GPUModelRunner.sample（v0.35.0，节选）"
if input_batch.num_reqs == 0:
    # This rank owns no requests this step. It contributes an
    # all-padding block to the gather below.
    sampler_output = None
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

**说明**：

- 选择是**整批**的：这一步只要有一个请求带着草稿 token，整批都交给 `RejectionSampler`；[一个草稿 token 都没有](#mr-plain)（或者没开投机解码）才走普通的 `Sampler`；
- 这一步没有草稿的请求在 `RejectionSampler` 里只有一行 logits，`_rejection_kernel` 的循环一次都不进，`_resample_kernel` 把这一行当作 bonus 位置，从目标分布抽一个。结果和普通采样的分步路径相同：同一套前处理、同一个 Gumbel 噪声；
- `RejectionSampler` 里**没有融合采样**：top-k / top-p 在 `apply_sampling_params` 里就做掉了，四个 kernel 都是 Triton 写的，不调 FlashInfer。所以开了投机解码、这一步有草稿时，第四章的四个排除条件不起作用；
- 请求这一步有没有草稿、有几个，由投机解码的调度决定（还在 prefill 的请求没有，`gather_draft_sampled` 会把占位的草稿置为 −1）。

把第四章的判断表加上这一层：

| 这一步的 batch | 走哪条路 |
|---|---|
| 没开投机解码，或这一步所有请求都没有草稿 token | `Sampler`：按四个排除条件在融合采样和分步采样之间选（第四章第 8 节） |
| 至少一个请求有草稿 token | `RejectionSampler`：整批走四个 Triton kernel；没有草稿的请求只抽 bonus |

表：普通采样与投机解码验证的选择（vLLM v0.35.0）

## 八、测试与验收

### 1. 采样的测试

| 文件 | 测什么 |
|---|---|
| `tests/v1/sample/test_topk_topp_sampler.py` | 过滤的各实现互相一致（`test_topk_impl_equivalence`）；Triton 过滤对各种 k、p、batch、词表大小、非连续输入，以及大量 −∞ 的输入；FlashInfer 采样的健壮性和分布检验；CPU 过滤 kernel；`flashinfer_sampler_supported` 的回退 |
| `tests/v1/worker/test_gpu_gumbel_sample.py` | Gumbel kernel：散列函数的已知答案、分布（50 万次采样、20 万词表、长尾分布）、temperature 为 0 返回 argmax、概率为 0 的 token 从不被抽到、词表大小不是块大小整数倍、草稿用独立的噪声流 |
| `tests/v1/worker/test_gpu_sampler_flags.py` | 每请求的标记：哪些请求需要前处理、`has_topp_only_rows` |
| `tests/kernels/test_cpu_fused_sampling.py` | CPU 的 `greedy_argmax`、`fused_gumbel_argmax`：和 `argmax` 逐位比、卡方检验、相同 seed 结果相同、不同 seed 结果不同、不分配中间张量 |

表：采样相关的测试文件（vLLM v0.35.0）

采样测试分四类，写新 kernel 时都要有：

1. **确定的部分逐位比**：过滤（哪些位置变成 −∞）是确定的，各实现之间可以直接比；贪心和 `argmax` 比；
2. **随机的部分做分布检验**：卡方或 z 分数，和理论分布比；
3. **可复现性**：同一个（seed，位置）两次结果相同，不同 seed 不同；
4. **支撑集**：概率为 0 的 token 一次都不出现。

### 2. logits 改写与投机解码的测试

| 文件 | 测什么 |
|---|---|
| `tests/v1/worker/test_gpu_logit_bias.py` | min_tokens：输出不够长时屏蔽停止 token；屏蔽后整行都是 −∞ 时恢复停止 token（和结构化输出同时开时）；一批里各请求分别处理 |
| `tests/v1/worker/test_gpu_bad_words.py` | 屏蔽词：前缀落在已输出的 token、草稿 token、或跨两者时都能匹配；槽位复用时清掉旧状态 |
| `tests/v1/worker/test_gpu_logits_processors.py` | 自定义 processor 的生命周期和它在流水里的位置 |
| `tests/v1/worker/test_logits_processor_loader.py` | 从 entry point 和完整类名加载 processor、参数在请求进入时校验 |
| `tests/v1/worker/cpu/test_cpu_structured_outputs.py` | CPU 上应用 bitmask：只改映射到的行、int32 的边界和符号位 |
| `tests/v1/spec_decode/test_rejection_sampler_utils.py` | 拒绝采样：每个位置的输出分布等于目标分布（卡方，`test_stochastic_rejection_sample`）、贪心只接受等于 argmax 的草稿、草稿和重采样不共用噪声、占位草稿一律拒绝、全是 NaN 的 logits 也输出合法编号、跳过 −∞ 词表块前后逐位相同、块验证 |
| `tests/v1/worker/test_gpu_rejection_sampler_chunking.py` | 按请求分块验证和整批验证结果一致；logprobs 的各种模式 |

表：logits 改写与投机解码的测试文件（vLLM v0.35.0）

拒绝采样的分布检验和第五章的融合采样是同一个思路：参照物是**目标分布**本身，不是另一个实现的输出。`test_stochastic_rejection_sample` 固定一组目标 logits 和草稿 logits，模拟很多次独立的投机解码，对每个位置上被输出的 token 做卡方检验；门槛取 $$df + 10\sqrt{2\,df}$$（df 是自由度），按源码注释约等于 10 个标准差，实际上不会误报。期望次数不到 5 的 token 合并成一格再算。第七章第 2 节的 50 万次试验是这个检验的 CPU 小版本。

### 3. 确认选中了谁

- 融合采样：FlashInfer 可用时启动日志有 `Using FlashInfer for top-p & top-k sampling.`；不可用时是一条 `FlashInfer top-p/top-k sampling unavailable: ...; falling back.` 的警告。某一步走没走融合，看这一批里有没有四个排除条件里的任何一个；
- 投机解码：这一步走没走 `RejectionSampler`，看这一批有没有草稿 token（第七章第 4 节）；`rejection_sample_method` 用的是哪一种，看启动参数。

按症状排查的顺序见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

## 九、「每步才定」的共同结构与代价

all-reduce 和采样计算上毫无关系，但选择方式相同：都要看这一次的输入才能定用哪个实现。all-reduce 一侧的细节见[《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html)。

### 1. 共同结构

| | all-reduce | 采样 |
|---|---|---|
| 判断依据 | 这次调用的张量：字节数、dtype、形状 | 这一批请求：有没有 top-k / top-p、贪心、seed、要不要处理后的 logprobs；有没有草稿 token |
| 判断写在哪 | `CudaCommunicator.all_reduce` 里的一串 `if` | `Sampler.sample` 里的 `fused_sampler_eligible`；model runner 里选 `Sampler` 还是 `RejectionSampler` |
| 谁回答「接不接」 | 每个候选自己的 `should_*` 方法 | 调用方统一判断（候选少，条件相同） |
| 启动时定的部分 | 每个候选的 `disabled`（硬件、拓扑、库） | `use_flashinfer`、`use_xpu_sampler` |
| 兜底 | pynccl，再到 `torch.distributed` | 过滤 + Gumbel |
| 判断读什么 | 张量的元信息 | CPU 上的 NumPy 数组 |

表：all-reduce 与采样在选择结构上的对应

两处都是**两级**：启动时把「这台机器上永远不可能用」的候选排除掉，存成一个布尔值；每步在剩下的里面按输入选。能在启动时排除的尽量在启动时排除，留到每步的只有真正依赖输入的那一小部分。

### 2. 代价

**1、每步多几次判断。** 采样每步一次，读几个 NumPy 数组；all-reduce 每次调用要过若干个 `should_*`，Llama 3 8B 每步 65 次。这些判断都不碰 GPU，但它们在 Python 里，排在每一步的 CPU 时间里。

**2、候选要常驻。** 采样的候选几乎不占资源：融合 kernel 只是代码和预热。all-reduce 的每个候选都要常驻自己的缓冲区，见[《通信算子》的「每次调用才选的代价与 CUDA Graph」一章](/communication-operators-all-reduce-and-overlap.html#八每次调用才选的代价与-cuda-graph)。

**3、结果可能随 batch 的组成而变。** 同一个请求：

- 和不同的请求拼批，T 不同，all-reduce 走的实现不同，浮点加法顺序不同，隐藏状态的末位可能不同；
- 和一个带 seed 的请求拼在一批，就从融合采样换到分步采样，用的随机数不同，抽到的 token 可能不同（分布相同）。

需要「同一个请求不管和谁拼批，输出都一样」时，all-reduce 一侧用 `VLLM_BATCH_INVARIANT=1` 把顺序不固定的候选全部关掉；采样一侧给请求带上 `seed`，它所在的批就都走由（seed，位置）决定噪声的 Gumbel kernel。

**4、测试矩阵变大。** 每个候选都要测，候选之间的边界（正好等于上限的消息、混合批）也要测。

### 3. 和 CUDA Graph 的配合

**采样在图外。** CUDA Graph 捕获的是模型的 `forward`；采样在 `forward` 返回之后由 model runner 调用，每步都真的执行那段 Python，判断每步都做。CUDA Graph 的原理见[《GPU 执行：如何让每个 Token 算得更快？》的「CUDA Graph：静态执行图捕获与重放」一节](/gpu-execution-kernels-and-graphs.html#2-cuda-graph静态执行图捕获与重放)。

**all-reduce 在图内，判断在捕获时固定。** 捕获一张图时判断链走一遍，被选中的实现发起的 kernel 被录进图里，重放时不再判断；vLLM 对每个捕获大小各捕获一张图，一张图对应一个固定的消息大小，所以捕获时的选择对它的每次重放都成立。由此 `should_*` 只能依赖捕获时就确定的东西，「每步才定」在图和编译下变成了「每种形状定一次」。细节见[《通信算子》的「每次调用才选的代价与 CUDA Graph」一章](/communication-operators-all-reduce-and-overlap.html#八每次调用才选的代价与-cuda-graph)。

### 4. 和前面几类算子的对比

| 算子 | 选择的依据 | 什么时候定 | 结果存在哪 | 运行中能换吗 | 没被选中的实现占资源吗 |
|---|---|---|---|---|---|
| RMSNorm、激活 | 平台 | 构造层时 | 层对象上的一个方法引用 | 不换 | 不占 |
| 低比特线性层 | 权重格式、硬件 | 构造层时选，加载权重后按它重排 | 层对象上的 kernel，和重排过的权重 | 不能：权重已经排成它要的样子 | 不占 |
| attention 后端 | 平台、模型配置 | 构造 attention 层时 | 层对象上的后端实例，和按它分配的 KV cache | 不能：KV cache 已经按它的形状分配 | 不占 |
| all-reduce | 本次消息的大小、dtype | 每次调用（或每张图、每个编译范围） | 不存 | 每次都可能换 | 占：每个候选的缓冲区常驻 |
| 采样 | 本批请求的采样参数 | 每步 | 不存 | 每步都可能换 | 几乎不占（kernel 代码和预热） |

表：选择发生的三个时间点及其后果

MoE 层每步按 token 数查一次分块参数，属于同一类「每步才定」，见[《MoE 层（下）：选择、调参与接入》](/moe-layer-operators-selection-and-integration.html#四每步的决定按-token-数查分块参数)。

## 十、本文小结

- **为什么每步才能定**：融合采样能不能用取决于这一批里有没有贪心、带 seed、要处理后 logprobs 的请求；走普通采样还是投机解码的验证取决于这一步有没有草稿 token。这些启动时都不知道。
- **结构**：两级。启动时探测一次融合 kernel 能不能用（`use_flashinfer`、`use_xpu_sampler`）；每步按这一批的参数算 `fused_sampler_eligible`，只读 CPU 上的数组，不碰 GPU。选择是整批的：一个请求不满足，整批走分步。
- **采样的两条路**：融合（FlashInfer 或 XPU 的一个 kernel 做完过滤和抽样）和分步（Triton 过滤 + Gumbel kernel）。Gumbel kernel 的噪声由（seed，位置，token 编号）散列得到，所以能按请求复现、能和贪心混批；融合 kernel 的随机数不受每请求的 seed 控制，所以带 seed 的批不走它。
- **采样之前的改写**：model runner 里先屏蔽固定 token、应用结构化输出的 bitmask；`Sampler` 里依次是 logit bias、惩罚、屏蔽词、自定义 processor、思考预算、温度、min-p。都是一个 kernel 处理整批，每行按请求槽位读自己的参数。它们只改 logits 的值，不影响融合采样的选择；融合 kernel 要保证 −∞ 的 token 不被抽到。
- **投机解码的验证**：逐个按 min(1, p/q) 接受，第一个被拒的位置从 (p − q)+ 归一化后重采样，全部接受再抽一个 bonus；每个位置的输出分布严格等于目标分布。vLLM 用四个 Triton kernel 实现，复用 `Sampler` 的前处理和种子；一步里只要有草稿 token，整批走它，不用融合采样。
- **代价**：每步的判断开销、同一个请求的结果可能随拼批对象而变（带 seed 管住）、测试矩阵变大；采样在 CUDA Graph 之外，每步都判断。

**落地顺序**（加一种融合采样 kernel 时）：

1. 写 kernel，先过支撑集测试和健壮性测试（包括大量 −∞ 的输入）；
2. 过分布检验（只有 top-k、只有 top-p、两者都有）；
3. 写 `xxx_sampler_supported`，接进 `Sampler.__init__`；
4. 接进 `sample` 和 `_sample_random`，核对四个排除条件哪些对它仍然成立；
5. 登记预热。

**配套代码**：[`operator-development/per-step-selection/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/per-step-selection) 下的 `sampling.py`（第二、三章）、`logits_pipeline.py`（第六章）和 `spec_decode_rejection.py`（第七章），只依赖 PyTorch，在笔记本 CPU 上即可运行。本文涉及的真实实现对硬件的要求：

- CPU 采样 kernel：不需要 GPU；
- Triton 过滤、Gumbel kernel、bitmask kernel、拒绝采样的四个 kernel：一张能跑 Triton 的 GPU；
- FlashInfer 采样：一张 SM 数多于 16 的 NVIDIA 卡。

## 十一、自测

1. 第二章的手算例子，把 top-p 改成 0.8，其余不变，最后保留几个 token，概率各是多少？

   <details markdown="1"><summary>答案</summary>
   只保留 token 0，概率 1。top-k = 3 之后 token 0 的概率是 0.8438，已经达到 0.8，最小前缀只有它一个。按升序实现核对：`1 - p` = 0.2，升序累加是 0.0420、0.1562、1，前两个都不超过 0.2，去掉 token 2 和 token 1。
   </details>

2. 一批 32 个请求，全部是 temperature = 0.7、top-p = 0.9、不带 seed、不要 logprobs，运行在 FlashInfer 采样可用的 H100 上。这时再进来一个 temperature = 0 的请求，和它们拼成一批。先到的那 32 个请求的采样路径变不变？它们输出的分布变不变？

   <details markdown="1"><summary>答案</summary>
   路径变：`any_greedy` 为真，整批不走融合采样，改走「Triton 过滤 + Gumbel kernel」。分布不变：两条路统计等价。逐次的 token 可能不同，因为随机数来源换了。
   </details>

3. 词表 70，语法只允许 token 2、32、64。bitmask 一行有几个 int32？每个 int32 的值是多少？

   <details markdown="1"><summary>答案</summary>
   ceil(70 / 32) = 3 个。token 2 在第 0 个 int32 的第 2 位，值 4；token 32 在第 1 个的第 0 位，值 1；token 64 在第 2 个的第 0 位，值 1。所以是 [4, 1, 1]。
   </details>

4. 一个请求有 4 个 token、logits = [3.0, 2.0, 1.0, 0.0]，temperature = 1、min-p = 0.2，没有别的参数。min-p 之后剩下哪几个 token？

   <details markdown="1"><summary>答案</summary>
   门槛是最大 logit 加 ln 0.2：3.0 − 1.6094 = 1.3906。2.0 和 3.0 不小于它，留下；1.0 和 0.0 置为 −∞。换成概率看：token 1 的概率是 token 0 的 $$e^{-1} = 0.368$$ 倍，大于 0.2；token 2 是 $$e^{-2} = 0.135$$ 倍，小于 0.2。剩 token 0、1。
   </details>

5. 第七章的手算例子里，把 $$q_2$$ 改成 [0.2, 0.4, 0.3, 0.1]（和 $$p_2$$ 相同），其余不变。位置 2 的接受概率是多少？平均每轮输出几个 token？

   <details markdown="1"><summary>答案</summary>
   $$q_2 = p_2$$ 时任何草稿 token 的 $$p_2(x)/q_2(x) = 1$$，接受概率是 1。位置 1 不变，接受率 0.9。期望输出 1 + 0.9 + 0.9 × 1 = 2.8 个。
   </details>

6. 草稿是贪心的（`draft_sample_method` = `greedy`），某个位置草稿 token 是 x，目标分布 p = [0.1, 0.6, 0.2, 0.1]，x = token 2。接受的概率是多少？被拒后从什么分布重采样？

   <details markdown="1"><summary>答案</summary>
   贪心草稿的 q 是只在 x 上为 1 的分布，接受概率 $$\min(1, p(x)/1) = 0.2$$。剩余分布是 p − q 的正部：[0.1, 0.6, 0, 0.1]（token 2 上 0.2 − 1 < 0，取 0），归一化为 [0.125, 0.75, 0, 0.125]，也就是把 token 2 去掉后的 p 重新归一化。
   </details>

7. 开了投机解码和 FlashInfer 采样，一步里 40 个请求有 39 个带着草稿 token，1 个没有。那个没有草稿的请求走融合采样吗？

   <details markdown="1"><summary>答案</summary>
   不走。model runner 看的是整批：`num_draft_tokens` 不为 0，整批交给 `RejectionSampler`。那个请求在里面只有一行 logits，验证循环一次都不进，重采样 kernel 把这一行当作 bonus 位置，用 Gumbel-max 从目标分布抽一个。`RejectionSampler` 里没有融合采样。
   </details>

[^q0]: 线性层和 attention 的实现绑的是持久的东西（重排过的权重、按后端形状分配的 KV cache），这些东西启动时就有，而且定了之后换不了。采样绑的是这一批请求的属性：融合采样能不能用取决于这一批里有没有贪心请求、带 seed 的请求、要处理后 logprobs 的请求；走普通采样还是投机解码的验证取决于这一步有没有草稿 token。请求每步都在进出，这些启动时无从得知。详见[第四章](#四vllm-的采样实现与每步的选择)、[第七章](#七投机解码的验证与拒绝采样)。
[^q1]: 写在调用路径上：`Sampler.sample` 里的 `fused_sampler_eligible`，四个条件任一成立就不走融合采样；更外一层，`GPUModelRunner.sample` 看这一批有没有草稿 token，决定交给 `Sampler` 还是 `RejectionSampler`。判断只读 CPU 上的 NumPy 数组。代价是每步多几次 Python 里的判断、同一个请求的结果可能随拼批对象而变（带 seed 可以管住）、测试矩阵变大；采样在 CUDA Graph 之外，每步都真的执行这些判断。详见[第四章](#四vllm-的采样实现与每步的选择)、[第九章](#九每步才定的共同结构与代价)。
[^q2]: 用拒绝采样：位置 i 的草稿 token x 以概率 min(1, p(x)/q(x)) 接受；第一个被拒的位置从 max(0, p − q) 归一化后的分布重新抽，之后的草稿作废；全部接受再从下一个位置的 p 抽一个 bonus。一个位置输出 x 的概率是 min(p(x), q(x)) 加上「被拒的概率 × 剩余分布在 x 上的值」，两项之和正好是 p(x)。词表 4、k = 2 的例子里位置 2：min(p, q) = [0.1, 0.2, 0.3, 0.1]，被拒概率 0.3 乘剩余分布 [1/3, 2/3, 0, 0] 得 [0.1, 0.2, 0, 0]，相加就是 p₂ = [0.2, 0.4, 0.3, 0.1]；50 万次模拟的频率和它的偏差在 0.002 以内。草稿差只降低接受率，不影响分布。详见[第七章](#七投机解码的验证与拒绝采样)。
[^q3]: 能。bitmask 在 model runner 里、进 `Sampler` 之前就把语法不允许的 token 写成 −∞；logit bias、惩罚、min-p 也都在 `fused_sampler_eligible` 之前做完。四个排除条件里没有一条和它们有关，所以这一批照样可以走融合采样，前提是融合 kernel 保证 −∞ 的 token 一次都抽不到、大量 −∞ 时不出 NaN。真正会改变选择的是要不要返回处理后的 logprobs（四个排除条件之一）和这一步有没有草稿 token（有就整批走投机解码的验证）。详见[第六章](#六采样之前logits-processor-与结构化输出的-bitmask)。
