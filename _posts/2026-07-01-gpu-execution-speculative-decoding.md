---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（07）：GPU 执行（下）：怎样让步数更少？
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2027-01-02
date: 2026-07-01 12:00:00
---

> **更新 @2026-12-26**：本文引用的是 vLLM v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

> **版本说明**：文件路径、类名和函数名以 vLLM v0.35.0（tag `4cc0dd4`）为准。

总延迟 = 单步耗时 × 步数。[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)把单步耗时压短了：异步调度、CUDA Graph、减少显存读写、量化，64 个请求的一步从 14.7 ms 变成 7.2 ms。步数没有变，300 个输出 token 仍要跑约 300 步。这一篇用**投机解码**减少步数：先用便宜的办法猜出后面几个 token，再让大模型一步检查完。本篇的问题是：

> **一步怎样得到不止一个 token，而输出和原来一样？为此 Scheduler、KV Cache 和采样各要改什么？[^q0]**

## 一、总览：一步多得几个 token

### 1. 为什么可行：多算几个位置几乎不花时间

普通 decode 一步只产出 1 个 token，下一个要等这一个出来才能算：

![传统 Decode 的逐 token 串行](/img/in-post/gpu-execution-speculative-decoding-sequential-decode.svg)

[上篇](/gpu-execution-kernels-and-graphs.html#2-代入例子每一步多少毫秒)算过，1 个请求走一步，读显存 5.3 ms，计算只要 0.04 ms，算力几乎全闲着。一步里算 4 个位置，计算是 0.14 ms，还是藏在 5.3 ms 里面。

问题是后面几个 token 还不知道。投机解码先用便宜的方法猜出来，再让大模型一次检查。猜的一方叫 **draft**，大模型叫 **target**，一次猜的个数记作 **K**。

全文沿用上篇的例子：Llama-3-70B、BF16、8 张 H100（TP=8），一个请求 prompt 2050 个 token、输出 300 个。K 统一取 3。一步的时间仍这样估，每个 token 的计算是 35 µs，通信是 10 µs：

$$
\text{一步的时间} \approx \max(\text{读显存},\ \text{计算}) + \text{卡间通信} + 3\ \text{ms}
$$

### 2. 本篇的主线

前两章讲原理，中间四章跟着 vLLM 的一步，看每个组件改了什么，最后算什么时候划算：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：下篇主线：先懂原理，再跟着一步看 Scheduler、KV、采样各改了什么，最后算什么时候划算
flowchart TB
    P["<b>承接上篇（第一章）</b><br/>• 一步已经压短，300 个 token 仍要约 300 步<br/>• 1 个请求时，计算 0.04 ms，读显存 5.3 ms，算力闲着<br/>• 用闲着的算力，一步多得几个 token"]
    subgraph WHY["原理：先猜，再验证"]
        direction TB
        A["<b>猜 K 个，一次验证（第二章）</b><br/>• 能并行的是验证，不是生成<br/>• 第一个被拒的位置之后全部作废<br/>• 拒绝采样：输出的分布和 target 一样"]
        B["<b>候选从哪来（第三章）</b><br/>• 串行猜 K 次：EAGLE-3、MTP、独立小模型<br/>• 一次猜 K 个：DFlash、DSpark<br/>• 不跑模型：n-gram、suffix"]
        A -- "猜得准不准，看 draft" --> B
    end
    subgraph STEP["vLLM 里的一步：每个组件改了什么"]
        direction TB
        S0["<b>一步的顺序（第四章）</b><br/>• 先验证上一步猜的，再为下一步猜<br/>• draft 留在显存，Scheduler 用 -1 占位<br/>• 凑齐 1 + K 行，继续用整图"]
        S1["<b>Scheduler：预算（第五章）</b><br/>• 每个请求排 1 + K 个，都从 token 预算扣<br/>• 预算不够：老请求截断 draft，新请求等下一步<br/>• 占掉的预算，是 prompt 少读的部分"]
        S2["<b>KV：lookahead 与回退（第六章）</b><br/>• draft 模型马上要写 KV，提前多留 K 格<br/>• 跨过 block 边界时要多拿一个 block<br/>• 猜错只减计数，旧 KV 下一步盖掉"]
        S3["<b>RejectionSampler：收下几个（第七章）</b><br/>• 每个请求取 1 + K 行 logits<br/>• 统计、逐位核对、重采、写回四步<br/>• standard、block、fly 三种验证"]
        S0 -- "排多少" --> S1
        S1 -- "放在哪" --> S2
        S2 -- "算完以后收下几个" --> S3
    end
    C["<b>什么时候划算，K 取多大（第八章）</b><br/>• K = 3 时，约 47 个请求是分界<br/>• 64 个请求快 1.6 倍，256 个反而更慢<br/>• Dynamic K、Adaptive Verification 按负载调"]
    M["<b>多卡与 PD 分离下的约束（第九章）</b><br/>• TP、PP、DP 各限制什么<br/>• PD 分离时 draft 从哪一步开始"]
    E["<b>两篇的总结（第十章）</b><br/>• 总延迟 = 单步耗时 × 步数，同一个请求逐项算一遍"]
    P --> A
    B -- "放进引擎" --> S0
    S3 -- "每步得到几个，就能算账" --> C
    C --> M
    M --> E
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef why fill:#fff8e1,stroke:#f9a825;
    classDef step fill:#e3f2fd,stroke:#1565c0;
    classDef last fill:#e8f5e9,stroke:#2e7d32;
    class P,E base;
    class A,B why;
    class S0,S1,S2,S3 step;
    class C,M last;
```

**说明**：

- **[第二章](#二猜-k-个一次验证)和[第三章](#三候选从哪来串行起草一次起草不跑模型)是原理**：为什么验证可以并行、怎样保证输出不变、候选由谁来猜。
- **[第四章](#四vllm-里的一步先验证再起草)到[第七章](#七rejectionsampler一批请求怎样一起验证)跟着一步走**：先看顺序，再依次看 Scheduler 排多少、KV 放在哪、算完收下几个。
- **[第八章](#八什么时候划算k-取多大)算账**：前面几章的代价都算进去，看多少个请求是分界，K 怎样随负载调。
- **[第九章](#九多卡与-pd-分离下的约束)**讲它和多卡、PD 分离一起用时的限制，**[第十章](#十两篇的总结总延迟--单步耗时--步数)**把上、下两篇合起来算一遍。

### 3. 投机解码里的几个对象

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 哪一章 |
|---|---|---|---|---|
| draft token | Speculator 在上一步末尾产出 | 显存里的 slot；Scheduler 用 `-1` 占位 | 到下一步 | 三、四 |
| draft 模型的权重 | 启动时加载 | 显存 | 整个实例 | 三 |
| draft 模型的 KV | 每步起草时写 | 显存，和 target 的 KV 分开存 | 和请求一样长 | 三、六 |
| 给 draft 预留的 lookahead 位置 | Scheduler 分配 block 时多留 | 显存里的 KV block | 一步，用不上的下一步覆盖 | 六 |
| 1 + K 行 logits | target 的一次 forward | 显存 | 一步，验证完就丢 | 七 |

Table: 投机解码涉及的对象及其生命周期

### 4. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 猜 K 个，一次验证 | 一轮怎样走<br/>拒绝采样怎样保证分布不变 |
| 三 | 候选从哪来 | EAGLE-3、MTP 串行起草<br/>DFlash、DSpark 一次起草<br/>n-gram、suffix 不跑模型 |
| 四 | vLLM 里的一步 | 四个组件<br/>连着两步的时间线<br/>怎样凑齐个数用上整图 |
| 五 | Scheduler：token 预算 | draft 占多少预算<br/>预算不够、快到最大长度时怎样排 |
| 六 | KV Cache：lookahead 与回退 | 为什么多留几格，各方法留多少<br/>猜错以后怎样退<br/>线性注意力的状态 |
| 七 | RejectionSampler | logits 怎样摆放<br/>四步 kernel<br/>standard、block、fly |
| 八 | 什么时候划算 | 加速比、分界点、接受率<br/>Dynamic K、Adaptive Verification |
| 九 | 多卡与 PD 分离 | TP、PP、DP、PD 分离、Prefix Cache 各有什么约束 |
| 十 | 两篇的总结 | 一个请求逐项算一遍 |
| 十一 | 自测 | 8 道题 |

Table: 本文的章节安排

## 二、猜 K 个，一次验证

> **target 一次检查 K 个猜出来的 token，为什么输出的分布和逐个生成完全一样？[^q1]**

### 1. 一轮怎样走

```mermaid
%% 图：投机解码的一轮：draft 串行猜 3 个，target 一次 forward 核对，按位置接受或重采
sequenceDiagram
    participant D as Draft<br/>(小而快)
    participant T as Target<br/>(大而准)
    participant V as 拒绝采样

    D->>D: 猜 3 个 token（便宜）
    D->>T: 候选 [$$d_1\ d_2\ d_3$$]
    Note over T: 一次 forward 同时算出<br/>4 个位置的分布 [$$p_1 \dots p_4$$]<br/>耗时约等于 1 次普通 decode
    T->>V: $$p_1 \dots p_4$$
    V->>V: 位置 1: $$p_1(d_1)/q_1(d_1)$$ > u → 接受 ✓
    V->>V: 位置 2: 拒绝 ✗ → 从剩下的分布里重采得 $$r_2$$
    Note over V: 位置 3 的候选作废
    V-->>T: 本轮得到 2 个 token: $$d_1, r_2$$
```

**说明**：

- **$$p$$ 是 target 给出的概率，$$q$$ 是 draft 给出的概率**。u 是每个位置抽的一个 0 到 1 之间的随机数，比值大于它就接受。规则怎么来的，见第 3 节。
- **一次 target forward 得到了 2 个 token**：接受的 1 个，加上被拒位置重采的 1 个。
- **从第一个被拒的位置起，后面全部作废**，因为它们是接着一个错的 token 往下猜的。
- **全部接受时能得到 K + 1 个**：最后一个位置算出的分布，正好用来再采一个，叫 bonus token。

### 2. 能并行的是验证，不是生成

token 之间的依赖并没有消失：$$d_2$$ 还是要等 $$d_1$$。能并行的是验证。候选已经全写出来了，每个位置前面是什么都已知，target 就能一次算完。

> [!NOTE] Java 经验参照：先猜后验，但不是「结果一样就接受」
>
> 「先用便宜的办法猜几步，再用权威的办法核对，猜错就回滚」，这在工程里很常见：CPU 的分支预测、乐观锁的 compare-and-set。有两处差别：
>
> - **接受的判据**。乐观锁是等值判断，版本号一样就提交。投机解码按概率接受：draft 和 target 对同一个 token 给的概率不同，按两者的比值决定。
> - **回滚的粒度**。乐观锁冲突时整笔事务作废。这里只丢掉第一个被拒位置之后的部分，前面接受的连 KV 都留着。

### 3. 拒绝采样：保证输出的分布不变

target 不能直接收下 draft 猜的 token，否则输出就成了 draft 的风格。每个 token 要按概率接受或拒绝，这个办法叫拒绝采样。设 target 给出的概率是 $$p(x)$$，draft 的是 $$q(x)$$。对 draft 猜的 $$x^*$$：

$$P(\text{接受 } x^*) = \min\left(1, \frac{p(x^*)}{q(x^*)}\right)$$

一旦拒绝，就从「target 认为可能、draft 低估了」的那部分里重采：

$$r(x) = \frac{\max\left(0, p(x) - q(x)\right)}{\sum_{z} \max\left(0, p(z) - q(z)\right)}$$

代入一个只有 3 个 token 的词表。先算接受的部分，再算拒绝后重采的部分，最后加起来：

| | A | B | C |
|---|---:|---:|---:|
| draft 的概率 q | 0.6 | 0.3 | 0.1 |
| target 的概率 p | 0.4 | 0.5 | 0.1 |
| 猜到它时，接受的概率 | 0.4 ÷ 0.6 = 0.67 | 1 | 1 |
| ① 猜到它并接受 | 0.6 × 0.67 = 0.4 | 0.3 × 1 = 0.3 | 0.1 × 1 = 0.1 |
| 猜到它但被拒绝，合计 0.2 | 0.6 − 0.4 = 0.2 | 0 | 0 |
| max(0, p − q) | 0 | 0.2 | 0 |
| 重采时的概率 r，上一行除以总和 0.2 | 0 | 1 | 0 |
| ② 拒绝后重采得到，0.2 × r | 0 | 0.2 | 0 |
| **最后输出它的概率，① + ②** | **0.4** | **0.5** | **0.1** |

Table: 拒绝采样之后，输出的概率正好等于 target 的概率

draft 猜 A 猜多了，多出来的 0.2 在拒绝时退掉，重采时全给了被低估的 B。最后一行和 target 完全一样，所以**投机解码只改变快慢，不改变输出的分布**。temperature 为 0 时，逐个 token 都相同。严格的证明见[《投机解码：草稿、验证与收益条件》](/speculative-decoding-draft-verify-and-payoff.html#三投机解码的算法与分布等式)。

## 三、候选从哪来：串行起草、一次起草、不跑模型

负责猜的组件，在 vLLM 里叫 **Speculator**。验证、接受、更新 KV 对谁都是同一套，区别只在怎么猜。

### 1. 常用的几种方法

| 方法 | 怎么猜 | 要不要另外训练 | draft 怎么跑 | 官方给出的增益：请求少 / 请求多 |
|---|---|---|---|---|
| **EAGLE-3** | 小的 draft 头，输入是 target 中间几层的 hidden state | 要，针对每个 target 单独训练 | 串行 K 次 | 高 / 中到高 |
| **MTP** | 模型自带的多 token 预测层 | 不用，但模型出厂时要带 | 串行 K 次 | 高 / 中到高 |
| **DFlash** | 小的 draft 模型，一次填出 K 个空位 | 要，针对每个 target 单独训练 | 1 次 | — |
| **DSpark** | 一次算出 K 个位置，再从左到右补上相邻依赖 | 要；DeepSeek-V4.1 自带 | 1 次 | — |
| Draft model | 另一个完整的小模型 | 不用，找一个同词表的小模型 | 串行 K 次 | 高 / 中 |
| n-gram | 在上文里找重复出现过的片段，接着抄 | 不用 | 不跑模型 | 低到中 / 中 |
| suffix | 同上，用后缀树找，也能查以前的输出 | 不用 | 不跑模型 | 低到中 / 中 |

Table: vLLM 里的几种 Speculator，「—」是官方文档没有给出

前四种是现在的主流，都用到了 target 自己算出来的东西，和 target 结合得越来越紧：

![从独立的 draft model 到单独训练的 EAGLE-3、DFlash，再到模型自带的 MTP 和 DSpark](/img/in-post/gpu-execution-speculative-decoding-speculation-spectrum.svg)

### 2. 串行起草：EAGLE-3 和 MTP

target 算到最后几层时，已经知道了很多关于「接下来要说什么」的信息。EAGLE-3 和 MTP 都把这些中间结果（hidden state）交给一个很小的模块，它只有一层左右，就能猜得比一个独立的小模型准：

![EAGLE-3 与 MTP：同一个 t0，各跑 3 次猜出 d1、d2、d3](/img/in-post/gpu-execution-speculative-decoding-eagle-vs-mtp.svg)

**说明**：

- **循环的方式一样**：第 1 次用 target 的中间结果和 t0 猜出 d1；之后每次用自己上一次的中间结果，加上刚猜的 token，接着往下猜。
- **第一次的输入不同**：EAGLE-3 取 target 靠前、中间、靠后三层的输出，拼起来；MTP 只取最后一层的输出。
- **这一层的来历不同**：EAGLE-3 的小头要针对每个 target 单独训练。MTP 是 DeepSeek、Qwen 等模型预训练时就多训练的几层，专门预测再往后的 token，推理时直接拿来用。

### 3. 一次起草：DFlash 和 DSpark

串行起草猜 K 个要跑 K 次，K 越大，起草越慢。DFlash 和 DSpark 把 K 个位置放进同一次 forward：

![串行起草跑 3 次，DFlash 和 DSpark 只跑 1 次](/img/in-post/gpu-execution-speculative-decoding-draft-ways.svg)

**说明**：

- **DFlash**：输入是 t0 加 K 个占位的空位，一次 forward 把空位全部填上。上文来自 target 中间几层的 hidden state，先转成 K、V 存进 draft 自己的 KV Cache。起草时间基本不随 K 增长，所以 K 可以取得比较大。论文在 Qwen3-8B 上报告，比 EAGLE-3 快约 2.4 倍（[DFlash 论文](https://arxiv.org/pdf/2602.06036)，作者自己的实测）。
- **DFlash 的代价**：K 个位置同时选 token，后一个不知道前一个选了什么，可能各自合理、连起来不通。
- **DSpark**：同样一次 forward，再用一个很小的 Markov head 从左到右调整，让后一个 token 和前一个接得上。

启用 DFlash，要给出和 target 配套的 draft 模型：

```bash
vllm serve <target 模型> \
  --speculative-config '{"method": "dflash", "model": "<配套的 DFlash 模型>", "num_speculative_tokens": 7}'
```

vLLM v0.35.0 里还有几种同样一次起草的变体：DFlash2、DSpine、DFly、LiLiCorr、XPress。它们的区别主要在怎样补上位置之间的依赖，都继承或复用 DFlash 的执行路径。

各种方法的训练、接受率和候选树，见[《投机解码：草稿、接受率与树》](/speculative-decoding-drafters-acceptance-and-trees.html)。

### 4. draft 自己的 KV 有多大

跑模型的 Speculator 也有 KV Cache，和 target 的分开存：

- EAGLE-3 的小头只有一层，每个 token 4 KiB。2350 个 token 约 9 MiB，和 target 的 734 MiB 比可以忽略。
- 独立的 1B 小模型，每个 token 约 32 KiB，是 target 的十分之一，要算进显存预算。

## 四、vLLM 里的一步：先验证，再起草

### 1. 四个组件怎样配合

![投机解码在 vLLM 里涉及的四个组件](/img/in-post/decoding-extensions-spec-decode-roles.svg)

在代码里，每种方法是一个 Speculator 类（`vllm/v1/worker/gpu/spec_decode/`），都实现 `propose()`：

- EAGLE-3、MTP 和独立小模型共用「串行跑 K 次」的父类 `AutoRegressiveSpeculator`；
- DFlash 是 `DFlashSpeculator`，DSpark 继承它；
- n-gram 和 suffix 直接在 GPU 上查找。

### 2. 连着的两步：上一步末尾猜，下一步开头验证

一步的顺序是：

1. Scheduler 给请求排 1 + K 个 token；
2. target 跑一次 forward；
3. `RejectionSampler` 决定接受几个；
4. `Speculator.propose()` 用刚得到的 token 和 hidden state，猜下一步的 K 个，存进请求的 slot；
5. 结果回到 Scheduler，按被拒的个数回退。

把连着的两步画在一起：

![连着的两步里，调度、验证和起草各在什么时候](/img/in-post/gpu-execution-speculative-decoding-two-steps-timeline.svg)

**说明**：

- **s 是上一步最后确定的 token**，d1 到 d3 是上一步末尾猜的。第 N 步把这 4 个一起算。
- **第 N + 1 步在第 N 步算完之前就排好了**。draft 一直留在显存里，不回 CPU。Scheduler 用 3 个 `-1` 占位，真的 token 由 GPU 自己从 slot 里取。所以投机解码和[异步调度](/gpu-execution-kernels-and-graphs.html#三异步调度gpu-算这一步时cpu-排好下一步)能一起用。
- **收到第 N 步的结果，Scheduler 才知道拒了 2 个**。这时第 N + 1 步已经按「全部接受」排好，所以计数要减回去，见[第六章](#3-猜错了把计数减回去)。

### 3. 凑齐 1 + K 行，继续用整图

[CUDA Graph](/gpu-execution-kernels-and-graphs.html#四cuda-graph上千个-kernel-一次提交) 要求形状固定：纯 decode 批次能用整图，条件是每个请求的 token 数相同。开了投机解码，就是每个请求恰好 1 + K 个。

正在生成的请求都有 K 个 draft，自然满足。会破坏它的是刚从等待队列进来、只差 1 个 token 的请求，它还没有 draft。例如：

- PD 分离里，D 实例刚收到 KV 的请求；
- 被抢占后恢复、KV 又几乎全部命中 Prefix Cache 的请求。

vLLM 给它补上 K 个 `-1`，凑齐个数。这几个位置一定被拒绝，多算的几个位置换来整个批次都能用整图。这一步里已经排了别的 prefill 时就不补，反正用不了整图；用 Dynamic K 时也不补，因为 K 会变。

## 五、Scheduler：draft 也占 token 预算

### 1. 一个请求要 1 + K 个

Scheduler 每一步有一个 token 预算 `max_num_batched_tokens`。普通 decode 一个请求扣 1 个，带 draft 的扣 1 + K 个，和 prompt 的 token 用同一份预算。还在读 prompt 的请求不带 draft。

设预算是 2048，64 个请求正在生成，K = 3：

- 不开投机：生成占 64 个，留给 prompt 1984 个；
- 开投机：生成占 64 × 4 = 256 个，留给 prompt 1792 个。

prompt 每步少读 192 个，少了约 10%。所以开投机解码以后，新请求的首 token 会晚一点。请求越多、K 越大，挤掉的越多：512 个请求时，4 × 512 = 2048，生成就占满了整份预算，prompt 一个也排不进来。

### 2. 预算不够时：老请求截断，新请求等下一步

![开投机解码前后，一步的 token 预算怎样分；预算只剩 2 个时怎样处理](/img/in-post/gpu-execution-speculative-decoding-token-budget.svg)

预算快用完时，按请求是哪一种分开处理：

| 情况 | 怎样排 | 原因 |
|---|---|---|
| 正在生成的请求，要 1 + K 个，不够 | 截断 draft，只验证前面几个 | 至少能推进 1 个；多出的 draft 丢掉，损失很小 |
| 新进来、要补成 1 + K 个的请求，不够 | 这一步不排，后面的新请求也停下 | 排了凑不齐，整批都用不了整图，不如等一步 |
| 快到 `max_model_len` 的请求 | 最多排到 `max_model_len − 1` | 还要给新采样的 token 留 1 个位置 |
| 已经发出、还没回来的步必定让它达到 `max_tokens` 的请求 | 不再排 | 多排的一步结果一定会丢掉 |

Table: 带 draft 的请求在四种边界情况下怎样排

第一种情况在源码里就是两个最小值。预算和长度限制先把 `num_new_tokens` 压小，再按它截 draft：

```python title="vllm/v1/core/sched/scheduler.py：schedule() 里的老请求（节选）"
num_new_tokens = min(num_new_tokens, token_budget, input_budget - draft_slots)
num_new_tokens = min(
    num_new_tokens,
    self.max_model_len - request.num_computed_tokens - self.num_sampled_tokens_per_step,
)
...
if len(spec_token_ids) > num_scheduled_spec_tokens:
    spec_token_ids = spec_token_ids[:num_scheduled_spec_tokens]
```

`input_budget` 管的是 target 和 draft 两边的输入总量。用独立小模型起草时，每个请求在它的输入里还要多占 1 个位置（`draft_slots` = 1），所以要先留出来；EAGLE-3、MTP、DFlash 这些方法是 0。

怎样从 `num_tokens_with_spec` 算出 1 + K，见[《Scheduler》](/scheduler-batch-and-fairness.html#33-prefilldecode投机解码只是差值不同)。

## 六、KV Cache：lookahead 与回退

> **draft 可能猜错，它写下的 KV 怎么办？为什么还要提前多留几格？[^q2]**

### 1. 为什么多留 K 格

draft 模型自己也要写 KV。它在本步 target forward 之后马上就跑，来不及等下一次调度分配 block。所以 Scheduler 分 block 时，除了这一步要算的 1 + K 个，再多留 `num_lookahead_tokens` 格。各方法要留的格数不同：

| 方法 | 多留几格 | K = 3 时 |
|---|---|---:|
| EAGLE-3、MTP、独立小模型、DSpark | K | 3 |
| DFlash，默认布局 | K + 1：t0 和 K 个空位各占一格 | 4 |
| DFlash，用 t0 的位置直接预测 d1 的布局 | K | 3 |
| n-gram、suffix | 0，不跑模型 | 0 |

Table: 各方法的 num_lookahead_tokens

例子里每个 token 的 KV 在每张卡上是 40 KiB，留 3 格是 120 KiB。

### 2. 跨过 block 边界时，多拿一个 block

KV 按 block 分配，一次拿整个 block，所以多留的 3 格平时不花什么，只在快到 block 边界时才会多拿一个。设 block 有 16 格，请求已经算了 12 个：

![block 边界附近：为 lookahead 多拿一个 block，猜错后那个 block 接着用](/img/in-post/gpu-execution-speculative-decoding-lookahead-block.svg)

**说明**：

- **拿几个 block = ⌈（已算 + 这一步要算 + lookahead）÷ block 大小⌉**，总数不超过 `max_model_len`。这里是 ⌈（12 + 4 + 3）÷ 16⌉ = 2。
- **猜错了不归还**。下一步从第 14 格写起，很快又会用到 block B。还回去再领，只会多做事。
- **KV 快满时会有影响**。64 个请求里，只要有几个正好走到边界，就要多拿几个 block，可能提前触发抢占。

### 3. 猜错了，把计数减回去

```python title="vllm/v1/core/sched/scheduler.py：update_from_output()（简化）"
num_accepted = max(len(generated_token_ids) - num_sampled, 0)
num_rejected = len(scheduled_spec_token_ids) - num_accepted
request.num_computed_tokens -= num_rejected
if request.num_output_placeholders > 0:          # 异步调度时才有占位
    request.num_output_placeholders -= num_rejected
```

常说的「KV 回滚」就是 `num_computed_tokens` 这行减法。开着异步调度时，下一步已经按「K 个都接受」排好，占了 K 个位置，所以占位的个数也要减掉被拒的。被拒的 token 写下的 KV 留在原地，不清理。`num_computed_tokens` 退回去之后，下一步就从那个位置重新写，直接盖掉：

![连续两步的 KV 槽位（K=3）](/img/in-post/decoding-extensions-spec-kv-slots.svg)

**说明**：

1. 每步的输入是 1 + K 个，不是 K 个：上一步最后选出的那个 token，它的 KV 还没写，这一步要补上。
2. 没盖掉的旧 KV 不会被别的请求读到。Prefix Cache 只缓存已经确认的部分，也以 `num_computed_tokens` 为界。

{% include anim.html name="gpu-execution-speculative-decoding-spec-rollback-steps" title="draft 进预算、预留 lookahead、游标回退再覆盖的逐步演示（一个请求，K = 3，N 取 20）" %}

### 4. 为什么不清理旧 KV

前面两张图里，被拒的位置都没有清零，也没有释放。能这样做，靠两条边界：

- **读的边界**：attention kernel 只读前 `seq_lens` 个位置，它由 `num_computed_tokens` 算出。计数一退，旧 KV 就读不到了。
- **缓存的边界**：block 写满、并且里面的 token 都确定以后，才算 hash、放进 Prefix Cache。带着待验证 draft 的 block 不会被别的请求命中。

### 5. 线性注意力层：每步留 K + 1 份状态

普通 attention 的 KV 按 token 存，猜错的位置下次覆盖就行。Qwen3-Next 的[线性注意力层](/gpu-execution-kernels-and-graphs.html#2-线性注意力层没有-nn-矩阵换成一条状态链)不一样：历史累加在一份固定大小的状态里，加进去的 token 减不掉。所以开投机解码时，每个请求要留 K + 1 份状态，每验证一个位置存一份：

![线性注意力层的一份状态在 prefill、decode、投机解码三种场合怎样读写](/img/in-post/gpu-execution-speculative-decoding-linear-state.svg)

看图中最下面，K = 3，这一步的输入是 s、d1、d2、d3。d1 被接受、d2 被拒绝，最后一份「只含正确 token」的状态是第 1 份，下一步就从它接着算。一份状态是每层 1 MiB，所以代价是每层多存 3 MiB，和上下文长度无关。

## 七、RejectionSampler：一批请求怎样一起验证

> **一批里有的请求带 draft，有的不带，接受的个数也各不相同，GPU 怎样一次处理完？[^q3]**

### 1. 取哪些位置的 logits

普通情况，每个请求只取最后一个位置的 logits。带 draft 的请求要取 1 + K 个：前 K 行用来验证 d1 到 dK，最后一行用来采 bonus。还在读 prompt 的请求仍然只取最后一个位置。

所以 logits 不再是每个请求一行，总行数 = 请求数 + draft 总数。一批 3 个请求，R0 和 R2 各带 3 个 draft，R1 刚读完 prompt：

| | R0 | R1 | R2 |
|---|---|---|---|
| 输入 | s、d1、d2、d3 | prompt 的 100 个 token | s、d1、d2、d3 |
| 在批次里的位置 | 0 到 3 | 4 到 103 | 104 到 107 |
| 取哪些位置的 logits | 0 到 3 | 103 | 104 到 107 |
| 在 logits 里是第几行 | 0 到 3 | 4 | 5 到 8 |

Table: 3 个请求取出 9 行 logits

每个请求占第几行到第几行，记在一个前缀和数组 `cu_num_logits` 里，这里是 `[0, 4, 5, 9]`。有了它，各请求行数不同也能放进同一个矩阵。

### 2. 跟着 9 行 logits 走一遍

取出来以后，先按每个请求自己的采样参数处理：惩罚、temperature、top-k、top-p。同一个请求的几行用同一份参数。验证以处理后的分布为准，所以结果和不开投机时一样。采样参数怎样处理，见[《采样与结构化输出》](/output-shapes-sampling-and-structured-output.html)。

然后是四个 kernel，都在 GPU 上。图里用一个只有 4 个 token 的词表，draft 用默认的方式起草，接受的概率就是 target 给它的概率（原因见第 3 节）：

![一批 3 个请求怎样验证：从 target 的概率到写回 sampled](/img/in-post/gpu-execution-speculative-decoding-rejection-sampler-batch.svg)

| 步骤 | kernel | 做什么 | 怎样并行 |
|---|---|---|---|
| ① 统计 | `_compute_local_logits_stats_kernel` | 每行求最大值和指数和，后面把 logits 换成概率要用<br/>bonus 那一行不用求 | 每行按词表切成 8192 一段，一段一个任务 |
| ② 核对 | `_rejection_kernel` | 从 d1 开始逐个比较，遇到第一个被拒的停下，记下接受了几个 | 每个请求一个任务 |
| ③ 重采 | `_resample_kernel` | 有被拒的：在那一行去掉被拒的部分，再随机选一个<br/>全部接受、或没有 draft：直接在最后一行选 | 每个请求只采一行，按词表切成 1024 一段 |
| ④ 写回 | `_insert_resampled_kernel` | 各段选出的再比一次，把最后的 token 接在已接受的后面，个数加 1 | 每个请求一个任务 |

Table: 验证的四个 kernel

**说明**：

- **R0 得到 B、A 两个**。d2 是 C，被拒后在第 1 行重采：去掉 C，剩下的 0.5、0.2、0.1 除以它们的和 0.8，得到 0.625、0.25、0.125。
- **R1 没有 draft**，等于「全部接受」，直接在第 4 行采一个。所以普通请求和带 draft 的请求走同一套 kernel，不用分两批。
- **R2 全部接受**，在第 8 行采 bonus，一步得到 4 个。
- **结果是一个固定大小的矩阵 `sampled`**，每个请求 1 + K 格，再配一个 `num_sampled` 记有效的个数。长短不一的结果就这样放进固定的形状里。
- **temperature 为 0 时不抽随机数**：draft 和概率最大的 token 一样就接受；不一样，就在第 ② 步直接写下概率最大的那个，不用重采。

词表为什么要切段：Llama-3 的词表有 128256 个，一行 logits 就是 128256 个数。切成 8192 一段，是 16 段，每段先在 GPU 上各自求最大值和指数和，再合起来，一行就不用一个任务从头读到尾。

**logits 太大时分批验证**。处理采样参数时，logits 要先转成 FP32，一行是 128256 × 4 = 513 KB。1024 行就是 525 MB。vLLM 限制每批最多 1 GiB，超出就分几批，一个请求的几行不拆开。按 K = 3 算，一批能放 2093 行，也就是约 523 个请求。

### 3. draft 的概率按多少算

接受的概率是 $$\min(1, p/q)$$，$$p$$ 从 target 的 logits 来，$$q$$ 由 `draft_sample_method` 决定：

- **`greedy`（默认）**：draft 每次选概率最大的那个。这时可以看成 draft 对它有 100% 的把握，即 $$q = 1$$，接受的概率就是 $$p$$。target 给 0.9，就有 90% 的机会接受。重采时也简单，从 target 的分布里去掉被拒的那个，其余按比例放大。
- **`probabilistic`**：draft 按自己的分布随机采样，验证时用完整的比值 $$p/q$$。要多存一份 draft 的 logits，形状是请求数 × K × 词表。

两种都不改变输出的分布。

### 4. 三种验证方法，同一个例子

`rejection_sample_method` 决定第 ② 步怎样判断，默认是 `standard`。换一个第一个就被拒的例子，三个位置上 target 给 draft 的概率是 0.2、0.9、0.8，抽到的 u 是 0.6、0.3、0.5：

| 方法 | 怎样判断 | 这个例子 | 得到几个 |
|---|---|---|---:|
| `standard` | 逐个位置比，第一个不过就停 | 0.2 < 0.6，第 1 个就拒绝 | 1 |
| `block` | 每个位置算一个「接受到这里」的概率，取通过的最长一段 | 三个概率是 0.02、0.04、0.14，都没过 | 1 |
| `fly` | 被拒时先不停，看后面几个是否都能接受 | 第 1 个先挂起；0.9 > 0.3、0.8 > 0.5，都过，3 个全收，再采 bonus | 4 |

Table: 同一组 draft 在三种验证方法下的结果，K = 3

**说明**：

- **`block` 不改变输出的分布，平均接受得不会更少**。它把前面位置上多余的接受概率留给后面用。论文里的例子只有两个 token，target 是 1/3、2/3，draft 是 2/3、1/3，K = 2：平均接受的个数从 1.11 提高到 1.22（[Block Verification](https://arxiv.org/abs/2403.10444)）。
- **`block` 要配 `probabilistic` 才有用**。默认的 `greedy` 起草下 $$q = 1$$，比值不会超过 1，没有多余的概率可以留，平均接受个数和 `standard` 一样。
- **`fly` 会改变输出的分布**。它只在 target 自己也拿不准时才放过：取概率最大的 3 个算熵，归一化以后不低于 0.3 才算。还要求后面紧跟的 W 个 draft 都按原规则通过，W 默认是 min(6, K − 1)，这里是 2。对输出一致有要求时不要用。
- **`synthetic`** 按指定的接受率放行，只用来做性能测试。

## 八、什么时候划算，K 取多大

### 1. 加速比怎么算

$$\text{加速比} = \frac{\text{每步平均得到的 token 数}}{\text{开投机后一步的时间} \div \text{不开时一步的时间}}$$

- **分子由接受率决定**。文本越容易猜，接受越多。
- **分母由请求数决定**。每个请求从算 1 个位置变成 1 + K 个，请求一多，算力就不再闲着。

### 2. 请求越多越不划算

代入例子，K = 3，每步平均得到 2.5 个 token，起草每步 2 ms：

![同时跑的请求越多，投机解码越不划算](/img/in-post/gpu-execution-speculative-decoding-spec-payoff.svg)

**说明**：

- **32 个请求以内约快一倍**：一步多出起草的 2 ms，再加不到 1 ms 的通信，得到的 token 是 2.5 倍。
- **64 个请求，还划算，但只快到 1.6 倍**：一步要算 64 × 4 = 256 个 token，计算 256 × 35 µs = 9.0 ms，超过了读显存的 7.1 ms，验证不再免费。加上通信 2.6 ms、固定开销 3 ms、起草 2 ms，一步约 16.5 ms；不开时是 10.7 ms，加速比 = 2.5 ÷（16.5 ÷ 10.7）= 1.6。
- **256 个请求，反而更慢**：一步要算 1024 个 token，计算 35.8 ms、通信 10.2 ms，一步从 18.2 ms 变成 51.1 ms，是原来的 2.8 倍，只换来 2.5 倍的 token。

分界点在计算时间等于读显存的地方。K = 3 时约 47 个请求就到了：一步 47 × 4 = 188 个 token，计算 188 × 35 µs = 6.6 ms，读显存（17.6 + 47 × 0.096）÷ 3.35 也是 6.6 ms。所以投机解码适合请求不多、在意单个请求延迟的服务。

### 3. 接受率的影响

还是例子里的 1 个请求、300 个 token。步数 = 300 ÷ 每步平均得到的 token 数，总时间 = 步数 × 一步的时间：

| 方法 | 每步平均得到 | 步数 | 一步 | 总时间 | 相对 |
|---|---:|---:|---:|---:|---:|
| 不开 | 1 | 300 | 8.3 ms | 2490 ms | 1.0× |
| EAGLE-3，K = 3，好猜的文本 | 2.5 | 120 | 10.3 ms | 1240 ms | 2.0× |
| EAGLE-3，K = 3，难猜的文本 | 1.6 | 188 | 10.3 ms | 1940 ms | 1.3× |
| n-gram，K = 3，大段抄原文 | 3.5 | 86 | 8.3 ms | 710 ms | 3.5× |
| n-gram，K = 3，几乎不重复 | 1.2 | 250 | 8.3 ms | 2080 ms | 1.2× |

Table: 不同接受率下的 decode 总时间（估算，1 个请求）

vLLM 会定期打印一行投机解码的指标，其中 `Per-position acceptance rate` 是从第 1 个一直接受到这个位置的比例。例如 0.81、0.61、0.41，说明猜 100 次，第 3 个位置只用上 41 次，再加第 4 个多半不值得。

### 4. 什么时候不该开

- 并发高、只看总吞吐；
- 输出很短，时间主要在 prefill，投机解码帮不上；
- 文本难猜，或者 temperature 很高。

### 5. K 取多大

每多猜一个位置，target 就要多算一个，而它被用上的机会更小，因为前面的都要先接受。设每个位置的接受率都是 0.8，还是 1 个请求、串行起草每个 0.67 ms：

| K | 平均得到几个 token | 一步 | 平均每个 token |
|---:|---:|---:|---:|
| 0 | 1 | 8.3 ms | 8.3 ms |
| 1 | 1.80 | 9.0 ms | 5.0 ms |
| 3 | 2.95 | 10.3 ms | 3.5 ms |
| 5 | 3.69 | 11.7 ms | 3.2 ms |
| 7 | 4.16 | 13.0 ms | 3.1 ms |
| 10 | 4.57 | 15.1 ms | 3.3 ms |

Table: K 从小到大时的收益（估算，1 个请求，每个位置的接受率 0.8）

平均个数 = 1 + 0.8 + 0.8² + … + 0.8ᴷ。K 从 0 到 3 提高最快，5 到 7 基本到顶，再大反而变慢。DFlash 和 DSpark 起草只跑一次，起草时间不随 K 增长，最合适的 K 会更大。请求一多，target 多算的位置也要花时间，最合适的 K 又会变小，所以要按负载调。

### 6. Dynamic K：按请求数换 K

负载是变的：白天请求多，晚上请求少。固定的 K 总有一头不合适，vLLM 有两种办法。第一种按请求数换 K：

`num_speculative_tokens_per_batch_size` 是一张表，每一项是「请求数从几到几，用多大的 K」：

```json
[[1, 64, 3], [65, 128, 1], [129, 512, 0]]
```

64 个请求以内猜 3 个，再多只猜 1 个，超过 128 个就不猜。同一步里所有请求用同一个 K。

### 7. Adaptive Verification：把验证的机会给最可能猜对的

draft 照样猜 K 个，但不全拿去验证。target 每多验证一个位置，都要花计算，那就先验证最可能被接受的。

一个位置要被接受，前面的必须全部被接受，所以看的是连乘出来的**存活概率**。例如 R1 第 3 个位置是 0.9 × 0.9 × 0.8 = 0.65。两个请求各猜 3 个，这一步只验证 4 个：

| | 第 1 个 | 第 2 个 | 第 3 个 |
|---|---|---|---|
| R1 前面都接受时，这个位置的接受率 | 0.9 | 0.9 | 0.8 |
| R1 的存活概率 | **0.9** | **0.81** | **0.65** |
| R2 前面都接受时，这个位置的接受率 | 0.6 | 0.5 | 0.4 |
| R2 的存活概率 | **0.6** | 0.3 | 0.12 |

Table: 按存活概率挑 4 个位置去验证，加粗的是选中的

R1 三个全选，R2 只选第一个，平均多得到 0.9 + 0.81 + 0.65 + 0.6 = 2.96 个 token。平均分，每个请求验证 2 个，是 0.9 + 0.81 + 0.6 + 0.3 = 2.61 个。

- **接受率从哪来**：DSpark 自带一个输出置信度的头；其他方法用 draft 模型给这个 token 的概率来估计，再按最近实际接受了几个随时校准。
- **一步验证几个**：vLLM 启动时实测不同大小的批次各要多久，运行时挑「每毫秒得到的 token 最多」的那个数。
- **怎么开**：`enable_adaptive_verification`，默认关。它要求能用整图，不支持 LoRA 和 PP。

## 九、多卡与 PD 分离下的约束

- **TP**：draft 的 TP 只能是 1，或者和 target 相同（`draft_tensor_parallel_size`）。
- **PP**：draft 整个放在最后一级，因为 logits 只在那里产生。
- **DP**：MoE 模型开了 DP，Dynamic K 会被关掉。各个 DP 副本要一起做专家之间的通信，K 不同，形状就对不上。
- **PD 分离**：D 实例等远端 KV 传过来的那一步不跑 forward，也就不留 lookahead 的格子，否则两边的 block 数对不上。
- **Prefix Cache**：EAGLE 和 MTP 的 draft KV 除了当前 token，还依赖后面一个 token，所以算 block 的 hash 时会多包含 1 个 token。命中的长度基本不受影响。

多卡怎样切模型见[《Multi-GPU》](/multi-gpu-scaling-strategies.html)，PD 分离见[《PD 分离》](/prefill-decode-disaggregation.html)。

## 十、两篇的总结：总延迟 = 单步耗时 × 步数

### 1. 同一个请求逐项算一遍

输出 300 个 token，分别看单独跑和 64 个请求一起跑。CPU 排一步 3 ms、气泡 1 ms，是上篇的假设；投机解码取 K = 3，平均每步得到 2.5 个，起草 2 ms：

| | 1 个请求：一步 | 步数 | decode 总时间 | 64 个请求：一步 | 步数 | decode 总时间 |
|---|---:|---:|---:|---:|---:|---:|
| 都不做 | 12.3 ms | 300 | 3.7 s | 14.7 ms | 300 | 4.4 s |
| 异步调度 | 9.3 ms | 300 | 2.8 s | 11.7 ms | 300 | 3.5 s |
| 再加 CUDA Graph | 8.3 ms | 300 | 2.5 s | 10.7 ms | 300 | 3.2 s |
| 再加 FP8 权重、激活和 KV | 5.7 ms | 300 | 1.7 s | 7.2 ms | 300 | 2.2 s |
| **再加投机解码** | 7.7 ms | **120** | **0.9 s** | 12.0 ms | **120** | **1.4 s** |

Table: 上、下两篇的手段逐项加上去，一个请求的 decode 时间（估算）

**说明**：

- **前四行只动「一步」，最后一行只动「步数」**，代价是一步变长：起草 2 ms，再加多出来的计算和通信。
- **1 个请求快了约 4 倍，64 个请求约 3 倍**。差距来自最后一行：请求多时，验证多出的位置不再免费。
- **最后一项没有前几项稳**。前几项和文本无关；投机解码靠接受率，难猜的文本收益会明显变小。

### 2. 本篇的要点

- **投机解码用闲着的算力换更少的步数**。draft 先猜 K 个，target 一次验证，第一个被拒的位置之后全部作废。拒绝采样保证输出的分布不变。
- **候选有三类来源**：串行起草（EAGLE-3、MTP、独立小模型），一次起草（DFlash、DSpark），不跑模型（n-gram、suffix）。
- **一步里先验证上一步猜的，再为下一步猜**。draft 留在显存，Scheduler 用 `-1` 占位，所以能和异步调度一起用；每个请求凑齐 1 + K 行，能继续用整图。
- **draft 占 token 预算**。64 个请求、K = 3 时，prompt 每步少读 192 个。预算不够，老请求截断 draft，新请求等下一步。
- **KV 提前多留 K 格左右**，给 draft 模型马上写。猜错时只减计数，旧 KV 留着，下一步盖掉。
- **`RejectionSampler` 用四个 kernel 处理整批**：统计、核对、重采、写回。没有 draft 的请求走同一条路。
- **请求少时划算，请求多时变慢**。K = 3 时约 47 个请求是分界，256 个请求反而更慢。Dynamic K 和 Adaptive Verification 按负载调整猜多少、验证多少。

## 十一、自测

1. K = 4、方法是 EAGLE-3，Scheduler 对一个 decode 请求有哪三处不同？4 个 draft 接受了 1 个，KV 怎么处理？

   <details markdown="1"><summary>答案</summary>

   预算按 1 + 4 = 5 个 token 扣；分 block 时多留 4 格 lookahead 给 draft 模型；一步结束后按拒绝数回退。接受 1 个、拒绝 3 个，`num_computed_tokens` 减 3，那 3 格的旧 KV 留着，下一步直接盖掉。

   </details>

2. target 给 A、B、C 的概率是 0.5、0.3、0.2，draft 给的是 0.2、0.3、0.5。draft 猜了 C，接受的概率是多少？被拒以后会重采出什么？

   <details markdown="1"><summary>答案</summary>

   0.2 ÷ 0.5 = 0.4。重采的分布是 max(0, p − q)：A 是 0.3，B 和 C 都是 0，所以一定重采出 A。验算 A 的总概率：猜到 A 并接受 0.2，加上猜到 C 被拒再重采 0.5 × 0.6 = 0.3，正好 0.5。

   </details>

3. 预算 2048，100 个请求在生成，K = 5。这一步还能读多少 prompt？最后一个正在生成的请求只剩 3 个预算时怎样排？

   <details markdown="1"><summary>答案</summary>

   生成占 100 × 6 = 600 个，还能读 1448 个。只剩 3 个时，这个请求照样排：1 个确定的 token 加前 2 个 draft，后 3 个 draft 丢掉。

   </details>

4. block 有 16 格，请求已经算了 26 个，K = 3。用 EAGLE-3 和用默认布局的 DFlash，这一步结束前各要有几个 block？

   <details markdown="1"><summary>答案</summary>

   EAGLE-3：26 + 4 + 3 = 33 格，⌈33 ÷ 16⌉ = 3 个。DFlash 多留 4 格：34 格，也是 3 个。不算 lookahead 只要 30 格、2 个 block，所以两种都因为 lookahead 多拿了 1 个。

   </details>

5. 一批有 4 个请求：两个带 3 个 draft，一个带 1 个 draft，一个刚读完 prompt。logits 一共几行？按这个顺序，`cu_num_logits` 是什么？

   <details markdown="1"><summary>答案</summary>

   4 + 4 + 2 + 1 = 11 行，`cu_num_logits` = `[0, 4, 8, 10, 11]`。

   </details>

6. 默认配置下，把 `rejection_sample_method` 从 `standard` 改成 `block`，平均接受的个数会变多吗？改成 `fly` 呢？

   <details markdown="1"><summary>答案</summary>

   `block` 不会。默认的 `greedy` 起草下 q = 1，没有多余的接受概率可以留给后面，要把 `draft_sample_method` 改成 `probabilistic` 才有用。`fly` 会变多，但输出的分布也会变。

   </details>

7. Qwen3-Next 的线性注意力层，开投机解码、K = 3 时，为什么每个请求要留 4 份状态？普通 attention 为什么不用？

   <details markdown="1"><summary>答案</summary>

   状态是累加出来的，猜错的 token 加进去就减不掉，所以每验证一个位置（1 + 3 = 4 个）存一份，下一步从最后一个被接受的位置接着算。普通 attention 的 KV 一个 token 一格，把计数减回去、下次覆盖就行。

   </details>

8. K = 3、每步平均得到 2.5 个 token。8 个请求时约快一倍，256 个请求时反而变慢，为什么？有什么办法？

   <details markdown="1"><summary>答案</summary>

   8 个请求一步 32 个 token，计算 1.1 ms，藏在 5.5 ms 的读显存里，验证几乎免费，一步从 8.6 ms 变成 10.8 ms。256 个请求一步 1024 个 token，计算约 36 ms，通信约 10 ms，一步从 18.2 ms 变成 51.1 ms，是原来的 2.8 倍，超过 2.5 倍的收获。可以用 Dynamic K 在请求多时减小 K 或关掉，也可以用 Adaptive Verification 只验证最可能猜对的位置。

   </details>

[^q0]: 先用便宜的办法猜 K 个 token，再让 target 一次 forward 检查全部位置，拒绝采样保证输出的分布和逐个生成一样（[第二章](#二猜-k-个一次验证)）。Scheduler 给每个请求排 1 + K 个 token，都从预算里扣（[第五章](#五schedulerdraft-也占-token-预算)）；KV 多留 K 格左右给 draft 模型写，猜错时把计数减回去（[第六章](#六kv-cachelookahead-与回退)）；采样换成 `RejectionSampler`，每个请求取 1 + K 行 logits，决定收下几个（[第七章](#七rejectionsampler一批请求怎样一起验证)）。
[^q1]: 因为 draft 多猜的部分按概率退掉，少猜的部分在重采时补回来。draft 猜到 x 的概率是 q(x)，以 min(1, p(x)/q(x)) 接受，得到 min(p, q)；被拒时从 max(0, p − q) 里重采，正好补上差额，两部分相加等于 p(x)。temperature 为 0 时，逐个 token 都相同。详见[第二章第 3 节](#3-拒绝采样保证输出的分布不变)。
[^q2]: 猜错时只把 `num_computed_tokens` 减回去，旧 KV 不清理，下一步从退回的位置写，直接盖掉；attention 只读计数以内的位置，所以读不到旧的。提前多留几格，是因为 draft 模型在本步 forward 之后马上就要写自己的 KV，来不及等下一次调度分配 block。EAGLE-3、MTP、DSpark 留 K 格，DFlash 默认留 K + 1 格，n-gram 和 suffix 不跑模型，不用留。详见[第六章](#六kv-cachelookahead-与回退)。
[^q3]: 把所有请求的 logits 行接在一个矩阵里，用前缀和 `cu_num_logits` 记每个请求从第几行到第几行。核对、写回按请求并行，统计和重采再按词表分段并行。没有 draft 的请求只有一行，等于全部接受，直接在那一行采样。结果写进每个请求 1 + K 格的 `sampled`，另用 `num_sampled` 记有效的个数。详见[第七章](#七rejectionsampler一批请求怎样一起验证)。
