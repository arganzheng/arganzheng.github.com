---
layout: post
series: operator-engineering
title: "算子工程（07）：数值契约与训推一致"
subtitle: "Numerical Contracts and Train-Inference Consistency: Reduction Order, Batch Invariance and Levels of Agreement"
tags: [Operator, Kernel, vLLM, PyTorch, Numerics, RL, AI-Infra]
catalog: true
date: 2026-09-08
---

> **更新 @2026-12-29**：本文的 vLLM 源码引用基于 v0.35.0，torchtitan 是 v0.5.0，Megatron Core 是 0.21.0。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)把「什么样的输出算对」写进了契约：一段参考实现，加一张按数据类型分档的容忍度表，新实现的输出和参考实现差在容忍度内就算对。这个标准管的是**一个算子、一组输入**。到了整个模型、整条服务链路上，「对不对」会以另外几种样子出现：

- 同一个 prompt，用[贪心解码](# "tip: greedy decoding：每一步都取概率最大的那个 token，不做随机采样。同一个模型、同一个输入，理论上每次输出都一样。")单独发给 vLLM，和混在 64 个请求里一起发，输出从某个 token 开始不一样了；
- [RL](# "tip: Reinforcement Learning，强化学习。这里指 LLM 的 RL 后训练：推理引擎生成回答（rollout），训练器按奖励更新权重。")后训练里，推理引擎生成回答时记下的 [logprob](# "tip: log probability：模型给某个 token 的概率取对数。RL 用它算新旧策略的概率比。")，和训练器用同一份权重重算出来的不一样；
- 换上 [FP8](# "tip: 8 位浮点格式：每个参数 1 字节，显存占用约为 bf16 的一半，精度略有损失。") 权重的模型，逐 token 的输出和 bf16 版本对不上，评测分数也跟着变。

vLLM v0.35.0 自己的测试把第一种现象写成了断言：`tests/v1/determinism/test_batch_invariance.py` 里的 `test_logprobs_without_batch_invariance_should_fail` 关掉批不变模式，同一组 prompt 单独跑一遍、成批跑一遍，**要求**两边的 logprob 出现差异，没有差异反而算测试失败。本文的核心问题是：

> **同一个请求单独跑和混在 64 个请求里跑，输出 token 不同，是不是 bug？[^q0] 推理引擎和训练器用同一份权重算出的 logprob 对不上，怎样判断差在哪、要不要修？[^q1]**

## 一、总览

本文按**不一致从哪里来**来组织。第二章先用一行 8 个数把根源讲清：浮点加法不满足结合律，规约的顺序一变，和就变。第三到第五章是三种不一致，顺序变化的原因各不相同：同一个实现随 batch 组成换顺序，两个实现各用各的顺序，精度格式改变每一步的舍入。第六章看 vLLM 的批不变模式怎样消除第一种；第七章把四级一致性和各自的代价放在一起，回答谁来定标准、谁签字。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从规约顺序到三种不一致，再到批不变模式与一致性的分级
flowchart TB
    C2["<b>规约顺序（第二章）</b><br/>• 浮点加法不满足结合律<br/>• 分段、线程数、切分 KV、all-reduce 决定顺序"]
    subgraph GK["三种不一致（第三到五章）"]
        direction TB
        C3["<b>同一实现、不同 batch（第三章）</b><br/>• rms_norm 线程数、attention 切分、split-K<br/>• 判别：单独跑与成批跑，再看差有没有超出容忍度"]
        C4["<b>不同实现之间（第四章）</b><br/>• provider 之间、编译与不编译<br/>• 训练器与推理引擎的 logprob<br/>• 要逐位相同，就逐算子用同一个 kernel"]
        C5["<b>精度格式与量化（第五章）</b><br/>• 容忍度按数据类型分档，允许差一两格<br/>• 默认值不合适时，怎样实测、怎样放宽<br/>• 量化误差有方向，平均下来不为 0"]
    end
    subgraph GF["消除与分级（第六、七章）"]
        direction TB
        C6["<b>vLLM 的批不变模式（第六章）</b><br/>• ATen 层替换、关掉 split-K<br/>• 固定顺序的 kernel、attention 要求、代价"]
        C7["<b>一致性的分级（第七章）</b><br/>• 四级一致性与代价<br/>• 判别顺序、谁定标准、谁签字"]
        C6 -- "每一级要付的代价" --> C7
    end
    C2 -- "顺序随 batch 变" --> C3
    C2 -- "顺序随实现变" --> C4
    C2 -- "舍入随格式变" --> C5
    C3 -- "怎样把顺序固定住" --> C6
    C4 -- "逐位对齐的前提" --> C6
    C5 -- "只能约定容忍度或分布" ---> C7
    classDef root fill:#fff3e0,stroke:#b45309
    classDef kind fill:#e3f2fd,stroke:#1565c0
    classDef fix fill:#e8f5e9,stroke:#2e7d32
    class C2 root
    class C3,C4,C5 kind
    class C6,C7 fix
```

**说明**：

- **根源：规约顺序**：浮点加法不满足结合律，规约顺序一变和就变；后面每一章都回到这一行 8 个数（[第二章](#二规约顺序同一行数的三种和)）。
- **不一致 ① 同一实现、不同 batch**：同一个 kernel 随 batch 组成换分段、线程数、切分方式；判别方法是单独跑与成批跑比较（[第三章](#三同一实现不同-batch-组成)）。
- **不一致 ② 不同实现之间**：provider 之间、编译与不编译、训练器与推理引擎的 logprob，各按各的顺序算（[第四章](#四不同实现之间)）。
- **不一致 ③ 精度格式与量化**：格式改变每一步的舍入，容忍度按数据类型分档；给一个新 kernel 定容忍度的步骤也在这一章；量化误差有方向（[第五章](#五精度格式与量化)）。
- **消除：vLLM 的批不变模式**：把顺序固定住，消除第一种不一致，也是第四章「训练器与推理引擎逐位对齐」的前提（[第六章](#六vllm-的批不变模式)）。
- **分级：一致性的四级**：四级一致性、各自的代价和签字人放在一起（[第七章](#七一致性的分级)）。

三种不一致的区别：

| 不一致 | 变的是什么 | 典型现象 | 能不能消除 |
|---|---|---|---|
| 同一实现、不同 batch 组成 | 同一个 kernel 按形状选了不同的分段、线程数、切分方式 | 单独跑和成批跑的输出不同 | 能：固定规约顺序（批不变模式），付性能 |
| 不同实现之间 | 两个 kernel 本来就按不同顺序算 | 换 provider、开关编译、训练器与推理引擎的 logprob 不同 | 只有让两边逐算子用同一个 kernel 才能逐位相同 |
| 精度格式与量化 | 每一步的舍入粒度，甚至输入本身 | FP8 与 bf16 的输出、评测分数不同 | 不能，只能约定容忍度或分布级的指标 |

Table: 三种不一致对比

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 规约顺序 | 浮点加法不满足结合律<br/>规约顺序由谁决定<br/>末位差怎样变成不同的 token<br/>练习 |
| 三 | 同一实现、不同 batch 组成 | rms_norm 按 token 数选线程数<br/>attention 按 batch 组成切分 KV<br/>split-K 与 all-reduce<br/>判别：批不变与确定性 |
| 四 | 不同实现之间 | 同一引擎里的 provider 与编译路径<br/>训练器与推理引擎<br/>逐位对齐要对齐哪些算子<br/>判别 |
| 五 | 精度格式与量化 | 容忍度：默认值约几格、怎样给新 kernel 定、怎样放宽<br/>量化误差有方向<br/>判别 |
| 六 | vLLM 的批不变模式 | 打开之后做了什么<br/>ATen 层替换的算子<br/>Hopper 上怎样关掉 split-K<br/>固定顺序的 Triton kernel<br/>固定顺序的 all-reduce<br/>对 attention backend 的要求<br/>代价<br/>练习 |
| 七 | 一致性的分级 | 四级一致性与代价<br/>判别顺序<br/>谁定标准、谁签字 |
| 八 | 本文小结 |  |
| 九 | 自测 | 9 道题 |
| 十 | 附录 | 给 `log_softmax` 定容忍度的脚本 |

Table: 本文的章节安排

## 二、规约顺序：同一行数的三种和

[规约](# "tip: reduction：把一组数合成一个数的运算，比如求和、求最大值。矩阵乘里每个输出元素都是一次长度为 K 的求和。")是 LLM 推理里最常见的计算：矩阵乘的每个输出元素是一次长度为 K 的求和，RMSNorm 要求一行的平方和，softmax 要求一行的指数和，张量并行的 all-reduce 要把几张卡上的部分和加起来。这一章用一行数说明，同一次求和换个顺序，结果为什么会变。

### 1. 浮点加法不满足结合律

把浮点数想成一把刻度不均匀的尺子：每个格式能表示的数是有限的一排刻度，算出来的结果不在刻度上，就要挪到最近的一格，这就是**舍入**。

刻度怎么排，由浮点数的三段决定：值 = $$(-1)^{\text{符号}} \times 2^{\text{指数} - \text{偏置}} \times 1.\text{尾数}_2$$。

- **指数**决定落在哪个区间：$$[1, 2)$$、$$[256, 512)$$……；
- **尾数**决定这个区间里有多少格：尾数有 m 位，就等分成 $$2^m$$ 格。区间越往后越宽，格子数不变，所以**数越大，一格越宽**。

LLM 里常用的四种格式：

![四种浮点格式的位布局与 bf16 在 256 附近的舍入](/img/in-post/numerical-contracts-and-train-inference-consistency-float-formats.svg)

**说明**：

- [bf16](# "tip: bfloat16：Google 为深度学习定的 16 位格式，指数位和 fp32 一样多，所以范围相同，尾数只有 7 位。LLM 训练和推理的默认数据类型。") 的尾数只有 7 位，$$[256, 512)$$ 被分成 128 格，每格宽 2：256、258、260……只能表示偶数。fp32 的尾数 23 位，同一个区间里格宽 $$256 \times 2^{-23} \approx 3 \times 10^{-5}$$；
- 1 与它后面那个可表示数的差叫**机器精度**（machine epsilon），右栏就是四种格式的值。舍入到最近时，一次舍入的相对误差不超过机器精度的一半：bf16 是 $$2^{-8} \approx 3.9 \times 10^{-3}$$，fp32 是 $$2^{-24} \approx 6 \times 10^{-8}$$。第五章定容差时用的就是这几个数；
- 结果正好落在两格正中间时，取尾数最低位为 0 的那个（舍入到偶数），这样平局时不会总朝一个方向偏：257 舍成 256，263 舍成 264。

取一行 8 个数：`x0 = 256`，`x1` 到 `x7` 都是 1，精确和是 263。为了能手算，累加用 bf16，每做一次加法都舍入回 bf16：

| 运算 | 精确结果 | 舍入回 bf16 | 原因 |
|---|---:|---:|---|
| 256 + 1 | 257 | 256 | 257 在 256 和 258 正中间，取尾数为偶的 256 |
| 256 + 2 | 258 | 258 | 258 可以表示 |
| 258 + 4 | 262 | 262 | 262 可以表示 |
| 精确和 | 263 | 264 | 263 在 262 和 264 正中间，取 264 |

Table: bf16 在 256 到 512 之间的几次加法

把这一行交给一个矩阵乘 kernel，它可以一口气从左加到右，也可以把 K 方向切成几段、每段交给一个线程块（[CTA](# "tip: Cooperative Thread Array，即 CUDA 的 thread block：一组共享 shared memory、一起被调度到一个 SM 上的线程。"))各自累加，最后再把几段的部分和加起来。后一种做法叫 **split-K**：输出矩阵的块数太少、填不满 GPU 的 [SM](# "tip: Streaming Multiprocessor，GPU 上的计算单元。H100 SXM 有 132 个。")时，沿 K 方向再切一刀，多开几个 CTA。

![同一行 8 个数在三种分段下的求和顺序与结果（bf16 累加，示意）](/img/in-post/numerical-contracts-and-train-inference-consistency-reduction-orders.svg)

**说明**：

- 分 4 段：每段两个数，段内和是 256、2、2、2，第一段的 256 + 1 被舍入回 256，后三段没有损失；合并时 256 + 2 = 258、258 + 2 = 260、260 + 2 = 262，结果 **262**；
- 分 2 段：第一段 256 + 1 + 1 + 1，每一步都舍入回 256，段内和 256；第二段 4；合并得 **260**；
- 不分段：从左到右累加，7 次 256 + 1 都舍入回 256，结果 **256**；
- 三个结果都不是 bf16 能表示的最近值 264。**同一行数，换一种分段就是另一个和**，三个都不比另外两个「更对」。

真实的 kernel 用 fp32 累加，有效位 24 位，同样的现象出现在最低的几位，而不是像这里差出 7。图上「batch 1 用 4 段、batch 64 不分段」是为了把三种情形排开而做的假设：cuBLAS 选不选 split-K、切几段，由它自己的启发式按形状决定，源码不公开。

### 2. 规约顺序由谁决定

一个 kernel 的规约顺序由它怎样把求和拆给线程决定。拆法常常取决于输入的形状，而形状里有 batch 的大小：

| 规约发生在哪 | 拆法由什么决定 | 随 batch 组成变吗 |
|---|---|---|
| 矩阵乘的 K 方向 | 分几段（split-K），每段多长 | 变：M 小时输出块少，更可能切 K |
| 一行的 RMSNorm 平方和 | block 里有多少线程，每个线程负责哪几个元素 | 变：vLLM 的 `rms_norm` kernel 按 token 数选线程数（第三章） |
| attention 对 KV 的求和 | KV 是否切成几段并行，再合并 | 变：decode 的请求少时更可能切（第三章） |
| 张量并行的 all-reduce | 用哪个通信实现、几条通道、环还是树 | 变：按消息大小选实现，消息大小 = token 数 × hidden × 字节数 |
| 同一行内部的向量化读取 | 每个线程一次读几个元素 | 一般不变：由 hidden 和对齐决定 |

Table: LLM 推理里的规约与决定其顺序的因素

前四行有一个共同点：**拆法是按整个 batch 的形状选的，而不是按某一行选的**。拿 Llama 3 8B（hidden 4096，bf16）的同一个 token 代进去，它这一步和 3 个请求一起 decode，下一步被调度器塞进一个 300 个 token 的 prefill 里：

| 规约 | 和 3 个请求一起（4 个 token） | 混在 300 个 token 里 | 出处 |
|---|---|---|---|
| `rms_norm` 一行 4096 个平方的和 | 512 个线程，每个线程 8 个 | 256 个线程，每个线程 16 个 | 本文第三章第 1 节 |
| 张量并行 4 的 all-reduce（H100） | 消息 4 × 4096 × 2 B = 32 KiB，FlashInfer 的 all-reduce | 2.3 MiB，超过 2 MiB，换成 vLLM 自己的 custom all-reduce | 本文第三章第 3 节 |
| QKV 投影 GEMM（N = 6144，K = 4096） | M = 4，128 × 128 的输出块只有 48 个，少于 H100 的 132 个 SM，cuBLAS 可能切 K | M = 300，3 × 48 = 144 个输出块，多半不切 | cuBLAS 启发式不公开 |

Table: 同一个 token 在两种 batch 里遇到的规约拆法（Llama 3 8B，vLLM v0.35.0 默认配置）

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：规约的拆法由整个 batch 的形状决定，这一行的数据不参与选择（Llama 3 8B，H100，张量并行 4）
flowchart LR
    B["<b>本步 batch 的形状</b><br/>• num_tokens：本步 token 总数<br/>• num_seqs：请求数<br/>• 有没有 prefill"]
    K1["<b>rms_norm 的线程数</b><br/>• num_tokens &lt; 256：512 个线程<br/>• 否则：256 个线程"]
    K2["<b>QKV 投影 GEMM 切不切 K</b><br/>• M = num_tokens<br/>• 输出块少于 132 个 SM 时可能切"]
    K3["<b>Triton attention 切不切 KV</b><br/>• 最长的 query 不超过 8 个 token，且 Q 块总数不超过 16：切 16 段<br/>• 否则不切<br/>• 全是 decode 时，Q 块总数就是请求数"]
    K4["<b>all-reduce 用哪个实现</b><br/>• 消息 = num_tokens × 8 KiB<br/>• 四卡时不超过 2 MiB：FlashInfer<br/>• 不到 8 MiB：custom all-reduce<br/>• 再大：对称内存、NCCL"]
    R["<b>某个 token 的一行</b><br/>• 4096 个 bf16 数<br/>• 两种 batch 里一个字节不变"]
    O["<b>这一行的规约顺序</b><br/>• 部分和怎样分组<br/>• 按什么顺序合并"]
    B --> K1 & K2 & K3 & K4
    K1 & K2 & K3 & K4 --> O
    R -- "只提供被加的数" --> O
    classDef shape fill:#fff3e0,stroke:#b45309
    classDef row fill:#e8f5e9,stroke:#2e7d32
    class B shape
    class R row
```

**说明**：

- 左边的三个量都是整个 batch 的属性，四个选择全部只看它们；绿色的这一行只作为被加的数进来，**不参与任何一个选择**；
- 代入上表的两种 batch：4 个 token 的 decode 落在每个框的第一个分支（512 个线程、可能切 K、Triton attention 切 16 段、FlashInfer 的 all-reduce），300 个 token 的 prefill 落在 256 个线程、2D kernel、custom all-reduce，四个框全换了分支；
- 四个框里只要有一个换了分支，这一行的规约顺序就变了。H100 默认的 FlashAttention 后端同样按形状选 `num_splits`（第三章第 2 节），图里以 Triton 后端为例，因为它的条件写在 vLLM 源码里。

这一行数据本身一个字节都没变，变的是同批的其他请求。同一个请求的同一行，在 batch 1 里和在 batch 64 里走的是不同的拆法。PyTorch v2.14.0 的文档 `docs/source/notes/numerical_accuracy.md` 写得很直接：对一个 3 维张量做批量矩阵乘，`(A@B)[0]` 不保证和 `A[0]@B[0]` 逐位相同；`A.sum(-1)[0]` 也不保证和 `A[:,0].sum()` 逐位相同。

### 3. 末位差怎样变成不同的 token

末位差本身无害，问题出在它后面接着的两种运算：贪心解码的 argmax 和 RL 的重要性比。

#### 3.1 贪心解码：两个候选足够接近时，argmax 翻转

假设上面那行数是 LM head 里 token A 那一列和隐状态的乘积，token A 的 logit 就是这行的和；token B 的 logit 是 258，在三种分段下都不变：

| 情形 | token A 的 logit | token B 的 logit | 贪心选中 |
|---|---:|---:|---|
| 假设 batch 1：split-K = 4 | 262 | 258 | A |
| 假设 batch 8：split-K = 2 | 260 | 258 | A |
| 假设 batch 64：split-K = 1 | 256 | 258 | B |

Table: 三种分段下两个候选 token 的 logit

两个候选的 logit 只要足够接近，舍入的差别就能让 argmax 翻转。这一步选了不同的 token，后面每一步的输入都不同，输出从这里开始分叉。真实模型里两个候选的 logit 接近到只差 fp32 末几位的情形不常见，但生成的 token 足够多时总会碰上。

#### 3.2 RL 的重要性比：任何差都进梯度

RL 后训练里，同一个 token 的 logprob 算两遍：推理引擎按旧策略 $$\pi_{rollout}$$ 生成回答时算一遍，训练器用要更新的策略 $$\pi_{train}$$ 再算一遍。

[PPO](# "tip: Proximal Policy Optimization：一种策略梯度算法，用新旧策略的概率比给每个 token 的梯度加权，并把比值截断在 [1 − ε, 1 + ε] 里，防止一步更新太大。") 一类算法逐 token 算**重要性比** $$\rho = \exp(\log \pi_{train} - \log \pi_{rollout})$$，用它给这个 token 的梯度加权，并把它截断在 $$[1 - \varepsilon, 1 + \varepsilon]$$ 里（常取 ε = 0.2）。

权重刚从训练器同步过来时，两边是同一份权重，ρ 本应恰好是 1，**偏离 1 的部分全是数值差**。差有多大，[《RL 后训练基础设施（08）：异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)估计过量级：dense 模型上逐 token 差 1e-4 到 1e-3，MoE 上路由翻转可以让单个 token 差到 1 以上。代进去算：

| 逐 token 的 logprob 差 Δ | 逐 token 的 ρ = exp(Δ) | 一条 2000 token 序列的比连乘（序列级的重要性权重） |
|---|---:|---|
| 1e-3，正负随机 | 1.001，远在截断区间内 | 和约为 $$\sqrt{2000} \times 10^{-3} \approx 0.045$$，exp 后约 1.046 |
| 1e-3，都朝一个方向 | 1.001 | exp(2000 × 1e-3) = exp(2) ≈ 7.39 |
| 1（MoE 路由翻转一类） | 2.72：优势为正时被截断，这个 token 梯度为 0；优势为负时按 2.72 倍加权 | 一个 token 就把整条序列的权重放大 2.72 倍 |

Table: logprob 差在重要性比上的放大（ε = 0.2，序列长 2000）

末位差在这里没有 argmax 来吸收，直接进了梯度：逐 token 看是 0.1%，按序列连乘、或者碰上路由翻转，就成了倍数级的偏差。

#### 3.3 两条去向对比

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：末位差的两条去向：贪心解码里过了门槛才翻转，RL 里直接进梯度
flowchart TB
    D["<b>末位差</b><br/>• 同一行换一种分段：262、260、256<br/>• 真实 kernel 里在 fp32 的最低几位"]
    Q{"两个候选的 logit<br/>比末位差还接近吗"}
    G1["<b>argmax 不变</b><br/>• 差被吸收，输出相同"]
    G2["<b>argmax 翻转</b><br/>• token A 的 logit 256 &lt; token B 的 258<br/>• 选中 B，后面每一步的输入都变了"]
    P["<b>重要性比 ρ = exp(Δ)</b><br/>• Δ = log π_train − log π_rollout<br/>• 没有门槛，任何 Δ 都改变 ρ"]
    P1["<b>梯度按 ρ 加权或被截断</b><br/>• Δ = 1e-3：ρ = 1.001<br/>• 2000 个 token 同向：序列权重 exp(2) ≈ 7.39<br/>• Δ = 1：ρ = 2.72，超出 [0.8, 1.2]"]
    D -- "贪心解码" --> Q
    Q -- "否" --> G1
    Q -- "是" --> G2
    D -- "RL 后训练" --> P
    P --> P1
    classDef bad fill:#ffebee,stroke:#c62828
    class G2,P1 bad
```

**说明**：

- **贪心解码有门槛**：只有两个候选的 logit 差得比末位差还小时才会翻转，大多数步骤的差被 argmax 吸收；一旦翻转，后续输入全变，差别从一个 token 扩散成整段输出；
- **RL 没有门槛**：ρ 是 Δ 的连续函数，每个 token 的末位差都原样进了梯度的权重，再沿序列连乘放大；
- 所以同样大小的数值差，在推理服务里多数时候看不见，在 RL 训练里每一步都在起作用。

### 4. 练习：在 CPU 上复现分块求和的差异

下面的脚本在 CPU 上跑，不需要 GPU。第一部分复现上面的 bf16 例子，第二部分把 4096 个 fp32 随机数按 1、2、4、8、64 段分块求和，打印每个和的数值和位模式，再和 float64 的结果比较。

```python title="分块求和的末位差（PyTorch，CPU）"
import torch

def seq_sum(v):
    acc = torch.zeros((), dtype=v.dtype)
    for e in v:
        # !ref round
        acc = acc + e
    return acc

def chunked_sum(v, n_chunks):
    # !ref parts
    parts = [seq_sum(c) for c in v.chunk(n_chunks)]
    return seq_sum(torch.stack(parts))

y = torch.tensor([256, 1, 1, 1, 1, 1, 1, 1], dtype=torch.bfloat16)
for n in (1, 2, 4):
    print("bf16", n, chunked_sum(y, n).item())

torch.manual_seed(0)
x = torch.randn(4096, dtype=torch.float32)
for n in (1, 2, 4, 8, 64):
    s = chunked_sum(x, n)
    # !ref bits
    print("fp32", n, s.item(), hex(s.view(torch.int32).item() & 0xFFFFFFFF))
print("fp64", x.double().sum().item())
```

**说明**：

- [每做一次加法](#round)，结果都按 `acc` 的数据类型舍入，这和 GPU 上一个线程的累加器一样；
- [先各段求和，再把部分和按段的顺序加起来](#parts)，对应 split-K 的两步；
- [打印位模式](#bits)是为了看清差在第几位：两个 fp32 的和差一个最低位时，十进制打印可能看不出来，十六进制能看出来。

在一台 Intel Mac（PyTorch 2.2.2，CPU）上的输出：

```text
bf16 1 256.0
bf16 2 260.0
bf16 4 262.0
fp32 1 -39.44633865356445 0xc21dc90d
fp32 2 -39.446319580078125 0xc21dc908
fp32 4 -39.446250915527344 0xc21dc8f6
fp32 8 -39.44627380371094 0xc21dc8fc
fp32 64 -39.446250915527344 0xc21dc8f6
fp64 -39.44626906828489
```

**说明**：

- bf16 的三个结果就是上面图里的三栏；
- fp32 的五个和落在 4 个不同的值上。在 32 到 64 之间，fp32 相邻两个数相差 $$2^{5} \times 2^{-23} \approx 3.8 \times 10^{-6}$$，不分段的 `0xc21dc90d` 和分 4 段的 `0xc21dc8f6` 差 0x17 = 23 格；
- 离 fp64 最远的是不分段（差约 6.9e-5），最近的是分 8 段（差约 4.7e-6），分 64 段又远了一些（约 1.8e-5）。分段的部分和小，每次舍入丢得少，所以通常更准，但不是段越多越准；**没有哪种分法天然「正确」，只有离精确值远近之分**。

## 三、同一实现、不同 batch 组成

第一种不一致里，kernel 是同一个，代码一行没变，变的只是它按 batch 形状做出的选择。下面是 vLLM v0.35.0 里三个具体的地方。

### 1. rms_norm 按 token 数选线程数

[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)讲过，不开编译时 `rms_norm` 的 `vllm_c` provider 调用 `torch.ops._C.rms_norm`，背后是 `csrc/layernorm_kernels.cu` 里的 CUDA kernel：一个 CTA 处理一行，CTA 里的线程先各自累加自己负责的元素的平方，再用 `cub::BlockReduce` 把各线程的部分和合起来。CTA 里有多少线程，是启动时按 token 数定的：

```cpp title="csrc/layernorm_kernels.cu：rms_norm 的启动参数（v0.35.0，节选）"
int num_tokens = input.numel() / hidden_size;
...
// For large num_tokens, use smaller blocks to increase SM concurrency.
const bool batch_invariant_launch = vllm::vllm_is_batch_invariant();
// !ref blk +1
const int max_block_size =
    batch_invariant_launch ? 1024 : ((num_tokens < 256) ? 1024 : 256);
dim3 grid(num_tokens);
...
// !ref vec +2
const int calculated_vec_size = std::gcd(16 / sizeof(scalar_t), hidden_size);
const int block_size =
    std::min(hidden_size / calculated_vec_size, max_block_size);
```

**说明**：

- [`max_block_size` 是线程数的上限](#blk)：本步 token 数小于 256 时 1024，否则 256。token 多时 CTA 小一些，一个 SM 上能同时驻留更多 CTA；
- [实际线程数](#vec)还要和「一行有几段向量」取小：每个线程一次读 16 字节，bf16 是 8 个元素，hidden 4096 的一行有 4096 / 8 = 512 段。所以 Llama 3 8B 上，token 数小于 256 时 block 是 min(512, 1024) = **512** 个线程，每个线程读 1 段（8 个平方）；256 个 token 以上是 **256** 个线程，每个线程读 2 段（16 个平方）；
- 线程数变了，每个线程负责的元素就变了，`BlockReduce` 合并的部分和个数也从 512 变成 256：**同一行的平方和换了一种累加顺序**；
- 打开批不变模式（`VLLM_BATCH_INVARIANT=1`）后，`vllm_is_batch_invariant()` 返回真，上限固定为 1024，hidden 4096 时 block 恒为 512。同一个文件里 `fused_add_rms_norm` 的启动处有一段注释把理由写明了：block 大小不能依赖 `num_tokens`，否则同一个 token 在不同 batch 里用不同的规约宽度，浮点求和顺序就不同。

把第二章的 8 个数当作一行的平方值，用 4 个和 2 个线程代表 512 和 256 个线程：

{% include anim.html name="numerical-contracts-and-train-inference-consistency-rmsnorm-steps" title="vllm_c 的 rms_norm kernel 按 num_tokens 选线程数时同一行平方和的累加顺序（逐步演示）" %}

**说明**：

- 第 i 格归线程 i mod T：kernel 里每个线程按步长 `blockDim.x` 跳着读，一次读一段向量，图里一格代表一段（真实规模是 512 段）；
- 4 个线程时部分和是 256、2、2、2，两两合并得 262；2 个线程时部分和是 256、4，合并得 260。一个请求单独跑（1 个 token）走左栏，混在 300 个 token 的 prefill 里走右栏；
- `BlockReduce` 实际先在 warp 内用 shuffle 归约、再跨 warp 归约，图里画成两两合并的树，是简化。

真实规模下差别有多常见：[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)在 CPU 上按 512 和 256 两种分组模拟过 2000 行随机 bf16 数据（fp32 累加），677 行的平方和不同，271 行的 `rstd` 不同。

**为什么默认不固定成 512 个线程**：源码注释给的理由是 token 多时用小一些的 block，让一个 SM 上同时驻留更多 CTA，提高并发。这是一个只看吞吐的选择，单独看完全合理，副作用是同一行在两种 batch 里换了累加顺序。**批相关的差异大多是这样来的：每个按形状调优的决定单独看都合理**，合在一起，结果就和 batch 组成有关了。

vLLM 的测试 `tests/v1/determinism/test_rms_norm_batch_invariant.py` 正好卡在这条边界上：同样的前 255 行，一次单独算（255 < 256，大 block），一次混在 300 行里算（≥ 256，小 block），批不变模式下要求两次的输出逐位相同（`atol=0`、`rtol=0`）。

### 2. attention 按 batch 组成切分 KV

decode 时每个请求只有一个 query token，attention 要对它的全部历史 KV 求加权和：先算分数 $$s_j = q \cdot k_j / \sqrt{d}$$，再算 $$o = \sum_j \text{softmax}(s)_j \, v_j$$。请求少、上下文长时，按请求和头并行的 CTA 填不满 GPU，kernel 会把 KV 也切成几段并行算，最后再把几段的结果合并，叫 split-KV。

合并能做，是因为 softmax 的加权和可以拆开：每段只需交出三个数，段内最大分数 m、段内指数和 $$l = \sum e^{s_j - m}$$、段内加权和 $$acc = \sum e^{s_j - m} v_j$$；合并时取全局最大 M，把每段的 l、acc 乘 $$e^{m - M}$$ 再相加，最后 $$o = acc / l$$。用 8 个 KV 位置手算一遍：

![split-KV：切两段分别求 m、l、acc 再合并，与一遍扫完的结果](/img/in-post/numerical-contracts-and-train-inference-consistency-split-kv.svg)

**说明**：

- 两种做法数学上完全相同，差别只在加法怎样分组：3D kernel 先段内加、再段间加，2D kernel 从头加到尾；
- 换到真实规模：1024 个 KV 位置、head_dim 128，fp32 里一遍扫完和切 16 段合并（Intel Mac，PyTorch 2.2.2 CPU 实算），128 个输出元素里有 99 个不同，最大差 1.5e-7；两者离 fp64 的距离分别是 1.40e-7 和 1.38e-7，同样准；
- 这次实算转成 bf16 后 128 个元素恰好全部相同；不同的 fp32 末位能不能穿过 bf16 的舍入，看它离两个 bf16 格点的中点有多近（第四章第 3 节有一个穿过去的例子）。

切不切、切几段，取决于这一步 batch 里有几个请求、有没有 prefill。

vLLM v0.35.0 的 Triton attention 后端把这个选择写得很清楚：

```python title="vllm/v1/attention/ops/triton_unified_attention.py：选择 2D 还是 3D kernel（v0.35.0，节选）"
# Launch the 2D kernel if
# 1. No split-K threshold or scratch buffers, ...
# 2. max_seqlen_q > 1 and either it exceeds MAX_3D_QUERY_LEN, ...
# 3. The number of Q blocks exceeds seq_threshold_3D, or
# 4. Batch invariance is enabled
use_3d = not (
    seq_threshold_3D is None
    ...
    or (
        max_seqlen_q > 1
        and (
            max_seqlen_q > MAX_3D_QUERY_LEN
            or not use_causal
            ...
        )
    )
    or num_seqs * triton.cdiv(max_seqlen_q, BLOCK_Q) > seq_threshold_3D
    or is_batch_invariant
)
```

节选省略了另外四个缓冲区是否为空的检查，和三种特殊掩码。`MAX_3D_QUERY_LEN` 是 8。

**说明**：

- 3D kernel 把每个请求的 KV 切成 `NUM_PAR_SOFTMAX_SEGMENTS = 16` 段并行算，再合并；2D kernel 不切；
- 阈值 `seq_threshold_3D` 是 `128 // num_kv_heads`：Llama 3 8B 有 8 个 KV 头，阈值是 16。开了 CUDA Graph 时取捕获尺寸里离它最近的那个；
- 和阈值比的是 `num_seqs × ceil(max_seqlen_q / BLOCK_Q)`，即按最长的 query 估的 Q 块总数。全是 decode 时每个请求 1 个 token，这个数就是请求数；不超过 8 个 token 的短 prefill 只要块数不超过阈值，也会走 3D；
- 于是同一个请求：batch 里只有它一个、全是 decode 时走 3D（切 16 段）；batch 里有 17 个以上的请求，或者混进了一个超过 8 个 token 的 prefill，就走 2D（不切）。**这个请求本身什么都没变，变的是和它同批的请求**；
- 批不变模式打开时，第 4 个条件让它永远走 2D。

H100 上默认的 FlashAttention 后端也是同样的问题：`num_splits` 传 0 表示交给 FA3 自己的启发式按形状选切分数；开 CUDA Graph、且本步 token 数不超过最大捕获尺寸时，上限是 `flash_attn_max_num_splits_for_cuda_graph`（默认 32）。批不变模式把它固定为 1。

### 3. GEMM 的 split-K 与张量并行的 all-reduce

投影层的 [GEMM](# "tip: General Matrix Multiply，通用矩阵乘 C = A × B。LLM 里 QKV 投影、MLP、LM head 都是 GEMM。") 走 [cuBLAS](# "tip: NVIDIA 的稠密线性代数库；cuBLASLt 是它更灵活的一套接口，可以设置 workspace、规约方式等偏好，PyTorch 的 bf16 矩阵乘主要走它。")。输出 C 是 M × N，M 是本步的 token 数，decode 时 M 就是请求数；每个输出元素是一次长度为 K 的求和。GEMM kernel 把 C 切成固定大小的输出块（tile），一个 CTA 算一块，块内沿 K 一段一段累加。

拿 Llama 3 8B 的 QKV 投影（N = 4096 + 2 × 1024 = 6144，K = 4096）算输出块数，按 128 × 128 一块：

| 场景 | M | 输出块数 | 和 H100 的 132 个 SM 比 |
|---|---:|---:|---|
| decode，4 个请求 | 4 | 1 × 48 = 48 | 只占 48 个 SM，84 个闲着 |
| decode，64 个请求 | 64 | 1 × 48 = 48 | 同上：M 不到 128 时块数不变 |
| prefill，300 个 token | 300 | 3 × 48 = 144 | 够填满一轮 |

Table: QKV 投影的输出块数与 SM 数（Llama 3 8B，128 × 128 一块，示意）

块数少于 SM 数时，split-K 能把闲着的 SM 用上：沿 K 再切几段，每段一个 CTA，各自算出部分和写进一块显存（workspace），最后再加起来。代价就是第二章那张图：**同一个输出元素，切几段就是几种加法分组**。

切不切、切几段由 cuBLAS 自己按 M、N、K 决定，规则不公开。split-K 是最大的一个来源，但不是唯一的：关掉它以后，cuBLAS 在有些形状上仍然随 batch 变（第六章第 2 节）。

[张量并行](# "tip: Tensor Parallelism：把一层的权重按行或列切到几张卡上，每张卡算一部分，再用 all-reduce 把部分和加起来。")时，每层末尾的 all-reduce 把几张卡上的部分和加起来，这也是一次规约。vLLM v0.35.0 的 `CudaCommunicator.all_reduce` 按顺序试几种实现，第一个说「这个大小我能做」的就用它：

```python title="vllm/distributed/device_communicators/cuda_communicator.py：all_reduce 选实现（v0.35.0，节选）"
# !ref fi +2
if use_fi_ar:
    assert fi_ar_comm is not None
    out = fi_ar_comm.all_reduce(input_)
    ...
    return out
...
ca_comm = self.ca_comm
# !ref ca +5
if (
    ca_comm is not None
    and not ca_comm.disabled
    and ca_comm.should_custom_ar(input_)
):
    out = ca_comm.custom_all_reduce(input_)
    assert out is not None
    return out
...
symm_mem_comm = self.symm_mem_comm
# !ref symm +1
if symm_mem_comm is not None and symm_mem_comm.should_use_symm_mem(input_):
    out = symm_mem_comm.all_reduce(input_)
    assert out is not None
    return out
...
# !ref nccl
out = pynccl_comm.all_reduce(input_)
```

节选省略了 NCCL 对称内存、FlashInfer 的 PCIe 版本和 ROCm 的几个分支，它们在 H100 的默认配置下都不启用。

**说明**：

- [FlashInfer 的 all-reduce](#fi) 排在最前，H100 上 4 卡只接不超过 2 MiB 的消息；
- [custom all-reduce](#ca) 是 vLLM 自己的 kernel，`should_custom_ar` 要求消息小于 `max_size`：默认 8 MiB，打开对称内存时再和 `CUSTOM_ALL_REDUCE_MAX_SIZES` 表里按 GPU 和卡数给的值取小，H100（9.0）4 卡是 32 MiB，取小后仍是 8 MiB；卡数大于 2 时还要求卡之间全互联（H100 SXM 的 NVLink 满足）；
- [对称内存](#symm)是 PyTorch 的 `torch.distributed._symmetric_memory`，`VLLM_ALLREDUCE_USE_SYMM_MEM` 默认打开，上限按 `SYMM_MEM_ALL_REDUCE_MAX_SIZES` 取，H100 4 卡是 32 MiB；H100 上 4、6、8 卡用 `multimem_all_reduce_`，2 卡用 `two_shot_all_reduce_`；
- 再大的消息[交给 NCCL](#nccl)，NCCL 自己还会按消息大小选环或树、选通道数。

代入 Llama 3 8B、张量并行 4：每个 token 的激活是 4096 × 2 字节 = 8 KiB，消息大小就是 token 数 × 8 KiB：

![Llama 3 8B 在 H100、张量并行 4 上每层 all-reduce 按 token 数选的实现](/img/in-post/numerical-contracts-and-train-inference-consistency-allreduce-paths.svg)

**说明**：

- 同一个 token 的同一层，本步 token 数从 256 变成 257，部分和就从 FlashInfer 换到 custom all-reduce；从 1023 变成 1024，又换到对称内存。四种实现是四个不同的 kernel，4 张卡的部分和怎样分组相加由各自决定，没有哪个实现承诺和另一个逐位相同；
- 分组为什么要紧：4 张卡的部分和是 256、1、1、1 时（bf16），从左往右加、两两相加、先加小的，分别得 256、258、260（[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)实跑过这三种顺序）。两张卡时只有一次加法，a + b 与 b + a 相同，浮点加法满足交换律，不满足的是结合律；
- 批不变模式只留 custom all-reduce 一条路：FlashInfer 和对称内存关掉，再大的消息也由它切段做完（第六章第 5 节）。

### 4. 判别：批不变与确定性

先区分两个容易混在一起的性质：

| 性质 | 定义 | 破坏它的典型原因 | 怎样打开 |
|---|---|---|---|
| 确定性（run-to-run） | 同一个输入、同一个 batch，跑两次逐位相同 | atomic 加法：多个线程往同一地址累加，先到先加，顺序每次不同 | PyTorch 的 `torch.use_deterministic_algorithms(True)`；Megatron-LM 的 `--deterministic-mode` |
| 批不变（batch invariance） | 同一个输入，不论和谁同批、batch 多大，逐位相同 | kernel 按 batch 形状选规约的拆法 | vLLM 的 `VLLM_BATCH_INVARIANT=1` |

Table: 确定性与批不变

**批不变比确定性更强**：每种 batch 形状可以各自确定，换一种形状却照样换顺序。放在一个例子里看：4 个线程各自算出一个部分和 256、1、1、1（bf16），要加到同一个输出地址上。

| 写法 | 第一次运行 | 第二次运行 | 换一个 batch |
|---|---|---|---|
| atomic 加法：谁先算完谁先加 | 线程 0 先到：256 + 1 + 1 + 1，每步舍回 256，得 256 | 线程 1、2、3 先到：1 + 1 + 1 = 3，再 + 256 = 259，舍成 260 | 每次都可能不同 |
| 固定的两两合并树，但树的形状由 batch 大小决定 | (256 + 1) + (1 + 1) = 258 | 258 | batch 变大后改成 3 个线程一组，结果可以变 |
| 固定的两两合并树，形状与 batch 无关 | 258 | 258 | 258 |

Table: 同样 4 个部分和在三种合并方式下的结果（bf16）

第一行既不确定也不批不变，第二行确定但不批不变，第三行两样都有。vLLM 默认的推理前向大多在第二行，批不变模式要把它们挪到第三行。

训练的反向更容易落在第一行，因为 atomic 加法多：PyTorch 的文档写明 FlashAttention 的反向默认不确定。所以训练框架有专门的开关，例如 Megatron-LM core_v0.21.0 的 `--deterministic-mode`，它做三件事：

1. **不允许开的先查**：融合的交叉熵、张量并行的通信重叠开着就报错；
2. **补上环境变量**：`NCCL_ALGO=Ring` 固定 all-reduce 的算法，`CUBLAS_WORKSPACE_CONFIG=:4096:8` 固定 cuBLAS 的工作区，`NVTE_ALLOW_NONDETERMINISTIC_ALGO=0` 让 Transformer Engine 只选确定性的实现。用户自己设过的值合法就保留，不合法就报错；
3. **打开 PyTorch 的确定性算法**：`torch.use_deterministic_algorithms(True)`。

> [!NOTE] 确定性模式下的两处细节
>
> - 环境变量要在 NCCL 建通信组、cuBLAS 第一次调用之前设好，之后再设不起作用；
> - FlashAttention 可以继续用，由 Transformer Engine 改选支持确定性反向的后端。词表 embedding 换成直接索引，因为 `F.embedding` 的反向不确定。

判别第一种不一致，按下面的顺序做：

1. **同一个 batch 跑两次**。结果不同，是确定性问题，先找 atomic 加法；
2. **同一个请求单独跑一次，再混进一个大 batch 跑一次**，比较逐 token 的 logprob。vLLM 的 `test_logprobs_bitwise_batch_invariance_bs1_vs_bsN` 就是这个做法：32 个 prompt 各自单独生成，再成批生成，逐步比较 logprob；
3. **打开 `VLLM_BATCH_INVARIANT=1` 重复第 2 步**。打开后仍有差异，是 bug：有一个算子没有被批不变模式覆盖，或者覆盖得不对。差异消失，说明它随 batch 变，还要看第 4 步；
4. **回头看第 2 步原来差了多少**。差在容忍度之内，是第一种不一致，属于默认契约允许的范围，不是 bug；超出容忍度，仍然是 bug。批不变模式会换掉一批 kernel，只在某种 batch 形状下出错的 kernel 也会跟着被换走，所以「打开后就好了」不能证明原来的 kernel 没错。

## 四、不同实现之间

> **训练器和推理引擎都用 bf16、都打开了批不变模式，同一份权重算出的 logprob 为什么还是可能不同？[^q2]**

第二种不一致里，batch 一样也没用：两个 kernel 各有各的规约顺序，甚至算的步骤都不一样。

### 1. 同一引擎里的 provider 与编译路径

[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)已经给了两个例子，这里只指出它们和本文的关系：

- 同一个算子在引擎里常有几个实现，vLLM 把每一个叫一个 **provider**。`rms_norm` 有四个：`native`（PyTorch 原语写的参考实现）、`vllm_c`（手写的 CUDA kernel）、`oink` 和 `aiter`（外部库提供的）。它们只承诺和参考实现差在容忍度内，bf16 是 atol 1e-3、rtol 1.6e-2：**provider 之间本来就允许不逐位相同**；
- 同一块 H100 上，不开编译时 `rms_norm` 跑手写的 CUDA kernel，开编译（默认）时跑 Inductor 生成的 Triton kernel。同一个模型、同一个请求，`--enforce-eager` 与否，结果就可能差在末位。

第二种不一致不需要大 batch，一行 4 个数就能看到。用[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)那行玩具输入：`x = [1, 2, 3, 4]`，`weight = [1, 0.5, 1.703125, 1]`（1.7 存成 bf16 是 1.703125），bf16。两种实现算第三个元素时只差在**中间结果在哪一步舍入回 bf16**：

![玩具行第三个元素在两种实现里的舍入次数与结果](/img/in-post/numerical-contracts-and-train-inference-consistency-two-roundings.svg)

**说明**：

- 参考实现先把 `x × rstd` 舍入成 bf16，再乘 `weight`、再舍入，一共两次；CUDA kernel 在 fp32 里连乘，只在写回时舍入一次。两个结果差 bf16 的一格 0.0078125；
- 一格在 bf16 的容忍度内（1.86 附近允许上下各 3 格），所以两者都「对」。kernel 的结果离精确值更近，但参考实现定义了语义，比对时它是基准；
- 训练侧 PyTorch 的 `_fused_rms_norm` 也是 fp32 里连乘、舍入一次，所以在这个元素上它和 vLLM 的 CUDA kernel 相同、和 vLLM 的参考实现不同。**同一个算子名，换一个 provider、换一个框架，舍入的位置就可能换**。

这两条都属于默认契约允许的范围。

### 2. 训练器与推理引擎

RL 后训练的一步里，同一个 token 的 logprob 被算两次：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：RL 一步里两份 logprob 的来源
flowchart TB
    W["<b>同一份权重</b><br/>• 训练器更新后同步给推理引擎"]
    R["<b>推理引擎生成回答（rollout）</b><br/>• vLLM：每步采样一个 token<br/>• 顺手记下它的 logprob：log π_rollout"]
    T["<b>训练器重算</b><br/>• torchtitan：整条回答做一次前向<br/>• 得到每个 token 的 log π_train"]
    P["<b>重要性比</b><br/>• ρ = exp(log π_train − log π_rollout)<br/>• 两份同权重时应恰好为 1"]
    G["<b>策略梯度</b><br/>• 用 ρ 给每个 token 的梯度加权<br/>• ρ 偏离 1 的部分就是数值差"]
    W --> R
    W --> T
    R -- "token 序列 + log π_rollout" --> T
    T --> P
    P --> G
```

**说明**：

- logprob 是模型给这个 token 的概率取对数：$$\log p_i = z_i - \text{logsumexp}(z)$$，$$\text{logsumexp}(z) = m + \log \sum_j e^{z_j - m}$$，m 是最大的 logit。词表有 128256 个 token 时，这是一次长度 128256 的规约；
- 手算一个 4 个词的例子：logits `[2.0, 1.0, 0.5, -1.0]`，m = 2，$$\sum e^{z_j - m} = 1 + 0.36788 + 0.22313 + 0.04979 = 1.64080$$，logsumexp = 2 + log 1.64080 = 2.49518，第一个词的 logprob = 2.0 − 2.49518 = −0.49518；
- 同样 4 个数，按上面的公式逐步算得 −0.49518180，`torch.log_softmax` 得 −0.49518189（Intel Mac，PyTorch 2.2.2 CPU，fp32）：词表只有 4 个，两种写法就差 9e-8。

两边用的是不同的框架，每个算子都可能是不同的 kernel。以 torchtitan v0.5.0 和 vLLM v0.35.0 为例：

| 计算 | 训练器：torchtitan v0.5.0 | 推理引擎：vLLM v0.35.0（H100，默认配置） | 差在哪 |
|---|---|---|---|
| 投影 GEMM | `F.linear` → cuBLAS，M 是一个 micro-batch 的全部 token | `F.linear` → cuBLAS，M 是本步的 token 数 | 同一个库，M 不同，cuBLAS 可以选不同的算法 |
| RMSNorm | `nn.RMSNorm` → ATen 的 `_fused_rms_norm` | 开编译时 Inductor 生成的 Triton kernel | 两个不同的 kernel |
| attention | 默认 varlen（cuDNN 或 FlashAttention），可选 FlexAttention | vLLM 维护的 FlashAttention 分支，读分页的 KV | 分块与切分数不同 |
| logprob | `compute_logprobs`：logits 转 fp32 后算 `-F.cross_entropy` | 采样侧的 Triton kernel `_topk_log_softmax_kernel`：每行一个程序，按 1024 一块求 logsumexp | 两个不同的 kernel |
| batch 形状 | 按数据并行切分后的样本数 | 生成时同批的请求数 | 两边的 batch 组成本来就不同 |

Table: 同一次前向在训练器与推理引擎里的实现（torchtitan v0.5.0 与 vLLM v0.35.0）

表的最后一行说明，**两边各自打开批不变模式还不够**：批不变只保证每一边内部不随 batch 变，两边用的仍是不同的 kernel，规约顺序不同，和第二章三栏之间的关系一样。

### 3. 逐位对齐要对齐哪些算子

torchtitan v0.5.0 的 RL 库 TitanRL（`torchtitan/rl/`）把「训练器与推理引擎的 logprob 逐位相同」做成了一个可选的配置，`torchtitan/rl/BITWISE_PARITY.md` 列出了为此对齐的每一处。它的前提是统一模型定义：vLLM 里跑的是 torchtitan 自己的模型代码，所以两边调用的是同一批 PyTorch 算子。剩下的差别逐项对齐：

| 计算 | 训练侧原来 | 推理侧原来 | 对齐以后，两边都用 |
|---|---|---|---|
| 矩阵乘 `mm`、`addmm` | cuBLAS，按形状挑算法 | cuBLAS，按形状挑算法 | `batch_invariant_ops` 的 Triton kernel，tile 顺序固定 |
| `bmm` | cuBLAS | cuBLAS | vLLM 的 `bmm_batch_invariant` |
| `mean.dim`、`sum.dim` | ATen 自带的规约 kernel | 同左 | `batch_invariant_ops` 的 `mean_dim`；`sum` 由它乘元素个数得到 |
| attention（varlen，默认） | `varlen_attn`，FA3 按长度选切分数 | vLLM 的 `CUSTOM` 后端，调用 torchtitan 自己的 `varlen_attn` | 同一个 FA3 kernel，`num_splits=1` |
| attention（FlexAttention） | tile 大小按默认配置 | vLLM 的 `FLEX_ATTENTION` 后端 | `BLOCK_M`、`BLOCK_N` 固定为 16，强制走 Triton 后端 |
| 采样 token 的 logprob | `compute_logprobs`：`-F.cross_entropy` | `_topk_log_softmax_kernel` | `compute_logprobs`，底下的 `_log_softmax` 换成 `batch_invariant_ops` 的 |
| 跨卡 all-reduce | NCCL 按消息大小选环或树、选通道数 | 同左 | 单通道、树形（`NCCL_ALGO=allreduce:tree`、`NCCL_MAX_NCHANNELS=1`） |
| 前向的精度 | fp32 主权重，前向前转成 bf16 | bf16 权重 | bf16 前向；关掉 TF32 和低精度规约；RoPE 的 `freqs_cis` 保持 fp32 |

Table: TitanRL 为逐位相同对齐的计算（torchtitan v0.5.0，vLLM v0.35.0）

**说明**：

- 前三行和 all-reduce、精度开关由 `set_batch_invariance()`（`torchtitan/distributed/batch_invariant.py`）统一设置，训练器和推理引擎启动时各调用一次；
- 只在推理侧改的是 logprob 那一行：`force_trainer_logprobs_for_batch_invariance`（`torchtitan/rl/generator/vllm/batch_invariance.py`）把 vLLM 采样器里的 Triton kernel 换成训练器的函数。它原来不经过 ATen，换掉 ATen 算子影响不到它；
- 还有两条限制：两边的张量并行度必须相同；不支持序列并行，因为 reduce-scatter 没有树形实现，环形实现的规约顺序不确定。

**逐位对齐就是让两边逐算子跑同一个 kernel、按同一个顺序规约**。漏掉任何一处，差异就从那一层开始。

> [!NOTE] freqs_cis 为什么会被转成 bf16
> 训练器用 [FSDP](# "tip: Fully Sharded Data Parallel：把参数、梯度、优化器状态切到各卡上的数据并行。FSDP2 是 PyTorch 的第二版实现。") 的混合精度策略把 fp32 主权重在前向前转成 bf16。这个策略的 `cast_forward_inputs=True` 会把每个 FSDP 边界上的浮点输入也转成 bf16，RoPE 的 cos / sin 表 `freqs_cis` 正是 block 的一个输入，于是只在训练侧丢了精度。torchtitan 在 `apply_fsdp_to_decoder` 里把它设成 `False`。

#### 3.1 MoE 的 gate 为什么也要对齐

路由 gate 的分数只差 fp32 的一个最低位，选中的专家就可能换人。在 CPU 上复现（hidden 4096，64 个专家选 8 个，全部 bf16）：

- 同一个 token 的分数算两遍：顺序 A 从头加到尾，顺序 B 切成 4 段分别求和再相加（相当于 split-K）；
- 两份分数各自舍入成 bf16，再取前 8 名。

20 万个随机 token 里，925 个的 bf16 分数不同，其中 1 个换了专家：

![路由 gate 的分数差 fp32 一个最低位，bf16 舍入后 top-8 的第 8 名换人](/img/in-post/numerical-contracts-and-train-inference-consistency-moe-flip.svg)

**说明**：

- 26 号专家的分数，A 是 `0x3fe97fff`，B 是 `0x3fe98000`，只差一个最低位；B 恰好落在 bf16 两个格点的中点上，按舍入到偶数进到 1.828125，A 退到 1.8203125；
- A 里 26 号和 39 号并列第 8，`topk` 留下了 39 号；B 里 26 号更大，选了 26 号。这个 token 在这一层走了另一组专家，输出就不再是末位的差，而是整个 FFN 换了一份权重；
- 20 万次路由里只有 1 次，看起来很少；按这个比例算，48 层、3000 个 token 的一条回答要做 48 × 3000 = 14.4 万次路由，平均约 0.7 次翻转（随机数据上的比例，真实模型的分数分布不同，量级可以参考）。所以 gate 也要在两边走同一个 kernel：一边走批不变的 GEMM、另一边走 cuBLAS，就给这种翻转留了机会。

### 4. 判别：逐层比对与高精度参考

两份 logprob 对不上，要回答两个问题：差在哪一层，差多少算正常。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：训推 logprob 对不上时逐层定位到算子的步骤
flowchart TB
    S1["<b>① 固定 batch 形状和并行度</b><br/>• 两边同一个 batch 组成，或都打开批不变模式<br/>• 排除第一种不一致"]
    S2["<b>② 端到端逐层导出</b><br/>• 两边各跑一遍同一个输入<br/>• forward hook 记下每个模块的输入、输出<br/>• 看差异从哪一层开始放大"]
    S3["<b>③ 逐模块回放，和 fp64 比</b><br/>• 把同一份输入喂给两边的同名模块和 fp64 副本<br/>• 各自算 误差 / 容差"]
    Q{"有模块超出容差吗"}
    B["<b>超出的那一边、那个模块有 bug</b><br/>• 读它的实现：累加精度、eps、舍入位置"]
    N["<b>两边都在容差内</b><br/>• 是规约顺序的噪声<br/>• 要逐位相同就逐算子对齐（本章第 3 节）"]
    M["<b>④ MoE 额外比路由</b><br/>• 每个 token 选中的专家集合是否相同"]
    S1 --> S2
    S2 --> S3
    S3 --> Q
    Q -- "有" --> B
    Q -- "没有" --> N
    N --> M
```

**说明**：

- 第 ② 步只能看出差异**从哪里开始变大**，不能直接判定 bug：两边每个算子的舍入位置都可能不同，第一层就会有差；而且一层的差会传给下一层，越往后越说不清是谁的；
- 第 ③ 步把传递切断：每个模块拿到的是同一份输入（训练侧记录下来的），只比这个模块自己的误差。基准不是对方，而是 fp64 副本，两个实现彼此的差不能直接拿去判 bug，它们可能都对，也可能有一个错；
- 判据就是第五章的容忍度：误差 / (atol + rtol × |参考值|) 大于 1 算超出。

下面用一个 4 层的小模型把 ② ③ 两步实跑一遍。训练侧（trainer）的 RMSNorm 用参考实现的舍入顺序；推理侧（engine）的 RMSNorm 用 kernel 的顺序（fp32 里连乘、舍入一次），但第 2 层埋了一个 bug：平方和用 bf16 累加。

```python title="用 forward hook 逐层导出、逐模块回放，定位超出容差的算子（PyTorch，CPU）"
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, variant="ref", eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.variant = variant
        self.eps = eps

    def forward(self, x):
        if self.variant == "bf16_acc":
            # !ref bug
            acc = torch.zeros(x.shape[:-1], dtype=x.dtype)
            for j in range(x.shape[-1]):
                acc = acc + x[..., j] * x[..., j]
            var = acc.float()[..., None] / x.shape[-1]
        else:
            var = x.float().pow(2).mean(-1, keepdim=True)
        r = torch.rsqrt(var + self.eps)
        if self.variant == "ref":
            # !ref ref
            return (x.float() * r).to(x.dtype) * self.weight
        # !ref fused
        return (x.float() * r * self.weight.float()).to(x.dtype)


class Block(nn.Module):
    def __init__(self, d, variant):
        super().__init__()
        self.norm = RMSNorm(d, variant)
        self.up = nn.Linear(d, 4 * d, bias=False)
        self.down = nn.Linear(4 * d, d, bias=False)

    def forward(self, h):
        return h + self.down(F.silu(self.up(self.norm(h))))


class Toy(nn.Module):
    def __init__(self, variants, d=256, vocab=1000):
        super().__init__()
        self.layers = nn.ModuleList(Block(d, v) for v in variants)
        self.final_norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, h):
        for blk in self.layers:
            h = blk(h)
        logits = self.lm_head(self.final_norm(h))
        return torch.log_softmax(logits.float(), -1)


torch.manual_seed(0)
trainer = Toy(["ref"] * 4)
with torch.no_grad():
    for p in trainer.parameters():
        if p.dim() == 2:
            p.copy_(torch.randn_like(p) * 0.05)
        else:
            p.copy_(torch.randn_like(p) * 0.2 + 1.0)
# !ref engine
engine = Toy(["fused", "fused", "bf16_acc", "fused"])
engine.load_state_dict(trainer.state_dict())
trainer.bfloat16()
engine.bfloat16()
# !ref gold +2
gold = Toy(["ref"] * 4)
gold.load_state_dict(trainer.state_dict())
gold.double()


def capture(model):
    rec = {}

    def make_hook(name):
        def hook(mod, args, out):
            # !ref rec
            rec[name] = (args[0].detach(), out.detach())
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, (RMSNorm, nn.Linear)):
            mod.register_forward_hook(make_hook(name))
    return rec


x = (torch.randn(8, 256) * 3).bfloat16()
rec_t = capture(trainer)
rec_e = capture(engine)
with torch.no_grad():
    lp_t = trainer(x)
    lp_e = engine(x)

print("1) end-to-end: max |trainer - engine| per module")
for name in rec_t:
    # !ref e2e
    d = (rec_t[name][1].float() - rec_e[name][1].float()).abs().max()
    print(f"{name:14s} {d.item():.3e}")
print("final logprob", (lp_t - lp_e).abs().max().item())

print("2) replay trainer inputs; max error / bf16 tolerance vs fp64")
mods_t = dict(trainer.named_modules())
mods_e = dict(engine.named_modules())
mods_g = dict(gold.named_modules())
for name, (inp, _) in list(rec_t.items()):
    with torch.no_grad():
        # !ref replay +2
        g = mods_g[name](inp.double())
        ot = mods_t[name](inp).double()
        oe = mods_e[name](inp).double()
    # !ref tol
    tol = 1e-3 + 1.6e-2 * g.abs()
    rt = ((ot - g).abs() / tol).max().item()
    re = ((oe - g).abs() / tol).max().item()
    flag = "  <- engine out of tolerance" if re > 1 else ""
    print(f"{name:14s} trainer {rt:.3f}  engine {re:.3f}{flag}")
```

**说明**：

- [参考实现的顺序](#ref)和 [kernel 的顺序](#fused)是本章第 1 节那两种舍入位置，两边本来就会差在末位；[bf16 累加](#bug)是埋下的 bug：256 个平方加到一个 bf16 累加器里，和变大以后每次加法都丢掉低位；
- [推理侧的四层](#engine)只有第 2 层带 bug；[fp64 副本](#gold)装的是同一份 bf16 权重，只是用 fp64 存和算，当作「正确答案」；
- `register_forward_hook` 在每个模块的 `forward` 返回后调用钩子，[把输入和输出存进字典](#rec)，键是 `named_modules()` 给的模块名；
- [端到端比较](#e2e)两边各跑各的；[回放](#replay)把训练侧记下的输入同时喂给三份模块，[按 bf16 的默认容忍度](#tol)算误差 / 容差。

在一台 Intel Mac（PyTorch 2.2.2，CPU）上的输出：

```text
1) end-to-end: max |trainer - engine| per module
layers.0.norm  1.562e-02
layers.0.up    1.562e-02
layers.0.down  1.562e-02
layers.1.norm  2.344e-02
layers.1.up    1.562e-02
layers.1.down  1.562e-02
layers.2.norm  1.406e-01
layers.2.up    1.250e-01
layers.2.down  9.375e-02
layers.3.norm  3.906e-02
layers.3.up    3.125e-02
layers.3.down  2.734e-02
final_norm     3.125e-02
lm_head        3.125e-02
final logprob 0.03148365020751953
2) replay trainer inputs; max error / bf16 tolerance vs fp64
layers.0.norm  trainer 0.383  engine 0.218
layers.0.up    trainer 0.233  engine 0.233
layers.0.down  trainer 0.226  engine 0.226
layers.1.norm  trainer 0.404  engine 0.222
layers.1.up    trainer 0.231  engine 0.231
layers.1.down  trainer 0.226  engine 0.226
layers.2.norm  trainer 0.427  engine 2.303  <- engine out of tolerance
layers.2.up    trainer 0.230  engine 0.230
layers.2.down  trainer 0.221  engine 0.221
layers.3.norm  trainer 0.399  engine 0.231
layers.3.up    trainer 0.223  engine 0.223
layers.3.down  trainer 0.225  engine 0.225
final_norm     trainer 0.382  engine 0.382
lm_head        trainer 0.227  engine 0.227
```

![逐层定位：先用 hook 记录每个模块的输入输出，再把同一份输入回放给三份模块](/img/in-post/numerical-contracts-and-train-inference-consistency-layer-replay.svg)

**说明**：

- 端到端那一列，第 0 层就差 1.56e-2（bf16 在 1 到 2 之间两格），这是舍入位置不同带来的，不是 bug；到 `layers.2.norm` 跳到 1.41e-1，之后又回落。只看这一列，会怀疑第 0 层，也说不准第 2 层是不是被前面放大的；
- 回放那一列答案很清楚：只有推理侧的 `layers.2.norm` 超出容差（2.303 倍），训练侧同一个模块是 0.427；所有 Linear 两边相同，因为它们在两边是同一个实现；
- 训练侧的 RMSNorm（0.38 到 0.43）比推理侧（0.22 左右）离 fp64 更远，但仍在容差内：舍入两次本来就比舍入一次误差大，**离精确值远一点不是 bug，超出契约才是**。

搬到真实的 vLLM 上，做法相同，换几个入口（都在 v0.35.0 里核实过，没有在本文环境运行）：

| 要做的事 | 推理侧 vLLM v0.35.0 | 训练侧 PyTorch |
|---|---|---|
| 让 hook 生效 | `LLM(..., enforce_eager=True)`：不编译、不用 CUDA Graph，模块的 `forward` 真的被调用 | 直接跑 eager 前向 |
| 在模型上挂 hook | `llm.apply_model(fn)`：把 `fn` 序列化后发到每个 worker，对模型执行；要设 `VLLM_ALLOW_INSECURE_SERIALIZATION=1`（测试里的 `enable_pickle` fixture 就是这么做的） | `model.register_forward_hook` |
| 取回记录 | 再调一次 `apply_model`，返回搬到 CPU 的张量（文档字符串提醒不要返回大张量） | 直接读字典 |
| 确认编译后实际跑的是哪个 kernel | `VLLM_DEBUG_DUMP_PATH=<目录>`：把 FX 图写到这个目录，图里能看到每个算子是自定义算子还是交给 Inductor 生成 | — |

Table: 在 vLLM 与训练框架上逐层导出激活的入口（vLLM v0.35.0）

## 五、精度格式与量化

第三种不一致里，规约顺序甚至可以完全一样，变的是每一步的舍入粒度，或者输入本身。

### 1. 容忍度：差多少还算对

「算对」的定义在[《无状态小算子》的「什么样的输出算对」](/stateless-operators-rmsnorm-activation-and-rope.html#4-什么样的输出算对atol-与-rtol)里讲过：新 kernel 和参考实现逐元素比，差在 atol 加 rtol 之内就算对。

$$|\text{新 kernel} - \text{参考}| \le \text{atol} + \text{rtol} \times |\text{参考}|$$

那里用的是现成的默认值。这一节讲默认值为什么取这么多，什么时候不能照用，以及怎样定、怎样放宽。

#### 1.1 atol 管接近 0 的数，rtol 管其余的数

拿 bf16 的默认值（atol 0.001、rtol 0.016）判 4 个数：

![atol 与 rtol 各管哪一段（bf16 默认容忍度，示意的 4 个数）](/img/in-post/numerical-contracts-and-train-inference-consistency-atol-rtol.svg)

**说明**：

- 浮点数越大，相邻两格隔得越远：bf16 在 128 附近一格就是 1，在 1.86 附近一格是 0.0078。所以允许的差要跟着数变大，这是 rtol 的作用；
- 参考值接近 0 时，rtol 那一项也跟着变成 0，差一点点都不许，这时靠 atol 兜底；
- 第四个数差得只有 0.002，比第一个数的 1 小得多，却判不通过。**差多少算错，看的是和自己的大小比**。

#### 1.2 默认值约等于一两格

vLLM 的 kernel 测试把默认容忍度放在 `tests/kernels/allclose_default.py`，按数据类型取。把它和第二章第 1 节的机器精度（1 附近一格有多宽）放在一起：

| 数据类型 | 机器精度 | 默认 atol | 默认 rtol | rtol 约等于几格 |
|---|---:|---:|---:|---:|
| float32 | 1.19e-7 | 1e-5 | 1.3e-6 | 11 |
| float16 | 9.77e-4 | 1e-3 | 1e-3 | 1 |
| bfloat16 | 7.81e-3 | 1e-3 | 1.6e-2 | 2 |

Table: 默认容忍度与各格式的机器精度（vLLM v0.35.0 tests/kernels/allclose_default.py）

**说明**：

- 低精度格式的 rtol 就是一到两格。这个格式只能表达到这里，舍入位置换一下就会差出一格；
- fp32 留了 11 格。它的格子很窄，几千项的求和换一种顺序，差的就不止一格；
- 更低的精度在另一张表 `vllm/ir/tolerances.py` 里：`float8_e4m3fn` 在 1 附近一格是 0.125，atol 和 rtol 都取 0.1；`float8_e5m2` 一格 0.25，都取 0.2。

#### 1.3 同一个算子可能有两套容忍度

容忍度写在测试里，不同的测试可以写不同的数。vLLM v0.35.0 里 RMSNorm 就有两套：

| 测试 | 拿谁和谁比 | bf16 的 atol | bf16 的 rtol |
|---|---|---:|---:|
| `tests/kernels/ir/test_layernorm.py` 的 `test_impls` | 每个 provider 和参考实现 | 1e-3 | 1.6e-2 |
| `tests/kernels/core/test_layernorm.py` 的 `test_rms_norm` | 层的 `forward` 和 `forward_native` | 1e-2 | 1e-2 |

Table: vLLM v0.35.0 里 RMSNorm 的两套容忍度

拿同一份输出去判，结论可以相反：

![同一份 RMSNorm 输出按两套容忍度判（输出是示意的数）](/img/in-post/an-ideal-operator-selection-layer-two-tolerances.svg)

**说明**：

- 第一个数 0.125 很小，atol 说了算：前一套只允许差 0.003，差了 0.0078，不通过；后一套允许差 0.0112，通过；
- 第四个数 2.0 较大，rtol 说了算，结论反过来：前一套允许差 0.033，差了 0.0312，通过；后一套只允许 0.03，不通过；
- 后一套的注释写了为什么取 1e-2：归一化要做规约，误差通常比别的算子大。两套数由两个测试各自写死，改了一处，另一处不会跟着变；
- 所以报告「通过了容忍度测试」时，要说清是哪个测试、哪一组数。

#### 1.4 给新 kernel 定容忍度：三步

默认值够不够用，写新 kernel 的人要自己验一遍：

1. **算一算会舍入几次**：每次舍入最多差半格，几次加起来就是最多该差多少；
2. **实测**：和一个比两边都精确的参考比（通常是 fp64），看实际最大差多少，留几倍余量；
3. **故意写错**：漏乘一项、换成低精度累加，确认测试真的会失败。容忍度放得太宽，错的 kernel 也能通过。

第四章第 1 节的 RMSNorm 按这三步走，默认值就够用：

| 步骤 | 第三个元素（参考 1.859375，kernel 1.8671875） | 结论 |
|---|---|---|
| 算舍入次数 | 参考舍入两次，kernel 一次，合起来最多 3 个半格，相对差最多 1.2e-2 | 在 rtol 1.6e-2 以内 |
| 实测 | 差 0.0078，允许差 0.001 + 0.016 × 1.859375 = 0.0308 | 通过，约有 4 倍余量 |
| 故意写错 | 漏乘 `weight`，结果是 1.09375，差 0.77 | 会失败 |

Table: 用三步检查 RMSNorm 的 bf16 默认容忍度

#### 1.5 默认值不够用的例子：log_softmax

拿 `log_softmax`（输出 fp32）走一遍。RL 算 logprob 用的就是它：每个词的 logit 减去同一个数，也就是整个词表（Llama 3 是 128256 个词）指数和的对数。误差主要出在这个长长的求和里。和差了一点会怎样，用 4 个词看：

![指数和偏大 1% 时，每个词的 logprob 都少同样多](/img/in-post/numerical-contracts-and-train-inference-consistency-logprob-offset.svg)

**说明**：指数和的相对误差，取对数后变成每个 logprob 上**同样大小的偏移**。rtol 按 |logprob| 给余量，对概率大的词（logprob 接近 0）太严，对概率小的词太松。所以这个算子主要调 atol。

再实测。64 行随机 logits，一个正确的 kernel 和两个故意写错的，分别和 fp64、fp32 的 `log_softmax` 比（脚本在[附录](#十附录给-log_softmax-定容忍度的脚本)）：

![log_softmax 的三种实现在三种比法下的判定（64 × 128256 个元素，CPU 实测）](/img/in-post/numerical-contracts-and-train-inference-consistency-log-softmax-judge.svg)

**说明**：

- 用同样是 fp32 的参考、用默认容忍度比，**正确的 kernel 也过不了**：参考自己的误差混进了比较；
- 两个改法都可以：参考换成 fp64 算，继续用默认值；或者参考不变，把 atol 放宽到 1e-4；
- 1e-4 是这样定的：实测最大差 4.96e-5，留 2 倍余量；两个 bug 的误差在 0.1 左右，大一千倍，仍然抓得住；对 RL 来说，logprob 差 1e-4 相当于重要性比 1.0001，可以忽略。

#### 1.6 放宽容忍度：理由和数字写在一起

放宽要写在测试里，并写明理由，让后来的人知道这个数是怎么来的：

```python title="放宽容忍度的写法（示意）"
# The fp32 reference is itself up to ~5e-5 away from fp64 on a 128256-entry
# vocabulary, so the default atol=1e-5 rejects correct kernels.
torch.testing.assert_close(out, ref, atol=1e-4, rtol=0.0)
```

vLLM 里的两处放宽，第一处写了理由，第二处只写了改动：

| 算子与类型 | 默认值 | 改成 | 源码里写的理由 |
|---|---|---|---|
| `rms_norm`、`fused_add_rms_norm`，fp16 | atol 1e-3、rtol 1e-3 | atol 1e-2、rtol 2e-3 | 大形状（例如 32768×16384）上规约的舍入误差会累积，几百万个元素里有几个超出默认值（`vllm/ir/ops/layernorm.py`） |
| `swigluoai_and_mul`、`swiglustep_and_mul` | fp16 rtol 1e-3，bf16 rtol 1.6e-2 | fp16 rtol 2e-3，bf16 rtol 2e-2 | 没有写理由，只注明「把 fp16 的 rtol 从 1e-3 改成 2e-3」（`tests/kernels/core/test_activation.py`） |

Table: vLLM v0.35.0 里放宽容忍度的两处

**说明**：

- `rms_norm` 只放宽了 fp16；bf16 的默认 rtol 本来就是 fp16 的 16 倍，没有改；
- 也有反过来收紧的：同一个测试对 `silu_and_mul`、`gelu` 等要求 atol、rtol 都是 0，注释写的理由是它们和 PyTorch 写法完全等价，本来就该逐位相同。

### 2. 量化误差有方向

规约顺序带来的差和量化带来的差，性质不一样：

- 规约顺序的差是舍入的偶然结果：同一行数换一种分段，可能大一点也可能小一点，在大量 token 上平均下来接近 0；
- 量化的差来自权重本身被换成了另一个数。以 float8_e4m3fn 为例：它在 0.25 到 0.5 之间的间距是 0.03125，权重 0.3 只能存成 0.3125（0.28125 和 0.3125 里离 0.3 较近的那个），相对误差约 4%。每个用到这个权重的 token 都朝同一个方向偏，平均下来不为 0。

![float8_e4m3fn 存 0.3：位布局与 0.25 到 0.5 之间的可表示数](/img/in-post/numerical-contracts-and-train-inference-consistency-fp8-grid.svg)

把两种差放进同一个点积里比：一行 4096 维的权重（标准差 0.02，bf16），一个固定的输入，先按 1、2、4、8、16、64 段求和，再把权重按整张量一个缩放因子（`amax / 448`，448 是 e4m3 的最大值）量化成 FP8 后同样求和，都和 fp64 的精确值比（Intel Mac，PyTorch 2.2.2 CPU）：

| 分段数 | 1 | 2 | 4 | 8 | 16 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| bf16 权重：和 fp64 的差 | 4.9e-8 | 7.9e-8 | 7.9e-8 | −4.1e-8 | −5.6e-8 | −1.3e-7 |
| FP8 权重：和 fp64 的差 | −2.7255e-2 | −2.7255e-2 | −2.7255e-2 | −2.7255e-2 | −2.7255e-2 | −2.7255e-2 |

Table: 同一个点积在六种分段下的误差：bf16 权重与 FP8 权重（K = 4096）

**说明**：

- 规约顺序的差在 1e-7 量级，有正有负，换一种分段就换一个；
- FP8 的差大五个数量级，而且六种分段下完全一样：差来自权重本身变了，和加法顺序无关，这个输入每算一次都差同样的 −0.0273；
- 这一行权重量化后的相对误差中位数是 2.2%。

还有一个原因让 RL 里的量化差**系统地**偏向一边。推理引擎更容易采到它自己打分偏高的 token，所以拿采到的 token 来比，推理侧的 logprob 平均总是偏高。写成式子，$$\log \pi_{rollout} - \log \pi_{train}$$ 的平均就是 KL 散度 $$\text{KL}(\pi_{rollout} \Vert \pi_{train})$$，它不会小于 0。两个分布差得越多，偏得越多；规约顺序带来的差太小，这一项可以忽略。

块量化给每一小块权重配一个缩放因子，误差比整张量一个缩放因子小，但方向性还在。这也是为什么[《RL 后训练基础设施（08）》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)把「推理 FP8、训练 bf16」单独列为一个来源：它造成的 logprob 差在 1e-2 到 1e-1，比规约顺序的差大一到两个数量级，而且是系统性的偏移。

批不变模式对这一种不一致不起作用：它只固定规约顺序，不改变权重格式。vLLM v0.35.0 的 `Fp8LinearMethod.apply` 在批不变模式下优先走直接的 FP8 GEMM，不支持时把 FP8 权重反量化成 bf16 再做 GEMM；两种做法用的都是量化后的权重，和 bf16 训练的权重本来就不是同一组数。

### 3. 判别：看偏差的均值，再看分布

1. **和高精度参考比，看逐元素误差的均值**：均值接近 0、分布对称，是规约顺序或舍入噪声；均值明显偏离 0，是量化这类系统性偏差；
2. **超出数据类型的容忍度时，查 scale**：同一个格式下误差远大于表里的档距，多半是缩放因子算错、块大小对错、反量化漏乘了 scale，这是 bug；
3. **逐元素没法比时，比分布级的指标**：量化模型逐 token 的输出本来就和 bf16 版本不同，验收要看下游指标。vLLM 给每个量化模型定一条准确率线（`tests/evals/gsm8k/`），例如 `Qwen3-0.6B-FP8` 的阈值是 0.375，允许再低 0.08。GSM8K 一共 1319 道题，1319 × 0.295 = 389.1，至少答对 390 道才算过。这条线管的是「量化后还能用」，不是「和 bf16 一样」。

## 六、vLLM 的批不变模式

> **vLLM 的批不变模式在 Hopper 上已经关掉了 cuBLAS 的 split-K，为什么线性层还要换成自己的矩阵乘？[^q3]**

批不变模式要做的事可以从第三章倒推：凡是按 batch 形状选规约拆法的地方，都要改成一种固定的拆法。vLLM v0.35.0 的文档 `docs/features/batch_invariance.md` 把它标为 beta，支持 compute capability 8.0 及以上的 NVIDIA GPU、AMD Instinct 和 Intel XPU，本章只讲 NVIDIA；打开方式是环境变量 `VLLM_BATCH_INVARIANT=1`。

### 1. 打开之后做了什么

worker 初始化分布式环境时（`init_worker_distributed_environment`）先调用 `init_batch_invariance()`：

```python title="vllm/model_executor/determinism/batch_invariant.py：init_batch_invariance（v0.35.0）"
def init_batch_invariance():
    # this will hit all the csrc overrides as well
    if envs.VLLM_BATCH_INVARIANT:
        # !ref tuned
        resolve_tuned_matmul_configs()
        # !ref envs
        override_envs_for_invariance()
        # !ref enable
        enable_batch_invariant_mode()

        # Disable TF32 for batch invariance - it causes non-deterministic rounding
        # !ref tf32 +2
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        torch.backends.cudnn.rnn.fp32_precision = "ieee"
```

**说明**：

- [`resolve_tuned_matmul_configs`](#tuned) 按 GPU 架构取出批不变矩阵乘的分块参数表，本章第 4 节用到；
- [`override_envs_for_invariance`](#envs) 设一组环境变量，目的都是让求和只有一种走法：
  - all-reduce：关掉对称内存，NCCL 固定为单通道、树形，不让交换机代做求和；
  - 矩阵乘：限制 cuBLAS 的 workspace（本章第 3 节）；
  - 编译：关掉 AOT 编译，打开 Inductor 自己的批不变开关；
- [`enable_batch_invariant_mode`](#enable) 在 ATen 层替换算子，下一节讲；
- [关掉 TF32](#tf32)：fp32 矩阵乘不再用 [TF32](# "tip: TensorFloat-32：Ampere 起 Tensor Core 支持的一种格式，fp32 输入在乘法时只保留 10 位尾数，比 fp32 快、精度低。") 的低精度乘法。

调用的位置决定了这些设置能不能生效：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：worker 初始化时批不变设置的生效顺序（vLLM v0.35.0 gpu_worker.py）
flowchart TB
    A["<b>Worker.init_device</b><br/>• 选定这张卡"]
    B["<b>init_batch_invariance()</b><br/>• 写 NCCL_*、CUBLAS_WORKSPACE_CONFIG 等环境变量<br/>• 在 ATen 层替换算子、关 TF32"]
    C["<b>set_custom_all_reduce</b><br/>• 参数来自 parallel_config.disable_custom_all_reduce<br/>• 批不变模式不改它：custom all-reduce 保持打开"]
    D["<b>init_distributed_environment</b><br/>• 建 NCCL 通信器，这时读 NCCL_ALGO、通道数"]
    E["<b>load_model</b><br/>• 线性层、RMSNorm 按 VLLM_BATCH_INVARIANT 选实现"]
    F["<b>第一次前向</b><br/>• 第一次调 cuBLAS，PyTorch 解析 workspace 配置并缓存"]
    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
```

**说明**：

- 这几步都在 `init_worker_distributed_environment` 和它之后，前三步在同一个函数里，`init_batch_invariance()` 是它的第一行；
- NCCL 在建通信器时读环境变量，cuBLAS 的 workspace 配置在第一次调用时解析并缓存，**都晚于 `init_batch_invariance()`**，所以在这里设环境变量有效；
- 反过来，在自己的代码里等模型跑过一次前向之后再设 `CUBLAS_WORKSPACE_CONFIG`，已经不起作用了。这也是本章第 8 节的练习要求在 `import vllm` 之前设环境变量的原因之一。

另外几处不在这个函数里，由各自的模块读同一个环境变量：

| 位置 | 批不变模式下的做法 |
|---|---|
| `cuda_communicator.py`、`custom_all_reduce.py` | FlashInfer 的 all-reduce 不启用；custom all-reduce 不再有大小上限，大消息切段做（本章第 5 节） |
| `vllm/config/vllm.py` | 关掉融合 all-reduce + RMSNorm；模型有调好的矩阵乘参数时不用 `torch.compile`，改用可中断的 CUDA Graph（本章第 4 节） |
| `csrc/core/utils.hpp` | C++ 侧的 `vllm_is_batch_invariant()`，`rms_norm` 等 kernel 据此固定 block 大小 |
| `vllm/model_executor/layers/linear.py` | 非量化线性层的 `apply` 直接调用 `linear_batch_invariant` |
| `vllm/model_executor/layers/vocab_parallel_embedding.py` | LM head 同样调用 `linear_batch_invariant` |
| `vllm/model_executor/layers/layernorm.py` | `RMSNorm.forward_cuda` 调用 `rms_norm_batch_invariant` |
| `vllm/model_executor/layers/fused_moe/fused_moe.py` | 不读调优好的 JSON 配置，按专家的形状取一组固定的分块参数，和 token 数无关；top-k 要求排序 |

Table: 批不变模式在 init_batch_invariance 之外改动的地方（vLLM v0.35.0）

### 2. ATen 层替换的算子

`enable_batch_invariant_mode` 用 `torch.library.Library("aten", "IMPL")` 在当前平台的 DispatchKey 上重新注册了一批 ATen 算子的实现。DispatchKey 的机制在[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#3-dispatcher按设备找到函数)讲过：一个键上只能挂一个实现，后注册的覆盖先注册的。

```python title="vllm/model_executor/determinism/batch_invariant.py：enable_batch_invariant_mode（v0.35.0，节选）"
_batch_invariant_LIB = torch.library.Library("aten", "IMPL")
key = current_platform.dispatch_key

if current_platform.is_cuda_alike():
    # !ref sm80 +2
    if current_platform.is_rocm() or current_platform.is_device_capability_family(
        80
    ):
        # Neither cuBLASLt on SM80 (Ampere) nor hipBLASLt can be made batch
        # invariant; install the triton persistent matmul overrides for
        # mm/addmm/matmul/linear.
        # !ref gemm +5
        _batch_invariant_LIB.impl("aten::mm", mm_batch_invariant, key)
        _batch_invariant_LIB.impl("aten::addmm", addmm_batch_invariant, key)
        _batch_invariant_LIB.impl("aten::mm.out", mm_out_batch_invariant, key)
        _batch_invariant_LIB.impl("aten::addmm.out", addmm_out_batch_invariant, key)
        _batch_invariant_LIB.impl("aten::matmul", matmul_batch_invariant, key)
        _batch_invariant_LIB.impl("aten::linear", linear_batch_invariant, key)
    else:
        # Hopper (SM90) and Blackwell (SM100): aten matmuls are not
        # overridden here; the cuBLAS workspace config below disables
        # split-k. That alone does not make cuBLAS batch invariant for
        # every shape (e.g. narrow MoE router projections), so unquantized
        # Linear layers use the Triton linear_batch_invariant on every
        # CUDA device (see #35404).
        # !ref ws +1
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
        os.environ["CUBLASLT_WORKSPACE_SIZE"] = "1"
...
# !ref common +5
_batch_invariant_LIB.impl("aten::mean.dim", mean_batch_invariant, key)
_batch_invariant_LIB.impl(
    "aten::_log_softmax", _log_softmax_batch_invariant, key
)
_batch_invariant_LIB.impl("aten::softmax", softmax_batch_invariant, key)
_batch_invariant_LIB.impl("aten::_softmax", softmax_batch_invariant, key)
# !ref bmm +5
_batch_invariant_LIB.impl(
    "aten::bmm", bmm_batch_invariant, key, allow_override=True
)
_batch_invariant_LIB.impl(
    "aten::bmm.out", bmm_out_batch_invariant, key, allow_override=True
)
reduced_precision_val = (False, False)
# !ref rpr +7
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (
    reduced_precision_val
)
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
    reduced_precision_val
)
if current_platform.is_cuda():
    torch.backends.cuda.preferred_blas_library(backend="cublaslt")
```

节选省略了函数头、XPU 分支、分块大小的设置，和 `mm` 带输出类型的两个重载。

**说明**：

- [`is_device_capability_family(80)`](#sm80) 判断主版本号是否为 8，A100（8.0）、A10（8.6）、L40S（8.9）都算；
- 这一族上[换掉四个 GEMM 入口](#gemm)，改用 Triton 写的 `matmul_persistent`。源码注释给的理由是 Ampere 上没有办法让 cuBLASLt 做到批不变；
- 其他 CUDA 架构（Hopper、Blackwell）不换 GEMM，只[把 cuBLAS 与 cuBLASLt 的 workspace 设得很小](#ws)，下一节讲为什么这样就关掉了 split-K；
- **但关掉 split-K 还不够**：有些形状上 cuBLAS 仍会随 batch 变，例如很窄的 MoE 路由投影。[#35404](https://github.com/vllm-project/vllm/pull/35404) 里，gpt-oss-20b 在 H100 上的批不变测试 32 个 prompt 全部不过。所以非量化线性层不经过 cuBLAS，直接用 Triton 的矩阵乘；
- 所有平台都换掉[两个 softmax、`_log_softmax`、`mean.dim`](#common)，以及 [`bmm`](#bmm)；
- [最后几行](#rpr)关掉 cuBLAS 在 fp16、bf16 上的低精度规约与 split-K，并让 PyTorch 优先用 cuBLASLt。

| ATen 算子 | Ampere（8.x） | Hopper、Blackwell | 替换成 |
|---|---|---|---|
| `mm`、`addmm`、`matmul`、`linear` | 替换 | 不替换：cuBLASLt + 小 workspace + 关 split-K | `matmul_persistent`（Triton） |
| `bmm` | 替换 | 替换 | `bmm_batch_invariant`（Triton） |
| `softmax`、`_softmax` | 替换 | 替换 | `_softmax_kernel`（Triton，每行一个程序）；不在最后一维时退回 `amax`、`exp`、`sum` 组合 |
| `_log_softmax` | 替换 | 替换 | 同一个 `_softmax_kernel`，`LOG=True` |
| `mean.dim` | 替换 | 替换 | `mean_kernel`（Triton，每个输出元素一个程序） |

Table: 批不变模式在 ATen 层替换的算子（vLLM v0.35.0，CUDA）

「替换」在分发器里是什么样子：PyTorch 给每个算子一个 `OperatorEntry`，按 DispatchKey 存着一串注册过的实现，新注册的插到最前面，分发表那一格指向最前面的那个。以 A100 上的 `aten::mm` 为例：

![A100 上打开批不变模式前后 aten::mm 的分发表项](/img/in-post/numerical-contracts-and-train-inference-consistency-aten-override.svg)

**说明**：

- `OperatorEntry::registerKernel`（PyTorch v2.14.0 `aten/src/ATen/core/dispatch/OperatorEntry.cpp`）对 `kernels_[key]` 做 `emplace_front`，再调用 `updateDispatchTable_`，让 `dispatchTable_` 指向最新的实现；内置实现没有被删，只是被挡在后面；
- 同一个键上已有实现时，它打印一次 `TORCH_WARN_ONCE`「Overriding a previously registered kernel for the same operator and the same dispatch key」。**worker 日志里有这一行，是确认覆盖生效的最直接证据**：它只打印一次，后面的算子被覆盖时不再提示。

> [!NOTE] 自己写 ATen 替换时的三个细节
> - **带 out 的重载也要换**：Inductor 编译出来的图调用的是 `mm.out`、`addmm.out`，只换默认的 `mm`，编译后仍走 cuBLAS；
> - **`allow_override=True`**：PyTorch 2.12 起自己也注册了一个 Triton 的 `bmm`，那一版不写这个参数会报错；
> - **`Library` 对象要一直活着**：对象析构时注册会被撤销，vLLM 把 `_batch_invariant_LIB` 存在模块级变量里。

上面那张替换表只管经过 ATen 分发的调用。模型里的非量化线性层和 LM head 在批不变模式下**不经过 ATen**，不管什么架构都直接调用 `linear_batch_invariant`，内部就是 `matmul_persistent`。所以在 Hopper 上，模型主干的矩阵乘用的也是 Triton；关 split-K 管到的是其余经过 `aten::mm` 的调用。

### 3. Hopper 上怎样关掉 split-K

split-K 要把每段的部分和先写到一块显存（workspace）里，再合并。workspace 太小，cuBLAS 就选不了需要它的算法。PyTorch v2.14.0 在 `aten/src/ATen/cuda/CublasHandlePool.cpp` 里解析这两个环境变量：

| 设置 | 解析规则 | H100 上的默认值 | 批不变模式 |
|---|---|---|---|
| `CUBLAS_WORKSPACE_CONFIG` | `:大小(KiB):个数`，总量 = 大小 × 1024 × 个数 字节 | 32 MiB | `:16:8` = 128 KiB |
| `CUBLASLT_WORKSPACE_SIZE` | 单位 KiB | 1024 KiB | 1 KiB |

Table: cuBLAS 与 cuBLASLt 的 workspace 设置（PyTorch v2.14.0）

再加上上一节的 `allow_bf16_reduced_precision_reduction = (False, False)`：元组第一项管低精度规约，第二项管 split-K，两者都关。PyTorch 据此告诉 cuBLASLt：不许用任何跨 CTA 的规约方案。

两条设置都落在同一次算法查询上：`bgemm_internal_cublaslt` 把它们写进 `cublasLtMatmulPreference`，再调用 `cublasLtMatmulAlgoGetHeuristic` 取一个算法（PyTorch v2.14.0 `CUDABlas.cpp`）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：默认配置与批不变模式下，cuBLASLt 为 bf16 矩阵乘挑算法时拿到的限制（H100，PyTorch v2.14.0）
flowchart LR
    subgraph DEF["默认配置"]
        direction TB
        D1["<b>PyTorch 的设置</b><br/>• bf16 规约选项：默认允许 split-K<br/>• CUBLASLT_WORKSPACE_SIZE 未设：1024 KiB"]
        D2["<b>cublasLtMatmulPreference</b><br/>• REDUCTION_SCHEME_MASK：不设，不限<br/>• MAX_WORKSPACE_BYTES = 1048576"]
        D3["<b>cublasLtMatmulAlgoGetHeuristic</b><br/>• 按 M、N、K 挑 1 个算法<br/>• M = 4 时可能挑中切 K 的算法"]
        D1 --> D2 --> D3
    end
    subgraph BI["批不变模式（Hopper）"]
        direction TB
        B1["<b>PyTorch 的设置</b><br/>• bf16 规约选项 = (False, False)<br/>• CUBLASLT_WORKSPACE_SIZE=1：1 KiB"]
        B2["<b>cublasLtMatmulPreference</b><br/>• REDUCTION_SCHEME_MASK = NONE<br/>• MAX_WORKSPACE_BYTES = 1024"]
        B3["<b>cublasLtMatmulAlgoGetHeuristic</b><br/>• 只在不跨 CTA 规约的算法里挑<br/>• 每个输出块由一个 CTA 沿 K 累加完"]
        B1 --> B2 --> B3
    end
    DEF ~~~ BI
    classDef fix fill:#e8f5e9,stroke:#2e7d32
    class B1,B2,B3 fix
```

**说明**：

- 「bf16 规约选项」就是 `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction`。批不变模式在 Hopper 上用了三道闸，前两道作用在同一个查询上：规约方案掩码直接排除跨 CTA 规约的算法，1 KiB 的 workspace 让需要暂存部分和的算法放不下。M 从 4 变到 300，挑出来的算法可以不同，但都不切 K；
- 第三道是 `preferred_blas_library("cublaslt")` 让 bf16 矩阵乘优先走 cuBLASLt，图里的查询就发生在这条路上；
- 1 KiB 有多小：第三章第 3 节那个 decode GEMM（M = 4，N = 6144）切 4 段，每段的部分和按 fp32 存要 4 × 6144 × 4 字节 × 4 段 = 384 KiB，比 1 KiB 大三百多倍（按部分和全部落到 workspace 估算，cuBLAS 的实际用量不公开）；
- `override_envs_for_invariance` 先把 `CUBLAS_WORKSPACE_CONFIG` 设成 `:4096:8`（PyTorch 的 `randomness.md` 为确定性 cuBLAS 推荐的值），Hopper 分支随后又改成 `:16:8`，后一次生效。Ampere 上保留 `:4096:8`；
- 这些环境变量要在第一次调用 cuBLAS 之前设好：PyTorch 解析一次后就缓存。`init_batch_invariance` 在 worker 初始化分布式环境时调用，早于加载模型。

### 4. 固定规约顺序的 Triton kernel

批不变模式自带的 kernel 有一个共同的写法：**一个输出由一个程序从头算到尾，规约沿着固定的分块顺序做，分块大小不看 batch**。

![split-K 与批不变 matmul_kernel_persistent 对同一输出元素的 K 方向累加（示意）](/img/in-post/numerical-contracts-and-train-inference-consistency-persistent-matmul.svg)

**说明**：

- `matmul_persistent` 启动 `min(NUM_SMS, tile 数)` 个程序，每个程序按 `tile_id += NUM_SMS` 轮流领取输出 tile，所以叫 persistent。bf16 没有专门调过的形状用 `BLOCK_SIZE_M = BLOCK_SIZE_N = 128`、`BLOCK_SIZE_K = 64`；
- Llama 3 8B 的 QKV 投影（N = 6144，K = 4096）在 H100 上有一组调好的参数，写在 `batch_invariant_configs.py` 里：输出 tile 的大小按 M 分 10 档，`BLOCK_SIZE_K` 却只有一个值 128；
- 一个 tile 由一个程序算完：fp32 的 `accumulator` 沿 `ki = 0 … 31` 依次 `tl.dot`，没有 workspace，也没有跨程序的合并；
- M 从 4 变成 300，输出 tile 从 16 × 64 换成 64 × 128，第 5 行和谁装在一个 tile 里变了；沿 K 的切点和先后没变。**一行的结果只取决于这一行自己的 K 循环**，所以 tile 大小可以放心按 M 调优，K 方向的块宽不行；
- 哪个程序领到哪个 tile 随 M 变，但这不影响结果：同一个 tile 不论谁算，循环都一样。

调好的参数要按本步真实的 M 去查。`torch.compile` 编译时会把查到的那一档固定进图里，换了 M 也不再重查。所以模型里有调过参数的形状时，vLLM 在批不变模式下默认不编译，改用可中断的 CUDA Graph，每个捕获尺寸各查一次（`VLLM_USE_BREAKABLE_CUDAGRAPH=0` 可以退出）。H100 上的 Llama 3 8B、Qwen3-8B 都属于这种。

逐行的算子用同一个思路，每行一个程序，分块大小写死：

| kernel | 每个程序负责 | 分块 | 规约顺序 |
|---|---|---|---|
| `_rms_norm_kernel` | 一行 | `BLOCK_SIZE = 1024` | 1024 一块，块内 `tl.sum`，块间按顺序累加，fp32 |
| `_softmax_kernel` | 一行 | `BLOCK_SIZE = 1024` | 先求最大值，再按块累加 exp，最后相除；`log_softmax` 再取 log |
| `mean_kernel` | 一个输出元素 | `BLOCK_SIZE = 1024` | 沿规约维按块累加，再除以长度 |
| `bmm_kernel` | 一个矩阵的一个 tile | 与 `matmul_persistent` 相同 | 沿 K 按块累加 |

Table: 批不变模式的逐行 kernel（vLLM v0.35.0 batch_invariant.py）

RMSNorm 走哪条路，看模型这时编不编译：

| 情形 | RMSNorm 跑的实现 | 靠什么批不变 |
|---|---|---|
| 不编译（上面说的 Llama 3 8B，或 `--enforce-eager`） | `RMSNorm.forward_cuda` 调 `rms_norm_batch_invariant`，再看带不带残差：<br/>• 不带（65 次里 1 次）：上表的 `_rms_norm_kernel`<br/>• 带（64 次）：C++ 的 `_C.fused_add_rms_norm` | • Triton 版：每行一个程序，1024 一块按顺序累加<br/>• C++ 版：`vllm_is_batch_invariant()` 把线程上限固定为 1024 |
| 编译（没有调过参数的模型） | 参考实现，由 Inductor 生成规约 kernel | `torch._inductor.config.batch_invariant`：选规约 kernel 的参数时，把行数按至少 4096 算，行数不同也得到同一组参数 |
| 直接调用 C++ 的 `_C.rms_norm` | 第三章那个 kernel | 同样把线程上限固定为 1024 |

Table: 批不变模式下 RMSNorm 的三条路径（vLLM v0.35.0，PyTorch v2.14.0）

### 5. 固定顺序的 all-reduce

第三章第 3 节里，张量并行的 all-reduce 按消息大小在四种实现之间换。批不变模式只留下 vLLM 自己的 custom all-reduce，因为它的求和顺序可以固定。用一个数跟到底：某个 token 的某一维，在 4 张卡上的部分和是 256、1、1、1。

![批不变模式下 custom all-reduce 对同一个数的求和顺序：小消息与大消息](/img/in-post/numerical-contracts-and-train-inference-consistency-fixed-allreduce.svg)

**说明**：

- 每个数都按 GPU 0、1、2、3 的先后相加，加法在 fp32 里做，最后写回 bf16 只舍入一次：256 + 1 + 1 + 1 = 259，舍入成 260。这个数排在消息的哪个位置都一样；
- 默认模式下消息到了 8 MiB 就换实现，批不变模式取消了这个上限：`should_custom_ar` 直接返回真，超过缓冲区的消息按 8 MiB 一段切开，一段一段做；
- custom all-reduce 内部有两个 kernel，小消息用一阶段的，大一些用两阶段的。以前两阶段的从本卡开始轮着加，顺序和一阶段不同；2026-11-04 的 [#57042](https://github.com/vllm-project/vllm/pull/57042) 把它也改成按 GPU 编号的先后，换 kernel 才不影响结果；
- 剩下一个缺口：消息的字节数不是 16 的倍数时 custom all-reduce 接不了，会落到 NCCL。文档写明这种情形还不支持，例如 bf16 下隐藏维度不是 8 的倍数。常见模型都满足。

### 6. 对 attention backend 的要求

attention 后端各自声明支不支持批不变：`AttentionBackend.supports_batch_invariance()` 默认返回 `False`，选择器在 `VLLM_BATCH_INVARIANT=1` 时把不支持的后端标为不可用（理由 `batch invariance not supported`）。

| 后端 | 声明支持 | 批不变模式下的改动 |
|---|---|---|
| `FLASH_ATTN` | 是 | `num_splits` 固定为 1；关掉 AOT 调度（源码注释：调度随 `max_seqlen_q/k` 变）；Blackwell 上不能用 FA4，退到 FA2（FA4 的调度启发式依赖 batch 形状） |
| `TRITON_ATTN` | 是 | 只用 2D kernel，不切分 KV |
| `FLEX_ATTENTION` | 是 | `BLOCK_M`、`BLOCK_N` 默认 16，`IS_DIVISIBLE=False` |
| `FLASH_ATTN_MLA`、`TRITON_MLA` | 是 | MLA 模型用 |
| `FLASHINFER` | 否 | 没有声明 `supports_batch_invariance`；测试注释写着因 CTA 大小问题暂时禁用（FlashInfer issue #2424） |

Table: 各 attention 后端对批不变模式的支持（vLLM v0.35.0）

要求归结为一条：**KV 方向的规约不能切分，或者切分方式必须固定**。FlashAttention 和 Triton 都选了不切；FlexAttention 选了固定 tile 大小。

### 7. 代价

vLLM v0.35.0 的文档只写了定性的一句：打开批不变模式可能影响性能，这是为了可复现有意做的取舍。源码里没有基准数字。从上面的改动能数出代价落在哪：

| 改动 | 失去的东西 | 影响最大的场景 |
|---|---|---|
| 不切分 KV（`num_splits=1`、只用 2D kernel） | decode 时请求少、上下文长，CTA 填不满 SM | 小 batch、长上下文的 decode |
| GEMM 不用 split-K；非量化线性层改用 Triton persistent matmul，部分形状还放弃 `torch.compile` | cuBLAS 按形状挑的最快算法；编译期的融合 | decode 的小 M GEMM |
| 只用 custom all-reduce，不融合 all-reduce 与 RMSNorm | 小消息上的 FlashInfer、大消息上的对称内存与 NCCL | 张量并行 |
| FlashInfer、FA4 不可用 | 这些后端在各自场景上的优势 | Blackwell |
| fused MoE 不读调优配置 | 按 GPU 型号调好的分块参数 | MoE 模型 |

Table: 批不变模式的代价落在哪里（按 vLLM v0.35.0 源码整理，定性）

公开的数字来自 torchtitan v0.5.0 的 `torchtitan/rl/BITWISE_PARITY.md`：dense Qwen3-8B、8 张 H100、训练器和推理引擎都是张量并行 2、推理侧开 CUDA Graph，只切换批不变开关，30 步取中位数。它测的是 TitanRL 的完整批不变配置（`batch_invariant_ops` 的替换、`num_splits=1`，加上关掉 TF32 与低精度规约），不是单独的 vLLM：

| 指标（中位数） | 不开批不变 | 开批不变 | 倍数 |
|---|---:|---:|---:|
| 每步墙钟时间 | 136.4 s | 133.6 s | 约 1.0 |
| 推理侧每 token 延迟（[ITL](# "tip: Inter-Token Latency：生成相邻两个 token 之间的时间。")） | 9.6 ms | 22.8 ms | 慢 2.4 倍 |
| 推理侧 decode 时间 | 177 ms | 460 ms | 慢 2.6 倍 |
| 训练器前向 + 反向吞吐 | 370 tok/s | 127 tok/s | 慢 2.9 倍 |
| logprob 差的最大值 | 1.56 | 0 | 逐位相同 |

Table: torchtitan v0.5.0 文档给出的批不变模式代价（Qwen3-8B，8 张 H100，Search-R1 任务）

**说明**：

- 纯计算慢了 2.4 到 2.9 倍；
- 每步墙钟时间几乎不变，因为这个任务的一步主要花在多轮 rollout 的编排、检索的往返和等待最慢的 rollout 上，计算的变慢被掩盖了。文档也写明，换成计算占主导的负载，2.5 倍左右的变慢会体现在墙钟时间上；
- 换来的是 logprob 差从最大 1.56 降到每一步都是 0。1.56 代回第二章第 3 节的重要性比，是 exp(1.56) ≈ 4.76 倍，这还是没有路由翻转的 dense 模型。

### 8. 练习：用 vLLM 对比单独跑与成批跑

需要一块 compute capability 8.0 以上的 NVIDIA GPU 和 vLLM v0.35.0。分别用 `0` 和 `1` 作为参数各跑一次，比较输出的 token 是否相同、逐 token logprob 的最大差。

```python title="单独跑与混在 64 个请求里跑的 logprob 对比"
import os
import sys

os.environ["VLLM_BATCH_INVARIANT"] = sys.argv[1]  # "0" 或 "1"

from vllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen3-1.7B", max_num_seqs=64)
sp = SamplingParams(temperature=0.0, max_tokens=64, logprobs=1)

needle = "Explain why floating-point addition is not associative."
others = [f"Write a short poem about the number {i}." for i in range(63)]

# !ref alone
alone = llm.generate([needle], sp)[0].outputs[0]
# !ref mixed
mixed = llm.generate(others[:31] + [needle] + others[31:], sp)[31].outputs[0]

def token_logprobs(out):
    return [step[t].logprob for step, t in zip(out.logprobs, out.token_ids)]

a, b = token_logprobs(alone), token_logprobs(mixed)
n = min(len(a), len(b))
print("tokens identical:", alone.token_ids == mixed.token_ids)
print("max |delta logprob|:", max(abs(x - y) for x, y in zip(a[:n], b[:n])))
```

**说明**：

- [第一次](#alone)只发这一个 prompt，[第二次](#mixed)把它放在 64 个 prompt 的中间；
- 环境变量必须在 `import vllm` 之前设好：`vllm.envs` 在读取时取值，worker 进程从父进程继承环境变量。

## 七、一致性的分级

> **每一级一致性要付出什么，框架默认承诺到哪一级，谁来签字？[^q4]**

### 1. 四级一致性与各自的代价

把前面几章的结论按从强到弱排开：

| 级别 | 含义 | 需要什么 | 代价 | 例子 |
|---|---|---|---|---|
| 逐位相同（跨实现） | 训练器与推理引擎，同一输入逐位相同 | 两边逐算子用同一个 kernel，且都批不变；精度设置一致；并行度相同 | 推理侧放弃引擎自己的融合 kernel；计算慢 2.4 到 2.9 倍（torchtitan 文档的一组数据）；不支持序列并行 | TitanRL 的批不变配置 |
| 同实现批不变 | 同一个引擎里，结果与 batch 组成无关 | `VLLM_BATCH_INVARIANT=1`，所有用到的后端都声明支持 | 不切 K、不切 KV；all-reduce 只用一种实现；部分后端不可用；vLLM 没有公布数字 | vLLM 的批不变模式 |
| 容忍度内 | 每个算子和参考实现差在按数据类型的容忍度内 | 参考实现、容忍度表、自动比对的测试 | 几乎为零：kernel 可以按形状自由选规约方式 | vLLM 的 `tests/kernels/`，引擎默认 |
| 分布一致 | 输出的分布或下游指标一致，单次输出可以不同 | 评测集、阈值 | 评测的算力与时间；单次结果不可比 | 量化模型的 GSM8K 阈值；`flashinfer_sample` 只保证和参考采样「统计上等价」 |

Table: 四级一致性：含义、条件与代价

**说明**：

- 上一级包含下一级：跨实现逐位相同的两边必然各自批不变，批不变的引擎每个算子仍要在容忍度内；
- 确定性（同一 batch 跑两次相同）不在这张表里单列：它是批不变的前提，推理前向通常已经满足，训练反向要靠 `torch.use_deterministic_algorithms` 一类开关；
- 精度格式不同的两边（第五章）最多只能做到分布一致。

**框架默认承诺的是容忍度级**。PyTorch 的 `numerical_accuracy.md` 明说不保证批量计算和逐个计算逐位相同，也不保证跨版本、跨平台逐位相同；vLLM 的算子测试按容忍度比对参考实现，整模型的正确性用评测阈值验收，批不变模式是可选的 beta 功能。

### 2. 结果对不上时的判别顺序

把第三到第五章的判别方法串起来：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：结果对不上时的判别顺序
flowchart TB
    S["<b>两份结果对不上</b><br/>• 两次推理，或训练器与推理引擎"]
    Q1{"同一个 batch 跑两次相同吗"}
    A1["<b>确定性问题</b><br/>• 找 atomic 加法<br/>• 打开确定性开关"]
    Q2{"打开批不变模式后，单独跑与成批跑相同吗"}
    Q5{"默认模式下的差在容忍度内吗"}
    A2["<b>第一种：随 batch 组成变</b><br/>• 默认契约允许，不是 bug<br/>• 需要时打开批不变模式"]
    A7["<b>某种 batch 形状下的 bug</b><br/>• 批不变模式只是换走了出错的 kernel<br/>• 固定这种形状，逐层比对"]
    A3["<b>批不变模式的缺口</b><br/>• 有算子未被覆盖<br/>• 这是 bug"]
    F1["<b>先去掉 batch 的影响</b><br/>• 两边用同样的 batch 形状和并行度<br/>• 或者两边都打开批不变模式"]
    Q3{"两边的精度格式相同吗"}
    A4["<b>第三种：精度格式</b><br/>• 看误差均值是否偏离 0<br/>• 用分布级指标验收"]
    Q4{"两边各自都在高精度参考的容忍度内吗"}
    A5["<b>第二种：实现不同</b><br/>• 规约顺序的噪声，不是 bug<br/>• 要逐位相同就逐算子对齐"]
    A6["<b>超出容忍度的一边有 bug</b><br/>• 逐层比对找第一个出差的算子"]
    S --> Q1
    Q1 -- "不相同" --> A1
    Q1 -- "相同，比较的是同一个引擎" --> Q2
    Q1 -- "相同，比较的是两个实现" --> F1
    F1 -- "仍不同" --> Q3
    Q2 -- "相同" --> Q5
    Q5 -- "是" --> A2
    Q5 -- "否" --> A7
    Q2 -- "仍不同" --> A3
    Q3 -- "不同" --> A4
    Q3 -- "相同" --> Q4
    Q4 -- "是" --> A5
    Q4 -- "否" --> A6
```

**说明**：

- 回到开头的第一个例子：同一个 prompt 单独跑和混在 64 个请求里跑，走中间那条线。默认配置下输出不同、差在容忍度内，是第一种不一致，不是 bug；差得超出容忍度，或者打开批不变模式后仍然不同，才是 bug；
- 回到第二个例子：训练器和推理引擎是两个实现，走右边那条线。先让两边的 batch 形状一致，免得把第一种不一致算进来；再确认两边都是 bf16（否则是第三种）；最后各自和高精度参考比；
- 第四章第 4 节那个 4 层小模型从头走一遍：同一个输入在 CPU 上跑两次逐位相同；比较的是训练侧与推理侧两个实现，走右边；两边喂的是同一个输入，batch 形状一样；两边都是 bf16；逐模块回放后推理侧的 `layers.2.norm` 是容差的 2.303 倍。结论落在最右下角：推理侧这个模块有 bug，去读它的累加精度。

### 3. 谁定标准、谁签字

每一级一致性都要有人写下标准、有人验收。vLLM 和 torchtitan 里，这些标准都写成了具体的文件：

| 级别 | 谁定标准 | 标准写在哪 | 谁验收 |
|---|---|---|---|
| 容忍度内 | 算子的维护者；要放宽由 kernel 作者提出、写明理由 | `tests/kernels/allclose_default.py` 的默认值；各测试里单独写的 atol、rtol | CI 里的 `tests/kernels/`，拿新 kernel 和参考实现比 |
| 同实现批不变 | 引擎的维护者 | `batch_invariant.py`；各后端的 `supports_batch_invariance` | `tests/v1/determinism/` 的逐位测试 |
| 逐位相同（跨实现） | 用到它的 RL 系统负责人 | torchtitan 的 `rl/BITWISE_PARITY.md` 与批不变配置 | 每一步记录的 logprob 差，要求为 0 |
| 分布一致 | 模型与评测的负责人 | `tests/evals/gsm8k/configs/*.yaml` 的阈值；调用处的文档字符串 | 评测任务 |

Table: 各级一致性由谁定标准、写在哪、由谁验收（vLLM v0.35.0 与 torchtitan v0.5.0）

**说明**：

- **要哪一级，由结果的使用者决定**，不由 kernel 作者决定：在线服务通常接受容忍度级；需要复现线上问题、做 A/B 对比的场景要批不变；在策略上调试 RL 正确性要跨实现逐位相同；量化上线看分布级的指标；
- **签字落在测试上**：每一级的标准都落成了一个会失败的检查（容忍度比对、逐位比对、logprob 差为 0、评测阈值）。标准只写在文档里、没有对应的检查，就没有人真正签过字；
- 放宽标准要留痕：理由要和数字写在一起（[第五章第 1.6 节](#16-放宽容忍度理由和数字写在一起)）。悄悄改大一个阈值，等于绕过了签字。

两个按这张表做决定的例子：

| 输入条件 | 套准则 | 结论 |
|---|---|---|
| 一个 dense 模型的在线对话服务，用户报告「同一个问题问两次，回答从中间开始不一样」，采样温度 0 | 结果的使用者是终端用户，契约是「回答合理」；第三章的判别：打开批不变模式后差异消失，原来的 logprob 差也在容忍度内；批不变要付的代价落在小 batch 长上下文的 decode，正是对话服务的主要负载 | 停在容忍度级，不打开批不变模式；在文档里写明「贪心解码不保证跨 batch 逐 token 相同」 |
| MoE 模型的 RL 训练，奖励曲线在第 300 步后发散，怀疑训推 logprob 不一致 | 结果的使用者是策略梯度，ρ 偏离 1 直接进梯度；MoE 路由翻转让单个 token 的 logprob 差到 1 以上（第二章第 3 节、第四章第 3 节）；先打开跨实现逐位相同的配置复现一次 | 调试期用跨实现逐位相同，确认 logprob 差为 0 后发散是否还在；问题排除后按计算慢 2.4 到 2.9 倍的代价决定正式训练是否保留 |

Table: 选一致性级别的两个决策例子

> [!NOTE] Java 经验参照：并行流求和与 BigDecimal
>
> Java 工程师见过同样的事：`DoubleStream` 的并行 `reduce(0.0, Double::sum)` 把数组切给 ForkJoinPool 的多个线程各自求和再合并，切法随线程数和数组长度变，结果可能和顺序求和差在末几位；对账系统因此改用 `BigDecimal`，用性能换精确。
>
> 对得上的地方：切法决定求和顺序，顺序决定末位，这和 split-K、线程数决定规约顺序是同一件事。对不上的地方：`BigDecimal` 是换一种精确的数据类型，GPU 上没有这个选项，bf16 和 fp32 就是格式本身。批不变模式的做法是保留浮点格式、固定切法，相当于让并行流不论多少线程都按同一种方式切分和合并。

## 八、本文小结

1. **根源是浮点加法不满足结合律**：同一行数换一种分段求和，结果就不同，三个结果没有哪个「更对」。规约在矩阵乘的 K 方向、RMSNorm 的平方和、attention 对 KV 的求和、张量并行的 all-reduce 里都有。
2. **第一种不一致：同一实现随 batch 组成换规约顺序**。`rms_norm` 按 token 数换线程数，Triton attention 在请求少时切 KV，cuBLAS 按形状决定切不切 K，all-reduce 按消息大小换实现。判别方法：单独跑与成批跑对比，再打开批不变模式。仍有差异就是 bug；差异消失只说明它随 batch 变，还要看原来的差有没有超出容忍度，超出的仍是 bug。
3. **第二种不一致：不同实现各有各的顺序**。provider 之间、编译与不编译之间、训练器与推理引擎之间都是。两边各自批不变还不够，要逐位相同，就得逐算子用同一个 kernel。判别分两步：先逐层导出，看差异从哪里变大；再把同一份输入喂给两边的同名模块，各自和 fp64 比，超出容忍度的那个有 bug。MoE 还要比路由。
4. **第三种不一致：精度格式与量化**。容忍度跟着格式走：低精度格式允许差一两格。给新算子定容忍度分三步：算舍入次数、和更精确的参考实测、故意写错看测试会不会失败；放宽时把理由和数字写在一起。量化误差有方向，平均下来不为 0，批不变模式对它不起作用，要用准确率这类整体指标验收。
5. **vLLM 的批不变模式**把每一处求和的顺序固定住：线性层和 LM head 换成 Triton 的矩阵乘，输出块的大小可以变，沿 K 累加的切法不变；attention 不切 KV；all-reduce 只用一种实现，按 GPU 编号的先后相加。代价是推理侧慢两倍多（torchtitan 文档的一组数据）。
6. **「结果对不对」是一张分级的契约**：跨实现逐位相同、同实现批不变、容忍度内、分布一致，每升一级都要用性能换。框架默认只承诺容忍度级；要哪一级由结果的使用者决定，每一级的标准都要落成一个会失败的检查。

## 九、自测

1. 一行 8 个数 `[256, 1, 1, 1, 1, 1, 1, 1]` 用 bf16 累加，分 4 段（每段两个数）先段内求和、再按段的顺序合并，结果是多少？不分段从左到右累加呢？

   <details markdown="1"><summary>答案</summary>
   分 4 段：段内和 256、2、2、2（256 + 1 = 257 舍入回 256），合并 256 + 2 + 2 + 2 = 262。不分段：7 次 256 + 1 都舍入回 256，结果 256。精确和 263，bf16 的最近可表示值是 264。
   </details>

2. vLLM v0.35.0 不开批不变模式时，`rms_norm` 的 CUDA kernel（Llama 3 8B，hidden 4096，bf16）在一步有 300 个 token 和只有 1 个 token 时，各用多少线程的 block？为什么这会让同一个 token 的输出不同？

   <details markdown="1"><summary>答案</summary>
   300 个 token（≥ 256）时上限 256，block 是 min(4096 / 8, 256) = 256 个线程，每个线程读 16 个平方；1 个 token 时上限 1024，block 是 min(512, 1024) = 512 个线程，每个线程读 8 个。线程数变了，每个线程负责的元素和 `BlockReduce` 合并的部分和个数都变了，同一行的平方和按不同顺序累加，末位可以不同。批不变模式把上限固定为 1024，hidden 4096 时恒为 512 个线程。
   </details>

3. 一个只有 1 个请求的纯 decode batch，和一个含 1 个 300 token prefill 的 batch，vLLM 的 Triton attention 后端（Llama 3 8B，8 个 KV 头，不开 CUDA Graph）各走 2D 还是 3D kernel？

   <details markdown="1"><summary>答案</summary>
   阈值是 128 // 8 = 16。只有 1 个请求、全是 decode：`max_seqlen_q = 1`、`num_seqs = 1 ≤ 16`，走 3D，把 KV 切成 16 段。含 300 token 的 prefill：`max_seqlen_q = 300 > 8`，走 2D。同一个 decode 请求在两种 batch 里的 KV 求和顺序不同。批不变模式下一律 2D。
   </details>

4. 在 H100 上打开 `VLLM_BATCH_INVARIANT=1` 后，`aten::mm` 被替换了吗？模型里非量化的 QKV 投影走的是 cuBLAS 还是别的？

   <details markdown="1"><summary>答案</summary>
   `aten::mm` 没有被替换：只有主版本号为 8 的 Ampere 一族才替换 `mm`、`addmm`、`matmul`、`linear`，Hopper 上靠 `CUBLAS_WORKSPACE_CONFIG=:16:8`、`CUBLASLT_WORKSPACE_SIZE=1` 和 `(False, False)` 的规约设置关掉 split-K。但 QKV 投影走的不是 cuBLAS：非量化线性层的 `apply` 在批不变模式下直接调用 `linear_batch_invariant`，也就是 Triton 的 `matmul_persistent`，不经过 ATen：关掉 split-K 以后，cuBLAS 在有些形状上仍会随 batch 变。
   </details>

5. 训练器和推理引擎都打开了各自的批不变模式、都用 bf16，logprob 仍然不同。这是 bug 吗？要做到逐位相同，最少要改什么？

   <details markdown="1"><summary>答案</summary>
   不一定是 bug。批不变只保证每一边不随 batch 变，两边的 kernel 仍不同（例如 logprob：torchtitan 用 `-F.cross_entropy`，vLLM 用 `_topk_log_softmax_kernel`），规约顺序不同。各自和高精度参考比都在容忍度内，就不是 bug。要逐位相同，需要两边逐算子用同一个 kernel：TitanRL 统一了模型定义，共用 `batch_invariant_ops` 的 GEMM 与 softmax、`num_splits=1`、相同的 NCCL 设置，再把推理侧的 attention 和 logprob 计算换成和训练器一致的实现，两边并行度相同。
   </details>

6. 一个 FP8 量化模型和它的 bf16 原版，逐 token 的 logprob 差的均值明显偏离 0。打开批不变模式能消除吗？vLLM 用什么验收这类模型？

   <details markdown="1"><summary>答案</summary>
   不能。批不变模式只固定规约顺序，FP8 的权重本身就是另一组数，误差有方向，所以均值偏离 0。vLLM 用分布级的指标验收：`tests/evals/gsm8k/configs/` 给每个量化模型写一个准确率阈值，例如 `Qwen3-0.6B-FP8.yaml` 是 0.375，跑 1319 道题，要求准确率不低于阈值减去容差（默认 0.08）。
   </details>

7. 一个新的 `log_softmax` kernel 输出 fp32，词表 128256。拿它和 PyTorch 的 fp32 `log_softmax` 用 float32 默认容差（atol 1e-5、rtol 1.3e-6）比，有几十万个元素不过；和 fp64 的 `log_softmax` 比，全部通过，最大误差 2.15e-6。kernel 有 bug 吗？该怎么定容差？

   <details markdown="1"><summary>答案</summary>
   没有 bug。fp32 参考自己离 fp64 就有 4.75e-5（Intel Mac、PyTorch 2.2.2 CPU 的实测），比 kernel 的误差大 20 倍，比较里混进了参考的误差。两个办法：参考改在 fp64 里算，用默认容差；或者保留 fp32 参考，把 float32 放宽到 atol 1e-4、rtol 0（kernel 与 fp32 参考的实测最大差 4.96e-5，留 2 倍余量），并确认 bf16 累加、bf16 输出这类 bug 的 1e-1 级误差仍会失败，放宽写在测试里并注明理由。logsumexp 的误差会变成 logprob 的绝对误差，所以主要调 atol。
   </details>

8. 训练侧和推理侧各跑同一个输入，逐层导出后发现第 0 层的 RMSNorm 输出就差 1.56e-2，第 2 层的 RMSNorm 跳到 1.41e-1。bug 在第 0 层吗？怎样确认在哪？

   <details markdown="1"><summary>答案</summary>
   不能下结论。第 0 层的 1.56e-2 是 bf16 在 1 到 2 之间两格，两边舍入位置不同就会有；端到端比较里，每层的差还会传给下一层。要把训练侧记录的每个模块的输入同时喂给两边的同名模块和 fp64 副本，各自算误差 / 容差：第四章第 4 节的实跑里，只有推理侧的 `layers.2.norm` 是 2.303 倍，其他都在 0.5 以下，bug 在推理侧第 2 层的 RMSNorm（平方和用 bf16 累加）。
   </details>

9. 一个 kernel 在成批跑时，某个 token 的 logprob 和单独跑差 0.8，打开 `VLLM_BATCH_INVARIANT=1` 后差变成 0。能不能说「这是正常的批相关差异，不是 bug」？

   <details markdown="1"><summary>答案</summary>
   不能。差异消失只说明它随 batch 形状变。批不变模式会换掉一批 kernel，只在某种 batch 形状下出错的 kernel 也会被一起换走。dense 模型上规约顺序带来的 logprob 差通常在 1e-4 到 1e-3，0.8 大了三个数量级：先查是不是 MoE 路由翻转，不是的话就固定这种 batch 形状，关掉批不变模式，按第四章第 4 节逐模块和 fp64 比，找出超出容差的那个。
   </details>

## 十、附录：给 log_softmax 定容忍度的脚本

第五章第 1.5 节的数字来自这个脚本。它按 1024 个词一块求指数和，和第四章第 2 节里推理引擎那一侧的做法相同；再和 fp64、fp32 两种参考各比一次，并放进两个故意写错的版本。

```python title="为 log_softmax 定容差：实测误差、两种参考、两个注入的 bug（PyTorch，CPU）"
import torch

torch.manual_seed(0)
V, R, B = 128256, 64, 1024
logits = (torch.randn(R, V) * 4).to(torch.bfloat16)


def blockwise_log_softmax(x, acc_dtype=torch.float32):
    x = x.float()
    m = torch.full((x.shape[0],), float("-inf"))
    s = torch.zeros(x.shape[0], dtype=acc_dtype)
    for j in range(0, x.shape[1], B):
        blk = x[:, j:j + B]
        m_new = torch.maximum(m, blk.max(-1).values)
        # !ref merge +2
        s = (s.float() * torch.exp(m - m_new)).to(acc_dtype)
        s = s + torch.exp(blk - m_new[:, None]).sum(-1).to(acc_dtype)
        m = m_new
    return x - m[:, None] - torch.log(s.float())[:, None]


# !ref refs +1
ref64 = torch.log_softmax(logits.double(), -1)
ref32 = torch.log_softmax(logits.float(), -1)
cands = {
    "kernel": blockwise_log_softmax(logits),
    # !ref bugs +1
    "bug_bf16_sum": blockwise_log_softmax(logits, torch.bfloat16),
    "bug_bf16_out": blockwise_log_softmax(logits).bfloat16().float(),
}

print("max |err| vs fp64: torch fp32 %.2e" % (ref32.double() - ref64).abs().max())
for name, a in cands.items():
    print("max |err| vs fp64: %s %.2e" % (name, (a.double() - ref64).abs().max()))
print("max |kernel - torch fp32| %.2e" % (cands["kernel"] - ref32).abs().max())


def n_out(a, ref, atol, rtol):
    d = (a.double() - ref.double()).abs()
    return int((d > atol + rtol * ref.double().abs()).sum())


# !ref judge
for ref_name, ref in (("fp64", ref64), ("fp32", ref32)):
    for atol, rtol in ((1e-5, 1.3e-6), (1e-4, 0.0)):
        row = [n_out(a, ref, atol, rtol) for a in cands.values()]
        print(f"ref {ref_name} atol={atol:g} rtol={rtol:g}: out of {R * V} ->", row)
```

**说明**：

- [逐块合并](#merge)：新块的最大值更大时，先把旧的和乘 $$e^{m - m_{new}}$$ 再加新块，和第三章第 2 节 split-KV 的合并是同一个公式；
- [两个参考](#refs)：fp64 的 `log_softmax` 当真值，fp32 的 `log_softmax` 是测试里常用的参考：和 kernel 同一种数据类型；
- [两个 bug](#bugs)：累加器用 bf16，输出存成 bf16；
- [判定](#judge)按 `assert_close` 的公式数超出的元素个数，三个数依次是 kernel、bf16 累加、bf16 输出。

在一台 Intel Mac（PyTorch 2.2.2，CPU）上的输出：

```text
max |err| vs fp64: torch fp32 4.75e-05
max |err| vs fp64: kernel 2.15e-06
max |err| vs fp64: bug_bf16_sum 9.90e-02
max |err| vs fp64: bug_bf16_out 1.25e-01
max |kernel - torch fp32| 4.96e-05
ref fp64 atol=1e-05 rtol=1.3e-06: out of 8208384 -> [0, 8208384, 8208296]
ref fp64 atol=0.0001 rtol=0: out of 8208384 -> [0, 8208384, 8207319]
ref fp32 atol=1e-05 rtol=1.3e-06: out of 8208384 -> [392262, 8208384, 8208240]
ref fp32 atol=0.0001 rtol=0: out of 8208384 -> [0, 8208384, 8207223]
```

[^q0]: 默认配置下不是 bug。vLLM 默认只承诺容忍度级的一致：`rms_norm` 的 CUDA kernel 按 token 数选线程上限 1024 或 256（hidden 4096 时实际 512 或 256 个线程），Triton attention 在请求少、每个请求的 query 都很短（例如全是 decode）时把 KV 切成 16 段，cuBLAS 按形状选不选 split-K，同一个请求的同一行在不同 batch 里按不同顺序规约，末位不同；两个候选 token 的 logit 足够接近时，贪心解码的 argmax 会翻转，之后的输出全部分叉。vLLM 自己的测试 `test_logprobs_without_batch_invariance_should_fail` 要求默认模式下出现这种差异。差得超出容忍度，或者打开 `VLLM_BATCH_INVARIANT=1` 后仍然不同，才是 bug。详见[第三章](#三同一实现不同-batch-组成)。

[^q1]: 按顺序排除三种来源。先固定 batch 组成（或两边都打开批不变模式），排除随 batch 变的差异；再确认两边的精度格式相同，FP8 对 bf16 这类差异有方向、均值不为 0，只能按分布级指标验收；剩下的是实现不同：让两边各自和 fp32 或 fp64 的参考比，都在数据类型的容忍度内就是规约顺序的噪声，超出的一边有 bug，用逐层导出激活找第一个出差的算子。要不要修取决于用途：dense 模型上规约顺序带来的逐 token 差在 1e-4 到 1e-3，RL 可以用重算或截断的重要性采样处理；需要逐位相同时，只能让两边逐算子用同一个 kernel。详见[第四章](#四不同实现之间)、[第五章](#五精度格式与量化)。

[^q2]: 因为批不变只保证每一边内部不随 batch 组成变，两边用的仍是不同的 kernel，规约顺序本来就不同。torchtitan v0.5.0 与 vLLM v0.35.0 之间：RMSNorm 一边是 ATen 的 `_fused_rms_norm`、一边是 Inductor 生成的 kernel；logprob 一边是 `-F.cross_entropy`、一边是 Triton 的 `_topk_log_softmax_kernel`；attention 一边是 cuDNN 或 FlashAttention 的 varlen、一边是 vLLM 维护的 FlashAttention 分支。TitanRL 的做法是统一模型定义，两边共用同一组批不变 kernel，再把推理侧的 attention 和 logprob 计算换成和训练器相同的实现，并要求两边张量并行度相同。详见[第四章](#四不同实现之间)。

[^q3]: 因为关掉 split-K 还不够。Hopper 上 vLLM 把 `CUBLASLT_WORKSPACE_SIZE` 设成 1 KiB、并以 `(False, False)` 关掉低精度规约与 split-K，cuBLASLt 就选不了跨 CTA 规约的算法；但有些形状（例如很窄的 MoE 路由投影）上，cuBLAS 的结果仍会随 batch 变，gpt-oss-20b 的批不变测试因此全部不过（#35404）。所以非量化线性层和 LM head 不经过 ATen，在所有 CUDA 架构上都直接调用 `linear_batch_invariant`，即 Triton 的 persistent matmul：输出 tile 的大小可以按 M 换，沿 K 的块宽和先后固定。Ampere 上连关 split-K 都靠不住，所以把经过 ATen 的 `mm`、`addmm`、`matmul`、`linear` 也一起换掉。两种架构都替换 `bmm`、`softmax`、`_softmax`、`_log_softmax`、`mean.dim`。详见[第六章](#六vllm-的批不变模式)。

[^q4]: 四级：跨实现逐位相同，要两边逐算子用同一个 kernel 且都批不变，torchtitan 文档给的一组数据是计算慢 2.4 到 2.9 倍；同实现批不变，要不切 K、不切 KV、all-reduce 只用一种实现、部分后端不可用，vLLM 没有公布数字；容忍度内，几乎没有性能代价；分布一致，代价是评测的算力与时间。框架默认只承诺容忍度级（PyTorch 明说不保证批量与逐个计算逐位相同，vLLM 的算子按容忍度比对参考实现、整模型按评测阈值验收）。要哪一级由结果的使用者决定；签字的是落成检查的标准：`tests/kernels/` 按容忍度的比对、`tests/v1/determinism/` 的逐位测试、logprob 差为 0 的记录、评测阈值。详见[第七章](#七一致性的分级)。
