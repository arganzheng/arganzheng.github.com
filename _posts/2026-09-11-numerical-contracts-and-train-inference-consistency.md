---
layout: post
series: operator-engineering
title: "算子工程（09）：数值契约与训推一致"
subtitle: "Numerical Contracts and Train-Inference Consistency: Reduction Order, Batch Invariance and Levels of Agreement"
tags: [Operator, Kernel, vLLM, PyTorch, Numerics, RL, AI-Infra]
catalog: true
---

[《一个算子的构成》](/anatomy-of-an-operator.html)把「什么样的输出算对」写进了契约：一段参考实现，加一张按数据类型分档的容忍度表，新 provider 的输出和参考实现差在容忍度内就算对。这个标准管的是**一个算子、一组输入**。到了整个模型、整条服务链路上，「对不对」会以另外几种样子出现：

- 同一个 prompt，用[贪心解码](# "tip: greedy decoding：每一步都取概率最大的那个 token，不做随机采样。同一个模型、同一个输入，理论上每次输出都一样。")单独发给 vLLM，和混在 64 个请求里一起发，输出从某个 token 开始不一样了；
- [RL](# "tip: Reinforcement Learning，强化学习。这里指 LLM 的 RL 后训练：推理引擎生成回答（rollout），训练器按奖励更新权重。")后训练里，推理引擎生成回答时记下的 [logprob](# "tip: log probability：模型给某个 token 的概率取对数。RL 用它算新旧策略的概率比。")，和训练器用同一份权重重算出来的不一样；
- 换上 [FP8](# "tip: 8 位浮点格式：每个参数 1 字节，显存占用约为 bf16 的一半，精度略有损失。") 权重的模型，逐 token 的输出和 bf16 版本对不上，评测分数也跟着变。

vLLM v0.28.0 自己的测试把第一种现象写成了断言：`tests/v1/determinism/test_batch_invariance.py` 里的 `test_logprobs_without_batch_invariance_should_fail` 关掉批不变模式，同一组 prompt 单独跑一遍、成批跑一遍，**要求**两边的 logprob 出现差异，没有差异反而算测试失败。本文的核心问题是：

> **同一个请求单独跑和混在 64 个请求里跑，输出 token 不同，是不是 bug？[^q0] 推理引擎和训练器用同一份权重算出的 logprob 对不上，怎样判断差在哪、要不要修？[^q1]**

> **「结果对不对」没有一个绝对的标准，只有一张分级的契约：逐位相同、批不变、容忍度内、分布一致。每升一级都要拿性能去换；用哪一级、由谁签字，也是契约的一部分。**

## 一、总览

本文按**不一致从哪里来**来组织。第二章先用一行 8 个数把根源讲清：浮点加法不满足结合律，规约的顺序一变，和就变。第三到第五章是三种不一致，顺序变化的原因各不相同：同一个实现随 batch 组成换顺序，两个实现各用各的顺序，精度格式改变每一步的舍入。第六章看 vLLM 的批不变模式怎样消除第一种；第七章把四级一致性和各自的代价放在一起，回答谁来定标准、谁签字。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从规约顺序到三种不一致，再到批不变模式与一致性的分级
flowchart TB
    C2["<b>规约顺序（第二章）</b><br/>• 浮点加法不满足结合律<br/>• 分段、线程数、切分 KV、all-reduce 决定顺序"]
    subgraph GK["三种不一致（第三到五章）"]
        direction TB
        C3["<b>同一实现、不同 batch（第三章）</b><br/>• rms_norm 线程数、attention 切分、split-K<br/>• 判别：单独跑与成批跑"]
        C4["<b>不同实现之间（第四章）</b><br/>• provider 之间、编译与不编译<br/>• 训练器与推理引擎的 logprob"]
        C5["<b>精度格式与量化（第五章）</b><br/>• 容忍度按数据类型分档<br/>• 量化误差有方向"]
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
- **不一致 ③ 精度格式与量化**：格式改变每一步的舍入，容忍度按数据类型分档，量化误差有方向（[第五章](#五精度格式与量化)）。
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
| 五 | 精度格式与量化 | 容忍度表<br/>量化误差有方向<br/>判别 |
| 六 | vLLM 的批不变模式 | 打开之后做了什么<br/>ATen 层替换的算子<br/>Hopper 上怎样关掉 split-K<br/>固定顺序的 Triton kernel<br/>对 attention backend 的要求<br/>代价<br/>练习 |
| 七 | 一致性的分级 | 四级一致性与代价<br/>判别顺序<br/>谁定标准、谁签字 |
| 八 | 本文小结 |  |
| 九 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、规约顺序：同一行数的三种和

[规约](# "tip: reduction：把一组数合成一个数的运算，比如求和、求最大值。矩阵乘里每个输出元素都是一次长度为 K 的求和。")是 LLM 推理里最常见的计算：矩阵乘的每个输出元素是一次长度为 K 的求和，RMSNorm 要求一行的平方和，softmax 要求一行的指数和，张量并行的 all-reduce 要把几张卡上的部分和加起来。这一章用一行数说明，同一次求和换个顺序，结果为什么会变。

### 1. 浮点加法不满足结合律

取一行 8 个数：`x0 = 256`，`x1` 到 `x7` 都是 1，精确和是 263。为了能手算，累加用 [bf16](# "tip: bfloat16：1 位符号、8 位指数、7 位显式尾数的 16 位浮点格式，范围和 fp32 一样，精度低得多。LLM 推理和训练的默认数据类型。")：它的有效位只有 8 位，在 256 到 512 之间只能表示偶数。每做一次加法都要舍入回 bf16，规则是舍入到最近的可表示值，正好在两个值中间时取尾数为偶数的那个：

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

前四行有一个共同点：**拆法是按整个 batch 的形状选的，而不是按某一行选的**。同一个请求的同一行，在 batch 1 里和在 batch 64 里走的是不同的拆法。PyTorch v2.14.0 的文档 `docs/source/notes/numerical_accuracy.md` 写得很直接：对一个 3 维张量做批量矩阵乘，`(A@B)[0]` 不保证和 `A[0]@B[0]` 逐位相同；`A.sum(-1)[0]` 也不保证和 `A[:,0].sum()` 逐位相同。

### 3. 末位差怎样变成不同的 token

末位差本身无害，问题出在它后面接着的两种运算。

**1、贪心解码的 argmax。**

假设上面那行数是 LM head 里 token A 那一列和隐状态的乘积，token A 的 logit 就是这行的和；token B 的 logit 是 258，在三种分段下都不变：

| 情形 | token A 的 logit | token B 的 logit | 贪心选中 |
|---|---:|---:|---|
| 假设 batch 1：split-K = 4 | 262 | 258 | A |
| 假设 batch 8：split-K = 2 | 260 | 258 | A |
| 假设 batch 64：split-K = 1 | 256 | 258 | B |

Table: 三种分段下两个候选 token 的 logit

两个候选的 logit 只要足够接近，舍入的差别就能让 argmax 翻转。这一步选了不同的 token，后面每一步的输入都不同，输出从这里开始分叉。真实模型里两个候选的 logit 接近到只差 fp32 末几位的情形不常见，但生成的 token 足够多时总会碰上。

**2、RL 的概率比。**

PPO 一类算法用 $$\exp(\log \pi_{train} - \log \pi_{rollout})$$ 做重要性比，一条几千 token 的序列要把逐 token 的比连乘。[《RL 后训练基础设施（07）：异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)估计过量级：dense 模型上浮点累加顺序带来的逐 token logprob 差在 1e-4 到 1e-3，MoE 上路由翻转可以让单个 token 差到 1 以上。末位差在这里不会被 argmax 「吸收」，而是直接进了梯度。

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

## 三、同一实现、不同 batch 组成

第一种不一致里，kernel 是同一个，代码一行没变，变的只是它按 batch 形状做出的选择。下面是 vLLM v0.28.0 里三个具体的地方。

### 1. rms_norm 按 token 数选线程数

[《一个算子的构成》](/anatomy-of-an-operator.html)讲过，不开编译时 `rms_norm` 的 `vllm_c` provider 调用 `torch.ops._C.rms_norm`，背后是 `csrc/libtorch_stable/layernorm_kernels.cu` 里的 CUDA kernel：一个 CTA 处理一行，CTA 里的线程先各自累加自己负责的元素的平方，再用 `cub::BlockReduce` 把各线程的部分和合起来。CTA 里有多少线程，是启动时按 token 数定的：

```cpp title="csrc/libtorch_stable/layernorm_kernels.cu：rms_norm 的启动参数（v0.28.0，节选）"
int num_tokens = input.numel() / hidden_size;
...
// For large num_tokens, use smaller blocks to increase SM concurrency.
const bool batch_invariant_launch = vllm::vllm_is_batch_invariant();
// !ref blk +1
const int max_block_size =
    batch_invariant_launch ? 1024 : ((num_tokens < 256) ? 1024 : 256);
dim3 grid(num_tokens);
```

**说明**：

- 默认情况下，[本步 token 数小于 256 时一个 CTA 有 1024 个线程，否则 256 个](#blk)：token 多时 CTA 小一些，一个 SM 上能同时驻留更多 CTA；
- 线程数变了，每个线程负责的元素就变了，`BlockReduce` 合并的部分和个数也变了：**同一行的平方和换了一种累加顺序**；
- 打开批不变模式（`VLLM_BATCH_INVARIANT=1`）后，`vllm_is_batch_invariant()` 返回真，线程数固定为 1024。同一个文件里 `fused_add_rms_norm` 的启动处有一段注释把理由写明了：block 大小不能依赖 `num_tokens`，否则同一个 token 在不同 batch 里用不同的规约宽度，浮点求和顺序就不同。

把第二章的 8 个数当作一行的平方值，用 4 个和 2 个线程代表 1024 和 256 个线程：

{% include anim.html name="numerical-contracts-and-train-inference-consistency-rmsnorm-steps" title="vllm_c 的 rms_norm kernel 按 num_tokens 选线程数时同一行平方和的累加顺序（逐步演示）" %}

**说明**：

- 第 i 格归线程 i mod T：kernel 里每个线程按步长 `blockDim.x` 跳着读，一次读一段向量，图里一格代表一段；
- 4 个线程时部分和是 256、2、2、2，两两合并得 262；2 个线程时部分和是 256、4，合并得 260。一个请求单独跑（1 个 token）走左栏，混在 300 个 token 的 prefill 里走右栏；
- `BlockReduce` 实际先在 warp 内用 shuffle 归约、再跨 warp 归约，图里画成两两合并的树，是简化。

vLLM 的测试 `tests/v1/determinism/test_rms_norm_batch_invariant.py` 正好卡在这条边界上：同样的前 255 行，一次单独算（255 < 256，大 block），一次混在 300 行里算（≥ 256，小 block），批不变模式下要求两次的输出逐位相同（`atol=0`、`rtol=0`）。

### 2. attention 按 batch 组成切分 KV

decode 时每个请求只有一个 query token，attention 要对它的全部历史 KV 求加权和。请求少、上下文长时，按请求和头并行的 CTA 填不满 GPU，kernel 会把 KV 也切成几段并行算，最后再把几段的结果按 softmax 的规则合并，叫 split-KV。切不切、切几段，取决于这一步 batch 里有几个请求、有没有 prefill。

vLLM v0.28.0 的 Triton attention 后端把这个选择写得很清楚：

```python title="vllm/v1/attention/ops/triton_unified_attention.py：选择 2D 还是 3D kernel（v0.28.0，节选）"
# Launch the 2D kernel if
# 1. No intermediate tiled softmax buffers for the 3D kernel have been allocated, or
# 2. The batch includes at least one prefill request, or
# 3. The number of sequences exceeds the configured threshold, or
# 4. Batch invariance is enabled
use_3d = not (
    seq_threshold_3D is None
    ...
    or max_seqlen_q > 1
    or num_seqs > seq_threshold_3D
    or is_batch_invariant
)
```

节选省略了另外四个缓冲区是否为空的检查。

**说明**：

- 3D kernel 把每个请求的 KV 切成 `NUM_PAR_SOFTMAX_SEGMENTS = 16` 段并行算，再合并；2D kernel 不切；
- 阈值 `seq_threshold_3D` 是 `128 // num_kv_heads`：Llama 3 8B 有 8 个 KV 头，阈值是 16。开了 CUDA Graph 时取捕获尺寸里离它最近的那个；
- 于是同一个请求：batch 里只有它一个、全是 decode 时走 3D（切 16 段）；batch 里有 17 个以上的请求，或者混进了一个 prefill，就走 2D（不切）。**这个请求本身什么都没变，变的是和它同批的请求**；
- 批不变模式打开时，第 4 个条件让它永远走 2D。

H100 上默认的 FlashAttention 后端也是同样的问题：`num_splits` 传 0 表示交给 FA3 自己的启发式按形状选切分数；开 CUDA Graph、且本步 token 数不超过最大捕获尺寸时，上限是 `flash_attn_max_num_splits_for_cuda_graph`（默认 32）。批不变模式把它固定为 1。

### 3. GEMM 的 split-K 与张量并行的 all-reduce

投影层的 [GEMM](# "tip: General Matrix Multiply，通用矩阵乘 C = A × B。LLM 里 QKV 投影、MLP、LM head 都是 GEMM。") 走 [cuBLAS](# "tip: NVIDIA 的稠密线性代数库；cuBLASLt 是它更灵活的一套接口，可以设置 workspace、规约方式等偏好，PyTorch 的 bf16 矩阵乘主要走它。")。M 是本步的 token 数，decode 时 M 就是请求数。cuBLAS 按 M、N、K 从一组算法里挑一个，其中包括 split-K：第二章那张图里的三栏，就是同一个输出元素在几种算法下的样子。vLLM 在批不变模式的源码注释里写明了它的判断：**在 Hopper 和 Blackwell 上，批相关差异的唯一来源是 split-K**（第六章第 3 节）。

[张量并行](# "tip: Tensor Parallelism：把一层的权重按行或列切到几张卡上，每张卡算一部分，再用 all-reduce 把部分和加起来。")时，每层末尾的 all-reduce 把几张卡上的部分和加起来，这也是一次规约。vLLM 按消息大小在 custom all-reduce、对称内存、[NCCL](# "tip: NVIDIA Collective Communications Library，NVIDIA 的集合通信库。all-reduce 这类多卡之间交换数据的操作由它完成。") 之间选实现（细节在[《推理侧算子》](/inference-side-operators.html)），消息大小正比于本步 token 数；NCCL 自己还会按消息大小选环或树、选通道数。不同实现、不同通道数把几张卡的部分和按不同顺序相加。

### 4. 判别：批不变与确定性

先区分两个容易混在一起的性质：

| 性质 | 定义 | 破坏它的典型原因 | 怎样打开 |
|---|---|---|---|
| 确定性（run-to-run） | 同一个输入、同一个 batch，跑两次逐位相同 | atomic 加法：多个线程往同一地址累加，先到先加，顺序每次不同 | PyTorch 的 `torch.use_deterministic_algorithms(True)`；Megatron-LM 的 `--deterministic-mode` |
| 批不变（batch invariance） | 同一个输入，不论和谁同批、batch 多大，逐位相同 | kernel 按 batch 形状选规约的拆法 | vLLM 的 `VLLM_BATCH_INVARIANT=1` |

Table: 确定性与批不变

**批不变比确定性更强**：每种 batch 形状各自确定，换一种形状照样换顺序。推理前向里 atomic 加法用得少，一个服务在同一个 batch 上重跑，通常就能得到相同的结果，但这对「这个请求和谁同批」毫无约束。训练的反向里 atomic 加法多：PyTorch v2.14.0 的 `docs/source/notes/randomness.md` 写明 FlashAttention、memory-efficient attention 的反向默认不确定。Megatron-LM core_v0.18.0 打开 `--deterministic-mode` 时，`arguments.py` 要求不用 flash attention、不用融合的交叉熵、显式设置 `NCCL_ALGO`，并调用 `torch.use_deterministic_algorithms(True)`；TE 的 attention 还要求环境变量 `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`。

判别第一种不一致，按下面的顺序做：

1. **同一个 batch 跑两次**。结果不同，是确定性问题，先找 atomic 加法；
2. **同一个请求单独跑一次，再混进一个大 batch 跑一次**，比较逐 token 的 logprob。vLLM 的 `test_logprobs_bitwise_batch_invariance_bs1_vs_bsN` 就是这个做法：32 个 prompt 各自单独生成，再成批生成，逐步比较 logprob；
3. **打开 `VLLM_BATCH_INVARIANT=1` 重复第 2 步**。差异消失，说明它是第一种不一致，属于默认契约允许的范围，不是 bug；打开后仍有差异，才是 bug：有一个算子没有被批不变模式覆盖，或者覆盖得不对。

## 四、不同实现之间

> **训练器和推理引擎都用 bf16、都打开了批不变模式，同一份权重算出的 logprob 为什么还是可能不同？[^q2]**

第二种不一致里，batch 一样也没用：两个 kernel 各有各的规约顺序，甚至算的步骤都不一样。

### 1. 同一引擎里的 provider 与编译路径

[《一个算子的构成》](/anatomy-of-an-operator.html)已经给了两个例子，这里只指出它们和本文的关系：

- 同一个 IR 算子的几个 provider（`native`、`vllm_c`、`oink`、`aiter`）只承诺和参考实现差在容忍度内，`test_impls` 用 `vllm/ir/tolerances.py` 的表比对。bf16 的默认值是 atol 1e-3、rtol 1.6e-2：**provider 之间本来就允许不逐位相同**；
- 同一块 H100 上，不开编译时 `rms_norm` 跑手写的 CUDA kernel，开编译（默认）时跑 Inductor 生成的 Triton kernel。同一个模型、同一个请求，`--enforce-eager` 与否，结果就可能差在末位。

这两条都属于默认契约允许的范围。只有 `test_impls` 的第二项比对要求逐位相同：经过分发调用和直接调用同一个 provider，两次结果必须一样，那是在证明分发层没有改动参数。

### 2. 训练器与推理引擎

RL 后训练里，推理引擎生成回答时顺手算出每个 token 的 logprob，训练器再用同一份权重前向一次算出自己的 logprob，两份要相除。两边用的是不同的框架，每个算子都可能是不同的 kernel。以 torchtitan v0.3.0 和 vLLM v0.28.0 为例：

| 计算 | 训练器：torchtitan v0.3.0 | 推理引擎：vLLM v0.28.0（H100，默认配置） | 差在哪 |
|---|---|---|---|
| 投影 GEMM | `nn.Linear` → cuBLAS，M 是一个 micro-batch 的全部 token | `F.linear` → cuBLAS，M 是本步的 token 数 | 同一个库，M 不同，cuBLAS 可以选不同的算法 |
| RMSNorm | `nn.RMSNorm` → ATen 的 `_fused_rms_norm` | 开编译时 Inductor 生成的 Triton kernel | 两个不同的 kernel |
| attention | FlexAttention 或 varlen（FlashAttention） | vLLM 维护的 FlashAttention 分支，读分页的 KV | 分块与切分数不同 |
| logprob | `compute_logprobs`：logits 转 fp32 后算 `-F.cross_entropy` | Model Runner V2 的 Triton kernel `_topk_log_softmax_kernel`：每行一个程序，按 1024 一块求 logsumexp | 两个不同的 kernel |
| batch 形状 | 按数据并行切分后的样本数 | 生成时同批的请求数 | 两边的 batch 组成本来就不同 |

Table: 同一次前向在训练器与推理引擎里的实现（torchtitan v0.3.0 与 vLLM v0.28.0）

表的最后一行说明，**两边各自打开批不变模式还不够**：批不变只保证每一边内部不随 batch 变，两边用的仍是不同的 kernel，规约顺序不同，和第二章三栏之间的关系一样。

### 3. 逐位对齐要对齐哪些算子

torchtitan v0.3.0 的 RL 实验 TitanRL（`torchtitan/experiments/rl/`）把「训练器与推理引擎的 logprob 逐位相同」做成了一个可选的配置，`docs/bitwise_parity.md` 列出了为此对齐的每一处。它的前提是统一模型定义：vLLM 里跑的是 torchtitan 自己的模型代码，attention 模块除外，但底层是同一个 kernel。在这个前提下还要做三组事：

**1、两边共用的算子替换。**

两边都调用 `set_batch_invariance()`（`torchtitan/distributed/utils.py`）：

- `mm`、`addmm`、`_log_softmax`、`mean.dim` 换成外部包 `batch_invariant_ops` 的 Triton kernel，按固定的 tile 顺序累加；
- FlashAttention 的 varlen 调用强制 `num_splits=1`；
- NCCL 的环境变量设成单通道、树形 all-reduce，和 vLLM 的设置一致；
- 关掉 TF32 和低精度规约。

**2、只在推理引擎一侧打的补丁。**

`torchtitan/experiments/rl/batch_invariance.py` 里有三处：

- `BatchInvariantFlexConverter`：FlexAttention 的 `BLOCK_M`、`BLOCK_N` 固定为 16，并强制走 Triton 后端，和 vLLM 批不变模式下的默认值一致；
- `patch_bmm_for_batch_invariance`：MoE 的路由 gate 在推理引擎里落到 `aten::bmm`，在训练器里落到 `aten::mm`，两边 gate 分数的末位不同，就会翻转 top-k 选中的专家。补丁把 `aten::bmm` 换成 vLLM 的批不变 `bmm`；
- `force_logprobs_fn_for_batch_invariance`：把 vLLM 的 `_topk_log_softmax_kernel` 换成训练器的 `compute_logprobs`，**让两边走同一条 logprob 代码路径**。

**3、精度设置。**

两边都用 bf16 前向：训练器保留 fp32 主权重，由 [FSDP](# "tip: Fully Sharded Data Parallel：把参数、梯度、优化器状态切到各卡上的数据并行。FSDP2 是 PyTorch 的第二版实现。") 的混合精度策略在前向前转成 bf16。RoPE 的 `freqs_cis` 必须保持 fp32：FSDP2 的 `cast_forward_inputs=True` 会在每个 FSDP 边界把它转成 bf16，所以 torchtitan 在 `apply_fsdp` 里把它设成 `False`。

文档同时写了限制：训练器和推理引擎的张量并行度必须相同；不支持序列并行，因为 reduce-scatter 没有树形实现，环形实现的规约顺序不确定。

**逐位对齐的本质是让两边逐算子跑同一个 kernel、按同一个顺序规约**。第一组让共用的算子在两边各自批不变，第二组把剩下各算各的地方改成同一个实现，第三组让输入的精度一致。漏掉任何一处，比如 MoE gate 的 `bmm` 与 `mm`，差异就会从那一层开始。

### 4. 判别：逐层比对与高精度参考

两份 logprob 对不上，要回答两个问题：差在哪一层，差多少算正常。

1. **固定 batch 形状和并行度**，排除第一种不一致：两边都用同一个 batch 组成，或者都打开批不变模式；
2. **逐层导出激活，找第一个出现差异的层**：差异从某个算子开始出现，再逐层放大。第一个出差异的算子，就是两边实现不同的地方；
3. **拿 fp32 或 fp64 的参考实现做第三方**：两边各自和高精度参考比。两边都在这个数据类型的容忍度内、只是彼此不同，是规约顺序带来的噪声；其中一边超出容忍度，那一边有 bug；
4. **MoE 额外比路由**：统计两边每个 token 选中的专家是否一致。路由一旦翻转，这个 token 的输出就不是小扰动，而是走了另一组专家。

第 3 步是关键。两个实现彼此之间的差，不能直接拿去判 bug：它们可能都对，也可能有一个错；和一个更精确的第三方比，才知道是哪一种。

## 五、精度格式与量化

第三种不一致里，规约顺序甚至可以完全一样，变的是每一步的舍入粒度，或者输入本身。

### 1. 容忍度表就是精度的账

`vllm/ir/tolerances.py` 的表（[《一个算子的构成》](/anatomy-of-an-operator.html)第七章列过全表）每一行的注释都写了这种格式的机器精度：bf16 的机器精度约 7.8e-3，默认 rtol 1.6e-2；float8_e4m3fn 的机器精度约 6.25e-2，默认 atol、rtol 都是 1e-1。**容忍度按数据类型分档，档距就是格式本身的舍入粒度**：精度格式换了，「差多少算对」的标准跟着换，这不是放松标准，而是格式能表达的精度就到这里。

### 2. 量化误差有方向

规约顺序带来的差和量化带来的差，性质不一样：

- 规约顺序的差是舍入的偶然结果：同一行数换一种分段，可能大一点也可能小一点，在大量 token 上平均下来接近 0；
- 量化的差来自权重本身被换成了另一个数。以 float8_e4m3fn 为例：它在 0.25 到 0.5 之间的间距是 0.03125，权重 0.3 只能存成 0.3125（0.28125 和 0.3125 里离 0.3 较近的那个），相对误差约 4%。每个用到这个权重的 token 都朝同一个方向偏，平均下来不为 0。

块量化给每一小块权重配一个缩放因子，误差比整张量一个缩放因子小，但方向性还在。这也是为什么[《RL 后训练基础设施（07）》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)把「推理 FP8、训练 bf16」单独列为一个来源：它造成的 logprob 差在 1e-2 到 1e-1，比规约顺序的差大一到两个数量级，而且是系统性的偏移。

批不变模式对这一种不一致不起作用：它只固定规约顺序，不改变权重格式。vLLM v0.28.0 的 `Fp8LinearMethod.apply` 在批不变模式下优先走直接的 FP8 GEMM，不支持时把 FP8 权重反量化成 bf16 再做 GEMM；两种做法用的都是量化后的权重，和 bf16 训练的权重本来就不是同一组数。

### 3. 判别：看偏差的均值，再看分布

1. **和高精度参考比，看逐元素误差的均值**：均值接近 0、分布对称，是规约顺序或舍入噪声；均值明显偏离 0，是量化这类系统性偏差；
2. **超出数据类型的容忍度时，查 scale**：同一个格式下误差远大于表里的档距，多半是缩放因子算错、块大小对错、反量化漏乘了 scale，这是 bug；
3. **逐元素没法比时，比分布级的指标**：量化模型逐 token 的输出本来就和 bf16 版本不同，验收要看下游指标。vLLM 的 `tests/evals/gsm8k/` 为每个量化模型写了一份配置：`Qwen3-0.6B-FP8.yaml` 的 `accuracy_threshold` 是 0.375，跑 GSM8K 的全部 1319 道题，测试要求准确率不低于阈值减去容差（默认 0.08）。

## 六、vLLM 的批不变模式

> **vLLM 的批不变模式在 Hopper 上为什么只需要关掉 split-K，在 Ampere 上却要替换整个 GEMM？[^q3]**

批不变模式要做的事可以从第三章倒推：凡是按 batch 形状选规约拆法的地方，都要改成一种固定的拆法。vLLM v0.28.0 的文档 `docs/features/batch_invariance.md` 把它标为 beta，硬件要求是 compute capability 8.0 及以上的 NVIDIA GPU，打开方式是环境变量 `VLLM_BATCH_INVARIANT=1`。

### 1. 打开之后做了什么

worker 初始化分布式环境时（`init_worker_distributed_environment`）先调用 `init_batch_invariance()`：

```python title="vllm/model_executor/layers/batch_invariant.py：init_batch_invariance（v0.28.0）"
def init_batch_invariance():
    # this will hit all the csrc overrides as well
    if envs.VLLM_BATCH_INVARIANT:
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

- [`override_envs_for_invariance`](#envs) 设环境变量：关掉对称内存 all-reduce，把 `CUBLAS_WORKSPACE_CONFIG` 设成 `:4096:8`，把 NCCL 固定为单通道（`NCCL_MIN_NCHANNELS`、`NCCL_MAX_NCHANNELS` 都是 1）、`Simple` 协议、树形 all-reduce（`NCCL_ALGO=allreduce:tree`），关掉 NVLink 与 InfiniBand 上的交换机内规约（`NCCL_NVLS_ENABLE=0`、`NCCL_COLLNET_ENABLE=0`），并关掉 AOT 编译（`VLLM_USE_AOT_COMPILE=0`）；
- [`enable_batch_invariant_mode`](#enable) 在 ATen 层替换算子，下一节讲；
- [关掉 TF32](#tf32)：fp32 矩阵乘不再用 [TF32](# "tip: TensorFloat-32：Ampere 起 Tensor Core 支持的一种格式，fp32 输入在乘法时只保留 10 位尾数，比 fp32 快、精度低。") 的低精度乘法。

另外几处不在这个函数里，由各自的模块读同一个环境变量：

| 位置 | 批不变模式下的做法 |
|---|---|
| `vllm/config/parallel.py` | `disable_custom_all_reduce = True`，张量并行的 all-reduce 不走 custom all-reduce |
| `vllm/config/vllm.py` | 关掉 cascade attention（共享前缀单独算再合并的做法） |
| `csrc/core/batch_invariant.hpp` | C++ 侧的 `vllm_is_batch_invariant()`，`rms_norm` 等 kernel 据此固定 block 大小 |
| `vllm/model_executor/layers/linear.py` | 非量化线性层的 `apply` 直接调用 `linear_batch_invariant` |
| `vllm/model_executor/layers/vocab_parallel_embedding.py` | LM head 同样调用 `linear_batch_invariant` |
| `vllm/model_executor/layers/layernorm.py` | `RMSNorm.forward_cuda` 调用 `rms_norm_batch_invariant` |
| `vllm/model_executor/layers/fused_moe/fused_moe.py` | 不读调优好的 JSON 配置，用一组固定的分块参数；top-k 要求排序 |

Table: 批不变模式在 init_batch_invariance 之外改动的地方（vLLM v0.28.0）

### 2. ATen 层替换的算子

`enable_batch_invariant_mode` 用 `torch.library.Library("aten", "IMPL")` 在当前平台的 DispatchKey 上重新注册了一批 ATen 算子的实现。DispatchKey 的机制在[《一个算子的构成》](/anatomy-of-an-operator.html)第五章讲过：一个键上只能挂一个实现，后注册的覆盖先注册的。

```python title="vllm/model_executor/layers/batch_invariant.py：enable_batch_invariant_mode（v0.28.0，节选）"
_batch_invariant_LIB = torch.library.Library("aten", "IMPL")
key = current_platform.dispatch_key

if current_platform.is_cuda():
    # !ref sm80
    if current_platform.is_device_capability_family(80):
        # SM80 (Ampere) cannot rely on cuBLASLt-only determinism; install
        # the triton persistent matmul overrides for mm/addmm/matmul/linear.
        # !ref gemm +3
        _batch_invariant_LIB.impl("aten::mm", mm_batch_invariant, key)
        _batch_invariant_LIB.impl("aten::addmm", addmm_batch_invariant, key)
        _batch_invariant_LIB.impl("aten::matmul", matmul_batch_invariant, key)
        _batch_invariant_LIB.impl("aten::linear", linear_batch_invariant, key)
    else:
        # Hopper (SM90) and Blackwell (SM100): the only source of batch
        # variance is split-k, which we disable via the cuBLAS workspace
        # config.
        # !ref ws +1
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
        os.environ["CUBLASLT_WORKSPACE_SIZE"] = "1"

# !ref common +3
_batch_invariant_LIB.impl("aten::_log_softmax", _log_softmax_batch_invariant, key)
_batch_invariant_LIB.impl("aten::softmax", softmax_batch_invariant, key)
_batch_invariant_LIB.impl("aten::_softmax", softmax_batch_invariant, key)
_batch_invariant_LIB.impl("aten::mean.dim", mean_batch_invariant, key)
# !ref bmm +3
_batch_invariant_LIB.impl(
    "aten::bmm", bmm_batch_invariant, key, allow_override=True
)
torch.bmm = bmm_batch_invariant

# !ref rpr +4
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (False, False)
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
if current_platform.is_cuda():
    torch.backends.cuda.preferred_blas_library(backend="cublaslt")
```

节选省略了函数头、XPU 分支、fp16 分块大小的设置；最后两行源码里先按 PyTorch 版本算出 `(False, False)` 再赋值，这里直接写成了结果。

**说明**：

- [`is_device_capability_family(80)`](#sm80) 判断主版本号是否为 8，A100（8.0）、A10（8.6）、L40S（8.9）都算；
- 这一族上[换掉四个 GEMM 入口](#gemm)，改用 Triton 写的 `matmul_persistent`。源码注释给的理由是 Ampere 上不能只靠 cuBLASLt 保证确定的规约；
- 其他 CUDA 架构（Hopper、Blackwell）不换 GEMM，只[把 cuBLAS 与 cuBLASLt 的 workspace 设得很小](#ws)，下一节讲为什么这样就关掉了 split-K；
- 所有平台都换掉[两个 softmax、`_log_softmax`、`mean.dim`](#common)，以及 [`bmm`](#bmm)。`bmm` 要带 `allow_override=True`：源码注释说 PyTorch 2.12 起 CUDA 上已经注册了一个内置的 Triton `bmm` kernel，不加这个参数不能覆盖；同时还把 Python 层的 `torch.bmm` 直接换掉；
- [最后四行](#rpr)关掉 cuBLAS 在 fp16、bf16 上的低精度规约与 split-K，并让 PyTorch 优先用 cuBLASLt。

| ATen 算子 | Ampere（8.x） | Hopper、Blackwell | 替换成 |
|---|---|---|---|
| `mm`、`addmm`、`matmul`、`linear` | 替换 | 不替换：cuBLASLt + 小 workspace + 关 split-K | `matmul_persistent`（Triton） |
| `bmm` | 替换 | 替换 | `bmm_batch_invariant`（Triton） |
| `softmax`、`_softmax` | 替换 | 替换 | `amax`、`exp`、`sum` 组合 |
| `_log_softmax` | 替换 | 替换 | `_log_softmax_kernel`（Triton，每行一个程序） |
| `mean.dim` | 替换 | 替换 | `mean_kernel`（Triton，每个输出元素一个程序） |

Table: 批不变模式在 ATen 层替换的算子（vLLM v0.28.0，CUDA）

注意这张表只管经过 ATen 分发的调用。模型里的非量化线性层和 LM head 在批不变模式下**不经过 ATen**，直接调用 `linear_batch_invariant`（上一节的表），它内部就是 `matmul_persistent`。这两处只判断 `current_platform.is_cuda_alike()`，不分架构：**在 Hopper 上，模型主干的投影 GEMM 同样是 Triton 的 persistent matmul**，「只关 split-K」管到的是其余经过 `aten::mm` 的调用。

### 3. Hopper 上怎样关掉 split-K

split-K 要把每段的部分和先写到一块显存（workspace）里，再合并。workspace 太小，cuBLAS 就选不了需要它的算法。PyTorch v2.14.0 在 `aten/src/ATen/cuda/CublasHandlePool.cpp` 里解析这两个环境变量：

| 设置 | 解析规则 | H100 上的默认值 | 批不变模式 |
|---|---|---|---|
| `CUBLAS_WORKSPACE_CONFIG` | `:大小(KiB):个数`，总量 = 大小 × 1024 × 个数 字节 | 32 MiB | `:16:8` = 128 KiB |
| `CUBLASLT_WORKSPACE_SIZE` | 单位 KiB | 1024 KiB | 1 KiB |

Table: cuBLAS 与 cuBLASLt 的 workspace 设置（PyTorch v2.14.0）

再加上上一节的 `allow_bf16_reduced_precision_reduction = (False, False)`：PyTorch v2.14.0 的 `CUDABlas.cpp` 据此给 cuBLASLt 设 `CUBLASLT_REDUCTION_SCHEME_NONE`，不允许任何跨 CTA 的规约方案。`docs/source/notes/cuda.md` 写明了元组的含义：第一项是否允许低精度规约，第二项是否允许 split-K，`(False, False)` 两者都关。

**说明**：

- 批不变模式在 Hopper 上用了三道闸：workspace 只有 1 KiB、规约方案限定为不跨 CTA、优先 cuBLASLt。前两道各自都足以排除 split-K；
- `override_envs_for_invariance` 先把 `CUBLAS_WORKSPACE_CONFIG` 设成 `:4096:8`（PyTorch 的 `randomness.md` 为确定性 cuBLAS 推荐的值），Hopper 分支随后又改成 `:16:8`，后一次生效。Ampere 上保留 `:4096:8`；
- 这些环境变量要在第一次调用 cuBLAS 之前设好：PyTorch 解析一次后就缓存。`init_batch_invariance` 在 worker 初始化分布式环境时调用，早于加载模型。

### 4. 固定规约顺序的 Triton kernel

批不变模式自带的 kernel 有一个共同的写法：**一个输出由一个程序从头算到尾，规约沿着固定的分块顺序做，分块大小不看 batch**。

![split-K 与批不变 matmul_kernel_persistent 对同一输出元素的 K 方向累加（示意）](/img/in-post/numerical-contracts-and-train-inference-consistency-persistent-matmul.svg)

**说明**：

- `matmul_persistent` 启动 `min(NUM_SMS, tile 数)` 个程序，每个程序按 `tile_id += NUM_SMS` 轮流领取输出 tile，所以叫 persistent。bf16 的配置是 `BLOCK_SIZE_M = BLOCK_SIZE_N = 128`、`BLOCK_SIZE_K = 64`；
- 一个 tile 由一个程序算完：fp32 的 `accumulator` 沿 `ki = 0 … k_tiles − 1` 依次 `tl.dot`，K = 4096 时是 64 次，没有 workspace，也没有跨程序的合并；
- M 变了，只是 tile 的行数变了：第 m 行总在第 m // 128 行 tile 里，那个 tile 的 `ki` 循环和 M 无关。**第 m 行的结果只取决于这一行自己的 K 循环**；
- 哪个程序领到哪个 tile 随 M 变，但这不影响结果：同一个 tile 不论谁算，循环都一样。

逐行的算子用同一个思路，每行一个程序，分块大小写死：

| kernel | 每个程序负责 | 分块 | 规约顺序 |
|---|---|---|---|
| `_rms_norm_kernel` | 一行 | `BLOCK_SIZE = 1024` | 1024 一块，块内 `tl.sum`，块间按顺序累加，fp32 |
| `_log_softmax_kernel` | 一行 | `BLOCK_SIZE = 1024` | 先求最大值，再按块累加 exp，最后取 log |
| `mean_kernel` | 一个输出元素 | `BLOCK_SIZE = 1024` | 沿规约维按块累加，再除以长度 |
| `bmm_kernel` | 一个矩阵的一个 tile | 与 `matmul_persistent` 相同 | 沿 K 按块累加 |

Table: 批不变模式的逐行 kernel（vLLM v0.28.0 batch_invariant.py）

RMSNorm 在批不变模式下的路径分两种：不带残差时，`RMSNorm.forward_cuda` 调用 `rms_norm_batch_invariant`，走上表的 `_rms_norm_kernel`；带残差时，它调用 `vllm._custom_ops.fused_add_rms_norm`，也就是第三章那个 C++ kernel，靠 `vllm_is_batch_invariant()` 把 block 固定在 1024。

`forward_cuda` 只在 `RMSNorm` 这个 CustomOp 启用时才会经过（不开编译，或者在 `custom_ops` 里打开了 `rms_norm`）。默认开编译时，`custom_ops` 为 `none`，RMSNorm 走参考实现，由 Inductor 生成规约 kernel；v0.28.0 里 `VLLM_BATCH_INVARIANT` 不改变编译配置，也不改变 IR 算子的优先级表。这条路径上的批不变依赖 Inductor 生成的逐行规约不随行数变，这一点本文没有单独核实。vLLM 的端到端测试 `test_logprobs_bitwise_batch_invariance_bs1_vs_bsN` 用的是默认配置（开编译）。

### 5. 对 attention backend 的要求

attention 后端各自声明支不支持批不变：`AttentionBackend.supports_batch_invariance()` 默认返回 `False`，选择器在 `VLLM_BATCH_INVARIANT=1` 时把不支持的后端标为不可用（理由 `batch invariance not supported`）。

| 后端 | 声明支持 | 批不变模式下的改动 |
|---|---|---|
| `FLASH_ATTN` | 是 | `num_splits` 固定为 1；关掉 AOT 调度（源码注释：调度随 `max_seqlen_q/k` 变）；Blackwell 上不能用 FA4，退到 FA2（FA4 的调度启发式依赖 batch 形状） |
| `TRITON_ATTN` | 是 | 只用 2D kernel，不切分 KV |
| `FLEX_ATTENTION` | 是 | `BLOCK_M`、`BLOCK_N` 默认 16，`IS_DIVISIBLE=False` |
| `FLASH_ATTN_MLA`、`TRITON_MLA` | 是 | MLA 模型用 |
| `FLASHINFER` | 否 | 类里没有覆盖 `supports_batch_invariance`；测试注释写着因 CTA 大小问题暂时禁用（FlashInfer issue #2424） |

Table: 各 attention 后端对批不变模式的支持（vLLM v0.28.0）

要求归结为一条：**KV 方向的规约不能切分，或者切分方式必须固定**。FlashAttention 和 Triton 都选了不切；FlexAttention 选了固定 tile 大小。

### 6. 代价

vLLM v0.28.0 的文档只写了定性的一句：打开批不变模式可能影响性能，这是为了可复现有意做的取舍。源码里没有基准数字。从上面的改动能数出代价落在哪：

| 改动 | 失去的东西 | 影响最大的场景 |
|---|---|---|
| 不切分 KV（`num_splits=1`、只用 2D kernel） | decode 时请求少、上下文长，CTA 填不满 SM | 小 batch、长上下文的 decode |
| GEMM 不用 split-K；非量化线性层改用 Triton persistent matmul | cuBLAS 按形状挑的最快算法 | decode 的小 M GEMM |
| 关 custom all-reduce、NCCL 单通道树形 | 小消息的低延迟 all-reduce、多通道带宽 | 张量并行 |
| FlashInfer、FA4、cascade attention 不可用 | 这些后端在各自场景上的优势 | Blackwell；共享长前缀 |
| fused MoE 不读调优配置 | 按 GPU 型号调好的分块参数 | MoE 模型 |

Table: 批不变模式的代价落在哪里（按 vLLM v0.28.0 源码整理，定性）

公开的数字来自 torchtitan v0.3.0 的 `docs/bitwise_parity.md`：dense Qwen3-8B、8 张 H100、训练器和推理引擎都是张量并行 2、推理侧开 CUDA Graph，只切换批不变开关，30 步取中位数。它测的是 TitanRL 的完整批不变配置（`batch_invariant_ops` 的替换、`num_splits=1`、`bmm` 补丁，加上关掉 TF32 与低精度规约），不是单独的 vLLM：

| 指标（中位数） | 不开批不变 | 开批不变 | 倍数 |
|---|---:|---:|---:|
| 每步墙钟时间 | 136.4 s | 133.6 s | 约 1.0 |
| 推理侧每 token 延迟（[ITL](# "tip: Inter-Token Latency：生成相邻两个 token 之间的时间。")） | 9.6 ms | 22.8 ms | 慢 2.4 倍 |
| 推理侧 decode 时间 | 177 ms | 460 ms | 慢 2.6 倍 |
| 训练器前向 + 反向吞吐 | 370 tok/s | 127 tok/s | 慢 2.9 倍 |
| logprob 差的最大值 | 1.56 | 0 | 逐位相同 |

Table: torchtitan v0.3.0 文档给出的批不变模式代价（Qwen3-8B，8 张 H100，Search-R1 任务）

**说明**：

- 纯计算慢了 2.4 到 2.9 倍；
- 每步墙钟时间几乎不变，因为这个任务的一步主要花在多轮 rollout 的编排、检索的往返和等待最慢的 rollout 上，计算的变慢被掩盖了。文档也写明，换成计算占主导的负载，2.5 倍左右的变慢会体现在墙钟时间上；
- 换来的是 logprob 差从最大 1.56 降到每一步都是 0。

### 7. 练习：用 vLLM 对比单独跑与成批跑

需要一块 compute capability 8.0 以上的 NVIDIA GPU 和 vLLM v0.28.0。分别用 `0` 和 `1` 作为参数各跑一次，比较输出的 token 是否相同、逐 token logprob 的最大差。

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
| 同实现批不变 | 同一个引擎里，结果与 batch 组成无关 | `VLLM_BATCH_INVARIANT=1`，所有用到的后端都声明支持 | 不切 K、不切 KV；关 custom all-reduce；部分后端不可用；vLLM 没有公布数字 | vLLM 的批不变模式 |
| 容忍度内 | 每个算子和参考实现差在按数据类型的容忍度内 | 参考实现、容忍度表、自动比对的测试 | 几乎为零：kernel 可以按形状自由选规约方式 | vLLM IR 算子的 `test_impls`，引擎默认 |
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
    A2["<b>第一种：随 batch 组成变</b><br/>• 默认契约允许，不是 bug<br/>• 需要时打开批不变模式"]
    A3["<b>批不变模式的缺口</b><br/>• 有算子未被覆盖<br/>• 这是 bug"]
    Q3{"两边的精度格式相同吗"}
    A4["<b>第三种：精度格式</b><br/>• 看误差均值是否偏离 0<br/>• 用分布级指标验收"]
    Q4{"两边各自都在高精度参考的容忍度内吗"}
    A5["<b>第二种：实现不同</b><br/>• 规约顺序的噪声，不是 bug<br/>• 要逐位相同就逐算子对齐"]
    A6["<b>超出容忍度的一边有 bug</b><br/>• 逐层比对找第一个出差的算子"]
    S --> Q1
    Q1 -- "不相同" --> A1
    Q1 -- "相同，比较的是同一个引擎" --> Q2
    Q1 -- "相同，比较的是两个实现" --> Q3
    Q2 -- "相同" --> A2
    Q2 -- "仍不同" --> A3
    Q3 -- "不同" --> A4
    Q3 -- "相同" --> Q4
    Q4 -- "是" --> A5
    Q4 -- "否" --> A6
```

**说明**：

- 回到开头的第一个例子：同一个 prompt 单独跑和混在 64 个请求里跑，走中间那条线。默认配置下输出不同，是第一种不一致，不是 bug；打开批不变模式后仍然不同，才是 bug；
- 回到第二个例子：训练器和推理引擎是两个实现，走右边那条线。先确认两边都是 bf16（否则是第三种），再各自和高精度参考比。

### 3. 谁定标准、谁签字

每一级一致性都要有人写下标准、有人验收。vLLM 和 torchtitan 里，这些标准都写成了具体的文件：

| 级别 | 谁定标准 | 标准写在哪 | 谁验收 |
|---|---|---|---|
| 容忍度内 | IR 算子的维护者；需要放宽的算子由 kernel 作者提出、在契约文件里写明理由 | `vllm/ir/tolerances.py`；各算子文件里的 `override_tolerance` | CI 里的 `test_impls`，每个注册的 provider 自动进入比对 |
| 同实现批不变 | 引擎的维护者 | `batch_invariant.py`；各后端的 `supports_batch_invariance` | `tests/v1/determinism/` 的逐位测试 |
| 逐位相同（跨实现） | 用到它的 RL 系统负责人 | torchtitan 的 `docs/bitwise_parity.md` 与批不变配置 | 每一步记录的 logprob 差，要求为 0 |
| 分布一致 | 模型与评测的负责人 | `tests/evals/gsm8k/configs/*.yaml` 的阈值；调用处的文档字符串 | 评测任务 |

Table: 各级一致性由谁定标准、写在哪、由谁验收（vLLM v0.28.0 与 torchtitan v0.3.0）

**说明**：

- **要哪一级，由结果的使用者决定**，不由 kernel 作者决定：在线服务通常接受容忍度级；需要复现线上问题、做 A/B 对比的场景要批不变；在策略上调试 RL 正确性要跨实现逐位相同；量化上线看分布级的指标；
- **签字的是测试，不是人**：每一级的标准都落成了一个会失败的检查（容忍度比对、逐位比对、logprob 差为 0、评测阈值）。标准只写在文档里、没有对应的检查，就没有人真正签过字；
- 放宽标准要留痕：`rms_norm` 把 float16 放宽到 atol 1e-2 时，理由写在同一个契约文件里（大形状上规约的舍入累积）。在某个测试里悄悄改一个阈值，等于绕过了签字。

> [!NOTE] Java 经验参照：并行流求和与 BigDecimal
>
> Java 工程师见过同样的事：`DoubleStream` 的并行 `reduce(0.0, Double::sum)` 把数组切给 ForkJoinPool 的多个线程各自求和再合并，切法随线程数和数组长度变，结果可能和顺序求和差在末几位；对账系统因此改用 `BigDecimal`，用性能换精确。
>
> 对得上的地方：切法决定求和顺序，顺序决定末位，这和 split-K、线程数决定规约顺序是同一件事。对不上的地方：`BigDecimal` 是换一种精确的数据类型，GPU 上没有这个选项，bf16 和 fp32 就是格式本身。批不变模式的做法是保留浮点格式、固定切法，相当于让并行流不论多少线程都按同一种方式切分和合并。

## 八、本文小结

1. **根源是浮点加法不满足结合律**：同一行数换一种分段求和，结果就不同，三个结果没有哪个「更对」。规约在矩阵乘的 K 方向、RMSNorm 的平方和、attention 对 KV 的求和、张量并行的 all-reduce 里都有。
2. **第一种不一致：同一实现随 batch 组成换规约顺序**。vLLM v0.28.0 的 `rms_norm` kernel 按 token 数是否小于 256 选 1024 或 256 个线程；Triton attention 在请求少、全是 decode 时把 KV 切成 16 段；cuBLAS 按形状选不选 split-K。判别方法是单独跑与成批跑对比，再打开批不变模式看差异是否消失。批不变比确定性更强。
3. **第二种不一致：不同实现各有各的顺序**。provider 之间、编译与不编译之间、训练器与推理引擎之间都是。两边各自批不变还不够，逐位相同需要两边逐算子用同一个 kernel；torchtitan 的 TitanRL 为此对齐了 GEMM、softmax、attention 的切分、NCCL、MoE gate 的 `bmm`、logprob 的计算路径和 RoPE 的精度。判别用逐层比对和高精度参考。
4. **第三种不一致：精度格式与量化**。容忍度按数据类型分档，档距就是格式的舍入粒度；量化误差有方向，均值不为 0，批不变模式对它不起作用，只能用容忍度或分布级指标验收。
5. **vLLM 的批不变模式**在 ATen 层替换 `bmm`、两个 softmax、`_log_softmax`、`mean.dim`，Ampere 上再替换 `mm`、`addmm`、`matmul`、`linear`；Hopper、Blackwell 上靠 1 KiB 的 cuBLASLt workspace、不跨 CTA 的规约方案关掉 split-K。非量化线性层和 LM head 在所有 CUDA 架构上都直接用 Triton 的 persistent matmul。attention 只能用声明支持的后端，KV 方向不切分；custom all-reduce 关闭，NCCL 单通道树形。
6. **一致性分四级**：跨实现逐位相同、同实现批不变、容忍度内、分布一致，每升一级都要用性能换。框架默认只承诺容忍度级；要哪一级由结果的使用者决定，每一级的标准都要落成一个会失败的检查。

## 九、自测

1. 一行 8 个数 `[256, 1, 1, 1, 1, 1, 1, 1]` 用 bf16 累加，分 4 段（每段两个数）先段内求和、再按段的顺序合并，结果是多少？不分段从左到右累加呢？

   <details markdown="1"><summary>答案</summary>
   分 4 段：段内和 256、2、2、2（256 + 1 = 257 舍入回 256），合并 256 + 2 + 2 + 2 = 262。不分段：7 次 256 + 1 都舍入回 256，结果 256。精确和 263，bf16 的最近可表示值是 264。
   </details>

2. vLLM v0.28.0 不开批不变模式时，`rms_norm` 的 CUDA kernel 在一步有 300 个 token 和只有 1 个 token 时，各用多少线程的 block？为什么这会让同一个 token 的输出不同？

   <details markdown="1"><summary>答案</summary>
   300 个 token（≥ 256）时 256 个线程，1 个 token 时 1024 个线程。线程数变了，每个线程负责的元素和 `BlockReduce` 合并的部分和个数都变了，同一行的平方和按不同顺序累加，末位可以不同。批不变模式把它固定为 1024。
   </details>

3. 一个只有 1 个请求的纯 decode batch，和一个含 1 个 prefill 的 batch，vLLM 的 Triton attention 后端（Llama 3 8B，8 个 KV 头，不开 CUDA Graph）各走 2D 还是 3D kernel？

   <details markdown="1"><summary>答案</summary>
   阈值是 128 // 8 = 16。只有 1 个请求、全是 decode：`max_seqlen_q = 1`、`num_seqs = 1 ≤ 16`，走 3D，把 KV 切成 16 段。含 prefill：`max_seqlen_q > 1`，走 2D。同一个 decode 请求在两种 batch 里的 KV 求和顺序不同。批不变模式下一律 2D。
   </details>

4. 在 H100 上打开 `VLLM_BATCH_INVARIANT=1` 后，`aten::mm` 被替换了吗？模型里非量化的 QKV 投影走的是 cuBLAS 还是别的？

   <details markdown="1"><summary>答案</summary>
   `aten::mm` 没有被替换：只有主版本号为 8 的 Ampere 一族才替换 `mm`、`addmm`、`matmul`、`linear`，Hopper 上靠 `CUBLAS_WORKSPACE_CONFIG=:16:8`、`CUBLASLT_WORKSPACE_SIZE=1` 和 `(False, False)` 的规约设置关掉 split-K。但 QKV 投影走的不是 cuBLAS：非量化线性层的 `apply` 在批不变模式下直接调用 `linear_batch_invariant`，也就是 Triton 的 `matmul_persistent`，不经过 ATen。
   </details>

5. 训练器和推理引擎都打开了各自的批不变模式、都用 bf16，logprob 仍然不同。这是 bug 吗？要做到逐位相同，最少要改什么？

   <details markdown="1"><summary>答案</summary>
   不一定是 bug。批不变只保证每一边不随 batch 变，两边的 kernel 仍不同（例如 logprob：torchtitan 用 `-F.cross_entropy`，vLLM 用 `_topk_log_softmax_kernel`），规约顺序不同。各自和高精度参考比都在容忍度内，就不是 bug。要逐位相同，需要两边逐算子用同一个 kernel：TitanRL 统一了模型定义，共用 `batch_invariant_ops` 的 GEMM 与 softmax、`num_splits=1`、相同的 NCCL 设置，再把推理侧的 `bmm` 和 logprob 计算换成和训练器一致的实现，两边并行度相同。
   </details>

6. 一个 FP8 量化模型和它的 bf16 原版，逐 token 的 logprob 差的均值明显偏离 0。打开批不变模式能消除吗？vLLM 用什么验收这类模型？

   <details markdown="1"><summary>答案</summary>
   不能。批不变模式只固定规约顺序，FP8 的权重本身就是另一组数，误差有方向，所以均值偏离 0。vLLM 用分布级的指标验收：`tests/evals/gsm8k/configs/` 给每个量化模型写一个准确率阈值，例如 `Qwen3-0.6B-FP8.yaml` 是 0.375，跑 1319 道题，要求准确率不低于阈值减去容差（默认 0.08）。
   </details>

[^q0]: 默认配置下不是 bug。vLLM 默认只承诺容忍度级的一致：`rms_norm` 的 CUDA kernel 按 token 数选 1024 或 256 个线程，Triton attention 在请求少、全是 decode 时把 KV 切成 16 段，cuBLAS 按形状选不选 split-K，同一个请求的同一行在不同 batch 里按不同顺序规约，末位不同；两个候选 token 的 logit 足够接近时，贪心解码的 argmax 会翻转，之后的输出全部分叉。vLLM 自己的测试 `test_logprobs_without_batch_invariance_should_fail` 要求默认模式下出现这种差异。打开 `VLLM_BATCH_INVARIANT=1` 后仍然不同，才是 bug。详见[第三章](#三同一实现不同-batch-组成)。

[^q1]: 按顺序排除三种来源。先固定 batch 组成（或两边都打开批不变模式），排除随 batch 变的差异；再确认两边的精度格式相同，FP8 对 bf16 这类差异有方向、均值不为 0，只能按分布级指标验收；剩下的是实现不同：让两边各自和 fp32 或 fp64 的参考比，都在数据类型的容忍度内就是规约顺序的噪声，超出的一边有 bug，用逐层导出激活找第一个出差的算子。要不要修取决于用途：dense 模型上规约顺序带来的逐 token 差在 1e-4 到 1e-3，RL 可以用重算或截断的重要性采样处理；需要逐位相同时，只能让两边逐算子用同一个 kernel。详见[第四章](#四不同实现之间)、[第五章](#五精度格式与量化)。

[^q2]: 因为批不变只保证每一边内部不随 batch 组成变，两边用的仍是不同的 kernel，规约顺序本来就不同。torchtitan v0.3.0 与 vLLM v0.28.0 之间：RMSNorm 一边是 ATen 的 `_fused_rms_norm`、一边是 Inductor 生成的 kernel；logprob 一边是 `-F.cross_entropy`、一边是 Triton 的 `_topk_log_softmax_kernel`；MoE 的 gate 一边落到 `aten::mm`、一边落到 `aten::bmm`。TitanRL 的做法是统一模型定义，两边共用同一组批不变 kernel，再把推理侧的 `bmm` 和 logprob 计算换成和训练器相同的实现，并要求两边张量并行度相同。详见[第四章](#四不同实现之间)。

[^q3]: vLLM v0.28.0 的源码注释认为 Hopper 与 Blackwell 上批相关差异的唯一来源是 split-K，所以那里不替换 `aten::mm` 一类入口，只把 `CUBLAS_WORKSPACE_CONFIG` 设成 `:16:8`（128 KiB）、`CUBLASLT_WORKSPACE_SIZE` 设成 1 KiB，并以 `(False, False)` 关掉低精度规约与 split-K，cuBLASLt 选不了需要 workspace 的跨 CTA 规约算法。Ampere 一族（主版本号 8）上注释说不能只靠 cuBLASLt 保证，所以把 `mm`、`addmm`、`matmul`、`linear` 换成 Triton 的 `matmul_persistent`。两种情况下都替换 `bmm`、`softmax`、`_softmax`、`_log_softmax`、`mean.dim`。另外，模型里的非量化线性层和 LM head 在批不变模式下不经过 ATen，在所有 CUDA 架构上都直接调用 `linear_batch_invariant`，即 Triton 的 persistent matmul。详见[第六章](#六vllm-的批不变模式)。

[^q4]: 四级：跨实现逐位相同，要两边逐算子用同一个 kernel 且都批不变，torchtitan 文档给的一组数据是计算慢 2.4 到 2.9 倍；同实现批不变，要不切 K、不切 KV、关 custom all-reduce、部分后端不可用，vLLM 没有公布数字；容忍度内，几乎没有性能代价；分布一致，代价是评测的算力与时间。框架默认只承诺容忍度级（PyTorch 明说不保证批量与逐个计算逐位相同，vLLM 的算子按容忍度比对参考实现、整模型按评测阈值验收）。要哪一级由结果的使用者决定；签字的是落成检查的标准：`tolerances.py` 与 `test_impls`、`tests/v1/determinism/` 的逐位测试、logprob 差为 0 的记录、评测阈值。详见[第七章](#七一致性的分级)。
