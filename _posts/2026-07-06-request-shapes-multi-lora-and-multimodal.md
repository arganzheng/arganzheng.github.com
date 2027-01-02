---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（12）：请求形态的扩展：multi-LoRA 与多模态
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2027-01-02
date: 2026-07-06
---

> **更新 @2026-12-26**：本文引用的是 vLLM v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

> **NOTE** 本文基于 vLLM v0.35.0（tag `4cc0dd4`, 2026-12-08）源码剖析。文中文件路径、类名和函数名均以该版本为准；vLLM 迭代很快，阅读时请以你手上的版本对照。

前面几篇讲的都是一个固定的服务如何算得更快、扩得更大。从这一篇起看引擎怎样承受四种外部变化：

- **请求级的变化**：输入在变（本篇）、输出在变（[《输出形态的扩展》](/output-shapes-sampling-and-structured-output.html)）。同一个 batch 里每个请求都可能不同，引擎必须逐请求处理。
- **部署级的变化**：模型在变（[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html)）、硬件在变（[《硬件形态的扩展》](/hardware-shapes-platform-and-plugins.html)）。一个实例启动时就定下，引擎在接口层把它们隔离开。

前面的执行链路有一个没有说出口的前提：**服务里只有一个模型、一份权重，每个请求就是一串 token id**。有两种很常见的请求不满足它：

- **multi-LoRA**：同一个 batch 里，请求 A 用客服 adapter，请求 B 用代码 adapter，请求 C 不用 adapter。基座权重是同一份，但每一行 token 要乘的权重不再相同。
- **多模态**：请求带了两张图。prompt 里对应位置的 embedding 不是查表得来的，而是一个 ViT 算出来的。这个 ViT 有自己的计算预算和显存，它的输出要在 prefill 时正好接到 decoder 的输入上。

本篇的核心问题是：

> **当一个 batch 里的请求各带不同的 LoRA、各带几张图片时，「一个模型、一份权重、一串 token」的前提哪里不再成立？[^q0] vLLM 怎样处理，代价是多少？[^q1]**

先给结论：

- **multi-LoRA**：一个 kernel 处理全部 adapter，adapter 权重放在启动时分配好的 GPU 槽位里。代价是固定占住的显存和更多的 kernel launch，不是 FLOPs。
- **多模态**：encoder（ViT 等）单独跑，输出盖进预留的占位位置。代价主要是图片占位 token 的 KV，一直占到请求结束。
- **两者都要隔离 prefix cache**：block hash 里多加一个键，否则会复用别人的 KV。

请求变成 token id 之前，还要在 API Server 里过一遍 chat template，见[《从 messages 到 token》](/messages-to-tokens-chat-template.html)。

## 一、总览：三个隐含假设

### 1. 三个隐含假设

「一个模型、一份权重、一串 token」拆开来是三个假设：

| 假设 | 它在哪里被依赖 | 谁让它不成立 |
|---|---|---|
| **① batch 内所有 token 乘同一份权重** | `Linear` 层一次 GEMM 处理整个 `[num_tokens, hidden]`；CUDA graph 按 batch 形状录图 | multi-LoRA：每行 token 还要额外乘它自己的 `B·A` |
| **② 输入是 token id 序列，embedding 靠查表** | `embed_input_ids(input_ids)`；调度器只数 token | 多模态：一部分位置的 embedding 来自 encoder；encoder 有自己的预算 |
| **③ 相同的 token 前缀，KV 就相同** | prefix cache 的链式哈希只看 token id | 两者都会：同一串 token 在不同 adapter 下 KV 不同；同一串 `<image>` 占位符对应不同图片时 KV 不同 |

Table: 执行链路上的三个隐含假设与谁让它不成立

### 2. 本篇的主线

三个假设各对应一章，最后把两种扩展放到同一个请求里。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：本篇主线：三个假设各由一章处理，再把两种扩展放到同一个请求里
flowchart TB
    C1["<b>三个隐含假设（第一章）</b><br/>• ① batch 内所有 token 乘同一份权重<br/>• ② 输入是 token id，embedding 靠查表<br/>• ③ 相同的 token 前缀，KV 就相同"]
    subgraph Q3["三个假设，各对应一章"]
        direction TB
        C2["<b>multi-LoRA（第二章）</b><br/>• 假设 ① 不再成立：每行 token 乘自己 adapter 的权重<br/>• 同 batch 异构 adapter 的 kernel<br/>• 槽位与 LRU、动态加载、槽位显存<br/>• 对调度与 CUDA graph 的影响"]
        C3["<b>多模态（第三章）</b><br/>• 假设 ② 不再成立：图片位置的 embedding 来自 encoder<br/>• processor 把图片变成像素，并按内容缓存<br/>• 占位符与 embedding 合并<br/>• encoder 的独立执行、预算与缓存<br/>• 一张图的显存、视频与音频"]
        C4["<b>prefix cache 隔离（第四章）</b><br/>• 假设 ③ 不再成立：adapter 或图片不同，KV 就不同<br/>• adapter 与图片各往 block hash 里加什么键<br/>• 什么时候仍能复用、更新 adapter 权重"]
        C2 -- "除了权重，<br/>embedding 也因请求而异" --> C3
        C3 -- "两者都会影响 KV" --> C4
    end
    C5["<b>LoRA 与多模态同时使用（第五章）</b><br/>• 一个请求同时带 adapter 和图片，走完全程<br/>• LoRA 与多模态的交叉点<br/>• 新增了哪些对象，各活多久<br/>• 两个扩展的开销对照"]
    C6["<b>放到 PD 分离与其他硬件上（第六章）</b><br/>• 两侧都要有同样的 adapter<br/>• 图片只在 prefill 时用到，encoder 可以单独成池<br/>• 换硬件：LoRA 的两个 kernel 和 ViT 的注意力要重新实现"]
    C1 -- "请求自带 adapter 或图片，<br/>三个假设逐个不成立" --> Q3
    Q3 -- "两种扩展同时打开" --> C5
    C5 -- "换到别的部署方式，还要注意什么" --> C6
    classDef base fill:#f5f5f5,stroke:#616161
    classDef lora fill:#fff8e1,stroke:#f9a825
    classDef mm fill:#eef5ff,stroke:#5880b4
    classDef iso fill:#f5effa,stroke:#8763a8
    classDef out fill:#eff9f4,stroke:#4b9477
    class C1 base
    class C2 lora
    class C3 mm
    class C4 iso
    class C5,C6 out
```

**说明**：

- **三个隐含假设**（第一章）：请求自己带 adapter、带图片之后，三个假设逐个不成立，下面三章一章处理一个。
- **multi-LoRA**（[第二章](#二multi-lora同一个-batch每一行乘不同的权重)）：假设 ① 不成立，batch 内每行 token 还要乘它自己 adapter 的 `B·A`。代价是启动时就占住的显存，和每步多出来的 kernel。
- **多模态**（[第三章](#三多模态图片位置的-embedding-来自-encoder)）：假设 ② 不成立，一部分位置的 embedding 来自 encoder，encoder 有自己的预算和缓存。图片贵在它占的 KV。
- **prefix cache 隔离**（[第四章](#四prefix-cache-隔离block-hash-要多加什么键)）：假设 ③ 不成立，block hash 要加 adapter 的键和图片的键。这一处是正确性问题：漏掉了不会报错，只会算出错的结果。
- **LoRA 与多模态同时使用**（[第五章](#五lora-与多模态同时使用)）：一个请求同时带 adapter 和图片时怎样走完全程，两者的开销怎样对照。
- **放到 PD 分离与其他硬件上**（[第六章](#六放到-pd-分离与其他硬件上)）：只用其中一种扩展时也要看。两侧各要准备什么，换硬件要重新实现什么。

### 3. 请求的处理流程：比普通请求多走三步

一个请求同时带 adapter 和图片时，链路和普通请求一样，只在三个位置各加一步（黄色框）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：一个带 adapter 和图片的请求在原有链路上多走的三步
flowchart TB
    IN["<b>请求带进来什么</b><br/>• messages、工具定义、模板开关<br/>• 一个 adapter 名<br/>• 几张图片或一段视频"] --> REND["<b>先压成一串 token id（《从 messages 到 token》）</b><br/>• chat template 把对话与工具定义渲染成 prompt<br/>• 图片位置先放普通占位 token<br/>• 这一步不破坏任何假设"]
    HASH --> SCH["<b>调度：多了两种预算（第二章第 6 节、第三章第 3 节）</b><br/>• 运行中的请求用到的 adapter 个数有上限，超了的请求推迟<br/>• encoder 另有一份计算预算和一块缓存<br/>• 一张图由 encoder 一次编完<br/>• decoder 的 prefill 分块可以切在图中间"]
    REND --> HASH["<b>改动一：block hash 多加一个键（第四章）</b><br/>• 加 adapter 名与路径；加（图片哈希，block 内偏移）<br/>• 否则同一串 token 在不同 adapter、不同图片下会错误复用 KV"]
    SCH --> EMB["<b>改动二：embedding 之后盖一层（第三章第 2 节）</b><br/>• 占位 token 查表得到「形状对、值错」的向量<br/>• 再按一张布尔掩码把 encoder 的输出散射进去"]
    EMB --> LIN["<b>改动三：线性层旁边加一项（第二章第 2 节）</b><br/>• token 不按 adapter 物理重排，只按分好组的行号数组去取<br/>• 每个 LoRA 层多两次 kernel"]
    LIN --> KV["<b>写进 KV，之后与普通请求无区别</b><br/>• 两种扩展的代价形态相反：一个花显存，一个花 KV<br/>• 对照见第五章第 4 节"]
    classDef inp fill:#eef5ff,stroke:#5880b4;
    classDef patch fill:#fff8e1,stroke:#f9a825;
    classDef out fill:#eff9f4,stroke:#4b9477;
    class IN,REND,SCH inp;
    class HASH,EMB,LIN patch;
    class KV out;
```

三处改动，加上调度多出来的两种预算，各自为什么这样做：

| 位置 | 多做什么 | 为什么这样做 | 哪里讲 |
|---|---|---|---|
| 调度 | adapter 个数和 encoder 计算量各有一个上限 | 槽位和 encoder 预算都有限，token 预算够也可能调不进来 | [第二章第 6 节](#6-调度运行中的-adapter-个数不能超过-max_loras)、[第三章第 3 节](#3-encoder-的独立执行与预算) |
| 改动一：block hash | 多加一个键 | 正确性问题：漏掉了不报错，只会算出错的结果 | [第四章](#四prefix-cache-隔离block-hash-要多加什么键) |
| 改动二：embedding 之后 | 按掩码把 encoder 的输出盖上去 | 占位 token 照常查一次表，后面的 kernel 就不必知道有多模态这件事 | [第三章第 2 节](#2-多模态-token-与占位符如何进入-prompt) |
| 改动三：线性层旁边 | 加一项 adapter 的增量 | 只按行号去取，不重排 token，省掉搬数据；代价是每层多两次 kernel launch | [第二章第 2 节](#2-同-batch-异构-adapter-的-kernel) |

Table: 带 adapter 和图片的请求多走的几步

写进 KV 之后就和普通请求没有区别了。两种扩展的代价形态正好相反：adapter 占的是启动时就分配好的显存，图片占的是伴随请求全程的 KV（[第五章第 4 节](#4-两个扩展的开销对照)）。

### 4. 贯穿全文的例子

沿用前面的例子：Llama-3-70B、8×H100、TP=8，2050 token 的 prompt、生成 300 token，每 token 的 KV 是 320 KiB、每卡 40 KiB。本篇给它加两样东西：

- **8 个 rank-16 的 LoRA 槽位**：每卡固定占约 **1.44 GB** 显存，相当于 35K token 的 KV，或者 15 个这样的请求；每步多 640 次 kernel launch。
- **把 2000 token 的 system prompt 换成一张图**（假设有一个 decoder 规格相同的视觉语言模型）：LLaVA 类 336×336 的图是 576 个 token，Qwen2-VL 类 1024×1024 的图是 1369 个 token（37×37）。encoder 输出 9–21 MiB，这些 token 的 KV 是 180–428 MiB。**图片贵的不是 encoder 输出，是它占的 KV**。

### 5. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | multi-LoRA（假设 ①） | LoRA 的公式与两步计算<br/>同 batch 异构 adapter 的 kernel<br/>GPU 槽位与两级 LRU<br/>动态加载<br/>槽位显存<br/>调度<br/>CUDA graph<br/>量化 + LoRA |
| 三 | 多模态（假设 ②） | 输入处理流水线与 processor 缓存<br/>占位符与 embedding 合并<br/>encoder 的独立执行与预算<br/>EncoderCacheManager<br/>一张图的显存<br/>视频与音频 |
| 四 | prefix cache 隔离（假设 ③） | 只看 token id 会复用错的 KV<br/>adapter 与图片各加什么键<br/>命中条件与例子<br/>更新 adapter 权重 |
| 五 | LoRA 与多模态同时使用 | 一个请求走完全程<br/>交叉点<br/>新增对象的生命周期<br/>开销对照 |
| 六 | 放到 PD 分离与其他硬件上 | P、D 两侧各要准备什么<br/>encoder 单独成池<br/>换硬件要重新实现什么 |
| 七 | 本文小结 |  |
| 八 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、multi-LoRA：同一个 batch，每一行乘不同的权重

> LoRA 训练侧的原理与选参见算法地图的[《LoRA 专题》](/lora-for-sft-from-low-rank-hypothesis-to-serving.html)；其[《工程：adapter 文件、合并、多 LoRA 服务与参考模型》](/lora-in-production-adapters-merging-multi-lora-and-serving.html)比较了 multi-LoRA 与合并模型两种服务方案，本章讲引擎里的 kernel、槽位与调度。

multi-LoRA 要改的地方分布在四个模块里：

| 模块 | 要改什么 | 在哪里讲 |
|---|---|---|
| 模型侧 | 模型声明 `SupportsLoRA`；线性层被换成带 LoRA 分支的 `*WithLoRA` 包装层 | 第 2、3 节 |
| 调度器 | 运行中的请求用到的 adapter 个数 ≤ `max_loras`，超了的 waiting 请求跳过 | 第 6 节 |
| Model Runner | 每步算 token → adapter 的映射，交给 LoRA kernel<br/>每个 LoRA 层多两次 kernel<br/>CUDA graph 按有无 LoRA 分别录 | 第 2、7 节 |
| KV Cache | block hash 加 adapter 名与路径 | [第四章](#四prefix-cache-隔离block-hash-要多加什么键) |

Table: multi-LoRA 要改的模块

`SupportsLoRA` 是 vLLM 模型类的一种**能力声明**：模型类实现这个接口协议（Protocol），引擎在加载时检查，声明了的模型，加载器才会替换它的线性层。完整机制见[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html)。

### 1. LoRA 的公式与服务时的两步计算

#### 1.1 服务多个 adapter 时不能合并

LoRA 把权重更新约束为低秩：`W' = W + (α/r)·B·A`，`A ∈ ℝ^{r×in}`，`B ∈ ℝ^{out×r}`，`r ≪ min(in, out)`。

训练完可以把 `B·A` 合并进 `W`，推理时零开销。但合并后的 `W'` 只能服务一个 adapter，8 个 adapter 就要 8 份 70B 权重。所以 multi-LoRA 保持 unmerged（不合并）形式，基座只存一份：

$$ y = Wx + \frac{\alpha}{r}\, B(Ax) $$

#### 1.2 两步计算：shrink 与 expand

等号右边两部分的算法不同：

- **第一项 `Wx` 是基座 GEMM**，整个 batch 共享同一份 `W`；
- **第二项是 LoRA 路径**，分两步算：先用 `A` 把 `in` 维压到 `r` 维（这一步叫 **shrink**），再用 `B` 从 `r` 维展回 `out` 维（叫 **expand**）。`A`、`B` 要**按行**选：x 的这一行属于哪个请求、请求挂了哪个 adapter，就用哪个 adapter 的。

用一个能手算的例子走一遍。一个 batch 有 6 行 token，`in = 3`、`out = 2`、`r = 1`；第 0、1、5 行用客服 adapter，第 2 行用代码 adapter，第 3、4 行不用 LoRA。`α/r` 已经乘进 `B`（vLLM 加载 adapter 时就是这样处理的，之后 kernel 里的缩放系数是 1）：

![6 行 token 各乘自己的 adapter：基座 Wx 整个 batch 一起算，shrink 得到 h，expand 得到增量，再加回去](/img/in-post/request-shapes-multi-lora-and-multimodal-lora-numeric.svg)

**说明**：

- 第 0 行 `x = [1, 2, 0]`：基座得 `Wx = [1, 2]`；客服 adapter 的 `A₁ = [1, 0, 1]`，`h = 1×1 + 0×2 + 1×0 = 1`；`B₁` 两个数是 2 和 1，增量是 `[2, 1]`；相加得 `[3, 3]`。
- 第 2 行换成代码 adapter 的 `A₂`、`B₂`，算法一样；第 3、4 行没有增量，输出就是 `Wx`。
- 中间结果 `h` 每行只有 `r` 个数。真实规模下 `in = 8192`、`r = 16`。

#### 1.3 计算量只多约 0.3%

每个 token 过一个线性层，基座是 `2·in·out` 次浮点运算，LoRA 路径是 `2·r·(in + out)`，两者之比是 `r·(in + out) / (in·out)`。

Llama-3-70B 每层七个投影都挂 rank-16 的 LoRA，把七个投影加起来（公共的系数 2 约掉）：

| 投影 | in → out | 基座 `in·out` | LoRA `r·(in + out)` |
|---|---|---:|---:|
| q_proj、o_proj | 8192 → 8192 | 2 × 67.1 M | 2 × 0.262 M |
| k_proj、v_proj | 8192 → 1024 | 2 × 8.4 M | 2 × 0.147 M |
| gate_proj、up_proj、down_proj | 8192 ↔ 28672 | 3 × 234.9 M | 3 × 0.590 M |
| **每层合计** | | **855.6 M** | **2.59 M** |

Table: 一个 token 过一层时，基座与 LoRA 路径的乘加次数

`2.59 / 855.6 ≈ 0.3%`。所以难点不在 FLOPs，而在**每一行选自己的 A、B，怎样放进一个 kernel 里做**（第 2 节），以及这些 A、B 放哪里、怎么换（第 3 节）。

### 2. 同 batch 异构 adapter 的 kernel

还是上面的 6 行 token。GPU 上一次矩阵乘默认是所有行乘同一个矩阵，这一节讲怎样让不同的行乘不同的矩阵。

#### 2.1 切开 batch 或重排 token，代价都大

- **按 adapter 把 batch 切开，逐个做小 GEMM**：8 个 adapter 就是 8 组 launch，每次只处理几行。decode 阶段本来就是 launch-bound（一步的时间由上千次 kernel 启动的固定开销决定，而不是计算量，见[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)），再乘上 adapter 个数就更慢。
- **先把 token 按 adapter 物理重排成连续的几段**：每层都要重排一次 x，再把 y 排回去，搬数据的开销比 LoRA 本身的计算还大。

#### 2.2 Punica：x 不动，只准备一份行号数组

vLLM 用的是论文 *Punica: Multi-Tenant LoRA Serving* 的做法（`vllm/lora/punica_wrapper/punica_gpu.py`）：

- 一次 launch 处理全部 adapter。kernel 的 grid（一次 launch 里所有计算单元的排列）多开一维，遍历 adapter；
- 每个 program（grid 里的一个计算单元，见[《Triton》](/triton-block-level-programming.html#1-一个-program-就是一个-block)）只看自己 adapter 那一段行号，按行号从原始 x 里 **gather**（按索引取行）要算的几行，乘自己 adapter 的权重块，再把结果按同样的行号加回 y。

x 和 y 从头到尾都没有被重排。下图就是这个 6 token 的例子（`max_loras=3`，所以 grid 第三维有 `max_loras + 1 = 4` 格）。上面是 x 的 6 行，中间是按槽位排好的行号数组，下面是 4 个 program 各取哪几行，以及它们从元数据里读到的三个数：

![multi-LoRA kernel 的 gather：token 不动，按排序后的行号数组分组取行](/img/in-post/request-shapes-multi-lora-and-multimodal-lora-gather.svg)

#### 2.3 行号数组怎样算出来

从「每个 token 用哪个槽位」出发，三步得到 kernel 要的全部信息。例子里槽位是 `[1, 1, 2, -1, -1, 1]`，−1 表示不用 LoRA：

1. **稳定排序**（`torch.sort(stable=True)`）：槽位排成 `[-1, -1, 1, 1, 1, 2]`，它们原来的下标是 `[3, 4, 0, 1, 5, 2]`。这串下标就是行号数组；
2. **去重计数**（`torch.unique(return_counts=True)`）：有 `[-1, 1, 2]` 三组，各 `[2, 3, 1]` 行；
3. **前缀和**（`torch.cumsum`）：`[2, 5, 6]`，前面补一个 0，就是每组在行号数组里的起点 `[0, 2, 5]` 和末尾 6。

结果存进**五张元数据张量**，由 `LoRAKernelMeta`（`vllm/lora/ops/triton_ops/lora_kernel_metadata.py`）保存，`prepare_tensors()` 每步填一次：

| 张量 | 回答的问题 | 例子里的值 |
|---|---|---|
| `token_lora_mapping` `[tokens]` | 第 i 行 token 用哪个槽位？（−1 = 无 LoRA） | `[1, 1, 2, -1, -1, 1]` |
| `token_indices_sorted_by_lora_ids` `[tokens]` | 行号数组本身：按槽位分组后的原始行号 | `[3, 4 │ 0, 1, 5 │ 2]` |
| `active_lora_ids` `[max_loras + 1]` | 第 k 组是哪个槽位？（尾部空位填 −1） | `[-1, 1, 2, -1]` |
| `num_tokens_per_lora` `[max_loras + 1]` | 第 k 组有几行？ | `[2, 3, 1, 0]` |
| `lora_token_start_loc` `[max_loras + 2]` | 第 k 组从行号数组第几格开始？（前缀和） | `[0, 2, 5, 6, …]` |

Table: LoRA kernel 的五张元数据张量

#### 2.4 三种编号：请求、槽位、kernel 各认各的

第 1 步的槽位号要先换算出来。这条链上有三种编号，名字都带 `lora`，很容易混。下图还是这个例子，GPU 上另外还放着一个这一步没人用的翻译 adapter：

![同一个 adapter 的三种编号：请求带 lora_int_id，经 lora_index_to_id 反查成槽位，kernel 再用 lora_idx 查出这一组是哪个槽位](/img/in-post/request-shapes-multi-lora-and-multimodal-lora-ids.svg)

| 编号 | 谁产生 | 取值范围 | 无 LoRA 时 | 谁用它 |
|---|---|---|---|---|
| `lora_int_id` | 注册 adapter 时写进 `LoRARequest`（`vllm/lora/request.py`），全局唯一 | 正整数 | `0` | 调度器、model runner（`LoraState.lora_ids`） |
| 槽位下标 | `activate_adapter()` 找第一个空槽时分配 | `0 … max_loras − 1` | `−1` | `token_lora_mapping`、`active_lora_ids`，以及权重 `lora_a_stacked[slot]` / `lora_b_stacked[slot]` |
| `lora_idx` | kernel 里 grid 第三维的下标，`tl.program_id(axis=2)` | `0 … max_loras` | 查到 −1 就 `return` | 只在 kernel 里，用来读第 k 组的起点和行数 |

Table: LoRA 链上的三种编号

**说明**：

- **`lora_int_id` → 槽位**：每一步，`LoraState.make_lora_inputs()`（`vllm/v1/worker/gpu/lora_utils.py`）先把每个请求的 `lora_int_id` 按它本步的 token 数展开。例子里是 `[7, 7, 9, 0, 0, 7]`。再由 `convert_mapping()`（`vllm/lora/punica_wrapper/utils.py`）按 `lora_index_to_id` 反查，得到 `[1, 1, 2, -1, -1, 1]`，就是 2.3 的起点。
- **`lora_idx` → 槽位**：`lora_idx=1` 这一格查到槽位 1，从 `lora_token_start_loc[1]=2` 开始取 3 个行号（第 0、1、5 行），乘 `lora_a_stacked[1]`。`lora_idx=0` 和 `lora_idx=3` 查到 −1，整格退出。
- **两个 1 相等只是碰巧**。`lora_idx` 是「本步第几组」：如果请求 C 不在这一步，就没有 −1 那一组，`lora_idx=0` 对应的就是槽位 1（图右下）。

> [!NOTE] lm_head 上的 LoRA 默认不生效，打开后用另一份映射
> 没有指定 `target_modules` 时，vLLM 不给 `lm_head` 和输入 embedding 挂 LoRA。adapter 里带了这两层的权重，也只打一条警告、不使用。要用就加 `--enable-lora-embedding-modules`。
>
> `make_lora_inputs()` 还会给出一份 `prompt_lora_mapping`，每个采样位置一个 id。`lm_head` 只算要采样的那几行，行数和 token 数对不上，所以要单独一份。

#### 2.5 shrink 和 expand：两次小矩阵乘

有了行号数组，剩下的是两次普通的小矩阵乘，对应两个 Triton kernel（`vllm/lora/ops/triton_ops/`）：

| kernel | 做什么 | 形状 |
|---|---|---|
| `_lora_shrink_kernel`（`lora_shrink_op.py`） | `buffer[slice] += x @ A[slice, lora_id]ᵀ · scale` | `x: [tokens, in]` → `buffer: [num_slices, tokens, r]`，**fp32** |
| `_lora_expand_kernel`（`lora_expand_op.py`） | `y[:, offset:offset+out_slice] += buffer[slice] @ B[slice, lora_id]ᵀ` | `buffer` → 加回基座输出 `y: [tokens, out]` |

Table: LoRA 的两个 Triton kernel

结果：y 第 0、1、5 行 `+= B₁·(A₁·x)`，第 2 行 `+= B₂·(A₂·x)`，第 3、4 行只有基座输出。

{% include anim.html name="request-shapes-multi-lora-and-multimodal-lora-kernel-steps" title="multi-LoRA kernel 从行号数组到 shrink、expand 的逐步演示（6 个 token、max_loras = 3）" %}

**每个带 LoRA 的线性层每步多两次 kernel launch，加一块 fp32 中间缓冲**，第 5 节算开销时用到。调用链是：

1. `BaseLinearLayerWithLoRA.apply()`（`vllm/lora/layers/base_linear.py`）先让基座的 `quant_method.apply()` 算出 `output`；
2. `PunicaWrapperGPU.add_lora_linear()` 分配 fp32 的 `buffer [num_slices, tokens, r]`；
3. `add_shrink()` 写 `buffer`，`add_expand()` 把结果加回 `output`。

#### 2.6 对应到 kernel 源码

`_lora_shrink_kernel` 的关键几行：

```python title="_lora_shrink_kernel 的关键几行"
slice_id = tl.program_id(axis=1)
lora_idx = tl.program_id(axis=2)                       # grid 的第三维遍历活跃 adapter
lora_id = tl.load(lora_ids + lora_idx)
if lora_id == -1:
    return                                             # 没有 LoRA 的那组 token：整个 program 直接退出
lora_m_size = tl.load(num_tokens_per_lora + lora_idx)  # 这个 adapter 有几行
cta_m_offset = pid_m * BLOCK_M                         # pid_m：第几块行，由 grid 的第一维算出
if cta_m_offset >= lora_m_size:
    return                                             # 超出这个 adapter 的行数：早退
cta_m_len = min(BLOCK_M, lora_m_size - cta_m_offset)   # 最后一块不满 BLOCK_M 行时，实际有几行
lora_m_indices_start = tl.load(lora_token_start_loc + lora_idx)
ram = tl.load(token_indices_sorted_by_lora_ids + lora_m_indices_start + cta_m_offset + tl.arange(0, BLOCK_M) % cta_m_len)
                                                       # 这个 CTA（= program）要处理的原始行号（gather）
```

**说明**：

- **grid 的三维**是 `[M/BLOCK_M × N/BLOCK_N × SPLIT_K, num_slices, max_loras + 1]`：
  - 第一维是普通分块 GEMM 的 tile 编号；
  - 第二维是切片。QKV、gate/up 这种合并的投影（`MergedQKVParallelLinearWithLoRA`、`MergedColumnParallelLinearWithLoRA`）一次 launch 处理多个切片；
  - 第三维就是上面的 `lora_idx`。默认按 `max_loras + 1` 开；打开 `specialize_active_lora` 后按本步实际有几组来开，见第 7 节。
- **每个 program 用 `ram` 从原始 `x` 里取自己那几行**，不需要真的把 token 按 adapter 重排。

> [!NOTE] prefill 和 decode 用同一套 kernel
> 早期 Punica 分两套：SGMV（Segmented Gather Matrix-Vector）给 prefill，按段处理；BGMV（Batched Gather Matrix-Vector）给 decode，按行处理。现在的 Triton 实现统一了，`LoRAMapping.is_prefill` 在 CUDA 上不起作用。

### 3. adapter 的 GPU 槽位与两级 LRU

上一节的 kernel 假定每个活跃 adapter 的 A、B 已经在 GPU 上、按槽位放好。这些槽位怎么来、adapter 怎么进出，可以这么理解：

- **GPU 上一开始就分配好 `max_loras` 个空槽**，之后不增不减；
- **adapter 权重分两级换入换出**：磁盘 → CPU 内存 → GPU 槽位，CPU 和 GPU 各有一个 LRU；
- **GPU 层淘汰只是把槽位让出来**，权重还在 CPU 层；CPU 层淘汰才是真正丢掉。

#### 3.1 槽位：启动时一次分配好

`BaseLinearLayerWithLoRA.create_lora_weights()` 在模型加载时为每个 LoRA 层一次性分配：

```python title="create_lora_weights()：按 max_loras 预分配槽位"
self.lora_a_stacked = tuple(torch.zeros(max_loras, 1, lora_a_out_size, self.input_size, dtype=lora_dtype, device=device)
                            for _ in range(self.n_slices))
self.lora_b_stacked = tuple(torch.zeros(max_loras, 1, lora_b_out_size, max_lora_rank, dtype=lora_dtype, device=device)
                            for _ in range(self.n_slices))
```

第 0 维是**槽位**（`max_loras` 个），第 2、3 维按 `max_lora_rank` 分配。每个槽位一样大，adapter 的 rank 小于 `max_lora_rank` 时，多出的部分是零：

![一层的三个槽位：rank 1 的 adapter 放进 rank 2 的槽位，A 的第 2 行和 B 的第 2 列补零，算出的增量不变](/img/in-post/request-shapes-multi-lora-and-multimodal-lora-slot-weights.svg)

**说明**：

- 槽位 1、2 就是第 1 节例子里的客服、代码 adapter。`max_lora_rank` 取 2 只为画得下（可选的值见第 5 节）。它们的 rank 是 1，各浪费一半；
- 第 0 行的 `h` 从 1 个数变成 2 个，第 2 个恒为 0，增量还是 `[2, 1]`。结果不变，但显存和计算都按 `max_lora_rank` 付；
- `set_lora(index, lora_a, lora_b)` 先调 `reset_lora(index)` 把槽位清零，再把权重 `copy_` 进去（TP 下先切出本卡的分片）。

> [!NOTE] Java 经验参照：一次分配好的槽位，不是按需增长的池
>
> 「GPU 上一排槽位，CPU 上一层缓存，淘汰最久没用的」，和连接池加二级缓存很像。有三处不同：
>
> - **容量一次分配好**。对象池可以先小后大。这里槽位的个数和大小在启动时就定下，线上只用一个 adapter，其余槽位的显存也一直占着，因为这部分要在启动时从 KV 池里扣掉。
> - **换入是一次拷贝，不是构造一个新对象**。淘汰不会释放槽位，只是把另一份权重从主机内存拷进同一块显存。命中率低时，每次换入都多一次 PCIe 传输，这段时间 GPU 在等。
> - **规划时数 adapter 的个数**。对象池看 QPS 和持有时间，这里只数「同时在用的 adapter 有几个」，不要超过槽位数。

#### 3.2 两层缓存和一张对照表

槽位由 `LoRAModelManager`（`vllm/lora/model_manager.py`）分配，它维护两层缓存，外加一张「槽位 → adapter id」的对照表：

| 层 | 容器 | 容量 | 存什么 |
|---|---|---|---|
| CPU 层 | `_registered_adapters: AdapterLRUCache[LoRAModel]` | `max_cpu_loras` | 已从磁盘加载的 adapter（`LoRAModel` 对象，权重张量在主机内存） |
| GPU 层 | `_active_adapters: AdapterLRUCache[None]` | `max_loras` | 已 `copy_` 进 GPU 槽位的 adapter（只记 id，权重就在 `*_stacked` 里） |
| 对照表 | `lora_index_to_id: list[Optional[int]]` | 长度 `max_loras` | 槽位号 → `lora_int_id`，`None` 表示空槽 |

Table: LoRAModelManager 的两层缓存

#### 3.3 一个 adapter 怎样进入槽位

Worker 侧的入口是 `LRUCacheWorkerLoRAManager.add_adapter()`（`vllm/lora/worker_manager.py`），每次用到一个 adapter 都走这里：

1. 已经在 CPU 缓存里，跳到第 4 步；
2. 不在，就读 `adapter_config.json` 并检查（rank 不能超过 `max_lora_rank`），再从 safetensors 读出权重放进 CPU 内存；
3. CPU 缓存满了，淘汰最旧的一个。先加载、再淘汰，是为了确认新 adapter 有效之后才丢掉旧的，代价是 CPU 侧会短暂超过 `max_cpu_loras`；
4. 调用 `activate_adapter()`，已经在 GPU 槽位里就什么都不拷。

**`activate_adapter(lora_id)`** 对还不在 GPU 上的 adapter 做三件事：

1. 槽满时先淘汰最久没用的那个，把它在 `lora_index_to_id` 里的一格置为 `None`；
2. 在 `lora_index_to_id` 里找第一个空槽；
3. 对每个 LoRA 层调用 `set_lora()`，也就是**每一层做一次 H2D（host-to-device，CPU 内存 → 显存）拷贝**。

#### 3.4 例子：一段请求流的换入换出

`max_loras=2`、`max_cpu_loras=3`，四个 adapter a / b / c / d。CPU LRU 一列左边最旧、右边最新：

| 步 | 本步 adapter | 发生了什么 | GPU 槽位 [0] | GPU 槽位 [1] | CPU LRU | 代价 |
|---|---|---|---|---|---|---|
| 1 | a | 磁盘 → CPU 加载 a；`activate` → 槽 0 | a | – | `[a]` | 读盘 + H2D |
| 2 | b | 磁盘 → CPU 加载 b；`activate` → 槽 1 | a | b | `[a b]` | 读盘 + H2D |
| 3 | a, b | 两层都命中，只 `touch()` | a | b | `[a b]` | 零拷贝 |
| 4 | c | 磁盘 → CPU 加载 c；GPU 满：`remove_oldest` = a（槽 0 置空），c 逐层 H2D `copy_` 进槽 0 | **c** | b | `[a b c]` | 读盘 + H2D |
| 5 | a | CPU 命中，不读磁盘；GPU 满：淘汰 b（槽 1），a 重新 H2D 进槽 1 | c | **a** | `[b c a]` | 只 H2D |
| 6 | d | CPU 满（3）：先加载 d 再淘汰最旧的 b；GPU 淘汰 c，d 进槽 0 | **d** | a | `[c a d]` | 读盘 + H2D |

Table: 两层 LRU 下一段请求流的换入换出

**说明**：

- **步 4 和步 5 看两层的分工**：a 在步 4 被挤出 GPU 槽位，但还在 CPU 层，所以步 5 再用到它时不读磁盘；
- **步 6 两层都要淘汰**：CPU 层淘汰的 b 才是真正丢掉，下次再用 b 就得重新读盘。

下面的演示把每一步里的账和权重都画出来。步 4、5、6 各拆成两行：步 4、5 先淘汰再换入，步 6 先加载再淘汰。

{% include anim.html name="request-shapes-multi-lora-and-multimodal-lora-lru-steps" title="adapter 在磁盘、CPU 层与 GPU 槽位之间换入换出的逐步演示（max_loras = 2、max_cpu_loras = 3）" %}

`remove_oldest()` 改的是两本账：以步 5 为例，`_active_adapters` 去掉 b，`lora_index_to_id[1]` 变成 `None`，槽 1 里的 A(b)、B(b) 原样留着，到 `set_lora(1, …)` 换入 a 时才清零。张量本身不重新分配。a 没有权重的层只做 `reset_lora(1)`，图里没有画。

### 4. 动态加载

#### 4.1 加载一个 adapter 的几种方式

启动时可以用 `--lora-modules` 注册，生产里更常见的是运行时加载：

- **HTTP API**：`POST /v1/load_lora_adapter` 和 `POST /v1/unload_lora_adapter`，需要 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`；
- **按名字解析**：`LoRAResolver`（`vllm/lora/resolver.py`）插件机制。请求里带一个没注册过的 `model` 名时，由 resolver 去本地目录、Hugging Face Hub 或对象存储找 adapter；
- **原地替换**：加载时带 `load_inplace=true`，用新权重换掉同名 adapter。换权重时路径也要换，原因见[第四章第 4 节](#4-更新-adapter-权重要换一个新路径)。

#### 4.2 加载发生在调用 API 的时候

不是等第一个请求到来才加载。`load_lora_adapter()` 会调 `engine_client.add_lora()`，每个 Worker 立刻读盘、放进 CPU 缓存、再拷进一个 GPU 槽位，全部成功才返回。启动时的 `--lora-modules` 走同一条路径。之后用到这个 adapter 的请求有三种情况：

| adapter 在哪里 | 请求被调度的那一步要做什么 |
|---|---|
| 还在 GPU 槽位里 | 什么都不拷 |
| 被挤出槽位，还在 CPU 缓存里 | 一次 H2D |
| 两层都被挤出 | 重新读盘，再 H2D |

Table: 请求用到一个已加载的 adapter 时的三种情况

#### 4.3 加载时整个 batch 都在等

无论哪一种加载，都在引擎的单线程主循环里做，**这段时间整个 batch 都在等**。一个完整的 rank-16 adapter 有 414 MB，在三种情况下停的时间差得很多：

![新请求要用 adapter b：在槽位里不停，在 CPU 缓存里停约 2.8 ms，两层都没有时先读盘约 59 ms](/img/in-post/request-shapes-multi-lora-and-multimodal-load-stall.svg)

读盘这一次，停掉的时间够所有请求各生成五六个 token。放在网络存储上会更久。所以：

- 新 adapter 先调 API 加载，返回成功后再放流量；
- `max_cpu_loras` 设得比在线的 adapter 个数大，避免重新读盘；
- 需要常驻的 adapter 可以钉住不被淘汰：引擎的 `pin_lora()` 接口会同时钉住两层，HTTP API 没有开放它。

`unload_lora_adapter` 只是把名字从 API Server 里去掉，之后的请求不能再用它；Worker 上的权重不会立刻删，等 LRU 淘汰。

### 5. 槽位显存：由 `max_loras` 与 `max_lora_rank` 决定

`max_loras` 默认是 1，`max_lora_rank` 默认是 16（可选 1、8、16、32、64、128、256、320、512）。

#### 5.1 GPU：每张卡 1.44 GB

**回到前面的例子**：Llama-3-70B、TP=8、`max_loras=8`、`max_lora_rank=16`、adapter 覆盖 q/k/v/o/gate/up/down 七个投影。逐层算每张卡上一个槽位的参数量（默认 `fully_sharded_loras=False`：列并行层 A 不切、B 按输出切；行并行层 A 按输入切、B 不切）：

| 模块 | 基座形状（in → out） | 本卡 A（`r × in`） | 本卡 B（`out × r`） | 合计 |
|---|---|---|---|---|
| q_proj（列并行） | 8192 → 8192 | 16 × 8192 = 131072 | (8192/8) × 16 = 16384 | 147456 |
| k_proj（列并行） | 8192 → 1024 | 131072 | (1024/8) × 16 = 2048 | 133120 |
| v_proj（列并行） | 8192 → 1024 | 131072 | 2048 | 133120 |
| o_proj（行并行） | 8192 → 8192 | 16 × (8192/8) = 16384 | 8192 × 16 = 131072 | 147456 |
| gate_proj（列并行） | 8192 → 28672 | 131072 | (28672/8) × 16 = 57344 | 188416 |
| up_proj（列并行） | 8192 → 28672 | 131072 | 57344 | 188416 |
| down_proj（行并行） | 28672 → 8192 | 16 × (28672/8) = 57344 | 131072 | 188416 |
| **每层每槽每卡** | | | | **≈ 1.13 M 参数** |

Table: 一个 LoRA 槽位每层每卡的参数量

80 层 → 90 M 参数 → bf16 **≈ 180 MB / 槽 / 卡**；8 个槽 **≈ 1.44 GB / 卡**，在 `create_lora_weights()` 时一次性 `torch.zeros` 出来，无论实际加载了几个 adapter、实际 rank 是多少。这 1.44 GB 等于每卡 35K token 的 KV（40 KiB/token），或者 **15 个前面例子的请求**（2350 token 各 92 MiB/卡）。`max_lora_rank` 从 16 提到 64，这个数字乘 4。

#### 5.2 CPU：每个 Worker 一份完整权重

一个完整的 rank-16 adapter（不切分）约 207 M 参数、414 MB bf16；`max_cpu_loras` 默认等于 `max_loras`，即 8 × 414 MB ≈ 3.3 GB 主机内存，**每个 Worker 进程各一份**（TP=8 就是 8 份，存的是切分前的完整权重，拷进槽位时才切）。

#### 5.3 计算和 launch

| 项 | 量 | 说明 |
|---|---|---|
| 额外 FLOPs | 整个模型约多 0.3%；默认只切一半，TP=8 时每张卡约多 1% | 忽略 |
| 额外 kernel | 4 个线性层 × 2（shrink + expand）× 80 层 = **640 次 / 步** | q/k/v 合并成一层、gate/up 合并成一层，所以每个 Transformer 层是 `qkv_proj`、`o_proj`、`gate_up_proj`、`down_proj` 四个。与[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)里一步上千个 kernel 同量级，**必须进 CUDA graph** |
| fp32 中间缓冲 | `[num_slices, tokens, r]`，每层 `torch.empty` 一次 | 64 个请求 decode 时 `qkv_proj` 是 `3 × 64 × 16 × 4 B = 12 KiB`；prefill 2050 token 时 384 KiB，都可忽略 |
| 元数据 | 每步一次 `sort` + `unique` + 若干 H2D | 每步一次，与层数无关 |

Table: multi-LoRA 的计算与 launch 开销

结论：**multi-LoRA 的代价是显存（按 `max_loras × max_lora_rank` 一次占住）和 launch 次数，不是 FLOPs。**

### 6. 调度：运行中的 adapter 个数不能超过 `max_loras`

GPU 上只有 `max_loras` 个槽位，一步里用到的 adapter 就不能超过这个数。这个限制由调度器保证（`Scheduler.schedule()`，`vllm/v1/core/sched/scheduler.py`）：

1. 先收集所有 running 请求用到的 adapter，放进集合 `scheduled_loras`。这一步没轮到的 running 请求也算，因为它们下一步可能就要算；
2. 遍历 waiting 队列。如果请求的 adapter 不在集合里，而集合已经有 `max_loras` 个，就**跳过这个请求**，继续看下一个；
3. 被跳过的请求放回队列前面，下一步再试。

![max_loras = 2 时，运行中的请求已经占满两个 adapter，用第三个 adapter 的 r4 被跳过，排在后面的 r5、r6、r7 先进来](/img/in-post/request-shapes-multi-lora-and-multimodal-max-loras-skip.svg)

**说明**：

- r4 排在最前，但它的 adapter c 不在集合里，集合又已经满了，只能跳过；
- r5、r7 的 adapter 已经在集合里，r6 不用 adapter，三个都可以进来（假设 token 预算和 KV 都够）；
- 要等用 a 或用 b 的请求全部结束，集合空出一个位置，r4 才进得来。

先到先服务在这里不成立了，而且没有随等待时间提高优先级的机制：**热门 adapter 持续有流量时，冷门 adapter 的请求可能一直等下去**。`max_loras` 因此不只是显存参数，也决定了最多几个 adapter 能同时得到服务。

### 7. 对 CUDA graph 的影响

[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)说 CUDA graph 要求图内的 kernel 序列和形状固定。LoRA 路径的 640 个 kernel 只在有 LoRA 请求时才需要，于是「本步有几组 adapter」成了图的一个维度：图的描述里多了 `num_active_loras` 这个字段（`vllm/v1/worker/gpu/cudagraph_utils.py`），`get_lora_capture_cases()`（`vllm/v1/worker/gpu/lora_utils.py`）决定录哪几种。以 `max_loras = 8` 为例：

| 配置 | 录的 `num_active_loras` | 说明 |
|---|---|---|
| 没开 LoRA | `[0]` | 一套 |
| 开 LoRA（默认） | `[0, 9]`，即无 LoRA 和有 LoRA 各一套 | **图的数量翻倍**，启动时捕获更久，图占的显存也更多 |
| 再开 `specialize_active_lora` | `[0, 1, 2, 4, 8, 9]` | 按本步实际的组数（不用 LoRA 的请求也算一组）向上取到最近的一档，少跑空 program；启动更久、占用更多 |

Table: 不同配置下录的 CUDA graph

默认多录一套图，换来的是**没有 LoRA 请求的 batch 不付 LoRA 的 launch 开销**。`_lora_shrink_kernel` 开头那个 `if lora_id == -1: return` 则保证同一张图能跑在只有一部分请求带 LoRA 的 batch 上：grid 按 `max_loras + 1` 开，没用到的那几格直接退出。

**代入一步**：这一步的请求用到 3 个 adapter，另外还有几个请求不用 LoRA，一共 4 组。

- **默认**：用 `num_active_loras = 9` 的图，grid 第三维开 9 格，4 格有对应的组，5 格空跑；
- **打开 `specialize_active_lora`**：4 正好是一档，开 4 格，没有空跑；
- **这一步没有任何 LoRA 请求**：两种配置都用 0 那张图，不跑 LoRA 的 kernel。

### 8. 量化模型 + LoRA

基座量化不影响 LoRA 路径：包装层先让基座自己的 `quant_method`（FP8、GPTQ、AWQ 任何一种）算出输出，再把 `lora_dtype`（默认跟基座 dtype，量化基座时通常是 bf16）精度的 `B·A·x` 加上去。**LoRA 权重本身不量化**，所以第 5 节算的槽位显存在 W4A16 基座上不变，只是相对占比更高：基座每卡从 17.6 GB 降到约 4.4 GB，8 个槽位的 1.44 GB 就不能忽略了。

> [!NOTE] LoRA 还可以挂在哪里
>
> - **MoE 的 expert 权重**：`FusedMoEWithLoRA`，格式由 `enable_mixed_moe_lora_format`、`enable_moe_shared_loras` 控制；
> - **多模态模型的视觉塔与 connector**：打开 `enable_tower_connector_lora`，[第五章第 2 节](#2-lora-与多模态的交叉点)会讲到；
> - **`lm_head` 和输入 embedding**：默认不挂，要加 `--enable-lora-embedding-modules`，见[第 2.4 节](#24-三种编号请求槽位kernel-各认各的)。

## 三、多模态：图片位置的 embedding 来自 encoder

多模态要改的地方同样分布在四个模块里：

| 模块 | 要改什么 | 在哪里讲 |
|---|---|---|
| 模型侧 | 模型声明 `SupportsMultiModal`，提供 `embed_multimodal()`；在 `MultiModalRegistry` 里登记输入处理器 | 第 1 节 |
| 调度器 | 多一种预算（encoder compute budget）和一种缓存（encoder cache）<br/>encoder 必须一次编完整张图，预算不够时只推进到图的前面 | 第 3、4 节 |
| Model Runner | prefill 前先跑 encoder，输出按哈希缓存<br/>embedding 之后按 `is_mm_embed` 掩码覆盖 | 第 2、3 节 |
| KV Cache | block hash 加图片哈希与偏移 | [第四章](#四prefix-cache-隔离block-hash-要多加什么键) |

Table: 多模态要改的模块

### 1. 输入处理流水线：HF processor 的复用与缓存

#### 1.1 一张图经过三个进程

文本请求在[渲染流水线](/messages-to-tokens-chat-template.html#三从请求到-token-要走几步)里走到 tokenize 就结束了，多模态请求在那之后还要做三件事：把图片变成像素张量；算出它会占多少 token；把占位符（placeholder：在 prompt 里替图片占位的 N 个特殊 token，N 就是这张图会变成多少个 embedding）展开进 prompt。chat template 只写下了**一个**占位标记（[《从 messages 到 token》第五章](/messages-to-tokens-chat-template.html#五图片怎样进-prompt)），这里把它换成 N 个。

一张图从进门到变成 KV，要跨三个进程，路上有两级缓存：processor cache 和 encoder cache。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：一张图从进门到变成 KV 的路径：API server 进程做输入处理与 processor cache，EngineCore 管 encoder cache，Worker 编码
flowchart TB
  subgraph api["API server 进程：输入处理（第 1 节）"]
    img["<b>图片 + 文本 prompt</b><br/>MultiModalHasher 对原始像素算 mm_hash"] --> pcache{"processor cache 命中?"}
    pcache -- "未命中" --> hf["<b>HF processor</b><br/>resize / 切 patch → pixel_values"]
    pcache -- "命中" --> nodata["<b>不重复传张量</b><br/>• data = None<br/>• 张量不再过 IPC"]
    hf --> ph["<b>PromptReplacement</b><br/>image → N 个 image_token，产出 PlaceholderRange"]
    nodata --> ph
  end
  ph -- "MultiModalFeatureSpec<br/>(mm_hash, mm_position, data)" --> ecm
  subgraph eng["EngineCore 进程：Scheduler（第 3、4 节）"]
    ecm["<b>EncoderCacheManager</b><br/>• check_and_update_cache / can_allocate<br/>• 扣 encoder_compute_budget"] --> so["<b>SchedulerOutput</b><br/>scheduled_encoder_inputs / free_encoder_mm_hashes"]
  end
  subgraph wk["Worker 进程：GPUModelRunner.execute_model（第 2、3 节）"]
    so --> enc["<b>execute_mm_encoder()</b><br/>• ViT embed_multimodal()<br/>• 先于 decoder 单独跑<br/>• 输出写入 encoder_outputs（显存）"]
    so --> emb["<b>embed_input_ids()</b><br/>占位 token 查表：形状对、值错"]
    enc --> merge["<b>gather_mm_embeddings()</b><br/>is_mm_embed 掩码就地覆盖"]
    emb --> merge
    merge --> dec["decoder forward → KV Cache"]
  end
  classDef cache fill:#fff3cd,stroke:#b8860b;
  classDef gpu fill:#e3f2fd,stroke:#1565c0;
  class pcache,enc cache;
  class emb,merge,dec gpu;
```

进程的分工看清以后，再跟着一张图看数据。例子是一张 1024×1024 的图，用 Qwen2.5-VL：

![一张 1024×1024 的图从 API Server 到 Worker：CPU 上变成像素张量和占位，GPU 上由 ViT 变成 1369 个向量，填进占位的位置](/img/in-post/request-shapes-multi-lora-and-multimodal-image-to-embedding.svg)

**说明**：

- **API Server 进程里只做预处理，用的是 CPU**。Renderer 调用 Hugging Face 的 processor，产出两样东西：
  - **像素张量**（`pixel_values`）。图片先缩放到 1036×1036，这样边长正好是 28 的倍数；再切成边长 14 的小方块，叫 patch，每边 74 个，共 74 × 74 = 5476 个；
  - **占位的个数**。Qwen2.5-VL 把相邻的 2×2 个 patch 合成 1 个 token，所以是 5476 ÷ 4 = 1369 个。只看尺寸就能算出来，不用等模型看过图。
- **Worker 进程里，ViT 才真正看图，用的是 GPU**。ViT（Vision Transformer）是多模态模型里专门看图的那部分网络。它收下像素张量，算出 1369 个向量。文字的向量从 Embedding 表里查，图片的向量填进占位的位置，拼成一条，再交给语言模型做 Prefill。
- **发给引擎的不只是 token id**。像素张量也装进 `EngineCoreRequest`，经 EngineCore 交给 Worker。Scheduler 不看像素，只看图片占哪几个位置。

#### 1.2 processor 的三步：处理图片、展开占位符、记下位置

输入处理在 `vllm/multimodal/processing/`，由 `MultiModalRegistry`（`vllm/multimodal/registry.py`）按模型类找到对应的 `BaseMultiModalProcessor`（`processing/processor.py`）。它的 `apply()` 做三步。以 64 个 token 的文本、一张 336×336 的图、40 个 token 的问题为例：

1. **调用 HF processor**：prompt 文本和图片一起送进去，得到 token ids 和处理后的张量（`pixel_values` 等）。resize、归一化、切 patch 的逻辑直接复用 Hugging Face 的，不重写。patch 边长 14，一共 `(336 ÷ 14)² = 576` 个；
2. **展开占位符**：用 `PromptReplacement` / `PromptInsertion` 描述「把 prompt 里的 `<image>` 换成 N 个 `<image_token>`」。N 等于 encoder 输出的 embedding 数，这里是 576，prompt 变成 `64 + 576 + 40 = 680` 个 token；
3. **记下位置**：从 token ids 里提取每个占位区间，产出 `PlaceholderRange(offset=64, length=576)`（`vllm/multimodal/inputs.py`）。

```python title="PlaceholderRange dataclass"
@dataclass(frozen=True)
class PlaceholderRange:
    offset: int                          # 占位符在 prompt 中的起点
    length: int                          # 占位符长度
    is_embed: torch.Tensor | None = None # 可选掩码：length 个位置里哪些真的要填 encoder 输出
                                         # （有的模型在图像 token 之间夹换行等文本 token）
```

#### 1.3 一张图在请求里带着什么

一张图最终在请求里是一个 `MultiModalFeatureSpec`：

- `data`：处理后的张量，缓存命中时为 `None`，省掉一次进程间传输；
- `modality`：图片、视频还是音频；
- `mm_position`：上面的 `PlaceholderRange`；
- `mm_hash`：processor cache 用的哈希；
- `identifier`：encoder cache 和 prefix cache 用的哈希，默认等于 `mm_hash`。

#### 1.4 哈希与 processor cache：同一张图不重复处理

**哈希**由 `MultiModalHasher.hash_kwargs()`（`vllm/multimodal/hasher.py`）算，默认 blake3（`mm_hasher_algorithm`，FIPS 环境可换 sha256/sha512）。它对**原始输入**（PIL 图像的 mode + 像素数组，或原始字节）哈希，不是对处理后的张量——所以同一张图以不同 URL 传两次会命中，同一张图 resize 过再传不会。

**processor cache**（`vllm/multimodal/cache/`）解决的是同一张图反复出现时，HF processor 不要反复跑、张量不要反复过进程间通信。每次只把没命中的图送进 HF processor。缓存有两种（`mm_processor_cache_type`）：

| 类型 | 怎样存 | 特点 |
|---|---|---|
| `lru`（默认） | API 进程只记元数据，张量存在引擎进程；两边按同样的顺序淘汰（`LruKeyReplicatedSenderCache` / `LruKeyReplicatedReceiverCache`） | API 进程不留张量 |
| `shm` | 单写者的共享内存环形缓冲（`ShmObjectStoreSenderCache` / `ShmObjectStoreReceiverCache`） | 单个对象大小受 `mm_shm_cache_max_object_size_mb` 限制 |

Table: 两种 processor cache

默认的 `lru` 里，API 进程手上没有张量，却要判断「这张图还用不用传」。它靠的是两边按同样的规则放入和淘汰：

![processor cache 放得下 2 张图，依次来 X、Y、X、Z：API 进程只存哈希和元数据，引擎进程存张量，第三次只传 None](/img/in-post/request-shapes-multi-lora-and-multimodal-processor-cache.svg)

大小由 `mm_processor_cache_gb` 决定，默认 4 GiB。官方文档提醒总占用是 `mm_processor_cache_gb × (api_server_count + data_parallel_size)`。这是主机内存，不是显存，但多进程部署时容易忘掉。

### 2. 多模态 token 与占位符如何进入 prompt

#### 2.1 先占位、再覆盖

decoder 的输入必须是一条 `[num_tokens, hidden]` 的 embedding 矩阵。文本 token 的那几行查 embedding 表就有了，图片那几行是 ViT 算出来的。把两种来源放进一条矩阵，做法是：

1. prompt 里图片所在的位置先放 `length` 个普通的占位 token（模型专用的 image token id，重复 N 次），和文本一起查表，得到的向量**形状对、值错**；
2. 拿 encoder 的输出，按一张标出图片位置的布尔掩码，把这些行**就地盖掉**。

![先占位再覆盖：图片位置查表得到三行相同的向量，再按掩码换成 encoder 输出的 e0、e1、e2](/img/in-post/request-shapes-multi-lora-and-multimodal-mm-merge.svg)

这样 decoder 看到的仍是一条普通的 embedding 矩阵，调度器和 KV 分 block 也仍然按普通 token 计数。

```python title="_merge_multimodal_embeddings：布尔掩码就地覆盖"
# vllm/model_executor/models/utils.py（简化）
def _merge_multimodal_embeddings(inputs_embeds, multimodal_embeddings, is_multimodal):
    mm_embeds_flat = _flatten_embeddings(multimodal_embeddings)
    inputs_embeds[is_multimodal] = mm_embeds_flat.to(inputs_embeds.dtype)   # 布尔掩码就地散射
    return inputs_embeds
```

#### 2.2 掩码要处理的两种情况

**1、占位区间里可能夹着真文本。** 有的模型在每行图像 token 之间插一个换行 token，它在 `PlaceholderRange` 的区间之内，却不该被覆盖。`is_embed` 就是区间内的一张细粒度掩码，标出哪些位置真的要填 encoder 输出。

**2、chunked prefill 可以把一张图切在两个 chunk 里**（[《Scheduler》](/scheduler-batch-and-fairness.html#三chunked-prefill为什么一个-request-也不能一次吃完)：一个长 prompt 分几步算，每步只算一个 chunk）。这一步只算图的前半，就只能取 encoder 输出的前半。

两种情况叠在一起，下标就对不上了：占位区间里的第几个位置，和 encoder 输出的第几个 embedding，因为夹着的文本 token 而错位，要换算一次。

#### 2.3 例子：13 个 token 的 prompt 切成两个 chunk

占位区间是 `offset=2, length=9`，位置 6 是一个换行，encoder 一共输出 8 个 embedding e0..e7：

![占位区间、is_embed 掩码、encoder 输出下标与两个 chunk 窗口的对齐](/img/in-post/request-shapes-multi-lora-and-multimodal-placeholder-align.svg)

**说明**：

1. **换行不覆盖**：位置 6 虽然在占位区间内，但 `is_embed=0`，它保留查表 embedding，encoder 输出的下标也跳过它；
2. **chunk 2 从 e4 取起**：窗口从位置 7 开始，是占位区间里的第 `7 − 2 = 5` 个位置（从 0 数）。它前面有 5 个位置，`is_embed` 是 `1, 1, 1, 1, 0`，加起来是 4，所以从 encoder 输出的第 4 个开始。`get_embeds_indices_in_range()` 做的就是这个换算；
3. **最后覆盖**：`inputs_embeds[is_multimodal] = mm_embeds_flat`，每个 chunk 只盖自己窗口里的行。

掩码由 `EncoderRunner.gather_mm_embeddings()`（`vllm/v1/worker/gpu/mm/encoder_runner.py`）构造：对本步每个还在 prefill 的请求，找出与 `[num_computed_tokens, num_computed_tokens + num_scheduled_tokens)` 这个窗口重叠的图，只取 encoder 输出的对应片段。

> [!NOTE] encoder 输出取不到时会怎样
> encoder 输出从 `EncoderCache.encoder_outputs[identifier]` 取，这是一个普通的 `dict[str, torch.Tensor]`。取不到会报 `Encoder cache miss`。唯一的例外是投机解码的 draft 多看了一个位置、读到了尚未编码的下一张图，这时退回用查表的 embedding 起草（见[《GPU 执行（下）》](/gpu-execution-speculative-decoding.html)）。

### 3. encoder 的独立执行与预算

#### 3.1 encoder 先于 decoder 单独跑

encoder（ViT / 音频编码器）不是 decoder forward 的一部分，它在 `execute_model` 里**先于** decoder 单独跑：

1. 从 `scheduler_output.scheduled_encoder_inputs` 取出本步要编码的项；
2. 按模态分组，同模态的项拼成一个 batch，调用模型的 `embed_multimodal()`（`EncoderRunner.execute_mm_encoder()`）；
3. 输出按 `identifier` 写进 `EncoderCache.encoder_outputs`，留在显存里，等 decoder 来取。

> [!NOTE] TP 下 encoder 的两种切法
> 由 `mm_encoder_tp_mode` 选：
>
> - **`weights`（默认）**：按 TP 切 ViT 的权重；
> - **`data`**：每卡持有完整的 ViT，把图片分给各卡。ViT 很小，切权重时通信占比高，切数据往往更快；模型不支持时退回 `weights`。
>
> 视觉编码器还可以有自己的 CUDA graph（`vllm/v1/worker/encoder_cudagraph.py`）。

#### 3.2 两个预算：每步算多少，一共留多少

encoder 是单独的计算，调度器就要给它单独的预算。启动时算出两个数（`compute_mm_encoder_budget()`，`vllm/v1/core/encoder_cache_manager.py`）：

```python title="encoder 的两个预算数（简化）"
encoder_compute_budget = max(max_num_encoder_input_tokens, max_tokens_per_mm_item)
encoder_cache_size     = max(encoder_cache_size or max_num_batched_tokens, max_tokens_per_mm_item)
```

| 预算 | 管什么 | 默认值 | 能不能配 |
|---|---|---|---|
| `encoder_compute_budget` | **每一步** encoder 最多算多少个 embedding | `max_num_batched_tokens` | 不能 |
| `encoder_cache_size` | 显存里最多**留住**多少个 embedding，包括已经用完、等着被复用的 | `max_num_batched_tokens` | 能，`--encoder-cache-size` |

Table: encoder 的两个预算

两个数的单位都是 **embedding 数**，不是像素也不是字节；如果单张图或单段视频就超过了它，以单项为准。多个请求会反复问同一批图时，把 `--encoder-cache-size` 调大可以少跑 encoder，代价是从 KV 池里多划走一块显存。

#### 3.3 一张图什么时候能编码

encoder 用双向注意力，一张图必须整体编码。所以 encoder 预算的粒度是**项**，与 decoder 的 token 预算不同：**一张 1369 token 的图，encoder 要么这一步全算，要么不算；decoder 的 prefill 则可以分两步算完**。这是[《Scheduler》](/scheduler-batch-and-fairness.html#四token-budgetscheduler-每一轮到底怎么分配)里 Token Budget 模型的第一个例外。

一张图在本步被编码，要同时满足五个条件（`_try_schedule_encoder_inputs()`）：

- 它的占位区间与本步要算的 token 区间重叠；
- 不在本地的 encoder cache 里；
- 远端的 encoder cache 里也没有（只在部署了 encoder 分离时检查）；
- compute budget 够；
- encoder cache 有空间，或者能腾出空间。

#### 3.4 编码不了时，decoder 只推进到图前面

| 情况 | 调度器怎么做 |
|---|---|
| budget 或 cache 不够，本步还没算到图 | **只算图前面的文本**（`num_new_tokens = start_pos - num_computed_tokens`），图留到下一步 |
| budget 或 cache 不够，而 prefix cache 命中已经把 `num_computed_tokens` 推到了图中间 | 这一步这个请求一个 token 也不算（`num_new_tokens = 0`） |
| 设了 `disable_chunked_mm_input=True`，本步窗口只覆盖图的一部分 | 退回到图之前，不切开图；起点已经在图中间时，这一步不算。默认是 `False`，允许切 |
| 用 priority 策略，抢占了一个本步已经排好的请求 | 它扣掉的 encoder budget 加回去。默认的 FCFS 不会抢到本步排好的请求，没有这一步 |

Table: encoder 输入的调度规则

**例子**：两个请求 r1、r2 同时到，都是 64 个 token 的文本、一张 576 token 的图（两张图不同）、40 个 token 的问题，共 680 个 token。token budget 和 encoder budget 都是 1024：

| 步 | 请求 | encoder budget | token budget | 这一步算什么 |
|---|---|---|---|---|
| 1 | r1 | `1024 − 576 = 448` | `1024 − 680 = 344` | 编码图 1，prefill 全部 680 个 token |
| 1 | r2 | 剩 448，图 2 要 576，不够 | 剩 344，够算到图中间 | 只 prefill 图前面的 64 个 token |
| 2 | r2 | `1024 − 576 = 448` | `1024 − 616 = 408`（没算 r1 的 decode） | 编码图 2，prefill 剩下的 616 个 token |

Table: 两个带图请求争用 encoder budget

![第 1 步图 1 用掉 576 个 encoder 预算，剩 448 个放不下图 2，r2 只算图前面的 64 个 token；第 2 步再编码图 2](/img/in-post/request-shapes-multi-lora-and-multimodal-encoder-budget.svg)

第 1 步里 r2 的 token budget 还剩 280 个没用上：卡住它的是 encoder budget，不是 token budget。

### 4. `EncoderCacheManager`：encoder 输出的分配与释放

#### 4.1 账本里记什么

encoder 的输出张量在 Worker 进程的显存里，但**哪份有人在用、哪份可以清、什么时候通知 Worker 清**，由调度器进程里的 `EncoderCacheManager`（`vllm/v1/core/encoder_cache_manager.py`）记账。它不碰显存，账本上主要是四样东西：

| 字段 | 类型 | 含义 |
|---|---|---|
| `cache_size` / `num_free_slots` / `num_freeable_slots` | `int` | 总容量 / 空余 / 空余加可回收，单位都是 **embedding 数** |
| `cached` | `dict[mm_hash → set[request_id]]` | 哪些请求正在引用这份 encoder 输出（引用数 > 0 不可驱逐） |
| `freeable` | `OrderedDict[mm_hash → num_embeds]` | 引用数已归零、可以被驱逐的，先进先出 |
| `freed` | `list[mm_hash]` | 本步真正驱逐的，通过 `SchedulerOutput.free_encoder_mm_hashes` 通知 Worker 删除张量 |

Table: EncoderCacheManager 的字段

#### 4.2 一份输出从编码到删除

一个 `mm_hash` 在这套账里的状态迁移如下。`freeable` 与 `cached` 之间可以来回，进了 `freed` 之后 Worker 才真正释放显存：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：EncoderCacheManager 里一个 mm_hash 的状态迁移：不在 cache → 本步调度 → cached → freeable → freed
flowchart TB
  none["<b>不在 cache</b><br/>（未编码，或已被 Worker 删除）"]
  none -- "can_allocate() 通过<br/>→ allocate()<br/>两个计数都扣，引用 +1" --> sched["<b>本步 scheduled_encoder_inputs</b><br/>Worker 跑 encoder，写入 encoder_outputs"]
  sched --> cached["<b>cached#91;mm_hash#93;</b><br/>• 值：引用它的 request_id 集合<br/>• 引用数 > 0，不可驱逐<br/>• 另一个请求命中：引用 +1，不再编码"]
  cached -- "占位区间 prefill 完 /<br/>请求结束或被抢占<br/>free_encoder_input()<br/>引用归零" --> freeable["<b>freeable（FIFO）</b><br/>可被驱逐，但输出仍在显存里"]
  freeable -- "新请求引用同一张图<br/>从 freeable 摘出，引用 +1" --> cached
  freeable -- "别的图来，空间不够<br/>从 FIFO 头部驱逐" --> freed["<b>freed 列表</b><br/>随 SchedulerOutput.<br/>free_encoder_mm_hashes 下发"]
  freed -- "本步 execute_model 开头<br/>Worker 删除张量" --> none
  classDef live fill:#e8f5e9,stroke:#2e7d32;
  classDef dying fill:#fff3cd,stroke:#b8860b;
  class sched,cached live;
  class freeable,freed dying;
```

**说明**：

1. **命中**（`check_and_update_cache()`）：图已在 cache 里（另一个请求算过，或本请求上一步算过），就加引用、从 `freeable` 摘出，**不再调度 encoder**。同一张图在两个请求里只编码一次；
2. **找空间**（`can_allocate()`）：先看 compute budget，再看 `num_free_slots`；不够、但 `num_freeable_slots` 够，则从 `freeable` 里最早放进去的开始驱逐，直到够用。驱逐只是记账，Worker 在本步 `execute_model` 开头才真正删掉张量；
3. **分配**（`allocate()`）：两个计数同扣，加引用；
4. **放手**（`_free_encoder_inputs()`，每步之后）：一张图的占位区间已经全部 prefill 完，就去掉这个请求的引用，引用数归零则进 `freeable`。请求结束或被抢占时，全部放手。

第 4 步之后，这个请求不再需要这份 encoder 输出：decode 只依赖 KV。但**张量还留在显存里**，直到别的图要用空间才被驱逐；在那之前，同一张图再来可以直接用。

#### 4.3 例子：放不下时驱逐一张图

![EncoderCacheManager 的账本在一次驱逐前后的变化](/img/in-post/request-shapes-encoder-cache-ledger.svg)

**说明**：

- 例子里每张图 576 个 embedding，`cache_size` 取 2048；A 正被 r1 引用，B、C 的引用集合已空，B 先进 `freeable`；
- `num_freeable_slots` 等于空余加上 `freeable` 里的总数（320 + 576 × 2 = 1472），所以驱逐 B 不改变它，只让 `num_free_slots` 从 320 变成 896；
- `allocate(D)` 同时从两个计数里各扣 576；
- 调度器一侧只改账，B 的张量要等 Worker 收到 `free_encoder_mm_hashes` 才从 `encoder_outputs` 里删掉。

### 5. 一张图的显存：encoder 输出与 KV

#### 5.1 KV 是 encoder 输出的 20 倍

**回到前面的例子**，把 2000 token 的 system prompt 换成一张图：

| | LLaVA 类（336×336，14 px patch，24×24=576 token） | Qwen2-VL 类（1024×1024，14 px patch，2×2 合并，1369 token） |
|---|---|---|
| 占位 token | 576 | 1369 |
| encoder 输出（hidden=8192，bf16，每个 embedding 16 KiB） | `576 × 16 KiB = 9 MiB` | `1369 × 16 KiB ≈ 21 MiB` |
| 这些 token 的 KV（320 KiB/token，全部 8 卡） | `576 × 320 KiB = 180 MiB` | `1369 × 320 KiB ≈ 428 MiB` |
| KV / encoder 输出 | **20×** | **20×** |
| 占多久 | encoder 输出：prefill 完就可以被清掉 | KV：到请求结束，300 步 decode 每一步都要读 |

Table: LLaVA 类与 Qwen2-VL 类一张图的显存

**一张图真正贵的是它的 KV，不是 encoder 输出**。20 倍是这样来的：encoder 输出每个 token 只有一个 8192 维的向量；KV 是 80 层每层都存一份 K 和一份 V，每份 1024 维，`80 × 2 × 1024 ÷ 8192 = 20`。不同分辨率怎样折算成 token、encoder 自己的算量有多大，见[《多模态：vision encoder 的算量与 image token 的 KV 代价》](/multimodal-vision-encoder-cost-and-image-token-kv.html#四image-token-在-decoder-里真正的账)。

图片占的 KV 直接进[《KV Cache》](/kv-cache-memory-core.html)那套按 block 管理的体系，[《Scheduler》](/scheduler-batch-and-fairness.html)的 Token Budget 也把 1369 个占位 token 当普通 prefill token 计费。

#### 5.2 启动时要预留的两块显存

这两块都从 KV 池里划走：

- **encoder cache**：按 `encoder_cache_size` 整块预留。以 Qwen2.5-VL 为例，单图最多 16,384 个 token；视频最多 14 帧、每 2 帧合成一组，`7 × 16,384 = 114,688`，比 `max_num_batched_tokens` 的默认值大，所以 cache 大小就是 114,688 个 embedding。按本例 hidden 8192 算，每卡是 `114,688 × 16 KiB = 1.75 GiB`；用 `--limit-mm-per-prompt '{"video": 0}'` 关掉视频，只剩 256 MiB。
- **encoder 激活的峰值**：ViT 跑的时候自己也要显存。vLLM 不去推算，而是启动时用最大尺寸的假图**实测一次**，从可用显存里扣掉。`skip_mm_profiling=True` 可以跳过这一步，启动更快，但这两块显存都要自己估好、预先留出来。

### 6. 视频与音频的处理

**视频是很多帧图片**，token 数等于帧数乘每帧的 token 数，很容易几千甚至上万。vLLM 在两处处理它：

- **解码与抽帧**：`vllm/multimodal/video_decoders/` 下有 OpenCV、TorchCodec、PyNvVideoCodec（GPU 硬解）、DeepStream 几种后端，按设定的帧数抽帧；
- **剪枝**：`video_pruning_rate` 大于 0 时，丢掉冗余的 token，算法由 `video_pruning_method` 选（`evs` 或 `vidcom2`）。

**音频要看模型结构**：

- Qwen2-Audio 这类模型和图片一样，音频 encoder 的输出盖进占位位置；
- Whisper 这类 encoder-decoder 模型不同，encoder 的输出给 cross-attention 用，不占 prompt 的位置。vLLM 用 `EncoderDecoderCacheManager` 代替 `EncoderCacheManager`：所有 encoder 输入都在第一步算完，没有跨请求缓存。这类模型还会**关掉 chunked prefill 与 prefix cache**，[《Scheduler》](/scheduler-batch-and-fairness.html)、[《KV Cache》](/kv-cache-memory-core.html)的两个核心机制都用不上。

**视频自带音轨**时（Qwen-Omni 的 `use_audio_in_video`），同一段占位符同时属于视频和音频两个 feature，`gather_mm_embeddings()` 把两张掩码按位或（`|=`）合在一起。

## 四、prefix cache 隔离：block hash 要多加什么键

### 1. 只看 token id 会复用错的 KV

[《KV Cache》](/kv-cache-memory-core.html#1-block-hash链式哈希与-extra_keys)讲过，prefix cache 把 prompt 按 64 个 token 切成 block，每个 block 的哈希由上一个 block 的哈希和本 block 的 token id 算出。哈希相同，就认为 KV 相同，直接复用。

这在前面几篇都成立，因为 KV 只由权重和输入 token 决定。现在两样都可能因请求而异：

- **adapter 不同**：同样的 token 经过不同的 K、V 投影，算出的 KV 不同；
- **图片不同**：占位符的 token id 全是同一个 image token，两张不同的图会产生完全相同的 token 序列，但 KV 由图片内容决定。

只看 token id，这两种情况都会命中别人的 KV。**它不报错，也不变慢，只是答案不对**：问的是图 Y，模型看到的却是图 X。

### 2. adapter 与图片各加什么键

`hash_block_tokens()` 留了一个 `extra_keys` 参数，就是用来区分这些情况的。`generate_block_hash_extra_keys()`（`vllm/v1/core/kv_cache_utils.py`）为每个 block 收集。全部的键在[《KV Cache》](/kv-cache-memory-core.html#1-block-hash链式哈希与-extra_keys)里列过，这里只看 LoRA 和图片两种：

| 键 | 加在哪些 block 上 | 作用 |
|---|---|---|
| `("lora", lora_name, lora_path)` | 这个请求的**每个 block** | 不同 adapter 各有一条哈希链；同一个名字换了路径，也算另一个 adapter |
| `("mm", identifier, 图的起点 − block 的起点)` | 与图的占位区间**重叠的 block** | 区分不同的图，以及同一张图的不同位置 |

Table: LoRA 和图片加进 block hash 的键

哈希是链式的，一个 block 不同，后面所有 block 都不同。所以图片的键只要加在重叠的 block 上，图后面的文本 block 也自然被隔开。

### 3. 命中条件与例子

命中要同时满足三条：**token 前缀相同，adapter 相同，每个 block 里覆盖到的图和它的位置相同**。

用一个具体的请求看。R1 用 adapter a，prompt 是 64 个 token 的文本、一张 576 token 的图 X、再加 40 个 token 的问题，一共 680 个 token，前 640 个正好写满 10 个 block。之后来了四个请求，文本前缀和图片尺寸都一样：

![R1 之后的四个请求：不加键时全部命中 10 个 block，其中三个用了错的 KV；加键后只复用真正相同的 block](/img/in-post/request-shapes-multi-lora-and-multimodal-prefix-isolation.svg)

**说明**：

- **R2 同 adapter、同图，只是换了问题**：10 个 block 全部命中，只需要算最后 40 个 token。多轮对话里反复问同一张图就是这种情况；
- **R3 同 adapter、换了图**：图之前的 1 个 block 的文本还能复用，从图开始的 9 个 block 都不命中，图后面的文本即使一样也不行；
- **R4 换了 adapter**：一个 block 都不命中，哪怕图和文本完全一样。R5 不用 adapter，也是同样的结果；
- R4、R5 虽然要重算 KV，但图 X 的 encoder 输出如果还在 encoder cache 里，就不用再跑一次 encoder。encoder 默认不挂 LoRA，它的输出和 adapter 无关。

由此可以推出一条部署上的影响：**同一段 system prompt，每个 adapter 都要存一份 KV**。[《KV Cache》](/kv-cache-memory-core.html)算的共享前缀只在同一个 adapter 的请求之间共享，adapter 越多，prefix cache 的命中率越低。

### 4. 更新 adapter 权重要换一个新路径

键里放的是 adapter 的**名字和路径**，不是权重内容。如果把新权重覆盖到原来的目录，再用 `load_inplace=true` 重新加载：

- GPU 槽位里换成了新权重；
- 名字和路径都没变，旧权重算出的 KV block**仍然会命中**，新请求前半段用旧 KV、后半段用新权重。

vLLM 只在日志里打一条警告，不会清缓存。所以每次更新都放到一个新目录：

```bash title="更新 adapter：同一个名字，换一个新路径"
curl -X POST http://localhost:8000/v1/load_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{"lora_name": "support", "lora_path": "/adapters/support/v2", "load_inplace": true}'
```

路径一变，键就变了，旧的 KV block 不再命中，之后由 LRU 淘汰。在线强化学习这类频繁更新 adapter 的场景尤其要注意。

## 五、LoRA 与多模态同时使用

### 1. 一个请求走完全程

把两种扩展放进同一个请求：adapter a，64 token 的文本、一张 576 token 的图 X、40 token 的问题，一共 680 个 token。为了看清分 block，这里把 `max_num_batched_tokens` 设成 512，实例上没有别的请求，也没有可复用的 KV：

![带 adapter 和图片的一个请求走完全程：第 1 步编码整张图并 prefill 512 个 token，第 2 步 prefill 剩下的 168 个，之后每步 decode 一个 token](/img/in-post/request-shapes-multi-lora-and-multimodal-whole-flow.svg)

**说明**：

- **第 1 步**：
  - 调度器看到这一步的 512 个 token 会碰到图，于是同时安排 encoder。encoder 必须一次编完 576 个 embedding，输出 9 MiB；
  - decoder 只用到其中前 448 个，盖进占位位置；
  - 每一层照样加上 adapter a 的增量，图片位置的行也一样加。
- **第 2 步**：剩下 128 个图片 token 和 40 个文本 token。encoder 不再跑，直接从 encoder cache 取后 128 个 embedding。这一步算完，图的占位区间全部 prefill 完，encoder 输出进入 `freeable`，同时产出第一个 token。
- **decode**：每步一个 token。embedding 又回到查表，encoder 输出不再用到；LoRA 每一步都要加，图片的 KV 每一步都要读。
- **显存**：encoder 输出 9 MiB 用完就可以被清掉；prompt 的 212.5 MiB KV 里，图片占 180 MiB，一直到请求结束。

### 2. LoRA 与多模态的交叉点

默认情况下两者互不影响：adapter 只挂在语言模型上，encoder 的输出和 adapter 无关。有两个配置会让它们产生联系：

- **按模态自动挂 adapter**（`default_mm_loras`）：有的模型只要输入里有图，就得用专门的 adapter。配置之后，请求带图就自动挂上。但一个 prompt 只能用一个 adapter，图片和音频各配了一个、又同时出现时，两个都不生效。
- **encoder 也挂 LoRA**（`enable_tower_connector_lora`）：adapter 除了语言模型，还作用在视觉塔（ViT）和 connector（把 ViT 输出接到语言模型的投影层）上。这时有两处要跟着变：
  - encoder 的 batch 是按图组织的，decoder 的 batch 是按 token 组织的，所以要为 encoder 单独算一份「行 → adapter」的映射（`LoRAMappingType.TOWER` / `CONNECTOR`）；
  - encoder 的输出依赖 adapter，所以 `identifier` 要加上 adapter 的名字和路径，同一张图在两个 adapter 下是两份 encoder 输出。

  这个功能还是实验性的，只有 Qwen VL 等一部分模型支持。

### 3. 新增对象的位置与生命周期

这两种扩展一共新增了几样东西，寿命从「一步」到「整个实例」不等：

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 | 本文章节 |
|---|---|---|---|---|---|
| 渲染后的 prompt（含工具定义） | API 进程里的 chat template | CPU 侧，随请求进引擎 | 整个请求 | 引擎只看到渲染结果，看不到原始 messages | [《从 messages 到 token》](/messages-to-tokens-chat-template.html) |
| adapter 权重的 GPU 槽位 | 启动时按上限一次分配好，空着也占 | 每张卡的显存 | **整个实例**（槽位固定，里面的内容按最久未用换出） | 同一步里用这个 adapter 的请求 | 第二章第 3、5 节 |
| adapter 权重的 CPU 副本 | 调用加载接口时放进来，按最久未用淘汰 | 主机内存，每个 Worker 一份 | 比槽位里的内容长 | 换入时拷进 GPU 槽位 | 第二章第 3、4 节 |
| 这一步的「token → adapter」行号数组 | 每步按 batch 组成现算 | CPU 侧算好映射，拷到显存 | **一步** | 只有 LoRA 的 kernel | 第二章第 2 节 |
| 图片经处理器得到的张量 | API 进程里的输入处理，按内容缓存 | 主机内存 | 比单个请求长：同一张图再来可直接复用 | 随请求首次调度下发给 Worker | 第三章第 1 节 |
| encoder 的输出 | Worker 在 prefill 前跑 encoder 得到，由 EngineCore 侧按图片哈希记账 | 张量在显存，账在 CPU 侧 | 这张图的占位 token 全部 prefill 完就可以清掉；没被挤出之前，同一张图再来可以复用 | 本实例的请求可按哈希共用同一份 | 第三章第 4 节 |
| 标记哪些位置要被覆盖的布尔掩码 | 每步现算 | CPU 侧填好，拷到显存 | **一步** | 只有覆盖 embedding 那一步 | 第三章第 2 节 |
| block hash 里多出来的那个键 | 算 block hash 时一起算 | CPU 侧，在 block 的元数据里 | 跟着 block | 只有调度器，Worker 不知道隔离这件事 | 第四章第 2 节 |

Table: 输入变化带进来的新对象及其生命周期

**说明**：

1. **adapter 的显存是启动时就占住的，图片的显存是跟着请求走的**。所以 multi-LoRA 的容量规划在启动参数里做完，多模态的容量规划必须按负载估算；
2. **encoder 输出用完就可以清，长期占着显存的是图片占位 token 的 KV**（[第三章第 5 节](#5-一张图的显存encoder-输出与-kv)）。

### 4. 两个扩展的开销对照

把第二章第 5 节和第三章第 5 节的数字放到一张表里（仍是前面的例子：Llama-3-70B、8×H100、TP=8）：

| | multi-LoRA | 多模态 |
|---|---|---|
| **显存：静态** | 按 `max_loras × max_lora_rank` 一次分配：8 个 rank-16 槽位 ≈ **1.44 GB / 卡**，等于 35K token 的 KV 或 15 个例子请求<br/>CUDA graph 多录一套 | encoder 激活峰值：启动时实测，从可用显存里扣掉<br/>encoder cache 按上限预留：Qwen2.5-VL 默认 114,688 个 embedding ≈ 1.75 GiB，只收图片时 16,384 个 = 256 MiB |
| **显存：动态** | fp32 中间缓冲 `[num_slices, tokens, r]`，每层 KiB 级 | 一张图的 encoder 输出 9–21 MiB，放在预留的 encoder cache 里<br/>**它占的 KV 180–428 MiB、活全程**（20×） |
| **主机内存** | `max_cpu_loras × 414 MB` × Worker 数 | processor cache `4 GiB × (api_server_count + data_parallel_size)` |
| **计算与 launch** | FLOPs +0.3%<br/>**+640 次 kernel launch / 步**（4 个线性层 × 2 × 80 层），必须进 CUDA graph<br/>每步一次 `sort` + `unique` | encoder 是 decoder 之前的一次独立 forward，可有自己的 CUDA graph<br/>占位 token 的 decoder 计算与普通 token 相同 |
| **调度新约束** | 运行中的 adapter 个数 ≤ `max_loras`，超出的 waiting 请求被跳过，冷门 adapter 可能一直等<br/>重新读盘时整个 batch 一起等 | 每步的 encoder 计算有预算，一张图整体编码不可拆<br/>预算不够则只推进到图之前，甚至一个 token 都不算<br/>encoder-decoder 模型关闭 chunked prefill 与 prefix cache |
| **正确性 / 隔离** | block hash 加 adapter 的名字和路径：同一前缀在不同 adapter 下是两条哈希链、两份 block | block hash 加图片哈希与偏移：相同 token 序列、不同图，从图开始全部不命中 |

Table: multi-LoRA 与多模态的开销对照

## 六、放到 PD 分离与其他硬件上

只用 LoRA，或者只带图片，也会遇到这一章的问题。

### 1. PD 分离：adapter 两边都要，图片只要一边

**PD 分离**（prefill 和 decode 放在两个实例上，算完的 KV 从 P 传到 D，见[《PD 分离》](/prefill-decode-disaggregation.html)）下，两种扩展各有要注意的地方：

- **两个池要有同样的 adapter**：D 每一步 decode 都要乘 adapter，所以 P 和 D 都要加载它，名字、路径、权重都要一致。`max_loras` 也要一起规划：D 上的槽位名额满了，请求会先在 D 的 waiting 队列里等，还没开始拉 KV，P 上的源 block 就一直占着。
- **图片只在 prefill 时用到**：D 拿到 KV 就够了，不需要像素，也不需要 encoder 输出；它只要知道每张图占多少个占位 token。所以图片张量不必在两边各处理一遍。
- **encoder 可以再拆出来，单独成一个池**：
  - `--mm-encoder-only` 让一个实例只跑 encoder，不加载语言模型；
  - `ECTransferConfig` 配置 encoder 输出怎样传给 prefill 实例，连接器有共享文件系统的示例实现，也有走 RDMA 的 Mooncake；
  - 一张图的 encoder 输出只有 9–21 MiB，是 KV 的 1/20，传一次的代价不大。换来的是 encoder 的激活峰值不再和 prefill 抢显存，图片多的负载可以单独加 encoder 实例。

### 2. 其他硬件：要重新实现什么

**其他硬件**上，要重新实现的是两样东西：

- **LoRA 的两个 kernel**：vLLM 按平台选实现（`get_punica_wrapper()`），GPU 用 Triton，CPU 用 PyTorch 算子，XPU 有自己的一套。新硬件可以先退回 PyTorch 实现，能跑但不如一次 launch 处理全部 adapter 快；
- **ViT 的注意力**：encoder 没有 KV Cache，用的注意力后端和 decoder 不是同一个，要单独选（`mm_encoder_attn_backend`）。

平台接口怎样组织见[《硬件形态的扩展》](/hardware-shapes-platform-and-plugins.html)。

## 七、本文小结

- 执行链路有三个隐含假设：batch 内所有 token 乘同一份权重、输入 embedding 靠查表、相同的 token 前缀 KV 就相同。multi-LoRA 让第一条不成立，多模态让第二条不成立，两者都让第三条不成立。
- **multi-LoRA 用一个 kernel 处理全部 adapter**：`lora_shrink` / `lora_expand` 的 grid 多开一维遍历 adapter，用排好序的行号去 gather 各自的行，token 本身不重排。FLOPs 只多约 0.3%，但每步多 640 次 kernel launch。
- **adapter 权重放在启动时分配好的槽位里**：大小由 `max_loras × max_lora_rank` 决定，与实际加载几个无关，例子里约 1.44 GB/卡，等于 15 个请求的 KV。CPU 和 GPU 各一层 LRU；加载在调用 API 时完成，两层都被挤出才会重新读盘，那时整个 batch 一起等。
- **`max_loras` 也是调度约束**：运行中的 adapter 已满时，用其他 adapter 的请求被跳过，冷门 adapter 可能一直等。CUDA graph 默认按有无 LoRA 各录一套；基座量化不影响 LoRA 路径。
- **多模态先占位、再覆盖**：HF processor 做预处理，占位 token 查表得到形状对、值错的 embedding，再按布尔掩码盖上 encoder 输出。chunk 边界可以切在一张图中间。
- **encoder 有自己的预算和缓存**：一张图必须整体编码，预算不够就只推进到图之前，这是 Token Budget 模型的第一个例外。输出在图 prefill 完后可以清掉，没被挤出之前还能复用。
- **一张图贵在它的 KV**：约为 encoder 输出的 20 倍，一直占到请求结束。
- **prefix cache 靠 block hash 里的键隔离**：adapter 的名字和路径加在每个 block 上，图片哈希与偏移加在与图重叠的 block 上。键里没有权重内容，所以更新 adapter 要换一个新路径。
- 放到 PD 分离上，P 和 D 都要有同样的 adapter；图片只在 prefill 时用到，encoder 还可以单独成一个池。

## 八、自测

1. `max_loras = 8`、`max_lora_rank = 16`、Llama-3-70B TP8 全部线性层挂 LoRA：每卡的 LoRA 槽位占多少显存？与实际加载几个 adapter 有关吗？

   <details markdown="1"><summary>答案</summary>

   约 1.44 GB / 卡，等于 15 个请求的 KV。与加载几个无关：槽位按 `max_loras × max_lora_rank` 在启动时分配，加载 1 个还是 8 个都占这么多。

   </details>

2. 一个 batch 里 3 个请求用 adapter A、5 个用 B、2 个不用，`lora_shrink` kernel 怎么处理？

   <details markdown="1"><summary>答案</summary>

   token 按槽位号排序，记下每段的起止；grid 第三维遍历各组，每个 program 用行号 gather 自己那几行做 $$x A^T$$；不用 LoRA 的 2 个请求那一组 `lora_id == -1`，program 直接返回。一次 launch 处理全部 adapter，不按 adapter 循环。

   </details>

3. 一个 adapter 已经用 API 加载成功，过了一阵再来请求，却让整个 batch 停了几秒，可能是什么原因？同一时间，另一个冷门 adapter 的请求一直排不上，又是为什么？

   <details markdown="1"><summary>答案</summary>

   - 停顿：这个 adapter 已经被挤出 GPU 槽位和 CPU 缓存，要重新读盘。加载在引擎主循环里同步做，整个 batch 都在等。把 `max_cpu_loras` 设得比在线的 adapter 个数大可以避免。
   - 排不上：运行中的请求已经用满 `max_loras` 个 adapter，用其他 adapter 的 waiting 请求会被跳过；热门 adapter 一直有流量，名额就一直空不出来。

   </details>

4. 一张图的 encoder 输出、它的 image token 在 decoder 里的 KV，哪个大、哪个活得久？chunked prefill 能把图切在中间吗？

   <details markdown="1"><summary>答案</summary>

   KV 约是 encoder 输出的 20 倍，且一直占到请求结束；encoder 输出在图 prefill 完后就可以清掉。能切：decoder 一侧按掩码只取本步需要的那一段 embedding。但 encoder 必须整张图一次算完，`encoder_compute_budget` 不够时，这一步只推进到图之前。

   </details>

5. block hash 为什么要带 adapter 的名字和路径、图片的哈希与偏移？漏掉会怎样？把新权重覆盖到原目录再重新加载，又会怎样？

   <details markdown="1"><summary>答案</summary>

   同样的 token 前缀在不同 adapter 下 KV 不同，同样的占位 token 在不同图片下 KV 也不同。漏掉键就会复用别人的 KV，不报错，但输出是错的。覆盖原目录再加载时，名字和路径都没变，键也不变，旧权重算出的 KV 仍会命中；所以更新权重要放到新路径。

   </details>

[^q0]: 有三处不再成立：
    - **batch 内所有 token 乘同一份权重**：multi-LoRA 下，每行 token 还要乘自己 adapter 的 $$\Delta W = BA$$；
    - **输入 embedding 靠查表**：多模态下，图片位置的 embedding 由 encoder 算出来，一张图必须整体编码；
    - **相同的 token 前缀 KV 就相同**：同样的前缀在不同 adapter、不同图片下 KV 不同。

    详见[第一章](#一总览三个隐含假设)。

[^q1]: 处理方法与代价：
    - **multi-LoRA**：一个 kernel 按行号 gather 处理全部 adapter；adapter 权重放在启动时分配好的槽位里，两级 LRU 换入换出。代价是每卡约 1.44 GB（例子里 8 个 rank-16 槽位，等于 15 个请求的 KV），和每步多 640 次 kernel launch，FLOPs 只多约 0.3%；
    - **多模态**：encoder 单独算预算，输出按图片哈希缓存，再用布尔掩码盖进占位位置。代价主要是图片 token 的 KV，约为 encoder 输出的 20 倍，占到请求结束；
    - **隔离**：两者都在 prefix cache 的 block hash 里加键。

    详见[第二章](#二multi-lora同一个-batch每一行乘不同的权重)、[第三章](#三多模态图片位置的-embedding-来自-encoder)、[第四章](#四prefix-cache-隔离block-hash-要多加什么键)、[第五章第 4 节](#4-两个扩展的开销对照)。
