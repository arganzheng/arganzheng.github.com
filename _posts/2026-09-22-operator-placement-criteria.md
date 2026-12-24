---
layout: post
series: operator-engineering
title: "算子工程（05）：算子的放置判据"
subtitle: "Where an Operator Belongs: Six Placement Criteria and Verdicts on Real Operators"
tags: [Operator, Kernel, vLLM, SGLang, FlashInfer, DeepGEMM, Architecture, AI-Infra]
catalog: true
---

> **更新 @2026-12-25**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期），SGLang 是 v1.0.0，FlashInfer 是 0.7.6.post1。算法收敛、接入方式这两条判据要看变化过程，相应的地方保留了旧版本的数。

[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)把算子库分成四层：硬件厂商库、独立领域库、框架与编译器、引擎专属，并把一步 decode 的每个算子归了位。归位回答的是「现在在哪一层」；这一篇回答「应该在哪一层」：一个新算子来了，是留在引擎里、放进独立的算子库、交给编译器，还是推给硬件厂商。

四层按作用范围从大到小排：

| 层 | 例子 | 谁维护 | 发版间隔 |
|---|---|---|---:|
| 硬件厂商库 | cuBLAS、cuDNN、NCCL | NVIDIA | NCCL 约 14 周 |
| 独立领域库 | FlashInfer、FlashAttention、DeepGEMM、TE | 领域团队或社区 | FlashInfer 约 1.5 周，TE 约 4 周 |
| 框架与编译器 | PyTorch 的 ATen 算子、Inductor 生成的 Triton kernel | PyTorch 团队 | 约 8 周 |
| 引擎专属 | vLLM 的 `csrc`、SGLang 的 `sglang-kernel` | 引擎团队 | 2 周出头 |

Table: 算子库的四层（发版间隔按 2026 年各库 tag 日期算）

下层被上层依赖，依赖只往作用范围更大的层指：vLLM 调 FlashInfer，FlashInfer 调 cuBLAS，反过来不行。一个算子「放在哪一层」，就是它的源码和发版归哪个仓库管、哪些上层能直接调用它。

例子沿用那一篇的场景：vLLM v0.35.0，两块 H100，[TP](# "tip: Tensor Parallelism，张量并行：把一层的权重切到多块卡上，每块卡算一部分。TP=2 时 Llama 3 8B 的 8 个 KV head 每卡分到 4 个。")=2，Llama 3 8B，只改一处：权重换成 FP8 块量化格式，每 128 × 128 个权重共用一个 scale，激活在前向时按每 1 × 128 个元素一个 scale 现场量化。FP8 是每个数只占 1 字节的浮点格式（这里用 E4M3：4 位指数、3 位尾数，最大值 448）；scale 是一个 fp32 缩放因子，真实值 ≈ FP8 值 × scale。一组数共用一个 scale，取法是让组里绝对值最大的数正好映射到 448 附近。块越小，scale 越多、精度越好，128 是精度和 scale 开销之间的折中。batch 为 64 的一步 decode 里（每个请求这一步只算 1 个新 token，所以矩阵的行数 M = 64），一层 decoder 有两个算子挨在一起：

- 投影 GEMM：FP8 块量化线性层的候选实现里，M ≥ 32 时用的是 [DeepGEMM](# "tip: DeepSeek 开源的 FP8 GEMM 库，含稠密 GEMM、MoE 的分组 GEMM 等 kernel，在用户机器上 JIT 编译。vLLM 把它的源码编进自己的 wheel，v0.35.0 取自 vLLM 组织维护的分支。") 的 `fp8_gemm_nt`。vLLM 在 `vllm-project/DeepGEMM` 维护一份分支，按提交钉住、编进自己的 wheel，但这个 kernel 的契约由 DeepGEMM 定；
- KV 写入：`reshape_and_cache_flash`，vLLM 自己写在 `csrc` 里、自己维护的 CUDA kernel。

两个都是手写的 CUDA kernel，都在同一块 H100 上、同一步里跑，一个交给了外部库，一个留在引擎里。本文的核心问题是：

> **一个新写的高性能算子，应该留在引擎里、放进独立的算子库、交给编译器，还是推给硬件厂商？[^q0] `reshape_and_cache` 为什么留在 vLLM 里，而 FP8 block GEMM 可以交给 DeepGEMM？[^q1]**

> **先看算子的参数里有没有引擎私有的状态：有，它就离不开引擎；没有，再看复用、收敛、硬件亲和、发版节奏和维护人，决定它往下放到哪一层。**

## 一、总览

本文按**先立判据，再校准，再定规则，最后逐个判定**来组织。第二章给出六条判据，每条说明在源码里查什么；第三章拿开头那对算子校准判据，看六条判据怎样把两个都是手写 kernel 的算子分到两层；第四章处理判据之间的冲突，给出以状态耦合为准的理由和一张判定流程；第五章用流程判定七个真实算子，每个都给出源码证据；第六章反过来看放错层的代价，以及怎样确认运行时实际用了哪一层的实现。第二章的每条判据都配一个决策例子和一个放错的代价，数字都按开头的场景算。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从六条判据到逐个判定
flowchart TB
    subgraph GC["判据（第二、三章）"]
        direction TB
        C2["<b>六条判据（第二章）</b><br/>• 先看状态：与引擎私有状态的耦合<br/>• 再看去处：复用、收敛、硬件亲和、节奏、维护"]
        C3["<b>一对对照（第三章）</b><br/>• reshape_and_cache_flash 留在引擎<br/>• fp8_gemm_nt 交给 DeepGEMM"]
        C2 -- "用一对算子校准判据" --> C3
    end
    C4["<b>冲突时以状态耦合为准（第四章）</b><br/>• 为什么状态耦合优先：接口代价、格式归属、不变量<br/>• 把无状态的部分拆出去：库定义接口，引擎写翻译层<br/>• 判定流程"]
    subgraph GU["应用（第五、六章）"]
        direction TB
        C5["<b>逐个判定（第五章）</b><br/>• 七个算子：谁定义、谁调用、依赖哪些私有结构<br/>• 判定总表"]
        C6["<b>放错层的后果（第六章）</b><br/>• 放得太低：等下层、补不上<br/>• 放得太高：各写一份<br/>• 排查：运行时实际用了哪一层"]
        C5 -- "反过来看判错的代价" --> C6
    end
    C3 -- "判据指向不同的层时听谁的" --> C4
    C4 -- "按流程判定真实算子" --> C5
    classDef def fill:#fff3e0,stroke:#b45309
    classDef rule fill:#e3f2fd,stroke:#1565c0
    classDef use fill:#e8f5e9,stroke:#2e7d32
    class C2,C3 def
    class C4 rule
    class C5,C6 use
```

**说明**：

- **判据 ① 六条判据**：先看与引擎私有状态的耦合，再看复用、收敛、硬件亲和、节奏、维护，每条说明在源码里查什么（[第二章](#二六条判据)）。
- **判据 ② 一对对照**：用 `reshape_and_cache_flash` 与 `fp8_gemm_nt` 校准判据，看两个都是手写 kernel 的算子怎样分到两层（[第三章](#三一对对照kv-写入与-fp8-块量化-gemm)）。
- **规则：冲突时以状态耦合为准**：判据指向不同的层时以状态耦合为准，状态能拆的先拆，最后给出判定流程（[第四章](#四判据冲突时以状态耦合为准)）。
- **应用 ① 逐个判定**：按流程判定七个真实算子，每个给出源码证据，合成判定总表（[第五章](#五逐个判定七个算子)）。
- **应用 ② 放错层的后果**：放得太低要等下层、补不上，放得太高各写一份；最后给出确认运行时用了哪一层的排查方法（[第六章](#六放错层的后果)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 六条判据 | 与引擎私有状态的耦合（-1 补齐行的反例）<br/>跨框架复用<br/>算法收敛程度<br/>硬件亲和度（算术强度）<br/>发版与交付节奏（到达用户的天数）<br/>维护归属 |
| 三 | 一对对照 | `reshape_and_cache_flash` 的参数从哪里来<br/>两个引擎的 KV 写入约定<br/>`fp8_gemm_nt` 的参数<br/>六条判据逐条对照 |
| 四 | 判据冲突时以状态耦合为准 | 冲突的样子<br/>为什么状态耦合优先<br/>把无状态的读路径拆出去<br/>判定流程与九个算子的路径 |
| 五 | 逐个判定七个算子 | KV 写入、FP8 块量化 GEMM、decode attention、RMSNorm、custom all-reduce、MoE、采样<br/>判定总表 |
| 六 | 放错层的后果 | 放得太低<br/>放得太高<br/>排查：一个算子实际落在哪一层 |
| 七 | 本文小结 |  |
| 八 | 自测 | 9 道题 |

Table: 本文的章节安排

## 二、六条判据

每条判据都写成一个可以在源码里查的问题。读数用两种口径：一个算子在这条判据上读数「高」，指它把算子往哪一层推。

### 1. 与引擎私有状态的耦合

**问题**：算子的参数里，有没有只有这个引擎才知道含义的东西？

查法是把算子的 schema 逐个参数过一遍，问每个参数是谁产出的：

- 由本层的数学计算产出（激活、权重、输出），是**通用参数**，任何框架都能造出来；
- 由引擎的调度器、缓存管理器、并行状态或部署配置产出（块号、slot 编号、KV 的存储格式、进程组、CUDA Graph 捕获时登记的地址、每个请求的随机数种子），是**私有状态**，换一个引擎就是另一套含义。

这里的「私有」不是指代码不公开，而是指**格式由这个引擎定义、随这个引擎变化**。vLLM 的 KV 写入用 -1 表示「这个 token 不写」，SGLang 把同样的 token 指向一个预留的 0 号 slot：同一件事，两个引擎各有一套约定（第三章第 2 节）。

拿 KV 写入的位置参数 `slot_mapping` 看一个私有约定是怎样来的。vLLM 把 KV cache 切成固定大小的块（`block_size` 默认 64 个 token，本文的例子为了好画都取 16），每个 token 的 K、V 占一个 slot，slot 号 = 块号 × `block_size` + 块内位置。请求 A 的 `block_table` 是 `[7, 3]`，它的第 21 个 token 位置是 20，落在第 20 // 16 = 1 个块（块 3）的第 20 % 16 = 4 格，slot 号是 3 × 16 + 4 = 52。这一步还要过一道 [CUDA Graph](# "tip: 把一串 kernel 的启动录下来、之后按同样的形状整串重放，省掉每个 kernel 的 CPU 启动开销。只能重放录过的 batch 大小，vLLM 默认录 1、2、4、8、16、24……") 补齐：65 个请求要补到录过的 72 行，多出的 7 行不是真 token，`slot_mapping` 里写 -1，写入 kernel 见到负数就跳过。

-1 是 vLLM 定的约定，换一个不知道它的实现会怎样？用一行通用的 PyTorch 下标写入代替写入 kernel，在 8 个 slot 的玩具缓存上试：

```python title="补齐行的 -1 交给通用下标写入（玩具：2 块 × 每块 4 个 slot）"
import torch

cache = torch.zeros(8, 2)              # 8 个 slot，每个 slot 存 2 个数
cache[7] = torch.tensor([9., 9.])      # slot 7 是请求 B 已经写好的 token
key = torch.tensor([[1., 1.], [2., 2.], [3., 3.], [0., 0.]])  # 3 个真 token + 1 个补齐行
slot_mapping = torch.tensor([4, 5, 6, -1])

c1 = cache.clone()
# !ref generic
c1[slot_mapping] = key
print("通用下标写入后 slot 7:", c1[7].tolist())

c2 = cache.clone()
# !ref skip +1
keep = slot_mapping >= 0
c2[slot_mapping[keep]] = key[keep]
print("跳过负数后   slot 7:", c2[7].tolist())
```

在一台 Intel Mac、PyTorch 2.2.2（CPU）上的输出：

```text
通用下标写入后 slot 7: [0.0, 0.0]
跳过负数后   slot 7: [9.0, 9.0]
```

![补齐行的 -1 交给通用下标写入与交给 vLLM 写入 kernel 的结果（玩具：8 个 slot）](/img/in-post/operator-placement-criteria-neg-slot.svg)

**说明**：

- [通用下标写入](#generic)按 Python 的习惯把 -1 读成「最后一个」，补齐行的 `[0, 0]` 盖掉了请求 B 存在 slot 7 的 K。没有报错，没有警告，请求 B 下一步读到的是错的 K；
- vLLM 的 `reshape_and_cache_flash_kernel` 第一件事是 `if (slot_idx < 0) return;`，Triton 版 `triton_reshape_and_cache_flash` 也有同样一行，等价于[先滤掉负数再写](#skip)；
- 换到真实规模：Llama 3 8B、TP=2 时每卡 4 个 KV head，一个 token 一层的 K、V 是 4 × 128 × 2 × 2 B = 2 KiB，32 层共 64 KiB。**一个不认识 -1 的写入实现，每个补齐行每步悄悄改坏另一个请求 64 KiB 的 KV**；
- vLLM 自己也在这个约定上出过坑：算 `slot_mapping` 的 `_compute_slot_mappings_kernel` 注释写着，补齐区要从真实 token 数开始写 -1，因为 chunked prefill 时补齐区里可能还留着上一块的有效 slot 号。只有引擎知道补齐区里会残留什么。

**决策例子**：拿两个算子的 schema 逐个参数问「谁产出的」。

| 算子 | 参数 | 产出者 | 判断 |
|---|---|---|---|
| `vllm_ir.rms_norm` | `x`、`weight`、`epsilon`、`variance_size` | 上一层的输出、模型权重、模型配置里的常数 | 全是通用参数：无私有状态，可以往下放 |
| `reshape_and_cache_flash` | `key`、`value` | 本层的 K、V 投影 | 通用参数 |
| ^^ | `key_cache`、`value_cache`、`slot_mapping`、`kv_cache_dtype`、`k_scale`、`v_scale` | attention 后端、调度器、部署配置、`Attention` 层 | 六个私有状态：离不开 vLLM |

Table: 两个算子的参数逐个追到产出者（vLLM v0.35.0）

读数高，算子就离不开定义这份状态的引擎。

### 2. 跨框架复用

**问题**：有几个框架或引擎需要同一个契约的实现？

查法是到其他框架的源码里找同一个计算的实现或调用：

- DeepGEMM 在 vLLM v0.35.0 里按提交构建进 wheel，SGLang v1.0.0 依赖 `sgl-deep-gemm==0.2.9`，FlashInfer 0.7.6.post1 的 MoE 专家并行后端也调用它；
- FlashInfer 的 `top_k_top_p_sampling_from_*` 同时被 vLLM 与 SGLang 的采样器调用；
- vLLM 的 `reshape_and_cache_flash` 没有别的使用方，SGLang 写的是自己的 `store_cache`。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：三个契约各有几个使用方（vLLM v0.35.0、SGLang v1.0.0、FlashInfer 0.7.6.post1）
flowchart LR
    subgraph USERS["使用方"]
        direction TB
        FM["<b>FlashInfer</b><br/>• MoE 专家并行后端"]
        V["<b>vLLM</b>"]
        SG["<b>SGLang</b>"]
    end
    subgraph IMPL["实现"]
        direction TB
        DG["<b>DeepGEMM</b><br/>• FP8 块量化 GEMM"]
        FS["<b>FlashInfer 采样</b><br/>• top_k_top_p_sampling_from_*"]
        RC["<b>reshape_and_cache_flash</b><br/>• vLLM 的 csrc"]
        SC["<b>store_cache</b><br/>• SGLang 的 JIT kernel"]
    end
    FM --> DG
    V --> DG
    SG --> DG
    V --> FS
    SG --> FS
    V --> RC
    SG --> SC
    classDef sh fill:#e8f5e9,stroke:#2e7d32
    classDef own fill:#fde7e9,stroke:#c62828
    class DG,FS sh
    class RC,SC own
```

**说明**：

- 指向同一个方框的箭头数就是复用读数：绿色的 DeepGEMM 3 个使用方、FlashInfer 的采样 kernel 2 个，红色的两个 KV 写入 kernel 各 1 个；
- 两个 KV 写入 kernel 做的是同一件事（把本步的 K、V 按位置写进分页缓存），却各写一份，因为两个引擎的缓存格式不同（第三章第 2 节）：**复用要看契约是否相同，不是看功能是否相同**。

**决策例子**：top-k / top-p 采样 kernel。它的参数是 logits、每个请求的 k 和 p，vLLM 的 `Sampler.sample` 和 SGLang 的采样器都调同一组 FlashInfer 函数，复用读数 2；契约多年不变（从概率分布里截掉 top-k / top-p 之外的词再抽样）。复用高、契约一致，所以 kernel 放在 FlashInfer，一处修好两个引擎都受益。

**放错的代价**：复用高的算子留在某一个引擎里，另一个引擎就复制一份。SGLang 的 custom all-reduce CUDA kernel 注明「Adapted from vllm v0.8.2」（2025-03-24），现在 SGLang 的版本 799 行、vLLM 的 364 行；SGLang 后来又重写了一版 `CustomAllReduceV2`，在 CUDA 上默认用它，同一类 kernel 一共维护着三份。MoE 的 Triton kernel 也是这样，vLLM 和 SGLang 的调优配置各有 369 和 405 个，同一块 GPU 要调两遍（第六章第 2 节）。

读数高，算子值得放到作用范围更大的层，修一个 bug 所有使用方都受益；读数低，放下去也没有第二个使用方分摊维护。

### 3. 算法收敛程度

**问题**：这个算子的契约（参数、数据格式、数学语义）还在变吗？

查法是看契约在最近几个版本里的变化：

- vLLM 的 KV cache 存储类型 `CacheDType` 在 v0.10.0（2025-07-23）有 5 种取值，v0.18.0（2026-03-19）8 种，v0.20.0 15 种，v0.28.0（2026-08-24）17 种，v0.35.0（2026-12-07）23 种：一年多里加了按 token 与 head 分组量化的 int4 / int8 / fp8、NVFP4，还有几种 turboquant 和 octave。`reshape_and_cache_flash` 的 `kv_cache_dtype` 参数每多一种取值，写入 kernel 就要多一个分支；
- FP8 块量化 GEMM 的契约是「FP8 激活加每 1 × 128 一个 scale，乘以 FP8 权重加每 128 × 128 一个 scale，输出 bf16」。vLLM 的 `DeepGemmFp8BlockScaledMMKernel.can_implement` 只接受激活分组 `GroupShape(1, 128)`，给 FlashInfer 实现写的 `can_implement` 做同样的检查：两家库实现的是同一个契约。

![vLLM 的 KV 存储类型 CacheDType 的取值个数（v0.10.0 到 v0.35.0）](/img/in-post/operator-placement-criteria-dtype-growth.svg)

**说明**：

- 16 个半月（2025-07-23 到 2026-12-07）多了 18 种取值，平均不到一个月一种；每种都要写入 kernel 加一个分支（量化方式、scale 的形状、每个 slot 的字节数都不同），读这份 KV 的 attention kernel 也要跟着认它；
- 新取值跟着模型和部署需求来：`fp8_ds_mla` 只有 DeepSeek 稀疏 MLA 的几个后端（`flashmla_sparse` 等）认，`nvfp4` 是每个数 4 位的 NVIDIA FP4 格式，`int4_per_token_head` 再把 KV 压到每个数半字节。**契约的变化速度由模型的变化速度决定**，不由算子本身决定。

**决策例子**：v0.20.0 加 `nvfp4` 这种 KV 存储类型，写入那一半放在哪？契约（每个 slot 存什么、scale 放在哪）刚出现、下一版可能还要改（v0.28.0 又加了 `nvfp4_4over6`），按这条判据先放在引擎里，随 vLLM 两周多一版迭代。v0.32.0 起，Hopper 上的 `nvfp4` 写入改由 FlashInfer 来做（第四章第 3 节）。另一边，FP8 块量化 GEMM 的契约固定是激活 1 × 128、权重 128 × 128 各一个 scale，DeepGEMM 和 FlashInfer 两个实现的 `can_implement` 都按这个形状检查，可以交给领域库。

**放错的代价**：假设 KV 写入一开始就放在 FlashInfer，18 种新取值每一种都要走「FlashInfer 改 kernel、发版、vLLM 改钉版本、vLLM 发版」，按第 5 节的数，每种最晚 38 天才能用；而 vLLM 自己加，最晚 23 天。

读数高（契约稳定），算子才适合交给发版慢、改接口贵的下层；还在变的契约放下去，每变一次都要下层配合发版。

### 4. 硬件亲和度

**问题**：性能是否依赖某一代硬件的专有指令或互联，每换一代硬件就要重写？

查法是看它的构建目标和启用条件：

- vLLM 构建 DeepGEMM 时按 CUDA 版本为 `9.0a`、`10.0f`、`12.0f` 等架构分别编译（`cmake/external_projects/deepgemm.cmake`），带 `a` / `f` 后缀的架构只在对应的一代或一族 GPU 上能跑；
- custom all-reduce 依赖卡间的 P2P 直连：`should_custom_ar` 的注释写着，4 块以上没有 NVLink 的卡上，它比 NCCL 快不了多少，所以只在两卡或全互联时启用；
- RMSNorm 是逐元素计算加一次规约，带宽受限，用原语写就够：开编译时 Inductor 把原语和前后的算子融合成一个 Triton kernel，这是 vLLM 的默认做法（[《算子的实现路线》的「编译器自动融合」](/operator-implementation-routes.html#1-编译器自动融合inductor-把原语融成一个-kernel)）。

架构号后缀的含义：`9.0a` 里的 `a` 表示只在这一代芯片上有的指令（Hopper 的 [WGMMA](# "tip: Warp Group Matrix Multiply-Accumulate，Hopper 上由 4 个 warp 一起发起的异步矩阵乘指令，FP8 GEMM 要靠它跑满张量核。") 只能用 `sm_90a` 编译），编出来的代码换到别的架构上不能跑；`f` 表示同一族芯片都能跑的指令子集（CUDA 12.9 起有）。vLLM 给 DeepGEMM 编的是 `9.0a`、`10.0f`、`10.7f`（CUDA 13.4 起）、`12.0f` 四份，每份要求的最低 CUDA 版本都不一样：**硬件亲和度高的算子，每多一代硬件就多一份要编、要测、要调的代码**。

判断一个算子吃不吃硬件，先算它在真实形状下是算力受限还是带宽受限。算术强度 = 浮点运算次数 ÷ 读写显存的字节数；H100 SXM 的 FP8 稠密算力 1979 TFLOPS、显存带宽 3.35 TB/s，两者之比约 591 FLOP/B，算术强度高于它时速度由算力决定，低于它时由带宽决定。代进开头的场景（qkv_proj：K = 4096，每卡 N = 3072）：

| 算子与场景 | 计算量 | 读写字节 | 算术强度（FLOP/B） | 算力下限 | 带宽下限 |
|---|---:|---:|---:|---:|---:|
| FP8 qkv_proj，decode（M = 64） | 1.61 GFLOP | 13.2 MB | 122 | 0.81 µs | 3.96 µs |
| FP8 qkv_proj，prefill（M = 8192） | 206 GFLOP | 97.5 MB | 2114 | 104 µs | 29.1 µs |
| RMSNorm，decode（`[64, 4096]` bf16） | 约 1 MFLOP | 1.06 MB | 约 1 | 可忽略 | 0.32 µs |

Table: 两个算子在 H100 SXM 上的算术强度与时间下限（字节按每个张量读写一遍算；FP8 1979 TFLOPS、3.35 TB/s 取自 NVIDIA H100 SXM 规格）

**说明**：

- 同一个 FP8 GEMM，decode 时被 12 MiB 的权重读取卡住，prefill 时被算力卡住。一份 kernel 要同时把两种情况做到接近下限：decode 要让 [TMA](# "tip: Tensor Memory Accelerator，Hopper 起的硬件单元，按描述符在显存和共享内存之间搬整块数据，不占线程。") 把权重流水线式地搬进来，prefill 要让 WGMMA 一直有活干，这两样都是 Hopper 起才有的硬件，到了 Blackwell 又换成另一套指令。这就是它值得交给按硬件代际持续调的领域库的原因；
- RMSNorm 每个元素读一次写一次，算术强度约 1，任何实现都被带宽卡住，0.32 µs 的下限谁写都一样。Inductor 从原语生成的 kernel 已经能把带宽用起来，还能顺手和前后的逐元素操作融在一起，所以交给编译器。

**决策例子**：一个新算子要在 H100 上跑，先按真实形状算算术强度。远低于 591、而且是逐元素或简单规约的（RMSNorm、SiLU、加残差），交给编译器；算力受限、要用到 `a` 后缀指令的（FP8 / FP4 GEMM、attention 的主循环），交给领域库；介于两者之间的，先用原语写、交给编译器融合，测出来差得多再手写。

**放错的代价**：硬件亲和度高的算子由引擎自己写，引擎就要自己跟每一代硬件。vLLM 自己的 CUTLASS FP8 块量化 kernel 在候选表里排第 3（第五章第 2 节），H100 上前两项能用时它不会被选中，但每个版本照样要编、要测。

读数高，算子需要专门的人按硬件代际持续调，适合交给有这份能力的领域库或厂商；读数低，用原语写、交给编译器融合即可。

### 5. 发版与交付节奏

**问题**：这个算子的改动需要多快到达用户？放进某一层之后，它要等多久？

[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)用 tag 日期算过各层的节奏：vLLM 与 SGLang 2 周出头一版，FlashInfer 约 1.5 周、TE 约 4 周，PyTorch 约 8 周，NCCL 约 14 周；而且下层的版本还要经上层钉版本才到达引擎，vLLM v0.35.0 默认装上的 NCCL 已经发布 186 天。

把这些数换成「一个修复合入某一层之后，最晚多少天到用户手里」：最坏情况是修复刚错过这一层的一次发版，要等一整个发版间隔，再等上面每一层把它钉进去。

![一个修复合入不同的层之后，最晚多少天随 vLLM 到达用户](/img/in-post/operator-placement-criteria-arrival-delay.svg)

**说明**：

- 发版间隔取各库最近几个版本里最长的一次：vLLM 23 天、FlashInfer 20 天、PyTorch 63 天、NCCL 118 天；
- 钉版本的延迟也取最近几次里最长的：FlashInfer 到 vLLM 18 天（v0.28.0 到 v0.35.0 八版在 3 到 18 天之间），PyTorch 2.14.0（08-26）到 vLLM v0.33.0（10-31）66 天，NCCL 2.29.7（02-27）到 PyTorch 2.13.0（07-03）126 天；
- **每往下一层，等待就叠加一段**：引擎 23 天，领域库 38 天，框架 129 天，厂商库 310 天。这是最坏情况，碰巧赶上发版时，FlashInfer 的修复几天就能随 vLLM 发出去。

**决策例子**：新模型带来一种新的 KV 量化方式，算子要在模型发布当周可用，只能放在引擎里，合入之后可以专门发一个补丁版本，不用等别人；FP8 块量化 GEMM 的契约已经定了，新模型上线不需要改它，DeepGEMM 慢几周发版也不耽误谁，放在领域库没有损失。

**放错的代价**：契约还在变的算子放进下层，每改一次都付一遍图里的等待。vLLM 一年多加了 18 种 KV 存储类型，如果写入 kernel 在 FlashInfer，按最坏情况每次多等 38 − 23 = 15 天，18 次累计 270 天「已经写好但用户用不上」。

读数用「这个算子跟着谁变」来定：跟着新模型、新 KV 格式变的算子要按引擎的两周节奏发；契约稳定的算子可以接受领域库的节奏，再晚一些也不影响新模型上线。

### 6. 维护归属

**问题**：出了 bug、缺了功能，谁有能力改，谁有意愿长期维护？

查法是看缺口出现时引擎怎样处理：

- vLLM 的采样器在请求设了自己的随机数种子时不走 FlashInfer，改用自己的 `gumbel_sample`。FlashInfer 的采样函数收得下每行的 `seed`，但 kernel 生成随机数时把**行号**也算了进去：同一个请求这次排在第 2 行、下次排在第 5 行，结果就不一样，满足不了「同一个种子重放出同样的结果」；
- DeepGEMM 的 Python 绑定原来用 pybind11，每个 Python 版本要各编一份 `.so`。v0.28.0 的 `deepgemm.cmake` 把它记成待办，写着换成跨版本的绑定「需要上游改，或者在 vLLM 维护一份绑定分支」。后来走的是后一条：源码改从 `vllm-project/DeepGEMM` 取，绑定换成只编一份的 `_C_extension.abi3.so`。

缺口出现时，引擎有三条路可走：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：下层库缺功能时引擎的三条路（vLLM v0.35.0 里的实例）
flowchart TB
    G["<b>下层库缺一个功能</b><br/>• 引擎的某个请求或构建方式用不上它"]
    U["<b>等上游改</b><br/>• 提 issue 或 PR，等库发版，再改钉版本<br/>• 例：NCCL 的修复，等 PyTorch 的 wheel 带上"]
    A["<b>引擎绕开</b><br/>• 碰到缺口的调用改走引擎自己的实现<br/>• 例：带种子的请求不走 FlashInfer 采样"]
    F["<b>维护分支</b><br/>• 引擎维护一份库的分支，自己改<br/>• 例：vLLM 组织维护的 FlashAttention、DeepGEMM 分支"]
    G -- "缺口不急" --> U
    G -- "缺口只影响一部分请求" --> A
    G -- "要长期带着自己的改动" --> F
    classDef gap fill:#fff3e0,stroke:#b45309
    classDef way fill:#e3f2fd,stroke:#1565c0
    class G gap
    class U,A,F way
```

**说明**：

- 三条路都有成本：等上游要算第 5 节的等待；绕开意味着引擎为同一件事再写、再维护一份实现；维护分支要定期把上游的改动合进来；
- 选了一条路不等于一直走它。DeepGEMM 的绑定先是等上游，等的期间按 Python 版本逐个构建：v0.28.0 支持 3.10 到 3.14 五个版本，每个 wheel 要带五份扩展。2026 年 9 月上游出 2.8.0，丢掉了 vLLM 要用的两处移植，vLLM 改走第三条路，在分支里把它们补回来；分支有了，绑定也在里面一起换掉，wheel 里只剩一份。经过见[《算子在库之间的流动》](/operators-flowing-between-libraries.html)。

**决策例子**：每个请求单独的随机种子。用户希望同一个请求带同一个种子能重放出同样的结果，不管这次和谁拼批、排在第几行。FlashInfer 的 kernel 做不到最后这一点，而 vLLM 团队自己写得了，于是走第二条路：整批里有一个请求带种子，就整批改走 vLLM 自己的 `apply_top_k_top_p`（Triton 实现）加 `gumbel_sample`。

**放错的代价**：绕开不是免费的。为了这条路径，vLLM v0.35.0 维护着 `topk_topp_triton.py`（1728 行）和 `gumbel.py`（489 行，含投机解码用的部分），和 FlashInfer 的 kernel 做同一件事；而且回退按整批算，batch 为 64 时只要 1 个请求带种子，另外 63 个也一起离开 FlashInfer 的路径。

读数用「缺口出现时谁来补」来定：引擎团队补得了、也只有引擎需要的，留在引擎；需要算子专家按硬件代际持续投入的，交给有专门团队的库。

### 7. 小结

| 判据 | 在源码里查什么 | 读数把算子推向 | 本章的放错代价 |
|---|---|---|---|
| 与引擎私有状态的耦合 | schema 的每个参数由谁产出 | 耦合高：引擎专属 | 不认识 -1 的写入每个补齐行每步改坏 64 KiB |
| 跨框架复用 | 别的框架有没有同一个契约的实现或调用 | 复用高：作用范围大的层 | custom all-reduce 复制成三份：vLLM 一份、SGLang 两份 |
| 算法收敛程度 | 契约在最近几个版本里变了几次 | 收敛低：留在引擎或框架里迭代 | 18 种新 KV 存储类型，每种最晚 38 天而不是 23 天 |
| 硬件亲和度 | 按哪些架构编译，启用条件里有没有硬件；真实形状下的算术强度 | 亲和高：领域库或厂商库；亲和低：编译器 | 引擎自己的 FP8 kernel 每版都要编、要测 |
| 发版与交付节奏 | 改动跟着谁变，下层到引擎要多久 | 跟着模型变：引擎 | 引擎 23 天，领域库 38 天，框架 129 天，厂商库 310 天 |
| 维护归属 | 缺口出现时谁来补 | 只有引擎需要：引擎；要专家持续投入：专门的库 | 为带种子的请求维护两千多行的第二份采样实现 |

Table: 六条判据的查法、读数方向与放错的代价

六条判据里，只有第一条说的是「能不能放下去」，其余五条说的是「值不值得放下去、放到多低」。

## 三、一对对照：KV 写入与 FP8 块量化 GEMM

> **`reshape_and_cache_flash` 和 `fp8_gemm_nt` 都是 H100 上的手写 kernel，为什么一个留在引擎、一个交给外部库？**

### 1. `reshape_and_cache_flash` 的参数从哪里来

KV 写入的机制在[《推理侧算子》](/inference-side-operators.html)讲过：调度器给每个请求分配 KV cache 的块，块号记在 `block_table` 里；每步开始时由块号和 token 位置算出 `slot_mapping`，一个 token 一个 slot 号；写入 kernel 按 slot 号把本步的 K、V 写进分页的 KV cache。这一节只看它的参数。FlashAttention 后端是这样调用它的：

```python title="vllm/v1/attention/backends/flash_attn.py：FlashAttentionImpl.do_kv_cache_update（v0.35.0，节选）"
def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
    ...
    # (B, H, N, 2*D) -> ((B, N, H, D), (B, N, H, D))
    # !ref split
    key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
    ...
    reshape_and_cache_flash(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        # !ref dtype +2
        self.kv_cache_dtype,
        layer._k_scale,
        layer._v_scale,
    )
```

节选省略了 encoder attention 直接返回的分支和类型注解。

**说明**：

- `key_cache`、`value_cache` 不是两个独立的张量，而是[从同一个 `kv_cache` 切出来的两个视图](#split)：FlashAttention 后端把 K、V 拼在最后一维，逻辑形状是 `(num_blocks, num_kv_heads, block_size, 2 × head_size)`，这个形状由后端的 `get_kv_cache_shape` 决定；
- 最后三个参数[来自部署配置和层的缓冲区](#dtype)：`kv_cache_dtype` 是 `CacheConfig.cache_dtype` 的字符串，`_k_scale`、`_v_scale` 是 `Attention` 层登记的缓冲区，KV 按 FP8 存时用来量化。

把八个参数按产出者画出来，再和 DeepGEMM 的 `fp8_gemm_nt` 放在一起：

![reshape_and_cache_flash 与 fp8_gemm_nt 的参数各由谁产出（vLLM v0.35.0）](/img/in-post/operator-placement-criteria-arg-sources.svg)

**说明**：

- 上半部分八个参数里，只有 `key`、`value` 是本层算出来的（绿色），其余六个都来自引擎的私有结构（红色）：`kv_cache` 的形状由后端定义，`slot_mapping` 由 worker 进程里的 `BlockTables.compute_slot_mappings` 用调度器分配的块号算出，`kv_cache_dtype` 是 23 种取值之一，两个 scale 是 vLLM `Attention` 层的缓冲区；
- `slot_mapping` 里的 -1 有两层含义，都是 vLLM 的约定：为 CUDA Graph 补齐的行写 -1（`PAD_SLOT_ID = -1`）；开了 [DCP](# "tip: Decode Context Parallel，decode 上下文并行（decode_context_parallel_size > 1）：把一个请求的 KV cache 按 token 交错分到几块卡上存，每块卡只写、只读归自己的那部分。") 时，不归本卡存的 token 也写 -1。写入 kernel 见到负数就直接返回；
- 下半部分三个参数全部由线性层自己产出：激活由 `QuantFP8` 每次前向现场量化，权重在加载时处理一次，输出由调用者预分配。没有一个参数需要调度器、缓存管理器或部署配置参与。

### 2. 两个引擎的 KV 写入约定互不相同

如果 KV 写入是一个通用的算子，不同引擎的写入 kernel 应该能互换。对照 SGLang v1.0.0：

| 约定 | vLLM v0.35.0 | SGLang v1.0.0 |
|---|---|---|
| 写入算子 | `_C_cache_ops.reshape_and_cache_flash`（`csrc/cache_kernels.cu`） | `store_cache`（`kernels/ops/kvcache/kvcache.py`，JIT 编译的 CUDA kernel） |
| 位置参数 | `slot_mapping`：由 `block_table` 与 token 位置算出 | `loc`：由 `ReqToTokenPool.req_to_token`（每个请求一行 token 位置）给出 |
| 每层的缓存 | 一个 `kv_cache` 张量，K、V 拼在最后一维 | `k_buffer`、`v_buffer` 两个张量 |
| 补齐的 token | slot 写 -1，kernel 跳过 | 指向预留的 0 号 slot：`store_cache` 跳过写往它的行（`reserved_skip_index` 默认 0），其他写入路径写进 0 号 slot 所在的那一页，这一页专门吸收补齐行 |
| 存储类型 | `kv_cache_dtype` 字符串，23 种取值 | 由 KV 池的 `dtype` / `store_dtype` 与量化方法决定 |

Table: vLLM 与 SGLang 的 KV 写入约定

拿同一批 4 行（3 个真 token、1 个补齐行）画出两边的写入结果。为了对照，两边的真 token 取同样的 slot 号：

![同一批 4 行在 vLLM 与 SGLang 里怎样写进 KV cache（3 个真 token + 1 个补齐行）](/img/in-post/operator-placement-criteria-pad-conventions.svg)

**说明**：

- vLLM 的位置是「块号 × `block_size` + 块内位置」（图里取 16），K、V 在同一个 `kv_cache` 张量里；SGLang 的位置直接是 `k_buffer`、`v_buffer` 的行号；
- 补齐行的写法相反：vLLM 用一个不存在的位置 -1，SGLang 用一个真实存在、专门留着不用的位置 0；
- 两套约定交叉使用就出错。vLLM 的 -1 交给 SGLang 的 `store_cache`，不在 `[0, size_limit)` 里，触发设备端断言（`store_cache` 的文档字符串写着越界下标会这样「fail fast」）；SGLang 的 0 交给 vLLM 的 `reshape_and_cache_flash`，0 是合法 slot，会真的写进块 0 的第 0 格。**同一个「不写」，在两个引擎里是两个不兼容的数**。

FlashInfer 作为独立领域库，也提供了写入函数 `flashinfer.page.append_paged_kv_cache`，按它自己定义的分页格式写。vLLM v0.35.0 和 SGLang v1.0.0 都没有调用它：vLLM 的 FlashInfer 后端写 bf16、FP8 的 KV 时用的仍是 vLLM 自己的 `reshape_and_cache_flash`（`vllm/v1/attention/backends/flashinfer.py`），SGLang 用自己的 `store_cache`。

**说明**：

- **写入算子定义了 KV cache 的格式**：布局、补齐行怎样处理、存储类型有哪些，都写在写入 kernel 里。用别人的写入函数，就等于把 KV 格式的定义权交出去；
- 两个引擎各有一套格式，一个共享的写入函数只能二选一，或者定义第三套（FlashInfer 的做法），而第三套没有引擎采用。

### 3. `fp8_gemm_nt` 的参数只有张量和 scale

FP8 块量化线性层选中 DeepGEMM 时，vLLM 这一侧的代码是这样的：

```python title="vllm/model_executor/kernels/linear/scaled_mm/deep_gemm.py：DeepGemmFp8BlockScaledMMKernel（v0.35.0，节选）"
class DeepGemmFp8BlockScaledMMKernel(Fp8BlockScaledMMLinearKernel):
    @classmethod
    def can_implement(cls, config):
        ...
        # !ref grp +1
        if act_quant_desc.group_shape != GroupShape(1, 128):
            return (False, "Supports only ... group_shape=(1,128).")
        ...
        # !ref model +2
        if should_auto_disable_deep_gemm(model_type):
            return False, f"Should not use deepgemm for model {model_type}"
        ...

    def apply_block_scaled_mm(self, A, B, As, Bs):
        out_dtype = self.config.out_dtype
        # !ref out +5
        output = torch.empty(
            (A.shape[0], B.shape[0]),
            dtype=out_dtype,
            device=A.device,
        )
        torch.ops.vllm.fp8_gemm_nt_op(A, As, B, Bs, output, self.use_deep_gemm_e8m0)
        return output


def _fp8_gemm_nt_op(q_input, input_scale, weight, weight_scale, output, use_deep_gemm_e8m0):
    # !ref call +5
    fp8_gemm_nt(
        (q_input, input_scale),
        (weight, weight_scale),
        output,
        is_deep_gemm_e8m0_used=use_deep_gemm_e8m0,
    )
```

节选省略了 `__init__`、`is_supported`、加载后处理权重的 `process_weights_after_loading` 与 `fp8_gemm_nt_op` 的注册，`can_implement` 里的错误信息有删节。

**说明**：

- 对 DeepGEMM 的[调用](#call)只有三样东西：量化后的激活和它的 scale、量化后的权重和它的 scale、预分配的输出。DeepGEMM 不需要知道这是哪个模型、哪个请求、哪一步；
- 留在 vLLM 这一侧的是**选择与适配**：[检查激活的分组](#grp)、[按模型类型排除](#model)（Blackwell 上 DeepGEMM 用 E8M0 格式的 scale，`qwen3_5_text`、`qwen3_5_moe_text` 两种模型在这种格式下精度下降，`kolibri1` 在 SM120 上变慢，被列进排除表）、[预分配输出](#out)、把权重转成 DeepGEMM 要的布局。这些都依赖引擎才知道的东西（模型类型、平台、配置），所以写在引擎里；
- 第一条说明的「三样东西」就是 DeepGEMM 与 vLLM 之间的全部接口。接口里没有私有状态，DeepGEMM 才能同时被 vLLM、SGLang 和 FlashInfer 调用。

把开头场景的真实形状代进去（qkv_proj，Llama 3 8B 的 Q、K、V 输出共 32 × 128 + 2 × 8 × 128 = 6144 维，TP=2 每卡 3072 维）：

![fp8_gemm_nt 收到的五个张量（decode 一步，qkv_proj，M = 64，每卡 N = 3072；高度不按比例）](/img/in-post/operator-placement-criteria-fp8-operands.svg)

**说明**：

- 激活每行 4096 个数分成 32 组，每组一个 scale，所以 `As` 是 `[64, 32]`；权重 `[3072, 4096]` 按 128 × 128 切成 24 × 32 块，`Bs` 是 `[24, 32]`（vLLM 建这个参数时的形状是 `(⌈N / 128⌉, ⌈K / 128⌉)`）；
- kernel 按 128 一段沿 K 累加：每段先用 FP8 算出 `A[m, 段] · B[n, 段]` 的部分和，再乘上这一段的两个 scale `As[m, g] × Bs[n // 128, g]`，32 段加起来就是 `output[m, n]`；
- 五个张量合计约 12.6 MiB，其中 12 MiB 是权重；scale 一共 11 KiB。**这五个张量的形状和数据类型就是契约的全部**，没有块号、请求号或进程组。

```python title="块量化 GEMM 按段累加的参考写法（逐段展开）"
def block_scaled_mm(A, As, B, Bs, out):        # A: [M, K]，B: [N, K]
    M, K = A.shape
    N = B.shape[0]
    for m in range(M):
        for n in range(N):
            acc = 0.0
            for g in range(K // 128):          # 32 段
                part = sum(float(A[m, k]) * float(B[n, k])
                           for k in range(g * 128, (g + 1) * 128))
                acc += part * As[m, g] * Bs[n // 128, g]
            out[m, n] = acc                    # 再转成 bf16
```

这是说明语义用的循环，真 kernel 在张量核上一次算一整块。

### 4. 六条判据逐条对照

| 判据 | `reshape_and_cache_flash` | FP8 块量化 GEMM（DeepGEMM `fp8_gemm_nt`） |
|---|---|---|
| 与引擎私有状态的耦合 | 高：八个参数里六个来自 vLLM 的私有结构（KV 布局、`slot_mapping` 与 -1 约定、`cache_dtype`、层的 scale 缓冲区） | 无：参数是激活、权重、各自的 scale 与输出 |
| 跨框架复用 | 低：SGLang 写的是自己的 `store_cache`；FlashInfer 的 `append_paged_kv_cache` 两个引擎都不用 | 高：vLLM、SGLang（`sgl-deep-gemm==0.2.9`）、FlashInfer 的 MoE 专家并行后端都调用 |
| 算法收敛程度 | 低：`CacheDType` 从 v0.10.0 的 5 种到 v0.35.0 的 23 种，DCP 又给 -1 加了一层含义 | 高：1 × 128 激活分组、128 × 128 权重分块，FlashInfer 与 DeepGEMM 实现同一个契约 |
| 硬件亲和度 | 低：每个 token 一次带宽受限的拷贝（加可选的量化） | 高：按 `9.0a`、`10.0f`、`12.0f` 分别编译，用各代 GPU 的专有指令 |
| 发版与交付节奏 | 跟着 KV 格式与新模型变，要随 vLLM 两周多一版 | 契约稳定，vLLM 按提交钉住即可 |
| 维护归属 | vLLM 自己：只有它知道这套格式的不变量 | DeepSeek 的 DeepGEMM 仓库；vLLM 带着自己的移植和修复维护一份分支 |
| 结论 | **引擎专属** | **独立领域库** |

Table: reshape_and_cache_flash 与 FP8 块量化 GEMM 在六条判据上的读数（vLLM v0.35.0）

### 5. 小结

- 两个算子的差别不在于是不是手写、快不快，而在于**参数里有没有引擎私有的状态**：KV 写入的六个参数来自 vLLM 的私有结构，FP8 GEMM 的参数只有张量和 scale；
- 其余五条判据和第一条指向同一边：KV 写入的契约一年多里加了 18 种格式、只有 vLLM 用；FP8 块量化 GEMM 的契约稳定、多家在用、强依赖硬件代际；
- 交出去的只是 kernel，选择与适配（分组检查、按模型排除、权重布局转换）仍然留在引擎里。

## 四、判据冲突时以状态耦合为准

> **六条判据给出的结论互相冲突时，以哪条为准，为什么？[^q2]**

### 1. 冲突的样子

第三章那一对算子，六条判据都指向同一边。多数算子没有这么整齐：

| 算子 | 指向引擎的判据 | 指向下层的判据 |
|---|---|---|
| custom all-reduce | 状态耦合：要用 vLLM 的进程组交换 IPC 句柄，要在 CUDA Graph 捕获结束时登记缓冲区地址 | 硬件亲和：依赖 NVLink 的 P2P 直连，每代互联都要调 |
| top-k / top-p 采样 | 状态耦合：每个请求的随机数种子、要返回的 logprobs 形式 | 跨框架复用：vLLM 与 SGLang 都用 FlashInfer 的采样 kernel |
| decode attention | 状态耦合：要按 `block_table` 读分页 KV | 硬件亲和、复用：每代 GPU 一套 kernel，多个引擎都要 |

Table: 判据指向不同层的三个算子

三个算子最后的位置不一样：custom all-reduce 留在 vLLM 里；采样和 decode attention 的 kernel 交给了 FlashInfer 或 FlashAttention，状态留在引擎。差别在于状态能不能从 kernel 里拆出来，下一节先说为什么状态耦合要排第一。

### 2. 为什么状态耦合优先

**1、私有格式跨层传递，接口代价最高。**

算子放进下层，下层就得理解它的参数。参数是张量和 scale 时，接口一次定下来多年不变；参数是引擎私有的格式时，下层得理解这份格式，而格式按引擎的节奏变：vLLM 的 KV 存储类型一年多里从 5 种变成 23 种，开了 DCP 之后 `slot_mapping` 的 -1 又多了一层含义。每变一次，下层都要配合发一版，引擎再改一次钉版本，走一遍[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)里那条以周计的等待链。

**2、状态的格式由写它的算子定义，两个引擎就有两套格式。**

第三章第 2 节的对照说明，KV cache 的格式是写入 kernel 定义的。一个下层库要服务多个引擎，要么支持每个引擎的格式，要么定义自己的格式让引擎迁过来。FlashInfer 走的是后一条，它的 `append_paged_kv_cache` 两个引擎都没有用：迁过去意味着把调度器、缓存管理器、CUDA Graph 补齐、上下文并行这几处对格式的假设一起改掉。

**3、状态的不变量只有引擎能测。**

「-1 跳过」「补齐行不写」「不归本卡的 token 不写」这些条件（第二章第 1 节的玩具例子里，不认识 -1 的写入会改坏别的请求的 KV），测试数据要由引擎的调度器和 batch 构造逻辑造出来，vLLM 的 `tests/kernels/attention/test_cache.py` 把 `reshape_and_cache_flash` 按 NHD / HND 两种布局、`auto` / `fp8` / `nvfp4` 三种存储类型、按张量与按 head 两种 scale、CUDA 与 Triton 两个实现参数化测试，这组组合由 vLLM 支持的格式决定，换一个引擎就是另一组。放进下层库，库的 CI 既不知道该测哪些组合，也造不出真实的补齐行，正确性只能由引擎在升级时回头验收。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：KV cache 的格式由 vLLM 里的四处共同定义，读路径以显式参数交给领域库（vLLM v0.35.0）
flowchart TB
    subgraph VL["vLLM 仓库：定义格式、写入、测试"]
        direction TB
        BT["<b>block_table</b><br/>• 调度器的 KVCacheManager 分配块号<br/>• 例：请求 A 是 [7, 3]"]
        CD["<b>CacheConfig.cache_dtype</b><br/>• 23 种存储类型<br/>• 决定每个 slot 的字节数和 scale"]
        LY["<b>KV 布局</b><br/>• attention 后端的 get_kv_cache_shape<br/>• NHD 或 HND"]
        SM["<b>slot_mapping</b><br/>• _compute_slot_mappings_kernel 算出<br/>• 块号 × block_size + 块内偏移，例：52<br/>• CUDA Graph 补齐行写 -1<br/>• DCP 下不归本卡的 token 写 -1"]
        W["<b>reshape_and_cache_flash</b><br/>• slot < 0 直接返回<br/>• 按 cache_dtype 量化后写入<br/>• 测试：test_cache.py 的 24 种组合"]
    end
    subgraph LIB["领域库：只收显式参数"]
        direction TB
        R["<b>decode attention kernel</b><br/>• FlashAttention 分支：直接收 block_table<br/>• FlashInfer：收翻译层换好的 CSR 三数组"]
    end
    BT --> SM
    SM --> W
    CD --> W
    LY --> W
    BT -- "块号，显式参数" --> R
    CD ~~~ LY
    classDef fmt fill:#fff3e0,stroke:#b45309
    classDef wr fill:#fde7e9,stroke:#c62828
    classDef lib fill:#e8f5e9,stroke:#2e7d32
    class BT,SM,CD,LY fmt
    class W wr
    class R lib
```

**说明**：

- 写入 kernel 上面的四个橙色方框分属调度器、model runner、配置和 attention 后端，都在 vLLM 里，改其中任何一处（加一种 `cache_dtype`、给 -1 加一层 DCP 的含义）是同一个仓库里的一个 PR；
- 假设写入 kernel 搬进 FlashInfer，指向它的三条边就都跨过了仓库边界：每改一处格式，FlashInfer 要跟着改 kernel、发版；测试也要搬过去，可 FlashInfer 造不出 vLLM 的补齐行和 DCP 下的 -1；
- 读路径跨过边界的只有块号：FlashAttention 直接收 `block_table`，FlashInfer 收 vLLM 的翻译层换好的三个数组（第 3 节）。**跨仓库的是块号这种多年不变的显式参数，不是会变的格式规则**。

其余五条判据出错，代价是性能差一些、维护多一些人力；状态耦合判错，代价是一份数据格式由两个仓库共同拥有，任何一边改动都要另一边同步发版。**所以状态耦合是前提条件，其余五条在它满足之后才比较。**

> [!NOTE] Java 经验参照：ORM 的持久化上下文与 JDBC 驱动
>
> Hibernate 一类 ORM 框架有自己的持久化上下文：一级缓存、脏检查用的快照、实体的标识映射，这些都是 ORM 私有的状态。真正执行 SQL 的 JDBC 驱动不认识这些状态，它只接收 SQL 字符串和绑定参数。ORM 每次刷新时把自己的状态翻译成 SQL 与参数，交给驱动执行。这和 vLLM 把 `block_table` 翻译成 FlashInfer 的分页描述、再交给 attention kernel 是同一个结构：私有状态留在上层，翻译成显式参数，下层只做无状态的执行。没有哪个 JDBC 驱动会去实现 Hibernate 的一级缓存。
>
> 对不上的地方在接口由谁定义。JDBC 的接口（`java.sql` 包）由 JDK 定义，所有驱动实现同一套，ORM 只写一个翻译层；算子库的接口由各库自己定义，FlashInfer 的分页描述、DeepGEMM 的分组布局各是一套，引擎每接一个库就要多写一个翻译层。

### 3. 把无状态的部分拆出去：attention 的读路径

状态耦合高，不等于整个算子都要留在引擎。decode attention 的读路径就是一个被拆开的例子：kernel 交给了独立领域库，状态留在引擎，两者之间用库定义的显式参数相接。

vLLM 的 FlashInfer 后端每步都把自己的 `block_table` 翻译成 FlashInfer 的 `plan()` 要的三个数组：

```python title="vllm/v1/attention/backends/flashinfer.py：FlashInferMetadataBuilder._compute_flashinfer_kv_metadata（v0.35.0，节选）"
# !ref indptr +3
np.cumsum(
    num_blocks_np, dtype=np.int32, out=self.paged_kv_indptr.np[1 : num_reqs + 1]
)
...
num_actual_pages = self.paged_kv_indptr.np[num_reqs]
paged_kv_indices = self.paged_kv_indices[:num_actual_pages]
# !ref indices +6
_copy_page_indices_kernel[(num_reqs,)](
    paged_kv_indices,
    block_table_tensor,
    block_table_tensor.stride(0),
    paged_kv_indptr,
    BLOCK_SIZE=1024,
)

# !ref last +6
paged_kv_last_page_len_np = seq_lens_np % page_size
self.paged_kv_last_page_len.np[:num_reqs] = np.where(
    (paged_kv_last_page_len_np == 0) & (seq_lens_np != 0),
    page_size,
    paged_kv_last_page_len_np,
)
```

节选省略了把 CPU 上的数组拷到 GPU 的几行；`num_blocks_np` 在调用处算好，等于 `(seq_lens_np + page_size - 1) // page_size`。

**例子**：沿用[《推理侧算子》](/inference-side-operators.html)的三个请求，本步写完新 token 后，A 长 21、B 长 6、C 长 17，每块取 16 个 token，`block_table` 三行分别是 `[7, 3]`、`[5]`、`[2, 9]`。

![vLLM 的 block_table 与 seq_lens 换成 FlashInfer 的分页描述（block_size = 16）](/img/in-post/operator-placement-criteria-page-table.svg)

**说明**：

- [`paged_kv_indptr`](#indptr) 是每个请求块数的前缀和：块数为 21、6、17 各除以 16 向上取整，即 2、1、2，前缀和是 `[0, 2, 3, 5]`；
- [`paged_kv_indices`](#indices) 把 `block_table` 每行的有效块号首尾相接：`[7, 3, 5, 2, 9]`，请求 i 的块号在下标 `indptr[i]` 到 `indptr[i+1]` 之间。这是稀疏矩阵常用的 [CSR](# "tip: Compressed Sparse Row，压缩稀疏行：用一个行指针数组加一个列下标数组表示每行长度不同的稀疏数据。") 写法，二维、每行补齐的 `block_table` 变成了一维、不补齐的数组；
- [`paged_kv_last_page_len`](#last) 是最后一块里有几个 token：21、6、17 对 16 取余是 5、6、1；正好填满时余数为 0，这时取 16；
- 这三个数组的格式由 FlashInfer 定义，vLLM 负责翻译；SGLang 的 FlashInfer 后端用自己的 `create_flashinfer_kv_indices_triton` 从 `req_to_token` 做同样的翻译。**库定义读的接口，引擎写翻译层**，读路径因此可以交出去。

拆开的代价是每步多一次翻译：一次前缀和、一个拷贝块号的 Triton kernel、两次主机到设备的拷贝。写路径一般拆不开，因为写入 kernel 本身就在定义格式。

vLLM 里有一处例外，正好说明这条规则：KV 按 `nvfp4` 存、GPU 是 Hopper 时，写入用的是 FlashInfer 的 `nvfp4_quantize_append_paged_kv_cache_with_slot_mapping`（v0.32.0 起）。FlashInfer 前后提供过两种写入函数，一种没有引擎用，一种用上了：

| | `append_paged_kv_cache` | `nvfp4_quantize_append_…_with_slot_mapping` |
|---|---|---|
| 位置怎样传 | 请求下标、token 位置，加上 `kv_indptr`、`kv_indices`、`kv_last_page_len` | 每行一个 slot 号，`page_id * page_size + entry_idx` |
| 补齐行 | 不认识，调用者要先滤掉 | slot 号为负就跳过 |
| 例：请求 A 的第 21 个 token | 请求 0、位置 20，再查 `[7, 3]` 得到块 3 | 直接给 52 |
| 谁迁就谁 | 引擎改用 FlashInfer 的描述 | FlashInfer 按引擎已有的 slot 号写 |
| vLLM v0.35.0 是否调用 | 否 | 是：Hopper 上的 `nvfp4` |

Table: FlashInfer 的两种分页 KV 写入函数（FlashInfer 0.7.6.post1）

**说明**：

- 能交出去，先要**读和写在同一边**。NVFP4 每 16 个数共用一个 FP8 的 scale，4 位数据和 scale 放在哪由读它的 attention kernel 决定；Hopper 上读它的是 FlashInfer，写入也放在 FlashInfer，这份格式就只有一个主人；
- 还要**状态变成显式参数**。slot 号和「负数跳过」原来是 vLLM 的私有约定，FlashInfer 把它们写进函数的文档，成了接口的一部分；
- 其余二十多种存储类型，以及 Blackwell 数据中心 GPU 上的 `nvfp4`，写入仍在 vLLM 的 `reshape_and_cache_flash` 里，所以 KV 写入整体仍判在引擎。

采样也是这样拆的：vLLM 只把 logits、k、p 三样东西交给 FlashInfer 的 top-k / top-p kernel，每个请求的随机数种子和 logprobs 的形式留在 vLLM 的采样器里，请求带了种子就不走 FlashInfer（第五章第 7 节）。

### 4. 判定流程

把「状态耦合优先、能拆先拆」和其余判据排成一张流程：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440, "rankSpacing": 36, "nodeSpacing": 28}}}%%
%% 图：一个算子放在哪一层的判定流程
flowchart TB
    S["<b>一个新算子</b><br/>• 已有参考实现与 schema"]
    Q1{"有私有状态？"}
    Q2{"能拆出无状态核心？"}
    Q3{"契约稳定？"}
    Q4{"原语加编译器够快？"}
    Q5{"多个框架都要？"}
    Q6{"标准原语？"}
    E["<b>引擎专属</b><br/>• reshape_and_cache_flash<br/>• custom all-reduce"]
    F["<b>框架与编译器</b><br/>• RMSNorm：原语加 Inductor"]
    D["<b>独立领域库</b><br/>• FP8 块量化 GEMM<br/>• decode attention<br/>• top-k / top-p 采样 kernel"]
    V["<b>硬件厂商库</b><br/>• bf16 GEMM（cuBLAS）<br/>• 集合通信（NCCL）"]
    S --> Q1
    Q1 -- "有" --> Q2
    Q2 -- "不能" --> E
    Q2 -- "能：状态与翻译层留在引擎" --> Q3
    Q1 -- "没有" --> Q3
    Q3 -- "还在变：先在引擎里迭代" --> E
    Q3 -- "稳定" --> Q4
    Q4 -- "够" --> F
    Q4 -- "不够，要手写" --> Q5
    Q5 -- "只有一个引擎要" --> E
    Q5 -- "多个" --> Q6
    Q6 -- "是" --> V
    Q6 -- "否" --> D
    classDef eng fill:#fde7e9,stroke:#c62828
    classDef fw fill:#e3f2fd,stroke:#1565c0
    classDef dom fill:#e8f5e9,stroke:#2e7d32
    classDef ven fill:#f5f5f5,stroke:#616161
    class E eng
    class F fw
    class D dom
    class V ven
```

**说明**：

- 第一、二个菱形是状态耦合：参数里有没有引擎私有的状态；有的话，能不能把无状态的核心拆出来、让状态和翻译层留在引擎。拆不出来就停在引擎，不再看其余判据；
- 第三个菱形是算法收敛：契约（参数、数据格式、数学语义）还在变的，先在引擎里迭代。这里的「引擎」包括[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)说的起点：先用 PyTorch 原语写出参考实现，开编译时交给 Inductor，不够快再写引擎自己的 kernel；
- 第四个菱形是硬件亲和度的另一种问法：编译器从 PyTorch 原语生成的 kernel 就够快，说明不依赖手工利用硬件特性；
- 第五、六个菱形是跨框架复用和作用范围：只有一个引擎需要的手写 kernel 留在引擎，多个框架都需要的进领域库，语义成为多年不变的行业标准原语的才进厂商库；
- 发版节奏和维护归属不在图里，它们决定落到下层之后引擎**怎样接入**：下层节奏跟得上、维护人可靠的，钉版本即可；跟不上或需要自己的改动，就钉提交或维护分支。这是[《算子在库之间的流动》](/operators-flowing-between-libraries.html)的内容。

**例子**：第五章判定的算子（MoE 拆成路由与通信、专家 GEMM 两行，再加 bf16 投影 GEMM 作对照）在流程里各走哪条路，「—」表示这一问没走到：

| 算子 | 有私有状态？ | 能拆出无状态核心？ | 契约稳定？ | 原语加编译器够快？ | 多个框架都要？ | 标准原语？ | 落点 |
|---|---|---|---|---|---|---|---|
| KV 写入 | 有：KV 布局、`slot_mapping`、`cache_dtype` | 不能：写入 kernel 本身定义格式（Hopper 上的 `nvfp4` 是例外） | — | — | — | — | 引擎 |
| custom all-reduce | 有：进程组、IPC 缓冲区、图地址登记 | 不能：地址在 CUDA Graph 捕获时登记 | — | — | — | — | 引擎 |
| MoE 路由与通信 | 有：专家到卡的映射、并行进程组 | 不能 | — | — | — | — | 引擎 |
| decode attention | 有：块表 | 能：块表翻译成显式参数 | 稳定 | 不够：要手写主循环 | 多个 | 否 | 领域库，翻译层在引擎 |
| top-k / top-p 采样 | 有：每个请求的种子 | 能：kernel 只收 logits、k、p | 稳定 | 不够：要拒绝采样避免全词表排序 | 多个 | 否 | 领域库，回退在引擎 |
| FP8 块量化 GEMM | 没有 | — | 稳定 | 不够：prefill 算力受限，要 WGMMA | 多个 | 否 | 领域库 |
| MoE 专家 GEMM | 没有：输入是排好序的 token | — | 稳定 | 不够 | 多个 | 否 | 领域库 |
| RMSNorm | 没有 | — | 稳定 | 够：带宽受限，0.32 µs 的下限谁写都一样 | — | — | 框架与编译器 |
| bf16 投影 GEMM | 没有 | — | 稳定 | 不够 | 所有框架 | 是 | 厂商库 |

Table: 九个算子在判定流程里走过的路径（vLLM v0.35.0，H100）

**说明**：

- 前三行在第二个菱形就停在引擎，后面几问不用再看；
- decode attention 和采样有状态但能拆，拆完之后和没有状态的算子走同一段路，所以落点写成「领域库 + 引擎里的一层」；
- RMSNorm 在「编译器够不够」处分去框架与编译器，bf16 GEMM 在「标准原语」处分去厂商库，其余手写、多方共用的进领域库。

### 5. 小结

- 判据冲突时以状态耦合为准：私有格式跨层的接口代价最高，格式由写它的算子定义，状态的不变量只有引擎能测；
- 状态耦合高时先问能不能拆：读路径、无状态的 kernel 可以交出去，由库定义显式接口、引擎写翻译层；写状态、定义格式的部分留在引擎；
- 状态这一关过了，再按收敛、硬件亲和、复用、作用范围决定放到哪一层；节奏和维护人决定引擎怎样接入下层。

## 五、逐个判定七个算子

每个算子按同样的四项给证据：谁定义、谁调用、依赖哪些引擎私有结构、结论。

### 1. KV 写入：留在引擎

- **谁定义**：vLLM `csrc/cache_kernels.cu` 的 `reshape_and_cache_flash`，注册在 `_C_cache_ops` 命名空间；
- **谁调用**：每个 attention 后端的 `do_kv_cache_update`，包括 FlashAttention 后端和 FlashInfer 后端；
- **依赖的私有结构**：后端定义的 KV 布局、`BlockTables.compute_slot_mappings` 算出的 `slot_mapping` 和它的 -1 约定、`CacheConfig.cache_dtype`、`Attention` 层的 scale 缓冲区（第三章第 1 节）；
- **结论**：引擎专属。`_C_cache_ops` 命名空间里一共 19 个算子，除了拼接 MLA query 的 `concat_mla_q`，都和 vLLM 自己的 KV 格式打交道（MLA 用的 `concat_and_cache_mla`、上下文并行用的 `cp_gather_cache`、把稀疏注意力的 KV 在内存和显存之间调度的四个 `hisparse_*`），都按同一个理由留在引擎。

### 2. FP8 块量化 GEMM：交给领域库

- **谁定义**：DeepGEMM 的 `fp8_gemm_nt`；FlashInfer 的 `fp8_blockscale_gemm_sm90` 实现同一个契约；
- **谁调用**：vLLM 的 `DeepGemmFp8BlockScaledMMKernel` 与 `FlashInferFp8DeepGEMMDynamicBlockScaledKernel`；
- **依赖的私有结构**：无。引擎侧只有选择与适配（第三章第 3 节）；
- **结论**：独立领域库。

CUDA 平台上，FP8 块量化线性层按一张有序表选实现，第一个能用的被选中：

| 顺序 | 实现 | 来源 |
|---:|---|---|
| 1 | `FlashInferFp8DeepGEMMDynamicBlockScaledKernel`：M < 32 用 FlashInfer，M ≥ 32 用 DeepGEMM | 两个领域库 |
| 2 | `DeepGemmFp8BlockScaledMMKernel` | DeepGEMM |
| 3 | `CutlassFp8BlockScaledMMKernel` | vLLM 自己的 CUTLASS kernel |
| 4 | `B12xFp8BlockScaledMMKernel` | 可选安装的外部包 `b12x` |
| 5 | `MarlinFP8ScaledMMLinearKernel` | vLLM 自己的 Marlin kernel |
| 6 | `HummingFP8ScaledMMLinearKernel` | 可选安装的外部包 `humming` |
| 7 | `TritonFp8BlockScaledMMKernel` | vLLM 自己的 Triton kernel |
| 8 | `BlockWiseTorchFP8ScaledMMLinearKernel` | PyTorch 原语 |

Table: CUDA 上 FP8 块量化线性层的候选顺序（vLLM v0.35.0 _POSSIBLE_FP8_BLOCK_KERNELS）

第一项的选择写在一个 `torch.cond` 里：M < 32 走 FlashInfer 的 swapAB 写法，M ≥ 32 走 DeepGEMM；FlashInfer 的这个 kernel 只在 compute capability 9.0 上、并且装的 FlashInfer 带有 `fp8_blockscale_gemm_sm90` 时可用，第一项还要求它包着的 DeepGEMM 也可用，有一个不满足，第一项整个不可用，落到第二项。开头的例子 batch 为 64，M = 64，两种情况下用的都是 DeepGEMM。

选择分两次：启动时每类层按候选表挑一次类，之后每次前向在第一项里面按 M 再分一次。拿开头的 qkv_proj（每卡 N = 3072、K = 4096）走一遍：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：H100 上 FP8 块量化线性层怎样选到实现（vLLM v0.35.0，qkv_proj 每卡 N = 3072、K = 4096）
flowchart TB
    S["<b>init_fp8_linear_kernel</b><br/>• 启动时每类层选一次<br/>• 按 _POSSIBLE_FP8_BLOCK_KERNELS 的顺序逐个试<br/>• 每项先查 is_supported：硬件和安装<br/>• 再查 can_implement：层的形状和 dtype"]
    R1["<b>第 1 项的条件</b><br/>• compute capability 9.0<br/>• 装的 FlashInfer 带 fp8_blockscale_gemm_sm90<br/>• VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=1（默认）<br/>• DeepGEMM 已安装，VLLM_USE_DEEP_GEMM=1（默认）<br/>• 激活按 1 × 128 动态分组，输入输出 bf16，权重 E4M3<br/>• N 是 64 的倍数：3072 = 48 × 64<br/>• K 是 128 的倍数：4096 = 32 × 128"]
    C1{"都满足？"}
    K1["<b>FlashInferFp8DeepGEMMDynamicBlockScaledKernel</b><br/>• 启动日志 Selected … for …"]
    C2{"第 2 项可用？"}
    K2["<b>DeepGemmFp8BlockScaledMMKernel</b><br/>• 例：B200（compute capability 10.0）"]
    K3["<b>第 3 到 8 项</b><br/>• CUTLASS、b12x、Marlin、humming、Triton、PyTorch 原语<br/>• 全不可用：启动报 Failed to find a kernel …"]
    M{"本步 M < 32？"}
    FI["<b>FlashInfer fp8_blockscale_gemm_sm90</b><br/>• swapAB 写法，直接收 bf16 激活<br/>• 例：batch 16"]
    DG["<b>DeepGEMM fp8_gemm_nt</b><br/>• 先 per_token_group_quant_fp8 量化激活<br/>• 例：开头的 batch 64"]
    S --> R1
    R1 --> C1
    C1 -- "是：H100" --> K1
    C1 -- "否" --> C2
    C2 -- "是" --> K2
    C2 -- "否" --> K3
    K1 -- "每次前向，torch.cond" --> M
    M -- "是" --> FI
    M -- "否" --> DG
    classDef dom fill:#e8f5e9,stroke:#2e7d32
    classDef own fill:#fde7e9,stroke:#c62828
    class K1,K2,FI,DG dom
    class K3 own
```

**说明**：

- 第一项是个组合类：`is_supported` 和 `can_implement` 都要求 FlashInfer 和 DeepGEMM **两边同时**满足，所以在 B200 上它因为 compute capability 不是 9.0 整个落空，直接用第二项的 DeepGEMM；
- M 的分界是精度问题：`_dynamic_flashinfer_deepgemm_blockscale_gemm_impl` 的文档字符串写着，DeepSeek-V3.1 在 M ≥ 32 时用 FlashInfer 的写法，GSM8K 只有 88%，用 DeepGEMM 是 95%，所以只把 M < 32 交给 FlashInfer。分支写成 `torch.cond` 而不是 `if`，是为了让 `torch.compile` 把两条路径都录进图里。设了 `VLLM_BATCH_INVARIANT` 时不分支，一律走 DeepGEMM；
- 排查时，启动日志里的类名只说明选中了哪一项；第一项在每一步走哪个库要看这一步的 M。想跳过某一项，把类名写进 `VLLM_DISABLED_KERNELS`（逗号分隔），`is_supported_and_can_implement_kernel` 第一件事就是查它。

**契约收敛之后，几个库在同一个接口上竞争，引擎只负责挑**：表里同一个契约有 8 个实现，来自两个领域库、vLLM 自己和 PyTorch。怎样挑、挑不到怎样办，是[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)的内容。

### 3. decode attention：kernel 交给领域库，翻译层留在引擎

- **谁定义**：Hopper 上默认的 `FLASH_ATTN` 后端调用 vLLM 组织维护的 FlashAttention 分支；Blackwell 上默认的 `FLASHINFER` 后端调用 FlashInfer（`vllm/platforms/cuda.py` 的 `_get_backend_priorities`）；
- **谁调用**：vLLM 的 attention 后端；FlashInfer 后端在每步开始时把 `block_table` 翻译成分页描述（第四章第 3 节）；
- **依赖的私有结构**：读的是 vLLM 的 KV 布局，但布局和块号以显式参数传入（FlashAttention 直接收 `block_table`，FlashInfer 收 CSR 三数组），kernel 不知道调度器的存在；
- **结论**：独立领域库，翻译层与写入算子留在引擎。

vLLM 自己曾经有一个 CUDA 版的 PagedAttention kernel（`paged_attention_v1` / `v2`），这个项目最早就是因它出名的。2026-07-02 的提交「Delete PagedAttention」（随 v0.25.0 发布）把它从 CUDA 构建里删掉了，删了 1472 行，只在 `csrc/rocm/` 里还留着一份给 AMD 用。读分页 KV 的 kernel 交给了领域库，因为领域库已经支持用显式的块表读分页 KV。

### 4. RMSNorm：交给框架与编译器

- **谁定义**：v0.35.0 里契约仍是 `vllm/ir/ops/layernorm.py` 里的参考实现（vLLM IR 已经弃用，不再收新算子，RMSNorm 等五个老算子还走它；[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)）；实现有 `native`、`vllm_c`、`oink`、`aiter` 四个 provider；
- **谁调用**：模型层的 `RMSNorm`；开编译时由 `VllmIRLoweringPass` 换成参考实现，交给 Inductor 生成 Triton kernel；
- **依赖的私有结构**：无。参数是输入、权重、epsilon；
- **结论**：框架与编译器。

六条判据的读数：没有私有状态；契约多年不变；带宽受限、硬件亲和度低，Inductor 生成的 kernel 还能和前后的加残差、量化融在一起；每个框架都有一份（PyTorch 的 `_fused_rms_norm`、FlashInfer 的 `rmsnorm`、TE 的 `nvte_rmsnorm_fwd`、vLLM 的 `_C.rms_norm`），复用到处都是，正说明它简单到每家都能写。vLLM 开编译时默认的优先级 `["native"]` 就是这个结论。

例外是 TP > 1 的时候：[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)讲过，H100、TP=2 的默认配置下，all-reduce、加残差和 RMSNorm 被一起换成 FlashInfer 的 `allreduce_fusion`。被交给领域库的是那个融合算子，决定它去处的是 all-reduce 的硬件亲和度，不是 RMSNorm。

### 5. custom all-reduce：留在引擎

- **谁定义**：vLLM `csrc/custom_all_reduce.cuh`，注册在 `_C_custom_ar` 命名空间；Python 侧是 `vllm/distributed/device_communicators/custom_all_reduce.py` 的 `CustomAllreduce`；
- **谁调用**：`CudaCommunicator.all_reduce` 按消息大小逐个尝试（[《推理侧算子》](/inference-side-operators.html)），不开编译时 decode 的小消息走它；
- **依赖的私有结构**：引擎的张量并行进程组、各卡之间共享的 IPC 缓冲区、CUDA Graph 捕获时用到的缓冲区地址；
- **结论**：引擎专属，正在被领域库的融合 all-reduce 取代。

它的状态耦合在 CUDA Graph 捕获这一步最明显：

```python title="vllm/distributed/device_communicators/custom_all_reduce.py：CustomAllreduce.capture 与 register_graph_buffers（v0.35.0，节选）"
@contextmanager
def capture(self):
    try:
        self._IS_CAPTURING = True
        yield
    finally:
        self._IS_CAPTURING = False
        if not self.disabled:
            # !ref reg
            self.register_graph_buffers()

def register_graph_buffers(self):
    # !ref meta
    handle, offset = ops.get_graph_buffer_ipc_meta(self._ptr)
    all_data = [[None, None] for _ in range(dist.get_world_size(group=self.group))]
    all_data[self.rank] = [handle, offset]
    ranks = sorted(dist.get_process_group_ranks(group=self.group))
    for i, rank in enumerate(ranks):
        # !ref bcast +3
        dist.broadcast_object_list(
            all_data[i], src=rank, group=self.group, device="cpu"
        )
    ...
    ops.register_graph_buffers(self._ptr, handles, offsets)
```

节选省略了日志与类型转换。

**说明**：

- `capture()` 被 vLLM 的 `GroupCoordinator.graph_capture` 包在 CUDA Graph 捕获外面，[捕获结束时登记缓冲区](#reg)：图里用到的每个输入地址，都要[取出 IPC 句柄](#meta)，再经引擎的进程组[广播给其他卡](#bcast)；
- 两卡（TP=2）时的过程：

```mermaid
%% 图：TP=2 时 custom all-reduce 在 CUDA Graph 捕获结束时登记缓冲区地址
sequenceDiagram
    participant MR as 两张卡的 model runner（同时进出）
    participant R0 as rank 0 的 CustomAllreduce
    participant R1 as rank 1 的 CustomAllreduce
    MR->>R0: with capture()：开始录 CUDA Graph
    MR->>R1: with capture()：开始录 CUDA Graph
    Note over R0,R1: 录制期间 all_reduce(registered=True) 直接用输入地址，地址先记成待登记
    MR->>R0: 退出 capture()
    MR->>R1: 退出 capture()
    R0->>R0: get_graph_buffer_ipc_meta 取出本卡地址的 IPC 句柄与偏移
    R1->>R1: 同上
    R0->>R1: broadcast_object_list（src = rank 0，引擎的 TP 进程组）
    R1->>R0: broadcast_object_list（src = rank 1）
    R0->>R0: register_graph_buffers：记下对端同一缓冲区的地址
    R1->>R1: register_graph_buffers
```

- 不在 CUDA Graph 里时走 `registered=False`：每次先把输入拷进初始化时登记好的缓冲区，源码注释估计这次拷贝不超过总延迟的 1%；
- 这个过程把引擎的三样东西绑在一起：何时捕获 CUDA Graph（vLLM 的 model runner 决定）、在哪个进程组上通信（vLLM 的并行状态）、哪些地址进图（vLLM 的输出预分配约定）。一个独立库要提供这个 kernel，就得接管这三件事里的回调。

硬件亲和度指向下层，状态耦合指向引擎，按第四章的规则留在引擎。但 v0.35.0 里已经能看到它往下走：FlashInfer 的融合 all-reduce 在创建工作区时接收引擎的进程组（`vllm/distributed/device_communicators/flashinfer_all_reduce.py` 的 `get_fi_ar_workspace(..., group)`），**状态在初始化时经显式参数传一次，之后每次调用只传张量**，状态耦合被拆开了，于是 H100、TP=2 的默认配置下，Llama 的 all-reduce 都和后面的 RMSNorm 一起换成了 FlashInfer 的融合 kernel，vLLM 自己的 custom all-reduce 只在不开编译或融合条件不满足时用到。

### 6. MoE：框架留在引擎，专家 GEMM 交给领域库

MoE 不是一个算子，而是一组算子的组合。vLLM 的 `modular_kernel.py` 把它拆成四段：

```text title="vllm/model_executor/layers/fused_moe/modular_kernel.py 的文件注释（v0.35.0，节选）"
[Router] → [Quantize-Dispatch] → [Permute-Experts-Unpermute] → [Combine]
```

| 段 | vLLM 里的实现 | 依赖的私有结构 | 放在哪 |
|---|---|---|---|
| Router | `router/` 下的 top-k 路由 | 专家到卡的映射（`expert_map_manager.py`） | 引擎 |
| Quantize-Dispatch 与 Combine | `prepare_finalize/` 下 15 个文件：DeepEP、Mooncake EP、mori、NIXL EP、FlashInfer NVLink 等 | 数据并行与专家并行的进程组、每卡的 token 数 | 引擎写框架，通信库可替换 |
| Permute-Experts-Unpermute | `experts/` 下 44 个文件：DeepGEMM、FlashInfer（含 TRT-LLM 来源的 kernel）、AITER、vLLM 自己的 Triton / CUTLASS / Marlin kernel，以及 CPU、XPU 和模拟实现 | 无：输入是排好序的 token 和专家权重 | 独立领域库为主 |
| 调优配置 | `configs/` 下 369 个 JSON，按（专家数、中间维度、GPU 型号、数据类型、块形状）命名 | 绑定 vLLM 自己的 Triton `fused_moe_kernel` | 引擎 |

Table: vLLM v0.35.0 里 MoE 的四段与各自的位置

**说明**：

- 四段的拆法本身就是按状态耦合切的：路由和通信依赖引擎的并行状态，留在引擎写成框架；专家的分组 GEMM 只吃张量，交给 DeepGEMM（`m_grouped_fp8_gemm_nt_contiguous` 等）、FlashInfer 这些库；
- vLLM 自己的 Triton `fused_moe_kernel` 也属于专家 GEMM 这一段，它和 369 个调优配置留在引擎，原因是硬件亲和度靠调优配置补：每种 GPU 型号要单独调出一组分块参数，配置只对这一个 kernel 有效。H100 SXM（文件名里的 `NVIDIA_H100_80GB_HBM3`）一个型号就有 62 个配置文件。配置的生成、失效与回归是[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)的内容；
- 结论：**MoE 层整体留在引擎，里面的专家 GEMM 按第二章的判据交给领域库**。

### 7. 采样：kernel 交给领域库，请求状态留在引擎

- **谁定义**：FlashInfer 的 `flashinfer.sampling.top_k_top_p_sampling_from_logits` 等；
- **谁调用**：vLLM 的 `Sampler.sample`；SGLang 的采样器也调用 FlashInfer 的 `top_k_top_p_sampling_from_probs`；
- **依赖的私有结构**：kernel 本身无；外面一层依赖每个请求的采样状态（`SamplingStates` 里的温度、是否设了种子、种子值）和 logprobs 的返回形式；
- **结论**：kernel 在独立领域库，状态与回退留在引擎。

```python title="vllm/v1/worker/gpu/sample/sampler.py：Sampler.sample 与 _sample_random（v0.35.0，节选）"
# sample：先判整批能不能走融合的采样 kernel
fused_sampler_eligible = not (
    (top_k is None and top_p is None)
    # !ref lp
    or (return_logprobs and self.logprobs_mode in PROCESSED_LOGPROBS_MODES)
    or self.sampling_states.any_greedy(idx_mapping_np)
    # !ref gen
    or self.sampling_states.any_explicit_seed(idx_mapping_np)
)
use_fused_sampler = (
    self.use_flashinfer or self.use_xpu_sampler
) and fused_sampler_eligible

# _sample_random：按结果选一条路
if use_fused_sampler:
    if self.use_flashinfer:
        # !ref fi +2
        sampled = flashinfer_sample(processed_logits, top_k, top_p).to(
            torch.int64
        )
    ...
else:
    processed_logits = apply_top_k_top_p(
        processed_logits, top_k, top_p, has_topp_only_rows=has_topp_only_rows
    )
    # !ref own +5
    sampled = gumbel_sample(
        processed_logits,
        expanded_idx_mapping,
        self.sampling_states.temperature.gpu,
        ...
    )
```

节选省略了前面施加采样参数、取 top-k / top-p 的几行，Intel GPU 的那条分支，以及 `gumbel_sample` 其余的参数（种子、token 位置等）。

**说明**：

- 整批里[有任何一个请求显式设了随机种子](#gen)，就不走 FlashInfer：它的随机数和行号有关，同一个种子换一行结果就变（第二章第 6 节）。有贪心请求时也不走；
- 需要返回处理后 logits 的 [logprobs 模式](#lp)也不能走 FlashInfer，它不输出中间结果；
- 条件都满足时[只把 logits、k、p 交给 FlashInfer](#fi)。FlashInfer 的采样用拒绝采样避免对整个词表排序（`flashinfer_sample` 的文档字符串），这是它比原语组合快的原因，也是这个 kernel 值得手写、值得放进被多个引擎共用的库的原因；
- 不走 FlashInfer 时用的是 [vLLM 自己的 `gumbel_sample`](#own)，它直接吃 `SamplingStates` 里每个请求的温度和种子：**带请求状态的那条路径，由引擎自己写**。

**例子**：`SamplingStates` 给每个请求槽位存一份采样参数，`Sampler.sample` 每步按 `idx_mapping_np`（批内第 i 行对应哪个槽位）把这一批的 `seeds_set` 取出来，只要有一个 `True`，整批换路径。

![带种子的请求让整批采样离开 FlashInfer（玩具：6 个槽位，vLLM v0.35.0）](/img/in-post/operator-placement-criteria-seed-fallback.svg)

**说明**：

- `seeds` 每个槽位都有值：`add_request` 在请求没传 `seed` 时填一个随机的 int64，`gumbel_sample` 对所有请求都用它；区分「用户要可复现」的是旁边的布尔数组 `seeds_set`，`any_explicit_seed` 就是 `np.any(seeds_set[idx_mapping_np])`；
- 判定按批不按行：第 t+1 步槽位 2、0、3 的请求参数一个没变，只因为同批来了一个带种子的请求，它们这一步的采样就从 FlashInfer 换成了 `apply_top_k_top_p` 加 `gumbel_sample`。真实规模下 batch 为 64、1 个请求带种子，64 行一起换；那个请求结束、槽位释放之后，下一步又回到 FlashInfer。这种忽快忽慢没有日志可查，启动时只打一次 `Using FlashInfer for top-p & top-k sampling.`，说明采样器具备走 FlashInfer 的条件，不说明每一步都走了。

### 8. 判定总表

| 算子 | 状态耦合 | 跨框架复用 | 算法收敛 | 硬件亲和 | 发版节奏 | 维护归属 | 结论 |
|---|---|---|---|---|---|---|---|
| KV 写入 `reshape_and_cache_flash` | 高：KV 布局、`slot_mapping`、`cache_dtype` | 低 | 低：5 种到 23 种 | 低 | 随引擎 | vLLM | 引擎专属 |
| FP8 块量化 GEMM | 无 | 高：vLLM、SGLang、FlashInfer | 高 | 高：按架构分别编译 | 钉提交即可 | DeepSeek，vLLM 带一份分支 | 独立领域库 |
| decode attention | 读：块表显式传入 | 高 | 高 | 高 | 领域库 1.5 周一版 | 领域库团队 | 独立领域库，翻译层留引擎 |
| RMSNorm | 无 | 高 | 高 | 低 | 不敏感 | 任何一层 | 框架与编译器 |
| custom all-reduce | 高：进程组、IPC 缓冲区、图地址登记 | 低：SGLang 复制后又重写 | 中 | 高：NVLink P2P | 随引擎 | vLLM | 引擎专属，正在被领域库的融合 all-reduce 取代 |
| MoE | 路由与通信高；专家 GEMM 无 | 专家 GEMM 高 | 低：44 个专家实现文件、15 个通信文件 | 高：按 GPU 型号调配置 | 随引擎 | 分段 | 框架在引擎，专家 GEMM 在领域库 |
| top-k / top-p 采样 | kernel 无；外层有每请求的种子 | 高：vLLM、SGLang | 高 | 中 | 领域库 1.5 周一版 | FlashInfer | kernel 在领域库，回退在引擎 |
| bf16 投影 GEMM | 无 | 所有框架 | 多年不变 | 高 | 不敏感 | NVIDIA | 硬件厂商库（cuBLAS） |

Table: 八个算子在六条判据上的读数与结论（vLLM v0.35.0，H100）

最后一行是对照：开头例子里如果权重不量化，投影就是 `F.linear` 调 cuBLAS。它满足判定流程里通向厂商库的每一个条件：没有私有状态、契约几十年不变、要手写、所有框架都需要、是行业标准原语。

## 六、放错层的后果

> **一个算子放错了层，会出什么事？[^q3]**

### 1. 放得太低：改动要等下层，缺的功能补不上

把算子放进下层，引擎就只能通过下层的接口和节奏改它。vLLM 里有三处痕迹：

| 现象 | 源码里的样子 | 引擎的应对 |
|---|---|---|
| 下层缺功能 | FlashInfer 的采样 kernel 把行号算进随机数，同一个种子换一行结果就变 | 带种子的请求改用 vLLM 自己的采样实现，这条路径由 vLLM 维护 |
| 下层的交付方式不合引擎的要求 | v0.28.0 时 DeepGEMM 的绑定用 pybind11，每个 Python 版本要各编一份 `.so` | 先按 Python 版本逐个构建；后来维护 `vllm-project/DeepGEMM` 分支，换成只编一份的 abi3 绑定 |
| 下层的新版本到得慢 | vLLM v0.35.0 默认装上的 NCCL 已经发布 186 天（[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)） | 留出环境变量 `VLLM_NCCL_SO_PATH` 加载指定的 `libnccl.so` |

Table: 算子在下层时引擎遇到的三种约束（vLLM v0.35.0）

这三处都是可以接受的代价，因为它们对应的算子没有私有状态，引擎绕得开。**真正放错的情况是把有状态的算子放下去**：假设 vLLM 改用 FlashInfer 的 `append_paged_kv_cache` 写 KV，那么每加一种 KV 存储类型（一年多里加了 18 种），都要走下面这一趟：

```mermaid
%% 图：假设 KV 写入放在 FlashInfer，给 vLLM 加一种 KV 存储类型要走的路（天数取第二章第 5 节的最坏情况）
sequenceDiagram
    participant D as vLLM 开发者
    participant FI as FlashInfer 仓库
    participant VL as vLLM 仓库
    participant U as vLLM 用户
    D->>FI: 第 0 天：PR，给写入 kernel 加新存储类型的分支
    Note over FI: 库的通用测试不保证覆盖 vLLM 的 -1 补齐行<br/>或 DCP 下不归本卡的 token
    FI->>FI: 合入，等下一次发版（最长 20 天）
    FI-->>VL: 第 20 天：发版
    VL->>VL: 改钉版本，等 vLLM 发版（最长 18 天）
    VL-->>U: 第 38 天：新存储类型能用
    Note over D,U: 写入 kernel 在 vLLM 自己的 csrc 里时：合入后最长 23 天
```

**说明**：

- 每种新存储类型最多多等 15 天；一年多 18 种，最坏情况下累计 270 天「代码写好了、用户用不上」；
- 更难补的是正确性：补齐行和上下文并行的条件来自 vLLM 的调度器。FlashInfer 自己的通用测试不保证覆盖 `-1` 和 DCP 的约定；vLLM 要用集成测试守住这些边界，两边也可以共享同一份契约样例；
- 出了错还要两边对账：问题在 FlashInfer 的 kernel 里，还是 vLLM 传错了参数，要两个仓库的人一起查。

### 2. 放得太高：每个引擎各写一份

反过来，一个多个引擎都需要、又没有私有状态的算子留在某一个引擎里，其他引擎就会复制一份，各自修改、各自调优。vLLM 与 SGLang 之间就有这样几份：

| 算子 | SGLang v1.0.0 里的来源说明 | 现在的状态 |
|---|---|---|
| custom all-reduce 的 CUDA kernel | `kernels/aot/csrc/allreduce/custom_all_reduce.cuh`：「Adapted from vllm v0.8.2」（2025-03-24） | SGLang 的版本 799 行，vLLM 的 364 行；SGLang 在 CUDA 上默认已改用自己重写的 `CustomAllReduceV2`，这一份留作回退 |
| custom all-reduce 的 Python 封装 | `srt/distributed/device_communicators/custom_all_reduce.py`：改编自 vLLM v0.6.4.post1（2024-11-15） | 各自维护 |
| MoE 的 Triton kernel | `srt/layers/moe/moe_runner/triton_utils/fused_moe.py`：改编自 vLLM 2024-11-15 的一个提交 | 各自维护 |
| MoE 的调优配置 | SGLang 按 Triton 版本分目录放了 405 个 `E=…` 配置文件 | vLLM 的 369 个按 GPU 型号命名；两边为各自的 kernel 各调一遍 |

Table: vLLM 与 SGLang 之间互相复制的算子（vLLM v0.35.0、SGLang v1.0.0）

复制是双向的：vLLM 查找 MoE 配置文件的 `get_moe_configs` 上面也写着「Adapted from: https://github.com/sgl-project/sglang/pull/2628」。

**说明**：

- 复制本身不是错误，在算子还在快速变化、没有合适的库可放时，复制是最快的办法；
- 代价在之后：同一个 bug 要在两个仓库里各找一遍、各修一遍；同一块 GPU 的调优要做两遍；一边的优化另一边要手工移植；
- MoE 的专家 GEMM 后来交给了 DeepGEMM、FlashInfer，两个引擎都直接调用，这一段就不再复制。**判据说「该放下去」而还没放下去的算子，复制的份数会一直增加**。算子怎样从引擎下沉到库，是[《算子在库之间的流动》](/operators-flowing-between-libraries.html)的内容。

### 3. 排查：一个算子实际落在哪一层

放置是设计时的决定，运行时实际用的是哪一层的实现，要靠日志和条件判断确认。下面四种情况在 vLLM v0.35.0 里都查得到：

| 症状 | 怎么定位 | 怎么修 |
|---|---|---|
| FP8 块量化线性层没用上预期的库 | 启动日志里找 `Selected <类名> for Fp8LinearMethod`（`init_fp8_linear_kernel` 打一次）：H100 上应该是 `FlashInferFp8DeepGEMMDynamicBlockScaledKernel` 或 `DeepGemmFp8BlockScaledMMKernel`；候选全部不可用时启动报 `Failed to find a kernel ...`，后面逐个列出每个候选的原因 | 用 `--linear-backend deep_gemm` 只留 DeepGEMM；这个后端对某类层没有 kernel 时打 `--linear-backend=... was requested, but no ... kernel exists` 警告，回到正常的候选顺序 |
| decode 的小消息 all-reduce 没走 custom all-reduce | 日志找 `Custom allreduce is disabled ...`：world size 不受支持、两块以上只有 PCIe 的卡、没有 P2P 或 P2P 测试失败；没有这条日志时看 `should_custom_ar` 的条件：TP 不超过 8、消息字节数是 16 的倍数、两卡或全互联、小于缓冲区上限 | 硬件条件不满足时这是正确的回退（NCCL）；确认不需要时显式设 `disable_custom_all_reduce=True` 消掉警告 |
| 采样比预期慢，没走 FlashInfer | 没有日志；条件在 `Sampler.sample`：整批里有一个请求设了 `seed`、有贪心请求，或 logprobs 模式要处理后的 logits，就整批改走 vLLM 自己的实现 | 不需要可复现时请求里不传 `seed`；需要时接受这条路径的开销 |
| 下层库的修复已经发版，引擎还没用上 | 查引擎钉的版本：`flashinfer-python==`、`torch==`，NCCL 跟着 PyTorch wheel 的 `nvidia-nccl-cu13==` | NCCL 可以用 `VLLM_NCCL_SO_PATH` 让 vLLM 加载指定的 `libnccl.so`，兼容性由部署者负责；其他库等引擎改钉版本 |

Table: 确认一个算子实际用了哪一层实现的四种情况（vLLM v0.35.0）

**说明**：

- 第一行的日志是 `info_once`，只打一次，类名就是第五章第 2 节候选表里的名字；
- 第三行是放置判据在运行时的直接体现：kernel 在领域库，状态在引擎，**带了引擎状态的请求一出现，调用就回到引擎**。

### 4. 小结

- 放得太低的代价是等待和受限：引擎只能通过下层的接口和节奏改它，缺的功能只能绕开；没有私有状态的算子绕得开，有私有状态的绕不开；
- 放得太高的代价是复制：custom all-reduce、MoE 的 Triton kernel 与调优配置在 vLLM 和 SGLang 里各有一份，各自演进；
- 两种代价不对称：太高只是重复劳动，可以事后下沉；有状态的算子放得太低，一份数据格式由两个仓库共同拥有，事后很难收回来。

## 七、本文小结

1. **六条判据**：与引擎私有状态的耦合、跨框架复用、算法收敛程度、硬件亲和度、发版与交付节奏、维护归属。每条都对应一个可以在源码里查的问题：参数由谁产出、别的框架有没有、契约变了几次、按哪些架构编译、改动跟着谁变、缺口谁来补。
2. **状态耦合是前提**：查法是把 schema 的每个参数追到产出它的地方。`reshape_and_cache_flash` 的八个参数里六个来自 vLLM 的私有结构，DeepGEMM `fp8_gemm_nt` 的参数只有激活、权重、各自的 scale 和输出。
3. **冲突时以状态耦合为准**：私有格式跨层的接口代价最高（vLLM 的 KV 存储类型一年多里从 5 种变成 23 种），格式由写它的算子定义（vLLM 和 SGLang 的 KV 写入约定互不相同，FlashInfer 的 `append_paged_kv_cache` 两个引擎都不用），状态的不变量只有引擎能测。
4. **能拆先拆**：读状态的 kernel 可以交给领域库，由库定义显式接口、引擎写翻译层（`block_table` 到 FlashInfer 的 CSR 三数组）；状态在初始化时传一次也是一种拆法（FlashInfer 的融合 all-reduce 在创建工作区时接收进程组）。写状态的 kernel 一般拆不开；Hopper 上 `nvfp4` 的写入能交给 FlashInfer，是因为读它的也是 FlashInfer，slot 号又成了显式参数。
5. **七个算子的结论**：KV 写入、custom all-reduce 留在引擎；FP8 块量化 GEMM、decode attention 进领域库；RMSNorm 交给框架与编译器；MoE 框架在引擎、专家 GEMM 在领域库；采样的 kernel 在领域库、请求状态与回退在引擎。bf16 GEMM 与 NCCL 这类标准原语在厂商库。
6. **代价要算成数**：一个不认识 -1 的写入实现，每个补齐行每步改坏另一个请求 64 KiB 的 KV（Llama 3 8B，TP=2）；一个修复合入引擎最晚 23 天到用户，合入 FlashInfer 38 天，PyTorch 129 天，NCCL 310 天；同一个 FP8 GEMM，decode（M = 64）带宽受限、prefill（M = 8192）算力受限。
7. **放错层的代价不对称**：放得太高是复制（SGLang 的 custom all-reduce 改编自 vLLM v0.8.2，MoE 配置 vLLM 369 个、SGLang 405 个），可以事后下沉；有状态的算子放得太低，格式由两个仓库共同拥有，很难收回。

## 八、自测

1. `reshape_and_cache_flash` 的八个参数里，哪几个不是由本层计算产出的？分别来自哪里？

   <details markdown="1"><summary>答案</summary>
   六个：`key_cache`、`value_cache` 是启动时分配的 `kv_cache` 的两个视图，形状由 attention 后端的 `get_kv_cache_shape` 决定；`slot_mapping` 由 worker 里的 `BlockTables.compute_slot_mappings` 用调度器分配的块号算出；`kv_cache_dtype` 来自 `CacheConfig.cache_dtype`；`k_scale`、`v_scale` 是 `Attention` 层的缓冲区。只有 `key`、`value` 是本层算出的。
   </details>

2. vLLM 用 FlashInfer 后端做 attention、KV 按 FP8 存时，KV cache 是谁写的？FlashInfer 提供了 `append_paged_kv_cache`，vLLM 为什么不用？

   <details markdown="1"><summary>答案</summary>
   仍然是 vLLM 自己的 `reshape_and_cache_flash`。写入算子定义了 KV cache 的格式（布局、-1 跳过补齐行、23 种存储类型），用 FlashInfer 的写入函数就要改用 FlashInfer 定义的格式，调度器、CUDA Graph 补齐、上下文并行对格式的假设都要跟着改，每加一种格式还要等 FlashInfer 发版。读路径可以交出去，是因为读的接口（块表）能用显式参数表达。
   </details>

3. 三个请求本步写完后长度分别是 33、16、1，`block_table` 三行是 `[4, 8, 1]`、`[6]`、`[3]`，每块 16 个 token。vLLM 交给 FlashInfer 的 `paged_kv_indptr`、`paged_kv_indices`、`paged_kv_last_page_len` 各是什么？

   <details markdown="1"><summary>答案</summary>
   块数是 33、16、1 各除以 16 向上取整：3、1、1，所以 `paged_kv_indptr = [0, 3, 4, 5]`，`paged_kv_indices = [4, 8, 1, 6, 3]`。最后一块的 token 数是长度对 16 取余：1、0、1，余数为 0 且长度不为 0 时取 16，所以 `paged_kv_last_page_len = [1, 16, 1]`。
   </details>

4. 例子里把 batch 从 64 改成 16，H100 上 FP8 块量化投影 GEMM 用的是哪个库？假如装的 FlashInfer 没有 `fp8_blockscale_gemm_sm90`，又是哪个？

   <details markdown="1"><summary>答案</summary>
   M = 16 < 32，候选表第一项 `FlashInferFp8DeepGEMMDynamicBlockScaledKernel` 在 `torch.cond` 里走 FlashInfer 的 swapAB 分支。FlashInfer 没有这个 kernel 时第一项整个不可用（它要求 FlashInfer 和 DeepGEMM 两边都支持），落到第二项 `DeepGemmFp8BlockScaledMMKernel`，用 DeepGEMM。
   </details>

5. custom all-reduce 依赖 NVLink 的 P2P，硬件亲和度很高，为什么仍然留在 vLLM 里？什么变化让它开始被替换？

   <details markdown="1"><summary>答案</summary>
   因为它的状态耦合高：要用引擎的进程组交换 IPC 句柄，要在 CUDA Graph 捕获结束时把图里用到的缓冲区地址登记、广播给其他卡，捕获的时机、进程组、输出地址都由引擎决定。判据冲突时以状态耦合为准。FlashInfer 的融合 all-reduce 在创建工作区时接收引擎的进程组，之后每次调用只传张量，状态在初始化时传一次，耦合被拆开了，于是 H100、TP=2、默认 `-O2` 时 all-reduce 与 RMSNorm 一起换成了 FlashInfer 的 kernel。
   </details>

6. 一个请求指定了随机种子，和其他 63 个请求在同一个 batch 里 decode。这一步的 top-k / top-p 采样走 FlashInfer 吗？这说明了哪条判据？

   <details markdown="1"><summary>答案</summary>
   不走。`Sampler.sample` 发现 `SamplingStates.any_explicit_seed` 为真，整批改用 vLLM 自己的 `gumbel_sample`，它按每个请求的种子采样；FlashInfer 的 kernel 生成随机数时把行号也算进去，同一个种子换一行结果就变。这说明状态耦合：kernel 本身无状态、可以交给领域库，但「每个请求一个种子」是引擎的请求状态，带着它的调用只能留在引擎。
   </details>

7. vLLM 的 `fused_moe/configs/` 有 369 个调优文件，SGLang 有 405 个，两边为什么不共用一份？

   <details markdown="1"><summary>答案</summary>
   调优配置只对它所调的那个 kernel 有效。两份配置分别对应 vLLM 和 SGLang 各自维护的 Triton `fused_moe_kernel`（SGLang 的改编自 vLLM 2024-11 的一个提交，之后各自演进），kernel 不同，分块参数的最优值也不同；SGLang 还按 Triton 版本分目录存放。这是「放得太高」的代价：同一类 kernel 留在两个引擎里，同一块 GPU 要调两遍。
   </details>

8. 玩具缓存有 8 个 slot（每块 4 个），`slot_mapping = [4, 5, 6, -1]`，最后一行是补齐行。用 `cache[slot_mapping] = key` 写入，哪个 slot 被改坏？换到 Llama 3 8B、TP=2、32 层，每个补齐行每步改坏多少字节？

   <details markdown="1"><summary>答案</summary>
   slot 7：通用下标把 -1 读成最后一个。真实规模下每卡 4 个 KV head，一个 token 一层的 K、V 是 4 × 128 × 2 × 2 B = 2 KiB，32 层共 64 KiB。vLLM 的 `reshape_and_cache_flash` 见到负的 slot 直接返回，所以不会出这个错；这个约定只有引擎知道，是 KV 写入留在引擎的理由之一。
   </details>

9. 开头场景里 o_proj 也是 FP8 块量化：TP=2 时每卡 K = 2048、N = 4096，decode 一步 M = 64。它在 H100 SXM 上是算力受限还是带宽受限？带宽下限约多少？

   <details markdown="1"><summary>答案</summary>
   计算量 2 × 64 × 2048 × 4096 ≈ 1.07 GFLOP；读写字节约 9.05 MB（权重 8 MiB、激活 128 KiB、bf16 输出 512 KiB，加上 scale），算术强度约 119 FLOP/B，远低于 1979 ÷ 3.35 ≈ 591，带宽受限。带宽下限 9.05 MB ÷ 3.35 TB/s ≈ 2.7 µs，算力下限只有 0.54 µs。
   </details>

[^q0]: 先看与引擎私有状态的耦合：把 schema 的每个参数追到产出它的地方，参数里有引擎定义的格式（KV 布局、`slot_mapping` 的 -1 约定、KV 存储类型、进程组与 CUDA Graph 地址登记、每个请求的随机数生成器），而且拆不出来的，留在引擎。没有私有状态，或者无状态的核心能拆出来、状态与翻译层留在引擎的，再依次看：契约还在变的先在引擎里迭代；契约稳定、编译器从原语生成就够快的交给框架与编译器（RMSNorm）；要手写、只有一个引擎需要的留在引擎；多个框架都需要的进独立领域库（FP8 块量化 GEMM、decode attention、top-k / top-p 采样 kernel）；语义是多年不变的行业标准原语的进硬件厂商库（bf16 GEMM、NCCL）。发版节奏与维护归属决定落到下层之后引擎钉版本、钉提交还是维护分支。详见[第二章](#二六条判据)、[第四章](#四判据冲突时以状态耦合为准)。

[^q1]: 六条逐条：状态耦合，`reshape_and_cache_flash` 的八个参数里六个来自 vLLM 的私有结构（后端定义的 KV 布局、由调度器块号算出并用 -1 表示跳过的 `slot_mapping`、23 种取值的 `kv_cache_dtype`、`Attention` 层的 scale 缓冲区），DeepGEMM `fp8_gemm_nt` 的参数只有激活、权重、各自的 scale 和输出；跨框架复用，KV 写入只有 vLLM 用（SGLang 用自己的 `store_cache`，FlashInfer 的 `append_paged_kv_cache` 两个引擎都不用），DeepGEMM 被 vLLM、SGLang 和 FlashInfer 的 MoE 专家并行后端调用；算法收敛，vLLM 的 KV 存储类型从 v0.10.0 的 5 种变成 v0.35.0 的 23 种，FP8 块量化的契约固定为 1 × 128 激活分组、128 × 128 权重分块；硬件亲和，KV 写入是带宽受限的拷贝，DeepGEMM 按 `9.0a`、`10.0f`、`12.0f` 分别编译；发版节奏，KV 写入要跟着新 KV 格式随 vLLM 两周多一版，FP8 GEMM 契约稳定，按提交钉住即可；维护归属，KV 格式的不变量只有 vLLM 能测，DeepGEMM 由 DeepSeek 的仓库维护。所以前者是引擎专属，后者是独立领域库；交出去的只是 kernel，分组检查、按模型排除、权重布局转换仍在 vLLM 里。详见[第三章](#三一对对照kv-写入与-fp8-块量化-gemm)。

[^q2]: 以与引擎私有状态的耦合为准，它是前提条件，其余五条在它满足之后才比较。理由有三：私有格式跨层传递的接口代价最高，格式按引擎的节奏变，每变一次下层都要配合发版、引擎再改钉版本；状态的格式由写它的算子定义，多个引擎各有一套（vLLM 用 -1、SGLang 用预留的 0 号 slot 吸收补齐行），下层库要么支持每一套，要么定义第三套而没人用；状态的不变量（补齐行不写、不归本卡的 token 不写）只有引擎造得出测试输入。状态耦合高时先问能不能拆：读状态的 kernel 可以由库定义显式接口、引擎写翻译层后交出去（decode attention、采样），状态在初始化时传一次也是一种拆法（FlashInfer 融合 all-reduce 的工作区接收进程组）；拆不开的留在引擎（KV 写入，以及仍在 CUDA Graph 捕获里登记地址的 custom all-reduce）。详见[第四章](#四判据冲突时以状态耦合为准)。

[^q3]: 放得太低，引擎只能通过下层的接口和节奏改它：FlashInfer 的采样 kernel 把行号算进随机数，带种子的请求只能改用 vLLM 自己的采样实现；DeepGEMM 的 pybind11 绑定要按 Python 版本各编一份，vLLM 后来维护了一份分支才换掉；下层新版本到引擎要经过逐层钉版本，vLLM v0.35.0 默认的 NCCL 已经发布 186 天。无状态的算子这些都绕得开，有状态的算子放下去则一份格式由两个仓库共同拥有，每加一种格式都要等下层发版。放得太高，其他引擎就复制一份：SGLang 的 custom all-reduce CUDA kernel 改编自 vLLM v0.8.2、Python 封装改编自 v0.6.4.post1，MoE 的 Triton kernel 改编自 vLLM 2024-11 的一个提交，两边的 MoE 调优配置各 369 和 405 个，同一个 bug 两边各修、同一块 GPU 两边各调。前者事后很难收回，后者可以事后下沉。详见[第六章](#六放错层的后果)。
