---
layout: post
series: operator-development
title: "算子开发（04）：LoRA：按请求挂不同 adapter 的线性层"
subtitle: "Multi-LoRA Linear Layers: Per-Request Adapters, Slot Layout, SGMV / BGMV Kernels and Integration"
tags: [Operator, Kernel, vLLM, LoRA, GEMM, AI-Infra]
catalog: true
---

> **更新 @2026-12-20**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布），训练侧 LoRA 的 Megatron-Bridge 引用基于 v0.7.1（2026-11-19 发布），两者都晚于本文日期。Triton kernel 的运行输出取自 Triton 3.9.0 的解释器（kernel 按 3.8.0 写，3.9.0 晚于本文日期）。

[《低比特线性层》](/low-bit-linear-layer-operators.html)里，一个线性层绑的是权重在显存里的布局：kernel 在加载时选定，权重按它重排，之后每一步、每一行都乘同一份权重。LoRA 线性层多绑一样东西：**每个请求各自的 adapter**。同一批里，请求 R0 挂客服 adapter、R2 挂代码 adapter、R1 什么都不挂，甚至两个 adapter 的 rank 都不一样。基座的矩阵乘 $$xW$$ 整批共用；低秩增量 $$s \cdot (xA)B$$ 每个请求不同。

这类算子的「什么时候定」因此分成两半：

- **adapter 的权重在构造和加载时按槽位分配**。启动时为每个带 LoRA 的层一次性分配 `max_loras` 个槽位，每个槽位按 `max_lora_rank` 留足空间；一个 adapter 被用到时，它的 A、B 拷进某个空槽位，之后一直待在那里，直到被换出；
- **每一步按这批请求的 adapter 编号，决定每一行乘哪一份 A、B**。编号表（`token_lora_mapping`）每步重建一次，kernel 读它去对应的槽位取权重。

所以 LoRA 的实现由三部分组成：槽位里的权重布局、每步建好的「行 → 槽位」编号表、按编号表取权重做矩阵乘的 kernel。本文的核心问题是：

> **LoRA 线性层绑了什么，哪些在加载时定、哪些每一步才定？[^q0] 同一批里各行挂不同 adapter 时，怎样用一次 kernel 启动把低秩增量算完？[^q1] 自己写一个 LoRA kernel 接进 vLLM v0.35.0，要实现哪些接口，怎样被用上？[^q2]**

> **LoRA 线性层 = 基座线性层（可以是任何一种低比特实现）+ 一组按行选权重的小矩阵乘。基座那一半不知道 LoRA 存在；LoRA 那一半不读基座的权重，只读激活和槽位里的 A、B，算完加到基座的输出上。**

LoRA 的算法原理（为什么低秩够用、A 随机 B 为零的初始化、四本账）不在本文范围，见[《LoRA 专题（01）：低秩假设：为什么两个瘦矩阵够用，以及它省了哪几本账》](/lora-low-rank-hypothesis-gradients-and-accounts.html)；adapter 文件、合并与多 LoRA 服务的成本账见[《LoRA 专题（03）：工程：adapter 文件、合并、多 LoRA 服务与参考模型》](/lora-in-production-adapters-merging-multi-lora-and-serving.html)。多 LoRA 在推理系统里怎样调度、槽位怎样随请求换入换出，[《大模型推理系统揭秘（09）：请求形态的扩展：multi-LoRA 与多模态》](/request-shapes-multi-lora-and-multimodal.html#三multi-lora同一个-batch每一行乘不同的权重)有一节逐步演示；本文讲的是算子本身：怎么算、怎么实现、有哪几种实现、怎样接进引擎。

## 一、总览

本文按**实现一个多 adapter LoRA 线性层的先后**组织：先弄清它算什么、为什么不能一次矩阵乘做完（第二章），自己写四个 PyTorch 版本和一个 Triton kernel（第三章），再看 vLLM、Punica、S-LoRA、SGLang 和训练框架的实现各怎样排数据、怎样分块（第四章）、什么条件下选哪种（第五章），然后是接进 vLLM 要碰的层、槽位、每步元数据和接口（第六章），最后是测试（第七章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从「每行乘不同的 A、B」到接进 vLLM
flowchart TB
    subgraph GA["算什么、怎么写（第二、三章）"]
        direction TB
        C2["<b>LoRA 线性层算什么（第二章）</b><br/>• y = xW + s·(xA)B，三个请求手算<br/>• 每行的 A、B 不同，基座那次矩阵乘帮不上<br/>• rank 不同时补 0、基座可以是低比特"]
        C3["<b>自己写：四个 PyTorch 版本与一个 Triton kernel（第三章）</b><br/>• 把 adapter 按槽位堆成大张量<br/>• 按请求循环、SGMV 按段、按 adapter 分组、gather<br/>• 各做几次矩阵乘，结果在容忍度内相等<br/>• Triton：按排好的行号表分组取行，shrink、expand 各一次启动"]
        C2 -- "把手算的步骤写成代码" --> C3
    end
    subgraph GB["现有实现与选择（第四、五章）"]
        direction TB
        C4["<b>现有实现的做法（第四章）</b><br/>• Punica 的 SGMV 与 BGMV<br/>• 槽位布局：[max_loras, 1, rank, in]<br/>• vLLM 的 Triton kernel：排序后按组取行<br/>• shrink 与 expand 分开、各自分块<br/>• CPU、XPU，MoE 层上的 LoRA<br/>• S-LoRA 的统一分页、SGLang 的分块 SGMV<br/>• 训练侧：单 adapter，重点在反向与张量并行"]
        C5["<b>什么时候选哪种（第五章）</b><br/>• 按 adapter 数、rank、混杂程度、prefill 与 decode<br/>• v0.35.0 里的选择点<br/>• 槽位的显存账<br/>• 固定槽位还是统一分页"]
        C4 -- "同一件事有几种做法" --> C5
    end
    subgraph GC["接进引擎（第六、七章）"]
        direction TB
        C6["<b>接进 vLLM（第六章）</b><br/>• 层怎样被换成带 LoRA 的版本<br/>• 槽位管理与 LRU<br/>• 每步的编号表从哪来<br/>• 与 CUDA Graph、编译的关系<br/>• 加一种 kernel 要实现的接口"]
        C7["<b>测试与验收（第七章）</b><br/>• 和逐 adapter 循环的参考比<br/>• 容忍度与测试文件"]
        C6 -- "怎样确认接对了" --> C7
    end
    C3 -- "真实 kernel 怎样一次做完" --> C4
    C5 -- "选定的实现由谁调用" --> C6
    classDef basic fill:#e3f2fd,stroke:#1565c0
    classDef impl fill:#fff3e0,stroke:#b45309
    classDef eng fill:#e8f5e9,stroke:#2e7d32
    class C2,C3 basic
    class C4,C5 impl
    class C6,C7 eng
```

**说明**：

- **LoRA 线性层算什么**：公式、三重循环，以及 hidden 4、rank 2 的三个请求逐步手算；为什么多 adapter 混批不能直接做一次矩阵乘（[第二章](#二lora-线性层算什么)）；
- **自己写：四个 PyTorch 版本与一个 Triton kernel**：槽位堆叠、四种算法，在手算例子和一个 8 请求的批上对数，数各做了几次矩阵乘；再用 Triton 写一对按组取行的 shrink、expand kernel，和 CPU 参考对拍（[第三章](#三自己写四个-pytorch-版本与一个-triton-kernel)）；
- **现有实现的做法**：Punica 的两种 kernel 语义、vLLM 的槽位布局与 Triton kernel、shrink 与 expand 的分块、CPU 与 [XPU](# "tip: Intel 的 GPU（Arc、Data Center GPU Max 等）在 PyTorch 和 vLLM 里的设备名。") 的实现、[MoE](# "tip: Mixture of Experts，混合专家：FFN 换成多个专家，每个 token 只走其中几个。见《MoE 层（上）：算什么、怎样分段、现有实现》。") 层上的 LoRA，以及 S-LoRA 的统一分页、SGLang 的分块 SGMV、训练侧的 LoRA（[第四章](#四现有实现的做法)）；
- **什么时候选哪种**：一张按 adapter 数量、rank、混杂程度、prefill 与 decode 排的判断表，v0.35.0 里真正存在的几个选择点，槽位的显存账，以及固定槽位和统一分页两条路线的取舍（[第五章](#五什么时候选哪种)）；
- **接进 vLLM**：从加载模型到每步前向的时间线，层的替换、槽位、编号表、CUDA Graph，以及加一种 kernel 要实现的方法（[第六章](#六接进-vllm)）；
- **测试与验收**：v0.35.0 里对应的测试文件、参考实现和容忍度（[第七章](#七测试与验收)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | LoRA 线性层算什么 | 公式与循环<br/>三个请求的手算<br/>为什么不能一次矩阵乘<br/>rank 不同的 adapter<br/>和低比特线性层的关系 |
| 三 | 自己写：四个 PyTorch 版本与一个 Triton kernel | 槽位：把 adapter 堆成大张量<br/>按请求循环，以及按连续段<br/>按 adapter 分组再批量乘<br/>gather 成批量矩阵乘<br/>四个版本对数<br/>bf16 下的对数<br/>用 Triton 写 GPU 版 |
| 四 | 现有实现的做法 | 目录与分工<br/>Punica 的 SGMV 与 BGMV<br/>槽位布局<br/>vLLM 的 Triton kernel：排序后按组取行<br/>shrink 与 expand<br/>CPU 与 XPU<br/>MoE 层上的 LoRA<br/>FP8 的 LoRA kernel<br/>S-LoRA：adapter 与 KV cache 共池分页<br/>SGLang 的分块 SGMV 与 FlashInfer 的 segment GEMM<br/>训练侧的 LoRA<br/>对照表 |
| 五 | 什么时候选哪种 | 判断表<br/>v0.35.0 里的选择点<br/>槽位的显存账<br/>固定槽位还是统一分页 |
| 六 | 接进 vLLM | 时间线<br/>层的替换<br/>槽位管理<br/>每一步的编号表<br/>与 CUDA Graph、编译的关系<br/>加一种 LoRA kernel |
| 七 | 测试与验收 | 测试文件<br/>和谁比、容忍度<br/>确认用的是哪个实现 |
| 八 | 本文小结 |  |
| 九 | 自测 | 10 道题 |

表：本文的章节安排

## 二、LoRA 线性层算什么

### 1. 公式与循环

基座线性层算 $$y = xW$$：$$x$$ 是一行激活（长度 $$d_{in}$$），$$W$$ 是 $$d_{in} \times d_{out}$$ 的权重。LoRA 在旁边加一条低秩支路：

$$y = xW + s \cdot (xA)B,\qquad A \in \mathbb{R}^{d_{in} \times r},\ B \in \mathbb{R}^{r \times d_{out}},\ s = \frac{\alpha}{r}$$

**说明**：

- $$r$$ 是 adapter 的秩（rank），比 $$d_{in}$$、$$d_{out}$$ 小得多，常见 8 到 64；
- $$xA$$ 把 $$d_{in}$$ 维压到 $$r$$ 维，叫 **shrink**；$$(xA)B$$ 再从 $$r$$ 维展回 $$d_{out}$$ 维，叫 **expand**。vLLM 的 kernel 就叫这两个名字；
- $$s$$ 是缩放系数，等于训练时的 $$\alpha$$ 除以 $$r$$（[rsLoRA](# "tip: rank-stabilized LoRA，把缩放系数改成 α 除以 r 的平方根，让大 rank 时也能训。") 是 $$\alpha / \sqrt{r}$$，`vllm/lora/peft_helper.py` 的 `_scaling`）。它是每个 adapter 自己的常数；
- **多 adapter** 指同一批里不同的行挂不同的 $$(A, B, s)$$，也可以不挂。

写成循环，每个 token 一行：

```python title="多 adapter LoRA 线性层的循环"
for t in range(T):                  # 这一批的每个 token
    i = lora_of[t]                  # 这一行挂的 adapter，-1 表示不挂
    y[t] = x[t] @ W                 # 基座：所有行共用 W
    if i >= 0:
        h = x[t] @ A[i]             # shrink：d_in 维压到 r 维
        y[t] += s[i] * (h @ B[i])   # expand：r 维展回 d_out 维，加到基座输出上
```

计算量：基座每个 token 是 $$2 d_{in} d_{out}$$，LoRA 支路是 $$2r(d_{in} + d_{out})$$。以 Llama 3 8B 一层里的四个线性层（`qkv_proj`、`o_proj`、`gate_up_proj`、`down_proj`）、rank 16 为例：

```text title="Llama 3 8B 一层、rank 16：每个 token 的乘加次数"
基座：2 × 4096 × (6144 + 4096 + 28672) + 2 × 14336 × 4096 = 436,207,616
LoRA：2 × (622,592 + 688,128)                               =   2,621,440
比值：0.60%
```

LoRA 那一行的两个数是这一层所有 A 和所有 B 的元素个数（第五章第 3 节逐项列出）。**计算量不到基座的百分之一，难处不在算力，在「每一行乘的矩阵不一样」。**

### 2. 三个请求的手算

取 $$d_{in} = d_{out} = 4$$，一批三个请求，每个请求这一步只有一个 token：

$$W = \begin{pmatrix} 1&0&0&1\\ 0&1&0&0\\ 0&0&1&0\\ 1&0&0&1 \end{pmatrix},\quad
A_0 = \begin{pmatrix} 1&0\\ 0&1\\ 1&0\\ 0&1 \end{pmatrix},\ B_0 = \begin{pmatrix} 1&0&1&0\\ 0&1&0&-1 \end{pmatrix},\quad
A_1 = \begin{pmatrix} 1\\ 0\\ 1\\ 1 \end{pmatrix},\ B_1 = \begin{pmatrix} 0&1&0&1 \end{pmatrix}$$

adapter 0 的 rank 是 2，$$\alpha = 1$$，$$s_0 = 1/2 = 0.5$$；adapter 1 的 rank 是 1，$$\alpha = 2$$，$$s_1 = 2/1 = 2$$。

| 请求 | 输入 x | 挂的 adapter | 基座输出 xW |
|---|---|---|---|
| R0 | (1, 2, 0, 1) | adapter 0（rank 2，s = 0.5） | (2, 2, 0, 2) |
| R1 | (0, 1, 1, 2) | adapter 1（rank 1，s = 2） | (2, 1, 1, 2) |
| R2 | (2, 0, 1, 1) | 不挂 | (3, 0, 1, 3) |

表：三个请求的输入、所挂的 adapter 与基座输出

基座输出按行算：$$xW$$ 是 W 各行按 x 的分量加权相加。R0 是 $$1 \times (1,0,0,1) + 2 \times (0,1,0,0) + 1 \times (1,0,0,1) = (2, 2, 0, 2)$$；R1 是 $$(0,1,0,0) + (0,0,1,0) + 2 \times (1,0,0,1) = (2, 1, 1, 2)$$；R2 是 $$2 \times (1,0,0,1) + (0,0,1,0) + (1,0,0,1) = (3, 0, 1, 3)$$。

再算低秩增量：

| 请求 | shrink：xA | expand：(xA)B | 乘 s | 输出 y = xW + s·(xA)B |
|---|---|---|---|---|
| R0 | $$(1+0,\ 2+1) = (1, 3)$$ | $$1 \times (1,0,1,0) + 3 \times (0,1,0,-1) = (1, 3, 1, -3)$$ | (0.5, 1.5, 0.5, −1.5) | (2.5, 3.5, 0.5, 0.5) |
| R1 | $$0 + 0 + 1 + 2 = 3$$ | $$3 \times (0,1,0,1) = (0, 3, 0, 3)$$ | (0, 6, 0, 6) | (2, 7, 1, 8) |
| R2 | 不算 | 不算 | 不算 | (3, 0, 1, 3) |

表：三个请求的 shrink、expand 与最终输出

**说明**：

- R0 的 shrink 结果有两个数（rank 2），R1 只有一个（rank 1）：中间结果的宽度随 adapter 的 rank 变；
- 三行共用的只有 $$W$$。R0 用 $$(A_0, B_0, 0.5)$$，R1 用 $$(A_1, B_1, 2)$$，R2 什么都不加；
- 第三章的脚本把这三行跑了一遍，四个版本的结果都和这张表逐位相等。

### 3. 为什么不能一次矩阵乘

基座那一半能一次做完：把三行叠成 $$3 \times 4$$ 的矩阵 $$X$$，$$XW$$ 一次矩阵乘就得到三行输出，因为三行乘的是同一个 $$W$$。LoRA 那一半不行：第 0 行要乘 $$A_0$$、第 1 行要乘 $$A_1$$，「$$X$$ 乘一个矩阵」写不出来。可选的做法有这几种：

1. **按请求循环**：每个挂了 adapter 的请求单独做两次小矩阵乘。一批 64 个请求就是 128 次，decode 时每次只有一行；
2. **全算再挑**：把所有 adapter 的 A 拼成 $$d_{in} \times (n \cdot r)$$，每行都乘全部 $$n$$ 个 adapter，再按编号挑出自己那份。计算量和读权重的量都是只算自己那份的 $$n$$ 倍；
3. **按 adapter 分组**：同一个 adapter 的行收拢成一组，每组做一次矩阵乘。次数从请求数降到 adapter 数；
4. **每行取自己的权重**：按编号为每一行取出它的 A、B，做一次批量矩阵乘（每行一个小矩阵乘，一次启动做完）。

第三章把 1、3、4 和它们之间的「按连续段」各写一遍；第四章看真实 kernel 怎样把 3 或 4 做进**一次 kernel 启动**。

### 4. rank 不同的 adapter：补 0 到最大 rank

R0 的 adapter rank 是 2，R1 的是 1。kernel 要按统一的形状读权重，所以引擎为每个槽位按允许的最大 rank（vLLM 的 `max_lora_rank`）留空间，rank 小的 adapter 只填前 $$r$$ 列，其余是 0：

$$A_1' = \begin{pmatrix} 1&0\\ 0&0\\ 1&0\\ 1&0 \end{pmatrix},\quad B_1' = \begin{pmatrix} 0&1&0&1\\ 0&0&0&0 \end{pmatrix}$$

$$xA_1' = (3, 0)$$，$$(xA_1')B_1' = 3 \times (0,1,0,1) + 0 \times (0,0,0,0) = (0, 3, 0, 3)$$，和 rank 1 时一样。**补出来的 0 不改变结果，只多算了几次乘 0**：每个 adapter 都按 `max_lora_rank` 算，rank 8 的 adapter 放在 `max_lora_rank = 64` 的槽位里，shrink 和 expand 的计算量都是它本身的 8 倍。

缩放系数也可以提前处理：$$s \cdot (xA)B = (xA)(sB)$$，把 $$s$$ 在加载时乘进 $$B$$，kernel 就不用知道每个 adapter 的 $$s$$。vLLM 正是这样做的：`vllm/lora/lora_weights.py` 的 `LoRALayerWeights.optimize` 执行 `self.lora_b *= self.scaling` 后把 `scaling` 置为 1，层调用 kernel 时传的缩放系数固定是 `1.0`。

### 5. 和低比特线性层的关系

基座 $$xW$$ 和 LoRA 增量是两次独立的计算，最后相加：

- **基座可以是任何实现**。[《低比特线性层》](/low-bit-linear-layer-operators.html#2-量化方法类怎样用-kernel)里选中的 Marlin、Machete、scaled_mm 照常执行，权重的低比特布局 LoRA 一侧不读也不改；
- **LoRA 一侧要原始激活**。基座 kernel 可能吃已量化的激活（FP8 [W8A8](# "tip: 权重和激活都量化成 8 bit 的方案，见《低比特线性层》。") 时，前一个算子直接输出 FP8），LoRA 的 A、B 是 bf16 / fp16，要原始的 bf16 激活。vLLM 在 `BaseLinearLayerWithLoRA` 上设 `requires_unquantized_input = True`，`get_input_quant_key` 查到这个标记就返回 `None`，前一个算子不会把激活提前量化好再交过来（`vllm/model_executor/layers/fusion/quant_activation.py` 的 `get_input_quant_key`）；
- **LoRA 的增量不经过量化**：增量是 bf16 / fp16 算出来再加到基座输出上的。所以量化基座 + LoRA 的结果和「未量化基座 + 同一个 adapter」不完全一样，差的是基座本身的量化误差；adapter 若是在未量化的基座上训练的，这个失配见[《LoRA 专题（03）》的「量化底座与 adapter 的失配」](/lora-in-production-adapters-merging-multi-lora-and-serving.html#五量化底座与-adapter-的失配)。

### 6. 小结

1. 公式是 $$y = xW + s \cdot (xA)B$$，基座整批共用，A、B、s 每个请求不同；
2. 计算量不到基座的 1%，难处在于每行乘的矩阵不同，基座那次矩阵乘帮不上；
3. rank 不同的 adapter 补 0 到 `max_lora_rank`，缩放系数提前乘进 B；
4. LoRA 一侧只读原始激活和槽位里的 A、B，基座用什么低比特 kernel 与它无关。

## 三、自己写：四个 PyTorch 版本与一个 Triton kernel

这一章先在 CPU 上用 PyTorch 把第二章写成代码：把各 adapter 的权重按槽位堆好，写四个版本，数各自做了几次矩阵乘，和 float64 的参考对数（第 1 到 6 节）。然后把其中「按 adapter 分组」那个版本改写成两个 Triton kernel，在 GPU 上一次启动算完所有组，再和同一个 float64 参考对拍（第 7 节）。

### 1. 槽位：把 adapter 堆成大张量

kernel 要「按编号取权重」，最直接的办法是把所有 adapter 的 A、B 堆进一个大张量，第 0 维是槽位号。下面的布局和 vLLM 的一致（第四章第 3 节）：A 存成转置 `[max_loras, max_rank, in]`，B 存成 $$s \cdot B$$ 的转置 `[max_loras, out, max_rank]`。

```python title="LoRA 最小实现：把各 adapter 按槽位堆成大张量"
import torch


def stack_adapters(adapters, max_loras, max_rank, in_dim, out_dim, dtype=torch.float32):
    """adapters[slot] = (A, B, s)，A: [in, r]，B: [r, out]，s = alpha / r。"""
    A_stk = torch.zeros(max_loras, max_rank, in_dim, dtype=dtype)
    B_stk = torch.zeros(max_loras, out_dim, max_rank, dtype=dtype)
    for slot, (A, B, s) in enumerate(adapters):
        r = A.shape[1]
        # !ref stk-a
        A_stk[slot, :r, :] = A.T
        # !ref stk-b
        B_stk[slot, :, :r] = (B * s).T
    return A_stk, B_stk
```

**说明**：

- [A 的一片](#stk-a)是 `[max_rank, in]`，rank 为 r 的 adapter 只填前 r 行；[B 的一片](#stk-b)是 `[out, max_rank]`，只填前 r 列，并且已经乘过 s；
- 存转置是为了让 kernel 沿 `in`（shrink）或 `max_rank`（expand）这一维连续读：shrink 算 $$xA$$ 时对 `in` 求和，A 的转置每一行就是一段连续的 `in` 维；
- 手算例子里 `max_rank = 2`，槽位 1 存的是第二章第 4 节的 $$A_1'$$ 与 $$s_1 B_1'$$（转置后），脚本的输出是 `[[1, 0, 1, 1], [0, 0, 0, 0]]` 和 `[[0, 0], [2, 0], [0, 0], [2, 0]]`。

每个 token 有一个槽位号，-1 表示不挂。下面四个版本的输入都是：激活 `x: [T, in]`、基座输出 `base_out: [T, out]`、两个堆好的张量，以及每个 token 或每个请求的槽位号。为了数矩阵乘的次数，四个版本里的 `mm` 和 `bmm` 是带计数的 `a @ b` 和 `torch.bmm`：

```python title="LoRA 最小实现：带计数的矩阵乘"
COUNT = {"mm": 0, "bmm": 0}


def mm(a, b):
    COUNT["mm"] += 1
    return a @ b


def bmm(a, b):
    COUNT["bmm"] += 1
    return torch.bmm(a, b)


def reset_count():
    COUNT["mm"] = 0
    COUNT["bmm"] = 0
```

### 2. 按请求循环，以及按连续段

```python title="LoRA 最小实现：按请求循环"
def lora_naive(x, base_out, A_stk, B_stk, seq_lens, req_lora):
    """seq_lens[i] 是第 i 个请求本步的 token 数，req_lora[i] 是它的槽位（-1 = 不挂）。"""
    y = base_out.clone()
    start = 0
    for n, slot in zip(seq_lens, req_lora):
        if slot >= 0:
            rows = slice(start, start + n)
            # !ref naive-shrink
            h = mm(x[rows], A_stk[slot].T)
            # !ref naive-expand
            y[rows] += mm(h, B_stk[slot].T)
        start += n
    return y
```

每个挂了 adapter 的请求做一次 [shrink](#naive-shrink)（`[n, in] → [n, r]`）和一次 [expand](#naive-expand)（`[n, r] → [n, out]`，加回）。矩阵乘次数是挂了 adapter 的请求数的两倍。prefill 时一个请求有很多 token，`n` 大，每次矩阵乘还算饱满；decode 时每个请求 `n = 1`，每次只乘一行。

把「按请求」换成「按连续段」就是 SGMV 的语义（第四章第 2 节）：相邻两个请求挂同一个 adapter 时合成一段，循环体不变。

```python title="LoRA 最小实现：SGMV 按连续段"
def lora_sgmv(x, base_out, A_stk, B_stk, token_lora):
    y = base_out.clone()
    # !ref sgmv-seg
    seg_lora, seg_len = torch.unique_consecutive(token_lora, return_counts=True)
    start = 0
    for slot, n in zip(seg_lora.tolist(), seg_len.tolist()):
        if slot >= 0:
            rows = slice(start, start + n)
            h = mm(x[rows], A_stk[slot].T)
            y[rows] += mm(h, B_stk[slot].T)
        start += n
    return y
```

**说明**：

- 输入换成了每个 token 的槽位号 `token_lora`，不再需要请求边界：[`torch.unique_consecutive`](#sgmv-seg) 把相邻且相同的槽位号合成一段，返回每段的槽位号和长度。`[0, 0, 0, -1, 0, 2]` 得到 `[0, -1, 0, 2]` 和 `[3, 1, 1, 1]`：第 3 行不挂，把前后两段槽位 0 隔开了；
- 每段仍是连续的行（`slice`），所以 `x[rows]` 不用按行号去取；段数介于不同 adapter 数和挂了 adapter 的请求数之间。

### 3. 按 adapter 分组再批量乘

```python title="LoRA 最小实现：按 adapter 分组，x 不搬动"
def lora_grouped(x, base_out, A_stk, B_stk, token_lora):
    y = base_out.clone()
    # !ref grp-sort
    _, order = torch.sort(token_lora, stable=True)
    # !ref grp-unique
    ids, counts = torch.unique(token_lora, sorted=True, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    for slot, st, n in zip(ids.tolist(), starts.tolist(), counts.tolist()):
        if slot < 0:
            continue
        # !ref grp-rows
        rows = order[st : st + n]
        h = mm(x[rows], A_stk[slot].T)
        # !ref grp-add
        y.index_add_(0, rows, mm(h, B_stk[slot].T))
    return y
```

**说明**：

- [稳定排序](#grp-sort)得到的不是排好的值，而是**行号**：`order` 把同一个槽位的行号排在一起，同一槽位内保持在批里的先后；
- [`torch.unique`](#grp-unique) 给出有哪些槽位、每个槽位几行，累加得到每组在 `order` 里从哪开始；
- 每组用[行号](#grp-rows)从 `x` 里取出自己的行，做两次矩阵乘，再按同样的行号[加回](#grp-add) `y`。**`x` 和 `y` 本身没有被重排**，排的只是一张行号表；
- 矩阵乘次数是这批里不同 adapter 个数的两倍，和请求数无关。vLLM 在 CUDA 上的 [Triton](# "tip: 一种 GPU kernel 的 Python DSL：按块写计算，由编译器生成 GPU 代码。") kernel 就是这个语义，只是把「每组一次矩阵乘」放进了同一次 kernel 启动（第四章第 4 节）。

### 4. gather 成批量矩阵乘

```python title="LoRA 最小实现：每行取自己的 A、B，做批量矩阵乘"
def lora_gather(x, base_out, A_stk, B_stk, token_lora, buf_dtype=None):
    # !ref g-clamp
    safe = token_lora.clamp(min=0)
    # !ref g-gather
    A_sel = A_stk[safe]  # [T, r, in]
    B_sel = B_stk[safe]  # [T, out, r]
    xb = x if buf_dtype is None else x.to(buf_dtype)
    # !ref g-shrink
    h = bmm(A_sel.to(xb.dtype), xb.unsqueeze(-1))  # [T, r, 1]
    # !ref g-expand
    d = bmm(B_sel.to(h.dtype), h).squeeze(-1)  # [T, out]
    # !ref g-mask
    d = d.masked_fill((token_lora < 0).unsqueeze(-1), 0)
    return base_out + d.to(base_out.dtype)
```

**说明**：

- 不挂 adapter 的行编号是 -1，不能直接当下标，先[截成 0](#g-clamp) 去取，最后[清零](#g-mask)；
- [按编号取片](#g-gather)：`A_stk[safe]` 为每一行复制出它自己的 `[r, in]`，`T` 行就是 `T` 份；
- 之后是两次批量矩阵乘：[shrink](#g-shrink) 是 `T` 个 `[r, in] × [in, 1]`，[expand](#g-expand) 是 `T` 个 `[out, r] × [r, 1]`。不论有几个 adapter、几个请求，都是两次调用；
- `buf_dtype` 让 shrink 的结果用比输入高的精度存（第 6 节用 float32），对应 vLLM 把中间结果放在 float32 缓冲区里（第四章第 5 节）；
- 这是 BGMV 的语义（第四章第 2 节）。PyTorch 版真的把权重复制了 `T` 份；真实的 BGMV kernel 不复制，每行按编号直接去槽位里读。

### 5. 四个版本对数

调用代码：先整批做一次基座矩阵乘，再把同一个基座输出交给四个版本，每个版本之前把计数清零；参考实现直接用未补 0、未并入 s 的原始 A、B，在 float64 下逐行算：

```python title="LoRA 最小实现：四个版本与 float64 参考对数"
def reference(x, W, adapters, token_lora):
    x64, W64 = x.double(), W.double()
    y = x64 @ W64
    for t, slot in enumerate(token_lora.tolist()):
        if slot >= 0:
            A, B, s = adapters[slot]
            y[t] += s * ((x64[t] @ A.double()) @ B.double())
    return y


def run_all(x, W, A_stk, B_stk, seq_lens, req_lora):
    token_lora = torch.tensor(
        [s for n, s in zip(seq_lens, req_lora) for _ in range(n)], dtype=torch.long
    )
    reset_count()
    base_out = mm(x, W)  # 基座：整批一次
    out = {}
    for name, fn, args in [
        ("按请求循环", lora_naive, (seq_lens, req_lora)),
        ("SGMV 按段", lora_sgmv, (token_lora,)),
        ("按 adapter 分组", lora_grouped, (token_lora,)),
        ("gather", lora_gather, (token_lora,)),
    ]:
        reset_count()
        y = fn(x, base_out, A_stk, B_stk, *args)
        out[name] = (y, COUNT["mm"], COUNT["bmm"])
    return token_lora, base_out, out


# 手算例子（第二章第 2 节）：max_loras = 2、max_rank = 2，三个请求各一个 token
W = torch.tensor([[1.0, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 1]])
A0 = torch.tensor([[1.0, 0], [0, 1], [1, 0], [0, 1]])
B0 = torch.tensor([[1.0, 0, 1, 0], [0, 1, 0, -1]])
A1 = torch.tensor([[1.0], [0], [1], [1]])
B1 = torch.tensor([[0.0, 1, 0, 1]])
x = torch.tensor([[1.0, 2, 0, 1], [0, 1, 1, 2], [2, 0, 1, 1]])
adapters = [(A0, B0, 0.5), (A1, B1, 2.0)]

A_stk, B_stk = stack_adapters(adapters, 2, 2, 4, 4)
token_lora, base_out, out = run_all(x, W, A_stk, B_stk, [1, 1, 1], [0, 1, -1])
ref = reference(x, W, adapters, token_lora)
print("参考 y    :", ref.tolist())
print("基座矩阵乘 1 次；各版本 LoRA 部分：")
for name, (y, n_mm, n_bmm) in out.items():
    same = torch.equal(y.double(), ref)
    print(f"  {name:<12} mm {n_mm} 次  bmm {n_bmm} 次  与参考逐位相等: {same}")
```

```text title="lora_min.py 的输出（PyTorch 2.2.2 CPU 上的输出；节选：手算例子一段）"
参考 y    : [[2.5, 3.5, 0.5, 0.5], [2.0, 7.0, 1.0, 8.0], [3.0, 0.0, 1.0, 3.0]]
基座矩阵乘 1 次；各版本 LoRA 部分：
  按请求循环        mm 4 次  bmm 0 次  与参考逐位相等: True
  SGMV 按段      mm 4 次  bmm 0 次  与参考逐位相等: True
  按 adapter 分组 mm 4 次  bmm 0 次  与参考逐位相等: True
  gather       mm 0 次  bmm 2 次  与参考逐位相等: True
```

参考 y 就是第二章第 2 节表里的最后一列。这个例子每个 adapter 只有一个请求，三种循环写法都是 4 次矩阵乘，看不出差别。换一个大一点的批：输入 64 维、输出 96 维，4 个 adapter 的 rank 分别是 8、4、8、2（`max_rank = 8`），8 个请求本步的 token 数是 `[5, 1, 1, 3, 1, 1, 2, 1]`（第 0、3 个在 prefill，其余在 decode），挂的槽位是 `[0, 2, -1, 0, 0, 1, 3, 2]`：

```python title="LoRA 最小实现：大一点的批（节选 lora_min.py 的 bigger_batch）"
torch.manual_seed(0)
IN, OUT, MAX_LORAS, MAX_RANK = 64, 96, 4, 8
W = torch.randn(IN, OUT) * 0.1
adapters = []
for r in [8, 4, 8, 2]:
    A = torch.randn(IN, r) * 0.1
    B = torch.randn(r, OUT) * 0.1
    adapters.append((A, B, 16.0 / r))  # alpha = 16
A_stk, B_stk = stack_adapters(adapters, MAX_LORAS, MAX_RANK, IN, OUT)

seq_lens = [5, 1, 1, 3, 1, 1, 2, 1]
req_lora = [0, 2, -1, 0, 0, 1, 3, 2]
x = torch.randn(sum(seq_lens), IN)
token_lora, base_out, out = run_all(x, W, A_stk, B_stk, seq_lens, req_lora)
ref = reference(x, W, adapters, token_lora)
for name, (y, n_mm, n_bmm) in out.items():
    err = (y.double() - ref).abs().max().item()
    print(f"  {name:<12} mm {n_mm:>2} 次  bmm {n_bmm} 次  与 float64 参考的最大绝对误差 {err:.2e}")
```

输出里另有几行是同一函数打印的统计：每个 token 的槽位号、段数与 adapter 数、各版本和按请求循环逐位比较的结果、gather 版复制出的元素数。

```text title="lora_min.py 的输出（PyTorch 2.2.2 CPU 上的输出；节选：大一点的批）"
=== 大一点的批：in 64、out 96，4 个 adapter（rank 8、4、8、2，max rank 8），8 个请求 ===
每个 token 的槽位: [0, 0, 0, 0, 0, 2, -1, 0, 0, 0, 0, 1, 3, 3, 2]
token 数 15，挂 LoRA 的请求 7 个，挂 LoRA 的连续段 6 段，不同 adapter 4 个
  按请求循环        mm 14 次  bmm 0 次  与 float64 参考的最大绝对误差 8.40e-07
  SGMV 按段      mm 12 次  bmm 0 次  与 float64 参考的最大绝对误差 8.40e-07
  按 adapter 分组 mm  8 次  bmm 0 次  与 float64 参考的最大绝对误差 8.40e-07
  gather       mm  0 次  bmm 2 次  与 float64 参考的最大绝对误差 8.40e-07
  SGMV 按段 与按请求循环逐位相等: False，最大差 2.38e-07
  按 adapter 分组 与按请求循环逐位相等: False，最大差 2.38e-07
  gather 与按请求循环逐位相等: False，最大差 4.77e-07
gather 版为每行复制出的 A、B 元素数 19200，这批实际用到的 adapter 权重元素数 5120
```

**说明**：

- **矩阵乘次数**：按请求循环 14 次（7 个挂了 adapter 的请求 × 2）；SGMV 按段 12 次（第 3、4 个请求都挂槽位 0、在批里相邻，合成一段，6 段 × 2）；按 adapter 分组 8 次（4 个 adapter × 2）；gather 2 次批量矩阵乘。基座都是另外的 1 次；
- **结果**：四个版本和 float64 参考的最大误差相同，都是 float32 自身的舍入；彼此之间不逐位相等，差在 $$10^{-7}$$ 量级。原因是同一行的点积在不同版本里落进形状不同的矩阵乘，求和的分块和先后不同。所以 LoRA kernel 的测试只能在容忍度内比对（第七章）；
- **gather 的代价**：PyTorch 版为 15 行各复制一份 `[8, 64]` 的 A 和 `[96, 8]` 的 B，共 19,200 个元素；这批真正用到的 4 个 adapter 只有 5,120 个。真实的 BGMV kernel 不复制，但「每行各读一遍自己的权重」这件事还在：同一个 adapter 的行越多，重复读得越多。

### 6. bf16 下的对数

vLLM 的输入和 adapter 权重通常是 bf16，shrink 的结果放在 float32 缓冲区里。用 bf16 重跑 gather 版（中间结果 float32），和全程 bf16 的按请求循环比，这正是 vLLM 层测试的比法（第七章第 2 节）：

```python title="LoRA 最小实现：bf16 下 gather 版对按请求循环"
xb, Wb = x.bfloat16(), W.bfloat16()
Ab, Bb = A_stk.bfloat16(), B_stk.bfloat16()
base = xb @ Wb
y_kernel = lora_gather(xb, base, Ab, Bb, token_lora, buf_dtype=torch.float32)
y_expect = lora_naive(xb, base, Ab, Bb, seq_lens, req_lora)
for rtol, atol in [(3e-2, 2e-2), (1e-3, 1e-3)]:
    print(torch.allclose(y_kernel.float(), y_expect.float(), rtol=rtol, atol=atol))
```

```text title="lora_min.py 的输出（PyTorch 2.2.2 CPU 上的输出；节选：bf16 一段）"
=== bf16：gather 版（shrink 结果用 float32）对按请求循环（全程 bf16） ===
  逐位相等: False，最大绝对差 1.562e-02
  rtol=0.03、atol=0.02 下通过: True
  rtol=0.001、atol=0.001 下通过: False
```

两边只差中间结果的精度和舍入的时机，最大差就到了 0.0156：bf16 只有 8 位有效尾数，输出在 1 附近时一格是 $$2^{-7} \approx 0.0078$$，差两格。`rtol = 3e-2`、`atol = 2e-2` 是 vLLM `tests/lora/test_layers.py` 里 bf16 的容忍度，能通过；收紧到 1e-3 就不行。

### 7. 用 Triton 写 GPU 版：按组取行的 shrink 与 expand

上面四个版本搬到 GPU 上各有毛病：三个循环版每组（或每段、每个请求）启动两次矩阵乘，decode 时一批几十个 adapter 就是上百次 kernel 启动；gather 版只启动两次，但先把权重按行复制了 `T` 份。GPU 版要做到三件事：

1. shrink、expand 各**一次启动**算完这批所有组；
2. **`x` 不搬动**：同一组的行散在 `x` 各处，kernel 按行号去取；
3. **权重不复制**：每组直接去自己槽位的那一片读 A、B。

难点只有一个：每组的行数每步都变，而 kernel 启动前 grid 的大小就要定下来。做法是第 3 节 `lora_grouped` 那张排序索引表原样交给 kernel：

| 张量 | 含义 | 6 个 token、槽位号 `[0, 0, 0, -1, 1, 0]` 时的值 |
|---|---|---|
| `order` | 按槽位稳定排序后的行号 | `[3, 0, 1, 2, 5, 4]` |
| `ids` | 每组的槽位号，-1（不挂）也算一组 | `[-1, 0, 1]` |
| `counts` | 每组几行 | `[1, 4, 1]` |
| `starts` | 每组在 `order` 里从第几个开始 | `[0, 1, 5]` |

表：Triton kernel 吃的排序索引表

grid 按「M 块 × 第二维 × 组」开三维，每个 program（Triton 里的一个线程块）只算一组里的一块行：

- **第三维是组号 `g`**：program 先读 `ids[g]` 得到槽位号，是 -1 就直接返回；
- **第一维是组内第几个 M 块**：一组最多可能有 `T` 行，所以按 `cdiv(T, BLOCK_M)` 开满；组里行数不够的 program 一读 `counts[g]` 就返回。这样 grid 的大小不依赖每组的行数，启动前不用把 `counts` 读回主机；
- **第二维**：expand 是输出列的第几块（`out` 有几千列，要分块）；shrink 的输出只有 `r` 列，一块就装下，第二维拿来做 split-K：沿求和维 `in` 把矩阵乘切成几份，各由一个 program 算部分和，再加起来（下面说明为什么要）。

```python title="triton_lora_shrink_expand.py：两个 kernel 与启动代码"
import torch
import triton
import triton.language as tl


@triton.jit
def lora_shrink_kernel(x_ptr, a_ptr, h_ptr, order_ptr, ids_ptr, starts_ptr, counts_ptr,
                       IN, R, stride_xm, stride_a0, stride_a1, stride_hm,
                       BLOCK_M: tl.constexpr, BLOCK_R: tl.constexpr,
                       BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr):
    pid_m = tl.program_id(0)                     # 组内第几个 M 块
    pid_k = tl.program_id(1)                     # 第几份 split-K
    g = tl.program_id(2)                         # 第几组
    # !ref t-slot
    slot = tl.load(ids_ptr + g)
    if slot < 0:                                 # 「不挂」这一组：什么都不做
        return
    n = tl.load(counts_ptr + g)
    # !ref t-early
    if pid_m * BLOCK_M >= n:                     # 这一组没有这么多行
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    # !ref t-mmask
    m_mask = offs_m < n                          # 组的最后一块可能不满
    # !ref t-rows
    rows = tl.load(order_ptr + tl.load(starts_ptr + g) + offs_m, mask=m_mask, other=0)
    offs_r = tl.arange(0, BLOCK_R)
    r_mask = offs_r < R
    # !ref t-acc
    acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    # !ref t-kloop
    for k in range(0, tl.cdiv(IN, BLOCK_K * SPLIT_K)):
        offs_k = (k * SPLIT_K + pid_k) * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = offs_k < IN
        # !ref t-x
        xt = tl.load(x_ptr + rows[:, None] * stride_xm + offs_k[None, :],
                     mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # !ref t-a
        at = tl.load(a_ptr + slot * stride_a0 + offs_r[None, :] * stride_a1 + offs_k[:, None],
                     mask=k_mask[:, None] & r_mask[None, :], other=0.0)
        acc += tl.dot(xt, at, input_precision="ieee")
    # !ref t-atomic
    tl.atomic_add(h_ptr + rows[:, None] * stride_hm + offs_r[None, :], acc,
                  mask=m_mask[:, None] & r_mask[None, :])


@triton.jit
def lora_expand_kernel(h_ptr, b_ptr, y_ptr, order_ptr, ids_ptr, starts_ptr, counts_ptr,
                       OUT, R, stride_hm, stride_b0, stride_b1, stride_ym,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_R: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)                     # 输出列的第几块
    g = tl.program_id(2)
    slot = tl.load(ids_ptr + g)
    if slot < 0:
        return
    n = tl.load(counts_ptr + g)
    if pid_m * BLOCK_M >= n:
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < n
    rows = tl.load(order_ptr + tl.load(starts_ptr + g) + offs_m, mask=m_mask, other=0)
    offs_r = tl.arange(0, BLOCK_R)
    r_mask = offs_r < R
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < OUT
    ht = tl.load(h_ptr + rows[:, None] * stride_hm + offs_r[None, :],
                 mask=m_mask[:, None] & r_mask[None, :], other=0.0)
    # !ref t-b
    bt = tl.load(b_ptr + slot * stride_b0 + offs_n[None, :] * stride_b1 + offs_r[:, None],
                 mask=r_mask[:, None] & n_mask[None, :], other=0.0)
    # !ref t-cast
    acc = tl.dot(ht.to(bt.dtype), bt, input_precision="ieee")
    y_ptrs = y_ptr + rows[:, None] * stride_ym + offs_n[None, :]
    mask = m_mask[:, None] & n_mask[None, :]
    # !ref t-y
    y_old = tl.load(y_ptrs, mask=mask, other=0.0)
    tl.store(y_ptrs, (y_old.to(tl.float32) + acc).to(y_ptr.dtype.element_ty), mask=mask)


def lora_triton(x, base_out, A_stk, B_stk, token_lora,
                BLOCK_M=16, BLOCK_N=32, BLOCK_K=16, SPLIT_K=2):
    """x: [T, in]；A_stk: [max_loras, max_rank, in]；B_stk: [max_loras, out, max_rank]（已乘 s）。"""
    assert x.is_contiguous() and A_stk.is_contiguous() and B_stk.is_contiguous()
    T, IN = x.shape
    R, OUT = A_stk.shape[1], B_stk.shape[1]
    # !ref t-table
    _, order = torch.sort(token_lora, stable=True)  # 与 lora_grouped 同一张表
    ids, counts = torch.unique(token_lora, sorted=True, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    # !ref t-h
    h = torch.zeros(T, R, dtype=torch.float32, device=x.device)  # split-K 要原子加，先清零
    y = base_out.clone()
    # !ref t-br
    BLOCK_R = max(16, triton.next_power_of_2(R))            # tl.dot 的 K 维至少 16
    G = ids.numel()
    grid = (triton.cdiv(T, BLOCK_M), SPLIT_K, G)
    lora_shrink_kernel[grid](x, A_stk, h, order, ids, starts, counts,
                             IN, R, x.stride(0), A_stk.stride(0), A_stk.stride(1), h.stride(0),
                             BLOCK_M=BLOCK_M, BLOCK_R=BLOCK_R, BLOCK_K=BLOCK_K, SPLIT_K=SPLIT_K)
    grid = (triton.cdiv(T, BLOCK_M), triton.cdiv(OUT, BLOCK_N), G)
    lora_expand_kernel[grid](h, B_stk, y, order, ids, starts, counts,
                             OUT, R, h.stride(0), B_stk.stride(0), B_stk.stride(1), y.stride(0),
                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_R=BLOCK_R)
    return y
```

**说明**（每一步对应 `lora_grouped` 的哪一行）：

- **找组**：[读组号对应的槽位号](#t-slot)，-1 就返回，对应 `lora_grouped` 里的 `if slot < 0: continue`；[组的行数不够到本块](#t-early)也返回。上面 6 个 token 的例子里 `T = 6`、`BLOCK_M = 16`，shrink 的 grid 是 `(1, 2, 3)`，6 个 program 里第 0 组（-1）的两个直接返回，另外 4 个干活；
- **取行号**：[从 `order` 里取出本块的原始行号](#t-rows) `rows`，对应 `rows = order[st : st + n]`。例子里槽位 0 那组取到 `[0, 1, 2, 5]`，后 12 个位置被 [`m_mask`](#t-mmask) 屏蔽，读出的是 `other=0`；
- **指针**：`x` 第 `rows[i]` 行第 `k` 列的地址是 `x_ptr + rows[i] * stride_xm + k`，[按行号取一块 `x`](#t-x)，`x` 本身没有被重排；[A 的一块](#t-a)从 `a_ptr + slot * stride_a0` 开始，也就是 `A_stk[slot]` 那一片 `[R, IN]`，按 `[BLOCK_K, BLOCK_R]` 的形状读进来，正好是 `A_stk[slot].T` 的一块，权重没有复制；
- **掩码**：四种。`m_mask` 管组的最后一块不满，`k_mask` 管 `IN` 不是 `BLOCK_K` 的整数倍，`r_mask` 管 `BLOCK_R` 比真实的 `max_rank` 宽，expand 的 `n_mask` 管 `OUT` 不是 `BLOCK_N` 的整数倍。读的时候被屏蔽的位置填 0，乘进 `tl.dot` 贡献为 0；写的时候被屏蔽的位置不写；
- **shrink 的循环**：[每份 split-K](#t-kloop) 隔 `SPLIT_K` 块取一块 `IN`，`pid_k = 0` 算第 0、2、4……块，`pid_k = 1` 算第 1、3、5……块，各自在 [float32 的 `acc`](#t-acc) 里累加，最后[用原子加](#t-atomic)把部分和加进 `h`。所有份加完，`h` 的第 `rows[i]` 行就是 `x[rows[i]] @ A_stk[slot].T`，对应 `h = mm(x[rows], A_stk[slot].T)`；
- **expand**：读 `h` 的同样几行和 [B 的一块](#t-b)（`B_stk[slot]` 是 `[OUT, R]`，按 `[BLOCK_R, BLOCK_N]` 读，就是 `B_stk[slot].T` 的一块），[读出 `y` 的原值、加上、写回](#t-y)，对应 `y.index_add_(0, rows, mm(h, B_stk[slot].T))`。这里不用原子加：每一行只属于一组，同一组里行号不重复，不同的 N 块写不同的列，没有两个 program 写同一个位置；
- **精度**：`acc` 是 float32；`h` 也是 float32。`tl.dot` 要求两个操作数 dtype 相同（`python/triton/language/semantic.py` 第 1441 行的断言），所以 expand [先把 `h` 的块转成 B 的 dtype](#t-cast)，相加在 float32 里做，写回时再转成 `y` 的 dtype。对拍用 float32 输入，`input_precision="ieee"` 让 `tl.dot` 按 IEEE float32 乘，不降成 [TF32](# "tip: TensorFloat-32：Tensor Core 上把 float32 的尾数截到 10 位来乘，快但精度降到约千分之一。")，误差才能和 float64 参考压到 1e-4 以内；
- **`BLOCK_R` 至少 16**：[`max_rank`](#t-br) 是 2、4、8 时也补到 16。`tl.dot` 的求和维在 NVIDIA 上有下限：16 bit 输入至少 16，float32 至少 8（`third_party/nvidia/backend/compiler.py` 的 `min_dot_size`）；expand 的求和维就是 rank。多出来的列由 `r_mask` 读成 0；
- **启动代码**：[排序索引表](#t-table)和第 3 节一模一样；[`h` 先清零](#t-h)，因为 shrink 是往里原子加的。

**为什么 shrink 要 split-K**：shrink 的输出是 `[T, r]`，`r` 只有 8 到 64，N 方向一块就装下；decode 时 `T` 是这批的请求数，几十。不切 K 的话，shrink 的 program 数是 `cdiv(T, BLOCK_M)` × 组数：`T = 32`、4 个 adapter 各 8 行、`BLOCK_M = 16` 时 grid 是 2 × 4 = 8 个 program，真正干活的只有 4 个，每个还要沿 `IN = 4096` 顺序走 256 块（`BLOCK_K = 16`），GPU 上大部分 [SM](# "tip: Streaming Multiprocessor，GPU 上执行线程块的单元，一张卡有几十到上百个。") 闲着。沿 `IN` 切成 `SPLIT_K` 份，program 数乘 `SPLIT_K`，每个只走 `1/SPLIT_K` 的长度。代价有两个：

1. 各份的部分和要加起来，这里用原子加进一块先清零的 float32 缓冲区；原子加的先后不固定，同样的输入两次结果可能差最后一位（第四章第 5 节）；
2. expand 要用完整的 `h`，而一个 kernel 里等不到「所有 program 都加完」，所以 shrink 和 expand 是两次启动，kernel 的边界就是全局同步。

expand 不需要 split-K：它的求和维就是 `r`，一个 program 一次 `tl.dot` 算完；`OUT` 有几千列，N 方向的块已经足够多。

分块、`tl.dot`、掩码这些 Triton 的基本写法见[《Triton——块级编程与编译器的边界》的「四个原语」](/triton-block-level-programming.html#2-四个原语program_idarangeloadstoremask)和[「`tl.dot` 与 L2 swizzle」](/triton-block-level-programming.html#3-matmultldot-与-l2-swizzle)；split-K 的一般讨论见[《GEMM——从 naive 到分块》的「split-K、stream-K 与 GEMV」](/gemm-from-naive-to-tiled.html#十split-kstream-k-与-gemv)。

对拍代码：随机生成 adapter，调第 1 节的 `stack_adapters` 和第 5 节 float64 的 `reference`，覆盖三种边界：

```python title="triton_lora_shrink_expand.py：和 float64 参考对拍"
from lora_min import reference, stack_adapters

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def check(name, IN, OUT, ranks, max_rank, token_lora_list, seed):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(IN, OUT, generator=g) * 0.1
    adapters = []
    for r in ranks:
        A = torch.randn(IN, r, generator=g) * 0.1
        B = torch.randn(r, OUT, generator=g) * 0.1
        adapters.append((A, B, 16.0 / r))                  # alpha = 16
    A_stk, B_stk = stack_adapters(adapters, len(ranks), max_rank, IN, OUT)
    token_lora = torch.tensor(token_lora_list, dtype=torch.long)
    x = torch.randn(len(token_lora_list), IN, generator=g)
    ref = reference(x, W, adapters, token_lora)              # float64，逐行
    base = x @ W
    y = lora_triton(x.to(DEVICE), base.to(DEVICE), A_stk.to(DEVICE), B_stk.to(DEVICE),
                    token_lora.to(DEVICE)).cpu()
    err = (y.double() - ref).abs().max().item()
    ok = torch.allclose(y.double(), ref, rtol=1e-4, atol=1e-4)
    print(f"{name}: T={len(token_lora_list)}，in {IN}、out {OUT}，rank {ranks}（max {max_rank}）")
    print(f"  最大绝对误差 {err:.2e}，allclose(rtol=1e-4, atol=1e-4): {ok}")


if __name__ == "__main__":
    print(f"device = {DEVICE}")
    # 第 5 节「大一点的批」：15 个 token、4 个 adapter、一行不挂；15 不整除 BLOCK_M
    check("第三章的批", 64, 96, [8, 4, 8, 2], 8,
          [0, 0, 0, 0, 0, 2, -1, 0, 0, 0, 0, 1, 3, 3, 2], seed=0)
    # 槽位 0 有 21 行（第二个 M 块只有 5 行）；in、out 不整除块长；槽位 2 没出现
    mix = [0] * 12 + [-1, 1, 0, 0, -1, 1, 0, 0, 0, 0, 0, 0, 0, -1, 1, 1]
    check("混入不挂的行", 40, 50, [4, 16, 8], 16, mix, seed=1)
    # 整批都不挂：每个 program 读到 -1 就返回，y 应等于基座输出
    check("整批不挂", 24, 32, [4], 4, [-1] * 5, seed=2)
```

**说明**：

- 三个用例分别覆盖：多个 adapter 且 rank 不同（8、4、8、2，补到 8，`BLOCK_R` 再补到 16）；混入不挂的行、一组跨两个 M 块且最后一块不满、`IN = 40` 和 `OUT = 50` 都不是块长的整数倍、有一个槽位这批没用到；整批不挂；
- 没有 GPU 时用 `TRITON_INTERPRET=1 python triton_lora_shrink_expand.py`：Triton 的解释器在 CPU 上按 grid 逐个 program 用 NumPy 执行 kernel，`DEVICE` 落到 `"cpu"`，张量都放 CPU。解释器慢，所以三个用例的尺寸都很小。

```text title="triton_lora_shrink_expand.py 在 TRITON_INTERPRET=1 下的输出（PyTorch 2.14.0 CPU、Triton 3.9.0）"
device = cpu
第三章的批: T=15，in 64、out 96，rank [8, 4, 8, 2]（max 8）
  最大绝对误差 8.41e-07，allclose(rtol=1e-4, atol=1e-4): True
混入不挂的行: T=28，in 40、out 50，rank [4, 16, 8]（max 16）
  最大绝对误差 5.29e-07，allclose(rtol=1e-4, atol=1e-4): True
整批不挂: T=5，in 24、out 32，rank [4]（max 4）
  最大绝对误差 2.35e-07，allclose(rtol=1e-4, atol=1e-4): True
```

**和 vLLM 的 kernel 差在哪**（第四章第 4、5 节）：

- grid 第三维：这里是本步实际的组数 `G`，要等 `torch.unique` 的结果回到主机才知道，每步一次 GPU 与 CPU 同步，也进不了 CUDA Graph；vLLM 默认固定开 `max_loras + 1`，多出来的组读到 -1 返回；
- 取行号：这里对行号表的读用掩码保护；vLLM 用 `tl.arange(0, BLOCK_M) % cta_m_len`，不满一块时重复前面的行号，读不越界，写回时再按掩码只写有效行；
- vLLM 把 split-K 份数和 N 方向的块数一起折进第一维，第二维留给 `qkv_proj` 这类多片的层；分块参数按 M 选默认值，可以读调优文件。

### 8. 小结

1. 四个版本的差别只在「矩阵乘按什么分组」：按请求、按连续段、按 adapter、每行一个。次数依次是挂了 adapter 的请求数 × 2、段数 × 2、adapter 数 × 2、恒为 2 次批量矩阵乘；
2. 数值上它们在容忍度内相等，但不逐位相等，测试要用 `rtol` / `atol`；
3. 按 adapter 分组只需要一张按槽位排好的行号表，`x` 不搬动；gather 不需要排序，但每行都要各自读一遍权重；
4. 这些版本都是 CPU 上的语义参考；
5. Triton 版把「按 adapter 分组」放进一次 kernel 启动：grid 按（M 块，N 块或 split-K 份，组）开，每个 program 查组的槽位号、从排好的行号表取本块的原始行号，按行号读 `x`、从槽位读权重；shrink 沿 `in` 做 split-K、原子加进 float32 的 `h`，expand 读完整的 `h` 加回 `y`，两步之间是一次 kernel 边界。

## 四、现有实现的做法

### 1. 目录与分工

vLLM v0.35.0 的 `vllm/lora/` 下有 44 个 `.py` 文件，和算子有关的按层次分成四块：

| 层次 | 路径 | 内容 |
|---|---|---|
| kernel | `ops/triton_ops/` | CUDA、[ROCm](# "tip: AMD GPU 的软件栈，vLLM 里与 CUDA 共用大部分 Triton kernel。") 上的 Triton kernel：`lora_shrink`、`lora_expand`、MoE 用的 `fused_moe_lora`，以及它们的 FP8 版本；`lora_kernel_metadata.py` 的 `LoRAKernelMeta` 是每步的编号表 |
| ^^ | `ops/torch_ops/` | 原语写的 `sgmv_*`、`bgmv_*`，CPU 用 |
| ^^ | `ops/xpu_ops/` | 包装外部包 `vllm_xpu_kernels` 的 `bgmv_*`，Intel GPU 用 |
| 按平台调 kernel | `punica_wrapper/` | `PunicaWrapperBase` 定接口；`PunicaWrapperGPU`、`PunicaWrapperCPU`、`PunicaWrapperXPU` 各接一套 kernel；`punica_selector.py` 按平台选一个 |
| 层 | `layers/` | 23 个 `*WithLoRA` 类，各包住一种基座层：列并行、行并行、合并的 QKV、gate_up、MoE、嵌入、`lm_head` 等 |
| 槽位与 adapter | `model_manager.py`、`worker_manager.py`、`lora_model.py`、`lora_weights.py`、`peft_helper.py` | 把模型里的层换成带 LoRA 的版本，管理槽位和 [LRU](# "tip: Least Recently Used：容量满时先换出最久没用过的那个。")，从磁盘读 adapter、校验 rank、把 s 乘进 B |

表：vLLM v0.35.0 里 LoRA 算子相关的目录与分工

这个分层的意思是：层只管「我有几片、每片多大」，调 `punica_wrapper.add_lora_linear` 就完事；`punica_wrapper` 是每个平台一个的「LoRA 算子后端」，持有每步的编号表，决定调哪个 kernel；kernel 只认堆好的权重和编号表。

### 2. Punica 的 SGMV 与 BGMV

vLLM 的 LoRA kernel 文件开头都引用同一篇论文：*Punica: Multi-Tenant LoRA Serving*（[arXiv 2310.18547](https://arxiv.org/abs/2310.18547)，2023），`punica_wrapper` 这个目录名也来自它。vLLM 里沿用的有两种 kernel 语义，名字都出自 Punica：

- **SGMV**（Segmented Gather Matrix-Vector Multiplication，分段 gather 矩阵-向量乘）：Punica 论文提出的 kernel。一批行切成若干**连续段**，每段挂同一个 adapter，每段从堆好的权重里取一片、做一个小矩阵乘。描述一批要三样：每段起点、每段长度、每段的槽位号；
- **BGMV**（Batched Gather Matrix-Vector Multiplication，批量 gather 矩阵-向量乘）：名字来自 Punica 一作 Lequn Chen 在论文之前写的博客 [*Potentials of Multitenancy Fine-Tuned LLM Serving*](https://le.qun.ch/en/blog/2023/09/11/multi-lora-potentials/)（2023-09-11），原话是「We've named this operator Batched Gather Matrix-Vector Multiplication (BGMV)」；Punica 的代码库用这个名字，vLLM 的 `bgmv_*` 沿用。**每一行**一个槽位号，每行取自己的那片，做一个矩阵-向量乘。描述一批只要一样：每行的槽位号。

两者的语义关系，vLLM 的 PyTorch 参考实现写得最直白：

```python title="vllm/lora/ops/torch_ops/lora_ops.py：sgmv_shrink 与 bgmv_shrink（v0.35.0，节选）"
def sgmv_shrink(inputs, lora_a_weights, output_tensor, b_seq_start_loc,
                seq_len_tensor, lora_indices_tensor, batches, max_seq_length,
                token_nums, scaling):
    # !ref sgmv-explode
    exploded_indices = torch.repeat_interleave(lora_indices_tensor, seq_len_tensor)

    bgmv_shrink(inputs, lora_a_weights, output_tensor, exploded_indices, scaling)


def bgmv_shrink(inputs, lora_b_weights, output_tensor, lora_indices_tensor,
                scaling=1.0):
    no_lora_mask = (lora_indices_tensor == -1).unsqueeze(-1)
    # !ref bgmv-select
    selected_loras = lora_b_weights[lora_indices_tensor.clamp(min=0)].to(
        dtype=output_tensor.dtype
    )
    if len(selected_loras.shape) == 4:
        selected_loras = selected_loras.squeeze(dim=1)
    inputs = inputs.to(dtype=output_tensor.dtype)
    # !ref bgmv-einsum
    outputs = torch.einsum("bi, boi -> bo", inputs, selected_loras)
    outputs = outputs.masked_fill(no_lora_mask, 0)

    output_tensor[:, : outputs.shape[1]] = scaling * outputs[:]
```

**说明**：

- SGMV 的描述「每段的槽位号 + 每段长度」[按段长重复](#sgmv-explode)一下，就是 BGMV 要的「每行的槽位号」。两者算的是同一个东西，区别在 kernel 怎样分工：SGMV 一段交给一组线程，段内各行共享同一片权重；BGMV 每行独立去取；
- [按编号取片](#bgmv-select)、[`einsum` 做批量矩阵-向量乘](#bgmv-einsum)、把 -1 的行清零，和第三章的 gather 版一行对一行；
- `bgmv_shrink` 的第二个参数叫 `lora_b_weights`，是上游源码的原有命名（`lora_ops.py` 第 79 行），实际传进来的是 A：`sgmv_shrink` 在第 74 行把自己的 `lora_a_weights` 原样交给它；
- 段是怎么来的：`punica_wrapper/utils.py` 的 `compute_meta` 对每行的槽位号做 `torch.unique_consecutive`，相邻且同号的行合成一段，注释写明「连续的请求挂同一个 LoRA 时合并成一个请求，提高 sgmv kernel 的性能」。

SGMV 对 prefill 友好：一个请求的几百个 token 天然是一段。decode 时每个请求一行，挂不同 adapter 的请求交错排列，段数接近请求数，SGMV 退化成按请求循环，BGMV 反而直接。所以 `PunicaWrapperCPU` 的结构是 prefill 走 `sgmv_*`、decode 走 `bgmv_*`，`LoRAMapping` 里的 `is_prefill` 字段就是为这个留的。v0.35.0 在 CUDA 上不再区分（第 4 节），CPU 上的选法见第 6 节。

### 3. 槽位布局：权重怎样堆成 `[max_loras, ...]`

不管哪种 kernel，都要求所有 adapter 的权重事先堆好、按槽位号可寻址。vLLM 在每个带 LoRA 的层构造时一次分配：

```python title="vllm/lora/layers/base_linear.py：BaseLinearLayerWithLoRA.create_lora_weights（v0.35.0，节选）"
self.lora_a_stacked = tuple(
    torch.zeros(
        max_loras,
        1,
        lora_a_out_size,        # max_lora_rank（全分片时除以 tp_size）
        self.input_size,
        dtype=lora_config.lora_dtype,
        device=self.device,
    )
    for _ in range(self.n_slices)
)
self.lora_b_stacked = tuple(
    torch.zeros(
        max_loras,
        1,
        lora_b_out_size,        # 输出维（行并行全分片时除以 tp_size）
        lora_config.max_lora_rank,
        dtype=lora_config.lora_dtype,
        device=self.device,
    )
    for _ in range(self.n_slices)
)
```

![adapter 权重按槽位堆叠，每个 token 按槽位号取一片](/img/in-post/lora-operators-slot-layout.svg)

**说明**：

- **第 0 维是槽位**，共 `max_loras` 个；第 1 维固定是 1；A 的一片是 `[max_lora_rank, in]`（A 的转置），B 的一片是 `[out, max_lora_rank]`（$$s \cdot B$$ 的转置）。图里是 Llama 3 8B 的 `o_proj`、`max_loras = 3`、`max_lora_rank = 16`；
- **`n_slices` 是一个基座层里拼了几个投影**。`o_proj` 是 1；`qkv_proj` 是 q、k、v 三个投影拼成的一个矩阵乘，`MergedQKVParallelLinearWithLoRA` 的 `n_slices` 是 3，每片一对 A、B，B 的输出维各是 4096、1024、1024；`gate_up_proj` 的 `n_slices` 是 2。每个投影各有自己的 adapter 权重（adapter 文件里是 `q_proj`、`k_proj`、`v_proj` 三组），所以要分片存；
- **写入一个槽位**是 `set_lora(index, lora_a, lora_b)`：先把这一格清零，再把 adapter 的 A 拷进 `[index, 0, :r, :in]`、B 拷进 `[index, 0, :out, :r]`（`base_linear.py` 的 `set_lora`），rank 小于 `max_lora_rank` 的部分保持 0。张量并行时先用 `slice_lora_a` / `slice_lora_b` 切出本卡的那份；
- **每个 token 的槽位号**（`token_lora_mapping`）决定取哪一片，-1 不取。图里 t0、t1、t2、t5 取槽位 0，t4 取槽位 1，t3 不取；
- 这块显存在启动时就分配好，大小只由 `max_loras`、`max_lora_rank` 和模型形状决定，和实际加载了几个 adapter 无关（第五章第 3 节算一笔账）。

### 4. vLLM 的 Triton kernel：排序后按组取行

CUDA 和 ROCm 平台用 `PunicaWrapperGPU`，它把一个 LoRA 线性层拆成两个 Triton kernel：`lora_shrink` 和 `lora_expand`。两者都不按请求或按段循环，而是用第三章「按 adapter 分组」的思路，把分组做进 kernel 的启动网格（grid）。

分组靠一张每步建一次的编号表，`LoRAKernelMeta.prepare_tensors` 从每行的槽位号算出五个张量：

```python title="vllm/lora/ops/triton_ops/lora_kernel_metadata.py：LoRAKernelMeta.prepare_tensors（v0.35.0，节选）"
def prepare_tensors(self, token_lora_mapping: torch.Tensor) -> None:
    self._reset()

    # Check and record no-lora case.
    # !ref meta-nolora
    no_lora = torch.all(token_lora_mapping == -1)
    self.no_lora_flag_cpu[0] = no_lora

    num_tokens = token_lora_mapping.size(0)
    self.token_lora_mapping[:num_tokens].copy_(token_lora_mapping, non_blocking=True)
    if no_lora:
        return

    # !ref meta-sort
    _, token_indices_sorted_by_lora_ids = torch.sort(token_lora_mapping, stable=True)
    self.token_indices_sorted_by_lora_ids[:num_tokens].copy_(
        token_indices_sorted_by_lora_ids, non_blocking=True
    )

    # !ref meta-unique
    lora_ids, num_tokens_per_lora = torch.unique(
        token_lora_mapping, sorted=True, return_counts=True
    )
    self.active_lora_ids[: lora_ids.size(0)].copy_(lora_ids, non_blocking=True)
    self.num_tokens_per_lora[: num_tokens_per_lora.size(0)].copy_(
        num_tokens_per_lora, non_blocking=True
    )

    num_active_loras = lora_ids.size(0)
    # Round up num_active_loras to match cudagraph capture keys.
    # !ref meta-round
    if self.captured_lora_counts and num_active_loras > 0:
        idx = bisect.bisect_left(self.captured_lora_counts, num_active_loras)
        if idx < len(self.captured_lora_counts):
            num_active_loras = self.captured_lora_counts[idx]
    self.num_active_loras_cpu[0] = num_active_loras

    lora_token_start_loc = torch.cumsum(num_tokens_per_lora, dim=0)
    self.lora_token_start_loc[1 : 1 + lora_token_start_loc.size(0)].copy_(
        lora_token_start_loc, non_blocking=True
    )
```

用 PyTorch 把这段逻辑抄一遍（去掉预分配和 CUDA Graph 的档位），拿第 3 节图里的 6 个 token、`max_loras = 3` 跑：

```python title="LoRA 最小实现：prepare_tensors 的五个张量"
def kernel_meta(token_lora, max_loras):
    _, order = torch.sort(token_lora, stable=True)
    ids, counts = torch.unique(token_lora, sorted=True, return_counts=True)
    active = torch.full((max_loras + 1,), -1, dtype=torch.long)
    active[: ids.numel()] = ids
    num_tok = torch.zeros(max_loras + 1, dtype=torch.long)
    num_tok[: counts.numel()] = counts
    start = torch.zeros(max_loras + 2, dtype=torch.long)
    start[1 : 1 + counts.numel()] = torch.cumsum(counts, 0)
    return order, active, num_tok, start


token_lora = torch.tensor([0, 0, 0, -1, 1, 0])  # t0..t5：R0 三个 token、R1、R2、R3
order, active, num_tok, start = kernel_meta(token_lora, max_loras=3)
print("token_lora_mapping              :", token_lora.tolist())
print("token_indices_sorted_by_lora_ids:", order.tolist())
print("active_lora_ids                 :", active.tolist())
print("num_tokens_per_lora             :", num_tok.tolist())
print("lora_token_start_loc            :", start.tolist())
```


```text title="lora_min.py 的输出（PyTorch 2.2.2 CPU 上的输出；节选：kernel 元数据一段）"
=== vLLM 的 kernel 元数据：6 个 token，max_loras = 3 ===
token_lora_mapping              : [0, 0, 0, -1, 1, 0]
token_indices_sorted_by_lora_ids: [3, 0, 1, 2, 5, 4]
active_lora_ids                 : [-1, 0, 1, -1]
num_tokens_per_lora             : [1, 4, 1, 0]
lora_token_start_loc            : [0, 1, 5, 6, 0]
```

**说明**：

- [整批都不挂](#meta-nolora)时只记一个标志，kernel 一启动就返回；
- [稳定排序](#meta-sort)得到按槽位排好的行号：-1 的 t3 在最前，然后是槽位 0 的 t0、t1、t2、t5，最后是槽位 1 的 t4；
- [`torch.unique`](#meta-unique) 给出这批出现了哪些槽位（`active_lora_ids`，-1 也算一个，尾部空位填 -1）和各有几行，前缀和给出每组在行号表里的起点。`active_lora_ids` 长 `max_loras + 1`，因为最多 `max_loras` 个 adapter 外加「不挂」这一组；
- 这五个张量都是在 `LoRAKernelMeta.make` 里按最大尺寸预先分配的，每步只往里拷数，地址不变（第六章第 5 节说明为什么要这样）；
- [向上取整](#meta-round)只在开了 `specialize_active_lora` 时生效，把活跃的组数取到 [CUDA Graph](# "tip: 把一次前向里的 kernel 启动连同参数录成一张图，之后整张回放，省掉逐个启动的开销；录下的指针和 grid 大小回放时不变。本文第六章第 5 节详述。") 捕获过的档位上。

kernel 的 grid 有三维，第三维就是「第几组」：

```python title="vllm/lora/ops/triton_ops/lora_shrink_op.py：_lora_shrink 的 grid 与 kernel 开头（v0.35.0，节选）"
grid = (
    SPLIT_K * triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),
    NUM_SLICES,
    num_active_loras.item(),
)

# _lora_shrink_kernel 里：
slice_id = tl.program_id(axis=1)
lora_idx = tl.program_id(axis=2)
lora_id = tl.load(lora_ids + lora_idx)
if lora_id == -1:
    # Early exit for the no-lora case.
    return
lora_m_size = tl.load(num_tokens_per_lora + lora_idx)
cta_m_offset = pid_m * BLOCK_M
if cta_m_offset >= lora_m_size:
    # Early exit CTA.
    return
cta_m_len = min(BLOCK_M, lora_m_size - cta_m_offset)
lora_m_indices_start = tl.load(lora_token_start_loc + lora_idx)
cta_lora_seq_indices = (
    token_indices_sorted_by_lora_ids + lora_m_indices_start + cta_m_offset
)
offset_m = tl.arange(0, BLOCK_M) % cta_m_len
# !ref tri-ram
ram = tl.load(cta_lora_seq_indices + offset_m)
```

![排好的行号表怎样变成 grid 里每个 program 要算的行](/img/in-post/lora-operators-grouped-grid.svg)

**说明**：

- **第一维**是普通分块矩阵乘的 tile 编号（M 方向按整批 token 数开，乘上 N 方向的块数和 split-K 份数）；**第二维**是第几片（`qkv_proj` 是 3）；**第三维**是第几组，组号 `lora_idx` 查 `active_lora_ids` 得到槽位号 `lora_id`；
- 每个 program（Triton 里的一个线程块，源码注释里叫 [CTA](# "tip: Cooperative Thread Array，CUDA 里线程块（thread block）的正式名称。")）先判断两件事：这一组是不是「不挂」（-1），这一组的行数够不够到自己的 M 块；不是自己的活就直接返回。图里第 0、3 列读到 -1，第二行的 M 块 1 起始偏移是 4，而组 1 只有 4 行、组 2 只有 1 行，都直接返回；
- [取行号](#tri-ram)：从排好的行号表里取出本块要算的那几行的原始行号 `ram`，之后从 `x` 里按 `ram` 读行、往输出里按 `ram` 写行，`x` 不搬动。图里组 1 的 M 块 0 从 `lora_token_start_loc[1] = 1` 开始取 4 个，得到 `[0, 1, 2, 5]`；组 2 只有 1 行，`offset_m = arange(4) % 1` 全是 0，`ram` 是 `[4, 4, 4, 4]`，写回时掩码 `offset_cm < cta_m_len` 只放行第一个（`lora_shrink_op.py` 第 73、77 行）。读权重时，`kernel_utils.py` 的 `do_shrink_kernel` 用 `lora_ptr + lora_d0_stride * lora_index` 定位槽位那一片，这一行就是第 3 节图里的箭头；
- **一次启动做完所有组**。代价写在源码的 TODO 里：M 方向按整批 token 数开块，「只有少数 token 需要 LoRA 时，会白白启动很多线程块」。默认第三维开 `max_loras + 1`（`specialize_active_lora` 关时 `meta_args` 返回的是这个默认值），没出现的组也要启动、再立刻返回。

和第二节的两种语义对照：这个 kernel 按组处理，同组的行共享一片权重，接近 SGMV；但它不要求同组的行在批里连续，靠排序后的行号表间接取行，因此 prefill 和 decode 用同一个 kernel。`LoRAModelRunnerMixin._set_active_loras` 的注释写明「cuda 平台 prefill 和 decode 用同一组 kernel，这个标志一般被忽略」，并且总是把 `is_prefill` 设成 `True`。

块内的矩阵乘（`tl.dot` 的分块、L2 swizzle）和普通 Triton [GEMM](# "tip: General Matrix Multiply，通用矩阵乘。") 一样，不在这里重讲，见[《Triton——块级编程与编译器的边界》的「`tl.dot` 与 L2 swizzle」](/triton-block-level-programming.html#3-matmultldot-与-l2-swizzle)；按排好的行号从原矩阵取行、不搬数据的写法，和 MoE 的 `fused_moe_kernel` 是同一个思路，见同篇的[「vLLM 的 `fused_moe_kernel`：grouped GEMM」](/triton-block-level-programming.html#2-vllm-的-fused_moe_kernelgrouped-gemm)。

### 5. shrink 与 expand：为什么分开、各怎样分块

`PunicaWrapperGPU.add_lora_linear` 把一个 LoRA 线性层拆成两次 kernel 启动，中间隔着一块 float32 缓冲区：

```python title="vllm/lora/punica_wrapper/punica_gpu.py：PunicaWrapperGPU.add_lora_linear（v0.35.0，节选）"
r = lora_b_stacked[0].size(-1)
# !ref buf
buffer = torch.empty(
    (len(output_slices), x.size(0), r), dtype=torch.float32, device=x.device
)
add_inputs = kwargs.pop("add_inputs", True)
# !ref add-shrink
self.add_shrink(buffer, x, lora_a_stacked, scale, **kwargs)
# !ref add-expand
self.add_expand(y, buffer, lora_b_stacked, output_slices, add_inputs=add_inputs, **kwargs)
```

[缓冲区](#buf)的形状是 `[片数, token 数, max_lora_rank]`。[shrink](#add-shrink) 把 `x @ Aᵀ` 写进去，[expand](#add-expand) 读它、乘 $$(sB)^\top$$、加到基座输出 `y` 的对应列段上。两步的矩阵形状完全不同：

| | shrink：x → xA | expand：xA → 加到 y |
|---|---|---|
| 矩阵乘 | `[M, in] × [in, r]` | `[M, r] × [r, out]` |
| 求和维 K | `in`：4096 量级，长 | `r`：8 到 64，短 |
| 输出维 N | `r`：短 | `out`：4096 到 14336，长 |
| 分块的问题 | N 只有一两块，M 小时整个 grid 只有几个块，填不满 GPU | K 短，一个块一轮就算完；N 方向块多，并行度不缺 |
| v0.35.0 的默认分块 | `block_m` 32、`block_n` 16；M < 128 时 `block_k` 256、`split_k` 64，否则 `block_k` 32、`split_k` 8 | `block_m` 64；单片时 `block_n` 128，多片时 64；`block_k` 32；不做 split-K |
| 写回 | split-K 大于 1 时各份用 `tl.atomic_add` 累加进缓冲区，所以缓冲区先清零、用 float32 | `ADD_INPUTS` 为真时加到 y 上，否则覆盖 |

表：shrink 与 expand 的形状与分块（vLLM v0.35.0，默认配置来自 `ops/triton_ops/utils.py` 的 `get_lora_op_configs`）

**说明**：

- **为什么分两次**：expand 要用完整的 $$xA$$，而 shrink 为了填满 GPU 沿 `in` 切成多份（split-K），每份只有部分和，要等所有份加完才是 $$xA$$。一次 kernel 里做不到「等所有线程块都加完再接着算」，所以在这里断开，用全局内存里的缓冲区交接；
- **split-K**：shrink 的输出只有 `r` 列，M 又小（decode 时就是请求数），按输出分块只有几个块；沿求和维切成 64 份，块数就乘 64。这是小 M、大 K 矩阵乘的标准做法，原理见[《GEMM——从 naive 到分块》的「split-K、stream-K 与 GEMV」](/gemm-from-naive-to-tiled.html#十split-kstream-k-与-gemv)；
- **原子加的顺序不固定**，同样的输入两次结果可能差最后一位。`LoRAConfig.split_k_reduction` 默认 `"atomic"`；设成 `"kernel"`（或开 `VLLM_BATCH_INVARIANT=1`）时，各份先写进 `[片数, 8, M, r]` 的 float32 临时张量（`FIXED_SHRINK_SPLIT_K = 8`），再由 `_lora_shrink_reduce_kernel` 按固定顺序相加，并且 `BLOCK_K` 固定为 256，让不同 M 下切法一致；
- **多片一次做完**：`qkv_proj` 的三片共用一个 `x`，shrink 的 grid 第二维是片号，三片在一次启动里各算各的；expand 时各片的输出宽度不同（4096、1024、1024），kernel 读 `output_hs_ptr` 拿到本片的宽度，`slice_start_loc` 给出本片在 y 里的起始列；
- **分块参数可以按 GPU 调**：设了 `VLLM_TUNED_CONFIG_FOLDER` 时读 `<GPU 名>_SHRINK.json`、`<GPU 名>_EXPAND_<TRUE|FALSE>.json`，按 `max_loras`、片数、M、K、N 逐层取最近的键；v0.35.0 仓库里没有随附这类文件，不设时打一条「Using default LoRA kernel configs」告警，用上表的默认值。

### 6. CPU 与 XPU

**CPU**（`PunicaWrapperCPU`）调的就是第 2 节那几个原语写的 `sgmv_*` / `bgmv_*`，没有手写 kernel。它按 `is_prefill` 在两者之间选，而模型运行器（CPU 也用 `LoRAModelRunnerMixin`）总把 `is_prefill` 设成 `True`，所以 CPU 上的线性层每步都走 `sgmv_*`，`sgmv_*` 又先按段长展开再调 `bgmv_*`，最后落到 `torch.einsum`。`lm_head` 的 LoRA（`add_lora_logits`）固定用 `bgmv_*`。

**XPU**（Intel GPU，`PunicaWrapperXPU`）的 kernel 来自外部包 `vllm_xpu_kernels`（`requirements/xpu.txt` 钉了 0.1.18），走 `torch.ops._xpu_C.bgmv_shrink` / `bgmv_expand`，是 BGMV 语义。它额外有一条整批单 adapter 的路径：

```python title="vllm/lora/ops/xpu_ops/lora_ops.py：_lora_linear_impl 的单 adapter 分支（v0.35.0，节选）"
slot = -1
if allow_gemm and num_tokens >= gemm_min_tokens:
    slot = int(single_lora_slot[0])
if slot >= 0:
    # Every token uses the same adapter: two dense GEMMs per slice are much
    # faster than per-token BGMV for prefill-sized batches. ...
    offset = 0
    for lora_a, lora_b, slice_size in zip(
        lora_a_weights, lora_b_weights, output_slices
    ):
        hidden = torch.mm(inputs, lora_a[slot, 0].t())
        if scaling != 1.0:
            hidden.mul_(scaling)
        output_tensor[:, offset : offset + slice_size].addmm_(
            hidden, lora_b[slot, 0].t(), beta=1.0 if add_inputs else 0.0
        )
        offset += slice_size
    return
```

**说明**：

- 整批的 token 都挂同一个 adapter 时，LoRA 增量就是两次普通矩阵乘，`torch.mm` 走的是平台的 GEMM 库；
- 门槛 `gemm_min_tokens` 取两者中大的：比最大的 CUDA Graph 捕获尺寸多 1（捕获进图的批永远不走这条，图里不会固定住某个槽位号），以及 `_SINGLE_LORA_GEMM_MIN_WORK = 8192` 除以 rank。源码注释说明 8192 是在 Arc Pro B 系列上测的：token 数 × rank 达到它时，dense GEMM 比逐 token 的 BGMV 快；
- `single_lora_slot` 是一个放在主机内存里的单元素张量，每步 `update_metadata` 时写好，读它不需要 GPU 同步。

`XPU_USE_TRITON_KERNEL=1` 或 `VLLM_BATCH_INVARIANT=1` 时，XPU 改用 `PunicaWrapperGPU`，即第 4 节的 Triton kernel。

### 7. MoE 层上的 LoRA

MoE 层里每个专家都是一个小 [FFN](# "tip: Feed-Forward Network，Transformer 层里 attention 之后的两层（或门控三层）全连接。")，adapter 可以给每个专家各挂一组 A、B。专家计算本身就是「每个（token，专家）对乘不同的权重」，LoRA 在此之上再多一维：同一个专家，不同请求的 adapter 也不同。v0.35.0 的做法是把 LoRA 增量**插进专家实现内部**，而不是在 MoE 层外面加。

槽位布局多一维专家（`vllm/lora/layers/fused_moe.py` 的 `FusedMoEWithLoRA`）：`w13_lora_a_stacked` 每片是 `[max_loras, 专家数, rank, hidden]`，`w13_lora_b_stacked` 每片是 `[max_loras, 专家数, intermediate, rank]`，`w13` 有 gate、up 两片；`w2` 一片，A 是 `[max_loras, 专家数, rank, intermediate]`，B 是 `[max_loras, 专家数, hidden, rank]`。rank 用 `max_expert_lora_rank`（默认等于 `max_lora_rank`）。

LoRA 增量插在专家计算的两个位置。以 `TritonExperts.apply` 为例：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：TritonExperts.apply 里两处 LoRA 增量的插入位置
flowchart TB
    S["<b>排序与补齐</b><br/>• 按专家把（token，专家）对排好<br/>• LoRA 另按（槽位，专家）再排一次"]
    G1["<b>w13 矩阵乘</b><br/>• 写进 intermediate_cache1"]
    L1["<b>w13 的 LoRA 增量</b><br/>• apply_w13_lora → add_lora_w13<br/>• 原地加到 intermediate_cache1"]
    ACT["<b>激活</b><br/>• silu(gate) × up"]
    G2["<b>w2 矩阵乘</b><br/>• 写进 intermediate_cache3"]
    L2["<b>w2 的 LoRA 增量</b><br/>• apply_w2_lora → add_lora_w2<br/>• 复用 w13 那一步排好的索引"]
    SUM["<b>moe_sum</b><br/>• 按路由权重加权求和"]
    S --> G1 --> L1 --> ACT --> G2 --> L2 --> SUM
```

**说明**：

- **必须在激活之前加 w13 的增量**：激活是非线性的，$$\text{silu}(xW_1 + \Delta_1)$$ 不等于 $$\text{silu}(xW_1) + $$ 某个增量，不能等专家算完再补；w2 的增量在加权求和之前加，和基座 w2 的输出一起乘路由权重；
- **专家实现要主动配合**：混入 `LoRAExpertsMixin`（`fused_moe/experts/lora_experts_mixin.py`），它把 `supports_lora()` 改成 `True`，提供 `apply_w13_lora` / `apply_w2_lora` 两个辅助方法；专家类在自己的 `apply` 里读 `self._lora_context`，在上图两处调用它们。v0.35.0 里混入它的专家类有五个：`TritonExperts`、`MarlinExperts`、`XPUExperts`、`UnfusedOAITritonExperts`，以及 FlashInfer [TRT-LLM](# "tip: TensorRT-LLM，NVIDIA 的大模型推理库；FlashInfer 收录了它的一部分 kernel。") 的 `_TrtLlmLoRAExpertsBase`（BF16 与 [MXFP4](# "tip: OCP 微缩放格式的 4 bit 浮点：每 32 个 FP4 元素共用一个 8 bit 的指数缩放。") 两个子类）。`FusedMoEWithLoRA` 构造时断言选中的专家类 `supports_lora()`，不支持就报错；MoE 后端的选择也会把「层启用了 LoRA」作为一项检查（[《MoE 层（下）：选择、调参与接入》的「`is_supported_config` 的检查顺序」](/moe-layer-operators-selection-and-integration.html#3-is_supported_config-的检查顺序)）；
- **未量化 MoE 开 LoRA 时的选法**（`fused_moe/oracle/unquantized.py`）：要求激活格式是 Standard，否则报错；FlashInfer TRT-LLM 的 BF16 LoRA 专家类支持这个配置（[Blackwell](# "tip: NVIDIA 的 GPU 架构，compute capability 10.x，B200 属于这一代。") 架构、门控的 [SwiGLU](# "tip: silu(gate) × up 形式的激活，Llama 一类模型的 FFN 用它；gate 和 up 两个投影合在 w13 里。") 激活等）并且每卡的 intermediate 维是 128 的倍数时选它，它把 w13 的增量作为 `gemm1_lora_delta` 交给 FlashInfer 的 kernel 融进第一次矩阵乘，w2 的增量在 kernel 外用 punica 算；XPU 上没有用 `--moe-backend triton` 指定时优先 `XPUExperts`；其余落到 `TritonExperts`；
- **排序多一维槽位**：`moe_lora_align_block_size` 按（槽位，专家）把 token 对排好、每组补齐到块大小，输出 `[max_loras, …]` 的排序索引和专家编号。它和普通 MoE 的「按专家排序、补齐到块大小」是同一件事，见[《MoE 层（上）：算什么、怎样分段、现有实现》的「排序版与三个索引数组」](/moe-layer-operators-computation-and-implementations.html#3-排序版与三个索引数组)和[「补齐到块大小」](/moe-layer-operators-computation-and-implementations.html#4-补齐到块大小)。不全分片、没开专家并行，且 token 很少（`token 数 × top_k × 8 ≤ 本卡专家数 × max_loras`）时不排序，每个对直接当一组（`naive_block_assignment`）；
- **kernel 的三条路**（`ops/triton_ops/fused_moe_lora_op.py` 的 `_fused_moe_lora`）：不开批不变模式、不全分片、rank ≤ 128 且 token 数大于 64 时走一次启动做完 shrink 和 expand 的 one-shot kernel，其中不排序且 rank ≤ 64、（token，专家）对数 × rank ≤ 1024 时走 small-batch kernel；其余情况走 shrink、expand 两个 kernel。

### 8. FP8 的 LoRA kernel：只有测试在用

`ops/triton_ops/` 里还有 `lora_shrink_fp8`、`lora_expand_fp8`、`fused_moe_lora_fp8` 三个 FP8 版本，`__init__.py` 导出了它们。在 v0.35.0 的 `vllm/` 下，三个 `punica_wrapper` 都不调用它们，只有 `tests/lora/test_punica_ops_fp8.py` 在测。也就是说，adapter 权重在 v0.35.0 里总是按 `lora_dtype`（`auto` 时等于模型的 dtype，只能是 fp16 或 bf16）存、按 16 bit 算。

### 9. S-LoRA：adapter 与 KV cache 共池分页

vLLM 的槽位是「启动时按 `max_loras × max_lora_rank` 一次分配」（第 3 节）。这条路线有两笔浪费，本文前面都算过：

- **补 0**：rank 8 的 adapter 放进 `max_lora_rank = 64` 的槽位，shrink、expand 都按 64 算，计算量是它本身的 8 倍（第二章第 4 节）；显存也一样，Llama 3 8B 上一个 rank 64 的槽位是 320 MiB，放 rank 8 的 adapter 只用到 40 MiB（按第五章第 3 节的账：rank 16 时每槽位 80 MiB，按 rank 线性缩放）；
- **静态划分**：槽位区在启动时从显存里切走，KV cache 只能用剩下的；这一步 adapter 用得少、KV cache 不够时，槽位区也让不出来。

*S-LoRA: Serving Thousands of Concurrent LoRA Adapters*（[arXiv 2311.03285](https://arxiv.org/abs/2311.03285)，2023）走的是另一条路，要服务的是成千上万个 adapter、rank 各不相同的场景。做法有三部分：

1. **adapter 平时放在主机内存**，只把当前这批用到的拷到 GPU；
2. **统一分页**（Unified Paging）：GPU 上只有一个内存池，KV cache 和 adapter 权重都按页存，一页是一个长 $$H$$ 的向量（$$H$$ 是隐藏维）。一个 token 在一层的 K（或 V）正好一页；rank 为 $$r$$ 的 adapter，一层的 A（或 B）是 $$r$$ 个长 $$H$$ 的向量，占 $$r$$ 页。两种数据用同一个页粒度，谁需要就分给谁，rank 8 的 adapter 只占 8 页，不补 0。代价是论文里写明的：KV cache 和 adapter 权重交错存放、不连续；
3. **专门的 kernel**：权重不连续、一批里 rank 各不相同，「按槽位号乘一个固定 stride」的寻址用不了。prefill 用 MBGMM（Multi-size Batched Gather Matrix-Matrix Multiplication，多尺寸批量 gather 矩阵-矩阵乘），用 Triton 写、带分块；decode 用 MBGMV（Multi-size Batched Gather Matrix-Vector Multiplication），论文写了 Triton 和改自早期 Punica kernel 的两个版本，后者更快，实验用的是它。改动是让 kernel 支持不连续的内存、一批里多种 rank、更细粒度的按页取数。

论文里的对照基线 S-LoRA-bmm 正好是「固定槽位」的思路：先把 adapter 权重拷进连续内存，再补齐做批量矩阵乘。

![固定槽位与统一分页的显存布局对照](/img/in-post/lora-operators-slots-vs-paging.svg)

**说明**：

- 上半是固定槽位：rank 4 的 a 在槽位 0 里补了 12 页 0，空着的槽位 2 整个是 0；48 页给了 LoRA，有数的只有 20 页；
- 下半是统一分页：同样 56 页，a 占 4 页、b 占 16 页，散在 KV 页之间，KV cache 多出 16 页、还空 12 页；
- 「按页取」落到 kernel 上，就是把第三章 Triton 版里 `a_ptr + slot * stride_a0 + r * stride_a1` 这一步换成「查这个 adapter 的页表，取第 `r` 页的地址」：多一层间接寻址，`R` 也从全批统一的 `max_rank` 变成每个 adapter 自己的 rank。

两条路线怎么选放在第五章第 4 节。

### 10. SGLang 的分块 SGMV 与 FlashInfer 的 segment GEMM

**SGLang**（v0.5.19，2026-09-03）的 `--lora-backend` 有 `triton`、`csgmv`、`ascend`、`torch_native` 四个选项，默认 `csgmv`（`python/sglang/srt/server_args.py` 第 3007 到 3014 行）。登记表里还留着一个 `flashinfer` 的名字，取它直接报错「FlashInfer LoRA backend has been deprecated, please use `triton` instead.」（`srt/lora/backend/lora_registry.py` 第 47 到 51 行）。

`csgmv` 是 `ChunkedSgmvLoRABackend`，文档字符串说它基于 Punica 的 SGMV，改动是把每段再切成定长的块，「减少 LoRA 分布不均时过多的 kernel 启动」（`srt/lora/backend/chunked_backend.py` 第 25 到 33 行）。每步在 CPU 上做两件事：

1. **排序**：把每个请求的 adapter 下标按 token 数展开成每个 token 的下标，`torch.argsort(stable=True)` 得到 `permutation`（第 459 到 498 行），和第三章 `lora_grouped` 的 `order` 是同一个东西；
2. **切段**：排好后同一 adapter 的行连成一组，每组按 `chunk_size` 切成若干段，得到每段的 adapter 下标和 `seg_indptr`（第 500 到 563 行）。`chunk_size` 按本批 token 数取：不少于 256 取 128，不少于 64 取 32，否则 16，再不超过 `--max-lora-chunk-size`（第 191 到 202 行）。

kernel 是 `sglang/kernels/ops/gemm/chunked_sgmv_shrink.py` 的 `_chunked_lora_shrink_kernel`，和第三章的 Triton 版对照：

| 方面 | 第三章的 Triton 版 / vLLM | SGLang `csgmv` |
|---|---|---|
| grid | （M 块，N 块或 split-K，组），M 块按整批 token 数开满 | （N 块，段），段数在主机上算好（第 159 到 167 行），一个 program 算一整段 |
| 取行 | 从排好的行号表按块取 | 同样从 `permutation` 取物理行号（第 81 到 85 行） |
| rank | 全批按 `max_rank` 算，补的 0 照样乘 | 读每个槽位的真实 rank，`cur_n = min(N, rank * NUM_SLICES)`，超出的列不读（第 72 到 79、107 行） |
| 不挂的请求 | 槽位号 -1 | 占一个 rank 为 0 的槽位（`srt/lora/lora_manager.py` 第 448 到 458 行），kernel 读到 rank 0 返回（第 75、76 行） |
| shrink 的求和 | split-K，原子加进 float32 缓冲区 | 不切 K，一个 program 沿 `K` 走完（第 98 到 113 行），结果直接按输入 dtype 存（第 116 行） |

表：第三章的 Triton 版与 SGLang 的分块 SGMV 对照（SGLang v0.5.19）

显存这一侧 SGLang 仍是固定槽位：`LoRAMemoryPool` 给 A 分配 `(max_loras_per_batch, max_lora_rank × 片数, input_dim)` 的张量（`srt/lora/mem_pool.py` 第 392 行），所以它省掉的是补 0 的**计算**，不是补 0 的**显存**。

**FlashInfer**（v0.6.18，2026-08-28）里没有 SGMV kernel：`include/flashinfer/gemm/group_gemm_lora.cuh` 只有一行 `// TODO(Zihao): port punica's sgmv kernel`（第 23 行）。和它语义相同、能直接拿来做 LoRA 的是 `SegmentGEMMWrapper`（`flashinfer/gemm/gemm_base.py` 第 2352 行）：输入按段拼在一起，第 `i` 段乘 `weights[weight_indices[i]]`，即 $$y_i = x_i W_{\text{weight\_indices}[i]}$$。实现分两步：

1. `flashinfer/triton/gemm.py` 的 `compute_sm80_group_gemm_args`（第 22 到 60 行）是一个每段一个 program 的 Triton kernel，按 `seg_indptr` 和 `weight_indices` 写出每段的问题尺寸（m 是段长，n、k 是输出、输入维）和三个指针，权重指针是 `w + w_i * k * n`；
2. `include/flashinfer/gemm/group_gemm.cuh` 的 `CutlassSegmentGEMMRun`（第 46 到 110 行）把这些交给 [CUTLASS](# "tip: NVIDIA 的 C++ 模板库，用来拼装 GEMM 类 kernel；见《GPU Kernel 工程》系列。") 的 `GemmGrouped`：Tensor Core、float32 累加，线程块 tile 128 × 128 × 32、warp tile 64 × 64 × 32。compute capability 9.x 且 CUDA ≥ 12.3 时改走 `group_gemm_sm90.cuh` 的 Hopper 版本（`flashinfer/utils.py` 第 419 到 424 行的 `determine_gemm_backend`）。

**说明**：

- 它是严格的 SGMV：段必须是 `x` 里连续的行（`x` 的指针是 `x + seg_indptr[i] * k`），按 adapter 分组就要调用方先把 `x` 按 adapter 重排、算完再排回去，不能像第三章的 kernel 那样按行号间接取；
- 按 tile 形状推算，shrink 的 N 是 rank（8 到 64），128 宽的 tile 大部分列是空的；expand 的 N 是输出维，tile 才填得满。

### 11. 训练侧的 LoRA：单 adapter，重点在反向与张量并行

训练时一个任务只训一个 adapter，整批每一行乘的是同一对 A、B：没有槽位、没有编号表，LoRA 支路就是两次普通矩阵乘。本章前面讲的「按请求路由」在这里都不需要，算子要处理的问题换成了反向、和张量并行的配合、融合。

**反向要存什么**。前向 $$h = xA$$、$$y = xW + s \cdot hB$$，基座 $$W$$ 冻结。设 $$G = \partial L / \partial y$$：

```python title="LoRA 线性层的反向（基座冻结）"
h = x @ A                      # 前向：[T, in] × [in, r]，存 h
y = x @ W + s * (h @ B)        # 前向：存 x
dB = s * h.T @ G               # [r, out]：要 h，T × r，很小
dh = s * G @ B.T               # [T, r]
dA = x.T @ dh                  # [in, r]：要 x，T × in，大
dx = G @ W.T + dh @ A.T        # 传给前一层；W 冻结，没有 dW = x.T @ G
```

**说明**：

- 基座冻结，基座这一侧的反向只算 $$dx = GW^\top$$，用不到 $$x$$；LoRA 一侧算 $$dA$$ 却要整个 $$x$$（`[T, in]`）。所以给一个冻结的线性层挂上 LoRA，激活显存多出来的主要就是这一份 $$x$$，$$h$$ 只有 `[T, r]`；
- [序列并行](# "tip: Sequence Parallel：张量并行时把 LayerNorm、dropout 这些逐 token 的计算按序列维切到各卡，进入线性层前再 all-gather。")打开时，列并行层的输入是 all-gather 之后的完整序列，LoRA 的 A 要存的就是这一份完整的输入。Megatron-Bridge 的 `sequence_parallel_input_regather`（`src/megatron/bridge/peft/lora.py` 第 119 到 125、152 行，默认关）在前向里临时 gather、算完 A 就释放，反向算 A 的权重梯度时再 gather 一次，并尽量和 dgrad 的计算重叠；只对 `linear_qkv`、`linear_fc1` 这类列并行层生效，开了 CUDA Graph 或整层重算时退回原路径（`peft/utils.py` 第 1348 行起的 `_sequence_parallel_input_regather_eligibility`）。

**和张量并行的配合**。Megatron-Bridge 的 `ParallelLinearAdapter`（`peft/utils.py` 第 1127 行）按基座层的切法摆 A、B（第 1270 到 1320 行）：

| 基座层 | A（`linear_in`） | B（`linear_out`） | A 一侧的通信 |
|---|---|---|---|
| 行并行（输入已按卡切开） | `RowParallelLinear`：每张卡乘自己那段输入维，得到 `[T, r]` 的部分和 | `ColumnParallelLinear`，`gather_output=True`：各卡算一段输出维，再 all-gather 成完整的输出 | `[T, r]` 的部分和求和 |
| 列并行 | `ColumnParallelLinear`，`gather_output=True`：rank 维按卡切，算完 gather 回完整的 `r` | `ColumnParallelLinear`：输出维和基座一样按卡切 | `[T, r]` 的 all-gather |

表：Megatron-Bridge v0.7.1 里 LoRA 的 A、B 按基座层的张量并行方式摆放

A 一侧的通信量是 `[T, r]`，只有基座同一位置通信量 `[T, in]` 或 `[T, out]` 的 $$r / H$$ 量级；行并行时 B 的输出还要 all-gather 一次，这一次是 `[T, out]`。推理侧 vLLM 的做法见第六章第 2 节：行并行层把 LoRA 增量直接加进基座的部分和，跟着基座一起 all-reduce。

**融合**。`use_transformer_engine_op_fuser` 打开时（`peft/lora.py` 第 160 行，默认关），LoRA 层换成 `TEFusedLoRALinear`（`peft/lora_layers.py` 第 110 行），用 Transformer Engine 的 `te.ops.Sequential` 把两条支路各拼成一串可融合的算子：

- **主支路**：（LayerNorm 或 RMSNorm）→ `MakeExtraOutput`（把归一化后的输入分一份给 LoRA 支路）→ 基座线性层。源码注释写着「GEMM with beta=1 in backward pass」（第 224 行）：LoRA 支路传回的 $$dx$$ 在反向的矩阵乘里直接累加，不另开一次加法；
- **LoRA 支路**：`Linear`（A）→ `Linear`（B）→ `ConstantScale`（乘 $$s$$）→ `AddExtraInput(in_place=True)`，注释「GEMM with beta=1 in forward pass」（第 323、324 行）：LoRA 的输出在前向的矩阵乘里直接加到基座输出上；
- 这条路径在 v0.7.1 还不支持张量并行（第 128 行的 TODO，第 298、320 行对行、列并行抛 `NotImplementedError`），LoRA 支路在 `te.fp8_autocast(enabled=False)` 下运行（第 346 行），即使基座用 FP8 训练，LoRA 也按高精度算。

### 12. 对照表

| 实现 | 平台 | 语义 | 一个 LoRA 线性层每步启动几次 | 怎样找到每行的权重 | 源码 |
|---|---|---|---|---|---|
| Triton `lora_shrink` / `lora_expand` | CUDA、ROCm；XPU 可选 | 排序后按组（同组共享权重，不要求连续） | 2 次（无论几个 adapter） | 排好的行号表 + 每组的槽位号 | `ops/triton_ops/lora_*_op.py`、`kernel_utils.py` |
| PyTorch `sgmv_*` / `bgmv_*` | CPU | 按段展开成每行，再 `einsum` | 每片 2 组原语调用 | 每行的槽位号直接索引 | `ops/torch_ops/lora_ops.py` |
| `_xpu_C.bgmv_*` | XPU | 每行一个槽位号 | 每片 2 次 | 每行的槽位号 | `ops/xpu_ops/lora_ops.py`，kernel 在 `vllm_xpu_kernels` 包里 |
| 单 adapter dense GEMM | XPU | 整批一个 adapter | 每片 2 次 `torch.mm` | 一个槽位号 | 同上 |
| `fused_moe_lora` | CUDA、ROCm | MoE：按（槽位，专家）分组 | 1 次（one-shot、small-batch）或 2 次 | 按（槽位，专家）排好的索引 | `ops/triton_ops/fused_moe_lora_op.py` |
| FlashInfer TRT-LLM LoRA 专家 | Blackwell | w13 增量融进第一次专家矩阵乘 | w13 融合，w2 另算 | FlashInfer 内部 | `fused_moe/experts/trtllm_lora_moe.py` |
| S-LoRA 的 MBGMM / MBGMV | CUDA | 一批里多种 rank，按页取权重 | 按阶段分：prefill 用 MBGMM，decode 用 MBGMV | 每个 adapter 的页表 | 论文 arXiv 2311.03285 |
| SGLang `csgmv` | CUDA（Triton） | 排序后按 adapter 分组，组再切成定长段 | 2 次 | `permutation` + 每段的 adapter 下标 + 每个槽位的真实 rank | SGLang v0.5.19 `kernels/ops/gemm/chunked_sgmv_*.py` |
| FlashInfer `SegmentGEMMWrapper` | CUDA（CUTLASS，sm80 / sm90） | 严格 SGMV：每段连续、乘一片权重 | 1 次（另有 1 次算参数的 Triton kernel） | `seg_indptr` + `weight_indices` | FlashInfer v0.6.18 `flashinfer/gemm/gemm_base.py` |
| 训练侧 LoRA（Megatron-Bridge） | CUDA | 整批一个 adapter | 2 次普通矩阵乘，或用 TE 融合 | 不需要 | Megatron-Bridge v0.7.1 `peft/lora_layers.py`、`peft/utils.py` |

表：多 adapter LoRA 的实现对照（vLLM v0.35.0 及其他实现）

## 五、什么时候选哪种

### 1. 判断表

第三章的四个版本、两种特殊情况，加上第四章第 9、10 节的两种变体，按一批的特征排：

| 做法 | 每步启动次数 | 每个 adapter 的权重读几遍 | 合适的情况 | 不合适的情况 |
|---|---|---|---|---|
| 按请求循环 | 挂 adapter 的请求数 × 2 | 每个请求一遍 | 只做参考实现和测试 | decode：每次一行，启动开销占满 |
| SGMV（按连续段） | 段数 × 2，或一次启动遍历所有段 | 每段一遍 | prefill 为主、一个请求很多 token | decode 时 adapter 交错，段数接近请求数 |
| 排序后按组（vLLM Triton） | 2 次 | 每组一遍（组内各块各读自己那几列） | adapter 混杂的任何批；prefill、decode 一套 kernel | 只有少数行挂 LoRA 时，按整批 token 数开的块大多空跑 |
| 排序后按组、组再切定长段（SGLang `csgmv`） | 2 次 | 每段一遍 | 各 adapter 的 rank 差别大（按真实 rank 算，不乘补的 0）；组的大小不均 | 一组很大时，段内不切 K，一个 program 沿整个 `in` 走完 |
| BGMV（每行取自己的） | 2 次 | 每行一遍，同 adapter 的行重复读 | decode 小批、混杂程度高 | prefill 长段：同一片权重被读几百遍 |
| 整批单 adapter 的 dense GEMM | 2 次 | 一遍 | 整批只有一个 adapter、token 数 × rank 大（XPU 上 ≥ 8192） | 混批；进 CUDA Graph 的批（槽位号会被固定） |
| 合并进基座：$$W' = W + sAB$$ | 0 次 | 不读 | 只服务一个 adapter、从不切换 | 多 adapter：每个 adapter 一份完整的基座权重 |
| 统一分页、按页取权重（S-LoRA） | 按阶段各一种 kernel | 每组一遍，按页间接寻址 | adapter 成千上万、rank 各不相同，显存是瓶颈 | adapter 少、rank 一致：页表的间接寻址和与 KV cache 共用分配器的复杂度换不来什么 |

表：多 adapter LoRA 各种做法的判断表

**说明**：

- **adapter 数量**影响的是按请求、按段的做法：次数随它涨；排序后按组和 BGMV 的启动次数不变。槽位数 `max_loras` 还决定 Triton kernel grid 第三维的默认大小（`max_loras + 1`），设得比实际需要大，空跑的块就多；
- **rank**：vLLM 的做法都按 `max_lora_rank` 算，rank 小的 adapter 补 0 照样算（第二章第 4 节）；SGLang 的 `csgmv` 按每个槽位的真实 rank 屏蔽多余的列，S-LoRA 连显存也按真实 rank 分。rank 大时 shrink 的输出列多一些，split-K 的必要性下降；MoE 的 one-shot kernel 只接 rank ≤ 128；
- **混杂程度**：整批一个 adapter 时，各做法都退化成一次普通矩阵乘，XPU 专门为此开了 dense GEMM 分支；每个请求一个不同的 adapter 时，按段和按请求一样差，排序后按组的每组只有一两行；
- **prefill 与 decode**：v0.35.0 的 Triton 实现不分 kernel，只在分块上区分：shrink 的 M < 128 时用 `split_k` 64、`block_k` 256，M ≥ 128 时用 `split_k` 8、`block_k` 32；
- **合并进基座**是部署时的选择，不是 vLLM 的运行时实现：vLLM 的 LoRA 层不动基座权重。只服务一个 adapter 时，离线把它合并进基座、当普通模型部署，就没有 LoRA 算子了；合并的数值问题见[《LoRA 专题（03）》的「加载与合并」](/lora-in-production-adapters-merging-multi-lora-and-serving.html#四加载与合并数值上等价到什么程度)。

### 2. v0.35.0 里的选择点

vLLM 里「用哪种 LoRA 实现」只在少数几处决定，大多数是平台一级的固定选择：

| 选择点 | 什么时候定 | 依据 | 位置 |
|---|---|---|---|
| 用哪个 `PunicaWrapper` | 构造 LoRA 管理器时，一次 | 平台：CUDA、ROCm → GPU（Triton）；CPU → CPU（PyTorch）；XPU → XPU（`_xpu_C`），`XPU_USE_TRITON_KERNEL=1` 或 `VLLM_BATCH_INVARIANT=1` 时改用 GPU | `punica_selector.py` 的 `get_punica_wrapper` 调 `current_platform.get_punica_wrapper()` |
| CPU 上 SGMV 还是 BGMV | 每步 | `is_prefill`，而运行器总设为 `True` | `punica_cpu.py` |
| XPU 上 BGMV 还是 dense GEMM | 每次调用 | 整批是否只有一个槽位、token 数是否超过门槛 | `xpu_ops/lora_ops.py` 的 `_lora_linear_impl` |
| shrink 的分块与 split-K | 每次调用 | M 是否 < 128；有没有调优 JSON | `ops/triton_ops/utils.py` 的 `get_lora_op_configs` |
| split-K 的归约方式 | 启动时 | `split_k_reduction`、`VLLM_BATCH_INVARIANT` | `use_lora_kernel_reduction` |
| grid 第三维开多大 | 每步 | `specialize_active_lora` 关：`max_loras + 1`；开：本步活跃组数，取到捕获档位 | `LoRAKernelMeta.meta_args` |
| MoE 的专家实现 | 构造 MoE 层时 | 是否开 LoRA、平台、TRT-LLM 的条件 | `fused_moe/oracle/unquantized.py` |
| MoE LoRA 的 kernel 路径 | 每次调用 | rank、token 数、是否全分片、是否排序 | `fused_moe_lora_op.py` 的 `_fused_moe_lora` |

表：vLLM v0.35.0 里决定 LoRA 实现的选择点

**说明**：

- 线性层在一个平台上**只有一种实现**：CUDA 上没有「SGMV 和 BGMV 二选一」，也没有候选表，`PunicaWrapperGPU` 直接调 `lora_shrink` / `lora_expand`；
- 平台选择用的是 `Platform.get_punica_wrapper()` 返回的类的全限定名，再 `resolve_obj_by_qualname` 导入。树外的硬件插件实现自己的平台类时，在这个方法里返回自己的 wrapper，就换掉了整套 LoRA kernel；
- 这些选择都不需要 adapter 的数值，所以槽位能在加载任何 adapter 之前分配好。

### 3. 槽位的显存账

槽位在启动时按 `max_loras × max_lora_rank` 一次分配。以 Llama 3 8B、`max_lora_rank = 16`、bf16、单卡为例，一层里四个线性层的 A、B：

| 层 | 片数 | A 的元素数（每个槽位） | B 的元素数（每个槽位） |
|---|---:|---:|---:|
| `qkv_proj` | 3 | $$3 \times 16 \times 4096 = 196{,}608$$ | $$(4096 + 1024 + 1024) \times 16 = 98{,}304$$ |
| `o_proj` | 1 | $$16 \times 4096 = 65{,}536$$ | $$4096 \times 16 = 65{,}536$$ |
| `gate_up_proj` | 2 | $$2 \times 16 \times 4096 = 131{,}072$$ | $$2 \times 14336 \times 16 = 458{,}752$$ |
| `down_proj` | 1 | $$16 \times 14336 = 229{,}376$$ | $$4096 \times 16 = 65{,}536$$ |
| 合计 | | 622,592 | 688,128 |

表：Llama 3 8B 一层、rank 16 时每个槽位的 LoRA 权重元素数（按 v0.35.0 的 `create_lora_weights` 形状计算）

一层每个槽位 $$1{,}310{,}720 \times 2 = 2{,}621{,}440$$ 字节，即 2.5 MiB；32 层是 80 MiB。`max_loras` 默认 1，就是 80 MiB；设成 8 是 640 MiB，`max_lora_rank` 再设成 64 是 2.5 GiB。这块显存在 `load_model` 里分配（换层就在那里做），算进模型的占用，KV cache 只能用剩下的；它和实际加载了几个 adapter 无关。默认不给嵌入层和 `lm_head` 挂 LoRA（`enable_embedding_modules` 默认 `False`），上面没算它们。

### 4. 固定槽位还是统一分页

第 3 节的账说明，槽位区的大小只由 `max_loras` 和 `max_lora_rank` 决定。第四章第 9 节的 S-LoRA 把这块显存改成和 KV cache 共用的页池。两条路线比的是这几件事：

| 方面 | 固定槽位（vLLM；SGLang 也是） | 统一分页（S-LoRA） |
|---|---|---|
| adapter 的显存 | 启动时按 `max_loras × max_lora_rank` 分好，和实际 rank、实际加载了几个无关 | 按真实 rank 占页，用多少分多少 |
| 和 KV cache 的关系 | 静态切分：槽位区让不出来给 KV cache | 同一个页池，此消彼长 |
| 补 0 的计算 | vLLM 照算；SGLang 按真实 rank 屏蔽，不算 | 没有补 0 |
| kernel 怎样找权重 | `槽位基址 + 槽位号 × stride`，一次乘加 | 查每个 adapter 的页表，按页取，多一层间接寻址 |
| 一批里的 rank | 统一按 `max_lora_rank` 的形状 | 每个 adapter 自己的 rank，kernel 要支持多种 rank 混在一批 |
| 和 CUDA Graph | 槽位地址、形状启动时就固定（第六章第 5 节） | 页表和 rank 每步在变，kernel 只能读页表间接取，图里不能写死地址 |
| 实现成本 | 低：换入就是往固定地址拷 | 高：adapter 和 KV cache 共用一个分配器和换出策略，kernel 要重写 |

表：固定槽位与统一分页的取舍

**什么时候选哪条**：

1. **固定槽位**：一批里同时用到的 adapter 不多（`max_loras` 是个位数到几十），rank 相近，部署要 CUDA Graph 和简单的换入换出。vLLM v0.35.0 和 SGLang v0.5.19 都走这条；rank 差别大时，先学 SGLang 在 kernel 里按真实 rank 屏蔽多余的列，省掉补 0 的计算；
2. **统一分页**：要同时服务的 adapter 成千上万、rank 从个位数到上百、每步用到的集合变化大，而且显存已经是 KV cache 和 adapter 互相争的瓶颈。这时补 0 和静态切分浪费的显存，比页表带来的 kernel 复杂度更贵。

拿第 3 节的数字估一下：`max_lora_rank = 64`、8 个槽位时槽位区是 2.5 GiB；如果实际 adapter 大多是 rank 8，按真实 rank 只要 320 MiB，差出来的 2.2 GiB 在固定槽位下只能空着，在统一分页下可以给 KV cache。

## 六、接进 vLLM

### 1. 时间线

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：LoRA 在 vLLM v0.35.0 里从加载模型到每步前向的时间线
flowchart TB
    subgraph LOAD["启动时（一次）"]
        direction TB
        T1["<b>加载基座模型</b><br/>• model_loader.load_model<br/>• 包括 process_weights_after_loading：低比特权重已经重排好"]
        T2["<b>load_lora_model</b><br/>• 建 LRUCacheWorkerLoRAManager<br/>• get_punica_wrapper 按平台选 wrapper"]
        T3["<b>_create_lora_modules</b><br/>• 遍历模型的子模块，from_layer 换成 *WithLoRA<br/>• create_lora_weights 分配 max_loras 个槽位<br/>• set_mapping 把 wrapper 交给层"]
        T1 --> T2 --> T3
    end
    subgraph STEP["每一步"]
        direction TB
        S1["<b>make_lora_inputs</b><br/>• 每个请求的 lora_int_id 按 token 数展开<br/>• 得到 token_lora_mapping（按 id）"]
        S2["<b>set_active_adapters</b><br/>• 不在 CPU 缓存里的 adapter 从磁盘读<br/>• 不在槽位里的 activate_adapter：逐层 set_lora 拷进空槽位"]
        S3["<b>set_adapter_mapping → update_metadata</b><br/>• convert_mapping：id → 槽位号<br/>• LoRAKernelMeta.prepare_tensors：排序、计数"]
        S4["<b>前向</b><br/>• 每个 *WithLoRA 层：基座 quant_method.apply<br/>• 再 add_lora_linear：shrink、expand"]
        S1 --> S2 --> S3 --> S4
    end
    T3 -- "收到请求后" --> S1
    S4 -. "下一步" .-> S1
```

**说明**：

- **换层发生在基座权重处理完之后**：`gpu/model_runner.py` 的 `load_model` 先 `model_loader.load_model`（里面已经调过 `process_weights_after_loading`），再 `load_lora_model`。所以 LoRA 层包住的是已经按选中 kernel 重排好的低比特层，两者互不干扰；
- **槽位在启动时就分配**，adapter 的 A、B 在第一次被用到的那一步才拷进槽位；
- **每一步**先确保这批要用的 adapter 都在槽位里，再把「每个 token 的 adapter id」翻译成槽位号、建编号表，最后前向。

### 2. 层的替换：`*WithLoRA` 怎样包住基座层

`_create_lora_modules` 遍历模型的子模块，对名字在支持列表里的（或用户 `target_modules` 指定的）调用 `from_layer`：

```python title="vllm/lora/utils.py：from_layer（v0.35.0，节选）"
def from_layer(layer, max_loras, lora_config, packed_modules_list, model_config=None):
    for lora_cls in _all_lora_classes:
        # specifying kwargs so they can be easily accessed in decorator
        if lora_cls.can_replace_layer(
            source_layer=layer,
            lora_config=lora_config,
            packed_modules_list=packed_modules_list,
            model_config=model_config,
        ):
            instance_layer = lora_cls(layer)
            instance_layer.create_lora_weights(max_loras, lora_config, model_config)
            return instance_layer
    return layer
```

**说明**：

- `_all_lora_classes` 是 23 个类组成的元组，注释写明顺序有意义：专用的包装类排在通用的前面。每个类的 `can_replace_layer` 按基座层的**确切类型**和 `packed_modules_list` 判断。Llama 的 `packed_modules_mapping` 里 `qkv_proj` 对应 `["q_proj", "k_proj", "v_proj"]` 三项，于是 `QKVParallelLinear` 被 `MergedQKVParallelLinearWithLoRA` 接下（要求列表长度是 3）；
- 判断类型用的是 `maybe_get_oot_by_class(ColumnParallelLinear)` 这样的写法，树外插件把基座层的类换掉以后，比较的对象跟着换；
- 开不开全分片（`fully_sharded_loras`）在装饰器 `_not_fully_sharded_can_replace` / `_fully_sharded_can_replace` 里区分，同一种基座层有普通版和 `*WithShardedLoRA` 两个包装类；
- 没有一个类接得住的层原样返回，不挂 LoRA。

包装后的层的前向：

```python title="vllm/lora/layers/base_linear.py：BaseLinearLayerWithLoRA 的前向（v0.35.0，节选）"
def _apply_sync(self, x, bias=None):
    # !ref lin-base
    apply = partial(self._get_quant_method().apply, self.base_layer, bias=bias)
    output = apply_flattened(apply, x)
    return self._apply_lora_to_output(x, output)

def _apply_lora_to_output(self, x, output):
    ...
    # !ref lin-lora
    lora_output = self.punica_wrapper.add_lora_linear(
        output, x, self.lora_a_stacked, self.lora_b_stacked, 1.0, self.output_slices
    )
    if not current_platform.can_update_inplace():
        output = lora_output
    ...
    return output
```

**说明**：

- [基座](#lin-base)：直接调基座层的 `quant_method.apply`。基座是 [GPTQ](# "tip: 一种只量化权重的训练后量化方法，常见 4 bit，见《低比特线性层》。") 时这里就是 `AutoGPTQLinearMethod.apply`，再到 Marlin 或 Machete 的 `apply_weights`；LoRA 层不关心是哪个；
- [LoRA 增量](#lin-lora)：把基座输出、原始激活、两个堆好的张量、缩放系数 `1.0`（s 已经乘进 B）、各片宽度交给 wrapper，原地加到 `output` 上；
- 列并行（`ColumnParallelLinearWithLoRA` 一族）的 `forward` 在 `apply` 之后按基座层的 `gather_output` 决定要不要 all-gather；行并行（`RowParallelLinearWithLoRA`）在 `apply` 之后 all-reduce。所以 LoRA 增量在 all-reduce 之前就加进了部分和：行并行时每张卡的 A 只取本卡那段输入维（`slice_lora_a` 按 `tp_rank` 切列），$$xA$$ 是部分和，乘 B 之后跟着基座的部分和一起 all-reduce，结果正确；
- 开了 `VLLM_LORA_ENABLE_DUAL_STREAM=1`（默认关）时，`apply` 改走注册成自定义算子的 `lora_linear_async`：基座在默认 stream 上算，LoRA 增量在另一个 stream 上算进一块清零的缓冲区，两者都完成后再相加。

### 3. 槽位管理

| 参数 | 默认值 | 管什么 |
|---|---|---|
| `max_loras` | 1 | GPU 上的槽位数，也是一批里最多出现几个不同的 adapter |
| `max_lora_rank` | 16 | 每个槽位的 rank 宽度，取值限于 1、8、16、32、64、128、256、320、512；adapter 的 rank 超过它在加载时报错 |
| `max_cpu_loras` | 等于 `max_loras` | CPU 内存里缓存几个已从磁盘读进来的 adapter，不能小于 `max_loras` |
| `lora_dtype` | `auto`（等于模型 dtype） | 槽位张量的 dtype，fp16 或 bf16 |
| `fully_sharded_loras` | `False` | 张量并行时 A 也按 rank 切（列并行）、B 也按输出维切（行并行） |

表：LoRA 槽位相关的配置（`vllm/config/lora.py` 的 `LoRAConfig`，v0.35.0）

槽位由 `LoRAModelManager` 管，它有一张「槽位号 → adapter id」的表 `lora_index_to_id`（长 `max_loras`，空槽位是 `None`）和两层 LRU：

- **CPU 一层**：`_registered_adapters`，容量 `max_cpu_loras`，放已从磁盘读进来的 `LoRAModel`（权重在主机内存，可能 [pin](# "tip: 锁页内存：操作系统不会把它换出，拷到 GPU 时可以异步 DMA。") 住；加入这一层时 `_create_merged_loras_inplace` 已经调过 `optimize`，s 乘进了 B）；
- **GPU 一层**：`_active_adapters`，容量 `max_loras`，只记哪些 adapter 在槽位里。

`activate_adapter(lora_id)` 找第一个空槽位（`lora_index_to_id` 里的第一个 `None`），对 `self.modules` 里每个带 LoRA 的层调 `set_lora(index, A, B)`，这个 adapter 没有给某层提供权重时调 `reset_lora(index)` 把那一格清零，最后在表里记下 `lora_index_to_id[index] = lora_model.id`。`LRUCacheLoRAModelManager.activate_adapter` 在槽位满时先 `remove_oldest()`，回调把被换出的 adapter 在表里的那一格置为 `None`；被换出的权重不会被清零，下一个 adapter 写进这一格时 `set_lora` 先清零再拷。

一批里不同 adapter 的数量不能超过 `max_loras`，这一条由调度器保证：`v1/core/sched/scheduler.py` 在调度等待队列时，如果已选中的请求用到的 adapter 已经有 `max_loras` 个、新请求的 adapter 又不在其中，就跳过这个请求。worker 一侧还有一道检查，超了抛 `RuntimeError`。磁盘、CPU、槽位三级之间逐步换入换出的例子见[《大模型推理系统揭秘（09）》的「槽位与 LRU」](/request-shapes-multi-lora-and-multimodal.html#3-槽位与-lruadapter-在-gpu-和-cpu-之间怎么换)。

### 4. 每一步的编号表

编号表从请求一路传到 kernel，经过三种编号：请求带来的 `lora_int_id`（正整数，0 表示不挂）、槽位号（0 到 `max_loras − 1`，-1 表示不挂）、kernel 里的组号。

```python title="vllm/v1/worker/gpu/lora_utils.py：LoraState.make_lora_inputs（v0.35.0，节选）"
def make_lora_inputs(self, req_ids, idx_mapping, num_scheduled_tokens, num_logits):
    lora_ids = self.lora_ids[idx_mapping]
    # One lm_head id per logits row: 1 + num_drafts rows per request
    # under spec decode.
    prompt_lora_mapping = tuple(lora_ids.repeat(num_logits))
    # !ref per-token
    token_lora_mapping = tuple(lora_ids.repeat(num_scheduled_tokens))
    active_lora_requests: set[LoRARequest] = self.get_activate_loras(req_ids)
    return prompt_lora_mapping, token_lora_mapping, active_lora_requests
```

**说明**：

- `LoraState.lora_ids` 是按请求槽位（这一批里第几个请求）存的 `lora_int_id`，请求加入时写入；每步按本步的请求顺序取出，再[按每个请求本步的 token 数展开](#per-token)，就是每个 token 的 adapter id。`prompt_lora_mapping` 按每个请求要出几行 logits 展开，给 `lm_head` 的 LoRA 用；
- `gpu/model_runner.py` 在准备好输入和 attention 元数据之后调它，接着调 `_set_active_loras`。这个函数构造 `LoRAMapping`（`is_prefill=True`），交给 worker 管理器的 `set_active_adapters`：先确保 adapter 都在槽位里，再 `set_adapter_mapping`；
- `set_adapter_mapping` 记住上一步的映射和槽位布局（`lora_index_to_id`），两者都没变就跳过；
- 变了才调 wrapper 的 `update_metadata`：`convert_mapping` 用 `lora_index_to_id` 建一张 id → 槽位号的字典，把每个 token 的 id 翻成槽位号，id 为 0 的翻成 -1，拷到 GPU 上的 `_token_lora_indices`；然后 `LoRAKernelMeta.prepare_tensors` 排序、计数（第四章第 4 节）。`prepare_tensors` 里要把「是否全为 -1」和「有几组」读回主机，`PunicaWrapperGPU.update_metadata` 外面套了 `gpu_sync_allowed()`，旁边的 TODO 写着「避免这里的 GPU 与 CPU 同步」：这一步每步有一次同步。

### 5. 与 CUDA Graph、编译的关系

CUDA Graph 把一次前向里的 kernel 启动连同参数（指针、grid 大小）录下来，回放时原样再来一遍。它对 LoRA 有三个要求，v0.35.0 各有对应的做法：

1. **每步变化的张量地址不能变**。`LoRAKernelMeta.make` 按 `max_num_batched_tokens` 和 `max_loras + 1` / `+ 2` 预先分配五个编号表张量，`prepare_tensors` 只往里拷数（`copy_`）；`PunicaWrapperBase` 的 `_token_lora_indices` 等也是预分配后原地写。槽位张量更是启动时就分配好，换 adapter 只是往里拷；
2. **grid 的大小在捕获时就固定了**。第三维默认按 `max_loras + 1` 开，不随本步的组数变，多出来的组在 kernel 里读到 -1 后返回。`cudagraph_specialize_lora` 默认 `True`，此时捕获两档：0（这一步没有任何 LoRA，图里不含 LoRA 的 kernel）和 `max_loras + 1`。再开 `specialize_active_lora`，档位变成 1、2、4、… 直到 `max_loras`，加上 `max_loras + 1`，每步把活跃组数向上取到最近的档位（`prepare_tensors` 里的 `bisect_left`），用对应的图；
3. **「这步有没有 LoRA」这类判断不能被编译器当成常数**。`LoRAKernelMeta` 的注释说明了做法：`torch.compile` 追踪时会把 Python 标量当成常数，不能处理依赖数据的控制流，也不追踪 `torch.ops` 算子内部；所以 `no_lora_flag_cpu` 和 `num_active_loras_cpu` 存成 CPU 上的单元素张量，在 `lora_shrink` / `lora_expand` 内部才 `.item()`。两个 kernel 都通过 `direct_register_custom_op` 注册成 `torch.ops.vllm.lora_shrink` / `lora_expand`，对编译器是不透明的一个节点，`mutates_args=["output_tensor"]` 告诉它会原地改输出。

不透明算子对 [Inductor](# "tip: torch.compile 的默认后端，把图里的算子融合并生成 kernel。") 融合的影响见[《算子的运行与排障》的「不透明算子的代价」](/operator-runtime-and-troubleshooting.html#六不透明算子的代价)；attention 后端面对的是同一组 CUDA Graph 约束，见[《attention 后端与 KV cache》的「CUDA Graph 对后端的约束」](/attention-backends-and-kv-cache-operators.html#8-cuda-graph-对后端的约束)。

### 6. 加一种 LoRA kernel

v0.35.0 里 LoRA kernel 没有候选表，也没有登记函数。要接一种新 kernel，看它属于哪种情况：

**1、新平台（或树外硬件插件）：写一个 `PunicaWrapper`。**

继承 `PunicaWrapperBase`，实现下面的方法，然后在自己的平台类里让 `get_punica_wrapper()` 返回这个类的全限定名：

| 方法 | 什么时候被调 | 要做什么 |
|---|---|---|
| `__init__(max_num_batched_tokens, max_batches, device, **kwargs)` | 构造 LoRA 管理器时一次；`kwargs` 里有 `lora_config` | 按最大尺寸预分配自己 kernel 要的元数据张量 |
| `update_metadata(mapping, lora_index_to_id, max_loras, vocab_size)` | 每步，映射或槽位布局变了时 | 基类已实现：调 `convert_mapping` 得到每个 token 的槽位号。要排序、分段等额外元数据就覆盖它，先调基类的 `_update_base_metadata` |
| `add_lora_linear(y, x, lora_a_stacked, lora_b_stacked, scale, output_slices, *, buffer=None, **kwargs)` | 每个带 LoRA 的线性层每次前向 | 按 `self.token_lora_indices` 给每行加上它的 adapter 的增量，原地改 `y`；`kwargs` 可能带 `add_inputs` |
| `add_shrink` / `add_expand` | 由 `add_lora_linear` 和部分层直接调 | 分开的两步，语义写在基类的文档字符串里 |
| `add_lora_embedding` | 嵌入层的 LoRA | 只有 expand：`y += x @ lora_b_stacked` |
| `add_lora_logits` | `lm_head` 的 LoRA | 用 `sampler_indices`（每行 logits 一个槽位号）做 shrink + expand |
| `apply_lora_full_linear` | 分类头整层替换的 adapter | 选中的行用 adapter 的整层权重和偏置 |
| `moe_lora_align_block_size`、`add_lora_fused_moe`、`add_lora_w13`、`add_lora_w2` | MoE 层 | 基类默认抛 `NotImplementedError`，不支持 MoE + LoRA 时可以不写 |

表：`PunicaWrapperBase` 要实现的方法（vLLM v0.35.0）

抽象方法是 `PunicaWrapperABC` 里的七个，`update_metadata` 基类已经实现，子类至少要写六个。`PunicaWrapperCPU` 是最小的完整例子：371 行，全部用 `ops/torch_ops/` 的原语实现。

**2、同一平台上换一个更快的 kernel：改 wrapper。**

CUDA 上 `PunicaWrapperGPU` 直接 import `lora_shrink` / `lora_expand`，没有选择层。新 kernel 要么改写这两个算子（保持签名和第四章第 4 节的编号表约定），要么在 `add_lora_linear` 里按条件分支，像 XPU 的 dense GEMM 分支那样。分支条件只能依赖主机上已知的东西（`token 数`、主机张量里的槽位号），并且要避开会被 CUDA Graph 捕获的批。

**3、让一种 MoE 专家实现支持 LoRA：混入 `LoRAExpertsMixin`。**

在专家类的基类列表里加上 `LoRAExpertsMixin`，在 `apply` 里读 `self._lora_context`，非空时在 w13 矩阵乘之后、激活之前调 `self.apply_w13_lora(...)`，在 w2 矩阵乘之后、加权求和之前调 `self.apply_w2_lora(...)`，第二次调用用第一次返回的排序索引。`TritonExperts.apply` 是参照。

## 七、测试与验收

### 1. 测试文件

v0.35.0 的 `tests/lora/` 下有 42 个文件。和本文的算子直接相关的：

| 测试文件 | 测什么 | 参考实现 |
|---|---|---|
| `test_punica_ops.py` | Triton `lora_shrink` / `lora_expand`：rank 1 到 256、1 到 3 片、1 到 128 个 adapter、上百种 hidden 尺寸；PyTorch `bgmv_*` 跳过 -1 行 | 逐 adapter 的矩阵乘循环（`_bgmv_shrink`、`_bgmv_expand`） |
| `test_punica_ops_fp8.py` | 三个 FP8 kernel | 同上 |
| `test_punica_xpu_ops.py` | XPU 的 `bgmv_*` | PyTorch 参考 |
| `test_lora_shrink_batch_invariant.py` | `split_k_reduction="kernel"` 下同一行的结果不随批的组成变 | 自身的不同批 |
| `test_layers.py` | 每种 `*WithLoRA` 层：随机 adapter 填进槽位，随机分配给各行，和「基座层 + 逐行 `x @ Aᵀ @ Bᵀ × s`」比；`reset_lora` 之后和基座层比；`requires_unquantized_input` 生效 | 逐请求循环 |
| `test_fused_moe_lora_kernel.py`、`test_moe_lora_align_sum.py` | MoE 的 LoRA kernel 与（槽位，专家）排序 | 逐对循环 |
| `test_lora_manager.py` | 层的替换、槽位分配、LRU 换出、映射变化后重建元数据 | 断言槽位表与类名 |
| `test_quant_model.py` | 量化基座（[AWQ](# "tip: Activation-aware Weight Quantization，按激活大小保护重要通道的 4 bit 权重量化。")、GPTQ 等）+ LoRA 端到端生成 | 期望的文本 |

表：vLLM v0.35.0 里 LoRA 算子相关的测试

### 2. 和谁比、容忍度

测 kernel 时参考实现都是**逐 adapter 的矩阵乘循环**，也就是第三章的按请求循环或按 adapter 分组。不和未用 LoRA 的模型比：kernel 的职责是把给定的 A、B 算对。

| 测试 | fp16 | bf16 | fp32 |
|---|---|---|---|
| kernel（`tests/lora/utils.py` 的 `assert_close`） | rtol = atol = 6e-2 | rtol = atol = 6e-2 | rtol = atol = 1e-2 |
| 层（`test_layers.py` 的 `TOLERANCES`） | rtol = atol = 5e-3 | rtol = 3e-2，atol = 2e-2 | rtol = atol = 5e-3 |
| MoE kernel（`test_fused_moe_lora_kernel.py`） | | atol = rtol = 1e-2 | |
| 批不变（`test_fused_moe_lora_kernel.py`、`test_lora_shrink_batch_invariant.py`） | | atol = rtol = 0 | |

表：LoRA 测试的容忍度（vLLM v0.35.0）

**说明**：

- kernel 测试覆盖的形状比层测试大得多（hidden 到十万量级、rank 到 256），容忍度也放得更宽；
- 第三章第 6 节在 bf16 下复现了层测试的比法：gather 版和按请求循环差 0.0156，在 `rtol = 3e-2`、`atol = 2e-2` 下通过；
- 「不挂」的行要单独验：`reset_lora` 之后或者映射全是 -1 时，LoRA 层的输出应和基座层一致。kernel 在 -1 的组里直接返回、不写输出，所以 expand 的输出缓冲区若没有初始化就会出错，dual stream 路径特意用 `torch.zeros` 而不是 `torch.empty` 分配（`base_linear.py` 的注释）；
- 批不变测试要求逐位相等，只在开了 `kernel` 归约或 `VLLM_BATCH_INVARIANT` 的路径上有意义：默认的原子加顺序不固定。

### 3. 确认用的是哪个实现

| 要确认什么 | 怎么看 |
|---|---|
| 用了哪个 wrapper | 启动日志里 `get_punica_wrapper` 打的一条 `Using PunicaWrapperGPU.`（或 CPU、XPU） |
| 有没有用调优过的分块 | 打了 `Using default LoRA kernel configs` 就是默认值；用了调优文件时打 `Using tuned LoRA kernel configs from …` |
| 哪些层挂上了 LoRA | 读层对象：`model.model.layers[0].self_attn.qkv_proj` 应是 `MergedQKVParallelLinearWithLoRA`；`target_modules` 没覆盖到的层还是基座类 |
| MoE 用了哪个 LoRA 专家实现 | 选到 TRT-LLM 时打 `Using TrtLlmBf16LoRAExperts Unquantized MoE LoRA backend`；其余看专家对象的类名 |
| 某个 adapter 在哪个槽位 | `LoRAModelManager.lora_index_to_id` |

表：确认 LoRA 实际走了哪个实现的手段（vLLM v0.35.0）

各类算子的确认手段放在一起比较，见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

## 八、本文小结

1. **LoRA 线性层算 $$y = xW + s \cdot (xA)B$$**：基座整批共用，A、B、s 每个请求不同，也可以不挂。计算量不到基座的 1%（Llama 3 8B、rank 16 时 0.60%），难处在每行乘的矩阵不同。
2. **它绑两样东西，分两次定**：adapter 的权重在启动时按 `max_loras` 个槽位、`max_lora_rank` 的宽度一次分配，adapter 用到时拷进空槽位；每步按这批请求的 adapter 建「行 → 槽位」编号表，kernel 照表取权重。
3. **槽位布局**：`lora_a_stacked` 每片 `[max_loras, 1, max_lora_rank, in]`，`lora_b_stacked` 每片 `[max_loras, 1, out, max_lora_rank]`；rank 小的补 0，缩放系数在加载时乘进 B；`qkv_proj` 三片、`gate_up_proj` 两片。
4. **四种算法**：按请求循环、按连续段（SGMV）、按 adapter 分组、每行取自己的（BGMV）。矩阵乘次数依次是请求数 × 2、段数 × 2、adapter 数 × 2、恒为 2 次批量矩阵乘；结果在容忍度内相等，不逐位相等。
5. **自己写的 Triton 版**：把「按 adapter 分组」放进一次启动。grid 按（M 块，N 块或 split-K 份，组）开，program 查组的槽位号、从行号表取原始行号，按行号读 `x`、从槽位读权重，不搬 `x`、不复制权重；四种掩码管组尾、`in`、`out` 不整除和 rank 补宽；和 float64 参考对拍。
6. **vLLM 在 CUDA、ROCm 上用两个 Triton kernel**：稳定排序得到按槽位排好的行号表，grid 第三维遍历组，每个线程块按行号从原矩阵取行，`x` 不搬动；prefill、decode 一套 kernel。shrink 沿 `in` 做 split-K、原子加进 float32 缓冲区，expand 沿 `out` 分块加回基座输出，两步之间要等 shrink 全部加完，所以分成两次启动。
7. **其他平台**：CPU 用 PyTorch 原语（sgmv 展开成 bgmv，最后是 `einsum`）；XPU 用外部包的 BGMV kernel，整批一个 adapter 且 token 数 × rank ≥ 8192 时改用两次 dense GEMM。
8. **MoE 层**：槽位多一维专家，LoRA 增量插在专家实现内部，w13 的在激活前、w2 的在加权求和前；专家类混入 `LoRAExpertsMixin` 才能和 LoRA 一起用。
9. **其他实现**：S-LoRA 让 adapter 和 KV cache 共用一个按页分配的池，按真实 rank 占页，kernel（MBGMM、MBGMV）按页表取权重；SGLang 默认的 `csgmv` 仍是固定槽位，但组再切成定长段、按真实 rank 屏蔽补 0 的列；FlashInfer v0.6.18 没有 SGMV kernel，`SegmentGEMMWrapper` 用 CUTLASS 的 grouped GEMM 做严格的按连续段矩阵乘。
10. **训练侧**：一个 adapter、没有路由，就是两次普通矩阵乘；基座冻结后 LoRA 让反向多存一份输入 `x`，Megatron-Bridge 可以在序列并行下反向时重新 gather；A、B 按基座的张量并行方式摆放，A 一侧只通信 `[T, r]`；TE 的算子融合把 LoRA 输出在矩阵乘里直接累加。
11. **接进 vLLM**：基座权重处理完后，`from_layer` 按类型把层换成 23 个 `*WithLoRA` 之一；层的前向是基座 `quant_method.apply` 加 `punica_wrapper.add_lora_linear`，基座是哪种低比特实现都可以；槽位由两层 LRU 管理，调度器保证一批不超过 `max_loras` 个 adapter。
12. **CUDA Graph 与编译**：编号表和槽位预分配、原地写，地址不变；grid 第三维默认固定为 `max_loras + 1`，按 0 和 `max_loras + 1` 两档捕获；「有没有 LoRA」「几组」存成 CPU 张量，在注册成自定义算子的 kernel 内部才读。
13. **加一种 kernel**：没有候选表。新平台写一个 `PunicaWrapperBase` 的子类（至少六个方法）并从平台类的 `get_punica_wrapper` 返回它；同平台换 kernel 要改 wrapper；MoE 专家混入 `LoRAExpertsMixin`。测试和逐 adapter 循环的参考比，bf16 层测试的容忍度是 `rtol = 3e-2`、`atol = 2e-2`。

**落地顺序**：

1. 定布局：固定槽位还是分页（第五章第 4 节）；每个槽位存 A 还是 Aᵀ、B 是否已乘 s、rank 补到多少、几片；
2. 用 PyTorch 写按请求循环的参考实现和一个 gather 版，在 CPU 上对上；
3. 写编号表的构造（排序、计数、起点），和 kernel 的取行逻辑一起用小例子手算核对；
4. 写 shrink、expand 两个 kernel（第三章第 7 节是最小的样子），先各自和参考比，再拼起来比；覆盖 rank 1 到最大、片数 1 到 3、有「不挂」的行和整批不挂、token 数不是块长的整数倍；
5. 写 `PunicaWrapper` 子类，从平台类返回它；所有每步变化的张量预分配、原地写；
6. 在真实模型上启动，看日志里的 wrapper 名，读层对象确认类型，用量化基座再跑一遍端到端。

配套代码：[`operator-development/lora/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/lora)，`lora_min.py` 是第三章第 1 到 6 节的槽位堆叠、四个版本、对数与矩阵乘计数，以及第四章第 4 节的编号表，只依赖 PyTorch，在笔记本的 CPU 上就能跑；`triton_lora_shrink_expand.py` 是第三章第 7 节的 Triton kernel 与对拍，要 `triton>=3.8`，有 NVIDIA GPU 时直接跑，没有 GPU 时用 `TRITON_INTERPRET=1` 在 CPU 上解释执行（慢，用例尺寸很小）。第四章讲的 vLLM、SGLang、FlashInfer、XPU 的 kernel 需要对应的 GPU，本文只读它们的源码，没有运行。

## 九、自测

1. 第二章的例子里，把 R2 改成挂 adapter 0，它的输出是多少？

   <details markdown="1"><summary>答案</summary>
   R2 的 $$x = (2, 0, 1, 1)$$。$$xA_0 = (2 + 1,\ 0 + 1) = (3, 1)$$，$$(xA_0)B_0 = 3 \times (1,0,1,0) + 1 \times (0,1,0,-1) = (3, 1, 3, -1)$$，乘 0.5 得 $$(1.5, 0.5, 1.5, -0.5)$$，加上基座 $$(3, 0, 1, 3)$$，输出 $$(4.5, 0.5, 2.5, 2.5)$$。
   </details>

2. `max_lora_rank = 64`，一个 rank 8 的 adapter 放进槽位后，shrink 的计算量是它本身 rank 的几倍？为什么结果不受影响？

   <details markdown="1"><summary>答案</summary>
   8 倍。kernel 按槽位的形状 `[64, in]` 算，后 56 行是 0，$$xA$$ 的后 56 个数都是 0；B 的后 56 列也是 0，乘上去贡献为 0，所以结果和 rank 8 时相同，只是多算了乘 0。
   </details>

3. 一批 6 个 token 的槽位号是 `[2, -1, 0, 2, 0, 0]`，`max_loras = 3`。按 `prepare_tensors` 的算法，`token_indices_sorted_by_lora_ids`、`active_lora_ids`、`num_tokens_per_lora`、`lora_token_start_loc` 各是什么？

   <details markdown="1"><summary>答案</summary>
   稳定排序：-1 的第 1 行在前，然后槽位 0 的第 2、4、5 行，最后槽位 2 的第 0、3 行，`[1, 2, 4, 5, 0, 3]`。`active_lora_ids` 是 `[-1, 0, 2, -1]`（长 `max_loras + 1`，尾部填 -1）；`num_tokens_per_lora` 是 `[1, 3, 2, 0]`；`lora_token_start_loc` 长 `max_loras + 2`，是 `[0, 1, 4, 6, 0]`。
   </details>

4. 一批 decode：32 个请求、每个 1 个 token，挂了 32 个不同的 adapter（`max_loras = 32`）。按请求循环、SGMV、按 adapter 分组、vLLM 的 Triton 实现，LoRA 部分各要启动几次矩阵乘或 kernel？

   <details markdown="1"><summary>答案</summary>
   按请求循环 64 次；SGMV 每个请求一段，也是 64 次（若写成一次启动遍历所有段则是 2 次）；按 adapter 分组 32 组 × 2 = 64 次；vLLM 的 Triton 实现 2 次（shrink、expand 各一次，grid 第三维默认开 33）。
   </details>

5. 为什么 vLLM 把 shrink 和 expand 分成两个 kernel，而不是一个 kernel 做完？shrink 的中间结果为什么用 float32？

   <details markdown="1"><summary>答案</summary>
   shrink 的求和维是 `in`（几千），为了填满 GPU 沿它做 split-K，各份由不同线程块算、用原子加累加进缓冲区；expand 要等完整的 $$xA$$，一个 kernel 里没法等所有线程块都加完，所以在全局内存的缓冲区处断开。float32 是因为各份要在缓冲区里原子累加（源码注释还引用了 Triton 的 issue 1387），缓冲区在 shrink 开始时清零。
   </details>

6. Llama 3 8B、`max_loras = 4`、`max_lora_rank = 32`、bf16，所有线性层挂 LoRA（不含嵌入和 `lm_head`），槽位一共占多少显存？

   <details markdown="1"><summary>答案</summary>
   rank 16 时一层每个槽位 1,310,720 个元素，rank 32 翻倍为 2,621,440 个，即 5 MiB；32 层 160 MiB；4 个槽位 640 MiB。和实际加载了几个 adapter 无关。
   </details>

7. 一个 GPTQ 4 bit 的 Llama 3 8B 开了 LoRA，`qkv_proj` 的前向依次调了哪些东西？LoRA 一侧读的是 4 bit 权重吗？

   <details markdown="1"><summary>答案</summary>
   `MergedQKVParallelLinearWithLoRA` 的前向先调基座层的 `quant_method.apply`（`AutoGPTQLinearMethod.apply`），再到选中的 kernel（如 Machete 或 Marlin）的 `apply_weights`，得到基座输出；然后调 `punica_wrapper.add_lora_linear`，用原始 bf16 激活和三片 A、B 做 shrink、expand，加到基座输出上。LoRA 一侧不读 4 bit 权重，只读 bf16 的 A、B。
   </details>

8. 开了 CUDA Graph、`cudagraph_specialize_lora` 默认、`specialize_active_lora` 关，`max_loras = 4`。一步里只有 1 个请求挂 adapter、其余不挂，Triton kernel 的 grid 第三维是多少？整批都不挂时呢？

   <details markdown="1"><summary>答案</summary>
   有 adapter 时用 `max_loras + 1 = 5` 那一档的图，第三维是 5：实际只有两组（-1 和那个槽位），另外三格读到 -1 直接返回。整批不挂时用 0 那一档的图，图里没有 LoRA 的 kernel。
   </details>

9. 第三章第 7 节的 Triton 版，6 个 token 的槽位号是 `[0, 0, 0, -1, 1, 0]`，`OUT = 96`，取默认的 `BLOCK_M = 16`、`BLOCK_N = 32`、`SPLIT_K = 2`。shrink 和 expand 的 grid 各是多少，各有几个 program 真正干活？为什么 shrink 写 `h` 要用原子加，expand 写 `y` 不用？

   <details markdown="1"><summary>答案</summary>
   组是 `[-1, 0, 1]`，3 组。shrink 的 grid 是 `(cdiv(6, 16), 2, 3) = (1, 2, 3)`，6 个 program，第 0 组（-1）的 2 个直接返回，干活的 4 个；expand 的 grid 是 `(1, cdiv(96, 32), 3) = (1, 3, 3)`，9 个 program，干活的 2 组 × 3 个 N 块 = 6 个。shrink 的两份 split-K 写的是 `h` 的同一批位置，各自只有部分和，要加起来，所以用原子加；expand 里每一行只属于一组、组内行号不重复、不同 N 块写不同的列，没有两个 program 写同一个位置。
   </details>

10. Llama 3 8B、bf16、`max_loras = 8`、`max_lora_rank = 64`，实际用到的 8 个 adapter 都是 rank 8。固定槽位的槽位区占多少显存？按 S-LoRA 的统一分页，这 8 个 adapter 占多少？

   <details markdown="1"><summary>答案</summary>
   rank 16 时一个槽位 80 MiB（32 层），rank 64 是 320 MiB，8 个槽位 2.5 GiB，启动时就分配，和实际 rank 无关。统一分页按真实 rank 占页：rank 8 的一个 adapter 40 MiB，8 个 320 MiB；差出来的约 2.2 GiB 在统一分页下可以给 KV cache。
   </details>

[^q0]: 绑两样：每个请求各自的 adapter 权重，和这一步每行该用哪个 adapter。前者在启动时按槽位分配：每个带 LoRA 的层构造时分配 `max_loras` 个槽位，每片按 `max_lora_rank` 留宽（`create_lora_weights`），adapter 第一次被用到时 `activate_adapter` 逐层 `set_lora` 拷进空槽位，rank 小的补 0、s 在加载时乘进 B；槽位满了按 LRU 换出。后者每步定：`make_lora_inputs` 把每个请求的 `lora_int_id` 按 token 数展开，`convert_mapping` 翻成槽位号（不挂为 -1），`LoRAKernelMeta.prepare_tensors` 排序、计数得到 kernel 的编号表。选哪种 kernel 只看平台，在构造 LoRA 管理器时定一次。详见[第二章](#二lora-线性层算什么)和[第六章](#六接进-vllm)。
[^q1]: 把所有 adapter 的 A、B 按槽位堆成 `[max_loras, ...]` 的大张量，每步把每行的槽位号做稳定排序，得到按槽位排好的行号表和每组的行数、起点；kernel 的 grid 第三维遍历组，每个线程块查出本组的槽位号，从行号表里取出本块的原始行号，按行号从 `x` 读行、从槽位读那一片权重、把结果按行号写回，`x` 不搬动。shrink 和 expand 各一次启动，无论这批有几个 adapter。另一种做法是 BGMV：每行按槽位号各自取权重做矩阵-向量乘，也是一次启动，但同一 adapter 的行重复读权重。详见[第三章](#三自己写四个-pytorch-版本与一个-triton-kernel)和[第四章](#四现有实现的做法)。
[^q2]: v0.35.0 没有 LoRA kernel 的候选表和登记函数。新平台要写一个 `PunicaWrapperBase` 的子类，实现 `add_shrink`、`add_expand`、`add_lora_embedding`、`add_lora_linear`、`add_lora_logits`、`apply_lora_full_linear` 六个方法（需要额外元数据时覆盖 `update_metadata`，支持 MoE 时再实现四个 MoE 方法），并在平台类的 `get_punica_wrapper()` 里返回它的全限定名；`get_punica_wrapper` 在构造 LoRA 管理器时按平台导入它，所有 `*WithLoRA` 层前向时调它的 `add_lora_linear`。同一平台上换 kernel 要改 wrapper 本身；MoE 专家实现要混入 `LoRAExpertsMixin`。每步变化的张量要预分配、原地写，判断要放在主机张量上，才能进 CUDA Graph 和编译图。详见[第六章](#六接进-vllm)的「加一种 LoRA kernel」。
