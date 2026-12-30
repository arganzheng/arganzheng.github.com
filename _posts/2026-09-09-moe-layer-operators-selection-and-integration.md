---
layout: post
series: operator-development
title: "算子开发（08）：MoE 层（下）：选择、调参与接入"
subtitle: "The MoE Layer, Part 2: Choosing an Expert Implementation, Per-Step Tuning and Integration"
date: 2026-09-09 12:00:00 +0800
tags: [Operator, Kernel, vLLM, MoE, Quantization, AI-Infra]
catalog: true
updated: 2026-12-24
---

> **更新 @2026-12-24**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。

[《MoE 层（上）：算什么、怎样分段、现有实现》](/moe-layer-operators-computation-and-implementations.html)讲了 MoE（Mixture of Experts，混合专家）层算什么、vLLM 把它拆成哪几段、现有的专家实现各怎么做。实现有十几种，一个部署只用其中一个。同一个 FP8 模型，在 H100 上只开张量并行时用 Triton 写的 `TritonExperts`；把专家分到多张卡上，就换成 [FlashInfer](# "tip: 一个 LLM 推理 kernel 库。它的 fused_moe 模块里有 CUTLASS 写的分组矩阵乘，也有来自 TensorRT-LLM 的整层 MoE kernel（vLLM 源码里称为 TRTLLM-Gen）。") 的 `FlashInferExperts`；搬到 B200 上，又换成 FlashInfer 里来自 TensorRT-LLM 的 `TrtLlmFp8ExpertsMonolithic`。

选中之后还没完：Triton 的 kernel 一次处理几行，要看这一步有多少个 token，每一步都得重新定。本文的核心问题是：

> **一个 MoE 层的「用哪个实现」是怎样拆成几次决定的，各在什么时候做？[^q0] 给定量化格式、GPU 型号和并行方式，自动选择会选中哪个专家实现，依据是什么？[^q1] 要给 vLLM 加一种专家计算的实现，要写哪个类、实现哪些方法、在哪里登记？[^q2]**

本文用到上篇的这几样东西：

- **四段**：一层分成路由、prepare、专家计算、finalize 四段。prepare 把 token 发到专家所在的卡，finalize 把结果收回来、加权求和，两段由同一个类实现（[「四段与两种接口」](/moe-layer-operators-computation-and-implementations.html#1-四段与两种接口)）；
- **两种接口**：专家段有 Modular（拿路由选好的 `topk_ids`、`topk_weights`）和 Monolithic（拿路由分数 `router_logits`，自己做路由）两种；
- **激活格式**：专家段收到的数据怎么摆，由跨卡通信方式决定，有三种。`Standard` 是一行一个 token，`PaddedStandard` 多留了一些无效行，`BatchedExperts` 是一个专家一格（[「激活格式：收到的数据怎么摆」](/moe-layer-operators-computation-and-implementations.html#2-激活格式收到的数据怎么摆)）；
- **现有的专家实现**：vLLM 自己的 Triton kernel 和 [Marlin](# "tip: 做「权重低比特、激活 16 bit」矩阵乘的 kernel，权重解包和矩阵乘在同一个 kernel 里。")，外部库 [DeepGEMM](# "tip: DeepSeek 开源的 FP8 矩阵乘库，kernel 在运行时按形状 JIT 编译。")、FlashInfer（[CUTLASS](# "tip: NVIDIA 的 C++ 模板库，用来组装 GEMM kernel。")、CuTe DSL、TRT-LLM 三类 kernel）、[Humming](# "tip: 一个外部的低比特矩阵乘 kernel 库（pip 包 humming-kernels），vLLM 用它跑量化权重的线性层和 MoE。")、AMD 的 [AITER](# "tip: AMD 的 ROCm 算子库。vLLM 在 MI300 一类 GPU 上用它的 MoE kernel，要设 VLLM_ROCM_USE_AITER=1 才启用。")（[「现有的专家实现」](/moe-layer-operators-computation-and-implementations.html#六现有的专家实现)）。

## 一、总览

本文按**决定发生的先后**组织：先看一个部署要做哪几次决定，再逐次展开，最后自己加一种实现。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：从构造时选专家实现，到每步定参数，再到自己加一种实现
flowchart TB
    subgraph GA["选择（第二至六章）"]
        direction TB
        C2["<b>两次决定（第二章）</b><br/>• 构造时定的，之后不能改<br/>• 每步定的，跟着 token 数走"]
        C3["<b>构造时：选出专家实现（第三章）</b><br/>• 候选排成一队，逐个问 14 项检查<br/>• 选中之后重排权重"]
        C4["<b>常见部署选到谁（第四章）</b><br/>• 六种格式 × H100、B200 × 并行方式<br/>• FP8 分块的判断过程"]
        C5["<b>每步：查分块参数（第五章）</b><br/>• 块取大取小的代价<br/>• 查表、默认值、什么时候不排序<br/>• CUDA Graph 下按录制的行数定"]
        C6["<b>共享专家和合并重叠（第六章）</b><br/>• 三种排法，每步选一种"]
        C2 -- "第一次决定" --> C3
        C3 -- "把规则代进具体部署" --> C4
        C4 -- "第二次决定" --> C5
        C5 -- "同样每步才定" --> C6
    end
    subgraph GB["落地（第七、八章）"]
        direction TB
        C7["<b>接进 vLLM（第七章）</b><br/>• 写一个专家类：先 PyTorch，再换 Triton<br/>• 在 oracle 里登记"]
        C8["<b>测试与验收（第八章）</b><br/>• 和逐专家循环的参考实现比<br/>• 确认线上用的是谁"]
        C7 -- "写完怎么验" --> C8
    end
    C6 -- "自己加一种" --> C7
    classDef decide fill:#e8f5e9,stroke:#2e7d32
    classDef land fill:#f3e5f5,stroke:#6a1b9a
    class C2,C3,C4,C5,C6 decide
    class C7,C8 land
```

**说明**：

- **选择 ① 两次决定**：一个真实部署从构造到每一步，各定下什么（[第二章](#二一个部署的两次决定)）。
- **选择 ② 构造时**：候选怎样逐个被问、为什么被拒，选中之后权重怎样重排（[第三章](#三构造时怎样选出专家实现)）。
- **选择 ③ 常见部署**：H100、B200 上六种量化格式各选到谁（[第四章](#四常见部署选到哪个专家实现)）。
- **选择 ④ 每步**：按 token 数定 kernel 一次处理几行、要不要排序（[第五章](#五每步按-token-数定分块参数)）。
- **选择 ⑤ 共享专家**：它每步和谁同时跑（[第六章](#六共享专家和跨卡合并怎样重叠)）。
- **落地 ① 接进 vLLM**：写一个专家类，登记进 oracle（[第七章](#七接进-vllm加一种专家实现)）。
- **落地 ② 测试与验收**：和谁比、怎样确认选中了它（[第八章](#八测试与验收)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一个部署的两次决定 | 本文的例子<br/>哪些定了不能改，哪些每步再定 |
| 三 | 构造时怎样选出专家实现 | 问第一个候选<br/>逐个被拒的例子<br/>14 项检查<br/>候选的先后<br/>手动指定与选不到时<br/>权重重排 |
| 四 | 常见部署选到谁 | 一张图<br/>FP8 分块的判断过程<br/>换成自己的部署 |
| 五 | 每步定分块参数 | 块大块小的代价<br/>和每个专家几行的关系<br/>查表<br/>什么时候不排序<br/>其他每步定的事<br/>CUDA Graph |
| 六 | 共享专家的重叠 | 三种排法<br/>怎样选<br/>「先发、晚点收」怎样做 |
| 七 | 接进 vLLM | 九个方法<br/>PyTorch 版<br/>Triton 版<br/>登记<br/>树外插件 |
| 八 | 测试与验收 | 组合测试<br/>容忍度<br/>确认选中了谁 |
| 九 | 本文小结 |  |
| 十 | 自测 | 8 道题 |
| 十一 | 附录 | 完整的候选顺序、调整依据、判断表等清单 |

表：本文的章节安排

## 二、一个部署的两次决定

### 1. 本文的例子

全文跟着一个部署走：**Qwen3-Next-80B-A3B 的 FP8 版，两张 H100，只开张量并行**。它的权重按 128 × 128 一块量化，每块共用一个 scale，下文叫「FP8 分块」。要数格子、对数值的地方，用上篇那个手算例子：R0 的 3 个 token（t0–t2）加 R1–R4 各 1 个（t3–t6），一共 7 个。

| 符号 | 含义 | 手算例子 | Qwen3-Next |
|---|---|---:|---:|
| M | 这一步进入这一层的 token 数 | 7 | 每步不同 |
| E | 专家数 | 4 | 512 |
| top_k | 每个 token 选几个专家 | 2 | 10 |
| K | 隐藏维度 | 2 | 2048 |
| N | 每张卡上的 FFN 中间维度 | 2 | 256（512 切给两张卡） |

表：本文两个例子的尺寸

一行指一个（token，专家）对：7 个 token 各选 2 个专家，就是 14 行，四个专家各分到 5、2、4、3 行。

### 2. 哪些定了不能改，哪些每步再定

![一个 MoE 层的几个决定各在什么时候做：构造模型时选专家实现，权重加载后重排权重，每一步按 token 数定块大小和要不要排序](/img/in-post/moe-layer-operators-selection-and-integration-two-decisions.svg)

**说明**：

- **构造时定的**：用哪个专家实现。这时权重还没加载，看的是量化格式、GPU 型号、并行方式，都是启动时就知道的；
- **为什么不能改**：不同的 kernel 要求权重按不同的顺序放。显存里只放得下一份权重，按谁的要求放好，就只有谁能用；
- **每步定的**：一块几行、要不要先排序。它们只影响这一次怎样算，不动权重，所以可以跟着 token 数变。

「块」是 GPU 一次处理的几行。Triton 的 kernel 把输入按固定的行数切块，一块只能有一个专家，不满的补空位，见上篇[「补齐到块大小」](/moe-layer-operators-computation-and-implementations.html#4-补齐到块大小)。

对应到源码，三个时间点各调用这些函数：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：选专家实现、转换权重、拼装 kernel 三个时间点
flowchart TB
    subgraph T1["构造模型时"]
        direction TB
        A["<b>quant_method.__init__</b><br/>• 调 select_*_moe_backend，传入层配置和两个量化键<br/>• 得到 (后端枚举值, 专家类)"]
        B["<b>maybe_roundup_sizes</b><br/>• 按选中的后端把隐藏维、中间维向上取整<br/>• create_weights 按取整后的尺寸分配参数"]
        A --> B
    end
    subgraph T2["权重加载之后"]
        direction TB
        C["<b>convert_to_*_kernel_format</b><br/>• 把权重换成选中的后端要的摆法"]
        D["<b>make_moe_kernel</b><br/>• maybe_make_prepare_finalize 构造 prepare/finalize<br/>• 检查激活格式，构造专家对象<br/>• 拼成 FusedMoEKernel"]
        E["<b>experts.process_weights_after_loading(layer)</b><br/>• 专家对象自己需要层上数据的收尾工作"]
        C --> D --> E
    end
    subgraph T3["每一步"]
        direction TB
        F["<b>moe_kernel.apply</b><br/>• prepare、专家计算、finalize"]
    end
    B -- "加载 checkpoint" --> C
    E --> F
```

## 三、构造时：怎样选出专家实现

### 1. 问第一个候选

vLLM 给每种量化格式准备了一张候选表，放在 `fused_moe/oracle/` 下（九个文件，见[附录](#1-按量化格式分的九个-oracle-文件)）。选择的办法很简单：按表里的先后逐个问「这个部署你能不能做」，第一个答应的就用它。

![两张 H100、只开张量并行：候选队首的 TritonExperts 六个问题都答应，后面的候选没有问到](/img/in-post/moe-layer-operators-selection-and-integration-first-candidate.svg)

例子里问第一个就选中了。问的循环在 `oracle/base.py`：

```python title="vllm/model_executor/layers/fused_moe/oracle/base.py：MoEKernelOracle.try_backend（v0.35.0，节选）"
rejected: list[Rejection] = []
act_quant_key = (
    self.activation_key if activation_key is _UNSET else activation_key
)
if kernel_classes is None:
    kernel_classes = self.backend_to_kernel_cls(backend)
# !ref tb-loop +13
for kernel_cls in kernel_classes:
    supported, reason = kernel_cls.is_supported_config(
        kernel_cls,
        self.moe_config,
        self.weight_key,
        act_quant_key,
        self.moe_config.activation_format,
    )
    if supported:
        return kernel_cls, rejected
    logger.debug_once(
        self.make_log_unsupported(backend, reason, backend_name=backend_name)
    )
    rejected.append((kernel_cls, reason))
return None, rejected
```

**说明**：

- [循环](#tb-loop)对每个专家类调 `is_supported_config`，传进去的是这一层的配置、权重和激活的量化格式、激活格式；
- 被拒的类连同理由记进 `rejected`，另外只打一条 debug 日志。要知道为什么没选中某个实现，得把日志级别调到 DEBUG；
- 一个候选可以对应几个专家类。例如 TRT-LLM 有 Monolithic 和 Modular 两个版本，先问前一个，不行再问后一个。

### 2. 逐个被拒的例子

同一个模型，把专家分到两张卡上，跨卡通信用 [DeepEP](# "tip: DeepSeek 开源的 MoE 跨卡分发与合并通信库，有 high-throughput、low-latency 等几种模式。") 的 low-latency 模式。它收到的数据是一个专家一格，即 `BatchedExperts`：

![换成 DeepEP low-latency 之后，前 10 个候选各卡在哪一项检查，第 11 个 BatchedDeepGemmExperts 才选中](/img/in-post/moe-layer-operators-selection-and-integration-rejected-chain.svg)

**说明**：

1. 队首换成了 `FlashInferExperts`：H100 上的 FP8 分块，专家分到多张卡时，源码把它提到最前。它前四项都过，但只会处理一行一个 token 的数据，卡在最后一项；
2. `TritonExperts`、`MarlinExperts` 等卡在同一项。多数实现只写了 `Standard` 或 `PaddedStandard` 的版本，`BatchedExperts` 只和它自己兼容；
3. AITER 只认 AMD 的卡，TRT-LLM 的两个类只认 B200 这一代，第一问就被拒。候选表不会先按机器筛干净，留给专家类自己回答；
4. Humming 有三个类，各对应一种矩阵乘。专家分到多张卡时它固定用 `grouped_contiguous`，另外两个类先自己拒绝；
5. `BatchedDeepGemmExperts` 全过，选中。它要求 DeepGEMM 能用；DeepGEMM 在运行时用 nvcc 编译 kernel，找不到 12.9 以上的 nvcc 就不能用，这时轮到下一个 `BatchedTritonExperts`。

把几个专家类的回答抄成一张表，这个过程在 CPU 上就能重演。每个类只写四样：认哪种卡、收不收这种量化、支持哪些通信方式、要什么摆法：

```python title="moe_select.py：把 FP8 分块格式的选择缩成一个小模型（节选 is_supported 与 priority）"
def is_supported(self, d):
    if not self.extra(d):
        return False, "preferred gemm type"
    if not self.device(d):
        return False, "current device"
    if not self.quant(d):
        return False, "quantization scheme"
    if not self.parallel(d):
        return False, "parallel config"
    # PaddedStandard 的 kernel 也能吃 Standard；BatchedExperts 只和自己兼容
    if not (self.fmt == d.fmt or (self.fmt == PADDED and d.fmt == STANDARD)):
        return False, "%s activation format" % d.fmt
    return True, None


def priority(d):
    order = list(CANDIDATES)
    if d.cc == 90:
        order.remove("HUMMING")                              # 9.0 上 Humming 排到 Marlin 前面
        order.insert(order.index("MARLIN"), "HUMMING")
        first = "FLASHINFER_CUTLASS" if d.ep_size > 1 else "TRITON"
        order.insert(0, order.pop(order.index(first)))       # 9.0 + FP8 分块：看有没有专家并行
    return order
```

```text title="moe_select.py 的输出（CPU；各专家类的声明抄自 vLLM v0.35.0，没有调用 vLLM）"
H100 × 2，张量并行 → TritonExperts
H100 × 2，加专家并行 → FlashInferExperts
H100 × 2，专家并行 + DeepEP low-latency → BatchedDeepGemmExperts
    拒绝 FlashInferExperts             batched_experts activation format
    拒绝 AiterExperts                  current device
    拒绝 TrtLlmFp8ExpertsMonolithic    current device
    拒绝 TrtLlmFp8ExpertsModular       current device
    拒绝 TritonOrDeepGemmExperts       batched_experts activation format
    拒绝 TritonExperts                 batched_experts activation format
    拒绝 BatchedHummingGroupedExperts  preferred gemm type
    拒绝 HummingGroupedExperts         batched_experts activation format
    拒绝 HummingIndexedExperts         preferred gemm type
    拒绝 MarlinExperts                 batched_experts activation format
B200 × 2，张量并行 → TrtLlmFp8ExpertsMonolithic
    拒绝 AiterExperts                  current device
B200 × 2，专家并行 + NVLink one-sided → TrtLlmFp8ExpertsModular
    拒绝 AiterExperts                  current device
    拒绝 TrtLlmFp8ExpertsMonolithic    parallel config
B200 × 2，专家并行 + DeepEP high-throughput → TritonOrDeepGemmExperts
    拒绝 AiterExperts                  current device
    拒绝 TrtLlmFp8ExpertsMonolithic    parallel config
    拒绝 TrtLlmFp8ExpertsModular       parallel config
    拒绝 FlashInferExperts             quantization scheme
```

B200 上张量并行时，第二个就选中了；加了专家并行，TRT-LLM 的 Monolithic 版被拒，换成 Modular 版。原因是 Monolithic 版自己做路由，只看得到本卡的 token，token 一旦要发到别的卡上，它就做不了。

### 3. 14 项检查

真实的 `is_supported_config` 问 14 项，归起来是四件事：

![is_supported_config 的 14 项检查归成四组：哪种卡 1 项，什么模型 8 项，怎样分到多张卡 2 项，开了什么选项 3 项](/img/in-post/moe-layer-operators-selection-and-integration-fourteen-checks.svg)

**说明**：

- 常见部署的结果基本由四项决定：1（卡）、4（量化）、5（并行）、11（摆法）。其余的多数专家类都会通过；
- 第 14 项管的是「照不照做激活量化」。Marlin 这类 kernel 只量化权重，激活按 16 bit 算；checkpoint 要求激活也量化时，默认只警告、照样选它，设了 `VLLM_STRICT_QUANT_SCHEME=1` 才拒绝；
- 专家类可以再加自己的检查：`TritonExperts` 要求专家数向上取整到 32 的倍数之后小于 1024，TRT-LLM 的类要求不超过 2048，Humming 的类检查矩阵乘方式。

每一项对应哪个方法、报什么理由，见[附录](#3-14-项检查对应的方法)。

### 4. 候选的先后是怎样排的

先后决定了几个都能做时用谁。基础的顺序写死在各 oracle 文件里，排表的函数再按机器和配置把某几个往前或往后挪。FP8 的基础顺序和两处调整：

```python title="vllm/model_executor/layers/fused_moe/oracle/fp8.py：_get_priority_backends（v0.35.0，节选）"
_AVAILABLE_BACKENDS = [
    Fp8MoeBackend.AITER,
    Fp8MoeBackend.FLASHINFER_TRTLLM,
    Fp8MoeBackend.FLASHINFER_CUTLASS,
    Fp8MoeBackend.DEEPGEMM,
    Fp8MoeBackend.VLLM_CUTLASS,
    Fp8MoeBackend.TRITON,
    Fp8MoeBackend.MARLIN,
    Fp8MoeBackend.HUMMING,
    Fp8MoeBackend.BATCHED_DEEPGEMM,
    ...
]
# !ref prio-humming
_AVAILABLE_BACKENDS = prioritize_humming(_AVAILABLE_BACKENDS)

# On Hopper for Block Fp8, prefer Triton for TP and FI CUTLASS for EP.
if (
    current_platform.is_cuda()
    and current_platform.is_device_capability(90)
    and activation_key == kFp8Dynamic128Sym
    and weight_key == kFp8Static128BlockSym
):
    # !ref prio-hopper +3
    if moe_config.moe_parallel_config.ep_size > 1:
        _move_to_front(_AVAILABLE_BACKENDS, Fp8MoeBackend.FLASHINFER_CUTLASS)
    else:
        _move_to_front(_AVAILABLE_BACKENDS, Fp8MoeBackend.TRITON)
```

**说明**：

- [Humming](#prio-humming)：只在 H100 这一代（compute capability 9.0）挪到 Marlin 前面；
- [H100 上的 FP8 分块](#prio-hopper)：专家分到多张卡时把 FlashInfer CUTLASS 提到最前，否则把 Triton 提到最前。

这些调整有的写了原因，有的没写：

| 调整 | 源码写的原因 |
|---|---|
| H100 上不量化：FlashInfer 的 CuTe DSL 提到最前，它另外两个往后挪 | 另外两个在 H100 上比 Triton 慢 |
| B200 + DeepEP v2 + FP8 分块：TRT-LLM 提到最前 | 收到的数据里有大片无效行，TRT-LLM 能整块跳过，别的实现照算 |
| H100 上 FP8 分块：看有没有专家并行 | 只写了偏好（prefer），没有写原因，也没有附测量数据 |
| 同一个 TRT-LLM，Monolithic 版排在 Modular 版前面 | 只写了偏好；从接口看，它连路由一起做，少启动一次 kernel、少读写两个中间张量 |

表：候选顺序的四处调整和源码里写的原因

其他量化格式的完整顺序见[附录](#4-各格式的候选顺序)，每一处调整的源码注释见[附录](#6-候选顺序调整的依据)。

### 5. 手动指定与选不到时

`--moe-backend` 指定一个后端，例如 `--moe-backend triton`。它和自动选择的差别在失败时：

| | 自动选择（默认） | 手动指定 |
|---|---|---|
| 问谁 | 整张候选表 | 只问指定的那个 |
| 被拒之后 | 问下一个 | 直接报错，不退回自动选择 |
| 全都不行 | 报 `NotImplementedError` | — |
| 拒绝的理由 | 多数在 debug 日志里 | 在错误消息里 |

表：自动选择与手动指定的差别

**说明**：

- 名字要是这种量化格式里有的。对不量化的模型写 `--moe-backend deep_gemm` 会报错，因为 DeepGEMM 只做 FP8；
- 有四个名字例外：`humming`、`marlin`、`rdna3`、`rdna3_int4_int8` 只做量化模型，用在不量化的层上不报错，按自动选择处理。量化模型里也常有几层没量化，不该因为它们整个模型起不来；
- 激活格式是 `BatchedExperts` 时，名字自动换成对应的 batched 版，例如 FP8 的 `triton` 换成 `BatchedTritonExperts`。

各格式选不到时的报错见[附录](#8-自动选择失败时的报错)。选择机制的几种设计（有序表首个命中、全部求值取最高、静默回退与报错）之间的比较，见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

### 6. 选中之后：权重按它的要求重排

FFN 的第一组权重有两半：gate 和 up。不同的 kernel 要它们按不同的顺序放：

![不量化时三种实现要的权重摆法：Triton 原样，FlashInfer CUTLASS 前后两半对调，FlashInfer CuTe DSL 把 up 和 gate 交错](/img/in-post/moe-layer-operators-selection-and-integration-weight-layouts.svg)

**说明**：

- Triton 原样用。FlashInfer CUTLASS 要 up 在前、gate 在后。CuTe DSL 要每 32 行交错，kernel 收尾时一个线程就能同时拿到配对的 up 和 gate；
- 重排在权重加载之后做一次。拿错 kernel 去读，不会报错，但会把 gate 当成 up，算出来全是错的，所以选定之后不能再换；
- 有的 kernel 还要求中间维度是 32 或 128 的倍数，这要在分配权重之前就补齐，所以选择必须更早，放在构造模型时。

FP8 的重排写在专家类自己的静态方法 `prepare_fp8_weights` 里，选中谁就调谁的。全部后端的转换见[附录](#9-各后端对专家权重的转换)。

## 四、常见部署选到哪个专家实现

### 1. 六种格式 × 两种 GPU × 两种并行

把第三章的规则代进常见部署，结果是：

![六种量化格式在 H100、B200 上，张量并行与专家并行时各选到哪种实现，颜色是 kernel 的来源](/img/in-post/moe-layer-operators-selection-and-integration-who-gets-picked.svg)

**说明**：

- **B200 上基本是 TRT-LLM**。它的几个类只认这一代，又排在候选表前面。W4A16 除外：TRT-LLM 只接受 32 个一组的 INT4，常见的 128 个一组用不了，落到 Marlin；
- **换并行方式会换类**。同是 TRT-LLM，只开张量并行用 Monolithic 版，token 要发到别的卡就用 Modular 版。按张量量化的 FP8 没有 Modular 版，换成了 FlashInfer CUTLASS；
- **H100 上各格式不一样**。TRT-LLM 不支持它，每种格式各有合适的实现；
- **H100 上的 NVFP4 没有照要求算**。checkpoint 要求权重和激活都是 4 bit，但没有哪个实现能在 H100 上做激活的那一半，选中的 Humming 只用了 4 bit 的权重，激活仍是 16 bit。启动日志里有一条警告；
- **AMD 的卡不在图里**：MI300X 上默认几乎都落到 Triton，设了 `VLLM_ROCM_USE_AITER=1` 才用 AITER。

这张图是按 v0.35.0 的源码推出来的，没有在这些卡上实际跑过。带依据的完整表格（含 MI300X、指定通信方式的情形）见[附录](#7-完整的判断表)。

### 2. FP8 分块格式的判断过程

FP8 分块随 GPU 和并行方式变化最多。H100 上的判断过程：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：FP8 分块格式在 H100 上自动选择的判断过程
flowchart TB
    H{"专家分到多张卡了吗？"}
    HT["<b>TritonExperts</b><br/>• Triton 被提到最前"]
    HF{"收到的数据是一个专家一格吗？"}
    HFI["<b>FlashInferExperts</b><br/>• FlashInfer CUTLASS 被提到最前"]
    BB["<b>BatchedDeepGemmExperts</b><br/>• 备选 BatchedTritonExperts"]
    H -- "没有（ep_size = 1）" --> HT
    H -- "分了" --> HF
    HF -- "不是" --> HFI
    HF -- "是（如 DeepEP low-latency）" --> BB
```

B200 上的判断过程：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "nodeSpacing": 16}}}%%
%% 图：FP8 分块格式在 B200 上自动选择的判断过程
flowchart TB
    BF{"收到的数据是一个专家一格吗？"}
    BB["<b>BatchedDeepGemmExperts</b><br/>• 备选 BatchedTritonExperts"]
    BA{"跨卡通信用什么？"}
    BM["<b>TrtLlmFp8ExpertsMonolithic</b><br/>• 路由也在 kernel 里做"]
    BMod["<b>TrtLlmFp8ExpertsModular</b><br/>• 路由由 vLLM 做"]
    BX["<b>TritonOrDeepGemmExperts</b><br/>• 备选 TritonExperts"]
    BF -- "是" --> BB
    BF -- "不是" --> BA
    BA -- "不用，或 allgather" --> BM
    BA -- "NVLink、DeepEP v2" --> BMod
    BA -- "DeepEP high-throughput" --> BX
```

**说明**：

- H100 先看专家有没有分到多张卡，这就是上一章那处调整；分到多张卡之后，再看通信方式给的是哪种摆法；
- B200 不看专家分没分，只看数据的摆法和通信方式。TRT-LLM 的两个版本都不接受 DeepEP high-throughput，所以落到后面的 `TritonOrDeepGemmExperts`；
- 图里的「备选」是 DeepGEMM 不能用时选到的类；
- MI300X 上只看一个开关：默认 `TritonExperts`，设了 `VLLM_ROCM_USE_AITER=1` 是 `AiterFp8BlockExperts`。

### 3. 换成自己的部署

oracle 不认识「H100、8 卡、DeepSeek-V3」这种说法，要先换算成它读的几样东西。并行方式的换算最容易弄错：

| 写法 | `ep_size` | `use_all2all_kernels` | `--all2all-backend auto` 解析成 | 激活格式 |
|---|---|---|---|---|
| TP：只开张量并行 | 1 | 否 | 不用 | Standard |
| TP + EP：张量并行加 `--enable-expert-parallel`，数据并行为 1 | TP 的大小 | 否 | 不用 | Standard |
| DP + EP：数据并行大于 1，加 `--enable-expert-parallel` | DP × TP | 是 | H100：`allgather_reducescatter`<br/>单机 x86 HGX B200：`flashinfer_nvlink_one_sided` | Standard |
| DP + EP，`--all2all-backend deepep_low_latency` | DP × TP | 是 | 不解析，按指定的 | BatchedExperts |

表：四种并行写法换算成的 MoE 并行配置（vLLM v0.35.0）

**说明**：

- 看专家有没有分到多张卡，看的是 `ep_size`，不是卡数。两张卡只开张量并行时，每张卡上都有全部专家、各拿一半中间维，`ep_size` 是 1；
- 只加 `--enable-expert-parallel`、数据并行仍是 1 时，每张卡本来就有同样的全部 token，不用专门的通信 kernel（`use_all2all_kernels` 为假），数据仍是 `Standard`；
- `auto` 只在两种机器上解析成 `flashinfer_nvlink_one_sided`：GB200 一类的 ARM 机柜，或整个部署在一台 x86 [HGX](# "tip: NVIDIA 的 8 卡服务器平台，卡间用 NVLink 互连。") B200 / B300 上，而且装的 FlashInfer 带这种通信。其余都是 `allgather_reducescatter`。

另外两样是：GPU 型号换成 compute capability（H100、H200 是 9.0，B200 是 10.0），checkpoint 的格式换成一对量化键（见[附录](#5-六种格式传给-oracle-的键)）。三样齐了，照第三章的办法从前往后问一遍，就能推出结果。

## 五、每步：按 token 数定分块参数

### 1. 块取大取小，各付什么代价

`TritonExperts` 选定之后，它的 kernel 还有一组参数没定，最重要的是 `BLOCK_SIZE_M`：一块几行。一块只能有一个专家，不满的补空位。同样 14 行，块越大空位越多：

![同样 14 行有效数据，块取 4、16、64、128 行时分别占 20、64、256、512 行](/img/in-post/moe-layer-operators-selection-and-integration-block-padding.svg){: style="max-height: 440px"}

**说明**：

- **块太大**：空位白占。块取 128 时 512 行里只有 14 行是真的；
- **块太小**：权重重复读。一个 kernel 实例处理一块，每块都要从显存把这个专家的权重读一遍。e0 有 5 行，块取 4 就要读两遍；
- 所以合适的大小，是让一个专家的行刚好装满一两块。

### 2. 合适的大小跟着「每个专家几行」走

每个专家几行，平均是 M × top_k ÷ E。同样 1024 个 token，两个模型差了十几倍：

![同样 1024 个 token：Qwen3-Next 平均每个专家 20 行，块取 32；Mixtral-8x7B 平均 256 行，块取 128](/img/in-post/moe-layer-operators-selection-and-integration-rows-per-expert.svg)

**说明**：

- Qwen3-Next 有 512 个专家，一个专家平均只有 20 行，块取 32；Mixtral 只有 8 个专家，一个平均 256 行，块取 128；
- 两个数都是 vLLM 自带的调优文件里的，不是算出来的：给每种（专家数、中间维、GPU、量化格式）实际试跑，挑最快的存成一份 JSON，放在 `fused_moe/configs/` 下，共 369 个。

例子用的那一份，文件名把条件全写出来了：

```text title="调优文件的文件名（vllm/model_executor/layers/fused_moe/configs/）"
E=512,N=256,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8,block_shape=[128,128].json
```

N 是每张卡上的中间维。Qwen3-Next 是 512，切给两张卡是 256。如果只用一张卡，N 是 512，v0.35.0 里没有「H100 + FP8 分块」的这一份，就要用下面说的默认值。

### 3. 每步怎样查表

文件里只存了 18 种 token 数，每种一组参数。这一步的 token 数不在里面时，取最近的那个：

![300 个 token 查表：最近的键是 256，块取 16 行；没有调优文件时默认取 64 行](/img/in-post/moe-layer-operators-selection-and-integration-lookup.svg)

**说明**：

- 有文件时取 16，没有文件时默认取 64。平均不到 6 行的专家用 64 行的块，计算量是 4 倍。默认值只看 token 数，不看专家数，专家多的模型容易取大；
- 每组参数还有列方向和内维方向的块大小、一次启动用几个 [warp](# "tip: GPU 上一起执行同一条指令的 32 个线程。") 等，一起查出来，一起用；
- 没有文件不报错，只有一条警告：`Using default MoE config. Performance might be sub-optimal!`。看到它，说明这台机器上这个模型没有调优过。

源码是两个函数：

```python title="vllm/model_executor/layers/fused_moe/fused_moe.py：try_get_optimal_moe_config 与 _get_configured_moe_config（v0.35.0，节选）"
def _get_configured_moe_config(
    w2_shape: tuple[int, ...],
    dtype: str | None,
    M: int,
    block_shape: list[int] | None = None,
) -> dict[str, int] | None:
    """Config from an override or a tuned file, or None if neither applies."""
    from vllm.model_executor.layers.fused_moe import get_config

    # !ref cfg-override +2
    override_config = get_config()
    if override_config:
        return override_config

    E, N = _moe_config_shape(w2_shape, dtype)
    block_n = block_shape[0] if block_shape else 0
    block_k = block_shape[1] if block_shape else 0
    # !ref cfg-file
    configs = get_moe_configs(E, N, dtype, block_n, block_k)
    if configs:
        # Pick the config tuned for the closest batch size
        # !ref cfg-closest
        return configs[min(configs.keys(), key=lambda x: abs(x - M))]
    return None


def try_get_optimal_moe_config(
    w1_shape: tuple[int, ...],
    w2_shape: tuple[int, ...],
    top_k: int,
    dtype: str | None,
    M: int,
    block_shape: list[int] | None = None,
) -> dict[str, int]:
    config = _get_configured_moe_config(w2_shape, dtype, M, block_shape)
    if config is None:
        E, N = _moe_config_shape(w2_shape, dtype)
        # !ref cfg-default
        config = get_default_config(M, E, N, w1_shape[2], top_k, dtype, block_shape)
    return config
```

**说明**：

- [覆盖值](#cfg-override)：调优脚本用它强制试每一组候选参数，平时是空的；
- [读文件](#cfg-file)：先找环境变量 `VLLM_TUNED_CONFIG_FOLDER` 指的目录，再找自带的 `configs/`。整份读进来缓存住，不会每步读盘；
- [取最近的键](#cfg-closest)：两个键一样近时，`min` 取先遇到的，也就是较小的那个；
- [默认值](#cfg-default)：按 token 数分段，规则见[附录](#10-默认的分块参数)。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：每步按 token 数 M 取分块参数的查找顺序
flowchart TB
    S["<b>TritonExperts.apply</b><br/>• 本步 token 数 M<br/>• 权重形状给出 E、N"]
    A{"override_config 设了配置？"}
    B{"用户目录或 configs/ 下有对应文件？"}
    C["<b>取最近的键</b><br/>• 文件里是若干个 M 的配置<br/>• 取与本步 M 差得最少的那个"]
    D["<b>get_default_config</b><br/>• 按 M 分段的经验值<br/>• 打一条警告"]
    R["<b>config 字典</b><br/>• BLOCK_SIZE_M 交给 moe_align_block_size<br/>• 整个字典作为 Triton kernel 的编译期常量"]
    S --> A
    A -- "是" --> R
    A -- "否" --> B
    B -- "有" --> C --> R
    B -- "没有" --> D --> R
```

用配套脚本查几个数：

```python title="moe_modular.py：查表与默认值（TUNED 是上面那份文件的 18 个键）"
def tuned_block_m(num_tokens, tuned=TUNED):
    """try_get_optimal_moe_config 的查表：取最近的键。返回 (键, BLOCK_SIZE_M)。"""
    key = min(tuned, key=lambda m: abs(m - num_tokens))
    return key, tuned[key]["BLOCK_SIZE_M"]


def default_block_m(num_tokens):
    """没有调优文件时 get_default_config 对 FP8 分块格式给的值。"""
    return 16 if num_tokens <= 64 else 64
```

```text title="moe_modular.py 的输出（PyTorch 2.2.2，CPU；节选第 4 段）"
M =    7：调优文件取键    8，BLOCK_SIZE_M = 16；没有文件时默认 16
M =  300：调优文件取键  256，BLOCK_SIZE_M = 16；没有文件时默认 64
M = 1024：调优文件取键 1024，BLOCK_SIZE_M = 32；没有文件时默认 64
M = 5000：调优文件取键 4096，BLOCK_SIZE_M = 64；没有文件时默认 64
```

### 4. 什么时候连排序都省了

排序是为了把同一个专家的行凑到一块，权重只读一遍。行数很少、专家很多时，几乎没有两行选中同一个专家，排序就白做了：

![手算例子的 14 行分给 4 个专家，要排序；Qwen3-Next 上 7 个 token 的 70 行散在 512 个专家里，不排序](/img/in-post/moe-layer-operators-selection-and-integration-skip-sorting.svg)

**说明**：

- 判断写在 `_prepare_expert_assignment` 里：`num_tokens * top_k * 4 <= 专家总数`，另外要求专家没有分到多张卡、权重在显存里；
- 成立时跳过排序，每行单独占一块。Qwen3-Next 上，一步不超过 12 个 token 时走这条路，正好是低并发 decode 的情形；
- 每行占一块，空位很多，但省掉了排序，而且本来就凑不满。

### 5. 其他每步才定的事

还有几件事也看这一步的 token 数，写在各专家类的 `apply` 里：

- **DeepGEMM 还是 Triton**：`TritonOrDeepGemmExperts` 里装着两个实现，token 数够多、尺寸对齐时用 DeepGEMM，否则用 Triton。它能每步切换，是因为两个实现读的是同一份权重、同一种摆法；
- **CUTLASS 的 swap-AB**：重排后的行数不超过 64 时，换一种矩阵乘的摆法；
- **Marlin 的块大小**：不查文件，按平均每个专家的行数算（上篇[「`MarlinExperts`：只量化权重」](/moe-layer-operators-computation-and-implementations.html#6-marlinexperts只量化权重)）。

它们都没有越过同一条线：**不改权重的摆法，不改收到的数据的摆法**。越过了，就只能在构造时定。

### 6. 录进 CUDA Graph 之后

[CUDA Graph](# "tip: CUDA 的一种执行方式：把一串 kernel 启动录下来，之后一次提交整串重放，省掉每次启动的 CPU 开销。") 重放时不执行 Python（[《GPU 执行：如何让每个 Token 算得更快？》的「先录一遍，之后一次重放」一节](/gpu-execution-kernels-and-graphs.html#2-办法先录一遍之后一次重放)）。查表和「要不要排序」都是 Python 写的，只在录的那一次执行。vLLM 预先录好几种行数，每步补到最近的一种：

![这一步 7 个 token 补到 8 行：补的那行专家编号是 −1，不进专家；块大小和 kernel 按 8 个 token 录死](/img/in-post/moe-layer-operators-selection-and-integration-cudagraph-padding.svg)

**说明**：

- 「每步查一次」在录过的行数上，变成「每种行数查一次」。这里按 8 个 token 查，不是 7；
- 补出来的行不该算。路由器把它的专家编号写成 −1，排序时丢掉。由 `VLLM_MOE_SKIP_PADDING` 控制，默认开；
- 每个专家分到几行，每步都不同，但不影响重放：行数和下标存在显存里，kernel 运行时现读。录死的只有启动哪个 kernel、缓冲区多大。

调优文件怎样生成、过期了谁会发现，见《算子工程》系列的《调优配置与性能回归》。

## 六、共享专家和跨卡合并怎样重叠

### 1. 三种排法

有些模型在被选中的专家之外还有一个**共享专家**（shared expert）：一个普通的 FFN，每个 token 都要算，结果和选中专家的结果相加。DeepSeek 系列和 Qwen3-Next 都有。它不等路由的结果，所以可以找一段别的工作和它同时跑：

![共享专家的三种执行顺序：先单独算完；在辅助 stream 上和路由、专家计算同时算；在等跨卡合并时算](/img/in-post/moe-layer-operators-selection-and-integration-shared-overlap.svg)

[stream](# "tip: CUDA 里的一条命令队列：同一条里的 kernel 按顺序执行，不同的可以同时执行。") 是 GPU 的命令队列，同一条里的 kernel 依次执行，不同的可以同时跑。② 是两份计算挤在一张卡上，token 多了会互相抢，所以限制 token 数；③ 重叠的是计算和传输，各用各的硬件，更划算。

### 2. 每步怎样选

`SharedExperts._determine_shared_experts_order` 每步按这个次序判断：

```python title="vllm/model_executor/layers/fused_moe/runner/shared_experts.py：_determine_shared_experts_order（v0.35.0）"
if self._disable_shared_experts_overlap:
    return SharedExpertsOrder.NO_OVERLAP

# !ref se-mk
if self._mk_can_overlap_shared_experts():
    return SharedExpertsOrder.MK_INTERNAL_OVERLAPPED

# !ref se-aux +5
should_run_shared_in_aux_stream = (
    current_platform.is_cuda_alike()
    and self._stream is not None
    and hidden_states.shape[0]
    <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
)

if should_run_shared_in_aux_stream:
    return SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
else:
    return SharedExpertsOrder.NO_OVERLAP
```

**说明**：

- [先看 ③](#se-mk)：通信库支持「先发出去、晚点再收」就用它。支持的有 DeepEP 的三种模式、NIXL、Mooncake；
- [再看 ②](#se-aux)：有辅助 stream，而且这一步的 token 不超过 256 个（`VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`）；
- 本文的例子只开张量并行，不用跨卡分发，③ 用不上。7 个 token 的那一步用 ②，1024 个 token 的那一步用 ①；
- 有些情况直接关掉重叠：LoRA 开了 `fully_sharded_loras`、共享专家按序列切分、用 FlashInfer NVLink two-sided 通信，以及开了 [EPLB](# "tip: expert parallel load balancing，专家并行负载均衡：把热门专家多放几份副本，路由时把逻辑专家编号映射成物理副本编号。") 而通信方式不是 `allgather_reducescatter`、`deepep_v2`、`flashinfer_nvlink_one_sided` 之一。

### 3. 「先发出去、晚点再收」怎样做

排法 ③ 写在 finalize 段里：

```python title="vllm/model_executor/layers/fused_moe/modular_kernel.py：FusedMoEKernelModularImpl._finalize（v0.35.0，节选）"
if not self.prepare_finalize.supports_async():
    self.prepare_finalize.finalize(
        output,
        fused_out,
        topk_weights,
        topk_ids,
        apply_router_weight_on_input,
        self.fused_experts.finalize_weight_and_reduce_impl(),
    )
else:
    # !ref fin-async +7
    finalize_ret = self.prepare_finalize.finalize_async(
        output,
        fused_out,
        topk_weights,
        topk_ids,
        apply_router_weight_on_input,
        self.fused_experts.finalize_weight_and_reduce_impl(),
    )
    # !ref fin-shared
    self._maybe_apply_shared_experts(shared_experts, shared_experts_input)

    hook, receiver = (
        finalize_ret
        if isinstance(finalize_ret, tuple)
        else (None, finalize_ret)
    )

    if hook is not None:
        if dbo_enabled():
            dbo_register_recv_hook(hook)
            dbo_yield()
        else:
            # !ref fin-hook
            hook()

    # !ref fin-recv
    receiver()

return output
```

**说明**：

- [发起合并](#fin-async)：`finalize_async` 把各卡算好的结果往回发，不等到齐就返回；
- [算共享专家](#fin-shared)：这时结果还在路上，正好算它；
- [等接收](#fin-hook)、[收尾](#fin-recv)：调完这两个，`output` 里才是合并好的结果；
- `dbo_enabled()` 那一支是 DBO（dual batch overlap，把一个 batch 拆成两半，一半算的时候另一半等通信），不开就走 `else`。

DeepEP 的两种模式做法不同：

| | high-throughput | low-latency |
|---|---|---|
| 怎样「晚点再收」 | 合并跑在 DeepEP 自己的通信 stream 上，返回一个 event，收尾时等它 | 只发出 [RDMA](# "tip: remote direct memory access，网卡直接读写另一台机器的内存或显存，不经过对端的 CPU。") 请求就返回，调 `hook` 才真正接收 |
| 几条 stream | 两条：计算、通信 | 一条：发、共享专家、收，依次排队 |
| 和共享专家重叠的 | 通信 stream 上的合并 | 网卡上的传输 |

表：DeepEP 两种模式怎样把合并拆成「发」和「收」

## 七、接进 vLLM：加一种专家实现

### 1. 要写哪些方法

加一种实现，就是写一个 `FusedMoEExpertsModular` 的子类（kernel 自己做路由的继承 `FusedMoEExpertsMonolithic`），实现九个方法：

![新写一个专家类要实现的九个方法：构造时 oracle 问的六个能力声明，每一步框架调的三个](/img/in-post/moe-layer-operators-selection-and-integration-method-calls.svg)

第三章里 oracle 逐个问的，就是上面那六个；第五章里每步查分块参数，就写在 `apply` 的开头。

### 2. 先用 PyTorch 写一遍

先把上篇[「排序版与四个索引数组」](/moe-layer-operators-computation-and-implementations.html#3-排序版与四个索引数组)里的排序版搬进来。它只支持不量化、带门控的 SiLU、专家不分到多张卡：

```python title="新增一种专家实现的骨架（对照 vLLM v0.35.0 的 FusedMoEExpertsModular 接口写的示例）"
import torch
import torch.nn.functional as F

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey


class SortedTorchExperts(mk.FusedMoEExpertsModular):
    # ---- 能力声明：oracle 在构造模型时逐项询问 ----
    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        # !ref sk-format
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return True

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return weight_key is None and activation_key is None

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        # !ref sk-parallel
        return not moe_parallel_config.use_ep

    # ---- 每步：框架先问工作区和输出的形状 ----
    def workspace_shapes(
        self, M, N, K, topk, global_num_experts, local_num_experts,
        expert_tokens_meta, activation,
    ):
        # !ref sk-workspace
        return (0,), (0,), (M, K)

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        # !ref sk-reduce
        return TopKWeightAndReduceNoOP()

    # ---- 每步：专家计算 ----
    def apply(
        self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
        global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
        expert_tokens_meta, apply_router_weight_on_input,
    ):
        M, top_k = topk_ids.shape
        E = w1.shape[0]
        flat_ids = topk_ids.reshape(-1).long()
        # !ref sk-pad
        flat_ids = torch.where(flat_ids < 0, E, flat_ids)
        order = torch.argsort(flat_ids, stable=True)
        counts = torch.bincount(flat_ids, minlength=E + 1)
        bounds = [0] + torch.cumsum(counts, dim=0).tolist()
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=order.device)

        x_perm = hidden_states[order // top_k]
        y_perm = torch.zeros_like(x_perm)
        for e in range(E):
            lo, hi = bounds[e], bounds[e + 1]
            if hi > lo:
                gate, up = (x_perm[lo:hi] @ w1[e].T).chunk(2, dim=-1)
                y_perm[lo:hi] = (F.silu(gate) * up) @ w2[e].T

        y = y_perm[inv].view(M, top_k, -1)
        if not apply_router_weight_on_input:
            y = y * topk_weights.unsqueeze(-1).to(y.dtype)
        # !ref sk-output
        output.copy_(y.sum(dim=1))
```

**说明**：

- [激活格式](#sk-format)：`Standard`，一行一个 token；
- [并行配置](#sk-parallel)：专家分到多张卡时，`topk_ids` 是全局编号，要先用 `expert_map` 换成本卡的编号、丢掉不在本卡的。这里没写，就声明不支持，oracle 会跳过它；
- [补位行](#sk-pad)：上一章说的 −1 就在这里处理。把 −1 归到第 E 个桶，循环只走前 E 个，这些行的输出保持 0；
- [工作区](#sk-workspace)：前两项是临时显存的形状，不需要时写 `(0,)`；第三项是交出去的结果的形状；
- [加权求和](#sk-reduce)：`NoOP` 表示自己已经做完，finalize 不用再做；
- [结果](#sk-output)必须写进传进来的 `output`，不能返回新张量。

### 3. 把计算换成 Triton kernel

PyTorch 版逐个专家循环，还用 `tolist()` 把行数搬回了 CPU，会打断 GPU，也录不进 CUDA Graph。上篇的[最小 Triton 分组矩阵乘](/moe-layer-operators-computation-and-implementations.html#5-用-triton-写分组矩阵乘)能一次启动做完所有专家，接进来要改两处。

**第一处：kernel 要自己知道做到哪里为止。** vLLM 的 `moe_align_block_size` 不知道每个专家会分到几行，只能按最坏情况留好数组，把真正用到的长度写在另一个张量里：

![索引数组按最坏情况留 5 块，这一步用到 4 块；第 5 个 program 看到自己的起始行不小于 64，直接返回](/img/in-post/moe-layer-operators-selection-and-integration-worst-case-arrays.svg)

所以上篇的 kernel 开头加两行，其余不变：

```python title="sorted_experts.py：上篇的 grouped_gemm_kernel 加一个提前返回（节选）"
pid_m = tl.program_id(0)
pid_n = tl.program_id(1)
if pid_m * BLOCK_M >= tl.load(num_padded_ptr):    # 数组按最坏情况分配，后面的块没有数据
    return
e = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
```

**第二处：中间结果放在框架给的显存里。** `workspace_shapes` 报出要多大，框架每步分配好传进来：

![SortedTritonExperts 的三块内存：第一次乘写 workspace13，激活写 workspace2，第二次乘写 output，output 与 workspace13 是同一块显存](/img/in-post/moe-layer-operators-selection-and-integration-apply-memory.svg)

```python title="sorted_experts.py：SortedTritonExperts（六个能力声明沿用上面的类）"
class SortedTritonExperts(SortedTorchExperts):
    def workspace_shapes(self, M, N, K, topk, global_num_experts, local_num_experts,
                         expert_tokens_meta, activation):
        return (M, topk, 2 * N), (M, topk, N), (M, topk, K)

    def finalize_weight_and_reduce_impl(self):
        # !ref tri-reduce
        return TopKWeightAndReduceContiguous()

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
              global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
              expert_tokens_meta, apply_router_weight_on_input):
        M, top_k = topk_ids.shape
        E, two_n, K = w1.shape
        rows = M * top_k
        # !ref tri-block
        block_m = 16 if M <= 64 else 64
        ids, expert_ids, num_padded = moe_align_block_size(topk_ids, block_m, E)

        def gemm(a, w, c, row_div):
            grid = (expert_ids.numel(), triton.cdiv(w.shape[1], 64))
            grouped_gemm_kernel[grid](
                a, w, c, ids, expert_ids, num_padded, rows, row_div, w.shape[2], w.shape[1],
                a.stride(0), w.stride(0), w.stride(1), c.stride(0),
                BLOCK_M=block_m, BLOCK_N=64, BLOCK_K=64)

        h = workspace13.view(rows, two_n)
        gemm(hidden_states, w1, h, top_k)
        act = workspace2.view(rows, two_n // 2)
        gate, up = h.chunk(2, dim=-1)
        torch.mul(F.silu(gate), up, out=act)
        # !ref tri-zero
        output.zero_()                      # 补位行（专家编号 -1）没有 program 去写
        gemm(act, w2, output.view(rows, K), 1)
```

**说明**：

- [块大小](#tri-block)：第五章的「每步决定」就在这一行。要接调优文件，换成调 `try_get_optimal_moe_config`；
- [先清零](#tri-zero)：补位行的 −1 被 `moe_align_block_size` 丢掉了，没有 program 写它们，不清零就会留下上一次的数据；
- [加权求和](#tri-reduce)：`Contiguous` 表示交出去的是 (M, top_k, K)、还没乘权重，由 finalize 做。

用 8 行输入（7 个 token 加 1 行补位）和上篇的朴素版对拍，工作区事先填上脏数据：

```text title="sorted_experts.py 的输出（PyTorch 2.16.0、Triton 3.9.0，CPU 上用 TRITON_INTERPRET=1 解释执行）"
SortedTorchExperts   最大差 1.19e-07，补位行全是 0：True
SortedTritonExperts  最大差 1.19e-07，补位行全是 0：True
```

解释器在 CPU 上逐个执行 program，只能说明算得对，不能说明快慢。脚本用替身代替了 vLLM 的基类，没有在 vLLM 里跑过整个模型。

### 4. 在 oracle 里登记

以不量化为例，改 `oracle/unquantized.py` 的四处，外加配置里的一处：

1. `UnquantizedMoeBackend` 枚举里加一个成员；
2. `backend_to_kernel_cls` 里加一个分支，返回 `[SortedTritonExperts]`。`import` 写在分支里，没选中时不加载它的依赖；
3. `_get_priority_backends` 里把它放进候选表。位置就是优先级：排在 Triton 前面，它能做的部署就轮不到 Triton。先放末尾，有了性能数据再往前挪；
4. `map_unquantized_backend` 的映射表里加一个名字；
5. `vllm/config/kernel.py` 的 `InTreeMoEBackend` 里加同一个名字，`--moe-backend` 才认得它。

kernel 要求权重换个摆法时，FP8 在专家类里写静态方法 `prepare_fp8_weights`，其他格式在 oracle 的 `convert_to_*_kernel_format` 里加一个分支；要补齐维度的，再改 `*_round_up_hidden_size_and_intermediate_size`。

### 5. 不改 vLLM 仓库：三个插件入口

| 入口 | 换掉哪一块 | 要自己负责什么 |
|---|---|---|
| `Platform.get_moe_backends()` | 只换专家计算 | 写一个专家类 |
| `CustomOp.register_oot` | 整层的 `UnquantizedFusedMoEMethod` | 从权重处理到前向的全部 |
| `PluggableLayer.register_oot` | `RoutedExperts`、`GateLinear`、路由器或 runner 中的一个 | 被换掉的那个类的全部 |

表：树外插件接管 MoE 层的三个入口

第一个代价最小：平台类返回「名字 → 专家类」的字典，路由、跨卡通信都沿用 vLLM 的：

```python title="树外平台登记 MoE 专家实现（示例）"
class MyPlatform(Platform):
    @classmethod
    def get_moe_backends(cls) -> dict[str, type["FusedMoEExperts"]]:
        return {"my_fp8": MyFp8Experts}
```

**说明**：

- 名字用小写加下划线，不能和自带的 26 个重复。字典的先后就是自动选择时的先后，排在自带的实现前面；
- v0.35.0 里只有 FP8 的 oracle 会查它，其他格式还没有接。

`CustomOp` 和 `PluggableLayer` 在整个引擎里的分工，见[《算子的运行与排障》的「四个选择点」一节](/operator-runtime-and-troubleshooting.html#1-四个选择点)。

### 6. 让它支持 LoRA

[LoRA](/lora-operators.html) 给权重矩阵加一条低秩支路 $$xW + (xA)B$$，同一批里每个请求可以挂自己的 adapter，也就是用显存里自己那个**槽位**的 A、B。到了 MoE 层，每个专家各有一对 A、B，于是「用哪一对」由两样东西一起定：这个 token 的请求在哪个槽位，这个 token 选了哪个专家。

**1、分组要多一维。**

![同样 4 个（token，专家）对，基座按专家分 3 组，LoRA 按（槽位，专家）分 4 组](/img/in-post/moe-layer-operators-selection-and-integration-lora-groups.svg)

- t0、t1 都选了 e1。基座那一半它们在同一组，乘同一份 $$W$$；LoRA 那一半它们的槽位不同，各乘各的；
- 权重也照这样存，比普通线性层的 LoRA 多一维专家（下表）；
- 排序、每组补齐到块大小，和基座是同一件事（上篇[「补齐到块大小」](/moe-layer-operators-computation-and-implementations.html#4-补齐到块大小)），只是键从专家换成（槽位，专家），由 `moe_lora_align_block_size` 做。

| 矩阵 | A 的形状 | B 的形状 |
|---|---|---|
| `w13`，gate 和 up 各一片 | `[max_loras, 专家数, rank, hidden]` | `[max_loras, 专家数, intermediate, rank]` |
| `w2` | `[max_loras, 专家数, rank, intermediate]` | `[max_loras, 专家数, hidden, rank]` |

表：MoE 层的 LoRA 权重（`vllm/lora/layers/fused_moe.py` 的 `FusedMoEWithLoRA`，rank 用 `max_expert_lora_rank`，默认等于 `max_lora_rank`）

**2、增量要插进专家计算的中间。** 以 `TritonExperts.apply` 为例：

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

- **w13 的增量必须在激活之前加**：激活是非线性的，$$\text{silu}(xW_1 + \Delta_1)$$ 不等于 $$\text{silu}(xW_1)$$ 加上某个量，不能等专家算完再补；
- **w2 的增量在加权求和之前加**，和基座的输出一起乘路由权重。

**3、专家类要改两处。**

1. 基类列表里加上 `LoRAExpertsMixin`（`fused_moe/experts/lora_experts_mixin.py`）。它把 `supports_lora()` 改成 `True`，并提供 `apply_w13_lora`、`apply_w2_lora` 两个方法；
2. 在 `apply` 里读 `self._lora_context`，不是空就在上图两处各调一个方法。第二次调用用第一次返回的排序索引。

没有混入它的专家类，第三章的能力检查就过不去；`FusedMoEWithLoRA` 构造时也会再断言一次，不支持就报错。

v0.35.0 里混入它的有五个：`TritonExperts`、`MarlinExperts`、`XPUExperts`、`UnfusedOAITritonExperts`，以及 FlashInfer TRT-LLM 的 `_TrtLlmLoRAExpertsBase`（BF16 与 MXFP4 两个子类）。

> [!NOTE] 不量化的 MoE 开了 LoRA 选哪种
> `oracle/unquantized.py` 依次看：
>
> - 激活格式必须是 Standard，否则报错；
> - FlashInfer TRT-LLM 的 BF16 LoRA 专家类支持这个配置（Blackwell、门控的 SwiGLU 等），并且每卡的 intermediate 维是 128 的倍数时选它。它把 w13 的增量作为 `gemm1_lora_delta` 融进第一次矩阵乘，w2 的增量另算；
> - XPU 上没有用 `--moe-backend triton` 指定时，优先 `XPUExperts`；
> - 其余用 `TritonExperts`。

> [!NOTE] LoRA 增量自己的几条 kernel 路径
> - **不排序**：不全分片、没开专家并行，且 token 很少（`token 数 × top_k × 8 ≤ 本卡专家数 × max_loras`）时，每个（token，专家）对直接当一组；
> - **一次启动做完 shrink 和 expand**：不开批不变模式、不全分片、rank ≤ 128 且 token 数大于 64。其中不排序、rank ≤ 64、对数 × rank ≤ 1024 时再换成小批专用的 kernel；
> - 其余走 shrink、expand 两个 kernel（`ops/triton_ops/fused_moe_lora_op.py` 的 `_fused_moe_lora`）。

## 八、测试与验收

### 1. 组合测试

专家类要能和不同的 prepare/finalize 拼在一起用。`test_modular_kernel_combinations.py` 把登记过的两边两两配对，合法的组合各跑一遍，和参考实现比。新写的类在 `modular_kernel_tools/mk_objects.py` 里加一行就进来了：

```python title="tests/kernels/moe/modular_kernel_tools/mk_objects.py：register_experts 的签名（v0.35.0）"
def register_experts(
    kind,
    activation_format: mk.FusedMoEActivationFormat,
    supported_dtypes: list[torch.dtype | str],
    blocked_quantization_support: bool,
    needs_matching_quant: bool = False,
    needs_deep_gemm: bool = False,
    needs_aiter: bool = False,
):
```

**说明**：

- 参考实现是 `torch_experts`，写法就是上篇的[「朴素版：逐专家掩码」](/moe-layer-operators-computation-and-implementations.html#2-朴素版逐专家掩码)；
- 测试尺寸是 K = 2048、N = 1024、E = 32，M 取 32 和 64，top_k 取 4 和 1；
- 单卡的组合和多卡的组合分开测，多卡那组起 2 个进程。GPU 不够、没装对应的库时跳过。

其他测试文件管什么，见[附录](#11-moe-层的测试文件)。

### 2. 差多少算对

```python title="tests/kernels/moe/test_modular_kernel_combinations.py：容忍度（v0.35.0，节选）"
if config.quant_dtype == "nvfp4" or config.weight_dtype == "mxfp4":
    atol = 1e-1 if config.K < 4096 else 2e-1
    rtol = 1e-1 if config.K < 4096 else 2e-1
else:
    atol = 3e-2
    rtol = 3e-2
```

**说明**：

- bf16、FP8、INT8 容忍 3%，4 bit 的浮点格式放宽到 10%，隐藏维 4096 以上放宽到 20%；
- 放这么宽，是因为测试用 bf16，有效数字只有 8 个二进制位，又串了两次矩阵乘，量化模型中间还要再量化一次，误差逐级放大；
- ROCm 上 AITER 的 FP8 kernel 用硬件的 FP8 点积，和参考实现差得更多，改成「超出容忍度的元素不超过一成」。

### 3. 确认线上用的是它

测试通过，不等于模型跑起来时用的就是它。从易到难：

1. **看 DEBUG 日志**。设 `VLLM_LOGGING_LEVEL=DEBUG`：选中的打一条 `Using … MoE backend out of potential backends: […]`，每个被拒的打一条 `… does not support the deployment configuration since …`。INFO 级别看不到专家类的名字；
2. **看调优文件的日志**。找到时是 `Using configuration from <路径> for MoE layer.`，没找到时是 `Using default MoE config. …`。后一条只说明分块参数没有调优过，不代表选错了实现；
3. **读层上的对象**。用 `LLM.apply_model` 遍历模块，找到 `RoutedExperts`，看 `quant_method.moe_kernel.fused_experts` 的类型。只有这个办法能逐层确认；
4. **看 profiler 里的 kernel 名字**。`TritonOrDeepGemmExperts` 每步在两个实现之间切换，看类型只能看到外面的包装。

排查的一般顺序，见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

## 九、本文小结

1. **两次决定**：构造时选专家实现，每步定分块参数。权重只存一份、摆法跟着实现走，所以前一个定了不能改；后一个不动权重，可以跟着 token 数变。
2. **构造时怎样选**：候选排成一队逐个问，第一个 14 项检查全过的就用它。起决定作用的是四项：哪种卡、什么量化、怎样并行、收到的数据怎么摆。手动指定的后端不行就报错，不退回自动选择。
3. **常见部署**：B200 上基本是 TRT-LLM，只开张量并行用 Monolithic 版，跨卡分发用 Modular 版。H100 上按格式不同：FP8 分块只开张量并行用 Triton，专家分到多张卡用 FlashInfer CUTLASS；NVFP4 被 Humming 只按权重量化跑。
4. **每步定块大小**：块大了空位多，块小了权重重复读，合适的大小跟着每个专家的平均行数 M × top_k ÷ E 走。vLLM 按（专家数、中间维、GPU、量化格式）存了 369 份调优文件，每步取最近的 token 数；没有文件时用默认值，专家多的模型容易取大。
5. **不排序**：行数的 4 倍不超过专家数时跳过排序。Qwen3-Next 上是不超过 12 个 token。
6. **CUDA Graph**：每步的决定只在录制时做，按录的行数定；补位行的专家编号是 −1，不参与计算。
7. **共享专家**：能和跨卡合并重叠就重叠；不行就在 token 不超过 256 个时放到辅助 stream；再不行先单独算。
8. **加一种实现**：写一个专家类的九个方法，在 oracle 的四处和配置的一处登记，用组合测试和逐专家循环比。

**落地顺序**：

1. 先用 PyTorch 写出 `apply`，在组合测试里和 `torch_experts` 对上；
2. 换成自己的 kernel，处理好补位行和提前返回，再写权重转换；
3. 能力声明只写真正做得对的：少报了会选到别的实现，多报了会算错；
4. 登记时先排在候选表末尾，用 `--moe-backend` 指定着跑；有了性能数据再往前挪，并用注释写明原因；
5. kernel 有分块参数的，给目标 GPU 补调优文件；
6. 要支持 DeepEP low-latency 一类通信方式的，再写一个声明 `BatchedExperts` 的版本。

**配套代码**：`ai-learning-labs/operator-development/moe-layer/` 下的 `moe_select.py`（第三章的逐个询问）、`moe_modular.py` 第 4–6 段（第五章的查表、补齐、要不要排序）、`sorted_experts.py`（第七章的两个专家类），在笔记本的 CPU 上就能跑，其中 Triton 版要装 Triton、用解释器执行。各部署实际选到谁、共享专家的重叠要有对应的显卡和库才会发生，本文按 v0.35.0 的源码推出，没有运行。

## 十、自测

1. Qwen3-Next 的 FP8 分块模型，两张 H100，只开张量并行，`--moe-backend auto`。选中哪个专家类？候选表里基础顺序排第一的 AITER 为什么不影响结果？

   <details markdown="1"><summary>答案</summary>
   `TritonExperts`。H100 上的 FP8 分块、专家没有分到多张卡时，排表的函数把 Triton 提到最前，第一个问它，全部通过。AITER 排在第二，没有被问到；就算问到，它只认 AMD 的卡，第一项就被拒。
   </details>

2. 对一个不量化的 MoE 模型分别写 `--moe-backend deep_gemm` 和 `--moe-backend marlin`，各发生什么？

   <details markdown="1"><summary>答案</summary>
   `deep_gemm` 报 `ValueError`：不量化的映射表里没有这个名字。`marlin` 不报错，按自动选择处理：它是四个只做量化的名字之一，量化模型里也会有没量化的层，不该因此起不来。
   </details>

3. 单机 x86 HGX B200，FP8 分块模型，数据并行 2 × 张量并行 4，开了专家并行，`--all2all-backend auto`，装的 FlashInfer 带 one-sided 通信。选中哪个专家类？换成 `--all2all-backend deepep_high_throughput` 呢？

   <details markdown="1"><summary>答案</summary>
   `auto` 解析成 `flashinfer_nvlink_one_sided`，数据是 `Standard`。TRT-LLM 的 Monolithic 版不接受它，Modular 版接受，选中 `TrtLlmFp8ExpertsModular`。换成 DeepEP high-throughput：两个 TRT-LLM 类都不接受；`FlashInferExperts` 只在 H100 这一代接受 FP8 分块；下一个是 `TritonOrDeepGemmExperts`，DeepGEMM 不能用时是 `TritonExperts`。
   </details>

4. H100 上只开张量并行跑 NVFP4 的 MoE 模型，依赖都装齐了。选中哪个专家类？激活实际按什么精度算？设了 `VLLM_STRICT_QUANT_SCHEME=1` 又会怎样？

   <details markdown="1"><summary>答案</summary>
   `HummingIndexedExperts`。激活按 16 bit 算，只有权重是 4 bit，日志里有一条警告。设了 `VLLM_STRICT_QUANT_SCHEME=1`，Humming 和 Marlin 都在第 14 项被拒，落到更慢的模拟实现 `Nvfp4QuantizationEmulationTritonExperts`。
   </details>

5. 手算例子的四个专家各有 5、2、4、3 行。块取 8 行时一共占多少行？有效比例是多少？

   <details markdown="1"><summary>答案</summary>
   每个专家都不超过 8 行，各占一块，共 4 × 8 = 32 行，有效 14 ÷ 32 ≈ 44%。
   </details>

6. 例子里的部署，某一步有 40 个 token。查调优文件取哪个键？这一步要不要排序？

   <details markdown="1"><summary>答案</summary>
   40 离键 32 和键 48 都差 8，`min` 取先遇到的，键在文件里从小到大排，所以取 32，块是 16 行。40 × 10 × 4 = 1600，大于 512，要排序。
   </details>

7. `TritonOrDeepGemmExperts` 每步在两个实现之间切换，为什么不需要两份权重？能不能照样做一个在 `TritonExperts` 和 `MarlinExperts` 之间切换的？

   <details markdown="1"><summary>答案</summary>
   DeepGEMM 和 Triton 读同一种摆法的权重（scale 用 E8M0 格式时例外，那时固定用 DeepGEMM）。Triton 和 Marlin 不行：Marlin 要求权重先经过 `gptq_marlin_moe_repack` 重排，重排之后 Triton 读不了，每步切换就得存两份权重。
   </details>

8. 一个有共享专家的模型，跨卡用 DeepEP low-latency，没开 EPLB。共享专家在什么时候算？和什么重叠？用没用第二条 stream？

   <details markdown="1"><summary>答案</summary>
   在 finalize 段里：发出合并的 RDMA 请求之后、调 `hook` 接收之前。重叠的是网卡上的传输。没有第二条 stream，三件事在计算 stream 上依次排队。DeepEP high-throughput 才是合并跑在单独的通信 stream 上。
   </details>

## 十一、附录

以下清单都按 vLLM v0.35.0 整理，查具体部署时用。

### 1. 按量化格式分的九个 oracle 文件

| 文件 | 管哪种格式 | 后端枚举 | 选择函数 |
|---|---|---|---|
| `unquantized.py` | 不量化（bf16、fp16） | `UnquantizedMoeBackend` | `select_unquantized_moe_backend` |
| `fp8.py` | FP8 权重（激活 FP8 或 16 bit） | `Fp8MoeBackend` | `select_fp8_moe_backend` |
| `mxfp8.py` | MXFP8 | 复用 `Fp8MoeBackend` | `select_mxfp8_moe_backend` |
| `int8.py` | INT8 权重 + INT8 激活 | `Int8MoeBackend` | `select_int8_moe_backend` |
| `int_wna16.py` | INT4 或 INT8 权重 + 16 bit 激活（GPTQ、AWQ 等） | `WNA16MoEBackend` | `select_wna16_moe_backend` |
| `nvfp4.py` | NVFP4 | `NvFp4MoeBackend` | `select_nvfp4_moe_backend` |
| `mxfp4.py` | MXFP4（gpt-oss、DeepSeek V4 等） | `Mxfp4MoeBackend` | `select_mxfp4_moe_backend` |
| `w4a8.py` | INT4 权重 + FP8 激活 | `W4A8MoeBackend` | `select_w4a8_moe_backend` |
| `w4a8_int8.py` | INT4 权重 + INT8 激活 | `W4A8Int8MoeBackend` | `select_w4a8_int8_moe_backend` |

表：`fused_moe/oracle/` 下按量化格式分的九个文件

按格式分文件的原因和低比特线性层一样：量化格式决定权重在显存里是什么样子，支持不同格式的 kernel 是完全不同的几批，候选表没有交集。

### 2. oracle 基类的零件

`oracle/base.py` 的 `MoEKernelOracle` 是公共基类，九个文件里有八个各定义了一个子类（`w4a8.py` 还没有，它直接调专家类的 `is_supported_config`）。基类的文档字符串说明了现状：各 oracle 目前只需要提供 `name` 和 `backend_to_kernel_cls`，其余方法是迁移的目标，「仍按模块各自实现，所以只声明、不强制」。基类声明的 `select_backend` 默认抛 `NotImplementedError`，实际的选择流程写在各文件的模块级函数 `select_*_moe_backend` 里，基类提供的是它们共用的三个零件：

- **`try_backend`**：问一个后端的各个专家类，返回第一个答应的（正文第三章第 1 节）；
- **`return_or_raise`**：同样的询问，没有类答应时抛 `ValueError`，消息带最后一条拒绝理由。手动指定后端时用它；
- **`make_moe_kernel`**：选定之后的拼装。它是 `base.py` 里的一个模块级函数：构造 prepare/finalize，检查 `experts_cls.activation_format().is_superset(prepare_finalize.activation_format)`，构造专家对象，返回 `mk.FusedMoEKernel(prepare_finalize, experts)`。

### 3. 14 项检查对应的方法

| 顺序 | 检查的内容 | 专家类用哪个方法声明 | 理由（前缀都是 `kernel does not support`） |
|---:|---|---|---|
| 1 | 当前平台和 GPU 型号 | `_supports_current_device()` | `current device …` |
| 2 | 模型的激活不带门控时，kernel 能不能做 | `_supports_no_act_and_mul()` | `no act_and_mul MLP layer` |
| 3 | 激活函数 | `_supports_activation(activation)` | `… activation` |
| 4 | 量化格式 | `_supports_quant_scheme(weight_key, executed_key)` | `quantization scheme …` |
| 5 | 并行配置与跨卡通信方式 | `_supports_parallel_config(moe_parallel_config)` | `parallel config …` |
| 6 | 层有哈希路由表，而 Monolithic kernel 不会做 | `_supports_hash_routing()` | `hash routing` |
| 7 | 层要求在路由之后调整路由结果，而 kernel 是 Monolithic 的 | `is_monolithic()` | `routes adjusted after routing` |
| 8 | 路由方式 | `_supports_routing_method(...)` | `routing method …` |
| 9 | 路由分数的数据类型 | `_supports_router_logits_dtype(...)` | `router logits dtype …` |
| 10 | 隐藏维度 | `_supports_shape(hidden_dim)` | `… hidden dim is not supported` |
| 11 | 激活格式 | `activation_format().is_superset(...)` | `… activation format` |
| 12 | 开了 `VLLM_BATCH_INVARIANT` 时，kernel 的输出是否与 batch 里 token 的顺序无关 | `_supports_batch_invariance()` | `batch invariance` |
| 13 | 层启用了 LoRA | `supports_lora()` | `LoRA` |
| 14 | kernel 实际执行的激活量化和 checkpoint 要求的不一致 | `executed_activation_key(...)` | 由 `check_activation_quant_fallback` 给出 |

表：`FusedMoEExperts.is_supported_config` 的 14 项检查

**说明**：

- 第 1–5 项对应的五个方法在基类里是抽象的，每个专家类必须写。其余的有默认值：第 8、9、10 项默认答应，第 6、12、13 项默认不支持；
- 量化格式用 `QuantKey` 表示（`quantization/utils/quant_utils.py`）：数据类型加上 scale 的描述（scale 的类型、是静态存在 checkpoint 里还是运行时动态算、按什么粒度分组）。`kFp8Static128BlockSym` 读作「FP8、静态 scale、128 × 128 一块、对称量化」。权重一个键，激活一个键，未量化是 `None`；
- 第 4 项传给专家类的激活键是 `executed_key`，即这个 kernel 实际会执行的激活量化。多数类原样返回 checkpoint 要求的键；只量化权重的 kernel（Marlin）返回 `None`。第 14 项再比较两者：不一致时默认只警告，`VLLM_STRICT_QUANT_SCHEME=1` 时拒绝；
- 专家类可以重写 `is_supported_config` 加自己的检查，先调基类的再补：`TritonExperts` 加了「专家数向上取整到 32 的倍数之后要小于 1024」（`moe_align_block_size` 的限制），TRT-LLM 的类加了「专家数不超过 2048」。

### 4. 各格式的候选顺序

| 格式 | 候选顺序（自动选择时） | 按平台和配置的调整 |
|---|---|---|
| 不量化 | CUDA：FlashInfer TRT-LLM → FlashInfer CUTLASS → Triton → Batched Triton<br/>ROCm：AITER → Triton → Batched Triton<br/>Intel GPU：XPU → Triton<br/>CPU：只有 CPU | Hopper（9.x）：FlashInfer CuTe DSL 插到最前，TRT-LLM 和 FlashInfer CUTLASS 挪到最后<br/>`dp_size` 大于 1：FlashInfer CUTLASS 挪到最后<br/>激活是 SWIGLUOAI：两个 FlashInfer 后端挪到最后<br/>Intel GPU 且格式是 batched：Batched Triton → XPU |
| FP8 | AITER → FlashInfer TRT-LLM → FlashInfer CUTLASS → DeepGEMM → vLLM CUTLASS → Triton → Marlin → Humming → Batched DeepGEMM → Batched vLLM CUTLASS → Batched Triton → XPU → CPU W8A8 → CPU → HPC | Hopper（9.0）且是按 128 分块的 FP8：专家并行时 FlashInfer CUTLASS 提到最前，否则 Triton 提到最前<br/>Blackwell（10.x）+ DeepEP v2 + 按 128 分块的 FP8：TRT-LLM 提到最前<br/>Intel GPU：XPU 提到最前<br/>CPU：CPU W8A8、CPU 提到最前<br/>调用方没传 `allow_vllm_cutlass` 时去掉两个 vLLM CUTLASS |
| MXFP8 | FlashInfer TRT-LLM → DeepGEMM → FlashInfer CuTe DSL（batched）→ Marlin → XPU → AITER（FlyDSL）→ AITER（Triton）→ Humming → Triton（原生 MXFP8）→ 模拟实现 | 无 |
| INT8（W8A8） | Triton → Humming → CPU | 无 |
| INT4 / INT8 权重 + 16 bit 激活 | GPU：RDNA3 INT4-INT8 → RDNA3 →（ROCm 上）AITER → FlashInfer TRT-LLM → Marlin → Batched Marlin → Triton → Humming → 模拟实现<br/>CPU：Zen CPU → CPU<br/>Intel GPU：只有 XPU | 无 |
| NVFP4 | FlashInfer TRT-LLM → FlashInfer CuTe DSL → 它的 batched 版 → FlashInfer CUTLASS → vLLM CUTLASS → Marlin → Humming → 模拟实现 | 模型设了 `swiglu_limit` 时只留实现了截断的后端 |
| MXFP4 | TRT-LLM（激活 bf16）→ TRT-LLM（激活 MXFP8）→ AITER 的四种 → Triton → FlashInfer CUTLASS 的两种 → vLLM CUTLASS → Marlin → Batched Marlin → Humming → XPU → CPU → 模拟实现 | compute capability 11.x、12.x：Triton 挪到 Batched Marlin 之后 |
| INT4 权重 + FP8 激活 | vLLM CUTLASS → Humming | 无 |
| INT4 权重 + INT8 激活 | 只有 CPU INT4 | 非 CPU 平台抛 `NotImplementedError` |

表：各量化格式自动选择时的候选顺序（vLLM v0.35.0）

**说明**：

- 候选表里的后端不都适用于当前机器。FP8 的表在 CUDA 上也以 AITER 开头，它在 `is_supported_config` 的第 1 项（平台）就被拒，然后轮到下一个。平台的筛选一部分写在排表的函数里，一部分留给各专家类的 `_supports_current_device`；
- 带 Humming 的几张表都经过 `prioritize_humming`：在偏好 Humming 的 GPU 型号上把它挪到紧挨 Marlin 的前面；
- MXFP4 那一行是 `select_mxfp4_moe_backend` 用的表，选之前还要按 checkpoint 要求的激活量化过滤一遍；DeepSeek V4 走另一个函数 `select_deepseek_v4_mxfp4_moe_backend`；

### 5. 六种格式传给 oracle 的键

第 7 节的判断表用六种常见格式：未量化的 bf16，[ModelOpt](# "tip: NVIDIA 的模型量化工具 TensorRT Model Optimizer，能导出 FP8、NVFP4 等格式的 checkpoint。") 导出的 FP8 和 NVFP4，DeepSeek-V3 一类的分块 FP8，[GPTQ](# "tip: 一种只量化权重的训练后量化方法，checkpoint 里存 4 bit 或 8 bit 整数权重和每组的 scale。") 的 W4A16，gpt-oss 的 MXFP4。NVFP4、MXFP4 都是 4 bit 浮点、按小块共用 scale 的格式，见[《低比特线性层》的「微缩放格式」](/low-bit-linear-layer-operators.html#8-微缩放格式mxfp4nvfp4mxfp8mxfp6)。它们传给 oracle 的键是：

| 格式 | 典型 checkpoint | 量化方法类 | 权重键 | 激活键 | oracle 文件 |
|---|---|---|---|---|---|
| bf16 | 未量化的 Mixtral-8x7B | `UnquantizedFusedMoEMethod` | `None` | `None` | `unquantized.py` |
| FP8 按张量 | ModelOpt 导出的 FP8 | `ModelOptFp8MoEMethod` | `kFp8StaticTensorSym` | `kFp8StaticTensorSym` | `fp8.py` |
| FP8 分块 | DeepSeek-V3 一类的 128 × 128 分块 FP8 | `Fp8MoEMethod` | `kFp8Static128BlockSym` | `kFp8Dynamic128Sym` | `fp8.py` |
| W4A16 | GPTQ，4 bit 对称，group 128 | `AutoGPTQMoEMethod` | `kInt4Static` | `None` | `int_wna16.py` |
| NVFP4 | ModelOpt 导出的 NVFP4（W4A4） | `ModelOptNvFp4FusedMoE` | `kNvfp4Static` | `kNvfp4Dynamic` | `nvfp4.py` |
| MXFP4 | gpt-oss | `GptOssMxfp4MoEMethod` | `kMxfp4Static` | `None`（激活 bf16） | `mxfp4.py` |

表：六种量化格式传给 oracle 的键（vLLM v0.35.0）

**说明**：

- FP8 分块的权重键是按块形状现算的（`create_fp8_quant_key`）。张量并行切开中间维之后，每张卡上的中间维仍是 128 的倍数时，键就是 `kFp8Static128BlockSym`；不是倍数时 `resolve_fp8_moe_weight_block_shape` 会把块细分或把切片补齐，键随之改变，第 7 节的判断表不适用；
- GPTQ 的量化方法类传给 oracle 的 `may_have_bias` 是真（`auto_gptq.py`），compressed-tensors 的 W4A16 传的是假。这一点会在 MI300X 上改变结果（第 7 节判断表 W4A16 那几行）。

### 6. 候选顺序调整的依据

| 调整 | 源码怎么写的 | 位置（v0.35.0） |
|---|---|---|
| Hopper（9.0）+ FP8 分块：`ep_size` 为 1 时 Triton 提到最前，大于 1 时 FlashInfer CUTLASS 提到最前 | `On Hopper for Block Fp8, prefer Triton for TP and FI CUTLASS for EP.` 注释只写了偏好，没有附基准；`docs/design/moe_kernel_features.md` 也没有讲 | `oracle/fp8.py:128–138`，`_get_priority_backends` |
| Blackwell（10.x）+ DeepEP v2 + FP8 分块：TRT-LLM 提到最前 | `With DeepEP v2 contiguous layout (do_expand=False), tensors are worst-case allocated with padding. TrtLLM's tile-level skipping avoids wasted compute on padding rows; other backends process all rows.` | `oracle/fp8.py:116–126` |
| Hopper 上不量化：FlashInfer CuTe DSL 插到最前，TRT-LLM 和 FlashInfer CUTLASS 挪到最后 | `On Hopper (SM90), prefer the FlashInfer CuTe-DSL kernels. The other FlashInfer unquantized MoE kernels are slower than Triton there.` 没有给数字 | `oracle/unquantized.py:80–85` |
| 不量化、`dp_size` 大于 1：FlashInfer CUTLASS 挪到最后 | `HACK: Qwen3.5 has crash with FLASHINFER_CUTLASS BF16 if DEP.` 是为一个模型的崩溃做的临时绕开 | `oracle/unquantized.py:87–91` |
| 不量化、激活是 SWIGLUOAI：两个 FlashInfer 后端挪到最后 | `unquantized FlashInfer aliases SWIGLUOAI to plain Swiglu ... Route to Triton's swigluoai_and_mul until that's plumbed through.` FlashInfer 那边会把这种激活当成普通 SwiGLU 算 | `oracle/unquantized.py:93–99` |
| Humming 只在 9.0 上排到 Marlin 前面 | `_HUMMING_PREFERRED_CAPABILITIES = frozenset({90})`，注释是 `Compute capabilities where Humming outranks Marlin.` 只写了偏好，没有附基准 | `quantization/utils/humming/priority.py:10–11` |
| MXFP4（gpt-oss）在 11.x、12.x 上：Triton 挪到 Batched Marlin 之后 | `Consumer Blackwell: the OAI Triton kernels run but their 99KB shared memory budget caps them at small tiles, so MARLIN prefills ~10% faster at equal decode throughput. Jetson Thor (SM110): MARLIN stays the default as it has not been benchmarked.` | `oracle/mxfp4.py:451–463` |
| 同一个 TRT-LLM 后端里 Monolithic 版排在 Modular 版前面 | `NOTE: prefer Monolithic > Modular, so return Monolithic first.` 注释只写了偏好；原因可以从两个类的接口推出，见表后的说明 | `oracle/nvfp4.py:103`（这一处原文拼作 `Monolthic`），`oracle/mxfp4.py:247`、`277` |
| FP8 的两个 vLLM CUTLASS 后端在 `Fp8MoEMethod` 下被去掉 | `Fp8MoEMethod` 调用时传 `allow_vllm_cutlass=False`，调用处和 `select_fp8_moe_backend` 里都没有注释；compressed-tensors 的 FP8 MoE 方法和在线量化的按通道 FP8 传 `True` | `oracle/fp8.py:538–540`，`quantization/fp8.py:545`；传 `True` 的两处：`compressed_tensors_moe_w8a8_fp8.py:114`、`quantization/online/fp8.py:891` |
| Blackwell 上对部分模型去掉 DeepGEMM | `qwen3_5_text`、`qwen3_5_moe_text` 在 10.x、12.x 上，注释是 `# Accuracy`；`kolibri1` 在 12.x 上，注释是 `# Latency` | `utils/deep_gemm.py:33–40`，`oracle/fp8.py:516–522` |
| CPU 上 FP8 先试 W8A8 | `W8A8 first: it falls through to the W8A16 backend whenever the hardware (AMX-FP8) or the config isn't supported.` | `oracle/fp8.py:146–149` |
| NVFP4 的 FlashInfer b12x 不参加自动选择 | `FLASHINFER_B12X is intentionally excluded from auto-selection until the upstream CUTLASS SM121 MMA op guard is resolved` | `oracle/nvfp4.py:249–251` |
| `--all2all-backend auto` 在 B200 / B300 单机上选 FlashInfer one-sided | `only where it was measured to beat allgather_reducescatter`，仓库里没有附测量数据 | `config/parallel.py:105–126` |

表：候选顺序调整背后的依据（vLLM v0.35.0 源码注释原文）

**Monolithic 版排在 Modular 版前面的原因**。注释只有一句 `prefer`，但两个类的接口说明了这样排的道理（以下是从接口推出的，源码和文档里没有对应的测量数据）：

1. 两个类能接的部署不一样。Monolithic 版拿 `router_logits` 自己做路由，只接受不用 all2all kernel 或 `allgather_reducescatter`、不开 EPLB 和序列并行的配置（`experts/trtllm_fp8_moe.py:228–235`）；开了其他 all2all 的部署只能落到 Modular 版。把 Monolithic 版排在前面，不会让任何部署选不到 TRT-LLM；
2. 两个类都答应的部署里，Monolithic 版做的事更少。FP8 的 Modular 版也接受「不用 all2all kernel」（`experts/trtllm_fp8_moe.py:250–257`），NVFP4 的 Modular 版无条件接受（`experts/trtllm_nvfp4_moe.py:328–331`），所以单卡、TP、TP + EP 时两个类都过检查。这时 Modular 版走 `FusedMoEKernelModularImpl.apply`：vLLM 的路由先算出 `topk_ids`、`topk_weights` 写进显存，专家段再把它们读回来（`modular_kernel.py:1636–1642`）；Monolithic 版走 `FusedMoEKernelMonolithicImpl.apply`，文档字符串写的是 `kernels that have fused router + experts (e.g. FLASHINFER_TRTLLM)`（`modular_kernel.py:1785–1788`），路由在同一次 kernel 调用里做完，省掉单独的路由 kernel 和这两个中间张量的读写。

**`allow_vllm_cutlass=False` 实际影响的范围**。vLLM CUTLASS 的 FP8 专家类只接受按张量和按通道的量化键，不接受 128 × 128 分块（`experts/cutlass_moe.py:333–338`）。所以 `Fp8MoEMethod` 去掉这两个后端，对分块 FP8 的 checkpoint 没有影响（它们本来就会在第 4 项被拒），只改变按张量 FP8 的 checkpoint：这类 checkpoint 经 `Fp8MoEMethod` 加载时不会选到 vLLM CUTLASS，经 compressed-tensors 加载时可以。

Hopper 上分块 FP8 的那条调整，注释只写了偏好，但有两件和它相关的事实可以核对：

1. `FlashInferExperts` 只在 compute capability 正好是 9.0 时接受分块 FP8（`experts/flashinfer_cutlass_moe.py:200–208`），所以这条调整只写在 Hopper 的分支里；
2. 选中 FlashInfer CUTLASS 跑分块 FP8 时，`make_fp8_moe_kernel` 让 prepare/finalize 以 bf16 分发激活，注释是 `CUTLASS block-FP8 experts quantize inside the kernel, so all2all carries BF16/FP16 activations rather than FP8 values and scales.`（`oracle/fp8.py:724–731`）。

这两条说明了它在专家并行下怎样工作，不能当作「为什么专家并行时选它」的答案。

### 7. 完整的判断表

跨卡通信方式先定下激活格式，再筛掉一批专家类：

| 通信方式（`--all2all-backend`） | 这一层的激活格式 | 还能选的专家类 |
|---|---|---|
| 不用 all2all kernel<br/>`allgather_reducescatter`<br/>`deepep_high_throughput`<br/>FlashInfer NVLink 两种<br/>`moonep`、`mori` | Standard | 声明 `Standard` 或 `PaddedStandard` 的，再扣掉 `_supports_parallel_config` 不接受这种通信方式的 |
| `deepep_v2` | PaddedStandard | 只有声明 `PaddedStandard` 的：`TritonExperts`、`DeepGemmExperts`、TRT-LLM 的 Modular 版、Humming 的两个 |
| `deepep_low_latency`<br/>`nixl_ep`<br/>`mooncake_ep`<br/>`alltoall_batched` | BatchedExperts | 只有声明 `BatchedExperts` 的：各家的 batched 版 |

表：跨卡通信方式对可选专家实现的限制

`_supports_parallel_config` 是第二道筛子，各类写的条件不同。几个例子：`CutlassExpertsFp8` 不接受 DeepEP high-throughput 和两种 FlashInfer NVLink（源码注释写的是它们分发之后的布局和 Standard 格式的分组矩阵乘不兼容）；`MarlinExperts` 只不接受 FlashInfer NVLink two-sided；`AiterExperts` 不接受两种 FlashInfer NVLink；`TritonExperts` 和 `DeepGemmExperts` 全部接受。

在此基础上，常见组合的结果如下。「依据」一列写的是决定结果的那几处源码；没写到的前序候选，是在平台检查（第 1 项）或量化格式检查（第 4 项）上被拒的。

| 格式 | GPU | 并行 | 选到的专家类 | 依据 |
|---|---|---|---|---|
| bf16 | H100 | TP、TP + EP、DP + EP | `FlashInferCuteDSLSm90Experts`；装的 FlashInfer 没有 `cute_dsl_fused_moe_bf16` 时 `TritonExperts` | `unquantized.py:_get_priority_backends` 在 9.x 上把 CuTe DSL 插到最前；`flashinfer_cutedsl_sm90_moe.py:_supports_current_device` 查这个函数，`_supports_parallel_config` 接受不用 all2all kernel 和 `allgather_reducescatter` |
| ^^ | B200 | TP、TP + EP | `TrtLlmBf16ExpertsMonolithic` | CUDA 上 TRT-LLM 排第一；`trtllm_bf16_moe.py:TrtLlmBf16ExpertsMonolithic._supports_parallel_config` 接受不用 all2all kernel；路由方式在它的七种里；专家数不超过 2048 |
| ^^ | ^^ | DP + EP（one-sided） | `TrtLlmBf16ExpertsModular` | Monolithic 版拒绝 `allgather_reducescatter` 以外的 all2all；`TrtLlmBf16ExpertsModular._supports_parallel_config` 接受 DeepEP high-throughput 以外的 all2all；没开 EPLB |
| ^^ | MI300X | TP、DP + EP | `TritonExperts`；设了 `VLLM_ROCM_USE_AITER=1` 时 `AiterUnquantizedExperts` | ROCm 的表是 AITER → Triton；`rocm_aiter_moe.py:AiterExperts._supports_current_device` 要求 `rocm_aiter_ops.is_fused_moe_enabled()`，而 `VLLM_ROCM_USE_AITER` 默认是假（`envs.py:1327`） |
| FP8 按张量 | H100 | TP、TP + EP、DP + EP | `FlashInferExperts` | AITER、TRT-LLM 平台不符；`flashinfer_cutlass_moe.py:FlashInferExperts._supports_quant_scheme` 在 9.0 以上接受（按张量静态，按张量静态）；`_supports_parallel_config` 无条件为真 |
| ^^ | B200 | TP、TP + EP | `TrtLlmFp8ExpertsMonolithic` | `trtllm_fp8_moe.py:TrtLlmFp8ExpertsMonolithic._supports_quant_scheme` 列了这一对键；路由方式在它的七种里 |
| ^^ | ^^ | DP + EP（one-sided） | `FlashInferExperts` | Monolithic 版拒绝 one-sided；`TrtLlmFp8ExpertsModular._supports_quant_scheme` 只接受分块 FP8 和 MXFP8；`FlashInferExperts` 接受。它的 `_supports_parallel_config` 上方有一条 TODO：`the per-tensor fp8 kernels don't work with MNNVL FI A2As`，函数本身仍返回真 |
| ^^ | MI300X | 任意 | `TritonExperts`；设了 `VLLM_ROCM_USE_AITER=1` 时 `AiterFp8TensorExperts` | 同 bf16 的 MI300X 行；`triton_moe.py:TritonExperts._supports_quant_scheme` 在 `supports_fp8()` 为真时接受这一对键，ROCm 的 `supports_fp8` 对 CDNA 为真 |
| FP8 分块 | H100 | TP | `TritonExperts` | `fp8.py:_get_priority_backends` 第 128–138 行，`ep_size` 为 1 时 Triton 提到最前 |
| ^^ | ^^ | TP + EP、DP + EP | `FlashInferExperts` | 同一处，`ep_size` 大于 1 时 FlashInfer CUTLASS 提到最前；`FlashInferExperts` 在 9.0 上接受分块 FP8 |
| ^^ | ^^ | DP + EP，DeepEP low-latency | `BatchedDeepGemmExperts`；DeepGEMM 不能用时 `BatchedTritonExperts` | 见正文第三章「逐个被拒的例子」；`batched_deep_gemm_moe.py:_supports_current_device` 即 `is_deep_gemm_supported()` |
| ^^ | B200 | TP、TP + EP | `TrtLlmFp8ExpertsMonolithic` | TRT-LLM 排在 FP8 表的第二位（第一位 AITER 平台不符）；Monolithic 版接受不用 all2all kernel |
| ^^ | ^^ | DP + EP（one-sided） | `TrtLlmFp8ExpertsModular` | `TrtLlmFp8ExpertsModular._supports_parallel_config` 接受 `flashinfer_nvlink_one_sided` |
| ^^ | ^^ | DP + EP，DeepEP high-throughput | `TritonOrDeepGemmExperts`；DeepGEMM 不能用时 `TritonExperts` | 两个 TRT-LLM 类都不接受 DeepEP high-throughput；`FlashInferExperts` 只在 9.0 上接受分块 FP8；下一个是 DeepGEMM 后端 |
| ^^ | MI300X | 任意 | `TritonExperts`；设了 `VLLM_ROCM_USE_AITER=1` 时 `AiterFp8BlockExperts` | 同 FP8 按张量的 MI300X 行 |
| W4A16（GPTQ） | H100 | TP | `HummingIndexedExperts`；没装 humming-kernels 时 `MarlinExperts` | `int_wna16.py:_get_priority_backends` 经 `prioritize_humming` 在 9.0 上把 Humming 挪到 Marlin 前面；不开专家并行时 `get_humming_moe_gemm_type` 返回 `indexed`；`humming-kernels` 是 `requirements/cuda.txt` 列出的依赖 |
| ^^ | ^^ | TP + EP、DP + EP | `HummingGroupedExperts`；没装时 `MarlinExperts` | 开了专家并行时 `get_humming_moe_gemm_type` 返回 `grouped_contiguous` |
| ^^ | B200 | 任意（FlashInfer NVLink two-sided 除外） | `MarlinExperts` | TRT-LLM 后端只接受 group 32 的 INT4（`trtllm_mxint4_moe.py:_supports_quant_scheme`），而且 `int_wna16.py:_backend_incompatibility_reason` 在 `may_have_bias` 为真时就排除它；10.0 上 Marlin 排在 Humming 前面；`marlin_moe.py:_supports_parallel_config` 只拒绝 two-sided |
| ^^ | MI300X | 任意 | `Int4EmulationTritonExperts`；compressed-tensors 的 W4A16 选到 `TritonWNA16Experts` | RDNA3 的两个只认 gfx11；AITER 只接受 `WNA16WeightFormat`、group 32；`check_moe_marlin_supports_config` 在 ROCm 上直接返回假；`_backend_incompatibility_reason` 对 Triton 后端在 `may_have_bias` 为真时排除（GPTQ 传真，compressed-tensors 传假）；最后的模拟实现只要求 `is_cuda_alike()` |
| NVFP4 | H100 | TP | `HummingIndexedExperts`，按 W4A16 执行并打一条警告；没装 humming-kernels 时 `MarlinExperts`，同样按 W4A16 执行 | FlashInfer TRT-LLM、FlashInfer CuTe DSL 的 NVFP4 类只认 10.x，vLLM CUTLASS 的只认 10.x 和 12.x，FlashInfer CUTLASS 的 NVFP4 要 10.0 以上，9.0 上都被拒；Humming、Marlin 的 `executed_activation_key` 对这个格式返回 `None`，第 14 项只警告 |
| ^^ | ^^ | TP + EP、DP + EP | `HummingGroupedExperts`；没装时 `MarlinExperts` | 同上，gemm 类型换成 `grouped_contiguous`；设了 `VLLM_STRICT_QUANT_SCHEME=1` 时两者都被拒，落到 `Nvfp4QuantizationEmulationTritonExperts` |
| ^^ | B200 | TP、TP + EP | `TrtLlmNvFp4ExpertsMonolithic` | `trtllm_nvfp4_moe.py:TrtLlmNvFp4ExpertsMonolithic._supports_parallel_config` 要求不用 all2all kernel、没开 EPLB；路由方式在它的七种里 |
| ^^ | ^^ | DP + EP（任意 all2all） | `TrtLlmNvFp4ExpertsModular` | Monolithic 版连 `allgather_reducescatter` 也不接受；`TrtLlmNvFp4ExpertsModular._supports_parallel_config` 无条件为真 |
| ^^ | MI300X | 任意 | `Nvfp4QuantizationEmulationTritonExperts` | NVFP4 的表里没有 ROCm 的后端；模拟实现继承 `TritonExperts` 的平台检查，ROCm 上为真 |
| MXFP4（gpt-oss） | H100 | TP、TP + EP | `OAITritonMxfp4ExpertsMonolithic` | 激活是 bf16，`_filter_by_activation` 只留激活为 bf16 的后端；TRT-LLM 要 10.x，AITER 要 ROCm；`gpt_oss_triton_kernels_moe.py:_triton_kernel_moe_supports_current_device` 接受 9.0 到 12.x；Monolithic 版要求 `dp_size` 不超过 1、路由方式是 `Renormalize` 或 `RenormalizeNaive`（gpt-oss 是后者） |
| ^^ | ^^ | DP + EP | `OAITritonExperts` | Monolithic 版拒绝 `dp_size` 大于 1；Modular 版 `_supports_parallel_config` 无条件为真 |
| ^^ | B200 | TP、TP + EP | `TrtLlmMxfp4ExpertsMonolithic` | `trtllm_mxfp4_moe.py:TrtLlmMxfp4ExpertsMonolithic` 接受（MXFP4，`None`），要求不用 all2all kernel、`dp_size` 不超过 1 |
| ^^ | ^^ | DP + EP | `TrtLlmMxfp4ExpertsModular` | Monolithic 版拒绝；同一后端的第二个类 `TrtLlmMxfp4Mxfp8ExpertsModular` 只接受 MXFP8 激活；第三个类接受任意并行配置 |
| ^^ | MI300X | TP | `OAITritonMxfp4ExpertsMonolithic`；设了 `VLLM_ROCM_USE_AITER=1` 时 `AiterW4A16ExpertsMonolithic` | CK 版的 `AiterMxfp4Experts` 只在 gfx950 上接受 MXFP4；aiter Triton 版 `aiter_mxfp4_w4a16_moe.py:_supports_current_device` 要求 AITER 打开且是 gfx942、gfx950 或 gfx1250 |
| ^^ | ^^ | DP + EP | `OAITritonExperts`；设了 `VLLM_ROCM_USE_AITER=1` 时 `AiterW4A16ExpertsMonolithic` | aiter Triton 版接受 `allgather_reducescatter`；OAI Triton 的 Monolithic 版拒绝 `dp_size` 大于 1 |

表：常见格式、GPU 与并行方式组合选到的专家实现及依据（按 vLLM v0.35.0 源码推出）

**说明**：

- **B200 上换并行方式会换类，不一定换 kernel 库**：TRT-LLM 的几个后端都是「Monolithic 版优先，开了 all2all 就落到 Modular 版」。Monolithic 版自己做路由，只能看到本卡的 token，所以只接受不做分发的配置；Modular 版只做专家计算，路由由 vLLM 做，分发交给 prepare/finalize；
- **H100 上 NVFP4 其实按 W4A16 跑**：没有一个 9.0 上的后端执行 NVFP4 的激活量化，选中的 Humming 或 Marlin 只量化权重，启动日志里有一条 `runs … activations as unquantized` 的警告。要么接受，要么设 `VLLM_STRICT_QUANT_SCHEME=1` 让它落到更慢的模拟实现；
- **很多格子取决于环境**：FlashInfer、humming-kernels 由 `requirements/cuda.txt` 装上；DeepGEMM 随 vLLM 的 wheel 分发，能不能用取决于运行时找不找得到 12.9 以上的 nvcc；AMD 上 AITER 要显式打开。排查时先看 DEBUG 日志，被拒的每一个类都有一条理由；
- **表里没列的组合**照同样的步骤推：拿到这一层的两个量化键、激活格式和并行配置，按本附录第 4 节的候选表从前往后，对每个专家类过一遍 14 项检查。

### 8. 自动选择失败时的报错

| oracle | 选不到时 |
|---|---|
| 不量化 | `NotImplementedError("No Unquantized MoE backend supports the deployment configuration.")` |
| FP8 | CUDA、ROCm 上抛 `NotImplementedError`；其他平台返回 `(Fp8MoeBackend.NONE, None)`，留给硬件插件处理 |
| INT8 | `NotImplementedError`，消息里带权重键和激活键，并提示设 `VLLM_LOGGING_LEVEL=DEBUG` 看每个后端的理由 |
| MXFP4 | `NotImplementedError`，消息里列出全部候选和每条拒绝理由 |
| INT4 权重 + FP8 激活 | `NotImplementedError`，消息里是每个专家类的拒绝理由 |
| MXFP8 | `ValueError("No MXFP8 MoE backends available.")` |
| NVFP4 | `NotImplementedError`，不带各候选的理由 |
| INT4 / INT8 权重 + 16 bit 激活 | `NotImplementedError`，消息里带权重键和激活键，不带各候选的理由 |

表：各 oracle 自动选择失败时的行为

**说明**：

- 候选表走完没有后端答应，结果就是报错。表尾的模拟实现也只是一个候选，要自己通过 `is_supported_config`；
- 多数 oracle 的错误消息不带拒绝理由，理由在 debug 日志里：`try_backend` 每拒绝一个类就 `logger.debug_once` 一条。排查「为什么没选中某个后端」的第一步是把日志级别调到 DEBUG 重新启动；
- 手动指定时的 `ValueError` 带最后一个被问的专家类的理由。一个后端对应几个专家类时，前面几个类的理由同样只在 debug 日志里。

两组环境变量也会改变 FP8 的自动选择：`VLLM_USE_DEEP_GEMM`、`VLLM_MOE_USE_DEEP_GEMM` 两个里有一个被显式设置时，两个都为真就直接选 DeepGEMM，有一个为假就把 DeepGEMM 从候选里去掉；`VLLM_ROCM_USE_AITER`、`VLLM_ROCM_USE_AITER_MOE` 对 AITER 起类似的作用。

### 9. 各后端对专家权重的转换

| 选中的后端 | 对 `w13_weight`、`w2_weight` 做什么 |
|---|---|
| Triton | `.contiguous()`，摆法不变 |
| FlashInfer CUTLASS | 带门控时把 `w13` 的前后两半对调：kernel 要的顺序是 up 在前、gate 在后 |
| FlashInfer CuTe DSL（Hopper） | 把 gate、up 按 32 行一组交错排列，让 kernel 收尾阶段的每个线程同时拿到一对（up，gate） |
| FlashInfer TRT-LLM | 中间维补零到 128 的倍数，转成块布局 |
| AITER | 调 `rocm_aiter_ops.shuffle_weights` 重排，并在张量上打 `is_shuffled` 标记 |
| MoonEP | 把权重拆成 gate、up、down 三个按全局专家编号寻址的张量 |

表：未量化时各后端对专家权重的转换

转换之后，层上的参数就只有选中的那个 kernel 能读。这是「专家实现在构造时定、之后不能换」的原因，和低比特线性层选中 kernel 之后重排权重是同一件事。FP8 的转换多一层间接：`convert_to_fp8_moe_kernel_format` 去专家类上找静态方法 `prepare_fp8_weights`，有就调它，没有就原样使用。把转换写在专家类上而不是 oracle 的分支里，好处是树外的专家类也能带自己的权重布局。

尺寸的取整发生得更早。`UnquantizedFusedMoEMethod.maybe_roundup_sizes` 在分配参数之前调 `unquantized_round_up_hidden_size_and_intermediate_size`：TRT-LLM 把中间维取整到 128 的倍数，FlashInfer CuTe DSL 取整到 32，AITER 取整到 64 或 128。跨卡通信库也可能要求隐藏维取整（`maybe_roundup_layer_hidden_size`）。所以后端必须在 `create_weights` 之前选好。

### 10. 默认的分块参数

没有调优文件时，`get_default_config` 有三个分支：FP8 分块、INT4/INT8 权重的 `moe_wna16` kernel、其余（bf16、fp16、按张量的 FP8）。第一个和第三个这样分段：

| 参数 | FP8 分块（CUDA） | bf16、fp16、按张量的 FP8 |
|---|---|---|
| `BLOCK_SIZE_M` | M ≤ 64 取 16；更大取 64 | M ≤ 32 取 16；M ≤ 96 取 32；M ≤ 512 取 64；更大取 128 |
| `BLOCK_SIZE_N` | M ≤ 8 取 64；更大取量化块的行数 128 | M ≤ 64 取 64；更大取 128 |
| `BLOCK_SIZE_K` | 量化块的列数 128 | FP8 或 M ≤ 64 取 128；否则 64 |
| `GROUP_SIZE_M` | M ≤ 16 取 1；更大取 32 | M ÷ E 大于 128 时取 16；否则 1 |
| `num_warps` | 4 | M ≤ 128 取 4；更大取 8 |
| `num_stages` | M ≤ 4 取 4；更大取 3 | M ≤ 32 取 4；更大取 3 |

表：`get_default_config` 的默认分块参数（CUDA）

`GROUP_SIZE_M` 是相邻几个行块编成一组，让它们在二级缓存里复用同一块权重。源码注释的解释是：小 batch 受访存限制，大 batch 受计算限制，所以 batch 越大块越大、warp 越多。

### 11. MoE 层的测试文件

`tests/kernels/moe/` 下有 84 个 `test_*.py`。和 MoE 层上下两篇各章对应的：

| 测什么 | 文件 |
|---|---|
| 排序与补齐、permute / unpermute | `test_moe_align_block_size.py`<br/>`test_moe_permute_unpermute.py` |
| 路由 | `test_fused_topk.py`<br/>`test_grouped_topk.py`<br/>`test_routing.py` |
| prepare/finalize × 专家实现的组合 | `test_modular_kernel_combinations.py`<br/>工具在 `modular_kernel_tools/` |
| 单个专家实现 | `test_cutlass_moe.py`<br/>`test_deepgemm.py`<br/>`test_batched_moe.py`<br/>`test_trtllm_bf16_moe.py` 等 |
| oracle 的选择 | `test_moe_kernel_oracle.py`<br/>`test_unquantized_backend_selection.py` |
| 整层 | `test_moe.py`<br/>`test_moe_layer.py` |

表：`tests/kernels/moe/` 里和 MoE 层上下两篇各章对应的测试文件

[^q0]: 拆成两次。第一次在构造模型时：`quant_method.__init__` 调对应量化格式的 `select_*_moe_backend`，按量化格式、GPU 型号、并行与跨卡通信方式选出一个专家类。权重加载之后按它的要求重排，从此不能再换。第二次在每一步：`TritonExperts.apply` 按这一步的 token 数查分块参数（覆盖值 → 用户目录 → 自带的调优文件取最近的键 → 默认值），同样每步才定的还有要不要排序、`TritonOrDeepGemmExperts` 用哪个 kernel、共享专家走哪种重叠。每步的决定不能改变权重和输入的摆法；录进 CUDA Graph 时只在录制时做一次，按录的行数定。详见[第二章](#二一个部署的两次决定)、[第五章](#五每步按-token-数定分块参数)。

[^q1]: 候选表按 GPU 和配置排出先后，逐个问专家类 14 项检查，第一个全过的胜出。几个常见结果：H100 上 FP8 分块只开张量并行选 `TritonExperts`，专家分到多张卡选 `FlashInferExperts`；B200 上 FP8 分块只开张量并行选 `TrtLlmFp8ExpertsMonolithic`，用 FlashInfer one-sided 时选 `TrtLlmFp8ExpertsModular`；H100 上 NVFP4 选 Humming，激活不量化；gpt-oss 的 MXFP4 在 H100 上选 OAI Triton 的 kernel，在 B200 上选 TRT-LLM；MI300X 上默认落到 Triton，设了 `VLLM_ROCM_USE_AITER=1` 才用 AITER。候选的先后只有一部分在源码里写了原因。详见[第三章](#三构造时怎样选出专家实现)、[第四章](#四常见部署选到哪个专家实现)。

[^q2]: 写一个 `FusedMoEExpertsModular` 的子类（kernel 自己做路由的继承 `FusedMoEExpertsMonolithic`），实现九个方法：六个能力声明 `activation_format`、`_supports_current_device`、`_supports_no_act_and_mul`、`_supports_quant_scheme`、`_supports_activation`、`_supports_parallel_config`，以及每步用到的 `workspace_shapes`、`apply`、`finalize_weight_and_reduce_impl`。权重要换摆法时，FP8 写静态方法 `prepare_fp8_weights`，其他格式改对应 oracle 的 `convert_to_*_kernel_format`。登记在对应格式的 oracle 文件里：枚举、`backend_to_kernel_cls`、候选表的位置、名字的映射，名字还要加进 `vllm/config/kernel.py` 的 `InTreeMoEBackend`。树外插件不改仓库：平台类重写 `get_moe_backends()`（v0.35.0 只有 FP8 的 oracle 会查它），或者用 `CustomOp.register_oot`、`PluggableLayer.register_oot` 换掉更大的一块。详见[第七章](#七接进-vllm加一种专家实现)。
