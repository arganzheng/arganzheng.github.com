---
layout: post
series: operator-development
title: "算子开发（08）：MoE 层（下）：选择、调参与接入"
subtitle: "The MoE Layer, Part 2: Choosing an Expert Implementation, Per-Step Tuning and Integration"
date: 2026-09-09 12:00:00 +0800
tags: [Operator, Kernel, vLLM, MoE, Quantization, AI-Infra]
catalog: true
updated: 2026-12-20
---

> **更新 @2026-12-20**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。

[《MoE 层（上）：算什么、怎样分段、现有实现》](/moe-layer-operators-computation-and-implementations.html)讲了 MoE（Mixture of Experts，混合专家）层算什么、vLLM 把它拆成哪几段、`experts/` 下的几种专家实现各怎么做。同一个模型在不同的机器、不同的部署方式下会用到不同的专家实现：按 128 × 128 分块量化的 FP8 模型在 H100 上只开张量并行时用 Triton 写的 `TritonExperts`，开了专家并行就换成 [FlashInfer](# "tip: 一个 LLM 推理 kernel 库。它的 fused_moe 模块里有 CUTLASS 写的分组矩阵乘，也有来自 TensorRT-LLM 的整层 MoE kernel（vLLM 源码里称为 TRTLLM-Gen）。") 里用 [CUTLASS](# "tip: NVIDIA 的 C++ 模板库，用来组装 GEMM kernel。") 写的 `FlashInferExperts`；同一个模型放到 B200 上，又换成 FlashInfer 里来自 TensorRT-LLM 的 `TrtLlmFp8ExpertsMonolithic`。

MoE 层同时绑着三样东西：专家权重的布局、跨卡通信方式、本步的 token 数。前两样在构造模型时就定了，第三样每一步才知道。所以「用哪个实现」不是一次定下的。本文的核心问题是：

> **一个 MoE 层的「用哪个实现」是怎样拆成几次决定的，各在什么时候做？[^q0] 给定量化格式、GPU 型号和并行方式，自动选择会选中哪个专家实现，依据是什么？[^q1] 要给 vLLM 加一种专家计算的实现，要写哪个类、实现哪些方法、在哪里登记？[^q2]**

本文用到上篇的这几样东西：

- **四段与两种接口**：一层分成路由、prepare、专家计算、finalize 四段，prepare 和 finalize 由同一个类实现；专家段有 Modular（拿路由选好的 `topk_ids`、`topk_weights`）和 Monolithic（拿路由分数 `router_logits`，自己做路由）两种接口（[《MoE 层（上）：算什么、怎样分段、现有实现》的「四段与两种接口」](/moe-layer-operators-computation-and-implementations.html#1-四段与两种接口)）；
- **激活格式**：prepare 输出、专家段读入的数据摆法，有 `Standard`、`BatchedExperts`、`PaddedStandard` 三种，由跨卡通信方式决定（例如 [DeepEP](# "tip: DeepSeek 开源的 MoE 跨卡分发与合并通信库，有 high-throughput、low-latency 等几种模式。") 的 low-latency 模式收到的数据是每个专家一格，即 `BatchedExperts`）；专家类声明的格式要包含 prepare 输出的格式（[「激活格式：收到的数据怎么摆」](/moe-layer-operators-computation-and-implementations.html#2-激活格式收到的数据怎么摆)）；
- **能力声明**：每个专家类用 `_supports_current_device`、`_supports_quant_scheme`、`_supports_parallel_config` 等六个方法声明自己能做什么（[「基类要实现的方法与参数」](/moe-layer-operators-computation-and-implementations.html#2-基类要实现的方法与参数)）；
- **现有的专家实现**：vLLM 自己的 Triton kernel（`TritonExperts`），外部库 [DeepGEMM](# "tip: DeepSeek 开源的 FP8 矩阵乘库，kernel 在运行时按形状 JIT 编译。")，vLLM 和 FlashInfer 各自的 CUTLASS 分组矩阵乘，FlashInfer 的 TRT-LLM 整层 kernel，只量化权重的 [Marlin](# "tip: 做「权重低比特、激活 16 bit」矩阵乘的 kernel，权重解包和矩阵乘在同一个 kernel 里。")、外部库 [Humming](# "tip: 一个外部的低比特矩阵乘 kernel 库（pip 包 humming-kernels），vLLM 用它跑量化权重的线性层和 MoE。")、AMD 的 [AITER](# "tip: AMD 的 ROCm 算子库。vLLM 在 MI300 一类 GPU 上用它的 MoE kernel，要设 VLLM_ROCM_USE_AITER=1 才启用。")，以及它们的 batched 版（[「现有的专家实现」](/moe-layer-operators-computation-and-implementations.html#六现有的专家实现)）。

全文用到的符号和上篇相同，沿用 vLLM 源码里的字母。真实尺寸用 Mixtral-8x7B，因为 vLLM 自带的分块参数文件里，它的专家尺寸有现成的一份，第四章要用：

| 符号 | 含义 | Mixtral-8x7B |
|---|---|---:|
| M | 本步进入这一层的 token 数 | 每步不同 |
| E | 专家数 | 8 |
| top_k | 每个 token 选几个专家 | 2 |
| K | 隐藏维度（FFN 的输入、输出宽度） | 4096 |
| N | FFN 的中间维度 | 14336 |

表：MoE 层的五个尺寸

## 一、总览

本文按**决定发生的先后**组织。第二章讲构造模型时的那一次：按量化格式分的 oracle 怎样排候选、怎样逐个询问专家类。第三章把第二章的规则代进常见部署，给出 H100、B200、MI300X 上几种量化格式各选到谁，以及候选顺序背后有哪些写明了的原因。第四章讲每一步才定的事：按 token 数取分块参数，共享专家和跨卡合并怎样重叠。第五、六章是落地：加一种实现要写什么，怎么测。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：从构造时选专家实现，到每步定参数，再到自己加一种实现
flowchart TB
    subgraph GA["选择（第二至四章）"]
        direction TB
        C2["<b>构造时：选专家实现（第二章）</b><br/>• 按量化格式分的 oracle<br/>• 候选顺序与 is_supported_config 的 14 项检查<br/>• 手动指定与选不到时的报错"]
        C3["<b>常见部署选到谁（第三章）</b><br/>• 部署条件换算成 oracle 的输入<br/>• 候选顺序背后的依据<br/>• 格式 × GPU × 并行的判断表"]
        C4["<b>每步：查分块参数（第四章）</b><br/>• 按 token 数 M 取最近的键<br/>• 369 个调优 JSON 与默认配置<br/>• 共享专家与跨卡合并的重叠<br/>• CUDA Graph 捕获时 M 固定"]
        C2 -- "把规则代进具体部署" --> C3
        C3 -- "实现定了，参数还没定" --> C4
    end
    subgraph GB["落地（第五、六章）"]
        direction TB
        C5["<b>接进 vLLM（第五章）</b><br/>• 写一个 FusedMoEExpertsModular 子类<br/>• 在 oracle 里登记，树外插件的入口"]
        C6["<b>测试与验收（第六章）</b><br/>• 组合测试与参考实现<br/>• 容忍度，怎样确认选中了谁"]
        C5 -- "写完怎么验" --> C6
    end
    C4 -- "自己加一种" --> C5
    classDef decide fill:#e8f5e9,stroke:#2e7d32
    classDef land fill:#f3e5f5,stroke:#6a1b9a
    class C2,C3,C4 decide
    class C5,C6 land
```

**说明**：

- **选择 ① 构造时**：`fused_moe/oracle/` 怎样选出一个专家实现类（[第二章](#二构造时的决定选专家实现)）。
- **选择 ② 常见部署**：H100、B200、MI300X 上六种量化格式、几种并行方式各选到哪个专家类，候选顺序里哪些调整有源码注释给出原因（[第三章](#三常见部署选到哪个专家实现)）。
- **选择 ③ 每步**：`try_get_optimal_moe_config` 怎样按 token 数取分块参数，共享专家每步和谁重叠（[第四章](#四每步的决定按-token-数查分块参数)）。
- **落地 ① 接进 vLLM**：新增一种专家实现的步骤和骨架代码（[第五章](#五接进-vllm加一种专家实现)）。
- **落地 ② 测试与验收**：`tests/kernels/moe/` 的组织和比较对象（[第六章](#六测试与验收)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 构造时的决定 | 选择发生在哪里<br/>oracle 基类<br/>`is_supported_config` 的检查顺序<br/>各格式的候选顺序<br/>跨卡通信怎样筛掉候选<br/>手动指定<br/>选不到时<br/>选中之后的权重转换 |
| 三 | 常见部署选到谁 | 部署条件怎样换算成 oracle 的输入<br/>候选顺序的依据<br/>FP8 分块格式的判断过程<br/>判断表 |
| 四 | 每步的决定 | 取配置的入口<br/>查找顺序<br/>文件名与内容<br/>默认配置<br/>每步定下的其他事<br/>共享专家与跨卡合并的重叠<br/>和 CUDA Graph 的关系 |
| 五 | 接进 vLLM | 四步<br/>骨架代码<br/>在 oracle 里登记<br/>树外插件 |
| 六 | 测试与验收 | 测试目录<br/>组合测试<br/>容忍度<br/>确认选中了谁 |
| 七 | 本文小结 |  |
| 八 | 自测 | 7 道题 |

表：本文的章节安排

## 二、构造时的决定：选专家实现

### 1. 选择发生在哪里

一个 MoE 层的 `RoutedExperts` 构造时要拿到一个 `quant_method`：模型没量化时是 `UnquantizedFusedMoEMethod`，量化模型由量化配置给出（FP8 checkpoint 是 `Fp8MoEMethod`，以此类推）。选择专家实现的调用就在这个对象的 `__init__` 里：

```python title="vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py：UnquantizedFusedMoEMethod.__init__（v0.35.0，节选）"
def __init__(self, moe: FusedMoEConfig):
    super().__init__(moe)
    self.unquantized_backend, self.experts_cls = select_unquantized_moe_backend(
        moe_config=self.moe,
    )
```

这时权重还没加载，选出来的只是一个类。整个过程分三个时间点：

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

`fused_moe/oracle/` 下每种量化格式一个文件，各有一个 `select_*_moe_backend` 函数：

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

### 2. oracle 基类

`oracle/base.py` 的 `MoEKernelOracle` 是公共基类，九个文件里有八个各定义了一个子类（`w4a8.py` 还没有，它直接调专家类的 `is_supported_config`）。基类的文档字符串说明了现状：各 oracle 目前只需要提供 `name` 和 `backend_to_kernel_cls`，其余方法是迁移的目标，「仍按模块各自实现，所以只声明、不强制」。基类声明的 `select_backend` 默认抛 `NotImplementedError`，实际的选择流程写在各文件的模块级函数 `select_*_moe_backend` 里，基类提供的是它们共用的三个零件：

**1、`try_backend`：问一个后端的各个专家类，返回第一个答应的。**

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

- 一个后端枚举值可以对应几个专家类，`backend_to_kernel_cls` 按优先顺序返回它们。例如 FlashInfer TRT-LLM 后端是 `[Monolithic 版, Modular 版]`，Humming 后端是 `[BatchedHummingGroupedExperts, HummingGroupedExperts, HummingIndexedExperts]`；
- [循环](#tb-loop)对每个类调 `is_supported_config`，传进去的是这一层的 `FusedMoEConfig`、权重和激活的量化键、以及这一层的激活格式；
- `Rejection` 是一个类型别名：`tuple[type[mk.FusedMoEExperts], str | None]`，即（被拒的专家类，理由）。返回值的第二项是在赢家之前被拒的全部记录，一类一条；
- 被拒只记一条 debug 日志，要不要因此报错由调用方决定。

**2、`return_or_raise`：同样的询问，没有类答应时抛 `ValueError`。** 部署者手动指定后端时用它。错误消息由 `make_log_unsupported` 拼出，带最后一条拒绝理由：

```python title="vllm/model_executor/layers/fused_moe/oracle/base.py：MoEKernelOracle.make_log_unsupported（v0.35.0，节选）"
since = f" since {reason}" if reason else ""
lora = "LoRA " if is_lora else ""
name = backend.value if backend_name is None else backend_name
return (
    f"{self.name} MoE {lora}backend '{name}' does not support the "
    f"deployment configuration{since}."
)
```

**3、`make_moe_kernel`：选定专家类之后拼装。** 这是 `base.py` 里的一个模块级函数：调 `maybe_make_prepare_finalize(...)` 构造 prepare/finalize，检查 `experts_cls.activation_format().is_superset(prepare_finalize.activation_format)`，格式是 batched 时取 `max_num_tokens_per_rank()` 和 `num_dispatchers()`，构造专家对象，返回 `mk.FusedMoEKernel(prepare_finalize, experts)`。

### 3. `is_supported_config` 的检查顺序

每个专家类回答「这个部署我能不能做」的方法是基类 `FusedMoEExperts.is_supported_config`。它按固定的顺序做 14 项检查，第一项不满足就返回 `(False, 理由)`：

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

自动选择（`--moe-backend auto`，默认值）时，各 oracle 先排出一个有序的候选表，再从前往后 `try_backend`，第一个有专家类答应的后端胜出。候选表的排法各文件不同：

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
- 这些顺序里有源码注释给出理由的：Hopper 上不量化时「其余两个 FlashInfer 的未量化 MoE kernel 比 Triton 慢」；Blackwell + DeepEP v2 时 TRT-LLM 提前，因为 DeepEP v2 按最坏情况分配、带无效行，而 TRT-LLM 的 kernel 按 tile 跳过无效行，其他后端会把所有行都算一遍。全部调整和各自的依据见[第三章的「候选顺序的依据」](#2-候选顺序的依据)。

用 Hopper 上的两个部署走一遍 FP8 的流程。模型是按 128 × 128 分块的 FP8（权重键 `kFp8Static128BlockSym`，激活键 `kFp8Dynamic128Sym`），256 个专家，门控 SiLU：

**情形一：H100 单卡，`--moe-backend auto`。** `_get_priority_backends` 走到「Hopper + 分块 FP8」的分支，没开专家并行，Triton 被提到最前。`try_backend(TRITON)` 问 `TritonExperts`：平台是 CUDA，通过；激活带门控，通过；量化键这一对在它的列表里（CUDA 平台对 FP8 的要求是 compute capability 8.9 以上），通过；并行配置全部接受；激活格式方面，这一层是 `Standard`，它声明 `PaddedStandard`，包含；它自己加的检查，256 向上取整到 32 的倍数还是 256，小于 1024，通过。第一个候选就选中，后面的不再问。

**情形二：同样的模型，开了专家并行和数据并行，`--all2all-backend deepep_low_latency`。** 这一层的激活格式变成 `BatchedExperts`；专家并行时 FlashInfer CUTLASS 被提到最前。候选里声明 `Standard` 或 `PaddedStandard` 的专家类（`FlashInferExperts`、`TritonOrDeepGemmExperts`、`TritonExperts`、`MarlinExperts` 等）即使前面的检查都过了，也过不了第 11 项，因为 `BatchedExperts` 只和自己兼容。能答应的只剩声明 `BatchedExperts` 的：Humming 后端里的 `BatchedHummingGroupedExperts`、Batched DeepGEMM、Batched Triton。它们之间谁胜出，看表里的先后和各自的平台、量化格式检查；`BatchedTritonExperts` 在 CUDA 上支持这一对量化键，排在最后兜底。按候选表推下去的结果见[第三章的「FP8 分块格式的判断过程」](#3-fp8-分块格式的判断过程)：Humming 的 batched 类在 gemm 类型的检查上被拒，DeepGEMM 能用时选中 `BatchedDeepGemmExperts`。

### 5. 跨卡通信方式怎样筛掉候选

情形二说明了跨卡通信方式对专家实现的限制走的是两条路：

| 通信方式（`--all2all-backend`） | 这一层的激活格式 | 还能选的专家类 |
|---|---|---|
| 不用 all2all kernel<br/>`allgather_reducescatter`<br/>`deepep_high_throughput`<br/>FlashInfer NVLink 两种<br/>`moonep`、`mori` | Standard | 声明 `Standard` 或 `PaddedStandard` 的，再扣掉 `_supports_parallel_config` 不接受这种通信方式的 |
| `deepep_v2` | PaddedStandard | 只有声明 `PaddedStandard` 的：`TritonExperts`、`DeepGemmExperts`、TRT-LLM 的 Modular 版、Humming 的两个 |
| `deepep_low_latency`<br/>`nixl_ep`<br/>`mooncake_ep`<br/>`alltoall_batched` | BatchedExperts | 只有声明 `BatchedExperts` 的：各家的 batched 版 |

表：跨卡通信方式对可选专家实现的限制

`_supports_parallel_config` 是第二道筛子，各类写的条件不同。几个例子：`CutlassExpertsFp8` 不接受 DeepEP high-throughput 和两种 FlashInfer NVLink（源码注释写的是它们分发之后的布局和 Standard 格式的分组矩阵乘不兼容）；`MarlinExperts` 只不接受 FlashInfer NVLink two-sided；`AiterExperts` 不接受两种 FlashInfer NVLink；`TritonExperts` 和 `DeepGemmExperts` 全部接受。

### 6. 手动指定：`--moe-backend`

`vllm/config/kernel.py` 的 `KernelConfig.moe_backend` 对应命令行的 `--moe-backend`。它的类型是 `MoEBackend = InTreeMoEBackend | str`：`InTreeMoEBackend` 是一个有 26 个值的 `Literal`（`auto`、`triton`、`batched_triton`、`deep_gemm`、`cutlass`、`flashinfer_trtllm`、`flashinfer_cutlass`、`flashinfer_cutedsl`、`marlin`、`humming`、`aiter`、`emulation` 等），另外接受硬件插件登记的名字。传进来的名字先转成小写、把 `-` 换成 `_`，再由 `validate_moe_backend` 检查：既不在这 26 个里，也不在当前平台的 `get_moe_backends()` 里，就抛 `ValueError`。

这个名字是跨量化格式通用的，每个 oracle 要把它翻译成自己的枚举值。翻译不了就报错：

```python title="vllm/model_executor/layers/fused_moe/oracle/unquantized.py：map_unquantized_backend（v0.35.0）"
def map_unquantized_backend(runner_backend: MoEBackend) -> UnquantizedMoeBackend:
    """Map user's MoEBackend to UnquantizedMoeBackend."""
    mapping = {
        "triton": UnquantizedMoeBackend.TRITON,
        "batched_triton": UnquantizedMoeBackend.BATCHED_TRITON,
        "flashinfer_trtllm": UnquantizedMoeBackend.FLASHINFER_TRTLLM,
        "flashinfer_cutlass": UnquantizedMoeBackend.FLASHINFER_CUTLASS,
        "flashinfer_cutedsl": UnquantizedMoeBackend.FLASHINFER_CUTEDSL,
        "aiter": UnquantizedMoeBackend.AITER,
    }
    if backend := mapping.get(runner_backend):
        return backend
    raise ValueError(
        f"moe_backend='{runner_backend}' is not supported for unquantized MoE. "
        f"Expected one of {list(mapping.keys())}."
    )
```

**说明**：

- 对一个 bf16 模型写 `--moe-backend deep_gemm`，走到这里抛 `ValueError`：DeepGEMM 只做 FP8，未量化的映射表里没有它；
- 有一组例外。`select_unquantized_moe_backend` 在翻译之前先判断：名字是 `humming`、`marlin`、`rdna3`、`rdna3_int4_int8` 这四个只做量化的后端之一时，不报错，按 `auto` 处理。源码注释给的理由是量化模型里也会有没量化的 MoE 层（被排除在量化之外的层，或者量化模型的未量化 MTP 草稿头），不应该因为它们让整个模型起不来；
- 激活格式是 batched 时，名字会被换成对应的 batched 版：未量化的 `triton` 换成 `BATCHED_TRITON`，FP8 的 `deep_gemm`、`triton`、`cutlass` 分别换成各自的 batched 版；
- 翻译成功后调 `return_or_raise`。指定的后端不支持当前部署时直接报错，不退回自动选择。

还有两组环境变量在自动选择里起作用，都写在 `select_fp8_moe_backend` 里：`VLLM_USE_DEEP_GEMM`、`VLLM_MOE_USE_DEEP_GEMM` 两个里有一个被显式设置时，两个都为真就直接选 DeepGEMM，有一个为假就把 DeepGEMM 从候选里去掉；`VLLM_ROCM_USE_AITER`、`VLLM_ROCM_USE_AITER_MOE` 对 AITER 起类似的作用。

### 7. 选不到时

自动选择把候选表走完都没有后端答应时，各 oracle 的行为不完全一样：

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

选择机制的几种设计（有序表首个命中、全部求值取最高、静默回退与报错）之间的比较，见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

### 8. 选中之后：权重转换

专家类选定以后，权重才加载；加载完再按选中的后端转换。未量化的转换函数是 `convert_to_unquantized_kernel_format`：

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

## 三、常见部署选到哪个专家实现

第二章的规则（候选顺序、按平台和配置的调整、14 项检查）合在一起，决定一个具体部署选到哪个专家类。这一章先把「部署」换算成 oracle 实际读到的输入，再列出候选顺序各项调整的依据，然后用 FP8 分块格式走一遍判断过程，最后给出判断表。

### 1. 部署条件怎样换算成 oracle 的输入

oracle 不直接看「H100、8 卡、DeepSeek-V3」这样的描述，它读的是下面这几样：

| 部署条件 | oracle 读到的 | 在哪里被读 |
|---|---|---|
| GPU 型号 | 平台和 compute capability：H100、H200 是 9.0，B200 是 10.0；AMD 的 MI300X 是 gfx942 | 各专家类的 `_supports_current_device`，以及排候选表时的平台判断 |
| checkpoint 的量化格式 | 权重键和激活键（`QuantKey`），由量化方法类在 `__init__` 里传给 `select_*_moe_backend` | `_supports_quant_scheme` |
| 并行方式 | `FusedMoEParallelConfig` 的 `ep_size`、`dp_size`、`use_all2all_kernels`、`all2all_backend` | `_supports_parallel_config`，FP8 的排表函数 |
| 跨卡通信方式 | 这一层的激活格式 | 第 11 项检查 `is_superset` |
| 装了哪些库 | FlashInfer、DeepGEMM、Humming、AITER 能不能用 | 各专家类的 `_supports_current_device` |
| 模型结构 | 激活函数、路由方式、专家数 | 第 3、8 项检查，各类加的专家数上限 |

表：部署条件与 oracle 读到的输入

**并行方式**。下文的判断表用四种写法，它们在 `FusedMoEParallelConfig.make`（`fused_moe/config.py`）里换算成这样：

| 写法 | `ep_size` | `use_all2all_kernels` | `--all2all-backend auto` 解析成 | 激活格式 |
|---|---|---|---|---|
| TP：只开张量并行 | 1 | 否 | 不用 | Standard |
| TP + EP：张量并行加 `--enable-expert-parallel`，数据并行为 1 | TP 的大小 | 否 | 不用 | Standard |
| DP + EP：数据并行大于 1，加 `--enable-expert-parallel` | DP × TP | 是 | H100：`allgather_reducescatter`<br/>单机 x86 HGX B200：`flashinfer_nvlink_one_sided` | Standard |
| DP + EP，`--all2all-backend deepep_low_latency` | DP × TP | 是 | 不解析，按指定的 | BatchedExperts |

表：四种并行写法换算成的 MoE 并行配置（vLLM v0.35.0）

**说明**：

- 开了专家并行时，`make` 把数据并行、张量并行的卡数乘起来当作 `ep_size`，MoE 层内部不再按张量并行切专家（`tp_size` 置 1）；
- `use_all2all_kernels` 要求开了专家并行，并且数据并行、[PCP](# "tip: prefill context parallel，vLLM 的一种并行方式：把 prefill 序列的计算拆给多个 rank。")、序列并行至少有一个大于 1。所以 TP + EP 不用 all2all kernel，prepare/finalize 是单卡的那一个；
- `auto` 的解析在 `config/parallel.py` 的 `_resolve_all2all_backend`：只有 `_prefers_one_sided_all2all` 为真（GB200 一类的 ARM 机柜，或者整个部署在一台 x86 [HGX](# "tip: NVIDIA 的 8 卡服务器平台，卡间用 NVLink 互连。") B200 / B300 上）并且装的 FlashInfer 有 one-sided 通信时，才解析成 `flashinfer_nvlink_one_sided`，其余都是 `allgather_reducescatter`。

**量化格式**。判断表用六种常见格式：未量化的 bf16，[ModelOpt](# "tip: NVIDIA 的模型量化工具 TensorRT Model Optimizer，能导出 FP8、NVFP4 等格式的 checkpoint。") 导出的 FP8 和 NVFP4，DeepSeek-V3 一类的分块 FP8，[GPTQ](# "tip: 一种只量化权重的训练后量化方法，checkpoint 里存 4 bit 或 8 bit 整数权重和每组的 scale。") 的 W4A16，gpt-oss 的 MXFP4。NVFP4、MXFP4 都是 4 bit 浮点、按小块共用 scale 的格式，见[《低比特线性层》的「微缩放格式」](/low-bit-linear-layer-operators.html#8-微缩放格式mxfp4nvfp4mxfp8mxfp6)。它们传给 oracle 的键是：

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

- FP8 分块的权重键是按块形状现算的（`create_fp8_quant_key`）。张量并行切开中间维之后，每张卡上的中间维仍是 128 的倍数时，键就是 `kFp8Static128BlockSym`；不是倍数时 `resolve_fp8_moe_weight_block_shape` 会把块细分或把切片补齐，键随之改变，下面的判断表不适用；
- GPTQ 的量化方法类传给 oracle 的 `may_have_bias` 是真（`auto_gptq.py`），compressed-tensors 的 W4A16 传的是假。这一点会在 MI300X 上改变结果（判断表 W4A16 那几行）。

### 2. 候选顺序的依据

第二章「各格式的候选顺序」那张表里，基础顺序本身没有注释说明为什么这样排。按平台和配置做的调整分三种情况：注释写了原因的；注释只写了偏好、没有附基准的；注释只写了偏好，但从相关类的接口能推出原因的。逐条列出：

| 调整 | 源码怎么写的 | 位置（v0.35.0） |
|---|---|---|
| Hopper（9.0）+ FP8 分块：`ep_size` 为 1 时 Triton 提到最前，大于 1 时 FlashInfer CUTLASS 提到最前 | `On Hopper for Block Fp8, prefer Triton for TP and FI CUTLASS for EP.` 注释只写了偏好，没有附基准；`docs/design/moe_kernel_features.md` 也没有讲 | `oracle/fp8.py:128–138`，`_get_priority_backends` |
| Blackwell（10.x）+ DeepEP v2 + FP8 分块：TRT-LLM 提到最前 | `With DeepEP v2 contiguous layout (do_expand=False), tensors are worst-case allocated with padding. TrtLLM's tile-level skipping avoids wasted compute on padding rows; other backends process all rows.` | `oracle/fp8.py:116–126` |
| Hopper 上不量化：FlashInfer CuTe DSL 插到最前，TRT-LLM 和 FlashInfer CUTLASS 挪到最后 | `On Hopper (SM90), prefer the FlashInfer CuTe-DSL kernels. The other FlashInfer unquantized MoE kernels are slower than Triton there.` 没有给数字 | `oracle/unquantized.py:80–85` |
| 不量化、`dp_size` 大于 1：FlashInfer CUTLASS 挪到最后 | `HACK: Qwen3.5 has crash with FLASHINFER_CUTLASS BF16 if DEP.` 是为一个模型的崩溃做的临时绕开 | `oracle/unquantized.py:87–91` |
| 不量化、激活是 SWIGLUOAI：两个 FlashInfer 后端挪到最后 | `unquantized FlashInfer aliases SWIGLUOAI to plain Swiglu ... Route to Triton's swigluoai_and_mul until that's plumbed through.` FlashInfer 那边会把这种激活当成普通 SwiGLU 算 | `oracle/unquantized.py:93–99` |
| Humming 只在 9.0 上排到 Marlin 前面 | `_HUMMING_PREFERRED_CAPABILITIES = frozenset({90})`，注释是 `Compute capabilities where Humming outranks Marlin.` 只写了偏好，没有附基准 | `quantization/utils/humming/priority.py:10–11` |
| MXFP4（gpt-oss）在 11.x、12.x 上：Triton 挪到 Batched Marlin 之后 | `Consumer Blackwell: the OAI Triton kernels run but their 99KB shared memory budget caps them at small tiles, so MARLIN prefills ~10% faster at equal decode throughput. Jetson Thor (SM110): MARLIN stays the default as it has not been benchmarked.` | `oracle/mxfp4.py:451–463` |
| 同一个 TRT-LLM 后端里 Monolithic 版排在 Modular 版前面 | `NOTE: prefer Monolithic > Modular, so return Monolithic first.` 注释只写了偏好；原因可以从两个类的接口推出，见表后 | `oracle/nvfp4.py:103`（这一处原文拼作 `Monolthic`），`oracle/mxfp4.py:247`、`277` |
| FP8 的两个 vLLM CUTLASS 后端在 `Fp8MoEMethod` 下被去掉 | `Fp8MoEMethod` 调用时传 `allow_vllm_cutlass=False`，调用处和 `select_fp8_moe_backend` 里都没有注释；compressed-tensors 的 FP8 MoE 方法和在线量化的按通道 FP8 传 `True` | `oracle/fp8.py:538–540`，`quantization/fp8.py:545`；传 `True` 的两处：`compressed_tensors_moe_w8a8_fp8.py:114`、`quantization/online/fp8.py:891` |
| Blackwell 上对部分模型去掉 DeepGEMM | `qwen3_5_text`、`qwen3_5_moe_text` 在 10.x、12.x 上，注释是 `# Accuracy`；`kolibri1` 在 12.x 上，注释是 `# Latency` | `utils/deep_gemm.py:33–40`，`oracle/fp8.py:516–522` |
| CPU 上 FP8 先试 W8A8 | `W8A8 first: it falls through to the W8A16 backend whenever the hardware (AMX-FP8) or the config isn't supported.` | `oracle/fp8.py:146–149` |
| NVFP4 的 FlashInfer b12x 不参加自动选择 | `FLASHINFER_B12X is intentionally excluded from auto-selection until the upstream CUTLASS SM121 MMA op guard is resolved` | `oracle/nvfp4.py:249–251` |
| `--all2all-backend auto` 在 B200 / B300 单机上选 FlashInfer one-sided | `only where it was measured to beat allgather_reducescatter`，仓库里没有附测量数据 | `config/parallel.py:105–126` |

表：候选顺序调整背后的依据（vLLM v0.35.0 源码注释原文）

**Monolithic 版排在 Modular 版前面的原因**。注释只有一句 `prefer`，但两个类的接口说明了这样排的道理（以下是从接口推出的，源码和文档里没有对应的测量数据）：

1. 两个类能接的部署不一样。Monolithic 版拿 `router_logits` 自己做路由，只接受不用 all2all kernel 或 `allgather_reducescatter`、不开 EPLB 和序列并行的配置（`experts/trtllm_fp8_moe.py:228–235`）；开了其他 all2all 的部署只能落到 Modular 版。把 Monolithic 版排在前面，不会让任何部署选不到 TRT-LLM；
2. 两个类都答应的部署里，Monolithic 版做的事更少。FP8 的 Modular 版也接受「不用 all2all kernel」（`experts/trtllm_fp8_moe.py:250–257`），NVFP4 的 Modular 版无条件接受（`experts/trtllm_nvfp4_moe.py:328–331`），所以单卡、TP、TP + EP 时两个类都过检查。这时 Modular 版走 `FusedMoEKernelModularImpl.apply`：vLLM 的路由先算出 `topk_ids`、`topk_weights` 写进显存，专家段再把它们读回来（`modular_kernel.py:1636–1642`）；Monolithic 版走 `FusedMoEKernelMonolithicImpl.apply`，文档字符串写的是 `kernels that have fused router + experts (e.g. FLASHINFER_TRTLLM)`（`modular_kernel.py:1785–1788`），路由在同一次 kernel 调用里做完，省掉单独的路由 kernel 和这两个中间张量的读写。

两个类的分工见下文判断表后的说明（「B200 上换并行方式会换类」一条）。

**`allow_vllm_cutlass=False` 实际影响的范围**。vLLM CUTLASS 的 FP8 专家类只接受按张量和按通道的量化键，不接受 128 × 128 分块（`experts/cutlass_moe.py:333–338`）。所以 `Fp8MoEMethod` 去掉这两个后端，对分块 FP8 的 checkpoint 没有影响（它们本来就会在第 4 项被拒），只改变按张量 FP8 的 checkpoint：这类 checkpoint 经 `Fp8MoEMethod` 加载时不会选到 vLLM CUTLASS，经 compressed-tensors 加载时可以。

Hopper 上分块 FP8 的那条调整，注释只写了偏好，但有两件和它相关的事实可以核对：

1. `FlashInferExperts` 只在 compute capability 正好是 9.0 时接受分块 FP8（`experts/flashinfer_cutlass_moe.py:200–208`），所以这条调整只写在 Hopper 的分支里；
2. 选中 FlashInfer CUTLASS 跑分块 FP8 时，`make_fp8_moe_kernel` 让 prepare/finalize 以 bf16 分发激活，注释是 `CUTLASS block-FP8 experts quantize inside the kernel, so all2all carries BF16/FP16 activations rather than FP8 values and scales.`（`oracle/fp8.py:724–731`）。

这两条说明了它在专家并行下怎样工作，不能当作「为什么专家并行时选它」的答案。

### 3. FP8 分块格式的判断过程

FP8 分块格式的结果随 GPU 和并行方式变化最多，把第二章的规则按顺序代进去：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：FP8 分块格式（权重 128 × 128 一块、激活每 128 个元素一个 scale）自动选择的判断过程
flowchart TB
    S["<b>FP8 分块 checkpoint</b><br/>• 权重键 kFp8Static128BlockSym<br/>• 激活键 kFp8Dynamic128Sym"]
    G{"GPU？"}
    H{"ep_size 大于 1？"}
    HT["<b>Triton 被提到最前</b><br/>• 选中 TritonExperts"]
    HF{"激活格式是 BatchedExperts？"}
    HFI["<b>FlashInfer CUTLASS 被提到最前</b><br/>• 选中 FlashInferExperts"]
    BB["<b>只有 batched 版能答应</b><br/>• DeepGEMM 能用：BatchedDeepGemmExperts<br/>• 否则：BatchedTritonExperts"]
    BF{"激活格式是 BatchedExperts？"}
    BA{"用 all2all kernel，且不是 allgather_reducescatter？"}
    BM["<b>TRT-LLM 的 Monolithic 版</b><br/>• 选中 TrtLlmFp8ExpertsMonolithic"]
    BMod["<b>TRT-LLM 的 Modular 版</b><br/>• 选中 TrtLlmFp8ExpertsModular<br/>• DeepEP high-throughput 例外，见判断表"]
    R["<b>AMD</b><br/>• 设了 VLLM_ROCM_USE_AITER=1：AiterFp8BlockExperts<br/>• 否则：TritonExperts"]
    S --> G
    G -- "H100、H200（9.0）" --> H
    G -- "B200（10.0）" --> BF
    G -- "MI300X" --> R
    H -- "否" --> HT
    H -- "是" --> HF
    HF -- "否" --> HFI
    HF -- "是" --> BB
    BF -- "是" --> BB
    BF -- "否" --> BA
    BA -- "否" --> BM
    BA -- "是" --> BMod
```

**说明**：

- **H100、`ep_size` 为 1**：`_get_priority_backends` 把 Triton 提到最前，`TritonExperts` 的各项检查都通过（第二章的情形一）；
- **H100、`ep_size` 大于 1、Standard 格式**：FlashInfer CUTLASS 被提到最前。`FlashInferExperts` 在 9.0 上接受这一对量化键，`_supports_parallel_config` 无条件返回真，FlashInfer 是 `requirements/cuda.txt` 列出的依赖（`flashinfer-python==0.7.6.post1`）。环境里的 FlashInfer 没有 CUTLASS 的 MoE kernel 时，往下依次是 AITER（平台不符）、TRT-LLM（要 10.x）、DeepGEMM 后端的 `TritonOrDeepGemmExperts`（DeepGEMM 能用时）、`TritonExperts`；
- **batched 格式**：声明 `Standard` 或 `PaddedStandard` 的类都过不了第 11 项。Humming 后端排在 Batched DeepGEMM 前面，但它的 batched 类 `BatchedHummingGroupedExperts` 用的是 `GROUPED_MASKED` 矩阵乘，而开了专家并行时 `get_humming_moe_gemm_type` 偏好 `grouped_contiguous`，两者不一致就被拒（`experts/fused_humming_moe.py:124–138`、`744–766`）。轮到 `BatchedDeepGemmExperts` 时，它要求 DeepGEMM 能用：vLLM 的 wheel 里带了一份 DeepGEMM，但它在运行时用 nvcc 编译 kernel，找不到 12.9 以上的 nvcc 时 `is_deep_gemm_supported()` 返回假，落到 `BatchedTritonExperts`；
- **B200、不用 all2all kernel 或用 `allgather_reducescatter`**：Monolithic 版的 `_supports_parallel_config` 只接受这两种（`experts/trtllm_fp8_moe.py:228–236`），路由方式要在它列出的六种里（DeepSeek-V3 的 `DeepSeekV3`、Mixtral 的 `RenormalizeNaive` 都在）；
- **B200、其他 all2all**：Modular 版接受 DeepEP v2 和两种 FlashInfer NVLink（`experts/trtllm_fp8_moe.py:250–257`），声明 `PaddedStandard`，能吃 `Standard` 的输入。DeepEP high-throughput 不在其中，两个 TRT-LLM 类都被拒；FlashInfer CUTLASS 只在 9.0 上接受分块 FP8，也被拒；轮到 DeepGEMM 后端，选中 `TritonOrDeepGemmExperts`（DeepGEMM 能用时，否则 `TritonExperts`）。

### 4. 判断表

把同样的推导用在六种格式上，常见组合的结果如下。「依据」一列写的是决定结果的那几处源码；没写到的前序候选，是在平台检查（第 1 项）或量化格式检查（第 4 项）上被拒的。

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
| ^^ | ^^ | DP + EP，DeepEP low-latency | `BatchedDeepGemmExperts`；DeepGEMM 不能用时 `BatchedTritonExperts` | 见上一节；`batched_deep_gemm_moe.py:_supports_current_device` 即 `is_deep_gemm_supported()` |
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
- **很多格子取决于环境**：FlashInfer、humming-kernels 由 `requirements/cuda.txt` 装上；DeepGEMM 随 vLLM 的 wheel 分发，能不能用取决于运行时找不找得到 12.9 以上的 nvcc；AMD 上 AITER 要显式打开。排查时先看第六章的 DEBUG 日志，被拒的每一个类都有一条理由；
- **表里没列的组合**照同样的步骤推：拿到这一层的两个量化键、激活格式和并行配置，按第二章的候选表从前往后，对每个专家类过一遍 14 项检查。

## 四、每步的决定：按 token 数查分块参数

### 1. 取配置的入口

专家实现在构造时定了，但 Triton 的 `fused_moe_kernel` 还有一组编译期常量没定：行、列、内维三个方向的块大小，相邻的行块几个一组，每个 block 用多少 warp，软件流水线几级。它们的最优值和本步有多少 token 有关（[《MoE 层（上）：算什么、怎样分段、现有实现》的「补齐到块大小」](/moe-layer-operators-computation-and-implementations.html#4-补齐到块大小)：块大了补位多，块小了每块的矩阵乘不划算），而 token 数每步才知道。`TritonExperts.apply` 每次被调，第一件事是取这组参数：

```python title="vllm/model_executor/layers/fused_moe/experts/triton_moe.py：TritonExperts.apply 取配置（v0.35.0，节选）"
E, num_tokens, N, K, top_k_num = self.moe_problem_size(
    hidden_states, w1, w2, topk_ids
)

if global_num_experts == -1:
    global_num_experts = E

config = try_get_optimal_moe_config(
    w1.size(),
    w2.size(),
    top_k_num,
    self.quant_config.config_name(hidden_states.dtype),
    num_tokens,
    block_shape=self.block_shape,
)
```

`num_tokens` 就是 M。返回的 `config` 是一个字典，其中的 `BLOCK_SIZE_M` 交给 `moe_align_block_size` 做补齐，整个字典作为编译期常量传给 Triton kernel。

### 2. 查找顺序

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

- [覆盖值](#cfg-override)：`fused_moe/__init__.py` 里有一个上下文管理器 `override_config`，进入时把一份配置存进模块级变量。调优脚本用它强制每个候选配置，平时是空的；
- [读文件](#cfg-file)：`get_moe_configs` 按 (E, N, 量化方式, 块形状) 和 GPU 型号拼出文件名，先找环境变量 `VLLM_TUNED_CONFIG_FOLDER` 指的目录，再找 `fused_moe/configs/`；找到就把整个 JSON 读成「M → 配置」的字典。它带 `functools.lru_cache`，每组参数只读一次盘；设了 `VLLM_BATCH_INVARIANT` 时直接返回 `None`；
- [取最近的键](#cfg-closest)：文件里只有若干个 M 的配置，本步的 M 不在其中时，取差的绝对值最小的那个键。两个键一样近时，`min` 返回先遇到的，也就是文件里靠前（较小）的那个；
- [默认配置](#cfg-default)：没有文件时调 `get_default_config`，按 M 的大小分段给一组经验值。这时 `get_moe_configs` 会打一条警告：`Using default MoE config. Performance might be sub-optimal!`。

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

### 3. 文件名与内容

```python title="vllm/model_executor/layers/fused_moe/fused_moe.py：get_config_file_name（v0.35.0）"
def get_config_file_name(
    E: int, N: int, dtype: str | None, block_shape: list[int] | None = None
) -> str:
    device_name = get_device_name_as_file_name()
    # Set device_name to H200 if a device from the H200 family is detected
    if "H200" in device_name.split("_"):
        device_name = "NVIDIA_H200"
    dtype_selector = "" if not dtype else f",dtype={dtype}"
    block_shape_selector = (
        "" if not block_shape or not all(block_shape) else f",block_shape={block_shape}"
    ).replace(" ", "")
    return f"E={E},N={N},device_name={device_name}{dtype_selector}{block_shape_selector}.json"  # noqa: E501
```

**说明**：

- `E`：专家数。`N`：取自 `w2` 的最后一维，是 FFN 的中间维度；张量并行把中间维切开，所以它是每张卡上的那一份。Mixtral 的中间维是 14336，TP = 2 时 N = 7168；
- `device_name`：`torch.cuda.get_device_name()` 的返回值，空白和斜杠换成下划线。H200 系列的几个型号统一成 `NVIDIA_H200`；
- `dtype`：量化方式的字符串，例如 `fp8_w8a8`、`int4_w4a16`；未量化时这一段没有；
- `block_shape`：按块量化时的块形状，例如 `[128,128]`。

`configs/` 目录里有 369 个 JSON：198 个文件名带 `dtype=`，75 个带 `block_shape=`，另有 2 个以 `_down.json` 结尾，是给第二次矩阵乘单独调的配置。按 GPU 型号数，最多的是 `NVIDIA_H100_80GB_HBM3`（62 个）、`NVIDIA_H200`（55 个）、`NVIDIA_B200` 和 `AMD_Instinct_MI300X`（各 35 个）。

以 `E=8,N=7168,device_name=NVIDIA_H100_80GB_HBM3.json` 为例（Mixtral-8x7B、bf16、H100、TP = 2）。它有 18 个键：1、2、4、8、16、24、32、48、64、96、128、256、512、1024、1536、2048、3072、4096。其中四个：

```json title="vllm/model_executor/layers/fused_moe/configs/E=8,N=7168,device_name=NVIDIA_H100_80GB_HBM3.json（v0.35.0，节选 4 个键）"
{
    "1": {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 64,
        "num_warps": 4,
        "num_stages": 4
    },
    "64": {
        "BLOCK_SIZE_M": 32,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 4
    },
    "128": {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 4
    },
    "1024": {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 256,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 16,
        "num_warps": 8,
        "num_stages": 4
    }
}
```

行方向的块 `BLOCK_SIZE_M` 随 M 变大：M 不超过 32 时是 16，48 到 96 是 32，128 到 512 是 64，1024 以上是 128。本步 M = 300 时，最近的键是 256（差 44；到 512 差 212），用 `BLOCK_SIZE_M = 64` 的那一组。把查表写成几行：

```python title="按 token 数取最近的键（TUNED 是上面那个文件读成的字典，键是整数）"
def block_config_for(num_tokens, tuned=TUNED):
    key = min(tuned.keys(), key=lambda m: abs(m - num_tokens))
    return key, tuned[key]


for num_tokens in (1, 3, 20, 40, 300, 5000):
    key, cfg = block_config_for(num_tokens)
    print("M = %4d → 取键 %4d → BLOCK_SIZE_M = %3d" % (num_tokens, key, cfg["BLOCK_SIZE_M"]))
```

```text title="moe_modular.py 的输出（PyTorch 2.2.2，CPU；节选第 4 段）"
== 4. 每步按 token 数查分块参数 ==
M =    1 → 取键    1 → BLOCK_SIZE_M =  16
M =    3 → 取键    2 → BLOCK_SIZE_M =  16
M =   20 → 取键   16 → BLOCK_SIZE_M =  16
M =   40 → 取键   32 → BLOCK_SIZE_M =  16
M =  300 → 取键  256 → BLOCK_SIZE_M =  64
M = 5000 → 取键 4096 → BLOCK_SIZE_M = 128
```

### 4. 默认配置

`get_default_config(M, E, N, K, topk, dtype, block_shape)` 有三个分支：按块量化的 FP8、INT4/INT8 权重的 `moe_wna16` kernel、其余（bf16、fp16、逐张量的 FP8）。第三个分支是这样分段的：

| 参数 | 取值规则 |
|---|---|
| `BLOCK_SIZE_M` | M ≤ 32 取 16；M ≤ 96 取 32；M ≤ 512 取 64；更大取 128 |
| `BLOCK_SIZE_N` | M ≤ 64 取 64；否则 128 |
| `BLOCK_SIZE_K` | FP8 或 M ≤ 64 取 128；否则 64 |
| `GROUP_SIZE_M` | 平均每个专家的 token 数（M ÷ E）大于 128 时取 16；否则 1 |
| `num_warps` | M ≤ 128 取 4；否则 8 |
| `num_stages` | ROCm 固定 2；CUDA 上 M ≤ 32 取 4，否则 3 |

表：`get_default_config` 对 bf16、fp16 和逐张量 FP8 的默认分块参数

源码注释对这些规则的解释：小 batch 受访存限制，偏向内维方向更长的块；大 batch 受计算限制，偏向更大的行、列块和更多的 warp；把相邻的行块编成组，是为了让它们在二级缓存里复用同一块权重，只有每个专家的行块够多时才有用。

### 5. 每步定下的其他事

token 数还影响另外几个每步才做的决定，它们写在各专家类的 `apply` 里，不经过任何选择层：

1. **要不要排序**。`_prepare_expert_assignment` 里有一个 `naive_block_assignment` 分支：没有专家映射表、权重不在主机内存里、`num_tokens * top_k * 4 <= global_num_experts` 等几个条件同时成立时，跳过 `moe_align_block_size`，让每个（token，专家）对各占一个块。条件的意思是这一步激活的专家只占全部专家的一小部分，几乎没有两个 token 落在同一个专家上，排序没有收益；
2. **DeepGEMM 还是 Triton**。`TritonOrDeepGemmExperts._select_experts_impl` 每步判断：`is_deep_gemm_e8m0_used()` 为真时固定用 DeepGEMM；否则调 `_valid_deep_gemm`，M 不小于 DeepGEMM 的对齐值、N 和 K 是对齐值的倍数、N 大于 512、权重和输入都连续时用 DeepGEMM，其余情况用 Triton。日志里写的是「不是错误，回退到 Triton」；
3. **CUTLASS 的 swap-AB**。`run_cutlass_moe_fp8` 里 `swap_ab = a1q.size(0) <= 64`：重排后的行数不超过 64 时换一种矩阵乘的摆法；
4. **Marlin 的块大小**。[《MoE 层（上）：算什么、怎样分段、现有实现》的「`MarlinExperts`：只量化权重」](/moe-layer-operators-computation-and-implementations.html#6-marlinexperts只量化权重)里的那个循环，按「平均每个专家的行数」取块大小。

**说明**：

- 第 2 条是一个每步都在两个专家实现之间切换的例子。它之所以可行，是因为 `FallbackExperts` 要求两个实现支持同样的量化格式、激活、并行配置（各个 `_supports_*` 都是两者取「与」），并且吃同一份权重：`TritonOrDeepGemmExperts` 直接用 `DeepGemmExperts.prepare_fp8_weights` 作为自己的权重转换；
- 所以「每步的决定」能动的范围有一个边界：不改变权重的摆法、不改变和 prepare/finalize 约定的格式。在这个范围内，分块参数、要不要排序、同一份权重上的两个 kernel 二选一，都可以每步定；
- 这些每步的选择只打 debug 日志或者完全不打，`_valid_deep_gemm` 的几条 `logger.debug_once` 是为数不多的记录。

### 6. 共享专家与跨卡合并的重叠

DeepSeek 系列的 MoE 层在路由专家之外还有**共享专家**（shared experts）：每个 token 都要过的一个普通 FFN，输出和路由专家的输出相加。它不依赖路由结果，所以可以和路由专家那条路上的某一段同时跑。和哪一段同时跑，每一步由 `runner/shared_experts.py` 的 `SharedExperts._determine_shared_experts_order` 决定，结果是 `SharedExpertsOrder` 的一个值：

| 顺序 | 什么时候选它 | 共享专家在哪里算 |
|---|---|---|
| `MK_INTERNAL_OVERLAPPED` | prepare/finalize 的 `supports_async()` 为真：DeepEP high-throughput、DeepEP low-latency、DeepEP v2、NIXL、Mooncake 这五个 | `FusedMoEKernel` 的 `_finalize` 里：发起跨卡合并之后、等它完成之前 |
| `MULTI_STREAM_OVERLAPPED` | 上一种不行，平台是 CUDA 或 ROCm，有辅助 stream，并且本步 token 数不超过 `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`（默认 256） | 辅助 stream 上，和门控线性层、路由、路由专家同时算 |
| `NO_OVERLAP` | 前两种都不行；或者重叠被关掉：LoRA 全分片<br/>序列并行切分<br/>开了 EPLB 而通信后端不是 `allgather_reducescatter`、`deepep_v2`、`flashinfer_nvlink_one_sided`<br/>FlashInfer NVLink two-sided | runner 在进 MoE kernel 之前，在当前 stream 上先算 |

表：共享专家的三种执行顺序（`runner/shared_experts.py`，vLLM v0.35.0）

第一种的判断条件就是 `FusedMoEKernel.can_overlap_shared_experts`：kernel 是 Modular 接口，并且 prepare/finalize 的 `supports_async()` 为真。这时上篇[「一次前向怎样串起来」](/moe-layer-operators-computation-and-implementations.html#2-一次前向怎样串起来)里那段 `FusedMoEKernelModularImpl.apply` 最后调的 `_finalize` 走异步的分支：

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

节选省略了同步分支开头关于 DBO 的断言。DBO（dual batch overlap）是 vLLM 把一个 batch 拆成两个微批、让一个算的时候另一个等通信的执行方式，不开它时走 `else` 分支。

**说明**：

- [发起合并](#fin-async)：`finalize_async` 把合并（combine：把各卡算好的结果送回 token 原来的卡，再加权求和）发出去就返回，不等它完成，返回值是一个 `receiver` 函数，或者一对 `(hook, receiver)`；
- [共享专家](#fin-shared)：`_maybe_apply_shared_experts` 调 `shared_experts(shared_experts_input, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)`。共享专家的 kernel 排进当前的计算 stream，这时合并还在路上；
- [等接收](#fin-hook)、[收尾](#fin-recv)：调过 `hook`、`receiver` 之后，`output` 里才是合并好的结果。

两种 DeepEP 的实现「发出去、晚点再收」的做法不同：

1. **high-throughput：两条 stream**。`prepare_finalize/deepep_ht.py` 的 `_finalize` 先在计算 stream 上做加权求和，再调 `self.buffer.combine(..., async_finish=True)`，拿回一个 event；返回的 `_receiver` 里才 `event.current_stream_wait()`，然后 `output.copy_(combined_x, non_blocking=True)`。合并的 kernel 跑在 DeepEP 自己的通信 stream 上，同一文件开头 `_dbo_record_stream` 的注释写的就是「DeepEP 把输出分配在 comm stream 上，专家在 compute stream 上读」。共享专家在计算 stream 上算的时候，通信 stream 上的合并同时进行；
2. **low-latency：一条 stream，发和收拆成两次启动**。`prepare_finalize/deepep_ll.py` 的 `_finalize` 调 `self.buffer.low_latency_combine(..., async_finish=False, return_recv_hook=True, out=output)`，返回 `(recv_hook, lambda: None)`。DeepEP 对 `return_recv_hook` 的说明是：设了它，kernel 只发出 [RDMA](# "tip: remote direct memory access，网卡直接读写另一台机器的内存或显存，不经过对端的 CPU。") 请求，不真正接收数据，要调返回的 hook 才保证数据到达。共享专家的 kernel 排在「发」和「收」两次启动之间，重叠的是网卡上的传输和计算 stream 上的共享专家。

DeepEP 的两条说明引自 DeepEP v1.2.1 的 `deep_ep/buffer.py` 文档字符串（`async_finish`：`the current stream will not wait for the communication kernels to be finished if set`；`return_recv_hook`：`the kernel will just do the RDMA request issues, but without actually receiving the data`）。vLLM v0.35.0 的 `tools/ep_kernels/install_python_libraries.sh` 钉的是 DeepEP 的提交 `a56d6156`，不是 v1.2.1。

high-throughput 的情形画成时间线：

![DeepEP high-throughput 下共享专家的两种排法](/img/in-post/moe-layer-operators-selection-and-integration-shared-overlap.svg)

**说明**：

1. 图 ① 是开了 [EPLB](# "tip: expert parallel load balancing，专家并行负载均衡：把热门专家多放几份副本，路由时把逻辑专家编号映射成物理副本编号。") 时的排法：DeepEP high-throughput 不在三个已验证安全的后端里，`_disable_shared_experts_overlap` 为真，顺序是 `NO_OVERLAP`。runner 先在计算 stream 上算完共享专家；到 `_finalize` 时虽然仍走异步分支，`_maybe_apply_shared_experts` 里的调用因为顺序不符直接返回，计算 stream 发起合并后马上等它；
2. 图 ② 是 `MK_INTERNAL_OVERLAPPED`：发起合并（向下的箭头）之后，计算 stream 接着算共享专家；合并完成时 event 放行计算 stream（向上的箭头），计算 stream 只等合并比共享专家多出来的那一段；
3. 两张图里各段的长度是示意，不是测量值。省下的时间最多是共享专家和合并两者中较短的那个。

这件事也是每一步才定的：同一个部署里，`MULTI_STREAM_OVERLAPPED` 只在 token 数不超过阈值的步上用，超过阈值的步退回 `NO_OVERLAP`。它和分块参数一样，不改变权重和激活格式，只改变共享专家排在哪里。

### 7. 和 CUDA Graph 的关系

[CUDA Graph](# "tip: CUDA 的一种执行方式：把一串 kernel 启动录下来，之后一次提交整串重放，省掉每次启动的 CPU 开销。") 重放时不执行 Python（[《GPU 执行：如何让每个 Token 算得更快？》的「CUDA Graph：静态执行图捕获与重放」一节](/gpu-execution-kernels-and-graphs.html#2-cuda-graph静态执行图捕获与重放)）。`try_get_optimal_moe_config`、`naive_block_assignment` 的判断、`_select_experts_impl` 都是 Python，它们只在**捕获**那一次执行，选出的 kernel 和编译期常量被录进图里。对 MoE 层这意味着：

- 「每步查一次」在开了 CUDA Graph 的 decode 路径上实际是「每个捕获尺寸查一次」。vLLM 为一组 batch 大小各录一张图，实际的 batch 向上补齐到最近的捕获尺寸；MoE 层看到的 M 是补齐后的行数；
- 补出来的行不该进专家。`router/base_router.py` 的 `get_moe_padding_mask` 返回「当前 batch 里哪些行是 CUDA Graph 或数据并行的补位」，路由器把这些行的专家编号写成 −1，后面的分发和专家计算跳过它们。这个行为由 `VLLM_MOE_SKIP_PADDING` 控制，默认开；
- 每个专家分到几行是数据决定的，每步都不同，但这不妨碍录图：行数存在显存里的张量中（`num_tokens_post_padded`、`sorted_token_ids`、`expert_ids`），kernel 运行时读，索引数组按最坏情况分配大小。会随数据变的只是张量的内容，不是形状和 kernel 的启动序列；
- 依赖外部库在运行时按形状挑 kernel 的实现要小心。`DeepGemmExperts.apply` 里有一处 `mk_alignment_scope(align_used)`，源码注释写的是不这样限制的话，DeepGEMM 自己挑的块大小在 CUDA Graph 重放时可能读错专家编号。

调优文件是怎样生成的（`benchmarks/kernels/benchmark_moe.py`，对 18 个 batch 大小各搜一遍分块参数），配置文件不带 kernel 版本带来的问题，缺配置时谁会发现，见《算子工程》系列的《调优配置与性能回归》。

## 五、接进 vLLM：加一种专家实现

### 1. 四步

1. **写一个专家类**。放在 `experts/` 下，继承 `mk.FusedMoEExpertsModular`（自己做路由的 kernel 继承 `FusedMoEExpertsMonolithic`）。必须实现的方法有九个：
   - `activation_format()`
   - `_supports_current_device()`
   - `_supports_no_act_and_mul()`
   - `_supports_quant_scheme(weight_key, activation_key)`
   - `_supports_activation(activation)`
   - `_supports_parallel_config(moe_parallel_config)`
   - `workspace_shapes(...)`
   - `finalize_weight_and_reduce_impl()`
   - `apply(...)`
2. **定权重的摆法**。kernel 要的权重布局和 checkpoint 加载出来的不一样时：FP8 写静态方法 `prepare_fp8_weights`；其他格式在对应 oracle 文件的 `convert_to_*_kernel_format` 里加一个分支。需要把维度取整的，在 `*_round_up_hidden_size_and_intermediate_size` 里加一个分支。需要层上其他数据的收尾工作写在 `process_weights_after_loading(layer)`；
3. **在 oracle 里登记**（第 3 节）；
4. **加进测试**（第六章），有分块参数的 kernel 再准备调优配置。

### 2. 骨架代码

这个专家类把[《MoE 层（上）：算什么、怎样分段、现有实现》的「排序版与四个索引数组」](/moe-layer-operators-computation-and-implementations.html#3-排序版与四个索引数组)里的排序版搬进 vLLM 的接口。它不是 vLLM 源码，是对照 v0.35.0 的基类写的示例：只支持未量化、带门控的 SiLU、不做专家并行，专家计算用 PyTorch 原语。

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

- [激活格式](#sk-format)声明 `Standard`：只能和输出 `Standard` 的 prepare/finalize 配。声明 `PaddedStandard` 才能配 DeepEP v2，那要求实现能容忍尾部未初始化的无效行，并且先支持专家并行（见下一条）；
- [并行配置](#sk-parallel)：专家并行时 `w1` 里只有本卡的专家，`topk_ids` 是全局编号，要先过 `expert_map` 换成局部编号、并丢掉不在本卡的。骨架没做这一步，所以声明不支持，oracle 在专家并行的部署里会跳过它；
- [补位行](#sk-pad)：`topk_ids` 里可能有 −1。`VLLM_MOE_SKIP_PADDING` 默认是开的，路由器把 CUDA Graph 和数据并行补出来的行的专家编号写成 −1，专家实现必须跳过它们。骨架把 −1 归到第 E 个桶里，循环只走前 E 个桶，这些行的输出保持 0；
- [工作区](#sk-workspace)：前两项是两块临时显存的形状，不需要时返回 `(0,)`；第三项是专家段输出的形状。这里自己做完加权求和，输出就是 (M, K)。输出 (M, top_k, K) 的实现把第三项写成那个形状，并让 `finalize_weight_and_reduce_impl` 返回 `TopKWeightAndReduceDelegate` 或 `TopKWeightAndReduceContiguous`；
- [加权求和](#sk-reduce)返回 `NoOP`，和上一条对应；
- [结果](#sk-output)必须写进传进来的 `output`，不能返回一个新张量：框架可能把 `output` 直接指向最终的输出缓冲，省一次拷贝；
- 构造函数沿用基类的：`__init__(self, moe_config, quant_config)`。`self.moe_config`、`self.quant_config` 以及 `self.w1_scale`、`self.a1_scale` 等一组属性由基类提供；
- 一个真实的 GPU 实现，`apply` 里的循环换成对自己 kernel 的调用；排序可以直接用 `moe_align_block_size`（只要索引）或 `moe_permute` / `moe_unpermute`（要连续的缓冲）。

### 3. 在 oracle 里登记

以未量化为例，要改 `oracle/unquantized.py` 的四处，外加配置里的一处：

1. `UnquantizedMoeBackend` 枚举里加一个成员；
2. `backend_to_kernel_cls` 里加一个分支，返回 `[SortedTorchExperts]`（在分支里才 `import`，避免为没选中的后端加载依赖）；
3. `_get_priority_backends` 里把它放进对应平台的候选表。位置决定优先级：排在 Triton 前面，它能答应的部署就不再问 Triton；
4. `map_unquantized_backend` 的映射表里加一个名字，让 `--moe-backend` 能指到它；
5. `vllm/config/kernel.py` 的 `InTreeMoEBackend` 里加同一个名字，否则命令行参数在校验时就被拒。

需要权重转换的，再改 `convert_to_unquantized_kernel_format`。

### 4. 树外插件

不改 vLLM 仓库的硬件插件有三个入口：

**1、`Platform.get_moe_backends()`。** 插件的平台类重写这个类方法，返回「后端名字 → 专家类」的字典：

```python title="树外平台登记 MoE 专家实现（示例）"
class MyPlatform(Platform):
    @classmethod
    def get_moe_backends(cls) -> dict[str, type["FusedMoEExperts"]]:
        return {"my_fp8": MyFp8Experts}
```

**说明**：

- 名字是小写加下划线，不能和 26 个树内的名字重复，重复时 `get_oot_backends` 抛 `ValueError`；字典的顺序就是自动选择时的优先顺序；
- `--moe-backend my_fp8` 能通过校验：`validate_moe_backend` 会查这个字典；
- 选择走 `MoEKernelOracle.select_oot_backend`：指定了名字就只问那一个类，不支持时报错；`auto` 时按字典顺序逐个问，全被拒时打一条警告，退回树内的选择；
- v0.35.0 里只有 FP8 的 oracle 接了这个入口：`Fp8MoEKernelOracle` 设了 `oot_backend = Fp8MoeBackend.OOT`，`select_fp8_moe_backend` 在处理树内后端之前先调 `select_oot_backend()`。其他八个 oracle 没有设 `oot_backend`，基类里它的默认值是 `None`，`select_oot_backend` 直接返回 `None`。

**2、整层替换的 `CustomOp`。** `UnquantizedFusedMoEMethod` 是用 `@CustomOp.register("unquantized_fused_moe")` 登记的 [`CustomOp`](# "tip: vLLM 里按平台选 forward 方法的基类：一个平台一个 forward_* 方法，构造时选一个存起来。树外平台走 forward_oot。")。平台是树外平台时，`select_unquantized_moe_backend` 不选任何专家类，直接返回 `(UnquantizedMoeBackend.OOT, None)`；`process_weights_after_loading` 走到这个后端就返回，不转换权重、不拼 kernel，源码注释写的是「OOT 自己处理」。插件用 `CustomOp.register_oot` 换掉这个类，自己实现从权重处理到前向的全部内容。

**3、`PluggableLayer`。** [`PluggableLayer`](# "tip: vLLM 里另一个基类：不按平台分 forward 方法，而是让树外平台在构造时把整个层的类换掉。") 的 `__new__` 在构造对象时查一张树外注册表，查到就实例化插件登记的类。MoE 层里有四处是它的子类：`RoutedExperts`（`@PluggableLayer.register("routed_experts")`）、`GateLinear`（`"gate_linear"`）、路由器的基类 `FusedMoERouter`、runner 的接口类 `MoERunnerInterface`。插件用 `register_oot` 登记替换的类，例如把 `RoutedExperts` 换成一个按自己的方式存放专家权重的类。

三个入口的粒度不同：第一个只换专家计算这一段，路由、prepare/finalize、runner 都沿用 vLLM 的，能和现有的跨卡通信方式组合，是代价最小的；后两个把更大的一块交给插件，插件要自己负责的也更多。`CustomOp` 和 `PluggableLayer` 在整个引擎里的分工，见[《算子的运行与排障》的「一次 RMSNorm 调用上的四个选择点」一节](/operator-runtime-and-troubleshooting.html#1-一次-rmsnorm-调用上的四个选择点)。

## 六、测试与验收

### 1. 测试目录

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

### 2. 组合测试

`test_modular_kernel_combinations.py` 是分段设计的直接验证：它把登记过的 prepare/finalize 类和专家类两两配对，合法的组合各跑一遍，和参考实现比。

登记在 `modular_kernel_tools/mk_objects.py`：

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

- 这个文件里有 13 处 `register_experts(...)` 调用和 8 处 `register_prepare_and_finalize(...)` 调用，登记的类包括 `TritonExperts`、`BatchedTritonExperts`、`NaiveBatchedExperts`、`DeepGemmExperts`、`BatchedDeepGemmExperts`、`TritonOrDeepGemmExperts`、`CutlassExpertsFp8`、`CutlassBatchedExpertsFp8`、`CutlassExpertsFp4`、`FlashInferExperts`、两个 TRT-LLM 的 Modular 类和 AITER 的专家类；哪些实际参与取决于当前机器装了哪些库；
- prepare/finalize 按「登记时有没有给后端名」分成单卡和多卡两组。`test_modular_kernel_combinations_singlegpu` 用单卡组，`test_modular_kernel_combinations_multigpu` 用多卡组、起 2 个进程，GPU 不够或没装对应的通信库时跳过；
- `generate_valid_test_cases` 对 K = 2048、N = 1024、E = 32、bf16、每种量化配置、每种激活、每对（prepare/finalize，专家）做笛卡尔积，筛掉不合法的组合；每个用例里 M 取 32 和 64，top_k 取 4 和 1 各跑一遍；
- 新增的专家类在这里加一行 `register_experts(...)`，就进入和全部 prepare/finalize 的组合测试。

### 3. 和谁比，容忍度多大

参考实现是 `tests/kernels/utils.py` 的 `torch_experts`，写法就是[《MoE 层（上）：算什么、怎样分段、现有实现》的「朴素版：逐专家掩码」](/moe-layer-operators-computation-and-implementations.html#2-朴素版逐专家掩码)：把输入复制 top_k 份，逐专家用掩码取行，两次矩阵乘，最后乘权重求和。量化的情形它用 PyTorch 原语把量化、反量化显式写出来（按块量化的用 `native_w8a8_block_matmul`）。

```python title="tests/kernels/moe/test_modular_kernel_combinations.py：容忍度（v0.35.0，节选）"
if config.quant_dtype == "nvfp4" or config.weight_dtype == "mxfp4":
    atol = 1e-1 if config.K < 4096 else 2e-1
    rtol = 1e-1 if config.K < 4096 else 2e-1
else:
    atol = 3e-2
    rtol = 3e-2
```

**说明**：

- bf16、FP8、INT8 用 `atol = rtol = 3e-2`；4 bit 的浮点格式（NVFP4、MXFP4）放宽到 0.1，隐藏维 4096 以上放宽到 0.2；
- 容忍度取得宽，是因为 MoE 层串了两次矩阵乘和一次激活，量化模型中间还有一次动态量化，舍入误差逐级放大；测试用的数据类型是 bf16，它只有 8 位有效二进制位；
- 比较用 `torch.testing.assert_close`。ROCm 上 AITER 的 FP8 kernel 用硬件的 FP8 点积，和「反量化成 fp32 再乘」的参考实现在可表示值的边界上差得更多，测试对它改用 `check_accuracy(..., percent=0.9)`，允许不超过一成的元素超出容忍度。

### 4. 确认选中了谁

一个新实现通过了单元测试，不等于模型跑起来时用的是它。确认的办法从易到难：

1. **启动日志（INFO）**。`make_moe_kernel` 打一条 `Using <prepare/finalize 的类名>`，例如 `Using MoEPrepareAndFinalizeNoDPEPModular`。专家类的名字不在 INFO 级别；
2. **启动日志（DEBUG）**。设 `VLLM_LOGGING_LEVEL=DEBUG`：选中的后端打一条 `Using … MoE backend out of potential backends: […]`，每个被拒的专家类打一条 `… MoE backend '…' does not support the deployment configuration since …`。看得到选中了谁，也看得到排在它前面的为什么没选上；
3. **调优配置的日志**。找到调优文件时 `get_moe_configs` 打一条 INFO：`Using configuration from <路径> for MoE layer.`；没找到时打警告 `Using default MoE config. Performance might be sub-optimal!`。后一条只说明 Triton 的专家实现在用默认分块参数，不代表选错了后端；
4. **读层上的对象**。用 `LLM.apply_model` 遍历模块，找到 `RoutedExperts`，读 `quant_method.moe_kernel.fused_experts` 和 `quant_method.moe_kernel.prepare_finalize` 的类型。每层各有一个，这是唯一能逐层确认的办法；
5. **profiler**。每步都在两个实现之间切换的情形（`TritonOrDeepGemmExperts`），构造时看到的只是包装类，实际跑的是哪个 kernel 要看 profiler 里的 kernel 名字。

排查的一般顺序，见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

## 七、本文小结

1. **第一次决定在构造时**：`quant_method.__init__` 调对应量化格式的 `select_*_moe_backend`，按平台和配置排出候选，逐个 `try_backend`；每个专家类用 `is_supported_config` 的 14 项检查回答能不能做。跨卡通信方式通过激活格式和 `_supports_parallel_config` 筛候选。选中之后才转换权重、拼 kernel，之后不能再换。手动指定用 `--moe-backend`，指定的后端不支持时报错，不退回自动选择；自动选择走完候选表没人答应也报错。
2. **常见部署选到谁**：同一种格式，结果随 GPU 和并行方式变。FP8 分块在 H100 上只开张量并行时是 `TritonExperts`，`ep_size` 大于 1 时是 `FlashInferExperts`，DeepEP low-latency 时是 batched 版；在 B200 上是 TRT-LLM，用不用 all2all kernel 决定是 Monolithic 版还是 Modular 版。H100 上没有执行 NVFP4 激活量化的后端，NVFP4 模型被 Humming 或 Marlin 按 W4A16 跑。AMD 上默认落到 Triton，设了 `VLLM_ROCM_USE_AITER=1` 才用 AITER。候选顺序的调整里，DeepEP v2 的无效行、Hopper 上未量化 FlashInfer kernel 更慢、consumer Blackwell 的共享内存限制有源码注释说明原因；Hopper 上分块 FP8「张量并行偏好 Triton、专家并行偏好 FlashInfer CUTLASS」只写了偏好，没有写原因。
3. **第二次决定在每步**：`TritonExperts.apply` 按本步 token 数 M 调 `try_get_optimal_moe_config`，顺序是覆盖值、用户目录、`configs/` 下的 369 个 JSON（取最近的键）、默认配置。同样每步才定的还有要不要排序、DeepGEMM 还是 Triton、共享专家和谁重叠。这些决定只能在不改变权重摆法和激活格式的范围内做。开了 CUDA Graph 时它们只在捕获时执行，M 是捕获尺寸。
4. **共享专家的重叠**：prepare/finalize 支持异步时，`_finalize` 发起合并之后、等它完成之前算共享专家。DeepEP high-throughput 的合并跑在通信 stream 上，和计算 stream 上的共享专家同时进行；DeepEP low-latency 把合并拆成「发」和「收」两次启动，共享专家排在中间。
5. **加一种专家实现**：写一个 `FusedMoEExpertsModular` 的子类，实现六个能力声明和 `workspace_shapes`、`finalize_weight_and_reduce_impl`、`apply`；在对应 oracle 的枚举、`backend_to_kernel_cls`、候选表、名字映射里登记。树外插件用 `Platform.get_moe_backends()`（v0.35.0 只有 FP8 的 oracle 接了）、`CustomOp.register_oot` 或 `PluggableLayer.register_oot`。
6. **测试**：`test_modular_kernel_combinations.py` 把登记的 prepare/finalize 类和专家类两两配对，和逐专家循环的 `torch_experts` 比，bf16、FP8、INT8 的容忍度是 3e-2。确认线上选中了谁，要看 DEBUG 日志或读层上的 `quant_method.moe_kernel`。

**落地顺序**：

1. 先用 PyTorch 原语把专家计算写成一个 `FusedMoEExpertsModular` 子类，声明 `Standard`，自己做加权求和，在组合测试里和 `torch_experts` 对上；
2. 把 `apply` 里的计算换成自己的 kernel，确定它要的权重摆法，写权重转换；
3. 按实际能力收紧六个 `_supports_*`：宁可少报，让 oracle 落到别的后端，也不要答应了做不对；
4. 在 oracle 里登记，先排在候选表的末尾，用 `--moe-backend` 手动指定验证；有了性能数据再往前挪，并在排表的地方用注释写明为什么挪；
5. kernel 有分块参数的，补上默认值和目标 GPU 的调优配置；
6. 需要支持 DeepEP low-latency 一类通信方式的，再写一个声明 `BatchedExperts` 的版本。

**配套代码**：`ai-learning-labs/operator-development/moe-layer/` 下的 `moe_modular.py`，第 4 段是第四章的按 token 数查表，只依赖 PyTorch，在笔记本的 CPU 上就能跑。第二、三章的选择过程和第四章的共享专家重叠要在对应的 NVIDIA 或 AMD 显卡上、装好 FlashInfer、DeepGEMM、AITER 等库才会真正发生，本文按 v0.35.0 的源码推出，没有运行。

## 八、自测

1. H100 单卡上跑一个按 128 × 128 分块的 FP8 MoE 模型，`--moe-backend auto`，没有设置任何相关环境变量。选中哪个专家类？候选表里排在第一位的 AITER 为什么不影响结果？

   <details markdown="1"><summary>答案</summary>
   `TritonExperts`。`_get_priority_backends` 对「compute capability 9.0 + 分块 FP8」有一个分支：没开专家并行时把 Triton 提到候选表最前，所以第一个被问的就是它，它的各项检查都通过。AITER 这时排在第二位，根本没被问到；即使被问到，它的 `_supports_current_device()` 在 CUDA 上也返回假。
   </details>

2. 对一个 bf16 的 MoE 模型分别写 `--moe-backend deep_gemm` 和 `--moe-backend marlin`，各发生什么？

   <details markdown="1"><summary>答案</summary>
   `deep_gemm`：`map_unquantized_backend` 的映射表里没有它，抛 `ValueError`，消息列出未量化支持的六个名字。`marlin`：`select_unquantized_moe_backend` 把 `humming`、`marlin`、`rdna3`、`rdna3_int4_int8` 这四个只做量化的名字当作 `auto` 处理，不报错，按候选表自动选择。
   </details>

3. 单机 x86 HGX B200，FP8 分块模型，数据并行 2 × 张量并行 4，开了专家并行，`--all2all-backend auto`，装的 FlashInfer 带 one-sided 通信。选中哪个专家类？把通信方式换成 `--all2all-backend deepep_high_throughput` 呢？

   <details markdown="1"><summary>答案</summary>
   `auto` 解析成 `flashinfer_nvlink_one_sided`，数据并行大于 1，用 all2all kernel，激活格式是 `Standard`。FP8 表里 AITER 平台不符；TRT-LLM 后端的 `TrtLlmFp8ExpertsMonolithic` 只接受不用 all2all kernel 或 `allgather_reducescatter`，被拒；`TrtLlmFp8ExpertsModular` 接受 one-sided，声明 `PaddedStandard` 包含 `Standard`，选中它。换成 DeepEP high-throughput：两个 TRT-LLM 类都不接受；`FlashInferExperts` 只在 9.0 上接受分块 FP8，被拒；下一个是 DeepGEMM 后端，DeepGEMM 能用（找得到 12.9 以上的 nvcc）时选中 `TritonOrDeepGemmExperts`，否则落到 `TritonExperts`。
   </details>

4. H100 上只开张量并行跑 ModelOpt 导出的 NVFP4 MoE 模型，装齐了 `requirements/cuda.txt` 里的依赖。选中哪个专家类？激活实际按什么精度算？设了 `VLLM_STRICT_QUANT_SCHEME=1` 又会怎样？

   <details markdown="1"><summary>答案</summary>
   `HummingIndexedExperts`。FlashInfer 和 vLLM CUTLASS 的 NVFP4 类都不支持 9.0；9.0 上 `prioritize_humming` 把 Humming 挪到 Marlin 前面，不开专家并行时偏好的 gemm 类型是 `indexed`。Humming 对这个格式的 `executed_activation_key` 返回 `None`，激活按 bf16 算，权重是 NVFP4，即按 W4A16 执行，第 14 项只打一条警告。设了 `VLLM_STRICT_QUANT_SCHEME=1` 时第 14 项改为拒绝，Humming 和 Marlin 都被拒，落到 `Nvfp4QuantizationEmulationTritonExperts`。
   </details>

5. Mixtral-8x7B、bf16、H100、TP = 2，本步 M = 40。`try_get_optimal_moe_config` 取调优文件里的哪个键？`BLOCK_SIZE_M` 是多少？

   <details markdown="1"><summary>答案</summary>
   文件是 `E=8,N=7168,device_name=NVIDIA_H100_80GB_HBM3.json`。40 到键 32 和键 48 的距离都是 8，`min` 返回先遇到的，键按文件里的顺序是 32 在前，所以取 32，`BLOCK_SIZE_M = 16`。（键 48 的 `BLOCK_SIZE_M` 是 32，两者不同。）
   </details>

6. `TritonOrDeepGemmExperts` 每步在两个专家实现之间切换，为什么不需要两份权重？按同样的道理，能不能做一个每步在 `TritonExperts` 和 `MarlinExperts` 之间切换的包装？

   <details markdown="1"><summary>答案</summary>
   它的两个实现吃同一份权重：包装类用 `DeepGemmExperts.prepare_fp8_weights` 做权重转换，转换后仍是按块的 FP8 权重加 scale，Triton 的 kernel 也能读（scale 用 E8M0 格式时例外，那时包装类固定走 DeepGEMM）；`FallbackExperts` 的各个 `_supports_*` 是两者取「与」，保证两个实现支持的量化格式一致。Triton 和 Marlin 不行：Marlin 要求权重经过 `gptq_marlin_moe_repack` 重排，重排后的布局 Triton 的 kernel 读不了，每步切换就得在显存里存两份权重。
   </details>

7. 一个有共享专家的 DeepSeek 结构模型，跨卡用 DeepEP low-latency，没开 EPLB。共享专家在哪里算？它和什么重叠？用没用第二条 stream？

   <details markdown="1"><summary>答案</summary>
   在 `FusedMoEKernelModularImpl._finalize` 里算，顺序是 `MK_INTERNAL_OVERLAPPED`：DeepEP low-latency 的 prepare/finalize `supports_async()` 为真。`finalize_async` 调 `low_latency_combine(..., return_recv_hook=True)`，只发出 RDMA 请求就返回 `(hook, receiver)`；接着共享专家的 kernel 排进计算 stream；然后调 `hook()` 接收数据。重叠的是网卡上的传输和共享专家的计算，没有用第二条 stream。（DeepEP high-throughput 才是合并跑在通信 stream 上、和计算 stream 上的共享专家并行。）
   </details>

[^q0]: 拆成两次。第一次在构造模型时：`quant_method.__init__` 调对应量化格式的 `select_*_moe_backend`，选出一个专家类。这一次用到的是构造时就知道的东西：量化格式（权重键和激活键）、平台和 GPU 型号、并行配置与跨卡通信方式（后者先定下激活格式，再通过 `is_supported_config` 的第 5、11 项筛掉候选）。权重加载之后按选中的后端转换布局，`make_moe_kernel` 把 prepare/finalize 和专家对象拼成 `FusedMoEKernel`；权重布局和激活格式从此固定，专家实现不能再换。第二次在每一步：`TritonExperts.apply` 按本步 token 数 M 调 `try_get_optimal_moe_config` 取分块参数（覆盖值 → 用户目录 → `configs/` 下的调优 JSON 取最近的键 → 默认配置），同样每步才定的还有要不要排序、`TritonOrDeepGemmExperts` 用哪个 kernel、共享专家走哪种重叠顺序。每步的决定只能在不改变权重摆法和激活格式的范围内做；开了 CUDA Graph 时它们只在捕获时执行一次，M 是捕获尺寸。详见[第二章](#二构造时的决定选专家实现)、[第四章](#四每步的决定按-token-数查分块参数)。

[^q1]: 由对应格式 oracle 的候选表和各专家类的能力声明一起推出。先按 GPU 和配置排表（例如 Hopper 上的分块 FP8：`ep_size` 为 1 时 Triton 提到最前，大于 1 时 FlashInfer CUTLASS 提到最前），再对每个类过 14 项检查，第一个全部通过的胜出。几个常见结果：H100 上分块 FP8 只开张量并行选 `TritonExperts`，开了专家并行选 `FlashInferExperts`；B200 上分块 FP8 不用 all2all kernel 时选 `TrtLlmFp8ExpertsMonolithic`，用 FlashInfer one-sided 时选 `TrtLlmFp8ExpertsModular`；H100 上 NVFP4 选 Humming（按 W4A16 执行）；gpt-oss 的 MXFP4 在 H100 上选 OAI Triton 的 kernel，在 B200 上选 TRT-LLM；MI300X 上默认落到 Triton，设了 `VLLM_ROCM_USE_AITER=1` 才用 AITER。候选顺序的调整只有一部分在源码注释里写了原因，Hopper 分块 FP8 的那条只写了偏好。详见[第三章](#三常见部署选到哪个专家实现)。

[^q2]: 写一个 `FusedMoEExpertsModular` 的子类（kernel 自己做路由的继承 `FusedMoEExpertsMonolithic`），实现九个方法：六个能力声明 `activation_format`、`_supports_current_device`、`_supports_no_act_and_mul`、`_supports_quant_scheme`、`_supports_activation`、`_supports_parallel_config`，以及每步用到的 `workspace_shapes`、`finalize_weight_and_reduce_impl`、`apply`。kernel 要的权重布局和 checkpoint 不同时，FP8 写静态方法 `prepare_fp8_weights`，其他格式改对应 oracle 的 `convert_to_*_kernel_format`。登记在 `fused_moe/oracle/` 下对应量化格式的文件里：后端枚举、`backend_to_kernel_cls`、候选表的位置、`--moe-backend` 名字的映射，名字还要加进 `vllm/config/kernel.py` 的 `InTreeMoEBackend`。树外插件不改仓库：平台类重写 `get_moe_backends()` 返回名字到专家类的字典（v0.35.0 只有 FP8 的 oracle 会查它），或者用 `CustomOp.register_oot`、`PluggableLayer.register_oot` 换掉更大的一块。详见[第五章](#五接进-vllm加一种专家实现)。
