---
layout: post
series: operator-engineering
title: "算子工程（09）：多实现的选择与回退"
subtitle: "Multiple Implementations: Selection, Fallback and Operator Granularity"
tags: [Operator, Kernel, vLLM, Quantization, Architecture, AI-Infra]
catalog: true
---

[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)拆开 RMSNorm 时，已经讲过 vLLM 怎样为一个 IR 算子挑 provider：`IrOp` 上挂着几个实现，一张优先级表，一个 `dispatch` 循环。那是一套机制。同一个 vLLM 进程里还并存着另外几套：`CustomOp` 按平台选整层的 forward，低比特线性层按一张有序表选 GEMM kernel，attention 按配置选后端。这一篇把它们放在一起比较，从比较里得出一个选择层该满足的条件，再讨论回退该怎么设计、候选算子该拆多细，以及选择层缺位时选择会漏到哪里去。

贯穿全篇的例子是一个低比特线性层。用 vLLM v0.28.0 在一块 [H100](# "tip: NVIDIA Hopper 架构的数据中心 GPU，compute capability 为 9.0。本系列默认的硬件是 H100 SXM。") 上服务 Llama-3-8B 的 [GPTQ](# "tip: 一种训练后量化方法：逐层求解，把权重量化到 4 bit 或 8 bit，同时用二阶信息补偿误差。") 4 bit 量化版本，checkpoint 的量化配置是这样的：

```json title="GPTQ checkpoint 的 quantize_config.json（示意）"
{
  "bits": 4,
  "group_size": 128,
  "desc_act": false,
  "sym": true
}
```

权重是 4 bit、每 128 个输入通道共用一组 scale，激活仍是 bf16，这种组合叫 [W4A16](# "tip: 权重 4 bit、激活 16 bit 的写法；W8A8 是权重和激活都 8 bit。")。每层的 `qkv_proj` 是一个这样的线性层，vLLM 要在加载模型时为它挑一个矩阵乘 kernel。CUDA 上能做低比特权重矩阵乘的实现有八个。本文的核心问题是：

> **vLLM 的低比特线性层在 CUDA 上有 8 个候选，一个 W4A16、group size 128 的层是怎样选到实现的，全都不能做时会发生什么？[^q0] 整层大算子什么时候值得做？[^q1]**

> **「这一次用哪个实现」是一项独立的职责：有序的候选、实现自己声明的能力、一个必定成功的兜底、一份能解释的选择结果。选择层缺了其中一样，选择就会漏进模型代码、kernel 的 launch 函数或者环境变量里。**

## 一、总览

本文按**从一次具体的选择到选择层的设计**来组织：第二章跟着一个 GPTQ 线性层走完一次选择；第三章把这套机制和 vLLM 里另外三套放在一起比；第四章从比较里抽出一个好的选择层要满足的四个条件；第五章单独讲其中最难的一条，回退；第六章退一步看候选本身，一个算子拆多细决定了有多少东西要选；第七章看选择层缺位时，选择写到了哪里。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从一个 GPTQ 线性层的选择到选择层的设计
flowchart TB
    subgraph GF["事实（第二、三章）"]
        direction TB
        C2["<b>一个 GPTQ 线性层怎样选到 kernel（第二章）</b><br/>• MPLinearLayerConfig 与八个候选<br/>• 逐个 can_implement，全都不能做时抛 ValueError<br/>• 查实际运行的 kernel：日志、层字段、profiler"]
        C3["<b>四套选择机制（第三章）</b><br/>• CustomOp、低比特线性层、IR 优先级表、attention 后端<br/>• 粒度、依据、何时决定、失败行为等七个维度"]
        C2 -- "同一进程里还有三套" --> C3
    end
    subgraph GS["标准（第四、五章）"]
        direction TB
        C4["<b>好的选择层（第四章）</b><br/>• 有序候选、能力自声明<br/>• 必定成功的兜底、可解释的结果"]
        C5["<b>回退设计（第五章）</b><br/>• 静默回退还是报错<br/>• 参考实现兜底的代价"]
        C4 -- "四个条件里最难的一条" --> C5
    end
    subgraph GB["边界（第六、七章）"]
        direction TB
        C6["<b>算子粒度（第六章）</b><br/>• 原语、复合算子、整层算子<br/>• 对融合、复用、测试的影响"]
        C7["<b>越层写法（第七章）</b><br/>• 选择写进模型、kernel launch、环境变量<br/>• 怎样收回到选择层"]
        C6 -- "选择层缺位时" --> C7
    end
    C3 -- "比较出好坏的标准" --> C4
    C5 -- "候选本身拆多细" --> C6
    classDef case fill:#e3f2fd,stroke:#1565c0
    classDef rule fill:#fff3e0,stroke:#b45309
    classDef bound fill:#e8f5e9,stroke:#2e7d32
    class C2,C3 case
    class C4,C5 rule
    class C6,C7 bound
```

**说明**：

- **事实 ① 一个 GPTQ 线性层怎样选到 kernel**：从 `MPLinearLayerConfig` 和八个候选出发，逐个 `can_implement`，全都不能做时抛 `ValueError`；再用日志、层对象的字段和 profiler 查实际跑的是哪个 kernel（[第二章](#二一个-gptq-线性层怎样选到-kernel)）。
- **事实 ② 四套选择机制**：同一进程里另外三套机制，和低比特线性层一起按七个维度比较（[第三章](#三四套选择机制的比较)）。
- **标准 ① 好的选择层**：从比较里抽出四个条件：有序候选、能力自声明、必定成功的兜底、可解释的结果（[第四章](#四一个好的选择层要满足的四个条件)）。
- **标准 ② 回退设计**：四个条件里最难的一条：静默回退还是报错，各在什么情形下合适（[第五章](#五回退设计静默回退还是报错)）。
- **边界 ① 算子粒度**：选择层管的是同一粒度上的候选；一个算子拆多细，决定了有多少东西要选（[第六章](#六算子粒度的折中)）。
- **边界 ② 越层写法**：选择层管不到的地方，选择写进了模型、kernel launch 和环境变量，怎样收回来（[第七章](#七越层写法)）。

四套机制在例子里各管什么：

| 机制 | 入口 | 在 Llama-3-8B GPTQ 的一层里选什么 | 本文在哪讲 |
|---|---|---|---|
| `CustomOp` | `CustomOp.dispatch_forward` | `input_layernorm` 用 `forward_cuda` 还是 `forward_native` | 第三章 |
| 低比特线性层 | `choose_mp_linear_kernel` | `qkv_proj`、`o_proj`、`gate_up_proj`、`down_proj` 用哪个 GEMM kernel | 第二章 |
| IR 优先级表 | `IrOp.dispatch` | `rms_norm` 用哪个 provider | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)，本文只做比较 |
| attention 后端 | `CudaPlatform.get_attn_backend_cls` | `self_attn.attn` 用哪个 attention 后端 | 第三章 |

Table: 一个 Llama 解码层里的四套选择机制

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一个 GPTQ 线性层怎样选到 kernel | 从 checkpoint 到 `MPLinearLayerConfig`<br/>CUDA 上的八个候选<br/>`choose_mp_linear_kernel` 的循环<br/>全都不能做时<br/>部署者能动的两个开关<br/>选中之后：权重按 kernel 重排<br/>怎么知道实际跑的是哪个实现 |
| 三 | 四套选择机制的比较 | `CustomOp`<br/>低比特线性层<br/>IR 优先级表<br/>attention 后端<br/>何时决定、结果存在哪里<br/>七个维度的对比 |
| 四 | 好的选择层 | 有序候选<br/>能力自声明<br/>必定成功的兜底<br/>可解释、可观测<br/>四套机制对照四个条件 |
| 五 | 回退设计 | 三个时间点的失败<br/>静默回退的例子<br/>报错的例子<br/>参考实现兜底的代价<br/>什么时候该静默、什么时候该报错 |
| 六 | 算子粒度 | 三种粒度<br/>QK-Norm：模型写原语，融合交给 pass<br/>整层算子：MoE 层<br/>拆多细 |
| 七 | 越层写法 | 写进模型代码<br/>写进 kernel 的 launch 函数<br/>写进环境变量<br/>收回到选择层 |
| 八 | 本文小结 |  |
| 九 | 自测 | 9 道题 |

Table: 本文的章节安排

## 二、一个 GPTQ 线性层怎样选到 kernel

### 1. 从 checkpoint 到 `MPLinearLayerConfig`

GPTQ checkpoint 在 vLLM v0.28.0 里由 `AutoGPTQConfig` 读取。`quant_method` 写成 `gptq` 的 checkpoint，`override_quantization_method` 会把它交给这个类。它先把（位数，是否对称）映射成一个标量类型：

```python title="vllm/model_executor/layers/quantization/auto_gptq.py：AutoGPTQConfig.TYPE_MAP（v0.28.0）"
TYPE_MAP = {
    (4, True): scalar_types.uint4b8,
    (8, True): scalar_types.uint8b128,
}
```

[`uint4b8`](# "tip: vLLM 的标量类型名：无符号 4 bit 整数，带一个固定偏置 8，存的 0~15 解码成 -8~7。对称量化不需要单独存 zero point。") 是对称 4 bit 量化的存储类型。每个线性层构造时，`AutoGPTQLinearMethod.create_weights` 把这一层的形状和量化参数装进一个 `MPLinearLayerConfig`，交给选择函数：

```python title="vllm/model_executor/layers/quantization/auto_gptq.py：AutoGPTQLinearMethod.create_weights（v0.28.0，节选）"
mp_linear_kernel_config = MPLinearLayerConfig(
    full_weight_shape=(input_size, output_size),
    # !ref part +3
    partition_weight_shape=(
        input_size_per_partition,
        output_size_per_partition,
    ),
    weight_type=self.quant_config.quant_type,
    act_type=params_dtype if input_dtype is None else input_dtype,
    group_size=self.quant_config.group_size,
    zero_points=False,
    # !ref gidx
    has_g_idx=self.quant_config.desc_act,
)

kernel_type = choose_mp_linear_kernel(mp_linear_kernel_config)

# !ref log +3
if kernel_type.__name__ not in self._kernel_backends_being_used:
    logger.info("Using %s for AutoGPTQLinearMethod", kernel_type.__name__)
    self._kernel_backends_being_used.add(kernel_type.__name__)
```

节选省略了之后创建 `qweight`、`scales`、`qzeros`、`g_idx` 四个参数的代码。

**说明**：

- `full_weight_shape` 是整个权重的（输入维，输出维），[`partition_weight_shape`](#part) 是这张卡上的那一份。[TP](# "tip: Tensor Parallelism，张量并行：把一个矩阵按行或按列切到几张卡上，各算一部分再通信合并。")=1 时两者相同；
- [`has_g_idx`](#gidx) 来自 checkpoint 的 `desc_act`。`desc_act: true` 的 checkpoint 叫 act-order 量化：量化时按激活大小重新排列输入通道，于是第 i 个输入通道属于哪一组要靠一张下标表 `g_idx` 查，kernel 要先按这张表置换激活。很多 kernel 不支持它，或者只在输入维没被切分时支持；
- `zero_points` 写死为 `False`：对称量化用固定偏置代替 zero point；
- 选中之后[打一条 info 日志](#log)，同一种 kernel 在一个进程里只打一次。被跳过的候选为什么被跳过，日志里没有。

`MPLinearLayerConfig` 是选择的**全部输入**：候选的 `can_implement` 只读这七个字段（外加当前平台），不看权重的数值，也不看这一步有多少个 token。所以选择可以在构造层时、权重还没读进来之前就做完。这个 dataclass 还有第八个字段 `out_type`，默认是 `None`，GPTQ 不设它；八个候选里只有要求 bf16 输出的 `CutlassW4A8LinearKernel` 检查它。

Llama-3-8B 的 `qkv_proj` 输入维 4096，输出维是 32 个 query 头加 2 × 8 个 KV 头、每头 128 维：$$(32 + 2 \times 8) \times 128 = 6144$$。在 TP=1、bf16 激活下，它的配置是：

| 字段 | 值 | 来源 |
|---|---|---|
| `full_weight_shape` | `(4096, 6144)` | 模型结构 |
| `partition_weight_shape` | `(4096, 6144)` | TP=1，不切 |
| `weight_type` | `uint4b8` | `bits: 4`、`sym: true` |
| `act_type` | `torch.bfloat16` | 模型的 `params_dtype` |
| `group_size` | `128` | `group_size: 128` |
| `zero_points` | `False` | 对称量化 |
| `has_g_idx` | `False` | `desc_act: false` |

Table: Llama-3-8B GPTQ 的 qkv_proj 在 TP=1 时的 MPLinearLayerConfig

**说明**：

- `uint4b8` 的一个权重占 4 bit，存的是 0~15，用的时候减 8 得到 -8~7：存 3 就是 -5，再乘这一组的 scale 才是真正的权重值。kernel 选错了存储类型，读出来的数就全错，所以 `weight_type` 是每个候选都要检查的字段；
- `group_size: 128` 的意思是沿输入维每 128 个权重共用一个 bf16 scale。`qkv_proj` 每个输出列有 $$4096 \div 128 = 32$$ 组，整层 $$32 \times 6144 = 196{,}608$$ 个 scale，约 0.39 MB；权重本身 $$4096 \times 6144 \times 0.5 = 12{,}582{,}912$$ 字节，约 12.58 MB。第五章第 4 节的访存估算用的就是这两个数；
- 形状、TP、act-order 三样决定了同一个 checkpoint 的不同层会拿到不同的配置，第 4 节会看到这一点让同一个模型的四个投影选到不同的 kernel。

### 2. CUDA 上的八个候选

候选表是一个以平台为键的字典，每个平台一张按性能排好的列表。CUDA 上有八个，详细的家族划分见[《推理侧算子》](/inference-side-operators.html)。每个候选是一个 `MPLinearKernel` 子类，用两个类方法声明自己能做什么：`get_min_capability` 返回最低的 [compute capability](# "tip: NVIDIA GPU 的架构版本号，vLLM 写成两位整数：Ampere A100 是 80，Hopper H100 是 90，Blackwell B200 是 100。")，`can_implement(config)` 返回（能不能做，不能做的理由）。

| 下标 | 实现 | 最低算力 | `can_implement` 的主要条件 |
|---:|---|---:|---|
| 0 | `CutlassW4A8LinearKernel` | 90 | 只在算力正好 90 上<br/>激活必须是 `float8_e4m3fn`<br/>权重 `int4`、group size 128、无 zero point、无 `g_idx` |
| 1 | `MacheteLinearKernel` | 90 | 只在算力正好 90 上<br/>权重 `uint4b8` 或 `uint8b128`（无 zero point 时）<br/>bf16 / fp16 激活时 group size 为 -1、64、128<br/>有 `g_idx` 时输入维不能被切分<br/>输入维是 64 的倍数、输出维是 128 的倍数 |
| 2 | `AllSparkLinearKernel` | 80 | 只在算力 80~89 上<br/>只支持 `uint8b128`、按通道量化<br/>无 `g_idx`、无 zero point |
| 3 | `MarlinLinearKernel` | 75 | 权重类型在 Marlin 支持的列表里<br/>group size 为 -1、32、64、128<br/>有 `g_idx` 时形状必须对齐 thread tile<br/>没有 `g_idx` 时不对齐的形状靠补零解决，但每张卡的输入维要能被 group size 整除 |
| 4 | `ConchLinearKernel` | 80 | 装了 `conch-triton-kernels` 包<br/>group size 为 -1、128，无 `g_idx` |
| 5 | `ExllamaLinearKernel` | 60 | 激活只能是 fp16<br/>有 `g_idx` 时输入维不能被切分 |
| 6 | `TritonW4A16LinearKernel` | 0 | 只支持 4 bit 权重<br/>激活 bf16 / fp16，无 `g_idx` |
| 7 | `HummingLinearKernel` | 75 | 装了 `humming` 包，无 `g_idx` |

Table: vLLM v0.28.0 低比特线性层在 CUDA 上的八个候选

**说明**：

- 顺序就是优先级，源码在表上只写了一行注释「in priority/performance order (when available)」。前两个是 Hopper 专用的 [CUTLASS](# "tip: NVIDIA 的 C++ 模板库，用来写高性能 GEMM 与卷积 kernel。") kernel，第四个 Marlin 是从 Turing 起都能用的通用 kernel，后面是适用面更窄或依赖外部包的实现；
- 平台检查和参数检查没有分开：Machete 的 `can_implement` 第一件事是 `is_device_capability(90)`，`get_min_capability` 只给了下限，「只在 Hopper 上」这个上限写在 `can_implement` 里；
- 表尾的 `HummingLinearKernel` 要装了 `humming` 包才可用，不是一个什么都接的兜底。这张表**没有参考实现**。

平台条件（最低算力，加上 `can_implement` 里写死的算力范围）先把候选筛掉一批，剩下的才比参数。同一个 checkpoint 换一代 GPU，前面能参与比较的候选就不同：

| GPU（compute capability） | 平台条件放行的候选 | 被平台条件挡掉的候选 |
|---|---|---|
| A100（80） | AllSpark、Marlin、Conch、Exllama、Triton、Humming | CutlassW4A8、Machete（最低算力 90） |
| H100（90） | CutlassW4A8、Machete、Marlin、Conch、Exllama、Triton、Humming | AllSpark（只认 80~89） |
| B200（100） | Marlin、Conch、Exllama、Triton、Humming | CutlassW4A8、Machete（要求正好 90）<br/>AllSpark（只认 80~89） |

Table: 三代 GPU 上低比特线性层的平台条件各放行哪些候选（vLLM v0.28.0）

**说明**：

- 「正好 90」来自 `is_device_capability(90)`，「80~89」来自 AllSpark 的 `check_allspark_supported_dtype_shape`。B200 比 H100 新，反而用不了 Hopper 专用的两个 kernel，落到 Marlin；
- 在 H100 上，排在 Machete 后面的 Marlin 是**第一个与架构无关的候选**。Machete 做不了的层（第 4 节）多半落到它，所以排查「为什么这层没用 Machete」时，先看日志里有没有 Marlin。

### 3. `choose_mp_linear_kernel` 的循环

```python title="vllm/model_executor/kernels/linear/__init__.py：choose_mp_linear_kernel（v0.28.0，节选）"
platform_kernels = _POSSIBLE_KERNELS.get(current_platform._enum, [])

# !ref backend +1
# Apply --linear-backend filtering when set.
platform_kernels = _resolve_backend_kernels(platform_kernels, "mixed-precision")

failure_reasons = []
for kernel in platform_kernels:
    # !ref disabled +5
    if kernel.__name__ in envs.VLLM_DISABLED_KERNELS:
        failure_reasons.append(
            f" {kernel.__name__} disabled by environment variable"
        )
        continue
    # !ref cap +9
    if (
        compute_capability is not None
        and kernel.get_min_capability() > compute_capability
    ):
        failure_reasons.append(
            f"{kernel.__name__} requires capability "
            f"{kernel.get_min_capability()}, current compute "
            f" capability is {compute_capability}"
        )
        continue

    # !ref impl +6
    can_implement, failure_reason = kernel.can_implement(config)
    if can_implement:
        return kernel
    else:
        failure_reasons.append(
            f" {kernel.__name__} cannot implement due to: {failure_reason}"
        )

# !ref raise +4
raise ValueError(
    "Failed to find a kernel that can implement the "
    "WNA16 linear layer. Reasons: \n" + "\n".join(failure_reasons)
)
```

节选省略了函数开头从 `current_platform` 取 compute capability 的几行。

**说明**：

- 对每个候选依次做三道检查：[是否被环境变量禁用](#disabled)，[最低算力够不够](#cap)，[`can_implement` 是否通过](#impl)。三道检查各往 `failure_reasons` 里记一条理由；
- 第一个三道都通过的候选立即返回，之后的候选不再检查。这是**首个命中**的选法；
- 循环跑完还没返回，就把全部理由拼成一条消息[抛 `ValueError`](#raise)，没有回退；
- 循环之前还有一步[按 `--linear-backend` 过滤](#backend)，本章第 5 节讲。

把两个情形放在同一张候选表上：情形一是上面的 `qkv_proj`；情形二假设换成一个 act-order 量化的 Llama-2-7B，TP=4，看它的 `down_proj`（输入维 11008，切成 4 份后每张卡 2752）。

![choose_mp_linear_kernel 在 H100 上对两个 MPLinearLayerConfig 逐个检查 CUDA 候选表](/img/in-post/multiple-implementations-selection-and-fallback-mp-candidates.svg)

**说明**：

- 八个候选的最低算力都不超过 90，第二道检查在 H100 上不会拒绝任何一个，拒绝全部来自 `can_implement`；
- 情形一：下标 0 的 `CutlassW4A8LinearKernel` 要求 FP8 激活，被拒；下标 1 的 `MacheteLinearKernel` 三道全过，被选中。它之前记下的那一条理由随函数返回被丢弃，日志里只有「Using MacheteLinearKernel for AutoGPTQLinearMethod」；
- 情形二：`has_g_idx` 为真、输入维被切成 2752，八个候选依次以不同理由拒绝（下一节逐条列出），函数抛 `ValueError`；
- 「条数」一列是检查完这个候选后 `failure_reasons` 的长度：情形一停在 1，情形二一路涨到 8。**这个列表只在失败时才有人读**。

情形一里 Machete 的 `can_implement` 逐行求值（源码在 `mixed_precision/machete.py`，常量在 `utils/machete_utils.py`）：

| 检查 | 情形一的值 | 结果 |
|---|---|---|
| `current_platform.is_cuda()` | CUDA | 过 |
| `is_device_capability(90)` | H100 是 9.0 | 过 |
| `has_g_idx` 且输入维被切分 | `has_g_idx` 为假 | 过 |
| `weight_type` 在 `query_machete_supported_quant_types(False)` 里 | `uint4b8` ∈ `[uint4b8, uint8b128]` | 过 |
| `group_size` 在 `query_machete_supported_group_sizes(bf16)` 里 | 128 ∈ `[-1, 64, 128]` | 过 |
| 输入维是 `MACHETE_PREPACKED_BLOCK_SHAPE[0]` 的倍数 | $$4096 \bmod 64 = 0$$ | 过 |
| 输出维是 `MACHETE_PREPACKED_BLOCK_SHAPE[1]` 的倍数 | $$6144 \bmod 128 = 0$$ | 过，返回 `(True, None)` |

Table: 情形一里 MacheteLinearKernel.can_implement 的逐项检查

`MACHETE_PREPACKED_BLOCK_SHAPE = [64, 128]` 是 Machete 预打包权重的分块大小：权重按 64 × 128 的块重排，形状不是块的整数倍就排不进去，所以最后两项不是性能偏好，而是布局的硬约束。

### 4. 全都不能做时

情形二的八条理由，按各候选 `can_implement` 的源码逐条推出（未实际加载这个模型），按候选顺序：

| 下标 | 实现 | 拒绝它的那一条检查 |
|---:|---|---|
| 0 | `CutlassW4A8LinearKernel` | 激活不是 `float8_e4m3fn` |
| 1 | `MacheteLinearKernel` | 有 `g_idx`，且 `partition_weight_shape[0]`（2752）不等于 `full_weight_shape[0]`（11008） |
| 2 | `AllSparkLinearKernel` | 不支持 act-order |
| 3 | `MarlinLinearKernel` | 有 `g_idx` 时走严格的形状检查：每张卡的输入维 2752 不是 `GPTQ_MARLIN_MIN_THREAD_K`（128）的倍数 |
| 4 | `ConchLinearKernel` | 不支持 `g_idx`（没装 conch 包时，在更后面的一项检查上也会被拒） |
| 5 | `ExllamaLinearKernel` | 有 `g_idx`，且输入维被切分 |
| 6 | `TritonW4A16LinearKernel` | 不支持 `g_idx` |
| 7 | `HummingLinearKernel` | 没装 `humming` 包；装了也因为 `g_idx` 被拒 |

Table: 情形二里八个候选各自的拒绝理由

这八条理由按候选顺序追加进 `failure_reasons`，循环结束后用换行连起来放进异常消息。按源码里的字符串拼出来是这样（没有实际加载这个模型；Humming 一行假设没装 `humming` 包）：

![情形二里 failure_reasons 逐条追加的理由与拼出的 ValueError 消息（按 vLLM v0.28.0 源码推出）](/img/in-post/multiple-implementations-selection-and-fallback-reasons.svg)

**说明**：

- 这条错误在**启动时**抛出，模型还没开始加载权重，部署者在服务上线前就能看到；
- 八条理由并列在一条消息里，部署者能看出问题出在 act-order 和 TP 的组合上：把 TP 改成 2（每张卡 5504，是 128 的倍数），Marlin 就能做；
- Marlin 的那条理由里带着一句建议「Consider reducing tensor_parallel_size or running with --quantization gptq」。在 v0.28.0 里 `gptq`、`gptq_marlin`、`auto_gptq` 三个名字都映射到同一个 `AutoGPTQConfig`，第二个建议走的还是这张候选表，帮不上忙。**错误信息里的建议也是选择层的一部分，候选表合并了，建议要跟着改。**

失败的只是 `down_proj` 这一种层，同一个模型的另外三个投影都选得到 kernel。Llama-2-7B 的隐藏维 4096、32 个 KV 头（没有 GQA）、FFN 中间维 11008；列并行（[ColumnParallel](# "tip: 按输出维切分权重，每张卡算一部分输出列，输入不切。qkv_proj、gate_up_proj 是这种。")）的层切输出维，行并行（[RowParallel](# "tip: 按输入维切分权重，每张卡用一部分输入算出部分和，再做 all-reduce。o_proj、down_proj 是这种。")）的层切输入维。在 TP=4、act-order 下逐层推一遍：

| 层 | 切分 | `partition_weight_shape` | 拒绝它的前几个候选 | 选中 |
|---|---|---|---|---|
| `qkv_proj` | 列并行 | (4096, 3072) | CutlassW4A8：激活不是 FP8 | Machete：输入维没切，act-order 可以做；$$4096 \bmod 64 = 0$$，$$3072 \bmod 128 = 0$$ |
| `o_proj` | 行并行 | (1024, 4096) | CutlassW4A8<br/>Machete：act-order 且输入维被切<br/>AllSpark：不支持 act-order | Marlin：$$1024 \bmod 128 = 0$$ |
| `gate_up_proj` | 列并行 | (4096, 5504) | CutlassW4A8 | Machete：$$5504 \bmod 128 = 0$$ |
| `down_proj` | 行并行 | (2752, 4096) | 全部八个 | 无，抛 `ValueError` |

Table: act-order 的 Llama-2-7B 在 H100、TP=4 时第 0 层四个投影的选择结果（按源码推出）

**说明**：

- 层按 `qkv_proj`、`o_proj`、`gate_up_proj`、`down_proj` 的顺序构造。启动日志会先出现「Using MacheteLinearKernel for AutoGPTQLinearMethod」和「Using MarlinLinearKernel for AutoGPTQLinearMethod」两行，再在第 0 层的 `down_proj` 上报错；
- 行并行的层把输入维切开，act-order 的 `g_idx` 又让每个输入通道属于哪一组要查表，两者叠加，是 act-order checkpoint 在大 TP 下最常见的失败原因。

报错之后怎么改，把候选表重新套一遍就知道：

| 改法 | `down_proj` 的配置 | 逐个候选 | 结果 |
|---|---|---|---|
| TP 改成 2 | (5504, 4096)，`has_g_idx` 为真 | CutlassW4A8、Machete、AllSpark 同上被拒<br/>Marlin 严格检查：输出维 $$4096 \bmod 64 = 0$$；输入维 $$5504 \bmod 128 = 0$$，既对齐 `min_thread_k`，也是整数个量化组 | Marlin |
| 换成 `desc_act: false` 的 checkpoint，TP 仍为 4 | (2752, 4096)，`has_g_idx` 为假 | CutlassW4A8 被拒<br/>Machete：没有 act-order；$$2752 \bmod 64 = 0$$，$$4096 \bmod 128 = 0$$ | Machete |
| TP 仍为 4，`--quantization gptq` | 同情形二 | 还是同一个 `AutoGPTQConfig`、同一张表 | 还是 `ValueError` |

Table: 情形二的三种改法逐条套候选表的结果

**说明**：

- 第二种改法里，如果 Machete 也被跳过（比如用 `VLLM_DISABLED_KERNELS` 禁掉），Marlin 并不能接手：没有 `g_idx` 时 Marlin 要求每张卡的输入维能被 group size 整除，$$2752 \bmod 128 = 64$$，一个量化组会跨两张卡，补零也修不了，源码里的理由是「in_features per partition 2752 is not divisible by group_size = 128」；
- 改 TP 改变的是每张卡的计算量和显存，换 checkpoint 改变的是精度（act-order 是为了精度才做的重排）。哪个能接受是部署者的判断，选择层要做的是把每个候选差在哪说清楚。

### 5. 部署者能动的两个开关

两个开关都在第 3 节那个循环的入口起作用：

| 开关 | 在循环里的位置 | 作用 | 作用范围 |
|---|---|---|---|
| `VLLM_DISABLED_KERNELS`（环境变量，逗号分隔的类名） | 循环里的第一道检查 | 类名在列表里的候选跳过，并记一条「disabled by environment variable」 | 低比特线性层的各个家族（mixed precision、scaled mm、MXFP4、MXFP6、MXFP8、NVFP4） |
| `--linear-backend`（`KernelConfig.linear_backend`，默认 `auto`） | 循环之前，`_resolve_backend_kernels` | 按 `_LINEAR_BACKEND_KERNEL_MAP` 只保留属于这个后端的候选，被过滤掉的不记理由 | 同上 |

Table: 低比特线性层的两个开关

拿情形一（H100 上的 `qkv_proj`）试六种设置：

![六种开关设置下情形一的八个候选各自的结果（H100，Llama-3-8B 的 qkv_proj）](/img/in-post/multiple-implementations-selection-and-fallback-switches.svg)

| 列 | 设置 | 结果与原因 |
|---|---|---|
| ① | 都不设 | Machete，第 3 节已推过 |
| ② | `VLLM_DISABLED_KERNELS=MacheteLinearKernel` | Machete 被跳过；AllSpark 因算力 90 不在 80~89 被拒；Marlin 选中 |
| ③ | `VLLM_DISABLED_KERNELS="MacheteLinearKernel, MarlinLinearKernel"`（逗号后有空格） | 想禁掉两个，实际只禁掉 Machete，仍选中 Marlin |
| ④ | `--linear-backend marlin` | 表里只剩 Marlin，选中 |
| ⑤ | `--linear-backend cutlass` | 表里只剩 `CutlassW4A8LinearKernel`，因激活不是 FP8 被拒，抛 `ValueError`，理由只有一条 |
| ⑥ | `--linear-backend deep_gemm` | mixed precision 家族里没有 DeepGEMM 的 kernel，告警一次，用不过滤的表，仍选 Machete |

Table: 图中六种开关设置与结果

③ 是一个不报错的坑。`envs.py` 解析这个变量只做了一次 `split`：

```python title="vllm/envs.py：VLLM_DISABLED_KERNELS 的解析（v0.28.0）"
"VLLM_DISABLED_KERNELS": lambda: (
    []
    if "VLLM_DISABLED_KERNELS" not in os.environ
    else os.environ["VLLM_DISABLED_KERNELS"].split(",")
),
```

`"MacheteLinearKernel, MarlinLinearKernel".split(",")` 得到 `['MacheteLinearKernel', ' MarlinLinearKernel']`，第二项带着前导空格，`kernel.__name__ in envs.VLLM_DISABLED_KERNELS` 对 Marlin 为假。部署者本想让表落到 Triton（Conch 没装、Exllama 只接 fp16 激活，都会被拒，Triton 是下一个能做的），结果还是 Marlin，而日志里只有一行「Using MarlinLinearKernel for AutoGPTQLinearMethod」，看起来像是生效了。**写这个变量不要带空格；改完看启动日志里的 kernel 名，确认它变成了你想要的那个。**

**说明**：

- 两个开关都只能**删**候选，不能**排**候选：没有办法让 Marlin 排在 Machete 前面而又保留 Machete 作后备；
- `--linear-backend` 对「这个后端在本家族里一个 kernel 都没有」和「有，但做不了这一层」两种情况处理不同：前者退回不过滤的表并告警，因为一个模型里常有几种量化格式的层，指定的后端通常只覆盖其中一种；后者抛错，尊重部署者的明确意图。源码在 `_resolve_backend_kernels` 的文档字符串里写了这个理由；
- `envs.py` 里 `VLLM_DISABLED_KERNELS` 的注释还写着「Currently only affects MPLinearKernel selection」，而同一文件之外，scaled mm、MXFP8、MXFP4、MXFP6、NVFP4 的选择函数都在读它。开关的作用范围变了，文档没跟上。

插件也能往表里加候选：`register_linear_kernel(kernel_class, platform, kernel_type="mp")` 把一个类**追加到表尾**。追加进来的 kernel 只有在前面八个都不能做时才会被选中；想让它优先，只能用 `VLLM_DISABLED_KERNELS` 把前面的逐个禁掉。

### 6. 选中之后：权重按 kernel 重排

选中的类被实例化成 `AutoGPTQLinearMethod.kernel`。权重加载完以后，`process_weights_after_loading` 调用 kernel 自己的同名方法，Machete 在这里调用 `ops.machete_prepack_B` 把 `qweight` 重排成它的分块布局。从这一刻起，**显存里的权重格式属于 Machete**，别的 kernel 读不了。

`qkv_proj` 在 `create_weights` 里登记了四个参数，`weight_loader` 按 checkpoint 的原样填进去。`qweight` 是 int32，每个 int32 沿输入维装 8 个 4 bit 权重，所以形状是 $$(4096 \div 8,\ 6144) = (512,\ 6144)$$。同一份数据交给两个不同的 kernel，处理完是这样：

![qkv_proj 的四个参数在加载后、Machete 重排后、假如选中 Marlin 时的形状（Llama-3-8B GPTQ，TP=1，vLLM v0.28.0）](/img/in-post/multiple-implementations-selection-and-fallback-repack.svg)

**说明**：

- 两条路的 `qweight` 字节数相同：$$512 \times 6144 \times 4 = 256 \times 12288 \times 4 = 12{,}582{,}912$$ 字节，只是元素顺序不同。Machete 按 `MACHETE_PREPACKED_BLOCK_SHAPE` 的 64 × 128 分块重排，形状不变（`machete_prepack_B` 的 fake 实现就是 `empty_like`）；Marlin 的 `gptq_marlin_repack` 以 16 个输入通道为一个 tile 重排（`marlin_tile_size = 16`），形状变成 $$(4096 \div 16,\ 6144 \times 16 \div 8)$$；
- `scales` 也跟着 kernel 走：Machete 只做一次 `contiguous`，Marlin 用 `marlin_permute_scales` 打乱列序。所以换 kernel 不只是换 `qweight` 的读法，**这一层所有被重排过的参数都要重新排一遍**；
- 不用的参数处理方式也不同：Machete 不碰 `qzeros`（对称量化不读）和 `g_idx`（`has_g_idx` 为假不读），原样留在显存里，每层约 $$98{,}304 + 16{,}384$$ 字节；Marlin 把它们换成长度为 0 的空张量。

这决定了这套选择**只能在加载时做一次**：想在运行时按 batch 大小换成 Marlin，就得同时存两份按不同布局排好的权重。按第五章第 4 节的口径，Llama-3-8B 线性层约 69.8 亿个参数，4 bit 一份约 $$6.98 \times 10^9 \times 0.5 \approx 3.49$$ GB，多存一份就多占这么多显存，KV cache 能用的显存少掉同样多。第三章会看到，IR 算子的 `rms_norm` 没有这个约束，所以它能每次调用都选一次。

选择也是**逐层**的：同一个模型里，`qkv_proj` 和 TP 切分了输入维的 `o_proj`、`down_proj` 拿到的是不同的 `MPLinearLayerConfig`，可能选到不同的 kernel。info 日志按 kernel 名去重，选到两种就各打一条，但不告诉你哪一层选了哪一种。

### 7. 怎么知道实际跑的是哪个实现

部署后常见的问题是「吞吐比预期低，是不是没用上 Machete」。能用的手段有四层，从粗到细：

| 手段 | 怎么做 | 能看到什么 | 看不到什么 |
|---|---|---|---|
| 启动日志（默认 INFO） | 找 `Using … for AutoGPTQLinearMethod` | 这个进程里用到了哪几种 kernel，每种一行 | 哪一层用了哪一种；没选更靠前的候选的原因 |
| DEBUG 日志 | 启动前设 `VLLM_LOGGING_LEVEL=DEBUG` | attention 后端每个被拒后端的理由；IR 算子装好的表（「Priority for vllm.ir.rms_norm set to …」）和每次跳过的 provider；`CustomOp` 启用、禁用的类 | 低比特线性层成功时的拒绝理由：`failure_reasons` 随函数返回被丢弃，没有任何日志 |
| 读层对象的字段 | 用 `LLM.apply_model` 在 worker 里遍历模型，读每层的 `quant_method.kernel` | 每一层选中的 kernel 类 | 运行时 C++ 里的二次分派（第七章第 2 节） |
| profiler | `--profiler-config '{"profiler": "torch", "torch_profiler_dir": "/abs/path"}'`，再用 `LLM.start_profile()` / `stop_profile()` 或 HTTP 接口 `/start_profile`、`/stop_profile` 包住几步推理 | 每一步实际调用的算子：Machete 是 `_C::machete_mm`，Marlin 是 `_C::marlin_gemm`，Exllama 是 `_C::gptq_gemm`；GPU 时间线上 Marlin 的 kernel 是 `marlin` 命名空间下的模板 `Marlin<…>` | 为什么是它 |

Table: 查实际运行的低比特 kernel 的四种手段（vLLM v0.28.0）

读层对象这一招要写几行代码。`LLM.apply_model(fn)` 把 `fn` 发到每个 worker，在那里以模型为参数调用它；V1 引擎默认在另一个进程里跑 worker，要把一个函数发过去，得先设 `VLLM_ALLOW_INSECURE_SERIALIZATION=1`，否则序列化会报「Object of type … is not serializable」：

```python title="查每一层选中的低比特 kernel（vLLM v0.28.0；需要 GPU，本文没有实跑）"
import os
os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

from vllm import LLM

def kernels_by_layer(model):
    out = {}
    for name, module in model.named_modules():
        # !ref kernel +3
        method = getattr(module, "quant_method", None)
        kernel = getattr(method, "kernel", None)
        if kernel is not None:
            out[name] = type(kernel).__name__
    return out

llm = LLM("<GPTQ 4 bit 的 Llama-3-8B checkpoint 路径>")
# !ref rank
per_rank = llm.apply_model(kernels_by_layer)
```

**说明**：

- [`quant_method.kernel`](#kernel) 就是第二章第 3 节选中的类的实例（`AutoGPTQLinearMethod.create_weights` 里 `self.kernel = kernel_type(...)`），字段名在 `auto_gptq.py` 里；没有量化的层 `quant_method` 是 `UnquantizedLinearMethod`，没有 `kernel` 属性，被跳过；
- [返回值](#rank)是一个列表，每个 worker 一项。TP=4 时有四项，四张卡的切分形状一样，结果也一样；
- vLLM 自带的 `get_model_inspection` 只打印 `quant=AutoGPTQLinearMethod`，到 quant method 为止，看不到 kernel。

把这几样串起来，就是一个排查流程：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：「这一层没用上预期的 kernel」的排查流程
flowchart TB
    S["<b>症状</b><br/>• 吞吐低于预期，或启动时报 ValueError"]
    L1["<b>看启动日志</b><br/>• Using … for AutoGPTQLinearMethod 有几行、是哪几种"]
    E{"启动报错了吗"}
    R1["<b>读 ValueError 里的理由</b><br/>• 每个候选一条，按表的顺序"]
    L2["<b>逐层读 quant_method.kernel</b><br/>• 找出没用上首选 kernel 的层"]
    R2["<b>代进首选候选的 can_implement</b><br/>• 那一层的 MPLinearLayerConfig<br/>• 形状、act-order、TP 切分、激活类型"]
    F["<b>修</b><br/>• 改 TP，或换 checkpoint<br/>• 核对 VLLM_DISABLED_KERNELS、--linear-backend"]
    S --> L1
    L1 --> E
    E -- "是" --> R1
    E -- "否" --> L2
    L2 --> R2
    R1 --> F
    R2 --> F
```

**说明**：

- 成功时低比特线性层不记拒绝理由，所以「为什么没选 Machete」只能自己把配置代进 `can_implement` 推一遍，像第 3 节那张逐项检查表那样；
- profiler 用来确认最后一步：日志和字段说的是选择层选了谁，profiler 里的 `_C::machete_mm` 才说明这一步真的调到了它。

## 三、四套选择机制的比较

> **同一个 vLLM 进程里为什么并存四套选择机制？它们在粒度、依据、决定的时间上有什么不同？[^q2]**

### 1. `CustomOp`：按平台选整层的 forward

`CustomOp` 是 vLLM 最早的选择机制。一个层类继承它、用 `@CustomOp.register("名字")` 登记，就可以按平台提供不同的 forward 方法；v0.28.0 里有四十多个这样的层类，激活函数、归一化、RoPE、MoE 的量化方法都在其中。选择发生在层的构造函数里：

```python title="vllm/model_executor/custom_op.py：CustomOp.dispatch_forward（v0.28.0，节选）"
def dispatch_forward(self, compile_native: bool):
    compilation_config = get_cached_compilation_config()
    # !ref enabled
    enabled = self._enforce_enable or self.enabled()
    ...
    if not enabled:
        return self.maybe_compile(self.forward_native, enable=compile_native)

    # !ref platform +11
    if current_platform.is_rocm():
        return self.forward_hip
    elif current_platform.is_cpu():
        return self.forward_cpu
    elif current_platform.is_tpu():
        return self.forward_tpu
    elif current_platform.is_xpu():
        return self.forward_xpu
    elif current_platform.is_out_of_tree():
        return self.forward_oot
    else:
        return self.forward_cuda
```

节选省略了把启用、禁用的类名记进 `enabled_custom_ops` / `disabled_custom_ops` 两个计数器的几行。

**说明**：

- 先看[这个类是否启用](#enabled)：由 `compilation_config.custom_ops` 决定，`all` 或 `none` 给默认值，`+rms_norm` / `-rms_norm` 逐类覆盖。开 Inductor 编译时默认是 `none`，全部走 `forward_native`；
- 启用了才[按平台挑方法](#platform)。这里没有候选表：一个平台对应一个方法，方法不存在就按基类的默认转发（`forward_hip` 转给 `forward_cuda`，`forward_xpu`、`forward_cpu`、`forward_tpu`、`forward_oot` 转给 `forward_native`）；
- 方法里面还可以再分支。[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)里的 `RMSNorm.forward_cuda` 先判断批不变模式，再调用 IR 算子，一次调用叠了两层选择。

`enabled()` 的规则是：`custom_ops` 里必须正好有一个基准值 `all` 或 `none`，部署者没写时由 `VllmConfig` 补上（开 Inductor 编译补 `none`，否则补 `all`）；然后 `+rms_norm` 打开、`-rms_norm` 关闭这一个类，两者同时出现抛 `ValueError`。Llama-3-8B 的 `input_layernorm` 在 H100 上：

| 部署设置 | 补全后的 `custom_ops` | `RMSNorm.enabled()` | `CustomOp` 选中的方法 | IR 优先级表 | 最终运行的 `rms_norm` |
|---|---|---|---|---|---|
| 默认（开编译，Inductor） | `["none"]` | 假 | `forward_native` | `native` | 参考实现的原语，由 Inductor 融合 |
| `--enforce-eager` | `["all"]` | 真 | `forward_cuda` | `vllm_c, native` | `vllm_c` 的 CUDA kernel |
| 默认 + `--compilation-config '{"custom_ops": ["+rms_norm"]}'` | `["+rms_norm", "none"]` | 真 | `forward_cuda` | `native` | 参考实现的原语，由 Inductor 融合 |
| `--enforce-eager` + `custom_ops` 写 `["-rms_norm"]` | `["-rms_norm", "all"]` | 假 | `forward_native` | `vllm_c, native` | `vllm_c` 的 CUDA kernel |

Table: 四种部署设置下 input_layernorm 的两层选择（H100，vLLM v0.28.0）

**说明**：

- `--enforce-eager` 在 `VllmConfig` 里被改成编译模式 `NONE`、关掉 CUDA Graph，于是基准值变成 `all`，IR 的平台默认表也从 `native` 变成 `vllm_c, native`；
- v0.28.0 的 `RMSNorm.forward_cuda` 只多一个批不变分支，不在批不变模式时直接调用 `forward_native`，而 `forward_native` 调用的是 IR 算子 `ir.ops.rms_norm`。所以第三、四行改了 `CustomOp` 的选择，**最终运行的实现一点没变**，决定它的是 IR 优先级表；
- 排查 RMSNorm 跑的是谁，看 DEBUG 日志里的「Priority for vllm.ir.rms_norm set to …」比看 `custom_ops` 有用。

### 2. 低比特线性层：按平台的有序表

第二章已经走过一遍。它和 `CustomOp` 的区别是**有候选表**：同一个平台上有多个实现，每个实现自己声明能做什么，选第一个能做的。

### 3. IR 优先级表：按算子配置的顺序

机制在[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)里讲过：`IrOp` 上登记了几个 provider，worker 启动时按平台默认表和部署者的 `--ir-op-priority` 装表，装表时过滤掉 `supported` 为假的、保证表尾有一个什么参数都接的实现；调用时（不开编译）或编译期（开编译，在 `VllmIRLoweringPass` 里）沿表找第一个 `supports_args` 为真的。和低比特线性层比，它多了三样东西：**部署者能写完整的顺序**，**表尾必有参考实现**，**选择可以每次调用都做**。

### 4. attention 后端：全部求值再取优先级最高的

attention 后端的选择在 `vllm/platforms/cuda.py`。`_get_backend_priorities` 按算力和是否 [MLA](# "tip: Multi-head Latent Attention，多头潜在注意力：DeepSeek-V2 起用的 attention 变体，KV 压缩成一个低维潜向量再缓存。") 给出一张优先级表，非 MLA 的模型在 Hopper 上是 `FLASH_ATTN`、`FLASHINFER`、`TRITON_ATTN`、`FLEX_ATTENTION`、`TURBOQUANT`。选择函数是这样写的：

```python title="vllm/platforms/cuda.py：CudaPlatform.get_attn_backend_cls（v0.28.0，节选）"
# !ref explicit +11
if selected_backend is not None:
    try:
        backend_class = _get_attn_backend_class(selected_backend)
        invalid_reasons = backend_class.validate_configuration(
            device_capability=device_capability,
            **attn_selector_config._asdict(),
        )
    except ImportError:
        invalid_reasons = ["ImportError"]
    if invalid_reasons:
        raise ValueError(...)
    ...

# !ref all +5
valid_backends_priorities, all_invalid_reasons = cls.get_valid_backends(
    device_capability=device_capability,
    attn_selector_config=attn_selector_config,
    num_heads=num_heads,
)
# !ref none +2
if len(valid_backends_priorities) == 0:
    raise ValueError(...)

# !ref min +4
selected_candidate = min(
    valid_backends_priorities,
    key=lambda candidate: candidate.priority,
)
```

节选省略了两处 `ValueError` 的消息文本、选中后打日志的代码和 `--block-size` 的检查。

**说明**：

- 部署者[用 `--attention-backend` 指定了后端](#explicit)，就只检查这一个；不满足条件直接抛 `ValueError`，不回退到自动选择；
- 没指定时，`get_valid_backends` [把表里每个后端都检查一遍](#all)：调用后端类的 `validate_configuration`，它由十几个 `supports_*` 类方法组成（head size、数据类型、KV cache 数据类型、block size、算力、滑动窗口、批不变……），返回一个理由列表，空列表表示可用；
- 一个都不可用时[抛错](#none)，消息里是每个后端的全部理由；否则[取优先级数最小的](#min)。

这是**全部求值**的选法，和第二章的首个命中不同：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：两种选法：choose_mp_linear_kernel 的首个命中与 get_attn_backend_cls 的全部求值
flowchart LR
    subgraph FIRST["首个命中：choose_mp_linear_kernel"]
        direction TB
        F1["<b>取表中下一个候选</b>"]
        F2{"三道检查都通过吗"}
        F3["<b>返回这个候选</b><br/>• 已记下的理由丢弃"]
        F4["<b>记一条理由</b>"]
        F5["<b>表跑完</b><br/>• 拼接全部理由，抛 ValueError"]
        F1 --> F2
        F2 -- "是" --> F3
        F2 -- "否" --> F4
        F4 -- "还有候选" --> F1
        F4 -- "没有了" --> F5
    end
    subgraph ALL["全部求值：get_attn_backend_cls"]
        direction TB
        A1["<b>逐个调用 validate_configuration</b><br/>• 可用的进 valid_backends_priorities<br/>• 不可用的理由进 invalid_reasons"]
        A2{"有可用的后端吗"}
        A3["<b>取 priority 最小的</b><br/>• info 日志列出全部可用后端<br/>• debug 日志列出全部不可用理由"]
        A4["<b>抛 ValueError</b><br/>• 消息里是每个后端的理由"]
        A1 --> A2
        A2 -- "有" --> A3
        A2 -- "没有" --> A4
    end
    FIRST ~~~ ALL
```

**说明**：

- 首个命中省时间，但成功时丢掉了前面的拒绝理由，部署者看不到「为什么没选更快的那个」；
- 全部求值多花几次检查，换来成功时也能解释：Llama-3-8B 在 H100 上选中 `FLASH_ATTN` 时，info 日志同时列出其余可用的后端，debug 日志写着 `TURBOQUANT` 因 KV cache 数据类型不是 `turboquant_*` 被拒（按各后端的检查条件推断，未逐个实跑核对）；
- 全部求值还支持一类首个命中做不到的诊断：部署者指定了 `--block-size` 而没指定后端时，选完之后检查有没有优先级更高的后端**只**因为 block size 被拒，有就告警「--block-size precluded higher-priority backend(s)」。

### 5. 何时决定、结果存在哪里

四套机制在一次启动里的决定时间不同，决定之后，有的东西随之被固化：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一次 vLLM 启动中四套选择机制各在何时决定，以及随后被固化的东西
flowchart TB
    S1["<b>worker 启动</b><br/>• IR 优先级表装表（IrOp.set_default）"]
    S2["<b>构造模型</b><br/>• CustomOp.dispatch_forward 选定 _forward_method<br/>• create_weights 里 choose_mp_linear_kernel 选定 kernel<br/>• Attention 构造时选定 attn_backend"]
    S3["<b>加载权重</b><br/>• process_weights_after_loading 按选中的 kernel 重排权重"]
    S4["<b>编译（首次 dummy run）</b><br/>• VllmIRLoweringPass 用 Fake 张量逐节点选 provider<br/>• 选中的实现被替换进图、写进编译缓存"]
    S5["<b>分配 KV cache、捕获 CUDA Graph</b><br/>• KV cache 形状由 attn_backend 决定<br/>• kernel 与参数被录进图里"]
    S6["<b>每一步</b><br/>• 不开编译时 IrOp.dispatch 每次调用都选<br/>• MoE 的 TritonOrDeepGemmExperts 按形状选"]
    S1 --> S2
    S2 -- "选择结果改写数据布局" --> S3
    S3 --> S4
    S4 --> S5
    S5 -- "之后只剩逐次调用的选择" --> S6
```

**说明**：

- **改写了数据布局的选择只能在启动时做一次**：低比特线性层的选择决定权重怎样重排，attention 后端的选择决定 KV cache 的形状。它们都在构造模型时决定；
- 无状态的选择可以晚做、可以每次做：IR 算子的输入输出都是普通张量，开编译时推迟到编译期，不开编译时每次调用都选；
- 每往下走一站，前面的选择被固化得更深：重排过的权重、编译缓存、CUDA Graph 里录下的 kernel。改了选择，要么重新加载，要么让缓存失效、重新捕获。

选择结果本身是一些对象的属性，散在不同深度：

![Llama 解码层里四套选择机制的结果存放位置（vLLM v0.28.0，H100，默认开编译）](/img/in-post/multiple-implementations-selection-and-fallback-results.svg)

**说明**：

- 绿色是选择结果：`RMSNorm._forward_method`、`IrOp._priority_impls`、`QKVParallelLinear.quant_method.kernel`、`Attention.attn_backend` 与 `impl`。前三个是每个层对象各有一份，`IrOp` 是整个进程一份；
- 橙色是被选择结果改写的数据：重排过的 `qweight`，按后端的 `get_kv_cache_shape` 分配的 KV cache；
- 要回答「这一层到底跑的哪个 kernel」，得到四个地方去查，而且只有 attention 后端的选择在默认日志级别下有完整记录。

### 6. 七个维度的对比

| 维度 | `CustomOp` | 低比特线性层 | IR 优先级表 | attention 后端 |
|---|---|---|---|---|
| 粒度 | 一个层类的 forward 方法 | 一个量化线性层的 GEMM kernel 类 | 一个算子的 provider | 一整套 attention 后端（kernel、元数据构造、KV 布局） |
| 依据 | 平台类型<br/>`custom_ops` 开关 | `MPLinearLayerConfig`<br/>compute capability<br/>装了哪些包 | `supported`（平台）<br/>`supports_args`（形状、数据类型、步长） | `AttentionSelectorConfig`（head size、数据类型、KV 数据类型、block size 等）<br/>compute capability |
| 何时决定 | 层构造时，一次 | 层构造时，一次；加载后重排权重 | 装表在 worker 启动；选择在编译期或每次调用 | 层构造时，一次；按配置缓存 |
| 可配置性 | `custom_ops`：整体 all / none，逐类 + / - | `VLLM_DISABLED_KERNELS`、`--linear-backend`：只能删候选 | `--ir-op-priority`：按算子写完整顺序 | `--attention-backend`、`backend_per_kind`：只能指定一个 |
| 可观测性 | debug 日志列出启用、禁用的类 | info 日志：每种选中的 kernel 一次；成功时拒绝理由丢弃 | debug 日志：装表结果、被跳过的 provider、lowering 统计 | info 日志列出可用后端与选中的；debug 日志列出每个被拒后端的理由 |
| 是否进编译缓存键 | `custom_ops` 在 `CompilationConfig` 的哈希里 | 选择的输入进：`linear_backend` 在 `KernelConfig` 的哈希里，`VLLM_DISABLED_KERNELS` 在环境变量因素里；选择结果不单独记录 | 优先级表和每个 provider 源文件的哈希，显式加入 | `attention_config` 在 `VllmConfig` 的哈希里；自动选择的结果不单独记录 |
| 失败行为 | 不失败：没有对应方法时按基类转发，基类的 `forward_cuda` 抛 `NotImplementedError` | 全部被拒时抛 `ValueError`，附全部理由 | 不失败：表尾必有 `native`；参数不支持时逐次静默回退 | 指定的后端不可用、或自动选择全部不可用，都抛 `ValueError`，附理由 |

Table: vLLM v0.28.0 四套选择机制的七个维度

**说明**：

- **四套机制不是同一件事的四种写法，它们选的东西耦合程度不同**：attention 后端牵动 KV cache 布局和元数据构造，低比特 kernel 牵动权重布局，这两套只能在构造时选一次；IR 算子无状态，可以推迟到编译期、可以逐次选；`CustomOp` 是更早、更粗的机制，层级的选择正在变薄，[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)里的 `RMSNorm.forward_cuda` 只剩一个批不变分支；
- 编译缓存键这一行要分开看「选择的输入」和「选择的结果」：只要输入（配置、环境变量、平台）都进了键，结果是输入的函数，缓存就不会错。IR 优先级表额外把 provider 源文件的哈希加进去，是因为 provider 的函数对 Dynamo 不可见，改了它的源码，输入没变，结果却变了；
- MoE 层还有第五套：`fused_moe/oracle/` 下按量化格式各有一个「oracle」选 MoE 后端。`oracle/base.py` 的文档字符串写着，各 oracle 目前是「遵循非正式约定的模块级函数」，这个文件只是把它们收拢到一个抽象基类的第一步。

## 四、一个好的选择层要满足的四个条件

> **一个好的选择层要满足哪些条件？vLLM 的四套机制各满足了几条？[^q3]**

### 1. 有序候选：平台给默认，部署者可覆盖

候选要排成一张有序的表，顺序表达「同样能做时谁更快」。顺序由两方决定：平台维护者最清楚自己的硬件上谁快，给默认值；部署者最清楚自己的负载，要能覆盖。

IR 优先级表是做得最完整的：平台对象的 `get_default_ir_op_priority` 给默认表，部署者用 `--ir-op-priority rms_norm=oink,vllm_c` 写自己的顺序，两者合并时部署者的在前。低比特线性层有表，但顺序写死在源码里，部署者只能删；插件追加的 kernel 只能排在表尾。attention 后端的顺序按算力分支写在 `_get_backend_priorities` 里，部署者只能指定一个，不能给一个顺序。`CustomOp` 没有表。

### 2. 实现自己声明能力

「这个实现能不能做这一组参数」应该由实现自己回答，写在实现旁边，而不是写在调用者的 `if` 里。这样新加一个实现只改一处，选择循环不用动。

四套机制里有三套做到了：低比特 kernel 的 `get_min_capability` 和 `can_implement`，IR provider 的 `supported` 和 `supports_args`，attention 后端的 `validate_configuration` 与一组 `supports_*`。三者的差别在**平台检查和参数检查分不分开**：

| 机制 | 平台检查（进程内不变） | 参数检查（随层或调用变化） | 分开的好处 |
|---|---|---|---|
| IR provider | `supported`：注册时算成布尔值 | `supports_args(...)`：每次选择时求值 | 装表时就能过滤，热路径上只剩参数检查 |
| attention 后端 | `supports_compute_capability` 等 | `supports_head_size`、`supports_dtype` 等 | 每一项检查各有一条理由文本 |
| 低比特 kernel | `get_min_capability`（只有下限） | `can_implement(config)`，里面还混着 `is_device_capability(90)` 一类平台检查 | 分得不彻底：「只在 Hopper 上」这个上限只能写进 `can_implement` |

Table: 三套机制里平台检查与参数检查的分法

`CustomOp` 的「能力声明」只有一条：类里有没有覆盖 `forward_cuda` 这个方法。

### 3. 表尾有一个必定成功的实现

表跑完还没选到，就只剩报错。要让选择不会落空，表尾要放一个什么参数都接的实现，通常就是参考实现。

IR 优先级表在装表时保证这一点：遇到第一个 `supports_args` 为空的 provider 就截断，一直没遇到就补上 `native`。低比特线性层的 CUDA 表没有这样一个实现。同一个文件里，NVFP4 家族的表在接近表尾的位置放了一个软件模拟：

```python title="vllm/model_executor/kernels/linear/nvfp4/emulation.py：EmulationNvFp4LinearKernel（v0.28.0，节选）"
class EmulationNvFp4LinearKernel(NvFp4LinearKernel):
    """Software emulation fallback for NVFP4 (dequant → BF16 matmul)."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        # Always available as a last-resort fallback.
        return True, None

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None
```

NVFP4 的选择函数在选到它、而前面已经有被拒的候选时，打一条 warning，把前面全部的拒绝理由列出来，提醒「falling back to the slow and unoptimized emulation backend」。

这张表还有一个细节：CUDA 上 `EmulationNvFp4LinearKernel` 后面还排着一个 `HummingNvFp4LinearKernel`。模拟实现永远能做，自动选择时走不到它后面，排在后面的那个只有用 `--linear-backend humming` 过滤掉其他候选时才会被选中。MXFP8 的 CUDA 表也是这样排的。**兜底必须在表尾，排在兜底之后的候选在自动选择里永远轮不到**（除非用 `VLLM_DISABLED_KERNELS` 把兜底禁掉）。

![NVFP4 在 CUDA 上的候选表：模拟实现之后的候选在自动选择里走不到（vLLM v0.28.0）](/img/in-post/multiple-implementations-selection-and-fallback-nvfp4-tail.svg)

**说明**：

- `init_nvfp4_linear_kernel` 的循环和第二章的 `choose_mp_linear_kernel` 同构：先查 `VLLM_DISABLED_KERNELS`，再查 `is_supported()`、`can_implement(config)`，第一个通过的返回；
- 走到下标 9 时，如果 `failure_reasons` 不为空，说明前面至少有一个候选被拒，就打那条 warning，把理由用「 - 」逐行列出。部署者在 H100 上加载一个 NVFP4 checkpoint，看到这条 warning 就该去读里面每一行，而不是只看最后的「Using EmulationNvFp4LinearKernel for NVFP4 GEMM」；
- 下标 10 只能靠 `--linear-backend humming`（过滤后只剩它）或 `VLLM_DISABLED_KERNELS=EmulationNvFp4LinearKernel`（注意不要带空格）才能用上。

### 4. 选择结果可解释、可观测

部署者至少要能回答三个问题：每一层选了谁，没选更靠前的那个是因为什么，选择失败时每个候选差在哪。

| 机制 | 选了谁 | 为什么没选更靠前的 | 失败时 |
|---|---|---|---|
| `CustomOp` | debug 日志列出启用、禁用的类 | 不适用 | 不失败 |
| 低比特线性层 | info 日志，每种 kernel 一条，不带层名 | 成功时理由被丢弃 | 全部理由拼在 `ValueError` 里 |
| IR 优先级表 | debug 日志：装表结果；lowering pass 统计每个算子选中各 provider 的次数 | debug 日志：每次跳过一个 provider 记一条 | 不失败 |
| attention 后端 | info 日志列出可用后端与选中的 | debug 日志列出每个被拒后端的理由 | 每个后端的理由都在 `ValueError` 里 |

Table: 四套机制的可观测性

IR 的 lowering pass 在 `selected_impls` 里记下了每个图节点选中的 provider，旁边一行 `TODO write self.selected_impls to depyf/tlparse dir`：把这份记录写进编译调试目录的事还没做。

### 5. 四套机制对照四个条件

| 条件 | `CustomOp` | 低比特线性层 | IR 优先级表 | attention 后端 |
|---|---|---|---|---|
| 有序候选，平台默认、部署者可覆盖 | 没有候选表 | 有表；只能删，插件只能追加到表尾 | 满足 | 有表；只能指定一个 |
| 实现自声明能力 | 只有「有没有这个方法」 | 满足，平台与参数检查混在一起 | 满足，两类检查分开 | 满足，每项检查一条理由 |
| 必定成功的兜底 | 关闭时用 `forward_native`；没有按参数的回退 | 没有（NVFP4 有模拟实现） | 满足：表尾必有 `native` | 没有 |
| 可解释、可观测 | debug 级 | 只记选中的；失败时完整 | debug 级；逐节点记录未落盘 | 最完整 |

Table: 四套选择机制对照四个条件

**说明**：

- 四个条件没有一套机制全部满足。IR 优先级表满足前三条，因为它是最新写的、而且专门为「同一算子多个 provider」设计；attention 后端在可观测性上最好；
- 低比特线性层缺的是兜底和成功时的可解释性。前者是有意的（第五章讲为什么这里报错比静默回退好），后者是成本很低就能补上的：把 `failure_reasons` 在 debug 级别打出来即可。

## 五、回退设计：静默回退还是报错

> **首选的实现用不了时，应该静默回退还是报错？用参考实现兜底要付出什么？[^q4]**

### 1. 三个时间点的失败

「用不了」发生在不同的时间点，合适的处理方式也不同：

| 时间点 | 例子 | vLLM 的处理 |
|---|---|---|
| 注册 / 导入时 | provider 的签名与参考实现不一致；Megatron-LM 导入 TE 的 `FusedAdam` 失败 | 前者抛 `ValueError`；后者换导入 Apex，再失败就退到 PyTorch 的 `AdamW` |
| 启动时（构造模型、加载权重） | `choose_mp_linear_kernel`；`get_attn_backend_cls`；NVFP4 选到模拟实现 | 前两者全部不可用时抛 `ValueError`；第三个告警并列出理由 |
| 每次调用 | `IrOp.dispatch` 遇到不支持的参数；MoE 的 `TritonOrDeepGemmExperts` 遇到不对齐的形状 | 静默换下一个实现，只记 debug 日志 |

Table: 选择失败的三个时间点

注册时的失败[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)讲过：签名不一致是契约错了，越早暴露越好。下面两节讲后两个时间点。

### 2. 静默回退的例子

**1、每次调用按参数回退。**

`IrOp.dispatch` 沿表找第一个 `supports_args` 为真的 provider，`vllm_c` 不支持 `variance_size` 时，这一次调用落到 `native`，只记一条 debug 日志。MoE 层里有一个同样思路、按形状回退的例子：

```python title="vllm/model_executor/layers/fused_moe/experts/triton_deep_gemm_moe.py：TritonOrDeepGemmExperts（v0.28.0，节选）"
def _select_experts_impl(
    self,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> mk.FusedMoEExpertsModular:
    if is_deep_gemm_e8m0_used() or _valid_deep_gemm(hidden_states, w1, w2):
        return self.experts
    else:
        return self.fallback_experts
```

`_valid_deep_gemm` 检查 [DeepGEMM](# "tip: DeepSeek 开源的 FP8 GEMM 库，针对 Hopper 写成，接口是标准的矩阵乘加 scale。") 有没有装、M 是否不小于对齐要求、N 和 K 是否对齐、N 是否大于 512，任何一项不满足就退回 Triton 实现，同时用 `debug_once` 记一句「This is not an error and we will fall back to triton」。M 是这一步进入 MoE 层的 token 数，随 batch 变化，小 batch 的 decode 步可能达不到对齐要求。这种回退随形状发生，是正常工况。

对齐值 `align` 由 DeepGEMM 库自己的 `get_mk_alignment_for_contiguous_layout` 给出，vLLM 只转述。回退时留下的痕迹只有 debug 级别的日志，而且每种消息每个进程只打一次（`debug_once`）：

| 被拒的条件 | DEBUG 日志里的那一句 |
|---|---|
| 没装 DeepGEMM | `DeepGemm disabled: deep_gemm not available.` |
| M 小于 `align`，或 N、K 不是 `align` 的倍数 | `DeepGemm disabled due to unaligned problem size. M: …, N: …, K: … This is not an error and we will fall back to triton.` |
| N 不大于 512 | `DeepGemm disabled for N <= 512. … This means we will fallback to triton for this specific shape for further speed up.` |
| 权重不是 `float8_e4m3fn` | `DeepGemm disabled: invalid weight dtype(s). …` |

Table: TritonOrDeepGemmExperts 退回 Triton 时的日志（vLLM v0.28.0，deep_gemm_moe.py）

**说明**：

- 默认的 INFO 级别下这四句都看不到。怀疑 MoE 层没用上 DeepGEMM，要设 `VLLM_LOGGING_LEVEL=DEBUG` 重启，再在日志里搜 `DeepGemm disabled`；
- 因为是 `debug_once`，看到一次「unaligned」只说明**至少有一步**回退了，不说明每一步都回退。要知道比例，得用 profiler 数两种 kernel 各出现多少次。

**2、启动时按环境降级。**

Megatron-LM core_v0.18.0 的优化器在导入时决定用谁：

```python title="megatron/core/optimizer/__init__.py：融合优化器的导入（core_v0.18.0，节选）"
try:
    from transformer_engine.pytorch.optimizers import FusedAdam as Adam
    USING_PYTORCH_OPTIMIZER = False
except ImportError:
    try:
        from apex.optimizers import FusedAdam as Adam
        USING_PYTORCH_OPTIMIZER = False
    except ImportError:
        warnings.warn(
            f'Transformer Engine and Apex are not installed. '
            f'Falling back to Torch optimizers.'
        )
        from torch.optim import AdamW as Adam
        USING_PYTORCH_OPTIMIZER = True
```

节选省略了同时导入的 `FusedSGD` / `SGD`，告警的字符串在源码里是一行，这里为排版拆成两段相连的字面量。没装 [TE](# "tip: Transformer Engine，NVIDIA 的 Transformer 训练加速库，提供 FP8 训练与融合算子。") 时静默换成 [Apex](# "tip: NVIDIA 早年的 PyTorch 扩展库，提供融合优化器、混合精度等组件。") 的实现，两个都没装才告警。三个实现数学上等价，差在速度，这里静默是合理的。这一组实现在训练侧的位置见[《训练侧算子》](/training-side-operators.html)。

**3、违背部署者意图的回退。**

第二章第 5 节的 `--linear-backend deep_gemm`：部署者明确要了一个后端，mixed precision 家族里却没有它的 kernel，vLLM 告警一次，退回自动选择。源码给了理由（一个模型里有多种量化格式的层，指定的后端通常只覆盖一种），但效果是部署者以为在用 DeepGEMM，其实某些层没有。

### 3. 报错的例子

低比特线性层全部被拒时抛 `ValueError`。attention 后端在部署者指定了一个后端、而它不满足条件时，也直接抛错，不退回自动选择。NVFP4 在批不变模式强制使用 CUTLASS 实现、或纯权重量化强制使用 Marlin 时，被强制的 kernel 在当前平台上不支持，就抛「Forced NVFP4 kernel … is not supported」。

这几处的共同点：**失败发生在启动时，涉及的是整层、整个进程的配置，回退的代价大或者违背了部署者的明确要求。**

### 4. 参考实现兜底的代价

参考实现能做任何参数组合，代价落在三处：

**1、性能。**

NVFP4 的模拟实现每次调用都把整个权重反量化成 bf16，再做一次普通的 bf16 矩阵乘。假设给 W4A16 也加一个同样写法的兜底，用 H100 的 3.35 TB/s 估算 `qkv_proj` 在 decode 时（M 很小，带宽受限）的访存下限：

| 做法 | 读写的字节 | 字节数 | 带宽下限 |
|---|---|---:|---:|
| 原生 W4A16 kernel | 读 4 bit 权重 + 每 128 个输入通道一组 bf16 scale | 12.58 MB + 0.39 MB = 12.98 MB | 3.9 µs |
| 反量化再乘 | 上一行 + 写 bf16 权重 50.33 MB + 矩阵乘再读 50.33 MB | 113.64 MB | 33.9 µs |

Table: qkv_proj（4096 × 6144）一次 decode 调用的访存估算（H100，3.35 TB/s，只算权重）

![qkv_proj 一次 decode 调用的权重访存：原生 W4A16 kernel 与反量化再乘（H100，3.35 TB/s，条长按字节数成比例）](/img/in-post/multiple-implementations-selection-and-fallback-dequant-bytes.svg)

**说明**：

- 多出来的字节全在中间那份 bf16 权重上：反量化 kernel 把它**写回显存**，GEMM kernel 再**读一遍**。两个 kernel 之间只能经显存传数据，这一来一回各是 $$4096 \times 6144 \times 2 = 50{,}331{,}648$$ 字节，是 4 bit 权重的 4 倍；
- 原生 kernel 在寄存器里边读边反量化，bf16 权重从不落到显存，所以只有第一段。合计 $$113.64 \div 12.98 \approx 8.8$$ 倍，这就是本文小结里的「约 8.8 倍」；
- 中间那份 bf16 权重每次调用都要一块 50.33 MB 的临时显存。把它缓存下来可以省掉前两段，但那就是第 2 点「显存，或者速度」里加载时反量化的做法，权重显存变成 4 倍。

整个 Llama-3-8B 的线性层约 69.8 亿个参数，每个 decode 步的权重访存下限从约 1.07 ms 变成约 9.4 ms。这是只按字节算的下限，没算反量化本身的几次额外 kernel 启动。这里只算线性层、计入 group scale；[《推理侧算子》](/inference-side-operators.html)按全部投影 15.0 GB（含 `lm_head`）的四分之一、不计 scale 算出约 1.12 ms，两者口径不同，量级一致。

**2、显存，或者速度，二选一。**

MXFP8 的模拟实现把这个取舍做成了一个环境变量 `VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD`，默认打开：加载时一次性反量化成 bf16，之后按 bf16 checkpoint 跑，权重显存翻倍；关掉则保留 1 字节的 MXFP8 权重，每一步都反量化，源码注释说「much slower」。

**3、掩盖问题。**

兜底越可靠，首选实现失效就越不容易被发现。DeepGEMM 没装时，`TritonOrDeepGemmExperts` 只记一条 debug 日志就永远走 Triton；部署者看到的只是吞吐比预期低。**兜底要配一条足够响的信号**：NVFP4 选到模拟实现时打 warning 并列出前面每个候选的拒绝理由，是一个好的写法。

### 5. 什么时候该静默、什么时候该报错

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：选择失败时该静默回退、告警回退还是报错
flowchart TB
    Q1{"部署者显式指定了这个实现吗"}
    Q2{"失败发生在每次调用，随形状或参数变化吗"}
    Q3{"表尾有一个必定成功的兜底吗"}
    R1["<b>报错</b><br/>• attention 后端：指定的不可用就抛 ValueError"]
    R2["<b>静默回退，但留下计数或 debug 日志</b><br/>• IrOp.dispatch、TritonOrDeepGemmExperts"]
    R3["<b>回退到兜底，打 warning 并列出理由</b><br/>• NVFP4 选到模拟实现"]
    R4["<b>报错，附全部候选的理由</b><br/>• choose_mp_linear_kernel 抛 ValueError"]
    Q1 -- "是" --> R1
    Q1 -- "否" --> Q2
    Q2 -- "是：属于正常工况" --> R2
    Q2 -- "否：启动时一次性决定" --> Q3
    Q3 -- "有" --> R3
    Q3 -- "没有" --> R4
```

**说明**：

- **回退越细、越频繁、越属于正常工况，越应该静默；越粗、越是一次性决定、越违背部署者的意图，越应该报错或大声告警**；
- 每次调用的回退不能告警：decode 每一步都在发生，告警会淹没日志。它需要的是能事后统计（计数器、debug 日志），而不是打断；
- 启动时没有兜底就报错，这对低比特线性层是对的：按上一节的估算，一个反量化兜底会让 decode 慢一个数量级，在启动时失败、告诉部署者改 TP 或换 checkpoint，比带着十倍的延迟上线好；
- 「部署者显式指定」这一格，`--linear-backend` 只做到一半：后端有 kernel 但做不了时报错，后端在这个家族里没有 kernel 时回退。

拿两个要自己做决定的情形套一遍这棵树。

**例一：给低比特线性层加一个反量化兜底，要不要静默？**

假设你写了一个插件，用 `register_linear_kernel` 往 CUDA 表尾追加一个「反量化成 bf16 再矩阵乘」的 W4A16 kernel，`can_implement` 恒为真，好让情形二那样的模型也能起来。

1. 部署者显式指定了它吗？没有，它是追加到表尾、自动选中的 → 往下；
2. 失败随每次调用的形状变化吗？不，选择在构造层时一次性决定 → 往下；
3. 表尾有必定成功的兜底吗？加了它就有 → 回退到兜底，并且**必须打 warning、列出前面八个候选的理由**。

再按第 4 节的代价核对：情形二的 `down_proj` 在 TP=4 时每张卡的权重是 $$2752 \times 4096$$。原生 kernel 只读 4 bit 权重约 $$2752 \times 4096 \times 0.5 \approx 5.6$$ MB（不计 scale）；兜底还要写一遍 bf16 权重、矩阵乘再读一遍，多出 $$2752 \times 4096 \times 2 \times 2 \approx 45.1$$ MB，这一层的访存下限约为原来的 9 倍。只有这一种层走兜底时，影响限于这一层；某个配置让所有层都落到兜底时，整个 decode 慢一个数量级。所以 warning 要写清是哪一层、为什么，部署者看到后自己决定是接受，还是改 TP、换 checkpoint。

**例二：MoE 层在 decode 时退回 Triton，要不要告警？**

DeepSeek 类的 FP8 MoE 模型，batch 小时 M 达不到 DeepGEMM 的对齐要求。

1. 部署者显式指定了 DeepGEMM 吗？没有，`TritonOrDeepGemmExperts` 自己按形状选 → 往下；
2. 失败随每次调用的形状变化吗？是，M 是这一步的 token 数 → 静默回退，留 debug 日志或计数。

如果在这里打 warning，decode 每一步都可能打一次，日志就被淹了。v0.28.0 的做法是 `debug_once`：不打断、能查到，但查不到比例。

**说明**：

- 例一和例二都是「回退」，处理方式相反，差别在第二个问题：**选择是一次性的还是随形状变化的**；
- 例一的 warning 也可以换成报错：v0.28.0 的 CUDA 表选择了报错，理由就是这里算出的数量级。

## 六、算子粒度的折中

选择层管的是同一粒度上的几个候选。粒度本身在选择之前就定了：一个计算是写成几个小算子，还是一个大算子，决定了有多少个候选表、每张表里要放什么。

### 1. 三种粒度

| 粒度 | vLLM v0.28.0 的例子 | 一个新实现要做什么 | 编译器看得见里面吗 |
|---|---|---|---|
| 原语 | `rms_norm`、`rotary_embedding`、一次 GEMM | 实现一个数学定义清楚的小函数 | 参考实现是原语时看得见，可以跨算子融合 |
| 复合算子 | `fused_add_rms_norm`、`fused_qk_norm_rope` | 实现几个原语的固定组合 | 通常看不见；由编译 pass 在图上匹配后替换进去 |
| 整层算子 | MoE 层：经 `torch.ops.vllm.moe_forward` 调用，内部做路由、按专家重排、grouped GEMM、激活、合并 | 实现一整层的语义，包括它的所有变体参数 | 看不见：`moe_forward` 是一个不透明的自定义算子 |

Table: vLLM 里算子的三种粒度

### 2. QK-Norm：模型写原语，融合交给 pass

Qwen3 在 QKV 投影和 RoPE 之间对 Q、K 逐头做一次 RMSNorm（QK-Norm）。vLLM 的 `Qwen3Attention.forward` 是这样写的：

```python title="vllm/model_executor/models/qwen3.py：Qwen3Attention.forward（v0.28.0，节选）"
qkv, _ = self.qkv_proj(hidden_states)
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
# Add qk-norm
q_by_head = q.view(*q.shape[:-1], q.shape[-1] // self.head_dim, self.head_dim)
q_by_head = self.q_norm(q_by_head)
q = q_by_head.view(q.shape)
k_by_head = k.view(*k.shape[:-1], k.shape[-1] // self.head_dim, self.head_dim)
k_by_head = self.k_norm(k_by_head)
k = k_by_head.view(k.shape)
q, k = self.rotary_emb(positions, q, k)
attn_output = self.attn(q, k, v)
```

`q_norm`、`k_norm` 就是 Llama 用的那个 `RMSNorm`，`self.attn` 就是同一个 `Attention`。**模型多了一步归一化，没有任何算子要为它重写**：RMSNorm 的候选表、attention 后端的候选表都原样复用。

想要融合的性能，交给编译 pass。`QKNormRoPEFusionPass` 在图上匹配「split → 逐头 rms_norm → rotary_embedding」这一串，换成一个复合算子 `_C.fused_qk_norm_rope`：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：QKNormRoPEFusionPass 替换前后的图（Qwen3 一层的 Q、K 路径）
flowchart LR
    subgraph BEFORE["替换前：模型代码写出的原语"]
        direction TB
        B1["<b>split(qkv)</b>"]
        B2["<b>rms_norm(q 逐头)</b>"]
        B3["<b>rms_norm(k 逐头)</b>"]
        B4["<b>rotary_embedding(q, k)</b>"]
        B1 --> B2
        B1 --> B3
        B2 --> B4
        B3 --> B4
    end
    subgraph AFTER["替换后：一个复合算子"]
        direction TB
        A1["<b>_C.fused_qk_norm_rope(qkv, ...)</b><br/>• 原地改写 qkv 里的 q、k"]
        A2["<b>split(qkv)</b>"]
        A1 --> A2
    end
    BEFORE ~~~ AFTER
```

**说明**：

- 这个 pass 默认关闭（`enable_qk_norm_rope_fusion`，各优化级别的默认值都是 `False`），要部署者打开；
- 复合算子只支持 head dim 64、128、256，pass 只为 epsilon 1e-5 和 1e-6 登记了匹配模式。head dim 不支持时 pass 告警「Falling back to unfused QK norm + RoPE path」后不做替换；epsilon 不在这两个值里时，模式匹配不上，**静默地**保持原样；
- 无论哪种情况，回退的目标都是原语组成的原图，结果正确，只是没有融合。**粒度细的写法让回退变得免费**：复合算子做不了，图里本来就是能跑的原语。

### 3. 整层算子：MoE 层

MoE 层走的是另一条路。模型代码调用 `FusedMoEFactory(...)` 构造一个 `MoERunner`，它的 forward 经过 `torch.ops.vllm.moe_forward` 这个不透明的自定义算子，里面由路由器、专家权重、量化方法和 kernel 共同完成一整层的计算：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM v0.28.0 的 MoE 层由哪些部分组成
flowchart TB
    F["<b>FusedMoEFactory(...)</b><br/>• 48 个参数，返回 MoERunner"]
    R["<b>MoERunner</b><br/>• forward 经 torch.ops.vllm.moe_forward 调用<br/>• 对 torch.compile 不透明"]
    RT["<b>Router</b><br/>• top-k、grouped top-k、带偏置的 top-k 等"]
    E["<b>RoutedExperts</b><br/>• 持有 w13_weight、w2_weight 与 scale<br/>• quant_method 决定用哪个 kernel"]
    K["<b>FusedMoEKernel</b><br/>• PrepareAndFinalize：量化、分发、合并<br/>• Experts：grouped GEMM、激活、grouped GEMM"]
    O["<b>oracle</b><br/>• 按量化格式选 MoE 后端"]
    F --> R
    R -- "算路由" --> RT
    R -- "算专家" --> E
    E -- "kernel 由 oracle 选" --> O
    O -- "组装" --> K
```

**说明**：

- **整层算子的接口随模型变体膨胀**：`FusedMoEFactory` 有 48 个参数，`swiglu_limit`、`swiglu_alpha`、`swiglu_beta`、`activation_situ_beta`、`zero_expert_type`、`routed_input_transform` 这些都是为某一类模型加进来的。每个后端都要么支持它们，要么在 `can_implement` 一类的检查里拒绝；
- **编译器看不见里面**：`moe_forward` 前后的逐元素操作不能和里面的激活融合；`CustomOp.maybe_compile` 的注释专门提醒，不透明算子内部即使编译了 `forward_native`，也得不到跨算子融合；
- **组合爆炸靠模块化缓解**：`modular_kernel.py` 开头的注释说，把 MoE kernel 拆成「Router → Quantize-Dispatch → Permute-Experts-Unpermute → Combine」几段，是为了让各种通信方式能和任何一个专家 kernel 组合，「without needing to have combinatoric implementations」。`prepare_finalize/` 下有十个实现文件，`experts/` 下有三十多个文件。整层算子对外是一个，对内又拆回了几个可替换的段；
- **整层算子会牵动模型代码**：ROCm 上 AITER 的共享专家融合要求把共享专家的权重并进路由专家的张量里，于是 DeepSeek-V2、Qwen3-Next、GLM-4 MoE 等十个模型文件在构造层和加载权重时都要问一句 `rocm_aiter_ops.is_fusion_moe_shared_experts_enabled()`（第七章第 1 节）。

### 4. 拆多细

| 影响 | 原语 | 复合算子 | 整层算子 |
|---|---|---|---|
| 融合 | 交给编译器，可以跨算子 | 手写好的固定组合；由 pass 替换进去时不影响模型代码 | 内部手写融合最彻底；和外部的操作融合不了 |
| 复用 | 模型改结构时原样复用 | 只在模式完全匹配时复用 | 模型稍改就要加参数或新写一个变体 |
| 多后端 | 每个后端实现一组小函数 | 可选：没有就回退到原语 | 每个后端要实现整层，或者拆成可组合的段 |
| 测试 | 每个原语和参考实现比 | 和原语组成的子图比 | 要覆盖参数组合；参考路径本身就是一串原语 |
| 回退 | 表尾的参考实现 | 原图就是回退 | 要专门写一条原语组成的路径 |

Table: 算子粒度对融合、复用、多后端、测试与回退的影响

**说明**：

- **以原语和复合算子为主，复合算子由编译 pass 在图上产生，而不是写进模型代码**：模型代码保持原语，换模型、换后端都不用改算子；
- **整层算子只在结构稳定且收益显著的地方做**：MoE 层的路由、按专家重排、两次 grouped GEMM、加权合并在多个模型间结构一致，把它们放进一个算子可以省掉大量中间张量的读写和 kernel 启动，值得做。做了也要给它留一条原语组成的参考路径，内部按段拆开，让通信和计算能各自替换。

## 七、越层写法

> **选择没有写进选择层时，会写到哪里去？各有什么代价？[^q5]**

### 1. 写进模型代码

```python title="vllm/model_executor/models/gpt_oss.py：MLPBlock.forward（v0.28.0，节选）"
if current_platform.is_rocm():
    g = rocm_unquantized_gemm(
        self, x[:, : self.hidden_size], self.router.weight, self.router.bias
    )
else:
    g = self.router(x)
x = self.experts(hidden_states=x, router_logits=g)[:, : self.hidden_size]
```

路由的那次 GEMM 在 ROCm 上换了一个实现，选择写在了模型文件里。`deepseek_v2.py` 里也有一处 `if current_platform.is_rocm() and self.is_inplace_rope:`，旁边的注释写着「This path should works on all platform, will remove extra branches in the future」。

代价：

1. **每加一个平台要改所有模型文件**，而模型文件的作者通常不了解每个平台；
2. **其他平台测不到这条分支**：CUDA 上的 CI 永远走 `else`；
3. **选择牵动加载逻辑时，模型和 kernel 绑死**：第六章第 3 节的 AITER 共享专家融合，要求十个 MoE 模型文件在构造层时决定要不要单独建共享专家、在加载权重时按同一个开关改写权重名，模型和这个 kernel 选项从此必须一起改。

### 2. 写进 kernel 的 launch 函数

```cpp title="csrc/libtorch_stable/quantization/w8a8/cutlass/scaled_mm_entry.cu：cutlass_scaled_mm（v0.28.0，节选）"
int32_t version_num = get_sm_version_num();

#if defined ENABLE_SCALED_MM_SM100 && ENABLE_SCALED_MM_SM100
  if (version_num >= 100 && version_num < 120) {
    cutlass_scaled_mm_sm100(c, a, b, a_scales, b_scales, bias);
    return;
  }
#endif

  // Guard against compilation issues for sm90 kernels
#if defined ENABLE_SCALED_MM_SM90 && ENABLE_SCALED_MM_SM90
  if (version_num >= 90 && version_num < 100) {
    // Hopper
    cutlass_scaled_mm_sm90(c, a, b, a_scales, b_scales, bias);
    return;
  }
#endif

#if defined ENABLE_SCALED_MM_C2X && ENABLE_SCALED_MM_C2X
  if (version_num == 89) {
    // Ada Lovelace
    cutlass_scaled_mm_sm89(c, a, b, a_scales, b_scales, bias);
    return;
  }

  if (version_num >= 80) {
    // Ampere
    cutlass_scaled_mm_sm80(c, a, b, a_scales, b_scales, bias);
    return;
  }
#endif
```

节选省略了 SM120 与 SM75 两个分支和函数末尾的报错。

Python 侧的选择层选的是 `CutlassFP8ScaledMMLinearKernel` 这样的类，它们都调用 `ops.cutlass_scaled_mm`，到了 C++ 里还有一层按 [SM](# "tip: Streaming Multiprocessor 的版本号，这里就是 compute capability：90 是 Hopper，100 是 Blackwell。") 版本和编译宏的二次选择。拿 H100 走一遍：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：H100 上一次 FP8 线性层调用经过的两层选择（vLLM v0.28.0）
flowchart TB
    P["<b>Python 选择层（构造层时，一次）</b><br/>• init_fp8_linear_kernel 沿 _POSSIBLE_FP8_KERNELS 选<br/>• 假设选中 CutlassFP8ScaledMMLinearKernel<br/>• info 日志只写到这个类名"]
    C["<b>C++ 入口 cutlass_scaled_mm（每次调用）</b><br/>• get_sm_version_num() 返回 90<br/>• 不进 SM120（≥ 120）、SM100（100~119）分支"]
    D1{"SM90 宏"}
    D2{"C2X 宏"}
    K80["<b>cutlass_scaled_mm_sm80</b><br/>• 90 ≠ 89，落到 ≥ 80 的 Ampere 分支<br/>• 靠 c2x 的 PTX 在 H100 上即时编译运行<br/>• 结果正确，日志里看不出来"]
    ERR["<b>报错</b><br/>• No compiled cutlass_scaled_mm …"]
    K90["<b>cutlass_scaled_mm_sm90</b><br/>• Hopper 的 CUTLASS 3.x kernel"]
    P -- "ops.cutlass_scaled_mm" --> C
    C --> D1
    D1 -- "未定义" --> D2
    D1 -- "构建时定义了 ENABLE_SCALED_MM_SM90" --> K90
    D2 -- "定义了 ENABLE_SCALED_MM_C2X" --> K80
    D2 -- "未定义" --> ERR
    D2 ~~~ K90
```

**说明**：

- `ENABLE_SCALED_MM_SM90` 由 `CMakeLists.txt` 决定：构建的目标架构（来自 `TORCH_CUDA_ARCH_LIST`）里有 9.0、并且 nvcc 不低于 12.0，才编译 SM90 的源文件并加上这个宏。`ENABLE_SCALED_MM_C2X` 对应的 c2x 源文件按 `7.5;8.0;8.7;8.9+PTX` 与目标架构取交集构建，目标里有 8.9 或更高时带着 8.9 的 [PTX](# "tip: NVIDIA 的虚拟指令集。驱动可以在加载时把它即时编译成更新一代 GPU 的机器码，所以只带 PTX 的 kernel 也能在没有为之编译过的新架构上运行。")，所以 H100 落到 Ampere 分支时仍能跑；
- 菱形里的判断发生在**编译期**（`#if`），运行时看到的只是「有这个分支」或「没有」。同一份 Python 代码、同一张候选表，装的 wheel 不同，H100 上跑的 kernel 就不同；
- 两层选择各管一段：Python 层管「用哪一族 kernel」，有候选表和日志；C++ 层管「这一族里用哪一代」，没有日志，Python 层也读不到它的结果。

代价：

1. **选择结果不可见**：日志里只有 Python 侧的类名，看不到 C++ 里走了哪个分支；
2. **选择依赖构建配置**：假设构建时没打开 `ENABLE_SCALED_MM_SM90`，H100 的 `version_num` 是 90，不进 Hopper 分支，往下落到 `version_num >= 80`，跑的是 Ampere 的 kernel（靠 c2x 的 PTX 即时编译）。结果正确，性能差一截，Python 侧的选择层对此一无所知；
3. **CI 只覆盖测试机那一代硬件对应的分支**。

这一层二次选择不是错：一个 C++ 入口对应多代硬件的 kernel，按架构分派是必要的。问题在于它**不进选择层**，所以不可配置、不可观测。把每一代的 kernel 登记成独立的候选，就能让它们进同一张表、带同样的理由。

### 3. 写进环境变量

```python title="vllm/platforms/rocm.py：RocmPlatform.get_default_ir_op_priority（v0.28.0，节选）"
#  Aiter rms norm perform best when CUDA Graph capture is enabled.
# TODO(luka/TJ) remove env vars completely
if (
    cc.cudagraph_mode != CUDAGraphMode.NONE
    and envs.VLLM_ROCM_USE_AITER
    and envs.VLLM_ROCM_USE_AITER_RMSNORM
    and not on_rdna4()
):
    rms_norm = ["aiter"] + default
else:
    rms_norm = default
```

IR 优先级表本来就是可配置的，这里又用两个环境变量决定要不要把 `aiter` 排到前面。CUDA 平台上的 `VLLM_USE_OINK_OPS` 是同一种写法，旁边的 TODO 写着「remove this env var, users can just use IR op priority directly」。v0.28.0 的 `envs.py` 里，以 `VLLM_ROCM_USE_AITER` 开头的环境变量有 16 个，各管 AITER 的一类算子。

代价：

1. **作用范围不清**：一个开关管哪些算子，要读代码才知道，第二章第 5 节的 `VLLM_DISABLED_KERNELS` 注释就已经过时；
2. **开关之间有隐含的依赖**：`VLLM_ROCM_USE_AITER_RMSNORM` 要和 `VLLM_ROCM_USE_AITER` 同时打开才生效，还要求开了 CUDA Graph；
3. **不经过校验**：拼错的类名放进 `VLLM_DISABLED_KERNELS` 不会报错，只是什么都没禁掉。

编译缓存倒不是问题：`envs.compile_factors()` 把 `envs.py` 里登记过的环境变量（除一张忽略名单外）全部算进了编译缓存键，换了开关，缓存会失效。问题是这些开关绕开了选择层的另外三个条件：没有顺序、不说明理由、不检查组合。

### 4. 收回到选择层

| 越层写法 | 收回到哪里 | vLLM 里已有的做法 |
|---|---|---|
| 模型里 `if current_platform.is_rocm()` | 平台对应的 provider 或候选 kernel，由选择层按平台挑 | `RMSNorm` 的 `aiter` provider；平台插件的 `import_ir_kernels` |
| kernel launch 里按 SM 版本分支 | 每一代 kernel 登记为独立候选，算力上下限写在能力声明里 | 低比特线性层的 `get_min_capability`；attention 后端的 `supports_compute_capability` |
| 环境变量决定排序 | 优先级配置（`--ir-op-priority`、`--linear-backend` 一类），平台给默认值 | TODO 里写明的方向：「users can just use IR op priority directly」 |
| 选择牵动权重加载 | 由 kernel 的 `process_weights_after_loading` 改写权重，模型只按 checkpoint 的原样加载 | 低比特线性层的权重重排 |

Table: 越层写法与它们该收回的位置

**判断一处选择是否越层，看它能不能回答三个问题：部署者能不能不改代码就换掉它，选择结果能不能在日志里看到，加一个新实现要不要改调用方。**三个都能，选择就在选择层里。

## 八、本文小结

1. **一次低比特线性层的选择**：`AutoGPTQLinearMethod.create_weights` 把形状与量化参数装进 `MPLinearLayerConfig`，`choose_mp_linear_kernel` 沿 CUDA 的八个候选依次做三道检查（`VLLM_DISABLED_KERNELS`、`get_min_capability`、`can_implement`），第一个通过的胜出。Llama-3-8B GPTQ 4 bit、group size 128 的 `qkv_proj` 在 H100 上，`CutlassW4A8LinearKernel` 因激活不是 FP8 被拒，选中 `MacheteLinearKernel`。全部被拒时抛 `ValueError`，附全部理由。
2. **选中之后权重按 kernel 重排**，所以这项选择只能在加载时做一次、逐层做。同一个模型的不同层可以选到不同的 kernel：act-order 的 Llama-2-7B 在 TP=4 时，`qkv_proj`、`gate_up_proj` 用 Machete，`o_proj` 用 Marlin，`down_proj`（每张卡输入维 2752）八个候选全被拒。
3. **查实际跑的是哪个 kernel**：启动日志的「Using … for AutoGPTQLinearMethod」只说用到了哪几种；逐层要用 `LLM.apply_model` 读 `quant_method.kernel`；确认运行时调用看 profiler 里的 `_C::machete_mm` / `_C::marlin_gemm`。成功时的拒绝理由不记日志，只能把配置代进 `can_implement` 自己推。`VLLM_DISABLED_KERNELS` 按逗号切分不去空格，写错不报错。
4. **vLLM v0.28.0 里并存四套选择机制**：`CustomOp` 按平台选整层的 forward，低比特线性层按有序表首个命中，IR 优先级表按可配置的顺序选 provider，attention 后端全部求值后取优先级最高的。它们的差别来自所选东西的耦合程度：牵动权重或 KV cache 布局的，只能在构造时选一次；无状态的，可以推迟到编译期或逐次选。
5. **好的选择层有四个条件**：有序候选（平台给默认、部署者可覆盖）、实现自己声明能力、表尾有一个必定成功的实现、选择结果可解释可观测。IR 优先级表满足前三条，attention 后端的可观测性最好，没有一套四条全满足。
6. **回退的设计**：回退越细、越频繁、越属于正常工况，越应该静默并留下计数；越粗、越一次性、越违背部署者意图，越应该报错或大声告警。兜底的代价是性能（反量化兜底让 decode 的权重访存变成约 8.8 倍）、显存或速度的二选一，以及掩盖首选实现的失效。
7. **算子粒度**：以原语和复合算子为主，复合算子由编译 pass 替换进图，回退就是原图；整层算子只在结构稳定且收益显著的地方做（MoE 层），代价是接口随模型变体膨胀、编译器看不见内部、每个后端要实现整层。
8. **越层写法**：选择写进模型代码、kernel 的 launch 函数或环境变量，都绕开了选择层的顺序、能力声明与可观测性。vLLM 源码里的 TODO（`remove env vars completely`、`will remove extra branches in the future`）说明维护者知道这些位置，方向是收回到优先级配置和候选表里。

## 九、自测

1. Llama-3-8B 的 GPTQ 4 bit（`sym: true`、`group_size: 128`、`desc_act: false`）在 H100、TP=1 上，`qkv_proj` 选到哪个 kernel？表里排在它前面的那个为什么被拒？

   <details markdown="1"><summary>答案</summary>
   `MacheteLinearKernel`。排在它前面的 `CutlassW4A8LinearKernel` 要求激活是 `float8_e4m3fn`，这一层的激活是 bf16，`can_implement` 返回假。Machete 要求算力正好是 90（H100 满足），权重 `uint4b8` 在它支持的类型里，group size 128 在 bf16 激活支持的 -1、64、128 里，输入维 4096 是 64 的倍数、输出维 6144 是 128 的倍数。
   </details>

2. 同一个 checkpoint 换到 compute capability 10.0 的 Blackwell 上，选到哪个 kernel？

   <details markdown="1"><summary>答案</summary>
   `MarlinLinearKernel`。`CutlassW4A8LinearKernel` 和 `MacheteLinearKernel` 的 `can_implement` 都要求算力正好是 90，被拒；`AllSparkLinearKernel` 只支持算力 80~89，被拒；Marlin 的最低算力是 75，权重类型、group size 都支持，没有 `g_idx`，输入维能被 group size 整除，通过。
   </details>

3. 在第 1 题的配置上设置 `VLLM_DISABLED_KERNELS=MacheteLinearKernel`，选到哪个？如果改成 `--linear-backend cutlass` 呢？

   <details markdown="1"><summary>答案</summary>
   禁用 Machete 后：AllSpark 因算力 90 不在 80~89 被拒，选中 Marlin。`--linear-backend cutlass` 时，过滤后的表只剩 `CutlassW4A8LinearKernel`（它属于 cutlass 后端），它因激活不是 FP8 被拒，表跑完，抛 `ValueError`，理由只有一条。
   </details>

4. 为什么 IR 算子 `rms_norm` 可以在每次调用时选 provider，而低比特线性层的 kernel 只在加载时选一次？

   <details markdown="1"><summary>答案</summary>
   低比特 kernel 选中后，`process_weights_after_loading` 会把权重重排成这个 kernel 的布局（Machete 调用 `machete_prepack_B`），显存里的权重从此只有它能读；换 kernel 要重新重排，或者存两份权重。`rms_norm` 的各个 provider 读写的都是普通张量，没有私有的数据布局，换一个 provider 不需要改任何状态。
   </details>

5. vLLM v0.28.0 的 NVFP4 候选表在 CUDA 上把 `EmulationNvFp4LinearKernel` 排在 `HummingNvFp4LinearKernel` 前面。自动选择时 Humming 会被选中吗？要怎样才会用到它？

   <details markdown="1"><summary>答案</summary>
   不会。模拟实现的 `is_supported` 与 `can_implement` 都恒为真，自动选择走到它就一定返回，排在它后面的候选永远轮不到。要用到 Humming，得用 `--linear-backend humming` 把表过滤成只剩 Humming 的 kernel，或者用 `VLLM_DISABLED_KERNELS` 把它前面的候选（至少包括模拟实现）禁掉。
   </details>

6. 假设给 W4A16 加一个「反量化成 bf16 再做矩阵乘」的兜底。按 H100 的 3.35 TB/s 估算，Llama-3-8B 全部线性层在一个 decode 步里的权重访存下限从多少变成多少？

   <details markdown="1"><summary>答案</summary>
   线性层约 69.8 亿个参数。原生 W4A16 读 4 bit 权重约 3.49 GB，加上 group size 128 的 bf16 scale 约 0.11 GB，共约 3.60 GB，下限约 1.07 ms。兜底还要写一遍 bf16 权重约 13.96 GB、矩阵乘再读一遍约 13.96 GB，共约 31.5 GB，下限约 9.4 ms，约为原来的 8.8 倍。
   </details>

7. 部署者用 `--attention-backend FLASHINFER` 指定了后端，而当前配置下 FlashInfer 不可用（比如没装）。vLLM 会退回自动选择吗？为什么这样设计？

   <details markdown="1"><summary>答案</summary>
   不会。指定了后端时，`get_attn_backend_cls` 只检查这一个，导入失败记为「ImportError」，不满足就抛 `ValueError`。部署者显式指定是一个明确的意图，静默换成别的后端会让他以为在用 FlashInfer，而性能、数值和 KV 布局其实都来自另一个后端。
   </details>

8. 情形二（act-order 的 Llama-2-7B、H100、TP=4）报错后，部署者换了一个 `desc_act: false` 的 checkpoint，TP 仍为 4。`down_proj` 选到哪个 kernel？如果再用 `VLLM_DISABLED_KERNELS` 禁掉它，Marlin 能接手吗？

   <details markdown="1"><summary>答案</summary>
   `MacheteLinearKernel`：没有 `g_idx`，切分输入维不再是问题；每张卡输入维 2752 是 64 的倍数，输出维 4096 是 128 的倍数。禁掉 Machete 后 AllSpark 因算力 90 被拒，Marlin 也被拒：没有 `g_idx` 时它要求每张卡的输入维能被 group size 整除，$$2752 \bmod 128 = 64$$，一个量化组跨了两张卡，补零修不了。
   </details>

9. 部署者想在第 1 题的配置上禁掉 Machete 和 Marlin，写了 `VLLM_DISABLED_KERNELS="MacheteLinearKernel, MarlinLinearKernel"`。实际选到哪个？想要的结果是哪个？

   <details markdown="1"><summary>答案</summary>
   实际选到 `MarlinLinearKernel`。`envs.py` 用 `split(",")` 解析，第二项是带前导空格的 `" MarlinLinearKernel"`，和类名对不上，Marlin 没被禁掉。去掉空格后：Conch 没装被拒，Exllama 只接 fp16 激活被拒，`TritonW4A16LinearKernel`（`uint4b8`、bf16、无 `g_idx`、group size 128、$$4096 \bmod 128 = 0$$）被选中。
   </details>

[^q0]: `AutoGPTQLinearMethod.create_weights` 先把这一层装成 `MPLinearLayerConfig`（权重类型 `uint4b8`、bf16 激活、group size 128、无 zero point、`has_g_idx` 来自 `desc_act`），`choose_mp_linear_kernel` 沿 CUDA 的八个候选（按性能排好）依次检查：在 `VLLM_DISABLED_KERNELS` 里的跳过；`get_min_capability()` 高于当前 GPU 的跳过；调用 `can_implement(config)`，看权重类型、激活类型、group size、zero point、`g_idx`、形状和需要的包，第一个返回真的被选中。部署者设置了 `--linear-backend` 时，先把表过滤成只剩这个后端的候选。在 H100 上，Llama-3-8B GPTQ 的 `qkv_proj` 先被 `CutlassW4A8LinearKernel` 拒绝（要求 FP8 激活），再被 `MacheteLinearKernel` 接受；选中后权重被重排成 Machete 的布局。全都不能做时，把每个候选的拒绝理由拼成一条消息抛 `ValueError`，不静默回退：CUDA 表里没有参考实现，例如 act-order 的 Llama-2-7B 在 TP=4 时 `down_proj` 八个候选全部被拒。详见[第二章](#二一个-gptq-线性层怎样选到-kernel)。

[^q1]: 只在结构稳定且收益显著的地方。整层算子（vLLM 的 MoE 层，经不透明的 `moe_forward` 调用）把路由、按专家重排、grouped GEMM、激活与合并放进一个算子，单点性能最好；代价是接口随模型变体膨胀（`FusedMoEFactory` 有 48 个参数），编译器看不见内部、无法和外部操作融合，每个后端都要实现整层或拆成可组合的段，模型结构一改就要加参数或新写变体。MoE 层在多个模型间结构一致、收益大，值得做，vLLM 也在内部把它拆成 PrepareAndFinalize 与 Experts 两段以避免组合爆炸；其他地方以原语和复合算子为主，复合算子由编译 pass 替换进图（如 `QKNormRoPEFusionPass`），Qwen3 加了 QK-Norm 也不需要重写任何算子。详见[第六章](#六算子粒度的折中)。

[^q2]: 因为它们选的东西耦合程度不同。attention 后端的选择决定 KV cache 的形状与元数据构造，低比特线性层的选择决定权重重排成什么布局，两者只能在构造模型时按层选一次；IR 算子无状态，选择推迟到编译期（开编译）或每次调用（不开编译）；`CustomOp` 是更早、更粗的机制，按平台类型选整层的 forward。依据分别是：平台与 `custom_ops` 开关；`MPLinearLayerConfig`、compute capability 与已装的包；`supported` 与 `supports_args`；`AttentionSelectorConfig` 与 compute capability。详见[第三章](#三四套选择机制的比较)。

[^q3]: 四个条件：有序的候选，平台给默认值、部署者可以覆盖；实现自己声明能力，平台检查与参数检查最好分开；表尾有一个必定成功的实现，回退不会落空；选择结果可解释、可观测，成功时也能说明为什么没选更靠前的。IR 优先级表满足前三条（`--ir-op-priority`、`supported` / `supports_args`、表尾必有 `native`），可观测性停在 debug 级；低比特线性层有表和能力声明，但部署者只能删候选，没有兜底，成功时丢弃拒绝理由；attention 后端可观测性最好，但部署者只能指定一个、没有兜底；`CustomOp` 只有平台到方法的固定映射。没有一套四条全满足。详见[第四章](#四一个好的选择层要满足的四个条件)。

[^q4]: 看失败的粒度和时间点。每次调用随形状或参数发生的回退（`IrOp.dispatch`、MoE 的 `TritonOrDeepGemmExperts`）属于正常工况，应该静默，但要留下计数或 debug 日志；启动时一次性决定的，有兜底就回退并打 warning、列出前面每个候选的理由（NVFP4 的模拟实现），没有兜底就报错并附全部理由（`choose_mp_linear_kernel`）；部署者显式指定的实现不可用时应该报错（attention 后端）。参考实现兜底的代价：性能（W4A16 若用反量化兜底，Llama-3-8B 每个 decode 步的权重访存下限从约 1.07 ms 变成约 9.4 ms）；显存与速度二选一（MXFP8 模拟实现加载时反量化则权重显存翻倍，逐步反量化则慢得多）；掩盖首选实现的失效。详见[第五章](#五回退设计静默回退还是报错)。

[^q5]: 会写进三个地方。写进模型代码（`gpt_oss.py` 里 `if current_platform.is_rocm()` 换路由 GEMM 的实现，AITER 共享专家融合改写十个模型的构造与权重加载）：每加一个平台要改所有模型文件，其他平台的 CI 测不到这条分支，模型与 kernel 选项绑死。写进 kernel 的 launch 函数（`cutlass_scaled_mm` 按 SM 版本与编译宏分支）：选择结果在日志里看不到，依赖构建配置，H100 在没打开 `ENABLE_SCALED_MM_SM90` 的构建里会静默跑 Ampere 的 kernel。写进环境变量（`VLLM_USE_OINK_OPS`、16 个 `VLLM_ROCM_USE_AITER*`）：作用范围不清、开关之间有隐含依赖、不校验输入；源码自己的 TODO 写着「remove env vars completely」。收回的方向是把实现登记成候选、把能力写进声明、把顺序写进优先级配置。详见[第七章](#七越层写法)。
